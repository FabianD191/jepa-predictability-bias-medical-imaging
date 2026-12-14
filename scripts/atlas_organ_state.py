"""Atlas organ-state probes with HU, position and acquisition controls."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from ctjepa.evaluation.mil_localization_data import AtlasRegionStore
from ctjepa.evaluation.pack import EmbeddingPack
from sklearn.metrics import roc_auc_score

from scripts.acquisition_controls import (
    ACQUISITION_CAT,
    ACQUISITION_NUM,
    MANIFEST,
    Features,
)
from scripts.token_state import (
    ANATOMY,
    DISPLAY,
    FAMILIES,
    MIL,
    OUTPUT,
    PACKS,
    SPATIAL,
    _bootstrap,
    _fit,
    _load_hu,
    _skill,
)


def _acquisition(sample_ids: list[str]) -> np.ndarray:
    columns = (
        ["sample_id", "original_spacing_xyz", "canonical_shape_xyz"]
        + ACQUISITION_NUM
        + ACQUISITION_CAT
    )
    table = pq.read_table(MANIFEST, columns=columns).to_pydict()
    index = {str(s).lower(): i for (i, s) in enumerate(table["sample_id"])}
    rows = [index[s.lower()] for s in sample_ids]
    (features, _) = Features(table, rows).block("acquisition")
    return np.nan_to_num(features, nan=0.0)


def _pools(dataset: str, family: str, archive) -> tuple[list, list]:
    names = [str(v) for v in archive["label_names"]]
    labels = archive["labels"]
    sample_ids = [str(v) for v in archive["sample_ids"]]
    groups = [str(v) for v in archive["group_ids"]]
    column = names.index(family)
    (positive, negative) = ([], [])
    for i, sample_id in enumerate(sample_ids):
        value = labels[i, column]
        if value == 1:
            positive.append((sample_id, groups[i]))
        elif value == 0:
            negative.append((sample_id, groups[i]))
    return (positive, negative)


def run(args: argparse.Namespace) -> None:
    args.output.mkdir(parents=True, exist_ok=True)
    report = {
        "format": "ctjepa-v2-e2-organ-state-v2",
        "families": {},
        "design": "all organ tokens from finding-bearing scans versus all organ tokens from scans with no annotated finding in that organ",
        "confound_warning": "positives and negatives come from different scans, so unlike the within-organ variant this is not immune to acquisition confounding; see the acquisition arm",
    }
    for dataset, families in (("atlas", FAMILIES["atlas"]),):
        if args.only_dataset and dataset != args.only_dataset:
            continue
        archive = np.load(MIL / dataset / "predictions.npz", allow_pickle=True)
        sample_ids = [str(v) for v in archive["sample_ids"]]
        pack = EmbeddingPack(PACKS[dataset])
        store = AtlasRegionStore(
            SPATIAL / "atlas" / "cache_manifest.json", ANATOMY, wanted_ids=sample_ids
        )
        hu = _load_hu(dataset)
        acquisition_of = dict(zip(sample_ids, _acquisition(sample_ids)))
        print(f"\n=== {dataset}", flush=True)
        for family in families:
            if family not in [str(v) for v in archive["label_names"]]:
                continue
            (positive, negative) = _pools(dataset, family, archive)
            rng = np.random.default_rng(args.seed)
            if len(negative) > args.max_negative_scans:
                pick = rng.choice(len(negative), args.max_negative_scans, replace=False)
                negative = [negative[i] for i in pick]
            blocks = {
                k: []
                for k in (
                    "encoder",
                    "hu",
                    "position",
                    "acquisition",
                    "y",
                    "groups",
                    "fill",
                    "state",
                )
            }
            identity: list[tuple[str, int]] = []
            missing_hu = False
            for label, pool in ((1, positive), (0, negative)):
                for sample_id, group_id in pool:
                    if sample_id not in pack or sample_id not in acquisition_of:
                        continue
                    try:
                        (organ, _) = store.organ_region(sample_id, family)
                    except Exception:
                        continue
                    inside = organ.fill > 0
                    if inside.sum() < 4:
                        continue
                    if int(inside.sum()) > args.max_tokens_per_scan:
                        chosen = rng.choice(
                            np.flatnonzero(inside),
                            args.max_tokens_per_scan,
                            replace=False,
                        )
                        inside = np.zeros_like(inside)
                        inside[chosen] = True
                    count = int(inside.sum())
                    lesion = (
                        store.lesion_region(sample_id, family).fill[inside]
                        if label == 1
                        else np.zeros(count)
                    )
                    hu_rows = hu.get(sample_id)
                    if hu_rows is None:
                        missing_hu = True
                        hu_rows = np.zeros((count, 5), dtype=np.float32)
                    else:
                        hu_rows = hu_rows[inside]
                    blocks["encoder"].append(
                        np.asarray(pack.tokens(sample_id), dtype=np.float32)[inside]
                    )
                    blocks["hu"].append(hu_rows)
                    blocks["position"].append(
                        np.asarray(pack.coords_mm(sample_id), dtype=np.float32)[inside]
                    )
                    blocks["acquisition"].append(
                        np.tile(acquisition_of[sample_id], (count, 1))
                    )
                    blocks["y"].append(np.full(count, label))
                    blocks["groups"].append(np.full(count, group_id))
                    blocks["fill"].append(lesion)
                    blocks["state"].append(np.where(lesion > 0, 2, label))
                    identity.extend(
                        ((sample_id, int(t)) for t in np.flatnonzero(inside))
                    )
            if not blocks["y"]:
                continue
            data = {k: np.concatenate(v) for (k, v) in blocks.items()}
            (y, groups) = (data["y"], data["groups"])
            if np.unique(y).size < 2:
                continue
            entry = {
                "display": DISPLAY[family],
                "dataset": dataset,
                "positive_scans": int(len(positive)),
                "negative_scans": int(len(negative)),
                "tokens": int(y.size),
                "prevalence": float(y.mean()),
                "finding_tokens": int((data["state"] == 2).sum()),
                "label_semantics": "exhaustively segmented healthy organ",
                "arms": {},
            }
            scores = {}
            arms = (
                ("encoder", "position", "acquisition")
                if missing_hu
                else ("encoder", "hu", "position", "acquisition")
            )
            if missing_hu:
                entry["hu_arm"] = (
                    "dropped: no HU descriptor cache for the CT-RATE healthy pool, and a zero fallback would be separable from a real descriptor for trivial reasons"
                )
            for arm in arms:
                score = _fit(data[arm], y, groups, args.seed)
                scores[arm] = score
                entry["arms"][arm] = {
                    "auroc": float(roc_auc_score(y, score)),
                    "skill": _skill(y, score),
                    **(_bootstrap(y, score, groups, args.bootstrap, args.seed) or {}),
                }
            report["families"][f"{dataset}/{family}"] = entry
            a = entry["arms"]
            hu_text = (
                "hu  --  /  -- "
                if missing_hu
                else "hu %.3f/%.3f" % (a["hu"]["auroc"], a["hu"]["skill"])
            )
            print(
                "   %-26s tok=%7d prev=%.3f find=%5d | enc %.3f/%.3f | %s | pos %.3f/%.3f | ACQ %.3f/%.3f"
                % (
                    DISPLAY[family],
                    entry["tokens"],
                    entry["prevalence"],
                    entry["finding_tokens"],
                    a["encoder"]["auroc"],
                    a["encoder"]["skill"],
                    hu_text,
                    a["position"]["auroc"],
                    a["position"]["skill"],
                    a["acquisition"]["auroc"],
                    a["acquisition"]["skill"],
                ),
                flush=True,
            )
            if args.export_umap:
                keep = rng.choice(y.size, min(args.export_umap, y.size), replace=False)
                sample_of = np.asarray([identity[i][0] for i in keep])
                token_of = np.asarray([identity[i][1] for i in keep])
                pq.write_table(
                    pa.table(
                        {
                            "sample_id": pa.array(
                                [identity[i][0] for i in range(y.size)]
                            ),
                            "token_index": pa.array(
                                [identity[i][1] for i in range(y.size)]
                            ),
                            "group_id": pa.array([str(g) for g in groups]),
                            "state": pa.array(data["state"].astype("int8")),
                            "fill": pa.array(data["fill"].astype("float32")),
                            "encoder_score": pa.array(
                                scores["encoder"].astype("float32")
                            ),
                            "acquisition_score": pa.array(
                                scores["acquisition"].astype("float32")
                            ),
                        }
                    ),
                    args.output / f"state_scores_{dataset}_{family}.parquet",
                    compression="zstd",
                )
                np.savez_compressed(
                    args.output / f"state_umap_{dataset}_{family}.npz",
                    encoder=data["encoder"][keep],
                    state=data["state"][keep],
                    fill=data["fill"][keep],
                    sample_id=sample_of,
                    token_index=token_of,
                    encoder_score=scores["encoder"][keep],
                    acquisition_score=scores["acquisition"][keep],
                )
    destination = args.output / "e2_organ_state.json"
    if args.only_dataset and destination.is_file():
        previous = json.loads(destination.read_text())
        merged = {
            k: v
            for (k, v) in previous.get("families", {}).items()
            if not k.startswith(f"{args.only_dataset}/")
        }
        merged.update(report["families"])
        report["families"] = dict(sorted(merged.items()))
    destination.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print("\nwrote", args.output / "e2_organ_state.json")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--bootstrap", type=int, default=200)
    parser.add_argument("--seed", type=int, default=20260907)
    parser.add_argument("--max-negative-scans", type=int, default=400)
    parser.add_argument("--max-tokens-per-scan", type=int, default=120)
    parser.add_argument("--export-umap", type=int, default=15000)
    parser.add_argument(
        "--only-dataset",
        choices=("atlas",),
        default="atlas",
        help="restrict to one dataset, so the other's results are kept",
    )
    run(parser.parse_args())


if __name__ == "__main__":
    main()
