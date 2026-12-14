#!/usr/bin/env python3
"""Prepare ReX organ-state UMAP inputs from uniformly defined lung tokens.

Per finding family, pool lung tokens from finding-positive ReX scans and CT-RATE
scans reported normal for all ten lung findings. Both use the five-lobe voxel
union. State codes distinguish report-normal lungs (0), finding-positive lungs
outside the annotated finding (1), and tokens overlapping the finding (2).
"""

from __future__ import annotations

import argparse
import glob
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from ctjepa.evaluation.mil_localization_data import RexRegionStore
from ctjepa.evaluation.pack import EmbeddingPack
from scripts.lung_tokens import CTRATE_PACK, MIL, REX_PACK
from scripts.lung_tokens import OUTPUT as TOKEN_ROOT
from scripts.token_state import SPATIAL

OUTPUT = Path("results/evaluation/anatomy")
FAMILIES = [
    ("2a", "Scarring/fibrosis"),
    ("2b", "Atelectasis/consolidation"),
    ("2c", "Ground-glass opacity"),
    ("2d", "Nodules/masses"),
]
MIN_FILL = 0.0


def _tokens() -> dict[str, dict]:
    parts = [
        pq.read_table(p) for p in sorted(glob.glob(str(TOKEN_ROOT / "shard-*.parquet")))
    ]
    parts = [t for t in parts if t.num_rows]
    table = pa.concat_tables(parts).to_pydict()
    grouped: dict[str, dict] = {}
    for index, sample_id in enumerate(table["sample_id"]):
        entry = grouped.setdefault(
            sample_id,
            {
                "cohort": table["cohort"][index],
                "token": [],
                "fill": [],
                "side": [],
                "u": [],
            },
        )
        entry["token"].append(table["token"][index])
        entry["fill"].append(table["lung_fill"][index])
        entry["side"].append(table["side"][index])
        entry["u"].append(
            (table["u_z"][index], table["u_y"][index], table["u_x"][index])
        )
    for entry in grouped.values():
        entry["token"] = np.asarray(entry["token"], dtype=int)
        entry["fill"] = np.asarray(entry["fill"], dtype=float)
        entry["side"] = np.asarray(entry["side"])
        entry["u"] = np.asarray(entry["u"], dtype=float)
    return grouped


def run(args: argparse.Namespace) -> None:
    args.output.mkdir(parents=True, exist_ok=True)
    tokens = _tokens()
    print(f"lung-token scans: {len(tokens)}", flush=True)
    packs = {"rex": EmbeddingPack(REX_PACK), "ct_rate": EmbeddingPack(CTRATE_PACK)}
    archive = np.load(MIL / "rex" / "predictions.npz", allow_pickle=True)
    sample_ids = [str(v) for v in archive["sample_ids"]]
    names = [str(v) for v in archive["label_names"]]
    store = RexRegionStore(SPATIAL / "rex" / "cache_manifest.json")
    healthy = [s for s, e in tokens.items() if e["cohort"] == "ct_rate"]
    print(f"CT-RATE report-normal lungs: {len(healthy)}", flush=True)
    for family, display in FAMILIES:
        column = names.index(family)
        positive = [
            sample_ids[i]
            for i in np.flatnonzero(archive["labels"][:, column] == 1)
            if sample_ids[i] in tokens
        ]
        blocks = {k: [] for k in ("encoder", "y", "fill", "state", "side", "u")}
        for label, pool in ((1, positive), (0, healthy)):
            for sample_id in pool:
                entry = tokens[sample_id]
                pack = packs[entry["cohort"]]
                if sample_id not in pack:
                    continue
                keep = entry["fill"] > MIN_FILL
                index = entry["token"][keep]
                if index.size < 4:
                    continue
                lesion = (
                    store.lesion_region(sample_id, family).fill[index]
                    if label == 1
                    else np.zeros(index.size)
                )
                blocks["encoder"].append(
                    np.asarray(pack.tokens(sample_id), dtype=np.float32)[index]
                )
                blocks["y"].append(np.full(index.size, label))
                blocks["fill"].append(lesion)
                blocks["state"].append(np.where(lesion > 0, 2, label))
                blocks["side"].append(entry["side"][keep])
                blocks["u"].append(entry["u"][keep])
        data = {k: np.concatenate(v) for k, v in blocks.items() if v}
        if not data or np.unique(data["y"]).size < 2:
            continue
        # Reset the seed per family; preserve the pooled token order before sampling.
        rng = np.random.default_rng(args.seed)
        count = data["y"].size
        keep = rng.choice(count, min(args.export_umap, count), replace=False)
        np.savez_compressed(
            args.output / f"rex_state_umap_{family}.npz",
            encoder=data["encoder"][keep],
            state=data["state"][keep],
            fill=data["fill"][keep],
            side=data["side"][keep],
            u=data["u"][keep],
        )
        print(f"{display}: exported {keep.size} of {count} lung tokens", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--seed", type=int, default=20260909)
    parser.add_argument("--export-umap", type=int, default=12000)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
