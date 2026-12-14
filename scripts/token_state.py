"""Token-state statistics and positive finding-fill census."""

from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from ctjepa.evaluation.mil_localization_data import AtlasRegionStore, RexRegionStore
from ctjepa.evaluation.pack import EmbeddingPack
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

PACKS = {
    "atlas": Path("data/evaluation/manuscript/packs/abdomen_atlas_mini"),
    "rex": Path("data/packs/rexgroundingct"),
}

SPATIAL = Path("data/spatial")

ANATOMY = Path("data/evaluation/manuscript/token-labels/abdomen_atlas_mini")

HU = Path("data/analysis/token-hu")

MIL = Path("results/evaluation/mil-localization")

OUTPUT = Path("results/evaluation/anatomy")

FAMILIES = {
    "atlas": ["liver_lesion", "kidney_lesion", "pancreatic_lesion"],
    "rex": ["2a", "2b", "2c", "2d"],
}

DISPLAY = {
    "liver_lesion": "Liver lesion",
    "kidney_lesion": "Kidney lesion",
    "pancreatic_lesion": "Pancreatic lesion",
    "2a": "Scarring/fibrosis",
    "2b": "Atelectasis/consolidation",
    "2c": "Ground-glass opacity",
    "2d": "Nodules/masses",
}

THRESHOLDS = (0.0, 0.25, 0.50)


def _skill(y: np.ndarray, score: np.ndarray) -> float:
    prevalence = float(y.mean())
    return float((average_precision_score(y, score) - prevalence) / (1.0 - prevalence))


def _bootstrap(y, score, groups, replicates, seed):
    rng = np.random.default_rng(seed)
    unique = np.unique(groups)
    values = []
    for _ in range(replicates):
        drawn = rng.choice(unique, unique.size, replace=True)
        rows = np.concatenate([np.flatnonzero(groups == g) for g in drawn])
        if np.unique(y[rows]).size < 2:
            continue
        values.append(
            (roc_auc_score(y[rows], score[rows]), _skill(y[rows], score[rows]))
        )
    if not values:
        return None
    values = np.asarray(values)
    return {
        "auroc_95ci": [
            float(np.percentile(values[:, 0], 2.5)),
            float(np.percentile(values[:, 0], 97.5)),
        ],
        "skill_95ci": [
            float(np.percentile(values[:, 1], 2.5)),
            float(np.percentile(values[:, 1], 97.5)),
        ],
    }


def _fit(features, y, groups, seed):
    out_of_fold = np.zeros(y.size)
    for train, test in GroupKFold(n_splits=5).split(features, y, groups):
        scaler = StandardScaler().fit(features[train])
        model = LogisticRegression(max_iter=3000, C=1.0, class_weight="balanced")
        model.fit(scaler.transform(features[train]), y[train])
        out_of_fold[test] = model.predict_proba(scaler.transform(features[test]))[:, 1]
    return out_of_fold


def _load_hu(dataset: str) -> dict[str, np.ndarray]:
    table = {}
    for path in sorted(glob.glob(str(HU / dataset / "shard-*.parquet"))):
        block = pq.read_table(path).to_pylist()
        for row in block:
            table[row["sample_id"]] = np.frombuffer(
                row["descriptor_f32"], dtype=np.float32
            ).reshape(row["tokens"], -1)
    return table


def _collect(dataset: str, family: str, store, pack, hu, positives) -> dict:
    embeddings, appearance, positionals, labels, groups, fills = [], [], [], [], [], []
    for sample_id, group_id in positives:
        if sample_id not in pack or sample_id not in hu:
            continue
        lesion = store.lesion_region(sample_id, family)
        organ, _ = store.organ_region(sample_id, family)
        inside = organ.fill > 0
        if inside.sum() < 4 or (lesion.fill[inside] > 0).sum() < 1:
            continue
        tokens = np.asarray(pack.tokens(sample_id), dtype=np.float32)
        coordinates = np.asarray(pack.coords_mm(sample_id), dtype=np.float32)
        embeddings.append(tokens[inside])
        appearance.append(hu[sample_id][inside])
        positionals.append(coordinates[inside])
        fills.append(lesion.fill[inside])
        labels.append((lesion.fill[inside] > 0).astype(int))
        groups.append(np.full(int(inside.sum()), group_id))
    if not embeddings:
        return {}
    return {
        "encoder": np.concatenate(embeddings),
        "hu": np.concatenate(appearance),
        "position": np.concatenate(positionals),
        "y": np.concatenate(labels),
        "groups": np.concatenate(groups),
        "fill": np.concatenate(fills),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT / "positive_fill.json")
    args = parser.parse_args()
    report = {}
    for dataset, families in FAMILIES.items():
        pack = EmbeddingPack(PACKS[dataset])
        archive = np.load(MIL / dataset / "predictions.npz", allow_pickle=True)
        ids = archive["sample_ids"].astype(str)
        groups = archive["group_ids"].astype(str)
        names = archive["label_names"].astype(str).tolist()
        store = (
            RexRegionStore(SPATIAL / "rex" / "cache_manifest.json")
            if dataset == "rex"
            else AtlasRegionStore(
                SPATIAL / "atlas" / "cache_manifest.json", ANATOMY, wanted_ids=ids
            )
        )
        hu = _load_hu(dataset)
        for family in families:
            positive = [
                (ids[i], groups[i])
                for i in np.flatnonzero(archive["labels"][:, names.index(family)] == 1)
            ]
            data = _collect(dataset, family, store, pack, hu, positive)
            if not data:
                continue
            fill = data["fill"][data["y"] == 1]
            report[f"{dataset}/{family}"] = dict(
                scans=int(np.unique(data["groups"]).size),
                positive_tokens=len(fill),
                median_fill_of_positives=float(np.median(fill)),
            )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
