#!/usr/bin/env python3
"""Shared numerical helpers for the manuscript analysis."""

from __future__ import annotations

import glob
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
from ctjepa.evaluation.displacement import decode_feature, unit

ROOT = Path("results/evaluation")
DIRECTIONS = ROOT / "control_robustness" / "directions" / "directions.npz"
FEATURES = Path("data/controls/features")
AUDIT = Path("data/controls/audit/target")
SCOPE = {"atlas": ("kidney_lesion", "liver_lesion"), "rex": ("2a", "2b", "2c", "2d")}
CONTROLS = {
    "legacy_nearest": 0,
    "alternative_1": 1,
    "alternative_2": 2,
    "alternative_3": 3,
}
AXES = ("legacy", "alternative_1", "consensus")
# alternatives 2 and 3 have no dedicated axis, so they use the consensus axis


def _read(path: str, columns: list[str] | None = None) -> list[dict[str, Any]]:
    parquet = pq.ParquetFile(path)
    if not parquet.metadata.num_rows:
        return []
    return pq.read_table(path, columns=columns).to_pylist()


def _teacher(dataset: str) -> dict[tuple[str, str, int], np.ndarray]:
    """Pooled teacher target per pair, role and control index."""
    out: dict[tuple[str, str, int], np.ndarray] = {}
    for path in sorted(glob.glob(str(FEATURES / dataset / "parts" / "*.parquet"))):
        for row in _read(
            path,
            [
                "pair_id",
                "region_kind",
                "control_index",
                "category",
                "teacher_feature_f16",
            ],
        ):
            if row["category"] not in SCOPE[dataset] or not row["pair_id"]:
                continue
            out[(row["pair_id"], row["region_kind"], int(row["control_index"]))] = (
                decode_feature(row["teacher_feature_f16"])
            )
    return out


def _audit(dataset: str) -> list[dict[str, Any]]:
    columns = [
        "sample_id",
        "group_id",
        "outer_fold",
        "pair_id",
        "category",
        "comparison_control_label",
        "region_kind",
        "region_control_index",
        "mask_replay",
        "mask_family",
        "visible_token_budget",
        "target_token_budget",
        "position_z",
        "position_y",
        "position_x",
        "target_region_tokens",
        "target_region_voxels",
        "target_occupancy_mean",
        "nearest_visible_mm",
        "nearest_visible_same_organ_mm",
        "same_organ_support_24mm_mm3",
        "same_organ_support_48mm_mm3",
        "same_organ_support_96mm_mm3",
        "predicted_feature_f16",
    ]
    rows: list[dict[str, Any]] = []
    for path in sorted(glob.glob(str(AUDIT / dataset / "parts" / "*.parquet"))):
        rows.extend(
            row for row in _read(path, columns) if row["category"] in SCOPE[dataset]
        )
    return rows


def _axis(store: Any, dataset: str, category: str, label: str, fold: int) -> np.ndarray:
    return unit(store[f"teacher__{dataset}__{category}__{label}__fold_{fold}"])
