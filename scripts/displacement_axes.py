#!/usr/bin/env python3
"""Shared numerical helpers for the manuscript analysis."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
from ctjepa.evaluation.displacement import FEATURE_WIDTH, unit
from ctjepa.evaluation.displacement import decode_feature as decode_feature
from ctjepa.evaluation.displacement import shrinkage_slope as shrinkage_slope
from ctjepa.evaluation.spatial_foundation import sha256_file

ROOT = Path("results/evaluation")
# Atlas keeps the original E3b teacher cache (both roles). ReX must use the
# manuscript PU extraction, because the original ReX run stored pathology
# regions only and its axis was category-among-positives rather than the
# binary finding-versus-translated-control axis used as the v2 primary.
TEACHER_PARTS = {
    "atlas": Path("data/replay/teacher"),
    "rex": Path("data/replay/teacher_pu"),
}
TARGET_PARTS = Path("data/replay/audit/target")
PRIMARY_DIRECTIONS = ROOT / "phase3_manuscript" / "e3b_pu" / "directions.npz"
PARTS = {"atlas": 128, "rex": 64}
SCOPE = {"atlas": ("kidney_lesion", "liver_lesion"), "rex": ("2a", "2b", "2c", "2d")}

TARGET_COLUMNS = [
    "dataset",
    "sample_id",
    "group_id",
    "outer_fold",
    "pair_id",
    "category",
    "annotation_scope",
    "region_kind",
    "mask_replay",
    "mask_family",
    "visible_token_budget",
    "target_token_budget",
    "position_z",
    "position_y",
    "position_x",
    "deployed_l1",
    "projected_error_signed",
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
TEACHER_COLUMNS = [
    "sample_id",
    "group_id",
    "outer_fold",
    "pair_id",
    "category",
    "region_kind",
    "teacher_feature_f16",
]


def _load_teacher(
    dataset: str, max_parts: int | None = None
) -> tuple[dict[tuple[str, str, str], np.ndarray], list[dict]]:
    features: dict[tuple[str, str, str], np.ndarray] = {}
    files = []
    for part in range(min(PARTS[dataset], max_parts or PARTS[dataset])):
        path = TEACHER_PARTS[dataset] / dataset / "parts" / f"part-{part:04d}.parquet"
        if not path.is_file():
            raise RuntimeError(f"missing frozen teacher part {path}")
        files.append({"path": str(path), "sha256": sha256_file(path)})
        table = pq.read_table(path, columns=TEACHER_COLUMNS)
        if not table.num_rows:
            continue
        for row in table.to_pylist():
            if row["category"] not in SCOPE[dataset] or row["pair_id"] is None:
                continue
            key = (row["sample_id"], row["pair_id"], row["region_kind"])
            if key in features:
                raise RuntimeError(f"duplicate teacher region {key}")
            features[key] = decode_feature(row["teacher_feature_f16"]).astype(
                np.float32
            )
    return features, files


def _load_target(
    dataset: str, max_parts: int | None = None
) -> tuple[list[dict], np.ndarray, list[dict]]:
    rows: list[dict] = []
    blobs: list[np.ndarray] = []
    files = []
    for part in range(min(PARTS[dataset], max_parts or PARTS[dataset])):
        path = TARGET_PARTS / dataset / "parts" / f"part-{part:04d}.parquet"
        if not path.is_file():
            raise RuntimeError(f"missing frozen target part {path}")
        files.append({"path": str(path), "sha256": sha256_file(path)})
        parquet = pq.ParquetFile(path)
        if not parquet.metadata.num_rows:
            continue
        table = pq.read_table(path, columns=TARGET_COLUMNS)
        for row in table.to_pylist():
            if row["category"] not in SCOPE[dataset]:
                continue
            blobs.append(
                decode_feature(row.pop("predicted_feature_f16")).astype(np.float32)
            )
            rows.append(row)
    if not rows:
        raise RuntimeError(f"no in-scope target rows for {dataset}")
    return rows, np.asarray(blobs, dtype=np.float32), files


def _direction(
    store: Any, dataset: str, category: str, fold: int, prefix: str | None = None
) -> np.ndarray:
    stem = f"{dataset}__{category}__fold_{fold}"
    key = stem if prefix is None else f"{prefix}__{stem}"
    return unit(store[key])


ROLES = ("pathology", "normal_control")


def _pair_matrices(
    rows: list[dict],
    predicted: np.ndarray,
    teacher: np.ndarray,
    subset: np.ndarray | None = None,
) -> dict[str, Any]:
    """Role-averaged pair contrasts.

    Returns pathology-minus-control teacher and mask-averaged predicted vectors,
    one row per pair that carries both roles, plus the grouping and direction
    keys needed to project them onto any axis.
    """
    index = np.arange(len(rows)) if subset is None else np.asarray(subset)
    ordinal: dict[str, int] = {}
    for i in index:
        ordinal.setdefault(rows[i]["pair_id"], len(ordinal))
    count = len(ordinal)
    predicted_sum = np.zeros((count, 2, FEATURE_WIDTH))
    predicted_count = np.zeros((count, 2))
    teacher_value = np.zeros((count, 2, FEATURE_WIDTH))
    present = np.zeros((count, 2), dtype=bool)
    meta: list[Any] = [None] * count
    role_index = {role: position for position, role in enumerate(ROLES)}
    for i in index:
        row = rows[i]
        pair = ordinal[row["pair_id"]]
        role = role_index[row["region_kind"]]
        predicted_sum[pair, role] += predicted[i]
        predicted_count[pair, role] += 1.0
        teacher_value[pair, role] = teacher[i]
        present[pair, role] = True
        meta[pair] = (
            row["group_id"],
            row["category"],
            int(row["outer_fold"]),
            row["pair_id"],
        )
    keep = np.flatnonzero(present.all(axis=1) & (predicted_count > 0).all(axis=1))
    if not keep.size:
        return {"pairs": 0}
    averaged = predicted_sum[keep] / predicted_count[keep][:, :, None]
    return {
        "pairs": int(keep.size),
        "teacher_role": teacher_value[keep],
        "predicted_role": averaged,
        "teacher_contrast": teacher_value[keep, 0] - teacher_value[keep, 1],
        "predicted_contrast": averaged[:, 0] - averaged[:, 1],
        "groups": np.asarray([meta[p][0] for p in keep]),
        "categories": [meta[p][1] for p in keep],
        "folds": [meta[p][2] for p in keep],
        "pair_ids": [meta[p][3] for p in keep],
    }


def _axis_matrix(
    store: Any,
    dataset: str,
    categories: list[str],
    folds: list[int],
    prefix: str | None = None,
) -> np.ndarray:
    cache: dict[tuple[str, int], np.ndarray] = {}
    out = np.empty((len(categories), FEATURE_WIDTH))
    for position, (category, fold) in enumerate(zip(categories, folds)):
        key = (category, fold)
        if key not in cache:
            cache[key] = _direction(store, dataset, category, fold, prefix)
        out[position] = cache[key]
    return out
