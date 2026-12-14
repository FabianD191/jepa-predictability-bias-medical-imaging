#!/usr/bin/env python3
"""Geometry helpers for the optional online monitoring cache."""

from __future__ import annotations

import math
from typing import Any, Iterable

from ctjepa.data.stage3 import CANONICAL_SPACING_ZYX, WORKING_SPACING_ZYX
from ctjepa.data.transforms import BODY_MARGIN_MM, resampled_shape
from ctjepa.evaluation.runtime import configured_path

DEFAULT_RUN_ROOT = configured_path("CTJEPA_CANONICAL_ROOT", "data/canonical")
DEFAULT_OUTPUT_ROOT = configured_path("CTJEPA_MODEL_CACHE", "data/model-cache")
DEFAULT_PLAN = configured_path(
    "CTJEPA_SAMPLING_METADATA", "data/sampling-metadata.parquet"
)
DEFAULT_SHARDS = 977
MIN_SHARD_BYTES = 2_000_000_000
PLAN_FORMAT = "ctjepa-stage4-plan-v1"

INLINE_FIELDS = (
    "sample_id",
    "dataset",
    "patient_id_global",
    "scan_id",
    "reconstruction_id",
    "timepoint",
    "contrast_phase",
    "ssl_split",
    "split_group_id",
    "publisher_split",
    "source_split",
    "corrected_pretrain",
    "source_array_shape_zyx",
    "source_body_bbox_zyx_exclusive",
    "source_spacing_xyz",
    "hu_p01",
    "hu_median",
    "hu_p99",
    "body_hu_p01",
    "body_hu_median",
    "body_hu_p99",
)

SAMPLING_INDEX_FIELDS = (
    "patient_id_global",
    "scan_id",
    "reconstruction_id",
    "split_group_id",
    "ssl_split",
    "publisher_split",
    "source_split",
)

MANIFEST_COLUMNS = tuple(
    field
    for field in INLINE_FIELDS
    if field
    not in {
        "corrected_pretrain",
        "source_array_shape_zyx",
        "source_body_bbox_zyx_exclusive",
        "source_spacing_xyz",
    }
) + (
    "qc_status",
    "array_shape_zyx",
    "body_bbox_zyx_exclusive",
    "canonical_spacing_xyz",
)

INDEX_COLUMNS = (
    "sample_id",
    "component",
    "shard_path",
    "member_name",
    "byte_offset",
    "byte_length",
    "payload_sha256",
    "uncompressed_length",
)

STOP_REQUESTED = False


def spacing_xyz_to_zyx(spacing_xyz: Iterable[float]) -> tuple[float, float, float]:
    values = tuple(float(value) for value in spacing_xyz)
    if len(values) != 3 or any(
        not math.isfinite(value) or value <= 0 for value in values
    ):
        raise ValueError(
            f"spacing must contain three positive finite XYZ values: {values}"
        )
    return tuple(reversed(values))


def expected_crop_geometry(
    row: dict[str, Any],
    target_spacing_zyx: tuple[float, float, float] = WORKING_SPACING_ZYX,
) -> tuple[list[int], list[int], int]:
    """Estimate output geometry from the authoritative source bbox for planning."""
    source_shape = [int(value) for value in row["array_shape_zyx"]]
    source_bbox = [int(value) for value in row["body_bbox_zyx_exclusive"]]
    full_shape = list(
        resampled_shape(source_shape, CANONICAL_SPACING_ZYX, target_spacing_zyx)
    )
    margin = [math.ceil(BODY_MARGIN_MM / spacing) for spacing in target_spacing_zyx]
    starts: list[int] = []
    stops: list[int] = []
    for axis in range(3):
        scale = CANONICAL_SPACING_ZYX[axis] / target_spacing_zyx[axis]
        starts.append(max(0, math.floor(source_bbox[axis] * scale) - margin[axis]))
        stops.append(
            min(
                full_shape[axis],
                math.ceil(source_bbox[axis + 3] * scale) + margin[axis],
            )
        )
    crop_shape = [stop - start for start, stop in zip(starts, stops)]
    voxels = math.prod(crop_shape)
    estimated_record_bytes = 2 * voxels + (voxels + 7) // 8 + 1_200
    return full_shape, [*starts, *stops], estimated_record_bytes
