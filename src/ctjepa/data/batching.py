"""Length estimation and deterministic token-budget bucketing."""

from __future__ import annotations

import math
import random
from typing import Any

import numpy as np

PATCH_ZYX = (8, 16, 16)
WORKING_SPACING_ZYX = (3.0, 1.5, 1.5)
MAXIMUM_EXTENT_MM = 480.0
BODY_MARGIN_VOXELS_ZYX = (4, 7, 7)


def maximum_patch_grid_zyx(
    *,
    patch_size_zyx: tuple[int, int, int] = PATCH_ZYX,
    spacing_zyx: tuple[float, float, float] = WORKING_SPACING_ZYX,
    maximum_extent_mm: float = MAXIMUM_EXTENT_MM,
) -> tuple[int, int, int]:
    if maximum_extent_mm <= 0:
        raise ValueError("maximum_extent_mm must be positive")
    if any(value <= 0 for value in (*patch_size_zyx, *spacing_zyx)):
        raise ValueError("patch size and spacing must be positive")
    result = tuple(
        math.floor(maximum_extent_mm / (patch * spacing))
        for patch, spacing in zip(patch_size_zyx, spacing_zyx)
    )
    if any(value < 1 for value in result):
        raise ValueError("physical cap is smaller than one patch")
    return result


def estimated_grid_tokens(
    row: dict[str, Any],
    *,
    patch_size_zyx: tuple[int, int, int] = PATCH_ZYX,
    working_spacing_zyx: tuple[float, float, float] = WORKING_SPACING_ZYX,
    maximum_extent_mm: float = MAXIMUM_EXTENT_MM,
) -> int:
    """Estimate physically capped grid tokens from cache or source geometry."""
    if "shape_zyx" in row:
        shape = [int(value) for value in row["shape_zyx"]]
    else:
        bbox = [int(value) for value in row["body_bbox_zyx_exclusive"]]
        spacing_xyz = [float(value) for value in row["canonical_spacing_xyz"]]
        spacing_zyx = list(reversed(spacing_xyz))
        shape = [
            math.ceil((stop - start) * source_spacing / target_spacing) + 2 * margin
            for start, stop, source_spacing, target_spacing, margin in zip(
                bbox[:3],
                bbox[3:],
                spacing_zyx,
                working_spacing_zyx,
                BODY_MARGIN_VOXELS_ZYX,
            )
        ]
    maximum_grid = maximum_patch_grid_zyx(
        patch_size_zyx=patch_size_zyx,
        spacing_zyx=working_spacing_zyx,
        maximum_extent_mm=maximum_extent_mm,
    )
    grid = [
        min(cap, math.ceil(size / patch))
        for size, patch, cap in zip(shape, patch_size_zyx, maximum_grid)
    ]
    return math.prod(grid)


def length_bucket(
    rows: list[dict[str, Any]], seed: int, bucket_size: int = 64
) -> list[dict[str, Any]]:
    """Shuffle globally, then sort local buckets so DDP ranks see similar lengths."""
    rows = list(rows)
    random.Random(seed).shuffle(rows)
    bucketed = []
    for start in range(0, len(rows), bucket_size):
        bucketed.extend(
            sorted(
                rows[start : start + bucket_size],
                key=estimated_grid_tokens,
            )
        )
    return bucketed


def occupied_patch_tokens(
    body: np.ndarray,
    *,
    patch_size_zyx: tuple[int, int, int] = PATCH_ZYX,
    spacing_zyx: tuple[float, float, float] = WORKING_SPACING_ZYX,
    maximum_extent_mm: float = MAXIMUM_EXTENT_MM,
) -> int:
    """Count nonempty body patches after applying the physical axis cap."""
    slices = []
    maximum_grid = maximum_patch_grid_zyx(
        patch_size_zyx=patch_size_zyx,
        spacing_zyx=spacing_zyx,
        maximum_extent_mm=maximum_extent_mm,
    )
    for size, patch, cap in zip(body.shape, patch_size_zyx, maximum_grid):
        maximum = cap * patch
        start = max(0, (size - maximum) // 2)
        slices.append(slice(start, min(size, start + maximum)))
    selected = body[tuple(slices)]
    if any(size % patch for size, patch in zip(selected.shape, patch_size_zyx)):
        raise ValueError("body must be padded to the patch grid")
    grid = selected.reshape(
        selected.shape[0] // patch_size_zyx[0],
        patch_size_zyx[0],
        selected.shape[1] // patch_size_zyx[1],
        patch_size_zyx[1],
        selected.shape[2] // patch_size_zyx[2],
        patch_size_zyx[2],
    )
    return int(grid.any(axis=(1, 3, 5)).sum())
