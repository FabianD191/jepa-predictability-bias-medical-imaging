"""Geometry-independent lesion utilities for frozen-token lesion analysis."""

from __future__ import annotations

import math
from typing import Iterable, Sequence

import numpy as np

SIZE_BIN_NAMES = ("lt10", "10to20", "20to40", "gt40")
SIZE_BIN_EDGES_MM = (10.0, 20.0, 40.0)


def equivalent_sphere_diameter_mm(volume_mm3: float) -> float:
    if not np.isfinite(volume_mm3) or volume_mm3 <= 0:
        raise ValueError("lesion volume must be finite and positive")
    return float((6.0 * volume_mm3 / math.pi) ** (1.0 / 3.0))


def size_bin_index(diameter_mm: float) -> int:
    if not np.isfinite(diameter_mm) or diameter_mm <= 0:
        raise ValueError("diameter must be finite and positive")
    return int(
        np.searchsorted(np.asarray(SIZE_BIN_EDGES_MM), diameter_mm, side="right")
    )


def size_bin_name(diameter_mm: float) -> str:
    return SIZE_BIN_NAMES[size_bin_index(diameter_mm)]


def token_scale_bin_name(volume_ratio: float) -> str:
    if not np.isfinite(volume_ratio) or volume_ratio < 0:
        raise ValueError("volume ratio must be finite and non-negative")
    edges = np.asarray((1e-3, 1e-2, 1e-1, 1.0))
    labels = ("lt0.001", "0.001to0.01", "0.01to0.1", "0.1to1", "gte1")
    return labels[int(np.searchsorted(edges, volume_ratio, side="right"))]


def _token_lookup(coords_mm: np.ndarray, token_extent_mm: Sequence[float]):
    coords = np.asarray(coords_mm, dtype=np.float64)
    extent = np.asarray(token_extent_mm, dtype=np.float64)
    if coords.ndim != 2 or coords.shape[1] != 3 or not len(coords):
        raise ValueError("coords_mm must have shape (tokens,3)")
    if extent.shape != (3,) or np.any(extent <= 0):
        raise ValueError("token_extent_mm must be positive xyz")
    origin = np.min(coords - extent / 2.0, axis=0)
    cells = np.rint((coords - origin) / extent - 0.5).astype(np.int64)
    if not np.allclose(origin + (cells + 0.5) * extent, coords, atol=2e-4, rtol=0):
        raise ValueError("tokens do not lie on one regular physical grid")
    minimum = cells.min(axis=0)
    dims = cells.max(axis=0) - minimum + 1
    keys = (
        ((cells[:, 0] - minimum[0]) * dims[1] + cells[:, 1] - minimum[1]) * dims[2]
        + cells[:, 2]
        - minimum[2]
    )
    if len(np.unique(keys)) != len(keys):
        raise ValueError("duplicate token cells")
    lookup = np.full(int(np.prod(dims)), -1, dtype=np.int64)
    lookup[keys] = np.arange(len(coords))
    return origin, minimum, dims, lookup


def assign_component_tokens(
    component_labels_zyx: np.ndarray,
    spacing_xyz: Sequence[float],
    coords_mm: np.ndarray,
    token_extent_mm: Sequence[float],
    component_volumes_mm3: Sequence[float],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Map exact components into physical boxes using only mm-space geometry."""
    labels = np.asarray(component_labels_zyx)
    spacing = np.asarray(spacing_xyz, dtype=np.float64)
    coords = np.asarray(coords_mm, dtype=np.float64)
    extent = np.asarray(token_extent_mm, dtype=np.float64)
    volumes = np.asarray(component_volumes_mm3, dtype=np.float64)
    if labels.ndim != 3 or spacing.shape != (3,) or np.any(spacing <= 0):
        raise ValueError("invalid component label geometry")
    if labels.min(initial=0) < 0 or labels.max(initial=0) > len(volumes):
        raise ValueError("component IDs and volume table differ")
    origin, minimum, dims, lookup = _token_lookup(coords, extent)
    foreground = np.argwhere(labels > 0)
    fractions = np.zeros(len(coords), dtype=np.float32)
    dominant = np.zeros(len(coords), dtype=np.int32)
    ratios = np.zeros(len(coords), dtype=np.float32)
    if not len(foreground):
        return fractions, dominant, ratios
    points = (foreground[:, ::-1].astype(np.float64) + 0.5) * spacing
    cells = np.floor((points - origin) / extent + 1e-10).astype(np.int64)
    inside = np.all((cells >= minimum) & (cells < minimum + dims), axis=1)
    cells, foreground = cells[inside], foreground[inside]
    keys = (
        ((cells[:, 0] - minimum[0]) * dims[1] + cells[:, 1] - minimum[1]) * dims[2]
        + cells[:, 2]
        - minimum[2]
    )
    token_ids = lookup[keys]
    represented = token_ids >= 0
    token_ids = token_ids[represented]
    component_ids = labels[tuple(foreground[represented].T)].astype(np.int64)
    if not len(token_ids):
        return fractions, dominant, ratios
    pairs = np.stack((token_ids, component_ids), axis=1)
    unique, counts = np.unique(pairs, axis=0, return_counts=True)
    voxel_volume = float(np.prod(spacing))
    token_volume = float(np.prod(extent))
    fractions = (
        np.bincount(token_ids, minlength=len(coords)) * voxel_volume / token_volume
    ).astype(np.float32)
    order = np.lexsort((unique[:, 1], -counts, unique[:, 0]))
    sorted_pairs = unique[order]
    first = np.r_[True, sorted_pairs[1:, 0] != sorted_pairs[:-1, 0]]
    winners = sorted_pairs[first]
    dominant[winners[:, 0]] = winners[:, 1]
    ratios[winners[:, 0]] = (volumes[winners[:, 1] - 1] / token_volume).astype(
        np.float32
    )
    return fractions, dominant, ratios


def dominant_size_bins(
    dominant_components: np.ndarray, diameters_mm: Sequence[float]
) -> np.ndarray:
    components = np.asarray(dominant_components, dtype=np.int64)
    diameters = np.asarray(diameters_mm, dtype=np.float64)
    if components.min(initial=0) < 0 or components.max(initial=0) > len(diameters):
        raise ValueError("component IDs and diameter table differ")
    result = np.zeros(components.shape, dtype=np.uint8)
    positive = components > 0
    if np.any(positive):
        result[positive] = np.asarray(
            [size_bin_index(x) + 1 for x in diameters[components[positive] - 1]],
            dtype=np.uint8,
        )
    return result


def bin_counts(diameters_mm: Iterable[float]) -> np.ndarray:
    result = np.zeros(len(SIZE_BIN_NAMES), dtype=np.int32)
    for value in diameters_mm:
        result[size_bin_index(float(value))] += 1
    return result
