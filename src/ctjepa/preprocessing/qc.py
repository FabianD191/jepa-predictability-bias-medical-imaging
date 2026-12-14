from __future__ import annotations

import math
from typing import Any


def evaluate_qc(
    geometry: dict[str, Any],
    foreground_fraction: float,
    global_stats: dict[str, float],
    body_stats: dict[str, float],
    config: dict[str, Any],
) -> tuple[str, list[str]]:
    flags: list[str] = []
    shape = geometry["canonicalized_source_shape_xyz"]
    spacing = geometry["canonicalized_source_spacing_xyz"]
    if geometry["original_z_extent_mm"] < float(config["min_z_extent_mm"]):
        flags.append("fov_z_extent_below_minimum")
    if shape[2] < int(config["min_original_slices"]):
        flags.append("original_slice_count_below_minimum")
    if spacing[2] > float(config["max_original_z_spacing_mm"]):
        flags.append("original_z_spacing_above_maximum")
    if max(spacing[0], spacing[1]) > float(config["max_original_inplane_spacing_mm"]):
        flags.append("original_inplane_spacing_above_maximum")
    if min(shape[0], shape[1]) < int(config["min_original_inplane_matrix"]):
        flags.append("original_inplane_matrix_below_minimum")
    low, high = map(float, config["foreground_fraction_range"])
    if not low <= foreground_fraction <= high:
        flags.append("foreground_fraction_outside_range")
    low, high = map(float, config["global_hu_median_range"])
    if (
        not math.isfinite(global_stats["median"])
        or not low <= global_stats["median"] <= high
    ):
        flags.append("global_hu_median_implausible")
    low, high = map(float, config["body_hu_median_range"])
    if (
        not math.isfinite(body_stats["median"])
        or not low <= body_stats["median"] <= high
    ):
        flags.append("body_hu_median_implausible")
    raw_nonfinite = float(geometry["raw_sampled_stats"]["nonfinite_fraction"])
    if raw_nonfinite > float(config["max_nonfinite_fraction"]):
        flags.append("nonfinite_voxels_present")
    return ("excluded" if flags else "included"), flags
