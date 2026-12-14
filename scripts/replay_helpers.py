"""Shared numerical helpers for the manuscript analysis."""

from __future__ import annotations

import numpy as np
import torch
from ctjepa.evaluation.e3_replay import SPACING_ZYX, SUPPORT_RADII_MM

from scripts.teacher_features import CHECKPOINT as CHECKPOINT
from scripts.teacher_features import _load_model as _load_model


def _distance_support(
    distance: np.ndarray,
    support: np.ndarray | None,
    context: np.ndarray,
) -> dict[str, float | None]:
    visible = distance[context]
    finite = np.isfinite(visible)
    result: dict[str, float | None] = {
        "nearest_visible_mm": float(visible[finite].min()) if finite.any() else None,
        "nearest_visible_same_organ_mm": None,
    }
    if support is None:
        for radius in SUPPORT_RADII_MM:
            result[f"same_organ_support_{int(radius)}mm_mm3"] = None
        return result
    same = support[context] > 0
    if (same & finite).any():
        result["nearest_visible_same_organ_mm"] = float(visible[same & finite].min())
    for radius in SUPPORT_RADII_MM:
        selected = same & finite & (visible <= radius)
        result[f"same_organ_support_{int(radius)}mm_mm3"] = float(
            support[context][selected].sum() * np.prod(SPACING_ZYX)
        )
    return result


def _region_outcome(
    index: int,
    counts: torch.Tensor,
    direction: torch.Tensor,
    target_ids: torch.Tensor,
    target_slice: slice,
    audit,
) -> dict[str, float | int]:
    weights = counts[index, target_ids].to(torch.float32)
    selected = weights > 0
    weights = weights[selected]
    if not int(selected.sum()):
        raise RuntimeError("hidden-targeted region has no selected target token")
    normalized_occupancy = audit.normalized_occupancy_weights[target_slice][
        selected
    ].to(torch.float32)
    deployed_weights = weights * normalized_occupancy
    token_l1 = audit.token_l1[target_slice][selected].to(torch.float32)
    normalized_l1 = audit.dispersion_normalized_token_l1[target_slice][selected].to(
        torch.float32
    )
    residual = audit.feature_residuals[target_slice][selected].to(torch.float32)
    direction = direction.to(residual.device, residual.dtype)
    projected = residual @ direction
    denominator = deployed_weights.sum().clamp_min(1e-12)
    fill_denominator = weights.sum().clamp_min(1e-12)
    return {
        "deployed_l1": float((deployed_weights * token_l1).sum() / denominator),
        "dispersion_normalized_l1": float(
            (deployed_weights * normalized_l1).sum() / denominator
        ),
        "projected_error_absolute": float(
            (weights * projected.abs()).sum() / fill_denominator
        ),
        "projected_error_signed": float((weights * projected).sum() / fill_denominator),
        "target_region_tokens": int(selected.sum()),
        "target_region_voxels": int(weights.sum()),
        "target_occupancy_mean": float(
            (
                weights
                * audit.jepa.target_occupancy[target_slice][selected].to(torch.float32)
            ).sum()
            / fill_denominator
        ),
        "feature_dispersion": float(audit.feature_dispersion[target_slice][0]),
    }
