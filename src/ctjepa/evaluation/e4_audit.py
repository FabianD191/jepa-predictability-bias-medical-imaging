"""Exact score and activation-vector reductions for the frozen E4 audit."""

from __future__ import annotations

import torch


def deployed_l1_score_feature(
    residuals: torch.Tensor,
    raw_target_weights: torch.Tensor,
    region_voxel_weights: torch.Tensor,
) -> torch.Tensor:
    """Derivative of exact per-volume L1 under a region-weighted feature shift.

    ``residuals`` and ``raw_target_weights`` cover the complete target set for
    one volume. ``region_voxel_weights`` is zero outside target tokens occupied
    by the transformed region. The result has feature width D and includes the
    production feature mean and target-set normalization.
    """
    if residuals.ndim != 2 or raw_target_weights.ndim != 1:
        raise ValueError("residuals must be TD and target weights must be T")
    if (
        region_voxel_weights.ndim != 1
        or residuals.shape[0] != raw_target_weights.numel()
    ):
        raise ValueError("score inputs have incompatible target lengths")
    if region_voxel_weights.numel() != residuals.shape[0]:
        raise ValueError("region weights must cover the complete target set")
    region_mass = region_voxel_weights.sum()
    if not bool(region_mass > 0):
        raise ValueError("region has no target voxel mass")
    feature_width = residuals.shape[1]
    token_score = (
        residuals.sign()
        * (raw_target_weights / raw_target_weights.sum().clamp_min(1e-12))[:, None]
        / float(feature_width)
    )
    region_mix = region_voxel_weights / region_mass
    return (region_mix[:, None] * token_score).sum(dim=0)


def pooled_region_feature(
    features: torch.Tensor,
    region_voxel_weights: torch.Tensor,
) -> torch.Tensor:
    """Voxel-overlap-weighted feature mean for one transformed region."""
    if features.ndim != 2 or region_voxel_weights.ndim != 1:
        raise ValueError("features must be ND and weights must be N")
    if features.shape[0] != region_voxel_weights.numel():
        raise ValueError("feature and region lengths differ")
    mass = region_voxel_weights.sum()
    if not bool(mass > 0):
        raise ValueError("region has no represented voxel mass")
    return (features * (region_voxel_weights / mass)[:, None]).sum(dim=0)
