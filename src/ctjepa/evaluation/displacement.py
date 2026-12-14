"""Matched-region feature decoding, displacement and resampling helpers."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

FEATURE_WIDTH = 768


def decode_feature(payload: bytes, width: int = FEATURE_WIDTH) -> np.ndarray:
    """Decode one stored float16 feature blob to float64."""
    if not isinstance(payload, (bytes, bytearray, memoryview)):
        raise TypeError("feature payload must be raw bytes")
    if len(payload) != 2 * width:
        raise ValueError(
            f"feature payload has {len(payload)} bytes, expected {2 * width}"
        )
    return np.frombuffer(payload, dtype="<f2", count=width).astype(np.float64)


def unit(direction: Sequence[float]) -> np.ndarray:
    """Return the L2-normalised direction, guarding a degenerate norm."""
    vector = np.asarray(direction, dtype=np.float64)
    if vector.ndim != 1:
        raise ValueError("direction must be one-dimensional")
    norm = float(np.linalg.norm(vector))
    if norm <= 1e-12:
        raise ValueError("direction has effectively zero norm")
    return vector / norm


def equivalence_residual(
    predicted: np.ndarray,
    teacher: np.ndarray,
    direction: np.ndarray,
    stored_signed_error: float,
) -> float:
    """Absolute gap between a recomputed and a stored signed projection.

    The Phase 4 audit stores ``projected_error_signed`` as the
    transformed-voxel-weighted mean of ``(prediction - teacher) . v`` over the
    region's target tokens, and stores the pooled prediction under the same
    weights.  The Phase 3 teacher cache pools the teacher target under those
    same weights.  Pooling is linear, so the two routes must agree up to the
    float16 round trip.  A failure here means the join, the pooling assumption,
    or the direction indexing is wrong.
    """
    recomputed = float((predicted - teacher) @ direction)
    return abs(recomputed - float(stored_signed_error))


def shrinkage_slope(
    teacher_contrast: Sequence[float],
    predicted_contrast: Sequence[float],
) -> float:
    """Origin-constrained regression slope of predicted on teacher contrast.

    ``1.0`` means the predictor reproduces the teacher's pathology-versus-control
    contrast; ``0.0`` means it ignores it and returns the same feature for both
    roles.  A ratio of aggregates is used rather than a mean of per-pair ratios
    because the teacher contrast is near zero for many pairs.
    """
    x = np.asarray(teacher_contrast, dtype=np.float64)
    y = np.asarray(predicted_contrast, dtype=np.float64)
    if x.shape != y.shape or x.ndim != 1:
        raise ValueError("contrast arrays must be one-dimensional and aligned")
    if not x.size:
        raise ValueError("shrinkage slope needs at least one pair")
    denominator = float(np.sum(x * x))
    if denominator <= 1e-30:
        raise ValueError("teacher contrast has no variation")
    return float(np.sum(x * y) / denominator)


def vector_shrinkage_slope(
    teacher_contrast: np.ndarray,
    predicted_contrast: np.ndarray,
) -> float:
    """Whole-feature analogue of :func:`shrinkage_slope`.

    Pairs are stacked as rows of a ``(pairs, width)`` matrix and the slope is
    ``<dZhat, dZ> / <dZ, dZ>`` over all coordinates jointly.
    """
    x = np.asarray(teacher_contrast, dtype=np.float64)
    y = np.asarray(predicted_contrast, dtype=np.float64)
    if x.shape != y.shape or x.ndim != 2:
        raise ValueError("vector contrasts must be aligned (pairs, width) matrices")
    denominator = float(np.sum(x * x))
    if denominator <= 1e-30:
        raise ValueError("teacher contrast has no variation")
    return float(np.sum(x * y) / denominator)


def kappa_target(
    teacher: np.ndarray,
    deployed: np.ndarray,
    baseline: np.ndarray,
    weights: Sequence[float] | None = None,
) -> dict[str, float]:
    """Context-explainable fraction of target variation.

    ``kappa_target = 1 - E||Z - Zhat||^2 / E||Z - f_B||^2`` where ``f_B`` is a
    cross-fitted context-free baseline built from mask and geometry only.  The
    estimand is a lower bound on ``[R*(B) - R*(U)] / R*(B)`` because the deployed
    predictor is not the raw-context Bayes predictor.  Negative finite-sample
    values are returned rather than truncated: they mean the deployed prediction
    was worse than the geometry-only baseline on those rows.

    Accepts ``(rows, width)`` matrices or ``(rows,)`` vectors, so the same
    function serves the full 768-dimensional estimand and its one-dimensional
    lesion-axis restriction.
    """
    z = np.atleast_2d(np.asarray(teacher, dtype=np.float64).T).T
    zhat = np.atleast_2d(np.asarray(deployed, dtype=np.float64).T).T
    fb = np.atleast_2d(np.asarray(baseline, dtype=np.float64).T).T
    if not (z.shape == zhat.shape == fb.shape):
        raise ValueError("teacher, deployed and baseline arrays must be aligned")
    if not z.size:
        raise ValueError("kappa_target needs at least one row")
    weight = (
        np.ones(z.shape[0])
        if weights is None
        else np.asarray(weights, dtype=np.float64)
    )
    if weight.shape != (z.shape[0],):
        raise ValueError("weights must have one entry per row")
    if float(weight.sum()) <= 0.0:
        raise ValueError("weights must have positive mass")
    deployed_risk = float(np.average(np.sum((z - zhat) ** 2, axis=1), weights=weight))
    baseline_risk = float(np.average(np.sum((z - fb) ** 2, axis=1), weights=weight))
    return {
        "baseline_risk": baseline_risk,
        "deployed_risk": deployed_risk,
        "absolute_risk_reduction": baseline_risk - deployed_risk,
        "kappa_target": (baseline_risk - deployed_risk) / max(baseline_risk, 1e-30),
    }


def group_bootstrap_indices(
    groups: Sequence[str],
    replicates: int,
    seed: int,
) -> list[np.ndarray]:
    """Cluster-resampled row indices, one array per replicate."""
    labels = np.asarray(groups)
    if labels.ndim != 1 or not labels.size:
        raise ValueError("groups must be a non-empty one-dimensional sequence")
    unique = np.unique(labels)
    lookup = {group: np.flatnonzero(labels == group) for group in unique}
    generator = np.random.default_rng(seed)
    draws = []
    for _ in range(int(replicates)):
        drawn = generator.choice(unique, unique.size, replace=True)
        draws.append(np.concatenate([lookup[group] for group in drawn]))
    return draws


def percentile_interval(values: Sequence[float]) -> list[float]:
    """Two-sided 95% percentile interval, ignoring non-finite replicates."""
    finite = np.asarray(
        [value for value in values if np.isfinite(value)], dtype=np.float64
    )
    if not finite.size:
        return [float("nan"), float("nan")]
    return [float(value) for value in np.percentile(finite, (2.5, 97.5))]


def bootstrap_p_value(values: Sequence[float], null_value: float = 0.0) -> float:
    """Two-sided cluster-bootstrap p-value against a point null."""
    finite = np.asarray(
        [value for value in values if np.isfinite(value)], dtype=np.float64
    )
    if not finite.size:
        return float("nan")
    below = float(np.mean(finite <= null_value))
    above = float(np.mean(finite >= null_value))
    return float(min(1.0, 2.0 * min(below, above)))


def null_separation(observed: float, null_values: Sequence[float]) -> dict[str, Any]:
    """Where an observed statistic sits relative to a null distribution."""
    finite = np.asarray(
        [value for value in null_values if np.isfinite(value)], dtype=np.float64
    )
    if not finite.size:
        return {
            "replicates": 0,
            "null_mean": float("nan"),
            "null_p95": float("nan"),
            "separated": False,
        }
    return {
        "replicates": int(finite.size),
        "null_mean": float(finite.mean()),
        "null_p05": float(np.percentile(finite, 5.0)),
        "null_p95": float(np.percentile(finite, 95.0)),
        "separated": bool(abs(observed) > np.percentile(np.abs(finite), 95.0)),
    }
