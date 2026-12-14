"""Convergence-checked linear probes for token-level evaluation.

LBFGS is sensitive to coordinate-wise feature scale; fitting it directly to
the raw vectors made its iteration limit, rather than the data, determine
several production results. This helper fits the scaler on
the training fold only and treats failure to converge as an error so a partial
probe can never be silently reported as final.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class StandardizedLogisticProbe:
    """A fold-local standardizer and its converged logistic estimator."""

    scaler: Any
    estimator: Any
    iterations: int

    def decision_function_owned(self, features: np.ndarray) -> np.ndarray:
        """Score an owned float array, standardising it in place."""

        values = np.asarray(features, dtype=np.float32)
        if values.ndim != 2:
            raise ValueError("token features must be a two-dimensional array")
        self.scaler.transform(values, copy=False)
        return self.estimator.decision_function(values)


def fit_standardized_logistic(
    features_owned: np.ndarray,
    targets: np.ndarray,
    *,
    max_iterations: int,
    seed: int,
    class_weight: str | dict[Any, float] | None = "balanced",
) -> StandardizedLogisticProbe:
    """Fit a fold-standardised logistic probe and require convergence.

    ``features_owned`` is transformed in place to keep peak memory bounded.
    Production callers pass a copy of the fold's training rows.
    """

    from sklearn.exceptions import ConvergenceWarning
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    values = np.asarray(features_owned, dtype=np.float32)
    labels = np.asarray(targets)
    if values.ndim != 2:
        raise ValueError("token features must be a two-dimensional array")
    if labels.ndim != 1 or labels.shape[0] != values.shape[0]:
        raise ValueError("targets must be one-dimensional and aligned with features")
    if max_iterations < 1:
        raise ValueError("max_iterations must be positive")

    scaler = StandardScaler(copy=False)
    scaler.fit_transform(values)
    estimator = LogisticRegression(
        C=1.0,
        class_weight=class_weight,
        max_iter=max_iterations,
        random_state=seed,
        solver="lbfgs",
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        estimator.fit(values, labels)
    failures = [
        item for item in caught if issubclass(item.category, ConvergenceWarning)
    ]
    iterations = int(np.max(estimator.n_iter_))
    if failures:
        raise RuntimeError(
            "standardized token logistic probe did not converge after "
            f"{iterations}/{max_iterations} iterations"
        )
    return StandardizedLogisticProbe(scaler, estimator, iterations)
