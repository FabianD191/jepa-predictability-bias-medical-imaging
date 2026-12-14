"""Shared numerical helpers for the manuscript analysis."""

from __future__ import annotations

import warnings

from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression


def fit_model(design, labels, indices, weights, penalty):
    for max_iter in (500, 2000):
        model = LogisticRegression(C=penalty, max_iter=max_iter, tol=1e-3, n_jobs=1)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)
            model.fit(design[indices], labels[indices], sample_weight=weights)
        if not any(issubclass(w.category, ConvergenceWarning) for w in caught):
            return model
    raise RuntimeError(
        f"Probe failed to converge at C={penalty}; review before interpreting results"
    )
