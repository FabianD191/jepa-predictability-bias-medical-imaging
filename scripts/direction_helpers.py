#!/usr/bin/env python3
"""Training-fold-only logistic probe and raw-feature direction helpers."""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

CS = (0.01, 0.1, 1.0, 10.0)
SEED = 20260824


def _fit(x: np.ndarray, y: np.ndarray, c: float):
    scaler = StandardScaler().fit(x)
    model = LogisticRegression(
        C=c, penalty="l2", solver="lbfgs", max_iter=3000, random_state=SEED
    )
    model.fit(scaler.transform(x), y)
    return scaler, model


def _inner_c(
    x: np.ndarray, y: np.ndarray, folds: np.ndarray, multiclass: bool
) -> float:
    values = {}
    for c in CS:
        scores = []
        for fold in sorted(np.unique(folds)):
            train, valid = folds != fold, folds == fold
            if len(np.unique(y[train])) < 2:
                continue
            scaler, model = _fit(x[train], y[train], c)
            probability = model.predict_proba(scaler.transform(x[valid]))
            if multiclass:
                local = [
                    roc_auc_score(y[valid] == label, probability[:, index])
                    for index, label in enumerate(model.classes_)
                    if np.unique(y[valid] == label).size == 2
                ]
                if local:
                    scores.append(float(np.mean(local)))
            elif np.unique(y[valid]).size == 2:
                scores.append(float(roc_auc_score(y[valid], probability[:, 1])))
        values[c] = float(np.mean(scores)) if scores else float("-inf")
    return max(CS, key=lambda c: (values[c], -abs(np.log10(c))))


def _direction(
    scaler: StandardScaler, model: LogisticRegression, index: int
) -> np.ndarray:
    value = model.coef_[index].astype(np.float64) / scaler.scale_
    return value / max(np.linalg.norm(value), 1e-12)
