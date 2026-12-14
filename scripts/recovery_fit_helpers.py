"""Probe fitting helpers for hidden-token recovery."""

from __future__ import annotations

import math

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder, SplineTransformer, StandardScaler

SEED = 20260826


def _geometry(rows: list[dict]) -> np.ndarray:
    values = []
    for row in rows:
        values.append(
            [
                math.log1p(row["visible_token_budget"]),
                math.log1p(row["target_token_budget"]),
                row["position_z"],
                row["position_y"],
                row["position_x"],
                row["occupancy"],
                row["nearest_visible_mm"]
                if np.isfinite(row["nearest_visible_mm"])
                else 0.0,
                row["mask_family"],
            ]
        )
    return np.asarray(values, dtype=object)


def _baseline_design(rows: list[dict], train: np.ndarray) -> np.ndarray:
    raw = _geometry(rows)
    numeric = raw[:, :-1].astype(np.float64)
    spline = SplineTransformer(n_knots=4, degree=3, include_bias=False)
    scaler = StandardScaler()
    encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    spline.fit(numeric[train])
    expanded = spline.transform(numeric)
    scaler.fit(expanded[train])
    encoder.fit(raw[train][:, -1:])
    return np.c_[scaler.transform(expanded), encoder.transform(raw[:, -1:])].astype(
        np.float32
    )


def _feature_design(matrix: np.ndarray, train: np.ndarray) -> np.ndarray:
    scaler = StandardScaler()
    scaler.fit(matrix[train])
    return scaler.transform(matrix).astype(np.float32)


def _align(
    model: LogisticRegression, design: np.ndarray, classes: np.ndarray
) -> np.ndarray:
    raw = model.predict_proba(design)
    output = np.zeros((design.shape[0], classes.size))
    lookup = {label: index for index, label in enumerate(classes)}
    for position, label in enumerate(model.classes_):
        output[:, lookup[label]] = raw[:, position]
    return output
