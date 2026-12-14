"""Statistical helpers for hidden-token recovery."""

from __future__ import annotations

import numpy as np

from scripts.recovery_fit_helpers import SEED, _geometry

FOURIER_FEATURES = 256


FOURIER_SCALE = 0.35


def _rich_position_design(rows: list[dict], train: np.ndarray) -> np.ndarray:
    """Random Fourier features of the geometry covariates.

    A 256-dimensional random Fourier expansion approximates an RBF kernel on the
    numeric geometry inputs, so the floor is a strong nonparametric position and
    mask-geometry model at capacity comparable to the 768-dimensional levels. The
    projection is drawn from a fixed seed and the standardisation is fitted on the
    outer training partition only.
    """
    raw = _geometry(rows)
    numeric = raw[:, :-1].astype(np.float64)
    families = sorted({str(value) for value in raw[:, -1]})
    onehot = np.zeros((len(rows), len(families)))
    lookup = {name: index for index, name in enumerate(families)}
    for position, value in enumerate(raw[:, -1]):
        onehot[position, lookup[str(value)]] = 1.0
    centre = numeric[train].mean(axis=0)
    spread = numeric[train].std(axis=0)
    spread[spread < 1e-9] = 1.0
    scaled = (numeric - centre) / spread
    generator = np.random.default_rng(SEED)
    projection = generator.normal(
        scale=FOURIER_SCALE, size=(numeric.shape[1], FOURIER_FEATURES)
    )
    offset = generator.uniform(0.0, 2.0 * np.pi, size=FOURIER_FEATURES)
    fourier = np.sqrt(2.0 / FOURIER_FEATURES) * np.cos(scaled @ projection + offset)
    design = np.c_[scaled, fourier, onehot]
    mean = design[train].mean(axis=0)
    deviation = design[train].std(axis=0)
    deviation[deviation < 1e-9] = 1.0
    return ((design - mean) / deviation).astype(np.float32)
