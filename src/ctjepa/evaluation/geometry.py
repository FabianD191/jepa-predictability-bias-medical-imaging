"""Physical-coordinate helpers; downstream code must not use patch indices."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from ctjepa.evaluation.contracts import COORDINATE_FRAME


def _triple(values: Sequence[float | int], name: str) -> np.ndarray:
    result = np.asarray(values)
    if result.shape != (3,):
        raise ValueError(f"{name} must have three ZYX values")
    return result


@dataclass(frozen=True)
class TokenGeometry:
    spacing_xyz: tuple[float, float, float]
    patch_size_zyx: tuple[int, int, int]
    coordinate_frame: str = COORDINATE_FRAME

    def __post_init__(self) -> None:
        spacing = np.asarray(self.spacing_xyz, dtype=np.float64)
        patch = np.asarray(self.patch_size_zyx, dtype=np.int64)
        if spacing.shape != (3,) or np.any(spacing <= 0):
            raise ValueError("spacing_xyz must contain three positive values")
        if patch.shape != (3,) or np.any(patch <= 0):
            raise ValueError("patch_size_zyx must contain three positive integers")
        if self.coordinate_frame != COORDINATE_FRAME:
            raise ValueError(f"unsupported coordinate frame {self.coordinate_frame!r}")

    @property
    def token_extent_mm(self) -> np.ndarray:
        spacing_zyx = np.asarray(self.spacing_xyz[::-1], dtype=np.float64)
        return (np.asarray(self.patch_size_zyx, dtype=np.float64) * spacing_zyx)[
            ::-1
        ].astype(np.float32)

    def occupied_centres_mm(
        self,
        *,
        grid_shape_zyx: Sequence[int],
        keep: np.ndarray,
        crop_start_zyx: Sequence[int],
        window_start_zyx: Sequence[int] = (0, 0, 0),
    ) -> np.ndarray:
        """Centres in canonical patient XYZ mm, restoring crop/window offsets."""
        shape = _triple(grid_shape_zyx, "grid_shape_zyx").astype(np.int64)
        patch = np.asarray(self.patch_size_zyx, dtype=np.int64)
        crop = _triple(crop_start_zyx, "crop_start_zyx").astype(np.float64)
        window = _triple(window_start_zyx, "window_start_zyx").astype(np.float64)
        keep = np.asarray(keep, dtype=bool).reshape(-1)
        if keep.size != int(np.prod(shape)):
            raise ValueError("keep length does not match token grid")
        indices = np.stack(
            np.meshgrid(*(np.arange(n) for n in shape), indexing="ij"), axis=-1
        )
        centres = crop + window + (indices.reshape(-1, 3) + 0.5) * patch
        spacing_zyx = np.asarray(self.spacing_xyz[::-1], dtype=np.float64)
        return (centres[keep] * spacing_zyx)[..., ::-1].astype(np.float32)


def points_inside_token_boxes(
    points_mm: np.ndarray, coords_mm: np.ndarray, token_extent_mm: np.ndarray
) -> np.ndarray:
    points = np.asarray(points_mm, dtype=np.float64)
    coords = np.asarray(coords_mm, dtype=np.float64)
    extent = np.asarray(token_extent_mm, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("points_mm must be (M,3)")
    if coords.ndim != 2 or coords.shape[1] != 3 or extent.shape != (3,):
        raise ValueError("invalid token geometry")
    return np.all(
        np.abs(points[:, None, :] - coords[None, :, :]) <= extent / 2, axis=-1
    )
