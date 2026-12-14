"""Geometry transforms shared by the stage3 benchmarks and stage4 builder."""

from __future__ import annotations

import math
from typing import Iterable

import numpy as np
import torch
import torch.nn.functional as F

from ctjepa.data.stage3 import CANONICAL_SPACING_ZYX, WORKING_SPACING_ZYX

PATCH_SIZE_ZYX = (8, 16, 16)
BODY_MARGIN_MM = 10.0


def resampled_shape(
    shape_zyx: Iterable[int],
    source_spacing_zyx: Iterable[float] = CANONICAL_SPACING_ZYX,
    target_spacing_zyx: Iterable[float] = WORKING_SPACING_ZYX,
) -> tuple[int, int, int]:
    return tuple(
        max(1, int(round(size * source / target)))
        for size, source, target in zip(
            shape_zyx, source_spacing_zyx, target_spacing_zyx
        )
    )


def resample_image_body(
    image: np.ndarray,
    body: np.ndarray,
    *,
    target_spacing_zyx: tuple[float, float, float] = WORKING_SPACING_ZYX,
) -> tuple[np.ndarray, np.ndarray]:
    """CPU resample of canonical ZYX image/body with binding interpolation modes."""
    if image.ndim != 3 or body.shape != image.shape:
        raise ValueError(
            f"expected matching 3-D arrays, got {image.shape=} {body.shape=}"
        )
    output_shape = resampled_shape(
        image.shape, CANONICAL_SPACING_ZYX, target_spacing_zyx
    )
    image_tensor = torch.from_numpy(np.ascontiguousarray(image)).to(torch.float32)[
        None, None
    ]
    body_tensor = torch.from_numpy(np.ascontiguousarray(body)).to(torch.float32)[
        None, None
    ]
    with torch.no_grad():
        image_resampled = F.interpolate(
            image_tensor,
            size=output_shape,
            mode="trilinear",
            align_corners=False,
        )[0, 0]
        body_resampled = F.interpolate(
            body_tensor,
            size=output_shape,
            mode="nearest",
        )[0, 0]
    return (
        image_resampled.round().clamp_(-32768, 32767).to(torch.int16).numpy(),
        (body_resampled != 0).to(torch.uint8).numpy(),
    )


def crop_to_body_margin(
    image: np.ndarray,
    body: np.ndarray,
    *,
    spacing_zyx: tuple[float, float, float] = WORKING_SPACING_ZYX,
    margin_mm: float = BODY_MARGIN_MM,
) -> tuple[np.ndarray, np.ndarray, tuple[int, int, int, int, int, int]]:
    occupied = np.argwhere(body != 0)
    if occupied.size == 0:
        raise ValueError("cannot crop an empty body mask")
    margin = np.asarray(
        [math.ceil(margin_mm / spacing) for spacing in spacing_zyx], dtype=np.int64
    )
    starts = np.maximum(occupied.min(axis=0) - margin, 0)
    stops = np.minimum(occupied.max(axis=0) + 1 + margin, body.shape)
    slices = tuple(slice(int(start), int(stop)) for start, stop in zip(starts, stops))
    bbox = tuple(int(value) for value in np.concatenate((starts, stops)))
    return (
        np.ascontiguousarray(image[slices]),
        np.ascontiguousarray(body[slices]),
        bbox,
    )


def padding_for_shape(
    shape_zyx: Iterable[int],
    multiples_zyx: tuple[int, int, int] = PATCH_SIZE_ZYX,
) -> tuple[tuple[int, int], tuple[int, int], tuple[int, int]]:
    """Return end-only padding; anatomy coordinates remain unchanged."""
    return tuple(
        (0, (-int(size)) % multiple) for size, multiple in zip(shape_zyx, multiples_zyx)
    )


def pad_to_patch_grid(
    image: np.ndarray,
    body: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, tuple[tuple[int, int], ...]]:
    padding = padding_for_shape(image.shape)
    return (
        np.pad(image, padding, mode="constant", constant_values=-1024),
        np.pad(body, padding, mode="constant", constant_values=0),
        padding,
    )
