from __future__ import annotations

import numpy as np
from scipy import ndimage


def _disk(radius_pixels: int) -> np.ndarray:
    y, x = np.ogrid[
        -radius_pixels : radius_pixels + 1, -radius_pixels : radius_pixels + 1
    ]
    return (x * x + y * y) <= radius_pixels * radius_pixels


def make_body_mask(
    image_zyx: np.ndarray,
    spacing_xyz: tuple[float, float, float],
    threshold_hu: float,
    close_radius_mm: float,
    table_disconnect_erosion_mm: float,
    fill_holes_per_slice: bool,
    keep_largest_3d_component: bool,
) -> np.ndarray:
    if image_zyx.ndim != 3:
        raise ValueError("body-mask input must be 3D in zyx order")
    mask = image_zyx > threshold_hu
    radius = max(1, int(round(close_radius_mm / min(spacing_xyz[:2]))))
    structure = _disk(radius)
    for z_index in range(mask.shape[0]):
        plane = ndimage.binary_closing(mask[z_index], structure=structure)
        if fill_holes_per_slice:
            plane = ndimage.binary_fill_holes(plane)
        mask[z_index] = plane
    if keep_largest_3d_component and mask.any():
        candidate = mask
        erosion_radius = max(
            0, int(round(table_disconnect_erosion_mm / min(spacing_xyz[:2])))
        )
        if erosion_radius:
            erosion_structure = _disk(erosion_radius)
            core = np.zeros_like(mask)
            for z_index in range(mask.shape[0]):
                core[z_index] = ndimage.binary_erosion(
                    mask[z_index], structure=erosion_structure
                )
            if core.any():
                candidate = core
        labels, count = ndimage.label(
            candidate, structure=ndimage.generate_binary_structure(3, 1)
        )
        sizes = np.bincount(labels.reshape(-1))
        sizes[0] = 0
        if count:
            largest_core = labels == int(sizes.argmax())
            if erosion_radius and candidate is not mask:
                restored = np.zeros_like(mask)
                for z_index in range(mask.shape[0]):
                    restored[z_index] = ndimage.binary_dilation(
                        largest_core[z_index], structure=erosion_structure
                    )
                    if fill_holes_per_slice:
                        restored[z_index] = ndimage.binary_fill_holes(restored[z_index])
                mask = restored & mask
            else:
                mask = largest_core
    return np.asarray(mask, dtype=np.uint8)


def body_bbox_zyx(mask: np.ndarray) -> list[int] | None:
    locations = np.argwhere(mask)
    if locations.size == 0:
        return None
    lower = locations.min(axis=0)
    upper = locations.max(axis=0) + 1
    return [int(x) for x in (*lower, *upper)]
