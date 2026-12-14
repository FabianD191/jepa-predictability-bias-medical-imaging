"""Coordinate-safe helpers for 3-D CT affine augmentation."""

from __future__ import annotations

import torch


def affine_theta_zyx(
    shape_zyx: tuple[int, int, int],
    *,
    angle_radians: torch.Tensor,
    scale: torch.Tensor,
    translation_zyx: torch.Tensor,
    convention: str,
) -> torch.Tensor:
    """Build a PyTorch 3-D affine matrix from explicit ZYX voxel geometry.

    PyTorch ``affine_grid`` matrices are ordered XYZ even though CT tensors are
    stored ZYX. ``xyz_correct`` rotates in the axial XY plane and maps voxel translations
    into the affine matrix in XYZ order.
    """
    if len(shape_zyx) != 3 or any(value <= 0 for value in shape_zyx):
        raise ValueError("shape_zyx must contain three positive values")
    if translation_zyx.shape != (3,):
        raise ValueError("translation_zyx must contain three values")
    if convention != "xyz_correct":
        raise ValueError("the manuscript affine convention is xyz_correct")

    cosine = torch.cos(angle_radians) / scale
    sine = torch.sin(angle_radians) / scale
    theta = torch.zeros((1, 3, 4), device=angle_radians.device, dtype=torch.float32)
    # affine_grid coordinates are X,Y,Z. Axial in-plane rotation is the X/Y
    # block, while the Z coordinate remains independent.
    theta[0, 0, 0] = cosine
    theta[0, 0, 1] = -sine
    theta[0, 1, 0] = sine
    theta[0, 1, 1] = cosine
    theta[0, 2, 2] = 1.0 / scale
    shape_xyz = torch.tensor(
        shape_zyx[::-1], device=angle_radians.device, dtype=torch.float32
    )
    theta[0, :, 3] = 2.0 * translation_zyx.flip(0) / shape_xyz
    return theta
