"""Exact-distribution preprocessing and geometry summaries for E3.

The replay uses the deployed augmentation operations and draw order, while a
stable audit seed replaces the historical training RNG stream.  All spatial
arrays receive one shared affine and one shared random cap window.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage
from scipy.spatial import cKDTree

from ctjepa.data.affine import affine_theta_zyx
from ctjepa.data.gpu_transforms import (
    AugmentationConfig,
    PreparedTokens,
    _end_padding,
    hu_windows,
    patch_occupancy,
    physical_patch_coordinates,
    unit_patch_grid_coordinates,
)
from ctjepa.masks.sampler import SampleMask

SPACING_ZYX = (1.5, 1.0, 1.0)
PATCH_ZYX = (16, 24, 24)
MAXIMUM_GRID_ZYX = (20, 20, 20)
SUPPORT_RADII_MM = (24.0, 48.0, 96.0)


def stable_seed(namespace: str, value: str) -> int:
    payload = hashlib.sha256(f"{namespace}\0{value}".encode()).digest()
    return int.from_bytes(payload[:8], "little") % (2**31 - 1)


@dataclass(frozen=True)
class SpatialDraw:
    angle_radians: float
    scale: float
    translation_zyx: tuple[float, float, float]
    crop_start_zyx: tuple[int, int, int]
    rope_scale: float


@dataclass(frozen=True)
class ReplayCrop:
    prepared: PreparedTokens
    regions: torch.Tensor
    supports: torch.Tensor
    region_voxels_before_affine: torch.Tensor
    region_voxels_after_affine: torch.Tensor
    region_voxels_after_crop: torch.Tensor
    draw: SpatialDraw


def _draw_crop_starts(
    shape: Sequence[int],
    patch_size: Sequence[int],
    maximum_grid: Sequence[int],
    *,
    device: torch.device,
) -> tuple[int, int, int]:
    starts = []
    for size, patch, cap in zip(shape, patch_size, maximum_grid):
        excess = max(0, int(size) - int(patch) * int(cap))
        starts.append(
            int(torch.randint(excess + 1, (), device=device).item()) if excess else 0
        )
    return tuple(starts)


def replay_preprocessing(
    image: torch.Tensor,
    body: torch.Tensor,
    regions: torch.Tensor,
    supports: torch.Tensor,
    *,
    seed: int,
    include_intensity: bool,
    augmentation: AugmentationConfig = AugmentationConfig(),
    patch_size_zyx: tuple[int, int, int] = PATCH_ZYX,
    spacing_zyx: tuple[float, float, float] = SPACING_ZYX,
    maximum_grid_zyx: tuple[int, int, int] = MAXIMUM_GRID_ZYX,
    coordinate_unit_mm: float = 24.0,
) -> ReplayCrop:
    """Apply one frozen training-distribution draw to all supplied arrays."""
    if image.ndim != 3 or body.shape != image.shape:
        raise ValueError("image and body must be matching ZYX arrays")
    if regions.ndim != 4 or supports.ndim != 4:
        raise ValueError("regions and supports must be CZYX")
    if tuple(regions.shape[1:]) != tuple(image.shape) or tuple(
        supports.shape[1:]
    ) != tuple(image.shape):
        raise ValueError("all replay arrays must share the image grid")
    if not image.is_cuda:
        raise ValueError("Phase-3 replay is a GPU transform")
    device = image.device
    region_before = regions.flatten(1).sum(dim=1, dtype=torch.int64)
    devices = [
        device.index if device.index is not None else torch.cuda.current_device()
    ]
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(int(seed))
        torch.cuda.manual_seed(int(seed))
        angle = (
            torch.empty((), device=device).uniform_(-1.0, 1.0)
            * augmentation.rotation_degrees
            * torch.pi
            / 180.0
        )
        scale = torch.empty((), device=device).uniform_(
            augmentation.scale_low, augmentation.scale_high
        )
        translation = torch.empty(3, device=device).uniform_(
            -augmentation.translation_voxels, augmentation.translation_voxels
        )
        theta = affine_theta_zyx(
            tuple(int(value) for value in image.shape),
            angle_radians=angle,
            scale=scale,
            translation_zyx=translation,
            convention=augmentation.affine_convention,
        )
        grid = F.affine_grid(theta, size=(1, 1, *image.shape), align_corners=False)
        transformed_image = (
            F.grid_sample(
                (image.to(torch.float32) + 1024.0)[None, None],
                grid,
                mode="bilinear",
                padding_mode="zeros",
                align_corners=False,
            )[0, 0]
            - 1024.0
        )
        spatial = torch.cat(
            (
                body[None].to(torch.float32),
                regions.to(torch.float32),
                supports.to(torch.float32),
            ),
            dim=0,
        )
        transformed = F.grid_sample(
            spatial[None],
            grid,
            mode="nearest",
            padding_mode="zeros",
            align_corners=False,
        )[0]
        transformed_body = transformed[0] > 0.5
        stop_regions = 1 + regions.shape[0]
        transformed_regions = transformed[1:stop_regions] > 0.5
        transformed_supports = transformed[stop_regions:] > 0.5
        if include_intensity:
            if float(torch.rand((), device=device)) < augmentation.noise_probability:
                transformed_image = (
                    transformed_image
                    + torch.randn_like(transformed_image)
                    * augmentation.gaussian_noise_std_hu
                )
                photon = (transformed_image + 1024.0).clamp_min(
                    0.0
                ) / augmentation.poisson_hu_scale
                transformed_image = (
                    torch.poisson(photon) * augmentation.poisson_hu_scale - 1024.0
                )
            if float(torch.rand((), device=device)) < augmentation.kernel_probability:
                blurred = F.avg_pool3d(
                    transformed_image[None, None], kernel_size=3, stride=1, padding=1
                )[0, 0]
                if bool(torch.rand((), device=device) < 0.5):
                    transformed_image = 0.75 * transformed_image + 0.25 * blurred
                else:
                    transformed_image = transformed_image + 0.25 * (
                        transformed_image - blurred
                    )
        transformed_image = transformed_image.clamp_(-1024.0, 3071.0)
        region_after_affine = transformed_regions.flatten(1).sum(
            dim=1, dtype=torch.int64
        )
        starts = _draw_crop_starts(
            image.shape, patch_size_zyx, maximum_grid_zyx, device=device
        )
        stops = tuple(
            min(int(size), start + int(patch) * int(cap))
            for size, start, patch, cap in zip(
                image.shape, starts, patch_size_zyx, maximum_grid_zyx
            )
        )
        selected = tuple(slice(start, stop) for start, stop in zip(starts, stops))
        transformed_image = transformed_image[selected]
        transformed_body = transformed_body[selected]
        transformed_regions = transformed_regions[(slice(None), *selected)]
        transformed_supports = transformed_supports[(slice(None), *selected)]
        region_after_crop = transformed_regions.flatten(1).sum(dim=1, dtype=torch.int64)
        padding = _end_padding(
            tuple(int(value) for value in transformed_image.shape), patch_size_zyx
        )
        transformed_image = F.pad(transformed_image, padding, value=-1024)
        transformed_body = F.pad(transformed_body, padding, value=0)
        transformed_regions = F.pad(transformed_regions, padding, value=0)
        transformed_supports = F.pad(transformed_supports, padding, value=0)
        occupancy_grid = patch_occupancy(
            transformed_body, patch_size_zyx=patch_size_zyx
        )
        rope_scale = float(torch.empty((), device=device).uniform_(0.75, 1.33).item())
        physical = physical_patch_coordinates(
            occupancy_grid,
            crop_start_zyx=starts,
            patch_size_zyx=patch_size_zyx,
            spacing_zyx=spacing_zyx,
            coordinate_unit_mm=coordinate_unit_mm,
            scale=1.0,
        )
        prepared = PreparedTokens(
            channels=hu_windows(
                transformed_image,
                require_cuda=True,
                dtype=torch.bfloat16,
            ),
            body=transformed_body.to(torch.uint8),
            occupancy=occupancy_grid.flatten(),
            keep=occupancy_grid.flatten() > 0,
            grid_coordinates_zyx=unit_patch_grid_coordinates(occupancy_grid).reshape(
                -1, 3
            ),
            coordinates_zyx=(physical * rope_scale).reshape(-1, 3),
            grid_shape_zyx=tuple(int(value) for value in occupancy_grid.shape),
        )
    return ReplayCrop(
        prepared=prepared,
        regions=transformed_regions,
        supports=transformed_supports,
        region_voxels_before_affine=region_before,
        region_voxels_after_affine=region_after_affine,
        region_voxels_after_crop=region_after_crop,
        draw=SpatialDraw(
            angle_radians=float(angle),
            scale=float(scale),
            translation_zyx=tuple(float(value) for value in translation.tolist()),
            crop_start_zyx=starts,
            rope_scale=rope_scale,
        ),
    )


def token_counts(
    masks_czyx: torch.Tensor,
    *,
    patch_size_zyx: tuple[int, int, int] = PATCH_ZYX,
) -> torch.Tensor:
    """Return exact foreground voxel counts per flattened patch token."""
    if masks_czyx.ndim != 4:
        raise ValueError("token_counts expects CZYX masks")
    if masks_czyx.shape[0] == 0:
        grid = tuple(
            int(size) // int(patch)
            for size, patch in zip(masks_czyx.shape[1:], patch_size_zyx)
        )
        return torch.zeros(
            (0, math.prod(grid)), dtype=torch.int64, device=masks_czyx.device
        )
    pooled = F.avg_pool3d(
        masks_czyx[:, None].to(torch.float32),
        kernel_size=patch_size_zyx,
        stride=patch_size_zyx,
    )[:, 0]
    return (
        (pooled * float(math.prod(patch_size_zyx))).round().to(torch.int64).flatten(1)
    )


def region_token_distances_mm(
    region_czyx: torch.Tensor,
    kept_flat_indices: torch.Tensor,
    *,
    patch_size_zyx: tuple[int, int, int] = PATCH_ZYX,
    spacing_zyx: tuple[float, float, float] = SPACING_ZYX,
    neighbours: int = 64,
) -> np.ndarray:
    """Boundary-to-token-box distances for each region and kept token.

    Candidate boundary points are selected by a 64-neighbour centre query and
    then evaluated against the physical token box.  Overlapping tokens are set
    exactly to zero.  This avoids materialising one full distance transform per
    entity while retaining sub-token boundary geometry.
    """
    masks = region_czyx.detach().to("cpu").numpy().astype(bool, copy=False)
    grid_shape = np.asarray(masks.shape[1:]) // np.asarray(patch_size_zyx)
    flat = kept_flat_indices.detach().to("cpu").numpy().astype(np.int64)
    grid = np.column_stack(np.unravel_index(flat, tuple(grid_shape)))
    patch_mm = np.asarray(patch_size_zyx, dtype=float) * np.asarray(spacing_zyx)
    low = grid * patch_mm
    high = low + patch_mm
    centres = (low + high) * 0.5
    counts = token_counts(region_czyx, patch_size_zyx=patch_size_zyx)
    counts = counts[:, kept_flat_indices].detach().to("cpu").numpy()
    output = np.full((len(masks), len(flat)), np.nan, dtype=np.float32)
    structure = np.ones((3, 3, 3), dtype=bool)
    for row, mask in enumerate(masks):
        if not mask.any():
            continue
        boundary = mask & ~ndimage.binary_erosion(
            mask, structure=structure, border_value=0
        )
        points = (np.argwhere(boundary) + 0.5) * np.asarray(spacing_zyx)
        tree = cKDTree(points)
        k = min(int(neighbours), len(points))
        _, ids = tree.query(centres, k=k)
        ids = np.asarray(ids)
        if ids.ndim == 1:
            ids = ids[:, None]
        candidates = points[ids]
        delta = np.maximum(
            np.maximum(low[:, None] - candidates, candidates - high[:, None]), 0.0
        )
        values = np.sqrt(np.square(delta).sum(axis=-1)).min(axis=1)
        values[counts[row] > 0] = 0.0
        output[row] = values.astype(np.float32)
    return output


def exposure_state(
    region_counts: torch.Tensor,
    context: torch.Tensor,
    target: torch.Tensor,
) -> tuple[str, int, int]:
    """Classify one retained region using exact voxel mass in kept tokens."""
    total = int(region_counts.sum())
    visible = int(region_counts[context].sum())
    targeted = int(region_counts[target].sum())
    if total == 0:
        return "hidden_untargeted", visible, targeted
    if visible == total:
        return "fully_visible", visible, targeted
    if visible > 0:
        return "partially_visible", visible, targeted
    if targeted > 0:
        return "fully_hidden_targeted", visible, targeted
    return "fully_hidden_untargeted", visible, targeted


def mask_distance_support(
    distance_by_token_mm: np.ndarray,
    support_counts: np.ndarray,
    mask: SampleMask,
    *,
    voxel_volume_mm3: float = 1.5,
    radii_mm: Sequence[float] = SUPPORT_RADII_MM,
) -> dict[str, float | None]:
    context = mask.context_indices.detach().to("cpu").numpy().astype(np.int64)
    distance = distance_by_token_mm[context]
    finite = np.isfinite(distance)
    result: dict[str, float | None] = {
        "nearest_visible_mm": float(distance[finite].min()) if finite.any() else None
    }
    same = support_counts[context] > 0
    result["nearest_visible_same_organ_mm"] = (
        float(distance[same & finite].min()) if (same & finite).any() else None
    )
    for radius in radii_mm:
        selected = same & finite & (distance <= float(radius))
        result[f"same_organ_support_within_{int(radius)}mm_mm3"] = float(
            support_counts[context][selected].sum() * voxel_volume_mm3
        )
    return result
