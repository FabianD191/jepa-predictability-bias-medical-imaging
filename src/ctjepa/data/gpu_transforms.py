"""GPU-side input preparation for raw int16 Stage4 volumes."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from ctjepa.data.affine import affine_theta_zyx

PATCH_SIZE_ZYX = (8, 16, 16)
# The RoPE coordinate unit in millimetres. This is deliberately independent of
# the configured token size: holding it fixed keeps the position space (and the
# 48-960 mm frequency ladder in ctjepa.models.rope) physical, so models trained
# at different token sizes remain comparable and transferable.
ROPE_UNIT_MM = 24.0
PATCH_SIZE_MM = ROPE_UNIT_MM  # retained name; equals the RoPE unit by default
WORKING_SPACING_ZYX = (3.0, 1.5, 1.5)
HU_WINDOWS = (
    (-1350.0, 150.0),
    (-160.0, 240.0),
    (-500.0, 1300.0),
)


@dataclass(frozen=True)
class PreparedTokens:
    channels: torch.Tensor
    body: torch.Tensor
    occupancy: torch.Tensor
    keep: torch.Tensor
    grid_coordinates_zyx: torch.Tensor
    coordinates_zyx: torch.Tensor
    grid_shape_zyx: tuple[int, int, int]
    # In-body token count. Reading it off the GPU per volume forced a pipeline
    # drain inside the model forward; the training loop fills this in with one
    # batched transfer per step instead. -1 means "not yet computed".
    token_count: int = -1


@dataclass(frozen=True)
class AugmentationConfig:
    enabled: bool = True
    rotation_degrees: float = 10.0
    scale_low: float = 0.9
    scale_high: float = 1.1
    translation_voxels: float = 5.0
    noise_probability: float = 0.25
    kernel_probability: float = 0.25
    gaussian_noise_std_hu: float = 8.0
    poisson_hu_scale: float = 2.0
    affine_convention: str = "xyz_correct"


def _end_padding(
    shape: tuple[int, int, int],
    multiples: tuple[int, int, int] = PATCH_SIZE_ZYX,
) -> tuple[int, int, int, int, int, int]:
    pads = [(-size) % multiple for size, multiple in zip(shape, multiples)]
    return (0, pads[2], 0, pads[1], 0, pads[0])


def cap_to_patch_window(
    image: torch.Tensor,
    body: torch.Tensor,
    *,
    patch_size_zyx: tuple[int, int, int] = PATCH_SIZE_ZYX,
    max_patches_per_axis: int | tuple[int, int, int] = 20,
    generator: torch.Generator | None = None,
    random_window: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, tuple[int, int, int]]:
    """Select at most 20 patches/axis without permuting ZYX geometry."""
    if image.ndim != 3 or image.shape != body.shape:
        raise ValueError("image and body must be matching ZYX tensors")
    maximum_grid = (
        (max_patches_per_axis,) * 3
        if isinstance(max_patches_per_axis, int)
        else max_patches_per_axis
    )
    if len(maximum_grid) != 3 or any(value < 1 for value in maximum_grid):
        raise ValueError("max_patches_per_axis must contain positive values")
    starts: list[int] = []
    slices: list[slice] = []
    for size, patch, cap in zip(image.shape, patch_size_zyx, maximum_grid):
        maximum = cap * patch
        excess = max(0, int(size) - maximum)
        if excess and random_window:
            start = int(
                torch.randint(
                    excess + 1,
                    (),
                    generator=generator,
                    device=image.device,
                ).item()
            )
        else:
            start = excess // 2
        starts.append(start)
        slices.append(slice(start, min(int(size), start + maximum)))
    selected = tuple(slices)
    return image[selected], body[selected], tuple(starts)


def pad_to_patch_grid(
    image: torch.Tensor,
    body: torch.Tensor,
    *,
    patch_size_zyx: tuple[int, int, int] = PATCH_SIZE_ZYX,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pad end-only with air/body-background as required by spec §3.1."""
    if image.ndim != 3 or image.shape != body.shape:
        raise ValueError("image and body must be matching ZYX tensors")
    padding = _end_padding(tuple(int(value) for value in image.shape), patch_size_zyx)
    return (
        F.pad(image, padding, value=-1024),
        F.pad(body, padding, value=0),
    )


def hu_windows(
    image: torch.Tensor,
    *,
    require_cuda: bool = True,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Apply the three binding HU windows and return channels in [0, 1].

    ``dtype`` may be bfloat16: the patch-embedding convolution runs under
    bfloat16 autocast and casts its input regardless, so storing the windowed
    channels at lower precision is numerically equivalent while halving the
    largest tensor in the input pipeline.
    """
    if require_cuda and not image.is_cuda:
        raise ValueError("HU windowing is a GPU transform")
    image = image.to(torch.float32)
    return torch.stack(
        [
            image.clamp(lower, upper).sub(lower).div(upper - lower)
            for lower, upper in HU_WINDOWS
        ],
        dim=0,
    ).to(dtype)


def patch_occupancy(
    body: torch.Tensor,
    *,
    patch_size_zyx: tuple[int, int, int] = PATCH_SIZE_ZYX,
) -> torch.Tensor:
    if body.ndim != 3:
        raise ValueError("body must be ZYX")
    pooled = F.avg_pool3d(
        body.to(torch.float32)[None, None],
        kernel_size=patch_size_zyx,
        stride=patch_size_zyx,
    )
    return pooled[0, 0]


def physical_patch_coordinates(
    occupancy: torch.Tensor,
    *,
    crop_start_zyx: tuple[int, int, int] = (0, 0, 0),
    patch_size_zyx: tuple[int, int, int] = PATCH_SIZE_ZYX,
    spacing_zyx: tuple[float, float, float] = WORKING_SPACING_ZYX,
    coordinate_unit_mm: float = PATCH_SIZE_MM,
    scale: float = 1.0,
) -> torch.Tensor:
    """Return body-bbox-relative patch centres in isotropic 24 mm units."""
    if occupancy.ndim != 3:
        raise ValueError("occupancy must be a ZYX patch grid")
    axes = [
        torch.arange(size, device=occupancy.device, dtype=torch.float32)
        for size in occupancy.shape
    ]
    coordinates = torch.stack(torch.meshgrid(*axes, indexing="ij"), dim=-1)
    occupied = torch.nonzero(occupancy > 0, as_tuple=False)
    if occupied.numel() == 0:
        raise ValueError("body has no occupied patches")
    bbox_min = occupied.amin(dim=0).to(torch.float32)
    if coordinate_unit_mm <= 0 or any(
        value <= 0 for value in (*patch_size_zyx, *spacing_zyx)
    ):
        raise ValueError("patch geometry must be positive")
    step_units = torch.tensor(
        [
            patch * spacing / coordinate_unit_mm
            for patch, spacing in zip(patch_size_zyx, spacing_zyx)
        ],
        device=occupancy.device,
        dtype=torch.float32,
    )
    crop_offset_patches = torch.tensor(
        [
            start * spacing / coordinate_unit_mm
            for start, spacing in zip(crop_start_zyx, spacing_zyx)
        ],
        device=occupancy.device,
        dtype=torch.float32,
    )
    # Translation is removed by the body-bbox origin; crop_offset is retained
    # explicitly so geometry tests can verify units even though RoPE is
    # translation invariant.
    absolute = coordinates * step_units + crop_offset_patches
    origin = bbox_min * step_units + crop_offset_patches
    return (absolute - origin) * float(scale)


def unit_patch_grid_coordinates(occupancy: torch.Tensor) -> torch.Tensor:
    """Return body-relative unit-grid coordinates for topological masking."""
    if occupancy.ndim != 3:
        raise ValueError("occupancy must be a ZYX patch grid")
    axes = [
        torch.arange(size, device=occupancy.device, dtype=torch.float32)
        for size in occupancy.shape
    ]
    coordinates = torch.stack(torch.meshgrid(*axes, indexing="ij"), dim=-1)
    occupied = torch.nonzero(occupancy > 0, as_tuple=False)
    if occupied.numel() == 0:
        raise ValueError("body has no occupied patches")
    return coordinates - occupied.amin(dim=0).to(torch.float32)


def sample_rope_scale(
    *,
    generator: torch.Generator | None,
    device: torch.device,
    training: bool,
    low: float = 0.75,
    high: float = 1.33,
) -> float:
    if not training:
        return 1.0
    return float(
        torch.empty((), device=device).uniform_(low, high, generator=generator).item()
    )


def prepare_volume(
    image: torch.Tensor,
    body: torch.Tensor,
    *,
    generator: torch.Generator | None = None,
    training: bool,
    require_cuda: bool = True,
    patch_size_zyx: tuple[int, int, int] = PATCH_SIZE_ZYX,
    spacing_zyx: tuple[float, float, float] = WORKING_SPACING_ZYX,
    max_patches_per_axis: int | tuple[int, int, int] = 20,
    coordinate_unit_mm: float = ROPE_UNIT_MM,
    channel_dtype: torch.dtype = torch.float32,
) -> PreparedTokens:
    """Cap, air-pad, window, and derive nonempty-token geometry."""
    image, body, crop_start = cap_to_patch_window(
        image,
        body,
        patch_size_zyx=patch_size_zyx,
        max_patches_per_axis=max_patches_per_axis,
        generator=generator,
        random_window=training,
    )
    image, body = pad_to_patch_grid(image, body, patch_size_zyx=patch_size_zyx)
    occupancy = patch_occupancy(body, patch_size_zyx=patch_size_zyx)
    scale = sample_rope_scale(
        generator=generator,
        device=image.device,
        training=training,
    )
    physical_coordinates = physical_patch_coordinates(
        occupancy,
        crop_start_zyx=crop_start,
        patch_size_zyx=patch_size_zyx,
        spacing_zyx=spacing_zyx,
        coordinate_unit_mm=coordinate_unit_mm,
        scale=1.0,
    )
    return PreparedTokens(
        channels=hu_windows(image, require_cuda=require_cuda, dtype=channel_dtype),
        body=body,
        occupancy=occupancy.flatten(),
        keep=occupancy.flatten() > 0,
        grid_coordinates_zyx=unit_patch_grid_coordinates(occupancy).reshape(-1, 3),
        coordinates_zyx=(physical_coordinates * scale).reshape(-1, 3),
        grid_shape_zyx=tuple(int(value) for value in occupancy.shape),
    )


def augment_image_body(
    image: torch.Tensor,
    body: torch.Tensor,
    *,
    config: AugmentationConfig = AugmentationConfig(),
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply one shared GPU transform; never flip or permute axes."""
    if not config.enabled:
        return image, body
    if not image.is_cuda or not body.is_cuda:
        raise ValueError("augmentation is a GPU transform")
    image = image.to(torch.float32)
    body_float = body.to(torch.float32)
    angle = (
        torch.empty((), device=image.device).uniform_(-1.0, 1.0)
        * config.rotation_degrees
        * torch.pi
        / 180.0
    )
    scale = torch.empty((), device=image.device).uniform_(
        config.scale_low, config.scale_high
    )
    translation = torch.empty(3, device=image.device).uniform_(
        -config.translation_voxels, config.translation_voxels
    )
    theta = affine_theta_zyx(
        tuple(int(value) for value in image.shape),
        angle_radians=angle,
        scale=scale,
        translation_zyx=translation,
        convention=config.affine_convention,
    )
    grid = F.affine_grid(theta, size=(1, 1, *image.shape), align_corners=False)
    image = (
        F.grid_sample(
            (image + 1024.0)[None, None],
            grid,
            mode="bilinear",
            padding_mode="zeros",
            align_corners=False,
        )[0, 0]
        - 1024.0
    )
    body_float = F.grid_sample(
        body_float[None, None],
        grid,
        mode="nearest",
        padding_mode="zeros",
        align_corners=False,
    )[0, 0]
    if float(torch.rand((), device=image.device)) < config.noise_probability:
        image = image + torch.randn_like(image) * config.gaussian_noise_std_hu
        photon = (image + 1024.0).clamp_min(0.0) / config.poisson_hu_scale
        image = torch.poisson(photon) * config.poisson_hu_scale - 1024.0
    if float(torch.rand((), device=image.device)) < config.kernel_probability:
        blurred = F.avg_pool3d(image[None, None], kernel_size=3, stride=1, padding=1)[
            0, 0
        ]
        if bool(torch.rand((), device=image.device) < 0.5):
            image = 0.75 * image + 0.25 * blurred
        else:
            image = image + 0.25 * (image - blurred)
    return image.clamp_(-1024.0, 3071.0), (body_float > 0.5).to(torch.uint8)


def maximum_padded_shape(
    prepared: list[PreparedTokens],
) -> tuple[int, int, int]:
    if not prepared:
        raise ValueError("empty prepared-volume list")
    return tuple(
        max(int(item.channels.shape[axis + 1]) for item in prepared)
        for axis in range(3)
    )


def stack_prepared_channels(prepared: list[PreparedTokens]) -> torch.Tensor:
    """Air-pad already-windowed channels to a common micro-batch shape."""
    maximum = maximum_padded_shape(prepared)
    values: list[torch.Tensor] = []
    # Air maps to 0 in all three configured windows.
    for item in prepared:
        shape = tuple(int(value) for value in item.channels.shape[1:])
        padding = (
            0,
            maximum[2] - shape[2],
            0,
            maximum[1] - shape[1],
            0,
            maximum[0] - shape[0],
        )
        values.append(F.pad(item.channels, padding, value=0.0))
    return torch.stack(values)
