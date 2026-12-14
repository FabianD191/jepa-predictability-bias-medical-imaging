"""Corrected partial 3-D RoPE for isotropic 24 mm CT patches.

The split follows V-JEPA 2's ``2 * ((head_dim // 3) // 2)`` allocation per
axis (Meta Platforms, MIT, inspected at commit
204698b45b3712590f06245fbfba32d3be539812). Unlike that checkpoint-compatibility
implementation, this code uses pairwise frequency interleaving and the
short physical ladder required by the project design.
"""

from __future__ import annotations

import math

import torch

# Periods are expressed in RoPE coordinate units, not in tokens. One unit is
# ``data.rope_unit_mm`` (24 mm), so this ladder spans 48 mm to 960 mm of anatomy
# regardless of the configured token size. Holding the ladder physical is what
# lets models trained at different token sizes share a position space.
SHORTEST_PERIOD_UNITS = 2.0
LONGEST_PERIOD_UNITS = 40.0
# Retained names for callers that predate the unit/token distinction.
SHORTEST_PERIOD_PATCHES = SHORTEST_PERIOD_UNITS
LONGEST_PERIOD_PATCHES = LONGEST_PERIOD_UNITS


def rope_layout(head_dim: int) -> dict[str, int]:
    if head_dim <= 0:
        raise ValueError("head_dim must be positive")
    pairs_per_axis = head_dim // 6
    rotated_dims = 6 * pairs_per_axis
    return {
        "head_dim": head_dim,
        "pairs_per_axis": pairs_per_axis,
        "rotated_dims": rotated_dims,
        "unrotated_dims": head_dim - rotated_dims,
    }


def frequency_ladder(
    pairs_per_axis: int,
    *,
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Angular frequencies with periods spanning exactly 2 to 40 coordinate units."""
    if pairs_per_axis < 1:
        raise ValueError("at least one pair per axis is required")
    high = 2.0 * math.pi / SHORTEST_PERIOD_UNITS
    low = 2.0 * math.pi / LONGEST_PERIOD_UNITS
    if pairs_per_axis == 1:
        return torch.tensor([high], device=device, dtype=dtype)
    return torch.logspace(
        math.log10(high),
        math.log10(low),
        pairs_per_axis,
        device=device,
        dtype=dtype,
    )


def _rotate_axis(values: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
    """Rotate an even-width slice, pairing adjacent features."""
    pairs = values.shape[-1] // 2
    frequencies = frequency_ladder(pairs, device=values.device, dtype=torch.float32)
    angles = positions.to(torch.float32).unsqueeze(-1) * frequencies
    cosine = angles.cos().to(values.dtype)
    sine = angles.sin().to(values.dtype)
    paired = values.reshape(*values.shape[:-1], pairs, 2)
    first, second = paired.unbind(dim=-1)
    rotated = torch.stack(
        (first * cosine - second * sine, first * sine + second * cosine),
        dim=-1,
    )
    return rotated.flatten(-2)


def apply_partial_rope_3d(
    values: torch.Tensor,
    coordinates_zyx_patch_units: torch.Tensor,
) -> torch.Tensor:
    """Apply equal Z/Y/X rotations and preserve the final content dimensions.

    ``values`` has shape ``(..., tokens, head_dim)`` and coordinates have shape
    ``(..., tokens, 3)``. Broadcast dimensions before ``tokens`` are supported.
    """
    if coordinates_zyx_patch_units.shape[-1] != 3:
        raise ValueError("coordinates must end in Z,Y,X")
    if values.shape[-2] != coordinates_zyx_patch_units.shape[-2]:
        raise ValueError("token and coordinate lengths differ")
    layout = rope_layout(values.shape[-1])
    axis_width = 2 * layout["pairs_per_axis"]
    pieces: list[torch.Tensor] = []
    offset = 0
    for axis in range(3):
        axis_values = values[..., offset : offset + axis_width]
        pieces.append(_rotate_axis(axis_values, coordinates_zyx_patch_units[..., axis]))
        offset += axis_width
    if offset < values.shape[-1]:
        pieces.append(values[..., offset:])
    return torch.cat(pieces, dim=-1)
