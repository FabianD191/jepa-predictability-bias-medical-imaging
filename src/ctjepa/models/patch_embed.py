"""Raw-HU GPU patch embedding and nonempty-token packing."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from ctjepa.data.gpu_transforms import (
    PATCH_SIZE_ZYX,
    PreparedTokens,
    stack_prepared_channels,
)
from ctjepa.models.vit3d import cu_seqlens_from_lengths


@dataclass(frozen=True)
class PackedPatchTokens:
    tokens: torch.Tensor
    grid_coordinates: torch.Tensor
    coordinates: torch.Tensor
    occupancy: torch.Tensor
    lengths: list[int]
    cu_seqlens: torch.Tensor
    max_seqlen: int

    @property
    def slices(self) -> list[slice]:
        # Derived from the Python lengths, never from the device tensor: this
        # property is read several times per step.
        result: list[slice] = []
        offset = 0
        for length in self.lengths:
            result.append(slice(offset, offset + length))
            offset += length
        return result


@dataclass(frozen=True)
class PackedGeometry:
    """Token geometry for a micro-batch, derived without touching the encoder.

    Masks, RoPE coordinates and occupancy all come from the prepared volumes, so
    they can be built before any embedding runs. That ordering is what lets the
    student embed only its context tokens.
    """

    grid_coordinates: torch.Tensor
    coordinates: torch.Tensor
    occupancy: torch.Tensor
    lengths: list[int]
    cu_seqlens: torch.Tensor
    max_seqlen: int

    @property
    def slices(self) -> list[slice]:
        result: list[slice] = []
        offset = 0
        for length in self.lengths:
            result.append(slice(offset, offset + length))
            offset += length
        return result


def packed_geometry(prepared: list[PreparedTokens]) -> PackedGeometry:
    if not prepared:
        raise ValueError("cannot build geometry for an empty micro-batch")
    grid_parts, coord_parts, occ_parts, lengths = [], [], [], []
    for item in prepared:
        keep = item.keep
        grid_parts.append(item.grid_coordinates_zyx[keep])
        coord_parts.append(item.coordinates_zyx[keep])
        occ_parts.append(item.occupancy[keep])
        lengths.append(
            item.token_count if item.token_count >= 0 else int(keep.sum().item())
        )
    if any(length == 0 for length in lengths):
        raise ValueError("a volume produced no in-body patch tokens")
    device = prepared[0].keep.device
    return PackedGeometry(
        grid_coordinates=torch.cat(grid_parts).to(torch.float32),
        coordinates=torch.cat(coord_parts).to(torch.float32),
        occupancy=torch.cat(occ_parts).to(torch.float32),
        lengths=lengths,
        cu_seqlens=cu_seqlens_from_lengths(lengths, device),
        max_seqlen=max(lengths),
    )


class PatchEmbed3D(nn.Module):
    def __init__(
        self,
        width: int,
        *,
        patch_size_zyx: tuple[int, int, int] = PATCH_SIZE_ZYX,
    ) -> None:
        super().__init__()
        self.patch_size_zyx = patch_size_zyx
        self.projection = nn.Conv3d(
            3,
            width,
            kernel_size=patch_size_zyx,
            stride=patch_size_zyx,
        )

    def embed_selected(
        self,
        prepared: list[PreparedTokens],
        selection: list[torch.Tensor],
    ) -> torch.Tensor:
        """Embed only the requested tokens, gathering their voxel blocks.

        The projection is a non-overlapping convolution (kernel == stride), so
        each output token depends on exactly one disjoint input block and the
        convolution is equivalent to a gather followed by a matmul. Two things
        follow: no volume has to be padded up to the micro-batch maximum
        (measured 1.94x median waste, and the per-rank variation in that waste
        was the largest source of forward-time jitter), and the student can skip
        the ~84 % of tokens it never uses.
        """
        if len(prepared) != len(selection):
            raise ValueError("one selection tensor is required per volume")
        pz, py, px = self.patch_size_zyx
        weight = self.projection.weight.reshape(self.projection.weight.shape[0], -1)
        blocks: list[torch.Tensor] = []
        for item, chosen in zip(prepared, selection):
            gz, gy, gx = item.grid_shape_zyx
            kept_flat = torch.nonzero(item.keep, as_tuple=False).flatten()
            flat = kept_flat[chosen.to(kept_flat.device)]
            z = torch.div(flat, gy * gx, rounding_mode="floor")
            remainder = flat - z * (gy * gx)
            y = torch.div(remainder, gx, rounding_mode="floor")
            x = remainder - y * gx
            view = item.channels.reshape(3, gz, pz, gy, py, gx, px).permute(
                1, 3, 5, 0, 2, 4, 6
            )
            blocks.append(view[z, y, x].reshape(flat.numel(), -1))
        packed = torch.cat(blocks)
        return F.linear(packed.to(weight.dtype), weight, self.projection.bias)

    def forward(
        self,
        prepared: list[PreparedTokens],
        channels: torch.Tensor | None = None,
    ) -> PackedPatchTokens:
        """Embed a micro-batch, optionally reusing an already-stacked input.

        The student and the teacher see identical voxels, so the padded stack is
        built once by the caller and shared. Building it per encoder duplicated
        the largest tensor in the pipeline: at the high-resolution cache a
        16-volume micro-batch pads to roughly 2x the blocks it actually holds.
        """
        if not prepared:
            raise ValueError("cannot embed an empty micro-batch")
        if channels is None:
            channels = stack_prepared_channels(prepared)
        embedded = self.projection(channels)
        token_parts: list[torch.Tensor] = []
        grid_coordinate_parts: list[torch.Tensor] = []
        coordinate_parts: list[torch.Tensor] = []
        occupancy_parts: list[torch.Tensor] = []
        lengths: list[int] = []
        for batch_index, item in enumerate(prepared):
            grid = item.grid_shape_zyx
            local = (
                embedded[batch_index, :, : grid[0], : grid[1], : grid[2]]
                .flatten(1)
                .transpose(0, 1)
            )
            keep = item.keep
            token_parts.append(local[keep])
            grid_coordinate_parts.append(item.grid_coordinates_zyx[keep])
            coordinate_parts.append(item.coordinates_zyx[keep])
            occupancy_parts.append(item.occupancy[keep])
            lengths.append(
                item.token_count if item.token_count >= 0 else int(keep.sum().item())
            )
        if any(length == 0 for length in lengths):
            raise ValueError("a volume produced no in-body patch tokens")
        tokens = torch.cat(token_parts)
        # Geometry stays float32 even under bfloat16 autocast. Casting physical
        # coordinates to bfloat16 quantises them to 0.125 patch units around
        # magnitude 16-32, which injects a position-dependent RoPE phase error
        # that grows with distance from the body-bbox origin and breaks the
        # relative-position invariance the encoder relies on.
        grid_coordinates = torch.cat(grid_coordinate_parts).to(torch.float32)
        coordinates = torch.cat(coordinate_parts).to(torch.float32)
        occupancy = torch.cat(occupancy_parts).to(torch.float32)
        cu_seqlens = cu_seqlens_from_lengths(lengths, tokens.device)
        return PackedPatchTokens(
            tokens=tokens,
            grid_coordinates=grid_coordinates,
            coordinates=coordinates,
            occupancy=occupancy,
            lengths=lengths,
            cu_seqlens=cu_seqlens,
            max_seqlen=max(lengths),
        )
