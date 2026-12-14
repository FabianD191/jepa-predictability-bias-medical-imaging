"""Narrow JEPA predictor with positional mask tokens."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from ctjepa.models.vit3d import EncoderConfig, ViT3D, cu_seqlens_from_lengths


@dataclass(frozen=True)
class PredictorOutput:
    predictions: torch.Tensor
    target_global_indices: torch.Tensor
    target_occupancy: torch.Tensor
    target_modes: list[str]
    target_lengths: list[int]


class JEPAPredictor(nn.Module):
    def __init__(
        self,
        encoder_width: int,
        *,
        width: int = 384,
        depth: int = 6,
        heads: int = 6,
        activation_checkpointing: bool = True,
        token_bucket_multiple: int | None = None,
    ) -> None:
        super().__init__()
        self.context_projection = nn.Linear(encoder_width, width)
        self.mask_token = nn.Parameter(torch.empty(width))
        nn.init.normal_(self.mask_token, std=0.02)
        self.encoder = ViT3D(
            EncoderConfig(width=width, depth=depth, heads=heads),
            activation_checkpointing=activation_checkpointing,
            token_bucket_multiple=token_bucket_multiple,
        )
        self.output_projection = nn.Linear(width, encoder_width)

    def forward(
        self,
        context_features: torch.Tensor,
        full_coordinates: torch.Tensor,
        full_occupancy: torch.Tensor,
        full_slices: list[slice],
        context_local_indices: list[torch.Tensor],
        target_local_indices: list[torch.Tensor],
        modes: list[str],
    ) -> PredictorOutput:
        inputs: list[torch.Tensor] = []
        coordinates: list[torch.Tensor] = []
        target_positions: list[torch.Tensor] = []
        target_global_indices: list[torch.Tensor] = []
        target_occupancy: list[torch.Tensor] = []
        lengths: list[int] = []
        target_lengths: list[int] = []
        context_offset = 0
        predictor_offset = 0
        for sample_slice, context_ids, target_ids in zip(
            full_slices, context_local_indices, target_local_indices
        ):
            context_count = int(context_ids.numel())
            target_count = int(target_ids.numel())
            if context_count == 0 or target_count == 0:
                raise ValueError("predictor requires nonempty context and target")
            projected = self.context_projection(
                context_features[context_offset : context_offset + context_count]
            )
            masks = self.mask_token.to(projected.dtype).expand(target_count, -1)
            inputs.append(torch.cat((projected, masks)))
            sample_coordinates = full_coordinates[sample_slice]
            coordinates.append(
                torch.cat(
                    (
                        sample_coordinates[context_ids],
                        sample_coordinates[target_ids],
                    )
                )
            )
            target_positions.append(
                torch.arange(
                    predictor_offset + context_count,
                    predictor_offset + context_count + target_count,
                    device=projected.device,
                )
            )
            global_start = int(sample_slice.start)
            target_global_indices.append(target_ids + global_start)
            target_occupancy.append(full_occupancy[sample_slice][target_ids])
            length = context_count + target_count
            lengths.append(length)
            target_lengths.append(target_count)
            context_offset += context_count
            predictor_offset += length
        packed = torch.cat(inputs)
        # Physical coordinates remain float32; see PatchEmbed3D.forward.
        packed_coordinates = torch.cat(coordinates).to(torch.float32)
        cu_seqlens = cu_seqlens_from_lengths(lengths, packed.device)
        encoded = self.encoder(
            packed,
            packed_coordinates,
            cu_seqlens,
            max(lengths),
        )
        selected = torch.cat(target_positions)
        return PredictorOutput(
            predictions=self.output_projection(encoded[selected]),
            target_global_indices=torch.cat(target_global_indices),
            target_occupancy=torch.cat(target_occupancy),
            target_modes=modes,
            target_lengths=target_lengths,
        )
