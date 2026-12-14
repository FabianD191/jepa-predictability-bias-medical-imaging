"""Student/EMA-teacher/predictor composition for 3-D CT JEPA."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from ctjepa.data.gpu_transforms import PreparedTokens, stack_prepared_channels
from ctjepa.masks.sampler import MaskSampler, SampleMask
from ctjepa.models.ema import make_ema_teacher
from ctjepa.models.patch_embed import PackedPatchTokens, PatchEmbed3D, packed_geometry
from ctjepa.models.predictor import JEPAPredictor, PredictorOutput
from ctjepa.models.vit3d import (
    MODEL_VARIANTS,
    EncoderConfig,
    ViT3D,
    cu_seqlens_from_lengths,
)


class EncoderBackbone3D(nn.Module):
    def __init__(
        self,
        config: EncoderConfig,
        *,
        activation_checkpointing: bool,
        patch_size_zyx: tuple[int, int, int] = (16, 24, 24),
        token_bucket_multiple: int | None = None,
    ) -> None:
        super().__init__()
        self.patch_embed = PatchEmbed3D(config.width, patch_size_zyx=patch_size_zyx)
        self.encoder = ViT3D(
            config,
            activation_checkpointing=activation_checkpointing,
            token_bucket_multiple=token_bucket_multiple,
        )

    def embed(
        self,
        prepared: list[PreparedTokens],
        channels: torch.Tensor | None = None,
    ) -> PackedPatchTokens:
        return self.patch_embed(prepared, channels)

    def embed_selected(
        self,
        prepared: list[PreparedTokens],
        selection: list[torch.Tensor],
    ) -> torch.Tensor:
        return self.patch_embed.embed_selected(prepared, selection)

    def encode(self, patches: PackedPatchTokens) -> torch.Tensor:
        return self.encoder(
            patches.tokens,
            patches.coordinates,
            patches.cu_seqlens,
            patches.max_seqlen,
        )


@dataclass(frozen=True)
class JEPAOutput:
    predictions: torch.Tensor
    teacher_targets: torch.Tensor
    target_occupancy: torch.Tensor
    target_modes: list[str]
    target_lengths: list[int]
    all_teacher_features: torch.Tensor
    masks: list[SampleMask]


class CTJEPA(nn.Module):
    def __init__(
        self,
        variant: str = "vit_b",
        *,
        activation_checkpointing: bool = True,
        predictor_width: int = 384,
        predictor_depth: int = 6,
        predictor_heads: int = 6,
        patch_size_zyx: tuple[int, int, int] = (16, 24, 24),
        token_bucket_multiple: int | None = None,
        compile_blocks: bool = False,
        gathered_patch_embed: bool = False,
    ) -> None:
        super().__init__()
        if variant not in MODEL_VARIANTS:
            raise ValueError(f"unknown model variant: {variant}")
        config = MODEL_VARIANTS[variant]
        self.variant = variant
        self.gathered_patch_embed = gathered_patch_embed
        self.student = EncoderBackbone3D(
            config,
            activation_checkpointing=activation_checkpointing,
            patch_size_zyx=patch_size_zyx,
            token_bucket_multiple=token_bucket_multiple,
        )
        self.teacher = make_ema_teacher(self.student)
        self.teacher_output_norm = nn.LayerNorm(config.width, elementwise_affine=False)
        self.predictor = JEPAPredictor(
            config.width,
            width=predictor_width,
            depth=predictor_depth,
            heads=predictor_heads,
            activation_checkpointing=activation_checkpointing,
            token_bucket_multiple=token_bucket_multiple,
        )
        if compile_blocks:
            self.student.encoder.compile_blocks()
            self.teacher.encoder.compile_blocks()
            self.predictor.encoder.compile_blocks()

    def train(self, mode: bool = True) -> "CTJEPA":
        super().train(mode)
        self.teacher.eval()
        return self

    @staticmethod
    def _pack_context(
        patches: PackedPatchTokens,
        masks: list[SampleMask],
    ) -> tuple[torch.Tensor, torch.Tensor, list[int], torch.Tensor]:
        token_parts: list[torch.Tensor] = []
        coordinate_parts: list[torch.Tensor] = []
        global_ids: list[torch.Tensor] = []
        lengths: list[int] = []
        for sample_slice, mask in zip(patches.slices, masks):
            local_tokens = patches.tokens[sample_slice]
            local_coordinates = patches.coordinates[sample_slice]
            ids = mask.context_indices.to(local_tokens.device)
            token_parts.append(local_tokens[ids])
            coordinate_parts.append(local_coordinates[ids])
            global_ids.append(ids + int(sample_slice.start))
            lengths.append(int(ids.numel()))
        tokens = torch.cat(token_parts)
        coordinates = torch.cat(coordinate_parts)
        return tokens, coordinates, lengths, torch.cat(global_ids)

    def forward(
        self,
        prepared: list[PreparedTokens],
        mask_sampler: MaskSampler,
    ) -> JEPAOutput:
        if not self.gathered_patch_embed:
            return self._forward_padded(prepared, mask_sampler)
        # Geometry first: masks depend only on the prepared volumes, so they can
        # be drawn before any embedding runs. That ordering lets the student
        # embed just its context tokens instead of the whole grid.
        geometry = packed_geometry(prepared)
        masks = mask_sampler.sample_batch(geometry.grid_coordinates, geometry.slices)
        context_local = [mask.context_indices for mask in masks]
        context_lengths = [int(ids.numel()) for ids in context_local]
        context_tokens = self.student.embed_selected(prepared, context_local)
        context_coordinates = torch.cat(
            [
                geometry.coordinates[sample_slice][ids]
                for sample_slice, ids in zip(geometry.slices, context_local)
            ]
        )
        context_features = self.student.encoder(
            context_tokens,
            context_coordinates,
            cu_seqlens_from_lengths(context_lengths, context_tokens.device),
            max(context_lengths),
        )
        all_local = [
            torch.arange(length, device=context_tokens.device)
            for length in geometry.lengths
        ]
        with torch.inference_mode():
            teacher_tokens = self.teacher.embed_selected(prepared, all_local)
            teacher_features_inference = self.teacher_output_norm(
                self.teacher.encoder(
                    teacher_tokens,
                    geometry.coordinates,
                    geometry.cu_seqlens,
                    geometry.max_seqlen,
                )
            )
        teacher_features = teacher_features_inference.clone()
        predictor_output: PredictorOutput = self.predictor(
            context_features,
            geometry.coordinates,
            geometry.occupancy,
            geometry.slices,
            context_local,
            [mask.target_indices for mask in masks],
            [mask.mode for mask in masks],
        )
        targets = teacher_features[predictor_output.target_global_indices]
        return JEPAOutput(
            predictions=predictor_output.predictions,
            teacher_targets=targets,
            target_occupancy=predictor_output.target_occupancy,
            target_modes=predictor_output.target_modes,
            target_lengths=predictor_output.target_lengths,
            all_teacher_features=teacher_features,
            masks=masks,
        )

    def _forward_padded(
        self,
        prepared: list[PreparedTokens],
        mask_sampler: MaskSampler,
    ) -> JEPAOutput:
        """Production padded-convolution path shared by student and teacher."""
        # One padded stack shared by both encoders: it is the largest tensor in
        # the step and both see identical voxels.
        channels = stack_prepared_channels(prepared)
        student_patches = self.student.embed(prepared, channels)
        masks = mask_sampler.sample_batch(
            student_patches.grid_coordinates, student_patches.slices
        )
        (
            context_tokens,
            context_coordinates,
            context_lengths,
            _,
        ) = self._pack_context(student_patches, masks)
        context_cu = cu_seqlens_from_lengths(context_lengths, context_tokens.device)
        context_features = self.student.encoder(
            context_tokens,
            context_coordinates,
            context_cu,
            max(context_lengths),
        )
        with torch.inference_mode():
            teacher_patches = self.teacher.embed(prepared, channels)
            teacher_features_inference = self.teacher_output_norm(
                self.teacher.encode(teacher_patches)
            )
        # Exit inference-tensor mode before mixing targets with autograd values.
        teacher_features = teacher_features_inference.clone()
        predictor_output: PredictorOutput = self.predictor(
            context_features,
            student_patches.coordinates,
            student_patches.occupancy,
            student_patches.slices,
            [mask.context_indices for mask in masks],
            [mask.target_indices for mask in masks],
            [mask.mode for mask in masks],
        )
        targets = teacher_features[predictor_output.target_global_indices]
        return JEPAOutput(
            predictions=predictor_output.predictions,
            teacher_targets=targets,
            target_occupancy=predictor_output.target_occupancy,
            target_modes=predictor_output.target_modes,
            target_lengths=predictor_output.target_lengths,
            all_teacher_features=teacher_features,
            masks=masks,
        )
