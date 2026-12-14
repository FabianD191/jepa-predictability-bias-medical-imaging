"""Read-only JEPA forwards with externally supplied production masks.

This module deliberately lives outside :mod:`ctjepa.models.jepa`.  It mirrors
the deployed forward path for evaluation, but never mutates the training model,
sampler, optimizer, or checkpoint.  A prepared crop can cache its frozen EMA
teacher targets and then be replayed under many independently sampled masks.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import torch

from ctjepa.data.gpu_transforms import PreparedTokens, stack_prepared_channels
from ctjepa.masks.sampler import SampleMask
from ctjepa.models.jepa import CTJEPA, JEPAOutput
from ctjepa.models.patch_embed import PackedGeometry, packed_geometry
from ctjepa.models.vit3d import cu_seqlens_from_lengths
from ctjepa.training.loss import ForegroundJEPALoss


@dataclass(frozen=True)
class TeacherCache:
    """Frozen full-token teacher targets for one prepared micro-batch."""

    geometry: PackedGeometry
    features: torch.Tensor
    channels: torch.Tensor | None


@dataclass(frozen=True)
class MaskedAuditOutput:
    """Exact deployed outputs plus unreduced evaluation metadata."""

    jepa: JEPAOutput
    context_features: torch.Tensor
    context_local_ids: list[torch.Tensor]
    context_global_ids: list[torch.Tensor]
    target_local_ids: list[torch.Tensor]
    target_global_ids: list[torch.Tensor]
    context_coordinates: list[torch.Tensor]
    target_coordinates: list[torch.Tensor]
    feature_residuals: torch.Tensor
    token_l1: torch.Tensor
    raw_occupancy_weights: torch.Tensor
    normalized_occupancy_weights: torch.Tensor
    per_volume_loss: torch.Tensor
    feature_dispersion: torch.Tensor
    dispersion_normalized_token_l1: torch.Tensor
    projected_error_signed: torch.Tensor | None
    projected_error_absolute: torch.Tensor | None


def _validate_masks(masks: Sequence[SampleMask], geometry: PackedGeometry) -> None:
    if len(masks) != len(geometry.slices):
        raise ValueError("one external mask is required per prepared volume")
    for index, (mask, length) in enumerate(zip(masks, geometry.lengths)):
        context = mask.context_indices.detach().to("cpu", torch.int64)
        target = mask.target_indices.detach().to("cpu", torch.int64)
        if not context.numel() or not target.numel():
            raise ValueError(f"sample {index} has an empty context or target")
        if int(context.min()) < 0 or int(target.min()) < 0:
            raise ValueError(f"sample {index} has a negative local token id")
        if int(context.max()) >= length or int(target.max()) >= length:
            raise ValueError(f"sample {index} mask exceeds its token count")
        if torch.isin(context, target).any():
            raise ValueError(f"sample {index} context and target overlap")


def cache_teacher(
    model: CTJEPA,
    prepared: list[PreparedTokens],
) -> TeacherCache:
    """Encode the affine-free, normalized EMA teacher once for a fixed crop."""
    geometry = packed_geometry(prepared)
    # The production padded branch creates the shared channel stack before it
    # enters teacher inference mode. Keep that ordering so the tensor remains
    # usable by the student autograd graph.
    channels = None if model.gathered_patch_embed else stack_prepared_channels(prepared)
    with torch.inference_mode():
        if model.gathered_patch_embed:
            all_local = [
                torch.arange(length, device=geometry.coordinates.device)
                for length in geometry.lengths
            ]
            tokens = model.teacher.embed_selected(prepared, all_local)
            encoded = model.teacher.encoder(
                tokens,
                geometry.coordinates,
                geometry.cu_seqlens,
                geometry.max_seqlen,
            )
        else:
            assert channels is not None
            patches = model.teacher.embed(prepared, channels)
            encoded = model.teacher.encode(patches)
        features = model.teacher_output_norm(encoded).clone()
    return TeacherCache(geometry=geometry, features=features, channels=channels)


def _global_ids(local: list[torch.Tensor], slices: list[slice]) -> list[torch.Tensor]:
    return [ids + int(sample_slice.start) for ids, sample_slice in zip(local, slices)]


def _reductions(
    output: JEPAOutput,
    geometry: PackedGeometry,
    target_global: list[torch.Tensor],
    *,
    beta: float,
    directions: Sequence[torch.Tensor | None] | None,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor | None,
    torch.Tensor | None,
]:
    residuals = output.predictions - output.teacher_targets.detach()
    token_l1 = residuals.abs().mean(dim=-1)
    raw_weights = beta + (1.0 - beta) * output.target_occupancy
    normalized_parts: list[torch.Tensor] = []
    dispersion_parts: list[torch.Tensor] = []
    normalized_l1_parts: list[torch.Tensor] = []
    signed_parts: list[torch.Tensor] = []
    absolute_parts: list[torch.Tensor] = []
    offset = 0
    for sample_index, (length, sample_slice, global_ids) in enumerate(
        zip(output.target_lengths, geometry.slices, target_global)
    ):
        local_weights = raw_weights[offset : offset + length]
        normalized_parts.append(local_weights / local_weights.mean().clamp_min(1e-12))
        teacher = output.all_teacher_features[sample_slice]
        # Scalar feature scale per volume.  Centering each feature across tokens
        # prevents a large affine-free channel offset from masquerading as
        # target variability; RMS remains well-defined for two-token volumes.
        dispersion = (
            (teacher - teacher.mean(dim=0, keepdim=True)).square().mean().sqrt()
        )
        dispersion = dispersion.clamp_min(1e-12)
        dispersion_parts.append(dispersion.expand(length))
        normalized_l1_parts.append(token_l1[offset : offset + length] / dispersion)
        if directions is not None:
            direction = directions[sample_index]
            if direction is None:
                signed_parts.append(
                    torch.full((length,), float("nan"), device=residuals.device)
                )
            else:
                direction = direction.to(residuals.device, residuals.dtype)
                if direction.ndim != 1 or direction.numel() != residuals.shape[1]:
                    raise ValueError("teacher direction has the wrong feature width")
                direction = direction / direction.norm().clamp_min(1e-12)
                signed_parts.append(residuals[offset : offset + length] @ direction)
            absolute_parts.append(signed_parts[-1].abs())
        offset += length
    normalized_weights = torch.cat(normalized_parts)
    dispersion_all = torch.cat(dispersion_parts)
    torch.cat(normalized_l1_parts)
    deployed = ForegroundJEPALoss(beta=beta)(output).per_sample
    return (
        residuals,
        token_l1,
        raw_weights,
        normalized_weights,
        deployed,
        dispersion_all,
        torch.cat(signed_parts) if signed_parts else None,
        torch.cat(absolute_parts) if absolute_parts else None,
    )


def forward_with_masks(
    model: CTJEPA,
    prepared: list[PreparedTokens],
    masks: Sequence[SampleMask],
    *,
    teacher_cache: TeacherCache | None = None,
    foreground_beta: float = 0.1,
    teacher_directions: Sequence[torch.Tensor | None] | None = None,
) -> MaskedAuditOutput:
    """Run the frozen student/predictor for caller-supplied masks.

    ``teacher_directions`` must contain one held-out/cross-fitted direction per
    volume when projected errors are requested. Model parameters remain frozen.
    """
    cache = teacher_cache or cache_teacher(model, prepared)
    geometry = cache.geometry
    _validate_masks(masks, geometry)
    if teacher_directions is not None and len(teacher_directions) != len(prepared):
        raise ValueError("one teacher direction (or None) is required per volume")
    context_local = [
        mask.context_indices.to(geometry.coordinates.device) for mask in masks
    ]
    target_local = [
        mask.target_indices.to(geometry.coordinates.device) for mask in masks
    ]
    context_lengths = [int(ids.numel()) for ids in context_local]
    if model.gathered_patch_embed:
        context_tokens = model.student.embed_selected(prepared, context_local)
    else:
        channels = cache.channels
        if channels is None:
            channels = stack_prepared_channels(prepared)
        student_patches = model.student.embed(prepared, channels)
        context_tokens = torch.cat(
            [
                student_patches.tokens[sample_slice][ids]
                for sample_slice, ids in zip(student_patches.slices, context_local)
            ]
        )
    context_coordinates_flat = torch.cat(
        [
            geometry.coordinates[sample_slice][ids]
            for sample_slice, ids in zip(geometry.slices, context_local)
        ]
    )
    context_features = model.student.encoder(
        context_tokens,
        context_coordinates_flat,
        cu_seqlens_from_lengths(context_lengths, context_tokens.device),
        max(context_lengths),
    )
    predictor = model.predictor(
        context_features,
        geometry.coordinates,
        geometry.occupancy,
        geometry.slices,
        context_local,
        target_local,
        [mask.mode for mask in masks],
    )
    teacher = cache.features
    targets = teacher[predictor.target_global_indices]
    output = JEPAOutput(
        predictions=predictor.predictions,
        teacher_targets=targets,
        target_occupancy=predictor.target_occupancy,
        target_modes=predictor.target_modes,
        target_lengths=predictor.target_lengths,
        all_teacher_features=teacher,
        masks=list(masks),
    )
    context_global = _global_ids(context_local, geometry.slices)
    target_global = _global_ids(target_local, geometry.slices)
    (
        residuals,
        token_l1,
        raw_weights,
        normalized_weights,
        per_volume,
        dispersion,
        projected_signed,
        projected_absolute,
    ) = _reductions(
        output,
        geometry,
        target_global,
        beta=foreground_beta,
        directions=teacher_directions,
    )
    return MaskedAuditOutput(
        jepa=output,
        context_features=context_features,
        context_local_ids=context_local,
        context_global_ids=context_global,
        target_local_ids=target_local,
        target_global_ids=target_global,
        context_coordinates=[
            geometry.coordinates[s][ids]
            for s, ids in zip(geometry.slices, context_local)
        ],
        target_coordinates=[
            geometry.coordinates[s][ids]
            for s, ids in zip(geometry.slices, target_local)
        ],
        feature_residuals=residuals,
        token_l1=token_l1,
        raw_occupancy_weights=raw_weights,
        normalized_occupancy_weights=normalized_weights,
        per_volume_loss=per_volume,
        feature_dispersion=dispersion,
        dispersion_normalized_token_l1=token_l1 / dispersion,
        projected_error_signed=projected_signed,
        projected_error_absolute=projected_absolute,
    )
