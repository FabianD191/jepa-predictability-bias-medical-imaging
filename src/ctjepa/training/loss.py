"""Foreground-weighted, per-mask-normalised JEPA objective."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from ctjepa.models.jepa import JEPAOutput


@dataclass(frozen=True)
class LossOutput:
    loss: torch.Tensor
    per_mode: dict[str, torch.Tensor]
    per_sample: torch.Tensor


class ForegroundJEPALoss(nn.Module):
    def __init__(self, beta: float = 0.1) -> None:
        super().__init__()
        if not 0 <= beta <= 1:
            raise ValueError("foreground beta must be in [0, 1]")
        self.beta = beta

    def forward(self, output: JEPAOutput) -> LossOutput:
        token_error = (
            (output.predictions - output.teacher_targets.detach()).abs().mean(dim=-1)
        )
        sample_losses: list[torch.Tensor] = []
        mode_values: dict[str, list[torch.Tensor]] = {}
        offset = 0
        for length, mode in zip(output.target_lengths, output.target_modes):
            sample_error = token_error[offset : offset + length]
            occupancy = output.target_occupancy[offset : offset + length]
            raw_weights = self.beta + (1.0 - self.beta) * occupancy
            weights = raw_weights / raw_weights.mean().clamp_min(1e-12)
            value = (weights * sample_error).sum() / weights.sum()
            sample_losses.append(value)
            mode_values.setdefault(mode, []).append(value)
            offset += length
        if offset != token_error.numel():
            raise RuntimeError("target-length accounting mismatch")
        per_sample = torch.stack(sample_losses)
        per_mode = {
            mode: torch.stack(values).mean() for mode, values in mode_values.items()
        }
        return LossOutput(
            loss=per_sample.mean(),
            per_mode=per_mode,
            per_sample=per_sample,
        )
