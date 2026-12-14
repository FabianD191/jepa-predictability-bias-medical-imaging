"""Exactly resumable presentation-based LR, weight-decay, EMA, and mask schedules."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

LR_DECAY_HORIZONS = ("main", "total")
LR_SCALING_RULES = ("none", "linear", "sqrt")
EMA_SCALING_RULES = ("none", "linear")


@dataclass(frozen=True)
class ScheduleConfig:
    main_presentations: int
    cooldown_presentations: int
    peak_lr: float = 1e-3
    minimum_lr: float = 1e-6
    warmup_fraction: float = 0.05
    weight_decay_start: float = 0.04
    weight_decay_end: float = 0.4
    ema_start: float = 0.998
    ema_end: float = 1.0
    # "total" runs the cosine across main+cooldown so the final epochs still
    # learn; "main" reproduces the earlier behaviour, where the cosine finished
    # at the end of the main phase and the cooldown sat at minimum_lr.
    lr_decay_horizon: str = "total"
    # Peak LR is calibrated at `reference_volumes` global volumes per optimizer
    # step. The realised global batch varies with GPU count because batches are
    # packed by token budget, so the schedule rescales the LR to keep the
    # per-sample step size consistent across world sizes.
    lr_scaling: str = "sqrt"
    # The EMA teacher is updated once per optimizer step, so its averaging
    # horizon is 1/(1-m) steps -- a *data* horizon that scales with the global
    # batch. Without this the teacher is three times slower in presentations at
    # 96 GPUs than at 32, silently changing the objective with the GPU count.
    # Constant decay per presentation means (1-m) scales linearly with batch.
    ema_scaling: str = "linear"
    reference_volumes: int = 467

    def __post_init__(self) -> None:
        if self.lr_decay_horizon not in LR_DECAY_HORIZONS:
            raise ValueError(f"lr_decay_horizon must be one of {LR_DECAY_HORIZONS}")
        if self.lr_scaling not in LR_SCALING_RULES:
            raise ValueError(f"lr_scaling must be one of {LR_SCALING_RULES}")
        if self.ema_scaling not in EMA_SCALING_RULES:
            raise ValueError(f"ema_scaling must be one of {EMA_SCALING_RULES}")
        if self.reference_volumes <= 0:
            raise ValueError("reference_volumes must be positive")

    @property
    def total_presentations(self) -> int:
        return self.main_presentations + self.cooldown_presentations

    @property
    def warmup_presentations(self) -> int:
        return max(1, round(self.main_presentations * self.warmup_fraction))

    @property
    def decay_presentations(self) -> int:
        if self.lr_decay_horizon == "total":
            return self.total_presentations
        return self.main_presentations


class TrainingSchedules:
    def __init__(self, config: ScheduleConfig, *, presentations: int = 0) -> None:
        if config.main_presentations <= 0 or config.cooldown_presentations < 0:
            raise ValueError("invalid schedule length")
        if presentations < 0:
            raise ValueError("presentation count cannot be negative")
        self.config = config
        self.presentations = presentations
        self.learning_rate_scale = 1.0
        self.mean_global_volumes = float(config.reference_volumes)

    def set_global_batch(self, mean_global_volumes: float) -> dict[str, float]:
        """Rescale the LR for the realised global batch of the current epoch.

        The plan is deterministic, so every rank derives the same factor. Doing
        this once per epoch rather than per step keeps the LR stable within an
        epoch while still adapting to the world size actually in use.
        """
        if mean_global_volumes <= 0:
            raise ValueError("mean global volumes must be positive")
        config = self.config
        ratio = float(mean_global_volumes) / float(config.reference_volumes)
        if config.lr_scaling == "none":
            scale = 1.0
        elif config.lr_scaling == "linear":
            scale = ratio
        else:
            scale = math.sqrt(ratio)
        self.mean_global_volumes = float(mean_global_volumes)
        self.learning_rate_scale = scale
        return {
            "mean_global_volumes": self.mean_global_volumes,
            "reference_volumes": float(config.reference_volumes),
            "learning_rate_scale": scale,
            "scaled_peak_lr": config.peak_lr * scale,
        }

    def _decay_progress(self, presentations: int) -> float:
        denominator = max(
            1,
            self.config.decay_presentations - self.config.warmup_presentations,
        )
        return min(
            1.0,
            max(
                0.0,
                (presentations - self.config.warmup_presentations) / denominator,
            ),
        )

    def values(self, presentations_in_step: int = 0) -> dict[str, float]:
        if presentations_in_step < 0:
            raise ValueError("presentations in step cannot be negative")
        config = self.config
        presentations = self.presentations + presentations_in_step
        peak_lr = config.peak_lr * self.learning_rate_scale
        minimum_lr = config.minimum_lr * self.learning_rate_scale
        if presentations < config.warmup_presentations:
            learning_rate = peak_lr * (presentations / config.warmup_presentations)
        elif presentations < config.decay_presentations:
            progress = self._decay_progress(presentations)
            learning_rate = minimum_lr + 0.5 * (peak_lr - minimum_lr) * (
                1.0 + math.cos(math.pi * progress)
            )
        else:
            learning_rate = minimum_lr
        main_progress = min(
            1.0,
            presentations / max(1, config.main_presentations),
        )
        weight_decay = config.weight_decay_end - 0.5 * (
            config.weight_decay_end - config.weight_decay_start
        ) * (1.0 + math.cos(math.pi * main_progress))
        total_progress = min(
            1.0,
            presentations / max(1, config.total_presentations),
        )
        ema = config.ema_end - 0.5 * (config.ema_end - config.ema_start) * (
            1.0 + math.cos(math.pi * total_progress)
        )
        if config.ema_scaling == "linear":
            batch_ratio = self.mean_global_volumes / float(config.reference_volumes)
            ema = min(1.0, max(0.0, 1.0 - (1.0 - ema) * batch_ratio))
        return {
            "learning_rate": learning_rate,
            "weight_decay": weight_decay,
            "ema_momentum": ema,
            "presentations_consumed": float(presentations),
            "learning_rate_scale": self.learning_rate_scale,
            "mean_global_volumes": self.mean_global_volumes,
        }

    def apply_optimizer(
        self, optimizer, presentations_in_step: int
    ) -> dict[str, float]:
        values = self.values(presentations_in_step)
        for group in optimizer.param_groups:
            group["lr"] = values["learning_rate"]
            if group.get("apply_weight_decay", True):
                group["weight_decay"] = values["weight_decay"]
        return values

    def advance(self, presentations: int) -> None:
        if presentations <= 0:
            raise ValueError("schedule advance must consume presentations")
        self.presentations += presentations

    def state_dict(self) -> dict[str, object]:
        return {
            "config": asdict(self.config),
            "presentations": self.presentations,
        }

    def load_state_dict(self, state: dict[str, object]) -> None:
        loaded = ScheduleConfig(**state["config"])  # type: ignore[arg-type]
        if loaded != self.config:
            raise ValueError("checkpoint schedule config differs from run config")
        self.presentations = int(state["presentations"])


class MaskSchedule:
    """Checkpointed static masking parameters."""

    def __init__(
        self,
        *,
        context_ratio: float = 0.2,
        context_dropout: float = 0.2,
        presentations: int = 0,
    ) -> None:
        self.context_ratio = context_ratio
        self.context_dropout = context_dropout
        self.presentations = presentations

    def advance(self, presentations: int) -> None:
        if presentations <= 0:
            raise ValueError("mask schedule advance must consume presentations")
        self.presentations += presentations

    def state_dict(self) -> dict[str, float | int]:
        return {
            "context_ratio": self.context_ratio,
            "context_dropout": self.context_dropout,
            "presentations": self.presentations,
        }

    def load_state_dict(self, state: dict[str, float | int]) -> None:
        if float(state["context_ratio"]) != self.context_ratio:
            raise ValueError("mask context ratio changed across resume")
        if float(state["context_dropout"]) != self.context_dropout:
            raise ValueError("mask dropout changed across resume")
        self.presentations = int(state["presentations"])
