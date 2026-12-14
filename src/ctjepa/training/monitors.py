"""Globally aggregated collapse diagnostics and conservative alarm policy."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.distributed as dist
import torch.nn.functional as F

from ctjepa.models.jepa import CTJEPA, JEPAOutput
from ctjepa.training.loss import LossOutput


@dataclass(frozen=True)
class CollapseThresholds:
    grace_steps: int = 100
    # 20 samples at monitor_every_steps=10 is a 200-step window. Five samples
    # (50 steps) is shorter than the noise in these statistics: a run with
    # effective rank recovering 5.0 -> 8.5 and pairwise cosine falling
    # 0.90 -> 0.48 still produced three "shrinking/rising" alarms from local
    # wobble. Genuine contraction here lasted ~500 steps, so a 200-step window
    # still catches it.
    trend_windows: int = 20
    trivial_ratio_min: float = 0.90
    trivial_ratio_max: float = 1.10
    ratio_slope_min: float = -0.0025
    teacher_std_relative_slope_max: float = -0.0025
    effective_rank_relative_slope_max: float = -0.005
    pairwise_cosine_slope_min: float = 0.0025
    minimum_degrading_indicators: int = 2


def _quantiles(values: torch.Tensor) -> dict[str, float]:
    values = values.detach().to(torch.float32).flatten()
    if not values.numel():
        return {
            "min": math.nan,
            "median": math.nan,
            "p95": math.nan,
            "max": math.nan,
        }
    quantiles = torch.quantile(
        values,
        torch.tensor([0.0, 0.5, 0.95, 1.0], device=values.device),
    ).cpu()
    return {
        "min": float(quantiles[0]),
        "median": float(quantiles[1]),
        "p95": float(quantiles[2]),
        "max": float(quantiles[3]),
    }


def _all_reduce_sum(value: torch.Tensor) -> torch.Tensor:
    if dist.is_initialized():
        dist.all_reduce(value, op=dist.ReduceOp.SUM)
    return value


def _linear_slope(values: list[float]) -> float:
    if len(values) < 2:
        return math.nan
    tensor = torch.tensor(values, dtype=torch.float64)
    coordinates = torch.arange(len(values), dtype=torch.float64)
    coordinates = coordinates - coordinates.mean()
    return float(
        ((tensor - tensor.mean()) * coordinates).sum()
        / coordinates.square().sum().clamp_min(1e-12)
    )


def _relative_slope(values: list[float]) -> float:
    slope = _linear_slope(values)
    return slope / max(abs(values[0]), 1e-12)


def parameter_grad_norms(model: torch.nn.Module) -> torch.Tensor:
    values = [
        parameter.grad.detach().to(torch.float32).norm()
        for parameter in model.parameters()
        if parameter.grad is not None
    ]
    return torch.stack(values) if values else torch.empty(0)


@torch.no_grad()
def ema_student_distance(model: CTJEPA) -> dict[str, float]:
    distances = []
    relative = []
    student = dict(model.student.named_parameters())
    for name, teacher_value in model.teacher.named_parameters():
        difference = (
            student[name].detach().to(torch.float32)
            - teacher_value.detach().to(torch.float32)
        ).norm()
        distances.append(difference)
        relative.append(
            difference
            / teacher_value.detach().to(torch.float32).norm().clamp_min(1e-12)
        )
    return {
        "l2": float(torch.stack(distances).norm().cpu()),
        "relative_mean": float(torch.stack(relative).mean().cpu()),
    }


@torch.no_grad()
def global_feature_diagnostics(
    *,
    teacher: torch.Tensor,
    predictions: torch.Tensor,
    losses: LossOutput,
    target_modes: list[str],
    step: int,
) -> dict[str, object]:
    """Return identical monitor statistics on every distributed rank."""
    teacher = teacher.detach().to(torch.float32)
    predictions = predictions.detach().to(torch.float32)
    if teacher.ndim != 2 or predictions.shape != teacher.shape:
        raise ValueError(
            "teacher/prediction monitor tensors must be matching 2-D arrays"
        )
    if len(target_modes) != losses.per_sample.numel():
        raise ValueError("target mode and per-sample loss counts differ")

    feature_count = torch.tensor(
        teacher.shape[0],
        device=teacher.device,
        dtype=torch.float32,
    )
    feature_sum = teacher.sum(dim=0)
    feature_square_sum = teacher.square().sum(dim=0)
    _all_reduce_sum(feature_count)
    _all_reduce_sum(feature_sum)
    _all_reduce_sum(feature_square_sum)
    global_mean = feature_sum / feature_count.clamp_min(1.0)
    variance = (
        feature_square_sum / feature_count.clamp_min(1.0) - global_mean.square()
    ).clamp_min(0.0)
    dimension_std = variance.sqrt().to(torch.float32)

    centred = teacher - global_mean
    covariance_sum = centred.transpose(0, 1) @ centred
    _all_reduce_sum(covariance_sum)
    eigenvalues = torch.linalg.eigvalsh(
        covariance_sum / feature_count.clamp_min(1.0)
    ).clamp_min(0.0)
    probabilities = eigenvalues / eigenvalues.sum().clamp_min(1e-24)
    effective_rank = torch.exp(
        -(probabilities * probabilities.clamp_min(1e-24).log()).sum()
    )

    baseline_sum = (teacher - global_mean).abs().sum()
    _all_reduce_sum(baseline_sum)
    baseline = baseline_sum / (feature_count.clamp_min(1.0) * teacher.shape[1])

    sample_loss_sum = losses.per_sample.detach().to(torch.float64).sum()
    sample_count = torch.tensor(
        losses.per_sample.numel(),
        device=teacher.device,
        dtype=torch.float64,
    )
    _all_reduce_sum(sample_loss_sum)
    _all_reduce_sum(sample_count)
    prediction_loss = sample_loss_sum / sample_count.clamp_min(1.0)
    trivial_ratio = prediction_loss / baseline.clamp_min(1e-12)

    pair_count = min(4096, teacher.shape[0] // 2)
    rank = dist.get_rank() if dist.is_initialized() else 0
    pair_generator = torch.Generator(device=teacher.device).manual_seed(
        91_733 + step * 10_007 + rank
    )
    pair_ids = torch.randperm(
        teacher.shape[0],
        generator=pair_generator,
        device=teacher.device,
    )[: 2 * pair_count]
    pair_sum = teacher.new_tensor(0.0, dtype=torch.float32)
    if pair_count:
        first = teacher[pair_ids[:pair_count]]
        second = teacher[pair_ids[pair_count:]]
        pair_sum = F.cosine_similarity(first, second, dim=-1).sum()
    global_pair_count = torch.tensor(
        pair_count,
        device=teacher.device,
        dtype=torch.float32,
    )
    _all_reduce_sum(pair_sum)
    _all_reduce_sum(global_pair_count)
    pairwise_cosine = pair_sum / global_pair_count.clamp_min(1.0)

    local_mode_totals: dict[str, tuple[float, int]] = {}
    for mode, value in zip(target_modes, losses.per_sample.detach().cpu()):
        total, count = local_mode_totals.get(mode, (0.0, 0))
        local_mode_totals[mode] = (total + float(value), count + 1)
    gathered_mode_totals: list[dict[str, tuple[float, int]]] = [local_mode_totals]
    if dist.is_initialized():
        gathered_mode_totals = [{} for _ in range(dist.get_world_size())]
        dist.all_gather_object(gathered_mode_totals, local_mode_totals)
    mode_totals: dict[str, tuple[float, int]] = {}
    for rank_totals in gathered_mode_totals:
        for mode, (total, count) in rank_totals.items():
            previous_total, previous_count = mode_totals.get(mode, (0.0, 0))
            mode_totals[mode] = (
                previous_total + total,
                previous_count + count,
            )
    per_mode = {
        mode: total / count
        for mode, (total, count) in sorted(mode_totals.items())
        if count
    }

    return {
        "teacher_dimension_std": {
            **_quantiles(dimension_std),
            "mean": float(dimension_std.mean().cpu()),
        },
        "teacher_effective_rank": float(effective_rank.cpu()),
        "trivial_baseline_l1": float(baseline.cpu()),
        "prediction_loss_global": float(prediction_loss.cpu()),
        "loss_to_trivial_ratio": float(trivial_ratio.cpu()),
        "mean_pairwise_target_cosine": float(pairwise_cosine.cpu()),
        "per_mask_mode_loss": per_mode,
    }


_INDICATOR_NAMES = (
    "ratio_near_one_non_falling",
    "teacher_std_shrinking",
    "effective_rank_falling",
    "pairwise_cosine_rising",
)
_TREND_NAMES = (
    "loss_to_trivial_ratio_slope",
    "teacher_std_relative_slope",
    "effective_rank_relative_slope",
    "pairwise_cosine_slope",
)


def _inactive_alarm_policy() -> dict[str, object]:
    return {
        "degradation_indicators": {name: False for name in _INDICATOR_NAMES},
        "trends": {name: 0.0 for name in _TREND_NAMES},
        "degrading_indicator_count": 0,
        "trend_ready": False,
        "alarm": False,
        "alarm_reasons": [],
    }


def _broadcast_alarm_policy(
    policy: dict[str, object], device: torch.device
) -> dict[str, object]:
    indicators = policy["degradation_indicators"]
    trends = policy["trends"]
    if not isinstance(indicators, dict) or not isinstance(trends, dict):
        raise TypeError("collapse alarm policy is malformed")
    payload = torch.tensor(
        [float(bool(indicators[name])) for name in _INDICATOR_NAMES]
        + [float(trends[name]) for name in _TREND_NAMES]
        + [
            float(bool(policy["trend_ready"])),
            float(bool(policy["alarm"])),
        ],
        device=device,
        dtype=torch.float64,
    )
    if dist.is_initialized():
        dist.broadcast(payload, src=0)
    values = payload.cpu().tolist()
    broadcast_indicators = {
        name: bool(values[index]) for index, name in enumerate(_INDICATOR_NAMES)
    }
    broadcast_trends = {
        name: float(values[len(_INDICATOR_NAMES) + index])
        for index, name in enumerate(_TREND_NAMES)
    }
    degrading = [name for name, active in broadcast_indicators.items() if active]
    trend_ready = bool(values[-2])
    alarm = bool(values[-1])
    return {
        "degradation_indicators": broadcast_indicators,
        "trends": broadcast_trends,
        "degrading_indicator_count": len(degrading),
        "trend_ready": trend_ready,
        "alarm": alarm,
        "alarm_reasons": degrading if alarm else [],
    }


class CollapseMonitor:
    def __init__(
        self,
        thresholds: CollapseThresholds = CollapseThresholds(),
    ) -> None:
        self.thresholds = thresholds
        self.history: dict[str, list[float]] = {
            "loss_to_trivial_ratio": [],
            "teacher_std": [],
            "effective_rank": [],
            "pairwise_cosine": [],
        }

    def evaluate_alarm(
        self,
        *,
        step: int,
        loss_to_trivial_ratio: float,
        teacher_std: float,
        effective_rank: float,
        pairwise_cosine: float,
    ) -> dict[str, object]:
        current = {
            "loss_to_trivial_ratio": float(loss_to_trivial_ratio),
            "teacher_std": float(teacher_std),
            "effective_rank": float(effective_rank),
            "pairwise_cosine": float(pairwise_cosine),
        }
        if step < self.thresholds.grace_steps:
            for history in self.history.values():
                history.clear()
        else:
            for name, value in current.items():
                history = self.history[name]
                history.append(value)
                del history[: -self.thresholds.trend_windows]

        enough_history = all(
            len(history) == self.thresholds.trend_windows
            for history in self.history.values()
        )
        trends = {
            "loss_to_trivial_ratio_slope": 0.0,
            "teacher_std_relative_slope": 0.0,
            "effective_rank_relative_slope": 0.0,
            "pairwise_cosine_slope": 0.0,
        }
        indicators = {
            "ratio_near_one_non_falling": False,
            "teacher_std_shrinking": False,
            "effective_rank_falling": False,
            "pairwise_cosine_rising": False,
        }
        if enough_history:
            ratio_history = self.history["loss_to_trivial_ratio"]
            trends = {
                "loss_to_trivial_ratio_slope": _linear_slope(ratio_history),
                "teacher_std_relative_slope": _relative_slope(
                    self.history["teacher_std"]
                ),
                "effective_rank_relative_slope": _relative_slope(
                    self.history["effective_rank"]
                ),
                "pairwise_cosine_slope": _linear_slope(self.history["pairwise_cosine"]),
            }
            indicators = {
                "ratio_near_one_non_falling": (
                    all(
                        self.thresholds.trivial_ratio_min
                        <= value
                        <= self.thresholds.trivial_ratio_max
                        for value in ratio_history
                    )
                    and trends["loss_to_trivial_ratio_slope"]
                    >= self.thresholds.ratio_slope_min
                ),
                "teacher_std_shrinking": (
                    trends["teacher_std_relative_slope"]
                    <= self.thresholds.teacher_std_relative_slope_max
                ),
                "effective_rank_falling": (
                    trends["effective_rank_relative_slope"]
                    <= self.thresholds.effective_rank_relative_slope_max
                ),
                "pairwise_cosine_rising": (
                    trends["pairwise_cosine_slope"]
                    >= self.thresholds.pairwise_cosine_slope_min
                ),
            }
        degrading = [name for name, active in indicators.items() if active]
        alarm = len(degrading) >= self.thresholds.minimum_degrading_indicators
        return {
            "degradation_indicators": indicators,
            "trends": trends,
            "degrading_indicator_count": len(degrading),
            "trend_ready": enough_history,
            "alarm": alarm,
            "alarm_reasons": degrading if alarm else [],
        }

    @torch.no_grad()
    def compute(
        self,
        *,
        step: int,
        model: CTJEPA,
        output: JEPAOutput,
        losses: LossOutput,
    ) -> dict[str, object]:
        values = global_feature_diagnostics(
            teacher=output.teacher_targets,
            predictions=output.predictions,
            losses=losses,
            target_modes=output.target_modes,
            step=step,
        )
        values["gradient_norm_by_parameter"] = _quantiles(parameter_grad_norms(model))
        values["ema_student_distance"] = ema_student_distance(model)
        teacher_std = values["teacher_dimension_std"]
        if not isinstance(teacher_std, dict):
            raise TypeError("teacher dimension std diagnostics are malformed")
        evaluate_here = not dist.is_initialized() or dist.get_rank() == 0
        policy = (
            self.evaluate_alarm(
                step=step,
                loss_to_trivial_ratio=float(values["loss_to_trivial_ratio"]),
                teacher_std=float(teacher_std["mean"]),
                effective_rank=float(values["teacher_effective_rank"]),
                pairwise_cosine=float(values["mean_pairwise_target_cosine"]),
            )
            if evaluate_here
            else _inactive_alarm_policy()
        )
        policy = _broadcast_alarm_policy(policy, output.teacher_targets.device)
        values["alarm_policy"] = policy
        values["collapse_fired"] = list(policy["alarm_reasons"])
        return values

    def state_dict(self) -> dict[str, object]:
        return {
            "history": {name: list(values) for name, values in self.history.items()}
        }

    def load_state_dict(self, state: dict[str, object]) -> None:
        saved = state.get("history", {})
        if not isinstance(saved, dict):
            raise TypeError("monitor history checkpoint is malformed")
        self.history = {
            name: [float(value) for value in saved.get(name, [])][
                -self.thresholds.trend_windows :
            ]
            for name in self.history
        }
