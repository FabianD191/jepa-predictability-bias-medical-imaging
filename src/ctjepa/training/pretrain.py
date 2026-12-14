"""Production pretraining loop for variable-length 3-D CT JEPA."""

from __future__ import annotations

import copy
import json
import math
import os
import random
import signal
import socket
import time
from dataclasses import dataclass, replace
from datetime import timedelta
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader

from ctjepa.data.batching import maximum_patch_grid_zyx
from ctjepa.data.gpu_transforms import (
    AugmentationConfig,
    augment_image_body,
    prepare_volume,
)
from ctjepa.data.sampler import (
    AcquisitionScheduleSampler,
    ScheduleEntry,
    distributed_token_budget_batches,
    feasible_epoch_presentations,
    load_pretraining_records,
)
from ctjepa.data.split_policy import split_plan_info
from ctjepa.data.training import (
    CycledRAMScheduleDataset,
    Stage4ScheduleDataset,
    deterministic_worker_init,
    identity_collate,
    preload_cycled_buffer,
)
from ctjepa.evaluation.online_probe import OnlineProbe
from ctjepa.masks import MaskSampler, MaskSamplerConfig
from ctjepa.models.ema import update_ema_teacher
from ctjepa.models.jepa import CTJEPA
from ctjepa.training.checkpoint import (
    CheckpointManager,
    RequeueSignal,
    TrainPosition,
    capture_rng_state,
)
from ctjepa.training.loss import ForegroundJEPALoss
from ctjepa.training.monitors import CollapseMonitor, CollapseThresholds
from ctjepa.training.schedules import MaskSchedule, ScheduleConfig, TrainingSchedules
from ctjepa.utils.distributed import (
    OverlappedGradientReducer,
    barrier,
    destroy_distributed,
)
from ctjepa.utils.logging import RunLogger


@dataclass(frozen=True)
class OptimizerBatchPlan:
    global_size: int
    global_estimated_tokens: int
    local_size: int
    local_estimated_tokens: int
    schedule_offset_after: int


def _process_rss_mib() -> float:
    """Return this rank resident set without adding a psutil dependency."""
    resident_pages = int(Path("/proc/self/statm").read_text().split()[1])
    return resident_pages * os.sysconf("SC_PAGE_SIZE") / (1024.0**2)


def _child_process_count() -> float:
    """Return direct children so per-epoch DataLoader lifetime is observable."""
    children = Path(f"/proc/self/task/{os.getpid()}/children")
    try:
        return float(len(children.read_text().split()))
    except (FileNotFoundError, PermissionError):
        return -1.0


def _cuda_memory_profile(device: torch.device) -> dict[str, float]:
    if device.type != "cuda":
        return {
            "cuda_reserved_bytes": 0.0,
            "cuda_allocated_bytes": 0.0,
            "cuda_peak_allocated_bytes": 0.0,
            "cuda_peak_reserved_bytes": 0.0,
            "cuda_inactive_split_bytes": 0.0,
            "cuda_num_alloc_retries": 0.0,
            "cuda_num_ooms": 0.0,
        }
    stats = torch.cuda.memory_stats(device)
    return {
        "cuda_reserved_bytes": float(stats.get("reserved_bytes.all.current", 0)),
        "cuda_allocated_bytes": float(stats.get("allocated_bytes.all.current", 0)),
        "cuda_peak_allocated_bytes": float(stats.get("allocated_bytes.all.peak", 0)),
        "cuda_peak_reserved_bytes": float(stats.get("reserved_bytes.all.peak", 0)),
        "cuda_inactive_split_bytes": float(
            stats.get("inactive_split_bytes.all.current", 0)
        ),
        "cuda_num_alloc_retries": float(stats.get("num_alloc_retries", 0)),
        "cuda_num_ooms": float(stats.get("num_ooms", 0)),
    }


def _all_rank_profile(
    fields: tuple[str, ...],
    values: tuple[float, ...],
    device: torch.device,
) -> list[dict[str, float]]:
    if len(fields) != len(values):
        raise ValueError("profile fields and values differ in length")
    local = torch.tensor(values, dtype=torch.float64, device=device)
    if dist.is_initialized():
        gathered = [torch.empty_like(local) for _ in range(dist.get_world_size())]
        dist.all_gather(gathered, local)
    else:
        gathered = [local]
    return [
        {
            field: float(value)
            for field, value in zip(fields, row.detach().cpu().tolist())
        }
        for row in gathered
    ]


def _rank_topology(rank: int, local_rank: int) -> list[dict[str, Any]]:
    local = {
        "rank": rank,
        "local_rank": local_rank,
        "hostname": socket.gethostname(),
    }
    if not dist.is_initialized():
        return [local]
    gathered: list[dict[str, Any] | None] = [None] * dist.get_world_size()
    dist.all_gather_object(gathered, local)
    return [value for value in gathered if value is not None]


def epoch_rank_loader_plan(
    schedule: list[ScheduleEntry],
    *,
    rank: int,
    world_size: int,
    token_budget: int,
    maximum_volumes: int,
    schedule_offset: int = 0,
    allow_oversize_singletons: bool = False,
) -> tuple[list[ScheduleEntry], list[list[int]], list[OptimizerBatchPlan]]:
    """Build one nonempty token-budgeted micro-batch per rank and step."""
    distributed_batches = distributed_token_budget_batches(
        schedule,
        world_size=world_size,
        token_budget=token_budget,
        maximum_volumes=maximum_volumes,
        allow_oversize_singletons=allow_oversize_singletons,
    )
    local_entries: list[ScheduleEntry] = []
    local_microbatch_indices: list[list[int]] = []
    plans: list[OptimizerBatchPlan] = []
    consumed = 0
    for rank_batches in distributed_batches:
        global_entries = [entry for batch in rank_batches for entry in batch]
        next_consumed = consumed + len(global_entries)
        if next_consumed <= schedule_offset:
            consumed = next_consumed
            continue
        if consumed < schedule_offset:
            raise ValueError("checkpoint offset is not an optimiser-step boundary")
        local_batch = rank_batches[rank]
        if not local_batch:
            raise RuntimeError("rank received an empty optimiser micro-batch")
        start = len(local_entries)
        local_entries.extend(local_batch)
        local_microbatch_indices.append(list(range(start, start + len(local_batch))))
        plans.append(
            OptimizerBatchPlan(
                global_size=len(global_entries),
                global_estimated_tokens=sum(
                    entry.estimated_tokens for entry in global_entries
                ),
                local_size=len(local_batch),
                local_estimated_tokens=sum(
                    entry.estimated_tokens for entry in local_batch
                ),
                schedule_offset_after=next_consumed,
            )
        )
        consumed = next_consumed
    return local_entries, local_microbatch_indices, plans


def _worker_states(seed: int, workers: int) -> dict[int, torch.Tensor]:
    return {
        worker: torch.Generator().manual_seed(seed + worker).get_state()
        for worker in range(workers)
    }


def _to_prepared(
    loaded: list[Any],
    *,
    device: torch.device,
    augmentation: AugmentationConfig,
    training: bool,
    patch_size_zyx: tuple[int, int, int] = (8, 16, 16),
    spacing_zyx: tuple[float, float, float] = (3.0, 1.5, 1.5),
    maximum_patch_grid: tuple[int, int, int] = (20, 20, 20),
    coordinate_unit_mm: float = 24.0,
) -> list[Any]:
    prepared = []
    # The patch-embedding convolution runs under bfloat16 autocast, so keeping
    # the windowed channels in bfloat16 is numerically equivalent and halves the
    # largest tensor in the pipeline. This matters at the high-resolution cache,
    # where one volume carries 3.375x the voxels of the coarse cache.
    channel_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    for item in loaded:
        image = torch.as_tensor(item.image).to(device, non_blocking=True)
        body = torch.as_tensor(item.body).to(device, non_blocking=True)
        if training:
            image, body = augment_image_body(image, body, config=augmentation)
        prepared.append(
            prepare_volume(
                image,
                body,
                training=training,
                require_cuda=device.type == "cuda",
                patch_size_zyx=patch_size_zyx,
                spacing_zyx=spacing_zyx,
                max_patches_per_axis=maximum_patch_grid,
                coordinate_unit_mm=coordinate_unit_mm,
                channel_dtype=channel_dtype,
            )
        )
    return prepared


def validate_cache_geometry(
    metadata: dict[str, Any],
    *,
    spacing_xyz: tuple[float, float, float],
    patch_size_zyx: tuple[int, int, int],
    sample_id: str,
    isotropy_tolerance: float = 0.05,
) -> dict[str, Any]:
    """Fail loudly when the staged cache disagrees with the configured geometry.

    Several caches with different voxel spacings coexist, and the launcher picks
    a cache root by name. Without this check a mismatch is silent: the token
    size and every physical coordinate would be wrong, and only the trained
    model would show it.
    """
    cached = metadata.get("spacing_xyz")
    if cached is None:
        raise RuntimeError(f"{sample_id}: stage4 record carries no spacing_xyz")
    cached_xyz = tuple(float(value) for value in cached)
    if len(cached_xyz) != 3 or any(
        abs(actual - expected) > 1e-6
        for actual, expected in zip(cached_xyz, spacing_xyz)
    ):
        raise RuntimeError(
            f"{sample_id}: cache spacing_xyz {cached_xyz} does not match the "
            f"configured data.spacing_xyz {tuple(spacing_xyz)}. The staged cache "
            "and the selected data config disagree."
        )
    spacing_zyx = tuple(reversed(cached_xyz))
    token_mm = tuple(
        patch * spacing for patch, spacing in zip(patch_size_zyx, spacing_zyx)
    )
    spread = max(token_mm) - min(token_mm)
    return {
        "spacing_xyz": list(cached_xyz),
        "token_size_mm_zyx": list(token_mm),
        "token_isotropic": bool(spread <= isotropy_tolerance * max(token_mm)),
    }


def _parameter_groups(model: CTJEPA) -> list[dict[str, Any]]:
    decay: list[torch.nn.Parameter] = []
    no_decay: list[torch.nn.Parameter] = []
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        if parameter.ndim <= 1 or name.endswith(".bias"):
            no_decay.append(parameter)
        else:
            decay.append(parameter)
    return [
        {"params": decay, "apply_weight_decay": True},
        {"params": no_decay, "weight_decay": 0.0, "apply_weight_decay": False},
    ]


def _gather_runtime_states(
    mask_sampler: MaskSampler,
    monitor: CollapseMonitor,
    worker_states: dict[int, torch.Tensor],
    world_size: int,
) -> list[dict[str, Any]]:
    local = {
        "rng": capture_rng_state(worker_states),
        "mask_sampler": mask_sampler.state_dict(),
        "monitor": monitor.state_dict(),
    }
    if world_size == 1:
        return [local]
    gathered: list[dict[str, Any] | None] = [None] * world_size
    dist.all_gather_object(gathered, local)
    return [value for value in gathered if value is not None]


def _checkpoint_config(config: dict[str, Any]) -> dict[str, Any]:
    """Remove rank-, node- and job-local fields while retaining world size."""
    result = copy.deepcopy(config)
    result["distributed"] = {"world_size": int(config["distributed"]["world_size"])}
    # Both live under $TMPDIR, so they change whenever the job id or the node
    # changes. Keeping them in the comparison made a valid checkpoint
    # unresumable under a new job id.
    result["paths"]["stage4_root"] = "<node-local-stage4>"
    result["paths"]["index"] = "<node-local-index>"
    if result["checkpoint"].get("signal_file") is not None:
        result["checkpoint"]["signal_file"] = "<job-local-signal-file>"
    return result


# Only these sections define the training problem. Logging cadence, checkpoint
# intervals and probe settings may change across a resume without invalidating
# the run, so they are deliberately excluded.
RESUME_CRITICAL_SECTIONS = ("seed", "data", "model", "mask", "optim")


def _resume_signature(
    config: dict[str, Any], *, include_world_size: bool
) -> dict[str, Any]:
    signature = {
        section: copy.deepcopy(config[section])
        for section in RESUME_CRITICAL_SECTIONS
        if section in config
    }
    if include_world_size:
        signature["world_size"] = int(config["distributed"]["world_size"])
    return signature


def _resume_signatures(
    saved_config: dict[str, Any], current_config: dict[str, Any]
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build signatures, migrating only checkpoints from before split IDs existed."""
    saved = _resume_signature(saved_config, include_world_size=False)
    current = _resume_signature(current_config, include_world_size=False)
    saved_data = saved.get("data", {})
    current_data = current.get("data", {})
    if (
        "split_policy_id" not in saved_data
        and current_data.get("split_policy_id") == "manuscript_v1"
    ):
        saved_data["split_policy_id"] = "manuscript_v1"
        saved_data["split_membership_digest"] = current_data.get(
            "split_membership_digest"
        )
    return saved, current


def _describe_resume_mismatch(
    saved: dict[str, Any], current: dict[str, Any]
) -> list[str]:
    keys = sorted(set(saved) | set(current))
    return [
        f"{key}: checkpoint={saved.get(key)!r} run={current.get(key)!r}"
        for key in keys
        if saved.get(key) != current.get(key)
    ]


def _rank_zero_signal_file_requested(signal_file: Path | None, rank: int) -> bool:
    """Read a Slurm request marker on one rank; the caller globalises it."""
    return rank == 0 and signal_file is not None and signal_file.is_file()


def _synchronise_checkpoint_reasons(
    *,
    checkpoint_due: bool,
    signal_requested: bool,
    runtime_stop: bool,
    device: torch.device,
) -> tuple[bool, bool, bool]:
    """Keep every rank on the same side of checkpoint control flow."""
    reasons = torch.tensor(
        [checkpoint_due, signal_requested, runtime_stop],
        device=device,
        dtype=torch.int32,
    )
    if dist.is_initialized():
        dist.all_reduce(reasons, op=dist.ReduceOp.MAX)
    values = reasons.cpu().tolist()
    return bool(values[0]), bool(values[1]), bool(values[2])


def _distributed_any(value: bool, device: torch.device) -> bool:
    flag = torch.tensor(value, device=device, dtype=torch.int32)
    if dist.is_initialized():
        dist.all_reduce(flag, op=dist.ReduceOp.MAX)
    return bool(flag.item())


def _global_batch_counts(
    *,
    local_volumes: int,
    local_encoder_tokens: int,
    local_target_tokens: int,
    device: torch.device,
) -> tuple[int, int, int]:
    counts = torch.tensor(
        [local_volumes, local_encoder_tokens, local_target_tokens],
        device=device,
        dtype=torch.int64,
    )
    if dist.is_initialized():
        dist.all_reduce(counts, op=dist.ReduceOp.SUM)
    values = counts.cpu().tolist()
    return int(values[0]), int(values[1]), int(values[2])


def _uniform_sample_mean_loss(
    local_mean_loss: torch.Tensor,
    *,
    local_samples: int,
    global_samples: int,
) -> torch.Tensor:
    if local_samples <= 0 or global_samples < local_samples:
        raise ValueError("invalid local/global sample counts")
    # Gradient all-reduction is SUM, so these coefficients give every global
    # sample exactly 1 / global_samples weight even when rank counts differ.
    return local_mean_loss * (local_samples / global_samples)


def _checkpoint_due(
    global_step: int,
    every_steps: int,
    *,
    early_steps: tuple[int, ...] = (),
) -> bool:
    if every_steps <= 0:
        raise ValueError("checkpoint step interval must be positive")
    if any(step <= 0 for step in early_steps):
        raise ValueError("early checkpoint steps must be positive")
    return global_step > 0 and (
        global_step % every_steps == 0 or global_step in early_steps
    )


def _crossed_checkpoint_milestones(
    previous_presentations: int,
    current_presentations: int,
    total_presentations: int,
    fractions: tuple[float, ...],
) -> tuple[str, ...]:
    if not 0 <= previous_presentations <= current_presentations <= total_presentations:
        raise ValueError("invalid presentation interval for checkpoint milestones")
    if tuple(sorted(set(fractions))) != fractions or any(
        fraction <= 0.0 or fraction > 1.0 for fraction in fractions
    ):
        raise ValueError(
            "checkpoint milestone fractions must be sorted unique values in (0, 1]"
        )
    labels: list[str] = []
    for fraction in fractions:
        threshold = math.ceil(fraction * total_presentations)
        if previous_presentations < threshold <= current_presentations:
            labels.append(f"milestone-{round(100 * fraction):03d}")
    if len(labels) != len(set(labels)):
        raise ValueError("checkpoint milestone fractions produce duplicate labels")
    return tuple(labels)


def _apply_collapse_alarm_action(action: str, reasons: list[str]) -> None:
    if action == "warn":
        return
    if action == "terminate":
        raise RuntimeError(f"collapse alarm terminated training: {reasons}")
    raise ValueError("collapse alarm action must be warn or terminate")


def _broadcast_rank_zero_error(
    error: BaseException | None, device: torch.device
) -> str | None:
    failed = torch.tensor(error is not None, device=device, dtype=torch.int32)
    if dist.is_initialized():
        dist.broadcast(failed, src=0)
    if not bool(failed.item()):
        return None
    return repr(error) if error is not None else "rank-0 operation failed"


def _rank_zero_log(
    logger: RunLogger | None,
    values: dict[str, Any],
    *,
    step: int | None,
    device: torch.device,
    finish: bool = False,
) -> None:
    error: BaseException | None = None
    if logger is not None:
        try:
            logger.log(values, step=step)
            if finish:
                logger.finish()
        except BaseException as caught:
            error = caught
    error_text = _broadcast_rank_zero_error(error, device)
    if error_text is not None:
        raise RuntimeError(f"rank-0 logging failed: {error_text}")


def _flatten_metrics(prefix: str, value: Any, output: dict[str, float]) -> None:
    if isinstance(value, dict):
        for key, nested in value.items():
            _flatten_metrics(f"{prefix}/{key}" if prefix else str(key), nested, output)
    elif isinstance(value, (int, float, bool)):
        output[prefix] = float(value)


def train(config: dict[str, Any]) -> None:
    rank = int(config["distributed"]["rank"])
    world_size = int(config["distributed"]["world_size"])
    local_rank = int(config["distributed"]["local_rank"])
    if bool(config["runtime"].get("deterministic", True)):
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.use_deterministic_algorithms(True)
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)
    else:
        device = torch.device("cpu")
    if world_size > 1 and not dist.is_initialized():
        # Rank 0 performs the online probe and every checkpoint write while the
        # other ranks wait inside a collective, so the timeout must exceed the
        # slowest rank-0-only operation or the whole job dies on an opaque NCCL
        # error instead of just running slowly.
        dist.init_process_group(
            "nccl",
            rank=rank,
            world_size=world_size,
            device_id=device,
            timeout=timedelta(
                seconds=int(config["runtime"].get("collective_timeout_seconds", 1800))
            ),
        )

    seed = int(config["seed"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    paths = config["paths"]
    patch_size_zyx = tuple(int(value) for value in config["data"]["patch_size_zyx"])
    spacing_xyz = tuple(float(value) for value in config["data"]["spacing_xyz"])
    if len(patch_size_zyx) != 3 or len(spacing_xyz) != 3:
        raise ValueError("patch_size_zyx and spacing_xyz must have length three")
    spacing_zyx = tuple(reversed(spacing_xyz))
    maximum_extent_mm = float(config["data"]["maximum_extent_mm"])
    rope_unit_mm = float(config["data"].get("rope_unit_mm", 24.0))
    maximum_patch_grid = maximum_patch_grid_zyx(
        patch_size_zyx=patch_size_zyx,
        spacing_zyx=spacing_zyx,
        maximum_extent_mm=maximum_extent_mm,
    )
    # A subset-staged cache (short test jobs) declares itself next to the index,
    # so the trainer relaxes completeness and mixture checks without needing a
    # separate config switch that could drift from what was actually staged.
    staging_marker = Path(paths["index"]).parent / "staging.json"
    staging = json.loads(staging_marker.read_text()) if staging_marker.is_file() else {}
    partial_cache = bool(staging.get("subset", False))
    sampling_metadata = Path(paths["sampling_metadata"])
    split_info = split_plan_info(
        sampling_metadata,
        expected_policy=str(config["data"].get("split_policy_id", "manuscript_v1")),
    )
    config["data"]["split_policy_id"] = split_info["split_policy_id"]
    config["data"]["split_membership_digest"] = split_info["split_membership_digest"]
    records = load_pretraining_records(
        sampling_metadata,
        Path(paths["index"]),
        patch_size_zyx=patch_size_zyx,
        working_spacing_zyx=spacing_zyx,
        maximum_extent_mm=maximum_extent_mm,
        allow_partial_index=partial_cache,
    )
    if not records:
        raise RuntimeError("no pretraining records resolved from the staged cache")
    ram_buffer_count = int(config["data"].get("ram_buffer_volumes", 0))
    ram_buffer = (
        preload_cycled_buffer(
            records,
            Path(paths["stage4_root"]),
            count=ram_buffer_count,
            seed=int(config["seed"]) + rank * 1_000_003,
        )
        if ram_buffer_count > 0
        else []
    )
    epoch_presentations = int(config["data"]["epoch_presentations"])
    if partial_cache:
        # A subset cache cannot supply a full-corpus epoch. Bounding by the total
        # acquisition count is not enough: the alpha-weighted mixture can still
        # hand one small dataset a target it cannot meet under the patient cap,
        # so bound by the per-dataset feasibility as well.
        grouped: dict[str, set[str]] = {}
        for record in records:
            grouped.setdefault(record.dataset, set()).add(record.acquisition_id)
        acquisition_counts = {name: len(ids) for name, ids in grouped.items()}
        epoch_presentations = min(
            epoch_presentations,
            sum(acquisition_counts.values()),
            feasible_epoch_presentations(
                acquisition_counts,
                alpha=float(config["data"]["alpha"]),
                patient_cap=int(config["data"]["patient_cap"]),
            ),
        )
        if epoch_presentations < 1:
            raise RuntimeError("staged subset is too small to form an epoch")
    sampler = AcquisitionScheduleSampler(
        records,
        alpha=float(config["data"]["alpha"]),
        patient_cap=int(config["data"]["patient_cap"]),
        seed=seed,
        epoch_presentations=epoch_presentations,
    )
    model = CTJEPA(
        variant=str(config["model"]["variant"]),
        activation_checkpointing=bool(config["model"]["activation_checkpointing"]),
        predictor_width=int(config["model"]["predictor_width"]),
        predictor_depth=int(config["model"]["predictor_depth"]),
        predictor_heads=int(config["model"]["predictor_heads"]),
        patch_size_zyx=patch_size_zyx,
        token_bucket_multiple=(
            int(config["model"]["token_bucket_multiple"])
            if config["model"].get("token_bucket_multiple")
            else None
        ),
        compile_blocks=bool(config["model"]["compile_blocks"]),
        gathered_patch_embed=bool(config["model"].get("gathered_patch_embed", True)),
    ).to(device)
    criterion = ForegroundJEPALoss(beta=float(config["optim"]["foreground_beta"]))
    optimizer = torch.optim.AdamW(
        _parameter_groups(model),
        lr=float(config["optim"]["peak_lr"]),
        betas=(0.9, 0.95),
        eps=1e-8,
    )
    schedules = TrainingSchedules(
        ScheduleConfig(
            main_presentations=(
                int(config["optim"]["main_epochs"]) * epoch_presentations
            ),
            cooldown_presentations=(
                int(config["optim"]["cooldown_epochs"]) * epoch_presentations
            ),
            peak_lr=float(config["optim"]["peak_lr"]),
            minimum_lr=float(config["optim"]["minimum_lr"]),
            warmup_fraction=float(config["optim"]["warmup_fraction"]),
            weight_decay_start=float(config["optim"]["weight_decay_start"]),
            weight_decay_end=float(config["optim"]["weight_decay_end"]),
            ema_start=float(config["optim"]["ema_start"]),
            ema_end=float(config["optim"]["ema_end"]),
            lr_decay_horizon=str(config["optim"].get("lr_decay_horizon", "total")),
            lr_scaling=str(config["optim"].get("lr_scaling", "sqrt")),
            ema_scaling=str(config["optim"].get("ema_scaling", "linear")),
            reference_volumes=int(config["optim"]["nominal_reference_volumes"]),
        )
    )
    mask_schedule = MaskSchedule(
        context_ratio=float(config["mask"]["context_ratio"]),
        context_dropout=float(config["mask"]["context_dropout"]),
    )
    mask_config = config["mask"]
    mask_sampler = MaskSampler(
        MaskSamplerConfig(
            context_ratio=mask_schedule.context_ratio,
            context_dropout=mask_schedule.context_dropout,
            mode_shares=tuple(float(v) for v in mask_config["mode_shares"]),
            large_block_scale=tuple(float(v) for v in mask_config["large_block_scale"]),
            multiscale_inplane_buckets=tuple(
                tuple(float(bound) for bound in bucket)
                for bucket in mask_config["multiscale_inplane_buckets"]
            ),
            multiscale_depth_scale=tuple(
                float(v) for v in mask_config["multiscale_depth_scale"]
            ),
            maximum_blocks=int(mask_config["maximum_blocks"]),
            cross_slab_gap_patches=int(mask_config["cross_slab_gap_patches"]),
        ),
        seed=seed + rank * 1_000_003,
    )
    # The grace period must outlast warmup. Feature statistics contract sharply
    # while the EMA teacher chases a fast-moving student, which trips the
    # geometric indicators even though the decisive loss-to-trivial ratio is
    # falling; alarming on every run is how an alarm becomes ignorable.
    monitor = CollapseMonitor(
        CollapseThresholds(
            grace_steps=int(config["monitor"].get("grace_steps", 2048)),
            trend_windows=int(config["monitor"].get("trend_windows", 5)),
        )
    )
    alarm_action = str(config["monitor"]["alarm_action"]).lower()
    if alarm_action not in {"warn", "terminate"}:
        raise ValueError("monitor.alarm_action must be warn or terminate")
    position = TrainPosition()
    checkpoint = CheckpointManager(
        Path(paths["checkpoints"]),
        keep_last=int(config["checkpoint"].get("keep_last", 3)),
        keep_best=bool(config["checkpoint"].get("keep_best", False)),
    )
    worker_states = _worker_states(
        seed + rank * 100_000,
        int(config["data"]["workers"]),
    )
    allow_world_size_change = bool(
        config["runtime"].get("allow_world_size_change", False)
    )
    latest = checkpoint.resolve_latest() if bool(config["resume"]) else None
    resume_report: dict[str, Any] = {}
    if latest is not None:
        position, restored_worker_states, saved_config = checkpoint.load(
            latest,
            model=model,
            optimizer=optimizer,
            schedules=schedules,
            mask_schedule=mask_schedule,
            mask_sampler=mask_sampler,
            monitor=monitor,
            rank=rank,
            allow_world_size_change=allow_world_size_change,
        )
        saved_world_size = int(saved_config["distributed"]["world_size"])
        world_size_changed = saved_world_size != world_size
        if world_size_changed and not allow_world_size_change:
            raise ValueError(
                f"checkpoint was written at world size {saved_world_size} but this "
                f"run has {world_size}. Set runtime.allow_world_size_change=true to "
                "continue: schedules are presentation-based and therefore world-size "
                "invariant, but per-rank RNG streams are re-derived rather than "
                "restored."
            )
        saved_signature, current_signature = _resume_signatures(saved_config, config)
        mismatch = _describe_resume_mismatch(saved_signature, current_signature)
        if mismatch:
            raise ValueError(
                "training-critical configuration changed across resume: "
                + "; ".join(mismatch)
            )
        if restored_worker_states is not None:
            worker_states = restored_worker_states
        resume_report = {
            "event": "resumed",
            "checkpoint": str(latest),
            "global_step": position.global_step,
            "epoch": position.epoch,
            "schedule_offset": position.schedule_offset,
            "saved_world_size": saved_world_size,
            "world_size": world_size,
            "rng_streams_rederived": restored_worker_states is None,
        }

    logger = None
    online_probe = None
    initialization_error: BaseException | None = None
    if rank == 0:
        try:
            logger = RunLogger(
                Path(paths["log"]),
                wandb_enabled=bool(config["logging"]["wandb"]),
                wandb_project=str(config["logging"]["project"]),
                wandb_mode=str(config["logging"].get("wandb_mode", "offline")),
                resolved_config=_checkpoint_config(config),
            )
            if bool(config["probe"]["enabled"]):
                online_probe = OnlineProbe(
                    manifest_path=Path(config["probe"]["manifest"]),
                    label_path=Path(config["probe"]["labels"]),
                    stage4_root=Path(paths["stage4_root"]),
                    organ_names=list(config["probe"]["organ_names"]),
                    patch_size_zyx=patch_size_zyx,
                    spacing_zyx=spacing_zyx,
                    maximum_patch_grid=maximum_patch_grid,
                    tokens_per_scan=int(config["probe"]["tokens_per_scan"]),
                    linear_steps=int(config["probe"]["linear_steps"]),
                    seed=seed,
                    allow_missing=partial_cache,
                    expected_split_policy_id=config["data"]["split_policy_id"],
                    expected_split_membership_digest=config["data"][
                        "split_membership_digest"
                    ],
                )
        except BaseException as error:
            initialization_error = error
    initialization_error_text = _broadcast_rank_zero_error(initialization_error, device)
    if initialization_error_text is not None:
        raise RuntimeError(
            f"rank-0 logger/probe initialization failed: {initialization_error_text}"
        )
    if resume_report:
        _rank_zero_log(logger, resume_report, step=position.global_step, device=device)
    signal_state = RequeueSignal()
    signal_state.install()
    signal_file_value = config["checkpoint"].get("signal_file")
    signal_file = (
        Path(str(signal_file_value)) if signal_file_value is not None else None
    )
    augmentation = AugmentationConfig(
        enabled=bool(config["data"]["augmentation"]),
        affine_convention=str(config["data"].get("affine_convention", "xyz_correct")),
    )
    total_epochs = int(config["optim"]["main_epochs"]) + int(
        config["optim"]["cooldown_epochs"]
    )
    trainable = [value for value in model.parameters() if value.requires_grad]
    gradient_reducer = OverlappedGradientReducer(
        trainable,
        bucket_bytes=int(config["distributed"].get("bucket_bytes", 25 * 2**20)),
        enabled=bool(config["distributed"].get("overlap_gradient_reduction", True)),
    )
    last_training_loss = position.best_training_loss
    expected_presentations = (
        position.epoch * epoch_presentations + position.schedule_offset
    )
    if schedules.presentations != expected_presentations:
        raise ValueError(
            "checkpoint presentation schedule disagrees with train position"
        )
    if mask_schedule.presentations != expected_presentations:
        raise ValueError("checkpoint mask schedule disagrees with train position")

    profiling_enabled = bool(config.get("profiling", {}).get("enabled", False))
    detailed_timing = bool(config.get("profiling", {}).get("detailed_timing", False))
    data_path = str(config.get("profiling", {}).get("data_path", "unspecified"))
    if (data_path == "ram_cycle") != bool(ram_buffer):
        raise ValueError(
            "profiling.data_path=ram_cycle must exactly match a nonempty RAM buffer"
        )
    profile_started = time.perf_counter()
    previous_step_compute_finished: float | None = None
    geometry_report: dict[str, Any] | None = None
    probe_failed = False
    if profiling_enabled:
        topology = _rank_topology(rank, local_rank)
        _rank_zero_log(
            logger,
            {
                "event": "profile_topology",
                "data_path": data_path,
                "ram_buffer_volumes_per_rank": len(ram_buffer),
                "stage4_root": str(paths["stage4_root"]),
                "cuda_allocator_config": os.environ.get(
                    "PYTORCH_CUDA_ALLOC_CONF", "default"
                ),
                "detailed_timing": detailed_timing,
                "patch_size_zyx": list(patch_size_zyx),
                "spacing_xyz": list(spacing_xyz),
                "maximum_extent_mm": maximum_extent_mm,
                "allow_oversize_singletons": bool(
                    config["data"].get("allow_oversize_singletons", False)
                ),
                "ranks": topology,
            },
            step=position.global_step,
            device=device,
        )

    for epoch in range(position.epoch, total_epochs):
        epoch_boundary_started = time.perf_counter()
        epoch_rss_before_mib = _process_rss_mib()
        schedule_started = time.perf_counter()
        schedule = sampler.schedule(epoch)
        composition = sampler.assert_composition(schedule, strict=not partial_cache)
        schedule_seconds = time.perf_counter() - schedule_started
        offset = position.schedule_offset if epoch == position.epoch else 0
        plan_started = time.perf_counter()
        entries, microbatch_indices, plans = epoch_rank_loader_plan(
            schedule,
            rank=rank,
            world_size=world_size,
            token_budget=int(config["data"]["token_budget"]),
            maximum_volumes=int(config["data"]["maximum_volumes"]),
            schedule_offset=offset,
            allow_oversize_singletons=bool(
                config["data"].get("allow_oversize_singletons", False)
            ),
        )
        plan_seconds = time.perf_counter() - plan_started
        # The plan is deterministic, so every rank derives the same LR scale for
        # the global batch this world size actually produces.
        batch_values = (
            schedules.set_global_batch(
                sum(plan.global_size for plan in plans) / len(plans)
            )
            if plans
            else {}
        )
        loader_started = time.perf_counter()
        dataset = (
            CycledRAMScheduleDataset(entries, ram_buffer)
            if ram_buffer
            else Stage4ScheduleDataset(entries, Path(paths["stage4_root"]))
        )
        loader_generator = torch.Generator().manual_seed(seed + epoch * 10_007 + rank)
        loader = DataLoader(
            dataset,
            batch_sampler=microbatch_indices,
            num_workers=int(config["data"]["workers"]),
            collate_fn=identity_collate,
            pin_memory=True,
            # This loader is rebuilt for every deterministic epoch schedule, so
            # persistent workers cannot be reused. Let the exhausted iterator
            # shut them down before the next epoch instead of retaining an
            # otherwise orphaned rank-local worker pool.
            persistent_workers=False,
            prefetch_factor=(
                int(config["data"]["prefetch_factor"])
                if int(config["data"]["workers"]) > 0
                else None
            ),
            worker_init_fn=deterministic_worker_init,
            generator=loader_generator,
        )
        iterator: Iterator[list[Any]] = iter(loader)
        loader_init_seconds = time.perf_counter() - loader_started
        epoch_boundary_seconds = time.perf_counter() - epoch_boundary_started
        epoch_values: dict[str, Any] = {
            "event": "epoch_start",
            "epoch": epoch,
            "composition": composition,
            "optimizer_steps": len(plans),
            **{f"batch/{key}": value for key, value in batch_values.items()},
        }
        if profiling_enabled:
            epoch_values["profile/elapsed_seconds"] = (
                time.perf_counter() - profile_started
            )
            epoch_values["profile/ranks"] = _all_rank_profile(
                (
                    "schedule_seconds",
                    "plan_seconds",
                    "loader_init_seconds",
                    "epoch_boundary_seconds",
                    "rss_before_mib",
                    "rss_after_mib",
                    "worker_child_processes",
                ),
                (
                    schedule_seconds,
                    plan_seconds,
                    loader_init_seconds,
                    epoch_boundary_seconds,
                    epoch_rss_before_mib,
                    _process_rss_mib(),
                    _child_process_count(),
                ),
                device,
            )
        _rank_zero_log(
            logger,
            epoch_values,
            step=position.global_step,
            device=device,
        )

        for plan in plans:
            if profiling_enabled and device.type == "cuda":
                torch.cuda.synchronize(device)
            step_started = time.perf_counter()
            inter_step_overhead_seconds = (
                0.0
                if previous_step_compute_finished is None
                else step_started - previous_step_compute_finished
            )
            optimizer.zero_grad(set_to_none=True)
            loader_wait_started = time.perf_counter()
            loaded = next(iterator)
            loader_wait_seconds = time.perf_counter() - loader_wait_started
            if len(loaded) != plan.local_size:
                raise RuntimeError("loader/planner local batch mismatch")
            if geometry_report is None:
                geometry_report = validate_cache_geometry(
                    loaded[0].metadata,
                    spacing_xyz=spacing_xyz,
                    patch_size_zyx=patch_size_zyx,
                    sample_id=loaded[0].entry.sample_id,
                )
                _rank_zero_log(
                    logger,
                    {"event": "cache_geometry_validated", **geometry_report},
                    step=position.global_step,
                    device=device,
                )
            local_volumes = len(loaded)
            prepare_started = time.perf_counter()
            prepared = _to_prepared(
                loaded,
                device=device,
                augmentation=augmentation,
                training=True,
                patch_size_zyx=patch_size_zyx,
                spacing_zyx=spacing_zyx,
                maximum_patch_grid=maximum_patch_grid,
                coordinate_unit_mm=rope_unit_mm,
            )
            # One device transfer for the whole micro-batch. Reading each
            # volume's count separately cost 48 pipeline drains per step
            # (16 here plus 16 each inside the student and teacher embeddings),
            # which showed up as forward-time jitter and, because every rank
            # waits for the slowest at the next collective, as idle GPUs.
            token_counts = [
                int(value)
                for value in torch.stack([item.keep.sum() for item in prepared])
                .cpu()
                .tolist()
            ]
            prepared = [
                replace(item, token_count=count)
                for item, count in zip(prepared, token_counts)
            ]
            local_encoder_tokens = sum(token_counts)
            if detailed_timing and device.type == "cuda":
                torch.cuda.synchronize(device)
            prepare_seconds = (
                time.perf_counter() - prepare_started if detailed_timing else 0.0
            )
            forward_started = time.perf_counter()
            with torch.autocast(
                device_type=device.type,
                dtype=torch.bfloat16,
                enabled=device.type == "cuda",
            ):
                output = model(prepared, mask_sampler)
                losses = criterion(output)
            if detailed_timing and device.type == "cuda":
                torch.cuda.synchronize(device)
            forward_seconds = (
                time.perf_counter() - forward_started if detailed_timing else 0.0
            )
            count_loss_started = time.perf_counter()
            local_target_tokens = sum(output.target_lengths)
            (
                global_volumes,
                global_encoder_tokens,
                global_target_tokens,
            ) = _global_batch_counts(
                local_volumes=local_volumes,
                local_encoder_tokens=local_encoder_tokens,
                local_target_tokens=local_target_tokens,
                device=device,
            )
            if global_volumes != plan.global_size:
                raise RuntimeError(
                    "realised global volume count differs from deterministic plan"
                )
            scaled_loss = _uniform_sample_mean_loss(
                losses.loss,
                local_samples=local_volumes,
                global_samples=global_volumes,
            )
            global_loss = scaled_loss.detach().to(torch.float32).clone()
            if dist.is_initialized():
                dist.all_reduce(global_loss, op=dist.ReduceOp.SUM)
            if detailed_timing and device.type == "cuda":
                torch.cuda.synchronize(device)
            count_loss_seconds = (
                time.perf_counter() - count_loss_started if detailed_timing else 0.0
            )
            backward_started = time.perf_counter()
            gradient_reducer.reset()
            scaled_loss.backward()
            # Kept unconditional: without it the gradient reduction absorbs the
            # unfinished backward tail, and train/allreduce_fraction silently
            # stops measuring communication (0.006 -> 0.25 with no change in
            # throughput). Removing it showed no measurable speed-up, so the
            # honest metric is worth more than the theoretical pipelining.
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            backward_seconds = (
                time.perf_counter() - backward_started if detailed_timing else 0.0
            )
            reduce_started = time.perf_counter()
            gradient_reducer.finish()
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            allreduce_seconds = time.perf_counter() - reduce_started
            grad_check_started = time.perf_counter()
            # Fold the per-parameter finite check into one device-side reduction.
            # Reading each tensor's flag separately cost one pipeline drain per
            # parameter -- 263 of them per step for ViT-B -- which starved CPU
            # run-ahead and showed up as forward-time jitter, and therefore as
            # every rank waiting for the slowest at the next collective.
            gradient_flags = [
                torch.isfinite(parameter.grad).all()
                for parameter in trainable
                if parameter.grad is not None
            ]
            non_finite = (
                (~torch.stack(gradient_flags).all()).to(torch.int32)
                if gradient_flags
                else torch.zeros((), dtype=torch.int32, device=device)
            )
            if dist.is_initialized():
                dist.all_reduce(non_finite, op=dist.ReduceOp.MAX)
            if bool(non_finite.item()):
                raise FloatingPointError(
                    f"non-finite gradient at step {position.global_step}"
                )
            grad_norm = torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            if detailed_timing and device.type == "cuda":
                torch.cuda.synchronize(device)
            grad_check_clip_seconds = (
                time.perf_counter() - grad_check_started if detailed_timing else 0.0
            )
            optimizer_started = time.perf_counter()
            schedule_values = schedules.apply_optimizer(optimizer, global_volumes)
            optimizer.step()
            if detailed_timing and device.type == "cuda":
                torch.cuda.synchronize(device)
            optimizer_seconds = (
                time.perf_counter() - optimizer_started if detailed_timing else 0.0
            )
            ema_started = time.perf_counter()
            update_ema_teacher(
                model.student,
                model.teacher,
                schedule_values["ema_momentum"],
            )
            if detailed_timing and device.type == "cuda":
                torch.cuda.synchronize(device)
            ema_seconds = time.perf_counter() - ema_started if detailed_timing else 0.0
            previous_presentations = schedules.presentations
            schedules.advance(global_volumes)
            mask_schedule.advance(global_volumes)
            milestone_names = _crossed_checkpoint_milestones(
                previous_presentations,
                schedules.presentations,
                schedules.config.total_presentations,
                tuple(
                    float(value)
                    for value in config["checkpoint"].get("milestone_fractions", [])
                ),
            )
            if profiling_enabled and device.type == "cuda":
                torch.cuda.synchronize(device)
            step_compute_finished = time.perf_counter()
            step_seconds = step_compute_finished - step_started
            previous_step_compute_finished = step_compute_finished
            compute_seconds = max(
                0.0,
                step_seconds - loader_wait_seconds - allreduce_seconds,
            )
            rank_profile: list[dict[str, float]] = []
            if profiling_enabled:
                memory_profile = _cuda_memory_profile(device)
                rank_profile = _all_rank_profile(
                    (
                        "estimated_tokens",
                        "encoder_tokens",
                        "target_tokens",
                        "volumes",
                        "loader_wait_seconds",
                        "compute_seconds",
                        "allreduce_seconds",
                        "inter_step_overhead_seconds",
                        "step_seconds",
                        "rss_mib",
                        "elapsed_seconds",
                        "cuda_reserved_bytes",
                        "cuda_allocated_bytes",
                        "cuda_peak_allocated_bytes",
                        "cuda_peak_reserved_bytes",
                        "cuda_inactive_split_bytes",
                        "cuda_num_alloc_retries",
                        "cuda_num_ooms",
                        "prepare_seconds",
                        "forward_seconds",
                        "count_loss_seconds",
                        "backward_seconds",
                        "grad_check_clip_seconds",
                        "optimizer_seconds",
                        "ema_seconds",
                    ),
                    (
                        float(plan.local_estimated_tokens),
                        float(local_encoder_tokens),
                        float(local_target_tokens),
                        float(local_volumes),
                        loader_wait_seconds,
                        compute_seconds,
                        allreduce_seconds,
                        inter_step_overhead_seconds,
                        step_seconds,
                        _process_rss_mib(),
                        time.perf_counter() - profile_started,
                        memory_profile["cuda_reserved_bytes"],
                        memory_profile["cuda_allocated_bytes"],
                        memory_profile["cuda_peak_allocated_bytes"],
                        memory_profile["cuda_peak_reserved_bytes"],
                        memory_profile["cuda_inactive_split_bytes"],
                        memory_profile["cuda_num_alloc_retries"],
                        memory_profile["cuda_num_ooms"],
                        prepare_seconds,
                        forward_seconds,
                        count_loss_seconds,
                        backward_seconds,
                        grad_check_clip_seconds,
                        optimizer_seconds,
                        ema_seconds,
                    ),
                    device,
                )
            position.schedule_offset = plan.schedule_offset_after
            _last_output, _last_losses = output, losses
            last_training_loss = float(global_loss.cpu())
            monitor_values: dict[str, Any] = {}
            collapse_fired: list[str] = []
            monitor_due = (
                position.global_step % int(config["logging"]["monitor_every_steps"])
                == 0
            )
            if monitor_due:
                monitor_values = monitor.compute(
                    step=position.global_step,
                    model=model,
                    output=output,
                    losses=losses,
                )
                collapse_fired = list(monitor_values["collapse_fired"])
            probe_values = None
            probe_due = (
                bool(config["probe"]["enabled"])
                and not probe_failed
                and position.global_step % int(config["logging"]["probe_every_steps"])
                == 0
            )
            if probe_due:
                probe_error: BaseException | None = None
                if online_probe is not None:
                    try:
                        probe_values = online_probe.run(
                            model,
                            device,
                            secondary=(
                                position.global_step
                                % int(config["probe"]["secondary_every_steps"])
                                == 0
                            ),
                        )
                    except BaseException as error:
                        probe_error = error
                probe_error_text = _broadcast_rank_zero_error(probe_error, device)
                if probe_error_text is not None:
                    # The probe is a diagnostic. Killing a multi-hour run
                    # because a diagnostic failed is never the right trade, so
                    # record it, disable the probe, and keep training.
                    _rank_zero_log(
                        logger,
                        {
                            "event": "online_probe_disabled",
                            "error": probe_error_text,
                        },
                        step=position.global_step,
                        device=device,
                    )
                    online_probe = None
                    probe_failed = True
                probe_metrics: dict[str, float] = {}
                if probe_values is not None:
                    _flatten_metrics("probe", probe_values, probe_metrics)
                _rank_zero_log(
                    logger,
                    probe_metrics,
                    step=position.global_step,
                    device=device,
                )
            log_due = (
                position.global_step % int(config["logging"]["log_every_steps"]) == 0
                or bool(collapse_fired)
                or profiling_enabled
            )
            if log_due:
                metrics: dict[str, Any] = {
                    "train/loss": last_training_loss,
                    "train/grad_norm": float(grad_norm.detach().cpu()),
                    "train/step_seconds": step_seconds,
                    "train/allreduce_seconds": allreduce_seconds,
                    "train/allreduce_fraction": (
                        allreduce_seconds / max(step_seconds, 1e-12)
                    ),
                    "train/local_volumes": float(local_volumes),
                    "train/global_volumes": float(global_volumes),
                    "train/local_encoder_tokens": float(local_encoder_tokens),
                    "train/global_encoder_tokens": float(global_encoder_tokens),
                    "train/local_target_tokens": float(local_target_tokens),
                    "train/global_target_tokens": float(global_target_tokens),
                    "train/local_estimated_tokens": float(plan.local_estimated_tokens),
                    "train/global_estimated_tokens": float(
                        plan.global_estimated_tokens
                    ),
                    "train/volumes_per_second_global": (
                        global_volumes / max(step_seconds, 1e-12)
                    ),
                    # Always-on utilisation view: what fraction of a step is the
                    # GPU actually computing, versus waiting on the loader or on
                    # gradient communication. A low compute fraction means the
                    # allocation is being wasted.
                    "train/loader_wait_seconds": loader_wait_seconds,
                    "train/loader_wait_fraction": (
                        loader_wait_seconds / max(step_seconds, 1e-12)
                    ),
                    "train/compute_fraction": (
                        compute_seconds / max(step_seconds, 1e-12)
                    ),
                    "train/encoder_tokens_per_second_global": (
                        global_encoder_tokens / max(step_seconds, 1e-12)
                    ),
                    "train/target_tokens_per_second_global": (
                        global_target_tokens / max(step_seconds, 1e-12)
                    ),
                    **{
                        f"schedule/{key}": value
                        for key, value in schedule_values.items()
                    },
                }
                if profiling_enabled:
                    rank_tokens = [row["estimated_tokens"] for row in rank_profile]
                    mean_rank_tokens = sum(rank_tokens) / len(rank_tokens)
                    metrics.update(
                        {
                            "profile/elapsed_seconds": max(
                                row["elapsed_seconds"] for row in rank_profile
                            ),
                            "profile/token_imbalance_ratio": (
                                max(rank_tokens) / mean_rank_tokens
                            ),
                            "profile/mean_volumes_per_rank": sum(
                                row["volumes"] for row in rank_profile
                            )
                            / len(rank_profile),
                            "profile/min_volumes_per_rank": min(
                                row["volumes"] for row in rank_profile
                            ),
                            "profile/max_volumes_per_rank": max(
                                row["volumes"] for row in rank_profile
                            ),
                            "profile/max_loader_wait_seconds": max(
                                row["loader_wait_seconds"] for row in rank_profile
                            ),
                            "profile/max_compute_seconds": max(
                                row["compute_seconds"] for row in rank_profile
                            ),
                            "profile/max_allreduce_seconds": max(
                                row["allreduce_seconds"] for row in rank_profile
                            ),
                            "profile/max_inter_step_overhead_seconds": max(
                                row["inter_step_overhead_seconds"]
                                for row in rank_profile
                            ),
                            "profile/max_step_seconds": max(
                                row["step_seconds"] for row in rank_profile
                            ),
                            "profile/ranks": rank_profile,
                        }
                    )
                _flatten_metrics("monitor", monitor_values, metrics)
                _rank_zero_log(
                    logger,
                    metrics,
                    step=position.global_step,
                    device=device,
                )
            if collapse_fired:
                _rank_zero_log(
                    logger,
                    {
                        "event": "collapse_alarm",
                        "action": alarm_action,
                        "reasons": collapse_fired,
                        "monitor": monitor_values,
                    },
                    step=position.global_step,
                    device=device,
                )
                if alarm_action == "terminate":
                    barrier()
                _apply_collapse_alarm_action(alarm_action, collapse_fired)
            position.global_step += 1

            max_steps = config["runtime"].get("max_steps")
            runtime_stop = max_steps is not None and position.global_step >= int(
                max_steps
            )
            early_checkpoint_steps = tuple(
                int(value) for value in config["checkpoint"].get("early_steps", [])
            )
            checkpoint_due = _checkpoint_due(
                position.global_step,
                int(config["checkpoint"]["steps"]),
                early_steps=early_checkpoint_steps,
            ) or bool(milestone_names)
            checkpoint_due, signal_requested, runtime_stop = (
                _synchronise_checkpoint_reasons(
                    checkpoint_due=checkpoint_due,
                    signal_requested=(
                        signal_state.requested
                        or _rank_zero_signal_file_requested(signal_file, rank)
                    ),
                    runtime_stop=runtime_stop,
                    device=device,
                )
            )
            if checkpoint_due or signal_requested or runtime_stop:
                checkpoint_started = time.perf_counter()
                runtime_states = _gather_runtime_states(
                    mask_sampler, monitor, worker_states, world_size
                )
                checkpoint_error: BaseException | None = None
                if rank == 0:
                    try:
                        checkpoint.save(
                            model=model,
                            optimizer=optimizer,
                            schedules=schedules,
                            mask_schedule=mask_schedule,
                            mask_sampler=mask_sampler,
                            monitor=monitor,
                            position=position,
                            worker_rng_states=worker_states,
                            rank_runtime_states=runtime_states,
                            training_loss=last_training_loss,
                            resolved_config=_checkpoint_config(config),
                            retain_as=milestone_names,
                        )
                    except BaseException as error:
                        checkpoint_error = error
                checkpoint_error_text = _broadcast_rank_zero_error(
                    checkpoint_error, device
                )
                if checkpoint_error_text is not None:
                    raise RuntimeError(
                        f"rank-0 checkpoint write failed: {checkpoint_error_text}"
                    )
                _rank_zero_log(
                    logger,
                    {
                        "event": "checkpoint_written",
                        "checkpoint_seconds": (
                            time.perf_counter() - checkpoint_started
                        ),
                        "checkpoint_interval_steps": int(config["checkpoint"]["steps"]),
                        "early_checkpoint": (
                            position.global_step in early_checkpoint_steps
                        ),
                        "retained_milestones": list(milestone_names),
                    },
                    step=position.global_step,
                    device=device,
                )
                if signal_requested:
                    _rank_zero_log(
                        logger,
                        {
                            "event": "preemption_checkpoint",
                            "signal": (
                                signal_state.signal_number
                                if signal_state.signal_number is not None
                                else int(signal.SIGUSR1)
                            ),
                            "signal_source": (
                                "os_signal"
                                if signal_state.requested
                                else "request_file"
                            ),
                        },
                        step=position.global_step,
                        device=device,
                        finish=True,
                    )
                    barrier()
                    if bool(config["checkpoint"]["requeue"]):
                        if rank == 0:
                            destroy_distributed()
                            raise SystemExit(75)
                        destroy_distributed()
                        return
                    destroy_distributed()
                    return
                if runtime_stop:
                    _rank_zero_log(
                        logger,
                        {"event": "configured_step_limit"},
                        step=position.global_step,
                        device=device,
                        finish=True,
                    )
                    destroy_distributed()
                    return
        position.epoch = epoch + 1
        position.schedule_offset = 0
        expected_presentations = position.epoch * epoch_presentations
        if schedules.presentations != expected_presentations:
            raise RuntimeError("epoch presentation accounting mismatch")
        if mask_schedule.presentations != expected_presentations:
            raise RuntimeError("mask presentation accounting mismatch")

    runtime_states = _gather_runtime_states(
        mask_sampler, monitor, worker_states, world_size
    )
    finalization_error: BaseException | None = None
    if rank == 0:
        try:
            checkpoint.save(
                model=model,
                optimizer=optimizer,
                schedules=schedules,
                mask_schedule=mask_schedule,
                mask_sampler=mask_sampler,
                monitor=monitor,
                position=position,
                worker_rng_states=worker_states,
                rank_runtime_states=runtime_states,
                training_loss=last_training_loss,
                resolved_config=_checkpoint_config(config),
            )
            expected_milestones = tuple(
                f"milestone-{round(100 * float(value)):03d}.pt"
                for value in config["checkpoint"].get("milestone_fractions", [])
            )
            missing_milestones = [
                name
                for name in expected_milestones
                if not (Path(paths["checkpoints"]) / name).is_file()
            ]
            if missing_milestones:
                raise RuntimeError(
                    f"missing retained checkpoint milestones: {missing_milestones}"
                )
            final_path = Path(paths["checkpoints"]) / "production-end-of-cooldown.pt"
            torch.save(
                torch.load(
                    checkpoint.resolve_latest(),
                    map_location="cpu",
                    weights_only=False,
                ),
                final_path,
            )
            if logger is not None:
                logger.log(
                    {
                        "event": "training_complete",
                        "production_checkpoint": str(final_path),
                    },
                    step=position.global_step,
                )
                logger.finish()
        except BaseException as error:
            finalization_error = error
    finalization_error_text = _broadcast_rank_zero_error(finalization_error, device)
    if finalization_error_text is not None:
        raise RuntimeError(f"rank-0 final checkpoint failed: {finalization_error_text}")
    destroy_distributed()
