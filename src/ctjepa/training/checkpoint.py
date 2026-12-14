"""Atomic full-state checkpoints and signal-driven requeue support."""

from __future__ import annotations

import os
import random
import signal
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch


def capture_rng_state(per_worker: dict[int, torch.Tensor]) -> dict[str, Any]:
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
        "per_worker": per_worker,
    }


def restore_rng_state(state: dict[str, Any]) -> dict[int, torch.Tensor]:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])
    return {int(key): value for key, value in state["per_worker"].items()}


@dataclass
class TrainPosition:
    epoch: int = 0
    schedule_offset: int = 0
    global_step: int = 0
    best_training_loss: float = float("inf")


class CheckpointManager:
    def __init__(
        self, root: Path, *, keep_last: int = 3, keep_best: bool = False
    ) -> None:
        self.root = root
        self.keep_last = keep_last
        # A second full copy (model + optimizer + every rank's RNG) on every
        # instantaneous-loss improvement doubles checkpoint I/O, and "best
        # instantaneous training loss" is a weak selection criterion for SSL.
        self.keep_best = keep_best
        self.root.mkdir(parents=True, exist_ok=True)

    def save(
        self,
        *,
        model,
        optimizer,
        schedules,
        mask_schedule,
        mask_sampler,
        monitor,
        position: TrainPosition,
        worker_rng_states: dict[int, torch.Tensor],
        training_loss: float,
        resolved_config: dict[str, Any],
        rank_runtime_states: list[dict[str, Any]] | None = None,
        retain_as: tuple[str, ...] = (),
    ) -> Path:
        is_best = training_loss < position.best_training_loss
        if is_best:
            position.best_training_loss = training_loss
        state = {
            "student": model.student.state_dict(),
            "teacher": model.teacher.state_dict(),
            "teacher_output_norm": model.teacher_output_norm.state_dict(),
            "predictor": model.predictor.state_dict(),
            "optimizer": optimizer.state_dict(),
            "schedules": schedules.state_dict(),
            "mask_schedule": mask_schedule.state_dict(),
            "mask_sampler": mask_sampler.state_dict(),
            "monitor": monitor.state_dict(),
            "position": position.__dict__.copy(),
            "rng": capture_rng_state(worker_rng_states),
            "rank_runtime_states": rank_runtime_states,
            "training_loss": training_loss,
            "resolved_config": resolved_config,
        }
        final = self.root / f"step-{position.global_step:09d}.pt"
        partial = final.with_suffix(".pt.partial")
        torch.save(state, partial)
        with partial.open("rb+") as handle:
            os.fsync(handle.fileno())
        os.replace(partial, final)
        for label in retain_as:
            self._retain(final, label)
        latest = self.root / "latest.pt"
        latest_partial = latest.with_suffix(".pt.partial")
        latest_partial.write_text(final.name + "\n")
        os.replace(latest_partial, latest)
        checkpoints = sorted(self.root.glob("step-*.pt"))
        for obsolete in checkpoints[: -self.keep_last]:
            obsolete.unlink()
        if is_best and self.keep_best:
            best = self.root / "best-training-loss.pt"
            best_partial = best.with_suffix(".pt.partial")
            torch.save(state, best_partial)
            os.replace(best_partial, best)
        return final

    def _retain(self, checkpoint: Path, label: str) -> Path:
        allowed = "abcdefghijklmnopqrstuvwxyz0123456789-"
        if not label or any(character not in allowed for character in label):
            raise ValueError(f"invalid retained checkpoint label: {label!r}")
        retained = self.root / f"{label}.pt"
        partial = self.root / f".{label}.pt.partial"
        partial.unlink(missing_ok=True)
        os.link(checkpoint, partial)
        os.replace(partial, retained)
        return retained

    def resolve_latest(self) -> Path | None:
        pointer = self.root / "latest.pt"
        if not pointer.is_file():
            return None
        path = self.root / pointer.read_text().strip()
        if not path.is_file():
            raise FileNotFoundError(f"checkpoint pointer target missing: {path}")
        return path

    def load(
        self,
        path: Path,
        *,
        model,
        optimizer,
        schedules,
        mask_schedule,
        mask_sampler,
        monitor,
        rank: int = 0,
        allow_world_size_change: bool = False,
    ) -> tuple[TrainPosition, dict[int, torch.Tensor] | None, dict[str, Any]]:
        """Restore a run. Returns ``None`` worker states when RNG is re-derived.

        Per-rank RNG streams are stored by rank index, so they cannot be
        restored when the world size changes. The presentation-based schedules
        are world-size invariant, so the trajectory stays well defined; only the
        random streams restart from their seeded state.
        """
        state = torch.load(path, map_location="cpu", weights_only=False)
        model.student.load_state_dict(state["student"])
        model.teacher.load_state_dict(state["teacher"])
        model.teacher_output_norm.load_state_dict(state["teacher_output_norm"])
        model.predictor.load_state_dict(state["predictor"])
        optimizer.load_state_dict(state["optimizer"])
        schedules.load_state_dict(state["schedules"])
        mask_schedule.load_state_dict(state["mask_schedule"])
        monitor.load_state_dict(state["monitor"])
        position = TrainPosition(**state["position"])
        rank_states = state.get("rank_runtime_states")
        saved_world_size = int(
            state["resolved_config"]
            .get("distributed", {})
            .get("world_size", len(rank_states) if rank_states else 1)
        )
        if rank_states is None:
            # Pre-per-rank checkpoints stored a single shared runtime state.
            mask_sampler.load_state_dict(state["mask_sampler"])
            return position, restore_rng_state(state["rng"]), state["resolved_config"]
        if 0 <= rank < len(rank_states) and saved_world_size == len(rank_states):
            runtime = rank_states[rank]
            if "monitor" in runtime:
                monitor.load_state_dict(runtime["monitor"])
            mask_sampler.load_state_dict(runtime["mask_sampler"])
            return position, restore_rng_state(runtime["rng"]), state["resolved_config"]
        if not allow_world_size_change:
            raise ValueError(
                f"checkpoint holds runtime state for {len(rank_states)} ranks; "
                f"rank {rank} cannot be restored"
            )
        # Re-derive rather than restore. Every rank keeps the mask sampler and
        # RNG streams it was constructed with, which are already seeded per rank,
        # so the streams stay distinct instead of collapsing onto rank 0's.
        return position, None, state["resolved_config"]


class RequeueSignal:
    def __init__(self) -> None:
        self.requested = False
        self.signal_number: int | None = None

    def _handler(self, number: int, _frame) -> None:
        self.requested = True
        self.signal_number = number

    def install(self) -> None:
        signal.signal(signal.SIGUSR1, self._handler)
        signal.signal(signal.SIGTERM, self._handler)

    @staticmethod
    def requeue_current_job() -> None:
        job_id = os.environ.get("SLURM_JOB_ID")
        if not job_id:
            raise RuntimeError("cannot requeue outside a Slurm job")
        subprocess.run(["scontrol", "requeue", job_id], check=True)
