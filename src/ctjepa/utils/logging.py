"""JSONL and failure-isolated W&B-offline logging."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def resolve_wandb_mode(wandb_module: Any, requested: str) -> str:
    if requested == "auto":
        return "online" if wandb_module.api.api_key else "offline"
    if requested not in {"offline", "online"}:
        raise ValueError("logging.wandb_mode must be one of auto, offline, or online")
    return requested


class RunLogger:
    def __init__(
        self,
        path: Path,
        *,
        wandb_enabled: bool,
        wandb_project: str,
        wandb_mode: str = "offline",
        resolved_config: dict[str, Any],
    ) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.wandb_run = None
        self.wandb_error: str | None = None
        if wandb_enabled:
            try:
                import wandb

                self.wandb_run = wandb.init(
                    project=wandb_project,
                    mode=resolve_wandb_mode(wandb, wandb_mode),
                    config=resolved_config,
                )
            except Exception as error:  # logging must never kill training
                self.wandb_error = repr(error)
                self.log(
                    {
                        "event": "wandb_initialization_failed",
                        "error": self.wandb_error,
                    }
                )

    def log(self, values: dict[str, Any], *, step: int | None = None) -> None:
        record = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            **values,
        }
        if step is not None:
            record["step"] = step
        with self.path.open("a") as handle:
            handle.write(json.dumps(record, sort_keys=True) + "\n")
        if self.wandb_run is not None:
            try:
                wandb_values = {
                    key: value
                    for key, value in values.items()
                    if isinstance(value, (bool, float, int, str))
                }
                self.wandb_run.log(wandb_values, step=step)
            except Exception as error:
                self.wandb_error = repr(error)
                self.wandb_run = None
                with self.path.open("a") as handle:
                    handle.write(
                        json.dumps(
                            {
                                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                                "event": "wandb_log_failed",
                                "error": self.wandb_error,
                            },
                            sort_keys=True,
                        )
                        + "\n"
                    )

    def finish(self) -> None:
        if self.wandb_run is not None:
            try:
                self.wandb_run.finish()
            except Exception:
                pass
