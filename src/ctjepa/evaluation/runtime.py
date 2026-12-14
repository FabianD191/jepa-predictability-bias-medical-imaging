"""Runtime path configuration for rerunning the evaluation harness on another model."""

from __future__ import annotations

import os
from pathlib import Path


def configured_path(variable: str, default: str | Path | None = None) -> Path:
    value = os.environ.get(variable)
    if value:
        return Path(value)
    if default is not None:
        return Path(default)
    raise RuntimeError(f"required path environment variable is not set: {variable}")
