from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import yaml


class ConfigError(ValueError):
    pass


def load_config(path: Path) -> dict[str, Any]:
    with path.open("rb") as handle:
        raw = yaml.safe_load(handle)
    if not isinstance(raw, dict):
        raise ConfigError("configuration root must be a mapping")
    if raw.get("schema_version") != 1:
        raise ConfigError("unsupported configuration schema_version")
    spacing = raw.get("geometry", {}).get("canonical_spacing_mm")
    if (
        not isinstance(spacing, list)
        or len(spacing) != 3
        or any(float(x) <= 0 for x in spacing)
    ):
        raise ConfigError("canonical_spacing_mm must contain three positive values")
    ratios = raw.get("splits", {}).get("ssl_ratios")
    if (
        not isinstance(ratios, list)
        or len(ratios) != 3
        or abs(sum(map(float, ratios)) - 1.0) > 1e-9
    ):
        raise ConfigError("ssl_ratios must contain three values summing to one")
    return raw


def config_digest(config: dict[str, Any]) -> str:
    canonical = json.dumps(
        config, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()
