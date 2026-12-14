"""Compose the checked-in Hydra configuration and start pretraining."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from ctjepa.training.pretrain import train
from ctjepa.utils.distributed import destroy_distributed


def _arguments() -> tuple[Path, list[str]]:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--config-dir", type=Path)
    known, overrides = parser.parse_known_args()
    if known.config_dir is not None:
        config_dir = known.config_dir
    elif os.environ.get("CTJEPA_CONFIG_DIR"):
        config_dir = Path(os.environ["CTJEPA_CONFIG_DIR"])
    else:
        config_dir = Path.cwd() / "configs"
    if "--help" in overrides or "-h" in overrides:
        print(
            "usage: ctjepa-train [--config-dir PATH] [HYDRA_OVERRIDE ...]\n"
            "Example: ctjepa-train model=vit_b data=native_ct run.name=vitb-prod"
        )
        raise SystemExit(0)
    return config_dir.resolve(), overrides


def main() -> None:
    config_dir, overrides = _arguments()
    if not (config_dir / "pretrain.yaml").is_file():
        raise FileNotFoundError(
            f"configuration directory has no pretrain.yaml: {config_dir}"
        )
    with initialize_config_dir(version_base="1.3", config_dir=str(config_dir)):
        config = compose(config_name="pretrain", overrides=overrides)
    resolved = OmegaConf.to_container(config, resolve=True)
    if not isinstance(resolved, dict):
        raise TypeError("resolved Hydra configuration must be a mapping")
    try:
        train(resolved)
    finally:
        destroy_distributed()


if __name__ == "__main__":
    main()
