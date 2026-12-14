"""Bind the full checkpoint used for student directions and target replay."""

import argparse
import json
from pathlib import Path

from ctjepa.evaluation.spatial_foundation import sha256_file


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--checkpoint", type=Path, default=Path("checkpoints/tap-jepa-full.pt")
    )
    p.add_argument(
        "--output",
        type=Path,
        default=Path("results/evaluation/phase4/analysis_contract.json"),
    )
    a = p.parse_args()
    if a.output.exists():
        raise FileExistsError(a.output)
    value = {
        "status": "frozen_before_e4_model_outputs",
        "checkpoint": {
            "path": str(a.checkpoint.resolve()),
            "sha256": sha256_file(a.checkpoint),
        },
        "scope": {
            "atlas": ["kidney_lesion", "liver_lesion"],
            "rex": ["2a", "2b", "2c", "2d"],
        },
        "crop_seed_namespace": "ctjepa-e3c-crop-v1",
        "mask_seed_namespace": "ctjepa-e3c-mask-v1",
        "replays": 64,
        "foreground_beta": 0.1,
        "direction": "Training-fold-only binary L2 logistic probe on full-context features",
    }
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(value, indent=2) + "\n")
    print(a.output)


if __name__ == "__main__":
    main()
