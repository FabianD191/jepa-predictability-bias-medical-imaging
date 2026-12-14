#!/usr/bin/env python3
"""Freeze the E3 analysis/provenance contract before model-dependent runs."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

import torch
from ctjepa.evaluation.spatial_foundation import sha256_file

CHECKPOINT = Path("checkpoints/tap-jepa-full.pt")
OUTPUT = Path("results/evaluation/phase3/analysis_contract.json")
BASE_FILES = (
    "src/ctjepa/data/affine.py",
    "src/ctjepa/data/gpu_transforms.py",
    "src/ctjepa/masks/sampler.py",
    "src/ctjepa/models/jepa.py",
    "src/ctjepa/models/patch_embed.py",
    "src/ctjepa/models/predictor.py",
    "src/ctjepa/models/vit3d.py",
    "src/ctjepa/training/loss.py",
    "src/ctjepa/training/pretrain.py",
)


def _atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.partial")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def freeze(args: argparse.Namespace) -> None:
    if args.output.exists() and not args.force:
        raise FileExistsError(f"contract already exists: {args.output}")
    checkpoint_sha = sha256_file(args.checkpoint)
    state = torch.load(
        args.checkpoint, map_location="cpu", weights_only=True, mmap=True
    )
    resolved = state["resolved_config"]
    data = resolved["data"]
    model = resolved["model"]
    mask = resolved["mask"]
    if model["gathered_patch_embed"] is not False:
        raise RuntimeError("production checkpoint no longer declares the padded path")
    if data["patch_size_zyx"] != [16, 24, 24] or data["maximum_extent_mm"] != 480.0:
        raise RuntimeError("production geometry changed")
    result = {
        "format": "ctjepa-phase3-analysis-contract-v1",
        "status": "frozen_before_model_free_e3a",
        "checkpoint": {
            "path": str(args.checkpoint.resolve()),
            "sha256": checkpoint_sha,
            "bytes": args.checkpoint.stat().st_size,
            "production_forward_branch": "padded_convolution",
        },
        "immutable_base_code": {
            path: sha256_file(args.repo / path) for path in BASE_FILES
        },
        "resolved_training_configuration": {
            "model": model,
            "data": data,
            "mask": mask,
            "foreground_beta": resolved["optim"]["foreground_beta"],
            "historical_sampler_state_used_for_draws": False,
        },
        "e3a": {
            "cohorts": {
                "atlas": "all SSL-unseen annotated scans; exhaustive lesion segmentations",
                "rex": "all 950 SSL-unseen scans; partial and exhaustive protocols reported separately; conditional on annotated findings",
            },
            "spatial_draws_per_scan": 1,
            "spatial_draw_rationale": "independent frozen training-distribution draw per scan; mask probabilities are conditional on that draw, while crop attrition is estimated across the cohort",
            "mask_replays_per_scan": 1600,
            "precision_target": "worst-case Wilson 95% half-width <=0.025 for conditional mask probabilities",
            "voxel_states": [
                "crop_excluded",
                "fully_visible",
                "partially_visible",
                "fully_hidden_targeted",
                "fully_hidden_untargeted",
            ],
            "distance": "minimum physical distance from transformed lesion boundary to visible 24-mm token box; 64 nearest boundary candidates evaluated per token and overlapping tokens forced to zero",
            "same_organ_radii_mm": [24, 48, 96],
            "normal_controls": {
                "atlas": "Phase-2 exact-shape translated verified lesion-free same-organ regions",
                "rex": "Phase-2 exact-shape translated unannotated same-lobe PU regions; never called healthy",
            },
        },
        "e3b_teacher_gate": {
            "features": "EMA teacher after affine-free teacher_output_norm, aggregated over transformed region token fill",
            "splitting": "five frozen patient/case-group outer folds; every direction fitted without its held-out fold",
            "models": "L2 logistic lesion-vs-matched-normal for Atlas; L2 binary finding-versus-translated-unannotated-control for ReX",
            "inner_selection": "grouped inner folds over C in [0.01,0.1,1,10] using macro AUROC",
            "minimum_support": "at least 100 matched pairs/groups overall and at least 10 positive and 10 comparison regions in every evaluated outer fold",
            "pass_rule": "held-out AUROC point estimate >0.60 and group-bootstrap 95% lower bound >0.55",
            "atlas_confirmatory_candidates": ["kidney_lesion", "liver_lesion"],
            "atlas_descriptive": ["pancreatic_lesion", "colon_lesion"],
            "rex_confirmatory_candidates": [
                "1a",
                "1b",
                "1c",
                "1d",
                "1e",
                "1f",
                "2a",
                "2b",
                "2c",
                "2d",
                "2e",
            ],
            "rex_generic_pathology_normal": "PU sensitivity only; cannot pass a clean pathology-vs-normal gate in partial scans",
        },
    }
    _atomic_json(args.output, result)
    print(
        json.dumps(
            {
                "status": result["status"],
                "output": str(args.output),
                "checkpoint_sha256": checkpoint_sha,
            },
            indent=2,
        )
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--repo", type=Path, default=Path(__file__).resolve().parents[1]
    )
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    freeze(args)


if __name__ == "__main__":
    main()
