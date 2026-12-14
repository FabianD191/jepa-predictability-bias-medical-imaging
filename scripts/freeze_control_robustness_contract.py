#!/usr/bin/env python3
"""Freeze the control-choice robustness analysis before opening model features."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ctjepa.evaluation.spatial_foundation import sha256_file

OUTPUT = Path("results/evaluation/control_robustness/analysis_contract.json")
REGION_REPORT = Path("results/evaluation/control_robustness/region_report.json")
CONTROLS = Path("results/evaluation/control_robustness/controls.parquet")
PHASE4_CONTRACT = Path("results/evaluation/phase4/analysis_contract.json")
BINDINGS = {
    "phase2_contract": Path("results/evaluation/phase2/analysis_contract.json"),
    "phase3_teacher_gate": Path(
        "results/evaluation/phase3_manuscript/e3b_pu/teacher_gate.json"
    ),
    "phase3_teacher_report": Path(
        "results/evaluation/phase3_manuscript/e3b_pu/report.json"
    ),
    "phase3_teacher_directions": Path(
        "results/evaluation/phase3_manuscript/e3b_pu/directions.npz"
    ),
    "phase4_student_gate": Path(
        "results/evaluation/phase4_manuscript/student_gate.json"
    ),
    "phase4_student_report": Path(
        "results/evaluation/phase4_manuscript/student_gate/report.json"
    ),
    "phase4_student_directions": Path(
        "results/evaluation/phase4_manuscript/student_gate/directions.npz"
    ),
}


def freeze(args: argparse.Namespace) -> None:
    if args.output.exists():
        raise RuntimeError(f"refusing to overwrite frozen contract {args.output}")
    region_report = json.loads(args.region_report.read_text())
    if region_report.get("status") != "passed":
        raise RuntimeError("geometry-only region report has not passed")
    phase4 = json.loads(args.phase4_contract.read_text())
    if phase4.get("status") != "frozen_before_e4_model_outputs":
        raise RuntimeError("original Phase-4 contract is not frozen")
    support = {
        dataset: {
            category: {
                "legacy_pairs": value["legacy_pairs"],
                "any_alternative_pairs": value["with_at_least_one_alternative"],
                "complete_four_control_pairs": value["with_three_alternatives"],
                "outer_fold_counts": value["any_alternative_outer_fold_counts"],
                "direction_support_gate": value["direction_support_gate"],
            }
            for category, value in local["categories"].items()
        }
        for dataset, local in region_report["datasets"].items()
    }
    contract = {
        "format": "ctjepa-control-robustness-contract-v1",
        "status": "frozen_before_control_features_and_downstream_results",
        "scope": {
            "atlas": ["kidney_lesion", "liver_lesion"],
            "rex": ["2a", "2b", "2c", "2d"],
        },
        "checkpoint": phase4["checkpoint"],
        "control_construction": {
            "legacy": "unchanged nearest exact-shape Phase-2 translation",
            "alternatives": (
                "up to three distinct, pairwise non-overlapping exact-shape translations "
                "inside the same parent organ/lobe, avoiding every released pathology mask"
            ),
            "geometry_caliper": (
                "matching score no more than 2.0 above the legacy score; the score is "
                "position distance plus anatomy-boundary mismatch in 24-mm-token units"
            ),
            "alternative_labels": (
                "stable-hash order within the caliper, independent of images and encoder outcomes"
            ),
            "rex_semantics": (
                "positive-unlabelled controls: released-mask negative is not proof of health"
            ),
        },
        "cohorts": {
            "primary_direction_robustness": (
                "same entities having pathology, legacy control, and alternative_1 after the "
                "fixed production crop; legacy and alternative fits use this identical cohort"
            ),
            "multicontrol_consensus": (
                "all primary-cohort controls that remain represented after the fixed crop"
            ),
            "complete_four_control_sensitivity": (
                "secondary subset with pathology and all four controls represented"
            ),
        },
        "direction_analysis": {
            "spaces": ["normalized_EMA_teacher"],
            "variants": [
                "pathology_vs_legacy",
                "pathology_vs_alternative_1",
                "pathology_vs_mean_available_controls",
            ],
            "probe": "binary L2 logistic regression",
            "outer_split": "same five fixed case/patient-group folds",
            "inner_selection": "training-fold-only C in {0.01,0.1,1,10}",
            "primary_diagnostics": [
                "within-control held-out AUROC",
                "cross-control held-out AUROC",
                "foldwise direction cosine",
                "legacy-vs-alternative control AUROC",
                "pathology excess margin relative to within-control score spread",
            ],
            "support_gate": (
                ">=100 primary pairs, all five folds, and >=10 pairs per fold; otherwise descriptive"
            ),
            "bootstrap": "2000 case/patient-group replicates",
        },
        "downstream_analysis": {
            "axis_only": (
                "reproject immutable E3/E4 cached vectors on legacy-subset, alternative, "
                "and consensus axes to isolate sensitivity-direction choice"
            ),
            "full_region_rerun": (
                "replay the same production crop, 64 production masks, checkpoint, target "
                "selection, and loss; compare pathology with each represented control"
            ),
            "normalization": (
                "report pathology-minus-mean-control effects and scale them by empirical "
                "within-pair control-control variation; never subtract a fitted control axis"
            ),
            "decision_rule": (
                "state whether each original E3/E4 sign/support conclusion is invariant across "
                "legacy, alternative_1, and consensus analyses; no claim is rewritten here"
            ),
        },
        "multiplicity": {
            "atlas": "Holm within each estimand family",
            "rex": "Benjamini-Hochberg within each estimand family",
            "alpha": 0.05,
        },
        "support_observed_before_features": support,
        "bindings": {
            "region_report_sha256": sha256_file(args.region_report),
            "controls_sha256": sha256_file(args.controls),
            "original_phase4_contract_sha256": sha256_file(args.phase4_contract),
            **{f"{name}_sha256": sha256_file(path) for name, path in BINDINGS.items()},
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(contract, indent=2, sort_keys=True) + "\n")
    print(
        json.dumps(
            {
                "status": "frozen",
                "path": str(args.output),
                "sha256": sha256_file(args.output),
            },
            indent=2,
            sort_keys=True,
        )
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--region-report", type=Path, default=REGION_REPORT)
    parser.add_argument("--controls", type=Path, default=CONTROLS)
    parser.add_argument("--phase4-contract", type=Path, default=PHASE4_CONTRACT)
    freeze(parser.parse_args())


if __name__ == "__main__":
    main()
