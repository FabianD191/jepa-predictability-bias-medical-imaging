"""List, inspect or execute the ordered manuscript evaluation recipes.

Run from the repository root. `show` prints commands without running them.
Each command can also be run independently or submitted as a scheduler task.
Shard counts are fixed because spatial partitioning is part of the protocol.
"""

from __future__ import annotations

import argparse
import json
import shlex
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUN = "results/evaluation/descriptors/manuscript.run.json"
PACK = "data/evaluation/manuscript/packs/"
PARTS = {"atlas": 128, "rex": 64}
STAGES = {
    "configure": "Create the evaluation descriptor after preprocessing and training/export.",
    "analysis-checks-configure": "Record paths, code and checkpoint for deletion, ViT-S recovery and the distance caliper.",
    "embeddings": "Extract and pack complete-view student tokens for CT-RATE, Atlas and Merlin.",
    "rad-cache": "Prepare the external RAD-ChestCT cohort from publisher NPZ and labels.",
    "scan-probes": "Fit CT-RATE readouts, transfer to RAD-ChestCT, and fit Merlin findings.",
    "spatial": "Build annotated Atlas/ReX cohorts, grouped folds, regions and ReX embeddings.",
    "localization": "Fit and score own-model MIL heads, localization and deletion.",
    "input-deletion": "Compare input and final-layer deletion with a fixed MIL head.",
    "organ-state": "Anatomy/Atlas organ-state probes, ReX UMAP inputs, and positive-token fill census.",
    "acquisition": "Acquisition and co-occurrence controls on the saved MIL predictions.",
    "recurrence": "Organ-frame recurrence, partial-rank associations and cluster inference.",
    "exposure": "Freeze and replay production-mask exposure across seven families.",
    "directions": "Extract full-view teacher/student regions and fit held-out directions.",
    "controls": "Construct four translated controls and fit control-specific teacher directions.",
    "recovery-extract": "Extract hidden-token predictions and freeze recovery probe populations.",
    "recovery-fit": "Fit recovery probes, bootstrap and export manuscript tables/figure.",
    "configuration-recovery": "Compare hidden-target recovery across three ViT-S training configurations.",
    "displacement": "Replay primary/control targets and evaluate teacher-axis displacement.",
    "intervention-extract": "Freeze the intervention cohort and run final FP32 predictor interventions.",
    "intervention-report": "Bootstrap, adjust multiplicity and export intervention sensitivities/tables.",
    "distance-caliper": "Score shared targets for token-disjoint regions with a 24 mm distance caliper.",
    "figures": "Render exposure and organ-state UMAP panels from generated numerical inputs.",
}


def command(module, *args):
    return [sys.executable, "-m", "scripts." + module, *map(str, args)]


def shards(module, flag="--shard-id", **extra):
    for dataset, count in PARTS.items():
        for i in range(count):
            yield command(
                module, "--dataset", dataset, flag, i, *extra.get(dataset, ())
            )


def recipe(stage):
    c = command
    if stage == "analysis-checks-configure":
        yield c("evaluation_checks", "init")
    elif stage == "configuration-recovery":
        yield c("configuration_evaluate", "prepare")
        for arm in ("A0", "A1", "A2"):
            for worker in range(4):
                yield c(
                    "configuration_evaluate",
                    "extract",
                    "--arm",
                    arm,
                    "--worker",
                    worker,
                )
            for worker in range(4):
                yield c(
                    "configuration_evaluate", "fit", "--arm", arm, "--worker", worker
                )
        yield c("configuration_summary", "summarize")
    elif stage == "input-deletion":
        yield c("deletion_prepare")
        yield c("input_deletion", "pilot")
        for worker in range(32):
            yield c("input_deletion", "run", "--worker", worker)
        yield c("input_deletion", "analyze")
    elif stage == "distance-caliper":
        yield c("distance_caliper", "prepare")
        for worker in range(32):
            yield c("distance_caliper", "run", "--worker", worker)
        yield c("distance_caliper", "analyze")
    elif stage == "configure":
        yield c("configure_evaluation")
    elif stage == "embeddings":
        for dataset in ("ct_rate", "abdomen_atlas_mini", "merlin"):
            yield c(
                "extract_embeddings",
                "--run",
                RUN,
                "--scope",
                "dataset",
                "--dataset",
                dataset,
            )
        yield c(
            "pack_embeddings",
            "--run",
            RUN,
            "--datasets",
            "ct_rate",
            "abdomen_atlas_mini",
            "merlin",
        )
        for dataset in ("ct_rate", "abdomen_atlas_mini"):
            yield c("build_token_labels", "--run", RUN, "--dataset", dataset)
    elif stage == "rad-cache":
        yield c(
            "build_radchestct_labels",
            "--source-root",
            "data/sources/RAD-ChestCT/labels",
            "--output",
            "data/labels/rad-chestct.parquet",
        )
        args = (
            "--images",
            "data/sources/RAD-ChestCT/images",
            "--labels",
            "data/labels/rad-chestct.parquet",
        )
        for i in range(32):
            yield c("build_radchestct_stage4", *args, "--part", i)
        yield c("build_radchestct_stage4", *args, "--finalize")
        yield c(
            "extract_radchestct_embeddings",
            "--run",
            RUN,
            "--labels",
            "data/labels/rad-chestct.parquet",
            "--build-pack",
        )
    elif stage == "scan-probes":
        yield c(
            "scan_probe",
            "--run",
            RUN,
            "--ct-pack",
            PACK + "ct_rate",
            "--rad-pack",
            PACK + "rad_chest_ct",
            "--rad-labels",
            "data/labels/rad-chestct.parquet",
            "--output-root",
            "results/evaluation/scan-probe",
        )
        yield c(
            "merlin_findings",
            "--run",
            RUN,
            "--tap-pack",
            PACK + "merlin",
            "--labels",
            "data/labels/merlin-findings.csv",
            "--output-root",
            "results/evaluation/merlin-findings",
        )
    elif stage == "spatial":
        yield c("build_spatial_manifests")
        for dataset, count in PARTS.items():
            for i in range(count):
                yield c(f"build_{dataset}_spatial_cache", "--shard-id", i)
            yield c(f"build_{dataset}_spatial_cache", "--finalize")
            for i in range(count):
                yield c(dataset + "_regions", "--shard-id", i)
            yield c(dataset + "_regions", "--finalize")
        yield c("spatial_contract")
        yield c("extract_rex_embeddings", "all")
    elif stage == "localization":
        for dataset in PARTS:
            yield c("run_mil_localization", "--dataset", dataset)
            yield c("refine_mil_localization", "--dataset", dataset)
            yield c("token_deletion", "--dataset", dataset)
        yield c("report_mil_localization_refinement")
        yield c("deletion_intervals")
    elif stage == "organ-state":
        yield from shards("token_hu", "--shard")
        for dataset in ("abdomen_atlas_mini", "ct_rate"):
            yield c("anatomy_probe", "--run", RUN, "--dataset", dataset)
        yield c("atlas_organ_state")
        for i in range(48):
            yield c("lung_tokens", "--shard", i)
        yield c("prepare_rex_umap")
        yield c("token_state")
    elif stage == "acquisition":
        yield c("acquisition_controls")
        yield c("cooccurrence_controls")
    elif stage == "recurrence":
        yield from shards("organ_recurrence", "--shard")
        yield c("reduce_recurrence")
        yield c("recurrence_associations")
        yield c(
            "recurrence_inference",
            "--repo-root",
            ".",
            "--output",
            "results/evaluation/recurrence/inference",
        )
    elif stage == "exposure":
        yield c("replay_contract")
        yield from shards("exposure_replay")
        yield c("exposure_analysis")
        yield from shards("target_exposure")
        yield c("exposure_summary")
    elif stage == "directions":
        yield from shards(
            "teacher_features",
            rex=("--rex-include-controls", "--output-root", "data/replay/teacher_pu"),
        )
        yield c("direction_probes", "--space", "teacher")
        yield c("target_contract")
        yield from shards("student_features", rex=("--rex-include-controls",))
        yield c("direction_probes", "--space", "student")
    elif stage == "controls":
        yield from shards("build_control_robustness_regions")
        yield c("control_regions_summary")
        yield c("freeze_control_robustness_contract")
        yield from shards("extract_control_robustness_features")
        yield c("control_directions")
    elif stage == "recovery-extract":
        yield c("rex_anatomy", "--shards", "0:64")
        yield from shards("token_support")
        yield c("recovery_source_contract")
        yield from shards("recovery_features")
        yield c("recovery_contract")
    elif stage == "recovery-fit":
        path = ROOT / "results/evaluation/recovery/analysis_contract.json"
        jobs = json.loads(path.read_text())["analysis_jobs"]
        for job in jobs:
            yield c("recovery_analysis", "--job-id", job["id"])
        yield c("recovery_analysis", "--reduce")
        yield c("recovery_summary")
        yield c("recovery_tables")
    elif stage == "displacement":
        yield from shards("target_features")
        yield from shards("run_control_robustness_audit")
        yield c("displacement_analysis", "--freeze")
        for dataset in PARTS:
            yield c("displacement_analysis", "--dataset", dataset)
        yield c("displacement_analysis", "--reduce")
        yield c("validate_displacement")
    elif stage == "intervention-extract":
        yield c("intervention_contract")
        # All 181 occupied source shards are validated when the cohort is frozen.
        for i in range(181):
            yield c("intervention_replay", "--task-index", i)
    elif stage == "intervention-report":
        for module in (
            "intervention_analysis",
            "intervention_reporting",
            "intervention_shared_context",
            "intervention_magnitudes",
            "intervention_tables",
        ):
            yield c(module)
    elif stage == "figures":
        yield c("plot_exposure")
        yield c("plot_atlas_state")
        yield c("plot_rex_state")
    else:
        raise ValueError(stage)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("list", "show", "run"))
    p.add_argument("stage", choices=tuple(STAGES), nargs="?")
    p.add_argument(
        "--start-index",
        type=int,
        default=0,
        help="resume at this displayed command index",
    )
    p.add_argument(
        "--stop-index", type=int, help="exclusive command index; useful for job arrays"
    )
    a = p.parse_args()
    if a.action == "list":
        for name, description in STAGES.items():
            print(f"{name:24} {description}")
        return
    if a.stage is None:
        p.error("show/run requires a stage")
    if Path.cwd().resolve() != ROOT:
        p.error("run from the repository root so all relative paths agree")
    for i, cmd in enumerate(recipe(a.stage)):
        if i < a.start_index or (a.stop_index is not None and i >= a.stop_index):
            continue
        print(f"# {i}\n{shlex.join(cmd)}", flush=True)
        if a.action == "run":
            subprocess.run(cmd, check=True, cwd=ROOT)


if __name__ == "__main__":
    main()
