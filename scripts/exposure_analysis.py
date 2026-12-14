#!/usr/bin/env python3
"""Validate, pool, and freeze the model-free E3a results."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
from ctjepa.evaluation.spatial_foundation import sha256_file
from scipy.stats import spearmanr

INPUT = Path("data/replay/e3a")
OUTPUT = Path("results/evaluation/phase3/e3a")
CONTRACT = Path("results/evaluation/phase3/analysis_contract.json")
EXPECTED = {
    "atlas": {"parts": 128, "scans": 1863, "pathology": 2639, "normal": 1548},
    "rex": {"parts": 64, "scans": 950, "pathology": 4771, "normal": 3176},
}


def _atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.partial")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def _atomic_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.partial")
    with temporary.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]) if rows else ["empty"])
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def _read_parts(
    root: Path, dataset: str, kind: str, count: int, mask_config: dict[str, Any]
):
    paths = [
        root / dataset / kind / f"part-{index:04d}.parquet" for index in range(count)
    ]
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise RuntimeError(
            f"{dataset}/{kind} has {len(missing)} missing parts, first={missing[:3]}"
        )
    rows = []
    files = []
    for path in paths:
        parquet = pq.ParquetFile(path)
        metadata = json.loads(parquet.schema_arrow.metadata[b"ctjepa_phase3_e3a"])
        if metadata["dataset"] != dataset or metadata["replays_per_scan"] != 1600:
            raise RuntimeError(f"unexpected metadata in {path}")
        if metadata["mask_config"] != mask_config:
            raise RuntimeError(
                f"sampler configuration is not checkpoint-bound in {path}"
            )
        rows.extend(pq.read_table(path).to_pylist())
        files.append(
            {
                "path": str(path),
                "bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            }
        )
    return rows, files


def _quantiles(values: list[np.ndarray], prefix: str) -> dict[str, Any]:
    arrays = [value for value in values if len(value)]
    if not arrays:
        return {
            f"{prefix}_n": 0,
            f"{prefix}_median": None,
            f"{prefix}_q25": None,
            f"{prefix}_q75": None,
            f"{prefix}_q90": None,
        }
    pooled = np.concatenate(arrays).astype(float)
    pooled = pooled[np.isfinite(pooled)]
    q25, median, q75, q90 = np.percentile(pooled, (25, 50, 75, 90))
    return {
        f"{prefix}_n": int(len(pooled)),
        f"{prefix}_median": float(median),
        f"{prefix}_q25": float(q25),
        f"{prefix}_q75": float(q75),
        f"{prefix}_q90": float(q90),
    }


def _group_summary(rows: list[dict[str, Any]], dataset: str) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[(row["region_kind"], row["category"], row["annotation_scope"])].append(
            row
        )
    output = []
    for (kind, category, protocol), local in sorted(grouped.items()):
        states = Counter()
        mode_states: dict[str, Counter] = defaultdict(Counter)
        for row in local:
            states.update(json.loads(row["state_counts_json"]))
            for mode, counts in json.loads(row["mode_state_counts_json"]).items():
                mode_states[mode].update(counts)
        total = sum(states.values())
        retained_events = total - states["crop_excluded"]
        hidden = states["fully_hidden_targeted"] + states["fully_hidden_untargeted"]
        distances = [
            np.frombuffer(row["nearest_visible_mm_f32"], dtype="<f4") for row in local
        ]
        same_distances = [
            np.frombuffer(row["nearest_visible_same_organ_mm_f32"], dtype="<f4")
            for row in local
        ]
        result = {
            "dataset": dataset,
            "region_kind": kind,
            "category": category,
            "annotation_scope": protocol,
            "regions": len(local),
            "groups": len({row["group_id"] for row in local}),
            "crop_retained_regions": sum(
                int(row["voxels_after_crop"]) > 0 for row in local
            ),
            "replay_events": total,
            "fully_hidden_targeted_events": states["fully_hidden_targeted"],
            "p_fully_visible": states["fully_visible"] / total,
            "p_partially_visible": states["partially_visible"] / total,
            "p_fully_hidden": hidden / total,
            "p_hidden_targeted_given_hidden": states["fully_hidden_targeted"] / hidden
            if hidden
            else None,
            "p_crop_excluded": states["crop_excluded"] / total,
            "p_fully_visible_given_crop_retained": states["fully_visible"]
            / retained_events
            if retained_events
            else None,
            "p_partially_visible_given_crop_retained": states["partially_visible"]
            / retained_events
            if retained_events
            else None,
            "p_fully_hidden_given_crop_retained": hidden / retained_events
            if retained_events
            else None,
            "mean_context_voxel_fraction": float(
                np.nanmean(
                    [
                        row["mean_context_voxel_fraction"]
                        for row in local
                        if row["mean_context_voxel_fraction"] is not None
                    ]
                )
            ),
            "mask_family_state_rates": {
                mode: {
                    "events": sum(counts.values()),
                    "p_fully_visible": counts["fully_visible"] / sum(counts.values()),
                    "p_partially_visible": counts["partially_visible"]
                    / sum(counts.values()),
                    "p_fully_hidden": (
                        counts["fully_hidden_targeted"]
                        + counts["fully_hidden_untargeted"]
                    )
                    / sum(counts.values()),
                    "p_hidden_targeted_given_hidden": (
                        counts["fully_hidden_targeted"]
                        / (
                            counts["fully_hidden_targeted"]
                            + counts["fully_hidden_untargeted"]
                        )
                        if counts["fully_hidden_targeted"]
                        + counts["fully_hidden_untargeted"]
                        else None
                    ),
                }
                for mode, counts in sorted(mode_states.items())
            },
            **_quantiles(distances, "nearest_visible_mm"),
            **_quantiles(same_distances, "nearest_visible_same_organ_mm"),
        }
        for radius in (24, 48, 96):
            values = [
                np.frombuffer(
                    row[f"same_organ_support_within_{radius}mm_mm3_f32"], dtype="<f4"
                )
                for row in local
            ]
            result.update(
                _quantiles(values, f"same_organ_support_within_{radius}mm_mm3")
            )
        output.append(result)
    return output


def _association(
    rows: list[dict[str, Any]],
    predictor: str,
    outcome: str,
    *,
    seed: int,
    grouping: str,
) -> dict[str, Any]:
    usable = [
        row
        for row in rows
        if row.get(predictor) is not None
        and row.get(outcome) is not None
        and np.isfinite(row[predictor])
        and np.isfinite(row[outcome])
    ]
    groups = np.asarray([row["group_id"] for row in usable])
    x = np.asarray([row[predictor] for row in usable], dtype=float)
    y = np.asarray([row[outcome] for row in usable], dtype=float)
    unique_groups = np.unique(groups)
    if (
        len(usable) < 40
        or len(unique_groups) < 20
        or len(np.unique(x)) < 2
        or len(np.unique(y)) < 2
    ):
        return {
            "status": "descriptive_insufficient",
            "regions": len(usable),
            "groups": len(unique_groups),
        }
    point = float(spearmanr(x, y).statistic)
    by_group = {group: np.flatnonzero(groups == group) for group in unique_groups}
    generator = np.random.default_rng(seed)
    samples = []
    for _ in range(1000):
        drawn = generator.choice(unique_groups, size=len(unique_groups), replace=True)
        indices = np.concatenate([by_group[group] for group in drawn])
        if len(np.unique(x[indices])) < 2 or len(np.unique(y[indices])) < 2:
            continue
        value = float(spearmanr(x[indices], y[indices]).statistic)
        if np.isfinite(value):
            samples.append(value)
    if len(samples) < 900:
        return {
            "status": "bootstrap_insufficient",
            "regions": len(usable),
            "groups": len(unique_groups),
            "spearman": point,
            "bootstrap_usable": len(samples),
        }
    return {
        "status": "estimated_descriptive",
        "regions": len(usable),
        "groups": len(unique_groups),
        "spearman": point,
        "spearman_95ci": [
            float(value) for value in np.percentile(samples, (2.5, 97.5))
        ],
        "bootstrap_replicates": len(samples),
        "grouping": grouping,
    }


def _phenotype_associations(rows: list[dict[str, Any]], dataset: str) -> dict[str, Any]:
    pathology = [
        row
        for row in rows
        if row["region_kind"] == "pathology" and int(row["voxels_after_crop"]) > 0
    ]
    output = {}
    outcomes = (
        "p_fully_hidden",
        "nearest_visible_mm_median",
        "same_organ_support_within_24mm_mm3_median",
    )
    predictors = ("volume_mm3", "connected_component_count")
    for category in sorted({row["category"] for row in pathology}):
        category_rows = [row for row in pathology if row["category"] == category]
        scopes = ["all", *sorted({row["annotation_scope"] for row in category_rows})]
        for scope in scopes:
            local = (
                category_rows
                if scope == "all"
                else [row for row in category_rows if row["annotation_scope"] == scope]
            )
            result = {}
            for predictor in predictors:
                for outcome in outcomes:
                    digest = hashlib.sha256(
                        f"{dataset}:{category}:{scope}:{predictor}:{outcome}".encode()
                    ).digest()
                    seed = int.from_bytes(digest[:8], "little") % (2**32 - 1)
                    result[f"{predictor}__{outcome}"] = _association(
                        local,
                        predictor,
                        outcome,
                        seed=seed,
                        grouping="case_or_study" if dataset == "atlas" else "patient",
                    )
            output[f"{category}__{scope}"] = {
                "regions": len(local),
                "groups": len({row["group_id"] for row in local}),
                "associations": result,
            }
    return output


def analyze(args: argparse.Namespace) -> None:
    contract = json.loads(args.contract.read_text())
    contract_sha = sha256_file(args.contract)
    mask_config = contract["resolved_training_configuration"]["mask"]
    report: dict[str, Any] = {
        "format": "ctjepa-phase3-e3a-analysis-v1",
        "status": "passed",
        "analysis_contract": str(args.contract),
        "analysis_contract_sha256": contract_sha,
        "datasets": {},
        "files": [],
    }
    summary_rows: list[dict[str, Any]] = []
    family_inputs: dict[str, Any] = {}
    for dataset, expected in EXPECTED.items():
        entities, entity_files = _read_parts(
            args.input_root, dataset, "entities", expected["parts"], mask_config
        )
        scans, scan_files = _read_parts(
            args.input_root, dataset, "scans", expected["parts"], mask_config
        )
        pathology = [row for row in entities if row["region_kind"] == "pathology"]
        normal = [row for row in entities if row["region_kind"] == "normal_control"]
        if (
            len(scans) != expected["scans"]
            or len(pathology) != expected["pathology"]
            or len(normal) != expected["normal"]
        ):
            raise RuntimeError(
                f"{dataset} population changed: scans={len(scans)}, pathology={len(pathology)}, normal={len(normal)}"
            )
        if any(
            row["replays"] != 1600 or row["wilson_worst_case_half_width"] > 0.025
            for row in entities
        ):
            raise RuntimeError(f"{dataset} replay precision contract failed")
        if any(
            row["positive_target_tokens"] > row["total_target_tokens"] for row in scans
        ):
            raise RuntimeError(f"{dataset} positive target accounting failed")
        grouped = _group_summary(entities, dataset)
        summary_rows.extend(grouped)
        protocol_rates = {}
        for protocol in sorted({row["annotation_scope"] for row in scans}):
            local = [row for row in scans if row["annotation_scope"] == protocol]
            positive = sum(row["positive_target_tokens"] for row in local)
            targets = sum(row["total_target_tokens"] for row in local)
            protocol_rates[protocol] = {
                "scans": len(local),
                "positive_target_tokens": positive,
                "target_tokens": targets,
                "positive_targets_per_scan_mask": positive
                / sum(row["replays"] for row in local),
                "positive_targets_per_1000_target_tokens": 1000.0 * positive / targets,
            }
        report["datasets"][dataset] = {
            "scans": len(scans),
            "pathology_regions": len(pathology),
            "normal_controls": len(normal),
            "protocol_target_rates": protocol_rates,
            "summary": grouped,
            "phenotype_associations": _phenotype_associations(entities, dataset),
            "mask_mode_counts": dict(
                sum(
                    (
                        Counter(json.loads(row["mask_mode_counts_json"]))
                        for row in scans
                    ),
                    Counter(),
                )
            ),
        }
        report["files"].extend(entity_files + scan_files)
        by_category = {}
        for category in sorted({row["category"] for row in pathology}):
            local = [row for row in pathology if row["category"] == category]
            states = Counter()
            for row in local:
                states.update(json.loads(row["state_counts_json"]))
            by_category[category] = {
                "regions": len(local),
                "crop_retained_regions": sum(
                    int(row["voxels_after_crop"]) > 0 for row in local
                ),
                "fully_hidden_targeted_events": states["fully_hidden_targeted"],
                "matched_controls": sum(row["pair_id"] is not None for row in local),
            }
        family_inputs[dataset] = by_category
    args.output_root.mkdir(parents=True, exist_ok=True)
    _atomic_csv(args.output_root / "summary.csv", summary_rows)
    _atomic_json(args.output_root / "report.json", report)
    atlas_candidates = ("kidney_lesion", "liver_lesion")
    rex_candidates = ("1a", "1b", "1c", "1d", "1e", "1f", "2a", "2b", "2c", "2d", "2e")

    def exposure_ok(values: dict[str, Any]) -> bool:
        return (
            values["crop_retained_regions"] >= 100
            and values["fully_hidden_targeted_events"] >= 100
        )

    family_lock = {
        "format": "ctjepa-phase3-family-lock-v1",
        "status": "frozen_before_model_dependent_e3b_e3c",
        "analysis_contract_sha256": contract_sha,
        "e3a_report_sha256": sha256_file(args.output_root / "report.json"),
        "atlas": {
            "teacher_gate_confirmatory": [
                name
                for name in atlas_candidates
                if exposure_ok(family_inputs["atlas"][name])
            ],
            "distance_confirmatory": [
                name
                for name in atlas_candidates
                if exposure_ok(family_inputs["atlas"][name])
                and family_inputs["atlas"][name]["matched_controls"] >= 100
            ],
            "descriptive": ["pancreatic_lesion", "colon_lesion"],
            "support": family_inputs["atlas"],
        },
        "rex": {
            "teacher_gate_confirmatory": [
                name
                for name in rex_candidates
                if exposure_ok(family_inputs["rex"][name])
            ],
            "distance_confirmatory": [
                name
                for name in rex_candidates
                if exposure_ok(family_inputs["rex"][name])
                and family_inputs["rex"][name]["matched_controls"] >= 100
            ],
            "support": family_inputs["rex"],
            "normal_semantics": "positive-unlabeled same-lobe control",
        },
        "e3c_model_specification": {
            "common_support_pair": "at least 12 joint fully-hidden-targeted masks and at least two occupied 24-mm distance bins for both pathology and control",
            "primary_model": "pair-fixed-effect within regression of pathology-minus-control error; mean pathology/control distance (per 24 mm) is the pathology-versus-control slope-difference coefficient",
            "adjustment": [
                "pathology-minus-control distance",
                "visible-token budget",
                "target-token budget",
                "mask-family indicators",
                "pathology-minus-control target voxel mass",
                "pathology-minus-control target region token count",
                "pathology-minus-control target occupancy",
                "pathology-minus-control same-organ support at 24/48/96 mm",
                "pathology-minus-control cross-fitted teacher sensitivity",
                "pathology-minus-control feature dispersion",
            ],
            "uncertainty": "1000 case/study- or patient-group bootstrap replicates; percentile 95% CI and two-sided sign p-value",
            "distance_sensitivity": "descriptive 24-mm binned curves and protocol-stratified fits; no relaxation of the common-support gate",
            "primary_outcome": "deployed_l1",
            "corroborating_outcomes": [
                "dispersion_normalized_l1",
                "projected_error_absolute",
            ],
            "support_rule": "positive primary coefficient with multiplicity-adjusted p<0.05 and positive corroborating coefficients",
        },
    }
    _atomic_json(args.output_root.parent / "family_lock.json", family_lock)
    print(
        json.dumps(
            {
                "status": "passed",
                "summary_rows": len(summary_rows),
                "family_lock": family_lock,
            },
            indent=2,
            sort_keys=True,
        )
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", type=Path, default=INPUT)
    parser.add_argument("--output-root", type=Path, default=OUTPUT)
    parser.add_argument("--contract", type=Path, default=CONTRACT)
    args = parser.parse_args()
    analyze(args)


if __name__ == "__main__":
    main()
