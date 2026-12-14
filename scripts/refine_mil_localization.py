#!/usr/bin/env python3
"""Refine primary attentive-MIL localization with phenotype dependencies.

This pass reuses the frozen heads, predictions, embedding packs, exact spatial
caches, and cached 3--6 mm HU measurements. It does not refit a probe or create
voxel/heatmap files. ReX is restricted to focal lung categories 2a--2d; Atlas
uses all four lesion classes.
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import replace
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from ctjepa.evaluation.descriptor import EvaluationRun
from ctjepa.evaluation.metrics import MetricSpec
from ctjepa.evaluation.mil_localization import (
    PATHOLOGY_REFERENCE_METRICS,
    grouped_bootstrap_means,
    localization_metrics,
    pathology_reference_metrics,
    stable_seed,
)
from ctjepa.evaluation.mil_localization_data import (
    ATLAS_CLASSES,
    REX_CATEGORY_NAMES,
    AtlasRegionStore,
    RexRegionStore,
    _tables,
    validate_pack_geometry,
)
from ctjepa.evaluation.multivariable import grouped_spearman
from ctjepa.evaluation.pack import EmbeddingPack
from ctjepa.evaluation.probes import patient_bootstrap_metrics
from ctjepa.evaluation.spatial_foundation import sha256_file
from ctjepa.evaluation.subgroups import (
    DIAMETER_ORDER,
    Subgroup,
    diameter_bins,
    positive_continuous_dependency,
    positive_subgroup_metrics,
)

from scripts.run_mil_localization import (
    DEFAULT_OUTPUT,
    DEFAULT_PRODUCTION_ROOT,
    DEFAULT_REX_PACK,
    DEFAULT_RUN,
    DEFAULT_SPATIAL,
    _assert_pack,
    _atomic_json,
    _atomic_parquet,
    _maps,
    _model,
    _pack_checkpoint,
    _prefixed,
)

SELECTED = {
    "rex": ("2a", "2b", "2c", "2d"),
    "atlas": ATLAS_CLASSES,
}
CONTRAST_CLASSES = {
    "rex": ("2d",),
    "atlas": ATLAS_CLASSES,
}
CONTRAST_ORDER = ("<0.5", "0.5-1", "1-2", ">=2")
LOCALIZATION_OUTCOMES = (
    "lesion_attention_mass_excess",
    "lesion_average_precision_lift",
    "lesion_top1_hit_minus_chance",
    "lesion_positive_contribution_mass_excess",
    *(f"pathref_{name}" for name in PATHOLOGY_REFERENCE_METRICS),
)
FEATURE_COLUMNS = (
    "sample_id",
    "lesion_class",
    "category",
    "canonical_nonempty",
    "volume_mm3",
    "equivalent_sphere_diameter_mm",
    "local_3to6mm_delta_hu_median",
    "local_3to6mm_abs_delta_hu_median",
    "local_3to6mm_robust_standardized_delta_hu",
)


def _finite(value: Any) -> float | None:
    if value is None:
        return None
    value = float(value)
    return value if np.isfinite(value) else None


def _weighted(rows: Sequence[Mapping[str, Any]], field: str, *, absolute: bool = False):
    values = []
    weights = []
    for row in rows:
        value = _finite(row.get(field))
        volume = _finite(row.get("volume_mm3"))
        if value is not None and volume is not None and volume > 0:
            values.append(abs(value) if absolute else value)
            weights.append(volume)
    if not values:
        return None, 0.0
    total = sum(max(float(row.get("volume_mm3") or 0.0), 0.0) for row in rows)
    covered = float(sum(weights))
    return float(np.average(values, weights=weights)), covered / total if total else 0.0


def _features(manifest: Path, dataset: str) -> dict[tuple[str, str], dict[str, Any]]:
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for row in _tables(manifest, "entities", FEATURE_COLUMNS):
        if dataset == "rex" and not bool(row.get("canonical_nonempty")):
            continue
        class_name = str(row.get("category") or row.get("lesion_class"))
        if class_name not in SELECTED[dataset]:
            continue
        grouped.setdefault((str(row["sample_id"]), class_name), []).append(row)
    result = {}
    for key, rows in grouped.items():
        volumes = [
            float(row["volume_mm3"]) for row in rows if _finite(row.get("volume_mm3"))
        ]
        diameters = [
            float(row["equivalent_sphere_diameter_mm"])
            for row in rows
            if _finite(row.get("equivalent_sphere_diameter_mm"))
        ]
        total = float(sum(volumes))
        raw, raw_coverage = _weighted(rows, "local_3to6mm_delta_hu_median")
        abs_raw, abs_raw_coverage = _weighted(rows, "local_3to6mm_abs_delta_hu_median")
        standard, standard_coverage = _weighted(
            rows, "local_3to6mm_robust_standardized_delta_hu"
        )
        abs_standard, _ = _weighted(
            rows, "local_3to6mm_robust_standardized_delta_hu", absolute=True
        )
        result[key] = {
            "annotated_entity_count": len(rows),
            "pathology_volume_mm3": total if total > 0 else None,
            "pathology_equivalent_sphere_diameter_mm": (
                float((6.0 * total / np.pi) ** (1.0 / 3.0)) if total > 0 else None
            ),
            "largest_entity_diameter_mm": max(diameters) if diameters else None,
            "local_3to6mm_delta_hu_median": raw,
            "local_3to6mm_absolute_delta_hu_median": abs_raw,
            "local_3to6mm_robust_standardized_delta_hu": standard,
            "local_3to6mm_absolute_robust_standardized_delta_hu": abs_standard,
            "local_3to6mm_raw_contrast_volume_coverage": raw_coverage,
            "local_3to6mm_absolute_raw_contrast_volume_coverage": abs_raw_coverage,
            "local_3to6mm_standardized_contrast_volume_coverage": standard_coverage,
            "feature_aggregation": "entity-volume-weighted; volumes summed",
        }
    return result


def _quartile_axis(
    values: Sequence[float | None], positive: np.ndarray
) -> tuple[list[str | None], tuple[str, ...], dict[str, Any]]:
    observed = np.asarray(
        [
            float(value)
            for value, keep in zip(values, positive)
            if keep and value is not None
        ],
        dtype=np.float64,
    )
    if observed.size < 4 or np.unique(observed).size < 4:
        return (
            [None] * len(values),
            (),
            {
                "evaluable": False,
                "reason": "fewer than four distinct positive values",
            },
        )
    edges = np.quantile(observed, (0.0, 0.25, 0.5, 0.75, 1.0))
    if np.unique(edges).size != 5:
        return (
            [None] * len(values),
            (),
            {
                "evaluable": False,
                "reason": "quartile edges collapse under ties",
                "edges": edges.tolist(),
            },
        )
    order = tuple(
        f"Q{index + 1} [{edges[index]:.6g}, {edges[index + 1]:.6g}{']' if index == 3 else ')'}"
        for index in range(4)
    )
    assigned: list[str | None] = []
    for value, keep in zip(values, positive):
        if not keep or value is None or not np.isfinite(value):
            assigned.append(None)
        else:
            assigned.append(
                order[int(np.searchsorted(edges[1:-1], float(value), side="right"))]
            )
    return (
        assigned,
        order,
        {
            "evaluable": True,
            "method": "class-specific held-out-positive quartiles; score-independent",
            "edges_mm3": edges.tolist(),
            "positive_count": int(observed.size),
        },
    )


def _contrast_bin(value: float | None) -> str | None:
    if value is None or not np.isfinite(value):
        return None
    value = abs(float(value))
    if value < 0.5:
        return "<0.5"
    if value < 1.0:
        return "0.5-1"
    if value < 2.0:
        return "1-2"
    return ">=2"


def _build_axes(
    dataset: str,
    sample_ids: Sequence[str],
    labels: np.ndarray,
    label_names: Sequence[str],
    features: Mapping[tuple[str, str], Mapping[str, Any]],
):
    axes: dict[str, dict[str, Subgroup]] = {}
    definitions: dict[str, dict[str, Any]] = {}
    assignments: dict[tuple[str, str], dict[str, str | None]] = {}
    for class_name in SELECTED[dataset]:
        column = label_names.index(class_name)
        positive = labels[:, column] == 1
        values = [features.get((sid, class_name), {}) for sid in sample_ids]
        volumes = [row.get("pathology_volume_mm3") for row in values]
        quartiles, quartile_order, quartile_definition = _quartile_axis(
            volumes, positive
        )
        diameter = [
            diameter_bins(row.get("largest_entity_diameter_mm")) if keep else None
            for row, keep in zip(values, positive)
        ]
        local = {
            "volume_quartile": Subgroup(
                "volume_quartile", quartiles, quartile_order, ordinal=True
            ),
            "largest_entity_diameter_bin": Subgroup(
                "largest_entity_diameter_bin", diameter, DIAMETER_ORDER, ordinal=True
            ),
        }
        definitions[class_name] = {
            "volume_quartile": quartile_definition,
            "largest_entity_diameter_bin": {
                "evaluable": True,
                "method": "established fixed physical bins",
                "order": list(DIAMETER_ORDER),
            },
        }
        if class_name in CONTRAST_CLASSES[dataset]:
            contrast = [
                _contrast_bin(
                    row.get("local_3to6mm_absolute_robust_standardized_delta_hu")
                )
                if keep
                else None
                for row, keep in zip(values, positive)
            ]
            local["absolute_standardized_local_contrast_bin"] = Subgroup(
                "absolute_standardized_local_contrast_bin",
                contrast,
                CONTRAST_ORDER,
                ordinal=True,
            )
            definitions[class_name]["absolute_standardized_local_contrast_bin"] = {
                "evaluable": True,
                "method": "prespecified absolute robust-standardized 3--6 mm local HU contrast",
                "order": list(CONTRAST_ORDER),
            }
        axes[class_name] = local
        for index, sid in enumerate(sample_ids):
            assignments[(sid, class_name)] = {
                name: subgroup.values[index] for name, subgroup in local.items()
            }
    return axes, definitions, assignments


def _classification_dependencies(
    dataset: str,
    labels: np.ndarray,
    scores: np.ndarray,
    groups: Sequence[str],
    sample_ids: Sequence[str],
    label_names: Sequence[str],
    features: Mapping[tuple[str, str], Mapping[str, Any]],
    axes: Mapping[str, Mapping[str, Subgroup]],
    bootstrap: int,
    seed: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    spec = MetricSpec(tuple(label_names), "patient_or_study", 20, bootstrap, seed)
    stratified = {
        class_name: {
            axis_name: positive_subgroup_metrics(
                labels,
                scores,
                groups,
                replace(
                    spec,
                    seed=stable_seed(f"classification:{class_name}:{axis_name}", seed),
                ),
                class_name,
                subgroup,
                minimum_positives=20,
            )
            for axis_name, subgroup in axes[class_name].items()
        }
        for class_name in SELECTED[dataset]
    }
    variables = {
        "pathology_volume_mm3": True,
        "largest_entity_diameter_mm": False,
        "local_3to6mm_delta_hu_median": False,
        "local_3to6mm_absolute_delta_hu_median": False,
        "local_3to6mm_robust_standardized_delta_hu": False,
        "local_3to6mm_absolute_robust_standardized_delta_hu": False,
    }
    continuous: dict[str, Any] = {}
    for class_name in SELECTED[dataset]:
        continuous[class_name] = {}
        for variable, log_transform in variables.items():
            if (
                variable.startswith("local_")
                and class_name not in CONTRAST_CLASSES[dataset]
            ):
                continue
            values = [
                features.get((sid, class_name), {}).get(variable) for sid in sample_ids
            ]
            local_spec = replace(
                spec,
                seed=stable_seed(
                    f"classification-continuous:{class_name}:{variable}", seed
                ),
            )
            continuous[class_name][variable] = positive_continuous_dependency(
                labels,
                scores,
                groups,
                local_spec,
                class_name,
                values,
                name=variable,
                log_transform=log_transform,
                minimum_positives=20,
            )
    return stratified, continuous


def _summarize_localization(
    dataset: str,
    records: Sequence[Mapping[str, Any]],
    axes: Mapping[str, Mapping[str, Subgroup]],
    sample_ids: Sequence[str],
    bootstrap: int,
    seed: int,
) -> dict[str, Any]:
    index = {sample_id: row for row, sample_id in enumerate(sample_ids)}
    result: dict[str, Any] = {"overall": {}, "stratified": {}, "continuous": {}}
    feature_variables = (
        "pathology_volume_mm3",
        "largest_entity_diameter_mm",
        "local_3to6mm_absolute_delta_hu_median",
        "local_3to6mm_absolute_robust_standardized_delta_hu",
    )
    for class_name in SELECTED[dataset]:
        local = [row for row in records if row["class_name"] == class_name]
        values = {
            metric: [row.get(metric) for row in local]
            for metric in LOCALIZATION_OUTCOMES
            if any(row.get(metric) is not None for row in local)
        }
        groups = [str(row["group_id"]) for row in local]
        result["overall"][class_name] = grouped_bootstrap_means(
            values,
            groups,
            replicates=bootstrap,
            seed=stable_seed(f"localization-overall:{class_name}", seed),
        )
        result["stratified"][class_name] = {}
        for axis_name, subgroup in axes[class_name].items():
            axis_report = {}
            for category in subgroup.order:
                selected = [
                    row
                    for row in local
                    if subgroup.values[index[str(row["sample_id"])]] == category
                ]
                category_values = {
                    metric: [row.get(metric) for row in selected] for metric in values
                }
                axis_report[category] = {
                    "records": len(selected),
                    "groups": len({str(row["group_id"]) for row in selected}),
                    "inference_evaluable": len(selected) >= 20,
                    "metrics": grouped_bootstrap_means(
                        category_values,
                        [str(row["group_id"]) for row in selected],
                        replicates=bootstrap,
                        seed=stable_seed(
                            f"localization:{class_name}:{axis_name}:{category}", seed
                        ),
                    ),
                }
            result["stratified"][class_name][axis_name] = axis_report
        result["continuous"][class_name] = {}
        for feature in feature_variables:
            if (
                feature.startswith("local_")
                and class_name not in CONTRAST_CLASSES[dataset]
            ):
                continue
            result["continuous"][class_name][feature] = {}
            for metric in values:
                selected = [
                    row
                    for row in local
                    if row.get(feature) is not None and row.get(metric) is not None
                ]
                if len(selected) < 20:
                    dependency = {
                        "evaluable": False,
                        "n": len(selected),
                        "reason": "fewer than 20 annotated positive scans",
                    }
                else:
                    first = np.asarray([float(row[feature]) for row in selected])
                    if feature == "pathology_volume_mm3":
                        first = np.log1p(first)
                    second = np.asarray([float(row[metric]) for row in selected])
                    try:
                        dependency = {
                            "evaluable": True,
                            "feature_transform": (
                                "log1p" if feature == "pathology_volume_mm3" else "none"
                            ),
                            **grouped_spearman(
                                first,
                                second,
                                [str(row["group_id"]) for row in selected],
                                bootstrap_replicates=bootstrap,
                                seed=stable_seed(
                                    f"loc-cont:{class_name}:{feature}:{metric}", seed
                                ),
                            ),
                        }
                    except (RuntimeError, ValueError) as error:
                        dependency = {
                            "evaluable": False,
                            "n": len(selected),
                            "reason": str(error),
                        }
                result["continuous"][class_name][feature][metric] = dependency
    return result


def run(args: argparse.Namespace) -> Path:
    started = time.monotonic()
    run_descriptor = EvaluationRun.resolve(args.run)
    dataset = args.dataset
    selected = SELECTED[dataset]
    output = args.output_root / dataset
    base_report_path = output / "report.json"
    base_report = json.loads(base_report_path.read_text())
    head_path = Path(base_report["artifacts"]["head"])
    prediction_path = Path(base_report["artifacts"]["predictions"])
    with np.load(prediction_path, allow_pickle=False) as archive:
        scores = np.asarray(archive["scores"], dtype=np.float64)
        labels = np.asarray(archive["labels"], dtype=np.float64)
        sample_ids = tuple(str(value) for value in archive["sample_ids"])
        group_ids = tuple(str(value) for value in archive["group_ids"])
        label_names = tuple(str(value) for value in archive["label_names"])
    if not set(selected).issubset(label_names):
        raise RuntimeError("selected categories are absent from saved predictions")
    head = torch.load(head_path, map_location="cpu", weights_only=False)
    if tuple(head["label_names"]) != label_names:
        raise RuntimeError("head and prediction label order differ")
    if head["checkpoint_sha256"] != run_descriptor.checkpoint_sha256:
        raise RuntimeError("head checkpoint differs from evaluation run")

    if dataset == "rex":
        pack = EmbeddingPack(args.rex_pack)
        manifest = args.spatial_root / "rex" / "cache_manifest.json"
        store: Any = RexRegionStore(manifest)
    else:
        pack = EmbeddingPack(args.production_pack_root / "abdomen_atlas_mini")
        manifest = args.spatial_root / "atlas" / "cache_manifest.json"
        store = AtlasRegionStore(
            manifest,
            args.anatomy_root / "abdomen_atlas_mini",
            wanted_ids=sample_ids,
        )
        store.anatomy.validate_provenance(
            run_descriptor.checkpoint_sha256, pack.token_extent_mm
        )
    _assert_pack(pack, run_descriptor, f"{dataset} refinement")
    features = _features(manifest, dataset)
    axes, definitions, assignments = _build_axes(
        dataset, sample_ids, labels, label_names, features
    )

    device = torch.device(
        args.device
        if args.device != "auto"
        else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    model = _model(head, len(label_names), device)
    positive_scans = {
        sample_ids[row]
        for row in range(len(sample_ids))
        if any(labels[row, label_names.index(name)] == 1 for name in selected)
    }
    records = []
    maximum_logit_difference = 0.0
    maximum_geometry_difference = 0.0
    for completed, sample_id in enumerate(sorted(positive_scans), 1):
        row_index = sample_ids.index(sample_id)
        if dataset == "rex":
            grid = store.grid(sample_id)
            validate_pack_geometry(pack, sample_id, grid)
            maximum_geometry_difference = max(
                maximum_geometry_difference,
                float(np.max(np.abs(pack.coords_mm(sample_id) - grid.coords_mm_xyz))),
            )
        elif pack.length(sample_id) != len(store.anatomy.labels[sample_id]):
            raise RuntimeError(f"{sample_id}: Atlas anatomy and pack lengths differ")
        logits, attention, contribution = _maps(model, pack, sample_id, device)
        maximum_logit_difference = max(
            maximum_logit_difference,
            float(np.max(np.abs(logits - scores[row_index]))),
        )
        for class_name in selected:
            column = label_names.index(class_name)
            if labels[row_index, column] != 1:
                continue
            pathology = store.lesion_region(sample_id, class_name)
            if dataset == "rex":
                reference, reference_semantics = store.lesion_bearing_lobe_region(
                    sample_id, class_name
                )
                scope = store.metadata(sample_id)["annotation_scope"]
            else:
                reference, reference_semantics = store.organ_region(
                    sample_id, class_name
                )
                scope = "exhaustive_segmentation"
            lesion_metric = localization_metrics(
                attention[:, column],
                contribution[:, column],
                pathology,
                alternative_attention=np.delete(attention, column, axis=1),
            )
            comparison = pathology_reference_metrics(
                attention[:, column], contribution[:, column], pathology, reference
            )
            feature = dict(features.get((sample_id, class_name), {}))
            records.append(
                {
                    "dataset": dataset,
                    "sample_id": sample_id,
                    "group_id": group_ids[row_index],
                    "class_name": class_name,
                    "class_display_name": (
                        REX_CATEGORY_NAMES[class_name]
                        if dataset == "rex"
                        else class_name.replace("_", " ")
                    ),
                    "class_index": column,
                    "target_value": 1,
                    "score_logit": float(scores[row_index, column]),
                    "annotation_scope": scope,
                    "pathology_region_name": pathology.name,
                    "pathology_region_available": bool(
                        lesion_metric["region_evaluable"]
                    ),
                    "reference_region_name": reference.name,
                    "reference_region_semantics": reference_semantics,
                    "reference_region_available": bool(reference.support.any()),
                    **feature,
                    **assignments[(sample_id, class_name)],
                    **_prefixed("lesion", lesion_metric),
                    **_prefixed("pathref", comparison),
                }
            )
        if completed % 100 == 0:
            print(
                json.dumps(
                    {
                        "dataset": dataset,
                        "refined_positive_scans": completed,
                        "total": len(positive_scans),
                    }
                ),
                flush=True,
            )
    if maximum_logit_difference > 5e-4:
        raise RuntimeError(
            f"recomputed logits differ from saved predictions by {maximum_logit_difference:.6g}"
        )

    classification = patient_bootstrap_metrics(
        labels,
        scores,
        group_ids,
        label_names,
        replicates=args.bootstrap,
        seed=args.seed,
    )
    columns = [label_names.index(name) for name in selected]
    focused_classification = patient_bootstrap_metrics(
        labels[:, columns],
        scores[:, columns],
        group_ids,
        selected,
        replicates=args.bootstrap,
        seed=stable_seed(f"focused-classification:{dataset}", args.seed),
    )
    stratified, continuous = _classification_dependencies(
        dataset,
        labels,
        scores,
        group_ids,
        sample_ids,
        label_names,
        features,
        axes,
        args.bootstrap,
        args.seed,
    )
    localization = _summarize_localization(
        dataset, records, axes, sample_ids, args.bootstrap, args.seed
    )
    records_path = output / "refinement-records.parquet"
    _atomic_parquet(
        records_path,
        records,
        {
            "format": "ctjepa-mil-localization-refinement-records-v1",
            "dataset": dataset,
            "checkpoint_sha256": run_descriptor.checkpoint_sha256,
            "selected_categories": list(selected),
            "unit": "positive scan/category",
        },
    )
    report = {
        "format": "ctjepa-mil-localization-refinement-report-v1",
        "run": run_descriptor.name,
        "checkpoint_sha256": run_descriptor.checkpoint_sha256,
        "dataset": dataset,
        "selected_categories": list(selected),
        "probe_reused_without_refitting": True,
        "classification": classification,
        "focused_classification": focused_classification,
        "classification_stratified": stratified,
        "classification_continuous_dependencies": continuous,
        "localization": localization,
        "bin_definitions": definitions,
        "feature_contract": {
            "volume": "sum of cached mask-derived entity volumes per scan/category",
            "equivalent_diameter": "sphere diameter derived from summed volume",
            "diameter_bin": "largest entity diameter with established <10, 10-20, 20-40, >40 mm bins",
            "local_contrast": "entity-volume-weighted cached 3--6 mm shell-versus-pathology median HU difference",
            "standardized_contrast": "local delta divided by cached robust shell scale; absolute bins prespecified at 0.5, 1, 2",
            "rex_contrast_scope": "2d pulmonary nodules/masses only",
        },
        "pathology_reference_contract": {
            "comparison_domain": "union of pathology and reference-region token supports",
            "pathology": "tokens with any exact pathology-mask overlap",
            "context": "reference-region tokens excluding pathology tokens",
            "rex_reference": "union of frozen dominant lesion-bearing TotalSegmentator lobes for each scan/category",
            "atlas_reference": "majority-labelled token support of the corresponding parent organ(s)",
            "conditional_guard": "domain_attention_mass must accompany within-domain concentration metrics",
        },
        "uncertainty": {
            "replicates": args.bootstrap,
            "unit": "patient for ReX; study group for Atlas",
            "classification_subgroups": "each positive phenotype stratum versus the same complete negative pool",
            "minimum_positive_scans_for_inference": 20,
        },
        "cohort": {
            "test_scans": len(sample_ids),
            "positive_scans_recomputed": len(positive_scans),
            "positive_scan_category_records": len(records),
            "records_by_class": {
                name: sum(row["class_name"] == name for row in records)
                for name in selected
            },
            "mask_volume_available_records": sum(
                row.get("pathology_volume_mm3") is not None for row in records
            ),
            "in_scope_contrast_available_records": sum(
                row["class_name"] in CONTRAST_CLASSES[dataset]
                and row.get("local_3to6mm_absolute_robust_standardized_delta_hu")
                is not None
                for row in records
            ),
        },
        "reproduction": {
            "maximum_absolute_logit_difference": maximum_logit_difference,
            "tolerance": 5e-4,
            "maximum_coordinate_difference_mm": maximum_geometry_difference,
            "passed": True,
        },
        "sources": {
            "base_report": str(base_report_path),
            "base_report_sha256": sha256_file(base_report_path),
            "head": str(head_path),
            "head_sha256": sha256_file(head_path),
            "predictions": str(prediction_path),
            "predictions_sha256": sha256_file(prediction_path),
            "pack": str(pack.root),
            "pack_checkpoint_sha256": _pack_checkpoint(pack),
            "spatial_manifest": str(manifest),
            "spatial_manifest_sha256": sha256_file(manifest),
        },
        "artifacts": {"refinement_records": str(records_path)},
        "artifact_sha256": {"refinement_records": sha256_file(records_path)},
        "runtime": {"wall_seconds": time.monotonic() - started, "device": str(device)},
    }
    report_path = output / "refinement-report.json"
    _atomic_json(report_path, report)
    return report_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=("rex", "atlas"))
    parser.add_argument("--run", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--spatial-root", type=Path, default=DEFAULT_SPATIAL)
    parser.add_argument("--rex-pack", type=Path, default=DEFAULT_REX_PACK)
    parser.add_argument(
        "--production-pack-root", type=Path, default=DEFAULT_PRODUCTION_ROOT / "packs"
    )
    parser.add_argument(
        "--anatomy-root",
        type=Path,
        default=Path("data/evaluation/manuscript/token-labels"),
    )
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=20260803)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    if args.bootstrap < 20:
        raise SystemExit("--bootstrap must be at least 20")
    print(run(args))


if __name__ == "__main__":
    main()
