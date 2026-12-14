#!/usr/bin/env python3
"""Quantify teacher/student direction sensitivity to matched-control choice."""

from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from ctjepa.evaluation.metrics import MetricSpec, bootstrap_metrics
from ctjepa.evaluation.spatial_foundation import sha256_file

from scripts.direction_helpers import _direction, _fit, _inner_c

INPUT = Path("data/controls/features")
OUTPUT = Path("results/evaluation/control_robustness/directions")
CONTRACT = Path("results/evaluation/control_robustness/analysis_contract.json")
ORIGINAL_TEACHER = Path("results/evaluation/phase3_manuscript/e3b_pu/directions.npz")
PARTS = {"atlas": 128, "rex": 64}
FEATURES = {
    "teacher": "teacher_feature_f16",
}
SEED = 20260830
BOOTSTRAPS = 2000


def _atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.partial")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def _atomic_table(path: Path, rows: list[dict[str, Any]]) -> None:
    table = pa.Table.from_pylist(rows)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.partial")
    pq.write_table(table, temporary, compression="zstd", compression_level=6)
    temporary.replace(path)


def _load(
    dataset: str, root: Path, contract_sha: str
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rows: list[dict[str, Any]] = []
    files: list[dict[str, Any]] = []
    for shard in range(PARTS[dataset]):
        path = root / dataset / "parts" / f"part-{shard:04d}.parquet"
        if not path.is_file():
            raise RuntimeError(f"missing feature part {path}")
        parquet = pq.ParquetFile(path)
        metadata = json.loads(
            parquet.schema_arrow.metadata[b"ctjepa_control_robustness_features"]
        )
        if metadata.get("format") != "ctjepa-control-robustness-features-v1":
            raise RuntimeError(f"unexpected feature format in {path}")
        if metadata.get("control_contract_sha256") != contract_sha:
            raise RuntimeError(f"control contract mismatch in {path}")
        local = pq.read_table(path).to_pylist()
        if len(local) != int(metadata["rows"]):
            raise RuntimeError(f"feature row count mismatch in {path}")
        rows.extend(local)
        files.append(
            {
                "path": str(path),
                "rows": len(local),
                "bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            }
        )
    return rows, files


def _feature(row: dict[str, Any], name: str) -> np.ndarray:
    return np.frombuffer(row[name], dtype="<f2", count=768).astype(np.float64)


def _pairs(rows: list[dict[str, Any]], category: str) -> list[dict[str, Any]]:
    grouped: dict[str, dict[str, Any]] = defaultdict(lambda: {"controls": {}})
    for row in rows:
        if row["category"] != category:
            continue
        local = grouped[str(row["entity_id"])]
        if row["region_kind"] == "pathology":
            if "pathology" in local:
                raise RuntimeError(
                    f"duplicate pathology feature for {row['entity_id']}"
                )
            local["pathology"] = row
        else:
            index = int(row["control_index"])
            if index in local["controls"]:
                raise RuntimeError(f"duplicate control {index} for {row['entity_id']}")
            local["controls"][index] = row
    return [
        value
        for value in grouped.values()
        if "pathology" in value and 0 in value["controls"] and 1 in value["controls"]
    ]


def _negative(pairs: list[dict[str, Any]], field: str, variant: str) -> np.ndarray:
    values = []
    for pair in pairs:
        controls = pair["controls"]
        if variant == "legacy":
            values.append(_feature(controls[0], field))
        elif variant == "alternative_1":
            values.append(_feature(controls[1], field))
        elif variant == "consensus":
            values.append(
                np.mean(
                    [_feature(row, field) for _, row in sorted(controls.items())],
                    axis=0,
                )
            )
        else:
            raise ValueError(variant)
    return np.stack(values)


def _position(pairs: list[dict[str, Any]], control_index: int) -> np.ndarray:
    return np.asarray(
        [
            [
                pair["controls"][control_index]["position_z"],
                pair["controls"][control_index]["position_y"],
                pair["controls"][control_index]["position_x"],
            ]
            for pair in pairs
        ],
        dtype=float,
    )


def _ordered(
    pathology: np.ndarray, negative: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    x = np.stack([value for pair in zip(pathology, negative) for value in pair])
    y = np.tile(np.asarray((1, 0), dtype=int), len(pathology))
    return x, y


def _metric(
    y: np.ndarray, score: np.ndarray, groups: np.ndarray, seed: int
) -> dict[str, Any]:
    metrics = bootstrap_metrics(
        y[:, None],
        score[:, None],
        groups,
        MetricSpec(("positive",), "case_or_patient", 1, BOOTSTRAPS, seed),
    )["per_label"]["positive"]
    return {
        "auroc": float(metrics["auroc"]),
        "auroc_95ci": [float(value) for value in metrics["auroc_95ci"]],
        "auprc": float(metrics["auprc"]),
        "auprc_95ci": [float(value) for value in metrics["auprc_95ci"]],
    }


def _fit_variant(
    pairs: list[dict[str, Any]],
    field: str,
    variant: str,
    *,
    direction_prefix: str,
    directions: dict[str, np.ndarray],
) -> dict[str, Any]:
    pathology = np.stack([_feature(pair["pathology"], field) for pair in pairs])
    negative = _negative(pairs, field, variant)
    x, y = _ordered(pathology, negative)
    pair_folds = np.asarray([int(pair["pathology"]["outer_fold"]) for pair in pairs])
    folds = np.repeat(pair_folds, 2)
    groups = np.repeat(
        np.asarray([str(pair["pathology"]["group_id"]) for pair in pairs]), 2
    )
    score = np.full(len(y), np.nan)
    models = {}
    selected_c = {}
    for outer in sorted(np.unique(folds)):
        train, test = folds != outer, folds == outer
        c = _inner_c(x[train], y[train], folds[train], False)
        scaler, model = _fit(x[train], y[train], c)
        score[test] = model.predict_proba(scaler.transform(x[test]))[:, 1]
        direction = _direction(scaler, model, 0)
        directions[f"{direction_prefix}__{variant}__fold_{outer}"] = direction.astype(
            np.float32
        )
        models[int(outer)] = (scaler, model, direction)
        selected_c[str(int(outer))] = float(c)
    if not np.isfinite(score).all():
        raise RuntimeError(
            f"missing cross-fitted scores for {direction_prefix} {variant}"
        )
    return {
        "models": models,
        "metric": _metric(
            y, score, groups, SEED + len(direction_prefix) + len(variant)
        ),
        "selected_c": selected_c,
        "score": score,
        "groups": groups,
        "y": y,
        "pathology": pathology,
        "negative": negative,
        "pair_folds": pair_folds,
    }


def _apply_models(
    models: dict[int, tuple[Any, Any, np.ndarray]],
    pairs: list[dict[str, Any]],
    field: str,
    negative_variant: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    pathology = np.stack([_feature(pair["pathology"], field) for pair in pairs])
    negative = _negative(pairs, field, negative_variant)
    x, y = _ordered(pathology, negative)
    folds = np.repeat(
        np.asarray([int(pair["pathology"]["outer_fold"]) for pair in pairs]), 2
    )
    groups = np.repeat(
        np.asarray([str(pair["pathology"]["group_id"]) for pair in pairs]), 2
    )
    score = np.full(len(y), np.nan)
    for outer, (scaler, model, _) in models.items():
        test = folds == outer
        score[test] = model.predict_proba(scaler.transform(x[test]))[:, 1]
    return y, score, groups


def _control_classifier(
    pairs: list[dict[str, Any]],
    features: Callable[[dict[str, Any], int], np.ndarray],
    *,
    seed: int,
) -> dict[str, Any]:
    first = np.stack([features(pair, 0) for pair in pairs])
    second = np.stack([features(pair, 1) for pair in pairs])
    x = np.stack([value for pair in zip(first, second) for value in pair])
    y = np.tile(np.asarray((0, 1), dtype=int), len(pairs))
    folds = np.repeat(
        np.asarray([int(pair["pathology"]["outer_fold"]) for pair in pairs]), 2
    )
    groups = np.repeat(
        np.asarray([str(pair["pathology"]["group_id"]) for pair in pairs]), 2
    )
    score = np.full(len(y), np.nan)
    selected_c = {}
    for outer in sorted(np.unique(folds)):
        train, test = folds != outer, folds == outer
        c = _inner_c(x[train], y[train], folds[train], False)
        scaler, model = _fit(x[train], y[train], c)
        score[test] = model.predict_proba(scaler.transform(x[test]))[:, 1]
        selected_c[str(int(outer))] = float(c)
    return {
        **_metric(y, score, groups, seed),
        "selected_c": selected_c,
        "positive_class": "alternative_1",
        "negative_class": "legacy_nearest",
    }


def _cosine(first: np.ndarray, second: np.ndarray) -> float:
    return float(
        np.dot(first, second)
        / max(float(np.linalg.norm(first) * np.linalg.norm(second)), 1e-12)
    )


def _bootstrap_excess(
    pairs: list[dict[str, Any]],
    field: str,
    models: dict[int, tuple[Any, Any, np.ndarray]],
    *,
    seed: int,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    rows = []
    for pair in pairs:
        fold = int(pair["pathology"]["outer_fold"])
        direction = models[fold][2]
        pathology = float(_feature(pair["pathology"], field) @ direction)
        controls = np.asarray(
            [
                _feature(row, field) @ direction
                for _, row in sorted(pair["controls"].items())
            ],
            dtype=float,
        )
        centre = float(controls.mean())
        spread = float(np.sqrt(np.mean(np.square(controls - centre))))
        pairwise = [
            abs(float(first - second))
            for index, first in enumerate(controls)
            for second in controls[index + 1 :]
        ]
        rows.append(
            {
                "group_id": str(pair["pathology"]["group_id"]),
                "entity_id": str(pair["pathology"]["entity_id"]),
                "outer_fold": fold,
                "pathology_projection": pathology,
                "mean_control_projection": centre,
                "pathology_excess": pathology - centre,
                "control_rms_spread": spread,
                "median_pairwise_control_difference": float(np.median(pairwise)),
                "controls": len(controls),
            }
        )
    groups = np.asarray([row["group_id"] for row in rows])
    unique = np.unique(groups)
    generator = np.random.default_rng(seed)
    values = []
    for _ in range(BOOTSTRAPS):
        sampled = generator.choice(unique, len(unique), replace=True)
        indices = np.concatenate([np.flatnonzero(groups == group) for group in sampled])
        excess = np.asarray([rows[index]["pathology_excess"] for index in indices])
        spread = np.asarray([rows[index]["control_rms_spread"] for index in indices])
        denominator = float(np.sqrt(np.mean(np.square(spread))))
        values.append(
            (
                float(excess.mean()),
                denominator,
                float(excess.mean()) / max(denominator, 1e-12),
            )
        )
    array = np.asarray(values)
    excess = np.asarray([row["pathology_excess"] for row in rows])
    spread = np.asarray([row["control_rms_spread"] for row in rows])
    denominator = float(np.sqrt(np.mean(np.square(spread))))
    return {
        "pairs": len(rows),
        "groups": len(unique),
        "mean_pathology_excess": float(excess.mean()),
        "mean_pathology_excess_95ci": np.percentile(array[:, 0], (2.5, 97.5)).tolist(),
        "control_rms_scale": denominator,
        "control_rms_scale_95ci": np.percentile(array[:, 1], (2.5, 97.5)).tolist(),
        "control_normalized_pathology_excess": float(excess.mean())
        / max(denominator, 1e-12),
        "control_normalized_pathology_excess_95ci": np.percentile(
            array[:, 2], (2.5, 97.5)
        ).tolist(),
    }, rows


def analyze(args: argparse.Namespace) -> None:
    contract = json.loads(args.contract.read_text())
    if (
        contract.get("status")
        != "frozen_before_control_features_and_downstream_results"
    ):
        raise RuntimeError("control-robustness contract is not frozen")
    contract_sha = sha256_file(args.contract)
    originals = {
        "teacher": np.load(args.original_teacher),
    }
    directions: dict[str, np.ndarray] = {}
    report: dict[str, Any] = {
        "format": "ctjepa-control-robustness-direction-analysis-v1",
        "status": "passed",
        "contract_sha256": contract_sha,
        "probe": "cross-fitted binary L2 logistic regression",
        "primary_cohort": "pathology plus represented legacy and alternative_1 controls",
        "control_control_semantics": (
            "legacy-nearest versus hash-labelled near-equivalent alternative; AUROC above chance "
            "detects a systematic control-generator signature, not pathology"
        ),
        "datasets": {},
        "source_files": [],
    }
    prediction_rows = []
    excess_rows = []
    for dataset in ("atlas", "rex"):
        rows, files = _load(dataset, args.input_root, contract_sha)
        report["source_files"].extend(files)
        dataset_result = {"categories": {}}
        for category in contract["scope"][dataset]:
            pairs = _pairs(rows, category)
            category_result = {
                "pairs_after_production_crop": len(pairs),
                "groups": len({pair["pathology"]["group_id"] for pair in pairs}),
                "outer_fold_counts": {
                    str(fold): sum(
                        int(pair["pathology"]["outer_fold"]) == fold for pair in pairs
                    )
                    for fold in range(5)
                },
                "spaces": {},
            }
            for space, field in FEATURES.items():
                prefix = f"{space}__{dataset}__{category}"
                fitted = {
                    variant: _fit_variant(
                        pairs,
                        field,
                        variant,
                        direction_prefix=prefix,
                        directions=directions,
                    )
                    for variant in ("legacy", "alternative_1", "consensus")
                }
                legacy_cross = _apply_models(
                    fitted["legacy"]["models"], pairs, field, "alternative_1"
                )
                alternative_cross = _apply_models(
                    fitted["alternative_1"]["models"], pairs, field, "legacy"
                )
                cosine = {
                    "legacy_vs_alternative": {},
                    "legacy_vs_consensus": {},
                    "alternative_vs_consensus": {},
                    "original_vs_legacy_subset": {},
                }
                for fold in range(5):
                    local = {
                        variant: fitted[variant]["models"][fold][2]
                        for variant in fitted
                    }
                    cosine["legacy_vs_alternative"][str(fold)] = _cosine(
                        local["legacy"], local["alternative_1"]
                    )
                    cosine["legacy_vs_consensus"][str(fold)] = _cosine(
                        local["legacy"], local["consensus"]
                    )
                    cosine["alternative_vs_consensus"][str(fold)] = _cosine(
                        local["alternative_1"], local["consensus"]
                    )
                    original_key = f"{dataset}__{category}__fold_{fold}"
                    cosine["original_vs_legacy_subset"][str(fold)] = _cosine(
                        np.asarray(originals[space][original_key], dtype=float),
                        local["legacy"],
                    )
                excess, local_excess_rows = _bootstrap_excess(
                    pairs,
                    field,
                    fitted["consensus"]["models"],
                    seed=SEED + len(category) + len(space),
                )
                excess_rows.extend(
                    {"dataset": dataset, "category": category, "space": space, **row}
                    for row in local_excess_rows
                )
                control_encoder = _control_classifier(
                    pairs,
                    lambda pair, index: _feature(pair["controls"][index], field),
                    seed=SEED + 100 + len(category) + len(space),
                )
                control_position = _control_classifier(
                    pairs,
                    lambda pair, index: np.asarray(
                        [
                            pair["controls"][index]["position_z"],
                            pair["controls"][index]["position_y"],
                            pair["controls"][index]["position_x"],
                        ],
                        dtype=float,
                    ),
                    seed=SEED + 200 + len(category) + len(space),
                )
                support_gate = bool(
                    len(pairs) >= 100
                    and all(
                        value >= 10
                        for value in category_result["outer_fold_counts"].values()
                    )
                )
                variants = {
                    variant: {
                        "within_control": value["metric"],
                        "selected_c": value["selected_c"],
                    }
                    for variant, value in fitted.items()
                }
                variants["legacy"]["cross_control_alternative_1"] = _metric(
                    legacy_cross[0],
                    legacy_cross[1],
                    legacy_cross[2],
                    SEED + 300 + len(category) + len(space),
                )
                variants["alternative_1"]["cross_control_legacy"] = _metric(
                    alternative_cross[0],
                    alternative_cross[1],
                    alternative_cross[2],
                    SEED + 400 + len(category) + len(space),
                )
                space_result = {
                    "support_gate": support_gate,
                    "variants": variants,
                    "direction_cosine_by_fold": cosine,
                    "direction_cosine_medians": {
                        name: float(np.median(list(values.values())))
                        for name, values in cosine.items()
                    },
                    "control_generator_separability": {
                        "encoder": control_encoder,
                        "position_only": control_position,
                    },
                    "control_control_normalized_margin": excess,
                    "robustness_flags": {
                        "alternative_gate_passed": bool(
                            variants["alternative_1"]["within_control"]["auroc"] > 0.60
                            and variants["alternative_1"]["within_control"][
                                "auroc_95ci"
                            ][0]
                            > 0.55
                        ),
                        "legacy_to_alternative_cross_gate_passed": bool(
                            variants["legacy"]["cross_control_alternative_1"]["auroc"]
                            > 0.60
                            and variants["legacy"]["cross_control_alternative_1"][
                                "auroc_95ci"
                            ][0]
                            > 0.55
                        ),
                        "pathology_excess_positive": bool(
                            excess["mean_pathology_excess_95ci"][0] > 0
                        ),
                        "encoder_control_generator_detectable": bool(
                            control_encoder["auroc_95ci"][0] > 0.55
                        ),
                        "position_control_generator_detectable": bool(
                            control_position["auroc_95ci"][0] > 0.55
                        ),
                    },
                }
                category_result["spaces"][space] = space_result
                for variant, value in fitted.items():
                    for pair_index, pair in enumerate(pairs):
                        prediction_rows.append(
                            {
                                "dataset": dataset,
                                "category": category,
                                "space": space,
                                "variant": variant,
                                "entity_id": pair["pathology"]["entity_id"],
                                "group_id": pair["pathology"]["group_id"],
                                "outer_fold": pair["pathology"]["outer_fold"],
                                "pathology_score": float(
                                    value["score"][2 * pair_index]
                                ),
                                "control_score": float(
                                    value["score"][2 * pair_index + 1]
                                ),
                            }
                        )
            dataset_result["categories"][category] = category_result
        report["datasets"][dataset] = dataset_result
    args.output_root.mkdir(parents=True, exist_ok=True)
    direction_path = args.output_root / "directions.npz"
    temporary = direction_path.with_name(
        f".{direction_path.name}.{os.getpid()}.partial.npz"
    )
    np.savez_compressed(temporary, **directions)
    temporary.replace(direction_path)
    _atomic_table(args.output_root / "predictions.parquet", prediction_rows)
    _atomic_table(args.output_root / "control_normalized_margins.parquet", excess_rows)
    report["directions_sha256"] = sha256_file(direction_path)
    _atomic_json(args.output_root / "report.json", report)
    print(
        json.dumps(
            {
                "status": "passed",
                "directions_sha256": report["directions_sha256"],
                "categories": {
                    dataset: list(value["categories"])
                    for dataset, value in report["datasets"].items()
                },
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
    parser.add_argument("--original-teacher", type=Path, default=ORIGINAL_TEACHER)
    analyze(parser.parse_args())


if __name__ == "__main__":
    main()
