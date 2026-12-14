#!/usr/bin/env python3
"""Fit or reuse attentive MIL heads and quantify token localization.

Primary workflows fit scan-level heads for ReXGroundingCT or AbdomenAtlas on
pretraining-included scans, select hyperparameters only on an internal grouped
validation carve, and score every SSL-unseen scan.  Secondary CT-RATE/Merlin
workflows reuse their already fitted heads and quantify only defensible anatomy
proxies.  Outputs are compact tables of metrics, never per-scan heatmap volumes.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from ctjepa.evaluation.cohorts import load_plan_rows
from ctjepa.evaluation.descriptor import EvaluationRun
from ctjepa.evaluation.mil_localization import (
    f1_thresholds,
    localization_metrics,
    macro_average_precision,
    summarize_localization_records,
)
from ctjepa.evaluation.mil_localization_data import (
    ATLAS_CLASSES,
    REX_CATEGORIES,
    REX_CATEGORY_NAMES,
    AtlasRegionStore,
    RexRegionStore,
    validate_pack_geometry,
)
from ctjepa.evaluation.pack import EmbeddingPack
from ctjepa.evaluation.probes import ClassifyThenAggregateMIL, patient_bootstrap_metrics
from ctjepa.evaluation.protocols import CohortUnit
from ctjepa.evaluation.readouts import ReadoutConfig, run_readout
from ctjepa.evaluation.spatial_foundation import (
    canonical_json_sha256,
    deterministic_group_folds,
    sha256_file,
)
from ctjepa.evaluation.tasks import load_label_set

from scripts.build_spatial_manifests import DEFAULT_PLAN as SPATIAL_PLAN
from scripts.build_spatial_manifests import (
    DEFAULT_STAGE3,
    _plan_rows,
    _read_rex,
    _source_rows,
)

DEFAULT_RUN = Path("results/evaluation/descriptors/manuscript.run.json")
DEFAULT_SPATIAL = Path("data/spatial")
DEFAULT_OLD_ROOT = Path("data/evaluation/manuscript")
DEFAULT_PRODUCTION_ROOT = Path("data/evaluation/manuscript")
DEFAULT_REX_LABELS = Path("data/sources/ReXGroundingCT/MICCAI_challenge_dataset.json")
DEFAULT_REX_PACK = Path("data/packs/rexgroundingct")
DEFAULT_OUTPUT = Path("results/evaluation/mil-localization")


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return _jsonable(value.tolist())
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if isinstance(value, Path):
        return str(value)
    return value


def _atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.partial")
    temporary.write_text(
        json.dumps(_jsonable(value), indent=2, sort_keys=True, allow_nan=False) + "\n"
    )
    temporary.replace(path)


def _atomic_parquet(
    path: Path, rows: list[dict[str, Any]], metadata: dict[str, Any]
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pylist([_jsonable(row) for row in rows])
    table = table.replace_schema_metadata(
        {
            b"ctjepa_mil_localization": json.dumps(
                _jsonable(metadata), sort_keys=True
            ).encode()
        }
    )
    temporary = path.with_name(f".{path.name}.{os.getpid()}.partial")
    pq.write_table(table, temporary, compression="zstd", compression_level=6)
    temporary.replace(path)


def _atomic_npz(path: Path, **arrays: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.partial.npz")
    np.savez_compressed(temporary, **arrays)
    temporary.replace(path)


def _atomic_torch(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.partial")
    torch.save(value, temporary)
    temporary.replace(path)


def _pack_checkpoint(pack: EmbeddingPack) -> str:
    return str(pack.provenance.get("checkpoint_sha256", ""))


def _assert_pack(pack: EmbeddingPack, run: EvaluationRun, name: str) -> None:
    if _pack_checkpoint(pack) != run.checkpoint_sha256:
        raise RuntimeError(
            f"{name}: pack checkpoint {_pack_checkpoint(pack)} differs from run "
            f"{run.checkpoint_sha256}"
        )
    if pack.width != 768 or tuple(float(x) for x in pack.token_extent_mm) != (
        24.0,
        24.0,
        24.0,
    ):
        raise RuntimeError(f"{name}: expected production 768-D/24-mm token pack")


def _unit(sample_id: str, group_id: str, split: str) -> CohortUnit:
    return CohortUnit(sample_id, (sample_id,), group_id, group_id, split)


def _rex_validation(
    rows: Sequence[dict[str, Any]], labels: np.ndarray
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    groups = [str(row["patient_id"]) for row in rows]
    fold_of = deterministic_group_folds(
        groups, folds=5, salt="ctjepa-mil-localization-rex-validation-v1"
    )
    sample_folds = np.asarray([fold_of[group] for group in groups], dtype=np.int64)
    overall = labels.mean(axis=0)
    candidates = []
    for fold in range(5):
        validation = sample_folds == fold
        positives = labels[validation].sum(axis=0).astype(int)
        negatives = validation.sum() - positives
        divergence = float(np.mean(np.abs(labels[validation].mean(axis=0) - overall)))
        eligible = bool(np.all(positives >= 2) and np.all(negatives >= 2))
        candidates.append(
            {
                "fold": fold,
                "eligible": eligible,
                "scans": int(validation.sum()),
                "patients": len(
                    {groups[index] for index in np.flatnonzero(validation)}
                ),
                "positives": dict(zip(REX_CATEGORIES, positives.tolist())),
                "mean_absolute_prevalence_difference": divergence,
            }
        )
    eligible = [value for value in candidates if value["eligible"]]
    if not eligible:
        raise RuntimeError("no ReX grouped validation fold has two positives per class")
    selected = min(
        eligible,
        key=lambda value: (
            value["mean_absolute_prevalence_difference"],
            abs(value["scans"] - round(len(rows) / 5)),
            value["fold"],
        ),
    )
    validation = sample_folds == int(selected["fold"])
    return (
        ~validation,
        validation,
        {
            "method": (
                "five balanced stable-hash patient folds; among folds with >=2 observed "
                "positives and negatives for every category, select minimum training-pool "
                "prevalence divergence; held-out test labels are not consulted"
            ),
            "salt": "ctjepa-mil-localization-rex-validation-v1",
            "selected_fold": selected["fold"],
            "candidates": candidates,
        },
    )


def _read_rex_labels(path: Path) -> tuple[dict[str, Any], str]:
    if path.suffix.lower() != ".json":
        return _read_rex(path)
    payload = path.read_bytes()
    return json.loads(payload), hashlib.sha256(payload).hexdigest()


def _prepare_rex(args: argparse.Namespace, test_pack: EmbeddingPack):
    rex, rex_json_sha = _read_rex_labels(args.rex_labels)
    stage_rows = _source_rows(args.stage3_root)
    plan_rows = _plan_rows(args.spatial_plan)
    stage_by_name = {
        str(row["source_volume_name"]): row
        for row in stage_rows
        if row.get("dataset") == "ct_rate" and row.get("qc_status") == "included"
    }
    plan_by_id = {str(row["sample_id"]): row for row in plan_rows}
    frozen = pq.read_table(
        args.spatial_root / "rex_scans.parquet",
        columns=["sample_id", "patient_id"],
    ).to_pylist()
    test_ids = {str(row["sample_id"]) for row in frozen}
    test_patients = {str(row["patient_id"]) for row in frozen}
    joined: list[dict[str, Any]] = []
    for source_split in ("train", "val"):
        for annotation in rex[source_split]:
            stage = stage_by_name.get(str(annotation["name"]))
            if stage is None:
                continue
            plan = plan_by_id.get(str(stage["sample_id"]))
            if plan is None:
                continue
            present = {str(value) for value in annotation["categories"].values()}
            joined.append(
                {
                    "sample_id": str(stage["sample_id"]),
                    "patient_id": str(stage["patient_id_global"]),
                    "corrected_pretrain": bool(plan["corrected_pretrain"]),
                    "source_split": source_split,
                    "labels": np.asarray(
                        [float(name in present) for name in REX_CATEGORIES],
                        dtype=np.float64,
                    ),
                }
            )
    by_id = {row["sample_id"]: row for row in joined}
    if len(joined) != 3192 or set(test_pack.sample_ids) != test_ids:
        raise RuntimeError("ReX full join or frozen 950-scan test membership changed")
    candidates = [
        row
        for row in joined
        if row["corrected_pretrain"] and row["patient_id"] not in test_patients
    ]
    if (
        len(candidates) != 2242
        or len({row["patient_id"] for row in candidates}) != 2035
    ):
        raise RuntimeError("ReX probe-fit pool no longer reproduces 2,242/2,035")
    candidate_labels = np.stack([row["labels"] for row in candidates])
    train_mask, validation_mask, validation_contract = _rex_validation(
        candidates, candidate_labels
    )
    train_rows = [row for row, keep in zip(candidates, train_mask) if keep]
    validation_rows = [row for row, keep in zip(candidates, validation_mask) if keep]
    test_rows = [by_id[sample_id] for sample_id in test_pack.sample_ids]
    if any(row["corrected_pretrain"] for row in test_rows):
        raise RuntimeError("ReX test contains a pretraining-included scan")
    if {row["patient_id"] for row in train_rows + validation_rows} & test_patients:
        raise RuntimeError("ReX patient overlaps probe fit/validation and test")
    return {
        "label_names": REX_CATEGORIES,
        "display_names": REX_CATEGORY_NAMES,
        "train_units": tuple(
            _unit(r["sample_id"], r["patient_id"], "train") for r in train_rows
        ),
        "train_labels": np.stack([r["labels"] for r in train_rows]),
        "validation_units": tuple(
            _unit(r["sample_id"], r["patient_id"], "validation")
            for r in validation_rows
        ),
        "validation_labels": np.stack([r["labels"] for r in validation_rows]),
        "test_units": tuple(
            _unit(r["sample_id"], r["patient_id"], "test") for r in test_rows
        ),
        "test_labels": np.stack([r["labels"] for r in test_rows]),
        "validation_contract": validation_contract,
        "label_definition": (
            "scan/category is positive when >=1 ReX finding has that category; an "
            "unmentioned category is encoded 0 only as an explicit unlabeled-as-"
            "negative PU surrogate, not a verified clinical absence"
        ),
        "cohort": {
            "train_scans": len(train_rows),
            "train_patients": len({row["patient_id"] for row in train_rows}),
            "validation_scans": len(validation_rows),
            "validation_patients": len({row["patient_id"] for row in validation_rows}),
            "test_scans": len(test_rows),
            "test_patients": len(test_patients),
            "fit_test_patient_overlap": 0,
            "test_ssl_unseen": True,
            "test_annotation_scope": Counter(row["source_split"] for row in test_rows),
        },
        "source": {
            "rex_label_source": str(args.rex_labels),
            "rex_label_source_sha256": sha256_file(args.rex_labels),
            "rex_json_sha256": rex_json_sha,
            "spatial_plan": str(args.spatial_plan),
            "spatial_plan_sha256": sha256_file(args.spatial_plan),
        },
    }


def _prepare_atlas(args: argparse.Namespace, run: EvaluationRun, pack: EmbeddingPack):
    plan_rows = load_plan_rows(run.plan)
    labels = load_label_set("abdomen_atlas_lesion", plan_rows)
    if labels.names != ATLAS_CLASSES:
        raise RuntimeError(f"Atlas label order changed: {labels.names}")
    cases = pq.read_table(args.spatial_root / "atlas_cases.parquet").to_pylist()
    if set(pack.sample_ids) != {str(row["sample_id"]) for row in cases}:
        raise RuntimeError("Atlas pack and frozen 9,196-case foundation differ")
    fit = [row for row in cases if row["project_fixed_role"] == "probe_fit"]
    validation = [row for row in fit if int(row["outer_fold"]) == 0]
    train = [row for row in fit if int(row["outer_fold"]) != 0]
    test = [row for row in cases if bool(row["unseen_cv_eligible"])]
    if (len(fit), len(validation), len(test)) != (7333, 1450, 1863):
        raise RuntimeError("Atlas fit/validation/test counts changed")
    if any(not bool(row["corrected_pretrain"]) for row in fit):
        raise RuntimeError("Atlas probe-fit case was not included in pretraining")
    if any(bool(row["corrected_pretrain"]) for row in test):
        raise RuntimeError("Atlas test case was included in pretraining")

    def vector(row: Mapping[str, Any]) -> np.ndarray:
        return labels.vector(str(row["sample_id"]))

    return {
        "label_names": labels.names,
        "display_names": {name: name.replace("_", " ") for name in labels.names},
        "train_units": tuple(
            _unit(str(r["sample_id"]), str(r["study_group_id"]), "train") for r in train
        ),
        "train_labels": np.stack([vector(r) for r in train]),
        "validation_units": tuple(
            _unit(str(r["sample_id"]), str(r["study_group_id"]), "validation")
            for r in validation
        ),
        "validation_labels": np.stack([vector(r) for r in validation]),
        "test_units": tuple(
            _unit(str(r["sample_id"]), str(r["study_group_id"]), "test") for r in test
        ),
        "test_labels": np.stack([vector(r) for r in test]),
        "validation_contract": {
            "method": (
                "outer_fold == 0 within the 7,333 pretraining-included probe-fit "
                "cases; stable case/study grouping; test labels not consulted"
            ),
            "fold": 0,
            "fold_salt": "ctjepa-spatial-outer-fold-v1:atlas",
        },
        "label_definition": labels.definition,
        "cohort": {
            "train_cases": len(train),
            "validation_cases": len(validation),
            "test_cases": len(test),
            "fit_test_group_overlap": 0,
            "patient_id_note": "case/study groups; patient identifiers unavailable",
            "test_ssl_unseen": True,
            "test_includes_prior_roles": dict(
                Counter(str(r["project_fixed_role"]) for r in test)
            ),
        },
        "source": {
            "plan": str(run.plan),
            "plan_sha256": sha256_file(run.plan),
        },
    }


def _fit_head(
    pack: EmbeddingPack,
    prepared: Mapping[str, Any],
    args: argparse.Namespace,
) -> tuple[dict[str, Any], np.ndarray, dict[str, Any]]:
    candidates: dict[str, Any] = {}
    for learning_rate in args.learning_rate:
        config = ReadoutConfig(
            epochs=args.epochs,
            patience=args.patience,
            learning_rate=learning_rate,
            weight_decay=args.weight_decay,
            batch_units=args.batch_units,
            seed=args.seed,
        )
        state: dict[str, Any] = {}
        started = time.monotonic()
        validation_scores = run_readout(
            "attentive",
            pack,
            prepared["train_units"],
            prepared["train_labels"],
            prepared["validation_units"],
            config,
            validation_units=prepared["validation_units"],
            validation_labels=prepared["validation_labels"],
            fitted_state=state,
        )
        candidates[f"lr={learning_rate:g}"] = {
            "state": state,
            "validation_scores": validation_scores,
            "validation_macro_auprc": macro_average_precision(
                prepared["validation_labels"], validation_scores
            ),
            "wall_seconds": time.monotonic() - started,
            "config": config,
        }
        print(
            json.dumps(
                {
                    "candidate": f"lr={learning_rate:g}",
                    "validation_macro_auprc": candidates[f"lr={learning_rate:g}"][
                        "validation_macro_auprc"
                    ],
                },
                sort_keys=True,
            ),
            flush=True,
        )
    selected = max(
        sorted(candidates), key=lambda name: candidates[name]["validation_macro_auprc"]
    )
    value = candidates[selected]
    thresholds = f1_thresholds(
        prepared["validation_labels"], value["validation_scores"]
    )
    audit = {
        "criterion": "highest validation macro AUPRC",
        "selected": selected,
        "validation_macro_auprc": {
            name: candidate["validation_macro_auprc"]
            for name, candidate in candidates.items()
        },
        "candidate_wall_seconds": {
            name: candidate["wall_seconds"] for name, candidate in candidates.items()
        },
        "validation_f1_thresholds": thresholds.tolist(),
        "early_stopping": {
            "epochs_maximum": args.epochs,
            "patience": args.patience,
            "weight_decay": args.weight_decay,
            "batch_units": args.batch_units,
            "best_validation_loss": value["state"].get("best_validation_loss"),
        },
    }
    return value["state"], value["validation_scores"], audit


def _model(state: Mapping[str, Any], classes: int, device: torch.device):
    model = ClassifyThenAggregateMIL(int(state["width"]), classes).to(device)
    model.load_state_dict(state["state_dict"])
    model.eval()
    return model


def _maps(model, pack: EmbeddingPack, sample_id: str, device: torch.device):
    tokens = torch.from_numpy(np.asarray(pack.tokens(sample_id), dtype=np.float32)).to(
        device
    )
    valid = torch.ones((1, tokens.shape[0]), dtype=torch.bool, device=device)
    with torch.no_grad():
        logits, attention, instance = model(tokens[None], valid)
    weight = attention[0].float().cpu().numpy()
    local = instance[0].float().cpu().numpy()
    contribution = weight * local
    score = logits[0].float().cpu().numpy()
    if not np.allclose(score, contribution.sum(axis=0), atol=2e-5):
        raise RuntimeError(f"{sample_id}: token contributions do not reproduce logits")
    return (
        score.astype(np.float64),
        weight.astype(np.float64),
        contribution.astype(np.float64),
    )


def _prefixed(prefix: str, values: Mapping[str, Any]) -> dict[str, Any]:
    return {f"{prefix}_{name}": value for name, value in values.items()}


def _record_base(
    *,
    dataset: str,
    sample_id: str,
    group_id: str,
    class_name: str,
    class_display_name: str,
    class_index: int,
    target: float,
    score: float,
    threshold: float,
    annotation_scope: str,
    label_semantics: str,
) -> dict[str, Any]:
    known = bool(np.isfinite(target) and target in (0.0, 1.0))
    positive = bool(score >= threshold)
    if not known:
        outcome = "unknown"
        target_value = None
    else:
        target_value = int(target)
        outcome = {
            (1, True): "label_positive/predicted_positive",
            (1, False): "label_positive/predicted_negative",
            (0, True): "label_negative/predicted_positive",
            (0, False): "label_negative/predicted_negative",
        }[(target_value, positive)]
    return {
        "dataset": dataset,
        "sample_id": sample_id,
        "group_id": group_id,
        "class_name": class_name,
        "class_display_name": class_display_name,
        "class_index": class_index,
        "target_known": known,
        "target_value": target_value,
        "score_logit": float(score),
        "decision_threshold": float(threshold),
        "predicted_positive": positive,
        "prediction_outcome": outcome,
        "annotation_scope": annotation_scope,
        "label_semantics": label_semantics,
    }


def _primary(
    args: argparse.Namespace,
    run: EvaluationRun,
    dataset: str,
    fit_pack: EmbeddingPack,
    test_pack: EmbeddingPack,
    prepared: Mapping[str, Any],
    output: Path,
) -> dict[str, Any]:
    state, validation_scores, selection = _fit_head(fit_pack, prepared, args)
    thresholds = np.asarray(selection["validation_f1_thresholds"], dtype=np.float64)
    device = torch.device(
        args.device
        if args.device != "auto"
        else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    model = _model(state, len(prepared["label_names"]), device)
    test_units = prepared["test_units"]
    test_labels = prepared["test_labels"]
    test_scores = np.empty(test_labels.shape, dtype=np.float64)
    test_ids = [unit.sample_ids[0] for unit in test_units]
    groups = [unit.split_group_id for unit in test_units]
    if dataset == "rex":
        store: Any = RexRegionStore(args.spatial_root / "rex" / "cache_manifest.json")
    else:
        store = AtlasRegionStore(
            args.spatial_root / "atlas" / "cache_manifest.json",
            args.anatomy_root / "abdomen_atlas_mini",
            wanted_ids=test_ids,
        )
        store.anatomy.validate_provenance(
            run.checkpoint_sha256, test_pack.token_extent_mm
        )

    records: list[dict[str, Any]] = []
    maximum_geometry_difference = 0.0
    started = time.monotonic()
    for row_index, (unit, truth) in enumerate(zip(test_units, test_labels)):
        sample_id = unit.sample_ids[0]
        if dataset == "rex":
            grid = store.grid(sample_id)
            validate_pack_geometry(test_pack, sample_id, grid)
            maximum_geometry_difference = max(
                maximum_geometry_difference,
                float(
                    np.max(np.abs(test_pack.coords_mm(sample_id) - grid.coords_mm_xyz))
                ),
            )
            metadata = store.metadata(sample_id)
            annotation_scope = (
                "exhaustive_validation"
                if metadata["exhaustive_validation"]
                else "partial_annotation"
            )
        else:
            annotation_scope = "exhaustive_segmentation"
            if test_pack.length(sample_id) != len(store.anatomy.labels[sample_id]):
                raise RuntimeError(
                    f"{sample_id}: Atlas anatomy and pack lengths differ"
                )
        logits, attention, contribution = _maps(model, test_pack, sample_id, device)
        test_scores[row_index] = logits
        for column, class_name in enumerate(prepared["label_names"]):
            alternatives = np.delete(attention, column, axis=1)
            base = _record_base(
                dataset=dataset,
                sample_id=sample_id,
                group_id=unit.split_group_id,
                class_name=class_name,
                class_display_name=str(prepared["display_names"][class_name]),
                class_index=column,
                target=float(truth[column]),
                score=float(logits[column]),
                threshold=float(thresholds[column]),
                annotation_scope=annotation_scope,
                label_semantics=(
                    "observed-positive versus unmentioned/unlabeled PU surrogate"
                    if dataset == "rex"
                    else "exhaustive lesion presence/absence"
                ),
            )
            organ, organ_semantics = store.organ_region(sample_id, class_name)
            organ_metrics = localization_metrics(
                attention[:, column],
                contribution[:, column],
                organ,
                alternative_attention=alternatives,
            )
            base.update(
                {
                    "organ_region_name": organ.name,
                    "organ_region_semantics": organ_semantics,
                    "organ_region_available": bool(organ_metrics["region_evaluable"]),
                    **_prefixed("organ", organ_metrics),
                }
            )
            if truth[column] == 1:
                lesion = store.lesion_region(sample_id, class_name)
                lesion_metrics = localization_metrics(
                    attention[:, column],
                    contribution[:, column],
                    lesion,
                    alternative_attention=alternatives,
                )
                attributes = store.lesion_attributes(sample_id, class_name)
                base.update(
                    {
                        "lesion_region_name": lesion.name,
                        "lesion_region_available": bool(
                            lesion_metrics["region_evaluable"]
                        ),
                        "lesion_token_unrepresented": not bool(
                            lesion_metrics["region_evaluable"]
                        ),
                        **attributes,
                        **_prefixed("lesion", lesion_metrics),
                    }
                )
            else:
                base.update(
                    {
                        "lesion_region_name": None,
                        "lesion_region_available": False,
                        "lesion_attention_mass": None,
                        "lesion_token_unrepresented": False,
                        "annotated_entity_count": 0,
                        "token_represented_entity_count": 0,
                        "largest_entity_diameter_mm": None,
                    }
                )
            records.append(base)
        if (row_index + 1) % 100 == 0:
            print(
                json.dumps(
                    {
                        "dataset": dataset,
                        "localized_scans": row_index + 1,
                        "total": len(test_units),
                    }
                ),
                flush=True,
            )

    classification = patient_bootstrap_metrics(
        test_labels,
        test_scores,
        groups,
        prepared["label_names"],
        replicates=args.bootstrap,
        seed=args.seed,
    )
    localization = summarize_localization_records(
        records, bootstrap_replicates=args.bootstrap, seed=args.seed
    )
    membership = {
        split: [unit.sample_ids[0] for unit in prepared[f"{split}_units"]]
        for split in ("train", "validation", "test")
    }
    head_path = output / "head.pt"
    prediction_path = output / "predictions.npz"
    records_path = output / "localization-records.parquet"
    _atomic_torch(
        head_path,
        {
            **state,
            "format": "ctjepa-mil-localization-head-v1",
            "architecture": "ClassifyThenAggregateMIL",
            "dataset": dataset,
            "task": f"{dataset}_scan_findings",
            "label_names": list(prepared["label_names"]),
            "label_definition": prepared["label_definition"],
            "run": run.name,
            "checkpoint_sha256": run.checkpoint_sha256,
            "selection": selection,
            "validation_contract": prepared["validation_contract"],
            "membership": membership,
            "membership_sha256": canonical_json_sha256(membership),
        },
    )
    _atomic_npz(
        prediction_path,
        scores=test_scores,
        labels=test_labels,
        sample_ids=np.asarray(test_ids),
        group_ids=np.asarray(groups),
        label_names=np.asarray(prepared["label_names"]),
        validation_scores=validation_scores,
        validation_labels=prepared["validation_labels"],
        thresholds=thresholds,
    )
    _atomic_parquet(
        records_path,
        records,
        {
            "format": "ctjepa-mil-localization-records-v1",
            "dataset": dataset,
            "checkpoint_sha256": run.checkpoint_sha256,
            "membership_sha256": canonical_json_sha256(membership),
        },
    )
    report = {
        "format": "ctjepa-mil-localization-report-v1",
        "run": run.name,
        "checkpoint_sha256": run.checkpoint_sha256,
        "dataset": dataset,
        "mode": "fit_on_pretraining_included_validate_internal_test_ssl_unseen",
        "label_names": list(prepared["label_names"]),
        "label_definition": prepared["label_definition"],
        "cohort": prepared["cohort"],
        "validation_contract": prepared["validation_contract"],
        "selection": selection,
        "classification": classification,
        "classification_interpretation": (
            "observed-category ranking under positive-unlabeled labels; specificity and "
            "false-positive language are not clinically valid"
            if dataset == "rex"
            else "scan-level exhaustive lesion presence/absence classification"
        ),
        "localization": localization,
        "localization_records": {
            "rows": len(records),
            "lesion_evaluable": sum(
                bool(row.get("lesion_region_available")) for row in records
            ),
            "lesion_token_unrepresented": sum(
                bool(row.get("lesion_token_unrepresented")) for row in records
            ),
            "organ_evaluable": sum(
                bool(row.get("organ_region_available")) for row in records
            ),
        },
        "geometry": {
            "token_extent_mm_xyz": test_pack.token_extent_mm.tolist(),
            "production_token_coordinates_exact": True,
            "maximum_coordinate_difference_mm": maximum_geometry_difference,
        },
        "sources": {
            **prepared["source"],
            "fit_pack": str(fit_pack.root),
            "test_pack": str(test_pack.root),
            "pack_checkpoint_sha256": _pack_checkpoint(test_pack),
            "spatial_manifest": str(args.spatial_root / "manifest.json"),
            "spatial_manifest_sha256": sha256_file(args.spatial_root / "manifest.json"),
        },
        "artifacts": {
            "head": str(head_path),
            "predictions": str(prediction_path),
            "localization_records": str(records_path),
        },
        "artifact_sha256": {
            "head": sha256_file(head_path),
            "predictions": sha256_file(prediction_path),
            "localization_records": sha256_file(records_path),
        },
        "runtime": {
            "device": str(device),
            "localization_wall_seconds": time.monotonic() - started,
        },
        "metric_contract": _metric_contract(),
    }
    return report


def _metric_contract() -> dict[str, Any]:
    return {
        "unit": "retained non-empty 24 mm production token",
        "ground_truth_class_map": "union of all entities in the scan/category",
        "attention": "class-specific softmax over tokens; sums to one per scan/class",
        "contribution": "attention multiplied by signed instance logit; sums to scan logit",
        "primary_metrics": {
            "attention_mass_excess": "region attention mass minus its uniform token-area expectation",
            "average_precision_lift": "threshold-free token ranking AP minus region token prevalence",
            "topk_hit_minus_chance": "fixed-budget pointing hit minus exact hypergeometric chance",
            "entity_hit_fraction_at_k": "fraction of separate annotated entities hit by top-k tokens",
            "deletion_delta_logit": "full logit minus logit after region-token removal and attention renormalization",
            "region_only_minus_full_logit": "region-only renormalized logit minus full logit",
            "class_specific_attention_mass_delta": "target-head region mass minus mean wrong-head mass in the same scan",
        },
        "uncertainty": "95% percentile bootstrap clustered by patient, or case/study where patient IDs are unavailable",
        "not_reported_as_primary": (
            "Dice/IoU: the map is a token attention/evidence distribution rather than "
            "a segmentation, and binarizing it would add an arbitrary test-sensitive threshold"
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=("rex", "atlas"))
    parser.add_argument("--run", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--spatial-root", type=Path, default=DEFAULT_SPATIAL)
    parser.add_argument("--stage3-root", type=Path, default=DEFAULT_STAGE3)
    parser.add_argument("--spatial-plan", type=Path, default=SPATIAL_PLAN)
    parser.add_argument("--rex-labels", type=Path, default=DEFAULT_REX_LABELS)
    parser.add_argument("--rex-pack", type=Path, default=DEFAULT_REX_PACK)
    parser.add_argument(
        "--old-pack-root", type=Path, default=DEFAULT_OLD_ROOT / "packs"
    )
    parser.add_argument(
        "--production-pack-root", type=Path, default=DEFAULT_PRODUCTION_ROOT / "packs"
    )
    parser.add_argument(
        "--anatomy-root", type=Path, default=DEFAULT_OLD_ROOT / "token-labels"
    )
    parser.add_argument("--head", type=Path)
    parser.add_argument("--predictions", type=Path)
    parser.add_argument("--learning-rate", type=float, nargs="+", default=[1e-3, 3e-3])
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--batch-units", type=int, default=16)
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=20260803)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    if args.bootstrap < 20:
        raise SystemExit("--bootstrap must be at least 20")
    run = EvaluationRun.resolve(args.run)
    output = args.output_root / args.dataset
    output.mkdir(parents=True, exist_ok=True)
    if args.dataset == "rex":
        fit_pack = EmbeddingPack(args.old_pack_root / "ct_rate")
        test_pack = EmbeddingPack(args.rex_pack)
        _assert_pack(fit_pack, run, "ReX fit")
        _assert_pack(test_pack, run, "ReX test")
        prepared = _prepare_rex(args, test_pack)
        report = _primary(args, run, "rex", fit_pack, test_pack, prepared, output)
    elif args.dataset == "atlas":
        pack = EmbeddingPack(args.production_pack_root / "abdomen_atlas_mini")
        _assert_pack(pack, run, "Atlas")
        prepared = _prepare_atlas(args, run, pack)
        report = _primary(args, run, "atlas", pack, pack, prepared, output)
    report_path = output / "report.json"
    _atomic_json(report_path, report)
    print(report_path)


if __name__ == "__main__":
    main()
