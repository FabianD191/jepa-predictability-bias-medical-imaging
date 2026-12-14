#!/usr/bin/env python3
"""Freeze the shared AbdomenAtlas/ReX Phase-1 cohorts and grouped folds."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tarfile
from collections import Counter
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
from ctjepa.evaluation.protocols import build_cohort
from ctjepa.evaluation.spatial_foundation import (
    FOLD_SALT,
    SPATIAL_CACHE_FORMAT,
    body_margin_crop,
    deterministic_group_folds,
    sha256_file,
)

DEFAULT_STAGE3 = Path("data/canonical")
DEFAULT_PLAN = Path("data/sampling-metadata.parquet")
DEFAULT_REX = Path("data/sources/ReXGroundingCT")
DEFAULT_OUTPUT = Path("data/spatial")
REX_JSON = "ReXGroundingCT/MICCAI_challenge_dataset.json"
REX_MASK_PREFIX = "ReXGroundingCT/segmentations/"
EXPECTED_REX = {
    "train_scans": 909,
    "val_scans": 41,
    "scans": 950,
    "patients": 870,
    "findings": 2481,
    "json_declared_entities": 4890,
    "selected_patient_pretrain_rows": 0,
}


def _atomic_json(path: Path, value: Any) -> None:
    temporary = path.with_name(f".{path.name}.{os.getpid()}.partial")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def _write_table(
    path: Path, rows: list[dict[str, Any]], metadata: dict[str, Any]
) -> None:
    table = pa.Table.from_pylist(rows)
    table = table.replace_schema_metadata(
        {b"ctjepa_spatial_manifest": json.dumps(metadata, sort_keys=True).encode()}
    )
    temporary = path.with_name(f".{path.name}.{os.getpid()}.partial")
    pq.write_table(table, temporary, compression="zstd")
    temporary.replace(path)


def _read_rex(archive: Path) -> tuple[dict[str, Any], str]:
    if archive.is_dir():
        payload = (archive / "MICCAI_challenge_dataset.json").read_bytes()
        return json.loads(payload), hashlib.sha256(payload).hexdigest()
    with tarfile.open(archive, mode="r:*") as handle:
        member = handle.extractfile(REX_JSON)
        if member is None:
            raise FileNotFoundError(REX_JSON)
        payload = member.read()
    return json.loads(payload), hashlib.sha256(payload).hexdigest()


def _table_rows(path: Path, columns: list[str]) -> list[dict[str, Any]]:
    schema = pq.read_schema(path)
    return pq.read_table(
        path, columns=[name for name in columns if name in schema.names]
    ).to_pylist()


def _plan_rows(plan: Path) -> list[dict[str, Any]]:
    fields = [
        "sample_id",
        "dataset",
        "patient_id_global",
        "scan_id",
        "reconstruction_id",
        "ssl_split",
        "split_group_id",
        "publisher_split",
        "source_split",
        "corrected_pretrain",
        "source_array_shape_zyx",
        "source_body_bbox_zyx_exclusive",
        "source_spacing_xyz",
    ]
    return _table_rows(plan, fields)


def _source_rows(stage3: Path) -> list[dict[str, Any]]:
    fields = [
        "sample_id",
        "dataset",
        "source_volume_name",
        "patient_id_global",
        "patient_id_native",
        "scan_id",
        "reconstruction_id",
        "split_group_id",
        "ssl_split",
        "publisher_split",
        "source_split",
        "qc_status",
        "source_path",
        "original_shape",
        "original_spacing_xyz",
        "original_orientation",
        "array_shape_zyx",
        "canonical_shape_xyz",
        "canonical_spacing_xyz",
        "canonical_orientation",
        "body_bbox_zyx_exclusive",
        "annotation_schema_id",
        "has_seg_mask",
        "annotation_member_key",
        "annotation_shard_path",
        "annotation_array_axis_order",
        "annotation_canonical_grid_matches_image",
        "atlas_iid_split",
        "atlas_ood_split",
        "split_group_kind",
    ]
    return _table_rows(stage3 / "manifest.parquet", fields)


def _head_roles(plan_rows: list[dict[str, Any]]) -> dict[str, str]:
    cohort = build_cohort(plan_rows, "ct_rate", "official", "volume")
    role = {
        "train": "probe_fit",
        "validation": "probe_selection",
        "test": "heldout_test",
    }
    return {
        sample: role[unit.split] for unit in cohort.units for sample in unit.sample_ids
    }


def _build_rex(
    rex: dict[str, Any],
    stage_rows: list[dict[str, Any]],
    plan_rows: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    stage_by_name = {
        row["source_volume_name"]: row
        for row in stage_rows
        if row.get("dataset") == "ct_rate" and row.get("qc_status") == "included"
    }
    plan_by_id = {row["sample_id"]: row for row in plan_rows}
    roles = _head_roles(plan_rows)
    selected: list[tuple[str, dict[str, Any], dict[str, Any], dict[str, Any]]] = []
    for source_split in ("train", "val"):
        for annotation in rex[source_split]:
            stage = stage_by_name.get(annotation["name"])
            if stage is None:
                continue
            plan = plan_by_id.get(stage["sample_id"])
            if plan is not None and not bool(plan["corrected_pretrain"]):
                selected.append((source_split, annotation, stage, plan))
    folds = deterministic_group_folds(
        (stage["patient_id_global"] for _, _, stage, _ in selected), folds=5
    )
    selected_patients = {stage["patient_id_global"] for _, _, stage, _ in selected}
    patient_pretraining = [
        row
        for row in plan_rows
        if row.get("patient_id_global") in selected_patients
        and bool(row.get("corrected_pretrain"))
    ]
    scans: list[dict[str, Any]] = []
    findings: list[dict[str, Any]] = []
    for source_split, annotation, stage, plan in sorted(
        selected, key=lambda item: item[2]["sample_id"]
    ):
        protocol = (
            "exhaustive_radiologist"
            if source_split == "val"
            else "partial_representative_max3"
        )
        crop = body_margin_crop(
            plan["source_array_shape_zyx"], plan["source_body_bbox_zyx_exclusive"]
        )
        finding_indices = sorted(int(value) for value in annotation["findings"])
        scan = {
            "sample_id": stage["sample_id"],
            "source_volume_name": annotation["name"],
            "patient_id": stage["patient_id_global"],
            "patient_id_native": stage["patient_id_native"],
            "scan_id": stage["scan_id"],
            "reconstruction_id": stage["reconstruction_id"],
            "rex_source_split": source_split,
            "annotation_scope": protocol,
            "rex_annotation_protocol": annotation.get("protocol"),
            "exhaustive_validation": source_split == "val",
            "ct_rate_head_role": roles[stage["sample_id"]],
            "outer_fold": folds[stage["patient_id_global"]],
            "publisher_split": stage.get("publisher_split"),
            "source_split": stage.get("source_split"),
            "ssl_split": stage.get("ssl_split"),
            "corrected_pretrain": bool(plan["corrected_pretrain"]),
            "source_mask_member": REX_MASK_PREFIX + annotation["name"],
            "source_ct_workspace_path": stage["source_path"],
            "json_spatial_shape_hwd": [int(v) for v in annotation["shape"]],
            "source_original_shape_xyz": [int(v) for v in stage["original_shape"]],
            "source_original_spacing_xyz": [
                float(v) for v in stage["original_spacing_xyz"]
            ],
            "source_original_orientation": stage["original_orientation"],
            "canonical_shape_zyx": [int(v) for v in stage["array_shape_zyx"]],
            "canonical_shape_xyz": [int(v) for v in stage["canonical_shape_xyz"]],
            "canonical_spacing_xyz": [float(v) for v in stage["canonical_spacing_xyz"]],
            "canonical_orientation": stage["canonical_orientation"],
            "body_bbox_zyx_exclusive": [
                int(v) for v in stage["body_bbox_zyx_exclusive"]
            ],
            "stage4_crop_bbox_zyx_exclusive": list(crop),
            "stage4_crop_shape_zyx": [crop[i + 3] - crop[i] for i in range(3)],
            "anatomy_schema_id": stage["annotation_schema_id"],
            "has_totalsegmentator_anatomy": bool(stage["has_seg_mask"]),
            "anatomy_member_key": stage["annotation_member_key"],
            "anatomy_shard_path": stage["annotation_shard_path"],
            "finding_count": len(finding_indices),
            "expected_entity_count": int(
                sum(int(annotation["entity_counts"][str(i)]) for i in finding_indices)
            ),
            "expected_annotated_pixels": int(
                sum(int(annotation["pixels"][str(i)]) for i in finding_indices)
            ),
        }
        scans.append(scan)
        for index in finding_indices:
            key = str(index)
            findings.append(
                {
                    "finding_id": f"rex:{stage['sample_id']}:f{index:03d}",
                    "sample_id": stage["sample_id"],
                    "patient_id": stage["patient_id_global"],
                    "outer_fold": folds[stage["patient_id_global"]],
                    "rex_source_split": source_split,
                    "annotation_scope": protocol,
                    "exhaustive_validation": source_split == "val",
                    "finding_index": index,
                    "finding_text": annotation["findings"][key],
                    "category": annotation["categories"][key],
                    "expected_entity_count": int(annotation["entity_counts"][key]),
                    "expected_pixel_count": int(annotation["pixels"][key]),
                    "source_mask_member": REX_MASK_PREFIX + annotation["name"],
                }
            )
    actual = {
        "train_scans": sum(row["rex_source_split"] == "train" for row in scans),
        "val_scans": sum(row["rex_source_split"] == "val" for row in scans),
        "scans": len(scans),
        "patients": len({row["patient_id"] for row in scans}),
        "findings": len(findings),
        "json_declared_entities": sum(row["expected_entity_count"] for row in findings),
        "selected_patient_pretrain_rows": len(patient_pretraining),
    }
    if actual != EXPECTED_REX:
        raise RuntimeError(f"ReX cohort changed: {actual} != {EXPECTED_REX}")
    actual["entity_count_semantics"] = (
        "sum of JSON entity_counts; source mask unique-value counts are audited during integration"
    )
    if Counter(row["ct_rate_head_role"] for row in scans) != Counter(
        {"probe_fit": 497, "probe_selection": 39, "heldout_test": 414}
    ):
        raise RuntimeError("ReX CT-RATE head roles no longer reproduce 497/39/414")
    if any(not row["has_totalsegmentator_anatomy"] for row in scans):
        raise RuntimeError("selected ReX scan lacks CT-RATE TotalSegmentator anatomy")
    if (
        len(
            {row["patient_id"] for row in scans if row["rex_source_split"] == "train"}
            & {row["patient_id"] for row in scans if row["rex_source_split"] == "val"}
        )
        != 1
    ):
        raise RuntimeError("expected exactly one patient across ReX train/validation")
    return scans, findings, actual


def _build_atlas(
    stage_rows: list[dict[str, Any]], plan_rows: list[dict[str, Any]]
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    stage_by_id = {
        row["sample_id"]: row
        for row in stage_rows
        if row.get("dataset") == "abdomen_atlas_mini"
        and row.get("qc_status") == "included"
    }
    selected = [
        row
        for row in plan_rows
        if row.get("dataset") == "abdomen_atlas_mini"
        and row["sample_id"] in stage_by_id
    ]
    all_folds = deterministic_group_folds(
        (row["split_group_id"] for row in selected), folds=5, salt=FOLD_SALT + ":atlas"
    )
    unseen = [row for row in selected if not bool(row["corrected_pretrain"])]
    unseen_folds = deterministic_group_folds(
        (row["split_group_id"] for row in unseen),
        folds=5,
        salt=FOLD_SALT + ":atlas-unseen",
    )
    rows: list[dict[str, Any]] = []
    for plan in sorted(selected, key=lambda row: row["sample_id"]):
        stage = stage_by_id[plan["sample_id"]]
        crop = body_margin_crop(
            plan["source_array_shape_zyx"], plan["source_body_bbox_zyx_exclusive"]
        )
        rows.append(
            {
                "sample_id": plan["sample_id"],
                "case_id": stage["scan_id"],
                "study_group_id": plan["split_group_id"],
                "grouping_unit": "case/study surrogate; patient IDs unavailable",
                "patient_id_available": False,
                "outer_fold": all_folds[plan["split_group_id"]],
                "unseen_cv_eligible": not bool(plan["corrected_pretrain"]),
                "unseen_outer_fold": unseen_folds.get(plan["split_group_id"]),
                "project_fixed_role": {
                    "train": "probe_fit",
                    "val": "probe_selection",
                    "test": "heldout_test",
                }[plan["ssl_split"]],
                "ssl_split": plan["ssl_split"],
                "corrected_pretrain": bool(plan["corrected_pretrain"]),
                "atlas_iid_split": stage.get("atlas_iid_split"),
                "atlas_ood_split": stage.get("atlas_ood_split"),
                "canonical_shape_zyx": [int(v) for v in stage["array_shape_zyx"]],
                "canonical_spacing_xyz": [
                    float(v) for v in stage["canonical_spacing_xyz"]
                ],
                "body_bbox_zyx_exclusive": [
                    int(v) for v in stage["body_bbox_zyx_exclusive"]
                ],
                "stage4_crop_bbox_zyx_exclusive": list(crop),
                "stage4_crop_shape_zyx": [crop[i + 3] - crop[i] for i in range(3)],
                "annotation_schema_id": stage["annotation_schema_id"],
                "has_seg_mask": bool(stage["has_seg_mask"]),
            }
        )
    if len(rows) != 9196 or len({row["study_group_id"] for row in rows}) != len(rows):
        raise RuntimeError(
            "Atlas included-case cohort no longer reproduces 9,196 unique cases"
        )
    if any(not row["has_seg_mask"] for row in rows):
        raise RuntimeError("included Atlas case lacks segmentation")
    audit = {
        "cases": len(rows),
        "unseen_cases": sum(row["unseen_cv_eligible"] for row in rows),
        "project_fixed_roles": dict(Counter(row["project_fixed_role"] for row in rows)),
        "outer_fold_cases": dict(Counter(row["outer_fold"] for row in rows)),
        "unseen_outer_fold_cases": dict(
            Counter(
                row["unseen_outer_fold"] for row in rows if row["unseen_cv_eligible"]
            )
        ),
        "patient_id_note": "AbdomenAtlas exposes case/study IDs but no patient IDs",
    }
    return rows, audit


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage3-root", type=Path, default=DEFAULT_STAGE3)
    parser.add_argument("--plan", type=Path, default=DEFAULT_PLAN)
    parser.add_argument("--rex-archive", "--rex-root", type=Path, default=DEFAULT_REX)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    args.output_root.mkdir(parents=True, exist_ok=True)
    rex, rex_json_sha = _read_rex(args.rex_archive)
    stage_rows = _source_rows(args.stage3_root)
    plan_rows = _plan_rows(args.plan)
    rex_scans, rex_findings, rex_audit = _build_rex(rex, stage_rows, plan_rows)
    atlas, atlas_audit = _build_atlas(stage_rows, plan_rows)
    source = {
        "stage3_manifest": str((args.stage3_root / "manifest.parquet").resolve()),
        "stage3_manifest_sha256": sha256_file(args.stage3_root / "manifest.parquet"),
        "stage4_plan": str(args.plan.resolve()),
        "stage4_plan_sha256": sha256_file(args.plan),
        "rex_archive": str(args.rex_archive.resolve()),
        "rex_archive_sha256": rex_json_sha
        if args.rex_archive.is_dir()
        else sha256_file(args.rex_archive),
        "rex_json_member": REX_JSON,
        "rex_json_sha256": rex_json_sha,
    }
    common = {
        "format": SPATIAL_CACHE_FORMAT,
        "phase": "Phase 1 / WP-1.1",
        "folds": 5,
        "fold_salt": FOLD_SALT,
        "source": source,
    }
    paths = {
        "rex_scans": args.output_root / "rex_scans.parquet",
        "rex_findings": args.output_root / "rex_findings.parquet",
        "atlas_cases": args.output_root / "atlas_cases.parquet",
    }
    _write_table(paths["rex_scans"], rex_scans, {**common, "table": "rex_scans"})
    _write_table(
        paths["rex_findings"], rex_findings, {**common, "table": "rex_findings"}
    )
    _write_table(paths["atlas_cases"], atlas, {**common, "table": "atlas_cases"})
    hashes = {name: sha256_file(path) for name, path in paths.items()}
    report = {
        **common,
        "status": "passed",
        "output_root": str(args.output_root.resolve()),
        "tables": {
            name: {"path": str(path.resolve()), "sha256": hashes[name]}
            for name, path in paths.items()
        },
        "rex": rex_audit,
        "atlas": atlas_audit,
    }
    _atomic_json(args.output_root / "manifest.json", report)
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
