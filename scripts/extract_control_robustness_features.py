#!/usr/bin/env python3
"""Cache teacher and student full-context features for pathology plus controls."""

from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from ctjepa.data.gpu_transforms import stack_prepared_channels
from ctjepa.evaluation.e2_spatial import shift_mask
from ctjepa.evaluation.e3_replay import replay_preprocessing, stable_seed, token_counts
from ctjepa.evaluation.masked_audit import cache_teacher
from ctjepa.evaluation.spatial_foundation import (
    rle_decode,
    rle_decode_labels,
    sha256_file,
)

from scripts.exposure_replay import (
    FOUNDATION,
    LOBE_LABELS,
    STAGE3,
    STAGE4,
    _atlas_supports,
    _read_stage4,
    _rows,
    _stage4_lookup,
)
from scripts.replay_helpers import CHECKPOINT, _load_model

CONTROLS = Path("results/evaluation/control_robustness/controls.parquet")
OUTPUT = Path("data/controls/features")
PHASE4_CONTRACT = Path("results/evaluation/phase4/analysis_contract.json")
CONTROL_CONTRACT = Path("results/evaluation/control_robustness/analysis_contract.json")


def _atomic_table(
    path: Path, rows: list[dict[str, Any]], metadata: dict[str, Any]
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pylist(rows).replace_schema_metadata(
        {
            b"ctjepa_control_robustness_features": json.dumps(
                metadata, sort_keys=True
            ).encode()
        }
    )
    temporary = path.with_name(f".{path.name}.{os.getpid()}.partial")
    pq.write_table(table, temporary, compression="zstd", compression_level=6)
    temporary.replace(path)


def _regions_for_scan(
    dataset: str,
    scan: dict[str, Any],
    entities: list[dict[str, Any]],
    controls_by_entity: dict[str, list[dict[str, Any]]],
    atlas_supports: dict[str, dict[str, np.ndarray]],
) -> tuple[list[dict[str, Any]], np.ndarray, np.ndarray]:
    shape = tuple(int(value) for value in scan["stage4_crop_shape_zyx"])
    if dataset == "atlas":
        support_map = atlas_supports.get(scan["sample_id"], {})
    else:
        anatomy = rle_decode_labels(
            scan["anatomy_crop_rle_starts_i64"],
            scan["anatomy_crop_rle_lengths_i64"],
            scan["anatomy_crop_rle_values_u8"],
            shape,
        )
        support_map = {str(label): anatomy == label for label in LOBE_LABELS}
    records: list[dict[str, Any]] = []
    masks: list[np.ndarray] = []
    support_names: list[str] = []
    for entity in sorted(entities, key=lambda row: row["entity_id"]):
        controls = controls_by_entity.get(str(entity["entity_id"]), [])
        if len(controls) < 2:
            continue
        positive = rle_decode(
            entity["crop_rle_starts_i64"], entity["crop_rle_lengths_i64"], shape
        )
        first = controls[0]
        if dataset == "atlas":
            support_name = str(entity["lesion_class"])
        else:
            support_name = str(entity["dominant_lobe_label"])
        base = {
            "dataset": dataset,
            "shard_id": int(first["shard_id"]),
            "sample_id": entity["sample_id"],
            "entity_id": entity["entity_id"],
            "pair_id": first["pair_id"],
            "group_id": first["group_id"],
            "outer_fold": int(first["outer_fold"]),
            "category": first["category"],
            "annotation_scope": first["annotation_scope"],
            "support_name": support_name,
        }
        records.append(
            {
                **base,
                "region_kind": "pathology",
                "control_index": -1,
                "control_label": "pathology",
                "normal_semantics": None,
            }
        )
        masks.append(positive)
        support_names.append(support_name)
        for control in sorted(controls, key=lambda row: int(row["control_index"])):
            shifted = shift_mask(positive, control["voxel_shift_zyx"])
            if int(shifted.sum()) != int(positive.sum()):
                raise RuntimeError(
                    f"{entity['entity_id']}: alternate control lost voxels"
                )
            records.append(
                {
                    **base,
                    "region_kind": "normal_control",
                    "control_index": int(control["control_index"]),
                    "control_label": control["control_label"],
                    "normal_semantics": control["normal_semantics"],
                }
            )
            masks.append(shifted)
            support_names.append(support_name)
    support_unique = sorted({name for name in support_names if name in support_map})
    support_index = {name: index for index, name in enumerate(support_unique)}
    for record in records:
        record["support_index"] = support_index.get(record["support_name"], -1)
    regions = np.stack(masks) if masks else np.zeros((0, *shape), dtype=bool)
    supports = (
        np.stack([support_map[name] for name in support_unique])
        if support_unique
        else np.zeros((0, *shape), dtype=bool)
    )
    return records, regions, supports


def run(args: argparse.Namespace) -> None:
    output = (
        args.output_root / args.dataset / "parts" / f"part-{args.shard_id:04d}.parquet"
    )
    if output.is_file():
        print(json.dumps({"status": "already_complete", "path": str(output)}))
        return
    contract = json.loads(args.phase4_contract.read_text())
    if contract.get("status") != "frozen_before_e4_model_outputs":
        raise RuntimeError("the original frozen E4 contract is required")
    if sha256_file(args.checkpoint) != contract["checkpoint"]["sha256"]:
        raise RuntimeError("production checkpoint differs from the frozen E4 binding")
    control_contract = json.loads(args.control_contract.read_text())
    if (
        control_contract.get("status")
        != "frozen_before_control_features_and_downstream_results"
    ):
        raise RuntimeError(
            "the control-robustness contract must be frozen before extraction"
        )
    if control_contract["checkpoint"]["sha256"] != contract["checkpoint"]["sha256"]:
        raise RuntimeError(
            "control contract checkpoint differs from the original E4 contract"
        )
    manifest = json.loads(
        (args.foundation_root / args.dataset / "cache_manifest.json").read_text()
    )
    if not 0 <= args.shard_id < len(manifest["files"]["scans"]):
        raise ValueError("shard outside frozen foundation")
    if sha256_file(args.controls) != control_contract["bindings"]["controls_sha256"]:
        raise RuntimeError("consolidated controls differ from the frozen contract")
    controls = [
        row
        for row in pq.read_table(args.controls).to_pylist()
        if row["dataset"] == args.dataset and int(row["shard_id"]) == args.shard_id
    ]
    controls_by_entity: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in controls:
        controls_by_entity[str(row["entity_id"])].append(row)
    controls_by_entity = {
        entity: values
        for entity, values in controls_by_entity.items()
        if len(values) >= 2
    }
    scans = _rows(
        manifest,
        "scans",
        args.shard_id,
        local_dataset_root=args.foundation_root / args.dataset,
    )
    if args.dataset == "atlas":
        scans = [row for row in scans if row["unseen_cv_eligible"]]
    all_entities = _rows(
        manifest,
        "entities",
        args.shard_id,
        local_dataset_root=args.foundation_root / args.dataset,
    )
    entities = [
        row for row in all_entities if str(row["entity_id"]) in controls_by_entity
    ]
    by_scan = {str(scan["sample_id"]): [] for scan in scans}
    for entity in entities:
        by_scan[str(entity["sample_id"])].append(entity)
    atlas_supports = (
        _atlas_supports(scans, entities, args.stage3_root)
        if args.dataset == "atlas"
        else {}
    )
    lookup = _stage4_lookup(args.stage4_root)
    device = torch.device("cuda")
    model, resolved = _load_model(args.checkpoint, device)
    output_rows: list[dict[str, Any]] = []
    for scan in scans:
        local = by_scan[str(scan["sample_id"])]
        if not local:
            continue
        image_np, body_np, _ = _read_stage4(
            lookup[str(scan["sample_id"])], args.stage4_root
        )
        records, regions, supports = _regions_for_scan(
            args.dataset, scan, local, controls_by_entity, atlas_supports
        )
        replay = replay_preprocessing(
            torch.as_tensor(image_np, device=device),
            torch.as_tensor(body_np, device=device),
            torch.as_tensor(regions, device=device),
            torch.as_tensor(supports, device=device),
            seed=stable_seed(
                "ctjepa-e3c-crop-v1", args.dataset + ":" + str(scan["sample_id"])
            ),
            include_intensity=True,
        )
        keep_flat = torch.nonzero(replay.prepared.keep, as_tuple=False).flatten()
        counts = token_counts(replay.regions)[:, keep_flat]
        coords = replay.prepared.grid_coordinates_zyx[replay.prepared.keep].to(
            torch.float32
        )
        with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            teacher = cache_teacher(model, [replay.prepared])
            channels = stack_prepared_channels([replay.prepared])
            patches = model.student.embed([replay.prepared], channels)
            student = model.student.encode(patches).to(torch.float32)
        teacher_features = teacher.features.to(torch.float32)
        for index, record in enumerate(records):
            weights = counts[index].to(torch.float32)
            represented = int(weights.sum())
            if represented == 0:
                continue
            teacher_pooled = (teacher_features * weights[:, None]).sum(
                dim=0
            ) / weights.sum()
            student_pooled = (student * weights[:, None]).sum(dim=0) / weights.sum()
            position = (coords * weights[:, None]).sum(dim=0) / weights.sum()
            output_rows.append(
                {
                    **{
                        key: value
                        for key, value in record.items()
                        if key not in ("support_index", "support_name")
                    },
                    "crop_seed": stable_seed(
                        "ctjepa-e3c-crop-v1",
                        args.dataset + ":" + str(scan["sample_id"]),
                    ),
                    "voxels_after_crop": int(replay.region_voxels_after_crop[index]),
                    "represented_voxels": represented,
                    "token_count": int((weights > 0).sum()),
                    "position_z": float(position[0]),
                    "position_y": float(position[1]),
                    "position_x": float(position[2]),
                    "teacher_feature_f16": teacher_pooled.detach()
                    .cpu()
                    .numpy()
                    .astype("<f2")
                    .tobytes(),
                    "student_feature_f16": student_pooled.detach()
                    .cpu()
                    .numpy()
                    .astype("<f2")
                    .tobytes(),
                }
            )
        del replay, teacher, channels, patches, student, teacher_features
        torch.cuda.empty_cache()
    metadata = {
        "format": "ctjepa-control-robustness-features-v1",
        "dataset": args.dataset,
        "shard_id": args.shard_id,
        "rows": len(output_rows),
        "entities_with_alternative": len(controls_by_entity),
        "feature_width": 768,
        "teacher_feature_semantics": "normalized EMA teacher pooled over exact post-crop voxel mass",
        "student_feature_semantics": "final post-norm full-context production student pooled over exact post-crop voxel mass",
        "crop_seed_namespace": "ctjepa-e3c-crop-v1",
        "checkpoint_sha256": contract["checkpoint"]["sha256"],
        "phase4_contract_sha256": sha256_file(args.phase4_contract),
        "control_contract_sha256": sha256_file(args.control_contract),
        "controls_sha256": sha256_file(args.controls),
        "production_gathered_patch_embed": resolved["model"]["gathered_patch_embed"],
    }
    _atomic_table(output, output_rows, metadata)
    print(json.dumps({**metadata, "status": "passed"}, indent=2, sort_keys=True))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("atlas", "rex"), required=True)
    parser.add_argument("--shard-id", type=int, required=True)
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    parser.add_argument("--phase4-contract", type=Path, default=PHASE4_CONTRACT)
    parser.add_argument("--control-contract", type=Path, default=CONTROL_CONTRACT)
    parser.add_argument("--foundation-root", type=Path, default=FOUNDATION)
    parser.add_argument("--controls", type=Path, default=CONTROLS)
    parser.add_argument("--output-root", type=Path, default=OUTPUT)
    parser.add_argument("--stage4-root", type=Path, default=STAGE4)
    parser.add_argument("--stage3-root", type=Path, default=STAGE3)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
