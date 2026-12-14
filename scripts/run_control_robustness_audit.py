#!/usr/bin/env python3
"""Extract hidden target predictions for the four matched-control comparisons."""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from ctjepa.data.gpu_transforms import stack_prepared_channels
from ctjepa.evaluation.e2_spatial import shift_mask
from ctjepa.evaluation.e3_replay import (
    region_token_distances_mm,
    replay_preprocessing,
    stable_seed,
    token_counts,
)
from ctjepa.evaluation.e4_audit import deployed_l1_score_feature, pooled_region_feature
from ctjepa.evaluation.masked_audit import (
    TeacherCache,
    cache_teacher,
    forward_with_masks,
)
from ctjepa.evaluation.spatial_foundation import sha256_file
from ctjepa.masks.sampler import MaskSampler, MaskSamplerConfig
from ctjepa.models.patch_embed import packed_geometry

from scripts.exposure_replay import (
    FOUNDATION,
    REGIONS,
    STAGE3,
    STAGE4,
    _atlas_supports,
    _read_stage4,
    _regions_for_scan,
    _rows,
    _stage4_lookup,
)
from scripts.replay_helpers import (
    CHECKPOINT,
    _distance_support,
    _load_model,
    _region_outcome,
)

CONTRACT = Path("results/evaluation/control_robustness/analysis_contract.json")
ORIGINAL_PHASE4 = Path("results/evaluation/phase4/analysis_contract.json")
CONTROLS = Path("results/evaluation/control_robustness/controls.parquet")
DIRECTIONS = Path("results/evaluation/control_robustness/directions/directions.npz")
OUTPUT = Path("data/controls/audit")
VARIANTS = ("legacy", "alternative_1", "consensus")


def _atomic_table(
    path: Path, rows: list[dict[str, Any]], metadata: dict[str, Any]
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pylist(rows).replace_schema_metadata(
        {
            b"ctjepa_control_robustness_audit": json.dumps(
                metadata, sort_keys=True
            ).encode()
        }
    )
    temporary = path.with_name(f".{path.name}.{os.getpid()}.partial")
    pq.write_table(table, temporary, compression="zstd", compression_level=6)
    temporary.replace(path)


def _bytes(value: torch.Tensor) -> bytes:
    return value.detach().to(torch.float32).cpu().numpy().astype("<f2").tobytes()


def _direction(
    directions: Any,
    space: str,
    dataset: str,
    category: str,
    variant: str,
    fold: int,
    device: torch.device,
) -> torch.Tensor:
    key = f"{space}__{dataset}__{category}__{variant}__fold_{fold}"
    value = torch.as_tensor(directions[key], device=device, dtype=torch.float32)
    return value / value.norm().clamp_min(1e-12)


def _append_alternatives(
    dataset: str,
    records: list[dict[str, Any]],
    regions: np.ndarray,
    controls_by_entity: dict[str, list[dict[str, Any]]],
) -> tuple[list[dict[str, Any]], np.ndarray, list[int], dict[str, dict[str, Any]]]:
    original_count = len(records)
    source_indices: dict[str, dict[str, Any]] = defaultdict(lambda: {"controls": {}})
    for index, record in enumerate(records):
        source = str(record["source_entity_id"])
        record["control_index"] = -1 if record["region_kind"] == "pathology" else 0
        record["control_label"] = (
            "pathology" if record["region_kind"] == "pathology" else "legacy_nearest"
        )
        if record["region_kind"] == "pathology":
            source_indices[source]["pathology"] = index
        else:
            source_indices[source]["controls"][0] = index
    region_list = [regions[index] for index in range(len(records))]
    for source, controls in sorted(controls_by_entity.items()):
        if source not in source_indices or "pathology" not in source_indices[source]:
            continue
        pathology_index = int(source_indices[source]["pathology"])
        pathology_mask = region_list[pathology_index]
        base = records[pathology_index]
        for control in sorted(controls, key=lambda row: int(row["control_index"])):
            control_index = int(control["control_index"])
            if control_index == 0:
                continue
            shifted = shift_mask(pathology_mask, control["voxel_shift_zyx"])
            if int(shifted.sum()) != int(pathology_mask.sum()):
                raise RuntimeError(f"{source}: alternative {control_index} lost voxels")
            index = len(records)
            records.append(
                {
                    **base,
                    "entity_id": f"{source}:control:{control_index}",
                    "region_kind": "normal_control",
                    "control_index": control_index,
                    "control_label": control["control_label"],
                    "normal_semantics": control["normal_semantics"],
                }
            )
            region_list.append(shifted)
            source_indices[source]["controls"][control_index] = index
    audit_pairs = {
        source: value
        for source, value in source_indices.items()
        if "pathology" in value and 0 in value["controls"] and 1 in value["controls"]
    }
    return records, np.stack(region_list), list(range(original_count)), audit_pairs


def _base(
    dataset: str,
    scan: dict[str, Any],
    pathology_record: dict[str, Any],
    control_record: dict[str, Any],
    mask,
    replay_index: int,
    control_index: int,
) -> dict[str, Any]:
    return {
        "dataset": dataset,
        "sample_id": scan["sample_id"],
        "group_id": pathology_record["group_id"],
        "outer_fold": int(pathology_record["outer_fold"]),
        "source_entity_id": pathology_record["source_entity_id"],
        "pair_id": pathology_record["pair_id"],
        "comparison_id": f"{pathology_record['pair_id']}:control_{control_index}",
        "comparison_control_index": int(control_index),
        "comparison_control_label": control_record["control_label"],
        "category": pathology_record["category"],
        "annotation_scope": pathology_record["annotation_scope"],
        "normal_semantics": control_record["normal_semantics"],
        "mask_replay": int(replay_index),
        "mask_family": mask.mode,
        "visible_token_budget": int(mask.context_indices.numel()),
        "target_token_budget": int(mask.target_indices.numel()),
    }


def run(args: argparse.Namespace) -> None:
    output_target = (
        args.output_root
        / "target"
        / args.dataset
        / "parts"
        / f"part-{args.shard_id:04d}.parquet"
    )
    if output_target.is_file():
        print(json.dumps({"status": "already_complete", "target": str(output_target)}))
        return
    contract = json.loads(args.contract.read_text())
    original = json.loads(args.original_phase4.read_text())
    if (
        contract.get("status")
        != "frozen_before_control_features_and_downstream_results"
    ):
        raise RuntimeError("control-robustness contract is not frozen")
    if original.get("status") != "frozen_before_e4_model_outputs":
        raise RuntimeError("original E4 contract is not frozen")
    if contract["checkpoint"]["sha256"] != original["checkpoint"]["sha256"]:
        raise RuntimeError("checkpoint contract mismatch")
    if sha256_file(args.checkpoint) != original["checkpoint"]["sha256"]:
        raise RuntimeError("production checkpoint bytes changed")
    if sha256_file(args.controls) != contract["bindings"]["controls_sha256"]:
        raise RuntimeError("control table differs from frozen binding")
    directions_sha = sha256_file(args.directions)
    directions = np.load(args.directions)
    manifest = json.loads(
        (args.foundation_root / args.dataset / "cache_manifest.json").read_text()
    )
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
    scope = set(contract["scope"][args.dataset])
    if args.dataset == "atlas":
        entities = [
            row
            for row in all_entities
            if row["unseen_cv_eligible"]
            and row["crop_status"] != "excluded"
            and row["tokens_overlapping"] > 0
        ]
    else:
        entities = [
            row
            for row in all_entities
            if row["canonical_nonempty"]
            and row["crop_status"] != "excluded"
            and row["tokens_overlapping"] > 0
        ]
    matched_path = (
        args.region_root / args.dataset / "parts" / f"part-{args.shard_id:04d}.parquet"
    )
    matched_rows = (
        pq.read_table(matched_path).to_pylist() if matched_path.is_file() else []
    )
    matched = {
        row["entity_id"]: row
        for row in matched_rows
        if args.dataset == "atlas" or bool(row.get("has_pu_match"))
    }
    entities = [row for row in entities if row["entity_id"] in matched]
    by_scan = {str(scan["sample_id"]): [] for scan in scans}
    for entity in entities:
        by_scan[str(entity["sample_id"])].append(entity)
    local_controls = [
        row
        for row in pq.read_table(args.controls).to_pylist()
        if row["dataset"] == args.dataset
        and int(row["shard_id"]) == args.shard_id
        and row["category"] in scope
    ]
    controls_by_entity: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in local_controls:
        controls_by_entity[str(row["entity_id"])].append(row)
    controls_by_entity = {
        entity: rows for entity, rows in controls_by_entity.items() if len(rows) >= 2
    }
    atlas_support = (
        _atlas_supports(scans, entities, args.stage3_root)
        if args.dataset == "atlas"
        else {}
    )
    lookup = _stage4_lookup(args.stage4_root)
    device = torch.device("cuda")
    model, resolved = _load_model(args.checkpoint, device)
    sampler_config = MaskSamplerConfig(**resolved["mask"])
    target_rows: list[dict[str, Any]] = []
    target_events = Counter()
    scans_run = 0
    for scan in scans:
        local_entities = by_scan[str(scan["sample_id"])]
        if not local_entities:
            continue
        image_np, body_np, _ = _read_stage4(
            lookup[str(scan["sample_id"])], args.stage4_root
        )
        records, region_np, support_np = _regions_for_scan(
            args.dataset, scan, local_entities, matched, atlas_support
        )
        records, region_np, original_indices, audit_pairs = _append_alternatives(
            args.dataset, records, region_np, controls_by_entity
        )
        audit_pairs = {
            source: value
            for source, value in audit_pairs.items()
            if records[int(value["pathology"])]["category"] in scope
        }
        if not audit_pairs:
            continue
        replay = replay_preprocessing(
            torch.as_tensor(image_np, device=device),
            torch.as_tensor(body_np, device=device),
            torch.as_tensor(region_np, device=device),
            torch.as_tensor(support_np, device=device),
            seed=stable_seed(
                "ctjepa-e3c-crop-v1", args.dataset + ":" + str(scan["sample_id"])
            ),
            include_intensity=True,
        )
        keep_flat = torch.nonzero(replay.prepared.keep, as_tuple=False).flatten()
        kept_grid = replay.prepared.grid_coordinates_zyx[replay.prepared.keep]
        counts = token_counts(replay.regions)[:, keep_flat]
        (counts[torch.as_tensor(original_indices, device=device)].sum(dim=0) > 0)
        support_counts = (
            token_counts(replay.supports)[:, keep_flat].detach().cpu().numpy()
        )
        distances = region_token_distances_mm(replay.regions, keep_flat)
        coords = replay.prepared.grid_coordinates_zyx[replay.prepared.keep].to(
            torch.float32
        )
        positions = []
        for index in range(len(records)):
            weights = counts[index].to(torch.float32)
            positions.append(
                (coords * weights[:, None]).sum(dim=0) / weights.sum().clamp_min(1)
            )
        with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            single_teacher = cache_teacher(model, [replay.prepared])
        teacher_features = single_teacher.features.to(torch.float32)
        teacher_sensitivity: dict[tuple[int, str], float] = {}
        for source, pair in audit_pairs.items():
            pathology_index = int(pair["pathology"])
            category = str(records[pathology_index]["category"])
            fold = int(records[pathology_index]["outer_fold"])
            for index in (pathology_index, *pair["controls"].values()):
                weights = counts[int(index)].to(torch.float32)
                if float(weights.sum()) == 0:
                    continue
                pooled = (teacher_features * weights[:, None]).sum(
                    dim=0
                ) / weights.sum()
                for variant in VARIANTS:
                    teacher_sensitivity[(int(index), variant)] = float(
                        pooled
                        @ _direction(
                            directions,
                            "teacher",
                            args.dataset,
                            category,
                            variant,
                            fold,
                            device,
                        )
                    )
        sampler = MaskSampler(
            sampler_config,
            seed=stable_seed(
                "ctjepa-e3c-mask-v1", args.dataset + ":" + str(scan["sample_id"])
            ),
        )
        masks = [sampler.sample_one(kept_grid) for _ in range(args.replays)]
        for batch_start in range(0, len(masks), args.mask_batch_size):
            batch_masks = masks[batch_start : batch_start + args.mask_batch_size]
            prepared_batch = [replay.prepared] * len(batch_masks)
            geometry = packed_geometry(prepared_batch)
            batch_teacher = TeacherCache(
                geometry=geometry,
                features=single_teacher.features.detach()
                .clone()
                .repeat(len(batch_masks), 1),
                channels=stack_prepared_channels(prepared_batch),
            )
            with (
                torch.no_grad(),
                torch.autocast(device_type="cuda", dtype=torch.bfloat16),
            ):
                audit = forward_with_masks(
                    model,
                    prepared_batch,
                    batch_masks,
                    teacher_cache=batch_teacher,
                    foreground_beta=0.1,
                )
            offset = 0
            target_slices = []
            for length in audit.jepa.target_lengths:
                target_slices.append(slice(offset, offset + length))
                offset += length
            for local_batch, mask in enumerate(batch_masks):
                replay_index = batch_start + local_batch
                target_slice = target_slices[local_batch]
                target_ids = mask.target_indices.to(device)
                context_ids = mask.context_indices.to(device)
                context_np = context_ids.detach().cpu().numpy().astype(np.int64)
                for source, pair in audit_pairs.items():
                    pathology_index = int(pair["pathology"])
                    pathology_record = records[pathology_index]
                    category = str(pathology_record["category"])
                    fold = int(pathology_record["outer_fold"])
                    for control_index, control_value in sorted(
                        pair["controls"].items()
                    ):
                        control_index = int(control_index)
                        control_value = int(control_value)
                        control_record = records[control_value]
                        base = _base(
                            args.dataset,
                            scan,
                            pathology_record,
                            control_record,
                            mask,
                            replay_index,
                            control_index,
                        )
                        hidden = all(
                            int(counts[index, context_ids].sum()) == 0
                            and int(counts[index, target_ids].sum()) > 0
                            for index in (pathology_index, control_value)
                        )
                        if hidden:
                            for role, index in (
                                ("pathology", pathology_index),
                                ("normal_control", control_value),
                            ):
                                region_target = counts[index, target_ids].to(
                                    torch.float32
                                )
                                consensus = _region_outcome(
                                    index,
                                    counts,
                                    _direction(
                                        directions,
                                        "teacher",
                                        args.dataset,
                                        category,
                                        "consensus",
                                        fold,
                                        device,
                                    ),
                                    target_ids,
                                    target_slice,
                                    audit,
                                )
                                projections = {}
                                for variant in VARIANTS:
                                    local_outcome = _region_outcome(
                                        index,
                                        counts,
                                        _direction(
                                            directions,
                                            "teacher",
                                            args.dataset,
                                            category,
                                            variant,
                                            fold,
                                            device,
                                        ),
                                        target_ids,
                                        target_slice,
                                        audit,
                                    )
                                    projections[
                                        f"{variant}_projected_error_absolute"
                                    ] = local_outcome["projected_error_absolute"]
                                    projections[f"{variant}_projected_error_signed"] = (
                                        local_outcome["projected_error_signed"]
                                    )
                                score_feature = deployed_l1_score_feature(
                                    audit.feature_residuals[target_slice].to(
                                        torch.float32
                                    ),
                                    audit.raw_occupancy_weights[target_slice].to(
                                        torch.float32
                                    ),
                                    region_target,
                                )
                                predicted = pooled_region_feature(
                                    audit.jepa.predictions[target_slice].to(
                                        torch.float32
                                    ),
                                    region_target,
                                )
                                residual = pooled_region_feature(
                                    audit.feature_residuals[target_slice].to(
                                        torch.float32
                                    ),
                                    region_target,
                                )
                                geometry_values = _distance_support(
                                    distances[index],
                                    support_counts[int(records[index]["support_index"])]
                                    if int(records[index]["support_index"]) >= 0
                                    else None,
                                    context_np,
                                )
                                target_rows.append(
                                    {
                                        **base,
                                        "region_kind": role,
                                        "region_control_index": int(
                                            records[index]["control_index"]
                                        ),
                                        "position_z": float(positions[index][0]),
                                        "position_y": float(positions[index][1]),
                                        "position_x": float(positions[index][2]),
                                        "deployed_l1": consensus["deployed_l1"],
                                        "dispersion_normalized_l1": consensus[
                                            "dispersion_normalized_l1"
                                        ],
                                        "target_region_tokens": consensus[
                                            "target_region_tokens"
                                        ],
                                        "target_region_voxels": consensus[
                                            "target_region_voxels"
                                        ],
                                        "target_occupancy_mean": consensus[
                                            "target_occupancy_mean"
                                        ],
                                        "feature_dispersion": consensus[
                                            "feature_dispersion"
                                        ],
                                        **{
                                            f"{variant}_teacher_sensitivity": teacher_sensitivity.get(
                                                (index, variant)
                                            )
                                            for variant in VARIANTS
                                        },
                                        **projections,
                                        **geometry_values,
                                        "score_feature_f16": _bytes(score_feature),
                                        "predicted_feature_f16": _bytes(predicted),
                                        "residual_feature_f16": _bytes(residual),
                                    }
                                )
                            target_events[(category, control_index)] += 1
            del audit, batch_teacher
        scans_run += 1
        del replay, single_teacher, teacher_features
        torch.cuda.empty_cache()
    metadata = {
        "format": "ctjepa-control-robustness-audit-v1",
        "dataset": args.dataset,
        "shard_id": args.shard_id,
        "scans_run": scans_run,
        "target_rows": len(target_rows),
        "target_events": {
            f"{category}:control_{index}": value
            for (category, index), value in sorted(target_events.items())
        },
        "mask_replays_per_scan": args.replays,
        "mask_batch_size": args.mask_batch_size,
        "control_contract_sha256": sha256_file(args.contract),
        "original_phase4_contract_sha256": sha256_file(args.original_phase4),
        "directions_sha256": directions_sha,
        "controls_sha256": sha256_file(args.controls),
        "checkpoint_sha256": original["checkpoint"]["sha256"],
        "production_gathered_patch_embed": resolved["model"]["gathered_patch_embed"],
    }
    _atomic_table(output_target, target_rows, {**metadata, "role": "target"})
    print(json.dumps({**metadata, "status": "passed"}, indent=2, sort_keys=True))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("atlas", "rex"), required=True)
    parser.add_argument("--shard-id", type=int, required=True)
    parser.add_argument("--replays", type=int, default=64)
    parser.add_argument("--mask-batch-size", type=int, default=4)
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    parser.add_argument("--contract", type=Path, default=CONTRACT)
    parser.add_argument("--original-phase4", type=Path, default=ORIGINAL_PHASE4)
    parser.add_argument("--controls", type=Path, default=CONTROLS)
    parser.add_argument("--directions", type=Path, default=DIRECTIONS)
    parser.add_argument("--foundation-root", type=Path, default=FOUNDATION)
    parser.add_argument("--region-root", type=Path, default=REGIONS)
    parser.add_argument("--output-root", type=Path, default=OUTPUT)
    parser.add_argument("--stage4-root", type=Path, default=STAGE4)
    parser.add_argument("--stage3-root", type=Path, default=STAGE3)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
