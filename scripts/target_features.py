#!/usr/bin/env python3
"""Extract hidden matched-region predictions for displacement analysis."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from ctjepa.data.gpu_transforms import stack_prepared_channels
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

CONTRACT = Path("results/evaluation/phase4/analysis_contract.json")
TEACHER_GATE = Path("results/evaluation/phase3_manuscript/e3b_pu/teacher_gate.json")
TEACHER_DIRECTIONS = Path("results/evaluation/phase3_manuscript/e3b_pu/directions.npz")
OUTPUT = Path("data/replay/audit")


def _atomic_table(
    path: Path, rows: list[dict[str, Any]], metadata: dict[str, Any]
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pylist(rows).replace_schema_metadata(
        {b"ctjepa_phase4_audit": json.dumps(metadata, sort_keys=True).encode()}
    )
    temporary = path.with_name(f".{path.name}.{os.getpid()}.partial")
    pq.write_table(table, temporary, compression="zstd", compression_level=6)
    temporary.replace(path)


def _bytes(value: torch.Tensor) -> bytes:
    return value.detach().to(torch.float32).cpu().numpy().astype("<f2").tobytes()


def _base_row(
    dataset: str, scan: dict[str, Any], record: dict[str, Any], mask, replay_index: int
) -> dict[str, Any]:
    return {
        "dataset": dataset,
        "sample_id": scan["sample_id"],
        "group_id": record["group_id"],
        "outer_fold": record["outer_fold"],
        "pair_id": record["pair_id"],
        "category": record["category"],
        "annotation_scope": record["annotation_scope"],
        "normal_semantics": record["normal_semantics"],
        "mask_replay": replay_index,
        "mask_family": mask.mode,
        "visible_token_budget": int(mask.context_indices.numel()),
        "target_token_budget": int(mask.target_indices.numel()),
    }


def run(args: argparse.Namespace) -> None:
    contract = json.loads(args.contract.read_text())
    teacher_gate = json.loads(args.teacher_gate.read_text())
    if contract.get("status") != "frozen_before_e4_model_outputs":
        raise RuntimeError("Frozen target-feature contract required")
    if sha256_file(args.checkpoint) != contract["checkpoint"]["sha256"]:
        raise RuntimeError("Checkpoint differs from the bound checkpoint")
    target_eligible = set(teacher_gate[f"{args.dataset}_passed"])
    contract_sha = sha256_file(args.contract)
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
    manifest = json.loads(
        (args.foundation_root / args.dataset / "cache_manifest.json").read_text()
    )
    if not 0 <= args.shard_id < len(manifest["files"]["scans"]):
        raise ValueError("shard outside foundation")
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
    by_scan = {scan["sample_id"]: [] for scan in scans}
    for entity in entities:
        by_scan[entity["sample_id"]].append(entity)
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
    by_scan = {
        sample: [row for row in rows if row["entity_id"] in matched]
        for sample, rows in by_scan.items()
    }
    atlas_support = (
        _atlas_supports(scans, entities, args.stage3_root)
        if args.dataset == "atlas"
        else {}
    )
    lookup = _stage4_lookup(args.stage4_root)
    teacher_directions = np.load(args.teacher_directions)
    device = torch.device("cuda")
    model, resolved = _load_model(args.checkpoint, device)
    sampler_config = MaskSamplerConfig(**resolved["mask"])
    target_rows: list[dict[str, Any]] = []
    scans_run = target_events = 0
    for scan in scans:
        local_entities = by_scan[scan["sample_id"]]
        if not local_entities:
            continue
        image_np, body_np, _ = _read_stage4(lookup[scan["sample_id"]], args.stage4_root)
        records, region_np, support_np = _regions_for_scan(
            args.dataset, scan, local_entities, matched, atlas_support
        )
        members: dict[str, dict[str, int]] = {}
        for index, record in enumerate(records):
            if record["category"] in target_eligible and record["pair_id"] is not None:
                members.setdefault(record["pair_id"], {})[record["region_kind"]] = index
        pairs = {
            pair: value
            for pair, value in members.items()
            if set(value) == {"pathology", "normal_control"}
        }
        if not pairs:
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
        counts.sum(dim=0) > 0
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
        sampler = MaskSampler(
            sampler_config,
            seed=stable_seed(
                "ctjepa-e3c-mask-v1", args.dataset + ":" + str(scan["sample_id"])
            ),
        )
        masks = [sampler.sample_one(kept_grid) for _ in range(args.replays)]
        for batch_start in range(0, len(masks), args.mask_batch_size):
            batch_masks = masks[batch_start : batch_start + args.mask_batch_size]
            batch_size = len(batch_masks)
            prepared_batch = [replay.prepared] * batch_size
            geometry = packed_geometry(prepared_batch)
            batch_teacher = TeacherCache(
                geometry=geometry,
                features=single_teacher.features.detach().clone().repeat(batch_size, 1),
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
                ts = target_slices[local_batch]
                target_ids = mask.target_indices.to(device)
                context_ids = mask.context_indices.to(device)
                context_np = context_ids.detach().cpu().numpy().astype(np.int64)
                for pair_id, pair in pairs.items():
                    pathology, normal = pair["pathology"], pair["normal_control"]
                    hidden = {
                        role: int(counts[index, context_ids].sum()) == 0
                        and int(counts[index, target_ids].sum()) > 0
                        for role, index in (
                            ("pathology", pathology),
                            ("normal_control", normal),
                        )
                    }
                    if all(hidden.values()):
                        for role, index in (
                            ("pathology", pathology),
                            ("normal_control", normal),
                        ):
                            record = records[index]
                            region_target = counts[index, target_ids].to(torch.float32)
                            outcome = _region_outcome(
                                index,
                                counts,
                                torch.as_tensor(
                                    teacher_directions[
                                        f"{args.dataset}__{record['category']}__fold_{record['outer_fold']}"
                                    ],
                                    device=device,
                                ),
                                target_ids,
                                ts,
                                audit,
                            )
                            score_feature = deployed_l1_score_feature(
                                audit.feature_residuals[ts].to(torch.float32),
                                audit.raw_occupancy_weights[ts].to(torch.float32),
                                region_target,
                            )
                            predicted = pooled_region_feature(
                                audit.jepa.predictions[ts].to(torch.float32),
                                region_target,
                            )
                            geometry_values = _distance_support(
                                distances[index],
                                support_counts[int(record["support_index"])]
                                if int(record["support_index"]) >= 0
                                else None,
                                context_np,
                            )
                            target_rows.append(
                                {
                                    **_base_row(
                                        args.dataset, scan, record, mask, replay_index
                                    ),
                                    "region_kind": role,
                                    "position_z": float(positions[index][0]),
                                    "position_y": float(positions[index][1]),
                                    "position_x": float(positions[index][2]),
                                    **outcome,
                                    **geometry_values,
                                    "score_feature_f16": _bytes(score_feature),
                                    "predicted_feature_f16": _bytes(predicted),
                                }
                            )
                        target_events += 1
            del audit, batch_teacher
        scans_run += 1
        del replay, single_teacher
        torch.cuda.empty_cache()
    metadata = {
        "format": "ctjepa-phase4-audit-part-v1",
        "dataset": args.dataset,
        "shard_id": args.shard_id,
        "scans_run": scans_run,
        "target_pair_events": target_events,
        "target_rows": len(target_rows),
        "mask_replays_per_scan": args.replays,
        "mask_batch_size": args.mask_batch_size,
        "phase4_contract_sha256": contract_sha,
        "teacher_gate_sha256": sha256_file(args.teacher_gate),
        "teacher_directions_sha256": sha256_file(args.teacher_directions),
        "checkpoint_sha256": contract["checkpoint"]["sha256"],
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
    parser.add_argument("--teacher-gate", type=Path, default=TEACHER_GATE)
    parser.add_argument("--teacher-directions", type=Path, default=TEACHER_DIRECTIONS)
    parser.add_argument("--foundation-root", type=Path, default=FOUNDATION)
    parser.add_argument("--region-root", type=Path, default=REGIONS)
    parser.add_argument("--output-root", type=Path, default=OUTPUT)
    parser.add_argument("--stage4-root", type=Path, default=STAGE4)
    parser.add_argument("--stage3-root", type=Path, default=STAGE3)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
