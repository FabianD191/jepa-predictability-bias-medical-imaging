#!/usr/bin/env python3
"""Extract cross-fitting inputs from the normalized production EMA teacher."""

from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import torch
from ctjepa.evaluation.e3_replay import replay_preprocessing, stable_seed, token_counts
from ctjepa.evaluation.masked_audit import cache_teacher
from ctjepa.evaluation.spatial_foundation import sha256_file
from ctjepa.models.jepa import CTJEPA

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

CHECKPOINT = Path("checkpoints/tap-jepa-full.pt")
FAMILY_LOCK = Path("results/evaluation/phase3/family_lock.json")
OUTPUT = Path("data/replay/teacher")


def _atomic_table(
    path: Path, rows: list[dict[str, Any]], metadata: dict[str, Any]
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pylist(rows).replace_schema_metadata(
        {b"ctjepa_phase3_teacher": json.dumps(metadata, sort_keys=True).encode()}
    )
    temporary = path.with_name(f".{path.name}.{os.getpid()}.partial")
    pq.write_table(table, temporary, compression="zstd", compression_level=6)
    temporary.replace(path)


def _load_model(path: Path, device: torch.device) -> tuple[CTJEPA, dict[str, Any]]:
    state = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    resolved = state["resolved_config"]
    model_config = resolved["model"]
    data = resolved["data"]
    model = CTJEPA(
        model_config["variant"],
        activation_checkpointing=False,
        predictor_width=int(model_config["predictor_width"]),
        predictor_depth=int(model_config["predictor_depth"]),
        predictor_heads=int(model_config["predictor_heads"]),
        patch_size_zyx=tuple(int(value) for value in data["patch_size_zyx"]),
        token_bucket_multiple=model_config["token_bucket_multiple"],
        compile_blocks=False,
        gathered_patch_embed=bool(model_config["gathered_patch_embed"]),
    )
    model.student.load_state_dict(state["student"])
    model.teacher.load_state_dict(state["teacher"])
    model.teacher_output_norm.load_state_dict(state["teacher_output_norm"])
    model.predictor.load_state_dict(state["predictor"])
    del state
    gc.collect()
    return model.requires_grad_(False).eval().to(device), resolved


def run(args: argparse.Namespace) -> None:
    family_lock = json.loads(args.family_lock.read_text())
    if family_lock["status"] != "frozen_before_model_dependent_e3b_e3c":
        raise RuntimeError(
            "teacher extraction requires the post-E3a frozen family lock"
        )
    manifest = json.loads(
        (args.foundation_root / args.dataset / "cache_manifest.json").read_text()
    )
    if not 0 <= args.shard_id < len(manifest["files"]["scans"]):
        raise ValueError("shard outside the frozen foundation")
    output = (
        args.output_root / args.dataset / "parts" / f"part-{args.shard_id:04d}.parquet"
    )
    if output.is_file():
        print(json.dumps({"status": "already_complete", "output": str(output)}))
        return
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
            if row["unseen_cv_eligible"] and row["crop_status"] != "excluded"
        ]
        wanted = set(family_lock["atlas"]["teacher_gate_confirmatory"]) | set(
            family_lock["atlas"]["descriptive"]
        )
    else:
        entities = [
            row
            for row in all_entities
            if row["canonical_nonempty"] and row["crop_status"] != "excluded"
        ]
        wanted = set(family_lock["rex"]["teacher_gate_confirmatory"])
    if args.categories:
        requested = set(args.categories)
        unknown = requested - wanted
        if unknown:
            raise ValueError(
                f"requested categories are outside the frozen family lock: {sorted(unknown)}"
            )
        wanted = requested
    entities = [
        row
        for row in entities
        if (row.get("lesion_class") or row.get("category")) in wanted
    ]
    by_scan: dict[str, list[dict[str, Any]]] = {}
    for scan in scans:
        by_scan[scan["sample_id"]] = []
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
    atlas_support = (
        _atlas_supports(scans, entities, args.stage3_root)
        if args.dataset == "atlas"
        else {}
    )
    lookup = _stage4_lookup(args.stage4_root)
    device = torch.device("cuda")
    model, resolved = _load_model(args.checkpoint, device)
    rows: list[dict[str, Any]] = []
    for scan in scans:
        local_entities = by_scan[scan["sample_id"]]
        if not local_entities:
            continue
        image_np, body_np, _ = _read_stage4(lookup[scan["sample_id"]], args.stage4_root)
        records, region_np, support_np = _regions_for_scan(
            args.dataset, scan, local_entities, matched, atlas_support
        )
        if args.dataset == "rex" and not args.rex_include_controls:
            selected = [
                index
                for index, record in enumerate(records)
                if record["region_kind"] == "pathology"
            ]
            records = [records[index] for index in selected]
            region_np = region_np[selected]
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
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            teacher = cache_teacher(model, [replay.prepared])
        keep_flat = torch.nonzero(replay.prepared.keep, as_tuple=False).flatten()
        counts = token_counts(replay.regions)[:, keep_flat]
        features = teacher.features.to(torch.float32)
        for index, record in enumerate(records):
            weights = counts[index].to(features.dtype)
            represented = int(weights.sum())
            if represented == 0:
                continue
            pooled = (features * weights[:, None]).sum(dim=0) / weights.sum()
            rows.append(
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
                    "teacher_feature_f16": pooled.detach()
                    .cpu()
                    .numpy()
                    .astype("<f2")
                    .tobytes(),
                }
            )
        del replay, teacher
        torch.cuda.empty_cache()
    metadata = {
        "format": (
            "ctjepa-phase3-teacher-pu-part-v2"
            if args.dataset == "rex" and args.rex_include_controls
            else "ctjepa-phase3-teacher-part-v1"
        ),
        "dataset": args.dataset,
        "shard_id": args.shard_id,
        "rows": len(rows),
        "feature_width": int(model.teacher_output_norm.normalized_shape[0]),
        "teacher_output_normalization": "LayerNorm(elementwise_affine=False)",
        "checkpoint": str(args.checkpoint),
        "checkpoint_bytes": args.checkpoint.stat().st_size,
        "production_gathered_patch_embed": resolved["model"]["gathered_patch_embed"],
        "family_lock": str(args.family_lock),
        "family_lock_sha256": sha256_file(args.family_lock),
        "categories": sorted(wanted),
        "rex_include_translated_pu_controls": bool(
            args.dataset == "rex" and args.rex_include_controls
        ),
        "crop_seed_namespace": "ctjepa-e3c-crop-v1",
    }
    _atomic_table(output, rows, metadata)
    print(json.dumps({**metadata, "status": "passed"}, indent=2, sort_keys=True))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("atlas", "rex"), required=True)
    parser.add_argument("--shard-id", type=int, required=True)
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    parser.add_argument("--family-lock", type=Path, default=FAMILY_LOCK)
    parser.add_argument("--foundation-root", type=Path, default=FOUNDATION)
    parser.add_argument("--region-root", type=Path, default=REGIONS)
    parser.add_argument("--output-root", type=Path, default=OUTPUT)
    parser.add_argument("--stage4-root", type=Path, default=STAGE4)
    parser.add_argument("--stage3-root", type=Path, default=STAGE3)
    parser.add_argument(
        "--categories",
        nargs="+",
        help="Optional subset of categories already admitted by the frozen family lock.",
    )
    parser.add_argument(
        "--rex-include-controls",
        action="store_true",
        help="For ReX, also pool each exact translated same-lobe PU control.",
    )
    run(parser.parse_args())


if __name__ == "__main__":
    main()
