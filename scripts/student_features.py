#!/usr/bin/env python3
"""Extract full-context production-student features for held-out intervention directions."""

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
from ctjepa.data.gpu_transforms import stack_prepared_channels
from ctjepa.evaluation.e3_replay import replay_preprocessing, stable_seed, token_counts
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
CONTRACT = Path("results/evaluation/phase4/analysis_contract.json")
TEACHER_GATE = Path("results/evaluation/phase3_manuscript/e3b_pu/teacher_gate.json")
OUTPUT = Path("data/replay/student")


def _atomic_table(
    path: Path, rows: list[dict[str, Any]], metadata: dict[str, Any]
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pylist(rows).replace_schema_metadata(
        {b"ctjepa_phase4_student": json.dumps(metadata, sort_keys=True).encode()}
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
    contract = json.loads(args.contract.read_text())
    if contract.get("status") != "frozen_before_e4_model_outputs":
        raise RuntimeError("frozen Phase-4 contract required")
    gate = json.loads(args.teacher_gate.read_text())
    admitted = set(gate[f"{args.dataset}_passed"])
    if args.categories:
        wanted = set(args.categories)
        unknown = wanted - admitted
        if unknown:
            raise ValueError(
                f"requested categories are outside the teacher gate: {sorted(unknown)}"
            )
    else:
        wanted = admitted
    manifest = json.loads(
        (args.foundation_root / args.dataset / "cache_manifest.json").read_text()
    )
    if not 0 <= args.shard_id < len(manifest["files"]["scans"]):
        raise ValueError("shard outside frozen foundation")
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
            if row["unseen_cv_eligible"]
            and row["crop_status"] != "excluded"
            and row["lesion_class"] in wanted
        ]
    else:
        entities = [
            row
            for row in all_entities
            if row["canonical_nonempty"]
            and row["crop_status"] != "excluded"
            and row["category"] in wanted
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
        local = by_scan[scan["sample_id"]]
        if not local:
            continue
        image_np, body_np, _ = _read_stage4(lookup[scan["sample_id"]], args.stage4_root)
        records, region_np, support_np = _regions_for_scan(
            args.dataset, scan, local, matched, atlas_support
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
        keep_flat = torch.nonzero(replay.prepared.keep, as_tuple=False).flatten()
        counts = token_counts(replay.regions)[:, keep_flat]
        with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            channels = stack_prepared_channels([replay.prepared])
            patches = model.student.embed([replay.prepared], channels)
            features = model.student.encode(patches).to(torch.float32)
        for index, record in enumerate(records):
            weights = counts[index].to(torch.float32)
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
                    "represented_voxels": represented,
                    "token_count": int((weights > 0).sum()),
                    "student_feature_f16": pooled.detach()
                    .cpu()
                    .numpy()
                    .astype("<f2")
                    .tobytes(),
                }
            )
        del replay, features, patches, channels
        torch.cuda.empty_cache()
    metadata = {
        "format": (
            "ctjepa-phase4-student-pu-part-v2"
            if args.dataset == "rex" and args.rex_include_controls
            else "ctjepa-phase4-student-part-v1"
        ),
        "dataset": args.dataset,
        "shard_id": args.shard_id,
        "rows": len(rows),
        "feature_width": 768,
        "feature_space": "final_post_norm_full_context_production_student",
        "checkpoint_sha256": contract["checkpoint"]["sha256"],
        "phase4_contract_sha256": sha256_file(args.contract),
        "production_gathered_patch_embed": resolved["model"]["gathered_patch_embed"],
        "categories": sorted(wanted),
        "crop_seed_namespace": "ctjepa-e3c-crop-v1",
        "rex_include_translated_pu_controls": bool(
            args.dataset == "rex" and args.rex_include_controls
        ),
    }
    _atomic_table(output, rows, metadata)
    print(json.dumps({**metadata, "status": "passed"}, indent=2, sort_keys=True))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("atlas", "rex"), required=True)
    parser.add_argument("--shard-id", type=int, required=True)
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    parser.add_argument(
        "--categories",
        nargs="+",
        help="Optional subset already admitted by the supplied teacher gate.",
    )
    parser.add_argument(
        "--rex-include-controls",
        action="store_true",
        help="Also cache exact translated ReX PU controls for binary probes.",
    )
    parser.add_argument("--contract", type=Path, default=CONTRACT)
    parser.add_argument("--teacher-gate", type=Path, default=TEACHER_GATE)
    parser.add_argument("--foundation-root", type=Path, default=FOUNDATION)
    parser.add_argument("--region-root", type=Path, default=REGIONS)
    parser.add_argument("--output-root", type=Path, default=OUTPUT)
    parser.add_argument("--stage4-root", type=Path, default=STAGE4)
    parser.add_argument("--stage3-root", type=Path, default=STAGE3)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
