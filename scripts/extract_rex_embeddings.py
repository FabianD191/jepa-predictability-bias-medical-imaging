#!/usr/bin/env python3
"""Extract and validate a compact production-student pack for the 950 ReX scans."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
from ctjepa.evaluation.cache import EmbeddingCache
from ctjepa.evaluation.descriptor import EvaluationRun
from ctjepa.evaluation.e2_spatial import decode_f32, decode_grid_i32, load_spatial_rows
from ctjepa.evaluation.extraction import FrozenProjectEncoder, stage4_rows
from ctjepa.evaluation.pack import EmbeddingPack
from ctjepa.evaluation.spatial_foundation import sha256_file

DEFAULT_RUN = Path("results/evaluation/descriptors/manuscript.run.json")
DEFAULT_FOUNDATION = Path("data/spatial")
DEFAULT_ROOT = Path("data")
DEFAULT_CONTRACT = Path("results/evaluation/phase2/analysis_contract.json")


def _atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.partial")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def _scan_rows(foundation: Path) -> list[dict[str, Any]]:
    return load_spatial_rows(foundation / "rex" / "cache_manifest.json", "scans")


def _sample_ids(args: argparse.Namespace) -> list[str]:
    contract = json.loads(args.contract.read_text())
    values = sorted(str(value) for value in contract["support"]["rex_sample_ids"])
    if len(values) != 950 or len(set(values)) != 950:
        raise RuntimeError("Phase-2 contract does not contain exactly 950 ReX scans")
    return values


def extract(args: argparse.Namespace) -> None:
    run = EvaluationRun.resolve(args.run)
    sample_ids = _sample_ids(args)
    producer = FrozenProjectEncoder(
        run.checkpoint, run.frozen_encoder_config(), run.stage4_root
    )
    if producer.provenance.checkpoint_sha256 != run.checkpoint_sha256:
        raise RuntimeError("ReX extractor checkpoint differs from the run descriptor")
    cache_root = args.output_root / "embeddings" / "rexgroundingct"
    cache = EmbeddingCache(
        cache_root,
        producer.provenance,
        token_dtype=run.token_dtype,
        shard_scans=args.shard_scans,
    )
    cache.initialise()
    completed = cache.completed_ids()
    wanted = [sample_id for sample_id in sample_ids if sample_id not in completed]
    count = 0
    if wanted:
        rows = stage4_rows(run.index, wanted)
        count = cache.write_many(
            producer.produce(rows, batch_size=args.batch_size),
            shard_scans=args.shard_scans,
        )
    completed = cache.completed_ids()
    if completed != set(sample_ids):
        raise RuntimeError(
            f"ReX extraction incomplete: {len(completed)}/{len(sample_ids)}"
        )
    print(
        json.dumps(
            {
                "status": "passed",
                "new": count,
                "completed": len(completed),
                "cache": str(cache_root),
            },
            indent=2,
            sort_keys=True,
        )
    )


def pack(args: argparse.Namespace) -> None:
    sample_ids = _sample_ids(args)
    cache_root = args.output_root / "embeddings" / "rexgroundingct"
    pack_root = args.output_root / "packs" / "rexgroundingct"
    if pack_root.exists():
        existing = EmbeddingPack(pack_root)
        if set(existing.sample_ids) != set(sample_ids):
            raise RuntimeError("existing ReX pack has a different cohort")
        print(json.dumps({"status": "already_complete", "pack": str(pack_root)}))
        return
    result = EmbeddingPack.build(
        cache_root,
        pack_root,
        sample_ids=sample_ids,
        token_dtype="float16",
    )
    print(
        json.dumps(
            {
                "status": "passed",
                "pack": str(pack_root),
                "scans": len(result),
                "tokens": int(result.index["tokens"]),
            },
            indent=2,
            sort_keys=True,
        )
    )


def validate(args: argparse.Namespace) -> None:
    run = EvaluationRun.resolve(args.run)
    scans = _scan_rows(args.foundation_root)
    by_id = {row["sample_id"]: row for row in scans}
    pack_root = args.output_root / "packs" / "rexgroundingct"
    pack = EmbeddingPack(pack_root)
    if set(pack.sample_ids) != set(by_id):
        raise RuntimeError("ReX pack/cohort membership differs")
    if pack.provenance["checkpoint_sha256"] != run.checkpoint_sha256:
        raise RuntimeError("ReX pack checkpoint differs from production descriptor")
    maximum_coord_error = 0.0
    maximum_occupancy_error = 0.0
    total_tokens = 0
    for sample_id, row in by_id.items():
        expected_coords = decode_f32(row["token_coords_xyz_f32"]).reshape(-1, 3)
        expected_occupancy = decode_f32(row["token_body_occupancy_f32"])
        expected_flat = decode_grid_i32(row["token_kept_flat_indices_i32"])
        actual_coords = np.asarray(pack.coords_mm(sample_id), dtype=np.float64)
        actual_occupancy = np.asarray(pack.occupancy(sample_id), dtype=np.float64)
        if not (
            len(expected_flat)
            == int(row["token_count"])
            == pack.length(sample_id)
            == len(expected_coords)
            == len(actual_coords)
        ):
            raise RuntimeError(f"{sample_id}: token count mismatch")
        coord_error = float(np.max(np.abs(expected_coords - actual_coords)))
        occupancy_error = float(np.max(np.abs(expected_occupancy - actual_occupancy)))
        maximum_coord_error = max(maximum_coord_error, coord_error)
        maximum_occupancy_error = max(maximum_occupancy_error, occupancy_error)
        total_tokens += pack.length(sample_id)
    if maximum_coord_error > 1e-5 or maximum_occupancy_error > 1e-6:
        raise RuntimeError(
            "ReX pack differs from the frozen Phase-1 token geometry: "
            f"coord={maximum_coord_error}, occupancy={maximum_occupancy_error}"
        )
    files = []
    for path in sorted(
        [
            *(args.output_root / "embeddings" / "rexgroundingct").glob("*.json"),
            *(args.output_root / "embeddings" / "rexgroundingct" / "shards").glob(
                "*.npz"
            ),
            *pack_root.glob("*"),
        ]
    ):
        if path.is_file():
            files.append(
                {
                    "path": str(path.resolve()),
                    "bytes": path.stat().st_size,
                    "sha256": sha256_file(path),
                }
            )
    report = {
        "format": "ctjepa-rex-embedding-validation-v1",
        "status": "passed",
        "run": run.name,
        "checkpoint_sha256": run.checkpoint_sha256,
        "state_key": run.encoder.state_key,
        "scans": len(pack),
        "tokens": total_tokens,
        "width": pack.width,
        "token_dtype": pack.token_dtype,
        "token_extent_mm": [float(value) for value in pack.token_extent_mm],
        "maximum_coordinate_error_mm": maximum_coord_error,
        "maximum_occupancy_error": maximum_occupancy_error,
        "files": files,
    }
    _atomic_json(args.output_root / "validation" / "rex_embedding_pack.json", report)
    print(json.dumps(report, indent=2, sort_keys=True))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("extract", "pack", "validate", "all"))
    parser.add_argument("--run", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--contract", type=Path, default=DEFAULT_CONTRACT)
    parser.add_argument("--foundation-root", type=Path, default=DEFAULT_FOUNDATION)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--shard-scans", type=int, default=512)
    args = parser.parse_args()
    if args.mode in ("extract", "all"):
        extract(args)
    if args.mode in ("pack", "all"):
        pack(args)
    if args.mode in ("validate", "all"):
        validate(args)


if __name__ == "__main__":
    main()
