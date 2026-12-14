#!/usr/bin/env python3
"""Replay E3a masks to obtain exact category-specific positive-target rates."""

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
from ctjepa.evaluation.e3_replay import replay_preprocessing, stable_seed, token_counts
from ctjepa.evaluation.spatial_foundation import rle_decode
from ctjepa.masks.sampler import MaskSampler, MaskSamplerConfig

from scripts.exposure_replay import (
    FOUNDATION,
    STAGE4,
    _read_stage4,
    _rows,
    _stage4_lookup,
)

OUTPUT = Path("data/replay/target_rates")
CATEGORIES = {
    "atlas": ("kidney_lesion", "liver_lesion", "pancreatic_lesion"),
    "rex": ("2a", "2b", "2c", "2d"),
}


def _positive_target_count(
    counts: np.ndarray,
    indices: list[int],
    target: np.ndarray,
) -> int:
    """Count the union of category-positive target tokens for one mask."""
    if not indices:
        return 0
    return int(np.any(counts[indices][:, target] > 0, axis=0).sum())


def _atomic_table(
    path: Path, rows: list[dict[str, Any]], metadata: dict[str, Any]
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pylist(rows).replace_schema_metadata(
        {
            b"ctjepa_phase3_manuscript_target_rates": json.dumps(
                metadata, sort_keys=True
            ).encode()
        }
    )
    temporary = path.with_name(f".{path.name}.{os.getpid()}.partial")
    pq.write_table(table, temporary, compression="zstd", compression_level=6)
    temporary.replace(path)


def run(args: argparse.Namespace) -> None:
    if args.replays < 1:
        raise ValueError("replays must be positive")
    categories = CATEGORIES[args.dataset]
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
    local_root = args.foundation_root / args.dataset
    scans = _rows(manifest, "scans", args.shard_id, local_dataset_root=local_root)
    if args.dataset == "atlas":
        scans = [row for row in scans if row["unseen_cv_eligible"]]
    entities = _rows(manifest, "entities", args.shard_id, local_dataset_root=local_root)
    if args.dataset == "atlas":
        entities = [
            row
            for row in entities
            if row["unseen_cv_eligible"]
            and row["crop_status"] != "excluded"
            and row["lesion_class"] in categories
        ]
        category_key = "lesion_class"
    else:
        entities = [
            row
            for row in entities
            if row["canonical_nonempty"]
            and row["crop_status"] != "excluded"
            and row["category"] in categories
        ]
        category_key = "category"
    by_scan: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for entity in entities:
        by_scan[str(entity["sample_id"])].append(entity)
    lookup = _stage4_lookup(args.stage4_root)
    config = MaskSamplerConfig()
    device = torch.device("cuda")
    output_rows: list[dict[str, Any]] = []
    for scan in scans:
        sample_id = str(scan["sample_id"])
        image_np, body_np, _ = _read_stage4(lookup[sample_id], args.stage4_root)
        shape = tuple(int(value) for value in scan["stage4_crop_shape_zyx"])
        local = sorted(by_scan[sample_id], key=lambda row: str(row["entity_id"]))
        masks = [
            rle_decode(row["crop_rle_starts_i64"], row["crop_rle_lengths_i64"], shape)
            for row in local
        ]
        region_np = np.stack(masks) if masks else np.zeros((0, *shape), dtype=bool)
        support_np = np.zeros((0, *shape), dtype=bool)
        replay = replay_preprocessing(
            torch.as_tensor(image_np, device=device),
            torch.as_tensor(body_np, device=device),
            torch.as_tensor(region_np, device=device),
            torch.as_tensor(support_np, device=device),
            seed=stable_seed("ctjepa-e3a-spatial-v1", f"{args.dataset}:{sample_id}"),
            include_intensity=False,
        )
        kept = torch.nonzero(replay.prepared.keep, as_tuple=False).flatten()
        kept_grid = replay.prepared.grid_coordinates_zyx[replay.prepared.keep]
        counts = token_counts(replay.regions)[:, kept].detach().cpu().numpy()
        by_category: dict[str, list[int]] = defaultdict(list)
        for index, entity in enumerate(local):
            by_category[str(entity[category_key])].append(index)
        retained = replay.region_voxels_after_crop.detach().cpu().numpy()
        retained_by_category = {
            category: int(
                sum(retained[index] > 0 for index in by_category.get(category, []))
            )
            for category in categories
        }
        sampler = MaskSampler(
            config,
            seed=stable_seed("ctjepa-e3a-mask-v1", f"{args.dataset}:{sample_id}"),
        )
        total_targets = 0
        positive = {category: 0 for category in categories}
        for _ in range(args.replays):
            target = (
                sampler.sample_one(kept_grid)
                .target_indices.cpu()
                .numpy()
                .astype(np.int64)
            )
            total_targets += len(target)
            for category in categories:
                positive[category] += _positive_target_count(
                    counts, by_category.get(category, []), target
                )
        output_rows.append(
            {
                "dataset": args.dataset,
                "sample_id": sample_id,
                "annotation_scope": scan.get(
                    "annotation_scope", "exhaustive_segmentation"
                ),
                "replays": args.replays,
                "total_target_tokens": total_targets,
                "source_entities_json": json.dumps(
                    {
                        category: len(by_category.get(category, []))
                        for category in categories
                    },
                    sort_keys=True,
                ),
                "retained_entities_json": json.dumps(
                    retained_by_category, sort_keys=True
                ),
                "positive_target_tokens_json": json.dumps(positive, sort_keys=True),
            }
        )
        del replay
        torch.cuda.empty_cache()
    metadata = {
        "format": "ctjepa-phase3-manuscript-target-rates-v1",
        "dataset": args.dataset,
        "shard_id": args.shard_id,
        "categories": list(categories),
        "replays_per_scan": args.replays,
        "spatial_seed_namespace": "ctjepa-e3a-spatial-v1",
        "mask_seed_namespace": "ctjepa-e3a-mask-v1",
        "mask_config": config.__dict__,
        "rate_semantics": {
            "cohort_contribution": "category-union positive target tokens divided by all target tokens over every eligible cohort scan",
            "retained_scan_conditional": "same numerator and denominator restricted to scans retaining at least one category instance after the frozen crop",
        },
        "rows": len(output_rows),
    }
    _atomic_table(output, output_rows, metadata)
    print(
        json.dumps(
            {**metadata, "status": "passed"}, indent=2, sort_keys=True, default=list
        )
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("atlas", "rex"), required=True)
    parser.add_argument("--shard-id", type=int, required=True)
    parser.add_argument("--replays", type=int, default=1600)
    parser.add_argument("--foundation-root", type=Path, default=FOUNDATION)
    parser.add_argument("--output-root", type=Path, default=OUTPUT)
    parser.add_argument("--stage4-root", type=Path, default=STAGE4)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
