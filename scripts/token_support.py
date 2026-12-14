#!/usr/bin/env python3
"""R4: recompute the E2 appearance baselines on the encoder's own spatial support.

The frozen E2 HU and raw-image descriptors are computed on the exact annotated
voxel mask, while the encoder row is a fill-weighted mean of 24 mm token
embeddings that mix the region with surrounding tissue. The reported ordering
therefore conflates information content with spatial support.

This script recomputes both descriptor families over the union of the retained
24 mm token boxes that the encoder actually pools, on the identical Phase 2
rows, so the corrected comparison isolates representation content. It changes no
Phase 2 artifact: the voxel-exact descriptors stay where they are and are
relabelled as an oracle-segmentation reference.
"""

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
from ctjepa.data.stage3 import Stage3Corpus
from ctjepa.evaluation.e2_spatial import raw_region_features
from ctjepa.evaluation.spatial_foundation import (
    crop_array,
    local_reference_hu,
    rle_decode,
    rle_decode_labels,
    sha256_file,
)

from scripts.exposure_replay import ATLAS_PARENTS, ATLAS_SCHEMA

FOUNDATION = Path("data/spatial")
REGIONS = Path("data/regions")
OUTPUT = Path("data/analysis/token-support")
STAGE3 = Path("data/canonical")
PATCH_SIZE_ZYX = (16, 24, 24)
HU_QUANTILES = (10, 25, 50, 75, 90)
RING_INNER_MM, RING_OUTER_MM = 3.0, 6.0


def _atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.partial")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def _atomic_table(
    path: Path, rows: list[dict[str, Any]], metadata: dict[str, Any]
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pylist(rows).replace_schema_metadata(
        {b"ctjepa_v2_token_support": json.dumps(metadata, sort_keys=True).encode()}
    )
    temporary = path.with_name(f".{path.name}.{os.getpid()}.partial")
    pq.write_table(table, temporary, compression="zstd", compression_level=6)
    temporary.replace(path)


def _rows_for_part(
    manifest: dict[str, Any], table: str, shard_id: int
) -> list[dict[str, Any]]:
    return pq.read_table(manifest["files"][table][shard_id]["path"]).to_pylist()


def token_support_mask(
    token_rows: np.ndarray,
    kept_flat: np.ndarray,
    grid_shape: tuple[int, int, int],
    crop_shape: tuple[int, int, int],
) -> np.ndarray:
    """Voxels inside the retained 24 mm tokens the encoder pools for a region.

    This is the exact spatial support the patch embedding sees for those tokens:
    whole token boxes, not the annotated voxels inside them.
    """
    if token_rows.ndim != 1 or not token_rows.size:
        raise ValueError("region has no retained token rows")
    flat = kept_flat[token_rows]
    cells = np.column_stack(np.unravel_index(flat, grid_shape))
    mask = np.zeros(crop_shape, dtype=bool)
    patch = np.asarray(PATCH_SIZE_ZYX, dtype=np.int64)
    for cell in cells:
        start = cell * patch
        stop = np.minimum(start + patch, np.asarray(crop_shape, dtype=np.int64))
        start = np.maximum(start, 0)
        if np.any(start >= stop):
            continue
        mask[start[0] : stop[0], start[1] : stop[1], start[2] : stop[2]] = True
    if not mask.any():
        raise ValueError("token support is empty after clipping to the crop")
    return mask


def _hu_summary(image: np.ndarray, mask: np.ndarray) -> list[float]:
    """Seven-number HU summary matching the frozen hu_baseline_features prefix."""
    values = image[mask].astype(np.float64)
    q10, q25, median, q75, q90 = np.percentile(values, HU_QUANTILES)
    return [
        float(values.mean()),
        float(values.std()),
        float(q10),
        float(q25),
        float(median),
        float(q75),
        float(q90),
    ]


def _shell_contrast(
    image: np.ndarray, mask: np.ndarray, exclude: np.ndarray | None
) -> list[float]:
    """Local delta-HU statistics against a one-token dilation ring of the support.

    The frozen baseline uses a 3-6 mm physical shell around the annotated voxels.
    At token support the matched notion is the ring of directly adjacent voxels
    outside the pooled tokens, which is what a token-resolution reader could see.
    """
    padded = np.zeros_like(mask)
    padded[1:, :, :] |= mask[:-1, :, :]
    padded[:-1, :, :] |= mask[1:, :, :]
    padded[:, 1:, :] |= mask[:, :-1, :]
    padded[:, :-1, :] |= mask[:, 1:, :]
    padded[:, :, 1:] |= mask[:, :, :-1]
    padded[:, :, :-1] |= mask[:, :, 1:]
    ring = padded & ~mask
    if exclude is not None:
        ring &= ~exclude
    if not ring.any():
        return [0.0, 0.0]
    inner = image[mask].astype(np.float64)
    outer = image[ring].astype(np.float64)
    delta = float(np.median(inner) - np.median(outer))
    spread = float(np.subtract(*np.percentile(outer, (75, 25))) / 1.349)
    return [delta, float(delta / spread) if spread > 1e-6 else 0.0]


def _mask_from_bits(segmentation: np.ndarray, bit: int) -> np.ndarray:
    return (segmentation[bit // 8] & (1 << (bit % 8))) != 0


def _scan_geometry(
    dataset: str,
    scan: dict[str, Any],
    entities: list[dict[str, Any]],
    corpus: Stage3Corpus,
    stage3_root: Path,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """All released annotation voxels, and the parent organ or lobe per region key.

    These reproduce the two constraints the frozen v1 shell applies: the
    reference ring excludes every released finding and is confined to the
    region's parent anatomy.
    """
    shape = tuple(int(value) for value in scan["stage4_crop_shape_zyx"])
    annotated = np.zeros(shape, dtype=bool)
    for entity in entities:
        annotated |= rle_decode(
            entity["crop_rle_starts_i64"], entity["crop_rle_lengths_i64"], shape
        )
    supports: dict[str, np.ndarray] = {}
    if dataset == "atlas":
        schema = json.loads(ATLAS_SCHEMA.read_text())
        bits = {
            entry["name"]: int(entry["bit_index"]) for entry in schema["structures"]
        }
        entry = corpus.entries([scan["sample_id"]], ("seg",))[
            (scan["sample_id"], "seg")
        ]
        segmentation = np.asarray(corpus.read_array(entry), dtype=np.uint8)
        bbox = tuple(int(value) for value in scan["stage4_crop_bbox_zyx_exclusive"])
        for lesion_class, parents in ATLAS_PARENTS.items():
            organ = np.logical_or.reduce(
                [_mask_from_bits(segmentation, bits[name]) for name in parents]
            )
            supports[lesion_class] = crop_array(organ, bbox)
    else:
        labels = rle_decode_labels(
            scan["anatomy_crop_rle_starts_i64"],
            scan["anatomy_crop_rle_lengths_i64"],
            scan["anatomy_crop_rle_values_u8"],
            shape,
        )
        for entity in entities:
            label = entity.get("dominant_lobe_label")
            key = str(entity["entity_id"])
            supports[key] = (
                (labels == int(label)) if label is not None else (labels > 0)
            )
    return annotated, supports


def _physical_ring_contrast(
    image: np.ndarray,
    support: np.ndarray,
    annotated: np.ndarray,
    organ: np.ndarray | None,
) -> list[float]:
    """v1's 3-6 mm ring construction, applied around the token support.

    Same distance transform in physical millimetres, same exclusion of every
    released finding, same parent-anatomy constraint, and the same MAD-based
    robust scale, so the only thing that differs from the frozen v1 feature is
    which mask the ring surrounds.
    """
    local = local_reference_hu(
        image,
        support,
        annotated,
        support_zyx=organ,
        inner_mm=RING_INNER_MM,
        outer_mm=RING_OUTER_MM,
    )
    return [
        float(local.get("delta_hu_median") or 0.0),
        float(local.get("robust_standardized_delta_hu") or 0.0),
    ]


def build(args: argparse.Namespace) -> None:
    manifest = json.loads(
        (args.foundation_root / args.dataset / "cache_manifest.json").read_text()
    )
    if args.shard_id >= len(manifest["files"]["scans"]):
        raise ValueError(f"{args.dataset} shard is outside the finalized Phase-1 parts")
    output = (
        args.output_root / args.dataset / "parts" / f"part-{args.shard_id:04d}.parquet"
    )
    empty = output.with_suffix(".empty.json")
    if output.is_file() or empty.is_file():
        print(json.dumps({"status": "already_complete", "shard": args.shard_id}))
        return

    region_part = (
        args.region_root / args.dataset / "parts" / f"part-{args.shard_id:04d}.parquet"
    )
    if not region_part.is_file():
        _atomic_json(empty, {"status": "no_frozen_region_part", "shard": args.shard_id})
        print(json.dumps({"status": "empty", "reason": "no_frozen_region_part"}))
        return
    regions = pq.read_table(region_part).to_pylist()
    if not regions:
        _atomic_json(empty, {"status": "no_regions", "shard": args.shard_id})
        print(json.dumps({"status": "empty", "reason": "no_regions"}))
        return

    scans = {
        row["sample_id"]: row
        for row in _rows_for_part(manifest, "scans", args.shard_id)
    }
    foundation_entities: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for entity in _rows_for_part(manifest, "entities", args.shard_id):
        foundation_entities[entity["sample_id"]].append(entity)
    by_scan: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in regions:
        by_scan[row["sample_id"]].append(row)

    corpus = Stage3Corpus(args.stage3_root)
    entries = corpus.entries(sorted(by_scan), ("img",))
    rows: list[dict[str, Any]] = []
    for sample_id in sorted(by_scan):
        scan = scans[sample_id]
        image = np.asarray(
            corpus.read_array(entries[(sample_id, "img")]), dtype=np.int16
        )
        crop_bbox = tuple(
            int(value) for value in scan["stage4_crop_bbox_zyx_exclusive"]
        )
        image_crop = crop_array(image, crop_bbox)
        crop_shape = tuple(int(value) for value in image_crop.shape)
        annotated, supports = _scan_geometry(
            args.dataset,
            scan,
            foundation_entities.get(sample_id, []),
            corpus,
            args.stage3_root,
        )
        kept_flat = np.frombuffer(
            scan["token_kept_flat_indices_i32"], dtype="<i4"
        ).astype(np.int64)
        grid_shape = tuple(int(value) for value in scan["token_grid_shape_zyx"])
        for region in by_scan[sample_id]:
            if args.dataset == "rex" and not bool(region.get("has_pu_match")):
                continue
            support = {}
            for role, field in (
                ("positive", "positive_token_rows_i32"),
                ("negative", "negative_token_rows_i32"),
            ):
                payload = region.get(field)
                if not payload:
                    support = {}
                    break
                token_rows = np.frombuffer(payload, dtype="<i4").astype(np.int64)
                support[role] = token_support_mask(
                    token_rows, kept_flat, grid_shape, crop_shape
                )
            if not support:
                continue
            record = {
                "pair_id": region["pair_id"]
                if args.dataset == "atlas"
                else region["pu_pair_id"],
                "entity_id": region["entity_id"],
                "sample_id": sample_id,
                "group_id": region["group_id"]
                if args.dataset == "atlas"
                else region["patient_id"],
                "outer_fold": int(region["outer_fold"]),
                "category": region["lesion_class"]
                if args.dataset == "atlas"
                else region["category"],
                "tokens": int(
                    region["tokens"]
                    if args.dataset == "atlas"
                    else region["tokens_overlapping"]
                ),
                "positive_support_voxels": int(support["positive"].sum()),
                "negative_support_voxels": int(support["negative"].sum()),
                # translated tokens can clip differently at the crop edge; the
                # analysis uses this flag for an equal-support sensitivity
                "support_voxels_equal": bool(
                    int(support["positive"].sum()) == int(support["negative"].sum())
                ),
            }
            organ_key = (
                region["lesion_class"]
                if args.dataset == "atlas"
                else str(region["entity_id"])
            )
            organ = supports.get(organ_key)
            for role in ("positive", "negative"):
                mask = support[role]
                stats = _hu_summary(image_crop, mask)
                dilation = _shell_contrast(image_crop, mask, None)
                physical = _physical_ring_contrast(image_crop, mask, annotated, organ)
                record[f"{role}_raw_token_features"] = [
                    float(value) for value in raw_region_features(image_crop, mask)
                ]
                record[f"{role}_hu_token_stats7"] = stats
                record[f"{role}_hu_token_dilation_contrast"] = dilation
                record[f"{role}_hu_token_physical_contrast"] = physical
                # retained unchanged so the already-reported numbers reproduce
                record[f"{role}_hu_token_features"] = [*stats, *dilation]
            rows.append(record)
        del image, image_crop

    metadata = {
        "format": "ctjepa-v2-token-support-part-v1",
        "dataset": args.dataset,
        "shard_id": args.shard_id,
        "rows": len(rows),
        "patch_size_zyx": list(PATCH_SIZE_ZYX),
        "region_part": str(region_part),
        "region_part_sha256": sha256_file(region_part),
        "support": (
            "union of the retained 24 mm token boxes the encoder pools for the "
            "region, clipped to the stage4 crop"
        ),
        "contrast_variants": {
            "dilation": "one-voxel 6-connected ring around the token support, unconstrained",
            "physical": (
                f"{RING_INNER_MM}-{RING_OUTER_MM} mm physical ring around the token "
                "support by distance transform, excluding every released finding "
                "and confined to the parent organ or dominant lobe, MAD-based scale "
                "-- v1's construction with the token support in place of the lesion"
            ),
        },
    }
    _atomic_table(output, rows, metadata)
    print(json.dumps({**metadata, "status": "passed"}, indent=2, sort_keys=True))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("atlas", "rex"), required=True)
    parser.add_argument("--shard-id", type=int, default=None)
    parser.add_argument(
        "--shards",
        type=str,
        default=None,
        help="inclusive-exclusive shard range START:STOP processed in one task",
    )
    parser.add_argument("--foundation-root", type=Path, default=FOUNDATION)
    parser.add_argument("--region-root", type=Path, default=REGIONS)
    parser.add_argument("--output-root", type=Path, default=OUTPUT)
    parser.add_argument("--stage3-root", type=Path, default=STAGE3)
    args = parser.parse_args()
    if (args.shard_id is None) == (args.shards is None):
        raise SystemExit("pass exactly one of --shard-id or --shards")
    if args.shards is not None:
        start, stop = (int(value) for value in args.shards.split(":"))
        manifest = json.loads(
            (args.foundation_root / args.dataset / "cache_manifest.json").read_text()
        )
        stop = min(stop, len(manifest["files"]["scans"]))
        for shard in range(start, stop):
            args.shard_id = shard
            build(args)
    else:
        build(args)


if __name__ == "__main__":
    main()
