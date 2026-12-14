#!/usr/bin/env python3
"""Build exact-shape matched Atlas lesion/normal regions for Phase 2."""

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
from ctjepa.data.stage3 import Stage3Corpus
from ctjepa.evaluation.e2_spatial import (
    fill_baseline_features,
    fragmentation_covariates,
    geometry_baseline_features,
    hu_baseline_features,
    raw_region_features,
    shift_mask,
    token_translation_candidates,
    touches_boundary,
)
from ctjepa.evaluation.spatial_foundation import (
    CANONICAL_SPACING_ZYX,
    crop_array,
    local_reference_hu,
    rle_decode,
    sha256_file,
)

DEFAULT_FOUNDATION = Path("data/spatial")
DEFAULT_OUTPUT = Path("data/regions/atlas")
DEFAULT_STAGE3 = Path("data/canonical")
DEFAULT_SCHEMA = Path("configs/annotations/abdomenatlas3mini_masks_v1.json")
LESIONS = ("liver_lesion", "kidney_lesion", "pancreatic_lesion", "colon_lesion")
PARENTS = {
    "liver_lesion": ("liver",),
    "kidney_lesion": ("kidney_left", "kidney_right"),
    "pancreatic_lesion": ("pancreas",),
    "colon_lesion": ("colon",),
}


def _atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.partial")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def _write_table(
    path: Path, rows: list[dict[str, Any]], metadata: dict[str, Any]
) -> None:
    table = pa.Table.from_pylist(rows).replace_schema_metadata(
        {b"ctjepa_atlas_phase2_regions": json.dumps(metadata, sort_keys=True).encode()}
    )
    temporary = path.with_name(f".{path.name}.{os.getpid()}.partial")
    pq.write_table(table, temporary, compression="zstd", compression_level=6)
    temporary.replace(path)


def _mask(segmentation: np.ndarray, bit: int) -> np.ndarray:
    return (segmentation[bit // 8] & (1 << (bit % 8))) != 0


def _part_paths(output: Path, shard_id: int) -> tuple[Path, Path]:
    return (
        output / "parts" / f"part-{shard_id:04d}.parquet",
        output / "parts" / f"part-{shard_id:04d}.empty.json",
    )


def _rows_for_part(manifest: dict[str, Any], table: str, shard_id: int):
    record = manifest["files"][table][shard_id]
    return pq.read_table(record["path"]).to_pylist()


def _negative_hu_features(raw: np.ndarray, local: dict[str, Any]) -> list[float]:
    return [
        *[float(value) for value in raw[:7]],
        float(local.get("delta_hu_median") or 0.0),
        float(local.get("robust_standardized_delta_hu") or 0.0),
    ]


def build(args: argparse.Namespace) -> None:
    manifest_path = args.foundation_root / "atlas" / "cache_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    if args.shard_id >= len(manifest["files"]["scans"]):
        raise ValueError("Atlas shard is outside finalized Phase-1 parts")
    output, empty = _part_paths(args.output_root, args.shard_id)
    if output.exists() or empty.exists():
        print(json.dumps({"status": "already_complete", "shard": args.shard_id}))
        return
    output.parent.mkdir(parents=True, exist_ok=True)

    scans = _rows_for_part(manifest, "scans", args.shard_id)
    entities = [
        row
        for row in _rows_for_part(manifest, "entities", args.shard_id)
        if row["unseen_cv_eligible"]
        and row["crop_status"] != "excluded"
        and row["tokens_overlapping"] > 0
    ]
    candidates = _rows_for_part(manifest, "normal_candidates", args.shard_id)
    scan_of = {row["sample_id"]: row for row in scans}
    entities_by_scan: dict[str, list[dict[str, Any]]] = defaultdict(list)
    candidates_by_scan_class: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(
        list
    )
    for row in entities:
        entities_by_scan[row["sample_id"]].append(row)
    for row in candidates:
        candidates_by_scan_class[(row["sample_id"], row["lesion_class"])].append(row)

    schema = json.loads(args.schema.read_text())
    bits = {entry["name"]: int(entry["bit_index"]) for entry in schema["structures"]}
    corpus = Stage3Corpus(args.stage3_root)
    entries = corpus.entries(entities_by_scan, ("img", "seg"))
    matched_rows = []
    reasons = Counter()
    for sample_id, scan_entities in sorted(entities_by_scan.items()):
        scan = scan_of[sample_id]
        image = np.asarray(
            corpus.read_array(entries[(sample_id, "img")]), dtype=np.int16
        )
        segmentation = np.asarray(
            corpus.read_array(entries[(sample_id, "seg")]), dtype=np.uint8
        )
        crop_bbox = tuple(
            int(value) for value in scan["stage4_crop_bbox_zyx_exclusive"]
        )
        image_crop = crop_array(image, crop_bbox)
        lesion_masks = {name: _mask(segmentation, bits[name]) for name in LESIONS}
        all_lesions_crop = crop_array(
            np.logical_or.reduce(list(lesion_masks.values())), crop_bbox
        )
        parent_by_class = {
            lesion: crop_array(
                np.logical_or.reduce(
                    [_mask(segmentation, bits[parent]) for parent in PARENTS[lesion]]
                ),
                crop_bbox,
            )
            for lesion in LESIONS
        }
        counts = Counter(row["lesion_class"] for row in scan_entities)
        volumes = defaultdict(float)
        for row in scan_entities:
            volumes[row["lesion_class"]] += float(row["volume_mm3"])

        for entity in sorted(scan_entities, key=lambda row: row["entity_id"]):
            lesion_class = entity["lesion_class"]
            positive_mask = rle_decode(
                entity["crop_rle_starts_i64"],
                entity["crop_rle_lengths_i64"],
                scan["stage4_crop_shape_zyx"],
            )
            if int(positive_mask.sum()) != int(entity["crop_voxels"]):
                raise RuntimeError(f"{entity['entity_id']}: RLE voxel count differs")
            healthy_parent = parent_by_class[lesion_class] & ~all_lesions_crop
            translations = token_translation_candidates(
                entity,
                scan,
                candidates_by_scan_class[(sample_id, lesion_class)],
                maximum=4096,
            )
            if not translations:
                reasons["no_token_translation"] += 1
                continue
            selected = None
            negative_mask = None
            for translation in translations:
                proposed = shift_mask(positive_mask, translation.voxel_shift_zyx)
                if int(proposed.sum()) != int(positive_mask.sum()):
                    continue
                if touches_boundary(proposed) != touches_boundary(positive_mask):
                    continue
                if not bool(np.all(healthy_parent[proposed])):
                    continue
                selected = translation
                negative_mask = proposed
                break
            if selected is None or negative_mask is None:
                reasons["no_exact_healthy_voxel_translation"] += 1
                continue

            positive_raw = raw_region_features(image_crop, positive_mask)
            negative_raw = raw_region_features(image_crop, negative_mask)
            negative_local = local_reference_hu(
                image_crop,
                negative_mask,
                all_lesions_crop,
                support_zyx=parent_by_class[lesion_class],
                inner_mm=3.0,
                outer_mm=6.0,
            )
            shift_xyz_mm = (
                selected.voxel_shift_zyx.astype(float)
                * np.asarray(CANONICAL_SPACING_ZYX)
            )[::-1]
            negative_centroid = (
                np.asarray(entity["centroid_xyz_mm"], dtype=float) + shift_xyz_mm
            )
            candidate_by_token = {
                int(row["token_row_id"]): row
                for row in candidates_by_scan_class[(sample_id, lesion_class)]
            }
            negative_boundary = float(
                np.average(
                    [
                        candidate_by_token[int(token)][
                            "signed_token_center_to_parent_boundary_mm"
                        ]
                        for token in selected.negative_token_rows
                    ],
                    weights=selected.fill_weights,
                )
            )
            negative_geometry_row = {
                "centroid_xyz_mm": negative_centroid,
                "signed_centroid_to_parent_boundary_mm": negative_boundary,
                "touches_stage4_crop_boundary": touches_boundary(negative_mask),
            }
            fill = fill_baseline_features(entity)
            covariates = fragmentation_covariates(
                entity,
                scan_count=counts[lesion_class],
                total_volume_mm3=volumes[lesion_class],
            )
            matched_rows.append(
                {
                    "pair_id": f"atlas-pair:{entity['entity_id']}",
                    "entity_id": entity["entity_id"],
                    "sample_id": sample_id,
                    "group_id": entity["study_group_id"],
                    "outer_fold": int(entity["unseen_outer_fold"]),
                    "lesion_class": lesion_class,
                    "positive_token_rows_i32": np.asarray(
                        selected.positive_token_rows, dtype="<i4"
                    ).tobytes(),
                    "negative_token_rows_i32": np.asarray(
                        selected.negative_token_rows, dtype="<i4"
                    ).tobytes(),
                    "fill_weights_f32": np.asarray(
                        selected.fill_weights, dtype="<f4"
                    ).tobytes(),
                    "positive_raw_features": positive_raw.tolist(),
                    "negative_raw_features": negative_raw.tolist(),
                    "positive_position_features": geometry_baseline_features(
                        entity
                    ).tolist(),
                    "negative_position_features": geometry_baseline_features(
                        negative_geometry_row
                    ).tolist(),
                    "positive_hu_features": hu_baseline_features(entity).tolist(),
                    "negative_hu_features": _negative_hu_features(
                        negative_raw, negative_local
                    ),
                    "positive_fill_features": fill.tolist(),
                    "negative_fill_features": fill.tolist(),
                    "grid_shift_zyx": selected.grid_shift_zyx.astype(int).tolist(),
                    "voxel_shift_zyx": selected.voxel_shift_zyx.astype(int).tolist(),
                    "position_distance_mm": selected.position_distance_mm,
                    "boundary_distance_difference_mm": abs(
                        negative_boundary
                        - float(entity["signed_centroid_to_parent_boundary_mm"] or 0.0)
                    ),
                    "matching_distance": selected.matching_distance,
                    "positive_touches_crop_boundary": touches_boundary(positive_mask),
                    "negative_touches_crop_boundary": touches_boundary(negative_mask),
                    "positive_voxels": int(positive_mask.sum()),
                    "negative_voxels": int(negative_mask.sum()),
                    "tokens": len(selected.positive_token_rows),
                    "token_fill_mean": float(entity["token_fill_mean"]),
                    "token_fill_max": float(entity["token_fill_max"]),
                    "equivalent_sphere_diameter_mm": float(
                        entity["equivalent_sphere_diameter_mm"]
                    ),
                    "local_3to6mm_robust_standardized_delta_hu": entity.get(
                        "local_3to6mm_robust_standardized_delta_hu"
                    ),
                    **covariates,
                }
            )

    metadata = {
        "format": "ctjepa-atlas-phase2-regions-v1",
        "shard_id": args.shard_id,
        "source_manifest_sha256": sha256_file(manifest_path),
        "eligible_entities": len(entities),
        "matched_entities": len(matched_rows),
        "unmatched": dict(reasons),
        "matching": (
            "exact token footprint/fill and voxel-shape translation within healthy "
            "same-scan parent organ; nearest position/boundary candidate"
        ),
    }
    if matched_rows:
        _write_table(output, matched_rows, metadata)
    else:
        _atomic_json(empty, metadata)
    print(json.dumps(metadata, indent=2, sort_keys=True))


def finalize(args: argparse.Namespace) -> None:
    foundation_manifest = args.foundation_root / "atlas" / "cache_manifest.json"
    source = json.loads(foundation_manifest.read_text())
    files = []
    empty_files = []
    eligible = matched = 0
    unmatched = Counter()
    classes = Counter()
    for shard_id in range(len(source["files"]["scans"])):
        path, empty = _part_paths(args.output_root, shard_id)
        if path.is_file():
            parquet = pq.ParquetFile(path)
            metadata = json.loads(
                parquet.schema_arrow.metadata[b"ctjepa_atlas_phase2_regions"]
            )
            eligible += int(metadata["eligible_entities"])
            matched += int(metadata["matched_entities"])
            unmatched.update(metadata["unmatched"])
            classes.update(
                pq.read_table(path, columns=["lesion_class"])[
                    "lesion_class"
                ].to_pylist()
            )
            files.append(
                {
                    "path": str(path.resolve()),
                    "rows": parquet.metadata.num_rows,
                    "bytes": path.stat().st_size,
                    "sha256": sha256_file(path),
                }
            )
        elif empty.is_file():
            metadata = json.loads(empty.read_text())
            eligible += int(metadata["eligible_entities"])
            unmatched.update(metadata["unmatched"])
            empty_files.append(
                {"path": str(empty.resolve()), "sha256": sha256_file(empty)}
            )
        else:
            raise RuntimeError(f"Atlas Phase-2 shard {shard_id} is absent")
    result = {
        "format": "ctjepa-atlas-phase2-region-manifest-v1",
        "status": "passed",
        "source_manifest": str(foundation_manifest.resolve()),
        "source_manifest_sha256": sha256_file(foundation_manifest),
        "eligible_entities": eligible,
        "matched_entities": matched,
        "matching_rate": matched / eligible if eligible else None,
        "matched_by_class": dict(classes),
        "unmatched": dict(unmatched),
        "files": files,
        "empty_files": empty_files,
    }
    _atomic_json(args.output_root / "manifest.json", result)
    print(json.dumps(result, indent=2, sort_keys=True))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--foundation-root", type=Path, default=DEFAULT_FOUNDATION)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--stage3-root", type=Path, default=DEFAULT_STAGE3)
    parser.add_argument("--schema", type=Path, default=DEFAULT_SCHEMA)
    parser.add_argument("--shard-id", type=int)
    parser.add_argument("--finalize", action="store_true")
    args = parser.parse_args()
    if args.finalize:
        finalize(args)
    elif args.shard_id is None or args.shard_id < 0:
        parser.error("build mode requires a nonnegative --shard-id")
    else:
        build(args)


if __name__ == "__main__":
    main()
