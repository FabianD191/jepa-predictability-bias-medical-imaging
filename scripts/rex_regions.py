#!/usr/bin/env python3
"""Build ReX positive-region controls and same-lobe PU matches for Phase 2."""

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
    decode_f32,
    decode_grid_i32,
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
    EvaluationTokenGrid,
    local_reference_hu,
    rle_decode,
    rle_decode_labels,
    sha256_file,
    token_overlap,
)
from scipy import ndimage

DEFAULT_FOUNDATION = Path("data/spatial")
DEFAULT_OUTPUT = Path("data/regions/rex")
DEFAULT_STAGE3 = Path("data/canonical")
LOBE_LABELS = tuple(range(10, 15))


def _atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.partial")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def _write_table(
    path: Path, rows: list[dict[str, Any]], metadata: dict[str, Any]
) -> None:
    table = pa.Table.from_pylist(rows).replace_schema_metadata(
        {b"ctjepa_rex_phase2_regions": json.dumps(metadata, sort_keys=True).encode()}
    )
    temporary = path.with_name(f".{path.name}.{os.getpid()}.partial")
    pq.write_table(table, temporary, compression="zstd", compression_level=6)
    temporary.replace(path)


def _part_path(output: Path, shard_id: int) -> Path:
    return output / "parts" / f"part-{shard_id:04d}.parquet"


def _rows_for_part(manifest: dict[str, Any], table: str, shard_id: int):
    return pq.read_table(manifest["files"][table][shard_id]["path"]).to_pylist()


def _grid(scan: dict[str, Any]) -> EvaluationTokenGrid:
    return EvaluationTokenGrid(
        tuple(int(value) for value in scan["stage4_crop_bbox_zyx_exclusive"]),
        tuple(int(value) for value in scan["token_window_start_zyx"]),
        tuple(int(value) for value in scan["token_window_shape_zyx"]),
        tuple(int(value) for value in scan["token_padded_shape_zyx"]),
        tuple(int(value) for value in scan["token_grid_shape_zyx"]),
        decode_grid_i32(scan["token_kept_flat_indices_i32"]).astype(np.int32),
        decode_f32(scan["token_coords_xyz_f32"]).reshape(-1, 3).astype(np.float32),
        decode_f32(scan["token_body_occupancy_f32"]).astype(np.float32),
        np.asarray(scan["token_extent_mm_xyz"], dtype=np.float32),
    )


def _same_lobe_candidates(
    scan: dict[str, Any],
    anatomy: np.ndarray,
    lobe_label: int,
    annotated_token_rows: set[int],
) -> list[dict[str, Any]]:
    grid = _grid(scan)
    lobe = anatomy == int(lobe_label)
    token_rows, fills, _ = token_overlap(lobe, grid)
    distance = ndimage.distance_transform_edt(
        lobe, sampling=tuple(float(value) for value in CANONICAL_SPACING_ZYX)
    )
    crop_start = np.asarray(scan["stage4_crop_bbox_zyx_exclusive"][:3], dtype=float)
    candidates = []
    for token_row, fill in zip(token_rows, fills):
        token_row = int(token_row)
        if float(fill) < 0.25 or token_row in annotated_token_rows:
            continue
        coord_xyz = grid.coords_mm_xyz[token_row].astype(float)
        centre = coord_xyz[::-1] / np.asarray(CANONICAL_SPACING_ZYX) - crop_start - 0.5
        voxel = np.clip(np.rint(centre).astype(int), 0, np.asarray(anatomy.shape) - 1)
        candidates.append(
            {
                "token_grid_flat_index": int(grid.kept_flat_indices[token_row]),
                "token_row_id": token_row,
                "token_coord_xyz_mm": coord_xyz.tolist(),
                "parent_organ_fill": float(fill),
                "signed_token_center_to_parent_boundary_mm": float(
                    distance[tuple(voxel)]
                ),
            }
        )
    return candidates


def _negative_hu_features(raw: np.ndarray, local: dict[str, Any]) -> list[float]:
    return [
        *[float(value) for value in raw[:7]],
        float(local.get("delta_hu_median") or 0.0),
        float(local.get("robust_standardized_delta_hu") or 0.0),
    ]


def build(args: argparse.Namespace) -> None:
    manifest_path = args.foundation_root / "rex" / "cache_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    output = _part_path(args.output_root, args.shard_id)
    if output.exists():
        print(json.dumps({"status": "already_complete", "shard": args.shard_id}))
        return
    if args.shard_id >= len(manifest["files"]["scans"]):
        raise ValueError("ReX shard is outside finalized Phase-1 parts")
    output.parent.mkdir(parents=True, exist_ok=True)

    scans = _rows_for_part(manifest, "scans", args.shard_id)
    all_entities = _rows_for_part(manifest, "entities", args.shard_id)
    represented = [
        row
        for row in all_entities
        if row["canonical_nonempty"]
        and row["crop_status"] != "excluded"
        and row["tokens_overlapping"] > 0
    ]
    scan_of = {row["sample_id"]: row for row in scans}
    entities_by_scan: dict[str, list[dict[str, Any]]] = defaultdict(list)
    represented_by_scan: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in all_entities:
        if row["canonical_nonempty"] and row["crop_status"] != "excluded":
            entities_by_scan[row["sample_id"]].append(row)
    for row in represented:
        represented_by_scan[row["sample_id"]].append(row)

    corpus = Stage3Corpus(args.stage3_root)
    entries = corpus.entries(represented_by_scan, ("img",))
    output_rows = []
    pu_reasons = Counter()
    for sample_id, local_entities in sorted(represented_by_scan.items()):
        scan = scan_of[sample_id]
        image = np.asarray(
            corpus.read_array(entries[(sample_id, "img")]), dtype=np.int16
        )
        crop_bbox = tuple(
            int(value) for value in scan["stage4_crop_bbox_zyx_exclusive"]
        )
        slices = tuple(slice(crop_bbox[axis], crop_bbox[axis + 3]) for axis in range(3))
        image_crop = np.ascontiguousarray(image[slices])
        anatomy = rle_decode_labels(
            scan["anatomy_crop_rle_starts_i64"],
            scan["anatomy_crop_rle_lengths_i64"],
            scan["anatomy_crop_rle_values_u8"],
            scan["stage4_crop_shape_zyx"],
        )
        all_annotated = np.zeros_like(anatomy, dtype=bool)
        annotated_token_rows: set[int] = set()
        mask_of = {}
        for entity in entities_by_scan[sample_id]:
            mask = rle_decode(
                entity["crop_rle_starts_i64"],
                entity["crop_rle_lengths_i64"],
                scan["stage4_crop_shape_zyx"],
            )
            mask_of[entity["entity_id"]] = mask
            all_annotated |= mask
            if entity["tokens_overlapping"] > 0:
                annotated_token_rows.update(
                    np.frombuffer(entity["token_row_ids_i32"], dtype="<i4")
                    .astype(int)
                    .tolist()
                )
        lobe_candidates = {
            label: _same_lobe_candidates(scan, anatomy, label, annotated_token_rows)
            for label in LOBE_LABELS
        }
        finding_counts = Counter(entity["finding_id"] for entity in local_entities)
        finding_volumes = defaultdict(float)
        for entity in local_entities:
            finding_volumes[entity["finding_id"]] += float(entity["volume_mm3"])

        for entity in sorted(local_entities, key=lambda row: row["entity_id"]):
            positive_mask = mask_of[entity["entity_id"]]
            positive_raw = raw_region_features(image_crop, positive_mask)
            fill = fill_baseline_features(entity)
            covariates = fragmentation_covariates(
                entity,
                scan_count=finding_counts[entity["finding_id"]],
                total_volume_mm3=finding_volumes[entity["finding_id"]],
            )
            row = {
                "entity_id": entity["entity_id"],
                "finding_id": entity["finding_id"],
                "sample_id": sample_id,
                "patient_id": entity["patient_id"],
                "outer_fold": int(entity["outer_fold"]),
                "category": entity["category"],
                "finding_text": entity["finding_text"],
                "annotation_scope": entity["annotation_scope"],
                "exhaustive_validation": bool(entity["exhaustive_validation"]),
                "positive_token_rows_i32": entity["token_row_ids_i32"],
                "positive_fill_weights_f32": entity["token_fill_f32"],
                "positive_raw_features": positive_raw.tolist(),
                "positive_position_features": geometry_baseline_features(
                    entity
                ).tolist(),
                "positive_hu_features": hu_baseline_features(entity).tolist(),
                "positive_fill_features": fill.tolist(),
                "focal_family": "non_focal_1x"
                if str(entity["category"]).startswith("1")
                else "focal_2x",
                "dominant_lobe_name": entity.get("dominant_lobe_name"),
                "lung_overlap_fraction": entity.get("lung_overlap_fraction"),
                "dominant_lobe_overlap_fraction": entity.get(
                    "dominant_lobe_overlap_fraction"
                ),
                "position_zyx_within_dominant_lobe": entity.get(
                    "position_zyx_within_dominant_lobe"
                ),
                "signed_centroid_to_dominant_lobe_boundary_mm": entity.get(
                    "signed_centroid_to_dominant_lobe_boundary_mm"
                ),
                "touches_stage4_crop_boundary": entity.get(
                    "touches_stage4_crop_boundary"
                ),
                "token_fill_mean": entity.get("token_fill_mean"),
                "token_fill_max": entity.get("token_fill_max"),
                "tokens_overlapping": entity.get("tokens_overlapping"),
                "token_represented_fraction": entity.get("token_represented_fraction"),
                "equivalent_sphere_diameter_mm": entity.get(
                    "equivalent_sphere_diameter_mm"
                ),
                "local_3to6mm_robust_standardized_delta_hu": entity.get(
                    "local_3to6mm_robust_standardized_delta_hu"
                ),
                "local_1p5to3mm_robust_standardized_delta_hu": entity.get(
                    "local_1p5to3mm_robust_standardized_delta_hu"
                ),
                "local_6to12mm_robust_standardized_delta_hu": entity.get(
                    "local_6to12mm_robust_standardized_delta_hu"
                ),
                "has_pu_match": False,
                "pu_pair_id": None,
                "negative_token_rows_i32": None,
                "negative_fill_weights_f32": None,
                "negative_raw_features": None,
                "negative_position_features": None,
                "negative_hu_features": None,
                "negative_fill_features": None,
                "pu_grid_shift_zyx": None,
                "pu_position_distance_mm": None,
                "pu_boundary_distance_difference_mm": None,
                **covariates,
            }
            dominant = entity.get("dominant_lobe_label")
            if (
                dominant not in LOBE_LABELS
                or float(entity["lung_overlap_fraction"] or 0) < 0.5
            ):
                pu_reasons["not_lung_supported"] += 1
                output_rows.append(row)
                continue
            translations = token_translation_candidates(
                entity,
                scan,
                lobe_candidates[int(dominant)],
                maximum=4096,
            )
            if not translations:
                pu_reasons["no_token_translation"] += 1
                output_rows.append(row)
                continue
            selected = None
            negative_mask = None
            lobe = anatomy == int(dominant)
            for translation in translations:
                proposed = shift_mask(positive_mask, translation.voxel_shift_zyx)
                if int(proposed.sum()) != int(positive_mask.sum()):
                    continue
                if touches_boundary(proposed) != touches_boundary(positive_mask):
                    continue
                if bool(np.any(all_annotated & proposed)) or not bool(
                    np.all(lobe[proposed])
                ):
                    continue
                selected = translation
                negative_mask = proposed
                break
            if selected is None or negative_mask is None:
                pu_reasons["no_exact_same_lobe_voxel_translation"] += 1
                output_rows.append(row)
                continue
            negative_raw = raw_region_features(image_crop, negative_mask)
            negative_local = local_reference_hu(
                image_crop,
                negative_mask,
                all_annotated,
                support_zyx=lobe,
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
                int(candidate["token_row_id"]): candidate
                for candidate in lobe_candidates[int(dominant)]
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
            negative_position = geometry_baseline_features(
                {
                    "centroid_xyz_mm": negative_centroid,
                    "signed_centroid_to_dominant_lobe_boundary_mm": negative_boundary,
                    "touches_stage4_crop_boundary": touches_boundary(negative_mask),
                }
            )
            row.update(
                {
                    "has_pu_match": True,
                    "pu_pair_id": f"rex-pu:{entity['entity_id']}",
                    "negative_token_rows_i32": np.asarray(
                        selected.negative_token_rows, dtype="<i4"
                    ).tobytes(),
                    "negative_fill_weights_f32": np.asarray(
                        selected.fill_weights, dtype="<f4"
                    ).tobytes(),
                    "negative_raw_features": negative_raw.tolist(),
                    "negative_position_features": negative_position.tolist(),
                    "negative_hu_features": _negative_hu_features(
                        negative_raw, negative_local
                    ),
                    "negative_fill_features": fill.tolist(),
                    "pu_grid_shift_zyx": selected.grid_shift_zyx.astype(int).tolist(),
                    "pu_position_distance_mm": selected.position_distance_mm,
                    "pu_boundary_distance_difference_mm": abs(
                        negative_boundary
                        - float(
                            entity["signed_centroid_to_dominant_lobe_boundary_mm"]
                            or 0.0
                        )
                    ),
                }
            )
            output_rows.append(row)

    if len(output_rows) != len(represented):
        raise RuntimeError("ReX positive region rows were lost")
    metadata = {
        "format": "ctjepa-rex-phase2-regions-v1",
        "shard_id": args.shard_id,
        "source_manifest_sha256": sha256_file(manifest_path),
        "represented_entities": len(represented),
        "pu_matched_entities": sum(row["has_pu_match"] for row in output_rows),
        "pu_unmatched": dict(pu_reasons),
        "pu_semantics": (
            "unannotated exact-shape same-lobe region; positive-unlabeled in partial "
            "protocol scans and separate exhaustive sensitivity"
        ),
    }
    _write_table(output, output_rows, metadata)
    print(json.dumps(metadata, indent=2, sort_keys=True))


def finalize(args: argparse.Namespace) -> None:
    source_path = args.foundation_root / "rex" / "cache_manifest.json"
    source = json.loads(source_path.read_text())
    files = []
    represented = pu_matched = 0
    categories = Counter()
    protocols = Counter()
    pu_reasons = Counter()
    for shard_id in range(len(source["files"]["scans"])):
        path = _part_path(args.output_root, shard_id)
        if not path.is_file():
            raise RuntimeError(f"ReX Phase-2 shard {shard_id} is absent")
        parquet = pq.ParquetFile(path)
        metadata = json.loads(
            parquet.schema_arrow.metadata[b"ctjepa_rex_phase2_regions"]
        )
        represented += int(metadata["represented_entities"])
        pu_matched += int(metadata["pu_matched_entities"])
        pu_reasons.update(metadata["pu_unmatched"])
        table = pq.read_table(
            path, columns=["category", "annotation_scope", "has_pu_match"]
        )
        categories.update(table["category"].to_pylist())
        protocols.update(table["annotation_scope"].to_pylist())
        files.append(
            {
                "path": str(path.resolve()),
                "rows": parquet.metadata.num_rows,
                "bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            }
        )
    if represented != 4763:
        raise RuntimeError(f"ReX represented entity count changed: {represented}")
    result = {
        "format": "ctjepa-rex-phase2-region-manifest-v1",
        "status": "passed",
        "source_manifest": str(source_path.resolve()),
        "source_manifest_sha256": sha256_file(source_path),
        "represented_entities": represented,
        "entities_by_category": dict(categories),
        "entities_by_protocol": dict(protocols),
        "pu_matched_entities": pu_matched,
        "pu_matching_rate": pu_matched / represented,
        "pu_unmatched": dict(pu_reasons),
        "files": files,
    }
    _atomic_json(args.output_root / "manifest.json", result)
    print(json.dumps(result, indent=2, sort_keys=True))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--foundation-root", type=Path, default=DEFAULT_FOUNDATION)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--stage3-root", type=Path, default=DEFAULT_STAGE3)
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
