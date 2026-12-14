#!/usr/bin/env python3
"""Build the instance-aware AbdomenAtlas side of the Phase-1 contract."""

from __future__ import annotations

import argparse
import json
import math
import os
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from ctjepa.data.stage3 import WORKING_SPACING_XYZ, Stage3Corpus
from ctjepa.evaluation.lesions import bin_counts, dominant_size_bins
from ctjepa.evaluation.spatial_foundation import (
    CANONICAL_SPACING_XYZ,
    CANONICAL_SPACING_ZYX,
    SPATIAL_CACHE_FORMAT,
    array_bytes,
    crop_array,
    entity_geometry,
    evaluation_token_grid,
    local_reference_hu,
    rle_encode,
    robust_summary,
    sha256_file,
    token_overlap,
    touches_bbox_boundary,
)
from scipy import ndimage
from scipy.spatial import cKDTree

DEFAULT_STAGE3 = Path("data/canonical")
DEFAULT_SCHEMA = Path("configs/annotations/abdomenatlas3mini_masks_v1.json")
DEFAULT_FOUNDATION = Path("data/spatial")
LESIONS = ("liver_lesion", "kidney_lesion", "pancreatic_lesion", "colon_lesion")
PARENTS = {
    "liver_lesion": ("liver",),
    "kidney_lesion": ("kidney_left", "kidney_right"),
    "pancreatic_lesion": ("pancreas",),
    "colon_lesion": ("colon",),
}


def _atomic_json(path: Path, value: Any) -> None:
    temporary = path.with_name(f".{path.name}.{os.getpid()}.partial")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def _write_table(
    path: Path, rows: list[dict[str, Any]], metadata: dict[str, Any]
) -> None:
    table = pa.Table.from_pylist(rows)
    table = table.replace_schema_metadata(
        {b"ctjepa_atlas_spatial_part": json.dumps(metadata, sort_keys=True).encode()}
    )
    temporary = path.with_name(f".{path.name}.{os.getpid()}.partial")
    pq.write_table(table, temporary, compression="zstd", compression_level=6)
    temporary.replace(path)


def _mask(seg: np.ndarray, bit: int) -> np.ndarray:
    return (seg[bit // 8] & (1 << (bit % 8))) != 0


def _geometry_in_full(mask: np.ndarray) -> dict[str, Any]:
    indices = np.argwhere(mask)
    starts = indices.min(axis=0)
    stops = indices.max(axis=0) + 1
    local = mask[
        tuple(slice(int(start), int(stop)) for start, stop in zip(starts, stops))
    ]
    result = entity_geometry(local, CANONICAL_SPACING_XYZ)
    result["centroid_xyz_mm"] = (
        np.asarray(result["centroid_xyz_mm"])
        + (starts * np.asarray(CANONICAL_SPACING_ZYX))[::-1]
    ).tolist()
    result["bbox_zyx_exclusive"] = [int(value) for value in np.r_[starts, stops]]
    return result


def _resample_components(labels: np.ndarray) -> np.ndarray:
    source = np.asarray(CANONICAL_SPACING_XYZ, dtype=np.float64)
    target = np.asarray(WORKING_SPACING_XYZ, dtype=np.float64)
    shape = tuple(
        max(1, int(round(n * s / t)))
        for n, s, t in zip(labels.shape, source[::-1], target[::-1])
    )
    # scipy order=0 uses a different tie convention than the historical torch
    # path, so import torch only here and preserve the deployed implementation.
    import torch
    import torch.nn.functional as functional

    tensor = torch.from_numpy(np.ascontiguousarray(labels.astype(np.float32)))[
        None, None
    ]
    return (
        functional.interpolate(tensor, size=shape, mode="nearest")[0, 0]
        .to(torch.int32)
        .numpy()
    )


def _boundary_tree(mask: np.ndarray) -> cKDTree | None:
    if not np.any(mask):
        return None
    boundary = mask & ~ndimage.binary_erosion(
        mask, structure=np.ones((3, 3, 3), dtype=np.uint8)
    )
    return cKDTree(np.argwhere(boundary) * np.asarray(CANONICAL_SPACING_ZYX))


def _signed_centroid_distance(
    centroid_xyz_mm: list[float], parent: np.ndarray, tree: cKDTree | None
) -> float | None:
    if tree is None:
        return None
    point = np.asarray(centroid_xyz_mm)[::-1]
    distance = float(tree.query(point)[0])
    voxel = np.rint(point / np.asarray(CANONICAL_SPACING_ZYX) - 0.5).astype(int)
    voxel = np.clip(voxel, 0, np.asarray(parent.shape) - 1)
    return distance if parent[tuple(voxel)] else -distance


def _component_separation(rows: list[dict[str, Any]]) -> None:
    if len(rows) < 2:
        for row in rows:
            row["nearest_instance_centroid_distance_mm"] = None
            row["maximum_instance_centroid_distance_mm"] = None
        return
    points = np.asarray([row["centroid_xyz_mm"] for row in rows], dtype=np.float64)
    distances = np.linalg.norm(points[:, None, :] - points[None, :, :], axis=-1)
    np.fill_diagonal(distances, np.inf)
    for index, row in enumerate(rows):
        finite = distances[index][np.isfinite(distances[index])]
        row["nearest_instance_centroid_distance_mm"] = float(finite.min())
        row["maximum_instance_centroid_distance_mm"] = float(finite.max())


def _crop_boundary(mask: np.ndarray) -> bool | None:
    if not np.any(mask):
        return None
    indices = np.argwhere(mask)
    bbox = np.r_[indices.min(axis=0), indices.max(axis=0) + 1]
    return touches_bbox_boundary(bbox, mask.shape)


def _scan(
    row: dict[str, Any],
    corpus: Stage3Corpus,
    entries: dict[tuple[str, str], Any],
    bits: dict[str, int],
    schema: dict[str, Any],
) -> tuple[
    dict[str, Any], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]
]:
    sample_id = row["sample_id"]
    image = np.asarray(corpus.read_array(entries[(sample_id, "img")]), dtype=np.int16)
    body = np.asarray(corpus.read_array(entries[(sample_id, "body")])) != 0
    seg = np.asarray(corpus.read_array(entries[(sample_id, "seg")]), dtype=np.uint8)
    if not (
        image.shape == body.shape == seg.shape[-3:] == tuple(row["canonical_shape_zyx"])
    ):
        raise RuntimeError(f"{sample_id}: Atlas Stage3 geometry mismatch")
    lesion_masks = {name: _mask(seg, bits[name]) for name in LESIONS}
    all_lesions = np.logical_or.reduce(list(lesion_masks.values()))
    parents = {
        name: np.logical_or.reduce(
            [_mask(seg, bits[parent]) for parent in PARENTS[name]]
        )
        for name in LESIONS
    }
    crop_bbox = tuple(int(value) for value in row["stage4_crop_bbox_zyx_exclusive"])
    body_crop = crop_array(body, crop_bbox)
    grid = evaluation_token_grid(body_crop, crop_bbox)
    int(np.prod(np.asarray((16, 24, 24))))
    entities: list[dict[str, Any]] = []
    aggregates: list[dict[str, Any]] = []
    candidates: list[dict[str, Any]] = []
    by_class_entities: dict[str, list[dict[str, Any]]] = {}
    all_lesions_crop = crop_array(all_lesions, crop_bbox)
    all_lesion_token_ids, _, _ = token_overlap(all_lesions_crop, grid)
    all_lesion_token_set = set(int(value) for value in all_lesion_token_ids)
    for lesion_index, lesion_name in enumerate(LESIONS):
        lesion = lesion_masks[lesion_name]
        component_map, component_count = ndimage.label(
            lesion, structure=np.ones((3, 3, 3), dtype=np.uint8)
        )
        slices = ndimage.find_objects(component_map)
        class_rows: list[dict[str, Any]] = []
        diameters: list[float] = []
        exact_overlap = np.zeros(len(grid.kept_flat_indices), dtype=np.float32)
        dominant_component = np.zeros(len(grid.kept_flat_indices), dtype=np.int32)
        dominant_fill = np.zeros(len(grid.kept_flat_indices), dtype=np.float32)
        volume_ratio = np.zeros(len(grid.kept_flat_indices), dtype=np.float32)
        parent = parents[lesion_name]
        parent_union = parent | lesion
        parent_tree = _boundary_tree(parent_union)
        healthy = parent & ~lesion
        parent_hu = robust_summary(image[healthy], "parent_organ_hu")
        for source_component_id, component_slice in enumerate(slices, 1):
            if component_slice is None:
                continue
            local_labels = component_map[component_slice]
            local_mask = local_labels == source_component_id
            np.asarray([part.start for part in component_slice], dtype=int)
            entity = np.zeros_like(lesion, dtype=bool)
            entity[component_slice] = local_mask
            geometry = _geometry_in_full(entity)
            stable_order = len(class_rows) + 1
            entity_id = f"atlas:{sample_id}:{lesion_name}:cc{stable_order:04d}"
            cropped = crop_array(entity, crop_bbox)
            rle_starts, rle_lengths, crop_voxels = rle_encode(cropped)
            token_ids, fills, represented_voxels = token_overlap(cropped, grid)
            exact_overlap[token_ids] += fills
            larger = fills > dominant_fill[token_ids]
            winner_ids = token_ids[larger]
            dominant_fill[winner_ids] = fills[larger]
            dominant_component[winner_ids] = stable_order
            ratio = geometry["volume_mm3"] / float(np.prod(grid.token_extent_mm_xyz))
            volume_ratio[winner_ids] = ratio
            entity_hu = robust_summary(image[entity], "lesion_hu")
            mean_delta = None
            median_delta = None
            standardized = None
            if entity_hu["lesion_hu_n"] and parent_hu["parent_organ_hu_n"]:
                mean_delta = (
                    entity_hu["lesion_hu_mean"] - parent_hu["parent_organ_hu_mean"]
                )
                median_delta = (
                    entity_hu["lesion_hu_median"] - parent_hu["parent_organ_hu_median"]
                )
                pooled = math.sqrt(
                    (
                        entity_hu["lesion_hu_std"] ** 2
                        + parent_hu["parent_organ_hu_std"] ** 2
                    )
                    / 2.0
                )
                standardized = mean_delta / pooled if pooled > 1e-6 else None
            local_hu = local_reference_hu(
                image,
                entity,
                all_lesions,
                support_zyx=parent_union,
                inner_mm=3.0,
                outer_mm=6.0,
            )
            local_hu = {
                (
                    "local_3to6mm" + key.removeprefix("local_reference")
                    if key.startswith("local_reference")
                    else "local_3to6mm_" + key
                ): value
                for key, value in local_hu.items()
                if not key.startswith("finding_hu_")
            }
            parent_overlap = int(np.count_nonzero(entity & parent_union))
            record = {
                "entity_id": entity_id,
                "sample_id": sample_id,
                "case_id": row["case_id"],
                "study_group_id": row["study_group_id"],
                "outer_fold": row["outer_fold"],
                "unseen_cv_eligible": row["unseen_cv_eligible"],
                "unseen_outer_fold": row["unseen_outer_fold"],
                "project_fixed_role": row["project_fixed_role"],
                "lesion_class": lesion_name,
                "source_component_id": source_component_id,
                "stable_component_order": stable_order,
                **geometry,
                **entity_hu,
                **parent_hu,
                **local_hu,
                "delta_hu_mean": mean_delta,
                "delta_hu_median": median_delta,
                "abs_delta_hu_mean": abs(mean_delta)
                if mean_delta is not None
                else None,
                "standardized_delta_hu": standardized,
                "parent_organ_names": list(PARENTS[lesion_name]),
                "parent_organ_support_fraction": parent_overlap
                / geometry["canonical_voxels"],
                "signed_centroid_to_parent_boundary_mm": _signed_centroid_distance(
                    geometry["centroid_xyz_mm"], parent_union, parent_tree
                ),
                "crop_status": (
                    "excluded"
                    if crop_voxels == 0
                    else (
                        "partial"
                        if crop_voxels < geometry["canonical_voxels"]
                        else "complete"
                    )
                ),
                "crop_voxels": crop_voxels,
                "crop_represented_fraction": crop_voxels / geometry["canonical_voxels"],
                "crop_rle_starts_i64": rle_starts,
                "crop_rle_lengths_i64": rle_lengths,
                "touches_canonical_boundary": touches_bbox_boundary(
                    geometry["bbox_zyx_exclusive"], entity.shape
                ),
                "touches_stage4_crop_boundary": _crop_boundary(cropped),
                "token_row_ids_i32": array_bytes(token_ids, "<i4"),
                "token_fill_f32": array_bytes(fills, "<f4"),
                "tokens_overlapping": int(len(token_ids)),
                "token_represented_voxels": represented_voxels,
                "token_represented_fraction": represented_voxels
                / geometry["canonical_voxels"],
                "token_fill_mean": float(fills.mean()) if len(fills) else None,
                "token_fill_max": float(fills.max()) if len(fills) else None,
            }
            class_rows.append(record)
            entities.append(record)
            diameters.append(geometry["equivalent_sphere_diameter_mm"])
        _component_separation(class_rows)
        by_class_entities[lesion_name] = class_rows
        diameters_array = np.asarray(diameters, dtype=np.float64)
        aggregates.append(
            {
                "sample_id": sample_id,
                "lesion_class": lesion_name,
                "component_count": int(component_count),
                "component_diameters_mm": diameters,
                "scan_bin_counts": bin_counts(diameters).astype(int).tolist(),
                "max_diameter_mm": float(diameters_array.max())
                if len(diameters)
                else 0.0,
                "exact_token_overlap_f16": array_bytes(exact_overlap, "<f2"),
                "exact_dominant_size_bin_u8": array_bytes(
                    dominant_size_bins(dominant_component, diameters), np.uint8
                ),
                "exact_dominant_volume_ratio_f32": array_bytes(volume_ratio, "<f4"),
            }
        )
        if class_rows:
            parent_crop = crop_array(parent_union, crop_bbox)
            parent_ids, parent_fills, _ = token_overlap(parent_crop, grid)
            for token_id, parent_fill in zip(parent_ids, parent_fills):
                token_id = int(token_id)
                if parent_fill < 0.25 or token_id in all_lesion_token_set:
                    continue
                flat_grid_id = int(grid.kept_flat_indices[token_id])
                grid_cell = np.asarray(
                    np.unravel_index(flat_grid_id, grid.grid_shape_zyx), dtype=int
                )
                coord = grid.coords_mm_xyz[token_id]
                candidates.append(
                    {
                        "normal_candidate_id": (
                            f"atlas-normal:{sample_id}:{lesion_name}:t{token_id:05d}"
                        ),
                        "sample_id": sample_id,
                        "case_id": row["case_id"],
                        "study_group_id": row["study_group_id"],
                        "lesion_class": lesion_name,
                        "parent_organ_names": list(PARENTS[lesion_name]),
                        "token_row_id": token_id,
                        "token_grid_flat_index": flat_grid_id,
                        "token_coord_xyz_mm": coord.astype(float).tolist(),
                        "parent_organ_fill": float(parent_fill),
                        "signed_token_center_to_parent_boundary_mm": _signed_centroid_distance(
                            coord.astype(float).tolist(), parent_union, parent_tree
                        ),
                        "touches_token_window_boundary": bool(
                            np.any(grid_cell == 0)
                            or np.any(grid_cell == np.asarray(grid.grid_shape_zyx) - 1)
                        ),
                        "candidate_semantics": (
                            "stable healthy-parent-organ token building block; Phase 2 "
                            "assembles geometry-matched multi-token pseudo-regions"
                        ),
                    }
                )
    scan_row = {
        **row,
        "token_grid_shape_zyx": list(grid.grid_shape_zyx),
        "token_window_start_zyx": list(grid.window_start_zyx),
        "token_window_shape_zyx": list(grid.window_shape_zyx),
        "token_padded_shape_zyx": list(grid.padded_shape_zyx),
        "token_extent_mm_xyz": grid.token_extent_mm_xyz.astype(float).tolist(),
        "token_count": int(len(grid.kept_flat_indices)),
        "token_kept_flat_indices_i32": array_bytes(grid.kept_flat_indices, "<i4"),
        "token_coords_xyz_f32": array_bytes(grid.coords_mm_xyz, "<f4"),
        "token_body_occupancy_f32": array_bytes(grid.occupancy, "<f4"),
        "lesion_entity_counts": [len(by_class_entities[name]) for name in LESIONS],
        "lesion_classes": list(LESIONS),
    }
    return scan_row, entities, aggregates, candidates


def _part_paths(root: Path, shard_id: int) -> dict[str, Path]:
    part = root / "atlas" / "parts"
    return {
        "scans": part / f"scans-{shard_id:04d}.parquet",
        "entities": part / f"entities-{shard_id:04d}.parquet",
        "aggregates": part / f"aggregates-{shard_id:04d}.parquet",
        "normal_candidates": part / f"normal-candidates-{shard_id:04d}.parquet",
        "audit": part / f"audit-{shard_id:04d}.json",
    }


def build(args: argparse.Namespace) -> None:
    foundation = json.loads((args.foundation_root / "manifest.json").read_text())
    rows = pq.read_table(args.foundation_root / "atlas_cases.parquet").to_pylist()
    selected = [
        row
        for index, row in enumerate(rows)
        if index % args.num_shards == args.shard_id
    ]
    paths = _part_paths(args.foundation_root, args.shard_id)
    if all(path.exists() for path in paths.values()):
        print(json.dumps({"status": "already_complete", "shard": args.shard_id}))
        return
    if any(path.exists() for path in paths.values()):
        raise RuntimeError(f"partial Atlas output exists for shard {args.shard_id}")
    paths["scans"].parent.mkdir(parents=True, exist_ok=True)
    schema = json.loads(args.schema.read_text())
    bits = {entry["name"]: int(entry["bit_index"]) for entry in schema["structures"]}
    needed = set(LESIONS) | {value for names in PARENTS.values() for value in names}
    if missing := needed - set(bits):
        raise RuntimeError(f"Atlas schema lacks {sorted(missing)}")
    corpus = Stage3Corpus(args.stage3_root)
    entries = corpus.entries(
        (row["sample_id"] for row in selected), ("img", "body", "seg")
    )
    scan_rows: list[dict[str, Any]] = []
    entity_rows: list[dict[str, Any]] = []
    aggregate_rows: list[dict[str, Any]] = []
    candidate_rows: list[dict[str, Any]] = []
    for index, row in enumerate(selected, 1):
        scan, entities, aggregates, candidates = _scan(
            row, corpus, entries, bits, schema
        )
        scan_rows.append(scan)
        entity_rows.extend(entities)
        aggregate_rows.extend(aggregates)
        candidate_rows.extend(candidates)
        print(
            json.dumps(
                {
                    "event": "scan_complete",
                    "shard": args.shard_id,
                    "position": index,
                    "scans": len(selected),
                    "sample_id": row["sample_id"],
                    "entities": len(entities),
                    "normal_candidates": len(candidates),
                },
                sort_keys=True,
            ),
            flush=True,
        )
    metadata = {
        "format": SPATIAL_CACHE_FORMAT,
        "dataset": "abdomen_atlas_mini",
        "shard_id": args.shard_id,
        "num_shards": args.num_shards,
        "atlas_cases_manifest_sha256": foundation["tables"]["atlas_cases"]["sha256"],
        "schema": str(args.schema.resolve()),
        "schema_sha256": sha256_file(args.schema),
    }
    _write_table(paths["scans"], scan_rows, {**metadata, "table": "scans"})
    _write_table(paths["entities"], entity_rows, {**metadata, "table": "entities"})
    _write_table(
        paths["aggregates"], aggregate_rows, {**metadata, "table": "aggregates"}
    )
    _write_table(
        paths["normal_candidates"],
        candidate_rows,
        {**metadata, "table": "normal_candidates"},
    )
    audit = {
        **metadata,
        "status": "passed",
        "scans": len(scan_rows),
        "entities": len(entity_rows),
        "aggregates": len(aggregate_rows),
        "normal_candidates": len(candidate_rows),
        "parts": {
            name: {"path": str(path.resolve()), "sha256": sha256_file(path)}
            for name, path in paths.items()
            if name != "audit"
        },
    }
    _atomic_json(paths["audit"], audit)
    print(json.dumps(audit, indent=2, sort_keys=True))


def _all_parts(root: Path, kind: str, count: int) -> list[Path]:
    paths = [_part_paths(root, index)[kind] for index in range(count)]
    if missing := [str(path) for path in paths if not path.is_file()]:
        raise RuntimeError(f"missing Atlas {kind} parts: {missing[:5]}")
    return paths


def finalize(args: argparse.Namespace) -> None:
    parts = {
        kind: _all_parts(args.foundation_root, kind, args.num_shards)
        for kind in ("scans", "entities", "aggregates", "normal_candidates")
    }
    counts = {
        kind: sum(pq.ParquetFile(path).metadata.num_rows for path in paths)
        for kind, paths in parts.items()
    }
    if counts["scans"] != 9196 or counts["aggregates"] != 4 * 9196:
        raise RuntimeError(f"Atlas cache totals changed: {counts}")
    ids = []
    classes = Counter()
    crop = Counter()
    token_unrepresented = 0
    for path in parts["entities"]:
        for row in pq.read_table(
            path,
            columns=["entity_id", "lesion_class", "crop_status", "tokens_overlapping"],
        ).to_pylist():
            ids.append(row["entity_id"])
            classes[row["lesion_class"]] += 1
            crop[row["crop_status"]] += 1
            token_unrepresented += int(row["tokens_overlapping"] == 0)
    if len(ids) != len(set(ids)):
        raise RuntimeError("Atlas stable lesion entity IDs are not unique")
    candidates = []
    for path in parts["normal_candidates"]:
        candidates.extend(
            pq.read_table(path, columns=["normal_candidate_id"]).column(0).to_pylist()
        )
    if len(candidates) != len(set(candidates)):
        raise RuntimeError("Atlas stable normal candidate IDs are not unique")
    files = {
        kind: [
            {
                "path": str(path.resolve()),
                "sha256": sha256_file(path),
                "rows": pq.ParquetFile(path).metadata.num_rows,
                "bytes": path.stat().st_size,
            }
            for path in paths
        ]
        for kind, paths in parts.items()
    }
    result = {
        "format": SPATIAL_CACHE_FORMAT,
        "dataset": "abdomen_atlas_mini",
        "status": "passed",
        **counts,
        "lesion_entities_by_class": dict(classes),
        "crop_status": dict(crop),
        "token_unrepresented_entities": token_unrepresented,
        "stable_entity_ids_unique": True,
        "stable_normal_candidate_ids_unique": True,
        "patient_id_note": "case/study-grouped because patient IDs are unavailable",
        "normal_candidate_contract": (
            "healthy parent-organ production tokens are stable building blocks; "
            "geometry-matched multi-token pseudo-regions are selected only inside Phase 2 folds"
        ),
        "aggregate_compatibility": (
            "component diameters and bin counts are retained; "
            "exact canonical production-token overlap is stored separately"
        ),
        "files": files,
    }
    _atomic_json(args.foundation_root / "atlas" / "cache_manifest.json", result)
    print(json.dumps(result, indent=2, sort_keys=True))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage3-root", type=Path, default=DEFAULT_STAGE3)
    parser.add_argument("--schema", type=Path, default=DEFAULT_SCHEMA)
    parser.add_argument("--foundation-root", type=Path, default=DEFAULT_FOUNDATION)
    parser.add_argument("--num-shards", type=int, default=128)
    parser.add_argument("--shard-id", type=int)
    parser.add_argument("--finalize", action="store_true")
    args = parser.parse_args()
    if args.finalize:
        finalize(args)
    else:
        if args.shard_id is None or not 0 <= args.shard_id < args.num_shards:
            parser.error("build mode needs --shard-id in [0, num-shards)")
        build(args)


if __name__ == "__main__":
    main()
