#!/usr/bin/env python3
"""Build versioned alternative exact controls without changing Phase 2 outputs."""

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
from ctjepa.evaluation.control_robustness import (
    DEFAULT_CONTROL_COUNT,
    DEFAULT_MATCHING_CALIPER,
    select_exact_controls,
)
from ctjepa.evaluation.e2_spatial import decode_i32, token_translation_candidates
from ctjepa.evaluation.spatial_foundation import (
    crop_array,
    rle_decode,
    rle_decode_labels,
    sha256_file,
)

from scripts.atlas_regions import LESIONS, PARENTS, _mask
from scripts.rex_regions import LOBE_LABELS, _same_lobe_candidates

FOUNDATION = Path("data/spatial")
LEGACY_REGIONS = Path("data/regions")
OUTPUT = Path("data/control-regions")
STAGE3 = Path("data/canonical")
ATLAS_SCHEMA = Path("configs/annotations/abdomenatlas3mini_masks_v1.json")
SCOPE = {
    "atlas": ("kidney_lesion", "liver_lesion"),
    "rex": ("2a", "2b", "2c", "2d"),
}


def _atomic_table(
    path: Path, rows: list[dict[str, Any]], metadata: dict[str, Any]
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pylist(rows).replace_schema_metadata(
        {b"ctjepa_control_robustness": json.dumps(metadata, sort_keys=True).encode()}
    )
    temporary = path.with_name(f".{path.name}.{os.getpid()}.partial")
    pq.write_table(table, temporary, compression="zstd", compression_level=6)
    temporary.replace(path)


def _part(root: Path, dataset: str, shard: int) -> Path:
    return root / dataset / "parts" / f"part-{shard:04d}.parquet"


def _source_rows(
    manifest: dict[str, Any], table: str, shard: int
) -> list[dict[str, Any]]:
    return pq.read_table(manifest["files"][table][shard]["path"]).to_pylist()


def _control_row(
    *,
    dataset: str,
    shard: int,
    entity: dict[str, Any],
    legacy: dict[str, Any],
    selection,
    selected,
) -> dict[str, Any]:
    translation = selected.translation
    if dataset == "atlas":
        category = entity["lesion_class"]
        group_id = entity["study_group_id"]
        fold = int(entity["unseen_outer_fold"])
        pair_id = legacy["pair_id"]
        annotation_scope = "exhaustive_segmentation"
        legacy_rows = decode_i32(legacy["negative_token_rows_i32"])
        normal_semantics = "released-lesion-mask-negative_same-organ"
    else:
        category = entity["category"]
        group_id = entity["patient_id"]
        fold = int(entity["outer_fold"])
        pair_id = legacy["pu_pair_id"]
        annotation_scope = entity["annotation_scope"]
        legacy_rows = decode_i32(legacy["negative_token_rows_i32"])
        normal_semantics = "released-finding-mask-negative_same-lobe_PU"
    if selected.control_index == 0 and not np.array_equal(
        translation.negative_token_rows, legacy_rows
    ):
        raise RuntimeError(
            f"{entity['entity_id']}: regenerated legacy token rows differ"
        )
    return {
        "dataset": dataset,
        "shard_id": int(shard),
        "sample_id": entity["sample_id"],
        "entity_id": entity["entity_id"],
        "pair_id": pair_id,
        "group_id": group_id,
        "outer_fold": fold,
        "category": category,
        "annotation_scope": annotation_scope,
        "normal_semantics": normal_semantics,
        "control_index": int(selected.control_index),
        "control_label": selected.control_label,
        "selection_complete": len(selection.controls) == DEFAULT_CONTROL_COUNT,
        "valid_candidate_count": int(selection.valid_candidate_count),
        "caliper_candidate_count": int(selection.caliper_candidate_count),
        "nonoverlap_candidate_count": int(selection.nonoverlap_candidate_count),
        "legacy_candidate_rank": int(selection.legacy_rank),
        "control_token_rows_i32": np.asarray(
            translation.negative_token_rows, dtype="<i4"
        ).tobytes(),
        "fill_weights_f32": np.asarray(translation.fill_weights, dtype="<f4").tobytes(),
        "grid_shift_zyx": translation.grid_shift_zyx.astype(int).tolist(),
        "voxel_shift_zyx": translation.voxel_shift_zyx.astype(int).tolist(),
        "position_distance_mm": float(translation.position_distance_mm),
        "boundary_distance_difference_mm": float(
            translation.boundary_distance_difference_mm
        ),
        "matching_distance": float(translation.matching_distance),
        "control_voxels": int(selected.mask_zyx.sum()),
        "control_touches_crop_boundary": bool(
            selected.mask_zyx[0].any()
            or selected.mask_zyx[-1].any()
            or selected.mask_zyx[:, 0].any()
            or selected.mask_zyx[:, -1].any()
            or selected.mask_zyx[:, :, 0].any()
            or selected.mask_zyx[:, :, -1].any()
        ),
    }


def _atlas(
    args: argparse.Namespace,
    manifest: dict[str, Any],
    legacy_rows: list[dict[str, Any]],
):
    scans = _source_rows(manifest, "scans", args.shard_id)
    entities = _source_rows(manifest, "entities", args.shard_id)
    candidates = _source_rows(manifest, "normal_candidates", args.shard_id)
    legacy_by_entity = {
        row["entity_id"]: row
        for row in legacy_rows
        if row["lesion_class"] in SCOPE["atlas"]
    }
    entities = [row for row in entities if row["entity_id"] in legacy_by_entity]
    if not entities:
        return [], Counter()
    scans_by_id = {row["sample_id"]: row for row in scans}
    entities_by_scan: dict[str, list[dict[str, Any]]] = defaultdict(list)
    candidates_by_scan_class: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(
        list
    )
    for row in entities:
        entities_by_scan[row["sample_id"]].append(row)
    for row in candidates:
        candidates_by_scan_class[(row["sample_id"], row["lesion_class"])].append(row)
    schema = json.loads(args.atlas_schema.read_text())
    bits = {entry["name"]: int(entry["bit_index"]) for entry in schema["structures"]}
    corpus = Stage3Corpus(args.stage3_root)
    entries = corpus.entries(entities_by_scan, ("seg",))
    output: list[dict[str, Any]] = []
    attrition = Counter()
    for sample_id, local_entities in sorted(entities_by_scan.items()):
        scan = scans_by_id[sample_id]
        segmentation = np.asarray(
            corpus.read_array(entries[(sample_id, "seg")]), dtype=np.uint8
        )
        bbox = tuple(int(value) for value in scan["stage4_crop_bbox_zyx_exclusive"])
        lesion_masks = {name: _mask(segmentation, bits[name]) for name in LESIONS}
        all_lesions = crop_array(
            np.logical_or.reduce(list(lesion_masks.values())), bbox
        )
        parents = {
            lesion: crop_array(
                np.logical_or.reduce(
                    [_mask(segmentation, bits[parent]) for parent in PARENTS[lesion]]
                ),
                bbox,
            )
            for lesion in SCOPE["atlas"]
        }
        for entity in sorted(local_entities, key=lambda row: row["entity_id"]):
            category = entity["lesion_class"]
            positive = rle_decode(
                entity["crop_rle_starts_i64"],
                entity["crop_rle_lengths_i64"],
                scan["stage4_crop_shape_zyx"],
            )
            translations = token_translation_candidates(
                entity,
                scan,
                candidates_by_scan_class[(sample_id, category)],
                maximum=4096,
            )
            legacy = legacy_by_entity[entity["entity_id"]]
            selection = select_exact_controls(
                entity_id=entity["entity_id"],
                positive_mask_zyx=positive,
                support_mask_zyx=parents[category],
                excluded_mask_zyx=all_lesions,
                translations=translations,
                legacy_grid_shift_zyx=legacy["grid_shift_zyx"],
                control_count=args.control_count,
                matching_caliper=args.matching_caliper,
            )
            attrition[f"controls_{len(selection.controls)}"] += 1
            for selected in selection.controls:
                output.append(
                    _control_row(
                        dataset="atlas",
                        shard=args.shard_id,
                        entity=entity,
                        legacy=legacy,
                        selection=selection,
                        selected=selected,
                    )
                )
    return output, attrition


def _rex(
    args: argparse.Namespace,
    manifest: dict[str, Any],
    legacy_rows: list[dict[str, Any]],
):
    scans = _source_rows(manifest, "scans", args.shard_id)
    all_entities = _source_rows(manifest, "entities", args.shard_id)
    legacy_by_entity = {
        row["entity_id"]: row
        for row in legacy_rows
        if bool(row.get("has_pu_match")) and row["category"] in SCOPE["rex"]
    }
    wanted = [row for row in all_entities if row["entity_id"] in legacy_by_entity]
    if not wanted:
        return [], Counter()
    scans_by_id = {row["sample_id"]: row for row in scans}
    all_by_scan: dict[str, list[dict[str, Any]]] = defaultdict(list)
    wanted_by_scan: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in all_entities:
        if row["canonical_nonempty"] and row["crop_status"] != "excluded":
            all_by_scan[row["sample_id"]].append(row)
    for row in wanted:
        wanted_by_scan[row["sample_id"]].append(row)
    output: list[dict[str, Any]] = []
    attrition = Counter()
    for sample_id, local_entities in sorted(wanted_by_scan.items()):
        scan = scans_by_id[sample_id]
        shape = tuple(int(value) for value in scan["stage4_crop_shape_zyx"])
        anatomy = rle_decode_labels(
            scan["anatomy_crop_rle_starts_i64"],
            scan["anatomy_crop_rle_lengths_i64"],
            scan["anatomy_crop_rle_values_u8"],
            shape,
        )
        all_annotated = np.zeros(shape, dtype=bool)
        annotated_tokens: set[int] = set()
        masks: dict[str, np.ndarray] = {}
        for entity in all_by_scan[sample_id]:
            mask = rle_decode(
                entity["crop_rle_starts_i64"], entity["crop_rle_lengths_i64"], shape
            )
            masks[entity["entity_id"]] = mask
            all_annotated |= mask
            if int(entity.get("tokens_overlapping") or 0) > 0:
                annotated_tokens.update(
                    decode_i32(entity["token_row_ids_i32"]).tolist()
                )
        lobe_candidates = {
            label: _same_lobe_candidates(scan, anatomy, label, annotated_tokens)
            for label in LOBE_LABELS
        }
        for entity in sorted(local_entities, key=lambda row: row["entity_id"]):
            positive = masks[entity["entity_id"]]
            label = int(entity["dominant_lobe_label"])
            translations = token_translation_candidates(
                entity, scan, lobe_candidates[label], maximum=4096
            )
            legacy = legacy_by_entity[entity["entity_id"]]
            selection = select_exact_controls(
                entity_id=entity["entity_id"],
                positive_mask_zyx=positive,
                support_mask_zyx=anatomy == label,
                excluded_mask_zyx=all_annotated,
                translations=translations,
                legacy_grid_shift_zyx=legacy["pu_grid_shift_zyx"],
                control_count=args.control_count,
                matching_caliper=args.matching_caliper,
            )
            attrition[f"controls_{len(selection.controls)}"] += 1
            for selected in selection.controls:
                output.append(
                    _control_row(
                        dataset="rex",
                        shard=args.shard_id,
                        entity=entity,
                        legacy=legacy,
                        selection=selection,
                        selected=selected,
                    )
                )
    return output, attrition


def build(args: argparse.Namespace) -> None:
    output = _part(args.output_root, args.dataset, args.shard_id)
    if output.is_file():
        print(json.dumps({"status": "already_complete", "path": str(output)}))
        return
    manifest_path = args.foundation_root / args.dataset / "cache_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    if not 0 <= args.shard_id < len(manifest["files"]["scans"]):
        raise ValueError("shard is outside the frozen foundation")
    legacy_path = _part(args.legacy_region_root, args.dataset, args.shard_id)
    legacy_rows = (
        pq.read_table(legacy_path).to_pylist() if legacy_path.is_file() else []
    )
    rows, attrition = (
        _atlas(args, manifest, legacy_rows)
        if args.dataset == "atlas"
        else _rex(args, manifest, legacy_rows)
    )
    metadata = {
        "format": "ctjepa-control-robustness-regions-v1",
        "dataset": args.dataset,
        "shard_id": args.shard_id,
        "scope": list(SCOPE[args.dataset]),
        "control_count_requested": args.control_count,
        "matching_caliper": args.matching_caliper,
        "pairwise_control_nonoverlap": True,
        "alternative_labeling": "stable-hash order inside the geometry caliper",
        "rows": len(rows),
        "entities": len({row["entity_id"] for row in rows}),
        "complete_entities": len(
            {row["entity_id"] for row in rows if row["selection_complete"]}
        ),
        "attrition": dict(attrition),
        "foundation_manifest_sha256": sha256_file(manifest_path),
        "legacy_region_part_sha256": sha256_file(legacy_path)
        if legacy_path.is_file()
        else None,
    }
    _atomic_table(output, rows, metadata)
    print(json.dumps({**metadata, "status": "passed"}, indent=2, sort_keys=True))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("atlas", "rex"), required=True)
    parser.add_argument("--shard-id", type=int, required=True)
    parser.add_argument("--control-count", type=int, default=DEFAULT_CONTROL_COUNT)
    parser.add_argument(
        "--matching-caliper", type=float, default=DEFAULT_MATCHING_CALIPER
    )
    parser.add_argument("--foundation-root", type=Path, default=FOUNDATION)
    parser.add_argument("--legacy-region-root", type=Path, default=LEGACY_REGIONS)
    parser.add_argument("--output-root", type=Path, default=OUTPUT)
    parser.add_argument("--stage3-root", type=Path, default=STAGE3)
    parser.add_argument("--atlas-schema", type=Path, default=ATLAS_SCHEMA)
    build(parser.parse_args())


if __name__ == "__main__":
    main()
