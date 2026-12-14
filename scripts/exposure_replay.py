#!/usr/bin/env python3
"""Replay production preprocessing/masks for the model-free E3a audit."""

from __future__ import annotations

import argparse
import json
import math
import os
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from ctjepa.data.stage3 import Stage3Corpus
from ctjepa.data.stage4 import read_record
from ctjepa.evaluation.e2_spatial import shift_mask
from ctjepa.evaluation.e3_replay import (
    PATCH_ZYX,
    SPACING_ZYX,
    SUPPORT_RADII_MM,
    region_token_distances_mm,
    replay_preprocessing,
    stable_seed,
    token_counts,
)
from ctjepa.evaluation.spatial_foundation import rle_decode, rle_decode_labels
from ctjepa.masks.sampler import MaskSampler, MaskSamplerConfig

FOUNDATION = Path("data/spatial")
REGIONS = Path("data/regions")
OUTPUT = Path("data/replay/e3a")
STAGE4 = Path("data/model-cache")
STAGE3 = Path("data/canonical")
ATLAS_SCHEMA = Path("configs/annotations/abdomenatlas3mini_masks_v1.json")
ATLAS_PARENTS = {
    "liver_lesion": ("liver",),
    "kidney_lesion": ("kidney_left", "kidney_right"),
    "pancreatic_lesion": ("pancreas",),
    "colon_lesion": ("colon",),
}
LOBE_LABELS = tuple(range(10, 15))


def _atomic_table(
    path: Path, rows: list[dict[str, Any]], metadata: dict[str, Any]
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pylist(rows).replace_schema_metadata(
        {b"ctjepa_phase3_e3a": json.dumps(metadata, sort_keys=True).encode()}
    )
    temporary = path.with_name(f".{path.name}.{os.getpid()}.partial")
    pq.write_table(table, temporary, compression="zstd", compression_level=6)
    temporary.replace(path)


def _rows(
    manifest: dict[str, Any],
    table: str,
    shard: int,
    *,
    local_dataset_root: Path,
) -> list[dict[str, Any]]:
    # Resolve part locations against the configured foundation directory.
    original = Path(manifest["files"][table][shard]["path"])
    local = local_dataset_root / "parts" / original.name
    return pq.read_table(local).to_pylist()


def _stage4_lookup(root: Path) -> dict[str, dict[str, Any]]:
    columns = ["sample_id", "shard_path", "byte_offset", "byte_length"]
    return {
        str(row["sample_id"]): row
        for row in pq.read_table(root / "index.parquet", columns=columns).to_pylist()
    }


def _read_stage4(row: dict[str, Any], root: Path):
    path = Path(row["shard_path"])
    if not path.is_absolute():
        path = root / path
    return read_record(path, int(row["byte_offset"]), int(row["byte_length"]))


def _wilson_half_width_worst(n: int, z: float = 1.96) -> float:
    return z * math.sqrt(0.25 / n + z * z / (4 * n * n)) / (1 + z * z / n)


def _summary(values: list[float], prefix: str) -> dict[str, Any]:
    array = np.asarray(values, dtype=float)
    array = array[np.isfinite(array)]
    if not len(array):
        return {
            f"{prefix}_n": 0,
            f"{prefix}_median": None,
            f"{prefix}_q25": None,
            f"{prefix}_q75": None,
            f"{prefix}_q90": None,
        }
    q25, median, q75, q90 = np.percentile(array, (25, 50, 75, 90))
    return {
        f"{prefix}_n": int(len(array)),
        f"{prefix}_median": float(median),
        f"{prefix}_q25": float(q25),
        f"{prefix}_q75": float(q75),
        f"{prefix}_q90": float(q90),
    }


def _atlas_supports(
    scans: list[dict[str, Any]],
    entities: list[dict[str, Any]],
    stage3_root: Path,
) -> dict[str, dict[str, np.ndarray]]:
    needed = {row["sample_id"] for row in entities}
    if not needed:
        return {}
    schema = json.loads(ATLAS_SCHEMA.read_text())
    bits = {entry["name"]: int(entry["bit_index"]) for entry in schema["structures"]}
    corpus = Stage3Corpus(stage3_root)
    entries = corpus.entries(sorted(needed), ("seg",))
    scan_of = {row["sample_id"]: row for row in scans}
    output: dict[str, dict[str, np.ndarray]] = {}
    for sample_id in sorted(needed):
        segmentation = np.asarray(
            corpus.read_array(entries[(sample_id, "seg")]), dtype=np.uint8
        )
        bbox = tuple(
            int(value) for value in scan_of[sample_id]["stage4_crop_bbox_zyx_exclusive"]
        )
        selected = tuple(slice(bbox[a], bbox[a + 3]) for a in range(3))
        local = {}
        for lesion_class, parents in ATLAS_PARENTS.items():
            mask = np.logical_or.reduce(
                [
                    (segmentation[bits[name] // 8] & (1 << (bits[name] % 8))) != 0
                    for name in parents
                ]
            )
            local[lesion_class] = np.ascontiguousarray(mask[selected])
        output[sample_id] = local
    return output


def _regions_for_scan(
    dataset: str,
    scan: dict[str, Any],
    entities: list[dict[str, Any]],
    matched: dict[str, dict[str, Any]],
    atlas_supports: dict[str, dict[str, np.ndarray]],
) -> tuple[list[dict[str, Any]], np.ndarray, np.ndarray]:
    shape = tuple(int(value) for value in scan["stage4_crop_shape_zyx"])
    records: list[dict[str, Any]] = []
    masks: list[np.ndarray] = []
    support_names: list[str] = []
    if dataset == "atlas":
        support_map = atlas_supports.get(scan["sample_id"], {})
    else:
        anatomy = rle_decode_labels(
            scan["anatomy_crop_rle_starts_i64"],
            scan["anatomy_crop_rle_lengths_i64"],
            scan["anatomy_crop_rle_values_u8"],
            shape,
        )
        support_map = {str(label): anatomy == label for label in LOBE_LABELS}
    for entity in sorted(entities, key=lambda row: row["entity_id"]):
        positive = rle_decode(
            entity["crop_rle_starts_i64"], entity["crop_rle_lengths_i64"], shape
        )
        if dataset == "atlas":
            category = entity["lesion_class"]
            group_id = entity["study_group_id"]
            fold = int(entity["unseen_outer_fold"])
            support_name = category
            protocol = "exhaustive_segmentation"
        else:
            category = entity["category"]
            group_id = entity["patient_id"]
            fold = int(entity["outer_fold"])
            support_name = str(entity.get("dominant_lobe_label"))
            protocol = entity["annotation_scope"]
        pair = matched.get(entity["entity_id"])
        base = {
            "entity_id": entity["entity_id"],
            "source_entity_id": entity["entity_id"],
            "sample_id": entity["sample_id"],
            "group_id": group_id,
            "outer_fold": fold,
            "category": category,
            "annotation_scope": protocol,
            "region_kind": "pathology",
            "pair_id": (pair.get("pair_id") or pair.get("pu_pair_id"))
            if pair
            else None,
            "normal_semantics": None,
            "equivalent_sphere_diameter_mm": entity.get(
                "equivalent_sphere_diameter_mm"
            ),
            "volume_mm3": entity.get("volume_mm3"),
            "connected_component_count": entity.get("connected_component_count"),
            "support_name": support_name,
        }
        records.append(base)
        masks.append(positive)
        support_names.append(support_name)
        if pair is not None:
            shift = (
                pair["voxel_shift_zyx"]
                if dataset == "atlas"
                else pair["pu_grid_shift_zyx"]
            )
            if dataset == "rex":
                shift = (np.asarray(shift, dtype=int) * np.asarray(PATCH_ZYX)).tolist()
            negative = shift_mask(positive, np.asarray(shift, dtype=int))
            records.append(
                {
                    **base,
                    "entity_id": str(entity["entity_id"]) + ":normal",
                    "region_kind": "normal_control",
                    "normal_semantics": (
                        "verified_healthy_same_organ"
                        if dataset == "atlas"
                        else "positive_unlabeled_same_lobe"
                    ),
                }
            )
            masks.append(negative)
            support_names.append(support_name)
    supports_unique = sorted({name for name in support_names if name in support_map})
    support_index = {name: index for index, name in enumerate(supports_unique)}
    for record in records:
        record["support_index"] = support_index.get(record["support_name"], -1)
    region_array = np.stack(masks) if masks else np.zeros((0, *shape), dtype=bool)
    support_array = (
        np.stack([support_map[name] for name in supports_unique])
        if supports_unique
        else np.zeros((0, *shape), dtype=bool)
    )
    return records, region_array, support_array


def run(args: argparse.Namespace) -> None:
    if args.replays < 1:
        raise ValueError("replays must be positive")
    foundation_path = args.foundation_root / args.dataset / "cache_manifest.json"
    manifest = json.loads(foundation_path.read_text())
    if not 0 <= args.shard_id < len(manifest["files"]["scans"]):
        raise ValueError("shard outside the frozen foundation")
    entity_output = (
        args.output_root
        / args.dataset
        / "entities"
        / f"part-{args.shard_id:04d}.parquet"
    )
    scan_output = (
        args.output_root / args.dataset / "scans" / f"part-{args.shard_id:04d}.parquet"
    )
    if entity_output.is_file() and scan_output.is_file():
        print(
            json.dumps(
                {
                    "status": "already_complete",
                    "dataset": args.dataset,
                    "shard": args.shard_id,
                }
            )
        )
        return
    local_dataset_root = args.foundation_root / args.dataset
    scans = _rows(
        manifest, "scans", args.shard_id, local_dataset_root=local_dataset_root
    )
    if args.dataset == "atlas":
        scans = [row for row in scans if row["unseen_cv_eligible"]]
    all_entities = _rows(
        manifest, "entities", args.shard_id, local_dataset_root=local_dataset_root
    )
    if args.dataset == "atlas":
        entities = [
            row
            for row in all_entities
            if row["unseen_cv_eligible"] and row["crop_status"] != "excluded"
        ]
    else:
        entities = [
            row
            for row in all_entities
            if row["canonical_nonempty"] and row["crop_status"] != "excluded"
        ]
    entities_by_scan: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in entities:
        entities_by_scan[row["sample_id"]].append(row)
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
    supports = (
        _atlas_supports(scans, entities, args.stage3_root)
        if args.dataset == "atlas"
        else {}
    )
    lookup = _stage4_lookup(args.stage4_root)
    config = MaskSamplerConfig()
    entity_rows: list[dict[str, Any]] = []
    scan_rows: list[dict[str, Any]] = []
    device = torch.device("cuda")
    for scan in scans:
        sample_id = scan["sample_id"]
        image_np, body_np, _ = _read_stage4(lookup[sample_id], args.stage4_root)
        records, region_np, support_np = _regions_for_scan(
            args.dataset, scan, entities_by_scan[sample_id], matched, supports
        )
        replay = replay_preprocessing(
            torch.as_tensor(image_np, device=device),
            torch.as_tensor(body_np, device=device),
            torch.as_tensor(region_np, device=device),
            torch.as_tensor(support_np, device=device),
            seed=stable_seed("ctjepa-e3a-spatial-v1", f"{args.dataset}:{sample_id}"),
            include_intensity=False,
        )
        keep_flat = torch.nonzero(replay.prepared.keep, as_tuple=False).flatten()
        kept_grid = replay.prepared.grid_coordinates_zyx[replay.prepared.keep]
        region_counts_all = token_counts(replay.regions)
        region_counts_kept = region_counts_all[:, keep_flat].detach().cpu().numpy()
        support_counts_all = token_counts(replay.supports)
        support_counts_kept = support_counts_all[:, keep_flat].detach().cpu().numpy()
        distances = (
            region_token_distances_mm(replay.regions, keep_flat)
            if records
            else np.zeros((0, len(keep_flat)), dtype=np.float32)
        )
        sampler = MaskSampler(
            config,
            seed=stable_seed("ctjepa-e3a-mask-v1", f"{args.dataset}:{sample_id}"),
        )
        accumulators = []
        for _ in records:
            accumulators.append(
                {
                    "states": Counter(),
                    "modes": defaultdict(Counter),
                    "context_voxel_fraction": [],
                    "target_voxel_fraction": [],
                    "context_token_fraction": [],
                    "target_token_fraction": [],
                    "distance": [],
                    "same_distance": [],
                    **{f"support_{int(radius)}": [] for radius in SUPPORT_RADII_MM},
                }
            )
        positive_indices = [
            index
            for index, record in enumerate(records)
            if record["region_kind"] == "pathology"
        ]
        total_target_tokens = 0
        positive_target_tokens = 0
        mask_modes = Counter()
        for _ in range(args.replays):
            mask = sampler.sample_one(kept_grid)
            context = mask.context_indices.cpu().numpy().astype(np.int64)
            target = mask.target_indices.cpu().numpy().astype(np.int64)
            mask_modes[mask.mode] += 1
            total_target_tokens += len(target)
            if positive_indices:
                positive_target_tokens += int(
                    np.any(
                        region_counts_kept[positive_indices][:, target] > 0, axis=0
                    ).sum()
                )
            for index, (record, accumulator) in enumerate(zip(records, accumulators)):
                denominator = int(replay.region_voxels_after_crop[index])
                counts = region_counts_kept[index]
                visible = int(counts[context].sum())
                targeted = int(counts[target].sum())
                occupied = np.flatnonzero(counts > 0)
                if denominator == 0:
                    state = "crop_excluded"
                elif visible == denominator:
                    state = "fully_visible"
                elif visible > 0:
                    state = "partially_visible"
                elif targeted > 0:
                    state = "fully_hidden_targeted"
                else:
                    state = "fully_hidden_untargeted"
                accumulator["states"][state] += 1
                accumulator["modes"][mask.mode][state] += 1
                if denominator:
                    accumulator["context_voxel_fraction"].append(visible / denominator)
                    accumulator["target_voxel_fraction"].append(targeted / denominator)
                if len(occupied):
                    accumulator["context_token_fraction"].append(
                        float(np.isin(occupied, context).mean())
                    )
                    accumulator["target_token_fraction"].append(
                        float(np.isin(occupied, target).mean())
                    )
                if state == "fully_hidden_targeted":
                    local_distance = distances[index, context]
                    finite = np.isfinite(local_distance)
                    if finite.any():
                        accumulator["distance"].append(
                            float(local_distance[finite].min())
                        )
                    support_index = int(record["support_index"])
                    if support_index >= 0:
                        same = support_counts_kept[support_index, context] > 0
                        if (same & finite).any():
                            accumulator["same_distance"].append(
                                float(local_distance[same & finite].min())
                            )
                        for radius in SUPPORT_RADII_MM:
                            selected = same & finite & (local_distance <= radius)
                            volume = float(
                                support_counts_kept[support_index, context][
                                    selected
                                ].sum()
                                * np.prod(SPACING_ZYX)
                            )
                            accumulator[f"support_{int(radius)}"].append(volume)
        after_affine = replay.region_voxels_after_affine.cpu().numpy()
        after_crop = replay.region_voxels_after_crop.cpu().numpy()
        before = replay.region_voxels_before_affine.cpu().numpy()
        for index, (record, accumulator) in enumerate(zip(records, accumulators)):
            states = accumulator["states"]
            hidden = states["fully_hidden_targeted"] + states["fully_hidden_untargeted"]
            row = {
                **{
                    key: value
                    for key, value in record.items()
                    if key != "support_index"
                },
                "spatial_seed": stable_seed(
                    "ctjepa-e3a-spatial-v1", f"{args.dataset}:{sample_id}"
                ),
                "mask_seed": stable_seed(
                    "ctjepa-e3a-mask-v1", f"{args.dataset}:{sample_id}"
                ),
                "replays": args.replays,
                "wilson_worst_case_half_width": _wilson_half_width_worst(args.replays),
                "voxels_before_affine": int(before[index]),
                "voxels_after_affine": int(after_affine[index]),
                "voxels_after_crop": int(after_crop[index]),
                "affine_retained_fraction": float(after_affine[index] / before[index])
                if before[index]
                else None,
                "crop_retained_fraction_of_affine": float(
                    after_crop[index] / after_affine[index]
                )
                if after_affine[index]
                else None,
                "state_counts_json": json.dumps(dict(states), sort_keys=True),
                "mode_state_counts_json": json.dumps(
                    {
                        mode: dict(values)
                        for mode, values in accumulator["modes"].items()
                    },
                    sort_keys=True,
                ),
                "p_fully_visible": states["fully_visible"] / args.replays,
                "p_partially_visible": states["partially_visible"] / args.replays,
                "p_fully_hidden": hidden / args.replays,
                "p_hidden_targeted_given_hidden": states["fully_hidden_targeted"]
                / hidden
                if hidden
                else None,
                "p_crop_excluded": states["crop_excluded"] / args.replays,
                "mean_context_voxel_fraction": float(
                    np.mean(accumulator["context_voxel_fraction"])
                )
                if accumulator["context_voxel_fraction"]
                else None,
                "mean_target_voxel_fraction": float(
                    np.mean(accumulator["target_voxel_fraction"])
                )
                if accumulator["target_voxel_fraction"]
                else None,
                "mean_context_occupied_token_fraction": float(
                    np.mean(accumulator["context_token_fraction"])
                )
                if accumulator["context_token_fraction"]
                else None,
                "mean_target_occupied_token_fraction": float(
                    np.mean(accumulator["target_token_fraction"])
                )
                if accumulator["target_token_fraction"]
                else None,
                **_summary(accumulator["distance"], "nearest_visible_mm"),
                **_summary(
                    accumulator["same_distance"], "nearest_visible_same_organ_mm"
                ),
                "nearest_visible_mm_f32": np.asarray(
                    accumulator["distance"], dtype="<f4"
                ).tobytes(),
                "nearest_visible_same_organ_mm_f32": np.asarray(
                    accumulator["same_distance"], dtype="<f4"
                ).tobytes(),
            }
            for radius in SUPPORT_RADII_MM:
                row.update(
                    _summary(
                        accumulator[f"support_{int(radius)}"],
                        f"same_organ_support_within_{int(radius)}mm_mm3",
                    )
                )
                row[f"same_organ_support_within_{int(radius)}mm_mm3_f32"] = np.asarray(
                    accumulator[f"support_{int(radius)}"], dtype="<f4"
                ).tobytes()
            entity_rows.append(row)
        scan_rows.append(
            {
                "sample_id": sample_id,
                "dataset": args.dataset,
                "annotation_scope": scan.get(
                    "annotation_scope", "exhaustive_segmentation"
                ),
                "exhaustive_validation": bool(
                    scan.get("exhaustive_validation", args.dataset == "atlas")
                ),
                "positive_entities": len(positive_indices),
                "normal_controls": len(records) - len(positive_indices),
                "token_count": int(replay.prepared.keep.sum()),
                "replays": args.replays,
                "total_target_tokens": total_target_tokens,
                "positive_target_tokens": positive_target_tokens,
                "positive_targets_per_1000_target_tokens": 1000.0
                * positive_target_tokens
                / total_target_tokens,
                "mask_mode_counts_json": json.dumps(dict(mask_modes), sort_keys=True),
                "crop_start_zyx": list(replay.draw.crop_start_zyx),
                "angle_radians": replay.draw.angle_radians,
                "spatial_scale": replay.draw.scale,
                "translation_zyx": list(replay.draw.translation_zyx),
                "rope_scale": replay.draw.rope_scale,
            }
        )
        del replay
        torch.cuda.empty_cache()
    metadata = {
        "format": "ctjepa-phase3-e3a-part-v1",
        "dataset": args.dataset,
        "shard_id": args.shard_id,
        "replays_per_scan": args.replays,
        "precision_rule": "n=1600 gives worst-case Wilson 95% half-width <=0.025",
        "spatial_draws_per_scan": 1,
        "spatial_estimand": "mask probabilities conditional on one frozen training-distribution spatial draw per scan; cohort crop exclusions use independent draws across scans",
        "intensity_augmentation": False,
        "mask_config": config.__dict__,
        "region_rows": len(entity_rows),
        "scan_rows": len(scan_rows),
    }
    _atomic_table(entity_output, entity_rows, metadata)
    _atomic_table(scan_output, scan_rows, metadata)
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
    parser.add_argument("--region-root", type=Path, default=REGIONS)
    parser.add_argument("--output-root", type=Path, default=OUTPUT)
    parser.add_argument("--stage4-root", type=Path, default=STAGE4)
    parser.add_argument("--stage3-root", type=Path, default=STAGE3)
    args = parser.parse_args()
    run(args)


if __name__ == "__main__":
    main()
