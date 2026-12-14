#!/usr/bin/env python3
"""H5: where inside an organ does a finding recur?

H4/H4b normalized position against the *scan's body bounding box*, which is
governed by field of view, reconstructed extent and crop as much as by anatomy.
This works instead in a coordinate frame built from each patient's own organ, so
"where in the liver" means the same thing across patients without registering
any image to any other.

Frame.  For one organ in one scan, take its voxel mask, convert voxel indices to
millimetres, and record the organ's centroid and its per-axis standard deviation.
A point x becomes u = (x - centre) / scale.  Axes stay canonical (RAS: u_x is
left-right, u_y anterior-posterior, u_z cranio-caudal), so projections remain
readable as coronal and axial views and there is no eigenvector sign or ordering
ambiguity to resolve.  The frame therefore removes organ position and organ size
but not organ shape, which is the honest ceiling without registration.

Organs.  Liver, pancreas and each kidney separately (AbdomenAtlas), and both
lungs as one structure (ReXGroundingCT, lobes 10-14 unioned as requested).  A
right kidney is mirrored onto the left by negating u_x, so both sides share one
frame and one sample.

Two maps on a common 32^3 grid over u in [-3, 3]^3:

  q  the *generic organ*: the fraction of scans whose organ covers each cell.
     Accumulated as a per-scan indicator, so a large organ does not outvote a
     small one.
  p  the *recurrence map*: density of finding centroids in the same frame.

Under the null that a finding is equally likely anywhere inside its organ, p is
proportional to q.  Everything reported is a departure from that null, not from
a uniform cube, which is what makes organs of different shapes comparable.

Confounders handled explicitly: lesion size (one centroid per finding, so a large
finding does not contribute more mass), instances per patient (each finding is
weighted 1/count within its patient, so one patient with twenty lesions does not
dominate), sample size (every index is reported against a matched null drawn at
the observed n), patient correlation (bootstrap over patients), and truncated
organs (a scan is dropped for an organ whose mask touches the crop boundary,
because its centroid and scale would be wrong).

Stage ``extract`` is a sharded CPU pass over the annotations; ``reduce`` computes
the indices and renders the figures.  No model, no image intensities.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from ctjepa.data.stage3 import Stage3Corpus
from ctjepa.evaluation.spatial_foundation import rle_decode, rle_decode_labels

from scripts.exposure_replay import ATLAS_SCHEMA, FOUNDATION, LOBE_LABELS, STAGE3, _rows

OUTPUT = Path("data/analysis/organ-recurrence")
GRID = 32
EXTENT = 3.0
MIN_ORGAN_VOXELS = 2000
MAX_ORGAN_SAMPLE = 200_000
ATLAS_ORGANS = {
    "liver": ("liver",),
    "pancreas": ("pancreas",),
    "kidney_left": ("kidney_left",),
    "kidney_right": ("kidney_right",),
}
ORGAN_OF_CLASS = {
    "liver_lesion": ("liver",),
    "pancreatic_lesion": ("pancreas",),
    "kidney_lesion": ("kidney_left", "kidney_right"),
}
REX_CATEGORIES = ("2a", "2b", "2c", "2d")
LR_AXIS = 2  # canonical orientation is RAS and arrays are ZYX, so axis 2 is left-right


def _edges() -> np.ndarray:
    return np.linspace(-EXTENT, EXTENT, GRID + 1)


def _histogram(u: np.ndarray) -> np.ndarray:
    edges = _edges()
    counts, _ = np.histogramdd(u, bins=(edges, edges, edges))
    return counts


def _frame(mask: np.ndarray, spacing_zyx: np.ndarray):
    """Centre and per-axis scale of one organ, in millimetres."""
    coordinates = np.argwhere(mask)
    if len(coordinates) < MIN_ORGAN_VOXELS:
        return None
    touching = bool(
        (coordinates.min(axis=0) == 0).any()
        or (coordinates.max(axis=0) == np.asarray(mask.shape) - 1).any()
    )
    millimetres = coordinates * spacing_zyx
    centre = millimetres.mean(axis=0)
    scale = millimetres.std(axis=0)
    scale[scale <= 1e-6] = 1.0
    return centre, scale, touching, len(coordinates), coordinates


def _normalize(
    points_zyx_voxel, centre, scale, spacing_zyx, mirror: bool
) -> np.ndarray:
    u = (np.atleast_2d(points_zyx_voxel) * spacing_zyx - centre) / scale
    if mirror:
        u[:, LR_AXIS] = -u[:, LR_AXIS]
    return u


def _atlas_organ_masks(sample_ids, scans_by_id, stage3_root: Path):
    schema = json.loads(ATLAS_SCHEMA.read_text())
    bits = {entry["name"]: int(entry["bit_index"]) for entry in schema["structures"]}
    corpus = Stage3Corpus(stage3_root)
    entries = corpus.entries(sorted(sample_ids), ("seg",))
    for sample_id in sorted(sample_ids):
        segmentation = np.asarray(
            corpus.read_array(entries[(sample_id, "seg")]), dtype=np.uint8
        )
        bbox = tuple(
            int(v) for v in scans_by_id[sample_id]["stage4_crop_bbox_zyx_exclusive"]
        )
        window = tuple(slice(bbox[a], bbox[a + 3]) for a in range(3))
        masks = {}
        for organ, structures in ATLAS_ORGANS.items():
            mask = np.logical_or.reduce(
                [
                    (segmentation[bits[n] // 8] & (1 << (bits[n] % 8))) != 0
                    for n in structures
                ]
            )
            masks[organ] = np.ascontiguousarray(mask[window])
        yield sample_id, masks


def extract(args: argparse.Namespace) -> None:
    manifest = json.loads(
        (args.foundation / args.dataset / "cache_manifest.json").read_text()
    )
    root = args.foundation / args.dataset
    scans = _rows(manifest, "scans", args.shard, local_dataset_root=root)
    entities = _rows(manifest, "entities", args.shard, local_dataset_root=root)
    scans_by_id = {row["sample_id"]: row for row in scans}
    by_scan: dict[str, list[dict]] = {}
    for entity in entities:
        if entity["sample_id"] not in scans_by_id:
            continue
        if args.dataset == "atlas":
            if (
                entity["lesion_class"] not in ORGAN_OF_CLASS
                or entity["crop_status"] == "excluded"
            ):
                continue
        elif (
            entity["category"] not in REX_CATEGORIES or not entity["canonical_nonempty"]
        ):
            continue
        by_scan.setdefault(entity["sample_id"], []).append(entity)

    grids: dict[str, np.ndarray] = {}
    scan_counts: dict[str, int] = {}
    rows: list[dict[str, Any]] = []
    # Per-scan organ frames are emitted so that anything else -- tokens, in
    # particular -- can be placed in the same normalized organ coordinates without
    # re-reading the segmentations.
    frames_out: list[dict[str, Any]] = []

    def organ_masks(sample_id):
        scan = scans_by_id[sample_id]
        shape = tuple(int(v) for v in scan["stage4_crop_shape_zyx"])
        anatomy = rle_decode_labels(
            scan["anatomy_crop_rle_starts_i64"],
            scan["anatomy_crop_rle_lengths_i64"],
            scan["anatomy_crop_rle_values_u8"],
            shape,
        )
        return {
            "lung": np.logical_or.reduce([anatomy == label for label in LOBE_LABELS])
        }

    source = (
        _atlas_organ_masks(list(scans_by_id), scans_by_id, args.stage3)
        if args.dataset == "atlas"
        else ((s, organ_masks(s)) for s in sorted(scans_by_id))
    )

    for sample_id, masks in source:
        scan = scans_by_id[sample_id]
        spacing_xyz = np.asarray(scan["canonical_spacing_xyz"], dtype=float)
        spacing_zyx = spacing_xyz[::-1].copy()
        shape = tuple(int(v) for v in scan["stage4_crop_shape_zyx"])
        frames = {}
        for organ, mask in masks.items():
            built = _frame(mask, spacing_zyx)
            if built is None:
                continue
            centre, scale, touching, voxels, coordinates = built
            frames[organ] = (centre, scale, touching, voxels)
            frames_out.append(
                {
                    "sample_id": sample_id,
                    "organ": organ,
                    "centre_z": float(centre[0]),
                    "centre_y": float(centre[1]),
                    "centre_x": float(centre[2]),
                    "scale_z": float(scale[0]),
                    "scale_y": float(scale[1]),
                    "scale_x": float(scale[2]),
                    "touches_crop": bool(touching),
                    "organ_voxels": int(voxels),
                    "spacing_z": float(spacing_zyx[0]),
                    "spacing_y": float(spacing_zyx[1]),
                    "spacing_x": float(spacing_zyx[2]),
                }
            )
            if touching and not args.keep_truncated:
                continue
            mirror = organ == "kidney_right"
            if len(coordinates) > MAX_ORGAN_SAMPLE:
                step = len(coordinates) // MAX_ORGAN_SAMPLE + 1
                coordinates = coordinates[::step]
            occupied = (
                _histogram(_normalize(coordinates, centre, scale, spacing_zyx, mirror))
                > 0
            )
            key = "kidney" if organ.startswith("kidney") else organ
            grids[key] = grids.get(key, np.zeros((GRID,) * 3)) + occupied
            scan_counts[key] = scan_counts.get(key, 0) + 1
            # ReX carries no unseen flag because corrected_pretrain is False for all
            # 950 of its scans, so every ReX scan is outside pretraining by definition
            held_out = (
                bool(scan["unseen_cv_eligible"]) if args.dataset == "atlas" else True
            )
            if held_out:
                heldout_key = key + "@heldout"
                grids[heldout_key] = (
                    grids.get(heldout_key, np.zeros((GRID,) * 3)) + occupied
                )
                scan_counts[heldout_key] = scan_counts.get(heldout_key, 0) + 1

        for entity in by_scan.get(sample_id, []):
            lesion = rle_decode(
                entity["crop_rle_starts_i64"], entity["crop_rle_lengths_i64"], shape
            )
            voxels = np.argwhere(lesion)
            if not len(voxels):
                continue
            if args.dataset == "atlas":
                category = entity["lesion_class"]
                candidates = ORGAN_OF_CLASS[category]
                overlap = {
                    o: int(lesion[masks[o]].sum()) for o in candidates if o in masks
                }
                organ = (
                    max(overlap, key=overlap.get)
                    if overlap and max(overlap.values()) > 0
                    else None
                )
                group_id, unseen = (
                    entity["study_group_id"],
                    bool(entity["unseen_cv_eligible"]),
                )
            else:
                category, organ = entity["category"], "lung"
                group_id, unseen = entity["patient_id"], True
            if organ is None or organ not in frames:
                continue
            centre, scale, touching, organ_voxels = frames[organ]
            if touching and not args.keep_truncated:
                continue
            u = _normalize(
                voxels.mean(axis=0), centre, scale, spacing_zyx, organ == "kidney_right"
            )[0]
            rows.append(
                {
                    "dataset": args.dataset,
                    "sample_id": sample_id,
                    "group_id": str(group_id),
                    "entity_id": str(entity["entity_id"]),
                    "category": category,
                    "organ": "kidney" if organ.startswith("kidney") else organ,
                    "side": organ,
                    "unseen_cv_eligible": unseen,
                    "volume_mm3": float(entity["volume_mm3"]),
                    "organ_voxels": int(organ_voxels),
                    "organ_touches_crop": bool(touching),
                    "u_z": float(u[0]),
                    "u_y": float(u[1]),
                    "u_x": float(u[2]),
                }
            )

    directory = args.output / args.dataset
    directory.mkdir(parents=True, exist_ok=True)
    payload = {f"grid_{k}": v for k, v in grids.items()}
    payload.update({f"count_{k}": np.asarray(v) for k, v in scan_counts.items()})
    temporary = directory / f".shard-{args.shard:04d}.{os.getpid()}.npz"
    np.savez_compressed(temporary, **payload)
    temporary.replace(directory / f"shard-{args.shard:04d}.npz")
    table = (
        pa.Table.from_pylist(rows)
        if rows
        else pa.table(
            {
                c: pa.array([], type=t)
                for c, t in [
                    ("dataset", pa.string()),
                    ("sample_id", pa.string()),
                    ("group_id", pa.string()),
                    ("entity_id", pa.string()),
                    ("category", pa.string()),
                    ("organ", pa.string()),
                    ("side", pa.string()),
                    ("unseen_cv_eligible", pa.bool_()),
                    ("volume_mm3", pa.float64()),
                    ("organ_voxels", pa.int64()),
                    ("organ_touches_crop", pa.bool_()),
                    ("u_z", pa.float64()),
                    ("u_y", pa.float64()),
                    ("u_x", pa.float64()),
                ]
            }
        )
    )
    pq.write_table(
        table, directory / f"shard-{args.shard:04d}.parquet", compression="zstd"
    )
    pq.write_table(
        pa.Table.from_pylist(frames_out)
        if frames_out
        else pa.table(
            {
                c: pa.array([], type=t)
                for c, t in [
                    ("sample_id", pa.string()),
                    ("organ", pa.string()),
                    ("centre_z", pa.float64()),
                    ("centre_y", pa.float64()),
                    ("centre_x", pa.float64()),
                    ("scale_z", pa.float64()),
                    ("scale_y", pa.float64()),
                    ("scale_x", pa.float64()),
                    ("touches_crop", pa.bool_()),
                    ("organ_voxels", pa.int64()),
                    ("spacing_z", pa.float64()),
                    ("spacing_y", pa.float64()),
                    ("spacing_x", pa.float64()),
                ]
            }
        ),
        directory / f"frames-{args.shard:04d}.parquet",
        compression="zstd",
    )
    print(
        json.dumps(
            {
                "dataset": args.dataset,
                "shard": args.shard,
                "lesions": len(rows),
                "organ_scans": scan_counts,
            }
        )
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=("atlas", "rex"))
    parser.add_argument("--shard", type=int, required=True)
    parser.add_argument("--foundation", type=Path, default=FOUNDATION)
    parser.add_argument("--stage3", type=Path, default=STAGE3)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--keep-truncated", action="store_true")
    extract(parser.parse_args())


if __name__ == "__main__":
    main()
