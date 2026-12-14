#!/usr/bin/env python3
"""Lung tokens and whole-lung coordinates for the ReX organ-state UMAPs.

ReXGroundingCT and report-normal CT-RATE scans use the same five-lobe voxel union
from TotalSegmentator labels 10--14. Model-cache crop offsets are reconstructed
from the body bounding box with 10-voxel padding. Scans whose reconstructed extent
does not match the cached image shape are skipped and counted.

Each token records lung fill, side, and coordinates normalized by the whole-lung
voxel centroid and per-axis standard deviation.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from ctjepa.data.stage3 import Stage3Corpus
from ctjepa.evaluation.pack import EmbeddingPack
from scripts.exposure_replay import STAGE3

SCHEMA = Path("configs/annotations/totalsegmentator_total_v2_7_0.json")
MANIFEST = Path("data/canonical/manifest.parquet")
STAGE4_INDEX = Path("data/model-cache/index.parquet")
REX_PACK = Path("data/packs/rexgroundingct")
CTRATE_PACK = Path("data/evaluation/manuscript/packs/ct_rate")
MIL = Path("results/evaluation/mil-localization")
CTRATE_LABELS = Path("results/evaluation/scan-probe/predictions.npz")
CTRATE_LUNG_LABELS = (
    "Emphysema",
    "Atelectasis",
    "Lung nodule",
    "Lung opacity",
    "Pulmonary fibrotic sequela",
    "Mosaic attenuation pattern",
    "Peribronchial thickening",
    "Consolidation",
    "Bronchiectasis",
    "Interlobular septal thickening",
)
OUTPUT = Path("data/analysis/lung-tokens")
LEFT, RIGHT = (10, 11), (12, 13, 14)
TOKEN_MM = 24.0
PAD = 10


def _cohort() -> list[tuple[str, str]]:
    """ReX scans, plus CT-RATE scans reported normal for every lung finding."""
    archive = np.load(MIL / "rex" / "predictions.npz", allow_pickle=True)
    rows = [(str(s), "rex") for s in archive["sample_ids"]]
    clean = np.load(CTRATE_LABELS, allow_pickle=True)
    names = [str(v) for v in clean["label_names18"]]
    columns = [names.index(n) for n in CTRATE_LUNG_LABELS if n in names]
    known = {sample for sample, _ in rows}
    for index, sample in enumerate(str(v) for v in clean["ct_test_sample_ids"]):
        if sample not in known and np.all(clean["ct_test_labels"][index, columns] == 0):
            rows.append((sample, "ct_rate"))
    return rows


def run(args: argparse.Namespace) -> None:
    cohort = _cohort()
    cohort = [
        row for index, row in enumerate(cohort) if index % args.shards == args.shard
    ]
    labels = json.loads(SCHEMA.read_text())["labels"]
    assert {int(k) for k in labels if labels[k].startswith("lung_")} == set(
        LEFT + RIGHT
    )

    geometry = pq.read_table(
        MANIFEST,
        columns=[
            "sample_id",
            "body_bbox_zyx_exclusive",
            "array_shape_zyx",
            "canonical_spacing_xyz",
        ],
    ).to_pydict()
    geometry = {
        str(s): (b, a, sp)
        for s, b, a, sp in zip(
            geometry["sample_id"],
            geometry["body_bbox_zyx_exclusive"],
            geometry["array_shape_zyx"],
            geometry["canonical_spacing_xyz"],
        )
    }
    stage4 = pq.read_table(STAGE4_INDEX, columns=["sample_id", "shape_zyx"]).to_pydict()
    stage4 = {
        str(s): tuple(int(v) for v in shape)
        for s, shape in zip(stage4["sample_id"], stage4["shape_zyx"])
    }
    corpus = Stage3Corpus(args.stage3)
    packs = {"rex": EmbeddingPack(REX_PACK), "ct_rate": EmbeddingPack(CTRATE_PACK)}

    wanted = [s for s, _ in cohort if s in geometry and s in stage4]
    entries = corpus.entries(sorted(wanted), ("seg",))
    rows: list[dict] = []
    skipped = {"crop_mismatch": 0, "no_lung": 0, "not_in_pack": 0}

    for sample_id, cohort_name in cohort:
        pack = packs[cohort_name]
        if (
            sample_id not in pack
            or sample_id not in geometry
            or sample_id not in stage4
        ):
            skipped["not_in_pack"] += 1
            continue
        bbox, shape, spacing_xyz = geometry[sample_id]
        spacing_zyx = np.asarray(spacing_xyz, dtype=float)[::-1].copy()
        low = [max(int(bbox[a]) - PAD, 0) for a in range(3)]
        high = [min(int(bbox[a + 3]) + PAD, int(shape[a])) for a in range(3)]
        # self-check rather than trusting the reconstruction
        if tuple(h - l for l, h in zip(low, high)) != stage4[sample_id]:
            skipped["crop_mismatch"] += 1
            continue
        volume = np.asarray(corpus.read_array(entries[(sample_id, "seg")]))
        crop = volume[low[0] : high[0], low[1] : high[1], low[2] : high[2]]
        lung = np.isin(crop, LEFT + RIGHT)
        if lung.sum() < 2000:
            skipped["no_lung"] += 1
            continue
        left = np.isin(crop, LEFT)
        coordinates = np.argwhere(lung) * spacing_zyx
        centre = coordinates.mean(axis=0)
        scale = coordinates.std(axis=0)
        scale[scale <= 1e-6] = 1.0

        centres_xyz = np.asarray(pack.coords_mm(sample_id), dtype=float)
        half = TOKEN_MM / 2.0
        for token, centre_xyz in enumerate(centres_xyz):
            centre_zyx = centre_xyz[::-1]
            start = np.maximum(
                ((centre_zyx - half) / spacing_zyx).round().astype(int), 0
            )
            stop = np.minimum(
                ((centre_zyx + half) / spacing_zyx).round().astype(int),
                np.asarray(lung.shape),
            )
            if np.any(stop <= start):
                continue
            block = lung[start[0] : stop[0], start[1] : stop[1], start[2] : stop[2]]
            occupied = int(block.sum())
            if occupied == 0:
                continue
            side_block = left[
                start[0] : stop[0], start[1] : stop[1], start[2] : stop[2]
            ]
            u = (centre_zyx - centre) / scale
            rows.append(
                {
                    "sample_id": sample_id,
                    "cohort": cohort_name,
                    "token": int(token),
                    "lung_fill": float(occupied / block.size),
                    "side": "lung_left"
                    if int(side_block.sum()) * 2 >= occupied
                    else "lung_right",
                    "u_z": float(u[0]),
                    "u_y": float(u[1]),
                    "u_x": float(u[2]),
                }
            )

    directory = args.output
    directory.mkdir(parents=True, exist_ok=True)
    metadata = {
        "format": "ctjepa-v2-lung-tokens-v1",
        "shard": args.shard,
        "scans": len(cohort),
        "rows": len(rows),
        "skipped": skipped,
        "crop_rule": "body bbox padded by 10 voxels, clipped, verified against "
        "the stage-4 image shape per scan",
    }
    table = pa.Table.from_pylist(rows).replace_schema_metadata(
        {b"ctjepa_lung_tokens": json.dumps(metadata).encode()}
    )
    temporary = directory / f".shard-{args.shard:04d}.{os.getpid()}.parquet"
    pq.write_table(table, temporary, compression="zstd")
    temporary.replace(directory / f"shard-{args.shard:04d}.parquet")
    print(json.dumps(metadata))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shard", type=int, required=True)
    parser.add_argument("--shards", type=int, default=48)
    parser.add_argument("--stage3", type=Path, default=STAGE3)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
