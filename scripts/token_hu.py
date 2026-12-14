#!/usr/bin/env python3
"""E2-token: per-token HU descriptors, the appearance baseline at the encoder's
own spatial support.

The token-level pathology probe compares a frozen encoder token against simple
appearance measured on exactly the same token, so the two see identical spatial
support by construction.  That removes the support mismatch the region-pooled E2
had to correct for with a separate oracle-segmentation column.

Token geometry is taken from the spatial-foundation scans table, whose
``token_coords_xyz_f32`` reproduces the embedding pack's own coordinates to 0.0,
so descriptor row i corresponds to pack row i.  The token grid is regular, so the
crop is reshaped into blocks rather than sliced token by token.  Blocks run past
the crop edge, and those voxels are padded with NaN and excluded from every
statistic rather than being filled with a fake attenuation value.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from scripts.exposure_replay import (
    FOUNDATION,
    STAGE4,
    _read_stage4,
    _rows,
    _stage4_lookup,
)

OUTPUT = Path("data/analysis/token-hu")
PATCH_ZYX = (16, 24, 24)
QUANTILES = (0.10, 0.50, 0.90)


def _token_descriptors(image: np.ndarray, grid_zyx, window_zyx) -> np.ndarray:
    """Mean, sd and three quantiles of HU inside every token box of the grid."""
    grid = tuple(int(v) for v in grid_zyx)
    start = tuple(int(v) for v in window_zyx)
    need = tuple(g * p for g, p in zip(grid, PATCH_ZYX))
    block = np.full(need, np.nan, dtype=np.float32)
    stop = tuple(
        min(s + n, image.shape[a]) for a, (s, n) in enumerate(zip(start, need))
    )
    extent = tuple(t - s for t, s in zip(stop, start))
    block[: extent[0], : extent[1], : extent[2]] = image[
        start[0] : stop[0], start[1] : stop[1], start[2] : stop[2]
    ].astype(np.float32)
    block = block.reshape(
        grid[0], PATCH_ZYX[0], grid[1], PATCH_ZYX[1], grid[2], PATCH_ZYX[2]
    )
    block = block.transpose(0, 2, 4, 1, 3, 5).reshape(grid[0] * grid[1] * grid[2], -1)
    with np.errstate(invalid="ignore"):
        mean = np.nanmean(block, axis=1)
        deviation = np.nanstd(block, axis=1)
        quantiles = np.nanquantile(block, QUANTILES, axis=1)
    return np.column_stack([mean, deviation, quantiles.T]).astype(np.float32)


def run(args: argparse.Namespace) -> None:
    manifest = json.loads(
        (args.foundation / args.dataset / "cache_manifest.json").read_text()
    )
    root = args.foundation / args.dataset
    scans = _rows(manifest, "scans", args.shard, local_dataset_root=root)
    lookup = _stage4_lookup(args.stage4)
    rows: list[dict] = []
    for scan in scans:
        sample_id = scan["sample_id"]
        if sample_id not in lookup:
            continue
        image, _body, _ = _read_stage4(lookup[sample_id], args.stage4)
        descriptors = _token_descriptors(
            np.asarray(image),
            scan["token_grid_shape_zyx"],
            scan["token_window_start_zyx"],
        )
        kept = np.frombuffer(scan["token_kept_flat_indices_i32"], dtype=np.int32)
        selected = descriptors[kept]
        if not np.isfinite(selected).all():
            selected = np.nan_to_num(selected, nan=-1024.0)
        rows.append(
            {
                "sample_id": sample_id,
                "tokens": int(len(kept)),
                "descriptor_f32": selected.tobytes(),
            }
        )
    directory = args.output / args.dataset
    directory.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pylist(rows).replace_schema_metadata(
        {
            b"ctjepa_e2_token_hu": json.dumps(
                {
                    "features": ["mean", "sd"]
                    + [f"q{int(q * 100)}" for q in QUANTILES],
                    "patch_zyx": list(PATCH_ZYX),
                    "dataset": args.dataset,
                    "row_order": "matches embedding pack token order",
                }
            ).encode()
        }
    )
    temporary = directory / f".shard-{args.shard:04d}.{os.getpid()}.parquet"
    pq.write_table(table, temporary, compression="zstd")
    temporary.replace(directory / f"shard-{args.shard:04d}.parquet")
    print(
        json.dumps({"dataset": args.dataset, "shard": args.shard, "scans": len(rows)})
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=("atlas", "rex"))
    parser.add_argument("--shard", type=int, required=True)
    parser.add_argument("--foundation", type=Path, default=FOUNDATION)
    parser.add_argument("--stage4", type=Path, default=STAGE4)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
