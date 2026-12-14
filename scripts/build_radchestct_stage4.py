"""Convert publisher RAD-ChestCT ct-key NPZ files directly to the native cache."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from ctjepa.data.stage4 import encode_record
from ctjepa.evaluation.radchestct import prepare_stage4_hr
from ctjepa.evaluation.radchestct_labels import load_label_table


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--images", type=Path, required=True)
    p.add_argument("--labels", type=Path, required=True)
    p.add_argument("--output-root", type=Path, default=Path("data/radchestct-cache"))
    p.add_argument("--parts", type=int, default=32)
    p.add_argument("--part", type=int)
    p.add_argument("--finalize", action="store_true")
    args = p.parse_args()
    _, labels = load_label_table(args.labels)
    root = args.output_root
    root.mkdir(parents=True, exist_ok=True)
    if args.finalize:
        files = [root / f"part-{i:05d}.parquet" for i in range(args.parts)]
        rows = [r for f in files for r in pq.read_table(f).to_pylist()]
        ids = [r["sample_id"] for r in rows]
        if len(ids) != len(set(ids)) or set(ids) != {r["sample_id"] for r in labels}:
            raise RuntimeError("Incomplete or duplicated RAD cache")
        pq.write_table(
            pa.Table.from_pylist(rows), root / "index.parquet", compression="zstd"
        )
        (root / "manifest.json").write_text(
            json.dumps(
                {"format": "ctjepa-radchestct-stage4-hr-v1", "record_count": len(rows)},
                indent=2,
            )
            + "\n"
        )
        return
    if args.part is None or not 0 <= args.part < args.parts:
        raise ValueError("Supply --part in [0,parts), or --finalize")
    index_path = root / f"part-{args.part:05d}.parquet"
    if index_path.exists():
        raise FileExistsError(index_path)
    paths = {}
    for path in args.images.rglob("*.npz"):
        if path.stem in paths:
            raise ValueError(f"Duplicate scan filename: {path.stem}")
        paths[path.stem] = path
    target = root / f"part-{args.part:05d}.bin"
    rows = []
    with target.with_suffix(".partial").open("wb") as handle:
        for row in sorted(labels, key=lambda r: r["sample_id"])[
            args.part :: args.parts
        ]:
            with np.load(paths[row["scan_id"]], allow_pickle=False) as data:
                if set(data.files) != {"ct"}:
                    raise ValueError("Publisher NPZ must contain only ct")
                prepared = prepare_stage4_hr(data["ct"])
            meta = {
                k: row[k]
                for k in (
                    "sample_id",
                    "scan_id",
                    "patient_id_global",
                    "publisher_split",
                )
            }
            meta.update(
                dataset="rad_chest_ct",
                corrected_pretrain=False,
                spacing_xyz=[1.0, 1.0, 1.5],
                resampled_full_shape_zyx=list(prepared.resampled_full_shape_zyx),
                crop_bbox_zyx_exclusive_on_resampled_grid=list(
                    prepared.crop_bbox_zyx_exclusive
                ),
                geometry_transform="publisher_0.8mm_to_native_grid",
                padding_zyx=[[0, 0]] * 3,
            )
            payload = encode_record(prepared.image_zyx, prepared.body_zyx, meta)
            rows.append(
                {
                    **meta,
                    "shard_path": target.name,
                    "byte_offset": handle.tell(),
                    "byte_length": len(payload),
                    "shape_zyx": list(prepared.image_zyx.shape),
                }
            )
            handle.write(payload)
    target.with_suffix(".partial").replace(target)
    pq.write_table(pa.Table.from_pylist(rows), index_path, compression="zstd")
    print(json.dumps({"part": args.part, "records": len(rows)}))


if __name__ == "__main__":
    main()
