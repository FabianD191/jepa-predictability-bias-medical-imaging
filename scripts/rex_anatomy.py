#!/usr/bin/env python3
"""Build the 13-class thoracic anatomy cache for hidden-token recovery."""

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
from ctjepa.evaluation.spatial_foundation import (
    crop_array,
    rle_encode_labels,
    sha256_file,
)

FOUNDATION = Path("data/spatial")
STAGE3 = Path("data/canonical")
SCHEMA = Path("configs/annotations/totalsegmentator_total_v2_7_0.json")
OUTPUT = Path("data/analysis/rex-anatomy")

# Thirteen classes. Every source label was verified present in 24/24 sampled ReX
# crops. Structures that are typical reading targets on a thoracic CT are kept;
# the abdominal viscera that happen to fall in field (spleen, stomach, kidneys,
# pancreas, bowel) are deliberately excluded, except liver, which is the single
# largest structure in these crops and would otherwise leave a large, obviously
# identifiable region unlabelled.
CLASSES: tuple[tuple[str, tuple[int, ...]], ...] = (
    ("lung_upper_lobe_left", (10,)),
    ("lung_lower_lobe_left", (11,)),
    ("lung_upper_lobe_right", (12,)),
    ("lung_middle_lobe_right", (13,)),
    ("lung_lower_lobe_right", (14,)),
    ("trachea", (16,)),
    ("esophagus", (15,)),
    ("heart", (51,)),
    ("aorta", (52,)),
    ("liver", (5,)),
    ("vertebrae", tuple(range(26, 51))),
    ("autochthon", (86, 87)),
    ("chest_wall_bone", (*range(92, 116), 116, 117)),
)


def _atomic_table(
    path: Path, rows: list[dict[str, Any]], metadata: dict[str, Any]
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pylist(rows).replace_schema_metadata(
        {b"ctjepa_v2_rex_anatomy": json.dumps(metadata, sort_keys=True).encode()}
    )
    temporary = path.with_name(f".{path.name}.{os.getpid()}.partial")
    pq.write_table(table, temporary, compression="zstd", compression_level=6)
    temporary.replace(path)


def build_remap(schema: dict[str, Any]) -> tuple[np.ndarray, list[str]]:
    """Dense uint8 lookup from TotalSegmentator label to 1-based class id."""
    available = {int(key) for key in schema["labels"]}
    remap = np.zeros(256, dtype=np.uint8)
    names: list[str] = []
    for position, (name, sources) in enumerate(CLASSES, start=1):
        missing = [value for value in sources if value not in available]
        if missing:
            raise RuntimeError(f"{name}: labels absent from the schema: {missing}")
        for value in sources:
            if remap[value]:
                raise RuntimeError(f"label {value} assigned to two classes")
            remap[value] = position
        names.append(name)
    return remap, names


def build(args: argparse.Namespace) -> None:
    output = args.output_root / "parts" / f"part-{args.shard_id:04d}.parquet"
    if output.is_file():
        print(json.dumps({"status": "already_complete", "shard": args.shard_id}))
        return
    manifest = json.loads(
        (args.foundation_root / "rex" / "cache_manifest.json").read_text()
    )
    if not 0 <= args.shard_id < len(manifest["files"]["scans"]):
        raise ValueError("shard outside the ReX foundation")
    scans = pq.read_table(manifest["files"]["scans"][args.shard_id]["path"]).to_pylist()
    if not scans:
        _atomic_table(output, [{"sample_id": ""}], {"status": "empty"})
        print(json.dumps({"status": "empty"}))
        return

    schema = json.loads(args.schema.read_text())
    remap, names = build_remap(schema)
    corpus = Stage3Corpus(args.stage3_root)
    entries = corpus.entries([row["sample_id"] for row in scans], ("seg",))
    rows: list[dict[str, Any]] = []
    coverage = np.zeros(len(names) + 1, dtype=np.int64)
    for scan in scans:
        sample_id = scan["sample_id"]
        segmentation = np.asarray(
            corpus.read_array(entries[(sample_id, "seg")]), dtype=np.uint8
        )
        shape = tuple(int(value) for value in scan["canonical_shape_zyx"])
        if segmentation.shape != shape:
            raise RuntimeError(f"{sample_id}: anatomy geometry mismatch")
        bbox = tuple(int(value) for value in scan["stage4_crop_bbox_zyx_exclusive"])
        labels = crop_array(remap[segmentation], bbox)
        if labels.shape != tuple(int(value) for value in scan["stage4_crop_shape_zyx"]):
            raise RuntimeError(
                f"{sample_id}: cropped anatomy does not match the stage4 crop"
            )
        present = np.unique(labels)
        coverage[present[present > 0]] += 1
        starts, lengths, values = rle_encode_labels(labels)
        rows.append(
            {
                "sample_id": sample_id,
                "anatomy_crop_rle_starts_i64": starts,
                "anatomy_crop_rle_lengths_i64": lengths,
                "anatomy_crop_rle_values_u8": values,
                "classes_present": int((present > 0).sum()),
            }
        )
    metadata = {
        "format": "ctjepa-v2-rex-anatomy-part-v1",
        "shard_id": args.shard_id,
        "rows": len(rows),
        "class_names": names,
        "class_sources": {name: list(sources) for name, sources in CLASSES},
        "schema_id": schema["schema_id"],
        "schema_sha256": sha256_file(args.schema),
        "source": "CT-RATE publisher TotalSegmentator 2.7.0 pseudo-labels",
        "scans_with_class": {
            names[i - 1]: int(coverage[i]) for i in range(1, len(names) + 1)
        },
        "note": (
            "separate v2 cache for the R1 anatomy arm; the frozen v1 ReX "
            "foundation anatomy and the same-lobe support used elsewhere are unchanged"
        ),
    }
    _atomic_table(output, rows, metadata)
    print(json.dumps({**metadata, "status": "passed"}, indent=2, sort_keys=True))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shard-id", type=int, default=None)
    parser.add_argument("--shards", type=str, default=None)
    parser.add_argument("--foundation-root", type=Path, default=FOUNDATION)
    parser.add_argument("--stage3-root", type=Path, default=STAGE3)
    parser.add_argument("--schema", type=Path, default=SCHEMA)
    parser.add_argument("--output-root", type=Path, default=OUTPUT)
    args = parser.parse_args()
    if (args.shard_id is None) == (args.shards is None):
        raise SystemExit("pass exactly one of --shard-id or --shards")
    if args.shards is not None:
        start, stop = (int(value) for value in args.shards.split(":"))
        for shard in range(start, stop):
            args.shard_id = shard
            build(args)
    else:
        build(args)


if __name__ == "__main__":
    main()
