#!/usr/bin/env python3
"""Build checkpointable physical-coordinate token-organ labels for Stage C."""

from __future__ import annotations

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import torch
from ctjepa.data.stage3 import WORKING_SPACING_XYZ, IndexEntry, Stage3Corpus
from ctjepa.evaluation.cohorts import load_holdout_rows
from ctjepa.evaluation.descriptor import EvaluationRun
from ctjepa.evaluation.runtime import configured_path
from ctjepa.evaluation.token_label_cache import TokenAnnotation, TokenLabelCache
from ctjepa.evaluation.token_labels import (
    ORGANS,
    assign_token_majority,
    normalise_source_map,
    organ_centroids_mm,
    resample_label_map,
)

STAGE3 = configured_path("CTJEPA_CANONICAL_ROOT", "data/canonical")
PLAN = configured_path("CTJEPA_SAMPLING_METADATA", "data/sampling-metadata.parquet")
EMBED = configured_path("CTJEPA_EVAL_EMBED_ROOT", "artifacts/evaluation/embeddings")
OUTPUT = configured_path(
    "CTJEPA_EVAL_TOKEN_LABEL_ROOT", "artifacts/evaluation/token-labels"
)
SCHEMAS = configured_path("CTJEPA_ANNOTATION_SCHEMA_ROOT", "configs/annotations")
_ROOT: Path | None = None


def _init(root: str) -> None:
    global _ROOT
    _ROOT = Path(root)
    torch.set_num_threads(1)


def _one(
    item: tuple[dict[str, Any], IndexEntry, dict[str, Any], np.ndarray, np.ndarray],
) -> TokenAnnotation:
    if _ROOT is None:
        raise RuntimeError("worker not initialized")
    row, entry, schema, coords, extent = item
    source = Stage3Corpus(_ROOT).read_array(entry)
    common = normalise_source_map(source, schema)
    labels = resample_label_map(
        common, row["canonical_spacing_xyz"], WORKING_SPACING_XYZ
    )
    token_labels = assign_token_majority(labels, WORKING_SPACING_XYZ, coords, extent)
    centroids, counts = organ_centroids_mm(labels, WORKING_SPACING_XYZ)
    return TokenAnnotation(row["sample_id"], token_labels, centroids, counts).validate(
        len(ORGANS)
    )


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()


def _embedding_geometry(
    root: Path, wanted: set[str]
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    manifest = json.loads((root / "manifest.json").read_text())
    result = {}
    for record in manifest["shard_records"]:
        local = [i for i, x in enumerate(record["sample_ids"]) if x in wanted]
        if not local:
            continue
        with np.load(root / record["path"], allow_pickle=False) as data:
            ids = data["sample_ids"]
            offsets = data["token_offsets"]
            coords = data["coords_mm"]
            extents = data["token_extent_mm"]
            for i in local:
                start, stop = int(offsets[i]), int(offsets[i + 1])
                result[str(ids[i])] = (coords[start:stop].copy(), extents[i].copy())
    if set(result) != wanted:
        raise RuntimeError(
            f"embedding geometry join lost {len(wanted - set(result))} scans"
        )
    return result


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--dataset", required=True, choices=("abdomen_atlas_mini", "ct_rate", "merlin")
    )
    p.add_argument("--run", type=Path, help="evaluation run descriptor JSON")
    p.add_argument("--stage3-root", type=Path, default=STAGE3)
    p.add_argument("--plan", type=Path)
    p.add_argument("--embedding-root", type=Path)
    p.add_argument("--output-root", type=Path)
    p.add_argument("--schemas", type=Path, default=SCHEMAS)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--limit", type=int)
    args = p.parse_args()
    # Token labels are assigned by physical coords_mm boxes, so they are valid at
    # any token size -- but they are tied to the embedding cache that produced
    # those coordinates, which is why the roots come from the run descriptor.
    run = (
        EvaluationRun.resolve(args.run)
        if (args.run or not args.embedding_root)
        else None
    )
    plan = args.plan or (run.plan if run else PLAN)
    embedding_root = args.embedding_root or (run.embedding_root if run else EMBED)
    output_root = args.output_root or (run.token_label_root if run else OUTPUT)
    held = [r for r in load_holdout_rows(plan) if r["dataset"] == args.dataset]
    if args.dataset == "ct_rate":
        groups = {}
        for row in sorted(
            held, key=lambda x: (x["scan_id"], x["reconstruction_id"], x["sample_id"])
        ):
            groups.setdefault(row["scan_id"], row)
        held = list(groups.values())
    held = sorted(held, key=lambda x: x["sample_id"])
    held = held[: args.limit] if args.limit else held
    stage_rows = pq.read_table(
        args.stage3_root / "manifest.parquet",
        columns=[
            "sample_id",
            "annotation_schema_id",
            "has_seg_mask",
            "canonical_spacing_xyz",
        ],
    ).to_pylist()
    by_id = {r["sample_id"]: r for r in stage_rows}
    rows = []
    for value in held:
        source = by_id.get(value["sample_id"])
        if source and source["has_seg_mask"]:
            rows.append({**value, **source})
    unannotated = len(held) - len(rows)
    if unannotated:
        print(
            json.dumps(
                {"dataset": args.dataset, "unannotated_heldout_excluded": unannotated},
                sort_keys=True,
            ),
            flush=True,
        )
    schema_paths = {p.stem: p for p in args.schemas.glob("*.json")}
    schemas = {
        name: json.loads(path.read_text()) for name, path in schema_paths.items()
    }
    embed_manifest = json.loads(
        (embedding_root / args.dataset / "manifest.json").read_text()
    )
    provenance = {
        "dataset": args.dataset,
        "selection": "all corrected holdout rows; CT-RATE one deterministic reconstruction per acquisition",
        "coordinate_rule": "majority organ by physical coords_mm/token_extent_mm boxes",
        "embedding_provenance": embed_manifest["provenance"],
        "stage3_root": str(args.stage3_root),
        "schemas": {name: _sha(path) for name, path in schema_paths.items()},
        "working_spacing_xyz": WORKING_SPACING_XYZ,
        "token_extent_mm": (
            [round(v, 6) for v in run.encoder.token_extent_mm] if run else None
        ),
        "limit": args.limit,
        "unannotated_heldout_excluded": unannotated,
    }
    cache = TokenLabelCache(
        output_root / args.dataset, organ_names=ORGANS, provenance=provenance
    )
    cache.initialise()
    completed = cache.completed_ids()
    rows = [r for r in rows if r["sample_id"] not in completed]
    wanted = {r["sample_id"] for r in rows}
    geometry = (
        _embedding_geometry(embedding_root / args.dataset, wanted) if wanted else {}
    )
    corpus = Stage3Corpus(args.stage3_root)
    entries = corpus.entries(wanted, ["seg"])
    items = [
        (
            row,
            entries[(row["sample_id"], "seg")],
            schemas[row["annotation_schema_id"]],
            *geometry[row["sample_id"]],
        )
        for row in rows
    ]
    with ProcessPoolExecutor(
        max_workers=args.workers, initializer=_init, initargs=(str(args.stage3_root),)
    ) as pool:
        new = cache.write_many(pool.map(_one, items, chunksize=1), shard_scans=64)
    print(
        json.dumps(
            {
                "dataset": args.dataset,
                "new": new,
                "completed": len(cache.completed_ids()),
                "output": str(output_root / args.dataset),
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
