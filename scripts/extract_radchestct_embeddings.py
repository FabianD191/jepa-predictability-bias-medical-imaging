#!/usr/bin/env python3
"""Extract TAP-JEPA embeddings from the isolated RAD-ChestCT Stage4 cache."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ctjepa.evaluation.cache import EmbeddingCache
from ctjepa.evaluation.descriptor import EvaluationRun
from ctjepa.evaluation.extraction import FrozenProjectEncoder, stage4_rows
from ctjepa.evaluation.pack import EmbeddingPack
from ctjepa.evaluation.radchestct_labels import load_label_table

DEFAULT_STAGE4 = Path("data/radchestct-cache")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path)
    parser.add_argument("--stage4-root", type=Path, default=DEFAULT_STAGE4)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--pack-output", type=Path)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--shard-scans", type=int, default=512)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--build-pack", action="store_true")
    args = parser.parse_args()

    run = EvaluationRun.resolve(args.run)
    manifest = json.loads((args.stage4_root / "manifest.json").read_text())
    _label_metadata, label_rows = load_label_table(args.labels)
    wanted = sorted(row["sample_id"] for row in label_rows)
    if int(manifest.get("record_count", -1)) != len(wanted):
        raise RuntimeError(
            "RAD Stage4/label count mismatch; extraction requires a finalized cache"
        )
    if args.limit is not None:
        wanted = wanted[: args.limit]
    rows = stage4_rows(args.stage4_root / "index.parquet", wanted)

    producer = FrozenProjectEncoder(
        run.checkpoint,
        run.frozen_encoder_config(),
        args.stage4_root,
    )
    if run.checkpoint_sha256 and (
        producer.provenance.checkpoint_sha256 != run.checkpoint_sha256
    ):
        raise RuntimeError("RAD extraction checkpoint differs from run descriptor")
    root = args.output or run.embedding_root / "rad_chest_ct"
    cache = EmbeddingCache(
        root,
        producer.provenance,
        token_dtype=run.token_dtype,
        shard_scans=args.shard_scans,
    )
    cache.initialise()
    completed = cache.completed_ids()
    pending = [row for row in rows if row["sample_id"] not in completed]
    written = cache.write_many(producer.produce(pending, batch_size=args.batch_size))
    report = {
        "run": run.name,
        "dataset": "rad_chest_ct",
        "stage4_root": str(args.stage4_root),
        "requested": len(rows),
        "previously_completed": len(completed & set(wanted)),
        "new": written,
        "completed": len(cache.completed_ids()),
        "embedding_cache": str(root),
    }
    if args.build_pack:
        if len(cache.completed_ids()) != len(label_rows):
            raise RuntimeError("--build-pack requires all 3,630 RAD embeddings")
        pack_root = args.pack_output or run.run_root / "packs" / "rad_chest_ct"
        pack = EmbeddingPack.build(root, pack_root)
        report["pack"] = {
            "path": str(pack_root),
            "scans": len(pack),
            "tokens": int(pack.index["tokens"]),
            "token_dtype": pack.token_dtype,
        }
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
