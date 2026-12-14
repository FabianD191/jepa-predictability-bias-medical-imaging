#!/usr/bin/env python3
"""Lay a frozen embedding cache out for reading.

The shard cache is the durable write format; a pack is the same data as flat
memory-mappable binaries, so a probe reads a cohort without materialising it in
host RAM. Run once per dataset after extraction.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ctjepa.evaluation.descriptor import EvaluationRun
from ctjepa.evaluation.pack import DTYPES, EmbeddingPack

DATASETS = ("abdomen_atlas_mini", "ct_rate", "merlin")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, help="evaluation run descriptor JSON")
    p.add_argument("--datasets", nargs="+", choices=DATASETS, default=list(DATASETS))
    p.add_argument("--cache-root", type=Path, help="override the descriptor cache root")
    p.add_argument("--output", type=Path, help="override the descriptor pack root")
    p.add_argument(
        "--token-dtype",
        choices=sorted(DTYPES),
        help="requantise on the way out; defaults to whatever the cache stores",
    )
    args = p.parse_args()
    run = EvaluationRun.resolve(args.run)
    cache_root = args.cache_root or run.embedding_root
    pack_root = args.output or run.run_root / "packs"

    report = {"run": run.name, "packs": {}}
    for dataset in args.datasets:
        source = cache_root / dataset
        if not (source / "manifest.json").is_file():
            raise FileNotFoundError(source / "manifest.json")
        pack = EmbeddingPack.build(
            source, pack_root / dataset, token_dtype=args.token_dtype
        )
        report["packs"][dataset] = {
            "path": str(pack_root / dataset),
            "scans": len(pack),
            "width": pack.width,
            "token_dtype": pack.token_dtype,
            "tokens": int(pack.index["tokens"]),
            "bytes": sum(p.stat().st_size for p in (pack_root / dataset).glob("*.bin")),
        }
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
