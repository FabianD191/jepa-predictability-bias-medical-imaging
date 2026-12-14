#!/usr/bin/env python3
"""Extract frozen scan embeddings for the cohort a run descriptor selects.

Checkpoint, encoder state, variant and token geometry all come from the
descriptor, which derived them from the checkpoint's own resolved config. There
is nothing to retype and nothing that can silently disagree with the model.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ctjepa.evaluation.cache import EmbeddingCache
from ctjepa.evaluation.cohorts import load_holdout_rows, load_plan_rows
from ctjepa.evaluation.descriptor import EvaluationRun
from ctjepa.evaluation.extraction import FrozenProjectEncoder, stage4_rows

DATASETS = ("abdomen_atlas_mini", "ct_rate", "merlin")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, help="evaluation run descriptor JSON")
    p.add_argument("--output", type=Path, help="override the descriptor embedding root")
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--shard-scans", type=int, default=512)
    p.add_argument("--limit", type=int)
    p.add_argument("--limit-per-dataset", type=int)
    p.add_argument("--dataset", choices=DATASETS)
    p.add_argument(
        "--scope",
        choices=("holdout", "dataset"),
        default="holdout",
        help=(
            "holdout: only records withheld from pretraining. dataset: every "
            "record, which the publisher-train protocols need in order to fit a "
            "probe on the same labelled data the published baselines used"
        ),
    )
    args = p.parse_args()
    run = EvaluationRun.resolve(args.run)
    root = args.output or run.embedding_root

    held = (
        load_holdout_rows(run.plan)
        if args.scope == "holdout"
        else load_plan_rows(run.plan)
    )
    if args.dataset:
        held = [r for r in held if r["dataset"] == args.dataset]
    held = sorted(held, key=lambda r: r["sample_id"])
    if args.limit_per_dataset is not None:
        if args.dataset:
            raise ValueError("--limit-per-dataset cannot be combined with --dataset")
        held = [
            row
            for dataset in DATASETS
            for row in [r for r in held if r["dataset"] == dataset][
                : args.limit_per_dataset
            ]
        ]
    if args.limit is not None:
        held = held[: args.limit]

    producer = FrozenProjectEncoder(
        run.checkpoint, run.frozen_encoder_config(), run.stage4_root
    )
    if run.checkpoint_sha256 and (
        producer.provenance.checkpoint_sha256 != run.checkpoint_sha256
    ):
        raise RuntimeError(
            f"{run.checkpoint}: sha256 {producer.provenance.checkpoint_sha256} "
            f"!= descriptor {run.checkpoint_sha256}"
        )

    # One cache per dataset, always. Every consumer joins on <root>/<dataset>, so
    # deriving the subdirectory here rather than trusting the caller to pass it
    # is what stops a cohort landing somewhere nothing will look for it.
    by_dataset: dict[str, list[dict]] = {}
    for row in held:
        by_dataset.setdefault(str(row["dataset"]), []).append(row)

    summary = {}
    for dataset in sorted(by_dataset):
        cache = EmbeddingCache(
            root / dataset,
            producer.provenance,
            token_dtype=run.token_dtype,
            shard_scans=args.shard_scans,
        )
        cache.initialise()
        completed = cache.completed_ids()
        wanted = [
            r["sample_id"]
            for r in by_dataset[dataset]
            if r["sample_id"] not in completed
        ]
        count = 0
        if wanted:
            rows = stage4_rows(run.index, wanted)
            count = cache.write_many(producer.produce(rows, batch_size=args.batch_size))
        summary[dataset] = {
            "new": count,
            "completed": len(cache.completed_ids()),
            "requested": len(by_dataset[dataset]),
            "output": str(root / dataset),
        }
    print(
        json.dumps(
            {
                "run": run.name,
                "state_key": run.encoder.state_key,
                "token_dtype": run.token_dtype,
                "scope": args.scope,
                "datasets": summary,
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
