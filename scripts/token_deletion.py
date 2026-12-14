#!/usr/bin/env python3
"""H1: where the MIL readout's scan-level evidence actually lives.

The v1 localization pass computed lesion-scoped metrics but persisted only four
of their fields, so the two that matter most for a shortcut argument were lost:

  deletion_delta_logit        full logit minus the attention-renormalized logit
                              after removing the lesion's own tokens.  Large and
                              positive means the readout *needs* the finding.
  region_only_minus_full      the renormalized logit over the lesion's tokens
                              alone, minus the full logit.  Large and positive
                              means the finding's tokens are locally far more
                              positive-evidence-dense than the scan as a whole.

Together they separate three regimes that attention share cannot:

  necessary and sufficient  -- the readout reads the finding (no shortcut),
  sufficient but redundant  -- the finding carries the evidence but so does the
                               rest of the scan, so deleting it costs nothing,
  neither                   -- the score comes from somewhere else entirely.

Nothing is refitted.  The frozen v1 head and its cached predictions are loaded,
`localization_metrics` is the same library function v1 used, and the recomputed
logits are asserted against the cached scores, so any difference from v1 is a
bug rather than a modelling choice.  The organ-region arm is recomputed too so
that the lesion and organ scopes are read from one identical pass.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from ctjepa.evaluation.descriptor import EvaluationRun
from ctjepa.evaluation.mil_localization import localization_metrics
from ctjepa.evaluation.mil_localization_data import AtlasRegionStore, RexRegionStore
from ctjepa.evaluation.pack import EmbeddingPack
from ctjepa.evaluation.spatial_foundation import sha256_file

from scripts.run_mil_localization import (
    DEFAULT_OLD_ROOT,
    DEFAULT_PRODUCTION_ROOT,
    DEFAULT_REX_PACK,
    DEFAULT_RUN,
    DEFAULT_SPATIAL,
    _atomic_json,
    _atomic_parquet,
    _maps,
    _model,
    _prefixed,
)

OUTPUT = Path("results/evaluation/token-deletion")
SOURCE = Path("results/evaluation/mil-localization")


def run(args: argparse.Namespace) -> None:
    evaluation = EvaluationRun.resolve(args.run)
    head_path = args.source / args.dataset / "head.pt"
    prediction_path = args.source / args.dataset / "predictions.npz"
    head = torch.load(head_path, map_location="cpu", weights_only=False)
    if head["checkpoint_sha256"] != evaluation.checkpoint_sha256:
        raise RuntimeError("the saved head is not bound to the production checkpoint")
    with np.load(prediction_path, allow_pickle=False) as archive:
        scores = np.asarray(archive["scores"], dtype=np.float64)
        labels = np.asarray(archive["labels"], dtype=np.float64)
        sample_ids = [str(value) for value in archive["sample_ids"]]
        group_ids = [str(value) for value in archive["group_ids"]]
        label_names = tuple(str(value) for value in archive["label_names"])
    if tuple(head["label_names"]) != label_names:
        raise RuntimeError("head and prediction label order differ")

    if args.dataset == "rex":
        pack = EmbeddingPack(args.rex_pack)
        store: Any = RexRegionStore(args.spatial_root / "rex" / "cache_manifest.json")
    else:
        pack = EmbeddingPack(args.production_pack_root / "abdomen_atlas_mini")
        store = AtlasRegionStore(
            args.spatial_root / "atlas" / "cache_manifest.json",
            args.anatomy_root / "abdomen_atlas_mini",
            wanted_ids=sample_ids,
        )
        store.anatomy.validate_provenance(
            evaluation.checkpoint_sha256, pack.token_extent_mm
        )

    device = torch.device("cpu")
    model = _model(head, len(label_names), device)
    rows: list[dict[str, Any]] = []
    worst_logit_difference = 0.0
    started = time.monotonic()

    for row_index, sample_id in enumerate(sample_ids):
        if sample_id not in pack:
            continue
        logits, attention, contribution = _maps(model, pack, sample_id, device)
        worst_logit_difference = max(
            worst_logit_difference,
            float(np.max(np.abs(logits - scores[row_index]))),
        )
        for column, class_name in enumerate(label_names):
            target = float(labels[row_index, column])
            if target != 1.0:
                continue  # lesion support exists only for positives
            alternatives = np.delete(attention, column, axis=1)
            lesion = store.lesion_region(sample_id, class_name)
            lesion_metrics = localization_metrics(
                attention[:, column],
                contribution[:, column],
                lesion,
                alternative_attention=alternatives,
            )
            organ, organ_semantics = store.organ_region(sample_id, class_name)
            organ_metrics = localization_metrics(
                attention[:, column],
                contribution[:, column],
                organ,
                alternative_attention=alternatives,
            )
            rows.append(
                {
                    "dataset": args.dataset,
                    "sample_id": sample_id,
                    "group_id": group_ids[row_index],
                    "class_name": class_name,
                    "class_index": column,
                    "score_logit": float(logits[column]),
                    "token_count": int(pack.length(sample_id)),
                    "lesion_region_name": lesion.name,
                    "organ_region_name": organ.name,
                    "organ_region_semantics": organ_semantics,
                    **_prefixed("lesion", lesion_metrics),
                    **_prefixed("organ", organ_metrics),
                }
            )
        if (row_index + 1) % 250 == 0:
            print(
                json.dumps({"scans_done": row_index + 1, "rows": len(rows)}), flush=True
            )

    output = args.output / args.dataset
    metadata = {
        "format": "ctjepa-v2-h1-label-route-v1",
        "dataset": args.dataset,
        "rows": len(rows),
        "scans": len(sample_ids),
        "head": str(head_path),
        "head_sha256": sha256_file(head_path),
        "predictions": str(prediction_path),
        "predictions_sha256": sha256_file(prediction_path),
        "checkpoint_sha256": evaluation.checkpoint_sha256,
        "maximum_logit_difference_from_cached": worst_logit_difference,
        "logit_tolerance": args.logit_tolerance,
        "logit_difference_note": (
            "cached scores were computed on GPU and this pass on CPU; the "
            "difference is float32 reduction order, not a modelling change"
        ),
        "head_refitted": False,
        "wall_seconds": time.monotonic() - started,
    }
    # The cached scores were produced on GPU; this pass runs on CPU, so float32
    # reduction order differs and an exact match is not achievable.  The observed
    # discrepancy is ~1e-4 on a logit scale of order 5.  Gate on a tolerance that
    # this explains but a genuine modelling difference would not, and record the
    # measured value so the claim is checkable rather than asserted.
    if worst_logit_difference > args.logit_tolerance:
        raise RuntimeError(
            f"recomputed logits differ from the cached scores by "
            f"{worst_logit_difference}, above the {args.logit_tolerance} tolerance"
        )
    _atomic_parquet(output / "label-route-records.parquet", rows, metadata)
    _atomic_json(output / "report.json", metadata)
    print(json.dumps(metadata, indent=2, sort_keys=True))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=("atlas", "rex"))
    parser.add_argument("--run", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--spatial-root", type=Path, default=DEFAULT_SPATIAL)
    parser.add_argument("--rex-pack", type=Path, default=DEFAULT_REX_PACK)
    parser.add_argument(
        "--production-pack-root", type=Path, default=DEFAULT_PRODUCTION_ROOT / "packs"
    )
    parser.add_argument(
        "--anatomy-root", type=Path, default=DEFAULT_OLD_ROOT / "token-labels"
    )
    parser.add_argument("--logit-tolerance", type=float, default=1e-3)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
