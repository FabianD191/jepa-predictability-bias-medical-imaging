#!/usr/bin/env python3
"""Can a frozen token identify its annotated organ?

Probe fitting uses a class-stratified cap per training scan for tractability.
Evaluation uses every annotated foreground token in each held-out scan, so
prevalence, AUPRC, random AUPRC, and skill describe the natural foreground token
population rather than the class-stratified training sample.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from ctjepa.evaluation.cohorts import load_holdout_rows
from ctjepa.evaluation.descriptor import EvaluationRun
from ctjepa.evaluation.metric_tables import rows_from_metrics, write_metric_table
from ctjepa.evaluation.metrics import MetricSpec, bootstrap_metrics
from ctjepa.evaluation.pack import EmbeddingPack
from ctjepa.evaluation.protocols import _stable_fraction
from ctjepa.evaluation.token_label_cache import TokenLabelCache
from ctjepa.evaluation.token_labels import ORGANS
from ctjepa.evaluation.token_probes import fit_standardized_logistic

BACKGROUND = 0


def _fit_sample(
    targets: np.ndarray,
    scans: np.ndarray,
    train_scans: set[str],
    per_scan: int,
    seed: int,
) -> np.ndarray:
    """Class-stratified training sample retaining every represented organ."""
    selected = []
    for sample_id in sorted(train_scans):
        rows = np.flatnonzero(scans == sample_id)
        classes = np.unique(targets[rows])
        quota = max(1, per_scan // len(classes))
        local_seed = int(
            _stable_fraction(f"token-anatomy-fit:{seed}:{sample_id}") * (2**32)
        )
        generator = np.random.default_rng(local_seed)
        chosen: list[int] = []
        for value in classes:
            members = rows[targets[rows] == value]
            take = min(quota, members.size)
            chosen.extend(generator.choice(members, size=take, replace=False))
        remaining = np.setdiff1d(rows, np.asarray(chosen, dtype=np.int64))
        shortfall = per_scan - len(chosen)
        if shortfall > 0 and remaining.size:
            chosen.extend(
                generator.choice(
                    remaining,
                    size=min(shortfall, remaining.size),
                    replace=False,
                )
            )
        selected.extend(chosen)
    return np.asarray(selected, dtype=np.int64)


def _load_tokens(
    pack: EmbeddingPack,
    labels_by_sample: dict[str, np.ndarray],
    split_group_of: dict[str, str],
):
    features = []
    targets = []
    scans = []
    split_groups = []
    for sample_id, organ in sorted(labels_by_sample.items()):
        if sample_id not in pack or sample_id not in split_group_of:
            continue
        tokens = np.asarray(pack.tokens(sample_id), dtype=np.float32)
        if organ.shape[0] != tokens.shape[0]:
            raise RuntimeError(
                f"{sample_id}: {organ.shape[0]} labels for {tokens.shape[0]} tokens"
            )
        foreground = np.flatnonzero(organ != BACKGROUND)
        if not foreground.size:
            continue
        features.append(tokens[foreground])
        targets.append(organ[foreground])
        scans.extend([sample_id] * foreground.size)
        split_groups.extend([split_group_of[sample_id]] * foreground.size)
    if not features:
        raise RuntimeError("no annotated foreground tokens found")
    return (
        np.concatenate(features),
        np.concatenate(targets),
        np.asarray(scans),
        np.asarray(split_groups),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path)
    parser.add_argument("--dataset", default="abdomen_atlas_mini")
    parser.add_argument("--fit-tokens-per-scan", type=int, default=64)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--max-iterations", type=int, default=2000)
    parser.add_argument("--score-batch-tokens", type=int, default=100000)
    parser.add_argument("--minimum-positives", type=int, default=20)
    parser.add_argument("--bootstrap", type=int, default=500)
    parser.add_argument("--seed", type=int, default=20260803)
    parser.add_argument("--label-root", type=Path)
    parser.add_argument("--pack-root", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    run = EvaluationRun.resolve(args.run)
    label_root = (args.label_root or run.token_label_root) / args.dataset
    manifest = json.loads((label_root / "manifest.json").read_text())
    cache = TokenLabelCache(
        label_root, organ_names=ORGANS, provenance=manifest["provenance"]
    )
    pack = EmbeddingPack((args.pack_root or run.run_root / "packs") / args.dataset)
    holdout = [
        row for row in load_holdout_rows(run.plan) if row["dataset"] == args.dataset
    ]
    split_group_of = {
        str(row["sample_id"]): str(row["split_group_id"]) for row in holdout
    }
    labels_by_sample = {
        value.sample_id: np.asarray(value.labels)
        for value in cache.iter_values()
        if value.sample_id in split_group_of
    }

    features, targets, scans, split_groups = _load_tokens(
        pack, labels_by_sample, split_group_of
    )
    fold_of = {
        group: int(_stable_fraction(group) * args.folds) % args.folds
        for group in set(split_groups)
    }
    token_folds = np.asarray([fold_of[group] for group in split_groups])
    names = tuple(ORGANS)
    onehot = np.stack(
        [(targets == index + 1).astype(np.float64) for index in range(len(names))],
        axis=1,
    )
    scores = np.full(onehot.shape, np.nan, dtype=np.float64)
    fit_tokens_by_fold = []
    fit_diagnostics = []
    for fold in range(args.folds):
        train_scans = set(scans[token_folds != fold])
        train = _fit_sample(
            targets,
            scans,
            train_scans,
            args.fit_tokens_per_scan,
            args.seed + fold,
        )
        test = np.flatnonzero(token_folds == fold)
        if not train.size or not test.size:
            continue
        if np.unique(targets[train]).size < 2:
            continue
        probe = fit_standardized_logistic(
            np.array(features[train], dtype=np.float32, copy=True),
            targets[train],
            max_iterations=args.max_iterations,
            seed=args.seed + fold,
        )
        fit_tokens_by_fold.append(int(train.size))
        fit_diagnostics.append(
            {
                "fold": fold,
                "tokens": int(train.size),
                "iterations": probe.iterations,
                "converged": True,
            }
        )
        for start in range(0, test.size, args.score_batch_tokens):
            block = test[start : start + args.score_batch_tokens]
            decision = probe.decision_function_owned(
                np.array(features[block], dtype=np.float32, copy=True)
            )
            if decision.ndim == 1:
                decision = np.stack([-decision, decision], axis=1)
            for position, value in enumerate(probe.estimator.classes_):
                scores[block, int(value) - 1] = decision[:, position]

    if len(fit_diagnostics) != args.folds or not np.isfinite(scores).all():
        raise RuntimeError(
            f"token anatomy produced {len(fit_diagnostics)}/{args.folds} complete "
            "folds or left non-finite held-out scores"
        )

    output = args.output or (
        run.results / "tokens" / f"anatomy.{args.dataset}.unseen_cv.json"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    prediction_path = output.with_suffix(".predictions.npz")
    # Commit the expensive out-of-fold scores before grouped bootstrapping. If
    # reporting ever reaches a walltime, the fitted/scored result is recoverable
    # rather than requiring all five probes to be trained again.
    np.savez_compressed(
        prediction_path,
        scores=scores,
        labels=onehot,
        organ_ids=targets,
        sample_ids=scans,
        split_group_ids=split_groups,
        label_names=np.asarray(names),
    )

    spec = MetricSpec(
        label_names=names,
        grouping_unit="scan",
        minimum_positives=args.minimum_positives,
        bootstrap_replicates=args.bootstrap,
        seed=args.seed,
    )
    metrics = bootstrap_metrics(onehot, scores, scans.tolist(), spec)
    report = {
        "format": "ctjepa-token-anatomy-v3",
        "run": run.name,
        "checkpoint_sha256": run.checkpoint_sha256,
        "dataset": args.dataset,
        "token_extent_mm": [round(value, 4) for value in run.encoder.token_extent_mm],
        "question": "given one foreground token, which annotated organ contains it",
        "protocol": (
            f"{args.folds}-fold CV; split by the project split-group identifier "
            "(patient where available), bootstrap by scan"
        ),
        "probe": (
            "fold-standardized multiclass L2 logistic regression (C=1, balanced, "
            "convergence required); fit on up to "
            f"{args.fit_tokens_per_scan} class-stratified tokens per training scan; "
            "score every annotated foreground token in held-out scans"
        ),
        "fit_tokens_by_fold": fit_tokens_by_fold,
        "fit_diagnostics": fit_diagnostics,
        "evaluation_tokens": int(features.shape[0]),
        "evaluation_sampling": "all annotated foreground tokens; no subsampling",
        "scans": len(set(scans)),
        "split_groups": len(set(split_groups)),
        "organ_token_counts": {
            names[index]: int((targets == index + 1).sum())
            for index in range(len(names))
        },
        "metrics": metrics,
    }
    context = {
        "run": run.name,
        "checkpoint_sha256": run.checkpoint_sha256,
        "task": f"{args.dataset}_token_anatomy",
        "protocol": "unseen_cv",
        "scoring_unit": "token",
    }
    table_path = output.with_suffix(".metrics.csv")
    write_metric_table(
        table_path,
        rows_from_metrics(context, "multiclass_logistic", metrics),
    )
    report["predictions"] = str(prediction_path)
    report["metric_table"] = str(table_path)
    output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(output)
    print(table_path)
    print(prediction_path)


if __name__ == "__main__":
    main()
