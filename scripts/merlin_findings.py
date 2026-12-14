#!/usr/bin/env python3
"""Matched Merlin-30 frozen-encoder comparison on the official data split."""

from __future__ import annotations

import argparse
import hashlib
import json
import signal
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from ctjepa.evaluation.cohorts import load_plan_rows
from ctjepa.evaluation.descriptor import EvaluationRun
from ctjepa.evaluation.metrics import MetricSpec, bootstrap_metrics, point_metrics
from ctjepa.evaluation.pack import EmbeddingPack
from ctjepa.evaluation.protocols import build_cohort
from ctjepa.evaluation.scan_probe import LEARNING_RATES, POOLING_METHODS, ScanProbeGrid
from ctjepa.evaluation.tasks import load_label_set
from torch.nn import functional as F

from scripts.scan_probe import SortishBatchPlan, TokenBatchLoader, _score

FORMAT = "ctjepa-merlin30-matched-comparison-v1"
_STOP = False


def _stop(_signum, _frame):
    global _STOP
    _STOP = True


def _atomic_json(path: Path, value) -> None:
    temporary = path.with_name(path.name + ".partial")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def _digest(value) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def _masked_bce(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    keep = torch.isfinite(targets)
    if not keep.any():
        return logits.sum() * 0.0
    return F.binary_cross_entropy_with_logits(logits[keep].float(), targets[keep])


def _units_and_labels(run, tap, label_path):
    from ctjepa.evaluation.labels import read_csv

    rows = load_plan_rows(run.plan)
    labels = load_label_set(
        "merlin_findings", rows, {"merlin_findings": read_csv(label_path)}
    )
    cohort = build_cohort(rows, "merlin", "official", "volume")
    units = {}
    matrices = {}
    for split in ("train", "validation", "test"):
        selected = tuple(
            unit
            for unit in cohort.split(split)
            if unit.sample_ids[0] in labels.by_sample and unit.sample_ids[0] in tap
        )
        if not selected:
            raise RuntimeError(f"empty matched {split} split")
        units[split] = selected
        matrices[split] = np.stack(
            [labels.vector(unit.sample_ids[0]) for unit in selected]
        ).astype(np.float32)
    return rows, labels, units, matrices


def _save_grid(path, grid, optimizer, scheduler, step, signature):
    temporary = path.with_name(path.name + ".partial")
    torch.save(
        {
            "format": "ctjepa-merlin30-pooling-grid-v1",
            "signature_sha256": _digest(signature),
            "signature": signature,
            "step": step,
            "grid": grid.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
        },
        temporary,
    )
    temporary.replace(path)


def _train_grid(
    grid,
    tap,
    units,
    labels,
    *,
    device,
    steps,
    batch_size,
    seed,
    checkpoint_every,
    path,
    signature,
):
    ids = tuple(unit.sample_ids[0] for unit in units)
    by_id = dict(zip(ids, labels))
    plan = SortishBatchPlan(
        ids, tap, batch_size=batch_size, seed=seed, bucket_batches=20
    )
    loader = TokenBatchLoader(tap, device)
    optimizer = grid.optimizer(momentum=0.95, weight_decay=0.0)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=steps, eta_min=0.0
    )
    start = 0
    if path.exists():
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        if checkpoint.get("signature_sha256") != _digest(signature):
            raise RuntimeError("incompatible pooling-grid resume checkpoint")
        start = int(checkpoint["step"])
        grid.load_state_dict(checkpoint["grid"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
    grid.train()
    started = time.monotonic()
    for step in range(start, steps):
        batch_ids = plan.batch(step)
        tokens, valid = loader(batch_ids)
        targets = torch.as_tensor(
            np.stack([by_id[x] for x in batch_ids]), device=device
        )
        optimizer.zero_grad(set_to_none=True)
        losses = []
        for spec in grid.specs:
            with torch.autocast(
                device_type=device.type,
                dtype=torch.bfloat16,
                enabled=device.type == "cuda",
            ):
                logits = grid.candidates[spec.key](tokens, valid)
                loss = _masked_bce(logits, targets)
            loss.backward()
            losses.append(float(loss.detach()))
        optimizer.step()
        scheduler.step()
        complete = step + 1
        if complete % 25 == 0 or complete == steps:
            print(
                json.dumps(
                    {
                        "event": "grid_progress",
                        "step": complete,
                        "steps": steps,
                        "mean_candidate_loss": float(np.mean(losses)),
                        "steps_per_second": (complete - start)
                        / max(time.monotonic() - started, 1e-9),
                    }
                ),
                flush=True,
            )
        if complete % checkpoint_every == 0 or complete == steps or _STOP:
            _save_grid(path, grid, optimizer, scheduler, complete, signature)
        if _STOP:
            raise SystemExit(99)


def _metric(labels, scores, ids, names, replicates, seed):
    return bootstrap_metrics(
        labels,
        scores,
        ids,
        MetricSpec(
            tuple(names),
            "study",
            minimum_positives=1,
            bootstrap_replicates=replicates,
            seed=seed,
        ),
    )


def _per_label_ci(labels, scores, names, *, replicates, seed):
    from sklearn.metrics import average_precision_score, roc_auc_score

    rng = np.random.default_rng(seed)
    result = {}
    for column, name in enumerate(names):
        keep = np.isfinite(labels[:, column]) & np.isfinite(scores[:, column])
        y = labels[keep, column]
        p = scores[keep, column]
        auc, ap = [], []
        if len(y) and np.unique(y).size >= 2:
            for _ in range(replicates):
                rows = rng.integers(0, len(y), len(y))
                if np.unique(y[rows]).size < 2:
                    continue
                auc.append(roc_auc_score(y[rows], p[rows]))
                ap.append(average_precision_score(y[rows], p[rows]))
        result[name] = {
            "usable": len(auc),
            "auroc_95ci": (
                [float(x) for x in np.percentile(auc, [2.5, 97.5])] if auc else None
            ),
            "auprc_95ci": (
                [float(x) for x in np.percentile(ap, [2.5, 97.5])] if ap else None
            ),
        }
    return result


def _args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--tap-pack", type=Path, required=True)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--grid-steps", type=int, default=12500)
    parser.add_argument("--grid-batch-size", type=int, default=16)
    parser.add_argument("--eval-batch-size", type=int, default=16)
    parser.add_argument("--checkpoint-every", type=int, default=250)
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto")
    return parser.parse_args()


def main():
    args = _args()
    signal.signal(signal.SIGUSR1, _stop)
    signal.signal(signal.SIGTERM, _stop)
    args.output_root.mkdir(parents=True, exist_ok=True)
    report_path = args.output_root / "report.json"
    if report_path.exists():
        print(json.dumps({"event": "already_complete", "report": str(report_path)}))
        return
    device = torch.device(
        "cuda" if args.device == "auto" and torch.cuda.is_available() else args.device
    )
    if args.device == "auto" and not torch.cuda.is_available():
        device = torch.device("cpu")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    run = EvaluationRun.resolve(args.run)
    tap = EmbeddingPack(args.tap_pack)
    expected = {
        "checkpoint_sha256": run.checkpoint_sha256,
        "producer": "ctjepa_frozen_encoder",
        "producer_config": json.loads(
            json.dumps(asdict(run.frozen_encoder_config()), sort_keys=True)
        ),
    }
    if any(tap.provenance.get(key) != value for key, value in expected.items()):
        raise RuntimeError("TAP pack does not match the end-of-cooldown run descriptor")
    rows, label_set, units, labels = _units_and_labels(run, tap, args.labels)
    [
        unit.sample_ids[0]
        for split in ("train", "validation", "test")
        for unit in units[split]
    ]
    membership = {
        split: [unit.sample_ids[0] for unit in units[split]] for split in units
    }
    _atomic_json(
        args.output_root / "split_membership.json",
        {
            "format": "ctjepa-merlin30-membership-v1",
            "digest_sha256": _digest(membership),
            "counts": {k: len(v) for k, v in membership.items()},
            "paper_historical_counts": {
                "train": 15331,
                "validation": 5060,
                "test": 5137,
            },
            "exclusion_note": "common released-label/QC/TAP-pack intersection",
            "splits": membership,
        },
    )
    # Keep the RNG position of the executed pooling-grid initialization.
    # These discarded uniform draws are initialization bookkeeping only.
    for width in (2048, 768):
        bound = width**-0.5
        torch.empty((len(label_set.names), width)).uniform_(-bound, bound)
        torch.empty(len(label_set.names)).uniform_(-bound, bound)
    validation_scores = {}
    test_scores = {}
    grid_signature = {
        "cohort": _digest(membership),
        "steps": args.grid_steps,
        "batch_size": args.grid_batch_size,
        "pooling": list(POOLING_METHODS),
        "learning_rates": list(LEARNING_RATES),
        "heads": 12,
        "optimizer": "SGD(momentum=0.95,weight_decay=0)",
        "scheduler": "cosine to zero",
        "selection": "validation macro AUPRC",
        "loss": "unweighted masked BCE",
        "seed": args.seed,
    }
    grid = ScanProbeGrid(tap.width, len(label_set.names), heads=12).to(device)
    _train_grid(
        grid,
        tap,
        units["train"],
        labels["train"],
        device=device,
        steps=args.grid_steps,
        batch_size=args.grid_batch_size,
        seed=args.seed,
        checkpoint_every=args.checkpoint_every,
        path=args.output_root / "aggregation-grid.pt",
        signature=grid_signature,
    )
    candidate_scores = _score(
        grid,
        [spec.key for spec in grid.specs],
        tap,
        membership["validation"],
        device=device,
        batch_size=args.eval_batch_size,
        outputs=len(label_set.names),
        amp=True,
    )
    candidate_metrics = {}
    excluded_candidates = {}
    validation_spec = MetricSpec(
        tuple(label_set.names),
        "study",
        minimum_positives=1,
        bootstrap_replicates=20,
        seed=args.seed,
    )
    for key, scores in candidate_scores.items():
        non_finite = int((~np.isfinite(scores)).sum())
        if non_finite:
            excluded_candidates[key] = {
                "reason": "non_finite_validation_predictions",
                "non_finite_values": non_finite,
            }
            continue
        candidate_metrics[key] = point_metrics(
            labels["validation"], scores, validation_spec
        )
    if not candidate_metrics:
        raise RuntimeError("every aggregation candidate produced non-finite scores")
    selected = max(
        sorted(candidate_metrics),
        key=lambda key: candidate_metrics[key]["macro"]["auprc"],
    )
    test_scores["tap_optimized_aggregation"] = _score(
        grid,
        [selected],
        tap,
        membership["test"],
        device=device,
        batch_size=args.eval_batch_size,
        outputs=len(label_set.names),
        amp=True,
    )[selected]
    validation_scores["tap_optimized_aggregation"] = candidate_scores[selected]
    selected_path = args.output_root / "selected-aggregation-probe.pt"
    temporary = selected_path.with_name(selected_path.name + ".partial")
    torch.save(
        {
            "format": "ctjepa-merlin30-selected-aggregation-v1",
            "candidate": selected,
            "candidate_spec": asdict(grid.spec(selected)),
            "state_dict": grid.candidates[selected].state_dict(),
            "signature": grid_signature,
        },
        temporary,
    )
    temporary.replace(selected_path)
    metrics = {}
    for key, scores in test_scores.items():
        metrics[key] = _metric(
            labels["test"],
            scores,
            membership["test"],
            label_set.names,
            args.bootstrap,
            args.seed,
        )
        metrics[key]["per_label_95ci"] = _per_label_ci(
            labels["test"],
            scores,
            label_set.names,
            replicates=args.bootstrap,
            seed=args.seed,
        )
    np.savez_compressed(
        args.output_root / "predictions.npz",
        labels=labels["test"],
        sample_ids=np.asarray(membership["test"]),
        **test_scores,
    )
    report = {
        "format": FORMAT,
        "checkpoint_sha256": run.checkpoint_sha256,
        "cohort": {
            "counts": {k: len(v) for k, v in membership.items()},
            "membership_sha256": _digest(membership),
            "unit": "scan/study",
            "labels": list(label_set.names),
            "unknown_label_policy": "-1 masked from loss and metric",
        },
        "aggregation_search": {
            **grid_signature,
            "selected": selected,
            "selected_spec": asdict(grid.spec(selected)),
            "validation_candidates": {
                key: value["macro"] for key, value in candidate_metrics.items()
            },
            "excluded_candidates": excluded_candidates,
        },
        "metrics": metrics,
        "artifacts": {
            "predictions": "predictions.npz",
            "membership": "split_membership.json",
            "grid_checkpoint": "aggregation-grid.pt",
            "selected_probe": "selected-aggregation-probe.pt",
        },
    }
    _atomic_json(report_path, report)
    print(
        json.dumps(
            {
                "event": "complete",
                "selected": selected,
                "test_macro": {k: v["macro"] for k, v in metrics.items()},
                "report": str(report_path),
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
