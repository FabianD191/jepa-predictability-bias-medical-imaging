#!/usr/bin/env python3
"""Train the COLIPRI 5 x 4 probe grid on CT-RATE and test it unchanged."""

from __future__ import annotations

import argparse
import hashlib
import json
import signal
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from ctjepa.evaluation.cohorts import load_plan_rows
from ctjepa.evaluation.descriptor import EvaluationRun
from ctjepa.evaluation.metrics import MetricSpec, bootstrap_metrics, point_metrics
from ctjepa.evaluation.pack import EmbeddingPack
from ctjepa.evaluation.protocols import CohortUnit, build_cohort
from ctjepa.evaluation.radchestct import CT_RATE_EXTERNAL_16_INDICES
from ctjepa.evaluation.radchestct_evaluation import assert_same_encoder
from ctjepa.evaluation.radchestct_labels import load_label_table
from ctjepa.evaluation.scan_probe import LEARNING_RATES, POOLING_METHODS, ScanProbeGrid
from ctjepa.evaluation.tasks import LabelSet, load_label_set
from torch.nn import functional as F

FORMAT = "ctjepa-colipri-probe-evaluation-v1"
PAPER_URL = "https://arxiv.org/abs/2510.15042v3"
_STOP_REQUESTED = False


def _request_stop(signum, _frame) -> None:
    global _STOP_REQUESTED
    _STOP_REQUESTED = True
    print(
        json.dumps({"event": "signal", "signal": int(signum)}),
        flush=True,
    )


def _atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".partial")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def _digest(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()


def _assert_pack_provenance(
    run: EvaluationRun, ct_pack: EmbeddingPack, rad_pack: EmbeddingPack
) -> None:
    assert_same_encoder(ct_pack, rad_pack)
    expected = {
        "checkpoint_sha256": run.checkpoint_sha256,
        "producer": "ctjepa_frozen_encoder",
        "producer_config": json.loads(
            json.dumps(asdict(run.frozen_encoder_config()), sort_keys=True)
        ),
    }
    for dataset, pack in (("CT-RATE", ct_pack), ("RAD-ChestCT", rad_pack)):
        differences = [
            name
            for name, value in expected.items()
            if pack.provenance.get(name) != value
        ]
        if differences:
            raise RuntimeError(
                f"{dataset} pack differs from the run descriptor: {differences}"
            )


def _one_scan_units(units: Sequence[CohortUnit], name: str) -> tuple[CohortUnit, ...]:
    units = tuple(units)
    if not units:
        raise RuntimeError(f"empty CT-RATE {name} split")
    multiple = [unit.unit_id for unit in units if len(unit.sample_ids) != 1]
    if multiple:
        raise RuntimeError(f"{name}: volume scoring produced aggregated units")
    return units


def _label_matrix(units: Sequence[CohortUnit], labels: LabelSet) -> np.ndarray:
    matrix = np.stack([labels.vector(unit.sample_ids[0]) for unit in units])
    if not np.isfinite(matrix).all():
        raise RuntimeError("CT-RATE labels contain unknown values")
    return matrix.astype(np.float32)


class SortishBatchPlan:
    """Deterministic shuffled batches with local length bucketing.

    COLIPRI's image crop has a fixed token count.  TAP-JEPA retains a variable
    number of non-padding tokens, so locally grouping similar lengths recovers
    most of that efficiency without globally ordering every training batch.
    """

    def __init__(
        self,
        sample_ids: Sequence[str],
        pack: EmbeddingPack,
        *,
        batch_size: int,
        seed: int,
        bucket_batches: int,
    ) -> None:
        if batch_size < 1 or bucket_batches < 1:
            raise ValueError("batch_size and bucket_batches must be positive")
        self.sample_ids = tuple(sample_ids)
        self.lengths = np.asarray(
            [pack.length(sample_id) for sample_id in self.sample_ids],
            dtype=np.int64,
        )
        self.batch_size = batch_size
        self.seed = seed
        self.bucket_batches = bucket_batches
        self.batches_per_epoch = len(self.sample_ids) // batch_size
        if not self.batches_per_epoch:
            raise ValueError("training split is smaller than one batch")
        self._cached_epoch: int | None = None
        self._cached_batches: list[np.ndarray] = []

    def _epoch(self, epoch: int) -> list[np.ndarray]:
        generator = np.random.default_rng(self.seed + epoch)
        order = generator.permutation(len(self.sample_ids))
        usable = self.batches_per_epoch * self.batch_size
        order = order[:usable]
        window = self.batch_size * self.bucket_batches
        batches = []
        for start in range(0, usable, window):
            group = order[start : min(start + window, usable)]
            group = group[np.argsort(self.lengths[group], kind="stable")]
            batches.extend(
                group[offset : offset + self.batch_size]
                for offset in range(0, len(group), self.batch_size)
            )
        generator.shuffle(batches)
        return batches

    def batch(self, step: int) -> tuple[str, ...]:
        epoch, index = divmod(step, self.batches_per_epoch)
        if epoch != self._cached_epoch:
            self._cached_batches = self._epoch(epoch)
            self._cached_epoch = epoch
        return tuple(self.sample_ids[i] for i in self._cached_batches[index])


class TokenBatchLoader:
    """Copy variable-length memory-mapped token rows into one padded tensor."""

    def __init__(self, pack: EmbeddingPack, device: torch.device) -> None:
        self.pack = pack
        self.device = device
        self.pin_memory = device.type == "cuda"
        self.dtype = {
            "float16": torch.float16,
            "float32": torch.float32,
        }[pack.token_dtype]

    def __call__(self, sample_ids: Sequence[str]) -> tuple[torch.Tensor, torch.Tensor]:
        lengths = [self.pack.length(sample_id) for sample_id in sample_ids]
        maximum = max(lengths)
        tokens = torch.zeros(
            (len(sample_ids), maximum, self.pack.width),
            dtype=self.dtype,
            pin_memory=self.pin_memory,
        )
        valid = torch.zeros(
            (len(sample_ids), maximum),
            dtype=torch.bool,
            pin_memory=self.pin_memory,
        )
        for row, (sample_id, length) in enumerate(zip(sample_ids, lengths)):
            # Copying makes the read-only memory map safe for torch and moves
            # only this batch into resident memory.
            source = torch.from_numpy(np.array(self.pack.tokens(sample_id), copy=True))
            tokens[row, :length].copy_(source)
            valid[row, :length] = True
        return (
            tokens.to(self.device, non_blocking=self.pin_memory),
            valid.to(self.device, non_blocking=self.pin_memory),
        )


def _autocast(device: torch.device, enabled: bool):
    return torch.autocast(
        device_type=device.type,
        dtype=torch.bfloat16 if device.type == "cuda" else torch.float32,
        enabled=enabled and device.type == "cuda",
    )


def _save_checkpoint(
    path: Path,
    *,
    grid: ScanProbeGrid,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    completed_steps: int,
    signature: dict[str, Any],
    complete: bool,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".partial")
    torch.save(
        {
            "format": "ctjepa-colipri-probe-grid-checkpoint-v1",
            "signature": signature,
            "signature_sha256": _digest(signature),
            "completed_steps": completed_steps,
            "complete": complete,
            "grid": grid.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
        },
        temporary,
    )
    temporary.replace(path)


def _restore_checkpoint(
    path: Path,
    *,
    grid: ScanProbeGrid,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    signature: dict[str, Any],
) -> int:
    if not path.exists():
        return 0
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if checkpoint.get("signature_sha256") != _digest(signature):
        raise RuntimeError(f"refusing incompatible resume checkpoint: {path}")
    grid.load_state_dict(checkpoint["grid"])
    optimizer.load_state_dict(checkpoint["optimizer"])
    scheduler.load_state_dict(checkpoint["scheduler"])
    return int(checkpoint["completed_steps"])


def _train(
    grid: ScanProbeGrid,
    pack: EmbeddingPack,
    train_units: Sequence[CohortUnit],
    train_labels: np.ndarray,
    *,
    device: torch.device,
    steps: int,
    batch_size: int,
    seed: int,
    bucket_batches: int,
    checkpoint_every: int,
    checkpoint_path: Path,
    signature: dict[str, Any],
    amp: bool,
    log_every: int,
) -> None:
    sample_ids = tuple(unit.sample_ids[0] for unit in train_units)
    label_by_id = dict(zip(sample_ids, train_labels))
    plan = SortishBatchPlan(
        sample_ids,
        pack,
        batch_size=batch_size,
        seed=seed,
        bucket_batches=bucket_batches,
    )
    loader = TokenBatchLoader(pack, device)
    optimizer = grid.optimizer(momentum=0.95, weight_decay=0.0)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=steps, eta_min=0.0
    )
    completed = _restore_checkpoint(
        checkpoint_path,
        grid=grid,
        optimizer=optimizer,
        scheduler=scheduler,
        signature=signature,
    )
    if completed > steps:
        raise RuntimeError(f"checkpoint has {completed} steps, requested {steps}")
    grid.train()
    rolling = {spec.key: 0.0 for spec in grid.specs}
    rolling_steps = 0
    started = time.monotonic()
    print(
        json.dumps(
            {
                "event": "training_start",
                "resume_step": completed,
                "steps": steps,
                "candidates": len(grid.specs),
                "batches_per_epoch": plan.batches_per_epoch,
                "device": str(device),
            }
        ),
        flush=True,
    )
    for step in range(completed, steps):
        ids = plan.batch(step)
        tokens, valid = loader(ids)
        targets = torch.as_tensor(
            np.stack([label_by_id[sample_id] for sample_id in ids]),
            dtype=torch.float32,
            device=device,
        )
        optimizer.zero_grad(set_to_none=True)
        for spec in grid.specs:
            with _autocast(device, amp):
                logits = grid.candidates[spec.key](tokens, valid)
                # The paper does not specify class weighting; ordinary BCE is
                # the minimal multi-label classification interpretation.
                loss = F.binary_cross_entropy_with_logits(logits.float(), targets)
            if not torch.isfinite(loss):
                raise FloatingPointError(
                    f"non-finite loss for {spec.key} at step {step}"
                )
            loss.backward()
            rolling[spec.key] += float(loss.detach())
        optimizer.step()
        scheduler.step()
        completed = step + 1
        rolling_steps += 1
        if completed % log_every == 0 or completed == steps:
            elapsed = time.monotonic() - started
            print(
                json.dumps(
                    {
                        "event": "training_progress",
                        "step": completed,
                        "steps": steps,
                        "steps_per_second": (
                            completed - max(0, completed - rolling_steps)
                        )
                        / max(elapsed, 1e-9),
                        "loss": {
                            key: value / rolling_steps for key, value in rolling.items()
                        },
                    }
                ),
                flush=True,
            )
            rolling = {spec.key: 0.0 for spec in grid.specs}
            rolling_steps = 0
            started = time.monotonic()
        checkpoint_due = completed % checkpoint_every == 0 or completed == steps
        if checkpoint_due or _STOP_REQUESTED:
            _save_checkpoint(
                checkpoint_path,
                grid=grid,
                optimizer=optimizer,
                scheduler=scheduler,
                completed_steps=completed,
                signature=signature,
                complete=completed == steps,
            )
        if _STOP_REQUESTED:
            print(
                json.dumps({"event": "preemption_checkpoint", "step": completed}),
                flush=True,
            )
            raise SystemExit(99)


def _evaluation_batches(
    sample_ids: Sequence[str], pack: EmbeddingPack, batch_size: int
) -> list[tuple[np.ndarray, tuple[str, ...]]]:
    order = np.argsort(
        np.asarray([pack.length(sample_id) for sample_id in sample_ids]),
        kind="stable",
    )
    return [
        (
            order[start : start + batch_size],
            tuple(sample_ids[index] for index in order[start : start + batch_size]),
        )
        for start in range(0, len(order), batch_size)
    ]


def _score(
    grid: ScanProbeGrid,
    keys: Sequence[str],
    pack: EmbeddingPack,
    sample_ids: Sequence[str],
    *,
    device: torch.device,
    batch_size: int,
    outputs: int,
    amp: bool,
) -> dict[str, np.ndarray]:
    grid.eval()
    loader = TokenBatchLoader(pack, device)
    result = {
        key: np.empty((len(sample_ids), outputs), dtype=np.float32) for key in keys
    }
    batches = _evaluation_batches(sample_ids, pack, batch_size)
    with torch.inference_mode():
        for number, (indices, ids) in enumerate(batches, start=1):
            tokens, valid = loader(ids)
            for key in keys:
                with _autocast(device, amp):
                    logits = grid.candidates[key](tokens, valid)
                result[key][indices] = torch.sigmoid(logits.float()).cpu().numpy()
            if number % 25 == 0 or number == len(batches):
                print(
                    json.dumps(
                        {
                            "event": "scoring_progress",
                            "batches": number,
                            "total_batches": len(batches),
                            "candidates": len(keys),
                        }
                    ),
                    flush=True,
                )
    return result


def _point(labels, scores, names, grouping_unit="volume"):
    return point_metrics(
        labels,
        scores,
        MetricSpec(
            label_names=tuple(names),
            grouping_unit=grouping_unit,
            minimum_positives=1,
            bootstrap_replicates=100,
            seed=42,
        ),
    )


def _metric_views(
    labels: np.ndarray,
    scores: np.ndarray,
    sample_ids: Sequence[str],
    patient_ids: Sequence[str],
    names: Sequence[str],
    *,
    paper_bootstrap: int,
    patient_bootstrap: int,
    seed: int,
) -> dict[str, Any]:
    return {
        "paper_compatible_scan_bootstrap": bootstrap_metrics(
            labels,
            scores,
            sample_ids,
            MetricSpec(
                label_names=tuple(names),
                grouping_unit="volume",
                minimum_positives=1,
                bootstrap_replicates=paper_bootstrap,
                seed=seed,
            ),
        ),
        "patient_grouped_sensitivity_analysis": bootstrap_metrics(
            labels,
            scores,
            patient_ids,
            MetricSpec(
                label_names=tuple(names),
                grouping_unit="patient",
                minimum_positives=1,
                bootstrap_replicates=patient_bootstrap,
                seed=seed,
            ),
        ),
    }


def _membership(units_by_split: dict[str, Sequence[CohortUnit]]) -> dict[str, Any]:
    result = {}
    for split, units in units_by_split.items():
        result[split] = [
            {
                "sample_id": unit.sample_ids[0],
                "patient_id": unit.patient_id,
                "split_group_id": unit.split_group_id,
            }
            for unit in units
        ]
    return result


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--ct-pack", type=Path, required=True)
    parser.add_argument("--rad-pack", type=Path, required=True)
    parser.add_argument("--rad-labels", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=12_500)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--eval-batch-size", type=int, default=16)
    parser.add_argument("--pooling", nargs="+", default=list(POOLING_METHODS))
    parser.add_argument(
        "--learning-rates", nargs="+", type=float, default=list(LEARNING_RATES)
    )
    parser.add_argument("--attention-heads", type=int, default=12)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--bucket-batches", type=int, default=20)
    parser.add_argument("--checkpoint-every", type=int, default=250)
    parser.add_argument("--log-every", type=int, default=25)
    parser.add_argument("--paper-bootstrap", type=int, default=100)
    parser.add_argument("--patient-bootstrap", type=int, default=1000)
    parser.add_argument("--bootstrap-seed", type=int, default=42)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--no-amp", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    if args.steps < 1:
        raise ValueError("steps must be positive")
    if args.checkpoint_every < 1 or args.log_every < 1:
        raise ValueError("checkpoint and log intervals must be positive")
    if args.paper_bootstrap < 20 or args.patient_bootstrap < 20:
        raise ValueError("bootstrap replicate counts must be at least 20")
    args.output_root.mkdir(parents=True, exist_ok=True)
    report_path = args.output_root / "report.json"
    if report_path.exists():
        print(json.dumps({"event": "already_complete", "report": str(report_path)}))
        return

    signal.signal(signal.SIGUSR1, _request_stop)
    signal.signal(signal.SIGTERM, _request_stop)
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)
        torch.set_float32_matmul_precision("high")

    started = time.monotonic()
    run = EvaluationRun.resolve(args.run)
    ct_pack = EmbeddingPack(args.ct_pack)
    rad_pack = EmbeddingPack(args.rad_pack)
    _assert_pack_provenance(run, ct_pack, rad_pack)
    plan_rows = load_plan_rows(run.plan)
    cohort = build_cohort(plan_rows, "ct_rate", "official", "volume")
    train_units = _one_scan_units(cohort.split("train"), "train")
    validation_units = _one_scan_units(cohort.split("validation"), "validation")
    test_units = _one_scan_units(cohort.split("test"), "test")
    units_by_split = {
        "train": train_units,
        "validation": validation_units,
        "test": test_units,
    }
    all_ct_ids = {
        unit.sample_ids[0] for units in units_by_split.values() for unit in units
    }
    missing_ct = all_ct_ids - set(ct_pack.sample_ids)
    if missing_ct:
        raise RuntimeError(f"CT-RATE pack misses {len(missing_ct)} protocol scans")
    membership = _membership(units_by_split)
    membership_digest = _digest(membership)
    _atomic_json(
        args.output_root / "split_membership.json",
        {
            "format": "ctjepa-colipri-split-membership-v1",
            "digest_sha256": membership_digest,
            "identity_status": (
                "matched 1,000-patient validation size; the COLIPRI/CT-CLIP "
                "patient list and generation seed are not publicly released"
            ),
            "splits": membership,
        },
    )

    ct_labels = load_label_set("ct_rate_abnormality", plan_rows)
    names18 = tuple(ct_labels.names)
    train_labels = _label_matrix(train_units, ct_labels)
    validation_labels = _label_matrix(validation_units, ct_labels)
    test_labels = _label_matrix(test_units, ct_labels)

    rad_metadata, rad_rows = load_label_table(args.rad_labels)
    rad_by_sample = {row["sample_id"]: row for row in rad_rows}
    missing_rad = set(rad_pack.sample_ids) - rad_by_sample.keys()
    if missing_rad:
        raise RuntimeError(f"RAD label join misses {len(missing_rad)} scans")
    rad_ordered = [rad_by_sample[sample_id] for sample_id in rad_pack.sample_ids]
    rad_names18 = tuple(rad_metadata["label_sets"]["ct_rate18"]["names"])
    if names18 != rad_names18:
        raise RuntimeError("CT-RATE labels and RAD mapped outputs differ")
    rad_labels18 = np.asarray(
        [row["labels_ct_rate18"] for row in rad_ordered], dtype=np.float32
    )

    signature = {
        "format": "ctjepa-colipri-probe-training-signature-v1",
        "run": run.name,
        "checkpoint_sha256": run.checkpoint_sha256,
        "ct_pack": str(args.ct_pack.resolve()),
        "ct_pack_provenance": ct_pack.provenance,
        "width": ct_pack.width,
        "label_names": list(names18),
        "split_membership_sha256": membership_digest,
        "pooling": list(args.pooling),
        "learning_rates": list(args.learning_rates),
        "attention_heads": args.attention_heads,
        "steps": args.steps,
        "batch_size": args.batch_size,
        "seed": args.seed,
        "loss": "unweighted_binary_cross_entropy_with_logits",
        "optimizer": {"name": "SGD", "momentum": 0.95, "weight_decay": 0.0},
        "schedule": {"name": "cosine_annealing", "minimum_lr": 0.0},
    }
    grid = ScanProbeGrid(
        ct_pack.width,
        len(names18),
        pooling_methods=args.pooling,
        learning_rates=args.learning_rates,
        heads=args.attention_heads,
    ).to(device)
    checkpoint_path = args.output_root / "grid-checkpoint.pt"
    _train(
        grid,
        ct_pack,
        train_units,
        train_labels,
        device=device,
        steps=args.steps,
        batch_size=args.batch_size,
        seed=args.seed,
        bucket_batches=args.bucket_batches,
        checkpoint_every=args.checkpoint_every,
        checkpoint_path=checkpoint_path,
        signature=signature,
        amp=not args.no_amp,
        log_every=args.log_every,
    )

    validation_ids = tuple(unit.sample_ids[0] for unit in validation_units)
    validation_scores = _score(
        grid,
        [spec.key for spec in grid.specs],
        ct_pack,
        validation_ids,
        device=device,
        batch_size=args.eval_batch_size,
        outputs=len(names18),
        amp=not args.no_amp,
    )
    candidate_metrics = {
        key: _point(validation_labels, scores, names18)
        for key, scores in validation_scores.items()
    }
    # AUPRC is the sole published selection criterion.  Lexical ordering is a
    # deterministic tie breaker and will matter only for an exact numerical tie.
    selected = max(
        sorted(validation_scores),
        key=lambda key: candidate_metrics[key]["macro"]["auprc"],
    )
    selected_spec = grid.spec(selected)
    print(
        json.dumps(
            {
                "event": "probe_selected",
                "candidate": selected,
                "validation_macro_auprc": candidate_metrics[selected]["macro"]["auprc"],
            }
        ),
        flush=True,
    )

    test_ids = tuple(unit.sample_ids[0] for unit in test_units)
    test_scores = _score(
        grid,
        [selected],
        ct_pack,
        test_ids,
        device=device,
        batch_size=args.eval_batch_size,
        outputs=len(names18),
        amp=not args.no_amp,
    )[selected]
    rad_scores18 = _score(
        grid,
        [selected],
        rad_pack,
        rad_pack.sample_ids,
        device=device,
        batch_size=args.eval_batch_size,
        outputs=len(names18),
        amp=not args.no_amp,
    )[selected]
    indices16 = np.asarray(CT_RATE_EXTERNAL_16_INDICES, dtype=np.int64)
    names16 = tuple(names18[index] for index in indices16)
    rad_labels16 = rad_labels18[:, indices16]
    rad_scores16 = rad_scores18[:, indices16]

    validation_patients = tuple(unit.patient_id for unit in validation_units)
    test_patients = tuple(unit.patient_id for unit in test_units)
    rad_patients = tuple(row["patient_id_global"] for row in rad_ordered)
    validation_metric_views = _metric_views(
        validation_labels,
        validation_scores[selected],
        validation_ids,
        validation_patients,
        names18,
        paper_bootstrap=args.paper_bootstrap,
        patient_bootstrap=args.patient_bootstrap,
        seed=args.bootstrap_seed,
    )
    test_metric_views = _metric_views(
        test_labels,
        test_scores,
        test_ids,
        test_patients,
        names18,
        paper_bootstrap=args.paper_bootstrap,
        patient_bootstrap=args.patient_bootstrap,
        seed=args.bootstrap_seed,
    )
    rad_metric_views = _metric_views(
        rad_labels16,
        rad_scores16,
        rad_pack.sample_ids,
        rad_patients,
        names16,
        paper_bootstrap=args.paper_bootstrap,
        patient_bootstrap=args.patient_bootstrap,
        seed=args.bootstrap_seed,
    )

    selected_path = args.output_root / "selected-probe.pt"
    temporary = selected_path.with_name(selected_path.name + ".partial")
    torch.save(
        {
            "format": "ctjepa-colipri-selected-probe-v1",
            "candidate": selected,
            "candidate_spec": asdict(selected_spec),
            "training_signature": signature,
            "state_dict": {
                key: value.detach().cpu()
                for key, value in grid.candidates[selected].state_dict().items()
            },
        },
        temporary,
    )
    temporary.replace(selected_path)
    prediction_path = args.output_root / "predictions.npz"
    np.savez_compressed(
        prediction_path,
        label_names18=np.asarray(names18),
        ct_validation_sample_ids=np.asarray(validation_ids),
        ct_validation_patient_ids=np.asarray(validation_patients),
        ct_validation_labels=validation_labels,
        ct_validation_scores=validation_scores[selected],
        ct_test_sample_ids=np.asarray(test_ids),
        ct_test_patient_ids=np.asarray(test_patients),
        ct_test_labels=test_labels,
        ct_test_scores=test_scores,
        rad_sample_ids=np.asarray(rad_pack.sample_ids),
        rad_patient_ids=np.asarray(rad_patients),
        rad_labels18=rad_labels18,
        rad_scores18=rad_scores18,
        rad_reported_indices16=indices16,
    )

    report = {
        "format": FORMAT,
        "paper": {
            "title": (
                "Comprehensive language-image pre-training for 3D medical "
                "image understanding"
            ),
            "url": PAPER_URL,
            "matched_method_section": "Appendix C.2",
            "published_recipe": {
                "pooling_methods": list(POOLING_METHODS),
                "learning_rates": list(LEARNING_RATES),
                "batch_size": 16,
                "steps_detailed_appendix": 12_500,
                "steps_earlier_summary": 15_000,
                "optimizer": "SGD, momentum 0.95, no weight decay",
                "schedule": "cosine annealing",
                "selection": "maximum validation macro AUPRC",
            },
        },
        "comparability": {
            "matched": [
                "five published pooling mechanisms",
                "four published learning rates",
                "all candidates trained jointly on frozen encoder tokens",
                "batch size, optimiser, momentum, weight decay and cosine schedule",
                "detailed-appendix 12,500-step duration",
                "single global candidate selected by validation macro AUPRC",
                "selected CT-RATE probe transferred unchanged to RAD-ChestCT",
                "18 CT-RATE and mapped 16 RAD-ChestCT macro labels",
                "100-replicate volume bootstrap for the paper-facing result",
            ],
            "unverifiable_or_model_specific": [
                "the paper does not publish its 1,000 patient identities or split seed",
                "the paper does not state probe loss weighting; unweighted BCE is used",
                "the paper does not state bootstrap grouping; volumes are primary",
                "TAP-JEPA uses its native frozen token cache and physical preprocessing",
                "local QC leaves fewer CT-RATE test volumes than the paper's 3,039",
            ],
        },
        "run": {
            "name": run.name,
            "checkpoint": str(run.checkpoint),
            "checkpoint_sha256": run.checkpoint_sha256,
            "notes": run.notes,
            "encoder": asdict(run.frozen_encoder_config()),
        },
        "training": {
            **signature,
            "candidates": len(grid.specs),
            "bucket_batches": args.bucket_batches,
            "amp": not args.no_amp,
            "device": str(device),
        },
        "cohort": {
            "audit": cohort.audit(),
            "split_membership_sha256": membership_digest,
            "split_membership_path": str(args.output_root / "split_membership.json"),
        },
        "selection": {
            "criterion": "validation macro AUPRC",
            "tie_breaker": "candidate key lexical order",
            "selected": selected,
            "selected_spec": asdict(selected_spec),
            "validation_candidates": candidate_metrics,
        },
        "metrics": {
            "ct_rate_internal_validation": validation_metric_views,
            "ct_rate_official_test": test_metric_views,
            "rad_chest_ct_external_all": rad_metric_views,
        },
        "rad_mapping": {
            "metadata": rad_metadata["label_sets"]["ct_rate18"],
            "reported_indices16": indices16.tolist(),
            "reported_names16": list(names16),
        },
        "artifacts": {
            "grid_checkpoint": str(checkpoint_path),
            "selected_probe": str(selected_path),
            "predictions": str(prediction_path),
        },
        "wall_seconds": time.monotonic() - started,
    }
    _atomic_json(report_path, report)
    print(
        json.dumps(
            {
                "event": "complete",
                "report": str(report_path),
                "selected": selected,
                "ct_rate_test_macro": test_metric_views[
                    "paper_compatible_scan_bootstrap"
                ]["macro"],
                "rad_chest_ct_macro": rad_metric_views[
                    "paper_compatible_scan_bootstrap"
                ]["macro"],
            },
            sort_keys=True,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
