"""Frozen-feature scan probes and patient-bootstrap metrics for frozen-representation analysis."""

from __future__ import annotations

from typing import Any, Iterable

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


class ClassifyThenAggregateMIL(nn.Module):
    """Class-specific instance logits weighted by class-specific token attention."""

    def __init__(self, width: int, classes: int) -> None:
        super().__init__()
        self.classifier = nn.Linear(width, classes)
        self.attention = nn.Linear(width, classes)
        nn.init.zeros_(self.attention.weight)
        nn.init.zeros_(self.attention.bias)

    def forward(
        self, tokens: torch.Tensor, valid: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if tokens.ndim != 3 or valid.shape != tokens.shape[:2]:
            raise ValueError("expected tokens (B,N,D) and valid (B,N)")
        if not bool(valid.any(dim=1).all()):
            raise ValueError("every scan must contain a token")
        instance = self.classifier(tokens)
        scores = self.attention(tokens).masked_fill(~valid[..., None], -torch.inf)
        weights = torch.softmax(scores, dim=1)
        logits = (weights * instance).sum(dim=1)
        return logits, weights, instance


def aggregate_reconstructions(
    scan_logits: torch.Tensor, scan_to_unit: torch.Tensor, units: int
) -> torch.Tensor:
    result = torch.zeros(
        (units, scan_logits.shape[1]),
        dtype=scan_logits.dtype,
        device=scan_logits.device,
    )
    result.index_add_(0, scan_to_unit, scan_logits)
    counts = (
        torch.bincount(scan_to_unit, minlength=units).to(scan_logits.dtype).clamp_min(1)
    )
    return result / counts[:, None]


def masked_weighted_bce(
    logits: torch.Tensor, targets: torch.Tensor, pos_weight: torch.Tensor
) -> torch.Tensor:
    valid = torch.isfinite(targets)
    if not bool(valid.any()):
        raise ValueError("batch has no known labels")
    safe = torch.nan_to_num(targets, nan=0.0)
    values = F.binary_cross_entropy_with_logits(
        logits, safe, pos_weight=pos_weight, reduction="none"
    )
    return values[valid].mean()


def positive_weights(targets: np.ndarray) -> np.ndarray:
    valid = np.isfinite(targets)
    positive = np.sum((targets == 1) & valid, axis=0)
    negative = np.sum((targets == 0) & valid, axis=0)
    if np.any((positive == 0) | (negative == 0)):
        raise ValueError("each training label needs positive and negative examples")
    return (negative / positive).astype(np.float32)


def _point_metrics(
    labels: np.ndarray, scores: np.ndarray, label_names: Iterable[str]
) -> dict[str, Any]:
    from sklearn.metrics import average_precision_score, roc_auc_score

    per_label = {}
    auroc = []
    auprc = []
    skill = []
    for j, name in enumerate(label_names):
        valid = np.isfinite(labels[:, j]) & np.isfinite(scores[:, j])
        y = labels[valid, j]
        p = scores[valid, j]
        if y.size == 0 or np.unique(y).size < 2:
            per_label[str(name)] = {
                "n": int(y.size),
                "positive": int(np.sum(y == 1)),
                "prevalence": float(np.mean(y)) if y.size else None,
                "random_auprc": float(np.mean(y)) if y.size else None,
                "auroc": None,
                "auprc": None,
                "skill": None,
            }
            continue
        roc = float(roc_auc_score(y, p))
        pr = float(average_precision_score(y, p))
        prevalence = float(np.mean(y))
        pr_skill = float((pr - prevalence) / (1.0 - prevalence))
        auroc.append(roc)
        auprc.append(pr)
        skill.append(pr_skill)
        per_label[str(name)] = {
            "n": int(y.size),
            "positive": int(np.sum(y == 1)),
            "prevalence": prevalence,
            "random_auprc": prevalence,
            "auroc": roc,
            "auprc": pr,
            "skill": pr_skill,
        }
    if not auroc:
        raise ValueError("no evaluable labels")
    return {
        "macro_auroc": float(np.mean(auroc)),
        "macro_auprc": float(np.mean(auprc)),
        "macro_skill": float(np.mean(skill)),
        "valid_labels": len(auroc),
        "per_label": per_label,
    }


def patient_bootstrap_metrics(
    labels: np.ndarray,
    scores: np.ndarray,
    patient_ids: Iterable[str],
    label_names: Iterable[str],
    *,
    replicates: int = 1000,
    seed: int = 20260803,
) -> dict[str, Any]:
    labels = np.asarray(labels)
    scores = np.asarray(scores)
    patients = np.asarray(list(patient_ids))
    names = tuple(label_names)
    if labels.shape != scores.shape or labels.shape[0] != patients.shape[0]:
        raise ValueError("metric input shapes differ")
    result = _point_metrics(labels, scores, names)
    unique = np.unique(patients)
    by_patient = {p: np.flatnonzero(patients == p) for p in unique}
    generator = np.random.default_rng(seed)
    roc = []
    pr = []
    skill = []
    for _ in range(replicates):
        sampled = generator.choice(unique, size=len(unique), replace=True)
        ids = np.concatenate([by_patient[p] for p in sampled])
        try:
            value = _point_metrics(labels[ids], scores[ids], names)
        except ValueError:
            continue
        roc.append(value["macro_auroc"])
        pr.append(value["macro_auprc"])
        skill.append(value["macro_skill"])
    if len(roc) < max(20, replicates // 2):
        raise RuntimeError(f"only {len(roc)} valid bootstrap replicates")
    result["patient_bootstrap"] = {
        "requested": replicates,
        "valid": len(roc),
        "seed": seed,
        "macro_auroc_95ci": [float(x) for x in np.percentile(roc, [2.5, 97.5])],
        "macro_auprc_95ci": [float(x) for x in np.percentile(pr, [2.5, 97.5])],
        "macro_skill_95ci": [float(x) for x in np.percentile(skill, [2.5, 97.5])],
    }
    return result
