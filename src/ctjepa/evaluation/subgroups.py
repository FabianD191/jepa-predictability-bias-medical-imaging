"""Metrics for lesion-property stratification.

Each positive subgroup is compared against the same complete negative pool. This
holds the negative score distribution fixed across size, attenuation, count, and
burden strata. Continuous dependencies are assessed among positive cases only;
they answer a different question and are therefore not presented as AUROC/AUPRC.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np

from ctjepa.evaluation.metrics import MetricSpec, _label_scores

UNKNOWN = "unknown"
SCORE_KEYS = ("auroc", "auprc", "skill", "prevalence")


@dataclass(frozen=True)
class Subgroup:
    """A per-scan attribute of the positives, with a meaningful category order."""

    name: str
    values: Sequence[str | None]
    order: Sequence[str]
    ordinal: bool = False

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("subgroup needs a name")
        if not self.order:
            raise ValueError(f"{self.name}: no categories declared")
        unknown = {v for v in self.values if v is not None} - set(self.order)
        if unknown:
            raise ValueError(f"{self.name}: undeclared categories {sorted(unknown)}")


def diameter_bins(millimetres: float | None) -> str | None:
    """The project's established lesion-size bins, retained as a secondary axis."""
    if millimetres is None or not np.isfinite(millimetres) or millimetres <= 0:
        return None
    if millimetres < 10:
        return "<10 mm"
    if millimetres < 20:
        return "10-20 mm"
    if millimetres < 40:
        return "20-40 mm"
    return ">40 mm"


DIAMETER_ORDER = ("<10 mm", "10-20 mm", "20-40 mm", ">40 mm")
ATTENUATION_ORDER = ("hypoattenuating", "isoattenuating", "hyperattenuating")


def _grouped_bootstrap_scores(
    y: np.ndarray, p: np.ndarray, groups: Sequence[str], spec: MetricSpec
) -> dict[str, Any]:
    """Grouped percentile intervals for all point metrics of one binary label."""
    group_values = np.asarray(groups)
    unique = np.unique(group_values)
    if unique.size < 4:
        return {f"{key}_95ci": None for key in (*SCORE_KEYS, "random_auprc")}
    index = {group: np.flatnonzero(group_values == group) for group in unique}
    samples = {key: [] for key in SCORE_KEYS}
    generator = np.random.default_rng(spec.seed)
    for _ in range(spec.bootstrap_replicates):
        drawn = generator.choice(unique, size=unique.size, replace=True)
        rows = np.concatenate([index[group] for group in drawn])
        value = _label_scores(y[rows], p[rows])
        if value is None:
            continue
        for key in SCORE_KEYS:
            samples[key].append(float(value[key]))
    required = max(20, spec.bootstrap_replicates // 2)

    def interval(values: Sequence[float]) -> list[float] | None:
        if len(values) < required:
            return None
        return [float(x) for x in np.percentile(values, [2.5, 97.5])]

    result = {f"{key}_95ci": interval(values) for key, values in samples.items()}
    result["random_auprc_95ci"] = result["prevalence_95ci"]
    result["bootstrap_usable"] = len(samples["auroc"])
    return result


def positive_subgroup_metrics(
    labels: np.ndarray,
    scores: np.ndarray,
    groups: Sequence[str],
    spec: MetricSpec,
    label_name: str,
    subgroup: Subgroup,
    *,
    minimum_positives: int | None = None,
) -> dict[str, Any]:
    """Score one label once per subgroup of positives, negatives held fixed."""
    column = spec.label_names.index(label_name)
    labels = np.asarray(labels, dtype=np.float64)
    scores = np.asarray(scores, dtype=np.float64)
    values = list(subgroup.values)
    if len(values) != labels.shape[0]:
        raise ValueError(
            f"{subgroup.name}: {len(values)} values for {labels.shape[0]} rows"
        )
    usable = np.isfinite(labels[:, column]) & np.isfinite(scores[:, column])
    negative = usable & (labels[:, column] == 0)
    threshold = (
        spec.minimum_positives if minimum_positives is None else minimum_positives
    )

    overall = _label_scores(labels[usable, column], scores[usable, column])
    if overall is not None:
        overall.update(
            _grouped_bootstrap_scores(
                labels[usable, column],
                scores[usable, column],
                [groups[i] for i in np.flatnonzero(usable)],
                spec,
            )
        )
    result = {
        "label": label_name,
        "subgroup": subgroup.name,
        "ordinal": subgroup.ordinal,
        "negatives_held_fixed": int(negative.sum()),
        "minimum_positives": threshold,
        "overall": overall,
        "categories": {},
    }
    present = Counter(
        values[i]
        for i in np.flatnonzero(usable & (labels[:, column] == 1))
        if values[i] is not None
    )
    category_values = np.asarray(values, dtype=object)
    for category in subgroup.order:
        selected = usable & (labels[:, column] == 1) & (category_values == category)
        keep = np.flatnonzero(negative | selected)
        positives = int(selected.sum())
        entry: dict[str, Any] = {
            "positives": positives,
            "negatives": int(negative.sum()),
            "evaluable": positives >= threshold,
        }
        if positives >= threshold:
            point = _label_scores(labels[keep, column], scores[keep, column])
            if point is not None:
                entry.update(point)
                entry.update(
                    _grouped_bootstrap_scores(
                        labels[keep, column],
                        scores[keep, column],
                        [groups[i] for i in keep],
                        spec,
                    )
                )
            entry["units"] = len({groups[i] for i in keep})
        result["categories"][category] = entry
    result["unrecorded_positives"] = int(
        sum(
            values[i] is None for i in np.flatnonzero(usable & (labels[:, column] == 1))
        )
    )
    result["positive_counts"] = dict(present)

    if subgroup.ordinal:
        trends = {}
        for metric in ("auroc", "auprc", "skill"):
            ordered = [
                result["categories"][category].get(metric)
                for category in subgroup.order
                if result["categories"][category].get(metric) is not None
            ]
            trends[metric] = {
                "values": ordered,
                "monotone_increasing": (
                    all(b >= a for a, b in zip(ordered, ordered[1:]))
                    if len(ordered) > 1
                    else None
                ),
                "range": (max(ordered) - min(ordered) if len(ordered) > 1 else None),
            }
        # Preserve the original AUROC summary keys while adding parallel AP and
        # skill trends for downstream readers.
        result["trend"] = {**trends["auroc"], "metrics": trends}
    return result


def positive_continuous_dependency(
    labels: np.ndarray,
    scores: np.ndarray,
    groups: Sequence[str],
    spec: MetricSpec,
    label_name: str,
    values: Sequence[float | None],
    *,
    name: str,
    log_transform: bool = False,
    minimum_positives: int | None = None,
) -> dict[str, Any]:
    """Spearman dependency between a positive-case property and its model score."""
    from scipy.stats import spearmanr

    column = spec.label_names.index(label_name)
    raw = np.asarray(
        [np.nan if value is None else value for value in values], dtype=np.float64
    )
    if log_transform:
        raw = np.where(raw > 0, np.log1p(raw), np.nan)
    keep = (
        np.isfinite(labels[:, column])
        & np.isfinite(scores[:, column])
        & (labels[:, column] == 1)
        & np.isfinite(raw)
    )
    threshold = (
        spec.minimum_positives if minimum_positives is None else minimum_positives
    )
    selected = np.flatnonzero(keep)
    result: dict[str, Any] = {
        "label": label_name,
        "variable": name,
        "transform": "log1p" if log_transform else "none",
        "positives": int(selected.size),
        "minimum_positives": threshold,
        "evaluable": bool(selected.size >= threshold),
    }
    if selected.size < threshold:
        return result
    x = raw[selected]
    y = scores[selected, column]
    if np.unique(x).size < 2 or np.unique(y).size < 2:
        result.update(evaluable=False, reason="constant value or score")
        return result
    rho = float(spearmanr(x, y).statistic)
    result.update(
        {
            "spearman_rho": rho,
            "value_min": float(np.min(x)),
            "value_median": float(np.median(x)),
            "value_max": float(np.max(x)),
        }
    )
    selected_groups = np.asarray([groups[i] for i in selected])
    unique = np.unique(selected_groups)
    by_group = {group: np.flatnonzero(selected_groups == group) for group in unique}
    generator = np.random.default_rng(spec.seed)
    samples = []
    for _ in range(spec.bootstrap_replicates):
        drawn = generator.choice(unique, size=unique.size, replace=True)
        rows = np.concatenate([by_group[group] for group in drawn])
        if np.unique(x[rows]).size < 2 or np.unique(y[rows]).size < 2:
            continue
        value = float(spearmanr(x[rows], y[rows]).statistic)
        if np.isfinite(value):
            samples.append(value)
    required = max(20, spec.bootstrap_replicates // 2)
    result["bootstrap_usable"] = len(samples)
    result["spearman_rho_95ci"] = (
        [float(v) for v in np.percentile(samples, [2.5, 97.5])]
        if len(samples) >= required
        else None
    )
    return result


def stratify(
    labels: np.ndarray,
    scores: np.ndarray,
    groups: Sequence[str],
    spec: MetricSpec,
    subgroups: Mapping[str, Mapping[str, Subgroup]],
    *,
    minimum_positives: int | None = None,
) -> dict[str, Any]:
    """Evaluate every declared (label, subgroup) pair."""
    return {
        label: {
            name: positive_subgroup_metrics(
                labels,
                scores,
                groups,
                spec,
                label,
                subgroup,
                minimum_positives=minimum_positives,
            )
            for name, subgroup in by_name.items()
        }
        for label, by_name in subgroups.items()
    }
