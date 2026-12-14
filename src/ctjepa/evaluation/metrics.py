"""Classification metrics for frozen-feature readouts.

Every readout reports, per label and as a macro average: AUROC, average
precision, the average precision a random ranker would reach (the positive
prevalence), and

    skill = (AP - prevalence) / (1 - prevalence)

which is average precision normalised by that random baseline, so a value is
comparable across labels of wildly different prevalence. Confidence intervals
resample the *declared grouping unit*, and the unit is named in the output, so a
study-level bootstrap can never be quietly read as a patient-level one.

Labels are macro-averaged only when they carry enough positives to support an
estimate; the excluded ones are still reported individually with their counts.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

MACRO_KEYS = ("auroc", "auprc", "skill")


@dataclass(frozen=True)
class MetricSpec:
    """How to score one readout on one cohort."""

    label_names: tuple[str, ...]
    grouping_unit: str
    minimum_positives: int = 20
    bootstrap_replicates: int = 1000
    seed: int = 20260803
    #: Upper edges of the prevalence bands used for the automatic stratification.
    prevalence_bands: tuple[float, ...] = (0.01, 0.10)

    def __post_init__(self) -> None:
        object.__setattr__(self, "label_names", tuple(self.label_names))
        if not self.label_names:
            raise ValueError("label_names must be nonempty")
        if not self.grouping_unit:
            raise ValueError("grouping_unit must name the resampled unit")
        if self.minimum_positives < 1:
            raise ValueError("minimum_positives must be at least 1")
        if any(
            a >= b for a, b in zip(self.prevalence_bands, self.prevalence_bands[1:])
        ):
            raise ValueError("prevalence_bands must increase")

    def band(self, prevalence: float) -> str:
        edges = (0.0, *self.prevalence_bands, 1.0)
        names = _band_names(len(self.prevalence_bands) + 1)
        for name, lo, hi in zip(names, edges, edges[1:]):
            if lo <= prevalence < hi or (hi == 1.0 and prevalence == 1.0):
                return name
        return names[-1]


def _band_names(count: int) -> tuple[str, ...]:
    if count == 2:
        return ("low", "high")
    if count == 3:
        return ("low", "medium", "high")
    return tuple(f"band_{i}" for i in range(count))


def _label_scores(y: np.ndarray, p: np.ndarray) -> dict[str, Any] | None:
    """AUROC / AP / prevalence / skill for one label, or None if degenerate."""
    from sklearn.metrics import average_precision_score, roc_auc_score

    if y.size == 0 or np.unique(y).size < 2:
        return None
    prevalence = float(np.mean(y))
    average_precision = float(average_precision_score(y, p))
    return {
        "n": int(y.size),
        "positives": int(np.sum(y == 1)),
        "prevalence": prevalence,
        "random_auprc": prevalence,
        "auroc": float(roc_auc_score(y, p)),
        "auprc": average_precision,
        "skill": float((average_precision - prevalence) / (1.0 - prevalence))
        if prevalence < 1.0
        else float("nan"),
    }


def _valid_mask(labels: np.ndarray, scores: np.ndarray, index: int) -> np.ndarray:
    return np.isfinite(labels[:, index]) & np.isfinite(scores[:, index])


def per_label_metrics(
    labels: np.ndarray, scores: np.ndarray, spec: MetricSpec
) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for index, name in enumerate(spec.label_names):
        keep = _valid_mask(labels, scores, index)
        y = labels[keep, index]
        value = _label_scores(y, scores[keep, index])
        if value is None:
            value = {
                "n": int(y.size),
                "positives": int(np.sum(y == 1)) if y.size else 0,
                "prevalence": float(np.mean(y)) if y.size else None,
                "random_auprc": float(np.mean(y)) if y.size else None,
                "auroc": None,
                "auprc": None,
                "skill": None,
            }
        value["in_macro"] = bool(
            value["auroc"] is not None and value["positives"] >= spec.minimum_positives
        )
        result[str(name)] = value
    return result


def _macro(
    per_label: Mapping[str, Mapping[str, Any]], names: Iterable[str]
) -> dict[str, Any]:
    names = [n for n in names if per_label.get(n, {}).get("auroc") is not None]
    if not names:
        return {"labels": 0, **{k: None for k in MACRO_KEYS}}
    values = {
        key: float(np.mean([per_label[n][key] for n in names])) for key in MACRO_KEYS
    }
    return {
        "labels": len(names),
        "mean_prevalence": float(np.mean([per_label[n]["prevalence"] for n in names])),
        **values,
    }


def _strata_maps(
    per_label: Mapping[str, Mapping[str, Any]],
    spec: MetricSpec,
    strata: Mapping[str, Mapping[str, str]] | None,
) -> dict[str, dict[str, list[str]]]:
    """Label groupings, always including an automatic prevalence banding."""
    maps: dict[str, dict[str, list[str]]] = {}
    included = [n for n, v in per_label.items() if v["in_macro"]]
    bands: dict[str, list[str]] = defaultdict(list)
    for name in included:
        bands[spec.band(per_label[name]["prevalence"])].append(name)
    maps["prevalence_band"] = dict(bands)
    for stratum, assignment in (strata or {}).items():
        groups: dict[str, list[str]] = defaultdict(list)
        for name in included:
            groups[str(assignment.get(name, "uncategorised"))].append(name)
        maps[stratum] = dict(groups)
    return maps


def point_metrics(
    labels: np.ndarray,
    scores: np.ndarray,
    spec: MetricSpec,
    *,
    strata: Mapping[str, Mapping[str, str]] | None = None,
) -> dict[str, Any]:
    labels = np.asarray(labels, dtype=np.float64)
    scores = np.asarray(scores, dtype=np.float64)
    if labels.shape != scores.shape:
        raise ValueError(f"labels {labels.shape} and scores {scores.shape} differ")
    if labels.shape[1] != len(spec.label_names):
        raise ValueError("label count does not match label_names")
    per_label = per_label_metrics(labels, scores, spec)
    included = [n for n, v in per_label.items() if v["in_macro"]]
    if not included:
        raise ValueError(f"no label reaches minimum_positives={spec.minimum_positives}")
    maps = _strata_maps(per_label, spec, strata)
    return {
        "grouping_unit": spec.grouping_unit,
        "minimum_positives": spec.minimum_positives,
        "macro": _macro(per_label, included),
        "macro_labels": included,
        "excluded_labels": {
            n: {"positives": v["positives"], "n": v["n"]}
            for n, v in per_label.items()
            if not v["in_macro"]
        },
        "strata": {
            stratum: {
                group: _macro(per_label, members)
                for group, members in sorted(groups.items())
            }
            for stratum, groups in maps.items()
        },
        "per_label": per_label,
    }


def _group_index(groups: Sequence[str]) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    values = np.asarray(list(groups))
    unique = np.unique(values)
    return unique, {g: np.flatnonzero(values == g) for g in unique}


def bootstrap_metrics(
    labels: np.ndarray,
    scores: np.ndarray,
    groups: Sequence[str],
    spec: MetricSpec,
    *,
    strata: Mapping[str, Mapping[str, str]] | None = None,
) -> dict[str, Any]:
    """Point estimates and grouped-bootstrap CIs at every reporting level.

    Macro composition and taxonomy membership are fixed by the point estimate.
    The same resampled grouping units feed macro, stratum, and per-label
    intervals, so every table reports uncertainty under one coherent design.
    """
    result = point_metrics(labels, scores, spec, strata=strata)
    labels = np.asarray(labels, dtype=np.float64)
    scores = np.asarray(scores, dtype=np.float64)
    if len(groups) != labels.shape[0]:
        raise ValueError("groups must have one entry per row")
    unique, by_group = _group_index(groups)
    included = result["macro_labels"]
    scorable = [
        name
        for name, value in result["per_label"].items()
        if value["auroc"] is not None
    ]
    maps = _strata_maps(result["per_label"], spec, strata)
    keys = (*MACRO_KEYS, "prevalence")
    label_samples = {name: {key: [] for key in keys} for name in scorable}
    macro_samples = {key: [] for key in keys}
    stratum_samples = {
        stratum: {group: {key: [] for key in keys} for group in groups_by_name}
        for stratum, groups_by_name in maps.items()
    }
    generator = np.random.default_rng(spec.seed)
    for _ in range(spec.bootstrap_replicates):
        drawn = generator.choice(unique, size=unique.size, replace=True)
        rows = np.concatenate([by_group[g] for g in drawn])
        values: dict[str, dict[str, float]] = {}
        for name in scorable:
            column = spec.label_names.index(name)
            keep = _valid_mask(labels[rows], scores[rows], column)
            value = _label_scores(
                labels[rows][keep, column], scores[rows][keep, column]
            )
            if value is None:
                continue
            values[name] = value
            for key in keys:
                label_samples[name][key].append(float(value[key]))
        macro_values = [values[name] for name in included if name in values]
        if not macro_values:
            continue
        for key in keys:
            macro_samples[key].append(
                float(np.mean([value[key] for value in macro_values]))
            )
        for stratum, groups_by_name in maps.items():
            for group, members in groups_by_name.items():
                present = [values[name] for name in members if name in values]
                if not present:
                    continue
                for key in keys:
                    stratum_samples[stratum][group][key].append(
                        float(np.mean([value[key] for value in present]))
                    )

    usable = len(macro_samples["auroc"])
    if usable < max(20, spec.bootstrap_replicates // 2):
        raise RuntimeError(f"only {usable} usable bootstrap replicates")

    def interval(values: Sequence[float]) -> list[float] | None:
        if len(values) < max(20, spec.bootstrap_replicates // 2):
            return None
        return [float(x) for x in np.percentile(values, [2.5, 97.5])]

    for name, samples in label_samples.items():
        entry = result["per_label"][name]
        for key in keys:
            entry[f"{key}_95ci"] = interval(samples[key])
        entry["random_auprc_95ci"] = entry["prevalence_95ci"]
        entry["bootstrap_usable"] = len(samples["auroc"])

    for key in MACRO_KEYS:
        result["macro"][f"{key}_95ci"] = interval(macro_samples[key])
    result["macro"]["mean_prevalence_95ci"] = interval(macro_samples["prevalence"])
    result["macro"]["random_auprc_95ci"] = result["macro"]["mean_prevalence_95ci"]

    for stratum, groups_by_name in stratum_samples.items():
        for group, samples in groups_by_name.items():
            entry = result["strata"][stratum][group]
            for key in MACRO_KEYS:
                entry[f"{key}_95ci"] = interval(samples[key])
            entry["mean_prevalence_95ci"] = interval(samples["prevalence"])
            entry["random_auprc_95ci"] = entry["mean_prevalence_95ci"]
            entry["bootstrap_usable"] = len(samples["auroc"])

    result["bootstrap"] = {
        "unit": spec.grouping_unit,
        "units": int(unique.size),
        "requested": spec.bootstrap_replicates,
        "usable": usable,
        "seed": spec.seed,
        **{f"macro_{key}_95ci": interval(macro_samples[key]) for key in MACRO_KEYS},
        "macro_mean_prevalence_95ci": interval(macro_samples["prevalence"]),
    }
    return result


def paired_delta(
    labels: np.ndarray,
    scores_a: np.ndarray,
    scores_b: np.ndarray,
    groups: Sequence[str],
    spec: MetricSpec,
) -> dict[str, Any]:
    """Bootstrap the *difference* b - a on identical cases.

    Two readouts, or two encoders, evaluated on the same cohort are paired; a
    paired interval is far tighter than comparing two independent intervals, and
    it is the only honest way to say one is better than the other.
    """
    labels = np.asarray(labels, dtype=np.float64)
    scores_a = np.asarray(scores_a, dtype=np.float64)
    scores_b = np.asarray(scores_b, dtype=np.float64)
    base_a = point_metrics(labels, scores_a, spec)
    base_b = point_metrics(labels, scores_b, spec)
    included = [n for n in base_a["macro_labels"] if n in set(base_b["macro_labels"])]
    if not included:
        raise ValueError("the two readouts share no macro-eligible label")
    columns = [spec.label_names.index(n) for n in included]
    unique, by_group = _group_index(groups)
    generator = np.random.default_rng(spec.seed)
    samples: dict[str, list[float]] = {key: [] for key in MACRO_KEYS}
    for _ in range(spec.bootstrap_replicates):
        drawn = generator.choice(unique, size=unique.size, replace=True)
        rows = np.concatenate([by_group[g] for g in drawn])
        deltas: dict[str, list[float]] = {key: [] for key in MACRO_KEYS}
        for column in columns:
            keep = _valid_mask(labels[rows], scores_a[rows], column) & _valid_mask(
                labels[rows], scores_b[rows], column
            )
            y = labels[rows][keep, column]
            first = _label_scores(y, scores_a[rows][keep, column])
            second = _label_scores(y, scores_b[rows][keep, column])
            if first is None or second is None:
                continue
            for key in MACRO_KEYS:
                deltas[key].append(second[key] - first[key])
        if not deltas["auroc"]:
            continue
        for key in MACRO_KEYS:
            samples[key].append(float(np.mean(deltas[key])))
    usable = len(samples["auroc"])
    if usable < max(20, spec.bootstrap_replicates // 2):
        raise RuntimeError(f"only {usable} usable paired replicates")
    result = {
        "grouping_unit": spec.grouping_unit,
        "labels": included,
        "usable_replicates": usable,
        "seed": spec.seed,
    }
    for key in MACRO_KEYS:
        interval = [float(x) for x in np.percentile(samples[key], [2.5, 97.5])]
        result[f"macro_{key}"] = {
            "a": base_a["macro"][key],
            "b": base_b["macro"][key],
            "delta": base_b["macro"][key] - base_a["macro"][key],
            "delta_95ci": interval,
            "excludes_zero": bool(interval[0] > 0 or interval[1] < 0),
        }
    return result


def scan_macro_binary_metrics(
    labels: np.ndarray,
    scores: np.ndarray,
    groups: Sequence[str],
    spec: MetricSpec,
) -> dict[str, Any]:
    """Equal-scan macro metrics for a binary token-localisation task.

    Only scans containing at least one positive and one eligible same-scan
    negative contribute. This prevents cross-scan score offsets and large organs
    from dominating the primary localisation result.
    """
    y = np.asarray(labels, dtype=np.float64).reshape(-1)
    p = np.asarray(scores, dtype=np.float64).reshape(-1)
    group_values = np.asarray(groups)
    if y.shape != p.shape or y.shape[0] != group_values.shape[0]:
        raise ValueError("labels, scores, and groups must align")
    per_scan = []
    for group in np.unique(group_values):
        keep = (group_values == group) & np.isfinite(y) & np.isfinite(p)
        value = _label_scores(y[keep], p[keep])
        if value is not None:
            per_scan.append({"group": str(group), **value})
    if not per_scan:
        raise ValueError("no scan has both positive and negative eligible tokens")

    def average(rows: Sequence[Mapping[str, Any]], key: str) -> float:
        return float(np.mean([row[key] for row in rows]))

    result: dict[str, Any] = {
        "aggregation": "equal-weight macro average over evaluable scans",
        "grouping_unit": spec.grouping_unit,
        "scans_evaluable": len(per_scan),
        "n": int(sum(row["n"] for row in per_scan)),
        "positives": int(sum(row["positives"] for row in per_scan)),
        "mean_prevalence": average(per_scan, "prevalence"),
        "random_auprc": average(per_scan, "prevalence"),
        **{key: average(per_scan, key) for key in MACRO_KEYS},
    }
    generator = np.random.default_rng(spec.seed)
    samples = {key: [] for key in (*MACRO_KEYS, "prevalence")}
    for _ in range(spec.bootstrap_replicates):
        drawn = generator.integers(0, len(per_scan), size=len(per_scan))
        selected = [per_scan[index] for index in drawn]
        for key in samples:
            samples[key].append(average(selected, key))
    required = max(20, spec.bootstrap_replicates // 2)

    def interval(values: Sequence[float]) -> list[float] | None:
        if len(values) < required:
            return None
        return [float(value) for value in np.percentile(values, [2.5, 97.5])]

    for key in MACRO_KEYS:
        result[f"{key}_95ci"] = interval(samples[key])
    result["mean_prevalence_95ci"] = interval(samples["prevalence"])
    result["random_auprc_95ci"] = result["mean_prevalence_95ci"]
    result["bootstrap"] = {
        "unit": spec.grouping_unit,
        "units": len(per_scan),
        "requested": spec.bootstrap_replicates,
        "usable": spec.bootstrap_replicates,
        "seed": spec.seed,
    }
    return result


def scan_macro_spearman(
    values: Sequence[float],
    scores: Sequence[float],
    groups: Sequence[str],
    spec: MetricSpec,
    *,
    minimum_observations: int = 3,
) -> dict[str, Any]:
    """Equal-scan Spearman association with a scan bootstrap."""
    from scipy.stats import spearmanr

    x = np.asarray(values, dtype=np.float64)
    y = np.asarray(scores, dtype=np.float64)
    group_values = np.asarray(groups)
    if x.shape != y.shape or x.shape[0] != group_values.shape[0]:
        raise ValueError("values, scores, and groups must align")
    per_scan = []
    for group in np.unique(group_values):
        keep = (group_values == group) & np.isfinite(x) & np.isfinite(y)
        if int(keep.sum()) < minimum_observations:
            continue
        if np.unique(x[keep]).size < 2 or np.unique(y[keep]).size < 2:
            continue
        rho = float(spearmanr(x[keep], y[keep]).statistic)
        if np.isfinite(rho):
            per_scan.append((str(group), rho, int(keep.sum())))
    result: dict[str, Any] = {
        "aggregation": "equal-weight macro average over evaluable scans",
        "grouping_unit": spec.grouping_unit,
        "scans_evaluable": len(per_scan),
        "observations": int(sum(row[2] for row in per_scan)),
        "minimum_observations_per_scan": minimum_observations,
        "evaluable": bool(per_scan),
    }
    if not per_scan:
        return result
    result["spearman_rho"] = float(np.mean([row[1] for row in per_scan]))
    generator = np.random.default_rng(spec.seed)
    samples = []
    for _ in range(spec.bootstrap_replicates):
        drawn = generator.integers(0, len(per_scan), size=len(per_scan))
        samples.append(float(np.mean([per_scan[index][1] for index in drawn])))
    required = max(20, spec.bootstrap_replicates // 2)
    result["spearman_rho_95ci"] = (
        [float(value) for value in np.percentile(samples, [2.5, 97.5])]
        if len(samples) >= required
        else None
    )
    result["bootstrap_usable"] = len(samples)
    return result
