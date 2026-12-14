"""Simple adjusted dependency models for frozen-model prediction scores.

The models are descriptive: among known positive cases, they quantify how a
continuous image-derived property is associated with the model score after
holding a small set of prespecified covariates fixed. Grouped bootstrap intervals
preserve the evaluation cohort's study/patient unit.
"""

from __future__ import annotations

from collections import OrderedDict
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.stats import rankdata, spearmanr


def smoothed_binary_auc(
    labels: Sequence[float], scores: Sequence[float]
) -> dict[str, float | int]:
    """Within-group AUROC plus a finite empirical-logit version.

    The half-observation correction changes only the regression outcome. The
    reported AUROC remains the usual Mann-Whitney statistic, including half
    credit for ties.
    """
    labels = np.asarray(labels, dtype=np.float64)
    scores = np.asarray(scores, dtype=np.float64)
    if labels.ndim != 1 or scores.shape != labels.shape:
        raise ValueError("labels and scores must be aligned one-dimensional arrays")
    if not np.isfinite(labels).all() or not np.isfinite(scores).all():
        raise ValueError("labels and scores must be finite")
    if not np.isin(labels, (0.0, 1.0)).all():
        raise ValueError("labels must be binary")
    positive = labels == 1
    n_positive = int(positive.sum())
    n_negative = int((~positive).sum())
    if not n_positive or not n_negative:
        raise ValueError("AUROC requires both classes")
    pairs = n_positive * n_negative
    ranks = rankdata(scores, method="average")
    wins = float(ranks[positive].sum() - n_positive * (n_positive + 1) / 2.0)
    auc = wins / pairs
    smoothed = (wins + 0.5) / (pairs + 1.0)
    return {
        "auc": float(auc),
        "smoothed_auc": float(smoothed),
        "logit_smoothed_auc": float(np.log(smoothed / (1.0 - smoothed))),
        "positive": n_positive,
        "negative": n_negative,
        "pairs": int(pairs),
    }


def grouped_spearman(
    first: Sequence[float],
    second: Sequence[float],
    groups: Sequence[str],
    *,
    bootstrap_replicates: int = 1000,
    seed: int = 20260803,
) -> dict[str, Any]:
    """Spearman association with study-grouped percentile bootstrap CI."""
    first = np.asarray(first, dtype=np.float64)
    second = np.asarray(second, dtype=np.float64)
    groups = np.asarray(groups)
    if first.ndim != 1 or second.shape != first.shape or groups.shape != first.shape:
        raise ValueError("values and groups must be aligned one-dimensional arrays")
    if not np.isfinite(first).all() or not np.isfinite(second).all():
        raise ValueError("values must be finite")
    point = float(spearmanr(first, second).statistic)
    unique = np.unique(groups)
    locations = {group: np.flatnonzero(groups == group) for group in unique}
    generator = np.random.default_rng(seed)
    samples = []
    for _ in range(bootstrap_replicates):
        drawn = generator.choice(unique, size=unique.size, replace=True)
        rows = np.concatenate([locations[group] for group in drawn])
        value = float(spearmanr(first[rows], second[rows]).statistic)
        if np.isfinite(value):
            samples.append(value)
    if len(samples) < max(20, bootstrap_replicates // 2):
        raise RuntimeError("too few usable grouped Spearman bootstrap samples")
    return {
        "spearman": point,
        "spearman_95ci": [float(x) for x in np.percentile(samples, [2.5, 97.5])],
        "n": int(first.size),
        "groups": int(unique.size),
        "bootstrap_replicates": bootstrap_replicates,
        "bootstrap_usable": len(samples),
    }


def standardize_within(
    values: Sequence[float], strata: Sequence[str | int]
) -> np.ndarray:
    """Z-score values separately within each stratum."""
    values = np.asarray(values, dtype=np.float64)
    strata = np.asarray(strata)
    if values.ndim != 1 or strata.shape != values.shape:
        raise ValueError("values and strata must be aligned one-dimensional arrays")
    result = np.empty_like(values)
    for level in np.unique(strata):
        rows = strata == level
        scale = float(np.std(values[rows]))
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError(f"constant outcome in stratum {level!r}")
        result[rows] = (values[rows] - float(np.mean(values[rows]))) / scale
    return result


def _standardize_columns(
    predictors: Mapping[str, Sequence[float]],
) -> tuple[OrderedDict[str, np.ndarray], dict[str, dict[str, float]]]:
    result: OrderedDict[str, np.ndarray] = OrderedDict()
    summary: dict[str, dict[str, float]] = {}
    lengths = set()
    for name, values in predictors.items():
        column = np.asarray(values, dtype=np.float64)
        if column.ndim != 1 or not np.isfinite(column).all():
            raise ValueError(
                f"{name}: predictors must be finite one-dimensional arrays"
            )
        scale = float(np.std(column))
        if scale <= 0:
            raise ValueError(f"{name}: constant predictor")
        result[name] = (column - float(np.mean(column))) / scale
        summary[name] = {
            "mean": float(np.mean(column)),
            "std": scale,
            "minimum": float(np.min(column)),
            "median": float(np.median(column)),
            "maximum": float(np.max(column)),
        }
        lengths.add(column.size)
    if len(lengths) != 1:
        raise ValueError("predictor columns have different lengths")
    return result, summary


def standardize_predictors_within(
    predictors: Mapping[str, Sequence[float]],
    strata: Sequence[str | int],
) -> OrderedDict[str, np.ndarray]:
    """Z-score every predictor within organ before a pooled analysis."""
    strata = np.asarray(strata)
    return OrderedDict(
        (name, standardize_within(values, strata))
        for name, values in predictors.items()
    )


def _design(
    columns: OrderedDict[str, np.ndarray],
    fixed_effects: Sequence[str] | None,
) -> tuple[np.ndarray, list[str]]:
    names = list(columns)
    parts = [np.ones(len(next(iter(columns.values()))), dtype=np.float64)]
    parts.extend(columns[name] for name in names)
    design_names = ["intercept", *names]
    if fixed_effects is not None:
        fixed = np.asarray(fixed_effects)
        levels = sorted(str(value) for value in np.unique(fixed))
        fixed = fixed.astype(str)
        for level in levels[1:]:
            parts.append((fixed == level).astype(np.float64))
            design_names.append(f"fixed:{level}")
    return np.column_stack(parts), design_names


def _ols_summary(
    outcome: np.ndarray,
    columns: OrderedDict[str, np.ndarray],
    fixed_effects: Sequence[str] | None,
) -> dict[str, Any]:
    design, names = _design(columns, fixed_effects)
    coefficient = np.linalg.lstsq(design, outcome, rcond=None)[0]
    residual = outcome - design @ coefficient
    sse = float(residual @ residual)
    centred = outcome - float(np.mean(outcome))
    sst = float(centred @ centred)
    r2 = 1.0 - sse / sst if sst > 0 else np.nan

    predictor_names = list(columns)
    beta = {name: float(coefficient[names.index(name)]) for name in predictor_names}
    partial_r2 = {}
    for name in predictor_names:
        reduced = np.delete(design, names.index(name), axis=1)
        reduced_coefficient = np.linalg.lstsq(reduced, outcome, rcond=None)[0]
        reduced_residual = outcome - reduced @ reduced_coefficient
        reduced_sse = float(reduced_residual @ reduced_residual)
        partial_r2[name] = (
            float((reduced_sse - sse) / reduced_sse) if reduced_sse > 0 else np.nan
        )

    vif = {}
    for name in predictor_names:
        target = columns[name]
        others = OrderedDict(
            (other, value) for other, value in columns.items() if other != name
        )
        auxiliary, _ = _design(others, fixed_effects)
        fitted = auxiliary @ np.linalg.lstsq(auxiliary, target, rcond=None)[0]
        auxiliary_sse = float(np.sum((target - fitted) ** 2))
        auxiliary_sst = float(np.sum((target - float(np.mean(target))) ** 2))
        auxiliary_r2 = 1.0 - auxiliary_sse / auxiliary_sst
        vif[name] = (
            float(1.0 / (1.0 - auxiliary_r2))
            if auxiliary_r2 < 1.0 - 1e-12
            else float("inf")
        )
    return {
        "beta": beta,
        "partial_r2": partial_r2,
        "vif": vif,
        "r2": float(r2),
        "rank": int(np.linalg.matrix_rank(design)),
        "parameters": int(design.shape[1]),
    }


def fit_multivariable_dependency(
    outcome: Sequence[float],
    predictors: Mapping[str, Sequence[float]],
    groups: Sequence[str],
    *,
    fixed_effects: Sequence[str] | None = None,
    bootstrap_replicates: int = 1000,
    seed: int = 20260803,
) -> dict[str, Any]:
    """Fit standardized OLS and study-grouped bootstrap confidence intervals."""
    outcome = np.asarray(outcome, dtype=np.float64)
    groups = np.asarray(groups)
    if outcome.ndim != 1 or groups.shape != outcome.shape:
        raise ValueError("outcome and groups must be aligned one-dimensional arrays")
    if not np.isfinite(outcome).all():
        raise ValueError("outcome must be finite")
    if fixed_effects is not None and np.asarray(fixed_effects).shape != outcome.shape:
        raise ValueError("fixed effects must align with outcome")
    columns, predictor_summary = _standardize_columns(predictors)
    if len(outcome) != len(next(iter(columns.values()))):
        raise ValueError("outcome and predictors have different lengths")
    outcome = (outcome - float(np.mean(outcome))) / float(np.std(outcome))
    point = _ols_summary(outcome, columns, fixed_effects)

    unique_groups = np.unique(groups)
    locations = {group: np.flatnonzero(groups == group) for group in unique_groups}
    generator = np.random.default_rng(seed)
    beta_samples = {name: [] for name in columns}
    partial_samples = {name: [] for name in columns}
    r2_samples = []
    fixed_array = None if fixed_effects is None else np.asarray(fixed_effects)
    for _ in range(bootstrap_replicates):
        drawn = generator.choice(unique_groups, size=unique_groups.size, replace=True)
        rows = np.concatenate([locations[group] for group in drawn])
        sampled_columns = OrderedDict(
            (name, value[rows]) for name, value in columns.items()
        )
        sampled_fixed = None if fixed_array is None else fixed_array[rows]
        try:
            fitted = _ols_summary(outcome[rows], sampled_columns, sampled_fixed)
        except np.linalg.LinAlgError:
            continue
        if not np.isfinite(fitted["r2"]):
            continue
        r2_samples.append(fitted["r2"])
        for name in columns:
            beta_samples[name].append(fitted["beta"][name])
            partial_samples[name].append(fitted["partial_r2"][name])

    required = max(20, bootstrap_replicates // 2)
    usable = len(r2_samples)
    if usable < required:
        raise RuntimeError(
            f"only {usable}/{bootstrap_replicates} bootstrap samples were usable"
        )

    def interval(values: Sequence[float]) -> list[float]:
        return [float(value) for value in np.percentile(values, [2.5, 97.5])]

    coefficients = {}
    for name in columns:
        beta_values = np.asarray(beta_samples[name], dtype=np.float64)
        lower_tail = (float(np.sum(beta_values <= 0)) + 1.0) / (len(beta_values) + 1.0)
        upper_tail = (float(np.sum(beta_values >= 0)) + 1.0) / (len(beta_values) + 1.0)
        coefficients[name] = {
            "standardized_beta": point["beta"][name],
            "standardized_beta_95ci": interval(beta_samples[name]),
            "bootstrap_two_sided_p": float(min(1.0, 2.0 * min(lower_tail, upper_tail))),
            "partial_r2": point["partial_r2"][name],
            "partial_r2_95ci": interval(partial_samples[name]),
            "vif": point["vif"][name],
            "source_summary": predictor_summary[name],
        }
    correlation = np.corrcoef(np.column_stack(list(columns.values())), rowvar=False)
    return {
        "n": int(outcome.size),
        "groups": int(unique_groups.size),
        "predictors": list(columns),
        "coefficients": coefficients,
        "full_model_r2": point["r2"],
        "full_model_r2_95ci": interval(r2_samples),
        "design_rank": point["rank"],
        "parameters": point["parameters"],
        "bootstrap_replicates": bootstrap_replicates,
        "bootstrap_usable": usable,
        "predictor_correlation": {
            first: {
                second: float(correlation[i, j]) for j, second in enumerate(columns)
            }
            for i, first in enumerate(columns)
        },
    }
