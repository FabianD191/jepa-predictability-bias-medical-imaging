"""Quantitative localization metrics for attentive multiple-instance probes.

The attentive scan head exposes two different token maps.  Its softmax weights
describe token selection, while ``weight * instance_logit`` is the signed token
contribution and sums exactly to the scan logit.  This module deliberately keeps
both quantities and compares them with exact annotation support on the retained
production-token grid.

The maps are not segmentations.  Metrics therefore avoid a fitted heatmap
threshold: token AP measures ranking, attention mass measures the complete soft
distribution, and fixed top-k hits describe a physical token budget.  Every
overlap statistic carries its uniform-token expectation so large organs do not
receive unearned credit merely because they cover much of a scan.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

DEFAULT_TOP_K = (1, 5, 10)
SUMMARY_METRICS = (
    "attention_mass_excess",
    "attention_mass_normalized_gain",
    "average_precision_lift",
    "top1_hit_minus_chance",
    "top5_hit_minus_chance",
    "top10_hit_minus_chance",
    "attention_weighted_fill_excess",
    "positive_contribution_mass_excess",
    "deletion_delta_logit",
    "region_only_minus_full_logit",
    "class_specific_attention_mass_delta",
    "entity_hit_fraction_at_5",
    "entity_hit_fraction_at_10",
)


PATHOLOGY_REFERENCE_METRICS = (
    "pathology_token_share_of_domain",
    "pathology_tokens_inside_reference_fraction",
    "domain_attention_mass",
    "pathology_attention_share_of_domain",
    "pathology_attention_share_excess",
    "pathology_average_precision_within_domain_lift",
    "pathology_top1_hit_within_domain_minus_chance",
    "pathology_positive_contribution_share_of_domain",
    "pathology_positive_contribution_share_excess",
    "pathology_to_context_attention_density_log2_ratio",
)


@dataclass(frozen=True)
class TokenRegion:
    """One voxel annotation projected onto a scan's retained token rows."""

    fill: np.ndarray
    entity_supports: tuple[np.ndarray, ...] = ()
    name: str = "region"

    def validate(self, tokens: int) -> "TokenRegion":
        fill = np.asarray(self.fill, dtype=np.float64)
        if fill.shape != (tokens,):
            raise ValueError(f"{self.name}: region fill must have {tokens} entries")
        if not np.isfinite(fill).all() or np.any((fill < 0) | (fill > 1)):
            raise ValueError(f"{self.name}: token fill must be finite in [0,1]")
        for support in self.entity_supports:
            value = np.asarray(support, dtype=bool)
            if value.shape != (tokens,):
                raise ValueError(f"{self.name}: entity support shape differs")
        return self

    @property
    def support(self) -> np.ndarray:
        return np.asarray(self.fill) > 0


def dense_region(
    tokens: int,
    token_rows: Sequence[int] | np.ndarray,
    fills: Sequence[float] | np.ndarray,
    *,
    entity_rows: Iterable[Sequence[int] | np.ndarray] = (),
    name: str = "region",
) -> TokenRegion:
    """Build a dense token region from sparse exact-overlap rows."""
    rows = np.asarray(token_rows, dtype=np.int64)
    values = np.asarray(fills, dtype=np.float64)
    if rows.shape != values.shape or rows.ndim != 1:
        raise ValueError("token rows and fills must be matching vectors")
    if np.any((rows < 0) | (rows >= tokens)) or len(np.unique(rows)) != len(rows):
        raise ValueError("token rows are out of range or duplicated")
    fill = np.zeros(tokens, dtype=np.float64)
    fill[rows] = values
    entities = []
    for local_rows in entity_rows:
        local = np.asarray(local_rows, dtype=np.int64)
        if np.any((local < 0) | (local >= tokens)):
            raise ValueError("entity token row is outside the scan")
        support = np.zeros(tokens, dtype=bool)
        support[local] = True
        entities.append(support)
    return TokenRegion(fill, tuple(entities), name).validate(tokens)


def _average_precision(binary: np.ndarray, scores: np.ndarray) -> float:
    """Tie-aware average precision without requiring sklearn at import time."""
    target = np.asarray(binary, dtype=bool)
    value = np.asarray(scores, dtype=np.float64)
    positives = int(target.sum())
    if positives == 0:
        return float("nan")
    order = np.argsort(-value, kind="stable")
    sorted_scores = value[order]
    sorted_target = target[order]
    # Average precision is a step integral over distinct score thresholds.  All
    # tied tokens enter together, so arbitrary token row order cannot help.
    ends = np.r_[
        np.flatnonzero(sorted_scores[1:] != sorted_scores[:-1]) + 1, len(value)
    ]
    true_positive = np.cumsum(sorted_target)[ends - 1]
    precision = true_positive / ends
    recall = true_positive / positives
    previous = np.r_[0.0, recall[:-1]]
    return float(np.sum((recall - previous) * precision))


def random_top_k_hit_probability(tokens: int, positives: int, k: int) -> float:
    """Exact probability that k uniformly sampled tokens hit the region."""
    if tokens <= 0 or not 0 <= positives <= tokens:
        raise ValueError("invalid token/positive counts")
    k = min(max(int(k), 0), tokens)
    if positives == 0 or k == 0:
        return 0.0
    if k > tokens - positives:
        return 1.0
    miss = 1.0
    for index in range(k):
        miss *= (tokens - positives - index) / (tokens - index)
    return float(1.0 - miss)


def _safe_ratio(numerator: float, denominator: float) -> float | None:
    return None if denominator <= np.finfo(np.float64).tiny else numerator / denominator


def localization_metrics(
    attention: np.ndarray,
    contribution: np.ndarray,
    region: TokenRegion,
    *,
    alternative_attention: np.ndarray | None = None,
    top_k: Sequence[int] = DEFAULT_TOP_K,
) -> dict[str, Any]:
    """Measure one class map against one lesion or anatomy region.

    ``alternative_attention`` contains the other class heads for the same scan.
    Its region mass is a within-scan class-specificity control: positive values
    mean the target head localizes more strongly than the average wrong head.
    """
    weight = np.asarray(attention, dtype=np.float64)
    evidence = np.asarray(contribution, dtype=np.float64)
    if weight.ndim != 1 or evidence.shape != weight.shape or weight.size == 0:
        raise ValueError("attention and contribution must be matching vectors")
    if not np.isfinite(weight).all() or not np.isfinite(evidence).all():
        raise ValueError("attention/contribution contains non-finite values")
    if np.any(weight < 0) or not np.isclose(weight.sum(), 1.0, atol=2e-5):
        raise ValueError("attention must be a non-negative unit-sum distribution")
    region.validate(weight.size)
    fill = np.asarray(region.fill, dtype=np.float64)
    support = fill > 0
    tokens = int(weight.size)
    positives = int(support.sum())
    prevalence = positives / tokens
    result: dict[str, Any] = {
        "token_count": tokens,
        "region_token_count": positives,
        "region_token_fraction": prevalence,
        "region_fill_mean_over_all_tokens": float(fill.mean()),
        "region_entity_count": len(region.entity_supports),
        "attention_entropy": float(
            -np.sum(weight * np.log(np.maximum(weight, 1e-300)))
        ),
        "attention_effective_token_count": float(
            np.exp(-np.sum(weight * np.log(np.maximum(weight, 1e-300))))
        ),
        "scan_logit_from_contributions": float(evidence.sum()),
    }
    if positives == 0:
        result["region_evaluable"] = False
        for name in (
            "attention_mass",
            "attention_mass_excess",
            "attention_mass_lift",
            "attention_mass_normalized_gain",
            "average_precision",
            "average_precision_lift",
            "attention_weighted_fill",
            "attention_weighted_fill_excess",
            "positive_contribution_mass",
            "positive_contribution_mass_excess",
            "signed_contribution_in_region",
            "absolute_contribution_fraction",
            "deletion_delta_logit",
            "region_only_minus_full_logit",
            "class_specific_attention_mass_delta",
        ):
            result[name] = None
        return result

    result["region_evaluable"] = True
    order = np.argsort(-weight, kind="stable")
    attention_mass = float(weight[support].sum())
    uniform_fill = float(fill.mean())
    weighted_fill = float(np.dot(weight, fill))
    result.update(
        {
            "attention_mass": attention_mass,
            "attention_mass_excess": attention_mass - prevalence,
            "attention_mass_lift": attention_mass / prevalence,
            "attention_mass_normalized_gain": (
                (attention_mass - prevalence) / (1.0 - prevalence)
                if prevalence < 1.0
                else 0.0
            ),
            "average_precision": _average_precision(support, weight),
            "attention_weighted_fill": weighted_fill,
            "attention_weighted_fill_excess": weighted_fill - uniform_fill,
            "top1_fill": float(fill[order[0]]),
        }
    )
    result["average_precision_lift"] = result["average_precision"] - prevalence

    for requested in top_k:
        k = min(int(requested), tokens)
        chosen = order[:k]
        hits = int(support[chosen].sum())
        chance = random_top_k_hit_probability(tokens, positives, k)
        result[f"top{requested}_tokens"] = k
        result[f"top{requested}_hit"] = float(hits > 0)
        result[f"top{requested}_hit_chance"] = chance
        result[f"top{requested}_hit_minus_chance"] = float(hits > 0) - chance
        result[f"top{requested}_precision"] = hits / k
        result[f"top{requested}_region_recall"] = hits / positives
        if region.entity_supports:
            result[f"entity_hit_fraction_at_{requested}"] = float(
                np.mean([np.any(entity[chosen]) for entity in region.entity_supports])
            )
        else:
            result[f"entity_hit_fraction_at_{requested}"] = None

    for percentage, label in ((0.01, "1pct"), (0.05, "5pct")):
        k = min(tokens, max(1, int(math.ceil(tokens * percentage))))
        chosen = order[:k]
        hits = int(support[chosen].sum())
        result[f"top_{label}_tokens"] = k
        result[f"top_{label}_precision"] = hits / k
        result[f"top_{label}_region_recall"] = hits / positives
        result[f"top_{label}_hit"] = float(hits > 0)

    positive = np.clip(evidence, 0.0, None)
    positive_total = float(positive.sum())
    positive_mass = _safe_ratio(float(positive[support].sum()), positive_total)
    result["positive_contribution_mass"] = positive_mass
    result["positive_contribution_mass_excess"] = (
        None if positive_mass is None else positive_mass - prevalence
    )
    result["top_positive_contribution_hit"] = (
        float(support[int(np.argmax(evidence))]) if float(evidence.max()) > 0 else None
    )
    result["signed_contribution_in_region"] = float(evidence[support].sum())
    absolute_total = float(np.abs(evidence).sum())
    result["absolute_contribution_fraction"] = _safe_ratio(
        float(np.abs(evidence[support]).sum()), absolute_total
    )

    outside_mass = 1.0 - attention_mass
    full_logit = float(evidence.sum())
    deleted = _safe_ratio(float(evidence[~support].sum()), outside_mass)
    region_only = _safe_ratio(float(evidence[support].sum()), attention_mass)
    result["deletion_delta_logit"] = None if deleted is None else full_logit - deleted
    result["region_only_minus_full_logit"] = (
        None if region_only is None else region_only - full_logit
    )

    if alternative_attention is None:
        result["alternative_class_attention_mass"] = None
        result["class_specific_attention_mass_delta"] = None
    else:
        alternative = np.asarray(alternative_attention, dtype=np.float64)
        if alternative.ndim == 1:
            alternative = alternative[:, None]
        if alternative.ndim != 2 or alternative.shape[0] != tokens:
            raise ValueError("alternative attention must be (tokens, classes)")
        if alternative.shape[1] == 0:
            baseline = None
        else:
            sums = alternative.sum(axis=0)
            if np.any(alternative < 0) or not np.allclose(sums, 1.0, atol=2e-5):
                raise ValueError("alternative attention columns must be unit-sum")
            baseline = float(alternative[support].sum(axis=0).mean())
        result["alternative_class_attention_mass"] = baseline
        result["class_specific_attention_mass_delta"] = (
            None if baseline is None else attention_mass - baseline
        )
    return result


def pathology_reference_metrics(
    attention: np.ndarray,
    contribution: np.ndarray,
    pathology: TokenRegion,
    reference: TokenRegion,
) -> dict[str, Any]:
    """Contrast pathology tokens with the remainder of their reference region.

    The comparison domain is the union of pathology and reference-organ tokens;
    the context is the reference support after removing pathology tokens. This
    retains pathology tokens outside a majority-token organ map while reporting
    that mismatch explicitly. Conditional metrics must be read together with
    ``domain_attention_mass``.
    """
    weight = np.asarray(attention, dtype=np.float64)
    evidence = np.asarray(contribution, dtype=np.float64)
    if weight.ndim != 1 or evidence.shape != weight.shape or weight.size == 0:
        raise ValueError("attention and contribution must be matching vectors")
    if not np.isfinite(weight).all() or not np.isfinite(evidence).all():
        raise ValueError("attention/contribution contains non-finite values")
    if np.any(weight < 0) or not np.isclose(weight.sum(), 1.0, atol=2e-5):
        raise ValueError("attention must be a non-negative unit-sum distribution")
    pathology.validate(weight.size)
    reference.validate(weight.size)
    lesion = pathology.support
    organ = reference.support
    context = organ & ~lesion
    domain = lesion | organ
    lesion_count = int(lesion.sum())
    context_count = int(context.sum())
    domain_count = int(domain.sum())
    lesion_inside = int((lesion & organ).sum())
    lesion_fraction = lesion_count / domain_count if domain_count else None
    result: dict[str, Any] = {
        "evaluable": bool(lesion_count and context_count),
        "pathology_token_count": lesion_count,
        "reference_token_count": int(organ.sum()),
        "reference_context_token_count": context_count,
        "domain_token_count": domain_count,
        "pathology_token_share_of_domain": lesion_fraction,
        "pathology_tokens_inside_reference_fraction": (
            lesion_inside / lesion_count if lesion_count else None
        ),
    }
    names = (
        "pathology_token_share_of_domain",
        "pathology_tokens_inside_reference_fraction",
        "domain_attention_mass",
        "pathology_attention_mass",
        "reference_context_attention_mass",
        "pathology_attention_share_of_domain",
        "pathology_attention_share_excess",
        "pathology_average_precision_within_domain",
        "pathology_average_precision_within_domain_lift",
        "pathology_top1_hit_within_domain",
        "pathology_top1_hit_within_domain_chance",
        "pathology_top1_hit_within_domain_minus_chance",
        "pathology_positive_contribution_share_of_domain",
        "pathology_positive_contribution_share_excess",
        "pathology_to_context_attention_density_ratio",
        "pathology_to_context_attention_density_log2_ratio",
    )
    if not result["evaluable"]:
        result.update({name: None for name in names})
        return result

    domain_mass = float(weight[domain].sum())
    lesion_mass = float(weight[lesion].sum())
    context_mass = float(weight[context].sum())
    lesion_share = _safe_ratio(lesion_mass, domain_mass)
    average_precision = _average_precision(lesion[domain], weight[domain])
    domain_rows = np.flatnonzero(domain)
    top_row = domain_rows[int(np.argmax(weight[domain]))]
    density_ratio = _safe_ratio(
        lesion_mass / lesion_count,
        context_mass / context_count,
    )
    positive = np.clip(evidence, 0.0, None)
    positive_share = _safe_ratio(
        float(positive[lesion].sum()),
        float(positive[domain].sum()),
    )
    result.update(
        {
            "domain_attention_mass": domain_mass,
            "pathology_attention_mass": lesion_mass,
            "reference_context_attention_mass": context_mass,
            "pathology_attention_share_of_domain": lesion_share,
            "pathology_attention_share_excess": (
                None if lesion_share is None else lesion_share - lesion_fraction
            ),
            "pathology_average_precision_within_domain": average_precision,
            "pathology_average_precision_within_domain_lift": (
                average_precision - lesion_fraction
            ),
            "pathology_top1_hit_within_domain": float(lesion[top_row]),
            "pathology_top1_hit_within_domain_chance": lesion_fraction,
            "pathology_top1_hit_within_domain_minus_chance": (
                float(lesion[top_row]) - lesion_fraction
            ),
            "pathology_positive_contribution_share_of_domain": positive_share,
            "pathology_positive_contribution_share_excess": (
                None if positive_share is None else positive_share - lesion_fraction
            ),
            "pathology_to_context_attention_density_ratio": density_ratio,
            "pathology_to_context_attention_density_log2_ratio": (
                None
                if density_ratio is None or density_ratio <= 0
                else float(np.log2(density_ratio))
            ),
        }
    )
    return result


def stable_seed(value: str, seed: int = 20260803) -> int:
    payload = hashlib.sha256(f"{seed}\0{value}".encode()).digest()[:8]
    return int.from_bytes(payload, "little")


def grouped_bootstrap_means(
    values: Mapping[str, Sequence[float | None]],
    groups: Sequence[str],
    *,
    replicates: int = 1000,
    seed: int = 20260803,
    draw_block: int = 64,
) -> dict[str, dict[str, Any]]:
    """Joint means and intervals from one shared group-cluster bootstrap.

    Resampling all metrics together is statistically preferable for comparisons
    and avoids repeating the same expensive patient draws for every metric.
    Group sums/counts make a multinomial draw exactly equivalent to concatenating
    the rows of sampled groups, while using bounded temporary memory.
    """
    names = tuple(values)
    group = np.asarray(groups).astype(str)
    if not names:
        return {}
    columns = []
    for name in names:
        column = np.asarray(
            [np.nan if value is None else float(value) for value in values[name]],
            dtype=np.float64,
        )
        if column.shape != group.shape:
            raise ValueError("bootstrap metric and group lengths differ")
        columns.append(column)
    matrix = np.stack(columns, axis=1)
    keep = np.isfinite(matrix).any(axis=1)
    matrix, group = matrix[keep], group[keep]
    if not len(group):
        return {
            name: {"mean": None, "ci95": [None, None], "n": 0, "groups": 0}
            for name in names
        }

    unique, inverse = np.unique(group, return_inverse=True)
    group_sums = np.zeros((len(unique), len(names)), dtype=np.float64)
    group_counts = np.zeros((len(unique), len(names)), dtype=np.float64)
    for column in range(len(names)):
        finite = np.isfinite(matrix[:, column])
        np.add.at(group_sums[:, column], inverse[finite], matrix[finite, column])
        np.add.at(group_counts[:, column], inverse[finite], 1.0)

    generator = np.random.default_rng(seed)
    sampled = np.full((replicates, len(names)), np.nan, dtype=np.float64)
    probability = np.full(len(unique), 1.0 / len(unique), dtype=np.float64)
    for start in range(0, replicates, draw_block):
        stop = min(start + draw_block, replicates)
        weights = generator.multinomial(
            len(unique), probability, size=stop - start
        ).astype(np.float64)
        numerator = weights @ group_sums
        denominator = weights @ group_counts
        sampled[start:stop] = np.divide(
            numerator,
            denominator,
            out=np.full_like(numerator, np.nan),
            where=denominator > 0,
        )

    result: dict[str, dict[str, Any]] = {}
    for column, name in enumerate(names):
        finite = np.isfinite(matrix[:, column])
        distribution = sampled[np.isfinite(sampled[:, column]), column]
        if not finite.any():
            result[name] = {"mean": None, "ci95": [None, None], "n": 0, "groups": 0}
            continue
        result[name] = {
            "mean": float(matrix[finite, column].mean()),
            "ci95": [
                float(value) for value in np.percentile(distribution, (2.5, 97.5))
            ],
            "n": int(finite.sum()),
            "groups": int(np.count_nonzero(group_counts[:, column])),
            "bootstrap_replicates": int(replicates),
            "bootstrap_valid_replicates": int(len(distribution)),
            "seed": int(seed),
        }
    return result


def grouped_bootstrap_mean(
    values: Sequence[float],
    groups: Sequence[str],
    *,
    replicates: int = 1000,
    seed: int = 20260803,
) -> dict[str, Any]:
    """Mean and percentile interval from a group-cluster bootstrap."""
    return grouped_bootstrap_means(
        {"value": values},
        groups,
        replicates=replicates,
        seed=seed,
    )["value"]


def summarize_localization_records(
    records: Sequence[Mapping[str, Any]],
    *,
    bootstrap_replicates: int = 1000,
    seed: int = 20260803,
) -> dict[str, Any]:
    """Produce per-class lesion/organ summaries from compact metric records."""
    rows = list(records)
    result: dict[str, Any] = {"regions": {}}
    for region in ("lesion", "organ"):
        local = [row for row in rows if bool(row.get(f"{region}_region_available"))]
        if not local:
            continue
        strata: dict[str, list[Mapping[str, Any]]] = {}
        if region == "lesion":
            strata["annotated_positive"] = [
                row for row in local if row.get("target_value") == 1
            ]
            for scope in sorted({str(row.get("annotation_scope")) for row in local}):
                if scope and scope != "None":
                    strata[f"annotated_positive/{scope}"] = [
                        row
                        for row in local
                        if row.get("target_value") == 1
                        and str(row.get("annotation_scope")) == scope
                    ]
            strata["annotated_positive/predicted_positive"] = [
                row
                for row in local
                if row.get("target_value") == 1
                and row.get("predicted_positive") is True
            ]
            strata["annotated_positive/predicted_negative"] = [
                row
                for row in local
                if row.get("target_value") == 1
                and row.get("predicted_positive") is False
            ]
        else:
            strata["label_positive"] = [
                row for row in local if row.get("target_value") == 1
            ]
            strata["label_negative"] = [
                row for row in local if row.get("target_value") == 0
            ]
            strata["predicted_positive"] = [
                row for row in local if row.get("predicted_positive") is True
            ]
            strata["predicted_negative"] = [
                row for row in local if row.get("predicted_positive") is False
            ]
            for target_name, target_value in (
                ("label_positive", 1),
                ("label_negative", 0),
            ):
                strata[f"{target_name}/predicted_positive"] = [
                    row
                    for row in local
                    if row.get("target_value") == target_value
                    and row.get("predicted_positive") is True
                ]
                strata[f"{target_name}/predicted_negative"] = [
                    row
                    for row in local
                    if row.get("target_value") == target_value
                    and row.get("predicted_positive") is False
                ]
        region_report: dict[str, Any] = {}
        for stratum, subset in strata.items():
            by_class: dict[str, Any] = {}
            for class_name in sorted({str(row["class_name"]) for row in subset}):
                selected = [
                    row for row in subset if str(row["class_name"]) == class_name
                ]
                metric_values: dict[str, list[Any]] = {}
                for metric in SUMMARY_METRICS:
                    key = f"{region}_{metric}"
                    values = [row.get(key) for row in selected]
                    if any(
                        value is not None and np.isfinite(value) for value in values
                    ):
                        metric_values[metric] = values
                metrics = (
                    grouped_bootstrap_means(
                        metric_values,
                        [str(row["group_id"]) for row in selected],
                        replicates=bootstrap_replicates,
                        seed=stable_seed(f"{region}:{stratum}:{class_name}", seed),
                    )
                    if metric_values
                    else {}
                )
                by_class[class_name] = {
                    "records": len(selected),
                    "groups": len({str(row["group_id"]) for row in selected}),
                    "metrics": metrics,
                }
            region_report[stratum] = {
                "records": len(subset),
                "groups": len({str(row["group_id"]) for row in subset}),
                "by_class": by_class,
            }
        result["regions"][region] = region_report
    return result


def macro_average_precision(labels: np.ndarray, scores: np.ndarray) -> float:
    """Validation-only macro AP over columns with both observed classes."""
    truth = np.asarray(labels, dtype=np.float64)
    value = np.asarray(scores, dtype=np.float64)
    if truth.shape != value.shape or truth.ndim != 2:
        raise ValueError("labels and scores must have the same two-dimensional shape")
    metrics = []
    for column in range(truth.shape[1]):
        known = np.isfinite(truth[:, column]) & np.isfinite(value[:, column])
        target = truth[known, column]
        if np.unique(target).size == 2:
            metrics.append(_average_precision(target == 1, value[known, column]))
    if not metrics:
        raise ValueError("no validation label has both classes")
    return float(np.mean(metrics))


def f1_thresholds(labels: np.ndarray, scores: np.ndarray) -> np.ndarray:
    """Choose per-class logit thresholds on validation data only."""
    truth = np.asarray(labels, dtype=np.float64)
    value = np.asarray(scores, dtype=np.float64)
    if truth.shape != value.shape or truth.ndim != 2:
        raise ValueError("labels and scores must have matching matrix shapes")
    result = np.zeros(truth.shape[1], dtype=np.float64)
    for column in range(truth.shape[1]):
        known = np.isfinite(truth[:, column]) & np.isfinite(value[:, column])
        y = truth[known, column] == 1
        score = value[known, column]
        if not len(score) or np.unique(y).size < 2:
            continue
        candidates = np.r_[np.inf, np.unique(score)[::-1]]
        best = (-1.0, float("inf"), 0.0)
        for threshold in candidates:
            predicted = score >= threshold
            tp = int(np.sum(predicted & y))
            fp = int(np.sum(predicted & ~y))
            fn = int(np.sum(~predicted & y))
            denominator = 2 * tp + fp + fn
            f1 = 0.0 if denominator == 0 else 2 * tp / denominator
            # Prefer the larger threshold on ties, a deterministic conservative
            # choice that cannot increase false positives.
            candidate = (f1, float(threshold), float(threshold))
            if candidate[:2] > best[:2]:
                best = candidate
        result[column] = best[2]
    return result
