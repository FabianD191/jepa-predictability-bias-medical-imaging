"""Stable CSV exports for individually reusable evaluation metrics."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any, Iterable, Mapping

FIELDS = (
    "run",
    "checkpoint_sha256",
    "task",
    "protocol",
    "scoring_unit",
    "readout",
    "scope",
    "stratum",
    "name",
    "label",
    "category",
    "labels",
    "n",
    "positives",
    "negatives",
    "units",
    "evaluable_units",
    "evaluable",
    "bootstrap_usable",
    "prevalence",
    "prevalence_ci_low",
    "prevalence_ci_high",
    "random_auprc",
    "random_auprc_ci_low",
    "random_auprc_ci_high",
    "auroc",
    "auroc_ci_low",
    "auroc_ci_high",
    "auprc",
    "auprc_ci_low",
    "auprc_ci_high",
    "skill",
    "skill_ci_low",
    "skill_ci_high",
)


def _interval(value: Mapping[str, Any], key: str) -> tuple[Any, Any]:
    interval = value.get(f"{key}_95ci")
    return (None, None) if interval is None else tuple(interval)


def metric_row(
    context: Mapping[str, Any],
    readout: str,
    scope: str,
    name: str,
    value: Mapping[str, Any],
    *,
    stratum: str = "",
) -> dict[str, Any]:
    prevalence_key = "prevalence" if "prevalence" in value else "mean_prevalence"
    prevalence = value.get(prevalence_key)
    row = {
        **{key: context.get(key) for key in FIELDS[:5]},
        "readout": readout,
        "scope": scope,
        "stratum": stratum,
        "name": name,
        "label": name if scope == "label" else None,
        "category": name if scope == "stratum" else None,
        "labels": value.get("labels", 1 if scope == "label" else None),
        "n": value.get("n"),
        "positives": value.get("positives"),
        "negatives": value.get("negatives"),
        "units": value.get("units"),
        "evaluable_units": value.get("scans_evaluable"),
        "evaluable": value.get("evaluable"),
        "bootstrap_usable": value.get("bootstrap_usable"),
        "prevalence": prevalence,
        "random_auprc": value.get("random_auprc", prevalence),
        "auroc": value.get("auroc"),
        "auprc": value.get("auprc"),
        "skill": value.get("skill"),
    }
    for key in ("prevalence", "auroc", "auprc", "skill"):
        source = prevalence_key if key == "prevalence" else key
        row[f"{key}_ci_low"], row[f"{key}_ci_high"] = _interval(value, source)
    row["random_auprc_ci_low"] = row["prevalence_ci_low"]
    row["random_auprc_ci_high"] = row["prevalence_ci_high"]
    return row


def rows_from_metrics(
    context: Mapping[str, Any], readout: str, metrics: Mapping[str, Any]
) -> list[dict[str, Any]]:
    rows = [metric_row(context, readout, "macro", "macro", metrics["macro"])]
    rows.extend(
        metric_row(context, readout, "label", name, value)
        for name, value in metrics["per_label"].items()
    )
    for stratum, groups in metrics["strata"].items():
        rows.extend(
            metric_row(
                context,
                readout,
                "stratum",
                group,
                value,
                stratum=stratum,
            )
            for group, value in groups.items()
        )
    return rows


def rows_from_stratified(
    context: Mapping[str, Any],
    readout: str,
    stratified: Mapping[str, Any],
) -> list[dict[str, Any]]:
    rows = []
    for label, axes in stratified.items():
        for axis, report in axes.items():
            for category, value in report["categories"].items():
                row = metric_row(
                    context,
                    readout,
                    "positive_subgroup",
                    f"{label}:{category}",
                    value,
                    stratum=axis,
                )
                row["label"] = label
                row["category"] = category
                rows.append(row)
    return rows


CONTINUOUS_FIELDS = (
    "run",
    "checkpoint_sha256",
    "task",
    "protocol",
    "scoring_unit",
    "readout",
    "label",
    "variable",
    "transform",
    "positives",
    "minimum_positives",
    "evaluable",
    "scans_evaluable",
    "observations",
    "value_min",
    "value_median",
    "value_max",
    "spearman_rho",
    "spearman_rho_ci_low",
    "spearman_rho_ci_high",
    "bootstrap_usable",
)


def write_continuous_table(
    path: Path | str,
    context: Mapping[str, Any],
    readout: str,
    dependencies: Mapping[str, Mapping[str, Mapping[str, Any]]],
) -> Path:
    rows = []
    for label, variables in dependencies.items():
        for variable, value in variables.items():
            interval = value.get("spearman_rho_95ci") or (None, None)
            rows.append(
                {
                    **{key: context.get(key) for key in CONTINUOUS_FIELDS[:5]},
                    "readout": readout,
                    "label": label,
                    "variable": variable,
                    **{key: value.get(key) for key in CONTINUOUS_FIELDS[8:]},
                    "spearman_rho_ci_low": interval[0],
                    "spearman_rho_ci_high": interval[1],
                }
            )
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CONTINUOUS_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    return path


def write_metric_table(path: Path | str, rows: Iterable[Mapping[str, Any]]) -> Path:
    path = Path(path)
    materialized = list(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(materialized)
    return path
