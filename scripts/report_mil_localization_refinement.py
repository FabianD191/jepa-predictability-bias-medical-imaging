#!/usr/bin/env python3
"""Export manuscript localization summaries from fitted MIL readouts."""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pyarrow.parquet as pq
from ctjepa.evaluation.mil_localization import stable_seed
from ctjepa.evaluation.spatial_foundation import from_array_bytes
from scipy.stats import rankdata

from scripts.run_mil_localization import DEFAULT_OUTPUT

PATCH_ZYX = np.asarray((16, 24, 24), dtype=np.int64)
CLASS_ORDER = (
    ("rex", "2a"),
    ("rex", "2b"),
    ("rex", "2c"),
    ("rex", "2d"),
    ("atlas", "liver_lesion"),
    ("atlas", "pancreatic_lesion"),
    ("atlas", "kidney_lesion"),
    ("atlas", "colon_lesion"),
)
CONTRAST_CLASSES = {
    ("rex", "2d"),
    ("atlas", "liver_lesion"),
    ("atlas", "pancreatic_lesion"),
    ("atlas", "kidney_lesion"),
    ("atlas", "colon_lesion"),
}
DISPLAY = {
    ("rex", "2a"): "ReX 2a scarring/fibrosis",
    ("rex", "2b"): "ReX 2b atelectasis/consolidation",
    ("rex", "2c"): "ReX 2c ground-glass opacity",
    ("rex", "2d"): "ReX 2d nodules/masses",
    ("atlas", "liver_lesion"): "Atlas liver lesion",
    ("atlas", "pancreatic_lesion"): "Atlas pancreatic lesion",
    ("atlas", "kidney_lesion"): "Atlas kidney lesion",
    ("atlas", "colon_lesion"): "Atlas colon lesion",
}
CONTRAST_ORDER = ("<0.5", "0.5-1", "1-2", ">=2")


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if isinstance(value, Path):
        return str(value)
    return value


def _atomic_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.partial")
    temporary.write_text(text)
    temporary.replace(path)


def _atomic_json(path: Path, value: Any) -> None:
    _atomic_text(
        path,
        json.dumps(_jsonable(value), indent=2, sort_keys=True, allow_nan=False) + "\n",
    )


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    if not rows:
        raise ValueError("cannot write an empty CSV")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.partial")
    fieldnames = list(dict.fromkeys(key for row in rows for key in row))
    with temporary.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def _five(values: Sequence[float], scale: float = 1.0) -> list[float] | None:
    local = np.asarray(values, dtype=np.float64)
    local = local[np.isfinite(local)]
    if not len(local):
        return None
    return [
        float(value / scale) for value in np.quantile(local, (0, 0.25, 0.5, 0.75, 1))
    ]


def _fmt_number(value: float | None, digits: int = 3) -> str:
    return "—" if value is None else f"{float(value):.{digits}f}"


def _fmt_interval(value: Mapping[str, Any] | None, digits: int = 3) -> str:
    if not value or value.get("mean") is None:
        return "—"
    mean = float(value["mean"])
    interval = value.get("ci95")
    if not interval or interval[0] is None:
        return f"{mean:.{digits}f}"
    return f"{mean:.{digits}f} [{interval[0]:.{digits}f}, {interval[1]:.{digits}f}]"


def _fmt_rho(value: Mapping[str, Any] | None, *, classification: bool = False) -> str:
    if not value or not value.get("evaluable", True):
        return "—"
    key = "spearman_rho" if classification else "spearman"
    ci_key = "spearman_rho_95ci" if classification else "spearman_95ci"
    point = value.get(key)
    interval = value.get(ci_key)
    if point is None:
        return "—"
    if interval is None:
        return f"{point:.3f}"
    return f"{point:.3f} [{interval[0]:.3f}, {interval[1]:.3f}]"


def _fmt_five(values: Sequence[float] | None, digits: int = 2) -> str:
    if values is None:
        return "—"
    return "/".join(f"{float(value):.{digits}f}" for value in values)


def _partial_rank(first: np.ndarray, second: np.ndarray, control: np.ndarray) -> float:
    matrix = np.column_stack(
        [
            rankdata(np.asarray(value, dtype=np.float64))
            for value in (first, second, control)
        ]
    )
    scales = matrix.std(axis=0)
    if np.any(scales <= 0):
        return float("nan")
    matrix = (matrix - matrix.mean(axis=0)) / scales
    design = np.column_stack([np.ones(len(matrix)), matrix[:, 2]])
    left = matrix[:, 0] - design @ np.linalg.lstsq(design, matrix[:, 0], rcond=None)[0]
    right = matrix[:, 1] - design @ np.linalg.lstsq(design, matrix[:, 1], rcond=None)[0]
    return float(np.corrcoef(left, right)[0, 1])


def _grouped_partial_rank(
    first: Sequence[float],
    second: Sequence[float],
    control: Sequence[float],
    groups: Sequence[str],
    *,
    replicates: int,
    seed: int,
) -> dict[str, Any]:
    first = np.asarray(first, dtype=np.float64)
    second = np.asarray(second, dtype=np.float64)
    control = np.asarray(control, dtype=np.float64)
    groups = np.asarray(groups).astype(str)
    if not (first.shape == second.shape == control.shape == groups.shape):
        raise ValueError("partial-rank inputs differ")
    keep = np.isfinite(first) & np.isfinite(second) & np.isfinite(control)
    first, second, control, groups = (
        value[keep] for value in (first, second, control, groups)
    )
    if len(first) < 20:
        return {"evaluable": False, "n": int(len(first)), "reason": "fewer than 20"}
    point = _partial_rank(first, second, control)
    unique = np.unique(groups)
    locations = {group: np.flatnonzero(groups == group) for group in unique}
    generator = np.random.default_rng(seed)
    samples = []
    for _ in range(replicates):
        drawn = generator.choice(unique, size=len(unique), replace=True)
        indices = np.concatenate([locations[group] for group in drawn])
        value = _partial_rank(first[indices], second[indices], control[indices])
        if np.isfinite(value):
            samples.append(value)
    required = max(20, replicates // 2)
    return {
        "evaluable": bool(np.isfinite(point) and len(samples) >= required),
        "partial_spearman": point if np.isfinite(point) else None,
        "partial_spearman_95ci": (
            [float(value) for value in np.percentile(samples, (2.5, 97.5))]
            if len(samples) >= required
            else None
        ),
        "n": int(len(first)),
        "groups": int(len(unique)),
        "bootstrap_replicates": int(replicates),
        "bootstrap_usable": int(len(samples)),
    }


def _fmt_partial(value: Mapping[str, Any] | None) -> str:
    if not value or not value.get("evaluable"):
        return "—"
    point = value["partial_spearman"]
    interval = value["partial_spearman_95ci"]
    return f"{point:.3f} [{interval[0]:.3f}, {interval[1]:.3f}]"


def _category_bins(axis: Mapping[str, Any], order: Sequence[str], value: str) -> str:
    cells = []
    for name in order:
        entry = axis["categories"].get(name, {})
        count = int(entry.get("positives", 0))
        metric = entry.get(value)
        cells.append(f"{_fmt_number(metric)} (n={count})")
    return " / ".join(cells)


def _load(output_root: Path):
    reports = {}
    records = {}
    for dataset in ("rex", "atlas"):
        reports[dataset] = json.loads(
            (output_root / dataset / "refinement-report.json").read_text()
        )
        records[dataset] = pq.read_table(
            output_root / dataset / "refinement-records.parquet"
        ).to_pylist()
    return reports, records


def _table_one(reports: Mapping[str, Any]) -> tuple[list[dict[str, Any]], list[str]]:
    csv_rows = []
    markdown = []
    header = (
        "| Class | N+ / test | Prev | AUROC | AUPRC | Skill | "
        "Global pathology attention excess | Domain attention | Pathology token share | "
        "Pathology attention share | Share excess | Within-domain AP lift | "
        "Top-1 minus chance | Positive-contribution excess | log2 density ratio |"
    )
    markdown.extend(
        [
            header,
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for dataset, class_name in CLASS_ORDER:
        report = reports[dataset]
        classification = report["classification"]["per_label"][class_name]
        metrics = report["localization"]["overall"][class_name]
        keys = {
            "global": "lesion_attention_mass_excess",
            "domain": "pathref_domain_attention_mass",
            "token": "pathref_pathology_token_share_of_domain",
            "attention": "pathref_pathology_attention_share_of_domain",
            "excess": "pathref_pathology_attention_share_excess",
            "ap": "pathref_pathology_average_precision_within_domain_lift",
            "top1": "pathref_pathology_top1_hit_within_domain_minus_chance",
            "contribution": "pathref_pathology_positive_contribution_share_excess",
            "density": "pathref_pathology_to_context_attention_density_log2_ratio",
        }
        values = {name: metrics.get(key) for name, key in keys.items()}
        n_eval = values["excess"]["n"] if values["excess"] else 0
        csv_rows.append(
            {
                "dataset": dataset,
                "class_name": class_name,
                "display_name": DISPLAY[(dataset, class_name)],
                "test_scans": classification["n"],
                "positive_scans": classification["positive"],
                "pathology_reference_evaluable": n_eval,
                "prevalence": classification["prevalence"],
                "auroc": classification["auroc"],
                "auprc": classification["auprc"],
                "skill": classification["skill"],
                **{
                    f"{name}_mean": value["mean"] if value else None
                    for name, value in values.items()
                },
                **{
                    f"{name}_ci95": json.dumps(value["ci95"]) if value else ""
                    for name, value in values.items()
                },
            }
        )
        cells = [
            DISPLAY[(dataset, class_name)],
            f"{classification['positive']} / {classification['n']}<br>eval={n_eval}",
            f"{classification['prevalence']:.3f}",
            f"{classification['auroc']:.3f}",
            f"{classification['auprc']:.3f}",
            f"{classification['skill']:.3f}",
            _fmt_interval(values["global"]),
            _fmt_interval(values["domain"]),
            _fmt_interval(values["token"]),
            _fmt_interval(values["attention"]),
            _fmt_interval(values["excess"]),
            _fmt_interval(values["ap"]),
            _fmt_interval(values["top1"]),
            _fmt_interval(values["contribution"]),
            _fmt_interval(values["density"]),
        ]
        markdown.append("| " + " | ".join(cells) + " |")
    return csv_rows, markdown


def _table_size(
    reports: Mapping[str, Any], records: Mapping[str, Sequence[Mapping[str, Any]]]
) -> tuple[list[dict[str, Any]], list[str]]:
    csv_rows = []
    markdown = [
        "| Class | N volume | Volume cm³ min/Q1/med/Q3/max | Largest diameter mm min/Q1/med/Q3/max | Volume quartile edges cm³ | Skill Q1/Q2/Q3/Q4 | Score~volume rho | Global pathology attention~volume rho | Pathology-share excess~volume rho | Domain attention~volume rho |",
        "|---|---:|---|---|---|---|---|---|---|---|",
    ]
    for dataset, class_name in CLASS_ORDER:
        local = [
            row
            for row in records[dataset]
            if row["class_name"] == class_name
            and row.get("pathology_volume_mm3") is not None
        ]
        volumes = [float(row["pathology_volume_mm3"]) for row in local]
        diameters = [
            float(row["largest_entity_diameter_mm"])
            for row in local
            if row.get("largest_entity_diameter_mm") is not None
        ]
        report = reports[dataset]
        definition = report["bin_definitions"][class_name]["volume_quartile"]
        edges = [float(value) / 1000.0 for value in definition["edges_mm3"]]
        axis = report["classification_stratified"][class_name]["volume_quartile"]
        order = sorted(axis["categories"], key=lambda value: int(value[1]))
        score_dependency = report["classification_continuous_dependencies"][class_name][
            "pathology_volume_mm3"
        ]
        continuous = report["localization"]["continuous"][class_name][
            "pathology_volume_mm3"
        ]
        outcome_keys = {
            "global": "lesion_attention_mass_excess",
            "share": "pathref_pathology_attention_share_excess",
            "domain": "pathref_domain_attention_mass",
        }
        csv_row = {
            "dataset": dataset,
            "class_name": class_name,
            "display_name": DISPLAY[(dataset, class_name)],
            "volume_n": len(volumes),
            "volume_cm3_five_number": json.dumps(_five(volumes, 1000.0)),
            "largest_diameter_mm_five_number": json.dumps(_five(diameters)),
            "volume_quartile_edges_cm3": json.dumps(edges),
            "volume_bin_counts": json.dumps(
                [axis["categories"][name]["positives"] for name in order]
            ),
            "volume_bin_skill": json.dumps(
                [axis["categories"][name].get("skill") for name in order]
            ),
            "score_volume_spearman": score_dependency.get("spearman_rho"),
            "score_volume_spearman_ci95": json.dumps(
                score_dependency.get("spearman_rho_95ci")
            ),
        }
        for name, key in outcome_keys.items():
            value = continuous.get(key, {})
            csv_row[f"{name}_volume_spearman"] = value.get("spearman")
            csv_row[f"{name}_volume_spearman_ci95"] = json.dumps(
                value.get("spearman_95ci")
            )
        csv_rows.append(csv_row)
        markdown.append(
            "| "
            + " | ".join(
                (
                    DISPLAY[(dataset, class_name)],
                    str(len(volumes)),
                    _fmt_five(_five(volumes, 1000.0)),
                    _fmt_five(_five(diameters), 1),
                    "/".join(f"{value:.3g}" for value in edges),
                    _category_bins(axis, order, "skill"),
                    _fmt_rho(score_dependency, classification=True),
                    _fmt_rho(continuous.get(outcome_keys["global"])),
                    _fmt_rho(continuous.get(outcome_keys["share"])),
                    _fmt_rho(continuous.get(outcome_keys["domain"])),
                )
            )
            + " |"
        )
    return csv_rows, markdown


def _table_contrast(
    reports: Mapping[str, Any],
    records: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    bootstrap: int,
    seed: int,
) -> tuple[list[dict[str, Any]], list[str], dict[str, Any]]:
    csv_rows = []
    supplemental = {}
    markdown = [
        r"| Class | N contrast | Abs standardized min/Q1/med/Q3/max | Abs HU min/Q1/med/Q3/max | Signed standardized Q1/med/Q3 | N bins <0.5/0.5–1/1–2/≥2 | Skill bins | Volume~abs-contrast rho | Score~contrast rho | Score~contrast \| volume | Score~volume \| contrast | Global pathology attention~contrast rho | Global attention~contrast \| volume | Global attention~volume \| contrast | Pathology-share excess~contrast rho | Share excess~contrast \| volume | Domain attention~contrast rho | Domain attention~contrast \| volume |",
        "|---|---:|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for dataset, class_name in CLASS_ORDER:
        if (dataset, class_name) not in CONTRAST_CLASSES:
            csv_rows.append(
                {
                    "dataset": dataset,
                    "class_name": class_name,
                    "display_name": DISPLAY[(dataset, class_name)],
                    "contrast_scope": False,
                }
            )
            markdown.append(
                f"| {DISPLAY[(dataset, class_name)]} | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — |"
            )
            continue
        local = [
            row
            for row in records[dataset]
            if row["class_name"] == class_name
            and row.get("pathology_volume_mm3") is not None
            and row.get("local_3to6mm_absolute_robust_standardized_delta_hu")
            is not None
        ]
        volume = np.log1p([float(row["pathology_volume_mm3"]) for row in local])
        absolute = np.asarray(
            [
                row["local_3to6mm_absolute_robust_standardized_delta_hu"]
                for row in local
            ],
            dtype=np.float64,
        )
        raw_absolute = np.asarray(
            [row["local_3to6mm_absolute_delta_hu_median"] for row in local],
            dtype=np.float64,
        )
        signed = np.asarray(
            [row["local_3to6mm_robust_standardized_delta_hu"] for row in local],
            dtype=np.float64,
        )
        groups = [str(row["group_id"]) for row in local]
        report = reports[dataset]
        axis = report["classification_stratified"][class_name][
            "absolute_standardized_local_contrast_bin"
        ]
        score_dependency = report["classification_continuous_dependencies"][class_name][
            "local_3to6mm_absolute_robust_standardized_delta_hu"
        ]
        continuous = report["localization"]["continuous"][class_name][
            "local_3to6mm_absolute_robust_standardized_delta_hu"
        ]
        from ctjepa.evaluation.multivariable import grouped_spearman

        if len(local) >= 20:
            volume_contrast = grouped_spearman(
                volume,
                absolute,
                groups,
                bootstrap_replicates=bootstrap,
                seed=stable_seed(f"volume-contrast:{dataset}:{class_name}", seed),
            )
        else:
            volume_contrast = {"evaluable": False, "n": len(local)}
        outcomes = {
            "score": "score_logit",
            "global": "lesion_attention_mass_excess",
            "share": "pathref_pathology_attention_share_excess",
            "domain": "pathref_domain_attention_mass",
        }
        partial = {}
        partial_volume = {}
        for name, key in outcomes.items():
            selected = [row for row in local if row.get(key) is not None]
            outcome = [float(row[key]) for row in selected]
            local_contrast = [
                float(row["local_3to6mm_absolute_robust_standardized_delta_hu"])
                for row in selected
            ]
            local_volume = [
                np.log1p(float(row["pathology_volume_mm3"])) for row in selected
            ]
            local_groups = [str(row["group_id"]) for row in selected]
            partial[name] = _grouped_partial_rank(
                outcome,
                local_contrast,
                local_volume,
                local_groups,
                replicates=bootstrap,
                seed=stable_seed(f"partial:{dataset}:{class_name}:{name}", seed),
            )
            partial_volume[name] = _grouped_partial_rank(
                outcome,
                local_volume,
                local_contrast,
                local_groups,
                replicates=bootstrap,
                seed=stable_seed(f"partial-volume:{dataset}:{class_name}:{name}", seed),
            )
        supplemental[f"{dataset}/{class_name}"] = {
            "volume_absolute_standardized_contrast": volume_contrast,
            "contrast_adjusted_for_volume": partial,
            "volume_adjusted_for_contrast": partial_volume,
        }
        bin_counts = [axis["categories"][name]["positives"] for name in CONTRAST_ORDER]
        bin_skills = [axis["categories"][name].get("skill") for name in CONTRAST_ORDER]
        global_dependency = continuous.get("lesion_attention_mass_excess")
        share_dependency = continuous.get("pathref_pathology_attention_share_excess")
        domain_dependency = continuous.get("pathref_domain_attention_mass")
        row = {
            "dataset": dataset,
            "class_name": class_name,
            "display_name": DISPLAY[(dataset, class_name)],
            "contrast_scope": True,
            "contrast_n": len(local),
            "absolute_standardized_five_number": json.dumps(_five(absolute)),
            "absolute_hu_five_number": json.dumps(_five(raw_absolute)),
            "signed_standardized_five_number": json.dumps(_five(signed)),
            "contrast_bin_counts": json.dumps(bin_counts),
            "contrast_bin_skill": json.dumps(bin_skills),
            "volume_contrast_spearman": volume_contrast.get("spearman"),
            "volume_contrast_spearman_ci95": json.dumps(
                volume_contrast.get("spearman_95ci")
            ),
            "score_contrast_spearman": score_dependency.get("spearman_rho"),
            "score_contrast_spearman_ci95": json.dumps(
                score_dependency.get("spearman_rho_95ci")
            ),
            "score_contrast_partial_volume": partial["score"].get("partial_spearman"),
            "score_contrast_partial_volume_ci95": json.dumps(
                partial["score"].get("partial_spearman_95ci")
            ),
            "score_volume_partial_contrast": partial_volume["score"].get(
                "partial_spearman"
            ),
            "score_volume_partial_contrast_ci95": json.dumps(
                partial_volume["score"].get("partial_spearman_95ci")
            ),
            "global_contrast_spearman": (global_dependency or {}).get("spearman"),
            "global_contrast_partial_volume": partial["global"].get("partial_spearman"),
            "global_contrast_partial_volume_ci95": json.dumps(
                partial["global"].get("partial_spearman_95ci")
            ),
            "global_volume_partial_contrast": partial_volume["global"].get(
                "partial_spearman"
            ),
            "global_volume_partial_contrast_ci95": json.dumps(
                partial_volume["global"].get("partial_spearman_95ci")
            ),
            "share_contrast_spearman": (share_dependency or {}).get("spearman"),
            "share_contrast_partial_volume": partial["share"].get("partial_spearman"),
            "share_contrast_partial_volume_ci95": json.dumps(
                partial["share"].get("partial_spearman_95ci")
            ),
            "domain_contrast_spearman": (domain_dependency or {}).get("spearman"),
            "domain_contrast_partial_volume": partial["domain"].get("partial_spearman"),
            "domain_contrast_partial_volume_ci95": json.dumps(
                partial["domain"].get("partial_spearman_95ci")
            ),
        }
        csv_rows.append(row)
        volume_rho = (
            _fmt_rho(volume_contrast)
            if volume_contrast.get("spearman") is not None
            else "—"
        )
        signed_q = np.quantile(signed, (0.25, 0.5, 0.75)) if len(signed) else None
        markdown.append(
            "| "
            + " | ".join(
                (
                    DISPLAY[(dataset, class_name)],
                    str(len(local)),
                    _fmt_five(_five(absolute)),
                    _fmt_five(_five(raw_absolute), 1),
                    _fmt_five(signed_q, 2),
                    "/".join(str(value) for value in bin_counts),
                    " / ".join(
                        f"{_fmt_number(value)} (n={count})"
                        for value, count in zip(bin_skills, bin_counts)
                    ),
                    volume_rho,
                    _fmt_rho(score_dependency, classification=True),
                    _fmt_partial(partial["score"]),
                    _fmt_partial(partial_volume["score"]),
                    _fmt_rho(global_dependency),
                    _fmt_partial(partial["global"]),
                    _fmt_partial(partial_volume["global"]),
                    _fmt_rho(share_dependency),
                    _fmt_partial(partial["share"]),
                    _fmt_rho(domain_dependency),
                    _fmt_partial(partial["domain"]),
                )
            )
            + " |"
        )
    return csv_rows, markdown, supplemental


def _token_bounds(scan: Mapping[str, Any], tokens: int) -> np.ndarray:
    kept = from_array_bytes(scan["token_kept_flat_indices_i32"], "<i4")
    if len(kept) != tokens:
        raise RuntimeError("scan cache and attention token lengths differ")
    grid_shape = tuple(int(value) for value in scan["token_grid_shape_zyx"])
    start = np.asarray(scan["token_window_start_zyx"], dtype=np.int64)
    cells = np.stack(np.unravel_index(kept, grid_shape), axis=1)
    lower = start[None, :] + cells * PATCH_ZYX[None, :]
    upper = lower + PATCH_ZYX[None, :]
    return np.stack([lower, upper], axis=1)


def main():
    parser = argparse.ArgumentParser(description="Export localization summary tables")
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--asset-root", type=Path, default=DEFAULT_OUTPUT / "tables")
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=20260803)
    args = parser.parse_args()
    reports, records = _load(args.output_root)
    class_rows, table_one = _table_one(reports)
    size_rows, table_size = _table_size(reports, records)
    contrast_rows, table_contrast, supplemental = _table_contrast(
        reports, records, bootstrap=args.bootstrap, seed=args.seed
    )
    args.asset_root.mkdir(parents=True, exist_ok=True)
    for name, rows in [
        ("classes", class_rows),
        ("size", size_rows),
        ("contrast", contrast_rows),
    ]:
        _write_csv(args.asset_root / (name + ".csv"), rows)
    _atomic_json(args.asset_root / "size_contrast_dependencies.json", supplemental)
    (args.asset_root / "tables.md").write_text(
        "\n\n".join(
            "\n".join(table) for table in (table_one, table_size, table_contrast)
        )
        + "\n"
    )
    print(args.asset_root)


if __name__ == "__main__":
    main()
