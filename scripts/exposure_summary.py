#!/usr/bin/env python3
"""Assemble the six-family E3 exposure table with exact category target rates."""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
from ctjepa.evaluation.spatial_foundation import sha256_file

from scripts.target_exposure import CATEGORIES

INPUT = Path("data/replay/target_rates")
E3A = Path("results/evaluation/phase3/e3a/report.json")
OUTPUT = Path("results/evaluation/phase3_manuscript")
PARTS = {"atlas": 128, "rex": 64}
EXPECTED_SCANS = {"atlas": 1863, "rex": 950}
PROTOCOL = {"atlas": "exhaustive_segmentation", "rex": "partial_representative_max3"}


def _atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.partial")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def _atomic_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    temporary = path.with_name(f".{path.name}.{os.getpid()}.partial")
    with temporary.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]) if rows else ["empty"])
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def _load_rates(
    root: Path, dataset: str
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rows = []
    files = []
    for part in range(PARTS[dataset]):
        path = root / dataset / "parts" / f"part-{part:04d}.parquet"
        if not path.is_file():
            raise RuntimeError(f"missing category target-rate part {path}")
        parquet = pq.ParquetFile(path)
        metadata = json.loads(
            parquet.schema_arrow.metadata[b"ctjepa_phase3_manuscript_target_rates"]
        )
        if metadata.get("format") != "ctjepa-phase3-manuscript-target-rates-v1":
            raise RuntimeError(f"target-rate format mismatch in {path}")
        if metadata.get("dataset") != dataset or metadata.get("categories") != list(
            CATEGORIES[dataset]
        ):
            raise RuntimeError(f"target-rate scope mismatch in {path}")
        if metadata.get("replays_per_scan") != 1600:
            raise RuntimeError(f"target-rate replay count mismatch in {path}")
        rows.extend(pq.read_table(path).to_pylist())
        files.append(
            {
                "path": str(path),
                "bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            }
        )
    if len(rows) != EXPECTED_SCANS[dataset]:
        raise RuntimeError(f"{dataset} target-rate scan count changed: {len(rows)}")
    return rows, files


def _target_rate(
    rows: list[dict[str, Any]], category: str, protocol: str
) -> dict[str, Any]:
    local = [row for row in rows if row["annotation_scope"] == protocol]
    positives = sum(
        json.loads(row["positive_target_tokens_json"])[category] for row in local
    )
    targets = sum(row["total_target_tokens"] for row in local)
    retained = [
        row for row in local if json.loads(row["retained_entities_json"])[category] > 0
    ]
    retained_positive = sum(
        json.loads(row["positive_target_tokens_json"])[category] for row in retained
    )
    retained_targets = sum(row["total_target_tokens"] for row in retained)
    return {
        "protocol_scans": len(local),
        "positive_target_tokens": positives,
        "target_tokens": targets,
        "positive_targets_per_1000_target_tokens": 1000.0 * positives / targets,
        "positive_targets_per_scan_mask": positives
        / sum(row["replays"] for row in local),
        "retained_positive_scans": len(retained),
        "retained_scan_conditional_positive_targets_per_1000": (
            1000.0 * retained_positive / retained_targets if retained_targets else None
        ),
    }


def analyze(args: argparse.Namespace) -> None:
    e3a = json.loads(args.e3a_report.read_text())
    report = {
        "format": "ctjepa-phase3-manuscript-exposure-v1",
        "status": "passed",
        "scope": {key: list(value) for key, value in CATEGORIES.items()},
        "display_protocol": PROTOCOL,
        "state_probabilities": "conditional on retaining the pathology after the one frozen training-distribution spatial draw",
        "target_rate": "category-union annotated positive target tokens divided by all target tokens over every scan in the displayed protocol",
        "e3a_report_sha256": sha256_file(args.e3a_report),
        "datasets": {},
        "source_files": [],
    }
    flat = []
    for dataset in ("atlas", "rex"):
        rate_rows, files = _load_rates(args.input_root, dataset)
        report["source_files"].extend(files)
        source = e3a["datasets"][dataset]
        categories = {}
        for category in CATEGORIES[dataset]:
            protocol = PROTOCOL[dataset]
            matches = [
                row
                for row in source["summary"]
                if row["region_kind"] == "pathology"
                and row["category"] == category
                and row["annotation_scope"] == protocol
            ]
            if len(matches) != 1:
                raise RuntimeError(
                    f"expected one E3a summary for {dataset}/{category}/{protocol}"
                )
            exposure = matches[0]
            associations = source["phenotype_associations"][f"{category}__all"][
                "associations"
            ]
            size_hidden = associations["volume_mm3__p_fully_hidden"]
            size_distance = associations["volume_mm3__nearest_visible_mm_median"]
            rate = _target_rate(rate_rows, category, protocol)
            result = {
                "dataset": dataset,
                "category": category,
                "annotation_scope": protocol,
                "regions": exposure["regions"],
                "crop_retained_regions": exposure["crop_retained_regions"],
                "p_crop_excluded": exposure["p_crop_excluded"],
                "p_fully_visible_given_crop_retained": exposure[
                    "p_fully_visible_given_crop_retained"
                ],
                "p_partially_visible_given_crop_retained": exposure[
                    "p_partially_visible_given_crop_retained"
                ],
                "p_fully_hidden_targeted_given_crop_retained": exposure[
                    "p_fully_hidden_given_crop_retained"
                ],
                "p_hidden_targeted_given_hidden": exposure[
                    "p_hidden_targeted_given_hidden"
                ],
                **{
                    key: exposure[key]
                    for key in (
                        "nearest_visible_mm_median",
                        "nearest_visible_mm_q25",
                        "nearest_visible_mm_q75",
                        "nearest_visible_same_organ_mm_median",
                        "nearest_visible_same_organ_mm_q25",
                        "nearest_visible_same_organ_mm_q75",
                        "same_organ_support_within_24mm_mm3_median",
                        "same_organ_support_within_24mm_mm3_q25",
                        "same_organ_support_within_24mm_mm3_q75",
                        "same_organ_support_within_48mm_mm3_median",
                        "same_organ_support_within_48mm_mm3_q25",
                        "same_organ_support_within_48mm_mm3_q75",
                        "same_organ_support_within_96mm_mm3_median",
                        "same_organ_support_within_96mm_mm3_q25",
                        "same_organ_support_within_96mm_mm3_q75",
                    )
                },
                "volume_vs_fully_hidden_spearman": size_hidden.get("spearman"),
                "volume_vs_fully_hidden_spearman_95ci": size_hidden.get(
                    "spearman_95ci"
                ),
                "volume_vs_distance_spearman": size_distance.get("spearman"),
                "volume_vs_distance_spearman_95ci": size_distance.get("spearman_95ci"),
                "size_association_grouping": size_hidden.get("grouping"),
                **rate,
            }
            categories[category] = result
            flat.append(result)
        report["datasets"][dataset] = {"categories": categories}
    args.output_root.mkdir(parents=True, exist_ok=True)
    _atomic_json(args.output_root / "exposure_report.json", report)
    csv_rows = []
    for row in flat:
        csv_rows.append(
            {
                key: json.dumps(value) if isinstance(value, list) else value
                for key, value in row.items()
            }
        )
    _atomic_csv(args.output_root / "exposure_summary.csv", csv_rows)
    print(
        json.dumps(
            {
                "status": "passed",
                "rows": len(flat),
                "report": str(args.output_root / "exposure_report.json"),
            },
            indent=2,
        )
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", type=Path, default=INPUT)
    parser.add_argument("--e3a-report", type=Path, default=E3A)
    parser.add_argument("--output-root", type=Path, default=OUTPUT)
    analyze(parser.parse_args())


if __name__ == "__main__":
    main()
