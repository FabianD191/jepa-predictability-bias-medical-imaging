#!/usr/bin/env python3
"""Validate and summarize the geometry-only multi-control region build."""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from ctjepa.evaluation.e2_spatial import decode_i32
from ctjepa.evaluation.spatial_foundation import sha256_file

INPUT = Path("data/control-regions")
OUTPUT = Path("results/evaluation/control_robustness")
PARTS = {"atlas": 128, "rex": 64}
CATEGORIES = {
    "atlas": ("kidney_lesion", "liver_lesion"),
    "rex": ("2a", "2b", "2c", "2d"),
}


def _atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.partial")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def _atomic_table(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pylist(rows)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.partial")
    pq.write_table(table, temporary, compression="zstd", compression_level=6)
    temporary.replace(path)


def _quantiles(values: list[float]) -> dict[str, float | None]:
    array = np.asarray(values, dtype=float)
    array = array[np.isfinite(array)]
    if not len(array):
        return {
            "median": None,
            "q25": None,
            "q75": None,
            "minimum": None,
            "maximum": None,
        }
    q25, median, q75 = np.percentile(array, (25, 50, 75))
    return {
        "median": float(median),
        "q25": float(q25),
        "q75": float(q75),
        "minimum": float(array.min()),
        "maximum": float(array.max()),
    }


def _jaccard(first: dict[str, Any], second: dict[str, Any]) -> float:
    a = set(decode_i32(first["control_token_rows_i32"]).tolist())
    b = set(decode_i32(second["control_token_rows_i32"]).tolist())
    return len(a & b) / max(1, len(a | b))


def summarize(args: argparse.Namespace) -> None:
    report: dict[str, Any] = {
        "format": "ctjepa-control-robustness-region-report-v1",
        "status": "passed",
        "outcome_blinding": "geometry, annotations, and matching metadata only; no encoder or JEPA outcomes",
        "input_root": str(args.input_root),
        "datasets": {},
        "source_files": [],
    }
    all_rows: list[dict[str, Any]] = []
    for dataset, parts in PARTS.items():
        rows: list[dict[str, Any]] = []
        for shard in range(parts):
            path = args.input_root / dataset / "parts" / f"part-{shard:04d}.parquet"
            if not path.is_file():
                raise RuntimeError(f"missing control region part {path}")
            parquet = pq.ParquetFile(path)
            metadata = json.loads(
                parquet.schema_arrow.metadata[b"ctjepa_control_robustness"]
            )
            if metadata.get("format") != "ctjepa-control-robustness-regions-v1":
                raise RuntimeError(f"unexpected control format in {path}")
            if (
                metadata.get("dataset") != dataset
                or int(metadata.get("shard_id", -1)) != shard
            ):
                raise RuntimeError(f"dataset/shard metadata mismatch in {path}")
            local = pq.read_table(path).to_pylist()
            if len(local) != int(metadata["rows"]):
                raise RuntimeError(f"row count mismatch in {path}")
            rows.extend(local)
            report["source_files"].append(
                {
                    "path": str(path),
                    "rows": len(local),
                    "bytes": path.stat().st_size,
                    "sha256": sha256_file(path),
                }
            )
        all_rows.extend(rows)
        by_entity: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in rows:
            by_entity[str(row["entity_id"])].append(row)
        dataset_result: dict[str, Any] = {
            "entities": len(by_entity),
            "rows": len(rows),
            "categories": {},
        }
        for category in CATEGORIES[dataset]:
            local_entities = {
                entity: sorted(values, key=lambda row: int(row["control_index"]))
                for entity, values in by_entity.items()
                if values[0]["category"] == category
            }
            control_counts = [len(values) for values in local_entities.values()]
            complete = {
                entity: values
                for entity, values in local_entities.items()
                if len(values) >= 4
            }
            any_alternative = {
                entity: values
                for entity, values in local_entities.items()
                if len(values) >= 2
            }
            fold_counts = Counter(
                int(values[0]["outer_fold"]) for values in any_alternative.values()
            )
            jaccards = [
                _jaccard(first, second)
                for values in local_entities.values()
                for index, first in enumerate(values)
                for second in values[index + 1 :]
            ]
            per_control = {}
            for control_index in range(4):
                selected = [
                    row
                    for values in local_entities.values()
                    for row in values
                    if int(row["control_index"]) == control_index
                ]
                per_control[str(control_index)] = {
                    "n": len(selected),
                    "position_distance_mm": _quantiles(
                        [float(row["position_distance_mm"]) for row in selected]
                    ),
                    "boundary_distance_difference_mm": _quantiles(
                        [
                            float(row["boundary_distance_difference_mm"])
                            for row in selected
                        ]
                    ),
                    "matching_distance": _quantiles(
                        [float(row["matching_distance"]) for row in selected]
                    ),
                }
            dataset_result["categories"][category] = {
                "legacy_pairs": len(local_entities),
                "with_at_least_one_alternative": len(any_alternative),
                "with_at_least_two_alternatives": int(
                    sum(value >= 3 for value in control_counts)
                ),
                "with_three_alternatives": len(complete),
                "control_count_distribution": dict(Counter(control_counts)),
                "any_alternative_outer_fold_counts": {
                    str(key): value for key, value in sorted(fold_counts.items())
                },
                "direction_support_gate": bool(
                    len(any_alternative) >= 100
                    and len(fold_counts) == 5
                    and min(fold_counts.values()) >= 10
                ),
                "valid_candidate_count": _quantiles(
                    [
                        float(values[0]["valid_candidate_count"])
                        for values in local_entities.values()
                    ]
                ),
                "caliper_candidate_count": _quantiles(
                    [
                        float(values[0]["caliper_candidate_count"])
                        for values in local_entities.values()
                    ]
                ),
                "pairwise_control_token_jaccard": _quantiles(jaccards),
                "per_control": per_control,
            }
        report["datasets"][dataset] = dataset_result
    _atomic_table(args.output_root / "controls.parquet", all_rows)
    report["consolidated_controls"] = {
        "path": str(args.output_root / "controls.parquet"),
        "rows": len(all_rows),
        "sha256": sha256_file(args.output_root / "controls.parquet"),
    }
    _atomic_json(args.output_root / "region_report.json", report)
    print(
        json.dumps(
            {"status": "passed", "datasets": report["datasets"]},
            indent=2,
            sort_keys=True,
        )
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", type=Path, default=INPUT)
    parser.add_argument("--output-root", type=Path, default=OUTPUT)
    summarize(parser.parse_args())


if __name__ == "__main__":
    main()
