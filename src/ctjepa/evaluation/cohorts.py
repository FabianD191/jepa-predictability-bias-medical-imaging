"""Evaluation-cohort construction with group-leakage assertions."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any, Iterable

import pyarrow.parquet as pq

from ctjepa.data.split_policy import EXPECTED_RECORDS, split_plan_info

EXPECTED_HOLDOUT = {
    dataset: counts[1] for dataset, counts in EXPECTED_RECORDS["manuscript_v1"].items()
}


COLUMNS = [
    "sample_id",
    "dataset",
    "patient_id_global",
    "scan_id",
    "reconstruction_id",
    "timepoint",
    "corrected_pretrain",
    "split_group_id",
    "ssl_split",
    "publisher_split",
    "source_split",
    "atlas_iid_split",
    "evaluation_roles",
    "holdout_reasons",
    "split_policy_id",
]


def _read_rows(plan_path: Path | str) -> list[dict[str, Any]]:
    schema = pq.read_schema(Path(plan_path))
    columns = [column for column in COLUMNS if column in schema.names]
    rows = pq.read_table(Path(plan_path), columns=columns).to_pylist()
    for row in rows:
        row.setdefault("evaluation_roles", [])
        row.setdefault("holdout_reasons", [])
        row.setdefault("split_policy_id", "manuscript_v1")
    return rows


def load_plan_rows(plan_path: Path | str) -> list[dict[str, Any]]:
    """Every record, pretraining and holdout alike, with the leakage assertion.

    Protocols that fit a probe on a publisher training split need the records the
    self-supervised objective saw. That is legitimate -- a probe consumes labels,
    and the publisher evaluation split is still untouched -- but it means the
    holdout filter cannot be the only way into the plan.
    """
    rows = _read_rows(plan_path)
    pretrain = {str(row["split_group_id"]) for row in rows if row["corrected_pretrain"]}
    held_groups = {
        str(row["split_group_id"]) for row in rows if not row["corrected_pretrain"]
    }
    overlap = pretrain & held_groups
    if overlap:
        raise RuntimeError(
            f"evaluation leakage: {len(overlap)} split groups intersect pretraining"
        )
    return rows


def load_holdout_rows(plan_path: Path | str) -> list[dict[str, Any]]:
    rows = _read_rows(plan_path)
    pretrain = {str(row["split_group_id"]) for row in rows if row["corrected_pretrain"]}
    held = [row for row in rows if not row["corrected_pretrain"]]
    held_groups = {str(row["split_group_id"]) for row in held}
    overlap = pretrain & held_groups
    if overlap:
        raise RuntimeError(
            f"evaluation leakage: {len(overlap)} split groups intersect pretraining"
        )
    policy = split_plan_info(plan_path)["split_policy_id"]
    expected = {
        dataset: values[1] for dataset, values in EXPECTED_RECORDS[policy].items()
    }
    counts = dict(Counter(str(row["dataset"]) for row in held))
    if counts != expected:
        raise RuntimeError(f"holdout counts changed: {counts} != {expected}")
    if len(held) != sum(expected.values()):
        raise RuntimeError("holdout total mismatch")
    return held


def cohort_audit(rows: Iterable[dict[str, Any]]) -> dict[str, Any]:
    rows = list(rows)
    return {
        "status": "passed",
        "total": len(rows),
        "by_dataset": dict(sorted(Counter(str(r["dataset"]) for r in rows).items())),
        "unique_split_groups": len({str(r["split_group_id"]) for r in rows}),
        "split_policies": sorted(
            {str(r.get("split_policy_id", "manuscript_v1")) for r in rows}
        ),
        "evaluation_roles": dict(
            sorted(
                Counter(role for r in rows for role in r.get("evaluation_roles", []))
            )
        ),
        "holdout_rule": "corrected_pretrain == false in authoritative Stage4 build plan",
    }
