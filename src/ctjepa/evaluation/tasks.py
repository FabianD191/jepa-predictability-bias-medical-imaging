"""Joining delivered label tables onto a cohort.

A cohort knows which scans it contains; a task knows what they are labelled
with. Keeping the join here means a protocol change cannot quietly alter a label
definition, and a label table can be swapped without touching split logic.

Unknown labels are carried as NaN rather than dropped, so a finding that a
report never mentions does not become an implicit negative.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from ctjepa.evaluation.labels import _normalise_merlin, load_table

BINARY = {"0": 0.0, "1": 1.0}


@dataclass(frozen=True)
class LabelSet:
    dataset: str
    names: tuple[str, ...]
    by_sample: Mapping[str, np.ndarray]
    definition: str

    def vector(self, sample_id: str) -> np.ndarray:
        value = self.by_sample.get(sample_id)
        if value is None:
            raise KeyError(f"{self.dataset}: no labels for {sample_id}")
        return value


def _row_values(
    row: Mapping[str, str], names: Sequence[str], valid: Mapping[str, float]
) -> np.ndarray:
    return np.asarray(
        [valid.get(str(row.get(name, "")), np.nan) for name in names], dtype=np.float64
    )


def _ct_rate(
    rows: Iterable[Mapping[str, Any]], table: list[dict[str, str]]
) -> LabelSet:
    names = tuple(k for k in table[0] if k != "VolumeName")
    by_volume = {str(r["VolumeName"]).casefold(): r for r in table}
    by_sample = {}
    for row in rows:
        if row["dataset"] != "ct_rate":
            continue
        key = f"{row['scan_id']}_{row['reconstruction_id']}.nii.gz".casefold()
        record = by_volume.get(key)
        if record is None:
            raise KeyError(f"CT-RATE label missing: {key}")
        by_sample[str(row["sample_id"])] = _row_values(record, names, BINARY)
    return LabelSet(
        "ct_rate",
        names,
        by_sample,
        "18 multi-abnormality labels extracted from the radiology report by the "
        "publisher's text model; every volume is labelled",
    )


def _merlin_findings(
    rows: Iterable[Mapping[str, Any]], table: list[dict[str, str]]
) -> LabelSet:
    names = tuple(k for k in table[0] if k != "study id")
    by_study = {_normalise_merlin(r["study id"]): r for r in table}
    by_sample = {}
    for row in rows:
        if row["dataset"] != "merlin":
            continue
        record = by_study.get(_normalise_merlin(str(row["scan_id"])))
        if record is None:
            continue
        by_sample[str(row["sample_id"])] = _row_values(record, names, BINARY)
    return LabelSet(
        "merlin",
        names,
        by_sample,
        "30 report-mined findings; -1 means the report did not mention the finding "
        "and is carried as unknown, never as a negative",
    )


ATLAS_ORGANS = ("liver", "pancreatic", "kidney", "colon")


def _atlas_column(table: list[dict[str, str]], organ: str, kind: str) -> str:
    """Resolve a metadata column by prefix.

    The release's attenuation headers embed newlines from a wrapped spreadsheet
    cell, so reconstructing the exact string is fragile. Matching the stable
    prefix is not.
    """
    prefix = {
        "count": f"number of {organ} lesion instances",
        "diameter": f"largest {organ} lesion diameter",
        "attenuation": f"largest {organ} lesion attenuation",
    }[kind]
    matches = [c for c in table[0] if c.replace("\n", " ").strip().startswith(prefix)]
    if len(matches) != 1:
        raise KeyError(
            f"AbdomenAtlas metadata: {len(matches)} columns start with {prefix!r}"
        )
    return matches[0]


def _atlas_lesions(
    rows: Iterable[Mapping[str, Any]], table: list[dict[str, str]]
) -> LabelSet:
    names = tuple(f"{organ}_lesion" for organ in ATLAS_ORGANS)
    by_case = {str(r["BDMAP ID"]).strip(): r for r in table}
    by_sample = {}
    for row in rows:
        if row["dataset"] != "abdomen_atlas_mini":
            continue
        record = by_case.get(str(row["scan_id"]).strip())
        if record is None:
            continue
        values = []
        for organ in ATLAS_ORGANS:
            raw = str(record.get(_atlas_column(table, organ, "count"), "")).strip()
            values.append(np.nan if raw == "" else float(float(raw) > 0))
        by_sample[str(row["sample_id"])] = np.asarray(values, dtype=np.float64)
    return LabelSet(
        "abdomen_atlas_mini",
        names,
        by_sample,
        "presence of a per-voxel annotated lesion in liver, pancreas, kidney or "
        "colon, from the release's own instance counts",
    )


TASKS = {
    "ct_rate_abnormality": ("ct_rate", _ct_rate, "ct_rate_abnormality"),
    "merlin_findings": ("merlin", _merlin_findings, "merlin_findings"),
    "abdomen_atlas_lesion": (
        "abdomen_atlas_mini",
        _atlas_lesions,
        "abdomen_atlas_lesions",
    ),
}


def load_label_set(
    task: str,
    rows: Iterable[Mapping[str, Any]],
    tables: Mapping[str, list[dict[str, str]]] | None = None,
) -> LabelSet:
    if task not in TASKS:
        raise KeyError(f"unknown task {task!r}; have {sorted(TASKS)}")
    _, builder, table_key = TASKS[task]
    table = tables[table_key] if tables is not None else load_table(table_key)
    return builder(list(rows), table)
