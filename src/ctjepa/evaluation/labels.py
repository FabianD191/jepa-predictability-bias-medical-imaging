"""Publisher label readers for manuscript scan-level tasks."""

import csv
from pathlib import Path

from ctjepa.evaluation.runtime import configured_path


def read_csv(path: Path | str) -> list[dict[str, str]]:
    with Path(path).open(newline="") as handle:
        return list(csv.DictReader(handle))


def _normalise_merlin(value: str) -> str:
    value = str(value).casefold()
    return value.removeprefix("merlin__")


TABLE_SOURCES = {
    "ct_rate_abnormality": (
        ("CTJEPA_CT_RATE_LABELS_TRAIN", "data/labels/ct-rate-train.csv"),
        ("CTJEPA_CT_RATE_LABELS_VALID", "data/labels/ct-rate-valid.csv"),
    ),
    "merlin_findings": (
        ("CTJEPA_MERLIN_FINDINGS_LABELS", "data/labels/merlin-findings.csv"),
    ),
    "abdomen_atlas_lesions": (
        ("CTJEPA_ATLAS_METADATA", "data/labels/atlas-metadata.csv"),
    ),
}


def load_table(name):
    return [
        row
        for variable, default in TABLE_SOURCES[name]
        for row in read_csv(configured_path(variable, default))
    ]
