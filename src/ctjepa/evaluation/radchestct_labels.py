"""Read publisher RAD-ChestCT CSVs and map the CT-RATE classifier outputs."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from .radchestct import (
    CT_RATE_EXTERNAL_16_INDICES,
    CT_RATE_EXTERNAL_MAPPING,
    project_ct_rate_labels,
)

LABEL_FORMAT = "ctjepa-radchestct-labels-v1"
DATASET = "rad_chest_ct"
LABEL_FILES = (
    "imgtrain_Abnormality_and_Location_Labels.csv",
    "imgvalid_Abnormality_and_Location_Labels.csv",
    "imgtest_Abnormality_and_Location_Labels.csv",
)


def _csv(path):
    with Path(path).open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def build_label_table(source_root: Path, output: Path) -> dict:
    summary = {r["NoteAcc_DEID"]: r for r in _csv(source_root / "Summary_3630.csv")}
    rows = []
    names18 = names16 = None
    for filename, split in zip(LABEL_FILES, ("train", "val", "test")):
        for raw in _csv(source_root / filename):
            scan = raw["NoteAcc_DEID"]
            meta = summary[scan]
            if not all(
                meta[key]
                .casefold()
                .startswith({"train": "train", "val": "valid", "test": "test"}[split])
                for key in ("Set_Assigned", "Subset_Assigned")
            ):
                raise ValueError(f"Publisher split mismatch: {scan}")
            current18, y18 = project_ct_rate_labels(raw)
            current16, y16 = project_ct_rate_labels(raw, sixteen_target_view=True)
            if names18 is not None and (names18 != current18 or names16 != current16):
                raise ValueError("Label ordering differs between source CSVs")
            names18, names16 = current18, current16
            rows.append(
                dict(
                    sample_id=f"{DATASET}__{scan}",
                    scan_id=scan,
                    patient_id_global=f"{DATASET}__{meta['MRN_DEID']}",
                    publisher_split=split,
                    labels_ct_rate18=y18.tolist(),
                    labels_ct_rate16=y16.tolist(),
                )
            )
    ids = [r["sample_id"] for r in rows]
    if (
        len(ids) != 3630
        or len(set(ids)) != 3630
        or {r["scan_id"] for r in rows} != set(summary)
    ):
        raise ValueError("RAD-ChestCT requires the complete 3,630-scan released cohort")
    rows.sort(key=lambda r: r["sample_id"])
    metadata = {
        "format": LABEL_FORMAT,
        "dataset": DATASET,
        "records": len(rows),
        "label_sets": {
            "ct_rate18": {
                "names": list(names18),
                "definition": "CT-RATE classifier-compatible outputs",
                "mapping": [
                    {"target": t, "sources": list(s)}
                    for t, s in CT_RATE_EXTERNAL_MAPPING
                ],
            },
            "ct_rate16": {
                "names": list(names16),
                "indices_in_ct_rate18": list(CT_RATE_EXTERNAL_16_INDICES),
                "definition": "Excludes mosaic attenuation and duplicate coronary calcification target",
            },
        },
    }
    table = pa.Table.from_pylist(rows).replace_schema_metadata(
        {b"ctjepa_radchestct_labels": json.dumps(metadata).encode()}
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    temp = output.with_suffix(".partial")
    pq.write_table(table, temp, compression="zstd")
    temp.replace(output)
    return metadata


def load_label_table(path: Path):
    table = pq.read_table(path)
    raw = (table.schema.metadata or {}).get(b"ctjepa_radchestct_labels")
    if raw is None:
        raise ValueError(f"Missing RAD-ChestCT label metadata: {path}")
    metadata = json.loads(raw)
    if metadata.get("format") != LABEL_FORMAT:
        raise ValueError(f"Unexpected label format: {path}")
    return metadata, table.to_pylist()
