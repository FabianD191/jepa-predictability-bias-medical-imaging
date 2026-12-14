#!/usr/bin/env python3
"""Apply the unchanged masked-student diagnostic to shared-target event support."""

import json
from collections import defaultdict
from pathlib import Path

import pyarrow.parquet as pq
from ctjepa.evaluation.e6_refinement import sha, write_json

from scripts.intervention_analysis import sensitivity_gate
from scripts.intervention_replay import CONTRACT, ROOT
from scripts.intervention_replay import verify_contract as verify


def main():
    verify(CONTRACT)
    report = json.loads((ROOT / "report.json").read_text())
    validation = json.loads((ROOT / "validation.json").read_text())
    events = defaultdict(list)
    for part in validation["parts"]:
        q = pq.ParquetFile(part["path"])
        if not q.metadata.num_rows:
            continue
        for row in q.read(
            columns=[
                "dataset",
                "category",
                "pair_id",
                "group_id",
                "outer_fold",
                "student_plus",
                "student_minus",
                "control_index",
                "targets_shared",
            ]
        ).to_pylist():
            if row["control_index"] == 0 and len(row["targets_shared"]) >= 8:
                events[row["dataset"] + ":" + row["category"]].append(row)
    families = {}
    for name, rows in events.items():
        result = sensitivity_gate(rows, name + ":shared_target_support")
        assert (
            result["pairs"]
            == report["families"][name]["variants"]["control_0:mean:shared"]["pairs"]
        )
        families[name] = result
    result = {
        "status": "completed",
        "report_sha256": sha(ROOT / "report.json"),
        "script_sha256": sha(Path(__file__)),
        "scope": "Same frozen student directions and diagnostic rules; shared-target eligible events, at least eight per pair; no refitting or model forward.",
        "families": families,
    }
    write_json(ROOT / "shared_student_sensitivity.json", result)
    for name, f in families.items():
        print(name, f["pairs"], f["auroc"], f["ci95"], f["gate_passed"])


if __name__ == "__main__":
    main()
