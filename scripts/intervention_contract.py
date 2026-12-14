"""Bind the final intervention protocol to newly generated matched regions."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import pyarrow.parquet as pq
from ctjepa.evaluation.e6_refinement import sha, write_json

from scripts.exposure_replay import FOUNDATION, REGIONS
from scripts.intervention_replay import CACHE, CONTRACT, REPO


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--checkpoint", type=Path, default=Path("checkpoints/tap-jepa-full.pt")
    )
    p.add_argument(
        "--controls",
        type=Path,
        default=Path("results/evaluation/control_robustness/controls.parquet"),
    )
    p.add_argument(
        "--directions",
        type=Path,
        default=Path(
            "results/evaluation/phase4_manuscript/student_gate/directions.npz"
        ),
    )
    p.add_argument("--output", type=Path, default=CONTRACT)
    a = p.parse_args()
    if a.output.exists():
        raise FileExistsError(a.output)
    membership = REPO / "configs/evaluation/intervention_cohort.jsonl.gz"
    with gzip.open(membership, "rt") as f:
        expected = {r["pair_sha256"]: r for r in map(json.loads, f)}
    cohort, inputs = [], []
    for ds in ("atlas", "rex"):
        manifest_path = FOUNDATION / ds / "cache_manifest.json"
        manifest = json.loads(manifest_path.read_text())
        inputs.append(manifest_path)
        for shard in range(len(manifest["files"]["scans"])):
            path = REGIONS / ds / "parts" / f"part-{shard:04d}.parquet"
            entities_path = (
                FOUNDATION
                / ds
                / "parts"
                / Path(manifest["files"]["entities"][shard]["path"]).name
            )
            entities = {
                r["entity_id"]: r for r in pq.read_table(entities_path).to_pylist()
            }
            inputs.extend((path, entities_path))
            for row in pq.read_table(path).to_pylist():
                pair = row.get("pair_id") or row.get("pu_pair_id")
                if not pair:
                    continue
                digest = hashlib.sha256(pair.encode()).hexdigest()
                if digest not in expected:
                    continue
                e = entities[row["entity_id"]]
                category = e["lesion_class" if ds == "atlas" else "category"]
                assert (
                    expected[digest]["dataset"] == ds
                    and expected[digest]["category"] == category
                )
                cohort.append(
                    {
                        "dataset": ds,
                        "shard_id": shard,
                        "pair_id": pair,
                        "sample_id": e["sample_id"],
                        "category": category,
                        "group_id": e[
                            "study_group_id" if ds == "atlas" else "patient_id"
                        ],
                        "outer_fold": int(
                            e["unseen_outer_fold" if ds == "atlas" else "outer_fold"]
                        ),
                    }
                )
    found = {hashlib.sha256(r["pair_id"].encode()).hexdigest() for r in cohort}
    if len(cohort) != len(found) or found != set(expected):
        raise RuntimeError(
            f"Intervention cohort mismatch: {len(found)} of {len(expected)} unique pairs"
        )
    grouped = defaultdict(list)
    for r in cohort:
        grouped[(r["dataset"], r["shard_id"])].append(r)
    tasks = [
        {
            "dataset": ds,
            "shard_id": shard,
            "original_pairs": len(rows),
            "categories": sorted({r["category"] for r in rows}),
        }
        for (ds, shard), rows in sorted(grouped.items())
    ]
    pilots = [
        max(
            (i for i, t in enumerate(tasks) if t["dataset"] == ds),
            key=lambda i: (len(tasks[i]["categories"]), tasks[i]["original_pairs"]),
        )
        for ds in ("atlas", "rex")
    ]
    spec = REPO / "configs/evaluation/intervention.json"
    contract = json.loads(spec.read_text())
    code = [
        REPO / "scripts" / n
        for n in (
            "intervention_contract.py",
            "intervention_replay.py",
            "intervention_analysis.py",
            "intervention_reporting.py",
        )
    ]
    files = [a.checkpoint, a.controls, a.directions, membership, spec, *code, *inputs]
    contract.update(
        checkpoint_path=str(a.checkpoint),
        checkpoint_sha256=sha(a.checkpoint),
        controls_path=str(a.controls),
        student_directions_path=str(a.directions),
        bindings=[{"path": str(path), "sha256": sha(path)} for path in files],
        cohort=cohort,
        tasks=tasks,
        pilot_task_indices=pilots,
        cache_root=str(CACHE),
    )
    write_json(a.output, contract)
    print(
        json.dumps(
            {
                "contract": str(a.output),
                "pairs": len(cohort),
                "tasks": len(tasks),
                "counts": dict(
                    Counter(r["dataset"] + ":" + r["category"] for r in cohort)
                ),
            }
        )
    )


if __name__ == "__main__":
    main()
