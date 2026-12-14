#!/usr/bin/env python3
"""Supplementary E6 perturbation-magnitude summary; never gates on effect sign."""

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from ctjepa.evaluation.e3_replay import stable_seed
from ctjepa.evaluation.e6_refinement import MIN_EVENTS, sha, write_json

from scripts.intervention_replay import CACHE, CONTRACT, ROOT, verify_contract


def clustered(rows, fields, name, minimum_events=1):
    bypair = defaultdict(list)
    for r in rows:
        bypair[r["pair_id"]].append(r)
    pairs = sorted(p for p, v in bypair.items() if len(v) >= minimum_events)
    if not pairs:
        return {"status": "insufficient_support"}
    values = np.asarray(
        [[np.mean([r[f] for r in bypair[p]]) for f in fields] for p in pairs]
    )
    groups = np.asarray([str(bypair[p][0]["group_id"]) for p in pairs])
    unique, inv = np.unique(groups, return_inverse=True)
    sums = np.zeros((len(unique), len(fields)))
    np.add.at(sums, inv, values)
    counts = np.bincount(inv)
    rng = np.random.default_rng(stable_seed("e6-supplementary-bootstrap", name))
    w = rng.multinomial(len(unique), np.full(len(unique), 1 / len(unique)), size=10000)
    draws = w @ sums / (w @ counts)[:, None]
    return {
        "pairs": len(pairs),
        "groups": len(unique),
        "events": sum(len(bypair[p]) for p in pairs),
        "metrics": {
            f: {
                "mean": float(values[:, i].mean()),
                "ci95": np.quantile(draws[:, i], [0.025, 0.975]).tolist(),
            }
            for i, f in enumerate(fields)
        },
    }


def main():
    c = verify_contract(CONTRACT)
    cs = sha(CONTRACT)
    magnitude = defaultdict(list)
    source = []
    for task in c["tasks"]:
        p = (
            CACHE
            / "events"
            / task["dataset"]
            / "parts"
            / f"part-{task['shard_id']:04d}.parquet"
        )
        q = pq.ParquetFile(p)
        meta = json.loads(q.schema_arrow.metadata[b"ctjepa_e6_refined"])
        assert meta["contract_sha256"] == cs and not meta["pilot"]
        source.append({"path": str(p), "sha256": sha(p)})
        rows = q.read().to_pylist() if q.metadata.num_rows else []
        lookup = {}
        for r in rows:
            if r["control_index"] != 0:
                continue
            key = (r["pair_id"], r["mask_replay"])
            lookup[key] = r
            local = [
                m
                for m in r["measurements"]
                if m["variant"] == "mean" and m["target_scope"] == "local"
            ]
            assert len(local) == 8
            norm_p = local[0]["norm_plus"]
            norm_m = local[0]["norm_minus"]
            ref_p = float(np.mean([m["reference_norm_plus"] for m in local]))
            ref_m = float(np.mean([m["reference_norm_minus"] for m in local]))
            value = {
                "pair_id": r["pair_id"],
                "group_id": r["group_id"],
                "region_norm_difference": norm_p - norm_m,
                "reference_norm_difference": ref_p - ref_m,
                "log_region_norm_ratio": float(
                    np.log(max(norm_p, 1e-12) / max(norm_m, 1e-12))
                ),
                "log_reference_norm_ratio": float(
                    np.log(max(ref_p, 1e-12) / max(ref_m, 1e-12))
                ),
                "region_rms_difference": r["rms_plus"] - r["rms_minus"],
                "reference_rms_difference": ref_p
                / np.sqrt(768 * len(r["region_tokens_plus"]))
                - ref_m / np.sqrt(768 * len(r["region_tokens_minus"])),
            }
            matched = [
                m
                for m in r["measurements"]
                if m["variant"] == "equal_norm" and m["target_scope"] == "local"
            ][0]
            value["equal_norm_relative_mismatch"] = abs(
                matched["norm_plus"] - matched["norm_minus"]
            ) / max(matched["norm_plus"], matched["norm_minus"], 1e-12)
            magnitude[r["dataset"] + ":" + r["category"]].append(value)
    report = {
        "format": "ctjepa-e6-supplementary-review-v1",
        "contract_sha256": cs,
        "review_script_sha256": sha(Path(__file__)),
        "sources": source,
        "families": {},
        "interpretation": "Review alongside primary and sensitivity intervals. Numerical precision, support or control dependence can limit claims even when execution passes; null/opposite results are valid outcomes.",
    }
    for ds, categories in c["scope"].items():
        for cat in categories:
            name = ds + ":" + cat
            rows = magnitude[name]
            fields = (
                [k for k in rows[0] if k not in ["pair_id", "group_id"]] if rows else []
            )
            report["families"][name] = {
                "magnitude": clustered(rows, fields, name, MIN_EVENTS),
                "source": "final_intervention_events",
            }
    primary = ROOT / "report.json"
    report["primary_analysis_available"] = primary.exists()
    if primary.exists():
        report["primary_report_sha256"] = sha(primary)
    write_json(ROOT / "supplementary_review.json", report)
    print(
        json.dumps(
            {
                "status": "supplementary_review_complete",
                "families": len(report["families"]),
                "primary_analysis_available": report["primary_analysis_available"],
            }
        )
    )


if __name__ == "__main__":
    main()
