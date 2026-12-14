#!/usr/bin/env python3
"""Compute E6 display scales and joint own/shared multiplicity corrections."""

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from ctjepa.evaluation.e3_replay import stable_seed
from ctjepa.evaluation.e6_refinement import sha, write_json

from scripts.intervention_helpers import _bh, _holm
from scripts.intervention_replay import CONTRACT, ROOT
from scripts.intervention_replay import verify_contract as verify


def main():
    verify(CONTRACT)
    report = json.loads((ROOT / "report.json").read_text())
    validation = json.loads((ROOT / "validation.json").read_text())
    data = defaultdict(lambda: defaultdict(list))
    groups = {}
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
                "control_index",
                "measurements",
            ]
        ).to_pylist():
            if row["control_index"] != 0:
                continue
            name = row["dataset"] + ":" + row["category"]
            pair = row["pair_id"]
            groups[(name, pair)] = row["group_id"]
            for scope in ["local", "shared"]:
                ms = [
                    m
                    for m in row["measurements"]
                    if m["variant"] == "mean" and m["target_scope"] == scope
                ]
                if not ms:
                    continue
                assert len(ms) == 8
                a = np.mean([m["region_plus"] - m["base_plus"] for m in ms])
                b = np.mean([m["region_minus"] - m["base_minus"] for m in ms])
                delta = np.mean(
                    [
                        m["region_plus"]
                        - m["reference_plus"]
                        - m["region_minus"]
                        + m["reference_minus"]
                        for m in ms
                    ]
                )
                data[(name, scope)][pair].append([delta, b, a - b])
    results = {}
    for (name, scope), pairs in data.items():
        ids = sorted(p for p, rows in pairs.items() if len(rows) >= 8)
        x = np.asarray([np.mean(pairs[p], axis=0) for p in ids])
        point = x.mean(axis=0)
        unique, inverse = np.unique(
            [str(groups[(name, p)]) for p in ids], return_inverse=True
        )
        sums = np.zeros((len(unique), 3))
        np.add.at(sums, inverse, x)
        counts = np.bincount(inverse)
        # Reproduce the exact group resamples used for the relevant frozen view.
        seed_name = name if scope == "local" else name + ":0:mean:shared"
        rng = np.random.default_rng(stable_seed("e6-bootstrap", seed_name))
        weights = rng.multinomial(
            len(unique), np.full(len(unique), 1 / len(unique)), size=10000
        )
        draws = (weights @ sums) / (weights @ counts)[:, None]
        assert (draws[:, 1] > 1e-8).all()
        saved = (
            report["families"][name]["primary"]
            if scope == "local"
            else report["families"][name]["variants"]["control_0:mean:shared"]
        )
        assert saved["pairs"] == len(ids)
        assert abs(point[0] - saved["metrics"]["content"]["mean"]) < 1e-12
        assert np.allclose(
            np.quantile(draws[:, 0], [0.025, 0.975]),
            saved["metrics"]["content"]["ci95"],
            atol=1e-12,
            rtol=0,
        )
        scaled = -100 * draws[:, 0] / draws[:, 1]
        raw = -100 * draws[:, 2] / draws[:, 1]
        assert (
            abs(
                -100 * point[2] / point[1]
                - saved["metrics"]["raw_cost_reduction_percent_control"]["mean"]
            )
            < 1e-10
        )
        results[name + ":" + scope] = {
            "family": name,
            "target_scope": scope,
            "pairs": len(ids),
            "groups": len(unique),
            "support_gate_passed": saved["support_gate_passed"],
            "delta": saved["metrics"]["content"],
            "adjusted_gap_percent_control_cost": {
                "mean": float(-100 * point[0] / point[1]),
                "ci95": np.quantile(scaled, [0.025, 0.975]).tolist(),
            },
            "raw_cost_reduction_percent_control": {
                "mean": float(-100 * point[2] / point[1]),
                "ci95": np.quantile(raw, [0.025, 0.975]).tolist(),
            },
            "control_cost": saved["metrics"]["cost_minus"],
            "bootstrap_min_control_cost": float(draws[:, 1].min()),
            "frozen_primary_adjusted_p": saved.get("multiplicity_adjusted_p")
            if saved["support_gate_passed"]
            else None,
        }
    for dataset, method in [("atlas", _holm), ("rex", _bh)]:
        selected = {
            k: v["delta"]["bootstrap_sign_p"] if v["support_gate_passed"] else 1.0
            for k, v in results.items()
            if v["family"].startswith(dataset + ":")
        }
        for key, p in method(selected).items():
            results[key]["joint_table_adjusted_p"] = (
                p if results[key]["support_gate_passed"] else None
            )
        for scope in ["local", "shared"]:
            subset = {k: p for k, p in selected.items() if k.endswith(":" + scope)}
            for key, p in method(subset).items():
                results[key]["separate_scope_adjusted_p"] = (
                    p if results[key]["support_gate_passed"] else None
                )
    out = {
        "status": "completed",
        "report_sha256": sha(ROOT / "report.json"),
        "script_sha256": sha(Path(__file__)),
        "adjusted_scale": "-100 * family_mean_reference_adjusted_delta / family_mean_raw_control_ablation_cost",
        "raw_scale": "-100 * family_mean_raw_delta / family_mean_raw_control_ablation_cost",
        "interpretation": "Positive adjusted scale denotes a negative adjusted contrast expressed in units of the natural control replacement cost. It is not the literal raw cost reduction or a ratio of two reference-adjusted costs.",
        "uncertainty": "Joint study/patient resampling of numerator and denominator; exact frozen-view resamples reproduced. Ratios of family means, not averages of event ratios. Intervals are pointwise.",
        "multiplicity": "Report Holm across four ATLAS contrasts and BH across eight ReX contrasts. Kidney placeholders remain p=1; display descriptive only.",
        "results": results,
    }
    write_json(ROOT / "reporting_options.json", out)
    for k, v in sorted(results.items()):
        print(
            k,
            json.dumps(
                {
                    f: v[f]
                    for f in [
                        "pairs",
                        "adjusted_gap_percent_control_cost",
                        "raw_cost_reduction_percent_control",
                        "joint_table_adjusted_p",
                        "separate_scope_adjusted_p",
                        "bootstrap_min_control_cost",
                    ]
                }
            ),
        )


if __name__ == "__main__":
    main()
