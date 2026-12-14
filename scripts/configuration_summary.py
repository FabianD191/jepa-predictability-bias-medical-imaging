"""Summarize ViT-S recovery and the four predefined contrasts."""

import argparse
import csv

import numpy as np

from scripts.configuration_evaluate import (
    CONTROL,
    PLAN,
    plan_signature,
    verify_execution,
)
from scripts.evaluation_checks import load as read
from scripts.evaluation_checks import sha
from scripts.evaluation_checks import write_json as write_once


def interval(x):
    finite = np.asarray(x, float)
    finite = finite[np.isfinite(finite)]
    return np.quantile(finite, [0.025, 0.975]).tolist() if len(finite) else [None, None]


def correction(pp):
    result = {}
    last = 0
    for i, (name, value) in enumerate(sorted(pp.items(), key=lambda p: (p[1], p[0]))):
        last = max(last, min(1.0, value * (len(pp) - i)))
        result[name] = last
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["summarize"])
    p.parse_args()
    verify_execution()
    rows = []
    gaps = {}
    inputs = []
    visibility = {}
    for arm in ["A0", "A1", "A2"]:
        receipts = [
            read(CONTROL / "receipts" / f"eval-{arm}-{i}.json")["enrichment"]
            for i in range(4)
        ]
        total = sum(r["events"] for r in receipts)
        visibility[arm] = {
            "events": total,
            "capped_events": sum(r["capped_events"] for r in receipts),
            "mean_fraction": sum(r["fraction_sum"] for r in receipts) / total,
            "minimum_fraction": min(r["fraction_min"] for r in receipts),
            "maximum_fraction": max(r["fraction_max"] for r in receipts),
        }
        for ds in ["atlas", "rex"]:
            reports = {}
            for task in ["anatomy", "pathology"]:
                path = (
                    CONTROL / "evaluation" / arm / f"{ds}-pooled-{task}" / "report.json"
                )
                r = read(path)
                assert r["status"] == "passed"
                inputs.append({"path": str(path), "sha256": sha(path)})
                reports[task] = r
                for regime, s in r["results"].items():
                    q = s["recoverability"]["baseline"]
                    levels = s["levels"]
                    row = {
                        "arm": arm,
                        "dataset": ds,
                        "task": task,
                        "evaluation": regime,
                        "rows": r["population"]["rows"],
                        "scans": r["population"]["scans"],
                        "groups": r["population"]["groups"],
                        "normalized_shortfall_percent": 100 * (1 - q["rho"])
                        if q["rho"] is not None
                        else None,
                        "shortfall_ci_low": 100 * (1 - q["rho_ci95"][1])
                        if q["rho_ci95"][1] is not None
                        else None,
                        "shortfall_ci_high": 100 * (1 - q["rho_ci95"][0])
                        if q["rho_ci95"][0] is not None
                        else None,
                        "estimable": q["estimable"],
                        "teacher_floor_gap": q["floor_to_ceiling_gap"],
                    }
                    for level, v in levels.items():
                        row[level + "_skill"] = v["skill"]
                        row[level + "_skill_ci_low"], row[level + "_skill_ci_high"] = v[
                            "skill_ci95"
                        ]
                    dif = np.asarray(
                        levels["teacher"]["_skill_replicates"], float
                    ) - np.asarray(levels["predicted"]["_skill_replicates"], float)
                    row["absolute_teacher_minus_predicted_skill"] = (
                        levels["teacher"]["skill"] - levels["predicted"]["skill"]
                    )
                    row["absolute_gap_ci_low"], row["absolute_gap_ci_high"] = interval(
                        dif
                    )
                    rows.append(row)
            for regime in ["context16", "context32_enriched"]:
                a = reports["anatomy"]["results"][regime]["recoverability"]["baseline"]
                b = reports["pathology"]["results"][regime]["recoverability"][
                    "baseline"
                ]
                draws = 100 * (
                    np.asarray(a["_rho_replicates"], float)
                    - np.asarray(b["_rho_replicates"], float)
                )
                point = (
                    100 * (a["rho"] - b["rho"])
                    if a["rho"] is not None and b["rho"] is not None
                    else None
                )
                gaps[(arm, ds, regime)] = {
                    "mean_pp": point,
                    "ci95": interval(draws),
                    "estimable": bool(a["estimable"] and b["estimable"]),
                    "valid_draws": int(np.isfinite(draws).sum()),
                    "draws": draws,
                }
    contrasts = []
    pvalues = {}
    for ds in ["atlas", "rex"]:
        for arm in ["A1", "A2"]:
            for regime in ["context16"]:
                a = gaps[(arm, ds, regime)]
                b = gaps[("A0", ds, regime)]
                draws = a["draws"] - b["draws"]
                finite = draws[np.isfinite(draws)]
                supported = a["estimable"] and b["estimable"] and len(finite) >= 950
                raw = (
                    min(
                        1.0,
                        2
                        * (1 + min(np.sum(finite <= 0), np.sum(finite >= 0)))
                        / (len(finite) + 1),
                    )
                    if supported
                    else None
                )
                key = arm + ":" + ds
                if regime == "context16":
                    pvalues[key] = raw if raw is not None else 1.0
                contrasts.append(
                    {
                        "arm_minus_A0": arm,
                        "dataset": ds,
                        "evaluation": regime,
                        "gap_change_pp": a["mean_pp"] - b["mean_pp"]
                        if a["mean_pp"] is not None and b["mean_pp"] is not None
                        else None,
                        "ci95": interval(draws),
                        "estimable": bool(supported),
                        "p_raw": raw,
                    }
                )
    adj = correction(pvalues)
    for c in contrasts:
        c["p_Holm4"] = (
            adj[c["arm_minus_A0"] + ":" + c["dataset"]]
            if c["evaluation"] == "context16" and c["estimable"]
            else None
        )
    out = CONTROL / "summary"
    out.mkdir(exist_ok=True)
    clean_gaps = [
        {
            "arm": a,
            "dataset": d,
            "evaluation": r,
            **{k: v for k, v in s.items() if k != "draws"},
        }
        for (a, d, r), s in gaps.items()
    ]
    report = {
        "status": "passed",
        "execution_sha256": plan_signature(),
        "inputs": inputs,
        "endpoint_rows": rows,
        "training_specifications": {
            a: read(PLAN)["models"][a]["configuration"] for a in ["A0", "A1", "A2"]
        },
        "paired_pathology_minus_anatomy": clean_gaps,
        "configuration_contrasts": contrasts,
        "enrichment_visibility": visibility,
        "limits": [
            "One seed per configuration; group bootstrap is not training-seed uncertainty.",
            "Short-run ViT-S sensitivity study; no production-equivalent replication claim.",
            "Enrichment preserves scored rows but is not a fresh native training mask; capped events explicitly reported.",
            "Report Skills and unreliable ratio gates; no effect-based checkpoint or threshold selection.",
        ],
    }
    write_once(out / "results.json", report)
    for name, values in [
        ("endpoints.csv", rows),
        ("paired_shortfall.csv", clean_gaps),
        ("configuration_contrasts.csv", contrasts),
    ]:
        keys = list(dict.fromkeys(k for r in values for k in r))
        with (out / name).open("x", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(values)
    write_once(
        out / "complete.json",
        {
            "status": "passed",
            "outputs": [
                {"path": str(p), "sha256": sha(p)} for p in out.iterdir() if p.is_file()
            ],
        },
    )


if __name__ == "__main__":
    main()
