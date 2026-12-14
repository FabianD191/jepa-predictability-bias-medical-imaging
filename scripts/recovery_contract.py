#!/usr/bin/env python3
"""Outcome-blind cohort/prevalence census, source checksum audit, and run freeze."""

import csv
import platform
from datetime import datetime, timezone

import sklearn

from scripts.recovery_protocol import (
    BOOTSTRAPS,
    CONTRACT,
    LEVELS,
    REPO,
    ROOT,
    SCOPES,
    SEED,
    TRAIN_CAP,
    Counter,
    atomic_json,
    base,
    defaultdict,
    json,
    load_scope,
    np,
    population,
    pq,
    record,
    require,
    scope_key,
    sha,
    task_rows,
    verify,
)


def main():
    require(not CONTRACT.exists(), f"Already frozen: {CONTRACT}")
    source = json.loads(base.CONTRACT.read_text())
    amendment = base.verify_execution(source)
    bindings = [record(base.CONTRACT)]
    receipts = []
    for ds, dataset in source["datasets"].items():
        for shard in dataset["shards"]:
            path = base.OUTPUT / "receipts" / ds / f"part-{int(shard):04d}.json"
            receipt = json.loads(path.read_text())
            verify(receipt["outputs"])
            require(
                receipt["contract_sha256"] == sha(base.CONTRACT),
                "Wrong extraction contract",
            )
            receipts.append(record(path))
    print(
        json.dumps({"status": "all_source_hashes_verified", "shards": len(receipts)}),
        flush=True,
    )
    scopes, jobs, universes, csv_rows = {}, [], {}, []
    for ds, scope, bits in SCOPES:
        rows, cohort = load_scope(ds, bits, source)
        require(rows, "No rows for " + scope_key(ds, scope))
        groups = sorted({r["group_id"] for r in rows})
        if scope == "pooled":
            universes[ds] = groups
        require(
            set(groups) <= set(universes[ds]),
            "Subset has groups outside pooled universe",
        )
        scan_rows = defaultdict(Counter)
        for r in rows:
            if r["pathology_label"] >= 0:
                scan_rows[r["sample_id"]][r["pathology_label"]] += 1
        cohort.update(
            {
                "groups": len(groups),
                "positive_target_scans": sum(v[1] > 0 for v in scan_rows.values()),
                "negative_only_scans": sorted(
                    sid for sid, v in scan_rows.items() if v[1] == 0
                ),
                "positive_only_scans": sorted(
                    sid for sid, v in scan_rows.items() if v[0] == 0
                ),
                "scan_groups_and_folds": {
                    r["sample_id"]: [r["group_id"], int(r["outer_fold"])] for r in rows
                },
            }
        )
        populations = {}
        for task in ("pathology", "anatomy"):
            selected, labels = task_rows(rows, task, None)
            names = (
                {0: "annotation_negative_control", 1: "finding"}
                if task == "pathology"
                else {i + 1: name for i, name in enumerate(cohort["organ_names"])}
            )
            populations[task] = population(selected, labels, names)
            for cls, value in populations[task]["classes"].items():
                csv_rows.append(
                    {
                        "dataset": ds,
                        "scope": scope,
                        "task": task,
                        "class": cls,
                        **{k: v for k, v in value.items() if k != "fold_rows"},
                    }
                )
            if task != "anatomy" or scope.startswith("pooled"):
                require(
                    not populations[task]["split_support_issues"],
                    f"Insufficient class support for {ds}/{scope}/{task}: {populations[task]['split_support_issues']}",
                )
                jobs.append(
                    {
                        "id": len(jobs),
                        "dataset": ds,
                        "scope": scope,
                        "bits": bits,
                        "task": task,
                        "name": "-".join((ds, scope, task)),
                        "metric": "positive_finding_ap_skill"
                        if task == "pathology"
                        else "class_macro_ap_skill",
                    }
                )
        scopes[scope_key(ds, scope)] = {
            "dataset": ds,
            "scope": scope,
            "bits": bits,
            "cohort": cohort,
            "populations": populations,
        }
        print(
            json.dumps(
                {
                    "status": "scope_frozen",
                    "dataset": ds,
                    "scope": scope,
                    "scans": len(cohort["eligible_scan_ids"]),
                    "groups": len(groups),
                    "pathology_rows": populations["pathology"]["rows"],
                    "positive_prevalence": populations["pathology"]["classes"]["1"][
                        "prevalence"
                    ],
                    "negative_only_scans": len(cohort["negative_only_scans"]),
                }
            ),
            flush=True,
        )
        del rows, selected, labels
    code = [
        REPO / "scripts" / x
        for x in (
            "recovery_protocol.py",
            "recovery_contract.py",
            "recovery_analysis.py",
        )
    ]
    ROOT.mkdir(parents=True, exist_ok=True)
    with (ROOT / "prevalences.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(csv_rows[0]))
        writer.writeheader()
        writer.writerows(csv_rows)
    inventory = {
        "status": "passed",
        "scopes": scopes,
        "bootstrap_group_universes": universes,
    }
    atomic_json(ROOT / "cohort_inventory.json", inventory)
    c = {
        "format": "ctjepa-v3-e4-expanded-positive-v1",
        "status": "frozen_before_new_probe_results",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "code_files": [record(p) for p in code],
        "bindings": bindings
        + [record(ROOT / "cohort_inventory.json"), record(ROOT / "prevalences.csv")],
        "source_receipts": receipts,
        "source_execution_amendment_sha256": amendment,
        "runtime": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pyarrow": pq.__version__
            if hasattr(pq, "__version__")
            else __import__("pyarrow").__version__,
            "sklearn": sklearn.__version__,
        },
        "checkpoint": source["checkpoint"],
        "scopes": scopes,
        "analysis_jobs": jobs,
        "bootstrap_group_universes": universes,
        "protocol": {
            "cohort": "All broad source candidates in scope with at least one eligible pathology target row; retain negative-only scans; no matching eligibility requirement.",
            "pathology": "Pooled union or explicit family; broad-positive bitset; all clean same-parent tokens as negatives; exclude every released annotation from negatives.",
            "atlas": "Kidney, liver, pancreas; kidney/liver-only bridge; colon annotations excluded from negatives but not included as positives.",
            "rex": "2a/2b/2c/2d; same dominant lobe(s) support as source cache, not whole lung.",
            "anatomy": "Labelled pathology/organ-control rows plus original fixed extra-token pool on the same eligible scans; dominant labelled structure, 15 ATLAS/13 ReX classes.",
            "anatomy_family_scopes": "Class distributions only; probe fits are pooled dataset and ATLAS no-pancreas bridge.",
            "prediction_levels": list(LEVELS),
            "task_metric": "Positive-class AP skill for pathology, arithmetic mean of per-class AP skills for anatomy; same metric used for inner C selection.",
            "cv": "Five existing study/patient folds; inner validation is one training fold; preprocessing fitted on inner fit rows or outer train rows respectively.",
            "fit_cap": TRAIN_CAP,
            "test_cap": None,
            "c_grid": [0.01, 0.1, 1.0],
            "fit_sampling": "Proportional group x class strata and inverse inclusion weights; original seed; no class balancing.",
            "bootstrap": {
                "replicates": BOOTSTRAPS,
                "seed": SEED,
                "unit": "ATLAS study; ReX patient",
                "shared_group_draws": True,
                "universe": "All expanded pooled groups per dataset",
                "conditional_on_fitted_oof_predictions": True,
            },
            "ratio_gate": "Teacher-floor gap >0.10, gap 95% interval >0, at least 950 positive-gap bootstrap draws; report weak ratios descriptively, never clip.",
            "interpretation": "Observed decodability and control/cohort sensitivity; prevalence and entropy describe label balance, not intrinsic difficulty or causal information loss.",
        },
    }
    atomic_json(CONTRACT, c)
    print(
        json.dumps(
            {"status": "frozen", "jobs": len(jobs), "contract_sha256": sha(CONTRACT)}
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
