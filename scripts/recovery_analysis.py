#!/usr/bin/env python3
"""Expanded E4 probe fits, positive-finding scoring, and paired group uncertainty."""

import argparse
import csv
from datetime import datetime, timezone

from sklearn.metrics import roc_auc_score

from scripts.recovery_fit_helpers import _align, _baseline_design, _feature_design
from scripts.recovery_protocol import (
    BOOTSTRAPS,
    CACHE,
    CONTRACT,
    LEVELS,
    ROOT,
    SCOPES,
    SEED,
    TRAIN_CAP,
    ClassScorer,
    atomic_json,
    base,
    finite,
    hashlib,
    interval,
    json,
    key_hash,
    load_scope,
    metric_skill,
    np,
    pq,
    primary_values,
    record,
    require,
    row_key,
    scope_key,
    sha,
    split_support,
    task_rows,
    training_sample,
    verify,
    verify_run,
    write_rows,
)
from scripts.recovery_scoring_helpers import fit_model
from scripts.recovery_sensitivity_helpers import _rich_position_design


def crossfit(builder, labels, groups, folds, keys, task, cap=TRAIN_CAP):
    classes = np.unique(labels)
    require(
        not split_support(labels, folds),
        "Missing class in a train/validation partition",
    )
    probabilities = np.full((len(labels), len(classes)), np.nan)
    logs = {}
    for outer in sorted(set(folds)):
        train = np.flatnonzero(folds != outer)
        test = np.flatnonzero(folds == outer)
        inner_folds = sorted(set(folds[train]))
        inner = inner_folds[SEED % len(inner_folds)]
        fit = train[folds[train] != inner]
        validate = train[folds[train] == inner]
        selected, weights = training_sample(
            fit, groups, labels, keys, limit=cap, seed=SEED
        )
        design = builder(fit)
        scores = {}
        inner_iterations = {}
        for penalty in (0.01, 0.1, 1.0):
            model = fit_model(design, labels, selected, weights, penalty)
            scores[penalty] = metric_skill(
                labels[validate],
                _align(model, design[validate], classes),
                classes,
                task,
            )
            inner_iterations[penalty] = model.n_iter_.tolist()
        require(
            all(np.isfinite(list(scores.values()))), "Nonfinite inner selection score"
        )
        best = max(scores, key=scores.get)
        del design
        design = builder(train)
        selected, weights = training_sample(
            train, groups, labels, keys, limit=cap, seed=SEED
        )
        model = fit_model(design, labels, selected, weights, best)
        probabilities[test] = _align(model, design[test], classes)
        log = {
            "c": best,
            "inner_fold": int(inner),
            "inner_scores": scores,
            "inner_iterations": inner_iterations,
            "eligible_train_rows": len(train),
            "fitted_train_rows": len(selected),
            "test_rows": len(test),
            "train_groups": len(set(groups[train])),
            "test_groups": len(set(groups[test])),
            "fitted_row_sha256": hashlib.sha256(
                "\n".join(keys[i] for i in selected).encode()
            ).hexdigest(),
            "iterations": model.n_iter_.tolist(),
            "class_distribution": {
                str(cls): {
                    "train_prevalence": float(np.mean(labels[train] == cls)),
                    "test_prevalence": float(np.mean(labels[test] == cls)),
                    "fitted_rows": int(np.sum(labels[selected] == cls)),
                    "fitted_weighted_prevalence": float(
                        np.average(labels[selected] == cls, weights=weights)
                    ),
                }
                for cls in classes
            },
        }
        for item in log["class_distribution"].values():
            require(
                np.isclose(
                    item["train_prevalence"], item["fitted_weighted_prevalence"]
                ),
                "Training prior not restored",
            )
        logs[str(outer)] = finite(log)
        print(
            json.dumps(
                {
                    "status": "fold_complete",
                    "task": task,
                    "outer": int(outer),
                    "c": best,
                    "fitted_rows": len(selected),
                }
            ),
            flush=True,
        )
        del design
    require(
        np.isfinite(probabilities).all() and np.allclose(probabilities.sum(1), 1),
        "Incomplete OOF predictions",
    )
    return probabilities, classes, logs


def summarize(labels, predictions, classes, groups, universe, task):
    lookup = {g: i for i, g in enumerate(universe)}
    group_index = np.asarray([lookup[g] for g in groups])
    rng = np.random.default_rng(SEED)
    draws = rng.multinomial(
        len(universe), np.full(len(universe), 1 / len(universe)), size=BOOTSTRAPS
    )
    levels, reps = {}, {}
    for level, probabilities in predictions.items():
        scorer = ClassScorer(labels, probabilities, classes)
        observed = scorer(np.ones(len(labels)))
        point = float(primary_values(observed, classes, task))
        require(
            np.isclose(point, metric_skill(labels, probabilities, classes, task)),
            "Scorer differs from sklearn",
        )
        samples = np.asarray([scorer(draw[group_index]) for draw in draws])
        values = primary_values(samples, classes, task)
        reps[level] = values
        per_class = {}
        for j, cls in enumerate(classes):
            per_class[str(cls)] = {
                "prevalence": observed[j, 2],
                "prevalence_ci95": interval(samples[:, j, 2]),
                "ap": observed[j, 0],
                "ap_ci95": interval(samples[:, j, 0]),
                "skill": observed[j, 1],
                "skill_ci95": interval(samples[:, j, 1]),
                "auroc": roc_auc_score(labels == cls, probabilities[:, j]),
            }
        levels[level] = {
            "skill": point,
            "skill_ci95": interval(values),
            "valid_bootstraps": int(np.isfinite(values).sum()),
            "per_class": per_class,
            "two_class_macro_skill_diagnostic": float(observed[:, 1].mean())
            if task == "pathology"
            else None,
            "_skill_replicates": finite(values),
        }
        print(
            json.dumps({"status": "bootstrap_complete", "level": level, "task": task}),
            flush=True,
        )
    ratios = {}
    for floor in ("baseline", "rich_baseline"):
        gap = levels["teacher"]["skill"] - levels[floor]["skill"]
        delta = levels["predicted"]["skill"] - levels[floor]["skill"]
        gaps = reps["teacher"] - reps[floor]
        numerators = reps["predicted"] - reps[floor]
        rho = np.divide(
            numerators, gaps, out=np.full(BOOTSTRAPS, np.nan), where=gaps > 1e-9
        )
        ci = interval(gaps)
        valid = int(np.isfinite(rho).sum())
        ratios[floor] = {
            "rho": delta / gap if gap > 1e-9 else None,
            "rho_ci95": interval(rho),
            "floor_to_ceiling_gap": gap,
            "gap_ci95": ci,
            "prediction_above_floor": delta,
            "prediction_above_floor_ci95": interval(numerators),
            "valid_ratio_bootstraps": valid,
            "estimable": bool(
                gap > 0.1 and ci[0] is not None and ci[0] > 0 and valid >= 950
            ),
            "_rho_replicates": finite(rho),
        }
    return finite({"levels": levels, "recoverability": ratios})


def run(job_id):
    c, source = verify_run()
    spec = c["analysis_jobs"][job_id]
    name = spec["name"]
    path = ROOT / "analyses" / name / "report.json"
    large = CACHE / "analyses" / name
    if path.exists():
        done = json.loads(path.read_text())
        require(done["contract_sha256"] == sha(CONTRACT), "Existing contract mismatch")
        verify(done["outputs"])
        print(json.dumps({"status": "already_complete", "name": name}))
        return
    raw, cohort = load_scope(spec["dataset"], spec["bits"], source, features=True)
    rows, labels = task_rows(raw, spec["task"], None)
    del raw
    expected = c["scopes"][scope_key(spec["dataset"], spec["scope"])]["populations"][
        spec["task"]
    ]
    digest = key_hash(rows)
    require(
        digest == expected["keys_sha256"] and len(rows) == expected["rows"],
        "Population differs from census",
    )
    groups = np.asarray([r["group_id"] for r in rows])
    folds = np.asarray([r["outer_fold"] for r in rows])
    keys = [row_key(r) for r in rows]
    require(len(set(keys)) == len(keys), "Duplicate token/mask row")
    for group in set(groups):
        require(len(set(folds[groups == group])) == 1, "Group crosses folds")
    p = np.stack(
        [np.frombuffer(r.pop("predicted_feature_f16"), "<f2") for r in rows]
    ).astype(np.float32)
    t = np.stack(
        [np.frombuffer(r.pop("teacher_feature_f16"), "<f2") for r in rows]
    ).astype(np.float32)
    require(
        p.shape == t.shape == (len(rows), 768)
        and np.isfinite(p).all()
        and np.isfinite(t).all(),
        "Invalid source features",
    )
    builders = {
        "baseline": lambda train: _baseline_design(rows, train),
        "predicted": lambda train: _feature_design(p, train),
        "teacher": lambda train: _feature_design(t, train),
        "rich_baseline": lambda train: _rich_position_design(rows, train),
    }
    predictions, logs = {}, {}
    for level, builder in builders.items():
        output = large / (level + ".parquet")
        if output.exists():
            meta = json.loads(pq.ParquetFile(output).schema_arrow.metadata[base.META])
            require(
                meta["contract_sha256"] == sha(CONTRACT)
                and meta["keys_sha256"] == digest
                and meta["spec"] == spec,
                "Resume provenance mismatch",
            )
            predictions[level] = np.asarray(
                pq.read_table(output, columns=["probabilities"]).column(0).to_pylist()
            )
            logs[level] = meta["fit_log"]
            classes = np.asarray(meta["classes"])
        else:
            print(
                json.dumps(
                    {
                        "status": "fitting",
                        "name": name,
                        "level": level,
                        "rows": len(rows),
                    }
                ),
                flush=True,
            )
            probabilities, classes, fit_log = crossfit(
                builder, labels, groups, folds, keys, spec["task"]
            )
            predictions[level] = probabilities
            logs[level] = fit_log
            write_rows(
                output,
                [
                    {
                        "sample_id": r["sample_id"],
                        "token": r["token"],
                        "mask_replay": r["mask_replay"],
                        "group_id": r["group_id"],
                        "outer_fold": r["outer_fold"],
                        "label": int(label),
                        "probabilities": prob.tolist(),
                    }
                    for r, label, prob in zip(rows, labels, probabilities)
                ],
                {
                    "contract_sha256": sha(CONTRACT),
                    "spec": spec,
                    "level": level,
                    "classes": classes.tolist(),
                    "fit_log": fit_log,
                    "keys_sha256": digest,
                },
            )
    result = summarize(
        labels,
        predictions,
        classes,
        groups,
        c["bootstrap_group_universes"][spec["dataset"]],
        spec["task"],
    )
    result.update(
        {
            "status": "passed",
            "spec": spec,
            "contract_sha256": sha(CONTRACT),
            "population": expected,
            "classes": classes.tolist(),
            "keys_sha256": digest,
            "fit_log": logs,
            "outputs": [record(large / (level + ".parquet")) for level in LEVELS],
        }
    )
    atomic_json(path, result)
    print(
        json.dumps(
            {
                "status": "complete",
                "name": name,
                "rho": result["recoverability"]["baseline"],
            }
        ),
        flush=True,
    )


def reduce_reports():
    c, _ = verify_run()
    analyses = {}
    for spec in c["analysis_jobs"]:
        r = json.loads((ROOT / "analyses" / spec["name"] / "report.json").read_text())
        require(
            r["status"] == "passed"
            and r["contract_sha256"] == sha(CONTRACT)
            and r["spec"] == spec,
            "Incomplete analysis",
        )
        verify(r["outputs"])
        analyses[spec["name"]] = r
    comparisons = []

    def compare(left, right, reason, identical=False):
        l, r = analyses[left], analyses[right]
        if identical:
            require(l["keys_sha256"] == r["keys_sha256"], "Analysis rows differ")
        for floor in ("baseline", "rich_baseline"):
            a, b = l["recoverability"][floor], r["recoverability"][floor]
            x = np.asarray(a["_rho_replicates"], dtype=float)
            y = np.asarray(b["_rho_replicates"], dtype=float)
            valid = np.isfinite(x) & np.isfinite(y)
            comparisons.append(
                {
                    "left": left,
                    "right": right,
                    "reason": reason,
                    "floor": floor,
                    "identical_rows": identical,
                    "rho_difference": a["rho"] - b["rho"]
                    if a["rho"] is not None and b["rho"] is not None
                    else None,
                    "ci95": interval((x - y)[valid]),
                    "valid_paired_bootstraps": int(valid.sum()),
                    "estimable": a["estimable"] and b["estimable"],
                }
            )

    for ds, scope, bits in SCOPES:
        prefix = scope_key(ds, scope)
        if scope.startswith("pooled"):
            compare(
                prefix + "-anatomy",
                prefix + "-pathology",
                "anatomy_minus_pathology_different_rows",
            )
    for task in ("pathology", "anatomy"):
        compare(
            "atlas-pooled-" + task,
            "atlas-pooled_no_pancreas-" + task,
            "adding_pancreas_changes_scope_and_cohort",
        )
    report = {
        "status": "passed",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "contract_sha256": sha(CONTRACT),
        "analyses": analyses,
        "paired_comparisons": finite(comparisons),
    }
    atomic_json(ROOT / "report.json", report)
    summary = []
    for name, r in analyses.items():
        for floor in ("baseline", "rich_baseline"):
            x = r["recoverability"][floor]
            summary.append(
                {
                    "dataset": r["spec"]["dataset"],
                    "scope": r["spec"]["scope"],
                    "task": r["spec"]["task"],
                    "floor": floor,
                    "rows": r["population"]["rows"],
                    "scans": r["population"]["scans"],
                    "groups": r["population"]["groups"],
                    "skill_baseline": r["levels"][floor]["skill"],
                    "skill_prediction": r["levels"]["predicted"]["skill"],
                    "skill_teacher": r["levels"]["teacher"]["skill"],
                    "gap": x["floor_to_ceiling_gap"],
                    "rho": x["rho"],
                    "rho_ci_low": x["rho_ci95"][0],
                    "rho_ci_high": x["rho_ci95"][1],
                    "estimable": x["estimable"],
                }
            )
    with (ROOT / "summary.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    print(
        json.dumps(
            {
                "status": "complete",
                "analyses": len(analyses),
                "comparisons": len(comparisons),
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job-id", type=int)
    parser.add_argument("--reduce", action="store_true")
    args = parser.parse_args()
    if args.reduce:
        reduce_reports()
    else:
        require(args.job_id is not None, "Specify a job ID")
        run(args.job_id)
