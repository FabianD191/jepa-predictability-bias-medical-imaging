#!/usr/bin/env python3
"""Validate/aggregate refined E6 with distinct support and estimands per view."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from ctjepa.evaluation.e3_replay import stable_seed
from ctjepa.evaluation.e6_refinement import MIN_EVENTS, MIN_PAIRS, sha, write_json
from sklearn.metrics import average_precision_score, roc_auc_score

from scripts.intervention_helpers import _bh, _holm
from scripts.intervention_replay import CACHE, CONTRACT, ROOT, verify_contract

BOOTSTRAPS = 10000


def interval(x):
    return np.quantile(x, [0.025, 0.975]).tolist()


def pvalue(x):
    return min(1.0, 2 * (1 + min(np.sum(x <= 0), np.sum(x >= 0))) / (len(x) + 1))


def validate_rows(rows, meta, contract_sha, check_caches=True):
    assert meta["contract_sha256"] == contract_sha and meta["rows"] == len(rows)
    assert len({r["event_id"] for r in rows}) == len(rows)
    for r in rows:
        rp, rm = set(r["region_tokens_plus"]), set(r["region_tokens_minus"])
        donors, refs = set(r["donor_tokens"]), set(r["reference_pool_tokens"])
        assert (
            len(donors) >= 8 and not donors & refs and not (donors | refs) & (rp | rm)
        )
        tp, tm = set(r["targets_plus"]), set(r["targets_minus"])
        assert (
            len(tp) >= 8 and len(tm) >= 8 and not (tp | tm) & (rp | rm | donors | refs)
        )
        assert set(r["targets_shared"]) == tp & tm
        assert r["region_token_overlap"] == len(rp & rm)
        for field, region in [
            ("reference_tokens_plus", rp),
            ("reference_tokens_minus", rm),
        ]:
            assert len(r[field]) == 8
            for ids in r[field]:
                assert len(ids) == len(set(ids)) == len(region) and set(ids) <= refs
        assert len(r["per_token_change_plus"]) == len(rp) and len(
            r["per_token_change_minus"]
        ) == len(rm)
        assert len(r["mean_replacement_f32"]) == 768 * 4
        seen = set()
        for m in r["measurements"]:
            k = (m["variant"], m["target_scope"], m["draw"])
            assert k not in seen
            seen.add(k)
            for field in [
                "base_plus",
                "base_minus",
                "region_plus",
                "region_minus",
                "norm_plus",
                "norm_minus",
            ]:
                assert np.isfinite(m[field]) and m[field] >= 0
            for field in [
                "reference_plus",
                "reference_minus",
                "reference_norm_plus",
                "reference_norm_minus",
            ]:
                assert m[field] is None or np.isfinite(m[field]) and m[field] >= 0
            if m["variant"] in ("mean", "donor"):
                assert (
                    m["reference_plus"] is not None and m["reference_minus"] is not None
                )
            if m["target_scope"] == "shared":
                assert (
                    len(r["targets_shared"]) >= 8 and m["base_plus"] == m["base_minus"]
                )
            assert (
                0 <= m["alpha_plus"] <= 1.000001 and 0 <= m["alpha_minus"] <= 1.000001
            )
        for scope in ["local"] + (["shared"] if len(r["targets_shared"]) >= 8 else []):
            assert sum(k[0] == "mean" and k[1] == scope for k in seen) == 8
            if r["control_index"] == 0:
                assert sum(k[0] == "donor" and k[1] == scope for k in seen) == 4
                for variant in ["dose_0.25", "dose_0.5", "equal_norm"]:
                    assert (variant, scope, 0) in seen
    for n in meta["numerics"]:
        assert n["identity_max_abs_token_l1"] <= 1e-7
        assert not n["parameters_require_grad"] and not n["parameter_gradients_present"]
    if check_caches:
        # Check geometric exclusions against the stored complete annotation union,
        # rather than trusting only the exclusion code or per-row counters.
        import torch

        by_sample = defaultdict(list)
        for r in rows:
            by_sample[r["sample_id"]].append(r)
        for entry in meta["cache_files"]:
            assert sha(entry["path"]) == entry["sha256"]
            cache = torch.load(entry["path"], map_location="cpu", weights_only=False)
            assert cache["contract_sha256"] == contract_sha
            counts = cache["counts"].numpy()
            annotation = counts[cache["annotation_index"]] > 0
            masks = {m["mask_replay"]: m for m in cache["masks"]}
            for r in by_sample[entry["sample_id"]]:
                mask = masks[r["mask_replay"]]
                ctx = set(mask["context"].tolist())
                tgt = set(mask["target"].tolist())
                assert not ctx & tgt
                roles = cache["sources"][r["pair_id"]]
                denied = annotation | (counts[list(roles.values())] > 0).any(axis=0)
                parent = (
                    cache["supports"][
                        cache["records"][roles[-1]]["support_index"]
                    ].numpy()
                    > 0
                )
                for field in [
                    "donor_tokens",
                    "reference_pool_tokens",
                    "targets_plus",
                    "targets_minus",
                ]:
                    ids = np.asarray(r[field], int)
                    assert not denied[ids].any() and parent[ids].all()
                assert (
                    set(r["donor_tokens"]) <= ctx
                    and set(r["reference_pool_tokens"]) <= ctx
                )
                assert set(r["targets_plus"]) <= tgt and set(r["targets_minus"]) <= tgt


def event_views(rows):
    result = defaultdict(list)
    for r in rows:
        grouped = defaultdict(list)
        for m in r["measurements"]:
            grouped[(m["variant"], m["target_scope"])].append(m)
        for (variant, scope), measurements in grouped.items():
            means = {
                field: float(np.mean([m[field] for m in measurements]))
                for field in [
                    "base_plus",
                    "base_minus",
                    "region_plus",
                    "region_minus",
                    "norm_plus",
                    "norm_minus",
                    "alpha_plus",
                    "alpha_minus",
                ]
            }
            a = means["region_plus"] - means["base_plus"]
            b = means["region_minus"] - means["base_minus"]
            available = all(m["reference_plus"] is not None for m in measurements)
            refs = (
                [
                    float(m["reference_plus"] - m["reference_minus"])
                    for m in measurements
                ]
                if available
                else []
            )
            content_draws = (
                [
                    m["region_plus"]
                    - m["reference_plus"]
                    - m["region_minus"]
                    + m["reference_minus"]
                    for m in measurements
                ]
                if available
                else []
            )
            event = {
                "pair_id": r["pair_id"],
                "group_id": r["group_id"],
                "outer_fold": r["outer_fold"],
                "key": (r["pair_id"], r["mask_replay"], r["mask_family"]),
                "raw": a - b,
                "content": float(np.mean(content_draws)) if available else None,
                "baseline": (means["base_plus"] + means["base_minus"]) / 2,
                "cost_plus": a,
                "cost_minus": b,
                "geometry": float(
                    np.mean(refs) - means["base_plus"] + means["base_minus"]
                )
                if available
                else None,
                "reference_mc_sd": float(np.std(content_draws, ddof=1))
                if len(content_draws) > 1
                else None,
                "reference_first_half": float(
                    np.mean(content_draws[: len(content_draws) // 2])
                )
                if len(content_draws) > 1
                else None,
                "student_plus": r["student_plus"],
                "student_minus": r["student_minus"],
                "tokens_plus": len(r["region_tokens_plus"]),
                "tokens_minus": len(r["region_tokens_minus"]),
                "targets_plus": len(r["targets_plus"])
                if scope == "local"
                else len(r["targets_shared"]),
                "targets_minus": len(r["targets_minus"])
                if scope == "local"
                else len(r["targets_shared"]),
                "distance_plus": r["mean_distance_plus"],
                "distance_minus": r["mean_distance_minus"],
                "rms_plus": means["norm_plus"]
                / np.sqrt(768 * len(r["region_tokens_plus"])),
                "rms_minus": means["norm_minus"]
                / np.sqrt(768 * len(r["region_tokens_minus"])),
                "log_norm_ratio": float(
                    np.log(
                        max(means["norm_plus"], 1e-12) / max(means["norm_minus"], 1e-12)
                    )
                ),
                "norm_difference": means["norm_plus"] - means["norm_minus"],
                "reference_half_change": float(
                    np.mean(content_draws)
                    - np.mean(content_draws[: len(content_draws) // 2])
                )
                if len(content_draws) > 1
                else None,
                "overlap": r["region_token_overlap"],
                "mode": r["mask_family"],
                **means,
            }
            result[(r["category"], r["control_index"], variant, scope)].append(event)
    return result


def retained(events):
    groups = defaultdict(list)
    for e in events:
        groups[e["pair_id"]].append(e)
    groups = {p: v for p, v in groups.items() if len(v) >= MIN_EVENTS}
    return groups


def summarize(events, name):
    pairs = retained(events)
    ids = sorted(pairs)
    if not ids:
        return {"status": "insufficient_support", "pairs": 0, "events": 0}
    fields = [
        "raw",
        "baseline",
        "cost_plus",
        "cost_minus",
        "norm_plus",
        "norm_minus",
        "rms_plus",
        "rms_minus",
        "tokens_plus",
        "tokens_minus",
        "targets_plus",
        "targets_minus",
        "distance_plus",
        "distance_minus",
        "norm_difference",
        "log_norm_ratio",
    ]
    if all(e["content"] is not None for p in ids for e in pairs[p]):
        fields += [
            "content",
            "geometry",
            "reference_mc_sd",
            "reference_first_half",
            "reference_half_change",
        ]
    fields = [
        f for f in fields if all(e.get(f) is not None for p in ids for e in pairs[p])
    ]
    x = np.asarray([[np.mean([e[f] for e in pairs[p]]) for f in fields] for p in ids])
    groups = np.asarray([str(pairs[p][0]["group_id"]) for p in ids])
    unique, inverse = np.unique(groups, return_inverse=True)
    sums = np.zeros((len(unique), len(fields)))
    np.add.at(sums, inverse, x)
    counts = np.bincount(inverse)
    rng = np.random.default_rng(stable_seed("e6-bootstrap", name))
    weights = rng.multinomial(
        len(unique), np.full(len(unique), 1 / len(unique)), size=BOOTSTRAPS
    )
    draws = (weights @ sums) / (weights @ counts)[:, None]
    observed = x.mean(axis=0)
    metrics = {
        f: {
            "mean": float(observed[i]),
            "ci95": interval(draws[:, i]),
            "bootstrap_sign_p": pvalue(draws[:, i]),
        }
        for i, f in enumerate(fields)
    }
    for outcome in ["raw"] + (["content"] if "content" in fields else []):
        a, b = fields.index(outcome), fields.index("baseline")
        ratio = 100 * draws[:, a] / draws[:, b]
        metrics[outcome + "_percent_baseline"] = {
            "mean": float(100 * observed[a] / observed[b]),
            "ci95": interval(ratio),
        }
    if np.all(draws[:, fields.index("cost_minus")] > 1e-8):
        ratio = (
            -100 * draws[:, fields.index("raw")] / draws[:, fields.index("cost_minus")]
        )
        metrics["raw_cost_reduction_percent_control"] = {
            "mean": float(
                -100
                * observed[fields.index("raw")]
                / observed[fields.index("cost_minus")]
            ),
            "ci95": interval(ratio),
        }
    return {
        "status": "estimated"
        if len(ids) >= MIN_PAIRS
        else "descriptive_below_primary_support_gate",
        "pairs": len(ids),
        "groups": len(unique),
        "events": sum(len(v) for v in pairs.values()),
        "support_gate_passed": len(ids) >= MIN_PAIRS,
        "metrics": metrics,
        "pair_event_count_range": [
            min(map(len, pairs.values())),
            max(map(len, pairs.values())),
        ],
    }


def sensitivity_gate(events, name):
    pairs = retained(events)
    ids = sorted(pairs)
    if not ids:
        return {"status": "insufficient_support"}
    score = np.asarray(
        [
            [
                np.mean([e["student_" + role] for e in pairs[p]])
                for role in ("plus", "minus")
            ]
            for p in ids
        ]
    )
    groups = np.asarray([str(pairs[p][0]["group_id"]) for p in ids])
    unique, inv = np.unique(groups, return_inverse=True)
    fold = np.asarray([pairs[p][0]["outer_fold"] for p in ids])
    truth = np.tile([1, 0], len(ids))
    auc = roc_auc_score(truth, score.ravel())
    ap = average_precision_score(truth, score.ravel())
    rng = np.random.default_rng(stable_seed("e6-student", name))
    samples = []
    bygroup = [np.flatnonzero(inv == i) for i in range(len(unique))]
    for _ in range(2000):
        index = np.concatenate(
            [bygroup[i] for i in rng.integers(len(unique), size=len(unique))]
        )
        samples.append(roc_auc_score(np.tile([1, 0], len(index)), score[index].ravel()))
    ci = interval(samples)
    support = {str(f): int(np.sum(fold == f)) for f in np.unique(fold)}
    return {
        "pairs": len(ids),
        "groups": len(unique),
        "auroc": float(auc),
        "ci95": ci,
        "positive_ap": float(ap),
        "positive_ap_skill": float(2 * ap - 1),
        "prevalence": 0.5,
        "paired_concordance": float(
            np.mean((score[:, 0] > score[:, 1]) + 0.5 * (score[:, 0] == score[:, 1]))
        ),
        "fold_pairs": support,
        "gate_passed": len(ids) >= 100
        and min(support.values()) >= 10
        and auc > 0.60
        and ci[0] > 0.55,
        "within_fold_auroc": {
            str(f): float(
                roc_auc_score(
                    np.tile([1, 0], int(np.sum(fold == f))), score[fold == f].ravel()
                )
            )
            for f in np.unique(fold)
        },
    }


def adjusted(events, name):
    pairs = retained(events)
    ids = sorted(pairs)
    if len(ids) < 30:
        return {"status": "insufficient_support"}
    modes = sorted({e["mode"] for v in pairs.values() for e in v})[:-1]
    covariates = []
    outcome = []
    group = []
    for p in ids:
        v = pairs[p]
        outcome.append(np.mean([e["content"] for e in v]))
        group.append(str(v[0]["group_id"]))
        covariates.append(
            [
                np.mean([np.log(e["tokens_plus"] / e["tokens_minus"]) for e in v]),
                np.mean([np.log(e["targets_plus"] / e["targets_minus"]) for e in v]),
                np.mean([(e["distance_plus"] - e["distance_minus"]) / 24 for e in v]),
                np.mean(
                    [
                        np.log(max(e["rms_plus"], 1e-12) / max(e["rms_minus"], 1e-12))
                        for e in v
                    ]
                ),
                *[np.mean([e["mode"] == m for e in v]) for m in modes],
            ]
        )
    x = np.asarray(covariates)
    y = np.asarray(outcome)
    group = np.asarray(group)
    if modes:
        x[:, 4:] -= x[:, 4:].mean(axis=0)
    x = np.c_[np.ones(len(x)), x]
    coefficient = np.linalg.lstsq(x, y, rcond=None)[0]
    unique = np.unique(group)
    bygroup = [np.flatnonzero(group == g) for g in unique]
    rng = np.random.default_rng(stable_seed("e6-adjusted", name))
    samples = []
    for _ in range(2000):
        index = np.concatenate(
            [bygroup[i] for i in rng.integers(len(unique), size=len(unique))]
        )
        samples.append(np.linalg.lstsq(x[index], y[index], rcond=None)[0][0])
    return {
        "pairs": len(ids),
        "groups": len(unique),
        "adjusted_contrast": float(coefficient[0]),
        "ci95": interval(samples),
        "design_rank": int(np.linalg.matrix_rank(x)),
        "design_columns": x.shape[1],
        "covariates": [
            "log token-count ratio",
            "log target-count ratio",
            "distance difference /24mm",
            "log per-feature RMS ratio",
            *[f"centred mask proportion {m}" for m in modes],
        ],
        "interpretation": "Linear pair-level sensitivity at equal count, distance and magnitude covariates and observed mask mix.",
    }


def run(args):
    contract = verify_contract(args.contract)
    contract_sha = sha(args.contract)
    tasks = contract["tasks"]
    if args.pilot:
        tasks = [tasks[i] for i in contract["pilot_task_indices"]]
    rows = []
    parts = []
    numerics = []
    for task in tasks:
        path = (
            args.input_root
            / task["dataset"]
            / "parts"
            / f"part-{task['shard_id']:04d}.parquet"
        )
        q = pq.ParquetFile(path)
        meta = json.loads(q.schema_arrow.metadata[b"ctjepa_e6_refined"])
        assert bool(meta["pilot"]) == bool(args.pilot)
        local = q.read().to_pylist() if q.metadata.num_rows else []
        assert meta["predictor_precision"] == "fp32_no_tf32"
        validate_rows(local, meta, contract_sha)
        rows.extend(local)
        parts.append({"path": str(path), "sha256": sha(path), "rows": len(local)})
        numerics.extend(meta["numerics"])
    assert len({r["event_id"] for r in rows}) == len(rows)
    precision = [n["batch_max_abs_delta_difference"] for n in numerics]
    validation = {
        "status": "passed",
        "contract_sha256": contract_sha,
        "parts": parts,
        "events": len(rows),
        "pilot": args.pilot,
        "numerics": numerics,
        "precision_delta_max": max(precision, default=None),
        "precision_delta_median": float(np.median(precision)) if precision else None,
        "interpretation": "Passed implementation/data checks; scientific support is assessed separately by family and sensitivity.",
    }
    # Outcome-independent numerical tolerances fixed in contract. A failure stops
    # the pilot dependency chain and flags full results for inspection.
    numerical_ok = bool(numerics) and all(
        n["arm_order_max_abs_token_l1"]
        <= contract["numerical_tolerances"]["token_l1_order"]
        and n["base_batch_max_abs_token_l1"]
        <= contract["numerical_tolerances"]["token_l1_order"]
        and n["batch_max_abs_delta_difference"]
        <= contract["numerical_tolerances"]["fp32_delta"]
        for n in numerics
    )
    validation["numerical_gate_passed"] = numerical_ok
    args.output.mkdir(parents=True, exist_ok=True)
    write_json(args.output / "validation.json", validation)
    if not numerical_ok:
        raise RuntimeError(
            "numerical gate failed; inspect validation.json before further jobs"
        )
    if args.pilot:
        assert len(rows) > 0
        views = event_views(rows)
        smoke = {
            str(k): {
                "events": len(v),
                "mean_raw": float(np.mean([e["raw"] for e in v])),
                "mean_content": None
                if v[0]["content"] is None
                else float(np.mean([e["content"] for e in v])),
            }
            for k, v in views.items()
        }
        write_json(args.output / "pilot_descriptives.json", smoke)
        print(
            json.dumps(
                {"status": "pilot_passed", "events": len(rows), "parts": len(parts)}
            )
        )
        return
    report = {
        "format": "ctjepa-e6-refined-analysis-v1",
        "contract_sha256": contract_sha,
        "validation_sha256": sha(args.output / "validation.json"),
        "bootstrap_replicates": BOOTSTRAPS,
        "families": {},
    }
    views = event_views(rows)
    for ds, categories in contract["scope"].items():
        for category in categories:
            name = ds + ":" + category
            primary = views.get((category, 0, "mean", "local"), [])
            family = {
                "primary": summarize(primary, name),
                "student_sensitivity": sensitivity_gate(primary, name),
                "variants": {},
            }
            for (cat, ctrl, variant, scope), ev in views.items():
                if cat == category:
                    family["variants"][f"control_{ctrl}:{variant}:{scope}"] = summarize(
                        ev, name + f":{ctrl}:{variant}:{scope}"
                    )
            shared = views.get((category, 0, "mean", "shared"), [])
            shared_keys = {e["key"] for e in shared}
            family["local_on_shared_target_event_support"] = summarize(
                [e for e in primary if e["key"] in shared_keys],
                name + ":local_shared_support",
            )
            family["token_disjoint"] = summarize(
                [e for e in primary if e["overlap"] == 0], name + ":token_disjoint"
            )
            family["adjusted_geometry_magnitude"] = adjusted(primary, name)
            family["available_original_pairs"] = sum(
                p["dataset"] == ds and p["category"] == category
                for p in contract["cohort"]
            )
            family["event_mask_counts"] = dict(Counter(e["mode"] for e in primary))
            family["token_overlap_event_fraction"] = (
                float(np.mean([e["overlap"] > 0 for e in primary])) if primary else None
            )
            report["families"][name] = family
            print(
                json.dumps(
                    {
                        "family": name,
                        "primary": family["primary"],
                        "student": family["student_sensitivity"],
                    }
                ),
                flush=True,
            )
    for ds, method in [("atlas", _holm), ("rex", _bh)]:
        p = {
            name: f["primary"]["metrics"]["content"]["bootstrap_sign_p"]
            for name, f in report["families"].items()
            if name.startswith(ds + ":") and f["primary"].get("support_gate_passed")
        }
        # Keep all predefined families in multiplicity even when support fails.
        all_p = {
            ds + ":" + cat: p.get(ds + ":" + cat, 1.0) for cat in contract["scope"][ds]
        }
        for name, value in method(all_p).items():
            report["families"][name]["primary"]["multiplicity_adjusted_p"] = value
    report["status"] = "completed"
    write_json(args.output / "report.json", report)
    import csv

    flat = []
    text = [
        "**Refined E6 results: computationally complete; scientific interpretation requires review.**",
        "",
        "| Family | Pairs | Student AUROC | Reference-subtracted contrast [95% CI] | Contrast / baseline (%) |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, family in report["families"].items():
        primary = family["primary"]
        metric = primary.get("metrics", {}).get("content")
        if metric:
            scaled = primary["metrics"]["content_percent_baseline"]["mean"]
            text.append(
                f"| {name} | {primary['pairs']} | {family['student_sensitivity'].get('auroc', float('nan')):.3f} | {metric['mean']:.6f} [{metric['ci95'][0]:.6f}, {metric['ci95'][1]:.6f}] | {scaled:.3f} |"
            )
        for variant, result in {
            "primary": primary,
            **family["variants"],
            "token_disjoint": family["token_disjoint"],
        }.items():
            for endpoint in ["raw", "content"]:
                m = result.get("metrics", {}).get(endpoint)
                if m:
                    flat.append(
                        {
                            "family": name,
                            "view": variant,
                            "endpoint": endpoint,
                            "pairs": result["pairs"],
                            "groups": result["groups"],
                            "events": result["events"],
                            "mean": m["mean"],
                            "ci_low": m["ci95"][0],
                            "ci_high": m["ci95"][1],
                            "support_gate": result["support_gate_passed"],
                        }
                    )
    if flat:
        with (args.output / "sensitivity_summary.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(flat[0]))
            writer.writeheader()
            writer.writerows(flat)
    text += [
        "",
        "Inspect support, student sensitivity, shared targets, token disjointness, perturbation magnitude/dose, alternative controls/replacements and numerical precision before drawing a manuscript conclusion. A null or opposite result is scientifically reportable; the expected negative sign is not a validity gate.",
        "",
    ]
    (args.output / "results_overview.md").write_text("\n".join(text))
    print(
        json.dumps(
            {"status": report["status"], "report": str(args.output / "report.json")}
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--contract", type=Path, default=CONTRACT)
    p.add_argument("--input-root", type=Path, default=CACHE / "events")
    p.add_argument("--output", type=Path, default=ROOT)
    p.add_argument("--pilot", action="store_true")
    run(p.parse_args())
