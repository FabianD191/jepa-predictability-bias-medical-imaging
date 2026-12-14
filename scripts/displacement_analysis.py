#!/usr/bin/env python3
"""E5 audit and calibration on frozen six-family matched-region caches.

No neural-network pass, axis refit, kappa analysis, or manuscript modification.
Freeze the specification, run one CPU job per dataset, then reduce.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from scripts import displacement_axes as old
from scripts import displacement_controls as ctrl

REPO = Path(__file__).resolve().parents[1]
ROOT = REPO / "results/evaluation/displacement"
CACHE = Path("data/analysis/displacement")
CONTRACT = ROOT / "analysis_contract.json"
BOOTSTRAPS = 1000
AXES = 4096
SEED = 20260911
FAMILIES = [(ds, cat) for ds in old.SCOPE for cat in old.SCOPE[ds]]


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def record(path):
    p = Path(path).resolve()
    return {"path": str(p), "bytes": p.stat().st_size, "sha256": sha(p)}


def serial(x):
    if isinstance(x, dict):
        return {str(k): serial(v) for k, v in x.items()}
    if isinstance(x, (tuple, list, np.ndarray)):
        return [serial(v) for v in x]
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.bool_,)):
        return bool(x)
    if isinstance(x, (np.floating, float)):
        return float(x) if np.isfinite(x) else None
    return x


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name("." + path.name + ".partial")
    tmp.write_text(json.dumps(serial(value), indent=2, sort_keys=True) + "\n")
    tmp.replace(path)


def verify(records):
    for r in records:
        require(sha(r["path"]) == r["sha256"], "Changed input: " + r["path"])


def freeze():
    require(not CONTRACT.exists(), "A frozen E5 contract already exists")
    bindings = [
        old.PRIMARY_DIRECTIONS,
        ctrl.DIRECTIONS,
        old.ROOT / "control_robustness/analysis_contract.json",
        old.ROOT / "phase3_manuscript/e3b_pu/teacher_gate.json",
    ]
    code = [
        Path(__file__),
        Path(old.__file__),
        Path(ctrl.__file__),
        REPO / "src/ctjepa/evaluation/displacement.py",
    ]
    sources = {}
    for ds, n in old.PARTS.items():
        sources[ds] = []
        for base in (
            old.TEACHER_PARTS[ds] / ds / "parts",
            old.TARGET_PARTS / ds / "parts",
            ctrl.FEATURES / ds / "parts",
            ctrl.AUDIT / ds / "parts",
        ):
            paths = sorted(base.glob("*.parquet"))
            require(
                len(paths) == n,
                f"Expected {n} source shards at {base}, found {len(paths)}",
            )
            sources[ds].extend(record(p) for p in paths)
        print(
            json.dumps(
                {"status": "source_bound", "dataset": ds, "files": len(sources[ds])}
            ),
            flush=True,
        )
    write(
        CONTRACT,
        {
            "status": "frozen_before_new_E5_results",
            "created_date": "2026-09-11",
            "bindings": [record(p) for p in bindings],
            "code": [record(p) for p in code],
            "sources": sources,
            "protocol": {
                "cohort": "Original six matched-region families; primary pairs unchanged. Control sensitivities use existing cached alternatives only.",
                "estimands": "Original origin-constrained OLS shrinkage and signed teacher-gap-weighted displacements; rho=1-Dplus-Dminus on identical pairs.",
                "swaps": "Check (-x,y), (x,-y), (-x,-y); only one-sided swaps reverse slope. An algebraic check, not inferential evidence.",
                "controls": "Original plus three alternatives; legacy-subset, alternative-1 and consensus frozen cross-fitted teacher axes.",
                "control_populations": "Evaluate all 72 control/axis cells, then also use primary-cohort pair IDs with masks common to all four controls; no axis refit.",
                "generic_reference": "Exact vector slope sum dot(deltaT,deltaP)/sum norm(deltaT)^2, the isotropic ratio of expected quadratic forms; not the mean of axis slopes.",
                "random_distribution": f"{AXES} independent sets of unit isotropic axes, one axis per outer fold; same bank across families. Compute each slope separately.",
                "random_summary": "Mean, median, 2.5/97.5 percentiles and descriptive rank. Separate paired group CI for pathology-minus-bank-mean. Never average direction vectors.",
                "monte_carlo": "Eight independent blocks of 512 axes; report block means/quantiles and MCSE. Flag mean MCSE >0.002 or endpoint MCSE >0.01.",
                "uncertainty": f"{BOOTSTRAPS} patient/study bootstrap replicates conditional on fixed axes and saved mask draws; no claim of re-fit or pretraining uncertainty.",
                "multiplicity": "Holm across six primary pathology-minus-vector comparisons; primary bank-mean comparison a sensitivity. Control-cell intervals descriptive and pointwise.",
                "stability": "Teacher-contrast energy, effective group count, maximum group leverage and leave-one-group-out slopes.",
                "seed": SEED,
                "random_axes": AXES,
                "bootstrap_replicates": BOOTSTRAPS,
            },
        },
    )
    print(
        json.dumps({"status": "frozen", "contract_sha256": sha(CONTRACT)}), flush=True
    )


def interval(values):
    return np.quantile(values, [0.025, 0.975]).tolist()


def bootstrap_weights(groups, seed=SEED, count=BOOTSTRAPS):
    unique, inverse = np.unique(groups, return_inverse=True)
    rng = np.random.default_rng(seed)
    w = rng.multinomial(
        len(unique), np.full(len(unique), 1 / len(unique)), size=count
    ).astype(float)
    return unique, inverse, w


def grouped(values, inverse, count):
    out = np.zeros((count,) + values.shape[1:])
    np.add.at(out, inverse, values)
    return out


def ratio_stats(numerator, denominator, inverse, weights):
    gn = grouped(np.asarray(numerator), inverse, weights.shape[1])
    gd = grouped(np.asarray(denominator), inverse, weights.shape[1])
    denom = weights @ gd
    require(np.all(denom > 1e-20), "Undefined bootstrap ratio")
    samples = (weights @ gn) / denom
    return float(np.sum(gn) / np.sum(gd)), samples, gn, gd


def axis_metrics(pack, axes, seed=SEED):
    t = np.einsum("nrd,nd->nr", pack["teacher_role"], axes)
    p = np.einsum("nrd,nd->nr", pack["predicted_role"], axes)
    x = t[:, 0] - t[:, 1]
    y = p[:, 0] - p[:, 1]
    den = x * x
    unique, inv, w = bootstrap_weights(pack["groups"], seed)
    slope, rs, gn, gd = ratio_stats(x * y, den, inv, w)
    dp, ps, _, _ = ratio_stats(x * (t[:, 0] - p[:, 0]), den, inv, w)
    dm, ms, _, _ = ratio_stats(x * (p[:, 1] - t[:, 1]), den, inv, w)
    require(np.isclose(slope, 1 - dp - dm, atol=1e-12), "Displacement identity failed")
    require(
        np.allclose(rs, 1 - ps - ms, atol=1e-10),
        "Bootstrap displacement identity failed",
    )
    u = pack["teacher_contrast"]
    v = pack["predicted_contrast"]
    generic, gs, _, _ = ratio_stats(
        np.einsum("nd,nd->n", u, v), np.sum(u * u, axis=1), inv, w
    )
    delta = rs - gs
    # Finite-resample two-sided tail summary with add-one resolution, not p=0.
    pval = min(
        1.0,
        2
        * min(
            (np.sum(delta <= 0) + 1) / (len(delta) + 1),
            (np.sum(delta >= 0) + 1) / (len(delta) + 1),
        ),
    )
    loo = (gn.sum() - gn) / (gd.sum() - gd)
    out = {
        "pairs": len(x),
        "groups": len(unique),
        "fold_counts": {
            int(f): int(np.sum(np.asarray(pack["folds"]) == f))
            for f in np.unique(pack["folds"])
        },
        "slope": slope,
        "slope_ci95": interval(rs),
        "D_plus": dp,
        "D_plus_ci95": interval(ps),
        "D_minus": dm,
        "D_minus_ci95": interval(ms),
        "asymmetry": dp - dm,
        "asymmetry_ci95": interval(ps - ms),
        "identity_max_error": float(
            max(abs(slope + dp + dm - 1), np.max(np.abs(rs + ps + ms - 1)))
        ),
        "vector_generic": generic,
        "vector_generic_ci95": interval(gs),
        "pathology_minus_vector": slope - generic,
        "pathology_minus_vector_ci95": interval(delta),
        "pathology_minus_vector_bootstrap_p": pval,
        "teacher_energy": float(den.sum()),
        "positive_teacher_gap_fraction": float(np.mean(x > 0)),
        "near_zero_teacher_gap_pairs": int(np.sum(np.abs(x) <= 1e-9)),
        "effective_groups_by_teacher_energy": float(gd.sum() ** 2 / np.sum(gd * gd)),
        "max_group_teacher_energy_fraction": float(gd.max() / gd.sum()),
        "leave_one_group_out_slope_range": [float(loo.min()), float(loo.max())],
        "_slope_replicates": rs,
        "_D_plus_replicates": ps,
        "_D_minus_replicates": ms,
        "_asymmetry_replicates": ps - ms,
        "_vector_replicates": gs,
    }
    return out, (x, y), (inv, w)


def random_distribution(pack, primary, boot, count=AXES):
    u, v = pack["teacher_contrast"], pack["predicted_contrast"]
    folds = np.asarray(pack["folds"])
    x = np.empty((len(u), count))
    y = np.empty_like(x)
    for fold in np.unique(folds):
        rng = np.random.default_rng(SEED + 1009 * int(fold))
        bank = rng.normal(size=(count, u.shape[1]))
        bank /= np.linalg.norm(bank, axis=1, keepdims=True)
        idx = np.flatnonzero(folds == fold)
        x[idx] = u[idx] @ bank.T
        y[idx] = v[idx] @ bank.T
    den = x * x
    num = x * y
    slopes = num.sum(axis=0) / den.sum(axis=0)
    inv, w = boot
    gn = grouped(num, inv, w.shape[1])
    gd = grouped(den, inv, w.shape[1])
    # Blocked matrix multiplication avoids a large bootstrap x axis temporary.
    mean_samples = np.zeros(len(w))
    for start in range(0, count, 256):
        d = w @ gd[:, start : start + 256]
        require(np.all(d > 1e-20), "Random-axis zero denominator")
        mean_samples += ((w @ gn[:, start : start + 256]) / d).sum(axis=1) / count
    block_values = np.array(
        [
            [np.mean(b), *np.quantile(b, [0.025, 0.975])]
            for b in np.array_split(slopes, 8)
        ]
    )
    mcse = block_values.std(axis=0, ddof=1) / np.sqrt(8)
    delta = primary["_slope_replicates"] - mean_samples
    return {
        "axes": count,
        "mean": float(slopes.mean()),
        "median": float(np.median(slopes)),
        "axis_percentile_95": interval(slopes),
        "axis_sd": float(slopes.std(ddof=1)),
        "mean_ci95_group_bootstrap": interval(mean_samples),
        "pathology_minus_mean": float(primary["slope"] - slopes.mean()),
        "pathology_minus_mean_ci95": interval(delta),
        "fraction_axes_below_pathology": float(np.mean(slopes < primary["slope"])),
        "teacher_energy_quantiles": np.quantile(
            den.sum(axis=0), [0, 0.025, 0.5, 0.975, 1]
        ),
        "pathology_energy_over_mean_random_energy": float(
            primary["teacher_energy"] / den.sum(axis=0).mean()
        ),
        "block_summaries_mean_low_high": block_values,
        "mcse_mean_low_high": mcse,
        "mc_stable": bool(mcse[0] <= 0.002 and max(mcse[1:]) <= 0.01),
        "values": slopes,
        "_mean_replicates": mean_samples,
    }


def check_rows(rows, comparisons=False):
    events = defaultdict(lambda: defaultdict(set))
    metadata = {}
    for r in rows:
        pair = r["pair_id"]
        meta = (r["sample_id"], r["group_id"], int(r["outer_fold"]), r["category"])
        require(pair not in metadata or metadata[pair] == meta, "Pair metadata changed")
        metadata[pair] = meta
        c = r["comparison_control_label"] if comparisons else "primary"
        mask = events[(pair, c)][r["region_kind"]]
        require(r["mask_replay"] not in mask, "Duplicate pair/control/role/mask")
        mask.add(r["mask_replay"])
    incomplete = 0
    for roles in events.values():
        if set(roles) != set(old.ROLES):
            incomplete += 1
            continue
        require(
            roles["pathology"] == roles["normal_control"],
            "Roles have different mask replays",
        )
    return events, {
        "pair_control_groups": len(events),
        "incomplete_pairs": incomplete,
        "paired_roles_share_masks": True,
    }


def common_masks(events, allowed):
    result = {}
    for pair in sorted(allowed):
        sets = []
        for control in ctrl.CONTROLS:
            roles = events.get((pair, control), {})
            sets.append(
                roles.get("pathology", set()) & roles.get("normal_control", set())
            )
        common = set.intersection(*sets)
        if common:
            result[pair] = common
    return result


def save_pack(name, pack):
    CACHE.mkdir(parents=True, exist_ok=True)
    p = CACHE / (name + ".npz")
    np.savez_compressed(p, **{k: v for k, v in pack.items() if k != "pairs"})
    return record(p)


def dataset(ds):
    c = json.loads(CONTRACT.read_text())
    verify(c["bindings"] + c["code"])
    verify(c["sources"][ds])
    output = ROOT / (ds + ".json")
    require(not output.exists(), "Dataset result already exists")
    primary = np.load(old.PRIMARY_DIRECTIONS)
    control_axes = np.load(ctrl.DIRECTIONS)
    teachers, _ = old._load_teacher(ds)
    rows, pred, _ = old._load_target(ds)
    teacher = np.asarray(
        [teachers[(r["sample_id"], r["pair_id"], r["region_kind"])] for r in rows],
        dtype=float,
    )
    events, row_audit = check_rows(rows)
    packs = {}
    families = {}
    pack_records = []
    for cat in old.SCOPE[ds]:
        idx = np.array([i for i, r in enumerate(rows) if r["category"] == cat])
        pack = old._pair_matrices([rows[i] for i in idx], pred[idx], teacher[idx])
        packs[cat] = pack
        axes = old._axis_matrix(primary, ds, pack["categories"], pack["folds"])
        result, (x, y), boot = axis_metrics(pack, axes)
        swap = {
            "teacher_only": old.shrinkage_slope(-x, y),
            "prediction_only": old.shrinkage_slope(x, -y),
            "both": old.shrinkage_slope(-x, -y),
            "original_operation": "shrinkage_slope(-x, y)",
        }
        require(
            np.isclose(swap["teacher_only"], -result["slope"])
            and np.isclose(swap["prediction_only"], -result["slope"])
            and np.isclose(swap["both"], result["slope"]),
            "Swap identity failed",
        )
        random = random_distribution(pack, result, boot)
        families[cat] = {
            "primary": result,
            "algebraic_checks": {"role_swap": swap},
            "random_distribution": random,
            "full_controls": {},
            "controls": {},
            "common_controls": {},
        }
        pack_records.append(save_pack(f"{ds}-{cat}-primary", pack))
        print(
            json.dumps(
                {
                    "status": "primary_complete",
                    "dataset": ds,
                    "family": cat,
                    "slope": result["slope"],
                    "generic": result["vector_generic"],
                    "random_mean": random["mean"],
                    "mc_stable": random["mc_stable"],
                }
            ),
            flush=True,
        )
    del teacher, pred, rows, teachers
    teachers = ctrl._teacher(ds)
    audit = ctrl._audit(ds)
    events, control_row_audit = check_rows(audit, True)
    for cat in old.SCOPE[ds]:
        allowed = set(packs[cat]["pair_ids"])
        shared = common_masks(events, allowed)
        family = families[cat]
        family["common_mask_pairs"] = len(shared)
        family["common_mask_events"] = sum(map(len, shared.values()))
        common_packs = {}
        for control, index in ctrl.CONTROLS.items():
            rows = [
                r
                for r in audit
                if r["category"] == cat and r["comparison_control_label"] == control
            ]
            keep = [
                r
                for r in rows
                if (
                    r["pair_id"],
                    r["region_kind"],
                    -1 if r["region_kind"] == "pathology" else index,
                )
                in teachers
            ]
            require(len(keep) == len(rows), "Missing cached teacher for control row")
            pred = np.stack(
                [old.decode_feature(r["predicted_feature_f16"]) for r in rows]
            )
            teacher = np.stack(
                [
                    teachers[
                        (
                            r["pair_id"],
                            r["region_kind"],
                            -1 if r["region_kind"] == "pathology" else index,
                        )
                    ]
                    for r in rows
                ]
            )
            full = old._pair_matrices(rows, pred, teacher)
            # First evaluate the full available-population cells; any
            # sensitivity extension below is restricted to the original primary IDs.
            extra = set(full["pair_ids"]) - allowed
            family.setdefault("control_pairs_outside_original_primary", {})[control] = (
                len(extra)
            )
            for axis_label in ctrl.AXES:
                axes = np.stack(
                    [
                        ctrl._axis(control_axes, ds, cat, axis_label, int(f))
                        for f in full["folds"]
                    ]
                )
                result, _, _ = axis_metrics(full, axes)
                family["full_controls"][f"{control}|{axis_label}"] = result
            idx = np.array([i for i, r in enumerate(rows) if r["pair_id"] in allowed])
            available = old._pair_matrices(rows, pred, teacher, idx)
            common_idx = np.array(
                [
                    i
                    for i, r in enumerate(rows)
                    if r["mask_replay"] in shared.get(r["pair_id"], set())
                ]
            )
            require(len(common_idx) > 0, "No shared four-control masks")
            common = old._pair_matrices(rows, pred, teacher, common_idx)
            common_packs[control] = common
            require(common["pairs"] == len(shared), "Common pair count differs")
            for mode, pack, key in [
                ("available", available, "controls"),
                ("common", common, "common_controls"),
            ]:
                for axis_label in ctrl.AXES:
                    axes = np.stack(
                        [
                            ctrl._axis(control_axes, ds, cat, axis_label, int(f))
                            for f in pack["folds"]
                        ]
                    )
                    result, _, _ = axis_metrics(pack, axes)
                    family[key][f"{control}|{axis_label}"] = result
                pack_records.append(save_pack(f"{ds}-{cat}-{control}-{mode}", pack))
        # Comparisons across common-mask controls must also have identical row order.
        # _pair_matrices preserves encounter order, so align by ID before deriving
        # paired control differences and check metadata maps explicitly.
        ref = common_packs["legacy_nearest"]
        ref_ids = list(ref["pair_ids"])
        for control, pack in common_packs.items():
            lookup = {p: i for i, p in enumerate(pack["pair_ids"])}
            order = [lookup[p] for p in ref_ids]
            require(
                np.array_equal(np.asarray(pack["groups"])[order], ref["groups"]),
                "Common-control group mismatch",
            )
            require(
                np.array_equal(np.asarray(pack["folds"])[order], ref["folds"]),
                "Common-control fold mismatch",
            )
        family["common_control_differences"] = {}
        for control in list(ctrl.CONTROLS)[1:]:
            a = family["common_controls"][control + "|consensus"]
            b = family["common_controls"]["legacy_nearest|consensus"]
            family["common_control_differences"][control] = {
                "slope_change": a["slope"] - b["slope"],
                "slope_change_ci95": interval(
                    np.array(a["_slope_replicates"]) - np.array(b["_slope_replicates"])
                ),
                "asymmetry_change": a["asymmetry"] - b["asymmetry"],
                "asymmetry_change_ci95": interval(
                    np.array(a["_asymmetry_replicates"])
                    - np.array(b["_asymmetry_replicates"])
                ),
            }
        print(
            json.dumps(
                {
                    "status": "controls_complete",
                    "dataset": ds,
                    "family": cat,
                    "common_pairs": len(shared),
                    "common_mask_events": family["common_mask_events"],
                }
            ),
            flush=True,
        )
    out = {
        "status": "passed",
        "dataset": ds,
        "contract_sha256": sha(CONTRACT),
        "primary_row_audit": row_audit,
        "control_row_audit": control_row_audit,
        "families": families,
        "pair_arrays": pack_records,
    }
    write(output, out)
    print(
        json.dumps(
            {"status": "dataset_complete", "dataset": ds, "output": str(output)}
        ),
        flush=True,
    )


def reduce():
    c = json.loads(CONTRACT.read_text())
    verify(c["bindings"] + c["code"])
    datasets = {ds: json.loads((ROOT / (ds + ".json")).read_text()) for ds in old.SCOPE}
    for ds, r in datasets.items():
        require(
            r["status"] == "passed" and r["contract_sha256"] == sha(CONTRACT),
            "Dataset not validated",
        )
        verify(r["pair_arrays"])
    p = {
        f"{ds}:{cat}": r["families"][cat]["primary"][
            "pathology_minus_vector_bootstrap_p"
        ]
        for ds, r in datasets.items()
        for cat in r["families"]
    }
    ordered = sorted(p, key=p.get)
    running = 0.0
    adjusted = {}
    for i, k in enumerate(ordered):
        running = max(running, (len(p) - i) * p[k])
        adjusted[k] = min(1.0, running)

    def compact(x):
        if isinstance(x, dict):
            return {
                k: compact(v)
                for k, v in x.items()
                if not k.startswith("_") and k != "values"
            }
        if isinstance(x, list):
            return [compact(v) for v in x]
        return x

    result = {
        "status": "passed",
        "contract_sha256": sha(CONTRACT),
        "datasets": compact(datasets),
        "primary_pathology_minus_vector_holm_p": adjusted,
        "source_outputs": [record(ROOT / (ds + ".json")) for ds in old.SCOPE],
        "caveats": [
            "Bootstrap conditional on fixed teacher axes and masks; family controls share fitted axes.",
            "Random-direction quantiles describe axis heterogeneity, not a confidence interval or exchangeable significance test.",
            "Vector generic is energy weighted; arithmetic mean of random-axis ratios is a separate sensitivity.",
            "Control common-mask analysis fixes pairs and mask draws; it cannot remove every matching-generator or teacher-axis bias.",
        ],
    }
    write(ROOT / "report.json", result)
    print(
        json.dumps(
            {
                "status": "reduced",
                "families": 6,
                "full_control_cells": sum(
                    len(f["full_controls"])
                    for r in datasets.values()
                    for f in r["families"].values()
                ),
                "holm_p": adjusted,
            }
        ),
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze", action="store_true")
    parser.add_argument("--dataset", choices=("atlas", "rex"))
    parser.add_argument("--reduce", action="store_true")
    args = parser.parse_args()
    require(
        sum([args.freeze, bool(args.dataset), args.reduce]) == 1,
        "Choose exactly one operation",
    )
    if args.freeze:
        freeze()
    elif args.dataset:
        dataset(args.dataset)
    else:
        reduce()


if __name__ == "__main__":
    main()
