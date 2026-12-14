#!/usr/bin/env python3
"""New conditional rank-regression inference from saved rows; never writes sources.
Run in the recorded CPU container, with --output pointing to a NEW directory.
"""

import argparse
import csv
import datetime
import hashlib
import json
import platform
from pathlib import Path

import numpy as np
import pyarrow
import pyarrow.parquet as pq
import scipy
from scipy.stats import rankdata, spearmanr, t

FAMILIES = [
    "kidney_lesion",
    "liver_lesion",
    "pancreatic_lesion",
    "2a",
    "2b",
    "2c",
    "2d",
]
LABELS = [
    "Kidney",
    "Liver",
    "Pancreas",
    "Scarring/fibrosis",
    "Atelectasis/consolidation",
    "Ground glass",
    "Nodules/masses",
]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, obj):
    with path.open("x") as f:
        json.dump(obj, f, indent=2, allow_nan=False)
        f.write("\n")


def partial(x, y, z):
    a, b, c = [rankdata(v) for v in (x, y, z)]
    d = np.c_[np.ones(len(c)), c]
    ar = a - d @ np.linalg.lstsq(d, a, rcond=None)[0]
    br = b - d @ np.linalg.lstsq(d, b, rcond=None)[0]
    return float(np.corrcoef(ar, br)[0, 1])


def bootstrap(x, y, z, groups, B, seed):
    n = len(x)
    # Affine rank scaling improves conditioning without changing rho or t.
    rx, ry, rz = [(rankdata(v) - (n + 1) / 2) / n for v in (x, y, z)]
    D = np.c_[np.ones(n), rz, rx]
    Z = D[:, :2]
    inv = np.linalg.inv(D.T @ D)
    projector = inv @ D.T
    beta = projector @ ry
    ry - D @ beta
    labels, gid = np.unique(groups, return_inverse=True)
    G = len(labels)
    order = np.argsort(gid, kind="stable")
    starts = np.r_[0, np.flatnonzero(np.diff(gid[order])) + 1]
    group_sizes = np.bincount(gid)
    correction = G / (G - 1) * (n - 1) / (n - 3)
    influence = D @ inv[:, 2]

    def fast_t(Y):
        coeff = Y @ projector.T
        res = Y - coeff @ D.T
        scores = np.add.reduceat((res * influence)[..., order], starts, axis=-1)
        se = np.sqrt(correction * np.sum(scores**2, axis=-1))
        return coeff[..., 2] / se

    def reference_t(Y):
        # Independent complete sandwich covariance, including off-diagonals.
        coeff = np.linalg.lstsq(D, Y, rcond=None)[0]
        res = Y - D @ coeff
        meat = np.zeros((3, 3))
        for g in range(G):
            score = D[gid == g].T @ res[gid == g]
            meat += np.outer(score, score)
        cov = correction * inv @ meat @ inv
        return float(coeff[2] / np.sqrt(cov[2, 2]))

    observed = float(fast_t(ry))
    ref_observed = reference_t(ry)
    assert abs(observed - ref_observed) < 1e-10
    null_fit = Z @ np.linalg.lstsq(Z, ry, rcond=None)[0]
    null_res = ry - null_fit
    xres = rx - Z @ np.linalg.lstsq(Z, rx, rcond=None)[0]
    fwl_partial = float(beta[2] * np.linalg.norm(xres) / np.linalg.norm(null_res))
    expected_partial = partial(x, y, z)
    assert abs(fwl_partial - expected_partial) < 1e-12
    rng = np.random.default_rng(seed)
    tb = np.empty(B)
    validation_error = 0.0
    for lo in range(0, B, 2048):
        hi = min(B, lo + 2048)
        signs = 2 * rng.integers(0, 2, size=(hi - lo, G)) - 1
        Y = null_fit + null_res * signs[:, gid]
        tb[lo:hi] = fast_t(Y)
        if lo == 0:
            refs = np.array([reference_t(row) for row in Y[:8]])
            validation_error = float(np.max(np.abs(refs - tb[:8])))
            assert validation_error < 1e-10
    assert np.isfinite(tb).all()
    k = int(np.count_nonzero(np.abs(tb) >= abs(observed)))
    p = (k + 1) / (B + 1)
    mcse = float(np.sqrt((k / B) * (1 - k / B) / B))
    return {
        "groups": G,
        "groups_with_multiple_scans": int(np.sum(group_sizes > 1)),
        "maximum_scans_per_group": int(group_sizes.max()),
        "rank_regression_coefficient": float(beta[2]),
        "cluster_t": observed,
        "cluster_asymptotic_p_t_G_minus_1": float(2 * t.sf(abs(observed), G - 1)),
        "bootstrap_p": p,
        "monte_carlo_se": mcse,
        "extreme_draws": k,
        "replicates": B,
        "seed": seed,
        "rank_design_condition_number": float(np.linalg.cond(D)),
        "bootstrap_t_sha256_float64_little_endian": hashlib.sha256(
            tb.astype("<f8").tobytes()
        ).hexdigest(),
        "bootstrap_t_q025": float(np.quantile(tb, 0.025)),
        "bootstrap_t_q975": float(np.quantile(tb, 0.975)),
        "all_bootstrap_draws_finite": True,
        "fwl_partial_error": abs(fwl_partial - expected_partial),
        "observed_sandwich_validation_error": abs(observed - ref_observed),
        "bootstrap_sandwich_validation_max_error": validation_error,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = args.repo_root.resolve()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    protocol = json.loads(
        (
            Path(__file__).resolve().parents[1] / "configs/evaluation/recurrence.json"
        ).read_text()
    )
    B = protocol["replicates"]
    r = root / "results/evaluation"
    paths = [
        r / "recurrence/heldout/organ_frame_instances.parquet",
        r / "token-deletion/atlas/label-route-records.parquet",
        r / "token-deletion/rex/label-route-records.parquet",
        r / "recurrence/heldout/recurrence_associations.json",
        root / "scripts/recurrence_associations.py",
    ]
    source_receipts = [
        {"path": str(p.relative_to(root)), "bytes": p.stat().st_size, "sha256": sha(p)}
        for p in paths
    ]
    saved = json.loads(paths[3].read_text())["instance_level"]
    by_key = {}
    for row in pq.read_table(paths[0]).to_pylist():
        key = (row["sample_id"], row["category"])
        if key not in by_key or row["volume_mm3"] > by_key[key]["volume_mm3"]:
            by_key[key] = row
    h1 = {d: pq.read_table(paths[i]).to_pylist() for i, d in [(1, "atlas"), (2, "rex")]}
    rows = []
    for family, label in zip(FAMILIES, LABELS):
        dataset = "atlas" if family.endswith("_lesion") else "rex"
        joined = []
        for row in h1[dataset]:
            if row["class_name"] != family:
                continue
            instance = by_key.get((str(row["sample_id"]), family))
            delta = row["lesion_deletion_delta_logit"]
            if instance is None or delta is None:
                continue
            typ = instance["positional_typicality"]
            if typ is None or not np.isfinite(typ):
                continue
            assert row["group_id"] == instance["group_id"]
            assert row["group_id"]
            joined.append(
                (
                    float(typ),
                    float(delta),
                    float(row["lesion_attention_mass"] or 0.0),
                    float(instance["volume_mm3"]),
                    str(row["group_id"]),
                    str(row["sample_id"]),
                )
            )
        assert len({j[5] for j in joined}) == len(joined), (
            "Duplicate scan-family H1 rows"
        )
        x = np.array([j[0] for j in joined])
        z = np.array([j[3] for j in joined])
        groups = np.array([j[4] for j in joined])
        membership_hash = hashlib.sha256(
            json.dumps([(j[5], j[4]) for j in joined], separators=(",", ":")).encode()
        ).hexdigest()
        for outcome, col in [("necessity", 1), ("attention", 2)]:
            y = np.array([j[col] for j in joined])
            assert np.isfinite(np.c_[x, y, z]).all()
            raw = spearmanr(x, y)
            rho = partial(x, y, z)
            old = saved[family][outcome]
            assert len(x) == old["n"]
            errors = [
                abs(float(raw.statistic) - old["spearman"]),
                abs(float(raw.pvalue) - old["p"]),
                abs(rho - old["partial_given_volume"]),
            ]
            assert max(errors) < 1e-12, (family, outcome, errors)
            seed_text = f"tap-jepa-partial-wcr-v1:20260917:{dataset}:{family}:{outcome}"
            seed = int.from_bytes(
                hashlib.sha256(seed_text.encode()).digest()[:8], "big"
            )
            new = bootstrap(x, y, z, groups, B, seed)
            n = len(x)
            previous_p = float(
                2 * t.sf(abs(rho) * np.sqrt((n - 3) / (1 - rho**2)), n - 3)
            )
            result = {
                "dataset": dataset,
                "family": family,
                "label": label,
                "outcome": outcome,
                "n": n,
                "raw_rho": float(raw.statistic),
                "saved_raw_p": float(raw.pvalue),
                "partial_rho": rho,
                "previous_independent_row_approx_p": previous_p,
                **new,
                "nominal_significant_at_05": new["bootstrap_p"] < 0.05,
                "saved_coefficient_max_abs_error": max(errors),
                "ordered_membership_sha256": membership_hash,
            }
            rows.append(result)
            print(
                f"{label:28s} {outcome:9s} n={n} G={new['groups']} repeated={new['groups_with_multiple_scans']} rho={rho:+.6f} p={new['bootstrap_p']:.5f} MCSE={new['monte_carlo_se']:.5f}",
                flush=True,
            )
    assert all(sha(root / x["path"]) == x["sha256"] for x in source_receipts)
    for name, selected in [
        ("partial_association_pvalues.csv", rows),
        ("necessity_pvalues.csv", [x for x in rows if x["outcome"] == "necessity"]),
    ]:
        with (out / name).open("x", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(selected)
    write_json(
        out / "RESULTS.json",
        {
            "calculated_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "scope": protocol["conditional_scope"],
            "rows": rows,
            "pooled_estimates_unchanged": {
                k: v for k, v in saved.items() if k.startswith("pooled_")
            },
        },
    )
    write_json(
        out / "SOURCE_MANIFEST.json",
        {
            "repo_root": str(root),
            "sources": source_receipts,
            "script_sha256": sha(Path(__file__)),
            "protocol_sha256": sha(
                Path(__file__).resolve().parents[1]
                / "configs/evaluation/recurrence.json"
            ),
            "versions": {
                "python": platform.python_version(),
                "numpy": np.__version__,
                "scipy": scipy.__version__,
                "pyarrow": pyarrow.__version__,
            },
            "models_refit": False,
            "maps_refit": False,
            "new_rank_regressions_and_bootstrap": True,
            "source_hashes_unchanged_after_run": True,
        },
    )
    write_json(
        out / "VALIDATION.json",
        {
            "comparisons": len(rows),
            "all_14_saved_row_counts_and_coefficients_match": True,
            "all_h1_h5_group_ids_agree": True,
            "all_scan_family_rows_unique": True,
            "all_bootstrap_draws_finite": True,
            "maximum_saved_coefficient_error": max(
                x["saved_coefficient_max_abs_error"] for x in rows
            ),
            "maximum_full_sandwich_validation_error": max(
                x["bootstrap_sandwich_validation_max_error"] for x in rows
            ),
            "replicates_each": B,
            "total_bootstrap_draws": B * len(rows),
            "original_sources_unchanged": True,
        },
    )


if __name__ == "__main__":
    main()
