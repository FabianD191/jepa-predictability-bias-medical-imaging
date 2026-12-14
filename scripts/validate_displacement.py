#!/usr/bin/env python3
"""Independent E5 read-back: alternate formulas, bootstrap draws and raw masks."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

REPO = Path(__file__).resolve().parents[1]
ROOT = REPO / "results/evaluation/displacement"
CACHE = Path("data/analysis/displacement")
CONTROLS = ["legacy_nearest", "alternative_1", "alternative_2", "alternative_3"]
SEED = 20260911


def sha(p):
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for b in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def close(x, y):
    assert np.allclose(x, y, atol=2e-10, rtol=1e-10), (x, y)


def main():
    contract = json.loads((ROOT / "analysis_contract.json").read_text())
    report = json.loads((ROOT / "report.json").read_text())
    assert report["status"] == "passed"
    assert report["contract_sha256"] == sha(ROOT / "analysis_contract.json")
    for rec in contract["bindings"] + contract["code"] + report["source_outputs"]:
        assert sha(rec["path"]) == rec["sha256"], rec["path"]
    primary_axes = np.load(
        REPO / "results/evaluation/phase3_manuscript/e3b_pu/directions.npz"
    )
    out = {
        "status": "passed",
        "contract_sha256": report["contract_sha256"],
        "report_sha256": sha(ROOT / "report.json"),
        "validator_sha256": sha(__file__),
        "families": {},
        "raw_mask_checks": {},
    }
    for ds, d in report["datasets"].items():
        raw = json.loads((ROOT / (ds + ".json")).read_text())
        for rec in d["pair_arrays"]:
            assert sha(rec["path"]) == rec["sha256"], rec["path"]
        allowed = {}
        common_ids = {}
        for cat, f in d["families"].items():
            pack = np.load(CACHE / f"{ds}-{cat}-primary.npz")
            for field in [
                "teacher_role",
                "predicted_role",
                "teacher_contrast",
                "predicted_contrast",
            ]:
                assert np.all(np.isfinite(pack[field]))
            allowed[cat] = set(pack["pair_ids"])
            a = np.stack(
                [
                    primary_axes[f"{ds}__{cat}__fold_{int(fold)}"]
                    for fold in pack["folds"]
                ]
            ).astype(float)
            a /= np.linalg.norm(a, axis=1, keepdims=True)
            t = np.sum(pack["teacher_role"] * a[:, None, :], axis=2)
            p = np.sum(pack["predicted_role"] * a[:, None, :], axis=2)
            x = t[:, 0] - t[:, 1]
            y = p[:, 0] - p[:, 1]
            weights = x * x / np.dot(x, x)
            nz = x != 0
            # Per-pair fractional displacement weighted by teacher-gap squared.
            dp = np.sum(weights[nz] * (t[nz, 0] - p[nz, 0]) / x[nz])
            dm = np.sum(weights[nz] * (p[nz, 1] - t[nz, 1]) / x[nz])
            rho = np.dot(x, y) / np.dot(x, x)
            close(
                [rho, dp, dm],
                [
                    f["primary"]["slope"],
                    f["primary"]["D_plus"],
                    f["primary"]["D_minus"],
                ],
            )
            close(rho, 1 - dp - dm)
            # Explicitly expand four grouped resamples, rather than grouped sums.
            groups, inv = np.unique(pack["groups"], return_inverse=True)
            draws = np.random.default_rng(SEED).multinomial(
                len(groups), np.ones(len(groups)) / len(groups), size=1000
            )
            for b in [0, 1, 37, 999]:
                ix = np.repeat(np.arange(len(x)), draws[b, inv])
                close(
                    np.dot(x[ix], y[ix]) / np.dot(x[ix], x[ix]),
                    raw["families"][cat]["primary"]["_slope_replicates"][b],
                )
            u = pack["teacher_contrast"]
            v = pack["predicted_contrast"]
            # Sum the numerators/denominators along a complete orthonormal basis.
            generic = sum(np.dot(u[:, j], v[:, j]) for j in range(u.shape[1])) / sum(
                np.dot(u[:, j], u[:, j]) for j in range(u.shape[1])
            )
            close(generic, f["primary"]["vector_generic"])
            # Reconstruct eight independently calculated individual random slopes.
            numer = np.zeros(8)
            denom = np.zeros(8)
            for fold in np.unique(pack["folds"]):
                ix = pack["folds"] == fold
                bank = np.random.default_rng(SEED + 1009 * int(fold)).normal(
                    size=(8, u.shape[1])
                )
                for j, z in enumerate(bank):
                    z = z / np.linalg.norm(z)
                    xx = u[ix].dot(z)
                    yy = v[ix].dot(z)
                    numer[j] += np.dot(xx, yy)
                    denom[j] += np.dot(xx, xx)
            close(
                numer / denom, raw["families"][cat]["random_distribution"]["values"][:8]
            )
            assert f["random_distribution"]["mc_stable"]
            common = np.load(CACHE / f"{ds}-{cat}-legacy_nearest-common.npz")
            common_ids[cat] = set(common["pair_ids"])
            assert common_ids[cat] <= allowed[cat]
            for control in CONTROLS[1:]:
                other = np.load(CACHE / f"{ds}-{cat}-{control}-common.npz")
                lookup = {p: i for i, p in enumerate(other["pair_ids"])}
                ix = [lookup[p] for p in common["pair_ids"]]
                assert set(other["pair_ids"]) == common_ids[cat]
                assert np.array_equal(
                    other["teacher_role"][ix, 0], common["teacher_role"][:, 0]
                )
                assert np.array_equal(
                    other["predicted_role"][ix, 0], common["predicted_role"][:, 0]
                )
            out["families"][f"{ds}:{cat}"] = {
                "pairs": len(x),
                "common_pairs": len(common_ids[cat]),
                "weighted_displacements_and_identity": True,
                "expanded_group_bootstrap": True,
                "exact_isotropic_basis_reference": True,
                "individual_random_slopes": True,
                "identical_common_pathology_teacher_and_predictions": True,
                "zero_teacher_gap_pairs": int(np.sum(~nz)),
            }
        columns = [
            "sample_id",
            "pair_id",
            "category",
            "comparison_control_label",
            "region_kind",
            "mask_replay",
            "mask_family",
            "visible_token_budget",
            "target_token_budget",
            "predicted_feature_f16",
        ]
        matched_pathology_rows = 0
        common_counts = {cat: [0, 0] for cat in allowed}
        audit = Path("data/controls/audit/target") / ds / "parts"
        for part in sorted(audit.glob("*.parquet")):
            if pq.ParquetFile(part).metadata.num_rows == 0:
                continue  # Original cache includes valid zero-row shards.
            seen = {}
            masks = {}
            events = {}
            for row in pq.read_table(part, columns=columns).to_pylist():
                cat = row["category"]
                if cat not in allowed or row["pair_id"] not in allowed[cat]:
                    continue
                key = (row["sample_id"], row["mask_replay"])
                meta = (
                    row["mask_family"],
                    row["visible_token_budget"],
                    row["target_token_budget"],
                )
                assert key not in masks or masks[key] == meta
                masks[key] = meta
                ekey = (cat, row["pair_id"])
                role = (row["comparison_control_label"], row["region_kind"])
                events.setdefault(ekey, {}).setdefault(role, set()).add(
                    row["mask_replay"]
                )
                if row["region_kind"] == "pathology":
                    key = (row["pair_id"], row["mask_replay"])
                    if key in seen:
                        assert seen[key] == row["predicted_feature_f16"]
                        matched_pathology_rows += 1
                    else:
                        seen[key] = row["predicted_feature_f16"]
            for (cat, pair), ev in events.items():
                common = set.intersection(
                    *(
                        ev.get((c, role), set())
                        for c in CONTROLS
                        for role in ["pathology", "normal_control"]
                    )
                )
                if common:
                    assert pair in common_ids[cat]
                    common_counts[cat][0] += 1
                    common_counts[cat][1] += len(common)
        for cat, counts in common_counts.items():
            close(
                counts,
                [
                    d["families"][cat]["common_mask_pairs"],
                    d["families"][cat]["common_mask_events"],
                ],
            )
        out["raw_mask_checks"][ds] = {
            "identical_pathology_feature_rows_across_controls": matched_pathology_rows,
            "mask_family_and_token_budgets_consistent": True,
            "independent_intersection_counts": common_counts,
        }
    (ROOT / "validation.json").write_text(
        json.dumps(out, indent=2, sort_keys=True) + "\n"
    )
    print(json.dumps(out, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
