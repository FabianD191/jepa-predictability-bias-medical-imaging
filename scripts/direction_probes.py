"""Fit the six held-out binary finding-versus-matched-control directions.

Every scaler and regularization choice uses training folds only. ReX controls
are unannotated tissue, not verified healthy tissue. Directions are expressed
in the original feature coordinates and normalized to unit length.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from ctjepa.evaluation.metrics import MetricSpec, bootstrap_metrics
from ctjepa.evaluation.spatial_foundation import sha256_file

from scripts import direction_helpers as fit

SCOPE = {"atlas": ("kidney_lesion", "liver_lesion"), "rex": ("2a", "2b", "2c", "2d")}
PARTS = {"atlas": 128, "rex": 64}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--space", choices=("teacher", "student"), required=True)
    p.add_argument("--atlas-root", type=Path)
    p.add_argument("--rex-root", type=Path)
    p.add_argument("--output", type=Path)
    a = p.parse_args()
    teacher = a.space == "teacher"
    roots = {
        "atlas": a.atlas_root
        or Path("data/replay/teacher" if teacher else "data/replay/student"),
        "rex": a.rex_root
        or Path("data/replay/teacher_pu" if teacher else "data/replay/student"),
    }
    output = a.output or Path(
        "results/evaluation/phase3_manuscript/e3b_pu"
        if teacher
        else "results/evaluation/phase4_manuscript/student_gate"
    )
    fit.SEED = 20260822 if teacher else 20260824
    directions, report, gate, sources = {}, {}, {}, []
    for ds, categories in SCOPE.items():
        rows = []
        for part in range(PARTS[ds]):
            path = roots[ds] / ds / "parts" / f"part-{part:04d}.parquet"
            q = pq.ParquetFile(path)
            meta = json.loads(
                q.schema_arrow.metadata[
                    b"ctjepa_phase3_teacher" if teacher else b"ctjepa_phase4_student"
                ]
            )
            binding = Path(
                "results/evaluation/phase3/family_lock.json"
                if teacher
                else "results/evaluation/phase4/analysis_contract.json"
            )
            assert meta[
                "family_lock_sha256" if teacher else "phase4_contract_sha256"
            ] == sha256_file(binding)
            assert meta["feature_width"] == 768
            if ds == "rex":
                assert meta.get("rex_include_translated_pu_controls"), (
                    "Extract ReX with --rex-include-controls"
                )
            rows.extend(q.read().to_pylist())
            sources.append({"path": str(path), "sha256": sha256_file(path)})
        passed = []
        report[ds] = {}
        for ci, cat in enumerate(categories):
            pairs = {}
            for r in rows:
                if r["category"] != cat or not r.get("pair_id"):
                    continue
                roles = pairs.setdefault(r["pair_id"], {})
                if r["region_kind"] in roles:
                    raise ValueError("Duplicate pair/role")
                roles[r["region_kind"]] = r
            pairs = [
                r for r in pairs.values() if set(r) == {"pathology", "normal_control"}
            ]
            ordered = [
                r[role] for r in pairs for role in ("pathology", "normal_control")
            ]
            if not ordered:
                report[ds][cat] = {"pairs": 0, "gate_passed": False}
                continue
            x = np.stack(
                [
                    np.frombuffer(r[a.space + "_feature_f16"], dtype="<f2").astype(
                        np.float64
                    )
                    for r in ordered
                ]
            )
            y = np.asarray(
                [r["region_kind"] == "pathology" for r in ordered], dtype=int
            )
            folds = np.asarray([r["outer_fold"] for r in ordered], dtype=int)
            groups = np.asarray([r["group_id"] for r in ordered])
            score = np.full(len(y), np.nan)
            cs, support = {}, {}
            for outer in sorted(np.unique(folds)):
                train, test = folds != outer, folds == outer
                c = fit._inner_c(x[train], y[train], folds[train], False)
                scaler, model = fit._fit(x[train], y[train], c)
                score[test] = model.predict_proba(scaler.transform(x[test]))[:, 1]
                directions[f"{ds}__{cat}__fold_{outer}"] = fit._direction(
                    scaler, model, 0
                ).astype(np.float32)
                cs[str(outer)] = c
                support[str(outer)] = {
                    "positives": int(y[test].sum()),
                    "negatives": int((1 - y[test]).sum()),
                }
            assert np.isfinite(score).all()
            seed = (
                (20260822 if teacher else 20260824)
                if ds == "atlas"
                else (20260824 if teacher else 20260828) + ci
            )
            metric = bootstrap_metrics(
                y[:, None],
                score[:, None],
                groups,
                MetricSpec(
                    ("pathology",),
                    "case_or_study" if ds == "atlas" else "patient",
                    1,
                    2000,
                    seed,
                ),
            )
            m = metric["per_label"]["pathology"]
            supported = (
                len(pairs) >= 100
                and len(support) == 5
                and all(min(s.values()) >= 10 for s in support.values())
            )
            accepted = bool(
                supported and m["auroc"] > 0.60 and m["auroc_95ci"][0] > 0.55
            )
            if accepted:
                passed.append(cat)
            report[ds][cat] = {
                "pairs": len(pairs),
                "groups": len(set(groups)),
                "selected_c": cs,
                "fold_support": support,
                "metrics": metric,
                "gate_passed": accepted,
            }
        for key in ("passed", "e3c_eligible", "target_eligible", "context_eligible"):
            gate[ds + "_" + key] = passed
    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output / "directions.npz", **directions)
    value = {
        "status": "passed",
        "space": a.space,
        "directions_sha256": sha256_file(output / "directions.npz"),
        "datasets": report,
        "source_files": sources,
    }
    (output / "report.json").write_text(json.dumps(value, indent=2) + "\n")
    gate.update(
        status="frozen_before_e4_audit",
        directions_sha256=value["directions_sha256"],
        report_sha256=sha256_file(output / "report.json"),
    )
    (output / (a.space + "_gate.json")).write_text(json.dumps(gate, indent=2) + "\n")
    if not teacher:
        (output.parent / "student_gate.json").write_text(
            json.dumps(gate, indent=2) + "\n"
        )
    print(json.dumps({"output": str(output), "gate": gate}))


if __name__ == "__main__":
    main()
