#!/usr/bin/env python3
"""Associate positional typicality with scan-level token-deletion readouts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from scipy.stats import rankdata, spearmanr

H5 = Path("results/evaluation/recurrence")
H1 = Path("results/evaluation/token-deletion")
OUTPUT = Path("results/evaluation/recurrence")

# manuscript families, in one fixed order
FAMILIES = ["kidney_lesion", "liver_lesion", "2a", "2b", "2c", "2d"]
INDEX_OF = {
    "kidney_lesion": "atlas/kidney_lesion",
    "liver_lesion": "atlas/liver_lesion",
    "2a": "rex/2a",
    "2b": "rex/2b",
    "2c": "rex/2c",
    "2d": "rex/2d",
}
# The family-level list is limited to the six families with masked-path measurements,
# because that is what there is to correlate against.  The instance-level analysis
# needs only H1 necessity and H5 typicality, and pancreatic lesions have both, so it
# is not restricted the same way.
INSTANCE_FAMILIES = FAMILIES + ["pancreatic_lesion"]


def _partial(x, y, z):
    ranks = [rankdata(v) for v in (x, y, z)]
    design = np.c_[np.ones(len(ranks[2])), ranks[2]]
    residual = [
        r - design @ np.linalg.lstsq(design, r, rcond=None)[0] for r in ranks[:2]
    ]
    return float(np.corrcoef(residual[0], residual[1])[0, 1])


def run(args: argparse.Namespace) -> None:
    report = {"scope": args.scope, "instance_level": {}}
    # ---------------- instance level ----------------
    instances = pq.read_table(
        H5 / args.scope / "organ_frame_instances.parquet"
    ).to_pylist()
    by_key: dict[tuple[str, str], dict] = {}
    for row in instances:
        key = (row["sample_id"], row["category"])
        if key not in by_key or row["volume_mm3"] > by_key[key]["volume_mm3"]:
            by_key[key] = row
    print("\n--- instance level (positional typicality vs per-instance outcomes)")
    print(
        "%-22s %6s | %-24s | %-24s"
        % ("family", "n", "own-token necessity", "lesion attention mass")
    )
    pooled = {"necessity": [], "attention": []}
    for dataset in ("atlas", "rex"):
        records = pq.read_table(
            H1 / dataset / "label-route-records.parquet"
        ).to_pydict()
        for family in sorted({str(c) for c in records["class_name"]}):
            if family not in INSTANCE_FAMILIES:
                continue
            joined = []
            for i, name in enumerate(records["class_name"]):
                if name != family:
                    continue
                row = by_key.get((str(records["sample_id"][i]), family))
                delta = records["lesion_deletion_delta_logit"][i]
                if row is None or delta is None:
                    continue
                # a finding whose own cell falls outside the organ support has no
                # cross-fitted density and is NaN; one NaN would void the whole
                # correlation, so drop those rows rather than propagate them
                typical = row["positional_typicality"]
                if typical is None or not np.isfinite(typical):
                    continue
                joined.append(
                    (
                        float(typical),
                        float(delta),
                        float(records["lesion_attention_mass"][i] or 0.0),
                        row["volume_mm3"],
                    )
                )
            if len(joined) < 40:
                print("%-22s %6d | (too few)" % (family, len(joined)))
                continue
            typicality = np.array([j[0] for j in joined])
            volume_local = np.array([j[3] for j in joined])
            cells = []
            for label, column in (("necessity", 1), ("attention", 2)):
                outcome = np.array([j[column] for j in joined])
                rho = spearmanr(typicality, outcome)
                partial = _partial(typicality, outcome, volume_local)
                pooled[label].append((partial, len(joined)))
                cells.append(
                    "rho=%+.3f p=%.3f |vol %+.3f" % (rho.statistic, rho.pvalue, partial)
                )
                report["instance_level"].setdefault(family, {})[label] = {
                    "n": len(joined),
                    "spearman": float(rho.statistic),
                    "p": float(rho.pvalue),
                    "partial_given_volume": partial,
                }
            print("%-22s %6d | %-24s | %-24s" % (family, len(joined), *cells))
    print()
    for label, entries in pooled.items():
        if not entries:
            continue
        z = np.arctanh(np.clip([e[0] for e in entries], -0.999, 0.999))
        w = np.array([e[1] - 3 for e in entries], dtype=float)
        combined = float(np.tanh((z * w).sum() / w.sum()))
        error = 1.0 / np.sqrt(w.sum())
        low, high = (
            np.tanh(np.arctanh(combined) - 1.96 * error),
            np.tanh(np.arctanh(combined) + 1.96 * error),
        )
        report["instance_level"][f"pooled_{label}"] = {
            "rho": combined,
            "ci": [float(low), float(high)],
            "families_positive": int(sum(1 for e in entries if e[0] > 0)),
            "families": len(entries),
        }
        print(
            "pooled volume-adjusted %-10s rho=%+.3f [%+.3f, %+.3f]  (%d/%d families positive)"
            % (
                label,
                combined,
                low,
                high,
                sum(1 for e in entries if e[0] > 0),
                len(entries),
            )
        )

    path = OUTPUT / args.scope / "recurrence_associations.json"
    path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print("\nwrote", path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope", default="heldout", choices=("heldout", "all"))
    parser.add_argument("--common-n", type=int, default=500)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
