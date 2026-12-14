#!/usr/bin/env python3
"""H1 own-token necessity: margin-normalised point estimates and intervals.

`token_deletion.py` writes the per-instance intervention records but
no statistics.  This turns them into the quantity the manuscript reports: the
fraction of a class's positive-minus-negative decision margin that is lost when
the finding's own tokens are deleted from the frozen probe.

Normalisation.  A raw logit drop is not comparable between classes, because
classes differ in how widely their logits are spread.  Dividing by the class
margin -- median logit among positives minus median among negatives, taken from
the cached MIL predictions -- puts every class on the scale "share of the
separation between a positive and a negative scan".

Interval.  A 1,000-replicate group bootstrap by percentile, resampling the
grouping unit (study group for AbdomenAtlas, patient for ReX) with replacement
and recomputing the median drop within each replicate.

One limitation is deliberate and worth stating: the margin in the denominator is
held at its full-sample value and is not resampled, so the interval expresses
uncertainty in the numerator alone.  Resampling both would widen it somewhat.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

H1 = Path("results/evaluation/token-deletion")
MIL = Path("results/evaluation/mil-localization")
OUTPUT = Path("results/evaluation/token-deletion")
DISPLAY = {
    "liver_lesion": "Atlas liver",
    "kidney_lesion": "Atlas kidney",
    "pancreatic_lesion": "Atlas pancreas",
    "2a": "ReX scarring/fibrosis",
    "2b": "ReX atelectasis/consol.",
    "2c": "ReX ground-glass",
    "2d": "ReX nodules/masses",
}
FAMILIES = {
    "atlas": ["liver_lesion", "kidney_lesion", "pancreatic_lesion"],
    "rex": ["2a", "2b", "2c", "2d"],
}


def _margin(archive, family: str) -> float:
    names = [str(v) for v in archive["label_names"]]
    column = names.index(family)
    labels, scores = archive["labels"][:, column], archive["scores"][:, column]
    known = ~np.isnan(labels)
    return float(
        np.median(scores[known & (labels == 1)])
        - np.median(scores[known & (labels == 0)])
    )


def run(args: argparse.Namespace) -> None:
    report = {
        "format": "ctjepa-v2-h1-necessity-v1",
        "estimand": "median lesion-token deletion delta as a fraction of the "
        "class decision margin",
        "margin": "median positive logit minus median negative logit, from the "
        "cached MIL predictions; not resampled",
        "interval": f"{args.bootstrap}-replicate percentile group bootstrap over "
        f"the grouping unit, seed {args.seed}",
        "families": {},
    }
    print(
        "%-24s %6s %9s | %-28s"
        % ("family", "n", "margin", "necessity, % of margin [95% CI]")
    )
    for dataset, families in FAMILIES.items():
        records = pq.read_table(
            H1 / dataset / "label-route-records.parquet"
        ).to_pydict()
        archive = np.load(MIL / dataset / "predictions.npz", allow_pickle=True)
        class_name = np.array([str(v) for v in records["class_name"]])
        groups = np.array([str(v) for v in records["group_id"]])
        delta = np.array(
            [
                np.nan if v is None else float(v)
                for v in records["lesion_deletion_delta_logit"]
            ]
        )
        for family in families:
            rows = np.flatnonzero((class_name == family) & np.isfinite(delta))
            if rows.size < args.minimum:
                report["families"][f"{dataset}/{family}"] = {
                    "status": "insufficient",
                    "n": int(rows.size),
                }
                continue
            margin = _margin(archive, family)
            values, units = delta[rows], groups[rows]
            point = float(np.median(values) / margin)
            rng = np.random.default_rng(args.seed)
            unique = np.unique(units)
            replicates = np.empty(args.bootstrap)
            for index in range(args.bootstrap):
                drawn = rng.choice(unique, unique.size, replace=True)
                picked = np.concatenate([np.flatnonzero(units == u) for u in drawn])
                replicates[index] = np.median(values[picked]) / margin
            low, high = np.percentile(replicates, [2.5, 97.5])
            report["families"][f"{dataset}/{family}"] = {
                "display": DISPLAY.get(family, family),
                "n": int(rows.size),
                "groups": int(unique.size),
                "margin_logit": margin,
                "median_deletion_delta_logit": float(np.median(values)),
                "necessity_fraction_of_margin": point,
                "necessity_95ci": [float(low), float(high)],
                "necessity_percent": 100.0 * point,
                "necessity_percent_95ci": [100.0 * float(low), 100.0 * float(high)],
            }
            print(
                "%-24s %6d %9.3f | %+7.2f%% [%+.2f, %+.2f]"
                % (
                    DISPLAY.get(family, family),
                    rows.size,
                    margin,
                    100 * point,
                    100 * low,
                    100 * high,
                )
            )
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / "necessity.json"
    path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print("\nwrote", path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--minimum", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
