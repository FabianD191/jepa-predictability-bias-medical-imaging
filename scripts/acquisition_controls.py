#!/usr/bin/env python3
"""H2: how much of each MIL scan-level label is recoverable without looking
anywhere in particular -- and specifically, without looking at the image at all.

The attentive-MIL localization audit shows that for several classes the readout
scores well while attention stays at or below uniform on the finding.  That is a
shortcut signature but it does not say what the shortcut *is*.  This bounds it
from the outside by asking what a model with no spatial access whatsoever can
achieve on the identical rows, folds and grouping.

Three nested feature blocks are fitted separately, because they support very
different claims:

  acquisition   scanner, manufacturer, reconstruction kernel, contrast phase,
                voxel spacing, slice count, z extent, reconstructed shape.  No
                image content: this is the DICOM/protocol fingerprint, and skill
                here is cohort or protocol confounding.
  demographic   age and sex.  Populated for 14.2% of the AbdomenAtlas cohort and
                for none of ReX, so this arm is descriptive on a subset and is
                reported with its own denominator.
  global_image  whole-scan intensity and body-composition summaries: body HU
                percentiles, foreground fraction, lung-in-body fraction.  These
                come from the image but carry no localization, so skill here is
                a global-appearance route rather than a protocol artefact.

`all` is the union.  Every arm uses the same grouped five-fold split as the MIL
probe's own grouping unit, so its skill is directly comparable with the encoder
skill printed alongside.  Permutation importance names the variable carrying
each arm, so a result can be attributed rather than merely observed.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupKFold

MANIFEST = Path("data/canonical/manifest.parquet")
PREDICTIONS = Path("results/evaluation/mil-localization")
OUTPUT = Path("results/evaluation/acquisition")

ACQUISITION_NUM = ["num_slices_original", "z_extent_mm"]
ACQUISITION_CAT = ["scanner", "manufacturer", "convolution_kernel", "contrast_phase"]
ACQUISITION_VEC = [
    ("original_spacing_xyz", 0),
    ("original_spacing_xyz", 1),
    ("original_spacing_xyz", 2),
    ("canonical_shape_xyz", 0),
    ("canonical_shape_xyz", 2),
]
DEMOGRAPHIC_NUM = ["age_years"]
DEMOGRAPHIC_CAT = ["sex"]
GLOBAL_NUM = [
    "body_hu_median",
    "body_hu_p01",
    "body_hu_p99",
    "hu_median",
    "hu_p01",
    "hu_p99",
    "foreground_fraction",
    "lung_in_body_fraction",
]

CLASSES = {
    "atlas": ["liver_lesion", "pancreatic_lesion", "kidney_lesion"],
    "rex": ["2a", "2b", "2c", "2d"],
}


def _skill(y: np.ndarray, s: np.ndarray) -> float:
    return float((average_precision_score(y, s) - y.mean()) / (1.0 - y.mean()))


def _bootstrap(y, s, groups, replicates, seed):
    rng = np.random.default_rng(seed)
    unique = np.unique(groups)
    values = []
    for _ in range(replicates):
        drawn = rng.choice(unique, unique.size, replace=True)
        rows = np.concatenate([np.flatnonzero(groups == g) for g in drawn])
        if np.unique(y[rows]).size < 2:
            continue
        values.append(_skill(y[rows], s[rows]))
    if not values:
        return None, None
    return float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))


class Features:
    def __init__(self, table: dict, rows: list[int]) -> None:
        self.table, self.rows = table, rows

    def _numeric(self, column):
        values = [self.table[column][r] for r in self.rows]
        return [float(v) if v is not None and v == v else np.nan for v in values]

    def _categorical(self, column):
        values = [str(self.table[column][r]) for r in self.rows]
        levels = {v: i for i, v in enumerate(sorted(set(values)))}
        return [float(levels[v]) for v in values]

    def _vector(self, column, index):
        values = [self.table[column][r] for r in self.rows]
        return [float(v[index]) if v is not None else np.nan for v in values]

    def block(self, name):
        columns, names = [], []
        if name in ("acquisition", "all"):
            for c in ACQUISITION_NUM:
                columns.append(self._numeric(c))
                names.append(c)
            for c in ACQUISITION_CAT:
                columns.append(self._categorical(c))
                names.append(c)
            for c, i in ACQUISITION_VEC:
                columns.append(self._vector(c, i))
                names.append(f"{c}[{i}]")
        if name in ("demographic", "all"):
            for c in DEMOGRAPHIC_NUM:
                columns.append(self._numeric(c))
                names.append(c)
            for c in DEMOGRAPHIC_CAT:
                columns.append(self._categorical(c))
                names.append(c)
        if name in ("global_image", "all"):
            for c in GLOBAL_NUM:
                columns.append(self._numeric(c))
                names.append(c)
        return np.asarray(columns, dtype=float).T, names


def run(args: argparse.Namespace) -> None:
    columns = (
        ["sample_id", "original_spacing_xyz", "canonical_shape_xyz"]
        + ACQUISITION_NUM
        + ACQUISITION_CAT
        + DEMOGRAPHIC_NUM
        + DEMOGRAPHIC_CAT
        + GLOBAL_NUM
    )
    table = pq.read_table(args.manifest, columns=columns).to_pydict()
    index = {str(s).lower(): i for i, s in enumerate(table["sample_id"])}

    report: dict = {"format": "ctjepa-v2-h2-metadata-route-v1", "blocks": {}}
    sources = {d: args.predictions / d / "predictions.npz" for d in CLASSES}
    for dataset, source_path in sources.items():
        archive = np.load(source_path, allow_pickle=True)
        wanted = CLASSES.get(dataset) or [str(v) for v in archive["label_names"]]
        sample_ids = [str(s).lower() for s in archive["sample_ids"]]
        missing = [s for s in sample_ids if s not in index]
        if missing:
            raise RuntimeError(
                f"{dataset}: {len(missing)} sample_ids absent from the manifest"
            )
        features = Features(table, [index[s] for s in sample_ids])
        print(f"    ({len(wanted)} labels)", flush=True)
        groups = np.array([str(g) for g in archive["group_ids"]])
        names = list(archive["label_names"])
        labels, scores = archive["labels"], archive["scores"]
        print(f"\n=== {dataset}", flush=True)
        for class_name in wanted:
            if class_name not in names:
                continue
            column = names.index(class_name)
            y_all = labels[:, column]
            known = ~np.isnan(y_all)
            encoder = scores[known, column]
            y = y_all[known].astype(int)
            g = groups[known]
            if y.sum() < 20:
                continue
            encoder_skill = _skill(y, encoder)
            entry = {
                "n": int(y.size),
                "positives": int(y.sum()),
                "prevalence": float(y.mean()),
                "encoder_auroc": float(roc_auc_score(y, encoder)),
                "encoder_skill": encoder_skill,
                "arms": {},
            }
            for block in ("acquisition", "demographic", "global_image", "all"):
                X_all, feature_names = features.block(block)
                X = X_all[known]
                usable = ~np.all(np.isnan(X), axis=0)
                if not usable.any():
                    continue
                X, feature_names = (
                    X[:, usable],
                    [n for n, u in zip(feature_names, usable) if u],
                )
                covered = float(np.mean(np.any(~np.isnan(X), axis=1)))
                if block == "demographic":
                    # age/sex exist for a minority of AbdomenAtlas and no ReX scan.
                    # Restrict to rows where age is *recorded*: sex is encoded
                    # categorically, so a missing value becomes its own level and
                    # an all-NaN test would never fire, leaving the arm to measure
                    # which cohort records demographics rather than age and sex.
                    age_column = (
                        feature_names.index("age_years")
                        if "age_years" in feature_names
                        else None
                    )
                    rows = (
                        np.flatnonzero(~np.isnan(X[:, age_column]))
                        if age_column is not None
                        else np.flatnonzero(~np.isnan(X).all(axis=1))
                    )
                    if rows.size < 60 or y[rows].sum() < 15:
                        entry["arms"][block] = {
                            "status": "insufficient_coverage",
                            "covered_fraction": covered,
                            "covered_rows": int(rows.size),
                            "covered_positives": int(y[rows].sum()),
                        }
                        continue
                    Xb, yb, gb, eb = X[rows], y[rows], g[rows], encoder[rows]
                else:
                    Xb, yb, gb, eb = X, y, g, encoder
                out_of_fold = np.zeros(yb.size)
                for train, test in GroupKFold(n_splits=5).split(Xb, yb, gb):
                    model = HistGradientBoostingClassifier(
                        max_iter=args.max_iter, learning_rate=0.08, random_state=0
                    )
                    model.fit(Xb[train], yb[train])
                    out_of_fold[test] = model.predict_proba(Xb[test])[:, 1]
                arm_skill = _skill(yb, out_of_fold)
                low, high = _bootstrap(yb, out_of_fold, gb, args.bootstrap, args.seed)
                reference = _skill(yb, eb)
                whole = HistGradientBoostingClassifier(
                    max_iter=args.max_iter, learning_rate=0.08, random_state=0
                ).fit(Xb, yb)
                importance = permutation_importance(
                    whole,
                    Xb,
                    yb,
                    n_repeats=args.repeats,
                    random_state=0,
                    scoring="average_precision",
                )
                order = np.argsort(-importance.importances_mean)[:4]
                entry["arms"][block] = {
                    "status": "fitted",
                    "rows": int(yb.size),
                    "covered_fraction": covered,
                    "auroc": float(roc_auc_score(yb, out_of_fold)),
                    "skill": arm_skill,
                    "skill_95ci": [low, high],
                    "encoder_skill_same_rows": reference,
                    "fraction_of_encoder_skill": (
                        arm_skill / reference if reference > 0 else None
                    ),
                    "spearman_with_encoder_score": float(
                        spearmanr(out_of_fold, eb).statistic
                    ),
                    "top_features": [
                        {
                            "name": feature_names[i],
                            "importance": float(importance.importances_mean[i]),
                        }
                        for i in order
                    ],
                }
                print(
                    "   %-18s %-13s rows=%4d skill=%.3f [%.3f, %.3f]  enc=%.3f  "
                    "frac=%.2f  rho=%+.3f  top=%s"
                    % (
                        class_name,
                        block,
                        yb.size,
                        arm_skill,
                        low if low is not None else float("nan"),
                        high if high is not None else float("nan"),
                        reference,
                        (arm_skill / reference) if reference > 0 else float("nan"),
                        entry["arms"][block]["spearman_with_encoder_score"],
                        ",".join(feature_names[i] for i in order[:3]),
                    ),
                    flush=True,
                )
            report["blocks"][f"{dataset}/{class_name}"] = entry

    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / "metadata_route.json"
    path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print("\nwrote", path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--predictions", type=Path, default=PREDICTIONS)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--max-iter", type=int, default=150)
    parser.add_argument("--bootstrap", type=int, default=400)
    parser.add_argument("--repeats", type=int, default=8)
    parser.add_argument("--seed", type=int, default=20260828)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
