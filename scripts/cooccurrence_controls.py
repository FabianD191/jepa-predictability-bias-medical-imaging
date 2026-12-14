#!/usr/bin/env python3
"""H3: the co-occurring-finding route to a scan-level label.

H1 shows several classes lose almost none of their decision margin when the
finding's own tokens are deleted, and H2 shows the AbdomenAtlas classes are
recoverable from the acquisition fingerprint alone.  Neither explains ReX
nodules/masses or scarring/fibrosis: those are not acquisition-confounded, yet
their own tokens contribute essentially nothing.  The remaining candidate is
that the label is carried by *other findings that co-occur with it*.

This fits a grouped cross-fitted model of each target label from the other
labels in the same annotation schema and nothing else, giving a fourth route
alongside the finding's own tokens, the acquisition fingerprint and global
appearance.  ReX labels are positive-unlabelled, so this measures co-*mention*
rather than co-occurrence and is reported as such.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupKFold

PREDICTIONS = Path("results/evaluation/mil-localization")
OUTPUT = Path("results/evaluation/cooccurrence")
CLASSES = {
    "atlas": ["liver_lesion", "pancreatic_lesion", "kidney_lesion"],
    "rex": ["2a", "2b", "2c", "2d"],
}


def _skill(y, s):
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
    return (
        (float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5)))
        if values
        else (None, None)
    )


def run(args: argparse.Namespace) -> None:
    report = {"format": "ctjepa-v2-h3-cooccurrence-v1", "classes": {}}
    for dataset, wanted in CLASSES.items():
        archive = np.load(
            args.predictions / dataset / "predictions.npz", allow_pickle=True
        )
        names = [str(v) for v in archive["label_names"]]
        labels, scores = archive["labels"], archive["scores"]
        groups = np.array([str(g) for g in archive["group_ids"]])
        print(f"\n=== {dataset} ({len(names)} labels)", flush=True)
        for class_name in wanted:
            if class_name not in names:
                continue
            column = names.index(class_name)
            known = ~np.isnan(labels[:, column])
            y = labels[known, column].astype(int)
            if y.sum() < 20:
                continue
            others = np.delete(labels[known], column, axis=1)
            # unknown entries in the conditioning labels become an explicit level
            X = np.concatenate(
                [np.nan_to_num(others, nan=0.0), np.isnan(others).astype(float)], axis=1
            )
            g, encoder = groups[known], scores[known, column]
            out_of_fold = np.zeros(y.size)
            for train, test in GroupKFold(n_splits=5).split(X, y, g):
                model = LogisticRegression(max_iter=2000, C=1.0)
                model.fit(X[train], y[train])
                out_of_fold[test] = model.predict_proba(X[test])[:, 1]
            skill = _skill(y, out_of_fold)
            low, high = _bootstrap(y, out_of_fold, g, args.bootstrap, args.seed)
            reference = _skill(y, encoder)
            partners = np.delete(np.asarray(names), column)
            model = LogisticRegression(max_iter=2000, C=1.0).fit(X, y)
            order = np.argsort(-np.abs(model.coef_[0][: partners.size]))[:3]
            report["classes"][f"{dataset}/{class_name}"] = {
                "n": int(y.size),
                "positives": int(y.sum()),
                "auroc": float(roc_auc_score(y, out_of_fold)),
                "skill": skill,
                "skill_95ci": [low, high],
                "encoder_skill": reference,
                "fraction_of_encoder_skill": skill / reference
                if reference > 0
                else None,
                "spearman_with_encoder_score": float(
                    spearmanr(out_of_fold, encoder).statistic
                ),
                "top_partner_labels": [
                    {"label": str(partners[i]), "coefficient": float(model.coef_[0][i])}
                    for i in order
                ],
                "label_semantics": (
                    "positive-unlabelled co-mention"
                    if dataset == "rex"
                    else "exhaustive co-occurrence"
                ),
            }
            entry = report["classes"][f"{dataset}/{class_name}"]
            print(
                "   %-18s n=%4d skill=%.3f [%.3f, %.3f]  enc=%.3f  frac=%.2f  rho=%+.3f  partners=%s"
                % (
                    class_name,
                    y.size,
                    skill,
                    low,
                    high,
                    reference,
                    entry["fraction_of_encoder_skill"] or float("nan"),
                    entry["spearman_with_encoder_score"],
                    ",".join(str(partners[i]) for i in order),
                ),
                flush=True,
            )

    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / "cooccurrence_route.json"
    path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print("\nwrote", path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, default=PREDICTIONS)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=20260828)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
