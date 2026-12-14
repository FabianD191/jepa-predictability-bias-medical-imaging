"""Hidden-token recovery: pooled and family-specific anatomy/finding tasks."""

import hashlib as hashlib
import json as json
from collections import Counter as Counter
from collections import defaultdict as defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from sklearn.metrics import average_precision_score

from scripts import recovery_helpers as base
from scripts.recovery_helpers import atomic_json as atomic_json
from scripts.recovery_helpers import finite as finite
from scripts.recovery_helpers import read_rows
from scripts.recovery_helpers import record as record
from scripts.recovery_helpers import require as require
from scripts.recovery_helpers import sha as sha
from scripts.recovery_helpers import training_sample as training_sample
from scripts.recovery_helpers import verify as verify
from scripts.recovery_helpers import write_rows as write_rows

REPO = base.REPO
ROOT = REPO / "results/evaluation/recovery"
CONTRACT = ROOT / "analysis_contract.json"
CACHE = Path("data/analysis/recovery-predictions")
SEED = base.SEED
BOOTSTRAPS = 1000
TRAIN_CAP = 50000
LEVELS = ("baseline", "predicted", "teacher", "rich_baseline")
SCOPES = [
    ("atlas", "pooled", 7),
    ("atlas", "pooled_no_pancreas", 3),
    ("atlas", "kidney_lesion", 1),
    ("atlas", "liver_lesion", 2),
    ("atlas", "pancreatic_lesion", 4),
    ("rex", "pooled", 15),
    ("rex", "2a", 1),
    ("rex", "2b", 2),
    ("rex", "2c", 4),
    ("rex", "2d", 8),
]
TOKEN_COLUMNS = [
    "dataset",
    "sample_id",
    "group_id",
    "outer_fold",
    "token",
    "organ_label",
    "positive_broad_bits",
    "parent_broad_bits",
    "all_pathology_voxels",
    "reference_extra",
    "occupancy",
    "position_z",
    "position_y",
    "position_x",
]
PRED_COLUMNS = [
    "sample_id",
    "token",
    "mask_replay",
    "mask_family",
    "visible_token_budget",
    "target_token_budget",
    "nearest_visible_mm",
]


def scope_key(ds, scope):
    return ds + "-" + scope


def row_key(r):
    return f"{r['sample_id']}:{r['token']}:{r['mask_replay']}"


def key_hash(rows):
    h = hashlib.sha256()
    for i, r in enumerate(rows):
        if i:
            h.update(b"\n")
        h.update(row_key(r).encode())
    return h.hexdigest()


def roles(row, bits):
    positive = bool(row["positive_broad_bits"] & bits)
    negative = (
        bool(row["parent_broad_bits"] & bits) and row["all_pathology_voxels"] == 0
    )
    return positive or negative, int(positive)


def in_scope_category(ds, category, bits):
    return category in base.CATEGORIES[ds] and bool(
        bits & (1 << base.CATEGORIES[ds].index(category))
    )


def load_scope(ds, bits, source, features=False):
    """All broad positives and clean same-parent negatives, plus fixed anatomy extras.

    Retain every source scan with at least one pathology-task target row, including
    negative-only scans. No matched-control or legacy-scan eligibility condition.
    """
    rows, source_ids = [], set()
    names = None
    for shard in sorted(source["datasets"][ds]["shards"], key=int):
        part = f"part-{int(shard):04d}.parquet"
        receipt = json.loads(
            (
                base.OUTPUT / "receipts" / ds / part.replace(".parquet", ".json")
            ).read_text()
        )
        names = names or receipt["organ_names"]
        for scan in read_rows(base.OUTPUT / "scans" / ds / "parts" / part):
            if any(
                r["region_kind"] == "pathology"
                and in_scope_category(ds, r["category"], bits)
                for r in json.loads(scan["entities_json"])
            ):
                source_ids.add(scan["sample_id"])
        columns = TOKEN_COLUMNS + (["teacher_feature_f16"] if features else [])
        selected = {}
        for r in read_rows(base.OUTPUT / "tokens" / ds / "parts" / part, columns):
            included, positive = roles(r, bits)
            if r["sample_id"] in source_ids and (included or r["reference_extra"]):
                r["pathology_label"] = positive if included else -1
                selected[(r["sample_id"], r["token"])] = r
        columns = PRED_COLUMNS + (["predicted_feature_f16"] if features else [])
        for batch in pq.ParquetFile(
            base.OUTPUT / "predictions" / ds / "parts" / part
        ).iter_batches(columns=columns, batch_size=8192):
            for p in batch.to_pylist():
                r = selected.get((p["sample_id"], p["token"]))
                if r is not None:
                    rows.append({**r, **p})
    eligible_ids = {r["sample_id"] for r in rows if r["pathology_label"] >= 0}
    rows = [r for r in rows if r["sample_id"] in eligible_ids]
    rows.sort(key=lambda r: (r["sample_id"], r["token"], r["mask_replay"]))
    return rows, {
        "source_scan_ids": sorted(source_ids),
        "eligible_scan_ids": sorted(eligible_ids),
        "excluded_no_pathology_task_rows": sorted(source_ids - eligible_ids),
        "organ_names": names,
    }


def task_rows(rows, task, edges):
    kept, labels = [], []
    for r in rows:
        if task == "anatomy":
            if r["organ_label"] <= 0:
                continue
            label = r["organ_label"]
        else:
            if r["pathology_label"] < 0:
                continue
            label = r["pathology_label"]
            if task != "pathology":
                raise ValueError(task)
        kept.append(r)
        labels.append(label)
    return kept, np.asarray(labels, dtype=int)


def split_support(labels, folds, seed=SEED):
    required = set(np.unique(labels))
    issues = []
    for outer in sorted(set(folds)):
        inner_folds = sorted(set(folds[folds != outer]))
        if len(inner_folds) < 2:
            issues.append({"outer": int(outer), "reason": "insufficient folds"})
            continue
        inner = inner_folds[seed % len(inner_folds)]
        for name, mask in [
            ("fit", (folds != outer) & (folds != inner)),
            ("validation", folds == inner),
        ]:
            missing = required - set(labels[mask])
            if missing:
                issues.append(
                    {
                        "outer": int(outer),
                        "split": name,
                        "missing_classes": sorted(map(int, missing)),
                    }
                )
    return issues


def population(rows, labels, names):
    n = len(rows)
    require(n > 0, "Empty task population")
    classes = np.unique(labels)
    result = {
        "rows": n,
        "tokens": len({(r["sample_id"], r["token"]) for r in rows}),
        "scans": len({r["sample_id"] for r in rows}),
        "groups": len({r["group_id"] for r in rows}),
        "keys_sha256": key_hash(rows),
        "classes": {},
    }
    for cls in classes:
        local = [r for r, label in zip(rows, labels) if label == cls]
        tokens = {(r["sample_id"], r["token"]) for r in local}
        result["classes"][str(cls)] = {
            "name": names.get(int(cls), str(cls)),
            "rows": len(local),
            "prevalence": len(local) / n,
            "tokens": len(tokens),
            "token_prevalence": len(tokens) / result["tokens"],
            "scans": len({r["sample_id"] for r in local}),
            "groups": len({r["group_id"] for r in local}),
            "fold_rows": dict(Counter(str(r["outer_fold"]) for r in local)),
        }
    priors = np.asarray([x["prevalence"] for x in result["classes"].values()])
    entropy = -np.sum(priors * np.log(priors))
    result.update(
        {
            "label_entropy_nats": float(entropy),
            "effective_class_count": float(np.exp(entropy)),
            "majority_class_fraction": float(priors.max()),
            "split_support_issues": split_support(
                labels, np.asarray([r["outer_fold"] for r in rows])
            ),
        }
    )
    return result


def metric_skill(labels, probabilities, classes, task, weights=None):
    weights = np.ones(len(labels)) if weights is None else np.asarray(weights)
    indices = [list(classes).index(1)] if task == "pathology" else range(len(classes))
    values = []
    for j in indices:
        y = labels == classes[j]
        prevalence = np.average(y, weights=weights)
        if not 0 < prevalence < 1:
            return float("nan")
        ap = average_precision_score(y, probabilities[:, j], sample_weight=weights)
        values.append((ap - prevalence) / (1 - prevalence))
    return float(np.mean(values))


class ClassScorer:
    """Exact weighted AP for every class, with a reusable tie-aware score sort."""

    def __init__(self, labels, probabilities, classes):
        self.data = []
        for j, cls in enumerate(classes):
            order = np.argsort(-probabilities[:, j], kind="stable")
            scores = probabilities[order, j]
            ends = np.r_[np.flatnonzero(np.diff(scores)), len(labels) - 1]
            self.data.append((order, (labels[order] == cls).astype(float), ends))

    def __call__(self, weights):
        values = []
        for order, y, ends in self.data:
            w = weights[order]
            total = w.sum()
            positive = np.sum(w * y)
            if not 0 < positive < total:
                values.append((np.nan, np.nan, np.nan))
                continue
            tp = np.cumsum(w * y)[ends]
            seen = np.cumsum(w)[ends]
            precision = np.divide(tp, seen, out=np.zeros_like(tp), where=seen > 0)
            ap = np.sum(np.diff(np.r_[0.0, tp]) / positive * precision)
            prevalence = positive / total
            values.append((ap, (ap - prevalence) / (1 - prevalence), prevalence))
        return np.asarray(values)


def primary_values(class_values, classes, task):
    return (
        class_values[..., list(classes).index(1), 1]
        if task == "pathology"
        else class_values[..., :, 1].mean(axis=-1)
    )


def interval(values):
    a = np.asarray(values, dtype=float)
    a = a[np.isfinite(a)]
    return np.percentile(a, [2.5, 97.5]).tolist() if len(a) else [None, None]


def verify_run():
    c = json.loads(CONTRACT.read_text())
    verify(c["code_files"] + c["bindings"])
    source = json.loads(base.CONTRACT.read_text())
    require(
        base.verify_execution(source) == c["source_execution_amendment_sha256"],
        "Source execution changed",
    )
    return c, source
