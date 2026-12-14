"""Shared analysis paths, run contracts and statistical summaries."""

from __future__ import annotations

import hashlib
import json
import os
import sys
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
SETTINGS_PATH = Path(
    os.environ.get("CTJEPA_ANALYSIS_PATHS", "configs/evaluation/analysis_checks.json")
)
SETTINGS = json.loads(SETTINGS_PATH.read_text())
RESULTS = Path(SETTINGS["results"])
CHECKPOINT = Path(SETTINGS["checkpoint"])
STAGE4 = Path(SETTINGS["stage4"])
FOUNDATION = Path(SETTINGS["foundation"])
C2ROOT = Path(SETTINGS["intervention_cache"])
PACKS = {"atlas": Path(SETTINGS["atlas_pack"]), "rex": Path(SETTINGS["rex_pack"])}
FAMILIES = {
    "atlas": ["kidney_lesion", "liver_lesion", "pancreatic_lesion"],
    "rex": ["2a", "2b", "2c", "2d"],
}
C2FAMILIES = [("atlas", "kidney_lesion"), ("atlas", "liver_lesion")] + [
    ("rex", c) for c in FAMILIES["rex"]
]
EXPECTED_C1 = {
    "atlas:kidney_lesion": 407,
    "atlas:liver_lesion": 276,
    "atlas:pancreatic_lesion": 219,
    "rex:2a": 237,
    "rex:2b": 306,
    "rex:2c": 363,
    "rex:2d": 419,
}
EXPECTED_C2 = {
    "atlas:kidney_lesion": (60, 48, 555),
    "atlas:liver_lesion": (402, 206, 4900),
    "rex:2a": (242, 141, 2784),
    "rex:2b": (280, 149, 3353),
    "rex:2c": (444, 218, 5146),
    "rex:2d": (288, 204, 2918),
}


def load(path):
    return json.loads(Path(path).read_text())


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def serial(value):
    if isinstance(value, dict):
        return {str(k): serial(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [serial(x) for x in value]
    if isinstance(value, np.generic):
        return serial(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if isinstance(value, Path):
        return str(value)
    return value


def output(path):
    p = Path(path).resolve()
    if not p.is_relative_to(root()):
        raise RuntimeError(f"Refusing write outside analysis output tree: {p}")
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def write_json(path, value):
    p = output(path)
    if p.exists():
        raise FileExistsError(f"Immutable output already exists: {p}")
    tmp = p.with_name(p.name + f".{os.getpid()}.partial")
    tmp.write_text(
        json.dumps(serial(value), indent=2, sort_keys=True, allow_nan=False) + "\n"
    )
    os.link(tmp, p)
    tmp.unlink()


def write_table(path, rows, metadata):
    import pyarrow as pa
    import pyarrow.parquet as pq

    p = output(path)
    if p.exists():
        raise FileExistsError(p)
    t = pa.Table.from_pylist(rows).replace_schema_metadata(
        {
            b"ctjepa_analysis_checks": json.dumps(
                serial(metadata), sort_keys=True
            ).encode()
        }
    )
    tmp = p.with_name(p.name + f".{os.getpid()}.partial")
    pq.write_table(t, tmp, compression="zstd", compression_level=6)
    os.link(tmp, p)
    tmp.unlink()


def receipt(path, hash_content=True):
    p = Path(path)
    s = p.stat()
    return {
        "path": str(p),
        "bytes": s.st_size,
        "mtime_ns": s.st_mtime_ns,
        **({"sha256": sha(p)} if hash_content else {}),
    }


def stable_seed(namespace, name):
    from ctjepa.evaluation.e3_replay import stable_seed as original

    return original(namespace, name)


def interval(values):
    return np.quantile(np.asarray(values), [0.025, 0.975]).tolist()


def tail_p(values):
    x = np.asarray(values)
    return min(1.0, 2 * (1 + min(np.sum(x <= 0), np.sum(x >= 0))) / (len(x) + 1))


def retained(events, min_events=8):
    by = defaultdict(list)
    for e in events:
        by[e["pair_id"]].append(e)
    return {k: v for k, v in sorted(by.items()) if len(v) >= min_events}


def pair_matrix(events, fields, min_events=8):
    by = retained(events, min_events)
    ids = list(by)
    if not ids:
        return ids, np.empty((0, len(fields))), np.array([], str), by
    x = np.array([[np.mean([e[f] for e in by[p]]) for f in fields] for p in ids], float)
    groups = np.array([str(by[p][0]["group_id"]) for p in ids])
    assert all(len({e["group_id"] for e in v}) == 1 for v in by.values())
    return ids, x, groups, by


def group_mean_draws(x, groups, seed, n=10000):
    unique, inv = np.unique(groups, return_inverse=True)
    sums = np.zeros((len(unique), x.shape[1]))
    np.add.at(sums, inv, x)
    counts = np.bincount(inv)
    w = np.random.default_rng(seed).multinomial(
        len(unique), np.full(len(unique), 1 / len(unique)), size=n
    )
    return (w @ sums) / (w @ counts)[:, None], w, inv


def correct(pvalues, method):
    # Stable sorting, preserving unsupported p=1 placeholders.
    items = sorted(pvalues.items(), key=lambda kv: (kv[1], kv[0]))
    m = len(items)
    out = {}
    if method == "holm":
        previous = 0.0
        for i, (key, p) in enumerate(items):
            previous = max(previous, min(1.0, p * (m - i)))
            out[key] = previous
    elif method == "bh":
        previous = 1.0
        for i in range(m - 1, -1, -1):
            key, p = items[i]
            previous = min(previous, p * m / (i + 1))
            out[key] = previous
    else:
        raise ValueError(method)
    return out


def summarize_effect(events, name):
    fields = [
        "delta",
        "cost_minus",
        "baseline",
        "raw",
        "signed_distance",
        "absolute_distance",
    ]
    ids, x, groups, by = pair_matrix(events, fields)
    if not ids:
        return {"pairs": 0, "groups": 0, "events": 0, "support_gate_passed": False}
    seed = stable_seed("e6-bootstrap", name)
    draws, _, _ = group_mean_draws(x, groups, seed)
    point = x.mean(0)
    metrics = {
        f: {"mean": point[i], "ci95": interval(draws[:, i])}
        for i, f in enumerate(fields)
    }
    metrics["delta"]["bootstrap_sign_p"] = (
        tail_p(draws[:, 0]) if len(ids) >= 100 else None
    )
    if np.all(draws[:, 1] > 1e-8):
        metrics["R_ctrl_percent"] = {
            "mean": -100 * point[0] / point[1],
            "ci95": interval(-100 * draws[:, 0] / draws[:, 1]),
        }
    else:
        metrics["R_ctrl_percent"] = {
            "mean": None,
            "ci95": [None, None],
            "reason": "control-cost denominator not positive in every draw",
        }
    metrics["control_minus_pathology_percent_baseline"] = {
        "mean": -100 * point[0] / point[2],
        "ci95": interval(-100 * draws[:, 0] / draws[:, 2]),
    }
    return {
        "pairs": len(ids),
        "groups": len(set(groups)),
        "events": sum(map(len, by.values())),
        "support_gate_passed": len(ids) >= 100,
        "seed": seed,
        "bootstrap": 10000,
        "metrics": metrics,
    }


def c1_statistics(rows, margin, bootstrap=1000):
    # Paired difference of the two marginal medians, not median paired change.
    rows = sorted(rows, key=lambda r: (r["sample_id"], r["category"]))
    x = np.array([[r["final_delta"], r["input_delta"]] for r in rows], float)
    groups = np.array([r["group_id"] for r in rows])
    unique = np.unique(groups)
    ix = [np.flatnonzero(groups == g) for g in unique]
    rng = np.random.default_rng(0)
    medians = np.array(
        [
            np.median(
                x[
                    np.concatenate(
                        [ix[i] for i in rng.integers(len(unique), size=len(unique))]
                    )
                ],
                axis=0,
            )
            for _ in range(bootstrap)
        ]
    )
    point = 100 * np.median(x, axis=0) / margin
    draws = 100 * medians / margin
    return {
        "n": len(rows),
        "groups": len(unique),
        "margin_logit": margin,
        "final_percent": point[0],
        "final_ci95": interval(draws[:, 0]),
        "input_percent": point[1],
        "input_ci95": interval(draws[:, 1]),
        "input_minus_final_pp": point[1] - point[0],
        "input_minus_final_ci95": interval(draws[:, 1] - draws[:, 0]),
        "tokens_removed_median": float(np.median([r["removed_tokens"] for r in rows])),
        "tokens_removed_iqr": np.quantile(
            [r["removed_tokens"] for r in rows], [0.25, 0.75]
        ).tolist(),
        "fraction_removed_median": float(
            np.median([r["removed_tokens"] / r["token_count"] for r in rows])
        ),
        "bootstrap": bootstrap,
        "seed": 0,
    }


def root():
    return Path(SETTINGS["output_root"]).resolve()


@lru_cache(maxsize=1)
def checkpoint_sha():
    return sha(CHECKPOINT)


def code_bindings():
    paths = sorted(
        p
        for directory in ("scripts", "src", "configs")
        for p in (REPO / directory).rglob("*")
        if p.is_file() and p.suffix in (".py", ".yaml", ".json")
    )
    return [{"path": str(p.resolve()), "sha256": sha(p)} for p in paths]


def verify():
    contract = load(root() / "contract.json")
    assert contract["settings"] == SETTINGS, "Paths changed; choose a fresh output root"
    assert contract["checkpoint_sha256"] == checkpoint_sha(), (
        "Production checkpoint changed"
    )
    for item in contract["code"]:
        assert sha(item["path"]) == item["sha256"], item["path"]
    return contract


def provenance():
    return {
        "contract_sha256": sha(root() / "contract.json"),
        "checkpoint_sha256": checkpoint_sha(),
        "command": sys.argv,
    }


def signature(path):
    return sha(root() / "contract.json") + ":" + sha(path)


def initialize():
    write_json(
        root() / "contract.json",
        {
            "settings": SETTINGS,
            "checkpoint_sha256": checkpoint_sha(),
            "code": code_bindings(),
            "input-deletion": {
                "parity_feature_max_abs": 0.0,
                "parity_feature_rmse": 0.0,
                "parity_logit_max_abs": 2e-4,
                "parity_deletion_max_abs": 2e-4,
            },
        },
    )
    print(root() / "contract.json")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Record paths, code and the production checkpoint for evaluation."
    )
    parser.add_argument("action", choices=["init"])
    parser.parse_args()
    initialize()
