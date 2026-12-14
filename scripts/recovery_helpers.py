"""Selection and verification for hidden-token recovery."""

from __future__ import annotations

import hashlib
import json
import os
from collections import defaultdict
from pathlib import Path as Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
REPORT = REPO / "results/evaluation/recovery-extraction"
CONTRACT = REPORT / "analysis_contract.json"
OUTPUT = Path("data/analysis/recovery-features")
PARTS = {"atlas": 128, "rex": 64}
CATEGORIES = {
    "atlas": ["kidney_lesion", "liver_lesion", "pancreatic_lesion", "colon_lesion"],
    "rex": ["2a", "2b", "2c", "2d"],
}
LEGACY_BITS = {"atlas": 3, "rex": 15}
SEED = 20260908
META = b"ctjepa_v3_e4"
FORMAT = "ctjepa-v3-e4-control-sensitivity-v1"
# All eligible held-out rows are scored. Only probe fitting is bounded.
TRAIN_CAP = 50000


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def record(path):
    path = Path(path).resolve()
    return {"path": str(path), "bytes": path.stat().st_size, "sha256": sha(path)}


def verify(items):
    for item in items:
        require(
            sha(item["path"]) == item["sha256"], f"Frozen input changed: {item['path']}"
        )


def verify_execution(contract):
    """Verify the code snapshot bound by this extraction run."""
    verify(contract["code_files"])
    return None


def validate_empty_scan(row):
    """An empty broad candidate is accountable, but must never remove a legacy scan."""
    require(
        row["status"] == "no_eligible_tokens_after_replay",
        "Unexpected empty-scan status",
    )
    require(
        not row["legacy_scan"] and row["source_legacy_entities"] == 0,
        "Cannot skip a legacy comparison scan",
    )
    require(
        row["saved_tokens"] == row["prediction_rows"] == 0,
        "Empty scan contains output rows",
    )
    evidence = json.loads(row["empty_evidence_json"])
    require(
        all(
            evidence[key] == 0
            for key in (
                "positive_candidate_tokens",
                "parent_candidate_tokens",
                "anatomy_labelled_tokens",
            )
        ),
        "Empty scan still contains eligible candidates",
    )
    expected_replays = list(range(8)) if row["retained_body_tokens"] else []
    require(
        sorted(m["replay"] for m in json.loads(row["masks_json"])) == expected_replays,
        "Empty-scan mask accounting mismatch",
    )


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.partial")
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")
    tmp.replace(path)


def read_rows(path, columns=None):
    import pyarrow.parquet as pq

    part = pq.ParquetFile(path)
    return part.read(columns=columns).to_pylist() if part.metadata.num_rows else []


def write_rows(path, rows, metadata):
    import pyarrow as pa
    import pyarrow.parquet as pq

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.partial")
    table = pa.Table.from_pylist(rows).replace_schema_metadata(
        {META: json.dumps(metadata, sort_keys=True).encode()}
    )
    pq.write_table(table, tmp, compression="zstd", compression_level=6)
    tmp.replace(path)


def category(entity, dataset):
    return entity["lesion_class" if dataset == "atlas" else "category"]


def eligible(entity, dataset):
    return (
        bool(
            entity["unseen_cv_eligible" if dataset == "atlas" else "canonical_nonempty"]
        )
        and entity["crop_status"] != "excluded"
    )


def finite(value):
    if isinstance(value, dict):
        return {str(k): finite(v) for k, v in value.items()}
    if isinstance(value, (tuple, list, np.ndarray)):
        return [finite(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    return value


def training_sample(indices, groups, labels, keys, limit=TRAIN_CAP, seed=SEED):
    """Proportional group/class strata; every stratum retained, with design weights.

    Weights restore the full training-row distribution and are normalised to
    mean one so the regularisation scale uses the actual fitting sample size.
    No held-out row is removed. Selection priorities are stable across variants.
    """
    indices = np.asarray(indices, dtype=int)
    if len(indices) <= limit:
        return indices, np.ones(len(indices))
    strata = defaultdict(list)
    for i in indices:
        strata[(str(groups[i]), int(labels[i]))].append(int(i))
    require(
        len(strata) <= limit,
        "Fitting budget cannot represent every group/class stratum",
    )
    ordered = sorted(strata)
    sizes = np.asarray([len(strata[s]) for s in ordered])
    # One guaranteed row per stratum, remainder proportional to residual size.
    ideal = (limit - len(sizes)) * (sizes - 1) / (sizes - 1).sum()
    quotas = 1 + np.floor(ideal).astype(int)
    for j in np.argsort(-(ideal - np.floor(ideal)), kind="stable")[
        : limit - quotas.sum()
    ]:
        quotas[j] += 1
    chosen, weights = [], []
    for s, size, quota in zip(ordered, sizes, quotas):
        candidates = sorted(
            strata[s],
            key=lambda i: hashlib.blake2b(
                f"{seed}:{keys[i]}".encode(), digest_size=8
            ).digest(),
        )[:quota]
        chosen.extend(candidates)
        weights.extend([float(size / quota)] * quota)
    order = np.argsort(chosen)
    weights = np.asarray(weights)[order]
    return np.asarray(chosen)[order], weights / weights.mean()
