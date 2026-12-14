"""Manuscript pretraining membership and integrity validation."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Iterable, Mapping

import pyarrow as pa
import pyarrow.parquet as pq

MANUSCRIPT_POLICY = "manuscript_v1"
SPLIT_POLICIES = (MANUSCRIPT_POLICY,)
EXPECTED_RECORDS = {
    MANUSCRIPT_POLICY: {
        "abdomen_atlas_mini": (7333, 1863),
        "ct_rate": (37126, 12256),
        "merlin": (12255, 13231),
        "nlst": (56897, 13780),
    }
}
PLAN_METADATA_KEY = b"ctjepa_stage4_plan"


def clean(value: Any) -> str:
    return "" if value is None else str(value).strip()


def _stable_key(seed: int, *parts: object) -> bytes:
    return hashlib.sha256(
        "\0".join([str(seed), *(str(part) for part in parts)]).encode()
    ).digest()


def _acquisition_id(row: Mapping[str, Any]) -> str:
    return (
        f"ct_rate::{row['scan_id']}"
        if row["dataset"] == "ct_rate"
        else str(row["sample_id"])
    )


def membership_digest(rows: Iterable[Mapping[str, Any]]) -> str:
    """Digest only membership and semantic roles, independent of row order."""
    digest = hashlib.sha256()
    for row in sorted(rows, key=lambda value: str(value["sample_id"])):
        roles = sorted(str(value) for value in (row.get("evaluation_roles") or []))
        digest.update(
            (
                f"{row['sample_id']}\0{int(bool(row['corrected_pretrain']))}\0"
                f"{','.join(roles)}\n"
            ).encode()
        )
    return digest.hexdigest()


def _read_plan_metadata(table: pa.Table) -> dict[str, Any]:
    raw = (table.schema.metadata or {}).get(PLAN_METADATA_KEY)
    return json.loads(raw) if raw else {}


def split_plan_info(
    path: Path | str,
    *,
    expected_policy: str | None = None,
    validate_digest: bool = True,
) -> dict[str, Any]:
    """Read and validate policy identity from a sampling sidecar.

    The manuscript policy is the default when the optional ID is absent.
    """
    path = Path(path)
    schema = pq.read_schema(path)
    raw = (schema.metadata or {}).get(PLAN_METADATA_KEY)
    metadata = json.loads(raw) if raw else {}
    policy = str(metadata.get("split_policy_id", MANUSCRIPT_POLICY))
    if policy not in SPLIT_POLICIES:
        raise RuntimeError(f"{path}: unknown split policy {policy!r}")
    if expected_policy is not None and policy != expected_policy:
        raise RuntimeError(
            f"{path}: split policy {policy!r} does not match configured "
            f"{expected_policy!r}"
        )
    columns = ["sample_id", "corrected_pretrain"]
    if "evaluation_roles" in schema.names:
        columns.append("evaluation_roles")
    rows = pq.read_table(path, columns=columns).to_pylist()
    for row in rows:
        row.setdefault("evaluation_roles", [])
    actual_digest = membership_digest(rows)
    stored_digest = metadata.get("split_membership_digest")
    if validate_digest and stored_digest and stored_digest != actual_digest:
        raise RuntimeError(
            f"{path}: split membership digest changed: "
            f"{actual_digest} != {stored_digest}"
        )
    return {
        **metadata,
        "split_policy_id": policy,
        "split_membership_digest": actual_digest,
    }
