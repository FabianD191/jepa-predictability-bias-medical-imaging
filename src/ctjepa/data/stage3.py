"""Authoritative indexed reader for the canonical stage3 corpus.

All component locations come from ``shard_index.parquet``.  No member or shard
name is inferred from a sample identifier.
"""

from __future__ import annotations

import hashlib
import io
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pyarrow.compute as pc
import pyarrow.parquet as pq
import zstandard as zstd

CANONICAL_SPACING_XYZ = (1.0, 1.0, 1.5)
CANONICAL_SPACING_ZYX = (1.5, 1.0, 1.0)
WORKING_SPACING_XYZ = (1.5, 1.5, 3.0)
WORKING_SPACING_ZYX = (3.0, 1.5, 1.5)


def read_indexed_member(shard_path: Path, byte_offset: int, byte_length: int) -> bytes:
    """Read exactly one payload using authoritative byte offsets."""
    with shard_path.open("rb") as handle:
        handle.seek(byte_offset)
        payload = handle.read(byte_length)
    if len(payload) != byte_length:
        raise IOError(
            f"indexed member truncated: wanted {byte_length}, got {len(payload)}"
        )
    return payload


def decode_array(payload: bytes) -> np.ndarray:
    """Decode an individually zstd-compressed, pickle-free NumPy payload."""
    raw = zstd.ZstdDecompressor().decompress(payload)
    return np.load(io.BytesIO(raw), allow_pickle=False)


@dataclass(frozen=True)
class IndexEntry:
    sample_id: str
    component: str
    shard_path: str
    member_name: str
    byte_offset: int
    byte_length: int
    payload_sha256: str
    uncompressed_length: int


class Stage3Corpus:
    """Manifest and component-index access for stage3."""

    def __init__(self, run_root: Path | str) -> None:
        self.run_root = Path(run_root)
        required = ("manifest.parquet", "shard_index.parquet")
        missing = [name for name in required if not (self.run_root / name).is_file()]
        if missing:
            raise FileNotFoundError(f"missing stage3 metadata: {missing}")

    def manifest(self, columns: Iterable[str] | None = None):
        return pq.read_table(
            self.run_root / "manifest.parquet",
            columns=None if columns is None else list(columns),
        )

    def included_manifest(self, columns: Iterable[str] | None = None):
        requested = (
            None if columns is None else list(dict.fromkeys([*columns, "qc_status"]))
        )
        table = self.manifest(requested)
        table = table.filter(pc.equal(table["qc_status"], "included"))
        if columns is not None and "qc_status" not in columns:
            table = table.select(list(columns))
        return table

    def entries(
        self, sample_ids: Iterable[str], components: Iterable[str]
    ) -> dict[tuple[str, str], IndexEntry]:
        wanted_ids = set(sample_ids)
        wanted_components = set(components)
        columns = [
            "sample_id",
            "component",
            "shard_path",
            "member_name",
            "byte_offset",
            "byte_length",
            "payload_sha256",
            "uncompressed_length",
        ]
        table = pq.read_table(self.run_root / "shard_index.parquet", columns=columns)
        result: dict[tuple[str, str], IndexEntry] = {}
        for row in table.to_pylist():
            if (
                row["sample_id"] not in wanted_ids
                or row["component"] not in wanted_components
            ):
                continue
            entry = IndexEntry(
                sample_id=row["sample_id"],
                component=row["component"],
                shard_path=row["shard_path"],
                member_name=row["member_name"],
                byte_offset=int(row["byte_offset"]),
                byte_length=int(row["byte_length"]),
                payload_sha256=row["payload_sha256"],
                uncompressed_length=int(row["uncompressed_length"]),
            )
            result[(entry.sample_id, entry.component)] = entry
        return result

    def read_payload(self, entry: IndexEntry, verify_sha256: bool = False) -> bytes:
        payload = read_indexed_member(
            self.run_root / entry.shard_path,
            entry.byte_offset,
            entry.byte_length,
        )
        if verify_sha256:
            actual = hashlib.sha256(payload).hexdigest()
            if actual != entry.payload_sha256:
                raise ValueError(
                    f"checksum mismatch for {entry.sample_id}/{entry.component}"
                )
        return payload

    def read_array(self, entry: IndexEntry, verify_sha256: bool = False) -> np.ndarray:
        return decode_array(self.read_payload(entry, verify_sha256=verify_sha256))

    def read_json(
        self, entry: IndexEntry, verify_sha256: bool = False
    ) -> dict[str, Any]:
        return json.loads(self.read_payload(entry, verify_sha256=verify_sha256))


def assert_canonical_geometry(
    row: dict[str, Any], image_shape: tuple[int, ...]
) -> None:
    """Enforce the binding XYZ/ZYX convention from design spec §1 and §3."""
    shape = tuple(int(value) for value in row["array_shape_zyx"])
    spacing_xyz = tuple(float(value) for value in row["canonical_spacing_xyz"])
    if shape != tuple(image_shape):
        raise AssertionError(f"manifest {shape=} does not match image {image_shape=}")
    if spacing_xyz != CANONICAL_SPACING_XYZ:
        raise AssertionError(f"unexpected canonical XYZ spacing: {spacing_xyz}")
    spacing_zyx = tuple(reversed(spacing_xyz))
    if spacing_zyx != CANONICAL_SPACING_ZYX:
        raise AssertionError(f"XYZ→ZYX reversal failed: {spacing_zyx}")
    bbox = tuple(int(value) for value in row["body_bbox_zyx_exclusive"])
    if len(bbox) != 6:
        raise AssertionError(f"expected six bbox coordinates, got {bbox}")
    starts = bbox[:3]
    stops = bbox[3:]
    if not all(0 <= lo < hi <= extent for lo, hi, extent in zip(starts, stops, shape)):
        raise AssertionError(f"invalid exclusive bbox {bbox} for shape {shape}")
    extent_mm_zyx = tuple(
        (hi - lo) * spacing for lo, hi, spacing in zip(starts, stops, spacing_zyx)
    )
    if not all(value > 0 for value in extent_mm_zyx):
        raise AssertionError(f"non-positive body bbox extent in mm: {extent_mm_zyx}")
