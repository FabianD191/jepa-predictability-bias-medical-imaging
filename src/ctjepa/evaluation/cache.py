"""Checkpointable, low-inode, provenance-bearing embedding cache."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Iterable, Iterator

import numpy as np

from ctjepa.evaluation.contracts import EmbeddingProvenance, ScanEmbedding


def _atomic_json(path: Path, value: object) -> None:
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


TOKEN_DTYPES = {"float32": np.float32, "float16": np.float16}
#: Largest magnitude float16 represents. Encoder activations sit far below this,
#: but a silent inf would corrupt a probe rather than fail it, so writes check.
FLOAT16_MAX = 65504.0


class EmbeddingCache:
    """Atomic multi-scan NPZ shards with variable-length token offsets.

    Tokens may be stored as float16. The encoder runs under bfloat16 autocast, so
    its outputs carry an 8-bit mantissa; float16 has 10 and therefore loses
    nothing that was ever computed, while halving the cache and the probe's read
    volume. Only the exponent range is narrower, which the writer checks.

    Shard size is a deliberate knob: this filesystem bills inodes, so a large
    corpus wants few large shards rather than many small ones.
    """

    FORMAT = "ctjepa-scan-embedding-cache-v2"

    def __init__(
        self,
        root: Path | str,
        provenance: EmbeddingProvenance,
        *,
        token_dtype: str = "float32",
        shard_scans: int = 512,
    ) -> None:
        if token_dtype not in TOKEN_DTYPES:
            raise ValueError(f"token_dtype must be one of {sorted(TOKEN_DTYPES)}")
        if shard_scans <= 0:
            raise ValueError("shard_scans must be positive")
        self.root, self.provenance = Path(root), provenance
        self.token_dtype = token_dtype
        self.shard_scans = shard_scans
        self.shards, self.manifest_path = (
            self.root / "shards",
            self.root / "manifest.json",
        )

    def initialise(self) -> None:
        self.shards.mkdir(parents=True, exist_ok=True)
        serialised = json.loads(json.dumps(self.provenance.to_dict(), sort_keys=True))
        expected = {
            "format": self.FORMAT,
            "provenance": serialised,
            "storage": {"tokens": self.token_dtype, "arrays": "uncompressed_npz"},
        }
        if self.manifest_path.exists():
            actual = json.loads(self.manifest_path.read_text())
            if any(actual.get(k) != v for k, v in expected.items()):
                raise RuntimeError(
                    "cache provenance differs; use a fresh cache directory"
                )
        else:
            _atomic_json(
                self.manifest_path, {**expected, "completed": {}, "shard_records": []}
            )

    def _manifest(self) -> dict:
        self.initialise()
        return json.loads(self.manifest_path.read_text())

    def completed_ids(self) -> set[str]:
        return (
            set()
            if not self.manifest_path.exists()
            else set(json.loads(self.manifest_path.read_text()).get("completed", {}))
        )

    def _write_shard(self, values: list[ScanEmbedding]) -> int:
        if not values:
            return 0
        for value in values:
            value.validate()
        if len({v.sample_id for v in values}) != len(values):
            raise ValueError("duplicate sample_id within embedding shard")
        widths = {v.tokens.shape[1] for v in values}
        frames = {v.coordinate_frame for v in values}
        if len(widths) != 1 or len(frames) != 1:
            raise ValueError("one shard requires a common width and coordinate frame")
        manifest = self._manifest()
        already = set(manifest["completed"])
        if already & {v.sample_id for v in values}:
            raise RuntimeError("refusing to rewrite a completed sample")
        index = len(manifest["shard_records"])
        name = f"part-{index:06d}.npz"
        target = self.shards / name
        counts = np.asarray([v.tokens.shape[0] for v in values], dtype=np.int64)
        offsets = np.concatenate((np.zeros(1, dtype=np.int64), np.cumsum(counts)))
        if target.exists():
            with np.load(target, allow_pickle=False) as orphan:
                orphan_ids = [str(x) for x in orphan["sample_ids"]]
            if orphan_ids != [v.sample_id for v in values]:
                raise RuntimeError(f"conflicting orphan shard: {target}")
        else:
            stored = self._encode_tokens(values)
            temporary = target.with_name(f".{target.name}.{os.getpid()}.tmp.npz")
            np.savez(
                temporary,
                sample_ids=np.asarray([v.sample_id for v in values]),
                token_offsets=offsets,
                tokens=stored,
                coords_mm=np.concatenate(
                    [np.asarray(v.coords_mm, dtype=np.float32) for v in values]
                ),
                occupancy=np.concatenate(
                    [np.asarray(v.occupancy, dtype=np.float32) for v in values]
                ),
                token_extent_mm=np.stack(
                    [np.asarray(v.token_extent_mm, dtype=np.float32) for v in values]
                ),
                # Pooled is recomputed from the *stored* tokens so the contract's
                # "pooled is the mean of tokens" invariant survives quantisation.
                pooled=np.stack(
                    [
                        stored[int(offsets[i]) : int(offsets[i + 1])]
                        .astype(np.float64)
                        .mean(axis=0)
                        .astype(np.float32)
                        for i in range(len(values))
                    ]
                ),
                coordinate_frame=np.asarray(values[0].coordinate_frame),
            )
            temporary.replace(target)
        record = {
            "path": f"shards/{name}",
            "sample_ids": [v.sample_id for v in values],
            "token_counts": counts.tolist(),
            "width": next(iter(widths)),
            "bytes": target.stat().st_size,
        }
        manifest["shard_records"].append(record)
        for local, value in enumerate(values):
            manifest["completed"][value.sample_id] = [index, local]
        _atomic_json(self.manifest_path, manifest)
        return len(values)

    def _encode_tokens(self, values: list[ScanEmbedding]) -> np.ndarray:
        tokens = np.concatenate(
            [np.asarray(v.tokens, dtype=np.float32) for v in values]
        )
        if self.token_dtype == "float32":
            return tokens
        largest = float(np.abs(tokens).max()) if tokens.size else 0.0
        if largest > FLOAT16_MAX:
            raise RuntimeError(
                f"token magnitude {largest:.1f} exceeds float16 range "
                f"{FLOAT16_MAX}; re-extract with token_dtype float32"
            )
        return tokens.astype(np.float16)

    def write(self, value: ScanEmbedding) -> Path:
        self._write_shard([value])
        manifest = self._manifest()
        shard_index, _ = manifest["completed"][value.sample_id]
        return self.root / manifest["shard_records"][shard_index]["path"]

    def write_many(
        self, values: Iterable[ScanEmbedding], *, shard_scans: int | None = None
    ) -> int:
        shard_scans = self.shard_scans if shard_scans is None else shard_scans
        if shard_scans <= 0:
            raise ValueError("shard_scans must be positive")
        pending = []
        count = 0
        for value in values:
            pending.append(value)
            if len(pending) == shard_scans:
                count += self._write_shard(pending)
                pending = []
        return count + self._write_shard(pending)

    @staticmethod
    def _decode(path: Path) -> list[ScanEmbedding]:
        with np.load(path, allow_pickle=False) as data:
            sample_ids = [str(x) for x in data["sample_ids"]]
            offsets = data["token_offsets"]
            frame = str(data["coordinate_frame"].item())
            result = []
            for i, sample_id in enumerate(sample_ids):
                start, stop = int(offsets[i]), int(offsets[i + 1])
                result.append(
                    ScanEmbedding(
                        sample_id,
                        # Widened at the boundary so a float16 cache is
                        # indistinguishable to every consumer.
                        np.asarray(data["tokens"][start:stop], dtype=np.float32),
                        data["coords_mm"][start:stop],
                        data["occupancy"][start:stop],
                        data["token_extent_mm"][i],
                        data["pooled"][i],
                        frame,
                    ).validate()
                )
        return result

    def read(self, sample_id: str) -> ScanEmbedding:
        manifest = self._manifest()
        if sample_id not in manifest["completed"]:
            raise KeyError(sample_id)
        shard_index, local = manifest["completed"][sample_id]
        values = self._decode(
            self.root / manifest["shard_records"][shard_index]["path"]
        )
        if values[local].sample_id != sample_id:
            raise RuntimeError("cache index/sample mismatch")
        return values[local]

    def iter_values(self) -> Iterator[ScanEmbedding]:
        manifest = self._manifest()
        for record in manifest["shard_records"]:
            yield from self._decode(self.root / record["path"])
