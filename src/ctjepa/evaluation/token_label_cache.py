"""Checkpointable low-inode cache for token organ labels and organ centroids."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Iterator

import numpy as np


@dataclass(frozen=True)
class TokenAnnotation:
    sample_id: str
    labels: np.ndarray
    organ_centroids_mm: np.ndarray
    organ_voxel_counts: np.ndarray

    def validate(self, classes: int) -> "TokenAnnotation":
        labels = np.asarray(self.labels)
        centroids = np.asarray(self.organ_centroids_mm)
        counts = np.asarray(self.organ_voxel_counts)
        if not self.sample_id or labels.ndim != 1 or labels.size == 0:
            raise ValueError("invalid token annotation")
        if labels.min(initial=0) < 0 or labels.max(initial=0) > classes:
            raise ValueError("organ label out of range")
        if centroids.shape != (classes, 3) or counts.shape != (classes,):
            raise ValueError("organ centroid/count shape differs")
        if np.any(counts < 0) or np.any(np.isinf(centroids)):
            raise ValueError("invalid centroid/count values")
        if (
            np.any((counts == 0) != np.isnan(centroids).all(axis=1))
            or not np.isfinite(centroids[counts > 0]).all()
        ):
            raise ValueError("centroid missingness must match zero organ count")
        return self


def _atomic_json(path: Path, value: object) -> None:
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


class TokenLabelCache:
    FORMAT = "ctjepa-token-label-cache-v1"

    def __init__(
        self,
        root: Path | str,
        *,
        organ_names: Iterable[str],
        provenance: dict[str, Any],
    ) -> None:
        self.root = Path(root)
        self.organ_names = tuple(organ_names)
        self.provenance = provenance
        self.shards = self.root / "shards"
        self.manifest_path = self.root / "manifest.json"

    def initialise(self) -> None:
        self.shards.mkdir(parents=True, exist_ok=True)
        expected = {
            "format": self.FORMAT,
            "organ_names": self.organ_names,
            "provenance": self.provenance,
        }
        if self.manifest_path.exists():
            actual = json.loads(self.manifest_path.read_text())
            if any(
                actual.get(k) != json.loads(json.dumps(v)) for k, v in expected.items()
            ):
                raise RuntimeError(
                    "token-label cache provenance differs; use a fresh directory"
                )
        else:
            _atomic_json(
                self.manifest_path, {**expected, "completed": {}, "shard_records": []}
            )

    def _manifest(self) -> dict[str, Any]:
        self.initialise()
        return json.loads(self.manifest_path.read_text())

    def completed_ids(self) -> set[str]:
        return (
            set()
            if not self.manifest_path.exists()
            else set(json.loads(self.manifest_path.read_text()).get("completed", {}))
        )

    def _write_shard(self, values: list[TokenAnnotation]) -> int:
        if not values:
            return 0
        classes = len(self.organ_names)
        for value in values:
            value.validate(classes)
        if len({x.sample_id for x in values}) != len(values):
            raise ValueError("duplicate token-label sample within shard")
        manifest = self._manifest()
        ids = [x.sample_id for x in values]
        if set(ids) & set(manifest["completed"]):
            raise RuntimeError("refusing to rewrite completed token labels")
        index = len(manifest["shard_records"])
        name = f"part-{index:06d}.npz"
        target = self.shards / name
        counts = np.asarray([len(x.labels) for x in values], dtype=np.int64)
        offsets = np.concatenate((np.zeros(1, dtype=np.int64), np.cumsum(counts)))
        if target.exists():
            with np.load(target, allow_pickle=False) as old:
                orphan = [str(x) for x in old["sample_ids"]]
            if orphan != ids:
                raise RuntimeError(f"conflicting orphan token-label shard {target}")
        else:
            temporary = target.with_name(f".{target.name}.{os.getpid()}.tmp.npz")
            np.savez(
                temporary,
                sample_ids=np.asarray(ids),
                token_offsets=offsets,
                labels=np.concatenate(
                    [np.asarray(x.labels, dtype=np.uint8) for x in values]
                ),
                organ_centroids_mm=np.stack(
                    [np.asarray(x.organ_centroids_mm, dtype=np.float32) for x in values]
                ),
                organ_voxel_counts=np.stack(
                    [np.asarray(x.organ_voxel_counts, dtype=np.int64) for x in values]
                ),
            )
            temporary.replace(target)
        record = {
            "path": f"shards/{name}",
            "sample_ids": ids,
            "token_counts": counts.tolist(),
            "bytes": target.stat().st_size,
        }
        manifest["shard_records"].append(record)
        for local, sample_id in enumerate(ids):
            manifest["completed"][sample_id] = [index, local]
        _atomic_json(self.manifest_path, manifest)
        return len(values)

    def write_many(
        self, values: Iterable[TokenAnnotation], *, shard_scans: int = 64
    ) -> int:
        pending = []
        total = 0
        for value in values:
            pending.append(value)
            if len(pending) == shard_scans:
                total += self._write_shard(pending)
                pending = []
        return total + self._write_shard(pending)

    @staticmethod
    def _decode(path: Path) -> list[TokenAnnotation]:
        with np.load(path, allow_pickle=False) as data:
            ids = data["sample_ids"]
            offsets = data["token_offsets"]
            labels = data["labels"]
            centroids = data["organ_centroids_mm"]
            counts = data["organ_voxel_counts"]
            result = []
            for i, sample_id in enumerate(ids):
                start, stop = int(offsets[i]), int(offsets[i + 1])
                result.append(
                    TokenAnnotation(
                        str(sample_id),
                        labels[start:stop].copy(),
                        centroids[i].copy(),
                        counts[i].copy(),
                    )
                )
        return result

    def read(self, sample_id: str) -> TokenAnnotation:
        manifest = self._manifest()
        shard, local = manifest["completed"][sample_id]
        values = self._decode(self.root / manifest["shard_records"][shard]["path"])
        if values[local].sample_id != sample_id:
            raise RuntimeError("token-label index mismatch")
        return values[local].validate(len(self.organ_names))

    def iter_values(self) -> Iterator[TokenAnnotation]:
        manifest = self._manifest()
        for record in manifest["shard_records"]:
            yield from self._decode(self.root / record["path"])
