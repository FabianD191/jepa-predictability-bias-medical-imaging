"""A memory-mapped read layout for frozen embeddings.

The shard cache is the durable, checkpointable write format. It is a poor read
format for a probe: NPZ members cannot be memory-mapped, so consuming a cohort
means materialising every token in host RAM -- 129 GB for NLST at width 768 --
and paying it again for every readout.

A pack is the same data laid out for reading: four flat binaries plus one index.
Token rows are contiguous per scan, so a scan is a zero-copy slice of a mapping
and the page cache does the rest. Five files per dataset regardless of cohort
size, which matters on a filesystem that bills inodes.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

FORMAT = "ctjepa-embedding-pack-v1"
ARRAYS = ("tokens", "coords_mm", "occupancy", "pooled")
DTYPES = {"float32": np.float32, "float16": np.float16}


class EmbeddingPack:
    """Random access to a cohort's embeddings without loading them."""

    def __init__(self, root: Path | str) -> None:
        self.root = Path(root)
        index = json.loads((self.root / "index.json").read_text())
        if index.get("format") != FORMAT:
            raise RuntimeError(f"{self.root}: expected {FORMAT}")
        self.index = index
        self.width = int(index["width"])
        self.token_dtype = index["token_dtype"]
        self.provenance = index["provenance"]
        self._ids: list[str] = list(index["sample_ids"])
        self._position = {sample: i for i, sample in enumerate(self._ids)}
        self._offsets = np.asarray(index["token_offsets"], dtype=np.int64)
        token_type = DTYPES[self.token_dtype]
        total = int(self._offsets[-1])
        self._tokens = self._map("tokens", token_type, (total, self.width))
        self._coords = self._map("coords_mm", np.float32, (total, 3))
        self._occupancy = self._map("occupancy", np.float32, (total,))
        self._pooled = self._map("pooled", np.float32, (len(self._ids), self.width))
        self._extent = np.asarray(index["token_extent_mm"], dtype=np.float32)

    def _map(self, name: str, dtype, shape) -> np.memmap:
        path = self.root / f"{name}.bin"
        expected = int(np.prod(shape)) * np.dtype(dtype).itemsize
        actual = path.stat().st_size
        if actual != expected:
            raise RuntimeError(f"{path}: {actual} bytes, expected {expected}")
        return np.memmap(path, dtype=dtype, mode="r", shape=shape)

    # -- access ------------------------------------------------------------

    @property
    def sample_ids(self) -> tuple[str, ...]:
        return tuple(self._ids)

    def __contains__(self, sample_id: str) -> bool:
        return sample_id in self._position

    def __len__(self) -> int:
        return len(self._ids)

    def _span(self, sample_id: str) -> tuple[int, int]:
        position = self._position.get(sample_id)
        if position is None:
            raise KeyError(sample_id)
        return int(self._offsets[position]), int(self._offsets[position + 1])

    def length(self, sample_id: str) -> int:
        start, stop = self._span(sample_id)
        return stop - start

    def tokens(self, sample_id: str) -> np.ndarray:
        """A view into the mapping. Copy it if you intend to mutate it."""
        start, stop = self._span(sample_id)
        return self._tokens[start:stop]

    def coords_mm(self, sample_id: str) -> np.ndarray:
        start, stop = self._span(sample_id)
        return self._coords[start:stop]

    def occupancy(self, sample_id: str) -> np.ndarray:
        start, stop = self._span(sample_id)
        return self._occupancy[start:stop]

    def pooled(self, sample_id: str) -> np.ndarray:
        position = self._position.get(sample_id)
        if position is None:
            raise KeyError(sample_id)
        return self._pooled[position]

    def pooled_matrix(self, sample_ids: Sequence[str]) -> np.ndarray:
        rows = [self._position[s] for s in sample_ids]
        return np.asarray(self._pooled[rows], dtype=np.float32)

    @property
    def token_extent_mm(self) -> np.ndarray:
        return self._extent

    # -- construction ------------------------------------------------------

    @classmethod
    def build(
        cls,
        cache_root: Path | str,
        destination: Path | str,
        *,
        sample_ids: Iterable[str] | None = None,
        token_dtype: str | None = None,
    ) -> "EmbeddingPack":
        """Lay a shard cache out for reading, one shard at a time.

        Peak memory is one shard, not one cohort, so this runs comfortably
        alongside anything else.
        """
        cache_root, destination = Path(cache_root), Path(destination)
        manifest = json.loads((cache_root / "manifest.json").read_text())
        stored_dtype = manifest["storage"]["tokens"]
        token_dtype = token_dtype or stored_dtype
        if token_dtype not in DTYPES:
            raise ValueError(f"token_dtype must be one of {sorted(DTYPES)}")
        wanted = None if sample_ids is None else set(sample_ids)
        destination.mkdir(parents=True, exist_ok=True)
        handles = {name: (destination / f"{name}.bin").open("wb") for name in ARRAYS}
        ids: list[str] = []
        counts: list[int] = []
        width: int | None = None
        extent: np.ndarray | None = None
        try:
            for record in manifest["shard_records"]:
                keep = [
                    i
                    for i, sample in enumerate(record["sample_ids"])
                    if wanted is None or sample in wanted
                ]
                if not keep:
                    continue
                with np.load(cache_root / record["path"], allow_pickle=False) as data:
                    # Every NpzFile lookup decompresses and materialises the whole
                    # member, so these are read once per shard and sliced in
                    # memory. Indexing inside the loop instead would re-read the
                    # shard once per scan.
                    offsets = data["token_offsets"]
                    sample_ids = data["sample_ids"]
                    all_tokens = data["tokens"]
                    all_coords = data["coords_mm"]
                    all_occupancy = data["occupancy"]
                    all_extent = data["token_extent_mm"]
                    for i in keep:
                        sample = str(sample_ids[i])
                        start, stop = int(offsets[i]), int(offsets[i + 1])
                        tokens = np.asarray(
                            all_tokens[start:stop], dtype=DTYPES[token_dtype]
                        )
                        if width is None:
                            width = int(tokens.shape[1])
                            extent = np.asarray(all_extent[i], dtype=np.float32)
                        elif tokens.shape[1] != width:
                            raise RuntimeError("pack requires a single width")
                        handles["tokens"].write(tokens.tobytes())
                        handles["coords_mm"].write(
                            np.asarray(
                                all_coords[start:stop], dtype=np.float32
                            ).tobytes()
                        )
                        handles["occupancy"].write(
                            np.asarray(
                                all_occupancy[start:stop], dtype=np.float32
                            ).tobytes()
                        )
                        # Recomputed from the tokens actually written, so the
                        # pack is self-consistent even when it requantises.
                        handles["pooled"].write(
                            tokens.astype(np.float64)
                            .mean(axis=0)
                            .astype(np.float32)
                            .tobytes()
                        )
                        ids.append(sample)
                        counts.append(stop - start)
        finally:
            for handle in handles.values():
                handle.close()
        if width is None:
            raise RuntimeError("no requested sample was present in the cache")
        if wanted is not None and set(ids) != wanted:
            raise RuntimeError(f"pack is missing {len(wanted - set(ids))} scans")
        offsets = np.concatenate(
            (np.zeros(1, dtype=np.int64), np.cumsum(np.asarray(counts, dtype=np.int64)))
        )
        (destination / "index.json").write_text(
            json.dumps(
                {
                    "format": FORMAT,
                    "source_cache": str(cache_root),
                    "provenance": manifest["provenance"],
                    "source_token_dtype": stored_dtype,
                    "token_dtype": token_dtype,
                    "width": width,
                    "token_extent_mm": [float(v) for v in extent],
                    "scans": len(ids),
                    "tokens": int(offsets[-1]),
                    "sample_ids": ids,
                    "token_offsets": offsets.tolist(),
                },
                sort_keys=True,
            )
            + "\n"
        )
        return cls(destination)
