"""Stage4 schedule dataset and deterministic worker setup."""

from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from torch.utils.data import Dataset

from ctjepa.data.sampler import ScheduleEntry, SourceRecord
from ctjepa.data.stage4 import read_record


@dataclass(frozen=True)
class LoadedVolume:
    image: np.ndarray | torch.Tensor
    body: np.ndarray | torch.Tensor
    entry: ScheduleEntry
    metadata: dict[str, Any]

    def pin_memory(self) -> "LoadedVolume":
        image = torch.as_tensor(self.image).pin_memory()
        body = torch.as_tensor(self.body).pin_memory()
        return LoadedVolume(image, body, self.entry, self.metadata)


class Stage4ScheduleDataset(Dataset[LoadedVolume]):
    def __init__(self, entries: list[ScheduleEntry], stage4_root: Path) -> None:
        self.entries = entries
        self.stage4_root = stage4_root

    def __len__(self) -> int:
        return len(self.entries)

    def __getitem__(self, index: int) -> LoadedVolume:
        entry = self.entries[index]
        image, body, metadata = read_record(
            self.stage4_root / entry.shard_path,
            entry.byte_offset,
            entry.byte_length,
        )
        return LoadedVolume(image, body, entry, metadata)


@dataclass(frozen=True)
class BufferedVolume:
    image: np.ndarray
    body: np.ndarray
    metadata: dict[str, Any]


def preload_cycled_buffer(
    records: Sequence[SourceRecord],
    stage4_root: Path,
    *,
    count: int,
    seed: int,
) -> list[BufferedVolume]:
    # Load a deterministic token-stratified RAM buffer before profiling.
    if count <= 0 or count > len(records):
        raise ValueError("RAM buffer count must be within the record count")
    ordered = sorted(
        records,
        key=lambda value: (value.estimated_tokens, value.sample_id),
    )
    rng = random.Random(seed)
    selected: list[SourceRecord] = []
    for index in range(count):
        start = index * len(ordered) // count
        stop = (index + 1) * len(ordered) // count
        selected.append(ordered[rng.randrange(start, stop)])
    result = []
    for record in selected:
        image, body, metadata = read_record(
            stage4_root / record.shard_path,
            record.byte_offset,
            record.byte_length,
        )
        result.append(BufferedVolume(image, body, metadata))
    return result


class CycledRAMScheduleDataset(Dataset[LoadedVolume]):
    # Serve a fixed preloaded buffer repeatedly without step-time I/O.

    def __init__(
        self,
        entries: list[ScheduleEntry],
        buffer: Sequence[BufferedVolume],
    ) -> None:
        if not buffer:
            raise ValueError("cycled RAM dataset requires a nonempty buffer")
        self.entries = entries
        self.buffer = tuple(buffer)

    def __len__(self) -> int:
        return len(self.entries)

    def __getitem__(self, index: int) -> LoadedVolume:
        source = self.buffer[index % len(self.buffer)]
        return LoadedVolume(
            source.image,
            source.body,
            self.entries[index],
            source.metadata,
        )


def identity_collate(values: list[LoadedVolume]) -> list[LoadedVolume]:
    return values


def deterministic_worker_init(worker_id: int) -> None:
    del worker_id
    seed = torch.initial_seed() % (2**32)
    random.seed(seed)
    np.random.seed(seed)
