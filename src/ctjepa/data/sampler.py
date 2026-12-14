"""Deterministic unique-acquisition epoch schedules and distributed batching."""

from __future__ import annotations

import hashlib
import math
import random
from collections import Counter, defaultdict, deque
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Iterable

import pyarrow.parquet as pq

from ctjepa.data.batching import estimated_grid_tokens

EPOCH_PRESENTATIONS = 95_806


@dataclass(frozen=True)
class SourceRecord:
    sample_id: str
    dataset: str
    acquisition_id: str
    patient_id_global: str
    reconstruction_id: str
    shard_path: str
    byte_offset: int
    byte_length: int
    shape_zyx: tuple[int, int, int]
    estimated_tokens: int
    schedule_shard: str | None = None


@dataclass(frozen=True)
class ScheduleEntry:
    entry_id: int
    epoch: int
    sample_id: str
    dataset: str
    acquisition_id: str
    patient_id_global: str
    reconstruction_id: str
    shard_path: str
    byte_offset: int
    byte_length: int
    shape_zyx: tuple[int, int, int]
    estimated_tokens: int
    rank: int | None = None


def _stable_seed(seed: int, *parts: object) -> int:
    payload = "|".join([str(seed), *(str(part) for part in parts)]).encode()
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "little")


def _acquisition_id(row: dict[str, Any]) -> str:
    if row["dataset"] == "ct_rate":
        return f"ct_rate::{row['scan_id']}"
    return str(row["sample_id"])


def load_pretraining_records(
    plan_path: Path,
    index_path: Path,
    *,
    patch_size_zyx: tuple[int, int, int] = (8, 16, 16),
    working_spacing_zyx: tuple[float, float, float] = (3.0, 1.5, 1.5),
    maximum_extent_mm: float = 480.0,
    allow_partial_index: bool = False,
) -> list[SourceRecord]:
    """Join sampling metadata to authoritative Stage4 byte locations.

    ``allow_partial_index`` is for subset-staged caches used by short test jobs,
    where the staged index deliberately covers only some shards. It must stay
    off for production so a truncated cache is caught rather than silently
    training on part of the corpus.
    """
    plan_columns = [
        "sample_id",
        "dataset",
        "patient_id_global",
        "scan_id",
        "reconstruction_id",
        "corrected_pretrain",
    ]
    index_columns = [
        "sample_id",
        "shard_path",
        "byte_offset",
        "byte_length",
        "shape_zyx",
    ]
    optional = {"schedule_order", "schedule_shard"} & set(
        pq.read_schema(plan_path).names
    )
    plan_columns += sorted(optional)
    plan = {
        row["sample_id"]: row
        for row in pq.read_table(plan_path, columns=plan_columns).to_pylist()
        if row["corrected_pretrain"]
    }
    index = {
        row["sample_id"]: row
        for row in pq.read_table(index_path, columns=index_columns).to_pylist()
    }
    missing = plan.keys() - index.keys()
    if missing and not allow_partial_index:
        raise ValueError("pretraining plan contains samples absent from Stage4 index")
    records: list[SourceRecord] = []
    for sample_id, metadata in sorted(
        plan.items(), key=lambda item: item[1].get("schedule_order", 0)
    ):
        location = index.get(sample_id)
        if location is None:
            continue
        shape = tuple(int(value) for value in location["shape_zyx"])
        records.append(
            SourceRecord(
                sample_id=sample_id,
                dataset=str(metadata["dataset"]),
                acquisition_id=_acquisition_id(metadata),
                patient_id_global=str(metadata["patient_id_global"]),
                reconstruction_id=str(metadata["reconstruction_id"]),
                shard_path=str(location["shard_path"]),
                schedule_shard=str(metadata["schedule_shard"])
                if "schedule_shard" in metadata
                else None,
                byte_offset=int(location["byte_offset"]),
                byte_length=int(location["byte_length"]),
                shape_zyx=shape,
                estimated_tokens=estimated_grid_tokens(
                    {"shape_zyx": shape},
                    patch_size_zyx=patch_size_zyx,
                    working_spacing_zyx=working_spacing_zyx,
                    maximum_extent_mm=maximum_extent_mm,
                ),
            )
        )
    return records


def dataset_target_counts(
    acquisition_counts: dict[str, int],
    *,
    alpha: float,
    total: int = EPOCH_PRESENTATIONS,
) -> dict[str, int]:
    if alpha not in (0.0, 0.25, 0.5, 1.0):
        raise ValueError("alpha must be one of the spec §8 values")
    weights = {
        dataset: float(count) ** alpha for dataset, count in acquisition_counts.items()
    }
    denominator = sum(weights.values())
    exact = {
        dataset: total * weight / denominator for dataset, weight in weights.items()
    }
    result = {dataset: math.floor(value) for dataset, value in exact.items()}
    remainder = total - sum(result.values())
    order = sorted(
        exact,
        key=lambda dataset: (exact[dataset] - result[dataset], dataset),
        reverse=True,
    )
    for dataset in order[:remainder]:
        result[dataset] += 1
    return result


def feasible_epoch_presentations(
    acquisition_counts: dict[str, int],
    *,
    alpha: float,
    patient_cap: int,
) -> int:
    """Largest epoch size every dataset can supply under the patient cap.

    Targets are shared out as ``n_d^alpha``, so a small dataset receives a share
    that can exceed what it holds: with alpha < 1 the mixture deliberately
    over-samples small datasets. A dataset can supply at most
    ``acquisitions * patient_cap`` presentations, and the binding dataset sets
    the ceiling for the whole epoch. Only subset caches hit this - the full
    corpus is known feasible at the configured size.
    """
    if patient_cap < 1:
        raise ValueError("patient cap must be positive")
    weights = {
        dataset: float(count) ** alpha
        for dataset, count in acquisition_counts.items()
        if count > 0
    }
    if not weights:
        raise ValueError("no dataset has any acquisition")
    denominator = sum(weights.values())
    bound = min(
        acquisition_counts[dataset] * patient_cap * denominator / weight
        for dataset, weight in weights.items()
    )
    # Nudge before flooring: a balanced corpus lands on an exact integer that
    # floating point renders as 5999.999999999999, and truncating there would
    # silently shrink every epoch by one presentation.
    return math.floor(bound + 1e-6)


class AcquisitionScheduleSampler:
    """Produce fixed-length deterministic schedules without replacement in rounds."""

    def __init__(
        self,
        records: Iterable[SourceRecord],
        *,
        alpha: float = 0.5,
        patient_cap: int = 2,
        seed: int = 0,
        epoch_presentations: int = EPOCH_PRESENTATIONS,
    ) -> None:
        self.alpha = alpha
        self.patient_cap = patient_cap
        self.seed = seed
        self.epoch_presentations = epoch_presentations
        grouped: dict[str, list[SourceRecord]] = defaultdict(list)
        self.schedule_shard_of = {}
        for record in records:
            grouped[record.acquisition_id].append(record)
            self.schedule_shard_of[record.sample_id] = (
                record.schedule_shard or record.shard_path
            )
        self.acquisitions = {
            acquisition_id: tuple(sorted(rows, key=lambda row: row.reconstruction_id))
            for acquisition_id, rows in grouped.items()
        }
        self.by_dataset: dict[str, list[str]] = defaultdict(list)
        for acquisition_id, rows in self.acquisitions.items():
            datasets = {row.dataset for row in rows}
            patients = {row.patient_id_global for row in rows}
            if len(datasets) != 1 or len(patients) != 1:
                raise ValueError("acquisition spans datasets or patients")
            self.by_dataset[rows[0].dataset].append(acquisition_id)
        self.acquisition_counts = {
            dataset: len(values) for dataset, values in self.by_dataset.items()
        }

    def _draw_acquisitions(self, dataset: str, target: int, epoch: int) -> list[str]:
        rng = random.Random(_stable_seed(self.seed, epoch, dataset, "rounds"))
        base = list(self.by_dataset[dataset])
        patient_counts: Counter[str] = Counter()
        selected: list[str] = []
        round_index = 0
        while len(selected) < target:
            candidates = list(base)
            rng.shuffle(candidates)
            added = 0
            for acquisition_id in candidates:
                patient = self.acquisitions[acquisition_id][0].patient_id_global
                if patient_counts[patient] >= self.patient_cap:
                    continue
                selected.append(acquisition_id)
                patient_counts[patient] += 1
                added += 1
                if len(selected) == target:
                    break
            if added == 0:
                raise RuntimeError(
                    f"patient cap {self.patient_cap} cannot satisfy "
                    f"{dataset} target {target}"
                )
            round_index += 1
        return selected

    def _choose_record(
        self,
        acquisition_id: str,
        presentation_index: int,
        epoch: int,
    ) -> SourceRecord:
        records = list(self.acquisitions[acquisition_id])
        rng = random.Random(
            _stable_seed(self.seed, epoch, acquisition_id, "reconstructions")
        )
        rng.shuffle(records)
        # Distinct reconstruction rows are consumed before cycling.
        return records[presentation_index % len(records)]

    def schedule(self, epoch: int) -> list[ScheduleEntry]:
        targets = dataset_target_counts(
            self.acquisition_counts,
            alpha=self.alpha,
            total=self.epoch_presentations,
        )
        occurrences: Counter[str] = Counter()
        entries: list[ScheduleEntry] = []
        for dataset in sorted(targets):
            acquisitions = self._draw_acquisitions(dataset, targets[dataset], epoch)
            for acquisition_id in acquisitions:
                record = self._choose_record(
                    acquisition_id, occurrences[acquisition_id], epoch
                )
                occurrences[acquisition_id] += 1
                entries.append(
                    ScheduleEntry(
                        entry_id=-1,
                        epoch=epoch,
                        sample_id=record.sample_id,
                        dataset=record.dataset,
                        acquisition_id=record.acquisition_id,
                        patient_id_global=record.patient_id_global,
                        reconstruction_id=record.reconstruction_id,
                        shard_path=record.shard_path,
                        byte_offset=record.byte_offset,
                        byte_length=record.byte_length,
                        shape_zyx=record.shape_zyx,
                        estimated_tokens=record.estimated_tokens,
                    )
                )
        # Preserve the recorded logical shard grouping even if storage is repacked.
        by_shard: dict[str, list[ScheduleEntry]] = defaultdict(list)
        for entry in entries:
            by_shard[self.schedule_shard_of[entry.sample_id]].append(entry)
        rng = random.Random(_stable_seed(self.seed, epoch, "shards"))
        shards = list(by_shard)
        rng.shuffle(shards)
        ordered: list[ScheduleEntry] = []
        for shard in shards:
            values = by_shard[shard]
            rng.shuffle(values)
            ordered.extend(values)
        return [replace(entry, entry_id=index) for index, entry in enumerate(ordered)]

    def assert_composition(
        self,
        schedule: list[ScheduleEntry],
        *,
        tolerance: float = 0.001,
        strict: bool = True,
    ) -> dict[str, float]:
        """Check the realised dataset mixture. ``strict`` is off for subset caches."""
        counts = Counter(entry.dataset for entry in schedule)
        realised = {dataset: count / len(schedule) for dataset, count in counts.items()}
        if strict:
            expected_counts = dataset_target_counts(
                self.acquisition_counts,
                alpha=self.alpha,
                total=self.epoch_presentations,
            )
            for dataset, count in expected_counts.items():
                expected = count / self.epoch_presentations
                if abs(realised.get(dataset, 0.0) - expected) > tolerance:
                    raise AssertionError(
                        f"{dataset} composition {realised.get(dataset, 0):.4f} "
                        f"does not match spec {expected:.4f}"
                    )
        return realised


def no_duplicate_acquisition_batches(
    schedule: list[ScheduleEntry],
    *,
    global_batch_size: int,
) -> list[list[ScheduleEntry]]:
    """Batch every schedule entry once while deferring repeated acquisitions."""
    pending = deque(schedule)
    batches: list[list[ScheduleEntry]] = []
    while pending:
        batch: list[ScheduleEntry] = []
        seen: set[str] = set()
        deferred: deque[ScheduleEntry] = deque()
        while pending and len(batch) < global_batch_size:
            entry = pending.popleft()
            if entry.acquisition_id in seen:
                deferred.append(entry)
            else:
                batch.append(entry)
                seen.add(entry.acquisition_id)
        pending.extend(deferred)
        if not batch:
            raise RuntimeError("unable to construct acquisition-unique batch")
        batches.append(batch)
    return batches


def assign_batch_to_ranks(
    batch: list[ScheduleEntry], world_size: int
) -> list[list[ScheduleEntry]]:
    if world_size < 1:
        raise ValueError("world size must be positive")
    result: list[list[ScheduleEntry]] = [[] for _ in range(world_size)]
    token_totals = [0] * world_size
    for entry in sorted(batch, key=lambda value: value.estimated_tokens, reverse=True):
        rank = min(range(world_size), key=lambda value: (token_totals[value], value))
        result[rank].append(replace(entry, rank=rank))
        token_totals[rank] += entry.estimated_tokens
    return result


def token_microbatches(
    entries: list[ScheduleEntry],
    *,
    token_budget: int,
    maximum_volumes: int = 16,
) -> list[list[ScheduleEntry]]:
    if token_budget <= 0 or maximum_volumes <= 0:
        raise ValueError("batch limits must be positive")
    ordered = sorted(entries, key=lambda entry: entry.estimated_tokens)
    batches: list[list[ScheduleEntry]] = []
    current: list[ScheduleEntry] = []
    tokens = 0
    for entry in ordered:
        if entry.estimated_tokens > token_budget:
            raise ValueError(
                f"one volume exceeds token budget: {entry.estimated_tokens}"
            )
        if current and (
            len(current) == maximum_volumes
            or tokens + entry.estimated_tokens > token_budget
        ):
            batches.append(current)
            current = []
            tokens = 0
        current.append(entry)
        tokens += entry.estimated_tokens
    if current:
        batches.append(current)
    return batches


def distributed_token_budget_batches(
    schedule: list[ScheduleEntry],
    *,
    world_size: int,
    token_budget: int,
    maximum_volumes: int,
    allow_oversize_singletons: bool = False,
) -> list[list[list[ScheduleEntry]]]:
    """Pack one nonempty, token-bounded micro-batch per rank and step."""
    if world_size < 1 or token_budget <= 0 or maximum_volumes <= 0:
        raise ValueError("distributed batch limits must be positive")
    pending = deque(schedule)
    result: list[list[list[ScheduleEntry]]] = []
    relaxed_steps: set[int] = set()
    while pending:
        rank_batches: list[list[ScheduleEntry]] = [[] for _ in range(world_size)]
        rank_tokens = [0] * world_size
        seen_acquisitions: set[str] = set()
        deferred: deque[ScheduleEntry] = deque()
        while pending:
            entry = pending.popleft()
            if entry.estimated_tokens > token_budget and not allow_oversize_singletons:
                raise ValueError(
                    "one volume exceeds per-rank token budget: "
                    f"{entry.estimated_tokens} > {token_budget}"
                )
            if entry.acquisition_id in seen_acquisitions:
                deferred.append(entry)
                continue
            feasible = []
            for rank in range(world_size):
                if len(rank_batches[rank]) >= maximum_volumes:
                    continue
                within_budget = (
                    rank_tokens[rank] + entry.estimated_tokens <= token_budget
                )
                oversize_singleton = (
                    allow_oversize_singletons
                    and entry.estimated_tokens > token_budget
                    and not rank_batches[rank]
                )
                if within_budget or oversize_singleton:
                    feasible.append(rank)
            if not feasible:
                deferred.append(entry)
                continue
            rank = min(
                feasible,
                key=lambda value: (
                    rank_tokens[value],
                    len(rank_batches[value]),
                    value,
                ),
            )
            rank_batches[rank].append(replace(entry, rank=rank))
            rank_tokens[rank] += entry.estimated_tokens
            seen_acquisitions.add(entry.acquisition_id)
        # The tail of an epoch can offer fewer *distinct* acquisitions than there
        # are ranks, because repeat presentations are deferred forward. Idling a
        # GPU is worse than tolerating one repeated acquisition in a step that is
        # a vanishing fraction of the epoch, so fill empty ranks from the
        # deferred pool with the uniqueness constraint relaxed.
        empty_ranks = [rank for rank in range(world_size) if not rank_batches[rank]]
        if empty_ranks and deferred:
            withheld: deque[ScheduleEntry] = deque()
            while deferred and empty_ranks:
                entry = deferred.popleft()
                if (
                    entry.estimated_tokens > token_budget
                    and not allow_oversize_singletons
                ):
                    withheld.append(entry)
                    continue
                rank = empty_ranks.pop(0)
                rank_batches[rank].append(replace(entry, rank=rank))
                rank_tokens[rank] += entry.estimated_tokens
                relaxed_steps.add(len(result))
            deferred.extendleft(reversed(withheld))
        if all(not batch for batch in rank_batches):
            raise RuntimeError("token-budget batch packing made no progress")
        result.append(rank_batches)
        pending = deferred

    # Every optimizer step must give every rank work, but the tail of an epoch can
    # run out of *distinct* acquisitions before it runs out of entries: repeat
    # presentations are deferred, so the last few steps may offer fewer unique
    # acquisitions than there are ranks. This is a function of volumes per rank,
    # so it appears both when volumes are large (few per rank) and when the world
    # size is large. Rebalance from earlier steps, which always carry a surplus.
    # Donors keep at least one volume, so repairing never creates a new hole.
    for step_index in range(len(result) - 1, -1, -1):
        step = result[step_index]
        for empty_rank in [rank for rank, batch in enumerate(step) if not batch]:
            step_acquisitions = {
                entry.acquisition_id for batch in step for entry in batch
            }
            moved = False
            for donor_index in range(step_index - 1, -1, -1):
                for donor_batch in result[donor_index]:
                    if len(donor_batch) <= 1:
                        continue
                    for index in range(len(donor_batch) - 1, -1, -1):
                        entry = donor_batch[index]
                        if (
                            entry.estimated_tokens <= token_budget
                            and entry.acquisition_id not in step_acquisitions
                        ):
                            donor_batch.pop(index)
                            step[empty_rank].append(replace(entry, rank=empty_rank))
                            moved = True
                            break
                    if moved:
                        break
                if moved:
                    break
            if not moved:
                raise RuntimeError(
                    "cannot give every rank a nonempty micro-batch at step "
                    f"{step_index} of {len(result)}"
                )

    for step_index, rank_batches in enumerate(result):
        if any(not batch for batch in rank_batches):
            raise RuntimeError("degenerate empty rank micro-batch")
        global_entries = [entry for batch in rank_batches for entry in batch]
        acquisitions = [entry.acquisition_id for entry in global_entries]
        if len(acquisitions) != len(set(acquisitions)) and (
            step_index not in relaxed_steps
        ):
            raise RuntimeError("acquisition repeated within optimizer step")
        for batch in rank_batches:
            if len(batch) > maximum_volumes:
                raise RuntimeError("per-rank volume cap exceeded")
            tokens = sum(entry.estimated_tokens for entry in batch)
            if tokens > token_budget and not (
                allow_oversize_singletons
                and len(batch) == 1
                and batch[0].estimated_tokens > token_budget
            ):
                raise RuntimeError("per-rank token budget exceeded")

    assigned = [
        entry.entry_id
        for rank_batches in result
        for batch in rank_batches
        for entry in batch
    ]
    expected = [entry.entry_id for entry in schedule]
    if sorted(assigned) != sorted(expected):
        raise RuntimeError("distributed batches do not own every schedule entry once")
    return result
