from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, Sequence


@dataclass(frozen=True)
class SourceMember:
    archive: Path
    member: str
    logical_path: str


@dataclass(frozen=True)
class VolumeRecord:
    sample_id: str
    dataset: str
    patient_id_native: str
    patient_id_global: str
    scan_id: str
    reconstruction_id: str
    timepoint: str | None
    image: SourceMember
    annotation: SourceMember | None
    publisher_split: str | None
    body_region: str
    contrast_phase: str
    series_description: str | None = None
    manufacturer: str | None = None
    scanner: str | None = None
    has_report: bool = False
    has_labels: bool = False
    split_group_id: str | None = None
    split_group_kind: str = "patient"
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class WorkUnit:
    unit_id: str
    dataset: str
    records: tuple[VolumeRecord, ...]
    source_archives: tuple[Path, ...]


@dataclass
class ProcessedSample:
    record: VolumeRecord
    image_zyx: Any
    body_zyx: Any
    annotation_zyx: Any | None
    sidecar: dict[str, Any]
    manifest_row: dict[str, Any]


class DatasetAdapter(Protocol):
    key: str

    def enumerate_work_units(self) -> Sequence[WorkUnit]: ...

    def materialize(
        self, record: VolumeRecord, scratch_dir: Path
    ) -> tuple[Path, Path | None]: ...
