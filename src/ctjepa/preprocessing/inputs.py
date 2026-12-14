"""Convert user-supplied source scans to the native CT input geometry."""

from __future__ import annotations

import json
import math
import shutil
import tarfile
import tempfile
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from .annotations import load_structure_names, pack_binary_masks
from .model import SourceMember, VolumeRecord
from .pipeline import process_record

CONTRACT = json.loads(Path(__file__).with_name("contract.json").read_text())


def body_crop(image, body, bbox):
    """Crop the canonical ZYX arrays by their body box plus 10 mm, without resize."""
    margin = [math.ceil(10 / spacing) for spacing in (1.5, 1.0, 1.0)]
    starts = [max(0, int(bbox[i]) - margin[i]) for i in range(3)]
    stops = [min(image.shape[i], int(bbox[i + 3]) + margin[i]) for i in range(3)]
    slices = tuple(slice(a, b) for a, b in zip(starts, stops))
    if not body[slices].any():
        raise ValueError("Cannot prepare a scan with an empty body mask")
    return (
        np.ascontiguousarray(image[slices]),
        np.ascontiguousarray(body[slices]),
        [*starts, *stops],
    )


def _local_path(value: str, base: Path, temporary: Path) -> Path:
    """Resolve a local path or archive.tar#member without extracting other files."""
    if "#" not in value:
        path = Path(value)
        return path if path.is_absolute() else base / path
    archive, member = value.split("#", 1)
    archive = Path(archive)
    archive = archive if archive.is_absolute() else base / archive
    path = temporary / Path(member).name
    with tarfile.open(archive, "r:*") as handle:
        info = handle.getmember(member)
        if not info.isfile():
            raise ValueError(f"Source member is not a regular file: {member}")
        with handle.extractfile(info) as source, path.open("wb") as target:
            shutil.copyfileobj(source, target)
    return path


def volume_record(row: dict) -> VolumeRecord:
    dataset = row.get("dataset", "custom")
    sample_id = row["sample_id"]
    patient = row.get("patient_id_global", f"{dataset}__{sample_id}")
    return VolumeRecord(
        sample_id=sample_id,
        dataset=dataset,
        patient_id_native=row.get("patient_id_native", sample_id),
        patient_id_global=patient,
        scan_id=row.get("scan_id", sample_id),
        reconstruction_id=row.get("reconstruction_id", "1"),
        timepoint=row.get("timepoint"),
        image=SourceMember(Path("."), row["image"], row["image"]),
        annotation=(
            SourceMember(Path("."), row["annotation"], row["annotation"])
            if row.get("annotation")
            else None
        ),
        publisher_split=row.get("publisher_split"),
        body_region=row.get("body_region", "unspecified"),
        contrast_phase=row.get("contrast_phase", "unknown"),
        series_description=row.get("series_description"),
        manufacturer=row.get("manufacturer"),
        scanner=row.get("scanner"),
        has_report=bool(row.get("has_report", False)),
        has_labels=bool(row.get("has_labels", False)),
        split_group_id=row.get("split_group_id", patient),
        split_group_kind=row.get("split_group_kind", "patient"),
        metadata={"source_split": row.get("source_split"), **row.get("metadata", {})},
    )


@contextmanager
def materialize(row: dict, source_root: Path):
    """Materialize only one scan; temporary images are removed on exit."""
    with tempfile.TemporaryDirectory(prefix="ctjepa-source-") as directory:
        temporary = Path(directory)
        image = _local_path(row["image"], source_root, temporary)
        annotation = None
        details = {}
        if row.get("format") == "dicom":
            from .dicom import dicom_series_to_nifti

            paths = sorted(p for p in image.rglob("*") if p.is_file())
            details = dicom_series_to_nifti(
                paths,
                temporary / "ct.nii.gz",
                CONTRACT["datasets"]["nlst"]["dicom_geometry"],
            )
            image = temporary / "ct.nii.gz"
        if row.get("annotation"):
            ann_dir = temporary / "annotation"
            ann_dir.mkdir()
            annotation = _local_path(row["annotation"], source_root, ann_dir)
        elif row.get("masks"):
            # Atlas/Merlin distributions provide one binary NIfTI per structure.
            schema = Path(row["annotation_schema"])
            schema = schema if schema.is_absolute() else source_root / schema
            mask_root = Path(row["masks"])
            mask_root = (
                mask_root if mask_root.is_absolute() else source_root / mask_root
            )
            annotation = temporary / "packed.nii.gz"
            details.update(
                pack_binary_masks(
                    [
                        (p.name.removesuffix(".nii.gz").removesuffix(".nii"), p)
                        for p in sorted(mask_root.glob("*.nii*"))
                    ],
                    load_structure_names(schema),
                    annotation,
                    reference_path=image,
                    allow_same_shape_header_override=row.get("dataset") == "merlin",
                )
            )
        yield image, annotation, details


def prepare_source(row: dict, source_root: Path):
    """Return canonical arrays, QC and geometry; this function does not write a cache."""
    record = volume_record(row)
    if record.dataset not in CONTRACT["datasets"]:
        raise ValueError(f"Unknown dataset: {record.dataset}")
    with materialize(row, source_root) as (image, annotation, details):
        return process_record(record, image, annotation, CONTRACT, details)
