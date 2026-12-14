"""Canonicalize one source scan using the training input contract."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from .annotations import bitpacked_stats
from .body import body_bbox_zyx, make_body_mask
from .config import config_digest
from .geometry import canonicalize_and_resample, sampled_hu_stats
from .model import ProcessedSample, VolumeRecord
from .qc import evaluate_qc
from .split import deterministic_split


def _finite(value: float) -> float | None:
    return float(value) if np.isfinite(value) else None


def process_record(
    record: VolumeRecord,
    image_path: Path,
    annotation_path: Path | None,
    config: dict[str, Any],
    materialization_metadata: dict[str, Any] | None = None,
) -> ProcessedSample:
    geometry_config = config["geometry"]
    intensity_config = config["intensity"]
    result = canonicalize_and_resample(
        image_path=image_path,
        annotation_path=annotation_path,
        spacing_xyz=tuple(map(float, geometry_config["canonical_spacing_mm"])),
        hu_clip=tuple(map(int, intensity_config["hu_clip"])),
        invalid_below_hu=float(intensity_config["invalid_below_hu"]),
        invalid_replacement_hu=float(intensity_config["invalid_replacement_hu"]),
        image_order=int(geometry_config["image_interpolation_order"]),
        annotation_order=int(geometry_config["annotation_interpolation_order"]),
    )
    image_zyx = np.ascontiguousarray(result.image_xyz.transpose(2, 1, 0))
    annotation_config = config["datasets"][record.dataset].get("annotation", {})
    annotation_representation = annotation_config.get("representation")
    if result.annotation_xyz is None:
        annotation_zyx = None
        annotation_axis_order = None
    elif result.annotation_xyz.ndim == 3:
        annotation_zyx = np.ascontiguousarray(result.annotation_xyz.transpose(2, 1, 0))
        annotation_axis_order = "zyx"
    elif annotation_representation == "bitpacked_multilabel":
        annotation_zyx = np.ascontiguousarray(
            result.annotation_xyz.transpose(3, 2, 1, 0)
        )
        annotation_axis_order = "bzyx"
    else:
        raise ValueError(
            f"{record.sample_id}: 4D annotation requires bitpacked_multilabel representation"
        )
    body_config = config["body_mask"]
    spacing_xyz = tuple(map(float, geometry_config["canonical_spacing_mm"]))
    body_zyx = make_body_mask(
        image_zyx=image_zyx,
        spacing_xyz=spacing_xyz,
        threshold_hu=float(body_config["threshold_hu"]),
        close_radius_mm=float(body_config["close_radius_mm"]),
        table_disconnect_erosion_mm=float(body_config["table_disconnect_erosion_mm"]),
        fill_holes_per_slice=bool(body_config["fill_holes_per_slice"]),
        keep_largest_3d_component=bool(body_config["keep_largest_3d_component"]),
    )
    foreground_fraction = float(body_zyx.mean())
    global_stats = sampled_hu_stats(image_zyx)
    body_stats = sampled_hu_stats(image_zyx, body_zyx)
    qc_status, qc_flags = evaluate_qc(
        result.details,
        foreground_fraction,
        global_stats,
        body_stats,
        config["qc"],
    )

    lung_in_body_fraction: float | None = None
    if annotation_zyx is not None and record.dataset == "ct_rate":
        label_ids = config["datasets"]["ct_rate"]["annotation"]["lung_label_ids"]
        lung = np.isin(annotation_zyx, label_ids)
        if lung.any():
            lung_in_body_fraction = float(body_zyx[lung].mean())

    split_group_id = record.split_group_id or record.patient_id_global
    ssl_split = deterministic_split(
        split_group_id,
        str(config["splits"]["seed"]),
        list(map(float, config["splits"]["ssl_ratios"])),
    )
    timestamp = datetime.now(timezone.utc).isoformat()
    bbox = body_bbox_zyx(body_zyx)
    manifest_row: dict[str, Any] = {
        "sample_id": record.sample_id,
        "dataset": record.dataset,
        "patient_id_native": record.patient_id_native,
        "patient_id_global": record.patient_id_global,
        "scan_id": record.scan_id,
        "reconstruction_id": record.reconstruction_id,
        "timepoint": record.timepoint,
        "series_description": record.series_description,
        "source_path": record.image.logical_path,
        "annotation_source_path": record.annotation.logical_path
        if record.annotation
        else None,
        "preprocess_version": config["preprocess_version"],
        "config_sha256": config_digest(config),
        "timestamp": timestamp,
        "body_region": record.body_region,
        "contrast_phase": record.contrast_phase,
        "manufacturer": record.manufacturer,
        "scanner": record.scanner,
        "original_orientation": result.details["original_orientation"],
        "original_spacing_xyz": result.details["original_spacing_xyz"],
        "original_shape": result.details["original_shape"],
        "canonical_orientation": result.details["canonical_orientation"],
        "canonical_spacing_xyz": result.details["canonical_spacing_xyz"],
        "canonical_shape_xyz": result.details["canonical_shape_xyz"],
        "array_axis_order": "zyx",
        "array_shape_zyx": [int(x) for x in image_zyx.shape],
        "z_extent_mm": result.details["z_extent_mm"],
        "original_z_extent_mm": result.details["original_z_extent_mm"],
        "num_slices_original": result.details["canonicalized_source_shape_xyz"][2],
        "foreground_fraction": foreground_fraction,
        "body_bbox_zyx_exclusive": bbox,
        "hu_median": _finite(global_stats["median"]),
        "hu_p01": _finite(global_stats["p01"]),
        "hu_p99": _finite(global_stats["p99"]),
        "body_hu_median": _finite(body_stats["median"]),
        "body_hu_p01": _finite(body_stats["p01"]),
        "body_hu_p99": _finite(body_stats["p99"]),
        "raw_hu_min_sampled": _finite(result.details["raw_sampled_stats"]["min"]),
        "raw_hu_max_sampled": _finite(result.details["raw_sampled_stats"]["max"]),
        "raw_hu_median_sampled": _finite(result.details["raw_sampled_stats"]["median"]),
        "has_report": record.has_report,
        "has_labels": record.has_labels,
        "has_seg_mask": annotation_zyx is not None,
        "annotation_schema_id": (
            config["datasets"][record.dataset].get("annotation", {}).get("schema_id")
            if annotation_zyx is not None
            else None
        ),
        "annotation_source_grid_matches_image": result.details["annotation"].get(
            "source_grid_matches_image"
        ),
        "annotation_source_grid_matches_image_direct": result.details["annotation"].get(
            "source_grid_matches_image_direct"
        ),
        "annotation_source_grid_equivalent_after_reorientation": result.details[
            "annotation"
        ].get("source_grid_equivalent_after_reorientation"),
        "annotation_canonical_grid_matches_image": result.details["annotation"].get(
            "canonical_grid_matches_image"
        ),
        "annotation_representation": annotation_representation
        if annotation_zyx is not None
        else None,
        "annotation_array_axis_order": annotation_axis_order,
        "annotation_structure_count": (
            int(annotation_config.get("structure_count"))
            if annotation_zyx is not None
            and annotation_config.get("structure_count") is not None
            else None
        ),
        "lung_in_body_fraction": lung_in_body_fraction,
        "qc_status": qc_status,
        "qc_flags": qc_flags,
        "ssl_split": ssl_split,
        "publisher_split": record.publisher_split,
        "atlas_iid_split": None,
        "atlas_ood_split": None,
        "root_dataset_split": None,
        "split_group_id": split_group_id,
        "split_group_kind": record.split_group_kind,
        "primary_shard_path": None,
        "primary_member_key": None,
        "annotation_shard_path": None,
        "annotation_member_key": None,
        **record.metadata,
        **(materialization_metadata or {}),
    }
    if (
        annotation_zyx is not None
        and annotation_representation == "bitpacked_multilabel"
    ):
        manifest_row.update(bitpacked_stats(annotation_zyx))
    sidecar = {
        "sample_id": record.sample_id,
        "dataset": record.dataset,
        "preprocess_version": config["preprocess_version"],
        "config_sha256": config_digest(config),
        "array_axis_order": "zyx",
        "spacing_xyz_mm": result.details["canonical_spacing_xyz"],
        "affine_ras_for_xyz_array": result.details["canonical_affine_ras"],
        "shape_xyz": result.details["canonical_shape_xyz"],
        "body_bbox_zyx_exclusive": bbox,
        "qc_status": qc_status,
        "qc_flags": qc_flags,
    }
    return ProcessedSample(
        record=record,
        image_zyx=image_zyx,
        body_zyx=body_zyx,
        annotation_zyx=annotation_zyx,
        sidecar=sidecar,
        manifest_row=manifest_row,
    )
