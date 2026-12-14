#!/usr/bin/env python3
"""Stream ReX masks into the canonical/Stage-4 Phase-1 spatial contract.

The archive member is decompressed to one reusable node-local temporary NIfTI
per scan.  Persistent output is a small number of Parquet parts; no directory
of loose source masks is created.
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import shutil
import tarfile
import tempfile
from collections import Counter
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from ctjepa.data.stage3 import Stage3Corpus
from ctjepa.evaluation.spatial_foundation import (
    CANONICAL_SPACING_XYZ,
    CANONICAL_SPACING_ZYX,
    SPATIAL_CACHE_FORMAT,
    array_bytes,
    bind_channel_first_annotation_to_source,
    crop_array,
    entity_geometry,
    evaluation_token_grid,
    local_reference_hu,
    rle_encode,
    rle_encode_labels,
    robust_summary,
    sha256_file,
    token_overlap,
    touches_bbox_boundary,
)
from nibabel.processing import resample_from_to, vox2out_vox
from scipy import ndimage
from scipy.spatial import cKDTree

DEFAULT_STAGE3 = Path("data/canonical")
DEFAULT_REX = Path("data/sources/ReXGroundingCT")
DEFAULT_FOUNDATION = Path("data/spatial")
PUBLIC_DATA_ROOT = Path("data/sources")
ANATOMY_LABELS = {
    10: "lung_upper_lobe_left",
    11: "lung_lower_lobe_left",
    12: "lung_upper_lobe_right",
    13: "lung_middle_lobe_right",
    14: "lung_lower_lobe_right",
    16: "trachea",
}
LOBE_LABELS = tuple(range(10, 15))
HU_PRIMARY_CATEGORY = "2d"
HU_DESCRIPTIVE_CATEGORIES = {"2a", "2b", "2c", "2e", "2g", "2h"}
EXPECTED = {"scans": 950, "findings": 2481, "json_declared_entities": 4890}


def _atomic_json(path: Path, value: Any) -> None:
    temporary = path.with_name(f".{path.name}.{os.getpid()}.partial")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def _write_table(
    path: Path, rows: list[dict[str, Any]], metadata: dict[str, Any]
) -> None:
    table = pa.Table.from_pylist(rows)
    table = table.replace_schema_metadata(
        {b"ctjepa_rex_spatial_part": json.dumps(metadata, sort_keys=True).encode()}
    )
    temporary = path.with_name(f".{path.name}.{os.getpid()}.partial")
    pq.write_table(table, temporary, compression="zstd", compression_level=6)
    temporary.replace(path)


def _source_header(value: str) -> tuple[tuple[int, ...], np.ndarray, tuple[float, ...]]:
    if "#" not in value:
        image = nib.load(value)
        return (
            tuple(image.shape),
            np.asarray(image.affine, dtype=np.float64),
            tuple(image.header.get_zooms()[:3]),
        )
    archive, member = value.split("#", 1)
    with tarfile.open(archive, mode="r:*") as handle:
        source = handle.extractfile(member)
        if source is None:
            raise FileNotFoundError(f"{archive}#{member}")
        with gzip.GzipFile(fileobj=source) as stream:
            header = nib.Nifti1Header.from_fileobj(stream)
    return (
        tuple(int(value) for value in header.get_data_shape()),
        np.asarray(header.get_best_affine(), dtype=np.float64),
        tuple(float(value) for value in header.get_zooms()[:3]),
    )


def _materialize_member(
    archive: tarfile.TarFile, member_name: str, tmp_dir: Path
) -> Path:
    if isinstance(archive, Path):
        path = archive / member_name.removeprefix("ReXGroundingCT/")
        member = path.open("rb")
    else:
        member = archive.extractfile(member_name)
    if member is None:
        raise FileNotFoundError(member_name)
    handle = tempfile.NamedTemporaryFile(
        prefix="rex-mask-", suffix=".nii", dir=tmp_dir, delete=False
    )
    path = Path(handle.name)
    try:
        with handle, gzip.GzipFile(fileobj=member) as stream:
            shutil.copyfileobj(stream, handle, length=8 * 1024 * 1024)
    except BaseException:
        path.unlink(missing_ok=True)
        raise
    return path


def _target_geometry(
    source_data: np.ndarray, source_affine: np.ndarray
) -> tuple[tuple[int, int, int], np.ndarray]:
    source = nib.Nifti1Image(np.asarray(source_data, dtype=np.uint8), source_affine)
    canonical = nib.as_closest_canonical(source)
    shape, affine = vox2out_vox(
        (canonical.shape, canonical.affine), voxel_sizes=CANONICAL_SPACING_XYZ
    )
    return tuple(int(value) for value in shape), np.asarray(affine, dtype=np.float64)


def _canonical_label(
    source_data: np.ndarray,
    source_affine: np.ndarray,
    target_shape_xyz: tuple[int, int, int],
    target_affine: np.ndarray,
) -> np.ndarray:
    source = nib.Nifti1Image(np.asarray(source_data, dtype=np.uint8), source_affine)
    canonical = nib.as_closest_canonical(source)
    target = resample_from_to(
        canonical,
        (target_shape_xyz, target_affine),
        order=0,
        mode="constant",
        cval=0,
    )
    xyz = np.rint(target.get_fdata(dtype=np.float32)).astype(np.uint8)
    return np.ascontiguousarray(xyz.transpose(2, 1, 0))


def _geometry_in_full(mask: np.ndarray) -> dict[str, Any]:
    indices = np.argwhere(mask)
    if not len(indices):
        raise ValueError("empty entity")
    starts = indices.min(axis=0)
    stops = indices.max(axis=0) + 1
    local = mask[
        tuple(slice(int(start), int(stop)) for start, stop in zip(starts, stops))
    ]
    result = entity_geometry(local, CANONICAL_SPACING_XYZ)
    spacing_zyx = np.asarray(CANONICAL_SPACING_ZYX)
    result["centroid_xyz_mm"] = (
        np.asarray(result["centroid_xyz_mm"]) + (starts * spacing_zyx)[::-1]
    ).tolist()
    result["bbox_zyx_exclusive"] = [int(value) for value in np.r_[starts, stops]]
    return result


def _component_separation(mask: np.ndarray) -> dict[str, float | None]:
    indices = np.argwhere(mask)
    starts = indices.min(axis=0)
    stops = indices.max(axis=0) + 1
    local = mask[
        tuple(slice(int(start), int(stop)) for start, stop in zip(starts, stops))
    ]
    labelled, count = ndimage.label(local, structure=np.ones((3, 3, 3), dtype=np.uint8))
    if count < 2:
        return {
            "nearest_component_centroid_distance_mm": None,
            "maximum_component_centroid_distance_mm": None,
        }
    centroids = np.asarray(ndimage.center_of_mass(local, labelled, range(1, count + 1)))
    centroids = (centroids + starts) * np.asarray(CANONICAL_SPACING_ZYX)
    distances = np.linalg.norm(centroids[:, None, :] - centroids[None, :, :], axis=-1)
    np.fill_diagonal(distances, np.inf)
    finite = distances[np.isfinite(distances)]
    return {
        "nearest_component_centroid_distance_mm": float(finite.min()),
        "maximum_component_centroid_distance_mm": float(finite.max()),
    }


def _lobe_context(
    anatomy: np.ndarray,
) -> tuple[dict[int, cKDTree], dict[int, np.ndarray], np.ndarray, np.ndarray]:
    trees: dict[int, cKDTree] = {}
    boxes: dict[int, np.ndarray] = {}
    for label in LOBE_LABELS:
        mask = anatomy == label
        if not np.any(mask):
            continue
        boundary = mask & ~ndimage.binary_erosion(mask, structure=np.ones((3, 3, 3)))
        points = np.argwhere(boundary) * np.asarray(CANONICAL_SPACING_ZYX)
        trees[label] = cKDTree(points)
        occupied = np.argwhere(mask)
        boxes[label] = np.r_[occupied.min(axis=0), occupied.max(axis=0) + 1]
    lung = np.isin(anatomy, LOBE_LABELS)
    if not np.any(lung):
        raise RuntimeError("TotalSegmentator anatomy has no lung lobe")
    # A 3 mm tolerance retains subpleural reference tissue despite pseudo-label
    # boundary error.  This is a derived support shell, not a ReX pleural mask.
    lung_support = lung | (
        ndimage.distance_transform_edt(~lung, sampling=CANONICAL_SPACING_ZYX) <= 3.0
    )
    return trees, boxes, lung, lung_support


def _anatomy_metrics(
    entity: np.ndarray,
    geometry: dict[str, Any],
    anatomy: np.ndarray,
    trees: dict[int, cKDTree],
    boxes: dict[int, np.ndarray],
) -> dict[str, Any]:
    voxels = int(entity.sum())
    counts = {
        label: int(np.count_nonzero(entity & (anatomy == label)))
        for label in LOBE_LABELS
    }
    dominant = max(counts, key=counts.get) if any(counts.values()) else None
    centroid_zyx = np.asarray(geometry["centroid_xyz_mm"])[::-1]
    if dominant is None and trees:
        dominant = min(
            trees, key=lambda label: float(trees[label].query(centroid_zyx)[0])
        )
    distance = None
    normalized = [None, None, None]
    if dominant is not None and dominant in trees:
        distance = float(trees[dominant].query(centroid_zyx)[0])
        if (
            anatomy[
                tuple(
                    np.clip(
                        np.rint(
                            centroid_zyx / np.asarray(CANONICAL_SPACING_ZYX) - 0.5
                        ).astype(int),
                        0,
                        np.asarray(anatomy.shape) - 1,
                    )
                )
            ]
            != dominant
        ):
            distance *= -1.0
        box = boxes[dominant]
        centre_voxel = centroid_zyx / np.asarray(CANONICAL_SPACING_ZYX) - 0.5
        normalized = (
            (centre_voxel - box[:3]) / np.maximum(1, box[3:] - box[:3])
        ).tolist()
    return {
        "lung_overlap_fraction": float(sum(counts.values()) / voxels),
        "lobe_overlap_fractions_json": json.dumps(
            {ANATOMY_LABELS[label]: counts[label] / voxels for label in LOBE_LABELS},
            sort_keys=True,
            separators=(",", ":"),
        ),
        "dominant_lobe_label": dominant,
        "dominant_lobe_name": ANATOMY_LABELS.get(dominant),
        "dominant_lobe_overlap_fraction": (
            float(counts.get(dominant, 0) / voxels) if dominant is not None else 0.0
        ),
        "signed_centroid_to_dominant_lobe_boundary_mm": distance,
        "position_zyx_within_dominant_lobe": normalized,
    }


def _prefix(values: dict[str, Any], source: str, target: str) -> dict[str, Any]:
    return {
        (
            target + key[len(source) :]
            if key.startswith(source)
            else target + "_" + key
        ): value
        for key, value in values.items()
    }


def _empty_ring(prefix: str, inner: float, outer: float) -> dict[str, Any]:
    fields = (
        "n",
        "mean",
        "std",
        "median",
        "mad",
        "q10",
        "q25",
        "q75",
        "q90",
    )
    result = {
        f"{prefix}_inner_mm": inner,
        f"{prefix}_outer_mm": outer,
        f"{prefix}_excludes_all_annotated_findings": True,
        f"{prefix}_delta_hu_median": None,
        f"{prefix}_abs_delta_hu_median": None,
        f"{prefix}_robust_standardized_delta_hu": None,
        f"{prefix}_robust_scale_hu": None,
    }
    result.update(
        {f"{prefix}_hu_{field}": (0 if field == "n" else None) for field in fields}
    )
    return result


def _ring_fields(
    image: np.ndarray,
    entity: np.ndarray,
    annotated: np.ndarray,
    *,
    prefix: str,
    inner: float,
    outer: float,
    support: np.ndarray | None = None,
) -> dict[str, Any]:
    value = local_reference_hu(
        image,
        entity,
        annotated,
        support_zyx=support,
        inner_mm=inner,
        outer_mm=outer,
    )
    result = {}
    for key, item in value.items():
        if key.startswith("finding_hu_"):
            continue
        if key.startswith("local_reference_"):
            result[prefix + key.removeprefix("local_reference")] = item
        else:
            result[prefix + "_" + key] = item
    return result


def _scan(
    row: dict[str, Any],
    findings: list[dict[str, Any]],
    archive: tarfile.TarFile,
    corpus: Stage3Corpus,
    entries: dict[tuple[str, str], Any],
    tmp_dir: Path,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    sample_id = row["sample_id"]
    source_shape, source_affine, source_spacing = _source_header(
        row["source_ct_workspace_path"]
    )
    if source_shape != tuple(row["json_spatial_shape_hwd"]):
        raise RuntimeError(f"{sample_id}: JSON/source CT spatial shape mismatch")
    if source_shape != tuple(row["source_original_shape_xyz"]):
        raise RuntimeError(f"{sample_id}: source header/Stage3 original shape mismatch")
    path = _materialize_member(archive, row["source_mask_member"], tmp_dir)
    try:
        rex_image = nib.load(path, mmap=True)
        source_affine, binding_audit = bind_channel_first_annotation_to_source(
            rex_image.shape,
            finding_count=len(findings),
            json_shape_hwd=row["json_spatial_shape_hwd"],
            source_shape_xyz=source_shape,
            mask_affine=rex_image.affine,
            source_affine=source_affine,
        )
        first = np.asanyarray(rex_image.dataobj[0], dtype=np.uint8)
        target_shape, target_affine = _target_geometry(first, source_affine)
        del first
        if target_shape != tuple(row["canonical_shape_xyz"]):
            raise RuntimeError(
                f"{sample_id}: derived canonical XYZ {target_shape} != manifest "
                f"{tuple(row['canonical_shape_xyz'])}"
            )
        canonical_findings: list[np.ndarray] = []
        finding_qc: list[dict[str, Any]] = []
        for expected_index, finding in enumerate(findings):
            if int(finding["finding_index"]) != expected_index:
                raise RuntimeError(f"{sample_id}: finding channels are not contiguous")
            source = np.asanyarray(rex_image.dataobj[expected_index], dtype=np.uint8)
            values, counts = np.unique(source[source != 0], return_counts=True)
            if int(counts.sum()) != int(finding["expected_pixel_count"]):
                raise RuntimeError(
                    f"{finding['finding_id']}: JSON pixel-count mismatch"
                )
            canonical = _canonical_label(
                source, source_affine, target_shape, target_affine
            )
            if canonical.shape != tuple(row["canonical_shape_zyx"]):
                raise RuntimeError(f"{sample_id}: canonical mask/Stage3 shape mismatch")
            canonical_findings.append(canonical)
            transformed_values, transformed_counts = np.unique(
                canonical[canonical != 0], return_counts=True
            )
            finding_qc.append(
                {
                    **finding,
                    "source_entity_values": [int(value) for value in values],
                    "source_entity_pixel_counts": [int(value) for value in counts],
                    "observed_source_pixel_count": int(counts.sum()),
                    "canonical_entity_values": [
                        int(value) for value in transformed_values
                    ],
                    "observed_source_entity_count": int(len(values)),
                    "source_entity_count_matches_json": (
                        len(values) == int(finding["expected_entity_count"])
                    ),
                    "canonical_entity_pixel_counts": [
                        int(value) for value in transformed_counts
                    ],
                    "canonical_pixel_count": int(transformed_counts.sum()),
                    "all_entities_nonempty_after_canonical": set(values)
                    <= set(transformed_values),
                }
            )
    finally:
        path.unlink(missing_ok=True)

    image = np.asarray(corpus.read_array(entries[(sample_id, "img")]), dtype=np.int16)
    body = np.asarray(corpus.read_array(entries[(sample_id, "body")])) != 0
    anatomy = np.asarray(corpus.read_array(entries[(sample_id, "seg")]), dtype=np.uint8)
    if not (
        image.shape == body.shape == anatomy.shape == tuple(row["canonical_shape_zyx"])
    ):
        raise RuntimeError(f"{sample_id}: Stage3 image/body/anatomy geometry mismatch")
    annotated = np.logical_or.reduce([value != 0 for value in canonical_findings])
    trees, boxes, lung, lung_support = _lobe_context(anatomy)
    crop_bbox = tuple(int(value) for value in row["stage4_crop_bbox_zyx_exclusive"])
    body_crop = crop_array(body, crop_bbox)
    anatomy_crop = crop_array(
        np.where(np.isin(anatomy, tuple(ANATOMY_LABELS)), anatomy, 0), crop_bbox
    )
    grid = evaluation_token_grid(body_crop, crop_bbox)
    anatomy_starts, anatomy_lengths, anatomy_values = rle_encode_labels(anatomy_crop)
    entity_rows: list[dict[str, Any]] = []
    for finding, finding_map, qc in zip(findings, canonical_findings, finding_qc):
        source_values = qc["source_entity_values"]
        for value, source_pixels in zip(
            source_values, qc["source_entity_pixel_counts"]
        ):
            entity = finding_map == value
            canonical_pixels = int(entity.sum())
            identity = f"{finding['finding_id']}:e{value:03d}"
            base = {
                "entity_id": identity,
                "finding_id": finding["finding_id"],
                "sample_id": sample_id,
                "patient_id": row["patient_id"],
                "outer_fold": row["outer_fold"],
                "rex_source_split": row["rex_source_split"],
                "annotation_scope": row["annotation_scope"],
                "exhaustive_validation": row["exhaustive_validation"],
                "finding_index": finding["finding_index"],
                "finding_text": finding["finding_text"],
                "category": finding["category"],
                "source_entity_value": int(value),
                "source_pixel_count": int(source_pixels),
                "canonical_nonempty": canonical_pixels > 0,
                "canonical_voxels": canonical_pixels,
            }
            if not canonical_pixels:
                entity_rows.append(
                    {
                        **base,
                        "qc_status": "canonical_resample_empty",
                        "crop_status": "not_applicable",
                        "crop_voxels": 0,
                        "crop_rle_starts_i64": b"",
                        "crop_rle_lengths_i64": b"",
                    }
                )
                continue
            geometry = _geometry_in_full(entity)
            cropped = crop_array(entity, crop_bbox)
            starts, lengths, crop_voxels = rle_encode(cropped)
            token_ids, fills, token_voxels = token_overlap(cropped, grid)
            represented_fraction = token_voxels / canonical_pixels
            crop_fraction = crop_voxels / canonical_pixels
            if crop_voxels == 0:
                crop_status = "excluded"
            elif crop_voxels < canonical_pixels:
                crop_status = "partial"
            else:
                crop_status = "complete"
            anatomy_metrics = _anatomy_metrics(entity, geometry, anatomy, trees, boxes)
            hu = robust_summary(image[entity], "finding_hu")
            hu.update(
                _ring_fields(
                    image,
                    entity,
                    annotated,
                    prefix="local_3to6mm",
                    inner=3.0,
                    outer=6.0,
                    support=body,
                )
            )
            if finding["category"] == HU_PRIMARY_CATEGORY:
                hu.update(
                    _ring_fields(
                        image,
                        entity,
                        annotated,
                        prefix="local_1p5to3mm",
                        inner=1.5,
                        outer=3.0,
                        support=body,
                    )
                )
                hu.update(
                    _ring_fields(
                        image,
                        entity,
                        annotated,
                        prefix="local_6to12mm",
                        inner=6.0,
                        outer=12.0,
                        support=body,
                    )
                )
                hu.update(
                    _ring_fields(
                        image,
                        entity,
                        annotated,
                        prefix="lung_supported_local_3to6mm",
                        inner=3.0,
                        outer=6.0,
                        support=lung_support,
                    )
                )
            else:
                for prefix, inner, outer in (
                    ("local_1p5to3mm", 1.5, 3.0),
                    ("local_6to12mm", 6.0, 12.0),
                    ("lung_supported_local_3to6mm", 3.0, 6.0),
                ):
                    hu.update(_empty_ring(prefix, inner, outer))
            contrast_role = (
                "primary_focal_covariate"
                if finding["category"] == HU_PRIMARY_CATEGORY
                else (
                    "descriptive_regional_covariate"
                    if finding["category"] in HU_DESCRIPTIVE_CATEGORIES
                    else "not_primary_diffuse_or_rare"
                )
            )
            entity_rows.append(
                {
                    **base,
                    **geometry,
                    **_component_separation(entity),
                    **anatomy_metrics,
                    **hu,
                    "qc_status": "passed",
                    "crop_status": crop_status,
                    "crop_voxels": crop_voxels,
                    "crop_represented_fraction": crop_fraction,
                    "crop_rle_starts_i64": starts,
                    "crop_rle_lengths_i64": lengths,
                    "touches_canonical_boundary": touches_bbox_boundary(
                        geometry["bbox_zyx_exclusive"], entity.shape
                    ),
                    "touches_stage4_crop_boundary": (
                        touches_bbox_boundary(
                            _geometry_in_full(cropped)["bbox_zyx_exclusive"],
                            cropped.shape,
                        )
                        if crop_voxels
                        else None
                    ),
                    "token_row_ids_i32": array_bytes(token_ids, "<i4"),
                    "token_fill_f32": array_bytes(fills, "<f4"),
                    "tokens_overlapping": int(len(token_ids)),
                    "token_represented_voxels": token_voxels,
                    "token_represented_fraction": represented_fraction,
                    "token_fill_mean": float(fills.mean()) if len(fills) else None,
                    "token_fill_max": float(fills.max()) if len(fills) else None,
                    "token_fragmentation_count": int(len(token_ids)),
                    "hu_contrast_role": contrast_role,
                    "hu_reference_semantics": (
                        "immediate local reference tissue; not verified healthy tissue"
                    ),
                }
            )
    scan_row = {
        **row,
        "source_ct_shape_xyz_verified": list(source_shape),
        "source_ct_spacing_xyz_verified": list(source_spacing),
        "source_ct_affine": source_affine.reshape(-1).astype(float).tolist(),
        "source_ct_orientation_verified": "".join(nib.aff2axcodes(source_affine)),
        "rex_mask_header_affine": np.asarray(rex_image.affine)
        .reshape(-1)
        .astype(float)
        .tolist(),
        "rex_mask_header_identity": bool(np.allclose(rex_image.affine, np.eye(4))),
        "canonical_affine_ras": target_affine.reshape(-1).astype(float).tolist(),
        "source_shape_affine_association_verified": True,
        **binding_audit,
        "token_grid_shape_zyx": list(grid.grid_shape_zyx),
        "token_window_start_zyx": list(grid.window_start_zyx),
        "token_window_shape_zyx": list(grid.window_shape_zyx),
        "token_padded_shape_zyx": list(grid.padded_shape_zyx),
        "token_extent_mm_xyz": grid.token_extent_mm_xyz.astype(float).tolist(),
        "token_count": int(len(grid.kept_flat_indices)),
        "token_kept_flat_indices_i32": array_bytes(grid.kept_flat_indices, "<i4"),
        "token_coords_xyz_f32": array_bytes(grid.coords_mm_xyz, "<f4"),
        "token_body_occupancy_f32": array_bytes(grid.occupancy, "<f4"),
        "anatomy_crop_rle_starts_i64": anatomy_starts,
        "anatomy_crop_rle_lengths_i64": anatomy_lengths,
        "anatomy_crop_rle_values_u8": anatomy_values,
        "anatomy_labels_json": json.dumps(ANATOMY_LABELS, sort_keys=True),
        "anatomy_source": "CT-RATE publisher TotalSegmentator 2.7.0 pseudo-labels",
        "rex_provides_anatomy_masks": False,
        "available_thoracic_anatomy": [
            "five lung lobes",
            "derived lung union",
            "trachea",
        ],
        "unavailable_thoracic_anatomy": [
            "pleura",
            "bronchial tree/airways beyond trachea",
        ],
        "derived_pleural_support_note": (
            "3 mm dilation of lobe union is a tolerance shell, not a pleural segmentation"
        ),
    }
    return scan_row, finding_qc, entity_rows


def _part_paths(root: Path, shard_id: int) -> dict[str, Path]:
    part = root / "rex" / "parts"
    return {
        "scans": part / f"scans-{shard_id:04d}.parquet",
        "findings": part / f"findings-{shard_id:04d}.parquet",
        "entities": part / f"entities-{shard_id:04d}.parquet",
        "audit": part / f"audit-{shard_id:04d}.json",
    }


def build(args: argparse.Namespace) -> None:
    manifest = json.loads((args.foundation_root / "manifest.json").read_text())
    scans = pq.read_table(args.foundation_root / "rex_scans.parquet").to_pylist()
    findings = pq.read_table(args.foundation_root / "rex_findings.parquet").to_pylist()
    selected = [
        row
        for index, row in enumerate(scans)
        if index % args.num_shards == args.shard_id
    ]
    by_scan: dict[str, list[dict[str, Any]]] = {}
    for finding in findings:
        by_scan.setdefault(finding["sample_id"], []).append(finding)
    paths = _part_paths(args.foundation_root, args.shard_id)
    if all(path.exists() for path in paths.values()):
        print(json.dumps({"status": "already_complete", "shard": args.shard_id}))
        return
    if any(path.exists() for path in paths.values()):
        raise RuntimeError(f"partial output exists for shard {args.shard_id}")
    paths["scans"].parent.mkdir(parents=True, exist_ok=True)
    tmp_dir = Path(args.tmp_dir or tempfile.gettempdir())
    tmp_dir.mkdir(parents=True, exist_ok=True)
    corpus = Stage3Corpus(args.stage3_root)
    entries = corpus.entries(
        (row["sample_id"] for row in selected), ("img", "body", "seg")
    )
    scan_rows: list[dict[str, Any]] = []
    finding_rows: list[dict[str, Any]] = []
    entity_rows: list[dict[str, Any]] = []
    with (
        nullcontext(args.rex_archive)
        if args.rex_archive.is_dir()
        else tarfile.open(args.rex_archive, mode="r:*")
    ) as archive:
        for index, row in enumerate(selected, 1):
            local_findings = sorted(
                by_scan[row["sample_id"]], key=lambda item: item["finding_index"]
            )
            scan, finding, entity = _scan(
                row, local_findings, archive, corpus, entries, tmp_dir
            )
            scan_rows.append(scan)
            finding_rows.extend(finding)
            entity_rows.extend(entity)
            print(
                json.dumps(
                    {
                        "event": "scan_complete",
                        "shard": args.shard_id,
                        "position": index,
                        "scans": len(selected),
                        "sample_id": row["sample_id"],
                        "findings": len(finding),
                        "entities": len(entity),
                    },
                    sort_keys=True,
                ),
                flush=True,
            )
    metadata = {
        "format": SPATIAL_CACHE_FORMAT,
        "dataset": "rexgroundingct",
        "shard_id": args.shard_id,
        "num_shards": args.num_shards,
        "rex_scans_manifest_sha256": manifest["tables"]["rex_scans"]["sha256"],
        "rex_findings_manifest_sha256": manifest["tables"]["rex_findings"]["sha256"],
        "source_archive_sha256": manifest["source"]["rex_archive_sha256"],
        "hu_local_reference": {
            "primary_band_mm": [3.0, 6.0],
            "nodule_sensitivity_bands_mm": [[1.5, 3.0], [6.0, 12.0]],
            "standardization": "median difference / (1.4826 * local-reference MAD)",
            "semantics": "local reference, never verified healthy",
            "primary_interpretable_category": "2d pulmonary nodules/masses",
        },
    }
    _write_table(paths["scans"], scan_rows, {**metadata, "table": "scans"})
    _write_table(paths["findings"], finding_rows, {**metadata, "table": "findings"})
    _write_table(paths["entities"], entity_rows, {**metadata, "table": "entities"})
    audit = {
        **metadata,
        "status": "passed",
        "scans": len(scan_rows),
        "findings": len(finding_rows),
        "entities": len(entity_rows),
        "canonical_empty_entities": sum(
            not row["canonical_nonempty"] for row in entity_rows
        ),
        "crop_excluded_entities": sum(
            row["crop_status"] == "excluded" for row in entity_rows
        ),
        "parts": {
            name: {"path": str(path.resolve()), "sha256": sha256_file(path)}
            for name, path in paths.items()
            if name != "audit"
        },
    }
    _atomic_json(paths["audit"], audit)
    print(json.dumps(audit, indent=2, sort_keys=True))


def _all_parts(root: Path, kind: str, count: int) -> list[Path]:
    result = [_part_paths(root, index)[kind] for index in range(count)]
    missing = [str(path) for path in result if not path.is_file()]
    if missing:
        raise RuntimeError(f"missing {kind} parts: {missing[:5]}")
    return result


def finalize(args: argparse.Namespace) -> None:
    source_manifest = json.loads((args.foundation_root / "manifest.json").read_text())
    parts = {
        kind: _all_parts(args.foundation_root, kind, args.num_shards)
        for kind in ("scans", "findings", "entities")
    }
    rows = {
        kind: sum(pq.ParquetFile(path).metadata.num_rows for path in paths)
        for kind, paths in parts.items()
    }
    actual = {
        "scans": rows["scans"],
        "findings": rows["findings"],
        "entities": rows["entities"],
    }
    if (
        actual["scans"] != EXPECTED["scans"]
        or actual["findings"] != EXPECTED["findings"]
    ):
        raise RuntimeError(
            f"ReX cache scan/finding totals changed: {actual} != {EXPECTED}"
        )
    entity_columns = [
        "entity_id",
        "sample_id",
        "patient_id",
        "outer_fold",
        "source_entity_value",
        "source_pixel_count",
        "canonical_voxels",
        "canonical_nonempty",
        "crop_status",
        "crop_voxels",
        "tokens_overlapping",
        "token_represented_voxels",
        "category",
        "lung_overlap_fraction",
    ]
    entities = pa.concat_tables(
        [pq.read_table(path, columns=entity_columns) for path in parts["entities"]],
        promote_options="default",
    ).to_pylist()
    if len({row["entity_id"] for row in entities}) != len(entities):
        raise RuntimeError("ReX stable entity IDs are not unique")
    patients_by_fold: dict[int, set[str]] = {}
    for row in entities:
        patients_by_fold.setdefault(int(row["outer_fold"]), set()).add(
            row["patient_id"]
        )
    overlaps = {
        f"{a}/{b}": len(patients_by_fold[a] & patients_by_fold[b])
        for a in sorted(patients_by_fold)
        for b in sorted(patients_by_fold)
        if a < b
    }
    if any(overlaps.values()):
        raise RuntimeError(f"patient leakage across ReX folds: {overlaps}")
    finding_qc = pa.concat_tables(
        [
            pq.read_table(
                path,
                columns=[
                    "finding_id",
                    "observed_source_pixel_count",
                    "expected_pixel_count",
                    "source_entity_values",
                    "expected_entity_count",
                    "observed_source_entity_count",
                    "source_entity_count_matches_json",
                    "all_entities_nonempty_after_canonical",
                ],
            )
            for path in parts["findings"]
        ],
        promote_options="default",
    ).to_pylist()
    if any(
        row["observed_source_pixel_count"] != row["expected_pixel_count"]
        for row in finding_qc
    ):
        raise RuntimeError("source pixel validation failed")
    declared_entities = sum(int(row["expected_entity_count"]) for row in finding_qc)
    observed_entities = sum(
        int(row["observed_source_entity_count"]) for row in finding_qc
    )
    if declared_entities != EXPECTED["json_declared_entities"]:
        raise RuntimeError("JSON-declared entity total changed")
    if observed_entities != len(entities):
        raise RuntimeError(
            "spatial entity cache does not match observed source label values"
        )
    entity_count_mismatches = [
        row for row in finding_qc if not row["source_entity_count_matches_json"]
    ]
    file_records = {
        kind: [
            {
                "path": str(path.resolve()),
                "sha256": sha256_file(path),
                "rows": pq.ParquetFile(path).metadata.num_rows,
                "bytes": path.stat().st_size,
            }
            for path in paths
        ]
        for kind, paths in parts.items()
    }
    result = {
        "format": SPATIAL_CACHE_FORMAT,
        "dataset": "rexgroundingct",
        "status": "passed",
        "source_manifest": source_manifest,
        "num_parts": args.num_shards,
        **actual,
        "patients": len({row["patient_id"] for row in entities}),
        "json_declared_entities": declared_entities,
        "spatial_mask_entities": observed_entities,
        "entity_count_mismatch_findings": len(entity_count_mismatches),
        "entity_count_mismatch_examples": [
            {
                "finding_id": row["finding_id"],
                "json_declared": row["expected_entity_count"],
                "observed_unique_nonzero_values": row["observed_source_entity_count"],
                "source_entity_values": row["source_entity_values"],
            }
            for row in entity_count_mismatches[:20]
        ],
        "patients_by_fold": {
            str(fold): len(values) for fold, values in sorted(patients_by_fold.items())
        },
        "patient_fold_overlaps": overlaps,
        "canonical_empty_entities": sum(
            not row["canonical_nonempty"] for row in entities
        ),
        "crop_excluded_entities": sum(
            row["crop_status"] == "excluded" for row in entities
        ),
        "crop_partial_entities": sum(
            row["crop_status"] == "partial" for row in entities
        ),
        "token_unrepresented_entities": sum(
            row["tokens_overlapping"] == 0 for row in entities
        ),
        "category_entities": dict(Counter(row["category"] for row in entities)),
        "files": file_records,
        "anatomy_contract": {
            "source": "CT-RATE publisher TotalSegmentator 2.7.0 pseudo-labels",
            "available": list(ANATOMY_LABELS.values()),
            "unavailable": ["pleura", "bronchial tree/airways beyond trachea"],
            "rex_itself_provides_only_finding_masks": True,
        },
        "hu_contract": {
            "primary": "2d pulmonary nodules/masses; 3-6 mm local-reference annulus",
            "sensitivity_mm": [[1.5, 3.0], [6.0, 12.0]],
            "standardized_delta": "(finding median - annulus median)/(1.4826*annulus MAD)",
            "annotation_exclusion": "all annotated ReX finding voxels in the scan",
            "interpretation": "phenotype/alternative-explanation covariate, not healthy-tissue contrast",
        },
    }
    _atomic_json(args.foundation_root / "rex" / "cache_manifest.json", result)
    print(json.dumps(result, indent=2, sort_keys=True))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage3-root", type=Path, default=DEFAULT_STAGE3)
    parser.add_argument("--rex-archive", "--rex-root", type=Path, default=DEFAULT_REX)
    parser.add_argument("--foundation-root", type=Path, default=DEFAULT_FOUNDATION)
    parser.add_argument("--num-shards", type=int, default=64)
    parser.add_argument("--shard-id", type=int)
    parser.add_argument("--tmp-dir", type=Path)
    parser.add_argument("--finalize", action="store_true")
    args = parser.parse_args()
    if args.num_shards < 1:
        parser.error("--num-shards must be positive")
    if args.finalize:
        finalize(args)
    else:
        if args.shard_id is None or not 0 <= args.shard_id < args.num_shards:
            parser.error("build mode needs --shard-id in [0, num-shards)")
        build(args)


if __name__ == "__main__":
    main()
