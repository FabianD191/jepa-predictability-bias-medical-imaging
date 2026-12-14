"""Shared, model-independent spatial annotation primitives.

The Phase-1 cache keeps masks in the canonical patient grid and records the
exact full-volume evaluation token boxes.  No function in this module needs a
checkpoint or an encoder forward pass.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

SPATIAL_CACHE_FORMAT = "ctjepa-spatial-annotation-v1"
FOLD_SALT = "ctjepa-spatial-outer-fold-v1"
CANONICAL_SPACING_XYZ = (1.0, 1.0, 1.5)
CANONICAL_SPACING_ZYX = (1.5, 1.0, 1.0)
PRODUCTION_PATCH_ZYX = (16, 24, 24)
PRODUCTION_TOKEN_EXTENT_XYZ = (24.0, 24.0, 24.0)
PRODUCTION_MAXIMUM_EXTENT_MM = 480.0


def bind_channel_first_annotation_to_source(
    mask_shape_fhwd: Sequence[int],
    *,
    finding_count: int,
    json_shape_hwd: Sequence[int],
    source_shape_xyz: Sequence[int],
    mask_affine: np.ndarray,
    source_affine: np.ndarray,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Validate ReX's ``(F,H,W,D)`` grid, then bind the source CT affine."""
    mask_shape = tuple(int(value) for value in mask_shape_fhwd)
    spatial = tuple(int(value) for value in json_shape_hwd)
    source = tuple(int(value) for value in source_shape_xyz)
    if len(mask_shape) != 4 or mask_shape[0] != int(finding_count):
        raise ValueError("annotation is not channel-first (F,H,W,D)")
    if mask_shape[1:] != spatial or spatial != source:
        raise ValueError("annotation, JSON, and source CT spatial shapes differ")
    mask_affine = np.asarray(mask_affine, dtype=np.float64)
    source_affine = np.asarray(source_affine, dtype=np.float64)
    if mask_affine.shape != (4, 4) or source_affine.shape != (4, 4):
        raise ValueError("affines must be 4x4")
    if (
        not np.all(np.isfinite(source_affine))
        or abs(np.linalg.det(source_affine[:3, :3])) < 1e-8
    ):
        raise ValueError("source CT affine is non-finite or singular")
    return source_affine.copy(), {
        "channel_first_shape_verified": True,
        "spatial_shape_verified": True,
        "release_mask_affine_identity": bool(np.allclose(mask_affine, np.eye(4))),
        "geometry_affine_source": "matched source CT after exact name/shape check",
    }


def sha256_file(path: Path | str) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_json_sha256(value: Any) -> str:
    payload = json.dumps(
        value, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()
    return hashlib.sha256(payload).hexdigest()


def deterministic_group_folds(
    groups: Iterable[str], folds: int = 5, *, salt: str = FOLD_SALT
) -> dict[str, int]:
    """Balanced stable-hash folds; a group can occur in only one fold."""
    unique = sorted({str(group) for group in groups})
    if folds < 2 or len(unique) < folds:
        raise ValueError("grouped folds require at least one group per fold")

    def key(group: str) -> bytes:
        return hashlib.sha256(f"{salt}\0{group}".encode()).digest()

    ranked = sorted(unique, key=lambda group: (key(group), group))
    return {group: index % folds for index, group in enumerate(ranked)}


def array_bytes(array: np.ndarray, dtype: np.dtype | str) -> bytes:
    return np.ascontiguousarray(array, dtype=dtype).tobytes()


def from_array_bytes(
    payload: bytes, dtype: np.dtype | str, shape: Sequence[int] = (-1,)
) -> np.ndarray:
    return np.frombuffer(payload, dtype=dtype).reshape(tuple(shape)).copy()


def rle_encode(mask: np.ndarray) -> tuple[bytes, bytes, int]:
    """Lossless little-endian int64 run-length encoding in C-order ZYX."""
    flat = np.asarray(mask, dtype=bool).reshape(-1)
    occupied = np.flatnonzero(flat)
    if not len(occupied):
        return b"", b"", 0
    cuts = np.r_[True, np.diff(occupied) != 1]
    starts = occupied[cuts].astype("<i8", copy=False)
    ends = np.r_[occupied[np.flatnonzero(cuts)[1:] - 1], occupied[-1]]
    lengths = (ends - starts + 1).astype("<i8", copy=False)
    return starts.tobytes(), lengths.tobytes(), int(len(occupied))


def rle_decode(
    starts_payload: bytes,
    lengths_payload: bytes,
    shape_zyx: Sequence[int],
) -> np.ndarray:
    starts = np.frombuffer(starts_payload, dtype="<i8")
    lengths = np.frombuffer(lengths_payload, dtype="<i8")
    if starts.shape != lengths.shape or np.any(lengths <= 0):
        raise ValueError("invalid RLE payload")
    size = int(np.prod(shape_zyx))
    output = np.zeros(size, dtype=bool)
    for start, length in zip(starts, lengths):
        stop = int(start + length)
        if start < 0 or stop > size:
            raise ValueError("RLE run exceeds declared shape")
        output[int(start) : stop] = True
    return output.reshape(tuple(int(value) for value in shape_zyx))


def rle_encode_labels(labels: np.ndarray) -> tuple[bytes, bytes, bytes]:
    """Lossless sparse RLE for non-zero uint8 anatomy labels."""
    flat = np.asarray(labels, dtype=np.uint8).reshape(-1)
    occupied = np.flatnonzero(flat)
    if not len(occupied):
        return b"", b"", b""
    values = flat[occupied]
    cuts = np.r_[True, (np.diff(occupied) != 1) | (values[1:] != values[:-1])]
    starts = occupied[cuts].astype("<i8", copy=False)
    first = np.flatnonzero(cuts)
    ends = np.r_[occupied[first[1:] - 1], occupied[-1]]
    lengths = (ends - starts + 1).astype("<i8", copy=False)
    return starts.tobytes(), lengths.tobytes(), values[cuts].tobytes()


def rle_decode_labels(
    starts_payload: bytes,
    lengths_payload: bytes,
    values_payload: bytes,
    shape_zyx: Sequence[int],
) -> np.ndarray:
    starts = np.frombuffer(starts_payload, dtype="<i8")
    lengths = np.frombuffer(lengths_payload, dtype="<i8")
    values = np.frombuffer(values_payload, dtype=np.uint8)
    if not (starts.shape == lengths.shape == values.shape):
        raise ValueError("invalid labelled RLE payload")
    output = np.zeros(int(np.prod(shape_zyx)), dtype=np.uint8)
    for start, length, value in zip(starts, lengths, values):
        output[int(start) : int(start + length)] = value
    return output.reshape(tuple(int(value) for value in shape_zyx))


def body_margin_crop(
    shape_zyx: Sequence[int],
    body_bbox_zyx_exclusive: Sequence[int],
    *,
    spacing_zyx: Sequence[float] = CANONICAL_SPACING_ZYX,
    margin_mm: float = 10.0,
) -> tuple[int, int, int, int, int, int]:
    shape = np.asarray(shape_zyx, dtype=np.int64)
    bbox = np.asarray(body_bbox_zyx_exclusive, dtype=np.int64)
    spacing = np.asarray(spacing_zyx, dtype=np.float64)
    if shape.shape != (3,) or bbox.shape != (6,) or spacing.shape != (3,):
        raise ValueError("invalid body-crop geometry")
    margin = np.ceil(float(margin_mm) / spacing).astype(np.int64)
    starts = np.maximum(0, bbox[:3] - margin)
    stops = np.minimum(shape, bbox[3:] + margin)
    if np.any(starts >= stops):
        raise ValueError("body crop is empty")
    return tuple(int(value) for value in np.r_[starts, stops])


def crop_array(array: np.ndarray, bbox_zyx_exclusive: Sequence[int]) -> np.ndarray:
    bbox = tuple(int(value) for value in bbox_zyx_exclusive)
    return np.ascontiguousarray(
        array[tuple(slice(bbox[axis], bbox[axis + 3]) for axis in range(3))]
    )


@dataclass(frozen=True)
class EvaluationTokenGrid:
    crop_bbox_zyx_exclusive: tuple[int, int, int, int, int, int]
    window_start_zyx: tuple[int, int, int]
    window_shape_zyx: tuple[int, int, int]
    padded_shape_zyx: tuple[int, int, int]
    grid_shape_zyx: tuple[int, int, int]
    kept_flat_indices: np.ndarray
    coords_mm_xyz: np.ndarray
    occupancy: np.ndarray
    token_extent_mm_xyz: np.ndarray


def evaluation_token_grid(
    body_crop_zyx: np.ndarray,
    crop_bbox_zyx_exclusive: Sequence[int],
    *,
    spacing_xyz: Sequence[float] = CANONICAL_SPACING_XYZ,
    patch_size_zyx: Sequence[int] = PRODUCTION_PATCH_ZYX,
    maximum_extent_mm: float = PRODUCTION_MAXIMUM_EXTENT_MM,
) -> EvaluationTokenGrid:
    """Reproduce the deterministic complete-volume token window without torch."""
    body = np.asarray(body_crop_zyx) != 0
    spacing_xyz = np.asarray(spacing_xyz, dtype=np.float64)
    spacing_zyx = spacing_xyz[::-1]
    patch = np.asarray(patch_size_zyx, dtype=np.int64)
    if body.ndim != 3 or spacing_xyz.shape != (3,) or patch.shape != (3,):
        raise ValueError("invalid token-grid input")
    maximum = np.maximum(
        1, np.floor(float(maximum_extent_mm) / (patch * spacing_zyx)).astype(int)
    )
    window_voxels = maximum * patch
    starts = np.maximum(0, (np.asarray(body.shape) - window_voxels) // 2)
    stops = np.minimum(np.asarray(body.shape), starts + window_voxels)
    selected = body[
        tuple(slice(int(start), int(stop)) for start, stop in zip(starts, stops))
    ]
    pads = (-np.asarray(selected.shape)) % patch
    padded = np.pad(
        selected,
        tuple((0, int(pad)) for pad in pads),
        mode="constant",
        constant_values=False,
    )
    grid_shape = np.asarray(padded.shape) // patch
    view = padded.reshape(
        grid_shape[0], patch[0], grid_shape[1], patch[1], grid_shape[2], patch[2]
    )
    occupancy = view.mean(axis=(1, 3, 5), dtype=np.float64).astype(np.float32)
    keep = occupancy.reshape(-1) > 0
    grid = np.stack(
        np.meshgrid(*(np.arange(int(n)) for n in grid_shape), indexing="ij"),
        axis=-1,
    ).reshape(-1, 3)
    crop_start = np.asarray(crop_bbox_zyx_exclusive[:3], dtype=np.float64)
    centres_zyx = crop_start + starts + (grid + 0.5) * patch
    coords_xyz = (centres_zyx * spacing_zyx)[:, ::-1]
    extent_xyz = (patch * spacing_zyx)[::-1]
    return EvaluationTokenGrid(
        tuple(int(value) for value in crop_bbox_zyx_exclusive),
        tuple(int(value) for value in starts),
        tuple(int(value) for value in selected.shape),
        tuple(int(value) for value in padded.shape),
        tuple(int(value) for value in grid_shape),
        np.flatnonzero(keep).astype(np.int32),
        coords_xyz[keep].astype(np.float32),
        occupancy.reshape(-1)[keep].astype(np.float32),
        extent_xyz.astype(np.float32),
    )


def token_overlap(
    mask_crop_zyx: np.ndarray,
    grid: EvaluationTokenGrid,
    *,
    patch_size_zyx: Sequence[int] = PRODUCTION_PATCH_ZYX,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Return kept-token row IDs and exact fill fractions for one entity."""
    mask = np.asarray(mask_crop_zyx, dtype=bool)
    patch = np.asarray(patch_size_zyx, dtype=np.int64)
    starts = np.asarray(grid.window_start_zyx)
    shape = np.asarray(grid.window_shape_zyx)
    selected = mask[
        tuple(
            slice(int(start), int(start + size)) for start, size in zip(starts, shape)
        )
    ]
    padded = np.pad(
        selected,
        tuple(
            (0, int(stop - size))
            for size, stop in zip(selected.shape, grid.padded_shape_zyx)
        ),
        mode="constant",
        constant_values=False,
    )
    gs = np.asarray(grid.grid_shape_zyx)
    view = padded.reshape(gs[0], patch[0], gs[1], patch[1], gs[2], patch[2])
    counts = view.sum(axis=(1, 3, 5), dtype=np.int64).reshape(-1)
    kept_counts = counts[grid.kept_flat_indices]
    local = np.flatnonzero(kept_counts)
    fills = kept_counts[local].astype(np.float32) / float(np.prod(patch))
    return local.astype(np.int32), fills, int(kept_counts.sum())


def robust_summary(values: np.ndarray, prefix: str) -> dict[str, float | int | None]:
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]
    names = ("mean", "std", "median", "mad", "q10", "q25", "q75", "q90")
    if not len(values):
        return {f"{prefix}_n": 0, **{f"{prefix}_{name}": None for name in names}}
    q10, q25, median, q75, q90 = np.percentile(values, (10, 25, 50, 75, 90))
    mad = np.median(np.abs(values - median))
    return {
        f"{prefix}_n": int(len(values)),
        f"{prefix}_mean": float(values.mean()),
        f"{prefix}_std": float(values.std()),
        f"{prefix}_median": float(median),
        f"{prefix}_mad": float(mad),
        f"{prefix}_q10": float(q10),
        f"{prefix}_q25": float(q25),
        f"{prefix}_q75": float(q75),
        f"{prefix}_q90": float(q90),
    }


def local_reference_hu(
    image_zyx: np.ndarray,
    entity_mask_zyx: np.ndarray,
    all_annotated_zyx: np.ndarray,
    *,
    spacing_zyx: Sequence[float] = CANONICAL_SPACING_ZYX,
    support_zyx: np.ndarray | None = None,
    inner_mm: float = 3.0,
    outer_mm: float = 6.0,
) -> dict[str, Any]:
    """Inside-versus-annulus HU phenotype; the annulus is not called healthy."""
    from scipy import ndimage

    entity = np.asarray(entity_mask_zyx, dtype=bool)
    annotated = np.asarray(all_annotated_zyx, dtype=bool)
    if image_zyx.shape != entity.shape or annotated.shape != entity.shape:
        raise ValueError("HU phenotype arrays must share a grid")
    if not 0 <= inner_mm < outer_mm:
        raise ValueError("local-reference radii must satisfy 0 <= inner < outer")
    occupied = np.argwhere(entity)
    if not len(occupied):
        raise ValueError("cannot measure an empty entity")
    pad = np.ceil(outer_mm / np.asarray(spacing_zyx)).astype(int) + 1
    starts = np.maximum(0, occupied.min(axis=0) - pad)
    stops = np.minimum(np.asarray(entity.shape), occupied.max(axis=0) + 1 + pad)
    slices = tuple(slice(int(a), int(b)) for a, b in zip(starts, stops))
    local_entity = entity[slices]
    distance = ndimage.distance_transform_edt(
        ~local_entity, sampling=tuple(float(v) for v in spacing_zyx)
    )
    ring = (distance > inner_mm) & (distance <= outer_mm)
    ring &= ~annotated[slices]
    if support_zyx is not None:
        ring &= np.asarray(support_zyx, dtype=bool)[slices]
    inside = np.asarray(image_zyx)[entity]
    reference = np.asarray(image_zyx)[slices][ring]
    result: dict[str, Any] = {
        "local_reference_inner_mm": float(inner_mm),
        "local_reference_outer_mm": float(outer_mm),
        "local_reference_excludes_all_annotated_findings": True,
        **robust_summary(inside, "finding_hu"),
        **robust_summary(reference, "local_reference_hu"),
    }
    if len(reference):
        raw = float(np.median(inside) - np.median(reference))
        scale = float(1.4826 * np.median(np.abs(reference - np.median(reference))))
        result.update(
            delta_hu_median=raw,
            abs_delta_hu_median=abs(raw),
            robust_standardized_delta_hu=(raw / scale if scale > 1e-6 else None),
            local_reference_robust_scale_hu=scale,
        )
    else:
        result.update(
            delta_hu_median=None,
            abs_delta_hu_median=None,
            robust_standardized_delta_hu=None,
            local_reference_robust_scale_hu=None,
        )
    return result


def surface_area_mm2(mask_zyx: np.ndarray, spacing_xyz: Sequence[float]) -> float:
    mask = np.asarray(mask_zyx, dtype=bool)
    spacing_zyx = np.asarray(spacing_xyz, dtype=np.float64)[::-1]
    area = 0.0
    for axis in range(3):
        face_area = float(np.prod(np.delete(spacing_zyx, axis)))
        padded = np.pad(mask, [(1, 1) if i == axis else (0, 0) for i in range(3)])
        area += (
            float(np.count_nonzero(np.diff(padded.astype(np.int8), axis=axis)))
            * face_area
        )
    return area


def entity_geometry(
    mask_zyx: np.ndarray,
    spacing_xyz: Sequence[float] = CANONICAL_SPACING_XYZ,
) -> dict[str, Any]:
    """Stable physical geometry for one non-empty labelled entity."""
    from scipy import ndimage

    mask = np.asarray(mask_zyx, dtype=bool)
    indices = np.argwhere(mask)
    if not len(indices):
        raise ValueError("entity geometry requires foreground")
    spacing_xyz = np.asarray(spacing_xyz, dtype=np.float64)
    spacing_zyx = spacing_xyz[::-1]
    points_xyz = (indices.astype(np.float64) + 0.5) * spacing_zyx
    points_xyz = points_xyz[:, ::-1]
    starts = indices.min(axis=0)
    stops = indices.max(axis=0) + 1
    voxels = int(len(indices))
    volume = float(voxels * np.prod(spacing_xyz))
    area = surface_area_mm2(mask, spacing_xyz)
    compactness = float(36.0 * math.pi * volume**2 / area**3) if area else None
    if len(points_xyz) >= 3:
        eigenvalues = np.linalg.eigvalsh(np.cov(points_xyz, rowvar=False, bias=True))
        eigenvalues = np.maximum(eigenvalues, 0.0)
        elongation = (
            float(math.sqrt(eigenvalues[-1] / eigenvalues[0]))
            if eigenvalues[0] > 1e-8
            else None
        )
    else:
        eigenvalues = np.full(3, np.nan)
        elongation = None
    structure = np.ones((3, 3, 3), dtype=np.uint8)
    components, count = ndimage.label(mask, structure=structure)
    component_sizes = np.bincount(components.reshape(-1), minlength=count + 1)[1:]
    return {
        "canonical_voxels": voxels,
        "volume_mm3": volume,
        "equivalent_sphere_diameter_mm": float((6.0 * volume / math.pi) ** (1.0 / 3.0)),
        "surface_area_mm2": area,
        "compactness": compactness,
        "elongation": elongation,
        "principal_variances_mm2": [
            float(v) if np.isfinite(v) else None for v in eigenvalues[::-1]
        ],
        "centroid_xyz_mm": points_xyz.mean(axis=0).astype(float).tolist(),
        "bbox_zyx_exclusive": [int(value) for value in np.r_[starts, stops]],
        "bbox_extent_xyz_mm": ((stops - starts) * spacing_zyx)[::-1]
        .astype(float)
        .tolist(),
        "connected_component_count": int(count),
        "largest_component_fraction": float(component_sizes.max() / voxels),
    }


def touches_bbox_boundary(
    entity_bbox_zyx_exclusive: Sequence[int], shape_zyx: Sequence[int]
) -> bool:
    bbox = np.asarray(entity_bbox_zyx_exclusive, dtype=np.int64)
    shape = np.asarray(shape_zyx, dtype=np.int64)
    return bool(np.any(bbox[:3] == 0) or np.any(bbox[3:] == shape))
