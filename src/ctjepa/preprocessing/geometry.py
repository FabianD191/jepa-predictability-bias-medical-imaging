from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np
from nibabel.processing import resample_from_to, resample_to_output


@dataclass
class GeometryResult:
    image_xyz: np.ndarray
    annotation_xyz: np.ndarray | None
    affine_ras: np.ndarray
    details: dict[str, Any]


def _sampled_stats(data: np.ndarray, max_values: int = 1_000_000) -> dict[str, float]:
    flat = data.reshape(-1)
    step = max(1, flat.size // max_values)
    sample = np.asarray(flat[::step][:max_values], dtype=np.float32)
    finite = np.isfinite(sample)
    valid = sample[finite]
    if valid.size == 0:
        return {
            "min": float("nan"),
            "max": float("nan"),
            "median": float("nan"),
            "p01": float("nan"),
            "p99": float("nan"),
            "nonfinite_fraction": 1.0,
        }
    p01, median, p99 = np.percentile(valid, [1.0, 50.0, 99.0])
    return {
        "min": float(valid.min()),
        "max": float(valid.max()),
        "median": float(median),
        "p01": float(p01),
        "p99": float(p99),
        "nonfinite_fraction": float(1.0 - finite.mean()),
    }


def canonicalize_and_resample(
    image_path: Path,
    annotation_path: Path | None,
    spacing_xyz: tuple[float, float, float],
    hu_clip: tuple[int, int],
    invalid_below_hu: float,
    invalid_replacement_hu: float,
    image_order: int,
    annotation_order: int,
) -> GeometryResult:
    source = nib.load(str(image_path))
    if len(source.shape) != 3:
        raise ValueError(f"expected a 3D image, got shape {source.shape}")
    source_affine = np.asarray(source.affine, dtype=np.float64)
    if (
        not np.all(np.isfinite(source_affine))
        or abs(np.linalg.det(source_affine[:3, :3])) < 1e-8
    ):
        raise ValueError("image affine is non-finite or singular")

    raw = np.asanyarray(source.dataobj).astype(np.float32, copy=False)
    raw_stats = _sampled_stats(raw)
    sanitized = np.array(raw, dtype=np.float32, copy=True)
    sanitized[~np.isfinite(sanitized)] = invalid_replacement_hu
    sanitized[sanitized < invalid_below_hu] = invalid_replacement_hu
    np.clip(sanitized, hu_clip[0], hu_clip[1], out=sanitized)

    prepared = nib.Nifti1Image(sanitized, source_affine)
    canonical = nib.as_closest_canonical(prepared)
    canonical_spacing = tuple(float(x) for x in canonical.header.get_zooms()[:3])
    canonical_shape = tuple(int(x) for x in canonical.shape)
    target = resample_to_output(
        canonical,
        voxel_sizes=spacing_xyz,
        order=image_order,
        mode="constant",
        cval=float(invalid_replacement_hu),
    )
    target_float = target.get_fdata(dtype=np.float32)
    np.clip(target_float, hu_clip[0], hu_clip[1], out=target_float)
    image_xyz = np.rint(target_float).astype(np.int16)

    annotation_xyz: np.ndarray | None = None
    annotation_details: dict[str, Any] = {"present": False}
    if annotation_path is not None:
        annotation = nib.load(str(annotation_path))
        if len(annotation.shape) not in (3, 4):
            raise ValueError(
                f"expected a 3D or channel-last 4D annotation, got {annotation.shape}"
            )
        annotation_affine = np.asarray(annotation.affine, dtype=np.float64)
        annotation_details = {
            "present": True,
            "original_shape": [int(x) for x in annotation.shape],
            "original_orientation": "".join(nib.aff2axcodes(annotation_affine)),
            "source_grid_matches_image_direct": bool(
                annotation.shape[:3] == source.shape
                and np.allclose(annotation_affine, source_affine, atol=1e-4, rtol=1e-5)
            ),
        }
        annotation_data = np.asanyarray(annotation.dataobj)
        if not np.issubdtype(annotation_data.dtype, np.integer):
            rounded = np.rint(annotation_data)
            if not np.allclose(annotation_data, rounded, atol=1e-5):
                raise ValueError("annotation contains non-integral values")
            annotation_data = rounded
        if annotation_data.min(initial=0) < 0 or annotation_data.max(initial=0) > 255:
            raise ValueError("annotation labels do not fit uint8")
        annotation_prepared = nib.Nifti1Image(
            annotation_data.astype(np.uint8), annotation_affine
        )
        annotation_canonical = nib.as_closest_canonical(annotation_prepared)
        source_grid_equivalent = bool(
            annotation_canonical.shape[:3] == canonical.shape
            and np.allclose(
                annotation_canonical.affine, canonical.affine, atol=1e-4, rtol=1e-5
            )
        )
        annotation_details["source_grid_equivalent_after_reorientation"] = (
            source_grid_equivalent
        )
        annotation_details["source_grid_matches_image"] = source_grid_equivalent
        if not source_grid_equivalent:
            raise ValueError("annotation and source image physical grids do not match")
        if len(annotation_canonical.shape) == 3:
            annotation_target = resample_from_to(
                annotation_canonical,
                (target.shape, target.affine),
                order=annotation_order,
                mode="constant",
                cval=0,
            )
            annotation_xyz = np.rint(
                annotation_target.get_fdata(dtype=np.float32)
            ).astype(np.uint8)
        else:
            channels: list[np.ndarray] = []
            canonical_data = np.asanyarray(annotation_canonical.dataobj)
            for channel_index in range(annotation_canonical.shape[3]):
                channel = nib.Nifti1Image(
                    canonical_data[..., channel_index].astype(np.uint8),
                    annotation_canonical.affine,
                )
                channel_target = resample_from_to(
                    channel,
                    (target.shape, target.affine),
                    order=annotation_order,
                    mode="constant",
                    cval=0,
                )
                channels.append(
                    np.rint(channel_target.get_fdata(dtype=np.float32)).astype(np.uint8)
                )
            annotation_xyz = np.stack(channels, axis=-1)
        annotation_details["canonical_grid_matches_image"] = bool(
            annotation_xyz.shape[:3] == image_xyz.shape
        )
        annotation_details["channel_count"] = (
            int(annotation_xyz.shape[3]) if annotation_xyz.ndim == 4 else None
        )

    details = {
        "original_shape": [int(x) for x in source.shape],
        "original_spacing_xyz": [float(x) for x in source.header.get_zooms()[:3]],
        "original_orientation": "".join(nib.aff2axcodes(source_affine)),
        "canonicalized_source_shape_xyz": list(canonical_shape),
        "canonicalized_source_spacing_xyz": list(canonical_spacing),
        "canonical_shape_xyz": [int(x) for x in image_xyz.shape],
        "canonical_spacing_xyz": [float(x) for x in spacing_xyz],
        "canonical_orientation": "RAS",
        "canonical_affine_ras": np.asarray(target.affine, dtype=float).tolist(),
        "z_extent_mm": float(max(0, image_xyz.shape[2] - 1) * spacing_xyz[2]),
        "original_z_extent_mm": float(
            max(0, canonical_shape[2] - 1) * canonical_spacing[2]
        ),
        "raw_sampled_stats": raw_stats,
        "annotation": annotation_details,
    }
    return GeometryResult(image_xyz, annotation_xyz, np.asarray(target.affine), details)


def sampled_hu_stats(
    image: np.ndarray, mask: np.ndarray | None = None
) -> dict[str, float]:
    values = image[mask.astype(bool)] if mask is not None else image.reshape(-1)
    if values.size == 0:
        return {"median": float("nan"), "p01": float("nan"), "p99": float("nan")}
    step = max(1, values.size // 1_000_000)
    sample = np.asarray(values[::step][:1_000_000], dtype=np.float32)
    p01, median, p99 = np.percentile(sample, [1.0, 50.0, 99.0])
    return {"median": float(median), "p01": float(p01), "p99": float(p99)}
