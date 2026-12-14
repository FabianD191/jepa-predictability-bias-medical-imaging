from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

import nibabel as nib
import numpy as np


def load_structure_names(schema_path: Path) -> list[str]:
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    structures = schema.get("structures")
    if not isinstance(structures, list) or not structures:
        raise ValueError(f"annotation schema has no structures: {schema_path}")
    names = [str(item["name"]) for item in structures]
    bits = [int(item["bit_index"]) for item in structures]
    if bits != list(range(len(bits))) or len(names) != len(set(names)):
        raise ValueError(
            f"annotation schema bits/names are not canonical: {schema_path}"
        )
    return names


def pack_binary_masks(
    masks: Iterable[tuple[str, Path]],
    structure_names: list[str],
    destination: Path,
    reference_path: Path | None = None,
    allow_same_shape_header_override: bool = False,
) -> dict[str, list[str]]:
    by_name = dict(masks)
    extra = sorted(set(by_name) - set(structure_names))
    if extra:
        raise ValueError(f"mask vocabulary has unexpected structures: {extra}")
    available = {name: path for name, path in by_name.items() if path.is_file()}
    if reference_path is None and not available:
        raise ValueError("cannot pack masks without a reference image or any mask")
    reference = nib.load(str(reference_path or next(iter(available.values()))))
    if len(reference.shape) != 3:
        raise ValueError("binary annotation mask is not 3D")
    affine = np.asarray(reference.affine, dtype=np.float64)
    byte_count = (len(structure_names) + 7) // 8
    packed = np.zeros((*reference.shape, byte_count), dtype=np.uint8)
    reoriented_names: list[str] = []
    header_override_names: list[str] = []
    for bit_index, name in enumerate(structure_names):
        path = available.get(name)
        if path is None:
            continue
        image = nib.load(str(path))
        data = np.asanyarray(image.dataobj)
        if not np.all(np.isfinite(data)):
            raise ValueError(f"structure mask contains non-finite values: {name}")
        if image.shape != reference.shape or not np.allclose(
            image.affine, affine, atol=1e-4, rtol=1e-5
        ):
            transform = nib.orientations.ornt_transform(
                nib.orientations.io_orientation(image.affine),
                nib.orientations.io_orientation(affine),
            )
            reoriented = nib.orientations.apply_orientation(data, transform)
            reoriented_affine = image.affine @ nib.orientations.inv_ornt_aff(
                transform, image.shape
            )
            if reoriented.shape == reference.shape and np.allclose(
                reoriented_affine, affine, atol=1e-4, rtol=1e-5
            ):
                data = reoriented
                reoriented_names.append(name)
            elif allow_same_shape_header_override and image.shape == reference.shape:
                header_override_names.append(name)
            else:
                raise ValueError(
                    f"structure mask physical grid differs from reference: {name}"
                )
        binary = data != 0
        packed[..., bit_index // 8] |= binary.astype(np.uint8) << (bit_index % 8)
    destination.parent.mkdir(parents=True, exist_ok=True)
    nib.save(nib.Nifti1Image(packed, affine), str(destination))
    return {
        "annotation_missing_structure_names": sorted(
            set(structure_names) - set(available)
        ),
        "annotation_reoriented_structure_names": reoriented_names,
        "annotation_same_shape_header_override_structure_names": header_override_names,
    }


def bitpacked_stats(annotation_bzyx: np.ndarray) -> dict[str, float | int]:
    if annotation_bzyx.ndim != 4 or annotation_bzyx.dtype != np.uint8:
        raise ValueError("expected uint8 bit-packed annotation in bzyx order")
    lookup = np.asarray(
        [int(value).bit_count() for value in range(256)], dtype=np.uint8
    )
    memberships = lookup[annotation_bzyx].sum(axis=0, dtype=np.uint16)
    occupied = memberships > 0
    occupied_count = int(occupied.sum())
    return {
        "annotation_occupied_voxels": occupied_count,
        "annotation_occupied_fraction": float(occupied.mean()),
        "annotation_overlap_voxels": int((memberships > 1).sum()),
        "annotation_overlap_fraction_of_occupied": (
            float((memberships > 1).sum() / occupied_count) if occupied_count else 0.0
        ),
        "annotation_max_memberships_per_voxel": int(memberships.max(initial=0)),
    }
