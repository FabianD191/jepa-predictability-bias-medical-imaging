"""Physical-coordinate token-to-organ assignment for dense Stage C analyses."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F

ORGANS = (
    "liver",
    "spleen",
    "kidney_left",
    "kidney_right",
    "pancreas",
    "stomach",
    "aorta",
    "lung_left",
    "lung_right",
    "adrenal_gland_left",
    "adrenal_gland_right",
    "colon",
    "duodenum",
    "esophagus",
    "bladder",
)
ALIASES = {
    "bladder": {"bladder", "urinary_bladder"},
    "lung_left": {"lung_left", "lung_upper_lobe_left", "lung_lower_lobe_left"},
    "lung_right": {
        "lung_right",
        "lung_upper_lobe_right",
        "lung_middle_lobe_right",
        "lung_lower_lobe_right",
    },
}


def normalise_source_map(
    array: np.ndarray, schema: Mapping[str, Any], organs: Sequence[str] = ORGANS
) -> np.ndarray:
    """Convert supported dense/bitpacked annotations to common 1-based organ IDs."""
    representation = schema["representation"]
    shape = array.shape[-3:]
    output = np.zeros(shape, dtype=np.uint8)
    if representation == "dense_multilabel":
        labels = {int(key): str(value) for key, value in schema["labels"].items()}
        for class_id, organ in enumerate(organs, 1):
            ids = [
                source
                for source, name in labels.items()
                if name in ALIASES.get(organ, {organ})
            ]
            if ids:
                output[np.isin(array, ids)] = class_id
    elif representation == "bitpacked_multilabel":
        structures = {
            str(value["name"]): int(value["bit_index"])
            for value in schema["structures"]
        }
        for class_id, organ in enumerate(organs, 1):
            mask = np.zeros(shape, dtype=bool)
            for name in ALIASES.get(organ, {organ}):
                if name in structures:
                    bit = structures[name]
                    mask |= (array[bit // 8] & (1 << (bit % 8))) != 0
            output[(output == 0) & mask] = class_id
    else:
        raise ValueError(f"unsupported annotation representation {representation}")
    return output


def resample_label_map(
    labels: np.ndarray,
    source_spacing_xyz: Sequence[float],
    target_spacing_xyz: Sequence[float],
) -> np.ndarray:
    source = np.asarray(source_spacing_xyz, dtype=np.float64)
    target = np.asarray(target_spacing_xyz, dtype=np.float64)
    if (
        labels.ndim != 3
        or source.shape != (3,)
        or target.shape != (3,)
        or np.any(source <= 0)
        or np.any(target <= 0)
    ):
        raise ValueError("invalid label geometry")
    shape = tuple(
        max(1, int(round(n * s / t)))
        for n, s, t in zip(labels.shape, source[::-1], target[::-1])
    )
    tensor = torch.from_numpy(np.ascontiguousarray(labels))[None, None].to(
        torch.float32
    )
    with torch.no_grad():
        result = (
            F.interpolate(tensor, size=shape, mode="nearest")[0, 0]
            .to(torch.uint8)
            .numpy()
        )
    return result


def token_class_counts(
    labels_zyx: np.ndarray,
    spacing_xyz: Sequence[float],
    coords_mm: np.ndarray,
    token_extent_mm: Sequence[float],
    *,
    classes: int = len(ORGANS),
) -> np.ndarray:
    """Voxel counts per class per token, shape ``(tokens, classes + 1)``.

    Column zero is background. Token cells are inferred only from ``coords_mm``
    and ``token_extent_mm`` in the common physical coordinate frame -- no patch
    index or model voxel size is used, so this is valid at any token size.
    """
    labels = np.asarray(labels_zyx)
    spacing = np.asarray(spacing_xyz, dtype=np.float64)
    coords = np.asarray(coords_mm, dtype=np.float64)
    extent = np.asarray(token_extent_mm, dtype=np.float64)
    if (
        labels.ndim != 3
        or coords.ndim != 2
        or coords.shape[1] != 3
        or coords.shape[0] == 0
    ):
        raise ValueError("invalid label/token arrays")
    if (
        spacing.shape != (3,)
        or extent.shape != (3,)
        or np.any(spacing <= 0)
        or np.any(extent <= 0)
    ):
        raise ValueError("invalid physical spacing/extent")
    if labels.min(initial=0) < 0 or labels.max(initial=0) > classes:
        raise ValueError("label IDs exceed configured classes")
    origin = np.min(coords - extent / 2, axis=0)
    token_cells = np.rint((coords - origin) / extent - 0.5).astype(np.int64)
    if not np.allclose(
        origin + (token_cells + 0.5) * extent, coords, atol=2e-4, rtol=0
    ):
        raise ValueError("token coordinates do not form one regular physical grid")
    minimum = token_cells.min(axis=0)
    maximum = token_cells.max(axis=0)
    dims = maximum - minimum + 1
    keys = (
        ((token_cells[:, 0] - minimum[0]) * dims[1] + (token_cells[:, 1] - minimum[1]))
        * dims[2]
        + token_cells[:, 2]
        - minimum[2]
    )
    if len(np.unique(keys)) != len(keys):
        raise ValueError("duplicate physical token boxes")
    lookup = np.full(int(np.prod(dims)), -1, dtype=np.int64)
    lookup[keys] = np.arange(len(coords))
    foreground = np.argwhere(labels > 0)
    if not len(foreground):
        # Still (tokens, classes + 1): a scan with nothing annotated must have
        # the same shape as one that does, or every consumer needs a special case.
        return np.zeros((len(coords), classes + 1), dtype=np.int64)
    points = (foreground[:, ::-1].astype(np.float64) + 0.5) * spacing
    cells = np.floor((points - origin) / extent + 1e-10).astype(np.int64)
    inside = np.all((cells >= minimum) & (cells <= maximum), axis=1)
    cells = cells[inside]
    foreground = foreground[inside]
    point_keys = (
        ((cells[:, 0] - minimum[0]) * dims[1] + (cells[:, 1] - minimum[1])) * dims[2]
        + cells[:, 2]
        - minimum[2]
    )
    token_ids = lookup[point_keys]
    represented = token_ids >= 0
    token_ids = token_ids[represented]
    source_labels = labels[tuple(foreground[represented].T)].astype(np.int64)
    return np.bincount(
        token_ids * (classes + 1) + source_labels, minlength=len(coords) * (classes + 1)
    ).reshape(len(coords), classes + 1)


def assign_token_majority(
    labels_zyx: np.ndarray,
    spacing_xyz: Sequence[float],
    coords_mm: np.ndarray,
    token_extent_mm: Sequence[float],
    *,
    classes: int = len(ORGANS),
) -> np.ndarray:
    """The class occupying most of each token, or 0 where none does."""
    counts = token_class_counts(
        labels_zyx, spacing_xyz, coords_mm, token_extent_mm, classes=classes
    )
    if not counts.any():
        return np.zeros(counts.shape[0], dtype=np.uint8)
    organ_counts = counts[:, 1:]
    maximum_count = organ_counts.max(axis=1)
    majority = organ_counts.argmax(axis=1).astype(np.uint8) + 1
    return np.where(maximum_count > 0, majority, 0).astype(np.uint8)


def assign_token_fractions(
    labels_zyx: np.ndarray,
    spacing_xyz: Sequence[float],
    coords_mm: np.ndarray,
    token_extent_mm: Sequence[float],
    *,
    classes: int = len(ORGANS),
) -> np.ndarray:
    """What fraction of each token each class fills, shape ``(tokens, classes)``.

    Majority assignment answers "which class owns this token" and throws away
    *how much* of it the class fills -- a 6 mm lesion and a 24 mm one inside the
    same token are indistinguishable afterwards, though one occupies 1.6 per cent
    of it and the other all of it. Since that occupancy is precisely what should
    predict whether a lesion is findable, it is kept rather than reduced away.
    Majority also keeps only one class per token; fractions keep every class.
    """
    counts = token_class_counts(
        labels_zyx, spacing_xyz, coords_mm, token_extent_mm, classes=classes
    )
    spacing = np.asarray(spacing_xyz, dtype=np.float64)
    extent = np.asarray(token_extent_mm, dtype=np.float64)
    voxels_per_token = float(np.prod(extent / spacing))
    if voxels_per_token <= 0:
        raise ValueError("token extent must exceed the voxel spacing")
    return (counts[:, 1:] / voxels_per_token).astype(np.float32)


def organ_centroids_mm(
    labels_zyx: np.ndarray, spacing_xyz: Sequence[float], *, classes: int = len(ORGANS)
) -> tuple[np.ndarray, np.ndarray]:
    labels = np.asarray(labels_zyx)
    spacing = np.asarray(spacing_xyz, dtype=np.float64)
    centroids = np.full((classes, 3), np.nan, dtype=np.float32)
    counts = np.zeros(classes, dtype=np.int64)
    for class_id in range(1, classes + 1):
        indices = np.argwhere(labels == class_id)
        counts[class_id - 1] = len(indices)
        if len(indices):
            centroids[class_id - 1] = (
                (indices[:, ::-1].mean(axis=0) + 0.5) * spacing
            ).astype(np.float32)
    return centroids, counts
