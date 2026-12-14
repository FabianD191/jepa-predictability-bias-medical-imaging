"""RAD-ChestCT geometry conversion for an isolated Stage4 evaluation cache.

The publisher arrays are 0.8 mm isotropic int16 HU in slice-row-column order.
Publisher preprocessing sorts DICOM slice positions descending and keeps DICOM
LPS in-plane directions. Consequently all three stored axes are reversed
relative to the project's increasing RAS ZYX convention.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage

SOURCE_SPACING_ZYX = (0.8, 0.8, 0.8)
TARGET_SPACING_ZYX = (1.5, 1.0, 1.0)
TARGET_SPACING_XYZ = tuple(reversed(TARGET_SPACING_ZYX))
BODY_THRESHOLD_HU = -500.0
BODY_CLOSE_RADIUS_MM = 3.0
TABLE_DISCONNECT_EROSION_MM = 6.0
BODY_MARGIN_MM = 10.0

# Buess et al., ALO (MIDL 2026, PMLR 315), Appendix A.2, Table 4:
# https://proceedings.mlr.press/v315/buess26a.html
# Keep the original CT-RATE output order so one already-trained CT-RATE
# classifier can be transferred without refitting.
CT_RATE_EXTERNAL_MAPPING: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "Medical material",
        (
            "pacemaker_or_defib",
            "catheter_or_port",
            "hardware",
            "stent",
            "suture",
            "staple",
            "chest_tube",
            "tracheal_tube",
            "gi_tube",
            "breast_implant",
            "heart_valve_replacement",
            "clip",
        ),
    ),
    ("Arterial wall calcification", ("calcification", "scattered_calc")),
    ("Cardiomegaly", ("cardiomegaly",)),
    ("Pericardial effusion", ("pericardial_effusion",)),
    (
        "Coronary artery wall calcification",
        ("calcification", "scattered_calc"),
    ),
    ("Hiatal hernia", ("hernia",)),
    ("Lymphadenopathy", ("lymphadenopathy",)),
    ("Emphysema", ("emphysema",)),
    ("Atelectasis", ("atelectasis",)),
    ("Lung nodule", ("nodule", "nodulegr1cm", "scattered_nod")),
    ("Lung opacity", ("opacity",)),
    ("Pulmonary fibrotic sequela", ("fibrosis",)),
    ("Pleural effusion", ("pleural_effusion",)),
    ("Mosaic attenuation pattern", ()),
    ("Peribronchial thickening", ("bronchial_wall_thickening",)),
    ("Consolidation", ("consolidation",)),
    ("Bronchiectasis", ("bronchiectasis",)),
    ("Interlobular septal thickening", ("septal_thickening",)),
)

# The 16-target RAD evaluation omits the all-zero mosaic target and combines
# the two targets with identical calcification ground truth. Preserve both
# 18-output and 16-target views explicitly.
CT_RATE_EXTERNAL_16_INDICES = tuple(
    index
    for index, (name, _sources) in enumerate(CT_RATE_EXTERNAL_MAPPING)
    if name
    not in {
        "Coronary artery wall calcification",
        "Mosaic attenuation pattern",
    }
)


LUNG_LOCATIONS = frozenset(
    {
        "left_upper",
        "left_mid",
        "left_lower",
        "right_upper",
        "right_mid",
        "right_lower",
        "right_lung",
        "left_lung",
        "lung",
        "airways",
        "interstitial",
        "subpleural",
        "centrilobular",
    }
)
EXTRAPULMONARY_LOCATIONS = frozenset(
    {
        "thyroid",
        "breast",
        "axilla",
        "chest_wall",
        "rib",
        "spine",
        "bone",
        "diaphragm",
        "abdomen",
        "esophagus",
        "stomach",
        "intestine",
        "liver",
        "gallbladder",
        "kidney",
        "adrenal_gland",
        "spleen",
        "pancreas",
    }
)
CARDIAC_LOCATIONS = frozenset(
    {"heart", "mitral_valve", "aortic_valve", "tricuspid_valve", "pulmonary_valve"}
)
VASCULAR_LOCATIONS = frozenset(
    {"aorta", "svc", "ivc", "pulmonary_artery", "pulmonary_vein"}
)
MEDIASTINAL_LOCATIONS = frozenset({"mediastinum", "hilum"})
AXILLARY_LOCATIONS = frozenset({"axilla"})

# Reconstructed from the 92 public finding names and their reported prevalence.
# The reference repository does not ship its refined JSON or mapping file, so
# this is intentionally named inferred and never represented as publisher truth.


def _abnormality_location_presence(
    row: dict[str, str],
) -> dict[str, dict[str, bool]]:
    present: dict[str, dict[str, bool]] = {}
    for column, raw in row.items():
        if column == "NoteAcc_DEID":
            continue
        try:
            abnormality, location = column.split("*", 1)
        except ValueError:
            raise ValueError(f"invalid RAD-ChestCT label column: {column}") from None
        value = float(raw)
        if value not in (0.0, 1.0):
            raise ValueError(f"non-binary RAD-ChestCT label in {column}: {raw}")
        locations = present.setdefault(abnormality, {})
        locations[location] = locations.get(location, False) or bool(value)
    return present


def _abnormality_presence(row: dict[str, str]) -> dict[str, bool]:
    return {
        abnormality: any(locations.values())
        for abnormality, locations in _abnormality_location_presence(row).items()
    }


def collapse_location_labels(
    row: dict[str, str],
) -> tuple[tuple[str, ...], np.ndarray]:
    """Collapse the publisher's 84 x 52 matrix to 84 abnormalities.

    Abnormality order follows the CSV header's first occurrence. This is the
    only lossless-with-respect-to-presence aggregation published with the
    dataset; paper-specific regional refinements are kept as a separate,
    explicitly versioned protocol.
    """
    present = _abnormality_presence(row)
    names = tuple(present)
    labels = np.asarray([present[name] for name in names], dtype=np.uint8)
    return names, labels


def project_ct_rate_labels(
    row: dict[str, str], *, sixteen_target_view: bool = False
) -> tuple[tuple[str, ...], np.ndarray]:
    """Project publisher labels to the published CT-RATE external taxonomy.

    The default returns the classifier-compatible 18 outputs, including the
    deliberately all-zero mosaic label and both calcification outputs. The
    16-target view follows the paper's reported RAD figures by excluding the
    all-zero target and the duplicate calcification ground-truth target.
    """
    present = _abnormality_presence(row)
    missing = {
        source
        for _target, sources in CT_RATE_EXTERNAL_MAPPING
        for source in sources
        if source not in present
    }
    if missing:
        raise ValueError(
            f"RAD-ChestCT label schema misses mapped labels: {sorted(missing)}"
        )
    names = tuple(target for target, _sources in CT_RATE_EXTERNAL_MAPPING)
    labels = np.asarray(
        [
            any(present[source] for source in sources)
            for _target, sources in CT_RATE_EXTERNAL_MAPPING
        ],
        dtype=np.uint8,
    )
    if sixteen_target_view:
        indices = np.asarray(CT_RATE_EXTERNAL_16_INDICES, dtype=np.int64)
        return tuple(names[index] for index in indices), labels[indices]
    return names, labels


@dataclass(frozen=True)
class PreparedRadChestCT:
    image_zyx: np.ndarray
    body_zyx: np.ndarray
    resampled_full_shape_zyx: tuple[int, int, int]
    crop_bbox_zyx_exclusive: tuple[int, int, int, int, int, int]


def source_to_ras_zyx(source: np.ndarray) -> np.ndarray:
    """Convert publisher superior/posterior/left ordering to RAS ZYX."""
    if source.ndim != 3 or source.dtype != np.int16:
        raise ValueError(
            f"RAD-ChestCT source must be 3-D int16, got {source.dtype}/{source.shape}"
        )
    if source.size == 0 or int(source.min()) < -1000 or int(source.max()) > 1000:
        raise ValueError("RAD-ChestCT HU range is outside the publisher contract")
    return np.ascontiguousarray(source[::-1, ::-1, ::-1])


def _resampled_shape(shape: tuple[int, ...]) -> tuple[int, int, int]:
    return tuple(
        max(1, int(round(size * source / target)))
        for size, source, target in zip(shape, SOURCE_SPACING_ZYX, TARGET_SPACING_ZYX)
    )


def resample_to_stage4_hr(image_zyx: np.ndarray) -> np.ndarray:
    """Resample to 1.0 x 1.0 x 1.5 mm using Stage4's trilinear convention."""
    output_shape = _resampled_shape(image_zyx.shape)
    tensor = torch.from_numpy(np.ascontiguousarray(image_zyx)).to(torch.float32)
    with torch.no_grad():
        output = F.interpolate(
            tensor[None, None],
            size=output_shape,
            mode="trilinear",
            align_corners=False,
        )[0, 0]
    return output.round().clamp_(-1024, 3071).to(torch.int16).numpy()


def _disk(radius_pixels: int) -> np.ndarray:
    y, x = np.ogrid[
        -radius_pixels : radius_pixels + 1,
        -radius_pixels : radius_pixels + 1,
    ]
    return (x * x + y * y) <= radius_pixels * radius_pixels


def make_body_mask(image_zyx: np.ndarray) -> np.ndarray:
    """Apply the canonical Stage3 body-mask parameters on the target grid."""
    mask = image_zyx > BODY_THRESHOLD_HU
    radius = max(
        1,
        int(round(BODY_CLOSE_RADIUS_MM / min(TARGET_SPACING_XYZ[:2]))),
    )
    structure = _disk(radius)
    for z_index in range(mask.shape[0]):
        plane = ndimage.binary_closing(mask[z_index], structure=structure)
        mask[z_index] = ndimage.binary_fill_holes(plane)
    if mask.any():
        erosion_radius = max(
            0,
            int(round(TABLE_DISCONNECT_EROSION_MM / min(TARGET_SPACING_XYZ[:2]))),
        )
        candidate = mask
        if erosion_radius:
            erosion_structure = _disk(erosion_radius)
            core = np.zeros_like(mask)
            for z_index in range(mask.shape[0]):
                core[z_index] = ndimage.binary_erosion(
                    mask[z_index], structure=erosion_structure
                )
            if core.any():
                candidate = core
        labels, count = ndimage.label(
            candidate, structure=ndimage.generate_binary_structure(3, 1)
        )
        if count:
            sizes = np.bincount(labels.reshape(-1))
            sizes[0] = 0
            largest = labels == int(sizes.argmax())
            if erosion_radius and candidate is not mask:
                restored = np.zeros_like(mask)
                for z_index in range(mask.shape[0]):
                    restored[z_index] = ndimage.binary_dilation(
                        largest[z_index], structure=erosion_structure
                    )
                    restored[z_index] = ndimage.binary_fill_holes(restored[z_index])
                mask = restored & mask
            else:
                mask = largest
    result = np.asarray(mask, dtype=np.uint8)
    if not result.any():
        raise ValueError("RAD-ChestCT body mask is empty")
    return result


def body_bbox_zyx(mask: np.ndarray) -> tuple[int, int, int, int, int, int]:
    occupied = np.argwhere(mask != 0)
    if occupied.size == 0:
        raise ValueError("cannot bound an empty body mask")
    starts = occupied.min(axis=0)
    stops = occupied.max(axis=0) + 1
    return tuple(int(value) for value in np.concatenate((starts, stops)))


def crop_to_body_margin(
    image_zyx: np.ndarray, body_zyx: np.ndarray
) -> tuple[np.ndarray, np.ndarray, tuple[int, int, int, int, int, int]]:
    bbox = body_bbox_zyx(body_zyx)
    margin = np.asarray(
        [math.ceil(BODY_MARGIN_MM / spacing) for spacing in TARGET_SPACING_ZYX]
    )
    starts = np.maximum(np.asarray(bbox[:3]) - margin, 0)
    stops = np.minimum(np.asarray(bbox[3:]) + margin, image_zyx.shape)
    slices = tuple(slice(int(start), int(stop)) for start, stop in zip(starts, stops))
    crop_bbox = tuple(int(value) for value in np.concatenate((starts, stops)))
    image = np.ascontiguousarray(image_zyx[slices])
    body = np.ascontiguousarray(body_zyx[slices])
    if image.shape != body.shape or not body.any():
        raise RuntimeError("RAD-ChestCT crop/body geometry is invalid")
    return image, body, crop_bbox


def prepare_stage4_hr(source: np.ndarray) -> PreparedRadChestCT:
    canonical = source_to_ras_zyx(source)
    resampled = resample_to_stage4_hr(canonical)
    body = make_body_mask(resampled)
    full_shape = tuple(int(value) for value in resampled.shape)
    image, cropped_body, crop_bbox = crop_to_body_margin(resampled, body)
    return PreparedRadChestCT(
        image_zyx=image,
        body_zyx=cropped_body,
        resampled_full_shape_zyx=full_shape,
        crop_bbox_zyx_exclusive=crop_bbox,
    )
