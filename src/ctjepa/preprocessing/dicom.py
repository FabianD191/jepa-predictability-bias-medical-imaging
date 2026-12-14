from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pydicom
import SimpleITK as sitk


def dicom_series_to_nifti(
    paths: Sequence[Path],
    destination: Path,
    geometry_config: dict[str, Any],
) -> dict[str, Any]:
    if len(paths) < 2:
        raise ValueError("DICOM series contains fewer than two files")
    headers: list[tuple[Path, Any]] = []
    for path in paths:
        dataset = pydicom.dcmread(
            str(path),
            stop_before_pixels=True,
            specific_tags=[
                "SeriesInstanceUID",
                "ImagePositionPatient",
                "ImageOrientationPatient",
                "PixelSpacing",
                "Rows",
                "Columns",
                "Manufacturer",
                "ManufacturerModelName",
                "ConvolutionKernel",
                "SeriesDescription",
                "RescaleSlope",
                "RescaleIntercept",
                "PixelPaddingValue",
            ],
        )
        headers.append((path, dataset))
    first = headers[0][1]
    orientation = np.asarray(first.ImageOrientationPatient, dtype=np.float64)
    if orientation.shape != (6,):
        raise ValueError("invalid DICOM ImageOrientationPatient")
    row_direction = orientation[:3]
    column_direction = orientation[3:]
    normal = np.cross(row_direction, column_direction)
    normal_norm = float(np.linalg.norm(normal))
    if normal_norm < 0.999:
        raise ValueError("non-orthonormal DICOM orientation")
    normal /= normal_norm
    reference_position = np.asarray(first.ImagePositionPatient, dtype=np.float64)
    reference_spacing = np.asarray(first.PixelSpacing, dtype=np.float64)
    series_uid = str(first.SeriesInstanceUID)
    positions: list[np.ndarray] = []
    orientation_deviation = 0.0
    pixel_spacing_deviation = 0.0
    for _, header in headers:
        if str(header.SeriesInstanceUID) != series_uid:
            raise ValueError("materialized files contain multiple DICOM series")
        if int(header.Rows) != int(first.Rows) or int(header.Columns) != int(
            first.Columns
        ):
            raise ValueError("DICOM matrix changes within series")
        current_orientation = np.asarray(
            header.ImageOrientationPatient, dtype=np.float64
        )
        orientation_deviation = max(
            orientation_deviation,
            float(np.max(np.abs(current_orientation - orientation))),
        )
        current_spacing = np.asarray(header.PixelSpacing, dtype=np.float64)
        pixel_spacing_deviation = max(
            pixel_spacing_deviation,
            float(np.max(np.abs(current_spacing - reference_spacing))),
        )
        positions.append(np.asarray(header.ImagePositionPatient, dtype=np.float64))
    if orientation_deviation > float(geometry_config["max_orientation_deviation"]):
        raise ValueError(f"DICOM orientation varies by {orientation_deviation:g}")
    if pixel_spacing_deviation > 1e-4:
        raise ValueError(f"DICOM PixelSpacing varies by {pixel_spacing_deviation:g} mm")

    projections = np.asarray(
        [float(np.dot(position - reference_position, normal)) for position in positions]
    )
    order = np.argsort(projections)
    sorted_projections = projections[order]
    differences = np.diff(sorted_projections)
    if np.any(differences <= 1e-4):
        raise ValueError("DICOM series has duplicate or reversed slice positions")
    median_spacing = float(np.median(differences))
    max_relative_deviation = float(
        np.max(np.abs(differences - median_spacing)) / median_spacing
    )
    if max_relative_deviation > float(
        geometry_config["max_spacing_relative_deviation"]
    ):
        raise ValueError(
            f"DICOM slice spacing relative deviation is {max_relative_deviation:.6f}"
        )
    inplane_drift = []
    for position, projection in zip(positions, projections, strict=True):
        displacement = position - reference_position
        residual = displacement - projection * normal
        inplane_drift.append(float(np.linalg.norm(residual)))
    max_drift = max(inplane_drift)
    if max_drift > float(geometry_config["max_inplane_position_drift_mm"]):
        raise ValueError(f"possible gantry tilt/in-plane drift is {max_drift:.4f} mm")

    sorted_paths = [str(headers[index][0]) for index in order]
    reader = sitk.ImageSeriesReader()
    reader.SetFileNames(sorted_paths)
    image = reader.Execute()
    if image.GetDimension() != 3:
        raise ValueError("SimpleITK did not assemble a 3D DICOM volume")
    destination.parent.mkdir(parents=True, exist_ok=True)
    sitk.WriteImage(image, str(destination), True)
    padding = getattr(first, "PixelPaddingValue", None)
    return {
        "dicom_image_count": len(paths),
        "dicom_rows": int(first.Rows),
        "dicom_columns": int(first.Columns),
        "dicom_pixel_spacing_mm": [float(x) for x in reference_spacing],
        "dicom_slice_spacing_median_mm": median_spacing,
        "dicom_spacing_max_relative_deviation": max_relative_deviation,
        "dicom_orientation_max_deviation": orientation_deviation,
        "dicom_inplane_position_drift_max_mm": max_drift,
        "dicom_gantry_tilt_detected": False,
        "dicom_rescale_slope": float(getattr(first, "RescaleSlope", 1.0)),
        "dicom_rescale_intercept": float(getattr(first, "RescaleIntercept", 0.0)),
        "dicom_pixel_padding_value": int(padding) if padding is not None else None,
        "dicom_manufacturer": str(getattr(first, "Manufacturer", "")) or None,
        "dicom_scanner": str(getattr(first, "ManufacturerModelName", "")) or None,
        "dicom_kernel": str(getattr(first, "ConvolutionKernel", "")) or None,
        "dicom_series_description": str(getattr(first, "SeriesDescription", ""))
        or None,
    }
