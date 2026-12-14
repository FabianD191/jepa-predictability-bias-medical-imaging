"""Geometry helpers for hidden-token recovery extraction."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from ctjepa.data.stage3 import Stage3Corpus
from ctjepa.evaluation.token_labels import ORGANS, normalise_source_map

from scripts.exposure_replay import ATLAS_SCHEMA, LOBE_LABELS

TOKEN_MM = 24.0


def _anatomy_masks(
    dataset: str,
    sample_id: str,
    scan: dict[str, Any],
    stage3_root: Path,
    rex_override: dict[str, dict[str, Any]] | None = None,
    rex_names: list[str] | None = None,
) -> tuple[np.ndarray, list[str]]:
    """Organ masks on the stage4 crop grid, one channel per class."""
    shape = tuple(int(value) for value in scan["stage4_crop_shape_zyx"])
    if dataset == "atlas":
        schema = json.loads(ATLAS_SCHEMA.read_text())
        corpus = Stage3Corpus(stage3_root)
        entry = corpus.entries([sample_id], ("seg",))[(sample_id, "seg")]
        segmentation = np.asarray(corpus.read_array(entry), dtype=np.uint8)
        labels = normalise_source_map(segmentation, schema)
        bbox = tuple(int(value) for value in scan["stage4_crop_bbox_zyx_exclusive"])
        selected = tuple(slice(bbox[a], bbox[a + 3]) for a in range(3))
        cropped = np.ascontiguousarray(labels[selected])
        names = list(ORGANS)
    else:
        from ctjepa.evaluation.spatial_foundation import rle_decode_labels

        override = (rex_override or {}).get(sample_id)
        if override is not None:
            # extended thoracic label set from the v2 ReX anatomy cache; values
            # are already 1-based class ids, so no remap is needed
            cropped = rle_decode_labels(
                override["anatomy_crop_rle_starts_i64"],
                override["anatomy_crop_rle_lengths_i64"],
                override["anatomy_crop_rle_values_u8"],
                shape,
            )
            names = list(rex_names or [])
        else:
            cropped = rle_decode_labels(
                scan["anatomy_crop_rle_starts_i64"],
                scan["anatomy_crop_rle_lengths_i64"],
                scan["anatomy_crop_rle_values_u8"],
                shape,
            )
            names = [f"lobe_{label}" for label in LOBE_LABELS]
            remap = np.zeros(256, dtype=np.uint8)
            for position, label in enumerate(LOBE_LABELS, start=1):
                remap[label] = position
            cropped = remap[cropped]
    if cropped.shape != shape:
        raise RuntimeError("anatomy label map does not match the stage4 crop shape")
    stack = np.zeros((len(names), *shape), dtype=np.uint8)
    for index in range(len(names)):
        stack[index] = cropped == (index + 1)
    return stack, names


def _nearest_context_mm(
    coordinates: torch.Tensor, target: torch.Tensor, context: torch.Tensor
) -> torch.Tensor:
    """Token-centre distance in mm from each target token to the nearest context token."""
    if not context.numel():
        return torch.full((target.numel(),), float("nan"), device=coordinates.device)
    distances = torch.cdist(
        coordinates[target].to(torch.float32), coordinates[context].to(torch.float32)
    )
    return distances.min(dim=1).values * TOKEN_MM


REX_ANATOMY_V2 = Path("data/analysis/rex-anatomy")
