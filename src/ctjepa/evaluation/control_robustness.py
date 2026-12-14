"""Deterministic multi-control selection for E3/E4 robustness analyses.

This module does not change the frozen Phase-2 matcher.  It starts from the
same ranked exact translations, verifies the already-used legacy control, and
selects exchangeably labelled alternatives from a geometry-caliper pool.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Sequence

import numpy as np

from ctjepa.evaluation.e2_spatial import TokenTranslation, shift_mask, touches_boundary

CONTROL_NAMESPACE = "ctjepa-e34-control-robustness-v1"
DEFAULT_CONTROL_COUNT = 4
DEFAULT_MATCHING_CALIPER = 2.0


@dataclass(frozen=True)
class SelectedControl:
    """One verified control and the exact translated voxel mask it denotes."""

    control_index: int
    control_label: str
    translation: TokenTranslation
    mask_zyx: np.ndarray


@dataclass(frozen=True)
class ControlSelection:
    """Selection result with attrition information needed by the audit."""

    controls: tuple[SelectedControl, ...]
    valid_candidate_count: int
    caliper_candidate_count: int
    nonoverlap_candidate_count: int
    legacy_rank: int


def _shift_key(translation: TokenTranslation) -> tuple[int, int, int]:
    return tuple(int(value) for value in translation.grid_shift_zyx)


def _hash_key(entity_id: str, translation: TokenTranslation) -> bytes:
    shift = ",".join(str(value) for value in _shift_key(translation))
    return hashlib.sha256(
        f"{CONTROL_NAMESPACE}\0{entity_id}\0{shift}".encode()
    ).digest()


def select_exact_controls(
    *,
    entity_id: str,
    positive_mask_zyx: np.ndarray,
    support_mask_zyx: np.ndarray,
    excluded_mask_zyx: np.ndarray,
    translations: Sequence[TokenTranslation],
    legacy_grid_shift_zyx: Sequence[int],
    control_count: int = DEFAULT_CONTROL_COUNT,
    matching_caliper: float = DEFAULT_MATCHING_CALIPER,
    require_pairwise_nonoverlap: bool = True,
) -> ControlSelection:
    """Return the legacy control plus deterministic near-equivalent controls.

    Every candidate must preserve voxel count and boundary-touch status, lie
    completely inside the requested organ/lobe support, and avoid every
    released pathology mask.  Alternatives must have a matching score no more
    than ``matching_caliper`` above the legacy score.  They are ordered by a
    stable hash rather than geometry rank, making the alternative labels
    exchangeable with respect to position and boundary distance.  By default,
    selected control masks may not overlap one another.
    """

    positive = np.asarray(positive_mask_zyx, dtype=bool)
    support = np.asarray(support_mask_zyx, dtype=bool)
    excluded = np.asarray(excluded_mask_zyx, dtype=bool)
    if (
        positive.ndim != 3
        or support.shape != positive.shape
        or excluded.shape != positive.shape
    ):
        raise ValueError(
            "positive, support, and excluded masks must be aligned 3-D arrays"
        )
    if not np.any(positive):
        raise ValueError("the pathology mask must be nonempty")
    if control_count < 2:
        raise ValueError("multi-control selection requires at least two controls")
    if matching_caliper < 0:
        raise ValueError("matching_caliper must be nonnegative")

    valid: list[tuple[int, TokenTranslation, np.ndarray]] = []
    for rank, translation in enumerate(translations):
        proposed = shift_mask(positive, translation.voxel_shift_zyx)
        if int(proposed.sum()) != int(positive.sum()):
            continue
        if touches_boundary(proposed) != touches_boundary(positive):
            continue
        if bool(np.any(excluded & proposed)) or not bool(np.all(support[proposed])):
            continue
        valid.append((rank, translation, proposed))

    legacy_key = tuple(int(value) for value in legacy_grid_shift_zyx)
    legacy = next((item for item in valid if _shift_key(item[1]) == legacy_key), None)
    if legacy is None:
        raise RuntimeError(
            f"{entity_id}: frozen legacy control is not a valid candidate"
        )
    legacy_rank, legacy_translation, legacy_mask = legacy
    threshold = float(legacy_translation.matching_distance) + float(matching_caliper)
    caliper = [
        item
        for item in valid
        if _shift_key(item[1]) != legacy_key
        and float(item[1].matching_distance) <= threshold + 1e-12
    ]
    caliper.sort(key=lambda item: _hash_key(entity_id, item[1]))

    controls = [SelectedControl(0, "legacy_nearest", legacy_translation, legacy_mask)]
    nonoverlap_count = 0
    for _, translation, mask in caliper:
        if require_pairwise_nonoverlap and any(
            bool(np.any(mask & selected.mask_zyx)) for selected in controls
        ):
            continue
        nonoverlap_count += 1
        controls.append(
            SelectedControl(
                len(controls), f"alternative_{len(controls)}", translation, mask
            )
        )
        if len(controls) == control_count:
            break

    return ControlSelection(
        controls=tuple(controls),
        valid_candidate_count=len(valid),
        caliper_candidate_count=len(caliper),
        nonoverlap_candidate_count=nonoverlap_count,
        legacy_rank=int(legacy_rank),
    )
