"""Shared Phase-2 E2 region matching, controls, and grouped inference.

The functions here deliberately operate on the frozen Phase-1 spatial tables
and complete-volume embedding packs.  They do not run the JEPA masking path and
must therefore only be interpreted as representation-accessibility analyses.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pyarrow.parquet as pq

from ctjepa.evaluation.metrics import MetricSpec, bootstrap_metrics

PHASE2_SEED = 20260822
RAW_WINDOWS_HU = (
    ("lung", -1350.0, 150.0),
    ("soft_tissue", -160.0, 240.0),
    ("wide", -500.0, 1300.0),
)
RAW_FEATURE_NAMES = (
    "hu_mean",
    "hu_std",
    "hu_q10",
    "hu_q25",
    "hu_median",
    "hu_q75",
    "hu_q90",
    "hu_iqr",
    "gradient_mean_hu_per_mm",
    "gradient_std_hu_per_mm",
    "gradient_q90_hu_per_mm",
    "neighbor_difference_mean_hu",
    "neighbor_difference_std_hu",
    *(
        f"{window}_{stat}"
        for window, _, _ in RAW_WINDOWS_HU
        for stat in ("mean", "std", "q10", "median", "q90")
    ),
)


def load_spatial_rows(
    manifest_path: Path | str,
    table: str,
    *,
    columns: Sequence[str] | None = None,
) -> list[dict[str, Any]]:
    """Load finalized parts in manifest order without assuming schema order.

    Some Phase-1 parts contain the same named columns in a different physical
    order.  Extending Python rows part-by-part is intentional: strict Arrow
    concatenation rejects those harmless ordering differences.
    """

    manifest = json.loads(Path(manifest_path).read_text())
    records = manifest.get("files", {}).get(table)
    if not records:
        raise KeyError(f"{manifest_path}: no finalized {table!r} table")
    rows: list[dict[str, Any]] = []
    for record in records:
        rows.extend(pq.read_table(record["path"], columns=columns).to_pylist())
    expected = manifest.get(table)
    if expected is not None and len(rows) != int(expected):
        raise RuntimeError(
            f"{manifest_path}: loaded {len(rows)} {table} rows, expected {expected}"
        )
    return rows


def decode_i32(payload: bytes | memoryview) -> np.ndarray:
    return np.frombuffer(payload, dtype="<i4").astype(np.int64, copy=True)


def decode_f32(payload: bytes | memoryview) -> np.ndarray:
    return np.frombuffer(payload, dtype="<f4").astype(np.float64, copy=True)


def decode_grid_i32(payload: bytes | memoryview) -> np.ndarray:
    return np.frombuffer(payload, dtype="<i4").astype(np.int64, copy=True)


def _finite(value: Any, default: float = 0.0) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return default
    return result if np.isfinite(result) else default


def raw_region_features(
    image_zyx: np.ndarray,
    mask_zyx: np.ndarray,
    *,
    spacing_zyx: Sequence[float] = (1.5, 1.0, 1.0),
) -> np.ndarray:
    """Return the prespecified low-capacity local intensity/texture summary.

    The summary has no learned convolutional parameters.  It contains HU
    distribution statistics, three clipped CT-window summaries, physical
    gradient magnitude, and adjacent-voxel HU differences.  The regularized
    linear probe is fitted later inside exactly the same outer folds as the
    encoder probe.
    """

    image = np.asarray(image_zyx, dtype=np.float32)
    mask = np.asarray(mask_zyx, dtype=bool)
    if image.ndim != 3 or image.shape != mask.shape or not np.any(mask):
        raise ValueError("raw region needs a nonempty 3-D mask aligned to the CT")
    values = image[mask].astype(np.float64)
    q10, q25, median, q75, q90 = np.percentile(values, (10, 25, 50, 75, 90))
    features = [
        float(values.mean()),
        float(values.std()),
        float(q10),
        float(q25),
        float(median),
        float(q75),
        float(q90),
        float(q75 - q25),
    ]

    occupied = np.argwhere(mask)
    starts = np.maximum(0, occupied.min(axis=0) - 1)
    stops = np.minimum(np.asarray(mask.shape), occupied.max(axis=0) + 2)
    slices = tuple(slice(int(lo), int(hi)) for lo, hi in zip(starts, stops))
    local_image = image[slices]
    local_mask = mask[slices]
    gradients = np.gradient(local_image, *[float(v) for v in spacing_zyx])
    magnitude = np.sqrt(sum(np.square(value, dtype=np.float32) for value in gradients))
    gradient_values = magnitude[local_mask].astype(np.float64)
    features.extend(
        (
            float(gradient_values.mean()),
            float(gradient_values.std()),
            float(np.percentile(gradient_values, 90)),
        )
    )

    differences = []
    for axis in range(3):
        first = [slice(None)] * 3
        second = [slice(None)] * 3
        first[axis] = slice(1, None)
        second[axis] = slice(None, -1)
        eligible = local_mask[tuple(first)] & local_mask[tuple(second)]
        if np.any(eligible):
            delta = np.abs(local_image[tuple(first)] - local_image[tuple(second)])[
                eligible
            ]
            differences.append(delta.astype(np.float64))
    local_differences = (
        np.concatenate(differences) if differences else np.zeros(1, dtype=np.float64)
    )
    features.extend((float(local_differences.mean()), float(local_differences.std())))

    for _, low, high in RAW_WINDOWS_HU:
        windowed = np.clip(values, low, high)
        windowed = (windowed - low) / (high - low)
        features.extend(
            (
                float(windowed.mean()),
                float(windowed.std()),
                float(np.percentile(windowed, 10)),
                float(np.percentile(windowed, 50)),
                float(np.percentile(windowed, 90)),
            )
        )
    result = np.asarray(features, dtype=np.float32)
    if result.shape != (len(RAW_FEATURE_NAMES),) or not np.isfinite(result).all():
        raise RuntimeError("raw feature contract produced an invalid vector")
    return result


def shift_mask(mask_zyx: np.ndarray, shift_zyx: Sequence[int]) -> np.ndarray:
    """Translate a mask without wraparound, preserving its exact voxel shape."""

    source = np.asarray(mask_zyx, dtype=bool)
    shift = np.asarray(shift_zyx, dtype=np.int64)
    if source.ndim != 3 or shift.shape != (3,):
        raise ValueError("shift_mask expects a 3-D mask and a three-vector")
    result = np.zeros_like(source)
    source_slices = []
    target_slices = []
    for extent, delta in zip(source.shape, shift):
        if abs(int(delta)) >= int(extent):
            return result
        if delta >= 0:
            source_slices.append(slice(0, extent - int(delta)))
            target_slices.append(slice(int(delta), extent))
        else:
            source_slices.append(slice(-int(delta), extent))
            target_slices.append(slice(0, extent + int(delta)))
    result[tuple(target_slices)] = source[tuple(source_slices)]
    return result


def touches_boundary(mask_zyx: np.ndarray) -> bool:
    mask = np.asarray(mask_zyx, dtype=bool)
    if not np.any(mask):
        return False
    return bool(
        mask[0].any()
        or mask[-1].any()
        or mask[:, 0].any()
        or mask[:, -1].any()
        or mask[:, :, 0].any()
        or mask[:, :, -1].any()
    )


@dataclass(frozen=True)
class TokenTranslation:
    positive_token_rows: np.ndarray
    negative_token_rows: np.ndarray
    fill_weights: np.ndarray
    grid_shift_zyx: np.ndarray
    voxel_shift_zyx: np.ndarray
    position_distance_mm: float
    boundary_distance_difference_mm: float
    matching_distance: float


def token_translation_candidates(
    entity: Mapping[str, Any],
    scan: Mapping[str, Any],
    candidate_rows: Sequence[Mapping[str, Any]],
    *,
    patch_size_zyx: Sequence[int] = (16, 24, 24),
    maximum: int = 256,
) -> list[TokenTranslation]:
    """Translate an entity's exact token footprint onto eligible normal tokens.

    Every returned candidate has identical token count, token-grid shape,
    compactness, and sub-token fill-weight template.  Candidates are ranked by
    physical centroid and parent-boundary distance; the caller can additionally
    require exact voxel-shape containment in healthy anatomy.
    """

    positive_rows = decode_i32(entity["token_row_ids_i32"])
    fills = decode_f32(entity["token_fill_f32"])
    kept = decode_grid_i32(scan["token_kept_flat_indices_i32"])
    grid_shape = tuple(int(v) for v in scan["token_grid_shape_zyx"])
    if not len(positive_rows) or len(positive_rows) != len(fills):
        return []
    positive_flat = kept[positive_rows]
    positive_cells = np.column_stack(np.unravel_index(positive_flat, grid_shape))
    reference_index = int(np.lexsort(positive_cells[:, ::-1].T)[0])
    reference = positive_cells[reference_index]
    offsets = positive_cells - reference
    target_centroid = np.asarray(entity["centroid_xyz_mm"], dtype=np.float64)
    target_boundary = _finite(
        entity.get(
            "signed_centroid_to_parent_boundary_mm",
            entity.get("signed_centroid_to_dominant_lobe_boundary_mm"),
        )
    )
    token_extent_xyz = np.asarray(scan["token_extent_mm_xyz"], dtype=np.float64)
    candidate_by_flat = {
        int(row["token_grid_flat_index"]): row for row in candidate_rows
    }
    result = []
    for anchor_flat, anchor_row in candidate_by_flat.items():
        anchor = np.asarray(np.unravel_index(anchor_flat, grid_shape), dtype=np.int64)
        destination = anchor + offsets
        if np.any(destination < 0) or np.any(destination >= np.asarray(grid_shape)):
            continue
        destination_flat = np.ravel_multi_index(destination.T, grid_shape)
        if len(set(int(v) for v in destination_flat)) != len(destination_flat):
            continue
        try:
            rows = [candidate_by_flat[int(value)] for value in destination_flat]
        except KeyError:
            continue
        negative_token_rows = np.asarray(
            [row["token_row_id"] for row in rows], dtype=np.int64
        )
        coordinates = np.asarray(
            [row["token_coord_xyz_mm"] for row in rows], dtype=np.float64
        )
        centroid = np.average(coordinates, axis=0, weights=np.maximum(fills, 1e-8))
        position_distance = float(np.linalg.norm(centroid - target_centroid))
        boundaries = np.asarray(
            [
                _finite(row.get("signed_token_center_to_parent_boundary_mm"))
                for row in rows
            ]
        )
        boundary_difference = abs(
            float(np.average(boundaries, weights=fills)) - target_boundary
        )
        grid_shift = anchor - reference
        result.append(
            TokenTranslation(
                positive_token_rows=positive_rows,
                negative_token_rows=negative_token_rows,
                fill_weights=fills,
                grid_shift_zyx=grid_shift,
                voxel_shift_zyx=grid_shift * np.asarray(patch_size_zyx, dtype=np.int64),
                position_distance_mm=position_distance,
                boundary_distance_difference_mm=boundary_difference,
                matching_distance=(
                    position_distance / max(1.0, float(np.mean(token_extent_xyz)))
                    + boundary_difference / max(1.0, float(np.mean(token_extent_xyz)))
                    - 0.05 * _finite(anchor_row.get("parent_organ_fill"), 1.0)
                ),
            )
        )
    result.sort(
        key=lambda value: (
            value.matching_distance,
            tuple(int(v) for v in value.negative_token_rows),
        )
    )
    return result[:maximum]


def weighted_region_embedding(
    tokens: np.ndarray,
    token_rows: Sequence[int],
    fill_weights: Sequence[float],
) -> np.ndarray:
    rows = np.asarray(token_rows, dtype=np.int64)
    weights = np.asarray(fill_weights, dtype=np.float64)
    if rows.ndim != 1 or weights.shape != rows.shape or not len(rows):
        raise ValueError("region aggregation needs aligned token rows and weights")
    values = np.asarray(tokens[rows], dtype=np.float32)
    weights = np.maximum(weights, 1e-8)
    return np.average(values, axis=0, weights=weights).astype(np.float32)


def stable_fold(value: str, folds: int, *, salt: str) -> int:
    digest = hashlib.sha256(f"{salt}\0{value}".encode()).digest()
    return int.from_bytes(digest[:8], "little") % folds


def _average_precision_macro(
    labels: np.ndarray, probabilities: np.ndarray, classes: np.ndarray
) -> float:
    from sklearn.metrics import average_precision_score

    values = []
    for index, category in enumerate(classes):
        binary = labels == category
        if np.unique(binary).size == 2:
            values.append(
                float(average_precision_score(binary, probabilities[:, index]))
            )
    return float(np.mean(values)) if values else float("-inf")


def _fit_classifier(
    features: np.ndarray,
    labels: np.ndarray,
    *,
    c_value: float,
    seed: int,
    max_iterations: int,
):
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    classes = np.unique(labels)
    solver = "liblinear" if len(classes) == 2 else "lbfgs"
    model = Pipeline(
        (
            ("imputer", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
            (
                "logistic",
                LogisticRegression(
                    C=float(c_value),
                    class_weight="balanced",
                    max_iter=max_iterations,
                    random_state=seed,
                    solver=solver,
                ),
            ),
        )
    )
    model.fit(features, labels)
    estimator = model.named_steps["logistic"]
    if int(np.max(estimator.n_iter_)) >= max_iterations:
        raise RuntimeError("regularized logistic model reached its iteration limit")
    return model


def _select_c(
    features: np.ndarray,
    labels: np.ndarray,
    groups: np.ndarray,
    *,
    candidates: Sequence[float],
    seed: int,
    max_iterations: int,
) -> tuple[float, dict[str, float]]:
    from sklearn.model_selection import StratifiedGroupKFold

    unique_groups = np.unique(groups)
    splits = min(3, len(unique_groups))
    if splits < 2:
        return float(candidates[0]), {str(candidates[0]): float("nan")}
    splitter = StratifiedGroupKFold(n_splits=splits, shuffle=True, random_state=seed)
    scores: dict[str, float] = {}
    classes = np.unique(labels)
    for c_value in candidates:
        local = []
        for inner_train, inner_valid in splitter.split(features, labels, groups):
            if len(np.unique(labels[inner_train])) != len(classes):
                continue
            model = _fit_classifier(
                features[inner_train],
                labels[inner_train],
                c_value=float(c_value),
                seed=seed,
                max_iterations=max_iterations,
            )
            probabilities = model.predict_proba(features[inner_valid])
            model_classes = model.named_steps["logistic"].classes_
            if len(classes) == 2:
                positive = classes[-1]
                column = int(np.flatnonzero(model_classes == positive)[0])
                from sklearn.metrics import average_precision_score

                if np.unique(labels[inner_valid] == positive).size == 2:
                    local.append(
                        float(
                            average_precision_score(
                                labels[inner_valid] == positive,
                                probabilities[:, column],
                            )
                        )
                    )
            else:
                ordered = np.column_stack(
                    [
                        probabilities[:, int(np.flatnonzero(model_classes == c)[0])]
                        for c in classes
                    ]
                )
                value = _average_precision_macro(labels[inner_valid], ordered, classes)
                if np.isfinite(value):
                    local.append(value)
        scores[str(c_value)] = float(np.mean(local)) if local else float("-inf")
    selected = max(
        (float(value) for value in candidates),
        key=lambda value: (scores[str(value)], -abs(np.log10(value))),
    )
    return selected, scores


def grouped_oof_logistic(
    features: np.ndarray,
    labels: Sequence[Any],
    groups: Sequence[str],
    outer_folds: Sequence[int],
    *,
    c_grid: Sequence[float] = (0.1, 1.0, 10.0),
    seed: int = PHASE2_SEED,
    max_iterations: int = 4000,
) -> dict[str, Any]:
    """Nested group-aware regularized logistic predictions for frozen folds."""

    x = np.asarray(features, dtype=np.float32)
    y = np.asarray(labels)
    group_array = np.asarray(groups).astype(str)
    folds = np.asarray(outer_folds, dtype=np.int64)
    if x.ndim != 2 or y.shape != (len(x),):
        raise ValueError("features and labels are misaligned")
    if group_array.shape != y.shape or folds.shape != y.shape:
        raise ValueError("groups/folds and labels are misaligned")
    for group in np.unique(group_array):
        if len(np.unique(folds[group_array == group])) != 1:
            raise ValueError(f"group {group!r} leaks across outer folds")
    classes = np.unique(y)
    probabilities = np.full((len(y), len(classes)), np.nan, dtype=np.float64)
    diagnostics = []
    for fold in sorted(int(value) for value in np.unique(folds)):
        train = folds != fold
        test = folds == fold
        if not np.any(test) or len(np.unique(y[train])) != len(classes):
            raise RuntimeError(f"outer fold {fold} lacks a complete train/test split")
        selected, inner_scores = _select_c(
            x[train],
            y[train],
            group_array[train],
            candidates=c_grid,
            seed=seed + fold,
            max_iterations=max_iterations,
        )
        model = _fit_classifier(
            x[train],
            y[train],
            c_value=selected,
            seed=seed + fold,
            max_iterations=max_iterations,
        )
        local = model.predict_proba(x[test])
        model_classes = model.named_steps["logistic"].classes_
        for index, category in enumerate(classes):
            column = int(np.flatnonzero(model_classes == category)[0])
            probabilities[test, index] = local[:, column]
        diagnostics.append(
            {
                "outer_fold": fold,
                "train_rows": int(train.sum()),
                "test_rows": int(test.sum()),
                "selected_c": selected,
                "inner_macro_auprc": inner_scores,
                "iterations": int(np.max(model.named_steps["logistic"].n_iter_)),
            }
        )
    if not np.isfinite(probabilities).all():
        raise RuntimeError("cross-fitting left non-finite predictions")
    return {
        "classes": classes,
        "probabilities": probabilities,
        "predicted": classes[np.argmax(probabilities, axis=1)],
        "diagnostics": diagnostics,
    }


def binary_oof_metrics(
    labels: Sequence[int],
    positive_scores: Sequence[float],
    groups: Sequence[str],
    *,
    bootstrap: int = 1000,
    seed: int = PHASE2_SEED,
) -> dict[str, Any]:
    y = np.asarray(labels, dtype=np.float64)
    scores = np.asarray(positive_scores, dtype=np.float64)
    spec = MetricSpec(
        label_names=("positive_region",),
        grouping_unit="case_or_patient",
        minimum_positives=1,
        bootstrap_replicates=bootstrap,
        seed=seed,
    )
    return bootstrap_metrics(y[:, None], scores[:, None], groups, spec)


def multiclass_oof_metrics(
    labels: Sequence[str],
    classes: Sequence[str],
    probabilities: np.ndarray,
    groups: Sequence[str],
    *,
    bootstrap: int = 1000,
    seed: int = PHASE2_SEED,
) -> dict[str, Any]:
    labels = np.asarray(labels).astype(str)
    classes = np.asarray(classes).astype(str)
    one_hot = np.column_stack([labels == category for category in classes]).astype(
        float
    )
    spec = MetricSpec(
        label_names=tuple(classes),
        grouping_unit="patient",
        minimum_positives=1,
        bootstrap_replicates=bootstrap,
        seed=seed,
    )
    result = bootstrap_metrics(one_hot, probabilities, groups, spec)
    result["top1_accuracy"] = float(
        np.mean(classes[np.argmax(probabilities, axis=1)] == labels)
    )
    return result


def paired_accuracy(
    pair_ids: Sequence[str],
    labels: Sequence[int],
    scores: Sequence[float],
    groups: Sequence[str],
    *,
    bootstrap: int = 1000,
    seed: int = PHASE2_SEED,
) -> dict[str, Any]:
    pair_ids = np.asarray(pair_ids).astype(str)
    labels = np.asarray(labels, dtype=np.int64)
    scores = np.asarray(scores, dtype=np.float64)
    groups = np.asarray(groups).astype(str)
    rows = []
    for pair_id in np.unique(pair_ids):
        selected = np.flatnonzero(pair_ids == pair_id)
        if len(selected) != 2 or set(labels[selected]) != {0, 1}:
            raise ValueError(f"pair {pair_id!r} is not one-positive/one-negative")
        positive = selected[labels[selected] == 1][0]
        negative = selected[labels[selected] == 0][0]
        rows.append((groups[positive], float(scores[positive] > scores[negative])))
    outcomes = np.asarray([row[1] for row in rows], dtype=np.float64)
    group_values = np.asarray([row[0] for row in rows])
    unique = np.unique(group_values)
    locations = {group: np.flatnonzero(group_values == group) for group in unique}
    generator = np.random.default_rng(seed)
    samples = []
    for _ in range(bootstrap):
        drawn = generator.choice(unique, size=len(unique), replace=True)
        selected = np.concatenate([locations[group] for group in drawn])
        samples.append(float(outcomes[selected].mean()))
    return {
        "pairs": len(rows),
        "groups": len(unique),
        "accuracy": float(outcomes.mean()),
        "accuracy_95ci": [float(v) for v in np.percentile(samples, (2.5, 97.5))],
        "bootstrap": {"requested": bootstrap, "usable": len(samples), "seed": seed},
    }


def benjamini_hochberg(p_values: Mapping[str, float]) -> dict[str, float]:
    """Benjamini-Hochberg adjusted p-values for one prespecified family."""

    finite = sorted(
        (
            (name, float(value))
            for name, value in p_values.items()
            if np.isfinite(value)
        ),
        key=lambda item: item[1],
    )
    count = len(finite)
    adjusted: dict[str, float] = {name: float("nan") for name in p_values}
    running = 1.0
    for rank in range(count, 0, -1):
        name, value = finite[rank - 1]
        running = min(running, value * count / rank)
        adjusted[name] = float(min(1.0, running))
    return adjusted


def geometry_baseline_features(row: Mapping[str, Any]) -> np.ndarray:
    """Return the frozen Phase-2 five-feature geometry control.

    This legacy helper is retained so the immutable ``*-phase2-regions-v1``
    caches remain reproducible. It combines coordinates with parent-boundary
    and crop-boundary descriptors and must not be labelled a coordinate-only
    position baseline in new analyses. Use :func:`coordinate_baseline_features`
    for the harmonized manuscript position control.
    """

    position = row.get("position_zyx_within_dominant_lobe")
    if position is None:
        centroid = np.asarray(row.get("centroid_xyz_mm", (0, 0, 0)), dtype=float)
        position = centroid / 480.0
    return np.asarray(
        [
            *[_finite(value) for value in position],
            _finite(
                row.get(
                    "signed_centroid_to_dominant_lobe_boundary_mm",
                    row.get("signed_centroid_to_parent_boundary_mm"),
                )
            )
            / 100.0,
            float(bool(row.get("touches_stage4_crop_boundary"))),
        ],
        dtype=np.float32,
    )


def coordinate_baseline_features(
    row: Mapping[str, Any], *, scale_mm: float = 480.0
) -> np.ndarray:
    """Return a dataset-independent global physical XYZ coordinate baseline.

    The same input convention is used for annotated and matched-reference
    regions. Deliberately excluded are anatomy-relative coordinates, signed
    parent/lobe-boundary distance, and crop-boundary contact, because those can
    encode details of the matched-reference construction rather than location
    alone.
    """

    if not np.isfinite(scale_mm) or scale_mm <= 0:
        raise ValueError("scale_mm must be finite and positive")
    centroid = np.asarray(row.get("centroid_xyz_mm"), dtype=np.float64)
    if centroid.shape != (3,) or not np.all(np.isfinite(centroid)):
        raise ValueError("centroid_xyz_mm must contain three finite XYZ values")
    return (centroid / float(scale_mm)).astype(np.float32)


def fill_baseline_features(row: Mapping[str, Any]) -> np.ndarray:
    return np.asarray(
        [
            np.log1p(max(0.0, _finite(row.get("volume_mm3")))),
            np.log1p(max(0.0, _finite(row.get("tokens_overlapping")))),
            _finite(row.get("token_fill_mean")),
            _finite(row.get("token_fill_max")),
            _finite(row.get("token_represented_fraction")),
        ],
        dtype=np.float32,
    )


def hu_baseline_features(row: Mapping[str, Any]) -> np.ndarray:
    prefix = "finding_hu" if "finding_hu_median" in row else "lesion_hu"
    return np.asarray(
        [
            _finite(row.get(f"{prefix}_mean")),
            _finite(row.get(f"{prefix}_std")),
            _finite(row.get(f"{prefix}_q10")),
            _finite(row.get(f"{prefix}_q25")),
            _finite(row.get(f"{prefix}_median")),
            _finite(row.get(f"{prefix}_q75")),
            _finite(row.get(f"{prefix}_q90")),
            _finite(row.get("local_3to6mm_delta_hu_median")),
            _finite(row.get("local_3to6mm_robust_standardized_delta_hu")),
        ],
        dtype=np.float32,
    )


def fragmentation_covariates(
    row: Mapping[str, Any], *, scan_count: int, total_volume_mm3: float
) -> dict[str, float]:
    volume = max(1e-6, _finite(row.get("volume_mm3"), 1e-6))
    surface = max(0.0, _finite(row.get("surface_area_mm2")))
    maximum_separation = _finite(
        row.get(
            "maximum_instance_centroid_distance_mm",
            row.get("maximum_component_centroid_distance_mm"),
        )
    )
    burden_scale = max(1e-6, float(total_volume_mm3)) ** (1.0 / 3.0)
    return {
        "log1p_region_volume_mm3": float(np.log1p(volume)),
        "log1p_region_count": float(np.log1p(max(1, int(scan_count)))),
        "component_count": _finite(row.get("connected_component_count"), 1.0),
        "compactness": _finite(row.get("compactness")),
        "surface_to_volume_2over3": float(surface / (volume ** (2.0 / 3.0))),
        "maximum_separation_mm": maximum_separation,
        "dispersed_burden_index": float(maximum_separation / burden_scale),
    }


def ensure_same_outer_fold(groups: Sequence[str], folds: Sequence[int]) -> None:
    groups = np.asarray(groups).astype(str)
    folds = np.asarray(folds, dtype=np.int64)
    for group in np.unique(groups):
        values = np.unique(folds[groups == group])
        if len(values) != 1:
            raise RuntimeError(f"outer-fold leakage for group {group!r}: {values}")


def matrix_from_column(rows: Iterable[Mapping[str, Any]], name: str) -> np.ndarray:
    matrix = np.asarray([row[name] for row in rows], dtype=np.float32)
    if matrix.ndim != 2 or not np.isfinite(matrix).all():
        raise ValueError(f"{name} is not a finite rectangular feature matrix")
    return matrix
