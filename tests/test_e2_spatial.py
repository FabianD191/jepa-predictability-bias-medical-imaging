import numpy as np
from ctjepa.evaluation.e2_spatial import (
    RAW_FEATURE_NAMES,
    benjamini_hochberg,
    grouped_oof_logistic,
    raw_region_features,
    shift_mask,
    token_translation_candidates,
)


def _payload(values, dtype):
    return np.asarray(values, dtype=dtype).tobytes()


def test_raw_region_contract_is_finite_and_fixed_width():
    z, y, x = np.meshgrid(np.arange(5), np.arange(6), np.arange(7), indexing="ij")
    image = (10 * z + 2 * y + x - 1000).astype(np.int16)
    mask = np.zeros_like(image, dtype=bool)
    mask[1:4, 2:5, 2:6] = True
    value = raw_region_features(image, mask)
    assert value.shape == (len(RAW_FEATURE_NAMES),)
    assert np.isfinite(value).all()


def test_shift_mask_never_wraps_and_preserves_shape_when_in_bounds():
    mask = np.zeros((6, 7, 8), dtype=bool)
    mask[1:3, 2:4, 3:5] = True
    shifted = shift_mask(mask, (2, -1, 1))
    assert shifted.sum() == mask.sum()
    assert shifted[3:5, 1:3, 4:6].all()
    assert not shifted[:2].any()


def test_token_translation_preserves_footprint_and_fill_order():
    shape = (2, 3, 4)
    kept = np.arange(np.prod(shape), dtype="<i4")
    scan = {
        "token_kept_flat_indices_i32": kept.tobytes(),
        "token_grid_shape_zyx": list(shape),
        "token_extent_mm_xyz": [24.0, 24.0, 24.0],
    }
    # Positive cells are (0,0,0) and (0,0,1); a valid normal translation is
    # (1,1,1)/(1,1,2).
    entity = {
        "token_row_ids_i32": _payload([0, 1], "<i4"),
        "token_fill_f32": _payload([0.25, 0.75], "<f4"),
        "centroid_xyz_mm": [48.0, 36.0, 24.0],
        "signed_centroid_to_parent_boundary_mm": 12.0,
    }
    candidate_rows = []
    for cell in ((1, 1, 1), (1, 1, 2)):
        flat = int(np.ravel_multi_index(cell, shape))
        candidate_rows.append(
            {
                "token_grid_flat_index": flat,
                "token_row_id": flat,
                "token_coord_xyz_mm": [
                    (cell[2] + 0.5) * 24,
                    (cell[1] + 0.5) * 24,
                    (cell[0] + 0.5) * 24,
                ],
                "signed_token_center_to_parent_boundary_mm": 12.0,
                "parent_organ_fill": 1.0,
            }
        )
    matches = token_translation_candidates(entity, scan, candidate_rows)
    assert len(matches) == 1
    assert matches[0].negative_token_rows.tolist() == [17, 18]
    assert np.allclose(matches[0].fill_weights, [0.25, 0.75])
    assert matches[0].grid_shift_zyx.tolist() == [1, 1, 1]
    assert matches[0].voxel_shift_zyx.tolist() == [16, 24, 24]


def test_grouped_oof_logistic_never_splits_groups():
    generator = np.random.default_rng(4)
    groups = np.repeat([f"g{i:02d}" for i in range(30)], 2)
    folds = np.repeat(np.arange(30) % 5, 2)
    labels = np.tile([0, 1], 30)
    features = generator.normal(size=(60, 4)).astype(np.float32)
    features[:, 0] += labels * 2
    result = grouped_oof_logistic(
        features,
        labels,
        groups,
        folds,
        c_grid=(1.0,),
        max_iterations=500,
    )
    assert result["probabilities"].shape == (60, 2)
    assert np.isfinite(result["probabilities"]).all()
    assert len(result["diagnostics"]) == 5


def test_benjamini_hochberg_is_monotone_and_bounded():
    result = benjamini_hochberg({"a": 0.01, "b": 0.04, "c": 0.03})
    assert result == {"a": 0.03, "b": 0.04, "c": 0.04}
