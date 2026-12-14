import numpy as np
import pytest
from ctjepa.evaluation.e6_refinement import aggregate_pairs, build_plan, mean_loss


def fixture():
    # Two context regions; a third annotated token has no matched region.
    n = 90
    counts = np.zeros((3, n), int)
    counts[0, [0, 1]] = 1
    counts[1, [2, 3]] = 1
    counts[2, [4, 5]] = 1
    annotations = np.zeros(n, bool)
    annotations[[0, 1, 6, 71]] = True
    context = np.arange(60)
    target = np.arange(60, 90)
    coordinates = np.zeros((n, 3))
    coordinates[:, 0] = 2
    coordinates[:60, 0] = 0
    return (
        counts,
        np.ones(n, bool),
        annotations,
        {-1: 0, 0: 1, 1: 2},
        context,
        target,
        coordinates,
    )


def test_unmatched_annotations_both_controls_and_targets_excluded():
    args = fixture()
    plan, reason = build_plan(*args, seed=9)
    assert reason is None
    for field in ["donors", "reference_pool"]:
        assert not np.intersect1d(plan[field], np.arange(7)).size
    assert not np.intersect1d(plan["donors"], plan["reference_pool"]).size
    assert 11 not in plan["targets"][-1]  # annotated global target 71
    assert all(
        len(p) == len(plan["reference_pool"]) for p in plan["reference_permutations"]
    )


def test_shortage_rejected_without_fallback():
    args = list(fixture())
    args[1] = np.zeros(90, bool)
    args[1][0:9] = True
    args[1][60:] = True
    plan, reason = build_plan(*args, seed=9)
    assert plan is None and "support" in reason


def test_context_target_overlap_rejected():
    args = list(fixture())
    args[5] = np.r_[59, np.arange(60, 90)]
    with pytest.raises(ValueError, match="overlap"):
        build_plan(*args, seed=9)


def test_reference_split_is_reproducible_and_shared_across_roles():
    a, _ = build_plan(*fixture(), seed=42)
    b, _ = build_plan(*fixture(), seed=42)
    assert np.array_equal(a["donors"], b["donors"])
    assert all(
        np.array_equal(x, y)
        for x, y in zip(a["reference_permutations"], b["reference_permutations"])
    )


def test_weighted_loss_restricts_normalization_to_selected_targets():
    assert np.isclose(mean_loss([1, 3, 999], [0, 1, 1], [0, 1]), 3.1 / 1.1)


def test_equal_pair_weighting_and_event_support():
    rows = [{"pair_id": "a", "group_id": "g1", "x": 2} for _ in range(8)]
    rows += [{"pair_id": "b", "group_id": "g2", "x": 4} for _ in range(24)]
    rows += [{"pair_id": "c", "group_id": "g3", "x": 100} for _ in range(7)]
    pairs, v, g = aggregate_pairs(rows, lambda r: r["x"])
    assert pairs == ["a", "b"] and np.mean(v) == 3


def test_reference_draws_do_not_count_as_independent_mask_events():
    from scripts.intervention_analysis import event_views, retained

    measure = {
        "variant": "mean",
        "target_scope": "local",
        "base_plus": 1.0,
        "base_minus": 1.0,
        "region_plus": 1.1,
        "region_minus": 1.2,
        "reference_plus": 1.02,
        "reference_minus": 1.03,
        "norm_plus": 2.0,
        "norm_minus": 2.0,
        "alpha_plus": 1.0,
        "alpha_minus": 1.0,
    }
    row = {
        "pair_id": "p",
        "group_id": "g",
        "outer_fold": 0,
        "mask_replay": 0,
        "mask_family": "mode",
        "student_plus": 1.0,
        "student_minus": 0.0,
        "region_tokens_plus": [0],
        "region_tokens_minus": [1],
        "targets_plus": list(range(2, 10)),
        "targets_minus": list(range(2, 10)),
        "targets_shared": list(range(2, 10)),
        "mean_distance_plus": 48.0,
        "mean_distance_minus": 48.0,
        "rms_plus": 2.0,
        "rms_minus": 2.0,
        "region_token_overlap": 0,
        "category": "c",
        "control_index": 0,
        "measurements": [{**measure, "draw": i} for i in range(8)],
    }
    events = event_views([row])[("c", 0, "mean", "local")]
    assert len(events) == 1 and retained(events) == {}
    assert np.isclose(events[0]["content"], -0.09)
