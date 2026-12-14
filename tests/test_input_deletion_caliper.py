import sqlite3
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from ctjepa.evaluation.probes import ClassifyThenAggregateMIL
from ctjepa.models.vit3d import EncoderConfig, ViT3D, cu_seqlens_from_lengths
from scripts.distance_caliper import event_readout, select_targets
from scripts.evaluation_checks import (
    c1_statistics,
    correct,
    group_mean_draws,
    pair_matrix,
)
from scripts.evaluation_storage import Store
from scripts.input_deletion import analytic_deletion, encode_subset, head_maps


def test_input_drop_excludes_removed_signal_before_attention():
    torch.manual_seed(14)
    vit = ViT3D(
        EncoderConfig(width=24, depth=2, heads=3), activation_checkpointing=False
    ).eval()
    encoder = SimpleNamespace(encoder=vit)
    patches = torch.randn(8, 24)
    coordinates = torch.arange(24).reshape(8, 3).float() / 3
    ids = np.array([0, 2, 3, 5, 7])
    reference = encode_subset(encoder, patches, coordinates, ids)
    changed = patches.clone()
    changed[[1, 4, 6]] += torch.randn(3, 24) * 20
    assert torch.equal(reference, encode_subset(encoder, changed, coordinates, ids))
    # Removing final features after a full forward is a distinct intervention.
    full = encode_subset(encoder, patches, coordinates, np.arange(8))
    assert not torch.allclose(reference, full[ids])
    expected = (
        vit(patches, coordinates, cu_seqlens_from_lengths([8], torch.device("cpu")), 8)
        .half()
        .float()
    )
    assert torch.equal(full, expected)


def test_mil_analytic_deletion_equals_restricted_attention_head():
    torch.manual_seed(1)
    head = ClassifyThenAggregateMIL(12, 3).eval()
    features = torch.randn(17, 12)
    full, w, c = head_maps(head, features)
    removed = np.array([1, 4, 5, 8])
    keep = np.setdiff1d(np.arange(17), removed)
    restricted, _, _ = head_maps(head, features[keep])
    for col in range(3):
        assert (
            abs(analytic_deletion(w, c, removed, col) - (full[col] - restricted[col]))
            < 1e-6
        )


def test_reweighted_readout_preserves_reference_subtraction():
    e = {
        "pair_id": "p",
        "group_id": "g",
        "event_id": "e",
        "weights": [1.0, 0.5, 0.25],
        "d_plus": [24.0, 36.0, 48.0],
        "d_minus": [36.0, 36.0, 24.0],
        "rms_plus": 2.0,
        "rms_minus": 1.0,
    }
    a = {
        "base": np.array([1.0, 2.0, 3.0]),
        "plus": np.array([3.0, 4.0, 5.0]),
        "minus": np.array([2.0, 3.0, 4.0]),
        "ref_plus": np.array([2.0, 2.0, 4.0]),
        "ref_minus": np.array([1.0, 3.0, 3.0]),
    }
    result = event_readout(e, a, np.array([0, 1]))
    assert result["delta"] == pytest.approx((0.0 + 0.5 * 2.0) / 1.5)
    assert result["signed_distance"] == pytest.approx(-12 / 1.5)
    assert result["cost_minus"] == pytest.approx(1.0)


def test_resume_rejects_contract_change_and_duplicate_event(tmp_path, monkeypatch):
    # Redirect only the test output guard; production root guard is separately tested.
    monkeypatch.setattr("scripts.evaluation_storage.output", lambda p: p)
    p = tmp_path / "data.sqlite"
    db = Store(p, "one")
    db.put("a", {"loss": np.array([1.0, 2.0])}, {"passed": True})
    db.close()
    db = Store(p, "one")
    assert db.keys() == {"a"}
    np.testing.assert_array_equal(db.get("a")[0]["loss"], [1, 2])
    with pytest.raises(sqlite3.IntegrityError):
        db.put("a", {}, {})
    db.close()
    with pytest.raises(RuntimeError):
        Store(p, "two")


def test_group_resamples_keep_unequal_pair_weights():
    x = np.array([[0.0], [2.0], [12.0]])
    draws, w, inv = group_mean_draws(x, np.array(["a", "a", "b"]), 7, 100)
    expected = (w[:, 0] * 2 + w[:, 1] * 12) / (w[:, 0] * 2 + w[:, 1])
    np.testing.assert_allclose(draws[:, 0], expected)


def test_pair_support_before_equal_weight_mean():
    rows = [
        {"pair_id": p, "group_id": "g", "x": value}
        for p, value, n in [("a", 1, 8), ("b", 10, 16), ("excluded", 100, 7)]
        for _ in range(n)
    ]
    ids, x, g, by = pair_matrix(rows, ["x"])
    assert ids == ["a", "b"] and float(x.mean()) == 5.5


def test_multiplicity_reference_values():
    p = {"a": 0.01, "b": 0.04, "unsupported": 1.0}
    assert correct(p, "holm") == {"a": 0.03, "b": 0.08, "unsupported": 1.0}
    assert correct(p, "bh") == {"unsupported": 1.0, "b": 0.06, "a": 0.03}


def test_paired_difference_is_difference_of_medians():
    rr = [
        {
            "sample_id": str(i),
            "category": "c",
            "group_id": str(i),
            "final_delta": f,
            "input_delta": v,
            "removed_tokens": 1,
            "token_count": 10,
        }
        for i, (f, v) in enumerate([(0, 9), (10, 10), (11, 20)])
    ]
    s = c1_statistics(rr, 10, 50)
    assert s["input_minus_final_pp"] == 0  # median individual change would be 90 pp


def test_caliper_uses_actual_disjoint_tokens_and_inclusive_24_mm_boundary():
    e = {
        "region_tokens_plus": [0, 1],
        "region_tokens_minus": [2, 3],
        "region_token_overlap": 0,
        "d_plus": [24.0] * 8 + [24.0],
        "d_minus": [48.0] * 8 + [48.01],
    }
    np.testing.assert_array_equal(select_targets(e), np.arange(8))
    assert not len(select_targets({**e, "d_minus": [48.01] + [48.0] * 7 + [48.01]}))
    assert not len(
        select_targets({**e, "region_tokens_minus": [1, 3], "region_token_overlap": 1})
    )
    with pytest.raises(AssertionError):
        select_targets({**e, "region_tokens_minus": [1, 3]})


def test_caliper_replay_keeps_full_query_sequence(monkeypatch):
    # The numerical kernel must present every query to the predictor, including
    # targets that the distance filter will exclude from the endpoint.
    from scripts.intervention_replay import predict_l1

    class Predictor:
        def __call__(
            self, features, coordinates, occupancy, slices, contexts, targets, modes
        ):
            assert all(torch.equal(t, torch.tensor([2, 3, 4, 5])) for t in targets)
            n = sum(len(t) for t in targets)
            return SimpleNamespace(
                predictions=torch.zeros(n, 6), target_lengths=[len(t) for t in targets]
            )

    cache = {
        "coordinates": torch.zeros(6, 3),
        "occupancy": torch.ones(6),
        "teacher": torch.ones(6, 6),
    }
    mask = {
        "context": torch.tensor([0, 1]),
        "target": torch.tensor([2, 3, 4, 5]),
        "mode": "single_crop_context",
    }
    losses = predict_l1(
        SimpleNamespace(predictor=Predictor()),
        [torch.zeros(2, 6)],
        cache,
        mask,
        torch.device("cpu"),
    )
    np.testing.assert_array_equal(losses[0], np.ones(4))
