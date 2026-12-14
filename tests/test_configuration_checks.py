from types import SimpleNamespace

import torch
from ctjepa.masks import MaskSampler, MaskSamplerConfig
from ctjepa.training.loss import ForegroundJEPALoss
from scripts.configuration_train import AblationLoss


def sample(predictions, targets):
    return SimpleNamespace(
        predictions=predictions,
        teacher_targets=targets,
        target_occupancy=torch.tensor([0.0, 1.0, 0.5]),
        target_lengths=[2, 1],
        target_modes=["a", "b"],
    )


def test_l1_exact_value_and_gradient_parity():
    torch.manual_seed(7)
    x = torch.randn(3, 5, requires_grad=True)
    target = torch.randn(3, 5, requires_grad=True)
    a = ForegroundJEPALoss()(sample(x, target))
    b = AblationLoss(objective="l1")(sample(x, target))
    assert torch.equal(a.loss, b.loss)
    ga = torch.autograd.grad(a.loss, x, retain_graph=True)[0]
    gb = torch.autograd.grad(b.loss, x)[0]
    assert torch.equal(ga, gb)
    assert target.grad is None


def test_squared_loss_per_volume_weights_and_stop_gradient():
    x = torch.tensor([[1.0, 3.0], [2.0, 4.0], [5.0, 7.0]], requires_grad=True)
    target = torch.zeros_like(x, requires_grad=True)
    result = AblationLoss(objective="half_mse")(sample(x, target))
    expected = (0.5 * ((0.1 * 5 + 10) / 1.1) + 0.5 * 37) / 2
    torch.testing.assert_close(result.loss, torch.tensor(expected))
    result.loss.backward()
    expected_gradient = (
        torch.tensor([[1.0, 3.0], [2.0, 4.0], [5.0, 7.0]])
        * torch.tensor([0.1 / 1.1, 1 / 1.1, 1.0])[:, None]
        / 4
    )
    torch.testing.assert_close(x.grad, expected_gradient)
    assert target.grad is None


def test_double_effective_context_keeps_disjoint_complement_targets():
    grid = torch.cartesian_prod(
        torch.arange(10), torch.arange(10), torch.arange(10)
    ).float()
    for ratio, expected in [(0.2, 160), (0.4, 320)]:
        sampler = MaskSampler(
            MaskSamplerConfig(context_ratio=ratio, context_dropout=0.2), seed=7
        )
        m = sampler.sample_one(grid, mode="single_crop_context")
        assert len(m.context_indices) == expected
        assert len(m.target_indices) == 1000 - expected
        assert not set(m.context_indices.tolist()) & set(m.target_indices.tolist())


from ctjepa.masks.sampler import SampleMask
from scripts.configuration_evaluate import enrich


def mask(context, target):
    return SampleMask(
        torch.tensor(context), torch.tensor(target), "single_crop_context"
    )


def test_enrichment_keeps_every_scored_target_and_original_context():
    grid = torch.cartesian_prod(
        torch.arange(10), torch.arange(10), torch.arange(10)
    ).float()
    m = mask(list(range(160)), list(range(160, 1000)))
    enriched, info = enrich(m, grid, list(range(300, 400)), 123)
    assert len(enriched.context_indices) == 320 and len(enriched.target_indices) == 680
    assert set(range(160)) <= set(enriched.context_indices.tolist())
    assert set(range(300, 400)) <= set(enriched.target_indices.tolist())
    other, _ = enrich(m, grid, list(range(300, 400)), 123)
    assert torch.equal(enriched.context_indices, other.context_indices)
    assert not info["capped"]


def test_infeasible_enrichment_reports_cap_without_dropping_score_rows():
    grid = torch.arange(300).reshape(100, 3).float()
    m = mask(list(range(16)), list(range(16, 100)))
    enriched, info = enrich(m, grid, list(range(16, 100)), 123)
    assert info["capped"] and info["enriched_context"] == 16
    assert torch.equal(enriched.target_indices, m.target_indices)


from pathlib import Path

import numpy as np
import pytest
from scripts.configuration_train import configuration


def test_configuration_changes_are_limited_to_reported_factors(monkeypatch):
    monkeypatch.setenv("WORLD_SIZE", "4")
    configs = {a: configuration(a, Path("configs")) for a in ("A0", "A1", "A2")}
    for c in configs.values():
        assert c["seed"] == 20260729
        assert c["model"]["variant"] == "vit_s"
        assert (
            c["model"]["predictor_width"],
            c["model"]["predictor_depth"],
            c["model"]["predictor_heads"],
        ) == (384, 6, 6)
        assert c["optim"]["main_epochs"] == 10 and c["optim"]["cooldown_epochs"] == 2
        assert c["optim"]["ema_start"] == 0.996 and c["mask"]["context_dropout"] == 0.2
        assert c["mask"]["mode_shares"] == [0.45, 0.35, 0.20, 0.0]
        assert c["data"]["epoch_presentations"] == 95806
    assert [configs[a]["mask"]["context_ratio"] for a in configs] == [0.2, 0.4, 0.2]
    assert [configs[a]["optim"]["c4_loss"] for a in configs] == ["l1", "l1", "half_mse"]
    with pytest.raises(ValueError):
        configuration("A0", Path("configs"), ["optim.ema_start=.9995"])


def test_reused_geometry_reducer_preserves_original_paired_draws():
    from scripts.recovery_analysis import summarize as original_summary
    from scripts.recovery_statistics import summarize

    rng = np.random.default_rng(42)
    labels = np.tile([0, 1, 0, 1], 20)
    groups = np.repeat([f"g{i:02d}" for i in range(20)], 4)
    classes = np.array([0, 1])
    predictions = {}
    for name in ("baseline", "rich_baseline", "teacher", "predicted"):
        probability = rng.uniform(0.1, 0.9, len(labels))
        if name == "teacher":
            probability = 0.2 * probability + 0.8 * labels
        predictions[name] = np.c_[1 - probability, probability]
    reference = original_summary(
        labels, predictions, classes, groups, sorted(set(groups)), "pathology"
    )
    actual = summarize(
        labels,
        {k: predictions[k] for k in ("teacher", "predicted")},
        classes,
        groups,
        sorted(set(groups)),
        "pathology",
        reference,
    )
    for floor in ("baseline", "rich_baseline"):
        for key in (
            "rho",
            "rho_ci95",
            "_rho_replicates",
            "estimable",
            "valid_ratio_bootstraps",
        ):
            np.testing.assert_equal(
                actual["recoverability"][floor][key],
                reference["recoverability"][floor][key],
            )
