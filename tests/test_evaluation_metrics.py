import numpy as np
import pytest
from ctjepa.evaluation.metrics import (
    MetricSpec,
    bootstrap_metrics,
    paired_delta,
    per_label_metrics,
    point_metrics,
)


def _spec(**kwargs):
    defaults = dict(
        label_names=("a", "b"),
        grouping_unit="patient",
        minimum_positives=2,
        bootstrap_replicates=200,
    )
    return MetricSpec(**{**defaults, **kwargs})


def test_skill_is_average_precision_normalised_by_prevalence():
    # A perfect ranker scores AP 1.0, so skill is 1.0 whatever the prevalence.
    labels = np.array([[1.0], [1.0], [0.0], [0.0], [0.0], [0.0]])
    scores = np.array([[0.9], [0.8], [0.3], [0.2], [0.1], [0.0]])
    spec = MetricSpec(label_names=("a",), grouping_unit="patient", minimum_positives=2)
    value = per_label_metrics(labels, scores, spec)["a"]
    assert value["prevalence"] == pytest.approx(1 / 3)
    assert value["random_auprc"] == pytest.approx(1 / 3)
    assert value["auprc"] == pytest.approx(1.0)
    assert value["skill"] == pytest.approx(1.0)
    assert value["auroc"] == pytest.approx(1.0)


def test_random_scores_give_skill_near_zero():
    generator = np.random.default_rng(0)
    labels = (generator.random((4000, 1)) < 0.1).astype(float)
    scores = generator.random((4000, 1))
    spec = MetricSpec(label_names=("a",), grouping_unit="patient", minimum_positives=2)
    value = per_label_metrics(labels, scores, spec)["a"]
    assert value["auprc"] == pytest.approx(value["prevalence"], abs=0.03)
    assert abs(value["skill"]) < 0.06


def test_macro_excludes_thin_labels_but_still_reports_them():
    labels = np.array([[1.0, 1.0], [1.0, 0.0], [0.0, 0.0], [0.0, 0.0]])
    scores = np.array([[0.9, 0.9], [0.8, 0.1], [0.2, 0.2], [0.1, 0.3]])
    result = point_metrics(labels, scores, _spec(minimum_positives=2))
    assert result["macro_labels"] == ["a"]
    assert result["excluded_labels"]["b"]["positives"] == 1
    assert result["macro"]["labels"] == 1
    assert result["grouping_unit"] == "patient"


def test_masked_labels_are_dropped_per_label():
    labels = np.array([[1.0, np.nan], [0.0, np.nan], [1.0, 1.0], [0.0, 0.0]])
    scores = np.array([[0.9, 0.5], [0.1, 0.5], [0.8, 0.9], [0.2, 0.1]])
    per_label = per_label_metrics(labels, scores, _spec())
    assert per_label["a"]["n"] == 4
    assert per_label["b"]["n"] == 2


def test_strata_group_labels_and_add_a_prevalence_band():
    labels = np.array([[1.0, 1.0]] * 4 + [[0.0, 0.0]] * 4)
    scores = np.array([[0.9, 0.8]] * 4 + [[0.1, 0.2]] * 4)
    result = point_metrics(
        labels,
        scores,
        _spec(),
        strata={"finding_type": {"a": "focal_object", "b": "focal_object"}},
    )
    assert set(result["strata"]) == {"prevalence_band", "finding_type"}
    assert result["strata"]["finding_type"]["focal_object"]["labels"] == 2
    assert result["strata"]["prevalence_band"]["high"]["labels"] == 2


def test_bootstrap_resamples_the_declared_unit_and_names_it():
    generator = np.random.default_rng(1)
    labels = (generator.random((300, 2)) < 0.4).astype(float)
    scores = labels * 0.6 + generator.random((300, 2)) * 0.4
    groups = [f"p{i // 3}" for i in range(300)]
    result = bootstrap_metrics(labels, scores, groups, _spec(grouping_unit="study"))
    boot = result["bootstrap"]
    assert boot["unit"] == "study"
    assert boot["units"] == 100
    lo, hi = boot["macro_auroc_95ci"]
    assert lo <= result["macro"]["auroc"] <= hi
    assert "macro_skill_95ci" in boot
    assert result["macro"]["auprc_95ci"] is not None
    assert result["macro"]["random_auprc_95ci"] is not None
    for name in ("a", "b"):
        assert result["per_label"][name]["auroc_95ci"] is not None
        assert result["per_label"][name]["auprc_95ci"] is not None
        assert result["per_label"][name]["skill_95ci"] is not None
        assert result["per_label"][name]["random_auprc_95ci"] is not None


def test_paired_delta_detects_a_real_improvement_and_ignores_a_copy():
    generator = np.random.default_rng(2)
    labels = (generator.random((400, 2)) < 0.35).astype(float)
    weak = generator.random((400, 2))
    strong = labels * 0.7 + generator.random((400, 2)) * 0.3
    groups = [f"p{i}" for i in range(400)]
    spec = _spec()
    improved = paired_delta(labels, weak, strong, groups, spec)
    assert improved["macro_auroc"]["delta"] > 0.1
    assert improved["macro_auroc"]["excludes_zero"]
    identical = paired_delta(labels, strong, strong, groups, spec)
    assert identical["macro_auroc"]["delta"] == pytest.approx(0.0)
    assert not identical["macro_auroc"]["excludes_zero"]


def test_point_metrics_refuses_a_cohort_with_no_usable_label():
    labels = np.zeros((5, 2))
    scores = np.random.default_rng(3).random((5, 2))
    with pytest.raises(ValueError, match="minimum_positives"):
        point_metrics(labels, scores, _spec())


def test_scan_macro_token_metrics_weight_scans_equally():
    from ctjepa.evaluation.metrics import scan_macro_binary_metrics

    labels = np.asarray([1, 0] + [1] * 10 + [0] * 90, dtype=float)
    scores = np.asarray([0.9, 0.1] + [0.1] * 10 + [0.9] * 90, dtype=float)
    groups = ["small"] * 2 + ["large"] * 100
    result = scan_macro_binary_metrics(
        labels,
        scores,
        groups,
        MetricSpec(
            label_names=("lesion",),
            grouping_unit="scan",
            bootstrap_replicates=100,
        ),
    )
    assert result["scans_evaluable"] == 2
    assert result["auroc"] == pytest.approx(0.5)
    assert result["mean_prevalence"] == pytest.approx(0.3)
    assert result["random_auprc"] == result["mean_prevalence"]
    assert result["auprc_95ci"] is not None


def test_scan_macro_spearman_uses_within_scan_associations():
    from ctjepa.evaluation.metrics import scan_macro_spearman

    values = [1, 2, 3, 1, 2, 3]
    scores = [1, 2, 3, 3, 2, 1]
    groups = ["a"] * 3 + ["b"] * 3
    result = scan_macro_spearman(
        values,
        scores,
        groups,
        MetricSpec(
            label_names=("lesion",),
            grouping_unit="scan",
            bootstrap_replicates=100,
        ),
    )
    assert result["scans_evaluable"] == 2
    assert result["spearman_rho"] == pytest.approx(0.0)
    assert result["spearman_rho_95ci"] is not None
