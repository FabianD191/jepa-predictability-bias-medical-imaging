from __future__ import annotations

import numpy as np
import pytest
from ctjepa.evaluation.mil_localization import (
    TokenRegion,
    _average_precision,
    dense_region,
    f1_thresholds,
    grouped_bootstrap_mean,
    grouped_bootstrap_means,
    localization_metrics,
    macro_average_precision,
    pathology_reference_metrics,
    random_top_k_hit_probability,
    summarize_localization_records,
)
from ctjepa.evaluation.mil_localization_data import (
    AnatomyTokenStore,
    secondary_anatomy_mapping,
)
from scripts.report_mil_localization_refinement import (
    _partial_rank,
    _token_bounds,
    _write_csv,
)
from scripts.run_mil_localization import _record_base


def test_dense_region_rejects_duplicate_and_out_of_range_token_rows() -> None:
    with pytest.raises(ValueError, match="duplicated"):
        dense_region(4, [1, 1], [0.2, 0.3])
    with pytest.raises(ValueError, match="out of range"):
        dense_region(4, [4], [0.2])


def test_threshold_free_ap_is_tie_aware() -> None:
    target = np.asarray([1, 0, 1, 0], dtype=bool)
    # With a tied constant map, AP must equal prevalence rather than depend on
    # the arbitrary token row ordering.
    assert _average_precision(target, np.ones(4)) == pytest.approx(0.5)
    assert _average_precision(target, np.asarray([0.9, 0.1, 0.8, 0.0])) == 1.0


def test_top_k_chance_is_exact_hypergeometric_probability() -> None:
    assert random_top_k_hit_probability(10, 2, 1) == pytest.approx(0.2)
    expected = 1.0 - (8 / 10) * (7 / 9)
    assert random_top_k_hit_probability(10, 2, 2) == pytest.approx(expected)
    assert random_top_k_hit_probability(10, 10, 1) == 1.0


def test_localization_separates_attention_signed_evidence_and_class_specificity() -> (
    None
):
    attention = np.asarray([0.1, 0.4, 0.4, 0.1])
    contribution = np.asarray([0.01, 0.32, 0.48, -0.01])
    alternative = np.full((4, 2), 0.25)
    region = dense_region(
        4,
        [1, 2],
        [0.25, 0.75],
        entity_rows=([1], [2]),
        name="lesion",
    )
    result = localization_metrics(
        attention,
        contribution,
        region,
        alternative_attention=alternative,
    )
    assert result["region_evaluable"]
    assert result["attention_mass"] == pytest.approx(0.8)
    assert result["attention_mass_excess"] == pytest.approx(0.3)
    assert result["average_precision"] == 1.0
    assert result["average_precision_lift"] == pytest.approx(0.5)
    assert result["attention_weighted_fill"] == pytest.approx(0.4)
    assert result["attention_weighted_fill_excess"] == pytest.approx(0.15)
    assert result["class_specific_attention_mass_delta"] == pytest.approx(0.3)
    assert result["deletion_delta_logit"] == pytest.approx(0.8)
    assert result["region_only_minus_full_logit"] == pytest.approx(0.2)
    assert result["entity_hit_fraction_at_5"] == 1.0
    assert result["scan_logit_from_contributions"] == pytest.approx(0.8)


def test_pathology_reference_comparison_is_chance_corrected() -> None:
    attention = np.asarray([0.6, 0.2, 0.1, 0.1])
    contribution = np.asarray([0.3, 0.1, -0.1, 0.2])
    pathology = dense_region(4, [0], [0.5], name="pathology")
    reference = dense_region(4, [0, 1, 2], [1.0, 1.0, 1.0], name="organ")
    result = pathology_reference_metrics(attention, contribution, pathology, reference)
    assert result["evaluable"]
    assert result["domain_attention_mass"] == pytest.approx(0.9)
    assert result["pathology_token_share_of_domain"] == pytest.approx(1 / 3)
    assert result["pathology_attention_share_of_domain"] == pytest.approx(2 / 3)
    assert result["pathology_attention_share_excess"] == pytest.approx(1 / 3)
    assert result["pathology_average_precision_within_domain_lift"] == pytest.approx(
        2 / 3
    )
    assert result["pathology_top1_hit_within_domain_minus_chance"] == pytest.approx(
        2 / 3
    )
    assert result["pathology_positive_contribution_share_of_domain"] == pytest.approx(
        0.75
    )
    assert result["pathology_positive_contribution_share_excess"] == pytest.approx(
        5 / 12
    )
    assert result["pathology_to_context_attention_density_ratio"] == pytest.approx(4.0)
    assert result["pathology_to_context_attention_density_log2_ratio"] == pytest.approx(
        2.0
    )


def test_pathology_reference_requires_both_pathology_and_context() -> None:
    attention = np.asarray([0.5, 0.5])
    result = pathology_reference_metrics(
        attention,
        np.asarray([0.1, 0.2]),
        dense_region(2, [0], [1.0]),
        dense_region(2, [0], [1.0]),
    )
    assert not result["evaluable"]
    assert result["pathology_attention_share_excess"] is None
    assert result["pathology_token_share_of_domain"] is None
    assert result["pathology_tokens_inside_reference_fraction"] is None


def test_empty_region_is_retained_but_marked_not_evaluable() -> None:
    result = localization_metrics(
        np.asarray([0.2, 0.8]),
        np.asarray([-0.1, 0.4]),
        TokenRegion(np.zeros(2), name="subtoken_lesion"),
    )
    assert not result["region_evaluable"]
    assert result["region_token_count"] == 0
    assert result["attention_mass"] is None


def test_validation_metrics_and_thresholds_use_only_known_binary_labels() -> None:
    labels = np.asarray([[0, np.nan], [0, 0], [1, 1], [1, 1]], dtype=float)
    scores = np.asarray([[-2, 10], [-1, -2], [1, 1], [2, 2]], dtype=float)
    assert macro_average_precision(labels, scores) == 1.0
    threshold = f1_thresholds(labels, scores)
    assert threshold.shape == (2,)
    assert np.array_equal(
        scores >= threshold,
        np.asarray([[False, True], [False, False], [True, True], [True, True]]),
    )


def test_group_bootstrap_counts_groups_not_rows() -> None:
    result = grouped_bootstrap_mean(
        [0.0, 2.0, 10.0], ["patient-a", "patient-a", "patient-b"], replicates=50
    )
    assert result["mean"] == 4.0
    assert result["n"] == 3
    assert result["groups"] == 2
    assert result["ci95"][0] <= result["mean"] <= result["ci95"][1]


def test_summary_keeps_lesion_and_positive_negative_organ_strata_separate() -> None:
    rows = []
    for target, group in ((1, "p1"), (0, "p2")):
        rows.append(
            {
                "class_name": "finding",
                "group_id": group,
                "target_value": target,
                "predicted_positive": bool(target),
                "annotation_scope": "exhaustive",
                "lesion_region_available": bool(target),
                "lesion_attention_mass_excess": 0.2 if target else None,
                "organ_region_available": True,
                "organ_attention_mass_excess": 0.1,
            }
        )
    report = summarize_localization_records(rows, bootstrap_replicates=20)
    lesion = report["regions"]["lesion"]["annotated_positive"]
    assert lesion["records"] == 1
    assert (
        report["regions"]["lesion"]["annotated_positive/predicted_positive"]["records"]
        == 1
    )
    organ = report["regions"]["organ"]
    assert organ["label_positive"]["records"] == 1
    assert organ["label_negative"]["records"] == 1
    assert organ["label_positive/predicted_positive"]["records"] == 1
    assert organ["label_negative/predicted_negative"]["records"] == 1


def test_secondary_mapping_excludes_unsupported_anatomy_claims() -> None:
    ct = secondary_anatomy_mapping("ct_rate")
    merlin = secondary_anatomy_mapping("merlin")
    assert ct["Pleural effusion"][2] == "lung proxy; pleura unavailable"
    assert merlin["hepatomegaly"][1] == ("liver",)
    assert "cardiomegaly" not in merlin


def test_record_base_preserves_unknown_report_mined_targets() -> None:
    row = _record_base(
        dataset="merlin",
        sample_id="scan",
        group_id="patient",
        class_name="finding",
        class_display_name="finding",
        class_index=0,
        target=float("nan"),
        score=0.5,
        threshold=0.0,
        annotation_scope="anatomy_only_secondary",
        label_semantics="report-mined",
    )
    assert not row["target_known"]
    assert row["target_value"] is None
    assert row["prediction_outcome"] == "unknown"


def test_anatomy_cache_provenance_binds_checkpoint_and_token_extent() -> None:
    store = object.__new__(AnatomyTokenStore)
    store.provenance = {
        "embedding_provenance": {"checkpoint_sha256": "checkpoint"},
        "token_extent_mm": [24.0, 24.0, 24.0],
    }
    store.validate_provenance("checkpoint", [24.0, 24.0, 24.0])
    with pytest.raises(RuntimeError, match="checkpoint"):
        store.validate_provenance("other", [24.0, 24.0, 24.0])
    with pytest.raises(RuntimeError, match="extent"):
        store.validate_provenance("checkpoint", [16.0, 24.0, 24.0])


def test_joint_group_bootstrap_shares_draws_and_handles_missing_values() -> None:
    result = grouped_bootstrap_means(
        {"complete": [0.0, 2.0, 10.0], "missing": [None, 2.0, 10.0]},
        ["patient-a", "patient-a", "patient-b"],
        replicates=50,
    )
    assert result["complete"]["mean"] == 4.0
    assert result["missing"]["mean"] == 6.0
    assert result["complete"]["seed"] == result["missing"]["seed"]
    assert result["missing"]["n"] == 2


def test_detailed_report_csv_supports_heterogeneous_optional_fields(tmp_path) -> None:
    path = tmp_path / "report.csv"
    _write_csv(path, [{"class_name": "2a"}, {"class_name": "2d", "contrast_n": 4}])
    assert path.read_text().splitlines() == [
        "class_name,contrast_n",
        "2a,",
        "2d,4",
    ]


def test_partial_rank_and_token_geometry_helpers() -> None:
    first = np.asarray([0.0, 2.0, 1.0, 4.0, 3.0, 6.0, 5.0])
    control = np.arange(len(first), dtype=float)
    assert _partial_rank(first, first, control) == pytest.approx(1.0)
    scan = {
        "token_kept_flat_indices_i32": np.asarray([0, 3], dtype="<i4").tobytes(),
        "token_grid_shape_zyx": [1, 2, 2],
        "token_window_start_zyx": [2, 4, 6],
    }
    bounds = _token_bounds(scan, 2)
    np.testing.assert_array_equal(
        bounds,
        np.asarray(
            [
                [[2, 4, 6], [18, 28, 30]],
                [[2, 28, 30], [18, 52, 54]],
            ]
        ),
    )
