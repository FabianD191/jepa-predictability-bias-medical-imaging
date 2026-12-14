#!/usr/bin/env python3
"""Freeze model-free E2 support, grouping, and analysis decisions."""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from ctjepa.evaluation.e2_spatial import RAW_FEATURE_NAMES, load_spatial_rows
from ctjepa.evaluation.spatial_foundation import sha256_file

DEFAULT_FOUNDATION = Path("data/spatial")
DEFAULT_OUTPUT = Path("results/evaluation/phase2/analysis_contract.json")


def _atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.partial")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--foundation-root", type=Path, default=DEFAULT_FOUNDATION)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    rex_manifest = args.foundation_root / "rex" / "cache_manifest.json"
    atlas_manifest = args.foundation_root / "atlas" / "cache_manifest.json"
    rex = load_spatial_rows(rex_manifest, "entities")
    rex_scans = load_spatial_rows(rex_manifest, "scans")
    atlas = load_spatial_rows(atlas_manifest, "entities")
    atlas_scans = load_spatial_rows(atlas_manifest, "scans")

    category_support = {}
    for category in sorted({row["category"] for row in rex}):
        all_rows = [row for row in rex if row["category"] == category]
        represented = [
            row
            for row in all_rows
            if row["canonical_nonempty"] and row["tokens_overlapping"] > 0
        ]
        patients = sorted({row["patient_id"] for row in represented})
        fold_entities = [
            sum(row["outer_fold"] == fold for row in represented) for fold in range(5)
        ]
        fold_patients = [
            len({row["patient_id"] for row in represented if row["outer_fold"] == fold})
            for fold in range(5)
        ]
        confirmatory = len(patients) >= 40 and min(fold_entities) >= 10
        category_support[category] = {
            "entities_source": len(all_rows),
            "entities_represented": len(represented),
            "findings_represented": len({row["finding_id"] for row in represented}),
            "patients_represented": len(patients),
            "entities_by_outer_fold": fold_entities,
            "patients_by_outer_fold": fold_patients,
            "exhaustive_entities": sum(
                bool(row["exhaustive_validation"]) for row in represented
            ),
            "confirmatory": confirmatory,
            "reason": (
                "passes >=40 patients overall and >=10 represented entities in every outer fold"
                if confirmatory
                else "exploratory: fails >=40 patients overall or >=10 represented entities in every outer fold"
            ),
        }
    confirmatory = [
        category
        for category, value in category_support.items()
        if value["confirmatory"]
    ]
    exploratory = [
        category
        for category, value in category_support.items()
        if not value["confirmatory"]
    ]

    atlas_support: dict[str, dict[str, Any]] = {}
    for lesion_class in sorted({row["lesion_class"] for row in atlas}):
        rows = [
            row
            for row in atlas
            if row["lesion_class"] == lesion_class and row["unseen_cv_eligible"]
        ]
        represented = [row for row in rows if row["tokens_overlapping"] > 0]
        atlas_support[lesion_class] = {
            "entities_unseen": len(rows),
            "entities_token_represented": len(represented),
            "cases_token_represented": len(
                {row["study_group_id"] for row in represented}
            ),
            "entities_by_outer_fold": [
                sum(row["unseen_outer_fold"] == fold for row in represented)
                for fold in range(5)
            ],
        }

    rex_group_folds: dict[str, set[int]] = defaultdict(set)
    for row in rex_scans:
        rex_group_folds[row["patient_id"]].add(int(row["outer_fold"]))
    atlas_group_folds: dict[str, set[int]] = defaultdict(set)
    for row in atlas_scans:
        if row["unseen_cv_eligible"]:
            atlas_group_folds[row["study_group_id"]].add(int(row["unseen_outer_fold"]))

    result = {
        "format": "ctjepa-e2-analysis-contract-v1",
        "status": "frozen_before_model_dependent_phase2_results",
        "frozen_date": "2026-08-22",
        "seed": 20260822,
        "foundation": {
            "root": str(args.foundation_root.resolve()),
            "rex_manifest": {
                "path": str(rex_manifest.resolve()),
                "sha256": sha256_file(rex_manifest),
            },
            "atlas_manifest": {
                "path": str(atlas_manifest.resolve()),
                "sha256": sha256_file(atlas_manifest),
            },
        },
        "grouping": {
            "atlas": {
                "unit": "released case/study group; patient identifiers unavailable",
                "outer_folds": 5,
                "groups": len(atlas_group_folds),
                "cross_fold_overlap_groups": sum(
                    len(values) != 1 for values in atlas_group_folds.values()
                ),
            },
            "rex": {
                "unit": "CT-RATE patient",
                "outer_folds": 5,
                "groups": len(rex_group_folds),
                "cross_fold_overlap_groups": sum(
                    len(values) != 1 for values in rex_group_folds.values()
                ),
                "ssl_unseen_scans": sum(
                    not row["corrected_pretrain"] for row in rex_scans
                ),
            },
        },
        "support": {
            "atlas": atlas_support,
            "rex": category_support,
            "rex_sample_ids": sorted(row["sample_id"] for row in rex_scans),
            "rex_confirmatory_categories": confirmatory,
            "rex_exploratory_categories": exploratory,
            "rex_confirmatory_rule": (
                ">=40 represented patients overall and >=10 represented entities "
                "in each of the five frozen patient folds"
            ),
            "rare_category_handling": (
                "2f, 2g, and 2h are retained in a separately labelled 14-category "
                "exploratory fit; they are not pooled into confirmatory classes"
            ),
        },
        "estimands": {
            "atlas_reproduction": (
                "four existing lesion-class token-localization outputs on the exact "
                "unseen cohort, legacy overlap path, production-student pack, and "
                "scan/case folds"
            ),
            "atlas_matched": (
                "lesion instance versus exact token/voxel-shape translated healthy "
                "same-scan parent-organ pseudo-region; unmatched instances are excluded"
            ),
            "rex_primary": (
                "11-class explicitly annotated finding-region classification; entity "
                "and finding aggregation reported separately"
            ),
            "rex_exploratory": "14-category positive-region classification",
            "rex_pu": (
                "annotated finding versus same-scan same-lobe unannotated pseudo-region; "
                "partial-mask scans are labelled positive-unlabeled and the 41 exhaustive "
                "scans form a separate sensitivity stratum"
            ),
        },
        "matching": {
            "exact": [
                "scan and parent organ/lobe",
                "token count",
                "translated token-grid footprint and compactness",
                "sub-token fill-weight template",
                "translated voxel mask shape and voxel count",
                "crop/token-window boundary status",
                "no overlap with any annotated finding/lesion",
            ],
            "nearest": [
                "physical centroid/position",
                "signed parent-organ or lobe-boundary distance",
            ],
            "selection": "deterministic model-free nearest match; no encoder score is opened",
        },
        "models": {
            "encoder": "fill-weighted mean of complete-volume frozen student tokens",
            "position_only": "normalized 3-D position, anatomy-boundary distance, crop boundary",
            "hu_only": "region and immediate-reference HU summaries",
            "fill_only": "volume, token count, mean/max fill, represented fraction",
            "position_plus_hu": "concatenation of the prespecified position and HU controls",
            "atlas_permutation_null": (
                "deterministic permutation over the full same-scan parent-organ "
                "normal-candidate pool plus represented matched-lesion tokens"
            ),
            "local_raw_image": {
                "definition": (
                    "standardized HU/window/first-order local texture summaries with "
                    "a regularized linear classifier"
                ),
                "features": list(RAW_FEATURE_NAMES),
                "small_3d_patch_model": "not run; optional sensitivity, not required for Phase 2",
            },
            "regularization": {
                "classifier": "class-balanced logistic regression",
                "c_grid": [0.1, 1.0, 10.0],
                "selection": "three-fold grouped inner CV by macro AUPRC inside each outer fold",
            },
        },
        "strata": {
            "diameter_mm": ["<10", "10-30", ">=30"],
            "token_fill": ["<1%", "1-5%", "5-25%", ">=25%"],
            "absolute_local_3to6mm_robust_standardized_delta_hu": [
                "<0.5",
                "0.5-1",
                "1-2",
                ">=2",
                "unavailable",
            ],
            "entity_count": ["1", "2", ">=3"],
            "boundary_distance_mm": ["outside/<0", "0-12", "12-36", ">36"],
            "protocol": ["partial representative-instance", "exhaustive validation"],
            "focal_family": ["1x non-focal", "2x focal"],
            "anatomy": "parent organ for Atlas; dominant lobe and lung overlap for ReX",
            "fragmentation": (
                "component count, compactness/surface-to-volume, maximum component/instance "
                "separation, and dispersed-burden index"
            ),
        },
        "inference": {
            "confidence_intervals": "95% percentile bootstrap, 1000 group replicates",
            "metrics": ["AUROC", "AUPRC", "normalized AUPRC skill"],
            "matched_outcome": "held-out positive score exceeds its matched negative score",
            "continuous_dependencies": "grouped bootstrap Spearman and adjusted linear coefficients",
            "multiplicity": (
                "Benjamini-Hochberg FDR q=0.05 within each dataset and prespecified "
                "coefficient family; descriptive strata are interval estimates"
            ),
        },
        "audit": {
            "rex_entities_by_protocol": dict(
                Counter(row["annotation_scope"] for row in rex)
            ),
            "atlas_unseen_scans": sum(
                bool(row["unseen_cv_eligible"]) for row in atlas_scans
            ),
        },
    }
    _atomic_json(args.output, result)
    print(
        json.dumps({"output": str(args.output), "status": result["status"]}, indent=2)
    )


if __name__ == "__main__":
    main()
