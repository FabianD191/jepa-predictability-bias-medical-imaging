"""Numerical contract for source CT conversion and model input preparation."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

#: The preprocessing release the production corpus was built with.
PREPROCESS_VERSION = "ct-canonical-v0.2.4"

#: Reference preprocessing configuration digest. Numerical conformance uses
#: the canonical-form subset below, since adding a dataset can legitimately
#: change the whole configuration without changing image processing.
CORPUS_CONFIG_SHA256 = (
    "dbed715da96eb202b107034a5fd0b116646162210f7ffc48bf92913cda130f16"
)

#: The fields that decide what a scan's canonical array becomes. Two datasets
#: agreeing on these are processed identically, whatever else differs.
CANONICAL_FORM: Mapping[str, Any] = {
    "geometry": {
        "orientation": "RAS",
        "canonical_spacing_mm": [1.0, 1.0, 1.5],
        "image_interpolation_order": 1,
        "annotation_interpolation_order": 0,
        "array_axis_order": "zyx",
    },
    "intensity": {
        "hu_clip": [-1024, 3071],
        "invalid_below_hu": -1024,
        "invalid_replacement_hu": -1000,
    },
    "body_mask": {
        "threshold_hu": -500,
        "close_radius_mm": 3.0,
        "table_disconnect_erosion_mm": 6.0,
        "fill_holes_per_slice": True,
        "keep_largest_3d_component": True,
    },
    "qc": {
        "min_z_extent_mm": 100.0,
        "min_original_slices": 20,
        "max_original_z_spacing_mm": 5.0,
        "max_original_inplane_spacing_mm": 2.0,
        "min_original_inplane_matrix": 128,
        "foreground_fraction_range": [0.05, 0.98],
        "global_hu_median_range": [-1000.0, 500.0],
        "body_hu_median_range": [-500.0, 500.0],
        "max_nonfinite_fraction": 0.0,
    },
}


def canonical_digest(form: Mapping[str, Any] | None = None) -> str:
    """A digest over the canonical-form subset alone."""
    payload = json.dumps(
        form if form is not None else CANONICAL_FORM,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class Conformance:
    conforms: bool
    checked: int
    preprocess_versions: tuple[str, ...]
    config_digests: tuple[str, ...]
    problems: tuple[str, ...]
    excluded_by_qc: int = 0

    def raise_for_problems(self) -> "Conformance":
        if not self.conforms:
            raise RuntimeError(
                "canonical-form conformance failed: " + "; ".join(self.problems)
            )
        return self


def extract_canonical_form(config: Mapping[str, Any]) -> dict[str, Any]:
    """Pull the canonical-form subset out of a full preprocessing config."""
    missing = [k for k in CANONICAL_FORM if k not in config]
    if missing:
        raise KeyError(f"preprocessing config lacks {missing}")
    result: dict[str, Any] = {}
    for section, expected in CANONICAL_FORM.items():
        source = config[section]
        result[section] = {key: source.get(key) for key in expected}
    return result


def compare_config(config: Mapping[str, Any]) -> Conformance:
    """Does this preprocessing config define the same canonical form?"""
    problems = []
    actual = extract_canonical_form(config)
    for section, expected in CANONICAL_FORM.items():
        for key, value in expected.items():
            found = actual[section].get(key)
            if _normalise(found) != _normalise(value):
                problems.append(f"{section}.{key}: {found!r} != {value!r}")
    version = str(config.get("preprocess_version", ""))
    if version != PREPROCESS_VERSION:
        problems.append(f"preprocess_version: {version!r} != {PREPROCESS_VERSION!r}")
    return Conformance(
        conforms=not problems,
        checked=1,
        preprocess_versions=(version,),
        config_digests=(canonical_digest(actual),),
        problems=tuple(problems),
    )


def _normalise(value: Any) -> Any:
    if isinstance(value, (list, tuple)):
        return [_normalise(v) for v in value]
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return float(value)
    return value


def verify_manifest(
    manifest_path: Path | str,
    *,
    datasets: Iterable[str] | None = None,
    columns: Sequence[str] = (
        "dataset",
        "qc_status",
        "preprocess_version",
        "canonical_orientation",
        "canonical_spacing_xyz",
        "config_sha256",
    ),
) -> Conformance:
    """Check that scans in a Stage 3 manifest were built to this canonical form.

    Per-row rather than per-config, because that is what a downstream cohort
    actually consists of: a dataset imported later must be shown to match, not
    assumed to. Rows excluded by QC never produced a canonical array and carry
    nulls, so they are counted and skipped rather than judged.
    """
    import pyarrow.parquet as pq

    rows = pq.read_table(Path(manifest_path), columns=list(columns)).to_pylist()
    if datasets is not None:
        wanted = set(datasets)
        rows = [r for r in rows if r["dataset"] in wanted]
    if not rows:
        raise RuntimeError(f"{manifest_path}: no rows for {datasets}")
    excluded = [r for r in rows if r["qc_status"] != "included"]
    rows = [r for r in rows if r["qc_status"] == "included"]
    if not rows:
        raise RuntimeError(f"{manifest_path}: every row was excluded by QC")

    problems = []
    versions = sorted({str(r["preprocess_version"]) for r in rows})
    digests = sorted({str(r["config_sha256"]) for r in rows})
    orientations = sorted({str(r["canonical_orientation"]) for r in rows})
    spacings = sorted(
        {tuple(float(v) for v in r["canonical_spacing_xyz"]) for r in rows}
    )
    expected_spacing = tuple(
        float(v) for v in CANONICAL_FORM["geometry"]["canonical_spacing_mm"]
    )
    if versions != [PREPROCESS_VERSION]:
        problems.append(f"preprocess_version(s) {versions} != [{PREPROCESS_VERSION}]")
    if orientations != [CANONICAL_FORM["geometry"]["orientation"]]:
        problems.append(f"orientation(s) {orientations}")
    if spacings != [expected_spacing]:
        problems.append(f"canonical spacing(s) {spacings} != {expected_spacing}")
    return Conformance(
        conforms=not problems,
        checked=len(rows),
        excluded_by_qc=len(excluded),
        preprocess_versions=tuple(versions),
        config_digests=tuple(digests),
        problems=tuple(problems),
    )


def describe() -> dict[str, Any]:
    """The contract, for embedding in a result or cache manifest."""
    return {
        "preprocess_version": PREPROCESS_VERSION,
        "canonical_form": json.loads(json.dumps(CANONICAL_FORM)),
        "canonical_form_sha256": canonical_digest(),
        "corpus_config_sha256": CORPUS_CONFIG_SHA256,
        "note": (
            "conformance is judged on the canonical-form subset, not the whole "
            "preprocessing config: adding a dataset changes the whole-file "
            "digest without changing how any scan is processed"
        ),
    }
