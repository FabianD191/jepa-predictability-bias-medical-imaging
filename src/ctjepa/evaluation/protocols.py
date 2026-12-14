"""Historical grouped cohorts and scan-level evaluation splits."""

from __future__ import annotations

import hashlib
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Any, Iterable, Mapping, Sequence

SCORING_UNITS = ("volume", "acquisition_mean", "acquisition_first")
SPLITS = ("train", "validation", "test")
EVALUATION = "evaluation"
#: CT-RATE ships no validation split of its own, so one is carved from the
#: publisher training split. CT-CLIP used 1,000 subjects and COLIPRI followed it.
CT_RATE_VALIDATION_PATIENTS = 1000
DEFAULT_FOLDS = 5
_HASH_SALT = "ctjepa-probe-split-v1"


def _stable_fraction(value: str) -> float:
    digest = hashlib.sha256(f"{_HASH_SALT}\0{value}".encode()).digest()[:8]
    return int.from_bytes(digest, "little") / float(1 << 64)


@dataclass(frozen=True)
class CohortUnit:
    """One scored row: an id, the scans behind it, and its grouping keys."""

    unit_id: str
    sample_ids: tuple[str, ...]
    patient_id: str
    split_group_id: str
    split: str
    fold: int | None = None


@dataclass(frozen=True)
class Cohort:
    dataset: str
    protocol: str
    mode: str
    scoring_unit: str
    grouping_unit: str
    units: tuple[CohortUnit, ...]
    description: str
    folds: int | None = None

    def split(self, name: str) -> tuple[CohortUnit, ...]:
        return tuple(u for u in self.units if u.split == name)

    @property
    def sample_ids(self) -> tuple[str, ...]:
        return tuple(s for u in self.units for s in u.sample_ids)

    def fold_splits(
        self,
    ) -> list[tuple[tuple[CohortUnit, ...], tuple[CohortUnit, ...]]]:
        """(fit, score) unit pairs; every unit is scored exactly once, out of fold."""
        if self.mode != "grouped_cv":
            raise RuntimeError(f"{self.protocol} is a {self.mode} protocol")
        return [
            (
                tuple(u for u in self.units if u.fold != k),
                tuple(u for u in self.units if u.fold == k),
            )
            for k in range(self.folds or 0)
        ]

    def inner_validation(
        self, units: Sequence[CohortUnit], fraction: float = 0.15
    ) -> tuple[tuple[CohortUnit, ...], tuple[CohortUnit, ...]]:
        """Carve a grouped validation set out of a fit set, for early stopping."""
        groups = sorted({u.split_group_id for u in units})
        ranked = sorted(groups, key=lambda g: _stable_fraction(f"inner\0{g}"))
        held = set(ranked[: max(1, round(len(groups) * fraction))])
        return (
            tuple(u for u in units if u.split_group_id not in held),
            tuple(u for u in units if u.split_group_id in held),
        )

    def audit(self) -> dict[str, Any]:
        common = {
            "dataset": self.dataset,
            "protocol": self.protocol,
            "mode": self.mode,
            "scoring_unit": self.scoring_unit,
            "grouping_unit": self.grouping_unit,
            "description": self.description,
            "units": len(self.units),
            "scans": sum(len(u.sample_ids) for u in self.units),
            "groups": len({u.split_group_id for u in self.units}),
        }
        if not self.units:
            raise RuntimeError(f"{self.dataset}/{self.protocol}: empty cohort")
        if self.mode == "grouped_cv":
            by_fold = Counter(u.fold for u in self.units)
            groups = defaultdict(set)
            for unit in self.units:
                groups[unit.fold].add(unit.split_group_id)
            shared = {
                f"{a}/{b}": len(groups[a] & groups[b])
                for i, a in enumerate(sorted(groups))
                for b in sorted(groups)[i + 1 :]
            }
            if any(shared.values()):
                raise RuntimeError(
                    f"{self.dataset}/{self.protocol}: a {self.grouping_unit} spans "
                    f"folds {shared}"
                )
            if len(by_fold) != self.folds:
                raise RuntimeError(
                    f"{self.dataset}/{self.protocol}: {len(by_fold)} folds populated "
                    f"of {self.folds}"
                )
            return {
                **common,
                "folds": self.folds,
                "units_by_fold": dict(sorted(by_fold.items())),
                "groups_by_fold": {k: len(v) for k, v in sorted(groups.items())},
                "fold_group_overlaps": shared,
            }
        by_split = Counter(u.split for u in self.units)
        empty = [s for s in SPLITS if not by_split.get(s)]
        if empty:
            raise RuntimeError(
                f"{self.dataset}/{self.protocol}/{self.scoring_unit}: empty "
                f"{', '.join(empty)} split"
            )
        groups = {
            s: {u.split_group_id for u in self.units if u.split == s} for s in by_split
        }
        overlaps = {
            f"{a}/{b}": len(groups[a] & groups[b])
            for i, a in enumerate(sorted(groups))
            for b in sorted(groups)[i + 1 :]
        }
        if any(overlaps.values()):
            raise RuntimeError(
                f"{self.dataset}/{self.protocol}: split-group leakage {overlaps}"
            )
        return {
            **common,
            "units_by_split": dict(sorted(by_split.items())),
            "scans_by_split": {
                s: sum(len(u.sample_ids) for u in self.units if u.split == s)
                for s in sorted(by_split)
            },
            "patients_by_split": {
                s: len({u.patient_id for u in self.units if u.split == s})
                for s in sorted(by_split)
            },
            "split_group_overlaps": overlaps,
        }


def _group_scans(
    rows: Sequence[Mapping[str, Any]], scoring_unit: str
) -> list[tuple[str, list[Mapping[str, Any]]]]:
    if scoring_unit == "volume":
        return [(str(r["sample_id"]), [r]) for r in rows]
    grouped: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[str(row["scan_id"])].append(row)
    result = []
    for scan_id, group in grouped.items():
        ordered = sorted(
            group, key=lambda r: (str(r["reconstruction_id"]), str(r["sample_id"]))
        )
        result.append(
            (scan_id, ordered[:1] if scoring_unit == "acquisition_first" else ordered)
        )
    return result


# -- per-dataset selectors -------------------------------------------------
# A selector returns a split name, EVALUATION for a cross-validated cohort, or
# None to drop the row.


def _ct_rate_official(row: Mapping[str, Any], validation: set[str]) -> str | None:
    if row["publisher_split"] == "val":
        return "test"
    if row["publisher_split"] != "train":
        return None
    return "validation" if str(row["patient_id_global"]) in validation else "train"


def _merlin_official(row: Mapping[str, Any], _: set[str]) -> str | None:
    return {"train": "train", "val": "validation", "test": "test"}.get(
        str(row["publisher_split"])
    )


def _unseen_cv(row: Mapping[str, Any], _: set[str]) -> str | None:
    return None if row["corrected_pretrain"] else EVALUATION


#: Sentinel: the split comes from a table the dataset ships, not from a rule.
DELIVERED = "__delivered__"


def _delivered(row: Mapping[str, Any], _: set[str]) -> str | None:
    return DELIVERED


@dataclass(frozen=True)
class ProtocolRule:
    selector: Any
    mode: str
    internal_validation: bool
    description: str


RULES: dict[tuple[str, str], ProtocolRule] = {
    ("ct_rate", "official"): ProtocolRule(
        _ct_rate_official,
        "fixed_split",
        True,
        f"probe fits the full publisher training split minus a {CT_RATE_VALIDATION_PATIENTS}-patient internal validation set (the CT-CLIP convention, followed by COLIPRI); scores the official CT-RATE validation split. Directly comparable to CT-CLIP, COLIPRI, VoxelFM and Merlin",
    ),
    ("ct_rate", "unseen_cv"): ProtocolRule(
        _unseen_cv,
        "grouped_cv",
        False,
        "patient-grouped k-fold cross-validation over every CT-RATE scan withheld from pretraining, so no scan the probe fits or scores was ever seen by the self-supervised objective. Uses all the unseen data rather than an arbitrary fixed carve-out",
    ),
    ("abdomen_atlas_mini", "unseen_cv"): ProtocolRule(
        _unseen_cv,
        "grouped_cv",
        False,
        "study-grouped k-fold cross-validation over every AbdomenAtlas scan withheld from pretraining. The release's own IID test split is not offered: it was never propagated into the corpus build, so about 79 per cent of it was seen during pretraining and no number on it would be honest",
    ),
    ("merlin", "official"): ProtocolRule(
        _merlin_official,
        "fixed_split",
        False,
        "native publisher train/validation/test, the split the Merlin paper used; -1 report-mining labels masked",
    ),
}


def _validation_patients(
    rows: Iterable[Mapping[str, Any]], dataset: str, count: int
) -> set[str]:
    """A deterministic patient sample carved from the publisher training split."""
    if count <= 0:
        return set()
    patients = sorted(
        {
            str(r["patient_id_global"])
            for r in rows
            if r["dataset"] == dataset and r["publisher_split"] == "train"
        }
    )
    if count >= len(patients):
        raise ValueError(
            f"{dataset}: internal validation of {count} patients would consume the "
            f"whole publisher training split ({len(patients)} patients)"
        )
    return set(sorted(patients, key=_stable_fraction)[:count])


def _assign_folds(units: list[CohortUnit], folds: int) -> list[CohortUnit]:
    """Balanced, deterministic, grouped fold assignment.

    Groups are ordered by a stable hash and dealt round-robin, which keeps fold
    sizes within one group of each other without any dependence on input order.
    """
    if folds < 2:
        raise ValueError("grouped cross-validation needs at least two folds")
    groups = sorted({u.split_group_id for u in units})
    if len(groups) < folds:
        raise ValueError(f"{len(groups)} groups cannot fill {folds} folds")
    ranked = sorted(groups, key=_stable_fraction)
    fold_of = {group: index % folds for index, group in enumerate(ranked)}
    return [
        CohortUnit(
            u.unit_id,
            u.sample_ids,
            u.patient_id,
            u.split_group_id,
            u.split,
            fold_of[u.split_group_id],
        )
        for u in units
    ]


def build_cohort(
    rows: Iterable[Mapping[str, Any]],
    dataset: str,
    protocol: str,
    scoring_unit: str,
    *,
    folds: int = DEFAULT_FOLDS,
    validation_patients: int = CT_RATE_VALIDATION_PATIENTS,
    delivered_splits: Mapping[str, str] | None = None,
) -> Cohort:
    if scoring_unit not in SCORING_UNITS:
        raise ValueError(f"scoring_unit must be one of {SCORING_UNITS}")
    key = (dataset, protocol)
    if key not in RULES:
        raise KeyError(
            f"no {protocol} protocol for {dataset}; have {available_protocols(dataset)}"
        )
    rule = RULES[key]
    rows = list(rows)
    validation = (
        _validation_patients(rows, dataset, validation_patients)
        if rule.internal_validation
        else set()
    )
    selected = [r for r in rows if r["dataset"] == dataset]

    if rule.selector is _delivered and not delivered_splits:
        raise ValueError(
            f"{dataset}/{protocol} needs delivered_splits from the task's own table"
        )
    assigned: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in selected:
        split = rule.selector(row, validation)
        if split == DELIVERED:
            split = (delivered_splits or {}).get(
                str(row["scan_id"]).casefold().removeprefix("merlin__")
            )
        if split is not None:
            assigned[split].append(row)

    units: list[CohortUnit] = []
    for split, group in assigned.items():
        for unit_id, scans in _group_scans(group, scoring_unit):
            first = scans[0]
            units.append(
                CohortUnit(
                    unit_id=unit_id,
                    sample_ids=tuple(sorted(str(s["sample_id"]) for s in scans)),
                    patient_id=str(first["patient_id_global"]),
                    split_group_id=str(first["split_group_id"]),
                    split=split,
                )
            )
    if rule.mode == "grouped_cv":
        units = _assign_folds(units, folds)
    units.sort(key=lambda u: (u.split, u.unit_id))
    # Merlin and AbdomenAtlas ship no patient identifier, so the plan sets the
    # patient id to the study id. Naming the unit here stops a study-level
    # bootstrap being read downstream as a patient-level one.
    grouping_unit = "patient" if dataset in {"ct_rate", "nlst"} else "study"
    cohort = Cohort(
        dataset=dataset,
        protocol=protocol,
        mode=rule.mode,
        scoring_unit=scoring_unit,
        grouping_unit=grouping_unit,
        units=tuple(units),
        description=rule.description,
        folds=folds if rule.mode == "grouped_cv" else None,
    )
    cohort.audit()
    return cohort


def available_protocols(dataset: str) -> tuple[str, ...]:
    return tuple(p for (d, p) in RULES if d == dataset)
