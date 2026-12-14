"""Model-independent event design and invariants for visible-context interventions."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

SCOPE = {"atlas": ("kidney_lesion", "liver_lesion"), "rex": ("2a", "2b", "2c", "2d")}
SEED = 20260912
REFERENCE_DRAWS = 8
DONOR_DRAWS = 4
MIN_DONORS = 8
MIN_TARGETS = 8
MIN_EVENTS = 8
MIN_PAIRS = 100


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1048576), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".partial")
    temp.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")
    temp.replace(path)


def build_plan(counts, support, annotation, roles, context, target, coordinates, seed):
    """One source finding, all available controls, and one production mask.

    roles maps -1 to finding and 0..3 to controls, with region-array indices.
    Returns context-local and target-local positions, never packed global IDs.
    The clean donor/reference split is fixed across both roles and controls.
    """
    if np.intersect1d(context, target).size:
        raise ValueError("context/target overlap")
    if -1 not in roles or 0 not in roles:
        return None, "missing_legacy_pair"
    region_context = {
        role: np.flatnonzero(counts[index, context] > 0)
        for role, index in roles.items()
    }
    if not len(region_context[-1]) or not len(region_context[0]):
        return None, "legacy_pair_not_both_visible"
    denied = annotation.astype(bool).copy()
    denied |= (counts[list(roles.values())] > 0).any(axis=0)
    clean = support.astype(bool) & ~denied
    targets, distances = {}, {}
    for role, positions in region_context.items():
        if not len(positions):
            continue
        centre = coordinates[context[positions]].mean(axis=0)
        distance = np.linalg.norm(coordinates[target] - centre, axis=1) * 24.0
        targets[role] = np.flatnonzero(
            clean[target] & (distance >= 24.0) & (distance <= 96.0)
        )
        distances[role] = distance
    if any(len(targets.get(role, [])) < MIN_TARGETS for role in (-1, 0)):
        return None, "legacy_pair_insufficient_clean_targets"
    eligible = np.flatnonzero(clean[context])
    rng = np.random.default_rng(seed)
    eligible = rng.permutation(eligible)
    donor_count = max(MIN_DONORS, len(eligible) // 2)
    donors, references = eligible[:donor_count], eligible[donor_count:]
    if len(donors) < MIN_DONORS or len(references) < max(
        len(region_context[-1]), len(region_context[0])
    ):
        return None, "insufficient_disjoint_donor_reference_support"
    active = {
        role: pos
        for role, pos in region_context.items()
        if len(pos)
        and len(targets.get(role, [])) >= MIN_TARGETS
        and len(pos) <= len(references)
    }
    assert {-1, 0} <= set(active)
    permutations = [rng.permutation(references) for _ in range(REFERENCE_DRAWS)]
    max_count = max(map(len, active.values()))
    samples = [
        rng.choice(donors, size=max_count, replace=True) for _ in range(DONOR_DRAWS)
    ]
    assert not np.intersect1d(donors, references).size
    for positions in active.values():
        assert not np.intersect1d(positions, donors).size
        assert not np.intersect1d(positions, references).size
    return {
        "regions": active,
        "targets": {r: targets[r] for r in active},
        "distances": {r: distances[r] for r in active},
        "donors": donors,
        "reference_pool": references,
        "reference_permutations": permutations,
        "donor_samples": samples,
        "excluded": denied,
        "support": support.astype(bool),
    }, None


def mean_loss(token_l1, occupancy, selected):
    selected = np.asarray(selected, dtype=int)
    if not len(selected):
        raise ValueError("empty target selection")
    weights = 0.1 + 0.9 * np.asarray(occupancy)[selected]
    return float(np.dot(np.asarray(token_l1)[selected], weights) / weights.sum())


def aggregate_pairs(events, value):
    """Equal-pair effect, preserving all masks/reference draws within a pair."""
    from collections import defaultdict

    by_pair = defaultdict(list)
    groups = {}
    for event in events:
        by_pair[event["pair_id"]].append(float(value(event)))
        group = str(event["group_id"])
        if event["pair_id"] in groups and groups[event["pair_id"]] != group:
            raise ValueError("pair spans independent groups")
        groups[event["pair_id"]] = group
    pairs = sorted(p for p, v in by_pair.items() if len(v) >= MIN_EVENTS)
    return (
        pairs,
        np.asarray([np.mean(by_pair[p]) for p in pairs]),
        np.asarray([groups[p] for p in pairs]),
    )
