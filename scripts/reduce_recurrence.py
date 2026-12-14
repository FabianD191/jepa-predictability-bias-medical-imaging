#!/usr/bin/env python3
"""H5 reduce: organ-normalized recurrence indices and generic-organ figures.

Reads the sharded output of ``organ_recurrence.py`` and answers,
per organ and finding: is this finding equally likely anywhere inside the organ,
or does it prefer particular locations, and how strongly?

Two maps live on the same 32^3 grid in the organ-normalized frame:

  q   the generic organ -- the fraction of scans whose organ covers each cell.
  p   the recurrence map -- weighted density of finding centroids.

The null is *not* a uniform cube.  It is ``p proportional to q``: a finding
spread evenly through the organ.  Reporting departures from that null is what
makes a liver and a lung comparable, since each is scored against its own shape.

Indices
-------
``kl_excess``      KL(p || q) in nats, minus the mean KL of a matched null drawn
                   at the observed sample size.  A finite sample scattered over
                   an organ looks concentrated by chance, and that bias grows as
                   n falls, so the raw divergence cannot be compared between
                   findings with different n.  Subtracting the matched null is
                   what removes the case-count confounder.
``concentration``  1 - 2 * f50, where f50 is the smallest share of organ volume
                   holding half the finding mass, cells ranked by enrichment
                   p/q.  Zero means evenly spread, and one means all findings in
                   a vanishing corner.  Bounded, and easier to talk about than a
                   divergence.  Also null-corrected.

Both carry patient-level bootstrap intervals and a permutation p-value.  Volume
terciles are reported so a size effect would be visible rather than assumed
absent.
"""

from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import matplotlib
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.ndimage import gaussian_filter

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path("data/analysis/organ-recurrence")
OUTPUT = Path("results/evaluation/recurrence")
GRID, EXTENT = 32, 3.0
SMOOTH = 1.0
DISPLAY_SMOOTH = 2.0
Q_FLOOR = 0.05
DISPLAY = {"liver": "Liver", "pancreas": "Pancreas", "kidney": "Kidney", "lung": "Lung"}
CATEGORY = {
    "liver_lesion": "Liver lesion",
    "pancreatic_lesion": "Pancreatic lesion",
    "kidney_lesion": "Kidney lesion",
    "2a": "Scarring/fibrosis",
    "2b": "Atelectasis/consolidation",
    "2c": "Ground-glass opacity",
    "2d": "Nodules/masses",
}


def _load(dataset: str):
    grids, counts = {}, {}
    for path in sorted(glob.glob(str(ROOT / dataset / "shard-*.npz"))):
        with np.load(path) as archive:
            for key in archive.files:
                organ = key.split("_", 1)[1]  # may carry an "@heldout" suffix
                if key.startswith("grid_"):
                    grids[organ] = grids.get(organ, 0) + archive[key]
                elif key.startswith("count_"):
                    counts[organ] = counts.get(organ, 0) + int(archive[key])
    tables = [
        pq.read_table(p)
        for p in sorted(glob.glob(str(ROOT / dataset / "shard-*.parquet")))
    ]
    tables = [t for t in tables if t.num_rows]
    rows = pa.concat_tables(tables).to_pylist() if tables else []
    return grids, counts, rows


def _cell_of(u: np.ndarray) -> np.ndarray:
    index = np.floor((u + EXTENT) / (2 * EXTENT) * GRID).astype(int)
    return np.clip(index, 0, GRID - 1)


def _scatter(cells: np.ndarray, weights: np.ndarray) -> np.ndarray:
    volume = np.zeros((GRID,) * 3)
    np.add.at(volume, (cells[:, 0], cells[:, 1], cells[:, 2]), weights)
    return volume


def _density(cells: np.ndarray, weights: np.ndarray, support: np.ndarray) -> np.ndarray:
    volume = gaussian_filter(_scatter(cells, weights), SMOOTH)
    volume = volume[support]
    total = volume.sum()
    return volume / total if total > 0 else volume


def _indices(p: np.ndarray, q: np.ndarray):
    keep = p > 0
    kl = float(np.sum(p[keep] * np.log(p[keep] / q[keep])))
    order = np.argsort(-(p / np.maximum(q, 1e-12)))
    mass, volume = np.cumsum(p[order]), np.cumsum(q[order])
    reached = np.searchsorted(mass, 0.5)
    f50 = float(volume[min(reached, len(volume) - 1)])
    return kl, 1.0 - 2.0 * f50


def _crossfit_gain(
    cells: np.ndarray,
    weights: np.ndarray,
    groups: np.ndarray,
    q: np.ndarray,
    support: np.ndarray,
    folds: int = 5,
    epsilon: float = 0.01,
    seed: int = 0,
) -> float:
    """Held-out log-likelihood gain over the organ prior, in nats per finding.

    The concentration index needs a large additive correction because a finite
    scatter of points looks concentrated by chance, and that correction turned out
    to leave an n-dependence of its own: the same anatomy scored +0.096 at n=240
    and +0.242 at n=1188.  Cross-fitting removes the problem at the source instead
    of subtracting it afterwards.  A density estimated on other patients is scored
    on held-out findings, so fitting noise *lowers* the statistic rather than
    raising it and there is no positive bias to correct.  Zero means the organ
    prior already explains where the finding falls; positive means real positional
    structure.

    The estimate is mixed with the prior at ``epsilon`` so a held-out finding in an
    empty cell gives a bounded penalty rather than minus infinity.
    """
    rng = np.random.default_rng(seed)
    unique = np.unique(groups)
    # group ids are strings, so shuffle their positions and deal those into folds
    assignment = {
        unique[j]: int(i % folds) for i, j in enumerate(rng.permutation(len(unique)))
    }
    fold_of = np.array([assignment[g] for g in groups])
    index = np.argwhere(support)
    lookup = -np.ones((GRID,) * 3, dtype=int)
    lookup[support] = np.arange(len(index))
    total, mass = 0.0, 0.0
    for fold in range(folds):
        train, test = fold_of != fold, fold_of == fold
        if train.sum() < 20 or test.sum() < 1:
            continue
        estimate = _density(cells[train], weights[train], support)
        estimate = (1 - epsilon) * estimate + epsilon * q
        flat = lookup[cells[test][:, 0], cells[test][:, 1], cells[test][:, 2]]
        valid = flat >= 0
        if not valid.any():
            continue
        ratio = np.log(estimate[flat[valid]] / q[flat[valid]])
        total += float(np.sum(ratio * weights[test][valid]))
        mass += float(np.sum(weights[test][valid]))
    return total / mass if mass > 0 else float("nan")


def _crossfit_pointwise(
    cells: np.ndarray,
    weights: np.ndarray,
    groups: np.ndarray,
    q: np.ndarray,
    support: np.ndarray,
    folds: int = 5,
    epsilon: float = 0.01,
    seed: int = 0,
) -> np.ndarray:
    """Per-instance positional typicality: log(p_hat / q) at each finding's own cell.

    Same construction as the family-level gain, but returned per finding instead of
    averaged.  The density is always fitted on *other* patients, so a finding never
    contributes to the estimate it is scored against.  Positive means the finding
    sits where findings of its kind usually sit.  This is the quantity to use for
    association tests against per-instance model outcomes.
    """
    rng = np.random.default_rng(seed)
    unique = np.unique(groups)
    assignment = {
        unique[j]: int(i % folds) for i, j in enumerate(rng.permutation(len(unique)))
    }
    fold_of = np.array([assignment[g] for g in groups])
    index = np.argwhere(support)
    lookup = -np.ones((GRID,) * 3, dtype=int)
    lookup[support] = np.arange(len(index))
    out = np.full(len(cells), np.nan)
    for fold in range(folds):
        train, test = fold_of != fold, fold_of == fold
        if train.sum() < 20 or not test.any():
            continue
        estimate = _density(cells[train], weights[train], support)
        estimate = (1 - epsilon) * estimate + epsilon * q
        flat = lookup[cells[test][:, 0], cells[test][:, 1], cells[test][:, 2]]
        valid = flat >= 0
        rows = np.flatnonzero(test)[valid]
        out[rows] = np.log(estimate[flat[valid]] / q[flat[valid]])
    return out


def _concentration_at(
    cells: np.ndarray,
    weights: np.ndarray,
    q: np.ndarray,
    support: np.ndarray,
    size: int,
    draws: int,
    seed: int,
):
    """Concentration recomputed at a common sample size, so families are comparable."""
    if len(cells) < size:
        return None
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(draws):
        pick = rng.choice(len(cells), size=size, replace=False)
        values.append(_indices(_density(cells[pick], weights[pick], support), q)[1])
    return float(np.mean(values))


def _index_at_n(
    cells: np.ndarray,
    weights: np.ndarray,
    groups: np.ndarray,
    q: np.ndarray,
    support: np.ndarray,
    size: int,
    draws: int,
    seed: int,
) -> dict | None:
    """Positional recurrence index: cross-fitted gain at a common sample size,
    minus a matched null at that same size.

    Both of the earlier statistics were n-dependent in opposite directions.  Raw
    concentration is inflated by sampling noise, badly at small n.  The
    cross-fitted gain is *deflated* by it instead -- a null scatter scores -0.60 at
    n=250 but only -0.03 at n=6000 -- because a density fitted on noise predicts
    held-out points worse than the prior does.  Neither can be compared between
    findings whose n differs by an order of magnitude, which here it does.

    Subsampling every finding to one common n removes the dependence rather than
    modelling it, and subtracting a null drawn at that same n puts zero at "no
    positional structure".  The cost is precision for the large families, which the
    averaging over draws partly buys back.
    """
    if len(cells) < size:
        return None
    rng = np.random.default_rng(seed)
    flat = np.argwhere(support)
    probability = q / q.sum()
    observed, null = [], []
    for draw in range(draws):
        pick = rng.choice(len(cells), size=size, replace=False)
        observed.append(
            _crossfit_gain(
                cells[pick], weights[pick], groups[pick], q, support, seed=seed + draw
            )
        )
        drawn = flat[rng.choice(len(flat), size=size, p=probability)]
        null.append(
            _crossfit_gain(
                drawn, weights[pick], groups[pick], q, support, seed=seed + draw
            )
        )
    observed, null = np.asarray(observed), np.asarray(null)
    finite = np.isfinite(observed) & np.isfinite(null)
    if not finite.any():
        return None
    difference = observed[finite] - null[finite]
    return {
        "n": size,
        "index": float(difference.mean()),
        "observed_gain": float(observed[finite].mean()),
        "null_gain": float(null[finite].mean()),
        "index_95ci": [
            float(np.percentile(difference, 2.5)),
            float(np.percentile(difference, 97.5)),
        ],
        "fraction_positive": float((difference > 0).mean()),
    }


def _analyse(
    u: np.ndarray,
    weights: np.ndarray,
    groups: np.ndarray,
    q: np.ndarray,
    support: np.ndarray,
    replicates: int,
    seed: int,
    args_null_draws: int = 3,
) -> dict:
    rng = np.random.default_rng(seed)
    cells = _cell_of(u)
    p = _density(cells, weights, support)
    kl, concentration = _indices(p, q)

    # matched null: same n, same weights, positions drawn from the organ itself
    flat = np.argwhere(support)
    probability = q / q.sum()
    null_kl, null_conc = [], []
    for _ in range(replicates):
        drawn = flat[rng.choice(len(flat), size=len(u), p=probability)]
        a, b = _indices(_density(drawn, weights, support), q)
        null_kl.append(a)
        null_conc.append(b)
    null_kl, null_conc = np.array(null_kl), np.array(null_conc)

    # Patient bootstrap.  Resampling with replacement duplicates positions, and a
    # concentration statistic reads duplicates as concentration, so the naive
    # bootstrap is biased upward -- badly enough that its interval sat entirely
    # above the point estimate.  Each replicate therefore gets its own matched
    # null with the identical duplication structure, and the interval is formed
    # on the *excess*, where that bias cancels.
    unique = np.unique(groups)
    boot_kl, boot_conc = [], []
    for _ in range(replicates):
        picked = rng.choice(unique, unique.size, replace=True)
        rows = np.concatenate([np.flatnonzero(groups == g) for g in picked])
        a, b = _indices(_density(cells[rows], weights[rows], support), q)
        inner_kl, inner_conc = [], []
        for _ in range(args_null_draws):
            # draw one null position per *original* finding, then apply the same
            # resampling index.  Drawing len(rows) independent points instead would
            # leave the null with no duplicates while the observed replicate is full
            # of them, and the duplication bias would survive the subtraction.
            base = flat[rng.choice(len(flat), size=len(u), p=probability)]
            c, d = _indices(_density(base[rows], weights[rows], support), q)
            inner_kl.append(c)
            inner_conc.append(d)
        boot_kl.append(a - float(np.mean(inner_kl)))
        boot_conc.append(b - float(np.mean(inner_conc)))

    gain = _crossfit_gain(cells, weights, groups, q, support, seed=seed)
    boot_gain = []
    for _ in range(replicates):
        picked = rng.choice(unique, unique.size, replace=True)
        rows = np.concatenate([np.flatnonzero(groups == g) for g in picked])
        boot_gain.append(
            _crossfit_gain(
                cells[rows], weights[rows], groups[rows], q, support, seed=seed
            )
        )
    boot_gain = np.array([g for g in boot_gain if np.isfinite(g)])

    return {
        "n_findings": int(len(u)),
        "n_patients": int(unique.size),
        "crossfit_gain_nats": float(gain),
        # bootstrap replicates hold ~63% of the distinct patients, so their density
        # is fitted on less data and their gain sits below the point estimate; use
        # the replicates for spread and centre on the point estimate
        "crossfit_gain_95ci": [
            float(gain + np.percentile(boot_gain, 2.5) - boot_gain.mean()),
            float(gain + np.percentile(boot_gain, 97.5) - boot_gain.mean()),
        ]
        if boot_gain.size
        else None,
        "recurrence_index_500": _index_at_n(
            cells, weights, groups, q, support, 500, 24, seed
        ),
        "recurrence_index_250": _index_at_n(
            cells, weights, groups, q, support, 250, 24, seed
        ),
        "recurrence_index_200": _index_at_n(
            cells, weights, groups, q, support, 200, 24, seed
        ),
        "concentration_at_250": _concentration_at(
            cells, weights, q, support, 250, 40, seed
        ),
        "concentration_at_500": _concentration_at(
            cells, weights, q, support, 500, 40, seed
        ),
        "kl_observed": kl,
        "kl_null_mean": float(null_kl.mean()),
        "kl_excess": float(kl - null_kl.mean()),
        # The bootstrap replicates carry duplicated patients, so their null has to
        # be duplication-matched and sits higher than the full-sample null.  That
        # makes the replicate excesses comparable with each other but not with the
        # point estimate, which is computed against the unduplicated null.  Use the
        # bootstrap for spread only and centre the interval on the point estimate.
        "kl_excess_95ci": [
            float(kl - null_kl.mean() + np.percentile(boot_kl, 2.5) - np.mean(boot_kl)),
            float(
                kl - null_kl.mean() + np.percentile(boot_kl, 97.5) - np.mean(boot_kl)
            ),
        ],
        "concentration": concentration,
        "concentration_null_mean": float(null_conc.mean()),
        "concentration_excess": float(concentration - null_conc.mean()),
        "concentration_excess_95ci": [
            float(
                concentration
                - null_conc.mean()
                + np.percentile(boot_conc, 2.5)
                - np.mean(boot_conc)
            ),
            float(
                concentration
                - null_conc.mean()
                + np.percentile(boot_conc, 97.5)
                - np.mean(boot_conc)
            ),
        ],
        "permutation_p": float((null_kl >= kl).mean()),
        "z_against_null": float((kl - null_kl.mean()) / max(null_kl.std(), 1e-12)),
    }


# Canonical orientation is RAS with ZYX arrays: +z cranial, +y anterior, +x the
# patient's right.  Kidneys are mirrored into a shared frame, so there the
# left-right axis means medial-lateral rather than patient left-right.
AXIS_LABELS = {
    "default": {
        "Coronal": ("R", "L", "cranial", "caudal"),
        "Axial": ("R", "L", "anterior", "posterior"),
    },
    "kidney": {
        "Coronal": ("medial", "lateral", "cranial", "caudal"),
        "Axial": ("medial", "lateral", "anterior", "posterior"),
    },
}


def _figure(
    organ: str,
    panels: list[tuple[str, np.ndarray]],
    q_volume: np.ndarray,
    q_support: np.ndarray,
    path: Path,
) -> None:
    """Generic organ outline with finding enrichment.

    Plotting raw finding density is close to useless: it is dominated by where the
    organ is thick, so every map just redraws the organ.  What answers the question
    is enrichment, log2(p/q) -- how much more or less often a finding appears at a
    location than that location's share of the organ would predict.  Zero is
    "as often as expected here", red a preferred site, blue an avoided one.

    Two extents are drawn and they are not the same thing.  The coloured cells are
    the analysis support, every cell reached by at least 5% of organs, which is why
    colour legitimately extends past the outlines.  The contours are silhouettes of
    the generic organ at 25/50/75% coverage.

    They are drawn on the *maximum* along the projection axis, not the mean.  A
    mean projection asks "what fraction of organs cover this column on average
    through its depth", which for a thin oblique organ never reaches 50% anywhere
    -- the pancreas had 1,298 cells above 0.5 in three dimensions and no 50%
    contour at all in projection.  The maximum asks "is there any depth at which
    half the organs cover this column", which is the silhouette a reader expects.
    """
    views = [("Coronal", 1), ("Axial", 0)]
    labels = AXIS_LABELS["kidney" if organ == "kidney" else "default"]
    figure, grid = plt.subplots(
        len(views),
        len(panels),
        squeeze=False,
        figsize=(3.0 * len(panels) + 0.8, 3.3 * len(views)),
    )
    span = (-EXTENT, EXTENT, -EXTENT, EXTENT)
    image = None
    for row, (view, axis) in enumerate(views):
        outline = q_volume.max(axis=axis)
        left, right, top, bottom = labels[view]
        for column, (title, enrichment) in enumerate(panels):
            ax = grid[row][column]
            weight = np.where(q_support, q_volume, 0.0).mean(axis=axis)
            projection = np.ma.masked_where(
                weight < 0.05 * weight.max(), enrichment.mean(axis=axis)
            )
            image = ax.imshow(
                projection,
                origin="lower",
                cmap="RdBu_r",
                vmin=-1.5,
                vmax=1.5,
                extent=span,
                aspect="equal",
                interpolation="bilinear",
            )
            ax.contour(
                np.linspace(-EXTENT, EXTENT, GRID),
                np.linspace(-EXTENT, EXTENT, GRID),
                outline,
                levels=[0.25, 0.5, 0.75],
                colors="black",
                linewidths=[0.5, 1.0, 1.6],
                alpha=0.85,
            )
            ax.invert_xaxis()  # radiological convention: patient right on the left
            if row == 0:
                ax.set_title(title, fontsize=8)
            ax.set_xticks([])
            ax.set_yticks([])
            for text, x, y, ha, va in (
                (left, 0.02, 0.5, "left", "center"),
                (right, 0.98, 0.5, "right", "center"),
                (top, 0.5, 0.98, "center", "top"),
                (bottom, 0.5, 0.02, "center", "bottom"),
            ):
                ax.text(
                    x,
                    y,
                    text,
                    transform=ax.transAxes,
                    fontsize=6.5,
                    ha=ha,
                    va=va,
                    color="0.25",
                    fontweight="bold",
                )
            if column == 0:
                ax.set_ylabel(view, fontsize=9)
    figure.suptitle(
        f"{DISPLAY[organ]}: where findings recur, relative to the organ itself",
        fontsize=10,
    )
    figure.tight_layout(rect=(0, 0.07, 1, 0.95))
    bar = figure.colorbar(
        image,
        ax=grid.ravel().tolist(),
        orientation="horizontal",
        fraction=0.045,
        pad=0.07,
        shrink=0.5,
    )
    bar.set_label(
        "$\\log_2$(finding density / organ occupancy);  0 = as often as expected\n"
        "contours = 25 / 50 / 75% of organs cover the column (thin to thick); "
        "colour = cells reached by $\\geq$5%, smoothed for display",
        fontsize=7,
    )
    figure.savefig(path, dpi=170, bbox_inches="tight")
    plt.close(figure)


def _js_divergence(a: np.ndarray, b: np.ndarray) -> float:
    mean = 0.5 * (a + b)

    def _term(x):
        keep = x > 0
        return float(np.sum(x[keep] * np.log(x[keep] / mean[keep])))

    return 0.5 * (_term(a) + _term(b))


def _laterality(
    members: list[dict], q: np.ndarray, support: np.ndarray, replicates: int, seed: int
) -> dict:
    """Do left and right kidneys differ once mirror symmetry is taken out?

    Instances are already mirrored into a shared medial-lateral frame, so any
    remaining difference between the sides is genuine asymmetry rather than
    handedness.  Pooling for the headline index buys power; this says what that
    pooling costs.
    """
    rng = np.random.default_rng(seed)
    sides = np.array([r["side"] for r in members])
    u = np.array([[r["u_z"], r["u_y"], r["u_x"]] for r in members])
    groups = np.array([r["group_id"] for r in members])
    _, inverse, count = np.unique(groups, return_inverse=True, return_counts=True)
    weights = 1.0 / count[inverse]
    cells = _cell_of(u)
    left, right = sides == "kidney_left", sides == "kidney_right"
    if left.sum() < 40 or right.sum() < 40:
        return {"status": "insufficient"}
    p_left = _density(cells[left], weights[left], support)
    p_right = _density(cells[right], weights[right], support)
    observed = _js_divergence(p_left, p_right)
    null = []
    for _ in range(replicates):
        shuffled = rng.permutation(sides)
        a = _density(
            cells[shuffled == "kidney_left"],
            weights[shuffled == "kidney_left"],
            support,
        )
        b = _density(
            cells[shuffled == "kidney_right"],
            weights[shuffled == "kidney_right"],
            support,
        )
        null.append(_js_divergence(a, b))
    null = np.array(null)
    return {
        "status": "tested",
        "n_left": int(left.sum()),
        "n_right": int(right.sum()),
        "js_divergence": float(observed),
        "js_null_mean": float(null.mean()),
        "js_excess": float(observed - null.mean()),
        "permutation_p": float((null >= observed).mean()),
        "concentration_excess_left": _analyse(
            u[left], weights[left], groups[left], q, support, replicates, seed
        )["concentration_excess"],
        "concentration_excess_right": _analyse(
            u[right], weights[right], groups[right], q, support, replicates, seed
        )["concentration_excess"],
    }


def run(args: argparse.Namespace) -> None:
    args.output = args.output / args.scope
    args.output.mkdir(parents=True, exist_ok=True)
    report = {
        "format": "ctjepa-v2-h5-organ-recurrence-v1",
        "grid": GRID,
        "extent": EXTENT,
        "smoothing_cells": SMOOTH,
        "q_floor": Q_FLOOR,
        "scope": args.scope,
        "organs": {},
        "findings": {},
        "kidney_laterality": {},
    }
    everything, typicality = [], {}
    for dataset in ("atlas", "rex"):
        grids, counts, rows = _load(dataset)
        everything.extend(rows)
        wanted = [
            o
            for o in grids
            if (o.endswith("@heldout") if args.scope == "heldout" else "@" not in o)
        ]
        for suffixed in sorted(wanted):
            organ = suffixed.split("@")[0]
            total, scans = grids[suffixed], counts[suffixed]
            occupancy = total / scans
            support = occupancy >= Q_FLOOR
            q = gaussian_filter(occupancy, SMOOTH)[support]
            q = q / q.sum()
            report["organs"][organ] = {
                "scans": int(scans),
                "support_cells": int(support.sum()),
                "mean_occupancy_in_support": float(occupancy[support].mean()),
            }
            members = [
                r
                for r in rows
                if r["organ"] == organ
                and (args.scope == "all" or r["unseen_cv_eligible"])
            ]
            panels = []
            for category in sorted({r["category"] for r in members}):
                selected = [r for r in members if r["category"] == category]
                if len(selected) < args.minimum:
                    continue
                u = np.array([[r["u_z"], r["u_y"], r["u_x"]] for r in selected])
                groups = np.array([r["group_id"] for r in selected])
                # one patient with many findings must not outvote a patient with one
                _, inverse, count = np.unique(
                    groups, return_inverse=True, return_counts=True
                )
                weights = 1.0 / count[inverse]
                entry = _analyse(
                    u, weights, groups, q, support, args.replicates, args.seed
                )
                volume = np.array([r["volume_mm3"] for r in selected])
                cuts = np.percentile(volume, [100 / 3, 200 / 3])
                entry["by_volume_tercile"] = []
                for tercile in range(3):
                    low = -np.inf if tercile == 0 else cuts[tercile - 1]
                    high = np.inf if tercile == 2 else cuts[tercile]
                    pick = (volume > low) & (volume <= high)
                    entry["by_volume_tercile"].append(
                        _analyse(
                            u[pick],
                            weights[pick],
                            groups[pick],
                            q,
                            support,
                            max(args.replicates // 4, 40),
                            args.seed,
                        )["concentration_excess"]
                        if pick.sum() >= args.minimum
                        else None
                    )
                entry["organ"], entry["display"] = (
                    organ,
                    CATEGORY.get(category, category),
                )
                entry["median_volume_cm3"] = float(np.median(volume) / 1000.0)
                report["findings"][f"{dataset}/{category}"] = entry
                # Display-only: the metrics use SMOOTH, but at small n a map at that
                # bandwidth is mostly empty cells and reads as uniformly blue rather
                # than showing where findings actually sit.  The figure therefore
                # uses a wider kernel; no reported number depends on it.
                display = gaussian_filter(
                    _scatter(_cell_of(u), weights), DISPLAY_SMOOTH
                )[support]
                display = display / display.sum()
                pointwise = _crossfit_pointwise(
                    _cell_of(u), weights, groups, q, support, seed=args.seed
                )
                for member, value in zip(selected, pointwise):
                    typicality[(member["dataset"], member["entity_id"])] = float(value)
                q_display = gaussian_filter(occupancy, DISPLAY_SMOOTH)[support]
                q_display = q_display / q_display.sum()
                enrichment = np.zeros((GRID,) * 3)
                enrichment[support] = np.log2(
                    np.maximum(display, 1e-9) / np.maximum(q_display, 1e-9)
                )
                panels.append((CATEGORY.get(category, category), enrichment))
            if organ == "kidney" and members:
                report["kidney_laterality"] = _laterality(
                    members, q, support, args.replicates, args.seed
                )
            if panels:
                _figure(
                    organ,
                    panels,
                    occupancy,
                    support,
                    args.output / f"recurrence_{organ}.png",
                )

    for row in everything:
        row["positional_typicality"] = typicality.get(
            (row["dataset"], row["entity_id"])
        )
    everything = [r for r in everything if r["positional_typicality"] is not None]
    pq.write_table(
        pa.Table.from_pylist(everything),
        args.output / "organ_frame_instances.parquet",
        compression="zstd",
    )
    (args.output / "organ_recurrence.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n"
    )

    def _key(item):
        entry = item[1]["recurrence_index_500"] or item[1]["recurrence_index_200"]
        return -(entry["index"] if entry else -9)

    print(
        "%-28s %-9s %6s %6s | %-26s | %-26s"
        % (
            "finding",
            "organ",
            "n",
            "pat",
            "recurrence index @n=500",
            "recurrence index @n=200",
        )
    )
    for key, e in sorted(report["findings"].items(), key=_key):
        cells = []
        for field in ("recurrence_index_500", "recurrence_index_200"):
            entry = e[field]
            cells.append(
                "%+.4f [%+.4f, %+.4f]" % (entry["index"], *entry["index_95ci"])
                if entry
                else "        --"
            )
        print(
            "%-28s %-9s %6d %6d | %-26s | %-26s"
            % (e["display"], e["organ"], e["n_findings"], e["n_patients"], *cells)
        )
    print("\nwrote", args.output / "organ_recurrence.json")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--replicates", type=int, default=200)
    parser.add_argument("--minimum", type=int, default=40)
    parser.add_argument("--seed", type=int, default=20260902)
    parser.add_argument(
        "--scope",
        choices=("heldout", "all"),
        default="heldout",
        help="heldout keeps only scans absent from pretraining "
        "(AbdomenAtlas unseen_cv_eligible; every ReX scan "
        "qualifies, since corrected_pretrain is False for all "
        "950). 'all' adds the 7,333 AbdomenAtlas pretraining "
        "scans and leaves ReX unchanged.",
    )
    run(parser.parse_args())


if __name__ == "__main__":
    main()
