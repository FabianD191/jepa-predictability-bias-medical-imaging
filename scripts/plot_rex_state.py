#!/usr/bin/env python3
"""Appendix figure: ReXGroundingCT lung tokens against report-normal CT-RATE lungs.

Mirrors the AbdomenAtlas figure.  Left, the CT-RATE token representation coloured
by anatomical structure.  Right, per ReX finding family: token state, position
within the lung, and which lung.

The lung frame spans both lungs rather than one organ instance, so unlike the
per-kidney frames its left-right axis separates the sides -- which is why the side
panel is a check on the position panel here rather than extra information.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from scripts.anatomy_umap_helpers import COLOUR, GROUPS, _embed
from scripts.plot_atlas_state import HEALTHY_COLOUR, _fill_shade

OUTPUT = Path("results/evaluation/anatomy")
ANATOMY = Path("data/evaluation/manuscript/token-labels/ct_rate")
CTRATE_PACK = Path("data/evaluation/manuscript/packs/ct_rate")
FAMILIES = [
    ("2a", "Scarring/fibrosis"),
    ("2b", "Atelectasis/consolidation"),
    ("2c", "Ground-glass opacity"),
    ("2d", "Nodules/masses"),
]
SIDE_COLOUR = {"lung_left": "#8c510a", "lung_right": "#01665e"}


def _anatomy(args):
    from ctjepa.evaluation.mil_localization_data import AnatomyTokenStore
    from ctjepa.evaluation.pack import EmbeddingPack

    names = json.loads((ANATOMY / "manifest.json").read_text())["organ_names"]
    available = json.loads((ANATOMY / "manifest.json").read_text())["completed"]
    rng = np.random.default_rng(args.seed)
    chosen = list(available)[: args.anatomy_scans]
    store = AnatomyTokenStore(ANATOMY, wanted_ids=chosen)
    pack = EmbeddingPack(CTRATE_PACK)
    buckets: dict[int, list[np.ndarray]] = {}
    for sample_id in chosen:
        if sample_id not in pack or sample_id not in store.labels:
            continue
        labels = np.asarray(store.labels[sample_id])
        tokens = np.asarray(pack.tokens(sample_id), dtype=np.float32)
        if labels.shape[0] != tokens.shape[0]:
            continue
        for value in np.unique(labels):
            if value == 0 or value - 1 >= len(names):
                continue
            rows = np.flatnonzero(labels == value)
            if rows.size > args.per_scan:
                rows = rng.choice(rows, args.per_scan, replace=False)
            buckets.setdefault(int(value), []).append(tokens[rows])
    features, colours = [], []
    for value, blocks in sorted(buckets.items()):
        stacked = np.concatenate(blocks)
        if stacked.shape[0] > args.per_class:
            stacked = stacked[
                rng.choice(stacked.shape[0], args.per_class, replace=False)
            ]
        features.append(stacked)
        colours.append(np.full(stacked.shape[0], value))
    features, colours = np.concatenate(features), np.concatenate(colours)
    print(f"CT-RATE anatomy UMAP on {features.shape[0]} tokens", flush=True)
    return _embed(features, args.seed), colours, names


def run(args: argparse.Namespace) -> None:
    points, colours, names = _anatomy(args)
    panels = []
    for family, display in FAMILIES:
        path = args.output / f"rex_state_umap_{family}.npz"
        if not path.is_file():
            print("missing", path)
            continue
        with np.load(path, allow_pickle=True) as archive:
            encoder, state = archive["encoder"], archive["state"]
            fill, side, u = archive["fill"], archive["side"], archive["u"]
        rows = np.arange(encoder.shape[0])
        if encoder.shape[0] > args.cap:
            rows = np.random.default_rng(args.seed).choice(
                encoder.shape[0], args.cap, replace=False
            )
        encoder, state, fill, side, u = (
            encoder[rows],
            state[rows],
            fill[rows],
            side[rows],
            u[rows],
        )
        # same convention as the Atlas figure: one colour channel per anatomical axis
        rgb = np.clip(np.column_stack([u[:, 2], u[:, 1], u[:, 0]]) / 5.0 + 0.5, 0, 1)
        print(f"{family}: UMAP on {encoder.shape[0]} tokens", flush=True)
        panels.append(
            {
                "display": display,
                "points": _embed(encoder, args.seed),
                "state": state,
                "shade": _fill_shade(state, fill),
                "rgb": rgb,
                "side": side,
            }
        )

    figure = plt.figure(figsize=(20.5, 12.0))
    outer = figure.add_gridspec(1, 2, width_ratios=[0.86, 1.55], wspace=0.09)
    ax = figure.add_subplot(outer[0, 0])
    for value in sorted(set(colours.tolist())):
        rows_of = colours == value
        name = names[value - 1]
        ax.scatter(
            points[rows_of, 0],
            points[rows_of, 1],
            s=2.2,
            alpha=0.6,
            color=COLOUR.get(name, "#999999"),
            label=name,
            linewidths=0,
        )
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title("Anatomy: 15 structures (CT-RATE)", fontsize=12)
    blank = Line2D([], [], linestyle="", marker="")
    height = max(len(members) for _, members in GROUPS) + 1
    handles, labels = [], []
    for region, members in GROUPS:
        handles.append(blank)
        labels.append(f"$\\bf{{{region}}}$")
        for name, colour in members:
            handles.append(
                Line2D([], [], marker="o", linestyle="", color=colour, markersize=5)
            )
            labels.append(name.replace("_", " "))
        for _ in range(height - len(members) - 1):
            handles.append(blank)
            labels.append("")
    ax.legend(
        handles,
        labels,
        fontsize=7.5,
        loc="upper left",
        bbox_to_anchor=(0.0, -0.02),
        ncol=len(GROUPS),
        frameon=False,
        handletextpad=0.4,
        columnspacing=1.0,
        labelspacing=0.35,
    )

    inner = outer[0, 1].subgridspec(len(panels), 3, hspace=0.30, wspace=0.10)
    state_dots = None
    for index, panel in enumerate(panels):
        state_ax = figure.add_subplot(inner[index, 0])
        position_ax = figure.add_subplot(inner[index, 1])
        side_ax = figure.add_subplot(inner[index, 2])
        healthy = panel["state"] == 0
        empty = (~healthy) & (panel["shade"] <= 0)
        filled = (~healthy) & (panel["shade"] > 0)
        warm = plt.get_cmap("YlOrRd")
        state_ax.scatter(
            panel["points"][empty, 0],
            panel["points"][empty, 1],
            s=2.0,
            alpha=0.5,
            color=warm(0.38),
            linewidths=0,
            zorder=1,
        )  # 0.12 is almost white on
        # white and made the larger of the two pools invisible
        state_ax.scatter(
            panel["points"][healthy, 0],
            panel["points"][healthy, 1],
            s=2.0,
            alpha=0.5,
            color=HEALTHY_COLOUR,
            linewidths=0,
            zorder=2,
        )
        state_dots = state_ax.scatter(
            panel["points"][filled, 0],
            panel["points"][filled, 1],
            s=2.6,
            alpha=0.9,
            c=panel["shade"][filled],
            cmap="YlOrRd",
            vmin=0,
            vmax=1,
            linewidths=0,
            zorder=3,
        )
        position_ax.scatter(
            panel["points"][:, 0],
            panel["points"][:, 1],
            s=2.0,
            alpha=0.75,
            c=panel["rgb"],
            linewidths=0,
        )
        for name, colour in SIDE_COLOUR.items():
            rows_of = panel["side"] == name
            if rows_of.any():
                side_ax.scatter(
                    panel["points"][rows_of, 0],
                    panel["points"][rows_of, 1],
                    s=2.0,
                    alpha=0.55,
                    color=colour,
                    linewidths=0,
                    label=name.replace("_", " "),
                )
        if index == len(panels) - 1:
            side_ax.legend(
                markerscale=5,
                fontsize=7.5,
                frameon=False,
                ncol=2,
                loc="upper center",
                bbox_to_anchor=(0.5, -0.02),
            )
        state_ax.set_ylabel(panel["display"], fontsize=9)
        for axis in (state_ax, position_ax, side_ax):
            axis.set_xticks([])
            axis.set_yticks([])
            axis.set_aspect("auto")
        if index == 0:
            state_ax.set_title("token state", fontsize=10)
            position_ax.set_title("position within the lungs", fontsize=10)
            side_ax.set_title("which lung", fontsize=10)

    offset = 1
    if state_dots is not None:
        bar = figure.colorbar(
            state_dots,
            ax=[figure.axes[offset + 3 * i] for i in range(len(panels))],
            orientation="horizontal",
            fraction=0.030,
            pad=0.09,
            shrink=0.85,
            aspect=32,
        )
        bar.set_label(
            "diseased lung, ranked by token fill within family;\n"
            "pale end = a diseased-lung token with no finding in it",
            fontsize=7.5,
        )
    position_axes = [figure.axes[offset + 3 * i + 1] for i in range(len(panels))]
    guide = figure.add_axes(
        [
            position_axes[-1].get_position().x0,
            position_axes[-1].get_position().y0 - 0.075,
            position_axes[-1].get_position().width,
            0.026,
        ]
    )
    gradient = np.zeros((3, 256, 3))
    for channel in range(3):
        gradient[channel, :, channel] = np.linspace(0, 1, 256)
    guide.imshow(gradient, aspect="auto")
    guide.set_xticks([])
    guide.set_yticks([0, 1, 2])
    # Verified against the segmentation rather than assumed: the top decile of u_x is
    # 100% lung_right and the bottom decile 100% lung_left, so +x is the patient's
    # right and red increases left-to-right.  The label was inverted before.
    guide.set_yticklabels(
        ["left \u2192 right", "post. \u2192 ant.", "caudal \u2192 cranial"],
        fontsize=6.5,
    )
    guide.set_xlabel(
        "token position in the whole-lung frame, one channel per axis", fontsize=7.5
    )
    figure.legend(
        handles=[
            Line2D(
                [],
                [],
                marker="o",
                linestyle="",
                color=HEALTHY_COLOUR,
                markersize=6,
                label="report-normal lung token",
            )
        ],
        loc="lower left",
        bbox_to_anchor=(0.40, 0.005),
        fontsize=9,
        frameon=False,
    )
    figure.suptitle(
        "ReXGroundingCT against report-normal CT-RATE lungs: the same picture "
        "as the abdomen",
        fontsize=13,
    )
    for suffix in ("png", "pdf"):
        figure.savefig(
            args.output / f"umap_rex_organ_state.{suffix}", dpi=165, bbox_inches="tight"
        )
    plt.close(figure)
    print("wrote", args.output / "umap_rex_organ_state.pdf")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--cap", type=int, default=12000)
    parser.add_argument("--per-class", type=int, default=3000)
    parser.add_argument("--per-scan", type=int, default=12)
    parser.add_argument("--anatomy-scans", type=int, default=900)
    parser.add_argument("--seed", type=int, default=20260909)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
