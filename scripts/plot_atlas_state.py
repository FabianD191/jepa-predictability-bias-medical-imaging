#!/usr/bin/env python3
"""Manuscript figure: AbdomenAtlas token representation, anatomy against organ state.

Left, the frozen token space coloured by anatomical structure.  Right, for each of
the three AbdomenAtlas lesion families, the same organ-state embedding twice: once
by token state, once by what a model that never sees the image believes.

Token state uses one continuous scale rather than three flat classes.  Healthy
organ tokens are green.  Diseased organ tokens run on `copper`, ranked by how much
of the token the finding fills within that family, with every zero-fill token
pinned at the bottom of the scale.  So a reader can separate healthy organ from
diseased organ, and within the diseased organ see where the finding's own tokens
sit, in one panel.

The companion panel is the acquisition arm's out-of-fold score on `BrBG_r`, whose
green-to-brown run matches the state panel's green-to-copper: green is where
protocol alone says "healthy", brown where it says "diseased".  Where that panel
is organised, the state panel's separation is not evidence about tissue.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from ctjepa.evaluation.pack import EmbeddingPack
from matplotlib.lines import Line2D

from scripts.anatomy_umap_helpers import COLOUR, GROUPS, PACKS, _anatomy_points, _embed

FRAMES = Path("data/analysis/organ-recurrence/atlas")
ORGAN_OF = {
    "kidney_lesion": ("kidney_left", "kidney_right"),
    "liver_lesion": ("liver",),
    "pancreatic_lesion": ("pancreas",),
}
LR_AXIS = 2  # canonical RAS with ZYX arrays: axis 2 is left-right
HEALTHY_COLOUR = "#2166ac"
SIDE_COLOUR = {"kidney_left": "#8c510a", "kidney_right": "#01665e"}

OUTPUT = Path("results/evaluation/anatomy")
ATLAS = [
    ("kidney_lesion", "Kidney lesion"),
    ("liver_lesion", "Liver lesion"),
    ("pancreatic_lesion", "Pancreatic lesion"),
]


def _load_frames() -> dict[tuple[str, str], dict]:
    import glob

    import pyarrow as pa
    import pyarrow.parquet as pq

    tables = [
        pq.read_table(path)
        for path in sorted(glob.glob(str(FRAMES / "frames-*.parquet")))
    ]
    tables = [t for t in tables if t.num_rows]
    if not tables:
        return {}
    return {
        (row["sample_id"], row["organ"]): row
        for row in pa.concat_tables(tables).to_pylist()
    }


def _organ_rgb(points_meta, frames) -> np.ndarray:
    """Colour each token by where it sits inside its own organ.

    The organ frame is the one H5 uses: the organ's voxel centroid and per-axis
    standard deviation, so a coordinate means the same thing across patients
    without registering anything.  Red carries medial-lateral, green
    anterior-posterior, blue cranio-caudal, each squashed from roughly +/-2.5
    standard deviations into the unit interval.

    Right kidneys are mirrored onto the left as in H5, which makes the red channel
    medial-lateral rather than patient left-right.  A consequence worth stating:
    because every organ instance is centred on itself, this colouring shows
    position *within* an organ and cannot distinguish the left kidney from the
    right one.
    """
    rgb = np.full((len(points_meta), 3), np.nan)
    for index, (sample_id, organ, coord_xyz) in enumerate(points_meta):
        frame = frames.get((sample_id, organ))
        if frame is None:
            continue
        token_zyx = np.asarray([coord_xyz[2], coord_xyz[1], coord_xyz[0]], dtype=float)
        centre = np.asarray([frame["centre_z"], frame["centre_y"], frame["centre_x"]])
        scale = np.asarray([frame["scale_z"], frame["scale_y"], frame["scale_x"]])
        u = (token_zyx - centre) / np.maximum(scale, 1e-6)
        if organ == "kidney_right":
            u[LR_AXIS] = -u[LR_AXIS]
        squashed = np.clip(u / 5.0 + 0.5, 0.0, 1.0)
        rgb[index] = [squashed[2], squashed[1], squashed[0]]  # R lateral, G AP, B CC
    return rgb


def _fill_shade(state: np.ndarray, fill: np.ndarray) -> np.ndarray:
    """Rank diseased-organ tokens by fill; zero-fill tokens pin to the bottom."""
    shade = np.zeros(fill.size)
    diseased = state > 0
    filled = diseased & (fill > 0)
    if filled.any():
        ranks = fill[filled].argsort().argsort().astype(float)
        shade[filled] = 0.08 + 0.92 * ranks / max(ranks.max(), 1.0)
    # zero-fill diseased tokens stay at 0, which is copper's dark end -- the same
    # place the sibling figure puts "no finding in this token"
    return shade


def run(args: argparse.Namespace) -> None:
    from ctjepa.evaluation.mil_localization_data import AnatomyTokenStore

    from scripts.token_state import ANATOMY

    metrics = json.loads((args.output / "e2_organ_state.json").read_text())["families"]
    frames = _load_frames()
    organ_names = json.loads((ANATOMY / "manifest.json").read_text())["organ_names"]
    points, colours, names = _anatomy_points(args)
    pack = EmbeddingPack(PACKS["atlas"])

    panels = []
    for family, display in ATLAS:
        path = args.output / f"state_umap_atlas_{family}.npz"
        if not path.is_file():
            print(f"missing {path}")
            continue
        with np.load(path, allow_pickle=True) as archive:
            encoder, state = archive["encoder"], archive["state"]
            fill, acquisition = archive["fill"], archive["acquisition_score"]
            has_identity = "sample_id" in archive.files
            sample_of = archive["sample_id"] if has_identity else None
            token_of = archive["token_index"] if has_identity else None
        rows = np.arange(encoder.shape[0])
        if encoder.shape[0] > args.cap:
            rows = np.random.default_rng(args.seed).choice(
                encoder.shape[0], args.cap, replace=False
            )
        encoder, state, fill, acquisition = (
            encoder[rows],
            state[rows],
            fill[rows],
            acquisition[rows],
        )
        rgb = side = None
        if has_identity:
            wanted = sorted({str(v) for v in sample_of[rows]})
            store = AnatomyTokenStore(ANATOMY, wanted_ids=wanted)
            meta = []
            for sample_id, token in zip(sample_of[rows], token_of[rows]):
                sample_id = str(sample_id)
                labels = store.labels.get(sample_id)
                organ = None
                if labels is not None and int(token) < len(labels):
                    value = int(labels[int(token)])
                    if 0 < value <= len(organ_names):
                        candidate = organ_names[value - 1]
                        if candidate in ORGAN_OF[family]:
                            organ = candidate
                if organ is None:
                    organ = ORGAN_OF[family][0]
                meta.append(
                    (
                        sample_id,
                        organ,
                        np.asarray(pack.coords_mm(sample_id))[int(token)],
                    )
                )
            rgb = _organ_rgb(meta, frames)
            side = np.asarray([m[1] for m in meta])
        print(f"{family}: UMAP on {encoder.shape[0]} tokens", flush=True)
        panels.append(
            {
                "display": display,
                "points": _embed(encoder, args.seed),
                "state": state,
                "shade": _fill_shade(state, fill),
                "acquisition": acquisition,
                "rgb": rgb,
                "side": side,
                "family": family,
                "metrics": metrics.get(f"atlas/{family}", {}),
            }
        )

    figure = plt.figure(figsize=(20.5, 9.8))
    outer = figure.add_gridspec(1, 2, width_ratios=[0.86, 1.55], wspace=0.09)
    ax = figure.add_subplot(outer[0, 0])
    for value in sorted(set(colours.tolist())):
        rows_of = colours == value
        name = organ_names[value - 1]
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
    ax.set_title("Anatomy: 15 structures", fontsize=12)
    # one legend column per anatomical region, each headed by the region name, so a
    # reader can check group membership without matching hues by eye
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

    inner = outer[0, 1].subgridspec(3, 3, hspace=0.30, wspace=0.10)
    state_dots = None
    for index, panel in enumerate(panels):
        state_ax = figure.add_subplot(inner[index, 0])
        position_ax = figure.add_subplot(inner[index, 1])
        # the third column carries side identity, which only the paired organ has
        side_ax = figure.add_subplot(inner[index, 2])
        healthy = panel["state"] == 0
        diseased = ~healthy
        empty = diseased & (panel["shade"] <= 0)
        filled = diseased & (panel["shade"] > 0)
        # The two large populations are healthy tokens and diseased tokens holding no
        # finding, so those two must be the most separable colours in the panel.
        # 'cool' failed that: its cyan low end sat next to the green healthy dots.
        # Blue against a warm yellow-to-red ramp is the standard maximal opposition
        # and keeps the fill ranking legible inside the diseased pool.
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
        if panel["side"] is not None and panel["family"] == "kidney_lesion":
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
            side_ax.legend(
                markerscale=5,
                fontsize=7.5,
                frameon=False,
                ncol=2,
                loc="upper center",
                bbox_to_anchor=(0.5, -0.02),
            )
        else:
            side_ax.axis("off")
        if panel["rgb"] is not None:
            usable = np.isfinite(panel["rgb"]).all(axis=1)
            position_ax.scatter(
                panel["points"][usable, 0],
                panel["points"][usable, 1],
                s=2.0,
                alpha=0.75,
                c=panel["rgb"][usable],
                linewidths=0,
            )
        else:
            position_ax.text(
                0.5,
                0.5,
                "organ frames unavailable",
                ha="center",
                va="center",
                fontsize=8,
                transform=position_ax.transAxes,
            )
        state_ax.set_ylabel(panel["display"], fontsize=10)
        for axis in (state_ax, position_ax):
            axis.set_xticks([])
            axis.set_yticks([])
            axis.set_aspect("auto")
        if side_ax.axison:
            side_ax.set_xticks([])
            side_ax.set_yticks([])
            side_ax.set_aspect("auto")
        if index == 0:
            state_ax.set_title("token state", fontsize=10)
            position_ax.set_title("position within the organ", fontsize=10)
            side_ax.set_title("organ side (paired organs only)", fontsize=10)

    # colour bars sit under the panel block rather than beside it, where they were
    # overlapping the neighbouring map
    if state_dots is not None:
        bar = figure.colorbar(
            state_dots,
            ax=[figure.axes[i] for i in (1, 4, 7)],
            orientation="horizontal",
            fraction=0.030,
            pad=0.10,
            shrink=0.85,
            aspect=32,
        )
        bar.set_label(
            "diseased organ, ranked by token fill within family;\n"
            "pale end = a diseased organ token with no finding in it",
            fontsize=7.5,
        )
    position_axes = [figure.axes[i] for i in (2, 5, 8)]
    guide = figure.add_axes(
        [
            position_axes[-1].get_position().x0,
            position_axes[-1].get_position().y0 - 0.085,
            position_axes[-1].get_position().width,
            0.030,
        ]
    )
    # one row per channel: a single red ramp implied the colour was one-dimensional
    gradient = np.zeros((3, 256, 3))
    for channel in range(3):
        gradient[channel, :, channel] = np.linspace(0, 1, 256)
    guide.imshow(gradient, aspect="auto")
    guide.set_xticks([])
    guide.set_yticks([0, 1, 2])
    # +x is the patient's right (the right kidney's centroid sits 137 mm higher in x
    # than the left across 8,956 scans).  Liver and pancreas are unmirrored, so red
    # runs left to right; the kidney frame is mirrored, which turns that same axis
    # into lateral-to-medial.  Both directions were inverted in an earlier version.
    guide.set_yticklabels(
        ["left \u2192 right", "post. \u2192 ant.", "caudal \u2192 cranial"],
        fontsize=6.5,
    )
    guide.set_xlabel(
        "token position within its own organ, one channel per axis;\n"
        "kidney frames are mirrored, so red reads lateral $\\rightarrow$ medial there",
        fontsize=7.5,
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
                label="healthy organ token",
            )
        ],
        loc="lower left",
        bbox_to_anchor=(0.40, 0.005),
        fontsize=9,
        frameon=False,
    )
    figure.suptitle(
        "AbdomenAtlas: anatomy is organised; healthy and diseased organs are not "
        "separated by tissue alone",
        fontsize=13,
    )
    for suffix in ("png", "pdf"):
        figure.savefig(
            args.output / f"umap_atlas_organ_state.{suffix}",
            dpi=165,
            bbox_inches="tight",
        )
    plt.close(figure)
    print("wrote", args.output / "umap_atlas_organ_state.pdf")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--cap", type=int, default=12000)
    parser.add_argument("--per-class", type=int, default=3000)
    parser.add_argument("--per-scan", type=int, default=12)
    parser.add_argument("--seed", type=int, default=20260908)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
