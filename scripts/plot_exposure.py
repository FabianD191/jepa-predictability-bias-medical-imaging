#!/usr/bin/env python3
"""Reproduce the seven-family E3 figure from saved production-mask events.

    python scripts/plot_exposure.py
    python scripts/plot_exposure.py --recompute --bootstrap 2000

First run validates source hashes and computes percentile CIs by resampling
whole ATLAS case/study groups or ReX patients. Subsequent runs use the small
cached statistics file for quick layout edits. No model or mask replay runs.
Dependencies: numpy, scipy, pyarrow, matplotlib.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pyarrow.parquet as pq
from matplotlib.patches import Patch
from scipy.sparse import coo_matrix

REPO = Path(__file__).resolve().parents[1]
RUN = REPO / "results/evaluation"
DEFAULT_OUTPUT = RUN / "phase3_manuscript/figures"
DEFAULT_RAW = Path("data/replay/e3a")
FAMILIES = [
    ("atlas", "kidney_lesion", "Kidney lesions", 0),
    ("atlas", "liver_lesion", "Liver lesions", 1),
    ("atlas", "pancreatic_lesion", "Pancreatic lesions", 2),
    ("rex", "2a", "Scarring / fibrosis", 3.8),
    ("rex", "2b", "Atelectasis / consolidation", 4.8),
    ("rex", "2c", "Ground-glass opacity", 5.8),
    ("rex", "2d", "Nodules / masses", 6.8),
]
PROTOCOLS = {"atlas": "exhaustive_segmentation", "rex": "partial_representative_max3"}
METRICS = {"any": "nearest_visible_mm", "same": "nearest_visible_same_organ_mm"}
COLORS = {
    "visible": "#2A9274",
    "partial": "#E7A448",
    "hidden": "#C95559",
    "any": "#437BA5",
    "same": "#8C72A6",
}
FORMAT = "ctjepa-v3-e3-figure-v1"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check(condition, message):
    if not condition:
        raise ValueError(message)


def bootstrap_medians(arrays, group_ids, groups, weights):
    """Exact pooled-event medians under integer cluster multiplicities.

    Sparse histograms preserve every distinct float32 value (no binning).
    Averaging the two central order statistics matches numpy.median, including
    even sample sizes. The same group draws are used for both distance types.
    """
    values = np.concatenate(arrays)
    check(len(values) > 0 and np.isfinite(values).all(), "Invalid raw distances")
    unique, inverse = np.unique(values, return_inverse=True)
    columns = np.concatenate(
        [np.full(len(a), groups[g], dtype=np.int32) for a, g in zip(arrays, group_ids)]
    )
    counts = coo_matrix(
        (np.ones(len(values), dtype=np.int64), (inverse, columns)),
        shape=(len(unique), len(groups)),
    ).tocsr()
    samples = []
    for start in range(0, len(weights), 32):
        cumulative = np.cumsum(counts @ weights[start : start + 32].T, axis=0)
        n = cumulative[-1]
        check(np.all(n > 0), "Empty bootstrap distance sample")
        low = np.argmax(cumulative >= ((n - 1) // 2 + 1)[None, :], axis=0)
        high = np.argmax(cumulative >= (n // 2 + 1)[None, :], axis=0)
        samples.extend((unique[low].astype(float) + unique[high].astype(float)) / 2)
    # Independent expanded-event check verifies sparse weighted order statistics.
    for b in range(min(3, len(weights))):
        expanded = np.concatenate(
            [np.tile(a, int(weights[b, groups[g]])) for a, g in zip(arrays, group_ids)]
        )
        check(
            np.isclose(samples[b], np.median(expanded.astype(float)), atol=1e-12),
            "Weighted bootstrap disagrees with explicit resampling",
        )
    return {
        "events": len(values),
        "median": float(np.median(values.astype(float))),
        "q25": float(np.percentile(values.astype(float), 25)),
        "q75": float(np.percentile(values.astype(float), 75)),
        "ci95": np.percentile(samples, [2.5, 97.5]).tolist(),
    }


def analyze(args, report, legacy, source_hashes):
    columns = [
        "entity_id",
        "group_id",
        "category",
        "region_kind",
        "annotation_scope",
        "replays",
        "voxels_after_crop",
        "state_counts_json",
        "support_name",
        *[prefix + "_f32" for prefix in METRICS.values()],
    ]
    output = {
        "format": FORMAT,
        "source_hashes": source_hashes,
        "bootstrap_replicates": args.bootstrap,
        "seed": args.seed,
        "interval": "pointwise 95% percentile cluster bootstrap of pooled event median",
        "conditioning": "one frozen spatial draw per scan; no crop or mask resampling",
        "distance_pairing": "same-organ distances omit unavailable context; event IDs are not saved",
        "families": [],
        "raw_sources": [],
    }
    for dataset in ("atlas", "rex"):
        rows = []
        file_records = {
            Path(x["path"]).name: x
            for x in legacy["files"]
            if f"/{dataset}/entities/" in x["path"]
        }
        expected_parts = 128 if dataset == "atlas" else 64
        check(len(file_records) == expected_parts, "Unexpected raw source inventory")
        for name, record in sorted(file_records.items()):
            path = args.raw_root / dataset / "entities" / name
            sha = digest(path)
            check(sha == record["sha256"], f"Raw E3a hash mismatch: {path}")
            metadata = json.loads(
                pq.ParquetFile(path).schema_arrow.metadata[b"ctjepa_phase3_e3a"]
            )
            check(
                metadata["replays_per_scan"] == 1600 and metadata["dataset"] == dataset,
                "Raw replay metadata mismatch",
            )
            local = pq.read_table(path, columns=columns).to_pylist()
            rows.extend(
                x
                for x in local
                if x["region_kind"] == "pathology"
                and x["annotation_scope"] == PROTOCOLS[dataset]
            )
            output["raw_sources"].append({"path": str(path), "sha256": sha})
        print(
            f"Validated {dataset}: {len(file_records)} original entity parts",
            flush=True,
        )
        for ds, category, label, _ in FAMILIES:
            if ds != dataset:
                continue
            local = sorted(
                (x for x in rows if x["category"] == category),
                key=lambda x: x["entity_id"],
            )
            ref = report["datasets"][dataset]["categories"][category]
            check(len(local) == ref["regions"], f"Region count mismatch: {category}")
            check(
                len({x["entity_id"] for x in local}) == len(local), "Duplicate entities"
            )
            check(all(x["replays"] == 1600 for x in local), "Unexpected replay count")
            retained = sum(x["voxels_after_crop"] > 0 for x in local)
            check(retained == ref["crop_retained_regions"], "Crop-retention mismatch")
            groups = {
                g: i for i, g in enumerate(sorted({x["group_id"] for x in local}))
            }
            seed = (
                args.seed
                + int.from_bytes(
                    hashlib.sha256(f"{dataset}/{category}".encode()).digest()[:4],
                    "little",
                )
            ) % 2**32
            rng = np.random.default_rng(seed)
            weights = rng.multinomial(
                len(groups), np.full(len(groups), 1 / len(groups)), size=args.bootstrap
            )
            states = Counter()
            for x in local:
                counts = json.loads(x["state_counts_json"])
                check(sum(counts.values()) == 1600, "Invalid event total")
                states.update(counts)
            check(
                states["fully_hidden_untargeted"] == 0,
                "Three-state stack no longer exhaustive",
            )
            n = sum(states.values()) - states["crop_excluded"]
            fractions = {
                key: states[state] / n
                for key, state in [
                    ("visible", "fully_visible"),
                    ("partial", "partially_visible"),
                    ("hidden", "fully_hidden_targeted"),
                ]
            }
            check(np.isclose(sum(fractions.values()), 1), "States do not sum to one")
            for key, field in [
                ("visible", "p_fully_visible_given_crop_retained"),
                ("partial", "p_partially_visible_given_crop_retained"),
                ("hidden", "p_fully_hidden_targeted_given_crop_retained"),
            ]:
                check(
                    np.isclose(fractions[key], ref[field], atol=1e-12),
                    "Exposure mismatch",
                )
            distances = {}
            arrays_by_type = {}
            for kind, prefix in METRICS.items():
                arrays = [np.frombuffer(x[prefix + "_f32"], dtype="<f4") for x in local]
                arrays_by_type[kind] = arrays
                result = bootstrap_medians(
                    arrays, [x["group_id"] for x in local], groups, weights
                )
                for stat in ("median", "q25", "q75"):
                    check(
                        np.isclose(result[stat], ref[prefix + "_" + stat], atol=1e-10),
                        f"Raw quantile mismatch: {category}/{kind}/{stat}",
                    )
                distances[kind] = result
            check(
                distances["any"]["events"] == states["fully_hidden_targeted"],
                "Any-distance coverage mismatch",
            )
            checked = 0
            for a, s in zip(arrays_by_type["any"], arrays_by_type["same"]):
                check(
                    len(s) <= len(a), "Same-organ event count exceeds any-context count"
                )
                # Equal-length sequences have identical hidden-event order. Shorter
                # sequences cannot be paired because omitted mask IDs were not saved.
                if len(a) == len(s):
                    check(
                        np.all(s >= a),
                        "Paired same-organ distance is below any distance",
                    )
                    checked += len(a)
            rec = {
                "dataset": dataset,
                "category": category,
                "label": label,
                "protocol": PROTOCOLS[dataset],
                "eligible_regions": len(local),
                "retained_regions": retained,
                "source_groups": len(groups),
                "grouping": "case_or_study" if dataset == "atlas" else "patient",
                "state_counts": dict(states),
                "fractions": fractions,
                "distances": distances,
                "same_context_available_fraction": distances["same"]["events"]
                / distances["any"]["events"],
                "aligned_events_checked": checked,
                "support_names": dict(Counter(x["support_name"] for x in local)),
                "positive_targets_per_1000": ref[
                    "positive_targets_per_1000_target_tokens"
                ],
                "volume_vs_hidden": ref["volume_vs_fully_hidden_spearman"],
                "volume_vs_distance": ref["volume_vs_distance_spearman"],
            }
            output["families"].append(rec)
            print(
                f"{dataset}/{category}: any {distances['any']}; same {distances['same']}; "
                f"same-context available {rec['same_context_available_fraction']:.1%}",
                flush=True,
            )
    return output


def export_data(output, stats):
    records = []
    for row in stats["families"]:
        rec = {
            k: row[k]
            for k in (
                "dataset",
                "category",
                "label",
                "protocol",
                "eligible_regions",
                "retained_regions",
                "source_groups",
                "grouping",
                "same_context_available_fraction",
                "aligned_events_checked",
                "positive_targets_per_1000",
            )
        }
        rec.update({k + "_percent": 100 * v for k, v in row["fractions"].items()})
        for kind, d in row["distances"].items():
            rec.update(
                {f"{kind}_{key}": d[key] for key in ("events", "median", "q25", "q75")}
            )
            rec[f"{kind}_ci95_low"], rec[f"{kind}_ci95_high"] = d["ci95"]
        records.append(rec)
    with (output / "plotted_values.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    lines = [
        "# E3 figure numerical companion",
        "",
        f"Distance intervals are pointwise 95% percentile CIs from {stats['bootstrap_replicates']:,} whole-group bootstraps. "
        "Groups are ATLAS case/study IDs and ReX patient IDs. The original pooled hidden-event medians are preserved; "
        "these are not medians of per-instance medians. All instances and mask events in a sampled group travel together. "
        "The intervals condition on the original single spatial draw per scan. The table's IQRs describe event spread and remain separate.",
        "",
        "Any context includes same-organ/lobe tokens. Same-organ/lobe medians additionally require that context to exist. "
        "Their denominators differ; the bars are not a paired distance contrast. ReX uses one dominant lobe per instance. "
        "Kidney support is the union of left and right kidneys.",
        "",
        "| Family | Visible / partial / hidden (%) | Any, mm [95% CI] | Same organ/lobe, mm [95% CI] | Same context available | Any / same events |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in records:
        pct = " / ".join(
            f"{row[k + '_percent']:.2f}" for k in ("visible", "partial", "hidden")
        )
        distances = [
            f"{row[k + '_median']:.2f} [{row[k + '_ci95_low']:.2f}, {row[k + '_ci95_high']:.2f}]"
            for k in ("any", "same")
        ]
        lines.append(
            "| "
            + " | ".join(
                [
                    row["label"],
                    pct,
                    *distances,
                    f"{row['same_context_available_fraction']:.1%}",
                    f"{row['any_events']:,} / {row['same_events']:,}",
                ]
            )
            + " |"
        )
    lines += [
        "",
        "The raw distance arrays omit missing same-organ events without storing mask IDs. "
        "Event-wise ordering was checked wherever both saved arrays have equal lengths; partial-availability arrays "
        "cannot be paired from this cache. The subset inequality follows directly from the sampler implementation.",
    ]
    (output / "numerical_companion.md").write_text("\n".join(lines) + "\n")


def draw(output, stats):
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "axes.labelcolor": "#363D45",
            "text.color": "#28313B",
        }
    )
    fig = plt.figure(figsize=(11.8, 5.65), facecolor="white")
    labels = fig.add_axes([0.018, 0.205, 0.245, 0.59])
    exposure = fig.add_axes([0.27, 0.205, 0.375, 0.59])
    distance = fig.add_axes([0.702, 0.205, 0.265, 0.59])
    for ax in (labels, exposure, distance):
        ax.set_ylim(7.35, -0.65)
        ax.set_yticks([])
    labels.set_xlim(0, 1)
    labels.axis("off")
    exposure.set_xlim(0, 100)
    exposure.set_xticks([0, 25, 50, 75, 100], ["0", "25", "50", "75", "100"])
    exposure.set_xlabel("Crop-retained finding–mask events (%)", labelpad=9)
    upper = max(
        d["ci95"][1] for x in stats["families"] for d in x["distances"].values()
    )
    maximum = max(40, int(np.ceil((upper + 3) / 10) * 10))
    distance.set_xlim(0, maximum)
    distance.set_xticks(np.arange(0, maximum + 1, 10))
    distance.set_xlabel("Median distance to visible context (mm)", labelpad=9)
    for ax in (exposure, distance):
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color("#B8BEC5")
        ax.tick_params(axis="x", length=3, color="#B8BEC5", labelsize=8)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#E9ECF0", linewidth=0.7)
        ax.axhline(2.77, color="#D8DDE3", linewidth=0.8)
    lookup = {(x["dataset"], x["category"]): x for x in stats["families"]}
    for dataset, category, label, y in FAMILIES:
        row = lookup[dataset, category]
        labels.text(0.985, y, label, ha="right", va="center", fontsize=9.5)
        left = 0
        for key in ("visible", "partial", "hidden"):
            width = 100 * row["fractions"][key]
            exposure.barh(
                y,
                width,
                left=left,
                height=0.64,
                color=COLORS[key],
                edgecolor="white",
                linewidth=0.6,
                zorder=3,
            )
            if key == "visible" and width < 10:
                # Small visible segments receive a short leader and an external label.
                exposure.annotate(
                    f"{width:.1f}",
                    xy=(left + width / 2, y - 0.32),
                    xytext=(left + width / 2, y - 0.45),
                    ha="center",
                    va="bottom",
                    fontsize=7.2,
                    color=COLORS["visible"],
                    arrowprops={
                        "arrowstyle": "-",
                        "color": COLORS["visible"],
                        "lw": 0.65,
                        "shrinkA": 0,
                        "shrinkB": 0,
                    },
                )
            else:
                exposure.text(
                    left + width / 2,
                    y,
                    f"{width:.1f}",
                    ha="center",
                    va="center",
                    color="white" if key == "hidden" else "#372B19",
                    fontsize=8.2,
                    zorder=4,
                )
            left += width
        for kind, offset in (("any", -0.18), ("same", 0.18)):
            d = row["distances"][kind]
            median, (low, high) = d["median"], d["ci95"]
            check(0 <= low <= median <= high <= maximum, "Invalid/clipped CI")
            distance.barh(y + offset, median, height=0.27, color=COLORS[kind], zorder=3)
            distance.errorbar(
                median,
                y + offset,
                xerr=[[median - low], [high - median]],
                fmt="none",
                ecolor="#27313C",
                elinewidth=0.85,
                capsize=2.4,
                capthick=0.85,
                zorder=4,
            )
            distance.text(
                high + 0.7,
                y + offset,
                f"{median:.1f}",
                ha="left",
                va="center",
                fontsize=7.6,
            )
    labels.text(
        0.985,
        -0.68,
        "ATLAS",
        ha="right",
        va="bottom",
        fontsize=9,
        fontweight="bold",
        color="#586575",
    )
    labels.text(
        0.985,
        3.08,
        "ReX",
        ha="right",
        va="bottom",
        fontsize=9,
        fontweight="bold",
        color="#586575",
    )
    fig.text(
        0.018, 0.956, "E3  |  Production-mask exposure", fontsize=15, fontweight="bold"
    )
    fig.text(
        0.018,
        0.912,
        "SSL-held-out cohorts  ·  1,600 masks per scan  ·  one deployed spatial draw per scan",
        fontsize=9,
        color="#586575",
    )
    fig.text(0.27, 0.859, "A   Finding visibility", fontsize=10.5, fontweight="bold")
    fig.text(
        0.702, 0.859, "B   Distance when fully hidden", fontsize=10.5, fontweight="bold"
    )
    fig.legend(
        [Patch(facecolor=COLORS[k]) for k in ("visible", "partial", "hidden")],
        ["Fully visible", "Partially visible", "Hidden + targeted"],
        loc="upper left",
        bbox_to_anchor=(0.263, 0.846),
        ncol=3,
        frameon=False,
        fontsize=8,
        handlelength=1,
        columnspacing=1.05,
        handletextpad=0.4,
    )
    fig.legend(
        [Patch(facecolor=COLORS[k]) for k in ("any", "same")],
        ["Any context", "Same organ / lobe"],
        loc="upper left",
        bbox_to_anchor=(0.695, 0.846),
        ncol=2,
        frameon=False,
        fontsize=8,
        handlelength=1,
        columnspacing=1.1,
        handletextpad=0.4,
    )
    fig.text(
        0.27,
        0.072,
        "Bars sum to 100% before rounding; crop-excluded findings are omitted.",
        fontsize=7.6,
        color="#586575",
    )
    fig.text(
        0.27,
        0.042,
        "Whiskers: 95% group-bootstrap CIs. Same-organ/lobe distances require visible organ/lobe context.",
        fontsize=7.6,
        color="#586575",
    )
    for suffix in ("pdf", "svg", "png"):
        fig.savefig(
            output / f"e3_mask_exposure.{suffix}",
            dpi=240,
            facecolor="white",
            bbox_inches="tight",
            pad_inches=0.09,
        )
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--raw-root", type=Path, default=DEFAULT_RAW)
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20260910)
    parser.add_argument("--recompute", action="store_true")
    args = parser.parse_args()
    check(args.bootstrap >= 1000, "Use at least 1,000 bootstrap replicates")
    report_path = RUN / "phase3_manuscript/exposure_report.json"
    legacy_path = RUN / "phase3/e3a/report.json"
    report, legacy = [json.loads(p.read_text()) for p in (report_path, legacy_path)]
    check(
        report["status"] == legacy["status"] == "passed", "Source report did not pass"
    )
    hashes = {str(p.relative_to(REPO)): digest(p) for p in (report_path, legacy_path)}
    args.output_root.mkdir(parents=True, exist_ok=True)
    cache = args.output_root / "distance_bootstrap.json"
    if cache.is_file() and not args.recompute:
        stats = json.loads(cache.read_text())
        check(
            stats["format"] == FORMAT and stats["source_hashes"] == hashes,
            "Statistics cache is stale; use --recompute",
        )
        check(
            stats["bootstrap_replicates"] == args.bootstrap
            and stats["seed"] == args.seed,
            "Bootstrap settings changed; use --recompute",
        )
        print("Using validated cached distance statistics", flush=True)
    else:
        stats = analyze(args, report, legacy, hashes)
        cache.write_text(json.dumps(stats, indent=2) + "\n")
    export_data(args.output_root, stats)
    draw(args.output_root, stats)
    manifest = {
        "format": FORMAT,
        "source_hashes": hashes,
        "statistics_sha256": digest(cache),
        "script": str(Path(__file__).relative_to(REPO)),
        "script_sha256": digest(Path(__file__)),
        "numpy": np.__version__,
        "matplotlib": matplotlib.__version__,
        "bootstrap_replicates": args.bootstrap,
        "seed": args.seed,
        "outputs": {
            p.name: digest(p)
            for p in sorted(args.output_root.glob("e3_mask_exposure.*"))
        },
    }
    (args.output_root / "figure_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n"
    )
    print(f"Saved figure and numerical companion to {args.output_root}", flush=True)


if __name__ == "__main__":
    main()
