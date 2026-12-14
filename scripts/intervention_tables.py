#!/usr/bin/env python3
"""Export standalone manuscript intervention tables from computed results."""

import hashlib
import json
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
DOC = REPO / "results/evaluation/interventions/tables"
ROOT = REPO / "results/evaluation/interventions"
FP = ROOT
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
NAMES = {
    "atlas:kidney_lesion": "ATLAS kidney",
    "atlas:liver_lesion": "ATLAS liver",
    "rex:2a": "ReX scarring/fibrosis",
    "rex:2b": r"\shortstack[l]{ReX atelectasis/\\consolidation}",
    "rex:2c": "ReX ground glass",
    "rex:2d": "ReX nodules/masses",
}


def scalar(x, dp=3, scale=1):
    return f"${x * scale:.{dp}f}$"


def metric(m, scale=1, dp=3, macro="eSixMetric", suffix=""):
    return (
        "\\"
        + macro
        + "{"
        + scalar(m["mean"], dp, scale)
        + suffix
        + "}{"
        + f"$[{m['ci95'][0] * scale:.{dp}f}, {m['ci95'][1] * scale:.{dp}f}]$"
        + "}"
    )


def pvalue(p):
    return "---" if p is None else ("$<0.001$" if p < 0.001 else f"${p:.4f}$")


def table(label, caption, header, rows, align=None, main=False):
    if align is None:
        align = "l" + "r" * (len(header) - 1)
    assert all(len(row) == len(header) for row in rows)
    return "\n".join(
        [
            r"\begin{table}[t]" if main else r"\begin{table}[tbp]",
            r"\centering\small" if main else r"\centering\scriptsize",
            r"\setlength{\tabcolsep}{2pt}"
            if len(header) >= 7
            else r"\setlength{\tabcolsep}{3pt}",
            r"\caption{" + caption + "}",
            r"\label{" + label + "}",
            r"\begin{tabular}{@{}" + align + "@{}}",
            r"\toprule",
            " & ".join(header) + r" \\",
            r"\midrule",
            *[" & ".join(map(str, row)) + r" \\" for row in rows],
            r"\bottomrule",
            r"\end{tabular}",
            r"\end{table}",
        ]
    )


def main():
    files = {
        "report": FP / "report.json",
        "reporting": FP / "reporting_options.json",
        "student": FP / "shared_student_sensitivity.json",
        "magnitude": ROOT / "supplementary_review.json",
    }
    values = {k: json.loads(p.read_text()) for k, p in files.items()}
    r = values["report"]["families"]
    o = values["reporting"]["results"]
    ss = values["student"]["families"]
    mag = values["magnitude"]["families"]
    for key in ["reporting", "student"]:
        assert values[key]["report_sha256"] == sha(files["report"])
    tables = {}
    main_rows = []
    for name, label in NAMES.items():
        q = o[name + ":shared"]
        main_rows.append(
            [
                label + (r"$^\dagger$" if not q["support_gate_passed"] else ""),
                q["pairs"],
                scalar(q["delta"]["mean"], 3, 1000),
                metric(q["adjusted_gap_percent_control_cost"], dp=1, macro="metric"),
                pvalue(q["joint_table_adjusted_p"]),
            ]
        )
    tables["shared_main"] = table(
        "tab:e6-ablation",
        r"E6 full mean replacement on identical shared targets. $\Delta$ is the reference-adjusted finding-minus-control contrast; positive $R_{\mathrm{ctrl}}$ expresses its deficit as a percentage of control replacement cost. Brackets are pointwise 95\% group-bootstrap intervals. Adjusted $p$ includes both shared and own-neighbourhood analyses (Holm across four ATLAS and BH across eight ReX contrasts; Appendix~\ref{app:e6}). $^\dagger$Kidney is descriptive ($<100$ pairs).",
        [
            "Family",
            "Pairs",
            r"$\Delta\times10^3$",
            r"$R_{\mathrm{ctrl}}$ (\%)",
            r"Adj.\ $p$",
        ],
        main_rows,
        main=True,
    )
    rows = []
    for n, label in NAMES.items():
        f = r[n]
        p = f["primary"]
        s = f["variants"]["control_0:mean:shared"]
        rows.append(
            [
                label,
                f["available_original_pairs"],
                p["pairs"],
                p["groups"],
                p["events"],
                s["pairs"],
                s["groups"],
                s["events"],
            ]
        )
    tables["support"] = table(
        "tab:e6-support",
        r"E6 source and retained support. O: own neighbourhoods; S: shared targets. Groups are ATLAS released studies/cases or ReX patients. Each view requires eight events per pair. Kidney is below the 100-pair threshold.",
        [
            "Family",
            "Source pairs",
            "O pairs",
            "O groups",
            "O events",
            "S pairs",
            "S groups",
            "S events",
        ],
        rows,
    )
    rows = []
    for n, label in NAMES.items():
        for scope, title in [("local", "Own"), ("shared", "Shared")]:
            q = o[n + ":" + scope]
            view = (
                r[n]["primary"]
                if scope == "local"
                else r[n]["variants"]["control_0:mean:shared"]
            )
            rows.append(
                [
                    label,
                    title,
                    q["pairs"],
                    metric(q["delta"], 1000),
                    metric(q["adjusted_gap_percent_control_cost"], dp=1),
                    metric(view["metrics"]["content_percent_baseline"]),
                    pvalue(q["joint_table_adjusted_p"]),
                ]
            )
    tables["endpoints"] = table(
        "tab:e6-endpoints",
        r"Both target definitions with the joint reporting correction spanning four ATLAS and eight ReX contrasts. Intervals are pointwise; kidney is descriptive. Baseline percentage uses the signed adjusted contrast and therefore has the opposite sign to $R_{\mathrm{ctrl}}$.",
        [
            "Family",
            "Targets",
            "$n$",
            r"$\Delta\times10^3$",
            r"$R_{\mathrm{ctrl}}$ (\%)",
            r"$100\Delta/\langle B\rangle$",
            r"Adj.\ $p$",
        ],
        rows,
        align="llrrrrr",
    )
    rows = []
    for n, label in NAMES.items():
        for scope, title in [("local", "Own"), ("shared", "Shared")]:
            m = (
                r[n]["primary"]
                if scope == "local"
                else r[n]["variants"]["control_0:mean:shared"]
            )["metrics"]
            rows.append(
                [
                    label,
                    title,
                    scalar(m["baseline"]["mean"]),
                    scalar(m["cost_plus"]["mean"], 3, 1000),
                    scalar(m["cost_minus"]["mean"], 3, 1000),
                    metric(m["raw"], 1000),
                    metric(m["raw_cost_reduction_percent_control"], dp=1),
                ]
            )
    tables["costs"] = table(
        "tab:e6-costs",
        r"Absolute baseline loss, role-specific mean replacement costs, raw contrasts and raw relative reduction. $A_+$ and $A_-$ are unadjusted costs. Raw contrast/reduction intervals are pointwise and are not the tests of reference-adjusted $\Delta$.",
        [
            "Family",
            "Targets",
            r"$\langle B\rangle$",
            r"$\langle A_+\rangle\!\times\!10^3$",
            r"$\langle A_-\rangle\!\times\!10^3$",
            r"$\Delta_{\mathrm{raw}}\!\times\!10^3$",
            r"$R_{\mathrm{raw}}$ (\%)",
        ],
        rows,
        align="llrrrrr",
    )
    rows = []
    for n, label in NAMES.items():
        a = r[n]["student_sensitivity"]
        b = ss[n]
        rows.append(
            [
                label,
                f"{a['pairs']}/{b['pairs']}",
                metric({"mean": a["auroc"], "ci95": a["ci95"]}),
                metric({"mean": b["auroc"], "ci95": b["ci95"]}),
                scalar(b["positive_ap"]),
                scalar(b["positive_ap_skill"]),
                "Pass" if b["gate_passed"] else "Support fail",
            ]
        )
    tables["student"] = table(
        "tab:e6-student",
        r"Actual pre-replacement masked-student diagnostic on own (O) and shared (S) event support, using unchanged held-out directions. Each pair supplies one finding and one control (prevalence 0.5). Shared positive-class AP and skill are point estimates; AUROC intervals use 2,000 group resamples.",
        ["Family", "Pairs O/S", "AUROC O", "AUROC S", "AP S", "Skill S", "Gate S"],
        rows,
        align="llrrrrl",
    )
    rows = []
    for n, label in NAMES.items():
        f = r[n]
        shared = f["variants"]["control_0:mean:shared"]
        local = f["local_on_shared_target_event_support"]
        assert shared["pairs"] == local["pairs"] and shared["events"] == local["events"]
        rows.append(
            [
                label,
                shared["pairs"],
                shared["events"],
                metric(local["metrics"]["content"], 1000),
                metric(shared["metrics"]["content"], 1000),
            ]
        )
    tables["targets"] = table(
        "tab:e6-targets",
        r"Own and shared target readouts on identical eligible pair/mask events. Values are adjusted contrasts in $10^{-3}$ loss units with pointwise intervals. The events and interventions are shared; evaluated targets differ.",
        ["Family", "Pairs", "Events", "Own targets", "Shared targets"],
        rows,
    )
    rows = []
    for n, label in NAMES.items():
        f = r[n]["variants"]
        rows.append(
            [
                label,
                metric(f["control_0:donor:local"]["metrics"]["content"], 1000),
                metric(f["control_0:donor:shared"]["metrics"]["content"], 1000),
                metric(f["control_0:equal_norm:local"]["metrics"]["raw"], 1000),
                metric(f["control_0:equal_norm:shared"]["metrics"]["raw"], 1000),
            ]
        )
    tables["replacements"] = table(
        "tab:e6-replacements",
        r"Replacement sensitivities in $10^{-3}$ loss units, with pointwise intervals. Donor: reference-adjusted contrast using sampled donor activations. Equal norm: raw contrast after scaling to a common Frobenius norm. Both retain the respective own/shared support in Table~\ref{tab:e6-support}.",
        ["Family", "Donor own", "Donor shared", "Equal norm own", "Equal norm shared"],
        rows,
    )
    rows = []
    for n, label in NAMES.items():
        m = mag[n]["magnitude"]["metrics"]
        rows.append(
            [
                label,
                metric(m["region_rms_difference"], 1000),
                metric(m["region_norm_difference"]),
                metric(m["reference_rms_difference"], 1000),
            ]
        )
    tables["magnitudes"] = table(
        "tab:e6-magnitudes",
        r"Finding-minus-control perturbation differences on the own-neighbourhood cohort. RMS columns are scaled by $10^3$; Frobenius differences are unscaled. These are activation-change norms, not prediction loss. Magnitudes use the actual native-precision activations supplied to the FP32 predictor.",
        [
            "Family",
            r"Region RMS $\times10^3$",
            "Region Frobenius",
            r"Reference RMS $\times10^3$",
        ],
        rows,
    )
    rows = []
    for n, label in NAMES.items():
        for scope, title in [("local", "Own"), ("shared", "Shared")]:
            f = r[n]["variants"]
            rows.append(
                [
                    label,
                    title,
                    f[f"control_0:mean:{scope}"]["pairs"],
                    *[
                        metric(
                            f[f"control_0:{variant}:{scope}"]["metrics"]["raw"], 1000
                        )
                        for variant in ["dose_0.25", "dose_0.5", "mean"]
                    ],
                ]
            )
    tables["dose"] = table(
        "tab:e6-dose",
        r"Raw finding-minus-control contrasts under partial and full mean replacement, in $10^{-3}$ loss units with pointwise intervals. Each row retains the same events across doses. No reference adjustment is applied to the partial-dose contrasts.",
        [
            "Family",
            "Targets",
            "Pairs",
            r"$\alpha=0.25$",
            r"$\alpha=0.5$",
            r"$\alpha=1$",
        ],
        rows,
        align="llrrrr",
    )
    rows = []
    for n, label in NAMES.items():
        for scope, title in [("local", "Own"), ("shared", "Shared")]:
            cells = []
            for control in range(4):
                v = r[n]["variants"][f"control_{control}:mean:{scope}"]
                cells.append(
                    metric(v["metrics"]["content"], 1000, suffix=f" ($n={v['pairs']}$)")
                )
            rows.append([label, title, *cells])
    tables["controls"] = table(
        "tab:e6-controls",
        r"Control-specific adjusted contrasts ($\times10^3$), retained pairs and pointwise intervals. Control 0 is the original. Each cell uses its own eligible cohort, so columns do not isolate control choice. Entries with fewer than 100 pairs are descriptive.",
        ["Family", "Targets", "Control 0", "Control 1", "Control 2", "Control 3"],
        rows,
        align="llrrrr",
    )
    rows = []
    for n, label in NAMES.items():
        f = r[n]
        a = f["adjusted_geometry_magnitude"]
        z = f["token_disjoint"]
        rows.append(
            [
                label,
                metric(z["metrics"]["content"], 1000, suffix=f" ($n={z['pairs']}$)"),
                metric({"mean": a["adjusted_contrast"], "ci95": a["ci95"]}, 1000),
            ]
        )
    tables["adjustments"] = table(
        "tab:e6-adjustments",
        r"Own-neighbourhood sensitivities: token-disjoint events and the descriptive covariate-adjusted intercept. Adjusted contrasts are scaled by $10^3$ with pointwise intervals. The regression retains original own-neighbourhood support; its intercept is a model-based contrast at equal count, distance and perturbation-magnitude covariates, without multiplicity correction. Kidney token-disjoint support is below 100 pairs.",
        ["Family", "Token disjoint", "Regression intercept"],
        rows,
    )
    records = {}
    DOC.mkdir(parents=True, exist_ok=True)
    for key, value in tables.items():
        path = DOC / (key + ".tex")
        path.write_text(value + "\n")
        records[key] = {
            "path": str(path),
            "sha256": hashlib.sha256(value.encode()).hexdigest(),
            "rows": len(re.findall(r" \\\\$", value, re.M)) - 1,
        }
    manifest = {
        "status": "generated_from_validated_results",
        "sources": {k: {"path": str(p), "sha256": sha(p)} for k, p in files.items()},
        "generator_sha256": sha(Path(__file__)),
        "main_endpoint": "shared-target intervention contrast",
        "multiplicity": "Holm four ATLAS and BH eight ReX contrasts across both target definitions; joint own/shared correction",
        "tables": records,
        "appendix_self_contained": True,
    }
    (DOC / "e6_manuscript_table_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n"
    )
    print(json.dumps({"tables": len(tables), "main": 1, "appendix": len(tables) - 1}))


if __name__ == "__main__":
    main()
