"""Plot the manuscript's pooled anatomy/finding hidden-token recoverability."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from scripts.recovery_protocol import ROOT


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--report", type=Path, default=ROOT / "report.json")
    p.add_argument("--output", type=Path, default=ROOT / "recoverability.pdf")
    a = p.parse_args()
    report = json.loads(a.report.read_text())
    fig, ax = plt.subplots(figsize=(5, 3))
    names = []
    for i, (dataset, task) in enumerate(
        (
            ("atlas", "anatomy"),
            ("atlas", "pathology"),
            ("rex", "anatomy"),
            ("rex", "pathology"),
        )
    ):
        result = report["analyses"][f"{dataset}-pooled-{task}"]["recoverability"][
            "baseline"
        ]
        value = result["rho"]
        lo, hi = result["rho_ci95"]
        names.append(f"{dataset.upper()} {task}")
        if value is not None:
            ax.errorbar(
                value,
                i,
                xerr=[[value - lo], [hi - value]],
                fmt="o",
                color="#236b8e",
                capsize=3,
            )
    ax.set(
        yticks=range(4),
        yticklabels=names,
        xlabel="Recoverability (pointwise 95% group-bootstrap interval)",
    )
    ax.axvline(0, color="0.7", lw=0.7)
    ax.axvline(1, color="0.7", lw=0.7)
    fig.tight_layout()
    a.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.output)
    plt.close(fig)


if __name__ == "__main__":
    main()
