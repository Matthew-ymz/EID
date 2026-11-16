"""Plot the MFE development scores on untouched validation trajectories."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot_reports(reports, output):
    labels = ("Persistence", "Training mean", "Quadratic ridge", "2-layer MLP", "4-layer MLP", "Large MLP")
    values = []
    for result in reports:
        naive = result["baselines"]
        best = result["gate"]["best"]
        values.append((naive["persistence"], naive["mean"], naive["ridge"]["selected"]["validation_nrmse"],
                       *(best[family]["best_validation_nrmse"] for family in ("A2", "A4", "Reference"))))

    fig, ax = plt.subplots(figsize=(5.65, 3.1), layout="constrained")
    positions = np.arange(len(labels))
    for index, (report, scores) in enumerate(zip(reports, values)):
        color, marker = (("#007568", "o"), ("#455985", "D"))[index]
        shift = 0 if len(reports) == 1 else (0.16 if index else -0.16)
        row = positions + shift
        ax.scatter(scores, row, s=24, marker=marker, color=color, zorder=3,
                   label=f"Horizon {report['metadata']['lag']}")
        for y, score in zip(row, scores):
            label = "<0.001" if score < 0.001 else f"{score:.3f}"
            ax.annotate(label, (score, y), xytext=(7, 0), textcoords="offset points",
                        va="center", color=color, fontsize=8)
    ax.set(yticks=positions, yticklabels=labels, ylim=(len(labels) - 0.5, -0.5),
           xlim=(0, max(map(max, values)) * 1.2), xlabel="Validation nRMSE")
    ax.grid(axis="x", color="#e6ebec", lw=0.6)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    handles, legend = ax.get_legend_handles_labels()
    fig.legend(handles, legend, loc="outside upper center", ncols=len(reports), frameon=False)
    fig.savefig(output, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if len(args.results) > 2:
        parser.error("Expected one or two planned horizons.")
    plot_reports([json.loads(path.read_text()) for path in args.results], args.output)
