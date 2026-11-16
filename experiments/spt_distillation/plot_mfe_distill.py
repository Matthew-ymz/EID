"""Plot the locked test scores and paired effects for the frozen MFE teacher."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D


def plot(results):
    summary = json.loads((results / "test_results.json").read_text())
    families = ("SPT", "A2", "A4", "R1", "R2", "R3", "A4+", "Ridge", "Teacher")
    labels = ("SPT", "A2", "A4", "R1", "R2", "R3", "A4+ query pool", "Quadratic ridge", "Frozen teacher")
    comparisons = [summary["comparisons"][key] for key in ("ordinary", "random_tree", "extra_queries")]
    ink, accent, gray = "#172125", "#00766C", "#626F76"

    with plt.rc_context({
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
        "font.size": 8, "axes.labelsize": 8, "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": gray, "axes.linewidth": 0.65, "axes.labelcolor": ink,
        "xtick.color": ink, "ytick.color": ink, "text.color": ink,
    }), np.load(results / "trajectory_mse.npz") as values:
        fig, (ax, effect) = plt.subplots(
            1, 2, figsize=(7.7, 3.0), width_ratios=(1.0, 1.1), layout="constrained",
        )
        for i, name in enumerate(families):
            color = accent if name == "SPT" else gray
            if name == "Teacher":
                ax.scatter(summary["fixed_reference_nrmse"][name], i, marker="s", fc="white", ec=gray, s=21)
                continue
            nrmse = np.sqrt(values[name].mean(axis=-1))
            group_means = nrmse.mean(axis=1)
            ax.scatter(group_means, i + np.linspace(-0.19, 0.19, len(group_means)),
                       s=11, color=color, alpha=0.6, linewidths=0, zorder=3)
            ax.scatter(nrmse.mean(), i, marker="D", s=24, color=color, edgecolors="white",
                       linewidths=0.55, zorder=4)
        ax.set_yticks(range(len(labels)), labels)
        ax.set_ylim(len(labels) - 0.5, -0.5)
        ax.set_xlabel("Test nRMSE (lower is better)")

        effect.axvline(0, color=gray, linewidth=0.8, zorder=1)
        for i, row in enumerate(comparisons):
            low, high = row["paired_95_interval"]
            effect.hlines(i, low, high, color=accent, linewidth=1.5, zorder=3)
            effect.scatter(row["mean_gain_nrmse"], i, color=accent, s=22, zorder=4, linewidths=0)
            threshold = row["absolute_threshold_nrmse"]
            effect.scatter([-threshold, threshold], [i, i], marker="|", color=gray, s=70, zorder=4)
        effect.set_yticks(range(len(comparisons)), [row["control"] for row in comparisons])
        effect.set_ylim(len(comparisons) - 0.5, -0.5)
        effect.set_xlabel("Control nRMSE − SPT nRMSE")
        ax.legend(handles=[
            Line2D([], [], marker="o", linestyle="", color=gray, markersize=3, label="Training group"),
            Line2D([], [], marker="D", linestyle="", color=gray, markersize=4, label="Overall mean"),
        ], loc="lower left", bbox_to_anchor=(-0.02, 1.00), frameon=False, ncol=2, fontsize=7,
            handletextpad=0.25, columnspacing=0.9)
        effect.legend(handles=[
            Line2D([], [], marker="o", color=accent, markersize=3, label="Gain and paired 95% CI"),
            Line2D([], [], marker="|", linestyle="", color=gray, markersize=7, label="Practical threshold"),
        ], loc="lower left", bbox_to_anchor=(-0.02, 1.00), frameon=False, ncol=2, fontsize=7,
            handletextpad=0.35, columnspacing=0.9)
        for panel, letter in ((ax, "a"), (effect, "b")):
            panel.set_axisbelow(True)
            panel.grid(axis="x", color="#E1E7E8", linewidth=0.65)
            panel.tick_params(axis="y", length=0, pad=5)
            panel.text(-0.11, 1.04, letter, transform=panel.transAxes, fontweight="bold", fontsize=9)
        fig.savefig(results / "test_comparison.png", dpi=300)
        plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    plot(parser.parse_args().results)
