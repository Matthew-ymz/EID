"""Plot frozen test results and selected development curves for the MFE diagnosis."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

A4 = ("A4-T", "A4-N", "A4-Q", "A4-Q+")
TREES = ("S-plain", "S-skip", "R-plain", "R-skip")
COLORS = {
    "A4-T": "#4D5962", "A4-N": "#4B68A3", "A4-Q": "#154981", "A4-Q+": "#684B90",
    "S-plain": "#00746B", "S-skip": "#00746B", "R-plain": "#A65315", "R-skip": "#A65315",
}
STYLES = {"A4-T": ":", "A4-N": "--", "A4-Q": "-", "A4-Q+": "-.",
          "S-plain": "--", "S-skip": "-", "R-plain": "--", "R-skip": "-"}
STYLE = {
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"], "font.size": 8,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.65,
    "axes.edgecolor": "#667178", "text.color": "#172125", "xtick.color": "#172125", "ytick.color": "#172125",
}
NEUTRAL = "#516271"


def comparison_chart(data, families, cases, destination):
    with plt.rc_context(STYLE):
        fig, (scores, gains) = plt.subplots(
            1, 2, figsize=(8.1, 3.1), width_ratios=(0.9, 1.2), layout="constrained",
        )
        for i, name in enumerate(families):
            per_group = np.sqrt(data[name].mean(axis=-1)).mean(axis=-1)
            scores.scatter(per_group, i + np.linspace(-0.19, 0.19, 5), s=13,
                           color=COLORS[name], linewidths=0, alpha=0.70, zorder=2)
            scores.scatter(per_group.mean(), i, marker="D", s=28, color=COLORS[name],
                           edgecolors="white", linewidths=0.55, zorder=3)
        scores.set_yticks(range(len(families)), families)
        scores.set_ylim(len(families) - 0.5, -0.5)
        scores.set_xlabel("Test nRMSE (lower is better)")
        scores.legend(handles=[
            Line2D([], [], marker="o", linestyle="", color=NEUTRAL, markersize=4, label="Training group"),
            Line2D([], [], marker="D", linestyle="", color=NEUTRAL, markersize=4, label="Overall mean"),
        ], loc="lower left", bbox_to_anchor=(-0.04, 1.0), frameon=False, ncol=2, fontsize=7,
            handletextpad=0.3, columnspacing=1.0)

        primary = [row for row in cases if row["paired_95"] != row["decision_interval"]]
        for i, row in enumerate(cases):
            adjusted = row["decision_interval"]
            normal = row["paired_95"]
            color = COLORS[row["method"]]
            gains.hlines(i, *adjusted, color=color, linewidth=0.8, zorder=2)
            gains.hlines(i, *normal, color=color, linewidth=2.0, zorder=3)
            gains.scatter(row["gain"], i, s=22, color=color, ec="white", linewidths=0.4, zorder=4)
            threshold = row["threshold"]
            gains.scatter([-threshold, threshold], [i, i], marker="|", s=65, color=NEUTRAL, linewidths=1, zorder=4)
        gains.axvline(0, color=NEUTRAL, linewidth=0.8, zorder=1)
        gains.set_yticks(range(len(cases)), [f"{r['method']} vs {r['control']}" for r in cases])
        gains.set_ylim(len(cases) - 0.5, -0.5)
        gains.set_xlabel("Control nRMSE − method nRMSE")
        keys = [
            Line2D([], [], color=NEUTRAL, marker="o", markersize=3, lw=2, label="Paired 95% CI"),
            Line2D([], [], color=NEUTRAL, marker="|", ms=7, ls="", label="Practical threshold"),
        ]
        if primary:
            keys.insert(1, Line2D([], [], color=NEUTRAL, lw=0.8, label="Adjusted CI"))
        gains.legend(handles=keys, loc="lower left", bbox_to_anchor=(-0.04, 1.0), frameon=False,
                     ncol=len(keys), fontsize=7, handletextpad=0.3, columnspacing=0.8)
        for letter, panel in zip("ab", (scores, gains)):
            panel.tick_params(axis="y", length=0, pad=6)
            panel.set_axisbelow(True)
            panel.grid(axis="x", color="#E4E9EC", linewidth=0.64)
            panel.text(-0.12, 1.05, letter, transform=panel.transAxes, fontweight="bold", fontsize=9)
        fig.savefig(destination, dpi=300)
        plt.close(fig)


def training_chart(selected, destination):
    panels = (
        ("true", "Natural training truth nRMSE"),
        ("natural_teacher", "Natural training teacher nRMSE"),
        ("query_teacher", "Original query teacher nRMSE"),
        ("validation", "Validation truth nRMSE"),
    )
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(2, 2, figsize=(7.5, 5.0), layout="constrained", sharex=True)
        for (metric, label), letter, ax in zip(panels, "abcd", axes.flat):
            for name, row in selected.items():
                if metric == "validation":
                    # Non-overlapping thousand-step means keep validation jitter from hiding the trends.
                    steps, values, _ = np.asarray(row["history"]).T
                    steps, values = steps.reshape(-1, 2)[:, -1], values.reshape(-1, 2).mean(axis=1)
                else:
                    steps = np.asarray([int(step) for step in row["diagnostics"]])
                    values = np.sqrt([diag[metric] for diag in row["diagnostics"].values()])
                ax.plot(steps / 1000, values, color=COLORS[name], linestyle=STYLES[name], lw=1.15, label=name)
            ax.set_ylabel(label)
            ax.grid(axis="y", color="#E4E9EC", linewidth=0.64)
            ax.set_axisbelow(True)
            ax.text(-0.14, 1.02, letter, transform=ax.transAxes, fontweight="bold", fontsize=9)
        for ax in axes[-1]:
            ax.set_xlabel("Optimizer updates (thousands)")
        handles, labels = axes[0, 0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="outside upper center", ncol=8, frameon=False,
                   fontsize=7, handlelength=2, handletextpad=0.45, columnspacing=0.85)
        fig.savefig(destination, dpi=300)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    args = parser.parse_args()
    root = args.results
    stats = json.loads((root / "test_results.json").read_text())["comparisons"]
    with np.load(root / "trajectory_mse.npz") as data:
        comparison_chart(data, A4, stats["primary"][:3], root / "a4_objectives.png")
        comparison_chart(data, TREES, [*stats["primary"][3:], stats["secondary"][0]], root / "tree_residuals.png")
    selected = json.loads((root / "development_selected.json").read_text())
    training_chart(selected, root / "training_diagnostics.png")


if __name__ == "__main__":
    main()
