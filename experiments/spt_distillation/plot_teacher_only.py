"""Plot teacher KL over updates in the revised pure-distillation experiment."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot_results(result, output):
    histories = {}
    for fit in result["fits"]:
        key = (fit["tree"], fit["node_weight"])
        history = fit["history"]
        steps = [row["step"] for row in history]
        if steps != list(range(0, 5001, 100)):
            raise ValueError(f"Unexpected checkpoints for {key}.")
        histories.setdefault(key, []).append([row["risk_nats"] for row in history])

    fig, axes = plt.subplots(1, 3, figsize=(8.1, 2.6), sharex=True, sharey=True, layout="constrained")
    legend = None
    for ax, (tree, title) in zip(axes, (("C", "SPT · 12|34"), ("D13", "Crossed · 13|24"), ("D14", "Crossed · 14|23"))):
        lines = (("A", 0.0, "#526170", ":", "MLP"),
                 (tree, 0.0, "#a64b11", "--", "Tree without node supervision"),
                 (tree, 0.1, "#007568", "-", "Tree with node supervision"))
        for group, weight, color, linestyle, label in lines:
            risks = np.asarray(histories[group, weight])
            if risks.shape != (3, len(steps)) or not np.isfinite(risks).all():
                raise ValueError("Missing or invalid initialization histories.")
            ax.fill_between(steps, risks.min(axis=0), risks.max(axis=0), color=color, linewidth=0, alpha=0.10)
            ax.plot(steps, risks.mean(axis=0), color=color, ls=linestyle, lw=1.4, label=label)
        legend = ax.get_legend_handles_labels()
        ax.set_title(title, fontsize=9)
        ax.set(xlim=(0, 5000), ylim=(0, None), xticks=(0, 1000, 3000, 5000),
               xticklabels=("0", "1k", "3k", "5k"))
        ax.grid(axis="y", lw=0.5, color="#e2e7e8")
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)

    axes[0].set_ylabel("Teacher KL (nats)")
    fig.supxlabel("AdamW updates", fontsize=9)
    fig.legend(*legend, loc="outside upper center", ncols=3, frameon=False, fontsize=8)
    fig.savefig(output, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    source = parser.parse_args().results
    plot_results(json.loads(source.read_text()), source.with_suffix(".png"))
