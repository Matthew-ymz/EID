"""Plot the endpoint gate and learning curves for the eight-variable experiment."""

import argparse
import gzip
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

FAMILIES = {"A2": ("2 hidden layers", "#007568", "o"), "A6": ("6 hidden layers", "#516585", "D")}
CAPACITIES = {"small": ("Small", 450), "large": ("Large", 1055)}


def load_fits(result):
    groups = {}
    for fit in result["fits"]:
        key = (fit["capacity"], fit["family"], fit["lr"])
        groups.setdefault(key, []).append(fit)
    steps = np.arange(0, 20_001, 100)
    if len(groups) != 8 or any(
        sorted(fit["seed"] for fit in fits) != [900, 901]
        or any([item["step"] for item in fit["history"]] != steps.tolist() for fit in fits)
        for fits in groups.values()
    ):
        raise ValueError("Expected 16 complete development fits.")
    curves = {key: np.array([[row["risk_nats"] for row in fit["history"]] for fit in fits])
              for key, fits in groups.items()}
    return steps, curves


def save(fig, directory, name):
    fig.savefig(directory / name, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_endpoints(curves, gate, directory):
    fig, ax = plt.subplots(figsize=(5.0, 2.9), layout="constrained")
    ceiling = gate["lower_risk_nats"]
    ax.axhline(ceiling, color="#69737c", ls="--", lw=1, label=f"Gate ({ceiling:.3f} nats)")
    for index, (cap, (name, count)) in enumerate(CAPACITIES.items()):
        for family_index, (family, (label, color, marker)) in enumerate(FAMILIES.items()):
            offset = (-0.15, 0.15)[family_index]
            lr = gate["capacities"][cap]["learning_rates"][family]
            values = curves[cap, family, lr][:, -1]
            center = float(values.mean())
            np.testing.assert_allclose(center, gate["capacities"][cap]["risk_by_family"][family], atol=1e-14)
            ax.errorbar(index + offset, center, yerr=[[center - values.min()], [values.max() - center]],
                        marker=marker, color=color, ms=5, capsize=2, clip_on=False, ls="none",
                        label=label if index == 0 else None)
            text = "<0.001" if center < 0.001 else f"{center:.3f}"
            ax.annotate(text, (index + offset, values.max()), xytext=(0, 7),
                        textcoords="offset points", ha="center", fontsize=8, color=color)
        ax.text(index, -0.13, f"{name} · {count:,} parameters", transform=ax.get_xaxis_transform(),
                ha="center", va="top", fontsize=9)
    ax.set(xlim=(-0.48, 1.48), xticks=(), ylabel="Teacher KL at 20,000 updates (nats)")
    ax.set_ylim(bottom=0)
    ax.set_ylim(top=max(ax.get_ylim()[1] * 1.16, ceiling * 1.22))
    ax.spines["bottom"].set_visible(False)
    ax.grid(axis="y", color="#e7eced", lw=0.5)
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles[1:] + handles[:1], labels[1:] + labels[:1],
               loc="outside upper center", frameon=False, ncols=3, fontsize=8)
    save(fig, directory, "eight_variable_gate.png")


def plot_learning(steps, curves, gate, directory):
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.0), sharex=True, sharey=True, layout="constrained")
    for ax, (cap, (name, count)) in zip(axes, CAPACITIES.items()):
        for family, (label, color, _) in FAMILIES.items():
            lr = gate["capacities"][cap]["learning_rates"][family]
            values = curves[cap, family, lr]
            ax.fill_between(steps, values.min(axis=0), values.max(axis=0), color=color, alpha=0.12, linewidth=0)
            ax.plot(steps, values.mean(axis=0), color=color, lw=1.5,
                    ls="-" if family == "A2" else "--", label=label)
        ax.set(xlim=(0, 20_000), ylim=(0, None), xticks=(0, 5000, 10000, 15000, 20000),
               xticklabels=("0", "5k", "10k", "15k", "20k"))
        ax.set_title(f"{name} · {count:,} parameters", fontsize=9)
        ax.grid(axis="y", color="#e7eced", lw=0.5)
    axes[0].set_ylabel("Teacher KL (nats)")
    fig.supxlabel("AdamW updates", fontsize=9)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", frameon=False, ncols=2, fontsize=8)
    save(fig, directory, "eight_variable_learning.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    args = parser.parse_args()
    with gzip.open(args.results, "rt", encoding="utf-8") as fp:
        result = json.load(fp)
    if result["phase"] != "development":
        parser.error("Provide the development run.")
    steps, curves = load_fits(result)
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.axisbelow": True})
    plot_endpoints(curves, result["gate"], args.results.parent)
    plot_learning(steps, curves, result["gate"], args.results.parent)


if __name__ == "__main__":
    main()
