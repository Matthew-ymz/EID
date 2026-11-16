"""Verify and plot the paired SPT distillation results."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import t

GROUPS = {
    "A": ("A · MLP distillation", "#45566d", "--"),
    "B": ("B · SPT without node supervision", "#a64b11", "--"),
    "C": ("C · SPT with node supervision", "#007568", "-"),
    "D13": ("D₁ · Crossed tree (13|24)", "#74538e", ":"),
    "D14": ("D₂ · Crossed tree (14|23)", "#74538e", "-."),
}


def paired_metrics(result):
    indexed = []
    for dataset in result["datasets"]:
        by_group = {group: sorted(
            (fit for fit in dataset["fits"] if fit["group"] == group),
            key=lambda fit: fit["init_seed"],
        ) for group in GROUPS}
        for group_fits in by_group.values():
            if [fit["init_seed"] for fit in group_fits] != result["design"]["init_seeds"]:
                raise ValueError(f"Incomplete or duplicate fits for dataset {dataset['data_seed']}.")
        indexed.append(by_group)
    if [dataset["data_seed"] for dataset in result["datasets"]] != result["design"]["data_seeds"]:
        raise ValueError("Incomplete or duplicate paired datasets.")

    def average(group, key):
        return np.array([
            np.mean([fit[key] for fit in dataset[group]], axis=0) for dataset in indexed
        ])

    metrics = {}
    for group in GROUPS:
        keys = ["risk_nats", "brier", "expected_accuracy", "curve_risk_nats", "fit_seconds"]
        if group != "A":
            keys.append("node_mse_nats_squared")
        metrics[group] = {key: average(group, key) for key in keys}
        np.testing.assert_allclose(
            metrics[group]["risk_nats"], metrics[group]["curve_risk_nats"][:, -1], atol=1e-12, rtol=0
        )
    return metrics


def save(fig, output):
    fig.savefig(output, dpi=300, bbox_inches="tight", facecolor="white", pad_inches=0.1)
    plt.close(fig)


def plot_tree(root, output):
    fig, ax = plt.subplots(figsize=(4.55, 2.3), layout="constrained")

    def draw(node, depth=0):
        x = np.mean(node["sources"])
        for child in node["children"]:
            child_x = np.mean(child["sources"])
            ax.plot([x, child_x], [-depth, -depth - 1], zorder=0, color="#a7b4b9", lw=1.1)
            draw(child, depth + 1)

        if node["children"]:
            label = "{" + ", ".join(str(index + 1) for index in node["sources"]) + "}"
            label += f"\n{node['syn_value']:.6f} nats"
            fill = "#e2f2ec"
            edge = "#007568"
        else:
            label = rf"$X_{node['sources'][0] + 1}$"
            fill = "white"
            edge = "#a7b4b9"
        ax.text(x, -depth, label, ha="center", va="center", linespacing=1.4,
                bbox={"boxstyle": "round,pad=0.38", "facecolor": fill, "edgecolor": edge, "linewidth": 0.9})

    draw(root)
    ax.set(xlim=(-0.42, 3.42), ylim=(-2.25, 0.41))
    ax.set_axis_off()
    save(fig, output)


def plot_pairs(metrics, output):
    fig, ax = plt.subplots(figsize=(5.0, 2.65), layout="constrained")
    ax.axvline(0, color="#78818a", linestyle="--", lw=0.9)
    labels = ("C − B", "C − D₁", "C − D₂", "C − A")
    print("Paired mean Delta R, 95% t interval, number with C better")
    for index, (label, group) in enumerate(zip(labels, ("B", "D13", "D14", "A"))):
        deltas = metrics["C"]["risk_nats"] - metrics[group]["risk_nats"]
        n = len(deltas)
        mean = deltas.mean()
        half_width = t.ppf(0.975, df=n - 1) * deltas.std(ddof=1) / np.sqrt(n)
        print(f"{label:7} {mean:+.7f} [{mean-half_width:+.7f}, {mean+half_width:+.7f}] "
              f"{np.count_nonzero(deltas < 0)}/{n}")
        ax.scatter(deltas, index + np.linspace(-0.22, 0.01, n), s=13, color="#96a8af",
                   alpha=0.78, linewidth=0, zorder=2)
        ax.errorbar(mean, index + 0.19, xerr=half_width, color="#007568", marker="D",
                    ms=4, elinewidth=1.4, capsize=2.5, zorder=3)
    ax.set(yticks=range(len(labels)), yticklabels=labels,
           xlabel=r"Paired difference in final $R$ (nats)", ylim=(len(labels) - 0.5, -0.5))
    ax.grid(axis="x", color="#e6ebec", lw=0.5)
    save(fig, output)


def plot_learning(metrics, updates, output):
    fig, ax = plt.subplots(figsize=(6.3, 2.9), layout="constrained")
    for group, (label, color, linestyle) in GROUPS.items():
        runs = metrics[group]["curve_risk_nats"]
        center = runs.mean(axis=0)
        sd = runs.std(axis=0, ddof=1)
        ax.plot(updates, center, color=color, linestyle=linestyle, label=label, lw=1.5)
        ax.fill_between(updates, np.maximum(0, center - sd), center + sd, color=color, alpha=0.08,
                        linewidth=0)
    ax.set(xlabel="AdamW updates", ylabel=r"Teacher–student $R$ (nats)", xlim=(updates[0], updates[-1]),
           ylim=(0, None))
    ax.grid(axis="y", color="#e6ebec", lw=0.5)
    ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=False, fontsize=8)
    save(fig, output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    args = parser.parse_args()
    result = json.loads(args.results.read_text())
    fits = [fit for dataset in result["datasets"] for fit in dataset["fits"]]
    if result["design"]["updates"] != 1000 or len(fits) != 150:
        raise ValueError("The plotted comparison requires the complete 150-fit experiment.")
    metrics = paired_metrics(result)
    for group in GROUPS:
        print(group, {key: round(float(value.mean()), 7) for key, value in metrics[group].items()
                      if key != "curve_risk_nats"})
    print(result["timing"], "total_fit_seconds", sum(fit["fit_seconds"] for fit in fits))
    output = args.results.parent
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": "#657079", "axes.labelcolor": "#26343a", "text.color": "#26343a",
        "xtick.color": "#26343a", "ytick.color": "#26343a", "axes.axisbelow": True,
    })
    plot_tree(result["diagnostics"]["eid"]["tree"]["root"], output / "exact_spt.png")
    plot_pairs(metrics, output / "paired_risk.png")
    plot_learning(metrics, fits[0]["curve_steps"], output / "learning_curves.png")


if __name__ == "__main__":
    main()
