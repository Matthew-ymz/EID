"""Compare the frozen frequency-plot statistics before and after reproduction."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FixedLocator, NullLocator, StrMethodFormatter

ROUTES = (
    ("rw", "RW-EI", "#A23242", "o"),
    ("32", "MLP-EI · 1,185 parameters", "#254B81", "s"),
    ("64", "MLP-EI · 4,417 parameters", "#964E1C", "^"),
    ("128", "MLP-EI · 17,025 parameters", "#006B5D", "D"),
)
Y_TICKS = [0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1, 1.5]


def read_curves(summary, frequencies):
    if sorted(map(int, summary)) != list(frequencies):
        raise ValueError("Frequency grids differ.")
    curves = {}
    for key, *_ in ROUTES:
        rows = [summary[str(k)]["routes"][key] for k in frequencies]
        values = np.array([[row["mae_bits"], *row["mae_ci95_bits"]] for row in rows], dtype=float)
        if not np.isfinite(values).all() or np.any(values <= 0):
            raise ValueError("The MAE and endpoints must be finite and positive for the log axis.")
        if np.any(values[:, 1] > values[:, 0]) or np.any(values[:, 2] < values[:, 0]):
            raise ValueError("A recorded interval does not contain its MAE.")
        curves[key] = values
    return curves


def plot(old_data, new_data, output):
    frequencies = old_data["frequency_grid"]
    if old_data["n_seeds"] != 60 or new_data["raw_tasks"] != 210:
        raise ValueError("Expected the complete paired frequency comparison.")
    if not np.isclose(old_data["truth_ei_bits"], new_data["frequency"]["truth_ei_bits"], atol=1e-12, rtol=0):
        raise ValueError("Old and new curves must use the same EI reference.")
    old = read_curves(old_data["by_frequency"], frequencies)
    new = read_curves(new_data["frequency"]["by_frequency"], frequencies)
    gaps = {key: new[key][:, 0] - old[key][:, 0] for key, *_ in ROUTES}
    key, index = max(
        ((m, i) for m in gaps for i in range(len(frequencies))), key=lambda item: abs(gaps[item[0]][item[1]])
    )
    k, gap = frequencies[index], gaps[key][index]

    style = {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "DejaVu Sans"],
        "font.size": 9,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.edgecolor": "#35404A",
        "axes.labelcolor": "#24313B",
        "text.color": "#24313B",
        "xtick.color": "#35404A",
        "ytick.color": "#35404A",
    }
    with plt.rc_context(style):
        fig, axes = plt.subplot_mosaic(
            [["original", "reproduction"], ["delta", "delta"]],
            figsize=(12.8, 6.05),
            layout="constrained",
            gridspec_kw={"height_ratios": [1.48, 1]},
        )
        before, after, delta = (axes[name] for name in ("original", "reproduction", "delta"))
        after.sharey(before)
        handles = []
        for ax, data, title in (
            (before, old, r"$\bf{a}$  Original · macOS"),
            (after, new, r"$\bf{b}$  Reproduction · Linux"),
        ):
            for m, label, color, marker in ROUTES:
                center, low, high = data[m].T
                (handle,) = ax.plot(
                    frequencies,
                    center,
                    color=color,
                    marker=marker,
                    markerfacecolor="white",
                    markersize=4,
                    linewidth=1.35,
                    label=label,
                )
                ax.vlines(frequencies, low, high, color=color, linewidth=0.85, zorder=4)
                if ax is before:
                    handles.append(handle)
            ax.set(yscale="log", ylim=(0.0085, 1.75), xlim=(0.6, 16.4), xticks=frequencies)
            ax.set_title(title, loc="left", pad=8)
            ax.set_xlabel("Sine frequency k")
            ax.yaxis.set_major_locator(FixedLocator(Y_TICKS))
            ax.yaxis.set_major_formatter(StrMethodFormatter("{x:g}"))
            ax.yaxis.set_minor_locator(NullLocator())
            ax.yaxis.grid(True, color="#E1E7EB", linewidth=0.8)
            ax.set_axisbelow(True)
        before.set_ylabel("Mean absolute EI error (bit, log scale)")
        after.tick_params(axis="y", labelleft=False)

        delta.axhline(0, color="#9BA7B3", linewidth=0.9, zorder=1)
        for m, _, color, marker in ROUTES:
            delta.plot(
                frequencies,
                gaps[m],
                color=color,
                marker=marker,
                markerfacecolor="white",
                linestyle=":" if m == "rw" else "-",
                markersize=3.4,
                linewidth=1.1,
            )
        delta.set_title(r"$\bf{c}$  Change in error", loc="left", pad=8)
        delta.set(
            xlabel="Sine frequency k",
            ylabel="Linux − macOS MAE (bit)",
            xticks=frequencies,
            xlim=(0.6, 16.4),
            ylim=(-0.066, 0.023),
        )
        delta.set_yticks([-0.06, -0.04, -0.02, 0, 0.02])
        delta.yaxis.grid(True, color="#E1E7EB", linewidth=0.8)
        delta.set_axisbelow(True)
        color = next(color for m, _, color, _ in ROUTES if m == key)
        delta.scatter([k], [gap], s=65, facecolors="none", edgecolors=color, linewidths=1.2, zorder=5)
        delta.annotate(
            f"{gap:+.4f} bit at k = {k}\nwidth {key}",
            xy=(k, gap),
            xytext=(k + 1.15, gap - 0.002),
            color=color,
            ha="left",
            va="center",
            arrowprops={"arrowstyle": "-", "color": color, "lw": 0.9, "shrinkB": 5},
            fontsize=9,
        )
        fig.legend(
            handles=handles,
            loc="outside right center",
            frameon=False,
            title="Both runs: 60 seeds\nError bars: pointwise 95% CI",
        )
        fig.savefig(output, dpi=240, bbox_inches="tight", facecolor="white")
        plt.close(fig)
    return k, key, gap


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original", type=Path)
    parser.add_argument("reproduction", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    location = plot(
        json.loads(args.original.read_text()), json.loads(args.reproduction.read_text()), args.output
    )
    print(f"Largest absolute change (frequency, route, signed bit difference): {location}")


if __name__ == "__main__":
    main()
