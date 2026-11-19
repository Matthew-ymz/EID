"""Plot checked summary JSON from the direct Syn pilot."""

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


METHODS = (
    ("oracle_direct_tm", "True channel + TM", "#477585", "o"),
    ("conditional_tm", "Fitted conditional TM", "#2B5DAA", "D"),
    ("true_ratio_weighted_conditional_tm", "True ratios + weighted TM", "#A34D24", "^"),
)


def error(records, method):
    values = [abs(r[method]["syn_bits"] - r["truth"]["syn_bits"]) for r in records]
    return np.mean(values)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("synthetic", type=Path)
    parser.add_argument("local", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    records = json.loads(args.synthetic.read_text())["records"]
    subjects = json.loads(args.local.read_text())["subjects"]
    calibration_cases = [(s["sample"], s["calibrated_simulations"]) for s in subjects]
    calibration_cases.extend((f'{s["sample"]} + 50 Hz', s["shared_line_var"]["records"])
                             for s in subjects if "shared_line_var" in s)
    style = {"font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"], "font.size": 9,
             "axes.spines.top": False, "axes.spines.right": False, "axes.titlelocation": "left"}
    with plt.rc_context(style):
        fig, axes = plt.subplots(2, 2, figsize=(8.7, 6.9), layout="constrained")
        a, b, c, d = axes.flat
        for panel, ax in zip("abcd", axes.flat):
            ax.set_axisbelow(True)
            ax.grid(axis="y", color="#DEE4E9", lw=.65)
            ax.text(-.11, 1.035, panel, transform=ax.transAxes, fontweight="bold", ha="left")

        # Different marker positions show paired methods over the same training samples.
        conditions = [(width, mode) for width in (1, 2) for mode in ("iid", "continuous")]
        for index, (method, label, color, marker) in enumerate(METHODS):
            means = []
            for width, mode in conditions:
                cell = [r for r in records if (r["electrodes"], r["width"], r["sampling"]) == (32, width, mode)]
                means.append(error(cell, method))
            a.scatter(np.arange(4) + (index - 1) * .15, means,
                      s=28, color=color, marker=marker, label=label)
            for j, (_, calibration) in enumerate(calibration_cases):
                cell = [r for r in calibration if r["width"] == 1 and r["sampling"] == "continuous"]
                b.scatter(j + (index - 1) * .15, error(cell, method), s=28, color=color, marker=marker)
        a.set(yscale="log", ylabel="Mean absolute Syn error (bit)", title="Prespecified oscillators",
              xticks=np.arange(4), xticklabels=["32→32\nIndependent", "32→32\nContinuous",
                                               "64→64\nIndependent", "64→64\nContinuous"],
              xlim=(-.45, 3.45))
        b.set(yscale="log", ylabel="Mean absolute Syn error (bit)", title="sEEG-calibrated VAR, 32→32",
              xticks=np.arange(len(calibration_cases)), xticklabels=[label for label, _ in calibration_cases],
              xlim=(-.45, len(calibration_cases) - .55), xlabel="Calibration dataset and model")

        for j, sample in enumerate(subjects):
            raw = [r for r in sample["real"] if r["representation"] == "raw_voltage"]
            band = [r for r in sample["real"] if r["representation"] == "high_gamma_carrier"]
            for width, shift, color, marker in ((1, -.14, "#477585", "o"), (2, .14, "#2B5DAA", "D")):
                for r in (u for u in raw if u["width"] == width):
                    x = j + shift + (r["fold"] - .5) * .08
                    estimate = [v["syn_bits"] for v in r["models"].values()]
                    c.plot([x, x], estimate, color=color, lw=1)
                    c.scatter(x, estimate[0], color=color, marker=marker, s=25)
            for group, shift, color, marker, label in (
                (raw, -.13, "#477585", "o", "Raw voltage"),
                (band, .13, "#A34D24", "^", "High-gamma carrier"),
            ):
                x, values = [], []
                for r in (u for u in group if u["width"] == 1):
                    x.append(j + shift + (r["fold"] - .5) * .08)
                    values.append(r["coverage"]["radius_ratio"])
                d.scatter(x, values, color=color, marker=marker, s=25, label=label if j == 0 else None)

        c.scatter([], [], color="#477585", marker="o", s=25, label="32→32 snapshot")
        c.scatter([], [], color="#2B5DAA", marker="D", s=25, label="64→64 history")
        for ax in (c, d):
            ax.set(xticks=np.arange(3), xticklabels=[s["sample"] for s in subjects], xlabel="Participant",
                   xlim=(-.45, 2.45))
        c.set(title="Real voltage under model intervention", ylabel="Syn (bit)")
        d.axhline(1, color="#818A92", ls="--", lw=.8)
        d.set(title="Real-data coverage, 32→32", ylabel="Intervention / holdout kNN radius")
        # Keep legends outside every plotting area.
        fig.legend(*a.get_legend_handles_labels(), loc="outside upper center", ncol=3, frameon=False)
        c.legend(loc="lower left", bbox_to_anchor=(0, 1.08), ncol=2, frameon=False, fontsize=8)
        d.legend(loc="lower left", bbox_to_anchor=(0, 1.08), ncol=2, frameon=False, fontsize=8)
        fig.savefig(args.output, dpi=250, facecolor="white")
        plt.close(fig)


if __name__ == "__main__":
    main()
