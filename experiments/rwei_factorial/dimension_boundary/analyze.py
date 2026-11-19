"""Summarize raw EI and Xi estimates and plot the accuracy screen."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import beta

from run import ERROR_LIMIT, METHODS, READERS, SIGN_THRESHOLD, SYN_TOL, jobs_for, reference_bits


KEYS = ("reader", "function", "law", "n", "dimension", "method")
LABELS = {"knn": "Estimated kNN weights", "known": "True weights", "direct": "Direct intervention"}
COLORS = {"knn": "#236399", "known": "#A14724", "direct": "#26745E"}
MARKERS = {"knn": "o", "known": "s", "direct": "^"}
LAW_LABELS = {"matched": "Matched inputs", "first_pair": "One correlated pair", "all_pairs": "All pairs correlated"}
CONFIRMATION_COUNT = 32000
CONFIRMATION_PANELS = (
    ("marginal", "first_pair", (2, 4, 8), "Marginal TM\nOne correlated pair"),
    ("polynomial", "matched", (16,), "Polynomial TM\nMatched inputs"),
)


def interval(successes, count, tail):
    lo = 0.0 if successes == 0 else float(beta.ppf(tail, successes, count - successes + 1))
    hi = 1.0 if successes == count else float(beta.ppf(1 - tail, successes + 1, count - successes))
    return lo, hi


def load_results(directory):
    manifest = json.loads((directory / "manifest.json").read_text())
    runs = sorted(directory.glob("seed_*.json"))
    expected_seeds = set(range(manifest["first_seed"], manifest["first_seed"] + manifest["repeats"]))
    if manifest["stage"] == "pilot":
        expected_seeds = {manifest["first_seed"]}
    actual_seeds = {int(path.stem.removeprefix("seed_")) for path in runs}
    if actual_seeds != expected_seeds:
        raise ValueError(f"Incomplete result set, missing seeds: {sorted(expected_seeds - actual_seeds)}.")
    expected_keys = {
        (reader, function, law, n, dimension, method)
        for _, dimension, n, laws, functions, readers
        in jobs_for(manifest["stage"], manifest["first_seed"], 1, manifest["design"])
        for reader in readers for function in functions for law in laws for method in METHODS
    }
    records = defaultdict(list)
    for path in runs:
        batch = json.loads(path.read_text())["records"]
        seen = set()
        for row in batch:
            key = tuple(row[k] for k in KEYS)
            if key in seen or row["seed"] != int(path.stem.removeprefix("seed_")):
                raise ValueError(f"Duplicate or mismatched record in {path}.")
            if row["status"] not in ("ok", "failed", "unidentified"):
                raise ValueError(f"Unknown result status in {path}.")
            seen.add(key)
            records[key].append(row)
        if seen != expected_keys:
            raise ValueError(f"Recorded cells do not match the experiment design in {path}.")
    if any(len(rows) != len(expected_seeds) for rows in records.values()):
        raise ValueError("Inconsistent condition coverage across seeds.")
    return manifest, records


def describe(rows):
    total = len(rows)
    observed = [r for r in rows if r["status"] == "ok"]
    values = np.array([r["ei_bits"] for r in observed])
    true = rows[0]["truth_bits"]
    errors = values - true
    accurate = int(np.count_nonzero(np.abs(errors) <= ERROR_LIMIT))
    clear_negative = int(np.count_nonzero(values < -SIGN_THRESHOLD))
    accuracy_lower, accuracy_upper = interval(accurate, total, 0.05)
    negative_upper = interval(clear_negative, total, 0.05)[1]
    xi_values = [r["xi_bits"] for r in observed if "xi_bits" in r]
    xi_negative = [v for v in xi_values if v < -SYN_TOL]
    true_xi = None
    if xi_values:
        true_xi = 0.0 if rows[0]["function"] == "single" else 2 * reference_bits("single", 2) - true
    diagnostics = {}
    for field in ("effective_sample_fraction", "maximum_normalized_weight", "rare_region_count",
                  "rare_region_mass", "source_covariance_condition"):
        measures = [r[field] for r in rows if r.get(field) is not None]
        if measures:
            diagnostics["median_" + field] = float(np.median(measures))
    return {
        "truth_bits": true, "n_repeats": total, "successful_fits": len(observed),
        "unidentified": sum(r["status"] == "unidentified" for r in rows),
        "accurate": accurate, "accuracy_ci95": interval(accurate, total, 0.025),
        "accuracy_lower95": accuracy_lower,
        "accuracy_upper95": accuracy_upper,
        "mae_bits": float(np.abs(errors).mean()) if len(errors) else None,
        "bias_bits": float(errors.mean()) if len(errors) else None,
        "min_ei_bits": float(values.min()) if len(values) else None,
        "raw_ei_negative": int(np.count_nonzero(values < 0)),
        "clear_ei_negative": clear_negative,
        "clear_ei_negative_upper95": negative_upper,
        "meets_confirmation_criteria": bool(
            true > ERROR_LIMIT and len(observed) == total and accuracy_lower >= 0.9 and negative_upper <= 0.05
        ),
        "truth_xi_bits": true_xi,
        "xi_count": len(xi_values),
        "xi_tolerance_negative": sum(-SYN_TOL <= v < 0 for v in xi_values),
        "xi_violation": len(xi_negative),
        "min_xi_bits": min(xi_values) if xi_values else None,
        **diagnostics,
    }


def dimensions(data, reader, function, law, n, method):
    selected = {
        d: row for (r, f, p, sample_size, d, m), row in data.items()
        if (r, f, p, sample_size, m) == (reader, function, law, n, method)
    }
    first = (reader, function, "first_pair", n, 2, method)
    if law == "all_pairs" and first in data:
        selected[2] = data[first]
    return sorted(selected.items())


def label_axes(axes):
    for index, ax in enumerate(axes.ravel()):
        ax.spines[["top", "right"]].set_visible(False)
        ax.text(-0.17, 1.06, chr(97 + index), transform=ax.transAxes, weight="bold", fontsize=11)
        ax.grid(axis="y", alpha=0.16, color="#5C6573", linewidth=0.6)
        ax.set_axisbelow(True)


def accuracy_panel(ax, series, ticks):
    for index, (method, values) in enumerate(series.items()):
        rates = np.array([row["accurate"] / row["n_repeats"] for row in values])
        lower, upper = np.array([row["accuracy_ci95"] for row in values]).T
        ax.errorbar(np.arange(len(ticks)) + (index - 1) * 0.10, rates,
                    yerr=np.maximum(0, (rates - lower, upper - rates)),
                    marker=MARKERS[method], ms=4, lw=1.15, elinewidth=0.75, capsize=1.7,
                    color=COLORS[method], label=LABELS[method])
    ax.axhline(0.9, color="#626870", lw=0.85, ls="--")
    ax.set(xticks=np.arange(len(ticks)), xticklabels=ticks, xlim=(-0.28, len(ticks) - 0.68),
           ylim=(-0.05, 1.05), yticks=[0, .25, .5, .75, 1])


def draw_accuracy(data, directory):
    fig, axes = plt.subplots(2, 3, figsize=(10.4, 5.8), sharey=True, layout="constrained")
    label_axes(axes)
    for row, reader in enumerate(READERS):
        for col, (law, title) in enumerate(LAW_LABELS.items()):
            ax = axes[row, col]
            series = {}
            for method in METHODS:
                ds, series[method] = zip(*dimensions(data, reader, "sum", law, 8000, method), strict=True)
            accuracy_panel(ax, series, ds)
            if row == 0:
                ax.set_title(title, fontsize=11, pad=9)
            if col == 0:
                ax.set_ylabel(
                    ("Marginal TM" if reader == "marginal" else "Polynomial TM") + "\nFraction within 0.05 bit"
                )
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.supxlabel("Input dimension", fontsize=10)
    fig.legend(handles, labels, loc="outside upper center", ncol=3, frameon=False)
    fig.savefig(directory / "accuracy.png", dpi=230)
    plt.close(fig)


def draw_confirmation(records, directory):
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 4.1), sharey=True, width_ratios=(2.6, 1.25),
                             layout="constrained")
    label_axes(axes)
    truth = records["marginal", "sum", "first_pair", CONFIRMATION_COUNT, 2, "knn"][0]["truth_bits"]
    weight_labels = {"knn": "kNN weights", "known": "Exact weights", "direct": "Direct intervention"}
    for ax, (reader, law, ds, title) in zip(axes, CONFIRMATION_PANELS, strict=True):
        for i, dimension in enumerate(ds):
            for j, method in enumerate(METHODS):
                rows = records[reader, "sum", law, CONFIRMATION_COUNT, dimension, method]
                values = [row["ei_bits"] for row in rows if row["status"] == "ok"]
                if not values:
                    continue
                center = i + (j - 1) * 0.24
                ax.scatter(center + np.linspace(-0.08, 0.08, len(values)), values,
                           s=8, color=COLORS[method], alpha=0.3, linewidths=0, zorder=2)
                ax.scatter(center, np.median(values), s=38, color=COLORS[method],
                           marker=MARKERS[method], edgecolors="white", linewidths=0.6,
                           label=weight_labels[method] if i == 0 else None, zorder=3)
        ax.axhline(truth, color="#40464E", lw=1, ls="--", label=f"True EI ({truth:.3f} bit)")
        ax.set(xticks=np.arange(len(ds)), xticklabels=ds, xlim=(-0.43, len(ds) - 0.57), title=title)

    axes[0].set_ylabel("Estimated EI (bit)")
    fig.supxlabel(f"Input dimension · {CONFIRMATION_COUNT:,} samples per repeat", fontsize=10)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncol=4, frameon=False)
    fig.savefig(directory / "confirmation.png", dpi=230)
    plt.close(fig)


def draw_diagnostics(data, directory):
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.55), layout="constrained")
    label_axes(axes)
    plots = [
        ("marginal", "sum", "all_pairs", "median_effective_sample_fraction", "Weight ESS / N",
         "All pairs correlated", ("knn", "known")),
        ("marginal", "null", "all_pairs", "raw_ei_negative", "Fraction with EI < 0",
         "True EI = 0", METHODS),
        ("polynomial", "sum", "first_pair", "xi_violation", "Fraction with Ξ < −10⁻⁸ bit",
         "True Ξ = 0.461 bit", METHODS),
    ]
    for ax, (reader, function, law, metric, ylabel, title, methods) in zip(axes, plots, strict=True):
        for i, method in enumerate(methods):
            points = dimensions(data, reader, function, law, 8000, method)
            ds, rows = zip(*points, strict=True)
            values = np.array([r[metric] for r in rows])
            x = np.arange(len(ds)) + (i - 1) * 0.09
            common = dict(marker=MARKERS[method], ms=4, lw=1.3, color=COLORS[method], label=LABELS[method])
            if metric.startswith("median"):
                ax.plot(x, values, **common)
            else:
                rates = values / np.array([r["n_repeats"] for r in rows])
                bounds = np.array([interval(int(v), r["n_repeats"], .025)
                                   for v, r in zip(values, rows, strict=True)]).T
                ax.errorbar(x, rates, yerr=np.maximum(0, (rates - bounds[0], bounds[1] - rates)),
                            capsize=1.7, elinewidth=0.75, **common)
        ax.set(xticks=np.arange(len(ds)), xticklabels=ds, xlim=(-0.28, len(ds) - 0.68),
               ylim=(-0.04, 1.05), yticks=[0, .25, .5, .75, 1], ylabel=ylabel)
        ax.set_title(title, fontsize=11, pad=9)
    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncol=3, frameon=False)
    fig.supxlabel("Input dimension", fontsize=10)
    fig.savefig(directory / "diagnostics.png", dpi=230)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    manifest, records = load_results(args.directory)
    summary = {key: describe(rows) for key, rows in records.items()}
    rows = [{**dict(zip(KEYS, key, strict=True)), **row} for key, row in sorted(summary.items())]
    (args.directory / "summary.json").write_text(json.dumps(rows, indent=2, allow_nan=False) + "\n")
    with plt.rc_context({"font.size": 9, "axes.labelsize": 9, "axes.titlesize": 11,
                         "font.family": "DejaVu Sans"}):
        if manifest["stage"] == "screen":
            draw_accuracy(summary, args.directory)
            draw_diagnostics(summary, args.directory)
        elif manifest["stage"] == "confirm":
            required = (
                (reader, "sum", law, CONFIRMATION_COUNT, d, method)
                for reader, law, ds, _ in CONFIRMATION_PANELS for d in ds for method in METHODS
            )
            if all(key in records for key in required):
                draw_confirmation(records, args.directory)
    print(f"Summarized {sum(len(rows) for rows in records.values())} estimates in {len(summary)} cells.")


if __name__ == "__main__":
    main()
