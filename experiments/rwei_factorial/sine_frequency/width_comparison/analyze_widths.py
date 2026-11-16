"""Analyze and plot the four paired sine-frequency curves."""

from __future__ import annotations

import json

from run_widths import (
    FREQUENCIES, HERE, NEW_WIDTHS, SEEDS, WIDTHS, common, load_baseline, metadata,
    parameter_count, validate_checkpoint,
)

import analyze_frequency as frequency_analysis
import numpy as np

ROUTES = ("rw", *WIDTHS)
WIDTH_PAIRS = tuple(zip(WIDTHS[:-1], WIDTHS[1:], strict=True))
MARGIN = frequency_analysis.MARGIN


def load():
    baseline = load_baseline()
    path = HERE / "results" / "evaluation" / "records.json"
    evaluation = json.loads(path.read_text())
    expected_metadata = metadata(baseline)
    if any(value != evaluation[key] for key, value in json.loads(json.dumps(expected_metadata)).items()):
        raise ValueError("Recorded evaluation metadata differs from the frozen configuration.")
    expected = {row["seed"]: row for row in baseline["records"]}
    result = {}
    for row in evaluation["records"]:
        seed, width = row["seed"], row["width"]
        if width not in NEW_WIDTHS or (seed, width) in result:
            raise ValueError(f"Unexpected evaluation seed or width: {seed}, {width}.")
        validate_checkpoint(row, seed, width, expected[seed], evaluation["source_sha256"])
        result[(seed, width)] = row
    if set(result) != {(seed, width) for seed in SEEDS for width in NEW_WIDTHS}:
        raise ValueError("Evaluation does not cover every seed and new width.")
    smoke = json.loads((HERE / "results" / "smoke.json").read_text())
    if smoke["source_sha256"] != evaluation["source_sha256"] or not smoke["passed"]:
        raise ValueError("A matching, successful compatibility test is required.")
    return baseline, evaluation, result, smoke


def errors_by_frequency(baseline, outcomes, truth, index):
    report = {}
    for frequency in FREQUENCIES:
        k = str(frequency)
        old = [row["phase_zero"][k] for row in baseline["records"]]
        by_route = {
            "rw": old,
            32: old,
            **{width: [outcomes[(seed, width)]["phase_zero"][k] for seed in SEEDS] for width in NEW_WIDTHS},
        }
        routes = {}
        absolute, design_absolute = {}, {}
        for width, cases in by_route.items():
            route = "rw" if width == "rw" else "mlp"
            item = frequency_analysis.route_summary(cases, route, truth, index)
            item["reader_check"] = "passed" if item["reader_vs_design"]["mae_bits"] <= MARGIN else "failed"
            if route == "mlp":
                item.update(frequency_analysis.diagnostics(cases))
                item["parameter_count"] = parameter_count(width)
            absolute[width] = np.abs(frequency_analysis.column(cases, route) - truth)
            design_absolute[width] = np.abs(frequency_analysis.column(cases, f"{route}_design") - truth)
            routes[width] = item

        comparisons = {}
        for narrow, wide in WIDTH_PAIRS:
            family_size = len(WIDTH_PAIRS) * len(FREQUENCIES)
            item = frequency_analysis.contrast(absolute[wide] - absolute[narrow], index, family_size)
            item["design_reference"] = frequency_analysis.contrast(
                design_absolute[wide] - design_absolute[narrow], index, family_size,
            )
            item["reader_check"] = (
                "passed" if all(routes[width]["reader_check"] == "passed" for width in (narrow, wide))
                else "failed"
            )
            lo, hi = item["ci95_bits"]
            item["verdict"] = "unresolved"
            if item["reader_check"] == "failed":
                item["verdict"] = "reader-limited"
            elif hi < -MARGIN:
                item["verdict"] = "wider lower"
            elif lo > MARGIN:
                item["verdict"] = "narrower lower"
            comparisons[f"{narrow}_to_{wide}"] = item
        report[frequency] = {"routes": routes, "adjacent_width_comparisons": comparisons}
    return report


def runtime_summary(baseline, outcomes):
    report = {}
    for width in WIDTHS:
        rows = baseline["records"] if width == 32 else [outcomes[(seed, width)] for seed in SEEDS]
        fit_times = [case["fit_seconds"] for row in rows for case in row["phase_zero"].values()]
        report[width] = {
            "fit_count": len(fit_times),
            "median_fit_seconds": float(np.median(fit_times)),
            "total_fit_seconds_across_workers": float(np.sum(fit_times)),
            "run_context": "cached baseline" if width == 32 else "new shared run",
        }
    return report


def plot_frequencies(summary, destination):
    import matplotlib as mpl
    mpl.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FixedLocator, NullLocator, StrMethodFormatter

    style = {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "DejaVu Sans"],
        "font.size": 9,
        "axes.labelsize": 10,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.edgecolor": "#35404A",
        "axes.labelcolor": "#24313B",
        "xtick.color": "#24313B",
        "ytick.color": "#24313B",
        "savefig.facecolor": "white",
    }
    styles = (
        ("rw", "RW-EI", "#A23242", "o"),
        (32, "MLP-EI · 1,185 parameters", "#254B81", "s"),
        (64, "MLP-EI · 4,417 parameters", "#964E1C", "^"),
        (128, "MLP-EI · 17,025 parameters", "#006B5D", "D"),
    )
    with mpl.rc_context(style):
        fig, ax = plt.subplots(figsize=(8.0, 3.9), layout="constrained")
        for route, label, color, marker in styles:
            rows = [summary[k]["routes"][route] for k in FREQUENCIES]
            averages = [row["mae_bits"] for row in rows]
            intervals = np.array([row["mae_ci95_bits"] for row in rows])
            if np.any(intervals <= 0):
                raise ValueError("The log-scale frequency plot requires positive intervals.")
            ax.plot(
                FREQUENCIES, averages, marker=marker, color=color, label=label,
                markerfacecolor="white", markersize=4, linewidth=1.2,
            )
            ax.vlines(FREQUENCIES, intervals[:, 0], intervals[:, 1], color=color, linewidth=0.85, zorder=4)
        ax.set(
            xlabel="Sine frequency k", ylabel="Mean absolute EI error (bit, log scale)",
            xticks=FREQUENCIES, yscale="log", xlim=(0.65, 16.4),
        )
        ax.yaxis.set_major_locator(FixedLocator([0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1, 1.5]))
        ax.yaxis.set_major_formatter(StrMethodFormatter("{x:g}"))
        ax.yaxis.set_minor_locator(NullLocator())
        ax.yaxis.grid(True, color="#E2E7EC", linewidth=0.7)
        ax.set_axisbelow(True)
        ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=False, handlelength=1.7)
        fig.savefig(destination, dpi=300, bbox_inches="tight", pad_inches=0.12)
        plt.close(fig)


def main():
    baseline, evaluation, outcomes, smoke = load()
    truth = evaluation["truth"]["ei_bits"]
    index = frequency_analysis.bootstrap_indices(len(SEEDS), 32548)
    by_frequency = errors_by_frequency(baseline, outcomes, truth, index)
    summary = {
        "n_seeds": len(SEEDS),
        "frequency_grid": FREQUENCIES,
        "source_sha256": evaluation["source_sha256"],
        "n_bootstrap": frequency_analysis.DRAWS,
        "practical_margin_bits": MARGIN,
        "truth_ei_bits": truth,
        "counts": evaluation["parameter_counts"],
        "wall_seconds_new_widths": evaluation["wall_seconds"],
        "timings_by_width": runtime_summary(baseline, outcomes),
        "compatibility_smoke_differences": smoke["width_32_differences"],
        "by_frequency": by_frequency,
    }
    common._write_json(HERE / "results" / "summary.json", summary)
    plot_frequencies(by_frequency, HERE / "sine_frequency_widths.png")
    for k, row in by_frequency.items():
        print(f"{k:>2}", *(f"{row['routes'][route]['mae_bits']:.4f}" for route in ROUTES))


if __name__ == "__main__":
    main()
