"""Summarize pilot calibration and evaluate the frozen paired comparison."""

from __future__ import annotations

import argparse
import json

import numpy as np

from run import (
    BANDWIDTH, EVALUATION_SEEDS, FUNCTIONS, HERE, MARGIN, PILOT_SEEDS,
)

LABELS = (
    "Linear sum", "Linear difference", "Sine ×1", "Sine ×2", "Sine ×4", "Sine ×8",
    "Tent-folded sine", "Swapped-interval sine", "Absolute-value sum",
    "Step sum", "Product", "Checkerboard",
)
BOOTSTRAP_DRAWS = 100_000


def load(phase, seeds):
    result = json.loads((HERE / "results" / phase / "records.json").read_text())
    if tuple(record["seed"] for record in result["records"]) != seeds:
        raise ValueError(f"{phase} results do not cover the frozen seed list.")
    return result


def _rows(result, name):
    return [row["functions"][name] for row in result["records"]]


def _estimates(rows, route):
    return np.array([row[route]["ei_bits"] for row in rows])


def _errors(signed_errors):
    return {
        "mae_bits": float(np.abs(signed_errors).mean()),
        "signed_bias_bits": float(signed_errors.mean()),
        "max_abs_error_bits": float(np.abs(signed_errors).max()),
    }


def _design_stats(rows, route):
    return _errors(_estimates(rows, route) - _estimates(rows, f"{route}_design"))


def calibration(result):
    bandwidth = result["bandwidth"]
    report = {}
    for name in FUNCTIONS:
        rows = _rows(result, name)
        truth = result["population_truth"][name]["ei_bits"]
        values = {}
        for h in (bandwidth / 2, bandwidth, bandwidth * 2):
            values[str(h)] = {
                sample: _errors(np.array([
                    row["calibration"][str(h)][sample]["ei_bits"]
                    for row in rows
                ]) - truth)
                for sample in ("independent", "independent_weight_profile")
            }
        report[name] = {
            "truth_bits": truth,
            "independent_calibration_by_bandwidth": values,
            "rw_design": _design_stats(rows, "rw"),
            "mlp_design": _design_stats(rows, "mlp"),
        }
    return report


def _calibration_pass(row, bandwidth):
    values = row["independent_calibration_by_bandwidth"][str(bandwidth)]
    return all(
        v["mae_bits"] <= MARGIN
        for v in [*values.values(), row["rw_design"], row["mlp_design"]]
    )


def summarize(result, pilot):
    # A bootstrap unit is an entire seed, paired both across routes and across functions.
    rng = np.random.default_rng(31576)
    n = len(result["records"])
    resampled = rng.integers(0, n, size=(BOOTSTRAP_DRAWS, n))
    family_tail = 0.05 / (2 * len(FUNCTIONS))
    report = {}
    for name in FUNCTIONS:
        rows = _rows(result, name)
        truth = result["population_truth"][name]["ei_bits"]
        item = {"truth_bits": truth}
        errors = {}
        for route in ("rw", "mlp"):
            signed = _estimates(rows, route) - truth
            errors[route] = np.abs(signed)
            bootstrap_mae = errors[route][resampled].mean(axis=1)
            item[route] = dict(
                _errors(signed),
                mae_ci95_bits=np.quantile(bootstrap_mae, [0.025, 0.975]).tolist(),
                design_reader_error=_design_stats(rows, route),
                design_vs_truth=_errors(_estimates(rows, f"{route}_design") - truth),
            )
        delta = errors["rw"] - errors["mlp"]
        low, high = np.quantile(delta[resampled].mean(axis=1), [family_tail, 1 - family_tail])
        item["paired_mae_difference_rw_minus_mlp_bits"] = float(delta.mean())
        item["paired_mae_difference_family95_ci_bits"] = [float(low), float(high)]
        item["reader_pass"] = bool(
            _calibration_pass(pilot[name], result["bandwidth"])
            and all(item[route]["design_reader_error"]["mae_bits"] <= MARGIN for route in errors)
        )
        item["verdict"] = "unresolved"
        if not item["reader_pass"]:
            item["verdict"] = "reader-limited"
        elif low > MARGIN:
            item["verdict"] = "MLP-EI"
        elif high < -MARGIN:
            item["verdict"] = "RW-EI"
        for key in ("target_function_rmse", "observational_function_rmse"):
            item[key] = float(np.mean([row[key] for row in rows]))
        report[name] = item
    return report


def plot(report, destination):
    import matplotlib as mpl
    mpl.use("Agg")
    import matplotlib.pyplot as plt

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
    with mpl.rc_context(style):
        fig, ax = plt.subplots(figsize=(6.5, 5.1), layout="constrained")
        y = np.arange(len(FUNCTIONS))
        styles = (
            ("rw", "RW-EI", "#A23242", "o", -0.15),
            ("mlp", "MLP-EI", "#254B81", "s", 0.15),
        )
        for key, label, color, marker, offset in styles:
            means = np.array([report[name][key]["mae_bits"] for name in FUNCTIONS])
            intervals = np.array([report[name][key]["mae_ci95_bits"] for name in FUNCTIONS])
            ax.errorbar(
                means, y + offset, xerr=(means - intervals[:, 0], intervals[:, 1] - means),
                fmt=marker, color=color, markersize=4.0, markerfacecolor="white",
                capsize=2, elinewidth=1.0, barsabove=True,
                label=label, zorder=3,
            )
        ax.set(yticks=y, yticklabels=LABELS, xlabel="Mean absolute EI error (bit)")
        ax.set_xlim(left=0)
        ax.set_ylim(len(FUNCTIONS) - 0.5, -0.5)
        ax.tick_params(axis="y", length=0, pad=6)
        ax.xaxis.grid(True, color="#E2E7EC", linewidth=0.7)
        ax.set_axisbelow(True)
        ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=False, handlelength=1.5)
        fig.savefig(destination, dpi=300, bbox_inches="tight", pad_inches=0.12)
        plt.close(fig)


def _save(destination, data):
    destination.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def main(phase):
    result = load("pilot", PILOT_SEEDS)
    pilot = calibration(result)
    pilot_summary = {
        "pass": all(_calibration_pass(row, result["bandwidth"]) for row in pilot.values()),
        "bandwidth": result["bandwidth"],
        "acceptance_mae_bits": MARGIN,
        "by_function": pilot,
    }
    _save(HERE / "results" / "pilot" / "summary.json", pilot_summary)
    if phase == "pilot":
        for name, row in pilot.items():
            h = str(result["bandwidth"])
            values = row["independent_calibration_by_bandwidth"][h]
            print(
                name,
                *(f"{v['mae_bits']:.4f}" for v in (*values.values(), row["rw_design"], row["mlp_design"])),
            )
        print(f"Calibration pass: {pilot_summary['pass']}")
        return

    if not pilot_summary["pass"] or result["bandwidth"] != BANDWIDTH:
        raise ValueError("The frozen reader did not pass pilot calibration.")
    evaluation = load("evaluation", EVALUATION_SEEDS)
    if evaluation["run_sha256"] != result["run_sha256"]:
        raise ValueError("Calibration and evaluation source hashes differ.")
    report = summarize(evaluation, pilot)
    _save(HERE / "results" / "evaluation" / "summary.json", {
        "n_seeds": len(EVALUATION_SEEDS),
        "bootstrap_draws": BOOTSTRAP_DRAWS,
        "practical_margin_bits": MARGIN,
        "by_function": report,
    })
    plot(report, HERE / "function_boundary.png")
    for name, row in report.items():
        low, high = row["paired_mae_difference_family95_ci_bits"]
        print(
            f"{name:<14} {row['rw']['mae_bits']:.4f} {row['mlp']['mae_bits']:.4f} "
            f"[{low:+.4f}, {high:+.4f}] {row['verdict']}",
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("pilot", "evaluation"))
    main(parser.parse_args().phase)
