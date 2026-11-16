"""Analyze paired frequency, phase, and capacity comparisons."""

from __future__ import annotations

import argparse
import json

from run_frequency import (
    CAPACITY_FREQUENCIES, FREQUENCIES, HERE, HIGH, PHASE_FREQUENCIES, PHASES,
    ROBUST_SEEDS, SEEDS, previous,
)

import numpy as np

ROUTES = ("rw", "mlp")
DRAWS = 100_000
ALPHA = 0.05
MARGIN = 0.05
OLD_FREQUENCIES = (1, 2, 4, 8)


def load(stage, seeds):
    payload = json.loads((HERE / "results" / stage / "records.json").read_text())
    if tuple(row["seed"] for row in payload["records"]) != seeds:
        raise ValueError(f"{stage} records do not match the frozen seed list.")
    return payload


def bootstrap_indices(n, seed):
    return np.random.default_rng(seed).integers(0, n, size=(DRAWS, n))


def contrast(samples, index, family_size=1):
    tail = ALPHA / (2 * family_size)
    draws = samples[index].mean(axis=1)
    return {
        "mean_bits": float(np.mean(samples)),
        "ci95_bits": np.quantile(draws, [tail, 1 - tail]).tolist(),
    }


def column(cases, key):
    return np.array([case[key]["ei_bits"] for case in cases])


def errors(signed):
    return {
        "mae_bits": float(np.mean(np.abs(signed))),
        "signed_bias_bits": float(np.mean(signed)),
        "signed_error_sd_bits": float(np.std(signed, ddof=1)),
        "signed_error_q05_q50_q95_bits": np.quantile(signed, [0.05, 0.5, 0.95]).tolist(),
        "absolute_error_q05_q50_q95_bits": np.quantile(np.abs(signed), [0.05, 0.5, 0.95]).tolist(),
    }


def route_summary(cases, route, truth, index):
    raw = column(cases, route)
    reference = column(cases, f"{route}_design")
    return {
        **errors(raw - truth),
        "mean_ei_bits": float(raw.mean()),
        "mae_ci95_bits": contrast(np.abs(raw - truth), index)["ci95_bits"],
        "reader_vs_design": errors(raw - reference),
        "design_vs_truth": errors(reference - truth),
        "negative_ei_count": int(np.count_nonzero(raw < 0)),
        "max_grid_gap_bits": float(max(case[route]["grid_error_bits"] for case in cases)),
    }


def diagnostics(cases):
    keys = [
        "observational_function_rmse", "target_function_rmse", "observed_signal_variance",
        "weighted_observed_signal_variance", "target_signal_variance",
        "predicted_target_signal_variance", "fit_seconds", "elapsed_seconds",
    ]
    result = {
        f"mean_{key}": float(np.mean([case[key] for case in cases]))
        for key in keys if key in cases[0]
    }
    variances = np.array([case["predicted_target_signal_variance"] for case in cases])
    bounds = 0.5 * np.log2(1 + variances / previous.SIGMA**2)
    if np.any(column(cases, "mlp_design") - bounds > 0.002):
        raise ValueError("Convolved MLP design EI exceeds its variance bound.")
    result["mean_mlp_design_ei_variance_upper_bound_bits"] = float(bounds.mean())
    return result


def lower_error(item):
    if item["reader_check"] != "passed":
        return "reader-limited"
    low, high = item["rw_minus_mlp"]["ci95_bits"]
    if low > MARGIN:
        return "MLP-EI"
    if high < -MARGIN:
        return "RW-EI"
    return "unresolved"


def direction(item):
    if item["reader_check"] != "passed":
        return "reader-limited"
    low, high = item["ci95_bits"]
    if low > MARGIN:
        return "practical increase"
    if high < -MARGIN:
        return "practical decrease"
    if low > 0:
        return "increase"
    if high < 0:
        return "decrease"
    return "unresolved"


def high_minus_low(per_frequency, k0=1):
    return np.mean([per_frequency[k] for k in HIGH], axis=0) - per_frequency[k0]


def _prior_replication(by_frequency, payload):
    original = HERE.parent / "function_boundary" / "results" / "evaluation" / "records.json"
    historical = json.loads(original.read_text())
    historical_seeds = [row["seed"] for row in historical["records"]]
    if len(historical_seeds) != 30 or len(set(historical_seeds)) != 30 or set(historical_seeds).intersection(SEEDS):
        raise ValueError("Historical and fresh seed lists must be disjoint, with 30 unique original seeds.")
    shared = ("n_observed", "n_intervention", "known_noise_sigma", "bandwidth", "knn_k")
    if any(historical[key] != payload[key] for key in shared) or historical["rho"] != payload["latent_rho"]:
        raise ValueError("Historical and fresh data, noise, or readout settings differ.")
    if historical["run_sha256"] != payload["source_sha256"]["function_boundary/run.py"]:
        raise ValueError("Historical and fresh baseline code hashes differ.")
    return {
        "prior_seed_count": len(historical["records"]),
        "prior_seeds": historical_seeds,
        "prior_run_sha256": historical["run_sha256"],
        "by_frequency": {
            k: {
                route: {
                    "prior": errors(np.array([
                        row["functions"][f"sin{k}"][route]["ei_bits"]
                        for row in historical["records"]
                    ]) - historical["population_truth"][f"sin{k}"]["ei_bits"]),
                    "fresh_mae_bits": by_frequency[k][route]["mae_bits"],
                }
                for route in ROUTES
            }
            for k in OLD_FREQUENCIES
        },
    }


def summarize_primary(payload):
    result = {}
    records = payload["records"]
    truth = payload["truth"]["ei_bits"]
    index = bootstrap_indices(len(records), 48395)
    absolute = {route: {} for route in ROUTES}
    design_absolute = {route: {} for route in ROUTES}
    reader_ok = {route: {} for route in ROUTES}
    for k in FREQUENCIES:
        cases = [row["phase_zero"][str(k)] for row in records]
        item = {route: route_summary(cases, route, truth, index) for route in ROUTES}
        for route in ROUTES:
            absolute[route][k] = np.abs(column(cases, route) - truth)
            design_absolute[route][k] = np.abs(column(cases, f"{route}_design") - truth)
            reader_ok[route][k] = item[route]["reader_vs_design"]["mae_bits"] <= MARGIN
        observed = column(cases, "observed_design")
        rw_design = column(cases, "rw_design")
        mlp_design = column(cases, "mlp_design")
        item.update(
            rw_minus_mlp=contrast(absolute["rw"][k] - absolute["mlp"][k], index, len(FREQUENCIES)),
            rw_minus_mlp_design=contrast(np.abs(rw_design - truth) - np.abs(mlp_design - truth), index, len(FREQUENCIES)),
            reader_check=(
                "passed" if all(reader_ok[r][k] for r in ROUTES)
                else "failed"
            ),
            observed_design_vs_truth=errors(observed - truth),
            rw_design_minus_observed_design=errors(rw_design - observed),
            **diagnostics(cases),
        )
        item["verdict"] = lower_error(item)
        result[k] = item

    changes = {}
    for route in ROUTES:
        changes[route] = {}
        for before, after in zip(FREQUENCIES[:-1], FREQUENCIES[1:], strict=True):
            family = 2 * (len(FREQUENCIES) - 1)
            item = contrast(absolute[route][after] - absolute[route][before], index, family)
            item["design_reference"] = contrast(
                design_absolute[route][after] - design_absolute[route][before], index, family,
            )
            item["reader_check"] = "passed" if reader_ok[route][before] and reader_ok[route][after] else "failed"
            item["direction"] = direction(item)
            changes[route][f"{before}->{after}"] = item

    plateau = {}
    for k in FREQUENCIES[2:]:
        family = len(FREQUENCIES) - 2
        item = contrast(absolute["rw"][k] - absolute["rw"][2], index, family)
        item["design_reference"] = contrast(design_absolute["rw"][k] - design_absolute["rw"][2], index, family)
        item["reader_check"] = "passed" if reader_ok["rw"][k] and reader_ok["rw"][2] else "failed"
        low, high = item["ci95_bits"]
        item["within_practical_margin"] = bool(item["reader_check"] == "passed" and low > -MARGIN and high < MARGIN)
        plateau[k] = item
    low_high = {}
    for route in ROUTES:
        item = contrast(high_minus_low(absolute[route]), index, len(ROUTES))
        item["design_reference"] = contrast(high_minus_low(design_absolute[route]), index, len(ROUTES))
        item["reader_check"] = "passed" if all(reader_ok[route][k] for k in (1, *HIGH)) else "failed"
        item["direction"] = direction(item)
        low_high[route] = item
    return {
        "n_seeds": len(records),
        "n_bootstrap": DRAWS,
        "absolute_practical_margin_bits": MARGIN,
        "truth_ei_bits": truth,
        "by_frequency": result,
        "adjacent_mae_change": changes,
        "high_minus_low_mae": low_high,
        "rw_vs_k2_mae": plateau,
        "original_replication": _prior_replication(result, payload),
        "effective_sample_size_min_median_max": np.quantile(
            [row["effective_sample_size"] for row in records], [0, 0.5, 1],
        ).tolist(),
        "maximum_normalized_weight_min_median_max": np.quantile(
            [row["max_normalized_weight"] for row in records], [0, 0.5, 1],
        ).tolist(),
        "run_wall_seconds": payload["wall_seconds"],
        "source_sha256": payload["source_sha256"],
    }


def _match_robust_design(primary, robust):
    if primary["source_sha256"] != robust["source_sha256"]:
        raise ValueError("Primary and robustness stages have inconsistent provenance.")
    for left, right in zip(primary["records"][:len(ROBUST_SEEDS)], robust["records"], strict=True):
        for key in ("seed", "shared_arrays_sha256", "weights_sha256"):
            if left[key] != right[key]:
                raise ValueError(f"Stages do not match on {key} for seed {left['seed']}.")


def summarize_phase(primary, phase, index):
    truth = primary["truth"]["ei_bits"]
    report = {}
    for label in PHASES:
        results = {}
        absolute = {route: {} for route in ROUTES}
        design_absolute = {route: {} for route in ROUTES}
        reader_ok = {route: {} for route in ROUTES}
        for k in PHASE_FREQUENCIES:
            cases = [row["phase"][label][str(k)] for row in phase["records"]]
            baseline = [row["phase_zero"][str(k)] for row in primary["records"][:len(ROBUST_SEEDS)]]
            item = {}
            for route in ROUTES:
                absolute[route][k] = np.abs(column(cases, route) - truth)
                design_absolute[route][k] = np.abs(column(cases, f"{route}_design") - truth)
                base_abs = np.abs(column(baseline, route) - truth)
                base_design_abs = np.abs(column(baseline, f"{route}_design") - truth)
                item[route] = route_summary(cases, route, truth, index)
                reader_ok[route][k] = item[route]["reader_vs_design"]["mae_bits"] <= MARGIN
                zero_reader_pass = np.abs(column(baseline, route) - column(baseline, f"{route}_design")).mean() <= MARGIN
                item[route].update(
                    phase_zero_mae_bits=float(base_abs.mean()),
                    mae_delta_vs_phase_zero=contrast(absolute[route][k] - base_abs, index),
                    design_delta_vs_phase_zero=contrast(design_absolute[route][k] - base_design_abs, index),
                    phase_contrast_reader_check="passed" if reader_ok[route][k] and zero_reader_pass else "failed",
                )
            results[k] = dict(
                item,
                **diagnostics(cases),
                rw_minus_mlp=contrast(absolute["rw"][k] - absolute["mlp"][k], index),
                rw_minus_mlp_design=contrast(design_absolute["rw"][k] - design_absolute["mlp"][k], index),
                reader_check="passed" if all(reader_ok[route][k] for route in ROUTES) else "failed",
                observed_design_vs_truth=errors(column(cases, "observed_design") - truth),
            )
        high_low = {}
        for route in ROUTES:
            item = contrast(high_minus_low(absolute[route]), index)
            item["design_reference"] = contrast(high_minus_low(design_absolute[route]), index)
            item["reader_check"] = "passed" if all(reader_ok[route][k] for k in (1, *HIGH)) else "failed"
            high_low[route] = item
        low_adjacent = {}
        for route in ROUTES:
            item = contrast(absolute[route][2] - absolute[route][1], index)
            item["design_reference"] = contrast(design_absolute[route][2] - design_absolute[route][1], index)
            item["reader_check"] = "passed" if reader_ok[route][1] and reader_ok[route][2] else "failed"
            low_adjacent[route] = item
        report[label] = {
            "by_frequency": results,
            "high_minus_low_mae": high_low,
            "k2_minus_k1_mae": low_adjacent,
        }
    return report


def summarize_capacity(primary, capacity, index):
    truth = primary["truth"]["ei_bits"]
    report = {}
    for k in CAPACITY_FREQUENCIES:
        cases = [row["strong"][str(k)] for row in capacity["records"]]
        baseline = [row["phase_zero"][str(k)] for row in primary["records"][:len(ROBUST_SEEDS)]]
        absolute = np.abs(column(cases, "mlp") - truth)
        base_abs = np.abs(column(baseline, "mlp") - truth)
        rw_abs = np.abs(column(baseline, "rw") - truth)
        strong_design_abs = np.abs(column(cases, "mlp_design") - truth)
        base_design_abs = np.abs(column(baseline, "mlp_design") - truth)
        rw_design_abs = np.abs(column(baseline, "rw_design") - truth)
        strong_summary, baseline_summary = [route_summary(case, "mlp", truth, index) for case in (cases, baseline)]
        rw_reader_pass = np.abs(column(baseline, "rw") - column(baseline, "rw_design")).mean() <= MARGIN
        capacity_reader_pass = all(summary["reader_vs_design"]["mae_bits"] <= MARGIN
                                   for summary in (strong_summary, baseline_summary))
        report[k] = {
            "strong": strong_summary,
            "baseline": baseline_summary,
            "baseline_rw_mae_bits": float(rw_abs.mean()),
            "strong_minus_baseline_mae": contrast(absolute - base_abs, index),
            "strong_minus_rw_mae": contrast(absolute - rw_abs, index),
            "strong_minus_baseline_design_mae": contrast(strong_design_abs - base_design_abs, index),
            "strong_minus_rw_design_mae": contrast(strong_design_abs - rw_design_abs, index),
            "reader_check": "passed" if capacity_reader_pass and rw_reader_pass else "failed",
            "baseline_diagnostics": diagnostics(baseline),
            "strong_diagnostics": diagnostics(cases),
        }
    return report


def summarize_robustness(primary, phase, capacity):
    _match_robust_design(primary, phase)
    _match_robust_design(primary, capacity)
    index = bootstrap_indices(len(ROBUST_SEEDS), 71736)
    return {
        "n_seeds": len(ROBUST_SEEDS),
        "seeds": ROBUST_SEEDS,
        "phase": summarize_phase(primary, phase, index),
        "capacity": summarize_capacity(primary, capacity, index),
        "phase_wall_seconds": phase["wall_seconds"],
        "capacity_wall_seconds": capacity["wall_seconds"],
    }


def plot(summary, destination):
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
    with mpl.rc_context(style):
        fig, ax = plt.subplots(figsize=(6.6, 3.6), layout="constrained")
        for route, label, color, marker in (
            ("rw", "RW-EI", "#A23242", "o"),
            ("mlp", "MLP-EI", "#254B81", "s"),
        ):
            averages = np.array([summary[k][route]["mae_bits"] for k in FREQUENCIES])
            intervals = np.array([summary[k][route]["mae_ci95_bits"] for k in FREQUENCIES])
            if np.any(intervals <= 0):
                raise ValueError("The log-scale frequency plot requires positive intervals.")
            ax.plot(
                FREQUENCIES, averages, marker=marker, color=color,
                markerfacecolor="white", markersize=4, linewidth=1.1, label=label,
            )
            ax.vlines(FREQUENCIES, intervals[:, 0], intervals[:, 1], color=color, linewidth=0.9, zorder=4)
        ax.set(xlabel="Sine frequency k", ylabel="Mean absolute EI error (bit, log scale)", xticks=FREQUENCIES)
        ax.set_yscale("log")
        ax.yaxis.set_major_locator(FixedLocator([0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1, 1.5]))
        ax.yaxis.set_major_formatter(StrMethodFormatter("{x:g}"))
        ax.yaxis.set_minor_locator(NullLocator())
        ax.set_xlim(0.65, 16.4)
        ax.yaxis.grid(True, color="#E2E7EC", linewidth=0.7)
        ax.set_axisbelow(True)
        ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=False, handlelength=1.5)
        fig.savefig(destination, dpi=300, bbox_inches="tight", pad_inches=0.12)
        plt.close(fig)


def main(stage):
    primary = load("primary", SEEDS)
    summary = summarize_primary(primary)
    previous._write_json(HERE / "results" / "primary" / "summary.json", summary)
    plot(summary["by_frequency"], HERE / "sine_frequency.png")
    if stage == "all":
        phase, capacity = load("phase", ROBUST_SEEDS), load("capacity", ROBUST_SEEDS)
        previous._write_json(
            HERE / "results" / "robustness.json", summarize_robustness(primary, phase, capacity),
        )
    for freq, item in summary["by_frequency"].items():
        contrast_item = item["rw_minus_mlp"]
        lo, hi = contrast_item["ci95_bits"]
        print(
            f"{freq:>2}  {item['rw']['mae_bits']:.4f}  {item['mlp']['mae_bits']:.4f}  "
            f"[{lo:+.4f}, {hi:+.4f}]  {item['verdict']}",
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("primary", "all"))
    main(parser.parse_args().stage)
