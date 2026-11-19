"""Rebuild the paired 8k screenshot panels using one fitted joint TM per case."""

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
from time import perf_counter

import matplotlib
import numpy as np
from scipy.integrate import trapezoid
from scipy.special import roots_legendre, xlogy

matplotlib.use("Agg")

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from reproduce import (BIT_TOLERANCE, FREQUENCIES, LEFT_RHOS, LEFT_SEEDS, RIGHT_SEEDS, ROOT, WIDTHS,
                       marginal, runtime)
from summarize import interval, left_rows

sys.path.insert(0, str(ROOT))
from noise_curve import run as copula
from sine_frequency import run_frequency as frequency
from eid import estimate_mi
from eid.estimators.transport_map import fit_polynomial_triangular_transport_map_density


DEGREE = 5
N = 8000
RHO = 0.9
SIGMA = 0.3
INTEGRATION_BITS = 1e-4
ROUTES = {
    "joint": ("Single-joint RW-EI", "#077368", "o"),
    "rw": ("Original RW-EI", "#a23242", "D"),
    "observed": ("Observed MI (TM)", "#78588c", "s"),
    "mlp_original": ("MLP-EI", "#285c93", "^"),
    "mlp32": ("MLP-EI · 1,185", "#285c93", "s"),
    "mlp64": ("MLP-EI · 4,417", "#a36222", "^"),
    "mlp128": ("MLP-EI · 17,025", "#75617d", "v"),
}


@lru_cache
def uniform_rule(order):
    nodes, weights = roots_legendre(order)
    a, b = np.meshgrid(nodes, nodes, indexing="ij")
    return np.column_stack([a.ravel(), b.ravel()]), np.outer(weights, weights).ravel() / 4


def integrate_target(means, masses, scale, bins):
    grid = np.linspace(means.min() - 9 * scale, means.max() + 9 * scale, bins)
    out = np.empty(len(grid))
    for start in range(0, len(grid), 64):
        section = grid[start : start + 64]
        z = (section[:, None] - means) / scale
        out[start : start + len(section)] = np.exp(-0.5 * z**2) @ masses
    out /= np.sqrt(2 * np.pi) * scale
    mass = float(trapezoid(out, grid))
    if abs(mass - 1) > 1e-9:
        raise ArithmeticError(f"Interventional target density integrates to {mass:.12g}.")
    entropy = -trapezoid(xlogy(out, out), grid)
    conditional_entropy = np.log(scale) + 0.5 * np.log(2 * np.pi * np.e)
    return float((entropy - conditional_entropy) / np.log(2)), abs(mass - 1)


def integrated_ei(fit):
    scale = float(fit.residual_scales[-1])
    previous = None
    for order in (24, 48, 96, 192):
        x, w = uniform_rule(order)
        ei, mass_error = integrate_target(fit._conditional_mean(2, x), w, scale, 16 * order)
        if not np.isfinite(ei) or ei < -1e-10:
            raise ArithmeticError(f"Invalid integrated EI {ei:.12g} bit.")
        if previous is not None:
            grid_error = abs(ei - previous)
            if grid_error <= INTEGRATION_BITS:
                return ei, mass_error, grid_error, order
        previous = ei
    raise ArithmeticError(f"Target integration did not converge: {grid_error:.12g} bit on order {order}.")


def joint_estimate(x, y, target_x, target_mean):
    fit = fit_polynomial_triangular_transport_map_density(np.column_stack([x, y]), degree=DEGREE)
    mean = fit._conditional_mean(2, x)
    scale = float(fit.residual_scales[-1])
    log_normalizer = np.log(np.sqrt(2 * np.pi) * scale)
    # The final conditional Gaussian integrates to one. Evaluating it at its
    # mean and removing its height gives the X marginal of this very joint.
    log_px = fit.log_prob(np.column_stack([x, mean])) + log_normalizer
    log_ratio = -np.log(4) - log_px
    weights = np.exp(log_ratio - log_ratio.max())
    weights /= weights.sum()
    # In the continuous integral the ratio cancels the X marginal, leaving
    # a uniform X density times the fitted conditional Gaussian.
    ei, mass_error, grid_error, order = integrated_ei(fit)
    signal_error = fit._conditional_mean(2, target_x) - target_mean
    return {
        "joint": ei,
        "joint_weight_ess": float(1 / (weights @ weights)),
        "conditional_residual_sd": scale,
        "conditional_mean_rmse_on_target": float(np.sqrt(np.mean(signal_error**2))),
        "mass_error": mass_error,
        "grid_error_bits": grid_error,
        "source_quadrature_order": order,
    }


@lru_cache
def original_frequency():
    data = ROOT / "sine_frequency"
    primary = json.loads((data / "results/primary/records.json").read_text())
    wide = json.loads((data / "width_comparison/results/evaluation/records.json").read_text())
    return primary["truth"]["ei_bits"], {
        **{(r["seed"], 32): r for r in primary["records"]},
        **{(r["seed"], r["width"]): r for r in wide["records"]},
    }


historical_copula = lru_cache(maxsize=1)(left_rows)


def run_seed(job):
    panel, seed, values = job
    rows = []
    if panel == "copula":
        history = historical_copula()
        target_x = np.random.default_rng(seed + 10009).uniform(-1, 1, (N, 2))
        target_mean = copula.mechanism(target_x, "original")
        for rho in values:
            reference = history[seed, rho]
            x, y = copula.samples(N, rho, seed, "original")
            weights = copula.old.estimate_product_density_ratio_knn(x, k=20, seed=seed)
            prior_rw = estimate_mi(x, y, unit="bits", estimator_options={
                "degree": DEGREE, "joint_order": "source_first", "sample_weight": weights,
            }).value
            estimates = {key: reference["estimates"][key] for key in ("rw", "observed", "mlp_original")}
            estimates.update(joint_estimate(x, y, target_x, target_mean))
            rows.append({"panel": panel, "seed": seed, "level": rho, "truth": reference["truth"],
                         **estimates, "baseline_gap_bits": abs(prior_rw - estimates["rw"])})
    else:
        truth, history = original_frequency()
        design = frequency.shared_design(seed)
        x, noise, target_x, *_ = design
        arrays_sha256 = frequency.previous._array_digest(*design)
        hashes = {history[seed, width]["shared_arrays_sha256"] for width in WIDTHS}
        if hashes != {arrays_sha256}:
            raise ValueError(f"Historical data hash mismatch at frequency seed {seed}: {arrays_sha256}.")
        weights = frequency.previous.weight_ratio(x, seed)
        for k in values:
            reference = history[seed, 32]["phase_zero"][str(k)]
            y = frequency.signal(x, k) + SIGMA * noise
            prior_rw = marginal(x, y, SIGMA, frequency.previous.BANDWIDTH, weights)["ei_bits"]
            rows.append({
                "panel": panel, "seed": seed, "level": k, "truth": truth,
                "rw": reference["rw"]["ei_bits"], "baseline_gap_bits": abs(prior_rw - reference["rw"]["ei_bits"]),
                **{f"mlp{w}": history[seed, w]["phase_zero"][str(k)]["mlp"]["ei_bits"] for w in WIDTHS},
                **joint_estimate(x, y, target_x, frequency.signal(target_x, k)),
            })
    for row in rows:
        if row["baseline_gap_bits"] > BIT_TOLERANCE or not np.isfinite(row["baseline_gap_bits"]):
            raise ValueError(f"Historical RW-EI parity failed: {row}.")
    return rows


def describe(rows):
    keys = ("joint", "rw", "observed", "mlp_original") if rows[0]["panel"] == "copula" else (
        "joint", "rw", *[f"mlp{width}" for width in WIDTHS]
    )
    (truth,) = {row["truth"] for row in rows}
    draw = np.random.default_rng(32548).integers(0, len(rows), size=(10000, len(rows)))
    summary = {}
    paired = {}
    joint_error = abs(np.array([r["joint"] for r in rows]) - truth)
    for key in keys:
        values = np.array([r[key] for r in rows])
        errors = abs(values - truth)
        summary[key] = {
            "mean_ei_ci95": interval(values),
            "mae": float(errors.mean()),
            "mae_ci95": np.quantile(errors[draw].mean(axis=1), [0.025, 0.975]).tolist(),
        }
        if key not in ("joint", "observed"):
            differences = joint_error - errors
            paired[key] = {
                "mean_difference": float(differences.mean()),
                "ci95": np.quantile(differences[draw].mean(axis=1), [0.025, 0.975]).tolist(),
            }
    return {"level": rows[0]["level"], "truth": truth, "repeats": len(rows),
            "methods": summary, "paired_absolute_error_difference": paired,
            "mean_conditional_residual_sd": float(np.mean([row["conditional_residual_sd"] for row in rows])),
            "mean_conditional_mean_rmse_on_target": float(
                np.mean([row["conditional_mean_rmse_on_target"] for row in rows])
            )}


def plot_panel(ax, points, keys, metric):
    levels = [p["level"] for p in points]
    if metric == "ei":
        truth = points[0]["truth"]
        ax.axhline(truth, color="#434951", lw=1, ls="--", label=f"True EI ({truth:.3f} bit)")
    for key in keys:
        label, color, marker = ROUTES[key]
        values = [p["methods"][key] for p in points]
        if metric == "ei":
            mean, lo, hi = np.array([v["mean_ei_ci95"] for v in values]).T
        else:
            mean = np.array([v["mae"] for v in values])
            lo, hi = np.array([v["mae_ci95"] for v in values]).T
        ax.errorbar(levels, mean, yerr=[mean - lo, hi - mean], label=label, color=color, marker=marker,
                    lw=1.65 if key == "joint" else 1.05, ms=4.3, capsize=1.8, elinewidth=0.8)
    ax.set(xticks=levels, ylabel="Estimated EI (bit)" if metric == "ei" else "Mean absolute EI error (bit)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#DBE0E5", lw=0.6)
    ax.set_axisbelow(True)


def plots(results):
    import matplotlib.pyplot as plt

    freq_keys = ("joint", "rw", "mlp32", "mlp64", "mlp128")
    with plt.rc_context({"font.size": 9, "axes.titlesize": 10}):
        fig, (a, b) = plt.subplots(1, 2, figsize=(13, 4.2), layout="constrained")
        plot_panel(a, results["copula"], ("joint", "rw", "observed", "mlp_original"), "ei")
        a.set(xlabel="Copula parameter ρ", title="Copula sweep")
        a.set_ylabel("Information (bit)")
        plot_panel(b, results["frequency"], freq_keys, "ei")
        b.set(xlabel="Sine frequency k", title="Frequency sweep · ρ = 0.9")
        for ax, letter in ((a, "a"), (b, "b")):
            ax.text(-0.11, 1.04, letter, transform=ax.transAxes, weight="bold", fontsize=11)
            ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False)
        fig.savefig(HERE / "estimates.png", dpi=240, facecolor="white")
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(8.4, 4.05), layout="constrained")
        plot_panel(ax, results["frequency"], freq_keys, "mae")
        ax.set(yscale="log", xlabel="Sine frequency k", title="Frequency sweep · ρ = 0.9")
        ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False)
        fig.savefig(HERE / "frequency_mae.png", dpi=240, facecolor="white")
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    started = perf_counter()
    jobs = [("copula", s, LEFT_RHOS) for s in LEFT_SEEDS]
    jobs += [("frequency", s, FREQUENCIES) for s in RIGHT_SEEDS]
    if args.smoke:
        jobs = [("copula", LEFT_SEEDS[0], (0.0, 0.9)), ("frequency", RIGHT_SEEDS[0], (1, 2, 8, 16))]
    _, w = uniform_rule(24)
    independent, _ = integrate_target(np.zeros_like(w), w, SIGMA, 384)
    if abs(independent) > 1e-10:
        raise ValueError(f"Independent channel check failed: {independent:.12g} bit.")
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        rows = [row for batch in executor.map(run_seed, jobs) for row in batch]
    print(f"{len(rows)} checked fits in {perf_counter() - started:.1f} s", flush=True)
    if args.smoke:
        for row in rows:
            print(row)
        return
    results = {
        panel: [describe([r for r in rows if (r["panel"], r["level"]) == (panel, level)])
                for level in values]
        for panel, values in (("copula", LEFT_RHOS), ("frequency", FREQUENCIES))
    }
    artifact = {
        "runtime": runtime(), "joint_degree": DEGREE, "n": N, "unit": "bit",
        "elapsed_seconds": perf_counter() - started, "summary": results, "rows": rows,
    }
    (HERE / "results.json").write_text(json.dumps(artifact, allow_nan=False, indent=2) + "\n")
    plots(results)


if __name__ == "__main__":
    main()
