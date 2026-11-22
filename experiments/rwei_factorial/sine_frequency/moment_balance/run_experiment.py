"""Sweep joint moment order with a fixed uniform intervention and TM readout."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import sys
from time import perf_counter

for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[variable] = "1"

import matplotlib
import numpy as np
from numpy.polynomial.legendre import legvander
from scipy.optimize import minimize
from scipy.special import expit, logit, logsumexp, ndtr, ndtri

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from sine_frequency.active_dimension import run_experiment as sine

ORDERS = (0, 1, 2, 3, 4, 6, 8, 12, 16, 20, 24, 32)
FREQUENCIES = (1, 8)
LAWS = {"uniform_mixture": 0.25, "original_copula": 0.0}
SEEDS = sine.SEEDS
RIDGE = 1e-3
CDF_GRID = 64
TV_GRID = 16
SAMPLING_RATIO = 1.25
MIN_ESS_FRACTION = 0.25
WEIGHT_CAP = 4.0
EXTENDED_FIT_ROWS = 32_000
EXTENDED_ORDERS = (0, 2, 4, 6, 8, 12, 16)
BASE = sine.BASE


def moments(x, max_order):
    degrees = np.array([(a, total - a) for total in range(1, max_order + 1)
                        for a in range(total + 1)])
    scale = np.sqrt(2 * np.arange(max_order + 1) + 1)
    left = legvander(x[:, 0], max_order) * scale
    right = legvander(x[:, 1], max_order) * scale
    return np.ascontiguousarray(left[:, degrees[:, 0]] * right[:, degrees[:, 1]])


def normalized_weights(log_weights):
    return np.exp(log_weights - logsumexp(log_weights))


def fit_moment_weights(features, initial, weight_cap):
    if not features.shape[1]:
        return initial, {"iterations": 0, "gradient_max": 0.0}

    def objective(theta):
        if weight_cap is not None:
            intercept, coefficients = theta[0], theta[1:]
            logits = intercept + features @ coefficients
            ratios = weight_cap * expit(logits)
            value = (weight_cap * np.logaddexp(0, logits).mean() - intercept
                     + 0.5 * RIDGE * (coefficients @ coefficients))
            gradient = np.r_[ratios.mean() - 1, ratios @ features / len(features) + RIDGE * coefficients]
            return value, gradient

        logits = features @ theta
        normalizer = logsumexp(logits)
        weights = np.exp(logits - normalizer)
        value = normalizer - np.log(len(features)) + 0.5 * RIDGE * (theta @ theta)
        return value, weights @ features + RIDGE * theta

    fit = minimize(
        objective, initial, jac=True, method="L-BFGS-B",
        options={"gtol": 2e-7, "ftol": 1e-15, "maxiter": 1200, "maxcor": 20},
    )
    gradient_max = float(np.max(np.abs(fit.jac)))
    if not np.isfinite(fit.x).all() or not np.isfinite(gradient_max) or gradient_max > 1e-6:
        raise ArithmeticError(f"Moment optimization failed: {fit.message}; gradient {gradient_max:g}")
    return fit.x, {"iterations": fit.nit, "gradient_max": gradient_max,
                   "status": str(fit.message)}


def apply_weights(features, theta, weight_cap):
    if weight_cap is None:
        return normalized_weights(features @ theta)
    ratios = weight_cap * expit(theta[0] + features @ theta[1:])
    return ratios / ratios.sum()


def mix_uniform(x, fraction, seed):
    rng = np.random.default_rng(seed)
    selected = rng.random(len(x)) < fraction
    mixed = x.copy()
    mixed[selected] = rng.uniform(-1, 1, (selected.sum(), 2))
    return mixed


def oracle_weights(x, uniform_fraction):
    z1, z2 = ndtri((x.T + 1) / 2)
    rho = BASE.RHO
    log_copula = (-0.5 * np.log1p(-rho**2)
                  + rho * (2 * z1 * z2 - rho * (z1**2 + z2**2)) / (2 * (1 - rho**2)))
    log_p_over_q = np.log1p(-uniform_fraction) + log_copula
    if uniform_fraction:
        log_p_over_q = np.logaddexp(np.log(uniform_fraction), log_p_over_q)
    return normalized_weights(-log_p_over_q)


def cell_indices(x):
    indices = np.minimum(((x + 1) * CDF_GRID / 2).astype(int), CDF_GRID - 1)
    return indices[:, 0] * CDF_GRID + indices[:, 1]


def distance(indices, weights):
    fine = np.bincount(indices, weights, minlength=CDF_GRID**2).reshape(CDF_GRID, CDF_GRID)
    cdf = fine.cumsum(axis=0).cumsum(axis=1)
    uniform_cdf = np.arange(1, CDF_GRID + 1) / CDF_GRID
    cdf_rms = np.sqrt(np.mean((cdf - np.outer(uniform_cdf, uniform_cdf))**2))
    group = CDF_GRID // TV_GRID
    coarse = fine.reshape(TV_GRID, group, TV_GRID, group).sum(axis=(1, 3))
    tv = 0.5 * np.abs(coarse - 1 / TV_GRID**2).sum()
    return float(cdf_rms), float(tv)


def measure(weights, eval_cells, target_cells, outputs):
    cdf, tv = distance(eval_cells, weights)
    ref_cdf, ref_tv = distance(target_cells, weights)
    return {
        "cdf_rms": cdf, "grid_tv": tv,
        "uniform_cdf_rms": ref_cdf, "uniform_grid_tv": ref_tv,
        "cdf_ratio": cdf / ref_cdf, "tv_ratio": tv / ref_tv,
        "ess_fraction": float(1 / (len(weights) * (weights @ weights))),
        "max_weight": float(weights.max()),
        "ei_bits": {str(f): BASE.readout(y, weights).ei_bits for f, y in outputs.items()},
    }


def run_seed(job):
    seed, orders, weight_cap, extended_fit = job
    fit_x, eval_noise, target_x, target_noise, eval_x = sine.original.shared_design(seed)
    target_cells = cell_indices(target_x)
    direct = {
        str(f): BASE.readout(sine.original.signal(target_x, f) + BASE.SIGMA * target_noise).ei_bits
        for f in FREQUENCIES
    }
    runs = {}
    laws = {"uniform_mixture": LAWS["uniform_mixture"]} if extended_fit else LAWS
    for law, fraction in laws.items():
        train = mix_uniform(fit_x, fraction, seed + 83_017)
        if extended_fit:
            rng = np.random.default_rng(seed + 103_021)
            covariance = [[1, BASE.RHO], [BASE.RHO, 1]]
            extra = 2 * ndtr(rng.multivariate_normal([0, 0], covariance,
                                                     size=EXTENDED_FIT_ROWS - len(train))) - 1
            train = np.vstack([train, mix_uniform(extra, fraction, seed + 113_023)])
        evaluation = mix_uniform(eval_x, fraction, seed + 93_019)
        train_features = moments(train, max(orders))
        eval_features = moments(evaluation, max(orders))
        eval_cells = cell_indices(evaluation)
        outputs = {f: sine.original.signal(evaluation, f) + BASE.SIGMA * eval_noise
                   for f in FREQUENCIES}
        theta = np.empty(0) if weight_cap is None else np.array([logit(1 / weight_cap)])
        rows = []
        for order in orders:
            started = perf_counter()
            count = (order + 1) * (order + 2) // 2 - 1
            train_basis = train_features[:, :count]
            eval_basis = eval_features[:, :count]
            parameter_count = count + int(weight_cap is not None)
            initial = np.pad(theta, (0, parameter_count - len(theta)))
            theta, optimization = fit_moment_weights(train_basis, initial, weight_cap)
            fit_seconds = perf_counter() - started
            weights = apply_weights(eval_basis, theta, weight_cap)
            row = measure(weights, eval_cells, target_cells, outputs)
            row.update(order=order, moment_count=count, fit_seconds=fit_seconds,
                       optimization=optimization)
            if count:
                row["train_moment_rms"] = float(np.sqrt(np.mean(
                    (apply_weights(train_basis, theta, weight_cap) @ train_basis)**2)))
                row["eval_moment_rms"] = float(np.sqrt(np.mean((weights @ eval_basis)**2)))
            rows.append(row)
        oracle = measure(oracle_weights(evaluation, fraction), eval_cells, target_cells, outputs)
        runs[law] = {"orders": rows, "oracle": oracle}
    return {"seed": seed, "direct_tm_bits": direct, "laws": runs}


def summarize(records, orders, truth):
    summary = {"laws": {}}
    rng = np.random.default_rng(84_207)
    resamples = rng.integers(0, len(records), size=(10_000, len(records)))

    def bootstrap_interval(values):
        values = np.asarray(values)
        limits = np.quantile(values[resamples].mean(axis=1), [0.025, 0.975])
        return [float(values.mean()), *limits.tolist()]

    direct = {str(f): np.array([r["direct_tm_bits"][str(f)] for r in records]) for f in FREQUENCIES}
    summary["direct_tm"] = {f: {"mae_ci95": bootstrap_interval(abs(v - truth)),
                               "bias_ci95": sine.mean_interval(v - truth)}
                            for f, v in direct.items()}
    keys = ("cdf_rms", "grid_tv", "uniform_cdf_rms", "uniform_grid_tv", "cdf_ratio",
            "tv_ratio", "ess_fraction", "max_weight")
    for law in records[0]["laws"]:
        cases = [r["laws"][law] for r in records]

        def summarize_rows(rows):
            stats = {key: bootstrap_interval([r[key] for r in rows]) for key in keys}
            for key in ("cdf_ratio", "tv_ratio"):
                stats[key] = sine.mean_interval([r[key] for r in rows])
            stats["ei"] = {}
            for f in direct:
                errors = np.array([r["ei_bits"][f] for r in rows]) - truth
                unweighted = np.array([r["orders"][0]["ei_bits"][f] for r in cases]) - truth
                stats["ei"][f] = {
                    "mae_ci95": bootstrap_interval(abs(errors)),
                    "bias_ci95": sine.mean_interval(errors),
                    "paired_mae_minus_direct_ci95": sine.mean_interval(abs(errors) - abs(direct[f] - truth)),
                    "paired_mae_minus_unweighted_ci95": sine.mean_interval(abs(errors) - abs(unweighted)),
                }
            stats["near_sampling_reference"] = (
                min(r["ess_fraction"] for r in rows) >= MIN_ESS_FRACTION
                and all(stats[key][2] <= SAMPLING_RATIO for key in ("cdf_ratio", "tv_ratio"))
            )
            return stats

        points = [summarize_rows([case["orders"][i] for case in cases])
                  for i in range(len(orders))]
        summary["laws"][law] = {
            "orders": dict(zip(orders, points, strict=True)),
            "oracle": summarize_rows([case["oracle"] for case in cases]),
        }
    return summary


def plot(summary, destination):
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
        "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
        "axes.labelcolor": "#242424", "text.color": "#242424",
        "xtick.color": "#242424", "ytick.color": "#242424",
    })
    fig, axes = plt.subplots(2, 3, figsize=(10.8, 5.6), layout="constrained",
                             sharex=True, sharey="col")
    colors = {"cdf": "#684394", "reference": "#595959", "1": "#006C85", "8": "#A74718"}

    def series(ax, x, values, scale, color, label, marker="o", style="-"):
        mean, lower, upper = np.asarray(values).T * scale
        line, = ax.plot(x, mean, linestyle=style, marker=marker, color=color,
                        label=label, linewidth=1.55, markersize=3.6)
        if marker:
            ax.fill_between(x, lower, upper, color=color, alpha=0.13, linewidth=0)
        return line

    for row_number, (law, points) in enumerate(summary["laws"].items()):
        cdf, ei, ess = axes[row_number]
        entries = points["orders"]
        orders = [int(order) for order in entries]
        rows = list(entries.values())
        cdf_line = series(cdf, orders, [r["cdf_rms"] for r in rows], 100,
                          colors["cdf"], "Reweighted input")
        ref_line = series(cdf, orders, [r["uniform_cdf_rms"] for r in rows], 100,
                          colors["reference"], "Uniform sampling reference", None, "--")
        frequency_lines = []
        for f, marker in zip(("1", "8"), ("o", "s"), strict=True):
            frequency_lines.append(series(ei, orders, [r["ei"][f]["mae_ci95"] for r in rows],
                                          1, colors[f], f"RW-EI, frequency {f}", marker))
            direct_error = summary["direct_tm"][f]["mae_ci95"][0]
            ei.axhline(direct_error, color=colors[f], linestyle=":", linewidth=1.1)
        series(ess, orders, [r["ess_fraction"] for r in rows], 100,
               colors["cdf"], "Effective sample fraction")
        cdf.set_yscale("log")
        ei.set_yscale("log")
        cdf.set_ylabel("Joint CDF RMSE (pp)")
        ei.set_ylabel("EI mean absolute error (bit)")
        ess.set_ylabel("Effective sample fraction (%)")
        row_label = "25% uniform mixture" if law == "uniform_mixture" else "Original correlated input"
        ei.set_title(row_label, fontsize=10, pad=6)
        for col, ax in enumerate(axes[row_number]):
            ax.text(0, 1.04, "abcdef"[3 * row_number + col], transform=ax.transAxes,
                    fontsize=11, fontweight="bold", va="bottom")
            ax.grid(axis="y", alpha=0.18, linewidth=0.65)
            ax.set_xticks((0, 4, 8, 16, 24, 32))
            if row_number:
                ax.set_xlabel("Maximum matched order")
    direct_line = matplotlib.lines.Line2D([], [], color="#595959", linestyle=":",
                                          label="Direct intervention TM")
    fig.legend(handles=[cdf_line, ref_line, *frequency_lines, direct_line], loc="outside upper center",
               ncol=5, frameon=False, fontsize=9)
    fig.savefig(destination, dpi=240)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--unbounded", action="store_true")
    parser.add_argument("--extended-fit", action="store_true")
    parser.add_argument("--output", type=Path, default=HERE)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    if args.extended_fit and (args.unbounded or args.smoke):
        parser.error("--extended-fit is a separate bounded follow-up")
    if args.smoke and args.output.resolve() == HERE:
        parser.error("--smoke requires a separate --output directory")

    orders = (0, 2, 8, 32) if args.smoke else ORDERS
    if args.extended_fit:
        orders = EXTENDED_ORDERS
    seeds = SEEDS[:2] if args.smoke else SEEDS
    weight_cap = None if args.unbounded else WEIGHT_CAP
    truth = sine.reference_bits(2)
    np.testing.assert_allclose(truth, sine.reference_bits(2, half_width=18, points=8192),
                               atol=1e-10, rtol=0)
    quadrature_centers, quadrature_weights = BASE._signal_distribution("sin1", 128)
    quadrature = BASE.readout(quadrature_centers, quadrature_weights, BASE.SIGMA, 100)
    np.testing.assert_allclose(truth, quadrature.ei_bits, atol=1e-6, rtol=0)
    started = perf_counter()
    records = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs = [(seed, orders, weight_cap, args.extended_fit) for seed in seeds]
        for result in pool.map(run_seed, jobs):
            records.append(result)
            print(f"Completed paired seed {result['seed']}", flush=True)
    summary = summarize(records, orders, truth)
    args.output.mkdir(parents=True, exist_ok=True)
    payload = {
        "truth_bits": truth, "orders": orders, "frequencies": FREQUENCIES,
        "laws_uniform_fraction": {law: LAWS[law] for law in records[0]["laws"]},
        "latent_correlation": BASE.RHO, "rows_per_split": BASE.N,
        "fit_rows": EXTENDED_FIT_ROWS if args.extended_fit else BASE.N,
        "noise_std": BASE.SIGMA, "tm_bandwidth": BASE.BANDWIDTH, "moment_ridge": RIDGE,
        "ratio_cap_before_normalization": weight_cap, "minimum_ess_fraction": MIN_ESS_FRACTION,
        "cdf_grid": CDF_GRID, "tv_grid": TV_GRID, "near_uniform_ratio": SAMPLING_RATIO,
        "elapsed_seconds": perf_counter() - started, "summary": summary, "records": records,
    }
    result_name = "unbounded_results.json" if args.unbounded else "results.json"
    if args.extended_fit:
        result_name = "extended_fit_results.json"
    (args.output / result_name).write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    if not args.smoke and not args.extended_fit:
        figure_name = "unbounded_moment_order.png" if args.unbounded else "moment_order.png"
        plot(summary, args.output / figure_name)


if __name__ == "__main__":
    main()
