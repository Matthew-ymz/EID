"""Extend the original sine channel to more active input coordinates."""

import argparse
import hashlib
import json
import math
import platform
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
from time import perf_counter

import matplotlib
import numpy as np
import scipy
from scipy.special import j0, ndtr, ndtri, xlogy
from scipy.stats import t

matplotlib.use("Agg")

HERE = Path(__file__).resolve().parent
FACTORIAL = HERE.parents[1]
sys.path.insert(0, str(FACTORIAL))
from noise_curve import run as legacy
from sine_frequency import run_frequency as original


DIMENSIONS = (2, 4, 8, 16, 32)
FREQUENCIES = (1, 8)
SEEDS = original.SEEDS[:12]
BASE = original.previous


def signal(x, k):
    return 0.8 * np.sqrt(2 / x.shape[1]) * np.sin(k * np.pi * x).sum(axis=1)


def reference_bits(dimension, *, half_width=12, points=4096):
    # Each sine of a uniform integer number of periods has characteristic function J0.
    step = 2 * half_width / points
    omega = 2 * np.pi * np.fft.rfftfreq(points, step)
    scale = 0.8 * np.sqrt(2 / dimension)
    phi = j0(scale * omega) ** dimension * np.exp(-0.5 * (BASE.SIGMA * omega) ** 2)
    density = np.fft.irfft(phi, n=points) / step
    if density.min() < -1e-12 or abs(density.sum() * step - 1) > 1e-10:
        raise ArithmeticError(f"Output density failed numerical checks at dimension {dimension}.")
    density = np.maximum(density, 0)  # roundoff in the tails of the density
    return float(-step * xlogy(density, density).sum() / np.log(2) - BASE.NOISE_ENTROPY)


@lru_cache
def archive():
    path = HERE.parent / "results/primary/records.json"
    data = json.loads(path.read_text())
    return data["truth"]["ei_bits"], {row["seed"]: row for row in data["records"]}


def check_reference():
    archived, _ = archive()
    np.testing.assert_allclose(reference_bits(2), archived, rtol=0, atol=1e-6)
    for d in DIMENSIONS:
        np.testing.assert_allclose(
            reference_bits(d), reference_bits(d, half_width=18, points=8192), rtol=0, atol=1e-10,
        )


def extra_columns(seed):
    return np.random.default_rng(seed).uniform(-1, 1, (max(DIMENSIONS) - 2, BASE.N)).T


def observed_extra_columns(first_two, seed, law):
    independent = extra_columns(seed + 71_009)
    if law == "first_pair":
        return independent
    # Sample the common Gaussian factor conditional on the original pair.
    # This preserves the original 2-D sample and gives every latent pair
    # correlation rho in the expanded sample.
    rho = BASE.RHO
    first_latent = ndtri(0.5 * (first_two + 1))
    common = (
        rho / (1 + rho) * first_latent.sum(axis=1)
        + np.sqrt(rho * (1 - rho) / (1 + rho))
        * np.random.default_rng(seed + 73_013).standard_normal(len(first_two))
    )
    latent = common[:, None] + np.sqrt(1 - rho) * ndtri(0.5 * (independent + 1))
    return 2 * ndtr(latent) - 1


def extend(first_two, extra, d):
    return first_two if d == 2 else np.column_stack([first_two, extra[:, :d - 2]])


def mean_pair_correlation(x, weights=None):
    covariance = np.cov(x, rowvar=False, aweights=weights)
    scale = np.sqrt(covariance.diagonal())
    pairs = np.triu_indices(x.shape[1], k=1)
    return float(np.mean((covariance / np.outer(scale, scale))[pairs]))


def run_seed(job):
    seed, dimensions, frequencies, observed_law = job
    started = perf_counter()
    design = original.shared_design(seed)
    x_obs, e_obs, x_do, e_do, _ = design
    _, archived = archive()
    archived = archived[seed]
    if BASE._array_digest(*design) != archived["shared_arrays_sha256"]:
        raise ValueError(f"Historical two-dimensional sample mismatch at seed {seed}.")
    obs_extra = observed_extra_columns(x_obs, seed, observed_law)
    do_extra = extra_columns(seed + 72_011)
    rows = []
    for d in dimensions:
        x = extend(x_obs, obs_extra, d)
        target = extend(x_do, do_extra, d)
        weights = legacy.old.estimate_product_density_ratio_knn(x, k=BASE.K, seed=seed)
        weights /= weights.sum()
        if d == 2:
            np.testing.assert_allclose(weights, BASE.weight_ratio(x, seed), rtol=0, atol=1e-15)
        observed_correlation = mean_pair_correlation(x)
        reweighted_correlation = mean_pair_correlation(x, weights)
        for k in frequencies:
            y = signal(x, k) + BASE.SIGMA * e_obs
            truth = signal(target, k)
            estimate = BASE.fit_mlp(x, y, seed)(target)
            rw = BASE.readout(y, weights)
            mlp = BASE.readout(estimate + BASE.SIGMA * e_do)
            oracle = BASE.readout(truth + BASE.SIGMA * e_do)
            observed = BASE.readout(y)
            row = {
                "seed": seed, "dimension": d, "frequency": k,
                "truth_bits": reference_bits(d),
                "rw_bits": rw.ei_bits, "mlp_bits": mlp.ei_bits,
                "direct_tm_bits": oracle.ei_bits, "unweighted_bits": observed.ei_bits,
                "rw_ess": float(1 / (weights @ weights)),
                "rw_max_weight": float(weights.max()),
                "observed_pair_correlation": observed_correlation,
                "rw_pair_correlation": reweighted_correlation,
                "mlp_target_rmse": float(np.sqrt(np.mean((estimate - truth) ** 2))),
                "mlp_target_signal_variance": float(estimate.var()),
                "mlp_parameters": 32 * d + 1121,
            }
            if d == 2:
                old = archived["phase_zero"][str(k)]["rw"]["ei_bits"]
                row["rw_archive_gap_bits"] = abs(rw.ei_bits - old)
                if row["rw_archive_gap_bits"] > 1e-10:
                    raise ValueError(f"Historical RW-EI mismatch: {row}.")
            rows.append(row)
    return seed, rows, perf_counter() - started


def mean_interval(values):
    values = np.asarray(values)
    mean = values.mean()
    half = t.ppf(0.975, len(values) - 1) * values.std(ddof=1) / np.sqrt(len(values))
    return [float(mean), float(mean - half), float(mean + half)]


def summarize(rows):
    grouped = {}
    for k in FREQUENCIES:
        grouped[k] = []
        for d in DIMENSIONS:
            cases = sorted((r for r in rows if (r["frequency"], r["dimension"]) == (k, d)),
                           key=lambda r: r["seed"])
            if [r["seed"] for r in cases] != list(SEEDS):
                raise ValueError(f"Missing paired results for {k=}, {d=}.")
            truth = cases[0]["truth_bits"]
            methods = {}
            for method in ("rw", "mlp", "direct_tm", "unweighted"):
                values = np.array([r[f"{method}_bits"] for r in cases])
                methods[method] = {
                    "mean_ci95_bits": mean_interval(values),
                    "mae_bits": float(np.mean(abs(values - truth))),
                    "negative_count": int(np.count_nonzero(values < 0)),
                }
            paired = [abs(r["rw_bits"] - truth) - abs(r["mlp_bits"] - truth) for r in cases]
            grouped[k].append({
                "dimension": d, "truth_bits": truth, "methods": methods,
                "paired_mae_rw_minus_mlp_ci95_bits": mean_interval(paired),
                "rw_ess_median": float(np.median([r["rw_ess"] for r in cases])),
                "observed_pair_correlation_mean": float(np.mean([r["observed_pair_correlation"] for r in cases])),
                "rw_pair_correlation_mean": float(np.mean([r["rw_pair_correlation"] for r in cases])),
                "mlp_target_rmse_mean": float(np.mean([r["mlp_target_rmse"] for r in cases])),
                "mlp_target_signal_variance_mean": float(
                    np.mean([r["mlp_target_signal_variance"] for r in cases])
                ),
            })
    endpoints = {}
    for k in FREQUENCIES:
        cases = {(r["seed"], r["dimension"]): r for r in rows if r["frequency"] == k}
        lo, hi = DIMENSIONS[0], DIMENSIONS[-1]
        endpoints[k] = {
            method: mean_interval([
                (cases[s, hi][f"{method}_bits"] - cases[s, hi]["truth_bits"])
                - (cases[s, lo][f"{method}_bits"] - cases[s, lo]["truth_bits"])
                for s in SEEDS
            ]) for method in ("rw", "mlp")
        }
    return grouped, endpoints


def plot(summary, observed_law, path):
    import matplotlib.pyplot as plt

    with plt.rc_context({"font.size": 10, "axes.titlesize": 11}):
        fig, axes = plt.subplots(1, 2, figsize=(8.5, 4.0), sharey=True, layout="constrained")
        for ax, k, letter in zip(axes, FREQUENCIES, ("a", "b"), strict=True):
            points = summary[k]
            dims = np.array([p["dimension"] for p in points])
            ax.plot(dims, [p["truth_bits"] for p in points], color="#4B5056", ls="--",
                    lw=1.2, label="True EI", zorder=1)
            for method, label, color, marker, offset in (
                ("rw", "RW-EI", "#A23242", "o", -0.055),
                ("mlp", "MLP-EI", "#285C93", "s", 0.055),
            ):
                mean, lo, hi = np.asarray([p["methods"][method]["mean_ci95_bits"] for p in points]).T
                ax.errorbar(dims * 2**offset, mean, yerr=[mean - lo, hi - mean], color=color,
                            marker=marker, lw=1.4, ms=4.6, capsize=2.2, label=label)
            ax.set_xscale("log", base=2)
            ax.set(xticks=dims, xticklabels=dims, title=f"Sine frequency k = {k}",
                   xlim=(dims[0] * .83, dims[-1] * 1.2))
            ax.spines[["top", "right"]].set_visible(False)
            ax.grid(axis="y", color="#DBE0E5", lw=0.6)
            ax.set_axisbelow(True)
            ax.text(-0.12, 1.03, letter, transform=ax.transAxes, weight="bold", fontsize=11)
        axes[0].set_ylabel("Estimated EI (bit)")
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="outside upper center", ncol=3, frameon=False)
        label = "Number of active input coordinates · 8,000 samples"
        if observed_law == "all_correlated":
            label += f" · all observed pairs: ρ = {BASE.RHO:g}"
        fig.supxlabel(label, fontsize=10)
        fig.savefig(path, dpi=240, facecolor="white")
        plt.close(fig)


def main():
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--observed-law", choices=("first_pair", "all_correlated"), default="first_pair")
    args = parser.parse_args()
    check_reference()
    started = perf_counter()
    jobs = [(seed, DIMENSIONS, FREQUENCIES, args.observed_law) for seed in SEEDS]
    if args.smoke:
        jobs = [
            (SEEDS[0], (2,), FREQUENCIES, args.observed_law),
            (SEEDS[1], (32,), FREQUENCIES, args.observed_law),
        ]
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        for seed, records, seconds in executor.map(run_seed, jobs):
            rows.extend(records)
            print(f"seed {seed}: {len(records)} paired cases in {seconds:.1f} s", flush=True)
    if args.smoke:
        print(json.dumps(rows, allow_nan=False, indent=2))
        return
    summary, endpoints = summarize(rows)
    data = {
        "unit": "bit", "n_observed": BASE.N, "n_intervention": BASE.N,
        "signal_variance_target": 0.64, "rho_first_pair": BASE.RHO, "noise_sd": BASE.SIGMA,
        "observed_law": args.observed_law,
        "rho_other_pairs": BASE.RHO if args.observed_law == "all_correlated" else 0.0,
        "rw_neighbors": BASE.K, "marginal_bandwidth": BASE.BANDWIDTH, "mlp": original.BASE_CONFIG,
        "numpy": np.__version__, "scipy": scipy.__version__, "torch": str(torch.__version__),
        "python": platform.python_version(), "platform": platform.platform(),
        "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "historical_readout_sha256": hashlib.sha256(Path(BASE.__file__).read_bytes()).hexdigest(),
        "elapsed_seconds": perf_counter() - started, "rows": rows, "summary": summary,
        "paired_signed_bias_change_2_to_32_ci95_bits": endpoints,
    }
    prefix = "" if args.observed_law == "first_pair" else "all_correlated_"
    (HERE / f"{prefix}results.json").write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    plot(summary, args.observed_law, HERE / f"{prefix}ei_by_dimension.png")
    print(f"{len(rows)} paired cases completed in {perf_counter() - started:.1f} s.", flush=True)


if __name__ == "__main__":
    main()
