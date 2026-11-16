"""Check the first fitted MFE response density on independent intervention queries."""

import argparse
import json
from math import log, pi, sqrt
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from scipy.special import ndtr, ndtri

from eid.estimators.neural import ConditionalNeuralTM

ORACLE_SEED = 8211
NOISE_SEED = 8210


def density_check(directory, threads):
    started = perf_counter()
    development = json.loads((directory / "development.json").read_text())
    if not development["gate"]["passed"]:
        raise ValueError("The natural-validation baseline gate did not pass.")
    metadata = development["metadata"]
    sigma = 0.10 * metadata["target_std"]
    x_mean = np.asarray(metadata["x_mean"])
    x_std = np.asarray(metadata["x_std"])
    with np.load(directory / "queries.npz") as raw:
        x, means = raw["x"], raw["y"]
        heldout_x, heldout_means = raw["holdout_x"], raw["holdout_y"]
    if len(x) != 8192 or len(heldout_x) != 2048 or sigma <= 0:
        raise ValueError("The fitted and independent held-out intervention pools do not match the protocol.")

    def transform(values):
        return (values - x_mean) / x_std

    torch.set_num_threads(threads)
    noisy = means + np.random.default_rng(NOISE_SEED).normal(0, sigma, size=len(means))
    fit = ConditionalNeuralTM(
        x, noisy[:, None], epochs=100, hidden_features=48, layers=2, batch_size=256,
        learning_rate=8e-4, train_fraction=0.8, seed=ORACLE_SEED + 5000, threads=threads,
        context_transform=transform,
    )
    if not fit.active:
        raise ValueError("EID's context gate rejected the fitted conditional channel.")

    # In one response dimension the affine flow is Gaussian at fixed x. Fit the
    # implied log-density quadratic and check it before using exact expectations.
    def nll(offset):
        return -fit.log_prob((heldout_means + offset * sigma)[:, None], heldout_x)

    center, left, right = nll(0), nll(-1), nll(1)
    curvature = (right + left - 2 * center) / 2
    slope = (right - left) / 2
    if not np.isfinite(curvature).all() or (curvature <= 0).any():
        raise ValueError("The conditional density does not have finite positive Gaussian precision.")
    for offset in (-2, 2):
        np.testing.assert_allclose(nll(offset), center + offset * slope + offset**2 * curvature,
                                   rtol=1e-5, atol=1e-4)
    fitted_std = sigma / np.sqrt(2 * curvature)
    fitted_shift = -sigma * slope / (2 * curvature)
    fitted_nll = center + curvature  # integrate over the exact true Gaussian at each held-out x
    ideal_nll = 0.5 + log(sigma * sqrt(2 * pi))
    width = ndtri(0.95) * fitted_std
    coverage = ndtr((fitted_shift + width) / sigma) - ndtr((fitted_shift - width) / sigma)
    weights = fitted_nll - ideal_nll
    excess = float(weights.mean())
    interval_coverage = float(coverage.mean())
    return {
        "scope": "one density quality check; no subset EI or SPT estimation",
        "lag": metadata["lag"], "train_query_count": len(x), "check_query_count": len(heldout_x),
        "analysis_noise_std": sigma, "noise_seed": NOISE_SEED, "estimator_seed": ORACLE_SEED,
        "fitted_channel_seed": ORACLE_SEED + 5000,
        "fit_diagnostics": fit.diagnostics,
        "ideal_nll_nats": ideal_nll, "fit_nll_nats": float(fitted_nll.mean()),
        "excess_nll_nats": excess, "coverage_90pct": interval_coverage,
        "excess_nll_passed": excess <= 0.05, "coverage_passed": 0.85 <= interval_coverage <= 0.95,
        "passed": excess <= 0.05 and 0.85 <= interval_coverage <= 0.95,
        "conditional_mean_rmse": float(np.sqrt(np.square(fitted_shift).mean())),
        "mean_fitted_std": float(fitted_std.mean()), "seconds": perf_counter() - started, "threads": threads,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--development-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--threads", type=int, default=2, choices=range(1, 9))
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"Output exists: {args.output}")
    result = density_check(args.development_dir, args.threads)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result, indent=2, allow_nan=False))
