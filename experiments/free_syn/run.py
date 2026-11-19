"""Equal-dimensional Gaussian TM pilot for direct PEID Syn."""
from __future__ import annotations

import argparse
import json
import platform
from pathlib import Path

import numpy as np
import scipy
from scipy.linalg import cho_factor, cho_solve, cholesky, solve_discrete_lyapunov, solve_triangular
from scipy.spatial import cKDTree
from scipy.special import softmax

FS = 2000
LEAD = 10  # 5 ms to the first future sample
SPACING = 4  # 2 ms between samples in a history/future block
TOLERANCE_BITS = 1e-8
RIDGES = (1e-5, 1e-2)
LOG2 = np.log(2.0)


def symmetric(matrix):
    return (matrix + matrix.T) / 2


def channel(x, y, ridge=0.0, weights=None):
    """One conditional affine TM: Gaussian residuals with full output covariance."""
    w = np.full(len(x), 1 / len(x)) if weights is None else weights
    center, target = w @ x, w @ y
    source, response = x - center, y - target
    gram = source.T @ (w[:, None] * source)
    penalized = gram + ridge * np.eye(x.shape[1])
    slope = cho_solve(cho_factor(symmetric(penalized)), source.T @ (w[:, None] * response))
    residual = response - source @ slope
    noise = symmetric(residual.T @ (w[:, None] * residual))
    return slope.T, noise, target - center @ slope


def gaussian_covariance(x):
    centered = x - x.mean(axis=0)
    return symmetric(centered.T @ centered / len(x))


def block_prior(covariance, width):
    prior = np.zeros_like(covariance)
    for start in range(0, len(prior), width):
        group = slice(start, start + width)
        prior[group, group] = covariance[group, group]
    return prior


def information(model, prior, width):
    """Read CMI and conditional total correlation from posterior covariance."""
    coupling, noise, _ = model
    half = len(prior) // (2 * width) * width
    whitening = cholesky(prior, lower=True)
    transformed = coupling @ whitening
    residual_map = solve_triangular(cholesky(noise, lower=True), transformed, lower=True)
    # Factor the precision as R.T @ R without squaring the condition number.
    dimension = len(prior)
    upper = np.linalg.qr(np.vstack((np.eye(dimension), residual_map)), mode="r")
    posterior_factor = solve_triangular(upper, np.eye(dimension))

    def posterior_logdet(rows):
        factor = np.linalg.qr(rows.T, mode="r")
        return 2 * np.log(abs(factor.diagonal())).sum()

    full = -2 * np.log(abs(upper.diagonal())).sum()
    syn = (posterior_logdet(posterior_factor[:half]) +
           posterior_logdet(posterior_factor[half:]) - full) / (2 * LOG2)
    xi = (sum(posterior_logdet(posterior_factor[i:i + width])
              for i in range(0, dimension, width)) - full) / (2 * LOG2)

    # Independently compute log det(I + M M.T) in whitened target coordinates.
    def bits(matrix):
        singular_values = np.linalg.svd(matrix, compute_uv=False)
        return np.log1p(singular_values**2).sum() / (2 * LOG2)

    ei = bits(residual_map)
    residual = bits(residual_map[:, :half]) + bits(residual_map[:, half:]) - ei
    raw = np.asarray([syn, xi, residual])
    below = raw < -TOLERANCE_BITS
    if not np.isfinite(raw).all():
        raise ArithmeticError("Non-finite Syn/Ξ estimate")
    if np.any(below):
        raise ArithmeticError(
            f"Syn/Ξ nonnegativity violation: minimum={raw.min():.12g} bit, "
            f"threshold={-TOLERANCE_BITS:.12g} bit, affected={int(below.sum())}"
        )
    if abs(syn - residual) > TOLERANCE_BITS or syn > xi + TOLERANCE_BITS or xi > ei + TOLERANCE_BITS:
        raise ArithmeticError(f"Syn/Ξ consistency check failed: {syn=}, {residual=}, {xi=}, {ei=}")
    return {"syn_bits": syn, "xi_bits": xi, "ei_bits": ei, "ei_residual_bits": residual,
            "identity_abs_error_bits": abs(syn - residual),
            "negative_within_tolerance": int(np.sum(raw < 0)),
            "residual_condition_number": float(np.linalg.cond(noise))}


def pairs(series, width):
    """Electric contact first, time within contact second. No pair crosses an epoch."""
    anchors = np.arange((width - 1) * SPACING, series.shape[1] - LEAD - (width - 1) * SPACING)
    past = anchors[:, None] + SPACING * np.arange(1 - width, 1)
    future = anchors[:, None] + LEAD + SPACING * np.arange(width)
    return tuple(
        series[:, ticks, :].transpose(0, 1, 3, 2).reshape(-1, series.shape[2] * width)
        for ticks in (past, future)
    )


def gaussian_draw(rng, covariance, n):
    return rng.standard_normal((n, len(covariance))) @ cholesky(covariance, lower=True).T


def coverage(x, evaluate, prior, rng):
    n = min(1024, len(x), len(evaluate))
    ref = x[rng.choice(len(x), n, replace=False)]
    seen = evaluate[rng.choice(len(evaluate), n, replace=False)]
    target = x.mean(axis=0) + gaussian_draw(rng, prior, n)
    scale = np.sqrt(prior.diagonal())
    tree = cKDTree(ref / scale)
    seen_radius = tree.query(seen / scale, k=[20])[0].ravel()
    target_radius = tree.query(target / scale, k=[20])[0].ravel()
    return {"radius_ratio": float(np.median(target_radius) / np.median(seen_radius)),
            "target_past_observed_p95": float(np.mean(target_radius > np.quantile(seen_radius, .95)))}


def predictive_scores(model, x, y):
    slope, noise, intercept = model
    residual = y - (x @ slope.T + intercept)
    root = cholesky(noise, lower=True)
    whitened = solve_triangular(root, residual.T, lower=True)
    log_score = (np.log(2 * np.pi) + 2 * np.log(root.diagonal()).mean() + np.mean(whitened**2)) / (2 * LOG2)
    return {"rmse_train_sd": float(np.sqrt(np.mean(residual**2))),
            "nll_bits_per_coordinate": float(log_score)}


def conditional_from_joint(joint):
    d = len(joint) // 2
    xx, yx = joint[:d, :d], joint[d:, :d]
    slope = cho_solve(cho_factor(xx), yx.T).T
    noise = symmetric(joint[d:, d:] - slope @ yx.T)
    return (slope, noise, np.zeros(d)), xx


def density_ratio_weights(x, observed, prior):
    def squared_mahalanobis(cov):
        return np.sum(solve_triangular(cholesky(cov, lower=True), x.T, lower=True)**2, axis=0)
    # Determinants are constant across the rows and cancel on normalization.
    log_ratio = (squared_mahalanobis(observed) - squared_mahalanobis(prior)) / 2
    return softmax(log_ratio)


class StationaryVAR:
    """Gaussian VAR on observable voltage. Stationary moments integrate omitted lags."""
    def __init__(self, lag_matrices, innovation):
        self.lags = np.asarray(lag_matrices)
        order, dim, _ = self.lags.shape
        self.dim = dim
        self.transition = np.eye(dim * order, k=-dim)
        self.transition[:dim] = np.hstack(self.lags)
        self.radius = float(np.max(abs(np.linalg.eigvals(self.transition))))
        if self.radius >= 1:
            raise ValueError(f"Unstable VAR: spectral radius {self.radius}")
        self.innovation = innovation
        q = np.zeros_like(self.transition)
        q[:dim, :dim] = innovation
        self.stationary = symmetric(solve_discrete_lyapunov(self.transition, q, method="bilinear"))
        np.testing.assert_allclose(self.stationary,
                                   self.transition @ self.stationary @ self.transition.T + q,
                                   atol=1e-8, rtol=1e-7)
        self.autocovs = []
        next_cov = self.stationary[:, :dim]
        for _ in range(LEAD + 2 * SPACING + 1):
            self.autocovs.append(next_cov[:dim])
            next_cov = self.transition @ next_cov

    def pair_cov(self, dim, width):
        past = np.arange(1 - width, 1) * SPACING
        future = LEAD + np.arange(width) * SPACING
        times = np.concatenate((np.tile(past, dim), np.tile(future, dim)))
        contacts = np.tile(np.repeat(np.arange(dim), width), 2)
        covariance = np.empty((len(times), len(times)))
        for i, j in zip(*np.tril_indices(len(times))):
            lag = int(times[i] - times[j])
            a, b = contacts[i], contacts[j]
            if lag < 0:
                lag, a, b = -lag, b, a
            covariance[i, j] = covariance[j, i] = self.autocovs[lag][a, b]
        return covariance

    def trajectories(self, rng, n, length):
        order, dim, _ = self.lags.shape
        state = gaussian_draw(rng, self.stationary, n)
        noise = gaussian_draw(rng, self.innovation, n * (length - 1)).reshape(length - 1, n, dim)
        output = np.empty((n, length, dim))
        output[:, 0] = state[:, :dim]
        for t in range(1, length):
            value = state @ self.transition[:dim].T + noise[t - 1]
            state = np.column_stack((value, state[:, :dim * (order - 1)]))
            output[:, t] = value
        return output


def synthetic_var():
    d = 32
    rng = np.random.default_rng(92013)
    vectors, _ = np.linalg.qr(np.column_stack((np.ones(d), rng.normal(size=(d, d - 1)))))
    frequency = np.r_[8, 50, np.linspace(4, 28, 24), np.linspace(45, 130, 6)]
    damping = np.r_[.995, .998, np.full(24, .985), np.full(6, .955)]
    variance = np.r_[25, 1, np.ones(24), np.full(6, .08)]
    a = 2 * damping * np.cos(2 * np.pi * frequency / FS)
    b = -damping**2
    # Unit innovation variance divided by the resulting stationary variance of each mode.
    innovation = [v / solve_discrete_lyapunov([[ai, bi], [1., 0.]], [[1., 0.], [0., 0.]])[0, 0]
                  for ai, bi, v in zip(a, b, variance)]
    scale = np.sqrt((vectors**2) @ variance)
    transform = vectors / scale[:, None]
    inverse = vectors.T * scale
    return StationaryVAR([(transform * values) @ inverse for values in (a, b)],
                         (transform * innovation) @ transform.T)


def evaluate_synthetic(var, seeds, rows, dimensions):
    records = []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        length = 300
        series = var.trajectories(rng, int(np.ceil(rows / (length - LEAD - 2 * SPACING))), length)
        for width in (1, 2):
            for d in dimensions:
                joint = var.pair_cov(d, width)
                truth, obs = conditional_from_joint(joint)
                prior = block_prior(obs, width)  # analytic population moments
                truth_values = information(truth, prior, width)
                dx = d * width
                held = gaussian_draw(rng, joint, min(2048, rows))
                do_x = gaussian_draw(rng, prior, rows)
                do_y = do_x @ truth[0].T + gaussian_draw(rng, truth[1], rows)
                direct = information(channel(do_x, do_y), prior, width)
                iid = gaussian_draw(rng, joint, rows)
                # Split RNG and reuse the same analytic target for the IID and continuous conditions.
                seq_x, seq_y = pairs(series[:, :, :d], width)
                for mode, x, y in (("iid", iid[:, :dx], iid[:, dx:]),
                                   ("continuous", seq_x[:rows], seq_y[:rows])):
                    fit = channel(x, y, RIDGES[0])
                    w = density_ratio_weights(x, obs, prior)
                    rw = {**information(channel(x, y, RIDGES[0], w), prior, width),
                          "ess": float(1 / (w @ w)), "max_weight": float(w.max())}
                    records.append({
                        "seed": int(seed), "electrodes": d, "width": width, "dimension_x": dx,
                        "dimension_y": dx, "sampling": mode, "n_rows": rows,
                        "truth": truth_values, "oracle_direct_tm": direct,
                        "conditional_tm": {**information(fit, prior, width),
                                           **predictive_scores(fit, held[:, :dx], held[:, dx:])},
                        "true_ratio_weighted_conditional_tm": rw,
                        "coverage": coverage(x, held[:, :dx], prior, rng),
                    })
    return records


def write_json(output, values):
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.name + ".tmp")
    temporary.write_text(json.dumps(values, allow_nan=False, indent=2) + "\n")
    temporary.replace(output)


def metadata():
    return {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
            "syn_tolerance_bits": TOLERANCE_BITS, "sampling_rate_hz": FS, "lead_ms": LEAD * 1000 / FS,
            "within_block_spacing_ms": SPACING * 1000 / FS, "ridge_grid": list(RIDGES)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seeds", type=int, default=12)
    parser.add_argument("--rows", type=int, default=8000)
    args = parser.parse_args()
    var = synthetic_var()
    records = evaluate_synthetic(var, range(611900, 611900 + args.seeds), args.rows, (2, 8, 32))
    write_json(args.output, {**metadata(), "radius": var.radius, "records": records})
    print(f"Verified {len(records)} synthetic comparisons")


if __name__ == "__main__":
    main()
