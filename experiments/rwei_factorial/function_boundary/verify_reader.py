"""Independent, unbinned density-quadrature checks of the common readout."""
import json
from pathlib import Path

import numpy as np
from scipy.integrate import trapezoid
from scipy.special import ndtr

from run import N, NOISE_ENTROPY, SIGMA, population_truth, readout, signal, weight_ratio


def direct_entropy(centers, weights, width, points=6001):
    weights = np.asarray(weights, dtype=float)
    weights = weights / weights.sum()
    grid = np.linspace(min(centers) - 10 * width, max(centers) + 10 * width, points)
    density = np.empty_like(grid)
    for start in range(0, points, 64):
        z = (grid[start:start + 64, None] - centers[None, :]) / width
        density[start:start + 64] = np.exp(-z * z / 2) @ weights / (width * np.sqrt(2 * np.pi))
    entropy = -trapezoid(density * np.log2(np.maximum(density, 1e-300)), grid)
    return float(entropy - NOISE_ENTROPY), float(trapezoid(density, grid))


def main():
    truth = population_truth()
    checks = {}
    # Independently specified discrete response laws, without using the truth helper.
    for name, centers, weights in (
        ("checker4", np.array([-.8, .8]), np.array([.5, .5])),
        ("step_add", np.array([-np.sqrt(1.28), 0, np.sqrt(1.28)]), np.array([.25, .5, .25])),
    ):
        exact, mass = direct_entropy(centers, weights, SIGMA)
        checks[name] = {"direct_ei_bits": exact, "mass": mass,
                        "absolute_difference_bits": abs(exact - truth[name]["ei_bits"])}

    # Linear-sum signal has a triangular density; convolve it analytically with Gaussian noise.
    a = np.sqrt(.96)
    y = np.linspace(-2 * a - 10 * SIGMA, 2 * a + 10 * SIGMA, 20001)
    def integrated_cdf(t):
        return t * ndtr(t / SIGMA) + SIGMA * np.exp(-.5 * (t / SIGMA)**2) / np.sqrt(2 * np.pi)
    p = (integrated_cdf(y + 2 * a) - 2 * integrated_cdf(y) + integrated_cdf(y - 2 * a)) / (4 * a * a)
    # Cancellation in the analytic tail formula can create machine-level negatives.
    assert p.min() > -1e-14
    positive = p > 0
    integrand = np.zeros_like(p)
    integrand[positive] = -p[positive] * np.log2(p[positive])
    linear_ei = float(trapezoid(integrand, y) - NOISE_ENTROPY)
    checks["linear_sum"] = {"direct_ei_bits": linear_ei, "mass": float(trapezoid(p, y)),
                             "absolute_difference_bits": abs(linear_ei - truth["linear_sum"]["ei_bits"])}

    candidates = []
    for seed in range(51000, 51010):
        rng = np.random.default_rng(seed)
        x = 2 * ndtr(rng.multivariate_normal([0, 0], [[1, .9], [.9, 1]], size=N)) - 1
        eps = rng.standard_normal(N)
        w = weight_ratio(x, seed)
        candidates.append((float(1 / (w @ w)), seed, x, eps, w))
    ess, seed, x, eps, w = min(candidates, key=lambda row: row[0])
    for name in ("sin8", "checker4"):
        y = signal(name, x) + SIGMA * eps
        direct, mass = direct_entropy(y, w, .05)
        fast = readout(y, w, .05).ei_bits
        checks["weighted_" + name] = {"seed": seed, "ess": ess, "direct_ei_bits": direct,
            "fast_ei_bits": fast, "mass": mass, "absolute_difference_bits": abs(direct - fast)}
    assert max(v["absolute_difference_bits"] for v in checks.values()) < 1e-4
    out = Path(__file__).with_name("independent_checks.json")
    out.write_text(json.dumps(checks, indent=2, allow_nan=False) + "\n")
    print(json.dumps(checks, indent=2))


if __name__ == "__main__":
    main()
