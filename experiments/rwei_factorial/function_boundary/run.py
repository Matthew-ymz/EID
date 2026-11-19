"""Paired two-route EI benchmark with a common Gaussian-mixture marginal TM."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
import hashlib
import json
import math
import multiprocessing
import os
from pathlib import Path
import platform
import sys
import time

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
import scipy
from numpy.polynomial.legendre import leggauss
from scipy.integrate import trapezoid
from scipy.special import ndtr, ndtri
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
N = 8000
RHO = 0.9
SIGMA = 0.3
BANDWIDTH = 0.05
K = 20
MARGIN = 0.05
LN2 = math.log(2)
HALF_LOG_2PI = 0.5 * math.log(2 * math.pi)
NOISE_ENTROPY = (HALF_LOG_2PI + math.log(SIGMA) + 0.5) / LN2
PILOT_SEEDS = tuple(range(51000, 51010))
EVALUATION_SEEDS = tuple(range(52000, 52030))
FUNCTIONS = (
    "linear_sum", "linear_diff", "sin1", "sin2", "sin4", "sin8", "tent_sine",
    "swapped_sine", "abs_sum", "step_add", "product", "checker4",
)


def signal(name, x):
    a, b = x.T
    match name:
        case "linear_sum":
            return math.sqrt(0.96) * (a + b)
        case "linear_diff":
            return math.sqrt(0.96) * (a - b)
        case "sin1" | "sin2" | "sin4" | "sin8":
            k = int(name[-1])
            return 0.8 * np.sin(k * np.pi * x).sum(axis=1)
        case "tent_sine":
            return 0.8 * np.sin(np.pi * (1 - 2 * np.abs(x))).sum(axis=1)
        case "swapped_sine":
            transformed = x.copy()
            transformed[(-0.5 <= x) & (x < 0)] += 0.5
            transformed[(0 <= x) & (x < 0.5)] -= 0.5
            return 0.8 * np.sin(np.pi * transformed).sum(axis=1)
        case "abs_sum":
            return math.sqrt(3.84) * (np.abs(a) + np.abs(b) - 1)
        case "step_add":
            return 0.8 * (np.sign(a) + np.sign(b)) / math.sqrt(2)
        case "product":
            return 2.4 * a * b
        case "checker4":
            return 0.8 * np.sign(np.sin(4 * np.pi * a)) * np.sign(np.sin(4 * np.pi * b))
        case _:
            raise ValueError(f"Unknown response function {name!r}")


@dataclass(frozen=True)
class MarginalReadout:
    ei_bits: float
    mass_error: float
    map_density_error: float
    map_mean: float
    map_second_moment: float
    grid_error_bits: float


def _deposit(centers, weights, step):
    """Preserve mass and center mean by distributing to adjacent grid nodes."""
    lower = math.floor(float(centers.min()) / step)
    positions = centers / step - lower
    left = np.floor(positions).astype(np.int64)
    fraction = positions - left
    size = int(left.max()) + 2
    bins = np.bincount(left, weights * (1 - fraction), minlength=size)
    bins += np.bincount(left + 1, weights * fraction, minlength=size)
    return bins


def _tm_entropy(centers, weights, width, bins_per_width):
    """Evaluate the discretized mixture's map and its analytic Jacobian."""
    step = width / bins_per_width
    center_mass = _deposit(centers, weights, step)
    radius = 10 * bins_per_width
    z = np.arange(-radius, radius + 1) / bins_per_width
    density = np.convolve(center_mass, np.exp(-z * z / 2 - HALF_LOG_2PI) / width)

    # Gaussian cell masses integrate the same mixture analytically between
    # evaluation nodes. Integrate separately from either tail for stability.
    edges = (np.arange(-radius - 1, radius + 1) + 0.5) / bins_per_width
    gaussian_cells = np.diff(ndtr(edges))
    right = edges[:-1] >= 0
    gaussian_cells[right] = np.diff(-ndtr(-edges))[right]
    cells = np.convolve(center_mass, gaussian_cells)

    # Evaluate F at actual density grid nodes, using a shifted cell grid.
    half_cells = np.diff(ndtr(z))
    right = z[:-1] >= 0
    half_cells[right] = np.diff(-ndtr(-z))[right]
    intervals = np.convolve(center_mass, half_cells)
    left_cdf = np.r_[0.0, np.cumsum(intervals)]
    right_cdf = np.r_[np.cumsum(intervals[::-1])[::-1], 0.0]
    valid = (density > 0) & (left_cdf > 0) & (right_cdf > 0)
    map_value = np.zeros_like(density)
    map_value[valid] = np.where(
        left_cdf[valid] < right_cdf[valid],
        ndtri(left_cdf[valid]),
        -ndtri(right_cdf[valid]),
    )
    # ndtri of the unselected branch may reach infinity at extreme tails.
    log_reference = -HALF_LOG_2PI - 0.5 * map_value[valid] ** 2
    log_density = np.log(density[valid])
    log_jacobian = log_density - log_reference
    log_mapped_density = log_reference + log_jacobian
    mapped_density = np.zeros_like(density)
    mapped_density[valid] = np.exp(log_mapped_density)
    integrand = np.zeros_like(density)
    integrand[valid] = -mapped_density[valid] * log_mapped_density
    mass = float(trapezoid(mapped_density, dx=step))
    mass_error = max(abs(mass - 1), abs(float(cells.sum()) - 1))
    density_error = float(np.max(np.abs(mapped_density - density)))
    map_mean = float(trapezoid(mapped_density * map_value, dx=step))
    map_second_moment = float(trapezoid(mapped_density * map_value**2, dx=step))
    entropy = float(trapezoid(integrand, dx=step) / LN2)
    return entropy, mass_error, density_error, map_mean, map_second_moment


def readout(centers, weights=None, width=BANDWIDTH, resolution=25):
    centers = np.asarray(centers, dtype=float)
    if weights is None:
        weights = np.full(len(centers), 1 / len(centers))
    else:
        weights = np.asarray(weights, dtype=float)
        weights = weights / weights.sum()
    coarse, *_ = _tm_entropy(centers, weights, width, resolution)
    entropy, mass_error, density_error, mean, second = _tm_entropy(
        centers, weights, width, 2 * resolution,
    )
    grid_error = abs(entropy - coarse)
    if (
        not np.isfinite([entropy, mass_error, density_error, mean, second, grid_error]).all()
        or mass_error > 1e-8 or density_error > 1e-8 or abs(mean) > 1e-5
        or abs(second - 1) > 1e-5 or grid_error > 0.002
    ):
        raise ValueError(
            f"Marginal TM validation failed: mass={mass_error}, density={density_error}, "
            f"mean={mean}, second={second}, grid={grid_error}",
        )
    return MarginalReadout(entropy - NOISE_ENTROPY, mass_error, density_error, mean, second, grid_error)


def _signal_distribution(name, order):
    if name == "step_add":
        return np.array([-1., 0., 1.]) * (0.8 * math.sqrt(2)), np.array([0.25, 0.5, 0.25])
    if name == "checker4":
        return np.array([-0.8, 0.8]), np.array([0.5, 0.5])
    if name.startswith("sin") or name in ("tent_sine", "swapped_sine"):
        angles = (np.arange(order) + 0.5) * np.pi / order
        values = 0.8 * np.cos(angles)
        return (values[:, None] + values).ravel(), np.full(order**2, 1 / order**2)

    nodes, weights = leggauss(order)
    product_weights = (weights[:, None] * weights / 4).ravel()
    if name in ("linear_sum", "linear_diff", "abs_sum"):
        # Each law is the sum of two uniforms on [-sqrt(.96), sqrt(.96)].
        return (math.sqrt(0.96) * (nodes[:, None] + nodes)).ravel(), product_weights
    if name == "product":
        return (2.4 * nodes[:, None] * nodes).ravel(), product_weights
    raise ValueError(f"No quadrature for {name!r}")


def population_truth():
    truth = {}
    for name in FUNCTIONS:
        versions = []
        for order, resolution in ((64, 50), (128, 100)):
            centers, weights = _signal_distribution(name, order)
            version = asdict(readout(centers, weights, SIGMA, resolution))
            version["signal_mean"] = float(np.dot(weights, centers))
            version["signal_variance"] = float(np.dot(weights, (centers - version["signal_mean"])**2))
            if abs(version["signal_mean"]) > 1e-10 or abs(version["signal_variance"] - 0.64) > 1e-10:
                raise ValueError(f"Unexpected signal scale for {name}: {version}")
            versions.append(version)
        change = abs(versions[1]["ei_bits"] - versions[0]["ei_bits"])
        if change > 0.002:
            raise ValueError(f"Truth quadrature failed for {name}: {change:.6g} bit")
        truth[name] = dict(versions[1], resolution_difference_bits=change)
    return truth


def weight_ratio(x, seed):
    """The legacy leave-one-out kNN observed/product density ratio."""
    rng = np.random.default_rng(seed + 50_021)
    product = np.column_stack([x[rng.permutation(len(x)), column] for column in range(x.shape[1])])
    product += rng.normal(scale=1e-10, size=product.shape)
    obs_radius = cKDTree(x).query(x, k=[K + 1])[0][:, 0]
    product_radius = cKDTree(product).query(x, k=[K])[0][:, 0]
    log_ratio = 2 * (np.log(np.maximum(obs_radius, 1e-12)) - np.log(np.maximum(product_radius, 1e-12)))
    log_ratio += np.log((len(x) - 1) / len(x))
    ratio = np.exp(np.clip(log_ratio, -20, 20))
    return ratio / ratio.sum()


def fit_mlp(x, y, seed):
    """Historical tanh architecture and training hyperparameters, with all N pairs."""
    import torch

    torch.set_num_threads(1)
    torch.manual_seed(seed)
    x, y = np.asarray(x, dtype=np.float32), np.asarray(y, dtype=np.float32).reshape(-1, 1)
    x_mean, y_mean = x.mean(axis=0), y.mean()
    x_scale, y_scale = x.std(axis=0), y.std()
    x_tensor = torch.from_numpy((x - x_mean) / x_scale)
    y_tensor = torch.from_numpy((y - y_mean) / y_scale)
    model = torch.nn.Sequential(
        torch.nn.Linear(x.shape[1], 32), torch.nn.Tanh(),
        torch.nn.Linear(32, 32), torch.nn.Tanh(),
        torch.nn.Linear(32, 1),
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=1e-4)
    generator = torch.Generator().manual_seed(seed + 40_009)
    for _ in range(120):
        permutation = torch.randperm(len(x), generator=generator)
        for batch in permutation.split(256):
            optimizer.zero_grad(set_to_none=True)
            loss = (model(x_tensor[batch]) - y_tensor[batch]).square().mean()
            loss.backward()
            optimizer.step()

    model.eval()

    def predict(values):
        values = np.asarray(values, dtype=np.float32)
        standardized = torch.from_numpy((values - x_mean) / x_scale)
        with torch.no_grad():
            prediction = model(standardized).numpy().ravel()
        return prediction.astype(float) * y_scale + y_mean

    return predict


def _rmse(x):
    return float(np.sqrt(np.mean(x**2)))


def _array_digest(*arrays):
    digest = hashlib.sha256()
    for array in arrays:
        digest.update(np.ascontiguousarray(array, dtype="<f8").tobytes())
    return digest.hexdigest()


def run_seed(seed, pilot, bandwidth):
    started = time.monotonic()
    covariance = [[1, RHO], [RHO, 1]]
    obs_rng = np.random.default_rng(seed)
    x_obs = 2 * ndtr(obs_rng.multivariate_normal([0, 0], covariance, size=N)) - 1
    e_obs = obs_rng.standard_normal(N)
    x_do = np.random.default_rng(seed + 10_009).uniform(-1, 1, size=(N, 2))
    e_do = np.random.default_rng(seed + 20_011).standard_normal(N)
    x_obs_test = 2 * ndtr(np.random.default_rng(seed + 60_027).multivariate_normal([0, 0], covariance, size=N)) - 1
    weights = weight_ratio(x_obs, seed)
    q_y_perm = np.random.default_rng(seed + 70_039).permutation(N)
    result = {
        "seed": seed,
        "shared_arrays_sha256": _array_digest(x_obs, e_obs, x_do, e_do, x_obs_test),
        "weights_sha256": _array_digest(weights),
        "effective_sample_size": float(1 / np.dot(weights, weights)),
        "max_normalized_weight": float(weights.max()),
        "functions": {},
    }
    for name in FUNCTIONS:
        tick = time.monotonic()
        f_obs = signal(name, x_obs)
        f_do = signal(name, x_do)
        y_obs = f_obs + SIGMA * e_obs
        rw = readout(y_obs, weights, bandwidth)
        rw_design = readout(f_obs, weights, SIGMA)
        predict = fit_mlp(x_obs, y_obs, seed)
        fhat_do = predict(x_do)
        mlp = readout(fhat_do + SIGMA * e_do, width=bandwidth)
        mlp_design = readout(fhat_do, width=SIGMA)
        row = {
            "rw": asdict(rw),
            "mlp": asdict(mlp),
            "rw_design": asdict(rw_design),
            "mlp_design": asdict(mlp_design),
            "target_function_rmse": _rmse(fhat_do - f_do),
            "observational_function_rmse": _rmse(predict(x_obs_test) - signal(name, x_obs_test)),
        }
        if pilot:
            q_y = f_do + SIGMA * e_do
            row["calibration"] = {}
            for h in (bandwidth / 2, bandwidth, 2 * bandwidth):
                row["calibration"][str(h)] = {
                    "independent": asdict(readout(q_y, width=h)),
                    "independent_weight_profile": asdict(readout(q_y[q_y_perm], weights, h)),
                }
        row["elapsed_seconds"] = time.monotonic() - tick
        result["functions"][name] = row
    result["elapsed_seconds"] = time.monotonic() - started
    return result


def _write_json(path, payload):
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def run(phase, workers, bandwidth, limit=None):
    if phase == "evaluation" and bandwidth != BANDWIDTH:
        raise ValueError(f"Evaluation bandwidth must be frozen at {BANDWIDTH}")
    import torch

    started = time.monotonic()
    is_pilot = phase == "pilot"
    seeds = PILOT_SEEDS if is_pilot else EVALUATION_SEEDS
    seeds = seeds if limit is None else seeds[:limit]
    output = HERE / "results" / phase
    output.mkdir(parents=True, exist_ok=True)
    source_hash = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    truth = population_truth()
    gaussian = asdict(readout(np.array([0.0]), width=SIGMA))
    if abs(gaussian["ei_bits"]) > 1e-8:
        raise ValueError(f"Analytic Gaussian entropy check failed: {gaussian}")
    metadata = {
        "phase": phase,
        "run_sha256": source_hash,
        "n_observed": N,
        "n_intervention": N,
        "rho": RHO,
        "known_noise_sigma": SIGMA,
        "entropy_units": "bits",
        "bandwidth": bandwidth,
        "knn_k": K,
        "function_order": FUNCTIONS,
        "population_truth": truth,
        "gaussian_check": gaussian,
        "runtime": {
            "python": sys.version,
            "platform": platform.platform(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "torch": torch.__version__,
        },
    }
    prior_metadata = output / "metadata.json"
    if prior_metadata.exists() and json.loads(prior_metadata.read_text())["run_sha256"] != source_hash:
        raise RuntimeError(f"Prior source hash differs; preserve or move {output} before rerun.")
    if prior_metadata.exists() and json.loads(prior_metadata.read_text())["bandwidth"] != bandwidth:
        raise RuntimeError(f"Prior bandwidth differs; preserve or move {output} before rerun.")
    _write_json(prior_metadata, metadata)
    results = {}
    pending = []
    for seed in seeds:
        saved = output / f"{seed}.json"
        if saved.exists():
            results[seed] = json.loads(saved.read_text())
        else:
            pending.append(seed)
    if pending:
        with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as executor:
            jobs = {seed: executor.submit(run_seed, seed, is_pilot, bandwidth) for seed in pending}
            for seed, job in jobs.items():
                result = job.result()
                _write_json(output / f"{seed}.json", result)
                results[seed] = result
                print(f"{phase} seed {seed}: {result['elapsed_seconds']:.1f} s", flush=True)
    _write_json(output / "records.json", {
        **metadata, "records": [results[seed] for seed in seeds],
        "wall_seconds": time.monotonic() - started,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("pilot", "evaluation"))
    parser.add_argument("--workers", type=int, choices=(1, 2), default=2)
    parser.add_argument("--bandwidth", type=float, default=BANDWIDTH)
    parser.add_argument("--limit", type=int, choices=range(1, 31))
    args = parser.parse_args()
    run(args.phase, args.workers, args.bandwidth, args.limit)
