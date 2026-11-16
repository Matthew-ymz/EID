"""Recheck the sine-frequency comparison with independent paired seeds."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import multiprocessing
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "function_boundary"))
import run as previous

import numpy as np
from scipy.special import ndtr

FREQUENCIES = tuple(range(1, 13)) + (16,)
SEEDS = tuple(range(58000, 58060))
ROBUST_SEEDS = SEEDS[:10]
PHASE_FREQUENCIES = (1, 2, 4, 8, 12, 16)
CAPACITY_FREQUENCIES = (1, 4, 8, 12, 16)
PHASES = {"pi_over_4": np.pi / 4, "pi_over_2": np.pi / 2}
HIGH = (8, 12, 16)
BASE_CONFIG = {"hidden_units": 32, "epochs": 120, "batch_size": 256, "lr": 0.01, "weight_decay": 1e-4}
STRONG_CONFIG = dict(BASE_CONFIG, hidden_units=64, epochs=480)


def signal(x, frequency, phase=0.0):
    return 0.8 * np.sin(frequency * np.pi * x + phase).sum(axis=1)


def shared_design(seed):
    noise_rng = np.random.default_rng(seed)
    cov = [[1, previous.RHO], [previous.RHO, 1]]
    x_obs = 2 * ndtr(noise_rng.multivariate_normal([0, 0], cov, size=previous.N)) - 1
    e_obs = noise_rng.standard_normal(previous.N)
    x_do = np.random.default_rng(seed + 10_009).uniform(-1, 1, size=(previous.N, 2))
    e_do = np.random.default_rng(seed + 20_011).standard_normal(previous.N)
    test_rng = np.random.default_rng(seed + 60_027)
    x_test = 2 * ndtr(test_rng.multivariate_normal([0, 0], cov, size=previous.N)) - 1
    return x_obs, e_obs, x_do, e_do, x_test


def fit_strong(x, y, seed):
    """Match the legacy training loop with the declared width and epoch changes."""
    import torch

    torch.set_num_threads(1)
    torch.manual_seed(seed)
    x = np.asarray(x, dtype=np.float32)
    y = np.asarray(y, dtype=np.float32).reshape(-1, 1)
    x_mean, y_mean = x.mean(axis=0), y.mean()
    x_scale, y_scale = x.std(axis=0), y.std()
    x_train = torch.from_numpy((x - x_mean) / x_scale)
    y_train = torch.from_numpy((y - y_mean) / y_scale)
    width = STRONG_CONFIG["hidden_units"]
    model = torch.nn.Sequential(
        torch.nn.Linear(2, width), torch.nn.Tanh(),
        torch.nn.Linear(width, width), torch.nn.Tanh(),
        torch.nn.Linear(width, 1),
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=STRONG_CONFIG["lr"], weight_decay=STRONG_CONFIG["weight_decay"])
    generator = torch.Generator().manual_seed(seed + 40_009)
    for _ in range(STRONG_CONFIG["epochs"]):
        permutation = torch.randperm(len(x), generator=generator)
        for batch in permutation.split(STRONG_CONFIG["batch_size"]):
            optimizer.zero_grad(set_to_none=True)
            loss = (model(x_train[batch]) - y_train[batch]).square().mean()
            loss.backward()
            optimizer.step()

    model.eval()

    def predict(values):
        standard = torch.from_numpy((np.asarray(values, dtype=np.float32) - x_mean) / x_scale)
        with torch.no_grad():
            result = model(standard).numpy().ravel()
        return result.astype(float) * y_scale + y_mean

    return predict


def compute_case(seed, design, weights, frequency, phase=0.0, *, strong=False):
    from dataclasses import asdict

    started = time.monotonic()
    x_obs, e_obs, x_do, e_do, x_test = design
    f_obs = signal(x_obs, frequency, phase)
    f_do = signal(x_do, frequency, phase)
    y_obs = f_obs + previous.SIGMA * e_obs

    fit = fit_strong if strong else previous.fit_mlp
    fit_started = time.monotonic()
    predict = fit(x_obs, y_obs, seed)
    fit_seconds = time.monotonic() - fit_started
    fhat_do = predict(x_do)
    output = {
        "mlp": asdict(previous.readout(fhat_do + previous.SIGMA * e_do)),
        "mlp_design": asdict(previous.readout(fhat_do, width=previous.SIGMA)),
        "target_function_rmse": previous._rmse(fhat_do - f_do),
        "observational_function_rmse": previous._rmse(predict(x_test) - signal(x_test, frequency, phase)),
        "predicted_target_signal_variance": float(fhat_do.var()),
        "target_signal_variance": float(f_do.var()),
        "observed_signal_variance": float(f_obs.var()),
        "fit_seconds": fit_seconds,
    }
    if not strong:
        output.update(
            rw=asdict(previous.readout(y_obs, weights)),
            rw_design=asdict(previous.readout(f_obs, weights, previous.SIGMA)),
            observed_design=asdict(previous.readout(f_obs, width=previous.SIGMA)),
            weighted_observed_signal_variance=float(np.sum(weights * (f_obs - weights @ f_obs)**2)),
        )
    output["elapsed_seconds"] = time.monotonic() - started
    return output


def run_seed(seed, stage):
    started = time.monotonic()
    design = shared_design(seed)
    weights = previous.weight_ratio(design[0], seed)
    result = {
        "seed": seed,
        "shared_arrays_sha256": previous._array_digest(*design),
        "weights_sha256": previous._array_digest(weights),
        "effective_sample_size": float(1 / np.dot(weights, weights)),
        "max_normalized_weight": float(weights.max()),
    }
    if stage == "primary":
        result["phase_zero"] = {
            str(k): compute_case(seed, design, weights, k) for k in FREQUENCIES
        }
    elif stage == "phase":
        result["phase"] = {
            label: {str(k): compute_case(seed, design, weights, k, phase) for k in PHASE_FREQUENCIES}
            for label, phase in PHASES.items()
        }
    elif stage == "capacity":
        result["strong"] = {
            str(k): compute_case(seed, design, weights, k, strong=True) for k in CAPACITY_FREQUENCIES
        }
    elif stage == "smoke":
        result["base"] = compute_case(seed, design, weights, 8)
        result["strong"] = compute_case(seed, design, weights, 8, strong=True)
    else:
        raise ValueError(f"Unknown stage {stage}")
    result["elapsed_seconds"] = time.monotonic() - started
    return result


def metadata():
    from dataclasses import asdict
    import platform
    import scipy
    import torch

    # Check the common reader against a Gaussian and against independently
    # refined arcsine-signal quadrature. The intervention law is identical for
    # all integer frequencies and phases in this experiment.
    truth = previous.population_truth()["sin1"]
    gaussian = asdict(previous.readout(np.array([0.0]), width=previous.SIGMA))
    if abs(gaussian["ei_bits"]) > 1e-8:
        raise ValueError(f"Analytic Gaussian entropy check failed: {gaussian}")
    sources = [Path(__file__).resolve(), Path(previous.__file__).resolve(), HERE / "PROTOCOL.md"]
    hashes = {str(p.relative_to(HERE.parent)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}
    return {
        "source_sha256": hashes,
        "runtime": {
            "python": sys.version, "platform": platform.platform(), "numpy": np.__version__,
            "scipy": scipy.__version__, "torch": torch.__version__,
        },
        "n_observed": previous.N, "n_intervention": previous.N,
        "latent_rho": previous.RHO, "known_noise_sigma": previous.SIGMA,
        "knn_k": previous.K, "bandwidth": previous.BANDWIDTH,
        "information_unit": "bits", "truth": truth, "gaussian_check": gaussian,
        "primary_frequencies": FREQUENCIES, "phase_frequencies": PHASE_FREQUENCIES,
        "phase_values": PHASES, "capacity_frequencies": CAPACITY_FREQUENCIES,
        "base_config": BASE_CONFIG, "strong_config": STRONG_CONFIG,
    }


def execute(stage, workers):
    started = time.monotonic()
    selected = {
        "smoke": (57000, 57001), "primary": SEEDS, "phase": ROBUST_SEEDS, "capacity": ROBUST_SEEDS,
    }[stage]
    output = HERE / "results" / stage
    output.mkdir(parents=True, exist_ok=True)
    meta = metadata()
    path = output / "metadata.json"
    if path.exists() and json.loads(path.read_text())["source_sha256"] != meta["source_sha256"]:
        raise RuntimeError(f"Source or protocol changed since the start of {stage}.")
    previous._write_json(path, meta)

    records = {}
    pending = []
    for seed in selected:
        checkpoint = output / f"{seed}.json"
        if checkpoint.exists():
            data = json.loads(checkpoint.read_text())
            if data["seed"] != seed:
                raise ValueError(f"Seed in {checkpoint} does not match filename.")
            records[seed] = data
        else:
            pending.append(seed)
    if pending:
        with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
            jobs = {seed: pool.submit(run_seed, seed, stage) for seed in pending}
            for seed, job in jobs.items():
                data = job.result()
                previous._write_json(output / f"{seed}.json", data)
                records[seed] = data
                if stage == "smoke":
                    print(
                        f"smoke seed {seed}: base {data['base']['fit_seconds']:.2f}s, "
                        f"strong {data['strong']['fit_seconds']:.2f}s",
                        flush=True,
                    )
                else:
                    print(f"{stage} seed {seed}: {data['elapsed_seconds']:.1f}s", flush=True)
    previous._write_json(output / "records.json", {
        **meta, "stage": stage, "records": [records[seed] for seed in selected],
        "wall_seconds": time.monotonic() - started,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("smoke", "primary", "phase", "capacity", "all"))
    parser.add_argument("--workers", type=int, choices=(1, 2), default=2)
    args = parser.parse_args()
    stages = ("primary", "phase", "capacity") if args.stage == "all" else (args.stage,)
    for stage in stages:
        execute(stage, args.workers)
