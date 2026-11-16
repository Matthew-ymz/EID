"""Limited development and a single fresh check for the fixed-scale MFE conditional TM."""

from __future__ import annotations

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import partial
from itertools import product
from math import log, pi
from multiprocessing import get_context
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from mfe_benchmark import SPLITS, draw_query_inputs, integrate, prediction_pairs, query_states
from mfe_development import network
from numpy.polynomial.hermite import hermgauss
from scipy.special import ndtr, ndtri
from torch import nn

from eid import UniformBox

WIDTHS = (128, 256)
LEARNING_RATES = (0.0003, 0.001, 0.003)
STEPS = 20_000
BATCH = 256
REPORT_EVERY = 250
MODEL_SEED = 13211
BATCH_SEED = 8320
FRESH_SEED = 8240
FRESH_COUNT = 2048
FIT_COUNT = 6553
TIME_LIMIT = 480
NLL_LIMIT = 0.050
COVERAGE_LIMITS = (0.85, 0.95)


class MeanNetwork(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.stem = nn.Linear(9, width)
        self.blocks = nn.ModuleList(nn.Linear(width, width) for _ in range(3))
        self.output = nn.Linear(width, 1)
        self.activation = nn.GELU()

    def forward(self, x):
        h = self.activation(self.stem(x))
        for layer in self.blocks:
            h = h + self.activation(layer(h))
        return self.output(h).squeeze(-1)


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def load_verified(root):
    trajectory_dir = root / "trajectories"
    development_dir = root / "lag20"
    manifest_file = trajectory_dir / "manifest.json"
    baseline_file = development_dir / "development.json"
    query_file = development_dir / "queries.npz"
    manifest = json.loads(manifest_file.read_text())
    development = json.loads(baseline_file.read_text())
    info = development["metadata"]
    if manifest["re"] != 400 or info["lag"] != 20 or not development["gate"]["passed"]:
        raise ValueError("The cached data do not match the accepted MFE task.")
    for name, (seed, count) in SPLITS.items():
        audit = manifest["splits"][name]
        if (audit["seed"] != seed or audit["accepted"] != count
                or sum(row["accepted"] for row in audit["attempts"]) != count):
            raise ValueError(f"The {name} split does not match the frozen trajectory ledger.")
    initials = [row["a4_at_zero"] for split in manifest["splits"].values() for row in split["attempts"]]
    if len(initials) != len(set(initials)):
        raise ValueError("A trajectory initial condition was reused.")
    if not (trajectory_dir / "test.npz").is_file():
        raise ValueError("Sealed test file is missing.")
    with np.load(trajectory_dir / "train.npz") as train, np.load(trajectory_dir / "validation.npz") as val:
        if train["states"].shape != (64, 4000, 9) or val["states"].shape != (16, 4000, 9):
            raise ValueError("Unexpected trajectory axes.")
        train_x, train_y = prediction_pairs(train["states"], 20)
        val_x, val_y = prediction_pairs(val["states"], 20)
    stats = (info["x_mean"], info["x_std"], info["target_mean"], info["target_std"])
    np.testing.assert_array_equal(train_x.reshape(-1, 9).mean(axis=0), stats[0])
    np.testing.assert_array_equal(train_x.reshape(-1, 9).std(axis=0), stats[1])
    np.testing.assert_array_equal((train_y.ravel().mean(), train_y.ravel().std()), stats[2:])
    with np.load(query_file) as raw:
        x, y, low, high, old_check_x = (raw[k] for k in ("x", "y", "low", "high", "holdout_x"))
    expected, q_low, q_high = draw_query_inputs(train_x, info["query_seed"], len(x) + len(old_check_x))
    np.testing.assert_array_equal(x, expected[:8192])
    np.testing.assert_array_equal(old_check_x, expected[8192:])
    np.testing.assert_array_equal([low, high], [q_low, q_high])
    if (x.shape, y.shape, old_check_x.shape) != ((8192, 9), (8192,), (2048, 9)):
        raise ValueError("Unexpected cached intervention axis lengths.")
    check_indices = np.random.default_rng(8330).choice(len(x), size=16, replace=False)
    known = np.array([integrate(row, [20], rtol=1e-11, atol=1e-13)[-1, 0] for row in x[check_indices]])
    np.testing.assert_allclose(y[check_indices], known, atol=1e-7, rtol=0)
    torch.set_num_threads(1)
    v = torch.from_numpy((val_x.reshape(-1, 9) - stats[0]) / stats[1]).float()
    weights = {}
    for family, fit in development["gate"]["best"].items():
        path = development_dir / "checkpoints" / (fit["label"] + ".pt")
        model = network(family)
        saved = torch.load(path, weights_only=True, map_location="cpu")
        model.load_state_dict(saved["best"]["weights"])
        with torch.no_grad():
            pred = model(v).flatten().double().numpy().reshape(val_y.shape) * stats[3] + stats[2]
        score = np.sqrt(np.square(pred - val_y).mean(axis=1).mean()) / stats[3]
        np.testing.assert_allclose(score, fit["best_validation_nrmse"], atol=2e-7, rtol=0)
        weights[family] = {"sha256": sha256(path), "recomputed_validation_nrmse": float(score)}
    audit = {
        "manifest_sha256": sha256(manifest_file), "baseline_sha256": sha256(baseline_file),
        "query_sha256": sha256(query_file), "teacher_recheck_count": len(check_indices),
        "teacher_check_max_error": float(abs(known - y[check_indices]).max()),
        "weights": weights, "natural_test_arrays_loaded": False,
    }
    return x, y, low, high, old_check_x, stats, audit


def fit_candidate(config, *, x, y, steps, deadline):
    width, lr = config
    started = perf_counter()
    torch.set_num_threads(1)
    torch.manual_seed(MODEL_SEED)
    rng = np.random.default_rng(BATCH_SEED)
    x = torch.from_numpy(x).float()
    y = torch.from_numpy(y).float()
    model = MeanNetwork(width)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-6)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=steps, eta_min=0.1 * lr)
    history = []
    best = None
    for step in range(1, steps + 1):
        if (step == 1 or step % REPORT_EVERY == 0) and perf_counter() > deadline:
            raise TimeoutError("The shared 8-minute candidate budget expired.")
        idx = rng.integers(FIT_COUNT, size=BATCH)
        optimizer.zero_grad(set_to_none=True)
        loss = (model(x[idx]) - y[idx]).square().mean()
        loss.backward()
        optimizer.step()
        schedule.step()
        if step % REPORT_EVERY == 0 or step == steps:
            with torch.no_grad():
                internal_mse = ((model(x[FIT_COUNT:]).double() - y[FIT_COUNT:].double()) ** 2).mean().item()
            if not np.isfinite(internal_mse):
                raise ValueError(f"Non-finite loss for {config} at step {step}.")
            history.append({"step": step, "internal_standardized_mse": internal_mse})
            if best is None or internal_mse < best["internal_standardized_mse"]:
                best = {**history[-1], "weights": {
                    key: param.detach().cpu().numpy().copy() for key, param in model.state_dict().items()
                }}
    parameters = sum(p.numel() for p in model.parameters())
    return {"width": width, "learning_rate": lr, "parameters": parameters, "history": history,
            "best": best, "seconds": perf_counter() - started}


def true_channel_scores(predicted, teacher, sigma):
    """Integrate against the known Gaussian response and independently verify the KL identity."""
    shift = np.asarray(predicted, dtype=float) - np.asarray(teacher, dtype=float)
    pointwise_kl = 0.5 * (shift / sigma) ** 2
    points, weights = hermgauss(4)
    samples = np.sqrt(2) * points * sigma
    true_nll = 0.5 * (samples / sigma)**2 + log(sigma * np.sqrt(2 * pi))
    fit_nll = 0.5 * ((samples[None, :] - shift[:, None]) / sigma)**2 + log(sigma * np.sqrt(2 * pi))
    extracted_kl = ((fit_nll - true_nll) @ weights) / np.sqrt(pi)
    np.testing.assert_allclose(extracted_kl, pointwise_kl, atol=2e-12, rtol=1e-11)
    radius = ndtri(0.95)
    coverage = ndtr(shift / sigma + radius) - ndtr(shift / sigma - radius)
    risk = float(pointwise_kl.mean())
    covered = float(coverage.mean())
    return {"mean_rmse": float(np.sqrt(np.square(shift).mean())), "excess_nll_nats": risk,
            "coverage_90pct": covered, "passed": risk <= NLL_LIMIT and COVERAGE_LIMITS[0] <= covered <= COVERAGE_LIMITS[1]}


def evaluate(model, x, stats):
    with torch.no_grad():
        features = torch.from_numpy((x - stats[0]) / stats[1]).float()
        return model(features).double().numpy() * stats[3] + stats[2]


def dump_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def run(root, output, workers, pilot):
    x, y, low, high, old_check_x, stats, audit = load_verified(root)
    started = perf_counter()
    sigma = 0.10 * stats[3]
    configurations = product(WIDTHS, LEARNING_RATES)
    normalized_x = (x - stats[0]) / stats[1]
    normalized_y = (y - stats[2]) / stats[3]
    train = partial(fit_candidate, x=normalized_x, y=normalized_y, steps=STEPS, deadline=started + TIME_LIMIT)
    if pilot:
        timing = [fit_candidate((width, 0.001), x=normalized_x, y=normalized_y,
                                steps=400, deadline=started + 60)["seconds"] for width in WIDTHS]
        print(json.dumps({"widths": WIDTHS, "seconds_per_400_steps": timing,
                          "serial_projection_seconds": sum(timing) * STEPS / 400 * len(LEARNING_RATES),
                          "cache_audit": audit}, indent=2))
        return
    output.mkdir(parents=True, exist_ok=False)
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:
        futures = [pool.submit(train, config) for config in configurations]
        fits = []
        for future in as_completed(futures):
            fit = future.result()
            fits.append(fit)
            print(f"Finished width {fit['width']}, lr {fit['learning_rate']:g} ({fit['seconds']:.1f} s).", flush=True)
    fits.sort(key=lambda row: (row["width"], row["learning_rate"]))
    winner = min(fits, key=lambda item: item["best"]["internal_standardized_mse"])
    model = MeanNetwork(winner["width"])
    model.load_state_dict({key: torch.from_numpy(value) for key, value in winner["best"]["weights"].items()})
    torch.save(model.state_dict(), output / "fixed_scale_mean.pt")
    for fit in fits:
        del fit["best"]["weights"]
    selection = {
        "winner": {key: winner[key] for key in ("width", "learning_rate", "parameters", "best")},
        "candidates": fits, "fit_count": FIT_COUNT, "internal_validation_count": len(x) - FIT_COUNT,
        "max_steps": STEPS, "sigma": sigma, "future_check_seed": FRESH_SEED, "clock_budget_seconds": TIME_LIMIT,
        "selection_seconds": perf_counter() - started, "cache_audit": audit,
    }
    dump_json(output / "selection.json", selection)
    print("Candidate and density-check seed locked; querying 2,048 fresh interventions.", flush=True)

    box = UniformBox(np.column_stack((low, high)))
    fresh_x = box.sample(FRESH_COUNT, np.random.default_rng(FRESH_SEED))
    if set(map(tuple, fresh_x)) & set(map(tuple, np.concatenate((x, old_check_x)))):
        raise ValueError("Fresh and existing intervention queries overlap.")
    query_start = perf_counter()
    fresh_y = query_states(fresh_x, 20, workers=workers)
    query_seconds = perf_counter() - query_start
    tighter_y = np.array([integrate(row, [20], rtol=1e-11, atol=1e-13)[-1, 0] for row in fresh_x[:16]])
    np.testing.assert_allclose(fresh_y[:16], tighter_y, atol=1e-7, rtol=0)
    fresh_pred = evaluate(model, fresh_x, stats)
    np.savez_compressed(output / "fresh_density_check.npz", x=fresh_x, y=fresh_y, prediction=fresh_pred)
    predicted = evaluate(model, x, stats)
    result = {
        "analysis_noise_std": sigma, "fit": true_channel_scores(predicted[:FIT_COUNT], y[:FIT_COUNT], sigma),
        "internal_validation": true_channel_scores(predicted[FIT_COUNT:], y[FIT_COUNT:], sigma),
        "fresh": true_channel_scores(fresh_pred, fresh_y, sigma),
        "fresh_seed": FRESH_SEED, "fresh_query_count": FRESH_COUNT, "fresh_query_seconds": query_seconds,
        "fresh_query_tightened_recheck_count": len(tighter_y),
        "fresh_query_max_tightened_error": float(abs(fresh_y[:16] - tighter_y).max()),
        "model_sha256": sha256(output / "fixed_scale_mean.pt"),
        "selection_sha256": sha256(output / "selection.json"),
        "fresh_npz_sha256": sha256(output / "fresh_density_check.npz"),
        "seconds": perf_counter() - started,
    }
    dump_json(output / "density_repair.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=6)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    run(args.cache, args.output, args.workers, args.pilot)
