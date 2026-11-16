"""Run the natural-validation MFE baseline gate. The test split stays sealed."""

from __future__ import annotations

import argparse
import copy
import json
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import partial
from importlib.metadata import version
from itertools import pairwise, product
from multiprocessing import get_context
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from mfe_benchmark import draw_query_inputs, integrate, prediction_pairs, query_states
from torch import nn

LAYERS = {"A2": (2, 76, 6689), "A4": (4, 45, 6706), "Reference": (4, 128, 50945)}
RATES = (3e-4, 1e-3, 3e-3)
RIDGE_PENALTIES = (1e-6, 1e-4, 1e-2, 1.0, 100.0)
SEED = 900
QUERY_SEED = 8200
QUERIES = 8192
DENSITY_CHECK_QUERIES = 2048
UPDATES = 20_000
CHECK_EVERY = 500
HALF_BATCH = 128


def create_data(directory, work, lag, workers):
    with np.load(directory / "train.npz") as raw:
        x, y = prediction_pairs(raw["states"], lag)
    with np.load(directory / "validation.npz") as raw:
        val_x, val_y = prediction_pairs(raw["states"], lag)
    with (directory / "manifest.json").open() as infile:
        ids = json.load(infile)["development_train_ids"]
    if len(ids) != 8 or len(x) != 64 or len(val_x) != 16:
        raise RuntimeError("Unexpected registered trajectory split.")
    if len(ids) != len(set(ids)) or min(ids) < 0 or max(ids) >= len(x):
        raise RuntimeError("Invalid development trajectory allocation.")
    all_x = x.reshape(-1, 9)
    all_y = y.ravel()
    x_mean, x_std = all_x.mean(axis=0), all_x.std(axis=0)
    y_mean, y_std = float(all_y.mean()), float(all_y.std())
    if min(x_std) <= 0 or y_std <= 0:
        raise ValueError("At least one MFE input or target has zero variance.")

    started = perf_counter()
    x_query, low, high = draw_query_inputs(x, QUERY_SEED, QUERIES + DENSITY_CHECK_QUERIES)
    y_query = query_states(x_query, lag, workers=workers)
    tighter = np.array([integrate(a, [lag], rtol=1e-11, atol=1e-13)[-1, 0] for a in x_query[:16]])
    query_error = float(abs(tighter - y_query[:16]).max())
    if query_error > 1e-7:
        raise ValueError(f"Tightened integration changes the first 16 query responses by up to {query_error:.4g}.")
    natural_energy = np.square(all_x).sum(axis=1) / 2
    x_query_energy = np.square(x_query).sum(axis=1) / 2
    qstats = {
        "query_seed": QUERY_SEED, "teacher_queries": QUERIES, "density_check_queries": DENSITY_CHECK_QUERIES,
        "query_seconds": perf_counter() - started, "response_range": [y_query.min().item(), y_query.max().item()],
        "tightened_max_error": query_error, "low": low.tolist(), "high": high.tolist(),
        "natural_energy_range": [natural_energy.min().item(), natural_energy.max().item()],
        "intervention_energy_range": [x_query_energy.min().item(), x_query_energy.max().item()],
        "integration_failures": 0,
    }
    pool = work / "queries.npz"
    np.savez_compressed(pool, x=x_query[:QUERIES], y=y_query[:QUERIES],
                        holdout_x=x_query[QUERIES:], holdout_y=y_query[QUERIES:], low=low, high=high)

    return {
        "fit_x": (x[ids].reshape(-1, 9) - x_mean) / x_std, "fit_y": (y[ids].ravel() - y_mean) / y_std,
        "all_x": (all_x - x_mean) / x_std, "all_y": (all_y - y_mean) / y_std,
        "val_x": (val_x.reshape(-1, 9) - x_mean) / x_std, "val_y": (val_y.ravel() - y_mean) / y_std,
        "query_x": (x_query[:QUERIES] - x_mean) / x_std, "query_y": (y_query[:QUERIES] - y_mean) / y_std,
        "metrics": {
            "persistence": float(np.sqrt(np.square(val_x[..., 0] - val_y).mean()) / y_std),
            "mean": float(np.sqrt(np.square(val_y - y_mean).mean()) / y_std),
        },
        "metadata": {
            "lag": lag, "x_mean": x_mean.tolist(), "x_std": x_std.tolist(), "target_mean": y_mean, "target_std": y_std,
            "pairs_per_trajectory": x.shape[1], "development_train_pairs": len(ids) * x.shape[1],
            "validation_trajectories": len(val_x), "development_train_ids": ids, **qstats,
        },
    }


def quadratic_features(x):
    return np.column_stack((np.ones(len(x)), x, *[x[:, i] * x[:, j] for i in range(9) for j in range(i, 9)]))


def ridge_baseline(data):
    f = quadratic_features(data["fit_x"])
    g = quadratic_features(data["query_x"])
    v = quadratic_features(data["val_x"])
    normal = 0.5 * (f.T @ f / len(f) + g.T @ g / len(g))
    rhs = 0.5 * (f.T @ data["fit_y"] / len(f) + g.T @ data["query_y"] / len(g))
    regularizer = np.eye(len(rhs))
    regularizer[0, 0] = 0
    scores = []
    for penalty in RIDGE_PENALTIES:
        weights = np.linalg.solve(normal + penalty * regularizer, rhs)
        score = np.sqrt(np.mean(np.square(v @ weights - data["val_y"])))
        scores.append({"penalty": penalty, "validation_nrmse": float(score)})
    return {"selected": min(scores, key=lambda row: row["validation_nrmse"]), "scores": scores}


def network(family):
    depth, width, total = LAYERS[family]
    layers = []
    for layer in range(depth):
        layers.extend((nn.Linear(9 if layer == 0 else width, width), nn.GELU()))
    model = nn.Sequential(*layers, nn.Linear(width, 1))
    if sum(p.numel() for p in model.parameters()) != total:
        raise RuntimeError("Unexpected MFE student parameter count.")
    return model


def train_one(config, *, data, directory, steps, check_every=CHECK_EVERY):
    started = perf_counter()
    family, lr, decay = config
    label = f"{family}-lr{lr:g}-wd{decay:g}"
    checkpoint = directory / f"{label}.pt"
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    model = network(family)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=decay)
    x, y, q, yq, v, yv = (
        torch.from_numpy(data[key]).float()
        for key in (("all_x", "all_y") if family == "Reference" else ("fit_x", "fit_y"))
        + ("query_x", "query_y", "val_x", "val_y")
    )
    last = 0
    history = []
    best = {"nrmse": float("inf"), "step": 0, "weights": None}
    if checkpoint.exists():
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        last = saved["step"]
        model.load_state_dict(saved["weights"])
        opt.load_state_dict(saved["optimizer"])
        rng.bit_generator.state = saved["rng"]
        history, best = saved["history"], saved["best"]
    for step in range(last + 1, steps + 1):
        ni = rng.integers(len(x), size=HALF_BATCH)
        qi = rng.integers(len(q), size=HALF_BATCH)
        features = torch.cat((x[ni], q[qi]), dim=0)
        target = torch.cat((y[ni], yq[qi]))
        opt.zero_grad(set_to_none=True)
        loss = (model(features).flatten() - target).square().mean()
        loss.backward()
        opt.step()
        if step % check_every == 0:
            with torch.no_grad():
                squared = [(model(part).flatten().double() - truth.double()).square()
                           for part, truth in zip(v.split(2048), yv.split(2048))]
                risk = torch.cat(squared).mean().sqrt().item()
            if not np.isfinite(risk) or not np.isfinite(loss.item()):
                raise RuntimeError(f"Non-finite loss or validation risk for {label}: {step}.")
            history.append({"step": step, "validation_nrmse": risk, "batch_loss": loss.item()})
            if risk < best["nrmse"]:
                best = {"nrmse": risk, "step": step, "weights": copy.deepcopy(model.state_dict())}
    temporary = checkpoint.with_suffix(".tmp")
    torch.save({"weights": model.state_dict(), "optimizer": opt.state_dict(), "rng": rng.bit_generator.state,
                "history": history, "best": best, "step": steps}, temporary)
    temporary.replace(checkpoint)
    return {
        "family": family, "lr": lr, "weight_decay": decay, "label": label, "seed": SEED,
        "parameters": LAYERS[family][2], "best_validation_nrmse": best["nrmse"],
        "best_step": best["step"], "history": history, "seconds": perf_counter() - started,
    }


def configs():
    return list(product(("A2", "A4"), RATES, (0.0, 1e-4))) + [
        ("Reference", rate, 1e-4) for rate in RATES
    ]


def train_configs(data, directory, steps, workers):
    runner = partial(train_one, data=data, directory=directory, steps=steps)
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:
        futures = [pool.submit(runner, config) for config in configs()]
        output = {}
        for future in as_completed(futures):
            row = future.result()
            output[row["family"], row["lr"], row["weight_decay"]] = row
            print(f"Completed {row['label']} to {steps:,} steps ({row['seconds']:.1f} s).", flush=True)
    return [output[config] for config in configs()]


def declining_last_five(fit):
    values = [entry["validation_nrmse"] for entry in fit["history"][-5:]]
    return len(values) == 5 and all(b < a for a, b in pairwise(values))


def assess(fits, baselines):
    best = {family: min(
        (row for row in fits if row["family"] == family), key=lambda row: row["best_validation_nrmse"],
    ) for family in LAYERS}
    small = min((best["A2"], best["A4"]), key=lambda row: row["best_validation_nrmse"])
    headroom = best["Reference"]
    naive = min(baselines["persistence"], baselines["mean"])
    s = small["best_validation_nrmse"]
    r = headroom["best_validation_nrmse"]
    checks = {
        "small_nrmse_at_least_0_100": s >= 0.100,
        "small_10pct_better_than_naive": s <= 0.9 * naive,
        "reference_better_by_0_020_and_10pct": s - r >= max(0.020, 0.10 * s),
        "best_fits_not_still_declining": all(not declining_last_five(fit) for fit in best.values()),
    }
    return {
        "passed": all(checks.values()), "criteria": checks,
        "best": {
            key: {field: row[field] for field in ("label", "family", "lr", "weight_decay", "best_step",
                                                 "parameters", "best_validation_nrmse")}
            for key, row in best.items()
        },
        "best_small_family": small["family"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--lag", choices=(20, 50), required=True, type=int)
    parser.add_argument("--workers", choices=range(1, 9), type=int, default=1)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    checkpoints = args.output_dir / "checkpoints"
    checkpoints.mkdir()
    started = perf_counter()
    data = create_data(args.data, args.output_dir, args.lag, args.workers)
    ridge = ridge_baseline(data)
    print("Completed deterministic queries and simple baselines; starting 15 development fits.", flush=True)
    fits = train_configs(data, checkpoints, UPDATES, args.workers)
    gate = assess(fits, data["metrics"])
    extended = [row["label"] for row in gate["best"].values()
                if declining_last_five(next(fit for fit in fits if fit["label"] == row["label"]))]
    initial = fits if extended else None
    if extended:
        print(f"Continuing all 15 fits to 40,000 updates for the last-five-check rule: {', '.join(extended)}.",
              flush=True)
        fits = train_configs(data, checkpoints, 2 * UPDATES, args.workers)
        gate = assess(fits, data["metrics"])
    result = {
        "versions": {"python": sys.version.split()[0], **{
            pkg: version(pkg) for pkg in ("torch", "numpy", "scipy", "eid-toolbox")
        }},
        "wall_seconds": perf_counter() - started,
        "workers": args.workers, "split_directory": str(args.data), "metadata": data["metadata"],
        "baselines": {**data["metrics"], "ridge": ridge}, "fits": fits, "initial_fits": initial,
        "extended_for": extended, "gate": gate,
    }
    (args.output_dir / "development.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"lag": args.lag, "gate": gate, "seconds": result["wall_seconds"]}, indent=2), flush=True)


if __name__ == "__main__":
    main()
