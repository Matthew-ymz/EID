"""Prepare and train the seven registered frozen-teacher MFE student groups."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import pairwise, product
from multiprocessing import get_context
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from mfe_benchmark import prediction_pairs
from mfe_development import RATES, network
from mfe_direct_ei import dump_json
from mfe_frozen_teacher import FROZEN_SHA256, FrozenTeacher, get_metadata, verify_teacher
from numpy.polynomial.legendre import leggauss
from torch import nn
from torch.nn import functional as F

FAMILIES = ("A2", "A4", "SPT", "R1", "R2", "R3", "A4+")
TREE_FAMILIES = ("SPT", "R1", "R2", "R3")
GRID_ORDERS = (4, 5, 6)
INIT_SEEDS = (101, 102, 103)
DEV_SEED = 900
WEIGHT_DECAYS = (0.0, 1e-4)
INITIAL_STEPS = 20_000
VALIDATE_EVERY = 500
HALF_BATCH = 128
INPUT_BATCH = 65_536


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def freeze_structures(path):
    accepted = json.loads(path.read_text())
    if (accepted["status"] != "accepted_for_frozen_teacher_structure"
            or accepted["teacher_sha256"] != FROZEN_SHA256
            or not accepted["stability"]["passed"] or accepted["stability"]["orders"] != list(GRID_ORDERS)
            or accepted["search"] != "queyranne" or accepted["queyranne_min_size"] != 2):
        raise ValueError("The registered accelerated SPT did not pass recovery.")
    root = accepted["tree"]["root"]
    leaves = []
    children = []

    def visit(node):
        if not node["children"]:
            leaves.append(node["sources"][0])
            return len(leaves) - 1
        if node["split_kind"] != "queyranne" or len(node["children"]) != 2:
            raise ValueError("Expected an accepted Queyranne binary tree.")
        children.append(tuple(visit(child) for child in node["children"]))
        return 9 + len(children) - 1

    visit(root)
    if sorted(leaves) != list(range(9)) or len(children) != 8:
        raise ValueError("Invalid registered topology.")

    def clades(order):
        groups = [frozenset((i,)) for i in order]
        for left, right in children:
            groups.append(groups[left] | groups[right])
        return frozenset(groups[9:])

    bank = {"SPT": {"leaf_order": leaves, "children": children, "leaf_permutation_seed": None}}
    used = {clades(leaves)}
    seed = 701
    for name in TREE_FAMILIES[1:]:
        while True:
            perm = np.random.default_rng(seed).permutation(9)
            order = [int(perm[index]) for index in leaves]
            signature = clades(order)
            used_seed = seed
            seed += 1
            if signature not in used:
                used.add(signature)
                bank[name] = {"leaf_order": order, "children": children, "leaf_permutation_seed": used_seed}
                break
    return bank


class TreeRegressor(nn.Module):
    def __init__(self, structure):
        super().__init__()
        self.leaf_order = tuple(structure["leaf_order"])
        self.children_indices = structure["children"]
        # Independent Linear(1, 8) maps with the same initialization law.
        self.leaf_weights = nn.Parameter(torch.empty(9, 8))
        self.leaf_bias = nn.Parameter(torch.empty(9, 8))
        nn.init.uniform_(self.leaf_weights, -1, 1)
        nn.init.uniform_(self.leaf_bias, -1, 1)
        self.internal = nn.ModuleList([
            nn.Sequential(nn.Linear(16, 32), nn.GELU(), nn.Linear(32, 8), nn.GELU())
            for _ in self.children_indices
        ])
        self.output = nn.Linear(8, 1)

    def forward(self, x):
        leaves = F.gelu(x[:, self.leaf_order, None] * self.leaf_weights + self.leaf_bias)
        features = list(leaves.unbind(dim=1))
        for module, (left, right) in zip(self.internal, self.children_indices):
            features.append(module(torch.cat((features[left], features[right]), dim=1)))
        return self.output(features[-1]).flatten()


def student(family, bank):
    if family in TREE_FAMILIES:
        model, expected = TreeRegressor(bank[family]), 6617
    else:
        name = "A4" if family == "A4+" else family
        model, expected = nn.Sequential(network(name), nn.Flatten(0)), {"A2": 6689, "A4": 6706}[name]
    if sum(p.numel() for p in model.parameters()) != expected:
        raise RuntimeError(f"The {family} model does not match its registered parameter count.")
    return model


def grid_basis(metadata, order):
    nodes, weights = leggauss(order)
    low, high = np.asarray(metadata["low"]), np.asarray(metadata["high"])
    grid = (low[:, None] + high[:, None]) / 2 + (high[:, None] - low[:, None]) * nodes / 2
    cdf = np.cumsum(weights / weights.sum())
    cdf[-1] = 1.0
    return grid, cdf


def grid_states(indices, order, basis):
    coords = np.unravel_index(indices, (order,) * 9)
    return np.column_stack([basis[i, index] for i, index in enumerate(coords)])


def prepare(cache, run, tree):
    run.mkdir(parents=True, exist_ok=True)
    inputs = {
        "accepted_tree_sha256": sha256(tree),
        "teacher_checkpoint_sha256": FROZEN_SHA256,
        "development_sha256": sha256(cache / "lag20" / "development.json"),
        "trajectory_manifest_sha256": sha256(cache / "trajectories" / "manifest.json"),
        "query_pool_sha256": sha256(cache / "lag20" / "queries.npz"),
        "train_trajectories_sha256": sha256(cache / "trajectories" / "train.npz"),
        "validation_trajectories_sha256": sha256(cache / "trajectories" / "validation.npz"),
    }
    index = run / "prepared.json"
    if index.exists():
        prepared = json.loads(index.read_text())
        if prepared["input_hashes"] != inputs:
            raise ValueError("Prepared distillation data come from different source artifacts.")
        return prepared

    torch.set_num_threads(1)
    started = perf_counter()
    recorded = get_metadata(cache)
    info = recorded["metadata"]
    verification = verify_teacher(cache, recorded)
    teacher = FrozenTeacher(cache, info)
    bank = freeze_structures(tree)
    with np.load(cache / "trajectories" / "train.npz") as source:
        x, y = prediction_pairs(source["states"], 20)
    with np.load(cache / "trajectories" / "validation.npz") as source:
        validation_x, validation_y = prediction_pairs(source["states"], 20)
    with np.load(cache / "lag20" / "queries.npz") as source:
        regular = teacher.standardize(source["x"])
    train_x = teacher.standardize(x)
    train_y = ((y - teacher.target_mean) / teacher.target_std).astype(np.float32)
    train_teacher = teacher.standardized_response(train_x.reshape(-1, 9)).reshape(y.shape).astype(np.float32)
    regular_teacher = teacher.standardized_response(regular).astype(np.float32)
    np.savez(run / "student_data.npz", train_x=train_x, train_y=train_y, train_teacher=train_teacher,
             regular_x=regular, regular_y=regular_teacher, validation_x=teacher.standardize(validation_x),
             validation_y=(validation_y - teacher.target_mean) / teacher.target_std)

    # Replay the exact coordinates evaluated for the recovery, storing only their
    # teacher responses. A4+ uses a mixture of the original finite designs.
    for order in GRID_ORDERS:
        basis, _ = grid_basis(info, order)
        temporary = run / f"pool-{order}.tmp.npy"
        responses = np.lib.format.open_memmap(temporary, mode="w+", dtype=np.float32, shape=(order**9,))
        for start in range(0, len(responses), INPUT_BATCH):
            stop = min(start + INPUT_BATCH, len(responses))
            inputs_grid = grid_states(np.arange(start, stop), order, basis)
            # Use the same native-unit transform and inputs as the recovery.
            responses[start:stop] = teacher.standardized_response(teacher.standardize(inputs_grid))
        responses.flush()
        sample_ids = np.array([0, order, order**9 // 2, order**9 - 1])
        sample_inputs = grid_states(sample_ids, order, basis)
        np.testing.assert_allclose(responses[sample_ids],
                                   teacher.standardized_response(teacher.standardize(sample_inputs)),
                                   rtol=0, atol=2e-6)
        del responses
        temporary.replace(run / f"pool-{order}.npy")
    split = json.loads((cache / "trajectories" / "manifest.json").read_text())
    dev, formal = split["development_train_ids"], split["formal_train_ids"]
    if len(dev) != 8 or len(formal) != 5 or any(len(group) != 8 for group in formal):
        raise ValueError("Wrong training group sizes.")
    unique_ids = [*dev, *(i for group in formal for i in group)]
    if len(set(unique_ids)) != 48 or min(unique_ids) < 0 or max(unique_ids) >= 64:
        raise ValueError("Development and formal training groups must be distinct.")
    prepared = {
        "input_hashes": inputs, "teacher": verification, "metadata": info, "tree_architectures": bank,
        "development_train_ids": dev, "formal_train_ids": formal, "test_read": False,
        "teacher_forward_replays": {
            "natural_train": int(train_y.size), "ordinary_interventions": len(regular),
            "recovered_tree_grids": sum(order**9 for order in GRID_ORDERS),
        },
        "query_pool_sampling": "mixture weighted by original grid sizes, product Gauss weights within each grid",
        "versions": {"torch": torch.__version__, "numpy": np.__version__},
        "preparation_seconds": perf_counter() - started,
    }
    dump_json(index, prepared)
    print(f"Frozen student data prepared in {prepared['preparation_seconds']:.1f} s.", flush=True)
    return prepared


class QueryPool:
    def __init__(self, run, metadata, base_x, base_y):
        self.base_x, self.base_y = base_x, base_y
        self.records = {}
        self.mean = np.asarray(metadata["x_mean"])
        self.std = np.asarray(metadata["x_std"])
        for order in GRID_ORDERS:
            raw, cdf = grid_basis(metadata, order)
            grid = (raw - self.mean[:, None]) / self.std[:, None]
            values = np.load(run / f"pool-{order}.npy", mmap_mode="r")
            if values.shape != (order**9,):
                raise ValueError(f"Query replay grid {order} is incomplete.")
            self.records[order] = grid, cdf, values
        counts = np.array([len(base_y), *(order**9 for order in GRID_ORDERS)], dtype=float)
        self.grid_cdf = np.cumsum(counts / counts.sum())
        self.grid_cdf[-1] = 1.0

    def extended(self, rng):
        chosen = np.searchsorted(self.grid_cdf, rng.random(HALF_BATCH))
        x = np.empty((HALF_BATCH, 9), dtype=np.float32)
        y = np.empty(HALF_BATCH, dtype=np.float32)
        base = chosen == 0
        if base.any():
            i = rng.integers(len(self.base_y), size=int(base.sum()))
            x[base], y[base] = self.base_x[i], self.base_y[i]
        for position, order in enumerate(GRID_ORDERS, start=1):
            mask = chosen == position
            if not mask.any():
                continue
            basis, cdf, responses = self.records[order]
            axes = np.searchsorted(cdf, rng.random((int(mask.sum()), 9)))
            x[mask] = basis[np.arange(9), axes]
            y[mask] = responses[np.ravel_multi_index(axes.T, (order,) * 9)]
        return torch.from_numpy(x), torch.from_numpy(y)


def worker_setup(run, prepared):
    global DATA, QUERY_POOL, VALIDATION, SPECS, RUN
    torch.set_num_threads(1)
    RUN, SPECS = run, prepared
    with np.load(run / "student_data.npz") as source:
        DATA = {key: source[key] for key in source.files}
    QUERY_POOL = QueryPool(run, prepared["metadata"], DATA["regular_x"], DATA["regular_y"])
    VALIDATION = (
        torch.from_numpy(DATA["validation_x"].reshape(-1, 9)).float(),
        torch.from_numpy(DATA["validation_y"].ravel()),
    )


def model_hash(model):
    params = torch.cat([value.detach().flatten() for value in model.parameters()])
    return hashlib.sha256(params.numpy().tobytes()).hexdigest()


def checkpoint_path(run, config):
    prefix = f"{config['family']}-lr{config['lr']:g}-wd{config['decay']:g}"
    return run / config["phase"] / f"d{config['group']}-s{config['seed']}-{prefix}.pt"


def atomic_save(path, contents):
    temporary = path.with_suffix(".tmp")
    torch.save(contents, temporary)
    temporary.replace(path)


def run_fit(config, max_steps):
    started = perf_counter()
    family, seed, group = config["family"], config["seed"], config["group"]
    ids = SPECS["development_train_ids"] if group == -1 else SPECS["formal_train_ids"][group]
    x = torch.from_numpy(DATA["train_x"][ids].reshape(-1, 9))
    truth = torch.from_numpy(DATA["train_y"][ids].ravel())
    nat_teacher = torch.from_numpy(DATA["train_teacher"][ids].ravel())
    q_base, y_base = torch.from_numpy(DATA["regular_x"]), torch.from_numpy(DATA["regular_y"])
    vx, vy = VALIDATION
    torch.manual_seed(seed)
    model = student(family, SPECS["tree_architectures"])
    initial_sha = model_hash(model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["lr"], weight_decay=config["decay"])
    rng_natural, rng_query = np.random.default_rng(seed + 13000), np.random.default_rng(seed + 22000)
    path = checkpoint_path(RUN, config)
    last = 0
    best = {"step": 0, "nrmse": float("inf"), "weights": None}
    history = []
    previous_seconds = 0.0
    if path.exists():
        saved = torch.load(path, weights_only=True, map_location="cpu")
        if saved["config"] != config or saved["initial_sha256"] != initial_sha:
            raise ValueError(f"Cannot resume a different configuration at {path}.")
        model.load_state_dict(saved["weights"])
        optimizer.load_state_dict(saved["optimizer"])
        rng_natural.bit_generator.state = saved["natural_rng"]
        rng_query.bit_generator.state = saved["query_rng"]
        last, best, history, previous_seconds = saved["step"], saved["best"], saved["history"], saved["train_seconds"]
        if last > max_steps:
            raise ValueError(f"Checkpoint {path} has more updates than this phase.")
    for step in range(last + 1, max_steps + 1):
        natural_ids = rng_natural.integers(len(x), size=HALF_BATCH)
        if family == "A4+":
            xq, yq = QUERY_POOL.extended(rng_query)
        else:
            query_ids = rng_query.integers(len(q_base), size=HALF_BATCH)
            xq, yq = q_base[query_ids], y_base[query_ids]
        optimizer.zero_grad(set_to_none=True)
        pn, pq = model(torch.cat((x[natural_ids], xq))).split(HALF_BATCH)
        loss = (
            0.50 * F.mse_loss(pn, truth[natural_ids])
            + 0.25 * F.mse_loss(pn, nat_teacher[natural_ids])
            + 0.25 * F.mse_loss(pq, yq)
        )
        loss.backward()
        optimizer.step()
        if step % VALIDATE_EVERY == 0:
            with torch.inference_mode():
                v = torch.cat([model(part).double() for part in vx.split(2048)])
                risk = (v - vy).square().mean().sqrt().item()
            if not np.isfinite(risk) or not np.isfinite(loss.item()):
                raise RuntimeError(f"Non-finite training or validation loss at {step} for {config}.")
            history.append({"step": step, "validation_nrmse": risk, "batch_loss": loss.item()})
            if risk < best["nrmse"]:
                best = {"step": step, "nrmse": risk, "weights": copy.deepcopy(model.state_dict())}
            atomic_save(path, {
                "config": config, "initial_sha256": initial_sha, "step": step, "history": history,
                "weights": model.state_dict(), "optimizer": optimizer.state_dict(), "best": best,
                "natural_rng": rng_natural.bit_generator.state, "query_rng": rng_query.bit_generator.state,
                "train_seconds": previous_seconds + (perf_counter() - started),
            })
    return {**config, "initial_sha256": initial_sha, "history": history,
            "best_step": best["step"], "best_validation_nrmse": best["nrmse"],
            "parameters": sum(p.numel() for p in model.parameters()), "checkpoint": str(path.relative_to(RUN)),
            "executed_updates": max_steps - last, "seconds": perf_counter() - started,
            "train_seconds": previous_seconds + (perf_counter() - started)}


def configs(phase, settings=None):
    if phase == "development":
        return [{"phase": phase, "family": name, "seed": DEV_SEED, "group": -1, "lr": lr, "decay": decay}
                for name, lr, decay in product(FAMILIES, RATES, WEIGHT_DECAYS)]
    return [{"phase": phase, "family": name, "seed": seed, "group": group,
             "lr": settings[name]["lr"], "decay": settings[name]["decay"]}
            for group, seed, name in product(range(5), INIT_SEEDS, FAMILIES)]


def job_batch(run, prepared, jobs, steps, workers):
    paths = [checkpoint_path(run, job) for job in jobs]
    for path in paths:
        path.parent.mkdir(exist_ok=True)
    started = perf_counter()
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn"), initializer=worker_setup,
                             initargs=(run, prepared)) as pool:
        keys = {pool.submit(run_fit, job, steps): index for index, job in enumerate(jobs)}
        results = [None] * len(jobs)
        for future in as_completed(keys):
            row = future.result()
            results[keys[future]] = row
            print(f"{row['phase']} {row['family']} d={row['group']} seed={row['seed']} "
                  f"lr={row['lr']:g} wd={row['decay']:g} step={steps:,} "
                  f"updates={row['executed_updates']:,} ({row['seconds']:.1f}s)", flush=True)
    return results, perf_counter() - started


def pilot(run, prepared, workers):
    jobs = [{"phase": "pilot", "family": family, "seed": DEV_SEED, "group": -1, "lr": 0.001, "decay": 0.0001}
            for family in FAMILIES]
    short, elapsed = job_batch(run, prepared, jobs, 500, workers)
    resumed, continued = job_batch(run, prepared, jobs, 1000, workers)
    single, _ = job_batch(run, prepared, [{**jobs[2], "phase": "pilot-single"}], 1000, 1)
    for before, after in zip(short, resumed):
        if after["history"][:1] != before["history"] or after["executed_updates"] != 500:
            raise RuntimeError("Checkpoints did not resume from the validated pilot state.")
    if resumed[2]["history"] != single[0]["history"]:
        raise RuntimeError("Resumed training differs from the uninterrupted control.")
    estimates = {row["family"]: row["seconds"] / 500 * INITIAL_STEPS for row in resumed}
    check = {"wall_seconds_first": elapsed, "wall_seconds_resume": continued, "resume_verified": True,
             "pilot_500": short, "pilot_resume": resumed,
             "estimated_serial_seconds_per_fit": estimates,
             "projected_wall_seconds": 21 * sum(estimates.values()) / workers}
    dump_json(run / "pilot.json", check)
    print("Pilot and exact checkpoint continuation passed.", flush=True)


def selected_rows(results):
    return {name: min((row for row in results if row["family"] == name),
                      key=lambda row: row["best_validation_nrmse"]) for name in FAMILIES}


def declining(row):
    values = [entry["validation_nrmse"] for entry in row["history"][-5:]]
    return len(values) == 5 and all(b < a for a, b in pairwise(values))


def develop(run, prepared, workers):
    jobs = configs("development")
    initial = run / "development_initial.json"
    if initial.exists():
        saved = json.loads(initial.read_text())
        completed, elapsed, triggered = saved["fits"], saved["elapsed_seconds"], saved["extension_triggers"]
    else:
        completed, elapsed = job_batch(run, prepared, jobs, INITIAL_STEPS, workers)
        first = selected_rows(completed)
        triggered = [family for family, row in first.items() if declining(row)]
        dump_json(initial, {"fits": completed, "elapsed_seconds": elapsed, "extension_triggers": triggered})
    steps = INITIAL_STEPS
    if triggered:
        print(f"Uniform validation extension triggered by {', '.join(triggered)}.", flush=True)
        steps *= 2
        completed, elapsed_more = job_batch(run, prepared, jobs, steps, workers)
        elapsed += elapsed_more
    winners = selected_rows(completed)
    controls = {
        "ordinary": min(("A2", "A4"), key=lambda name: winners[name]["best_validation_nrmse"]),
        "random_tree": min(("R1", "R2", "R3"), key=lambda name: winners[name]["best_validation_nrmse"]),
        "extra_queries": "A4+",
    }
    dump_json(run / "development_summary.json", {
        "fits": completed, "seconds": elapsed, "extension_triggers": triggered,
        "chosen": {name: {key: row[key] for key in ("lr", "decay", "best_step", "best_validation_nrmse")}
                   for name, row in winners.items()},
        "still_declining": [name for name, row in winners.items() if declining(row)],
    })
    lock = {"settings": {name: {key: item[key] for key in ("lr", "decay")} for name, item in winners.items()},
            "controls": controls, "steps": steps, "prepared_sha256": sha256(run / "prepared.json"),
            "test_read": False}
    dump_json(run / "locked_comparison.json", lock)
    print(f"Development complete. Frozen controls: {controls}.", flush=True)
    return lock


def formal(run, prepared, lock, workers):
    if lock["prepared_sha256"] != sha256(run / "prepared.json"):
        raise ValueError("Frozen settings and prepared data do not match.")
    tasks = configs("formal", lock["settings"])
    rows, elapsed = job_batch(run, prepared, tasks, lock["steps"], workers)
    for group, seed in product(range(5), INIT_SEEDS):
        paired = [row for row in rows if row["group"] == group and row["seed"] == seed]
        tree = {row["initial_sha256"] for row in paired if row["family"] in TREE_FAMILIES}
        ordinary = {row["initial_sha256"] for row in paired if row["family"] in ("A4", "A4+")}
        if len(tree) != 1 or len(ordinary) != 1:
            raise ValueError(f"Initial weights are not paired for group {group}, seed {seed}.")
    if len(rows) != 105:
        raise ValueError("Formal comparison is incomplete.")
    dump_json(run / "formal_summary.json", {
        "fits": rows, "seconds": elapsed, "steps": lock["steps"],
        "locked_sha256": sha256(run / "locked_comparison.json"), "test_read": False,
    })
    print("105 formal student fits complete. No test trajectory was opened during fitting.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("pilot", "development", "formal", "all"))
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--tree", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    prepared = prepare(args.cache, args.run, args.tree)
    if args.stage == "pilot":
        pilot(args.run, prepared, args.workers)
        return
    locked_path = args.run / "locked_comparison.json"
    if args.stage in ("development", "all") and not locked_path.exists():
        lock = develop(args.run, prepared, args.workers)
    else:
        lock = json.loads(locked_path.read_text())
    if args.stage in ("formal", "all"):
        formal(args.run, prepared, lock, args.workers)


if __name__ == "__main__":
    main()
