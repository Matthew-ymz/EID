"""Freeze the registered MFE teacher and audit its continuous EI decomposition."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from concurrent.futures import ProcessPoolExecutor, as_completed
from importlib.metadata import version
from itertools import combinations
from multiprocessing import get_context
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from mfe_benchmark import prediction_pairs
from mfe_development import network
from mfe_direct_ei import FULL, N, audit_table, complete_points, dump_json, log_density, sobol, sources_of
from scipy.special import logsumexp
from scipy.stats import norm

from eid import UniformBox

FROZEN_NAME = "Reference-lr0.001-wd0.0001.pt"
FROZEN_SHA256 = "816d9a15613ee6e911156ca897a81a7176b2c07339fe8d81141dfb179561e278"
FROZEN_STEP = 18_500
SEEDS = (14211, 14311, 14411)
FORWARD_BATCH = 4096
PILOT_MASKS = (0, 1, 2, 3, 8, 17, 32, 63, 127, 255, 384, 510)


def as_digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class FrozenTeacher:
    def __init__(self, root, metadata):
        checkpoint = root / "lag20" / "checkpoints" / FROZEN_NAME
        if as_digest(checkpoint) != FROZEN_SHA256:
            raise ValueError("The checkpoint fingerprint differs from the frozen teacher.")
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if saved["best"]["step"] != FROZEN_STEP:
            raise ValueError("The frozen best step differs from the recorded step.")
        self.model = network("Reference")
        self.model.load_state_dict(saved["best"]["weights"])
        self.model.eval().requires_grad_(False)
        self.mean = np.asarray(metadata["x_mean"])
        self.std = np.asarray(metadata["x_std"])
        self.target_mean = metadata["target_mean"]
        self.target_std = metadata["target_std"]
        self.sigma = 0.10 * self.target_std
        if self.mean.shape != (N,) or self.std.shape != (N,) or min(self.std) <= 0 or self.sigma <= 0:
            raise ValueError("The natural training statistics have invalid shape or scale.")

    def standardize(self, states):
        return np.asarray((states - self.mean) / self.std, dtype=np.float32)

    @torch.inference_mode()
    def standardized_response(self, normalized_states):
        tensor = torch.from_numpy(normalized_states)
        return torch.cat([self.model(chunk).flatten().double() for chunk in tensor.split(FORWARD_BATCH)]).numpy()

    def response(self, states):
        return self.target_mean + self.target_std * self.standardized_response(self.standardize(states))


def get_metadata(root):
    path = root / "lag20" / "development.json"
    recorded = json.loads(path.read_text())
    if not recorded["gate"]["passed"] or recorded["metadata"]["lag"] != 20:
        raise ValueError("The original MFE development gate or forecast horizon differs.")
    return recorded


def verify_teacher(root, recorded):
    torch.set_num_threads(1)
    info = recorded["metadata"]
    teacher = FrozenTeacher(root, info)
    manifest = json.loads((root / "trajectories" / "manifest.json").read_text())
    expected = {"train": 64, "validation": 16, "test": 32}
    if {name: split["accepted"] for name, split in manifest["splits"].items()} != expected:
        raise ValueError("The sealed MFE splits differ from the registered trajectory counts.")
    with np.load(root / "trajectories" / "train.npz") as data:
        x, y = prediction_pairs(data["states"], 20)
    all_x = x.reshape(-1, 9)
    np.testing.assert_allclose(all_x.mean(axis=0), teacher.mean, atol=1e-14, rtol=0)
    np.testing.assert_allclose(all_x.std(axis=0), teacher.std, atol=1e-14, rtol=0)
    np.testing.assert_allclose((y.ravel().mean(), y.ravel().std()),
                               (teacher.target_mean, teacher.target_std), atol=1e-14, rtol=0)
    low, high = np.quantile(all_x, (0.01, 0.99), axis=0)
    np.testing.assert_allclose([low, high], [info["low"], info["high"]], atol=1e-14, rtol=0)
    with np.load(root / "trajectories" / "validation.npz") as data:
        x, y = prediction_pairs(data["states"], 20)
    results = teacher.response(x.reshape(-1, N)).reshape(y.shape)
    score = float(np.sqrt(np.square(results - y).mean(axis=1).mean()) / teacher.target_std)
    np.testing.assert_allclose(score, recorded["gate"]["best"]["Reference"]["best_validation_nrmse"], atol=2e-7, rtol=0)
    with np.load(root / "lag20" / "queries.npz") as data:
        np.testing.assert_array_equal([data["low"], data["high"]], [info["low"], info["high"]])
        heldout_x, heldout_y = data["holdout_x"], data["holdout_y"]
        if data["x"].shape != (8192, N) or heldout_x.shape != (2048, N):
            raise ValueError("The cached intervention pools differ from the registered sizes.")
    pred = teacher.response(heldout_x)
    z = np.random.default_rng(13991).standard_normal(65_536)
    samples = pred[0] + teacher.sigma * z
    np.testing.assert_allclose(samples.mean(), pred[0], atol=0.02 * teacher.sigma, rtol=0)
    np.testing.assert_allclose(samples.std(), teacher.sigma, rtol=0.02)
    np.testing.assert_allclose(log_density(samples, pred[0], teacher.sigma),
                               norm.logpdf(samples, loc=pred[0], scale=teacher.sigma), atol=1e-12, rtol=0)
    return {
        "checkpoint_name": FROZEN_NAME, "checkpoint_sha256": FROZEN_SHA256, "best_step": FROZEN_STEP,
        "parameters": sum(p.numel() for p in teacher.model.parameters()), "validation_nrmse": score,
        "target_std": teacher.target_std, "analysis_noise_std": teacher.sigma,
        "heldout_teacher_vs_equation": {
            "count": len(pred), "teacher_output_range": [float(pred.min()), float(pred.max())],
            "equation_output_range": [float(heldout_y.min()), float(heldout_y.max())],
            "mean_rmse_native_units": float(np.sqrt(np.square(pred - heldout_y).mean())),
        },
        "analytic_density_check": "passed", "new_equation_queries": 0, "natural_test_arrays_opened": False,
    }


def draws(box, seed, doubled):
    outer_count, marginal_count = (1024, 512) if doubled else (512, 256)
    outer = sobol(box, outer_count, seed)
    flat_inner = sobol(box, outer_count * marginal_count, seed + 1)
    if doubled:
        # Keep the first-grid samples as a subarray of the larger grid.
        inner = flat_inner.reshape(2, 2, 512, 256, N).transpose(0, 2, 1, 3, 4).reshape(1024, 512, N)
    else:
        inner = flat_inner.reshape(512, 256, N)
    return outer, inner


def init_integration(root, metadata, seed, doubled, mean_outer):
    global TEACHER, OUTER, INNER, RESPONSE
    torch.set_num_threads(1)
    TEACHER = FrozenTeacher(root, metadata)
    box = UniformBox(np.column_stack((metadata["low"], metadata["high"])))
    OUTER, INNER = draws(box, seed, doubled)
    RESPONSE = mean_outer + TEACHER.sigma * np.random.default_rng(seed + 2).standard_normal(len(OUTER))


def evaluate_marginal(mask):
    started = perf_counter()
    points = complete_points(OUTER, INNER, sources_of(mask))
    forward_started = perf_counter()
    means = TEACHER.response(points).reshape(INNER.shape[:2])
    forward_seconds = perf_counter() - forward_started
    logs = logsumexp(log_density(RESPONSE[:, None], means, TEACHER.sigma), axis=1) - math.log(INNER.shape[1])
    if not np.isfinite(logs).all():
        raise ValueError(f"Frozen teacher marginal {mask} returned non-finite density.")
    return mask, logs, perf_counter() - started, forward_seconds


def integrate_seed(root, metadata, seed, doubled, output, workers, pilot):
    output.mkdir(parents=True, exist_ok=True)
    started = perf_counter()
    teacher = FrozenTeacher(root, metadata)
    outer, _ = draws(UniformBox(np.column_stack((metadata["low"], metadata["high"]))), seed, doubled)
    mean_outer = teacher.response(outer)
    y = mean_outer + teacher.sigma * np.random.default_rng(seed + 2).standard_normal(len(outer))
    masks = PILOT_MASKS if pilot else range(FULL)
    manifest = {
        "teacher_sha256": FROZEN_SHA256, "seed": seed, "outer_points": len(outer),
        "marginal_points": 512 if doubled else 256, "pilot": pilot, "sigma": teacher.sigma,
        "bounds": [metadata["low"], metadata["high"]], "eid_version": version("eid-toolbox"),
        "torch_version": version("torch"), "source_sha256": as_digest(Path(__file__)),
    }
    destination = output / "protocol.json"
    if destination.exists() and json.loads(destination.read_text()) != manifest:
        raise ValueError("Cached marginals disagree with the frozen protocol.")
    dump_json(destination, manifest)
    marginal_dir = output / "marginals"
    marginal_dir.mkdir(exist_ok=True)
    pending = [mask for mask in masks if not (marginal_dir / f"{mask:03d}.npz").exists()]
    if pending:
        with ProcessPoolExecutor(
            max_workers=workers, mp_context=get_context("spawn"), initializer=init_integration,
            initargs=(root, metadata, seed, doubled, mean_outer),
        ) as pool:
            futures = [pool.submit(evaluate_marginal, mask) for mask in pending]
            for task in as_completed(futures):
                mask, density, seconds, forward_seconds = task.result()
                temporary = marginal_dir / f"{mask:03d}.tmp"
                with temporary.open("wb") as file:
                    np.savez(file, density=density, seconds=seconds, forward_seconds=forward_seconds)
                temporary.replace(marginal_dir / f"{mask:03d}.npz")
    rows, total_seconds, forward_seconds = {}, 0.0, 0.0
    for mask in masks:
        with np.load(marginal_dir / f"{mask:03d}.npz", allow_pickle=False) as saved:
            rows[mask] = saved["density"]
            if rows[mask].shape != (len(outer),) or not np.isfinite(rows[mask]).all():
                raise ValueError(f"Invalid cached marginal {mask}.")
            total_seconds += float(saved["seconds"])
            forward_seconds += float(saved["forward_seconds"])
    timing = {
        "wall_seconds": perf_counter() - started, "worker_seconds": total_seconds,
        "forward_worker_seconds": forward_seconds, "completed_marginals": len(rows),
        "logical_teacher_evaluations": len(rows) * len(outer) * manifest["marginal_points"] + len(outer),
        "executed_teacher_evaluations": len(pending) * len(outer) * manifest["marginal_points"] + len(outer),
        "subset_workers": workers,
    }
    if pilot:
        dump_json(output / "pilot.json", timing)
        return timing
    rows[FULL] = log_density(y, mean_outer, teacher.sigma)
    ordered = np.stack([rows[mask] for mask in range(FULL + 1)])
    terms = ordered[1:] - ordered[0]
    ei = {sources_of(mask): float(value) for mask, value in enumerate(terms.mean(axis=1), 1)}
    audit, xi = audit_table(ei)
    table = [
        {"sources": key, "ei_nats": val, "xi_nats": xi[key],
         "outer_pointwise_se_nats": float(terms[mask].std(ddof=1) / np.sqrt(len(outer)))}
        for mask, (key, val) in enumerate(ei.items())
    ]
    dump_json(output / "ei_table.json", table)
    dump_json(output / "audit.json", {**timing, **audit})
    np.savez_compressed(output / "raw_log_densities.npz", log_density=ordered,
                        outer=outer, noisy_response=y, mean=mean_outer)
    print(json.dumps({"seed": seed, "doubled": doubled, "status": audit["status"], "ei": audit["ei"], "xi": audit["xi"],
                      "syn": audit["syn"], **timing}), flush=True)
    return audit


def structure(root):
    if not root["children"]:
        return set()
    own = {tuple(root["sources"])} if len(root["sources"]) < N else set()
    return own.union(*(structure(child) for child in root["children"]))


def stability(audits):
    valid = [item["tree"]["root"] for item in audits if item["tree"] is not None]
    if len(valid) != len(SEEDS):
        return {"passed": False, "valid_seed_count": len(valid)}
    splits = [tuple(sorted(tuple(child["sources"]) for child in root["children"])) for root in valid]
    sets = [structure(root) for root in valid]
    pair_scores = [len(a & b) / len(a | b) for a, b in combinations(sets, 2)]
    mean_jaccard = float(np.mean(pair_scores))
    agreement = max(splits.count(split) for split in splits)
    return {"passed": agreement >= 2 and mean_jaccard >= 0.70, "valid_seed_count": len(valid),
            "root_splits": splits, "root_agreement_count": agreement, "average_jaccard": mean_jaccard}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=6, choices=range(1, 9))
    parser.add_argument("stage", choices=("pilot", "first", "doubled"))
    args = parser.parse_args()
    if version("eid-toolbox") != "0.3.0":
        parser.error("Use the registered EID 0.3.0 version.")
    recorded = get_metadata(args.cache)
    args.output.mkdir(parents=True, exist_ok=True)
    verification = verify_teacher(args.cache, recorded)
    dump_json(args.output / "teacher_verification.json", verification)
    doubled = args.stage == "doubled"
    if args.stage == "pilot":
        timing = integrate_seed(args.cache, recorded["metadata"], SEEDS[0], False,
                                args.output / "pilot", args.workers, True)
        print(json.dumps({**verification, **timing}, indent=2), flush=True)
        return
    batch = args.output / args.stage
    audits = [
        integrate_seed(args.cache, recorded["metadata"], seed, doubled, batch / str(seed), args.workers, False)
        for seed in SEEDS
    ]
    stable = stability(audits)
    dump_json(batch / "stability.json", stable)
    print(json.dumps({"stage": args.stage, **stable}, indent=2), flush=True)


if __name__ == "__main__":
    main()
