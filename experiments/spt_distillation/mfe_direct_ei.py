"""Compute a complete nine-source EI table from the integrated MFE response."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import multiprocessing as mp
import platform
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import numpy as np
from mfe_benchmark import ATOL, RTOL, UPSTREAM, integrate, rhs
from scipy.integrate import DOP853, solve_ivp
from scipy.special import logsumexp
from scipy.stats import qmc

from eid import UniformBox
from eid.spt import SPTConfig, build_spt_from_ei_table, exact_candidate_selector

N = 9
SOURCES = tuple(range(N))
FULL = (1 << N) - 1
LAG = 20
OUTER = 512
MARGINAL = 256
SEEDS = {"outer": 14211, "inner": 14212, "noise": 14213}
SYN_TOLERANCE = 1e-3
BATCH = 64
SOLVER_CHECK_TOLERANCE = 1e-7


class BatchedDOP853(DOP853):
    """Share time steps, accepting a step only if each trajectory passes the DOP853 norm."""

    def _estimate_error_norm(self, derivatives, step, scale):
        # Match SciPy's DOP853 formula, applying it to each nine-dimensional state.
        err5 = (derivatives.T @ self.E5 / scale).reshape(N, -1)
        err3 = (derivatives.T @ self.E3 / scale).reshape(N, -1)
        norm5 = np.square(err5).sum(axis=0)
        norm3 = np.square(err3).sum(axis=0)
        scale = np.sqrt(N * (norm5 + 0.01 * norm3))
        norms = np.divide(norm5, scale, out=np.zeros_like(norm5), where=scale > 0)
        return abs(step) * np.max(norms)


def batched_rhs(time, flat):
    return rhs(time, flat.reshape(N, -1)).reshape(-1)


def predict(states):
    result = np.empty(len(states))
    for first in range(0, len(states), BATCH):
        block = states[first:first + BATCH]
        initial = np.ascontiguousarray(block.T).reshape(-1)
        solved = solve_ivp(batched_rhs, (0, LAG), initial, method=BatchedDOP853,
                           rtol=RTOL, atol=ATOL, t_eval=[LAG])
        if not solved.success or solved.y.shape != (initial.size, 1) or not np.isfinite(solved.y).all():
            raise ValueError(f"Non-finite or incomplete MFE endpoint batch: {solved.message}")
        result[first:first + len(block)] = solved.y[:len(block), 0]
    return result


def sources_of(mask):
    return tuple(index for index in SOURCES if mask & (1 << index))


def sobol(box, count, seed):
    return box.from_unit(qmc.Sobol(N, scramble=True, seed=seed).random_base2(int(math.log2(count))))


def log_density(y, mean, sd):
    return -0.5 * np.square((y - mean) / sd) - math.log(sd * math.sqrt(2 * math.pi))


def init_worker(outer, inner, y, sigma):
    global DRAW_OUTER, DRAW_INNER, DRAW_Y, DRAW_SIGMA
    DRAW_OUTER, DRAW_INNER, DRAW_Y, DRAW_SIGMA = outer, inner, y, sigma


def complete_points(outer, inner, columns):
    points = inner.copy()
    if columns:
        points[:, :, columns] = outer[:, None, columns]
    return points.reshape(-1, N)


def marginal_task(mask):
    started = perf_counter()
    points = complete_points(DRAW_OUTER, DRAW_INNER, sources_of(mask))
    prediction = predict(points).reshape(DRAW_INNER.shape[:2])
    logs = log_density(DRAW_Y[:, None], prediction, DRAW_SIGMA)
    marginal = logsumexp(logs, axis=1) - math.log(logs.shape[1])
    if not np.isfinite(marginal).all():
        raise ValueError(f"Non-finite log density for subset mask {mask}.")
    return mask, marginal, perf_counter() - started


def check_solver(outer, inner):
    subsets = ((), (0,), (0, 3, 7), tuple(range(8)))
    pool = np.concatenate([complete_points(outer[:16], inner[:16, :4], columns) for columns in subsets])
    reference = np.array([integrate(row, [LAG])[-1, 0] for row in pool])
    tighter = np.array([integrate(row, [LAG], rtol=1e-11, atol=1e-13)[-1, 0] for row in pool])
    batched = predict(pool)
    errors = {
        "comparison_count": len(pool), "batched_vs_pointwise_max_abs": float(abs(batched - reference).max()),
        "batched_vs_tighter_max_abs": float(abs(batched - tighter).max()),
        "threshold": SOLVER_CHECK_TOLERANCE,
    }
    if max(errors["batched_vs_pointwise_max_abs"], errors["batched_vs_tighter_max_abs"]) > SOLVER_CHECK_TOLERANCE:
        raise ValueError(f"MFE solver check failed: {errors}")
    return errors


def dump_json(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def save_marginals(directory, masks, outer, inner, y, sd, workers):
    directory.mkdir(parents=True, exist_ok=True)
    pending = []
    for mask in masks:
        file = directory / f"{mask:03d}.npz"
        if file.exists():
            with np.load(file, allow_pickle=False) as data:
                if data["density"].shape != (len(outer),) or not np.isfinite(data["density"]).all():
                    raise ValueError(f"Invalid saved marginal {file}.")
        else:
            pending.append(mask)
    print(f"Found {len(masks)-len(pending)} complete marginals. Computing {len(pending)}.", flush=True)
    started = perf_counter()
    if pending:
        with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("fork"),
                                 initializer=init_worker, initargs=(outer, inner, y, sd)) as pool:
            futures = [pool.submit(marginal_task, mask) for mask in pending]
            for task in as_completed(futures):
                mask, density, seconds = task.result()
                temporary = directory / f"{mask:03d}.tmp"
                with temporary.open("wb") as file:
                    np.savez(file, density=density, seconds=seconds)
                temporary.replace(directory / f"{mask:03d}.npz")
    return perf_counter() - started, len(pending)


def checked_marginals(directory, masks):
    rows, times = {}, {}
    for mask in masks:
        with np.load(directory / f"{mask:03d}.npz", allow_pickle=False) as record:
            rows[mask], times[mask] = record["density"], float(record["seconds"])
    return rows, times


class CandidateViolation(ValueError):
    """A numerical candidate residual failed before EID selected a split."""


def audit_table(ei_table):
    xi = {key: value - sum(ei_table[(index,)] for index in key) for key, value in ei_table.items()}
    raw_candidates = []
    threshold = -SYN_TOLERANCE

    def candidate_selector(node):
        kind, candidates = exact_candidate_selector(node)
        bad = []
        for left, right in candidates:
            value = xi[node] - xi[left] - xi[right]
            raw_candidates.append({"parent": node, "left": left, "right": right, "syn_nats": value})
            if value < threshold:
                bad.append(value)
        if bad:
            raise CandidateViolation(f"Syn violation: minimum={min(bad):.12g}, "
                                     f"threshold={threshold:.12g}, affected_count={len(bad)}.")
        return kind, candidates

    tree = None
    cause = None
    ei_bad = [value for value in ei_table.values() if value < threshold]
    xi_bad = [value for value in xi.values() if value < threshold]
    try:
        if ei_bad or xi_bad:
            # Record every root candidate even if the full EI/Xi checks fail.
            candidate_selector(SOURCES)
            failures = ei_bad + xi_bad
            raise CandidateViolation(f"EI/Xi violation: minimum={min(failures):.12g}, "
                                     f"threshold={threshold:.12g}, affected_count={len(failures)}.")
        tree = build_spt_from_ei_table(SOURCES, ei_table, config=SPTConfig(syn_tolerance=SYN_TOLERANCE),
                                       candidate_selector=candidate_selector)
        if abs(tree.closure_error) > SYN_TOLERANCE:
            raise CandidateViolation(f"Tree closure exceeds tolerance: {tree.closure_error:g}.")
    except CandidateViolation as exc:
        cause = str(exc)
        tree = None

    def summarize(values):
        return {"minimum": min(values), "below_threshold_count": sum(value < threshold for value in values),
                "tolerance_negative_count": sum(threshold <= value < 0 for value in values)}

    return {
        "status": "pass_first_grid" if tree is not None else "rejected_numerical_gate", "failure": cause,
        "syn_tolerance_nats": SYN_TOLERANCE, "threshold_nats": threshold,
        "ei": summarize(list(ei_table.values())), "xi": summarize(list(xi.values())),
        "syn": summarize([row["syn_nats"] for row in raw_candidates]),
        "raw_candidates": raw_candidates, "tree": asdict(tree) if tree is not None else None,
    }, xi


def load_input(path, pilot):
    data = json.loads(path.read_text())
    if data["lag"] != LAG or data["re"] != 400 or data["upstream_commit"] != UPSTREAM:
        raise ValueError("Input metadata disagrees with the MFE benchmark.")
    box = UniformBox(data["bounds"])
    if box.dimension != N or not math.isfinite(data["training_target_std"]) or data["training_target_std"] <= 0:
        raise ValueError("Invalid intervention support or noise scale.")
    outside = 128 if pilot else OUTER
    inside = 64 if pilot else MARGINAL
    outer = sobol(box, outside, SEEDS["outer"])
    inner = sobol(box, outside * inside, SEEDS["inner"]).reshape(outside, inside, N)
    sigma = 0.10 * data["training_target_std"]
    protocol = {
        **data, "outer_points": outside, "inner_points": inside, "seeds": SEEDS,
        "measurement_noise_std": sigma, "fixed_query_budget": (8 if pilot else FULL) * outside * inside + outside,
        "mode": "pilot" if pilot else "complete", "rtol": RTOL, "atol": ATOL, "solver_batch": BATCH,
        "versions": {"python": platform.python_version(), **{
            pkg: version(pkg) for pkg in ("numpy", "scipy", "eid-toolbox")
        }},
        "code_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    return outer, inner, sigma, protocol


def run(input_path, output, workers, pilot):
    outer, inner, sigma, protocol = load_input(input_path, pilot)
    output.mkdir(parents=True, exist_ok=True)
    descriptor = output / "protocol.json"
    if descriptor.exists() and json.loads(descriptor.read_text()) != protocol:
        raise ValueError("Existing marginals belong to a different protocol.")
    dump_json(descriptor, protocol)
    solver_check = check_solver(outer, inner)
    dump_json(output / "solver_check.json", solver_check)
    mean_outer = predict(outer)
    y = mean_outer + sigma * np.random.default_rng(SEEDS["noise"]).standard_normal(len(outer))
    masks = [0, 1, 2, 3, 17, 255, 384, 510] if pilot else list(range(FULL))
    directory = output / "marginals"
    seconds, computed = save_marginals(directory, masks, outer, inner, y, sigma, workers)
    rows, timing = checked_marginals(directory, masks)
    summary = {
        "solver_check": solver_check, "subsets_completed": len(rows), "new_subsets": computed,
        "marginal_wall_seconds": seconds, "cumulative_subset_worker_seconds": sum(timing.values()),
        "measured_marginal_solves": len(rows) * inner.shape[0] * inner.shape[1],
    }
    if pilot:
        dump_json(output / "pilot.json", summary)
        print(json.dumps(summary, indent=2), flush=True)
        return
    rows[FULL] = log_density(y, mean_outer, sigma)
    terms = np.stack([rows[mask] - rows[0] for mask in range(1, FULL + 1)])
    ei_table = {sources_of(mask): float(value) for mask, value in enumerate(terms.mean(axis=1), start=1)}
    audit, xi = audit_table(ei_table)
    table = [{"sources": key, "ei_nats": val, "xi_nats": xi[key],
              "outer_pointwise_se_nats": float(terms[mask].std(ddof=1) / np.sqrt(len(outer)))}
             for mask, (key, val) in enumerate(ei_table.items())]
    dump_json(output / "ei_table.json", table)
    dump_json(output / "audit.json", {**summary, **audit})
    np.savez_compressed(output / "raw_log_densities.npz", outer=outer, noisy_response=y, mean=mean_outer,
                        log_density=np.stack([rows[mask] for mask in range(FULL + 1)]))
    print(json.dumps({"status": audit["status"], "reason": audit["failure"], **summary,
                      "syn": audit["syn"], "ei": audit["ei"], "xi": audit["xi"]}, indent=2), flush=True)
    if audit["status"] != "pass_first_grid":
        raise SystemExit(3)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--workers", required=True, type=int)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    if version("eid-toolbox") != "0.3.0" or args.workers <= 0:
        parser.error("The run requires EID 0.3.0 and at least one CPU worker.")
    run(args.input, args.output, args.workers, args.pilot)
