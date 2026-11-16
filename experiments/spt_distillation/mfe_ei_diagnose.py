"""Diagnose the frozen MFE EI table and compare marginal integration on two fixed subsets."""

from __future__ import annotations

import argparse
import copy
import json
import math
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from multiprocessing import get_context
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from mfe_direct_ei import FULL, SOURCES, N, complete_points, dump_json, sobol
from mfe_frozen_teacher import SEEDS, FrozenTeacher, get_metadata
from numpy.polynomial.hermite import hermgauss
from numpy.polynomial.legendre import leggauss
from scipy.integrate import simpson
from scipy.special import logsumexp, xlogy

from eid import UniformBox
from eid.spt import _queyranne_candidates, canonical_split, exact_candidate_selector

# Two target coalitions, selected using only the archived runs, not the new seeds.
# (4, 5) is the weakest repeatedly negative pair, and (2, 4, 9) the weakest
# repeatedly negative coalition overall. Internal source IDs are zero-based.
TARGETS = ((3, 4), (1, 3, 8))
FRESH = tuple(range(18201, 18207))
SUPERSET = tuple(sorted(set().union(*TARGETS)))
MASKS = [(), *((index,) for index in SUPERSET), *TARGETS]


def mask_of(key):
    return sum(1 << i for i in key)


def observations(logs):
    ei = logs - logs[0]
    xi = ei.copy()
    for mask in range(1, FULL + 1):
        parts = [1 << i for i in SOURCES if mask & (1 << i)]
        xi[mask] -= ei[parts].sum(axis=0)
    return ei, xi


def how_far(values):
    values = values[1:]
    return {
        "rms_nats": float(np.sqrt(np.mean(np.square(values)))),
        "max_abs_nats": float(np.max(np.abs(values))),
        "median_abs_nats": float(np.median(np.abs(values))),
    }


def compare_root(ei):
    def residual(left, right):
        return ei[FULL] - ei[mask_of(left)] - ei[mask_of(right)]

    _, exhaustive = exact_candidate_selector(SOURCES)
    ranked = sorted((float(residual(left, right)), left, right) for left, right in exhaustive)
    queried = set()

    def score(left, right):
        queried.add(canonical_split(left, right, SOURCES))
        return residual(left, right)

    candidates = [canonical_split(left, right, SOURCES) for left, right in _queyranne_candidates(SOURCES, score)]
    found = min((float(score(left, right)), left, right) for left, right in candidates)
    f = ei[-1] - ei - ei[::-1]
    slacks = [f[base | (1 << i)] + f[base | (1 << j)] - f[base] - f[base | (1 << i) | (1 << j)]
              for i, j in combinations(SOURCES, 2) for base in range(FULL + 1)
              if not base & ((1 << i) | (1 << j))]
    return {
        "exhaustive_root": ranked[0], "root_best_to_runnerup_gap_nats": ranked[1][0] - ranked[0][0],
        "queyranne_root": found, "queyranne_objective_gap_nats": found[0] - ranked[0][0],
        "exhaustive_costs": len(ranked), "queyranne_distinct_costs": len(queried),
        "submodularity_inequalities": len(slacks), "submodularity_slack_minimum": float(min(slacks)),
        "submodularity_slack_below_minus_0_001": int(np.count_nonzero(np.array(slacks) < -0.001)),
    }


def archive_audit(archive):
    out = []
    for seed in SEEDS:
        with np.load(archive / "first" / str(seed) / "raw_log_densities.npz") as old, np.load(
            archive / "doubled" / str(seed) / "raw_log_densities.npz",
        ) as new:
            first, latest = old["log_density"], new["log_density"]
            np.testing.assert_array_equal(old["outer"], new["outer"][:512])
            np.testing.assert_allclose(old["noisy_response"], new["noisy_response"][:512], atol=2e-7, rtol=0)
        _, small_xi = observations(first)
        ei, xi = observations(latest)
        xi64 = xi.mean(axis=1)
        _, xi32 = observations(latest.astype(np.float32))
        precise_ei = [math.fsum(row.tolist()) / len(row) for row in ei]
        xi_compensated = np.asarray([
            math.fsum([precise_ei[mask], *(-precise_ei[1 << i] for i in SOURCES if mask & (1 << i))])
            for mask in range(FULL + 1)
        ])
        worst = int(xi64.argmin())
        inner = (xi[:, :512] - small_xi).mean(axis=1)
        outer = xi64 - xi[:, :512].mean(axis=1)
        np.testing.assert_allclose(inner + outer, xi64 - small_xi.mean(axis=1), atol=3e-15, rtol=0)
        out.append({
            "seed": seed,
            "xi_changes_inner_256_to_512_fixed_first_512_outer": how_far(inner),
            "xi_changes_outer_512_to_1024_fixed_512_inner": how_far(outer),
            "float32_vs_float64_xi": how_far(xi32.mean(axis=1).astype(float) - xi64),
            "compensated_vs_float64_xi": how_far(xi_compensated - xi64),
            "worst_xi": {"sources": [i + 1 for i in SOURCES if worst & (1 << i)], "nats": float(xi64[worst]),
                         "paired_iid_style_se_nats": float(xi[worst].std(ddof=1) / np.sqrt(len(xi[worst]))),
                         "inner_change_nats": float(inner[worst]), "outer_change_nats": float(outer[worst]),
                         "joint_ei_nats": float(ei[worst].mean())},
            "root": compare_root(np.asarray(precise_ei)),
        })
    return out


def marginal_variants(teacher, outer, inner, mean, noise, key, check):
    n, m = inner.shape[:2]
    means = teacher.response(complete_points(outer, inner, key)).reshape(n, m)
    centers = (means - mean[:, None]) / teacher.sigma

    def log_marginal(z):
        terms = -0.5 * np.square(centers - z)
        return (logsumexp(terms[:, :m//2], axis=1) - math.log(m//2),
                logsumexp(terms, axis=1) - math.log(m))

    sampled = log_marginal(noise[:, None])

    def integrated(order):
        atoms, weights = hermgauss(order)
        return sum(weight / np.sqrt(np.pi) * np.stack(log_marginal(np.sqrt(2) * z))
                   for z, weight in zip(atoms, weights))

    quadrature = integrated(12)
    check_error = float(np.max(np.abs(integrated(24).mean(axis=1) - quadrature.mean(axis=1)))) if check else None
    return np.vstack((sampled, quadrature)).mean(axis=1), check_error


def fresh_seed(task):
    root, metadata, seed = task
    torch.set_num_threads(1)
    teacher = FrozenTeacher(root, metadata)
    box = UniformBox(np.column_stack((metadata["low"], metadata["high"])))
    outer = sobol(box, 1024, seed * 3)
    flat = sobol(box, 1024 * 1024, seed * 3 + 1)
    inner = flat.reshape(2, 1024, 512, N).transpose(1, 0, 2, 3).reshape(1024, 1024, N)
    mean = teacher.response(outer)
    noise = np.random.default_rng(seed * 3 + 2).standard_normal(len(outer))
    estimates, errors = {}, []
    for key in MASKS:
        estimates[key], error = marginal_variants(teacher, outer, inner, mean, noise, key, seed == FRESH[0])
        if error is not None:
            errors.append(error)
    xi = {}
    for key in TARGETS:
        ei = estimates[key] - estimates[()]
        singletons = sum(estimates[(i,)] - estimates[()] for i in key)
        xi[group_name(key)] = (ei - singletons).tolist()
    return {"seed": seed, "xi_nats": xi, "quadrature_12_vs_24_max_mean_log_density_difference": max(errors, default=None)}


def group_name(key):
    return ",".join(str(i + 1) for i in key)


def axes_for(keep):
    return tuple(i for i in SOURCES if i not in keep)


def product_quadrature(teacher, metadata, order):
    """One coherent joint law on a product prior, both input and response integrated with positive weights."""
    atoms, weights = leggauss(order)
    lows, highs = np.array(metadata["low"]), np.array(metadata["high"])
    mapped = (lows[:, None] + highs[:, None]) / 2 + (highs[:, None] - lows[:, None]) * atoms / 2
    indices = np.unravel_index(np.arange(order**N), (order,) * N)
    means = teacher.response(np.column_stack([mapped[i, row] for i, row in enumerate(indices)]))
    weight = np.prod([weights[row] / 2 for row in indices], axis=0)
    sd = teacher.sigma
    y_grid = np.linspace(means.min() - 9*sd, means.max() + 9*sd, 513)
    size = len(SUPERSET)
    values = {group_name(key): [] for key in TARGETS}
    densities = []
    for y in y_grid:
        joint = (weight * np.exp(-0.5 * np.square((y - means) / sd)) / (sd * np.sqrt(2 * np.pi))).reshape((order,)*N)
        joint_reduced = joint.sum(axis=axes_for(SUPERSET))
        mass = joint_reduced.sum()
        post = joint_reduced / mass
        singles = {i: post.sum(axis=tuple(j for j in range(size) if SUPERSET[j] != i)) for i in SUPERSET}
        for key in TARGETS:
            p = post.sum(axis=tuple(j for j in range(size) if SUPERSET[j] not in key))
            conditional_total_correlation = float(xlogy(p, p).sum() - sum(xlogy(singles[i], singles[i]).sum() for i in key))
            values[group_name(key)].append(mass * conditional_total_correlation)
        densities.append(mass)
    integrated = {name: float(simpson(data, x=y_grid)) for name, data in values.items()}
    total_mass = float(simpson(densities, x=y_grid))
    np.testing.assert_allclose(total_mass, 1, rtol=0, atol=1e-9)
    return {"order": order, "input_states": len(means), "response_points": len(y_grid),
            "integrated_probability_mass": total_mass, "xi_nats": integrated}


def teacher_precision(teacher, metadata):
    inputs = sobol(UniformBox(np.column_stack((metadata["low"], metadata["high"]))), 8192, 19011)
    x = torch.from_numpy((inputs - teacher.mean) / teacher.std)
    with torch.inference_mode():
        full = copy.deepcopy(teacher.model).double()(x).flatten().numpy() * teacher.target_std + teacher.target_mean
    standard = teacher.response(inputs)
    return {"responses": len(inputs), "float32_vs_float64_max_abs_native": float(abs(full - standard).max()),
            "float32_vs_float64_rmse_native": float(np.sqrt(np.mean(np.square(full - standard))))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output already exists.")
    started = perf_counter()
    torch.set_num_threads(1)
    recorded = get_metadata(args.cache)
    info = recorded["metadata"]
    teacher = FrozenTeacher(args.cache, info)
    archive = archive_audit(args.archive)
    precision = teacher_precision(teacher, info)
    print("Archived grid, search and precision checks complete.", flush=True)
    with ProcessPoolExecutor(max_workers=3, mp_context=get_context("spawn")) as pool:
        diagnostics = list(pool.map(fresh_seed, [(args.cache, info, seed) for seed in FRESH]))
    print("Paired fresh integral estimates complete.", flush=True)
    product = [product_quadrature(teacher, info, order) for order in (3, 4, 5)]
    print("Coherent product integration complete.", flush=True)
    methods = ("sampled_y_inner512", "sampled_y_inner1024", "integrated_y_inner512", "integrated_y_inner1024")
    comparison = {}
    for key in TARGETS:
        label = group_name(key)
        values = np.asarray([run["xi_nats"][label] for run in diagnostics])
        comparison[label] = {name: {
            "mean_nats": float(values[:, i].mean()), "replicate_sd_nats": float(values[:, i].std(ddof=1)),
            "replicate_range_nats": [float(values[:, i].min()), float(values[:, i].max())],
            "violations_below_minus_0_001": int(np.count_nonzero(values[:, i] < -0.001)),
        } for i, name in enumerate(methods)}
    dump_json(args.output, {
        "archive": archive, "precision": precision, "fresh": diagnostics, "fresh_methods": methods,
        "comparison": comparison, "coherent_product_quadrature": product,
        "wall_seconds": perf_counter() - started, "temporary_diagnostic_only": True,
    })
    print(json.dumps({"comparison": comparison, "product": product}, indent=2), flush=True)


if __name__ == "__main__":
    main()
