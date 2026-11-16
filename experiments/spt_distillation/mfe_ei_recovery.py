"""Coherent EI recovery and accelerated SPT search on a product quadrature."""

from __future__ import annotations

import argparse
import json
import math
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from importlib.metadata import version
from itertools import combinations
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import torch
from mfe_direct_ei import SYN_TOLERANCE, N, dump_json
from mfe_frozen_teacher import FROZEN_SHA256, FrozenTeacher, get_metadata, verify_teacher
from numpy.polynomial.legendre import leggauss
from scipy.integrate import simpson
from scipy.special import entr

from eid.spt import SPTConfig, build_spt_from_ei_table

SUBMODULAR_ROUNDOFF = 1e-10  # nats, stricter than the nonnegativity gate
PROBABILITY_MASS_ERROR = 1e-8
COARSE_MASS_ERROR = 1e-6
RESPONSE_GRID_TOLERANCE = 0.001  # nats, independently checked on nested output grids
RESPONSE_POINTS = 257
INPUT_BATCH = 65_536


def members(mask, n):
    return tuple(index for index in range(n) if mask & (1 << index))


def conditional_statistics(joint, log_prior):
    """Return p(y), and all posterior entropy/cross-entropy terms from one joint slice."""
    n = len(log_prior)
    full = (1 << n) - 1
    mass = float(joint.sum(dtype=np.float64))
    if not math.isfinite(mass) or mass <= 0:
        raise ValueError(f"Invalid response probability density {mass}.")
    entropy = np.zeros(full + 1)
    cross = np.zeros(n)

    def visit(probability, axes, mask, first_removed):
        entropy[mask] = entr(probability).sum(dtype=np.float64)
        if len(axes) == 1:
            index = axes[0]
            cross[index] = -(probability @ log_prior[index])
            return
        # Removing dimensions in ascending order visits every marginal once.
        for axis, index in enumerate(axes):
            if index >= first_removed:
                visit(probability.sum(axis=axis, dtype=np.float64), axes[:axis] + axes[axis+1:],
                      mask ^ (1 << index), index + 1)

    visit(joint / mass, tuple(range(n)), full, 0)
    return mass, entropy, cross


def each_mask_cross(singletons):
    n = len(singletons)
    return np.array([math.fsum(singletons[i] for i in members(mask, n)) for mask in range(1 << n)])


def information_from_trace(mass, entropy, cross, response=None, *, mass_error=PROBABILITY_MASS_ERROR):
    """Integrate posterior KL and posterior total correlation with common weights."""
    def integrate(values):
        if response is None:
            return np.sum(values, axis=0)
        return simpson(values, x=response, axis=0)
    total_mass = float(integrate(mass))
    if abs(total_mass - 1.0) > mass_error:
        raise ValueError(f"Response quadrature probability mass was {total_mass:.12g}, expected 1.")
    expected_entropy = integrate(mass[:, None] * entropy) / total_mass
    expected_cross = integrate(mass[:, None] * cross) / total_mass
    ei = each_mask_cross(expected_cross) - expected_entropy
    singleton_entropy = expected_entropy[1 << np.arange(len(expected_cross))]
    xi = each_mask_cross(singleton_entropy) - expected_entropy
    return ei, xi, total_mass


def sign_check(values):
    bad = values[values < -SYN_TOLERANCE]
    return {"minimum_nats": float(np.min(values)), "count": int(values.size),
            "below_threshold_count": int(bad.size),
            "tolerance_negative_count": int(((values >= -SYN_TOLERANCE) & (values < 0)).sum())}


def supermodularity(ei, n):
    """Certify all elementary increasing-difference inequalities, without searching any partitions."""
    masks = np.arange(len(ei))
    slacks = []
    for i, j in combinations(range(n), 2):
        pair = (1 << i) | (1 << j)
        base = masks[(masks & pair) == 0]
        slacks.append(ei[base | pair] + ei[base] - ei[base | (1 << i)] - ei[base | (1 << j)])
    slacks = np.concatenate(slacks)
    return {
        "minimum_nats": float(slacks.min()), "checks": len(slacks),
        "roundoff_tolerance_nats": SUBMODULAR_ROUNDOFF,
        "below_roundoff_count": int(np.count_nonzero(slacks < -SUBMODULAR_ROUNDOFF)),
    }


def search(ei, xi, n):
    if not np.isfinite(ei).all() or not np.isfinite(xi).all():
        raise ValueError("Non-finite EI or Xi from the joint quadrature.")
    from_difference = ei - each_mask_cross(ei[1 << np.arange(n)])
    np.testing.assert_allclose(from_difference, xi, atol=1e-12, rtol=0)
    audit_ei, audit_xi = sign_check(ei[1:]), sign_check(xi[1:])
    certificate = supermodularity(ei, n)
    for name, audit in (("EI", audit_ei), ("Xi", audit_xi)):
        if audit["below_threshold_count"]:
            raise ValueError(f"{name} violated nonnegativity: {audit}, threshold={-SYN_TOLERANCE}.")
    if certificate["below_roundoff_count"]:
        raise ValueError(f"Cannot certify the accelerated search objective: {certificate}.")
    source_order = tuple(range(n))
    # The certified EI is supermodular. The sum of the two conditional
    # entropies of a bipartition, up to a constant, is symmetric submodular.
    # EID therefore finds an exact optimum at each node using Queyranne.
    result = build_spt_from_ei_table(
        source_order, {members(mask, n): float(ei[mask]) for mask in range(1, len(ei))},
        config=SPTConfig(syn_tolerance=SYN_TOLERANCE, queyranne_min_size=2, complete_to_singletons=True),
    )
    tree = asdict(result)
    def walk(node):
        if node["children"]:
            if node["split_kind"] != "queyranne":
                raise ValueError("An internal node did not use the required accelerated search.")
            for child in node["children"]:
                walk(child)
    walk(tree["root"])
    if abs(result.closure_error) > SYN_TOLERANCE:
        raise ValueError(f"SPT did not close: {result.closure_error:.12g} nats.")
    return {"ei": audit_ei, "xi": audit_xi, "supermodularity": certificate, "search": "queyranne",
            "syn_tolerance_nats": SYN_TOLERANCE, "max_xi_identity_error_nats": float(abs(from_difference-xi).max()),
            "tree": tree}


def recovery_controls():
    n = 4
    states = np.indices((2,) * n).reshape(n, -1).T
    prior = np.full((2,) * n, 1 / 16)
    log_prior = [np.log([0.5, 0.5])] * n
    channel = {
        "zero_synergy": 0.1 + 0.8 * states[:, 0],
        "known_group": 0.1 + 0.8 * ((states[:, 0] ^ states[:, 1]) & (states[:, 2] ^ states[:, 3])),
    }
    def binary_entropy(probability):
        return entr(probability) + entr(1 - probability)

    result = {}
    for name, p_y1 in channel.items():
        trace = [conditional_statistics(prior * likelihood.reshape(prior.shape), log_prior)
                 for likelihood in (1 - p_y1, p_y1)]
        ei, xi, _ = information_from_trace(*[np.asarray(values) for values in zip(*trace)])
        audit = search(ei, xi, n)
        root = audit["tree"]["root"]
        if name == "zero_synergy":
            np.testing.assert_allclose(xi, 0, rtol=0, atol=1e-12)
        else:
            marginal = binary_entropy(p_y1.mean())
            known = float(marginal - binary_entropy(0.1))
            expected_child = float(marginal - (binary_entropy(0.1) + binary_entropy(0.5)) / 2)
            np.testing.assert_allclose([xi[-1], xi[3], xi[12], root["syn_value"]],
                                       [known, expected_child, expected_child, known - 2*expected_child],
                                       rtol=0, atol=1e-12)
            if tuple(child["sources"] for child in root["children"]) != ((0, 1), (2, 3)):
                raise ValueError("Queyranne failed to recover the planted root split.")
        result[name] = {"ei_nats": ei.tolist(), "xi_nats": xi.tolist(), **audit}
    return result


def prepare_inputs(teacher, metadata, order, work_dir):
    roots, weights = leggauss(order)
    weights /= 2
    lower, upper = np.asarray(metadata["low"]), np.asarray(metadata["high"])
    nodes = (lower[:, None] + upper[:, None]) / 2 + (upper[:, None] - lower[:, None]) * roots / 2
    shape = (order,) * N
    count = order**N
    means_path = work_dir / "means.npy"
    weights_path = work_dir / "weights.npy"
    means = np.lib.format.open_memmap(means_path, mode="w+", dtype=np.float64, shape=(count,))
    prior = np.lib.format.open_memmap(weights_path, mode="w+", dtype=np.float64, shape=(count,))
    for offset in range(0, count, INPUT_BATCH):
        stop = min(count, offset + INPUT_BATCH)
        coordinates = np.unravel_index(np.arange(offset, stop), shape)
        states = np.column_stack([nodes[i, index] for i, index in enumerate(coordinates)])
        means[offset:stop] = teacher.response(states)
        prior[offset:stop] = np.prod([weights[index] for index in coordinates], axis=0)
    means.flush()
    prior.flush()
    np.testing.assert_allclose(prior.sum(), 1, rtol=0, atol=5e-14)
    low = float(means.min()) - 9 * teacher.sigma
    high = float(means.max()) + 9 * teacher.sigma
    return means_path, weights_path, np.log(weights), low, high


def initialize(mean_file, prior_file, order, log_weights, sigma):
    global MEANS, PRIOR, SHAPE, LOG_WEIGHTS, SIGMA
    MEANS = np.load(mean_file, mmap_mode="r")
    PRIOR = np.load(prior_file, mmap_mode="r")
    SHAPE = (order,) * N
    LOG_WEIGHTS = [log_weights] * N
    SIGMA = sigma


def integrate_slice(y):
    started = perf_counter()
    joint = (y - MEANS) / SIGMA
    np.square(joint, out=joint)
    joint *= -0.5
    np.exp(joint, out=joint)
    joint *= PRIOR
    joint /= SIGMA * math.sqrt(2 * math.pi)
    trace = conditional_statistics(joint.reshape(SHAPE), LOG_WEIGHTS)
    return (*trace, perf_counter() - started)


def teacher_grid(teacher, metadata, order, workers, output):
    started = perf_counter()
    output.mkdir(parents=True, exist_ok=False)
    with TemporaryDirectory(prefix="mfe-input-grid-") as directory:
        mean_path, weight_path, log_weights, low, high = prepare_inputs(teacher, metadata, order, Path(directory))
        setup_seconds = perf_counter() - started
        y = np.linspace(low, high, RESPONSE_POINTS)
        with ProcessPoolExecutor(
            max_workers=workers, mp_context=get_context("spawn"), initializer=initialize,
            initargs=(mean_path, weight_path, order, log_weights, teacher.sigma),
        ) as pool:
            trace = list(pool.map(integrate_slice, y, chunksize=2))
    mass, entropy, cross, times = [np.asarray(value) for value in zip(*trace)]
    ei, xi, total = information_from_trace(mass, entropy, cross, y)
    ei_coarse, xi_coarse, coarse_mass = information_from_trace(
        mass[::2], entropy[::2], cross[::2], y[::2], mass_error=COARSE_MASS_ERROR,
    )
    response = {
        "fine_points": len(y), "coarse_points": len(y[::2]), "response_range": [low, high],
        "fine_probability_mass": total, "coarse_probability_mass": coarse_mass,
        "max_ei_difference_nats": float(abs(ei-ei_coarse).max()),
        "max_xi_difference_nats": float(abs(xi-xi_coarse).max()),
    }
    np.savez_compressed(output / "response_trace.npz", response=y, mass=mass, entropy=entropy, cross=cross)
    dump_json(output / "ei_table.json", [
        {"sources": members(mask, N), "ei_nats": float(ei[mask]), "xi_nats": float(xi[mask])}
        for mask in range(1, len(ei))
    ])
    if max(response["max_ei_difference_nats"], response["max_xi_difference_nats"]) > RESPONSE_GRID_TOLERANCE:
        raise ValueError(f"Response grid did not pass accuracy check: {response}.")
    audit = search(ei, xi, N)
    result = {
        "order": order, "teacher_sha256": FROZEN_SHA256, "teacher_evaluations": order**N,
        "response": response, "input_setup_seconds": setup_seconds, "slice_worker_seconds": float(times.sum()),
        "wall_seconds": perf_counter() - started, **audit,
    }
    dump_json(output / "audit.json", result)
    print(json.dumps({key: value for key, value in result.items() if key != "tree"}, indent=2), flush=True)
    return result


def clades(tree):
    result = set()
    for node in tree["children"]:
        if node["children"]:
            result.add(tuple(node["sources"]))
            result.update(clades(node))
    return result


def grid_stability(rows):
    roots = [row["tree"]["root"] for row in rows]
    pairs = [sorted(tuple(child["sources"]) for child in root["children"]) for root in roots]
    sets = [clades(root) for root in roots]
    distances = [
        {"orders": [rows[i]["order"], rows[j]["order"]],
         "internal_clade_jaccard": len(sets[i] & sets[j]) / len(sets[i] | sets[j])}
        for i, j in combinations(range(len(sets)), 2)
    ]
    mean = float(np.mean([row["internal_clade_jaccard"] for row in distances]))
    return {
        "orders": [row["order"] for row in rows], "root_splits": pairs, "pairs": distances,
        "mean_jaccard": mean, "two_finest_roots_match": pairs[-1] == pairs[-2],
        "passed": len(rows) >= 3 and mean >= 0.70 and pairs[-1] == pairs[-2],
    }


def publish_recovered_tree(output, rows):
    outcome = grid_stability(rows)
    dump_json(output / "grid_stability.json", outcome)
    if outcome["passed"]:
        finest = rows[-1]
        accepted = {
            "status": "accepted_for_frozen_teacher_structure",
            "teacher_sha256": FROZEN_SHA256, "primary_input_order": finest["order"],
            "response_quadrature_points": RESPONSE_POINTS, "units": "nats", "source_indexing": "zero-based",
            "search": "queyranne", "queyranne_min_size": 2,
            "syn_tolerance_nats": SYN_TOLERANCE, "scope": "discretized common intervention on frozen teacher",
            "stability": outcome, "tree": finest["tree"],
        }
        dump_json(output / "accepted_spt.json", accepted)
    return outcome


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--orders", nargs="+", type=int, default=[4, 5, 6])
    parser.add_argument("--workers", type=int, default=6, choices=range(1, 9))
    args = parser.parse_args()
    if version("eid-toolbox") != "0.3.0" or args.orders != sorted(set(args.orders)) or min(args.orders) < 2:
        parser.error("Use EID 0.3.0 and increasing, unique product quadrature orders.")
    torch.set_num_threads(1)
    recorded = get_metadata(args.cache)
    info = recorded["metadata"]
    teacher = FrozenTeacher(args.cache, info)
    args.output.mkdir(parents=True, exist_ok=True)
    dump_json(args.output / "teacher_verification.json", verify_teacher(args.cache, recorded))
    dump_json(args.output / "recovery_controls.json", recovery_controls())
    print("Zero synergy and planted SPT recovery checks passed.", flush=True)
    rows = [
        teacher_grid(teacher, info, order, args.workers, args.output / f"grid-{order}")
        for order in args.orders
    ]
    if len(rows) >= 2:
        outcome = publish_recovered_tree(args.output, rows)
        print(json.dumps(outcome, indent=2), flush=True)


if __name__ == "__main__":
    main()
