"""Generate and audit trajectories for the nine-mode MFE benchmark."""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from itertools import repeat
from math import pi, sqrt
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.integrate import solve_ivp

from eid import UniformBox

UPSTREAM = "f27ff0481b3a25da49ebca76d499f54bf1ce2f60"
RE = 400
WARMUP = 100
POINTS = 4000
RTOL = 1e-9
ATOL = 1e-11
TIMES = np.arange(WARMUP + POINTS)
LAMINAR_DISTANCE = 0.01
SPLITS = {"train": (1000, 64), "validation": (2000, 16), "test": (3000, 32)}
INITIAL = np.array([1.0, 0.07066, -0.07076, 0, 0, 0, 0, 0, 0])

# Coefficients of the published implementation at Lx=4*pi and Lz=2*pi.
ALPHA = 0.5
BETA = pi / 2
GAMMA = 1.0
K_XZ = sqrt(ALPHA**2 + GAMMA**2)
K_YZ = sqrt(BETA**2 + GAMMA**2)
K_XYZ = sqrt(ALPHA**2 + BETA**2 + GAMMA**2)
SQRT6 = sqrt(6.0)
COUPLE_23 = sqrt(1.5) * BETA * GAMMA / K_YZ
COUPLE_68 = sqrt(1.5) * BETA * GAMMA / K_XYZ
COUPLE_ABC = ALPHA * BETA * GAMMA / (SQRT6 * K_XZ * K_YZ)
COUPLE_ABC_8 = ALPHA * BETA * GAMMA / (SQRT6 * K_XZ * K_XYZ)
COUPLE_STREAMWISE = ALPHA / SQRT6
COUPLE_XZ = GAMMA**2 / (SQRT6 * K_XZ)
COUPLE_XX = ALPHA**2 / (SQRT6 * K_XZ)
COUPLE_348 = (BETA**2 * (3 * ALPHA**2 + GAMMA**2) - 3 * GAMMA**2 * (ALPHA**2 + GAMMA**2)) / (
    SQRT6 * K_XZ * K_YZ * K_XYZ
)
COUPLE_438 = sqrt(1.5) * ALPHA**2 * BETA**2 / (K_XZ * K_YZ * K_XYZ)
COUPLE_834 = GAMMA**2 * (3 * ALPHA**2 - BETA**2 + 3 * GAMMA**2) / (SQRT6 * K_XZ * K_YZ * K_XYZ)
DAMPING = tuple(value / RE for value in (
    BETA**2,
    4 * BETA**2 / 3 + GAMMA**2,
    BETA**2 + GAMMA**2,
    ALPHA**2 + 4 * BETA**2 / 3,
    ALPHA**2 + BETA**2,
    ALPHA**2 + 4 * BETA**2 / 3 + GAMMA**2,
    K_XYZ**2,
    K_XYZ**2,
    9 * BETA**2,
))


def rhs(_time, state):
    """Evaluate the nine-mode vector field at Re=400."""
    a1, a2, a3, a4, a5, a6, a7, a8, a9 = state
    mean_flow = a1 + a9
    exchange = COUPLE_23 * a2 * a3 - COUPLE_68 * a6 * a8
    beta_xz = COUPLE_ABC
    v1 = DAMPING[0] * (1 - a1) + exchange
    v2 = (-DAMPING[1] * a2 + (10 / 3) * COUPLE_XZ * a4 * a6 - COUPLE_XZ * a5 * a7
          - COUPLE_ABC_8 * a5 * a8 - COUPLE_23 * mean_flow * a3)
    v3 = -DAMPING[2] * a3 + 2 * beta_xz * (a4 * a7 + a5 * a6) + COUPLE_348 * a4 * a8
    v4 = (-DAMPING[3] * a4 - COUPLE_STREAMWISE * mean_flow * a5 - (10 / 3) * COUPLE_XX * a2 * a6
          - 3 * beta_xz * a3 * a7 - COUPLE_438 * a3 * a8)
    v5 = (-DAMPING[4] * a5 + COUPLE_STREAMWISE * mean_flow * a4 + COUPLE_XX * a2 * a7
          - COUPLE_ABC_8 * a2 * a8 + 2 * beta_xz * a3 * a6)
    v6 = (-DAMPING[5] * a6 + COUPLE_STREAMWISE * mean_flow * a7 + COUPLE_68 * mean_flow * a8
          + (10 / 3) * (COUPLE_XX - COUPLE_XZ) * a2 * a4 - 4 * beta_xz * a3 * a5)
    v7 = (-DAMPING[6] * a7 - COUPLE_STREAMWISE * mean_flow * a6
          + (COUPLE_XZ - COUPLE_XX) * a2 * a5 + beta_xz * a3 * a4)
    v8 = -DAMPING[7] * a8 + 2 * COUPLE_ABC_8 * a2 * a5 + COUPLE_834 * a3 * a4
    v9 = -DAMPING[8] * a9 + exchange
    return np.array((v1, v2, v3, v4, v5, v6, v7, v8, v9))


def integrate(state, times, *, method="DOP853", rtol=RTOL, atol=ATOL):
    """Use float64, requiring a response for every requested time."""
    result = solve_ivp(rhs, (0, float(times[-1])), state, t_eval=times, method=method, rtol=rtol, atol=atol)
    if not result.success or len(result.t) != len(times) or not np.isfinite(result.y).all():
        raise RuntimeError(f"{method} did not return the complete finite MFE response: {result.message}")
    return result.y.T


def trajectory(perturbation, *, method="DOP853", rtol=RTOL, atol=ATOL):
    initial = INITIAL.copy()
    initial[3] = perturbation
    states = integrate(initial, TIMES, method=method, rtol=rtol, atol=atol)[WARMUP:]
    return states


def accepted(states):
    return bool(np.all(np.abs(states[:, 0] - 1) >= LAMINAR_DISTANCE))


def draw_trajectories(seed, count, *, limit=None):
    """Take accepted trajectories in RNG draw order and retain every attempted initial state."""
    rng = np.random.default_rng(seed)
    samples = []
    ledger = []
    while len(samples) < count and (limit is None or len(ledger) < limit):
        perturbation = rng.uniform(0, 0.1)
        started = perf_counter()
        states = trajectory(perturbation)
        keep = accepted(states)
        ledger.append({"a4_at_zero": perturbation, "accepted": keep, "seconds": perf_counter() - started})
        if keep:
            samples.append(states)
    return np.asarray(samples).reshape(-1, POINTS, 9), ledger


def save_trajectories(directory):
    """Save each frozen trajectory split separately, including the sealed test states."""
    started = perf_counter()
    directory.mkdir(parents=True, exist_ok=False)
    split_order = list(SPLITS)
    with ProcessPoolExecutor(max_workers=len(split_order)) as pool:
        futures = [pool.submit(draw_trajectories, *SPLITS[name]) for name in split_order]
        all_initial_values = []
        ledger_by_split = {}
        for name, future in zip(split_order, futures):
            states, ledger = future.result()
            if len(states) != SPLITS[name][1]:
                raise RuntimeError(f"Incomplete {name} trajectories.")
            all_initial_values.extend(entry["a4_at_zero"] for entry in ledger)
            np.savez_compressed(directory / f"{name}.npz", states=states)
            ledger_by_split[name] = {
                "seed": SPLITS[name][0], "accepted": len(states), "attempts": ledger,
            }
    if len(set(all_initial_values)) != len(all_initial_values):
        raise ValueError("A candidate initial condition was reused.")
    manifest = {
        "upstream_commit": UPSTREAM, "re": RE, "lx": 4 * pi, "lz": 2 * pi, "dt": 1,
        "method": "DOP853", "rtol": RTOL, "atol": ATOL, "warmup": WARMUP, "points": POINTS,
        "laminar_distance": LAMINAR_DISTANCE, "splits": ledger_by_split,
        "development_train_ids": list(range(8)),
        "formal_train_ids": [list(range(start, start + 8)) for start in range(8, 48, 8)],
        "seconds": perf_counter() - started,
    }
    (directory / "manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")
    return {"seconds": manifest["seconds"], "splits": {
        name: {"accepted": item["accepted"], "attempted": len(item["attempts"])}
        for name, item in ledger_by_split.items()
    }}


def prediction_pairs(trajectories, lag):
    points = np.arange(0, POINTS - lag, 5)
    return trajectories[:, points, :], trajectories[:, points + lag, 0]


def query_states(states, lag, *, workers=1):
    """Evaluate the deterministic teacher on each independent initial state."""
    if workers == 1:
        result = [query_one(state, lag) for state in states]
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            result = list(pool.map(query_one, states, repeat(lag), chunksize=32))
    return np.asarray(result)


def query_one(state, lag):
    return integrate(state, [lag])[-1, 0]


def draw_query_inputs(train_x, seed, count):
    low, high = np.quantile(train_x.reshape(-1, 9), (0.01, 0.99), axis=0)
    box = UniformBox(np.column_stack((low, high)))
    return box.sample(count, np.random.default_rng(seed)), low, high


def summarize(states):
    energy = 0.5 * np.square(states).sum(axis=-1)
    return {
        "modal_mean": states.mean(axis=(0, 1)).tolist(),
        "modal_std": states.std(axis=(0, 1)).tolist(),
        "mean_energy": float(energy.mean()),
        "energy_quantiles": np.quantile(energy, (0, 0.5, 1)).tolist(),
    }


def pilot():
    started = perf_counter()
    # These initial-state and query seeds are separate from all planned splits.
    states, ledger = draw_trajectories(941, 8, limit=12)
    if len(states) < 2:
        return {"status": "low_acceptance", "trajectory_ledger": ledger, "seconds": perf_counter() - started}
    x, y = prediction_pairs(states, 20)
    inputs, lo, hi = draw_query_inputs(x, 942, 128)
    begin_queries = perf_counter()
    response = query_states(inputs, 20)
    query_seconds = perf_counter() - begin_queries
    tighter = np.asarray([integrate(a, [20], rtol=1e-11, atol=1e-13)[-1, 0] for a in inputs[:16]])
    error = float(np.max(abs(response[:16] - tighter)))
    natural_direct = query_states(x[0, :16], 20)
    natural_error = float(np.max(abs(natural_direct - y[0, :16])))
    a4 = next(row["a4_at_zero"] for row in ledger if row["accepted"])
    initial = INITIAL.copy()
    initial[3] = a4
    t_short = np.arange(21)
    short = integrate(initial, t_short)
    short_reference = integrate(initial, t_short, method="BDF", rtol=1e-11, atol=1e-13)
    short_error = float(np.max(abs(short - short_reference)))
    long_reference = trajectory(a4, rtol=1e-11, atol=1e-13)
    np.testing.assert_array_equal(rhs(0, np.eye(9)[0]), np.zeros(9))
    if max(error, natural_error, short_error) > 1e-7:
        raise ValueError(f"MFE integration disagreement: {error=}, {natural_error=}, {short_error=}.")
    return {
        "status": "passed",
        "upstream_commit": UPSTREAM,
        "trajectory_ledger": ledger,
        "natural": summarize(states),
        "pilot_query": {
            "seed": 942, "count": len(inputs), "seconds": query_seconds, "low": lo.tolist(), "high": hi.tolist(),
            "energy_quantiles": np.quantile(0.5 * np.square(inputs).sum(axis=1), (0, 0.5, 1)).tolist(),
            "response_range": [float(response.min()), float(response.max())],
            "max_error_tightened": error, "max_error_natural_labels": natural_error,
        },
        "reference": {
            "short_bdf_max_error": short_error,
            "long_nominal": summarize(states[:1]),
            "long_tightened": summarize(long_reference[None]),
            "tightened_accepted": accepted(long_reference),
        },
        "pilot_target_std_lag20": float(y.std()),
        "seconds": perf_counter() - started,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    outputs = parser.add_mutually_exclusive_group(required=True)
    outputs.add_argument("--output", type=Path, help="Run the numerical pilot and save its JSON.")
    outputs.add_argument("--data", type=Path, help="Generate the frozen independent trajectory splits.")
    args = parser.parse_args()
    if args.data is not None:
        print(json.dumps(save_trajectories(args.data), indent=2, allow_nan=False))
        return
    if args.output.exists():
        parser.error(f"Output exists: {args.output}")
    result = pilot()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
