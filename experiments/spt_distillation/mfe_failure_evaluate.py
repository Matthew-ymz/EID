"""Freeze the registered protocol and score a fresh, independently generated MFE test split."""

from __future__ import annotations

import argparse
import json
import math
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from mfe_benchmark import accepted, prediction_pairs, trajectory
from mfe_direct_ei import dump_json
from mfe_distill import INIT_SEEDS, sha256
from mfe_failure_diagnosis import A4, FAMILIES, make_model, predict, read
from mfe_frozen_teacher import FrozenTeacher

TRAJECTORY_SEED = 4000
TEACHER_SEED = 84001
BOOTSTRAP_SEED = 570322
REPLICATES = 20_000
TEST_TRACKS = 64
CHECK_INPUTS = 4096


def comparisons(ordinary):
    assert ordinary in A4
    return {
        "primary": [("A4-N", "A4-T"), ("A4-Q", "A4-T"), ("A4-Q+", "A4-T"),
                    ("S-skip", "R-skip"), ("S-skip", "S-plain"), ("S-skip", ordinary)],
        "secondary": [("R-skip", "R-plain"), ("S-plain", "R-plain"), ("S-skip", "A4-Q")],
    }


def freeze(output, source):
    locked_path = output / "locked.json"
    lock = read(locked_path)
    formal = read(output / "formal.json")
    probe_path = output / "probes.json"
    probes = read(probe_path)
    if (sha256(Path(__file__)) != lock["evaluation_code_sha256"]
            or sha256(locked_path) != formal["locked_sha256"]):
        raise ValueError("Evaluation code, formal models and locked settings disagree.")
    expected = set(product(range(5), INIT_SEEDS, FAMILIES))
    actual = {(r["group"], r["seed"], r["family"]) for r in formal["fits"]}
    if expected != actual or len(formal["fits"]) != 120:
        raise ValueError("The formal model bank is incomplete.")
    for r in formal["fits"]:
        if r["step"] != lock["steps"] or r["phase"] != "formal" or r["update_count"] != lock["steps"]:
            raise ValueError("Unexpected formal fit budget or stage.")
        if any(r[key] != lock["selected"][r["family"]][key] for key in ("lr", "schedule", "decay")):
            raise ValueError("A formal fit differs from the selected hyperparameters.")
    for r in (*formal["fits"], *probes["fits"]):
        if sha256(output / r["file"]) != r["sha256"]:
            raise ValueError(f"Checkpoint changed after the fit: {r['file']}")
    protocol = {
        "formal_sha256": sha256(output / "formal.json"), "probes_sha256": sha256(probe_path),
        "lock_sha256": sha256(locked_path), "comparison_code_sha256": sha256(Path(__file__)),
        "data_code_sha256": sha256(Path(__file__).with_name("mfe_benchmark.py")),
        "source_prepared_sha256": sha256(source / "run/prepared.json"),
        "source_trajectory_manifest_sha256": sha256(source / "cache/trajectories/manifest.json"),
        "trajectory_seed": TRAJECTORY_SEED, "teacher_seed": TEACHER_SEED, "bootstrap_seed": BOOTSTRAP_SEED,
        "test_tracks": TEST_TRACKS, "teacher_inputs": CHECK_INPUTS, "bootstrap_replicates": REPLICATES,
        "comparisons": comparisons(lock["ordinary_control"]), "choice": "best_validation",
    }
    path = output / "frozen_test_protocol.json"
    encoded = json.loads(json.dumps(protocol))
    if path.exists() and read(path) != encoded:
        raise ValueError("The frozen test protocol would change.")
    dump_json(path, encoded)
    return formal, probes, encoded


def simulate(perturbation):
    started = perf_counter()
    states = trajectory(perturbation)
    return states, accepted(states), perf_counter() - started


def new_samples(source, output, teacher, workers):
    checkpoint = output / "test_manifest.json"
    trajectories_file, checks_file = output / "new_test.npz", output / "new_teacher.npz"
    protocol_hash = sha256(output / "frozen_test_protocol.json")
    if checkpoint.exists():
        saved = read(checkpoint)
        if (saved["protocol_sha256"] != protocol_hash
                or saved["trajectories_sha256"] != sha256(trajectories_file)
                or saved["checks_sha256"] != sha256(checks_file)):
            raise ValueError("The sealed samples no longer match their manifest.")
        return trajectories_file, checks_file, saved
    started = perf_counter()
    previous = read(source / "cache/trajectories/manifest.json")
    prior_initials = {row["a4_at_zero"] for split in previous["splits"].values() for row in split["attempts"]}
    rng = np.random.default_rng(TRAJECTORY_SEED)
    width = min(8, workers)
    ledger, kept = [], []
    with ProcessPoolExecutor(max_workers=width) as pool:
        while len(kept) < TEST_TRACKS:
            values = rng.uniform(0, 0.1, size=width)
            if any(float(x) in prior_initials for x in values) or len(set(values)) != len(values):
                raise ValueError("A fresh trajectory repeated a previous initial condition.")
            prior_initials.update(values)
            for value, (states, passed, seconds) in zip(values, pool.map(simulate, values)):
                included = passed and len(kept) < TEST_TRACKS
                ledger.append({"a4_at_zero": float(value), "accepted": passed, "included": included,
                               "seconds": seconds})
                if included:
                    kept.append(states)
    np.savez_compressed(trajectories_file, states=np.stack(kept))
    metadata = read(source / "run/prepared.json")["metadata"]
    rng = np.random.default_rng(TEACHER_SEED)
    inputs = rng.uniform(np.array(metadata["low"]), np.array(metadata["high"]), (CHECK_INPUTS, 9))
    x = teacher.standardize(inputs)
    prediction = teacher.standardized_response(x)
    np.savez_compressed(checks_file, native=inputs, x=x, standardized_teacher=prediction)
    saved = {
        "protocol_sha256": protocol_hash, "trajectories_sha256": sha256(trajectories_file),
        "checks_sha256": sha256(checks_file), "included": len(kept), "attempts": ledger, "seconds": perf_counter() - started,
        "old_split_candidates_checked": sum(len(split["attempts"]) for split in previous["splits"].values()),
        "teacher_checks": len(inputs), "test_pairs_per_trajectory": 796,
    }
    dump_json(checkpoint, saved)
    print(f"Sealed {len(kept)} fresh natural test trajectories and {len(inputs)} teacher inputs.", flush=True)
    return trajectories_file, checks_file, saved


def score(source, output, formal, probes, workers):
    started = perf_counter()
    torch.set_num_threads(1)
    prepared = read(source / "run/prepared.json")
    teacher = FrozenTeacher(source / "cache", prepared["metadata"])
    path, path_check, manifest = new_samples(source, output, teacher, workers)
    with np.load(path) as test, np.load(path_check) as qcheck:
        states = test["states"]
        if states.shape != (64, 4000, 9) or any(not accepted(track) for track in states):
            raise ValueError("New test split does not match the trajectory protocol.")
        x, y = prediction_pairs(states, 20)
        yt = (y - teacher.target_mean) / teacher.target_std
        xt = torch.from_numpy(teacher.standardize(x.reshape(-1, 9)))
        qx = torch.from_numpy(qcheck["x"])
        qy = qcheck["standardized_teacher"]
    scores = {key: np.full((5, 3, TEST_TRACKS), np.nan) for key in FAMILIES}
    teacher_check = {key: np.full((5, 3), np.nan) for key in FAMILIES}

    def risk(values):
        return np.square(np.asarray(values).reshape(yt.shape) - yt).mean(axis=1)

    for row in formal["fits"]:
        name, i, j = row["family"], row["group"], INIT_SEEDS.index(row["seed"])
        model = make_model(name, prepared["tree_architectures"]).eval()
        state = torch.load(output / row["file"], weights_only=True, map_location="cpu")
        if state["step"] != row["step"] or state["best_val"]["step"] != row["best_val"]["step"]:
            raise ValueError(f"Checkpoint step differs from the formal index: {row['file']}")
        model.load_state_dict(state["best_val"]["weights"])
        scores[name][i, j] = risk(predict(model, xt))
        teacher_check[name][i, j] = float(np.sqrt(np.square(predict(model, qx).numpy() - qy).mean()))
    probe_summary = []
    for row in probes["fits"]:
        model = make_model(row["family"], prepared["tree_architectures"]).eval()
        state = torch.load(output / row["file"], weights_only=True, map_location="cpu")
        record = {key: row[key] for key in ("family", "probe", "seed")}
        objective = row["probe"]
        record.update(last_train_nrmse=math.sqrt(row["diagnostics"][str(row["step"])][objective]),
                      best_train_nrmse=math.sqrt(row["best_train"]["diagnostics"][objective]))
        for key, weights in (("last", state["weights"]), ("best_train", state["best_train"]["weights"])):
            model.load_state_dict(weights)
            record[f"{key}_new_teacher_nrmse"] = float(np.sqrt(np.square(predict(model, qx).numpy() - qy).mean()))
        probe_summary.append(record)
    fixed = {
        "frozen_teacher": risk(teacher.standardized_response(xt.numpy())),
        "persistence": risk((x[..., 0] - teacher.target_mean) / teacher.target_std),
        "training_mean": risk(np.zeros_like(yt)),
    }
    if any(not np.isfinite(array).all() for array in (*scores.values(), *fixed.values(), *teacher_check.values())):
        raise ValueError("Formal test predictions are incomplete or non-finite.")
    np.savez_compressed(output / "trajectory_mse.npz", **scores, **fixed)
    np.savez_compressed(output / "fresh_teacher_error.npz", **teacher_check)
    return scores, fixed, teacher_check, probe_summary, manifest, perf_counter() - started


def paired_bootstrap(scores, cases, replicates=REPLICATES):
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    group_draws = rng.integers(5, size=(replicates, 5))
    track_draws = rng.integers(TEST_TRACKS, size=(replicates, TEST_TRACKS))
    group_counts = np.zeros((replicates, 5))
    track_counts = np.zeros((replicates, TEST_TRACKS))
    np.add.at(group_counts, (np.arange(replicates)[:, None], group_draws), 1 / 5)
    np.add.at(track_counts, (np.arange(replicates)[:, None], track_draws), 1 / TEST_TRACKS)
    fits = {key: np.sqrt(np.mean(v, axis=-1)) for key, v in scores.items()}
    boots = {}
    for key, values in scores.items():
        conditional = np.sqrt(track_counts @ values.reshape(15, TEST_TRACKS).T).reshape(replicates, 5, 3)
        boots[key] = (conditional.mean(axis=-1) * group_counts).sum(axis=-1)
    pairs = {"primary": [], "secondary": []}
    raw = {}
    for category, items in cases.items():
        for i, (method, control) in enumerate(items, 1):
            code = f"{category}_{i}"
            alpha = 0.025 / len(items) if category == "primary" else 0.025
            row, draws = assess_pair(fits[method], fits[control], boots[method], boots[control], alpha)
            pairs[category].append({"method": method, "control": control, **row})
            raw.update({f"{code}_{key}": values for key, values in draws.items()})
    interaction = (boots["S-skip"] - boots["S-plain"]) * -1 - (boots["R-skip"] - boots["R-plain"]) * -1
    pairs["interaction"] = {
        "description": "SPT skip gain minus R3 skip gain",
        "gain_difference": float((fits["S-plain"] - fits["S-skip"] - fits["R-plain"] + fits["R-skip"]).mean()),
        "interval_95": interval(interaction, 0.025),
    }
    raw["interaction"] = interaction
    return pairs, raw


def interval(draws, tail):
    return np.quantile(draws, (tail, 1 - tail)).tolist()


def assess_pair(e_method, e_control, b_method, b_control, alpha):
    delta = e_control - e_method
    observed, control = float(delta.mean()), float(e_control.mean())
    threshold = max(0.020, 0.10 * control)
    boot_gain, boot_threshold = b_control - b_method, np.maximum(0.020, 0.10 * b_control)
    margin, reverse = boot_gain - boot_threshold, boot_gain + boot_threshold
    adjusted = interval(boot_gain, alpha)
    adjusted_margin, adjusted_reverse = interval(margin, alpha), interval(reverse, alpha)
    groups, seeds = delta.mean(1), delta.mean(0)
    better = observed >= threshold and adjusted[0] > 0 and (groups > 0).sum() >= 4 and (seeds > 0).sum() >= 2
    worse = observed <= -threshold and adjusted[1] < 0 and (groups < 0).sum() >= 4 and (seeds < 0).sum() >= 2
    exclude = adjusted_margin[1] < 0
    equivalent = exclude and adjusted_reverse[0] > 0
    status = "inconclusive"
    if better:
        status = "meaningful_gain"
    elif worse:
        status = "meaningfully_worse"
    elif equivalent:
        status = "equivalent_at_threshold"
    elif exclude:
        status = "meaningful_gain_excluded"
    elif abs(observed) < threshold:
        status = "small_change_gain_not_excluded"
    return {
        "control_nrmse": control, "gain": observed, "relative_gain": observed / control, "threshold": threshold,
        "paired_95": interval(boot_gain, 0.025), "decision_interval": adjusted,
        "gain_minus_threshold_interval": adjusted_margin, "gain_plus_threshold_interval": adjusted_reverse,
        "gain_at_threshold_excluded": exclude, "equivalent_at_threshold": equivalent,
        "gain_at_threshold_supported": adjusted_margin[0] > 0,
        "training_group_gains": groups.tolist(), "initialization_gains": seeds.tolist(), "status": status,
    }, {"gain": boot_gain, "gain_minus_threshold": margin, "gain_plus_threshold": reverse,
        "bootstrap_control": b_control}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args()
    formal, probes, protocol = freeze(args.output, args.source)
    print("All fitted weights and the comparison code are locked. Generating fresh test data.", flush=True)
    scores, fixed, q, probe_summary, manifest, seconds = score(
        args.source, args.output, formal, probes, args.workers,
    )
    comparisons, draws = paired_bootstrap(scores, protocol["comparisons"])
    np.savez_compressed(args.output / "paired_bootstrap.npz", **draws)
    result = {
        "test_manifest_sha256": sha256(args.output / "test_manifest.json"), "test_tracks": manifest["included"],
        "n_formal_fits": len(formal["fits"]), "n_probes": len(probe_summary),
        "students_nrmse": {key: float(np.sqrt(err.mean(axis=-1)).mean()) for key, err in scores.items()},
        "fixed_nrmse": {key: float(np.sqrt(err.mean())) for key, err in fixed.items()},
        "fresh_teacher_nrmse": {key: float(err.mean()) for key, err in q.items()},
        "comparisons": comparisons, "probe_summary": probe_summary, "score_and_generation_seconds": seconds,
    }
    dump_json(args.output / "test_results.json", result)
    print(json.dumps({"students_nrmse": result["students_nrmse"],
                      "primary_conclusions": [row["status"] for row in comparisons["primary"]]}), flush=True)


if __name__ == "__main__":
    main()
