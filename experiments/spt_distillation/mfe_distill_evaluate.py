"""Score the frozen student experiment only after all registered fits exist."""

from __future__ import annotations

import argparse
import json
import resource
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from mfe_benchmark import prediction_pairs
from mfe_development import RIDGE_PENALTIES, quadratic_features
from mfe_direct_ei import dump_json
from mfe_distill import FAMILIES, INIT_SEEDS, configs, sha256, student
from mfe_frozen_teacher import FrozenTeacher

BOOTSTRAP_SEED = 570321
BOOTSTRAP_COUNT = 2000


def ridge_system(data, ids):
    x = quadratic_features(data["train_x"][ids].reshape(-1, 9))
    q = quadratic_features(data["regular_x"])
    truth = data["train_y"][ids].ravel()
    teacher = data["train_teacher"][ids].ravel()
    # Normal equations for the same three weighted MSE terms used by the students.
    gram = 0.75 * (x.T @ x / len(x)) + 0.25 * (q.T @ q / len(q))
    rhs = x.T @ (0.50 * truth + 0.25 * teacher) / len(x) + 0.25 * (q.T @ data["regular_y"]) / len(q)
    return gram.astype(float), rhs.astype(float)


def ridge_weights(gram, rhs, penalty):
    reg = np.eye(len(rhs))
    reg[0, 0] = 0
    return np.linalg.solve(gram + penalty * reg, rhs)


def ridge_select(data, ids):
    validation = quadratic_features(data["validation_x"].reshape(-1, 9))
    gram, rhs = ridge_system(data, ids)
    options = [{
        "penalty": penalty,
        "validation_nrmse": float(np.sqrt(np.square(
            validation @ ridge_weights(gram, rhs, penalty) - data["validation_y"].ravel(),
        ).mean())),
    } for penalty in RIDGE_PENALTIES]
    selected = min(options, key=lambda row: row["validation_nrmse"])
    return {"selected": selected, "candidates": options}


def confirmed_inputs(cache, run):
    prepared = json.loads((run / "prepared.json").read_text())
    lock_file = run / "locked_comparison.json"
    lock = json.loads(lock_file.read_text())
    formal = json.loads((run / "formal_summary.json").read_text())
    if lock["prepared_sha256"] != sha256(run / "prepared.json") or formal["locked_sha256"] != sha256(lock_file):
        raise ValueError("The locked experiment no longer matches the prepared data or the formal runs.")
    matches = prepared["input_hashes"]
    for label, path in (
        ("trajectory_manifest_sha256", cache / "trajectories" / "manifest.json"),
        ("train_trajectories_sha256", cache / "trajectories" / "train.npz"),
        ("validation_trajectories_sha256", cache / "trajectories" / "validation.npz"),
    ):
        if matches[label] != sha256(path):
            raise ValueError(f"Provenance mismatch in {path}.")
    tasks = configs("formal", lock["settings"])
    if formal["steps"] != lock["steps"] or len(formal["fits"]) != len(tasks):
        raise ValueError("The registered student fits have not all finished.")
    for row, wanted in zip(formal["fits"], tasks):
        if {key: row[key] for key in wanted} != wanted:
            raise ValueError("Unexpected model configuration during evaluation.")
        state = torch.load(run / row["checkpoint"], weights_only=True, map_location="cpu")
        if (state["step"] != lock["steps"] or state["config"] != wanted
                or state["best"]["step"] != row["best_step"]
                or state["best"]["nrmse"] != row["best_validation_nrmse"]):
            raise ValueError(f"Unfinished or inconsistent formal checkpoint: {row['checkpoint']}.")
    return prepared, lock, formal


def inference(model, x):
    with torch.inference_mode():
        return torch.cat([model(part).double() for part in x.split(2048)]).numpy()


def fit_scores(cache, run, prepared, formal, data, ridge):
    # This is the first read of the protected test arrays, after the method and
    # ridge penalty are frozen and all formal checkpoints have been verified.
    with np.load(cache / "trajectories" / "test.npz") as source:
        if source["states"].shape != (32, 4000, 9):
            raise ValueError("The test split does not match the registered 32 trajectories.")
        x, truth = prediction_pairs(source["states"], 20)
    teacher = FrozenTeacher(cache, prepared["metadata"])
    inputs = teacher.standardize(x)
    x_t = torch.from_numpy(inputs.reshape(-1, 9))
    y = (truth - teacher.target_mean) / teacher.target_std

    def excess_mse(prediction):
        return np.square(np.asarray(prediction).reshape(y.shape) - y).mean(axis=1)

    scores = {name: np.full((5, 3, len(y)), np.nan) for name in (*FAMILIES, "Ridge")}
    inference_seconds = {name: [] for name in scores}
    for row in formal["fits"]:
        group, seed, family = row["group"], row["seed"], row["family"]
        model = student(family, prepared["tree_architectures"])
        state = torch.load(run / row["checkpoint"], weights_only=True, map_location="cpu")
        model.load_state_dict(state["best"]["weights"])
        model.eval()
        started = perf_counter()
        prediction = inference(model, x_t)
        inference_seconds[family].append(perf_counter() - started)
        scores[family][group, INIT_SEEDS.index(seed)] = excess_mse(prediction)
    design = quadratic_features(inputs.reshape(-1, 9))
    for group, ids in enumerate(prepared["formal_train_ids"]):
        gram, rhs = ridge_system(data, ids)
        weights = ridge_weights(gram, rhs, ridge["selected"]["penalty"])
        started = perf_counter()
        prediction = design @ weights
        inference_seconds["Ridge"].append(perf_counter() - started)
        scores["Ridge"][group] = excess_mse(prediction)
    if any(not np.isfinite(x).all() for x in scores.values()):
        raise ValueError("Formal test forecasts are incomplete or not finite.")

    started = perf_counter()
    teacher_prediction = teacher.standardized_response(inputs.reshape(-1, 9))
    inference_seconds["Teacher"] = [perf_counter() - started]
    fixed = {
        "Teacher": excess_mse(teacher_prediction),
        "Persistence": excess_mse((x[..., 0] - teacher.target_mean) / teacher.target_std),
        "Training_mean": excess_mse(np.zeros_like(y)),
    }
    return scores, fixed, {name: float(np.median(seconds)) for name, seconds in inference_seconds.items()}


def infer_effect(student_mse, control_mse, group_draws, trajectory_draws):
    first = np.sqrt(student_mse.mean(axis=-1))
    second = np.sqrt(control_mse.mean(axis=-1))
    delta = second - first
    observed = float(delta.mean())
    baseline = float(second.mean())
    shape = (group_draws[:, :, None, None], np.arange(3)[None, None, :, None], trajectory_draws[:, None, None, :])
    repeat = (
        np.sqrt(control_mse[shape].mean(axis=-1)) - np.sqrt(student_mse[shape].mean(axis=-1))
    ).mean(axis=(1, 2))
    low, high = np.quantile(repeat, (0.025, 0.975)).tolist()
    groups, seeds = delta.mean(axis=1), delta.mean(axis=0)
    threshold = max(0.020, 0.10 * baseline)
    conclusion = "basically_unchanged"
    if observed >= threshold:
        passed = (groups > 0).sum() >= 4 and (seeds > 0).sum() >= 2 and low > 0
        conclusion = "meaningfully_better" if passed else "large_unstable"
    if observed <= -threshold:
        passed = (groups < 0).sum() >= 4 and (seeds < 0).sum() >= 2 and high < 0
        conclusion = "meaningfully_worse" if passed else "large_unstable"
    return {
        "control_mean_nrmse": baseline, "mean_gain_nrmse": observed,
        "relative_gain": observed / baseline, "absolute_threshold_nrmse": threshold,
        "paired_95_interval": [low, high],
        "training_group_gains": groups.tolist(), "initialization_gains": seeds.tolist(),
        "groups_improved": int((groups > 0).sum()), "seeds_improved": int((seeds > 0).sum()),
        "conclusion": conclusion,
    }


def evaluate(cache, run):
    started = perf_counter()
    torch.set_num_threads(1)
    prepared, lock, formal = confirmed_inputs(cache, run)
    with np.load(run / "student_data.npz") as source:
        data = {key: source[key] for key in source.files}
    ridge = ridge_select(data, prepared["development_train_ids"])
    freeze = {"locked_sha256": sha256(run / "locked_comparison.json"),
              "formal_sha256": sha256(run / "formal_summary.json"),
              "control_models": lock["controls"], "ridge": ridge,
              "bootstrap_seed": BOOTSTRAP_SEED, "bootstrap_count": BOOTSTRAP_COUNT}
    freeze_path = run / "frozen_test_protocol.json"
    if freeze_path.exists() and json.loads(freeze_path.read_text()) != freeze:
        raise ValueError("The test protocol changed after being frozen.")
    dump_json(freeze_path, freeze)
    scores, fixed, inference_seconds = fit_scores(cache, run, prepared, formal, data, ridge)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    groups = rng.integers(5, size=(BOOTSTRAP_COUNT, 5))
    trajectories = rng.integers(32, size=(BOOTSTRAP_COUNT, 32))
    cases = {**lock["controls"], "ridge_sanity": "Ridge"}
    comparisons = {key: {"control": name, **infer_effect(scores["SPT"], scores[name], groups, trajectories)}
                   for key, name in cases.items()}
    accepted = all(comparisons[key]["conclusion"] == "meaningfully_better" for key in lock["controls"])
    accepted = accepted and comparisons["ridge_sanity"]["conclusion"] != "meaningfully_worse"
    aggregate = {name: float(np.sqrt(value.mean(axis=-1)).mean()) for name, value in scores.items()}
    baseline = {name: float(np.sqrt(value.mean())) for name, value in fixed.items()}
    time_seconds = {name: sum(row["train_seconds"] for row in formal["fits"] if row["family"] == name)
                    for name in FAMILIES}
    result = {
        "status": "meaningful_spt_gain" if accepted else "spt_gain_not_established",
        "n_train_groups": 5, "n_initializations": 3, "n_test_trajectories": 32, "n_formal_fits": 105,
        "training_budget_steps": lock["steps"], "student_and_ridge_nrmse": aggregate,
        "fixed_reference_nrmse": baseline, "comparisons": comparisons,
        "fit_worker_elapsed_seconds_by_family": time_seconds,
        "inference_median_seconds_by_family": inference_seconds,
        "evaluation_seconds": perf_counter() - started,
        "evaluation_peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        * (1 if sys.platform == "darwin" else 1024),
        "test_trajectories_sha256": sha256(cache / "trajectories" / "test.npz"),
        "prepared_sha256": sha256(run / "prepared.json"), "frozen_test_sha256": sha256(freeze_path),
    }
    np.savez_compressed(run / "trajectory_mse.npz", **scores, **fixed)
    dump_json(run / "test_results.json", result)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    args = parser.parse_args()
    evaluate(args.cache, args.run)
