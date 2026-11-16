"""Run the paired four-source SPT distillation experiment."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from functools import partial
from importlib.metadata import version
from multiprocessing import get_context
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn

from eid import analyze_tpm
from eid.discrete import enumerate_binary_states

EID_VERSION = "0.3.0"
TOLERANCE = 1e-10  # nats
N_SOURCES = 4
N_LABELS = 64
FLIP_RATE = 0.1
LR = 1e-3
WEIGHT_DECAY = 1e-4
SOURCES = tuple(range(N_SOURCES))
LEAVES = tuple((index,) for index in SOURCES)
GROUPS = ("A", "B", "C", "D13", "D14")


def precompute():
    states = enumerate_binary_states(N_SOURCES)
    x1, x2, x3, x4 = states.T
    signal = (x1 ^ x2) & (x3 ^ x4)
    p1 = np.where(signal, 1 - FLIP_RATE, FLIP_RATE)
    teacher = np.column_stack((1 - p1, p1))
    log_prior = np.log(teacher.mean(axis=0))

    # Write Y to the first future bit so EID can marginalize a square TPM.
    # The other future bits are zero and are outside the target.
    tpm = np.zeros((len(states), len(states)))
    tpm[:, (0, len(states) // 2)] = teacher
    analysis = analyze_tpm(
        tpm, n_nodes=N_SOURCES, sources=SOURCES, targets=(0,),
        syn_tolerance=TOLERANCE, unit="nats", horizon=1, search="exact",
    )
    root = analysis.tree.root
    spt_pairs = tuple(child.sources for child in root.children)
    if spt_pairs != ((0, 1), (2, 3)):
        raise RuntimeError(f"Unexpected EID root split: {spt_pairs}")

    log_marginals = {}
    for coalition, eid_ei in analysis.ei_table.items():
        inputs = states[:, coalition]
        same = (inputs[:, None, :] == inputs[None, :, :]).all(axis=-1)
        marginal = (same @ teacher) / same.sum(axis=1, keepdims=True)
        log_marginals[coalition] = np.log(marginal)
        np.testing.assert_allclose(
            (teacher * (np.log(marginal) - log_prior)).sum(axis=1).mean(),
            eid_ei, atol=TOLERANCE, rtol=0,
        )

    models = {"A": {"blocks": (), "weight": 0.0}}
    tree_syn = []
    for group, pairs in (("C", spt_pairs), ("D13", ((0, 2), (1, 3))), ("D14", ((0, 3), (1, 2)))):
        left, right = pairs
        splits = [(left, *((i,) for i in left)), (right, *((i,) for i in right)), (SOURCES, left, right)]
        syn = np.array([
            analysis.ei_table[a] - analysis.ei_table[l] - analysis.ei_table[r] for a, l, r in splits
        ])
        nodes = np.stack([
            log_marginals[a] + log_prior - log_marginals[l] - log_marginals[r] for a, l, r in splits
        ])
        leaves = np.stack([log_marginals[leaf] - log_prior for leaf in LEAVES])
        evidence = np.concatenate((leaves, nodes))
        expected_evidence = (nodes * teacher).sum(axis=-1).mean(axis=-1)
        reconstructed = np.exp(log_prior + evidence.sum(axis=0))
        np.testing.assert_allclose(syn, expected_evidence, atol=TOLERANCE, rtol=0)
        np.testing.assert_allclose(reconstructed, teacher, atol=TOLERANCE, rtol=0)
        np.testing.assert_allclose(syn.sum(), analysis.xi, atol=TOLERANCE, rtol=0)
        tree_syn.extend(syn.tolist())
        models[group] = {
            "blocks": LEAVES + pairs + (SOURCES,),
            "weight": 0.1,
            "evidence": evidence,
            "syn": syn.tolist(),
            "evidence_mean_max_error": float(np.max(np.abs(syn - expected_evidence))),
            "reconstruction_max_error": float(np.max(np.abs(reconstructed - teacher))),
        }

    if any(not np.isfinite(raw) for raw in tree_syn):
        raise RuntimeError("Non-finite Syn in one of the three trees.")
    violations = sum(raw < -TOLERANCE for raw in tree_syn)
    if violations:
        raise RuntimeError(
            f"Syn nonnegativity violation: minimum={min(tree_syn):.12g}, "
            f"threshold={-TOLERANCE:.12g}, affected_count={violations}."
        )
    np.testing.assert_allclose(
        models["C"]["syn"], [root.children[0].syn_value, root.children[1].syn_value, root.syn_value],
        atol=TOLERANCE, rtol=0,
    )
    models["B"] = {**models["C"], "weight": 0.0}
    diagnostics = {
        "eid": analysis.to_dict(),
        "tree_syn_tolerance_negative_count": sum(raw < 0 for raw in tree_syn),
        "tree_syn_minimum": min(tree_syn),
    }
    return states, teacher, log_prior, models, diagnostics


def mlp(inputs, width):
    return nn.Sequential(
        nn.Linear(inputs, width), nn.ReLU(), nn.Linear(width, width), nn.ReLU(), nn.Linear(width, 2)
    )


class TreeStudent(nn.Module):
    def __init__(self, blocks, log_prior):
        super().__init__()
        self.blocks = blocks
        self.layers = nn.ModuleList(mlp(len(block), 8) for block in blocks)
        self.register_buffer("log_prior", log_prior)

    def forward(self, x):
        evidence = torch.stack([layer(x[:, block]) for block, layer in zip(self.blocks, self.layers)])
        return self.log_prior + evidence.sum(dim=0), evidence


def node_error(predicted, target):
    square = (predicted - target).square()
    return square[:N_SOURCES].mean() + square[N_SOURCES:].mean()


def fit(group, init_seed, states, teacher, teacher_log, prior, labels, config, steps):
    start = perf_counter()
    torch.manual_seed(init_seed)
    is_tree = bool(config["blocks"])
    model = TreeStudent(config["blocks"], prior) if is_tree else mlp(N_SOURCES, 24)
    parameters = sum(p.numel() for p in model.parameters())
    initial_hash = hashlib.sha256(
        torch.cat([p.detach().flatten() for p in model.parameters()]).numpy().tobytes()
    ).hexdigest()
    target = torch.tensor(config["evidence"], dtype=torch.float32) if is_tree else None
    row, category = labels
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    curve_steps = sorted(set(range(0, steps + 1, 25)) | {steps})
    curve = []

    def predict():
        if is_tree:
            return model(states)
        return model(states), None

    def metrics():
        with torch.no_grad():
            logits, predicted = predict()
            logp = logits.double().log_softmax(dim=1)
            return logp, predicted, (teacher * (teacher_log - logp)).sum(dim=1).mean().item()

    curve.append(metrics()[2])
    for step in range(1, steps + 1):
        optimizer.zero_grad(set_to_none=True)
        logits, predicted = predict()
        logp = logits.log_softmax(dim=1)
        # Lookup is equivalent to forwarding each labeled row, including duplicates.
        supervised = -logp[row, category].mean()
        kd = (teacher * (teacher_log - logp)).sum(dim=1).mean()
        loss = supervised + kd
        if config["weight"]:
            loss = loss + config["weight"] * node_error(predicted, target)
        loss.backward()
        optimizer.step()
        if step in curve_steps:
            curve.append(metrics()[2])

    logp, predicted, risk = metrics()
    if not np.isfinite(curve).all():
        raise RuntimeError(f"Non-finite risk for {group}, initialization seed {init_seed}.")
    p1 = logp[:, 1].exp()
    teacher_p1 = teacher[:, 1]
    return {
        "group": group,
        "init_seed": init_seed,
        "parameter_count": parameters,
        "initial_sha256": initial_hash,
        "risk_nats": risk,
        "brier": (teacher_p1 * (1 - p1).square() + (1 - teacher_p1) * p1.square()).mean().item(),
        "expected_accuracy": teacher.gather(1, logp.argmax(dim=1, keepdim=True)).mean().item(),
        "node_mse_nats_squared": node_error(predicted, target).item() if is_tree else None,
        "curve_steps": curve_steps,
        "curve_risk_nats": curve,
        "fit_seconds": perf_counter() - start,
    }


def run_dataset(data_seed, *, states, teacher, prior, models, init_seeds, steps):
    torch.set_num_threads(1)
    rng = np.random.default_rng(data_seed)
    rows = rng.integers(len(states), size=N_LABELS)
    labels = rng.binomial(1, teacher[rows, 1])
    batch = torch.from_numpy(rows), torch.from_numpy(labels)
    states = torch.from_numpy(states).float()
    teacher = torch.from_numpy(teacher)
    teacher_log = teacher.log()
    prior = torch.from_numpy(prior).float()
    fits = []
    for init_seed in init_seeds:
        paired = {
            group: fit(group, init_seed, states, teacher, teacher_log, prior, batch, models[group], steps)
            for group in GROUPS
        }
        if len({paired[g]["initial_sha256"] for g in GROUPS[1:]}) != 1:
            raise RuntimeError(f"Tree student initial weights differ for seed {init_seed}.")
        if [paired[g]["parameter_count"] for g in GROUPS] != [770, 782, 782, 782, 782]:
            raise RuntimeError("Student parameter counts differ from the protocol.")
        fits.extend(paired.values())
    return {"data_seed": data_seed, "labeled_state_indices": rows.tolist(), "labels": labels.tolist(), "fits": fits}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--workers", default=1, type=int, choices=range(1, 11))
    parser.add_argument("--smoke", action="store_true", help="Run one paired initialization for 100 updates.")
    args = parser.parse_args()
    if version("eid-toolbox") != EID_VERSION:
        parser.error(f"Install eid-toolbox=={EID_VERSION} before starting this experiment.")
    steps = 100 if args.smoke else 1000
    data_seeds = [0] if args.smoke else list(range(10))
    init_seeds = [100] if args.smoke else [100, 101, 102]
    start = perf_counter()
    states, teacher, prior, models, diagnostics = precompute()
    precompute_seconds = perf_counter() - start
    run = partial(
        run_dataset, states=states, teacher=teacher, prior=prior,
        models=models, init_seeds=init_seeds, steps=steps,
    )
    print(f"Verified exact SPT and probability reconstruction. Running {len(data_seeds)} paired datasets.", flush=True)
    datasets = []
    workers = (
        nullcontext() if args.workers == 1
        else ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context("spawn"))
    )
    with workers as pool:
        for dataset in (map(run, data_seeds) if pool is None else pool.map(run, data_seeds)):
            datasets.append(dataset)
            print(f"Completed paired dataset {dataset['data_seed']}.", flush=True)
    result = {
        "versions": {"python": sys.version.split()[0], **{
            distribution: version(distribution) for distribution in ("torch", "numpy", "scipy", "eid-toolbox")
        }},
        "design": {
            "updates": steps, "data_seeds": data_seeds, "init_seeds": init_seeds, "labels_per_dataset": N_LABELS,
            "learning_rate": LR, "weight_decay": WEIGHT_DECAY, "kd_weight": 1.0, "workers": args.workers,
            "noise_flip_probability": FLIP_RATE, "intervention": "independent-uniform-binary",
        },
        "timing": {"precompute_seconds": precompute_seconds, "experiment_wall_seconds": perf_counter() - start},
        "states": states.tolist(),
        "teacher_probabilities": teacher.tolist(),
        "prior_probabilities": np.exp(prior).tolist(),
        "diagnostics": diagnostics,
        "models": {
            group: {key: value.tolist() if isinstance(value, np.ndarray) else value for key, value in config.items()}
            for group, config in models.items()
        },
        "datasets": datasets,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(".tmp")
    temporary.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    temporary.replace(args.output)


if __name__ == "__main__":
    main()
