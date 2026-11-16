"""Run step 1 of the revised SPT distillation protocol."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from importlib.metadata import version
from itertools import product
from multiprocessing import get_context
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from run import EID_VERSION, FLIP_RATE, LR, N_SOURCES, WEIGHT_DECAY, TreeStudent, mlp, node_error, precompute

TREES = ("C", "D13", "D14")
SETTINGS = (("A", 0.0), *product(TREES, (0.0, 0.1)))
SEEDS = (100, 101, 102)
REPORT_STEPS = (1000, 5000)
GRADIENT_STEPS = (100, *REPORT_STEPS)


def parameter_vector(values):
    return torch.cat([value.detach().flatten() for value in values])


def gradient_summary(kd_grad, node_grad):
    g_kd = parameter_vector(kd_grad).double()
    g_node = parameter_vector(node_grad).double()
    kd_norm = g_kd.norm().item()
    node_norm = g_node.norm().item()
    cosine = (g_kd @ g_node).item() / (kd_norm * node_norm) if kd_norm and node_norm else None
    angle = math.degrees(math.acos(min(1.0, max(-1.0, cosine)))) if cosine is not None else None
    return {"kd_norm": kd_norm, "node_norm": node_norm, "cosine": cosine, "angle_degrees": angle}


def fit(task, *, states, teacher, prior, models, steps):
    (tree, node_weight), seed = task
    config = models[tree]
    started = perf_counter()
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    x = torch.from_numpy(states).float()
    p = torch.from_numpy(teacher)
    logp = p.log()
    is_tree = tree != "A"
    if is_tree:
        model = TreeStudent(config["blocks"], torch.from_numpy(prior).float())
        modules = tuple(model.layers)
        target = torch.from_numpy(config["evidence"])
        training_target = target.float()
    else:
        model = mlp(N_SOURCES, 24)
        modules = (model,)
        target = None
        training_target = None
    module_params = tuple(tuple(module.parameters()) for module in modules)
    params = tuple(model.parameters())
    initial_hash = hashlib.sha256(parameter_vector(params).numpy().tobytes()).hexdigest()
    param_count = sum(parameter.numel() for parameter in params)
    if param_count != (782 if is_tree else 770):
        raise RuntimeError("Unexpected student parameter count.")
    optimizer = torch.optim.AdamW(params, lr=LR, weight_decay=WEIGHT_DECAY)

    def evaluate():
        logits, outputs = model(x) if is_tree else (model(x), None)
        # Use the same training arithmetic as the original protocol.
        kd = (p * (logp - logits.log_softmax(dim=1))).sum(dim=1).mean()
        nodes = node_error(outputs, training_target) if is_tree else None
        return logits, outputs, kd, nodes

    history = []
    snapshots = {}
    for step in range(steps + 1):
        optimizer.zero_grad(set_to_none=True)
        logits, outputs, kd, nodes = evaluate()
        loss = kd + node_weight * nodes if node_weight else kd
        record = step % 100 == 0
        alignment = None
        if is_tree and step in GRADIENT_STEPS:
            kd_grad = torch.autograd.grad(kd, params, retain_graph=True)
            node_grad = torch.autograd.grad(nodes, params, retain_graph=True)
            alignment = gradient_summary(kd_grad, node_grad)
        # Record the gradient at the saved weights before taking the next update.
        loss.backward()
        if record:
            with torch.no_grad():
                student_logp = logits.double().log_softmax(dim=1)
                risk = (p * (logp - student_logp)).sum(dim=1).mean().item()
                entry = {
                    "step": step,
                    "risk_nats": risk,
                    "kd_loss": kd.item(),
                    "node_loss": nodes.item() if is_tree else None,
                    "total_loss": loss.item(),
                    "module_gradient_norms": [
                        parameter_vector(p.grad for p in block).norm().item() for block in module_params
                    ],
                }
                if is_tree:
                    error = outputs.double() - target
                    contrast = error[..., 1] - error[..., 0]
                    contrast_mse = contrast.square().mean(dim=1)
                    entry.update({
                        "module_contrast_mse": contrast_mse.tolist(),
                        "module_common_offset_mse": error.mean(dim=2).square().mean(dim=1).tolist(),
                        "sum_module_contrast_mse": contrast_mse.sum().item(),
                        "total_contrast_mse": contrast.sum(dim=0).square().mean().item(),
                        "kd_node_gradient_alignment": alignment,
                    })
                history.append(entry)
                if step in REPORT_STEPS:
                    snapshots[step] = {
                        "probabilities": student_logp.exp().tolist(),
                        "module_outputs": outputs.tolist() if is_tree else None,
                    }
        if step < steps:
            optimizer.step()

    return {
        "tree": tree,
        "node_weight": node_weight,
        "seed": seed,
        "parameter_count": param_count,
        "initial_sha256": initial_hash,
        "history": history,
        "snapshots": snapshots,
        "seconds": perf_counter() - started,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=1)
    parser.add_argument("--smoke", action="store_true", help="Run each of the seven settings for 100 updates.")
    args = parser.parse_args()
    if version("eid-toolbox") != EID_VERSION:
        parser.error(f"Install eid-toolbox=={EID_VERSION} before running this experiment.")
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")
    steps = 100 if args.smoke else REPORT_STEPS[-1]
    seeds = SEEDS[:1] if args.smoke else SEEDS
    tasks = list(product(SETTINGS, seeds))
    started = perf_counter()
    states, teacher, prior, models, diagnostics = precompute()
    precompute_seconds = perf_counter() - started
    run = partial(fit, states=states, teacher=teacher, prior=prior, models=models, steps=steps)
    if args.workers == 1:
        fits = list(map(run, tasks))
    else:
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context("spawn")) as pool:
            fits = list(pool.map(run, tasks))
    for seed in seeds:
        hashes = {fit["initial_sha256"] for fit in fits if fit["seed"] == seed and fit["tree"] != "A"}
        if len(hashes) != 1:
            raise RuntimeError(f"Tree initializations do not match for seed {seed}.")
    result = {
        "design": {
            "settings": SETTINGS, "seeds": seeds, "steps": steps, "full_batch": len(states),
            "hard_label_weight": 0.0, "kd_weight": 1.0, "optimizer": "AdamW",
            "learning_rate": LR, "weight_decay": WEIGHT_DECAY, "noise_flip_probability": FLIP_RATE,
            "workers": args.workers,
        },
        "versions": {"python": sys.version.split()[0], **{
            name: version(name) for name in ("torch", "numpy", "scipy", "eid-toolbox")
        }},
        "timing": {"wall_seconds": perf_counter() - started, "precompute_seconds": precompute_seconds},
        "states": states.tolist(), "teacher_probabilities": teacher.tolist(), "prior_probabilities": np.exp(prior).tolist(),
        "tree_blocks": {tree: models[tree]["blocks"] for tree in TREES},
        "teacher_evidence": {tree: models[tree]["evidence"].tolist() for tree in TREES},
        "diagnostics": diagnostics, "fits": fits,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(".tmp")
    temporary.write_text(json.dumps(result, allow_nan=False, separators=(",", ":")) + "\n")
    temporary.replace(args.output)
    print(f"Completed {len(fits)} fits in {result['timing']['wall_seconds']:.1f} s.")


if __name__ == "__main__":
    main()
