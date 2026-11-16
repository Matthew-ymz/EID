"""Execute the preregistered eight-variable SPT distillation experiment."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import partial
from importlib.metadata import version
from itertools import product
from multiprocessing import get_context
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from run import EID_VERSION, FLIP_RATE, LR, TOLERANCE, WEIGHT_DECAY
from torch import nn

from eid import analyze_tpm
from eid.discrete import enumerate_binary_states

N = 8
STEPS = 20_000
SNAPSHOTS = (1_000, 5_000, STEPS)
DEVELOPMENT_ORDER = (8, 3, 6, 1, 7, 4, 2, 5)
RANDOM_ORDERS = ((2, 4, 8, 6, 5, 3, 1, 7), (7, 1, 6, 4, 5, 2, 3, 8), (2, 8, 6, 5, 4, 1, 7, 3))
CAPACITIES = {"small": {"A2": 16, "A6": 8, "tree": 4}, "large": {"A2": 27, "A6": 13, "tree": 8}}
PARAM_COUNTS = {"small": (450, 446), "large": (1055, 1030)}
LEARNING_RATES = (LR, 3e-4)
DEV_SEEDS = (900, 901)
RISK_FLOOR = 0.030


def get_tree_orders(root):
    if not root.children:
        return root.sources
    return tuple(source for child in root.children for source in get_tree_orders(child))


def internal_nodes(root):
    if root.children:
        yield root
        for child in root.children:
            yield from internal_nodes(child)


def blocks_for(order):
    return tuple(tuple(order[i:i+m]) for m in (2, 4, 8) for i in range(0, N, m))


def channel(kind):
    states = enumerate_binary_states(N)
    if kind == "parity":
        signal = np.bitwise_xor.reduce(states, axis=1)
    else:
        inputs = states[:, np.array(DEVELOPMENT_ORDER) - 1] if kind == "development" else states
        xor = inputs[:, ::2] ^ inputs[:, 1::2]
        signal = (xor[:, 0] & xor[:, 1]) | (xor[:, 2] & xor[:, 3])
    p1 = np.where(signal, 1 - FLIP_RATE, FLIP_RATE)
    teacher = np.column_stack((1 - p1, p1))
    prior = teacher.mean(axis=0)
    risk0 = float((teacher * (np.log(teacher) - np.log(prior))).sum(axis=1).mean())
    return states, teacher, prior, risk0


def exact_evidence(kind):
    states, teacher, prior, risk0 = channel(kind)
    started = perf_counter()
    tpm = np.zeros((len(states), len(states)))
    tpm[:, (0, len(states) // 2)] = teacher
    info = analyze_tpm(
        tpm, n_nodes=N, sources=tuple(range(N)), targets=(0,), horizon=1,
        unit="nats", syn_tolerance=TOLERANCE, search="exact",
    )
    spt_seconds = perf_counter() - started
    np.testing.assert_allclose(info.ei, risk0, atol=TOLERANCE, rtol=0)
    np.testing.assert_allclose(list(info.singleton_ei.values()), 0, atol=TOLERANCE, rtol=0)
    if kind == "parity":
        proper = [value for sources, value in info.ei_table.items() if len(sources) < N]
        if len(proper) != (1 << N) - 2:
            raise ValueError("Expected every nonempty proper coalition in the exact root search.")
        np.testing.assert_allclose(proper, 0, atol=TOLERANCE, rtol=0)
        order = tuple(range(N))
    else:
        order = get_tree_orders(info.tree.root)
        if (order != tuple(range(N)) or info.tree.audit.candidate_count != 145
                or not np.isclose(prior[1], 0.45, rtol=0, atol=TOLERANCE)):
            raise ValueError(f"Unexpected main channel SPT ({order}) or response prior ({prior}).")
    saved_orders = (order,) + tuple(tuple(i - 1 for i in entry) for entry in RANDOM_ORDERS)
    log_prior = np.log(prior)

    def log_marginal(block):
        columns = states[:, block]
        same = (columns[:, None, :] == columns[None, :, :]).all(axis=-1)
        marginal = same @ teacher / same.sum(axis=1, keepdims=True)
        logs = np.log(marginal)
        ei = info.ei_table[tuple(sorted(block))]
        np.testing.assert_allclose((teacher * (logs - log_prior)).sum(axis=-1).mean(), ei,
                                   atol=TOLERANCE, rtol=0)
        return logs

    trees = {}
    raw = []
    for name, leaf_order in zip(("SPT", "Random1", "Random2", "Random3"), saved_orders):
        blocks = blocks_for(leaf_order)
        evidence = []
        syn = []
        for block in blocks:
            width = len(block) // 2
            left, right = block[:width], block[width:]
            r = log_marginal(block) + log_prior - log_marginal(left) - log_marginal(right)
            a, l, b = (tuple(sorted(part)) for part in (block, left, right))
            syn.append(info.ei_table[a] - info.ei_table[l] - info.ei_table[b])
            evidence.append(r)
        evidence = np.stack(evidence)
        expected = (evidence * teacher).sum(axis=-1).mean(axis=-1)
        centered_logits = log_prior + (evidence - evidence.mean(axis=-1, keepdims=True)).sum(axis=0)
        unnormalized = np.exp(centered_logits)
        restored = unnormalized / unnormalized.sum(axis=1, keepdims=True)
        np.testing.assert_allclose(syn, expected, atol=TOLERANCE, rtol=0)
        np.testing.assert_allclose(sum(syn), info.xi, atol=TOLERANCE, rtol=0)
        np.testing.assert_allclose(np.exp(log_prior + evidence.sum(axis=0)), teacher, atol=TOLERANCE, rtol=0)
        np.testing.assert_allclose(restored, teacher, atol=TOLERANCE, rtol=0)
        raw.extend(syn)
        trees[name] = {
            "leaf_order": leaf_order, "blocks": blocks, "evidence": evidence, "syn_nats": syn,
            "expected_evidence_max_error": float(np.max(abs(np.asarray(syn) - expected))),
            "centered_reconstruction_max_error": float(np.max(abs(restored - teacher))),
        }
    raw = np.asarray(raw)
    failed = int((raw < -TOLERANCE).sum())
    if failed or not np.isfinite(raw).all():
        raise ValueError(
            f"Invalid Syn: minimum={raw.min():.12g}, threshold={-TOLERANCE:.12g}, affected_count={failed}."
        )
    if kind == "main":
        selected = {node.sources: node.syn_value for node in internal_nodes(info.tree.root)}
        blocks = trees["SPT"]["blocks"]
        if set(blocks) != selected.keys():
            raise ValueError("The planned balanced blocks differ from the EID tree.")
        np.testing.assert_allclose(
            trees["SPT"]["syn_nats"], [selected[block] for block in blocks], atol=TOLERANCE, rtol=0,
        )
    audit = {
        "analysis": info.to_dict(), "syn_tolerance_nats": TOLERANCE, "minimum_raw_syn_nats": float(raw.min()),
        "tolerance_negative_count": int((raw < 0).sum()), "significant_negative_count": failed,
        "spt_seconds": spt_seconds, "node_signal_seconds": perf_counter() - started - spt_seconds,
    }
    return trees, audit


def mlp(inputs, width, depth, outputs):
    layers = []
    for _ in range(depth):
        layers.extend((nn.Linear(inputs, width), nn.ReLU()))
        inputs = width
    return nn.Sequential(*layers, nn.Linear(width, outputs))


class TreeStudent(nn.Module):
    def __init__(self, blocks, width, recursive):
        super().__init__()
        self.blocks = blocks
        self.recursive = recursive
        self.encoders = nn.ModuleList(mlp(len(block), width, 2, len(block)) for block in blocks)
        self.readouts = nn.ModuleList(nn.Linear(len(block), 2) for block in blocks)

    def forward(self, x):
        representations = {}
        outputs = []
        for block, encoder, head in zip(self.blocks, self.encoders, self.readouts):
            if self.recursive and len(block) > 2:
                split = len(block) // 2
                inputs = torch.cat((representations[block[:split]], representations[block[split:]]), dim=1)
            else:
                inputs = x[:, block]
            z = encoder(inputs)
            representations[block] = z
            outputs.append(head(z))
        evidence = torch.stack(outputs)
        return evidence.sum(dim=0), evidence


def contrast_loss(outputs, target):
    error = outputs - target
    return ((error[..., 1] - error[..., 0]).square().mean()) / 4


def initial_hash(model):
    params = torch.cat([parameter.detach().flatten() for parameter in model.parameters()])
    return hashlib.sha256(params.numpy().tobytes()).hexdigest()


def fit(config, *, states, teacher, prior, trees, steps):
    started = perf_counter()
    torch.set_num_threads(1)
    torch.manual_seed(config["seed"])
    name = config["name"]
    capacity = config["capacity"]
    family = config["family"]
    was_tree = family == "tree"
    weights = CAPACITIES[capacity]
    node_weight = config.get("node_weight", 0)
    if was_tree:
        tree = trees[config["tree"]]
        model = TreeStudent(tree["blocks"], weights["tree"], config["recursive"])
        target = torch.from_numpy(tree["evidence"]).float()
    else:
        model = mlp(N, weights[family], int(family[1:]), 2)
        target = None
    params = tuple(model.parameters())
    count = sum(t.numel() for t in params)
    expected = PARAM_COUNTS[capacity][int(was_tree)]
    if count != expected:
        raise ValueError(f"{name} has {count} parameters, expected {expected}.")
    digest = initial_hash(model)
    x = torch.from_numpy(states).float()
    p = torch.from_numpy(teacher)
    log_p = p.log()
    log_prior = torch.from_numpy(prior).log().float()
    opt = torch.optim.AdamW(params, lr=config["lr"], weight_decay=WEIGHT_DECAY)
    history = []
    snapshots = {}
    fit_started = perf_counter()
    for step in range(steps + 1):
        opt.zero_grad(set_to_none=True)
        scores, outputs = model(x) if was_tree else (model(x), None)
        logits = log_prior + scores
        kd = (p * (log_p - logits.log_softmax(dim=1))).sum(dim=1).mean()
        record = step % 100 == 0
        nodes = contrast_loss(outputs, target) if was_tree and (node_weight or record) else None
        loss = kd + node_weight * nodes if node_weight else kd
        if record:
            with torch.no_grad():
                log_student = logits.double().log_softmax(dim=1)
                risk = (p * (log_p - log_student)).sum(dim=1).mean().item()
                stats = {"step": step, "risk_nats": risk, "kd_loss": kd.item(), "total_loss": loss.item()}
                if was_tree:
                    diff = outputs.double() - target
                    contrasts = (diff[..., 1] - diff[..., 0]).square().mean(dim=1)
                    stats["node_loss"] = nodes.item()
                    stats["contrast_mse_by_layer"] = [
                        contrasts[:4].mean().item(), contrasts[4:6].mean().item(), contrasts[6].item()
                    ]
                history.append(stats)
                if step in SNAPSHOTS:
                    snapshots[step] = {
                        "probabilities": log_student.exp().tolist(),
                        "node_outputs": outputs.tolist() if was_tree else None,
                    }
        if was_tree and step in (100, *SNAPSHOTS):
            stats["gradient"] = compare_gradients(kd, nodes, params)
        if step < steps:
            loss.backward()
            opt.step()
    if not np.isfinite([item["risk_nats"] for item in history]).all():
        raise ValueError(f"Invalid risk in {name}, seed={config['seed']}.")
    return {
        **config, "parameters": count, "initial_sha256": digest, "history": history, "snapshots": snapshots,
        "update_loop_seconds": perf_counter() - fit_started, "fit_seconds": perf_counter() - started,
    }


def compare_gradients(kd, nodes, params):
    def flatten(loss):
        parts = torch.autograd.grad(loss, params, retain_graph=True, allow_unused=True)
        return torch.cat([part.flatten() if part is not None else torch.zeros_like(p).flatten()
                          for p, part in zip(params, parts)]).double()

    kd_grad, node_grad = flatten(kd), flatten(nodes)
    gnorm, nnorm = kd_grad.norm().item(), node_grad.norm().item()
    return {
        "kd_norm": gnorm, "node_norm": nnorm,
        "cosine": (kd_grad @ node_grad).item() / (gnorm * nnorm) if gnorm and nnorm else None,
    }


def dev_configs():
    return [{"name": family, "capacity": capacity, "family": family, "lr": rate, "seed": seed}
            for capacity, family, rate, seed in product(CAPACITIES, ("A2", "A6"), LEARNING_RATES, DEV_SEEDS)]


def gate(fits, prior_risk):
    def outcomes(cap, family, rate):
        return [f for f in fits if (f["capacity"], f["family"], f["lr"]) == (cap, family, rate)]

    def mean_final(items):
        return float(np.mean([f["history"][-1]["risk_nats"] for f in items]))

    by_capacity = {}
    chosen = None
    for cap in CAPACITIES:
        selected = {}
        r_by_family = {}
        for family in ("A2", "A6"):
            # min preserves the planned (1e-3 first) tie break.
            selected[family] = min(LEARNING_RATES, key=lambda lr: mean_final(outcomes(cap, family, lr)))
            r_by_family[family] = mean_final(outcomes(cap, family, selected[family]))
        best = min(r_by_family, key=r_by_family.get)
        baseline = r_by_family[best]
        best_fits = outcomes(cap, best, selected[best])
        learned = all(f["history"][0]["risk_nats"] > f["history"][-1]["risk_nats"] for f in best_fits)
        status = "pass"
        if baseline < RISK_FLOOR:
            status = "insufficient_headroom"
        elif baseline > 0.9 * prior_risk or not learned:
            status = "baseline_did_not_learn"
        by_capacity[cap] = {
            "learning_rates": selected, "risk_by_family": r_by_family, "best_family": best,
            "best_risk_nats": baseline, "both_seeds_improved": learned, "status": status,
            "best_history_risk_15000_to_20000": [
                [entry["risk_nats"] for entry in fit["history"] if entry["step"] in (15_000, 20_000)]
                for fit in best_fits
            ],
        }
        if status == "pass":
            chosen = cap
    return {"capacities": by_capacity, "selected_capacity": chosen,
            "lower_risk_nats": RISK_FLOOR, "upper_risk_nats": 0.9 * prior_risk}


def formal_configs(cap, rates, seeds):
    baselines = [{"name": family, "family": family, "capacity": cap, "lr": rates[family]}
                 for family in ("A2", "A6")]
    tree_rows = [
        {"name": f"{prefix}-{tree}", "tree": tree, "recursive": prefix == "R", "node_weight": 0.1}
        for tree in ("SPT", "Random1", "Random2", "Random3") for prefix in ("P", "R")
    ]
    tree_rows.append({"name": "R-SPT-0", "tree": "SPT", "recursive": True, "node_weight": 0.0})
    return [{**row, "seed": seed} for row in baselines + [
        {**row, "family": "tree", "capacity": cap, "lr": LR} for row in tree_rows
    ] for seed in seeds]


def run_fits(configs, runner, workers):
    if workers == 1:
        return list(map(runner, configs))
    fits = [None] * len(configs)
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:
        submitted = {pool.submit(runner, config): index for index, config in enumerate(configs)}
        for task in as_completed(submitted):
            row = task.result()
            fits[submitted[task]] = row
            print(f"Completed {row['capacity']} / {row['name']} / {row['seed']} / lr={row['lr']}.", flush=True)
    return fits


def check_pairing(fits):
    for seed in {row["seed"] for row in fits}:
        for cap in {row["capacity"] for row in fits}:
            checksums = {row["initial_sha256"] for row in fits
                         if row["family"] == "tree" and row["seed"] == seed and row["capacity"] == cap}
            if len(checksums) > 1:
                raise ValueError(f"Unexpected unequal tree weights for seed {seed} at capacity {cap}.")


def write_result(result, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    with gzip.open(temporary, "wt", encoding="utf-8", compresslevel=3) as fp:
        json.dump(result, fp, allow_nan=False, separators=(",", ":"), default=np.ndarray.tolist)
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("smoke", "development", "main", "parity"))
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--development", type=Path)
    parser.add_argument("--workers", type=int, default=1, choices=range(1, 9))
    args = parser.parse_args()
    if version("eid-toolbox") != EID_VERSION:
        parser.error(f"Install eid-toolbox=={EID_VERSION}.")
    if args.output.exists():
        parser.error(f"Output exists: {args.output}")
    started = perf_counter()
    kind = args.phase if args.phase != "smoke" else "main"
    trees, audit = exact_evidence("parity" if kind == "parity" else "main")
    if args.phase == "smoke":
        _, parity_audit = exact_evidence("parity")
        audit["parity"] = parity_audit
        configs = [row for cap in CAPACITIES for row in formal_configs(
            cap, {"A2": LR, "A6": LR}, (799,),
        ) if row["name"] in ("A2", "A6", "P-SPT", "R-SPT", "R-SPT-0")]
        steps = 100
    elif args.phase == "development":
        configs = dev_configs()
        steps = STEPS
    else:
        if args.development is None:
            parser.error("Supply the completed development results.")
        with gzip.open(args.development, "rt", encoding="utf-8") as fp:
            development = json.load(fp)
        if development["phase"] != "development" or len(development["fits"]) != 16:
            parser.error("Expected all 16 development fits.")
        cap = development["gate"]["selected_capacity"]
        if cap is None:
            parser.error("The development gate did not pass.")
        rates = development["gate"]["capacities"][cap]["learning_rates"]
        seeds = range(1000, 1005) if kind == "main" else range(1100, 1105)
        configs = formal_configs(cap, rates, seeds)
        steps = STEPS
    states, teacher, prior, risk0 = channel(kind)
    runner = partial(fit, states=states, teacher=teacher, prior=prior, trees=trees, steps=steps)
    fits = run_fits(configs, runner, args.workers)
    check_pairing(fits)
    result = {
        "phase": args.phase, "steps": steps, "workers": args.workers,
        "versions": {"python": sys.version.split()[0], **{
            name: version(name) for name in ("torch", "numpy", "scipy", "eid-toolbox")
        }},
        "wall_seconds": perf_counter() - started,
        "risk0_nats": risk0, "states": states, "teacher_probabilities": teacher, "prior_probabilities": prior,
        "trees": trees, "audit": audit, "fits": fits,
    }
    if kind == "development":
        result["gate"] = gate(fits, risk0)
        print(json.dumps(result["gate"], indent=2), flush=True)
    write_result(result, args.output)
    print(f"{args.phase}: {len(fits)} fits in {result['wall_seconds']:.1f} s.", flush=True)


if __name__ == "__main__":
    main()
