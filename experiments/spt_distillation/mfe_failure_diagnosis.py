"""Run the registered eight-family frozen-teacher failure diagnosis."""

from __future__ import annotations

import argparse
import copy
import json
import math
import resource
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from importlib.metadata import version
from itertools import product
from multiprocessing import get_context
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from mfe_direct_ei import dump_json
from mfe_distill import (
    INIT_SEEDS,
    RATES,
    WEIGHT_DECAYS,
    QueryPool,
    TreeRegressor,
    atomic_save,
    freeze_structures,
    model_hash,
    sha256,
    student,
)
from mfe_ei_recovery import SYN_TOLERANCE, clades, search
from mfe_frozen_teacher import FROZEN_SHA256, FrozenTeacher
from scipy.special import ndtr
from torch.nn import functional as F

A4 = ("A4-T", "A4-N", "A4-Q", "A4-Q+")
TREES = ("S-plain", "S-skip", "R-plain", "R-skip")
FAMILIES = (*A4, *TREES)
Q_WEIGHTS = (0.50, 0.25, 0.25, 0.0)
WEIGHTS = {
    "A4-T": (1.0, 0.0, 0.0, 0.0), "A4-N": (2 / 3, 1 / 3, 0.0, 0.0),
    "A4-Q+": (0.50, 0.25, 0.0, 0.25),
    **dict.fromkeys(("A4-Q", *TREES), Q_WEIGHTS),
}
PROBES = {"natural_teacher": (0.0, 1.0, 0.0, 0.0), "query_teacher": (0.0, 0.0, 1.0, 0.0)}
PROBE_FAMILIES = ("A4-Q", *TREES)
BUDGET = 40_000
BATCH = 128
DIAGNOSTIC_SEED = 84002
GRADIENT_SEED = 84003
SETTINGS = tuple(product(RATES, WEIGHT_DECAYS, ("C", "D")))


def read(path):
    return json.loads(path.read_text())


class SkipTree(TreeRegressor):
    def forward(self, x):
        leaves = F.gelu(x[:, self.leaf_order, None] * self.leaf_weights + self.leaf_bias)
        features = list(leaves.unbind(dim=1))
        for module, (left, right) in zip(self.internal, self.children_indices):
            a, b = features[left], features[right]
            features.append(module(torch.cat((a, b), dim=1)) + (a + b) / math.sqrt(2))
        return self.output(features[-1]).flatten()


def make_model(name, bank):
    if name in A4:
        return student("A4", bank)
    key = "SPT" if name.startswith("S-") else "R3"
    return SkipTree(bank[key]) if name.endswith("skip") else student(key, bank)


def training_weights(job):
    return PROBES[job["probe"]] if job.get("probe") else WEIGHTS[job["family"]]


def learning_rate(job, step):
    lr = job["lr"]
    if job["schedule"] == "C" or step <= 20_000:
        return lr
    return lr * (0.3 if step <= 30_000 else 0.1)


def run_audit(source, recovery):
    prepared = read(source / "run/prepared.json")
    manifest = read(source / "cache/trajectories/manifest.json")
    accepted = read(recovery / "accepted_spt.json")
    bank = freeze_structures(recovery / "accepted_spt.json")
    if sha256(recovery / "accepted_spt.json") != prepared["input_hashes"]["accepted_tree_sha256"]:
        raise ValueError("The recovered SPT differs from the archived original.")
    if json.dumps(bank["R3"], sort_keys=True) != json.dumps(prepared["tree_architectures"]["R3"], sort_keys=True):
        raise ValueError("The fixed R3 tree differs from the historical model.")
    if manifest["development_train_ids"] != list(range(8)) or manifest["formal_train_ids"] != [
            list(range(first, first + 8)) for first in range(8, 48, 8)]:
        raise ValueError("MFE training IDs differ from the registered groups.")
    grids = {}
    for order in (4, 5, 6):
        table_file = recovery / f"grid-{order}/ei_table.json"
        audit_file = recovery / f"grid-{order}/audit.json"
        old, rows = read(audit_file), read(table_file)
        if old["teacher_sha256"] != FROZEN_SHA256 or old["syn_tolerance_nats"] != SYN_TOLERANCE:
            raise ValueError("Recovered EI grid refers to a different channel.")
        if len(rows) != 511:
            raise ValueError("Recovered EI grid is incomplete.")
        ei, xi = np.zeros(512), np.zeros(512)
        masks = [sum(1 << index for index in row["sources"]) for row in rows]
        if sorted(masks) != list(range(1, 512)):
            raise ValueError("Recovered EI table has missing or duplicate source sets.")
        ei[masks] = [row["ei_nats"] for row in rows]
        xi[masks] = [row["xi_nats"] for row in rows]
        audit = search(ei, xi, 9)
        tree = audit["tree"]
        if (json.dumps(tree["root"]) != json.dumps(old["tree"]["root"])
                or clades(tree["root"]) != clades(accepted["tree"]["root"])):
            raise ValueError(f"Queyranne reconstruction differs at grid {order}.")
        grids[str(order)] = {
            "table_sha256": sha256(table_file), "audit_sha256": sha256(audit_file),
            "ei": audit["ei"], "xi": audit["xi"], "supermodularity": audit["supermodularity"],
            "tree_audit": tree["audit"],
        }
    teacher = FrozenTeacher(source / "cache", prepared["metadata"])
    with (
        np.load(source / "run/student_data.npz") as data,
        np.load(source / "cache/trajectories/train.npz") as raw,
        np.load(source / "cache/lag20/queries.npz") as queries,
    ):
        indexes = np.array([0, 13, 612, 795])
        states = raw["states"][[0, 17, 47]]
        np.testing.assert_array_equal(data["train_x"][[0, 17, 47]][:, indexes],
                                      teacher.standardize(states[:, 5 * indexes]))
        native = states[:, 5 * indexes + 20, 0]
        standard = (native - teacher.target_mean) / teacher.target_std
        np.testing.assert_allclose(data["train_y"][[0, 17, 47]][:, indexes], standard, atol=1e-7, rtol=1e-7)
        query = teacher.standardize(queries["x"][indexes])
        np.testing.assert_array_equal(query, data["regular_x"][indexes])
        x = data["train_x"][0, indexes]
        predicted = teacher.standardized_response(x)
        np.testing.assert_allclose(predicted, data["train_teacher"][0, indexes], atol=2e-6, rtol=0)
        np.testing.assert_allclose(teacher.standardized_response(query), data["regular_y"][indexes],
                                   atol=2e-6, rtol=0)
        if any(p.requires_grad or p.grad is not None for p in teacher.model.parameters()):
            raise ValueError("Teacher must remain frozen.")
        check_models(bank, x, query, standard[0], predicted, data["regular_y"][indexes])
    return {
        "accepted_sha256": sha256(recovery / "accepted_spt.json"), "syn_tolerance_nats": SYN_TOLERANCE,
        "teacher_sha256": FROZEN_SHA256, "grid_audit": grids, "implementation_checks": "passed",
        "versions": {key: version(key) for key in ("numpy", "scipy", "torch", "eid-toolbox")},
    }


def numpy_tree(model, x, factor):
    def linear(features, layer):
        return features @ layer.weight.detach().numpy().T + layer.bias.detach().numpy()

    def gelu(z):
        return z * ndtr(z)

    initial = x[:, model.leaf_order, None] * model.leaf_weights.detach().numpy() + model.leaf_bias.detach().numpy()
    values = list(gelu(initial).transpose(1, 0, 2))
    for node, (l, r) in zip(model.internal, model.children_indices):
        left, right = values[l], values[r]
        joined = np.concatenate((left, right), axis=1)
        first = gelu(linear(joined, node[0]))
        merged = gelu(linear(first, node[2]))
        values.append(merged + factor * (left + right) / np.sqrt(2))
    return linear(values[-1], model.output).reshape(-1)


def check_models(bank, x, query, y, nat_t, query_t):
    tx, tq = (torch.from_numpy(array).double() for array in (x, query))
    targets = [torch.as_tensor(array, dtype=torch.float64) for array in (y, nat_t, query_t)]
    hashes = {}
    for name in FAMILIES:
        torch.manual_seed(900)
        model = make_model(name, bank).double()
        hashes[name] = model_hash(model)
        expected_count = 6706 if name in A4 else 6617
        if sum(p.numel() for p in model.parameters()) != expected_count:
            raise ValueError(f"Unexpected parameter count for {name}")
        out, out_q = model(tx), model(tq)
        if name in TREES:
            factor = int(name.endswith("skip"))
            np.testing.assert_allclose(out.detach(), numpy_tree(model, x.astype(float), factor), atol=1e-13)
            shape = bank["SPT" if name.startswith("S-") else "R3"]
            groups = [{k} for k in shape["leaf_order"]]
            for left, right in shape["children"]:
                assert groups[left].isdisjoint(groups[right])
                groups.append(groups[left] | groups[right])
            assert sorted(map(len, groups[9:])) == list(range(2, 10))
        else:
            values = x.astype(float)
            for layer in model[0]:
                if hasattr(layer, "weight"):
                    values = values @ layer.weight.detach().numpy().T + layer.bias.detach().numpy()
                else:
                    values *= ndtr(values)
            np.testing.assert_allclose(out.detach(), values.ravel(), atol=1e-13)
        objective = WEIGHTS[name]
        use_extended = objective[3]
        w_y, w_nat, w_q = objective[0], objective[1], objective[2] + use_extended

        def loss(model, w_y, w_nat, w_q):
            p, q = model(tx), model(tq)
            return (w_y * F.mse_loss(p, targets[0]) + w_nat * F.mse_loss(p, targets[1])
                    + w_q * F.mse_loss(q, targets[2]))
        actual = loss(model, w_y, w_nat, w_q)
        expected = sum(w * np.mean((a - b)**2) for w, a, b in zip(
            (w_y, w_nat, w_q),
            (out.detach().numpy(), out.detach().numpy(), out_q.detach().numpy()), (y, nat_t, query_t),
        ))
        np.testing.assert_allclose(actual.item(), expected, atol=1e-13)
        params = list(model.parameters())
        gradients = torch.autograd.grad(actual, params)
        if any(not torch.isfinite(g).all() for g in gradients):
            raise ValueError(f"{name} has non-finite gradients.")
        with torch.no_grad():
            param, grad = params[0].view(-1), gradients[0].reshape(-1)
            index = int(grad.abs().argmax())
            original = param[index].item()
            epsilon = 1e-5
            param[index] = original + epsilon
            above = loss(model, w_y, w_nat, w_q).item()
            param[index] = original - epsilon
            below = loss(model, w_y, w_nat, w_q).item()
            param[index] = original
            np.testing.assert_allclose((above - below) / (2 * epsilon), grad[index], atol=1e-8, rtol=3e-4)
            for p, g in zip(params, gradients):
                p.sub_(g * 1e-4)
            if loss(model, w_y, w_nat, w_q) >= actual:
                raise ValueError(f"{name} failed the small-step descent check.")
    assert len({hashes[n] for n in A4}) == len({hashes[n] for n in TREES}) == 1


def setup(source, output):
    global DATA, BANK, POOL, OUT, PREPARED, EXTENDED
    torch.set_num_threads(1)
    OUT = output
    PREPARED = read(source / "run/prepared.json")
    BANK = PREPARED["tree_architectures"]
    with np.load(source / "run/student_data.npz") as packed:
        DATA = {name: torch.from_numpy(packed[name]) for name in packed.files}
    POOL = QueryPool(source / "run", PREPARED["metadata"], DATA["regular_x"].numpy(), DATA["regular_y"].numpy())
    rng = np.random.default_rng(DIAGNOSTIC_SEED)
    batches = [POOL.extended(rng) for _ in range(8192 // BATCH)]
    EXTENDED = tuple(torch.cat(parts) for parts in zip(*batches))


def training_data(group):
    ids = PREPARED["development_train_ids"] if group < 0 else PREPARED["formal_train_ids"][group]
    return (DATA["train_x"][ids].reshape(-1, 9), DATA["train_y"][ids].flatten(),
            DATA["train_teacher"][ids].flatten())


def predict(model, x):
    with torch.inference_mode():
        return torch.cat([model(batch).double() for batch in x.split(2048)])


def diagnostics(model, x, y, teacher, weights):
    nat = predict(model, x)
    q = predict(model, DATA["regular_x"])
    values = [(nat - y).square().mean().item(), (nat - teacher).square().mean().item(),
              (q - DATA["regular_y"]).square().mean().item()]
    ext_x, ext_y = EXTENDED
    extended_error = (predict(model, ext_x) - ext_y).square().mean().item() if weights[-1] else None
    total = sum(w * v for w, v in zip(weights, (*values, extended_error or 0)))
    return dict(zip(("true", "natural_teacher", "query_teacher", "extended_teacher", "objective"),
                    (*values, extended_error, total)))


def gradient_check(model, x, y, t):
    rng = np.random.default_rng(GRADIENT_SEED)
    ni, qi = rng.integers(len(x), size=BATCH), rng.integers(len(DATA["regular_x"]), size=BATCH)
    xn = x[ni].requires_grad_()
    xq = DATA["regular_x"][qi].requires_grad_()
    pn, pq = model(xn), model(xq)
    losses = [(pn - y[ni]).square().mean(), (pn - t[ni]).square().mean(),
              (pq - DATA["regular_y"][qi]).square().mean()]
    vectors, source_norms = [], []
    for i, loss in enumerate(losses):
        *grads, inputs = torch.autograd.grad(loss, (*model.parameters(), xn if i < 2 else xq), retain_graph=i == 0)
        vectors.append(torch.cat([g.flatten() for g in grads]).double())
        source_norms.append(inputs.double().square().mean(0).sqrt().tolist())
    norms = [v.norm().item() for v in vectors]
    cosines = [float(vectors[i] @ vectors[j]) / (norms[i] * norms[j]) if norms[i] and norms[j] else None
               for i, j in ((0, 1), (0, 2), (1, 2))]
    return {"norms": norms, "cosines": cosines, "source_gradient_rms": source_norms}


def checkpoint(folder, job):
    target = job.get("probe", "mixed")
    return folder / job["phase"] / (
        f'{job["family"]}-d{job["group"]}-s{job["seed"]}-{target}-{job["lr"]:g}-{job["decay"]:g}-{job["schedule"]}.pt'
    )


def fit(job, steps):
    start = perf_counter()
    x, y, t = training_data(job["group"])
    weights = training_weights(job)
    vx = DATA["validation_x"].reshape(-1, 9)
    vy = DATA["validation_y"].flatten()
    name, seed = job["family"], job["seed"]
    torch.manual_seed(seed)
    model = make_model(name, BANK)
    initial = model_hash(model)
    rng_n, rng_q = np.random.default_rng(seed + 13000), np.random.default_rng(seed + 22000)
    opt = torch.optim.AdamW(model.parameters(), lr=job["lr"], weight_decay=job["decay"])
    path = checkpoint(OUT, job)
    state = {"config": job, "initial_hash": initial, "step": 0, "history": [], "diagnostics": {},
             "gradients": {}, "sampling": {}, "run_seconds": 0.0, "best_val": None, "best_train": None}
    if path.exists():
        state = torch.load(path, weights_only=True, map_location="cpu")
        if state["config"] != job or state["initial_hash"] != initial or state["step"] > steps:
            raise ValueError(f"Checkpoint cannot be resumed: {path}")
        model.load_state_dict(state["weights"])
        opt.load_state_dict(state["optimizer"])
        rng_n.bit_generator.state, rng_q.bit_generator.state = state["rng_n"], state["rng_q"]
    previous = state["step"]
    last_lr = learning_rate(job, previous + 1)
    for group in opt.param_groups:
        group["lr"] = last_lr
    if not previous:
        state["gradients"]["0"] = gradient_check(model, x, y, t)
    timed_from = start
    for step in range(previous + 1, steps + 1):
        lr = learning_rate(job, step)
        if lr != last_lr:
            for group in opt.param_groups:
                group["lr"] = lr
            last_lr = lr
        ni = rng_n.integers(len(x), size=BATCH)
        if weights[-1]:
            xq, tq = POOL.extended(rng_q)
            query_ids = None
        elif weights[2]:
            query_ids = rng_q.integers(len(DATA["regular_x"]), size=BATCH)
            xq, tq = DATA["regular_x"][query_ids], DATA["regular_y"][query_ids]
        if step == 1:
            state["sampling"]["first_natural"] = ni.tolist()
            state["sampling"]["first_query"] = query_ids.tolist() if weights[2] and not weights[-1] else None
        opt.zero_grad(set_to_none=True)
        if (weights[0] or weights[1]) and (weights[2] or weights[3]):
            pn, pq = model(torch.cat((x[ni], xq))).split(BATCH)
            loss = weights[0] * F.mse_loss(pn, y[ni]) + weights[1] * F.mse_loss(pn, t[ni])
            loss = loss + (weights[2] + weights[3]) * F.mse_loss(pq, tq)
        elif weights[2]:
            loss = F.mse_loss(model(xq), tq)
        else:
            out = model(x[ni])
            loss = weights[0] * F.mse_loss(out, y[ni]) + weights[1] * F.mse_loss(out, t[ni])
        loss.backward()
        opt.step()
        if step == previous + 1:
            timed_from = perf_counter()
        if step % 500:
            continue
        risk = (predict(model, vx) - vy).square().mean().sqrt().item()
        if not math.isfinite(risk) or not math.isfinite(loss.item()):
            raise RuntimeError(f"Non-finite loss for {job} at {step}")
        state["history"].append([step, risk, loss.item()])
        if state["best_val"] is None or risk < state["best_val"]["value"]:
            state["best_val"] = {"step": step, "value": risk, "weights": copy.deepcopy(model.state_dict()),
                                 "diagnostics": diagnostics(model, x, y, t, weights)}
        if step == steps or step % 5000 == 0 or 30_000 < step <= 40_000 or 70_000 < step <= 80_000:
            diag = diagnostics(model, x, y, t, weights)
            if not all(math.isfinite(v) for v in diag.values() if v is not None):
                raise ValueError(f"Non-finite full diagnostic for {job} at {step}")
            state["diagnostics"][str(step)] = diag
            if state["best_train"] is None or diag["objective"] < state["best_train"]["value"]:
                state["best_train"] = {"step": step, "value": diag["objective"], "diagnostics": diag,
                                       "weights": copy.deepcopy(model.state_dict())}
        if step in (5000, 20_000, steps):
            state["gradients"][str(step)] = gradient_check(model, x, y, t)
        if step == steps or step % 2500 == 0:
            if any(int(entry["step"].item()) != step for entry in opt.state.values()):
                raise RuntimeError(f"Optimizer update count differs from recorded step {step}.")
            state.update(step=step, weights=model.state_dict(), optimizer=opt.state_dict(),
                         rng_n=rng_n.bit_generator.state, rng_q=rng_q.bit_generator.state,
                         update_count=step)
            saved = {**state, "run_seconds": state["run_seconds"] + perf_counter() - start}
            atomic_save(path, saved)
    state["run_seconds"] += perf_counter() - start
    metrics = {k: {key: v for key, v in state[k].items() if key != "weights"} for k in ("best_val", "best_train")}
    return {
        **job, **metrics, "initial_hash": initial, "step": steps, "update_count": state["update_count"],
        "history": state["history"], "diagnostics": state["diagnostics"], "gradients": state["gradients"],
        "sampling": state["sampling"], "executed_updates": steps - previous, "run_seconds": state["run_seconds"],
        "update_seconds_after_warmup": perf_counter() - timed_from if previous < steps else 0.0,
        "file": str(path.relative_to(OUT)), "sha256": sha256(path), "threads": torch.get_num_threads(),
        "peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024),
    }


def jobs_for_development(families):
    return [{"phase": "development", "family": family, "seed": 900, "group": -1,
             "lr": lr, "decay": decay, "schedule": schedule}
            for lr, decay, schedule in SETTINGS for family in families]


def batch(source, output, jobs, steps, workers):
    started = perf_counter()
    for name in {job["phase"] for job in jobs}:
        (output / name).mkdir(exist_ok=True)
    with ProcessPoolExecutor(min(workers, len(jobs)), mp_context=get_context("spawn"),
                             initializer=setup, initargs=(source, output)) as pool:
        future_map = {pool.submit(fit, job, steps): index for index, job in enumerate(jobs)}
        results = [None] * len(jobs)
        for future in as_completed(future_map):
            result = future.result()
            results[future_map[future]] = result
            print(result["phase"], result["family"], result["group"], result["seed"],
                  result["lr"], result["decay"], result["schedule"], result["step"],
                  f'{result["run_seconds"]:.1f}s', flush=True)
    return results, perf_counter() - started


def paired_rows(rows):
    for names in (A4, TREES):
        pairing = [row for row in rows if row["family"] in names]
        if len({row["initial_hash"] for row in pairing}) != 1:
            raise ValueError("Matched initial weights disagree.")
    if len({tuple(row["sampling"]["first_natural"]) for row in rows}) != 1:
        raise ValueError("Matched natural sample order disagrees.")
    same_queries = [row["sampling"]["first_query"] for row in rows if row["sampling"]["first_query"] is not None]
    if len(set(map(tuple, same_queries))) > 1:
        raise ValueError("Matched query sample order disagrees.")


def recent_improvement(row):
    stop = row["step"]
    training = row["diagnostics"]
    before = [training[str(step)]["objective"] for step in range(stop - 9500, stop - 4999, 500)]
    after = [training[str(step)]["objective"] for step in range(stop - 4500, stop + 1, 500)]
    val = {step: value for step, value, _ in row["history"]}
    first = np.mean([val[step] for step in range(stop - 9500, stop - 4999, 500)])
    last = np.mean([val[step] for step in range(stop - 4500, stop + 1, 500)])
    relative = float(1 - np.mean(after) / np.mean(before))
    drop = float(first - last)
    return {"relative_training_drop": relative, "validation_drop": drop, "trigger": relative > 0.05 or drop > 0.005}


def selected(rows):
    return {name: min((row for row in rows if row["family"] == name), key=lambda row: row["best_val"]["value"])
            for name in FAMILIES}


def job_config(row):
    return {k: row[k] for k in ("phase", "family", "seed", "group", "lr", "decay", "schedule")}


def pilot(source, output, recovery, workers):
    started = perf_counter()
    torch.set_num_threads(1)
    audit = run_audit(source, recovery)
    jobs = [{"phase": "pilot", "family": n, "seed": 900, "group": -1,
             "lr": 0.001, "decay": 0.0001, "schedule": "C"} for n in FAMILIES]
    first, _ = batch(source, output, jobs, 500, workers)
    paired_rows(first)
    resumed, _ = batch(source, output, [jobs[5]], 1000, workers)
    one, _ = batch(source, output, [{**jobs[5], "phase": "pilot_single"}], 1000, workers)
    saved = [torch.load(checkpoint(output, job), weights_only=True, map_location="cpu")
             for job in (jobs[5], {**jobs[5], "phase": "pilot_single"})]
    same_weights = all(torch.equal(value, saved[1]["weights"][key]) for key, value in saved[0]["weights"].items())
    if (resumed[0]["history"] != one[0]["history"] or resumed[0]["executed_updates"] != 500
            or resumed[0]["best_val"] != one[0]["best_val"] or not same_weights
            or any(saved[0][key] != saved[1][key] for key in ("rng_n", "rng_q"))):
        raise RuntimeError("Interrupted and uninterrupted pilot results disagree.")
    dump_json(output / "pilot.json", {"audit": audit, "first": first, "resume_verified": True,
                                      "seconds": perf_counter() - started})


def decide(source, output, workers, extend):
    rows = [row for stage in ("a4", "trees") for row in read(output / f"development_{stage}.json")["fits"]]
    if len(rows) != 96:
        raise ValueError("All 96 registered configurations must complete.")
    initial = selected(rows)
    window = {name: recent_improvement(row) for name, row in initial.items()}
    triggers = [name for name in FAMILIES if window[name]["trigger"]]
    dump_json(output / "extension_decision.json", {"at_40000": window, "triggers": triggers})
    steps = BUDGET
    if triggers:
        if not extend:
            return
        steps *= 2
        extended, elapsed = batch(source, output, [job_config(row) for row in initial.values()], steps, workers)
        dump_json(output / "development_extension.json", {"fits": extended, "seconds": elapsed})
        winners = {row["family"]: row for row in extended}
    else:
        winners = initial
    reference = winners["A4-Q"]["best_val"]["diagnostics"]
    trigger_diagnostics = {}
    for family in ("S-plain", "S-skip"):
        errors = winners[family]["best_val"]["diagnostics"]
        for key in ("natural_teacher", "query_teacher"):
            a, b = math.sqrt(errors[key]), math.sqrt(reference[key])
            trigger_diagnostics[f"{family}/{key}"] = {"nrmse": a, "control": b,
                                                       "trigger": a - b >= max(0.020, b * 0.10)}
    lock = {
        "steps": steps, "selected": {name: job_config(row) for name, row in winners.items()},
        "ordinary_control": min(A4, key=lambda name: winners[name]["best_val"]["value"]),
        "diagnostic_triggers": trigger_diagnostics, "budget_still_improving": {
            name: recent_improvement(row) for name, row in winners.items()},
        "evaluation_code_sha256": sha256(Path(__file__).with_name("mfe_failure_evaluate.py")),
        "training_code_sha256": sha256(Path(__file__)),
        "diagnostic_seed": DIAGNOSTIC_SEED, "gradient_seed": GRADIENT_SEED,
    }
    dump_json(output / "locked.json", lock)
    dump_json(output / "development_selected.json", winners)


def run_locked(source, output, workers, stage):
    lock = read(output / "locked.json")
    if lock["training_code_sha256"] != sha256(Path(__file__)):
        raise ValueError("Training code differs from the locked entry point.")
    settings = lock["selected"]
    if stage == "probe":
        triggered = any(r["trigger"] for r in lock["diagnostic_triggers"].values())
        rows, seconds = ([], 0.0)
        if triggered:
            jobs = [{**settings[n], "phase": "probe", "probe": target, "seed": seed}
                    for target, seed, n in product(PROBES, (901, 902), PROBE_FAMILIES)]
            rows, seconds = batch(source, output, jobs, BUDGET, workers)
        dump_json(output / "probes.json", {"triggered": triggered, "fits": rows, "seconds": seconds})
        return
    probes = read(output / "probes.json")
    if len(probes["fits"]) != (20 if probes["triggered"] else 0):
        raise ValueError("The registered single-objective stage is incomplete.")
    jobs = [{**settings[n], "phase": "formal", "group": group, "seed": seed}
            for group, seed, n in product(range(5), INIT_SEEDS, FAMILIES)]
    rows, seconds = batch(source, output, jobs, lock["steps"], workers)
    for group, seed in product(range(5), INIT_SEEDS):
        paired_rows([r for r in rows if r["group"] == group and r["seed"] == seed])
    dump_json(output / "formal.json", {"fits": rows, "seconds": seconds, "locked_sha256": sha256(output / "locked.json")})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("audit", "pilot", "a4", "trees", "decide", "extend", "probe", "formal"))
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--recovery", type=Path, default=Path("recovery"))
    p.add_argument("--output", type=Path, default=Path("run"))
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    a.output.mkdir(exist_ok=True, parents=True)
    if a.stage == "audit":
        torch.set_num_threads(1)
        dump_json(a.output / "local_audit.json", run_audit(a.source, a.recovery))
    elif a.stage == "pilot":
        pilot(a.source, a.output, a.recovery, a.workers)
    else:
        if not read(a.output / "pilot.json")["resume_verified"]:
            raise ValueError("Pilot has not passed.")
        if a.stage in ("a4", "trees"):
            families = A4 if a.stage == "a4" else TREES
            rows, seconds = batch(a.source, a.output, jobs_for_development(families), BUDGET, a.workers)
            dump_json(a.output / f"development_{a.stage}.json", {"fits": rows, "seconds": seconds})
        elif a.stage in ("decide", "extend"):
            decide(a.source, a.output, a.workers, extend=a.stage == "extend")
        else:
            run_locked(a.source, a.output, a.workers, a.stage)


if __name__ == "__main__":
    main()
