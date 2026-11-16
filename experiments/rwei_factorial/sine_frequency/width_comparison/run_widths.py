"""Compare tanh MLP widths on the original paired sine-frequency designs."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
import hashlib
import json
import multiprocessing
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import run_frequency as original

import numpy as np

common = original.previous
WIDTHS = (32, 64, 128)
NEW_WIDTHS = WIDTHS[1:]
SEEDS = original.SEEDS
FREQUENCIES = original.FREQUENCIES
CONFIGS = {width: dict(original.BASE_CONFIG, hidden_units=width) for width in WIDTHS}
OLD_PRIMARY = HERE.parent / "results" / "primary" / "records.json"
SMOKE_SEED = 58000
SMOKE_FREQUENCY = 8
TOLERANCE = 1e-7
DESIGN_HASH_KEYS = ("shared_arrays_sha256", "weights_sha256")


def parameter_count(width):
    return width**2 + 5 * width + 1


def fit_mlp(x, y, seed, width):
    """Use the original training loop, varying only the hidden layer width."""
    import torch

    config = CONFIGS[width]
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    x, y = np.asarray(x, dtype=np.float32), np.asarray(y, dtype=np.float32).reshape(-1, 1)
    x_mean, y_mean = x.mean(axis=0), y.mean()
    x_scale, y_scale = x.std(axis=0), y.std()
    x_tensor = torch.from_numpy((x - x_mean) / x_scale)
    y_tensor = torch.from_numpy((y - y_mean) / y_scale)
    model = torch.nn.Sequential(
        torch.nn.Linear(2, width), torch.nn.Tanh(),
        torch.nn.Linear(width, width), torch.nn.Tanh(),
        torch.nn.Linear(width, 1),
    )
    actual_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if actual_count != parameter_count(width):
        raise ValueError(f"Unexpected parameter count for width {width}: {actual_count}")
    optimizer = torch.optim.Adam(model.parameters(), lr=config["lr"], weight_decay=config["weight_decay"])
    generator = torch.Generator().manual_seed(seed + 40_009)
    for _ in range(config["epochs"]):
        permutation = torch.randperm(len(x), generator=generator)
        for batch in permutation.split(config["batch_size"]):
            optimizer.zero_grad(set_to_none=True)
            loss = (model(x_tensor[batch]) - y_tensor[batch]).square().mean()
            loss.backward()
            optimizer.step()

    model.eval()

    def predict(values):
        values = np.asarray(values, dtype=np.float32)
        standardized = torch.from_numpy((values - x_mean) / x_scale)
        with torch.no_grad():
            prediction = model(standardized).numpy().ravel()
        return prediction.astype(float) * y_scale + y_mean

    return predict, actual_count


def compute_case(seed, width, frequency, design):
    started = time.monotonic()
    x_obs, e_obs, x_do, e_do, x_test = design
    f_obs = original.signal(x_obs, frequency)
    f_do = original.signal(x_do, frequency)
    y_obs = f_obs + common.SIGMA * e_obs

    fit_started = time.monotonic()
    predict, actual_count = fit_mlp(x_obs, y_obs, seed, width)
    fit_seconds = time.monotonic() - fit_started
    fhat_do = predict(x_do)
    output = {
        "parameter_count": actual_count,
        "mlp": asdict(common.readout(fhat_do + common.SIGMA * e_do)),
        "mlp_design": asdict(common.readout(fhat_do, width=common.SIGMA)),
        "target_function_rmse": common._rmse(fhat_do - f_do),
        "observational_function_rmse": common._rmse(predict(x_test) - original.signal(x_test, frequency)),
        "predicted_target_signal_variance": float(fhat_do.var()),
        "fit_seconds": fit_seconds,
    }
    output["elapsed_seconds"] = time.monotonic() - started
    return output


def design_keys(seed, design):
    weights = common.weight_ratio(design[0], seed)
    return {
        "shared_arrays_sha256": common._array_digest(*design),
        "weights_sha256": common._array_digest(weights),
    }


def verify_design(seed, computed, expected):
    if any(expected[key] != value for key, value in computed.items()):
        raise ValueError(f"Design or weights differ from the original primary run on seed {seed}.")


def run_seed(seed, width, provenance, expected_design, frequencies):
    started = time.monotonic()
    design = original.shared_design(seed)
    keys = design_keys(seed, design)
    if expected_design is not None:
        verify_design(seed, keys, expected_design)
    cases = {str(k): compute_case(seed, width, k, design) for k in frequencies}
    return {
        "seed": seed,
        "width": width,
        "configuration": CONFIGS[width],
        "source_sha256": provenance,
        **keys,
        "phase_zero": cases,
        "elapsed_seconds": time.monotonic() - started,
    }


def load_baseline():
    data = json.loads(OLD_PRIMARY.read_text())
    if (
        tuple(item["seed"] for item in data["records"]) != SEEDS
        or tuple(data["primary_frequencies"]) != FREQUENCIES
        or data["base_config"] != CONFIGS[32]
    ):
        raise ValueError("Cached primary run differs in seeds, frequencies, or width-32 configuration.")
    expected = {
        "stage": "primary", "n_observed": common.N, "n_intervention": common.N,
        "latent_rho": common.RHO, "known_noise_sigma": common.SIGMA, "knn_k": common.K,
        "bandwidth": common.BANDWIDTH, "information_unit": "bits",
    }
    if any(data[key] != value for key, value in expected.items()):
        raise ValueError("Cached primary run differs in experimental controls.")
    for label, sha256 in data["source_sha256"].items():
        file = HERE.parent.parent / label
        if hashlib.sha256(file.read_bytes()).hexdigest() != sha256:
            raise ValueError(f"Original source or protocol hash mismatch: {file}")
    for item in data["records"]:
        if tuple(map(int, item["phase_zero"])) != FREQUENCIES:
            raise ValueError(f"Incomplete original frequencies for seed {item['seed']}.")
    return data


def metadata(baseline):
    current = original.metadata()
    if current["runtime"] != baseline["runtime"]:
        raise ValueError("Runtime differs from the cached primary run.")
    if abs(current["truth"]["ei_bits"] - baseline["truth"]["ei_bits"]) > TOLERANCE:
        raise ValueError("Recomputed population EI differs from cached truth.")
    files = (Path(__file__).resolve(), HERE / "PROTOCOL.md", OLD_PRIMARY)
    provenance = {
        **current["source_sha256"],
        **{str(file.relative_to(HERE.parent.parent)): hashlib.sha256(file.read_bytes()).hexdigest() for file in files},
    }
    return {
        **current,
        "source_sha256": provenance,
        "configs": {str(width): CONFIGS[width] for width in WIDTHS},
        "parameter_counts": {str(width): parameter_count(width) for width in WIDTHS},
        "evaluation_seeds": SEEDS,
    }


def smoke(meta, baseline, workers):
    output = HERE / "results" / "smoke.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    expected = baseline["records"][0]
    if expected["seed"] != SMOKE_SEED:
        raise ValueError("Choose the declared existing smoke seed.")
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=workers, mp_context=context) as pool:
        comparison = pool.submit(
            run_seed, SMOKE_SEED, 32, meta["source_sha256"], expected, (SMOKE_FREQUENCY,),
        )
        probes = {
            width: pool.submit(run_seed, 59000, width, meta["source_sha256"], None, (8, 16))
            for width in NEW_WIDTHS
        }
        matched = comparison.result()
        test_cases = {width: future.result() for width, future in probes.items()}

    actual = matched["phase_zero"][str(SMOKE_FREQUENCY)]
    cached = expected["phase_zero"][str(SMOKE_FREQUENCY)]
    deltas = {key: abs(actual[key]["ei_bits"] - cached[key]["ei_bits"]) for key in ("mlp", "mlp_design")}
    for key in ("target_function_rmse", "observational_function_rmse", "predicted_target_signal_variance"):
        deltas[key] = abs(actual[key] - cached[key])
    if max(deltas.values()) > TOLERANCE:
        raise ValueError(f"Width-32 cache compatibility check failed: {deltas}")
    common._write_json(output, {
        "source_sha256": meta["source_sha256"],
        "compatibility_tolerance": TOLERANCE,
        "width_32_differences": deltas,
        "width_32_case": matched,
        "new_width_probes": test_cases,
        "passed": True,
    })
    for width, case in test_cases.items():
        fits = [result["fit_seconds"] for result in case["phase_zero"].values()]
        print(f"Smoke width {width}: cold {fits[0]:.2f}s, warm {fits[1]:.2f}s", flush=True)
    print(f"Width-32 match max difference: {max(deltas.values()):.3g}", flush=True)


def validate_checkpoint(record, seed, width, expected, provenance):
    if (
        record["seed"] != seed or record["width"] != width
        or record["source_sha256"] != provenance
        or record["configuration"] != CONFIGS[width]
        or tuple(map(int, record["phase_zero"])) != FREQUENCIES
        or any(case["parameter_count"] != parameter_count(width) for case in record["phase_zero"].values())
    ):
        raise ValueError(f"Invalid checkpoint for seed {seed}, width {width}.")
    verify_design(seed, {key: record[key] for key in DESIGN_HASH_KEYS}, expected)


def execute(meta, baseline, workers):
    started = time.monotonic()
    provenance = meta["source_sha256"]
    smoke_result = json.loads((HERE / "results" / "smoke.json").read_text())
    if not smoke_result["passed"] or smoke_result["source_sha256"] != provenance:
        raise ValueError("Run a matching, successful smoke check before evaluation.")
    output = HERE / "results" / "evaluation"
    output.mkdir(parents=True, exist_ok=True)
    metadata_path = output / "metadata.json"
    if metadata_path.exists() and json.loads(metadata_path.read_text())["source_sha256"] != provenance:
        raise ValueError("Source or protocol changed since evaluation began.")
    common._write_json(metadata_path, meta)
    expected = {item["seed"]: item for item in baseline["records"]}
    pending = []
    results = {}
    for seed in SEEDS:
        for width in NEW_WIDTHS:
            checkpoint = output / f"{seed}_w{width}.json"
            if checkpoint.exists():
                record = json.loads(checkpoint.read_text())
                validate_checkpoint(record, seed, width, expected[seed], provenance)
                results[(seed, width)] = record
            else:
                pending.append((seed, width))

    if pending:
        context = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(max_workers=workers, mp_context=context) as pool:
            jobs = {
                pool.submit(run_seed, seed, width, provenance, expected[seed], FREQUENCIES): (seed, width)
                for seed, width in pending
            }
            for future in as_completed(jobs):
                seed, width = jobs[future]
                result = future.result()
                validate_checkpoint(result, seed, width, expected[seed], provenance)
                common._write_json(output / f"{seed}_w{width}.json", result)
                results[(seed, width)] = result
                print(f"Seed {seed}, width {width}: {result['elapsed_seconds']:.1f}s", flush=True)
    common._write_json(output / "records.json", {
        **meta,
        "records": [results[(seed, width)] for seed in SEEDS for width in NEW_WIDTHS],
        "wall_seconds": time.monotonic() - started,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("smoke", "evaluation"))
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=4)
    args = parser.parse_args()
    baseline = load_baseline()
    meta = metadata(baseline)
    if args.stage == "smoke":
        smoke(meta, baseline, args.workers)
    else:
        execute(meta, baseline, args.workers)
