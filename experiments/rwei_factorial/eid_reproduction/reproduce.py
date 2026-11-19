"""Re-run only the two plotted panels, with the EI readouts in eid 0.3.1."""

import argparse
import importlib.metadata
import json
import os
import platform
import sys
from pathlib import Path

import numpy as np

import eid

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
LEFT_RHOS = (0.0, 0.15, 0.3, 0.5, 0.7, 0.8, 0.9)
LEFT_SEEDS = tuple(range(20000, 20030))
RIGHT_SEEDS = tuple(range(58000, 58060))
WIDTHS = (32, 64, 128)
FREQUENCIES = tuple(range(1, 13)) + (16,)
PRIOR = eid.UniformBox([[-1, 1], [-1, 1]])
BIT_TOLERANCE = 1e-10  # Same-array reader parity only, not cross-platform training parity.


def runtime():
    return {
        "eid": eid.__version__,
        "python": platform.python_version(),
        "platform": platform.platform(),
        **{p: importlib.metadata.version(p) for p in ("numpy", "scipy", "torch")},
    }


def check_parity(a, b):
    gap = abs(float(a) - float(b))
    if not np.isfinite(gap) or gap > BIT_TOLERANCE:
        raise RuntimeError(f"New/legacy readout mismatch: {a} versus {b} bits.")
    return gap


def left(seed, rhos):
    sys.path.insert(0, str(ROOT / "noise_curve"))
    import run as legacy

    n = 8000
    opts = {"degree": 5, "joint_order": "source_first"}
    xd = np.random.default_rng(seed + 10009).uniform(-1, 1, (n, 2))
    eps = np.random.default_rng(seed + 20011).normal(size=n)
    rows = {}
    for rho in rhos:
        x, y = legacy.samples(n, rho, seed, "original")
        w = legacy.old.estimate_product_density_ratio_knn(x, k=20, seed=seed)
        rw = eid.estimate_ei(
            x,
            y,
            intervention=PRIOR,
            estimator="rw_ei",
            estimator_options={**opts, "sample_weight": w, "assume_identified": True},
            unit="bits",
        ).value
        mi = eid.estimate_mi(x, y, estimator_options=opts, unit="bits").value
        cfg = legacy.old.ExperimentConfig(
            n_samples=n, rho=rho, seeds=(seed,), intervention_samples=n, mlp_epochs=120
        )
        fit = legacy.old._fit_mlp(x, y, cfg, seed=seed)
        yd = (fit.predict(xd) + fit.residual_sd * eps).reshape(-1, 1)
        mlp = eid.estimate_ei(xd, yd, intervention=PRIOR, estimator_options=opts, unit="bits").value
        gaps = {
            "rw": check_parity(rw, legacy.old._tm_ei(x, y, degree=5, sample_weight=w)["mi_hat"]),
            "observed": check_parity(mi, legacy.old._tm_ei(x, y, degree=5)["mi_hat"]),
            "mlp_original": check_parity(mlp, legacy.old._tm_ei(xd, yd, degree=5)["mi_hat"]),
        }
        rows[str(rho)] = {"estimates": {"rw": rw, "observed": mi, "mlp_original": mlp}, "reader_delta": gaps}
    return rows


def marginal(x, centers, noise_std, width, weights=None):
    opts = {"response_noise_std": noise_std, "bandwidth": width}
    estimator = "tm_marginal"
    if weights is not None:
        estimator = "rw_ei"
        opts.update(readout="marginal_tm", sample_weight=weights, assume_identified=True)
    value = eid.estimate_ei(
        x, centers, intervention=PRIOR, estimator=estimator, estimator_options=opts, unit="bits"
    )
    d = value.diagnostics
    return {
        "ei_bits": value.value,
        "mass_error": d["mass_error"],
        "map_density_error": d["map_density_error"],
        "map_mean": d["map_mean"],
        "map_second_moment": d["map_second_moment"],
        "grid_error_bits": d["grid_error"],
    }


def right(seed, width, frequencies):
    sys.path.insert(0, str(ROOT / "sine_frequency" / "width_comparison"))
    from run_widths import common, fit_mlp, original, parameter_count

    design = original.shared_design(seed)
    x, eps, xd, ed, xt = design
    weights = common.weight_ratio(x, seed)
    cases = {}
    for k in frequencies:
        f = original.signal(x, k)
        true_target = original.signal(xd, k)
        y = f + common.SIGMA * eps
        if width == 32:
            predict, parameters = common.fit_mlp(x, y, seed), parameter_count(width)
        else:
            predict, parameters = fit_mlp(x, y, seed, width)
        mean = predict(xd)
        response = mean + common.SIGMA * ed
        mlp = marginal(xd, response, common.SIGMA, common.BANDWIDTH)
        mlp_design = marginal(xd, mean, common.SIGMA, common.SIGMA)
        row = {
            "parameter_count": parameters,
            "mlp": mlp,
            "mlp_design": mlp_design,
            "target_function_rmse": common._rmse(mean - true_target),
            "observational_function_rmse": common._rmse(predict(xt) - original.signal(xt, k)),
            "predicted_target_signal_variance": float(mean.var()),
            "reader_delta": {
                "mlp": check_parity(mlp["ei_bits"], common.readout(response).ei_bits),
                "mlp_design": check_parity(
                    mlp_design["ei_bits"], common.readout(mean, width=common.SIGMA).ei_bits
                ),
            },
        }
        if width == 32:
            row["rw"] = marginal(x, y, common.SIGMA, common.BANDWIDTH, weights)
            row["rw_design"] = marginal(x, f, common.SIGMA, common.SIGMA, weights)
            row["reader_delta"].update(
                rw=check_parity(row["rw"]["ei_bits"], common.readout(y, weights).ei_bits),
                rw_design=check_parity(
                    row["rw_design"]["ei_bits"], common.readout(f, weights, common.SIGMA).ei_bits
                ),
            )
        cases[str(k)] = row
    return {
        "phase_zero": cases,
        "shared_arrays_sha256": common._array_digest(*design),
        "weights_sha256": common._array_digest(weights),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--task", required=True, type=int)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    env = runtime()
    assert env["eid"] == "0.3.1", env
    assert 0 <= a.task < len(LEFT_SEEDS) + len(RIGHT_SEEDS) * len(WIDTHS)
    if a.task < len(LEFT_SEEDS):
        seed = LEFT_SEEDS[a.task]
        row = {"panel": "copula", "seed": seed, "cases": left(seed, (0.9,) if a.smoke else LEFT_RHOS)}
    else:
        index, width = divmod(a.task - len(LEFT_SEEDS), len(WIDTHS))
        seed = RIGHT_SEEDS[index]
        row = {
            "panel": "frequency",
            "seed": seed,
            "width": WIDTHS[width],
            **right(seed, WIDTHS[width], (1, 8, 16) if a.smoke else FREQUENCIES),
        }
    result = {"task": a.task, "smoke": a.smoke, "runtime": env, **row}
    a.output.parent.mkdir(parents=True, exist_ok=True)
    tmp = a.output.with_suffix(".tmp")
    tmp.write_text(json.dumps(result, allow_nan=False, indent=2))
    os.replace(tmp, a.output)
    print(f"Verified fixed-array readout parity for task {a.task}")


if __name__ == "__main__":
    main()
