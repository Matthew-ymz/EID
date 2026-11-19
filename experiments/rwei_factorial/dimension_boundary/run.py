"""Paired simulations for the EID RW-EI dimension benchmark."""

import argparse
import hashlib
import json
import math
import platform
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np
import scipy
from scipy.special import j0, ndtr, xlogy

import eid
from eid import EstimatorConfig, UniformBox, estimate_ei, estimate_mi
from eid.estimators.api import _reweighted_samples
from eid.estimators.marginal import marginal_gaussian_ei
from eid.estimators.transport_map import _polynomial_design, _polynomial_exponents, _weighted_variance


DIMENSIONS = (2, 4, 8, 16, 32)
SAMPLE_SIZES = (2000, 8000)
LAWS = ("matched", "first_pair", "all_pairs")
FUNCTIONS = ("sum", "difference", "sine_1", "sine_8", "dense", "null", "weak", "single")
METHODS = ("knn", "known", "direct")
READERS = ("marginal", "polynomial")
SIGMA = 0.3
RHO = 0.8
SYN_TOL = 1e-8  # bits
ERROR_LIMIT = 0.05  # bits
SIGN_THRESHOLD = 0.01  # bits, operational flag for raw EI
HOLE_MASS = 1 / 16
POLY_OPTIONS = dict(degree=3, joint_order="source_first", ridge=1e-6, min_scale=1e-8)


def hole(x):
    return (x[:, 0] > 0.5) & (x[:, 1] < -0.5)


def response(x, name):
    match name:
        case "sum":
            return 0.8 * (x[:, 0] + x[:, 1])
        case "difference":
            return 0.8 * (x[:, 0] - x[:, 1])
        case "sine_1" | "sine_8":
            frequency = 1 if name == "sine_1" else 8
            return 0.8 * np.sin(frequency * np.pi * x[:, :2]).sum(axis=1)
        case "dense":
            return 0.8 * np.sqrt(2 / x.shape[1]) * x.sum(axis=1)
        case "weak":
            return 0.08 * x[:, 0]
        case "single":
            return 0.8 * x[:, 0]
        case "null":
            return np.zeros(len(x))
        case "hole_signal":
            return 2.0 * hole(x)
    raise ValueError(f"Unknown function: {name}")


def reference_bits(name, dimension, *, half_width=12, points=4096):
    """Invert the known scalar output characteristic function and integrate its entropy."""
    step = 2 * half_width / points
    t = 2 * np.pi * np.fft.rfftfreq(points, step)
    match name:
        case "sum" | "difference":
            phi = np.sinc(0.8 * t / np.pi) ** 2
        case "sine_1" | "sine_8":
            phi = j0(0.8 * t) ** 2
        case "dense":
            phi = np.sinc(0.8 * np.sqrt(2 / dimension) * t / np.pi) ** dimension
        case "weak" | "single":
            scale = 0.08 if name == "weak" else 0.8
            phi = np.sinc(scale * t / np.pi)
        case "null":
            phi = np.ones_like(t)
        case "hole_signal":
            phi = (1 - HOLE_MASS) + HOLE_MASS * np.exp(-2j * t)
        case _:
            raise ValueError(f"Unknown function: {name}")
    density = np.fft.irfft(phi * np.exp(-0.5 * (SIGMA * t) ** 2), n=points) / step
    if density.min() < -1e-12 or abs(density.sum() * step - 1) > 1e-10:
        raise ArithmeticError("Reference density failed numerical checks.")
    density = np.maximum(density, 0)  # discard roundoff at the density's zero tail
    entropy = -step * xlogy(density, density).sum()
    return float((entropy - 0.5 * np.log(2 * np.pi * np.e * SIGMA**2)) / np.log(2))


def weight_oracle(z, law):
    pair_count = {"matched": 0, "first_pair": 1, "all_pairs": z.shape[1] // 2}[law]
    u = z[:, : 2 * pair_count : 2]
    v = z[:, 1 : 2 * pair_count : 2]
    log_copula = -0.5 * np.log1p(-RHO**2) + (
        2 * RHO * u * v - RHO**2 * (u**2 + v**2)
    ) / (2 * (1 - RHO**2))
    log_ratio = -log_copula.sum(axis=1)
    return np.exp(log_ratio - log_ratio.max())


def observation(base, law):
    if law == "support_hole":
        x = 2 * ndtr(base) - 1
        return x[~hole(x)], None
    z = base.copy()
    pair_count = {"matched": 0, "first_pair": 1, "all_pairs": z.shape[1] // 2}[law]
    left = z[:, : 2 * pair_count : 2]
    right = z[:, 1 : 2 * pair_count : 2]
    right[:] = RHO * left + np.sqrt(1 - RHO**2) * right
    return 2 * ndtr(z) - 1, weight_oracle(z, law)


def streams(seed, dimension, count):
    obs_rng, direct_rng, noise_rng, weights_rng = [
        np.random.default_rng(stream) for stream in np.random.SeedSequence(seed).spawn(4)
    ]
    # Draw each column's entire stream at a fixed length so N and d use nested samples.
    base = obs_rng.standard_normal((dimension, 40000)).T[: min(40000, 2 * count)]
    direct = direct_rng.uniform(-1, 1, (dimension, 40000)).T[:count]
    noise = noise_rng.normal(0, SIGMA, count)
    weight_seed = int(weights_rng.integers(0, 2**31))
    return base, direct, noise, weight_seed


def prepare(x, noise, intervention, options):
    groups = tuple((i,) for i in range(x.shape[1]))
    config = EstimatorConfig("rw_ei", options)
    data, eps, fit, diagnostics = _reweighted_samples(x, noise[:, None], intervention, groups, config)
    return data, eps[:, 0], fit.options["sample_weight"], diagnostics


def polynomial(x, targets, weights):
    """Reuse the default scalar TM regressions across targets with the same inputs."""
    weight = np.full(len(x), 1 / len(x)) if weights is None else weights / weights.sum()
    floor = POLY_OPTIONS["min_scale"]
    scale = np.sqrt(_weighted_variance(x, weight))
    design = _polynomial_design(
        x, exponents=_polynomial_exponents(x.shape[1], POLY_OPTIONS["degree"]),
        mean=weight @ x, scale=np.where(scale > floor, scale, 1),
    )
    weighted = (weight * len(x))[:, None] * design
    gram = design.T @ weighted
    diagonal = np.diag_indices_from(gram)
    gram[diagonal[0][1:], diagonal[1][1:]] += POLY_OPTIONS["ridge"]
    coef = np.linalg.solve(gram, design.T @ ((weight * len(x))[:, None] * targets))
    residual = targets - design @ coef
    marginal = targets - weight @ targets

    def gaussian_score(errors):
        sigma = np.maximum(np.sqrt(_weighted_variance(errors, weight)), floor)
        return -np.log(sigma) - 0.5 * (weight @ (errors / sigma) ** 2)

    # The source factors cancel exactly between the source-first joint and source TM.
    return (gaussian_score(residual) - gaussian_score(marginal)) / np.log(2)


def evaluate(dataset, reader, names):
    x, noise, weights, _ = dataset
    targets = np.column_stack([response(x, name) + noise for name in names])
    if reader == "marginal":
        results = {}
        for index, name in enumerate(names):
            try:
                result = marginal_gaussian_ei(targets[:, index : index + 1], response_noise_std=SIGMA,
                                              sample_weight=weights, unit="bits")
                if not math.isfinite(result.value):
                    raise ArithmeticError("Non-finite EI.")
                results[name] = {"status": "ok", "ei_bits": result.value}
            except (ValueError, ArithmeticError) as error:
                results[name] = {"status": "failed", "message": str(error)}
        return results
    try:
        values = polynomial(x, targets, weights)
        xi_names = [name for name in names if name in ("single", "sum")]
        xi_targets = targets[:, [names.index(name) for name in xi_names]]
        single_values = np.array([
            polynomial(x[:, i : i + 1], xi_targets, weights) for i in range(x.shape[1])
        ]) if xi_names else None
        condition = np.linalg.cond(np.cov(x, rowvar=False))
        results = {}
        for name, value in zip(names, values, strict=True):
            if not math.isfinite(value):
                results[name] = {"status": "failed", "message": "Non-finite EI."}
                continue
            row = {"status": "ok", "ei_bits": float(value),
                   "source_covariance_condition": float(condition) if np.isfinite(condition) else None}
            results[name] = row
            if name not in xi_names:
                continue
            single = single_values[:, xi_names.index(name)].tolist()
            xi = float(value) - math.fsum(single)
            if not math.isfinite(xi):
                row["xi_status"] = "failed_nonfinite"
                continue
            row.update(
                singleton_ei_bits=single,
                xi_bits=xi,
                xi_tolerance_bits=SYN_TOL,
                xi_tolerance_negative_count=int(-SYN_TOL <= xi < 0),
                xi_violation_count=int(xi < -SYN_TOL),
                xi_status="failed_nonnegativity" if xi < -SYN_TOL else "ok",
            )
        return results
    except (ValueError, ArithmeticError, np.linalg.LinAlgError) as error:
        return {name: {"status": "failed", "message": str(error)} for name in names}


def case_rows(job):
    seed, dimension, count, laws, functions, readers = job
    start = perf_counter()
    base, direct, noise, weight_seed = streams(seed, dimension, count)
    intervention = UniformBox([(-1, 1)] * dimension)
    direct_data = direct, noise, None, {}
    direct_rows = {reader: evaluate(direct_data, reader, functions) for reader in readers}
    truth = {name: reference_bits(name, dimension) for name in functions}
    records = []
    for law in laws:
        observed, exact = observation(base, law)
        x = observed[:count]
        if len(x) != count:
            raise ArithmeticError("Insufficient observations after restricting the support.")
        datasets = {"direct": direct_data}
        weight_errors = {}
        weight_configs = {"knn": {"weight_seed": weight_seed}}
        if exact is not None:
            weight_configs["known"] = {"sample_weight": exact[:count], "assume_identified": True}
        for method, options in weight_configs.items():
            try:
                datasets[method] = prepare(x, noise, intervention, options)
            except (ValueError, ArithmeticError) as error:
                weight_errors[method] = str(error)
        diagnostics = {}
        for method, (samples, _, weights, detail) in datasets.items():
            in_hole = hole(samples)
            diagnostics[method] = {
                **detail,
                "rare_region_count": int(in_hole.sum()),
                "rare_region_mass": float(in_hole.mean() if weights is None else weights @ in_hole),
            }
        for reader in readers:
            method_rows = {
                method: direct_rows[reader] if method == "direct" else evaluate(dataset, reader, functions)
                for method, dataset in datasets.items()
            }
            for name in functions:
                for method in METHODS:
                    if method in method_rows:
                        result = method_rows[method][name]
                    elif method in weight_errors:
                        result = {"status": "failed", "message": weight_errors[method]}
                    else:
                        result = {"status": "unidentified"}
                    records.append({
                        "seed": seed, "dimension": dimension, "n": count, "law": law,
                        "function": name, "reader": reader, "method": method,
                        "truth_bits": truth[name], **result,
                        **diagnostics.get(method, {}),
                    })
    return records, perf_counter() - start


def check_equivalence():
    """Check that the shared-weight runner reads exactly as the public API."""
    base, direct, noise, seed = streams(19, 4, 192)
    prior = UniformBox([(-1, 1)] * 4)
    x, exact = observation(base[:192], "all_pairs")
    for method in METHODS:
        data, options = {
            "knn": (x, {"weight_seed": seed}),
            "known": (x, {"sample_weight": exact, "assume_identified": True}),
            "direct": (direct, {}),
        }[method]
        prepared = (direct, noise, None, {}) if method == "direct" else prepare(data, noise, prior, options)
        for reader in READERS:
            opts = {"response_noise_std": SIGMA} if reader == "marginal" else POLY_OPTIONS
            estimator = {"marginal": "tm_marginal", "polynomial": "tm_polynomial"}[reader]
            if method != "direct":
                estimator = "rw_ei"
                opts = {**opts, **options, "readout": reader + "_tm"}
            names = ("sum", "single", "sine_8", "null")
            computed = evaluate(prepared, reader, names)
            for name in names:
                y = response(data, name) + noise
                expected = estimate_ei(data, y, estimator=estimator, estimator_options=opts,
                                       intervention=prior, unit="bits").value
                np.testing.assert_allclose(computed[name]["ei_bits"], expected, rtol=0, atol=1e-11)
            if reader == "polynomial":
                px, eps, weights, _ = prepared
                for name in ("sum", "single"):
                    py = response(px, name) + eps
                    options = POLY_OPTIONS if weights is None else {**POLY_OPTIONS, "sample_weight": weights}
                    expected = [estimate_mi(px[:, i], py, estimator_options=options, unit="bits").value
                                for i in range(px.shape[1])]
                    np.testing.assert_allclose(computed[name]["singleton_ei_bits"], expected, rtol=0, atol=1e-11)
    for dimension in DIMENSIONS:
        for name in FUNCTIONS + ("hole_signal",):
            np.testing.assert_allclose(
                reference_bits(name, dimension), reference_bits(name, dimension, half_width=18, points=8192),
                rtol=0, atol=1e-10,
            )
    np.testing.assert_allclose(reference_bits("null", 2), 0, atol=1e-12)
    np.testing.assert_allclose(reference_bits("sine_1", 2), 1.484769183804712, atol=1e-9, rtol=0)
    np.testing.assert_array_equal(weight_oracle(base, "matched"), np.ones(len(base)))
    np.testing.assert_array_equal(weight_oracle(base, "first_pair"), weight_oracle(base[:, :2], "first_pair"))
    print("Public API, nesting of known weights, and EI reference checks passed.", flush=True)


def jobs_for(stage, first_seed, repeats, confirmation):
    seeds = range(first_seed, first_seed + repeats)
    if stage == "pilot":
        return [(first_seed, d, 8000, LAWS, FUNCTIONS, readers) for d, readers in
                [(16, READERS), (32, ("marginal",))]]
    if stage == "screen":
        jobs = [
            (seed, d, n, LAWS if d > 2 else LAWS[:2], FUNCTIONS, READERS if d < 32 else ("marginal",))
            for seed in seeds for n in SAMPLE_SIZES for d in DIMENSIONS
        ]
        jobs += [(seed, 2, 8000, ("support_hole",), ("null", "hole_signal"), READERS) for seed in seeds]
        return jobs
    return [(seed, d, n, (law,), ("sum",), (reader,)) for seed in seeds for d, n, law, reader in confirmation]


def compute(seed_jobs):
    return [case_rows(job) for job in seed_jobs]


def fingerprint():
    root = Path(eid.__file__).resolve().parent
    digest = hashlib.sha256(Path(__file__).read_bytes())
    for path in sorted(root.rglob("*.py")):
        digest.update(path.read_bytes())
    return digest.hexdigest()


def write_json(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, allow_nan=False) + "\n")
    temp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("pilot", "screen", "confirm"))
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--first-seed", type=int, default=81000)
    parser.add_argument("--repeats", type=int, default=12)
    parser.add_argument("--confirm-design", type=Path)
    args = parser.parse_args()
    design = [] if args.confirm_design is None else json.loads(args.confirm_design.read_text())
    if args.stage == "confirm" and not design:
        parser.error("confirm requires a non-empty --confirm-design JSON list of [d, n, law, reader] rows")
    jobs = jobs_for(args.stage, args.first_seed, args.repeats, design)
    if not jobs or args.workers < 1:
        parser.error("At least one seed and one worker are required")
    args.out.mkdir(parents=True, exist_ok=True)
    manifest = {
        "stage": args.stage, "first_seed": args.first_seed, "repeats": args.repeats, "design": design,
        "jobs": len(jobs), "rho": RHO, "sigma": SIGMA, "poly_options": POLY_OPTIONS, "unit": "bits",
        "syn_tolerance_bits": SYN_TOL, "error_limit_bits": ERROR_LIMIT, "sign_threshold_bits": SIGN_THRESHOLD,
        "numpy": np.__version__, "scipy": scipy.__version__, "python": platform.python_version(),
        "source_sha256": fingerprint(),
    }
    manifest_path = args.out / "manifest.json"
    if manifest_path.exists() and json.loads(manifest_path.read_text()) != manifest:
        raise ValueError(f"Existing results at {args.out} have a different run configuration.")
    check_equivalence()
    write_json(manifest_path, manifest)
    seeds = sorted({job[0] for job in jobs})
    pending = [seed for seed in seeds if not (args.out / f"seed_{seed}.json").exists()]
    print(f"{args.stage}: {len(jobs)} batches across {len(seeds)} seeds, {len(pending)} to run.", flush=True)
    batches = [[job for job in jobs if job[0] == seed] for seed in pending]
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        for seed, results in zip(pending, executor.map(compute, batches)):
            rows = [row for records, _ in results for row in records]
            timing = [[batch[1], batch[2], elapsed] for batch, (_, elapsed) in zip(
                (job for job in jobs if job[0] == seed), results, strict=True
            )]
            write_json(args.out / f"seed_{seed}.json", {"records": rows, "batch_timings": timing})
            failures = sum(row["status"] == "failed" for row in rows)
            print(f"seed {seed}: {len(rows)} results, {failures} fit failures", flush=True)


if __name__ == "__main__":
    main()
