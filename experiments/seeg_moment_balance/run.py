"""Audit C1 anterior/posterior split residuals after bounded moment balancing."""

import argparse
from dataclasses import replace
import gzip
import json
import os
from pathlib import Path
import sys
from time import perf_counter

for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[var] = "1"

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit, softmax

HERE = Path(__file__).resolve().parent
SEEG_ROOT = HERE.parents[1].parent / "SEEG"
sys.path.insert(0, str(SEEG_ROOT))

from experiments.roi_pc1.atlas100_high_frequency_audit import OUT, ROI_ORDER, sha256
from experiments.roi_pc1.atlas100_high_frequency_queyranne import TOLERANCE
from experiments.roi_pc1.atlas100_kde_spt_core import _xi, covariance_from_pairs, tree_from_pairs
from experiments.roi_pc1.plot_atlas100_ap_trees import STYLE, draw_page, plt, walk
from experiments.roi_pc1.run_atlas100_high_frequency_technical import row_weights
from experiments.roi_pc1.run_atlas100_kde_spt import (
    ALPHA, CODES, COUNT, FIRST, PRIMARY_LAG, REPEATS, balance, evaluation_masks,
    fit_context, load_packet, ratio_for, write_result,
)
from experiments.roi_pc1.run_atlas100_twenty import pooled_moments

AP = OUT / "anterior-posterior-20261118"
CODE = "C1"
CAP = 4.0
RIDGE = 0.001
SIDES = {"anterior": 45, "posterior": 55}
METHODS = ("kde", "moments", "equal")


def gaussian_features(x, reference):
    center, variance = reference
    z = (x - center) / np.sqrt(variance)
    i, j = np.triu_indices(z.shape[1], k=1)
    return np.column_stack((z, (np.square(z) - 1) / np.sqrt(2), z[:, i] * z[:, j]))


def fit_weights(features, base):
    """Fit a sigmoid density ratio with reference feature means all zero."""
    def objective(theta):
        coef = theta[1:]
        logits = theta[0] + features @ coef
        weights = base * CAP * expit(logits)
        value = CAP * (base @ np.logaddexp(0, logits)) - theta[0] + 0.5 * RIDGE * (coef @ coef)
        gradient = np.r_[weights.sum() - 1, weights @ features + RIDGE * coef]
        return value, gradient

    initial = np.r_[logit(1 / CAP), np.zeros(features.shape[1])]
    fit = minimize(objective, initial, method="L-BFGS-B", jac=True,
                   options={"gtol": 2e-7, "ftol": 1e-15, "maxiter": 1600, "maxcor": 20})
    residual = float(np.max(np.abs(fit.jac)))
    if not np.isfinite(fit.x).all() or not np.isfinite(residual) or residual > 1e-6:
        raise ArithmeticError(f"Moment balance failed: {fit.message}; gradient {residual:g}")
    return fit.x, {"iterations": int(fit.nit), "gradient_max": residual, "message": str(fit.message)}


def predict_log_ratio(features, theta):
    return np.log(CAP) - np.logaddexp(0, -theta[0] - features @ theta[1:])


def moment_error(features, weights, dimension):
    residual = weights @ features
    return {
        name: float(np.sqrt(np.mean(values**2)))
        for name, values in zip(("mean", "second_moment", "cross_moment"),
                                np.split(residual, [dimension, 2 * dimension]), strict=True)
    }


def validate_nonnegativity(residuals):
    residuals = np.asarray(residuals)
    negative = int(np.count_nonzero(residuals < -TOLERANCE))
    return {
        "status": "failed_nonnegativity" if negative else "passed_node_sign_check",
        "tolerance_bits": TOLERANCE, "negative": negative, "total": len(residuals),
        "negative_fraction": float(negative / len(residuals)),
        "within_tolerance_negative": int(np.count_nonzero((residuals < 0) & (residuals >= -TOLERANCE))),
        "minimum_bits": float(residuals.min()),
    }


def fixed_scores(tree, prior, posterior, roi_ids):
    order = np.argsort(roi_ids, kind="stable")
    prior, posterior = prior[np.ix_(order, order)], posterior[np.ix_(order, order)]

    def visit(node):
        parent = _xi(prior, posterior, node["sources"])
        if not node["children"]:
            return parent
        children = [visit(child) for child in node["children"]]
        residuals.append(parent - sum(children))
        return parent

    residuals = []
    root = visit(tree)
    if not np.isclose(sum(residuals), root, atol=TOLERANCE, rtol=0):
        raise ArithmeticError("Fixed-partition residuals failed closure")
    return residuals


def diagnostics(record, fixed_tree, source, future, ratios, base, roi_ids):
    nodes = [node for node in walk(record["tree"]) if node["children"]]
    natural = validate_nonnegativity([node["syn_value"] for node in nodes])
    if natural["negative"] != record["audit"]["negative_nodes"] or natural["total"] != len(roi_ids) - 1:
        raise ArithmeticError("Signed diagnostic tree did not reproduce its audit")
    prior, posterior, _, _ = covariance_from_pairs(source, future, ratios, base, alpha=ALPHA)
    fixed_values = fixed_scores(fixed_tree, prior, posterior, roi_ids)
    return {"rebuilt": natural, "fixed_kde_splits": validate_nonnegativity(fixed_values),
            "fixed_kde_residuals_bits": fixed_values}


def selections(packet, smoke):
    pools = evaluation_masks(packet)
    jobs = [("pool", repeat, balance(packet, pools["pool"], repeat, 0)[CODE])
            for repeat in range(1 if smoke else REPEATS)]
    if not smoke:
        for name, eligible in pools.items():
            if name != "pool" and np.any(eligible & (packet.conditions == CODES[CODE])):
                jobs.append((name, 0, balance(packet, eligible, 0, int(name[1:]) + 1)[CODE]))
    if any(len(ids) != 9 for _, _, ids in jobs):
        raise ValueError("Expected nine matched trial slots per draw")
    return jobs


def run_side(packet, reference, jobs, archived_record):
    training = np.flatnonzero(packet.calibration & (packet.conditions == CODES[CODE]))
    training_x = packet.states[training, FIRST:FIRST + COUNT].reshape(-1, len(packet.roi_ids))
    training_features = gaussian_features(training_x, reference)
    training_base = row_weights(packet.categories[training], COUNT)
    theta, optimization = fit_weights(training_features, training_base)
    balanced_train = softmax(np.log(training_base) + predict_log_ratio(training_features, theta))
    optimization["calibration_moment_error"] = {
        "equal": moment_error(training_features, training_base, len(packet.roi_ids)),
        "moments": moment_error(training_features, balanced_train, len(packet.roi_ids)),
    }
    optimization["moment_count"] = int(training_features.shape[1])
    del training_features
    union = np.unique(np.concatenate([ids for _, _, ids in jobs]))
    context = fit_context(packet, FIRST, COUNT, reference_fit=reference)
    kde = ratio_for(packet, context, union)
    moment_ratios = np.full_like(kde, np.nan)
    for idx in union:
        source = packet.states[idx, FIRST:FIRST + COUNT]
        moment_ratios[idx] = predict_log_ratio(gaussian_features(source, reference), theta)
    rows = []
    for pool, repeat, members in jobs:
        source = packet.states[members, FIRST:FIRST + COUNT]
        start = FIRST + 2 * PRIMARY_LAG
        future = packet.states[members, start:start + COUNT]
        base = np.full(len(members), 1 / len(members))
        features = gaussian_features(source.reshape(-1, len(packet.roi_ids)), reference)
        records = {}
        for name, ratios in zip(METHODS, (kde[members], moment_ratios[members], np.zeros(source.shape[:2])), strict=True):
            record = tree_from_pairs(source, future, ratios, base, packet.roi_ids, alpha=ALPHA,
                                     reference_fit=reference, dependencies=packet.dependency_group[members])
            records[name] = record
            fixed_tree = records["kde"]["tree"]
            record.update(diagnostics(record, fixed_tree, source, future, ratios, base, packet.roi_ids))
            record["evaluation_moment_error"] = moment_error(features, softmax(ratios.ravel()), len(packet.roi_ids))
        if pool == "pool" and repeat == 0:
            generated = records["kde"]
            for key in ("root_xi_bits", "joint_ei_bits", "row_ess", "trial_ess"):
                np.testing.assert_allclose(generated["stats"][key], archived_record["stats"][key], atol=1e-10, rtol=1e-10)
            for old, new in zip(walk(archived_record["tree"]), walk(generated["tree"]), strict=True):
                if old["sources"] != new["sources"]:
                    raise ArithmeticError("KDE topology differs from the screenshot archive")
                np.testing.assert_allclose(new["syn_value"], old["syn_value"], atol=1e-10, rtol=1e-10)
        rows.append({"pool": pool, "repeat": repeat, "members": members.tolist(), "methods": records})
    return {"sorted_roi_ids": sorted(packet.roi_ids), "optimization": optimization, "draws": rows}


def plot(bundle, atlas, output):
    display = {"conditions": {CODE: CODES[CODE]}, "arms": {}}
    maxdepth = 0
    for side, arm in bundle["arms"].items():
        first = arm["draws"][0]["methods"]
        display["arms"][side] = {"sorted_roi_ids": arm["sorted_roi_ids"], "trees": {CODE: first["moments"]}}
        for name in ("kde", "moments"):
            maxdepth = max(maxdepth, max(node["depth"] for node in walk(first[name]["tree"])))
    with plt.rc_context(STYLE):
        page = draw_page(display, atlas, CODE, tuple(SIDES), maxdepth)
        page.texts[1].set_text("Second-order moment balancing   ·   5 ms lag   ·   balanced draw 1")
        for text, label in zip(page.legends[0].get_texts(), ("Negative residual", "Positive residual"), strict=True):
            text.set_text(label)
        for side, left in zip(SIDES, (.044, .533), strict=True):
            first = bundle["arms"][side]["draws"][0]["methods"]
            old, new = [first[name]["rebuilt"] for name in ("kde", "moments")]
            page.text(left, .852, f"Negative nodes  {old['negative']}/{old['total']} → {new['negative']}/{new['total']}   (KDE → moments)",
                      fontsize=8.4, color="#576571")
        page.savefig(output / "C1_moment_balanced.png", dpi=240)
        plt.close(page)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.smoke and args.output.resolve() == HERE:
        parser.error("--smoke requires a separate --output directory")
    started = perf_counter()
    data = OUT / "main-window-v1/upload/atlas100_high_frequency_main.npz"
    params = json.loads((AP / "parameters.json").read_text())
    if sha256(data) != params["data_sha256"] or sha256(ROI_ORDER) != params["atlas_sha256"]:
        raise ValueError("Input differs from the original AP run")
    with gzip.open(AP / "spt/signed_trees.json.gz", "rt") as stream:
        archive = json.load(stream)
    packet = load_packet(data)
    atlas = pd.read_csv(ROI_ORDER, dtype={"roi_id": str}).set_index("roi_id").loc[list(packet.roi_ids)]
    member_table = pd.read_csv(AP / "members.csv", dtype={"roi_id": str}).set_index("roi_id")
    pd.testing.assert_frame_equal(atlas[["ap_position", "roi_label"]], member_table.loc[atlas.index, ["ap_position", "roi_label"]])
    jobs = selections(packet, args.smoke)
    mean, covariance = pooled_moments(packet, packet.calibration)
    bundle = {"condition": CODE, "data_sha256": params["data_sha256"], "lag_ms": PRIMARY_LAG,
              "alpha": ALPHA, "ratio_cap": CAP, "moment_ridge": RIDGE,
              "tolerance_bits": TOLERANCE, "arms": {}}
    for side, size in SIDES.items():
        indices = np.flatnonzero(atlas.ap_position.eq(side))
        if len(indices) != size:
            raise ValueError(f"Wrong ROI count for {side}")
        small = replace(packet, states=packet.states[:, :, indices], roi_ids=tuple(atlas.index[indices]))
        ref = (mean[indices], covariance.diagonal()[indices])
        arm = run_side(small, ref, jobs, archive["arms"][side]["trees"][CODE])
        bundle["arms"][side] = arm
        counts = {key: record["rebuilt"]["negative"] for key, record in arm["draws"][0]["methods"].items()}
        print(f"{side}: reproduced original tree; negative nodes {counts}", flush=True)
    bundle["elapsed_seconds"] = perf_counter() - started
    args.output.mkdir(parents=True, exist_ok=True)
    write_result(args.output / "C1_signed_diagnostics.json.gz", bundle)
    if not args.smoke:
        plot(bundle, atlas, args.output)


if __name__ == "__main__":
    main()
