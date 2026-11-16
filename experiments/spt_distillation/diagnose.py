"""Audit saved experiment 1; no model fitting or additional teacher queries."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.special import softmax
from scipy.stats import t


def diagnose(path: Path) -> dict:
    raw = path.read_bytes()
    result = json.loads(raw)
    states = np.asarray(result["states"])
    teacher = np.asarray(result["teacher_probabilities"])
    prior = np.asarray(result["prior_probabilities"])
    q = 1.0 / len(states)
    tolerance = 1e-10  # Native units: nats, not a clipping threshold for evidence.
    groups = ("A", "B", "C", "D13", "D14")
    steps = np.asarray(result["datasets"][0]["fits"][0]["curve_steps"])
    curves = {}
    for group in groups:
        curves[group] = np.asarray([
            np.mean([f["curve_risk_nats"] for f in dataset["fits"]
                     if f["group"] == group], axis=0)
            for dataset in result["datasets"]
        ])
    comparisons = {}
    for group in ("B", "D13", "D14", "A"):
        delta = curves["C"][:, -1] - curves[group][:, -1]
        half = t.ppf(0.975, len(delta) - 1) * delta.std(ddof=1) / np.sqrt(len(delta))
        comparisons[group] = {
            "mean_C_minus_control_nats": float(delta.mean()),
            "unadjusted_95pct_t_interval": [float(delta.mean() - half), float(delta.mean() + half)],
            "C_lower_datasets": int((delta < 0).sum()),
        }

    # Unrestricted optimum of empirical hard-label CE + lambda * exact KD.
    # This excludes weight decay and node losses; its KL is NOT a risk lower bound.
    mixture_risks, observed_states = [], []
    for dataset in result["datasets"]:
        rows = np.asarray(dataset["labeled_state_indices"])
        labels = np.asarray(dataset["labels"])
        counts = np.bincount(rows, minlength=len(states))
        ones = np.bincount(rows, weights=labels, minlength=len(states))
        joint_counts = np.column_stack((counts - ones, ones))
        kd_weight = result["design"]["kd_weight"]
        weights = joint_counts / len(rows) + kd_weight * q * teacher
        optimum = weights / weights.sum(axis=1, keepdims=True)
        # Gradient with respect to each unconstrained state logit vanishes.
        np.testing.assert_allclose(
            weights.sum(axis=1, keepdims=True) * optimum - weights, 0, atol=1e-14,
        )
        mixture_risks.append(float((teacher * np.log(teacher / optimum)).sum(axis=1).mean()))
        observed_states.append(int((counts > 0).sum()))

    spin = 1 - 2 * states
    basis = np.column_stack([
        np.prod(spin[:, [i for i in range(4) if mask & (1 << i)]], axis=1)
        for mask in range(16)
    ])
    np.testing.assert_allclose(basis.T @ basis / 16, np.eye(16), atol=1e-14)
    trees, raw_syn = {}, []
    for group in ("C", "D13", "D14"):
        config = result["models"][group]
        evidence = np.asarray(config["evidence"])
        syn = np.asarray(config["syn"])
        raw_syn.extend(syn.tolist())
        expectation = (evidence[4:] * teacher).sum(axis=-1).mean(axis=-1)
        np.testing.assert_allclose(expectation, syn, atol=tolerance, rtol=0)
        np.testing.assert_allclose(np.exp(np.log(prior) + evidence.sum(axis=0)), teacher, atol=1e-14)
        centered = evidence - evidence.mean(axis=-1, keepdims=True)
        reconstructed = softmax(np.log(prior) + centered.sum(axis=0), axis=-1)
        np.testing.assert_allclose(reconstructed, teacher, atol=1e-14)
        contrasts = evidence[..., 1] - evidence[..., 0]
        coefficients = contrasts @ basis / 16
        np.testing.assert_allclose(coefficients @ basis.T, contrasts, atol=1e-14)
        trees[group] = {
            "zero_evidence_modules": np.flatnonzero(np.max(abs(evidence), axis=(1, 2)) < 1e-12).tolist(),
            "root_contrast_walsh_coefficients": {
                ("constant" if mask == 0 else "*".join(f"z{i + 1}" for i in range(4) if mask & (1 << i))): float(c)
                for mask, c in enumerate(coefficients[-1]) if abs(c) > 1e-12
            },
            "centered_reconstruction_max_error": float(abs(reconstructed - teacher).max()),
        }
        if group == "C":
            expected = np.zeros(16)
            expected[0], expected[15] = np.log(9 / 7), np.log(3)
            np.testing.assert_allclose(coefficients[-1], expected, atol=1e-14)
        else:
            np.testing.assert_allclose(evidence[:6], 0, atol=1e-14)
            np.testing.assert_allclose(evidence[-1], np.log(teacher / prior), atol=1e-14)
    raw_syn = np.asarray(raw_syn)
    if not np.isfinite(raw_syn).all() or (raw_syn < -tolerance).any():
        raise ValueError(
            f"Invalid Syn: minimum={raw_syn.min()}, threshold={-tolerance}, "
            f"affected_count={int((raw_syn < -tolerance).sum())}"
        )
    return {
        "source_sha256": hashlib.sha256(raw).hexdigest(),
        "scope": "saved-data reanalysis and exact algebra only; no training",
        "mixed_objective_optimum_KL_mean_nats": float(np.mean(mixture_risks)),
        "mixed_objective_optimum_KL_by_dataset_nats": mixture_risks,
        "labeled_unique_states_by_dataset": observed_states,
        "comparisons": comparisons,
        "risk_at_fixed_steps_nats": {
            group: {str(step): float(curve[:, steps == step].mean()) for step in (500, 800, 1000)}
            for group, curve in curves.items()
        },
        "trees": trees,
        "syn_tolerance_nats": tolerance,
        "raw_minimum_syn_nats": float(raw_syn.min()),
        "tolerance_negative_count": int(((raw_syn < 0) & (raw_syn >= -tolerance)).sum()),
        "significant_negative_count": int((raw_syn < -tolerance).sum()),
        "limitations": [
            "No final model weights or per-state student predictions were saved.",
            "No measured gradients or per-node student errors; optimization mechanisms remain hypotheses.",
            "The unrestricted mixed-objective optimum is not a lower bound on teacher KL.",
        ],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path, nargs="?", default=Path(__file__).parent / "results/results.json")
    print(json.dumps(diagnose(parser.parse_args().results), ensure_ascii=False, indent=2, allow_nan=False))
