"""Audit saved pure-teacher fits; no training, queries, or persistent caches."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def diagnose(path: Path) -> dict:
    raw = path.read_bytes()
    data = json.loads(raw)
    states = np.asarray(data["states"])
    teacher = np.asarray(data["teacher_probabilities"])
    prior = np.asarray(data["prior_probabilities"])
    seeds = data["design"]["seeds"]
    settings = [tuple(setting) for setting in data["design"]["settings"]]
    fits = data["fits"]
    assert len(fits) == len(settings) * len(seeds) == 21
    assert {(f["tree"], f["node_weight"], f["seed"]) for f in fits} == {
        (tree, weight, seed) for tree, weight in settings for seed in seeds
    }
    assert states.shape == (16, 4) and len(np.unique(states, axis=0)) == 16
    assert data["design"]["hard_label_weight"] == 0
    np.testing.assert_allclose(prior, teacher.mean(axis=0), atol=1e-14)
    for seed in seeds:
        hashes = {f["initial_sha256"] for f in fits if f["seed"] == seed and f["tree"] != "A"}
        assert len(hashes) == 1

    tolerance = 1e-10  # Native Syn units: nats. Never clip sample evidence.
    raw_syn = []
    for tree in ("C", "D13", "D14"):
        target = np.asarray(data["teacher_evidence"][tree])
        np.testing.assert_allclose(np.exp(np.log(prior) + target.sum(axis=0)), teacher, atol=1e-14)
        raw_syn.extend((target[4:] * teacher).sum(axis=2).mean(axis=1).tolist())
    raw_syn = np.asarray(raw_syn)
    if not np.isfinite(raw_syn).all() or (raw_syn < -tolerance).any():
        raise ValueError(
            f"Invalid Syn: minimum={raw_syn.min()}, threshold={-tolerance}, "
            f"affected_count={int((raw_syn < -tolerance).sum())}"
        )
    parity = np.prod(1 - 2 * states, axis=1)
    target = np.asarray(data["teacher_evidence"]["C"])
    np.testing.assert_allclose(
        target[-1, :, 1] - target[-1, :, 0], np.log(9 / 7) + np.log(3) * parity, atol=1e-14,
    )

    risks, accuracies = {}, []
    for tree, weight in settings:
        matched = [f for f in fits if (f["tree"], f["node_weight"]) == (tree, weight)]
        risks[f"{tree}/{weight}"] = {}
        for step in (1000, 5000):
            measured = []
            for fit in matched:
                snapshot = fit["snapshots"][str(step)]
                probability = np.asarray(snapshot["probabilities"])
                assert np.isfinite(probability).all() and (probability > 0).all()
                np.testing.assert_allclose(probability.sum(axis=1), 1, atol=1e-14)
                risk = float((teacher * np.log(teacher / probability)).sum(axis=1).mean())
                history = next(h for h in fit["history"] if h["step"] == step)
                np.testing.assert_allclose(risk, history["risk_nats"], atol=1e-14)
                measured.append(risk)
                if step == 5000:
                    accuracies.append(float(teacher[np.arange(16), probability.argmax(axis=1)].mean()))
                if tree == "A":
                    continue
                error = np.asarray(snapshot["module_outputs"]) - np.asarray(data["teacher_evidence"][tree])
                contrast = error[:, :, 1] - error[:, :, 0]
                contrast_mse = np.mean(contrast**2, axis=1)
                common_mse = np.mean(error.mean(axis=2)**2, axis=1)
                np.testing.assert_allclose(contrast_mse, history["module_contrast_mse"], atol=1e-14)
                np.testing.assert_allclose(common_mse, history["module_common_offset_mse"], atol=1e-14)
                np.testing.assert_allclose(np.mean(contrast.sum(axis=0)**2), history["total_contrast_mse"], atol=1e-14)
                raw_loss = (contrast_mse[:4] / 4 + common_mse[:4]).mean()
                raw_loss += (contrast_mse[4:] / 4 + common_mse[4:]).mean()
                np.testing.assert_allclose(raw_loss, history["node_loss"], atol=1e-6, rtol=1e-6)
            risks[f"{tree}/{weight}"][str(step)] = float(np.mean(measured))

    spt = [f for f in fits if f["tree"] == "C" and f["node_weight"] == 0.1]
    diagnostic_rows = [next(h for h in f["history"] if h["step"] == 1000) for f in spt]
    contrast = np.asarray([h["module_contrast_mse"] for h in diagnostic_rows])
    common = np.asarray([h["module_common_offset_mse"] for h in diagnostic_rows])
    predictive_loss = contrast[:, :4].mean(axis=1) / 4 + contrast[:, 4:].mean(axis=1) / 4
    common_loss = common[:, :4].mean(axis=1) + common[:, 4:].mean(axis=1)
    alignment = [h["kd_node_gradient_alignment"] for h in diagnostic_rows]
    return {
        "scope": "saved-data checks and post-hoc mechanism diagnostics; no new fits",
        "source_sha256": hashlib.sha256(raw).hexdigest(),
        "mean_risk_nats": risks,
        "final_expected_accuracy_range": [min(accuracies), max(accuracies)],
        "all_final_means_below_absolute_improvement_threshold": all(v["5000"] < 0.01 for v in risks.values()),
        "spt_at_1000_steps": {
            "module_contrast_mse_nats_squared": contrast.mean(axis=0).tolist(),
            "root_fraction_of_unweighted_module_contrast_mse": float(contrast[:, -1].mean() / contrast.sum(axis=1).mean()),
            "common_offset_fraction_of_raw_node_loss": float(common_loss.mean() / (common_loss + predictive_loss).mean()),
            "kd_node_gradient_cosines": [g["cosine"] for g in alignment],
            "weighted_node_to_kd_gradient_norm_ratios": [0.1 * g["node_norm"] / g["kd_norm"] for g in alignment],
        },
        "syn_recomputed_from_evidence": {
            "tolerance_nats": tolerance,
            "minimum_nats": float(raw_syn.min()),
            "tolerance_negative_count": int(((raw_syn < 0) & (raw_syn >= -tolerance)).sum()),
            "significant_negative_count": int((raw_syn < -tolerance).sum()),
        },
        "limits": [
            "Three initializations share one fully queried channel; no held-out generalization test.",
            "Loss-value fractions are not gradient or wall-time fractions.",
            "Negative gradient cosine does not establish the cause of slower AdamW convergence.",
            "The 5000-step endpoint and practical-change threshold remain unchanged.",
        ],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path, nargs="?", default=Path(__file__).parent / "results/teacher_only.json")
    print(json.dumps(diagnose(parser.parse_args().results), ensure_ascii=False, indent=2, allow_nan=False))
