"""Independently aggregate the archived trajectory errors and resample the paired contrasts."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np


def read(root, name):
    return json.loads((root / f"{name}.json").read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify(root):
    test = read(root, "test_results")
    lock = read(root, "locked")
    formal = read(root, "formal")
    protocol = read(root, "frozen_test_protocol")
    manifest = read(root, "test_manifest")
    probes = read(root, "probes")
    assert protocol["formal_sha256"] == digest(root / "formal.json")
    assert protocol["probes_sha256"] == digest(root / "probes.json")
    assert protocol["lock_sha256"] == digest(root / "locked.json")
    assert test["test_manifest_sha256"] == digest(root / "test_manifest.json")
    assert manifest["protocol_sha256"] == digest(root / "frozen_test_protocol.json")
    assert len(formal["fits"]) == 120
    assert len(probes["fits"]) == (20 if probes["triggered"] else 0)
    assert Counter(row["family"] for row in formal["fits"]) == {name: 15 for name in lock["selected"]}
    assert len({(row["family"], row["group"], row["seed"]) for row in formal["fits"]}) == 120
    for row in formal["fits"]:
        step = row["step"]
        assert row["update_count"] == lock["steps"] == step
        assert [entry[0] for entry in row["history"]] == list(range(500, step + 1, 500))
        assert row["best_val"]["value"] == min(log[1] for log in row["history"])
        assert row["best_train"]["value"] == min(diag["objective"] for diag in row["diagnostics"].values())
    attempts = manifest["attempts"]
    initial = np.random.default_rng(protocol["trajectory_seed"]).uniform(0, 0.1, len(attempts))
    np.testing.assert_array_equal(initial, [row["a4_at_zero"] for row in attempts])
    accepted = [i for i, row in enumerate(attempts) if row["accepted"]]
    included = [i for i, row in enumerate(attempts) if row["included"]]
    assert len(included) == manifest["included"] == 64 and included == accepted[:64]
    repetitions = protocol["bootstrap_replicates"]
    rng = np.random.default_rng(protocol["bootstrap_seed"])
    train = rng.integers(5, size=(repetitions, 5))
    track = rng.integers(64, size=(repetitions, 64))
    with np.load(root / "trajectory_mse.npz") as source:
        point, draws = {}, {}
        for who, score in test["students_nrmse"].items():
            values = source[who]
            assert values.shape == (5, 3, 64) and np.isfinite(values).all() and (values >= 0).all()
            point[who] = np.sqrt(values.mean(-1))
            np.testing.assert_allclose(point[who].mean(), score, atol=1e-14, rtol=0)
            # Direct paired indexing, independent of the scorer's count-matrix reduction.
            draws[who] = np.concatenate([
                np.sqrt(values[train[start:end, :, None, None], np.arange(3)[None, None, :, None],
                               track[start:end, None, None, :]].mean(axis=-1)).mean(axis=(1, 2))
                for start in range(0, repetitions, 256) for end in (min(start + 256, repetitions),)
            ])
        for key, score in test["fixed_nrmse"].items():
            assert source[key].shape == (64,)
            np.testing.assert_allclose(np.sqrt(source[key].mean()), score, atol=1e-14, rtol=0)
    with np.load(root / "paired_bootstrap.npz") as saved:
        for category, pairs in protocol["comparisons"].items():
            stats = test["comparisons"][category]
            assert [(r["method"], r["control"]) for r in stats] == list(map(tuple, pairs))
            q = 0.025 / len(pairs) if category == "primary" else 0.025
            for i, (row, (m, c)) in enumerate(zip(stats, pairs), 1):
                gain = draws[c] - draws[m]
                margin = np.maximum(0.020, 0.10 * draws[c])
                assert bool(row["gain_at_threshold_excluded"]) == bool(np.quantile(gain - margin, 1 - q) < 0)
                for name, series in (("gain", gain), ("gain_minus_threshold", gain - margin),
                                     ("gain_plus_threshold", gain + margin), ("bootstrap_control", draws[c])):
                    np.testing.assert_allclose(series, saved[f"{category}_{i}_{name}"], atol=1e-14, rtol=0)
                np.testing.assert_allclose(np.quantile(gain, [q, 1 - q]), row["decision_interval"], atol=1e-14, rtol=0)
                np.testing.assert_allclose((point[c] - point[m]).mean(), row["gain"], atol=1e-14, rtol=0)
        interaction = draws["S-plain"] - draws["S-skip"] - draws["R-plain"] + draws["R-skip"]
        np.testing.assert_allclose(interaction, saved["interaction"], atol=1e-14, rtol=0)
    print("Verified 120 fits, fresh trajectory order, all reported nRMSEs and every paired bootstrap draw.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("results", type=Path)
    verify(p.parse_args().results)
