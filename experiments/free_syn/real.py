"""Run the real-voltage and locally calibrated VAR pilots without exporting inputs."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import butter, sosfilt
from scipy.spatial.distance import jensenshannon

from run import (
    FS, LEAD, SPACING, RIDGES, StationaryVAR, block_prior, channel, coverage, evaluate_synthetic,
    gaussian_covariance, information, metadata, pairs, predictive_scores, write_json,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "seeg_no_pca"))
from explore_raw_32 import (  # established reader and sampling window
    LAGS, POST, PRE, SEED, SUBJECT_ORDERS, amplitude_statistics, correlations, notch,
    power_statistics, read_epochs, temporal_correlation,
)

ORDER = 12
FIT_RIDGE = 1e-6


def load_subject(root, clean, channels, order):
    rng = np.random.default_rng(SEED + order)
    pool = clean[clean.subjectOrder == order]
    (stem,) = pool.subjectStem.unique()
    selected = pd.concat([
        group.iloc[rng.choice(len(group), 6, replace=False)]
        for _, group in pool.groupby("condition8", sort=True)
    ]).sort_values("finalTrialPosition")
    if len(selected) != 48 or selected.sourceTrialLabel.duplicated().any():
        raise ValueError("Expected 48 distinct trials across eight conditions")
    eligible = channels[(channels.subjectStem == stem) & (channels.analysisInclude.astype(str) == "True")]
    contacts = np.sort(rng.choice(eligible.withinSubjectChannelIndex.to_numpy(dtype=int) - 1, 32, replace=False))
    epochs, _ = read_epochs(root / "data" / f"{stem}_balanced6x6_conditionSortedEpochs.mat",
                            selected.finalTrialPosition.to_numpy(dtype=int) - 1, contacts)
    block = selected.sourceExperimentalBlockRow.to_numpy(dtype=int)
    fold = rng.permutation(np.unique(block))
    # Keep the exact first holdout used by the prior raw-voltage audit.
    return epochs, block, (fold[:len(fold)//2], fold[len(fold)//2:])


def carrier(epochs):
    return sosfilt(butter(4, (70, 150), btype="bandpass", fs=FS, output="sos"),
                   notch(epochs, (50, 100, 150)), axis=1)


def scale_by_train(epochs, train):
    voltage = epochs[train, POST].reshape(-1, epochs.shape[-1])
    return (epochs - voltage.mean(axis=0)) / voltage.std(axis=0)


def real_readout(epochs, blocks, splits, label):
    rows = []
    for fold, block in enumerate(splits):
        train = np.isin(blocks, block)
        series = scale_by_train(epochs, train)[:, POST]
        for width in (1, 2):
            x, y = pairs(series[train], width)
            ex, ey = pairs(series[~train], width)
            prior = block_prior(gaussian_covariance(x), width)
            rng = np.random.default_rng(35000 + 4 * fold + width)
            persistence = ex if width == 1 else np.repeat(ex[:, 1::2], 2, axis=1)
            models = {}
            for ridge in RIDGES:
                fit = channel(x, y, ridge)
                models[str(ridge)] = {**information(fit, prior, width), **predictive_scores(fit, ex, ey)}
            rows.append({"representation": label, "fold": fold, "width": width, "dimension_x": x.shape[1],
                         "dimension_y": y.shape[1], "n_train_trials": int(train.sum()),
                         "n_train_blocks": len(block), "n_held_blocks": len(np.unique(blocks[~train])),
                         "n_train_rows": len(x), "n_held_rows": len(ex), "models": models,
                         "persistence_rmse_train_sd": float(np.sqrt(np.mean((ey - persistence)**2))),
                         "coverage": coverage(x, ex, prior, rng)})
    return rows


def fit_var(epochs):
    # A single frozen order, with no holdout-driven parameter tuning.
    sample = epochs - epochs.mean(axis=(0, 1))
    length, d = sample.shape[1:]
    design = np.concatenate([sample[:, ORDER - lag:length - lag] for lag in range(1, ORDER + 1)], axis=-1)
    coupling, noise, _ = channel(design.reshape(-1, d * ORDER), sample[:, ORDER:].reshape(-1, d), FIT_RIDGE)
    lags = coupling.T.reshape(ORDER, d, d).transpose(0, 2, 1)
    companion = np.eye(d * ORDER, k=-d)
    companion[:d] = coupling
    radius = float(np.max(abs(np.linalg.eigvals(companion))))
    scale = min(1., .9999 / radius)
    lags *= scale ** np.arange(1, ORDER + 1)[:, None, None]
    return StationaryVAR(lags, noise), radius


class SharedLineVAR:
    """A stationary 50-Hz Gaussian component independent of the residual VAR."""

    def __init__(self, residual, coefficient_root):
        self.residual = residual
        self.coefficient_root = coefficient_root
        self.line_covariance = coefficient_root.T @ coefficient_root

    @staticmethod
    def basis(length):
        phase = 2 * np.pi * 50 * np.arange(length) / FS
        return np.stack((np.cos(phase), np.sin(phase)), axis=1)

    def pair_cov(self, dim, width):
        past = np.arange(1 - width, 1) * SPACING
        ticks = np.r_[past, LEAD + np.arange(width) * SPACING]
        basis = self.basis(int(ticks.max() - ticks.min() + 1))[ticks - ticks.min()]
        phase_cov = basis @ basis.T
        spatial_cov = self.line_covariance[:dim, :dim]
        line = np.block([[np.kron(spatial_cov, phase_cov[i:i + width, j:j + width])
                          for j in (0, width)] for i in (0, width)])
        return self.residual.pair_cov(dim, width) + line

    def trajectories(self, rng, n, length):
        draws = rng.normal(size=(n, 2, len(self.coefficient_root))) @ self.coefficient_root
        return self.residual.trajectories(rng, n, length) + self.basis(length) @ draws


def fit_shared_line_var(epochs):
    basis = SharedLineVAR.basis(epochs.shape[1])
    design = np.column_stack((np.ones(len(basis)), basis))
    # Fit intercept plus sine/cosine per epoch. Only subtract the sinusoid.
    coefficients = np.linalg.pinv(design) @ epochs
    line = coefficients[:, 1:, :]
    root = line.reshape(-1, epochs.shape[-1]) / np.sqrt(2 * len(epochs))
    residual, _ = fit_var(epochs - basis @ line)
    return SharedLineVAR(residual, root)



def statistics(epochs):
    band = carrier(epochs)
    amp = amplitude_statistics(epochs[:, POST], band[:, POST], band[:, PRE])
    return {
        **correlations(epochs[:, POST]),
        **power_statistics(epochs),
        "acf": temporal_correlation(epochs[:, POST]),
        "raw_excess_kurtosis_median": amp["raw_excess_kurtosis_median"],
        "carrier_trial_rms_p90_p10": amp["carrier_trial_rms_p90_p10"],
    }


def compare_replay(epochs, train):
    """Same sEEG inputs, 2x2 zero and shared-cause channels, with exact references."""
    series = scale_by_train(epochs, train)[:, POST]
    train_x, _ = pairs(series[train], 1)
    test_x, _ = pairs(series[~train], 1)
    corr = np.corrcoef(train_x, rowvar=False)
    i, j = np.triu_indices(corr.shape[0], 1)
    rng = np.random.default_rng(50972)
    noise = rng.normal(size=(len(train_x), 2))
    test_noise = rng.normal(size=(len(test_x), 2))
    records = []
    for label, index in (("weak", np.argmin(abs(corr[i, j]))), ("strong", np.argmax(abs(corr[i, j])))):
        columns = [i[index], j[index]]
        r = corr[columns[0], columns[1]]
        sign = np.sign(r) if r else 1
        x, ex = train_x[:, columns] * [1, sign], test_x[:, columns] * [1, sign]
        prior = np.eye(2)
        mechanisms = {}
        for name, coefficient in (("single", [[2., 0.], [0., 0.]]), ("shared", [[1., 1.], [0., 0.]])):
            slope = np.array(coefficient)
            y, ey = x @ slope.T + noise, ex @ slope.T + test_noise
            truth = information((slope, np.eye(2), np.zeros(2)), prior, 1)
            np.testing.assert_allclose(truth["syn_bits"], 0. if name == "single" else .5 * np.log2(4 / 3),
                                       atol=1e-12, rtol=0)
            estimates = {}
            for ridge in RIDGES:
                fit = channel(x, y, ridge)
                estimates[str(ridge)] = {**information(fit, prior, 1), **predictive_scores(fit, ex, ey)}
            mechanisms[name] = {"truth": truth, "estimates": estimates}
        records.append({"pair": label, "absolute_training_correlation": abs(r), "mechanisms": mechanisms,
                        "heldout_response_mean_difference_rms": float(np.sqrt(np.mean((ex[:, 0] - ex[:, 1])**2)))})
    return records


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seeg-root", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    root = args.seeg_root.resolve()
    sys.path.insert(0, str(root))
    from experiments.roi_pc1.atlas100_high_frequency_audit import _clean_trials

    meta = root / "experiments/incremental_superbrain/results/channel_quality_freeze_20261030"
    clean = _clean_trials(pd.read_csv(meta / "subject_trials.csv", keep_default_na=False),
                          pd.read_csv(meta / "raw_qc_flags.csv", keep_default_na=False))
    channels = pd.read_csv(meta / "channels.csv", keep_default_na=False)
    subjects = []
    for order, label in zip(SUBJECT_ORDERS, "ABC"):
        epochs, blocks, splits = load_subject(root, clean, channels, order)
        readings = real_readout(epochs, blocks, splits, "raw_voltage")
        readings += real_readout(carrier(epochs), blocks, splits, "high_gamma_carrier")
        train = np.isin(blocks, splits[0])
        voltage = scale_by_train(epochs, train)
        var, initial_radius = fit_var(voltage[train])
        simulated = var.trajectories(np.random.default_rng(61092), int((~train).sum()), POST.stop)
        held = statistics(voltage[~train])
        surrogate = statistics(simulated)
        calibration = {
            "observed_heldout": held, "matched_gaussian_var": surrogate,
            "band_power_js_distance": float(jensenshannon(
                held["band_fraction_median"], surrogate["band_fraction_median"], base=2)),
            "spectral_radius_before_stabilization": initial_radius,
            "spectral_radius": var.radius,
            "train_test_matched_trial_counts": [int(train.sum()), int((~train).sum())],
        }
        simulations = evaluate_synthetic(var, range(612100, 612104), 8000, (32,))
        replay = compare_replay(epochs, train)
        results = {"sample": label, "real": readings, "calibration": calibration,
                   "calibrated_simulations": simulations, "known_response_replay": replay}
        if power_statistics(voltage[train])["peak_50_hz_ratio"] > 100:
            line = fit_shared_line_var(voltage[train])
            line_trials = line.trajectories(np.random.default_rng(61092), int((~train).sum()), POST.stop)
            line_statistics = statistics(line_trials)
            results["shared_line_var"] = {
                "model": "VAR(12) with a separately fitted stationary Gaussian 50-Hz component",
                "training_peak_ratio_threshold": 100,
                "matched_statistics": line_statistics,
                "band_power_js_distance": float(jensenshannon(
                    held["band_fraction_median"], line_statistics["band_fraction_median"], base=2)),
                "records": evaluate_synthetic(line, range(612100, 612104), 8000, (32,)),
            }
        subjects.append(results)
        print(f"Sample {label}: real, calibrated simulation, and 2x2 replay verified", flush=True)
    write_json(args.output, {**metadata(), "var_order": ORDER, "var_fit_ridge": FIT_RIDGE,
                            "acf_lags_ms": (LAGS * 1000 / FS).tolist(), "subjects": subjects})


if __name__ == "__main__":
    main()
