"""Rebuild the requested panels from fresh records and compare to the original run."""

import argparse
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np
from reproduce import BIT_TOLERANCE, FREQUENCIES, LEFT_RHOS, LEFT_SEEDS, RIGHT_SEEDS, ROOT, WIDTHS
from scipy.stats import t

matplotlib.use("Agg")


def read(path):
    return json.loads(path.read_text())


def as_json(path, value):
    path.write_text(json.dumps(value, allow_nan=False, indent=2) + "\n")


def left_rows():
    old = {}
    for path in (
        ROOT / "results/cluster_603466/factorial",
        ROOT / "dense/results/cluster_604411/records",
    ):
        for p in sorted(path.glob("task_*.json")):
            row = read(p)
            if row["n"] == 8000 and row["role"] in ("confirm", "densify"):
                key = (row["seed"], row["rho"])
                if key in old:
                    raise ValueError(f"Duplicate copula reference {key}")
                old[key] = row
    assert set(old) == {(s, r) for s in LEFT_SEEDS for r in LEFT_RHOS}
    return old


def interval(x):
    x = np.asarray(x)
    mean = float(x.mean())
    half = float(t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x)))
    return [mean, mean - half, mean + half]


def maxgap(actual, old):
    return float(np.max(np.abs(np.asarray(actual) - np.asarray(old))))


def compare_copula(cases, dest):
    old = left_rows()
    (truth,) = {r["truth"] for r in old.values()}
    methods = ("observed", "rw", "mlp_original")
    summaries, deltas = [], {m: [] for m in methods}
    for rho in LEFT_RHOS:
        rows = [cases[seed]["cases"][str(rho)]["estimates"] for seed in LEFT_SEEDS]
        reference = [old[(seed, rho)]["estimates"] for seed in LEFT_SEEDS]
        intervals = {}
        for method in methods:
            now, then = [r[method] for r in rows], [r[method] for r in reference]
            deltas[method].append((maxgap(now, then), maxgap(interval(now), interval(then))))
            intervals[method] = interval(now)
        summaries.append({"rho": rho, "estimates": intervals})
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7.2, 3.8), constrained_layout=True)
    ax.axhline(truth, color="#252525", linestyle="--", linewidth=0.9, label="EI truth")
    for method, label, marker, color in (
        ("observed", "Observed MI (TM)", "s", "#76578b"),
        ("rw", "RW-EI", "o", "#a23242"),
        ("mlp_original", "MLP-EI", "D", "#254b81"),
    ):
        v = np.asarray([r["estimates"][method] for r in summaries])
        ax.errorbar(
            LEFT_RHOS,
            v[:, 0],
            yerr=[v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]],
            marker=marker,
            markersize=4,
            capsize=2.5,
            color=color,
            label=label,
        )
    ax.set(
        title="Observed MI and EI (N = 8,000)",
        xlabel="Copula parameter ρ",
        ylabel="Information (bits)",
        xticks=LEFT_RHOS,
    )
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False)
    fig.savefig(dest, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return {
        "truth_ei_bits": truth,
        "levels": summaries,
        "historical_max_abs_seed_delta_bits": {m: max(x[0] for x in v) for m, v in deltas.items()},
        "historical_max_abs_plotted_mean_or_ci_delta_bits": {
            m: max(x[1] for x in v) for m, v in deltas.items()
        },
    }


def compare_frequency(cases, dest):
    sys.path.insert(0, str(ROOT / "sine_frequency" / "width_comparison"))
    from analyze_widths import errors_by_frequency, frequency_analysis, plot_frequencies

    history = ROOT / "sine_frequency" / "results" / "primary" / "records.json"
    original = read(history)
    path = ROOT / "sine_frequency" / "width_comparison" / "results"
    old_wide = {(r["seed"], r["width"]): r for r in read(path / "evaluation" / "records.json")["records"]}
    old = {**old_wide, **{(r["seed"], 32): r for r in original["records"]}}
    prior_summary = read(path / "summary.json")
    truth = original["truth"]["ei_bits"]
    baseline = {"records": [cases[(s, 32)] for s in RIGHT_SEEDS]}
    summary = errors_by_frequency(
        baseline, cases, truth, frequency_analysis.bootstrap_indices(len(RIGHT_SEEDS), 32548)
    )
    deltas, ci_deltas, verdict_changes = {}, {}, []
    for route in ("rw", *WIDTHS):
        width, tag = (32, "rw") if route == "rw" else (route, "mlp")
        new, ref = [
            [d[(s, width)]["phase_zero"][str(k)][tag]["ei_bits"] for s in RIGHT_SEEDS for k in FREQUENCIES]
            for d in (cases, old)
        ]
        deltas[route] = maxgap(new, ref)
        ci = []
        for k in FREQUENCIES:
            items = summary[k]["routes"][route], prior_summary["by_frequency"][str(k)]["routes"][str(route)]
            ci.append(
                maxgap(
                    [items[0]["mae_bits"], *items[0]["mae_ci95_bits"]],
                    [items[1]["mae_bits"], *items[1]["mae_ci95_bits"]],
                )
            )
        ci_deltas[route] = max(ci)
    for k in FREQUENCIES:
        prev = prior_summary["by_frequency"][str(k)]["adjacent_width_comparisons"]
        for pair, result in summary[k]["adjacent_width_comparisons"].items():
            if result["verdict"] != prev[pair]["verdict"]:
                verdict_changes.append([k, pair, prev[pair]["verdict"], result["verdict"]])
    hashes = {
        field: sum(row[field] == old[key][field] for key, row in cases.items())
        for field in ("shared_arrays_sha256", "weights_sha256")
    }
    for seed in RIGHT_SEEDS:
        if any(len({cases[(seed, w)][field] for w in WIDTHS}) != 1 for field in hashes):
            raise ValueError(f"Width variants did not share input arrays and weights at seed {seed}.")
    plot_frequencies(summary, dest)
    return {
        "truth_ei_bits": truth,
        "by_frequency": summary,
        "historical_max_abs_seed_delta_bits": deltas,
        "historical_max_abs_plotted_mae_or_ci_delta_bits": ci_deltas,
        "historical_width_verdict_changes": verdict_changes,
        "historical_exact_hash_matches_out_of_180": hashes,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("directory", type=Path)
    a = p.parse_args()
    dest = a.directory
    output = sorted((dest / "records").glob("task_*.json"))
    assert len(output) == 210, f"Expected 210 complete tasks, found {len(output)}."
    rows = [read(f) for f in output]
    assert [r["task"] for r in rows] == list(range(210)) and not any(r["smoke"] for r in rows)
    left = {r["seed"]: r for r in rows if r["panel"] == "copula"}
    right = {(r["seed"], r["width"]): r for r in rows if r["panel"] == "frequency"}
    assert set(left) == set(LEFT_SEEDS)
    assert set(right) == {(s, w) for s in RIGHT_SEEDS for w in WIDTHS}
    assert all(set(map(float, r["cases"])) == set(LEFT_RHOS) for r in left.values())
    assert all(set(map(int, r["phase_zero"])) == set(FREQUENCIES) for r in right.values())
    for (_, width), row in right.items():
        assert all(c["parameter_count"] == width**2 + 5 * width + 1 for c in row["phase_zero"].values())
    gaps = {
        group: max(max(c["reader_delta"].values()) for r in entries for c in r[key].values())
        for group, entries, key in (
            ("copula", left.values(), "cases"),
            ("frequency", right.values(), "phase_zero"),
        )
    }
    assert all(np.isfinite(d) and d <= BIT_TOLERANCE for d in gaps.values())
    runtimes = [json.loads(s) for s in sorted({json.dumps(r["runtime"], sort_keys=True) for r in rows})]
    as_json(
        dest / "comparison.json",
        {
            "raw_tasks": len(rows),
            "fresh_mlp_fits": 210 + 60 * 3 * 13,
            "runtime": runtimes,
            "same_array_reader_max_abs_delta_bits": gaps,
            "reader_parity_threshold_bits": BIT_TOLERANCE,
            "copula": compare_copula(left, dest / "copula.png"),
            "frequency": compare_frequency(right, dest / "frequency.png"),
        },
    )
    print(f"Validated {len(rows)} tasks; reader parity: {gaps}")


if __name__ == "__main__":
    main()
