"""Separate fit errors of saved MFE students without training or model selection."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from mfe_distill import student


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@torch.inference_mode()
def predict(model, values):
    batches = torch.from_numpy(values.reshape(-1, 9)).split(2048)
    return torch.cat([model(batch) for batch in batches]).double().numpy()


def diagnose(results, stage, weights):
    torch.set_num_threads(1)
    prepared = json.loads((results / "prepared.json").read_text())
    formal = json.loads((results / "formal_summary.json").read_text())
    data = dict(np.load(stage / "run/student_data.npz"))
    # Verify the data against the previously frozen transfer manifest.
    for line in (results / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split(maxsplit=1)
        if Path(name) == Path("run/student_data.npz"):
            assert sha256(stage / name) == digest
            break
    else:
        raise ValueError("The frozen student-data fingerprint is missing.")
    rows = []
    for row in formal["fits"]:
        if row["family"] not in ("A4", "SPT", "R3", "A4+"):
            continue
        saved = torch.load(weights / row["checkpoint"], weights_only=True, map_location="cpu")
        assert saved["best"]["step"] == row["best_step"]
        assert saved["config"] == {
            key: row[key] for key in ("phase", "family", "seed", "group", "lr", "decay")
        }
        model = student(row["family"], prepared["tree_architectures"])
        model.load_state_dict(saved["best"]["weights"])
        model.eval()
        ids = prepared["formal_train_ids"][row["group"]]
        natural = predict(model, data["train_x"][ids])
        query = predict(model, data["regular_x"])
        validation = predict(model, data["validation_x"])
        truth_mse = np.mean((natural - data["train_y"][ids].ravel())**2)
        teacher_mse = np.mean((natural - data["train_teacher"][ids].ravel())**2)
        query_mse = np.mean((query - data["regular_y"])**2)
        validation_nrmse = np.sqrt(np.mean((validation - data["validation_y"].ravel())**2))
        np.testing.assert_allclose(validation_nrmse, row["best_validation_nrmse"], atol=2e-6, rtol=0)
        rows.append({
            "family": row["family"], "group": row["group"], "seed": row["seed"],
            "best_step": row["best_step"],
            "train_truth_nrmse": float(np.sqrt(truth_mse)),
            "train_teacher_nrmse": float(np.sqrt(teacher_mse)),
            "common_query_teacher_nrmse": float(np.sqrt(query_mse)),
            "common_objective_mse": float(.5 * truth_mse + .25 * teacher_mse + .25 * query_mse),
            "validation_nrmse": float(validation_nrmse),
        })
    assert len(rows) == 60
    metrics = ("train_truth_nrmse", "train_teacher_nrmse", "common_query_teacher_nrmse",
               "common_objective_mse", "validation_nrmse")
    means = {
        family: {metric: float(np.mean([r[metric] for r in rows if r["family"] == family]))
                 for metric in metrics}
        for family in ("A4", "SPT", "R3", "A4+")
    }
    paths = {}
    for family, structure in prepared["tree_architectures"].items():
        depths = {}

        def visit(index, depth, structure, depths):
            if index < 9:
                depths[str(structure["leaf_order"][index] + 1)] = depth
            else:
                for child in structure["children"][index - 9]:
                    visit(child, depth + 1, structure, depths)

        visit(9 + len(structure["children"]) - 1, 0, structure, depths)
        paths[family] = {
            "internal_merges_by_one_based_source": depths,
            "gelu_count_by_one_based_source": {key: 1 + 2 * depth for key, depth in depths.items()},
        }
    return {
        "scope": "post-hoc evaluation of existing validation-best models; no new training or test selection",
        "input_sha256": {name: sha256(results / name) for name in
                         ("prepared.json", "formal_summary.json", "test_results.json")},
        "models_checked": len(rows), "means": means, "tree_paths": paths, "rows": rows,
        "limitations": [
            "All errors use the original natural-training target standard deviation.",
            "A4+ common-query error is a diagnostic; it is not its extended-pool training objective.",
            "These forward evaluations do not distinguish optimization difficulty from function-class limitations.",
            "No matched truth-only student exists in the formal comparison.",
        ],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path(__file__).parent / "results/mfe_student_comparison")
    parser.add_argument("--stage", type=Path, required=True, help="Existing transfer directory with run/student_data.npz.")
    parser.add_argument("--weights", type=Path, required=True, help="Existing directory containing formal/*.pt.")
    args = parser.parse_args()
    print(json.dumps(diagnose(args.results, args.stage, args.weights), indent=2, allow_nan=False))
