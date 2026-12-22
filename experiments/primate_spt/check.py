"""Numbering invariance, gain sensitivity, and small exact subproblem checks."""

import json
from itertools import combinations

import numpy as np
from evaluate import ROOT, lca, match, reference, triples
from run import HERE, TOL_BITS, N, read_table, solve

# The experiment module locates the sibling research checkout.
# isort: split
from core import all_bipartitions
from multiway_spt import bipartition_from_multiway, gaussian_multiway_score, pairwise_min_cut_matrix


def small_checks(A, rng):
    cov = np.linalg.inv(np.eye(N) + A.T @ A / (A.sum() / N))
    score = gaussian_multiway_score(cov, syn_tolerance_bits=TOL_BITS)
    binary = bipartition_from_multiway(score)
    gap = 0.0
    cases = 0
    for n in (6, 8, 10):
        for _ in range(4):
            ids = sorted(rng.choice(N, size=n, replace=False).tolist())
            lam = pairwise_min_cut_matrix(ids, binary)[1]
            ref = np.full_like(lam, np.inf)
            for a, b in all_bipartitions(ids):
                mask = np.array([i in a for i in ids])
                cross = mask[:, None] != mask
                ref[cross] = np.minimum(ref[cross], binary(a, b))
            tri = np.triu_indices(n, 1)
            gap = max(gap, float(np.max(abs(ref[tri] - lam[tri]))))
            cases += 1
    assert gap <= TOL_BITS
    return {"n_cases": cases, "max_difference_bits": gap, "audit": score.audit}


def check():
    A = read_table("s001")
    xyz = read_table("s002")
    assert xyz.shape == (N, 3) and np.isfinite(xyz).all()
    rng = np.random.default_rng(20261222)
    order = rng.permutation(N)
    idx = np.array(list(combinations(range(N), 3))).T
    ref, boxes, _ = reference(A)
    tr = triples(lca(ref), idx)
    mask = tr >= 0
    out = {}
    for mode, W in (("forward", A), ("transpose", A.T)):
        rows = out[mode] = {"small": small_checks(W, rng)}
        original = json.loads((HERE / (mode + ".json")).read_text())
        original_map = {frozenset(x["members"]): x["xi_bits"] for x in original["nodes"]}
        for gain in (1.0, 0.5, 2.0):
            trial = solve(W[np.ix_(order, order)], gain=gain)
            nodes = {
                frozenset((order[np.array(x["members"]) - 1] + 1).tolist()): x["xi_bits"]
                for x in trial["nodes"]
            }
            row = rows[str(gain)] = {key: trial[key] for key in ("audit", "search", "closure_bits")}
            row.update(
                shared=len(nodes.keys() & original_map.keys()) - 1,
                clades=len(nodes) - 1,
                agreement=float((triples(lca(nodes), idx)[mask] == tr[mask]).mean()),
                j=[match(b, nodes.keys() - {ROOT})["j"] for b in boxes],
            )
            if gain == 1.0:
                assert nodes.keys() == original_map.keys()
                row["max_diff_bits"] = max(abs(v - original_map[g]) for g, v in nodes.items())
                assert row["max_diff_bits"] < TOL_BITS
            print(mode, gain, row["shared"], row["clades"], row["agreement"], row["j"], flush=True)
    (HERE / "checks.json").write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    check()
