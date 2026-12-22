"""One-step structural probes of the Chen et al. macaque network. See README."""

import hashlib
import json
import os
import sys
from pathlib import Path
from time import perf_counter

import numpy as np

HERE = Path(__file__).resolve().parent
DEFAULT = HERE.parents[2] / "eid-multitarget-research" / "experiments" / "ci_bieid"
sys.path.insert(0, os.getenv("MULTIWAY_DIR", str(DEFAULT)))
from multiway_spt import build_canonical_multiway_tree, gaussian_multiway_score

TOL_BITS = 1e-10
N = 103
FILES = {
    "s001": "95b596cba5787547c8bd9041a00614645c4b5e7c0380c3158d3ac172d8bab906",
    "s002": "860ed798b7c714f6b9feb56e6019780965a9d349b21732a83a8cf7f9e9e32812",
}


def read_table(stem):
    path = HERE / (stem + ".txt")
    if hashlib.sha256(path.read_bytes()).hexdigest() != FILES[stem]:
        raise ValueError(f"Unexpected supplement: {path}")
    return np.loadtxt(path)


def members(s):
    return [int(i) + 1 for i in sorted(s)]


def solve(A, gain=1.0):
    # One common target and moment-constrained max-entropy intervention.
    # Mean signal variance across outputs = gain**2, noise variance = 1.
    W = gain * A / np.sqrt(A.sum() / N)
    C = np.linalg.inv(np.eye(N) + W.T @ W)
    score = gaussian_multiway_score(C, syn_tolerance_bits=TOL_BITS)
    stats = {}
    tree = build_canonical_multiway_tree(
        range(N), score, tau=0.0, tau_rel=0.0, eps_zero=0.0, tol=TOL_BITS, search_stats=stats
    )
    total = score([frozenset([i]) for i in range(N)])
    nodes = [n for n in tree.nodes() if not n.is_leaf]
    err = sum(n.score for n in nodes) - total
    assert abs(err) < TOL_BITS
    assert sorted(n for x in tree.nodes() if x.is_leaf for n in x.block) == list(range(N))
    assert all(
        sum(len(c.block) for c in n.children) == len(n.block)
        and frozenset().union(*(c.block for c in n.children)) == n.block
        for n in nodes
    )

    def pack(n):
        return {
            "members": members(n.block),
            "xi_bits": n.score,
            "children": [members(c.block) for c in n.children],
            "min_cut_bits": min(v for _, v in n.cut_table),
        }

    return {
        "nodes": [pack(n) for n in nodes],
        "total_bits": total,
        "closure_bits": err,
        "search": stats,
        "audit": score.audit,
        "zero_columns": members(np.where(~A.any(0))[0]),
    }


if __name__ == "__main__":
    A = read_table("s001")
    assert A.shape == (N, N) and A.sum() == 2518 and set(np.unique(A)) == {0, 1}
    for name, matrix in [("forward", A), ("transpose", A.T)]:
        start = perf_counter()
        trial = solve(matrix)
        (HERE / (name + ".json")).write_text(json.dumps(trial, allow_nan=False) + "\n")
        print(name, round(perf_counter() - start, 2), {k: v for k, v in trial.items() if k != "nodes"})
        print("Splits without singleton children OR with more than two children:")
        print(
            [
                [len(c) for c in n["children"]]
                for n in trial["nodes"]
                if min(map(len, n["children"])) > 1 or len(n["children"]) > 2
            ],
            flush=True,
        )
