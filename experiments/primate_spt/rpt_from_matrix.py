"""Rebuild the one-step target RPT from just a binary matrix on stdin.

Run as an isolated child of audit_inputs.py. No ROI names, coordinates,
reference tree, comparison code, saved outputs or colors are needed.
"""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from multiway_spt import build_canonical_multiway_tree, gaussian_multiway_score

TOL_BITS = 1e-10


def rebuild(a):
    n = len(a)
    if a.shape != (n, n) or set(np.unique(a)) != {0, 1}:
        raise ValueError("Expected a square binary adjacency matrix")
    # Mean signal variance = 1. The identity is unit independent response noise.
    signal = a @ a.T / (a.sum() / n)
    cov_y = np.eye(n) + signal
    precision_y = np.linalg.inv(cov_y)
    # In this model the RPT residual uses log determinants of principal
    # submatrices of the output precision. No reverse dynamics are fitted.
    cost = gaussian_multiway_score(precision_y, syn_tolerance_bits=TOL_BITS)
    stats = {}
    tree = build_canonical_multiway_tree(
        range(n), cost, tau=0.0, tau_rel=0.0, eps_zero=0.0, tol=TOL_BITS, search_stats=stats
    )

    # Independent forward check via H(Y)-H(Y_outside)-H(noise_inside).
    def half_logdet(v):
        sign, logdet = np.linalg.slogdet(v)
        if sign != 1:
            raise ArithmeticError("Invalid covariance determinant")
        return float(logdet / (2 * np.log(2)))

    full = half_logdet(cov_y)
    nodes = tree.nodes()
    budgets = {}
    errors = []
    rows = []
    for node in nodes:  # postorder, including all singleton targets
        outside = np.array(sorted(tree.block - node.block), dtype=int)
        budget = full - half_logdet(cov_y[np.ix_(outside, outside)])
        budgets[node.block] = budget
        if not node.is_leaf:
            direct = budget - sum(budgets[c.block] for c in node.children)
            errors.append(direct - node.score)
        rows.append(
            {
                "members": sorted(node.block),
                "children": [sorted(c.block) for c in node.children],
                "conditional_ei_bits": budget,
                "psi_bits": None if node.is_leaf else node.score,
                "min_cut_bits": None if node.is_leaf else min(v for _, v in node.cut_table),
            }
        )

    leaf_sum = sum(budgets[node.block] for node in nodes if node.is_leaf)
    redundancy = sum(node.score for node in nodes if not node.is_leaf)
    gap = full - leaf_sum - redundancy
    if abs(gap) > TOL_BITS or max(map(abs, errors)) > TOL_BITS:
        raise ArithmeticError("RPT decomposition or forward conditional EI check failed")
    return {
        "nodes": rows,
        "joint_ei_bits": full,
        "leaf_sum_bits": leaf_sum,
        "net_redundancy_bits": redundancy,
        "closure_bits": gap,
        "max_budget_residual_error_bits": max(map(abs, errors)),
        "audit": cost.audit,
        "search": stats,
    }


if __name__ == "__main__":
    print(json.dumps(rebuild(np.loadtxt(sys.stdin)), allow_nan=False))
