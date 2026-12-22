"""Compare fixed SPT outputs to a label-free reconstruction of Fig. 8A."""

import json
from itertools import combinations

import numpy as np
from run import HERE, TOL_BITS, N, read_table
from scipy.cluster.hierarchy import cophenet, linkage
from scipy.spatial.distance import squareform
from scipy.stats import spearmanr

# Approximate size and height of the six boxes in Fig. 8A.
# Tree 4 has 6 somatosensory members plus one other. No member IDs used here.
BOXES = [(9, 0.67), (38, 0.55), (4, 0.0), (7, 0.14), (15, 0.30), (4, 0.28)]
IDS = np.arange(1, N + 1)
ROOT = frozenset(IDS.tolist())


def reference(A):
    Z = linkage(A, method="single", metric="jaccard")
    assert np.allclose(Z[-3:, 2], [0.725, 0.75, 0.909], atol=0.001)
    # A single height can be shared by multiple consecutive linkage steps.
    # Collapse arbitrary binary tie resolutions in the reference topology.
    H = squareform(cophenet(Z))
    groups = {}
    for i, row in enumerate(H):
        for height in np.unique(row):
            group = frozenset(IDS[row <= height].tolist())
            if len(group) >= 2:
                groups[group] = float(height)
    boxes = []
    for size, height in BOXES:
        candidates = [g for g, h in groups.items() if len(g) == size and abs(h - height) < 0.01]
        if len(boxes) == 5:
            # Two four-leaf branches reach ~0.28. In Fig. 8A T6 is the
            # sister of T5, and their common parent is at ~0.326.
            candidates = [g for g in candidates if abs(groups.get(g | boxes[4], 1.0) - 0.326) < 0.01]
        assert len(candidates) == 1, (size, height, candidates)
        boxes.append(candidates[0])
    assert len(set().union(*boxes)) == sum(map(len, boxes)) == 77
    return groups, boxes, Z


def lca(groups):
    # Smallest common branch size, independent of vertical scaling.
    M = np.full((N, N), N, dtype=int)
    for group in sorted(groups, key=len, reverse=True):
        ix = np.array(sorted(group)) - 1
        M[np.ix_(ix, ix)] = len(ix)
    np.fill_diagonal(M, 1)
    return M


def triples(M, triplet_indices):
    a, b, c = triplet_indices
    pairs = np.stack([M[a, b], M[a, c], M[b, c]])
    return np.where(pairs.min(0) == pairs.max(0), -1, pairs.argmin(0))


def match(group, candidates):
    # Post hoc best overlap anywhere in the tree. Nodes may be reused.
    def key(c):
        return (-len(c & group) / len(c | group), len(c), sorted(c))

    c = min(candidates, key=key)
    j = len(c & group) / len(c | group)
    return {
        "j": j,
        "found": sorted(c) if j else None,
        "shared": len(c & group),
        "missing": sorted(group - c),
        "extra": sorted(c - group) if j else None,
    }


def verify_channel(A, nodes, target):
    # Cross-check every selected split with a separate forward EI calculation.
    # For RPT: B(J)=I(X;Y_J | Y_complement)=H(Y)-H(Y_comp)-H(noise_J).
    # For SPT: EI(J)=H(Y)-H(Y|X_J). Unit noise, constants cancel.
    W = A / np.sqrt(A.sum() / N)
    cov = np.eye(N) + W @ W.T

    def h(M):
        sign, logdet = np.linalg.slogdet(M)
        assert sign == 1
        return 0.5 * logdet / np.log(2)

    full = h(cov)

    def budget(g):
        out = np.array(sorted(ROOT - set(g)), dtype=int) - 1
        return full - h(cov[np.ix_(out, out)] if target else np.eye(N) + W[:, out] @ W[:, out].T)

    vals = np.array([budget(n["members"]) - sum(map(budget, n["children"])) for n in nodes])
    bad = vals < -TOL_BITS
    if bad.any():
        raise ArithmeticError(f"minimum={vals.min()}, threshold={-TOL_BITS}, count={bad.sum()} bits")
    err = np.max(abs(vals - np.array([n["xi_bits"] for n in nodes])))
    assert err < TOL_BITS
    return {
        "max_diff_bits": err,
        "minimum_bits": vals.min(),
        "negative_count": int((vals < 0).sum()),
        "tolerance_bits": TOL_BITS,
        "full_ei_bits": full,
    }


def degree_tree(degree):
    # Strip all current minimum-degree singletons in one round. Never break ties by ID.
    return {frozenset(IDS[degree >= v].tolist()) for v in np.unique(degree) if (degree >= v).sum() >= 2}


def compare(A):
    ref, boxes, _ = reference(A)
    out = {"reference": [sorted(g) for g in boxes], "ref_clades": len(ref) - 1}
    idx = np.array(list(combinations(range(N), 3))).T
    pair = np.triu_indices(N, k=1)
    ref_mat = lca(ref)
    resolved = triples(ref_mat, idx)
    mask = resolved != -1
    out.update(total_triples=len(mask), reference_resolved=int(mask.sum()))
    for mode in ("forward", "transpose", "out_degree", "in_degree"):
        result = {}
        if mode.endswith("degree"):
            groups = degree_tree(A.sum(0 if mode == "out_degree" else 1))
        else:
            nodes = json.loads((HERE / (mode + ".json")).read_text())["nodes"]
            result["check"] = verify_channel(A, nodes, mode == "transpose")
            groups = {frozenset(n["members"]) for n in nodes}
            assert len(groups) == len(nodes) and ROOT in groups
            result["multiway"] = sum(len(n["children"]) > 2 for n in nodes)
            result["peeling"] = sum(sum(len(c) > 1 for c in n["children"]) == 1 for n in nodes)
            # Exploratory readout after examining the tree. Select branch points
            # by topology only, without touching the original search.
            forks = [n for n in nodes if sum(len(c) > 1 for c in n["children"]) > 1]
            children = {frozenset(c) for n in forks for c in n["children"] if len(c) > 1}
            result["split_groups"] = len(forks)
            result["fork_sizes"] = [list(map(len, n["children"])) for n in forks]
            result["fork_j"] = [match(g, children)["j"] for g in boxes] if children else None
        M = lca(groups)
        t = triples(M, idx)
        result.update(
            clades=len(groups) - 1,
            exact_clades=len(set(ref) & groups) - 1,
            boxes=[match(g, groups - {ROOT}) for g in boxes],
            exact_boxes=sum(g in groups for g in boxes),
            triplet_same=int((t[mask] == resolved[mask]).sum()),
            unresolved=int((t[mask] < 0).sum()),
            rho=float(spearmanr(ref_mat[pair], M[pair]).statistic),
        )
        # Expected agreement under random relabelling preserving the entire tree shape.
        result["agreement"] = result["triplet_same"] / int(mask.sum())
        result["expected_random"] = float(np.mean(t >= 0) / 3)
        out[mode] = result
    return out


if __name__ == "__main__":
    results = compare(read_table("s001"))
    (HERE / "comparison.json").write_text(json.dumps(results, allow_nan=False, indent=2) + "\n")
    for k, v in results.items():
        if isinstance(v, dict):
            print(k, {name: val for name, val in v.items() if name != "boxes"})
            print("Jaccard", np.round([b["j"] for b in v["boxes"]], 3))
        else:
            print(k, v)
