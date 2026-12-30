"""Verification suite and publication figures for Full-Lattice Bilateral EID.

Verifies all theoretical theorems on exact discrete and linear Gaussian systems
and generates the four figures for docs/reports/full_lattice_bilateral_eid_2026-12-29.md.

Units: bits (log2).
Non-negativity tolerance for PEID/SPT/RPT audit: 1e-12 bit (no silent clipping).
"""

from __future__ import annotations

import itertools
import json
import math
from pathlib import Path
import numpy as np
from scipy.optimize import linprog
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.patches import Rectangle

ROOT = Path(__file__).resolve().parents[2]
FIG_DIR = ROOT / "fig" / "full_lattice_bilateral_20261229"
REPORT_ASSETS_DIR = ROOT / "docs" / "reports" / "assets" / "full_lattice_bilateral_20261229"
OUT_JSON = Path(__file__).resolve().parent / "audit_results.json"


def save_fig(fig, filename: str) -> None:
    for out_dir in (FIG_DIR, REPORT_ASSETS_DIR):
        out_dir.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_dir / filename, dpi=300, bbox_inches="tight", pad_inches=0.10)

SYN_TOL_BITS = 1e-12


def all_nonempty(n: int) -> list[tuple[int, ...]]:
    return [tuple(c) for r in range(1, n + 1) for c in itertools.combinations(range(n), r)]


def subset_label(t: tuple[int, ...]) -> str:
    return "".join(str(i + 1) for i in t)


def entropy_bits(probs: np.ndarray) -> float:
    p = probs[probs > 0]
    return -float(np.sum(p * np.log2(p)))


def compute_discrete_H(P: np.ndarray, n: int, m: int) -> dict[tuple[int, ...], float]:
    tot = n + m
    H: dict[tuple[int, ...], float] = {}
    for mask in range(1 << tot):
        axes = tuple(i for i in range(tot) if (mask >> i) & 1)
        if not axes:
            H[axes] = 0.0
        else:
            axes_sum = tuple(i for i in range(tot) if i not in axes)
            marg = P.sum(axis=axes_sum) if axes_sum else P
            H[axes] = entropy_bits(marg.ravel())
    return H


def discrete_H_from_func(n: int, m: int, func, d_y: int = 2) -> dict[tuple[int, ...], float]:
    P = np.zeros((2,) * n + (d_y,) * m, dtype=float)
    w = 1.0 / (2 ** n)
    for xs in itertools.product((0, 1), repeat=n):
        ys = func(xs)
        P[xs + ys] += w
    return compute_discrete_H(P, n, m)


def gaussian_H(W: np.ndarray, D: np.ndarray) -> dict[tuple[int, ...], float]:
    m, n = W.shape
    Sigma = np.block([[np.eye(n), W.T], [W, W @ W.T + D]])
    tot = n + m
    H: dict[tuple[int, ...], float] = {}
    c = 0.5 * math.log2(2.0 * math.pi * math.e)
    ln2 = math.log(2.0)
    for mask in range(1 << tot):
        axes = tuple(i for i in range(tot) if (mask >> i) & 1)
        if not axes:
            H[axes] = 0.0
        else:
            sign, logdet = np.linalg.slogdet(Sigma[np.ix_(axes, axes)])
            if sign <= 0:
                raise ValueError("Non-positive-definite covariance submatrix.")
            H[axes] = len(axes) * c + 0.5 * float(logdet) / ln2
    return H


def ei_raw(H: dict[tuple[int, ...], float], n: int, A: tuple[int, ...], K: tuple[int, ...]) -> float:
    yK = tuple(n + j for j in K)
    return H[A] + H[yK] - H[A + yK]


def ei_cond(H: dict[tuple[int, ...], float], n: int, m: int, A: tuple[int, ...], J: tuple[int, ...]) -> float:
    yM = tuple(n + j for j in range(m))
    yJbar = tuple(n + j for j in range(m) if j not in J)
    return (H[A] + H[yM] - H[A + yM]) - (H[A] + H[yJbar] - H[A + yJbar])


def coi_cond(H: dict[tuple[int, ...], float], vars_t: tuple[int, ...], cond_t: tuple[int, ...]) -> float:
    val = 0.0
    for r in range(1, len(vars_t) + 1):
        sgn = (-1) ** (r - 1)
        for comb in itertools.combinations(vars_t, r):
            uc = tuple(sorted(comb + cond_t))
            val += sgn * (H[uc] - H[cond_t])
    return val


def compute_full_lambda(H: dict[tuple[int, ...], float], n: int, m: int):
    subs_N = all_nonempty(n)
    subs_M = all_nonempty(m)
    Phi = {(A, J): ei_cond(H, n, m, A, J) for A in subs_N for J in subs_M}
    Lam = {}
    for A in subs_N:
        for J in subs_M:
            s = 0.0
            for rA in range(1, len(A) + 1):
                for S in itertools.combinations(A, rA):
                    for rJ in range(1, len(J) + 1):
                        for T in itertools.combinations(J, rJ):
                            s += ((-1) ** ((len(A) - rA) + (len(J) - rJ))) * Phi[(S, T)]
            Lam[(A, J)] = s
    return subs_N, subs_M, Phi, Lam


def lambda_to_array(Lam: dict, subs_N: list, subs_M: list) -> np.ndarray:
    mat = np.zeros((len(subs_N), len(subs_M)), dtype=float)
    for i, A in enumerate(subs_N):
        for j, J in enumerate(subs_M):
            mat[i, j] = Lam[(A, J)]
    return mat


def lca_fibers(tree_children: dict[tuple[int, ...], list[tuple[int, ...]]], root: tuple[int, ...]):
    nodes: list[tuple[int, ...]] = []
    fibers: dict[tuple[int, ...], list[tuple[int, ...]]] = {}

    def dfs(u: tuple[int, ...]):
        chs = tree_children.get(u, [])
        for c in chs:
            dfs(c)
        nodes.append(u)
        ch_sets = [set(c) for c in chs]
        fib = []
        for r in range(1, len(u) + 1):
            for S in itertools.combinations(u, r):
                setS = set(S)
                if not any(setS <= cs for cs in ch_sets):
                    fib.append(S)
        fibers[u] = fib

    dfs(root)
    return nodes, fibers


def tree_table_from_phi(Phi: dict, tx_ch: dict, rx: tuple[int, ...], ty_ch: dict, ry: tuple[int, ...]):
    nx, fx = lca_fibers(tx_ch, rx)
    ny, fy = lca_fibers(ty_ch, ry)
    Pi = {}
    for a in nx:
        for b in ny:
            val = Phi[(a, b)]
            for ca in tx_ch.get(a, []):
                val -= Phi[(ca, b)]
            for cb in ty_ch.get(b, []):
                val -= Phi[(a, cb)]
            for ca in tx_ch.get(a, []):
                for cb in ty_ch.get(b, []):
                    val += Phi[(ca, cb)]
            Pi[(a, b)] = val
    return nx, ny, fx, fy, Pi


def audit_nonneg(values: list[float], tol: float, label: str) -> dict:
    arr = np.asarray(values, dtype=float)
    min_val = float(arr.min())
    tol_band = int(np.sum((arr < 0.0) & (arr >= -tol)))
    violations = int(np.sum(arr < -tol))
    if violations > 0:
        raise AssertionError(
            f"Non-negativity violation in {label}: min={min_val:.3e}, tol={tol:.1e}, count={violations}"
        )
    return {"count": int(arr.size), "min": min_val, "tol_band_neg": tol_band, "violations": violations}


def run_all_verifications() -> dict:
    rng = np.random.default_rng(20261229)
    audit: dict = {"syn_tolerance_bits": SYN_TOL_BITS}

    # 1. All 49 elementary one-hot circuits (3->3)
    subs3 = all_nonempty(3)
    max_onehot_err = 0.0
    for A in subs3:
        for J in subs3:
            def f(xs, A=A, J=J):
                w = 0
                for i in A:
                    w ^= xs[i]
                return tuple(w if j in J else 0 for j in range(3))
            H = discrete_H_from_func(3, 3, f)
            _, _, _, Lam = compute_full_lambda(H, 3, 3)
            for S in subs3:
                for T in subs3:
                    expected = 1.0 if (S == A and T == J) else 0.0
                    max_onehot_err = max(max_onehot_err, abs(Lam[(S, T)] - expected))
    audit["onehot_49_max_err"] = max_onehot_err

    # 2. 50 random A1+A2 (3->3) systems: verify Theorems 1-3 + non-negativity of SPT/RPT & order<=2 marginals & leafxleaf
    max_coi_err = 0.0
    max_compat_ei_err = 0.0
    max_compat_phi_err = 0.0
    max_shapley_x_err = 0.0
    max_shapley_y_err = 0.0
    max_coarse_err = 0.0
    spt_vals, rpt_vals, leaf_vals, ord12_x, ord12_y = [], [], [], [], []
    neg_ord3_x = 0
    neg_ord3_y = 0
    neg_interior_trials = 0
    both_lp_feasible = 0

    # Test two Multiway tree topologies on each random 3->3 system:
    # binary ((0,1), 2) and 3-way (0, 1, 2)
    tree_specs = [
        {(0, 1, 2): [(0, 1), (2,)], (0, 1): [(0,), (1,)]},
        {(0, 1, 2): [(0,), (1,), (2,)]},
    ]

    for _ in range(50):
        px = [rng.dirichlet([1.0, 1.0]) for _ in range(3)]
        Px = px[0][:, None, None] * px[1][None, :, None] * px[2][None, None, :]
        py = [rng.dirichlet([0.6, 0.6], size=(2, 2, 2)) for _ in range(3)]
        P = (
            Px[:, :, :, None, None, None]
            * py[0][:, :, :, :, None, None]
            * py[1][:, :, :, None, :, None]
            * py[2][:, :, :, None, None, :]
        )
        H = compute_discrete_H(P, 3, 3)
        subs_N, subs_M, Phi, Lam = compute_full_lambda(H, 3, 3)

        # CoI closed form
        for A in subs_N:
            for J in subs_M:
                yJ = tuple(3 + j for j in J)
                yJbar = tuple(3 + j for j in range(3) if j not in J)
                rhs = ((-1) ** (len(A) - 1)) * coi_cond(H, A + yJ, yJbar)
                max_coi_err = max(max_coi_err, abs(Lam[(A, J)] - rhs))

        # Full compatibility
        for A in subs_N:
            setA = set(A)
            for J in subs_M:
                setJ = set(J)
                s_phi = sum(Lam[(S, T)] for S in subs_N if set(S) <= setA for T in subs_M if set(T) <= setJ)
                s_ei = sum(Lam[(S, T)] for S in subs_N if set(S) <= setA for T in subs_M if set(T) & setJ)
                max_compat_phi_err = max(max_compat_phi_err, abs(s_phi - Phi[(A, J)]))
                max_compat_ei_err = max(max_compat_ei_err, abs(s_ei - ei_raw(H, 3, A, J)))

        # Marginals and leafxleaf
        for i in range(3):
            for j in range(3):
                leaf_vals.append(Lam[((i,), (j,))])
        for A in subs_N:
            rs = sum(Lam[(A, J)] for J in subs_M)
            if len(A) <= 2:
                ord12_x.append(rs)
            elif rs < -SYN_TOL_BITS:
                neg_ord3_x += 1
        for J in subs_M:
            cs = sum(Lam[(A, J)] for A in subs_N)
            if len(J) <= 2:
                ord12_y.append(cs)
            elif cs < -SYN_TOL_BITS:
                neg_ord3_y += 1
        if any(v < -SYN_TOL_BITS for v in Lam.values()):
            neg_interior_trials += 1

        # Shapley identities
        E = {A: ei_raw(H, 3, A, (0, 1, 2)) for A in subs_N}
        E[()] = 0.0
        for i in range(3):
            others = [x for x in range(3) if x != i]
            sh_dir = sum(
                math.factorial(r) * math.factorial(2 - r) / 6.0 * (E[tuple(sorted(S + (i,)))] - E[S])
                for r in range(3) for S in itertools.combinations(others, r)
            )
            sh_lam = sum(Lam[(A, J)] / len(A) for A in subs_N if i in A for J in subs_M)
            max_shapley_x_err = max(max_shapley_x_err, abs(sh_dir - sh_lam))

        B = {J: Phi[((0, 1, 2), J)] for J in subs_M}
        B[()] = 0.0
        for j in range(3):
            others = [y for y in range(3) if y != j]
            sh_dir = sum(
                math.factorial(r) * math.factorial(2 - r) / 6.0 * (B[tuple(sorted(T + (j,)))] - B[T])
                for r in range(3) for T in itertools.combinations(others, r)
            )
            sh_lam = sum(Lam[(A, J)] / len(J) for A in subs_N for J in subs_M if j in J)
            max_shapley_y_err = max(max_shapley_y_err, abs(sh_dir - sh_lam))

        # Multiway LCA-fiber coarsening (all 2x2 = 4 pairs of trees)
        for tx_ch in tree_specs:
            for ty_ch in tree_specs:
                nx, ny, fx, fy, Pi = tree_table_from_phi(Phi, tx_ch, (0, 1, 2), ty_ch, (0, 1, 2))
                for a in nx:
                    for b in ny:
                        blk = sum(Lam[(S, T)] for S in fx[a] for T in fy[b])
                        max_coarse_err = max(max_coarse_err, abs(blk - Pi[(a, b)]))
                for a in nx:
                    spt_vals.append(sum(Lam[(S, T)] for S in fx[a] for T in subs_M))
                for b in ny:
                    rpt_vals.append(sum(Lam[(S, T)] for S in subs_N for T in fy[b]))

        # LP check: joint Phi<= and EI<= feasibility
        idx = {(A, J): i * 7 + j for i, A in enumerate(subs_N) for j, J in enumerate(subs_M)}
        A_ub, b_ub = [], []
        for A in subs_N:
            setA = set(A)
            for J in subs_M:
                setJ = set(J)
                r1 = np.zeros(49)
                r2 = np.zeros(49)
                for S in subs_N:
                    if set(S) <= setA:
                        for T in subs_M:
                            if set(T) <= setJ:
                                r1[idx[(S, T)]] = 1.0
                            if set(T) & setJ:
                                r2[idx[(S, T)]] = 1.0
                A_ub.append(r1)
                b_ub.append(Phi[(A, J)] + 1e-11)
                A_ub.append(r2)
                b_ub.append(ei_raw(H, 3, A, J) + 1e-11)
        res = linprog(
            np.zeros(49),
            A_ub=A_ub,
            b_ub=b_ub,
            A_eq=[np.ones(49)],
            b_eq=[E[(0, 1, 2)]],
            bounds=(0, None),
            method="highs",
        )
        if res.success:
            both_lp_feasible += 1

    audit["random_50_3x3"] = {
        "max_coi_err": max_coi_err,
        "max_compat_phi_err": max_compat_phi_err,
        "max_compat_ei_err": max_compat_ei_err,
        "max_shapley_x_err": max_shapley_x_err,
        "max_shapley_y_err": max_shapley_y_err,
        "max_coarse_err": max_coarse_err,
        "spt_fiber_audit": audit_nonneg(spt_vals, SYN_TOL_BITS, "Multiway SPT fibers"),
        "rpt_fiber_audit": audit_nonneg(rpt_vals, SYN_TOL_BITS, "Multiway RPT fibers"),
        "leaf_x_leaf_audit": audit_nonneg(leaf_vals, SYN_TOL_BITS, "Singleton x Singleton"),
        "order12_source_audit": audit_nonneg(ord12_x, SYN_TOL_BITS, "Order 1-2 source marginals"),
        "order12_target_audit": audit_nonneg(ord12_y, SYN_TOL_BITS, "Order 1-2 target marginals"),
        "neg_order3_source_count": neg_ord3_x,
        "neg_order3_target_count": neg_ord3_y,
        "trials_with_any_neg_cell": neg_interior_trials,
        "joint_nonneg_lp_feasible": both_lp_feasible,
    }

    # 3. General non-A1/A2 random 3->3 check for Theorem 1 (CoI closed form)
    max_coi_gen = 0.0
    for _ in range(10):
        P = rng.dirichlet(np.ones(64)).reshape((2,) * 6)
        H = compute_discrete_H(P, 3, 3)
        subs_N, subs_M, _, Lam = compute_full_lambda(H, 3, 3)
        for A in subs_N:
            for J in subs_M:
                yJ = tuple(3 + j for j in J)
                yJbar = tuple(3 + j for j in range(3) if j not in J)
                rhs = ((-1) ** (len(A) - 1)) * coi_cond(H, A + yJ, yJbar)
                max_coi_gen = max(max_coi_gen, abs(Lam[(A, J)] - rhs))
    audit["general_non_ci_coi_max_err"] = max_coi_gen

    # 4. 4->4 Multiway tree coarsening + full-lattice entropic conjugation check
    px4 = [rng.dirichlet([1.2, 1.2]) for _ in range(4)]
    Px4 = px4[0][:, None, None, None] * px4[1][None, :, None, None] * px4[2][None, None, :, None] * px4[3][None, None, None, :]
    py4 = [rng.dirichlet([0.8, 0.8], size=(2, 2, 2, 2)) for _ in range(4)]
    P4 = Px4[:, :, :, :, None, None, None, None]
    for j in range(4):
        sh = [2, 2, 2, 2, 1, 1, 1, 1]
        sh[4 + j] = 2
        P4 = P4 * py4[j].reshape(sh)
    H4 = compute_discrete_H(P4, 4, 4)
    _, _, Phi4, Lam4 = compute_full_lambda(H4, 4, 4)
    tx4 = {(0, 1, 2, 3): [(0, 1), (2,), (3,)], (0, 1): [(0,), (1,)]}
    ty4 = {(0, 1, 2, 3): [(0,), (1, 2, 3)], (1, 2, 3): [(1,), (2,), (3,)]}
    nx4, ny4, fx4, fy4, Pi4 = tree_table_from_phi(Phi4, tx4, (0, 1, 2, 3), ty4, (0, 1, 2, 3))
    max_4x4_err = max(
        abs(sum(Lam4[(S, T)] for S in fx4[a] for T in fy4[b]) - Pi4[(a, b)])
        for a in nx4 for b in ny4
    )
    audit["coarsening_4x4_max_err"] = max_4x4_err

    # 5. Entropic conjugation check on n=4
    P5 = rng.dirichlet(np.ones(32)).reshape((2,) * 5)
    H5 = compute_discrete_H(P5, 1, 4)
    all_U = (0, 1, 2, 3, 4)
    def H_star(axes):
        comp = tuple(i for i in all_U if i not in axes)
        return H5[comp] - H5[all_U]
    K_all = (1, 2, 3, 4)
    subs4K = [tuple(c) for r in range(1, 5) for c in itertools.combinations(K_all, r)]
    max_conj_err = 0.0
    for A in subs4K:
        ms = mb = 0.0
        for r in range(1, len(A) + 1):
            for S in itertools.combinations(A, r):
                sgn = (-1) ** (len(A) - r)
                ms += sgn * (H_star(S) + H_star((0,)) - H_star((0,) + S))
                Sbar = tuple(i for i in K_all if i not in S)
                mb += sgn * ((H5[K_all] - H5[Sbar]) - (H5[(0,) + K_all] - H5[(0,) + Sbar]))
        max_conj_err = max(max_conj_err, abs(ms - mb))
    audit["entropic_conjugation_n4_max_err"] = max_conj_err

    # 6. BEC(eps) exact closed-form check on (A={0,1}, eps=(0.2, 0.3, 0.5))
    eps_vec = (0.2, 0.3, 0.5)
    P_bec = np.zeros((2, 2, 2, 3, 3, 3), dtype=float)  # output 2 = erasure
    for x1, x2, x3 in itertools.product((0, 1), repeat=3):
        w = x1 ^ x2
        for y1, y2, y3 in itertools.product((0, 1, 2), repeat=3):
            pr = 0.125
            for y, e in zip((y1, y2, y3), eps_vec):
                if y == 2:
                    pr *= e
                elif y == w:
                    pr *= (1.0 - e)
                else:
                    pr *= 0.0
            P_bec[x1, x2, x3, y1, y2, y3] = pr
    H_bec = compute_discrete_H(P_bec, 3, 3)
    _, _, _, Lam_bec = compute_full_lambda(H_bec, 3, 3)
    max_bec_err = 0.0
    for S in subs3:
        for T in subs3:
            if S == (0, 1):
                exp_v = math.prod((1.0 - eps_vec[j]) for j in T) * math.prod(eps_vec[k] for k in range(3) if k not in T)
            else:
                exp_v = 0.0
            max_bec_err = max(max_bec_err, abs(Lam_bec[(S, T)] - exp_v))
    audit["bec_closed_form_max_err"] = max_bec_err

    # 7. Symmetric & Normal Gaussian symmetry checks
    W_sym_nonunif = np.array([[0.9, 0.3, 0.1], [0.3, 0.5, 0.4], [0.1, 0.4, 0.2]])
    _, _, _, Lam_gs = compute_full_lambda(gaussian_H(W_sym_nonunif, 0.3 * np.eye(3)), 3, 3)
    audit["gaussian_sym_max_asym"] = max(abs(Lam_gs[(A, J)] - Lam_gs[(J, A)]) for A in subs3 for J in subs3)

    W_circ = np.array([[0.7, 0.45, 0.1], [0.1, 0.7, 0.45], [0.45, 0.1, 0.7]])
    _, _, _, Lam_gc = compute_full_lambda(gaussian_H(W_circ, 0.25 * np.eye(3)), 3, 3)
    muX_gc = {A: sum(Lam_gc[(A, J)] for J in subs3) for A in subs3}
    muY_gc = {J: sum(Lam_gc[(A, J)] for A in subs3) for J in subs3}
    audit["gaussian_circulant_marginal_diff"] = max(abs(muX_gc[A] - muY_gc[A]) for A in subs3)
    audit["gaussian_circulant_cell_asym"] = max(abs(Lam_gc[(A, J)] - Lam_gc[(J, A)]) for A in subs3 for J in subs3)

    return audit


# ---------------------------------------------------------------------------
# Plotting helpers (Nature-style clean typography, crisp contrast, zero clutter)
# ---------------------------------------------------------------------------

def set_plot_style():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 8.0,
        "axes.labelsize": 8.5,
        "axes.titlesize": 9.0,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "legend.fontsize": 7.5,
        "axes.linewidth": 0.7,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "savefig.dpi": 300,
    })


def draw_annotated_matrix(
    ax,
    mat: np.ndarray,
    row_labels: list[str],
    col_labels: list[str],
    norm,
    cmap,
    show_marginals: bool = True,
    fmt: str = ".2f",
    fontsize: float = 6.6,
    highlight_blocks: list[tuple[int, int, int, int, str]] | None = None,
    ylabel: str = "Source combination A",
    xlabel: str = "Target combination J",
    row_sum_label: str = r"$\Lambda_X$",
    col_sum_label: str = r"$\Lambda_Y$",
):
    nr, nc = mat.shape
    rsums = mat.sum(axis=1)
    csums = mat.sum(axis=0)
    tot = float(mat.sum())

    im = ax.imshow(mat, cmap=cmap, norm=norm, aspect="equal", origin="upper")

    if show_marginals:
        gap = 0.14
        ax.set_xlim(-0.5, nc - 0.5 + gap + 1.02)
        ax.set_ylim(nr - 0.5 + gap + 1.02, -0.5)
        # Clean single separator rule
        ax.plot([nc - 0.5 + gap / 2, nc - 0.5 + gap / 2], [-0.5, nr - 0.5 + gap + 1.0], color="#374151", lw=0.9, clip_on=False)
        ax.plot([-0.5, nc - 0.5 + gap + 1.0], [nr - 0.5 + gap / 2, nr - 0.5 + gap / 2], color="#374151", lw=0.9, clip_on=False)

        for i in range(nr):
            bg = "#F3F4F6" if rsums[i] >= -1e-10 else "#FDECEC"
            ax.add_patch(Rectangle((nc - 0.5 + gap, i - 0.5), 1.0, 1.0, facecolor=bg, edgecolor="#D1D5DB", lw=0.5))
            val = rsums[i]
            txt = "0" if abs(val) < 5e-4 else f"{val:{fmt}}"
            col_t = "#991B1B" if val < -1e-6 else "#111827"
            ax.text(nc + gap, i, txt, ha="center", va="center", fontsize=fontsize, fontweight="bold", color=col_t)
        for j in range(nc):
            bg = "#F3F4F6" if csums[j] >= -1e-10 else "#FDECEC"
            ax.add_patch(Rectangle((j - 0.5, nr - 0.5 + gap), 1.0, 1.0, facecolor=bg, edgecolor="#D1D5DB", lw=0.5))
            val = csums[j]
            txt = "0" if abs(val) < 5e-4 else f"{val:{fmt}}"
            col_t = "#991B1B" if val < -1e-6 else "#111827"
            ax.text(j, nr + gap, txt, ha="center", va="center", fontsize=fontsize, fontweight="bold", color=col_t)
        ax.add_patch(Rectangle((nc - 0.5 + gap, nr - 0.5 + gap), 1.0, 1.0, facecolor="#E5EDF8", edgecolor="#374151", lw=0.7))
        ax.text(nc + gap, nr + gap, f"{tot:{fmt}}", ha="center", va="center", fontsize=fontsize, fontweight="bold", color="#111827")

        xticks = list(range(nc)) + [nc + gap]
        xlabels = col_labels + [row_sum_label]
        yticks = list(range(nr)) + [nr + gap]
        ylabels = row_labels + [col_sum_label]
    else:
        ax.set_xlim(-0.5, nc - 0.5)
        ax.set_ylim(nr - 0.5, -0.5)
        xticks = list(range(nc))
        xlabels = col_labels
        yticks = list(range(nr))
        ylabels = row_labels

    for i in range(nr + 1):
        ax.plot([-0.5, nc - 0.5], [i - 0.5, i - 0.5], color="#FFFFFF", lw=0.6)
    for j in range(nc + 1):
        ax.plot([j - 0.5, j - 0.5], [-0.5, nr - 0.5], color="#FFFFFF", lw=0.6)

    for i in range(nr):
        for j in range(nc):
            v = mat[i, j]
            if abs(v) < 5e-4:
                txt = "0"
                tcol = "#9CA3AF"
            else:
                txt = f"{v:+{fmt}}" if (v < 0) else f"{v:{fmt}}"
                rgba = cmap(norm(v))
                lum = 0.299 * rgba[0] + 0.587 * rgba[1] + 0.114 * rgba[2]
                tcol = "#FFFFFF" if lum < 0.48 else "#111827"
            ax.text(j, i, txt, ha="center", va="center", fontsize=fontsize, color=tcol)

    if highlight_blocks:
        for r0, c0, h, w, ec in highlight_blocks:
            ax.add_patch(
                Rectangle(
                    (c0 - 0.5, r0 - 0.5), w, h,
                    fill=False, edgecolor=ec, lw=1.6, linestyle="--", zorder=5,
                )
            )

    ax.set_xticks(xticks)
    ax.set_xticklabels(xlabels)
    ax.set_yticks(yticks)
    ax.set_yticklabels(ylabels)
    ax.xaxis.tick_top()
    ax.xaxis.set_label_position("top")
    ax.set_xlabel(xlabel, labelpad=6)
    ax.set_ylabel(ylabel, labelpad=5)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.tick_params(length=0)
    return im


def make_fig1():
    """Fig 1: (a) 3-target BEC(eps) curves; (b) 3-node overlapping parallel mechanisms 7x7."""
    set_plot_style()
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(9.2, 4.15),
        gridspec_kw={"width_ratios": [1.18, 1.0]},
        constrained_layout=True,
    )

    # Panel a: BEC(eps) exact curves on [0, 1]
    eps = np.linspace(0.0, 1.0, 401)
    u1 = (1 - eps) * eps**2
    r2 = (1 - eps)**2 * eps
    r3 = (1 - eps)**3
    ei_tot = 1 - eps**3

    ax1.plot(eps, ei_tot, color="#1F2937", lw=1.8, linestyle="--", label=r"Total $\mathrm{EI}(12\to 123)=1-\epsilon^3$")
    ax1.plot(eps, r3, color="#1D4ED8", lw=2.0, label=r"3-way $\Lambda(12,123)=(1-\epsilon)^3$")
    ax1.plot(eps, r2, color="#0D9488", lw=2.0, label=r"Pairwise $\Lambda(12,jk)=(1-\epsilon)^2\epsilon$")
    ax1.plot(eps, u1, color="#D97706", lw=2.0, label=r"Unique $\Lambda(12,j)=(1-\epsilon)\epsilon^2$")

    ax1.scatter([1/3], [4/27], color="#0D9488", s=26, zorder=5)
    ax1.scatter([2/3], [4/27], color="#D97706", s=26, zorder=5)
    ax1.axvline(1/3, color="#0D9488", lw=0.7, ls=":", alpha=0.7)
    ax1.axvline(2/3, color="#D97706", lw=0.7, ls=":", alpha=0.7)

    ax1.set_xlim(0.0, 1.0)
    ax1.set_ylim(-0.02, 1.05)
    ax1.set_xlabel(r"Independent erasure probability $\epsilon$")
    ax1.set_ylabel("Information (bit)")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.grid(axis="y", color="#E5E7EB", lw=0.6)
    ax1.legend(
        loc="lower left", bbox_to_anchor=(-0.02, 1.02),
        ncol=2, frameon=False, handlelength=1.6, columnspacing=0.9, fontsize=7.2,
    )
    ax1.set_title("a   Independent erasure broadcast", loc="left", pad=40, fontsize=9.0, fontweight="bold")

    # Panel b: Overlapping parallel mechanisms 7x7 (symmetric colorbar [-1, +1])
    subs3 = all_nonempty(3)
    labels3 = [subset_label(s) for s in subs3]
    def elem_H(A, J):
        def f(xs):
            w = 0
            for i in A:
                w ^= xs[i]
            return tuple(w if j in J else 0 for j in range(3))
        return discrete_H_from_func(3, 3, f)
    chans = [((0,), (0,)), ((0, 1), (0, 1)), ((1, 2), (1, 2)), ((0, 1, 2), (0, 2))]
    H_par = {k: sum(elem_H(A, J)[k] for A, J in chans) for k in elem_H((0,), (0,))}
    _, _, _, Lam_par = compute_full_lambda(H_par, 3, 3)
    mat_par = lambda_to_array(Lam_par, subs3, subs3)

    norm = TwoSlopeNorm(vmin=-1.0, vcenter=0.0, vmax=1.0)
    cmap = plt.get_cmap("RdBu")
    draw_annotated_matrix(
        ax2, mat_par, labels3, labels3, norm=norm, cmap=cmap,
        fmt=".0f", fontsize=7.0,
        highlight_blocks=[(3, 3, 1, 1, "#0D9488"), (5, 5, 1, 1, "#0D9488")],
        xlabel="Target combination J", ylabel="Source combination A",
    )
    ax2.set_title("b   Overlapping parallel mechanisms", loc="left", pad=20, fontsize=9.0, fontweight="bold")

    save_fig(fig, "fig1_toy_erasure_and_overlap.png")
    plt.close(fig)


def make_fig2():
    """Fig 2: Half-Adder + Gating: 7x7 Full-Lattice Lambda vs 5x5 Multiway SPTxRPT Pi."""
    set_plot_style()
    H_ha = discrete_H_from_func(3, 3, lambda x: (x[0] ^ x[1], x[0] & x[1], x[1] & x[2]))
    _, _, Phi_ha, Lam_ha = compute_full_lambda(H_ha, 3, 3)

    order7 = [(0,), (1,), (0, 1), (2,), (0, 2), (1, 2), (0, 1, 2)]
    labels7 = [subset_label(s) for s in order7]
    mat7 = lambda_to_array(Lam_ha, order7, order7)

    tree_ch = {(0, 1, 2): [(0, 1), (2,)], (0, 1): [(0,), (1,)]}
    order5 = [(0,), (1,), (0, 1), (2,), (0, 1, 2)]
    labels5 = [subset_label(s) for s in order5]
    _, _, _, _, Pi5 = tree_table_from_phi(Phi_ha, tree_ch, (0, 1, 2), tree_ch, (0, 1, 2))
    mat5 = np.array([[Pi5[(a, b)] for b in order5] for a in order5])

    norm = TwoSlopeNorm(vmin=-0.46, vcenter=0.0, vmax=0.46)
    cmap = plt.get_cmap("RdBu")

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(9.6, 4.75),
        gridspec_kw={"width_ratios": [8.16, 6.16]},
        constrained_layout=True,
    )

    im = draw_annotated_matrix(
        ax1, mat7, labels7, labels7, norm=norm, cmap=cmap,
        fmt=".3f", fontsize=6.4,
        highlight_blocks=[
            (4, 4, 3, 3, "#1D4ED8"),
            (4, 0, 3, 4, "#64748B"),
            (0, 4, 4, 3, "#64748B"),
        ],
        xlabel="Target combination J", ylabel="Source combination A",
        row_sum_label=r"$\Lambda_X$", col_sum_label=r"$\Lambda_Y$",
    )
    ax1.set_anchor("N")
    ax1.set_title(r"a   Full-lattice $\Lambda$ (7$\times$7)", loc="left", pad=22, fontsize=9.0, fontweight="bold")

    draw_annotated_matrix(
        ax2, mat5, labels5, labels5, norm=norm, cmap=cmap,
        fmt=".3f", fontsize=6.6,
        highlight_blocks=[(4, 4, 1, 1, "#1D4ED8")],
        xlabel="RPT node", ylabel="SPT node",
        row_sum_label="SPT", col_sum_label="RPT",
    )
    ax2.set_anchor("N")
    ax2.set_title(r"b   SPT$\times$RPT $\Pi$ (5$\times$5)", loc="left", pad=22, fontsize=9.0, fontweight="bold")

    cbar = fig.colorbar(im, ax=[ax1, ax2], location="right", shrink=0.72, pad=0.02)
    cbar.set_label("Atom value (bit)", fontsize=8.0)

    save_fig(fig, "fig2_coarsening_half_adder.png")
    plt.close(fig)

    return order7, mat7, order5, mat5


def make_fig3():
    """Fig 3: Two physical origins of negative atoms: (a) Parity Cycle; (b) XOR Cascade."""
    set_plot_style()
    subs3 = all_nonempty(3)
    labels3 = [subset_label(s) for s in subs3]

    H_cyc = discrete_H_from_func(3, 3, lambda x: (x[0] ^ x[1], x[1] ^ x[2], x[0] ^ x[2]))
    _, _, _, Lam_cyc = compute_full_lambda(H_cyc, 3, 3)
    mat_cyc = lambda_to_array(Lam_cyc, subs3, subs3)

    H_cas = discrete_H_from_func(3, 3, lambda x: (x[0], x[0] ^ x[1], x[0] ^ x[1] ^ x[2]))
    _, _, _, Lam_cas = compute_full_lambda(H_cas, 3, 3)
    mat_cas = lambda_to_array(Lam_cas, subs3, subs3)

    norm = TwoSlopeNorm(vmin=-2.0, vcenter=0.0, vmax=2.0)
    cmap = plt.get_cmap("RdBu")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 4.75), constrained_layout=True)

    im = draw_annotated_matrix(
        ax1, mat_cyc, labels3, labels3, norm=norm, cmap=cmap,
        fmt=".0f", fontsize=7.2,
        highlight_blocks=[(3, 3, 4, 4, "#1D4ED8")],
        xlabel="Target combination J", ylabel="Source combination A",
    )
    ax1.set_title("a   Parity cycle (deducting double-counting)", loc="left", pad=22, fontsize=9.0, fontweight="bold")

    draw_annotated_matrix(
        ax2, mat_cas, labels3, labels3, norm=norm, cmap=cmap,
        fmt=".0f", fontsize=7.2,
        highlight_blocks=[(1, 0, 1, 1, "#D97706"), (3, 0, 1, 1, "#D97706"), (2, 1, 1, 1, "#0D9488"), (5, 1, 1, 1, "#0D9488")],
        xlabel="Target combination J", ylabel="Source combination A",
    )
    ax2.set_title("b   XOR cascade (synergy converted to single-source)", loc="left", pad=22, fontsize=9.0, fontweight="bold")

    cbar = fig.colorbar(im, ax=[ax1, ax2], location="right", shrink=0.72, pad=0.02)
    cbar.set_label("Atom value (bit)", fontsize=8.0)

    save_fig(fig, "fig3_negative_mechanisms.png")
    plt.close(fig)


def make_fig4():
    """Fig 4: Continuous 3D Linear Gaussian Dynamical Systems (Symmetric / Normal Ring / Directed Chain)."""
    set_plot_style()
    subs3 = all_nonempty(3)
    labels3 = [subset_label(s) for s in subs3]
    D = 0.25 * np.eye(3)

    W_sym = np.array([[0.7, 0.25, 0.25], [0.25, 0.7, 0.25], [0.25, 0.25, 0.7]])
    W_ring = np.array([[0.7, 0.05, 0.45], [0.45, 0.7, 0.05], [0.05, 0.45, 0.7]])
    W_chain = np.array([[0.75, 0.0, 0.0], [0.55, 0.75, 0.0], [0.0, 0.55, 0.75]])

    mats = []
    for W in (W_sym, W_ring, W_chain):
        _, _, _, Lam = compute_full_lambda(gaussian_H(W, D), 3, 3)
        mats.append(lambda_to_array(Lam, subs3, subs3))

    norm = TwoSlopeNorm(vmin=-0.70, vcenter=0.0, vmax=0.70)
    cmap = plt.get_cmap("RdBu")

    fig, axes = plt.subplots(1, 3, figsize=(12.6, 4.6), constrained_layout=True)
    panel_titles = [
        "a   Symmetric diffusion",
        "b   Normal directed ring",
        "c   Directed chain",
    ]
    for idx_p, (ax, mat, ptitle) in enumerate(zip(axes, mats, panel_titles)):
        im = draw_annotated_matrix(
            ax, mat, labels3, labels3, norm=norm, cmap=cmap,
            fmt=".2f", fontsize=5.9,
            xlabel="Target combination J",
            ylabel="Source combination A" if idx_p == 0 else "",
        )
        ax.set_title(ptitle, loc="left", pad=22, fontsize=9.0, fontweight="bold")

    cbar = fig.colorbar(im, ax=list(axes), location="right", shrink=0.72, pad=0.015)
    cbar.set_label("Atom value (bit)", fontsize=8.0)

    save_fig(fig, "fig4_continuous_3d_gaussian.png")
    plt.close(fig)

    return {
        "sym_total_ei": float(mats[0].sum()),
        "sym_max_asym": float(np.max(np.abs(mats[0] - mats[0].T))),
        "ring_total_ei": float(mats[1].sum()),
        "ring_marginal_diff": float(np.max(np.abs(mats[1].sum(axis=1) - mats[1].sum(axis=0)))),
        "ring_cell_asym": float(np.max(np.abs(mats[1] - mats[1].T))),
        "chain_total_ei": float(mats[2].sum()),
        "chain_row_sums": [round(float(x), 4) for x in mats[2].sum(axis=1)],
        "chain_col_sums": [round(float(x), 4) for x in mats[2].sum(axis=0)],
        "chain_min_cell": float(mats[2].min()),
    }


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    audit = run_all_verifications()
    make_fig1()
    order7, mat7, order5, mat5 = make_fig2()
    make_fig3()
    g_stats = make_fig4()

    audit["fig2_half_adder"] = {
        "order7": [subset_label(s) for s in order7],
        "mat7": [[round(float(v), 6) for v in row] for row in mat7],
        "row_sums_7": [round(float(v), 6) for v in mat7.sum(axis=1)],
        "col_sums_7": [round(float(v), 6) for v in mat7.sum(axis=0)],
        "order5": [subset_label(s) for s in order5],
        "mat5": [[round(float(v), 6) for v in row] for row in mat5],
        "row_sums_5": [round(float(v), 6) for v in mat5.sum(axis=1)],
        "col_sums_5": [round(float(v), 6) for v in mat5.sum(axis=0)],
    }
    audit["fig4_gaussian_3d"] = g_stats

    OUT_JSON.write_text(json.dumps(audit, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(audit, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
