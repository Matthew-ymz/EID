"""Re-score the frozen HCP splits, keeping the same Gaussian input q and mean A.

Reference: DZZXBW2T / FSBREXXW, PDF modified 2026-12-13, Methods Eq. (5).
Target-side identity: spt-multiway-canonical.md section 5.1 and Appendix A.6.
The zero-noise row uses output conditional DTC, never infinite EI differences.
"""
from pathlib import Path
import json
import numpy as np

HERE = Path(__file__).resolve().parent
TOL = 1e-10  # bits, output DTC and independent-noise branches only


def half_logdet(cov):
    return float(np.log2(np.diag(np.linalg.cholesky(cov))).sum())


def scores(cov, nodes):
    """Conditional DTC of child blocks given all other outputs, using Gaussian precision."""
    k = np.linalg.inv(cov)

    def part(ids):
        i = np.asarray(ids) - 1
        return half_logdet(k[np.ix_(i, i)])

    vals = np.array([sum(part(c) for c in n['children']) - part(n['leaves']) for n in nodes])
    if not np.isfinite(vals).all() or vals.min() < -TOL:
        raise ArithmeticError((float(vals.min()), -TOL, int((vals < -TOL).sum())))
    direct = half_logdet(cov) + np.log2(np.diag(k)).sum()/2
    np.testing.assert_allclose(vals.sum(), direct, atol=TOL, rtol=0)
    return vals


def check():
    with np.load(HERE / 'model.npz') as model:
        a, r = model['a'], model['d']
    assert np.linalg.matrix_rank(a) == a.shape[0]
    nodes = [n for n in json.loads((HERE / 'tree.json').read_text())['tree'] if n['children']]
    signal, diagonal = a @ a.T, np.diag(np.diag(r))
    assert len(nodes) == 44
    print('D_KL(full || product), bits per transition', half_logdet(diagonal)-half_logdet(r))
    print('channel, noise SD multiplier, EI, output DTC, conditional DTC given X, split sum, min, n below -tol, n within [-tol,0)')
    for kind, noise in [('mean', None), ('independent', diagonal), ('correlated', r)]:
        for sd in ([0.] if noise is None else [1., .1, .01, .001]):
            v = signal if noise is None else signal + sd**2*noise
            ei = np.inf if noise is None else half_logdet(v)-half_logdet(sd**2*noise)
            out = scores(v, nodes)
            # Conditional noise is a point mass or a product for the first two cases.
            cond = scores(sd**2*noise, nodes) if kind == 'correlated' else np.zeros_like(out)
            diff = out - cond
            if sd == 1.:
                key = 'psi' if kind == 'independent' else 'full_noise_psi'
                np.testing.assert_allclose(diff, [n[key] for n in nodes], atol=TOL, rtol=0)
            print(kind, sd, ei, out.sum(), cond.sum(), diff.sum(), diff.min(),
                  int((diff < -TOL).sum()), int(((diff < 0) & (diff >= -TOL)).sum()))


if __name__ == '__main__':
    check()
