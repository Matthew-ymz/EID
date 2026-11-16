"""Population output-law diagnostic, independent of RW and MLP fitting."""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.integrate import trapezoid
from scipy.special import ndtri, ndtr
from scipy.stats import qmc

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'function_boundary'))
import run as baseline


def density(centers, step=.003, sigma=.3):
    # A single common coordinate grid is essential for distribution distances.
    lower, upper = -1.602, 1.602
    positions = (np.asarray(centers) - lower) / step
    left = np.floor(positions).astype(int)
    fraction = positions - left
    size = int(round((upper - lower) / step)) + 2
    mass = np.bincount(left, weights=1-fraction, minlength=size)
    mass += np.bincount(left+1, weights=fraction, minlength=size)
    mass /= len(centers)
    radius = int(round(10*sigma/step))
    z = np.arange(-radius, radius+1)*step/sigma
    p = np.convolve(mass, np.exp(-z*z/2)/(sigma*np.sqrt(2*np.pi)))
    return p


def entropy(p, step=.003):
    return float(-trapezoid(p*np.log2(np.maximum(p, 1e-300)), dx=step))


def main():
    frequencies = list(range(1, 13)) + [16, 24, 32]
    v = .8*np.cos((np.arange(256)+.5)*np.pi/256)
    target_centers = (v[:, None]+v).ravel()
    target = density(target_centers)
    target_ei = entropy(target)-baseline.NOISE_ENTROPY
    rows = []
    for power in (18, 20):
        for seed in range(61000, 61004):
            u = qmc.Sobol(2, scramble=True, seed=seed).random_base2(power)
            z = ndtri(u)
            z[:, 1] = .9*z[:, 0]+np.sqrt(1-.9**2)*z[:, 1]
            x = 2*ndtr(z)-1
            for k in frequencies:
                sine = np.sin(k*np.pi*x)
                p = density(.8*sine.sum(axis=1))
                rows.append(dict(power=power, seed=seed, frequency=k,
                    observational_ei_bits=entropy(p)-baseline.NOISE_ENTROPY,
                    signed_ei_difference_bits=entropy(p)-entropy(target),
                    output_total_variation=float(.5*trapezoid(np.abs(p-target), dx=.003)),
                    sine_covariance=float(np.mean(sine[:, 0]*sine[:, 1])-np.prod(sine.mean(axis=0))),
                    normalization_error=float(abs(trapezoid(p, dx=.003)-1))))
    summary = []
    for k in frequencies:
        high = [r for r in rows if r['frequency']==k and r['power']==20]
        low = [r for r in rows if r['frequency']==k and r['power']==18]
        h = np.array([r['signed_ei_difference_bits'] for r in high])
        l = np.array([r['signed_ei_difference_bits'] for r in low])
        summary.append(dict(frequency=k, signed_ei_difference_bits=float(h.mean()),
            scramble_sd_bits=float(h.std(ddof=1)), resolution_change_bits=float(abs(h.mean()-l.mean())),
            output_total_variation=float(np.mean([r['output_total_variation'] for r in high])),
            sine_covariance=float(np.mean([r['sine_covariance'] for r in high]))))
    payload = dict(note='Unweighted population observation-law diagnostic only; not an additional primary estimator.',
        method='Scrambled Sobol input quadrature, Gaussian noise integrated on a common grid.',
        rho=.9, sigma=.3, target_ei_bits=target_ei, grid_step=.003,
        target_truth_difference_bits=abs(target_ei-baseline.population_truth()['sin1']['ei_bits']),
        summary=summary, records=rows)
    (HERE/'mechanism.json').write_text(json.dumps(payload, indent=2, allow_nan=False)+'\n')
    print(json.dumps({'summary':summary, 'target_ei_bits':target_ei}, indent=2))


if __name__ == '__main__':
    main()
