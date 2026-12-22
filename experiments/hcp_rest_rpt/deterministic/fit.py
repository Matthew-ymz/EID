"""Replay the original training subjects and seed. Save only the noise-free maps."""
from pathlib import Path
import hashlib
import json
import sys

import numpy as np
from scipy import signal
from scipy.io import loadmat

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT.parent))
from rest import ASSET, COHORT, DATA, HERE, SEED, diag, fit, geometry, moments, sha


def run():
    previous = np.load(HERE / 'model.npz')
    stats = json.loads((HERE / 'diagnosis.json').read_text())
    for path, key in [(ASSET,'asset_sha256'), (COHORT,'data_sha256')]:
        assert hashlib.sha256(path.read_bytes()).hexdigest() == stats[key]
    group, weights = geometry()
    np.testing.assert_array_equal(group, previous['group'])
    rows = [r for r in json.loads(COHORT.read_text())['records'] if r['group']=='A']
    samples = []
    key = 'Schaefer1000_NoGSR'
    for row in rows:
        x = loadmat(DATA/(row['subject']+'.mat'),variable_names=[key])[key]
        if x.shape != (1200,1000):
            continue
        assert np.isfinite(x).all() and sha(x)==row['array_sha256']['NoGSR']
        z = signal.detrend((weights.T@x.T).T, axis=0)
        z /= z.std(0)
        samples.append(moments(z[:-1],z[1:]))
        if len(samples)%100 == 0:
            print(len(samples), 'complete', flush=True)
    samples = np.asarray(samples)
    assert len(samples)==528
    a, _ = fit(samples.mean(0))
    rng = np.random.default_rng(SEED)
    ids = rng.integers(0,len(samples),(32,len(samples)))
    fits = [fit(samples[ix].mean(0)) for ix in ids]
    maps = np.stack([w for w, _ in fits])
    # Use the previous noisy precision only to check identity of all bootstrap draws.
    check = np.stack([np.linalg.inv(w@w.T+diag(r)) for w,r in fits])
    match = {'n':len(samples),'bootstrap':len(ids),'seed':SEED,
             'max_map_diff':float(np.abs(a-previous['a']).max()),
             'max_previous_boot_precision_diff':float(np.abs(check-previous['boot']).max())}
    print(match, flush=True)
    assert match['max_map_diff'] < 1e-12 and match['max_previous_boot_precision_diff'] < 1e-12
    np.savez_compressed(OUT/'maps.npz', a=a, boot=maps)
    (OUT/'match.json').write_text(json.dumps(match,indent=2)+'\n')


if __name__=='__main__':
    run()
