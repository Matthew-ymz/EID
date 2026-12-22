"""Rebuild before comparing. Decode 2013 Fig. S1 as data, never execute PostScript."""

import base64
import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.cluster.hierarchy import cophenet, linkage
from scipy.spatial.distance import squareform

HERE = Path(__file__).resolve().parent
DEFAULT = HERE.parents[2] / "eid-multitarget-research" / "experiments" / "ci_bieid"
SOLVER = Path(os.environ.get("MULTIWAY_DIR", DEFAULT))
EPS_SHA = "999dc6299fb6db95945881d085ce42a91cab743723792801eedc2f5bf2aa6310"


def extract_2013():
    # https://doi.org/10.1371/journal.pcbi.1002937.s001
    eps = (HERE / "chen2013_s1.eps").read_bytes()
    if hashlib.sha256(eps).hexdigest() != EPS_SHA:
        raise ValueError("Unexpected 2013 supplement bytes")
    text = eps.replace(b"\r\n", b"\n")
    assert b"/Width 103 /Height 103" in text and b"/BitsPerComponent 8" in text
    payload = text.split(b"\nimage\n", 1)[1].split(b"~>", 1)[0]
    raw = base64.a85decode(payload + b"~>", adobe=True)
    arr = bytearray()
    i = 0
    while i < len(raw):
        token = raw[i]
        i += 1
        if token == 128:
            break
        if token < 128:
            arr.extend(raw[i : i + token + 1])
            i += token + 1
        else:
            arr.extend(raw[i : i + 1] * (257 - token))
            i += 1
    image = np.frombuffer(arr, dtype=np.uint8).reshape(103, 103)
    assert set(np.unique(image)) == {0, 21, 63}
    # Both gray (old) and blue (added) are edges. No group information retained.
    return (image != 0).astype(np.int64)


def clean_replay(old):
    buf = io.StringIO()
    np.savetxt(buf, old, fmt="%d")
    with tempfile.TemporaryDirectory() as folder:
        for filename in ("core.py", "submodular_cuts.py", "multiway_spt.py"):
            shutil.copyfile(SOLVER / filename, Path(folder) / filename)
        shutil.copyfile(HERE / "rpt_from_matrix.py", Path(folder) / "rpt_from_matrix.py")
        # The only data passed to this interpreter are binary digits and whitespace.
        proc = subprocess.run(
            [sys.executable, "-I", "-B", "rpt_from_matrix.py"],
            cwd=folder,
            input=buf.getvalue(),
            text=True,
            capture_output=True,
            check=False,
        )
        if proc.returncode:
            raise RuntimeError(proc.stderr)
        return json.loads(proc.stdout)


def align(old, a, trial):
    # Witness for graph isomorphism, verified on all entries. Zero-based
    # 2013 row IDs in 2017 order. This is not a unique anatomical crosswalk.
    perm = np.r_[0:31, 32:37, 43:82, 84:103, 37:43, 82:84, 31]
    assert sorted(perm.tolist()) == list(range(len(a)))
    diff = np.count_nonzero(old[np.ix_(perm, perm)] != a)
    if diff:
        raise AssertionError(f"{diff} adjacency entries differ")
    ids = np.argsort(perm) + 1

    def convert(g):
        return sorted(int(ids[k]) for k in g)

    for row in trial["nodes"]:
        row["members"] = convert(row["members"])
        row["children"] = sorted(convert(c) for c in row["children"])
    trial["id_convention"] = "2017 S1, one-based, relabelled only after tree construction"
    old_run = json.loads((HERE / "transpose.json").read_text())
    original = {tuple(x["members"]): x for x in old_run["nodes"]}
    current = {tuple(x["members"]): x for x in trial["nodes"] if x["children"]}
    assert current.keys() == original.keys()
    assert all(current[k]["children"] == sorted(original[k]["children"]) for k in current)
    error = max(abs(current[k]["psi_bits"] - original[k]["xi_bits"]) for k in current)
    assert error <= trial["audit"]["tolerance_bits"]
    return {
        "eps_sha256": EPS_SHA,
        "s1_sha256": hashlib.sha256((HERE / "s001.txt").read_bytes()).hexdigest(),
        "positions": int(a.size),
        "mismatches": int(diff),
        "ones": int(a.sum()),
        "aligned_internal_nodes": len(current),
        "max_score_error_bits": error,
        "2013_rows_in_2017_order": (perm + 1).tolist(),
    }


def single_link(similarity):
    z = linkage(squareform(1 - similarity, checks=False), method="single")
    heights = squareform(cophenet(z))
    # All pairs at the same height merge simultaneously.
    return {
        frozenset((np.flatnonzero(row <= h) + 1).tolist())
        for row in heights
        for h in np.unique(row)
        if np.count_nonzero(row <= h) > 1
    }


def score_controls(a, trial):
    # All Figure 8 information is confined to the comparison stage.
    from evaluate import ROOT, lca, match, reference, triples

    n = len(a)
    m = int(a.sum())
    gram = a.astype(np.int64) @ a.astype(np.int64).T
    d = gram.diagonal()
    assert d.min() > 0
    ref, boxes, _ = reference(a)
    jaccard = gram / (d[:, None] + d[None, :] - gram)
    assert single_link(jaccard) == set(ref)
    # Squaring the nonnegative similarities preserves their order and
    # single-link topology. Integer numerators retain exact ties on this data.
    cosine_sq = gram**2 / np.outer(d, d)
    model_corr_sq = (n * gram) ** 2 / np.outer(m + n * d, m + n * d)
    np.fill_diagonal(model_corr_sq, 1.0)
    trees = {
        "cosine_single": single_link(cosine_sq),
        "response_correlation_single": single_link(model_corr_sq),
        "rpt": {frozenset(r["members"]) for r in trial["nodes"] if r["children"]},
    }
    idx = np.array(list(combinations(range(n), 3))).T
    tr = triples(lca(ref), idx)
    valid = tr >= 0
    result = {
        "all_triples": len(valid),
        "reference_resolved": int(valid.sum()),
        "reference_proper_clades": len(ref) - 1,
    }
    for name, groups in trees.items():
        test = triples(lca(groups), idx)[valid]
        same = int((test == tr[valid]).sum())
        result[name] = {
            "same_pair": same,
            "agreement": float(same / valid.sum()),
            "unresolved": int((test < 0).sum()),
            "proper_clades": len(groups) - 1,
            "exact_proper_clades": len(groups.intersection(ref)) - 1,
            "box_jaccard": [match(g, groups - {ROOT})["j"] for g in boxes],
            "exact_boxes": sum(g in groups for g in boxes),
        }
    ids = np.array([59, 66, 80, 81]) - 1
    assert np.all(a[ids] == a[ids[0]])
    result["identical_inputs"] = {
        "targets": (ids + 1).tolist(),
        "incoming": (np.flatnonzero(a[ids[0]]) + 1).tolist(),
        "jaccard": float(jaccard[ids[0], ids[1]]),
        "output_correlation": float(np.sqrt(model_corr_sq[ids[0], ids[1]])),
        "smallest_shared_branch": int(lca(trees["rpt"])[ids[0], ids[1]]),
    }
    return result


def main():
    old = extract_2013()
    trial = clean_replay(old)
    # The solver process has exited before opening any 2017 data or results.
    from run import read_table

    a = read_table("s001")
    out = {"provenance": align(old, a, trial), "controls": score_controls(a, trial)}
    for name, values in (("rpt_replay", trial), ("input_audit", out)):
        (HERE / (name + ".json")).write_text(json.dumps(values, allow_nan=False) + "\n")
    print(json.dumps(out["controls"], indent=2))


if __name__ == "__main__":
    main()
