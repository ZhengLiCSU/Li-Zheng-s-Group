"""Offline validation, using existing Duffing group inputs; no reference values used to assign scores."""

import sys, os
from pathlib import Path

out = Path.cwd()
for var in ("MKL_NUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[var] = "1"
import json, numpy as np, time

root = Path(sys.argv[1]).resolve()
src = root / "src/duffing"
sys.path.insert(0, str(src))
import osc_pilot
from evaluate import base, screening, initial, amplitude, th
from design import allocation, phaseplan, draw
from assessment import moments
from osc_peak_grid import exact_peaks

study = json.loads((src / "allocation_design/allocation.json").read_text())
seed = study["seed"]
archive = np.load(root / "records/duffing.npz")
expected = archive["est"]
H = archive["H"]
scales = np.array([0.001, 0.0001, 0.00001])
assert np.array_equal(base.nom, scales)


def group(i, n):
    j = [2048, 4096, 8192].index(n)
    rng = np.random.default_rng([209471, seed, 22309, i])
    U = rng.random(2)
    R = rng.random((study["evalK"], 3))[:n]
    start = rng.random(2)
    state = screening([712796, seed, 892391, i], study["M"])
    A = initial(state, tuple(study["plans"][j][1]), U, budget=study["budget"])
    z, w, S, I = amplitude(A, R)
    V = base.medium(z, w)
    truth = exact_peaks(z)
    y = truth[:, None] >= th
    full = A["total"] + w @ (y.astype(float) - S) / n
    st = base.policy(V, w, lambda k: truth[k])
    P = st[0]
    c = st[2]
    mask = st[-1]
    res = w[:, None] * (y - c) / n
    result = []
    for b, h in enumerate((32, 64)):
        lines = []
        origpi = None
        for r in range(10):
            a = scales.copy()
            if r >= 4:
                a[(r - 4) // 2] *= [0.5, 2][r % 2]
            guard = {2: 0.01, 3: 0.06}.get(r, 0.03)
            if r < 4:
                score = st[3][0]
            else:
                base.nom[:] = a
                try:
                    sr = base.policy(V, w, lambda k: truth[k])
                finally:
                    base.nom[:] = [0.001, 0.0001, 0.00001]
                score = sr[3][0]
            if r >= 4:
                m = sr[-1]
                cc = sr[2]
                ee = w[:, None] * (y - cc) / n
            else:
                m = mask
                ee = res
            pi = np.ones(n)
            pi[m] = allocation(score[m], h - 6, guard)
            if r == 0:
                origpi = pi
            if r == 1:
                perms = [
                    np.random.default_rng([927159, i, h, k]).permutation(n) for k in range(16)
                ]
            else:
                perms = [np.arange(n)]
            vv = []
            for perm in perms:
                pp = phaseplan(pi, perm)
                v = moments(pp, ee, pi)
                vv.append(v)
                if r == 0:
                    ids = draw(pp, start[b])
                    prob = full - ee.sum(0) + (ee[ids] / pi[ids, None]).sum(0)
                    np.testing.assert_allclose(prob, expected[i, j, 1, b], rtol=0, atol=2e-14)
                    np.testing.assert_allclose(v, H[i, j, 1, b], rtol=1e-5, atol=1e-22)
            lines.append(np.r_[np.mean(vv, 0), abs(origpi - pi).sum() * 0.5, pi.min()])
        result.append(lines)
    return full, np.asarray(result)


if __name__ == "__main__":
    dest = out / "stress"
    dest.mkdir(exist_ok=True)
    for i in range(int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])):
        t = time.time()
        f = dest / f"s{i:04d}.npz"
        if f.exists():
            continue
        full, results = group(i, 2048)
        np.savez(f, full=full, results=results)
        print(i, round(time.time() - t, 2), flush=True)
