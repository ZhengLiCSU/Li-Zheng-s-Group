import time
from hashlib import sha256

import numpy as np

# Set the frame cache directory before importing the compiled kernels.
from generate import signals
from fd_online import M
from fine import FineNet
from frame_estimate import control_design
from frame_estimate import estimate_response
from run import Plane
from run import peaks
from slicecontrol import slices
from wind_sampling import generate_inputs

PACK = 512
PER = M // PACK
SEEDS = {"primary": 162864139, "replication": 84911906}


def seed_for(source, j):
    return [175413951, SEEDS[source], 114359, j]


def starts(src, g, n, h, m):
    return np.random.default_rng([642882947, SEEDS[src], g, n, h, 2718271]).random((m, 2))


def inputs(source, g, include_lf):
    # Independent of the archived labels.
    z = []
    w = []
    v = []
    u = []
    r = []
    L = []
    for j in range(g * PER, (g + 1) * PER):
        X, Y, A, B, H, T, _ = generate_inputs(
            seed_for(source, j), PACK, 16, step=128, with_L=include_lf
        )
        z.append(X)
        w.append(Y)
        v.append(A)
        u.append(B)
        r.append(H)
        if include_lf:
            L.append(T)

    def combine(s):
        return {k: np.concatenate([f[k] for f in s]) for k in s[0]}

    return (
        np.concatenate(z),
        np.concatenate(w),
        combine(v),
        combine(u),
        np.concatenate(r),
        np.concatenate(L) if L else None,
    )


def estimate(n, h, g, source, requested, prepared=None):
    timer = time.perf_counter()
    z, w, v, U, rep, _ = inputs(source, g, False) if prepared is None else prepared
    ready = time.perf_counter()
    model = Plane()
    net = FineNet(100)
    got = {}
    arm_names = ["Harmonics", "Joint"] if requested == "both" else [requested]
    tags, coef = control_design()
    phases = starts(source, g, n, h, 32)[0]

    def lf(I):
        if "candidate" not in got:
            assert len(I) == n and len(np.unique(I)) == n
            got["candidate"] = I.copy()
            got["inputs"] = (
                slices(z[I], 2).mean(1),
                np.stack([signals(*net.both(x)) for x in z[I]]),
            )
        np.testing.assert_array_equal(I, got["candidate"])
        return got["inputs"]

    solves = {}

    def hf(i):
        if i not in solves:
            assert len(solves) < h
            solves[i] = peaks(model.simulate(z[i]))
        return solves[i].copy()

    records = []
    for label in arm_names:
        r, d = estimate_response(
            z, w, v, U, rep, n, h, label, phases, lf, hf, "Single", "Normal", True
        )
        assert len(solves) == len(d["hf"]) == h
        np.testing.assert_array_equal(d["hf"], list(solves))
        assert (d["pi"] > 0).all()
        records.append((label, r, d))
    times = np.diff([timer, ready, time.perf_counter()])
    result = dict(
        group=g,
        series=source,
        n=n,
        h=h,
        wind=[50, 45, 40],
        seed_hash=sha256(z.tobytes()).hexdigest(),
        screening=len(z),
        additional_affine=16 * int(np.count_nonzero(rep[:, 0])),
        HF=len(solves),
        LF=len(got["candidate"]),
        pilot=len(records[0][2]["pilot"]),
        seconds=times.tolist(),
    )
    result["hf_inputs"] = z[records[0][2]["hf"]]
    result["likelihoods"] = w[records[0][2]["hf"]]
    result["peaks"] = np.stack(list(solves.values()))
    return records, result
