import os

for name in (
    "OPENBLAS_NUM_THREADS",
    "NUMBA_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OMP_NUM_THREADS",
):
    os.environ[name] = "1"
import json
from pathlib import Path
from time import perf_counter

import numpy as np

BASE = Path(__file__).resolve().parent
import osc_conditional_events as base
from osc_allocation_loss import screening
from osc_amplitude_sampling import integrate_profiles as initial
from osc_amplitude_sampling import sample_amplitudes as amplitude
from osc_band import th


def estimate(n, h, arm, group):
    name = "allocation"
    seeds = (209471, 22309, 712796, 892391)
    method = 0
    study = json.loads((BASE / "allocation_design" / f"{name}.json").read_text())
    a = [2048, 4096, 8192].index(n)
    b = [32, 64].index(h)
    k = ("S", "T").index(arm)
    cfg = study["plans"][a][k]
    seed = study["seed"]
    rng = np.random.default_rng([seeds[0], seed, seeds[1], group])
    U = rng.random(2)
    R = rng.random((study["evalK"], 3))[:n]
    start = rng.random(2)
    t0 = perf_counter()
    state = screening([seeds[2], seed, seeds[3], group], study["M"])
    t1 = perf_counter()
    A = initial(state, tuple(cfg), U, budget=study["budget"])
    z, w, S, I = amplitude(A, R)
    t2 = perf_counter()
    V = base.medium(z, w)
    t3 = perf_counter()
    observed = []
    accessed = []

    def solver(i):
        assert i not in accessed and len(accessed) < h
        accessed.append(i)
        peak = base.physics().solve(z[i : i + 1], 5120)[0]
        observed.append(float(peak))
        return peak

    val, st, ids, pi, phase = base.finish(A, z, w, S, V, h, method, start[b], solver)
    t4 = perf_counter()
    assert (
        A["cost"] == study["budget"]
        and len(V[5]) == n // 8
        and len(accessed) == h
        and np.array_equal(ids, accessed)
    )
    r = dict(
        experiment=name,
        n=n,
        h=h,
        arm=arm,
        final=method,
        seed=seed,
        group=group,
        plan=cfg,
        orientation_count=study["M"],
        lf256_screen=A["cost"],
        lf256_with_nn=n,
        lf640=n,
        lf1280=n // 8,
        hf5120=len(accessed),
        pilot=len(st[0]),
        probabilities=val.tolist(),
        indices=ids.tolist(),
        inclusions=pi[ids].tolist(),
        seconds=np.diff([t0, t1, t2, t3, t4]).tolist(),
    )
    # Recompute Eq. (A.6) independently from the selected events and the pilot-updated predictions.
    y = (np.asarray(observed)[:, None] >= th).astype(float)
    r1 = w @ (st[2] - S) / n
    r2 = (w[ids] / pi[ids]) @ (y - st[2][ids]) / n
    np.testing.assert_allclose(val, A["total"] + r1 + r2, atol=2e-15, rtol=2e-11)
    trace = dict(
        direction_ids=A["x"],
        direction_ratio=A["q"],
        coarse_ids=A["coarse_ids"],
        coarse_probability=A["coarse_probability"],
        refine_probability=A["refine_probability"],
        refined_local=A["refined_local"],
        direction_weight=A["wt"],
        profile_integral=A["B"],
        integrated_cell_adjustment=A["offset"],
        direction_index=I,
        amplitude=z[:, 2],
        weight=w,
        event_control=S,
        pilot_prediction=st[2],
        pilot_indices=st[0],
        hf_probability=pi,
        hf_indices=ids,
        hf_inputs=z[ids],
        hf_peak=np.asarray(observed),
        hf_events=y,
        profile_term=A["total"],
        candidate_term=r1,
        hf_term=r2,
        probability=val,
    )
    np.testing.assert_allclose(
        A["wt"],
        1.0
        / (study["M"] * A["coarse_probability"][A["refined_local"]] * A["refine_probability"]),
        rtol=1e-12,
    )
    return r, trace
