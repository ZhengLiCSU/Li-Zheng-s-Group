"""Audit the Duffing sampling law by integrating the cell adjustment used at a draw."""

import json
import os
import sys
from pathlib import Path

for key in ("MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[key] = "1"
import numpy as np

base = Path(__file__).resolve().parent / "src" / "duffing"
sys.path.insert(0, str(base))
os.chdir(base)
import osc_pilot as osc_pilot
from osc_allocation_loss import screening
from osc_allocation_loss import distributions
from osc_amplitude_sampling import integrate_profiles
from osc_amplitude_sampling import cell_adjustment
from osc_amplitude_sampling import sample_amplitudes
from osc_polar import probcut
from osc_law import threshold
from osc_band import mid
from osc_cells import MESH
from osc_draw import sign_at
from integrals import direct


def audit(a, rng):
    q = a["q"]
    density = a["weights"]
    assert density.min() > 0 and q.min() >= 0.1 - 1e-10
    # Independent evaluation of target cell masses by integration of the radial law.
    survival = direct(np.linspace(1.5, 5.5, MESH + 1), 448)[0]
    mass = survival[:-1] - survival[1:]
    tail_lo, tail_hi = 0.0003, 0.0015
    scale = a["wt"] / q
    np.testing.assert_allclose(scale, a["scale"], rtol=5e-14)
    mixture = (1 - tail_lo - tail_hi) * density.sum() + (tail_lo + tail_hi) * (
        scale / scale.sum()
    ).sum()
    np.testing.assert_allclose(mixture, 1.0, atol=2e-13, rtol=0)
    delta = np.zeros(3)
    for j in range(0, len(q), 64):
        ids = np.repeat(np.arange(j, min(len(q), j + 64)), MESH)
        cells = np.tile(np.arange(MESH), len(ids) // MESH)
        b = cell_adjustment(a["Y"], a["G"], ids, cells, np.ones(len(ids), bool), a["bias"])
        delta += (scale[ids] * mass[cells]) @ b
    np.testing.assert_allclose(delta, a["offset"], atol=2e-13, rtol=0.0)
    # Force two uniforms into the tail branches for this diagnostic only.
    u = rng.random((4096, 3))
    u[0, 2] = 0.0
    u[1, 2] = 1.0 - 1.0e-9
    z, w, control, i = sample_amplitudes(a, u)
    v = z[:, 2]
    inside = (v >= 1.5) & (v <= 5.5)
    bins = np.clip(np.floor((v - 1.5) * MESH / 4.0).astype(int), 0, MESH - 1)
    expected = scale[i] * mass[bins] / ((1 - tail_lo - tail_hi) * density[i, bins])
    expected[v < 1.5] = scale.sum() * (1 - survival[0]) / tail_lo
    expected[v > 5.5] = scale.sum() * survival[-1] / tail_hi
    np.testing.assert_allclose(expected, w, rtol=3e-8, atol=1e-14)
    y = (sign_at(a["Y"], a["G"], i, v)[:, None] >= threshold - mid).astype(float)
    bias = cell_adjustment(a["Y"], a["G"], i, bins, inside, a["bias"])
    np.testing.assert_allclose(control, y + bias, atol=1e-14)
    return dict(
        directions=len(q),
        cells=int(density.size),
        min_mass=float(density.min()),
        probability_sum=float(mixture),
        max_integrated_adjustment_discrepancy=float(abs(delta - a["offset"]).max()),
        max_relative_weight_difference=float(abs(expected / w - 1).max()),
    )


def main():
    st = json.loads((base / "allocation_design/allocation.json").read_text())
    seed = st["seed"]
    _, _, p = distributions()
    np.testing.assert_allclose(p.sum() + 0.1, 1.0, rtol=0, atol=1e-13)
    state = screening([712796, seed, 892391, 0], st["M"])
    assert np.all(state[1] >= 0.1 - 1.0e-10)
    rng = np.random.default_rng([209471, seed, 22309, 0])
    u = rng.random(2)
    for n, plans in zip((2048, 4096, 8192), st["plans"]):
        for label, plan in zip(("preset", "adaptive"), plans[:2]):
            a = integrate_profiles(state, tuple(plan), u, st["budget"])
            print(n, label, json.dumps(audit(a, rng)), flush=True)


if __name__ == "__main__":
    main()
