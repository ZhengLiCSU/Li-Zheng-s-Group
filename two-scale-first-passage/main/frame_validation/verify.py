"""Portable tests from released sufficient statistics and paired indicators."""

import sys, subprocess, os
from pathlib import Path

for k in ["OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMBA_NUM_THREADS"]:
    os.environ[k] = "1"
import numpy as np, json

for name in ["fit_moments", "budget", "precision", "discretization"]:
    subprocess.run([sys.executable, name + ".py"], check=True)
for name in ("precision", "variation", "gains", "mesh", "frontier"):
    x = np.genfromtxt(name + ".csv", delimiter=",", skip_header=1, dtype=str, encoding="utf8")
    y = np.genfromtxt(
        "expected/" + name + ".csv", delimiter=",", skip_header=1, dtype=str, encoding="utf8"
    )
    if name == "mesh":
        assert np.array_equal(x[:, 0], y[:, 0])
        x = x[:, 1:]
        y = y[:, 1:]
    np.testing.assert_allclose(x.astype(float), y.astype(float), atol=2e-12, rtol=1e-8)
p = dict(np.load("budget.npz"))
for k, v in np.load("budget_refit.npz").items():
    np.testing.assert_allclose(v, p[k], rtol=1e-10, atol=1.0e-12)
cost = json.loads(Path("measured.json").read_text())
assert cost["split"]["hf"] == cost["harmonic"]["hf"] and len(set(cost["split"]["hf"])) == 32
for i in cost.values():
    assert i["total"] < p["cap"]
    assert abs(i["total"] - i["screen"] - i["tail"]) < 1e-6
a = np.load("test_stats.npz")
s = np.load("design.npz")["s"]
term = a["mfMean"].var(0, ddof=1) + a["mfConditional"].mean(0)
r = [np.sqrt(np.mean((a["est"][:, i, :] / s).var(0, ddof=1))) for i in (0, 1, 2)]
r.append(np.sqrt(np.mean(term / s**2)))
np.testing.assert_allclose(
    np.array(r) * 100, np.loadtxt("precision.csv", delimiter=",")[:, -1], rtol=1.0e-10
)
print(
    "Check passed: all fits, costs, selection counts, mesh effects, point estimates and bootstrap intervals."
)
