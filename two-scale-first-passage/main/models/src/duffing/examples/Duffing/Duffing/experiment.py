import os

for variable in (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[variable] = "1"
import json
from pathlib import Path
import numpy as np
import torch
from scipy.special import expit
from dynamics import DuffingOscillator
from network import SignedMultirateTemporalOperator

PARAM = Path(__file__).resolve().parent / "parameters"
EVENT = json.loads((PARAM / "events.json").read_text())
LIMITS = np.array(EVENT["thresholds"])
PHYSICS = DuffingOscillator()
torch.set_num_threads(1)


def trained_model():
    model = SignedMultirateTemporalOperator().eval()
    with np.load(PARAM / "response_network.npz") as f:
        model.load_state_dict({k: torch.from_numpy(f[k]) for k in f.files})
    with (PARAM / "response_inference.pt").open("rb") as stream:
        model.inference_graph = torch.jit.load(stream, map_location="cpu").eval()
    return model


def interpolate(coarse):
    t = PHYSICS.time
    grid = np.linspace(0, 10, 65)
    j = np.minimum(np.searchsorted(grid, t, side="right") - 1, 63)
    u = (t - grid[j]) / (10 / 64)
    return coarse[..., j] * (1 - u) + coarse[..., j + 1] * u


@torch.inference_mode()
def network_output(model, z, coarse, signed=False):
    out = []
    for start in range(0, len(z), 128):
        rows = z[start : start + 128]
        signals = (
            PHYSICS.forcing(rows, PHYSICS.time)[:, None, :],
            rows,
            interpolate(coarse[start : start + 128]),
            PHYSICS.time,
        )
        tensors = [
            torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32)) for a in signals
        ]
        if signed:
            out.append(model.signed_response(*tensors).numpy())
        else:
            out.append((1 - model.inference_graph(*tensors)).amax(dim=(1, 2)).numpy())
    return np.concatenate(out)


def score(peak, arm):
    cal = EVENT["calibration"][arm]
    raw = expit((peak[:, None] - LIMITS) / cal["temperature"])
    value = (1 - cal["alpha"]) * raw + cal["alpha"] * np.interp(
        raw, cal["knots"], cal["fitted"]
    )
    if arm == "LF":
        nodes = np.array(EVENT["nodes"])
        knots = np.linspace(0, 1, len(nodes))
        left = np.minimum(np.searchsorted(knots, value, side="right") - 1, len(nodes) - 2)
        r = (value - knots[left]) / (knots[left + 1] - knots[left])
        value = np.where(
            nodes[left] == nodes[left + 1],
            nodes[left],
            (1 - r) * nodes[left] + r * nodes[left + 1],
        )
    return value
