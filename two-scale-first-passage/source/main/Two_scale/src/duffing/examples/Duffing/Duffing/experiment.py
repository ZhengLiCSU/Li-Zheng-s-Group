"""Replicate the hardening Duffing first-passage experiment on a CPU."""

from __future__ import annotations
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
from dynamics import DuffingOscillator, lf_paths_and_peaks
from network import SignedMultirateTemporalOperator
from mixture import DensityMixture
from gaussian import DefensiveGaussianMixture
from gaussian_full import PublishedICEProposal
from directional import VMFNM
from flows import NeuralImportanceProposal, RealNVPFlow

PARAM = Path(__file__).resolve().parent / "parameters"
EVENT = json.loads((PARAM / "events.json").read_text())
LIMITS = np.array(EVENT["thresholds"])
REFERENCE = np.array(EVENT["references"])
PHYSICS = DuffingOscillator()
torch.set_num_threads(1)

def proposal(name="reference_sampling"):
    spec = json.loads((PARAM / f"{name}.json").read_text())
    components = []
    classes = {
        "diagonal": DefensiveGaussianMixture,
        "gaussian": PublishedICEProposal,
        "directional": VMFNM,
    }
    for leaf in spec["components"]:
        kind = leaf["kind"]
        if kind == "flow":
            config = leaf["config"]
            model = (
                RealNVPFlow(**{k: v for k, v in config.items() if k != "epsilon"})
                .double()
                .eval()
            )
            with np.load(PARAM / leaf["file"]) as f:
                model.load_state_dict(
                    {
                        k: torch.from_numpy(f[k])
                        for k in f.files
                        if k not in ("mean", "chol")
                    }
                )
                component = NeuralImportanceProposal(
                    model, f["mean"], f["chol"], config["epsilon"], config
                )
        else:
            component = classes[kind](
                **{
                    k: np.asarray(v) if isinstance(v, list) else v
                    for k, v in leaf.items()
                    if k != "kind"
                }
            )
        components.append(component)
    return DensityMixture(components, spec["weights"])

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
        left = np.minimum(
            np.searchsorted(knots, value, side="right") - 1, len(nodes) - 2
        )
        r = (value - knots[left]) / (knots[left + 1] - knots[left])
        value = np.where(
            nodes[left] == nodes[left + 1],
            nodes[left],
            (1 - r) * nodes[left] + r * nodes[left + 1],
        )
    return value
