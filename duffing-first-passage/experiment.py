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
from correction import run, CP
from geometry import local_geometry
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
SAMPLE_SIZE = 15360
torch.set_num_threads(1)


def proposal(name="sampling"):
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


def inputs(index, q):
    rows, weights = [], []
    for chunk, start in enumerate(range(0, SAMPLE_SIZE, 4096)):
        rng = np.random.default_rng(
            np.random.SeedSequence([202612091727, index, chunk])
        )
        z = q.sample(min(4096, SAMPLE_SIZE - start), rng)
        rows.append(z)
        weights.append(q.importance_weights(z))
    return np.concatenate(rows), np.concatenate(weights)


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


def predictions(z, model=None):
    coarse, peak = lf_paths_and_peaks(z)
    sparse = (1 - (1 - np.abs(coarse))).max(axis=(1, 2))
    gate = np.min(np.abs(sparse[:, None] - LIMITS), axis=1) <= EVENT["gate"]
    combined = peak.copy()
    lf_scores = score(peak, "LF")
    combined_scores = lf_scores.copy()
    if model is not None and gate.any():
        combined[gate] = network_output(model, z[gate], coarse[gate])
        combined_scores[gate] = score(combined[gate], "NN")
    return peak, combined, lf_scores, combined_scores


def hf_peaks(z):
    return np.concatenate(
        [
            np.abs(PHYSICS._rk4(z[i : i + 1024])).max(axis=(1, 2))
            for i in range(0, len(z), 1024)
        ]
    )


def sequential(index, z, w, peak, scores, model, get_peak):
    margin = np.log(peak[:, None] / LIMITS)
    geometry = local_geometry(z, margin)
    uniforms = np.random.default_rng([202612091728, index]).random(64)
    rng = np.random.default_rng([202612091729, index])
    return run(
        z,
        np.broadcast_to(w[:, None], margin.shape),
        scores,
        margin,
        geometry["x"],
        geometry["gradient"],
        uniforms,
        rng,
        lambda j: np.log(get_peak(j) / LIMITS),
        lambda rows: np.log(predictions(rows, model)[1][:, None] / LIMITS),
        mode="boundary",
    )


def evaluate(index, q, model, framework_only=False):
    torch.set_num_threads(4)
    z, w = inputs(index, q)
    columns = [predictions(z[s : s + 4096], model) for s in range(0, len(z), 4096)]
    low, hybrid, low_score, hybrid_score = map(np.concatenate, zip(*columns))
    torch.set_num_threads(1)
    truth = None if framework_only else hf_peaks(z)

    def get_peak(j):
        return hf_peaks(z[j : j + 1])[0] if framework_only else truth[j]

    estimates = {}
    arms = [("hybrid64", hybrid, hybrid_score, model)]
    if not framework_only:
        arms.append(("lf64", low, low_score, None))
    for key, peak, scores, predictor in arms:
        result = sequential(index, z, w, peak, scores, predictor, get_peak)
        for c in result["checkpoints"]:
            estimates[key, c["total"]] = c["probability"]
    if truth is not None:
        all_events = w[:, None] * (truth[:, None] >= LIMITS)
        ids = np.random.default_rng([202612091730, index]).choice(
            len(z), 64, replace=False
        )
        for n in CP:
            estimates["direct64", n] = all_events[ids[:n]].mean(0)
        estimates["full_hf", len(z)] = all_events.mean(0)
    estimates["uncorrected_lf", 0] = (w[:, None] * low_score).mean(0)
    estimates["uncorrected_lf_nn", 0] = (w[:, None] * hybrid_score).mean(0)
    return estimates


def run_reference():
    q = proposal("reference_sampling")
    sums = np.zeros(3)
    for chunk in range(240):
        rng = np.random.default_rng(
            np.random.SeedSequence(20260927071, spawn_key=(21, chunk))
        )
        z = q.sample(12500, rng)
        w = q.importance_weights(z)
        sums += (w[:, None] * (hf_peaks(z)[:, None] >= LIMITS)).sum(0)
        print(f"Reference chunk {chunk + 1}/240", flush=True)
    return sums / 3000000


def calibrate_thresholds():
    q = proposal("reference_sampling")
    measures = []
    for chunk in range(32):
        rng = np.random.default_rng(
            np.random.SeedSequence(20260927071, spawn_key=(11, chunk))
        )
        z = q.sample(8192, rng)
        measures.append((hf_peaks(z), q.importance_weights(z)))
    peaks, weights = map(np.concatenate, zip(*measures))
    order = np.argsort(peaks, kind="stable")
    distinct, first = np.unique(peaks[order], return_index=True)
    mass = np.add.reduceat(weights[order], first)
    survival = np.cumsum(mass[::-1], dtype=np.float64)[::-1] / len(peaks)
    thresholds = []
    for target in (1e-3, 1e-4, 1e-5):
        k = np.flatnonzero(survival[1:] <= target)[0] + 1
        thresholds.append(distinct[k - 1] / 2 + distinct[k] / 2)
    return np.array(thresholds)
