"""Reconstruct the signed displacement and velocity diagnostics for Figures 8–10."""

from dataclasses import replace
import json
import numpy as np
from experiment import (
    PHYSICS,
    LIMITS,
    proposal,
    inputs,
    lf_paths_and_peaks,
    interpolate,
    trained_model,
    network_output,
    DuffingOscillator,
)
import plot_response as paths
import plot_probability as probability


def response_figures(out):
    z, _ = inputs(0, proposal())
    dense_peaks, native_peaks = [], []
    for block in np.array_split(z, 8):
        coarse, peak = lf_paths_and_peaks(block)
        dense_peaks.extend(peak)
        native_peaks.extend(np.abs(coarse).max(axis=(1, 2)))
    dense_peaks, native_peaks = np.array(dense_peaks), np.array(native_peaks)
    b = LIMITS[0]
    scope = np.flatnonzero(abs(dense_peaks - b) <= 0.025)
    shortfall = dense_peaks[scope] - native_peaks[scope]
    row = int(scope[np.argmax(shortfall)])
    selected = z[row : row + 1]
    rigidity, _ = PHYSICS.parameters(selected)
    division = int(max(4, np.ceil(10 * np.sqrt(rigidity[0, 0]) / 64)))
    oscillator = DuffingOscillator(
        replace(PHYSICS.spec, steps=64 * division, substeps=1)
    )
    sub = np.abs(oscillator._rk4(selected, nonlinear=True, _checked=True)[0]).max(0)
    high = np.abs(PHYSICS._rk4(selected)[0]).max(0)
    series = [
        (oscillator.time[::division], sub[::division]),
        (oscillator.time, sub),
        (PHYSICS.time, high),
    ]

    def crossing(t, y):
        indices = np.flatnonzero(y >= b)
        return float(t[indices[0]]) if len(indices) else None

    meta = dict(
        threshold=b,
        input_index_zero_based=row,
        eligible_inputs=len(scope),
        substep_lf_peak=sub.max(),
        coarse_lf_peak=sub[::division].max(),
        hf_peak=high.max(),
        coarse_lf_first_crossing_s=crossing(*series[0]),
        substep_lf_first_crossing_s=crossing(*series[1]),
        hf_first_crossing_s=crossing(*series[2]),
    )
    probability.figure10((meta, dense_peaks[scope], shortfall, series), out)
    z = z[:2048]
    coarse, low_peak = lf_paths_and_peaks(z)
    low = interpolate(coarse)
    gate = np.min(np.abs(native_peaks[: len(z), None] - LIMITS), axis=1) <= 0.1
    ids = np.flatnonzero(gate)
    model = trained_model()
    hybrid = low.copy()
    for batch in np.array_split(ids, (len(ids) + 127) // 128):
        hybrid[batch] = network_output(model, z[batch], coarse[batch], signed=True)
    hybrid_peak = low_peak.copy()
    hybrid_peak[gate] = network_output(model, z[gate], coarse[gate])
    high = np.concatenate([PHYSICS._rk4(block) for block in np.array_split(z, 4)])
    hpeak = abs(high).max(axis=(1, 2))
    ranked = ids[np.argsort(low_peak[ids], kind="stable")]
    traces = ranked[
        np.floor((len(ranked) - 1) * np.array([0.25, 0.5, 0.75])).astype(int)
    ]
    remaining = np.setdiff1d(ids, traces)
    phase = remaining[np.argmin(np.abs(low_peak[remaining] - b))]
    data = dict(
        t=PHYSICS.time,
        thresholds=LIMITS,
        gate=gate,
        trace_rows=traces,
        phase_row=phase,
        hf_paths=high,
        lf_paths=low,
        hybrid_paths=hybrid,
        hf_terminal=hpeak,
        lf_terminal=low_peak,
        hybrid_terminal=hybrid_peak,
    )
    metrics = {}
    actual = hpeak[:, None] >= LIMITS
    for name, y, peak in [("LF", low, low_peak), ("LF_NN", hybrid, hybrid_peak)]:
        events = peak[:, None] >= LIMITS
        metrics[name] = dict(
            pooled_path_rrmse_pct=100 * np.linalg.norm(y - high) / np.linalg.norm(high),
            gate_on_pooled_path_rrmse_pct=100
            * np.linalg.norm(y[gate] - high[gate])
            / np.linalg.norm(high[gate]),
            false_negatives=np.sum(actual & ~events, axis=0).tolist(),
            false_positives=np.sum(~actual & events, axis=0).tolist(),
            terminal_peak_rmse=np.sqrt(np.mean((peak - hpeak) ** 2)),
        )
    (out / "response_metrics.json").write_text(json.dumps(metrics, indent=2))
    for n, fn in [(8, paths.figure_08), (9, paths.figure_09)]:
        fig = fn(data)[0]
        fig.savefig(out / f"Figure_{n:02}.pdf", dpi=450)
        paths.plt.close(fig)
