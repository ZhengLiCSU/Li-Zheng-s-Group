from __future__ import annotations
import numpy as np
import hashlib
from geometry import LocalGeometry, prediction

CP = (6, 12, 20, 32, 48, 64)


def selection_law(distance, risk, mode):
    assert np.isfinite(distance).all() and np.isfinite(risk).all() and np.all(risk >= 0)
    N = len(distance)
    band = np.zeros(N, bool)
    band[np.argsort(distance, kind="stable")[: max(1, int(np.ceil(N / 8)))]] = True
    assert mode == "boundary"
    eligible = band
    local = np.zeros(N)
    score = np.sqrt(risk[eligible])
    score = np.ones_like(score) if score.max() == 0 else score / score.max()
    local[eligible] = score / score.sum()
    p = 0.2 / N + 0.8 * local
    assert np.isfinite(p).all() and np.all(p >= 0) and (abs(p.sum() - 1) < 1e-12)
    return (p, band)


def run(
    z,
    w,
    s,
    m,
    x,
    gradient,
    uniforms,
    local_rng,
    query_one,
    cheap_margin,
    *,
    on_plan=None,
    mode,
):
    assert mode == "boundary"
    z, w, s, m, x, gradient = [
        np.array(v, float, copy=True) for v in (z, w, s, m, x, gradient)
    ]
    M, K = w.shape
    assert len(uniforms) == 64 and M > 64
    assert s.shape == m.shape == (M, K) and x.shape == gradient.shape == z.shape
    geo = LocalGeometry(z, m, x, gradient)
    known = np.zeros(K)
    mask = np.ones(M, bool)
    ids = []
    observed = []
    phis = []
    prob = []
    predm = []
    predpi = []
    bases = []
    innovations = []
    selected_b = []
    law_sha = []
    band_counts = []
    inside = []
    minp = []
    zeros = []
    inv = []
    locals_z = []
    locals_m = []
    checkpoints = []
    details = []
    shifts = []
    selection_sigmas = []
    support_masses = []
    error_risks = []
    cheap = (w * s).mean(0)
    for t in range(64):
        remaining = np.flatnonzero(mask)
        past = np.asarray(ids, int)
        pred = prediction(
            w,
            s,
            m,
            x,
            geo.gradient,
            past,
            np.asarray(observed).reshape(-1, K),
            remaining,
            geo.radii_for(past),
        )
        p, band = selection_law(pred["distance"], pred["risk"], mode)
        cdf = np.cumsum(p)
        last_positive = int(np.flatnonzero(p > 0)[-1])
        cdf[last_positive:] = 1.0
        loc = min(int(np.searchsorted(cdf, uniforms[t], side="right")), last_positive)
        j = int(remaining[loc])
        assert p[loc] > 0
        digest = hashlib.sha256(np.ascontiguousarray(p).tobytes()).hexdigest()
        base = (known + pred["b"].sum(0)) / M
        plan = dict(
            step=t + 1,
            index=j,
            probability=float(p[loc]),
            remaining_count=len(remaining),
            law_sha256=digest,
            band_count=int(band.sum()),
            in_band=bool(band[loc]),
            zero_probability_count=int(np.sum(p == 0)),
            minimum_probability=float(p.min()),
            predicted_margin=pred["corrected"][loc],
            predicted_event=pred["pi"][loc],
            predicted_residual=pred["b"][loc],
            predictable_base=base,
            completed_HF_before_plan=t,
            local_shift=float(pred["shift"][loc]),
            selection_sigma=float(pred["sigma"][loc]),
            support_mass=float(pred["support_mass"][loc]),
            misclassification_risk=pred["error_risk"][loc],
        )
        if on_plan is not None:
            on_plan(plan)
        margin = np.asarray(query_one(j), float)
        assert margin.shape == (K,) and np.isfinite(margin).all()
        y = (margin >= 0).astype(float)
        r = w[j] * (y - s[j])
        innovation = (r - pred["b"][loc]) / (M * p[loc])
        phi = base + innovation
        known += r
        mask[j] = False
        ids.append(j)
        observed.append(margin)
        phis.append(phi)
        prob.append(p[loc])
        predm.append(pred["corrected"][loc])
        predpi.append(pred["pi"][loc])
        bases.append(base)
        innovations.append(innovation)
        selected_b.append(pred["b"][loc])
        shifts.append(pred["shift"][loc])
        selection_sigmas.append(pred["sigma"][loc])
        support_masses.append(pred["support_mass"][loc])
        error_risks.append(pred["error_risk"][loc])
        law_sha.append(digest)
        band_counts.append(int(band.sum()))
        inside.append(bool(band[loc]))
        minp.append(p.min())
        zeros.append(int(np.sum(p == 0)))
        inv.append(1 / (len(remaining) * p[loc]))
        zz, mm, meta = geo.add(j, local_rng, cheap_margin)
        locals_z.append(zz)
        locals_m.append(mm)
        details.append(meta)
        if t + 1 in CP:
            checkpoints.append(
                dict(total=t + 1, probability=cheap + np.mean(phis, axis=0))
            )
    phi = np.asarray(phis)
    observed = np.asarray(observed)
    predm = np.asarray(predm)
    innovations = np.asarray(innovations)
    point = cheap + phi.mean(0)
    trace = dict(
        ids=np.asarray(ids),
        observed_margins=observed,
        phi=phi,
        probability=np.asarray(prob),
        predicted_margins=predm,
        predicted_events=np.asarray(predpi),
        predictable_base=np.asarray(bases),
        innovation=innovations,
        predicted_residual=np.asarray(selected_b),
        uniforms=np.asarray(uniforms),
        law_sha256=np.asarray(law_sha, dtype="S64"),
        band_count=np.asarray(band_counts),
        in_band=np.asarray(inside),
        minimum_probability=np.asarray(minp),
        zero_probability_count=np.asarray(zeros),
        inverse_relative_uniform=np.asarray(inv),
        local_shift=np.asarray(shifts),
        selection_sigma=np.asarray(selection_sigmas),
        support_mass=np.asarray(support_masses),
        misclassification_risk=np.asarray(error_risks),
    )
    localarrays = dict(
        z=np.concatenate(locals_z) if locals_z else np.empty((0, z.shape[1])),
        margin=np.concatenate(locals_m) if locals_m else np.empty((0, K)),
    )
    diagnostics = dict(
        local_proxy_rows=len(localarrays["z"]),
        near_boundary_HF=int(sum(inside)),
        max_inverse_selection_relative_to_uniform=float(max(inv)),
        max_abs_innovation_contribution=np.max(abs(innovations / 64), axis=0),
        prequential_margin_RMSE=np.sqrt(np.mean((observed - predm) ** 2, axis=0)),
        predicted_safe_actual_failure=np.sum((predm < 0) & (observed >= 0), axis=0),
        predicted_failure_actual_safe=np.sum((predm >= 0) & (observed < 0), axis=0),
        zero_support_steps=int(sum((v > 0 for v in zeros))),
        unbiased_pool_correction=True,
        geometry_updates=details,
    )
    assert len(set(ids)) == 64 and diagnostics["local_proxy_rows"] == 640
    return dict(
        probability=point,
        neural_contribution=cheap,
        signed_correction=point - cheap,
        trace=trace,
        localarrays=localarrays,
        checkpoints=checkpoints,
        diagnostics=diagnostics,
    )
