import numpy as np
import osc_amplitude_density as tail
from osc_band import nom
from osc_band import th
from osc_conditional_response import get_fields
from osc_law import threshold
from osc_local_kernel import final_scores
from osc_peak_grid import exact_peaks
from osc_screen import physics
from osc_tail_design import features_h, tailfit
from osc_tail_sampling import cdf_h, pscore


def predicted(z, gate=0):
    m = physics()
    from protocol import EVENT, model, network_output

    lf, c = m.solve(z, 256, 4)
    mx = np.max(np.abs(c), axis=(1, 2))
    use = np.min(np.abs(mx[:, None] - th), axis=1) <= EVENT["gate"]
    if gate == 0:
        nn = network_output(model(), z, c)
        nn[~use] = lf[~use]
    elif gate == 1:
        nn = lf.copy()
        if use.any():
            nn[use] = network_output(model(), z[use], c[use])
    else:
        raise ValueError("invalid gate")
    return lf, nn, use


def medium(z, wt, gate=0):
    lf, nn, use = predicted(z, gate)
    x, k, p = get_fields(z, wt, lf, nn, use)
    a = exact_peaks(z, 640)
    d = np.log(a / lf)
    B, g, u, v = tailfit()
    Z, shift, sigma = features_h(x, d, a, None)
    m = np.log(a) + shift + sigma * (Z @ B)
    s = sigma * np.exp(np.clip(Z @ g, -3.0, 1.0))
    # Recheck a prescribed number at the larger inexpensive grid in both arms.
    # Use the scale of the observed discrepancy and the proximity to a threshold.
    closeness = np.min(abs(m[:, None] - threshold), 1)
    risk = abs(d) / (0.007 + closeness)
    I = np.argsort(-risk, kind="stable")[: len(z) // 8]
    b = exact_peaks(z[I], 1280)
    dd = np.log(b / a[I])
    m[I] = np.log(b) + dd / 15.0
    s[I] = np.maximum(2.0e-6, 0.06 * abs(dd)) / 1.5
    if not (np.isfinite(x).all() and np.isfinite(m).all() and s.min() > 0.0):
        raise ArithmeticError("prediction")
    return (x, lf, a, m, s, I, use)


def policy(V, w, read):
    x, lf, a, m, s, check, use = V
    wt = w[:, None] / nom
    B, g, u, v = tailfit()
    base = (m[:, None] - threshold) / s[:, None]
    P = cdf_h(base, u)
    J = np.argsort(-pscore(P, P, wt), kind="stable")[:6]
    obs = np.array([read(int(i)) for i in J])
    z = np.clip((np.log(obs) - m[J]) / s[J], -5.0, 5.0)
    mean = z.sum() / (40.0 + len(J))
    spread = np.sqrt((40.0 + np.sum(((z - mean) / 1.8) ** 2)) / (40.0 + len(J)))
    t = (base + mean) / spread
    c = cdf_h(t, u)
    scores = final_scores(x, lf, a, t, wt, c)
    mask = np.ones(len(lf), bool)
    mask[J] = False
    return J, obs, c, scores, check, mask


def finish(A, z, w, S, V, h, family, u, solver):
    done = []

    def read(i):
        if i in done or len(done) >= h:
            raise ArithmeticError("overdraw or repeated HF query")
        done.append(i)
        return float(solver(i))

    st = policy(V, w, read)
    assert len(done) == 6
    point = A["total"] - w @ S / len(z)
    value, ids, prob, scheme = tail.execute(st, h, family, w, u, read)
    assert len(set(done)) == h and np.array_equal(done, ids)
    assert prob.min() > 0 and prob.max() <= 1 and abs(prob.sum() - h) < 1.0e-7
    return value + point, st, ids, prob, scheme
