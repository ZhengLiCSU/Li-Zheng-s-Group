"""Recalculate the variance difference from the changes in controls."""

import numpy as np


def matched(y, scale, adj, arm, ref, case, hlist, speeds):
    # Keeping all sample selections unchanged gives a testable accounting identity.
    A = 100 * (adj[:, 3] - adj[:, arm]) / scale
    Z = 100 * y[:, :, arm] / scale
    W = 100 * y[:, :, 3] / scale
    np.testing.assert_allclose(
        Z - W, np.broadcast_to(A[:, None], Z.shape), rtol=2.0e-10, atol=1.0e-10
    )
    av = A - A.mean(0)
    sig = Z - Z.mean(0)
    twice = 2 * (sig * av[:, None]).sum(0) / (len(y) - 1)
    penalty = A.var(0, ddof=1)
    benefit = twice - penalty
    np.testing.assert_allclose(
        benefit, Z.var(0, ddof=1) - W.var(0, ddof=1), atol=1.0e-12, rtol=1.0e-9
    )
    n, r = case

    def delete_one(P):
        length = len(P)
        deviations = P - P.mean(0)
        s = (deviations**2).sum(0)
        return np.sqrt(
            np.maximum(0.0, (s - length / (length - 1.0) * deviations**2) / (length - 2.0))
        )

    ratios = 100 * (1.0 - delete_one(W) / delete_one(Z))
    pooled = 100 * (
        1.0
        - np.linalg.norm(delete_one(W), axis=(1, 2))
        / np.linalg.norm(delete_one(Z), axis=(1, 2))
    )
    p = ref["peak"].max(-1) >= 1.0
    val = ref["w"] * p[:, :, None]
    total = val.sum((0, 1))
    dominant = 100 * val.max((0, 1)) / total
    effective = total**2 / (val * val).sum((0, 1))
    rows = []
    for i, h in enumerate(hlist):
        for j, s in enumerate(speeds):
            v = W[:, i, j]
            pct = np.abs(100 * (v / v.mean() - 1))
            rows.append(
                dict(
                    stories=n,
                    spatial_rank=r,
                    hf=h,
                    speed=s,
                    twice_covariance=twice[i, j],
                    change_variance=penalty[j],
                    net_variance_reduction=benefit[i, j],
                    omit_one_min_gain_pct=ratios[:, i, j].min(),
                    omit_one_max_gain_pct=ratios[:, i, j].max(),
                    pooled_omit_one_min_gain_pct=pooled.min(),
                    pooled_omit_one_max_gain_pct=pooled.max(),
                    reference_hf_crossings=int(p.sum()),
                    reference_max_share_pct=dominant[j],
                    reference_effective_contributions=effective[j],
                    q99_abs_deviation_from_mean_pct=np.quantile(pct, 0.99),
                    max_abs_deviation_from_mean_pct=pct.max(),
                    below_zero=int((v < 0.0).sum()),
                    above_one=int((y[:, i, 3, j] > 1.0).sum()),
                )
            )
    return rows
