"""Leave out one assessment group at a time and classify the two limit states."""

from pathlib import Path
import json
import numpy as np

root = Path(__file__).resolve().parents[1]


def rec(n):
    return np.load(root / "main/models/records" / (n + ".npz"))


def feature(n):
    a = rec(n)
    ref = a["reference"].mean(0)
    # average the 6 by 3 squared relative errors within each arm of the group
    mse = ((a["full"] / ref - 1) ** 2 + (a["C"] + a["H"]) / ref**2).mean((1, 3))

    def gain(m):
        return 100 * (1 - np.sqrt(m[..., 1] / m[..., 0]))

    loo = gain(mse.sum(0) - mse)
    j = int(mse[:, 1].argmax())
    u = gain(((a["first"] / ref - 1) ** 2).mean((0, 1, 3)))
    return dict(
        groups=len(mse),
        ratio_gain_pct=gain(mse.sum(0)),
        single_draw_gain_pct=u,
        leave_one_out_min_pct=loo.min(),
        leave_one_out_max_pct=loo.max(),
        max_group_index_0based=j,
        largest_group_contribution_pct=100 * mse[j, 1] / mse[:, 1].sum(),
        reference=ref.tolist(),
        leave_largest_out_pct=loo[j],
    )


a, b = feature("frame"), feature("frame_repeat")

physical = {}
for label in ("S30R1", "S30R3", "S45R1", "S45R3"):

    def load(stem):
        return np.load(root / "crossed/records" / label / (stem + ".npz"))

    ref = load("reference")
    f = load("fit")
    g = load("groups")
    assert ref["peak"].shape == (64, 1024, 2)
    roof, drift = (ref["peak"].reshape(-1, 2) >= 1).T
    weights = ref["w"].reshape(-1, 3)
    cases = (roof & ~drift, drift & ~roof, drift & roof)
    contrib = np.stack([weights[mask].sum(0) for mask in cases])
    probs = contrib.sum(0) / len(roof)
    assert np.allclose(probs, weights[roof | drift].sum(0) / len(roof), rtol=1e-10, atol=0)
    share = contrib / contrib.sum(0) * 100
    est = g["p"] * 100 / f["scale"]
    assert est.shape == (192, 2, 4, 3)
    var = est.var(axis=0, ddof=1)
    gain = 100 * (1 - np.sqrt(var[:, 3] / var[:, 1]))
    agg = 100 * (1 - np.sqrt(var[:, 3].mean() / var[:, 1].mean()))
    v = est - est.mean(axis=0)
    e = v[:, :, 1, :]
    change = v[:, :, 3, :] - e
    twoc = -2 * (change * e).mean() * 192 / 191
    d = (change**2).mean() * 192 / 191
    assert np.allclose(twoc - d, var[:, 1].mean() - var[:, 3].mean())
    physical[label] = dict(
        hf_inputs=len(roof),
        order_of_events=["roof_only", "drift_only", "both_ever"],
        counts=[int(m.sum()) for m in cases],
        wind_speeds=[50, 45, 40],
        weighted_first_passage_probabilities=probs.tolist(),
        weighted_shares_pct=share.tolist(),
        gain_scaled_sd_pct=agg,
        budgets=[32, 64],
        by_budget_and_wind_pct=gain.tolist(),
        twice_covariance=twoc,
        adjustment_variance=d,
    )

print(json.dumps(dict(primary=a, replication=b, crossed=physical), indent=2))
