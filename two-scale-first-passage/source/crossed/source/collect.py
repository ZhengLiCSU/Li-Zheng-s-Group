"""Create portable audit data from completed groups. No training or selection is performed."""

from evaluate import *
from pathlib import Path
import shutil


def group_output(n, r, j, stamp):
    b = data(n, r, "paired", j)
    raw = data(n, r, "test", j)
    assert b["digest"] == stamp and int(b["index"]) == j and b["seed"] == keys["test"]
    assert raw["law"] == density_id(n, r)
    I = b["candidate"]
    assert len(I) == len(np.unique(I)) == L
    assert b["rho_min"] >= 0.02 * L / M - 1.0e-12 and abs(b["rho_sum"] - L) < 2.0e-8
    rho = np.zeros(M)
    rho[I] = b["rho"]
    out = {
        key: b[key]
        for key in [
            "p",
            "aux",
            "adjust",
            "initial",
            "mid",
            "corr",
            "extrapolated",
            "auxiliary",
            "seconds",
            "hf_times",
            "rho_min",
            "phase",
        ]
    }
    out["screen_hash"] = hashlib.sha256(raw["z"].tobytes()).hexdigest()
    for h in H:
        J = b[f"idx{h}"]
        assert len(J) == len(np.unique(J)) == h and np.all(rho[J] > 0)
        assert (
            abs(b[f"mass{h}"] - h) < 2.0e-8
            and b[f"floor{h}"] >= 0.02 * (h - PILOTS) / (L - PILOTS) - 1.0e-12
        )
        out[f"id{h}"] = J.astype(np.uint16)
        out[f"w{h}"] = raw["w"][J]
        out[f"rho{h}"] = rho[J]
        for tag in ["obs", "pi", "phat", "phase", "floor"]:
            out[f"{tag}{h}"] = b[f"{tag}{h}"]
    assert np.array_equal(out["id32"][:6], out["id64"][:6])
    assert len(np.union1d(out["id32"], out["id64"])) == PILOTS + b["hf_times"][:, 1].sum()
    if (n, r) == (45, 3):
        m = raw["timing"]
        for h in H:
            out[f"pred{h}"] = m[out[f"id{h}"]]
    return out


def collect(n, r, root):
    target = root / f"S{n}R{r}"
    target.mkdir(exist_ok=True, parents=True)
    stamp = fit_digest(n, r)
    obs = [group_output(n, r, j, stamp) for j in range(NTEST)]
    assert len(set(b["screen_hash"] for b in obs)) == NTEST
    grouped = {k: np.stack([b[k] for b in obs]) for k in obs[0]}
    ref = [data(n, r, "ref", j) for j in range(NREF)]
    for j, b in enumerate(ref):
        assert b["index"] == j and b["seed"] == keys["ref"] and b["law"] == density_id(n, r)
        np.testing.assert_array_equal(b["V"], b["w"] * (b["hf"].max(1) >= 1.0)[:, None])
    rw = np.stack([b["w"] for b in ref])
    rh = np.stack([b["hf"] for b in ref])
    reference = dict(w=rw, peak=rh, seconds=np.stack([b["time"] for b in ref]))
    if (n, r) == (45, 3):
        reference["first"] = np.stack([b["first"] for b in ref]).astype(np.uint16)
        assert np.array_equal(rh.max(2) >= 1.0, reference["first"].min(2) <= 400)
        grouped["multipliers"] = time_ratios(n, r)
    for name in ["signed", "calibration", "environment", "cos", "gauss", "fit", "netcheck"]:
        src = cell(n, r) / (name + ".npz")
        shutil.copyfile(src, target / src.name)
    np.savez_compressed(target / "reference.npz", **reference)
    np.savez_compressed(target / "groups.npz", **grouped)
    meta = {
        "structure": n,
        "rank": r,
        "digest": stamp,
        "screen": M,
        "candidate": L,
        "budgets": list(H),
        "pilots": PILOTS,
        "n_development": NDEV,
        "n_evaluation": NTEST,
        "n_reference": NREF,
        "n_direct_per_group": BREF,
        "streams": keys,
    }
    (target / "design.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(n, r, NTEST, stamp, flush=True)


if __name__ == "__main__":
    for n, r in [(45, 1), (45, 3), (30, 1), (30, 3)]:
        collect(n, r, Path(sys.argv[1]))
