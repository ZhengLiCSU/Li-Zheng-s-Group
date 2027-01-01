from harmonics import (
    ANCHOR,
    Bank,
    Conditional,
    D,
    Design,
    json,
    logsumexp,
    np,
    standard_logpdf,
    targets,
)


class Hybrid(Conditional):
    name = "combined_wind_and_harmonic_IS"
    # Mixture masses apply to the original, tangent-envelope and conditional laws.
    mass = np.array([0.06, 0.22, 0.72])

    def __init__(self, base):
        super().__init__(base, delta=self.mass[0], tau=0.055, offset=0.055)

    def combine(self, z, c):
        prior = self.base.log_components(z)
        levels = np.column_stack(
            [
                prior[:, 0],
                logsumexp(prior[:, 1:] + np.log(self.prob), axis=1),
                standard_logpdf(z) + c,
            ]
        )
        return logsumexp(np.log(self.mass) + levels, axis=1)

    def logpdf(self, z):
        return self.combine(z, self.component(z))

    def sample(self, n, rng):
        return self.sample_weight(n, rng)[0]

    def sample_weight(self, n, rng):
        batch = rng.choice(3, n, p=self.mass)
        z = np.empty((n, 38))
        ref = batch == 0
        if ref.any():
            z[ref] = self.ref.sample(int(ref.sum()), rng)
        j = rng.choice(len(self.prob), n, p=self.prob)
        for k, q in enumerate(self.base.q[1:]):
            flag = (j == k) & ~ref
            if flag.any():
                z[flag] = q.sample(int(flag.sum()), rng)
        c = np.empty(n)
        sel = batch == 2
        if sel.any():
            z1 = z[sel]
            c[sel] = self.component(z1, rng, True)
            z[sel] = z1
        if (~sel).any():
            c[~sel] = self.component(z[~sel])
        return z, np.exp(targets(z) - self.combine(z, c)[:, None])


def sampler():
    spec = json.loads((D / "envelope/design.json").read_text())
    return Hybrid(Design(Bank(D / "envelope/bank.npz"), spec["parameters"], spec["coeff"]))
