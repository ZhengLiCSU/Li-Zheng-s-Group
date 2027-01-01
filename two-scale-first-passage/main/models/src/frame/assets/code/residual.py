from lf import Plane, np, peaks


def increment(y):
    return np.diff(y, axis=0, prepend=0.0).T / 0.0072


def features(u, z):
    x = increment(u)
    # Signed interstorey history along height. Use short lags to correct temporal discretization.
    x0 = x[:, 1::4]
    v = np.empty_like(x0)
    v[0] = 0.0
    v[1:] = x0[1:] - x0[:-1]
    a = np.empty_like(v)
    a[0] = 0.0
    a[1:] = v[1:] - v[:-1]
    T = np.empty((401, 4))
    T[:] = z[[0, 1, 3, 4]]
    return x, np.column_stack([x0, v, a, T])


class Net:
    def both(self, z):
        u = self.lf.simulate(z)
        x, H = features(u, z)
        p = self.w
        H = H.astype(np.float32)
        y = (
            H @ p["linear"]
            + p["intercept"]
            + np.tanh(H @ p["hidden"] + p["bias"]) @ p["readout"]
        )
        y[0] = 0.0
        return u, u + 0.0072 * y.T.cumsum(axis=0)

    def simulate(self, z):
        return self.both(z)[1]

    def margin(self, z):
        return np.repeat(
            np.array([np.log(peaks(self.simulate(row)).max()) for row in z])[:, None],
            3,
            axis=1,
        )
