"""Initialize only the two low-cost coefficient kernels in a separate interpreter.
A first in-memory JIT specialization and a specialization loaded from disk differ
in the last digits of these two fast-math kernels on the study machine.  Published
inputs used the disk versions. No validation records or solver calls are involved.
"""

if __name__ == "__main__":
    import numpy as np
    import generate

    import transfer, upper_response

    x = np.zeros((2, 38), dtype=np.float64)
    for module in (transfer, upper_response):
        mu, d = module.coeffs(x, *module.arrays()[:-1])
        assert np.isfinite(mu).all() and np.isfinite(d).all()
