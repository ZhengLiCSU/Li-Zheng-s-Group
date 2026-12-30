"""Two-node Timoshenko member matrices. The element integration is local."""

import numpy as np
from functools import lru_cache

E0, POISSON, RHO, M0, GRAVITY = 2.0e11, 0.30, 7850.0, 1.4e6, 9.80665
# Rectangular section properties and transverse shear coefficients.
SHEAR = 0.84211
SEC_J = {1: 0.025460, 2: 0.0024173, 3: 0.00055714}


def cubic(r):
    # Lagrange basis on the unit interval. The endpoint nodes come first.
    loc = np.array([0.0, 1.0, 1.0 / 3.0, 2.0 / 3.0])
    P = np.linalg.inv(np.vander(loc, 4, increasing=True))
    return np.array([1, r, r * r, r**3]) @ P, np.array([0, 1, 2 * r, 3 * r * r]) @ P


@lru_cache(None)
def local_beam(length, width, height, tag):
    """Cubic Timoshenko kinematics, two internal points condensed elastically.

    Section strain vector: axial, shear y, shear z, twist, curvature y,
    curvature z. The consistent mass includes section rotary inertia.
    The last matrix is the second-order energy per unit tensile axial force.
    """
    A = width * height
    Iy = width * height**3 / 12
    Iz = height * width**3 / 12
    G0 = E0 / (2 * (1 + POISSON))
    D = np.array([E0 * A, SHEAR * G0 * A, SHEAR * G0 * A, G0 * SEC_J[tag], E0 * Iy, E0 * Iz])
    R = RHO * np.array([A, A, A, Iy + Iz, Iy, Iz])
    K, M, H = (np.zeros((24, 24)) for _ in range(3))
    for nquad in (3, 4):
        points, quad = np.polynomial.legendre.leggauss(nquad)
        for p, w in zip(points, quad):
            l, dl = cubic(0.5 * (1 + p))
            N = np.kron(l, np.eye(6))
            DN = np.kron(dl / length, np.eye(6))
            ds = length * w / 2
            if nquad == 3:
                B = DN.copy()
                B[1] -= N[5]  # dv/dx - theta_z
                B[2] += N[4]  # dw/dx + theta_y
                K += ds * B.T @ (D[:, None] * B)
                H += ds * DN[1:3].T @ DN[1:3]
            else:
                M += ds * N.T @ (R[:, None] * N)
    T = np.vstack([np.eye(12), np.linalg.solve(K[12:, 12:], -K[12:, :12])])
    return tuple(T.T @ mat @ T for mat in (K, M, H))


@lru_cache(None)
def beam(dx, dy, dz, tag, width, height):
    vec = np.array([dx, dy, dz])
    length = np.linalg.norm(vec)
    ex = vec / length
    ey = np.array([-dy, dx, 0.0]) if dx or dy else np.array([0.0, 1.0, 0.0])
    ey = ey / np.linalg.norm(ey)
    ez = np.cross(ex, ey)
    rotation = np.kron(np.eye(4), np.stack((ex, ey, ez)))
    k, m, h = local_beam(length, width, height, tag)
    return (
        rotation.T @ k @ rotation,
        rotation.T @ m @ rotation,
        rotation.T @ h @ rotation,
        E0 * width * height / length,
        ex,
    )
