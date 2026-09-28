"""Exact plane-wave solution of a slab impulse in (two-layer) anisotropic elastic media.

Conventions: Voigt order (xx, yy, zz, yz, xz, xy) with engineering shear, C in Pa; Christoffel matrix
Gamma_ik(n) = C_ijkl n_j n_l; modes ordered qP, qS1, qS2 (descending speed); active Bond rotation C' = M C M^T.
"""

import numpy as np
from scipy.special import erf

RHO = 2000.0  # kg/m3, both layers (the engine has a single momentum_inertia)
VOIGT = np.array([[0, 5, 4], [5, 1, 3], [4, 3, 2]])
# Schoenberg & Helbig (1997) orthorhombic model, C_IJ / rho [km^2/s^2]: C11 C22 C33 C44 C55 C66 C12 C13 C23
SH97 = (9.0, 9.84, 5.9375, 2.0, 1.6, 2.182, 3.6, 2.25, 2.4)


def stiffness(rot=(0.0, 0.0, 0.0), scale=1.0):
    """6x6 Voigt stiffness [Pa] of scale * SH97 actively rotated by R = Rz Ry Rx (angles z, y, x in degrees)."""
    c11, c22, c33, c44, c55, c66, c12, c13, c23 = SH97
    C = np.diag([c11, c22, c33, c44, c55, c66])
    C[[0, 1, 0, 2, 1, 2], [1, 0, 2, 0, 2, 1]] = c12, c12, c13, c13, c23, c23
    c, s = np.cos(np.radians(rot)), np.sin(np.radians(rot))
    R = (np.array([[c[0], -s[0], 0], [s[0], c[0], 0], [0, 0, 1]]) @ np.array([[c[1], 0, s[1]], [0, 1, 0], [-s[1], 0, c[1]]])
         @ np.array([[1, 0, 0], [0, c[2], -s[2]], [0, s[2], c[2]]]))
    pairs = [(0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1)]
    M = np.array([[R[i, k] * R[j, q] + (R[i, q] * R[j, k] if k != q else 0.0) for k, q in pairs] for i, j in pairs])
    return M @ C @ M.T * 1e6 * RHO * scale


def tensor(C6):
    """C_ijkl from the Voigt matrix."""
    return C6[VOIGT[:, :, None, None], VOIGT[None, None, :, :]]


def modes(C6, n):
    """Phase velocities (qP, qS1, qS2) and polarisations (columns) for the unit propagation direction n."""
    lam, g = np.linalg.eigh(np.einsum('ijkl,j,l->ik', tensor(C6), n, n) / RHO)
    g = g[:, ::-1]
    return np.sqrt(lam[::-1]), g * np.sign(g[np.abs(g).argmax(0), range(3)])  # LAPACK-independent sign


def pulse(kind, T, sigma=0.0):
    """Pulse f(tau) of duration T: 'rect' (box) or 'smooth' (sin^4, C^3); convolved with the unit Gaussian of standard
    deviation sigma (> 0: Kelvin-Voigt attenuation exp(-sigma^2 omega^2 / 2))."""
    if sigma and kind == 'rect':
        return lambda tau: (erf(tau / (np.sqrt(2) * sigma)) - erf((tau - T) / (np.sqrt(2) * sigma))) / 2
    if sigma:
        f, (xi, wi) = pulse(kind, T), np.polynomial.hermite_e.hermegauss(24)
        return lambda tau: sum(w * f(tau - sigma * x) for x, w in zip(xi, wi / wi.sum(), strict=True))
    if kind == 'rect':
        return lambda tau: ((tau > 0) & (tau <= T)).astype(float)
    return lambda tau: np.where((tau > 0) & (tau < T), np.sin(np.pi * np.clip(tau, 0, T) / T) ** 4, 0.0)


def impulse(C1, C2, n, mode, f, amp, s0, w, sI):
    """Velocity v(x, t) = sum_j a_j f(t - d_j - p_j . x) after the impulse v(x, 0) = amp g f in the slab |n.x - s0| < w/2
    of the medium C1 (n.x < sI; g: polarisation of `mode`, pulse duration w / c): two half pulses leave along +n and -n;
    the first one is reflected and transmitted at the interface n.x = sI with C2, R = (Z1 + Z2)^-1 (Z1 - Z2), T = I + R,
    Z = (rho Gamma(n))^(1/2), into the three modes of each layer. Returns v and the modal amplitudes R_k, T_k."""
    (c1, g1), (c2, g2) = modes(C1, n), modes(C2, n)
    Z1, Z2 = RHO * (g1 * c1) @ g1.T, RHO * (g2 * c2) @ g2.T
    R = np.linalg.solve(Z1 + Z2, Z1 - Z2)
    rk, tk = g1.T @ R @ g1[:, mode], g2.T @ (g1[:, mode] + R @ g1[:, mode])
    a, c, tI = amp / 2 * g1[:, mode], c1[mode], (sI - s0 - w / 2) / c1[mode]  # tI: the front reaches the interface
    lo, up = (lambda x: x @ n <= sI), (lambda x: x @ n > sI)
    terms = [(a, n / c, -(s0 + w / 2) / c, lo), (a, -n / c, (s0 - w / 2) / c, lo)]
    terms += [(amp / 2 * rk[k] * g1[:, k], -n / c1[k], tI + sI / c1[k], lo) for k in range(3)]
    terms += [(amp / 2 * tk[k] * g2[:, k], n / c2[k], tI - sI / c2[k], up) for k in range(3)]
    return (lambda x, t: sum(np.outer(f(t - d - x @ p) * reg(x), a) for a, p, d, reg in terms)), rk, tk
