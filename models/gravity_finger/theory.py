"""One horizontal Fourier mode on the diffusive boundary layer below a saturated top: its measures and linear theory.

Units of Tilton & Riaz (2014): length H (the layer thickness), time phi H / U, velocity U = K drho g / mu,
Ra = U H / (phi D); z points down from the top z = 0, where c = 1. A mode of wavenumber k is the concentration
2 c(z) cos(k x) with the vertical velocity 2 w(z) cos(k x) and the horizontal velocity -2 u(z) sin(k x),
    (d2/dz2 - k^2) w = -k^2 c,   u = (1/k) dw/dz,   w = 0 at z = 0 and z = 1,
and its magnitude is E_k = sqrt(int_0^1 (u^2 + w^2 + c^2) dz) (their Eq. 3.19). In the linear regime
    dc/dt = (1/Ra) (d2/dz2 - k^2) c - w dc_b/dz,   c = 0 at z = 0,   dc/dz = 0 at z = 1       (their Eq. 3.5),
with the base state c_b = erfc(z sqrt(Ra / (4 t))), exact while the layer is far from the bottom.
All functions work on the n cell centres z_j = (j + 1/2) / n, with second-order differences.
"""
import numpy as np
from scipy.sparse import bmat, diags, identity
from scipy.sparse.linalg import splu


def laplacian(k, n, top, bottom):
    """d2/dz2 - k^2 on n cell centres; `top`, `bottom`: 'zero' (value 0 at the face) or 'flat' (zero gradient)."""
    main = np.full(n, -2.0)
    main[0] += {'zero': -1.0, 'flat': 1.0}[top]
    main[-1] += {'zero': -1.0, 'flat': 1.0}[bottom]
    return (diags([np.ones(n - 1), main, np.ones(n - 1)], [-1, 0, 1]) * n**2 - k**2 * identity(n)).tocsc()


def velocity(k, c):
    """w(z) of the mode c(z)."""
    return splu(laplacian(k, c.size, 'zero', 'zero')).solve(-k**2 * c)


def magnitude(k, c):
    """E_k of the mode c(z)."""
    n = c.size
    w = velocity(k, c)
    u = np.diff(np.concatenate([[-w[0]], w, [-w[-1]]])) * n / k        # (1/k) dw/dz at the faces; w = 0 at both ends
    return np.sqrt((0.5 * (u[1:]**2 + u[:-1]**2) + w**2 + c**2).sum() / n)


def dominant_mode(ra, t_p):
    """The initial perturbation xi exp(-xi^2), xi = z sqrt(Ra / (4 t_p)) (their Eq. 2.6), and its integral over z."""
    s = np.sqrt(4.0 * t_p / ra)
    return (lambda z: z / s * np.exp(-(z / s)**2)), (lambda z: -0.5 * s * np.exp(-(z / s)**2))


def linear(ra, k, c, t0, times, dt):
    """Linear evolution of the mode c(z) given at t0: c(z) at the given times (BDF2 after a backward-Euler step)."""
    n = c.size
    z = (np.arange(n) + 0.5) / n
    lap_c, lap_w = laplacian(k, n, 'zero', 'flat') / ra, laplacian(k, n, 'zero', 'zero')
    eye = identity(n, format='csc')
    c, c_old, t, out = c.copy(), None, t0, []
    for t_end in times:
        while t < t_end - 1e-12:
            step = min(dt, t_end - t)
            bdf2 = c_old is not None and abs(step - dt) < 1e-12
            grad = -np.exp(-z**2 * ra / (4.0 * (t + step))) * np.sqrt(ra / (np.pi * (t + step)))    # dc_b/dz
            a = bmat([[(1.5 if bdf2 else 1.0) / step * eye - lap_c, diags(grad)], [k**2 * eye, lap_w]], format='csc')
            rhs = (2.0 * c - 0.5 * c_old) / step if bdf2 else c / step
            c_old, c, t = (c if abs(step - dt) < 1e-12 else None), splu(a).solve(np.concatenate([rhs, np.zeros(n)]))[:n], t + step
        out.append(c.copy())
    return np.array(out)
