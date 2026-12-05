import abc
import math

import numpy as np
from numba import jit


class Flash:
    def __init__(self, nph, nc, ni=0):
        self.nph = nph
        self.nc = nc
        self.ni = ni
        self.ns = nc + ni

        self.nu = []
        self.X = []
        self.temperature: float = 0.0

    @abc.abstractmethod
    def evaluate(self, pressure, temperature, zc):
        pass

    def get_flash_results(self):
        return self


class SinglePhase(Flash):
    def __init__(self, nc):
        super().__init__(nph=1, nc=nc)

    def evaluate(self, pressure, temperature, zc):
        self.nu, self.X = np.array([1.0]), np.array([zc])
        self.temperature = temperature
        return 0


class ImmisciblePurePhases(Flash):
    """
    Assign each component to its own pure phase without phase equilibrium.
    """

    def __init__(self, nc: int):
        super().__init__(nph=nc, nc=nc)

    def evaluate(self, pressure: float, temperature: float, zc: np.ndarray) -> int:
        self.nu = np.array(zc, copy=True)
        self.X = np.eye(self.nc)
        self.temperature = temperature
        return 0


class ConstantK(Flash):
    def __init__(self, nc, ki, eps=1e-11):
        """
        Constant K-value flash with the Rachford-Rice solver ``RR2``.
        K-values are defined as Ki = yi/xi, with the y-phase returned as phase 0.

        :param nc: Number of components
        :param ki: K-values per component (Ki = yi/xi)
        :param eps: margin of the phase fraction from the poles of Rachford-Rice, see ``RR2``
        """
        super().__init__(nph=2, nc=nc)

        self.rr_eps = eps
        self.K_values = np.array(ki)

    def evaluate(self, pressure, temperature, zc):
        """:returns: 1 where ``RR2`` finds no root (``nu`` and ``X`` are NaN), else 0"""
        self.nu, self.X = RR2(self.K_values, zc, self.rr_eps)
        self.temperature = temperature
        return int(math.isnan(self.nu[0]))


@jit(nopython=True)
def _no_root(n):
    return [np.nan, np.nan], [np.full(n, np.nan), np.full(n, np.nan)]


@jit(nopython=True)
def RR2(k, zc, eps=0.0):
    """
    Two-phase split of zc for K-values K_i = y_i / x_i: the root nu of the Rachford-Rice equation
    sum_i z_i (K_i - 1) / (1 + nu (K_i - 1)) = 0 between the poles 1 / (1 - K_max) < nu < 1 / (1 - K_min) of the
    components present (z_i > 0), also outside 0 <= nu <= 1 (negative flash); x_i = y_i = 0 where z_i <= 0.

    The sign of f(0) = sum_i z_i (K_i - 1) gives the side of the root and the pole on that side, K_p = K_max for
    nu < 0 and K_min for nu > 0. The unknown is the denominator of that pole, w = 1 + nu (K_p - 1) in (0, 1], in
    which every other denominator, 1 + nu (K_i - 1) = w + (1 - w) (K_p - K_i) / (K_p - 1), is a sum of non-negative
    terms: the compositions stay accurate next to the pole. Newton in ln w, safeguarded by bisection.

    :param k: K-values
    :param zc: overall composition
    :param eps: margin of nu from the pole on the side of the root, up to nu = 0; where the root lies closer to the
        pole, nu ends at the margin and x and y do not sum to 1. With 0, the root is solved up to the pole.
    :returns: ([nu, 1 - nu], [y, x]) with nu the fraction of the y-phase; NaN where there is no root: fewer than two
        components present, no K_i above 1 or none below 1 among them, or a z_i or the K_i of a component present
        not finite (or K_i < 0)
    """
    n = zc.shape[0]
    n_present, k_max, k_min, f0 = 0, -np.inf, np.inf, 0.0
    for i in range(n):
        if zc[i] > 0.0:
            if not (zc[i] < np.inf and 0.0 <= k[i] < np.inf):
                return _no_root(n)
            n_present += 1
            k_max, k_min = max(k_max, k[i]), min(k_min, k[i])
            f0 += zc[i] * (k[i] - 1.0)
        elif not zc[i] <= 0.0:
            return _no_root(n)
    if n_present < 2 or not k_max > 1.0 > k_min:
        return _no_root(n)
    x, y = np.zeros(n), np.zeros(n)
    if f0 == 0.0:
        for i in range(n):
            if zc[i] > 0.0:
                x[i] = zc[i]
                y[i] = k[i] * zc[i]
        return [0.0, 1.0], [y, x]

    kp = k_max if f0 < 0.0 else k_min
    kp1 = kp - 1.0
    # g(w) = sum_i z_i (K_i - 1) / (K_p - 1) / (1 + nu (K_i - 1)) = zp / w + sum_i z_i b_i / (w + (1 - w) a_i), where
    # zp sums the components with K_i = K_p
    a, b = np.zeros(n), np.zeros(n)
    zp, r_neg, r0 = 0.0, 0.0, 0.0
    for i in range(n):
        if zc[i] > 0.0:
            if k[i] == kp:
                zp += zc[i]
            else:
                a[i] = (kp - k[i]) / kp1
                b[i] = (k[i] - 1.0) / kp1
                if b[i] < 0.0:
                    r_neg -= zc[i] * b[i]
                r0 += zc[i] * b[i] / a[i]
    # g > zp / w - r_neg, with r_neg > 0 from a component on the other side of 1: g > 0 below w = zp / r_neg;
    # g(1) = f0 / (K_p - 1) < 0
    u_lo = math.log(min(1.0, 0.5 * zp / r_neg))
    # with eps > 0, nu keeps eps from the pole: w >= eps |K_p - 1|; a root below ends at that bound
    if eps > 0.0:
        u_lo = max(u_lo, math.log(min(1.0, eps * abs(kp1))))
    u_hi = 0.0
    # start from the root of g ~ zp / w + r0, the form of g near the pole
    u = max(math.log(zp / -r0), u_lo) if -r0 > zp else 0.5 * u_lo
    for _ in range(100):
        w = math.exp(u)
        omw = -math.expm1(u)
        g = zp / w
        dg = -g
        for i in range(n):
            if zc[i] > 0.0 and k[i] != kp:
                d = w + omw * a[i]
                t = zc[i] * b[i] / d
                g += t
                dg -= w * t * b[i] / d
        if g > 0.0:
            u_lo = u
        elif g < 0.0:
            u_hi = u
        else:
            break
        u_new = u - g / dg
        if not u_lo < u_new < u_hi:
            u_new = 0.5 * (u_lo + u_hi)
        tol = 1e-15 * max(1.0, abs(u))
        if abs(u_new - u) <= tol or u_hi - u_lo <= tol:
            u = u_new
            break
        u = u_new
    else:
        return _no_root(n)

    w = math.exp(u)
    omw = -math.expm1(u)
    for i in range(n):
        if zc[i] > 0.0:
            x[i] = zc[i] / w if k[i] == kp else zc[i] / (w + omw * a[i])
            y[i] = k[i] * x[i]
    return [-omw / kp1, (kp - w) / kp1], [y, x]


class SolidFlash(Flash):
    """
    SolidFlash class is a wrapper around a flash of fluid components/phases and normalized solid that reacts kinetically
    This is used in a formulation where the solid is a regular component with mole fractions, just does not flow
    It is a composition of a Flash object.
    During evaluate(), it normalizes fluid composition, evaluates Flash and renormalizes
    """

    def __init__(
        self,
        flash: Flash,
        nc_fl: int,
        np_fl: int,
        ni: int = 0,
        nc_sol: int = 0,
        np_sol: int = 0,
    ):
        """
        Constructor of SolidFlash

        :param flash: Flash object for fluid components/phases
        :param nc_fl: Number of fluid components
        :param np_fl: Number of fluid phases
        :param ni: Number of ions
        :param nc_sol: Number of solid components
        :param np_sol: Number of solid phases
        """
        super().__init__(np_fl, nc_fl, ni)
        self.flash = flash

        self.nc_fl = self.ns
        self.np_fl = self.nph
        self.nc_sol = nc_sol
        self.np_sol = np_sol

    def evaluate(self, pressure, temperature, zc):
        """Evaluate flash normalized for solids.

        Normalizes the fluid part of ``zc`` (solids removed), evaluates the wrapped
        fluid flash, then re-appends the solid phase fractions to ``nu``/``X``.

        If the wrapped flash fails and leaves its phase compositions mis-shaped,
        the fluid part of ``X`` is filled with NaN and the error count is
        incremented instead of raising, so the caller (OBL point generation)
        can detect the failed supporting point downstream.

        :param pressure: Pressure at the evaluated point.
        :param temperature: Temperature (may be None for isothermal physics).
        :param zc: Overall composition including solid components.
        :return: Number of flash errors encountered (0 on success).
        """
        # Normalize compositions
        zc_sol = zc[self.nc_fl :]
        zc_sol_tot = np.sum(zc_sol)
        zc_norm = zc[: self.nc_fl] / (1.0 - zc_sol_tot)

        # Evaluate flash for normalized composition
        error_output = self.flash.evaluate(pressure, temperature, zc_norm)
        flash_results = self.flash.get_flash_results()
        nu = np.array(flash_results.nu)
        try:
            x = np.array(flash_results.X).reshape(self.np_fl, self.nc_fl)
        except ValueError as e:
            print(e.args[0], pressure, temperature, zc)
            error_output += 1
            # failed flash left X mis-shaped; keep going with NaN phase
            # compositions so the error is detectable downstream instead of
            # crashing on the undefined local
            x = np.full((self.np_fl, self.nc_fl), np.nan)

        # Re-normalize solids and append to nu, x
        NU = np.zeros(self.np_fl + self.np_sol)
        X = np.zeros((self.np_fl + self.np_sol, self.nc_fl + self.nc_sol))
        for j in range(self.np_fl):
            NU[j] = nu[j] * (1.0 - zc_sol_tot)
            X[j, : self.nc_fl] = x[j, :]

        for j in range(self.np_sol):
            NU[self.np_fl + j] = zc_sol[j]
            X[self.np_fl + j, self.nc_fl + j] = 1.0

        self.nu = NU
        self.X = X
        self.temperature = flash_results.temperature

        return error_output


class IonFlash(Flash):
    def __init__(
        self, flash_ev: Flash, nph: int, nc: int, ni: int, combined_ions: list = None
    ):
        super().__init__(nph, nc, ni)
        self.flash_ev = flash_ev
        self.combined_ions = combined_ions

    def evaluate(self, pressure, temperature, zc):
        # Uncombine ions into Na+ and Cl- mole fractions
        if self.combined_ions is not None:
            ion_weights = self.combined_ions / np.sum(self.combined_ions)
            zc = np.append(zc[:-1], [ion_weights[0] * zc[-1], ion_weights[1] * zc[-1]])
        nc_tot = len(zc)

        # Evaluates flash, then uses getter for nu and x - for compatibility with DARTS-flash
        self.flash_ev.evaluate(pressure, temperature, zc)
        flash_results = self.flash_ev.get_flash_results()
        self.nu = np.array(flash_results.nu)
        self.X = np.empty(
            (
                self.nph,
                self.nc + 1 if self.combined_ions is not None else self.nc + self.ni,
            )
        )
        self.temperature = flash_results.temperature

        for j in range(self.nph):
            Xj = flash_results.X[j * nc_tot : (j + 1) * nc_tot]

            if self.combined_ions is not None:
                # Normal components +
                self.X[j, : self.nc] = Xj[: self.nc]

                # Sum ions
                self.X[j, self.nc] = np.sum(ion_weights * Xj[self.nc :])
            else:
                self.X[j, :] = Xj

        return 0
