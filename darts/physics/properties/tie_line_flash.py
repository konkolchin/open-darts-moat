"""Tie line through a composition without the bounds 0 < nu < 1: the negative flash."""

import math

import numpy as np

# a component other than the carrier and water with z_i <= Z_FACE lies on a face
Z_FACE = 1e-10
TOL = 1e-10  # tolerance of the fixed point on ln K
TOL_FLOOR = 1e-7  # a fixed point that stalls below this residual is accepted


def _rachford_rice(
    z, k, w0=None, pole0=None, tol=1e-15, max_iter=100, newton_exit=False
):
    """
    Root nu of sum_i z_i (K_i - 1) / (1 + nu (K_i - 1)) = 0 between the poles of the components present (z_i > 0).

    The sign of f(0) = sum_i z_i (K_i - 1) gives the side of nu = 0; the unknown is w = 1 + nu (K_p - 1) in (0, 1],
    the denominator of the pole on that side (K_p = K_max for nu < 0, K_min for nu > 0), in which every denominator
    d_i = (K_p - K_i + w (K_i - 1)) / (K_p - 1) is positive and free of cancellation. Newton in ln w, safeguarded by
    bisection; (w0, pole0) of the previous call start it. A Newton step that leaves the open bracket is replaced by
    bisection, also a converged step at a bracket end, after which the bisection runs until the bracket is below
    the tolerance; with ``newton_exit`` a Newton step below the tolerance ends the iteration before that test.

    :returns: (nu, x, y, w, pole), or None with fewer than two components present or without a window
        (no K_i above 1 or none below 1)
    """
    n = len(z)
    present = [i for i in range(n) if z[i] > 0.0]
    if len(present) < 2:
        return None
    kmax, kmin = max(k[i] for i in present), min(k[i] for i in present)
    if not (kmax > 1.0 > kmin) or not (math.isfinite(kmax) and kmin > 0.0):
        return None
    f0 = 0.0
    for i in present:
        f0 += z[i] * (k[i] - 1.0)
    x = [0.0] * n
    if f0 == 0.0:
        for i in present:
            x[i] = z[i]
        return 0.0, x, [k[i] * x[i] for i in range(n)], 1.0, -1
    if f0 < 0.0:
        pole = max(present, key=lambda i: k[i])
    else:
        pole = min(present, key=lambda i: k[i])
    kp = k[pole]
    kp1 = kp - 1.0
    zp = z[pole]
    others = [i for i in present if i != pole]
    a = {i: (kp - k[i]) / kp1 for i in others}
    b = {i: (k[i] - 1.0) / kp1 for i in others}
    rneg = 0.0
    r0 = 0.0
    for i in others:
        if b[i] < 0.0:
            rneg -= z[i] * b[i]
        r0 += z[i] * b[i] / a[i]
    w_lo = min(1.0, 0.5 * zp / rneg) if rneg > 0.0 else 1.0
    u_lo, u_hi = math.log(w_lo), 0.0
    if w0 is not None and pole0 == pole and w_lo < w0 < 1.0:
        u = math.log(w0)
    elif r0 < 0.0 and zp / (-r0) < 1.0:
        u = max(math.log(zp / (-r0)), u_lo)
    else:
        u = 0.5 * (u_lo + u_hi)
    for _ in range(max_iter):
        w = math.exp(u)
        g = zp / w
        dg = -g
        for i in others:
            d = a[i] + w * b[i]
            t = z[i] * b[i] / d
            g += t
            dg -= w * t * b[i] / d
        if g > 0.0:
            u_lo = u
        elif g < 0.0:
            u_hi = u
        else:
            break
        u_new = u - g / dg
        eps = tol * max(1.0, abs(u))
        if newton_exit and abs(u_new - u) <= eps:
            u = u_new
            break
        if not (u_lo < u_new < u_hi):
            u_new = 0.5 * (u_lo + u_hi)
        if abs(u_new - u) <= eps or u_hi - u_lo <= eps:
            u = u_new
            break
        u = u_new
    w = math.exp(u)
    nu = (w - 1.0) / kp1
    x[pole] = zp / w
    for i in others:
        x[i] = z[i] / (a[i] + w * b[i])
    y = [k[i] * x[i] for i in range(n)]
    return nu, x, y, w, pole


def _solve_small(J, rhs):
    """Gaussian elimination with partial pivoting; None for a singular matrix."""
    n = len(rhs)
    A = [list(J[i]) + [rhs[i]] for i in range(n)]
    for c in range(n):
        piv = max(range(c, n), key=lambda i, c=c: abs(A[i][c]))
        if A[piv][c] == 0.0:
            return None
        A[c], A[piv] = A[piv], A[c]
        for i in range(c + 1, n):
            f = A[i][c] / A[c][c]
            for j in range(c, n + 1):
                A[i][j] -= f * A[c][j]
    xs = [0.0] * n
    for i in range(n - 1, -1, -1):
        s = A[i][n] - sum(A[i][j] * xs[j] for j in range(i + 1, n))
        xs[i] = s / A[i][i]
    return xs


def _fixed_point(g, l0, idx, max_iter, switch=1e-4, h=1e-7, stall=12):
    """
    Solve lk = g(lk) on the entries idx of lk, g(lk) -> (g, aux) or None: successive substitution, switching to
    Newton on lk - g(lk) with a forward-difference Jacobian once the step is below `switch` or, after 6 iterations,
    shrinks by less than half. A Newton step that does not lower max|lk - g(lk)| is halved up to four times, else
    substitution resumes to the end. When the residual has not reached a new low for `stall` iterates and its lowest
    value is below TOL_FLOOR, that iterate is returned as converged. Every call of g counts as an iteration.

    :returns: (lk, g(lk), aux, flag) with flag 'ok', 'max_iter' or 'fail'
    """
    lk = list(l0)
    out = g(lk)
    if out is None:
        return lk, None, None, 'fail'
    gl, aux = out
    it = 1
    d = max(abs(gl[i] - lk[i]) for i in idx)
    d_prev = math.inf
    newton, use_newton = True, False
    best, stalled = (math.inf, lk, gl, aux), 0
    while True:
        if d < TOL:
            return lk, gl, aux, 'ok'
        if not math.isfinite(d):
            return lk, gl, aux, 'fail'
        if d < best[0]:
            best, stalled = (d, lk, gl, aux), 0
        else:
            stalled += 1
        if stalled >= stall and best[0] < TOL_FLOOR:
            return best[1], best[2], best[3], 'ok'
        if it >= max_iter:
            return lk, gl, aux, 'max_iter'
        if newton and not use_newton and (d < switch or (it >= 6 and d > 0.5 * d_prev)):
            use_newton = True
        if use_newton:
            n = len(idx)
            F = [lk[i] - gl[i] for i in idx]
            J = [[0.0] * n for _ in range(n)]
            ok = True
            for bcol, j in enumerate(idx):
                lp = list(lk)
                lp[j] += h
                op = g(lp)
                it += 1
                if op is None:
                    ok = False
                    break
                for arow, i in enumerate(idx):
                    dgi = (op[0][i] - gl[i]) / h
                    J[arow][bcol] = (1.0 if arow == bcol else 0.0) - dgi
            delta = _solve_small(J, [-f for f in F]) if ok else None
            accepted = False
            if delta is not None:
                lam = 1.0
                for _ in range(5):
                    lt = list(lk)
                    for arow, i in enumerate(idx):
                        lt[i] += lam * delta[arow]
                    ot = g(lt)
                    it += 1
                    if ot is not None:
                        dt = max(abs(ot[0][i] - lt[i]) for i in idx)
                        if dt < d:
                            lk, (gl, aux) = lt, ot
                            d_prev, d = d, dt
                            accepted = True
                            break
                    lam *= 0.5
            if accepted:
                continue
            newton, use_newton = False, False
        lk = list(gl)
        out = g(lk)
        it += 1
        if out is None:
            return lk, None, None, 'fail'
        gl, aux = out
        d_prev, d = d, max(abs(gl[i] - lk[i]) for i in idx)


def _as_z(z, n, tol=1e-12):
    """Composition as a list of floats: entries >= -tol (clipped at 0), divided by their sum, which must be within
    about 10 tol of 1; None otherwise."""
    try:
        v = [float(a) for a in z]
    except (TypeError, ValueError):
        return None
    if len(v) != n or not all(math.isfinite(a) for a in v) or min(v) < -tol:
        return None
    v = [a if a > 0.0 else 0.0 for a in v]
    s = sum(v)
    if abs(s - 1.0) > tol * 10.0 + 1e-10:
        return None
    return [a / s for a in v]


def _norm(v):
    v = np.maximum(np.asarray(v, dtype=float), 0.0)
    return v / v.sum()


class TieLineFlash:
    """
    Tie line through a composition z at pressure p and temperature T without the bounds 0 < nu < 1 on its gas
    fraction nu: the negative flash (Whitson and Michelsen 1989). The split z = (1 - nu) x + nu y, with brine x and
    gas y of equal fugacities of every component present in z (z_i > 0; the others are absent from x and y), is
    solved by successive substitution on ln K, K_i = y_i / x_i, switching to Newton; for given K, nu is the root of
    Rachford-Rice in the whole window 1 / (1 - K_max) < nu < 1 / (1 - K_min) between the poles of the components
    present. nu < 0: z lies on the extension of the tie line beyond its brine end; nu > 1: beyond its gas end. On a
    face, where components other than the carrier and water have z_i <= Z_FACE, the tie line of the sub-system
    without them is taken if it lies on the brine side (nu <= 0) inside their poles (1 + nu (K_i - 1) > 0 with K_i
    at infinite dilution), the limit of the tie line of z as these z_i go to 0. The iteration starts from the K of a
    brine and a gas rich in the carrier; there is no search for other roots.

    The fugacity coefficients and densities come from EoS objects of a darts-flash Mixture used only here: a
    darts-flash PT flash leaves the EoS objects of its Mixture with the temperature parameters of that flash, so the
    Mixture that a property container flashes must not be passed. The density evaluators evaluate at the given
    composition, so evaluators that read a flash result are refused.

    Units: pressure [bar], temperature [K], mole fractions in the order of ``components``, densities [kg/m3].
    ``split`` and ``carrier_line`` return None where the iteration does not converge, ``split`` also where it ends
    at the trivial solution K = 1 or outside the composition simplex, or where z is not a composition.
    """

    def __init__(
        self,
        components,
        Mw,
        eos_gas,
        eos_brine,
        density_gas,
        density_brine,
        carrier='CO2',
        water='H2O',
        fast_rachford_rice=False,
    ):
        """
        :param components: component names, the order of every composition
        :param Mw: molar masses [g/mol]
        :param eos_gas: darts-flash EoS of the gas, e.g. ``mixture.eos['VL']``
        :param eos_brine: darts-flash EoS of the brine, e.g. ``mixture.eos['Aq']``
        :param density_gas: gas mass density, ``evaluate(p, T, y)``, e.g. ``EoSDensity(eos=eos_gas)``
        :param density_brine: brine mass density, ``evaluate(p, T, x)``, e.g. ``Garcia2001(components)``
        :param carrier: the main gas component (``carrier_line``, start of the iteration)
        :param water: the water component
        :param fast_rachford_rice: the Rachford-Rice solves of ``split`` end at the first Newton step below their
            tolerance instead of bisecting the bracket of a converged step down to it: faster, with results that
            differ at round-off
        """
        evs = (density_gas, density_brine)
        if any(getattr(ev, 'flash_ev', None) is not None for ev in evs):
            raise ValueError('a density from a flash result: use EoSDensity(eos=...)')
        self.components = list(components)
        self.n = len(self.components)
        self.Mw = np.asarray(Mw, dtype=float)
        self.eos_gas, self.eos_brine = eos_gas, eos_brine
        self.density_gas, self.density_brine = density_gas, density_brine
        self.W = self.components.index(water)
        self.C = self.components.index(carrier)
        self.others = [i for i in range(self.n) if i not in (self.W, self.C)]
        self.fast_rachford_rice = fast_rachford_rice

    def split(self, p, T, z):
        """
        Tie line through z: the face rule on a face, else the negative flash of z.

        :returns: (nu, x, y), or None
        """
        try:
            zz = _as_z(z, self.n)
            if zz is None:
                return None
            zv = np.array(zz)
            face = [i for i in self.others if zv[i] <= Z_FACE]
            s = self._face_root(p, T, zv, face) if face else None
            if s is None:
                s = self._tie_line_through(p, T, zv)
        except (ArithmeticError, ValueError):
            return None
        return None if s is None else s[:3]

    def carrier_line(self, p, T):
        """
        Tie line of the carrier-water binary, the other components absent; nu is that of the composition
        (e_water + e_carrier) / 2 on it.

        :returns: (nu, x, y), or None
        """
        p, T = float(p), float(T)
        n, w = self.n, self.W
        s = np.array([float(i == self.C) for i in range(n)])  # dry gas: the carrier
        idx = [i for i in range(n) if i != w]
        gas, brine = self.eos_gas, self.eos_brine

        # the tie line of K whose gas has the dry composition s: sum_i y_i / K_i = 1
        def g(lk):
            k = [math.exp(v) for v in lk]
            a = 0.0
            for i in idx:
                a += s[i] / k[i]
            inv_kw = 1.0 / k[w]
            if not (a < 1.0 < inv_kw):
                return None
            yw = (1.0 - a) / (inv_kw - a)
            y = [(1.0 - yw) * s[i] if i != w else yw for i in range(n)]
            x = [y[i] / k[i] for i in range(n)]
            lv = gas.lnphi(p, T, y)
            la = brine.lnphi(p, T, x)
            return [la[i] - lv[i] for i in range(n)], (x, y)

        try:
            for max_iter in (200, 2000):  # the retry starts again from the default K
                l0 = [math.log(v) for v in self._default_k(p, T, s)]
                aux, flag = _fixed_point(g, l0, list(range(n)), max_iter)[2:]
                if flag == 'ok':
                    x, y = np.array(aux[0]), np.array(aux[1])
                    return (0.5 - x[self.C]) / (y[self.C] - x[self.C]), x, y
        except (ArithmeticError, ValueError):
            pass
        return None

    def densities(self, p, T, x, y):
        """
        :returns: (rho_gas, rho_brine) [kg/m3] of the gas y and the brine x, each clipped at 0 and normalised
        """
        p, T = float(p), float(T)
        return (
            float(self.density_gas.evaluate(p, T, _norm(y))),
            float(self.density_brine.evaluate(p, T, _norm(x))),
        )

    def signed_saturations(self, p, T, nu, x, y):
        """
        Saturations of the split z = (1 - nu) x + nu y, s_gas = (nu / xi_g) / (nu / xi_g + (1 - nu) / xi_w) with the
        molar densities xi of the gas y and the brine x: negative for the gas where nu < 0, for the brine where nu > 1.

        :returns: (s_gas, s_brine)
        """
        rho_g, rho_w = self.densities(p, T, x, y)
        vg = nu / (rho_g / float(np.dot(self.Mw, y)))
        vw = (1.0 - nu) / (rho_w / float(np.dot(self.Mw, x)))
        v = vg + vw  # 0 at the pole nu = -xi_g / (xi_w - xi_g)
        return (vg / v, vw / v) if v else (math.nan, math.nan)

    def _default_k(self, p, T, dry=None):
        """K from the fugacity coefficients of a brine of 0.98 water and a gas of 0.003 water, the rest of either of
        the dry composition ``dry`` (default: 0.9 carrier and 0.1 shared by the other components)."""
        n, w = self.n, self.W
        if dry is None:
            dry = np.zeros(n)
            others = [i for i in range(n) if i != w]
            for i in others:
                dry[i] = 0.9 if i == self.C else 0.1 / (len(others) - 1)
        dry = np.asarray(dry, dtype=float).copy()
        dry[w] = 0.0
        dry = dry / dry.sum()
        x0 = 0.02 * dry
        x0[w] = 0.98
        y0 = 0.997 * dry
        y0[w] = 0.003
        la = self.eos_brine.lnphi(p, T, [float(v) for v in x0])
        lv = self.eos_gas.lnphi(p, T, [float(v) for v in y0])
        return np.exp(np.array(la) - np.array(lv))

    def _tie_line_through(self, p, T, z):
        """(nu, x, y, K) of the negative flash of z from the default K, with K_i of an absent component at infinite
        dilution; None if it does not converge."""
        p, T = float(p), float(T)
        n = self.n
        zz = _as_z(z, n)
        if zz is None:
            return None
        present = [i for i in range(n) if zz[i] > 0.0]
        if len(present) < 2:
            return None
        k0 = self._default_k(p, T)
        state = {'w': None, 'pole': None}  # Rachford-Rice of the previous call
        gas, brine = self.eos_gas, self.eos_brine

        def g(lk):
            k = [math.exp(v) for v in lk]
            out = _rachford_rice(
                zz, k, state['w'], state['pole'], newton_exit=self.fast_rachford_rice
            )
            if out is None:
                return None
            nu, x, y, state['w'], state['pole'] = out
            lv = gas.lnphi(p, T, y)
            la = brine.lnphi(p, T, x)
            return [la[i] - lv[i] for i in range(n)], (nu, x, y)

        lk, gl, aux, flag = _fixed_point(g, [math.log(v) for v in k0], present, 200)
        if flag != 'ok' or max(abs(lk[i]) for i in present) < 1e-3:  # or K = 1
            return None
        nu, x, y = aux
        K = np.array([math.exp(lk[i] if i in present else gl[i]) for i in range(n)])
        x, y = np.array(x), np.array(y)
        if not (
            np.all(np.isfinite(x))
            and np.all(np.isfinite(y))
            and x.min() >= 0.0
            and y.min() >= 0.0
            and abs(x.sum() - 1.0) < 1e-9
            and abs(y.sum() - 1.0) < 1e-9
        ):
            return None
        return float(nu), x / x.sum(), y / y.sum(), K

    def _face_root(self, p, T, z, face):
        """Tie line of the sub-system without the face components if it lies on the brine side (nu <= 0) inside
        their poles; None otherwise."""
        zs = z.copy()
        zs[face] = 0.0
        zs = zs / zs.sum()
        sub = self._tie_line_through(p, T, zs)
        if sub is None or sub[0] > 0.0:
            return None
        nu, K = sub[0], sub[3]
        return sub if all(1.0 + nu * (K[i] - 1.0) > 0.0 for i in face) else None
