"""
The momentum toy of the fully implicit preset: one fluid in a vertical well whose
wellhead segment holds a pressure or is closed, and whose bottom segment is fed by
PI (p_res - p). The face momentum equations are solved by the engine's dfm_well, and an
outer Newton runs on the segment pressures with the condensed Jacobian of a column:
fully_implicit with its exact condensation (E) or its diagonal approximation (D),
implicit_local (IL) or semi_explicit (SE). The lagged terms are the toy's own: the
friction coefficient and the upwind momentum flux of the previous timestep.
"""

import numpy as np
import pytest

engines = pytest.importorskip("darts.engines")

from darts.engines import dfm_closures  # noqa: E402

G_ACC = 9.80665
F, C, A, U = 1, 2, 4, 8  # policy bits
LEVEL = dict(E=F | A | U, D=F | A | U, Ec=F | A, IL=F | C, SE=0)  # Ec: 'centred'
OUT_G, OUT_RHOM, OUT_NIT = 3, 4, 12


class Toy:
    """A well of n segments over L [m] of diameter d [m], full of a fluid of density
    rho(p) [kg/m3] (linear in p [Pa]) and viscosity mu [Pa s], which phase 0 holds; a
    feed of PI [kg/s/Pa] from p_res [Pa] into the bottom segment; the wellhead segment
    holds p_wh [Pa], or with p_wh = None is closed. The well starts at rest."""

    def __init__(self, rho, mu, n=41, L=2000.0, d=0.1, PI=1e-7, p_res=200e5):
        self.rho, self.mu, self.n, self.dz, self.d = rho, mu, n, L / n, d
        self.A, self.PI, self.p_res = np.pi * d * d / 4, PI, p_res
        self.drho = rho(1.0) - rho(0.0)
        self.fric = dict(
            kappa=2 / d, diam=d, rough_rel=1e-4, re_lo=2400.0, re_hi=4000.0
        )
        w = self.w = engines.dfm_well()
        w.dense = True
        w.allocate(n, 2, 1, 5, 0, 2, 4)  # one variable p [bar]; operators s, rho, p
        w.set_mobile_phases(0, 1)
        w.geom[0], w.geom[1], w.geom[2] = self.dz, G_ACC, 0.0
        w.set_params(area=self.A, v_eps=1e-4, s_eps=1e-4, **self.fric)
        w.policy = LEVEL["E"]
        w.commit_static()
        p = np.full(n, p_res)  # the static column on the feed
        for s in range(n - 2, -1, -1):
            for _ in range(50):
                p[s] = p[s + 1] - self.dz * G_ACC * 0.5 * (rho(p[s]) + rho(p[s + 1]))
        self.p0, self.G0, self.p_wh = p, np.zeros(n - 1), p[0]

    def face_rho(self, p):
        r = self.rho(p)
        return 0.5 * (r[:-1] + r[1:])

    def friction(self, G, rf):
        """Re, phi = f Re and dphi/dRe of the engine's friction law, and kappa mu/(d rho)."""
        Re = np.abs(G) * self.d / self.mu
        phi, dphi = dfm_closures.friction(Re, **self.fric)
        return Re, phi, dphi, 2 / self.d * self.mu / (self.d * rf)

    def momentum_flux(self, G, rf, dirs):
        """Tonkin's upwind M_f [Pa/m] at the directions dirs, without flux beyond the ends."""
        dl = G * G / rf
        up, dn = np.append(0.0, dl[:-1]), np.append(dl[1:], 0.0)
        return np.where(dirs > 0, dl - up, dn - dl) / self.dz

    def begin(self, pn, Gn, dt):
        """The lagged terms of a timestep of dt [s] from (pn, Gn)."""
        rf = self.face_rho(pn)
        _, phi, _, k = self.friction(Gn, rf)
        lag = self.w.lag
        lag[0], lag[1], lag[2] = 1.0, 0.0, 1 / (1 / dt + k * phi)  # C00, vD0, w0
        lag[3] = self.momentum_flux(Gn, rf, np.where(Gn > 0, 1, -1)) - Gn / dt  # S_m
        lag[4], lag[5] = Gn, self.mu  # G^n, mu_M^n
        self.w.commit_lag()
        self.rn, self.dt = self.rho(pn), dt

    def faces(self, p, column):
        """G [kg/m2/s] and dG/dp [1/(m s)] of the column at p, the flow signs committed."""
        w, n, K = self.w, self.n, self.n - 1
        X = (p / 1e5)[:, None]
        ov, od = np.zeros((n, 5)), np.zeros((n, 5, 1))
        ov[:, 0], ov[:, 2], ov[:, 4] = 1.0, self.rho(p), X[:, 0]
        od[:, 2, 0], od[:, 4, 0] = self.drho * 1e5, 1.0
        w.out[OUT_NIT] = -1.0  # written by a fully implicit solve that succeeds
        vel, der = w.evaluate(X, ov, od, self.dt / 86400, LEVEL[column])
        w.commit_iterate()
        assert np.all(np.isfinite(vel)) and np.all(np.isfinite(der))
        G, rf, f = np.array(w.out[OUT_G]), np.array(w.out[OUT_RHOM]), np.arange(K)
        if column == "D":
            return G, self.diagonal(p, G, np.asarray(w.fi_dir)[:K])
        dGdp = np.zeros((K, n))
        if LEVEL[column] & A:
            assert np.all(np.asarray(w.out[OUT_NIT]) > 0)
            dGdp[:] = np.reshape(w.fi[4 * K : 4 * K + n * K], (n, K)).T
        else:  # G = rho_f v of the single phase
            v, dv = vel[:K] / 86400, der[: 2 * K].reshape(K, 2) / 86400
            dGdp[f, f] = rf * dv[:, 0] + v * od[:-1, 2, 0] / 2
            dGdp[f, f + 1] = rf * dv[:, 1] + v * od[1:, 2, 0] / 2
        return G, dGdp / 1e5

    def diagonal(self, p, G, dirs):
        """D: dG_f/dp = -(dR_f/dp)/(dR_f/dG_f) on the two segments of face f, from the
        fully implicit face residual R_f at the directions dirs."""
        rf, drf, K = self.face_rho(p), self.drho / 2, self.n - 1
        Re, phi, dphi, k = self.friction(G, rf)
        s, q = np.where(dirs > 0, 1.0, -1.0), G * G / (rf * rf * self.dz)
        R_rf = (-k * phi * G / rf - s * q) - G_ACC  # through rho_f of the face itself
        R_G = (1 / self.dt + k * (phi + Re * dphi)) + s * 2 * G / (rf * self.dz)
        R_a = -1 / self.dz + (R_rf + np.where(s > 0, np.append(0.0, q[:-1]), 0.0)) * drf
        R_b = 1 / self.dz + (R_rf - np.where(s < 0, np.append(q[1:], 0.0), 0.0)) * drf
        dGdp, f = np.zeros((K, self.n)), np.arange(K)
        dGdp[f, f], dGdp[f, f + 1] = -R_a / R_G, -R_b / R_G
        return dGdp

    def residual(self, p, G):
        """The wellhead row (p_0 - p_wh, or the mass balance of a closed wellhead), then the
        mass balances [kg/s] with the feed at the bottom."""
        flux = self.A * (np.append(G, 0.0) - np.append(0.0, G))  # out below - in above
        R = (self.A * self.dz) * (self.rho(p) - self.rn) / self.dt + flux
        R[-1] -= self.PI * (self.p_res - p[-1])
        if self.p_wh is not None:
            R[0] = p[0] - self.p_wh
        return R

    def jacobian(self, dGdp):
        n = self.n
        J = np.diag(np.full(n, self.A * self.dz * self.drho / self.dt))
        J[-1, -1] += self.PI
        J += self.A * (np.eye(n, n - 1) - np.eye(n, n - 1, -1)) @ dGdp
        if self.p_wh is not None:
            J[0] = np.eye(1, n)[0]
        return J

    def newton(self, pn, Gn, dt, column="E", max_it=80):
        """The iterations of one timestep of dt [s] from (pn, Gn) to |dp| <= 1e-3 Pa (None
        without convergence in max_it), and the p, G it ends at."""
        self.begin(pn, Gn, dt)
        p = pn.copy()
        G, dGdp = self.faces(p, column)
        for it in range(1, max_it + 1):
            dp = np.linalg.solve(self.jacobian(dGdp), self.residual(p, G))
            p = p - dp
            G, dGdp = self.faces(p, column)
            if np.abs(dp).max() <= 1e-3:
                return it, p, G
        return None, p, G

    def march(self, steps, p=None, G=None):
        """p, G after timesteps of the sizes steps [s] under fully_implicit."""
        p, G = (self.p0, self.G0) if p is None else (p, G)
        for dt in steps:
            it, p, G = self.newton(p, G, dt)
            assert it is not None
        return p, G


def gas(**kw):
    """Ideal-gas methane at 350 K in a 2000 m well of 41 segments."""
    return Toy(lambda p: p * (0.016 / (8.314 * 350.0)), 1.5e-5, **kw)


def water(**kw):
    """Slightly compressible water in a 1000 m well of 21 segments on a large PI."""
    rho = lambda p: 1000.0 * (1.0 + 4.5e-10 * (p - 1e5))  # noqa: E731
    return Toy(rho, 1e-3, n=21, L=1000.0, PI=1e-2, p_res=110e5, **kw)


RAMP = (0.2, 0.5, 1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024)


def counts(toy, p, G, dts, columns):
    return {c: [toy.newton(p, G, dt, c)[0] or np.inf for dt in dts] for c in columns}


@pytest.mark.parametrize("drawdown, PI", [(10e5, 1e-7), (2e5, 1e-8)])
def test_drawdown_from_shut_in(drawdown, PI):
    """A wellhead drawdown of a shut-in gas well at timesteps of 1 to 100 s: the exact
    condensation needs at most one Newton iteration more than implicit_local per step,
    also with the 'centred' momentum flux, and the diagonal approximation more than the
    exact condensation."""
    toy = gas(PI=PI)
    toy.p_wh -= drawdown
    ni = counts(toy, toy.p0, toy.G0, (1.0, 10.0, 100.0), ("E", "Ec", "IL", "D"))
    print(f"drawdown {drawdown / 1e5:g} bar, PI {PI:g}: {ni}")
    for e, ec, il, d in zip(*ni.values(), strict=True):
        assert e <= il + 1 and ec <= il + 1 and d > e


def test_second_drawdown_of_a_flowing_well():
    """A further 10 bar drawdown of a flowing gas well, at timesteps of 1 to 1e4 s: the
    exact condensation needs at most one Newton iteration more than implicit_local."""
    toy = gas(PI=1e-6)
    toy.p_wh -= 10e5
    p, G = toy.march(RAMP)
    toy.p_wh -= 10e5
    ni = counts(toy, p, G, (1.0, 10.0, 100.0, 1e3, 1e4), ("E", "IL"))
    print(f"second drawdown: {ni}")
    assert all(e <= il + 1 for e, il in zip(ni["E"], ni["IL"], strict=True))


@pytest.mark.parametrize("PI, close", [(1e-6, False), (1e-7, False), (1e-6, True)])
def test_shut_in_with_the_safeguard(PI, close):
    """A flowing gas well shut in (the wellhead back at its static pressure) or closed,
    at timesteps of 100 to 1e4 s, where the friction at the current flow sends the outer
    Newton through zero flow: with the safeguard the exact condensation converges in at
    most 12 iterations and at most two more than implicit_local."""
    toy = gas(PI=PI)
    toy.p_wh -= 10e5
    p, G = toy.march(RAMP)
    toy.p_wh = None if close else toy.p0[0]
    ni = counts(toy, p, G, (100.0, 1e3, 1e4), ("E", "IL"))
    print(f"{'closed' if close else 'shut-in'}, PI {PI:g}: {ni}")
    for e, il in zip(ni["E"], ni["IL"], strict=True):
        assert e <= min(il + 2, 12)


def test_lagged_friction_rings_in_a_liquid_well():
    """A water well flowing on a large PI, after a further 0.5 bar wellhead drawdown at
    timesteps of 20 times the friction time: the lagged friction of semi_explicit makes
    G alternate around its new steady value, implicit_local and fully_implicit approach
    it monotonically."""
    toy = water()
    toy.p_wh -= 1.5e5
    p, G = toy.march((0.05, 0.1) + RAMP[:-2])
    toy.p_wh -= 0.5e5
    top = {}
    for column in ("SE", "IL", "E"):
        pc, Gc, top[column] = p, G, []
        for _ in range(10):
            _, pc, Gc = toy.newton(pc, Gc, 200.0, column)
            top[column].append(Gc[0])
        print(f"{column}: G_top {np.round(top[column], 1)}")
    dev = np.array(top["SE"]) - top["IL"][-1]
    assert np.all(dev[:-1] * dev[1:] < 0) and np.all(np.abs(dev[1:]) < np.abs(dev[:-1]))
    for column in ("IL", "E"):
        dev = np.array(top[column]) - top[column][-1]
        assert np.all(
            (dev * dev[0] >= 0) | (np.abs(dev) <= 1e-6 * abs(top[column][-1]))
        )


def test_two_face_direction_recheck():
    """Two faces with dt = rho = A dz = 1, a laminar friction of 0.1 G and no flux beyond
    the ends. The lagged momentum flux gives the predictor the directions (-, +), at which
    the face system has the root (10/11, 10/11), whose upward face 0 flows down. The
    re-check re-freezes face 0 downward and the solve ends at the root of the consistent
    directions (+, +)."""
    w = engines.dfm_well()
    w.dense = True
    w.allocate(3, 2, 1, 5, 0, 2, 4)
    w.set_mobile_phases(0, 1)
    w.geom[0], w.geom[1], w.geom[2] = 1.0, 0.0, 0.0
    mu = 0.1 * 0.1 / (16 * 20.0)  # kappa mu 16/(d rho) = 0.1
    w.set_params(area=1.0, kappa=20.0, diam=0.1, re_lo=1e300, re_hi=1e300, v_eps=1e-4)
    w.policy = LEVEL["E"]
    w.commit_static()
    Gn = np.array([1.0, 2.0])
    w.lag[0], w.lag[1], w.lag[2] = 1.0, 0.0, 1 / 1.1
    w.lag[3] = np.array([2.0, -0.5]) - Gn  # centred M^n of the fluxes (0, 1, 4, 0)
    w.lag[4], w.lag[5] = Gn, mu
    w.commit_lag()
    X = np.array([[0.0], [0.0], [1e-5]])  # bar: b = G^n/dt - dp/dz = (1, 1)
    ov, od = np.zeros((3, 5)), np.zeros((3, 5, 1))
    ov[:, 0], ov[:, 2], ov[:, 4], od[:, 4, 0] = 1.0, 1.0, X[:, 0], 1.0
    w.evaluate(X, ov, od, 1 / 86400)
    G0 = (np.sqrt(1.1**2 + 4) - 1.1) / 2  # G0^2 + 1.1 G0 = 1
    G1 = (np.sqrt(1.1**2 + 4 * (1 + G0 * G0)) - 1.1) / 2  # G1^2 - G0^2 + 1.1 G1 = 1
    assert np.allclose(w.out[OUT_G], [G0, G1], rtol=1e-10, atol=0)
    assert list(w.fi_dir[:2]) == [2, 1]
