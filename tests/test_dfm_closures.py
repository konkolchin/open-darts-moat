"""
The C++ wall-friction law and drift-flux closures of the implicit momentum presets of
DFM wells (``darts.engines.dfm_closures``) against the Python friction and closures of
:class:`~darts.pipes.pipe.Pipe`, which every preset keeps for its lagged terms, and
against finite differences. phi = f Re is the Fanning factor times the Reynolds number;
the closures give C0* and v_d* in dual numbers over the face state q = (G, s_G, s_L,
rho_G, rho_L), with the saturations normalised to s_G + s_L = 1.
"""

import math
import types

import numpy as np
import pytest
from scipy.optimize import brentq

engines = pytest.importorskip("darts.engines")

from darts.engines import dfm_closures  # noqa: E402
from darts.pipes._velocity import _colebrook_fanning  # noqa: E402
from darts.pipes.define_pipe_geometry import PipeGeometry  # noqa: E402
from darts.pipes.pipe import Pipe  # noqa: E402

STEP = dict(
    re_lo=2400.0, re_hi=2400.0
)  # Python's law: laminar below 2400, turbulent from it
BLEND = dict(re_lo=2400.0, re_hi=4000.0)  # the implicit presets' law
RR = (0.0, 1e-6, 1e-5, 1e-4, 2.5e-4, 1e-3, 1e-2, 5e-2)
MODELS = {"colebrook_white": 0, "wang_2014": 1}


def python_fanning(Re, rr, model, cls=Pipe):
    """cls.calc_Fanning_friction_factor at faces with rho = mu = d = 1, so that its
    Reynolds numbers are Re bit for bit."""
    one, zero = np.ones(len(Re)), np.zeros(len(Re))
    helpers = ("calc_Reynolds_number", "wang_darcy_friction_factor", "colebrook")
    stub = types.SimpleNamespace(
        geometry=types.SimpleNamespace(
            num_interfaces=len(Re), pipe_ID=1.0, wall_roughness=rr
        ),
        iter_phases_props0=(None, None, one, zero, None, None, None, None),
        iter_phases_props0_face=(None, None, one, zero, None, None, one, one),
        velocities0=[None, Re, None, None],
        rhoM0_face=one,
        friction_model=model,
        **{name: getattr(cls, name) for name in helpers},
    )
    return cls.calc_Fanning_friction_factor(stub)


def colebrook_root(Re, rr):
    """u = f^-1/2 of the Colebrook-White Fanning factor by brentq."""
    return brentq(
        lambda u: u + 4.0 * math.log10(rr / 3.7065 + 1.2613 * u / Re),
        1e-3,
        1e3,
        xtol=1e-15,
        rtol=1e-15,
    )


@pytest.mark.filterwarnings("ignore:The iteration is not making good progress")
@pytest.mark.parametrize("model", MODELS)
@pytest.mark.parametrize("rr", RR)
def test_friction_law(model, rr):
    """phi of Python's law (the step at 2400) to 1e-12 on every face with Re > 0. Where
    Python solves Colebrook by fsolve (f < 0.0025) the reference is the converged root,
    since fsolve stalls on smooth pipes at high Re. At Re = 0, and for Colebrook at
    Re = 2400, Python's f is 0: the C++ law is laminar there (no friction at G = 0) and
    turbulent from 2400 on."""
    rng = np.random.default_rng(1)
    turbulent = 10 ** rng.uniform(np.log10(2401.0), 9.0, 400)
    Re = np.concatenate(
        ([0.0, 1e-300, 1.0, 2399.0, 2400.0], np.geomspace(2401.0, 1e9, 400), turbulent)
    )
    phi, dphi = dfm_closures.friction(
        Re, rough_rel=rr, friction_model=MODELS[model], **STEP
    )
    py = python_fanning(Re, rr, model) * Re
    if model == "colebrook_white":
        fsolve = Re > 2400.0
        fsolve[fsolve] = _colebrook_fanning(Re[fsolve], rr) < 0.0025
        py[fsolve] = [R / colebrook_root(R, rr) ** 2 for R in Re[fsolve]]
    cmp = (Re > 0.0) & ((Re != 2400.0) | (model == "wang_2014"))
    assert np.all(np.abs(phi[cmp] - py[cmp]) <= 1e-12 * py[cmp])
    assert phi[0] == 16.0 and dphi[0] == 0.0 and np.all(np.isfinite(dphi))


def test_colebrook_override_gives_every_turbulent_factor():
    """A subclass's colebrook gives the factor of every turbulent face, also where the
    compiled Colebrook-White solution would (f >= 0.0025)."""

    class FixedPipe(Pipe):
        @staticmethod
        def colebrook(f, Re, relative_roughness):
            return f[0] - 0.02

    f = python_fanning(np.array([1e4, 1e5, 1e7]), 2.5e-4, "colebrook_white", FixedPipe)
    assert np.all(np.abs(f - 0.02) <= 1e-12 * 0.02)


@pytest.mark.parametrize("rr", RR)
def test_colebrook_root(rr):
    """The root of Pipe.colebrook from any start; starts far from it finish by
    bisection."""
    Re = np.geomspace(2401.0, 1e9, 60)
    ref = np.array([colebrook_root(R, rr) for R in Re])
    for u0 in (1 / math.sqrt(0.005), 1e-300, 1e-3, 1.0, 50.0, 1e3, 1e12):
        u = dfm_closures.colebrook_u(Re, rr, u0)
        assert np.all(np.abs(u - ref) <= 2e-13 * ref), u0
        residual = [Pipe.colebrook([x**-2], R, rr) for R, x in zip(Re, u, strict=True)]
        assert np.all(np.abs(residual) <= 1e-12 * u), u0


@pytest.mark.parametrize("model", (0, 1))
@pytest.mark.parametrize("rr", (0.0, 1e-4, 1e-2))
def test_friction_slope(model, rr):
    """dphi/dRe against central differences on every branch, also inside the blend: to
    1e-7 of max(|dphi/dRe|, phi/Re)."""
    Re = np.array([1.0, 2000.0, 2500.0, 3000.0, 3500.0, 3900.0, 4100.0])
    Re = np.concatenate((Re, np.geomspace(1e4, 1e9, 6)))
    P = dict(rough_rel=rr, friction_model=model, **BLEND)
    phi, dphi = dfm_closures.friction(Re, **P)
    h = 1e-5 * Re
    up, down = dfm_closures.friction(Re + h, **P), dfm_closures.friction(Re - h, **P)
    fd = (up[0] - down[0]) / (2 * h)
    assert np.all(np.abs(fd - dphi) <= 1e-7 * np.maximum(np.abs(dphi), phi / Re))


@pytest.mark.parametrize("model", (0, 1))
@pytest.mark.parametrize("rr", (0.0, 1e-4, 2.5e-4, 1e-2))
def test_blend(model, rr):
    """The blend joins 16 at re_lo and the turbulent law at re_hi with continuous phi and
    dphi/dRe, increases, and keeps the friction slope phi + Re dphi/dRe of the face
    residual positive; re_lo == re_hi is a step, without a division by zero."""
    P = dict(rough_rel=rr, friction_model=model)

    def blend(Re):
        return dfm_closures.friction(np.asarray(Re, float), **P, **BLEND)

    (phi, dphi), turbulent = (
        blend([2400.0, 4000.0]),
        dfm_closures.friction(np.array([4000.0]), **P, **STEP),
    )
    assert phi[0] == 16.0 and dphi[0] == 0.0
    assert phi[1] == turbulent[0][0] and dphi[1] == turbulent[1][0]
    for R in (2400.0, 4000.0):
        for d in (1e-3, 1e-5, 1e-7):
            phi, dphi = blend([R * (1 - d), R * (1 + d)])
            scale = phi.max() / R
            assert abs(phi[1] - phi[0]) <= 4 * d * R * max(np.abs(dphi).max(), scale)
            assert abs(dphi[1] - dphi[0]) <= 1e3 * d * scale
    Re = np.linspace(2400.0, 4000.0, 3201)
    phi, dphi = blend(Re)
    assert np.all(phi + Re * dphi > 0.0) and np.all(np.diff(phi) > 0.0)
    step = dfm_closures.friction(
        np.array([np.nextafter(2400.0, 0), 2400.0]), **P, **STEP
    )
    assert step[0][0] == 16.0 and np.isfinite(step[0][1]) and step[0][1] > 16.0


@pytest.mark.parametrize("model", (0, 1))
@pytest.mark.parametrize("rr", RR)
def test_friction_exponent(model, rr):
    """alpha = 1 + Re phi'/phi, with friction ~ |G|^alpha: 1 on the laminar branch, from
    about 1.7 to 2 (fully rough) on the turbulent laws, and at least 1 inside the blend,
    where it exceeds 2, so the alpha <= 2 stability bounds of the lagged friction do not
    hold there."""
    Re = np.array([0.0, 1.0, 2000.0])
    phi, dphi = dfm_closures.friction(Re, **BLEND)
    assert np.all(1.0 + Re * dphi / phi == 1.0)
    P = dict(rough_rel=rr, friction_model=model)
    Re = np.geomspace(2400.0, 1e9, 400)
    phi, dphi = dfm_closures.friction(Re, **P, **STEP)
    alpha = 1.0 + Re * dphi / phi
    assert np.all(alpha >= (1.68, 1.66)[model]) and np.all(alpha <= 2.0 + 1e-12)
    Re = np.linspace(2400.0, 4000.0, 1601)
    phi, dphi = dfm_closures.friction(Re, **P, **BLEND)
    alpha = 1.0 + Re * dphi / phi
    assert np.all(alpha >= 1.0) and alpha.max() > 3.0


RAW = dict(clip_eps=0.0, v_eps=0.0, s_eps=0.0)  # the closures of Python
PROD = dict(clip_eps=1e-4, v_eps=1e-4, s_eps=1e-4)  # the smoothing of Pipe.bind_engine
CLOSURES = [
    ("shi_t2well", dict(Cmax=1.0)),
    ("shi_t2well", dict(Cmax=1.2)),
    ("shi_t2well", dict(Cmax=1.45, Fv=0.8)),
    ("tang_2019", dict(tang_parameter_set="olgas")),
    ("tang_2019", dict(tang_parameter_set="tuffp")),
]


def closure_pipe(model, theta, **kw):
    """A Pipe of a drift-flux closure with an interface at each inclination theta [rad
    from the vertical], on a physics stub whose IFT returns its third argument, so the
    sigma of a face travels as its xG_mass0_face; with the constants and the GEO_INCL row
    of the closure that Pipe.bind_engine writes."""
    geom = PipeGeometry("W", np.full(len(theta) + 1, 10.0), 0.1, 0.0, 2.5e-5)
    geom.inclination_angle_radian = np.asarray(theta, float)
    ift = types.SimpleNamespace(evaluate=lambda rg, rl, xg, xl: float(xg))
    pc = types.SimpleNamespace(np_fl=2, temperature=300.0, IFT_ev=ift)
    physics = types.SimpleNamespace(
        phases=["G", "L"],
        property_containers=[pc],
        vars=["pressure", "z"],
        thermal=False,
        n_vars=2,
    )
    legacy = dict(prop_eval_method="direct", backend="legacy")
    pipe = Pipe("W", geom, physics, None, None, drift_flux_model=model, **legacy, **kw)
    incl = pipe.m if model == "shi_t2well" else getattr(pipe, "tang_theta", np.nan)
    return pipe, dict(diam=0.1, **pipe._closure_params()), np.asarray(incl, float)


def python_closures(pipe, Q, sig, mul):
    """C00 and vD0 of Pipe.update_profile_parameter and update_drift_velocity at the
    faces Q (columns G, sG, sL, rhoG, rhoL, rhoM) of the previous timestep."""
    G, sg, sl, rg, rl, rm = Q.T
    z = np.zeros(len(Q))
    pipe.iter_phases_props0_face = [sig, z, sg, sl, rg, rl, z, mul]
    pipe.velocities0, pipe.rhoM0_face = np.array([G, G / rm, z, z]), rm
    with np.errstate(divide="ignore", invalid="ignore"):
        pipe.update_profile_parameter()
        pipe.update_drift_velocity()
    return pipe.C00, pipe.vD0


def two_phase_faces(model, n, seed):
    """Two-phase faces: G in [-500, 500] kg/m2/s, s_G in [0.01, 0.99], rho_G in [1, 600]
    and rho_L in [600, 1100] kg/m3 with rho_L - rho_G >= 10, mu_L in [1e-4, 1e-2] Pa s,
    sigma in [1e-4, 0.08] N/m and theta in [0, pi]; for shi_t2well, whose m(theta) needs
    cos(theta) >= 0, G in [-4000, 4000], sigma from 0.01 and theta up to pi/2."""
    r, shi = np.random.default_rng(seed), model == "shi_t2well"
    sg, rl = r.uniform(0.01, 0.99, n), r.uniform(600, 1100, n)
    rg = np.minimum(r.uniform(1, 600, n), rl - 10)
    G = r.uniform(-1, 1, n) * (4000 if shi else 500)
    Q = np.column_stack([G, sg, 1 - sg, rg, rl, sg * rg + (1 - sg) * rl])
    sig = 10 ** r.uniform(-2 if shi else -4, math.log10(0.08), n)
    return (
        Q,
        sig,
        10 ** r.uniform(-4, -2, n),
        r.uniform(0, np.pi / (2 if shi else 1), n),
    )


def assert_close(c, p):
    assert np.all(np.isfinite(c)) and np.all(np.abs(c - p) <= 1e-12 * np.abs(p) + 1e-14)


@pytest.mark.parametrize("model, kw", CLOSURES, ids=str)
def test_closures_match_python(model, kw):
    """Without smoothing, C0* and v_d* of the Python closures at 2000 two-phase faces, to
    1e-12 with a 1e-14 floor where they vanish; libm and numpy may differ in the last
    bit."""
    Q, sig, mul, theta = two_phase_faces(model, 2000, 11)
    pipe, params, incl = closure_pipe(model, theta, **kw)
    C0, vd = dfm_closures.closure(Q, sig, mul, incl, **params, **RAW)[:2]
    C00, vD0 = python_closures(pipe, Q, sig, mul)
    assert_close(C0, C00)
    assert_close(vd, vD0)


def test_closures_of_recorded_faces(dfm_model, monkeypatch):
    """shi_t2well at the two-phase faces of the first minute of the vertical model, as
    its pipe evaluates them in every attempt, against the pipe's C00 and vD0."""
    faces = []
    update = Pipe.update_drift_velocity

    def recorded(self):
        update(self)
        f = self.iter_phases_props0_face
        two = (f[2] > 0) & (f[3] > 0)
        Q = np.column_stack([self.velocities0[0] * np.ones(len(two)), *f[2:6]])
        Q = np.column_stack([Q, self.rhoM0_face])[two]
        if two.any():
            faces.append((Q, self.IFT_face_filtered, f[7][two], self.m[two]))
            faces[-1] += (self.C00[two], self.vD0[two])

    monkeypatch.setattr(Pipe, "update_drift_velocity", recorded)
    m = dfm_model(days=60 / 86400)
    Q, sig, mul, incl, C00, vD0 = (np.concatenate(a) for a in zip(*faces, strict=True))
    params = dict(diam=0.1, **m.wells["I1"]._closure_params())
    C0, vd = dfm_closures.closure(Q, sig, mul, incl, **params, **RAW)[:2]
    assert len(Q) > 50
    assert_close(C0, C00)
    assert_close(vd, vD0)


@pytest.mark.parametrize("eps", [RAW, PROD], ids=["raw", "smoothed"])
@pytest.mark.parametrize("model", ["shi_t2well", "tang_2019"])
def test_gas_free_limits(model, eps):
    """A face without gas (s_G = 0, rho_G = 0) takes the limits of the terms in
    sqrt(rho_G) with zero partials: Shi's C0* = Cmax and Tang's C0* = 1, with finite
    partials, and v_d* equals Python's at s_G = 1e-300, its smallest two-phase face."""
    r = np.random.default_rng(13)
    n, rl = 500, r.uniform(600, 1100, 500)
    G, sig, mul = (
        r.uniform(-500, 500, n),
        r.uniform(1e-3, 0.08, n),
        10 ** r.uniform(-4, -2, n),
    )
    Q = np.column_stack([G, np.zeros(n), np.ones(n), np.zeros(n), rl, rl])
    pipe, params, incl = closure_pipe(model, r.uniform(0, np.pi / 2, n))
    C0, vd, dC0, dvd = dfm_closures.closure(Q, sig, mul, incl, **params, **eps)
    assert np.all(C0 == params["c"][0] if model == "shi_t2well" else C0 == 1.0)
    assert not np.any(dC0) and np.all(np.isfinite(dvd))
    if eps is RAW:
        Q[:, 1] = 1e-300
        assert_close(vd, python_closures(pipe, Q, sig, mul)[1])


def ridders(f, x, h, ntab=18, con=1.4, side=0):
    """df/dx of the vectorised f at every x by Ridders' extrapolation of central
    differences from the steps h (Numerical Recipes dfridr), or of one-sided ones toward
    side (+1, -1) at a bound, keeping the entry with the smallest error estimate of the
    whole tableau."""

    def diff(h):
        if side:
            return (f(x + side * h) - f(x)) / (side * h)
        return (f(x + h) - f(x - h)) / (2 * h)

    p = 1 if side else 2
    prev = [diff(h)]
    best, err = prev[0], np.full(np.shape(prev[0]), np.inf)
    for _ in range(1, ntab):
        h = h / con
        cur, fac = [diff(h)], con**p
        for j in range(1, len(prev) + 1):
            cur.append((cur[j - 1] * fac - prev[j - 1]) / (fac - 1))
            fac *= con**p
            e = np.maximum(np.abs(cur[j] - cur[j - 1]), np.abs(cur[j] - prev[j - 1]))
            best, err = np.where(e <= err, cur[j], best), np.minimum(e, err)
        prev = cur
    return best


def assert_closure_partials(Q, sig, mul, incl, params):
    """The dual partials of C0* and v_d* over q against Ridders differences: to 1e-7 of
    max(|partial|, 1e-3 of its natural size (|f| + 1 for C0*, + 0.1 m/s for v_d*)/scale
    of the coordinate), whose remainders cancel below the reach of differences."""
    out = dfm_closures.closure(Q, sig, mul, incl, **params)
    scale = np.column_stack(
        [
            np.maximum(np.abs(Q[:, 0]), 10),
            np.ones((len(Q), 2)),
            np.maximum(Q[:, 3], 0.1 * Q[:, 4]),
            Q[:, 4],
        ]
    )
    for j in range(5):

        def f(xj, j=j):
            Qp = Q.copy()
            Qp[:, j] = xj
            Qp[:, 5] = Qp[:, 1] * Qp[:, 3] + Qp[:, 2] * Qp[:, 4]
            return np.stack(dfm_closures.closure(Qp, sig, mul, incl, **params)[:2])

        fd = ridders(f, Q[:, j], 1e-3 * scale[:, j])
        for k, typ in ((0, 1.0), (1, 0.1)):
            dual, nat = out[2 + k][:, j], (np.abs(out[k]) + typ) / scale[:, j]
            assert np.all(
                np.abs(dual - fd[k]) <= 1e-7 * np.maximum(np.abs(dual), 1e-3 * nat)
            ), (j, k)


@pytest.mark.parametrize("eps", [RAW, PROD], ids=["raw", "smoothed"])
@pytest.mark.parametrize("model", ["shi_t2well", "tang_2019"])
def test_closure_partials(model, eps):
    """The dual partials of C0* and v_d* at 400 two-phase faces against differences."""
    Q, sig, mul, theta = two_phase_faces(model, 400, 21)
    _, params, incl = closure_pipe(model, theta)
    assert_closure_partials(Q, sig, mul, incl, params | eps)


@pytest.mark.parametrize("eps", [RAW, PROD], ids=["raw", "smoothed"])
def test_closure_partials_near_flooding_and_the_K_blend(eps):
    """shi_t2well's partials against differences where its branches meet: s_G just above
    B, where eta leaves 0; G about the flux at which the flooding fraction reaches s_G;
    and s_G about the ends a1 and a2 of the K blend."""
    pipe, params, _ = closure_pipe("shi_t2well", [0.0])
    c, (rg, rl, sig, d) = params["c"], (100.0, 1000.0, 0.05, 0.1)
    NB = d * d * (9.80665 * (rl - rg) / sig)
    Ku = math.sqrt(c[5] / math.sqrt(NB) * (math.sqrt(1 + NB / (c[5] ** 2 * c[6])) - 1))
    v_sgf = Ku * math.sqrt(rl / rg) * (9.80665 * sig * (rl - rg) / rl**2) ** 0.25
    faces = [(300.0, c[1] + e) for e in (1e-5, 2e-4, 1e-3, 5e-3, 2e-2)]
    sg = 0.7  # above B: C0* follows the flooding fraction beyond s_G
    faces += [
        ((sg * rg + (1 - sg) * rl) * v_sgf / c[4] * (1 + e), sg)
        for e in (-1e-2, -1e-3, 1e-3, 1e-2)
    ]
    faces += [(300.0, a + e) for a in (c[2], c[3]) for e in (-1e-2, -1e-3, 1e-3, 1e-2)]
    G, s_g = np.array(faces).T
    Q = np.column_stack([G, s_g, 1 - s_g, np.full(len(G), rg), np.full(len(G), rl)])
    Q = np.column_stack([Q, s_g * rg + (1 - s_g) * rl])
    n = len(Q)
    incl = np.full(n, pipe.m[0])
    assert_closure_partials(Q, np.full(n, sig), np.full(n, 1e-3), incl, params | eps)


@pytest.mark.parametrize("model, kw", [CLOSURES[1], CLOSURES[4]], ids=str)
def test_K_blend_is_continuously_differentiable(model, kw):
    """K blends from 1.53 at s_G = a1 to C0 Ku at a2 by a cosine: v_d* and its partials
    are continuous at both ends, along s_L = 1 - s_G."""
    pipe, params, _ = closure_pipe(model, [0.3], **kw)
    for a in (pipe.a1, pipe.a2):
        dx = 1e-9
        sg = np.array([a - dx, a + dx])
        Q = np.column_stack([[250.0, 250.0], sg, 1 - sg, [50.0, 50.0], [1e3, 1e3]])
        Q = np.column_stack([Q, sg * 50 + (1 - sg) * 1e3])
        _, vd, _, dvd = dfm_closures.closure(
            Q, np.full(2, 0.05), np.full(2, 1e-3), np.full(2, 0.3), **params, **RAW
        )
        slope = dvd[:, 1] - dvd[:, 2]
        assert abs(vd[1] - vd[0]) <= 4 * dx * np.abs(slope).max()
        assert np.all(
            np.abs(dvd[1] - dvd[0]) <= 1e-5 * np.maximum(np.abs(dvd).max(axis=0), 1.0)
        )


@pytest.mark.parametrize("eps", [RAW, PROD], ids=["raw", "smoothed"])
@pytest.mark.parametrize("model", ["shi_t2well", "tang_2019"])
def test_closure_states(model, eps):
    """Extreme fluxes down to s_L = 0 give finite values and partials; states the
    closures cannot take give NaN, so the well falls back: a NaN in the face state, an
    unknown drift model."""
    G = np.tile([0.0, -0.0, 1e-300, -1e-300, 1e-12, -1e-12, 1e5, -1e5, 1e8, -1e8], 4)
    sl = np.repeat([0.3, 5e-5, 1e-12, 0.0], 10)
    good = np.column_stack([G, 1 - sl, sl, np.full(40, 50.0), np.full(40, 1e3)])
    bad = [[1e2, 0.5, 0.5, np.nan, 1e3], [np.nan, 0.5, 0.5, 50, 1e3]]
    bad += [[1e2, np.nan, 0.5, 50, 1e3]]
    X = np.vstack([good, bad])
    Q = np.column_stack([X, X[:, 1] * X[:, 3] + X[:, 2] * X[:, 4]])
    _, params, incl = closure_pipe(model, np.full(len(Q), 0.3))
    per_face = (np.full(len(Q), 0.05), np.full(len(Q), 1e-3), incl)
    C0, vd, dC0, dvd = dfm_closures.closure(Q, *per_face, **params, **eps)
    assert all(np.all(np.isfinite(a[:40])) for a in (C0, vd, dC0, dvd))
    assert not np.any(np.isfinite(C0[40:]) & np.isfinite(vd[40:]))
    params["drift_model"] = 2
    assert np.all(
        np.isnan(dfm_closures.closure(Q[:30], *(a[:30] for a in per_face), **params)[0])
    )


# Faces with both phases and rho_L <= rho_G (s_G, s_L, rho_G, rho_L): face 7 of the
# inclined model at 410 s, a trace of liquid whose OBL density, interpolated towards the
# 0 of the gas-only vertices, lies below the gas density; that face at rho_L = rho_G and
# just below; and a face with much liquid.
GUARDED = [
    (0.9999997621548049, 2.378451950889485e-07, 144.0305467334648, 109.31635737076994),
    (0.9999997621548049, 2.378451950889485e-07, 144.0305467334648, 144.0305467334648),
    (
        0.9999997621548049,
        2.378451950889485e-07,
        144.0305467334648,
        np.nextafter(144.0305467334648, 0),
    ),
    (0.5, 0.5, 900.0, 800.0),
]


def guarded_faces(model, n=40, seed=41):
    """two_phase_faces with every fourth face replaced by one of GUARDED, at the same G."""
    Q, sig, mul, theta = two_phase_faces(model, n, seed)
    bad = np.arange(0, n, 4)
    for k, i in enumerate(bad):
        Q[i, 1:5] = GUARDED[k % len(GUARDED)]
        Q[i, 5] = Q[i, 1] * Q[i, 3] + Q[i, 2] * Q[i, 4]
    return Q, sig, mul, theta, bad


@pytest.mark.parametrize(
    "model, kw",
    CLOSURES + [(m, {}) for m in Pipe.bhagwat_ghajar_drift_flux_models],
    ids=str,
)
def test_lagged_closures_take_no_slip_where_rho_L_is_not_above_rho_G(model, kw):
    """A face with rho_L <= rho_G takes no slip, C00 = 1 and vD0 = 0, also where every
    two-phase face of the well does; the other faces keep their closures on raw bits. A
    NaN density keeps its face, whose closures give NaN."""
    Q, sig, mul, theta, bad = guarded_faces(model)
    pipe, _, _ = closure_pipe(model, theta, **kw)
    C00, vD0 = python_closures(pipe, Q, sig, mul)
    assert np.all(C00[bad] == 1.0) and np.all(vD0[bad] == 0.0)
    keep = np.setdiff1d(np.arange(len(Q)), bad)
    pipe, _, _ = closure_pipe(model, theta[keep], **kw)
    C00k, vD0k = python_closures(pipe, Q[keep], sig[keep], mul[keep])
    assert np.array_equal(C00[keep].view(np.uint64), C00k.view(np.uint64))
    assert np.array_equal(vD0[keep].view(np.uint64), vD0k.view(np.uint64))
    pipe, _, _ = closure_pipe(model, theta[bad], **kw)
    C00, vD0 = python_closures(pipe, Q[bad], sig[bad], mul[bad])
    assert np.all(C00 == 1.0) and np.all(vD0 == 0.0)
    Q[bad, 3] = np.nan
    C00, vD0 = python_closures(pipe, Q[bad], sig[bad], mul[bad])
    assert not np.any(np.isfinite(C00) & np.isfinite(vD0))


def test_closure_lags_skip_faces_with_rho_L_not_above_rho_G():
    """_closure_lags gives a face with rho_L <= rho_G its own mu_L and the mean sigma of
    the faces of the closures, not the IFT of its own densities."""
    pipe, _, _ = closure_pipe("shi_t2well", np.zeros(3))
    sg, sl = np.array([0.5, 0.6, 1 - 2.4e-7]), np.array([0.5, 0.4, 2.4e-7])
    rg, rl = np.array([100.0, 100.0, 144.0]), np.array([900.0, 950.0, 109.0])
    sig, muL, z = (
        np.array([0.04, 0.05, 2.4e-6]),
        np.array([1e-3, 2e-3, 7.7e-5]),
        np.zeros(3),
    )
    pipe.iter_phases_props0_face = [sig, z, sg, sl, rg, rl, z, muL]
    mu, sigma = pipe._closure_lags()
    assert sigma[2] == np.mean(sig[:2]) and mu[2] == muL[2]
    assert np.array_equal(sigma[:2], sig[:2])


@pytest.mark.parametrize("eps", [RAW, PROD], ids=["raw", "smoothed"])
@pytest.mark.parametrize("model", ["shi_t2well", "tang_2019"])
def test_closure_takes_no_slip_where_rho_L_is_not_above_rho_G(model, eps):
    """At a face with liquid and rho_L <= rho_G the C++ closures give C0* = 1 and v_d* = 0
    with zero partials, as the lagged closures; a NaN density stays NaN."""
    Q, sig, mul, theta, bad = guarded_faces(model)
    _, params, incl = closure_pipe(model, theta)
    C0, vd, dC0, dvd = dfm_closures.closure(Q, sig, mul, incl, **params, **eps)
    assert np.all(C0[bad] == 1.0) and np.all(vd[bad] == 0.0)
    assert not np.any(dC0[bad]) and not np.any(dvd[bad])
    assert all(np.all(np.isfinite(a)) for a in (C0, vd, dC0, dvd))
    Qn = Q[bad].copy()
    Qn[:, 4] = np.nan
    C0, vd = dfm_closures.closure(Qn, sig[bad], mul[bad], incl[bad], **params, **eps)[
        :2
    ]
    assert not np.any(np.isfinite(C0) & np.isfinite(vd))


@pytest.mark.parametrize("eps", [RAW, PROD], ids=["raw", "smoothed"])
def test_shi_closure_just_above_the_guard(eps):
    """shi_t2well at rho_L 1 to 3 ulps above rho_G = 50 kg/m3, where Ku^2 rounds to 0:
    C0* and v_d* have finite partials below, across and above the K blend and, without
    smoothing, the values of the lagged closures."""
    sg = np.repeat([0.03, 0.09, 0.3, 1 - 2.4e-7], 3)
    rl = 50.0 + np.tile([1.0, 2.0, 3.0], 4) * np.spacing(50.0)
    Q = np.column_stack([np.full(12, 150.0), sg, 1 - sg, np.full(12, 50.0), rl])
    Q = np.column_stack([Q, sg * 50.0 + (1 - sg) * rl])
    sig, mul = np.full(12, 0.0412), np.full(12, 7.7e-5)
    pipe, params, incl = closure_pipe("shi_t2well", np.full(12, 0.3))
    C0, vd, dC0, dvd = dfm_closures.closure(Q, sig, mul, incl, **params, **eps)
    assert all(np.all(np.isfinite(a)) for a in (C0, vd, dC0, dvd))
    if eps == RAW:
        C00, vD0 = python_closures(pipe, Q, sig, mul)
        assert_close(C0, C00)
        assert_close(vd, vD0)


@pytest.mark.parametrize("model", ["shi_t2well", "tang_2019"])
def test_split_takes_no_slip_where_rho_L_is_not_above_rho_G(model):
    """The split of such a face has no slip, v_G = v_L = G/rho_M on raw bits, with the
    partials of G/rho_M."""
    Q, sig, mul, theta, bad = guarded_faces(model)
    _, params, incl = closure_pipe(model, theta)
    faces = (Q[bad], sig[bad], mul[bad], incl[bad])
    vG, vL, C0, vd, dvG, dvL = dfm_closures.split(*faces, **params, **PROD)
    G, sg, sl, rg, rl, rm = faces[0].T
    v = G / rm
    assert np.array_equal(vG.view(np.uint64), v.view(np.uint64))
    assert np.array_equal(vL.view(np.uint64), v.view(np.uint64))
    assert np.all(C0 == 1.0) and np.all(vd == 0.0)
    dv = np.column_stack(
        [1 / rm, -v / rm * rg, -v / rm * rl, -v / rm * sg, -v / rm * sl]
    )
    assert np.all(np.abs(dvG - dv) <= 1e-15 * np.abs(dv))
    assert np.all(np.abs(dvL - dv) <= 1e-15 * np.abs(dv))


S_EPS = PROD["s_eps"]
SPLIT_SL = [0.0, 1e-300, 1e-12, 1e-6, S_EPS / 2, S_EPS, 0.3]
MODES = ["shi_t2well", "tang_2019", "lagged"]  # current closures, or F|A's lagged ones


def split_faces(mode, sl, eps=PROD, n=60):
    """Two-phase faces moved to s_L = sl, s_G = 1 - sl, with rho_L > 0 also at sl = 0 (the
    liquid side of the boundary), the constants of their closure with the smoothing eps
    and s_eps of Pipe.bind_engine, and in mode 'lagged' the shi_t2well closures of a
    wetter state (s_L >= 0.02) as C00 and vD0, as the previous timestep gives them."""
    model = "tang_2019" if mode == "tang_2019" else "shi_t2well"
    Q, sig, mul, theta = two_phase_faces(model, n, 31)
    _, params, incl = closure_pipe(model, theta)
    params |= eps | dict(s_eps=S_EPS)

    def at(sl):
        q = Q.copy()
        q[:, 1], q[:, 2] = 1 - sl, sl
        q[:, 5] = q[:, 1] * q[:, 3] + q[:, 2] * q[:, 4]
        return q

    lagged = dfm_closures.closure(at(max(sl, 0.02)), sig, mul, incl, **params)[:2]
    return at(sl), (sig, mul, incl), params, lagged if mode == "lagged" else None


@pytest.mark.parametrize("sl", SPLIT_SL)
@pytest.mark.parametrize("mode", MODES)
def test_split_conserves_mass(mode, sl):
    """s_G rho_G v_G + s_L rho_L v_L = G for any closure, and so its partials vanish."""
    Q, faces, params, lagged = split_faces(mode, sl)
    vG, vL, _, _, dvG, dvL = dfm_closures.split(Q, *faces, lagged, **params)
    G, sg, s_l, rg, rl = Q[:, :5].T
    terms = (sg * rg * vG, s_l * rl * vL, -G)
    assert np.all(np.abs(sum(terms)) <= 1e-13 * sum(np.abs(t) for t in terms))
    own = [
        -np.ones(len(G)),
        rg * vG,
        rl * vL,
        sg * vG,
        s_l * vL,
    ]  # partials of the identity
    for j in range(5):
        terms = (own[j], sg * rg * dvG[:, j], s_l * rl * dvL[:, j])
        assert np.all(np.abs(sum(terms)) <= 1e-12 * sum(np.abs(t) for t in terms))


@pytest.mark.parametrize("model", ["shi_t2well", "tang_2019"])
def test_split_of_a_dry_face(model):
    """A face without liquid, with rho_L = 0 from the one-sided face density and NaN
    liquid lags (no liquid in the well at the previous timestep): C0 = 1, v_d = 0 and v_G
    = v_L = G/rho_M on raw bits, with finite partials."""
    Q, (sig, mul, incl), params, _ = split_faces(model, 0.0)
    Q[:, 4], nan = 0.0, np.full(len(Q), np.nan)
    Q[:, 5] = Q[:, 1] * Q[:, 3]
    vG, vL, C0, vd, dvG, dvL = dfm_closures.split(Q, nan, nan, incl, **params)
    v = (Q[:, 0] / Q[:, 5]).view(np.uint64)
    assert np.all(C0 == 1.0) and np.all(vd == 0.0)
    assert np.array_equal(vG.view(np.uint64), v) and np.array_equal(
        vL.view(np.uint64), v
    )
    assert np.all(np.isfinite(dvG)) and np.all(np.isfinite(dvL))


@pytest.mark.parametrize("eps", [RAW, PROD], ids=["raw", "smoothed"])
@pytest.mark.parametrize("sl", SPLIT_SL)
@pytest.mark.parametrize("mode", MODES)
def test_split_partials(mode, sl, eps):
    """The partials of v_G and v_L over q against Ridders differences, to 1e-7 of
    max(|partial|, 1e-3 of its natural size (|v| + |v_M|)/scale of the coordinate); in
    s_L the steps start at s_eps/10, one-sided where s_L would leave [0, 1] and at the
    weight's junction s_L = s_eps, and in s_G one-sided at s_G = 1."""
    Q, faces, params, lagged = split_faces(mode, sl, eps)
    out = dfm_closures.split(Q, *faces, lagged, **params)
    vM = np.abs(Q[:, 0] / Q[:, 5])
    sl_scale = max(sl, S_EPS)
    scale = np.column_stack(
        [
            np.maximum(np.abs(Q[:, 0]), 10),
            np.ones(len(Q)),
            np.full(len(Q), sl_scale),
            np.maximum(Q[:, 3], 0.1 * Q[:, 4]),
            Q[:, 4],
        ]
    )
    h0 = [
        1e-3 * scale[:, 0],
        1e-3 * np.ones(len(Q)),
        0.1 * S_EPS * np.ones(len(Q)) if sl <= S_EPS else 1e-3 * scale[:, 2],
    ]
    h0 += [1e-3 * scale[:, 3], 1e-3 * scale[:, 4]]
    sides = [
        0,
        -1 if sl < 1e-3 else 0,
        1 if sl < 0.1 * S_EPS or sl == S_EPS else 0,
        0,
        0,
    ]
    for j in range(5):

        def f(xj, j=j):
            Qp = Q.copy()
            Qp[:, j] = xj
            Qp[:, 5] = Qp[:, 1] * Qp[:, 3] + Qp[:, 2] * Qp[:, 4]
            return np.stack(dfm_closures.split(Qp, *faces, lagged, **params)[:2])

        fd = ridders(f, Q[:, j], h0[j], side=sides[j])
        for k in (0, 1):
            dual, nat = out[4 + k][:, j], (np.abs(out[k]) + vM) / scale[:, j]
            assert np.all(
                np.abs(dual - fd[k]) <= 1e-7 * np.maximum(np.abs(dual), 1e-3 * nat)
            ), (j, k)


@pytest.mark.parametrize("model", ["shi_t2well", "tang_2019"])
def test_split_of_a_gas_free_face(model):
    """A face without gas (s_G = 0, rho_G = 0) keeps the slip of its gas velocity,
    v_G = C0 G/rho_L + v_d, while v_L = G/rho_L."""
    Q, faces, params, _ = split_faces(model, 1.0)
    Q[:, 3], Q[:, 5] = 0.0, Q[:, 4]
    vG, vL, C0, vd, _, _ = dfm_closures.split(Q, *faces, **params)
    slip = C0 * Q[:, 0] / Q[:, 4]
    assert np.all(np.abs(vG - (slip + vd)) <= 1e-14 * (np.abs(slip) + np.abs(vd)))
    assert np.all(vL == Q[:, 0] / Q[:, 4]) and np.any(vd != 0)


@pytest.mark.parametrize("eps", [RAW, PROD], ids=["raw", "smoothed"])
@pytest.mark.parametrize("model", ["shi_t2well", "tang_2019"])
def test_split_is_smooth_across_the_dry_gate(model, eps):
    """The closures run only where s_L > 0. The weight and its slope vanish at s_L = 0,
    so the partials at s_L = 1e-20 equal those of the gate at 0 to 1e-9, also at 20
    times the flux, where every dry face floods."""
    for flood in (1.0, 20.0):
        Q, faces, params, _ = split_faces(model, 0.0, eps)
        Q[:, 0] *= flood
        Q1 = Q.copy()
        Q1[:, 2] = 1e-20
        d0 = np.stack(dfm_closures.split(Q, *faces, **params)[4:])
        d1 = np.stack(dfm_closures.split(Q1, *faces, **params)[4:])
        floor = 1e-3 * np.abs(d0).max(axis=-1, keepdims=True)
        assert np.all(np.abs(d1 - d0) <= 1e-9 * np.maximum(np.abs(d0), floor))
