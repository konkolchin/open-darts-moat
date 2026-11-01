"""
The C++ drift-flux kernel of DFM wells (``ms_well.dfm``, backend 'native') against the
Python backend on raw bits: a standalone ``dfm_well`` and a Pipe without physics
(:meth:`~darts.pipes.pipe.Pipe.evaluate`, whose arithmetic is
:func:`~darts.pipes._velocity._dfm_iteration`) evaluate the same well operators.
"""

from types import SimpleNamespace

import numpy as np
import pytest

engines = pytest.importorskip("darts.engines")

from darts.engines import dfm_closures  # noqa: E402
from darts.pipes import pipe as pipe_module  # noqa: E402

DT = 30 / 86400  # day
DT_S = ((DT * 24) * 60) * 60  # the kernel's seconds
SAT, GRAV, PRES = 1, 6, 11  # operator offsets of the synthetic layout, nph <= 5
N_OPS = 13
LAG_SM, LAG_GN, LAG_MUM0, LAG_MUL0, LAG_SIG0 = 3, 4, 5, 6, 7
OUT_VG, OUT_VL, OUT_G, OUT_RHOM, OUT_RHOG, OUT_RHOL = 0, 1, 3, 4, 7, 8
OUT_C0, OUT_VD = 9, 10
OUT_RF, OUT_NIT = 11, 12
POL_FRICTION, POL_CLOSURES, POL_ACCEL, POL_UPWIND = 1, 2, 4, 8
# the friction constants Pipe.bind_engine writes for a pipe of 0.1 m diameter
FRICTION = dict(kappa=20.0, diam=0.1, rough_rel=2.5e-4, re_lo=2400.0, re_hi=4000.0)
FRICTION.update(v_eps=1e-4)
# the closure constants Pipe._closure_params gives shi_t2well at Cmax 1.2 and tang_2019
# 'olgas', and the GEO_INCL of a vertical pipe
SHI = [1.2, 2 / 1.2 - 1.0667, 0.06, 0.12, 1.0, 142.0, 0.008, 1.0, 0.94, 300.0, 700.0]
TANG = [1.0, 0.773, 0.591, 0.786, 1.968, 1.759, 0.574, 0.477, 1.0, 2.3, 1.0]
CLOSURES = {
    "shi_t2well": (dict(drift_model=0, c=SHI + [0.001, 199.0]), 1.27),
    "tang_2019": (dict(drift_model=1, c=TANG), -np.pi / 2),
}


def raw(x):
    return np.ascontiguousarray(x, dtype=np.float64).view(np.uint64)


def case(n_vars=2, nph=2, mobile=(0, 1), seed=0, n_seg=9, sG=None, gcos=9.80665):
    """Segment states, well operators and lagged terms of a well: sG gives the gas
    saturations, the mobile liquids share the rest (an immobile phase holds 0.1), and
    a phase has no density where it is absent, as in the OBL operators. gcos is
    g cos(theta) at every interface, negative on upward legs."""
    rng = np.random.default_rng(seed)
    n_if = n_seg - 1
    sG = rng.uniform(0.05, 0.95, n_seg) if sG is None else np.asarray(sG, float)
    vals, ders = np.zeros((n_seg, N_OPS)), rng.standard_normal((n_seg, N_OPS, n_vars))
    liquids, immobile = mobile[1:], [p for p in range(nph) if p not in mobile]
    rest = (1 - sG) * (0.9 if immobile else 1.0)
    vals[:, SAT + mobile[0]] = sG
    if len(liquids) == 1:
        vals[:, SAT + liquids[0]] = rest
    else:
        share = rng.uniform(0.2, 0.8, n_seg) * rest
        vals[:, SAT + liquids[0]], vals[:, SAT + liquids[1]] = share, rest - share
    vals[:, [SAT + p for p in immobile]] = 0.1
    vals[:, GRAV + mobile[0]] = rng.uniform(20, 200, n_seg)
    vals[:, [GRAV + p for p in liquids]] = rng.uniform(700, 1100, (n_seg, len(liquids)))
    vals[:, GRAV : GRAV + nph] *= vals[:, SAT : SAT + nph] > 0
    X = rng.uniform(0.1, 0.9, (n_seg, n_vars))
    X[:, 0] = 100 + np.cumsum(rng.uniform(-6, 6, n_seg))  # bar
    vals[:, PRES] = X[:, 0]
    lag = [rng.uniform(1, 1.2, n_if), rng.uniform(-0.3, 0.3, n_if)]
    lag += [rng.uniform(0.1, 10, n_if), rng.uniform(-2e4, 2e4, n_if)]
    geom = [rng.uniform(20, 60, n_if), np.full(n_if, gcos)]
    return X, vals, ders, lag, geom


def python_pipe(n_vars, nph, mobile, lag, geom, top):
    """A Pipe with the 'python' backend and the attributes Pipe.evaluate reads."""
    p = pipe_module.Pipe.__new__(pipe_module.Pipe)
    n_if = len(lag[0])
    ops = SimpleNamespace(SAT_OP=SAT, GRAV_OP=GRAV, PRES_OP=PRES)
    p.physics = SimpleNamespace(
        n_vars=n_vars, nph=nph, n_ops=N_OPS, reservoir_operators={0: ops}
    )
    p.geometry = SimpleNamespace(
        num_segments=n_if + 1, num_interfaces=n_if, z_m=np.zeros(n_if), z_p=geom[0]
    )
    p.backend, p.diff_method, p._in_assembly, p.p_idx = "python", "OBL", False, 0
    p.g_idx, p.n_mobile_phases = mobile[0], len(mobile)
    if len(mobile) == 2:
        p.l_idx = mobile[1]
    else:
        p.la_idx, p.lb_idx = mobile[1:]
    p.C00, p.vD0, p.w0, p.S_m = lag
    p.g_cos_theta, p.exclude_top_control_block_from_velocity = geom[1], top
    return p


def native_well(n_vars, nph, mobile, lag, geom, top, dense=False):
    """A standalone dfm_well with the same data."""
    d = engines.dfm_well()
    d.dense = dense
    d.allocate(len(lag[0]) + 1, nph, n_vars, N_OPS, SAT, GRAV, PRES)
    d.set_mobile_phases(*mobile)
    d.geom[0], d.geom[1] = geom
    d.exclude_top = top
    d.commit_static()
    for row, values in enumerate(lag):
        d.lag[row] = values
    d.commit_lag()
    return d


def compare(X, vals, ders, lag, geom, nph=2, mobile=(0, 1), top=False):
    """Evaluate both backends; assert raw-bit equality of the velocities, derivatives
    and out rows; return the native velocities."""
    n_vars = X.shape[1]
    p = python_pipe(n_vars, nph, mobile, lag, geom, top)
    d = native_well(n_vars, nph, mobile, lag, geom, top)
    with np.errstate(all="ignore"):
        vel_py, der_py = p.evaluate(X.ravel(), well_ops=(vals, ders))
    vel, der = d.evaluate(X, vals, ders, DT)
    assert np.array_equal(raw(vel), raw(vel_py))
    assert np.array_equal(raw(der), raw(der_py))
    out = np.asarray(d.out)
    python_rows = [p.vG, p.vL, p.vM, p.rhoM_vM, p.rhoM_face, *p.iter_phases_props_face]
    for row, values in enumerate(python_rows):
        assert np.array_equal(raw(out[row]), raw(values)), row
    # the out rows of the lagged closures and of the face solve
    assert np.array_equal(raw(out[9]), raw(lag[0])) and np.array_equal(
        raw(out[10]), raw(lag[1])
    )
    assert not np.any(out[11:13])
    return vel, der, d


@pytest.mark.parametrize("n_vars", [1, 2, 3])
def test_two_phases(n_vars):
    compare(*case(n_vars=n_vars, seed=n_vars))


def test_absent_phases_and_flow_directions():
    """Gas or liquid absent on one side of an interface or on both; flow out of a
    segment without the phase in both directions, which zeroes the velocity and its
    row; an interface without flow (w0 = 0, vD0 = 0) next to an empty segment."""
    sG = [0.0, 0.3, 0.0, 0.0, 0.5, 1.0, 0.2, 1.0, 1.0, 0.0, 0.4]
    X, vals, ders, lag, geom = case(n_seg=len(sG), sG=sG, seed=5)
    lag[3][[0, 5]], lag[3][[1, 4]] = -1e6, 1e6  # G > 0 at interfaces 0, 5, < 0 at 1, 4
    lag[1][9] = lag[2][9] = 0.0  # no flow at interface 9
    vel, der, d = compare(X, vals, ders, lag, geom)
    v, dv = vel.reshape(2, -1), der.reshape(2, len(sG) - 1, -1)
    for phase, face in ((0, 0), (0, 1), (1, 5), (1, 4), (0, 9), (1, 9)):
        assert v[phase, face] == 0 and not np.any(dv[phase, face])
    assert v[1, 0] > 0 and v[1, 1] < 0 and d.flow_sign_cur[9] == 0


@pytest.mark.parametrize("sG0", [0.0, 0.4])
def test_exclude_top(sG0):
    """Interface 0 takes segment 1's properties; zeroing still tests segment 0."""
    sG = [sG0, 0.0, 0.6, 0.3, 1.0, 0.5]
    compare(*case(n_seg=len(sG), sG=sG, seed=7), top=True)


@pytest.mark.parametrize(
    "nph, mobile",
    [(3, (0, 1, 2)), (4, (0, 2, 3)), (4, (3, 0, 1)), (3, (1, 2))],
    ids=["three_mobile", "immobile_phase", "gas_last", "two_of_three"],
)
def test_more_phases(nph, mobile):
    """Two mobile liquids combined into L; immobile phases get +0.0 rows."""
    sG = [0.0, 0.3, 0.7, 0.0, 0.2, 1.0, 0.5]
    X, vals, ders, lag, geom = case(3, nph, mobile, seed=nph, n_seg=len(sG), sG=sG)
    vel, der, _ = compare(X, vals, ders, lag, geom, nph, mobile)
    for p in set(range(nph)) - set(mobile):
        assert not np.any(raw(vel.reshape(nph, -1)[p]))
        assert not np.any(raw(der.reshape(nph, -1)[p]))


def test_upward_legs():
    """Upward legs, then legs that alternate up and down."""
    compare(*case(seed=11, gcos=-9.80665))
    X, vals, ders, lag, geom = case(seed=12)
    geom[1] = np.where(np.arange(len(geom[1])) % 2, 4.2, -7.5)
    compare(X, vals, ders, lag, geom)


def test_non_finite():
    """A face without densities, so rho_Ma = 0 and s_L,f rho_Ma = 0, gives the same
    infinities and NaNs in both backends."""
    X, vals, ders, lag, geom = case(seed=13)
    vals[2:4, GRAV : GRAV + 2] = 0.0
    vel, der, _ = compare(X, vals, ders, lag, geom)
    assert not np.isfinite(vel).all() and not np.isfinite(der).all()


def test_dfm_well_data():
    """Sizes and initial values of allocate, the commit and evaluate checks, the
    constants and the zero-copy views."""
    d = engines.dfm_well()
    d.allocate(5, 3, 2, N_OPS, SAT, GRAV, PRES)
    assert (d.n_seg, d.n_if, d.nph, d.level, d.n_fallback) == (5, 4, 3, 0, 0)
    assert d.geom.shape == (3, 4) and d.lag.shape == (11, 4) and d.out.shape == (13, 4)
    assert d.bmom.shape == (2, 3) and not np.any(d.bmom) and not np.any(d.out)
    assert np.isnan(d.lag).all() and not d.lag_valid
    lag = d.lag
    lag[3, 1] = 2.5
    assert d.lag[3, 1] == 2.5 and np.shares_memory(lag, d.lag)
    with pytest.raises(ValueError, match="mobile"):
        d.commit_static()
    args = (np.zeros(10), np.zeros(5 * N_OPS), np.zeros(10 * N_OPS), DT)
    with pytest.raises(ValueError, match="mobile"):
        d.evaluate(*args)
    with pytest.raises(ValueError, match="distinct"):
        d.set_mobile_phases(0, 0)
    d.set_mobile_phases(0, 1, 2)
    assert d.mobile == (0, 1, 2)
    d.policy = 2  # current closures without current friction
    with pytest.raises(ValueError, match="policy 2"):
        d.commit_static()
    d.policy = 1
    with pytest.raises(ValueError, match="current friction"):
        d.commit_static()
    d.policy = 0
    d.commit_static()
    d.commit_lag()
    assert d.lag_valid
    with pytest.raises(ValueError, match="level 2"):
        d.evaluate(*args, 2)
    for level in (256, -256):  # a level is a byte
        with pytest.raises(TypeError):
            d.evaluate(*args, level)
    with pytest.raises(ValueError, match="5 segments"):
        d.evaluate(np.zeros(9), *args[1:])
    d.set_params(kappa=40.0, safeguard=0, c=[1.2, 0.5])
    params = d.params
    assert params["kappa"] == 40.0 and params["safeguard"] == 0
    assert params["c"][:3] == [1.2, 0.5, 0.0] and params["v_eps"] == 0.0
    with pytest.raises(ValueError, match="no constant"):
        d.set_params(roughness=1.0)
    assert len(d.flow_sign) == len(d.flow_sign_cur) == 4
    # an implicit policy checks the constants of Pipe.bind_engine, one bad one at a time
    good = {**FRICTION, **CLOSURES["shi_t2well"][0], "clip_eps": 1e-4, "s_eps": 1e-4}
    for policy, bad in (
        (POL_FRICTION, dict(rough_rel=3.7065)),
        (POL_FRICTION, dict(re_lo=4000.0, re_hi=2400.0)),
        (POL_FRICTION, dict(re_lo=1000.0, re_hi=1000.0)),  # a step below Re 1200
        (POL_FRICTION | POL_CLOSURES, dict(drift_model=2)),
        (POL_FRICTION | POL_CLOSURES, dict(c=[0, 0, 0.06, 0.06])),  # Cmax 4/3: a1 = a2
        (POL_FRICTION | POL_CLOSURES, dict(s_eps=5e-5)),  # below clip_eps
    ):
        d.policy = policy
        d.set_params(**good)
        d.commit_static()
        d.set_params(**bad)
        what = "closures" if policy & POL_CLOSURES else "friction"
        with pytest.raises(ValueError, match=f"current {what}"):
            d.commit_static()


def test_allocate_keeps_the_buffers_of_views():
    """A later allocate refills the arrays in place, so their views stay valid, and
    raises for other sizes: n_seg, nph, n_vars, or a well flagged dense since."""
    d = engines.dfm_well()
    d.allocate(5, 3, 2, N_OPS, SAT, GRAV, PRES)
    lag, out = d.lag, d.out
    lag[:], out[:] = 1.0, 1.0
    d.allocate(5, 3, 2, N_OPS, SAT, GRAV, PRES)
    assert np.isnan(lag).all() and not out.any()
    for n_seg, nph, n_vars, dense in (
        (9, 3, 2, False),
        (5, 2, 2, False),
        (5, 3, 1, False),
        (5, 3, 2, True),
    ):
        d.dense = dense
        with pytest.raises(ValueError, match="sizes"):
            d.allocate(n_seg, nph, n_vars, N_OPS, SAT, GRAV, PRES)
    assert d.n_seg == 5 and np.shares_memory(lag, d.lag)


def test_allocate_checks_the_layout():
    """allocate raises for a layout whose operators or pressure variable the kernel
    would read outside the arrays of evaluate."""
    good = dict(n_seg=2, nph=2, n_vars=1, n_ops=5, sat_op=0, grav_op=2, pres_op=4)
    engines.dfm_well().allocate(**good)
    for bad in (
        dict(pres_op=5),
        dict(pres_op=-1),
        dict(sat_op=4),
        dict(sat_op=-1),
        dict(sat_op=2**31 - 1),
        dict(grav_op=4),
        dict(grav_op=2**31 - 2),
        dict(p_var=1),
        dict(p_var=-1),
        dict(n_seg=0),
        dict(nph=0),
        dict(n_vars=0),
    ):
        with pytest.raises(ValueError, match="layout"):
            engines.dfm_well().allocate(**{**good, **bad})


def driven_well(
    n_vars, seed, drive=None, mu=1e-3, closures=None, sG=None, flux=None, **params
):
    """The two-phase well of case() under the current friction, with the operator
    derivatives of a model linear in X (the pressure operator is X's pressure), and the
    drive b = -(p_b - p_a)/dz + g cos(theta) rho_M - S_m of each face residual set
    through S_m: by default alternating in sign, from 0.1 to 1e3 Pa/m, so the faces
    range from laminar to turbulent. With closures, also the current closures of that
    model (implicit_local), with the smoothing of Pipe.bind_engine, mu_L^n 5e-4 Pa s and
    sigma^n 0.05 N/m. With flux ('upwind' or 'centred'), a dense well under
    fully_implicit, whose G^n = -S_m dt gives its face residuals the same drive, with
    the momentum flux of the pipe area and none beyond the ends."""
    X, vals, ders, lag, geom = case(n_vars=n_vars, seed=seed, sG=sG)
    ders[:, PRES] = np.eye(1, n_vars)[0]
    d = native_well(n_vars, 2, (0, 1), lag, geom, False, dense=flux is not None)
    d.evaluate(X, vals, ders, DT)
    n_if = d.n_if
    if drive is None:
        drive = np.resize([1.0, -1.0], n_if) * np.logspace(-1, 3, n_if)
    dp = X[1:, 0] * 1e5 - X[:-1, 0] * 1e5
    d.lag[LAG_SM] = ((-dp) / geom[0] + geom[1] * np.array(d.out[OUT_RHOM])) - drive
    d.lag[LAG_MUM0] = mu
    d.set_params(**{**FRICTION, **params})
    d.policy = POL_FRICTION
    if closures:
        constants, d.geom[2] = CLOSURES[closures]
        d.set_params(**constants, clip_eps=1e-4, s_eps=1e-4)
        d.lag[LAG_MUL0], d.lag[LAG_SIG0] = 5e-4, 0.05
        d.policy = POL_FRICTION | POL_CLOSURES
    if flux:
        d.lag[LAG_GN] = -d.lag[LAG_SM] * DT_S
        d.set_params(area=np.pi * 0.1**2 / 4)
        d.policy |= POL_ACCEL | (POL_UPWIND if flux == "upwind" else 0)
    d.commit_static()
    d.commit_lag()
    return X, vals, ders, d


@pytest.mark.parametrize("friction_model", [0, 1])
@pytest.mark.parametrize("n_vars", [1, 2, 3])
def test_current_friction_root(n_vars, friction_model):
    """The face root of the current friction: the face residual there, recomputed with the
    friction law of dfm_closures, is at most ten times the face-solve stop times its
    slope; the out rows hold the iterations and |R|/(rho_M g)."""
    X, vals, ders, d = driven_well(n_vars, n_vars, friction_model=friction_model)
    d.evaluate(X, vals, ders, DT)
    out, mu = np.asarray(d.out), d.lag[LAG_MUM0]
    G, rM = out[OUT_G], out[OUT_RHOM]
    dp = X[1:, 0] * 1e5 - X[:-1, 0] * 1e5
    b = ((-dp) / d.geom[0] + d.geom[1] * rM) - d.lag[LAG_SM]
    Re = np.abs(G) * (0.1 / mu)
    phi, dphi = dfm_closures.friction(Re, friction_model=friction_model, **FRICTION)
    k = 20.0 * mu / (0.1 * rM)
    R = (G / DT_S + k * phi * G) - b
    slope = 1 / DT_S + k * (phi + Re * dphi)
    assert np.all(np.abs(R) <= 10 * slope * 1e-10 * np.maximum(np.abs(G), rM * 1e-3))
    assert Re.min() < 2400 and Re.max() > 4000 and np.all(np.sign(G) == np.sign(b))
    assert np.all((out[OUT_NIT] >= 1) & (out[OUT_NIT] <= 30))
    bound = 10 * slope * 1e-10 * np.maximum(np.abs(G), rM * 1e-3)
    assert np.all(out[OUT_RF] * (rM * 9.80665) <= bound)


@pytest.mark.parametrize("closures", [None, "shi_t2well", "tang_2019"])
@pytest.mark.parametrize("friction_model", [0, 1])
@pytest.mark.parametrize("n_vars", [1, 2, 3])
def test_current_friction_derivatives(n_vars, friction_model, closures):
    """The derivatives of the velocities, with the face solves and the current closures
    (implicit_local), against central differences of a model whose operators are linear
    in X: row-scaled errors below 1e-6. Each interface takes the step that moves its
    velocities by about 1e-4 of themselves, large against the face-solve stop, and
    Richardson extrapolation of steps h and 2 h removes the curvature of the friction
    blend."""
    kw = dict(friction_model=friction_model, closures=closures)
    X, vals, ders, d = driven_well(n_vars, 10 + n_vars, **kw)
    n_seg = len(X)
    vel, der = (a.reshape(2, n_seg - 1, -1) for a in d.evaluate(X, vals, ders, DT))
    der = der.reshape(2, n_seg - 1, 2, n_vars)

    def central(s, v, h):
        """Central difference in X[s, v], divided by the step X represents, which
        differs from 2 h by up to ulp(X)."""
        vel_at, xs = [], (X[s, v] + h, X[s, v] - h)
        for x in xs:
            Xk, valsk = X.copy(), vals.copy()
            Xk[s, v], valsk[s] = x, vals[s] + (x - X[s, v]) * ders[s, :, v]
            vel_at.append(d.evaluate(Xk, valsk, ders, DT)[0].reshape(2, -1))
        return (vel_at[0] - vel_at[1]) / (xs[0] - xs[1])

    fd = np.zeros_like(der)
    for s in range(n_seg):
        for v in range(n_vars):
            for f, side in ((s, 0), (s - 1, 1)):
                if 0 <= f < n_seg - 1:
                    dv = np.abs(der[:, f, side, v]).max()
                    h = 1e-4 * np.abs(vel[:, f]).max() / dv if dv > 0 else 1e-6
                    fd[:, f, side, v] = (
                        (4 * central(s, v, h) - central(s, v, 2 * h)) / 3
                    )[:, f]
    scale = np.maximum(np.abs(der), np.abs(fd)).max(axis=(2, 3))
    assert np.all(np.abs(der - fd).max(axis=(2, 3)) <= 1e-6 * scale)


def test_laminar_friction_is_the_closed_form():
    """Under a laminar friction law (re_lo above every Re), w0 = 1/(1/dt + 16 k) and
    without density derivatives, the face solve gives the closed form G = w0 b of
    semi_explicit: G to 1e-14 of w0 times the summands of b, which cancel near
    hydrostatic balance, and the derivatives to 1e-14 of the largest of the interface."""
    X, vals, ders, d = driven_well(2, 5, re_lo=1e300, re_hi=2e300)
    ders[:, SAT : SAT + 2] = ders[:, GRAV : GRAV + 2] = 0.0
    rM, geom = np.array(d.out[OUT_RHOM]), np.asarray(d.geom)
    d.lag[2] = w0 = 1 / (1 / DT_S + 16 * (20.0 * d.lag[LAG_MUM0] / (0.1 * rM)))
    dp = X[1:, 0] * 1e5 - X[:-1, 0] * 1e5
    summands = np.abs(dp / geom[0]) + np.abs(geom[1] * rM) + np.abs(d.lag[LAG_SM])
    G, der = [], []
    for level in (1, 0):
        der.append(d.evaluate(X, vals, ders, DT, level)[1].reshape(2, d.n_if, -1))
        G.append(np.array(d.out[OUT_G]))
    assert np.all(np.abs(G[0] - G[1]) <= 1e-14 * w0 * summands)
    scale = np.abs(der[1]).max(axis=2, keepdims=True)
    assert np.all(np.abs(der[0] - der[1]) <= 1e-14 * scale)


def test_safeguard_takes_the_secant_where_the_flow_reversed():
    """After a committed iterate, the faces whose flow reversed take the secant friction
    slope F/G in their derivatives instead of dF/dG; the roots and the other faces stay
    the same, and safeguard 0 keeps the tangent. Without density derivatives, the
    derivatives scale by the ratio of the two slopes."""
    n_if = 8
    X, vals, ders, d = driven_well(2, 7, drive=np.full(n_if, 300.0))
    ders[:, SAT : SAT + 2] = ders[:, GRAV : GRAV + 2] = 0.0
    d.evaluate(X, vals, ders, DT)
    d.commit_iterate()
    assert np.all(d.flow_sign == 1)
    flip = np.arange(n_if) % 2 == 1
    d.lag[LAG_SM] += np.where(flip, 600.0, 0.0)  # the drive of odd faces becomes -300
    vel, der = d.evaluate(X, vals, ders, DT)
    assert np.array_equal(d.flow_sign_cur, np.where(flip, -1, 1))
    d.set_params(safeguard=0)
    vel0, der0 = d.evaluate(X, vals, ders, DT)
    assert np.array_equal(raw(vel), raw(vel0))
    G, rM, mu = np.asarray(d.out)[OUT_G], np.asarray(d.out)[OUT_RHOM], 1e-3
    Re = np.abs(G) * (0.1 / mu)
    phi, dphi = dfm_closures.friction(Re, **FRICTION)
    k = 20.0 * mu / (0.1 * rM)
    ratio = (1 / DT_S + k * (phi + Re * dphi)) / (1 / DT_S + k * phi)
    der, der0 = der.reshape(2, n_if, -1), der0.reshape(2, n_if, -1)
    assert np.array_equal(raw(der[:, ~flip]), raw(der0[:, ~flip]))
    tangent = der0[:, flip] * ratio[flip][None, :, None]
    assert np.allclose(der[:, flip], tangent, rtol=1e-12, atol=0)
    # the secant is below the tangent on turbulent faces: larger derivatives, shorter Newton steps
    assert np.all(np.abs(der[:, flip]) >= np.abs(der0[:, flip]))


@pytest.mark.parametrize("closures", ["shi_t2well", "tang_2019"])
def test_current_closures_of_a_dry_gas_well(closures):
    """A well with gas only skips the closures at every face, without reading their NaN
    liquid lags: finite velocities, no slip, and v_L = v_G = G/rho_M on raw bits."""
    X, vals, ders, d = driven_well(2, 3, closures=closures, sG=np.ones(9))
    d.lag[LAG_MUL0] = d.lag[LAG_SIG0] = np.nan
    vel, der = d.evaluate(X, vals, ders, DT)
    out = np.asarray(d.out)
    assert np.all(np.isfinite(vel)) and np.all(np.isfinite(der))
    assert np.all(out[OUT_C0] == 1.0) and not np.any(out[OUT_VD])
    vM = (out[OUT_G] / out[OUT_RHOM]).view(np.uint64)
    assert np.array_equal(out[OUT_VG].view(np.uint64), vM)
    assert np.array_equal(out[OUT_VL].view(np.uint64), vM)


def test_current_closures_need_the_liquid_lags():
    """A face with liquid whose lagged sigma is NaN, as one that gains liquid in a well
    without liquid at the previous timestep, gives non-finite velocities: the engine
    then drops the well to the closed form."""
    X, vals, ders, d = driven_well(2, 4, closures="shi_t2well")
    d.lag[LAG_SIG0, 3] = np.nan
    vel = d.evaluate(X, vals, ders, DT)[0].reshape(2, -1)
    assert not np.all(np.isfinite(vel[:, 3])) and np.all(
        np.isfinite(np.delete(vel, 3, 1))
    )


def test_current_closures_next_to_an_immobile_phase():
    """With an immobile phase at saturation 0.2, a face with s_L = 0.048 has s_L
    normalised to the mobile phases 0.06: rho* > 0 and C0 s_G < 1. As the liquid
    disappears, v_L tends to G/rho_M, which it equals without liquid. The faces are
    driven at 20 Pa/m."""
    X, vals, ders, d = driven_well(2, 5, closures="shi_t2well")
    w = engines.dfm_well()
    w.allocate(9, 3, 2, N_OPS, SAT, GRAV, PRES)
    w.geom[:], w.lag[:] = d.geom, d.lag
    w.set_mobile_phases(0, 1)
    w.set_params(**d.params)
    w.policy = d.policy
    w.commit_static()
    vals[:, SAT + 2], vals[:, GRAV + 2] = 0.2, 900.0
    dp = X[1:, 0] * 1e5 - X[:-1, 0] * 1e5
    gap = []
    for sL in (0.048, 1e-3, 1e-5, 1e-8, 0.0):
        vals[:, SAT], vals[:, SAT + 1] = 0.8 - sL, sL
        vals[:, GRAV + 1] = 1000.0 if sL > 0 else 0.0
        w.evaluate(X, vals, ders, DT, 0)
        rhoM = np.array(w.out[OUT_RHOM])
        w.lag[LAG_SM] = ((-dp) / w.geom[0] + w.geom[1] * rhoM) - 20.0
        vel = w.evaluate(X, vals, ders, DT)[0]
        out = np.asarray(w.out)
        assert np.all(np.isfinite(vel))
        if sL == 0.048:
            s_g = out[5] / (out[5] + out[6])
            assert np.any(out[OUT_C0] > 1) and np.all(out[OUT_C0] * s_g < 1)
            rho_star = (out[OUT_C0] * out[OUT_G] + out[OUT_RHOL] * out[OUT_VD]) / out[
                OUT_VG
            ]
            assert np.all(rho_star > 0)
        gap.append(np.abs(out[OUT_VL] - out[OUT_G] / out[OUT_RHOM]).max())
    assert gap[-1] == 0.0 and gap[-2] < 1e-5 * gap[0]


def fi_factors(d, n_vars):
    """dG/dX (interface, segment variable), dv/dG [m/day per kg/m2/s] (phase,
    interface) and J_GG [1/s] of the last fully implicit evaluation of d, J_GG rebuilt
    from the pivoted LU factors the condensation leaves in fi."""
    K, ns, fi = d.n_if, d.n_seg, np.array(d.fi)
    dl, diag, du, du2 = (fi[i * K : (i + 1) * K] for i in range(4))
    J = np.diag(diag) + np.diag(du[:-1], 1) + np.diag(du2[:-2], 2)  # U
    piv = np.asarray(d.fi_dir)[d.nph * K :]
    for i in range(K - 2, -1, -1):  # undo the elimination steps of dgttrf
        J[i + 1] += dl[i] * J[i]
        if piv[i]:
            J[[i, i + 1]] = J[[i + 1, i]]
    dGdX = fi[4 * K : 4 * K + ns * n_vars * K].reshape(ns * n_vars, K).T
    return dGdX, fi[4 * K + ns * n_vars * K :][: d.nph * K].reshape(-1, K), J


# driven_well arguments: co-current upflow, and gas fractions just above shi_t2well's
# B = 0.6 and rising across its flooding fraction
FI_STATES = {
    "upflow": dict(seed=21, drive=np.full(8, -300.0)),
    "above B": dict(seed=22, drive=np.full(8, -300.0), sG=0.6002 + 2e-4 * np.arange(9)),
    "flooding": dict(seed=23, drive=np.full(8, -450.0), sG=0.3 + 0.01 * np.arange(9)),
}


@pytest.mark.parametrize("closures", [None, "shi_t2well", "tang_2019"])
@pytest.mark.parametrize("flux", ["upwind", "centred"])
@pytest.mark.parametrize("state", FI_STATES)
def test_fully_implicit_derivatives(state, flux, closures):
    """fully_implicit with lagged (F|A) or current closures. At the returned root the
    next Newton step of the face system, bounded by |J_GG^-1| |R|, is at most ten times
    the stop. J_GG, rebuilt from the LU factors in fi, against central differences of
    the face solve in G^n, whose root moves by J_GG^-1/dt; and the condensed velocity
    derivatives over every segment, the local ones in der and the others
    (dv/dG)(dG/dX) from fi, against central differences of the velocities, with steps
    that move the velocities by about 1e-4 of themselves. Both with Richardson
    extrapolation of steps h and 2 h, and to 1e-6 of the largest entry of their column
    of J_GG^-1 or row of derivatives, at the frozen directions of the unperturbed
    state."""
    n_vars = 2
    kw = dict(closures=closures, flux=flux, **FI_STATES[state])
    X, vals, ders, d = driven_well(n_vars, **kw)
    d.out[OUT_NIT] = -1.0  # written by a solve that succeeds
    vel, der = d.evaluate(X, vals, ders, DT)
    K, ns, dirs = d.n_if, d.n_seg, np.asarray(d.fi_dir)[: 2 * d.n_if]
    out = np.array(d.out)
    assert np.all(out[OUT_NIT] > 0)
    print(
        f"{state} {flux} {closures}: C0 {out[OUT_C0].min():.4f}..{out[OUT_C0].max():.4f}"
    )
    dGdX, dvdG, J = fi_factors(d, n_vars)
    R = out[OUT_RF] * (out[OUT_RHOM] * 9.80665)  # |R_f|
    stop = 1e-10 * np.maximum(np.abs(out[OUT_G]), out[OUT_RHOM] * 1e-3).max()
    assert np.all(np.abs(np.linalg.inv(J)) @ R <= 10 * stop)
    Gn, fd = np.array(d.lag[LAG_GN]), np.zeros((K, K))

    def response(f, h):
        G = []
        for x in (Gn[f] + h, Gn[f] - h):
            d.lag[LAG_GN, f] = x
            d.evaluate(X, vals, ders, DT)
            G.append(np.array(d.out[OUT_G]))
        d.lag[LAG_GN, f] = Gn[f]
        return (G[0] - G[1]) / (2 * h)

    for f in range(K):
        h = 1e-5 * abs(Gn[f])
        fd[:, f] = (4 * response(f, h) - response(f, 2 * h)) / 3
    inverse = np.linalg.inv(J) / DT_S
    jgg_err = (np.abs(fd - inverse).max(axis=0) / np.abs(inverse).max(axis=0)).max()

    analytic = dvdG[:2, :, None] * dGdX[None]
    for f in range(K):
        analytic[:, f, f * n_vars : (f + 2) * n_vars] = der.reshape(2, K, -1)[:, f]

    def central(s, v, h):
        vel_at, xs = [], (X[s, v] + h, X[s, v] - h)
        for x in xs:
            Xk, valsk = X.copy(), vals.copy()
            Xk[s, v], valsk[s] = x, vals[s] + (x - X[s, v]) * ders[s, :, v]
            vel_at.append(d.evaluate(Xk, valsk, ders, DT)[0].reshape(2, -1))
            assert np.array_equal(np.asarray(d.fi_dir)[: 2 * K], dirs)
        return (vel_at[0] - vel_at[1]) / (xs[0] - xs[1])

    numeric = np.zeros_like(analytic)
    for c in range(ns * n_vars):
        s, v = divmod(c, n_vars)
        h = 1e-4 * np.abs(vel).max() / np.abs(analytic[:, :, c]).max()
        numeric[:, :, c] = (4 * central(s, v, h) - central(s, v, 2 * h)) / 3
    scale = np.maximum(np.abs(analytic), np.abs(numeric)).max(axis=2)
    der_err = (np.abs(analytic - numeric).max(axis=2) / scale).max()
    print(f"  J_GG {jgg_err:.1e}, derivatives {der_err:.1e}")
    assert jgg_err <= 1e-6 and der_err <= 1e-6


@pytest.mark.parametrize("closures", [None, "shi_t2well"])
@pytest.mark.parametrize("flux", ["upwind", "centred"])
def test_fully_implicit_dry_gas_well(flux, closures):
    """A well with gas only, whose liquid lags are NaN, keeps its fully implicit level
    with lagged (F|A) or current closures: the solve succeeds, v_L = v_G = G/rho_M, and
    dv_L/dG is 1/rho_M, the limit of the split at s_L = 0, as central differences in G
    of the split of dfm_closures at each face confirm."""
    kw = dict(closures=closures, sG=np.ones(9), flux=flux, drive=np.full(8, -300.0))
    X, vals, ders, d = driven_well(2, 3, **kw)
    d.lag[LAG_MUL0] = d.lag[LAG_SIG0] = np.nan
    d.out[OUT_NIT] = -1.0
    vel, der = d.evaluate(X, vals, ders, DT)
    out, K = np.array(d.out), d.n_if
    assert (
        np.all(out[OUT_NIT] > 0)
        and np.all(np.isfinite(vel))
        and np.all(np.isfinite(der))
    )
    G, rM = out[OUT_G], out[OUT_RHOM]
    for row in (OUT_VG, OUT_VL):
        assert np.allclose(out[row], G / rM, rtol=1e-14, atol=0)
    dvL_dG = fi_factors(d, 2)[1][1] / 86400
    assert np.allclose(dvL_dG, 1 / rM, rtol=1e-14, atol=0)
    Q = np.column_stack([G, np.ones(K), np.zeros(K), out[OUT_RHOG], np.zeros(K), rM])
    lagged, nan, h = (
        None if closures else (d.lag[0], d.lag[1]),
        np.full(K, np.nan),
        1e-4 * np.abs(G),
    )
    vL = []
    for sign in (1, -1):
        Qh = Q.copy()
        Qh[:, 0] += sign * h
        vL.append(dfm_closures.split(Qh, nan, nan, d.geom[2], lagged, **d.params)[1])
    assert np.allclose((vL[0] - vL[1]) / (2 * h), dvL_dG, rtol=1e-7, atol=0)


def test_fully_implicit_recheck_passes_a_phase_without_momentum_flux():
    """A liquid well under 'upwind': the absent gas carries no momentum flux, so its
    upwind directions change neither the face residuals nor J_GG. At the two faces where
    the G of the predictor and of the root of fully_implicit differ most, a lagged drift
    puts the gas velocity at the predictor and at the root on opposite sides of 0. The
    re-check then re-freezes the gas there by the sign of v_G with magnitude 1 and does
    not count it: no second Newton pass, so G, the iteration count and the factors of the
    condensation, at the re-frozen directions, are bitwise those of the same well whose
    gas moves with the liquid (no drift)."""
    X, vals, ders, d = driven_well(
        2, 21, drive=np.full(8, -300.0), sG=np.zeros(9), flux="upwind"
    )
    K = d.n_if
    d.lag[1] = 0.0  # v_D0: v_G = C_00 G/rho_M
    d.evaluate(X, vals, ders, DT, POL_FRICTION)  # the predictor (implicit_friction)
    G0 = np.array(d.out[OUT_G])
    d.out[OUT_NIT] = -1.0
    d.evaluate(X, vals, ders, DT)
    ref, ref_dirs = np.array(d.out), np.asarray(d.fi_dir)[: 2 * K].reshape(2, K)
    fi = np.array(d.fi)
    G, rM = ref[OUT_G], ref[OUT_RHOM]
    assert ref[OUT_NIT, 0] > 0 and np.all(G * G0 > 0) and np.all(np.abs(ref_dirs) == 1)
    f = np.argsort(np.abs(G - G0))[-2:]
    d.lag[1, f] = -d.lag[0, f] * (G[f] + G0[f]) / (2 * rM[f])
    d.evaluate(X, vals, ders, DT)
    out, dirs = np.array(d.out), np.asarray(d.fi_dir)[: 2 * K].reshape(2, K)
    vG = out[OUT_VG, f]
    assert np.all(np.sign(vG) == np.sign(G[f] - G0[f])) and np.all(np.abs(vG) > 1e-4)
    ref_dirs[0, f] = np.sign(vG)
    assert np.array_equal(dirs, ref_dirs)
    assert out[OUT_NIT, 0] == ref[OUT_NIT, 0]
    assert np.array_equal(raw(out[OUT_G]), raw(G))
    assert np.array_equal(raw(d.fi), raw(fi))


@pytest.mark.parametrize("closures", ["shi_t2well", "tang_2019"])
@pytest.mark.parametrize("flux", [None, "upwind", "centred"])
def test_trace_liquid_below_the_gas_density_evaluates_at_the_policy(closures, flux):
    """Face 3 joins a gas-only segment and one with a trace of liquid whose density lies
    below the gas density, as an OBL density interpolated towards the 0 of an absent
    phase: implicit_local and fully_implicit evaluate it with finite velocities and
    derivatives and no slip, v_G = v_L = G/rho_M on raw bits under implicit_local."""
    sG = np.full(9, 0.5)
    sG[:4], sG[4] = 1.0, 1 - 4.756904e-07
    X, vals, ders, d = driven_well(2, 6, closures=closures, sG=sG, flux=flux)
    vals[:4, SAT + 1], vals[:4, GRAV + 1], vals[3, GRAV] = 0.0, 0.0, 143.0437
    vals[4, SAT + 1], vals[4, GRAV], vals[4, GRAV + 1] = (
        4.756904e-07,
        145.0174,
        109.3164,
    )
    vel, der = d.evaluate(X, vals, ders, DT)
    out = np.asarray(d.out)
    assert out[OUT_RHOL, 3] < out[OUT_RHOG, 3] and out[6, 3] > 0
    assert np.all(np.isfinite(vel)) and np.all(np.isfinite(der))
    assert out[OUT_C0, 3] == 1.0 and out[OUT_VD, 3] == 0.0
    if flux is None:
        v = raw(out[OUT_G, 3] / out[OUT_RHOM, 3])
        assert raw(out[OUT_VG, 3]) == v and raw(out[OUT_VL, 3]) == v
