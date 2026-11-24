"""The built-in phase boundary :func:`darts.nonlinear_solvers.phase_disappearance`.

Synthetic tie-lines written into the operator layout of real ``ReservoirOperators``
sets drive the phase stop of ``NewtonSolver`` over the ``FakeEngine`` of conftest.py:
the binary dew-point stop reproduces the hydrate model's stop bitwise, the landing on
the frozen tie-line follows the signed margin, and the exemptions (remaining phase
absent, traces of the disappearing phase, a boundary on the composition floor, another
fluid phase) hold for binary and ternary fluids, with solids first (engine ``n_solid``,
the Salt_dryout F4 state) or last (``nc_sol``). The last test runs ``models/2ph_comp``
on a real CPU engine with a dew and a bubble stop.
"""

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("darts.engines")

from darts.nonlinear_solvers import (  # noqa: E402
    ChopSpec,
    NewtonSpec,
    PhaseStopSpec,
    phase_disappearance,
)


def _operators(phases, components, nc_sol=0, np_sol=0, thermal=True):
    from darts.physics.base.operator_evaluator import ReservoirOperators
    from darts.physics.base.property_container import PropertyContainer

    pc = PropertyContainer(
        phases, components, Mw=[1.0] * len(components), nc_sol=nc_sol, np_sol=np_sol
    )
    return ReservoirOperators(pc, thermal=thermal, extrapolation_flag=False)


def _stop(
    make_newton, ops, X, dX, ov, boundary, n_solid=0, sim_eps=1e-13, chop=None, **spec
):
    """Apply the dX corrections once (the fake engine's kernels leave dX alone: the
    stop and its commit); returns the solver and the updated dX."""
    X, dX = np.asarray(X, float), np.asarray(dX, float)
    nb, nv = X.shape
    stop = PhaseStopSpec(boundary=boundary, **spec)
    newton = NewtonSpec(chop=chop or ChopSpec(), phase_stop=stop)
    solver, model, engine, _ = make_newton(spec=newton, n_vars=nv)
    model.reservoir.mesh = SimpleNamespace(n_res_blocks=nb)
    physics = model.physics
    physics.nc, physics.n_ops, physics.sim_eps = ops.nc, ops.n_ops, sim_eps
    engine.n_solid = n_solid
    engine.X, engine.dX = X.ravel().copy(), dX.ravel().copy()
    engine.op_vals_arr = np.asarray(ov, float).ravel().copy()
    solver._corrections = solver.build_corrections()
    solver.apply_corrections()
    return solver, engine.dX.reshape(nb, nv)


def _set_phase(ov, ops, phase, x, rho, sat, first=0):
    """Phase compositions x (n_blocks x n_fluid, components from index ``first``) as
    operators."""
    flux = ops.FLUX_OP + phase * ops.ne + first
    ov[:, flux : flux + x.shape[1]] = x * rho[:, None]
    ov[:, ops.DENS_OP + phase], ov[:, ops.SAT_OP + phase] = rho, sat


# ------------------------------------------------------------- binary: the hydrate stop
HYDRATE = (["Aq", "V", "sI"], ["H2O", "CO2", "H"])  # state [p, z_H2O, z_CO2, T]


def _hydrate(rng, nb):
    """Aq and V present with Aq water-richer than V; updates on both sides of the dew
    point that keep the fluid amount positive."""
    ops = _operators(*HYDRATE)
    z_h = np.where(rng.random(nb) < 0.5, 1e-13, rng.uniform(0.0, 0.95, nb))
    f = 1.0 - z_h
    y_w = 10 ** rng.uniform(-4.0, np.log10(0.3), nb)
    x_w = rng.uniform(0.95, 1.0 - 1e-6, nb)
    w = np.where(rng.random(nb) < 0.7, rng.uniform(y_w, 1.0), rng.uniform(0.0, y_w))
    X = np.column_stack(
        [rng.uniform(10, 40, nb), f * w, f * (1 - w), rng.uniform(270, 330, nb)]
    )
    ov = np.zeros((nb, ops.n_ops))
    s_aq, rho_a, rho_v = (
        rng.uniform(*r, nb) for r in ((1e-8, 0.9), (30, 60), (0.1, 20))
    )
    _set_phase(ov, ops, 0, np.column_stack([x_w, 1 - x_w]), rho_a, s_aq)
    _set_phase(ov, ops, 1, np.column_stack([y_w, 1 - y_w]), rho_v, 1 - s_aq)
    w_new = np.where(
        rng.random(nb) < 0.5, rng.uniform(-0.2, y_w), rng.uniform(y_w, 1.0)
    )
    f_new = f * rng.uniform(0.8, 1.2, nb)
    dz = np.column_stack([X[:, 1] - f_new * w_new, X[:, 2] - f_new * (1 - w_new)])
    dX = np.column_stack([rng.normal(0, 1, nb), dz, rng.normal(0, 1, nb)])
    return ops, X, dX, ov, x_w, y_w


def _hydrate_stop(X, dX, ov, ops):
    """The dew-point stop of the hydrate model's HydrateNewton.update, on arrays."""
    rho_v = ov[:, ops.DENS_OP + 1]
    y = np.where(
        rho_v > 0, ov[:, ops.FLUX_OP + ops.ne] / np.maximum(rho_v, 1e-300), 0.0
    )
    y = y * (1 - 1e-3)
    zw, zc = X[:, 1], X[:, 2]
    nw, nc = zw - dX[:, 1], zc - dX[:, 2]
    cut = np.flatnonzero(
        (ov[:, ops.SAT_OP] > 0)
        & (zw > y * (zw + zc))
        & (nw < y * np.maximum(nw + nc, 0.0))
    )
    y, zw, zc, d = y[cut], zw[cut], zc[cut], dX[cut, 1:3]
    alpha = ((1 - y) * zw - y * zc) / ((1 - y) * d[:, 0] - y * d[:, 1])
    dX[cut, 1:3] *= np.clip(alpha, 0.0, 1.0)[:, None]
    return cut.size


def test_binary_dew_stop_reproduces_the_hydrate_stop_bitwise(make_newton):
    ops, X, dX, ov, x_w, y_w = _hydrate(np.random.default_rng(20261110), 50_000)
    expected = dX.copy()
    n_cut = _hydrate_stop(X, expected, ov, ops)
    # the hydrate stop has no presence threshold; H, held by neither phase, drops out
    boundary = phase_disappearance(ops, "Aq", "V", key="H2O", presence=None)
    solver, d = _stop(make_newton, ops, X, dX, ov, boundary)
    assert n_cut > 5000 and solver.status.n_phase_stops == n_cut
    assert np.array_equal(d, expected)
    # the default presence threshold leaves blocks with a trace of Aq to the full update
    nu = (X[:, 1] / X[:, 1:3].sum(axis=1) - y_w) / (x_w - y_w)
    solver, d = _stop(
        make_newton, ops, X, dX, ov, phase_disappearance(ops, "Aq", "V", key="H2O")
    )
    trace = nu <= 1e-6
    assert trace.any() and np.array_equal(d[~trace], expected[~trace])
    assert np.array_equal(d[trace], dX[trace])


@pytest.mark.parametrize("margin", [1e-3, -1e-3])
@pytest.mark.parametrize("key", ["H2O", None])
def test_signed_margin_lands_past_or_inside_the_boundary(make_newton, margin, key):
    ops, X, dX, ov, x_w, y_w = _hydrate(np.random.default_rng(7), 20_000)
    boundary = phase_disappearance(ops, "Aq", "V", key=key, margin=margin)
    solver, d = _stop(make_newton, ops, X, dX, ov, boundary, max_stops_per_cell=1)
    stopped = np.flatnonzero(np.any(d != dX, axis=1))
    assert stopped.size > 1000
    # pressure and temperature keep their update
    assert np.array_equal(d[:, [0, 3]], dX[:, [0, 3]])
    new = X[stopped, 1:3] - d[stopped, 1:3]
    nu = (new[:, 0] / new.sum(axis=1) - y_w[stopped]) / (x_w[stopped] - y_w[stopped])
    nu_target = -margin * y_w[stopped] / (x_w[stopped] - y_w[stopped])
    assert np.allclose(nu, nu_target, rtol=1e-6, atol=0)
    # past (Aq gone) or inside (Aq left)
    assert np.all(np.sign(nu) == -np.sign(margin))


def test_inside_landing_warns_without_a_stop_limit(make_newton):
    ops, X, dX, ov, *_ = _hydrate(np.random.default_rng(1), 100)
    boundary = phase_disappearance(ops, "Aq", "V", margin=-1e-3)
    with pytest.warns(RuntimeWarning, match="max_stops_per_cell"):
        _stop(make_newton, ops, X, dX, ov, boundary)


def test_binary_levers_give_the_same_boundary(make_newton):
    ops, X, dX, ov, *_ = _hydrate(np.random.default_rng(3), 20_000)
    levers = dict(key="H2O"), dict(key="CO2"), dict(lever="rr"), dict(lever="ls")
    results = []
    for kw in levers:
        boundary = phase_disappearance(ops, "Aq", "V", margin=0.0, **kw)
        results.append(_stop(make_newton, ops, X, dX, ov, boundary)[1])
    assert np.any(results[0] != dX)
    # equal up to round-off; the tie-line lever is the worst conditioned
    for d in results[1:]:
        assert np.allclose(d, results[0], rtol=1e-7, atol=1e-15)


@pytest.mark.parametrize("x_k", [0.5, 0.2])
@pytest.mark.parametrize("margin", [1e-3, -1e-3])
def test_tie_line_lever_margin_is_the_phase_fraction(make_newton, x_k, margin):
    # l_k = (x_j - x_k) . x_k is 0 for x_k = (0.5, 0.5): the margin is nu_j itself
    ops = _operators(["gas", "liq"], ["A", "B"], thermal=False)
    xj, xk = np.array([0.9, 0.1]), np.array([x_k, 1 - x_k])
    ov = np.zeros((1, ops.n_ops))
    one = np.ones(1)
    _set_phase(ov, ops, 1, xj[None], 50.0 * one, 0.5 * one)
    _set_phase(ov, ops, 0, xk[None], 5.0 * one, 0.5 * one)
    X, dX = np.array([[10.0, 0.7]]), np.array([[0.0, 0.7 - 0.1]])  # z_A to 0.1
    boundary = phase_disappearance(ops, "liq", "gas", lever="ls", margin=margin)
    solver, d = _stop(make_newton, ops, X, dX, ov, boundary, max_stops_per_cell=1)
    nu = (X[0, 1] - d[0, 1] - xk[0]) / (xj[0] - xk[0])
    assert solver.status.n_phase_stops == 1
    assert nu == pytest.approx(-margin, rel=1e-9)


@pytest.mark.parametrize("lever", ["key", "rr", "ls"])
def test_block_on_its_target_is_not_stopped_again(make_newton, lever):
    # without a presence test, a block stopped onto its target and driven across it
    # again on the same tie-line is left to the full update, not frozen by an alpha of
    # round-off
    ops, X, dX, ov, *_ = _hydrate(np.random.default_rng(9), 20_000)
    kw = dict(key="H2O") if lever == "key" else dict(lever=lever)
    boundary = phase_disappearance(ops, "Aq", "V", presence=None, **kw)
    solver, d = _stop(make_newton, ops, X, dX, ov, boundary)
    stopped = np.flatnonzero(np.any(d != dX, axis=1))
    assert stopped.size > 1000
    X2, dX2 = X[stopped].copy(), dX[stopped].copy()
    # from the landing, crossed again by the rest of the update
    X2[:, 1:3] -= d[stopped, 1:3]
    dX2[:, 1:3] -= d[stopped, 1:3]
    solver, d2 = _stop(make_newton, ops, X2, dX2, ov[stopped], boundary)
    assert solver.status.n_phase_stops == 0 and np.array_equal(d2, dX2)


def test_key_depleted_in_the_disappearing_phase_lands_on_its_target(make_newton):
    # CO2 is the key: its fluid fraction rises towards the vapour's as Aq disappears
    ops, X, dX, ov, x_w, y_w = _hydrate(np.random.default_rng(5), 20_000)
    boundary = phase_disappearance(ops, "Aq", "V", key="CO2")
    solver, d = _stop(make_newton, ops, X, dX, ov, boundary)
    stopped = np.flatnonzero(np.any(d != dX, axis=1))
    new = X[stopped, 1:3] - d[stopped, 1:3]
    assert stopped.size > 1000
    assert np.allclose(
        new[:, 1] / new.sum(axis=1), (1 - y_w[stopped]) * (1 + 1e-3), rtol=1e-9
    )


def test_remaining_phase_absent_and_traces_are_exempt(make_newton):
    ops = _operators(*HYDRATE)
    nb = 4
    X = np.tile([20.0, 0.5, 0.5, 300.0], (nb, 1))
    dX = np.tile([0.0, 0.49, -0.49, 0.0], (nb, 1))  # every block dried to w = 0.01
    ov = np.zeros((nb, ops.n_ops))
    x, y = np.tile([0.98, 0.02], (nb, 1)), np.tile([0.1, 0.9], (nb, 1))
    _set_phase(ov, ops, 0, x, np.full(nb, 50.0), np.full(nb, 0.1))
    _set_phase(ov, ops, 1, y, np.full(nb, 1.0), np.full(nb, 0.9))
    ov[1, ops.SAT_OP + 1] = 0.0  # V absent: no tie-line
    ov[2, ops.SAT_OP + 0] = 0.0  # Aq absent
    X[3, 1:3] = [0.1 + 0.88e-6 * 0.5, 0.9 - 0.88e-6 * 0.5]  # nu_Aq = 0.5e-6: a trace
    boundary = phase_disappearance(ops, "Aq", "V", key="H2O")
    solver, d = _stop(make_newton, ops, X, dX, ov, boundary)
    assert np.any(d[0] != dX[0]) and np.array_equal(d[1:], dX[1:])
    boundary = phase_disappearance(ops, "Aq", "V", presence=1e-7)
    solver, d = _stop(make_newton, ops, X, dX, ov, boundary)
    assert np.any(d[3] != dX[3])


def test_another_fluid_phase_exempts_a_block(make_newton):
    # Aq and V dry out in every block. A CO2-rich liquid L present in block 1 holds a
    # share of the H2O and CO2, which exempts it; the immobile sI of block 2 holds only
    # H, which neither Aq nor V holds (the molar hydrate formulation, np_sol = 0)
    ops = _operators(["Aq", "V", "L", "sI"], ["H2O", "CO2", "H"])
    nb, one = 3, np.ones(1)
    X = np.tile([20.0, 0.5, 0.45, 300.0], (nb, 1))  # z_H = 0.05
    dX = np.tile([0.0, 0.48, -0.48, 0.0], (nb, 1))  # to the water fraction 0.02 / 0.95
    ov = np.zeros((nb, ops.n_ops))
    aq, v = np.tile([0.98, 0.02, 0.0], (nb, 1)), np.tile([0.1, 0.9, 0.0], (nb, 1))
    _set_phase(ov, ops, 0, aq, np.full(nb, 50.0), np.full(nb, 0.3))
    _set_phase(ov, ops, 1, v, np.ones(nb), np.full(nb, 0.6))
    _set_phase(ov[1:2], ops, 2, np.array([[0.02, 0.98, 0.0]]), 20.0 * one, 0.1 * one)
    _set_phase(ov[2:3], ops, 3, np.array([[0.0, 0.0, 1.0]]), 40.0 * one, 0.1 * one)
    boundary = phase_disappearance(ops, "Aq", "V", key="H2O")
    solver, d = _stop(make_newton, ops, X, dX, ov, boundary)
    assert solver.status.n_phase_stops == 2 and np.array_equal(d[1], dX[1])
    new = X[[0, 2], 1:3] - d[[0, 2], 1:3]
    assert np.allclose(new[:, 0] / new.sum(axis=1), 0.1 * (1 - 1e-3), rtol=1e-12)


@pytest.mark.parametrize("face_tol, stopped", [(None, False), (0.0, True)])
def test_boundary_on_the_composition_floor_is_exempt(make_newton, face_tol, stopped):
    # a bone-dry vapour puts the dew point at z_H2O ~ 1e-12, on the floor (1e-10)
    ops = _operators(*HYDRATE)
    X, dX = np.array([[20.0, 0.5, 0.5, 300.0]]), np.array([[0.0, 0.5, -0.5, 0.0]])
    ov = np.zeros((1, ops.n_ops))
    one = np.ones(1)
    _set_phase(ov, ops, 0, np.array([[0.98, 0.02]]), 50.0 * one, 0.1 * one)
    _set_phase(ov, ops, 1, np.array([[1e-12, 1 - 1e-12]]), one, 0.9 * one)
    boundary = phase_disappearance(ops, "Aq", "V", key="H2O", face_tol=face_tol)
    solver, d = _stop(make_newton, ops, X, dX, ov, boundary, sim_eps=1e-11)
    assert solver.status.n_phase_stops == int(stopped)


# ---------------------------- ternary with a non-volatile component: Salt_dryout F4
# state [p, S_s, z_CO2, z_H2O], the fluid closure z_Ions = 1 - z_CO2 - z_H2O
SALT = (["gas", "wat", "sol"], ["NaCl", "CO2", "H2O", "Ions"])
F4_MAP = ([2, 3], [[1.0, 0.0], [0.0, 1.0], [-1.0, -1.0]], [0.0, 0.0, 1.0])


def _salt(nb=3):
    """Brine with dissolved CO2 and ions, ion-free gas and salt, whose saturation the
    Salt_dryout operators write too (a solid phase, which never exempts a block); the
    fluid FLUX entries follow the solid (offset 1)."""
    ops = _operators(*SALT, nc_sol=1, np_sol=1, thermal=False)
    ov = np.zeros((nb, ops.n_ops))
    gas = np.tile([0.98, 0.02, 0.0], (nb, 1))
    brine = np.tile([1.3e-3, 0.95, 0.0487], (nb, 1))
    _set_phase(ov, ops, 0, gas, np.full(nb, 0.56), np.full(nb, 0.1), first=1)
    _set_phase(ov, ops, 1, brine, np.full(nb, 55.0), np.full(nb, 0.9), first=1)
    ov[:, ops.SAT_OP + 2] = 0.05
    X = np.tile([15.3, 1e-4, 2.57e-3, 0.95], (nb, 1))
    dX = np.zeros_like(X)
    dX[:, 2] = 2.57e-3 - 1.2e-3  # the gas dissolves: z_CO2 to 1.2e-3, below x_CO2
    dX[:, 1] = 0.01  # a solid update that the stop leaves alone
    return ops, X, dX, ov


@pytest.mark.parametrize("state_map", [None, F4_MAP])
@pytest.mark.parametrize("margin", [1e-3, -1e-3])
def test_bubble_stop_with_solids_first(make_newton, state_map, margin):
    ops, X, dX, ov = _salt()
    kw = dict(key="CO2", margin=margin, state_map=state_map)
    boundary = phase_disappearance(ops, "gas", "wat", **kw)
    args = make_newton, ops, X, dX, ov, boundary
    solver, d = _stop(*args, n_solid=1, max_stops_per_cell=1)
    assert solver.phase_stop_variables == [2, 3] and solver.status.n_phase_stops == 3
    assert np.array_equal(d[:, :2], dX[:, :2])  # p and S_s keep their update
    z_co2 = X[:, 2] - d[:, 2]  # the fluid fractions sum to 1 in F4
    assert np.allclose(z_co2, 1.3e-3 * (1 - margin), rtol=1e-12)


@pytest.mark.parametrize("target", [0.02, 0.05])
def test_bubble_stop_lands_at_a_target_saturation(make_newton, target):
    # the iterate holds S_g = 0.113; the update would dissolve all the gas
    ops, X, dX, ov = _salt()
    boundary = phase_disappearance(ops, "gas", "wat", key="CO2", saturation=target)
    solver, d = _stop(
        make_newton, ops, X, dX, ov, boundary, n_solid=1, max_stops_per_cell=1
    )
    assert solver.status.n_phase_stops == 3
    nu = (X[:, 2] - d[:, 2] - 1.3e-3) / (0.98 - 1.3e-3)  # frozen-tie-line gas fraction
    s_g = nu / 0.56 / (nu / 0.56 + (1 - nu) / 55.0)
    assert np.allclose(s_g, target, rtol=1e-12)


def test_saturation_landing_warns_without_a_stop_limit(make_newton):
    ops, X, dX, ov = _salt()
    boundary = phase_disappearance(ops, "gas", "wat", key="CO2", saturation=0.02)
    with pytest.warns(RuntimeWarning, match="max_stops_per_cell"):
        _stop(make_newton, ops, X, dX, ov, boundary, n_solid=1)


def test_explicit_and_default_solids_first_maps_agree_bitwise(make_newton):
    ops, X, dX, ov = _salt()
    d0, d1 = (
        _stop(make_newton, ops, X, dX, ov, b, n_solid=1)[1]
        for b in (
            phase_disappearance(ops, "gas", "wat", state_map=m) for m in (None, F4_MAP)
        )
    )
    assert np.any(d0 != dX) and np.array_equal(d0, d1)


@pytest.mark.parametrize("margin", [1e-3, -1e-3])
@pytest.mark.parametrize(
    "kw", [dict(key="H2O"), dict(key="Ions"), {}, dict(lever="rr"), dict(lever="ls")]
)
def test_brine_holding_ions_never_disappears(make_newton, kw, margin):
    # the gas holds no ions, so the brine disappears only with them: on the floor, also
    # for a target inside the two-phase region
    ops, X, dX, ov = _salt()
    dX[:, 3] = 0.95 - 0.02  # dry the water to 0.02, far past its dew point
    boundary = phase_disappearance(ops, "wat", "gas", margin=margin, **kw)
    solver, d = _stop(
        make_newton, ops, X, dX, ov, boundary, n_solid=1, max_stops_per_cell=1
    )
    assert solver.status.n_phase_stops == 0 and np.array_equal(d, dX)


def test_solids_last_leave_the_solid_out_of_the_fluid(make_newton):
    # components [CO2, H2O, CaCO3] with the solid last (nc_sol = 1): n = (z_CO2, z_H2O)
    ops = _operators(
        ["gas", "aq", "sol"], ["CO2", "H2O", "CaCO3"], nc_sol=1, np_sol=1, thermal=False
    )
    X = np.array([[50.0, 0.3, 0.3]])  # z_CaCO3 = 0.4: fluid CO2 fraction 0.5
    # to 0.005 / 0.6, below x_CO2 = 0.02 of the brine
    dX = np.array([[0.0, 0.295, -0.295]])
    ov = np.zeros((1, ops.n_ops))
    _set_phase(ov, ops, 0, np.array([[0.9, 0.1]]), np.array([5.0]), np.array([0.5]))
    _set_phase(ov, ops, 1, np.array([[0.02, 0.98]]), np.array([50.0]), np.array([0.5]))
    boundary = phase_disappearance(ops, "gas", "aq", key="CO2")
    solver, d = _stop(make_newton, ops, X, dX, ov, boundary)
    new = X[0, 1:] - d[0, 1:]
    assert solver.phase_stop_variables == [1, 2]
    assert new[0] / new.sum() == pytest.approx(0.02 * (1 - 1e-3), rel=1e-12)


def test_rr_lever_lands_on_the_frozen_k_boundary(make_newton):
    # constant K = y / x = (4, 2, 0.1) for CO2, C1, H2O: the aqueous phase dries out
    # where sum_c z_c / K_c = 1 - margin
    ops = _operators(["gas", "aqueous"], ["CO2", "C1", "H2O"], thermal=False)
    K, x = np.array([4.0, 2.0, 0.1]), np.array([0.1, 0.15, 0.75])
    y = K * x / (K * x).sum()
    K = y / x
    ov = np.zeros((1, ops.n_ops))
    _set_phase(ov, ops, 0, y[None], np.array([5.0]), np.array([0.5]))
    _set_phase(ov, ops, 1, x[None], np.array([50.0]), np.array([0.5]))
    # from the middle of the tie-line to past the dew point
    z, z_new = 0.5 * (x + y), 1.1 * y - 0.1 * x
    X, dX = np.array([[100.0, *z[:2]]]), np.array([[0.0, *(z - z_new)[:2]]])
    boundary = phase_disappearance(ops, "aqueous", "gas", lever="rr")
    solver, d = _stop(make_newton, ops, X, dX, ov, boundary)
    land = X[0, 1:] - d[0, 1:]
    land = np.append(land, 1 - land.sum())
    assert solver.status.n_phase_stops == 1
    assert (land / K).sum() == pytest.approx(1 - 1e-3, rel=1e-12)


def test_state_columns_must_be_scaled(make_newton):
    ops, X, dX, ov, *_ = _hydrate(np.random.default_rng(2), 10)
    boundary = phase_disappearance(ops, "Aq", "V")
    # caught by build_corrections (the fluid group) before the boundary's own check
    with pytest.raises(ValueError, match="all or none of the fluid"):
        _stop(make_newton, ops, X, dX, ov, boundary, variables=[1])


def test_log_transformed_compositions_are_refused(make_newton):
    ops, X, dX, ov, *_ = _hydrate(np.random.default_rng(2), 10)
    boundary = phase_disappearance(ops, "Aq", "V")
    with pytest.raises(ValueError, match="log_transform"):
        _stop(make_newton, ops, X, dX, ov, boundary, chop=ChopSpec(log_transform=True))


@pytest.mark.parametrize(
    "kw, error",
    [
        (dict(phase="L"), ValueError),
        (dict(remaining="Aq"), ValueError),
        (dict(phase=1.0), TypeError),
        (dict(lever="newton"), ValueError),
        (dict(lever="rr", key="H2O"), ValueError),
        (dict(margin=1.0), ValueError),
        (dict(margin=float("nan")), ValueError),
        (dict(saturation=0.0), ValueError),
        (dict(saturation=1.0), ValueError),
        (dict(presence=-1.0), ValueError),
        (dict(face_tol=float("nan")), ValueError),
        (dict(components=["H2O", "N2"]), ValueError),
    ],
)
def test_factory_validation(kw, error):
    ops = _operators(*HYDRATE)
    with pytest.raises(error):
        phase_disappearance(ops, **{"phase": "Aq", "remaining": "V", **kw})


@pytest.mark.parametrize(
    "kw",
    [
        # not one of the fluid components
        dict(key="H"),
        # one row for two fluid components
        dict(state_map=([1, 2], [[1.0, 0.0]], None)),
    ],
)
def test_layout_validation(make_newton, kw):
    ops, X, dX, ov, *_ = _hydrate(np.random.default_rng(2), 10)
    boundary = phase_disappearance(ops, "Aq", "V", components=["H2O", "CO2"], **kw)
    with pytest.raises(ValueError):
        _stop(make_newton, ops, X, dX, ov, boundary)


# ------------------------------------------------------------------ real CPU engine
MODEL = Path(__file__).resolve().parents[1] / "models" / "2ph_comp" / "model.py"


def _model_module():
    """models/2ph_comp/model.py, or a skip without the compiled solver registry."""
    solvers = pytest.importorskip("darts.linear_solvers")
    if not getattr(solvers, "_have_compiled_solvers", False):
        pytest.skip("open-source solver registry not available in this build")
    spec = importlib.util.spec_from_file_location("phase_stop_2ph_comp_model", MODEL)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def ternary(tmp_path_factory):
    """models/2ph_comp (CO2, C1, H2O; gas, aqueous; no solids) on a real CPU engine,
    whose host state and operators the tests overwrite."""
    module = _model_module()
    with pytest.MonkeyPatch.context() as mp:
        mp.chdir(tmp_path_factory.mktemp("ternary"))
        m = module.Model()
        m.init()
        yield m


GAS, AQ = np.array([0.6, 0.35, 0.05]), np.array([0.02, 0.003, 0.977])


def _ternary_updates(m, starts, ends, two_phase):
    """Blocks 0, 1, ... from compositions ``starts`` to ``ends`` (the others keep their
    state), the GAS-AQ tie-line where ``two_phase``; returns X and dX views."""
    ph, engine = m.physics, m.physics.engine
    nb, nv, n_ops = m.reservoir.mesh.n_res_blocks, ph.n_vars, ph.n_ops
    ops = next(iter(ph.reservoir_operators.values()))
    ov = np.asarray(engine.op_vals_arr)[: nb * n_ops].reshape(nb, n_ops)
    ov[:] = 0.0
    k = np.flatnonzero(two_phase)
    for p, x, rho in ((0, GAS, 100.0), (1, AQ, 600.0)):
        ov[k, ops.FLUX_OP + p * ops.ne : ops.FLUX_OP + p * ops.ne + 3] = x * rho
        ov[k, ops.DENS_OP + p], ov[k, ops.SAT_OP + p] = rho, 0.5
    np.asarray(engine.dX)[:] = 0.0
    X = np.asarray(engine.X)[: nb * nv].reshape(nb, nv)
    dX = np.asarray(engine.dX)[: nb * nv].reshape(nb, nv)
    starts, ends = np.atleast_2d(starts), np.atleast_2d(ends)
    X[: len(starts), 1:] = starts[:, :2]
    dX[: len(starts), 1:] = starts[:, :2] - ends[:, :2]
    return X, dX


@pytest.mark.filterwarnings("ignore:phase_disappearance with margin < 0")
@pytest.mark.parametrize("margin", [1e-3, -1e-3])
def test_landing_off_the_simplex_is_stopped_again_inside(ternary, margin):
    """The aqueous phase dries out (key H2O). The straight paths of blocks 0 and 2
    drive C1 (0.18, a trace of 1e-6) negative before the target, so the composition
    correction moves their landings and they are stopped again on the corrected
    update; block 1 stays inside the simplex and keeps the plain stop."""
    spec, solver = ternary.nonlinear_solver.spec, ternary.nonlinear_solver
    spec.chop.mode = None
    spec.phase_stop = PhaseStopSpec(
        boundary=phase_disappearance(
            ternary.physics, "aqueous", "gas", key="H2O", margin=margin
        )
    )
    mid = 0.5 * (GAS + AQ)
    starts = [mid, mid, [mid[0] + mid[1] - 1e-6, 1e-6, mid[2]]]
    ends = [[0.97, -0.01, 0.04], [0.91, 0.05, 0.04], [0.96 + 9e-6, -9e-6, 0.04]]
    X, dX = _ternary_updates(ternary, starts, ends, [True] * 3)
    raw = dX[:3].copy()
    solver._corrections = solver.build_corrections()
    solver.correct_phase_stop()
    alone = dX[:3].copy()
    dX[:3], solver.status.n_phase_stops = raw, 0
    solver.apply_corrections()
    z = X[:3, 1:] - dX[:3, 1:]
    z = np.column_stack([z, 1 - z.sum(axis=1)])
    assert solver.status.n_phase_stops == 3
    assert np.allclose(z[:, 2] / GAS[2], 1 - margin, rtol=1e-12, atol=0)
    assert np.all(z >= 1e-8)  # inside the simplex, at most on its floor
    assert np.array_equal(dX[1], alone[1]) and not np.array_equal(dX[0], alone[0])


@pytest.mark.parametrize("factor", [0.1, 0.45])
def test_global_chop_without_solids_gives_the_smaller_factor(ternary, factor):
    """The global chop scales all of dX by gamma = factor / 0.5 (block 1, single-phase,
    changes z_CO2 by half). The stop follows it, so the drying block 0 gets
    min(alpha, gamma) of its update, on its target when alpha is the smaller."""
    spec, solver = ternary.nonlinear_solver.spec, ternary.nonlinear_solver
    spec.chop.mode, spec.chop.factor = "global", factor
    spec.sync_to_engine(ternary.physics.engine)
    spec.phase_stop = PhaseStopSpec(
        boundary=phase_disappearance(ternary.physics, "aqueous", "gas", key="H2O")
    )
    near = 0.05 * AQ + 0.95 * GAS  # the aqueous phase almost dried out
    starts, ends = [near, [0.2, 0.3, 0.5]], [[0.62, 0.34, 0.04], [0.1, 0.3, 0.6]]
    X, dX = _ternary_updates(ternary, starts, ends, [True, False])
    raw = dX[:2].copy()
    solver._corrections = solver.build_corrections()
    solver.status.n_phase_stops = 0
    solver.apply_corrections()
    alpha = (near[2] - 0.999 * GAS[2]) / (near[2] - 0.04)
    gamma = factor / 0.5
    assert np.allclose(dX[0], min(alpha, gamma) * raw[0], rtol=1e-12, atol=0)
    assert np.allclose(dX[1], gamma * raw[1], rtol=1e-12, atol=0)
    assert solver.status.n_phase_stops == int(alpha < gamma)


def _counting_stops(solver, count):
    """``solver.run_timestep`` that appends the phase stops of each attempt to count."""
    run_timestep = solver.run_timestep

    def counting(dt, t, verbose=None):
        converged = run_timestep(dt, t, verbose)
        count.append(solver.status.n_phase_stops)
        return converged

    return counting


def test_dew_and_bubble_stops_keep_the_converged_state(tmp_path, monkeypatch):
    """models/2ph_comp (CO2-C1-H2O, constant K): gas appears ahead of the injected CO2
    and the aqueous phase dries out behind it. Frozen-K stops of both phases change the
    Newton path in some blocks, not the converged state (Newton tolerance 1e-6, 200
    days)."""
    module = _model_module()
    monkeypatch.chdir(tmp_path)

    class Run(module.Model):
        def __init__(self, stop):
            self.stop = stop
            super().__init__()

        def set_solver(self):
            super().set_solver()
            self.nonlinear_solver.spec.tolerance = 1e-6
            if self.stop:
                self.nonlinear_solver.spec.phase_stop = PhaseStopSpec(
                    boundary=[
                        phase_disappearance(self.physics, "aqueous", "gas", lever="rr"),
                        phase_disappearance(self.physics, "gas", "aqueous", lever="rr"),
                    ]
                )

    states, stops = [], []
    for stop in (False, True):
        m = Run(stop)
        m.init()
        m.set_output(
            output_folder=str(tmp_path / f"out_{stop}"),
            save_initial=False,
            verbose=False,
        )
        solver, count = m.nonlinear_solver, []
        solver.run_timestep = _counting_stops(solver, count)
        m.run(200, verbose=False)
        assert solver.stats.n_timesteps_wasted == 0
        nb = m.reservoir.mesh.n_res_blocks
        states.append(np.asarray(m.physics.engine.X)[: nb * 3].reshape(nb, 3).copy())
        stops.append(sum(count))
    assert stops[0] == 0 and stops[1] > 10
    diff = np.abs(states[1] - states[0]).max(axis=0)
    assert diff[0] < 1e-4 and diff[1:].max() < 1e-3  # bar; mole fractions
