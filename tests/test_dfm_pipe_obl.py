"""
A DFM pipe with prop_eval_method='OBL' on the CI model
models/dfm_well/2ph_2comp_isothermal_dfm_vertical_well_vs_olga (CO2 and water, 20 segments, one property container)
over its first 25 timesteps, in which gas enters the pipe: every Newton iteration takes the segment saturations and
densities from the engine's well operators, which equal those of property_itor[0] at the same states bit for bit;
property_itor[0] gives the properties at Xn of the first timestep and at the accepted states, in no iteration, and
outside an assembly at the states it is given; the derivatives the pipe takes are those of the interpolant; and the
run, also with diff_method='numerical', is that of a pipe that interpolates property_itor[0] in every iteration, bit
for bit. The U-shaped CI model, of one fluid component without mass fractions in its output_props, runs with mass
fractions 1, while CO2 and water need them. An incipient liquid lighter than the gas at an interface does not slip,
with every drift-flux closure.
"""

import importlib.util
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

from darts.engines import index_vector, redirect_darts_output, value_vector
from darts.pipes.pipe import Pipe

MODELS = Path(__file__).resolve().parents[1] / "models" / "dfm_well"
MODEL = MODELS / "2ph_2comp_isothermal_dfm_vertical_well_vs_olga"
U_SHAPED = MODELS / "1ph_1comp_u_shaped_well"
STEPS = 25  # gas enters the pipe in the 15th


class _Done(Exception):
    """Ends a run after its last timestep."""


def load(path, patch):
    """Import the Python file path as the module of its name, which sys.modules holds for the test."""
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    patch.setitem(sys.modules, path.stem, module)
    spec.loader.exec_module(module)
    return module


def run(
    work,
    patch,
    engine_ops=True,
    iteration=None,
    accepted=None,
    steps=STEPS,
    model=MODEL,
    before_init=None,
    **pipe_kw,
):
    """
    Run a model for `steps` timesteps with prop_eval_method='OBL' and the Pipe keywords pipe_kw, and call
    iteration(model, pipe) after every evaluation of the pipe, accepted(model, pipe) after every accepted timestep.

    :param engine_ops: False: the pipe interpolates property_itor[0] in every iteration
    :param before_init: called with the model before its init()
    :return: Velocities and their derivatives of every assembly, the model and its pipe
    """
    shutil.copytree(model, work, ignore=shutil.ignore_patterns("ref"))
    patch.chdir(work)
    init, evaluate = Pipe.__init__, Pipe.eval_phase_vels

    def obl_init(pipe, *args, **kw):
        init(pipe, *args, **kw | dict(prop_eval_method="OBL", **pipe_kw))

    def evaluate_itor(pipe, *args, **kw):
        return evaluate(pipe, *args, **kw | dict(engine_ops=False))

    patch.setattr(Pipe, "__init__", obl_init)
    if not engine_ops:
        patch.setattr(Pipe, "eval_phase_vels", evaluate_itor)
    module = load(work / "model.py", patch)
    redirect_darts_output("run.log")
    m = module.Model()
    if before_init is not None:
        before_init(m)
    m.init(platform="cpu")
    m.set_output(save_initial=False)
    w, calls, n_steps = m.reservoir.wells[0], [], [0]
    pipe = m.wells[w.name]
    update, after = m.update_dfm_well_vels_and_ders, m.after_converged_timestep

    def update_dfm_well_vels_and_ders(*args):
        update(*args)
        calls.append(np.concatenate([w.phases_vels, w.phases_vels_ders]))
        if iteration:
            iteration(m, pipe)

    def after_converged_timestep():
        after()
        if accepted:
            accepted(m, pipe)
        n_steps[0] += 1
        if n_steps[0] == steps:
            raise _Done

    m.update_dfm_well_vels_and_ders = update_dfm_well_vels_and_ders
    m.after_converged_timestep = after_converged_timestep
    with pytest.raises(_Done):
        m.run(save_well_data=False, save_reservoir_data=False, verbose=0)
    return calls, m, pipe


def states(m, pipe, name="X"):
    """Segment states of the pipe in the engine's X or Xn, (num_segments, n_vars)."""
    X = np.asarray(getattr(m.physics.engine, name)).reshape(-1, m.physics.n_vars)
    start = m.reservoir.wells[0].well_head_idx
    return X[start : start + pipe.geometry.num_segments].copy()


def interpolate(itor, X, n_ops):
    """Values (n, n_ops) and derivatives (n, n_ops, n_dims) of an interpolator at the states X (n, n_dims)."""
    n, nd = X.shape
    values = value_vector(np.zeros(n * n_ops))
    ders = value_vector(np.zeros(n * n_ops * nd))
    blocks = index_vector(np.arange(n, dtype=np.int32))
    itor.evaluate_with_derivatives(value_vector(X.ravel()), blocks, values, ders)
    return np.asarray(values).reshape(n, n_ops), np.asarray(ders).reshape(n, n_ops, nd)


def output_props(m, X):
    """Output properties of property_itor[0] at the states X, by name."""
    values = interpolate(m.physics.property_itor[0], X, m.physics.n_ops)[0]
    names = m.physics.property_operators[0].props_idx
    return {name: values[:, i] for name, i in names.items()}


def assert_interpolated(m, X, phase_props):
    """The phase properties [xG_mass, xL_mass, sG, sL, rhoG, rhoL, muG, muL] of a pipe (mu in Pa.s) are those of
    property_itor[0] at the states X, bit for bit."""
    props = output_props(m, X)
    xG, xL, sG, sL, rhoG, rhoL, muG, muL = phase_props
    for name, value in dict(sG=sG, sL=sL, rhoG=rhoG, rhoL=rhoL).items():
        assert value.tobytes() == props[name].tobytes(), name
    for phase, x, mu in (("G", xG, muG), ("L", xL, muL)):
        assert mu.tobytes() == (props[f"mu{phase}"] * 1e-3).tobytes(), phase
        keys = [f"x{c}_in_{phase}_mass" for c in m.physics.components]
        assert x.tobytes() == np.column_stack([props[k] for k in keys]).tobytes()


def used_ops(m, pipe):
    """Indices of the operators of the pipe's sG, sL, rhoG, rhoL and p."""
    ops, gas, liquid = m.physics.reservoir_operators[0], pipe.g_idx, pipe.l_idx
    s, rho = ops.SAT_OP, ops.GRAV_OP
    return dict(
        sG=s + gas, sL=s + liquid, rhoG=rho + gas, rhoL=rho + liquid, p=ops.PRES_OP
    )


def test_iteration_values(tmp_path, monkeypatch):
    """sG, sL, rhoG and rhoL of every iteration are the values of the engine's well operators of the pipe blocks and
    of property_itor[0] at their states; the properties at time level n and those of an accepted state are those of
    property_itor[0] at Xn and at that state, the only states at which the pipe interpolates it."""
    two_phase, interpolations, obl_props = [], [], Pipe._obl_phase_props

    def iteration(m, pipe):
        start, n = m.reservoir.wells[0].well_head_idx, pipe.geometry.num_segments
        vals = np.asarray(m.physics.engine.op_vals_arr).reshape(-1, m.physics.n_ops)
        vals, ops = vals[start : start + n], used_ops(m, pipe)
        props = output_props(m, states(m, pipe))
        _, _, sG, sL, rhoG, rhoL, _, _ = pipe.iter_phases_props
        for name, value in dict(sG=sG, sL=sL, rhoG=rhoG, rhoL=rhoL).items():
            assert value.tobytes() == vals[:, ops[name]].tobytes(), name
            assert value.tobytes() == props[name].tobytes(), name
        assert_interpolated(m, states(m, pipe, "Xn"), pipe.iter_phases_props0)
        two_phase.append(np.sum((sG > 0) & (sL > 0)))

    def accepted(m, pipe):
        assert_interpolated(m, states(m, pipe), pipe.iter_phases_props)

    monkeypatch.setattr(
        Pipe, "_obl_phase_props", lambda *a: interpolations.append(1) or obl_props(*a)
    )
    run(tmp_path / "run", monkeypatch, iteration=iteration, accepted=accepted)
    assert len(two_phase) > STEPS and sum(two_phase) > 0
    assert len(interpolations) == 1 + STEPS  # Xn of the first timestep, accepted states


def test_derivatives_of_interpolant(tmp_path, monkeypatch):
    """The derivatives that the pipe takes from the engine at the final state are those of the well interpolator,
    and equal central differences of its values inside the OBL cell of every segment state: within a cell, the
    multilinear interpolant is linear along each axis."""
    _, m, pipe = run(tmp_path / "run", monkeypatch)
    itor, n_ops = m.physics.acc_flux_w_itor, m.physics.n_ops
    X, ops = states(m, pipe), used_ops(m, pipe)
    values, ders = interpolate(itor, X, n_ops)
    for op in ops.values():
        assert pipe._get_local_op_derivatives(op).tobytes() == ders[:, op].tobytes()
    axes_step = np.array(m.physics.axes_step)
    cell = (X - np.array(m.physics.axes_origin)) / axes_step
    frac = cell - np.floor(cell)  # position in the cell along each axis
    inside = (frac > 0.01) & (frac < 0.99)  # the steps stay well above round-off
    h = np.minimum(frac, 1 - frac) * axes_step / 2
    two_phase = (values[:, ops["sG"]] > 0) & (values[:, ops["sL"]] > 0)
    assert np.any(two_phase[:, None] & inside)
    for k in range(X.shape[1]):
        rows = inside[:, k]
        dx = np.zeros_like(X[rows])
        dx[:, k] = h[rows, k]
        plus = interpolate(itor, X[rows] + dx, n_ops)[0]
        minus = interpolate(itor, X[rows] - dx, n_ops)[0]
        for name, op in ops.items():
            fd = (plus[:, op] - minus[:, op]) / (2 * h[rows, k])
            # round-off of the differences: some ulps of the largest value, over the step
            ulps = 64 * np.finfo(float).eps * np.abs(values[:, op]).max()
            tol = 1e-9 * np.abs(fd) + ulps / h[rows, k]
            assert np.all(np.abs(ders[rows, op, k] - fd) <= tol), (name, k)


@pytest.mark.parametrize("diff_method, steps", [("OBL", STEPS), ("numerical", 3)])
def test_equals_interpolation_in_every_iteration(
    tmp_path, monkeypatch, diff_method, steps
):
    """The velocities and their derivatives of every assembly and the final state equal, bit for bit, those of a
    pipe that interpolates property_itor[0] in every iteration (engine_ops=False), as the pipe does anyway with
    diff_method='numerical'."""
    runs = {}
    for engine_ops in (True, False):
        with monkeypatch.context() as patch:
            work = tmp_path / str(engine_ops)
            calls, m, _ = run(
                work, patch, engine_ops, steps=steps, diff_method=diff_method
            )
            runs[engine_ops] = calls, np.array(m.physics.engine.X)
    (calls, x), (reference, x_reference) = runs[True], runs[False]
    assert len(calls) == len(reference) > steps
    for k, (call, expected) in enumerate(zip(calls, reference, strict=True)):
        assert call.tobytes() == expected.tobytes(), k
    assert x.tobytes() == x_reference.tobytes()


def test_interpolation_outside_assembly(tmp_path, monkeypatch):
    """Outside an assembly, as in the velocity replay of save_dfm_well_props, the pipe takes its properties from
    property_itor[0] at the states it is given, not from the engine's operator values or its last assembly."""
    _, m, pipe = run(tmp_path / "run", monkeypatch, steps=3)
    X = pipe.initial_conditions.initial_conditions_vector
    pipe.reset_pipe_state()
    pipe.eval_phase_vels(X, X, dt=1e-5, simulation_time=0.0, iter_counter=0, flag=1)
    pipe.accept_pipe_state()
    assert_interpolated(m, X.reshape(-1, m.physics.n_vars), pipe.iter_phases_props)


def test_single_component_without_mass_fractions(tmp_path, monkeypatch):
    """The U-shaped CI model of water, with the x<component>_in_<phase>_mass of its output_props removed, runs with
    'OBL' and mass fractions 1."""
    load(U_SHAPED / "completion.py", monkeypatch)

    def drop_mass_fractions(m):
        props = m.physics.property_containers[0].output_props
        for key in [k for k in props if k.endswith("_mass")]:
            del props[key]

    _, m, pipe = run(
        tmp_path / "run",
        monkeypatch,
        steps=3,
        model=U_SHAPED,
        before_init=drop_mass_fractions,
    )
    pc = m.physics.property_containers[0]
    assert pc.nc_fl == 1 and not any(key.endswith("_mass") for key in pc.output_props)
    xG, xL = pipe.iter_phases_props[:2]
    assert np.all(xG == 1) and np.all(xL == 1)


def test_several_components_need_mass_fractions(tmp_path, monkeypatch):
    """Mass fractions default to 1 for one fluid component only: without x<component>_in_<phase>_mass in the
    output_props, the interpolation for CO2 and water fails, and a new 'OBL' pipe names the missing keys."""
    _, m, pipe = run(tmp_path / "run", monkeypatch, steps=1)
    pc = m.physics.property_containers[0]
    props = {k: v for k, v in pc.output_props.items() if not k.endswith("_mass")}
    monkeypatch.setattr(pc, "output_props", props)
    with pytest.raises(KeyError):
        pipe._obl_phase_props(states(m, pipe).ravel())
    with pytest.raises(ValueError, match="xCO2_in_G_mass"):
        Pipe(pipe.name, pipe.geometry, m.physics, m.reservoir, pipe.initial_conditions)


@pytest.mark.parametrize("closure", Pipe.supported_drift_flux_models)
@pytest.mark.parametrize(
    "state", [(1 - 1e-6, 1e-6, 128.3, 95.2), (1e-6, 1 - 1e-6, -1.0, 995.0)]
)
def test_incipient_phase_without_slip(tmp_path, monkeypatch, closure, state):
    """At an interface whose segments hold gas and an incipient liquid lighter than the gas at the previous time
    level, or an incipient gas of a non-positive density, as OBL interpolation can give next to a phase boundary,
    the phases do not slip (profile parameter 1, no drift velocity), and the velocities and their derivatives of the
    next assembly are finite."""
    _, m, pipe = run(tmp_path / "run", monkeypatch, steps=1, drift_flux_model=closure)
    _, _, sG, sL, rhoG, rhoL, _, _ = pipe._accepted_pipe_state["iter_phases_props"]
    face = slice(9, 11)  # the segments of interface 9
    sG[face], sL[face], rhoG[face], rhoL[face] = state
    X = states(m, pipe).ravel()
    vels, ders = pipe.eval_phase_vels_and_ders(X, X, 1e-5, m.physics.engine.t, 0)
    assert np.all(np.isfinite(vels)) and np.all(np.isfinite(ders))
    assert (pipe.C00[9], pipe.vD0[9]) == (1, 0)
