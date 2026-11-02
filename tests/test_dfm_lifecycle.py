"""
Lifecycle of DFM pipes on the vertical model of ``models/dfm_well``: the lagged terms
of a timestep attempt, the staged accept of a converged timestep, and the arithmetic of
a Newton iteration. States are compared on raw bits.
"""

import os
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("darts.engines")

DT = 1 / 86400  # day
OFF = dict(save_well_data=False, save_well_data_after_run=False, verbose=0)
OFF.update(save_reservoir_data=False)
LEGACY = dict(prop_eval_method="direct", backend="legacy")
NATIVE = dict(prop_eval_method="OBL", backend="native")
PYTHON = dict(prop_eval_method="OBL", backend="python")
BACKENDS = pytest.mark.parametrize(
    "pipe_kw", [LEGACY, NATIVE], ids=["legacy", "native"]
)
LAGGED = (
    "iter_phases_props0",
    "iter_phases_props0_face",
    "velocities0",
    "rhoM0_face",
    "C00",
    "vD0",
    "w0",
    "S_m",
)


def raw(x):
    """Raw bytes, dtype and shape of an array or number, or of a nested list of them."""
    if isinstance(x, list | tuple):
        return b"|".join(raw(v) for v in x)
    a = np.asarray(x)
    return f"{a.dtype.str}{a.shape}".encode() + a.tobytes()


def lagged(pipe):
    return {name: raw(getattr(pipe, name)) for name in LAGGED}


def accepted(pipe):
    return raw(list(pipe._accepted_pipe_state.values()))


def one_ulp_off(segment_props):
    """segment_props with rhoG one ulp off the GRAV operator."""

    def shifted(x):
        props, liquids = segment_props(x)
        props[4] = np.nextafter(props[4], np.inf)
        return props, liquids

    return shifted


def dfm_well(m):
    """The DFM well, its pipe and its slices of engine.Xn and engine.X (views)."""
    w, nv, e = m.reservoir.wells[0], m.physics.n_vars, m.physics.engine
    a, b = w.well_head_idx * nv, (w.well_head_idx + w.num_segments) * nv
    return w, m.wells[w.name], np.asarray(e.Xn)[a:b], np.asarray(e.X)[a:b]


def test_begin_attempt_is_idempotent(dfm_model):
    m = dfm_model(60 / 86400)
    _, pipe, xn, _ = dfm_well(m)
    pipe.begin_attempt(xn, DT, m.physics.engine.t)
    first = lagged(pipe)
    pipe.begin_attempt(xn, DT, m.physics.engine.t)
    assert lagged(pipe) == first


def test_later_iterations_keep_the_lagged_terms(dfm_model):
    """Iterations >= 1, which a line-search trial passes too, evaluate the velocities
    at their state with the lagged terms of iteration 0."""
    m = dfm_model(60 / 86400, **LEGACY)
    e = m.physics.engine
    _, pipe, _, x = dfm_well(m)
    m.assemble_dfm_linear_system(DT, e.t, 0)
    first, vG = lagged(pipe), raw(pipe.vG)
    x[0 :: m.physics.n_vars] += 0.1  # bar
    m.assemble_dfm_linear_system(DT, e.t, 1)
    assert lagged(pipe) == first
    assert raw(pipe.vG) != vG


@BACKENDS
def test_failed_attempt_keeps_the_accepted_state(dfm_model, pipe_kw):
    from darts.nonlinear_solvers import RecoverableEvaluationError

    m = dfm_model(60 / 86400, **pipe_kw)
    e, spec = m.physics.engine, m.nonlinear_solver.spec
    _, pipe, _, _ = dfm_well(m)
    state, epoch = accepted(pipe), e.n_accepted_steps

    def fail(solver, dt, t, iteration):
        raise RecoverableEvaluationError("forced failure")

    spec.pre_routines.append(fail)
    assert not m.run_timestep(DT, e.t)
    assert (accepted(pipe), e.n_accepted_steps) == (state, epoch)
    failed = lagged(pipe)
    spec.pre_routines.remove(fail)
    assert m.run_timestep(DT, e.t)
    assert lagged(pipe) == failed  # the retry starts from the same accepted state
    assert e.n_accepted_steps == epoch + 1


def test_failing_accept_evaluation_cuts_the_step(dfm_model):
    from darts.nonlinear_solvers import RecoverableEvaluationError

    m = dfm_model(60 / 86400)
    e = m.physics.engine
    _, pipe, xn, x = dfm_well(m)
    state, epoch = accepted(pipe), e.n_accepted_steps

    def stage_accept(X_dfm_well):
        raise RecoverableEvaluationError("flash failed at the converged state")

    pipe.stage_accept = stage_accept
    assert not m.run_timestep(DT, e.t)
    assert "flash failed" in m.nonlinear_solver.status.divergence_reason
    assert (accepted(pipe), e.n_accepted_steps) == (state, epoch)
    assert raw(x) == raw(xn)  # the engine rolled back
    del pipe.stage_accept
    assert m.run_timestep(DT, e.t)
    assert e.n_accepted_steps == epoch + 1


def test_failed_property_interpolation_cuts_the_step(dfm_model):
    """A negative status of the property interpolator fails the attempt, instead of
    accepting the zero-filled segment properties."""
    m = dfm_model(60 / 86400)
    e, itors = m.physics.engine, m.physics.property_itor
    _, pipe, _, _ = dfm_well(m)
    state, epoch, itor = accepted(pipe), e.n_accepted_steps, itors[0]
    itors[0] = SimpleNamespace(evaluate_with_derivatives=lambda *args: -1)
    assert not m.run_timestep(DT, e.t)
    assert "property interpolation" in m.nonlinear_solver.status.divergence_reason
    assert (accepted(pipe), e.n_accepted_steps) == (state, epoch)
    itors[0] = itor
    assert m.run_timestep(DT, e.t)
    assert e.n_accepted_steps == epoch + 1


@BACKENDS
def test_run_timestep_loop_accepts_each_step(dfm_model, pipe_kw):
    """A script that calls run_timestep() directly starts each timestep from the one
    before."""
    m = dfm_model(60 / 86400, **pipe_kw)
    e = m.physics.engine
    _, pipe, _, _ = dfm_well(m)
    last = pipe._accepted_pipe_state
    for _ in range(3):
        epoch = e.n_accepted_steps
        assert m.run_timestep(DT, e.t)
        assert e.n_accepted_steps == epoch + 1
        assert raw(pipe.velocities0[1]) == raw(last["vM"])
        assert pipe._accepted_pipe_state is not last
        last = pipe._accepted_pipe_state


def test_step_converged_in_another_loop_is_accepted_at_the_next_attempt(dfm_model):
    """A timestep that converged without the Newton solver's accept, as in a copied
    Newton loop, is accepted at iteration 0 of the next timestep as the solver does."""
    a, b = dfm_model(60 / 86400), dfm_model(60 / 86400)
    (w, pa, _, _), pb = dfm_well(a), dfm_well(b)[1]
    state = accepted(pb)
    b.stage_dfm_accept = b.accept_pipe_states = lambda: None
    for m in (a, b):
        assert m.run_timestep(DT, m.physics.engine.t)
    assert accepted(pb) == state
    del b.stage_dfm_accept, b.accept_pipe_states
    for m in (a, b):
        assert m.run_timestep(DT, m.physics.engine.t)
    assert accepted(pb) == accepted(pa)
    assert raw(b.dfm_history[w.name]) == raw(a.dfm_history[w.name])
    assert raw(b.physics.engine.X) == raw(a.physics.engine.X)


def test_shim_evaluates_python_pipes_at_the_current_state(dfm_model):
    """A copied Newton loop calls the deprecated update_dfm_well_vels_and_ders before
    engine.assemble_linear_system, while the engine holds the operators of the
    previous iterate; with 'python' pipes it assembles the system of
    assemble_dfm_linear_system."""
    m = dfm_model(60 / 86400, **PYTHON)
    e = m.physics.engine
    w, _, _, x = dfm_well(m)
    assert m.assemble_dfm_linear_system(DT, e.t, 0) == 0
    x[0 :: m.physics.n_vars] += 0.05  # bar
    with pytest.warns(DeprecationWarning):
        m.update_dfm_well_vels_and_ders(DT, e.t, 1)
    assert e.assemble_linear_system(DT) == 0
    shim = raw([w.phases_vels, w.phases_vels_ders, e.RHS])
    assert m.assemble_dfm_linear_system(DT, e.t, 1) == 0
    assert raw([w.phases_vels, w.phases_vels_ders, e.RHS]) == shim


@pytest.mark.parametrize(
    "pipe_kw",
    [LEGACY, NATIVE, dict(NATIVE, momentum="implicit_local")],
    ids=["legacy", "native", "implicit_local"],
)
def test_restart_restores_the_pipes_only_from_set_dfm_state(dfm_model, pipe_kw):
    """load_restart_data starts the pipes from rest; set_dfm_state with the state that
    get_dfm_state returned before continues them, which reproduces a continuous run bit
    for bit when the well blocks restart from their state too, and raises otherwise.
    Gas reaches interface 4 after the restart, whose lagged interfacial tension then
    comes from its neighbours."""
    import pickle

    from darts.engines import value_vector

    continuous = dfm_model(60 / 86400, **pipe_kw)
    continuous.run(10 / 86400, **OFF)
    m = dfm_model(60 / 86400, **pipe_kw)
    m.output.save_data_to_h5(kind="reservoir")
    state = pickle.loads(pickle.dumps(m.get_dfm_state()))
    w, pipe, _, _ = dfm_well(m)
    sG = np.array(w.dfm.out[5])
    m.load_restart_data(m.sol_filepath)  # the well blocks restart from init_state
    with pytest.raises(ValueError, match="blocks"):
        m.set_dfm_state(state)
    w.init_state = value_vector(state["blocks"][w.name])
    m.load_restart_data(m.sol_filepath)
    assert pipe._accepted_pipe_state is None and pipe.is_first_first_iter
    with pytest.raises(ValueError):
        m.set_dfm_state({**state, "t": state["t"] + DT})
    m.set_dfm_state(state)
    m.run(10 / 86400, **OFF)
    assert raw(m.physics.engine.X) == raw(continuous.physics.engine.X)
    if pipe.backend == "native":
        assert sG[4] == 0 and w.dfm.out[5, 4] > 0


def test_restart_on_a_new_model_continues_with_the_saved_prev_dt(dfm_model):
    """A new model restarts the timestep size from dt_first; with the prev_dt of the
    first run, the recipe of test_restart_restores_the_pipes_only_from_set_dfm_state
    reproduces a continuous run bit for bit."""
    from darts.engines import value_vector

    continuous = dfm_model(60 / 86400)
    continuous.run(10 / 86400, **OFF)
    first = dfm_model(60 / 86400)
    first.output.save_data_to_h5(kind="reservoir")
    state, restart_file = first.get_dfm_state(), os.path.abspath(first.sol_filepath)
    m = dfm_model()
    w, _, _, _ = dfm_well(m)
    w.init_state = value_vector(state["blocks"][w.name])
    m.load_restart_data(restart_file)
    m.set_dfm_state(state)
    m.prev_dt = first.prev_dt
    m.run(10 / 86400, **OFF)
    assert raw(m.physics.engine.X) == raw(continuous.physics.engine.X)


def test_run_record_holds_the_velocities_of_every_accepted_step(dfm_model):
    m = dfm_model()
    e = m.physics.engine
    w, _, _, _ = dfm_well(m)
    seen, accept = [], m.accept_pipe_states

    def accept_pipe_states():
        n, vels, t = len(m.dfm_history.get(w.name, ())), raw(w.phases_vels), e.t
        accept()
        if len(m.dfm_history.get(w.name, ())) > n:
            seen.append((t, vels))

    m.accept_pipe_states = accept_pipe_states
    m.run(60 / 86400, **OFF)
    assert [(t, raw(v)) for t, v, _ in m.dfm_history[w.name]] == seen
    assert len(seen) == e.n_accepted_steps
    assert {level for _, _, level in m.dfm_history[w.name]} == {0}


@BACKENDS
def test_dfm_output_from_the_record_or_a_replay(dfm_model, pipe_kw):
    """save_dfm_well_props writes the recorded velocities; a record that misses saved
    times, here a middle and the last step, makes it replay all saved steps, which
    agree with the record to round-off."""
    import pandas as pd

    from darts.pipes.save_results import save_dfm_well_props

    m = dfm_model(**pipe_kw)
    m.run(60 / 86400, save_reservoir_data=False, verbose=0)
    w = m.reservoir.wells[0]
    record = m.dfm_history[w.name]

    def output():
        save_dfm_well_props(w.name, m, include_phase_velocities=True)
        path = f"{m.output_folder}/dfm_well_props_{w.name}.pkl"
        return pd.read_pickle(path)[["vG", "vL"]].to_numpy()

    recorded = output()
    m.dfm_history[w.name] = []
    replayed = output()
    del record[len(record) // 2], record[-1]
    m.dfm_history[w.name] = record
    assert raw(output()) == raw(replayed)
    scale = np.nanmax(np.abs(recorded))
    np.testing.assert_allclose(replayed, recorded, rtol=0, atol=1e-12 * scale)


def test_native_well_without_begin_attempt_fails_the_assembly(dfm_model):
    """A loop that assembles a native well without beginning the attempt evaluates it
    with NaN lagged terms and gets status -2."""
    m = dfm_model(60 / 86400, **NATIVE)
    w = m.reservoir.wells[0]
    assert not w.dfm.lag_valid  # post_newtonloop of the last step cleared it
    assert m.physics.engine.assemble_linear_system(DT) == -2
    assert np.isnan(np.asarray(w.dfm.out)[3]).all()  # G
    assert np.isnan(w.phases_vels).any()


def test_native_well_without_static_commit_fails_the_assembly(dfm_model):
    """A well marked native whose static data were never committed, as after a failed
    bind_engine, gets status -2 with all its data written; commit_static admits it."""
    m = dfm_model(**LEGACY)
    e = m.physics.engine
    w, pipe, xn, _ = dfm_well(m)
    d = w.dfm
    d.native = True
    d.set_mobile_phases(pipe.g_idx, pipe.l_idx)
    d.geom[0] = pipe.geometry.z_p - pipe.geometry.z_m
    d.geom[1] = pipe.g_cos_theta
    pipe.begin_attempt(xn, DT, e.t)

    def assemble():
        d.lag[:4] = pipe.C00, pipe.vD0, pipe.w0, pipe.S_m
        d.commit_lag()
        return e.assemble_linear_system(DT)

    assert assemble() == -2
    d.commit_static()
    assert assemble() == 0


def test_non_finite_native_velocity_fails_the_step(dfm_model):
    """A non-finite velocity of a native well fails the assembly with status -2, which
    fails the attempt."""
    m = dfm_model(60 / 86400, **NATIVE)
    e = m.physics.engine
    _, pipe, _, _ = dfm_well(m)
    epoch, begin = e.n_accepted_steps, pipe.begin_attempt

    def begin_attempt(*args):
        begin(*args)
        pipe._lag[3, 4] = np.nan  # S_m of interface 4

    pipe.begin_attempt = begin_attempt
    assert not m.run_timestep(DT, e.t)
    assert "DFM well evaluation failed" in m.nonlinear_solver.status.divergence_reason
    assert e.n_accepted_steps == epoch
    del pipe.begin_attempt
    assert m.run_timestep(DT, e.t)


def test_non_finite_derivative_at_a_later_iteration_fails_the_assembly(dfm_model):
    """A non-finite derivative of any DFM well, here a pipe evaluated in Python at
    iteration 1, fails that assembly with status -2 before the convergence test."""
    m = dfm_model(60 / 86400, **LEGACY)
    e = m.physics.engine
    _, pipe, _, _ = dfm_well(m)
    evaluate, assemble = pipe.eval_phase_vels_and_ders, m.assemble_dfm_linear_system
    rcs = []

    def eval_phase_vels_and_ders(*args):
        vels, ders = evaluate(*args)
        if args[-1] >= 1:
            ders[7] = np.inf
        return vels, ders

    def assemble_dfm_linear_system(dt, t, iter_counter):
        rcs.append(assemble(dt, t, iter_counter))
        return rcs[-1]

    pipe.eval_phase_vels_and_ders = eval_phase_vels_and_ders
    m.assemble_dfm_linear_system = assemble_dfm_linear_system
    assert not m.run_timestep(DT, e.t)
    assert rcs == [0, -2]
    assert "status -2" in m.nonlinear_solver.status.divergence_reason


def test_native_iterations_run_no_dfm_python(dfm_model):
    """From iteration 1 on, an assembly of native pipes is one engine call: the Python
    DFM timer records iteration 0 and nothing after it, while the engine's 'dfm wells'
    timer runs."""
    m = dfm_model(60 / 86400, **NATIVE)
    e, calls = m.physics.engine, []
    timer = m.timer.node["simulation"].node["dfm_well_velocity_calculation"]
    engine_timer = e.timer.node["jacobian assembly"].node["dfm wells"]
    for name in ("begin_dfm_attempt", "_fill_python_pipes"):
        method = getattr(m, name)
        setattr(m, name, lambda *a, f=method, n=name: calls.append(n) or f(*a))
    before = timer.get_timer()
    assert m.assemble_dfm_linear_system(DT, e.t, 0) == 0
    assert calls == ["begin_dfm_attempt", "_fill_python_pipes"]
    python, native = timer.get_timer(), engine_timer.get_timer()
    assert 0 < python - before < 60
    for i in (1, 2):
        assert m.assemble_dfm_linear_system(DT, e.t, i) == 0
    assert len(calls) == 2 and timer.get_timer() == python
    assert engine_timer.get_timer() > native


def test_python_evaluation_and_accepts_run_in_the_dfm_timer(dfm_model):
    """The evaluation of a pipe in Python, the staged accept and the accept start and
    stop the Python DFM timer of the tree: each moves it by its run time, while a stop
    without a start moves it by the clock."""
    m = dfm_model(60 / 86400, **PYTHON)
    e = m.physics.engine
    timer = m.timer.node["simulation"].node["dfm_well_velocity_calculation"]
    m._dfm_accept_epoch = -1  # accept_pipe_states then stores a state
    for step in (
        lambda: m.assemble_dfm_linear_system(DT, e.t, 1),
        m.stage_dfm_accept,
        m.accept_pipe_states,
    ):
        before = timer.get_timer()
        step()
        assert 0 < timer.get_timer() - before < 60


def test_native_views_survive_engine_init(dfm_model):
    """The views a native pipe keeps share the engine's buffers, which engine.init
    keeps when the sizes are unchanged."""
    m = dfm_model(**NATIVE)
    w, pipe, _, _ = dfm_well(m)
    lag = w.dfm.lag
    assert np.shares_memory(lag, pipe._lag) and np.shares_memory(w.dfm.out, pipe._out)
    assert w.dfm.native and w.dfm.mobile[2] == -1
    m.reset()
    assert np.shares_memory(lag, w.dfm.lag) and np.isnan(lag).all()


def test_operator_backends_need_the_well_operators_as_property_source(
    dfm_model, monkeypatch
):
    """backend='python' and 'native' raise without 'OBL' properties, with numerical
    derivatives or with an override of a per-iteration method, and bind_engine raises
    unless the well operators are the property source. The implicit presets raise
    likewise and with backend='legacy', and so do an unknown preset or momentum_flux;
    implicit_local and fully_implicit lag the closures of another drift-flux model, with
    a closure disabled or with an overridden closure method, with a warning, and
    fully_implicit adds POL_UPWIND unless its momentum flux is 'centred'."""
    import copy
    import itertools

    from darts.pipes.pipe import POL_ACCEL, POL_CLOSURES, POL_FRICTION, POL_UPWIND, Pipe

    m = dfm_model()
    w, pipe, _, _ = dfm_well(m)
    args = (w.name, pipe.geometry, m.physics, m.reservoir, pipe.initial_conditions)
    F, C, A, U = POL_FRICTION, POL_CLOSURES, POL_ACCEL, POL_UPWIND

    class DerivativePipe(Pipe):
        def _get_local_op_derivatives(self, op_idx):
            return super()._get_local_op_derivatives(op_idx)

    class DriftPipe(Pipe):
        def update_drift_velocity(self):
            super().update_drift_velocity()

    for backend, (cls, kw, match) in itertools.product(
        ("python", "native"),
        (
            (Pipe, dict(prop_eval_method="direct"), "prop_eval_method='OBL'"),
            (Pipe, dict(prop_eval_method="OBL", diff_method="numerical"), "diff"),
            (DerivativePipe, dict(prop_eval_method="OBL"), "_get_local_op_derivatives"),
        ),
    ):
        with pytest.raises(ValueError, match=match):
            cls(*args, backend=backend, **kw)
    with pytest.raises(NotImplementedError, match="momentum"):
        Pipe(*args, momentum="fully_implicit", momentum_properties="mixed")
    for flux, policy in (
        (None, F | C | A | U),
        ("upwind", F | C | A | U),
        ("centred", F | C | A),
    ):
        p = Pipe(*args, momentum="fully_implicit", momentum_flux=flux)
        assert (p.momentum_policy, p.momentum_flux) == (policy, flux or "upwind")
    for kw in (
        dict(backend="legacy"),
        dict(backend="python"),
        dict(diff_method="numerical"),
        dict(prop_eval_method="direct"),
        dict(momentum_flux="upwind"),
    ):
        with pytest.raises(ValueError, match="momentum"):
            Pipe(*args, momentum="implicit_friction", **kw)
    with pytest.raises(ValueError, match="momentum must be one of"):
        Pipe(*args, momentum="explicit")
    for (cls, kw), (momentum, flux, policy) in itertools.product(
        (
            (Pipe, dict(drift_flux_model="bai_2023")),
            (Pipe, dict(enable_profile_parameter=False)),
            (Pipe, dict(enable_drift_velocity=False)),
            (DriftPipe, {}),
        ),
        (
            ("implicit_local", None, F),
            ("fully_implicit", None, F | A | U),
            ("fully_implicit", "centred", F | A),
        ),
    ):
        with pytest.warns(UserWarning, match="lags the drift-flux closures"):
            p = cls(*args, momentum=momentum, momentum_flux=flux, **kw)
            assert p.momentum_policy == policy

    python = Pipe(*args, prop_eval_method="OBL", backend="python")
    python.bind_engine(w)
    python._segment_props = one_ulp_off(python._segment_props)
    with pytest.raises(ValueError, match="property_itor"):
        python.bind_engine(w)
    del python._segment_props
    ops = m.physics.well_operators
    monkeypatch.setattr(ops, "property", copy.copy(ops.property))
    with pytest.raises(ValueError, match="property_containers"):
        python.bind_engine(w)
    monkeypatch.setattr(m.physics, "well_operators", object())
    with pytest.raises(ValueError, match="WellOperators"):
        python.bind_engine(w)


def test_defaults_are_native_where_the_well_operators_are_the_property_source(
    dfm_model, monkeypatch
):
    """prop_eval_method=None and backend=None select 'OBL' and 'native' for a plain pipe
    whose property_itor reproduces the well operators; with numerical derivatives, an
    override of a per-iteration method (stubs of MoleHydratePipe and PhasePropertyPipe),
    an explicit 'direct' or a failed check in bind_engine, also at DFMWellModel.reset,
    the defaults fall back to 'direct' and 'legacy' with one warning, for good. An
    explicit 'OBL' that misses an output_props key raises."""
    import warnings

    from darts.pipes.pipe import Pipe

    m = dfm_model()
    w, pipe, _, _ = dfm_well(m)
    assert (pipe.prop_eval_method, pipe.backend, w.dfm.native) == (
        "OBL",
        "native",
        True,
    )
    args = (w.name, pipe.geometry, m.physics, m.reservoir, pipe.initial_conditions)

    class DerivativePipe(Pipe):
        def _get_local_op_derivatives(self, op_idx):
            return super()._get_local_op_derivatives(op_idx)

    class VelocityPipe(Pipe):
        def eval_phase_vels(self, *args, **kwargs):
            return super().eval_phase_vels(*args, **kwargs)

    for cls, kw, match, props in (
        (Pipe, dict(diff_method="numerical"), "numerical", "direct"),
        (DerivativePipe, {}, "_get_local_op_derivatives", "direct"),
        (VelocityPipe, {}, "eval_phase_vels", "direct"),
        (
            DerivativePipe,
            dict(prop_eval_method="OBL"),
            "_get_local_op_derivatives",
            "OBL",
        ),
        (Pipe, dict(prop_eval_method="direct"), "not 'direct'", "direct"),
    ):
        with pytest.warns(UserWarning, match=match) as warned:
            p = cls(*args, **kw)
        assert (p.prop_eval_method, p.backend, len(warned)) == (props, "legacy", 1)

    for kw, props in (({}, "direct"), (dict(prop_eval_method="OBL"), "OBL")):
        p = Pipe(*args, **kw)
        p._segment_props = one_ulp_off(p._segment_props)
        with pytest.warns(UserWarning, match="property_itor") as warned:
            p.bind_engine(w)
        assert (p.prop_eval_method, p.backend, len(warned)) == (props, "legacy", 1)
        assert not w.dfm.native
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            p.bind_engine(w)
    pc = m.physics.property_containers[0]
    output_props = {k: v for k, v in pc.output_props.items() if k != "sG"}
    monkeypatch.setattr(pc, "output_props", output_props)
    with pytest.raises(ValueError, match="'sG'"):
        Pipe(*args, prop_eval_method="OBL").bind_engine(w)
    with pytest.warns(UserWarning, match="'sG'"):
        m.reset()  # the model's own default pipe falls back at its next bind
    assert (pipe.prop_eval_method, pipe.backend) == ("direct", "legacy")
    assert not m._dfm_native_pipes


def _reference_iteration(segments, p, blocks, lag, dz, g_cos, exclude_top):
    """The semi-explicit iteration of a pipe written out step by step, the interface
    selections with np.where, for comparison with _dfm_iteration."""
    from darts.pipes._velocity import _phase_velocity_kernel

    sG, sL, rhoG, rhoL = segments
    C00, vD0, w0, S_m = lag
    sG_lr, sL_lr, rhoG_lr, rhoL_lr, (p_m_der, p_p_der) = blocks

    def face(s, rho, rho_lr):
        from_right = s[:-1] == 0
        from_left = ~from_right & (s[1:] == 0)
        mean, der = (rho[:-1] + rho[1:]) / 2, (rho_lr[0] + rho_lr[1]) / 2
        value = np.where(from_right, rho[1:], np.where(from_left, rho[:-1], mean))
        pick = np.where(from_left[:, None], rho_lr[0], der)
        return value, np.where(from_right[:, None], rho_lr[1], pick)

    s_face = [(s[:-1] + s[1:]) / 2 for s in (sG, sL)]
    s_der = [(lr[0] + lr[1]) / 2 for lr in (sG_lr, sL_lr)]
    (rG, rG_der), (rL, rL_der) = face(sG, rhoG, rhoG_lr), face(sL, rhoL, rhoL_lr)
    (sGf, sLf), (sGf_der, sLf_der) = s_face, s_der
    if exclude_top:
        sGf[0], sLf[0], rG[0], rL[0] = sG[1], sL[1], rhoG[1], rhoL[1]
        for der, lr in zip((sGf_der, sLf_der, rG_der, rL_der), blocks[:4], strict=True):
            der[0] = lr[1][0]
    num, den = sGf * rG + sLf * rL, sGf + sLf
    rhoM = num / den
    rhoM_der = (
        (
            sGf_der * rG[:, None]
            + sGf[:, None] * rG_der
            + sLf_der * rL[:, None]
            + sLf[:, None] * rL_der
        )
        * den[:, None]
        - (sGf_der + sLf_der) * num[:, None]
    ) / den[:, None] ** 2
    adj = C00 * sGf * rG + (1 - C00 * sGf) * rL
    adj_der = (
        C00[:, None] * (sGf_der * rG[:, None] + sGf[:, None] * rG_der)
        - C00[:, None] * sGf_der * rL[:, None]
        + (1 - C00[:, None] * sGf[:, None]) * rL_der
    )
    rhoM_vM = -w0 * (p[1:] - p[:-1]) / dz + w0 * g_cos * rhoM - w0 * S_m
    rhoM_vM_der = (
        -w0[:, None] * (p_p_der - p_m_der) / dz[:, None]
        + w0[:, None] * g_cos[:, None] * rhoM_der
    )
    ders = (sGf_der, sLf_der, rG_der, rL_der, rhoM_vM_der, adj_der)
    vG, vL, vG_der, vL_der = _phase_velocity_kernel(
        (sG, sL), (sGf, sLf, rG, rL), (C00, rhoM_vM, adj, vD0), ders, True
    )
    return dict(
        iter_phases_props_face=[sGf, sLf, rG, rL],
        iter_phases_props_face_ders=[sGf_der, sLf_der, rG_der, rL_der],
        rhoM_face=rhoM,
        rhoM_face_der=rhoM_der,
        rhoM_adjusted_face=adj,
        rhoM_adjusted_face_der=adj_der,
        rhoM_vM=rhoM_vM,
        rhoM_vM_der=rhoM_vM_der,
        vM=rhoM_vM / rhoM,
        vG=vG,
        vL=vL,
        vG_der=vG_der * 86400,
        vL_der=vL_der * 86400,
    )


@pytest.mark.parametrize("exclude_top", [False, True])
def test_dfm_iteration_matches_the_reference(exclude_top):
    """Presence gates on both sides of an interface, single-phase segments and
    exclude_top, with and without derivatives."""
    from darts.pipes._velocity import _dfm_iteration

    rng = np.random.default_rng(1)
    n, nv = 7, 2
    sG = np.array([0.0, 0.3, 0.0, 0.0, 0.5, 1.0, 0.2])
    sL = 1 - sG
    rhoG, rhoL = rng.uniform(50, 200, n), rng.uniform(700, 1000, n)
    p = rng.uniform(1e6, 2e6, n)

    def blocks():
        local = rng.standard_normal((n, nv))
        left, right = np.zeros((n - 1, 2 * nv)), np.zeros((n - 1, 2 * nv))
        left[:, :nv], right[:, nv:] = local[:-1], local[1:]
        return left, right

    lr = [blocks() for _ in range(5)]
    lag = (rng.uniform(1, 1.2, n - 1), rng.uniform(0, 0.3, n - 1))
    lag += (rng.uniform(0.5, 1, n - 1), rng.standard_normal(n - 1))
    geometry = (np.full(n - 1, 50.0), np.full(n - 1, -9.80665), exclude_top)
    segments = (sG, sL, rhoG, rhoL)
    ref = _reference_iteration(segments, p, lr, lag, *geometry)
    got = _dfm_iteration(segments, p, lr, lag, *geometry)
    assert got.keys() == ref.keys()
    assert all(raw(got[k]) == raw(ref[k]) for k in ref)
    values = _dfm_iteration(segments, p, None, lag, *geometry)
    assert all(raw(values[k]) == raw(ref[k]) for k in ("vG", "vL", "rhoM_vM", "vM"))
