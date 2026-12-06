"""Focused unit tests for the Python nonlinear-solver refactoring (MR327).

These exercise the pure-Python Newton driver (``darts.nonlinear_solvers``)
against a recording ``FakeEngine`` (see conftest.py) — no full simulation. They
lock in the behaviours fixed in MR327 review: residual hooks, pre/update/post
ordering, line-search accepted status, linear-solver failure return codes and
statistics, OBL-bounds wiring, fallback subclass preservation, spec validation,
TimestepControl->sim_params propagation, the legacy set_sim_params shim, and NaN/Inf
rejection.

``darts.engines`` is required only for the canonical enum constants that
``NonlinearSolverSpec.sync_to_engine`` reads; the engine's numerical kernels are
never used (FakeEngine stands in for them).
"""

import numpy as np
import pytest

# sync_to_engine reads sim_params enum constants; skip the whole module on a
# checkout without the compiled extension (CI builds it before pytest runs).
pytest.importorskip("darts.engines")

from darts.nonlinear_solvers import (  # noqa: E402
    ChopSpec,
    FallbackSpec,
    NewtonSolver,
    NewtonSpec,
    Norm,
    OBLBoundsSpec,
    RecoverableEvaluationError,
)


# ------------------------------------------------------ recoverable evaluation errors
def test_recoverable_error_in_assembly_fails_the_step(make_newton):
    # e.g. a flash failure raised by a property evaluator during OBL point
    # generation inside engine.assemble_linear_system of the 2nd iterate
    solver, model, engine, log = make_newton(res_seq=[1.0, 1e-1, 1e-9])
    assemble = engine.assemble_linear_system

    def failing_assemble(dt):
        if engine.n_apply_update == 1:
            raise RecoverableEvaluationError("flash did not converge")
        return assemble(dt)

    engine.assemble_linear_system = failing_assemble
    assert solver.run_timestep(1.0, 0.0) is False
    assert "flash did not converge" in solver.status.divergence_reason
    assert "recoverable evaluation error" in solver._failure_message(1.0)
    assert engine.n_apply_update == 1
    assert solver.stats.n_timesteps_wasted == 1
    assert log[-1] == "post_newtonloop:0"  # the ordinary failed-step path


def test_recoverable_error_in_newton_update_fails_the_step(make_newton):
    # e.g. a flash failure in OBL point generation of engine.correct_thermal
    # (thermal-variable correction of a PH/PS formulation) during the update
    solver, model, engine, log = make_newton(res_seq=[1.0, 1e-1, 1e-9])
    correct_thermal = engine.correct_thermal

    def failing_correct_thermal():
        raise RecoverableEvaluationError("thermal correction flash failure")

    engine.correct_thermal = failing_correct_thermal
    assert solver.run_timestep(1.0, 0.0) is False
    assert "thermal correction flash failure" in solver.status.divergence_reason
    assert engine.n_apply_update == 0
    assert log[-1] == "post_newtonloop:0"
    engine.correct_thermal = correct_thermal


def test_recoverable_error_in_pre_routine_fails_the_step(make_newton):
    spec = NewtonSpec()

    def reject(solver, dt, t, iteration):
        raise RecoverableEvaluationError("residual guard")

    spec.pre_routines.append(reject)
    solver, model, engine, log = make_newton(spec=spec, res_seq=[1.0, 1e-9])
    assert solver.run_timestep(1.0, 0.0) is False
    assert engine.n_apply_update == 0  # raised before the first update
    assert "residual guard" in solver.status.divergence_reason
    assert log[-1] == "post_newtonloop:0"


def test_stop_dangling_timers_stops_only_running_timers():
    # an exception unwinding through C++ assembly leaves its timers started;
    # the Newton driver must stop exactly those (once or repeatedly started)
    import time

    from darts.engines import timer_node
    from darts.nonlinear_solvers.newton import NewtonSolver

    root = timer_node()
    for name in ("idle", "once", "twice"):
        root.node[name] = timer_node()
    root.node["once"].node["child"] = timer_node()
    root.node["idle"].start()
    root.node["idle"].stop()
    root.node["once"].start()
    root.node["once"].node["child"].start()
    root.node["twice"].start()
    root.node["twice"].start()
    idle_before = root.node["idle"].get_timer()

    NewtonSolver._stop_dangling_timers(root)

    frozen = {k: root.node[k].get_timer() for k in ("idle", "once", "twice")}
    frozen["child"] = root.node["once"].node["child"].get_timer()
    time.sleep(0.01)
    assert root.node["idle"].get_timer() == idle_before
    for k in ("idle", "once", "twice"):
        assert root.node[k].get_timer() == frozen[k] >= 0.0
    assert root.node["once"].node["child"].get_timer() == frozen["child"] >= 0.0


def test_other_exceptions_still_propagate(make_newton):
    spec = NewtonSpec()

    def broken(solver, dt, t, iteration):
        raise ValueError("model bug")

    spec.pre_routines.append(broken)
    solver, model, engine, log = make_newton(spec=spec, res_seq=[1.0, 1e-9])
    with pytest.raises(ValueError, match="model bug"):
        solver.run_timestep(1.0, 0.0)


# ------------------------------------------------------ divergence guard
def test_guard_off_by_default_runs_to_the_budget(make_newton):
    # exploding residuals, no thresholds: the historical behaviour -- every
    # iteration is solved and applied until max_iterations
    spec = NewtonSpec(max_iterations=4)
    solver, model, engine, log = make_newton(
        spec=spec, res_seq=[1e-3, 1.0, 1e3, 1e6, 1e9]
    )
    assert solver.run_timestep(1.0, 0.0) is False
    assert solver.status.divergence_reason is None
    assert engine.n_apply_update == 4
    assert solver.stats.n_divergence_aborts == 0


def test_residual_growth_aborts_before_the_solve(make_newton):
    spec = NewtonSpec(max_residual_growth=1e3, residual_growth_floor=1e-6)
    solver, model, engine, log = make_newton(spec=spec, res_seq=[1e-3, 1e-1, 1e2])
    assert solver.run_timestep(1.0, 0.0) is False
    # iterates 1 and 2 were solved and applied (1e-1 is 100x, below 1e3);
    # iterate 3 is 1e5x the smallest: rejected without a linear solve
    assert log.count("solve_linear:0") == 2
    assert engine.n_apply_update == 2
    assert "smallest of this timestep" in solver.status.divergence_reason
    assert solver.status.linear_solver_rc == 0  # not a linear failure
    assert model._linear_solver_rc_last == 0
    assert "divergence guard" in solver._failure_message(1.0)
    assert solver.stats.n_timesteps_wasted == 1
    assert solver.stats.n_divergence_aborts == 1
    assert log[-1] == "post_newtonloop:0"  # the ordinary failed-step path


def test_residual_growth_floor_defaults_to_100x_tolerance(make_newton):
    # 5e-2 is 500x the first residual but below the floor 100 * 1e-3 = 0.1:
    # not judged, and the step then converges
    spec = NewtonSpec(tolerance=1e-3, max_residual_growth=1e2)
    solver, model, engine, log = make_newton(spec=spec, res_seq=[1e-4, 5e-2, 1e-9])
    assert solver.run_timestep(1.0, 0.0) is True
    assert solver.status.divergence_reason is None


def test_max_residual_is_absolute(make_newton):
    spec = NewtonSpec(max_residual=10.0)
    solver, model, engine, log = make_newton(spec=spec, res_seq=[1.0, 50.0])
    assert solver.run_timestep(1.0, 0.0) is False
    assert "max_residual" in solver.status.divergence_reason
    assert log.count("solve_linear:0") == 1


def test_converged_iterate_is_never_guarded(make_newton):
    # the convergence test precedes the guard: a residual below tolerance is
    # accepted even with an impossible growth bound
    spec = NewtonSpec(
        tolerance=1e-3, max_residual_growth=1.0, residual_growth_floor=0.0
    )
    solver, model, engine, log = make_newton(spec=spec, res_seq=[1e-3, 1e-9])
    assert solver.run_timestep(1.0, 0.0) is True


def test_update_ratio_rejects_the_update_before_it_is_applied(make_newton):
    spec = NewtonSpec(max_update_ratio=4.0)
    solver, model, engine, log = make_newton(spec=spec, res_seq=[1.0, 1.0], n_vars=2)
    model.ts_control.eta = np.array([1.0, 0.1])
    engine.X = np.array([[100.0, 0.5], [100.0, 0.5]]).ravel()
    engine.dX = np.array([[0.0, 0.5], [0.0, 0.05]]).ravel()  # 5x eta[1] in block 0
    assert solver.run_timestep(1.0, 0.0) is False
    assert log.count("solve_linear:0") == 1  # the solve happened ...
    assert engine.n_apply_update == 0  # ... the update was never applied
    assert "variable 1" in solver.status.divergence_reason
    assert "5x" in solver.status.divergence_reason
    assert solver.stats.n_divergence_aborts == 1


def test_update_ratio_per_variable_exempts_inf_and_none(make_newton):
    spec = NewtonSpec(max_update_ratio=[None, 4.0])
    solver, model, engine, log = make_newton(spec=spec, res_seq=[1.0, 1e-9], n_vars=2)
    model.ts_control.eta = np.array([1.0, 0.1])
    engine.X = np.array([100.0, 0.5])
    engine.dX = np.array([1e6, 0.1])  # pressure exempt, z within 1x eta
    assert solver.run_timestep(1.0, 0.0) is True
    assert engine.n_apply_update == 1


def test_hypercube_jump_judges_the_raw_direction_on_the_obl_grid(make_newton):
    spec = NewtonSpec(max_hypercube_jump=[None, 10])
    solver, model, engine, log = make_newton(spec=spec, res_seq=[1.0, 1e-9], n_vars=2)
    model.physics.axes_origin = [0.0, 0.0]
    model.physics.axes_step = [1.0, 0.01]
    engine.X = np.array([5.0, 0.5])
    engine.dX = np.array([0.0, -0.5])  # proposes z = 1.0: 50 cubes away
    assert solver.run_timestep(1.0, 0.0) is False
    assert "hop 50 OBL hypercubes along axis 1" in solver.status.divergence_reason
    assert engine.n_apply_update == 0
    # the obl_bounds box the engine clamps into does NOT hide the excursion: the
    # raw direction is judged (parking the block on the box face would make the
    # hop look like 10 cubes and let the diverging update through)
    spec2 = NewtonSpec(
        max_hypercube_jump=[None, 10],
        obl_bounds=OBLBoundsSpec(mode="obl_axes", axis_min=None, axis_max=[None, 0.6]),
    )
    solver, model, engine, log = make_newton(spec=spec2, res_seq=[1.0, 1e-9], n_vars=2)
    model.physics.axes_origin = [0.0, 0.0]
    model.physics.axes_step = [1.0, 0.01]
    engine.X = np.array([5.0, 0.5])
    engine.dX = np.array([0.0, -0.5])
    assert solver.run_timestep(1.0, 0.0) is False
    assert "hop 50 OBL hypercubes along axis 1" in solver.status.divergence_reason
    engine.dX = np.array([0.0, -0.1])  # 10 cubes: allowed (bound is inclusive)
    assert solver.run_timestep(1.0, 0.0) is True


def test_nonfinite_update_is_rejected(make_newton):
    spec = NewtonSpec(max_update_ratio=4.0)
    solver, model, engine, log = make_newton(spec=spec, res_seq=[1.0, 1.0], n_vars=2)
    engine.X = np.array([1.0, 0.5])
    engine.dX = np.array([np.nan, 0.0])
    assert solver.run_timestep(1.0, 0.0) is False
    assert "not finite" in solver.status.divergence_reason
    assert engine.n_apply_update == 0


def test_per_variable_bound_length_mismatch_raises(make_newton):
    spec = NewtonSpec(max_update_ratio=[1.0, 2.0, 3.0])
    solver, model, engine, log = make_newton(spec=spec, res_seq=[1.0, 1.0], n_vars=2)
    engine.X = np.array([1.0, 0.5])
    engine.dX = np.array([0.0, 0.0])
    with pytest.raises(ValueError, match="expected n_vars = 2"):
        solver.run_timestep(1.0, 0.0)


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(max_residual=0.0),
        dict(max_residual_growth=-1.0),
        dict(residual_growth_floor=float("nan")),
        dict(max_update_ratio=[1.0, 0.0]),
        dict(max_hypercube_jump=-5),
    ],
)
def test_guard_spec_validation(kwargs):
    with pytest.raises(ValueError):
        NewtonSpec(**kwargs)


def test_guard_fields_are_keyword_only():
    with pytest.raises(TypeError):
        NewtonSpec(
            1e-3,
            100.0,
            20,
            1e-3,
            Norm.L2,
            1,
            [],
            [],
            [],
            ChopSpec(),
            OBLBoundsSpec(),
            10.0,
        )


def test_guard_spec_serializes():
    spec = NewtonSpec(max_residual_growth=1e3, max_update_ratio=[None, 4.0])
    d = spec.to_dict()
    assert d["max_residual_growth"] == 1e3
    assert d["max_update_ratio"] == [None, 4.0]
    assert spec.divergence_guard_active
    assert not NewtonSpec().divergence_guard_active


# --------------------------------------------------------- stationary point
@pytest.mark.parametrize(
    "res_seq",
    [
        [0.0] * 5,  # a reservoir decoupled from its wells (CoaxWell)
        [4e-17, 6.386e-20, 6.381e-20, 6.381e-20, 6.381e-20],  # fracture_network case 1
    ],
    ids=["zero", "round-off"],
)
def test_converged_reservoir_residual_is_not_a_stationary_point(make_newton, res_seq):
    # the reservoir residual is converged and flat from the start; the wells converge
    # only at the fifth iterate, and the loop goes on until they do
    solver, model, engine, log = make_newton(
        spec=NewtonSpec(tolerance=1e-4),
        res_seq=res_seq,
        well_seq=[10.9, 8.1, 2.9, 0.15, 4e-3],
    )
    assert solver.run_timestep(1.0, 0.0) is True
    assert solver.status.n_newton == 4
    assert solver.status.well_residual == 4e-3


def test_reservoir_residual_stalled_above_the_tolerance_fails_the_step(make_newton):
    # a reservoir residual that stays above the tolerance ends the loop at the fourth
    # iterate, after three linear solves
    solver, model, engine, log = make_newton(res_seq=[2e-3], well_seq=[0.0])
    assert solver.run_timestep(1.0, 0.0) is False
    assert log.count("solve_linear:0") == 3


@pytest.mark.parametrize("repeats, solves", [(0, 1), (1, 2), (4, 5)])
def test_stationary_point_repeats_sets_how_soon_a_stall_ends_the_step(
    make_newton, repeats, solves
):
    # a flat residual repeats once per iterate: the loop stops after repeats + 1 linear solves
    solver, model, engine, log = make_newton(
        spec=NewtonSpec(stationary_point_repeats=repeats),
        res_seq=[2e-3],
        well_seq=[0.0],
    )
    assert solver.run_timestep(1.0, 0.0) is False
    assert log.count("solve_linear:0") == solves


@pytest.mark.parametrize("repeats", [-1, 1.5, True, None])
def test_stationary_point_repeats_must_be_a_nonnegative_int(repeats):
    with pytest.raises(ValueError, match="stationary_point_repeats"):
        NewtonSpec(stationary_point_repeats=repeats)


# ----------------------------------------------------------------- F3 hooks
def test_on_iteration_called_once_per_iteration(make_newton):
    calls = []

    class SpySolver(NewtonSolver):
        def on_iteration(self, iteration, dt, t):
            calls.append((iteration, dt, t))

    _, model, engine, _ = make_newton()  # build fake infra
    solver = SpySolver(NewtonSpec())
    solver.bind(model)
    solver.run_timestep(0.5, 10.0)
    # residuals [1e-3, 1e-9]: i=0 (no converge), i=1 (converge) -> 2 calls
    assert [c[0] for c in calls] == [0, 1]
    assert calls[0][1] == 0.5 and calls[0][2] == 10.0


def test_compute_residual_hooks_are_used(make_newton):
    """The loop must route residuals through the overridable hooks."""
    seen = {"res": 0, "well": 0}

    class SpySolver(NewtonSolver):
        def compute_reservoir_residual(self):
            seen["res"] += 1
            return super().compute_reservoir_residual()

        def compute_well_residual(self):
            seen["well"] += 1
            return super().compute_well_residual()

    _, model, engine, _ = make_newton()
    solver = SpySolver(NewtonSpec())
    solver.bind(model)
    solver.run_timestep(1.0, 0.0)
    assert seen["res"] >= 1 and seen["well"] >= 1


# --------------------------------------------------- F6 pre/update/post order
def test_pre_update_post_ordering(make_newton):
    spec = NewtonSpec()
    solver, model, engine, elog = make_newton(spec=spec, res_seq=[1.0, 1e-12])
    # share the engine's event log so pre/post routines interleave with kernels
    spec.pre_routines = [lambda s, dt, t, i: elog.append("pre")]
    spec.post_routines = [lambda s, dt, t, i: elog.append("post")]
    solver.run_timestep(1.0, 0.0)
    # one full update cycle at i=0, then i=1 converges & breaks before update
    order = [
        e for e in elog if e in ("pre", "correct_composition", "apply_update", "post")
    ]
    assert order == ["pre", "correct_composition", "apply_update", "post"]
    # default chop mode is 'local'; obl mode None => NO correct_obl_axes step (F2)
    assert "correct_chop_local" in elog
    assert "correct_obl_axes" not in elog


def test_dfm_velocities_are_evaluated_between_prepare_and_finish(make_newton):
    from darts.models.dfm_pipe_model import DFMPipeModel

    solver, model, engine, elog = make_newton(res_seq=[1.0, 1e-12])
    engine.prepare_assembly = lambda dt: elog.append("prepare") or 0
    engine.finish_assembly = lambda dt: elog.append("finish") or 0
    model.has_dfm_well = True
    model.update_dfm_well_vels_and_ders = lambda dt, t, i: elog.append(f"dfm:{i}")
    model.apply_rhs_flux = lambda dt, t: elog.append("rhs_flux")
    assemble = DFMPipeModel.assemble_dfm_linear_system
    model.assemble_dfm_linear_system = lambda dt, t, i: assemble(model, dt, t, i)
    solver.run_timestep(1.0, 0.0)
    order = [e for e in elog if e in ("prepare", "finish", "rhs_flux") or "dfm" in e]
    cycle = lambda i: ["prepare", f"dfm:{i}", "finish", "rhs_flux"]
    assert order == cycle(0) + cycle(1)
    assert "assemble" not in elog


# ---------------------------------------------------- F5 linear-solve results
def test_linear_success_counts_n_linear(make_newton):
    solver, model, engine, _ = make_newton(res_seq=[1.0, 1e-12], solve_rcs=[0])
    solver.run_timestep(1.0, 0.0)
    assert solver.status.n_linear == engine.get_last_linear_iters()  # one solve


@pytest.mark.parametrize("rc,reason", [(1, "setup"), (2, "solve")])
def test_linear_failure_aborts_and_marks_wasted(make_newton, rc, reason):
    solver, model, engine, _ = make_newton(res_seq=[1.0, 1.0], solve_rcs=[rc])
    converged = solver.run_timestep(1.0, 0.0)
    assert converged is False
    assert solver.status.linear_solver_rc == rc
    assert model._linear_solver_rc_last == rc
    assert engine.n_apply_update == 0  # never applied a stale update
    assert reason in solver._failure_message(1.0)
    assert solver.stats.n_timesteps_wasted == 1


def test_linear_nonconvergence_accept_policy(make_newton):
    # rc 3 = "budget exhausted, iterate usable" (unified solve() convention).
    # Policy 'accept': the step is applied, iterations are counted, the
    # occurrence is recorded, and the timestep converges on the Newton gate.
    spec = NewtonSpec()
    spec.on_linear_nonconvergence = "accept"
    solver, model, engine, _ = make_newton(
        spec=spec, res_seq=[1.0, 1e-12], solve_rcs=[3]
    )
    converged = solver.run_timestep(1.0, 0.0)
    assert converged is True
    assert solver.status.linear_solver_rc == 0  # accepted: not a failure
    assert solver.status.n_linear_nonconverged == 1
    assert solver.status.n_linear == engine.get_last_linear_iters()
    assert engine.n_apply_update >= 1  # the inexact step WAS applied


def test_linear_nonconvergence_cut_by_default(make_newton):
    # Default policy 'cut': the non-converged solve fails the attempt and the
    # inexact update is never applied.
    solver, model, engine, _ = make_newton(res_seq=[1.0, 1.0], solve_rcs=[3])
    converged = solver.run_timestep(1.0, 0.0)
    assert converged is False
    assert solver.status.linear_solver_rc == 3
    assert solver.status.n_linear_nonconverged == 1
    assert engine.n_apply_update == 0  # never applied
    assert "did not converge" in solver._failure_message(1.0)


def test_on_linear_nonconvergence_validation():
    assert NewtonSpec().on_linear_nonconvergence == "cut"
    spec = NewtonSpec()
    spec.on_linear_nonconvergence = "abort"  # invalid
    with pytest.raises(ValueError, match="on_linear_nonconvergence"):
        spec.validate()


def test_on_linear_nonconvergence_is_keyword_only():
    # The field was appended to the BASE spec; making it positional would shift
    # every inherited positional argument (NewtonSpec.chop was the 10th) and
    # silently rebind existing call sites.
    spec = NewtonSpec(1e-3, 100.0, 20, 1e-3, Norm.L2, 1, [], [], [], ChopSpec())
    assert isinstance(spec.chop, ChopSpec)
    assert spec.on_linear_nonconvergence == "cut"
    assert (
        NewtonSpec(on_linear_nonconvergence="accept").on_linear_nonconvergence
        == "accept"
    )


@pytest.mark.parametrize("rc", [1, 2])
def test_hard_failure_ignores_accept_policy(make_newton, rc):
    # 'accept' must apply ONLY to the usable-iterate status (3). A setup (1) or
    # hard solve (2) failure still aborts, whatever the policy says.
    spec = NewtonSpec()
    spec.on_linear_nonconvergence = "accept"
    solver, model, engine, _ = make_newton(
        spec=spec, res_seq=[1.0, 1.0], solve_rcs=[rc]
    )
    assert solver.run_timestep(1.0, 0.0) is False
    assert solver.status.linear_solver_rc == rc
    assert engine.n_apply_update == 0
    assert solver.status.n_linear_nonconverged == 0


def test_nonconvergence_then_success_counts_both(make_newton):
    # A non-converged solve followed by a converged one: iterations from both
    # are accounted, and only the first is counted as non-converged. Needs the
    # 'accept' policy: under the default 'cut' the first solve ends the attempt.
    spec = NewtonSpec()
    spec.on_linear_nonconvergence = "accept"
    solver, model, engine, _ = make_newton(
        spec=spec, res_seq=[1.0, 1.0, 1e-12], solve_rcs=[3, 0]
    )
    assert solver.run_timestep(1.0, 0.0) is True
    assert solver.status.n_linear_nonconverged == 1
    assert solver.status.n_linear == 2 * engine.get_last_linear_iters()


# -------------------------------------------------------------- F2 OBL modes
def test_build_corrections_obl_modes(make_newton):
    # mode=None (default): no OBL step at all
    solver, model, engine, _ = make_newton(spec=NewtonSpec())
    names = [getattr(s, "__name__", "partial") for s in solver.build_corrections()]
    assert "correct_obl_axes" not in names

    # mode='obl_axes' without explicit bounds: the no-arg kernel is appended
    solver2, *_ = make_newton(
        spec=NewtonSpec(obl_bounds=OBLBoundsSpec(mode="obl_axes"))
    )
    names2 = [getattr(s, "__name__", "partial") for s in solver2.build_corrections()]
    assert "correct_obl_axes" in names2


def test_obl_axis_length_mismatch_raises(make_newton):
    solver, model, engine, _ = make_newton(
        spec=NewtonSpec(
            obl_bounds=OBLBoundsSpec(mode="obl_axes", axis_min=[0.0])  # n_vars=2
        ),
        n_vars=2,
    )
    with pytest.raises(ValueError):
        solver.build_corrections()


# ------------------------------------------------------- F7 fallback subclass
def test_fallback_preserves_runtime_subclass(make_newton):
    class MySolver(NewtonSolver):
        pass

    _, model, engine, _ = make_newton()
    solver = MySolver(NewtonSpec())
    solver.bind(model)
    # same-spec retry (solver=None) must reconstruct MySolver, not plain NewtonSolver
    same = solver._make_fallback_solver(FallbackSpec())
    assert type(same) is MySolver
    # explicit alternative spec builds that spec's default runtime class
    other = solver._make_fallback_solver(FallbackSpec(solver=NewtonSpec()))
    assert type(other) is NewtonSolver


def test_fallback_solve_timestep_succeeds(make_newton):
    spec = NewtonSpec(max_iterations=1, fallbacks=[FallbackSpec()])
    # primary consumes [1.0, 1.0] (fails at max_iter); fallback consumes
    # [1.0, 1e-12] (converges). Shared FakeEngine residual cursor advances.
    solver, model, engine, _ = make_newton(
        spec=spec, res_seq=[1.0, 1.0, 1.0, 1e-12], solve_rcs=[0, 0, 0, 0]
    )
    converged = solver.solve_timestep(1.0, 0.0)
    assert converged is True
    assert solver.stats.n_timesteps_wasted >= 1  # the primary attempt was wasted


# ------------------------------------------------------- well control switches
def test_control_switch_repeats_the_same_dt(make_newton, monkeypatch):
    # a well that switches its control on the converged state fails the attempt,
    # which solve_timestep repeats with the same dt and t
    solver, model, engine, log = make_newton(res_seq=[1.0, 1e-9])
    switches, runs, run, lines = [True, False], [], solver.run_timestep, []
    monkeypatch.setattr("darts.nonlinear_solvers.base.write_to_log", lines.append)
    model.switch_well_controls = lambda t: switches.pop(0)
    solver.run_timestep = lambda dt, t, v=None: runs.append((dt, t)) or run(dt, t, v)
    assert solver.solve_timestep(0.5, 2.0) is True
    assert runs == [(0.5, 2.0)] * 2 and log.count("post_newtonloop:0") == 1
    assert solver.stats.n_control_switches == solver.stats.n_timesteps_wasted == 1
    assert lines.count("Well control switched: repeating DT = 0.5\n") == 1


def test_control_switch_hook_on_converged_states_only(make_newton):
    # an attempt that does not converge neither calls the hook nor is repeated
    spec = NewtonSpec(max_iterations=3)
    solver, model, engine, _ = make_newton(spec=spec, res_seq=[1.0])
    calls, runs, run = [], [], solver.run_timestep
    model.switch_well_controls = lambda t: calls.append(t) or True
    solver.run_timestep = lambda dt, t, v=None: runs.append((dt, t)) or run(dt, t, v)
    assert solver.solve_timestep(0.5, 2.0) is False
    assert calls == [] and runs == [(0.5, 2.0)]
    assert solver.stats.n_control_switches == 0


def test_control_switch_on_failure(make_newton):
    # with switch_on_failure an attempt that does not converge asks the hook about its
    # last iterate (failed=True) before the rollback; a switch there repeats it with the
    # same dt, which then converges
    spec = NewtonSpec(max_iterations=3, switch_on_failure=True)
    solver, model, engine, log = make_newton(spec=spec, res_seq=[1.0] * 4 + [1.0, 1e-9])
    calls, runs, run = [], [], solver.run_timestep
    model.switch_well_controls = (
        lambda t, failed=False: calls.append((t, failed)) or failed
    )
    solver.run_timestep = lambda dt, t, v=None: runs.append((dt, t)) or run(dt, t, v)
    assert solver.solve_timestep(0.5, 2.0) is True
    assert calls == [(2.0, True), (2.0, False)] and runs == [(0.5, 2.0)] * 2
    assert solver.stats.n_control_switches == 1 and log.count("post_newtonloop:0") == 1


@pytest.mark.parametrize("repeats", [0, 2])
def test_control_switch_repeats_are_bounded(make_newton, repeats):
    spec = NewtonSpec(max_control_repeats=repeats)
    solver, model, engine, _ = make_newton(spec=spec, res_seq=[1.0, 1e-9])
    model.switch_well_controls = lambda t: True
    assert solver.solve_timestep(0.5, 2.0) is False
    assert solver.stats.n_control_switches == repeats + 1
    assert solver.status.control_switched
    assert "(well control switched)" in solver._failure_message(0.5)


def test_well_targets_follow_the_first_iterates(make_newton):
    # with DFM wells the hook sets the well targets before the assembly of each of the
    # first well_target_iterations iterations of a timestep, and only then
    spec = NewtonSpec(max_iterations=5, well_target_iterations=2)
    solver, model, engine, log = make_newton(spec=spec, res_seq=[1.0, 0.5, 0.1, 1e-9])
    asm = engine.assemble_linear_system
    model.has_dfm_well = True
    model.assemble_dfm_linear_system = lambda dt, t, i: asm(dt)
    model.follow_well_targets = lambda: log.append("follow")
    assert solver.run_timestep(0.5, 2.0) is True
    order = [e for e in log if e in ("follow", "assemble")]
    assert order == ["follow", "assemble"] * 2 + ["assemble"] * 2


# ------------------------------------------------------------ F9 NaN/Inf + serialization
@pytest.mark.parametrize("bad", [np.inf, np.nan])
def test_nonfinite_residual_rejected(make_newton, bad):
    solver, model, engine, _ = make_newton()
    solver.status.newton_residual = bad
    solver.status.well_residual = 0.0
    assert solver.converged() is False
    assert "not finite" in solver._failure_message(1.0)


def test_spec_to_dict_roundtrips_nested():
    spec = NewtonSpec(tolerance=1e-4, chop=ChopSpec(mode="global", factor=0.3))
    d = spec.to_dict()
    assert d["tolerance"] == 1e-4
    assert d["chop"]["mode"] == "global" and d["chop"]["factor"] == 0.3
    assert not hasattr(spec, "model_dump")  # stdlib dataclass, no pydantic today


# ------------------------------------------------------------- F12 validation
def test_spec_validation_errors():
    with pytest.raises(ValueError):
        ChopSpec(mode="bogus")
    with pytest.raises(ValueError):
        ChopSpec(factor=0.0)
    with pytest.raises(ValueError):
        NewtonSpec(tolerance=-1.0)
    with pytest.raises(ValueError):
        NewtonSpec(max_iterations=0)
    with pytest.raises(ValueError):
        NewtonSpec(coupled_well_res_norm_method=3)
    with pytest.raises(ValueError):
        NewtonSpec(max_control_repeats=-1)
    with pytest.raises(ValueError):
        NewtonSpec(well_target_iterations=-1)
    with pytest.raises(TypeError):
        NewtonSpec(norm="L2")  # must be a Norm, not a str
    with pytest.raises(ValueError):
        OBLBoundsSpec(mode="obl_axes", axis_min=[1.0, 5.0], axis_max=[2.0, 3.0])
    with pytest.raises(ValueError):
        OBLBoundsSpec(mode="bogus")


def test_validate_catches_post_construction_mutation():
    spec = NewtonSpec()
    spec.chop.factor = -1.0  # bypasses __post_init__
    with pytest.raises(ValueError):
        spec.validate()


# ---------------------------------------------------------- F13 enum sourcing
def test_sync_to_engine_uses_canonical_enum_ints(make_newton):
    from darts.engines import sim_params

    solver, model, engine, _ = make_newton(
        spec=NewtonSpec(norm=Norm.LINF, chop=ChopSpec(mode="global", factor=0.2))
    )
    solver.spec.sync_to_engine(engine)
    assert engine.residual_norm_type == int(sim_params.LINF)
    assert engine.newton_chop_mode == int(sim_params.newton_global_chop)


# ------------------------------------------- F1 linear-spec -> sim_params (!280)
def test_linear_spec_settings_reach_params():
    """After !280 the linear settings are owned by ``linear_solver.spec`` (they
    were transitional ``ts_control.linear_*`` attributes before) and are mirrored
    into sim_params by ``LinearSolver._sync_solver_to_sim_params``."""
    import types

    from darts.engines import sim_params
    from darts.linear_solvers import GMRESSolverSpec, LinearSolver

    # a minimal stand-in model: the sync path only reads model.params and
    # model.linear_solver_from_engine_factory (via getattr)
    m = types.SimpleNamespace(params=sim_params())
    m.linear_solver = LinearSolver(
        GMRESSolverSpec(tolerance=7.5e-9, max_iterations=777), model=m
    )
    m.linear_solver._sync_solver_to_sim_params()
    assert m.params.tolerance_linear == 7.5e-9
    assert m.params.max_i_linear == 777


# --------------------------------------------------------- F10 legacy shim
def test_set_sim_params_legacy_kwargs_map_and_warn():
    import types

    from darts.linear_solvers import LinearSolver

    m = types.SimpleNamespace(nonlinear_solver=NewtonSolver(NewtonSpec()))
    ls = LinearSolver(model=m)
    with pytest.warns(DeprecationWarning):
        ls._migrate_legacy_solver_kwargs(
            {
                "tol_newton": 1e-4,
                "it_newton": 7,
                "newton_type": 1,  # legacy int -> 'global'
                "newton_params": [0.25],
                "coupled_well_res_norm_method": 2,
            },
        )
    s = m.nonlinear_solver.spec
    assert s.tolerance == 1e-4
    assert s.max_iterations == 7
    assert s.chop.mode == "global"
    assert s.chop.factor == 0.25
    assert s.coupled_well_res_norm_method == 2
    # a genuine typo still fails loudly
    with pytest.raises(TypeError):
        ls._migrate_legacy_solver_kwargs({"bogus": 1})


# --------------------------------------------- MechanicsNewtonSolver (F4 Tier2)
def test_mechanics_per_component_convergence(make_mechanics):
    # default tol=1e-3; i=0 not converged (does an update), i=1 all components
    # below tol and well 0 < well_mult*tol -> converge
    solver, model, engine, _ = make_mechanics(
        dev_seq=[(1.0, 1.0), (1e-9, 1e-9)], well_seq=[0.0, 0.0]
    )
    converged = solver.run_timestep(1.0, 0.0)
    assert converged  # post_newtonloop passes the verdict through
    assert engine.n_apply_update == 1  # one update at i=0, then i=1 converges
    assert solver.status.n_newton == 1
    assert "apply_newton_update" in engine.log  # C++ composite, not the Python update


def test_mechanics_control_switch_fails_the_attempt(make_mechanics):
    """A well that switches its control on the converged state fails the attempt and marks it, as in NewtonSolver."""
    solver, model, engine, _ = make_mechanics(
        dev_seq=[(1.0, 1.0), (1e-9, 1e-9)], well_seq=[0.0, 0.0]
    )
    calls = []
    model.switch_well_controls = lambda t, failed=False: calls.append(t) or True
    assert not solver.run_timestep(1.0, 0.0)
    assert solver.status.control_switched and calls == [0.0]


def test_mechanics_break_before_update_on_failed_solve(make_mechanics):
    solver, model, engine, _ = make_mechanics(
        dev_seq=[(1.0, 1.0)], well_seq=[0.0], solve_rcs=[1]
    )
    converged = solver.run_timestep(1.0, 0.0)
    assert not converged
    assert solver.status.linear_solver_rc == 1
    assert model._linear_solver_rc_last == 1
    assert engine.n_apply_update == 0  # no stale update after a failed solve


def test_mechanics_early_break_and_finalize_hooks(make_mechanics):
    from darts.nonlinear_solvers import MechanicsNewtonSolver

    events = []

    class FaultLike(MechanicsNewtonSolver):
        def check_early_break(self, i):
            events.append("early")
            return True  # fail the timestep before the linear solve

        def finalize_convergence(self, converged):
            events.append("finalize")
            return 0  # veto

    solver, model, engine, _ = make_mechanics(
        dev_seq=[(1.0, 1.0)], well_seq=[0.0], solver_cls=FaultLike
    )
    converged = solver.run_timestep(1.0, 0.0)
    assert not converged
    assert engine.n_apply_update == 0  # broke before the update
    assert "early" in events and "finalize" in events
    assert "solve_linear:0" not in engine.log  # never reached the solve


def test_mechanics_thermal_third_component(make_mechanics):
    model_thermo = True
    solver, model, engine, _ = make_mechanics(
        dev_seq=[(1e-9, 1e-9, 1.0), (1e-9, 1e-9, 1e-9)], well_seq=[0.0, 0.0]
    )
    model.reservoir.thermoporoelasticity = model_thermo
    solver.run_timestep(1.0, 0.0)
    # i=0: third=1.0 >= tol -> NOT converged (does an update); i=1: third tiny -> converge
    assert engine.n_apply_update == 1
    assert engine.dev_e == 1e-9  # thermal component recorded on the engine


def test_stats_line_goes_to_the_darts_stream_and_to_stdout(capsys, monkeypatch):
    """The totals of a run() invocation: print() reaches stdout only, so the log
    of a redirected run needs the darts output stream as well."""
    from darts.engines import logging
    from darts.nonlinear_solvers.base import SolverStats

    logged = []
    monkeypatch.setattr(logging, "info", logged.append)
    stats = SolverStats()
    stats.n_timesteps_total, stats.n_newton_total, stats.n_linear_total = 21, 28, 332
    line = "----- TS = 21(0), NI = 28(0), LI = 332(0) -----"

    assert stats.format() == line
    stats.log()
    assert logged == [line]  # darts output stream -> run.log
    assert capsys.readouterr().out == ""
    stats.print()
    assert capsys.readouterr().out == line + "\n"  # console


# --------------------------------------------------------------- phase stop
def _phase_stop_solver(
    make_newton, boundary, X, dX, res_seq=(1.0, 1e-9), platform="cpu", **spec_kwargs
):
    """A NewtonSolver with a PhaseStopSpec over the fake engine holding the reservoir
    state and update ``X``, ``dX`` (n_res_blocks x n_vars) and two zero operators per
    block."""
    from types import SimpleNamespace

    from darts.nonlinear_solvers import PhaseStopSpec

    X, dX = np.asarray(X, float), np.asarray(dX, float)
    nb, nv = X.shape
    spec = NewtonSpec(phase_stop=PhaseStopSpec(boundary=boundary, **spec_kwargs))
    solver, model, engine, log = make_newton(
        spec=spec, res_seq=list(res_seq), n_vars=nv
    )
    model.reservoir.mesh = SimpleNamespace(n_res_blocks=nb)
    model.physics.n_ops, model.physics.nc = 2, nv
    engine.X, engine.dX = X.ravel().copy(), dX.ravel().copy()
    engine.op_vals_arr = np.zeros(nb * 2)
    if platform == "gpu":
        from darts.models.darts_model import DartsModel

        # the GPU branch of run_timestep compares set_rhs_flux with the base class's
        model.__class__ = type(
            "GpuFakeModel", (type(model),), {"set_rhs_flux": DartsModel.set_rhs_flux}
        )
        model.platform = "gpu"
    return solver, model, engine, log


def _floor(level):
    """Boundary z_1 = level: z_1 must not fall below it in one iteration."""

    def boundary(solver, X, dX, ops):
        return X[:, 1] - level, dX[:, 1]

    return boundary


def test_phase_stop_is_off_by_default(make_newton):
    # no correction step and nothing read, not even the GPU operators: dX unchanged
    solver, model, engine, log = _phase_stop_solver(
        make_newton, None, [[100.0, 0.5, 0.3]], [[1.0, 0.6, -0.2]], platform="gpu"
    )
    names = {getattr(s, "__name__", "partial") for s in solver.build_corrections()}
    assert not names & {"correct_phase_stop", "recheck_phase_stop"}
    before = engine.dX.copy()
    assert solver.run_timestep(1.0, 0.0) is True
    assert np.array_equal(engine.dX, before)
    assert engine.n_op_vals_syncs == 0 and solver.status.n_phase_stops == 0


def test_phase_stop_scales_a_crossing_block_onto_the_boundary(make_newton):
    X = [[100.0, 0.5, 0.3], [100.0, 0.5, 0.3], [100.0, 0.1, 0.3]]
    dX = [[1.0, 0.6, -0.2], [1.0, 0.1, -0.2], [1.0, 0.6, -0.2]]
    stop = _floor(0.2)

    def logged(solver, X, dX, ops):
        solver.engine.log.append("phase_stop")
        return stop(solver, X, dX, ops)

    solver, model, engine, log = _phase_stop_solver(make_newton, logged, X, dX)
    assert solver.run_timestep(1.0, 0.0) is True
    d = engine.dX.reshape(3, 3)
    assert np.allclose(d[0], [1.0, 0.3, -0.1])  # alpha 0.5 on the compositions only
    assert np.array_equal(d[1:], np.asarray(dX)[1:])  # not crossing / already past
    assert solver.status.n_phase_stops == 1
    order = [
        e for e in log if e in ("phase_stop", "correct_composition", "apply_update")
    ]
    assert order == ["phase_stop", "correct_composition", "apply_update"]


@pytest.mark.parametrize("as_list", [False, True])
def test_phase_stop_applies_the_smallest_alpha(make_newton, as_list):
    def ceiling(solver, X, dX, ops):  # z_2 must not reach 0
        return X[:, 2], dX[:, 2]

    if as_list:
        boundary = [_floor(0.2), ceiling]
    else:

        def boundary(solver, X, dX, ops):
            pairs = _floor(0.2)(solver, X, dX, ops), ceiling(solver, X, dX, ops)
            return tuple(np.column_stack([p[i] for p in pairs]) for i in (0, 1))

    solver, model, engine, _ = _phase_stop_solver(
        make_newton,
        boundary,
        [[100.0, 0.5, 0.3]],
        [[1.0, 0.6, 1.0]],
        variables=[0, 1, 2],
    )
    solver.run_timestep(1.0, 0.0)
    assert np.allclose(engine.dX, [0.3, 0.18, 0.3])  # min(0.3 / 0.6, 0.3 / 1.0) on all


def test_phase_stop_limits_the_stops_per_cell_and_attempt(make_newton):
    calls = []

    # block 0 always crosses halfway, block 1 from the second call on
    def boundary(solver, X, dX, ops):
        calls.append(None)
        return np.ones(2), np.array([2.0, 2.0 if len(calls) > 1 else 0.5])

    X, dX = [[1.0, 0.5, 0.3]] * 2, [[0.0, 0.1, 0.1]] * 2
    residuals = [1.0, 0.5, 0.25, 0.125, 1e-9]  # no stationary point
    solver, model, engine, _ = _phase_stop_solver(
        make_newton, boundary, X, dX, res_seq=residuals, max_stops_per_cell=1
    )
    assert solver.run_timestep(1.0, 0.0) is True
    # four updates: block 0 stopped in the first, block 1 in the second
    assert len(calls) == 4
    assert solver.status.n_phase_stops == 2
    assert np.allclose(engine.dX.reshape(2, 3)[:, 1:], 0.05)
    engine._res_i = 0  # a new attempt counts from zero again
    assert solver.run_timestep(1.0, 0.0) is True
    assert solver.status.n_phase_stops == 2


def test_phase_stop_refreshes_gpu_operators_once_per_assembly(make_newton):
    class HookSolver(NewtonSolver):  # a residual hook that reads the operators too
        def compute_reservoir_residual(self):
            self.iterate_op_vals()
            return super().compute_reservoir_residual()

    def reads_twice(solver, X, dX, ops):
        solver.iterate_op_vals()
        return _floor(0.2)(solver, X, dX, ops)

    args = make_newton, reads_twice, [[100.0, 0.5, 0.3]], [[0.0, 0.0, 0.0]]
    solver, model, engine, _ = _phase_stop_solver(
        *args, res_seq=[1.0, 1.0, 1e-9], platform="gpu"
    )
    assert solver.run_timestep(1.0, 0.0) is True
    # one per update; the converged iterate reads none
    assert engine.n_op_vals_syncs == 2
    solver, model, engine, _ = _phase_stop_solver(
        *args, res_seq=[1.0, 1.0, 1e-9], platform="gpu"
    )
    hook = HookSolver(solver.spec).bind(model)
    assert hook.run_timestep(1.0, 0.0) is True
    # one per assembly, shared by the hook and the stop
    assert engine.n_op_vals_syncs == 3


@pytest.mark.parametrize(
    "mode, n_solid, after_chop",
    [("local", 0, False), (None, 0, False), ("global", 0, True), ("global", 1, False)],
)
def test_phase_stop_pipeline_order(make_newton, mode, n_solid, after_chop):
    # the global chop without solids scales all of dX by one factor: the stop then
    # judges the chopped update; otherwise it judges the raw Newton direction. The
    # recheck follows every correction that can move a stopped block.
    solver, model, engine, _ = _phase_stop_solver(
        make_newton, _floor(0.2), [[100.0, 0.5, 0.3]], [[1.0, 0.6, -0.2]]
    )
    solver.spec.chop.mode, solver.spec.obl_bounds.mode = mode, "obl_axes"
    engine.n_solid = n_solid
    names = [s.__name__.removeprefix("correct_") for s in solver.build_corrections()]
    chop = ["composition"] + ([f"chop_{mode}"] if mode else [])
    first = [*chop, "phase_stop"] if after_chop else ["phase_stop", *chop]
    assert names == [*first, "obl_axes", "recheck_phase_stop", "thermal"]


def test_phase_stop_rechecks_a_landing_the_composition_correction_moves(make_newton):
    # blocks 0 and 1 are stopped at z_1 = 0.2; the composition correction then moves
    # the landing of block 0 (as off the simplex), which is stopped again on the
    # corrected update, while block 2 that it moves without a stop keeps the move
    X = [[100.0, 0.5, 0.3]] * 3
    dX = [[1.0, 0.6, -0.2], [1.0, 0.6, -0.2], [1.0, 0.1, -0.2]]
    solver, model, engine, _ = _phase_stop_solver(make_newton, _floor(0.2), X, dX)

    def correct_composition():
        d = engine.dX.reshape(3, 3)
        d[0, 1:] += [0.1, 0.05]
        d[2, 1:] += [0.3, 0.05]

    engine.correct_composition = correct_composition
    assert solver.run_timestep(1.0, 0.0) is True
    d = engine.dX.reshape(3, 3)
    alpha = 0.3 / (0.3 + 0.1)  # the fraction to the boundary of the corrected update
    assert np.allclose(d[0, 1:], alpha * np.array([0.4, -0.05]))
    assert np.allclose(d[1], [1.0, 0.3, -0.1])  # the plain stop
    assert np.allclose(d[2], [1.0, 0.4, -0.15])  # not stopped: the move stays
    assert d[0, 0] == 1.0 and solver.status.n_phase_stops == 2  # one stop each


def test_phase_stop_rechecks_a_landing_the_obl_clamp_moves(make_newton):
    # the closure z_2 = 1 - z_0 - z_1 must not fall below 0.1: the stop takes the
    # iterate (0.2, 0.5) to (0.1, 0.8), the clamp z_0 >= 0.15 then to (0.15, 0.8), past
    # the target; the recheck stops the clamped update on it, inside the box
    def closure(solver, X, dX, ops):
        return 0.9 - X[:, 1] - X[:, 2], -dX[:, 1] - dX[:, 2]

    solver, model, engine, _ = _phase_stop_solver(
        make_newton, closure, [[100.0, 0.2, 0.5]], [[1.0, 0.2, -0.6]]
    )
    solver.spec.chop.mode, solver.spec.obl_bounds.mode = None, "obl_axes"

    def clamp():
        engine.dX[1] = min(engine.dX[1], engine.X[1] - 0.15)

    engine.correct_obl_axes = clamp
    assert solver.run_timestep(1.0, 0.0) is True
    assert np.allclose(engine.dX, [1.0, 0.04, -0.24])  # to (0.16, 0.74): z_2 = 0.1
    assert solver.status.n_phase_stops == 1


def test_phase_stop_rechecks_a_composition_chop_of_a_pressure_stop(make_newton):
    # the boundary z = 0.2 - 1e-3 (p - 100) moves with pressure: the stop scales the
    # update of p and z by 5/6, the chop that of z alone by 0.6, which carries the
    # landing across; the recheck stops the chopped update on the boundary
    def boundary(solver, X, dX, ops):
        return X[:, 1] - 0.2 + 1e-3 * (X[:, 0] - 100.0), dX[:, 1] + 1e-3 * dX[:, 0]

    solver, model, engine, _ = _phase_stop_solver(
        make_newton, boundary, [[100.0, 0.25]], [[80.0, -0.02]], variables=[0, 1]
    )

    def chop():  # of the composition, to a change of 0.01
        engine.dX[1] *= min(1.0, 0.01 / abs(engine.dX[1]))

    engine.correct_chop_local = chop
    assert solver.run_timestep(1.0, 0.0) is True
    assert np.allclose(engine.dX, [80.0 * 5 / 6 * 15 / 17, -0.01 * 15 / 17])
    assert solver.status.n_phase_stops == 1


def test_phase_stop_overridden_by_a_smaller_chop_is_refunded(make_newton):
    # z_1 = 0.35 must not fall below 0.2, one stop per block. Iteration 1: the stop cuts
    # the decrement 0.5 to 0.15 and the chop to 0.1, so the block lands at 0.25 as with
    # the chop alone and keeps its stop; iteration 2 spends it: the decrement 0.1 ends
    # at 0.2 instead of 0.15
    args = make_newton, _floor(0.2), [[100.0, 0.35]], [[0.0, 0.0]]
    solver, model, engine, _ = _phase_stop_solver(
        *args, res_seq=(1.0, 0.5, 1e-9), max_stops_per_cell=1
    )
    decrements, landings = iter([0.5, 0.1]), []

    def solve():  # the Newton update of the iteration
        engine.dX[:] = [0.0, next(decrements)]
        return 0

    def chop():  # of the composition, to a change of 0.1
        engine.dX[1] *= min(1.0, 0.1 / abs(engine.dX[1]))

    def apply_update(dt):
        engine.X -= engine.dX
        landings.append(engine.X[1])

    engine.solve_linear_equation, engine.correct_chop_local = solve, chop
    engine.apply_update = apply_update
    assert solver.run_timestep(1.0, 0.0) is True
    assert np.allclose(landings, [0.25, 0.2]) and solver.status.n_phase_stops == 1


def test_phase_stop_lands_on_the_boundary_of_a_damped_update(make_newton):
    # the engine applies X - c dX: with c = 0.5 the decrement 0.8 of z_1 = 0.5 is cut to
    # 0.6, which lands on 0.2 and spends the block's one stop
    args = make_newton, _floor(0.2), [[100.0, 0.5]], [[0.0, 0.0]]
    solver, model, engine, _ = _phase_stop_solver(*args, max_stops_per_cell=1)
    landings = []

    def solve():
        engine.dX[:] = [0.0, 0.8]
        engine.newton_update_coefficient = 0.5  # e.g. set by a pre-routine
        return 0

    def apply_update(dt):
        engine.X -= engine.newton_update_coefficient * engine.dX
        landings.append(engine.X[1])

    engine.solve_linear_equation, engine.apply_update = solve, apply_update
    assert solver.run_timestep(1.0, 0.0) is True
    assert np.allclose(landings, [0.2]) and solver.status.n_phase_stops == 1


@pytest.mark.parametrize(
    "variables, state, match",
    [([1], None, "all or none of the fluid"), ([1, 2], "PH", "thermal variable")],
)
def test_phase_stop_variables_validation(make_newton, variables, state, match):
    # the composition correction projects the fluid compositions as one group, and the
    # thermal correction of a PH/PS state rewrites the thermal variable after the stop
    from darts.physics.base.physics import PhysicsBase

    args = make_newton, _floor(0.2), [[100.0, 0.5, 0.3]], [[0.0] * 3]
    solver, model, *_ = _phase_stop_solver(*args, variables=variables)
    if state:
        model.physics.nc = 2  # [p, z_0, h]
        model.physics.state_spec = PhysicsBase.StateSpecification[state]
    with pytest.raises(ValueError, match=match):
        solver.build_corrections()


@pytest.mark.parametrize("norm, syncs", [("L2", 1), ("L1", 0), ("LINF", 0)])
def test_phase_stop_reuses_the_operators_the_residual_copied(make_newton, norm, syncs):
    # the L1 and LINF norms of a GPU engine copy op_vals_arr to the host themselves
    from darts.nonlinear_solvers import Norm

    solver, model, engine, _ = _phase_stop_solver(
        make_newton, _floor(0.2), [[100.0, 0.5, 0.3]], [[0.0, 0.0, 0.0]], platform="gpu"
    )
    solver.spec.norm = Norm[norm]
    assert solver.run_timestep(1.0, 0.0) is True
    assert engine.n_apply_update == 1 and engine.n_op_vals_syncs == syncs


def test_phase_stop_refreshes_gpu_operators_after_an_update(make_newton):
    class TrialSolver(NewtonSolver):  # a trial assembly of the updated state
        def update(self, dt):
            super().update(dt)
            self.engine.assemble_linear_system(dt)
            self.iterate_op_vals()

    solver, model, engine, _ = _phase_stop_solver(
        make_newton, _floor(0.2), [[100.0, 0.5, 0.3]], [[0.0, 0.0, 0.0]], platform="gpu"
    )
    trial = TrialSolver(solver.spec).bind(model)
    assert trial.run_timestep(1.0, 0.0) is True
    # one copy for the stop and one for the trial assembly
    assert engine.n_apply_update == 1 and engine.n_op_vals_syncs == 2
    trial.iterate_op_vals()  # the converged iterate's assembly: one copy, then current
    trial.iterate_op_vals()
    assert engine.n_op_vals_syncs == 3
    trial.invalidate_op_vals()  # e.g. after an assembly of its own
    trial.iterate_op_vals()
    assert engine.n_op_vals_syncs == 4


def test_phase_stop_cpu_reads_the_operators_in_place(make_newton):
    solver, model, engine, _ = _phase_stop_solver(
        make_newton, _floor(0.2), [[100.0, 0.5, 0.3]], [[0.0, 0.0, 0.0]]
    )
    assert np.shares_memory(solver.iterate_op_vals(), engine.op_vals_arr)
    solver.run_timestep(1.0, 0.0)
    assert engine.n_op_vals_syncs == 0


@pytest.mark.parametrize("fails", [False, True])
def test_phase_stop_gpu_refresh_without_the_binding_uses_the_l1_norm(
    make_newton, fails
):
    from darts.engines import sim_params

    L1, L2 = int(sim_params.L1), int(sim_params.L2)
    solver, model, engine, _ = _phase_stop_solver(
        make_newton, _floor(0.2), [[100.0, 0.5, 0.3]], [[0.0, 0.6, 0.0]], platform="gpu"
    )
    engine.sync_op_vals_to_host = None  # an engine build without the binding
    norms, residual = [], engine.calc_newton_residual

    def recording():
        norms.append(engine.residual_norm_type)
        if engine.residual_norm_type != L1:
            return residual()
        if fails:
            raise RuntimeError("device copy failed")
        return 0.0

    engine.calc_newton_residual = recording
    if fails:
        with pytest.raises(RuntimeError, match="device copy"):
            solver.run_timestep(1.0, 0.0)
        assert norms == [L2, L1]
    else:
        assert solver.run_timestep(1.0, 0.0) is True
        assert norms == [L2, L1, L2]  # residual, refresh for the stop, residual
    assert engine.residual_norm_type == L2


@pytest.mark.parametrize(
    "kwargs, error",
    [
        (dict(boundary=1.0), TypeError),
        (dict(boundary=[]), TypeError),
        (dict(boundary=[_floor(0.2), None]), TypeError),
        (dict(variables=[]), ValueError),
        (dict(variables=[-1]), ValueError),
        (dict(variables=[1, 1]), ValueError),
        (dict(variables=[True]), ValueError),
        (dict(variables=1), ValueError),
        (dict(max_stops_per_cell=0), ValueError),
        (dict(max_stops_per_cell=1.5), ValueError),
        (dict(max_stops_per_cell=True), ValueError),
    ],
)
def test_phase_stop_spec_validation(kwargs, error):
    from darts.nonlinear_solvers import PhaseStopSpec

    with pytest.raises(error):
        PhaseStopSpec(**kwargs)


def test_phase_stop_spec_is_revalidated_per_timestep(make_newton):
    solver, *_ = _phase_stop_solver(
        make_newton, _floor(0.2), [[1.0, 0.5, 0.3]], [[0.0] * 3]
    )
    solver.spec.phase_stop.max_stops_per_cell = 0  # bypasses __post_init__
    with pytest.raises(ValueError, match="max_stops_per_cell"):
        solver.run_timestep(1.0, 0.0)


@pytest.mark.parametrize("variables, nc", [([3], 3), (None, 1)])
def test_phase_stop_variables_must_be_state_variables(make_newton, variables, nc):
    solver, model, *_ = _phase_stop_solver(
        make_newton, _floor(0.2), [[1.0, 0.5, 0.3]], [[0.0] * 3], variables=variables
    )
    model.physics.nc = nc
    with pytest.raises(ValueError, match="below n_vars"):
        solver.build_corrections()


def test_phase_stop_serializes_with_its_boundary():
    from darts.nonlinear_solvers import PhaseStopSpec

    g = _floor(0.2)
    d = NewtonSpec(phase_stop=PhaseStopSpec(boundary=g, variables=[1, 2])).to_dict()
    assert d["phase_stop"]["boundary"] is g and d["phase_stop"]["variables"] == [1, 2]
    assert d["phase_stop"]["max_stops_per_cell"] is None


def test_mechanics_solver_ignores_the_phase_stop(make_mechanics):
    from darts.nonlinear_solvers import PhaseStopSpec

    def never(solver, X, dX, ops):
        raise AssertionError("the mechanics update has no correction pipeline")

    spec = NewtonSpec(phase_stop=PhaseStopSpec(boundary=never))
    solver, model, engine, _ = make_mechanics(spec=spec)
    assert solver.run_timestep(1.0, 0.0)
    assert "apply_newton_update" in engine.log
