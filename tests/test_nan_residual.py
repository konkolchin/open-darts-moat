"""A NaN in the residual fails the convergence test, and a NaN in the solution fails the solve.

The engine norms keep a NaN in the residual, so the Newton loops reject the step: the flow norms
on ``models/2ph_do`` (two wells) and both mechanics engines on
``models/1ph_1comp_poroelastic_analytics`` (no wells, so their well residual is a 0/0 that must
stay 0). SuperLU returns success with a NaN solution for a NaN right-hand side; the engines report
that solve as failed. Each test runs on a copy of the model folder in ``tmp_path``.
"""

import math
import os
import shutil
import sys
from contextlib import contextmanager
from functools import partial
from pathlib import Path

import pytest

MODELS = Path(__file__).resolve().parents[1] / "models"
MODULES = ("model", "main", "reservoir")
MECH_ENGINES = [
    ("terzaghi", "pm_discretizer"),  # engine_pm_cpu
    ("terzaghi", "mech_discretizer"),  # engine_super_elastic_cpu
    ("bai", "mech_discretizer"),  # engine_super_elastic_cpu, thermal
]


@contextmanager
def model_copy(name, tmp_path):
    folder = tmp_path / name
    shutil.copytree(
        MODELS / name, folder, ignore=shutil.ignore_patterns("__pycache__", "output*")
    )
    cwd, path = os.getcwd(), list(sys.path)
    os.chdir(folder)
    sys.path.insert(0, str(folder))
    for module in MODULES:
        sys.modules.pop(module, None)
    try:
        yield folder
    finally:
        os.chdir(cwd)
        sys.path[:] = path
        for module in MODULES:
            sys.modules.pop(module, None)


def poisoned(engine, index, evaluate):
    """``evaluate()`` with ``RHS[index]`` set to NaN, then the entry restored."""
    rhs = engine.RHS
    saved = rhs[index]
    rhs[index] = float("nan")
    try:
        return evaluate()
    finally:
        rhs[index] = saved


def rejects_nan_at_convergence(solver, hook, engine, index, dt):
    """Run one timestep in which ``RHS[index]`` turns NaN at the residual evaluation that would
    converge; True if the step is rejected."""
    original = getattr(solver, hook)
    state = {"poisoned": False}

    def converging_with_nan():
        residual = original()
        clean = max(residual) if isinstance(residual, tuple) else residual
        if not state["poisoned"] and clean < solver.spec.tolerance:
            state["poisoned"] = True
            engine.RHS[index] = float("nan")
            residual = original()
        return residual

    setattr(solver, hook, converging_with_nan)
    try:
        converged = solver.run_timestep(dt, engine.t)
    finally:
        delattr(solver, hook)
    assert state["poisoned"], "the step never reached a converging residual"
    return not converged


@pytest.fixture
def superlu():
    """``SuperLUSolverSpec``; skips in a build without the open-source solver registry."""
    solvers = pytest.importorskip("darts.linear_solvers")
    if not getattr(solvers, "_have_compiled_solvers", False):
        pytest.skip("open-source solver registry not available in this build")
    return solvers.SuperLUSolverSpec()


def fails_on_a_nan_solution(model, spec, index, dt):
    """Solve with ``spec`` as assembled (must succeed) and with ``RHS[index]`` set to NaN; True if
    the engine reports the second solve as failed (2)."""
    model.linear_solver.update_solver(spec=spec)
    engine = model.physics.engine
    engine.assemble_linear_system(dt)
    assert engine.solve_linear_equation() == 0
    engine.assemble_linear_system(dt)
    engine.RHS[index] = float("nan")
    return engine.solve_linear_equation() == 2


def test_flow_norms_keep_a_nan(tmp_path):
    from darts.engines import redirect_darts_output, sim_params

    with model_copy("2ph_do", tmp_path):
        from model import Model

        redirect_darts_output(str(tmp_path / "darts.log"))
        m = Model()
        m.init(platform="cpu")
        m.set_output(output_folder=str(tmp_path / "output"))
        m.run(days=20.0, save_well_data=False, save_reservoir_data=False, verbose=0)
        e = m.physics.engine
        e.assemble_linear_system(1.0)
        nv = e.get_n_vars()
        well = m.reservoir.wells[0]
        reservoir_rows = (10 * nv, 10 * nv + nv - 1)
        well_rows = (
            well.well_head_idx * nv,
            (well.well_body_idx + well.perforations[0][0]) * nv,
        )
        for norm in ("L1", "L2", "LINF"):
            e.residual_norm_type = int(getattr(sim_params, norm))
            assert math.isfinite(e.calc_newton_residual())
            assert math.isfinite(e.calc_well_residual())
            for row in reservoir_rows:
                assert math.isnan(poisoned(e, row, e.calc_newton_residual)), norm
                for method in (1, 2):
                    coupled = partial(e.calc_coupled_well_reservoir_residual, method)
                    assert math.isnan(poisoned(e, row, coupled)), (norm, method)
            for row in well_rows:
                assert math.isnan(poisoned(e, row, e.calc_well_residual)), norm
        assert rejects_nan_at_convergence(
            m.nonlinear_solver, "compute_reservoir_residual", e, reservoir_rows[0], 5.0
        )


@pytest.mark.parametrize("case, discretizer", MECH_ENGINES)
def test_mechanics_norms_keep_a_nan(tmp_path, case, discretizer):
    from darts.engines import redirect_darts_output, set_num_threads

    with model_copy("1ph_1comp_poroelastic_analytics", tmp_path):
        from model import Model

        set_num_threads(1)  # the mechanics models require one OpenMP thread
        redirect_darts_output(str(tmp_path / "darts.log"))
        m = Model(case=case, discretizer=discretizer, mesh="hex")
        m.init()
        m.set_output(output_folder=str(tmp_path / "sol"))
        e = m.physics.engine
        e.find_equilibrium = False
        steps = m.idata.sim.time_steps
        for dt in steps[:2]:
            m.ts_control.dt_first = m.ts_control.dt_max = dt
            m.run(dt)
        e.assemble_linear_system(float(steps[2]))
        nv = e.get_n_vars()
        rows = {0: 10 * nv + e.P_VAR, 1: 10 * nv + e.U_VAR}  # dev_p, dev_u
        if case == "bai":
            rows[2] = 10 * nv + e.T_VAR  # dev_e
        dev = list(e.calc_newton_dev())
        assert all(math.isfinite(dev[k]) for k in rows), dev
        assert e.calc_well_residual() == 0.0  # no wells: a zero norm, not NaN
        for k, row in rows.items():
            assert math.isnan(poisoned(e, row, e.calc_newton_dev)[k]), k
        assert rejects_nan_at_convergence(
            m.nonlinear_solver, "compute_mech_residual", e, rows[0], float(steps[2])
        )


def test_flow_solve_rejects_a_nan_solution(tmp_path, superlu):
    from darts.engines import redirect_darts_output

    with model_copy("2ph_do", tmp_path):
        from model import Model

        redirect_darts_output(str(tmp_path / "darts.log"))
        m = Model()
        m.init(platform="cpu")
        row = m.reservoir.wells[0].well_head_idx * m.physics.engine.get_n_vars()
        assert fails_on_a_nan_solution(m, superlu, row, 1.0)


@pytest.mark.parametrize("case, discretizer", MECH_ENGINES)
def test_mechanics_solve_rejects_a_nan_solution(tmp_path, superlu, case, discretizer):
    from darts.engines import redirect_darts_output, set_num_threads

    with model_copy("1ph_1comp_poroelastic_analytics", tmp_path):
        from model import Model

        set_num_threads(1)  # the mechanics models require one OpenMP thread
        redirect_darts_output(str(tmp_path / "darts.log"))
        m = Model(case=case, discretizer=discretizer, mesh="hex")
        m.init()
        e = m.physics.engine
        row, dt = 10 * e.get_n_vars() + e.P_VAR, float(m.idata.sim.time_steps[0])
        assert fails_on_a_nan_solution(m, superlu, row, dt)
