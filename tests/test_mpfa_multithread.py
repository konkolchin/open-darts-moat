"""
Multi-threaded Jacobian assembly of the MPFA engine (``engine_super_mp_cpu``).

Each OpenMP thread assembles the block rows ``[row_thread_starts[id], row_thread_starts[id + 1])``
of the Jacobian and the residual, every row in the same order as a single thread does, so with a
direct linear solver a run gives the same solution, bit for bit, for any number of threads.
The test runs ``models/2ph_do_thermal_mpfa`` (thermal dead oil on the unstructured wedge mesh,
MPFA discretization of the C++ discretizer) for 20 days on one and on several threads, with the
wells of the model on BHP control and with the injector on a volumetric water rate.
"""

import os
import shutil
import sys
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pytest

MODELS = Path(__file__).resolve().parents[1] / "models"
MODULES = ("model", "main", "reservoir")
N_THREADS = (2, 4, 8)
DAYS = 20.0
P_INIT = 200.0  # initial pressure of the model [bar]
INJ_RATE = 5.0  # water injection rate of the rate-controlled case [m3/day]


def _omp_available():
    try:
        from darts.engines import (
            set_num_threads,  # noqa: F401  (bound only in OpenMP builds)
        )
    except ImportError:
        return False
    return True


pytestmark = pytest.mark.skipif(
    not _omp_available(), reason="darts built without OpenMP"
)


@contextmanager
def model_copy(name, tmp_path):
    folder = tmp_path / name
    shutil.copytree(
        MODELS / name,
        folder,
        ignore=shutil.ignore_patterns("__pycache__", "output*", "sol_*"),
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


@contextmanager
def omp_threads(n):
    from darts.engines import get_num_threads, set_num_threads

    n0 = get_num_threads()
    set_num_threads(n)
    try:
        yield
    finally:
        set_num_threads(n0)


def run_mpfa(n_threads, control, tmp_path):
    """
    Reservoir pressures, state of all blocks and (time steps, wasted time steps, Newton
    iterations) of 2ph_do_thermal_mpfa after DAYS on n_threads OpenMP threads.
    """
    from darts.engines import redirect_darts_output, well_control_iface
    from darts.linear_solvers import SuperLUSolverSpec

    with (
        omp_threads(n_threads),
        model_copy("2ph_do_thermal_mpfa", tmp_path / f"{control}_{n_threads}"),
    ):
        from model import Model

        class ControlledModel(Model):
            def set_solver(self):
                # a direct solver: the threaded Krylov reductions would add round-off of their own
                super().set_solver()
                self.linear_solver.spec = SuperLUSolverSpec()

            def set_boundary_conditions(self):
                super().set_boundary_conditions()
                if control == "rate":
                    self.physics.set_well_controls(
                        wctrl=self.reservoir.wells[1].control,
                        control_type=well_control_iface.VOLUMETRIC_RATE,
                        is_inj=True,
                        target=INJ_RATE,
                        phase_name="wat",
                        inj_composition=self.inj[:-1],
                        inj_temp=self.inj[-1],
                    )

        redirect_darts_output("darts.log")
        m = ControlledModel(discr_type="mpfa", mesh_file="meshes/wedge.msh")
        m.init()
        m.set_output(output_folder="output", save_initial=False, verbose=0)
        m.run(
            days=DAYS,
            save_well_data=False,
            save_well_data_after_run=False,
            save_reservoir_data=False,
            verbose=0,
        )
        X = np.array(m.physics.engine.X, copy=True)
        p = X[: m.reservoir.mesh.n_res_blocks * m.physics.n_vars : m.physics.n_vars]
        s = m.nonlinear_solver.stats
        return (
            p,
            X,
            (
                int(s.n_timesteps_total),
                int(s.n_timesteps_wasted),
                int(s.n_newton_total),
            ),
        )


@pytest.mark.parametrize("control", ["bhp", "rate"])
def test_mpfa_assembly_independent_of_thread_count(control, tmp_path):
    p1, X1, stats1 = run_mpfa(1, control, tmp_path)
    assert np.abs(p1 - P_INIT).max() > 1.0, "the wells did not perturb the reservoir"
    for n in N_THREADS:
        _, Xn, statsn = run_mpfa(n, control, tmp_path)
        assert statsn == stats1, (n, stats1, statsn)
        np.testing.assert_array_equal(Xn, X1, err_msg=f"{n} threads")
