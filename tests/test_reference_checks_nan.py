"""A NaN or inf fails the reference checks of the model test suite.

``check_performance`` (``darts.tools.cicd_tools``), ``THMCModel.check_performance_data``,
``compare_vtk_with_ref`` (``darts.tools.vtk_io``) and ``compare_well_time_series_frames``
(``models/compare_well_time_series.py``) decide the verdicts of
``models/run_test_suite2.py``. Each test compares a small result with its reference:
equal or within tolerance passes, beyond tolerance fails, and a NaN or inf in the
current or the reference values fails wherever it is.
"""

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

MODELS = Path(__file__).resolve().parents[1] / "models"
NAN, INF = float("nan"), float("inf")

# the differences of an inf in both arrays (inf - inf, inf / inf) warn 'invalid value'
pytestmark = pytest.mark.filterwarnings("ignore:invalid value:RuntimeWarning")

# (where, value): a non-finite value in the current results, the reference or both
NON_FINITE = [
    (where, value)
    for where in ("current", "reference", "both")
    for value in (NAN, INF, -INF)
]


@pytest.fixture(autouse=True)
def single_thread_cpu(monkeypatch, tmp_path):
    """The tolerances of a single-thread CPU run; the plots of a failure go to tmp_path."""
    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    monkeypatch.delenv("TEST_GPU", raising=False)
    monkeypatch.chdir(tmp_path)


def poison(cur, ref, where, index, value):
    """``cur`` and ``ref`` with ``value`` at ``index`` of the arrays ``where`` names."""
    cur, ref = np.array(cur, dtype=float), np.array(ref, dtype=float)
    if where in ("current", "both"):
        cur[index] = value
    if where in ("reference", "both"):
        ref[index] = value
    return cur, ref


# --- darts.tools.cicd_tools.check_performance: reservoir and well blocks
N_RES, N_WELL = 6, 2
SOLUTION = np.column_stack(
    [np.linspace(100.0, 200.0, N_RES + N_WELL), np.linspace(0.1, 0.8, N_RES + N_WELL)]
).ravel()


def stub_model(solution):
    """What check_performance reads from a model: 6 reservoir and 2 well blocks."""
    stats = SimpleNamespace(
        n_timesteps_total=10,
        n_timesteps_wasted=0,
        n_newton_total=20,
        n_newton_wasted=0,
        n_linear_total=40,
        n_linear_wasted=0,
    )
    return SimpleNamespace(
        reservoir=SimpleNamespace(
            mesh=SimpleNamespace(n_res_blocks=N_RES, n_blocks=N_RES + N_WELL)
        ),
        physics=SimpleNamespace(
            engine=SimpleNamespace(X=np.asarray(solution, dtype=float)),
            n_vars=2,
            vars=["pressure", "z"],
            n_ops=4,
            axes_step=[1.0, 0.1],
            axes_origin=[0.0, 0.0],
        ),
        nonlinear_solver=SimpleNamespace(stats=stats),
        timer=SimpleNamespace(
            node={"simulation": SimpleNamespace(get_timer=lambda: 0.0)}
        ),
    )


def run_check_performance(cur, ref, tmp_path):
    from darts.tools.cicd_tools import check_performance, save_performance_data

    ref_file = str(tmp_path / "ref" / "perf.pkl")
    save_performance_data(stub_model(ref), file_name=ref_file)
    return check_performance(stub_model(cur), perf_file=ref_file)


@pytest.mark.parametrize("scale", [0.0, 1e-13, 1e-6])
def test_check_performance_finite(scale, tmp_path):
    cur = SOLUTION * (1.0 + scale)
    assert run_check_performance(cur, SOLUTION, tmp_path) == int(scale > 1e-9)


@pytest.mark.parametrize("index", [0, 2 * N_RES + 1], ids=["reservoir", "well"])
@pytest.mark.parametrize("where,value", NON_FINITE)
def test_check_performance_non_finite(where, value, index, tmp_path):
    cur, ref = poison(SOLUTION, SOLUTION, where, index, value)
    assert run_check_performance(cur, ref, tmp_path) == 1


@pytest.mark.parametrize("value", [NAN, INF, -INF])
def test_check_performance_constant_reference(value, tmp_path):
    """A well variable that is constant in the reference is compared by its scale."""
    ref = SOLUTION.copy()
    ref[2 * N_RES + 1 :: 2] = 0.5  # z of both well blocks
    assert run_check_performance(ref, ref, tmp_path) == 0
    cur, _ = poison(ref, ref, "current", 2 * N_RES + 1, value)
    assert run_check_performance(cur, ref, tmp_path) == 1


# --- THMCModel.check_performance_data: the mechanics models, per reported timestep
N_BLOCKS = 5
MECH_SOLUTION = np.column_stack(
    [
        np.linspace(100.0, 150.0, N_BLOCKS),  # p
        np.linspace(1e-3, 5e-3, N_BLOCKS),  # ux
        np.linspace(-2e-3, 2e-3, N_BLOCKS) + 1e-4,  # uy
        np.linspace(4e-3, 8e-3, N_BLOCKS),  # uz
    ]
).ravel()


def run_check_performance_data(cur, ref):
    from darts.models.thmc_model import THMCModel

    def data(solution):
        return {
            "solution": np.array(solution, dtype=float),
            "variables": ["p", "ux", "uy", "uz"],
            "reservoir blocks": N_BLOCKS,
            "newton iterations": 12,
        }

    # the check reads no model state
    return THMCModel.__new__(THMCModel).check_performance_data(data(ref), data(cur), 0)


@pytest.mark.parametrize("scale", [0.0, 1e-9, 1e-2])
def test_check_performance_data_finite(scale):
    cur = MECH_SOLUTION * (1.0 + scale)
    assert run_check_performance_data(cur, MECH_SOLUTION) == int(scale > 1e-4)


@pytest.mark.parametrize("index", [0, 4 * N_BLOCKS - 1], ids=["p", "uz"])
@pytest.mark.parametrize("where,value", NON_FINITE)
def test_check_performance_data_non_finite(where, value, index):
    cur, ref = poison(MECH_SOLUTION, MECH_SOLUTION, where, index, value)
    assert run_check_performance_data(cur, ref) == 1


# --- darts.tools.vtk_io.compare_vtk_with_ref: THM_vs_nucleus_of_strain, displaced fault
PRESSURE = np.array([200.0, 210.0])


def compare_vtk(cur, ref, tmp_path):
    import meshio

    from darts.tools.vtk_io import compare_vtk_with_ref

    points = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 1]], float)
    cells = [("tetra", np.array([[0, 1, 2, 3], [1, 2, 3, 4]]))]
    files = []
    for name, pressure in (("cur.vtu", cur), ("ref.vtu", ref)):
        files.append(str(tmp_path / name))
        mesh = meshio.Mesh(points, cells, cell_data={"pressure": [pressure]})
        meshio.write(files[-1], mesh)
    return compare_vtk_with_ref(*files, props=["pressure"])


@pytest.mark.parametrize("scale", [0.0, 1e-9, 1e-4])
def test_compare_vtk_finite(scale, tmp_path):
    cur = PRESSURE * (1.0 + scale)
    assert compare_vtk(cur, PRESSURE, tmp_path) == int(scale > 1e-6)


@pytest.mark.parametrize("where,value", NON_FINITE)
def test_compare_vtk_non_finite(where, value, tmp_path):
    cur, ref = poison(PRESSURE, PRESSURE, where, 1, value)
    assert compare_vtk(cur, ref, tmp_path) == 1


# --- models/compare_well_time_series.py: the well time-series of every suite model
RATES = np.array([100.0, 101.0, 102.0, 103.0])


def compare_frames(cur, ref, monkeypatch):
    monkeypatch.syspath_prepend(str(MODELS))
    sys.modules.pop("compare_well_time_series", None)
    from compare_well_time_series import compare_well_time_series_frames

    def frame(rate):
        return pd.DataFrame({"time": [1.0, 2.0, 3.0, 4.0], "well_P1_rate": rate})

    return compare_well_time_series_frames(frame(cur), frame(ref), "cur.pkl", "ref.pkl")


@pytest.mark.parametrize("scale", [0.0, 1e-8, 1e-3])
def test_compare_well_time_series_finite(scale, monkeypatch):
    cur = RATES * (1.0 + scale)
    assert compare_frames(cur, RATES, monkeypatch) == int(scale > 1e-5)


@pytest.mark.parametrize("where,value", NON_FINITE)
def test_compare_well_time_series_non_finite(where, value, monkeypatch):
    cur, ref = poison(RATES, RATES, where, 2, value)
    assert compare_frames(cur, ref, monkeypatch) == 1
