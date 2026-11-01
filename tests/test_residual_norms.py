"""
NaN propagation of the residual norms: a NaN in one RHS entry makes every norm whose
rows include that entry NaN, so the Newton iteration fails instead of converging. The
NaN goes into the first variable of a block, so finite entries follow it.

Run:  python -m pytest tests/test_residual_norms.py -q
"""

import importlib.util
import os
import shutil
from pathlib import Path

import numpy as np
import pytest

MODELS_DIR = Path(__file__).resolve().parents[1] / "models"
VERTICAL = "dfm_well/2ph_2comp_isothermal_dfm_vertical_well_vs_olga"


def _model(name, work, monkeypatch, platform):
    """Model `name` of models/, initialised in a copy of its directory and assembled
    at its first timestep."""
    from darts.engines import redirect_darts_output

    shutil.copytree(MODELS_DIR / name, work)
    monkeypatch.chdir(work)
    spec = importlib.util.spec_from_file_location("norm_model", work / "model.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    redirect_darts_output("run.log")
    m = module.Model()
    m.init(platform=platform)
    m.set_output()
    dt = m.ts_control.dt_first
    if m.has_dfm_well:
        m.assemble_dfm_linear_system(dt, 0.0, 0)
    else:
        m.physics.engine.assemble_linear_system(dt)
    m.apply_rhs_flux(dt, 0.0)
    return m


def test_cpu_norms_propagate_nan(tmp_path, monkeypatch):
    from darts.engines import sim_params

    m = _model(VERTICAL, tmp_path / "vertical", monkeypatch, "cpu")
    e, nv, w = m.physics.engine, m.physics.n_vars, m.reservoir.wells[0]
    rhs, volume = np.asarray(e.RHS), np.asarray(m.reservoir.mesh.volume)

    def norms():
        out = {}
        for norm in ("L1", "L2", "LINF"):
            e.residual_norm_type = int(getattr(sim_params, norm))
            out[f"newton {norm}"] = e.calc_newton_residual()
            out[f"well {norm}"] = e.calc_well_residual()
        for method in (1, 2):
            out[f"coupled {method}"] = e.calc_coupled_well_reservoir_residual(method)
        return out

    def nan_norms(block):
        """The norms that are NaN with a NaN in the first entry of block."""
        value, rhs[block * nv] = rhs[block * nv], np.nan
        out = {k for k, v in norms().items() if np.isnan(v)}
        rhs[block * nv] = value
        return out

    assert all(np.isfinite(v) for v in norms().values())
    coupled = {"coupled 1", "coupled 2"}
    # method 2 skips blocks of 1e10 m3 or more, which stand for boundaries
    reservoir = next(
        i for i in range(m.reservoir.mesh.n_res_blocks) if volume[i] < 1e10
    )
    assert nan_norms(reservoir) == {"newton L1", "newton L2", "newton LINF"} | coupled
    assert nan_norms(w.well_head_idx + 1) == coupled  # an unperforated DFM segment
    # the L2 well norm covers the EPM wells only
    assert nan_norms(w.well_head_idx) == {"well L1", "well LINF"} | coupled


@pytest.mark.skipif(os.environ.get("TEST_GPU") != "1", reason="GPU lane only")
def test_gpu_l2_norm_propagates_nan(tmp_path, monkeypatch):
    from darts.engines import copy_data_to_device, sim_params

    m = _model("2ph_do", tmp_path / "2ph_do", monkeypatch, "gpu")
    e = m.physics.engine
    # one thread block of the device reduction, whose result then repeats bitwise
    assert m.reservoir.mesh.n_res_blocks <= 256
    e.residual_norm_type = int(sim_params.L2)
    first = np.float64(e.calc_newton_residual())
    assert np.isfinite(first)
    assert np.float64(e.calc_newton_residual()).view(np.uint64) == first.view(np.uint64)
    np.asarray(e.RHS)[0] = np.nan
    copy_data_to_device(e.RHS, e.get_RHS_d())
    assert np.isnan(e.calc_newton_residual())
