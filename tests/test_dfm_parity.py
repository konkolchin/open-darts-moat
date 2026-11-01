"""
The native DFM backend against the Python backend on the vertical and coupled models of
models/dfm_well, both with 'OBL' properties: the velocities and their derivatives, the
well rows of the Jacobian and the residual of every assembly of the first 10 timesteps
and the final state are equal on raw bits.
"""

import importlib.util
import shutil
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("darts.engines")

MODELS_DIR = Path(__file__).resolve().parents[1] / "models" / "dfm_well"
MODELS = {
    "coupled": "2ph_1comp_coupled_dfm_well_reservoir",
    "vertical": "2ph_2comp_isothermal_dfm_vertical_well_vs_olga",
}
STEPS = 10


class _Done(Exception):
    """Ends a run after STEPS accepted timesteps."""


def record(name, work, backend, patch):
    """Run the CI driver of model name for STEPS timesteps with backend; return the
    arrays of every assembly and the final state."""
    from darts.engines import redirect_darts_output
    from darts.pipes.pipe import Pipe

    shutil.copytree(MODELS_DIR / MODELS[name], work)
    patch.chdir(work)
    init, kw = Pipe.__init__, dict(prop_eval_method="OBL", backend=backend)
    patch.setattr(Pipe, "__init__", lambda s, *a, **k: init(s, *a, **{**k, **kw}))
    spec = importlib.util.spec_from_file_location(
        f"parity_{backend}", work / "model.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    redirect_darts_output("run.log")
    m = module.Model()
    m.init(platform="cpu")
    m.set_output()
    e, nv, w = m.physics.engine, m.physics.n_vars, m.reservoir.wells[0]
    a, b = w.well_head_idx, w.well_head_idx + w.num_segments
    calls, assemble = [], m.assemble_dfm_linear_system
    after = m.after_converged_timestep

    def assemble_dfm_linear_system(dt, t, iter_counter):
        rc = assemble(dt, t, iter_counter)
        rows = np.asarray(e.jac_rows)
        jac = np.asarray(e.jac_vals)[rows[a] * nv * nv : rows[b] * nv * nv]
        rhs = np.asarray(e.RHS)[a * nv : b * nv]
        arrays = (w.phases_vels, w.phases_vels_ders, jac, rhs)
        calls.append((rc, *(np.array(x) for x in arrays)))
        return rc

    def after_converged_timestep():
        after()
        if e.n_accepted_steps == STEPS:
            raise _Done

    m.assemble_dfm_linear_system = assemble_dfm_linear_system
    m.after_converged_timestep = after_converged_timestep
    with pytest.raises(_Done):
        m.run(save_well_data=False, save_reservoir_data=False, verbose=0)
    return calls, np.array(e.X)


@pytest.mark.parametrize("name", MODELS)
def test_native_equals_python(name, tmp_path, monkeypatch):
    runs = {}
    for backend in ("python", "native"):
        with monkeypatch.context() as patch:
            runs[backend] = record(name, tmp_path / backend, backend, patch)
    (python, x_python), (native, x_native) = runs["python"], runs["native"]
    assert len(native) == len(python) > STEPS
    for k, (call, reference) in enumerate(zip(native, python, strict=True)):
        assert call[0] == reference[0] == 0, k
        for got, expected in zip(call[1:], reference[1:], strict=True):
            assert got.tobytes() == expected.tobytes(), k
    assert x_native.tobytes() == x_python.tobytes()
