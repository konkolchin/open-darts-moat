"""
The GPU solver options of GPUSolverSpec (cell_order, ilu0_decouple_rows, spmv_kernel) through the GPU engine:
each option, and all three together, reaches the chain the engine builds (its label in the engine output, no
"not applied" warning) and gives the solution of the default chain. The model is models/2ph_do on 20 x 20
cells with a horizontal producer through 10 cells, whose well row (12 blocks) is the only row the decoupling
takes out. Skipped without a GPU build or a GPU.

Run:  python -m pytest tests/test_gpu_solver_options_engine.py -q
"""

import importlib.util
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

import darts.engines
from darts.linear_solvers import tile_red_black_permutation
from darts.reservoirs.struct_reservoir import StructReservoir

_MODEL = Path(__file__).resolve().parents[1] / "models" / "2ph_do" / "model.py"
NX = NY = 20


def _gpu_visible():
    """Whether nvidia-smi lists a GPU."""
    smi = shutil.which("nvidia-smi")
    return (
        bool(smi) and subprocess.run([smi, "-L"], capture_output=True).returncode == 0
    )


pytestmark = pytest.mark.skipif(
    not (
        any(n.startswith("engine_super_gpu") for n in dir(darts.engines))
        and _gpu_visible()
    ),
    reason="needs a GPU build and a GPU",
)


def _model_class():
    spec = importlib.util.spec_from_file_location("model_2ph_do", _MODEL)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    class Model(module.Model):
        options = {}

        def set_reservoir(self):
            self.reservoir = StructReservoir(
                self.timer,
                nx=NX,
                ny=NY,
                nz=1,
                dx=10.0,
                dy=10.0,
                dz=1,
                permx=300,
                permy=300,
                permz=300,
                poro=0.2,
                hcap=0,
                rcond=0,
                depth=100,
            )

        def set_wells(self):
            self.reservoir.add_well("I1")
            self.reservoir.add_perforation("I1", res_cell_idx=(1, 1, 1))
            self.reservoir.add_well("P1")
            for i in range(6, 16):
                self.reservoir.add_perforation("P1", res_cell_idx=(i, NY // 2, 1))

        def set_solver(self):
            super().set_solver()
            # near-exact linear solves: every chain takes the same Newton path
            spec = self.linear_solver.spec
            spec.tolerance = 1e-9
            mesh = self.reservoir.mesh
            for name, value in self.options.items():
                if name == "cell_order":
                    value = tile_red_black_permutation(
                        NX, NY, 1, value, n_extra=mesh.n_blocks - mesh.n_res_blocks
                    )
                setattr(spec, name, value)

    return Model


def _run(options, path, monkeypatch, capfd):
    path.mkdir()
    monkeypatch.chdir(path)  # set_output() writes to ./output
    model_class = _model_class()
    model_class.options = options
    model = model_class()
    model.init(platform="gpu")
    model.set_output()
    model.run(days=20)
    assert model.nonlinear_solver.stats.n_timesteps_total > 0
    return np.array(model.physics.engine.X, copy=True), capfd.readouterr().out


@pytest.mark.parametrize(
    "options, labels",
    [
        ({"cell_order": 4}, ["+ CELL_ORDER"]),
        ({"ilu0_decouple_rows": 8}, ["+ ILU0_DECOUPLE(8)"]),
        ({"spmv_kernel": "custom"}, ["+ SPMV_CUSTOM"]),
        (
            {"cell_order": 4, "ilu0_decouple_rows": 8, "spmv_kernel": "custom"},
            ["+ CELL_ORDER", "+ ILU0_DECOUPLE(8)", "+ SPMV_CUSTOM"],
        ),
    ],
    ids=["cell_order", "ilu0_decouple_rows", "spmv_kernel", "all"],
)
def test_gpu_option_is_applied_and_keeps_the_solution(
    options, labels, tmp_path, monkeypatch, capfd
):
    x_ref, _ = _run({}, tmp_path / "default", monkeypatch, capfd)
    x, out = _run(options, tmp_path / "options", monkeypatch, capfd)
    label = next(
        line for line in out.splitlines() if line.startswith("Linear solver type is")
    )
    for part in labels:
        assert part in label, label
    assert "not applied" not in out
    if "ilu0_decouple_rows" in options:
        assert "1 block rows with more than 8 blocks decoupled" in out
    np.testing.assert_allclose(x, x_ref, rtol=1e-8, atol=1e-8)
