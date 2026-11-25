"""
GPU assembly of WENO2 and of the multi-point flux: at the same state, the GPU engines (engine_super_gpu,
engine_super_mp_gpu) assemble the residual and the Jacobian of the CPU engines (same structure, values to
round-off) and count the same WENO2 fallbacks, for TPFA and MPFA with SPU and WENO2 on the layered quarter
five-spot of models/2ph_do_thermal_mpfa (thermal two-phase dead oil, hexahedra and wedges) with gravity. The
WENO2 parameters are read at every assembly. Skipped without a GPU build or a GPU.

Run:  python -m pytest tests/test_gpu_weno_mpfa.py -q
"""

import importlib
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import darts.engines


def _gpu_visible():
    """Whether nvidia-smi lists a GPU."""
    smi = shutil.which("nvidia-smi")
    return (
        bool(smi) and subprocess.run([smi, "-L"], capture_output=True).returncode == 0
    )


pytestmark = pytest.mark.skipif(
    not (
        any(n.startswith("engine_super_mp_gpu") for n in dir(darts.engines))
        and _gpu_visible()
    ),
    reason="needs a GPU build and a GPU",
)


@pytest.fixture
def quarter_five_spot(monkeypatch):
    # The model imports its siblings by bare name: other models' modules of the same
    # name must not be picked up, and these must not outlive the test
    siblings = ("quarter_five_spot", "model", "reservoir")
    for name in siblings:
        monkeypatch.delitem(sys.modules, name, raising=False)
    folder = Path(__file__).parents[1] / "models" / "2ph_do_thermal_mpfa"
    monkeypatch.syspath_prepend(str(folder))
    yield importlib.import_module("quarter_five_spot")
    for name in siblings:
        sys.modules.pop(name, None)


def _assemble(model, dt):
    """RHS, Jacobian structure and values, and the WENO2 fallback counts of one assembly."""
    engine = model.physics.engine
    if hasattr(engine, "upload_X"):
        engine.upload_X()  # the GPU assembly reads the device copy of the unknowns
    engine.assemble_linear_system(dt)
    if hasattr(engine, "jacobian_snapshot"):
        rows, cols, _, values = engine.jacobian_snapshot()
    else:
        rows, cols, values = engine.jac_rows, engine.jac_cols, engine.jac_vals
    return dict(
        rhs=np.array(engine.RHS, copy=True),
        rows=np.array(rows, copy=True),
        cols=np.array(cols, copy=True),
        values=np.array(values, copy=True),
        counts=(engine.weno_bound_fallback_count, engine.weno_geometry_fallback_count),
    )


def _assert_same_system(cpu, gpu, n_vars, rtol=1e-10):
    np.testing.assert_array_equal(gpu["rows"], cpu["rows"])
    np.testing.assert_array_equal(gpu["cols"], cpu["cols"])
    assert gpu["values"].size == cpu["values"].size == cpu["rows"][-1] * n_vars * n_vars
    # a Jacobian row is compared at the scale of its largest entry, a residual at the largest residual of its cell
    rhs_c, rhs_g = cpu["rhs"].reshape(-1, n_vars), gpu["rhs"].reshape(-1, n_vars)
    scale = np.maximum(np.abs(rhs_c).max(axis=1, keepdims=True), 1e-300)
    assert (np.abs(rhs_g - rhs_c) / scale).max() <= rtol
    blocks = np.repeat(np.arange(cpu["rows"].size - 1), np.diff(cpu["rows"]))
    jac_c = cpu["values"].reshape(-1, n_vars, n_vars)
    jac_g = gpu["values"].reshape(-1, n_vars, n_vars)
    row_scale = np.zeros((cpu["rows"].size - 1, n_vars))
    np.maximum.at(row_scale, blocks, np.abs(jac_c).max(axis=2))
    error = np.abs(jac_g - jac_c) / np.maximum(row_scale[blocks][:, :, None], 1e-300)
    assert error.max() <= rtol, (
        f"largest relative Jacobian difference {error.max():.2e}"
    )


@pytest.mark.parametrize("scheme", ["spu", "weno2"])
@pytest.mark.parametrize("flux", ["tpfa", "mpfa"])
@pytest.mark.parametrize("mesh", ["hex", "wedge"])
def test_gpu_assembly_matches_cpu(
    quarter_five_spot, mesh, flux, scheme, tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    mesh_file = quarter_five_spot.generate_mesh(mesh, 6, str(tmp_path), layers=True)
    # gravity on every connection: an in-plane gravity vector for the MPFA discretizer (the model's own is zero) and a
    # tilted depth for TPFA
    reservoir = sys.modules["reservoir"]
    matrix = reservoir.matrix
    monkeypatch.setattr(
        reservoir,
        "matrix",
        lambda v, *a: matrix([0.3, 2.0, 0.0] if list(v) == [0.0] * 3 else v, *a),
    )
    rng = np.random.default_rng(7)
    models = {}
    for platform in ("cpu", "gpu"):
        model = quarter_five_spot.QuarterFiveSpot(
            mesh_file, flux, scheme, layers=True, n_steps=12
        )
        depth = np.asarray(model.reservoir.mesh.depth)
        xy = np.array([c.values for c in model.reservoir.discr_mesh.centroids])[
            : depth.size, :2
        ]
        depth[:] = 1000.0 + 0.4 * xy[:, 0] + 0.25 * xy[:, 1]
        model.init(platform=platform)
        models[platform] = model
    n_vars = models["cpu"].physics.engine.get_n_vars()
    n_res = models["cpu"].reservoir.mesh.n_res_blocks
    assert type(models["gpu"].physics.engine).__name__.startswith(
        "engine_super_mp_gpu" if flux == "mpfa" else "engine_super_gpu"
    )
    # device-state accessors of the GPU bindings; the Newton loop uploads host edits of RHS (set_rhs_flux)
    # through get_RHS_d
    assert all(
        hasattr(models["gpu"].physics.engine, name)
        for name in ("get_X_d", "get_Xn_d", "get_RHS_d")
    )

    # A rough state with both phases mobile; on wedges some face reconstructions fall back
    p = 200.0 + 3.0 * rng.uniform(-1, 1, n_res)
    z = 0.90 + 0.06 * rng.uniform(-1, 1, n_res)
    t = 340.0 + 6.0 * rng.uniform(-1, 1, n_res)
    for model in models.values():
        x = np.asarray(model.physics.engine.X)
        (
            x[0 : n_res * n_vars : n_vars],
            x[1 : n_res * n_vars : n_vars],
            x[2 : n_res * n_vars : n_vars],
        ) = p, z, t

    dt = 5.0
    cpu, gpu = _assemble(models["cpu"], dt), _assemble(models["gpu"], dt)
    _assert_same_system(cpu, gpu, n_vars)
    assert gpu["counts"] == cpu["counts"]
    if scheme == "weno2":
        assert mesh == "hex" or cpu["counts"][0] > 0

        # the parameters of the reconstruction can change between assemblies
        for model in models.values():
            model.params.weno_face_bound = 1.2
            model.params.weno_power = 1
        cpu, gpu = _assemble(models["cpu"], dt), _assemble(models["gpu"], dt)
        _assert_same_system(cpu, gpu, n_vars)
        assert gpu["counts"] == cpu["counts"]
