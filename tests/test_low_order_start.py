"""Low-order start of the Newton loop (LowOrderStartSpec): on a WENO2 model the first iterations of every
timestep run on SPU and the loop finishes on WENO2. The run must take SPU and WENO2 iterations, leave the
model on WENO2, and end in the WENO2 state -- as far from the SPU state as a plain WENO2 run is, and closer to
the plain run the tighter the Newton tolerance. An SPU model is not affected.

Run:  python -m pytest tests/test_low_order_start.py -q
"""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from darts.engines import redirect_darts_output, sim_params
from darts.nonlinear_solvers import LowOrderStartSpec, NewtonSpec


def _conv_model():
    path = Path(__file__).parents[1] / "models" / "2ph_comp" / "conv_model.py"
    spec = importlib.util.spec_from_file_location("weno_conv_model", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.ConvModel


def _run(scheme, low_order_start, tolerance=1e-4):
    """Composition profile at the end of a short run of the advected bump, and the model."""
    redirect_darts_output("low_order_start_test.log")
    model = _conv_model()(
        transport_scheme=scheme, nx=48, regime="smooth", n_steps=16, runtime=8.0
    )
    model.init()
    model.set_output()
    spec = model.nonlinear_solver.spec
    spec.tolerance = tolerance
    spec.low_order_start.enabled = low_order_start
    model.run(model.runtime)
    nc, nb = model.physics.nc, model.reservoir.mesh.n_res_blocks
    z = np.array(model.physics.engine.X, copy=True)[1 : nb * nc : nc]
    return z, model


def test_low_order_start_ends_in_the_weno2_state(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    spu, _ = _run("spu", False)
    plain, plain_model = _run("weno2", False)
    start, model = _run("weno2", True)
    stats = model.nonlinear_solver.stats
    assert model.params.transport_scheme == sim_params.weno2
    assert 0 < stats.n_low_order_total < stats.n_newton_total
    assert (
        stats.n_timesteps_total == plain_model.nonlinear_solver.stats.n_timesteps_total
    )
    assert plain_model.nonlinear_solver.stats.n_low_order_total == 0
    scheme_gap = np.abs(spu - plain).max()
    assert np.abs(start - plain).max() < 0.02 * scheme_gap
    # the remaining difference is that of two Newton loops stopped at the same tolerance
    plain_tight, _ = _run("weno2", False, tolerance=1e-7)
    start_tight, _ = _run("weno2", True, tolerance=1e-7)
    assert np.abs(start_tight - plain_tight).max() < 0.1 * np.abs(start - plain).max()


def test_low_order_start_leaves_an_spu_model_alone(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    plain, _ = _run("spu", False)
    start, model = _run("spu", True)
    assert model.nonlinear_solver.stats.n_low_order_total == 0
    assert model.params.transport_scheme == sim_params.spu
    np.testing.assert_array_equal(start, plain)


def test_spec_validation():
    with pytest.raises(ValueError, match="residual_drop"):
        LowOrderStartSpec(residual_drop=0.5)
    with pytest.raises(ValueError, match="max_iterations"):
        LowOrderStartSpec(max_iterations=0)
    spec = NewtonSpec(low_order_start=LowOrderStartSpec(enabled=True))
    spec.low_order_start.residual_drop = float("nan")
    with pytest.raises(ValueError, match="residual_drop"):
        spec.validate()
