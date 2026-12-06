"""DarcyFluxMonitor on the closed gravity column of models/gravity_column (CPU).

The column has no wells, kinetics or diffusion, so the rebuilt Darcy fluxes and
the accumulation account for the whole Taylor remainder of the residual that
the assembled Jacobian gives, for the PPU and IHU flux schemes and every face
density of the gravity term.
"""

import copy
import importlib.util
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("darts.engines")

from darts.discretization import UPWINDING, WENO2  # noqa: E402
from darts.monitors import DarcyFluxMonitor  # noqa: E402

COLUMN = Path(__file__).resolve().parents[1] / "models" / "gravity_column" / "model.py"
RUN = dict(
    save_reservoir_data=False,
    save_well_data=False,
    save_well_data_after_run=False,
    verbose=False,
)


class PhaseMultipliers:
    """``permporo_mult_ev`` with one constant permeability multiplier per phase."""

    def __init__(self, values):
        self.values = np.array(values, dtype=float)

    def evaluate(self, phi_f):
        return self.values


def make_column(tmp_path, density=None, scheme="ppu", mult=None, transport=None):
    """140 m gas column (above the seal capacity, so gas enters the seal) under 40 m
    of seal; ``mult``: per-phase permeability multipliers (``terms.permporo``)."""
    spec = importlib.util.spec_from_file_location("gravity_column_model", COLUMN)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    model = module.Model(14, 4, dz=10.0)
    d = model.discretization
    d.upwinding, d.transport = UPWINDING[scheme](), transport
    d.terms.gravity_face_density = density
    if mult is not None:
        d.terms.permporo = True
        for container in model.physics.property_containers.values():
            container.permporo_mult_ev = PhaseMultipliers(mult)
    model.init(discr_type="tpfa", platform="cpu", verbose=False)
    model.set_output(
        output_folder=str(tmp_path / "output"), save_initial=False, verbose=False
    )
    return model


@pytest.fixture
def column(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    return make_column(tmp_path)


def test_fluxes_residuals_and_remainder_closure(column):
    engine = column.physics.engine
    engine.enable_flux_output()
    monitor = DarcyFluxMonitor(column)
    column.run(3 * 365.0, **RUN)
    iterations, attempts = monitor.iterations(), monitor.attempts()
    stats = column.nonlinear_solver.stats

    assert (attempts.converged.sum(), (~attempts.converged).sum()) == (
        stats.n_timesteps_total,
        stats.n_timesteps_wasted,
    )
    residual = iterations[[f"R_{eq}" for eq in monitor.equations]].max(axis=1)
    np.testing.assert_allclose(residual, iterations.residual, rtol=1e-12)

    # the PPU fluxes the engine assembled at the final iterate
    flux = monitor.face_fluxes()
    mesh = column.reservoir.mesh
    once = np.flatnonzero(np.asarray(mesh.block_m) < np.asarray(mesh.block_p))
    nc = column.physics.nc
    engine_flux = np.asarray(engine.darcy_fluxes).reshape(-1, monitor.nph, nc)[once]
    np.testing.assert_allclose(
        flux, engine_flux, atol=1e-11 * np.abs(engine_flux).max()
    )

    total = iterations[[f"E_total_{eq}" for eq in monitor.equations]].to_numpy()
    other = iterations[[f"E_other_{eq}" for eq in monitor.equations]].to_numpy()
    assert np.isfinite(total).any()
    assert np.nanmax(other) < 1e-8 * np.nanmax(total)


def test_probe_restores_the_state_and_detach_the_solver(column):
    monitor = DarcyFluxMonitor(column)
    column.run(365.0, **RUN)
    engine, solver = column.physics.engine, column.nonlinear_solver
    X, Xn = np.array(engine.X), np.array(engine.Xn)
    stats = copy.deepcopy(solver.stats.__dict__)
    lengths = (
        len(column.ts_control.time),
        len(column.ts_control.time_step_size),
        len(solver.n_newton_iters),
    )

    table = monitor.probe([1.0, 100.0, 3650.0])
    assert list(table.dt) == [1.0, 100.0, 3650.0]
    assert table.converged.any()
    np.testing.assert_array_equal(np.array(engine.X), X)
    np.testing.assert_array_equal(np.array(engine.Xn), Xn)
    assert solver.stats.__dict__ == stats
    assert lengths == (
        len(column.ts_control.time),
        len(column.ts_control.time_step_size),
        len(solver.n_newton_iters),
    )
    assert monitor.iterations().probe.any()

    rows = len(monitor.iterations())
    monitor.detach()
    assert not {"run_timestep", "on_iteration", "_make_fallback_solver"} & set(
        solver.__dict__
    )
    column.run(30.0, **RUN)
    assert len(monitor.iterations()) == rows


@pytest.mark.parametrize(
    "density, mult", [("mean", None), ("saturation", None), ("mean", [1.0, 0.4])]
)
@pytest.mark.parametrize("scheme", ["ppu", "ihu"])
def test_flux_schemes_and_face_densities(tmp_path, monkeypatch, scheme, density, mult):
    monkeypatch.chdir(tmp_path)
    column = make_column(tmp_path, density, scheme, mult)
    engine, mesh = column.physics.engine, column.reservoir.mesh
    engine.enable_flux_output()
    monitor = DarcyFluxMonitor(column)
    # IHU inside the sand and inside the seal, PPU on the sand/seal interface
    assert monitor.fi.size == (monitor.m.size - 1 if scheme == "ihu" else 0)
    column.run(60.0, **RUN)
    if mult is not None:  # the multipliers reach the engine's operators
        ops = np.asarray(engine.op_vals_arr).reshape(mesh.n_blocks, -1)
        lay = monitor.layout
        np.testing.assert_array_equal(
            ops[:, lay.MULT : lay.MULT + 2], [mult] * mesh.n_blocks
        )
    iterations = monitor.iterations()
    assert column.cell_properties()["mass_gas"][column.seal].sum() > 100.0

    once = np.flatnonzero(np.asarray(mesh.block_m) < np.asarray(mesh.block_p))
    engine_flux = np.asarray(engine.darcy_fluxes).reshape(-1, monitor.nph, 2)[once]
    np.testing.assert_allclose(
        monitor.face_fluxes(), engine_flux, atol=1e-11 * np.abs(engine_flux).max()
    )
    total = iterations[[f"E_total_{eq}" for eq in monitor.equations]].to_numpy()
    other = iterations[[f"E_other_{eq}" for eq in monitor.equations]].to_numpy()
    assert np.nanmax(np.abs(other)) < 1e-7 * np.nanmax(total)


def test_weno2_is_refused(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    column = make_column(tmp_path, transport=WENO2())
    with pytest.raises(NotImplementedError, match="WENO2"):
        DarcyFluxMonitor(column)
