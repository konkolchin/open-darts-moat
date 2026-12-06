import importlib
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest


def load_2ph_model():
    model_path = Path(__file__).parents[1] / "models" / "2ph_comp" / "model.py"
    spec = importlib.util.spec_from_file_location("weno_2ph_comp_model", model_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.Model


def jacobian_column(engine, block_column: int, variable: int) -> np.ndarray:
    n_vars = engine.get_n_vars()
    rows = np.asarray(engine.jac_rows)
    columns = np.asarray(engine.jac_cols)
    values = np.asarray(engine.jac_vals)
    result = np.zeros(len(engine.RHS))
    for block_row in range(rows.size - 1):
        row_columns = columns[rows[block_row] : rows[block_row + 1]]
        matches = np.flatnonzero(row_columns == block_column)
        if matches.size:
            slot = rows[block_row] + matches[0]
            block = values[
                slot * n_vars * n_vars : (slot + 1) * n_vars * n_vars
            ].reshape(n_vars, n_vars)
            result[block_row * n_vars : (block_row + 1) * n_vars] = block[:, variable]
    return result


class WaterCapillaryPressure:
    """pc = p_e (1.2 - S_w)^2 [bar] on the water phase, whose pressure is p - pc."""

    def __init__(self, p_e, water):
        self.p_e, self.water = p_e, water

    def evaluate(self, sat):
        pc = np.zeros(len(sat))
        pc[self.water] = self.p_e * (1.2 - sat[self.water]) ** 2
        return pc


def flux_residual(engine, dt, n_res):
    """The residual without the accumulation, R(dt) - R(0), one row per reservoir cell."""
    n_vars = engine.get_n_vars()
    engine.assemble_linear_system(dt)
    residual = np.array(engine.RHS, copy=True)
    engine.assemble_linear_system(0.0)
    return (residual - np.asarray(engine.RHS))[: n_res * n_vars].reshape(n_res, n_vars)


def finite_difference_column(engine, cell, variable, epsilon, dt):
    """The Jacobian column of a variable of a cell and its central difference."""
    state, k = np.asarray(engine.X), cell * engine.get_n_vars() + variable
    engine.assemble_linear_system(dt)
    analytic = jacobian_column(engine, cell, variable)
    original, residuals = state[k], []
    for value in (original + epsilon, original - epsilon):
        state[k] = value
        engine.assemble_linear_system(dt)
        residuals.append(np.array(engine.RHS, copy=True))
    state[k] = original
    return analytic, (residuals[0] - residuals[1]) / (2.0 * epsilon)


def test_weno_jacobian_matches_finite_difference():
    model = load_2ph_model()(transport_scheme="weno2", nx=12, runtime=0.001)
    model.init()

    engine = model.physics.engine
    n_vars = engine.get_n_vars()
    n_reservoir = model.reservoir.mesh.n_res_blocks
    state = np.asarray(engine.X)
    dt = 0.001
    source_cell = 5
    variable = 1
    epsilon = 1.0e-7
    source_index = source_cell * n_vars + variable
    for pressure_slope, remote_row in ((0.7, source_cell - 2), (-0.7, source_cell + 2)):
        for cell in range(n_reservoir):
            state[cell * n_vars] = 50.3 + pressure_slope * cell
            state[cell * n_vars + 1] = 0.08 + 0.0037 * cell
            state[cell * n_vars + 2] = 0.24 - 0.0019 * cell

        engine.assemble_linear_system(dt)
        analytic = jacobian_column(engine, source_cell, variable)
        original = state[source_index]
        state[source_index] = original + epsilon
        engine.assemble_linear_system(dt)
        residual_plus = np.array(engine.RHS, copy=True)
        state[source_index] = original - epsilon
        engine.assemble_linear_system(dt)
        residual_minus = np.array(engine.RHS, copy=True)
        state[source_index] = original

        finite_difference = (residual_plus - residual_minus) / (2.0 * epsilon)
        np.testing.assert_allclose(
            analytic,
            finite_difference,
            rtol=2.0e-4,
            atol=2.0e-6,
        )

        # The selected row is not a physical neighbour.  A nonzero entry proves
        # that the test exercised an expanded WENO dependency rather than only SPU.
        remote_slice = analytic[remote_row * n_vars : (remote_row + 1) * n_vars]
        assert np.linalg.norm(remote_slice, ord=np.inf) > 1.0e-8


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


@pytest.mark.parametrize("flux", ["tpfa", "mpfa"])
@pytest.mark.parametrize("mesh", ["hex", "wedge"])
def test_weno_thermal_jacobian_on_layered_rock(
    quarter_five_spot, mesh, flux, tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    mesh_file = quarter_five_spot.generate_mesh(mesh, 6, str(tmp_path))
    model = quarter_five_spot.QuarterFiveSpot(
        mesh_file, flux, "weno2", layers=True, n_steps=12
    )
    model.init()

    engine = model.physics.engine
    n_vars, n_reservoir = engine.get_n_vars(), model.reservoir.mesh.n_res_blocks
    state = np.asarray(engine.X)
    # A rough state with both phases mobile exercises every candidate, and the face bound on wedges
    rng = np.random.default_rng(7)
    state[0 : n_reservoir * n_vars : n_vars] = 200.0 + 3.0 * rng.uniform(
        -1, 1, n_reservoir
    )
    state[1 : n_reservoir * n_vars : n_vars] = 0.90 + 0.06 * rng.uniform(
        -1, 1, n_reservoir
    )
    state[2 : n_reservoir * n_vars : n_vars] = 340.0 + 6.0 * rng.uniform(
        -1, 1, n_reservoir
    )

    dt = 5.0
    source_cell = n_reservoir // 2
    engine.assemble_linear_system(dt)
    assert mesh == "hex" or engine.weno_bound_fallback_count > 0
    for variable, epsilon in enumerate((1.0e-4, 1.0e-7, 1.0e-4)):
        engine.assemble_linear_system(dt)
        analytic = jacobian_column(engine, source_cell, variable)
        source_index = source_cell * n_vars + variable
        original = state[source_index]
        state[source_index] = original + epsilon
        engine.assemble_linear_system(dt)
        residual_plus = np.array(engine.RHS, copy=True)
        state[source_index] = original - epsilon
        engine.assemble_linear_system(dt)
        residual_minus = np.array(engine.RHS, copy=True)
        state[source_index] = original

        finite_difference = (residual_plus - residual_minus) / (2.0 * epsilon)
        for equation in range(n_vars):
            expected = finite_difference[equation : n_reservoir * n_vars : n_vars]
            np.testing.assert_allclose(
                analytic[equation : n_reservoir * n_vars : n_vars],
                expected,
                rtol=2.0e-4,
                atol=1.0e-5 * np.abs(expected).max(),
            )


@pytest.mark.parametrize("slope", [0.05, -0.05])
def test_weno_jacobian_with_capillary_pressure(slope, tmp_path, monkeypatch):
    # counter-current flow: the capillary pressure differences exceed the pressure differences
    monkeypatch.chdir(tmp_path)
    dt, flux = 0.001, {}
    for p_e in (0.0, 2.0):
        model = load_2ph_model()(transport_scheme="weno2", nx=12, runtime=0.001)
        for container in model.physics.property_containers.values():
            container.capillary_pressure_ev = WaterCapillaryPressure(p_e, water=1)
        model.init()
        engine = model.physics.engine
        n_vars, n_res = engine.get_n_vars(), model.reservoir.mesh.n_res_blocks
        state, cells = np.asarray(engine.X), np.arange(n_res)
        state[0 : n_res * n_vars : n_vars] = 50.3 + slope * cells
        state[1 : n_res * n_vars : n_vars] = 0.25 + 0.05 * np.sin(1.3 * cells)
        state[2 : n_res * n_vars : n_vars] = 0.25 - 0.04 * np.cos(0.9 * cells)
        flux[p_e] = flux_residual(engine, dt, n_res)[2:-2]
    change = np.abs(flux[2.0] - flux[0.0]).max(axis=0) / np.abs(flux[0.0]).max(axis=0)
    assert change.max() > 0.3
    for variable, epsilon in enumerate((1.0e-6, 1.0e-7, 1.0e-7)):
        analytic, fd = finite_difference_column(engine, 5, variable, epsilon, dt)
        np.testing.assert_allclose(
            analytic, fd, rtol=2.0e-4, atol=2.0e-6 * max(1.0, np.abs(fd).max())
        )
        # cells 3 and 7 are WENO2 support cells of the faces of cell 5, not its neighbours
        assert np.abs(analytic.reshape(-1, n_vars)[[3, 7]]).max() > 1.0e-8


@pytest.mark.parametrize("flux", ["tpfa", "mpfa"])
@pytest.mark.parametrize("mesh", ["hex", "wedge"])
def test_weno_capillary_jacobian_on_layered_rock(
    quarter_five_spot, mesh, flux, tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    mesh_file = quarter_five_spot.generate_mesh(mesh, 6, str(tmp_path))
    dt, residual = 5.0, {}
    for p_e in (0.0, 3.0):
        model = quarter_five_spot.QuarterFiveSpot(
            mesh_file, flux, "weno2", layers=True, n_steps=12
        )
        for container in model.physics.property_containers.values():
            container.capillary_pressure_ev = WaterCapillaryPressure(p_e, water=0)
        model.init()
        engine = model.physics.engine
        n_vars, n_res = engine.get_n_vars(), model.reservoir.mesh.n_res_blocks
        rng, state = np.random.default_rng(7), np.asarray(engine.X)
        for v, (mean, spread) in enumerate(((200.0, 3.0), (0.90, 0.06), (340.0, 6.0))):
            noise = rng.uniform(-1, 1, n_res)
            state[v : n_res * n_vars : n_vars] = mean + spread * noise
        residual[p_e] = flux_residual(engine, dt, n_res)
    scale = np.abs(residual[0.0]).max(axis=0)
    change = np.abs(residual[3.0] - residual[0.0]).max(axis=0) / scale
    # the water equation moves; the oil equation has no capillary term
    assert change[0] > 0.05 and change[1] == 0.0
    for cell in (n_res // 2, n_res // 3):
        for variable, epsilon in enumerate((1.0e-4, 1.0e-7, 1.0e-4)):
            analytic, fd = finite_difference_column(engine, cell, variable, epsilon, dt)
            for equation in range(n_vars):
                expected = fd[equation : n_res * n_vars : n_vars]
                np.testing.assert_allclose(
                    analytic[equation : n_res * n_vars : n_vars],
                    expected,
                    rtol=2.0e-4,
                    atol=1.0e-5 * np.abs(expected).max(),
                )
