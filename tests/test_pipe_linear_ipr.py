"""
Conservative native IPR conversion, endpoint differentiation and assembly.
"""

import numpy as np
import pytest
from test_pipe_network_mixtures import mixture_network

from darts.engines import operator_set_evaluator_iface, value_vector


class Properties(operator_set_evaluator_iface):
    def __init__(self):
        super().__init__()
        self.fail = False

    def evaluate(self, state, values):
        if self.fail:
            return -1
        values[0] = 5.0 + state[0]
        values[1] = 2.0 * state[0] + 3.0 * state[-1]
        return 0


def make_ipr(thermal=True, ph=False):
    from darts.engines import pipe_ipr_connection, pipe_linear_ipr

    backend = Properties()
    ipr = pipe_linear_ipr(
        2,
        3 if thermal else 2,
        thermal,
        ph,
        1e-12,
        value_vector([20.0, 40.0]),
        value_vector([1e-7, 1e-8] + ([1e-6] if thermal else [])),
        backend,
    )
    connection = pipe_ipr_connection()
    connection.pi, connection.offset, connection.intercept = 2.0, 0.1, 0.3
    return ipr, connection, backend


@pytest.mark.parametrize('rate_type', [0, 1, 2])
@pytest.mark.parametrize('thermal,ph', [(False, False), (True, False), (True, True)])
@pytest.mark.parametrize('reverse', [False, True])
def test_ipr_rate_conversion_conservation_and_endpoint_derivatives(
    rate_type, thermal, ph, reverse
):
    ipr, connection, _ = make_ipr(thermal, ph)
    connection.rate_type = rate_type
    well = np.array([6.0, 0.3] + ([310.0] if thermal else []))
    reservoir = np.array([4.0, 0.7] + ([290.0] if thermal else []))
    if reverse:
        well[0], reservoir[0] = reservoir[0], well[0]
    rate = 0.3 + 2.0 * (well[0] - reservoir[0] - 0.1)
    upstream, potential = (well, 2.0) if rate >= 0 else (reservoir, 3.0)
    z = np.array([upstream[1], 1.0 - upstream[1]])
    mw = z @ [20.0, 40.0]
    molar = (
        rate
        if rate_type == 0
        else rate / mw
        if rate_type == 1
        else rate * (5.0 + upstream[0])
    )
    expected = list(molar * z)
    if thermal:
        h = upstream[-1] if ph else 2.0 * upstream[0] + 3.0 * upstream[-1]
        expected.append(molar * (h + potential * mw))

    def flux(well, reservoir):
        return np.asarray(
            ipr.flux(connection, value_vector(well), value_vector(reservoir), 2.0, 3.0)
        )

    actual = flux(well, reservoir)
    np.testing.assert_allclose(actual, np.r_[expected, -np.array(expected)], rtol=1e-13)
    np.testing.assert_array_equal(actual[: len(well)] + actual[len(well) :], 0.0)
    derivatives = np.asarray(
        ipr.derivatives(
            connection, value_vector(well), value_vector(reservoir), 2.0, 3.0
        )
    ).reshape(len(actual), -1)
    for column in range(len(actual)):
        side, var = divmod(column, len(well))
        step = 1e-4 if var != 1 else 1e-5
        samples = []
        for sign in [1, -1]:
            w, r = well.copy(), reservoir.copy()
            (w if side == 0 else r)[var] += sign * step
            samples.append(flux(w, r))
        np.testing.assert_allclose(
            derivatives[:, column],
            (samples[0] - samples[1]) / (2 * step),
            rtol=2e-5,
            atol=1e-5,
        )


def test_ipr_composition_derivative_at_simplex_boundary_uses_inward_step():
    ipr, connection, _ = make_ipr(False)
    w, r = value_vector([6.0, 1.0 - 1e-12]), value_vector([4.0, 0.5])
    derivatives = np.asarray(ipr.derivatives(connection, w, r, 0.0, 0.0)).reshape(4, 4)
    assert derivatives[0, 1] > 0
    assert derivatives[1, 1] < 0


def test_ipr_assembly_matches_flux_derivatives_and_failed_backend_is_atomic():
    model = mixture_network()
    dt = 0.001 / 86400
    model.assemble_dfm_linear_system(dt, 0.0, 0)
    engine = model.physics.engine
    ipr, connection, backend = make_ipr()
    connection.rate_type = 2
    connection.well_block, connection.reservoir_block = model.pipe_network.connections[
        1
    ].pipe.native.block_ids
    blocks = [connection.well_block, connection.reservoir_block]
    state = np.asarray(engine.X).reshape(-1, 3)
    potential = model.reservoir.mesh.cell_spe
    args = [
        connection,
        value_vector(state[blocks[0]]),
        value_vector(state[blocks[1]]),
        potential[blocks[0]],
        potential[blocks[1]],
    ]
    flux = np.asarray(ipr.flux(*args)).reshape(2, 3)
    derivative = np.asarray(ipr.derivatives(*args)).reshape(2, 3, 2, 3)
    rhs, jac = np.asarray(engine.RHS).copy(), np.asarray(engine.jac_vals).copy()
    expected_rhs, expected_jac = (
        np.zeros_like(rhs).reshape(-1, 3),
        np.zeros_like(jac).reshape(-1, 3, 3),
    )
    rows, cols = np.asarray(engine.jac_rows), np.asarray(engine.jac_cols)
    for side, block in enumerate(blocks):
        expected_rhs[block] += dt * flux[side]
        for column, other in enumerate(blocks):
            slot = next(
                k for k in range(rows[block], rows[block + 1]) if cols[k] == other
            )
            expected_jac[slot] += dt * derivative[side, :, column, :]
    ipr.apply(engine, [connection], dt)
    np.testing.assert_allclose(
        np.asarray(engine.RHS) - rhs, expected_rhs.ravel(), atol=1e-12
    )
    np.testing.assert_allclose(
        np.asarray(engine.jac_vals) - jac, expected_jac.ravel(), atol=1e-12
    )
    rhs, jac = np.asarray(engine.RHS).copy(), np.asarray(engine.jac_vals).copy()
    backend.fail = True
    with pytest.raises(RuntimeError, match='thermodynamic'):
        ipr.apply(engine, [connection], dt)
    np.testing.assert_array_equal(engine.RHS, rhs)
    np.testing.assert_array_equal(engine.jac_vals, jac)
