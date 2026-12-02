"""
Numerical contracts for the native two-phase compositional IHU face kernel.
"""

import numpy as np
import pytest

from darts import engines

N_OPS, N_VARS = 36, 3
FLUX, GRAV, PC, MULT, MOBILITY = 3, 22, 24, 26, 28
MW = np.array([16.0, 44.0, 150.0])


def operators(state: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Construct smooth local operators and their exact primary-variable derivatives.
    """
    pressure, saturation, composition = state
    values = np.zeros(N_OPS)
    derivatives = np.zeros((N_OPS, N_VARS))
    densities = [
        150 + 0.12 * (pressure - 200) + 20 * composition,
        750 + 0.25 * (pressure - 200) - 10 * composition,
    ]
    density_derivatives = [np.array([0.12, 0, 20.0]), np.array([0.25, 0, -10.0])]
    mole_fractions = [
        np.array([0.7, 0.2, 0.1]) + composition * np.array([-0.1, 0.05, 0.05]),
        np.array([0.1, 0.2, 0.7]) + composition * np.array([0.05, 0.1, -0.15]),
    ]
    composition_derivatives = [
        np.array([-0.1, 0.05, 0.05]),
        np.array([0.05, 0.1, -0.15]),
    ]
    values[MOBILITY : MOBILITY + 2] = [2 * saturation**2, (1 - saturation) ** 2]
    derivatives[MOBILITY : MOBILITY + 2, 1] = [4 * saturation, -2 * (1 - saturation)]
    # per-phase permeability multipliers, read with enable_permporo only
    values[MULT : MULT + 2] = [0.5 + 0.4 * composition, 1.5 - saturation]
    derivatives[MULT, 2], derivatives[MULT + 1, 1] = 0.4, -1.0
    for phase in range(2):
        rho, drho = densities[phase], density_derivatives[phase]
        x, dx = mole_fractions[phase], composition_derivatives[phase]
        molar_weight = x @ MW
        values[GRAV + phase] = rho
        derivatives[GRAV + phase] = drho
        phase_slice = slice(FLUX + phase * 3, FLUX + phase * 3 + 3)
        values[phase_slice] = rho * x / molar_weight
        derivatives[phase_slice] = np.outer(x / molar_weight, drho)
        derivatives[phase_slice, 2] += rho * (
            dx / molar_weight - x * (dx @ MW) / molar_weight**2
        )
    return values, derivatives


def evaluate(
    left: np.ndarray, right: np.ndarray, gravity: float, permporo: bool = False
) -> tuple:
    """
    Evaluate the actual native kernel used in CPU residual and Jacobian assembly.
    """
    oi, di = operators(left)
    oj, dj = operators(right)
    return engines._evaluate_ihu_face(
        oi, oj, di, dj, left[0], right[0], 0.7, gravity, 2.0, 1000.0, permporo
    )


@pytest.mark.parametrize('permporo', [False, True])
@pytest.mark.parametrize('gravity', [-0.003, -0.0000981, 0.0, 0.0000981, 0.003])
@pytest.mark.parametrize('pressure_difference', [-1.0, -0.03, 0.02, 1.0])
def test_analytical_jacobian_matches_finite_differences(
    gravity, pressure_difference, permporo
):
    left = np.array([200 + pressure_difference, 0.23, 0.2])
    right = np.array([200.0, 0.71, 0.6])
    _, di, dj, _ = evaluate(left, right, gravity, permporo)
    for side, analytical in [(0, di), (1, dj)]:
        for variable, step in enumerate([2e-5, 2e-7, 2e-7]):
            plus, minus = [left.copy(), right.copy()], [left.copy(), right.copy()]
            plus[side][variable] += step
            minus[side][variable] -= step
            forward = evaluate(*plus, gravity, permporo)[0].sum(axis=0)
            backward = evaluate(*minus, gravity, permporo)[0].sum(axis=0)
            np.testing.assert_allclose(
                (forward - backward) / (2 * step),
                analytical[:, variable],
                rtol=3e-6,
                atol=3e-8,
            )


@pytest.mark.parametrize('permporo', [False, True])
@pytest.mark.parametrize('gravity', [-0.003, 0.0, 0.003])
def test_face_reversal_preserves_component_flux_and_jacobian(gravity, permporo):
    left, right = np.array([201.0, 0.23, 0.2]), np.array([200.0, 0.71, 0.6])
    flux, di, dj, q = evaluate(left, right, gravity, permporo)
    reverse, dri, drj, rq = evaluate(right, left, -gravity, permporo)
    for a, b in [(flux, -reverse), (di, -drj), (dj, -dri), (q, -rq)]:
        np.testing.assert_allclose(a, b, rtol=2e-13, atol=1e-13)


@pytest.mark.parametrize('permporo', [False, True])
@pytest.mark.parametrize('pressure_difference', [-1.0, 1.0])
def test_zero_gravity_reduces_to_ppu(pressure_difference, permporo):
    left, right = (
        np.array([200 + pressure_difference, 0.23, 0.2]),
        np.array([200.0, 0.71, 0.6]),
    )
    donor = left if pressure_difference > 0 else right
    values, _ = operators(donor)
    mult = np.ones(2)
    if permporo:  # harmonic face average, as in the PPU flux
        mi, mj = (
            operators(left)[0][MULT : MULT + 2],
            operators(right)[0][MULT : MULT + 2],
        )
        mult = 2 * mi * mj / (mi + mj)
    expected_q = 0.7 * mult * values[MOBILITY : MOBILITY + 2] * pressure_difference
    expected_flux = expected_q[:, None] * values[FLUX : FLUX + 6].reshape(2, 3)
    flux, _, _, q = evaluate(left, right, 0.0, permporo)
    np.testing.assert_allclose(flux, expected_flux, rtol=1e-13)
    np.testing.assert_allclose(q, expected_q, rtol=1e-13)


def test_absent_upstream_gas_has_zero_flux_without_buoyancy():
    flux, _, _, q = evaluate(
        np.array([201.0, 0.0, 0.2]), np.array([200.0, 0.8, 0.6]), 0.0
    )
    np.testing.assert_array_equal(flux[0], 0)
    assert q[0] == 0


def test_phase_blocked_on_both_sides_has_zero_flux():
    left, right = np.array([201.0, 0.23, 0.2]), np.array([200.0, 0.71, 0.6])
    oi, di = operators(left)
    oj, dj = operators(right)
    oi[MULT] = oj[MULT] = 0.0
    flux, deri, derj, q = engines._evaluate_ihu_face(
        oi, oj, di, dj, left[0], right[0], 0.7, 0.003, 2.0, 1000.0, True
    )
    np.testing.assert_array_equal(flux[0], 0)
    assert q[0] == 0 and q[1] != 0
    assert np.isfinite(deri).all() and np.isfinite(derj).all()


def test_single_phase_hydrostatic_balance():
    gravity = 0.001
    right = np.array([200.0, 0.0, 0.4])
    # The oil density is affine in pressure; solve dp = gravity * (rho_i + rho_j) / 2.
    rho_right = operators(right)[0][GRAV + 1]
    left = right.copy()
    left[0] += gravity * rho_right / (1 - gravity * 0.25 / 2)
    flux, _, _, q = evaluate(left, right, gravity)
    np.testing.assert_allclose(flux, 0, atol=2e-13)
    np.testing.assert_allclose(q, 0, atol=2e-13)


def test_uniform_state_and_zero_driving_force():
    state = np.array([200.0, 0.35, 0.4])
    flux, di, dj, q = evaluate(state, state, 0.0)
    np.testing.assert_array_equal(flux, 0)
    np.testing.assert_array_equal(q, 0)
    np.testing.assert_allclose(di + dj, 0, atol=1e-14)


def test_flow_option_is_opt_in():
    engine = engines.engine_super_cpu3_2()
    assert engine.flux_scheme == 'ppu'
    engine.flux_scheme = 'ihu'
    assert engine.flux_scheme == 'ihu'
