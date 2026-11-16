"""
Numerical contracts for the component hybrid upwinding face kernel (engines/src/component_flux.hpp):
flux schemes 'chu_t' (mode 0) and 'chu_x' (mode 1).
"""

import numpy as np
import pytest

from darts import engines

N_OPS, N_VARS = 35, 3  # engine_super_cpu<3, 2, false> and <2, 2, true>
FLUX, GRAV, PC, MOBILITY, SAT = 3, 22, 24, 27, 29
MW = np.array([16.0, 44.0, 150.0])
TRANSMISSIBILITY = 0.7
MODES = {'chu_t': 0, 'chu_x': 1}
ENTHALPY = np.array([9000.0, -1500.0])  # constant molar enthalpy of the two phases of the thermal fluid


def operators(state: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Smooth isothermal operators of [pressure, saturation, composition] and their exact derivatives.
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
    values[SAT : SAT + 2] = [saturation, 1 - saturation]
    derivatives[SAT : SAT + 2, 1] = [1.0, -1.0]
    values[PC + 1] = 0.3 * (1 - saturation) ** 2
    derivatives[PC + 1, 1] = -0.6 * (1 - saturation)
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


def thermal_operators(state: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Smooth operators of [pressure, saturation, temperature] of a two-component thermal fluid with a constant
    molar enthalpy per phase, and their exact derivatives.
    """
    pressure, saturation, temperature = state
    values = np.zeros(N_OPS)
    derivatives = np.zeros((N_OPS, N_VARS))
    densities = [
        150 + 0.12 * (pressure - 200) - 0.4 * (temperature - 320),
        750 + 0.25 * (pressure - 200) - 0.3 * (temperature - 320),
    ]
    density_derivatives = [np.array([0.12, 0, -0.4]), np.array([0.25, 0, -0.3])]
    mole_fractions = [
        np.array([0.8, 0.2]) + saturation * np.array([-0.1, 0.1]),
        np.array([0.15, 0.85]) + saturation * np.array([0.05, -0.05]),
    ]
    saturation_derivatives = [np.array([-0.1, 0.1]), np.array([0.05, -0.05])]
    thinning = [1 + 2e-3 * (temperature - 320), 1 - 8e-3 * (temperature - 320)]
    values[MOBILITY : MOBILITY + 2] = [
        2 * saturation**2 / thinning[0],
        (1 - saturation) ** 2 / thinning[1],
    ]
    derivatives[MOBILITY : MOBILITY + 2, 1] = [
        4 * saturation / thinning[0],
        -2 * (1 - saturation) / thinning[1],
    ]
    derivatives[MOBILITY : MOBILITY + 2, 2] = [
        -2 * saturation**2 / thinning[0] ** 2 * 2e-3,
        (1 - saturation) ** 2 / thinning[1] ** 2 * 8e-3,
    ]
    values[SAT : SAT + 2] = [saturation, 1 - saturation]
    derivatives[SAT : SAT + 2, 1] = [1.0, -1.0]
    for phase in range(2):
        x, dx = mole_fractions[phase], saturation_derivatives[phase]
        molar_weight = x @ MW[:2]
        molar_density = densities[phase] / molar_weight
        molar_density_derivative = density_derivatives[phase] / molar_weight
        molar_density_derivative[1] -= densities[phase] * (dx @ MW[:2]) / molar_weight**2
        values[GRAV + phase] = densities[phase]
        derivatives[GRAV + phase] = density_derivatives[phase]
        phase_slice = slice(FLUX + phase * 3, FLUX + phase * 3 + 2)
        values[phase_slice] = molar_density * x
        derivatives[phase_slice] = np.outer(x, molar_density_derivative)
        derivatives[phase_slice, 1] += molar_density * dx
        energy = FLUX + phase * 3 + 2
        values[energy] = ENTHALPY[phase] * molar_density
        derivatives[energy] = ENTHALPY[phase] * molar_density_derivative
    return values, derivatives


def evaluate(left, right, gravity, mode, gamma=2.0) -> tuple:
    oi, di = operators(left)
    oj, dj = operators(right)
    return engines._evaluate_component_face(
        oi, oj, di, dj, left[0], right[0], TRANSMISSIBILITY, gravity, mode, gamma
    )


def evaluate_thermal(left, right, gravity, mode, gamma=2.0, spe=(0.0, 0.0)) -> tuple:
    oi, di = thermal_operators(left)
    oj, dj = thermal_operators(right)
    return engines._evaluate_component_face_thermal(
        oi, oj, di, dj, left[0], right[0], TRANSMISSIBILITY, gravity, mode, gamma, *spe
    )


@pytest.mark.parametrize('mode', MODES.values(), ids=MODES.keys())
@pytest.mark.parametrize('gamma', [0.0, 2.0])
@pytest.mark.parametrize('gravity', [-0.003, -0.0000981, 0.0, 0.0000981, 0.003])
@pytest.mark.parametrize('pressure_difference', [-1.0, -0.03, 0.02, 1.0])
def test_analytical_jacobian_matches_finite_differences(mode, gamma, gravity, pressure_difference):
    left = np.array([200 + pressure_difference, 0.23, 0.2])
    right = np.array([200.0, 0.71, 0.6])
    _, di, dj, _ = evaluate(left, right, gravity, mode, gamma)
    for side, analytical in [(0, di), (1, dj)]:
        for variable, step in enumerate([2e-5, 2e-7, 2e-7]):
            plus, minus = [left.copy(), right.copy()], [left.copy(), right.copy()]
            plus[side][variable] += step
            minus[side][variable] -= step
            forward = evaluate(*plus, gravity, mode, gamma)[0].sum(axis=0)
            backward = evaluate(*minus, gravity, mode, gamma)[0].sum(axis=0)
            np.testing.assert_allclose(
                (forward - backward) / (2 * step),
                analytical[:, variable],
                rtol=1e-5,
                atol=1e-7,
            )


@pytest.mark.parametrize('mode', MODES.values(), ids=MODES.keys())
@pytest.mark.parametrize('gravity', [-0.003, 0.003])
def test_thermal_jacobian_matches_finite_differences(mode, gravity):
    left, right = np.array([200.4, 0.23, 300.0]), np.array([200.0, 0.71, 345.0])
    spe = (1e-3, 2e-3)
    _, di, dj, _ = evaluate_thermal(left, right, gravity, mode, spe=spe)
    for side, analytical in [(0, di), (1, dj)]:
        for variable, step in enumerate([2e-5, 2e-7, 2e-5]):
            plus, minus = [left.copy(), right.copy()], [left.copy(), right.copy()]
            plus[side][variable] += step
            minus[side][variable] -= step
            forward = evaluate_thermal(*plus, gravity, mode, spe=spe)[0].sum(axis=0)
            backward = evaluate_thermal(*minus, gravity, mode, spe=spe)[0].sum(axis=0)
            np.testing.assert_allclose(
                (forward - backward) / (2 * step),
                analytical[:, variable],
                rtol=1e-5,
                atol=1e-6,
            )


@pytest.mark.parametrize('mode', MODES.values(), ids=MODES.keys())
@pytest.mark.parametrize('gravity', [-0.003, 0.0, 0.003])
def test_face_reversal_preserves_component_flux_and_jacobian(mode, gravity):
    left, right = np.array([201.0, 0.23, 0.2]), np.array([200.0, 0.71, 0.6])
    flux, di, dj, q = evaluate(left, right, gravity, mode)
    reverse, dri, drj, rq = evaluate(right, left, -gravity, mode)
    for a, b in [(flux, -reverse), (di, -drj), (dj, -dri), (q, -rq)]:
        np.testing.assert_allclose(a, b, rtol=2e-12, atol=1e-12)


@pytest.mark.parametrize('mode', MODES.values(), ids=MODES.keys())
def test_uniform_state_is_consistent(mode):
    state = np.array([200.0, 0.35, 0.4])
    values, _ = operators(state)
    gravity = 0.002
    potential = -gravity * values[GRAV : GRAV + 2]
    expected_q = TRANSMISSIBILITY * values[MOBILITY : MOBILITY + 2] * potential
    flux, _, _, q = evaluate(state, state, gravity, mode)
    np.testing.assert_allclose(q, expected_q, rtol=1e-12)
    np.testing.assert_allclose(flux, expected_q[:, None] * values[FLUX : FLUX + 6].reshape(2, 3), rtol=1e-12)


@pytest.mark.parametrize('mode', MODES.values(), ids=MODES.keys())
@pytest.mark.parametrize('saturations', [(0.23, 0.71), (0.71, 0.23)])
@pytest.mark.parametrize('gravity', [-0.003, 0.003])
def test_component_flux_is_phase_flux_times_donor_content(mode, saturations, gravity):
    """Every row moves with the same phase volume fluxes: mass and, in a thermal model, enthalpy go together."""
    left = np.array([200.05, saturations[0], 310.0])
    right = np.array([200.0, saturations[1], 340.0])
    flux, _, _, _ = evaluate_thermal(left, right, gravity, mode)
    np.testing.assert_allclose(flux[:, 2], ENTHALPY * flux[:, :2].sum(axis=1), rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize('mode', MODES.values(), ids=MODES.keys())
def test_gas_cap_over_water_at_rest_has_zero_flux(mode):
    """
    Water under a gas cap: no gas below, water immobile above. PPU is at rest for any pressure difference with
    the water potential downward and the gas potential upward; CHU is at rest where the mean potential vanishes,
    which lies in that interval.
    """
    gravity = 0.001
    below, above = np.array([200.0, 0.0, 0.4]), np.array([200.0, 1.0, 0.4])
    for _ in range(20):  # the densities depend on pressure: fixed point for a zero mean potential
        lower, upper = operators(below)[0], operators(above)[0]
        weights = (lower[MOBILITY : MOBILITY + 2] + upper[MOBILITY : MOBILITY + 2]) / 2
        head = gravity * (lower[GRAV : GRAV + 2] + upper[GRAV : GRAV + 2]) / 2
        capillary = upper[PC : PC + 2] - lower[PC : PC + 2]
        below[0] = above[0] + weights @ (head - capillary) / weights.sum()
    potentials = below[0] - above[0] - head + capillary
    assert potentials[0] > 0 > potentials[1]
    flux, _, _, q = evaluate(below, above, gravity, mode, gamma=0.0)
    np.testing.assert_allclose(flux, 0, atol=1e-10)
    np.testing.assert_allclose(q, 0, atol=1e-10)


def test_flow_option_is_opt_in():
    engine = engines.engine_super_cpu3_2()
    assert engine.flux_scheme == 'ppu'
    assert engine.chu_smoothing == 0.0
    engine.flux_scheme = 'chu_x'
    assert engine.flux_scheme == 'chu_x'
