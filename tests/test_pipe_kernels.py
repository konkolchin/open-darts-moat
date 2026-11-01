"""
Numerical checks for the compiled drift-flux interface kernels.
"""

import numpy as np
import pytest

from darts.engines import (
    pipe_average_phase_properties,
    pipe_colebrook_fanning,
    pipe_phase_velocities,
)


def test_colebrook_residual() -> None:
    reynolds = np.geomspace(2401, 1e10, 60)
    for roughness in (0, 1e-6, 0.0005, 0.01):
        factor = pipe_colebrook_fanning(reynolds, roughness)
        inverse = 1 / np.sqrt(factor)
        residual = inverse + 4 * np.log10(
            roughness / 3.7065 + 1.2613 * inverse / reynolds
        )
        np.testing.assert_allclose(residual, 0, atol=1e-12)


@pytest.mark.parametrize('liquid', [False, True])
def test_phase_property_averaging(liquid: bool) -> None:
    saturation = np.array([0, 0, 0.5, 0.8, 0])
    density = np.array([10, 20, 30, 40, 50.0])
    viscosity = density * 1e-6
    composition = np.array([[0.1, 0.9], [0.2, 0.8], [0.3, 0.7], [0.4, 0.6], [0.5, 0.5]])
    rho, mu, x = pipe_average_phase_properties(
        saturation, density, viscosity, composition, liquid
    )
    weight = 30 * 0.5 + 40 * 0.8
    expected_x = (composition[2] * 30 * 0.5 + composition[3] * 40 * 0.8) / weight
    np.testing.assert_allclose(rho, [0 if liquid else 20, 30, 35, 40])
    np.testing.assert_allclose(mu, rho * 1e-6)
    np.testing.assert_allclose(x[0], [0, 0] if liquid else composition[1])
    np.testing.assert_allclose(x[2], expected_x)


def test_velocity_derivatives_against_finite_differences() -> None:
    rng = np.random.default_rng(7103)
    n, nd = 20, 6
    sg = rng.uniform(0.1, 0.7, n + 1)
    sl = 1 - sg
    properties = (
        (sg[:-1] + sg[1:]) / 2,
        (sl[:-1] + sl[1:]) / 2,
        rng.uniform(20, 100, n),
        rng.uniform(800, 1000, n),
    )
    coefficients = (
        np.full(n, 1.1),
        rng.uniform(-500, 500, n),
        rng.uniform(200, 500, n),
        np.full(n, 0.15),
    )
    derivatives = tuple(rng.normal(size=(n, nd)) for _ in range(6))
    _, _, dg, dl = pipe_phase_velocities(
        (sg, sl), properties, coefficients, derivatives, True
    )
    empty = (np.empty((n, 0)),) * 6
    step = 1e-5
    for j in range(nd):
        values = []
        for sign in (-1, 1):
            props = tuple(
                p + sign * step * d[:, j]
                for p, d in zip(properties, derivatives[:4], strict=False)
            )
            coeff = list(coefficients)
            coeff[1] = coeff[1] + sign * step * derivatives[4][:, j]
            coeff[2] = coeff[2] + sign * step * derivatives[5][:, j]
            values.append(
                pipe_phase_velocities((sg, sl), props, tuple(coeff), empty, False)
            )
        np.testing.assert_allclose(
            dg[:, j], (values[1][0] - values[0][0]) / (2 * step), rtol=1e-7, atol=1e-9
        )
        np.testing.assert_allclose(
            dl[:, j], (values[1][1] - values[0][1]) / (2 * step), rtol=1e-7, atol=1e-9
        )


@pytest.mark.parametrize('flux', [-100.0, 100.0])
def test_phase_absence_blocks_upstream_flow(flux: float) -> None:
    absent = 0 if flux > 0 else 1
    sg = np.ones(2)
    sg[absent] = 0
    sl = np.ones(2)
    sl[absent] = 0
    props = tuple(np.array([v]) for v in (0.5, 0.5, 50, 900))
    coeff = tuple(np.array([v]) for v in (1, flux, 475, 0))
    ders = (np.ones((1, 4)),) * 6
    for result in pipe_phase_velocities((sg, sl), props, coeff, ders, True):
        np.testing.assert_array_equal(result, 0)


def test_invalid_shapes_raise_before_numerical_loop() -> None:
    with pytest.raises(ValueError, match='shape'):
        pipe_average_phase_properties(
            np.ones(3), np.ones(2), np.ones(3), np.ones((3, 2)), True
        )
    with pytest.raises(ValueError, match='vector'):
        pipe_colebrook_fanning(np.ones((2, 2)), 0.001)


def test_empty_interfaces_and_noncontiguous_inputs() -> None:
    rho, mu, composition = pipe_average_phase_properties(
        np.ones(1), np.ones(1), np.ones(1), np.ones((1, 2)), True
    )
    assert rho.shape == mu.shape == (0,)
    assert composition.shape == (0, 2)
    assert pipe_colebrook_fanning(np.empty(0), 0.001).shape == (0,)
    reynolds = np.geomspace(3000, 1e7, 20)[::2]
    actual = pipe_colebrook_fanning(reynolds, 0.001)
    expected = pipe_colebrook_fanning(reynolds.copy(), 0.001)
    assert actual.strides == (8,)
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize('gas', [False, True])
def test_single_phase_velocity(gas: bool) -> None:
    sg, sl = (1.0, 0.0) if gas else (0.0, 1.0)
    density = 50.0 if gas else 900.0
    segments = (np.full(2, sg), np.full(2, sl))
    props = tuple(np.array([v]) for v in (sg, sl, 50.0, 900.0))
    coeff = tuple(np.array([v]) for v in (1.0, 2.0 * density, density, 0.0))
    vg, vl, dg, dl = pipe_phase_velocities(
        segments, props, coeff, (np.empty((1, 0)),) * 6, False
    )
    np.testing.assert_array_equal(vg, [2.0 if gas else 0.0])
    np.testing.assert_array_equal(vl, [0.0 if gas else 2.0])
    assert dg.shape == dl.shape == (1, 0)


def test_phase_velocities_preserve_mixture_mass_flux() -> None:
    sg = np.linspace(0.05, 0.75, 12)
    sl = 1 - sg
    sg_face = (sg[:-1] + sg[1:]) / 2
    sl_face = 1 - sg_face
    rg, rl = np.full(11, 50.0), np.full(11, 900.0)
    profile = np.full(11, 1.2)
    flux = np.linspace(-1000, 1000, 11)
    adjusted = profile * sg_face * rg + (1 - profile * sg_face) * rl
    vg, vl, _, _ = pipe_phase_velocities(
        (sg, sl),
        (sg_face, sl_face, rg, rl),
        (profile, flux, adjusted, np.full(11, 0.25)),
        (np.empty((11, 0)),) * 6,
        False,
    )
    np.testing.assert_allclose(sg_face * rg * vg + sl_face * rl * vl, flux, atol=1e-12)
