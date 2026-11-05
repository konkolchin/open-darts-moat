"""
Regression and derivative checks for native mixture momentum and drift-flux closures.
"""

import json
from pathlib import Path

import numpy as np
import pytest

from darts.engines import (
    pipe_drift_flux_coefficients,
    pipe_drift_flux_model,
    pipe_drift_flux_parameters,
    pipe_friction,
    pipe_lagged_transport,
    pipe_mixture_properties,
    pipe_momentum_update,
    pipe_ramp_rate,
    pipe_source_momentum,
)

REFERENCE = json.loads(
    (Path(__file__).parent / 'data/pipe_correlation_reference.json').read_text()
)['cases']


@pytest.mark.parametrize('case', REFERENCE)
def test_drift_flux_closures_against_original_python(case: dict) -> None:
    parameters = pipe_drift_flux_parameters()
    parameters.profile_max = case['profile_max']
    parameters.model = {
        'shi_t2well': pipe_drift_flux_model.SHI,
        'tang_2019': (
            pipe_drift_flux_model.TANG_TUFFP
            if case['tang_set'] == 'tuffp'
            else pipe_drift_flux_model.TANG_OLGAS
        ),
        'bai_2023': pipe_drift_flux_model.BAI,
        'bhagwat_ghajar_2014': pipe_drift_flux_model.BHAGWAT_GHAJAR,
        'bravo_2027': pipe_drift_flux_model.BRAVO,
    }[case['model']]
    profile, drift, _, _ = pipe_drift_flux_coefficients(
        np.asarray(case['fields']), parameters, case['profile_enabled'], True
    )
    np.testing.assert_allclose(profile, case['profile'], rtol=1e-11, atol=1e-13)
    np.testing.assert_allclose(drift, case['drift'], rtol=1e-11, atol=1e-13)


def test_mixture_derivatives() -> None:
    rng = np.random.default_rng(2911)
    n, nd = 10, 4
    properties = tuple(
        rng.uniform(lo, hi, n)
        for lo, hi in [(0.1, 0.6), (0.2, 0.6), (10, 50), (700, 1000)]
    )
    profile = np.full(n, 1.2)
    derivatives = tuple(rng.normal(size=(n, nd)) for _ in range(4))
    _, _, drho, dadjusted = pipe_mixture_properties(properties, profile, derivatives)
    empty = (np.empty((n, 0)),) * 4
    for j in range(nd):
        step = 1e-5
        plus = tuple(
            v + step * d[:, j] for v, d in zip(properties, derivatives, strict=True)
        )
        minus = tuple(
            v - step * d[:, j] for v, d in zip(properties, derivatives, strict=True)
        )
        vp, vm = (
            pipe_mixture_properties(plus, profile, empty),
            pipe_mixture_properties(minus, profile, empty),
        )
        np.testing.assert_allclose(
            drho[:, j], (vp[0] - vm[0]) / (2 * step), rtol=1e-7, atol=1e-6
        )
        np.testing.assert_allclose(
            dadjusted[:, j], (vp[1] - vm[1]) / (2 * step), rtol=1e-7, atol=1e-6
        )


def test_hydrostatic_momentum_and_local_derivatives() -> None:
    n, nd = 3, 4
    distance = np.array([10, 20, 30.0])
    gravity = np.array([9.80665, 0, -9.80665])
    rho = np.full(n, 1000.0)
    left = np.full(n, 1e7)
    right = left + gravity * rho * distance
    weight = np.full(n, 2.0)
    zero = np.zeros(n)
    fields = (left, right, distance, gravity, rho, weight, rho, zero, zero, zero)
    rng = np.random.default_rng(661)
    derivatives = tuple(rng.normal(size=(n, nd)) for _ in range(3))
    flux, velocity, dflux = pipe_momentum_update(fields, derivatives, 0.01, 2)
    np.testing.assert_allclose(flux, 0, atol=1e-10)
    np.testing.assert_allclose(velocity, 0, atol=1e-12)
    for j in range(nd):
        plus, minus = list(fields), list(fields)
        for k, d in zip([0, 1, 4], derivatives, strict=True):
            plus[k] = fields[k] + d[:, j] * 1e-3
            minus[k] = fields[k] - d[:, j] * 1e-3
        p = pipe_momentum_update(tuple(plus), (np.empty((n, 0)),) * 3, 0.01, 2)[0]
        m = pipe_momentum_update(tuple(minus), (np.empty((n, 0)),) * 3, 0.01, 2)[0]
        np.testing.assert_allclose(dflux[:, j], (p - m) / 2e-3, rtol=2e-6, atol=1e-6)


def test_friction_limits_and_colebrook_residual() -> None:
    reynolds = np.array([0, 100, 2399, 2400, 1e5, 1e8])
    rho, viscosity, diameter = 1000.0, 0.001, 0.1
    velocity = reynolds * viscosity / (rho * diameter)
    fields = (
        np.zeros(6),
        np.ones(6),
        np.full(6, 1e-5),
        np.full(6, viscosity),
        np.full(6, rho),
        velocity,
    )
    mu, f = pipe_friction(fields, diameter, 0, False)
    np.testing.assert_allclose(mu, viscosity)
    np.testing.assert_allclose(f[:3], [0, 0.16, 16 / 2399])
    root = 1 / np.sqrt(f[3:])
    np.testing.assert_allclose(
        root + 4 * np.log10(1.2613 * root / reynolds[3:]), 0, atol=1e-12
    )


def test_source_momentum_uses_molar_to_mass_conversion() -> None:
    area = 0.01
    composition, mw = np.array([0.25, 0.75]), np.array([44.0, 18.0])
    molar_rate = 2 * 86400 / np.dot(composition, mw)
    actual = pipe_source_momentum(
        molar_rate, composition, mw, area, (0.2, 0.8, 100.0, 1000.0)
    )
    np.testing.assert_allclose(actual, 4 / (area * (0.2 * 100 + 0.8 * 1000)))
    gas = pipe_source_momentum(
        molar_rate, composition, mw, area, (1.0, 0.0, 100.0, 0.0)
    )
    np.testing.assert_allclose(gas, 4 / (100 * area))


def test_uniform_momentum_transport_and_friction_weight() -> None:
    n = 4
    sg, sl, rg, rl = (
        np.full(n, 0.2),
        np.full(n, 0.8),
        np.full(n, 100.0),
        np.full(n, 1000.0),
    )
    vg, vl = np.full(n, 3.0), np.full(n, 2.0)
    area, perimeter, dt = 0.01, 0.4, 2.0
    momentum = area * (100 * 0.2 * 3**2 + 1000 * 0.8 * 2**2)
    left, right, w = pipe_lagged_transport(
        (sg, sl, rg, rl, vg, vl),
        np.array([2, 3, 4, 5, 6, 7.0]),
        np.full(n, 2.0),
        np.full(n, 0.005),
        area,
        perimeter,
        dt,
        momentum,
        momentum,
    )
    np.testing.assert_allclose(left, momentum)
    np.testing.assert_allclose(right, momentum)
    np.testing.assert_allclose(w, 1 / (1 / dt + perimeter * 0.005 * 2 / (2 * area)))


def test_prescribed_rate_ramp() -> None:
    assert pipe_ramp_rate(0, 1, 100) == 0
    assert pipe_ramp_rate(0.25, 1, 100) == 25
    assert pipe_ramp_rate(2, 1, -100) == -100
    assert pipe_ramp_rate(0, 0, 100) == 100
