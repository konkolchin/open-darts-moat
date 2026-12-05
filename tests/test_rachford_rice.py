"""RR2, the Rachford-Rice solver of ConstantK and TieLineFlash."""

import numpy as np
import pytest

from darts.physics.properties.flash import RR2, ConstantK


def split(k, z):
    (nu, nu_liquid), (y, x) = RR2(
        np.asarray(k, dtype=float), np.asarray(z, dtype=float)
    )
    return nu, nu_liquid, x, y


@pytest.mark.parametrize(
    'k', [[4.0, 0.25], [10.0, 1e-12], [1e10, 1e-10], [1.0 + 1e-8, 0.5]]
)
def test_binary_tie_line(k):
    """The phases of a binary lie at the ends of its tie-line for every z, also next to the poles."""
    x0 = np.array([1.0 - k[1], k[0] - 1.0]) / (k[0] - k[1])
    for z0 in (1e-15, 1e-12, 1e-9, 0.1, 0.5, 0.9, 1.0 - 1e-9, 1.0 - 1e-12):
        z = [z0, 1.0 - z0]
        nu, nu_liquid, x, y = split(k, z)
        np.testing.assert_allclose(x, x0, rtol=1e-12)
        np.testing.assert_allclose(y, np.array(k) * x0, rtol=1e-12)
        f0 = z[0] * (k[0] - 1.0) + z[1] * (k[1] - 1.0)
        assert nu == pytest.approx(-f0 / ((k[0] - 1.0) * (k[1] - 1.0)), rel=1e-12)
        assert nu + nu_liquid == pytest.approx(1.0, rel=1e-14 * max(1.0, abs(nu)))


@pytest.mark.parametrize(
    'k',
    [
        [4.0, 2.0, 0.1],
        [10.0, 1e-12, 1e-12, 0.1],
        [1e10, 1e-10, 1e-10],
        [3.0, 1.0, 0.5, 0.2],
    ],
)
def test_balance_at_the_composition_floor(k):
    """Positive phases that sum to 1, y = K x and the material balance, with components at 1e-13."""
    n = len(k)
    rng = np.random.default_rng(1)
    zs = [rng.dirichlet(np.full(n, 0.5)) for _ in range(200)]
    zs += [np.where(np.arange(n) == j, 1.0, 0.0) for j in range(n)]
    for z in zs:
        z = np.maximum(z, 1e-13)
        z /= z.sum()
        nu, nu_liquid, x, y = split(k, z)
        assert x.min() > 0.0 and y.min() > 0.0
        np.testing.assert_allclose([x.sum(), y.sum()], 1.0, rtol=0.0, atol=1e-13)
        np.testing.assert_array_equal(y, np.array(k) * x)
        np.testing.assert_allclose(nu_liquid * x + nu * y, z, rtol=0.0, atol=1e-14)


def test_ties_absent_components_and_order():
    """Equal K-values act as one component, absent components (z_i = 0) do not bound the root, and the order of
    the components does not matter."""
    nu, _, x, y = split([10.0, 1e-12, 0.1], [0.999, 2e-13, 0.001 - 2e-13])
    nu_tie, _, x_tie, _ = split(
        [10.0, 1e-12, 1e-12, 0.1], [0.999, 1e-13, 1e-13, 0.001 - 2e-13]
    )
    assert nu_tie == pytest.approx(nu, rel=1e-14)
    np.testing.assert_allclose([x_tie[0], x_tie[1] + x_tie[2], x_tie[3]], x, rtol=1e-13)
    # the poles of absent components with K = 0 and 1e6, nu = 1 and -1e-6, would exclude the root
    nu_abs, _, x_abs, y_abs = split(
        [0.0, 10.0, 1e-12, 0.1, 1e6], [0.0, 0.999, 2e-13, 0.001 - 2e-13, 0.0]
    )
    assert nu_abs == nu > 1.0
    np.testing.assert_array_equal(x_abs, [0.0, *x, 0.0])
    np.testing.assert_array_equal(y_abs, [0.0, *y, 0.0])
    nu_rev, _, x_rev, _ = split([0.1, 1e-12, 10.0], [0.001 - 2e-13, 2e-13, 0.999])
    assert nu_rev == pytest.approx(nu, rel=1e-14)
    np.testing.assert_allclose(x_rev[::-1], x, rtol=1e-13)


def test_margin_from_the_pole():
    """eps > 0 (ConstantK passes it) keeps nu eps from the pole; with 0 the root is solved up to the pole."""
    k, z = [10.0, 1e-12, 0.1], [1.0 - 2e-13, 1e-13, 1e-13]
    nu, _, x, _ = split(k, z)
    assert 1.0 < nu < 1.0 / (1.0 - 1e-12)
    assert x.sum() == pytest.approx(1.0, abs=1e-13)
    (nu_eps, _), (_, x_eps) = RR2(np.array(k), np.array(z), 1e-12)
    assert nu_eps == pytest.approx(1.0 / (1.0 - 1e-12) - 1e-12, abs=1e-15)
    assert x_eps[1] == pytest.approx(z[1] / 1e-12, rel=1e-9)


@pytest.mark.parametrize(
    'k, z',
    [
        ([4.0, 2.0, 0.1], [1.0, 0.0, 0.0]),  # one component present
        ([4.0, 2.0, 0.1], [0.5, 0.5, 0.0]),  # K > 1 for the components present
        ([0.5, 0.2], [0.3, 0.7]),  # K < 1
        ([4.0, 2.0, 0.1], [0.5, np.nan, 0.5]),
        ([4.0, -1.0, 0.1], [0.4, 0.3, 0.3]),
    ],
)
def test_no_root(k, z):
    nu, nu_liquid, x, y = split(k, z)
    assert np.isnan([nu, nu_liquid, *x, *y]).all()


def test_root_at_zero_and_constant_k():
    nu, nu_liquid, x, y = split([2.0, 0.5], [1.0 / 3.0, 2.0 / 3.0])
    assert (nu, nu_liquid) == (0.0, 1.0)
    np.testing.assert_array_equal(x, [1.0 / 3.0, 2.0 / 3.0])
    flash = ConstantK(3, [4.0, 2.0, 0.1], 1e-8)
    assert flash.evaluate(1.0, None, np.array([0.3, 0.3, 0.4])) == 0
    assert 0.0 < flash.nu[0] < 1.0 and np.array(flash.X).shape == (2, 3)
    assert flash.evaluate(1.0, None, np.array([0.5, 0.5, 0.0])) == 1
