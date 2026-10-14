from types import SimpleNamespace

import numpy as np
import pytest

from darts.interpolators import value_vector
from darts.physics.base.operator_evaluator import OperatorsBase


class LinearOperators(OperatorsBase):
    """Two operators that are linear in the compositions, so any correct hyperplane extrapolation is exact.
    Records every state it evaluates (i.e. every supporting point that reaches the property evaluation)."""

    def __init__(self, nc, dz, eps_z=1e-10):
        prop = SimpleNamespace(nc=nc, nph=2, eps_z=eps_z, n_history=0)
        super().__init__(prop, thermal=False, extrapolation_flag=True, dz=dz)
        self.n_ops = 2
        self.coef = np.arange(2.0, nc + 1.0)
        self.evaluated = []

    def exact(self, z):
        return [1.0 + self.coef @ z, 5.0 - self.coef @ z]

    def evaluate(self, state, values):
        if self.apply_extrapolation(state, values):
            return 0
        s = state.to_numpy()
        self.evaluated.append(s.copy())
        out = values.to_numpy()
        out[:] = self.exact(s[1 : self.nc])
        return 0


@pytest.mark.parametrize(
    "nc, z", [(3, [0.9, 0.6]), (4, [0.7, 0.5, 0.3]), (3, [1.4, 0.05])]
)
def test_extrapolation_far_outside_simplex_does_not_recurse(nc, z) -> None:
    """A state far outside the simplex (last z = 1 - sum z << 0, many OBL cells away), as produced by a large Newton
    update, is extrapolated from physical supports only: no supporting point is itself extrapolated, so there is no
    recursion (previously one OBL cell was gained per recursion level -> RecursionError for |last z| / dz > ~1000)."""
    ops = LinearOperators(nc, dz=1e-3)
    values = value_vector([0.0, 0.0])
    ops.evaluate(value_vector([50.0] + z), values)

    np.testing.assert_allclose(values.to_numpy(), ops.exact(np.asarray(z)), rtol=1e-10)
    # at most dims + 1 supports, none of them extrapolated again
    assert 0 < len(ops.evaluated) <= nc
    for s in ops.evaluated:
        assert 1.0 - np.sum(s[1:nc]) >= ops.eps_z
        assert np.all(s[1:nc] >= -1e-12)


def test_extrapolation_near_boundary_uses_local_supports() -> None:
    """A state just outside the simplex keeps the local stencil: supports within two cells of the state."""
    nc, dz = 3, 1e-3
    ops = LinearOperators(nc, dz=dz)
    z = np.array([0.6, 0.4005])
    values = value_vector([0.0, 0.0])
    ops.evaluate(value_vector([50.0, *z]), values)

    np.testing.assert_allclose(values.to_numpy(), ops.exact(z), rtol=1e-10)
    assert len(ops.evaluated) == nc
    for s in ops.evaluated:
        assert np.all(np.abs(s[1:nc] - z) <= 2 * dz + 1e-12)
        assert 1.0 - np.sum(s[1:nc]) >= ops.eps_z
