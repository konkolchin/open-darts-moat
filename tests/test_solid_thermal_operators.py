"""Explicit solids (``nc_sol``, ``np_sol``): a solid component held in its own phase gives the
reservoir and well operators of the same system with the solid as an immobile phase of the
flash (``nc_sol = 0``, overall mole fractions), i.e. the same mass and energy accumulation,
conduction weights UPSAT and conduction operators GRAD (T kappa_j of every phase present)."""

import numpy as np
import pytest

from darts.engines import value_vector
from darts.physics.base.operator_evaluator import ReservoirOperators, WellOperators
from darts.physics.base.property_container import PropertyContainer
from darts.physics.properties.basic import ConstFunc

MW = [18.015, 100.0]  # kg/kmol: fluid component W, solid component S
RHO = {'V': 0.8, 'S': 917.0}  # kg/m3
H = {'V': 2000.0, 'S': -6000.0}  # kJ/kmol
KAPPA = {'V': 1.0, 'S': 216.0}  # kJ/(m day K)


class VapourSolid(PropertyContainer):
    """Vapour V of the fluid component W and a phase S of the solid component S."""

    def __init__(self, explicit_solid):
        n_sol = 1 if explicit_solid else 0
        super().__init__(
            phases_name=['V', 'S'],
            components_name=['W', 'S'],
            Mw=MW,
            nc_sol=n_sol,
            np_sol=n_sol,
            temperature=None,
        )
        self.density_ev = {ph: ConstFunc(v) for ph, v in RHO.items()}
        self.enthalpy_ev = {ph: ConstFunc(v) for ph, v in H.items()}
        self.conductivity_ev = {ph: ConstFunc(v) for ph, v in KAPPA.items()}
        self.viscosity_ev = {'V': ConstFunc(0.01), 'S': ConstFunc(1.0)}
        self.rel_perm_ev = {'V': ConstFunc(1.0), 'S': ConstFunc(0.0)}

    def run_flash(self, pressure, state_spec_2, zc, evaluate_PT=False):
        """Pure W vapour, plus (nc_sol = 0) the solid phase holding the solid component."""
        self.temperature = state_spec_2
        if self.ns:
            self.nu, self.x = np.array([1.0]), np.array([[1.0]])
            return np.array([0])
        self.nu, self.x = np.array(zc, dtype=float), np.eye(2)
        return np.array([0, 1])


def operators(cls, explicit_solid, s_solid, p=50.0, T=270.0):
    """Operator values at the solid saturation s_solid of the pore and vapour in the rest.
    The state holds z_W = 1 - s_S with an explicit solid, the overall mole fraction of W
    otherwise."""
    n_w = (1.0 - s_solid) * RHO['V'] / MW[0]  # kmol per m3 of pore
    n_s = s_solid * RHO['S'] / MW[1]
    z_w = 1.0 - s_solid if explicit_solid else n_w / (n_w + n_s)
    ops = cls(VapourSolid(explicit_solid), thermal=True)
    values = value_vector([0.0] * ops.n_ops)
    ops.evaluate(value_vector([p, z_w, T]), values)
    return ops, np.array(values)


@pytest.mark.parametrize('cls', [ReservoirOperators, WellOperators])
@pytest.mark.parametrize('s_solid', [0.05, 0.465, 0.9])
def test_explicit_solid_equals_solid_flash_phase(cls, s_solid):
    ops, explicit = operators(cls, True, s_solid)
    _, flash_phase = operators(cls, False, s_solid)
    used = np.r_[
        ops.ACC_OP : ops.ACC_OP + ops.ne,  # mass and energy accumulation
        ops.UPSAT_OP : ops.UPSAT_OP + 2,  # conduction weights of V and S
        ops.GRAD_OP + np.arange(2) * ops.ne + ops.nc,  # conduction operators of V and S
    ]
    assert explicit[used] == pytest.approx(flash_phase[used], rel=1e-12)
    assert explicit[ops.GRAD_OP + ops.ne + ops.nc] == pytest.approx(270.0 * KAPPA['S'])
