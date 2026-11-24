"""Explicit solids (``nc_sol``, ``np_sol``): a solid component held in its own phase gives the
reservoir and well operators of the same system with the solid as an immobile phase of the
flash (``nc_sol = 0``, overall mole fractions), i.e. the same mass and energy accumulation,
conduction weights UPSAT and conduction operators GRAD (T kappa_j of every phase present).
The permeability multipliers MULT are those of the fluid phases; a solid phase's stays 0."""

import numpy as np
import pytest

from darts.engines import value_vector
from darts.physics.base.operator_evaluator import ReservoirOperators, WellOperators
from darts.physics.base.physics import PhysicsBase
from darts.physics.base.property_container import PropertyContainer
from darts.physics.properties.basic import ConstFunc, PhaseRelPerm
from darts.physics.properties.density import DensityBasic
from darts.physics.properties.flash import ConstantK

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


def test_permeability_multiplier_per_fluid_phase():
    """With an explicit solid, permporo_mult_ev gives one multiplier per fluid phase (gas, water)."""
    pc = PropertyContainer(
        phases_name=['gas', 'wat', 'sol'],
        components_name=['CO2', 'Ions', 'H2O', 'CaCO3'],
        Mw=[44.01, 50.04, 18.015, 100.086],
        nc_sol=1,
        np_sol=1,
        temperature=1.0,
    )
    pc.flash_ev = ConstantK(3, [10, 1e-12, 1e-1], 1e-12)
    pc.density_ev = {
        'gas': DensityBasic(compr=1e-4, dens0=100),
        'wat': DensityBasic(compr=1e-6, dens0=1000),
        'sol': ConstFunc(2000.0),
    }
    pc.viscosity_ev = {'gas': ConstFunc(0.1), 'wat': ConstFunc(1.0)}
    pc.rel_perm_ev = {'gas': PhaseRelPerm('gas'), 'wat': PhaseRelPerm('wat')}
    pc.permporo_mult_ev = ConstFunc(np.array([0.5, 0.25]))
    pc.check_properties(state_spec=PhysicsBase.StateSpecification.P)
    ops = ReservoirOperators(pc, thermal=False, dz=0.01)
    values = value_vector([0.0] * ops.n_ops)
    ops.evaluate(value_vector([95.0, 0.1, 0.1, 0.5]), values)
    assert list(pc.ph) == [0, 1]  # both fluid phases present
    assert np.array(values)[ops.MULT_OP : ops.LAMBDA_OP].tolist() == [0.5, 0.25, 0.0]
