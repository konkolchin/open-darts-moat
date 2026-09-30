"""Fluid-space operator composition (darts.physics.chemistry.fluid_space).

Exercises the field evaluator, the direct provider and the dual-number composition
against the reference ReservoirOperators / finite differences with a smooth FAKE
flash, so no PHREEQC or Reaktoro is needed: two minerals, four fluid elements,
two phases (gas appears in part of the sampled states).
"""

import numpy as np
import pytest

from darts.interpolators import index_vector, value_vector
from darts.physics.base.dual import Dual
from darts.physics.chemistry.fluid_space import (
    DirectFields,
    FluidFieldsEvaluator,
    FluidSpaceOperators,
)
from darts.physics.chemistry.operator_evaluator import ReservoirOperators
from darts.physics.chemistry.property_container import PropertyContainer
from darts.physics.properties.basic import ConstFunc
from darts.physics.properties.density import DensityBasic
from darts.physics.properties.kinetics import KineticRate, LinearReactionSurfaceArea

ELEMENTS = ['Solid_CaCO3', 'Solid_MgCO3', 'Ca', 'Mg', 'C', 'O', 'H']
MW = {
    'Solid_CaCO3': 100.0869,
    'Solid_MgCO3': 84.31,
    'Ca': 40.078,
    'Mg': 24.305,
    'C': 12.0096,
    'O': 15.999,
    'H': 1.007,
}
STOICH = np.array([[-1, 0, 1, 0, 1, 3, 0], [0, -1, 0, 1, 1, 3, 0]], dtype=float)


class FakeFlash:
    """Smooth, scale-invariant stand-in for the speciation: reads (p, fluid entries) only."""

    def __init__(self, f_mask_state, n_solid, gas=True):
        self.f_mask_state, self.n_solid, self.gas = f_mask_state, n_solid, gas

    def evaluate(self, state):
        p = state[0]
        z = state[self.f_mask_state]
        z = np.append(z, 1.0 - z.sum())
        zn = z / z.sum()  # fluid-normalized composition
        c = zn[2] + 0.5 * zn[0]  # 'carbon-like' loading
        nu_v = 0.05 * (1.0 + np.tanh(40.0 * (c - 0.03))) * (1.0 + 0.002 * (p - 100.0))
        x = np.concatenate([np.zeros(self.n_solid), zn * (1.0 + 0.1 * zn[::-1])])
        y = np.concatenate([np.zeros(self.n_solid), zn[::-1] + 0.05])
        x[self.n_solid :] /= x[self.n_solid :].sum()
        y[self.n_solid :] /= y[self.n_solid :].sum()
        rho = {'aq': 55.0 * (1.0 + 0.2 * c + 1e-4 * p), 'gas': 0.4 * p * (1.0 - c)}
        if not self.gas:  # what PhreeqcFlash returns without a gas phase
            nu_v, rho['gas'], y = 0.0, 0.0, np.zeros_like(y)
        kin = {
            'Act(H+)': 1e-6 * (1.0 + 30.0 * c),
            'Act(CO2)': 0.1 + 2.0 * c,
            'Act(H2O)': 0.98,
            'SR_CaCO3': 0.2 + 50.0 * zn[0] + 3.0 * c,
            'SR_MgCO3': 0.5 + 40.0 * zn[1],
        }
        return nu_v, x, y, rho, kin, 1.0, None, None


class PowerLaw:
    def __init__(self, exp):
        self.exp = exp

    def evaluate(self, s):
        return s**self.exp


class Viscosity:
    def evaluate(self, pressure=None, temperature=None, density=None):
        return 0.03 if density is None else 0.5 + 0.002 * density


def build(gas=True):
    phases = {'gas': 0, 'liq': 1}
    fc_mask = np.array([False, False, True, True, True, True, True])
    prop = PropertyContainer(
        phases=phases,
        components_name=ELEMENTS,
        Mw=MW,
        stoich_matrix=STOICH,
        eps_z=1e-11,
        temperature=323.15,
        fc_mask=fc_mask,
    )
    prop.flash_ev = FakeFlash(prop.f_mask_state, prop.n_solid, gas=gas)
    prop.permporo_mult_ev = PowerLaw(8)
    prop.diffusion_ev = {
        ph: ConstFunc(np.r_[np.zeros(2), np.ones(5)] * 4.5e-5) for ph in phases
    }
    prop.rel_perm_ev = {ph: PowerLaw(2) for ph in phases}
    prop.viscosity_ev = {ph: Viscosity() for ph in phases}
    area = LinearReactionSurfaceArea(initial_area_per_mol=0.925)
    prop.kinetic_rate_ev = {
        m: KineticRate(
            min_z=1e-11,
            mineral_name=m.split('_', 1)[1],
            mechanisms=['acidic', 'neutral', 'carbonate'],
            surface_area_ev=area,
        )
        for m in prop.minerals
    }
    for m, (dens, compr) in {
        'Solid_CaCO3': (2710.0, 1e-6),
        'Solid_MgCO3': (2958.0, 1e-6),
    }.items():
        prop.rock_compr_ev[m] = ConstFunc(compr)
        prop.rock_density_ev[m] = DensityBasic(compr=compr, dens0=dens, p0=1.0)
    ops = ReservoirOperators(prop, thermal=False, extrapolation_flag=False, dz=1e-3)
    return prop, ops


def sample_states(n, seed=0):
    """[p, z_CaCO3, z_MgCO3, z_Ca, z_Mg, z_C, z_O] with z_O near the water line."""
    rng = np.random.default_rng(seed)
    X = np.zeros((n, 7))
    X[:, 0] = rng.uniform(95.0, 110.0, n)
    X[:, 1:3] = rng.uniform(0.01, 0.3, (n, 2))
    X[:, 3:5] = rng.uniform(1e-3, 0.05, (n, 2))
    X[:, 5] = rng.uniform(1e-3, 0.08, n)
    X[:, 6] = 1 / 3 + rng.uniform(0.0, 0.05, n)
    return X


def reference(ops, X):
    vals = np.zeros((len(X), ops.n_ops))
    for i, x in enumerate(X):
        v = value_vector(np.zeros(ops.n_ops))
        ops.evaluate(value_vector(x), v)
        vals[i] = np.asarray(v)
    return vals


def make_evaluator(ops, n_vars, h_rel=1e-7):
    fields = FluidFieldsEvaluator(ops)
    return fields, FluidSpaceOperators(
        DirectFields(fields, h_rel=h_rel), fields.n_fields, fields, n_vars
    )


def test_dual_gradients_match_finite_differences():
    rng = np.random.default_rng(1)
    X = rng.uniform(0.2, 1.5, (50, 3))
    f = (
        lambda a, b, c: (a * b / (1.0 + c)) ** 1.5
        + Dual.minimum(a, 0.7) * c.exp()
        - (b + 1.0).log()
    )  # noqa: E731
    fn = (
        lambda a, b, c: (a * b / (1.0 + c)) ** 1.5
        + np.minimum(a, 0.7) * np.exp(c)
        - np.log(b + 1.0)
    )  # noqa: E731
    d = f(*(Dual.var(X[:, k], k, 3) for k in range(3)))
    for k in range(3):
        h = 1e-6
        Xp, Xm = X.copy(), X.copy()
        Xp[:, k] += h
        Xm[:, k] -= h
        fd = (fn(*Xp.T) - fn(*Xm.T)) / (2 * h)
        assert np.allclose(d.der[:, k], fd, rtol=1e-6, atol=1e-8)
    assert np.allclose(d.val, fn(*X.T))


@pytest.mark.parametrize('gas', [True, False])
def test_composition_reproduces_reservoir_operators(gas):
    prop, ops = build(gas=gas)
    X = sample_states(20)
    n_vars = X.shape[1]
    fields, evaluator = make_evaluator(ops, n_vars)
    assert fields.y_axes == [0, 3, 4, 5, 6] and fields.n_fields == ops.n_ops + 1 + 2
    assert (reference(ops, X)[:, ops.SAT_OP] > 0).any() == gas
    ref = reference(ops, X)
    assert (ref[:, ops.KIN_OP : ops.KIN_OP + prop.nc] != 0).any()  # the states do react
    vals = value_vector(np.zeros(len(X) * ops.n_ops))
    ders = value_vector(np.zeros(len(X) * ops.n_ops * n_vars))
    rc = evaluator.evaluate_with_derivatives(
        value_vector(X.ravel()),
        index_vector(np.arange(len(X), dtype=np.int32)),
        vals,
        ders,
    )
    assert rc == 0
    vals = np.asarray(vals).reshape(len(X), ops.n_ops)
    scale = np.abs(ref).max(axis=0) + 1e-300
    assert (np.abs(vals - ref) / scale).max() < 1e-9
    # gradients: central differences of the reference operators, row-normalized
    ders = np.asarray(ders).reshape(len(X), ops.n_ops, n_vars)
    fd = np.zeros_like(ders)
    for k in range(n_vars):
        h = 1e-6 * max(1.0, np.abs(X[:, k]).max())
        Xp, Xm = X.copy(), X.copy()
        Xp[:, k] += h
        Xm[:, k] -= h
        fd[:, :, k] = (reference(ops, Xp) - reference(ops, Xm)) / (2 * h)
    norm = np.abs(fd).max(axis=2, keepdims=True) + 1e-9 * scale[None, :, None]
    assert (np.abs(ders - fd) / norm).max() < 1e-5


def test_only_selected_slots_depend_on_solids():
    """Accumulation, kinetic source and the permeability multiplier are the only
    operators with a solid-axis gradient; every other slot is a copied field."""
    prop, ops = build()
    X = sample_states(5, seed=3)
    fields, evaluator = make_evaluator(ops, X.shape[1])
    vals, ders = evaluator.compose(X)
    solid = np.abs(ders[:, :, [1, 2]]).max(axis=(0, 2))
    dependent = set(np.where(solid > 0)[0])
    reacting = np.where(np.abs(STOICH).sum(axis=0) > 0)[0]
    expected = (
        set(range(ops.ACC_OP, ops.ACC_OP + prop.nc))
        | {ops.KIN_OP + int(i) for i in reacting}
        | {ops.MULT_OP}
    )
    assert dependent == expected


def test_blocks_outside_the_index_list_are_untouched():
    prop, ops = build()
    X = sample_states(4, seed=5)
    _, evaluator = make_evaluator(ops, X.shape[1])
    vals = value_vector(np.full(len(X) * ops.n_ops, -1.0))
    ders = value_vector(np.full(len(X) * ops.n_ops * X.shape[1], -1.0))
    evaluator.evaluate_with_derivatives(
        value_vector(X.ravel()),
        index_vector(np.array([1, 3], dtype=np.int32)),
        vals,
        ders,
    )
    vals = np.asarray(vals).reshape(len(X), ops.n_ops)
    assert (vals[[0, 2]] == -1.0).all() and (vals[[1, 3]] != -1.0).any()


def test_table_provider_matches_reference_at_nodes_and_is_consistent_in_cells():
    """The C++ multilinear table over FluidFieldsEvaluator (padded n_ops) reproduces the
    reference at its nodes; inside a cell the composed gradient is the derivative of the
    composed value (interpolant gradients through the chain rule)."""
    import darts.interpolators as itors

    prop, ops = build()
    fields = FluidFieldsEvaluator(ops)
    origin, step = [95.0, 1e-3, 1e-3, 1e-3, 0.33], [1.0, 0.01, 0.01, 0.01, 0.01]
    name = next(
        n
        for n in sorted(dir(itors))
        if n.startswith('multilinear_cpu_interpolator_d_5_')
        and int(n.rsplit('_', 1)[1]) >= fields.n_fields
    )
    n_ops_table = int(name.rsplit('_', 1)[1])
    table = getattr(itors, name)(fields, value_vector(origin), value_vector(step))
    evaluator = FluidSpaceOperators(table, n_ops_table, fields, 7)
    # states whose fluid sub-state sits on grid nodes: exact
    X = sample_states(6, seed=7)
    X[:, [0, 3, 4, 5, 6]] = np.array(origin) + np.array(
        [[3, 2, 1, 3, 2]] * len(X)
    ) * np.array(step)
    vals, ders = evaluator.compose(X)
    ref = reference(ops, X)
    assert (np.abs(vals - ref) / (np.abs(ref).max(axis=0) + 1e-300)).max() < 1e-12
    assert len(table.point_data_full) == 2**5  # one cell materialized (its 32 vertices)
    # off-node: composed gradient == FD of the composed value (same interpolant)
    Xc = X[:1].copy()
    Xc[0, [0, 3, 4, 5, 6]] += 0.37 * np.array(step)
    _, d = evaluator.compose(Xc)
    for k in range(7):
        h = 1e-6 * max(1.0, abs(Xc[0, k]))
        Xp, Xm = Xc.copy(), Xc.copy()
        Xp[0, k] += h
        Xm[0, k] -= h
        fd = (evaluator.compose(Xp)[0] - evaluator.compose(Xm)[0])[0] / (2 * h)
        assert np.allclose(d[0, :, k], fd, rtol=1e-6, atol=1e-8 * np.abs(fd).max())


if __name__ == '__main__':
    pytest.main([__file__])
