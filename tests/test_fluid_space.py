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
from darts.physics.chemistry.property_container import (
    OutputPropertyContainer,
    PropertyContainer,
)
from darts.physics.properties.basic import ConstFunc
from darts.physics.properties.density import DensityBasic
from darts.physics.properties.flash_exceptions import FlashError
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
        elif self.gas == 'threshold':  # gas moles below the flash's gas threshold
            rho['gas'] = 0.0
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


def make_evaluator(ops, n_vars, h_rel=1e-7, kinetic_fields='rates'):
    fields = FluidFieldsEvaluator(ops, kinetic_fields)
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


@pytest.mark.parametrize('kinetic_fields', ['rates', 'log_kin_state'])
@pytest.mark.parametrize('gas', [True, False, 'threshold'])
def test_composition_reproduces_reservoir_operators(gas, kinetic_fields):
    """Also with a gas phase reported with zero density ('threshold'): it is absent
    and its moles count as aqueous in both evaluations."""
    prop, ops = build(gas=gas)
    X = sample_states(20)
    n_vars = X.shape[1]
    fields, evaluator = make_evaluator(ops, n_vars, kinetic_fields=kinetic_fields)
    # the two rates, or log10 of the two SR, a(H+) and a(CO2)
    n_kin = {'rates': 2, 'log_kin_state': 4}[kinetic_fields]
    assert fields.y_axes == [0, 3, 4, 5, 6] and fields.n_fields == ops.n_ops + 1 + n_kin
    assert (reference(ops, X)[:, ops.SAT_OP] > 0).any() == (gas is True)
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


def test_a_mineral_at_the_composition_floor_is_inert():
    """At the floor the accumulation of a mineral is min_z rho_s,m in both evaluations,
    whatever the rest of the state: its balance holds there while the fluid changes."""
    prop, ops = build()
    X = sample_states(8, seed=4)
    X[:, 1] = prop.kinetic_rate_ev['Solid_CaCO3'].min_z
    rho_s = prop.rock_density_ev['Solid_CaCO3'].evaluate(X[:, 0]) / MW['Solid_CaCO3']
    _, evaluator = make_evaluator(ops, X.shape[1])
    vals, ders = evaluator.compose(X)
    np.testing.assert_allclose(vals[:, ops.ACC_OP], X[:, 1] * rho_s, rtol=1e-14)
    np.testing.assert_allclose(
        reference(ops, X)[:, ops.ACC_OP], X[:, 1] * rho_s, rtol=1e-14
    )
    assert not ders[:, ops.ACC_OP, 2:].any()  # p (through rho_s) and z_CaCO3 only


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
        | set(range(ops.MULT_OP, ops.MULT_OP + ops.nph))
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


def test_fields_reject_a_capillary_pressure_that_changes_with_the_minerals():
    class OverallSaturationPc:  # evaluated on the overall saturations, solids included
        def evaluate(self, sat):
            return np.array([0.0, 2.0 * sat[1]])

    prop, ops = build()
    prop.capillary_pressure_ev = OverallSaturationPc()
    with pytest.raises(NotImplementedError, match='capillary pressure changes'):
        FluidFieldsEvaluator(ops)
    prop.capillary_pressure_ev = ConstFunc(np.array([0.0, 1.5]))
    FluidFieldsEvaluator(ops)


def test_fields_check_the_mineral_order():
    prop, ops = build()
    prop.rock_compr_ev = dict(reversed(prop.rock_compr_ev.items()))
    with pytest.raises(ValueError, match='rock_compr_ev must list the same minerals'):
        FluidFieldsEvaluator(ops)
    prop, ops = build()
    for name in ('kinetic_rate_ev', 'rock_density_ev', 'rock_compr_ev'):
        setattr(prop, name, dict(reversed(getattr(prop, name).items())))
    with pytest.raises(ValueError, match='must follow the solid components'):
        FluidFieldsEvaluator(ops)


def test_direct_fields_return_the_code_of_a_failed_batch():
    class FailingBatch:
        def __init__(self, fields):
            self.n_fields, self.y_axes = fields.n_fields, fields.y_axes

        def evaluate_batch(self, states, n_points, values, n_ops):
            return -1

    prop, ops = build()
    fields = FluidFieldsEvaluator(ops)
    direct = DirectFields(FailingBatch(fields))
    X = sample_states(2)
    ny, nf = len(fields.y_axes), fields.n_fields
    rc = direct.evaluate_with_derivatives(
        value_vector(X[:, fields.y_axes].ravel()),
        index_vector(np.arange(2, dtype=np.int32)),
        value_vector(np.zeros(2 * nf)),
        value_vector(np.zeros(2 * nf * ny)),
    )
    assert rc == -1
    with pytest.raises(FlashError, match='rc=-1'):
        FluidSpaceOperators(direct, nf, fields, X.shape[1]).compose(X)


def test_output_treats_a_zero_density_gas_as_absent():
    class OutputFlash(FakeFlash):
        aqueous_species, gas_species = ['H2O', 'CO2(aq)'], ['CO2(g)']
        mineral_names = ['CaCO3', 'MgCO3']

        def evaluate(self, state):
            nu_v, x, y, rho, kin, volume, _, _ = super().evaluate(state)
            return nu_v, x, y, rho, kin, volume, np.array([0.9, 0.1]), np.array([1.0])

    prop, ops = build(gas='threshold')
    prop.flash_ev = OutputFlash(prop.f_mask_state, prop.n_solid, gas='threshold')
    output = OutputPropertyContainer(prop)
    output.evaluate(sample_states(1, seed=2)[0])
    assert output.satV == 0.0 and 0.0 < output.porosity < 1.0


def test_dual_rejects_equality_tests():
    d = Dual.var(np.array([0.0, 1.0]), 0, 2)
    with pytest.raises(TypeError, match='equality test'):
        _ = d == 0.0
    with pytest.raises(TypeError, match='equality test'):
        _ = 0.0 != d


if __name__ == '__main__':
    pytest.main([__file__])
