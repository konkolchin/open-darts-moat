"""fields_mode='table'/'direct' composition with the HermanskaOelkers laws: the
Oelkers & Addassi calcite / magnesite laws (acidic + carbonate_inhibited, sigma 1, 3.94)
read the kin_state keys Act(HCO3-), Act(CO3-2): fields of the surface rates, or of the
log10 kin_state entries the laws read (kinetic_fields='log_kin_state').
The OBL cache names of the reservoir and output operators carry a digest of the laws."""

import numpy as np
import pytest
import test_fluid_space as tfs

from darts.interpolators import value_vector
from darts.physics.chemistry.fluid_space import (
    FluidFieldsEvaluator,
    FluidSpaceOperators,
)
from darts.physics.properties.kinetics import KineticRate, LinearReactionSurfaceArea


class FakeFlashCarbonate(tfs.FakeFlash):
    def evaluate(self, state):
        out = list(super().evaluate(state))
        z = np.append(state[self.f_mask_state], 1.0 - state[self.f_mask_state].sum())
        c = (z / z.sum())[2]
        carbonate = {'Act(HCO3-)': 1e-3 + 0.5 * c, 'Act(CO3-2)': 1e-8 * (1 + 30 * c)}
        out[4] = dict(out[4], **carbonate)
        return tuple(out)


def build_new(gas=True):
    prop, ops = tfs.build(gas=gas)
    prop.flash_ev = FakeFlashCarbonate(prop.f_mask_state, prop.n_solid, gas=gas)
    area = LinearReactionSurfaceArea(0.925, area_basis='geometric')
    prop.kinetic_rate_ev = {
        m: KineticRate(
            1e-11,
            m.split('_', 1)[1],
            None,
            area,
            kinetic_database='HermanskaOelkers',
            roughness=8.0,
        )
        for m in prop.minerals
    }
    return prop, ops


@pytest.mark.parametrize('gas', [True, False])
def test_new_laws_compose_like_the_reservoir_operators(gas):
    prop, ops = build_new(gas)
    calcite = prop.kinetic_rate_ev['Solid_CaCO3']
    assert [m.name for m in calcite.mechanisms] == ['acidic', 'carbonate_inhibited']
    X = tfs.sample_states(20)
    fields, evaluator = tfs.make_evaluator(ops, X.shape[1])
    ref = tfs.reference(ops, X)
    assert (ref[:, ops.KIN_OP : ops.KIN_OP + prop.nc] != 0).any()
    vals, _ = evaluator.compose(X)
    scale = np.abs(ref).max(axis=0) + 1e-300
    assert (np.abs(vals - ref) / scale).max() < 1e-9
    assert ops.cache_version.startswith('_v6_k')
    assert fields.cache_version == ops.cache_version


@pytest.mark.parametrize('kinetic_fields', ['rates', 'log_kin_state'])
def test_new_laws_table_provider_and_native_trace(kinetic_fields):
    import darts.interpolators as itors

    prop, ops = build_new()
    fields = FluidFieldsEvaluator(ops, kinetic_fields)
    if kinetic_fields == 'log_kin_state':
        carbonate = ['Act(H+)', 'Act(HCO3-)', 'Act(CO3-2)']
        assert fields.kin_state_keys == ['SR_CaCO3', *carbonate, 'SR_MgCO3']
    origin, step = [95.0, 1e-3, 1e-3, 1e-3, 0.33], [1.0, 0.01, 0.01, 0.01, 0.01]
    name = next(
        n
        for n in sorted(dir(itors))
        if n.startswith('multilinear_cpu_interpolator_d_5_')
        and int(n.rsplit('_', 1)[1]) >= fields.n_fields
    )
    table = getattr(itors, name)(fields, value_vector(origin), value_vector(step))
    evaluator = FluidSpaceOperators(table, int(name.rsplit('_', 1)[1]), fields, 7)
    X = tfs.sample_states(6, seed=7)
    nodes = np.array([[3, 2, 1, 3, 2]] * len(X))
    X[:, [0, 3, 4, 5, 6]] = np.array(origin) + nodes * np.array(step)
    vals, ders = evaluator.compose(X)
    ref = tfs.reference(ops, X)
    assert (np.abs(vals - ref) / (np.abs(ref).max(axis=0) + 1e-300)).max() < 1e-12
    # composer='native': the program replays the composition (with 'log_kin_state' the
    # laws: orders, inhibition, p = 1 / sigma)
    V, D = evaluator.trace().run_numpy(X, *evaluator.fields_at(X))
    assert np.array_equal(V, vals) and np.array_equal(D, ders)


def test_output_property_operators_carry_the_kinetics_digest():
    from test_op_program import make_physics

    from darts.physics.chemistry.property_container import OutputPropertyContainer

    def output_signature(prop):
        """Class name + cache_version, as in the OBL cache signature."""
        fl = prop.flash_ev  # what OutputPropertyContainer, ConversionOperators read
        fl.aqueous_species, fl.gas_species = [], []
        fl.mineral_names, fl.total_moles = ['CaCO3', 'MgCO3'], 1.0
        physics = make_physics(None, 'python')
        physics.add_property_region(prop, OutputPropertyContainer(prop))
        physics.set_operators()
        out = physics.property_operators[0]
        return type(out).__name__ + getattr(out, 'cache_version', '')

    assert output_signature(tfs.build()[0]) == 'PropertyOperators'  # default P&K
    prop, ops = build_new()
    assert ops.cache_version.startswith('_v6_k')
    digest = ops.cache_version[len('_v6') :]
    assert output_signature(prop) == 'PropertyOperators' + digest
