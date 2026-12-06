"""Density of an absent phase in the gravity operator (``AbsentPhaseDensity``) and the negative flash
(``TieLineFlash``) for H2O-CO2 and H2O-CO2-CH4 at 250 bar and 323.15 K."""

import copy
import math

import numpy as np
import pytest
from dartsflash.components import CompData
from dartsflash.libflash import EoS
from dartsflash.mixtures import Mixture

from darts.discretization import AbsentPhaseDensity
from darts.engines import timer_node, value_vector
from darts.physics.base.absent_phase_density import (
    AbsentPhaseDensityOperators,
    AbsentPhaseDensityWellOperators,
    install,
)
from darts.physics.base.operator_evaluator import ReservoirOperators, WellOperators
from darts.physics.base.physics import PhysicsBase
from darts.physics.base.property_container import PropertyContainer
from darts.physics.properties.basic import ConstFunc, PhaseRelPerm
from darts.physics.properties.density import Garcia2001
from darts.physics.properties.eos_properties import EoSDensity, EoSEnthalpy
from darts.physics.properties.tie_line_flash import TieLineFlash

P, T = 250.0, 323.15
BINARY, TERNARY = ['CO2', 'H2O'], ['C1', 'CO2', 'H2O']
INJECTED_Z = AbsentPhaseDensity.injected_z(TERNARY, {'C1': 0.05, 'CO2': 0.95})
# OBL states (p, z_C1, z_CO2): brine only (CH4 at the composition floor), gas only, two phases
BRINE, GAS, TWO = (P, 1e-11, 0.009), (P, 0.05, 0.949), (P, *INJECTED_Z)


class NoTieLine:
    """A tie-line flash that finds no tie-line."""

    components = TERNARY

    def split(self, p, T, z):
        return None

    def carrier_line(self, p, T):
        return None


class Failing:
    """A density evaluator that fails."""

    def evaluate(self, p, T, x):
        raise RuntimeError('no volume root')


class NaNGas:
    """A gas density that is NaN for gas holding CH4, e.g. that of the 'injected' tie-line."""

    def __init__(self, ev):
        self.ev = ev

    def evaluate(self, p, T, x):
        return math.nan if x[0] > 1e-3 else self.ev.evaluate(p, T, x)


def z_of(state):
    return [*state[1:], 1.0 - sum(state[1:])]


def mixture(components):
    """Peng-Robinson 'VL' hybrid with the aqueous 'Aq', PT flash [VL, Aq]."""
    nc = len(components)
    m = Mixture(CompData(components, setprops=True))
    m.set_vl_eos(
        vl_eos_name='VL',
        hybrid_aq_eos_name='Aq',
        root_order=[EoS.STABLE],
        trial_comps=list(range(nc)),
        stability_tol=1e-20,
        switch_tol=1e-2,
        max_iter=50,
        use_gmix=False,
    )
    m.set_aq_eos(aq_eos_name='Aq', stability_tol=1e-20, max_iter=10, use_gmix=True)
    m.init_ptflash(eos_order=['VL', 'Aq'])
    return m


def tie_line_flash(components):
    """TieLineFlash on a Mixture of its own, which no flash uses."""
    m = mixture(components)
    vl = m.eos['VL']
    return TieLineFlash(
        components,
        m.comp_data.Mw,
        vl,
        m.eos['Aq'],
        EoSDensity(eos=vl),
        Garcia2001(components),
    )


@pytest.fixture(scope='module')
def binary():
    return tie_line_flash(BINARY)


@pytest.fixture(scope='module')
def ternary():
    return tie_line_flash(TERNARY)


def property_container(thermal=False):
    """Property container of H2O-CO2-CH4 with the darts-flash PT flash, isothermal at T or thermal (PT)."""
    m = mixture(TERNARY)
    pc = PropertyContainer(
        phases_name=['V', 'Aq'],
        components_name=TERNARY,
        Mw=np.array(m.comp_data.Mw),
        eps_z=1e-11,
        temperature=None if thermal else T,
    )
    pc.flash_ev = m
    pc.density_ev = {'V': EoSDensity(eos=m.eos['VL']), 'Aq': Garcia2001(TERNARY)}
    pc.viscosity_ev = {'V': ConstFunc(0.05), 'Aq': ConstFunc(0.5)}
    pc.rel_perm_ev = {'V': PhaseRelPerm('gas'), 'Aq': PhaseRelPerm('wat')}
    if thermal:
        pc.enthalpy_ev = {
            'V': EoSEnthalpy(eos=m.eos['VL']),
            'Aq': EoSEnthalpy(eos=m.eos['Aq']),
        }
        pc.conductivity_ev = {'V': ConstFunc(8.4), 'Aq': ConstFunc(51.84)}
    spec = PhysicsBase.StateSpecification
    pc.check_properties(spec.PT if thermal else spec.P)
    return pc


@pytest.fixture(scope='module')
def container():
    return property_container()


def evaluate(ops, state):
    values = value_vector(np.zeros(ops.n_ops))
    ops.evaluate(value_vector(np.array(state, dtype=float)), values)
    return values.to_numpy().copy()


def operators(container, cls=AbsentPhaseDensityOperators, **config):
    kw = (
        {'absent_phase_density': AbsentPhaseDensity(INJECTED_Z, **config)}
        if config
        else {}
    )
    return cls(container, container.thermal, extrapolation_flag=False, dz=1e-3, **kw)


def phase_densities(container, state):
    container.evaluate(np.array(state, dtype=float))
    return container.dens.copy()


def test_binary_carrier_line_is_the_two_phase_flash(binary):
    nu, x, y = binary.carrier_line(P, T)
    m = mixture(BINARY)  # a Mixture of its own for the PT flash
    m.f.evaluate(P, T, [0.5, 0.5])
    res = m.f.get_flash_results()
    X = np.array(res.X).reshape(len(res.nu), 2)  # rows V, Aq
    assert nu == pytest.approx(res.nu[0], rel=1e-6)
    expected = binary.densities(P, T, X[1], X[0])
    assert binary.densities(P, T, x, y) == pytest.approx(expected, rel=1e-6)
    # one tie-line per (p, T): the negative flash of a brine and of a gas gives it too
    for z, brine in (([0.01, 0.99], True), ([0.999, 0.001], False)):
        nu_z, _, y_z = binary.split(P, T, z)
        assert nu_z < 0.0 if brine else nu_z > 1.0
        np.testing.assert_allclose(y_z, y, rtol=1e-9)


def test_negative_flash_of_brine_and_gas(ternary):
    z = np.array([5e-4, 0.009, 0.9905])
    nu, x, y = ternary.split(P, T, z)
    assert -1.0 < nu < 0.0
    ln_f_gas = np.log(y) + ternary.eos_gas.lnphi(P, T, list(y))
    ln_f_brine = np.log(x) + ternary.eos_brine.lnphi(P, T, list(x))
    np.testing.assert_allclose(ln_f_gas, ln_f_brine, atol=1e-8)
    np.testing.assert_allclose((1.0 - nu) * x + nu * y, z, atol=1e-12)
    np.testing.assert_allclose([x.sum(), y.sum()], 1.0, atol=1e-12)
    s_gas, s_brine = ternary.signed_saturations(P, T, nu, x, y)
    assert -1.0 <= s_gas < 0.0
    assert s_gas + s_brine == pytest.approx(1.0)
    nu, x, y = ternary.split(P, T, z_of(GAS))  # beyond the gas end
    assert nu > 1.0
    assert -1.0 <= ternary.signed_saturations(P, T, nu, x, y)[1] < 0.0


def test_negative_flash_continues_the_tie_line(ternary):
    nu0, x0, y0 = ternary.split(P, T, z_of(TWO))
    assert 0.0 < nu0 < 1.0
    nu, _, y = ternary.split(P, T, x0 - 0.001 * (y0 - x0))
    assert nu == pytest.approx(-0.001, rel=1e-6)
    np.testing.assert_allclose(y, y0, rtol=1e-7)
    nu, x, y = ternary.carrier_line(P, T)  # without CH4
    assert x[0] == y[0] == 0.0
    np.testing.assert_allclose((1.0 - nu) * x + nu * y, [0.0, 0.5, 0.5], atol=1e-15)


def test_rules_at_single_phase_nodes(container, ternary):
    base = [
        evaluate(operators(container, ReservoirOperators), s) for s in (BRINE, GAS, TWO)
    ]
    injected = phase_densities(container, TWO)
    split = ternary.split(P, T, z_of(BRINE))
    carrier = ternary.carrier_line(P, T)
    expected = {
        'injected': injected[0],
        'binary': ternary.densities(P, T, carrier[1], carrier[2])[0],
        'nfp': ternary.densities(P, T, split[1], split[2])[0],
    }
    assert len(set(expected.values())) == 3  # the rules differ with an impurity
    for rule, rho in expected.items():
        ops = operators(container, rule=rule, tie_line_flash=ternary)
        gas_row, brine_row = ops.GRAV_OP, ops.GRAV_OP + 1
        assert base[0][gas_row] == base[1][brine_row] == 0.0  # the default
        v = evaluate(ops, BRINE)
        assert v[gas_row] == pytest.approx(rho, rel=1e-12)
        v[gas_row] = 0.0
        np.testing.assert_array_equal(v, base[0])
        v = evaluate(ops, GAS)
        assert v[brine_row] == pytest.approx(injected[1], rel=1e-12)
        v[brine_row] = 0.0
        np.testing.assert_array_equal(v, base[1])
        np.testing.assert_array_equal(evaluate(ops, TWO), base[2])


def test_faces(container, ternary):
    present = operators(container, face='present')
    present_nfp = operators(
        container, rule='nfp', face='present', tie_line_flash=ternary
    )
    signed = operators(container, rule='nfp', face='signed', tie_line_flash=ternary)
    sat = slice(present.SAT_OP, present.SAT_OP + 2)
    for state in (BRINE, GAS, TWO):
        assert set(evaluate(present, state)[sat]) <= {0.0, 1.0}
        assert set(evaluate(present_nfp, state)[sat]) <= {0.0, 1.0}
    split = ternary.split(P, T, z_of(BRINE))
    assert evaluate(present_nfp, BRINE)[present.GRAV_OP] == pytest.approx(
        ternary.densities(P, T, split[1], split[2])[0], rel=1e-12
    )
    s_brine, s_gas = evaluate(signed, BRINE)[sat], evaluate(signed, GAS)[sat]
    assert -1.0 <= s_brine[0] < 0.0 and s_brine[1] == 1.0
    assert -1.0 <= s_gas[1] < 0.0 and s_gas[0] == 1.0
    assert s_brine[0] == ternary.signed_saturations(P, T, *split)[0]
    base = evaluate(operators(container, ReservoirOperators), TWO)
    np.testing.assert_array_equal(evaluate(signed, TWO), base)


def test_failures_keep_the_defaults(container, ternary):
    """No tie-line or a failing evaluator: the 'injected' density and the weight -1; a failed 'injected' flash:
    the 0 of ReservoirOperators."""
    injected = phase_densities(container, TWO)[0]
    failing = TieLineFlash(
        TERNARY,
        ternary.Mw,
        ternary.eos_gas,
        ternary.eos_brine,
        Failing(),
        Garcia2001(TERNARY),
    )
    for rule in ('binary', 'nfp'):
        for tlf in (NoTieLine(), failing):
            face = 'signed' if rule == 'nfp' else None
            ops = operators(container, rule=rule, face=face, tie_line_flash=tlf)
            v = evaluate(ops, BRINE)
            assert v[ops.GRAV_OP] == pytest.approx(injected, rel=1e-12)
            if rule == 'nfp':
                assert v[ops.SAT_OP] == -1.0
                assert ops.nf_fallbacks == {BRINE}
    pc = property_container()
    pc.density_ev['V'] = NaNGas(pc.density_ev['V'])
    v = evaluate(operators(pc, rule='injected'), BRINE)
    np.testing.assert_array_equal(v, evaluate(operators(pc, ReservoirOperators), BRINE))


def test_thermal_states(ternary):
    """PT states: the incipient flash and the rules at the temperature of the state."""
    pc = property_container(thermal=True)
    temperatures = (310.0, 340.0)
    for rule in ('injected', 'binary', 'nfp'):
        ops = operators(pc, rule=rule, tie_line_flash=ternary)
        for t in temperatures:
            if rule == 'injected':
                rho = phase_densities(pc, (P, *INJECTED_Z, t))[0]
            else:
                r = (
                    ternary.carrier_line(P, t)
                    if rule == 'binary'
                    else ternary.split(P, t, z_of(BRINE))
                )
                rho = ternary.densities(P, t, r[1], r[2])[0]
            v = evaluate(ops, (*BRINE, t))
            enthalpy = pc.enthalpy.copy()  # the container is left at the state
            base = evaluate(operators(pc, ReservoirOperators), (*BRINE, t))
            np.testing.assert_array_equal(pc.enthalpy, enthalpy)
            assert v[ops.GRAV_OP] == pytest.approx(rho, rel=1e-12)
            v[ops.GRAV_OP] = 0.0
            np.testing.assert_array_equal(v, base)
        assert list(ops.incipient_densities) == [(P, t) for t in temperatures]


def test_well_operators_and_container_state(container, ternary):
    config = dict(rule='nfp', face='signed', tie_line_flash=ternary)
    ops = operators(container, AbsentPhaseDensityWellOperators, **config)
    v, base = evaluate(ops, BRINE), evaluate(operators(container, WellOperators), BRINE)
    assert v[ops.GRAV_OP] == pytest.approx(
        phase_densities(container, TWO)[0], rel=1e-12
    )
    v[ops.GRAV_OP] = 0.0
    np.testing.assert_array_equal(v, base)  # the saturations are kept
    # the incipient flash leaves the container at the node state
    evaluate(operators(container, rule='nfp', tie_line_flash=ternary), BRINE)
    ph, dens = container.ph.copy(), container.dens.copy()
    np.testing.assert_array_equal(phase_densities(container, BRINE), dens)
    np.testing.assert_array_equal(container.ph, ph)


def test_configuration(container, binary, ternary):
    assert INJECTED_Z == (0.025, 0.475)
    assert AbsentPhaseDensity.injected_z(['H2O', 'CO2'], {'CO2': 1.0}) == (0.5,)
    with pytest.raises(ValueError):  # CH4 is not a component
        AbsentPhaseDensity.injected_z(TERNARY, {'CH4': 0.05, 'CO2': 0.95})
    for kw in (
        dict(rule='solute'),
        dict(face='mean'),
        dict(rule='binary'),
        dict(rule='nfp'),
        dict(face='signed', tie_line_flash=ternary),
    ):
        with pytest.raises(ValueError):
            AbsentPhaseDensity(INJECTED_Z, **kw)

    def build(config, extrapolation_flag=False, pc=container):
        return AbsentPhaseDensityOperators(
            pc, pc.thermal, extrapolation_flag, dz=1e-3, absent_phase_density=config
        )

    build(AbsentPhaseDensity(INJECTED_Z, gas='gas'))  # 'injected' needs no phase names
    for config in (
        AbsentPhaseDensity(
            INJECTED_Z, rule='binary', tie_line_flash=ternary, gas='gas'
        ),
        AbsentPhaseDensity((0.5,)),
        AbsentPhaseDensity(INJECTED_Z, rule='binary', tie_line_flash=binary),
    ):
        with pytest.raises(ValueError):
            build(config)
    with pytest.raises(ValueError):  # extrapolation would fit the face values
        build(AbsentPhaseDensity(INJECTED_Z, face='present'), extrapolation_flag=True)
    ph_container = copy.copy(container)
    ph_container.state_spec = PhysicsBase.StateSpecification.PH
    with pytest.raises(NotImplementedError):
        build(AbsentPhaseDensity(INJECTED_Z), pc=ph_container)
    mix = container.flash_ev[PhysicsBase.StateSpecification.P]
    from_flash = EoSDensity(
        flash_ev=mix, phase_idx=0, flash_results_getter=lambda: None
    )
    with pytest.raises(ValueError):
        TieLineFlash(
            TERNARY, ternary.Mw, ternary.eos_gas, ternary.eos_brine, from_flash, None
        )


def test_install(container):
    timer = timer_node()
    timer.node['simulation'] = timer_node()
    physics = PhysicsBase(TERNARY, ['V', 'Aq'], timer, axes_step=[1.0, 1e-3, 1e-3])
    for region in (0, 1):
        physics.add_property_region(container, region)
    physics.set_operators()
    assert type(physics.reservoir_operators[1]) is ReservoirOperators
    config = physics.absent_phase_density = AbsentPhaseDensity(INJECTED_Z)
    physics.set_operators()  # as binding.bind_physics() leaves it for init_physics()
    for ops in (*physics.reservoir_operators.values(), physics.well_operators):
        assert ops.absent_phase_density is config
    assert type(physics.reservoir_operators[1]) is AbsentPhaseDensityOperators
    assert type(physics.well_operators) is AbsentPhaseDensityWellOperators
    with pytest.raises(TypeError):  # it replaces the base operator sets only
        install(physics, config)
    physics.cache = True  # the OBL point cache would mix the tables of different rules
    with pytest.raises(ValueError):
        physics.set_operators()


def test_spec_copies_and_dict(binary):
    config = AbsentPhaseDensity(
        [0.5], rule='binary', tie_line_flash=binary, face='present'
    )
    assert config.incipient_z == (0.5,)
    twin = copy.deepcopy(config)  # darts-flash objects neither copy nor pickle: shared
    assert twin == config and twin.tie_line_flash is binary
    assert config.to_dict() == dict(
        incipient_z=(0.5,),
        rule='binary',
        face='present',
        tie_line_flash="TieLineFlash('CO2', 'H2O')",
        gas='V',
        brine='Aq',
    )
    for bad in ((1.5,), ('a',), 0.5):
        with pytest.raises(ValueError, match='incipient_z'):
            AbsentPhaseDensity(bad)
