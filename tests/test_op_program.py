"""Operator programs (darts.physics.base.op_program) for the fluid-space composition.

The composition of :class:`FluidSpaceOperators` is written once (``compose_expr``)
and evaluated on dual numbers (``compose``, the Python composer) or traced into an
:class:`OpProgram` for the native composer. These tests pin, on the fake-flash
fixtures of ``test_fluid_space`` (two and three minerals):

* ``compose`` against the composition written directly on Dual arrays, bit for bit;
* the traced program run by the numpy reference executor against ``compose``
  (``np.array_equal``), including exhausted minerals and both clamps (and ties) of the
  closure of the last fluid element;
* tracer rules, encoding and validation, the hand-over to the C++ ``op_program``;
* the native CPU operator set against the Python composer (when built);
* the kinetic fields: the rates by default; log10 kin_state entries, whose layout names
  the cache, keep the saturation-ratio relations of the minerals inside a table cell.
"""

import numpy as np
import pytest
from test_fluid_space import FakeFlash, PowerLaw, Viscosity, build, sample_states

import darts.interpolators as itors
from darts.interpolators import (
    index_vector,
    operator_set_evaluator_iface,
    value_vector,
)
from darts.physics.base.dual import Dual, DualAlgebra
from darts.physics.base.op_program import (
    Op,
    OpProgram,
    TapeBuilder,
    TraceError,
    finish,
    trace_program,
)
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

requires_native = pytest.mark.skipif(
    not hasattr(itors, 'operator_set_program_evaluator'),
    reason='darts.interpolators is built without the native operator program',
)

ELEMENTS3 = [
    'Solid_CaCO3',
    'Solid_CaMg(CO3)2',
    'Solid_MgCO3',
    'Ca',
    'Mg',
    'C',
    'O',
    'H',
]
MW3 = {
    'Solid_CaCO3': 100.0869,
    'Solid_CaMg(CO3)2': 184.401,
    'Solid_MgCO3': 84.31,
    'Ca': 40.078,
    'Mg': 24.305,
    'C': 12.0096,
    'O': 15.999,
    'H': 1.007,
}
STOICH3 = np.array(
    [
        [-1, 0, 0, 1, 0, 1, 3, 0],
        [0, -1, 0, 1, 1, 2, 6, 0],
        [0, 0, -1, 0, 1, 1, 3, 0],
    ],
    dtype=float,
)
EPS_POW2 = 2.0**-36  # a closure floor 1 - sum(z_f) can hit exactly
CASES = [(2, None), (2, EPS_POW2), (3, None), (3, EPS_POW2)]


class FakeFlash3(FakeFlash):
    """The fake flash with a saturation ratio for dolomite."""

    def evaluate(self, state):
        out = list(super().evaluate(state))
        out[4] = dict(out[4], **{'SR_CaMg(CO3)2': 0.3 + out[4]['SR_MgCO3']})
        return tuple(out)


def build3(gas=True):
    """Three kinetic minerals (calcite, dolomite, magnesite), five fluid elements."""
    phases = {'gas': 0, 'liq': 1}
    prop = PropertyContainer(
        phases=phases,
        components_name=ELEMENTS3,
        Mw=MW3,
        stoich_matrix=STOICH3,
        eps_z=1e-12,
        temperature=323.15,
        fc_mask=np.array([False] * 3 + [True] * 5),
    )
    prop.flash_ev = FakeFlash3(prop.f_mask_state, prop.n_solid, gas=gas)
    prop.permporo_mult_ev = PowerLaw(8.0)
    prop.diffusion_ev = {
        ph: ConstFunc(np.r_[np.zeros(3), np.ones(5)] * 4.5e-5) for ph in phases
    }
    prop.rel_perm_ev = {ph: PowerLaw(2) for ph in phases}
    prop.viscosity_ev = {ph: Viscosity() for ph in phases}
    area = LinearReactionSurfaceArea(initial_area_per_mol=0.925)
    prop.kinetic_rate_ev = {
        m: KineticRate(
            min_z=1e-12,
            mineral_name=m.split('_', 1)[1],
            mechanisms=['acidic', 'neutral', 'carbonate'],
            surface_area_ev=area,
        )
        for m in prop.minerals
    }
    for m, dens in zip(prop.minerals, (2710.0, 2840.0, 2958.0), strict=True):
        prop.rock_compr_ev[m] = ConstFunc(1e-6)
        prop.rock_density_ev[m] = DensityBasic(compr=1e-6, dens0=dens, p0=1.0)
    ops = ReservoirOperators(prop, thermal=False, extrapolation_flag=False, dz=1e-3)
    return prop, ops


def make_operators(n_min, eps_z=None, gas=True, kinetic_fields='rates'):
    """``(prop, ops, fields, FluidSpaceOperators)`` with the direct (flash) provider."""
    prop, ops = build(gas=gas) if n_min == 2 else build3(gas=gas)
    if eps_z is not None:
        prop.eps_z = eps_z
    fields = FluidFieldsEvaluator(ops, kinetic_fields)
    n_vars = 1 + prop.nc - 1
    ev = FluidSpaceOperators(
        DirectFields(fields, h_rel=1e-7), fields.n_fields, fields, n_vars
    )
    return prop, ops, fields, ev


def special_states(ev, n, seed):
    """Random states whose first rows exercise every branch of the composition:
    exhausted minerals (zero and at the composition floor), the closure clamped from
    below (``1 - sum z_f < eps``) and from above (``> 1 - (nc-1) eps``) and both ties."""
    rng = np.random.default_rng(seed)
    s, f = ev.s_axes, ev.f_axes
    X = np.zeros((n, ev.n_vars))
    X[:, 0] = rng.uniform(95.0, 110.0, n)
    X[:, s] = rng.uniform(0.01, 0.3, (n, len(s)))
    X[:, f[:-2]] = rng.uniform(1e-3, 0.05, (n, len(f) - 2))
    X[:, f[-2]] = rng.uniform(1e-3, 0.08, n)
    X[:, f[-1]] = 1 / 3 + rng.uniform(0.0, 0.05, n)
    eps, nc = ev.prop.eps_z, ev.prop.nc
    X[0:4, s] = 0.0  # every mineral exhausted
    X[4, s[0]] = 0.0  # one mineral exhausted
    X[5, s] = 1e-11  # at the composition floor
    X[6:9, f] = [0.5, 0.3, 0.2, 0.1]  # closure clamped to eps
    X[9:12, f] = 1e-14  # closure clamped to 1 - (nc-1) eps
    X[12, f] = [(nc - 1) * eps, 0.0, 0.0, 0.0]  # tie of the upper clamp
    X[13, f] = [1.0 - eps, 0.0, 0.0, 0.0]  # tie of the lower clamp (eps a power of 2)
    return X


def random_fields(ev, n, seed):
    """Fields ``F`` (n, n_fields) and gradients (n, n_fields, ny); surface rates of
    either sign, or log10 kin_state entries on both sides of 1 and of the saturation-ratio
    cap."""
    rng = np.random.default_rng(seed)
    F = rng.uniform(0.5, 2.0, (n, ev.n_fields))
    if ev.kinetic_fields == 'rates':
        F[:, ev.n_ops + 1 :] *= rng.choice([-1.0, 1.0], (n, ev.n_min)) * 1e-7
    else:
        F[:, ev.n_ops + 1 :] = rng.uniform(-3.0, 3.0, (n, len(ev.kin_state_keys)))
    dF = rng.normal(size=(n, ev.n_fields, len(ev.y_axes)))
    return F, dF


def use_fields(ev, F, dF):
    """Feed fixed fields to ``ev.compose`` instead of its provider."""
    ev.fields_at = lambda X: (F, dF)


def dual_composition(ev, X):
    """The operators of ``ev`` composed directly on Dual arrays, independently of
    ``compose_expr``: the bitwise oracle of ``FluidSpaceOperators.compose``."""
    F, dF = ev.fields_at(X)
    n, nd = X.shape
    ops, prop = ev.ops, ev.prop
    nc, ns = prop.nc, prop.n_solid
    values = F[:, : ev.n_ops].copy()
    ders = np.zeros((n, ev.n_ops, nd))
    ders[:, :, ev.y_axes] = dF[:, : ev.n_ops, :]

    def fld(j):
        return Dual.field(F[:, j], dF[:, j, :], ev.y_axes, nd)

    p = Dual.var(X[:, 0], 0, nd)
    z_s = [Dual.var(X[:, k], k, nd) for k in ev.s_axes]
    z_f = [Dual.var(X[:, k], k, nd) for k in ev.f_axes]
    eps = prop.eps_z
    z_f.append(
        Dual.minimum(Dual.maximum(1.0 - Dual.sum(z_f), eps), 1.0 - (nc - 1) * eps)
    )
    v_f = fld(ev.n_ops)
    R = [fld(ev.n_ops + 1 + m) for m in range(ev.n_min)]
    rho_s = [prop.rock_density_ev[k].evaluate(p) / prop.Mw[k] for k in ev.mineral_keys]
    S = Dual.sum(z_s)
    vol_sum = (1.0 - S) * v_f + Dual.sum([z_s[m] / rho_s[m] for m in range(ns)])
    rho_t = 1.0 / vol_sum
    out = {}
    for m, k in enumerate(ev.mineral_keys):
        min_z = prop.kinetic_rate_ev[k].min_z
        out[ops.ACC_OP + m] = (z_s[m] - min_z) * rho_t + min_z * rho_s[m]
    for i in range(nc - ns):
        out[ops.ACC_OP + ns + i] = (1.0 - S) * z_f[i] * rho_t
    for m, k in enumerate(ev.mineral_keys):
        sat_m = (z_s[m] - prop.kinetic_rate_ev[k].min_z) / rho_s[m] * rho_t
        rate = (
            prop.kinetic_rate_ev[k].surface_area_ev.evaluate(sat_m)
            * rho_s[m]
            * R[m]
            * (-86400.0)
        )
        for i in np.flatnonzero(ev.stoich[m]):
            slot = ops.KIN_OP + int(i)
            term = rate * float(ev.stoich[m, i])
            out[slot] = term if slot not in out else out[slot] + term
    mult = prop.permporo_mult_ev.evaluate((1.0 - S) * v_f * rho_t)
    for j in range(ops.nph):
        out[ops.MULT_OP + j] = mult
    for slot, d in out.items():
        values[:, slot] = d.val
        ders[:, slot, :] = d.der
    return values, ders


def assert_same_bits(a, b):
    assert a.shape == b.shape and a.dtype == b.dtype
    assert np.ascontiguousarray(a).tobytes() == np.ascontiguousarray(b).tobytes()


def check_branches(ev, X):
    """The special rows of :func:`special_states` reach the intended branches."""
    eps, nc = ev.prop.eps_z, ev.prop.nc
    closure = 1.0 - X[:, ev.f_axes].sum(axis=1)  # same left fold as Dual.sum
    assert (closure[6:9] < eps).all()
    assert (closure[9:12] > 1.0 - (nc - 1) * eps).all()
    assert closure[12] == 1.0 - (nc - 1) * eps
    if eps == EPS_POW2:
        assert closure[13] == eps


# ----------------------------------------------------------------- composition
@pytest.mark.parametrize('n_min, eps_z', CASES)
def test_compose_equals_the_dual_composition_bitwise(n_min, eps_z):
    _, _, _, ev = make_operators(n_min, eps_z)
    X = special_states(ev, 400, seed=n_min)
    use_fields(ev, *random_fields(ev, len(X), seed=10 + n_min))
    V, D = ev.compose(X)
    V_ref, D_ref = dual_composition(ev, X)
    assert_same_bits(V, V_ref)
    assert_same_bits(D, D_ref)


@pytest.mark.parametrize('kinetic_fields', ['rates', 'log_kin_state'])
@pytest.mark.parametrize('n_min, eps_z', CASES)
def test_traced_program_equals_compose(n_min, eps_z, kinetic_fields):
    _, _, _, ev = make_operators(n_min, eps_z, kinetic_fields=kinetic_fields)
    X = special_states(ev, 400, seed=n_min)
    check_branches(ev, X)
    F, dF = random_fields(ev, len(X), seed=20 + n_min)
    use_fields(ev, F, dF)
    V, D = ev.trace().run_numpy(X, F, dF)
    V_ref, D_ref = ev.compose(X)
    assert np.array_equal(V, V_ref)
    assert np.array_equal(D, D_ref)


@pytest.mark.parametrize('gas', [True, False])
def test_traced_program_equals_compose_on_flash_fields(gas):
    _, _, _, ev = make_operators(2, gas=gas)
    X = sample_states(12, seed=11)
    F, dF = ev.fields_at(X)  # fake flash, finite differences
    use_fields(ev, F, dF)
    V, D = ev.trace().run_numpy(X, F, dF)
    V_ref, D_ref = ev.compose(X)
    assert np.array_equal(V, V_ref)
    assert np.array_equal(D, D_ref)


def test_program_layout_of_the_three_mineral_composition():
    prop, ops, fields, ev = make_operators(3)
    prog = ev.trace()
    reacting = np.flatnonzero(np.abs(STOICH3).sum(axis=0)).tolist()
    composed = (
        list(range(ops.ACC_OP, ops.ACC_OP + prop.nc))
        + [ops.KIN_OP + i for i in reacting]
        + list(range(ops.MULT_OP, ops.MULT_OP + ops.nph))
    )
    assert prog.stored_slots == sorted(composed)
    assert (prog.passthrough[:, 0] == prog.passthrough[:, 1]).all()
    assert sorted(prog.passthrough[:, 0].tolist() + composed) == list(range(ops.n_ops))
    assert (prog.n_vars, prog.n_ops, prog.n_fields) == (8, ops.n_ops, ev.n_ops_provider)
    assert prog.y_axes.tolist() == fields.y_axes == [0, 4, 5, 6, 7]
    assert prog.code.dtype == np.int32 and prog.code.shape == (prog.n_instructions, 6)
    assert prog.imm.dtype == np.float64 and prog.imm.shape == (prog.n_instructions,)
    stores = prog.code[prog.code[:, 0] == Op.STORE]
    constants = prog.imm[prog.code[:, 0] == Op.CONST].tolist()
    assert len(set(constants)) == len(constants)  # each constant loaded once
    assert (stores[:, 5] == (1 << 8) - 1).all()  # every composed row depends on all 8
    selects = prog.code[prog.code[:, 0] == Op.SELECT]
    assert len(selects) == 2 and (selects[:, 1] != selects[:, 4]).all()
    assert prog.n_regs < prog.n_instructions - len(stores)  # registers are reused
    mult_slots = list(range(ops.MULT_OP, ops.MULT_OP + ops.nph))
    assert prog.slots_using({Op.POWC, Op.EXP, Op.LOG}) == mult_slots
    listing = prog.disassemble().splitlines()
    assert len(listing) == 1 + prog.n_instructions + 1
    assert all(f'  store op[{s}] <- r' in prog.disassemble() for s in mult_slots)


# ---------------------------------------------------------------------- tracer
def generic_composition(A, x, f):
    """Every construct the tracer accepts (on Dual as well); one value stored in two
    slots and a state entry stored as it is."""
    a, b, c, d = (x(k) for k in range(4))
    g, h = f(0), f(2)
    first = (a * b / (1.0 + c)) ** 1.5 + A.minimum(a, 0.7) * c.exp() - (b + 1.0).log()
    return {
        0: first,
        1: np.exp(g) * np.sqrt(h) - np.log(a) + np.negative(d) + h.sqrt(),
        2: 2.0 / a - np.float64(3.0) * b + 1 - c / 4 + np.add(np.float64(1.0), d),
        3: A.maximum(0.5, A.minimum(g, h)) * A.sum([1.0, a, b, c]) - np.power(d, 3.0),
        4: -((a - b) ** 2) + A.maximum(a, a) + A.minimum(b, b),  # ties
        5: np.float64(0.5) - g + np.array([2.0]) * h - g / np.float64(7.0),
        6: (a * b) * (a * b) + d**0.5 + A.sum(z * z for z in (a, g)),
        7: d,
        8: first,
    }


def test_tracer_replays_the_dual_formulas_bitwise():
    rng = np.random.default_rng(3)
    n, n_vars, y_axes = 500, 4, [0, 2]
    X = rng.uniform(0.2, 2.0, (n, n_vars))
    F = rng.uniform(0.5, 2.0, (n, 3))
    dF = rng.normal(size=(n, 3, len(y_axes)))
    prog = trace_program(
        generic_composition,
        n_vars,
        y_axes,
        n_ops=11,
        n_fields=3,
        passthrough={9: 1, 10: 0},
    )
    V, D = prog.run_numpy(X, F, dF)
    out = generic_composition(
        DualAlgebra,
        lambda k: Dual.var(X[:, k], k, n_vars),
        lambda j: Dual.field(F[:, j], dF[:, j, :], y_axes, n_vars),
    )
    for slot, d in out.items():
        assert np.array_equal(V[:, slot], d.val), slot
        assert np.array_equal(D[:, slot, :], d.der), slot
    stores = prog.code[prog.code[:, 0] == Op.STORE]
    assert stores[stores[:, 1] == 0, 2] == stores[stores[:, 1] == 8, 2]  # one register
    for slot, j in ((9, 1), (10, 0)):
        assert np.array_equal(V[:, slot], F[:, j])
        assert np.array_equal(D[:, slot][:, y_axes], dF[:, j, :])
        assert not D[:, slot][:, [1, 3]].any()


def test_dead_code_is_removed():
    def compose(A, x, f):
        (x(1) * f(0)).exp()  # traced, never stored
        return {0: x(0) * 2.0}

    prog = trace_program(compose, 2, [0], n_ops=2, n_fields=1, passthrough={1: 0})
    assert prog.n_traced == 7
    assert prog.code[:, 0].tolist() == [Op.STATE, Op.CONST, Op.MUL, Op.STORE]


def test_tracer_hash_conses_repeated_expressions():
    tb = TapeBuilder(3, [0])
    a, b = tb.var(0), tb.var(1)
    assert (a * b).id == (a * b).id != (b * a).id
    assert (2.0 * a).id == (a * 2.0).id == (np.float64(2.0) * a).id
    assert (
        tb.const(2.0).id == tb.lift(np.float64(2.0)).id == tb.lift(np.array([2.0])).id
    )
    assert tb.const(0.0).id != tb.const(-0.0).id
    assert tb.minimum(a, b).id == tb.minimum(a, b).id != tb.maximum(a, b).id
    assert tb.var(0).id == a.id and tb.field(1).id == tb.field(1).id


@pytest.mark.parametrize(
    'compose, message',
    [
        (lambda A, x, f: {0: x(0) if x(0) else x(1)}, 'branch'),
        (
            lambda A, x, f: {0: A.maximum(x(0), 0.0) if x(0) > 0.5 else x(1)},
            'comparison',
        ),
        (lambda A, x, f: {0: x(0) if x(0) == 0.0 else x(1)}, 'equality test'),
        (lambda A, x, f: {0: x(0) if x(0) != x(1) else x(1)}, 'equality test'),
        (lambda A, x, f: {0: x(0) * float(x(1))}, 'numeric value'),
        (lambda A, x, f: {0: np.maximum(x(0), 0.0)}, 'A.minimum / A.maximum'),
        (lambda A, x, f: {0: np.abs(x(0))}, 'numpy.absolute'),
        (lambda A, x, f: {0: x(0) ** x(1)}, 'constant exponents'),
        (lambda A, x, f: {0: 2.0 ** x(0)}, 'unsupported operand'),
        (lambda A, x, f: {0: x(0) * np.ones(4)}, 'cannot be traced'),
        (lambda A, x, f: {0: x(0) + A.minimum(1.0, 2.0)}, 'at least one traced'),
        (lambda A, x, f: {0: 1.0}, 'not a value traced'),
    ],
)
def test_untraceable_constructs_raise(compose, message):
    with pytest.raises(TypeError, match=message):
        trace_program(compose, 2, [0], n_ops=1, n_fields=1)


def test_untraceable_numpy_functions_raise_trace_error():
    tb = TapeBuilder(2, [0])
    with pytest.raises(TraceError):
        np.maximum(tb.var(0), 0.0)
    with pytest.raises(TraceError):
        finish(TapeBuilder(2, [0]), {0: tb.var(0)}, {}, n_ops=1, n_fields=1)


# ------------------------------------------------------------------ validation
@pytest.mark.parametrize(
    'out, passthrough, message',
    [
        ({0: 0}, {1: 0}, r'not written \[2\]'),
        ({0: 0}, {0: 0, 1: 1, 2: 2}, r'written more than once \[0\]'),
        ({0: 0, 1: 1}, {2: 5}, r'passthrough \(2, 5\) out of range'),
        ({0: 0, 1: 1, 2: 4}, {}, r'invalid c = 4 for FIELD'),
        ({0: 0, 1: 1, 2: 1, 3: 0}, {}, r'store slot 3 outside'),
    ],
)
def test_slot_routing_is_validated(out, passthrough, message):
    def compose(A, x, f):  # out: {slot: field read by the program}
        return {slot: x(0) * f(j) for slot, j in out.items()}

    with pytest.raises(ValueError, match=message):
        trace_program(compose, 2, [0], n_ops=3, n_fields=3, passthrough=passthrough)


def test_encoding_is_validated():
    prog = trace_program(lambda A, x, f: {0: x(0) * f(0)}, 2, [1], 2, 1, {1: 0})
    code = prog.code.copy()
    assert code[:, 0].tolist() == [Op.STATE, Op.FIELD, Op.MUL, Op.STORE]
    args = (prog.imm, prog.passthrough, prog.y_axes, prog.n_regs, 2, 2, 1)
    OpProgram(code, *args)
    for row, col, value, message in [
        (2, 5, 0, 'mask'),  # MUL with a wrong gradient mask
        (2, 2, 7, 'read before'),  # undefined operand register
        (0, 0, 99, 'unknown opcode'),
        (3, 2, int(code[0, 1]), 'store mask'),  # store of the STATE register
        (3, 3, int(code[0, 1]), 'one register'),  # store with a second operand
    ]:
        bad = code.copy()
        bad[row, col] = value
        with pytest.raises(ValueError, match=message):
            OpProgram(bad, *args)
    with pytest.raises(ValueError, match='n_vars'):
        TapeBuilder(33, [0])
    with pytest.raises(ValueError, match='y_axes'):
        TapeBuilder(3, [0, 0])
    with pytest.raises(ValueError, match='y_axes'):
        TapeBuilder(3, [])
    with pytest.raises(ValueError, match='state index'):
        TapeBuilder(3, [0]).var(3)


def test_masks_cover_32_state_variables():
    def compose(A, x, f):
        return {0: x(31) * x(30) + f(0), 1: -x(31)}

    prog = trace_program(compose, 32, [0, 31], n_ops=3, n_fields=1, passthrough={2: 0})
    assert (prog.code[:, 5] < 0).any()  # bit 31 as the int32 sign bit
    rng = np.random.default_rng(0)
    X, F, dF = (
        rng.uniform(1, 2, (6, 32)),
        rng.uniform(1, 2, (6, 1)),
        rng.normal(size=(6, 1, 2)),
    )
    V, D = prog.run_numpy(X, F, dF)
    out = compose(
        DualAlgebra,
        lambda k: Dual.var(X[:, k], k, 32),
        lambda j: Dual.field(F[:, j], dF[:, j, :], [0, 31], 32),
    )
    for slot, d in out.items():
        assert np.array_equal(V[:, slot], d.val) and np.array_equal(D[:, slot], d.der)


# ---------------------------------------------------------------- native hand-over
def test_to_native_passes_flattened_lists(monkeypatch):
    calls = []
    monkeypatch.setattr(
        itors, 'op_program', lambda *args: calls.append(args) or 'op', raising=False
    )
    _, ops, _, ev = make_operators(3)
    prog = ev.trace()
    assert prog.to_native() == 'op'
    ((code, imm, passthrough, y_axes, n_regs, n_vars, n_ops, n_fields),) = calls
    assert code == prog.code.ravel().tolist() and len(code) == 6 * prog.n_instructions
    assert imm == prog.imm.tolist() and len(imm) == prog.n_instructions
    assert passthrough == prog.passthrough.ravel().tolist()
    assert len(passthrough) == 2 * (ops.n_ops - len(prog.stored_slots))
    assert y_axes == [0, 4, 5, 6, 7]
    assert all(type(v) is int for v in code + passthrough + y_axes)
    assert all(type(v) is float for v in imm)
    assert (n_regs, n_vars, n_ops, n_fields) == (
        prog.n_regs,
        8,
        ops.n_ops,
        ev.n_ops_provider,
    )
    assert all(type(v) is int for v in (n_regs, n_vars, n_ops, n_fields))


def test_to_native_needs_the_native_build(monkeypatch):
    monkeypatch.delattr(itors, 'op_program', raising=False)
    prog = trace_program(lambda A, x, f: {0: x(0)}, 1, [0], 1, 1)
    with pytest.raises(ImportError, match='op_program'):
        prog.to_native()


# ------------------------------------------------------------------ flash probe
class RecordingFlash:
    def __init__(self, flash):
        self.flash, self.states = flash, []

    def evaluate(self, state):
        self.states.append(np.array(state, dtype=float))
        return self.flash.evaluate(state)


def test_flash_probe_runs_once_after_the_first_evaluation():
    prop, ops = build()
    prop.flash_ev = RecordingFlash(prop.flash_ev)
    fields = FluidFieldsEvaluator(ops)
    y = sample_states(2, seed=4)[:, fields.y_axes]
    values = value_vector(np.zeros(fields.n_fields))
    fields.evaluate(value_vector(y[0]), values)
    first = np.asarray(values).copy()
    states = prop.flash_ev.states
    assert len(states) == 3  # the point, then the probe at zero and non-zero minerals
    assert not states[0][fields.s_axes].any() and not states[1][fields.s_axes].any()
    assert (states[2][fields.s_axes] == 0.15).all()
    assert all(np.array_equal(s[fields.y_axes], y[0]) for s in states)
    fields.evaluate(value_vector(y[1]), values)
    fields.evaluate(value_vector(y[0]), values)
    assert len(states) == 5 and np.array_equal(np.asarray(values), first)


@pytest.mark.parametrize('output', ['kinetic state', 'gas density', 'gas composition'])
def test_flash_probe_rejects_a_flash_that_reads_the_minerals(output):
    class MineralFlash(FakeFlash):
        def evaluate(self, state):
            nu_v, x, y, rho, kin, *rest = super().evaluate(state)
            if output == 'kinetic state':
                kin['SR_CaCO3'] += state[1]
            elif output == 'gas density':
                rho['gas'] *= 1.0 + state[1]
            else:
                y = y + state[1]
            return (nu_v, x, y, rho, kin, *rest)

    prop, ops = build()
    prop.flash_ev = MineralFlash(prop.f_mask_state, prop.n_solid)
    fields = FluidFieldsEvaluator(ops)
    y = sample_states(1, seed=4)[0, fields.y_axes]
    with pytest.raises(ValueError, match='the flash depends on the mineral entries'):
        fields.evaluate(value_vector(y), value_vector(np.zeros(fields.n_fields)))


# --------------------------------------------------------------------- physics
def make_physics(fields_mode, composer, **kwargs):
    from darts.engines import timer_node
    from darts.physics.chemistry.physics import ElementBasedReactiveFlow

    timer = timer_node()
    timer.node['simulation'] = timer_node()  # as DartsModel provides it
    return ElementBasedReactiveFlow(
        timer,
        ['Solid_CaCO3', 'Solid_MgCO3', 'Ca', 'Mg', 'C', 'O', 'H'],
        ['gas', 'liq'],
        axes_step=[1.0] + [0.01] * 6,
        axes_origin=[95.0] + [1e-3] * 5 + [0.33],
        extrapolation_flag=False,
        cache=False,
        fields_mode=fields_mode,
        composer=composer,
        **kwargs,
    )


def attach_fields(physics, ops):
    physics.fluid_fields_evaluators[0] = FluidFieldsEvaluator(ops)
    physics.fluid_fields_provider = {}
    physics.fluid_space_reference = {}
    physics.fluid_space_program = {}


def test_physics_validates_the_composer():
    with pytest.raises(ValueError, match="composer must be 'python' or 'native'"):
        make_physics('table', 'cuda')
    physics = make_physics('direct', 'native')
    attach_fields(physics, build()[1])
    with pytest.raises(NotImplementedError, match="needs fields_mode='table'"):
        physics._create_fluid_space_operators(0, 'cpu', 'multilinear', 'd', False)


def test_physics_python_composer_is_the_dual_operator_set():
    physics = make_physics('direct', 'python')
    attach_fields(physics, build()[1])
    op_set = physics._create_fluid_space_operators(0, 'cpu', 'multilinear', 'd', False)
    assert type(op_set) is FluidSpaceOperators
    assert op_set.provider is physics.fluid_fields_provider[0]
    assert isinstance(op_set.provider, DirectFields)
    assert not physics.fluid_space_reference and not physics.fluid_space_program


# ---------------------------------------------------------------------- native
class SyntheticFields(operator_set_evaluator_iface):
    """Smooth fields defined for every ``y`` (no flash), so the table can serve any
    state, including the clamped and exhausted ones."""

    def __init__(self, fields):
        super().__init__()
        self.n_fields, self.n_ops, self.n_min = (
            fields.n_fields,
            fields.n_ops,
            fields.n_min,
        )
        # surface rates of either sign, or log10 kin_state entries in [-3, 3]
        self.scale = 1e-7 if fields.kinetic_fields == 'rates' else 6.0
        rng = np.random.default_rng(7)
        self.w = rng.uniform(-3.0, 3.0, (fields.n_fields, len(fields.y_axes)))
        self.w[:, 0] *= 0.01  # pressure ~ 100 bar

    def evaluate(self, state, values):
        v = np.asarray(values)
        v[: self.n_fields] = 1.0 + 0.5 * np.sin(self.w @ np.asarray(state))
        v[self.n_ops + 1 : self.n_fields] -= 1.0
        v[self.n_ops + 1 : self.n_fields] *= self.scale
        return 0


def cpu_table(evaluator, n_fields, origin, step):
    name = min(
        (
            n
            for n in dir(itors)
            if n.startswith(f'multilinear_cpu_interpolator_d_{len(origin)}_')
            and int(n.rsplit('_', 1)[1]) >= n_fields
        ),
        key=lambda n: int(n.rsplit('_', 1)[1]),
    )
    table = getattr(itors, name)(evaluator, value_vector(origin), value_vector(step))
    table.init()
    return table, int(name.rsplit('_', 1)[1])


def evaluate_op_set(op_set, X, idx, n_ops):
    n, n_vars = X.shape
    vals = value_vector(np.full(n * n_ops, -1.0))
    ders = value_vector(np.full(n * n_ops * n_vars, -1.0))
    rc = op_set.evaluate_with_derivatives(
        value_vector(X.ravel()), index_vector(idx), vals, ders
    )
    return (
        rc,
        np.asarray(vals).reshape(n, n_ops),
        np.asarray(ders).reshape(n, n_ops, n_vars),
    )


def assert_slots_equal(program, A, A_ref):
    """``A[:, slot]`` equal to the reference for every slot. In slots computed through
    pow / exp / log, numpy's SIMD kernels and libm differ by a few ulp per call, which
    the cancelling kinetic sums and affinities amplify in small entries: these slots
    agree within 256 eps of the slot's largest magnitude."""
    loose = program.slots_using({Op.POWC, Op.EXP, Op.LOG})
    exact = [s for s in range(program.n_ops) if s not in loose]
    assert np.array_equal(A[:, exact], A_ref[:, exact])
    err = np.abs(A[:, loose] - A_ref[:, loose])
    tol = 256 * np.finfo(float).eps * np.abs(A_ref[:, loose]).max(axis=0)
    np.testing.assert_array_less(
        err, np.broadcast_to(tol, err.shape) + np.finfo(float).tiny
    )


@requires_native
@pytest.mark.parametrize('kinetic_fields', ['rates', 'log_kin_state'])
@pytest.mark.parametrize('n_min', [2, 3])
def test_native_cpu_op_set_equals_python_composer(n_min, kinetic_fields):
    _, ops, fields, _ = make_operators(n_min, kinetic_fields=kinetic_fields)
    origin, step = [95.0, 1e-3, 1e-3, 1e-3, 0.33], [1.0, 0.01, 0.01, 0.01, 0.01]
    table, n_table = cpu_table(SyntheticFields(fields), fields.n_fields, origin, step)
    n_vars = 1 + ops.property.nc - 1
    reference = FluidSpaceOperators(table, n_table, fields, n_vars)
    program = reference.trace()
    native = itors.operator_set_program_evaluator(table, program.to_native())
    X = special_states(reference, 300, seed=30 + n_min)
    idx = np.flatnonzero(np.arange(len(X)) % 7 != 3).astype(np.int32)
    rc, V_ref, D_ref = evaluate_op_set(reference, X, idx, ops.n_ops)
    rc_native, V, D = evaluate_op_set(native, X, idx, ops.n_ops)
    assert rc == rc_native == 0
    skipped = np.setdiff1d(np.arange(len(X)), idx)
    assert (V[skipped] == -1.0).all() and (D[skipped] == -1.0).all()
    assert_slots_equal(program, V[idx], V_ref[idx])
    assert_slots_equal(program, D[idx], D_ref[idx])
    single = value_vector(np.zeros(ops.n_ops))
    assert native.evaluate(value_vector(X[idx[0]]), single) == 0
    assert np.array_equal(np.asarray(single), V[idx[0]])


class PowerArea:
    """Surface area growing as the 2/3 power of the mineral volume fraction: its
    derivative is singular at zero mineral content."""

    def evaluate(self, sat):
        return 0.925 * sat ** (2.0 / 3.0)


@pytest.mark.parametrize('native', [False, pytest.param(True, marks=requires_native)])
def test_non_finite_composition_returns_minus_two(native):
    """Both composers report a non-finite operator with code -2, which makes the
    engine abandon the Newton iteration."""
    prop, ops, fields, _ = make_operators(2)
    for k in fields.mineral_keys:
        prop.kinetic_rate_ev[k].surface_area_ev = PowerArea()
    origin, step = [95.0, 1e-3, 1e-3, 1e-3, 0.33], [1.0, 0.01, 0.01, 0.01, 0.01]
    table, n_table = cpu_table(SyntheticFields(fields), fields.n_fields, origin, step)
    reference = FluidSpaceOperators(table, n_table, fields, 1 + prop.nc - 1)
    op_set = reference
    if native:
        op_set = itors.operator_set_program_evaluator(
            table, reference.trace().to_native()
        )
    X = special_states(reference, 40, seed=5)
    with np.errstate(divide='ignore', invalid='ignore'):
        rc_bad, _, _ = evaluate_op_set(
            op_set, X, np.arange(6, dtype=np.int32), ops.n_ops
        )
        rc_ok, V, D = evaluate_op_set(
            op_set, X, np.arange(6, 40, dtype=np.int32), ops.n_ops
        )
    # rows 0-5: a mineral at zero or at the floor (no reactive surface)
    assert rc_bad == -2
    assert rc_ok == 0 and np.isfinite(V[6:]).all() and np.isfinite(D[6:]).all()


class ZeroFields(operator_set_evaluator_iface):
    def evaluate(self, state, values):
        np.asarray(values)[:] = 0.0
        return 0


@requires_native
def test_native_op_set_checks_the_table_layout():
    program = trace_program(
        lambda A, x, f: {0: x(5) * f(0)}, 6, [0, 1, 2, 3, 4], n_ops=1, n_fields=8
    ).to_native()
    fields = ZeroFields()

    def table(n_dims, n_ops):
        cls = getattr(itors, f'multilinear_cpu_interpolator_d_{n_dims}_{n_ops}')
        return cls(
            fields,
            value_vector([95.0] + [0.0] * (n_dims - 1)),
            value_vector([1.0] * n_dims),
        )

    itors.operator_set_program_evaluator(table(5, 8), program)
    with pytest.raises(
        ValueError, match='spans 4 coordinates, the program reads n_y = 5'
    ):
        itors.operator_set_program_evaluator(table(4, 8), program)
    with pytest.raises(ValueError, match='has 10 operators per point'):
        itors.operator_set_program_evaluator(table(5, 10), program)


@requires_native
def test_physics_native_composer_equals_its_reference():
    _, ops = build()
    physics = make_physics('table', 'native')
    attach_fields(physics, ops)
    op_set = physics._create_fluid_space_operators(0, 'cpu', 'multilinear', 'd', False)
    reference = physics.fluid_space_reference[0]
    program = physics.fluid_space_program[0]
    assert isinstance(reference, FluidSpaceOperators)
    assert reference.provider is physics.fluid_fields_provider[0]
    assert program.n_fields == reference.n_ops_provider and program.n_ops == ops.n_ops
    X = sample_states(40, seed=8)
    idx = np.arange(len(X), dtype=np.int32)
    rc, V_ref, D_ref = evaluate_op_set(reference, X, idx, ops.n_ops)
    rc_native, V, D = evaluate_op_set(op_set, X, idx, ops.n_ops)
    assert rc == rc_native == 0
    assert_slots_equal(program, V, V_ref)
    assert_slots_equal(program, D, D_ref)


# -------------------------------------------------------------- kinetic fields
def fields_physics(prop, **kwargs):
    """ElementBasedReactiveFlow(fields_mode='table', **kwargs) over the two-mineral
    ``prop``, with its operators."""
    from darts.physics.chemistry.property_container import OutputPropertyContainer

    fl = prop.flash_ev  # what OutputPropertyContainer, ConversionOperators read
    fl.aqueous_species, fl.gas_species = [], []
    fl.mineral_names, fl.total_moles = ['CaCO3', 'MgCO3'], 1.0
    physics = make_physics('table', 'python', **kwargs)
    physics.add_property_region(prop, OutputPropertyContainer(prop))
    physics.set_operators()
    return physics


def fields_cache_name(physics, cache_dir):
    """The point-cache file create_interpolator names for the fields table."""
    physics.cache, physics.cache_dir, physics.created_itors = True, cache_dir, []
    physics.fluid_fields_provider, physics.fluid_space_reference = {}, {}
    physics.fluid_space_program = {}
    physics._create_fluid_space_operators(0, 'cpu', 'multilinear', 'd', False)
    physics.cache = False  # an empty table: nothing to write back
    return physics.created_itors[-1][1]


def test_the_default_kinetic_fields_are_the_surface_rates():
    """The surface rates of the minerals, under the cache name of the reservoir operators."""
    fields = fields_physics(build()[0]).fluid_fields_evaluators[0]
    prop, ops = fields.prop, fields.ops
    assert (fields.kinetic_fields, fields.kin_state_keys) == ('rates', [])
    assert fields.n_fields == ops.n_ops + 1 + 2
    assert fields.cache_version == ops.cache_version == ReservoirOperators.CACHE_VERSION
    values = value_vector(np.zeros(fields.n_fields))
    fields.evaluate(value_vector(sample_states(1, seed=6)[0, fields.y_axes]), values)
    rates = [
        prop.kinetic_rate_ev[k].surface_rate(prop.kin_state, prop.temperature)
        for k in fields.mineral_keys
    ]
    assert np.asarray(values)[ops.n_ops + 1 :].tolist() == rates
    with pytest.raises(ValueError, match="kinetic_fields must be 'rates' or"):
        FluidFieldsEvaluator(ops, 'log')


def test_log_kin_state_cache_name_follows_the_order_of_the_keys(tmp_path):
    """The log10 kin_state fields follow the order of the mechanisms: the same mechanisms
    in another order are another column layout, so another cache file."""

    def physics(mechanisms, kinetic_fields):
        prop, _ = build()
        for m, kr in prop.kinetic_rate_ev.items():
            prop.kinetic_rate_ev[m] = KineticRate(
                1e-11, kr.mineral, mechanisms, kr.surface_area_ev
            )
        return fields_physics(prop, kinetic_fields=kinetic_fields)

    pk = ['acidic', 'neutral', 'carbonate']
    reordered = ['carbonate', 'acidic', 'neutral']
    log = [physics(m, 'log_kin_state') for m in (pk, reordered)]
    assert [p.fluid_fields_evaluators[0].kin_state_keys for p in log] == [
        ['SR_CaCO3', 'Act(H+)', 'Act(CO2)', 'SR_MgCO3'],
        ['SR_CaCO3', 'Act(CO2)', 'Act(H+)', 'SR_MgCO3'],
    ]
    rates = [physics(m, 'rates') for m in (pk, reordered)]
    names = [fields_cache_name(p, str(tmp_path)) for p in log + rates]
    # the rates of either order share their cache: the same law and layout
    assert len(set(names[:3])) == 3 and names[2] == names[3]


class FakeFlashCarbonates(FakeFlash3):
    """Saturation ratios over 14 decades across one table cell (origin 1e-3, step 0.01)
    of the Ca and Mg axes, with SR_dolomite = K SR_calcite SR_magnesite, K > 1."""

    def evaluate(self, state):
        out = list(super().evaluate(state))
        cal, mag = 10.0 ** (14.0 * (state[4:6] - 1e-3) / 0.01 - 11.9)
        sr = {'SR_CaCO3': cal, 'SR_CaMg(CO3)2': 10.58 * cal * mag, 'SR_MgCO3': mag}
        out[4] = dict(out[4], **sr)
        return tuple(out)


def test_log_kin_state_keeps_the_saturation_ratio_relations_in_a_table_cell():
    """Calcite and magnesite precipitating where dolomite dissolves contradicts
    SR_dolomite = K SR_calcite SR_magnesite with K > 1. In a table cell whose nodes range
    from undersaturated to capped saturation ratios, the interpolated rates compose it;
    the kinetic laws on the interpolated log10 kin_state entries do not."""
    origin, step = [95.0, 1e-3, 1e-3, 1e-3, 0.33], [1.0, 0.01, 0.01, 0.01, 0.01]
    u = np.linspace(0.0, 1.0, 51)
    X = np.zeros((u.size**2, 8))
    X[:, 0], X[:, 1:4], X[:, 6:8] = 95.5, 0.1, [6e-3, 0.335]
    X[:, 4:6] = 1e-3 + 0.01 * np.stack(np.meshgrid(u, u), axis=-1).reshape(-1, 2)

    def signs(kinetic_fields):
        """Signs of R_m, the KIN operator of mineral m: + dissolves, - precipitates."""
        prop, ops = build3()
        prop.flash_ev = FakeFlashCarbonates(prop.f_mask_state, prop.n_solid)
        fields = FluidFieldsEvaluator(ops, kinetic_fields)
        table, n_table = cpu_table(fields, fields.n_fields, origin, step)
        vals, _ = FluidSpaceOperators(table, n_table, fields, 8).compose(X)
        return [np.sign(vals[:, ops.KIN_OP + m]) for m in range(3)]

    cal, dol, mag = signs('log_kin_state')
    assert ((cal < 0) & (mag < 0)).any() and ((cal > 0) & (mag > 0)).any()
    assert not ((cal < 0) & (mag < 0) & (dol > 0)).any()
    cal, dol, mag = signs('rates')
    assert ((cal < 0) & (mag < 0) & (dol > 0)).any()


if __name__ == '__main__':
    pytest.main([__file__])
