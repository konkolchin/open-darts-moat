"""The point stores of the operator sets take rows only for states that are exactly OBL grid nodes, at the coordinates
the interpolators evaluate them (``darts.interpolators.point_key``), so they never change an operator value."""

import itertools

import numpy as np

import darts.interpolators as itp
from darts.interpolators import (
    operator_set_evaluator_iface,
    point_coordinates,
    point_key,
    value_vector,
)
from darts.physics.base.operator_evaluator import FlashOperators, ReservoirOperators
from darts.physics.base.parallel_evaluator import LocalPointStore
from darts.physics.base.property_container import PropertyContainer
from darts.physics.properties.basic import ConstFunc, PhaseRelPerm
from darts.physics.properties.density import DensityBasic
from darts.physics.properties.flash import ConstantK

# Steps that are not binary fractions: z - k * dz then misses many grid nodes in the last bits
ORIGIN = np.array([1.0, 1e-10, 1e-10])
STEP = np.array([299.0 / 199.0, (1.0 - 3e-10) / 199.0, (1.0 - 3e-10) / 199.0])


class StateRecorder(operator_set_evaluator_iface):
    """Records the states at which an interpolator evaluates its supporting points."""

    def __init__(self, n_ops):
        super().__init__()
        self.n_ops = n_ops
        self.states = []

    def evaluate(self, state, values):
        self.states.append(np.array(state, copy=True))
        np.asarray(values)[:] = 0.0
        return 0

    def evaluate_batch(self, states, n_points, values, n_ops):
        self.states.extend(np.array(states, copy=True).reshape(n_points, -1))
        np.asarray(values)[:] = 0.0
        return 0


def make_operators(with_stores=True):
    """
    Reservoir operators of a three-component constant-K container sharing one FlashOperators.

    :param with_stores: attach a LocalPointStore to the operator set and to its FlashOperators
    :type with_stores: bool
    :returns: (operator set, operator-value store, flash store); the stores are None without stores
    :rtype: tuple
    """
    pc = PropertyContainer(
        phases_name=['gas', 'oil'],
        components_name=['C1', 'C4', 'C10'],
        Mw=[16.0, 58.0, 142.0],
        temperature=350.0,
    )
    pc.flash_ev = ConstantK(3, [4.0, 0.5, 0.05], 1e-10)
    pc.density_ev = {
        'gas': DensityBasic(compr=1e-3, dens0=200),
        'oil': DensityBasic(compr=1e-5, dens0=600),
    }
    pc.viscosity_ev = {'gas': ConstFunc(0.05), 'oil': ConstFunc(0.5)}
    pc.rel_perm_ev = {'gas': PhaseRelPerm('gas'), 'oil': PhaseRelPerm('oil')}
    flash = FlashOperators(pc, False, dz=STEP[1])
    ops = ReservoirOperators(pc, False, dz=STEP[1], flash_operators=flash)
    if not with_stores:
        return ops, None, None
    width = pc.flash_row_width()
    flash_store, op_store = LocalPointStore(width), LocalPointStore(ops.n_ops)
    flash.attach_point_store(
        flash_store, n_slots=width, axes_origin=ORIGIN, axes_step=STEP
    )
    ops.attach_point_store(
        op_store, n_slots=ops.n_ops, axes_origin=ORIGIN, axes_step=STEP
    )
    return ops, op_store, flash_store


def operator_values(ops, state):
    values = value_vector(np.zeros(ops.n_ops))
    ops.evaluate(value_vector(np.array(state, dtype=float)), values)
    return np.array(values)


def node(key):
    return point_coordinates(ORIGIN, STEP, np.asarray(key, dtype=np.int32))


def test_point_key_finds_exactly_the_interpolator_nodes():
    recorder = StateRecorder(4)
    itor = itp.multilinear_cpu_interpolator_d_3_4(
        recorder, value_vector(ORIGIN), value_vector(STEP)
    )
    itor.init()
    values = value_vector(np.zeros(4))
    rng = np.random.default_rng(0)
    for _ in range(50):
        state = [rng.uniform(1.0, 300.0), *rng.uniform(0.0, 0.5, 2)]
        itor.evaluate(value_vector(state), values)
    assert recorder.states
    for state in recorder.states:
        key = point_key(ORIGIN, STEP, state)
        assert key is not None and np.array_equal(node(key), state)
        assert point_key(ORIGIN, STEP, state + 0.25 * STEP) is None


def test_evaluate_between_nodes_leaves_the_stores_empty():
    # inside the simplex, and outside it (extrapolated from points between nodes)
    for state in ([50.0, 0.1, 0.2], [50.0, 0.6, 0.45]):
        ops, op_store, flash_store = make_operators()
        no_stores, _, _ = make_operators(with_stores=False)
        assert np.array_equal(
            operator_values(ops, state), operator_values(no_stores, state)
        )
        assert not op_store.rows and not flash_store.rows


def test_extrapolation_through_the_stores_changes_nothing():
    # Grid nodes one cell outside the simplex, extrapolated from supporting points inside it
    fresh, _, _ = make_operators(with_stores=False)
    for key in ([33, 120, 81], [70, 60, 141], [150, 2, 199], [199, 99, 102]):
        vertex = node(key)
        assert 1.0 - vertex[1] - vertex[2] < 0.0
        expected = operator_values(fresh, vertex)
        ops, op_store, _ = make_operators()
        assert np.array_equal(operator_values(ops, vertex), expected)
        # a stored row is the row of its node, as an interpolator evaluates it
        for support_key, row in op_store.rows.items():
            assert np.array_equal(row, operator_values(fresh, node(support_key)))
        # nor do the nodes around the vertex change it when the interpolators reached them first
        ops, op_store, _ = make_operators()
        for offsets in itertools.product(range(3), repeat=2):
            if any(offsets):
                support_key = np.array(key) - [0, *offsets]
                op_store.set_point(
                    support_key, operator_values(fresh, node(support_key))
                )
        assert np.array_equal(operator_values(ops, vertex), expected)
