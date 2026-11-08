"""The point stores of the operator sets take rows only for states that are exactly OBL grid nodes, at the coordinates
the interpolators evaluate them (``darts.interpolators.point_key``); boundary extrapolation from a grid node evaluates its
supporting points at grid nodes too, so they go through the store."""

import inspect

import numpy as np

import darts.interpolators as itp
import darts.physics.base.parallel_evaluator as parallel_evaluator
from darts.interpolators import (
    operator_set_evaluator_iface,
    point_coordinates,
    point_key,
    value_vector,
)
from darts.physics.base.operator_evaluator import (
    FlashOperators,
    PropertyOperators,
    ReservoirOperators,
)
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
    pc.check_properties()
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


def test_extrapolation_supports_are_grid_nodes():
    # Grid nodes one cell outside the simplex, extrapolated from three grid nodes inside it
    fresh, _, _ = make_operators(with_stores=False)
    for key in ([33, 120, 81], [70, 60, 141], [150, 2, 199], [199, 99, 102]):
        vertex = node(key)
        assert 1.0 - vertex[1] - vertex[2] < 0.0
        ops, op_store, _ = make_operators()
        extrapolated = operator_values(ops, vertex)
        # every supporting point went through the store, as the row of its grid node
        assert len(op_store.rows) == 3
        for support_key, row in op_store.rows.items():
            assert np.array_equal(row, operator_values(fresh, node(support_key)))
        # so the same rows, reached first by the interpolators, give the same extrapolation
        ops, op_store_2, _ = make_operators()
        for support_key in op_store.rows:
            op_store_2.set_point(support_key, operator_values(fresh, node(support_key)))
        assert np.array_equal(operator_values(ops, vertex), extrapolated)


def test_insert_point_rows_never_overwrites_cross_source():
    """``insert_point_rows`` is what ``ParallelEvaluator`` uses to merge rows tabulated by
    different workers into the shared point store; two independent sources computing different
    rows for the same key must not clobber each other -- the first row inserted wins."""
    ops_a, _, _ = make_operators(with_stores=False)
    ops_b, _, _ = make_operators(with_stores=False)
    shared_store = LocalPointStore(ops_a.n_ops)
    ops_a.attach_point_store(
        shared_store, n_slots=ops_a.n_ops, axes_origin=ORIGIN, axes_step=STEP
    )
    ops_b.attach_point_store(
        shared_store, n_slots=ops_b.n_ops, axes_origin=ORIGIN, axes_step=STEP
    )

    key = (80, 10, 10)
    row_a = np.full(ops_a.n_ops, 1.0)
    row_b = np.full(ops_b.n_ops, 2.0)
    ops_a.insert_point_rows([(key, row_a)])
    ops_b.insert_point_rows([(key, row_b)])

    assert np.array_equal(shared_store.try_get_point(key), row_a)


def test_shared_flash_store_across_operator_sets():
    """Two operator sets of one region share one FlashOperators: the first to evaluate at a grid
    node computes the flash (a cache miss); the other restores it from the flash store instead of
    recomputing (a cache hit) -- the point-store reuse FlashOperators adds."""
    ops, _, _ = make_operators()
    props = PropertyOperators(
        ops.property, False, dz=STEP[1], flash_operators=ops.flash
    )

    state = node([80, 10, 10])
    ops.evaluate(
        value_vector(np.array(state, dtype=float)), value_vector(np.zeros(ops.n_ops))
    )
    assert (ops.flash.cache_misses, ops.flash.cache_hits) == (1, 0)

    props.evaluate(
        value_vector(np.array(state, dtype=float)), value_vector(np.zeros(props.n_ops))
    )
    assert (ops.flash.cache_misses, ops.flash.cache_hits) == (1, 1)


def test_worker_local_flash_store_shared_across_operator_families():
    """``_attach_worker_stores`` -- what a multiprocessing worker uses to wire its per-region flash
    cache -- gives every evaluator of a region the same ``LocalPointStore`` for its ``FlashOperators``,
    mirroring the parent's shared store (a flash computed for one operator family in the worker is a
    hit for another family in that same worker). Calls the real wiring function directly against this
    process's globals instead of spinning up a multiprocessing Pool, since the wiring itself -- not the
    process boundary -- is what is under test here (the process boundary is covered separately by
    ``test_insert_point_rows_never_overwrites_cross_source``, which exercises the parent-side merge
    ``ParallelEvaluator`` performs with the rows such a worker ships back)."""
    ops, _, _ = make_operators(with_stores=False)
    props = PropertyOperators(
        ops.property, False, dz=STEP[1], flash_operators=ops.flash
    )

    cfg = {
        'axes_origin': ORIGIN,
        'axes_step': STEP,
        'flash_axes_origin': ORIGIN,
        'flash_axes_step': STEP,
    }
    saved_evaluators = parallel_evaluator._worker_evaluators
    try:
        parallel_evaluator._worker_evaluators = {'reservoir': ops, 'property': props}
        parallel_evaluator._attach_worker_stores({'reservoir': cfg, 'property': cfg})

        state = node([80, 10, 10])
        ops.evaluate(
            value_vector(np.array(state, dtype=float)),
            value_vector(np.zeros(ops.n_ops)),
        )
        assert (ops.flash.cache_misses, ops.flash.cache_hits) == (1, 0)

        props.evaluate(
            value_vector(np.array(state, dtype=float)),
            value_vector(np.zeros(props.n_ops)),
        )
        assert (ops.flash.cache_misses, ops.flash.cache_hits) == (1, 1)
    finally:
        parallel_evaluator._worker_evaluators = saved_evaluators
        parallel_evaluator._worker_op_stores = {}
        parallel_evaluator._worker_flash_stores = {}


def test_share_flash_operators_defaults():
    """``share_flash_operators`` defaults to False on the plain ``PhysicsBase`` (simple analytical
    flashes -- black/dead-oil, ``ConstantK``, ... -- rarely benefit from the point-store bookkeeping),
    and to True on the physics stacks with an expensive flash where sharing pays for itself."""
    from darts.physics.base.physics import PhysicsBase
    from darts.physics.chemistry.physics import ElementBasedReactiveFlow
    from darts.physics.eos_physics import EoSPhysics
    from darts.physics.mech.poroelasticity import Poroelasticity

    def default_of(cls):
        return (
            inspect.signature(cls.__init__).parameters['share_flash_operators'].default
        )

    assert default_of(PhysicsBase) is False
    assert default_of(Poroelasticity) is False
    assert default_of(EoSPhysics) is True
    assert default_of(ElementBasedReactiveFlow) is True
