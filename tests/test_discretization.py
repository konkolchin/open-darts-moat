"""model.discretization: native values, validation, the binding rule, support checks and the binding
points on fake models (the real-model regressions run in models/run_test_suite2.py)."""

import copy
import inspect
import math
import pickle
import warnings
from types import SimpleNamespace as NS

import pytest

E = pytest.importorskip("darts.engines")

from darts.discretization import (  # noqa: E402
    IHU,
    MPFA,
    NATIVE,
    PPU,
    SPU,
    SUPPORT,
    TPFA,
    WENO2,
    AbsentPhaseDensity,
    BackwardEuler,
    ContactSpec,
    DiscretizationSpec,
    MechDiscretizer,
    PMDiscretizer,
    TermsSpec,
    TimeSpec,
    UnsupportedApproximationError,
)
from darts.discretization import binding as B  # noqa: E402


class Model(NS):
    """Fake model: only what the binding reads."""


def engine(name, **attrs):
    """Engine stand-in whose class name family() resolves like the pybind class name."""
    return type(
        name, (), dict(is_fickian_energy_transport_on=True, dispersivity=[], **attrs)
    )()


def model(engine_name='engine_super_cpu2_2', thermal=False, **kw):
    mesh = NS(stencil=[], velocity_appr=[])
    return Model(
        discretization=DiscretizationSpec(),
        _discretization_bound={},
        params=E.sim_params(),
        reservoir=NS(mesh=mesh, grav_acceleration_for_spe=0.0),
        physics=NS(engine=engine(engine_name), thermal=thermal, property_containers={}),
        has_dfm_well=False,
        **kw,
    )


def init(m, discr_type=None):
    """S1 + S2 + S3 of DartsModel.init on the fake model."""
    B.resolve(m, discr_type, 'cpu')
    B.setup(m)
    B.sync(m, at_init=True)
    return m


# ----------------------------------------------------------------------------------- native values
def test_native_values_match_fresh_objects():
    D = pytest.importorskip("darts.discretizer")
    from darts.physics.base.physics import PhysicsBase
    from darts.reservoirs.reservoir_base import ReservoirBase

    setup, live = B._params_pairs(weno=True)
    targets = [
        (E.sim_params(), setup + live),
        (E.pm_discretizer(), PMDiscretizer().pairs()),
        (D.poro_mech_discretizer(), MechDiscretizer().pairs()),
        (D.thermoporo_mech_discretizer(), MechDiscretizer().pairs()),
    ]
    for target, pairs in targets:
        for attr, path, to_cpp, from_cpp in pairs:
            assert from_cpp(getattr(target, attr)) == NATIVE[path], (
                type(target).__name__,
                attr,
            )
            assert (
                from_cpp(to_cpp(NATIVE[path])) == NATIVE[path]
            )  # the conversions round-trip
    assert (
        E.engine_super_cpu2_2().is_fickian_energy_transport_on
        is NATIVE['terms.fickian_energy_transport']
    )
    for engine_class in (
        E.engine_super_cpu2_2,
        getattr(E, 'engine_super_gpu2_2', None),
    ):
        if engine_class is not None:  # GPU builds only
            fresh = engine_class()
            for attr, path, _, from_cpp in B.UPWIND:
                assert from_cpp(getattr(fresh, attr)) == NATIVE[path], attr
    assert PhysicsBase.absent_phase_density is NATIVE['terms.absent_phase_density']
    assert (
        inspect.signature(PhysicsBase.init_physics).parameters['discr_type'].default
        == NATIVE['flux']
    )
    t = E.timer_node()
    t.node["initialization"] = E.timer_node()
    res = ReservoirBase.__new__(ReservoirBase)
    ReservoirBase.__init__(res, t)
    assert res.grav_acceleration_for_spe == NATIVE['terms.potential_energy_gravity']
    assert (
        B.contact_solver(model()) == E.contact_solver.RETURN_MAPPING
    )  # the solver reinit() sets by default


# ------------------------------------------------------------------------------------- validation
@pytest.mark.parametrize(
    'make',
    [
        lambda: WENO2(epsilon=0.0),
        lambda: WENO2(epsilon=math.nan),
        lambda: WENO2(power=0),
        lambda: WENO2(power=1.5),
        lambda: WENO2(power=math.inf),
        lambda: WENO2(face_bound=-1.0),
        lambda: WENO2(face_bound=math.nan),
        lambda: WENO2(condition_limit=1.0),
        lambda: WENO2(condition_limit=math.nan),
        lambda: WENO2(max_candidates=65),
        lambda: WENO2(max_candidates=math.nan),
        lambda: WENO2(max_candidates=math.inf),
        lambda: WENO2(bound_fallback=1),
        lambda: TermsSpec(phase_existence_tolerance=-1.0),
        lambda: TermsSpec(potential_energy_gravity=math.inf),
        lambda: TermsSpec(fickian_energy_transport=0),
        lambda: TermsSpec(permporo='yes'),
        lambda: TermsSpec(phase_existence_ramp=-1.0),
        lambda: TermsSpec(gravity_face_density='harmonic'),
        lambda: IHU(smoothing=-1.0),
        lambda: IHU(reference_density=0.0),
        lambda: AbsentPhaseDensity((0.5,), rule='co2'),
        lambda: AbsentPhaseDensity((0.5,), face='mean'),
        lambda: AbsentPhaseDensity((0.5,), rule='nfp'),  # needs a tie_line_flash
        lambda: AbsentPhaseDensity((0.5,), face='signed', tie_line_flash=object()),
        lambda: PMDiscretizer(scheme='stabilized'),
        lambda: PMDiscretizer(min_alpha_stabilization=-1.0),
        lambda: MechDiscretizer(gradients_extended_stencil=1),
        lambda: ContactSpec('newton'),
    ],
)
def test_validation_raises_value_error_naming_the_field(make):
    with pytest.raises(ValueError, match=r'discretization\.'):
        make()


def test_kinds_slots_dict_and_copies():
    for make in (
        lambda: DiscretizationSpec(transport='weno2'),
        lambda: DiscretizationSpec(flux=SPU()),
        lambda: TimeSpec(flow=None),
        lambda: DiscretizationSpec(mechanics=TermsSpec()),
    ):
        with pytest.raises(TypeError, match=r'discretization\.'):
            make()
    assert (
        WENO2(condition_limit=math.inf).condition_limit == math.inf
    )  # no limit, as in C++
    assert (
        PMDiscretizer(min_alpha_stabilization=0.0).min_alpha_stabilization == 0.0
    )  # no floor
    spec = DiscretizationSpec(
        flux=MPFA(), transport=WENO2(face_bound=4.0), time=TimeSpec(BackwardEuler())
    )
    with pytest.raises(AttributeError):
        spec.transport.face_bund = 3.0  # slots: a typo raises
    d = spec.to_dict()
    assert (
        d['flux'] == {'name': 'mpfa'}
        and d['transport']['name'] == 'weno2'
        and d['time']['flow'] == {'name': 'backward_euler'}
    )
    assert copy.deepcopy(spec) == spec and pickle.loads(pickle.dumps(spec)) == spec


# --------------------------------------------------------------------------------- the binding rule
PAIR = [('tol', 'terms.phase_existence_tolerance', float, float)]


class Store(NS):
    """A storage object (sim_params, a reservoir, a discretizer) with one bound attribute."""


def bind(m, t, spec=..., write=True):
    if spec is not ...:
        m.discretization.terms.phase_existence_tolerance = spec
    err = B._bind(m._discretization_bound, m.discretization, t, PAIR, write)
    return err or (
        m._discretization_bound['eff']['terms.phase_existence_tolerance'],
        t.tol,
    )


def test_bind_truth_table():
    m, t = model(), Store(tol=1e-6)
    assert bind(m, t) == ((1e-6, 'default'), 1e-6)  # untouched
    assert bind(m, t, 1e-3) == ((1e-3, 'spec'), 1e-3)  # explicit: written
    assert bind(m, t, 1e-2) == ((1e-2, 'spec'), 1e-2)  # later spec edit: written
    t.tol = 1e-4
    assert (
        'set it in one place' in bind(m, t)[0]
    )  # later direct write meets an explicit field
    t.tol = 1e-6
    assert (
        'set it in one place' in bind(m, t)[0]
    )  # also when it writes the native value
    m, t = model(), Store(tol=1e-6)
    bind(m, t, 1e-3)
    assert bind(m, t, None) == (
        (1e-3, 'spec'),
        1e-3,
    )  # reset to None keeps what the spec wrote
    t.tol = 1e-4
    assert bind(m, t) == ((1e-4, 'Store.tol'), 1e-4)  # ...and then follows the storage
    assert (
        m.discretization.terms.phase_existence_tolerance is None
    )  # nothing is written back into the spec
    assert bind(model(), Store(tol=1e-4)) == (
        (1e-4, 'Store.tol'),
        1e-4,
    )  # direct write, spec None: kept
    assert bind(model(), Store(tol=1e-4), 1e-4) == (
        (1e-4, 'spec'),
        1e-4,
    )  # both spellings agree
    assert (
        'set it in one place' in bind(model(), Store(tol=1e-4), 1e-3)[0]
    )  # they differ
    assert bind(model(), Store(tol=1e-6), 1e-3, write=False)[0].endswith(
        '(Store.tol = 1e-06)'
    )  # not applied
    assert bind(model(), Store(tol=1e-4), write=False) == (
        (1e-4, 'Store.tol'),
        1e-4,
    )  # consumer used a direct write
    m, t = model(), Store(tol=1e-6)
    bind(m, t, 1e-3)
    B._freeze(m._discretization_bound, ['terms.phase_existence_tolerance'], 'X')
    assert 'which X used' in bind(m, t, 1e-2)[0]  # frozen: spec edit
    m.discretization.terms.phase_existence_tolerance, t.tol = None, 5e-3
    assert (
        'Store.tol = 0.005 differs from 0.001, which X used' in bind(m, t)[0]
    )  # frozen: storage write


def test_conflict_does_not_depend_on_the_hook_that_writes():
    for write_before_s2 in (
        True,
        False,
    ):  # constructor write vs set_wells()/set_solver() write
        m = model()
        m.discretization.terms.permporo = False
        if write_before_s2:
            m.params.enable_permporo = True
        B.resolve(m, None, 'cpu')
        if not write_before_s2:
            B.setup(m)
            m.params.enable_permporo = True
        with pytest.raises(ValueError, match='set it in one place'):
            B.setup(m) if write_before_s2 else B.sync(m)


# ------------------------------------------------------------------------- golden support matrix
FAMILY_ENGINE = {
    'tpfa_cpu': 'engine_super_cpu2_2_t',
    'tpfa_gpu': 'engine_super_gpu2_2_t',
    'mpfa_cpu': 'engine_super_mp_cpu2_2_t',
    'mpfa_gpu': 'engine_super_mp_gpu2_2_t',
    'elastic': 'engine_super_elastic_cpu1_1_t',
    'pm': 'engine_pm_cpu',
    'other': 'engine_nc_nl_cpu',
}
REQUEST = {
    'flux': lambda m: setattr(m.discretization, 'flux', TPFA()),
    'transport=weno2': lambda m: setattr(m.discretization, 'transport', WENO2()),
    'upwinding=ihu': lambda m: setattr(m.discretization, 'upwinding', IHU()),
    'terms.permporo': lambda m: setattr(m.discretization.terms, 'permporo', True),
    'terms.phase_existence_tolerance': lambda m: setattr(
        m.discretization.terms, 'phase_existence_tolerance', 1e-6
    ),
    'terms.phase_existence_ramp': lambda m: setattr(
        m.discretization.terms, 'phase_existence_ramp', 2.0
    ),
    'terms.fickian_energy_transport=True': lambda m: setattr(
        m.discretization.terms, 'fickian_energy_transport', True
    ),
    'terms.fickian_energy_transport=False': lambda m: setattr(
        m.discretization.terms, 'fickian_energy_transport', False
    ),
    'terms.potential_energy_gravity': lambda m: setattr(
        m.discretization.terms, 'potential_energy_gravity', 9.8
    ),
    'terms.gravity_face_density=saturation': lambda m: setattr(
        m.discretization.terms, 'gravity_face_density', 'saturation'
    ),
    'terms.absent_phase_density': lambda m: setattr(
        m.discretization.terms, 'absent_phase_density', AbsentPhaseDensity((0.5,))
    ),
    'kinetics and sources (KIN_OP)': lambda m: setattr(
        m.physics, 'property_containers', {0: NS(energy_source_ev={'q': 1})}
    ),
    'molecular diffusion': lambda m: setattr(
        m.physics, 'property_containers', {0: NS(diffusion_ev={'w': object()})}
    ),
    'velocity reconstruction and dispersion': lambda m: (
        m.physics.engine.dispersivity.append(0.1)
    ),
    'DFM wells': lambda m: setattr(m, 'has_dfm_well', True),
    'mechanics': lambda m: setattr(m.discretization, 'mechanics', MechDiscretizer()),
    'contact.solver': lambda m: (
        setattr(m.discretization.contact, 'solver', 'return_mapping'),
        setattr(m.reservoir, 'contacts', [object()]),
    ),
}
#                                          tpfa_cpu tpfa_gpu mpfa_cpu mpfa_gpu elastic pm other
GOLDEN = {
    'flux': 'YYYYNNN',
    'transport=weno2': 'YYYYNNN',
    'upwinding=ihu': 'YYNNNNN',
    'terms.permporo': 'YYNNNNN',
    'terms.phase_existence_tolerance': 'YYYYNNN',
    'terms.phase_existence_ramp': 'YYNNNNN',
    'terms.fickian_energy_transport=True': 'YYNNNNN',
    'terms.fickian_energy_transport=False': 'YNYYYNN',
    'terms.potential_energy_gravity': 'YYNNNNN',
    'terms.gravity_face_density=saturation': 'YYNNNNN',
    'terms.absent_phase_density': 'YYYYNNN',
    'kinetics and sources (KIN_OP)': 'YYNNNNN',
    'molecular diffusion': 'YYYYNNN',
    'velocity reconstruction and dispersion': 'YYNNNNN',
    'DFM wells': 'YNNNNNN',
    'mechanics': 'NNNNYYN',
    'contact.solver': 'NNNNNYN',
}


def test_support_table_is_pinned():
    fams = list(FAMILY_ENGINE)
    assert {
        k: ''.join('Y' if f in v else 'N' for f in fams) for k, v in SUPPORT.items()
    } == GOLDEN
    assert (
        B.support_table().splitlines()[2] == '| `flux` | yes | yes | yes | yes |  |  |'
    )


@pytest.mark.parametrize('fam', list(FAMILY_ENGINE))
@pytest.mark.parametrize('request_key', list(REQUEST))
def test_check_follows_the_golden_matrix(fam, request_key):
    m = model(FAMILY_ENGINE[fam], thermal=True)
    assert (
        B.check(m, B.effective(m)) == []
    )  # the defaults pass on every family, 'other' included
    REQUEST[request_key](m)
    err = B.check(m, B.effective(m))
    if GOLDEN[request_key][list(FAMILY_ENGINE).index(fam)] == 'Y':
        assert err == []
    else:
        assert len(err) == 1 and request_key.split('=')[0] in err[0]


def test_isothermal_potential_energy_only_warns():
    m = model('engine_super_cpu2_2', thermal=False)
    m.discretization.terms.potential_energy_gravity = 9.80665
    B.resolve(m, None, 'cpu')
    with pytest.warns(UserWarning, match='no effect without an energy equation'):
        B.setup(m)
    assert m.reservoir.grav_acceleration_for_spe == 9.80665


# ------------------------------------------------------------------------- lifecycle (flow path)
def test_resolve_alias_conflict_unknown_and_platform():
    m = model()
    assert B.resolve(m, None, 'cpu') == 'tpfa' and m.discretization.flux is None
    assert (
        B.resolve(m, 'mpfa', 'cpu') == 'mpfa' and m.discretization.flux is None
    )  # the spec is not written
    m.discretization.flux = MPFA()
    with pytest.raises(ValueError, match="conflicts with discretization.flux = MPFA()"):
        B.resolve(m, 'tpfa', 'cpu')
    with pytest.raises(ValueError, match=r"init\(discr_type='mfpa'\) must be one of"):
        B.resolve(model(), 'mfpa', 'cpu')
    m = model()
    m.params.transport_scheme = E.sim_params.weno2  # the legacy spelling
    assert B.resolve(m, None, 'gpu') == 'tpfa'  # the GPU engines have WENO2 and MPFA
    assert B.resolve(model(), 'mpfa', 'gpu') == 'mpfa'


def test_setup_fields_freeze_and_live_fields_follow():
    m = model()
    m.discretization.transport = WENO2(max_candidates=24)
    init(m)
    assert (
        m.params.transport_scheme == E.sim_params.weno2
        and m.params.weno_max_candidates == 24
    )
    m.discretization.transport.epsilon = 1e-10  # live: written at the next run()
    B.sync(m)
    assert m.params.weno_epsilon == 1e-10
    m.discretization.transport.max_candidates = 32
    with pytest.raises(
        ValueError,
        match=r'max_candidates = 32 differs from 24, which init\(\) \(prepare_weno',
    ):
        B.sync(m)
    m.discretization.transport.max_candidates = 24
    m.params.weno_max_candidates = 32  # e.g. in set_solver(), after prepare_weno() ran
    with pytest.raises(
        ValueError, match='sim_params.weno_max_candidates = 32 differs from 24'
    ):
        B.sync(m)
    m = init(model())
    assert (
        'transport.max_candidates' not in m._discretization_bound['eff']
    )  # WENO2 fields are not bound
    m = init(model())
    m.discretization.transport = WENO2()  # after init: the geometry was built for SPU
    with pytest.raises(
        ValueError, match="discretization.transport = 'weno2' differs from 'spu'"
    ):
        B.sync(m)


def test_direct_writes_are_kept_validated_and_warned_at_the_user_line():
    m = model()
    m.params.transport_scheme, m.params.weno_face_bound = E.sim_params.weno2, 3.0
    B.resolve(m, None, 'cpu')
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        B.setup(m)
    assert [x.filename for x in w] == [
        __file__
    ] and 'sim_params.weno_face_bound' in str(w[0].message)
    assert (
        m.discretization.transport is None and m.params.weno_face_bound == 3.0
    )  # kept, not adopted
    assert (
        dict(B.describe(m))['transport.face_bound']
        == '3.0 (sim_params.weno_face_bound)'
    )
    m = model()
    m.params.transport_scheme, m.params.weno_max_candidates = E.sim_params.weno2, 100
    B.resolve(m, None, 'cpu')
    with (
        pytest.warns(DeprecationWarning),
        pytest.raises(ValueError, match='max_candidates must be an integer'),
    ):
        B.setup(m)  # rejected before prepare_weno() reads it


def test_paths_without_setup_and_update_before_init():
    m = model()  # e.g. a model with its own init(): init_wells() and reset() without DartsModel.init()
    m.discretization.terms.potential_energy_gravity = 9.81
    with pytest.raises(ValueError, match='was not applied'):
        B.sync(m, at_init=True)
    from darts.models.darts_model import DartsModel

    dm = DartsModel.__new__(
        DartsModel
    )  # before init(): update_discretization() only validates
    dm.update_discretization()
    dm.discretization.terms.permporo = 'yes'
    with pytest.raises(ValueError, match='permporo'):
        dm.update_discretization()


def test_mesh_must_match_the_flux_family():
    m = model('engine_super_mp_cpu2_2')  # an MPFA engine on a two-point connection list
    with pytest.raises(UnsupportedApproximationError, match='two-point'):
        B.sync(m)
    m = model('engine_super_cpu2_2')
    m.reservoir.mesh.stencil = [0, 1]
    with pytest.raises(UnsupportedApproximationError, match='multi-point'):
        B.sync(m)


# ------------------------------------------------------------------------------------- mechanics
def thmc(name, target, thermal=False):
    m = model(
        'engine_pm_cpu' if name == 'pm_discretizer' else 'engine_super_elastic_cpu1_1',
        thermal=thermal,
    )
    m.discretization.mechanics = {
        'pm_discretizer': PMDiscretizer,
        'mech_discretizer': MechDiscretizer,
    }[name]()
    m.physics.discretizer_name = name
    m.reservoir = NS(
        discretizer_name=name,
        mesh=m.reservoir.mesh,
        **{'pm' if name == 'pm_discretizer' else 'discr': target},
    )
    return m


def test_mechanics_m2_m3():
    D = pytest.importorskip("darts.discretizer")
    spec = DiscretizationSpec(
        mechanics=PMDiscretizer(neumann_boundaries_grad_reconstruction=True)
    )
    pm = E.pm_discretizer()
    pm.neumann_boundaries_grad_reconstruction = (
        False  # written by a model reservoir before M2
    )
    with pytest.raises(ValueError, match='set it in one place'):
        B.apply_mechanics(spec, pm, 'pm_discretizer')
    spec.mechanics = PMDiscretizer(scheme='apply_eigen_splitting_new')
    B.apply_mechanics(spec, pm, 'pm_discretizer')
    assert pm.scheme == E.scheme_type.apply_eigen_splitting_new
    B.apply_mechanics(
        spec, D.poro_mech_discretizer(), 'mech_discretizer'
    )  # other site: no-op
    spec.mechanics = MechDiscretizer(gradients_extended_stencil=True)
    with pytest.raises(UnsupportedApproximationError, match='thermal-expansion'):
        B.apply_mechanics(
            spec,
            D.thermoporo_mech_discretizer(),
            'mech_discretizer',
        )
    m = thmc(
        'mech_discretizer',
        NS(
            neumann_boundaries_grad_reconstruction=False,
            gradients_extended_stencil=False,
        ),
    )
    B.bind_mechanics(
        m
    )  # the analytics pattern: the reservoir wrote the flag, the spec is None
    assert (
        m._discretization_bound['eff'][
            'mechanics.neumann_boundaries_grad_reconstruction'
        ][0]
        is False
    )
    m.reservoir.discr.gradients_extended_stencil = (
        True  # after the stencils were computed
    )
    with pytest.raises(ValueError, match="which the reservoir's stencils used"):
        B.sync(m)
    m = thmc(
        'pm_discretizer', E.pm_discretizer()
    )  # a reservoir that discretized without apply_mechanics
    m.discretization.mechanics.min_alpha_stabilization = 0.5
    with pytest.raises(ValueError, match=r'apply_mechanics\(spec, target, name\)'):
        B.bind_mechanics(m)
    m = thmc('pm_discretizer', E.pm_discretizer())
    m.physics.discretizer_name = None
    with pytest.raises(ValueError, match=r"use \[None, 'pm_discretizer'\]"):
        B.bind_mechanics(m)


def test_discretizer_name_alias_before_super_init():
    from darts.models.thmc_model import THMCModel

    sub = THMCModel.__new__(type('Sub', (THMCModel,), {}))
    with pytest.raises(AttributeError):
        _ = sub.discretizer_name
    sub.discretizer_name = 'pm_discretizer'
    assert (
        type(sub.discretization.mechanics) is PMDiscretizer
        and sub.discretizer_name == 'pm_discretizer'
    )
    sub.discretization.mechanics.scheme = 'average'
    sub.discretizer_name = 'pm_discretizer'  # the same name keeps the options
    assert sub.discretization.mechanics.scheme == 'average'
    with pytest.raises(ValueError, match='conflicts with PMDiscretizer'):
        sub.discretizer_name = 'mech_discretizer'
    with pytest.raises(ValueError, match='must be one of'):
        sub.discretizer_name = 'pm'


# -------------------------------------------------------------------------------------- contacts
def test_contacts_c2():
    m = thmc('pm_discretizer', E.pm_discretizer())
    con = NS(
        friction_model=E.friction.STATIC,
        normal_condition=E.normal_condition.ZERO_GAP_CHANGE,
        eta=[0.0],
    )
    m.reservoir.contacts = m.physics.engine.contacts = [con]
    m.discretization.contact.solver = 'return_mapping'
    m.physics.engine.contact_solver = (
        E.contact_solver.FLUX_FROM_PREVIOUS_ITERATION
    )  # the hook replaced it
    with pytest.raises(ValueError, match='set by setup_contact_friction'):
        B.bind_contacts(m)
    m.physics.engine.contact_solver = B.contact_solver(m)
    B.bind_contacts(m)
    assert (
        m.physics.engine.contact_solver == E.contact_solver.RETURN_MAPPING
    )  # nothing else was written
    m.discretization.contact.solver = 'flux_from_previous_iteration'
    with pytest.raises(ValueError, match=r'which THMCModel.reinit\(\) used'):
        B.sync(m)
    m = thmc('pm_discretizer', E.pm_discretizer())
    m.discretization.contact.solver = 'flux_from_previous_iteration'
    m.physics.engine.contact_solver = B.contact_solver(m)
    m.physics.engine.contacts = [
        NS(
            friction_model=E.friction.RSF,
            normal_condition=E.normal_condition.ZERO_GAP_CHANGE,
            eta=[1.0],
        ),
        NS(
            friction_model=E.friction.CNS,
            normal_condition=E.normal_condition.PENALIZED,
            eta=[0.0],
        ),
    ]
    with pytest.raises(UnsupportedApproximationError) as err:
        B.bind_contacts(m)
    for what in ('penalizes the gap', 'skips RSF', 'radiation damping', 'CNS'):
        assert what in str(err.value)
    m = thmc('pm_discretizer', E.pm_discretizer())  # no fault contacts
    m.discretization.contact.solver = 'return_mapping'
    assert 'no fault contacts' in B.check(m, B.effective(m))[0]


def test_local_iterations_is_rejected():
    with pytest.raises(ValueError, match=r"one of \('return_mapping', 'flux_from_"):
        ContactSpec('local_iterations')
    assert not hasattr(E.contact_solver, 'LOCAL_ITERATIONS')


# ---------------------------------------------------------------- describe, velocities, the table
def test_describe():
    m = model('engine_super_cpu2_2')
    m.discretization.terms.permporo = True
    assert dict(B.describe(m)) == {
        'terms.permporo': True,
        'time.flow': 'backward_euler',
    }  # before init
    init(m)
    shown = dict(B.describe(m))
    assert (
        shown['terms.permporo'] is True
        and shown['transport'] == 'spu (default)'
        and shown['flux'] == 'tpfa (default)'
    )


def test_set_scheme_pm_discretizer():
    from darts.reservoirs.unstruct_reservoir_mech import UnstructReservoirMech

    res = UnstructReservoirMech(E.timer_node(), discretizer='pm_discretizer')
    res.pm = E.pm_discretizer()
    with pytest.warns(DeprecationWarning, match='PMDiscretizer'):
        res.set_scheme_pm_discretizer('stabilized')  # scheme_type from darts.engines
    assert (res.pm.scheme, res.pm.min_alpha_stabilization) == (
        E.scheme_type.apply_eigen_splitting_new,
        0.5,
    )
    with pytest.raises(ValueError, match='unsupported'):
        res.set_scheme_pm_discretizer('bogus')


# ------------------------------------------------------------------- review round 3
def test_registries_and_containers_name_the_field():
    from darts.discretization import FLOW_TIME, TRANSPORT, effective  # noqa: F401

    with pytest.raises(ValueError, match=r"'weno', expected one of \('spu', 'weno2'\)"):
        TRANSPORT['weno']
    assert FLOW_TIME['backward_euler'] is BackwardEuler
    for kw, msg in (
        (dict(time=BackwardEuler()), 'discretization.time must be TimeSpec'),
        (dict(terms=ContactSpec()), 'discretization.terms must be TermsSpec'),
        (
            dict(contact='return_mapping'),
            'discretization.contact must be ContactSpec',
        ),
        (dict(terms=None), 'discretization.terms must be TermsSpec'),
    ):
        with pytest.raises(TypeError, match=msg):
            DiscretizationSpec(**kw)


def test_m2_m3_c2_validate_edits_made_after_m1():
    pm = E.pm_discretizer()
    for bad in (dict(min_alpha_stabilization=-1.0), dict(scheme='averge')):
        spec = DiscretizationSpec(mechanics=PMDiscretizer())
        for k, v in bad.items():
            setattr(spec.mechanics, k, v)  # in-place edit after construction (M1)
        with pytest.raises(ValueError, match=f'discretization.mechanics.{k}'):
            B.apply_mechanics(spec, pm, 'pm_discretizer')
    assert pm.min_alpha_stabilization == NATIVE['mechanics.min_alpha_stabilization']
    spec = DiscretizationSpec(mechanics=PMDiscretizer())
    spec.mechanics.neumann_boundaries_grad_reconstruction = 'no'
    with pytest.raises(ValueError, match='True or False'):
        B.apply_mechanics(spec, pm, 'pm_discretizer')
    m = thmc('pm_discretizer', E.pm_discretizer())
    m.discretization.mechanics.min_alpha_stabilization = -1.0
    with pytest.raises(ValueError, match='min_alpha_stabilization'):
        B.bind_mechanics(m)
    m = thmc('pm_discretizer', E.pm_discretizer())
    m.discretization.contact.solver = 'return_maping'
    with pytest.raises(ValueError, match='discretization.contact.solver'):
        B.contact_solver(m)


def test_class_level_declaration_and_alias_message():
    from darts.models.darts_model import DartsModel
    from darts.models.thmc_model import THMCModel

    declared = DiscretizationSpec(transport=WENO2(face_bound=4.0))
    cls = type('Declared', (DartsModel,), {'discretization': declared})
    a, b = cls.__new__(cls), cls.__new__(cls)
    assert a.discretization == declared and a.discretization is not declared
    a.discretization.transport.face_bound = 1.0  # instances do not share it
    assert b.discretization.transport.face_bound == 4.0
    sub = THMCModel.__new__(type('Sub', (THMCModel,), {}))
    sub.discretizer_name = 'pm_discretizer'
    sub.discretization = DiscretizationSpec(
        contact=ContactSpec('flux_from_previous_iteration')
    )
    with pytest.raises(AttributeError, match='drops an earlier discretizer_name'):
        _ = sub.discretizer_name


def test_effective_is_the_cache_key_of_what_runs():
    m = model()
    m.params.transport_scheme = E.sim_params.weno2  # legacy spelling: not in the spec
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        init(m)
    assert m.discretization.to_dict()['transport'] is None
    from darts.discretization import effective

    assert effective(m).to_dict()['transport']['name'] == 'weno2'


# ------------------------------------------------ upwinding, face rules, absent-phase density
def tpfa_engine():
    return engine(
        'engine_super_cpu2_2',
        flux_scheme='ppu',
        ihu_smoothing=2.0,
        ihu_reference_density=1000.0,
        opt_history_matching=False,
    )


def test_upwinding_face_density_and_ramp_bind():
    m = model()
    m.physics.engine = tpfa_engine()
    d = m.discretization
    d.upwinding, d.terms.gravity_face_density = IHU(smoothing=1.0), 'saturation'
    d.terms.phase_existence_ramp = 2.0
    init(m)
    e = m.physics.engine
    assert (e.flux_scheme, e.ihu_smoothing, e.ihu_reference_density) == (
        'ihu',
        1.0,
        1000.0,
    )
    assert m.params.gravity_face_density == E.sim_params.grav_density_saturation
    assert m.params.phase_existence_ramp == 2.0
    assert dict(B.describe(m))['upwinding.reference_density'] == '1000.0 (default)'
    d.upwinding, d.terms.gravity_face_density = (
        PPU(),
        'mean',
    )  # live: from the next run()
    B.sync(m)
    assert (
        e.flux_scheme == 'ppu'
        and m.params.gravity_face_density == E.sim_params.grav_density_mean
    )
    e.flux_scheme = 'ihu'  # a direct write meets the explicit spec
    with pytest.raises(ValueError, match='set it in one place'):
        B.sync(m)
    m = model()
    m.physics.engine = tpfa_engine()
    m.physics.engine.flux_scheme = 'ihu'  # kept, and its parameters bound
    m.params.gravity_face_density = E.sim_params.grav_density_saturation
    with pytest.warns(DeprecationWarning, match='sim_params.gravity_face_density'):
        init(m)
    assert B.effective(m).upwinding == IHU(smoothing=2.0, reference_density=1000.0)
    assert B.effective(m).terms.gravity_face_density == 'saturation'


@pytest.mark.parametrize(
    'setup, message',
    [
        (lambda m: setattr(m.discretization, 'transport', WENO2()), 'IHU replaces'),
        (lambda m: setattr(m.physics, 'nph', 3), 'two phases only'),
        (lambda m: setattr(m, 'has_dfm_well', True), 'no DFM wells'),
        (
            lambda m: setattr(m.physics.engine, 'opt_history_matching', True),
            'no adjoints',
        ),
        (
            lambda m: m.reservoir.mesh.velocity_appr.append(0),
            'no velocity reconstruction',
        ),
    ],
)
def test_ihu_cross_rules(setup, message):
    m = model('engine_super_gpu2_2')
    m.discretization.upwinding = IHU()
    assert B.check(m, B.effective(m)) == []
    setup(m)
    err = B.check(m, B.effective(m))
    assert any(message in e for e in err), err


def test_face_rules_cross_rules():
    m = model()
    t = m.discretization.terms
    t.absent_phase_density = AbsentPhaseDensity((0.5,), face='present')
    err = B.check(m, B.effective(m))
    assert len(err) == 1 and "writes the weights" in err[0]
    t.gravity_face_density = 'saturation'
    assert B.check(m, B.effective(m)) == []
    m.has_dfm_well = True  # DFM wells and the potential energy read SAT_OP
    assert any('replaces the saturations' in e for e in B.check(m, B.effective(m)))
    m.has_dfm_well, m.physics.thermal, t.potential_energy_gravity = False, True, 9.81
    assert any('replaces the saturations' in e for e in B.check(m, B.effective(m)))
    m.physics.thermal, t.potential_energy_gravity = False, None
    m.physics.engine.opt_history_matching = True
    t.phase_existence_ramp = 2.0
    err = B.check(m, B.effective(m))
    assert len(err) == 2 and all('no adjoints' in e for e in err)


def physics_model(density=None):
    """A model whose fake physics holds the absent-phase density and the operators
    PhysicsBase.set_operators() leaves."""
    m = model()
    m.physics.absent_phase_density = None
    ops = NS(absent_phase_density=None)
    m.physics.reservoir_operators, m.physics.well_operators = {0: ops}, ops
    m.discretization.terms.absent_phase_density = density
    return m


def test_absent_phase_density_reaches_the_physics_before_set_operators():
    density = AbsentPhaseDensity((0.5,), face='present')
    m = physics_model(density)
    m.discretization.terms.gravity_face_density = 'saturation'
    B.resolve(m, None, 'cpu')  # S1: before init_physics() calls set_operators()
    # a copy: the physics does not follow edits of the spec
    assert m.physics.absent_phase_density == density
    assert m.physics.absent_phase_density is not density
    with pytest.raises(UnsupportedApproximationError, match='does not end with'):
        B.setup(m)  # set_operators() did not install it
    m.physics.well_operators = m.physics.reservoir_operators[0] = NS(
        absent_phase_density=density
    )
    B.setup(m)
    B.sync(m, at_init=True)
    for change in (
        lambda: setattr(density, 'incipient_z', (0.4,)),  # in place
        lambda: setattr(
            m.discretization.terms, 'absent_phase_density', AbsentPhaseDensity((0.3,))
        ),
    ):
        change()
        with pytest.raises(ValueError, match=r'which physics.set_operators\(\) used'):
            B.sync(m)
    density = AbsentPhaseDensity((0.5,), face='present')
    # a model that skips DartsModel.init(): set_operators() ran without the density
    m = physics_model(density)
    m.discretization.terms.gravity_face_density = 'saturation'
    with pytest.raises(ValueError, match='ran without it'):
        B.sync(m, at_init=True)
    m = physics_model(density)
    m.physics.absent_phase_density = AbsentPhaseDensity((0.4,))  # set directly
    with pytest.raises(ValueError, match='set it in one place'):
        B.resolve(m, None, 'cpu')
    assert B.physics_key(physics_model()) is None
    m = physics_model(density)
    B.bind_physics(m)
    assert B.physics_key(m) == repr(density.to_dict())


class _Physics:
    absent_phase_density = None

    def set_operators(self):
        self.reservoir_operators = {0: 'operators'}


class _Rebuilt:
    """A model that ModelEvaluatorFactory rebuilds, with the spec set in its constructor or not."""

    def __init__(self, in_constructor):
        self.discretization, self._discretization_bound = DiscretizationSpec(), {}
        self.physics = _Physics()
        if in_constructor:
            self.discretization.terms.absent_phase_density = AbsentPhaseDensity((0.5,))


def test_worker_rebuilds_the_spec_or_raises():
    from darts.physics.base import parallel_evaluator as P

    main = _Rebuilt(True)
    B.bind_physics(main)
    key = B.physics_key(main)
    built = P.ModelEvaluatorFactory(_Rebuilt, (True,), {}, region=0, physics_key=key)
    assert built() == 'operators' and P.ModelEvaluatorFactory._model_cache
    # the cached model of the same constructor arguments, for a main process of other physics
    other = repr(AbsentPhaseDensity((0.4,)).to_dict())
    with pytest.raises(ValueError, match='in the constructor'):
        P.ModelEvaluatorFactory(_Rebuilt, (True,), {}, region=0, physics_key=other)()
    P.ModelEvaluatorFactory.clear_model_cache()
    late = P.ModelEvaluatorFactory(_Rebuilt, (False,), {}, region=0, physics_key=key)
    with pytest.raises(ValueError, match='in the constructor'):
        late()
    assert isinstance(P._build(late), ValueError)  # a worker raises at its first batch
    P._worker_evaluators = {'k': P._build(late)}
    with pytest.raises(RuntimeError, match='could not build its evaluator'):
        P._worker_evaluate_chunk_multi('k', None, 1, 1)
    P.ModelEvaluatorFactory.clear_model_cache()
