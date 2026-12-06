"""Binding of ``model.discretization`` to the objects that consume it, and the
support checks.

One rule, :func:`_bind`, at every binding point (S1-S3, R, M2, M3, C2):

- a field left at None keeps what its storage holds; a direct write to a sim_params
  field is deprecated and warned once;
- an explicit field is written there, unless the storage holds a value other code
  wrote, which raises whatever hook wrote it;
- once the consumer of a setup field ran, a change of the spec or the storage raises.

Nothing is written back into the spec: ``model._discretization_bound['eff']`` records
the value the engine uses and its source, for check() and print_config().
"""

import copy
import sys
import warnings

import numpy as np

from darts.discretization.specs import FLUX, NATIVE, TRANSPORT, UPWINDING
from darts.discretization.specs import UnsupportedApproximationError as Unsupported

#: engine class-name prefix -> family; an engine matching none is 'other', which
#: rejects every request
FAMILIES = (
    ('engine_super_mp_cpu', 'mpfa_cpu'),
    ('engine_super_mp_gpu', 'mpfa_gpu'),
    ('engine_super_cpu', 'tpfa_cpu'),
    ('engine_super_gpu', 'tpfa_gpu'),
    ('engine_super_elastic', 'elastic'),
    ('engine_pm', 'pm'),
)
FLOW = ('tpfa_cpu', 'tpfa_gpu', 'mpfa_cpu', 'mpfa_gpu')
CHOICES = {'flux': FLUX, 'transport': TRANSPORT, 'upwinding': UPWINDING}
G_PAIR = ('grav_acceleration_for_spe', 'terms.potential_energy_gravity', float, float)
FICK = ('is_fickian_energy_transport_on', 'terms.fickian_energy_transport', bool, bool)
#: engine_super_cpu and _gpu; the IHU parameters only under IHU
UPWIND = [
    ('flux_scheme', 'upwinding', str, str),
    ('ihu_smoothing', 'upwinding.smoothing', float, float),
    ('ihu_reference_density', 'upwinding.reference_density', float, float),
]
ABSENT = (
    'absent_phase_density',
    'terms.absent_phase_density',
    copy.deepcopy,  # the physics holds a copy: an in-place edit of the spec is a change
    lambda v: v,
)
FLOW_SITE = 'init() (prepare_weno, init_wells)'
FLOW_HINT = '; init_wells() used the stored value (the model skips DartsModel.init())'
ABSENT_HINT = '; set_operators() ran without it (the model skips DartsModel.init())'
MECH_HINT = (
    "; the reservoir computed its stencils without it. A reservoir that builds its "
    "own discretizer receives model.discretization, calls binding.apply_mechanics("
    "spec, target, name) first, and keys any discretization cache on the options the "
    "target holds after that call"
)


def family(engine) -> str:
    name = type(engine).__name__
    return next((f for prefix, f in FAMILIES if name.startswith(prefix)), 'other')


def _obj(obj, path):
    for name in path.split('.'):
        obj = getattr(obj, name, None)
    return obj


def _get(obj, path):
    """Spec value at path; an approximation gives its NAME, a missing level None."""
    value = _obj(obj, path)
    return getattr(value, 'NAME', value)


def _raise(model, where, err, unsup=()):
    """One exception for all findings, UnsupportedApproximationError if any request
    is unsupported."""
    if err or unsup:
        lines = '\n  - '.join([*err, *unsup])
        cls = Unsupported if unsup else ValueError
        raise cls(f"{type(model).__name__} on {where}:\n  - {lines}")


def _user_stacklevel():
    """stacklevel of the first caller outside darts: the warning names the user's
    line, and Python's default filters show a DeprecationWarning there in __main__."""
    frame, level = sys._getframe(2), 2
    while frame and frame.f_globals.get('__name__', '').split('.')[0] == 'darts':
        frame, level = frame.f_back, level + 1
    return level


def _late(bound, path, values):
    """Errors for (value, name) pairs that differ from what a consumer used."""
    used, site = bound['frozen'][path]
    msg = "{} = {!r} differs from {!r}, which {} used; set it before that point"
    return [msg.format(n, v, used, site) for v, n in values if v not in (None, used)]


def _bind(bound, spec, target, pairs, write=True, hint=''):
    """Bind spec fields to attributes of ``target``; pairs are (attribute, spec path,
    to C++, from C++). write=False: the consumer ran, so an explicit value must
    already be there. Records the effective values, returns the errors."""
    last, eff, frozen = (bound.setdefault(k, {}) for k in ('last', 'eff', 'frozen'))
    err = []
    for attr, path, to_cpp, from_cpp in pairs:
        tag = f'{type(target).__name__}.{attr}'
        want, have = _get(spec, path), from_cpp(getattr(target, attr))
        if path in frozen:
            err += _late(bound, path, [(want, 'discretization.' + path), (have, tag)])
        elif want is None:  # keep: the native value, a direct write, or our own
            mine = last.get(tag) == have
            if not mine:
                last.pop(tag, None)
            src = 'spec' if mine else 'default' if have == NATIVE[path] else tag
            eff[path] = (have, src)
        elif have != want and have != last.get(tag, NATIVE[path]):
            err.append(
                f"discretization.{path} = {want!r} conflicts with {tag} = "
                f"{have!r} set directly; set it in one place"
            )
        elif have != want and not write:
            err.append(
                f"discretization.{path} = {want!r} was not applied "
                f"({tag} = {have!r}){hint}"
            )
        else:
            if have != want:
                setattr(target, attr, to_cpp(want))
            last[tag], eff[path] = want, (want, 'spec')
    return err


def _freeze(bound, paths, site):
    """The consumer at ``site`` used these fields: from now on a change raises. The value is
    copied, so an in-place edit of a mutable one (AbsentPhaseDensity) is a change too."""
    frozen = bound.setdefault('frozen', {})
    for p in paths:
        if p in bound.get('eff', {}) and p not in frozen:
            frozen[p] = (copy.deepcopy(bound['eff'][p][0]), site)


def _params_pairs(weno: bool):
    """Setup and live pairs of model.params; WENO2 parameters only under WENO2."""
    from darts.engines import sim_params

    def scheme(v):
        return getattr(sim_params, v)

    def density(v):
        return getattr(sim_params, 'grav_density_' + v)

    setup = [('transport_scheme', 'transport', scheme, lambda c: c.name)]
    live = [
        ('enable_permporo', 'terms.permporo', bool, bool),
        ('phase_existence_tolerance', 'terms.phase_existence_tolerance', float, float),
        ('phase_existence_ramp', 'terms.phase_existence_ramp', float, float),
        (
            'gravity_face_density',
            'terms.gravity_face_density',
            density,
            lambda c: c.name.removeprefix('grav_density_'),
        ),
    ]
    if weno:
        setup += [
            ('weno_condition_limit', 'transport.condition_limit', float, float),
            ('weno_max_candidates', 'transport.max_candidates', int, int),
        ]
        live += [
            ('weno_epsilon', 'transport.epsilon', float, float),
            ('weno_power', 'transport.power', int, int),
            ('weno_bound_fallback', 'transport.bound_fallback', bool, bool),
            ('weno_face_bound', 'transport.face_bound', float, float),
        ]
    return setup, live


def _bind_flow(model, write_setup):
    """sim_params, the potential-energy g of the reservoir, the engine's Fickian flag
    and upwinding, and the physics' absent-phase density (written at S1, checked here). A
    setup field is bound once: at S2, or at the first S3 on other paths."""
    bound, spec = model._discretization_bound, model.discretization
    weno = (_get(spec, 'transport') or model.params.transport_scheme.name) == 'weno2'
    setup, live = _params_pairs(weno)
    err = _bind(bound, spec, model.params, setup, write_setup, FLOW_HINT)
    err += _bind(bound, spec, model.params, live)
    if hasattr(model.reservoir, G_PAIR[0]):  # not on every reservoir class
        err += _bind(bound, spec, model.reservoir, [G_PAIR], write_setup, FLOW_HINT)
    engine = getattr(model.physics, 'engine', None)
    if engine is not None:
        err += _bind(bound, spec, engine, [FICK])
        if hasattr(engine, UPWIND[0][0]):
            ihu = (_get(spec, 'upwinding') or engine.flux_scheme) == 'ihu'
            err += _bind(bound, spec, engine, UPWIND if ihu else UPWIND[:1])
    if hasattr(model.physics, ABSENT[0]):  # set_operators() has run
        err += _bind(bound, spec, model.physics, [ABSENT], False, ABSENT_HINT)
        _freeze(bound, [ABSENT[1]], 'physics.set_operators()')
    paths = [p for _, p, _, _ in setup] + ['terms.potential_energy_gravity']
    _freeze(bound, paths, FLOW_SITE)
    return err


def effective(model):
    """The spec as the engine uses it: every None field replaced by the bound value."""
    eff, bound = copy.deepcopy(model.discretization), model._discretization_bound
    values = bound.get('eff', {})
    for path in sorted(values, key=lambda p: p.count('.')):  # a choice first
        head, _, name = path.rpartition('.')
        if path in CHOICES and getattr(eff, path) is None:
            setattr(eff, path, CHOICES[path][values[path][0]]())
        elif path not in CHOICES and hasattr(_obj(eff, head), name):
            setattr(_obj(eff, head), name, values[path][0])
    return eff


def _validated(model, err):
    """effective(), validated: a direct write gets the range checks of the spec."""
    eff = effective(model)
    try:
        eff.validate()
    except (ValueError, TypeError) as e:
        srcs = {s for _, s in model._discretization_bound['eff'].values()}
        direct = sorted(srcs - {'spec', 'default'})
        err.append(f"{e} (set directly: {', '.join(direct)})" if direct else str(e))
    return eff


def _warn_legacy(model):
    bound = model._discretization_bound
    warned = bound.setdefault('warned', set())
    new = {
        s: p
        for p, (_, s) in bound.get('eff', {}).items()
        if s.startswith('sim_params.') and s not in warned
    }
    if new:
        warned.update(new)
        uses = ', '.join(f"{s} (use discretization.{p})" for s, p in new.items())
        warnings.warn(
            f"setting {uses} directly is deprecated",
            DeprecationWarning,
            stacklevel=_user_stacklevel(),
        )


def resolve(model, discr_type, platform) -> str:
    """S1, first statement of DartsModel.init: the flux family for init_physics() and
    the checks that need no engine, before the reservoir and the OBL tables exist."""
    bound, spec = model._discretization_bound, model.discretization
    bound.clear()  # every init() binds anew
    spec.validate()
    flux = _get(spec, 'flux')
    if discr_type is not None and discr_type not in FLUX:
        raise ValueError(
            f"init(discr_type={discr_type!r}) must be one of {tuple(FLUX)}"
        )
    if discr_type is not None and flux not in (None, discr_type):
        raise ValueError(
            f"init(discr_type={discr_type!r}) conflicts with "
            f"discretization.flux = {spec.flux}"
        )
    name = flux or discr_type or NATIVE['flux']
    src = 'spec' if spec.flux else 'init(discr_type=)' if discr_type else 'default'
    bound['eff'] = {'flux': (name, src)}
    _freeze(bound, ['flux'], 'physics.init_physics()')
    bind_physics(model)
    return name


def bind_physics(model):
    """S1, and ModelEvaluatorFactory before physics.set_operators() in a worker: the
    absent-phase density of the spec on the physics, whose set_operators() installs it."""
    if not hasattr(model.physics, ABSENT[0]):  # check() reports a request
        return
    bound = model._discretization_bound
    err = _bind(bound, model.discretization, model.physics, [ABSENT])
    _freeze(bound, [ABSENT[1]], 'physics.set_operators()')
    _raise(model, type(model.physics).__name__, err)


def physics_key(model):
    """Plain data of the absent-phase density on the physics: ModelEvaluatorFactory checks
    that a worker rebuilds the model of the main process."""
    value = getattr(model.physics, ABSENT[0], None)
    return None if value is None else repr(value.to_dict())


def setup(model):
    """S2, DartsModel.init after init_physics and before prepare_weno() and
    init_wells(), which consume the setup fields: bind, validate what the engine will
    use, check support, freeze the setup fields."""
    model.discretization.validate()
    err = _bind_flow(model, write_setup=True)
    eff = _validated(model, err)
    _warn_legacy(model)
    unsup, density = check(model, eff), eff.terms.absent_phase_density
    physics = model.physics
    ops = [*getattr(physics, 'reservoir_operators', {}).values()]
    ops.append(getattr(physics, 'well_operators', None))
    if density is not None and any(getattr(o, ABSENT[0], None) != density for o in ops):
        unsup.append(
            f"terms.absent_phase_density: {type(physics).__name__}.set_operators() "
            "does not end with the operators PhysicsBase.set_operators() installs"
        )
    _raise(model, type(model.physics.engine).__name__, err, unsup)
    if eff.terms.potential_energy_gravity and not model.physics.thermal:
        warnings.warn(
            "discretization.terms.potential_energy_gravity has no effect "
            "without an energy equation",
            UserWarning,
            stacklevel=_user_stacklevel(),
        )


def sync(model, at_init=False):
    """S3 (reset(), before every engine.init: at_init) and R (DartsModel.run(),
    update_discretization()): write live edits; a setup field must still hold what its
    consumer used; recheck support."""
    bound, spec = model._discretization_bound, model.discretization
    spec.validate()
    err = _bind_flow(model, write_setup=False)
    for p in ('flux', 'contact.solver'):  # no storage attribute to read back
        if p in bound['frozen']:
            err += _late(bound, p, [(_get(spec, p), 'discretization.' + p)])
    if bound.get('mechanics'):
        pairs = spec.mechanics.pairs()
        err += _bind(bound, spec, _mech_target(model), pairs, False, MECH_HINT)
    eff = _validated(model, err)
    engine, mesh = model.physics.engine, model.reservoir.mesh
    unsup, fam, multi = check(model, eff), family(engine), len(mesh.stencil) > 0
    # reverse_and_sort_mpfa fills mesh.stencil
    if fam in FLOW and multi != fam.startswith('mpfa'):
        unsup.append(
            f"{type(engine).__name__} cannot assemble the "
            f"{'multi' if multi else 'two'}-point connection list the "
            "reservoir built; make discretization.flux match the reservoir"
        )
    if at_init:
        bound['engine_init'] = True
    _warn_legacy(model)
    _raise(model, type(engine).__name__, err, unsup)


# ------------------------------------------------------------------------ mechanics
def _mech_target(model):
    pm = model.discretization.mechanics.NAME == 'pm_discretizer'
    return getattr(model.reservoir, 'pm' if pm else 'discr', None)


def bind_construct(model):
    """M1, THMCModel.__init__ after set_input_data(): UnstructReservoirMech receives
    only idata, so the spec rides on it until bind_mechanics()."""
    model.discretization.validate()
    if getattr(model, 'idata', None) is not None:
        model.idata._discretization = model.discretization


def apply_mechanics(spec, target, name):
    """M2, UnstructReservoirMech, right before ``target`` (reservoir.discr or
    reservoir.pm of discretizer ``name``) computes its stencils: write the explicit
    options of ``spec.mechanics`` (``spec``: a DiscretizationSpec or None)."""
    m = getattr(spec, 'mechanics', None)
    if m is None or m.NAME != name:
        return
    m.validate()  # edits made after M1 reach C++ only validated
    thermal = type(target).__name__.startswith('thermo')
    if thermal and getattr(m, 'gradients_extended_stencil', False):
        raise Unsupported(
            "discretization.mechanics.gradients_extended_stencil omits "
            "the thermal-expansion term of the traction condition that "
            "reconstructs displacement gradients: poroelasticity only"
        )
    err = _bind({}, spec, target, m.pairs())
    if err:
        raise ValueError(f"{type(target).__name__}:\n  - " + '\n  - '.join(err))


def bind_mechanics(model):
    """M3, THMCModel.__init__ after set_reservoir(): the discretizer names agree, the
    stencils used the spec's options, and the options are frozen from here on."""
    idata = getattr(model, 'idata', None)
    if idata is not None:
        vars(idata).pop('_discretization', None)
    bound, spec = model._discretization_bound, model.discretization
    res = model.reservoir
    m = spec.mechanics
    if m is None:  # a THMCModel subclass that names no discretizer
        return
    m.validate()
    used = {
        getattr(model.physics, 'discretizer_name', m.NAME),
        getattr(res, 'discretizer_name', m.NAME),
    }
    if used != {m.NAME}:
        raise ValueError(
            f"discretization.mechanics = {m.NAME!r}, but the physics and "
            f"the reservoir use {sorted(used, key=str)}"
        )
    target = _mech_target(model)
    if target is None:
        err = [
            f"discretization.{p} is set, but {type(res).__name__} has no "
            "discretizer object"
            for _, p, _, _ in m.pairs()
            if _get(spec, p) is not None
        ]
        return _raise(model, type(res).__name__, err)
    _raise(
        model,
        type(target).__name__,
        _bind(bound, spec, target, m.pairs(), False, MECH_HINT),
    )
    _freeze(bound, [p for _, p, _, _ in m.pairs()], "the reservoir's stencils")
    bound['mechanics'] = True


def contact_solver(model):
    """engine.contact_solver for THMCModel.reinit(): the spec's, or RETURN_MAPPING."""
    from darts.engines import contact_solver as cs

    model.discretization.contact.validate()
    solver = model.discretization.contact.solver or NATIVE['contact.solver']
    return getattr(cs, solver.upper())


def bind_contacts(model):
    """C2, THMCModel.reinit() after setup_contact_friction(): the solver the engine
    uses and what the contacts hold, against what that solver implements. Writes
    nothing to the engine or the contacts."""
    from darts.engines import friction, normal_condition

    spec, engine = model.discretization, model.physics.engine
    want, have = spec.contact.solver, engine.contact_solver.name.lower()
    err = []
    if want not in (None, have):
        err.append(
            f"discretization.contact.solver = {want!r} conflicts with "
            f"engine.contact_solver = {have!r} set by setup_contact_friction()"
        )
    ffpi, unsup = have == 'flux_from_previous_iteration', []
    for i, c in enumerate(engine.contacts):
        rules = (
            (
                c.friction_model == friction.CNS,
                "friction CNS is declared but not implemented (mu stays 0)",
            ),
            (
                ffpi and c.normal_condition != normal_condition.PENALIZED,
                "flux_from_previous_iteration always penalizes the gap: use PENALIZED",
            ),
            (
                ffpi and c.friction_model == friction.RSF,
                "flux_from_previous_iteration skips RSF (mu = 0): use RSF_STAB",
            ),
            (
                ffpi and bool(np.any(np.asarray(c.eta) != 0)),
                "flux_from_previous_iteration ignores radiation damping: set eta = 0",
            ),
        )
        unsup += [f"contact {i}: {msg}" for bad, msg in rules if bad]
    _raise(model, type(engine).__name__, err, unsup)
    native = have == NATIVE['contact.solver']
    src = 'spec' if want else 'default' if native else 'setup_contact_friction()'
    bound = model._discretization_bound
    bound.setdefault('eff', {})['contact.solver'] = (have, src)
    _freeze(bound, ['contact.solver'], 'THMCModel.reinit()')


# ------------------------------------------------------------------- support checks
#: engine families that implement each request; tests pin it to a golden copy
SUPPORT = {
    'flux': FLOW,
    'transport=weno2': FLOW,
    'upwinding=ihu': ('tpfa_cpu', 'tpfa_gpu'),
    'terms.permporo': ('tpfa_cpu', 'tpfa_gpu'),
    'terms.phase_existence_tolerance': FLOW,
    'terms.phase_existence_ramp': ('tpfa_cpu', 'tpfa_gpu'),
    'terms.fickian_energy_transport=True': ('tpfa_cpu', 'tpfa_gpu'),  # thermal only
    'terms.fickian_energy_transport=False': (
        'tpfa_cpu',
        'mpfa_cpu',
        'mpfa_gpu',
        'elastic',
    ),
    'terms.potential_energy_gravity': ('tpfa_cpu', 'tpfa_gpu'),  # thermal only
    'terms.gravity_face_density=saturation': ('tpfa_cpu', 'tpfa_gpu'),
    'terms.absent_phase_density': FLOW,
    'kinetics and sources (KIN_OP)': ('tpfa_cpu', 'tpfa_gpu'),
    'molecular diffusion': FLOW,
    'velocity reconstruction and dispersion': ('tpfa_cpu', 'tpfa_gpu'),
    'DFM wells': ('tpfa_cpu',),
    'mechanics': ('elastic', 'pm'),
    'contact.solver': ('pm',),
}


def _requested(model, eff):
    """SUPPORT key -> whether the model asks for it: an explicit spec value, a direct
    write, or what the physics or the engine state asks for."""
    from darts.physics.properties.basic import ConstFunc

    spec, physics = model.discretization, model.physics
    values, thermal = model._discretization_bound.get('eff', {}), physics.thermal
    t = eff.terms

    def given(p):  # set in the spec or written directly, not native
        return values[p][1] != 'default' if p in values else _get(spec, p) is not None

    pcs = list(getattr(physics, 'property_containers', {}).values())
    diffusion = [ev for pc in pcs for ev in getattr(pc, 'diffusion_ev', {}).values()]
    mesh = getattr(model.reservoir, 'mesh', None)
    velocities = mesh is not None and len(mesh.velocity_appr) > 0
    dispersion = len(physics.engine.dispersivity) > 0 or velocities
    fickian = f'terms.fickian_energy_transport={bool(t.fickian_energy_transport)}'
    return {
        'flux': given('flux'),
        'transport=weno2': getattr(eff.transport, 'NAME', None) == 'weno2',
        'upwinding=ihu': getattr(eff.upwinding, 'NAME', None) == 'ihu',
        'terms.permporo': bool(t.permporo),
        'terms.phase_existence_tolerance': given('terms.phase_existence_tolerance'),
        'terms.phase_existence_ramp': bool(t.phase_existence_ramp),
        fickian: thermal and given('terms.fickian_energy_transport'),
        'terms.potential_energy_gravity': thermal and bool(t.potential_energy_gravity),
        'terms.gravity_face_density=saturation': t.gravity_face_density == 'saturation',
        'terms.absent_phase_density': t.absent_phase_density is not None,
        'kinetics and sources (KIN_OP)': any(
            getattr(pc, 'kinetic_rate_ev', None)
            or getattr(pc, 'energy_source_ev', None)
            for pc in pcs
        ),
        'molecular diffusion': any(
            not isinstance(ev, ConstFunc) or np.any(ev.value) for ev in diffusion
        ),
        'velocity reconstruction and dispersion': dispersion,
        'DFM wells': getattr(model, 'has_dfm_well', False),
        'mechanics': spec.mechanics is not None,
        'contact.solver': spec.contact.solver is not None,
    }


def check(model, eff):
    """Requests of SUPPORT that the engine does not implement, and the cross rules."""
    spec, res, engine = model.discretization, model.reservoir, model.physics.engine
    fam, name = family(engine), type(engine).__name__
    err = []
    for key, on in _requested(model, eff).items():
        if on and fam not in SUPPORT[key]:
            what = key if ' ' in key else 'discretization.' + key
            by = ', '.join(SUPPORT[key]) or 'no engine yet'
            err.append(f"{what}: not implemented by {name} (implemented by: {by})")
    g, g_engines = (
        eff.terms.potential_energy_gravity,
        SUPPORT['terms.potential_energy_gravity'],
    )
    if g and fam in g_engines and not hasattr(res, G_PAIR[0]):
        err.append(
            "discretization.terms.potential_energy_gravity: "
            f"{type(res).__name__} has no potential-energy term"
        )
    if spec.contact.solver is not None and not getattr(res, 'contacts', None):
        err.append("discretization.contact.solver: the reservoir has no fault contacts")
    return err + _cross_rules(model, eff, fam)


def _cross_rules(model, eff, fam):
    """Combinations that the engines refuse at the first assembly, or that do nothing."""
    t, physics, engine = eff.terms, model.physics, model.physics.engine
    ihu = getattr(eff.upwinding, 'NAME', None) == 'ihu'
    adjoint = bool(getattr(engine, 'opt_history_matching', False))
    mesh = getattr(model.reservoir, 'mesh', None)
    velocities = mesh is not None and len(mesh.velocity_appr) > 0
    face = getattr(t.absent_phase_density, 'face', None)
    pe = getattr(physics, 'thermal', False) and bool(t.potential_energy_gravity)
    rules = (
        (ihu and getattr(physics, 'nph', 2) != 2, 'upwinding = IHU(): two phases only'),
        (
            ihu and getattr(model, 'has_dfm_well', False),
            'upwinding = IHU(): no DFM wells',
        ),
        (ihu and adjoint, 'upwinding = IHU(): no adjoints'),
        (
            ihu and getattr(eff.transport, 'NAME', None) == 'weno2',
            'upwinding = IHU() with transport = WENO2(): IHU replaces the flux of the '
            'faces inside a property region, so WENO2 would act on the others only',
        ),
        (
            ihu and fam == 'tpfa_gpu' and velocities,
            'upwinding = IHU(): no velocity reconstruction on the GPU',
        ),
        (
            adjoint and t.gravity_face_density == 'saturation',
            "terms.gravity_face_density = 'saturation': no adjoints",
        ),
        (
            adjoint and bool(t.phase_existence_ramp),
            'terms.phase_existence_ramp: no adjoints',
        ),
        (
            face is not None and t.gravity_face_density != 'saturation',
            f"terms.absent_phase_density.face = {face!r} writes the weights of "
            "terms.gravity_face_density = 'saturation'",
        ),
        (
            face is not None and (getattr(model, 'has_dfm_well', False) or pe),
            f"terms.absent_phase_density.face = {face!r} replaces the saturations in "
            "SAT_OP, which DFM wells and terms.potential_energy_gravity read",
        ),
    )
    return [msg for bad, msg in rules if bad]


def _flat(d, path=''):
    for k, v in d.items():
        p = path if k == 'name' else f'{path}.{k}'.lstrip('.')
        yield from _flat(v, p) if isinstance(v, dict) else [(p, v)]


def describe(model):
    """(path, value) pairs for print_config(): the values the engine uses; one the
    spec does not set is followed by its source ('default', or the attribute that
    holds a direct write)."""
    rows = {p: v for p, v in _flat(model.discretization.to_dict()) if v is not None}
    for p, (v, src) in model._discretization_bound.get('eff', {}).items():
        rows[p] = v if src == 'spec' else f'{v} ({src})'
    return sorted(rows.items())


def support_table() -> str:
    """SUPPORT as a Markdown table, request x engine family, for the documentation."""
    fams = FLOW + ('elastic', 'pm')
    rows = [('request', *fams), ('---',) * (len(fams) + 1)]
    rows += [
        (f'`{k}`', *('yes' if f in v else '' for f in fams)) for k, v in SUPPORT.items()
    ]
    return '\n'.join('| ' + ' | '.join(r) + ' |' for r in rows)
