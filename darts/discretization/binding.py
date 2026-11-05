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

from darts.discretization.specs import FLOW_TIME, FLUX, LIMITER, NATIVE, TRANSPORT
from darts.discretization.specs import UnsupportedApproximationError as Unsupported

#: engine class-name prefix -> family; an engine matching none is 'other', which
#: rejects every request
FAMILIES = (
    ('engine_super_mp_cpu', 'mpfa_cpu'),
    ('engine_super_cpu', 'tpfa_cpu'),
    ('engine_super_gpu', 'tpfa_gpu'),
    ('engine_super_elastic', 'elastic'),
    ('engine_pm', 'pm'),
)
FLOW = ('tpfa_cpu', 'tpfa_gpu', 'mpfa_cpu')
CHOICES = {
    'flux': FLUX,
    'transport': TRANSPORT,
    'time.flow': FLOW_TIME,
    'limiter': LIMITER,
}
G_PAIR = ('grav_acceleration_for_spe', 'terms.potential_energy_gravity', float, float)
FICK = ('is_fickian_energy_transport_on', 'terms.fickian_energy_transport', bool, bool)
TIME = (
    'use_bdf2',
    'time.flow',
    lambda v: v == 'bdf2',
    lambda b: 'bdf2' if b else 'backward_euler',
)
RATIO = ('bdf2_max_step_ratio', 'time.flow.max_step_ratio', float, float)
LIMIT = ('mood', 'limiter', lambda v: v == 'mood', lambda b: 'mood' if b else 'none')
MOOD_PAIRS = [
    ('mood_tolerance', 'limiter.tolerance', float, float),
    ('mood_max_passes', 'limiter.max_passes', int, int),
]
FLOW_SITE = 'init() (prepare_weno, init_wells)'
FLOW_HINT = '; init_wells() used the stored value (the model skips DartsModel.init())'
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


def _name(choice):
    return getattr(choice, 'NAME', 'none')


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
    """The consumer at ``site`` used these fields: from now on a change raises."""
    for p in paths:
        if p in bound.get('eff', {}):
            bound.setdefault('frozen', {}).setdefault(p, (bound['eff'][p][0], site))


def _params_pairs(weno: bool):
    """Setup and live pairs of model.params; WENO2 parameters only under WENO2."""
    from darts.engines import sim_params

    def scheme(v):
        return getattr(sim_params, v)

    setup = [('transport_scheme', 'transport', scheme, lambda c: c.name)]
    live = [
        ('enable_permporo', 'terms.permporo', bool, bool),
        ('phase_existence_tolerance', 'terms.phase_existence_tolerance', float, float),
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
    """sim_params, the potential-energy g of the reservoir and the engine's Fickian
    flag. A setup field is bound once: at S2, or at the first S3 on other paths."""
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
        bdf2 = _get(spec, 'time.flow') == 'bdf2'
        if not bdf2 or family(engine) in SUPPORT['time.flow=bdf2']:  # else check()
            err += _bind(bound, spec, engine, [TIME], not bound.get('engine_init'))
            err += _bind(bound, spec, engine, [RATIO]) if bdf2 else []
        mood = _get(spec, 'limiter') == 'mood'
        if not mood or family(engine) in SUPPORT['limiter=mood']:  # else check()
            err += _bind(bound, spec, engine, [LIMIT], not bound.get('engine_init'))
            # also when the engine runs it without a request: its parameters are reported
            active = mood or bool(getattr(engine, 'mood', False))
            err += _bind(bound, spec, engine, MOOD_PAIRS) if active else []
    paths = [p for _, p, _, _ in setup] + ['terms.potential_energy_gravity']
    _freeze(bound, paths, FLOW_SITE)
    return err


def effective(model):
    """The spec as the engine uses it: every None field replaced by the bound value."""
    eff, bound = copy.deepcopy(model.discretization), model._discretization_bound
    values = bound.get('eff', {})
    for path in sorted(values, key=lambda p: p.count('.')):  # a choice first
        head, _, name = path.rpartition('.')
        parent = _obj(eff, head) if head else eff
        if path in CHOICES and getattr(parent, name) is None:
            setattr(parent, name, CHOICES[path][values[path][0]]())
        elif path not in CHOICES and hasattr(parent, name):
            setattr(parent, name, values[path][0])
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
    weno = (_get(spec, 'transport') or model.params.transport_scheme.name) == 'weno2'
    gpu = []
    if platform != 'cpu' and name == 'mpfa':
        gpu.append(
            "discretization.flux = MPFA(): engine_super_mp_cpu has no GPU version"
        )
    if platform != 'cpu' and weno:
        gpu.append("discretization.transport = WENO2(): the GPU engine has only SPU")
    _raise(model, f"platform={platform!r}", [], gpu)
    return name


def setup(model):
    """S2, DartsModel.init after init_physics and before prepare_weno() and
    init_wells(), which consume the setup fields: bind, validate what the engine will
    use, check support, freeze the setup fields."""
    model.discretization.validate()
    err = _bind_flow(model, write_setup=True)
    eff = _validated(model, err)
    _warn_legacy(model)
    _raise(model, type(model.physics.engine).__name__, err, check(model, eff))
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
    if fam in FLOW and multi != (fam == 'mpfa_cpu'):  # reverse_and_sort_mpfa fills it
        unsup.append(
            f"{type(engine).__name__} cannot assemble the "
            f"{'multi' if multi else 'two'}-point connection list the "
            "reservoir built; make discretization.flux match the reservoir"
        )
    if at_init:
        _freeze(bound, ['time.flow'], 'engine.init()')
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
    'transport=weno2': ('tpfa_cpu', 'mpfa_cpu'),
    'terms.permporo': ('tpfa_cpu', 'tpfa_gpu'),
    'terms.phase_existence_tolerance': FLOW,
    'terms.fickian_energy_transport=True': ('tpfa_cpu', 'tpfa_gpu'),  # thermal only
    'terms.fickian_energy_transport=False': ('tpfa_cpu', 'mpfa_cpu', 'elastic'),
    'terms.potential_energy_gravity': ('tpfa_cpu', 'tpfa_gpu'),  # thermal only
    'kinetics and sources (KIN_OP)': ('tpfa_cpu', 'tpfa_gpu'),
    'molecular diffusion': FLOW,
    'velocity reconstruction and dispersion': ('tpfa_cpu', 'tpfa_gpu'),
    'DFM wells': ('tpfa_cpu',),
    'mechanics': ('elastic', 'pm'),
    'contact.solver': ('pm',),
    'time.flow=bdf2': ('tpfa_cpu', 'mpfa_cpu'),
    'limiter=mood': ('mpfa_cpu',),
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
        'terms.permporo': bool(t.permporo),
        'terms.phase_existence_tolerance': given('terms.phase_existence_tolerance'),
        fickian: thermal and given('terms.fickian_energy_transport'),
        'terms.potential_energy_gravity': thermal and bool(t.potential_energy_gravity),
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
        f'time.flow={eff.time.flow.NAME}': eff.time.flow.NAME != 'backward_euler',
        f'limiter={_name(eff.limiter)}': _name(eff.limiter) != 'none',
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
    if eff.time.flow.NAME == 'bdf2' and fam in SUPPORT['time.flow=bdf2']:
        from darts.models.darts_model import DartsModel

        base = DartsModel.apply_rhs_flux
        own_rhs = getattr(type(model), 'apply_rhs_flux', base) is not base
        for bad, why in (
            (getattr(engine, 'opt_history_matching', False), 'the adjoint is one-step'),
            (
                getattr(model, 'has_dfm_well', False),
                'DFM wells take dt as the step length of the pipe momentum',
            ),
            (
                own_rhs and not getattr(model, 'rhs_flux_dt_is_multiplier', False),
                f"{type(model).__name__}.apply_rhs_flux() multiplies by the step "
                "length: multiply by engine.flux_dt and set "
                "rhs_flux_dt_is_multiplier = True",
            ),
        ):
            if bad:
                err.append(f"discretization.time.flow = BDF2(): {why}")
    return err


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
