"""Discretization and approximation choices of a model: ``model.discretization``.

One validated dataclass per approximation, in the style of the solver specs: a choice
is an instance of its class (``transport = WENO2(face_bound=4.0)``, identified by
``NAME``); a term switch is a field of :class:`TermsSpec`. ``None`` keeps what is
stored: the native value (:data:`NATIVE`) or a value written directly into sim_params,
the reservoir, the engine, the physics or a discretizer object.
:mod:`darts.discretization.binding` writes the fields there at fixed points and checks
them against the engine.

The dataclasses are slotted, so a misspelt attribute raises. They deepcopy and pickle
(protocol 2 and later; not an AbsentPhaseDensity with a tie_line_flash); persist them
with ``to_dict()``, since a pickle does not survive fields added later. Call base methods
explicitly (``Base.validate(self)``): zero-argument ``super()`` fails in slotted
dataclasses before Python 3.14.
"""

import dataclasses
import math
from dataclasses import dataclass, field, fields
from typing import Any, ClassVar

#: native value that each None field keeps; tests pin it to fresh sim_params(),
#: pm_discretizer(), poro/thermoporo_mech_discretizer(), engine, physics and reservoir objects
NATIVE = {
    'flux': 'tpfa',
    'transport': 'spu',
    'transport.epsilon': 1e-12,
    'transport.power': 2,
    'transport.bound_fallback': True,
    'transport.face_bound': 2.0,
    'transport.condition_limit': 1e8,
    'transport.max_candidates': 16,
    'upwinding': 'ppu',
    'upwinding.smoothing': 2.0,
    'upwinding.reference_density': 1000.0,
    'terms.permporo': False,
    'terms.phase_existence_tolerance': 1e-6,
    'terms.phase_existence_ramp': 0.0,
    'terms.fickian_energy_transport': True,
    'terms.potential_energy_gravity': 0.0,
    'terms.gravity_face_density': 'mean',
    'terms.absent_phase_density': None,
    'mechanics.neumann_boundaries_grad_reconstruction': True,
    'mechanics.gradients_extended_stencil': False,
    'mechanics.scheme': 'default',
    'mechanics.min_alpha_stabilization': 1e-2,
    'contact.solver': 'return_mapping',
}


class UnsupportedApproximationError(NotImplementedError, ValueError):
    """The engine, reservoir or physics does not implement a requested approximation.
    Also a ValueError: callers that catch ValueError from DartsModel.init() see it."""


def _check(path, value, ok, need, required=False):
    """ValueError naming the field unless ok(value) holds, or value is None and not
    required; NaN, inf and wrong types fail the test."""
    try:
        good = (value is None and not required) or bool(ok(value))
    except (TypeError, ValueError, OverflowError):
        good = False
    if not good:
        raise ValueError(f"discretization.{path} must be {need}, got {value!r}")


def _flag(path, value):
    _check(path, value, lambda v: isinstance(v, bool), 'True or False')


def _choice(path, value, allowed):
    _check(path, value, lambda v: v in allowed, f'one of {allowed}')


def _positive(v):
    return 0 < v < math.inf


def _nonnegative(v):
    return 0 <= v < math.inf


class _Spec:
    __slots__ = ()

    def __post_init__(self):
        self.validate()

    def validate(self):
        pass

    def to_dict(self) -> dict:
        """Plain dict of the request as set; an approximation carries its ``name``.
        What the engine runs, direct writes included, is
        ``binding.effective(model).to_dict()``: the cache key and the input trace."""
        dump = getattr(self, 'model_dump', None)  # Pydantic-forward-compatible
        if callable(dump):
            return dump()
        d = {}
        for f in fields(self):
            v = getattr(self, f.name)
            d[f.name] = v.to_dict() if isinstance(v, _Spec) else v
        return {'name': self.NAME, **d} if hasattr(self, 'NAME') else d


# ---------------------------------------------------------------------- flow flux
@dataclass(slots=True)
class TPFA(_Spec):
    """Two-point flux of the package reservoirs (engine_super_cpu and _gpu)."""

    NAME: ClassVar[str] = 'tpfa'


@dataclass(slots=True)
class MPFA(_Spec):
    """Multi-point flux of the C++ discretizer (engine_super_mp_cpu and _gpu). It selects the
    engine; a model reservoir builds the connection list (conn_mesh.init_mpfa)."""

    NAME: ClassVar[str] = 'mpfa'


# ----------------------------------------------------------- advective face value
@dataclass(slots=True)
class SPU(_Spec):
    """Single-point upstream weighting (every flow engine)."""

    NAME: ClassVar[str] = 'spu'


@dataclass(slots=True)
class WENO2(_Spec):
    """WENO2 face reconstruction (engine_super_cpu, engine_super_mp_cpu and their _gpu
    versions); wells, DFM and fracture connections stay SPU, and the GPU engines refuse
    DFM connections. DartsModel.init() builds the geometry with condition_limit and
    max_candidates; the others are read at every assembly.

    :ivar epsilon: regularization of the nonlinear weights (native 1e-12)
    :ivar power: exponent of the nonlinear weights (native 2)
    :ivar bound_fallback: SPU value where a face value is invalid (native True)
    :ivar face_bound: abs(q_face) <= face_bound*abs(q_cell); 0: no bound (native 2.0)
    :ivar condition_limit: largest candidate condition number; inf: none (native 1e8)
    :ivar max_candidates: candidates kept per cell, at most 64 (native 16)
    """

    NAME: ClassVar[str] = 'weno2'
    MAX_CANDIDATES: ClassVar[int] = 64  # fixed per-cell array size in the engine

    epsilon: float | None = None
    power: int | None = None
    bound_fallback: bool | None = None
    face_bound: float | None = None
    condition_limit: float | None = None
    max_candidates: int | None = None

    def validate(self):
        m = self.MAX_CANDIDATES
        _check('transport.epsilon', self.epsilon, _positive, 'finite and > 0')
        _check(
            'transport.power',
            self.power,
            lambda v: _positive(v) and int(v) == v,
            'an integer >= 1',
        )
        _flag('transport.bound_fallback', self.bound_fallback)
        _check(
            'transport.face_bound',
            self.face_bound,
            _nonnegative,
            'finite and >= 0 (0: no bound)',
        )
        _check(
            'transport.condition_limit',
            self.condition_limit,
            lambda v: v > 1,
            '> 1 (inf: no limit)',
        )
        _check(
            'transport.max_candidates',
            self.max_candidates,
            lambda v: 1 <= v <= m and int(v) == v,
            f'an integer in [1, {m}]',
        )


# ----------------------------------------------------------- upwinding of the phase fluxes
@dataclass(slots=True)
class PPU(_Spec):
    """Phase-potential upwinding: each phase flux takes its mobility from the cell upstream
    of its own potential (every flow engine)."""

    NAME: ClassVar[str] = 'ppu'


@dataclass(slots=True)
class IHU(_Spec):
    """Implicit hybrid upwinding of two-phase flow, WA-HU TV of Bosma et al. (2022): the
    viscous, gravity and capillary parts of a phase flux take their own donor cells, and the
    mobility of the total flux is ``beta*lambda_i + (1 - beta)*lambda_j`` with
    ``beta = 1/2 + atan(smoothing*Phi/(|g_ij|*reference_density))/pi`` (engine_super_cpu
    and _gpu). It acts between reservoir cells of one property region; faces between regions
    and well connections keep PPU. Not with DFM wells, adjoints, WENO2 transport, or
    velocity reconstruction on the GPU.

    :ivar smoothing: larger is closer to upwinding, 0 the mean of the two cells (native 2.0)
    :ivar reference_density: [kg/m3] of the smoothing scale (native 1000.0)
    """

    NAME: ClassVar[str] = 'ihu'

    smoothing: float | None = None
    reference_density: float | None = None

    def validate(self):
        _check('upwinding.smoothing', self.smoothing, _nonnegative, 'finite and >= 0')
        _check(
            'upwinding.reference_density',
            self.reference_density,
            _positive,
            'finite and > 0',
        )


# ------------------------------------------------------ density of an absent phase
@dataclass(slots=True)
class AbsentPhaseDensity(_Spec):
    """Density of an absent phase in the gravity term: the gravity operator GRAV_OP of a
    phase absent from a state holds the density of the phase that would form there, the
    incipient phase, instead of 0. PhysicsBase.set_operators() installs the operators of
    darts.physics.base.absent_phase_density (P or PT physics, cache=False).

    Rules for an absent gas in a state with brine only; an absent brine, and every absent
    phase of the well operators, take the 'injected' tie-line:

    - 'injected': the tie-line of the property-container flash of ``incipient_z`` at the
      pressure and temperature of the state (for a binary, the one tie-line there);
    - 'binary': the gas of the carrier-water binary, the other components absent;
    - 'nfp': the gas of the negative flash through the composition of the state.

    'binary' and 'nfp' fall back to 'injected' where they find no tie-line. The face options
    write the saturation operator SAT_OP for terms.gravity_face_density = 'saturation':
    'present' 1 or 0 for a present or absent phase, 'signed' (rule 'nfp') the signed
    saturation of the negative flash for the absent phase of a single-phase state. SAT_OP
    also enters the potential energy and DFM well connections, which refuse the faces, and
    mechanics, which takes no absent-phase density.

    Set it in the model's constructor (or set_physics()): the parallel evaluators rebuild
    the model from its constructor arguments. A deep copy shares ``tie_line_flash``, which
    neither copies nor pickles.

    :ivar incipient_z: the nc - 1 state compositions of the 'injected' flash;
        :meth:`injected_z` builds half water and half dry injected gas
    :ivar rule: 'injected', 'binary' or 'nfp'
    :ivar face: None, 'present' or 'signed'
    :ivar tie_line_flash: darts.physics.properties.tie_line_flash.TieLineFlash of the
        components of the physics, for the rules 'binary' and 'nfp'
    :ivar gas: name of the gas phase, for the rules 'binary' and 'nfp'
    :ivar brine: name of the brine phase, for the rules 'binary' and 'nfp'
    """

    RULES: ClassVar[tuple] = ('injected', 'binary', 'nfp')
    FACES: ClassVar[tuple] = (None, 'present', 'signed')

    incipient_z: tuple
    rule: str = 'injected'
    face: str | None = None
    tie_line_flash: Any = None
    gas: str = 'V'
    brine: str = 'Aq'

    def __post_init__(self):
        if isinstance(self.incipient_z, list | tuple):
            self.incipient_z = tuple(self.incipient_z)
        _Spec.__post_init__(self)

    def validate(self):
        p = 'terms.absent_phase_density'
        _check(
            p + '.incipient_z',
            self.incipient_z,
            lambda z: isinstance(z, tuple) and all(0 <= float(v) <= 1 for v in z),
            'a tuple of compositions in [0, 1]',
            required=True,
        )
        _check(
            p + '.rule',
            self.rule,
            lambda v: v in self.RULES,
            f'one of {self.RULES}',
            True,
        )
        _choice(p + '.face', self.face, self.FACES)
        _check(
            p + '.face',
            self.face,
            lambda v: v != 'signed' or self.rule == 'nfp',
            "'signed' with rule 'nfp' only",
        )
        _check(
            p + '.tie_line_flash',
            self.tie_line_flash,
            lambda t: t is not None or self.rule == 'injected',
            f"set for rule {self.rule!r}",
            required=self.rule != 'injected',
        )

    def __deepcopy__(self, memo):
        return dataclasses.replace(self)

    def to_dict(self) -> dict:
        d = {f.name: getattr(self, f.name) for f in fields(self)}
        t = self.tie_line_flash
        if t is not None:  # plain data: the cache key and the input trace
            d['tie_line_flash'] = (
                f"{type(t).__name__}{tuple(getattr(t, 'components', ()))}"
            )
        return d

    @staticmethod
    def injected_z(components, dry_gas, water='H2O'):
        """``incipient_z`` of half water and half dry injected gas.

        :param components: component names in the order of the physics
        :param dry_gas: {component: mole fraction} of the dry injected gas
        :returns: the first nc - 1 entries of z*, z*_water = 0.5 and z*_c = 0.5 dry_gas[c]
        """
        if water not in components or not set(dry_gas) <= set(components):
            raise ValueError(
                f'dry_gas {list(dry_gas)}, water {water!r}: not in {list(components)}'
            )
        return tuple(
            0.5 if c == water else 0.5 * dry_gas.get(c, 0.0) for c in components[:-1]
        )


# --------------------------------------------------------------------- term switches
@dataclass(slots=True)
class TermsSpec(_Spec):
    """Switches and face rules of single flux and accumulation terms: bools, scalars
    (0 = off), names, or the density of an absent phase.

    :ivar permporo: MULT_OP transmissibility multiplier (native False)
    :ivar phase_existence_tolerance: diffusion and conduction need
        UPSAT_i * UPSAT_j > tolerance (native 1e-6)
    :ivar phase_existence_ramp: diffusion and conduction of a phase fade out with a C1
        smoothstep below ramp * phase_existence_tolerance instead of stopping at the
        tolerance; 0 = the step (native 0.0)
    :ivar fickian_energy_transport: enthalpy carried by diffusion and dispersion,
        thermal physics (native True)
    :ivar potential_energy_gravity: g [m/s2] of the potential-energy term, thermal
        physics; 0 = off (native 0.0)
    :ivar gravity_face_density: density of a phase in the gravity term of a face: 'mean'
        of the two cells, or 'saturation', weighted with max(SAT_OP, 0) + 1e-10 (Bosma et
        al. 2022, Eq. 14) (native 'mean')
    :ivar absent_phase_density: :class:`AbsentPhaseDensity`; None: 0 (native None)
    """

    DENSITIES: ClassVar[tuple] = ('mean', 'saturation')

    permporo: bool | None = None
    phase_existence_tolerance: float | None = None
    phase_existence_ramp: float | None = None
    fickian_energy_transport: bool | None = None
    potential_energy_gravity: float | None = None
    gravity_face_density: str | None = None
    absent_phase_density: AbsentPhaseDensity | None = None

    def validate(self):
        _flag('terms.permporo', self.permporo)
        for name in ('phase_existence_tolerance', 'phase_existence_ramp'):
            _check(
                'terms.' + name, getattr(self, name), _nonnegative, 'finite and >= 0'
            )
        _flag('terms.fickian_energy_transport', self.fickian_energy_transport)
        _check(
            'terms.potential_energy_gravity',
            self.potential_energy_gravity,
            math.isfinite,
            'finite',
        )
        _choice('terms.gravity_face_density', self.gravity_face_density, self.DENSITIES)
        _kind(
            'terms.absent_phase_density',
            self.absent_phase_density,
            {'AbsentPhaseDensity': AbsentPhaseDensity},
        )


# ------------------------------------------------------------------------- mechanics
@dataclass(slots=True)
class _MechanicsDiscretizer(_Spec):
    neumann_boundaries_grad_reconstruction: bool | None = None

    def validate(self):
        _flag(
            'mechanics.neumann_boundaries_grad_reconstruction',
            self.neumann_boundaries_grad_reconstruction,
        )

    def pairs(self):
        """(attribute of reservoir.discr or .pm, spec path, to C++, from C++)"""
        name = 'neumann_boundaries_grad_reconstruction'
        return [(name, 'mechanics.' + name, bool, bool)]


@dataclass(slots=True)
class MechDiscretizer(_MechanicsDiscretizer):
    """C++ MPSA (MechDiscretizer) with engine_super_elastic_cpu: thermo-poroelastic,
    no faults.

    :ivar neumann_boundaries_grad_reconstruction: gradient reconstruction drops the
        rows of pure-traction boundary faces (native True)
    :ivar gradients_extended_stencil: extended gradient stencil; poroelasticity only,
        that branch has no thermal-expansion term (native False)
    """

    NAME: ClassVar[str] = 'mech_discretizer'
    gradients_extended_stencil: bool | None = None

    def validate(self):
        _MechanicsDiscretizer.validate(self)
        _flag('mechanics.gradients_extended_stencil', self.gradients_extended_stencil)

    def pairs(self):
        name = 'gradients_extended_stencil'
        own = [(name, 'mechanics.' + name, bool, bool)]
        return _MechanicsDiscretizer.pairs(self) + own


@dataclass(slots=True)
class PMDiscretizer(_MechanicsDiscretizer):
    """pm_discretizer with engine_pm_cpu: isothermal; faults, contacts, inertia.

    :ivar neumann_boundaries_grad_reconstruction: as in :class:`MechDiscretizer`
        (native True)
    :ivar scheme: pm_discretizer.scheme, one of SCHEMES (native 'default')
    :ivar min_alpha_stabilization: stabilization floor; 0: none (native 0.01)
    """

    NAME: ClassVar[str] = 'pm_discretizer'
    SCHEMES: ClassVar[tuple] = (
        'default',
        'apply_eigen_splitting',
        'apply_eigen_splitting_new',
        'average',
    )
    scheme: str | None = None
    min_alpha_stabilization: float | None = None

    def validate(self):
        _MechanicsDiscretizer.validate(self)
        _choice('mechanics.scheme', self.scheme, self.SCHEMES)
        _check(
            'mechanics.min_alpha_stabilization',
            self.min_alpha_stabilization,
            _nonnegative,
            'finite and >= 0',
        )

    def pairs(self):
        from darts.engines import scheme_type

        def to_cpp(v):
            return getattr(scheme_type, v)

        own = [
            ('scheme', 'mechanics.scheme', to_cpp, lambda c: c.name),
            (
                'min_alpha_stabilization',
                'mechanics.min_alpha_stabilization',
                float,
                float,
            ),
        ]
        return _MechanicsDiscretizer.pairs(self) + own


@dataclass(slots=True)
class ContactSpec(_Spec):
    """Fault contacts of engine_pm_cpu, one setting for all faults.

    :ivar solver: contact algorithm, one of SOLVERS, applied by THMCModel.reinit();
        None: return_mapping, or what setup_contact_friction() selects
    """

    SOLVERS: ClassVar[tuple] = (
        'return_mapping',
        'flux_from_previous_iteration',
    )
    solver: str | None = None

    def validate(self):
        _choice('contact.solver', self.solver, self.SOLVERS)


# ------------------------------------------------------------------ time integration
@dataclass(slots=True)
class BackwardEuler(_Spec):
    """Backward Euler of the mass and energy balances (every flow engine)."""

    NAME: ClassVar[str] = 'backward_euler'


class _Registry(dict):
    """name -> class; an unknown name raises ValueError listing the known ones."""

    def __missing__(self, name):
        raise ValueError(f"unknown name {name!r}, expected one of {tuple(self)}")


def _by_name(*classes):
    return _Registry((c.NAME, c) for c in classes)


FLUX, TRANSPORT, UPWINDING = (
    _by_name(TPFA, MPFA),
    _by_name(SPU, WENO2),
    _by_name(PPU, IHU),
)
MECHANICS = _by_name(MechDiscretizer, PMDiscretizer)
FLOW_TIME = _by_name(BackwardEuler)


def _kind(path, value, kinds, optional=True):
    if (value is not None or not optional) and type(value) not in kinds.values():
        names = ' | '.join(c.__name__ for c in kinds.values())
        names += ' | None' if optional else ''
        raise TypeError(f"discretization.{path} must be {names}, got {value!r}")
    if value is not None:
        value.validate()


@dataclass(slots=True)
class TimeSpec(_Spec):
    flow: BackwardEuler = field(default_factory=BackwardEuler)

    def validate(self):
        _kind('time.flow', self.flow, FLOW_TIME, optional=False)


@dataclass(slots=True)
class DiscretizationSpec(_Spec):
    """Discretization and approximation choices of one model (model.discretization)."""

    flux: TPFA | MPFA | None = None
    transport: SPU | WENO2 | None = None
    upwinding: PPU | IHU | None = None
    terms: TermsSpec = field(default_factory=TermsSpec)
    # THMCModel only; THMCModel.discretizer_name is its name
    mechanics: MechDiscretizer | PMDiscretizer | None = None
    contact: ContactSpec = field(default_factory=ContactSpec)
    time: TimeSpec = field(default_factory=TimeSpec)

    def validate(self):
        _kind('flux', self.flux, FLUX)
        _kind('transport', self.transport, TRANSPORT)
        _kind('upwinding', self.upwinding, UPWINDING)
        _kind('mechanics', self.mechanics, MECHANICS)
        containers = (
            ('terms', TermsSpec),
            ('contact', ContactSpec),
            ('time', TimeSpec),
        )
        for name, cls in containers:
            _kind(name, getattr(self, name), {cls.__name__: cls}, optional=False)
