"""Discretization and approximation choices of a model: ``model.discretization``.

One validated dataclass per approximation, in the style of the solver specs: a choice
is an instance of its class (``transport = WENO2(face_bound=4.0)``, identified by
``NAME``); a term switch is a field of :class:`TermsSpec`. ``None`` keeps what is
stored: the native value (:data:`NATIVE`) or a value written directly into sim_params,
the reservoir, the engine or a discretizer object. :mod:`darts.discretization.binding`
writes the fields there at fixed points and checks them against the engine.

The dataclasses are slotted, so a misspelt attribute raises. They deepcopy and pickle
(protocol 2 and later); persist them with ``to_dict()``, since a pickle does not survive
fields added later. Call base methods explicitly (``Base.validate(self)``):
zero-argument ``super()`` fails in slotted dataclasses before Python 3.14.
"""

import math
from dataclasses import dataclass, field, fields
from typing import ClassVar

#: native value that each None field keeps; tests pin it to fresh sim_params(),
#: pm_discretizer(), poro/thermoporo_mech_discretizer(), engine and reservoir objects
NATIVE = {
    'flux': 'tpfa',
    'transport': 'spu',
    'transport.epsilon': 1e-12,
    'transport.power': 2,
    'transport.bound_fallback': True,
    'transport.face_bound': 2.0,
    'transport.condition_limit': 1e8,
    'transport.max_candidates': 16,
    'terms.permporo': False,
    'terms.phase_existence_tolerance': 1e-6,
    'terms.fickian_energy_transport': True,
    'terms.potential_energy_gravity': 0.0,
    'mechanics.neumann_boundaries_grad_reconstruction': True,
    'mechanics.gradients_extended_stencil': False,
    'mechanics.scheme': 'default',
    'mechanics.min_alpha_stabilization': 1e-2,
    'contact.solver': 'return_mapping',
    'time.flow': 'backward_euler',
    'time.flow.max_step_ratio': 1.5,
    'limiter': 'none',
    'limiter.tolerance': 1e-3,
    'limiter.max_passes': 10,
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
    """Multi-point flux of the C++ discretizer (engine_super_mp_cpu). It selects the
    engine; a model reservoir builds the connection list (conn_mesh.init_mpfa)."""

    NAME: ClassVar[str] = 'mpfa'


# ----------------------------------------------------------- advective face value
@dataclass(slots=True)
class SPU(_Spec):
    """Single-point upstream weighting (every flow engine)."""

    NAME: ClassVar[str] = 'spu'


@dataclass(slots=True)
class WENO2(_Spec):
    """WENO2 face reconstruction (engine_super_cpu, engine_super_mp_cpu); wells, DFM
    and fracture connections stay SPU. DartsModel.init() builds the geometry with
    condition_limit and max_candidates; the others are read at every assembly.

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


# --------------------------------------------------------------------- term switches
@dataclass(slots=True)
class TermsSpec(_Spec):
    """Switches of single flux and accumulation terms: bools, or scalars, 0 = off.

    :ivar permporo: MULT_OP transmissibility multiplier (native False)
    :ivar phase_existence_tolerance: diffusion and conduction need
        UPSAT_i * UPSAT_j > tolerance (native 1e-6)
    :ivar fickian_energy_transport: enthalpy carried by diffusion and dispersion,
        thermal physics (native True)
    :ivar potential_energy_gravity: g [m/s2] of the potential-energy term, thermal
        physics; 0 = off (native 0.0)
    """

    permporo: bool | None = None
    phase_existence_tolerance: float | None = None
    fickian_energy_transport: bool | None = None
    potential_energy_gravity: float | None = None

    def validate(self):
        _flag('terms.permporo', self.permporo)
        _check(
            'terms.phase_existence_tolerance',
            self.phase_existence_tolerance,
            _nonnegative,
            'finite and >= 0',
        )
        _flag('terms.fickian_energy_transport', self.fickian_energy_transport)
        _check(
            'terms.potential_energy_gravity',
            self.potential_energy_gravity,
            math.isfinite,
            'finite',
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


@dataclass(slots=True)
class BDF2(_Spec):
    """Variable-step BDF2 of the mass and energy balances (engine_super_cpu). The first
    step, the first after a restart and a step longer than max_step_ratio times the
    previous one are backward Euler; DartsModel.run() caps the step growth at the ratio.

    :ivar max_step_ratio: largest dt_n/dt_(n-1) of a second-order step, below the
        zero-stability bound 1 + sqrt(2) (native 1.5)
    """

    NAME: ClassVar[str] = 'bdf2'
    max_step_ratio: float | None = None

    def validate(self):
        _check(
            'time.flow.max_step_ratio',
            self.max_step_ratio,
            lambda v: 1 <= v < 1 + math.sqrt(2),
            'in [1, 1 + sqrt(2)) (zero stability)',
        )


# --------------------------------------------------------------- a posteriori limiter
@dataclass(slots=True)
class NoLimiter(_Spec):
    """The requested schemes everywhere (every flow engine)."""

    NAME: ClassVar[str] = 'none'


@dataclass(slots=True)
class MOOD(_Spec):
    """A posteriori order reduction (engine_super_mp_cpu). After a converged step, a cell
    whose phase saturations leave the range of the old ones within two rings of reservoir
    neighbours drops one order on all its connections and sources, BDF2 to backward Euler
    and then WENO2 to SPU, and the step is solved again until no cell can drop. The
    saturations then keep this discrete maximum principle, which backward Euler with SPU
    satisfies up to compressibility, and the requested schemes remain where it holds.

    :ivar tolerance: slack of the bounds, in saturation (native 1e-3)
    :ivar max_passes: repeated solves of a step that lower troubled cells one order each;
        after them a troubled cell drops to its lowest order at once (native 10)
    """

    NAME: ClassVar[str] = 'mood'
    tolerance: float | None = None
    max_passes: int | None = None

    def validate(self):
        _check('limiter.tolerance', self.tolerance, _nonnegative, 'finite and >= 0')
        _check(
            'limiter.max_passes',
            self.max_passes,
            lambda v: _positive(v) and int(v) == v,
            'an integer >= 1',
        )


class _Registry(dict):
    """name -> class; an unknown name raises ValueError listing the known ones."""

    def __missing__(self, name):
        raise ValueError(f"unknown name {name!r}, expected one of {tuple(self)}")


def _by_name(*classes):
    return _Registry((c.NAME, c) for c in classes)


FLUX, TRANSPORT = _by_name(TPFA, MPFA), _by_name(SPU, WENO2)
MECHANICS = _by_name(MechDiscretizer, PMDiscretizer)
FLOW_TIME = _by_name(BackwardEuler, BDF2)
LIMITER = _by_name(NoLimiter, MOOD)


def _kind(path, value, kinds, optional=True):
    if (value is not None or not optional) and type(value) not in kinds.values():
        names = ' | '.join(c.__name__ for c in kinds.values())
        names += ' | None' if optional else ''
        raise TypeError(f"discretization.{path} must be {names}, got {value!r}")
    if value is not None:
        value.validate()


@dataclass(slots=True)
class TimeSpec(_Spec):
    flow: BackwardEuler | BDF2 = field(default_factory=BackwardEuler)

    def validate(self):
        _kind('time.flow', self.flow, FLOW_TIME, optional=False)


@dataclass(slots=True)
class DiscretizationSpec(_Spec):
    """Discretization and approximation choices of one model (model.discretization)."""

    flux: TPFA | MPFA | None = None
    transport: SPU | WENO2 | None = None
    terms: TermsSpec = field(default_factory=TermsSpec)
    # THMCModel only; THMCModel.discretizer_name is its name
    mechanics: MechDiscretizer | PMDiscretizer | None = None
    contact: ContactSpec = field(default_factory=ContactSpec)
    time: TimeSpec = field(default_factory=TimeSpec)
    limiter: NoLimiter | MOOD | None = None

    def validate(self):
        _kind('flux', self.flux, FLUX)
        _kind('transport', self.transport, TRANSPORT)
        _kind('mechanics', self.mechanics, MECHANICS)
        _kind('limiter', self.limiter, LIMITER)
        containers = (
            ('terms', TermsSpec),
            ('contact', ContactSpec),
            ('time', TimeSpec),
        )
        for name, cls in containers:
            _kind(name, getattr(self, name), {cls.__name__: cls}, optional=False)
