"""Basic nonlinear solver specifications and the runtime base classes.

This module holds everything that is common to all nonlinear solution methods:

- the residual :class:`Norm` enum,
- the composable sub-specs (:class:`ChopSpec`, :class:`OBLBoundsSpec`,
  :class:`PhaseStopSpec`),
- the divergence-fallback spec (:class:`FallbackSpec`),
- the base solver spec :class:`NonlinearSolverSpec`,
- the runtime base classes :class:`NonlinearStatus`, :class:`SolverStats` and
  :class:`NonlinearSolver`, which stage every nonlinear iteration into
  ``pre_iteration`` / ``update`` / ``post_iteration`` and drive the
  fallback retries of :meth:`NonlinearSolver.solve_timestep`.

Method-specific specs and solvers live in sibling modules (e.g.
:mod:`darts.nonlinear_solvers.newton`).
"""

from collections.abc import Callable
from dataclasses import dataclass, field
from enum import Enum

import numpy as np

# ------------------------------------------------------------------ enums


class Norm(Enum):
    """Norm used for the nonlinear residual convergence check."""

    L1 = "L1"
    L2 = "L2"
    LINF = "LINF"


# Map each Python Norm to the NAME of the canonical C++ enum member
# (sim_params::nonlinear_norm_t). The integer values are taken from the compiled
# enum at sync time (see sync_to_engine) so there is a single source of truth and
# no hardcoded 0/1/2 that could silently desync if the C++ enum is reordered.
_NORM_TO_CPP_ENUM = {Norm.L1: "L1", Norm.L2: "L2", Norm.LINF: "LINF"}


# ------------------------------------------------------------------ sub-specs


@dataclass
class ChopSpec:
    """Nonlinear-update chopping strategy (composition-change limiting).

    :ivar mode: ``'local'`` (per-block composition chop, default), ``'global'``
        (single scalar max-ratio limiter) or ``None`` (plain update).
    :ivar factor: maximum allowed composition change per iteration
        (previously ``sim_params.newton_params[0]``).
    :ivar log_transform: solve in log-transformed composition variables
        (previously ``sim_params.log_transform``).
    """

    mode: str | None = "local"
    factor: float = 0.1
    log_transform: bool = False

    def __post_init__(self):
        # explicit ValueError (not assert, which -O strips) — this validates user input
        if self.mode not in (None, "local", "global"):
            raise ValueError(
                f"Unknown chop mode '{self.mode}', expected None, 'local' or 'global'"
            )
        if self.factor <= 0:
            raise ValueError(f"ChopSpec.factor must be > 0, got {self.factor}")


@dataclass
class OBLBoundsSpec:
    """Restraining of the nonlinear trajectory within predefined bounds.

    :ivar mode: ``None`` (disabled, default), ``'obl_axes'`` (clamp the update
        into the OBL parametrization box via the C++
        ``apply_obl_axis_local_correction`` kernel; ``axis_min``/``axis_max``
        are passed to the kernel, populating the engine's per-region op_axis
        bounds) or ``'physical'`` (per-axis physical box, e.g. ``p >= p_min``;
        reserved for the axis box-constraint extension).
    :ivar axis_min: per-axis lower bounds (state-variable order), consumed by
        the ``'obl_axes'`` mode. ``None`` entries leave that axis unbounded;
        composition axes are usually left ``None`` — the composition
        correction kernel already projects onto the simplex.
    :ivar axis_max: per-axis upper bounds, same conventions as ``axis_min``.
    """

    mode: str | None = None
    axis_min: list | None = None
    axis_max: list | None = None

    def __post_init__(self):
        if self.mode not in (None, "obl_axes", "physical"):
            raise ValueError(
                f"Unknown OBL-bounds mode '{self.mode}', expected None, "
                "'obl_axes' or 'physical'"
            )
        # element-wise lower <= upper where both are given (None = unbounded axis)
        if self.axis_min is not None and self.axis_max is not None:
            for j, (lo, hi) in enumerate(
                zip(self.axis_min, self.axis_max, strict=False)
            ):
                if lo is not None and hi is not None and lo > hi:
                    raise ValueError(
                        f"OBLBoundsSpec axis {j}: axis_min ({lo}) > axis_max ({hi})"
                    )


def _is_index(value) -> bool:
    return (
        isinstance(value, int | np.integer)
        and not isinstance(value, bool)
        and value >= 0
    )


@dataclass
class PhaseStopSpec:
    """Stop the Newton update of a block at a phase boundary instead of letting it jump
    across.

    A reservoir block whose update would carry it across the boundary given by
    :attr:`boundary` gets its update of :attr:`variables` scaled by
    ``alpha = g0 / dg`` in (0, 1): the fraction to the boundary along the raw Newton
    direction. It is the first dX correction, ahead of the composition correction, the
    chop and the OBL-axes clamp, except that it follows the global chop of a fluid
    without solids (``ChopSpec(mode='global')``, ``engine.n_solid == 0``), which scales
    the whole update by one factor: either way a stopped block gets the smaller of the
    two factors. The last composition correction, ahead of the thermal one, checks the
    stopped blocks on the final update: one that a later correction carried across its
    boundary (the projection of a path that left the composition simplex, the clamp, a
    chop of part of :attr:`variables`) is stopped again on it, which keeps it inside
    the simplex and the OBL box; one that a later correction left short of its boundary
    (a chop to a smaller step) does not count as stopped (``status.n_phase_stops``,
    :attr:`max_stops_per_cell`). It changes the iteration path only, not the converged
    state. Off by default (no correction step, nothing read);
    ``MechanicsNewtonSolver`` ignores it.

    :ivar boundary: ``None`` (off) or a function
        ``boundary(solver, X, dX, ops) -> (g0, dg)`` of the reservoir blocks' state
        ``X`` and proposed update ``dX`` (the update moves the state to ``X - dX``),
        both ``[n_res_blocks, n_vars]``, and the operator values of the iterate ``ops``
        (``[n_res_blocks, n_ops]``, from :meth:`NonlinearSolver.iterate_op_vals`).
        ``g`` is affine in :attr:`variables`, the only state variables it may depend
        on, and positive on the iterate's side of the boundary: ``g0 = g(X)``,
        ``dg = g(X) - g(X - dX)``. A block crosses where ``g0 > 0`` and ``dg > g0``;
        NaN exempts it. ``[n_res_blocks, m]`` arrays give ``m`` boundaries, and so does
        a list of functions; the smallest ``alpha`` applies.
        :func:`~darts.nonlinear_solvers.phase_disappearance` builds the boundary of a
        disappearing phase. A custom boundary is a plain function or closure, which
        ``to_dict`` keeps by reference; with ``ChopSpec(log_transform=True)`` it reads
        the logarithms of the compositions in ``X`` and ``dX`` (which
        ``phase_disappearance`` refuses).
    :ivar variables: distinct state-variable indices scaled in a stopped block;
        ``None``: the fluid compositions, the variables the local chop scales.
    :ivar max_stops_per_cell: ``None`` (unlimited) or how many times one block may be
        stopped in a timestep attempt; its later crossings in that attempt take the
        full update.
    """

    boundary: Callable | list | None = None
    variables: list | None = None
    max_stops_per_cell: int | None = None

    def __post_init__(self):
        f = self.boundary
        if f is not None and not (
            callable(f)
            or (isinstance(f, list | tuple) and len(f) > 0 and all(map(callable, f)))
        ):
            raise TypeError(
                "PhaseStopSpec.boundary must be None, a function or a list of "
                f"functions, got {f!r}"
            )
        v = self.variables
        if v is not None and not (
            isinstance(v, list | tuple | range)
            and len(v) > 0
            and all(map(_is_index, v))
            and len(set(v)) == len(v)
        ):
            raise ValueError(
                "PhaseStopSpec.variables must be distinct state-variable indices >= 0, "
                f"got {v!r}"
            )
        m = self.max_stops_per_cell
        if m is not None and not (_is_index(m) and m >= 1):
            raise ValueError(
                "PhaseStopSpec.max_stops_per_cell must be an int >= 1 or None, "
                f"got {m!r}"
            )


# ------------------------------------------------------------------ solver specs


@dataclass
class FallbackSpec:
    """Fallback applied when the nonlinear solve of a timestep fails, before
    the timestep is cut. Fallbacks are tried in the order they are listed in
    :attr:`NonlinearSolverSpec.fallbacks`; each retries the SAME timestep
    (the engine state was rolled back by the failed attempt).

    :ivar solver: alternative solver spec to retry with (``None`` = retry with
        the primary spec, useful together with extra routines).
    :ivar pre_routines: extra routines ``f(solver, dt, t, iteration)`` run in
        ``pre_iteration`` of every retry iteration (built-in or user-defined).
    :ivar post_routines: extra routines run in ``post_iteration``.
    """

    solver: "NonlinearSolverSpec | None" = None
    pre_routines: list = field(default_factory=list)
    post_routines: list = field(default_factory=list)


@dataclass
class NonlinearSolverSpec:
    """Base nonlinear solver specification: convergence control common to all methods.

    This object is the single owner of the nonlinear solve settings; it fully
    replaces the Newton-related fields of the retired ``sim_params`` structure.

    :ivar tolerance: residual tolerance of the reservoir blocks.
    :ivar well_tolerance_multiplier: well-block tolerance = ``tolerance * well_tolerance_multiplier``.
    :ivar max_iterations: maximum nonlinear iterations per timestep.
    :ivar stationary_point_tolerance: relative residual-stagnation tolerance
        used for stationary-point detection; only a reservoir residual at or above
        ``tolerance`` can be stationary.
    :ivar stationary_point_repeats: how many earlier residuals of the timestep may
        lie within ``stationary_point_tolerance`` of the current one before the
        iteration counts as stationary and the timestep is cut. ``2`` (default)
        stops it at the earliest on the fourth residual, ``0`` on the second; a
        smaller value saves the iterations of an attempt stuck at a residual floor
        or in a cycle.
    :ivar norm: residual norm type (:class:`Norm`).
    :ivar coupled_well_res_norm_method: norm evaluation method (1 or 2) for the
        coupled well-reservoir residual of DFM wells.
    :ivar pre_routines: user routines ``f(solver, dt, t, iteration)`` run at the
        start of ``pre_iteration`` on every nonlinear iteration.
    :ivar post_routines: user routines run in ``post_iteration`` after the update.
    :ivar fallbacks: ordered :class:`FallbackSpec` list tried when the timestep
        solve diverges, before the timestep is cut.
    :ivar on_linear_nonconvergence: policy for a linear solve that exhausted its
        iteration budget on a *usable* iterate (finite, non-regressing residual;
        the unified ``linear_solver::solve()`` convention reports it as a
        positive code). ``'cut'`` (default) treats it as a failed solve and
        cuts the timestep -- the historical behaviour of MGR; ``'accept'``
        applies the inexact-Newton step and lets the Newton residual gate
        decide -- the historical behaviour of FGMRES+CPR, which can drive the
        state far off (out of the OBL box, into a failing flash) when the solve
        is poor. A hard linear failure (non-finite or growing residual) always
        cuts, regardless of this policy.
    :ivar max_control_repeats: maximum number of times the solver repeats a timestep
        with the same timestep size after a well switched its control
        (``DartsModel.switch_well_controls``). If the timestep still fails, the solver
        tries the ``fallbacks``; the timestep is cut only if they fail too. Default 2.
    :ivar switch_on_failure: if ``True``, a well on its rate target can also
        switch onto a pressure limit that the last Newton iterate of a failed
        attempt violates, and the solver repeats the timestep. This helps a well
        that cannot deliver its rate, when the pressure drop for that rate makes
        the Newton iterations diverge. Default ``False``.
    :ivar well_target_iterations: number of Newton iterations at the start of a
        timestep before whose assembly the THP targets that hold the BHP limits
        of DFM wells are recomputed from the current iterate
        (``WellController.follow``), like NUPCOL in Eclipse. Later iterations
        keep the last target. With 0, the targets change only on converged
        states. Default 3.
    """

    tolerance: float = 1e-3
    well_tolerance_multiplier: float = 100.0
    max_iterations: int = 20
    stationary_point_tolerance: float = 1e-3
    norm: Norm = Norm.L2
    coupled_well_res_norm_method: int = 1
    pre_routines: list = field(default_factory=list)
    post_routines: list = field(default_factory=list)
    fallbacks: list = field(default_factory=list)
    # keyword-only: appending a positional field to this base would shift every
    # positional argument the subclasses inherit (NewtonSpec's `chop` was the
    # 10th), silently rebinding existing call sites.
    on_linear_nonconvergence: str = field(default="cut", kw_only=True)
    max_control_repeats: int = field(default=2, kw_only=True)
    switch_on_failure: bool = field(default=False, kw_only=True)
    well_target_iterations: int = field(default=3, kw_only=True)
    stationary_point_repeats: int = field(default=2, kw_only=True)

    def __post_init__(self):
        self.validate()

    def validate(self):
        """Validate the convergence settings (called at construction and once per
        timestep from the runtime solver, so post-construction mutation is caught
        too). Explicit ValueError/TypeError — not ``assert`` (stripped by -O)."""
        if not isinstance(self.norm, Norm):
            raise TypeError(
                f"NonlinearSolverSpec.norm must be a Norm, got {type(self.norm).__name__}"
            )
        if self.tolerance <= 0:
            raise ValueError(f"tolerance must be > 0, got {self.tolerance}")
        if self.well_tolerance_multiplier <= 0:
            raise ValueError(
                f"well_tolerance_multiplier must be > 0, got {self.well_tolerance_multiplier}"
            )
        if self.max_iterations < 1:
            raise ValueError(f"max_iterations must be >= 1, got {self.max_iterations}")
        if self.stationary_point_tolerance <= 0:
            raise ValueError(
                f"stationary_point_tolerance must be > 0, got {self.stationary_point_tolerance}"
            )
        repeats = self.stationary_point_repeats
        if isinstance(repeats, bool) or not isinstance(repeats, int) or repeats < 0:
            raise ValueError(
                f"stationary_point_repeats must be an int >= 0, got {repeats!r}"
            )
        if self.coupled_well_res_norm_method not in (1, 2):
            raise ValueError(
                "coupled_well_res_norm_method must be 1 or 2, got "
                f"{self.coupled_well_res_norm_method}"
            )
        if self.on_linear_nonconvergence not in ("accept", "cut"):
            raise ValueError(
                "on_linear_nonconvergence must be 'accept' or 'cut', got "
                f"{self.on_linear_nonconvergence!r}"
            )
        if self.max_control_repeats < 0:
            raise ValueError(
                f"max_control_repeats must be >= 0, got {self.max_control_repeats}"
            )
        if self.well_target_iterations < 0:
            raise ValueError(
                f"well_target_iterations must be >= 0, got {self.well_target_iterations}"
            )

    def make_solver(self, model) -> "NonlinearSolver":
        """Materialize the runtime solver driving this spec."""
        raise NotImplementedError(
            f"{type(self).__name__} has no runtime solver implementation yet"
        )

    def sync_to_engine(self, engine):
        """Write the kernel-level controls of this spec into the C++ engine.
        The engine owns only the raw kernel knobs; they are synced from the
        spec before every timestep solve."""
        from darts.engines import sim_params

        # canonical int comes from the compiled enum (single source of truth)
        engine.residual_norm_type = int(
            getattr(sim_params, _NORM_TO_CPP_ENUM[self.norm])
        )

    def to_dict(self) -> dict:
        """Serialize this spec (and its nested sub-specs) to a plain dict for
        input tracing / autospec (see :meth:`NonlinearSolver.to_spec`).

        Uses :func:`dataclasses.asdict` today; if a spec is later migrated to a
        Pydantic model this transparently delegates to its ``model_dump()``.
        Note the dict retains :class:`Norm` enum members and routine callables,
        so it is dict-serializable but not directly ``json.dumps``-able without
        an enum/callable encoder."""
        dump = getattr(self, "model_dump", None)
        if callable(dump):  # Pydantic-forward-compatible
            return dump()
        from dataclasses import asdict

        return asdict(self)


# ------------------------------------------------------------------ runtime status


class RecoverableEvaluationError(RuntimeError):
    """The current Newton trial state cannot be evaluated; cut the timestep.

    Raise it from a property/flash evaluator (it propagates through the OBL
    supporting-point generation back to the Newton driver) or from a spec
    pre/post routine, when a failure belongs to the trial state rather than to
    the model -- e.g. a flash that does not converge at a state reached by an
    overshooting Newton update. The Newton driver then ends the attempt through
    the ordinary failed-step path (engine rollback to the last accepted state,
    timestep cut) and reports the message as ``status.divergence_reason``.
    The OBL batch that raised it is not stored, so no failed point is cached.
    Any other exception still aborts the run.
    """


class NonlinearStatus:
    """Per-timestep nonlinear solve status, replacing the C++ engine's
    ``n_newton_last_dt``/``n_linear_last_dt``/``newton_residual_last_dt``/
    ``well_residual_last_dt`` members."""

    def __init__(self):
        self.n_newton = 0
        self.n_linear = 0
        self.newton_residual = np.inf
        self.well_residual = np.inf
        self.linear_solver_rc = 0
        self.n_linear_nonconverged = 0
        self.residual_history = []
        # blocks whose final update PhaseStopSpec landed on a phase boundary, summed
        # over the iterations
        self.n_phase_stops = 0
        # set by the divergence guard of the Newton driver when it abandons the
        # timestep (see NewtonSpec.max_residual & co.); None otherwise
        self.divergence_reason = None
        # a well switched its control in this attempt (DartsModel.switch_well_controls)
        self.control_switched = False

    def reset(self):
        self.__init__()


class SolverStats:
    """Cumulative simulation statistics, replacing the C++ ``sim_stat``/``engine.stat``."""

    def __init__(self):
        self.n_timesteps_total = 0
        self.n_timesteps_wasted = 0
        self.n_newton_total = 0
        self.n_newton_wasted = 0
        self.n_linear_total = 0
        self.n_linear_wasted = 0
        # timestep attempts abandoned by the divergence guard (a subset of
        # n_timesteps_wasted)
        self.n_divergence_aborts = 0
        # timestep attempts in which a well switched its control (a subset of
        # n_timesteps_wasted)
        self.n_control_switches = 0

    def update(self, converged: bool, status: NonlinearStatus):
        if converged:
            self.n_timesteps_total += 1
            self.n_newton_total += status.n_newton
            self.n_linear_total += status.n_linear
        else:
            self.n_timesteps_wasted += 1
            self.n_newton_wasted += status.n_newton
            self.n_linear_wasted += status.n_linear
            if getattr(status, "divergence_reason", None):
                self.n_divergence_aborts += 1
            self.n_control_switches += status.control_switched

    def format(self) -> str:
        """The one-line totals, as the C++ engine used to print them."""
        return (
            f"----- TS = {self.n_timesteps_total:d}({self.n_timesteps_wasted:d}), "
            f"NI = {self.n_newton_total:d}({self.n_newton_wasted:d}), "
            f"LI = {self.n_linear_total:d}({self.n_linear_wasted:d}) -----"
        )

    def print(self):
        print(self.format())

    def log(self):
        """Write the totals to the darts output stream, at INFO level.

        That is the stream ``redirect_darts_output()`` points at the run log and
        the C++ engine prints its own lines on -- where :meth:`print` never
        reached, writing to Python's stdout instead. ``DartsModel.run()`` calls
        this one whatever ``verbose`` is, so a run log always carries the
        totals, and :meth:`print` for the console copy. Silence it with
        ``logging.set_logging_level(logging.LoggingLevel.WARNING)``.
        """
        from darts.engines import logging

        logging.info(self.format())


def write_to_log(message: str):
    """Write to the darts output stream (the file set by redirect_darts_output),
    matching where the C++ engine used to print these lines."""
    try:
        from darts.engines import write_to_darts_output

        write_to_darts_output(message)
    except ImportError:
        print(message, end="")


# ------------------------------------------------------------------ base solver


class NonlinearSolver:
    """Base runtime nonlinear solver: owns the timestep solve loop.

    The solver is the object a model assigns to ``DartsModel.nonlinear_solver``.
    It is constructed *detached* from its declarative :attr:`spec` (no model
    needed) and later :meth:`bind`\\ s to the model during ``init()``. The spec
    it runs stays retrievable via :attr:`spec` / :meth:`to_spec` (serializable via
    :meth:`NonlinearSolverSpec.to_dict`, Pydantic-forward-compatible) for input
    tracing / serialization.

    Subclasses implement :meth:`run_timestep` and :meth:`build_corrections`.
    The heavy kernels stay on the C++ engine; models can customize behaviour by
    overriding the residual hooks :meth:`compute_reservoir_residual` /
    :meth:`compute_well_residual` (both consumed by the Newton loop and line
    search) and :meth:`on_iteration`, or by attaching routines to the spec's
    ``pre_routines`` / ``post_routines``.
    """

    def __init__(self, spec: NonlinearSolverSpec, model=None):
        self.spec = spec
        self.model = model
        self.status = NonlinearStatus()
        self.stats = SolverStats()
        # per-timestep Newton-iteration-count history, one entry per accepted
        # timestep (appended by run_timestep()); read back for post-run plotting/diagnostics
        self.n_newton_iters = []
        # ordered dX-correction pipeline assembled from the spec by build_corrections()
        self._corrections = []
        # extra routines injected by a FallbackSpec retry (empty on the primary solver)
        self.extra_pre_routines = []
        self.extra_post_routines = []
        # whether the host op_vals_arr of a GPU engine holds the operators of the last
        # assembly (see iterate_op_vals and invalidate_op_vals)
        self._op_vals_current = False

    def bind(self, model):
        """Attach this (possibly detached) solver to a model; returns self."""
        self.model = model
        return self

    def to_spec(self) -> NonlinearSolverSpec:
        """Return the specification this solver runs (the live config object the
        constructor kwargs write into). Serializable via
        ``solver.to_spec().to_dict()`` for input tracing (autospec)."""
        return self.spec

    @property
    def engine(self):
        return self.model.physics.engine

    @property
    def timer(self):
        return self.model.timer

    def run_timestep(self, dt: float, t: float, verbose: int | None = None) -> bool:
        raise NotImplementedError

    def solve_timestep(self, dt: float, t: float, verbose: int | None = None) -> bool:
        """
        Solve one timestep and return whether it converged.

        Run the primary solver, and rerun it with the same dt while a well switched its
        control in the last attempt, at most ``spec.max_control_repeats`` times. If the
        timestep still fails, try the fallbacks of the spec in order, with the same dt
        from the rolled-back state. The caller cuts the timestep only if they all fail.

        :param dt: Timestep size [day].
        :param t: Simulation time at the start of the timestep [day].
        :param verbose: Verbosity level; ``None`` uses ``model.verbose``.
        """
        converged = self.run_timestep(dt, t, verbose)
        for _ in range(self.spec.max_control_repeats):
            if converged or not self.status.control_switched:
                break
            write_to_log(f"Well control switched: repeating DT = {dt:g}\n")
            converged = self.run_timestep(dt, t, verbose)
        for fallback in self.spec.fallbacks:
            if converged:
                break
            solver = self._make_fallback_solver(fallback)
            write_to_log(
                f"Nonlinear fallback: retrying DT = {dt:g} with {type(solver.spec).__name__}\n"
            )
            converged = solver.run_timestep(dt, t, verbose)
            if converged:
                self.n_newton_iters.append(solver.status.n_newton)
            # expose the last attempt's status to the model/driver
            self.status = solver.status
        return converged

    def _make_fallback_solver(self, fallback: FallbackSpec) -> "NonlinearSolver":
        if fallback.solver is not None:
            # explicit alternative spec -> build its own default runtime class
            solver = fallback.solver.make_solver(self.model)
        else:
            # same-spec retry: preserve THIS runtime (sub)class so on_iteration/
            # build_corrections/compute_* overrides survive the fallback rather
            # than degrading to a plain NewtonSolver. Requires the subclass to
            # keep a (spec, model=...)-compatible constructor.
            solver = type(self)(self.spec, model=self.model)
        solver.stats = self.stats  # single cumulative statistics object
        solver.extra_pre_routines = list(fallback.pre_routines)
        solver.extra_post_routines = list(fallback.post_routines)
        return solver

    # -------- per-iteration stages (assembled from the spec)

    def pre_iteration(self, dt: float, t: float, iteration: int):
        """Hook run before the update of every nonlinear iteration: the user/
        fallback pre-routines from the spec (once per iteration)."""
        for routine in list(self.spec.pre_routines) + self.extra_pre_routines:
            routine(self, dt, t, iteration)

    def apply_corrections(self):
        """Apply the spec-assembled dX-correction pipeline (phase stop,
        composition correction, chopping, OBL-bounds constraints, thermal
        correction) to the engine's ``dX``. Applied before every
        ``apply_update``."""
        for step in self._corrections:
            step()

    def update(self, dt: float):
        """Nonlinear update: apply the spec-assembled dX corrections, then the
        plain step ``X -= newton_update_coefficient * dX``."""
        self.timer.node["newton update"].start()
        self.apply_corrections()
        self.engine.apply_update(dt)
        self.invalidate_op_vals()  # the next assembly is of the updated state
        self.timer.node["newton update"].stop()

    def post_iteration(self, dt: float, t: float, iteration: int):
        """Hook run after the update of every nonlinear iteration: the user/
        fallback post-routines from the spec (once per iteration)."""
        for routine in list(self.spec.post_routines) + self.extra_post_routines:
            routine(self, dt, t, iteration)

    def build_corrections(self) -> list:
        """Assemble the ordered dX-correction pipeline from the spec.
        Subclasses override; each returned callable operates on the engine's
        own X/dX and guards its own applicability."""
        return []

    # -------- overridable hooks

    def compute_reservoir_residual(self) -> float:
        """Reservoir (matrix) nonlinear residual for the current state. Override
        to define a custom residual (e.g. the mechanics deviatoric norm) without
        reimplementing the whole Newton loop; the loop and line search both call
        this so an override reaches every residual evaluation."""
        engine = self.engine
        if self.model.has_dfm_well:
            return engine.calc_coupled_well_reservoir_residual(
                self.spec.coupled_well_res_norm_method
            )
        residual = engine.calc_newton_residual()
        if self.model.platform == "gpu":
            from darts.engines import sim_params

            # the L1 and LINF norms of a GPU engine reduce on the host, from a fresh copy
            # of op_vals_arr that iterate_op_vals can reuse
            norm = engine.residual_norm_type
            if norm in (int(sim_params.L1), int(sim_params.LINF)):
                self._op_vals_current = True
        return residual

    def compute_well_residual(self) -> float:
        """Well nonlinear residual for the current state (overridable)."""
        return self.engine.calc_well_residual()

    def compute_residuals(self) -> tuple:
        """Return ``(reservoir_residual, well_residual)`` for the current state.
        NOTE the main Newton loop calls :meth:`compute_reservoir_residual` and
        :meth:`compute_well_residual` separately."""
        return self.compute_reservoir_residual(), self.compute_well_residual()

    def iterate_op_vals(self) -> np.ndarray:
        """Operator values of the last assembly (the current Newton iterate's until
        its update) for the reservoir blocks: an ``[n_res_blocks, n_ops]`` view of
        ``engine.op_vals_arr``. A GPU assembly leaves that host array stale (the
        default residual norm reduces on the device), so on the GPU it is refreshed
        here unless it is known to be current: in the Newton loop at most once per
        iteration, shared by a residual hook and a dX correction that both read it, and
        not at all when the residual norm (L1, LINF) copied it already. The refreshed
        copy counts as current until the next :meth:`update` or Newton iteration of
        ``NewtonSolver.run_timestep``; code that assembles before either (its own Newton
        loop, a trial assembly in a hook) calls :meth:`invalidate_op_vals` after the
        assembly."""
        model, engine = self.model, self.engine
        if model.platform == "gpu" and not self._op_vals_current:
            sync = getattr(engine, "sync_op_vals_to_host", None)
            if sync is not None:
                sync()
            else:  # the L1 residual norm of a GPU engine refreshes the host copy first
                from darts.engines import sim_params

                norm = engine.residual_norm_type
                engine.residual_norm_type = int(sim_params.L1)
                try:
                    engine.calc_newton_residual()
                finally:
                    engine.residual_norm_type = norm
            self._op_vals_current = True
        nb, n_ops = model.reservoir.mesh.n_res_blocks, model.physics.n_ops
        return np.asarray(engine.op_vals_arr)[: nb * n_ops].reshape(nb, n_ops)

    def invalidate_op_vals(self):
        """Mark the host operator values of a GPU engine as stale after an assembly, so
        that the next :meth:`iterate_op_vals` refreshes them."""
        self._op_vals_current = False

    def on_iteration(self, iteration: int, dt: float, t: float):
        """Hook called after residual evaluation of every nonlinear iteration."""
        pass

    def converged(self) -> bool:
        """Convergence verdict for the finished nonlinear loop (previously the
        re-check inside the C++ ``post_newtonloop``)."""
        status, spec = self.status, self.spec
        # a NaN residual satisfies neither >= nor > below — reject it explicitly
        if not (
            np.isfinite(status.newton_residual) and np.isfinite(status.well_residual)
        ):
            return False
        if status.divergence_reason:
            return False
        return not (
            status.linear_solver_rc != 0
            or status.newton_residual >= spec.tolerance
            or status.well_residual > spec.tolerance * spec.well_tolerance_multiplier
        )

    def _failure_message(self, dt: float) -> str:
        status = self.status
        if status.divergence_reason:
            return (
                f"FAILED TO CONVERGE WITH DT = {dt:.3f} "
                f"(divergence guard: {status.divergence_reason}) \n"
            )
        if status.control_switched:
            reason = "well control switched"
        elif status.linear_solver_rc == 1:
            reason = "linear solver setup failed"
        elif status.linear_solver_rc == 2:
            reason = "linear solver solve failed"
        elif status.linear_solver_rc == 3:
            reason = "linear solver did not converge (on_linear_nonconvergence='cut')"
        elif not (
            np.isfinite(status.newton_residual) and np.isfinite(status.well_residual)
        ):
            reason = "newton residual not finite"
        elif status.newton_residual >= self.spec.tolerance:
            reason = "newton residual reservoir"
        else:
            reason = "newton residual wells"
        return f"FAILED TO CONVERGE WITH DT = {dt:.3f} ({reason}) \n"

    def _solve_linear(self) -> int:
        """Solve the linearized system via the model's backend-neutral dispatch
        funnel and account the result uniformly for every backend.

        The backend selection lives in
        :meth:`~darts.linear_solvers.LinearSolver._solve_linear_equation`,
        which returns ``(rc, n_iters, residual)`` — ``rc`` is ``0`` on success,
        ``1`` on setup failure, ``2`` on hard solve failure, and ``3`` when the
        iteration budget was exhausted with a usable iterate. Python PETSc/Pardiso
        report through the same codes, so accounting and failure policy stay
        backend-agnostic here."""
        rc, n_iters, residual = self.model.linear_solver._solve_linear_equation()
        if rc in (0, 3):
            status = self.status
            status.n_linear += n_iters
            nc_marker = ""
            if rc == 3:
                # Unified solve() convention: the linear solver exhausted its
                # budget on a USABLE iterate (finite, non-regressing residual).
                # Count and mark it, then apply the spec policy: 'cut'
                # (default) fails the step like a hard error; 'accept' takes the
                # inexact-Newton step and lets the Newton residual gate decide.
                status.n_linear_nonconverged += 1
                nc_marker = " NC"
            write_to_log(
                f"\t #{status.n_newton + 1:d} ({status.newton_residual:.4e}, {status.well_residual:.4e}): lin {n_iters:d} ({residual:.1e}){nc_marker}\n"
            )
            if rc == 3 and self.spec.on_linear_nonconvergence == "accept":
                return 0
        return rc
