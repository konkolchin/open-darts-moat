"""
Control EPM and DFM wells by rate targets and pressure limits, and switch between them.

:meth:`DartsModel.set_well_control
<darts.models.darts_model.DartsModel.set_well_control>` gives a well a status, a rate
target and pressure limits (:class:`WellControlSpec`). Every equivalent-porous-medium
(EPM) well needs a control; a drift-flux-model (DFM) well can run without one. The
:class:`WellController` (``model.well_controller``) applies each control through the
well's engine control and turns off the well's engine constraint. When a timestep
attempt converges, the controller can switch a well between its rate target and its
limits (:meth:`WellController.switch`), and the solver then repeats the timestep.

A well takes its control at the block of segment 0:

- EPM well: the head block. Its pressure is the bottom-hole pressure (BHP), and its
  rate is the flow across the link to the first body block.
- DFM well: the wellhead, the top control volume (CV) of the pipe. Its pressure is the
  tubing-head pressure (THP), and its rate is the flow across the interface between
  segments 0 and 1. The BHP is the pressure at a CV further down the pipe. A BHP limit
  is held by a THP target: the BHP limit minus the current pressure difference between
  that CV and the wellhead (:meth:`WellController.follow`).
"""

from dataclasses import dataclass

import numpy as np

from darts.engines import ms_well, value_vector, well_control_iface
from darts.nonlinear_solvers.base import write_to_log
from darts.wells import set_connection_factors

DFM = ms_well.MS_Type.DFM


@dataclass(kw_only=True)
class WellControlSpec:
    """
    Control of one well: a status, a rate target and pressure limits.

    The fields are the keyword arguments of :meth:`DartsModel.set_well_control
    <darts.models.darts_model.DartsModel.set_well_control>`. The pressure limits are
    minima for a producer and maxima for an injector.

    :ivar status: ``'open'`` (default), ``'stop'`` or ``'shut'``. A stopped well has a
        closed wellhead (a mass rate of 0) and open perforations, so fluid can flow
        between them through the well (STOP in Eclipse). A shut well has its well
        indices (WIs) set to 0 (SHUT in Eclipse). A shut EPM well has a mass rate of 0;
        a shut DFM well has zero phase velocities and keeps its wellhead pressure.
    :ivar rate: Rate target >= 0, the production of a producer or the injection of an
        injector, in the units of the rate operators of ``rate_type`` in
        ``physics.well_ctrl_operators``. ``None``: the well flows on its limits.
    :ivar rate_type: Rate type of the target, from ``well_control_iface``:
        ``MOLAR_RATE`` (default), ``MASS_RATE``, ``VOLUMETRIC_RATE`` or
        ``ADVECTIVE_HEAT_RATE``.
    :ivar phase_name: Phase of the rate target. ``None``: the total rate of all phases.
    :ivar thp: Tubing-head pressure (THP) limit [bar] at the wellhead of a DFM well.
        An EPM well takes no THP limit.
    :ivar bhp: Bottom-hole pressure (BHP) limit [bar], at the head block of an EPM well
        or at ``bhp_segment`` of a DFM well.
    :ivar bhp_segment: Control volume (CV) of a DFM well at which the BHP is measured.
        ``None``: the shallowest CV with a connection of WI > 0 while the well is open
        (the top perforation), chosen when the control is applied.
    :ivar is_inj: ``True`` for an injector, ``False`` (default) for a producer.
    :ivar inj_composition: Injected composition, nc - 1 mole fractions. ``None``: zeros.
    :ivar inj_temp: Injection temperature [K], used by thermal physics. ``None``: 0 K.
    :ivar pressure_tol: Margin [bar] by which the pressure of a well on its rate target
        must pass a THP or BHP limit before the well switches onto it. Default 0.
    :ivar rate_tol: Margin, a fraction of the rate target, by which the rate of a well
        on its limits must exceed the target before the well switches back. Default 0.
    :raises ValueError: If ``status`` is unknown; an open well has no rate, THP or
        BHP; ``rate`` is negative; ``rate_type`` is not a rate type; a tolerance is
        negative; or a THP, BHP, injection temperature or composition is not a number.
    """

    status: str = "open"
    rate: float | None = None
    rate_type: well_control_iface.WellControlType = well_control_iface.MOLAR_RATE
    phase_name: str | None = None
    thp: float | None = None
    bhp: float | None = None
    bhp_segment: int | None = None
    is_inj: bool = False
    inj_composition: list | None = None
    inj_temp: float | None = None
    pressure_tol: float = 0.0
    rate_tol: float = 0.0

    def __post_init__(self):
        if self.status not in ("open", "stop", "shut"):
            raise ValueError(f"status {self.status!r} is not 'open', 'stop' or 'shut'")
        limits = (self.rate, self.thp, self.bhp)
        if self.status == "open" and all(v is None for v in limits):
            raise ValueError("an open well needs a rate target, a THP or a BHP")
        if self.rate is not None and self.rate < 0:
            raise ValueError(f"rate {self.rate} < 0: give the production or injection")
        iface = well_control_iface  # rate types are 0 to NUMBER_OF_RATE_TYPES - 1
        if self.rate_type.value not in range(iface.NUMBER_OF_RATE_TYPES.value):
            raise ValueError(f"{self.rate_type} is not a rate control type")
        if self.pressure_tol < 0 or self.rate_tol < 0:
            raise ValueError(f"tolerances {self.pressure_tol}, {self.rate_tol} < 0")
        for value in (
            self.thp,
            self.bhp,
            self.inj_temp,
        ):  # check that these are numbers before the control is applied
            if value is not None:
                float(value)
        if self.inj_composition is not None:
            np.asarray(self.inj_composition, dtype=float)


class WellController:
    """
    Controller that applies the well controls of a model and switches each well
    between its rate target and its pressure limits.

    Each :class:`~darts.models.darts_model.DartsModel` creates one controller,
    ``model.well_controller``. It owns the engine controls (``well.control``) and the
    engine constraints (``well.constraint``) of the wells: a model changes them only
    through ``DartsModel.set_well_control``, also during a run.

    :param model: Model whose wells the controller controls.
    :ivar controls: Current control of each well, a :class:`WellControlSpec` by well
        name, including the controls that wait for :meth:`start`.
    :ivar mode: Mode of each well whose control has been applied: ``'shut'``,
        ``'stop'``, ``'rate'`` (on its rate target) or ``'limit'`` (on its limits).
    :ivar datum: Segment at which the BHP of each well is measured: 0 (the head block)
        for an EPM well, the BHP segment for a DFM well. ``None`` if the well is not
        open or has no BHP limit.
    :ivar switched: Start time [day] of the timestep at which each well last switched.
    :ivar applied: Control last applied to each well.
    """

    def __init__(self, model):
        self.model, self.started = model, set()
        self.controls, self.mode, self.datum = {}, {}, {}
        self.switched, self.open_wi, self.applied = {}, {}, {}

    def set(self, name: str, control: WellControlSpec):
        """
        Set the control of a well: apply it at once if the wells of its type have
        started, otherwise store it until :meth:`start`.

        :param name: Well name.
        :param control: New control of the well.
        """
        if self.started and self._well(name).ms_type in self.started:
            self.apply(name, control)
        else:
            self.controls[name] = control

    def start(self, ms_type: ms_well.MS_Type):
        """
        Start the wells of one type: apply their stored controls. After this call,
        :meth:`set` applies new controls of this type at once.

        ``DartsModel.init`` starts the EPM wells before the engine initializes the well
        blocks from their controls. This also applies the controls of open or stopped
        DFM wells without a BHP limit, which need no engine state. Starting the DFM
        wells, at the end of ``init`` or in ``DartsModel.load_restart_data`` after
        ``init(restart=True)``, applies the controls of all DFM wells.

        :param ms_type: Well type, ``ms_well.MS_Type.EPM`` or ``ms_well.MS_Type.DFM``.
        """
        self.started.add(ms_type)
        for name, c in list(self.controls.items()):
            dfm = self._well(name).ms_type == DFM
            early = dfm and ms_type != DFM and c.status != "shut" and c.bhp is None
            if dfm == (ms_type == DFM) or early:
                self.apply(name, c)

    def rewind(self):
        """
        Put the wells that switched onto a limit back onto their rate targets.

        ``DartsModel.reset`` calls this before the engine initializes, so that a run
        from the initial state starts with the controls as given. It also forgets the
        switch times, and skips a well whose newer control waits for :meth:`start`.
        """
        self.switched.clear()
        for name, c in self.applied.items():
            if (
                self.controls[name] is c
                and self.mode[name] == "limit"
                and c.rate is not None
            ):
                self._set(name, "rate", c.rate)

    def check(self):
        """
        Check that every EPM well has a control. ``DartsModel.reset`` calls this
        before the engine initializes the EPM well blocks from their controls.

        :raises ValueError: If an EPM well has no control. The message names the wells.
        """
        wells = self.model.reservoir.wells
        missing = [
            w.name for w in wells if w.ms_type != DFM and w.name not in self.controls
        ]
        if missing:
            raise ValueError(
                f"EPM wells {missing} have no control: give each one with "
                "DartsModel.set_well_control(name, ...), e.g. bhp=..., rate=... or status='shut'"
            )

    def apply(self, name: str, c: WellControlSpec):
        """
        Apply a control to a well at once and turn off the well's engine constraint.

        Shutting a well stores the well indices (WIs) of its connections and sets them
        to 0 with :func:`darts.wells.set_connection_factors`, which needs a TPFA mesh;
        a DFM well also gets zero phase velocities. Opening or stopping a shut well
        restores the WIs and restarts a DFM pipe from rest (``Pipe.reset_pipe_state``).
        The checks listed below run before anything changes.

        A stopped well and a shut EPM well get a mass rate of 0; a shut DFM well holds
        its current wellhead pressure. An open well without a rate target goes onto its
        THP limit, if it has one, or else onto its BHP limit. An open well with a rate
        target goes onto that target, unless it switched onto its limits and the new
        control has limits for the same well type (producer or injector). It then stays
        on its limits, at the most restrictive target of the new limits.

        :param name: Well name.
        :param c: Control to apply.
        :raises ValueError: If the well or the phase is unknown; an EPM well gets a THP
            limit or a BHP segment; an injector's composition does not have nc - 1
            entries; or an open DFM well with a BHP limit and no ``bhp_segment`` has
            no connection with a WI > 0.
        :raises IndexError: If the BHP segment of an open DFM well lies outside it.
        """
        w, mode, ph = self._well(name), self.mode.get(name), self.model.physics
        dfm = w.ms_type == DFM
        if not dfm and (c.thp is not None or c.bhp_segment is not None):
            raise ValueError(f"EPM well {name!r} takes no thp or bhp_segment")
        wi = self.open_wi[name] if mode == "shut" else [p[2] for p in w.perforations]
        if c.phase_name is not None and c.phase_name not in ph.phases:
            raise ValueError(f"no phase {c.phase_name!r} in {ph.phases}")
        z = c.inj_composition  # _set uses nc - 1 zeros for None
        if c.is_inj and z is not None and len(z) != ph.nc - 1:
            raise ValueError(f"inj_composition {z}: not nc - 1 = {ph.nc - 1} entries")
        has_bhp = c.status == "open" and c.bhp is not None
        datum = (self._datum(w, c.bhp_segment, wi) if dfm else 0) if has_bhp else None
        if c.status == "shut" and mode != "shut":
            set_connection_factors(self.model, name, scale=0.0)
            self.open_wi[name] = wi
            if dfm:
                # zero velocity per phase and interface; derivatives for its 2 blocks
                n = (w.num_segments - 1) * ph.nph
                w.phases_vels = value_vector(np.zeros(n))
                w.phases_vels_ders = value_vector(np.zeros(2 * n * ph.n_vars))
        elif c.status != "shut" and mode == "shut":
            set_connection_factors(self.model, name, cf=wi)
            del self.open_wi[name]
            if dfm:
                self.model.wells[name].reset_pipe_state()
        if w.constraint.get_well_control_type() != well_control_iface.NONE:
            w.constraint = well_control_iface(
                ph.nph, ph.nc, ph.thermal, ph.well_ctrl_itor, ph.thermal_var_itor
            )
            w.constraint.Xhistory_well_default = w.Xhistory_well_default
        prev = self.applied.get(name)
        self.controls[name], self.datum[name], self.applied[name] = c, datum, c
        if c.status != "open":  # a shut DFM well holds its wellhead pressure
            held = self.pressure(name) if dfm and c.status == "shut" else 0.0
            return self._set(name, c.status, held)
        if c.rate is None:  # on its limits from the start
            target = c.thp if c.thp is not None else self._limit_target(name, True)
        else:  # on its rate target, unless it switched onto a limit and stays there
            stay = mode == "limit" and prev is not None and prev.rate is not None
            stay = stay and prev.is_inj == c.is_inj
            target = self._limit_target(name, True) if stay else None
        if target is None:
            self._set(name, "rate", c.rate)
        else:
            self._set(name, "limit", target)

    def switch(self, t: float, failed: bool = False) -> bool:
        """
        Switch open wells between their rate targets and pressure limits on the
        converged state of a timestep attempt, by these rules:

        1. A well on its rate target switches onto its limits if the state violates
           one of them by more than ``pressure_tol``. It takes the most restrictive
           target of the violated limits: the highest for a producer, the lowest for
           an injector.
        2. A well on its limits that has a rate target switches back onto that target
           if its production or injection (:meth:`rate`) exceeds the target by more
           than ``rate_tol`` times the target.
        3. A well that stays on its limits takes the most restrictive target of all its
           limits at this state. This is not a switch and does not repeat the attempt.
        4. A well switches at most once per timestep start ``t``. Later attempts at the
           same ``t``, with the same or a cut timestep size, leave it as it is.

        With ``failed=True``, the state is the last iterate of a failed attempt, and
        only rules 1 and 4 apply.

        :param t: Simulation time at the start of the timestep [day].
        :param failed: ``True`` if the state is the last iterate of a failed attempt.
        :return: ``True`` if a well switched, which fails the attempt.
        """
        switched = []
        for name, c in self.applied.items():
            mode = self.mode.get(name)
            if mode not in ("rate", "limit") or self.switched.get(name) == t:
                continue
            # a failed iterate has no converged rate or pressure difference to act on
            if failed and mode == "limit":
                continue
            new, target = "limit", self._limit_target(name, limited=mode == "limit")
            over = c.rate * (1 + c.rate_tol) if c.rate is not None else None
            if mode == "limit" and over is not None:
                if (1 if c.is_inj else -1) * self.rate(name) > over:
                    new, target = "rate", c.rate
            if target is None:
                continue
            self._set(name, new, target)
            if new != mode:
                switched.append(name)
                write_to_log(f"Well {name} switched to {new} {target:g} at T = {t:g}\n")
        self.switched |= dict.fromkeys(switched, t)
        return bool(switched)

    def follow(self):
        """
        Update the THP targets that hold the BHP limits of DFM wells from the current
        Newton iterate.

        Each DFM well on its limits that has a BHP limit takes the most restrictive
        target of all its limits at this iterate. The Newton solver calls this in the
        first ``NonlinearSolverSpec.well_target_iterations`` iterations of a timestep,
        like NUPCOL in Eclipse. Later iterations keep the last target, so the converged
        BHP can miss the limit by the change in the pressure difference between the BHP
        segment and the wellhead over those iterations.
        """
        for name, c in self.applied.items():
            if c.bhp is None or self.mode.get(name) != "limit":
                continue
            if self._well(name).ms_type == DFM:  # EPM wells hold their BHP directly
                self._set(name, "limit", self._limit_target(name, True))

    def pressure(self, name: str, segment: int = 0) -> float:
        """
        Return the pressure [bar] of a well block in the current engine state.

        :param name: Well name.
        :param segment: Block of the well: 0 for the wellhead of a DFM well or the head
            block of an EPM well, k > 0 for CV k or the k-th body block.
        :return: Pressure of the block [bar].
        :raises ValueError: If the well is unknown.
        :raises IndexError: If ``segment`` lies outside the well.
        """
        w = self._well(name)
        dfm = w.ms_type == DFM
        n = w.num_segments if dfm else w.well_bottom_idx - w.well_head_idx + 1
        if not 0 <= segment < n:
            raise IndexError(f"well {name!r} has segments 0 to {n - 1}")
        return float(self._state(w.well_head_idx + segment)[0])

    def rate(self, name: str) -> float:
        """
        Return the wellhead rate of a well: the quantity that the engine's rate control
        holds at its target.

        The rate of each phase is its rate operator for the control's ``rate_type``,
        evaluated by ``physics.well_ctrl_itor`` at segment 1 for a producer and at
        segment 0 for an injector, times the flow from segment 0 to segment 1. This
        flow is the pressure difference times the link transmissibility for an EPM
        well, and the phase velocity of the last assembly times the pipe area for a DFM
        well. The result is the rate of the control's ``phase_name``, or the sum over
        all phases.

        :param name: Well name.
        :return: Rate in the units of the rate target, positive for injection (flow
            from segment 0 to segment 1) and negative for production.
        """
        c, w, ph = self.applied[name], self._well(name), self.model.physics
        x = self._state(w.well_head_idx + (0 if c.is_inj else 1))
        state = value_vector(np.r_[x, w.Xhistory_well_default])  # history axes, if any
        ops = value_vector(np.zeros(ph.n_well_ctrl_itor_ops))
        ph.well_ctrl_itor.evaluate(state, ops)
        layout = ph.well_ctrl_operators
        if w.ms_type == DFM:
            k = layout.dfm_rate_ctrl_ops_offset
            flow = np.asarray(w.phases_vels).reshape(ph.nph, -1)[:, 0]
        else:
            k = layout.epm_rate_ctrl_ops_offset
            flow = self._state(w.well_head_idx)[0] - self._state(w.well_body_idx)[0]
        k += c.rate_type.value * ph.nph
        q = np.asarray(ops)[k : k + ph.nph] * flow * w.well_transmissibility
        if c.phase_name is not None:
            q = q[ph.phases.index(c.phase_name)]
        return float(np.sum(q))

    def _set(self, name, mode, target):
        """
        Set the mode of well ``name`` and its engine control at ``target``: a rate of
        ``rate_type`` for ``'rate'``, a pressure [bar] for ``'limit'`` and a shut DFM
        well, else a mass rate. Stopped and shut wells are controlled as producers.
        """
        c, w, wci, ph = (
            self.controls[name],
            self._well(name),
            well_control_iface,
            self.model.physics,
        )
        # a well on its limits and a shut DFM well hold a pressure
        held = mode == "limit" or (mode == "shut" and w.ms_type == DFM)
        kind = c.rate_type if mode == "rate" else wci.BHP if held else wci.MASS_RATE
        self.mode[name] = mode
        is_inj = c.is_inj and mode in ("rate", "limit")
        z = c.inj_composition if c.inj_composition is not None else np.zeros(ph.nc - 1)
        temp = c.inj_temp if c.inj_temp is not None else 0.0
        if kind == wci.BHP:
            w.control.set_bhp_control(is_inj, target, value_vector(z), temp)
        else:  # the engine takes rates > 0 for an injector and < 0 for a producer
            phase = (
                ph.phases.index(c.phase_name)
                if mode == "rate" and c.phase_name is not None
                else None
            )
            q = np.abs(target) if is_inj else -np.abs(target)
            w.control.set_rate_control(is_inj, kind, phase, q, value_vector(z), temp)

    def _limit_target(self, name, limited):
        """
        Return the most restrictive pressure target [bar] of segment 0 for the limits
        of well ``name`` at the current state: of all its limits if ``limited``, else of
        those violated by more than ``pressure_tol``; ``None`` if there are none.
        """
        c, need, tol = self.controls[name], [], self.controls[name].pressure_tol
        sign, dfm = 1 if c.is_inj else -1, self._well(name).ms_type == DFM
        thp = None if c.thp is None or limited else self.pressure(name)
        if c.thp is not None and (limited or sign * (thp - c.thp) > tol):
            need.append(c.thp)
        if c.bhp is not None:
            bhp = self.pressure(name, self.datum[name]) if dfm or not limited else None
            if limited or sign * (bhp - c.bhp) > tol:
                need.append(self.pressure(name) + c.bhp - bhp if dfm else c.bhp)
        return (min if c.is_inj else max)(need, default=None)

    def _datum(self, w, segment, wi):
        """
        Return the BHP segment of DFM well ``w``: ``segment`` if given, otherwise the
        shallowest CV with a connection whose open WI in ``wi`` is positive.
        """
        if segment is not None:
            if 0 <= segment < w.num_segments:
                return segment
            raise IndexError(f"well {w.name!r} has segments 0 to {w.num_segments - 1}")
        # perforation (i_w, cell, WI, WID) connects CV i_w + 1 of the well to the cell
        cvs = [p[0] + 1 for p, x in zip(w.perforations, wi, strict=True) if x > 0]
        if not cvs:
            raise ValueError(f"well {w.name!r} has no record with a WI > 0 for its BHP")
        depth = np.asarray(self.model.reservoir.mesh.depth)
        return min(cvs, key=lambda s: depth[w.well_head_idx + s])

    def _state(self, block):
        """Return the flow unknowns of engine block ``block``, pressure first."""
        e, n_vars = self.model.physics.engine, self.model.physics.n_vars
        x = np.asarray(e.X)
        size = x.size // self.model.reservoir.mesh.n_blocks  # unknowns per block
        start = block * size + getattr(e, "P_VAR", 0)  # P_VAR in poromechanics engines
        return x[start : start + n_vars]

    def _well(self, name):
        """Return the engine well ``name``; raise ``ValueError`` if there is none."""
        w = next((w for w in self.model.reservoir.wells if w.name == name), None)
        if w is None:
            raise ValueError(f"no well {name!r}")
        return w
