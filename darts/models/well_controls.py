"""
Controls and limits of EPM and DFM wells, switched on converged states.

:meth:`DartsModel.set_well_control
<darts.models.darts_model.DartsModel.set_well_control>` gives a well a status, a rate
target and pressure limits (:class:`WellControlSpec`), which :class:`WellController`
(``model.well_controller``) imposes through the engine control of the well
(``well.control``) and switches on converged states; the nonlinear solver then repeats
the timestep with the same dt (``NonlinearSolverSpec.max_control_repeats``). It is the
one interface for both well types: every EPM well needs a control, while a DFM well may
have none, its wellhead a pipe CV without a control equation (source terms go through
the model's ``set_rhs_flux``). The engine constraints of the wells stay off.

Both well types take their control at the block of segment 0, which is

- the head block of an EPM well (``ms_well.MS_Type.EPM``): its pressure is the BHP, its
  rate crosses the link from the body block (the EPM rate operators), and the well has
  no tubing, so no THP;
- the wellhead of a DFM well (``ms_well.MS_Type.DFM``): its pressure is the THP, the
  BHP is that at a segment (CV) down the pipe, which a THP target holds with the column
  of the Newton iterate (:meth:`WellController.follow`), and its rate crosses the
  interface between segments 0 and 1 (the DFM rate operators and the phase velocities
  of the pipe).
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
    Control of a well: the keyword arguments of DartsModel.set_well_control.

    :ivar status: 'open'; 'stop': the wellhead closed (a mass rate of 0) and the
        perforations open, so the well can carry cross-flow between them (Eclipse STOP);
        'shut': the perforations closed (WIs 0) and the well at rest (Eclipse SHUT): an
        EPM well at a mass rate of 0, a DFM pipe with zero phase velocities and its
        wellhead held at its pressure
    :ivar rate: Rate target, the production of a producer or the injection of an
        injector, in the units of the rate operators of rate_type in
        ``physics.well_ctrl_operators``; None: no target, the well flows on its limits
    :ivar rate_type: Rate control type of ``well_control_iface``
    :ivar phase_name: Phase of the rate; None: the total rate
    :ivar thp: THP limit [bar] of a DFM well, the pressure at the node of segment 0: a
        minimum of a producer, a maximum of an injector
    :ivar bhp: BHP limit [bar], a minimum or a maximum as thp: the pressure of the head
        block of an EPM well, at segment bhp_segment of a DFM well
    :ivar bhp_segment: Segment (CV) of the BHP of a DFM well; None: the CV of its
        shallowest record with a WI > 0 when the control is applied (the
        top-perforation node)
    :ivar is_inj: Injector
    :ivar inj_composition: Injected composition of an injector, nc - 1 mole fractions
    :ivar inj_temp: Injection temperature [K] of a thermal injector
    :ivar pressure_tol: Margin [bar] beyond a THP or BHP limit before a well on its rate
        goes onto the limit
    :ivar rate_tol: Margin over the rate target, a fraction of it, before a well on a
        limit goes back onto its rate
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
        iface = well_control_iface  # rate types: 0 to NUMBER_OF_RATE_TYPES - 1
        if self.rate_type.value not in range(iface.NUMBER_OF_RATE_TYPES.value):
            raise ValueError(f"{self.rate_type} is not a rate control type")
        if self.pressure_tol < 0 or self.rate_tol < 0:
            raise ValueError(f"tolerances {self.pressure_tol}, {self.rate_tol} < 0")
        for value in (
            self.thp,
            self.bhp,
            self.inj_temp,
        ):  # numbers, checked before a change
            if value is not None:
                float(value)
        if self.inj_composition is not None:
            np.asarray(self.inj_composition, dtype=float)


class WellController:
    """
    Controls of the wells of DartsModel.set_well_control (``model.well_controller``).

    On every converged state of a timestep (:meth:`switch`), from the pressures and the
    wellhead rate (:meth:`rate`) of each well at that state:

    - a well on its rate that violates a limit (by more than its pressure_tol) goes onto
      it, at the most restrictive target of its violated limits for the pressure of its
      control: an EPM well at its BHP limit; a DFM well at its THP limit and, for its
      BHP limit, at the THP plus the BHP limit minus the BHP (the column's pressure
      difference of this state);
    - a well on a limit whose rate exceeds its target (by more than its rate_tol) goes
      back onto its rate;
    - a well switches at most once per timestep start t, so a repeated or cut timestep
      keeps its new control;
    - a well that stays on a limit takes the target of all its limits at this state
      for the next timestep, without a repeat.

    Before the assembly of each of the first
    ``NonlinearSolverSpec.well_target_iterations`` Newton iterations of a timestep, a
    DFM well on a limit with a BHP limit takes the target of all its limits with the
    column of the iterate (:meth:`follow`): its BHP misses the limit at the converged
    state by the change of the column after those iterations.

    The limits of a producer are minima and its rate is its production, those of an
    injector maxima and its injection. Stopped and shut wells do not switch. The
    controller owns the controls and engine constraints of the wells: a model changes
    them only through DartsModel.set_well_control, also in its run loop.

    :ivar controls: {name: WellControlSpec} of the wells
    :ivar mode: {name: 'shut', 'stop', 'rate' or 'limit'} of the wells after their start
    :ivar datum: {name: BHP segment of an open well's BHP limit (0 for an EPM well),
        else None}
    :ivar switched: {name: start [day] of the timestep at which the well last switched}
    :ivar applied: {name: the WellControlSpec last applied to the well}; a control set
        before the start of its well type waits in controls only
    """

    def __init__(self, model):
        self.model, self.started = model, set()
        self.controls, self.mode, self.datum = {}, {}, {}
        self.switched, self.open_wi, self.applied = {}, {}, {}

    def set(self, name: str, control: WellControlSpec):
        """Set the control of a well, applied at the :meth:`start` of its type, after it
        at once."""
        if self.started and self._well(name).ms_type in self.started:
            self.apply(name, control)
        else:
            self.controls[name] = control

    def start(self, ms_type: ms_well.MS_Type):
        """
        Apply the controls set so far to the wells of a type, and later ones at once.
        DartsModel.init starts the EPM wells before the engine initializes their blocks
        from their controls, and the DFM wells at its end, from the initial states of
        their pipes. With the EPM wells it also applies the controls of DFM wells that
        need no state (not shut, without a BHP limit), so that the engine initializes
        their wellheads from them too.
        """
        self.started.add(ms_type)
        for name, c in list(self.controls.items()):
            dfm = self._well(name).ms_type == DFM
            early = dfm and ms_type != DFM and c.status != "shut" and c.bhp is None
            if dfm == (ms_type == DFM) or early:
                self.apply(name, c)

    def rewind(self):
        """Put every well that switched onto a limit back onto its rate target and forget
        the switch times: DartsModel.reset calls it before the engine initializes, so a
        run from an initial state starts on the controls as given."""
        self.switched.clear()
        for name, c in self.applied.items():
            if (
                self.controls[name] is c
                and self.mode[name] == "limit"
                and c.rate is not None
            ):
                self._set(name, "rate", c.rate)

    def check(self):
        """Raise if an EPM well has no control: DartsModel.reset calls it before the
        engine initializes the blocks of the EPM wells from their controls."""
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
        Give a well a control and turn off its engine constraint. Shutting it zeroes the
        WIs of its records (darts.wells.set_connection_factors: both directions of their
        links in mesh.tran, well.perforations and, for a well of write_well,
        connections['cf']) and puts a DFM pipe at rest, with zero phase velocities,
        which DFMPipeModel does not evaluate; opening it, to any other status, restores
        the WIs it had when it was shut and starts a DFM pipe at rest
        (Pipe.reset_pipe_state). A well that switched from its rate target onto a limit
        stays there under an open control with a rate target and limits of the same
        well type (producer or injector), at the target that they need at the current
        state; any other well starts on the new rate target. A control that raises (an
        unknown well or phase, a THP or a BHP segment of an EPM well, an injected
        composition of other than nc - 1 entries, a BHP segment outside a DFM well, a BHP
        limit of a DFM well without a record with a WI > 0) leaves the well as it was.
        """
        w, mode, ph = self._well(name), self.mode.get(name), self.model.physics
        dfm = w.ms_type == DFM
        if not dfm and (c.thp is not None or c.bhp_segment is not None):
            raise ValueError(f"EPM well {name!r} takes no thp or bhp_segment")
        wi = self.open_wi[name] if mode == "shut" else [p[2] for p in w.perforations]
        if c.phase_name is not None and c.phase_name not in ph.phases:
            raise ValueError(f"no phase {c.phase_name!r} in {ph.phases}")
        z = c.inj_composition  # None: nc - 1 zeros (_set)
        if c.is_inj and z is not None and len(z) != ph.nc - 1:
            raise ValueError(f"inj_composition {z}: not nc - 1 = {ph.nc - 1} entries")
        has_bhp = c.status == "open" and c.bhp is not None
        datum = (self._datum(w, c.bhp_segment, wi) if dfm else 0) if has_bhp else None
        if c.status == "shut" and mode != "shut":
            set_connection_factors(self.model, name, scale=0.0)
            self.open_wi[name] = wi
            if dfm:  # the pipe at rest: a velocity per phase and interface, 2 blocks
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
        if c.status != "open":  # a shut DFM wellhead holds its pressure: a pipe at rest
            held = self.pressure(name) if dfm and c.status == "shut" else 0.0
            return self._set(name, c.status, held)
        if c.rate is None:  # on its limits from the start
            target = c.thp if c.thp is not None else self._limit_target(name, True)
        else:  # on its rate, unless it switched onto a limit, where it stays
            stay = mode == "limit" and prev is not None and prev.rate is not None
            stay = stay and prev.is_inj == c.is_inj
            target = self._limit_target(name, True) if stay else None
        if target is None:
            self._set(name, "rate", c.rate)
        else:
            self._set(name, "limit", target)

    def switch(self, t: float, failed: bool = False) -> bool:
        """
        Apply the rules of the class to the wells at the converged state of the timestep
        that starts at t [day]; at the last iterate of a failed attempt (failed) only
        the first rule, onto a violated limit.

        :return: Whether a well switched, which fails the attempt
        """
        switched = []
        for name, c in self.applied.items():
            mode = self.mode.get(name)
            if mode not in ("rate", "limit") or self.switched.get(name) == t:
                continue
            if failed and mode == "limit":  # no converged rate or column to act on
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
        Before the assembly of one of the first Newton iterations of a timestep: a DFM
        well on a limit with a BHP limit takes the target of all its limits at the
        current iterate, its BHP limit with the column of the iterate (NUPCOL of
        Eclipse).
        """
        for name, c in self.applied.items():
            if c.bhp is None or self.mode.get(name) != "limit":
                continue
            if self._well(name).ms_type == DFM:  # an EPM well's BHP is its control
                self._set(name, "limit", self._limit_target(name, True))

    def pressure(self, name: str, segment: int = 0) -> float:
        """
        Pressure [bar] at the node of a segment of a well: at 0, the block of its
        control, a DFM well's THP and an EPM well's BHP; down the well the CVs of a DFM
        well and the body blocks of an EPM well.
        """
        w = self._well(name)
        dfm = w.ms_type == DFM
        n = w.num_segments if dfm else w.well_bottom_idx - w.well_head_idx + 1
        if not 0 <= segment < n:
            raise IndexError(f"well {name!r} has segments 0 to {n - 1}")
        return float(self._state(w.well_head_idx + segment)[0])

    def rate(self, name: str) -> float:
        """
        Wellhead rate of a well at the last assembly, the quantity of the engine's rate
        control: the rate operators of its rate_type and phase at the state of segment 1
        (producer) or 0 (injector), from physics.well_ctrl_itor, times the flow into
        segment 0: for an EPM well the pressure of segment 0 minus that of segment 1
        times the transmissibility of their link, for a DFM well the phase velocities
        across interface 0 times the pipe area; in the units of its rate target, > 0
        into the well at the wellhead and < 0 out of it.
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
        """Put a well in a mode under the control of target: its rate target ('rate'),
        a pressure [bar] ('limit', 'shut' of a DFM well) or a mass rate of 0 ('stop',
        'shut' of an EPM well). A stopped or shut wellhead takes the rows of a producer:
        the state of segment 1."""
        c, w, wci, ph = (
            self.controls[name],
            self._well(name),
            well_control_iface,
            self.model.physics,
        )
        held = mode == "limit" or (mode == "shut" and w.ms_type == DFM)  # a pressure
        kind = c.rate_type if mode == "rate" else wci.BHP if held else wci.MASS_RATE
        self.mode[name] = mode
        is_inj = c.is_inj and mode in ("rate", "limit")
        z = c.inj_composition if c.inj_composition is not None else np.zeros(ph.nc - 1)
        temp = c.inj_temp if c.inj_temp is not None else 0.0
        if kind == wci.BHP:
            w.control.set_bhp_control(is_inj, target, value_vector(z), temp)
        else:  # the engine's rate target: > 0 for an injector, < 0 for a producer
            phase = (
                ph.phases.index(c.phase_name)
                if mode == "rate" and c.phase_name is not None
                else None
            )
            q = np.abs(target) if is_inj else -np.abs(target)
            w.control.set_rate_control(is_inj, kind, phase, q, value_vector(z), temp)

    def _limit_target(self, name, limited):
        """Target [bar] for the pressure of the control of a well (an EPM well's BHP, a
        DFM well's THP) of its violated limits at the current state, of all its limits
        if it is on a limit (limited): the most restrictive, or None."""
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
        """BHP segment of a DFM well: segment (0 to num_segments - 1), else the CV of
        its shallowest record with an open WI (wi, one per record) > 0."""
        if segment is not None:
            if 0 <= segment < w.num_segments:
                return segment
            raise IndexError(f"well {w.name!r} has segments 0 to {w.num_segments - 1}")
        # record (i_w, cell, WI, WID) links block well_body_idx + i_w, CV i_w + 1, to cell
        cvs = [p[0] + 1 for p, x in zip(w.perforations, wi, strict=True) if x > 0]
        if not cvs:
            raise ValueError(f"well {w.name!r} has no record with a WI > 0 for its BHP")
        depth = np.asarray(self.model.reservoir.mesh.depth)
        return min(cvs, key=lambda s: depth[w.well_head_idx + s])

    def _state(self, block):
        """The flow unknowns of an engine block, pressure first, as the engine lays them
        out (from P_VAR in the blocks of the poromechanics engines)."""
        e, n_vars = self.model.physics.engine, self.model.physics.n_vars
        x = np.asarray(e.X)
        size = x.size // self.model.reservoir.mesh.n_blocks  # unknowns per block
        start = block * size + getattr(e, "P_VAR", 0)
        return x[start : start + n_vars]

    def _well(self, name):
        """The ms_well of a name."""
        w = next((w for w in self.model.reservoir.wells if w.name == name), None)
        if w is None:
            raise ValueError(f"no well {name!r}")
        return w
