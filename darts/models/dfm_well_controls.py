"""
Wellhead controls and limits of DFM wells, checked on converged states.

A DFM well (``ms_well.MS_Type.DFM``) takes one control at its wellhead, segment 0: the
pressure at the node of segment 0, its THP (control type BHP), or a rate across the
interface between segments 0 and 1 (the rate control types of ``well_control_iface``).
The engine checks no constraints of DFM wells, so :class:`DFMWellController` holds the
status, rate target and THP and BHP limits of the wells given to
:meth:`DFMPipeModel.set_dfm_well_control
<darts.models.dfm_pipe_model.DFMPipeModel.set_dfm_well_control>` and switches their
controls on converged states; the nonlinear solver then repeats the timestep with the
same dt (``NonlinearSolverSpec.max_control_repeats``).
"""

from dataclasses import dataclass

import numpy as np

from darts.engines import ms_well, value_vector, well_control_iface
from darts.nonlinear_solvers.base import write_to_log
from darts.wells import set_connection_factors


@dataclass(kw_only=True)
class DFMWellControl:
    """
    Control of a DFM well: the keyword arguments of DFMPipeModel.set_dfm_well_control.

    :ivar status: 'open'; 'stop': the wellhead closed (a mass rate of 0) and the records
        open, so the pipe can carry cross-flow between them (Eclipse STOP); 'shut': the
        records closed (WIs 0), the pipe at rest and the wellhead held at its pressure
        (Eclipse SHUT)
    :ivar rate: Rate target, the production of a producer or the injection of an
        injector, in the units of the rate operators of rate_type in
        ``physics.well_ctrl_operators``; None: no target, the well flows on its THP
    :ivar rate_type: Rate control type of ``well_control_iface``
    :ivar phase_name: Phase of the rate; None: the total rate
    :ivar thp: THP limit [bar], the pressure at the node of segment 0: a minimum of a
        producer, a maximum of an injector; without a rate target, the THP control
    :ivar bhp: BHP limit [bar] at segment bhp_segment, a minimum or a maximum as thp
    :ivar bhp_segment: Segment (CV) of the BHP; None: the CV of the shallowest record
        with a WI > 0 when the control is applied (the top-perforation node)
    :ivar is_inj: Injector
    :ivar inj_composition: Injected composition of an injector, nc - 1 mole fractions
    :ivar inj_temp: Injection temperature [K] of a thermal injector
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

    def __post_init__(self):
        if self.status not in ("open", "stop", "shut"):
            raise ValueError(f"status {self.status!r} is not 'open', 'stop' or 'shut'")
        if self.status == "open" and self.rate is None and self.thp is None:
            raise ValueError("an open DFM well needs a rate target or a THP")
        if self.rate is not None and self.rate < 0:
            raise ValueError(f"rate {self.rate} < 0: give the production or injection")
        iface = well_control_iface  # rate types: 0 to NUMBER_OF_RATE_TYPES - 1
        if self.rate_type.value not in range(iface.NUMBER_OF_RATE_TYPES.value):
            raise ValueError(f"{self.rate_type} is not a rate control type")


class DFMWellController:
    """
    Controls of the DFM wells of a DFMPipeModel (``model.dfm_controller``), set by
    DFMPipeModel.set_dfm_well_control.

    On every converged state of a timestep (:meth:`switch`), from the THP, the BHP at the
    BHP segment and the wellhead rate (:meth:`rate`) of each well at that state:

    - a well on its rate that violates a limit goes onto it: a THP control at the most
      restrictive THP target of its violated limits, the THP limit itself and, for the
      BHP limit, the THP plus the BHP limit minus the BHP (the column's pressure
      difference of this state, so the BHP limit holds with a lag of one converged
      state);
    - a well on a limit whose rate exceeds its target goes back onto its rate;
    - a well switches at most once per timestep start t, so a repeated or cut timestep
      keeps its new control;
    - a well that stays on a limit takes the THP target of all its limits at this state
      for the next timestep, without a repeat.

    The limits of a producer are minima and its rate is its production, those of an
    injector maxima and its injection. Stopped and shut wells do not switch. The
    controller owns the controls of its wells: a model must not set them otherwise, e.g.
    in its run_timestep.

    :ivar controls: {name: DFMWellControl} of the wells
    :ivar mode: {name: 'shut', 'stop', 'rate' or 'limit'} of the wells after init()
    :ivar datum: {name: BHP segment of an open well's BHP limit, else None}
    :ivar switched: {name: start [day] of the timestep at which the well last switched}
    """

    def __init__(self, model):
        self.model, self.started = model, False
        self.controls, self.mode, self.datum = {}, {}, {}
        self.switched, self.open_wi = {}, {}

    def set(self, name: str, control: DFMWellControl):
        """Set the control of a well: at once after :meth:`start`, else at start()."""
        if self.started:
            self.apply(name, control)
        else:
            self.controls[name] = control

    def start(self):
        """Apply the controls set so far, and later ones at once (end of init())."""
        self.started = True
        for name, control in self.controls.items():
            self.apply(name, control)

    def apply(self, name: str, c: DFMWellControl):
        """
        Give a well a control. Shutting it zeroes the WIs of its records
        (darts.wells.set_connection_factors: both directions of their links in mesh.tran,
        well.perforations and, for a well of write_well, connections['cf']) and puts its
        pipe at rest, with zero phase velocities, which DFMPipeModel does not evaluate;
        opening it, to any other status, restores the WIs it had when it was shut and
        starts its pipe at rest (Pipe.reset_pipe_state). A well on a limit stays there
        under an open control with a rate target and limits, at the THP target that they
        need at the current state. A control that raises (an unknown well or phase, an
        injected composition of other than nc - 1 entries, a BHP segment outside the
        well, a BHP limit without a record with a WI > 0) leaves the well as it was.
        """
        w, mode, ph = self._well(name), self.mode.get(name), self.model.physics
        wi = self.open_wi[name] if mode == "shut" else [p[2] for p in w.perforations]
        if c.phase_name is not None and c.phase_name not in ph.phases:
            raise ValueError(f"no phase {c.phase_name!r} in {ph.phases}")
        z = c.inj_composition  # None: nc - 1 zeros (physics.set_well_controls)
        if c.is_inj and z is not None and len(z) != ph.nc - 1:
            raise ValueError(f"inj_composition {z}: not nc - 1 = {ph.nc - 1} entries")
        has_bhp = c.status == "open" and c.bhp is not None
        datum = self._datum(w, c.bhp_segment, wi) if has_bhp else None
        if c.status == "shut" and mode != "shut":
            set_connection_factors(self.model, name, scale=0.0)
            self.open_wi[name] = wi
            n = (w.num_segments - 1) * ph.nph  # a velocity per phase and interface
            w.phases_vels = value_vector(np.zeros(n))
            w.phases_vels_ders = value_vector(np.zeros(2 * n * ph.n_vars))  # 2 blocks
        elif c.status != "shut" and mode == "shut":
            set_connection_factors(self.model, name, cf=wi)
            del self.open_wi[name]
            self.model.wells[name].reset_pipe_state()
        self.controls[name], self.datum[name] = c, datum
        if c.status == "shut":
            return self._set(name, "shut", self.pressure(name))
        if c.status == "stop":
            return self._set(name, "stop", 0.0)
        target = c.thp if c.rate is None else None
        if mode == "limit" and c.rate is not None:
            target = self._limit_target(name, limited=True)
        if target is None:
            self._set(name, "rate", c.rate)
        else:
            self._set(name, "limit", target)

    def switch(self, t: float) -> bool:
        """
        Apply the rules of the class to the wells at the converged state of the timestep
        that starts at t [day].

        :return: Whether a well switched, which fails the attempt
        """
        switched = []
        for name, c in self.controls.items():
            mode = self.mode.get(name)
            if mode not in ("rate", "limit") or self.switched.get(name) == t:
                continue
            new, target = "limit", self._limit_target(name, limited=mode == "limit")
            if mode == "limit" and c.rate is not None:
                if (1 if c.is_inj else -1) * self.rate(name) > c.rate:
                    new, target = "rate", c.rate
            if target is None:
                continue
            self._set(name, new, target)
            if new != mode:
                switched.append(name)
                write_to_log(f"Well {name} switched to {new} {target:g} at T = {t:g}\n")
        self.switched |= dict.fromkeys(switched, t)
        return bool(switched)

    def pressure(self, name: str, segment: int = 0) -> float:
        """Pressure [bar] at the node of a segment (CV) of a DFM well; 0: its THP."""
        w, x = self._well(name), np.asarray(self.model.physics.engine.X)
        if not 0 <= segment < w.num_segments:
            raise IndexError(f"well {name!r} has segments 0 to {w.num_segments - 1}")
        return float(x[(w.well_head_idx + segment) * self.model.physics.n_vars])

    def rate(self, name: str) -> float:
        """
        Wellhead rate of a well at the last assembly, the quantity of the engine's rate
        control: the rate operators of its rate_type and phase at the state of segment 1
        (producer) or 0 (injector), from physics.well_ctrl_itor, times the phase
        velocities across interface 0 times the pipe area; in the units of its rate
        target, > 0 into the well at the wellhead and < 0 out of it.
        """
        c, w, ph = self.controls[name], self._well(name), self.model.physics
        block = w.well_head_idx + (0 if c.is_inj else 1)
        x = np.asarray(ph.engine.X)[block * ph.n_vars : (block + 1) * ph.n_vars]
        state = value_vector(np.r_[x, w.Xhistory_well_default])  # history axes, if any
        ops = value_vector(np.zeros(ph.n_well_ctrl_itor_ops))
        ph.well_ctrl_itor.evaluate(state, ops)
        k = ph.well_ctrl_operators.dfm_rate_ctrl_ops_offset + c.rate_type.value * ph.nph
        v = np.asarray(w.phases_vels).reshape(ph.nph, -1)[:, 0]
        q = np.asarray(ops)[k : k + ph.nph] * v * w.well_transmissibility
        if c.phase_name is not None:
            q = q[ph.phases.index(c.phase_name)]
        return float(np.sum(q))

    def _set(self, name, mode, target):
        """Put a well in a mode under the control of target: its rate target ('rate'), a
        THP [bar] ('limit', 'shut') or a mass rate of 0 ('stop'). A stopped or shut
        wellhead takes the rows of a producer: the state of segment 1."""
        c, iface, self.mode[name] = self.controls[name], well_control_iface, mode
        kind = dict(rate=c.rate_type, stop=iface.MASS_RATE).get(mode, iface.BHP)
        self.model.physics.set_well_controls(
            wctrl=self._well(name).control,
            control_type=kind,
            is_inj=c.is_inj and mode in ("rate", "limit"),
            target=target,
            phase_name=c.phase_name if mode == "rate" else None,
            inj_composition=c.inj_composition,
            inj_temp=c.inj_temp,
        )

    def _limit_target(self, name, limited):
        """THP target [bar] of the violated limits of a well at the current state, of all
        its limits if it is on a limit (limited): the most restrictive, or None."""
        c, thp, need = self.controls[name], self.pressure(name), []
        bhp = None if c.bhp is None else self.pressure(name, self.datum[name])
        sign = 1 if c.is_inj else -1
        if c.thp is not None and (limited or sign * (thp - c.thp) > 0):
            need.append(c.thp)
        if bhp is not None and (limited or sign * (bhp - c.bhp) > 0):
            need.append(thp + c.bhp - bhp)
        return (min if c.is_inj else max)(need, default=None)

    def _datum(self, w, segment, wi):
        """BHP segment of a well: segment (0 to num_segments - 1), else the CV of its
        shallowest record with an open WI (wi, one per record) > 0."""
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

    def _well(self, name):
        """The DFM ms_well of a name."""
        w = next((w for w in self.model.reservoir.wells if w.name == name), None)
        if w is None or w.ms_type != ms_well.MS_Type.DFM:
            raise ValueError(f"no DFM well {name!r}")
        return w
