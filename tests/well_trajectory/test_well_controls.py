"""
Controls and limits of wells (DartsModel.set_well_control): the switching rules, the default BHP segment and the
rate of WellController on fake models of DFM and EPM wells; DFM producers and injectors of the PipeWater box of
test_physics in steps of 10 s: a THP limit, the switch back onto the rate, the rate as the engine's, the BHP limit
through the THP, a stopped and a shut and reopened well, also one of add_well and add_perforation; EPM producers and
injectors of add_well and add_perforation in the water box of test_physics.Model in steps of 86.4 s: a BHP limit and
back, the rate as the engine's, a shut, reopened and stopped well, and the engine constraint off. The PipeWater box's
static wellhead pressure is about 97.3 bar; a producer of 5000 kmol/day draws it to about 96.9 bar, an injector of
5000 kmol/day raises it to about 97.7 bar.
"""

from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest

from darts.engines import ms_well, value_vector, well_control_iface
from darts.models.well_controls import WellController, WellControlSpec

from .conftest import *
from .test_physics import Model, PipeWater, StaticPipe, fluxes, link, well, well_links

BHP, RATE = well_control_iface.BHP, well_control_iface.MOLAR_RATE
DT = 10 / 86400  # [day]


# --- the rules on a fake model ------------------------------------------------------------------------------------


def fake_controller(monkeypatch, ms_type):
    """A started WellController of one well P of ms_type on blocks 2 (wellhead), 3 and 4 beside cells 0 and 1, two
    components and two variables per block (pressure first), with records on block 3 (CV 1 of a DFM well; WI 0, the
    shallower) and block 4 (CV 2; WI 5) and no engine constraint: the controls it sets on the engine control of the
    well in .log (type, target, injector; a rate target as the engine takes it, > 0 for an injector, < 0 for a
    producer, times -1 for a producer), darts.wells.set_connection_factors replaced by .cf and its wellhead rate .q;
    a DFM well's pipe in model.wells."""
    log, depth = [], np.array([1000.0, 990.0, 100.0, 990.0, 1000.0])
    bhp = lambda inj, target, z, temp: log.append((BHP, target, inj))
    rate = lambda inj, kind, phase, q, z, temp: log.append(
        (kind, q if inj else -q, inj)
    )
    control = SimpleNamespace(set_bhp_control=bhp, set_rate_control=rate)
    physics = SimpleNamespace(nc=2, n_vars=2, nph=2)
    physics.engine = SimpleNamespace(X=np.zeros(10))
    none = SimpleNamespace(get_well_control_type=lambda: well_control_iface.NONE)
    w = SimpleNamespace(name="P", ms_type=ms_type, control=control, constraint=none)
    w.well_head_idx, w.well_body_idx, w.well_bottom_idx, w.num_segments = 2, 3, 4, 3
    w.perforations = [(0, 1, 0.0, 0.0), (1, 0, 5.0, 0.0)]
    res = SimpleNamespace(mesh=SimpleNamespace(depth=depth, n_blocks=5), wells=[w])
    dfm = ms_type == ms_well.MS_Type.DFM
    pipes = {"P": SimpleNamespace(reset_pipe_state=mock.Mock())} if dfm else {}
    c = WellController(SimpleNamespace(physics=physics, reservoir=res, wells=pipes))
    c.start(ms_type)
    c.log, c.cf, c.q = log, mock.Mock(), 0.0
    monkeypatch.setattr("darts.models.well_controls.set_connection_factors", c.cf)
    c.rate = lambda name: c.q
    return c


@pytest.fixture
def ctl(monkeypatch):
    """fake_controller of a DFM well."""
    return fake_controller(monkeypatch, ms_well.MS_Type.DFM)


@pytest.fixture
def epm(monkeypatch):
    """fake_controller of an EPM well, its BHP at its head block (X[4])."""
    return fake_controller(monkeypatch, ms_well.MS_Type.EPM)


def attempt(ctl, thp, bhp, q, t):
    """A converged state at the timestep start t [day]: THP thp and BHP bhp at CV 2 [bar], wellhead rate q. Returns
    whether a well switched and the controls set."""
    x, n = ctl.model.physics.engine.X, len(ctl.log)
    x[[4, 8]], ctl.q = (thp, bhp), q
    return ctl.switch(t), ctl.log[n:]


def test_controller_rate_and_limits(ctl):
    """A producer on its rate goes onto a violated limit once per timestep start, its BHP limit (at its shallowest
    record with a WI) at the THP that holds it with the column of that state, stays there under a new interval's
    control and goes back onto its rate when that exceeds the target; shut, its WIs are zeroed and its pipe rests,
    opened, its WIs come back and its pipe is reset (the rules of the testbench's DFMProducers)."""
    w, pipe = ctl.model.reservoir.wells[0], ctl.model.wells["P"]
    ctl.model.physics.engine.X[4] = 50.0
    ctl.set("P", WellControlSpec(status="shut"))
    ctl.cf.assert_called_once_with(ctl.model, "P", scale=0.0)
    assert ctl.log == [(BHP, 50.0, False)] and ctl.mode == {"P": "shut"}  # held
    assert np.asarray(w.phases_vels).tolist() == [0.0] * 4
    assert np.asarray(w.phases_vels_ders).tolist() == [0.0] * 16
    limits = dict(rate=100.0, thp=15.0, bhp=200.0)
    ctl.set("P", WellControlSpec(**limits))
    ctl.cf.assert_called_with(ctl.model, "P", cf=[0.0, 5.0])
    pipe.reset_pipe_state.assert_called_once()
    assert (ctl.mode["P"], ctl.datum["P"]) == ("rate", 2)
    assert ctl.log[-1] == (RATE, 100.0, False)
    assert attempt(ctl, 40.0, 250.0, -90.0, 0.0) == (False, [])  # within the limits
    # below the THP limit: the step is repeated, without a second switch
    assert attempt(ctl, 10.0, 250.0, -100.0, 1.0) == (True, [(BHP, 15.0, False)])
    assert attempt(ctl, 15.0, 245.0, -87.5, 1.0) == (False, [])
    # below the BHP limit: the THP up by its violation, for the next step
    assert attempt(ctl, 15.0, 190.0, -75.0, 2.0) == (False, [(BHP, 25.0, False)])
    ctl.set("P", WellControlSpec(**limits))  # a new interval: on its limit
    assert (ctl.mode["P"], ctl.log[-1]) == ("limit", (BHP, 25.0, False))
    # its rate over the target: back onto it, once
    assert attempt(ctl, 25.0, 200.0, -110.0, 3.0) == (True, [(RATE, 100.0, False)])
    assert attempt(ctl, 30.0, 210.0, -110.0, 3.0) == (False, [])
    assert ctl.switched == {"P": 3.0}
    ctl.set("P", WellControlSpec(status="shut"))
    ctl.cf.assert_called_with(ctl.model, "P", scale=0.0)
    assert (ctl.mode["P"], ctl.log[-1]) == ("shut", (BHP, 30.0, False))


def test_controller_stop(ctl):
    """A stopped well: its records open and its wellhead closed, a mass rate of 0 with the rows of a producer (an
    injector too), without switching; an open control reopens its wellhead only."""
    ctl.set("P", WellControlSpec(status="shut"))
    ctl.set("P", WellControlSpec(status="stop", is_inj=True))
    assert (ctl.cf.call_count, ctl.mode["P"]) == (2, "stop")
    assert ctl.log[-1] == (well_control_iface.MASS_RATE, 0.0, False)
    ctl.model.wells["P"].reset_pipe_state.assert_called_once()
    assert attempt(ctl, 10.0, 20.0, 0.0, 0.0) == (False, [])  # below both limits
    ctl.set("P", WellControlSpec(rate=100.0, thp=15.0))
    assert (ctl.cf.call_count, ctl.mode["P"]) == (2, "rate")


def test_controller_thp_control(ctl):
    """Without a rate target a producer flows on its THP from the start, which its BHP limit raises, and never goes
    onto a rate."""
    ctl.set("P", WellControlSpec(thp=40.0, bhp=200.0))
    assert (ctl.mode["P"], ctl.log[-1]) == ("limit", (BHP, 40.0, False))
    assert attempt(ctl, 40.0, 250.0, -110.0, 0.0) == (False, [(BHP, 40.0, False)])
    assert attempt(ctl, 40.0, 190.0, -110.0, 1.0) == (False, [(BHP, 50.0, False)])


def test_controller_injector(ctl):
    """The mirror of a producer: an injector's limits are maxima, its rate is its injection: above its THP limit it
    goes onto it, its BHP limit lowers the THP, and an injection over its target takes it back onto its rate."""
    inj = dict(is_inj=True, inj_composition=[0.5])
    ctl.set("P", WellControlSpec(rate=100.0, thp=300.0, bhp=350.0, **inj))
    assert ctl.log[-1] == (RATE, 100.0, True)
    assert attempt(ctl, 290.0, 340.0, 100.0, 0.0) == (False, [])
    assert attempt(ctl, 310.0, 340.0, 100.0, 1.0) == (True, [(BHP, 300.0, True)])
    assert attempt(ctl, 300.0, 355.0, 90.0, 2.0) == (False, [(BHP, 295.0, True)])
    assert attempt(ctl, 295.0, 350.0, 120.0, 3.0) == (True, [(RATE, 100.0, True)])


@pytest.mark.parametrize("order", [1, -1])
@pytest.mark.parametrize("raised, datum", [(3, 1), (4, 2)])
def test_controller_datum(ctl, order, raised, datum):
    """The default BHP segment is the CV of the shallowest record with a WI > 0 by depth, in either record order:
    the CV whose block is raised, e.g. CV 2 of a well that turns upwards."""
    res = ctl.model.reservoir
    res.mesh.depth[raised] = 980.0  # the block of CV raised - 2 above the other
    res.wells[0].perforations = [(0, 1, 3.0, 0.0), (1, 0, 5.0, 0.0)][::order]
    ctl.set("P", WellControlSpec(rate=1.0, bhp=1.0))
    assert ctl.datum["P"] == datum


@pytest.mark.parametrize("phase", ["G", "L", None])
@pytest.mark.parametrize("inj", [False, True])
@pytest.mark.parametrize("dfm", [True, False])
def test_rate_formula(dfm, inj, phase):
    """rate(): the rate operators of rate_type at the state of segment 1 (producer) or the wellhead (injector) times
    the flow into the wellhead, of phase_name or summed over the phases: for a DFM well the phase velocities across
    interface 0 times the pipe area, for an EPM well the wellhead pressure minus that of segment 1 times the link's
    transmissibility; here operator i is (i + 1) times the pressure, 20 bar at segment 1 and 10 at the wellhead, and
    G and L cross interface 0 of the pipe at 1 and 3."""

    def evaluate(x, ops):
        for i in range(len(ops)):
            ops[i] = (i + 1) * x[0]

    ph = SimpleNamespace(n_vars=3, nph=2, phases=["G", "L"], n_well_ctrl_itor_ops=12)
    ph.engine = SimpleNamespace(X=[10.0, 0.5, 1.0, 20.0, 0.5, 1.0])  # p, z, T
    ph.well_ctrl_itor = SimpleNamespace(evaluate=evaluate)
    offsets = dict(epm_rate_ctrl_ops_offset=0, dfm_rate_ctrl_ops_offset=4)
    ph.well_ctrl_operators = SimpleNamespace(**offsets)
    kind = ms_well.MS_Type.DFM if dfm else ms_well.MS_Type.EPM
    w = SimpleNamespace(name="P", ms_type=kind, well_head_idx=0, well_body_idx=1)
    w.Xhistory_well_default, w.well_transmissibility = [], 0.5  # pipe area, link
    w.phases_vels = [1.0, 7.0, 3.0, 9.0]  # G, L (phase-major) across interfaces 0, 1
    res = SimpleNamespace(wells=[w], mesh=SimpleNamespace(n_blocks=2))
    kw = dict(rate_type=well_control_iface.MASS_RATE, phase_name=phase, is_inj=inj)
    c = WellController(SimpleNamespace(physics=ph, reservoir=res))
    c.controls["P"] = c.applied["P"] = WellControlSpec(rate=1.0, **kw)  # as applied
    if dfm:  # operators 6 (G), 7 (L) of MASS_RATE
        q = {"G": 7 * 1.0, "L": 8 * 3.0, None: 7 * 1.0 + 8 * 3.0}[phase]
    else:  # operators 2 (G), 3 (L), across 10 - 20 bar
        q = {"G": 3, "L": 4, None: 7}[phase] * (10.0 - 20.0)
    assert c.rate("P") == 0.5 * (10.0 if inj else 20.0) * q


def test_controller_epm(epm):
    """An EPM well without a rate is on its BHP limit, the pressure of its head block, from the start, without reading
    the state; under a rate target and the limit it starts on its rate, goes onto its limit when its BHP falls below
    it, once per timestep start, and stays there under a new rate target of a producer, goes back onto its rate when
    that exceeds the target and onto the limit again, where it stays; as an injector it starts on its rate; shut, its
    WIs are zeroed under a mass rate of 0 (it has no pipe to rest), opened, they come back; a THP or a BHP segment
    raises."""
    x, mass = epm.model.physics.engine.X, well_control_iface.MASS_RATE
    epm.model.physics.engine.X = None  # before the engine is initialized
    epm.set("P", WellControlSpec(bhp=200.0))
    assert (epm.mode["P"], epm.datum["P"]) == ("limit", 0)
    assert epm.log == [(BHP, 200.0, False)]
    epm.model.physics.engine.X = x
    epm.set("P", WellControlSpec(rate=100.0, bhp=200.0))
    assert (epm.mode["P"], epm.log[-1]) == ("rate", (RATE, 100.0, False))
    assert attempt(epm, 190.0, 0.0, -100.0, 0.0) == (True, [(BHP, 200.0, False)])
    assert attempt(epm, 210.0, 0.0, -110.0, 0.0) == (False, [])  # switched at 0 already
    epm.set("P", WellControlSpec(rate=120.0, bhp=200.0))  # a new interval: on its limit
    assert (epm.mode["P"], epm.log[-1]) == ("limit", (BHP, 200.0, False))
    assert attempt(epm, 210.0, 0.0, -130.0, 1.0) == (True, [(RATE, 120.0, False)])
    assert attempt(epm, 190.0, 0.0, -100.0, 2.0) == (True, [(BHP, 200.0, False)])
    assert attempt(epm, 200.0, 0.0, -90.0, 3.0) == (False, [(BHP, 200.0, False)])
    epm.set(
        "P", WellControlSpec(rate=50.0, bhp=300.0, is_inj=True, inj_composition=[0.0])
    )
    assert (epm.mode["P"], epm.log[-1]) == ("rate", (RATE, 50.0, True))
    epm.set("P", WellControlSpec(status="shut"))
    epm.cf.assert_called_once_with(epm.model, "P", scale=0.0)
    assert (epm.mode["P"], epm.log[-1]) == ("shut", (mass, 0.0, False))
    epm.set("P", WellControlSpec(rate=100.0))
    epm.cf.assert_called_with(epm.model, "P", cf=[0.0, 5.0])
    assert (epm.mode["P"], epm.log[-1]) == ("rate", (RATE, 100.0, False))
    for kw in dict(thp=1.0), dict(bhp=1.0, bhp_segment=1):
        with pytest.raises(ValueError, match="takes no thp or bhp_segment"):
            epm.set("P", WellControlSpec(**kw))


def test_controller_tolerances(epm):
    """A BHP within pressure_tol beyond the limit keeps a well on its rate, one further beyond takes it onto the limit;
    a rate within rate_tol over the target keeps it there, a larger one takes it back onto its rate."""
    tolerances = dict(pressure_tol=0.1, rate_tol=1e-3)
    epm.set("P", WellControlSpec(rate=100.0, bhp=200.0, **tolerances))
    assert attempt(epm, 199.95, 0.0, -100.0, 0.0) == (False, [])
    assert attempt(epm, 199.85, 0.0, -100.0, 1.0) == (True, [(BHP, 200.0, False)])
    assert attempt(epm, 200.0, 0.0, -100.05, 2.0) == (False, [(BHP, 200.0, False)])
    assert attempt(epm, 200.0, 0.0, -100.2, 3.0) == (True, [(RATE, 100.0, False)])


def test_controller_failed_attempt(epm):
    """On the last iterate of a failed attempt a well on its rate goes onto a violated limit, once per timestep start;
    a well on its limit neither goes back onto its rate nor takes a new target there."""
    epm.set("P", WellControlSpec(rate=100.0, bhp=200.0))
    epm.model.physics.engine.X[4], epm.q = 150.0, -100.0
    assert (epm.switch(0.0, failed=True), epm.log[-1]) == (True, (BHP, 200.0, False))
    epm.model.physics.engine.X[4], epm.q, n = 210.0, -150.0, len(epm.log)
    assert (epm.switch(1.0, failed=True), len(epm.log)) == (False, n)
    assert epm.switch(1.0) and epm.log[-1] == (RATE, 100.0, False)  # converged


def test_controller_follow(ctl, epm):
    """Before an assembly, a DFM well on its BHP limit takes the THP target of the column of the iterate; a well on
    its rate and an EPM well, whose BHP is its control, keep their targets."""
    x = ctl.model.physics.engine.X
    x[[4, 8]] = 40.0, 190.0
    ctl.set("P", WellControlSpec(rate=100.0, bhp=200.0))
    n = len(ctl.log)
    ctl.follow()
    assert len(ctl.log) == n  # on its rate
    ctl.set("P", WellControlSpec(bhp=200.0))
    assert ctl.log[-1] == (BHP, 50.0, False)
    x[[4, 8]] = 50.0, 199.0  # the iterate: 1 bar short of the limit
    ctl.follow()
    assert ctl.log[-1] == (BHP, 51.0, False)
    epm.set("P", WellControlSpec(bhp=200.0))
    epm.follow()
    assert epm.log == [(BHP, 200.0, False)]


def test_controller_starts_by_type(epm):
    """The control of a well waits for the start of its type: DartsModel.init starts the EPM wells before the engine
    initializes their blocks and the DFM wells at its end; after that, a control takes effect at once."""
    d = SimpleNamespace(**vars(epm.model.reservoir.wells[0]))
    d.name, d.ms_type = "D", ms_well.MS_Type.DFM
    epm.model.reservoir.wells.append(d)
    epm.set("D", WellControlSpec(rate=1.0))
    assert ("D" in epm.controls, "D" in epm.mode, epm.log) == (True, False, [])
    epm.start(ms_well.MS_Type.DFM)
    epm.set("D", WellControlSpec(rate=2.0))
    assert epm.mode["D"] == "rate"
    assert epm.log == [(RATE, 1.0, False), (RATE, 2.0, False)]


def test_controller_starts_dfm_early(monkeypatch):
    """The EPM start, before the engine initializes the blocks, also applies the control of a DFM well that needs no
    state (on a rate or a THP, or stopped), so that the engine initializes its wellhead from it; a shut DFM well and one
    with a BHP limit wait for the DFM start at the end of DartsModel.init."""
    ctl = fake_controller(monkeypatch, ms_well.MS_Type.DFM)
    specs = [(dict(rate=1.0), True), (dict(thp=10.0), True), (dict(status="stop"), True),
             (dict(status="shut"), False), (dict(rate=1.0, bhp=200.0), False)]  # fmt: skip
    for spec, early in specs:
        ctl.started.clear(), ctl.mode.clear()
        ctl.controls = {"P": WellControlSpec(**spec)}
        ctl.start(ms_well.MS_Type.EPM)
        assert ("P" in ctl.mode) == early, spec


def test_controller_queued_after_early_dfm_start(monkeypatch):
    """A rate target set after the early start of a DFM well on its THP, before the DFM start, waits for that start and
    then takes the well onto its rate: the well was on a THP control, not switched onto a limit."""
    ctl = fake_controller(monkeypatch, ms_well.MS_Type.DFM)
    ctl.started.clear(), ctl.mode.clear()
    ctl.controls = {"P": WellControlSpec(thp=10.0)}
    ctl.start(ms_well.MS_Type.EPM)
    ctl.set("P", WellControlSpec(rate=100.0, thp=10.0))
    assert (ctl.mode["P"], ctl.log[-1]) == ("limit", (BHP, 10.0, False))  # queued
    ctl.start(ms_well.MS_Type.DFM)
    assert (ctl.mode["P"], ctl.log[-1]) == ("rate", (RATE, 100.0, False))


def test_controller_bhp_only_dfm(ctl):
    """A DFM well with a BHP limit only is on it from the start, at the THP that holds it with the column of the
    current state: here a THP of 40 and a BHP of 100 bar at CV 2, a THP of 140 for a BHP of 200."""
    ctl.model.physics.engine.X[[4, 8]] = 40.0, 100.0
    ctl.set("P", WellControlSpec(bhp=200.0))
    assert (ctl.mode["P"], ctl.datum["P"]) == ("limit", 2)
    assert ctl.log[-1] == (BHP, 140.0, False)


def test_controller_errors(ctl):
    """Invalid controls (also pressures, temperatures or compositions that are not numbers), an unknown well or phase,
    a segment outside the well, a shut that set_connection_factors
    refuses and a reopen with a BHP limit but no record with an open WI, with a BHP segment outside the well or with an
    injected composition of other than nc - 1 entries raise, and leave the well as it was: its control, mode, open WIs
    and engine control."""
    bad = dict(status="closed"), dict(), dict(rate=-1.0), dict(rate=1.0, rate_type=BHP)
    bad += (dict(rate=1.0, pressure_tol=-0.1), dict(rate=1.0, rate_tol=-1e-3))
    bad += (
        dict(bhp="200 bar"),
        dict(rate=1.0, thp="x"),
        dict(bhp=1.0, is_inj=True, inj_composition=["a"]),
    )
    for kw in bad:
        with pytest.raises(ValueError):
            WellControlSpec(**kw)
    with pytest.raises(ValueError, match="no well 'Q'"):
        ctl.set("Q", WellControlSpec(thp=1.0))
    with pytest.raises(IndexError, match="segments 0 to 2"):
        ctl.pressure("P", 3)
    ctl.set("P", WellControlSpec(rate=1.0))
    ctl.model.physics.phases = ["G", "L"]
    state = lambda: [dict(d) for d in (ctl.controls, ctl.mode, ctl.open_wi)] + ctl.log
    before = state()
    with pytest.raises(ValueError, match="no phase 'O'"):
        ctl.set("P", WellControlSpec(rate=1.0, phase_name="O"))
    ctl.cf.side_effect = ValueError("refused")
    with pytest.raises(ValueError, match="refused"):
        ctl.set("P", WellControlSpec(status="shut"))
    assert state() == before
    ctl.cf.side_effect = None
    ctl.model.reservoir.wells[0].perforations = [(1, 0, 0.0, 0.0)]
    ctl.set("P", WellControlSpec(status="shut"))
    before, n = state(), ctl.cf.call_count
    with pytest.raises(ValueError, match="no record with a WI > 0"):
        ctl.set("P", WellControlSpec(rate=1.0, bhp=1.0))
    with pytest.raises(IndexError, match="segments 0 to 2"):
        ctl.set("P", WellControlSpec(rate=1.0, bhp=1.0, bhp_segment=3))
    with pytest.raises(ValueError, match="not nc - 1 = 1 entries"):
        ctl.set("P", WellControlSpec(rate=1.0, is_inj=True, inj_composition=[]))
    assert state() == before and ctl.mode["P"] == "shut" and ctl.cf.call_count == n


# --- DFM wells of the PipeWater box -------------------------------------------------------------------------------


class Controlled(StaticPipe):
    """StaticPipe in steps of 10 s with the solver of PipeWater and the spec fields of solver, its well 'D' under
    set_well_control(**control) from init(restart=restart); initialized, with output to folder and the engine's
    fluxes."""

    def __init__(self, folder, restart=False, solver=None, **control):
        self.control, self.solver = control, solver or {}
        super().__init__()
        self.ts_control.dt_first = self.ts_control.dt_max = DT
        self.init(restart=restart)
        self.set_output(output_folder=str(folder), save_initial=False)
        if not restart:  # a restarting engine starts in load_restart_data
            self.physics.engine.enable_flux_output()

    def set_solver(self):
        PipeWater.set_solver(self)
        for field, value in self.solver.items():
            setattr(self.nonlinear_solver.spec, field, value)

    def set_well_controls(self):
        self.set_well_control("D", **self.control)

    def steps(self, n):
        """n steps; returns the THP and the BHP at CV 1 after each, and the error of the pipe's mass balance (its
        mass change minus its inflow through the records plus its outflow at the wellhead) and the outflow, both
        summed over the steps [kmol]."""
        w, e, mesh = self.reservoir.wells[0], self.physics.engine, self.reservoir.mesh
        body = np.arange(w.well_body_idx, w.well_head_idx + w.num_segments)
        pv = np.asarray(mesh.volume)[body] * np.asarray(mesh.poro)[body]
        mass = lambda ops: pv @ np.asarray(ops).reshape(mesh.n_blocks, -1)[body, 0]
        perf, _ = well_links(self, "D")
        head = link(self, w.well_body_idx, w.well_head_idx)
        p, start, net, out = [], mass(e.op_vals_arr_n), 0.0, 0.0
        for _ in range(n):
            self.run(DT, **QUIET)
            f = fluxes(self)
            net, out = net - DT * (f[perf].sum() + f[head]), out + DT * f[head]
            p.append([self.well_controller.pressure("D", s) for s in (0, 1)])
        return np.array(p), mass(e.op_vals_arr) - start - net, out


def test_dfm_restart(tmp_path):
    """init(restart=True) leaves the DFM wells to load_restart_data, as the engine has no state yet: the control of a
    shut DFM well, whose wellhead holds the pressure of a state, waits."""
    m = Controlled(tmp_path, restart=True, status="shut")
    assert (
        ms_well.MS_Type.DFM not in m.well_controller.started
        and "D" not in m.well_controller.mode
    )
    assert m.well_controller.controls["D"].status == "shut"


def attempts(m):
    """The attempts of the timesteps of a model from now: (t, dt, converged, control switched)."""
    out, solver = [], m.nonlinear_solver
    run = solver.run_timestep

    def recorded(dt, t, verbose=None):
        out.append((t, dt, run(dt, t, verbose), solver.status.control_switched))
        return out[-1][2]

    solver.run_timestep = recorded
    return out


def test_thp_limit_and_back(tmp_path):
    """A producer whose rate target its THP limit cannot deliver: at the converged state of the first step its THP is
    below the limit, so the step is repeated with the same dt on its THP limit, which then holds (1e-6 bar) with the
    pipe's mass balance (1e-6 of the outflow) and a rate below the target. A target below what the well delivers on
    its limit takes it back onto its rate (1e-4) at the next converged state, again with a repeat."""
    m = Controlled(tmp_path, rate=5000.0, thp=97.0)
    c, stats, tried = m.well_controller, m.nonlinear_solver.stats, attempts(m)
    p, error, out = m.steps(5)
    assert tried[:2] == [(0.0, DT, False, True), (0.0, DT, True, False)]
    assert (len(tried), c.mode["D"], stats.n_control_switches) == (6, "limit", 1)
    np.testing.assert_allclose(p[:, 0], 97.0, rtol=0, atol=1e-6)
    assert 0 < -c.rate("D") < 5000.0 and abs(error) <= 1e-6 * out
    t = m.physics.engine.t
    m.set_well_control("D", rate=1000.0, thp=97.0)
    assert c.mode["D"] == "limit"
    p, *_ = m.steps(2)
    assert tried[6:8] == [(t, DT, False, True), (t, DT, True, False)]
    assert (c.mode["D"], stats.n_control_switches) == ("rate", 2)
    assert np.all(p[1:, 0] > 97.0) and c.rate("D") == pytest.approx(-1000.0, rel=1e-4)


@pytest.mark.parametrize("inj", [False, True])
def test_rate_is_engine_control_quantity(tmp_path, inj):
    """The controller's rate is the engine's, of a producer and of an injector of water at 330 K: that of the
    wellhead's rate control equation, its target plus its residual (1e-9 kmol/day), and minus the flux from CV 1 into
    the wellhead (1e-9)."""
    kw = dict(is_inj=True, inj_composition=[], inj_temp=330.0) if inj else {}
    m = Controlled(tmp_path, rate=200.0, **kw)
    m.steps(3)
    w, rhs = m.reservoir.wells[0], np.asarray(m.physics.engine.RHS)
    q, head = m.well_controller.rate("D"), w.well_head_idx
    residual = rhs[head * m.physics.n_vars]  # of the wellhead's control equation
    assert q == pytest.approx((200.0 if inj else -200.0) + residual, rel=0, abs=1e-9)
    assert q == pytest.approx(-fluxes(m)[link(m, w.well_body_idx, head)], rel=1e-9)


def test_bhp_limit_lag(tmp_path):
    """With well_target_iterations 0, a BHP limit at the default BHP segment, CV 1 (the shallowest record), takes the
    producer of 5000 kmol/day onto a THP that holds it with the column of the converged state that violated it, and
    from then on, for each next step, the THP plus the limit minus the BHP of the last converged state (1e-8 bar),
    which keeps the BHP within 1e-3 bar of the limit."""
    m = Controlled(
        tmp_path, solver=dict(well_target_iterations=0), rate=5000.0, bhp=97.9
    )
    p, *_ = m.steps(5)
    c, stats = m.well_controller, m.nonlinear_solver.stats
    assert (c.datum["D"], c.mode["D"], stats.n_control_switches) == (1, "limit", 1)
    target = p[:-1, 0] + 97.9 - p[:-1, 1]  # the THP for the next step
    np.testing.assert_allclose(p[2:, 0], target[1:], rtol=0, atol=1e-8)
    np.testing.assert_allclose(p[:, 1], 97.9, rtol=0, atol=1e-3)


def test_bhp_limit_follows_iterate(tmp_path):
    """The THP target of the producer of test_bhp_limit_lag follows the column of the Newton iterate in the first
    three iterations of each step (the default), which holds its BHP within 1e-5 bar of the limit."""
    m = Controlled(tmp_path, rate=5000.0, bhp=97.9)
    p, *_ = m.steps(5)
    assert m.well_controller.mode["D"] == "limit"
    np.testing.assert_allclose(p[:, 1], 97.9, rtol=0, atol=1e-5)


def test_stop(tmp_path):
    """A producer stopped after two steps on its rate: its wellhead carries no flow (1e-3 kmol/day) while its records
    keep their WIs."""
    m = Controlled(tmp_path, rate=5000.0)
    m.steps(2)
    tran, w = np.asarray(m.reservoir.mesh.tran), m.reservoir.wells[0]
    before, wi = tran.copy(), list(w.perforations)
    m.set_well_control("D", status="stop")
    m.steps(3)
    head = link(m, w.well_body_idx, w.well_head_idx)
    assert m.well_controller.mode["D"] == "stop" and abs(fluxes(m)[head]) < 1e-3
    assert abs(m.well_controller.rate("D")) < 1e-3 and list(w.perforations) == wi
    np.testing.assert_array_equal(tran, before)


def test_shut_and_reopen(tmp_path):
    """A producer shut from init(): both directions of its records' links have WI 0, its pipe rests (zero velocities,
    its Pipe not evaluated) and its wellhead keeps its pressure; opened on a rate, the links take the WIs it was
    written with and its pipe starts at rest (Pipe.reset_pipe_state), on its liquid rate; shut and reopened between
    runs, mesh.tran is bitwise that before it was shut."""
    m = Controlled(tmp_path, status="shut")
    c, w, pipe = m.well_controller, m.reservoir.wells[0], m.wells["D"]
    tran, cf = np.asarray(m.reservoir.mesh.tran), m.geometry.connections["cf_open"]
    back = [link(m, q[1], w.well_body_idx + q[0]) for q in w.perforations]
    links = well_links(m, "D")[0] + back  # both directions
    spy = lambda name: mock.patch.object(pipe, name, wraps=getattr(pipe, name))
    with spy("eval_phase_vels_and_ders") as evaluated, spy("reset_pipe_state") as reset:
        p0 = c.pressure("D")
        p, *_ = m.steps(3)
        assert not tran[links].any() and not np.asarray(w.phases_vels).any()
        assert not np.asarray(w.phases_vels_ders).any() and evaluated.call_count == 0
        np.testing.assert_allclose(p[:, 0], p0, rtol=0, atol=1e-9)
        m.set_well_control("D", rate=200.0, phase_name="L")
        np.testing.assert_array_equal(tran[links], np.r_[cf, cf])
        reset.assert_called_once()
        m.steps(3)
        assert evaluated.call_count > 0
        assert c.rate("D") == pytest.approx(-200.0, rel=1e-4)
        before, n = tran.copy(), evaluated.call_count
        m.set_well_control("D", status="shut")
        m.steps(2)
        assert evaluated.call_count == n and not tran[links].any()
        m.set_well_control("D", rate=200.0)
        np.testing.assert_array_equal(tran, before)


class Legacy(Controlled):
    """Controlled with 'D' a well of add_well and add_perforation: a vertical pipe down the middle column, a 1 m
    wellhead CV above a CV per cell, centred on it and perforated in it; .wi: the WIs written."""

    def set_wells(self):
        from darts.pipes.define_pipe_geometry import TrajectoryPipeGeometry
        from darts.pipes.pipe import Pipe
        from darts.pipes.set_initial_conditions import LinearAmbientTemperature

        res, z = self.reservoir, np.array([1000.0, 1001.0, 1019.0, 1041.0, 1059.0])
        xyz = np.c_[np.full((z.size, 2), 30.0), z]  # faces: MD = TVD = z
        pipe = TrajectoryPipeGeometry("D", z, z, (z[1:] + z[:-1]) / 2, xyz, 0.15)
        res.add_well("D", ms_well.MS_Type.DFM, well_geometry=pipe)
        for k in (1, 2, 3):  # CV k of cell (2, 2, k)
            res.add_perforation("D", (2, 2, k), well_seg_idx=k + 1, well_diameter=0.15)
        self.wi = [p[2] for p in res.wells[0].perforations]
        fluid = {"phases_names": ["L"], "phases_compositions": [[1.0]]}
        fluid["pipe_intervals"] = [[z[0], z[-1]]]
        head = (1.0 + 0.0961 * pipe.TVD_segments[0], 330.0, 0.0, 0)  # as the cells
        ic = LinearAmbientTemperature(
            "D", pipe, self.physics, *head, "segment_idx", fluid
        )
        dfm = dict(drift_flux_model="tang_2019")
        self.wells = {"D": Pipe("D", pipe, self.physics, res, ic, **dfm)}


def test_legacy_shut_and_reopen(tmp_path):
    """A producer of add_well and add_perforation shut from init(): both directions of its records' links have WI 0,
    its pipe rests and its wellhead keeps its pressure; opened on its rate with a BHP limit, the links and records
    take the WIs it was written with, its BHP is at CV 1 (its shallowest record) and it flows its rate (1e-4)."""
    m = Legacy(tmp_path, status="shut")
    c, w = m.well_controller, m.reservoir.wells[0]
    tran = np.asarray(m.reservoir.mesh.tran)
    assert "D" not in getattr(m.reservoir, "trajectory_wells", {}) and len(m.wi) == 3
    back = [link(m, q[1], w.well_body_idx + q[0]) for q in w.perforations]
    links, p0 = well_links(m, "D")[0] + back, c.pressure("D")
    p, *_ = m.steps(2)
    assert not tran[links].any() and not np.asarray(w.phases_vels).any()
    np.testing.assert_allclose(p[:, 0], p0, rtol=0, atol=1e-9)
    m.set_well_control("D", rate=200.0, bhp=50.0)
    np.testing.assert_array_equal(tran[links], np.r_[m.wi, m.wi])
    assert [q[2] for q in w.perforations] == m.wi and c.datum["D"] == 1
    m.steps(3)
    assert c.mode["D"] == "rate" and c.rate("D") == pytest.approx(-200.0, rel=1e-4)


def test_injector_thp_limit(tmp_path):
    """The mirror of test_thp_limit_and_back: an injector of 5000 kmol/day of water at 330 K with a THP limit of
    97.6 bar flows on the limit (1e-6 bar) below its target, and a target of 1000 kmol/day takes it back onto its
    rate (1e-4) below the limit."""
    inj = dict(is_inj=True, inj_composition=[], inj_temp=330.0, thp=97.6)
    m = Controlled(tmp_path, rate=5000.0, **inj)
    c, stats = m.well_controller, m.nonlinear_solver.stats
    p, *_ = m.steps(3)
    np.testing.assert_allclose(p[:, 0], 97.6, rtol=0, atol=1e-6)
    assert c.mode["D"] == "limit" and 0 < c.rate("D") < 5000.0
    m.set_well_control("D", rate=1000.0, **inj)
    p, *_ = m.steps(2)
    assert (c.mode["D"], stats.n_control_switches) == ("rate", 2)
    assert np.all(p[:, 0] < 97.6) and c.rate("D") == pytest.approx(1000.0, rel=1e-4)


# --- EPM wells of a water box -------------------------------------------------------------------------------------

DT_EPM = 1e-3  # [day]


class EPMBox(Model):
    """test_physics.Model: water at 250 bar in a 5 x 5 x 2 box of 20 x 20 x 10 m cells, the EPM producer E of add_well
    and add_perforation through the middle column (WI 10 per cell) under set_well_control(**control) from init() (none
    without control), in steps of DT_EPM; with constraint, its engine constraint is a BHP of constraint bar, set on
    the engine object first; initialized, with output to folder and the engine's fluxes."""

    def __init__(self, folder, constraint=None, **control):
        self.control, self.constraint = control, constraint
        res = struct(5, 5, 2, 20.0, 20.0, 10.0)
        super().__init__(res, self.add_wells, folder, dt=DT_EPM)
        self.physics.engine.enable_flux_output()

    def add_wells(self, res):
        res.add_well("E")
        for k in (1, 2):
            res.add_perforation("E", (3, 3, k), well_index=10.0, well_indexD=0)

    def set_well_controls(self):
        z = value_vector(np.zeros(self.physics.nc - 1))
        if self.constraint is not None:
            well(self, "E").constraint.set_bhp_control(False, self.constraint, z, 0.0)
        if self.control:
            self.set_well_control("E", **self.control)

    def steps(self, n):
        """n steps; returns the BHP of E after each."""
        p = []
        for _ in range(n):
            self.run(DT_EPM, **QUIET)
            p.append(self.well_controller.pressure("E"))
        return np.array(p)


def test_epm_bhp_limit_and_back(tmp_path):
    """An EPM producer whose rate target its BHP limit cannot deliver: at the converged state of the first step its BHP
    is below the limit, so the step is repeated with the same dt on the limit, which then holds exactly (a BHP control
    of its head block) with a rate below the target. A target below what it delivers on the limit takes it back onto
    its rate (1e-9) at the next converged state, again with a repeat."""
    m = EPMBox(tmp_path, rate=2000.0, bhp=249.0)
    c, stats, tried = m.well_controller, m.nonlinear_solver.stats, attempts(m)
    p = m.steps(3)
    assert tried[:2] == [(0.0, DT_EPM, False, True), (0.0, DT_EPM, True, False)]
    assert (len(tried), c.mode["E"], stats.n_control_switches) == (4, "limit", 1)
    np.testing.assert_array_equal(p, 249.0)
    assert 0 < -c.rate("E") < 2000.0
    t = m.physics.engine.t
    m.set_well_control("E", rate=400.0, bhp=249.0)
    assert c.mode["E"] == "limit"
    p = m.steps(2)
    assert tried[4:6] == [(t, DT_EPM, False, True), (t, DT_EPM, True, False)]
    assert (c.mode["E"], stats.n_control_switches) == ("rate", 2)
    assert np.all(p > 249.0) and c.rate("E") == pytest.approx(-400.0, rel=1e-9)


def test_epm_reset_rewinds_switches(tmp_path):
    """DartsModel.reset, before the engine initializes, puts a well that switched onto its BHP limit back onto its rate
    target and forgets the switch time, so that a run from the initial state starts as the first one did."""
    m = EPMBox(tmp_path, rate=2000.0, bhp=249.0)
    c = m.well_controller
    first = m.steps(2)
    assert (c.mode["E"], c.switched) == ("limit", {"E": 0.0})
    m.reset()
    assert (c.mode["E"], c.switched) == ("rate", {})
    assert well(m, "E").control.get_well_control_type() == RATE
    np.testing.assert_array_equal(m.steps(2), first)


@pytest.mark.parametrize("inj", [False, True])
def test_epm_rate_is_engine_control_quantity(tmp_path, inj):
    """The controller's rate of an EPM producer and injector is the engine's: that of the head block's rate control
    equation, its target plus its residual (1e-9 kmol/day), and minus the flux from the body block into the head block
    (1e-9)."""
    injector = dict(is_inj=True, inj_composition=[]) if inj else {}
    m = EPMBox(tmp_path, rate=500.0, **injector)
    m.steps(2)
    w, rhs = well(m, "E"), np.asarray(m.physics.engine.RHS)
    q, head = m.well_controller.rate("E"), w.well_head_idx
    residual = rhs[head * m.physics.n_vars]  # of the head block's control equation
    assert q == pytest.approx((500.0 if inj else -500.0) + residual, rel=0, abs=1e-9)
    assert q == pytest.approx(-fluxes(m)[link(m, w.well_body_idx, head)], rel=1e-9)


def test_epm_shut_reopen_and_stop(tmp_path):
    """An EPM producer shut from init(): both directions of its perforations' links have WI 0 and its head link carries
    no flow; opened on a rate, the links take their WIs back and it flows the rate (1e-9); stopped, its head link
    carries no flow (1e-6 kmol/day) while its perforations keep their WIs."""
    m = EPMBox(tmp_path, status="shut")
    c, w, tran = m.well_controller, well(m, "E"), np.asarray(m.reservoir.mesh.tran)
    back = [link(m, q[1], w.well_body_idx + q[0]) for q in w.perforations]
    links = well_links(m, "E")[0] + back
    head = link(m, w.well_body_idx, w.well_head_idx)
    m.steps(2)
    assert c.mode["E"] == "shut" and not tran[links].any() and fluxes(m)[head] == 0.0
    m.set_well_control("E", rate=500.0)
    np.testing.assert_array_equal(tran[links], 10.0)
    m.steps(2)
    assert c.rate("E") == pytest.approx(-500.0, rel=1e-9)
    m.set_well_control("E", status="stop")
    m.steps(2)
    assert c.mode["E"] == "stop" and abs(fluxes(m)[head]) < 1e-6
    np.testing.assert_array_equal(tran[links], 10.0)


def test_epm_engine_constraint_off(tmp_path):
    """The controller turns the engine constraint of a well off: E, with an engine BHP constraint of 249.9 bar set on
    its engine object and a rate of 2000 kmol/day, which its BHP falls below, stays on its rate (1e-9)."""
    m = EPMBox(tmp_path, constraint=249.9, rate=2000.0)
    e = well(m, "E")
    assert e.constraint.get_well_control_type() == well_control_iface.NONE
    p = m.steps(2)
    assert np.all(p < 249.9)
    assert m.well_controller.rate("E") == pytest.approx(-2000.0, rel=1e-9)
    assert e.control.get_well_control_type() == RATE


def test_epm_well_needs_a_control(tmp_path):
    """An EPM well without a control stops init() before the engine initializes it, and physics.set_well_controls,
    which set engine controls and constraints, raises and names set_well_control."""
    with pytest.raises(ValueError, match=r"EPM wells \['E'\] have no control"):
        EPMBox(tmp_path / "none")
    m = EPMBox(tmp_path / "rate", rate=500.0)
    with pytest.raises(NotImplementedError, match="DartsModel.set_well_control"):
        m.physics.set_well_controls(
            wctrl=well(m, "E").control, control_type=BHP, is_inj=False, target=200.0
        )


def test_epm_idata_schedule(tmp_path):
    """set_well_controls_idata gives E the controls of idata.well_data due by a time through set_well_control, each
    once and in their order: none without a schedule, then a rate with its BHP constraint as a BHP limit, then a BHP
    control, then two BHPs due by the same call, of which the later stays."""
    from darts.input.input_data import WellData

    m = EPMBox(tmp_path, rate=500.0)
    m.idata = SimpleNamespace(well_data=WellData())
    m.set_well_controls_idata(0.0)  # E has no schedule: it keeps its control
    assert m.well_controller.controls["E"].rate == 500.0
    m.idata = SimpleNamespace(well_data=WellData())
    m.idata.well_data.add_well("E", loc_type="ijk", loc_ijk=(3, 3, 1))
    m.idata.well_data.add_prd_rate_control(
        "E", rate=-300.0, rate_type=RATE, bhp_constraint=240.0, phase_name="wat"
    )
    m.idata.well_data.add_prd_bhp_control("E", bhp=245.0, time=1.0)
    m.set_well_controls_idata(0.5)
    c = m.well_controller.controls["E"]
    assert (c.rate, c.rate_type, c.phase_name, c.bhp, c.is_inj) == (
        300.0,
        RATE,
        "wat",
        240.0,
        False,
    )
    assert m.well_controller.mode["E"] == "rate"
    m.set_well_controls_idata(0.5)  # nothing more due
    assert m.well_controller.controls["E"] is c
    m.set_well_controls_idata(1.0)
    c = m.well_controller.controls["E"]
    assert (c.rate, c.bhp, m.well_controller.mode["E"]) == (None, 245.0, "limit")
    for t, bhp in (
        (2.0, 240.0),
        (3.0, 235.0),
    ):  # both due by 3 days: applied in order, the last one stays
        m.idata.well_data.add_prd_bhp_control("E", bhp=bhp, time=t)
    m.set_well_controls_idata(3.0)
    assert m.well_controller.controls["E"].bhp == 235.0
    assert m.idata.well_data.wells_next_control_idx["E"] == 4


class RHSBox(Model):
    """test_physics.Model: water at 250 bar in a 3 x 1 x 1 box of 10 m cells without wells, with a source of Q kmol/day
    of water in cell 0 from set_rhs_flux, which apply_rhs_flux adds to the residual in every Newton iteration, in steps
    of 0.1 day; initialized, with output to folder."""

    Q = 5.0  # [kmol/day]

    def __init__(self, folder):
        super().__init__(
            struct(3, 1, 1, 10.0, 10.0, 10.0), lambda res: None, folder, dt=0.1
        )

    def set_rhs_flux(self, t=None):
        rhs = np.zeros(self.reservoir.mesh.n_blocks * self.physics.n_vars)
        rhs[0] = -self.Q  # the water equation of cell 0: an injection
        return rhs


def test_rhs_sources_without_wells(tmp_path):
    """Sources and sinks without wells stay with set_rhs_flux: a model without wells needs no well control, and its
    cells gain the water of the source over 5 steps (1e-6)."""
    m = RHSBox(tmp_path)
    mesh, e = m.reservoir.mesh, m.physics.engine
    pv = np.asarray(mesh.volume) * np.asarray(mesh.poro)
    water = lambda ops: pv @ np.asarray(ops).reshape(mesh.n_blocks, -1)[:, 0]
    start = water(e.op_vals_arr_n)
    m.steps(5)
    assert len(m.reservoir.wells) == 0 and m.well_controller.controls == {}
    assert water(e.op_vals_arr) - start == pytest.approx(RHSBox.Q * e.t, rel=1e-6)


@pytest.mark.parametrize("on_failure", [False, True])
def test_epm_switch_on_failure(tmp_path, on_failure):
    """An EPM producer on a rate that its BHP limit cannot deliver, in Newton loops of 2 iterations, in which that rate
    does not converge (its BHP heads for -170 bar): with switch_on_failure the last iterate of the failed attempt takes
    it onto its BHP limit, and the repeat of the same dt converges there; without, the attempt fails."""

    class Box(EPMBox):
        def set_solver(self):
            super().set_solver()
            spec = self.nonlinear_solver.spec
            spec.max_iterations, spec.switch_on_failure = 2, on_failure

    m = Box(tmp_path, rate=1e6, bhp=200.0)
    tried = attempts(m)
    assert m.nonlinear_solver.solve_timestep(DT_EPM, 0.0) == on_failure
    repeat = [(0.0, DT_EPM, True, False)] * on_failure  # the attempt after the switch
    assert tried == [(0.0, DT_EPM, False, on_failure)] + repeat
    assert m.well_controller.mode["E"] == ("limit" if on_failure else "rate")
    if on_failure:
        assert m.well_controller.pressure("E") == 200.0
