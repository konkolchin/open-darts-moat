"""
Wellhead controls and limits of DFM wells (DFMPipeModel.set_dfm_well_control): the switching rules, the default BHP
segment and the rate of DFMWellController on fake models, and DFM producers and injectors of the PipeWater box of
test_physics in steps of 10 s: a THP limit, the switch back onto the rate, the rate as the engine's, the lagged BHP
limit, a stopped and a shut and reopened well, also one of add_well and add_perforation. The box's static wellhead
pressure is about 97.3 bar; a producer of 5000 kmol/day draws it to about 96.9 bar, an injector of 5000 kmol/day
raises it to about 97.7 bar.
"""

from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest

from darts.engines import ms_well, well_control_iface
from darts.models.dfm_well_controls import DFMWellControl, DFMWellController

from .conftest import *
from .test_physics import PipeWater, StaticPipe, fluxes, link, well_links

BHP, RATE = well_control_iface.BHP, well_control_iface.MOLAR_RATE
DT = 10 / 86400  # [day]


# --- the rules on a fake model ------------------------------------------------------------------------------------


@pytest.fixture
def ctl(monkeypatch):
    """A started DFMWellController of one DFM well P on blocks 2 (wellhead), 3 and 4 beside cells 0 and 1, two
    components and two variables per block (pressure first), with records on CV 1 (WI 0, the shallower) and CV 2 (WI
    5): the controls it sets in .log (type, target, injector), darts.wells.set_connection_factors replaced by .cf and
    its wellhead rate .q."""
    log, depth = [], np.array([1000.0, 990.0, 100.0, 990.0, 1000.0])
    record = lambda **kw: log.append((kw["control_type"], kw["target"], kw["is_inj"]))
    physics = SimpleNamespace(nc=2, n_vars=2, nph=2, set_well_controls=record)
    physics.engine = SimpleNamespace(X=np.zeros(10))
    well = SimpleNamespace(name="P", ms_type=ms_well.MS_Type.DFM, control=None)
    well.well_head_idx, well.num_segments = 2, 3
    well.perforations = [(0, 1, 0.0, 0.0), (1, 0, 5.0, 0.0)]
    res = SimpleNamespace(mesh=SimpleNamespace(depth=depth), wells=[well])
    pipes = {"P": SimpleNamespace(reset_pipe_state=mock.Mock())}
    c = DFMWellController(SimpleNamespace(physics=physics, reservoir=res, wells=pipes))
    c.start()
    c.log, c.cf, c.q = log, mock.Mock(), 0.0
    monkeypatch.setattr("darts.models.dfm_well_controls.set_connection_factors", c.cf)
    c.rate = lambda name: c.q
    return c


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
    ctl.set("P", DFMWellControl(status="shut"))
    ctl.cf.assert_called_once_with(ctl.model, "P", scale=0.0)
    assert ctl.log == [(BHP, 50.0, False)] and ctl.mode == {"P": "shut"}  # held
    assert np.asarray(w.phases_vels).tolist() == [0.0] * 4
    assert np.asarray(w.phases_vels_ders).tolist() == [0.0] * 16
    limits = dict(rate=100.0, thp=15.0, bhp=200.0)
    ctl.set("P", DFMWellControl(**limits))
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
    ctl.set("P", DFMWellControl(**limits))  # a new interval: on its limit
    assert (ctl.mode["P"], ctl.log[-1]) == ("limit", (BHP, 25.0, False))
    # its rate over the target: back onto it, once
    assert attempt(ctl, 25.0, 200.0, -110.0, 3.0) == (True, [(RATE, 100.0, False)])
    assert attempt(ctl, 30.0, 210.0, -110.0, 3.0) == (False, [])
    assert ctl.switched == {"P": 3.0}
    ctl.set("P", DFMWellControl(status="shut"))
    ctl.cf.assert_called_with(ctl.model, "P", scale=0.0)
    assert (ctl.mode["P"], ctl.log[-1]) == ("shut", (BHP, 30.0, False))


def test_controller_stop(ctl):
    """A stopped well: its records open and its wellhead closed, a mass rate of 0 with the rows of a producer (an
    injector too), without switching; an open control reopens its wellhead only."""
    ctl.set("P", DFMWellControl(status="shut"))
    ctl.set("P", DFMWellControl(status="stop", is_inj=True))
    assert (ctl.cf.call_count, ctl.mode["P"]) == (2, "stop")
    assert ctl.log[-1] == (well_control_iface.MASS_RATE, 0.0, False)
    ctl.model.wells["P"].reset_pipe_state.assert_called_once()
    assert attempt(ctl, 10.0, 20.0, 0.0, 0.0) == (False, [])  # below both limits
    ctl.set("P", DFMWellControl(rate=100.0, thp=15.0))
    assert (ctl.cf.call_count, ctl.mode["P"]) == (2, "rate")


def test_controller_thp_control(ctl):
    """Without a rate target a producer flows on its THP from the start, which its BHP limit raises, and never goes
    onto a rate."""
    ctl.set("P", DFMWellControl(thp=40.0, bhp=200.0))
    assert (ctl.mode["P"], ctl.log[-1]) == ("limit", (BHP, 40.0, False))
    assert attempt(ctl, 40.0, 250.0, -110.0, 0.0) == (False, [(BHP, 40.0, False)])
    assert attempt(ctl, 40.0, 190.0, -110.0, 1.0) == (False, [(BHP, 50.0, False)])


def test_controller_injector(ctl):
    """The mirror of a producer: an injector's limits are maxima, its rate is its injection: above its THP limit it
    goes onto it, its BHP limit lowers the THP, and an injection over its target takes it back onto its rate."""
    inj = dict(is_inj=True, inj_composition=[0.5])
    ctl.set("P", DFMWellControl(rate=100.0, thp=300.0, bhp=350.0, **inj))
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
    ctl.set("P", DFMWellControl(rate=1.0, bhp=1.0))
    assert ctl.datum["P"] == datum


@pytest.mark.parametrize("phase", ["G", "L", None])
@pytest.mark.parametrize("inj", [False, True])
def test_rate_formula(inj, phase):
    """rate(): the rate operators of rate_type at the state of CV 1 (producer) or the wellhead (injector) times the
    phase velocities across interface 0 times the pipe area, of phase_name or summed over the phases; here operator i
    is (i + 1) times the pressure, 20 bar at CV 1 and 10 at the wellhead, and G and L cross interface 0 at 1 and 3."""

    def evaluate(x, ops):
        for i in range(len(ops)):
            ops[i] = (i + 1) * x[0]

    ph = SimpleNamespace(n_vars=3, nph=2, phases=["G", "L"], n_well_ctrl_itor_ops=12)
    ph.engine = SimpleNamespace(X=[10.0, 0.5, 1.0, 20.0, 0.5, 1.0])  # p, z, T
    ph.well_ctrl_itor = SimpleNamespace(evaluate=evaluate)
    ph.well_ctrl_operators = SimpleNamespace(dfm_rate_ctrl_ops_offset=4)
    w = SimpleNamespace(name="P", ms_type=ms_well.MS_Type.DFM, well_head_idx=0)
    w.Xhistory_well_default, w.well_transmissibility = [], 0.5  # the pipe area
    w.phases_vels = [1.0, 7.0, 3.0, 9.0]  # G, L (phase-major) across interfaces 0, 1
    model = SimpleNamespace(physics=ph, reservoir=SimpleNamespace(wells=[w]))
    kw = dict(rate_type=well_control_iface.MASS_RATE, phase_name=phase, is_inj=inj)
    c = DFMWellController(model)
    c.controls["P"] = DFMWellControl(rate=1.0, **kw)
    q = {"G": 7 * 1.0, "L": 8 * 3.0, None: 7 * 1.0 + 8 * 3.0}[
        phase
    ]  # operators 6 (G), 7 (L) of MASS_RATE
    assert c.rate("P") == 0.5 * (10.0 if inj else 20.0) * q


def test_controller_errors(ctl):
    """Invalid controls, an unknown well or phase, a segment outside the well, a shut that set_connection_factors
    refuses and a reopen with a BHP limit but no record with an open WI, with a BHP segment outside the well or with an
    injected composition of other than nc - 1 entries raise, and leave the well as it was: its control, mode, open WIs
    and engine control."""
    bad = dict(status="closed"), dict(), dict(rate=-1.0), dict(rate=1.0, rate_type=BHP)
    for kw in bad:
        with pytest.raises(ValueError):
            DFMWellControl(**kw)
    with pytest.raises(ValueError, match="no DFM well"):
        ctl.set("Q", DFMWellControl(thp=1.0))
    with pytest.raises(IndexError, match="segments 0 to 2"):
        ctl.pressure("P", 3)
    ctl.set("P", DFMWellControl(rate=1.0))
    ctl.model.physics.phases = ["G", "L"]
    state = lambda: [dict(d) for d in (ctl.controls, ctl.mode, ctl.open_wi)] + ctl.log
    before = state()
    with pytest.raises(ValueError, match="no phase 'O'"):
        ctl.set("P", DFMWellControl(rate=1.0, phase_name="O"))
    ctl.cf.side_effect = ValueError("refused")
    with pytest.raises(ValueError, match="refused"):
        ctl.set("P", DFMWellControl(status="shut"))
    assert state() == before
    ctl.cf.side_effect = None
    ctl.model.reservoir.wells[0].perforations = [(1, 0, 0.0, 0.0)]
    ctl.set("P", DFMWellControl(status="shut"))
    before, n = state(), ctl.cf.call_count
    with pytest.raises(ValueError, match="no record with a WI > 0"):
        ctl.set("P", DFMWellControl(rate=1.0, bhp=1.0))
    with pytest.raises(IndexError, match="segments 0 to 2"):
        ctl.set("P", DFMWellControl(rate=1.0, bhp=1.0, bhp_segment=3))
    with pytest.raises(ValueError, match="not nc - 1 = 1 entries"):
        ctl.set("P", DFMWellControl(rate=1.0, is_inj=True, inj_composition=[]))
    assert state() == before and ctl.mode["P"] == "shut" and ctl.cf.call_count == n


# --- DFM wells of the PipeWater box -------------------------------------------------------------------------------


class Controlled(StaticPipe):
    """StaticPipe in steps of 10 s with the solver of PipeWater, its well 'D' under set_dfm_well_control(**control)
    from init(); initialized, with output to folder and the engine's fluxes."""

    def __init__(self, folder, **control):
        self.control = control
        super().__init__()
        self.ts_control.dt_first = self.ts_control.dt_max = DT
        self.init()
        self.set_output(output_folder=str(folder), save_initial=False)
        self.physics.engine.enable_flux_output()

    def set_solver(self):
        PipeWater.set_solver(self)

    def set_well_controls(self):
        self.set_dfm_well_control("D", **self.control)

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
            p.append([self.dfm_controller.pressure("D", s) for s in (0, 1)])
        return np.array(p), mass(e.op_vals_arr) - start - net, out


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
    c, stats, tried = m.dfm_controller, m.nonlinear_solver.stats, attempts(m)
    p, error, out = m.steps(5)
    assert tried[:2] == [(0.0, DT, False, True), (0.0, DT, True, False)]
    assert (len(tried), c.mode["D"], stats.n_control_switches) == (6, "limit", 1)
    np.testing.assert_allclose(p[:, 0], 97.0, rtol=0, atol=1e-6)
    assert 0 < -c.rate("D") < 5000.0 and abs(error) <= 1e-6 * out
    t = m.physics.engine.t
    m.set_dfm_well_control("D", rate=1000.0, thp=97.0)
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
    q, head = m.dfm_controller.rate("D"), w.well_head_idx
    residual = rhs[head * m.physics.n_vars]  # of the wellhead's control equation
    assert q == pytest.approx((200.0 if inj else -200.0) + residual, rel=0, abs=1e-9)
    assert q == pytest.approx(-fluxes(m)[link(m, w.well_body_idx, head)], rel=1e-9)


def test_bhp_limit_lag(tmp_path):
    """A BHP limit at the default BHP segment, CV 1 (the shallowest record), takes the producer of 5000 kmol/day onto
    a THP that holds it with the column of the converged state that violated it, and from then on, for each next
    step, the THP plus the limit minus the BHP of the last converged state (1e-8 bar), which keeps the BHP within
    1e-3 bar of the limit."""
    m = Controlled(tmp_path, rate=5000.0, bhp=97.9)
    p, *_ = m.steps(5)
    c, stats = m.dfm_controller, m.nonlinear_solver.stats
    assert (c.datum["D"], c.mode["D"], stats.n_control_switches) == (1, "limit", 1)
    target = p[:-1, 0] + 97.9 - p[:-1, 1]  # the THP for the next step
    np.testing.assert_allclose(p[2:, 0], target[1:], rtol=0, atol=1e-8)
    np.testing.assert_allclose(p[:, 1], 97.9, rtol=0, atol=1e-3)


def test_stop(tmp_path):
    """A producer stopped after two steps on its rate: its wellhead carries no flow (1e-3 kmol/day) while its records
    keep their WIs."""
    m = Controlled(tmp_path, rate=5000.0)
    m.steps(2)
    tran, w = np.asarray(m.reservoir.mesh.tran), m.reservoir.wells[0]
    before, wi = tran.copy(), list(w.perforations)
    m.set_dfm_well_control("D", status="stop")
    m.steps(3)
    head = link(m, w.well_body_idx, w.well_head_idx)
    assert m.dfm_controller.mode["D"] == "stop" and abs(fluxes(m)[head]) < 1e-3
    assert abs(m.dfm_controller.rate("D")) < 1e-3 and list(w.perforations) == wi
    np.testing.assert_array_equal(tran, before)


def test_shut_and_reopen(tmp_path):
    """A producer shut from init(): both directions of its records' links have WI 0, its pipe rests (zero velocities,
    its Pipe not evaluated) and its wellhead keeps its pressure; opened on a rate, the links take the WIs it was
    written with and its pipe starts at rest (Pipe.reset_pipe_state), on its liquid rate; shut and reopened between
    runs, mesh.tran is bitwise that before it was shut."""
    m = Controlled(tmp_path, status="shut")
    c, w, pipe = m.dfm_controller, m.reservoir.wells[0], m.wells["D"]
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
        m.set_dfm_well_control("D", rate=200.0, phase_name="L")
        np.testing.assert_array_equal(tran[links], np.r_[cf, cf])
        reset.assert_called_once()
        m.steps(3)
        assert evaluated.call_count > 0
        assert c.rate("D") == pytest.approx(-200.0, rel=1e-4)
        before, n = tran.copy(), evaluated.call_count
        m.set_dfm_well_control("D", status="shut")
        m.steps(2)
        assert evaluated.call_count == n and not tran[links].any()
        m.set_dfm_well_control("D", rate=200.0)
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
        ic = LinearAmbientTemperature("D", pipe, self.physics, *head, fluid)
        dfm = dict(drift_flux_model="tang_2019")
        self.wells = {"D": Pipe("D", pipe, self.physics, res, ic, **dfm)}


def test_legacy_shut_and_reopen(tmp_path):
    """A producer of add_well and add_perforation shut from init(): both directions of its records' links have WI 0,
    its pipe rests and its wellhead keeps its pressure; opened on its rate with a BHP limit, the links and records
    take the WIs it was written with, its BHP is at CV 1 (its shallowest record) and it flows its rate (1e-4)."""
    m = Legacy(tmp_path, status="shut")
    c, w = m.dfm_controller, m.reservoir.wells[0]
    tran = np.asarray(m.reservoir.mesh.tran)
    assert "D" not in getattr(m.reservoir, "trajectory_wells", {}) and len(m.wi) == 3
    back = [link(m, q[1], w.well_body_idx + q[0]) for q in w.perforations]
    links, p0 = well_links(m, "D")[0] + back, c.pressure("D")
    p, *_ = m.steps(2)
    assert not tran[links].any() and not np.asarray(w.phases_vels).any()
    np.testing.assert_allclose(p[:, 0], p0, rtol=0, atol=1e-9)
    m.set_dfm_well_control("D", rate=200.0, bhp=50.0)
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
    c, stats = m.dfm_controller, m.nonlinear_solver.stats
    p, *_ = m.steps(3)
    np.testing.assert_allclose(p[:, 0], 97.6, rtol=0, atol=1e-6)
    assert c.mode["D"] == "limit" and 0 < c.rate("D") < 5000.0
    m.set_dfm_well_control("D", rate=1000.0, **inj)
    p, *_ = m.steps(2)
    assert (c.mode["D"], stats.n_control_switches) == ("rate", 2)
    assert np.all(p[:, 0] < 97.6) and c.rate("D") == pytest.approx(1000.0, rel=1e-4)
