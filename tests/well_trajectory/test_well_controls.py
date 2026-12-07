"""
Test the well controls of DartsModel.set_well_control and the WellController that applies them.

The first tests check the rules of WellController for rate targets and tubing-head (THP) and bottom-hole pressure (BHP)
limits on a fake model of one DFM or EPM well. The others run DFM wells in the PipeWater box of test_physics in
timesteps of 10 s, and EPM wells in a water box. In the PipeWater box, a producer of 5000 kmol/day lowers the THP from
about 97.3 to 96.9 bar, and an injector of 5000 kmol/day raises it to about 97.7 bar.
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


# --- WellController rules on a fake model -------------------------------------------------------------------------


def fake_controller(monkeypatch, ms_type):
    """
    Build a started WellController of a fake model with one well 'P' of type ``ms_type``.

    The well blocks 2 (segment 0), 3 and 4 follow cells 0 and 1. Block 3 connects to cell 1 with WI 0, and the deeper
    block 4 to cell 0 with WI 5. ``log`` records each engine control as (type, target, is_inj), a rate target as a
    number >= 0. ``cf`` mocks set_connection_factors, and ``q`` is the rate that ``rate()`` returns.
    """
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
    """Return a fake_controller of a DFM well."""
    return fake_controller(monkeypatch, ms_well.MS_Type.DFM)


@pytest.fixture
def epm(monkeypatch):
    """Return a fake_controller of an EPM well, whose BHP is the pressure of its head block."""
    return fake_controller(monkeypatch, ms_well.MS_Type.EPM)


def attempt(ctl, thp, bhp, q, t):
    """
    Call ``ctl.switch(t)`` on a converged state with the pressures ``thp`` and ``bhp`` [bar] and the rate ``q``.

    ``thp`` is X[4], the THP of a DFM well or the BHP of an EPM well, ``bhp`` is X[8], the pressure of segment 2, and
    ``q`` is negative for a producer. Return whether a well switched and the engine controls that the call set.
    """
    x, n = ctl.model.physics.engine.X, len(ctl.log)
    x[[4, 8]], ctl.q = (thp, bhp), q
    return ctl.switch(t), ctl.log[n:]


def test_controller_rate_and_limits(ctl):
    """
    Check the rules for shutting, reopening and switching a DFM producer with a rate target and THP and BHP limits.

    On reopening, the BHP is measured at segment 2, the only connection with a WI > 0. On its THP limit, a BHP violation
    raises the THP target by the violation without a switch, and a repeated control keeps the well on the limit.
    """
    w, pipe = ctl.model.reservoir.wells[0], ctl.model.wells["P"]
    ctl.model.physics.engine.X[4] = 50.0
    ctl.set("P", WellControlSpec(status="shut"))
    ctl.cf.assert_called_once_with(ctl.model, "P", scale=0.0)
    assert ctl.log == [(BHP, 50.0, False)] and ctl.mode == {"P": "shut"}  # THP is held
    assert np.asarray(w.phases_vels).tolist() == [0.0] * 4
    assert np.asarray(w.phases_vels_ders).tolist() == [0.0] * 16
    limits = dict(rate=100.0, thp=15.0, bhp=200.0)
    ctl.set("P", WellControlSpec(**limits))
    ctl.cf.assert_called_with(ctl.model, "P", cf=[0.0, 5.0])
    pipe.reset_pipe_state.assert_called_once()
    assert (ctl.mode["P"], ctl.datum["P"]) == ("rate", 2)
    assert ctl.log[-1] == (RATE, 100.0, False)
    assert attempt(ctl, 40.0, 250.0, -90.0, 0.0) == (False, [])  # within the limits
    # A THP below the limit switches the well, but not again in the repeated timestep.
    assert attempt(ctl, 10.0, 250.0, -100.0, 1.0) == (True, [(BHP, 15.0, False)])
    assert attempt(ctl, 15.0, 245.0, -87.5, 1.0) == (False, [])
    # A BHP 10 bar below the limit raises the THP target by 10 bar, without a switch.
    assert attempt(ctl, 15.0, 190.0, -75.0, 2.0) == (False, [(BHP, 25.0, False)])
    ctl.set("P", WellControlSpec(**limits))  # the same control keeps P on its limit
    assert (ctl.mode["P"], ctl.log[-1]) == ("limit", (BHP, 25.0, False))
    # A rate above the target switches the well back, once per timestep start.
    assert attempt(ctl, 25.0, 200.0, -110.0, 3.0) == (True, [(RATE, 100.0, False)])
    assert attempt(ctl, 30.0, 210.0, -110.0, 3.0) == (False, [])
    assert ctl.switched == {"P": 3.0}
    ctl.set("P", WellControlSpec(status="shut"))
    ctl.cf.assert_called_with(ctl.model, "P", scale=0.0)
    assert (ctl.mode["P"], ctl.log[-1]) == ("shut", (BHP, 30.0, False))


def test_controller_stop(ctl):
    """Check that stopping a shut DFM injector restores its WIs and closes its wellhead as for a producer."""
    ctl.set("P", WellControlSpec(status="shut"))
    ctl.set("P", WellControlSpec(status="stop", is_inj=True))
    assert (ctl.cf.call_count, ctl.mode["P"]) == (2, "stop")
    assert ctl.log[-1] == (well_control_iface.MASS_RATE, 0.0, False)
    ctl.model.wells["P"].reset_pipe_state.assert_called_once()
    assert attempt(ctl, 10.0, 20.0, 0.0, 0.0) == (False, [])  # below both limits
    ctl.set("P", WellControlSpec(rate=100.0, thp=15.0))
    assert (ctl.cf.call_count, ctl.mode["P"]) == (2, "rate")


def test_controller_thp_control(ctl):
    """
    Check that a DFM producer without a rate target runs on its THP limit and never switches.

    At each converged state its THP target becomes the larger of the THP limit and the THP that holds the BHP limit.
    """
    ctl.set("P", WellControlSpec(thp=40.0, bhp=200.0))
    assert (ctl.mode["P"], ctl.log[-1]) == ("limit", (BHP, 40.0, False))
    assert attempt(ctl, 40.0, 250.0, -110.0, 0.0) == (False, [(BHP, 40.0, False)])
    assert attempt(ctl, 40.0, 190.0, -110.0, 1.0) == (False, [(BHP, 50.0, False)])


def test_controller_injector(ctl):
    """Check the switching rules of a DFM injector, whose THP and BHP limits are maximum pressures."""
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
    """Check that the default BHP segment is the shallowest one with a WI > 0, in either order of the records."""
    res = ctl.model.reservoir
    res.mesh.depth[raised] = 980.0  # segment raised - 2 becomes the shallowest
    res.wells[0].perforations = [(0, 1, 3.0, 0.0), (1, 0, 5.0, 0.0)][::order]
    ctl.set("P", WellControlSpec(rate=1.0, bhp=1.0))
    assert ctl.datum["P"] == datum


@pytest.mark.parametrize("phase", ["G", "L", None])
@pytest.mark.parametrize("inj", [False, True])
@pytest.mark.parametrize("dfm", [True, False])
def test_rate_formula(dfm, inj, phase):
    """Check WellController.rate() against its formula for DFM and EPM producers and injectors, per phase and total."""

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
    w.phases_vels = [1.0, 7.0, 3.0, 9.0]  # gas at interfaces 0 and 1, then liquid
    res = SimpleNamespace(wells=[w], mesh=SimpleNamespace(n_blocks=2))
    kw = dict(rate_type=well_control_iface.MASS_RATE, phase_name=phase, is_inj=inj)
    c = WellController(SimpleNamespace(physics=ph, reservoir=res))
    c.controls["P"] = c.applied["P"] = WellControlSpec(rate=1.0, **kw)  # as if applied
    if dfm:  # MASS_RATE operators 6 and 7, for gas and liquid
        q = {"G": 7 * 1.0, "L": 8 * 3.0, None: 7 * 1.0 + 8 * 3.0}[phase]
    else:  # operators 2 and 3, times the pressure difference 10 - 20 bar
        q = {"G": 3, "L": 4, None: 7}[phase] * (10.0 - 20.0)
    assert c.rate("P") == 0.5 * (10.0 if inj else 20.0) * q


def test_controller_epm(epm):
    """
    Check the rules for switching, shutting and reopening an EPM well, whose BHP is the pressure of its head block.

    Without a rate target the well starts on its BHP limit before the engine has a state, and an injector control starts
    on its rate target after the producer was on its limit. A shut EPM well gets a zero mass rate, and a THP limit or a
    BHP segment raises ValueError.
    """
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
    epm.set("P", WellControlSpec(rate=120.0, bhp=200.0))  # keeps P on its limit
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
    """Check that an EPM well switches only when it passes its BHP limit or rate target by more than the tolerance."""
    tolerances = dict(pressure_tol=0.1, rate_tol=1e-3)
    epm.set("P", WellControlSpec(rate=100.0, bhp=200.0, **tolerances))
    assert attempt(epm, 199.95, 0.0, -100.0, 0.0) == (False, [])
    assert attempt(epm, 199.85, 0.0, -100.0, 1.0) == (True, [(BHP, 200.0, False)])
    assert attempt(epm, 200.0, 0.0, -100.05, 2.0) == (False, [(BHP, 200.0, False)])
    assert attempt(epm, 200.0, 0.0, -100.2, 3.0) == (True, [(RATE, 100.0, False)])


def test_controller_failed_attempt(epm):
    """Check that switch(failed=True) moves a well onto a violated limit but leaves a well on its limit unchanged."""
    epm.set("P", WellControlSpec(rate=100.0, bhp=200.0))
    epm.model.physics.engine.X[4], epm.q = 150.0, -100.0
    assert (epm.switch(0.0, failed=True), epm.log[-1]) == (True, (BHP, 200.0, False))
    epm.model.physics.engine.X[4], epm.q, n = 210.0, -150.0, len(epm.log)
    assert (epm.switch(1.0, failed=True), len(epm.log)) == (False, n)
    assert epm.switch(1.0) and epm.log[-1] == (RATE, 100.0, False)  # converged


def test_controller_follow(ctl, epm):
    """Check that follow() updates the THP target of a DFM well on its BHP limit, but not of other wells."""
    x = ctl.model.physics.engine.X
    x[[4, 8]] = 40.0, 190.0
    ctl.set("P", WellControlSpec(rate=100.0, bhp=200.0))
    n = len(ctl.log)
    ctl.follow()
    assert len(ctl.log) == n  # unchanged on its rate target
    ctl.set("P", WellControlSpec(bhp=200.0))
    assert ctl.log[-1] == (BHP, 50.0, False)
    x[[4, 8]] = 50.0, 199.0  # the iterate's BHP is 1 bar below the limit
    ctl.follow()
    assert ctl.log[-1] == (BHP, 51.0, False)
    epm.set("P", WellControlSpec(bhp=200.0))
    epm.follow()
    assert epm.log == [(BHP, 200.0, False)]


def test_controller_starts_by_type(epm):
    """Check that a DFM control waits for the start of the DFM wells, after which new controls apply at once."""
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
    """
    Check which DFM controls the start of the EPM wells applies early, before the engine initializes the blocks.

    Rate targets, THP limits and stops need no state and apply early. Shut wells and wells with a BHP limit wait.
    """
    ctl = fake_controller(monkeypatch, ms_well.MS_Type.DFM)
    specs = [(dict(rate=1.0), True), (dict(thp=10.0), True), (dict(status="stop"), True),
             (dict(status="shut"), False), (dict(rate=1.0, bhp=200.0), False)]  # fmt: skip
    for spec, early in specs:
        ctl.started.clear(), ctl.mode.clear()
        ctl.controls = {"P": WellControlSpec(**spec)}
        ctl.start(ms_well.MS_Type.EPM)
        assert ("P" in ctl.mode) == early, spec


def test_controller_queued_after_early_dfm_start(monkeypatch):
    """
    Check that a rate target set between the early and the regular start of a DFM well waits and then applies.

    The well starts early on its THP limit and does not stay there, because it never switched from a rate target.
    """
    ctl = fake_controller(monkeypatch, ms_well.MS_Type.DFM)
    ctl.started.clear(), ctl.mode.clear()
    ctl.controls = {"P": WellControlSpec(thp=10.0)}
    ctl.start(ms_well.MS_Type.EPM)
    ctl.set("P", WellControlSpec(rate=100.0, thp=10.0))
    assert (ctl.mode["P"], ctl.log[-1]) == ("limit", (BHP, 10.0, False))  # queued
    ctl.start(ms_well.MS_Type.DFM)
    assert (ctl.mode["P"], ctl.log[-1]) == ("rate", (RATE, 100.0, False))


def test_controller_bhp_only_dfm(ctl):
    """Check that a DFM well with only a BHP limit starts on the THP target that holds that limit."""
    ctl.model.physics.engine.X[[4, 8]] = 40.0, 100.0
    ctl.set("P", WellControlSpec(bhp=200.0))
    assert (ctl.mode["P"], ctl.datum["P"]) == ("limit", 2)
    assert ctl.log[-1] == (BHP, 140.0, False)


def test_controller_errors(ctl):
    """
    Check that invalid controls raise and leave the well unchanged, also a shut one.

    WellControlSpec raises ValueError for invalid fields, and the controller for an unknown well, phase or segment, a
    shut that set_connection_factors refuses, and a reopen whose BHP settings or composition do not fit the well.
    """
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
    """
    StaticPipe model with the solvers of PipeWater, whose DFM well 'D' runs under a control in timesteps of 10 s.

    ``solver`` sets fields of the nonlinear solver spec, and ``control`` holds the keywords of set_well_control.
    """

    def __init__(self, folder, restart=False, solver=None, **control):
        self.control, self.solver = control, solver or {}
        super().__init__()
        self.ts_control.dt_first = self.ts_control.dt_max = DT
        self.init(restart=restart)
        self.set_output(output_folder=str(folder), save_initial=False)
        if not restart:  # on a restart, load_restart_data initializes the engine
            self.physics.engine.enable_flux_output()

    def set_solver(self):
        PipeWater.set_solver(self)
        for field, value in self.solver.items():
            setattr(self.nonlinear_solver.spec, field, value)

    def set_well_controls(self):
        self.set_well_control("D", **self.control)

    def steps(self, n):
        """
        Run n timesteps of 10 s and return the pressures, the mass-balance error and the outflow of the pipe.

        The pressures are the THP and the pressure of segment 1 [bar] after each timestep, an array (n, 2). The error
        [kmol] is the change of the water in the pipe below the wellhead minus its inflow plus its outflow.
        """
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
    """Check that after init(restart=True) a shut DFM well waits for load_restart_data, as the engine has no state."""
    m = Controlled(tmp_path, restart=True, status="shut")
    assert (
        ms_well.MS_Type.DFM not in m.well_controller.started
        and "D" not in m.well_controller.mode
    )
    assert m.well_controller.controls["D"].status == "shut"


def attempts(m):
    """Return a list that records each later timestep attempt of ``m`` as (t, dt, converged, control_switched)."""
    out, solver = [], m.nonlinear_solver
    run = solver.run_timestep

    def recorded(dt, t, verbose=None):
        out.append((t, dt, run(dt, t, verbose), solver.status.control_switched))
        return out[-1][2]

    solver.run_timestep = recorded
    return out


def test_thp_limit_and_back(tmp_path):
    """
    Check that a DFM producer switches to its THP limit and back to its rate target.

    It cannot deliver 5000 kmol/day at its THP limit of 97 bar, so the first attempt switches it and is repeated with
    the same dt. A target of 1000 kmol/day switches it back the same way.
    """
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
    """
    Check that the controller's rate of a DFM well equals the rate that the engine controls.

    For a producer and an injector, it equals the signed target plus the residual of the wellhead's rate equation, and
    minus the flux from segment 1 into the wellhead.
    """
    kw = dict(is_inj=True, inj_composition=[], inj_temp=330.0) if inj else {}
    m = Controlled(tmp_path, rate=200.0, **kw)
    m.steps(3)
    w, rhs = m.reservoir.wells[0], np.asarray(m.physics.engine.RHS)
    q, head = m.well_controller.rate("D"), w.well_head_idx
    residual = rhs[head * m.physics.n_vars]  # row of the wellhead's control equation
    assert q == pytest.approx((200.0 if inj else -200.0) + residual, rel=0, abs=1e-9)
    assert q == pytest.approx(-fluxes(m)[link(m, w.well_body_idx, head)], rel=1e-9)


def test_bhp_limit_lag(tmp_path):
    """
    Check the THP target of a DFM producer on its BHP limit when the Newton iterations do not update it.

    With well_target_iterations = 0, each THP from the third timestep on is the previous THP plus the BHP limit minus
    the previous BHP, which keeps the BHP within 1e-3 bar of the limit.
    """
    m = Controlled(
        tmp_path, solver=dict(well_target_iterations=0), rate=5000.0, bhp=97.9
    )
    p, *_ = m.steps(5)
    c, stats = m.well_controller, m.nonlinear_solver.stats
    assert (c.datum["D"], c.mode["D"], stats.n_control_switches) == (1, "limit", 1)
    target = p[:-1, 0] + 97.9 - p[:-1, 1]  # THP target of each next timestep
    np.testing.assert_allclose(p[2:, 0], target[1:], rtol=0, atol=1e-8)
    np.testing.assert_allclose(p[:, 1], 97.9, rtol=0, atol=1e-3)


def test_bhp_limit_follows_iterate(tmp_path):
    """Check that updating the THP target in the first Newton iterations holds the BHP at its limit."""
    m = Controlled(tmp_path, rate=5000.0, bhp=97.9)
    p, *_ = m.steps(5)
    assert m.well_controller.mode["D"] == "limit"
    np.testing.assert_allclose(p[:, 1], 97.9, rtol=0, atol=1e-5)


def test_stop(tmp_path):
    """Check that stopping a DFM producer stops the flow at its wellhead and keeps its WIs."""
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
    """
    Check shutting and reopening a DFM producer that is shut from init().

    While shut, its connections have a WI of 0, the Pipe is not evaluated and the THP stays constant. Reopening restores
    ``cf_open`` and resets the pipe once, and a second shut and reopen restores mesh.tran bit for bit.
    """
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
    """
    Controlled model whose DFM well 'D' is built with add_well and add_perforation instead of a trajectory.

    Its vertical pipe has a 1 m wellhead control volume above one control volume per cell of the middle column, centred
    on and perforated in that cell. ``wi`` holds the WIs that add_perforation wrote.
    """

    def set_wells(self):
        from darts.pipes.define_pipe_geometry import TrajectoryPipeGeometry
        from darts.pipes.pipe import Pipe
        from darts.pipes.set_initial_conditions import LinearAmbientTemperature

        res, z = self.reservoir, np.array([1000.0, 1001.0, 1019.0, 1041.0, 1059.0])
        xyz = np.c_[np.full((z.size, 2), 30.0), z]  # faces with MD = TVD = z
        pipe = TrajectoryPipeGeometry("D", z, z, (z[1:] + z[:-1]) / 2, xyz, 0.15)
        res.add_well("D", ms_well.MS_Type.DFM, well_geometry=pipe)
        for k in (1, 2, 3):  # control volume k in cell (2, 2, k)
            res.add_perforation("D", (2, 2, k), well_seg_idx=k + 1, well_diameter=0.15)
        self.wi = [p[2] for p in res.wells[0].perforations]
        fluid = {"phases_names": ["L"], "phases_compositions": [[1.0]]}
        fluid["pipe_intervals"] = [[z[0], z[-1]]]
        head = (1.0 + 0.0961 * pipe.TVD_segments[0], 330.0, 0.0, 0)  # like the cells
        ic = LinearAmbientTemperature(
            "D", pipe, self.physics, *head, "segment_idx", fluid
        )
        dfm = dict(drift_flux_model="tang_2019")
        self.wells = {"D": Pipe("D", pipe, self.physics, res, ic, **dfm)}


def test_legacy_shut_and_reopen(tmp_path):
    """
    Check shutting and reopening a DFM producer built with add_well and add_perforation.

    Shut from init(), its three connections have a WI of 0 and its THP stays constant. Reopening restores the written
    WIs and measures the BHP at segment 1, its shallowest connection, and the well then meets its rate target.
    """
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
    """Check that a DFM injector switches to its THP limit and back to its rate target."""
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
    """
    Water box with an EPM producer 'E', built with add_well and add_perforation, run in timesteps of DT_EPM.

    ``constraint`` [bar] sets an engine BHP constraint on 'E' before its control, and ``control`` holds the keywords of
    set_well_control. Without them the well gets neither.
    """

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
        """Run n timesteps of DT_EPM and return the BHP [bar] of well 'E' after each."""
        p = []
        for _ in range(n):
            self.run(DT_EPM, **QUIET)
            p.append(self.well_controller.pressure("E"))
        return np.array(p)


def test_epm_bhp_limit_and_back(tmp_path):
    """
    Check that an EPM producer switches to its BHP limit and back to its rate target.

    It cannot deliver 2000 kmol/day at its BHP limit of 249 bar, so the first attempt switches it and is repeated with
    the same dt. It then holds the limit exactly, and a target of 400 kmol/day switches it back the same way.
    """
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
    """Check that DartsModel.reset puts an EPM well that switched to its BHP limit back on its rate target."""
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
    """Check that the controller's rate of an EPM well equals the rate that the engine controls."""
    injector = dict(is_inj=True, inj_composition=[]) if inj else {}
    m = EPMBox(tmp_path, rate=500.0, **injector)
    m.steps(2)
    w, rhs = well(m, "E"), np.asarray(m.physics.engine.RHS)
    q, head = m.well_controller.rate("E"), w.well_head_idx
    residual = rhs[head * m.physics.n_vars]  # row of the head block's control equation
    assert q == pytest.approx((500.0 if inj else -500.0) + residual, rel=0, abs=1e-9)
    assert q == pytest.approx(-fluxes(m)[link(m, w.well_body_idx, head)], rel=1e-9)


def test_epm_shut_reopen_and_stop(tmp_path):
    """
    Check shutting, reopening and stopping an EPM producer.

    Shut from init(), its connections have a WI of 0 and its head link carries no flow. Reopened, it gets its WIs of 10
    back and meets its rate target. Stopped, it keeps them while its head link carries almost no flow.
    """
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
    """Check that the controller turns off an engine BHP constraint set directly on the engine well."""
    m = EPMBox(tmp_path, constraint=249.9, rate=2000.0)
    e = well(m, "E")
    assert e.constraint.get_well_control_type() == well_control_iface.NONE
    p = m.steps(2)
    assert np.all(p < 249.9)
    assert m.well_controller.rate("E") == pytest.approx(-2000.0, rel=1e-9)
    assert e.control.get_well_control_type() == RATE


def test_epm_well_needs_a_control(tmp_path):
    """Check that an EPM well without a control stops init() and that physics.set_well_controls is not supported."""
    with pytest.raises(ValueError, match=r"EPM wells \['E'\] have no control"):
        EPMBox(tmp_path / "none")
    m = EPMBox(tmp_path / "rate", rate=500.0)
    with pytest.raises(NotImplementedError, match="DartsModel.set_well_control"):
        m.physics.set_well_controls(
            wctrl=well(m, "E").control, control_type=BHP, is_inj=False, target=200.0
        )


def test_epm_idata_schedule(tmp_path):
    """
    Check that set_well_controls_idata applies the due controls of idata.well_data through set_well_control.

    Each control applies once and in order, a rate control's BHP constraint becomes a BHP limit, and of two controls due
    by one call the later stays. Without a schedule the well keeps its control.
    """
    from darts.input.input_data import WellData

    m = EPMBox(tmp_path, rate=500.0)
    m.idata = SimpleNamespace(well_data=WellData())
    m.set_well_controls_idata(0.0)  # without a schedule, E keeps its control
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
    ):  # Both are due by day 3. They apply in order and the last stays.
        m.idata.well_data.add_prd_bhp_control("E", bhp=bhp, time=t)
    m.set_well_controls_idata(3.0)
    assert m.well_controller.controls["E"].bhp == 235.0
    assert m.idata.well_data.wells_next_control_idx["E"] == 4


class RHSBox(Model):
    """Water box of 3 x 1 x 1 cells without wells, with a water source of Q kmol/day in cell 0 from set_rhs_flux."""

    Q = 5.0  # [kmol/day]

    def __init__(self, folder):
        super().__init__(
            struct(3, 1, 1, 10.0, 10.0, 10.0), lambda res: None, folder, dt=0.1
        )

    def set_rhs_flux(self, t=None):
        rhs = np.zeros(self.reservoir.mesh.n_blocks * self.physics.n_vars)
        rhs[0] = -self.Q  # injects Q into the water equation of cell 0
        return rhs


def test_rhs_sources_without_wells(tmp_path):
    """Check that set_rhs_flux adds Q·t of water to a model without wells, which needs no well control."""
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
    """
    Check switch_on_failure for an EPM producer whose BHP limit cannot deliver its rate target.

    With 2 Newton iterations the first attempt fails. With switch_on_failure the well then switches to its BHP limit and
    the repeated timestep converges, and without it the timestep fails.
    """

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
