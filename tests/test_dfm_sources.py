"""
Per-attempt sources of DFM wells (``DFMWellModel.dfm_sources``) on the models of
``models/dfm_well``.

- A run with the sources in ``dfm_sources`` assembles the systems of the same run with
  them in a ``set_rhs_flux`` that a subclass adds, through a cut timestep: the Jacobian
  and the final state on raw bits, the residual under ``==``, since the dense add of
  ``set_rhs_flux`` turns its -0.0 entries into +0.0. This covers the mass and energy
  rows of the coupled model with the Python backend and two wells, one native and one
  evaluated in Python, which updates its source rate inside the assembly. ``dfm_sources``
  runs once per attempt, and not at all with an overriding ``set_rhs_flux``.
- The engine adds ``rates * dt`` to the rows of the source block only, unless the block
  is the head of a well with a control: from a NONE control through a rate control and
  back, the source acts, is skipped with one warning, and acts again. A run across the
  switch to a rate control assembles the systems of a run whose rates vanish there.
- The first call fixes the blocks until the next reset, and ``engine.dfm_src`` keeps its
  buffer across ``engine.init``.
"""

import importlib.util
import shutil
import warnings
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("darts.engines")

COUPLED = Path(__file__).resolve().parents[1] / "models" / "dfm_well"
COUPLED = COUPLED / "2ph_1comp_coupled_dfm_well_reservoir"
OBL = dict(prop_eval_method="OBL")
DT = 1 / 86400  # day
OFF = dict(save_well_data=False, save_well_data_after_run=False, verbose=0)
OFF.update(save_reservoir_data=False)


class _Done(Exception):
    """Ends a run after its accepted timesteps."""


def coupled_class(work, patch):
    """The Model of the coupled model, in a copy of its folder at work, the current
    directory."""
    from darts.engines import redirect_darts_output

    shutil.copytree(COUPLED, work)
    patch.chdir(work)
    spec = importlib.util.spec_from_file_location(f"dfm_{work.name}", work / "model.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    redirect_darts_output("run.log")
    return module.Model


def dense(cls):
    """cls with its sources in set_rhs_flux, a dense array at every Newton iteration."""

    class Dense(cls):
        def set_rhs_flux(self, t=None):
            nv = self.physics.n_vars
            flux = np.zeros(self.reservoir.mesh.n_blocks * nv)
            for block, rates in cls.dfm_sources(self, t):
                flux[block * nv : (block + 1) * nv] = rates
            return flux

    return Dense


def two_wells(cls):
    """The coupled model cls with the wells I1, native, and I2, evaluated in Python, each
    with a ramp-up source of its own at its wellhead."""
    from darts.engines import ms_well
    from darts.pipes.define_pipe_geometry import PipeGeometry
    from darts.pipes.pipe import Pipe
    from darts.pipes.ramp_up_rate import RampUpRate
    from darts.pipes.set_initial_conditions import LinearAmbientTemperature

    class TwoWells(cls):
        def set_wells(self):
            gas = dict(phases_names=["G"], phases_compositions=[[1.0]])
            fluid = dict(composition=np.array([1.0]), phase_name="G", pressure=60.0)
            fluid["temperature"] = 283.15
            dt0, ph, res = self.ts_control.dt_first, self.physics, self.reservoir
            for name, backend, rate in (("I1", "native", 3e4), ("I2", "python", 2e4)):
                geom = PipeGeometry(
                    name, 50 * np.ones(41), self.well_1_ID, 0.0, 2.032e-5
                )
                gas["pipe_intervals"] = [[0, geom.pipe_length]]
                ic = LinearAmbientTemperature(name, geom, ph, 7.8, 288.15, 0.03, 0, gas)
                ramp = RampUpRate(
                    name, geom, ph, dt0, 0, "inflow", rate, 3 / 1440, dict(fluid)
                )
                self.wells[name] = Pipe(
                    name, geom, ph, res, ic, {"ramp": ramp}, backend=backend, **OBL
                )
                res.add_well(name, ms_well.MS_Type.DFM, well_geometry=geom)
                res.add_perforation(
                    name, (1, 1, 1), well_seg_idx=41, well_diameter=geom.pipe_ID
                )

        def dfm_sources(self, t):
            mw, sources = self.physics.property_containers[0].Mw, []
            for w in self.reservoir.wells:
                ramp = self.wells[w.name].source_sinks["ramp"]
                comp, block = ramp.inj_fluid_props["composition"], w.well_head_idx
                potential = self.reservoir.mesh.cell_spe[block] * np.sum(mw * comp)
                energy = ramp.inj_fluid_props["molar_enthalpy"] + potential
                sources.append((block, -np.append(comp, energy) * ramp.current_rate))
            return sources

    return TwoWells


def make(cls):
    m = cls()
    m.init(platform="cpu")
    m.set_output()
    return m


def record_systems(m):
    """The list that gets (dt, t, RHS, Jacobian values) of every assembly of m."""
    e, systems, apply = m.physics.engine, [], m.apply_rhs_flux

    def apply_rhs_flux(dt, t):
        apply(dt, t)
        systems.append((dt, t, np.array(e.RHS), np.array(e.jac_vals)))

    m.apply_rhs_flux = apply_rhs_flux
    return systems


def assert_same_systems(a, b):
    """The same dt and t, the residual under == and the Jacobian on raw bits."""
    assert len(a) == len(b) > 0
    for k, (x, y) in enumerate(zip(a, b, strict=True)):
        assert x[:2] == y[:2], k
        assert np.array_equal(x[2], y[2]), k
        assert x[3].tobytes() == y[3].tobytes(), k


def run_with_a_cut(m, steps, cut):
    """Run m for steps accepted timesteps, the cut-th call of the Newton pre-routines
    failing its attempt. Returns the systems, the final X, the attempts and the calls of
    m.dfm_sources."""
    from darts.nonlinear_solvers import RecoverableEvaluationError

    e, systems, n = m.physics.engine, record_systems(m), dict(pre=0, attempt=0, hook=0)
    after, assemble = m.after_converged_timestep, m.assemble_dfm_linear_system
    hook = m.dfm_sources

    def after_converged_timestep():
        after()
        if e.n_accepted_steps == steps:
            raise _Done

    def assemble_dfm_linear_system(dt, t, iter_counter):
        n["attempt"] += iter_counter == 0
        return assemble(dt, t, iter_counter)

    def dfm_sources(t):
        n["hook"] += 1
        return hook(t)

    def forced_cut(solver, dt, t, iteration):
        n["pre"] += 1
        if n["pre"] == cut:
            raise RecoverableEvaluationError("forced cut")

    m.after_converged_timestep = after_converged_timestep
    m.assemble_dfm_linear_system = assemble_dfm_linear_system
    m.dfm_sources = dfm_sources
    m.nonlinear_solver.spec.pre_routines.append(forced_cut)
    with pytest.raises(_Done):
        m.run(**OFF)
    assert m.nonlinear_solver.stats.n_timesteps_wasted == 1
    return systems, np.array(e.X), n["attempt"], n["hook"]


def python_backend(patch):
    """Evaluate every Pipe in Python."""
    from darts.pipes.pipe import Pipe

    init, kw = Pipe.__init__, dict(backend="python", **OBL)
    patch.setattr(Pipe, "__init__", lambda s, *a, **k: init(s, *a, **{**k, **kw}))


@pytest.mark.parametrize("case", ["coupled_python", "two_wells_mixed"])
def test_sources_equal_set_rhs_flux_through_a_cut(case, tmp_path, monkeypatch):
    runs = {}
    for kind in ("sources", "set_rhs_flux"):
        with monkeypatch.context() as patch:
            cls = coupled_class(tmp_path / kind, patch)
            if case == "two_wells_mixed":
                cls = two_wells(cls)
            else:
                python_backend(patch)
            m = make(dense(cls) if kind == "set_rhs_flux" else cls)
            runs[kind] = run_with_a_cut(m, steps=16, cut=12)
            wells = m.reservoir.wells
            if kind == "sources":
                # once per attempt, with the mass and energy rates of every well
                assert runs[kind][3] == runs[kind][2]
                assert m._dfm_src_blocks == [w.well_head_idx for w in wells]
                assert m._dfm_src.shape == (len(wells), 2) and m._dfm_src.all()
            else:
                assert runs[kind][3] == 0 and m._dfm_src_blocks is None
                assert m.physics.engine.dfm_src.shape == (0, 2)
    assert_same_systems(runs["sources"][0], runs["set_rhs_flux"][0])
    assert runs["sources"][1].tobytes() == runs["set_rhs_flux"][1].tobytes()


def set_rate_control(m):
    from darts.engines import well_control_iface as wci

    m.physics.set_well_controls(
        wctrl=m.reservoir.wells[0].control,
        control_type=wci.MASS_RATE,
        is_inj=True,
        phase_name="G",
        target=2 * 86400.0,
        inj_composition=[1 - 1e-10],
    )


def warnings_in_log(work):
    """The warnings about skipped sources in the log of the model in the folder work."""
    from darts.engines import write_to_darts_output

    write_to_darts_output("")  # flushes the stream
    text = (work / "run.log").read_text()
    return text.count("sources on the head block of a controlled well")


def test_source_on_a_controlled_head_is_skipped_with_one_warning(dfm_model, tmp_path):
    """From a NONE control through a rate control and back, at one state of the vertical
    model: the source adds rates * dt to the head block only, is skipped with one warning
    under the rate control, and acts again."""
    from darts.engines import well_control_iface as wci

    m, log = dfm_model(60 / 86400), tmp_path / "vertical_0"
    e, ph, w = m.physics.engine, m.physics, m.reservoir.wells[0]
    t, a = e.t, w.well_head_idx * ph.n_vars
    assert m.assemble_dfm_linear_system(DT, t, 0) == 0
    rates = np.array(m._dfm_src)
    assert m._dfm_src_blocks == [w.well_head_idx] and rates[0, 0] < 0

    def residuals():
        """The residual with the rates and without them, after an assembly in which a
        new control updates the wellhead."""
        m._dfm_src[:] = rates
        assert m.assemble_dfm_linear_system(DT, t, 1) == 0
        assert m.assemble_dfm_linear_system(DT, t, 1) == 0
        with_source = np.array(e.RHS)
        m._dfm_src[:] = 0.0
        assert m.assemble_dfm_linear_system(DT, t, 1) == 0
        return with_source, np.array(e.RHS)

    def assert_source_acts():
        with_source, without = residuals()
        assert (with_source[a : a + ph.n_vars] != without[a : a + ph.n_vars]).any()
        without[a : a + ph.n_vars] += rates[0] * DT
        assert np.array_equal(with_source, without)

    assert_source_acts()
    assert warnings_in_log(log) == 0
    set_rate_control(m)
    with_source, without = residuals()
    assert with_source.tobytes() == without.tobytes()
    assert warnings_in_log(log) == 1
    residuals()
    assert warnings_in_log(log) == 1
    w.control = wci(
        ph.n_vars, ph.n_ops, ph.thermal, ph.well_ctrl_itor, ph.thermal_var_itor
    )
    assert_source_acts()
    assert warnings_in_log(log) == 1


def test_run_across_a_switch_to_rate_control(dfm_model, tmp_path):
    """A run whose control turns from NONE into a rate assembles the systems of a run
    whose source rates vanish at the switch, and warns once."""
    runs = {}
    for k, kind in enumerate(("skipped", "vanishes")):
        m, log = dfm_model(), tmp_path / f"vertical_{k}"
        hook, switched = m.dfm_sources, []
        if kind == "vanishes":
            m.dfm_sources = lambda t, hook=hook, switched=switched: [
                (block, 0.0 * rates if switched else rates) for block, rates in hook(t)
            ]
        systems = record_systems(m)
        m.ts_control.dt_max = 2 / 86400
        assert m.run(30 / 86400, **OFF) == 0
        n_before = len(systems)
        assert warnings_in_log(log) == 0 and m._dfm_src.any()
        set_rate_control(m)
        switched.append(True)
        assert m.run(10 / 86400, **OFF) == 0
        assert warnings_in_log(log) == 1 and len(systems) > n_before
        runs[kind] = systems, np.array(m.physics.engine.X)
    assert_same_systems(runs["skipped"][0], runs["vanishes"][0])
    assert runs["skipped"][1].tobytes() == runs["vanishes"][1].tobytes()


def test_a_body_or_reservoir_source_acts_under_a_rate_control(dfm_model, tmp_path):
    """Only the head block of the controlled well skips a source: one on the next segment
    and one in a reservoir block act, without a warning."""
    m = dfm_model()
    e, nv, head = m.physics.engine, m.physics.n_vars, m.reservoir.wells[0].well_head_idx
    set_rate_control(m)
    blocks, rates = [head + 1, 0], np.array([-1.0, -2.0])
    m.dfm_sources = lambda t: [(block, rates) for block in blocks]
    assert m.assemble_dfm_linear_system(DT, 0.0, 0) == 0
    assert m.assemble_dfm_linear_system(DT, 0.0, 1) == 0
    with_source = np.array(e.RHS)
    m._dfm_src[:] = 0.0
    assert m.assemble_dfm_linear_system(DT, 0.0, 1) == 0
    without = np.array(e.RHS)
    for block in blocks:
        without[block * nv : (block + 1) * nv] += rates * DT
    assert np.array_equal(with_source, without)
    assert warnings_in_log(tmp_path / "vertical_0") == 0


def test_the_first_call_fixes_the_blocks_until_reset(dfm_model):
    from darts.engines import index_vector

    m = dfm_model()
    e, nv, n_blocks = m.physics.engine, m.physics.n_vars, m.reservoir.mesh.n_blocks
    head = m.reservoir.wells[0].well_head_idx
    assert m.assemble_dfm_linear_system(DT, 0.0, 0) == 0
    view = e.dfm_src
    assert view.shape == (1, nv) and np.shares_memory(view, m._dfm_src)
    m.dfm_sources = lambda t: [(head + 1, np.zeros(nv))]
    with pytest.raises(ValueError, match="hold until the next reset"):
        m.assemble_dfm_linear_system(DT, 0.0, 0)
    for blocks in ([-1], [n_blocks], [head, head + 1]):
        with pytest.raises(ValueError):
            e.set_dfm_source_blocks(index_vector(blocks))

    m.reset()
    assert m._dfm_src is None and e.dfm_src.shape == (0, nv)
    view[0] = 1.0
    assert m.assemble_dfm_linear_system(DT, 0.0, 0) == 0
    assert m._dfm_src_blocks == [head + 1]
    assert np.shares_memory(view, m._dfm_src) and not view.any()


def test_a_class_with_both_hooks_keeps_set_rhs_flux_and_warns(tmp_path, monkeypatch):
    cls = coupled_class(tmp_path / "work", monkeypatch)
    with warnings.catch_warnings():
        warnings.filterwarnings("error", ".*keeps set_rhs_flux")
        make(dense(cls))  # replaces the dfm_sources of its parent

    class Both(cls):
        def dfm_sources(self, t):
            raise AssertionError("not called")

        def set_rhs_flux(self, t=None):
            return np.zeros(self.reservoir.mesh.n_blocks * self.physics.n_vars)

    with pytest.warns(UserWarning, match="keeps set_rhs_flux"):
        m = make(Both)
    assert m.assemble_dfm_linear_system(DT, 0.0, 0) == 0
    assert m._dfm_src is None


def test_shim_writes_the_sources_of_a_copied_newton_loop(dfm_model):
    """A copied Newton loop calls the deprecated update_dfm_well_vels_and_ders and
    engine.assemble_linear_system: the residual holds the sources of the attempt."""
    m = dfm_model(60 / 86400)
    e = m.physics.engine
    m._dfm_src[:] = 0.0
    with pytest.warns(DeprecationWarning):
        m.update_dfm_well_vels_and_ders(DT, e.t, 0)
    assert m._dfm_src.any()
    assert e.assemble_linear_system(DT) == 0
    shim = np.array(e.RHS)
    assert m.assemble_dfm_linear_system(DT, e.t, 0) == 0
    assert np.array(e.RHS).tobytes() == shim.tobytes()
