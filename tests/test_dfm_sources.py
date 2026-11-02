"""
Per-attempt sources of DFM wells (``DFMWellModel.dfm_sources``) on the models of
``models/dfm_well``, and the native linear IPR (``LinearDFMWellIPR``).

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
- On a CO2-H2O model with two-phase blocks in P, PT, PH and PS, and with a liquid upstream
  block, injecting and producing, the rows and Jacobian blocks the IPR connection adds
  against central differences of its residual, and against the Python reference
  ``LinearDFMWellIPR.apply_python``. A run with the native IPR ends on the state of a run
  with the reference.
- An IPR connection on the head block of a controlled well is skipped on both its blocks,
  and shares the one warning of the sources.
- The native lateral heat, at every assembly of a PT run through a cut timestep and a NONE
  -> rate -> NONE switch, against the Python assembler at the same state: the Jacobian and
  the other rows on raw bits, the energy rows to the rounding of the temperature operator.
  The energy rows of PH, PT and PS models against central differences of the residual. A
  controlled head block takes no heat, without a warning.
- The skip of a controlled head is per well and holds under a rate and a BHP control.
- A term created or changed after the last reset, or a second instance on a perforation,
  raises.
- From iteration 1 on, the 4 public models run no DFM Python.
"""

import importlib.util
import shutil
import sys
import warnings
from collections import Counter
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("darts.engines")

TESTS = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location(
    "two_phase_ipr", TESTS / "dfm_scenarios" / "two_phase_ipr.py"
)
two_phase_ipr = importlib.util.module_from_spec(spec)
spec.loader.exec_module(two_phase_ipr)
PI_Type = two_phase_ipr.PI_Type
MODELS_DIR = TESTS.parent / "models" / "dfm_well"
COUPLED = "2ph_1comp_coupled_dfm_well_reservoir"
MODELS = (
    "1ph_1comp_thermal_dfm_well_vs_olga",
    COUPLED,
    "2ph_2comp_isothermal_dfm_inclined_well_vs_olga",
    "2ph_2comp_isothermal_dfm_vertical_well_vs_olga",
)
OBL = dict(prop_eval_method="OBL")
DT = 1 / 86400  # day
IPR_DT = 0.01  # day
INJECTION, PRODUCTION = 1, -1
directions = pytest.mark.parametrize(
    "direction", [INJECTION, PRODUCTION], ids=["injection", "production"]
)
bases = pytest.mark.parametrize("basis", list(PI_Type), ids=lambda b: b.name)
specs = pytest.mark.parametrize("spec", two_phase_ipr.THERMAL)
OFF = dict(save_well_data=False, save_well_data_after_run=False, verbose=0)
OFF.update(save_reservoir_data=False)


class _Done(Exception):
    """Ends a run after its accepted timesteps."""


def in_work(work, patch):
    """Make the folder work the current directory, with the darts log in it."""
    from darts.engines import redirect_darts_output

    work.mkdir(exist_ok=True)
    patch.chdir(work)
    redirect_darts_output("run.log")


def public_class(name, work, patch):
    """The Model of a public model, in a copy of its folder at work, the current
    directory."""
    shutil.copytree(MODELS_DIR / name, work)
    in_work(work, patch)
    spec = importlib.util.spec_from_file_location(f"dfm_{work.name}", work / "model.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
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


def make(cls, *args, **kw):
    m = cls(*args, **kw)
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
            cls = public_class(COUPLED, tmp_path / kind, patch)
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


def set_rate_control(m, target, well=0, **kw):
    from darts.engines import well_control_iface as wci

    m.physics.set_well_controls(
        wctrl=m.reservoir.wells[well].control,
        control_type=wci.MASS_RATE,
        is_inj=True,
        phase_name="G",
        target=target,
        inj_composition=[1 - 1e-10],
        **kw,
    )


def to_none_control(m, well=0):
    from darts.engines import well_control_iface as wci

    ph = m.physics
    m.reservoir.wells[well].control = wci(
        ph.nph, ph.nc, ph.thermal, ph.well_ctrl_itor, ph.thermal_var_itor
    )


def warnings_in_log(work):
    """The warnings about skipped sources in the log of the model in the folder work."""
    from darts.engines import write_to_darts_output

    write_to_darts_output("")  # flushes the stream
    text = (work / "run.log").read_text()
    return text.count("on the head block of a controlled well")


def test_source_on_a_controlled_head_is_skipped_with_one_warning(dfm_model, tmp_path):
    """From a NONE control through a rate control and back, at one state of the vertical
    model: the source adds rates * dt to the head block only, is skipped with one warning
    under the rate control, and acts again."""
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
    set_rate_control(m, 2 * 86400.0)
    with_source, without = residuals()
    assert with_source.tobytes() == without.tobytes()
    assert warnings_in_log(log) == 1
    residuals()
    assert warnings_in_log(log) == 1
    to_none_control(m)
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
        set_rate_control(m, 2 * 86400.0)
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
    set_rate_control(m, 2 * 86400.0)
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


def test_sources_from_a_generator_are_written(dfm_model):
    m = dfm_model(60 / 86400)
    hook = m.dfm_sources
    m.dfm_sources = lambda t: (source for source in hook(t))
    m._dfm_src[:] = 0.0
    assert m.assemble_dfm_linear_system(DT, m.physics.engine.t, 0) == 0
    assert m._dfm_src.any()


def test_a_class_with_both_hooks_keeps_set_rhs_flux_and_warns(tmp_path, monkeypatch):
    cls = public_class(COUPLED, tmp_path / "work", monkeypatch)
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


def ipr_models(spec, pi_type, work, patch, direction=INJECTION, **kw):
    """The two-phase models with the native connection and without it, at a state whose
    pressures drive the flow in direction at iteration 0 of an attempt, and that state."""
    in_work(work, patch)
    m = make(two_phase_ipr.Model, spec, pi_type, **kw)
    ref = make(two_phase_ipr.Model, spec, pi_type, native=False, **kw)
    nv = m.physics.n_vars
    well_block, res_block = m.linear_ipr._connection_blocks(m.linear_ipr.connections[0])
    x = np.array(m.physics.engine.X)
    x[well_block * nv] += 0.5 * direction
    x[res_block * nv] -= 0.5 * direction
    assemble_at(m, x, 0)
    assemble_at(ref, x, 0)
    return m, ref, x, well_block, res_block


def assemble_at(m, x, iteration=1):
    """The residual and Jacobian values of m at the state x."""
    e = m.physics.engine
    np.asarray(e.X)[:] = x
    assert m.assemble_dfm_linear_system(IPR_DT, 0.0, iteration) == 0
    return np.array(e.RHS), np.array(e.jac_vals)


def ipr_rows(m, *blocks):
    """The state rows of blocks."""
    nv = m.physics.n_vars
    return np.array([b * nv + v for b in blocks for v in range(nv)])


def jacobian_blocks(m, values, *blocks):
    """The square matrix of the Jacobian values over the rows and columns of blocks."""
    nv, find = m.physics.n_vars, m.linear_ipr._find_csr_block_position
    return np.block(
        [
            [
                values[find(i, j) * nv**2 : (find(i, j) + 1) * nv**2].reshape(nv, nv)
                for j in blocks
            ]
            for i in blocks
        ]
    )


def ipr_fd_error(m, ref, x, steps, *blocks):
    """Largest difference of the Jacobian blocks that the connection adds from central
    differences of its residual, each row scaled by its largest entry."""
    rows = ipr_rows(m, *blocks)
    (rhs, jac), (rhs0, jac0) = assemble_at(m, x), assemble_at(ref, x)
    untouched = np.setdiff1d(np.arange(x.size), rows)
    assert rhs[untouched].tobytes() == rhs0[untouched].tobytes()
    analytic = jacobian_blocks(m, jac - jac0, *blocks)
    # no other block of the Jacobian holds a term of the connection
    assert np.count_nonzero(jac - jac0) == np.count_nonzero(analytic)
    numeric = np.zeros_like(analytic)
    for k, i in enumerate(rows):
        h = steps[i % m.physics.n_vars]
        plus, minus = x.copy(), x.copy()
        plus[i] += h
        minus[i] -= h
        high, low = (
            assemble_at(m, s)[0] - assemble_at(ref, s)[0] for s in (plus, minus)
        )
        numeric[:, k] = (high - low)[rows] / (2 * h)
    return (np.abs(analytic - numeric).max(axis=1) / np.abs(analytic).max(axis=1)).max()


@bases
@directions
@specs
def test_ipr_derivatives_against_finite_differences(
    spec, direction, basis, tmp_path, monkeypatch
):
    m, ref, x, well_block, res_block = ipr_models(
        spec, basis, tmp_path / "work", monkeypatch, direction
    )
    # the upstream block holds two phases
    ops, n_ops = m.physics.well_operators, m.physics.n_ops
    vals = np.asarray(m.physics.engine.op_vals_arr).reshape(-1, n_ops)
    upstream = well_block if direction == INJECTION else res_block
    assert vals[upstream, ops.SAT_OP : ops.SAT_OP + 2].min() > 0.1
    steps = 1e-4 * np.asarray(m.physics.axes_step)
    assert ipr_fd_error(m, ref, x, steps, well_block, res_block) < 2e-6


@bases
@directions
@pytest.mark.parametrize(
    "spec, thermal", [("PT", None), ("PH", -41250.0), ("PS", -100.5)]
)
def test_ipr_derivatives_of_a_liquid_upstream_block(
    spec, thermal, direction, basis, tmp_path, monkeypatch
):
    """The sums over the phases present leave the absent gas out."""
    m, ref, x, well_block, res_block = ipr_models(
        spec, basis, tmp_path / "work", monkeypatch, direction, z=0.005, thermal=thermal
    )
    ops, n_ops = m.physics.well_operators, m.physics.n_ops
    vals = np.asarray(m.physics.engine.op_vals_arr).reshape(-1, n_ops)
    upstream = well_block if direction == INJECTION else res_block
    assert vals[upstream, ops.SAT_OP] == 0
    steps = 1e-4 * np.asarray(m.physics.axes_step)
    assert ipr_fd_error(m, ref, x, steps, well_block, res_block) < 2e-6


def finish_with_operators(m, x, block, ops, value):
    """The residual of m at x, with operators of block overwritten by value after their
    evaluation."""
    e = m.physics.engine
    np.asarray(e.X)[:] = x
    assert e.prepare_assembly(IPR_DT) == 0
    np.asarray(e.op_vals_arr).reshape(-1, m.physics.n_ops)[block, ops] = value
    assert e.finish_assembly(IPR_DT) == 0
    return np.array(e.RHS)


@pytest.mark.parametrize("spec, thermal", [("PT", None), ("PS", -100.5)])
def test_ipr_reads_the_operators_of_the_phases_present(
    spec, thermal, tmp_path, monkeypatch
):
    """Operators of an absent phase do not count, and a block without phases has no
    enthalpy: its energy rate is the potential energy."""
    m, ref, x, well, res = ipr_models(
        spec,
        PI_Type.MOLAR,
        tmp_path / "work",
        monkeypatch,
        PRODUCTION,
        z=0.005,
        thermal=thermal,
    )
    for model in (m, ref):
        np.asarray(model.reservoir.mesh.cell_spe)[res] += 1e3
    ops, nv, ipr = m.physics.well_operators, m.physics.n_vars, m.linear_ipr
    rows = ipr_rows(m, well, res)
    gas = [ops.DENS_OP, ops.ENTH_OP]  # phase 0
    rhs = finish_with_operators(m, x, res, gas, np.nan)
    assert rhs[rows].tobytes() == assemble_at(m, x)[0][rows].tobytes()

    sat = [ops.SAT_OP, ops.SAT_OP + 1]
    added = finish_with_operators(m, x, res, sat, 0.0)
    added -= finish_with_operators(ref, x, res, sat, 0.0)
    c = ipr.connections[0]
    q = c.ipr_intercept + c.pi * (x[well * nv] - x[res * nv] - c.ipr_pressure_offset)
    z = ipr._state_overall_composition(x[res * nv : (res + 1) * nv])
    energy = q * 1e3 * ipr._mean_molecular_weight(z) * IPR_DT
    assert q < 0 and added[[well * nv + 2, res * nv + 2]] == pytest.approx(
        [energy, -energy], rel=1e-9
    )


@pytest.mark.parametrize(
    "z, enthalpy",
    [(5e-11, -41450.0), (10 * 1e-11, -41450.0), (1 - 5e-11, -6281.0)],
    ids=["first_clamped", "first_at_the_clamp", "last_clamped"],
)
@directions
def test_ipr_derivatives_of_a_clamped_composition(
    z, enthalpy, direction, tmp_path, monkeypatch
):
    """A component below sim_eps counts as sim_eps with a zero own derivative, and one at
    sim_eps has the derivative of a step up. The background of an assembly would drown
    a step of the size of the clamp, so the differences are of the Python reference."""
    m, ref, x, well_block, res_block = ipr_models(
        "PH",
        PI_Type.MASS,
        tmp_path / "work",
        monkeypatch,
        direction,
        z=z,
        thermal=enthalpy,
    )
    nv, ipr = m.physics.n_vars, ref.linear_ipr
    x[well_block * nv + 1] = x[res_block * nv + 1] = z
    (rhs, jac), (_, jac0) = assemble_at(m, x), assemble_at(ref, x)

    def rates(state):
        r = ipr._evaluate_connection_flux(
            ipr._get_resolved_connections()[0],
            state[well_block * nv : (well_block + 1) * nv],
            state[res_block * nv : (res_block + 1) * nv],
        )
        return np.r_[r["well_residual"], r["res_residual"]]

    rows = ipr_rows(m, well_block, res_block)
    analytic = jacobian_blocks(m, jac - jac0, well_block, res_block) / IPR_DT
    numeric = np.zeros_like(analytic)
    for k, i in enumerate(rows):
        h = np.array([2e-4, 1e-11, 0.05])[i % nv]
        step = x.copy()
        step[i] += h
        numeric[:, k] = (rates(step) - rates(x)) / h
    # the row of the absent component holds the rounding of the subtracted background
    floor = 1e-8 * np.abs(analytic[[0, 1, 3, 4]]).max()
    scale = np.maximum(np.abs(analytic).max(axis=1), floor)
    assert (np.abs(analytic - numeric).max(axis=1) / scale).max() < 1e-3
    ref.linear_ipr.apply_python(IPR_DT)
    assert rhs[rows].tobytes() == np.array(ref.physics.engine.RHS)[rows].tobytes()


def assert_native_matches_python_reference(m, ref, x, well_block, res_block, exact):
    """The system of the native connection and the one of apply_python, whose derivatives
    are forward differences. They use the same formulas: the residuals are identical
    where the state alone defines the rates, in PH and, with the operators of its helper,
    in PS; otherwise the flash of the reference differs from the interpolated operators by
    the error of the OBL grid. The blocks have different potential energies, so that the
    term of the upstream block counts."""
    for model in (m, ref):
        np.asarray(model.reservoir.mesh.cell_spe)[res_block] += 1e3
    rhs, jac = assemble_at(m, x)
    assemble_at(ref, x)
    ref.linear_ipr.apply_python(IPR_DT)
    e = ref.physics.engine
    ref_rhs, ref_jac = np.array(e.RHS), np.array(e.jac_vals)
    rows = ipr_rows(m, well_block, res_block)
    others = np.setdiff1d(np.arange(x.size), rows)
    assert rhs[others].tobytes() == ref_rhs[others].tobytes()
    if exact:
        assert rhs[rows].tobytes() == ref_rhs[rows].tobytes()
    else:
        assert 0 < (np.abs(rhs - ref_rhs)[rows] / np.abs(rhs[rows])).max() < 5e-3
    a, b = (jacobian_blocks(m, v, well_block, res_block) for v in (jac, ref_jac))
    # the derivatives of a reference on the flash are not those of the OBL grid
    bound = 1e-8 if exact else 1e-3
    assert (np.abs(a - b).max(axis=1) / np.abs(a).max(axis=1)).max() < bound


@directions
@bases
@specs
def test_native_ipr_against_the_python_reference(
    spec, basis, direction, tmp_path, monkeypatch
):
    system = ipr_models(spec, basis, tmp_path / "work", monkeypatch, direction)
    exact = spec != "PT" and basis != PI_Type.VOLUMETRIC
    assert_native_matches_python_reference(*system, exact)


@directions
@specs
def test_ipr_with_three_components(spec, direction, tmp_path, monkeypatch):
    """The composition derivatives over two independent variables."""
    m, ref, x, well_block, res_block = ipr_models(
        spec, PI_Type.MASS, tmp_path / "work", monkeypatch, direction, z=[0.32, 0.22]
    )
    steps = 1e-4 * np.asarray(m.physics.axes_step)
    assert ipr_fd_error(m, ref, x, steps, well_block, res_block) < 2e-6
    assert_native_matches_python_reference(
        m, ref, x, well_block, res_block, spec != "PT"
    )


def test_ps_helper_evaluates_the_enthalpy_of_the_state(tmp_path, monkeypatch):
    """In PS the helper of the reference takes the enthalpy from the operators at the
    state: close to the PS flash, and without one."""
    m, _, x, well_block, _ = ipr_models(
        "PS", PI_Type.MASS, tmp_path / "work", monkeypatch
    )
    nv, ipr = m.physics.n_vars, m.linear_ipr
    pc = m.physics.property_containers[0]
    state = x[well_block * nv : (well_block + 1) * nv]
    flash, evaluate = [], pc.flash_ev.evaluate
    pc.flash_ev.evaluate = lambda *a, **k: flash.append(a) or evaluate(*a, **k)
    h = ipr._state_molar_enthalpy(state)
    assert not flash
    pc.evaluate(state)
    pc.evaluate_thermal(state)
    weights = pc.sat[pc.ph] * pc.dens_m[pc.ph]
    expected = np.sum(weights * pc.enthalpy[pc.ph]) / np.sum(weights)
    assert abs(h - expected) < 1e-2 * abs(expected)


@specs
def test_run_with_the_native_ipr_ends_on_the_state_of_the_reference(
    spec, tmp_path, monkeypatch
):
    """Both runs converge from the same two-phase state, with the Newton solver on the
    analytic and the finite-difference derivatives, to within its tolerance, or the error
    of the OBL grid in PT, whose reference runs on the flash."""
    in_work(tmp_path / "work", monkeypatch)

    class Reference(two_phase_ipr.Model):
        def apply_rhs_flux(self, dt, t):
            super().apply_rhs_flux(dt, t)
            self.linear_ipr.apply_python(dt)

    finals = []
    for cls, native in ((two_phase_ipr.Model, True), (Reference, False)):
        m = make(cls, spec, PI_Type.MASS, native)
        m.ts_control.dt_first = m.ts_control.dt_max = 1e-5
        assert m.run(20 * 1e-5, **OFF) == 0
        finals.append(np.array(m.physics.engine.X))
    scale = np.tile(np.abs(m.state), finals[0].size // m.state.size)
    bound = 1e-5 if spec == "PT" else 1e-9
    assert 0 < np.abs((finals[0] - finals[1]) / scale).max() < bound


def head_models(tmp_path, patch):
    """The PT model with a connection on its head block and a source on it, and the model
    without both, at the same state. Returns them, the state and the blocks."""
    m, ref, x, head, res = ipr_models(
        "PT", PI_Type.MASS, tmp_path / "head_0", patch, segment=1
    )
    assert head == m.reservoir.wells[0].well_head_idx
    source = np.array([-1.0, -2.0, -3.0])
    m.dfm_sources = lambda t: [(head, source)]
    m.reset()
    assemble_at(m, x, 0)
    return m, ref, x, head, res, source


def test_ipr_on_a_controlled_head_is_skipped_with_one_warning(tmp_path, monkeypatch):
    """From a NONE control through a rate control and back: the connection acts on the
    head block and its reservoir block, is skipped on both with the source and one
    warning, and acts again."""
    m, ref, x, head, res, source = head_models(tmp_path, monkeypatch)
    log, rows = tmp_path / "head_0", ipr_rows(m, head, res)

    def assert_connection_acts():
        for model in (m, ref):
            assemble_at(model, x)
        rhs, jac = assemble_at(m, x)
        rhs0, jac0 = assemble_at(ref, x)
        assert (jac != jac0).any()
        assert (rhs[rows] != rhs0[rows]).all()
        others = np.setdiff1d(np.arange(x.size), rows)
        assert rhs[others].tobytes() == rhs0[others].tobytes()
        ref.linear_ipr.apply_python(IPR_DT)
        rates = np.array(ref.physics.engine.RHS)
        rates[rows[:3]] += source * IPR_DT
        assert np.allclose(rhs[rows], rates[rows], rtol=1e-3, atol=0)

    assert_connection_acts()
    assert warnings_in_log(log) == 0
    for model in (m, ref):
        set_rate_control(model, 86400.0, inj_temp=320.0)
    for _ in range(2):
        for model in (m, ref):
            assemble_at(model, x)
    rhs, jac = assemble_at(m, x)
    rhs0, jac0 = assemble_at(ref, x)
    assert rhs.tobytes() == rhs0.tobytes() and jac.tobytes() == jac0.tobytes()
    assert warnings_in_log(log) == 1
    for model in (m, ref):
        to_none_control(model)
    assert_connection_acts()
    assert warnings_in_log(log) == 1


def test_run_across_a_switch_warns_once_for_ipr_and_source(tmp_path, monkeypatch):
    m, _, _, _, _, _ = head_models(tmp_path, monkeypatch)
    log = tmp_path / "head_0"
    m.ts_control.dt_first = m.ts_control.dt_max = 1e-5
    assert m.run(5e-5, **OFF) == 0
    assert warnings_in_log(log) == 0
    set_rate_control(m, 86400.0, inj_temp=320.0)
    assert m.run(5e-5, **OFF) == 0
    assert warnings_in_log(log) == 1


def test_reset_registers_the_connections_once(tmp_path, monkeypatch):
    m, _, x, _, _ = ipr_models("PT", PI_Type.MASS, tmp_path / "work", monkeypatch)
    rhs, jac = assemble_at(m, x, 0)
    m.reset()
    again, jac_again = assemble_at(m, x, 0)
    assert again.tobytes() == rhs.tobytes() and jac_again.tobytes() == jac.tobytes()


def test_invalid_connections_raise_at_init(tmp_path, monkeypatch):
    in_work(tmp_path, monkeypatch)

    class Darcy(two_phase_ipr.Model):
        def set_wells(self):
            super().set_wells()
            self.reservoir.get_well("I1").perforations = [(1, 0, 1.0, 0.0)]

    class Second(two_phase_ipr.Model):
        def set_wells(self):
            super().set_wells()
            connections = self.linear_ipr.connections
            self.linear_ipr = two_phase_ipr.LinearDFMWellIPR(self, connections)

    with pytest.raises(ValueError, match="non-zero well index"):
        make(Darcy, "PT", PI_Type.MASS)
    with pytest.raises(ValueError, match="already has a LinearDFMWellIPR"):
        make(Second, "PT", PI_Type.MASS)
    with pytest.raises(TypeError, match="DFMWellModel"):
        two_phase_ipr.LinearDFMWellIPR(object(), [])
    m = make(two_phase_ipr.Model, "PT", PI_Type.MASS, native=False)
    connection = two_phase_ipr.LinearDFMWellIPRConnection
    for perforation in (0, 1):  # another perforation of the well is free
        two_phase_ipr.LinearDFMWellIPR(
            m, [connection("I1", perforation, 1.0, PI_Type.MASS)]
        )
    assert len(m.dfm_iprs) == 2


def test_engine_refuses_invalid_connections(tmp_path, monkeypatch):
    from darts.engines import value_vector
    from darts.models.darts_model import DartsModel

    m, _, _, well, res = ipr_models("PT", PI_Type.MASS, tmp_path / "work", monkeypatch)
    e, mw = m.physics.engine, value_vector([44.0, 18.0])
    with pytest.raises(ValueError, match="Unknown basis"):
        e.register_dfm_ipr(well, res, 1.0, 3, 0.0, 0.0, mw)
    for blocks, weights, message in (
        ((res, well), mw, "joins a well block"),
        ((well, res + 1), mw, "no perforation"),
        ((well, res), value_vector([44.0]), "molar weight"),
    ):
        e.clear_dfm_iprs()
        e.register_dfm_ipr(*blocks, 1.0, 0, 0.0, 0.0, weights)
        with pytest.raises(RuntimeError, match=message):
            DartsModel.reset(m)


def test_a_term_created_after_the_last_reset_raises_until_the_next(
    tmp_path, monkeypatch
):
    """Only a reset registers it: an added connection, an added assembler, a connection in
    place of another, which keeps their number, and new connections of an instance."""
    in_work(tmp_path, monkeypatch)
    m = make(two_phase_ipr.Model, "PT", PI_Type.MASS, False, heat=False)
    both = make(two_phase_ipr.Model, "PT", PI_Type.MASS, heat=True)
    x, ipr, heat = np.array(m.physics.engine.X), m.linear_ipr, m.lateral_heat
    assembler = two_phase_ipr.SemiAnalyticalWellLateralHeatTransferAssembler

    def replace_connection():
        m.dfm_iprs.clear()
        two_phase_ipr.LinearDFMWellIPR(m, ipr.connections)

    for create in (
        lambda: two_phase_ipr.LinearDFMWellIPR(m, ipr.connections),
        lambda: assembler(m, heat.well, heat.lateral_heat_ev),
        replace_connection,
    ):
        create()
        with pytest.raises(RuntimeError, match="after the last reset"):
            assemble_at(m, x, 0)
        m.reset()
        assemble_at(m, x, 0)
    assert assemble_at(m, x, 0)[0].tobytes() == assemble_at(both, x, 0)[0].tobytes()
    connection = m.dfm_iprs[0].connections[0]
    m.dfm_iprs[0].connections = (replace(connection, pi=2 * connection.pi),)
    with pytest.raises(RuntimeError, match="after the last reset"):
        assemble_at(m, x, 0)


def test_a_connection_registered_after_init_raises(tmp_path, monkeypatch):
    """The engine has not resolved its Jacobian positions, next to resolved ones or alone."""
    m, _, x, _, _ = ipr_models("PT", PI_Type.MASS, tmp_path / "work", monkeypatch)
    rhs = assemble_at(m, x, 0)[0]
    for before in (lambda: None, m.physics.engine.clear_dfm_iprs):
        before()
        m.linear_ipr.register()
        with pytest.raises(RuntimeError, match="registered after engine.init"):
            assemble_at(m, x)
    m.reset()
    assert assemble_at(m, x, 0)[0].tobytes() == rhs.tobytes()


def test_sources_of_a_model_without_a_dfm_well_raise(tmp_path, monkeypatch):
    """The Newton solver writes dfm_sources only for a DFM well; set_rhs_flux needs none."""
    from darts.engines import ms_well
    from darts.engines import well_control_iface as wci

    in_work(tmp_path, monkeypatch)

    class EPM(two_phase_ipr.Model):
        def set_wells(self):
            self.reservoir.add_well("I1", ms_well.MS_Type.EPM, well_diameter=0.1)
            self.reservoir.add_perforation("I1", (1, 1, 1), well_diameter=0.1)

        def set_well_controls(self):
            wctrl = self.reservoir.wells[0].control
            self.physics.set_well_controls(wctrl, wci.BHP, False, 99.0)

    class Sources(EPM):
        def dfm_sources(self, t):
            return []

    class KeepsFlux(Sources):
        def set_rhs_flux(self, t=None):
            return np.zeros(self.reservoir.mesh.n_blocks * self.physics.n_vars)

    with pytest.raises(TypeError, match="no DFM well"):
        make(Sources, "PT", PI_Type.MASS)
    assert not make(EPM, "PT", PI_Type.MASS).has_dfm_well
    assert not make(KeepsFlux, "PT", PI_Type.MASS).has_dfm_well


def heat_models(spec, work, patch, **kw):
    """The two-phase models with the native lateral heat and with its assembler only
    stored, at iteration 0 of an attempt, and their state."""
    in_work(work, patch)
    m, ref = (
        make(two_phase_ipr.Model, spec, PI_Type.MASS, heat=heat, **kw)
        for heat in (True, False)
    )
    x = np.array(m.physics.engine.X)
    assemble_at(m, x, 0)
    assemble_at(ref, x, 0)
    return m, ref, x


def well_blocks(m):
    w = m.reservoir.wells[0]
    return w.well_head_idx + np.arange(w.num_segments)


def energy_rows(m):
    """The energy rows of the segments of the well."""
    return well_blocks(m) * m.physics.n_vars + m.physics.n_vars - 1


def energy_jacobian_rows(m):
    """The start of the energy row of the diagonal block of each segment in the Jacobian
    values."""
    nv = m.physics.n_vars
    diag = np.asarray(m.physics.engine.jac_diags)[well_blocks(m)]
    return (diag * nv + nv - 1) * nv


@pytest.mark.parametrize(
    "spec, kw",
    [("PH", {}), ("PH", dict(z=0.005, thermal=-41250.0)), ("PT", {}), ("PS", {})],
    ids=["PH", "PH_liquid", "PT", "PS"],
)
def test_heat_derivatives_against_finite_differences(spec, kw, tmp_path, monkeypatch):
    """What the heat adds to the Jacobian against central differences of what it adds to
    the residual: only the energy row of the diagonal block of each segment, except at the
    perforated segment. The steps stay inside the OBL cell, where a central difference of
    the interpolated temperature is exact, and are large against the rounding of the
    energy rows."""
    m, ref, x = heat_models(spec, tmp_path / "work", monkeypatch, **kw)
    nv, rows = m.physics.n_vars, energy_rows(m)
    axes = np.asarray(m.physics.axes_step)
    # a state of its own for each segment, at the same place in its OBL cell
    x[well_blocks(m) * nv] += np.arange(rows.size) * axes[0]
    x[rows] += np.arange(rows.size) * axes[-1]
    (rhs, jac), (rhs0, jac0) = assemble_at(m, x), assemble_at(ref, x)
    others = np.setdiff1d(np.arange(x.size), rows)
    assert rhs[others].tobytes() == rhs0[others].tobytes()
    added, starts = jac - jac0, energy_jacobian_rows(m)
    analytic = np.array([added[k : k + nv] for k in starts])
    assert np.count_nonzero(added) == np.count_nonzero(analytic)
    perforated = m.segment - 1
    assert rhs[rows[perforated]] == rhs0[rows[perforated]]
    assert not analytic[perforated].any()
    for s in np.delete(np.arange(rows.size), perforated):
        assert rhs[rows[s]] != rhs0[rows[s]]
        numeric = np.zeros(nv)
        for v in range(nv):
            i, h = well_blocks(m)[s] * nv + v, 0.04 * axes[v]
            plus, minus = x.copy(), x.copy()
            plus[i] += h
            minus[i] -= h
            high, low = (
                (assemble_at(m, state)[0] - assemble_at(ref, state)[0])[rows[s]]
                for state in (plus, minus)
            )
            numeric[v] = (high - low) / (2 * h)
        assert np.abs(analytic[s] - numeric).max() < 2e-6 * np.abs(analytic[s]).max()
        assert analytic[s][-1] != 0


def compare_with_python_heat(m):
    """At every assembly of m, the system with the engine's heat against the system at the
    same state with the heat of apply_python, which the engine's assembly then restores.
    Returns the record of the assemblies, and of those with a control."""
    e, apply, stats = m.physics.engine, m.apply_rhs_flux, dict(n=0, controlled=0)
    w, heat = m.reservoir.wells[0], m.lateral_heat.well.dfm.heat

    def apply_rhs_flux(dt, t):
        from darts.engines import well_control_iface as wci

        apply(dt, t)
        rhs, jac, C = np.array(e.RHS), np.array(e.jac_vals), heat[0].copy()
        heat[0] = 0.0
        assert e.finish_assembly(dt) == 0
        m.lateral_heat.apply_python(dt, t)
        py_rhs, py_jac = np.array(e.RHS), np.array(e.jac_vals)
        heat[0] = C
        assert e.finish_assembly(dt) == 0
        assert np.array(e.RHS).tobytes() == rhs.tobytes()
        assert np.array(e.jac_vals).tobytes() == jac.tobytes()
        rows = energy_rows(m)
        others = np.setdiff1d(np.arange(rhs.size), rows)
        assert rhs[others].tobytes() == py_rhs[others].tobytes()
        assert jac.tobytes() == py_jac.tobytes()
        rate = np.abs(C * dt * (heat[1] - np.asarray(e.X)[rows]))
        floor = 4 * np.finfo(float).eps * np.abs(rhs[rows])
        assert (np.abs(rhs - py_rhs)[rows] <= 1e-13 * rate + floor).all()
        stats["n"] += 1
        stats["controlled"] += w.control.get_well_control_type() != wci.NONE

    m.apply_rhs_flux = apply_rhs_flux
    return stats


@pytest.mark.parametrize(
    "pipe",
    [{}, dict(backend="python", **OBL), dict(momentum="fully_implicit")],
    ids=["native", "python", "fully_implicit"],
)
def test_energy_rows_against_the_python_assembler_at_every_assembly(
    pipe, tmp_path, monkeypatch
):
    """Through a cut timestep and a NONE -> rate -> NONE switch of a PT run."""
    from darts.nonlinear_solvers import RecoverableEvaluationError
    from darts.pipes.pipe import Pipe

    init = Pipe.__init__
    monkeypatch.setattr(Pipe, "__init__", lambda s, *a, **k: init(s, *a, **k, **pipe))
    m, _, _ = heat_models("PT", tmp_path / "work", monkeypatch)
    log, stats = tmp_path / "work", compare_with_python_heat(m)
    calls = dict(n=0)

    def forced_cut(solver, dt, t, iteration):
        calls["n"] += 1
        if calls["n"] == 4:
            raise RecoverableEvaluationError("forced cut")

    m.nonlinear_solver.spec.pre_routines.append(forced_cut)
    m.ts_control.dt_first = m.ts_control.dt_max = 1e-5
    assert m.run(5e-5, **OFF) == 0
    assert m.nonlinear_solver.stats.n_timesteps_wasted == 1
    none = stats["n"]
    assert none > 0 and stats["controlled"] == 0
    set_rate_control(m, 86400.0, inj_temp=320.0)
    assert m.run(5e-5, **OFF) == 0
    controlled = stats["controlled"]
    assert controlled == stats["n"] - none > 0
    to_none_control(m)
    assert m.run(5e-5, **OFF) == 0
    assert stats["n"] > none + controlled and stats["controlled"] == controlled
    assert warnings_in_log(log) == 0


def test_controlled_head_takes_no_heat(tmp_path, monkeypatch):
    """From a NONE control through a rate control and back, at one state, without a
    warning: the head block takes no heat under the control, the other segments do."""
    m, ref, x = heat_models("PT", tmp_path / "work", monkeypatch)
    nv, rows = m.physics.n_vars, energy_rows(m)
    head, start = rows[0], energy_jacobian_rows(m)[0]

    def systems():
        for model in (m, ref):
            assemble_at(model, x)
        return assemble_at(m, x), assemble_at(ref, x)

    def assert_head(takes_heat):
        (rhs, jac), (rhs0, jac0) = systems()
        assert (rhs[head] != rhs0[head]) == takes_heat
        assert (jac[start : start + nv] != jac0[start : start + nv]).any() == takes_heat
        assert rhs[rows[1]] != rhs0[rows[1]] and rhs[rows[3]] != rhs0[rows[3]]

    assert_head(True)
    for model in (m, ref):
        set_rate_control(model, 86400.0, inj_temp=320.0)
    assert_head(False)
    for model in (m, ref):
        to_none_control(model)
    assert_head(True)
    assert warnings_in_log(tmp_path / "work") == 0


@pytest.mark.parametrize("control", ["rate", "bhp"])
def test_the_head_skip_is_per_well(control, tmp_path, monkeypatch):
    """Two wells with a source, a connection and lateral heat on their head blocks, each
    controlled in turn: the head and the cell of the controlled well hold none of the
    three, its body keeps the heat, and the other well is that without any control. One
    warning per engine init."""
    from darts.engines import well_control_iface as wci

    in_work(tmp_path, monkeypatch)
    kw = dict(segment=1, n_wells=2)
    m = make(two_phase_ipr.Model, "PT", PI_Type.MASS, heat=True, **kw)
    ref = make(two_phase_ipr.Model, "PT", PI_Type.MASS, False, heat=False, **kw)
    nv, x = m.physics.n_vars, np.array(m.physics.engine.X)
    heads = [w.well_head_idx for w in m.reservoir.wells]
    cells = [ipr._connection_blocks(ipr.connections[0])[1] for ipr in m.dfm_iprs]
    m.dfm_sources = lambda t: [(h, np.array([-1.0, -0.5, -2e3])) for h in heads]
    for heat in m.dfm_heat:
        heat.lateral_heat_ev.perforated_segments = []

    def well_system(system, well):
        """The rows of the head and the cell of a well, and the diagonal block of the head."""
        rows = system[0][ipr_rows(m, heads[well], cells[well])]
        return rows.tobytes() + jacobian_blocks(m, system[1], heads[well]).tobytes()

    free, without = assemble_at(m, x, 0), assemble_at(ref, x, 0)
    rows = ipr_rows(m, *heads, *cells)
    assert (free[0][rows] != without[0][rows]).all()
    for controlled, other in ((1, 0), (0, 1)):
        for model in (m, ref):
            to_none_control(model, other)
            if control == "rate":
                set_rate_control(model, 86400.0, controlled, inj_temp=320.0)
            else:
                wctrl = model.reservoir.wells[controlled].control
                model.physics.set_well_controls(wctrl, wci.BHP, False, 95.0)
        system, without = assemble_at(m, x, 0), assemble_at(ref, x, 0)
        assert well_system(system, controlled) == well_system(without, controlled)
        assert well_system(system, other) == well_system(free, other)
        body = (heads[controlled] + 1) * nv + nv - 1
        assert system[0][body] != without[0][body]
    assert warnings_in_log(tmp_path) == 1
    m.reset()
    assemble_at(m, x, 0)
    assert warnings_in_log(tmp_path) == 2


@pytest.mark.parametrize("spec, bound", [("PT", 1e-11), ("PH", 1e-3)])
def test_run_with_the_native_heat_against_the_python_assembler(
    spec, bound, tmp_path, monkeypatch
):
    """The same counts and, in PT, whose temperature operator is the state, the same state
    to the tolerance of the Newton solver; in PH to the error of the OBL grid, whose
    temperature replaces the flash of the reference."""
    in_work(tmp_path / "work", monkeypatch)

    class Reference(two_phase_ipr.Model):
        def apply_rhs_flux(self, dt, t):
            super().apply_rhs_flux(dt, t)
            self.lateral_heat.apply_python(dt, t)

    finals, counts = [], []
    for cls, heat in ((two_phase_ipr.Model, True), (Reference, False)):
        m = make(cls, spec, PI_Type.MASS, heat=heat)
        m.ts_control.dt_first = m.ts_control.dt_max = 1e-5
        assert m.run(20 * 1e-5, **OFF) == 0
        finals.append(np.array(m.physics.engine.X))
        stats = m.nonlinear_solver.stats
        counts.append((stats.n_timesteps_total, stats.n_newton_total))
    assert counts[0] == counts[1]
    scale = np.tile(np.abs(m.state), finals[0].size // m.state.size)
    assert np.abs((finals[0] - finals[1]) / scale).max() < bound


def test_heat_is_written_once_per_attempt(tmp_path, monkeypatch):
    """The conductance of each attempt, through a cut, at the end of its timestep, and the
    earth temperatures; the perforated segment has none."""
    m, _, _ = heat_models("PT", tmp_path / "work", monkeypatch)
    ev, times = m.lateral_heat.lateral_heat_ev, []
    conductance = ev.conductance

    def counted(simulation_timer):
        times.append(simulation_timer)
        return conductance(simulation_timer)

    ev.conductance = counted
    m.reset()
    m.ts_control.dt_first = m.ts_control.dt_max = 1e-5
    systems, _, attempts, _ = run_with_a_cut(m, steps=5, cut=4)
    assert len(times) == attempts == 6
    assert set(times) == {t + dt for dt, t, *_ in systems}
    heat = m.lateral_heat.well.dfm.heat
    assert heat[0].tobytes() == conductance(times[-1]).tobytes()
    assert heat[1].tobytes() == ev.T_earth.tobytes()
    assert heat[0][m.segment - 1] == 0 and np.delete(heat[0], m.segment - 1).all()


def test_heat_acts_on_the_well_that_has_it(tmp_path, monkeypatch):
    """Of two wells, native and evaluated in Python, only I2 exchanges heat: only its
    energy rows and the energy rows of its diagonal blocks change."""
    cls = two_wells(public_class(COUPLED, tmp_path / "work", monkeypatch))

    class Heated(cls):
        def set_wells(self):
            super().set_wells()
            geometry = self.wells["I2"].geometry
            earth = dict(T=300.0 * np.ones(geometry.num_segments))
            earth.update(c=1250.0, K=2.1, rho=2650.0)
            evaluator = two_phase_ipr.SemiAnalyticalWellLateralHeatTransfer(
                "I2", geometry, earth, outermost_layer_OD=0.12, Ui=50.0
            )
            assembler = two_phase_ipr.SemiAnalyticalWellLateralHeatTransferAssembler
            self.lateral_heat = assembler(
                self, self.reservoir.get_well("I2"), evaluator
            )

    m, ref = make(Heated), make(cls)
    x = np.array(m.physics.engine.X)
    (rhs, jac), (rhs0, jac0) = assemble_at(m, x, 0), assemble_at(ref, x, 0)
    w, nv = m.reservoir.get_well("I2"), m.physics.n_vars
    blocks = w.well_head_idx + np.arange(w.num_segments)
    rows = blocks * nv + nv - 1
    assert (rhs[rows] != rhs0[rows]).all()
    others = np.setdiff1d(np.arange(x.size), rows)
    assert rhs[others].tobytes() == rhs0[others].tobytes()
    starts = (np.asarray(m.physics.engine.jac_diags)[blocks] * nv + nv - 1) * nv
    changed = np.flatnonzero(jac != jac0)
    assert changed.size and np.isin(changed, starts[:, None] + np.arange(nv)).all()


def test_later_iterations_run_no_flash_for_the_heat(tmp_path, monkeypatch):
    m, ref, x = heat_models("PH", tmp_path / "work", monkeypatch)

    def flashes(model, action):
        pc = model.physics.property_containers[0]
        flash, evaluate = [], pc.flash_ev.evaluate
        pc.flash_ev.evaluate = lambda *a, **k: flash.append(a) or evaluate(*a, **k)
        action()
        return len(flash)

    assert flashes(m, lambda: assemble_at(m, x)) == 0
    assert flashes(ref, lambda: ref.lateral_heat.apply_python(IPR_DT, 0.0)) == 5


def test_heat_arrays_keep_their_buffer_across_reset(tmp_path, monkeypatch):
    m, ref, x = heat_models("PT", tmp_path / "work", monkeypatch)
    view, d = m.lateral_heat.well.dfm.heat, m.lateral_heat.well.dfm
    rhs = assemble_at(m, x, 0)[0]
    assert view.shape == (2, 5) and ref.lateral_heat.well.dfm.heat.shape == (0, 5)
    assert m.dfm_heat == [m.lateral_heat] and not ref.dfm_heat
    m.reset()
    assert np.shares_memory(view, d.heat) and not view.any()
    assert assemble_at(m, x, 0)[0].tobytes() == rhs.tobytes() and view.any()


@pytest.mark.parametrize(
    "term, args", [("linear_ipr", (IPR_DT,)), ("lateral_heat", (IPR_DT, 0.0))]
)
def test_apply_does_nothing_and_warns_once(term, args, tmp_path, monkeypatch):
    m, _, x = heat_models("PH", tmp_path / "work", monkeypatch)
    e, (rhs, jac) = m.physics.engine, assemble_at(m, x)
    with pytest.warns(UserWarning, match="does nothing") as record:
        getattr(m, term).apply(*args)
        getattr(m, term).apply(dt=IPR_DT, t=0.0)
    assert len(record) == 1
    assert np.array(e.RHS).tobytes() == rhs.tobytes()
    assert np.array(e.jac_vals).tobytes() == jac.tobytes()


def test_a_model_that_keeps_set_rhs_flux_gets_the_heat(tmp_path, monkeypatch):
    """Its sources stay in set_rhs_flux and its conductances are written."""

    class Keeps(two_phase_ipr.Model):
        def set_rhs_flux(self, t=None):
            return np.zeros(self.reservoir.mesh.n_blocks * self.physics.n_vars)

    in_work(tmp_path, monkeypatch)
    m, native = (
        make(Keeps, "PT", PI_Type.MASS, heat=True),
        make(two_phase_ipr.Model, "PT", PI_Type.MASS, heat=True),
    )
    x = np.array(m.physics.engine.X)
    assert assemble_at(m, x, 0)[0].tobytes() == assemble_at(native, x, 0)[0].tobytes()
    assert m._dfm_src is None and m.lateral_heat.well.dfm.heat.any()


def test_shim_writes_the_heat_of_a_copied_newton_loop(tmp_path, monkeypatch):
    m, _, x = heat_models("PT", tmp_path / "work", monkeypatch)
    heat, e = m.lateral_heat.well.dfm.heat, m.physics.engine
    rhs = assemble_at(m, x, 0)[0]
    heat[:] = 0.0
    with pytest.warns(DeprecationWarning):
        m.update_dfm_well_vels_and_ders(IPR_DT, 0.0, 0)
    assert heat.any()
    assert e.assemble_linear_system(IPR_DT) == 0
    assert np.array(e.RHS).tobytes() == rhs.tobytes()


def test_invalid_lateral_heat_raises(tmp_path, monkeypatch):
    from darts.engines import dfm_well

    Assembler = two_phase_ipr.SemiAnalyticalWellLateralHeatTransferAssembler
    with pytest.raises(TypeError, match="DFMWellModel"):
        Assembler(object(), None, None)
    with pytest.raises(ValueError, match="engine.init"):
        dfm_well().enable_heat()
    in_work(tmp_path, monkeypatch)
    with pytest.raises(NotImplementedError, match="energy equation"):
        make(two_phase_ipr.Model, "P", PI_Type.MASS, heat=True)
    m = make(two_phase_ipr.Model, "PT", PI_Type.MASS, heat=True)
    with pytest.raises(ValueError, match="already has lateral heat"):
        Assembler(m, m.lateral_heat.well, m.lateral_heat.lateral_heat_ev)


@pytest.mark.parametrize("name", MODELS)
def test_no_dfm_python_in_later_iterations(name, tmp_path, monkeypatch):
    """From iteration 1 on, the only Python of the DFM modules and the model is the
    assembly call and the commit of the flow directions, and the DFM timer stands still."""
    import darts.models.dfm_model
    import darts.pipes.pipe

    m = make(public_class(name, tmp_path / name, monkeypatch))
    timer = m.timer.node["simulation"].node["dfm_well_velocity_calculation"]
    files = (str(tmp_path), Path(darts.pipes.pipe.__file__).parent.as_posix())
    files += (darts.models.dfm_model.__file__,)
    window, calls = dict(open=False, iteration=0), {0: Counter(), 1: Counter()}
    assemble, commit, moved = m.assemble_dfm_linear_system, m.commit_dfm_iterate, []

    def profile(frame, event, arg):
        code = frame.f_code
        if window["open"] and event == "call" and code.co_filename.startswith(files):
            calls[min(window["iteration"], 1)][code.co_name] += 1

    def assemble_dfm_linear_system(dt, t, iter_counter):
        window.update(open=True, iteration=iter_counter, timer=timer.get_timer())
        return assemble(dt, t, iter_counter)

    def commit_dfm_iterate():
        commit()
        window["open"] = False
        if window["iteration"] > 0 and timer.get_timer() != window["timer"]:
            moved.append(window["iteration"])

    m.assemble_dfm_linear_system = assemble_dfm_linear_system
    m.commit_dfm_iterate = commit_dfm_iterate
    sys.setprofile(profile)
    try:
        assert m.run(30 / 86400, **OFF) == 0
    finally:
        sys.setprofile(None)
    # the profile sees the DFM Python of iteration 0
    assert calls[0]["begin_attempt"] and calls[0]["_write_attempt_inputs"]
    assert set(calls[1]) == {"assemble_dfm_linear_system", "commit_dfm_iterate"}
    assert not moved
