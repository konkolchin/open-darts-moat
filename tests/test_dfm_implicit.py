"""
The implicit momentum presets of DFM wells in models: the presets they resolve to, the
ringing of the lagged friction at large timesteps, the Newton convergence of the current
friction where the flow stops, with the outer-iteration safeguard, steady states, the
current drift-flux closures of implicit_local in closed wells and where a phase appears,
the fallback of a well whose evaluation fails, and the current momentum flux of
fully_implicit where the flow reverses between phases or faces. The wells are those of
tests/dfm_scenarios/two_feed.py and the public DFM models.
"""

import importlib.util
import shutil
from pathlib import Path

import numpy as np
import pytest

engines = pytest.importorskip("darts.engines")

TESTS = Path(__file__).resolve().parent
VERTICAL = (
    TESTS.parent
    / "models"
    / "dfm_well"
    / "2ph_2comp_isothermal_dfm_vertical_well_vs_olga"
)
INCLINED = VERTICAL.parent / "2ph_2comp_isothermal_dfm_inclined_well_vs_olga"
spec = importlib.util.spec_from_file_location(
    "two_feed", TESTS / "dfm_scenarios" / "two_feed.py"
)
two_feed = importlib.util.module_from_spec(spec)
spec.loader.exec_module(two_feed)
spec = importlib.util.spec_from_file_location(
    "dfm_jacobian", TESTS / "test_dfm_jacobian.py"
)
dfm_jacobian = importlib.util.module_from_spec(spec)
spec.loader.exec_module(dfm_jacobian)


@pytest.fixture(autouse=True)
def _restore_cwd(monkeypatch):
    """Restore the working directory after each test: two_feed.make_model changes into
    its copy of the model."""
    monkeypatch.chdir(Path.cwd())


def vertical_run(work, monkeypatch, pipe_cls=None, seconds=60.0, **pipe_kw):
    """X, counts and the pipe of the vertical model after seconds of its schedule, with
    its pipe built by pipe_cls (default Pipe) with pipe_kw."""
    from darts.engines import redirect_darts_output
    from darts.pipes.pipe import Pipe

    shutil.copytree(VERTICAL, work)
    monkeypatch.chdir(work)
    spec = importlib.util.spec_from_file_location(
        "dfm_implicit_vertical", work / "model.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    cls = pipe_cls or Pipe
    monkeypatch.setattr(module, "Pipe", lambda *a, **kw: cls(*a, **{**kw, **pipe_kw}))
    redirect_darts_output("run.log")
    m = module.Model()
    m.init(platform="cpu")
    m.set_output()
    m.run(seconds / 86400, save_well_data=False, save_reservoir_data=False, verbose=0)
    s = m.nonlinear_solver.stats
    counts = (s.n_timesteps_total, s.n_newton_total, s.n_linear_total)
    return np.array(m.physics.engine.X), counts, m.wells["I1"]


def test_friction_override_runs_semi_explicit(tmp_path, monkeypatch):
    """A pipe that overrides a method of its lagged friction runs semi_explicit under
    momentum='implicit_friction', with one warning, bit for bit."""
    from darts.pipes.pipe import Pipe

    class WangPipe(Pipe):
        @staticmethod
        def wang_darcy_friction_factor(Re, relative_roughness):
            return Pipe.wang_darcy_friction_factor(Re, relative_roughness)

    x0, counts0, _ = vertical_run(tmp_path / "semi", monkeypatch)
    with pytest.warns(UserWarning, match="wang_darcy_friction_factor") as warned:
        x1, counts1, pipe = vertical_run(
            tmp_path / "wang", monkeypatch, WangPipe, momentum="implicit_friction"
        )
    assert len(warned) == 1 and pipe.momentum_policy == 0 and pipe.backend == "native"
    assert counts1 == counts0 and np.array_equal(x1.view(np.uint64), x0.view(np.uint64))


def test_friction_factor_override_needs_no_mixture_viscosity(tmp_path, monkeypatch):
    """A native pipe whose calc_Fanning_friction_factor sets no muM0 runs the default
    preset, and semi_explicit under momentum='implicit_friction' with one warning, bit
    for bit."""
    from darts.pipes.pipe import Pipe

    class FanningPipe(Pipe):
        def calc_Fanning_friction_factor(self):
            self.ff0 = np.full(self.geometry.num_interfaces, 0.005)
            return self.ff0

    x0, counts0, pipe = vertical_run(tmp_path / "semi", monkeypatch, FanningPipe)
    assert pipe.backend == "native"
    with pytest.warns(UserWarning, match="calc_Fanning_friction_factor") as warned:
        x1, counts1, pipe = vertical_run(
            tmp_path / "fric", monkeypatch, FanningPipe, momentum="implicit_friction"
        )
    assert len(warned) == 1 and pipe.momentum_policy == 0
    assert counts1 == counts0 and np.array_equal(x1.view(np.uint64), x0.view(np.uint64))


def test_boundary_momentum_split_must_add_up(tmp_path, monkeypatch):
    """A source whose phase_momentum_fluxes do not add up to its boundary momentum
    flux: 'upwind', which takes the flux of each phase from them, raises; 'centred',
    which needs only their sum, takes the flux as gas."""
    from darts.pipes.upstream_ramp_up_rate import UpstreamRampUpRate

    flux = UpstreamRampUpRate.get_boundary_momentum_flux
    monkeypatch.setattr(
        UpstreamRampUpRate,
        "get_boundary_momentum_flux",
        lambda self, *a: 2 * flux(self, *a),
    )
    with pytest.raises(ValueError, match="Pipe I1"):
        vertical_run(tmp_path / "upwind", monkeypatch, momentum="fully_implicit")
    _, _, pipe = vertical_run(
        tmp_path / "centred",
        monkeypatch,
        momentum="fully_implicit",
        momentum_flux="centred",
    )
    split = pipe.source_sinks["RampUpRate1"].phase_momentum_fluxes
    assert np.array_equal(pipe._dfm.bmom[0], [2 * split["G"], 0.0, 0.0])


def test_lagged_friction_rings_at_large_timesteps(tmp_path):
    """A water well between a pinned wellhead and a large PI, at timesteps of 20 times
    the friction time: after a wellhead drawdown, the lagged friction of semi_explicit
    alternates from step to step and decays at a ratio of about -(alpha - 1) (alpha ~
    1.8), while the current friction of implicit_friction and fully_implicit is
    monotone."""
    feeds = ((20, 1e7),)
    lagged = two_feed.step_response("semi_explicit", 200.0, tmp_path / "s", feeds=feeds)
    assert lagged["G_ring"][0] >= 7 and -0.95 < lagged["G_ring"][1] < -0.6
    for momentum in ("implicit_friction", "fully_implicit"):
        G = two_feed.step_response(momentum, 200.0, tmp_path / momentum, feeds=feeds)[
            "G"
        ]
        assert np.all(np.abs(G[1:] - G[-1]) <= 1e-3 * np.abs(G[-1]))
        assert np.abs(G[0] - G[-1]) < np.abs(lagged["G"][0] - G[-1]) / 10


def shut_in(
    work,
    action,
    dt_s,
    safeguard=1,
    solver=None,
    pi=8640.0,
    momentum="implicit_friction",
):
    """The gas producer flowing after a 10 bar drawdown of its static wellhead pressure,
    then shut in (wellhead back at the static pressure) or closed (NONE control) for one
    timestep of dt_s [s] under momentum: (Newton iterations, wasted steps, G at the top
    interface before and after, model)."""
    m = two_feed.make_model(
        work,
        feeds=((20, pi),),
        gas=True,
        head_p=40.0,
        max_newton=80,
        momentum=momentum,
    )
    if solver:
        m.nonlinear_solver = solver(m.nonlinear_solver.spec)
        m.nonlinear_solver.bind(m)
    m.reservoir.wells[0].dfm.set_params(safeguard=safeguard)
    two_feed.flow(m, 30.0, t_s=3600.0)
    G0 = m.top_flux()
    m.set_wellhead(40.0 if action == "shut-in" else None)
    G, ni, wasted = two_feed.run_steps(m, dt_s, 1)
    return ni[0], wasted, G0, G[0], m


@pytest.mark.parametrize("dt_s", [1e3, 1e4])
@pytest.mark.parametrize("action", ["shut-in", "close"])
def test_safeguard_stops_the_flow_in_few_iterations(action, dt_s, tmp_path):
    """Where the current friction stops or reverses a turbulent gas flow at timesteps far
    above the friction time, the exact Newton derivative sends the iterates through zero
    flow at every iteration; the safeguard's secant slope at reversed interfaces
    converges in at most 12 iterations. A shut-in refills the well through the wellhead,
    a closed well stops."""
    ni, wasted, G0, G, _ = shut_in(tmp_path / "s", action, dt_s)
    assert wasted == 0 and ni <= 12
    assert G > 0 > G0 if action == "shut-in" else abs(G) < abs(G0) / 100
    ni_exact, wasted_exact, *_ = shut_in(tmp_path / "e", action, dt_s, safeguard=0)
    assert wasted_exact > 0 or ni_exact > 2 * ni


def line_search_solver():
    """A NewtonSolver whose update backtracks on the residual norm and assembles each
    trial as the private VelocityResidualNewtonSolver does, with
    assemble_dfm_linear_system(dt, t, max(1, i)) and without committing flow signs."""
    from darts.nonlinear_solvers import NewtonSolver

    class Solver(NewtonSolver):
        trials = 0

        def run_timestep(self, dt, t, verbose=None):
            self.t = t
            return super().run_timestep(dt, t, verbose)

        def update(self, dt):
            e, m = self.engine, self.model
            x0, dx, r0 = (
                np.array(e.X),
                np.array(e.dX),
                self.compute_reservoir_residual(),
            )
            for alpha in (1.0, 0.5, 0.25):
                np.asarray(e.X)[:], np.asarray(e.dX)[:] = x0, alpha * dx
                super().update(dt)
                Solver.trials += 1
                m.assemble_dfm_linear_system(dt, self.t, 1)
                m.apply_rhs_flux(dt, self.t)
                if self.compute_reservoir_residual() < r0:
                    return

    return Solver


@pytest.mark.parametrize("action", ["shut-in", "close"])
def test_line_search_trials_commit_no_flow_signs(action, tmp_path, monkeypatch):
    """Under a line search whose trials assemble without committing flow signs, the
    safeguard still converges, and the flow signs are committed once per main Newton
    iteration only."""
    from darts.models.dfm_model import DFMWellModel

    calls = dict(assemble=0, commit=0)
    for name in ("assemble_dfm_linear_system", "commit_dfm_iterate"):
        method, key = getattr(DFMWellModel, name), name.split("_")[0]

        def counted(self, *args, method=method, key=key):
            calls[key] += 1
            return method(self, *args)

        monkeypatch.setattr(DFMWellModel, name, counted)
    solver = line_search_solver()
    ni, wasted, G0, G, m = shut_in(tmp_path / "l", action, 1e4, solver=solver)
    print(f"line search {action}: {ni} iterations, {solver.trials} trials")
    assert wasted == 0 and ni <= 20
    assert solver.trials > 0 and calls["commit"] == calls["assemble"] - solver.trials


PRESETS = ("semi_explicit", "implicit_friction", "implicit_local")
CENTRED = dict.fromkeys(PRESETS) | {"fully_implicit": "centred"}


def test_closure_override_lags_the_closures(tmp_path, monkeypatch):
    """A pipe that overrides a lagged closure runs implicit_friction under
    momentum='implicit_local', with one warning, bit for bit."""
    from darts.pipes.pipe import Pipe

    class DriftPipe(Pipe):
        def update_drift_velocity(self):
            super().update_drift_velocity()

    x0, counts0, _ = vertical_run(
        tmp_path / "f", monkeypatch, momentum="implicit_friction"
    )
    with pytest.warns(UserWarning, match="update_drift_velocity") as warned:
        x1, counts1, pipe = vertical_run(
            tmp_path / "l", monkeypatch, DriftPipe, momentum="implicit_local"
        )
    assert len(warned) == 1 and pipe.momentum_policy == 1
    assert counts1 == counts0 and np.array_equal(x1.view(np.uint64), x0.view(np.uint64))


def test_presets_share_steady_states(tmp_path):
    """The two-feed water well reaches the same steady flow under every preset, and
    fully_implicit with the 'centred' momentum flux: lagged and current terms coincide
    at a steady state."""
    prof = {}
    for momentum in PRESETS + ("fully_implicit",):
        m = two_feed.make_model(
            tmp_path / momentum, momentum=momentum, momentum_flux=CENTRED[momentum]
        )
        two_feed.flow(m, m.p_static[0] - 1.5, t_s=7200.0)
        w = m.reservoir.wells[0]
        p = [m.segment_p(k) for k in range(1, 21)]
        prof[momentum] = np.array(p), np.array(w.dfm.out[3])
    p0, G0 = prof["semi_explicit"]
    for p, G in prof.values():
        assert (
            np.abs(p - p0).max() < 1e-10
            and np.abs(G - G0).max() < 1e-10 * np.abs(G0).max()
        )


def closed_well(work, momentum, **kw):
    """two_feed's well with its wellhead closed, on a feed of zero PI unless kw gives
    feeds."""
    m = two_feed.make_model(work, **{"feeds": ((20, 0.0),), "momentum": momentum, **kw})
    m.set_wellhead(None)
    return m


def test_gas_entering_a_closed_water_column_rises_at_once(tmp_path, monkeypatch):
    """Gas fed into the bottom of a closed water column: implicit_local gives the gas an
    upward velocity at every face from the first Newton iteration, from the current
    drift with sigma^n of the liquid-vapour limit (no two-phase face at the previous
    timestep and no sigma_default); the lagged closures of the other presets have no
    drift without gas at the previous timestep, and their faces without gas no gas
    velocity."""
    from darts.models.dfm_model import DFMWellModel

    vG = []
    assemble = DFMWellModel.assemble_dfm_linear_system

    def recorded(self, dt, t, i):
        rc = assemble(self, dt, t, i)
        vG.append(np.reshape(self.reservoir.wells[0].phases_vels, (2, -1))[0].copy())
        return rc

    monkeypatch.setattr(DFMWellModel, "assemble_dfm_linear_system", recorded)
    feed = dict(feeds=((20, 1e5),), feed_z=1 - two_feed.ZERO, feed_dp=2.0)
    for momentum in PRESETS:
        vG.clear()
        m = closed_well(tmp_path / momentum, momentum, **feed)
        two_feed.run_steps(m, 2.0, 1)
        if momentum == "implicit_local":
            sigma = np.asarray(m.reservoir.wells[0].dfm.lag)[7]
            assert np.all(np.abs(sigma - 0.074) < 0.002)
            assert all(np.all(v < 0) for v in vG)
        else:
            assert np.all(vG[0] == 0)


def test_closed_well_with_gas_below_water_runs_counter_current(tmp_path):
    """Gas below water in a closed well rises while the water falls, and implicit_local
    stays at its level."""
    fluid = [("L", 0, 900), ("G", 900, 1000)]
    m = closed_well(tmp_path / "l", "implicit_local", fluid=fluid)
    two_feed.run_steps(m, 10.0, 6)
    w = m.reservoir.wells[0]
    out = np.asarray(w.dfm.out)
    two = (out[5] > 1e-3) & (out[6] > 1e-3)
    assert w.dfm.level == 3 and w.dfm.n_fallback == 0 and two.any()
    assert np.all(out[0][two] < 0) and np.all(out[1][two] > 0)


def test_gas_cap_stays_at_rest(tmp_path):
    """A gas cap over water in a closed well settles in its first 100 s from the
    hydrostatic profile of its initial conditions, then stays at rest under every preset
    over 2000 s at timesteps of up to 1e3 s: no phase flows where it is absent upstream,
    and velocities of absent phases (implicit_local) move nothing."""
    fluid = [("G", 0, 500), ("L", 500, 1000)]
    for momentum in PRESETS:
        m = closed_well(tmp_path / momentum, momentum, fluid=fluid, head_p=40.0)
        two_feed.run_steps(m, 100.0, 1)
        x0 = np.array(m._x_view(m.reservoir.wells[0]))
        two_feed.run_steps(m, 1e3, 2)
        assert np.abs(m._x_view(m.reservoir.wells[0]) - x0).max() < 1e-10


def test_condensing_liquid_falls_back_for_one_attempt(tmp_path, monkeypatch):
    """The coupled model starts with gas only; when liquid condenses at faces that held
    none at the previous timestep, no liquid lags exist and that attempt runs the closed
    form; from the next timestep on, implicit_local runs."""
    from darts.engines import redirect_darts_output
    from darts.pipes.pipe import Pipe

    coupled = VERTICAL.parent / "2ph_1comp_coupled_dfm_well_reservoir"
    shutil.copytree(coupled, tmp_path / "c")
    monkeypatch.chdir(tmp_path / "c")
    spec = importlib.util.spec_from_file_location(
        "dfm_implicit_coupled", tmp_path / "c" / "model.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    init = Pipe.__init__
    monkeypatch.setattr(
        Pipe,
        "__init__",
        lambda self, *a, **kw: init(self, *a, **{**kw, "momentum": "implicit_local"}),
    )
    redirect_darts_output("run.log")
    m = module.Model()
    m.init(platform="cpu")
    m.set_output()
    m.run(10 / 86400, save_well_data=False, save_reservoir_data=False, verbose=0)
    levels = [level for _, _, level in m.dfm_history["I1"]]
    assert levels.count(0) == 1 and levels[-1] == 3
    assert levels[levels.index(0) + 1 :] == [3] * (len(levels) - levels.index(0) - 1)


def test_dry_gas_well_needs_no_interfacial_tension(tmp_path):
    """A dry-gas well runs implicit_local on sigma_default and mu_liquid_default with a
    property container without IFT_ev (PropertyContainer's default {})."""
    m = two_feed.make_model(
        tmp_path / "gas",
        feeds=((20, 8640.0),),
        gas=True,
        head_p=40.0,
        momentum="implicit_local",
        sigma_default=0.05,
        mu_liquid_default=1e-3,
    )
    m.physics.property_containers[0].IFT_ev = {}
    m.set_wellhead(30.0)
    _, _, wasted = two_feed.run_steps(m, 10.0, 2)
    assert wasted == 0 and {level for _, _, level in m.dfm_history["I1"]} == {3}


@pytest.mark.parametrize("fallback", [True, False])
def test_failed_evaluation_drops_the_well_to_the_closed_form(dfm_model, fallback):
    """A face whose current closures fail in an assembly, here through a NaN sigma^n at
    a two-phase face, drops its well to the closed form for the rest of the attempt: the
    same assembly holds the closed-form velocities, and the next attempt starts at the
    policy again. With momentum_fallback=False the assembly fails instead."""
    from darts.pipes.pipe import LAG_SIG0

    m = dfm_model(60 / 86400, momentum="implicit_local", momentum_fallback=fallback)
    e, w, dt = m.physics.engine, m.reservoir.wells[0], 1 / 86400
    assert m.assemble_dfm_linear_system(dt, e.t, 0) == 0 and w.dfm.level == 3
    two = (w.dfm.out[5] > 0) & (w.dfm.out[6] > 0)
    w.dfm.lag[LAG_SIG0, np.flatnonzero(two)[0]] = np.nan
    if not fallback:
        assert m.assemble_dfm_linear_system(dt, e.t, 1) == -2 and w.dfm.level == 3
        return
    assert m.assemble_dfm_linear_system(dt, e.t, 1) == 0
    assert (w.dfm.level, w.dfm.n_fallback) == (0, 1)
    nv, no = m.physics.n_vars, m.physics.n_ops
    a, b = w.well_head_idx * no, (w.well_head_idx + w.num_segments) * no
    ov, od = np.asarray(e.op_vals_arr), np.asarray(e.op_ders_arr)
    closed = w.dfm.evaluate(m._x_view(w), ov[a:b], od[a * nv : b * nv], dt, 0)
    for x, y in zip((w.phases_vels, w.phases_vels_ders), closed, strict=True):
        assert np.array_equal(np.asarray(x).view(np.uint64), y.view(np.uint64))
    assert m.assemble_dfm_linear_system(dt, e.t, 2) == 0 and w.dfm.n_fallback == 1
    assert m.assemble_dfm_linear_system(dt, e.t, 0) == 0
    assert (w.dfm.level, w.dfm.n_fallback) == (3, 0)


def fully_implicit_record(monkeypatch):
    """Per assembly of the first DFM well: its level, n_fallback and, at a fully implicit
    level, the number of upwind directions the re-check re-froze (|fi_dir| >= 2)."""
    from darts.models.dfm_model import DFMWellModel
    from darts.pipes.pipe import POL_ACCEL

    calls = []
    assemble = DFMWellModel.assemble_dfm_linear_system

    def recorded(self, dt, t, i):
        rc = assemble(self, dt, t, i)
        w = self.reservoir.wells[0]
        fi = w.dfm.level & POL_ACCEL
        dirs = dfm_jacobian.frozen_directions(w) if fi else np.zeros(1)
        calls.append((w.dfm.level, w.dfm.n_fallback, int(np.sum(np.abs(dirs) >= 2))))
        return rc

    monkeypatch.setattr(DFMWellModel, "assemble_dfm_linear_system", recorded)
    return calls


def fd_errors(m):
    """The velocity- and assembly-level FD errors of test_dfm_jacobian.py in an attempt
    started at the current state."""
    m.assemble_dfm_linear_system(dfm_jacobian.DT, m.physics.engine.t, 0)
    return dfm_jacobian.velocity_fd_error(m), dfm_jacobian.assembly_fd_error(m)


def test_upwind_steady_state_balances_the_face_momentum(tmp_path):
    """The water well flowing steadily on its bottom feed under fully_implicit's 'upwind'
    momentum flux, after a timestep of 1e4 s: G equals G^n to 1e-8, and each face
    residual (M1), recomputed with Tonkin's upwind momentum flux by the sign of each
    phase velocity, the friction law of dfm_closures and the kernel's G, is below 1e-10
    of the sum of the magnitudes of its terms."""
    from darts.engines import dfm_closures

    m = two_feed.make_model(
        tmp_path / "u", feeds=((20, 1e7),), momentum="fully_implicit"
    )
    two_feed.flow(m, m.p_static[0] - 1.5, t_s=7200.0)
    two_feed.run_steps(m, 1e4, 1)
    w, nv = m.reservoir.wells[0], m.physics.n_vars
    P, out, lag = w.dfm.params, np.asarray(w.dfm.out), np.asarray(w.dfm.lag)
    (dz, gcos), bm = np.asarray(w.dfm.geom)[:2], np.asarray(w.dfm.bmom)
    G, rM, Gn, mu = out[3], out[4], lag[4], lag[5]
    assert np.all(np.abs(G - Gn) <= 1e-8 * np.maximum(np.abs(G), rM * 1e-3))
    phi, _ = dfm_closures.friction(np.abs(G) * (P["diam"] / mu), **P)
    F = (P["kappa"] * mu / (P["diam"] * rM)) * phi * G
    v, A = out[:2], P["area"]
    Phi = A * out[7:9] * (out[5:7] / (out[5] + out[6])) * v * v  # gas, liquid
    top, bottom = (
        [[bm[0, 0]], [bm[0, 1] + bm[0, 2]]],
        [[bm[1, 0]], [bm[1, 1] + bm[1, 2]]],
    )
    up, down = np.hstack((top, Phi[:, :-1])), np.hstack((Phi[:, 1:], bottom))
    M = np.where(v >= 0, Phi - up, down - Phi).sum(axis=0) / (A * dz)
    a = w.well_head_idx
    p = np.asarray(m.physics.engine.X)[a * nv : (a + w.num_segments) * nv : nv] * 1e5
    grad = (p[1:] - p[:-1]) / dz
    R = (((G - Gn) / 1e4 + F) + M + grad) - gcos * rM
    terms = np.abs(F) + np.abs(M) + np.abs(grad) + np.abs(gcos * rM)
    assert np.all(np.abs(R) <= 1e-10 * terms) and np.any(M != 0)


@pytest.mark.parametrize("dt_s", [1.0, 10.0, 100.0])
def test_gas_drawdown_takes_at_most_one_more_iteration(dt_s, tmp_path):
    """The drawdown of the momentum toy in DARTS: the gas producer at rest, then five
    timesteps of dt_s with its wellhead 10 bar below the static pressure; fully_implicit
    needs at most one Newton iteration more than implicit_local in each timestep, and
    neither wastes a timestep."""
    ni = {}
    for momentum in ("implicit_local", "fully_implicit"):
        m = two_feed.make_model(
            tmp_path / momentum,
            feeds=((20, 8640.0),),
            gas=True,
            head_p=40.0,
            momentum=momentum,
        )
        two_feed.run_steps(m, 1.0, 1)  # at rest, through the ramp of the first timestep
        m.set_wellhead(30.0)
        _, ni[momentum], wasted = two_feed.run_steps(m, dt_s, 5)
        assert wasted == 0
    print(f"drawdown, dt {dt_s:g} s: {ni}")
    pairs = zip(ni["fully_implicit"], ni["implicit_local"], strict=True)
    assert all(f <= i + 1 for f, i in pairs)


@pytest.mark.parametrize("dt_s", [1e3, 1e4])
@pytest.mark.parametrize("action", ["shut-in", "close"])
def test_fully_implicit_shut_in_rechecks_the_reversed_faces(
    action, dt_s, tmp_path, monkeypatch
):
    """The gas shut-in and closed well of the safeguard test under fully_implicit: the
    flow reverses or stops in at most 12 Newton iterations without a wasted timestep,
    and the direction re-check re-freezes faces whose converged flow contradicts the
    upwind direction the predictor froze."""
    calls = fully_implicit_record(monkeypatch)
    ni, wasted, G0, G, _ = shut_in(
        tmp_path / "s", action, dt_s, momentum="fully_implicit"
    )
    step = calls[-(ni + 1) :]  # the assemblies of the shut-in timestep
    print(f"{action} {dt_s:g} s: {ni} iterations, (level, fallbacks, re-frozen) {step}")
    assert wasted == 0 and ni <= 12
    assert G > 0 > G0 if action == "shut-in" else abs(G) < abs(G0) / 100
    assert sum(refrozen for _, _, refrozen in step) > 0


def test_counter_current_well_runs_fully_implicit(tmp_path, monkeypatch):
    """Gas below water in a closed well under fully_implicit: at the two-phase faces the
    gas rises and the water falls, so their frozen upwind directions differ and J_GG is
    tridiagonal. The well keeps its level, and its derivatives match central differences
    of the velocities and of the residual, without the steps that switch a direction."""
    calls = fully_implicit_record(monkeypatch)
    fluid = [("L", 0, 900), ("G", 900, 1000)]
    m = closed_well(tmp_path / "f", "fully_implicit", fluid=fluid)
    two_feed.run_steps(m, 10.0, 6)
    w = m.reservoir.wells[0]
    out, dirs = np.asarray(w.dfm.out), dfm_jacobian.frozen_directions(w)
    two = (out[5] > 1e-3) & (out[6] > 1e-3)
    assert all(level == 15 and fallbacks == 0 for level, fallbacks, _ in calls)
    assert two.any() and np.all(out[0][two] < 0) and np.all(out[1][two] > 0)
    assert np.all(dirs[0][two] < 0) and np.all(dirs[1][two] > 0)
    velocity, assembly = fd_errors(m)
    print(f"counter-current FD: velocity {velocity:.2e}, assembly {assembly:.2e}")
    assert velocity < 1e-4 and assembly < 1e-4


REVERSALS = {  # two_feed.make_model arguments
    "cross-flow, one phase": dict(feeds=((20, 1e7), (11, 1e7)), feed_dp=(-2.0, 2.0)),
    "cross-flow, two phases": dict(
        feeds=((20, 1e7), (11, 1e7)), feed_dp=(-2.0, 2.0), feed_z=0.3
    ),
    "closed, one phase": dict(
        feeds=((11, 8640.0),), gas=True, head_p=40.0, feed_dp=5.0
    ),
    "closed, two phases": dict(
        feeds=((11, 1e6),),
        feed_dp=3.0,
        fluid=[("G", 0, 300), ("L", 300, 1000)],
        head_p=40.0,
    ),
}


@pytest.mark.parametrize("case", REVERSALS)
def test_flow_reverses_between_adjacent_faces(case, tmp_path, monkeypatch):
    """The middle feed at segment 11 sends the flow up through face 9 and down through
    face 10, so the frozen upwind directions differ between these adjacent faces: in
    cross-flow from that feed to a bottom feed below the static pressure, with the
    wellhead at its static pressure, and in a closed well that the feed fills (a gas
    well, and the water below a gas cap). Over three timesteps of 1 s fully_implicit
    never falls back, and its derivatives match central differences of the velocities
    and of the residual."""
    calls = fully_implicit_record(monkeypatch)
    m = two_feed.make_model(
        tmp_path / "r", momentum="fully_implicit", **REVERSALS[case]
    )
    if case.startswith("closed"):
        m.set_wellhead(None)
    _, ni, wasted = two_feed.run_steps(m, 1.0, 3)
    w = m.reservoir.wells[0]
    out, dirs = np.asarray(w.dfm.out), dfm_jacobian.frozen_directions(w)
    phase = int(out[6][9] > out[5][9])  # the phase that fills face 9
    print(f"{case}: Newton iterations {ni}, wasted timesteps {wasted}")
    assert all(level == 15 and fallbacks == 0 for level, fallbacks, _ in calls)
    assert out[3][9] < 0 < out[3][10] and dirs[phase][9] < 0 < dirs[phase][10]
    two = (out[5] > 1e-3) & (out[6] > 1e-3)
    assert two.any() == case.endswith("two phases")
    velocity, assembly = fd_errors(m)
    print(f"{case}: FD velocity {velocity:.2e}, assembly {assembly:.2e}")
    assert velocity < 1e-6 and assembly < 1e-4


@pytest.mark.parametrize(
    "kw",
    [
        {},
        {"momentum": "implicit_friction"},
        {"momentum": "implicit_local"},
        {"momentum": "fully_implicit"},
        {"momentum": "fully_implicit", "momentum_flux": "centred"},
    ],
    ids=str,
)
def test_trace_liquid_below_the_gas_density_takes_no_slip(kw, tmp_path, monkeypatch):
    """The inclined model at its dt_max of 2 s reaches faces with a trace of liquid whose
    OBL density lies below the gas density before 410 s; every preset runs on to 420 s
    without a wasted timestep, and the implicit ones without a fallback."""
    from darts.engines import redirect_darts_output
    from darts.models.dfm_model import DFMWellModel
    from darts.pipes.pipe import Pipe

    shutil.copytree(INCLINED, tmp_path / "m")
    monkeypatch.chdir(tmp_path / "m")
    spec = importlib.util.spec_from_file_location("dfm_implicit_inclined", "model.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "Pipe", lambda *a, **k: Pipe(*a, **{**k, **kw}))
    guarded = []
    after = DFMWellModel.after_converged_timestep

    def recorded(self):
        after(self)
        out = np.asarray(self.reservoir.wells[0].dfm.out)
        guarded.append(np.sum((out[5] > 0) & (out[6] > 0) & (out[8] <= out[7])))

    monkeypatch.setattr(DFMWellModel, "after_converged_timestep", recorded)
    redirect_darts_output("run.log")
    m = module.Model()
    m.init(platform="cpu")
    m.set_output()
    m.run(420 / 86400, save_well_data=False, save_reservoir_data=False, verbose=0)
    assert m.physics.engine.t * 86400 > 419.999 and sum(guarded) > 0
    assert m.nonlinear_solver.stats.n_timesteps_wasted == 0
    levels = {level for _, _, level in m.dfm_history["I1"]}
    assert levels == {m.wells["I1"].momentum_policy}
