"""Variable-step BDF2 (model.discretization.time.flow = BDF2()) on the TPFA and MPFA CPU engines:
second order in time where backward Euler is first order, the backward Euler start-up and
step-ratio fallback, the engines that reject it, and the MOOD limiter that bounds it."""

import numpy as np
import pytest

E = pytest.importorskip("darts.engines")

from darts.discretization import BDF2, MOOD, BackwardEuler  # noqa: E402
from darts.linear_solvers import SuperLUSolverSpec  # noqa: E402
from darts.models.darts_model import DartsModel  # noqa: E402
from darts.nonlinear_solvers import NewtonSolver  # noqa: E402
from darts.physics.base.physics import PhysicsBase  # noqa: E402
from darts.physics.base.property_container import PropertyContainer  # noqa: E402
from darts.physics.properties.basic import ConstFunc  # noqa: E402
from darts.physics.properties.density import DensityBasic  # noqa: E402
from darts.physics.properties.flash import SinglePhase  # noqa: E402
from darts.reservoirs.struct_reservoir import StructReservoir  # noqa: E402


class Diffusion(DartsModel):
    """A pressure bump diffusing in a closed 1-D domain of slightly compressible single-phase
    fluid. Without rock compressibility the operators are linear in pressure, the OBL tables
    are exact, and the error is that of the time discretization."""

    def __init__(self, scheme, dt, dt_mult=1.0, nx=50):
        super().__init__()
        self.discretization.time.flow = scheme
        self.step, self.mult = dt, dt_mult
        self.reservoir = StructReservoir(
            self.timer, nx=nx, ny=1, nz=1, dx=2.0, dy=10.0, dz=10.0,
            permx=10.0, permy=10.0, permz=10.0, poro=0.2, depth=1000.0,
        )  # fmt: skip
        pc = PropertyContainer(
            ['wat'], ['w'], Mw=[18.015], rock_comp=0.0, temperature=1.0
        )
        pc.flash_ev = SinglePhase(nc=1)
        pc.density_ev = {'wat': DensityBasic(dens0=1000.0, compr=1e-4)}
        pc.viscosity_ev = {'wat': ConstFunc(1.0)}
        pc.rel_perm_ev = {'wat': ConstFunc(1.0)}
        self.physics = PhysicsBase(
            ['w'], ['wat'], self.timer, axes_step=[1.0], axes_origin=[1.0],
            state_spec=PhysicsBase.StateSpecification.P,
        )  # fmt: skip
        self.physics.add_property_region(pc)

    def set_wells(self, verbose=None):
        pass

    def set_well_controls(self):
        pass

    def set_initial_conditions(self):
        x = np.arange(self.reservoir.nx) + 0.5
        p = 100.0 + 20.0 * np.exp(-(((x - 25.0) / 5.0) ** 2))
        self.physics.set_initial_conditions_from_array(
            mesh=self.reservoir.mesh, input_distribution={self.physics.vars[0]: p}
        )

    def set_solver(self):
        tc = self.ts_control
        tc.dt_first, tc.dt_mult, tc.dt_min = self.step, self.mult, 1e-12
        tc.dt_max = self.step if self.mult == 1.0 else 1e3
        tc.eta = np.full_like(
            np.asarray(tc.eta, dtype=float), 1e10
        )  # growth by dt_mult only
        super().set_solver()
        self.linear_solver.spec = SuperLUSolverSpec()
        self.nonlinear_solver = NewtonSolver(tolerance=1e-13, max_iterations=20)


def run(scheme, dt, tmp_path, dt_mult=1.0, runtime=0.4):
    m = Diffusion(scheme, dt, dt_mult)
    m.init()
    m.set_output(
        output_folder=str(tmp_path / f'{scheme.NAME}_{dt:g}_{dt_mult:g}'), verbose=0
    )
    m.run(runtime, verbose=False)
    return m, np.array(m.physics.engine.X, copy=True)


def orders(scheme, dts, ref, tmp_path, **kw):
    errors = [np.abs(run(scheme, dt, tmp_path, **kw)[1] - ref).max() for dt in dts]
    return [np.log2(a / b) for a, b in zip(errors, errors[1:], strict=False)]


def run_steps(scheme, steps):
    """The model's Newton solver over a given step sequence."""
    m = Diffusion(scheme, steps[0])
    m.init()
    t = 0.0
    for dt in steps:
        assert m.run_timestep(dt, t, False)
        t += dt
        m.physics.engine.t = t
    return np.array(m.physics.engine.X, copy=True)


def test_bdf2_is_second_order_where_backward_euler_is_first(tmp_path):
    ref = run(BDF2(), 0.4 / 1280, tmp_path)[1]
    dts = [0.4 / 20, 0.4 / 40, 0.4 / 80]
    be = orders(BackwardEuler(), dts, ref, tmp_path)
    bdf2 = orders(BDF2(), dts, ref, tmp_path)
    assert all(0.9 < q < 1.3 for q in be), be
    assert all(1.9 < q < 2.4 for q in bdf2), bdf2


def test_variable_steps_stay_second_order(tmp_path):
    # steps alternate between 1.2 h and h/1.2: step ratios 1.44 and 0.69
    ref = run(BDF2(), 0.4 / 1280, tmp_path)[1]
    err = []
    for n in (20, 40, 80):
        h = 0.4 / (n * (1.2 + 1 / 1.2))
        err.append(np.abs(run_steps(BDF2(), [1.2 * h, h / 1.2] * n) - ref).max())
    q = [np.log2(a / b) for a, b in zip(err, err[1:], strict=False)]
    assert all(q > 1.8 for q in q), q


def test_run_caps_the_step_growth_at_the_ratio(tmp_path):
    m, _ = run(BDF2(max_step_ratio=1.25), 0.001, tmp_path, dt_mult=2.0)
    dt = np.asarray(m.ts_control.time_step_size)
    assert np.all(dt[1:-1] / dt[:-2] <= 1.25 + 1e-12)  # the last step is clipped


def test_order_falls_back_to_backward_euler(tmp_path):
    m, _ = run(BDF2(), 0.01, tmp_path, runtime=0.02)
    e = m.physics.engine
    assert e.use_bdf2 and e.time_history_valid and e.time_order == 2
    for dt, order in ((0.015, 2), (0.05, 1), (0.05, 2)):  # 0.05/0.015 > 1.5
        e.assemble_linear_system(dt)
        assert e.time_order == order and (e.flux_dt < dt) == (order == 2)
        e.prev_usual_dt = dt
    e.time_history_valid = False  # what a driver sets after a discontinuity
    e.assemble_linear_system(0.01)
    assert e.time_order == 1 and e.flux_dt == 0.01


def test_only_the_cpu_flow_engines_accept_it():
    for engine in (E.engine_super_elastic_cpu1_2(), E.engine_pm_cpu()):
        with pytest.raises(ValueError, match='not implemented by this engine'):
            engine.use_bdf2 = True
    for e in (E.engine_super_cpu1_1(), E.engine_super_mp_cpu2_2()):
        e.use_bdf2 = True
        assert e.use_bdf2 and e.bdf2_max_step_ratio == 1.5


def test_mpfa_engine_reproduces_the_tpfa_engine(
    quarter_five_spot, tmp_path, monkeypatch
):
    """On isotropic hexahedra both flux families assemble the same thermal two-phase equations,
    so the MPFA engine under BDF2 must reproduce the TPFA engine checked above."""
    monkeypatch.chdir(tmp_path)
    mesh = quarter_five_spot.generate_mesh('hex', 8, str(tmp_path))
    fields = {}
    for flux, scheme in (('tpfa', BDF2()), ('mpfa', BDF2()), ('mpfa', BackwardEuler())):
        m = quarter_five_spot.QuarterFiveSpot(
            mesh, flux, 'spu', layers=False, n_steps=16, runtime=500.0
        )
        m.discretization.time.flow = scheme
        m.init()
        m.set_output(output_folder=str(tmp_path / f'{flux}_{scheme.NAME}'), verbose=0)
        m.run(m.runtime, verbose=False)
        assert m.physics.engine.time_order == (2 if scheme.NAME == 'bdf2' else 1)
        fields[flux, scheme.NAME] = np.array(m.fields())
    # pressure [bar], water saturation, temperature [K] and water mass fraction; the engines
    # take different Newton paths, so they agree to the Newton tolerance, while BDF2 moves
    # the fields by more than 1e-2
    np.testing.assert_allclose(
        fields['mpfa', 'bdf2'], fields['tpfa', 'bdf2'], rtol=0, atol=5e-4
    )
    assert (
        np.abs(fields['mpfa', 'bdf2'] - fields['mpfa', 'backward_euler']).max() > 1e-2
    )


def quarter_five_spot_run(qfs, tmp_path, name, flow, limiter=None, scheme='weno2'):
    """The 16 x 16 isotropic quarter five-spot over 1000 days in 32 steps."""
    mesh = qfs.generate_mesh('hex', 16, str(tmp_path))
    m = qfs.QuarterFiveSpot(
        mesh, 'mpfa', scheme, layers=False, n_steps=32, runtime=1000.0
    )
    m.discretization.time.flow = flow
    m.discretization.limiter = limiter
    m.init()
    m.set_output(output_folder=str(tmp_path / name), verbose=0)
    m.run(m.runtime, verbose=False)
    return m


def test_mood_bounds_the_bdf2_overshoot(quarter_five_spot, tmp_path, monkeypatch):
    """Behind the water front BDF2 extrapolates the saturation jump past the residual oil
    plateau; MOOD keeps every cell within the range of its neighbourhood, so the maximum
    stays at the backward Euler one."""
    monkeypatch.chdir(tmp_path)
    sw = {}
    for name, flow, limiter in (
        ('be', BackwardEuler(), None),
        ('bdf2', BDF2(), None),
        ('mood', BDF2(), MOOD()),
    ):
        m = quarter_five_spot_run(quarter_five_spot, tmp_path, name, flow, limiter)
        sw[name] = m.fields()[1]
    assert sw['bdf2'].max() > sw['be'].max() + 0.02
    assert sw['mood'].max() < sw['be'].max() + 1e-3
    assert m.nonlinear_solver.stats.n_mood_passes > 0


def test_mood_without_troubled_cells_is_the_unlimited_scheme(
    quarter_five_spot, tmp_path, monkeypatch
):
    """Per-connection multipliers and histories reproduce the cell form of BDF2 exactly."""
    monkeypatch.chdir(tmp_path)
    plain = quarter_five_spot_run(quarter_five_spot, tmp_path, 'plain', BDF2())
    loose = quarter_five_spot_run(
        quarter_five_spot, tmp_path, 'loose', BDF2(), MOOD(tolerance=1e9)
    )
    assert loose.nonlinear_solver.stats.n_mood_passes == 0
    np.testing.assert_array_equal(np.array(loose.fields()), np.array(plain.fields()))


def test_mood_keeps_the_transfers_conservative(
    quarter_five_spot, tmp_path, monkeypatch
):
    """A connection that drops to backward Euler does so on both sides: every transfer of
    the accepted step leaves one block and enters the other."""
    monkeypatch.chdir(tmp_path)
    m = quarter_five_spot_run(quarter_five_spot, tmp_path, 'mood', BDF2(), MOOD())
    assert m.nonlinear_solver.stats.n_mood_passes > 0
    mesh, e = m.reservoir.mesh, m.physics.engine
    transfer = np.array(e.conn_transfer).reshape(len(mesh.block_m), -1)
    index = {
        (a, b): k
        for k, (a, b) in enumerate(zip(mesh.block_m, mesh.block_p, strict=False))
    }
    pairs = [
        (k, index[b, a]) for (a, b), k in index.items() if a < b and (b, a) in index
    ]
    assert len(pairs) > 0
    forward, backward = transfer[[k for k, _ in pairs]], transfer[[k for _, k in pairs]]
    np.testing.assert_allclose(
        forward, -backward, rtol=1e-12, atol=1e-12 * np.abs(transfer).max()
    )


def test_only_the_mpfa_engine_accepts_mood():
    for engine in (E.engine_super_cpu2_2(), E.engine_pm_cpu()):
        with pytest.raises(ValueError, match='MOOD limiter is not implemented'):
            engine.mood = True
    e = E.engine_super_mp_cpu2_2()
    e.mood = True
    assert e.mood and e.mood_tolerance == 1e-3 and e.mood_max_passes == 10
