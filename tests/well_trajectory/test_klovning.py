"""
Test fishbone wells against the benchmarks B3 and B4 after Klovning (2016).

Reference: Klovning, C.-I. (2016), Simulation of Wells with Fishbones using ECLIPSE, MSc thesis, NTNU,
https://hdl.handle.net/11250/2392298. The thesis simulates a horizontal well with one sub of four 12 m needles at
90 degree phasing on fine ECLIPSE grids, and reports its steady rate over that of the same well without needles. The
tests call this ratio minus 1 the uplift. The ratios below are read from the vector figures of the thesis, to ±0.005.

The replica rebuilds the fine-grid model of the thesis (pp. 16-19, 41): 284 m (x) by the sub spacing (y) by 284 m (z),
with k = 1 mD and φ = 0.3. The bore along y is a 0.155 m square of cells with k_w = 1e5 mD, the needles are 0.012 m
cells with k_f = 1e8 mD, and the cells grow logarithmically away from the bore and the needles (eq. 8). B3 checks the
replica against the thesis, and B4 the uplift of a trajectory well, an EPM tree from ``Trajectory.add_fishbones``,
against the replica. Both models hold single-phase oil, have 1000 times the volume in the boundary planes at the x and z
ends, and run one 1000-day step, after which the interior is near steady state.
"""

import numpy as np
from scipy.optimize import brentq

from darts.physics.base.physics import PhysicsBase
from darts.reservoirs.struct_reservoir import StructReservoir
from darts.wells import Completion, Trajectory, add_trajectory_well

from .conftest import *

# rate ratios q_FB/q_open by sub spacing [m] (Fig. 3.1) and by needle length [m] at 20 m spacing (Fig. 3.9)
FIG31 = {15: 1.603, 20: 1.493, 30: 1.351, 40: 1.273, 60: 1.190}
FIG39 = {2.1: 1.045, 3.2: 1.086, 4.9: 1.159, 7.67: 1.288, 12: 1.496, 22: 1.969}
# first cell size ΔL1 of eq. 8, width of the needles and the sub plane, needle length, bore radius [m]
D1, DW, LN, RW = 0.0179, 0.012, 12.0, 0.0825
OUTER = [10.0] + [20.0] * 6  # sizes of the cells beyond the needle zone [m]
ZONE = DW / 2 + 4 * D1 + LN  # half width of the needle zone [m]


def cells(d, length, n=None, ratio=None):
    """
    Return the sizes d·c^i, i = 1 to n, of n cells that fill ``length`` [m], with the growth factor c solved for (eq. 8
    of the thesis with ΔL1 = d). With ``n=None``, n is the cell count that gives c close to ``ratio``.
    """
    if n is None:
        n = np.log(1 + length * (ratio - 1) / (d * ratio)) / np.log(ratio)
        n = max(1, round(n))
    c = brentq(lambda c: d * c * (c**n - 1) / (c - 1) - length, 1 + 1e-9, 1e3)
    return d * c ** np.arange(1, n + 1)


def mirror(side, centre):
    """Return the cell sizes of an axis symmetric about a centre cell: ``side`` reversed, ``centre``, ``side``."""
    return np.r_[side[::-1], centre, side]


def box(dx, dy, k):
    """
    Build an S grid from TVD 1000 m with cell sizes dx, dy, dx along x, y, z, porosity 0.3, permeability k [mD], and the
    boundary planes at the x and z ends enlarged 1000 times. Return it with the bore along y through its centre.
    """
    d = np.meshgrid(dx, dy, dx, indexing="ij")
    n = (dx.size, dy.size, dx.size)
    res = StructReservoir(timer(), *n, *d, k, k, k, 0.3, start_z=1e3)
    v = 1e3 * d[0] * d[1] * d[2]
    res.boundary_volumes |= dict(yz_minus=v[0], yz_plus=v[-1])
    res.boundary_volumes |= dict(xy_minus=v[..., 0], xy_plus=v[..., -1])
    res.init_reservoir()
    x = dx.sum() / 2
    return res, Trajectory.from_xyz([[x, 0, 1e3 + x], [x, dy.sum(), 1e3 + x]])


def replica(spacing, n_gr, needles=True, n=None):
    """
    Build the replica for a sub spacing [m] and nGR = ``n_gr``, with or without needles of ``n`` cells per arm (default
    ``n_gr``, 12 m), and return it with the arguments of its one-block well. The well's r0 is raised to 1.1 RW, which
    does not matter beside k_w.
    """
    dx = mirror(np.r_[[D1] * 4, cells(D1, LN, n=n_gr), OUTER], DW)
    dy = mirror(cells(DW, spacing / 2 - DW / 2, ratio=2.4), DW)
    k = np.ones((dx.size, dy.size, dx.size))
    c, j, n = dx.size // 2, dy.size // 2, n or n_gr
    k[c - 4 : c + 5, :, c - 4 : c + 5] = 1e5  # the modified well, 9 x 9 cells
    if needles:
        arm = np.r_[c - 4 - n : c - 4, c + 5 : c + 5 + n]
        k[arm, j, c] = k[c, j, arm] = 1e8
    res, bore = box(dx, dy, k)
    return res, dict(trajectory=bore, diameter=2 * RW, segmentation="single")


def fishbone(spacing, needles=True, split=False):
    """
    Build the trajectory model for a sub spacing [m] and return it with the arguments of its well. Around a 0.5 m centre
    cell, so that r0 > RW, the cells grow by about 1.3, and ``split=True`` halves them. With ``needles``, one sub at
    mid-length carries four needles of 0.014 m diameter, completed over their full length.
    """
    xs = cells(0.5, ZONE - 0.25, ratio=1.3)
    ys = cells(0.5, spacing / 2 - 0.25, ratio=1.3)
    if split:
        xs, ys = np.repeat(xs / 2, 2), np.repeat(ys / 2, 2)
    res, traj = box(mirror(np.r_[xs, OUTER], 0.5), mirror(ys, 0.5), 1.0)
    ly, comps = traj.branches[0].md[-1], None
    if needles:
        kw = dict(length=LN, exit_angle=90.0, build_angle=0.0)
        ids = traj.add_fishbones([ly / 2], 4, **kw)
        comps = [Completion(0.0, ly)]
        comps += [Completion(ly / 2, ly / 2 + LN, b, diameter=0.014) for b in ids]
    return res, dict(trajectory=traj, completions=comps, diameter=2 * RW)


def oil(timer):
    """Build single-phase oil with the density, compressibility and viscosity of the thesis (App. A, B)."""
    from darts.physics.dead_oil import DeadOilProperties
    from darts.physics.properties.basic import ConstFunc
    from darts.physics.properties.density import DensityBasic

    pc = DeadOilProperties(["oil"], ["o"], np.ones(1), temperature=1.0)
    pc.density_ev = dict(oil=DensityBasic(600.0, 2.1e-4, 310.0))
    pc.viscosity_ev = dict(oil=ConstFunc(0.54))
    pc.rel_perm_ev = dict(oil=ConstFunc(1.0))
    spec = PhysicsBase.StateSpecification.P
    physics = PhysicsBase(["o"], ["oil"], timer, [1.0], state_spec=spec)
    physics.add_property_region(pc)
    return physics


class Oil(RunModel):
    """
    Model of single-phase oil from 350 bar with a producer P at a BHP of 310 bar, built by ``add_trajectory_well``, and
    one 1000-day time step. Gravity is off, as steady single-phase rates hardly depend on it.
    """

    def __init__(self, reservoir, well, folder):
        add = lambda r: add_trajectory_well(r, "P", **well)
        state = lambda depth: {"pressure": 350.0}
        super().__init__(
            reservoir, add, folder, bhp=310.0, dt=1000.0, physics=oil, state=state
        )

    def set_boundary_conditions(self):
        # switch gravity off after init_wells has set the coefficients and before the engine reads them
        self.reservoir.mesh.init_grav_coef(0.0)


def rate(model, folder):
    """
    Run ``Oil`` for one 1000-day step on a (reservoir, well arguments) pair and return the rate times viscosity, the sum
    of WI·(p_cell - p_node) over the records [m³·cP/day].
    """
    m = Oil(*model, folder)
    m.run(1000.0, **QUIET)
    x, w = np.asarray(m.physics.engine.X), m.reservoir.wells[0]
    return sum(wi * (x[i] - x[w.well_body_idx + s]) for s, i, wi, _ in w.perforations)


def uplift(build, folder, *args, **kw):
    """Return the uplift q_FB/q_open - 1 of the models ``build(*args, needles, **kw)`` with and without needles."""
    q = [rate(build(*args, n, **kw), folder / str(n)) for n in (True, False)]
    return float(q[0] / q[1] - 1)


def test_b4_fishbone_uplift(tmp_path, monkeypatch, record_property):
    """
    Check benchmark B4: at 20 m and 60 m sub spacing, the uplift of the trajectory well, on the 0.5 m grading and on one
    twice as fine, must be within 20 % of the uplift of the replica with nGR = 8 and 12, and u(20) > u(60) > 0.
    """
    monkeypatch.chdir(tmp_path)
    u = {}
    for s in (20, 60):
        u_rep = [uplift(replica, tmp_path / f"replica{s}_{n}", s, n) for n in (8, 12)]
        u[s] = [
            uplift(fishbone, tmp_path / f"{f}{s}", s, split=f) for f in (False, True)
        ]
        record_property(f"uplift_{s}m", (*u[s], *u_rep))
        record_property(f"uplift_change_finer_{s}m", u[s][1] / u[s][0] - 1)
        assert max(abs(v / r - 1) for v in u[s] for r in u_rep) <= 0.2
    assert all(a > b > 0 for a, b in zip(u[20], u[60], strict=True))


def test_b3_replica_vs_eclipse(tmp_path, monkeypatch, record_property):
    """
    Check benchmark B3: the rate ratios of the replica with nGR = 12 against Fig. 3.1 of the thesis over the sub
    spacing, and against Fig. 3.9 over the needle length at 20 m spacing, with each needle ending at the log-grid face
    nearest to its length. The uplifts must agree within 5 %, the accuracy that the thesis estimates for its model
    (p. 39), plus 0.005, the reading accuracy; a 5 % bound on the ratio alone would accept the 2.1 m point without
    needles. The replica enlarges the boundary planes at the x and z ends, not at the y and z ends as the thesis does
    (p. 41), as only these reproduce Fig. 3.1 within 5 %.
    """
    monkeypatch.chdir(tmp_path)
    by_spacing = {s: 1 + uplift(replica, tmp_path / f"{s}", s, 12) for s in FIG31}
    q0 = rate(replica(20, 12, False), tmp_path / "open")
    faces = np.cumsum(np.r_[cells(D1, LN, n=12), OUTER[0]])
    by_length = {}
    for length in FIG39:
        n = int(np.argmin(np.abs(faces - length))) + 1
        by_length[length] = float(rate(replica(20, 12, n=n), tmp_path / f"n{n}") / q0)
    record_property("ratio_by_spacing", by_spacing)
    record_property("ratio_by_length", by_length)
    for got, ref in ((by_spacing, FIG31), (by_length, FIG39)):
        u, u_ref = (np.subtract(list(d.values()), 1) for d in (got, ref))
        np.testing.assert_allclose(u, u_ref, rtol=0.05, atol=0.005)
