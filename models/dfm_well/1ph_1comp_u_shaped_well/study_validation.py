"""
Validation study of the model's trajectory, segment and heat-link construction (README).

Cases: the model (n60); builds refined one at a time (n120, n240: segments; sagitta1e3:
survey sagitta; dtmax2 to dtmax8: the maximum time step halved up to three times; dt2 to
dt16: every time step halved, up to four times); the PETREL-based build of model.py at
commit LEGACY (legacy), its reproduction (v0) and builds that switch the causes of its
difference to the model on in the order of CHAIN (v1 to v5, then n60) or alone (ALONE).
Lanes: ci (600 s, the model's time stepping) and main (main.py's report steps and dt_max, to a
year). Every run closes the energy balance of the well and its envelope from boundary fluxes.

    python study_validation.py --out DIR [--jobs N]   # every run, then the report
    python study_validation.py run CASE LANE --out DIR | report --out DIR
"""

import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

from darts.engines import ms_well
from darts.pipes.add_lateral_heat_exchange import (
    add_numerical_well_lateral_heat_transfer,
)
from darts.pipes.define_pipe_geometry import TrajectoryPipeGeometry
from darts.wells import Trajectory

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import model as u  # noqa: E402

LEGACY, DAY = "d5e2c5cfc", 86400
STEPS = [s / DAY for s in (1, 1, 3, 5, 10, 10, 30, 60, 180, 300, 300, 300, 600, 1800, 3600, 14400, 21600, 43200)]
STEPS += [6, 23, 60, 90, 185]  # main.py's report steps to a year, and its dt_max from the elapsed time:
DT_MAX = [(90, 10), (30, 2), (7, 16 / 24), (1, 4 / 24), (6 / 24, 1000 / DAY), (1 / 24, 500 / DAY),
          (900 / DAY, 200 / DAY), (300 / DAY, 80 / DAY), (0, 40 / DAY)]
HORIZONS = {"ci": {"600 s": 600 / DAY}, "main": {"600 s": 600 / DAY, "1 day": 1, "1 year": 365}}
CHAIN = ["arcs", "tr_lengths", "tr_depths", "nodes", "records", "surface"]
ALONE = ["tr_lengths", "tr_depths", "nodes", "surface"]  # arcs alone is v1; records need every geometry cause
CASES = dict(n60={}, n120=dict(n=120), n240=dict(n=240), sagitta1e3=dict(sagitta=1e-3), legacy=None)
CASES |= {f"dtmax{2**k}": dict(dtmax=0.5**k) for k in range(1, 4)}
CASES |= {f"dt{2**k}": dict(dt=0.5**k) for k in range(1, 5)}  # dt16: ci lane only
CASES |= {f"v{k}": dict.fromkeys(CHAIN, False) | dict.fromkeys(CHAIN[:k], True) for k in range(len(CHAIN))}
CASES |= {c: CASES["v0"] | {c: True} for c in ALONE}
SERIES = {"segments": ["n60", "n120", "n240"], "sagitta": ["n60", "sagitta1e3"],
          "dt_max": ["n60", "dtmax2", "dtmax4", "dtmax8"], "time step": ["n60", "dt2", "dt4", "dt8", "dt16"]}


def exact(md):
    """Points of the exact path at MDs [m]."""
    a1, a2 = (np.clip((md - b) / 150, 0, np.pi / 2) for b in (850, 1050 + 75 * np.pi))
    x = 150 * (1 - np.cos(a1)) + np.clip(md - 850 - 75 * np.pi, 0, 200) + 150 * np.sin(a2)
    z = np.minimum(md, 850) + 150 * (np.sin(a1) + np.cos(a2) - 1) - np.maximum(md - 1050 - 150 * np.pi, 0)
    return np.column_stack((x, 0 * md, z))


class Balance:
    """
    Per converged step: outlet temperature (last regular segment), circulation dp, heat into
    the regular segments, and the energy balance of the CV (the well without its inlet and
    receiving segments, the envelope without its outer ring): the change of its energy (fluid
    and rock, potential energy included) from the engine's accumulation terms, and the energy
    leaving it through the inlet, the outlet, the receiving segment's heat link and the outer
    ring from the engine's fluxes (advection, potential energy, conduction).
    """

    def assemble_dfm_linear_system(self, dt, t, iter_counter):
        if iter_counter == 0:  # the start of the accumulation terms
            self.start = np.array(self.physics.engine.op_vals_arr_n)
        super().assemble_dfm_linear_system(dt, t, iter_counter)
        self.dt = dt

    def after_converged_timestep(self):
        super().after_converged_timestep()
        e, m, o, nph = self.physics.engine, self.reservoir.mesh, self.physics.reservoir_operators[0], self.physics.nph
        if not hasattr(self, "cv"):
            self._setup(m)
        new, old = np.reshape(e.op_vals_arr, (m.n_blocks, -1)), self.start.reshape(m.n_blocks, -1)
        sat, grav, acc, T = slice(o.SAT_OP, o.SAT_OP + nph), o.GRAV_OP + np.arange(nph), o.ACC_OP + 1, o.TEMP_OP
        sg = lambda v: (v[:, sat] * v[:, grav]).sum(1)
        stored = self.pv * (new[:, acc] - old[:, acc] + self.spe * (sg(new) - sg(old)))
        stored += self.rock * (new[:, T] - old[:, T])
        flux = lambda name: np.reshape(getattr(e, name), (self.bm.size, -1))
        mass, ff = flux("darcy_fluxes"), flux("fourier_fluxes")  # one component: one column per phase
        up = np.where(mass > 0, self.bm[:, None], self.bp[:, None])
        rate = np.divide(mass, new[up, o.FLUX_OP + 2 * np.arange(nph)], out=0 * mass, where=mass != 0)
        F = flux("heat_darcy_advection_fluxes").sum(1) + ff.sum(1) + flux("heat_diffusion_advection_fluxes").sum(1)
        F += (rate * new[up, grav] * self.spe[up]).sum(1)  # potential energy
        out = self.dt * np.array([F[p].sum() for p in self.parts])
        step = np.r_[stored[self.cv].sum(), out, np.reshape(e.RHS, (m.n_blocks, -1))[self.cv, 1].sum()]
        self.identity = max(self.identity, abs(step[:5].sum() - step[5]))  # these terms make up the energy residual
        self.tot += step
        X = np.reshape(e.X, (m.n_blocks, -1))[self.h:self.h + self.n]
        self.last = dict(T_out=X[-2, 1], dp=X[0, 0] - X[-1, 0], heat=-ff[self.links].sum())

    def _setup(self, m):
        """The CV, its boundary connections in four parts, the heat links and the cells' storage factors."""
        w, nres, nx = self.reservoir.wells[0], m.n_res_blocks, self.reservoir.nx
        h, n, bm, bp = w.well_head_idx, w.num_segments, np.asarray(m.block_m), np.asarray(m.block_p)
        self.cv = np.r_[np.arange(nres) % nx < nx - 1, np.zeros(m.n_blocks - nres, bool)]
        self.cv[h + 1:h + n - 1] = True
        b = self.cv[bm] & ~self.cv[bp]
        self.parts = [b & (bp == h), b & (bm == h + n - 2) & (bp == h + n - 1), b & (bm < nres) & (bp >= nres),
                      b & (bp < nres)]  # inlet, outlet, receiving segment's heat link, outer ring
        assert np.array_equal(b, np.logical_or.reduce(self.parts))
        self.links, self.bm, self.bp, self.h, self.n = (bm > h) & (bm < h + n - 1) & (bp < nres), bm, bp, h, n
        vol, poro, self.spe = np.asarray(m.volume), np.asarray(m.poro), np.asarray(m.cell_spe)
        self.pv, self.rock = vol * poro, vol * (1 - poro) * np.asarray(m.heat_capacity)
        self.tot, self.identity = np.zeros(6), 0.0

    def record(self):
        dE, i, o, r, b, res = self.tot  # time integrals of the outflows [kJ]
        st = self.nonlinear_solver.stats
        balance = dict(dE=dE, inlet=-i, outlet=o, receiving_link=r, outer=-b, imbalance=dE + i + o + r + b)
        return self.last | balance | dict(residual=res, identity=self.identity, steps=st.n_timesteps_total,
                                          newton=st.n_newton_total)


class Variant(Balance, u.Model):
    """
    The model with n segments and its survey resampled with the sagitta; each switch of CHAIN
    that is False takes a cause of its difference to the PETREL-based build back: arcs: the
    1-degree file (MD = cumulative chord) and its equal-MD faces; tr_lengths, tr_depths: chord
    lengths, chord-midpoint depths in the envelope; nodes: segment nodes at the chord
    midpoints; records: the helper's heat links; surface: the ambient profiles' head values
    at segment 0's node instead of the surface.
    """

    def __init__(self, n=60, sagitta=0.01, **switches):
        self.switch = SimpleNamespace(**dict.fromkeys(CHAIN, True) | switches)
        with mock.patch.object(u, "u_shaped_trajectory", partial(u.u_shaped_trajectory, sagitta=sagitta)):
            super().__init__(n)

    def set_reservoir(self):
        s = self.switch
        if not s.arcs:
            self.trajectory = Trajectory.from_file(HERE / "u_shaped_trajectory.txt")
            md = self.trajectory.branches[0].md
            self.md_faces = np.linspace(md[0], md[-1], self.md_faces.size)
            self.md_nodes = 0.5 * (self.md_faces[:-1] + self.md_faces[1:])
        f = self.faces = self.trajectory.position(self.md_faces)
        self.node_tvd = self.trajectory.position(self.md_nodes)[:, 2] if s.nodes else 0.5 * (f[:-1, 2] + f[1:, 2])
        keys = {k: None for k, on in (("axial_lengths", s.tr_lengths), ("depths", s.tr_depths)) if not on}
        tr = u.TrajectoryRadialReservoir
        with mock.patch.object(u, "TrajectoryRadialReservoir", lambda *a, **k: tr(*a, **(k | keys))):
            super().set_reservoir()

    def set_wells(self):
        if self.switch.records:
            return super().set_wells()
        f, name = self.faces, self.well_name
        g = TrajectoryPipeGeometry(name, self.md_faces, f[:, 2], self.node_tvd, f, self.well_ID, self.wall_roughness)

        def write(reservoir, _):  # add_well, then heat links from segments 1 to n - 1 to the innermost ring
            reservoir.add_well(name, ms_well.MS_Type.DFM, well_geometry=g)
            ring0, dr0 = np.arange(0, reservoir.n, reservoir.nx), float(self.completion.radial_cell_sizes[0])
            add_numerical_well_lateral_heat_transfer(name, g, reservoir, ring0, dr0, geometry_approximation="radial",
                                                     well_segments_idx=np.arange(1, g.num_segments))

        build = lambda *a, **k: SimpleNamespace(pipe_geometry=g)
        with mock.patch.multiple(u, build_well_geometry=build, write_well=write):
            super().set_wells()

    def ambient_head(self, geometry, surface_pressure):
        head = super().ambient_head(geometry, surface_pressure)
        return head if self.switch.surface else head | dict(pipe_head_pressure=surface_pressure, pipe_head_temperature=298.15)


def legacy(folder):
    """The PETREL-based build: model.py at LEGACY (git show) with this folder's other files."""
    git = ["git", "-C", HERE, "show", f"{LEGACY}:./model.py"]
    (folder / "model.py").write_text(subprocess.run(git, capture_output=True, text=True, check=True).stdout)
    (folder / "u_shaped_trajectory.txt").write_bytes((HERE / "u_shaped_trajectory.txt").read_bytes())
    spec = spec_from_file_location("legacy_model", folder / "model.py")
    spec.loader.exec_module(module := module_from_spec(spec))
    return type("Legacy", (Balance, module.Model), {})()


def run(case, lane, out):
    """Run a case in a lane and write its records at the horizons to out/<case>_<lane>.json."""
    wall, folder, keys = time.time(), out / f"{case}_{lane}", dict(CASES[case] or {})
    folder.mkdir(parents=True, exist_ok=True)
    os.chdir(folder)
    dt = keys.pop("dt", 1.0)
    dt_max = dt * keys.pop("dtmax", 1.0)
    model = legacy(folder) if case == "legacy" else Variant(**keys)
    model.ts_control.dt_first *= dt
    model.init(platform="cpu")
    model.physics.engine.enable_flux_output()
    model.set_output()
    quiet, records = dict(save_well_data=False, save_well_data_after_run=False, save_reservoir_data=False), {}
    if lane == "ci":
        model.ts_control.dt_max *= dt_max
        model.run(**quiet, verbose=False)
        records["600 s"] = model.record()
    else:
        t = 0.0
        for step in STEPS:
            model.ts_control.dt_max = dt_max * next(v for t0, v in DT_MAX if t >= t0)
            model.run(step, **quiet, verbose=False)
            t += step
            records |= {k: model.record() for k, h in HORIZONS[lane].items() if abs(t - h) < 1e-9 * h}
    g, res = getattr(model.reservoir, "trajectory_wells", {}).get(model.well_name), model.reservoir
    exact_tr = g and [np.array_equal(g.pipe_geometry.segment_lengths, res.axial_lengths),
                      np.array_equal(g.pipe_geometry.TVD_segments, res.z)]  # CV MD = TR lengths, node TVD = TR depth
    np.save("X.npy", np.asarray(model.physics.engine.X))
    result = dict(records=records, exact_tr=exact_tr, wall=time.time() - wall)
    (out / f"{case}_{lane}.json").write_text(json.dumps(result))


def report(out):
    """Print the geometry, refinement, attribution, energy-balance and run tables."""
    data = {p.stem: json.loads(p.read_text()) for p in out.glob("*_*.json")}
    get = lambda case, lane, h, q: data[f"{case}_{lane}"]["records"][h][q]
    row = lambda *cells: print("| " + " | ".join(map(str, cells)) + " |")
    print("Geometry: CVs, CV MD [m], faces and nodes off the exact path [m], max chord deficit and arc-midpoint offset")
    print("[m] (formulas s - 2R sin(s/2R), R(1 - cos(s/2R)), R = 150 m), CV MD = TR lengths and node TVD = TR depth")
    for n in (60, 120, 240):
        traj, f, c = u.u_shaped_trajectory(n)
        pf, pc, s = traj.position(f), traj.position(c), f[1] - f[0]
        off = max(np.abs(pf - exact(f)).max(), np.abs(pc - exact(c)).max())
        deficit = (np.diff(f) - np.linalg.norm(np.diff(pf, axis=0), axis=1)).max()
        offset = np.linalg.norm(pc - 0.5 * (pf[:-1] + pf[1:]), axis=1).max()
        row(n, f"{s:.5f}", f"{off:.1e}", f"{deficit:.7f} ({s - 300 * np.sin(s / 300):.7f})",
            f"{offset:.7f} ({150 * (1 - np.cos(s / 300)):.7f})", data.get(f"n{n}_ci", {}).get("exact_tr"))
    fmt = {"T_out": "{:.6f}", "dp": "{:.6f}", "heat": "{:.6e}"}
    for lane, h in (("ci", "600 s"), ("main", "600 s"), ("main", "1 day"), ("main", "1 year")):
        print(f"\nRefinement, {lane} lane at {h}: values, successive differences, observed orders")
        for name, cases in SERIES.items():
            for q in fmt:
                v = np.array([get(c, lane, h, q) for c in cases if f"{c}_{lane}" in data])
                d = np.diff(v)
                orders = np.log2(np.abs(d[:-1] / d[1:]), out=np.full(d.size - 1, np.nan), where=d[1:] != 0)
                row(name, q, " ".join(fmt[q].format(x) for x in v), " ".join(f"{x:.3e}" for x in d),
                    " ".join(f"{x:.2f}" for x in orders))
        print(f"\nAttribution, {lane} lane at {h}: legacy, v0 - legacy, each cause of CHAIN, total, causes alone")
        for q in fmt:
            v = [get(c, lane, h, q) for c in ["legacy", *(f"v{k}" for k in range(len(CHAIN))), "n60"]]
            alone = [get(c, lane, h, q) - v[1] for c in ALONE]
            row(q, fmt[q].format(v[0]), *(f"{x:.3e}" for x in [*np.diff(v), v[-1] - v[0], *alone]))
    print("\nEnergy balance [kJ]: run, horizon, change, inlet, outlet, receiving link, outer ring; imbalance and")
    print("residual sum per inlet energy; largest gap between a step's residual and its terms [kJ]")
    for key in sorted(data):
        for h, r in data[key]["records"].items():
            row(key, h, *(f"{r[k]:.6e}" for k in ("dE", "inlet", "outlet", "receiving_link", "outer")),
                f"{r['imbalance'] / r['inlet']:.2e}", f"{r['residual'] / r['inlet']:.2e}", f"{r['identity']:.1e}")
    print("\nRuns: case and lane, time steps, Newton iterations, wall time [s]")
    for key in sorted(data):
        r = list(data[key]["records"].values())[-1]
        row(key, int(r["steps"]), int(r["newton"]), f"{data[key]['wall']:.0f}")


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[1])
    p.add_argument("action", nargs="?", default="all", choices=("all", "run", "report"))
    p.add_argument("case", nargs="?", choices=CASES)
    p.add_argument("lane", nargs="?", choices=HORIZONS)
    p.add_argument("--jobs", type=int, default=8)
    p.add_argument("--out", type=Path, required=True, help="folder of the runs, outside the repository")
    a = p.parse_args()
    out = a.out.resolve()
    if a.action == "run":
        return run(a.case, a.lane, out) if a.case and a.lane else p.error("run needs CASE and LANE")
    out.mkdir(parents=True, exist_ok=True)
    if a.action == "all":  # longest runs first, one thread each unless OMP_NUM_THREADS is set
        jobs = [(c, k) for k in HORIZONS for c in CASES if k == "ci" or c != "dt16"]
        jobs.sort(key=lambda j: (j[1] == "ci", j[0] not in ("n240", "dt4", "dt8", "dt16", "dtmax4", "dtmax8")))
        env = os.environ | {"OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS", "1")}

        def job(j):
            with open(out / f"{j[0]}_{j[1]}.log", "w") as log:
                cmd = [sys.executable, __file__, "run", *j, "--out", str(out)]
                return subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, env=env).returncode

        with ThreadPoolExecutor(a.jobs) as pool:
            failed = [j for j, rc in zip(jobs, pool.map(job, jobs), strict=True) if rc]
        if failed:
            sys.exit(f"failed runs (logs in {out}): {failed}")
    report(out)


if __name__ == "__main__":
    main()
