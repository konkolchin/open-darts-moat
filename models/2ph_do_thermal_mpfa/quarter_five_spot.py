"""Thermal water flood of a quarter five-spot on the 2ph_do_thermal_mpfa physics.

Cold water is injected at a fixed rate into the corner cell (0, 0), fluid is produced at a fixed
pressure from the corner cell (L, L) and all outer boundaries are closed. The water front is a
self-sharpening shock; the slower temperature front is a nearly linear wave.

Run one case and store its fields (.npz) and statistics (.json) with::

    python quarter_five_spot.py --mesh wedge --n 64 --flux mpfa --scheme weno2 --time bdf2 --layers --out results
"""

import argparse
import json
import os
import time

import gmsh
import numpy as np
from darts.engines import (
    redirect_darts_output,
    set_num_threads,
    value_vector,
    well_control_iface,
)
from model import Model

from darts.discretization import FLOW_TIME, MOOD
from darts.nonlinear_solvers import NewtonSolver

L, H = 1000.0, 10.0  # side and thickness [m] set in meshes/*.geo
RUNTIME, RATE = 2000.0, 500.0  # [day], water injection rate [m3/day]: half a pore volume
HEAT_COND = 181.44  # rock conductivity [kJ/m/day/K]
WELL_RADIUS = 0.1  # [m]
DARCY = 0.0085267146719160104986876640419948  # mD m -> m3 cP / (day bar)


def mesh_name(kind, n, layers):
    """Wedge meshes of the layered case follow the band interfaces; hexahedra cannot."""
    return f"{kind}{'_bands' * (layers and kind == 'wedge')}_{n}"


def generate_mesh(kind, n, folder, layers=False):
    """Mesh the square with about n*n cells, structured hexahedra or unstructured wedges."""
    name = mesh_name(kind, n, layers)
    path = os.path.join(folder, name + ".msh")
    if os.path.exists(path):
        return path
    here = os.path.dirname(os.path.abspath(__file__))
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    if kind == "hex":
        gmsh.parser.setNumber("Nx_pt", [n + 1])
        gmsh.parser.setNumber("Ny_pt", [n + 1])
        gmsh.merge(os.path.join(here, "meshes", "transfinite.geo"))
    else:
        # A frontal mesh of triangles with edge lc has about 2.3 (L / lc)^2 cells
        gmsh.parser.setNumber("lc", [1.5 * L / n])
        gmsh.merge(os.path.join(here, "meshes", "wedge_bands.geo" if layers else "wedge.geo"))
    # Written under a private name first: parallel cases may mesh the same grid
    tmp = os.path.join(folder, f"{name}.{os.getpid()}.msh")
    gmsh.write(tmp)
    gmsh.finalize()
    os.replace(tmp, path)
    return path


class QuarterFiveSpot(Model):
    def __init__(
        self, mesh_file, flux, scheme, layers, n_steps, ramp=32, runtime=RUNTIME, rate=RATE, tolerance=1e-4
    ):
        # dt_first = dt / ramp, doubling up to dt: WENO2 does not converge a full first step
        self.dt, self.ramp, self.runtime, self.rate = runtime / n_steps, ramp, runtime, rate
        self.tolerance = tolerance
        super().__init__(
            discr_type=flux,
            mesh_file=mesh_file,
            layers=layers,
            heat_cond=HEAT_COND,
            transport_scheme=scheme,
        )

    def set_physics(self):
        super().set_physics()
        # Immobile connate water ahead of the front: saturation 0.1 at the initial pressure
        dens = self.physics.property_containers[0].density_ev
        water, oil = 0.1 * dens["wat"].evaluate(self.p_init), 0.9 * dens["oil"].evaluate(self.p_init)
        self.ini = value_vector([water / (water + oil)])

    def set_solver(self):
        super().set_solver()
        self.ts_control.dt_first = self.dt / self.ramp
        self.ts_control.dt_mult = 2
        self.ts_control.dt_max = self.dt
        self.ts_control.runtime = self.runtime
        self.nonlinear_solver = NewtonSolver(tolerance=self.tolerance, max_iterations=20)

    def set_wells(self):
        n_cells = self.reservoir.discr_mesh.n_cells
        self.centroids = np.array([c.values for c in self.reservoir.discr_mesh.centroids[:n_cells]])
        self.well_cells = {}
        for name, corner in (("PROD001", (L, L)), ("INJ001", (0.0, 0.0))):
            cell = int(((self.centroids[:, :2] - corner) ** 2).sum(axis=1).argmin())
            self.well_cells[name] = cell
            self.reservoir.add_well(name, depth=H / 2)
            self.reservoir.add_perforation(self.reservoir.wells[-1], cell, well_index=self.well_index(cell))

    def well_index(self, cell):
        """Peaceman index of a vertical well through a cell, from its own permeability and
        in-plane size, for the part of the well that a corner of the quarter five-spot holds:
        the angle the corner opens to in coordinates where the permeability is isotropic, 90°
        for isotropic rock. The BHP-controlled producer then fixes the same reservoir pressure
        on every grid."""
        k = np.array(self.reservoir.discr.perms[cell].values).reshape(3, 3)[:2, :2]
        side = np.sqrt(self.reservoir.volume_all_cells[cell] / H)  # of the square of equal area
        s = np.sqrt(k[1, 1] / k[0, 0])
        r_eq = 0.28 * side * np.sqrt(s + 1 / s) / (np.sqrt(s) + 1 / np.sqrt(s))
        k_inv = np.linalg.inv(k)
        angle = np.arccos(k_inv[0, 1] / np.sqrt(k_inv[0, 0] * k_inv[1, 1]))
        return angle * np.sqrt(np.linalg.det(k)) * H / np.log(r_eq / WELL_RADIUS) * DARCY

    def set_boundary_conditions(self):
        prod, inj = self.reservoir.wells
        self.physics.set_well_controls(
            wctrl=prod.control, control_type=well_control_iface.BHP, is_inj=False, target=self.p_init
        )
        self.physics.set_well_controls(
            wctrl=inj.control,
            control_type=well_control_iface.VOLUMETRIC_RATE,
            is_inj=True,
            target=self.rate,
            phase_name="wat",
            inj_composition=self.inj[:-1],
            inj_temp=self.inj[-1],
        )

    def fields(self):
        """Pressure, water saturation, temperature and water mass fraction per reservoir cell."""
        n_cells = self.reservoir.discr_mesh.n_cells
        X = np.array(self.physics.engine.X, copy=False)
        p, z, temp = X[0 : 3 * n_cells : 3], X[1 : 3 * n_cells : 3], X[2 : 3 * n_cells : 3]
        dens = self.physics.property_containers[0].density_ev
        volume_w, volume_o = z / dens["wat"].evaluate(p), (1 - z) / dens["oil"].evaluate(p)
        return p.copy(), volume_w / (volume_w + volume_o), temp.copy(), z.copy()


def case_tag(args):
    tag = f"{mesh_name(args.mesh, args.n, args.layers)}_{'layers' if args.layers else 'homog'}_{args.flux}_{args.scheme}"
    tag += "_bdf2" * (args.time == "bdf2") + "_mood" * (args.limiter == "mood")
    tag += f"_s{args.steps}" * (args.steps is not None) + f"_tol{args.tol:g}" * (args.tol != 1e-4)
    return tag


def run_case(args):
    tag = case_tag(args)
    os.makedirs(args.out, exist_ok=True)
    workdir = os.path.abspath(os.path.join(args.out, tag))
    os.makedirs(workdir, exist_ok=True)
    mesh_file = generate_mesh(args.mesh, args.n, os.path.abspath(args.out), args.layers)
    os.chdir(workdir)
    set_num_threads(args.threads)
    redirect_darts_output("run.log")

    t0 = time.time()
    n_steps = args.steps or 2 * args.n
    m = QuarterFiveSpot(mesh_file, args.flux, args.scheme, args.layers, n_steps=n_steps, tolerance=args.tol)
    m.discretization.time.flow = FLOW_TIME[args.time]()
    if args.limiter == "mood":
        m.discretization.limiter = MOOD()
    m.init()
    m.set_output()
    t_init = time.time() - t0

    # Cell averages at half and full time, well-cell histories at every report step
    n_reports, history, snapshots = 32, [], {}
    engine = m.physics.engine
    head = {w.name: w.well_head_idx for w in m.reservoir.wells}
    for report in range(1, n_reports + 1):
        m.run(m.runtime / n_reports, verbose=0)
        p, sw, temp, z = m.fields()
        prod = m.well_cells["PROD001"]
        history.append((engine.t, sw[prod], temp[prod], engine.X[3 * head["INJ001"]], p[prod]))
        if report in (n_reports // 2, n_reports):
            snapshots.update({f"p_{report}": p, f"sw_{report}": sw, f"t_{report}": temp, f"z_{report}": z})

    stats = m.nonlinear_solver.stats
    sim = m.timer.node["simulation"]
    data = engine.time_data
    rec = dict(
        tag=tag,
        mesh=args.mesh,
        n=args.n,
        layers=args.layers,
        flux=args.flux,
        scheme=args.scheme,
        time=args.time,
        limiter=args.limiter,
        steps=n_steps,
        tol=args.tol,
        threads=args.threads,
        cells=int(m.reservoir.discr_mesh.n_cells),
        nnz=len(engine.jac_cols),
        t_end=float(engine.t),
        wall=time.time() - t0,
        init=t_init,
        sim_time=sim.get_timer(),
        jac_time=sim.node["jacobian assembly"].get_timer(),
        lin_setup_time=sim.node["linear solver setup"].get_timer(),
        lin_solve_time=sim.node["linear solver solve"].get_timer(),
        timesteps=int(stats.n_timesteps_total),
        wasted_timesteps=int(stats.n_timesteps_wasted),
        newton=int(stats.n_newton_total),
        wasted_newton=int(stats.n_newton_wasted),
        linear=int(stats.n_linear_total),
        bound_fallbacks=int(getattr(engine, "weno_bound_fallback_count", 0)),
        geometry_fallbacks=int(getattr(engine, "weno_geometry_fallback_count", 0)),
        mood_passes=int(getattr(m.nonlinear_solver.stats, "n_mood_passes", 0)),
        fips_w=[float(v) for v in data["FIPS c 0 (kmol)"]],
        fips_o=[float(v) for v in data["FIPS c 1 (kmol)"]],
        dt=[float(v) for v in m.ts_control.time_step_size],
    )
    np.savez_compressed(
        os.path.join("..", tag + ".npz"), centroids=m.centroids, history=np.array(history), **snapshots
    )
    with open(os.path.join("..", tag + ".json"), "w") as f:
        json.dump(rec, f, indent=1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mesh", choices=("hex", "wedge"), default="hex")
    parser.add_argument("--n", type=int, default=32)
    parser.add_argument("--flux", choices=("tpfa", "mpfa"), default="mpfa")
    parser.add_argument("--scheme", choices=("spu", "weno2"), default="spu")
    parser.add_argument("--time", choices=tuple(FLOW_TIME), default="backward_euler")
    parser.add_argument("--layers", action="store_true", help="rotated anisotropic bands; else isotropic")
    parser.add_argument("--limiter", choices=("none", "mood"), default="none")
    parser.add_argument("--steps", type=int, help="time steps over the run (default 2 n)")
    parser.add_argument("--tol", type=float, default=1e-4, help="Newton tolerance")
    parser.add_argument("--out", default="results")
    parser.add_argument("--threads", type=int, default=1)
    run_case(parser.parse_args())
