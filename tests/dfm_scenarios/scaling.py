"""
Field-scale benchmark of DFM wells for the parity harness (tests/dfm_trace.py).

The coupled CO2 model (models/dfm_well/2ph_1comp_coupled_dfm_well_reservoir) on a
radial reservoir of --cells rings of 1 cm (1M by default) with --wells DFM wells of 41
segments. Every well injects at its wellhead through its own ramp-up source, as the
well of the model does with the total rate shared among the wells, and perforates the
innermost ring. The script runs the full run loop and reports the wall time, the
assembly, interpolation and DFM velocity timers and the interpolator counters of the
harness; OMP_NUM_THREADS sets the number of threads, --backend the Pipe backend
('python' and 'native' with 'OBL' properties). --digest writes raw-bit digests of every
assembly, to compare two runs, e.g. at two thread counts, with diff.
"""

import argparse
import hashlib
import os
import sys
import time

import darts  # noqa: F401  (its libstdc++ must load before numpy's)

# isort: split
import numpy as np

from darts.engines import ms_well, redirect_darts_output
from darts.pipes.define_pipe_geometry import PipeGeometry
from darts.pipes.pipe import Pipe
from darts.pipes.ramp_up_rate import RampUpRate
from darts.pipes.set_initial_conditions import LinearAmbientTemperature
from darts.reservoirs.struct_radial_reservoir import StructRadialReservoir

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from dfm_trace import Recorder, counters  # noqa: E402

COUPLED = "2ph_1comp_coupled_dfm_well_reservoir"
p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
p.add_argument(
    "--model-dir", default=os.path.join(HERE, "..", "..", "models", "dfm_well", COUPLED)
)
p.add_argument("--cells", type=int, default=1_000_000, help="reservoir rings")
p.add_argument(
    "--wells",
    type=int,
    default=1,
    help="DFM wells of 40 interfaces; the engine evaluates the interfaces of native "
    "wells in parallel from 256 interfaces (7 wells) on",
)
p.add_argument("--days", type=float, default=1 / 24 / 60, help="simulated time")
p.add_argument("--output", default="output_scaling")
p.add_argument("--backend", default="legacy", choices=("legacy", "python", "native"))
p.add_argument(
    "--digest",
    help="file for the digests of every assembly (step, attempt, iteration, status, "
    "DFM velocities and derivatives, Jacobian, RHS) and of the final X",
)
args = p.parse_args()

sys.path.insert(0, os.path.abspath(args.model_dir))
from model import Model  # noqa: E402


class ScalingModel(Model):
    def set_reservoir(self):
        n, self.well_1_ID = args.cells, 0.1016
        self.reservoir = StructRadialReservoir(
            self.timer,
            nz=1,
            dr=np.full(n, 0.01),
            dz=50,
            poro=np.full(n, 0.21),
            permr=np.full(n, 100.0),
            permz=np.full(n, 100.0),
            R0=self.well_1_ID / 2,
            rcond=259.2,
            hcap=5250,
            depth=2025,
        )
        self.reservoir.boundary_volumes["yz_plus"] = 1e20

    def set_wells(self):
        gas = {"phases_names": ["G"], "phases_compositions": [[1.0]]}
        fluid = dict(composition=np.array([1.0]), phase_name="G", pressure=60.0)
        fluid["temperature"] = 10 + 273.15
        self.wells = {}
        for k in range(args.wells):
            name = f"I{k + 1}"
            geom = PipeGeometry(name, 50 * np.ones(41), self.well_1_ID, 0.0, 2.032e-5)
            gas["pipe_intervals"] = [[0, geom.pipe_length]]
            ic = LinearAmbientTemperature(
                name, geom, self.physics, 7.81438, 15 + 273.15, 0.03, 0, gas
            )
            rate, ramp = 58895.98 / args.wells, 3 / (24 * 60)  # kmol/day, day
            dt0 = self.ts_control.dt_first
            source = RampUpRate(
                name, geom, self.physics, dt0, 0, "inflow", rate, ramp, dict(fluid)
            )
            obl, sources = args.backend != "legacy", {"RampUpRate1": source}
            kw = dict(backend=args.backend, prop_eval_method="OBL" if obl else "direct")
            self.wells[name] = Pipe(
                name, geom, self.physics, self.reservoir, ic, sources, **kw
            )
            self.reservoir.add_well(name, ms_well.MS_Type.DFM, well_geometry=geom)
            seg = geom.num_segments
            self.reservoir.add_perforation(
                name, (1, 1, 1), well_seg_idx=seg, well_diameter=geom.pipe_ID
            )

    def set_rhs_flux(self, t=None):
        """The source of every well at its wellhead, as Model.set_rhs_flux for one."""
        nv, mw = self.physics.n_vars, self.physics.property_containers[0].Mw
        rhs = np.zeros(self.reservoir.mesh.n_blocks * nv)
        for w in self.reservoir.wells:
            source = self.wells[w.name].source_sinks["RampUpRate1"]
            comp, block = source.inj_fluid_props["composition"], w.well_head_idx
            potential = self.reservoir.mesh.cell_spe[block] * np.sum(mw * comp)
            energy = source.inj_fluid_props["molar_enthalpy"] + potential
            rhs[block * nv : (block + 1) * nv] = (
                -np.append(comp, energy) * source.current_rate
            )
        return rhs


def timer(node, name):
    """Total time of the timers called name below node."""
    total = 0.0
    for key, child in node.node.items():
        total += child.get_timer() if key == name else timer(child, name)
    return total


def digest(*arrays):
    h = hashlib.blake2b(digest_size=16)
    for a in arrays:
        h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()


os.makedirs(args.output, exist_ok=True)
redirect_darts_output(os.path.join(args.output, "run.log"))
recorder = Recorder(arrays=False)
recorder.install()
m = ScalingModel()
m.init()
m.set_output(output_folder=os.path.abspath(args.output))
if args.digest:
    recorded = m.assemble_dfm_linear_system

    def assemble_dfm_linear_system(dt, t, iter_counter):
        """The recorded assembly; adds the digest of the DFM velocities to its call."""
        rc = recorded(dt, t, iter_counter)
        wells = m.reservoir.wells
        vels = [v for w in wells for v in (w.phases_vels, w.phases_vels_ders)]
        recorder.calls[-1]["vel_digest"] = digest(*vels)
        return rc

    m.assemble_dfm_linear_system = assemble_dfm_linear_system
start = time.perf_counter()
m.run(args.days, save_well_data=False, save_reservoir_data=False)
wall = time.perf_counter() - start

s, sim = m.nonlinear_solver.stats, m.timer.node["simulation"]
threads = os.environ.get("OMP_NUM_THREADS", "unset")
print(
    f"cells {args.cells}, DFM wells {args.wells}, backend {args.backend}, "
    f"OMP_NUM_THREADS {threads}"
)
print(
    f"TS {s.n_timesteps_total}({s.n_timesteps_wasted}), NI {s.n_newton_total}, "
    f"LI {s.n_linear_total}, run loop {wall:.2f} s"
)
for label, name in (
    ("assembly", "jacobian assembly"),
    ("interpolation", "interpolation"),
    ("OBL point generation", "point generation"),
    ("DFM C++", "dfm wells"),
    ("DFM Python", "dfm_well_velocity_calculation"),
    ("linear solver", "linear solver solve"),
):
    print(f"{label:24s} {timer(sim, name):9.3f} s")
trace = dict(calls=recorder.calls, runs=recorder.runs())
print(f"{len(recorder.calls)} assemblies; counters (prepare, DFM call, finish):")
for (_, name, kind), v in sorted(counters(trace).items()):
    print(f"  {name:20s} {kind:11s} {v.tolist()}")
if args.digest:
    keys = ("step", "attempt", "iter", "rc", "vel_digest", "jac_digest", "rhs_digest")
    with open(args.digest, "w") as f:
        for call in recorder.calls:
            f.write(" ".join(str(call.get(k)) for k in keys) + "\n")
        f.write(f"X {digest(m.physics.engine.X)}\n")
