"""
Two-feed scenario of the DFM momentum presets: a water producer whose wellhead
pressure is held by a BHP control, fed through linear IPRs at its bottom segment and
at a middle segment. A drawdown of the wellhead pressure from its static value starts
the flow; from the flowing steady state a further drawdown runs at a fixed timestep,
swept across the friction time d/(2 f |v|) of the well (about 10 s), and the scenario
reports the ringing of the mass flux G at the top interface and of the pressure at the
middle feed: the sign changes of their step-to-step differences, and the median ratio
of successive differences, negative when the steps alternate.

The model is the vertical OLGA model (models/dfm_well/
2ph_2comp_isothermal_dfm_vertical_well_vs_olga) without its pipe source: its 1000 m
DFM well of 20 segments full of water at 40 C, in a radial reservoir of one 50 m layer
per segment whose innermost cells keep their pressure, that of the static well at their
depth, so each feed is in balance with the static well. ``make_model`` also builds the
gas wells of tests/test_dfm_implicit.py.

    python tests/dfm_scenarios/two_feed.py [--momentum M ...] [--dt-s DT ...]
"""

import argparse
import importlib.util
import os
import shutil
import tempfile

import darts  # noqa: F401  (its libstdc++ must load before numpy's)

# isort: split
import numpy as np

from darts.engines import ms_well, redirect_darts_output, value_vector
from darts.engines import well_control_iface as wci
from darts.pipes.define_pipe_geometry import PipeGeometry
from darts.pipes.linear_dfm_well_ipr import (
    LinearDFMWellIPR,
    LinearDFMWellIPRConnection,
    PI_Type,
)
from darts.pipes.pipe import Pipe
from darts.pipes.set_initial_conditions import SingleAmbientTemperature
from darts.reservoirs.struct_radial_reservoir import StructRadialReservoir

HERE = os.path.dirname(os.path.abspath(__file__))
VERTICAL = os.path.join(
    HERE,
    "..",
    "..",
    "models",
    "dfm_well",
    "2ph_2comp_isothermal_dfm_vertical_well_vs_olga",
)
ZERO = 1e-10
OUT_G = 3
QUIET = dict(
    save_well_data=False, save_well_data_after_run=False, save_reservoir_data=False
)


def load_model_class(model_dir=VERTICAL):
    """The Model class of the vertical model's model.py."""
    spec = importlib.util.spec_from_file_location(
        "dfm_vertical_model", os.path.join(model_dir, "model.py")
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.Model


def make_model(
    work,
    feeds=((20, 1e7), (11, 1e7)),
    gas=False,
    head_p=10.0,
    max_newton=50,
    model_dir=VERTICAL,
    fluid=None,
    feed_z=None,
    feed_dp=0.0,
    **pipe_kw,
):
    """
    The producer, initialized in a copy of the model folder at work and at rest.

    :param feeds: (perforated segment, counted from 1 at the wellhead, mass PI
        [kg/day/bar]) of each feed; a feed draws from the layer at the segment's depth
    :param gas: Whether the well and the reservoir hold CO2 instead of water
    :param head_p: Static wellhead pressure [bar]; the BHP control starts at it
    :param fluid: Phase of each depth interval [m] of the well, e.g. [("G", 0, 500),
        ("L", 500, 1000)] for a gas cap, with a hydrostatic pressure profile; default
        the fluid of gas
    :param feed_z: CO2 fraction of the feed layers; default that of the well beside them
    :param feed_dp: Pressure of the feed layers above that of the static well [bar], or
        one per feed
    :param pipe_kw: Pipe arguments, e.g. momentum
    """
    fluid = fluid or [("G" if gas else "L", 0.0, 1000.0)]
    z_of = {"G": 1 - ZERO, "L": ZERO}

    class Model(load_model_class(model_dir)):
        def set_solver(self):
            super().set_solver()
            self.nonlinear_solver.spec.max_iterations = max_newton

        def set_reservoir(self):
            self.well_1_ID = 0.1
            self.reservoir = StructRadialReservoir(
                self.timer,
                nr=2,
                nz=20,
                dr=5,
                dz=50,
                poro=0.2,
                permr=200,
                permz=200,
                R0=0.05,
                R1=10,
                logspace=True,
                depth=25,
            )
            self.reservoir.boundary_volumes["yz_minus"] = 1e20

        def set_wells(self):
            name = "I1"
            geom = PipeGeometry(
                name, 50 * np.ones(20), self.well_1_ID, 0.0, 2.5e-5, False
            )
            contents = {
                "phases_names": [ph for ph, _, _ in fluid],
                "phases_compositions": [[z_of[ph], 1 - z_of[ph]] for ph, _, _ in fluid],
                "pipe_intervals": [[top, bottom] for _, top, bottom in fluid],
            }
            temperature = self.physics.property_containers[0].temperature
            ic = SingleAmbientTemperature(
                name, geom, self.physics, temperature, head_p, 0, contents, False
            )
            self.wells = {
                name: Pipe(name, geom, self.physics, self.reservoir, ic, **pipe_kw)
            }
            self.reservoir.add_well(name, ms_well.MS_Type.DFM, well_geometry=geom)
            nv = self.physics.n_vars
            self.p_static = ic.initial_conditions_vector[0::nv]
            # the layers hold the static well's state at their depth, the feed layers
            # feed_z and feed_dp
            self.layers = np.reshape(ic.initial_conditions_vector, (-1, nv)).copy()
            connections = []
            for (segment, pi), dp in zip(
                feeds, np.broadcast_to(feed_dp, len(feeds)), strict=True
            ):
                self.reservoir.add_perforation(
                    name,
                    (1, 1, segment),
                    segment,
                    geom.pipe_ID,
                    well_index=0.0,
                    well_indexD=0.0,
                )
                perforation = len(self.reservoir.get_well(name).perforations) - 1
                connections.append(
                    LinearDFMWellIPRConnection(name, perforation, pi, PI_Type.MASS)
                )
                self.layers[segment - 1, 0] += dp
                if feed_z is not None:
                    self.layers[segment - 1, 1] = feed_z
            self.linear_ipr = LinearDFMWellIPR(self, connections)

        def set_initial_conditions(self):
            # two radial cells per layer; layer k lies at the depth of segment k
            cells = np.repeat(self.layers, 2, axis=0).T
            state = dict(zip(self.physics.vars, cells, strict=True))
            self.physics.set_initial_conditions_from_array(self.reservoir.mesh, state)
            for w in self.reservoir.wells:
                w.init_state = value_vector(
                    self.wells[w.name].initial_conditions.initial_conditions_vector
                )

        def set_rhs_flux(self, t=None):
            return np.zeros(self.reservoir.mesh.n_blocks * self.physics.n_vars)

        def set_well_controls(self):
            self.set_wellhead(head_p)

        def set_wellhead(self, whp=None):
            """Hold the wellhead pressure at whp [bar], or close the wellhead: a NONE
            control, which set_well_controls cannot set, in a new control object."""
            w, ph = self.reservoir.wells[0], self.physics
            if whp is None:
                args = (
                    ph.n_vars,
                    ph.n_ops,
                    ph.thermal,
                    ph.well_ctrl_itor,
                    ph.thermal_var_itor,
                )
                w.control = wci(*args)
            else:
                ph.set_well_controls(w.control, wci.BHP, False, whp)

        def top_flux(self):
            """G [kg/m2/s] at the top interface in the last evaluation (positive downward)."""
            return float(np.asarray(self.reservoir.wells[0].dfm.out)[OUT_G][0])

        def segment_p(self, segment):
            """Pressure [bar] of a segment, counted from 1 at the wellhead."""
            w, nv = self.reservoir.wells[0], self.physics.n_vars
            return float(
                np.asarray(self.physics.engine.X)[(w.well_head_idx + segment - 1) * nv]
            )

    shutil.rmtree(work, ignore_errors=True)
    shutil.copytree(
        model_dir, work, ignore=shutil.ignore_patterns("__pycache__", "output*", "ref")
    )
    os.chdir(work)
    redirect_darts_output(os.path.join(work, "run.log"))
    m = Model()
    m.init(platform="cpu")
    m.set_output(output_folder=os.path.join(work, "output"))
    return m


def run_steps(m, dt_s, n):
    """n timesteps of dt_s [s]; returns their G at the top interface and Newton
    iterations, and the wasted timesteps."""
    G, ni, stats = [], [], m.nonlinear_solver.stats
    wasted = stats.n_timesteps_wasted
    for _ in range(n):
        m.run(dt_s / 86400, restart_dt=dt_s / 86400, verbose=0, **QUIET)
        G.append(m.top_flux())
        ni.append(m.nonlinear_solver.status.n_newton)
    return np.array(G), ni, stats.n_timesteps_wasted - wasted


def flow(m, whp, t_s=1200.0):
    """Hold the wellhead at whp [bar] and run t_s [s] from 0.1 s steps on, to the flowing
    steady state of a drawdown."""
    m.set_wellhead(whp)
    m.ts_control.dt_first, m.ts_control.dt_max = 0.1 / 86400, 60 / 86400
    m.run(t_s / 86400, restart_dt=0.1 / 86400, verbose=0, **QUIET)


def ringing(x):
    """Sign changes of the successive differences of x and their median ratio over the
    last half of the steps."""
    d = np.diff(x)
    flips = int(np.sum(np.sign(d[1:]) != np.sign(d[:-1])))
    tail = d[len(d) // 2 :]
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = float(np.median(tail[1:] / tail[:-1]))
    return flips, ratio


def step_response(momentum, dt_s, work, n=10, drawdown=1.5, step=0.5, feeds=None):
    """G at the top interface and p at the middle feed over n steps of dt_s [s] after a
    step of the wellhead pressure from a flowing steady state, with their ringing."""
    kw = dict(feeds=feeds) if feeds else {}
    m = make_model(work, momentum=momentum, **kw)
    flow(m, m.p_static[0] - drawdown)
    m.set_wellhead(m.p_static[0] - drawdown - step)
    feed = (feeds or ((20, 0), (11, 0)))[-1][0]
    G, p, ni = [], [], []
    for _ in range(n):
        g, i, wasted = run_steps(m, dt_s, 1)
        G += list(g)
        ni += i
        p.append(m.segment_p(feed))
    return dict(
        G=np.array(G), p=np.array(p), ni=ni, G_ring=ringing(G), p_ring=ringing(p)
    )


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument(
        "--momentum", nargs="+", default=["semi_explicit", "implicit_friction"]
    )
    p.add_argument("--dt-s", nargs="+", type=float, default=[1, 10, 100, 1000, 3600])
    p.add_argument("--steps", type=int, default=10)
    p.add_argument(
        "--work", default=None, help="scratch folder (default: a temporary one)"
    )
    args = p.parse_args()
    work = args.work or tempfile.mkdtemp(prefix="two_feed_")
    print(
        f"{'momentum':18s} {'dt [s]':>7s} {'G flips':>7s} {'G ratio':>8s} {'p flips':>7s} {'p ratio':>8s} NI  G_top [kg/m2/s]"
    )
    for dt_s in args.dt_s:
        for momentum in args.momentum:
            r = step_response(
                momentum, dt_s, os.path.join(work, f"{momentum}_{dt_s:g}"), args.steps
            )
            print(
                f"{momentum:18s} {dt_s:7g} {r['G_ring'][0]:7d} {r['G_ring'][1]:8.3f} {r['p_ring'][0]:7d} "
                f"{r['p_ring'][1]:8.3f} {sum(r['ni']):3d} "
                + " ".join(f"{g:.1f}" for g in r["G"]),
                flush=True,
            )


if __name__ == "__main__":
    main()
