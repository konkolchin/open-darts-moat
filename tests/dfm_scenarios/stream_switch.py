"""
Stream-switch scenario of the DFM parity harness (tests/dfm_trace.py): the wellhead
control of an injector DFM well switches between a liquid and a gas stream.

The model is the vertical OLGA model (models/dfm_well/
2ph_2comp_isothermal_dfm_vertical_well_vs_olga) without its pipe source: CO2-H2O at
40 C, a 1000 m vertical DFM well of 20 segments, initially full of water, whose bottom
segment feeds a 2-cell radial reservoir through a linear IPR. The wellhead carries a
phase mass-rate control (or a total mass-rate or pressure control); after each
period the control switches to the next phase of --seq with the pure stream of that
phase. DFM wells support no constraints, so the control has none.
"""

import argparse
import os
import sys

import darts  # noqa: F401  (its libstdc++ must load before numpy's)

# isort: split
import numpy as np

from darts.engines import ms_well, redirect_darts_output, well_control_iface
from darts.pipes.define_pipe_geometry import PipeGeometry
from darts.pipes.linear_dfm_well_ipr import (
    LinearDFMWellIPR,
    LinearDFMWellIPRConnection,
    PI_Type,
)
from darts.pipes.pipe import Pipe
from darts.pipes.set_initial_conditions import SingleAmbientTemperature

HERE = os.path.dirname(os.path.abspath(__file__))
VERTICAL = "2ph_2comp_isothermal_dfm_vertical_well_vs_olga"
p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
p.add_argument(
    "--model-dir",
    default=os.path.join(HERE, "..", "..", "models", "dfm_well", VERTICAL),
)
p.add_argument("--ctrl", choices=["rate", "bhp", "totrate"], default="rate")
p.add_argument("--seq", default="L,G,L", help="injected phase of each period")
p.add_argument("--period-min", type=float, default=3.0, help="period length [min]")
p.add_argument("--report-min", type=float, default=1.0, help="report step [min]")
p.add_argument("--rate-kgs", type=float, default=2.0, help="mass rate [kg/s]")
p.add_argument("--whp", type=float, default=30.0, help="pressure target [bar]")
p.add_argument("--dt-first-s", type=float, default=1.0)
p.add_argument("--dt-max-s", type=float, default=2.0)
p.add_argument("--max-newton", type=int, default=10)
p.add_argument("--exclude-top", action="store_true", help="Pipe option of that name")
p.add_argument("--output", default="output_switch")
args = p.parse_args()

sys.path.insert(0, os.path.abspath(args.model_dir))
from model import Model  # noqa: E402

ZERO = 1e-10
STREAM = {"G": [1 - ZERO], "L": [ZERO]}  # z_CO2 of the injected stream


class SwitchModel(Model):
    def __init__(self):
        super().__init__()
        self.ts_control.dt_first = args.dt_first_s / 86400
        self.ts_control.dt_max = args.dt_max_s / 86400

    def set_solver(self):
        super().set_solver()
        self.nonlinear_solver.spec.max_iterations = args.max_newton

    def set_wells(self):
        # The pipe, initial conditions and IPR of the vertical model without its
        # source: the C++ wellhead control imposes the injection.
        name = "I1"
        geom = PipeGeometry(name, 50 * np.ones(20), self.well_1_ID, 0.0, 2.5e-5, False)
        temperature = self.physics.property_containers[0].temperature
        water = {
            "phases_names": ["L"],
            "phases_compositions": [[ZERO, 1 - ZERO]],
            "pipe_intervals": [[0, geom.pipe_length]],
        }
        ic = SingleAmbientTemperature(
            name, geom, self.physics, temperature, 10.0, 0, water, False
        )
        self.wells = {
            name: Pipe(
                name,
                geom,
                self.physics,
                self.reservoir,
                ic,
                exclude_top_control_block_from_velocity=args.exclude_top,
            )
        }
        self.reservoir.add_well(name, ms_well.MS_Type.DFM, well_geometry=geom)
        self.reservoir.add_perforation(
            name,
            res_cell_idx=(1, 1, 1),
            well_seg_idx=geom.num_segments,
            well_diameter=geom.pipe_ID,
            well_index=0.0,
            well_indexD=0.0,
        )
        perforation = len(self.reservoir.get_well(name).perforations) - 1
        connection = LinearDFMWellIPRConnection(
            well_name=name,
            perforation_index=perforation,
            pi=1e5,
            pi_type=PI_Type.MASS,
            ipr_pressure_offset=0.0,
        )
        self.linear_ipr = LinearDFMWellIPR(self, [connection])

    def set_rhs_flux(self, t=None):
        return np.zeros(self.reservoir.mesh.n_blocks * self.physics.n_vars)

    def apply_control(self, phase):
        """Control the wellhead with the target of --ctrl and the stream of phase."""
        w, comp = self.reservoir.wells[0], STREAM[phase]
        if args.ctrl == "bhp":
            kw = dict(control_type=well_control_iface.BHP, target=args.whp)
        elif args.ctrl == "totrate":
            kw = dict(
                control_type=well_control_iface.MASS_RATE, target=args.rate_kgs * 86400
            )
        else:
            kw = dict(control_type=well_control_iface.MASS_RATE, phase_name=phase)
            kw["target"] = args.rate_kgs * 86400
        self.physics.set_well_controls(
            wctrl=w.control, is_inj=True, inj_composition=comp, **kw
        )

    def set_well_controls(self):
        self.apply_control(args.seq.split(",")[0])


os.makedirs(args.output, exist_ok=True)
redirect_darts_output(os.path.join(args.output, "run.log"))
m = SwitchModel()
m.init()
m.set_output(output_folder=os.path.abspath(args.output))
for k, phase in enumerate(args.seq.split(",")):
    if k > 0:
        m.apply_control(phase)
    for _ in range(round(args.period_min / args.report_min)):
        m.run(args.report_min / 1440, verbose=0)
m.print_stat()
