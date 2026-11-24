from pathlib import Path

import numpy as np
from darts.engines import ms_well, value_vector, well_control_iface

from darts.linear_solvers import SuperLUSolverSpec
from darts.models.dfm_pipe_model import DFMPipeModel
from darts.nonlinear_solvers import ChopSpec, NewtonSolver
from darts.physics.base.physics import PhysicsBase
from darts.physics.base.property_container import PropertyContainer
from darts.physics.iapws_physics import IAPWSPhysics
from darts.physics.properties.basic import ConstFunc, PhaseRelPerm
from darts.physics.properties.eos_properties import EoSDensity, EoSEnthalpy
from darts.physics.properties.viscosity import MaoDuan2009
from darts.pipes.add_lateral_heat_exchange import add_numerical_well_lateral_heat_transfer
from darts.pipes.define_pipe_geometry import PETREL_PipeGeometry
from darts.pipes.interfacial_tension import IFT_multicomponent_MCM
from darts.pipes.pipe import Pipe
from darts.pipes.set_initial_conditions import LinearAmbientTemperature
from darts.reservoirs.trajectory_radial_reservoir import TrajectoryRadialReservoir

from completion import build_completion_grid


class Model(DFMPipeModel):
    """
    Non-isothermal water flow through a standalone U-shaped DFM well.

    A C++ mass-rate control injects liquid water into the first segment. The
    final segment has a very large volume and therefore approximates a
    constant-pressure production wellhead over the simulated period. There are
    no reservoir perforations. Numerical lateral heat exchange couples every
    well segment except the controlled inlet to a trajectory-following radial
    completion and formation grid. Water flows inside the casing, surrounded
    by the casing wall, cement, and formation.
    """

    def __init__(self):
        super().__init__()

        self.verbose = True

        self.timer.node["initialization"].start()

        self.well_name = "U1"
        self.well_ID = 0.177413  # Casing inner diameter [m].
        self.injection_mass_rate = 30.0 * 24 * 60 * 60  # kg/day
        self.injection_temperature = 283.15  # K
        self.rate_ramp_period = 30.0 / (24 * 60 * 60)  # day
        self.producer_boundary_volume = 1e20  # m3
        self.external_boundary_volume = 1e20  # m3 per outer radial cell
        trajectory_path = Path(__file__).with_name("u_shaped_trajectory.txt")
        self.well_geometry = PETREL_PipeGeometry(self.well_name, str(trajectory_path), num_segments=60,
                                                 pipe_ID=self.well_ID, wall_roughness=2.5e-5,
                                                 verbose=self.verbose)
        # Increase segment volume without changing the length used by the momentum
        # equation. This makes the last segment an approximate fixed-pressure receiving boundary.
        self.well_geometry.segment_volumes[-1] = self.producer_boundary_volume
        self.set_reservoir()
        self.reservoir.grav_acceleration_for_spe = 9.80665
        self.zero = 1.0e-10
        self.set_physics()

        # A finite initial step gives the DFM rate control sufficient pressure-to-velocity sensitivity.
        self.ts_control.dt_first = 1 / (24 * 60 * 60)
        self.ts_control.dt_min = 1.0e-15
        self.ts_control.dt_mult = 2.0
        self.ts_control.dt_max = 10.0 / (24 * 60 * 60)
        self.ts_control.runtime = 600 / (24 * 60 * 60)  # Default runtime for the model regression test.

        self.timer.node["initialization"].stop()

    def set_solver(self):
        super().set_solver()
        self.nonlinear_solver = NewtonSolver(tolerance=1.0e-2, max_iterations=20,
                                             chop=ChopSpec(mode="local"), coupled_well_res_norm_method=2)
        self.linear_solver.spec = SuperLUSolverSpec(tolerance=1.0e-4, max_iterations=20)

    def set_reservoir(self):
        self.completion = build_completion_grid(
            num_segments=self.well_geometry.num_segments, pipe_inner_radius=self.well_geometry.pipe_IR,
            outer_radius=50.0, num_radial_cells=80,
        )
        self.reservoir = TrajectoryRadialReservoir(
            self.timer, xyz_nodes=self.well_geometry.xyz_nodes, dr=self.completion.radial_cell_sizes,
            poro=self.completion.porosity, permr=self.completion.radial_permeability,
            permz=self.completion.axial_permeability, R0=self.well_geometry.pipe_IR,
            rcond=self.completion.thermal_conductivity, hcap=self.completion.heat_capacity,
        )
        self.reservoir.boundary_volumes["yz_plus"] = self.external_boundary_volume

    def set_physics(self):
        from dartsflash.components import CompData
        from dartsflash.libflash import EoS
        from dartsflash.mixtures import DARTSFlash, IAPWS

        component_names = ["H2O"]
        phase_names = ["G", "L"]
        component_data = CompData(component_names, setprops=True)
        epsilon = self.zero / 10

        self.physics = IAPWSPhysics(phase_names, self.timer,
                                    state_spec=PhysicsBase.StateSpecification.PT,
                                    axes_step=[0.1, 2.0], axes_origin=[1.0, 273.15])

        property_container = PropertyContainer(phase_names, component_names, Mw=component_data.Mw,
                                               eps_z=epsilon, temperature=None, rock_comp=0)

        mixture = IAPWS(iapws_ideal=True, ice_phase=False)
        mixture.init_flash(flash_type=DARTSFlash.FlashType.PTFlash)
        self.physics.set_mixture(mixture)

        property_container.flash_ev = self.physics.get_flash_ev()
        property_container.density_ev = {
            "G": EoSDensity(eos=mixture.eos["IAPWS"], root_flag=EoS.RootFlag.MAX),
            "L": EoSDensity(eos=mixture.eos["IAPWS"], root_flag=EoS.RootFlag.MIN)
        }
        property_container.enthalpy_ev = {
            "G": EoSEnthalpy(eos=mixture.eos["IAPWS"], root_flag=EoS.RootFlag.MAX),
            "L": EoSEnthalpy(eos=mixture.eos["IAPWS"], root_flag=EoS.RootFlag.MIN)
        }
        property_container.viscosity_ev = {
            "G": ConstFunc(0.01),  # G does not exist under conditions of this simulation
            "L": MaoDuan2009(component_names)
        }
        property_container.conductivity_ev = {
            "G": ConstFunc(0.0),  # G does not exist under conditions of this simulation
            "L": ConstFunc(0.56 * 86.4)
        }
        property_container.rel_perm_ev = {
            "G": PhaseRelPerm("gas", swc=0.0, sgr=0.0, n=1.0),
            "L": PhaseRelPerm("oil", swc=0.0, sgr=0.0, n=1.0)
        }
        property_container.IFT_ev = IFT_multicomponent_MCM(component_names)
        self.physics.add_property_region(property_container)

        property_container.output_props = {"temperature": lambda: property_container.temperature}
        for phase_index, phase_name in enumerate(phase_names):
            property_container.output_props[f"s{phase_name}"] = lambda index=phase_index: property_container.sat[index]
            property_container.output_props[f"rho{phase_name}"] = lambda index=phase_index: property_container.dens[index]
            property_container.output_props[f"mu{phase_name}"] = lambda index=phase_index: property_container.mu[index]
            for component_index, component_name in enumerate(component_names):
                property_container.output_props[f"x{component_name}_in_{phase_name}_mass"] = (
                    lambda phase=phase_index, component=component_index: property_container.x_mass[phase, component]
                )

    def set_wells(self):
        geometry = self.well_geometry

        initial_conditions_dict = {
            "phases_names": ["L"],
            "phases_compositions": [[1.0]],
            "pipe_intervals": [[float(np.min(geometry.TVD_faces)), float(np.max(geometry.TVD_faces))]]
        }
        initial_conditions = LinearAmbientTemperature(self.well_name, geometry, self.physics,
                                                      pipe_head_pressure=10.0, pipe_head_temperature=298.15,
                                                      temp_grad=0.025, pipe_head_segment_index=0,
                                                      initial_conditions_dict=initial_conditions_dict,
                                                      verbose=self.verbose)
        # The completion grid exchanges heat with the well but has no hydraulic connection to it.
        # Its negligible permeability traps the pore water, whose pressure drops as it cools.
        # Use a 200-bar reference, independent of the well's 10-bar reference, to provide pressure
        # headroom for cooling at 1000 m depth and avoid unintended two-phase conditions in this
        # single-phase example. This does not impose a pressure on the flowing well.
        self.completion_initial_conditions = LinearAmbientTemperature(
            self.well_name, geometry, self.physics,
            pipe_head_pressure=200.0, pipe_head_temperature=298.15,
            temp_grad=0.025, pipe_head_segment_index=0,
            initial_conditions_dict=initial_conditions_dict,
        )

        pipe = Pipe(self.well_name, geometry, self.physics, self.reservoir, initial_conditions,
                    drift_flux_model="tang_2019", verbose=self.verbose)
        self.wells = {self.well_name: pipe}
        self.reservoir.add_well(self.well_name, ms_well.MS_Type.DFM, well_geometry=geometry)
        wall_cells = np.arange(0, self.reservoir.n, self.reservoir.nx, dtype=int)
        # The C++ control replaces segment 0 equations, so lateral heat exchange starts at segment 1.
        add_numerical_well_lateral_heat_transfer(
            self.well_name, geometry, self.reservoir, wall_cells,
            float(self.completion.radial_cell_sizes[0]), geometry_approximation="radial",
            well_segments_idx=np.arange(1, geometry.num_segments),
            verbose=self.verbose,
        )

    def set_initial_conditions(self):
        initial_conditions = self.completion_initial_conditions
        pressure = np.repeat(initial_conditions.p_init_segments, self.reservoir.nx)
        temperature = np.repeat(initial_conditions.temp_init_segments, self.reservoir.nx)
        self.physics.set_initial_conditions_from_array(
            mesh=self.reservoir.mesh, input_distribution={"pressure": pressure, "temperature": temperature})
        for well in self.reservoir.wells:
            well.init_state = value_vector(self.wells[well.name].initial_conditions.initial_conditions_vector)

    def set_well_controls(self):
        initial_target = self.injection_mass_rate * self.ts_control.dt_first / self.rate_ramp_period
        self._set_injection_rate(initial_target)

    def _set_injection_rate(self, target):
        well = self.reservoir.get_well(self.well_name)
        self.physics.set_well_controls(
            wctrl=well.control, control_type=well_control_iface.MASS_RATE,
            is_inj=True, target=target, phase_name="L",
            inj_composition=[], inj_temp=self.injection_temperature,
        )

    def run_timestep(self, dt, t, verbose=None):
        ramp_fraction = min((t + dt) / self.rate_ramp_period, 1.0)
        self._set_injection_rate(self.injection_mass_rate * ramp_fraction)
        return super().run_timestep(dt, t, verbose)
