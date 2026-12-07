import warnings

import numpy as np
from darts.engines import value_vector, well_control_iface

from darts.linear_solvers import SuperLUSolverSpec
from darts.models.dfm_pipe_model import DFMPipeModel
from darts.nonlinear_solvers import ChopSpec, NewtonSolver
from darts.physics.base.physics import PhysicsBase
from darts.physics.base.property_container import PropertyContainer
from darts.physics.iapws_physics import IAPWSPhysics
from darts.physics.properties.basic import ConstFunc, PhaseRelPerm
from darts.physics.properties.eos_properties import EoSDensity, EoSEnthalpy
from darts.physics.properties.viscosity import MaoDuan2009
from darts.pipes.interfacial_tension import IFT_multicomponent_MCM
from darts.pipes.pipe import Pipe
from darts.pipes.set_initial_conditions import LinearAmbientTemperature
from darts.reservoirs.trajectory_radial_reservoir import TrajectoryRadialReservoir
from darts.wells import Trajectory, build_well_geometry, write_well

from completion import build_completion_grid


def u_shaped_trajectory(num_segments: int):
    """
    Build the trajectory of the U-shaped well and split it into equal segments.

    The well drops 850 m vertically, turns horizontal on a quarter circle of 150 m
    radius, runs 200 m along +x, turns up on a second quarter circle and rises 850 m
    back to the surface. The trajectory follows the survey by minimum curvature, with
    the segment faces and midpoints as extra stations, so they lie exactly on the arcs.

    :param num_segments: Number of segments, all of equal length along the well.
    :return: The trajectory, the measured depths of the segment faces and those of the
        segment midpoints [m].
    """
    arc = 75.0 * np.pi  # length of a quarter circle of radius 150 m
    md = np.array([0.0, 850.0, 850.0 + arc, 1050.0 + arc, 1050.0 + 2 * arc, 1900.0 + 2 * arc])
    inclination, azimuth = [0.0, 0.0, 90.0, 90.0, 180.0, 180.0], np.full(md.size, 90.0)
    faces = np.linspace(0.0, md[-1], num_segments + 1)
    nodes = 0.5 * (faces[:-1] + faces[1:])
    trajectory = Trajectory.from_survey(
        md, inclination, azimuth, (0.0, 0.0, 0.0), extra_md=np.r_[faces, nodes]
    )
    return trajectory, faces, nodes


class Model(DFMPipeModel):
    """
    Non-isothermal water flow through a standalone U-shaped DFM well.

    A C++ mass-rate control injects liquid water into the first segment. The
    final segment has a very large volume and therefore approximates a
    constant-pressure production wellhead over the simulated period. There are
    no reservoir perforations. Every well segment except the controlled inlet
    exchanges heat, but no fluid, with a radial grid of the completion and
    formation that follows the trajectory. Water flows inside the casing,
    surrounded by the casing wall, cement, and formation.

    :param num_segments: Number of well segments, all of equal length along the well.
    """

    def __init__(self, num_segments: int = 60):
        super().__init__()

        self.verbose = True

        self.timer.node["initialization"].start()

        self.well_name = "U1"
        self.well_ID = 0.177413  # Casing inner diameter [m].
        self.wall_roughness = 2.5e-5  # m
        self.injection_mass_rate = 30.0 * 24 * 60 * 60  # kg/day
        self.injection_temperature = 283.15  # K
        self.rate_ramp_period = 30.0 / (24 * 60 * 60)  # day
        self.producer_boundary_volume = 1e20  # m3
        self.external_boundary_volume = 1e20  # m3 per outer radial cell
        self.trajectory, self.md_faces, self.md_nodes = u_shaped_trajectory(num_segments)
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
        # Each radial column spans one well segment. Its cells use the segment's
        # measured length and node depth.
        self.completion = build_completion_grid(
            num_segments=self.md_nodes.size, pipe_inner_radius=self.well_ID / 2,
            outer_radius=50.0, num_radial_cells=80,
        )
        self.reservoir = TrajectoryRadialReservoir(
            self.timer, xyz_nodes=self.trajectory.position(self.md_faces), dr=self.completion.radial_cell_sizes,
            poro=self.completion.porosity, permr=self.completion.radial_permeability,
            permz=self.completion.axial_permeability, R0=self.well_ID / 2,
            rcond=self.completion.thermal_conductivity, hcap=self.completion.heat_capacity,
            axial_lengths=np.diff(self.md_faces), depths=self.trajectory.position(self.md_nodes)[:, 2],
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
        # Each segment exchanges heat with the innermost casing cell of its radial
        # column. The grid models the thermal resistance of the casing and cement.
        # The C++ control replaces segment 0's equations, so it has no heat link.
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", ".*heat links of segment 0")
            well = build_well_geometry(
                self.reservoir, self.well_name, self.trajectory, completions=[], model="dfm", thermal=True,
                diameter=self.well_ID, thermal_resistance=0.0, tubing_id=self.well_ID,
                roughness=self.wall_roughness,
            )
        geometry = self.well_geometry = well.pipe_geometry
        # Increase segment volume without changing the length used by the momentum
        # equation. This makes the last segment an approximate fixed-pressure receiving boundary.
        geometry.segment_volumes[-1] = self.producer_boundary_volume
        write_well(self.reservoir, well)

        initial_conditions_dict = {
            "phases_names": ["L"],
            "phases_compositions": [[1.0]],
            "pipe_intervals": [[float(np.min(geometry.TVD_faces)), float(np.max(geometry.TVD_faces))]]
        }
        ambient = dict(
            pipe_head_temperature=298.15,
            temp_grad=0.025,
            pipe_head_position=0,  # index starts from zero
            pipe_head_position_type="segment_idx",
            initial_conditions_dict=initial_conditions_dict,
        )
        initial_conditions = LinearAmbientTemperature(
            self.well_name, geometry, self.physics, pipe_head_pressure=10.0, verbose=self.verbose, **ambient,
        )
        # The completion grid exchanges heat with the well but has no hydraulic connection to it.
        # Its negligible permeability traps the pore water, whose pressure drops as it cools.
        # Use a 200-bar reference, independent of the well's 10-bar reference, to provide pressure
        # headroom for cooling at 1000 m depth and avoid unintended two-phase conditions in this
        # single-phase example. This does not impose a pressure on the flowing well.
        self.completion_initial_conditions = LinearAmbientTemperature(
            self.well_name, geometry, self.physics, pipe_head_pressure=200.0, **ambient,
        )

        pipe = Pipe(self.well_name, geometry, self.physics, self.reservoir, initial_conditions,
                    drift_flux_model="tang_2019", verbose=self.verbose)
        self.wells = {self.well_name: pipe}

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
        self.set_well_control(self.well_name, rate=target, rate_type=well_control_iface.MASS_RATE, phase_name="L",
                              is_inj=True, inj_composition=[], inj_temp=self.injection_temperature)

    def run_timestep(self, dt, t, verbose=None):
        ramp_fraction = min((t + dt) / self.rate_ramp_period, 1.0)
        self._set_injection_rate(self.injection_mass_rate * ramp_fraction)
        return super().run_timestep(dt, t, verbose)
