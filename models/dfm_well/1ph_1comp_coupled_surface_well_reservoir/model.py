"""
Thermal water injection/production through surface lines, pumps and an aquifer.
"""

import numpy as np
from coupled_reservoir import CoupledReservoir
from surrounding_grids import surface_pipe_surrounding_grid, well_surrounding_grid
from scipy.integrate import solve_ivp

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
from darts.physics.properties.interfacial_tension import IFT_multicomponent_MCM
from darts.pipes.add_lateral_heat_exchange import add_numerical_well_lateral_heat_transfer
from darts.pipes.define_pipe_geometry import PipeGeometry
from darts.pipes.equipment import EquipmentCurve, IncompressibleLiquidPump
from darts.pipes.network import DFMPipeNetwork
from darts.pipes.pipe import Pipe
from darts.reservoirs.struct_reservoir import StructReservoir
from darts.reservoirs.trajectory_radial_reservoir import TrajectoryRadialReservoir

SECONDS_PER_DAY = 86400.0


class Model(DFMPipeModel):
    """
    Aquifer doublet with a 30 kg/s injector and pressure-controlled outlet.
    """

    def __init__(self):
        super().__init__()
        self.injection_mass_rate = 30.0 * SECONDS_PER_DAY
        self.injection_temperature = 283.15
        self.surface_booster_enabled = False
        self.outlet_pressure = 5.0
        self.pipe_diameter = 0.177413
        self.roughness = 2.5e-5
        self.surface_temperature = 298.15
        self.geothermal_gradient = 0.025
        self.surrounding_pressure_reference = 400.0
        self.radial_cells = 80
        self._define_geometry()
        self.set_reservoir()
        self.set_physics()
        self.ts_control.dt_first = 1.0 / SECONDS_PER_DAY
        self.ts_control.dt_min = 1e-15
        self.ts_control.dt_mult = 2.0
        self.ts_control.dt_max = 2.0 / SECONDS_PER_DAY
        self.ts_control.runtime = 120.0 / SECONDS_PER_DAY

    def _geometry(self, name, count, length, start, end):
        vector = np.asarray(end) - np.asarray(start)
        angle = float(np.degrees(np.arccos(vector[2] / np.linalg.norm(vector))))
        geometry = PipeGeometry(name, [length / count] * count, self.pipe_diameter, angle, self.roughness)
        geometry.xyz_nodes = np.linspace(start, end, count + 1)
        geometry.TVD_faces = geometry.xyz_nodes[:, 2].copy()
        geometry.TVD_segments = 0.5 * (geometry.TVD_faces[:-1] + geometry.TVD_faces[1:])
        geometry.TVD_interfaces = geometry.TVD_faces[1:-1]
        geometry.TVD_seg_interfaces[0::2] = geometry.TVD_segments
        geometry.TVD_seg_interfaces[1::2] = geometry.TVD_interfaces
        return geometry

    def _define_geometry(self):
        x_inj, x_prod, y = 1025.0, 2025.0, 1025.0
        self.geometries = {
            'INLET': self._geometry('INLET', 10, 1000.0, [x_inj - 1000.0, y, 0.0], [x_inj, y, 0.0]),
            'INJECTOR': self._geometry('INJECTOR', 41, 2050.0, [x_inj, y, -25.0], [x_inj, y, 2025.0]),
            'PRODUCER': self._geometry('PRODUCER', 41, 2050.0, [x_prod, y, 2025.0], [x_prod, y, -25.0]),
            'OUTLET': self._geometry('OUTLET', 10, 1000.0, [x_prod + 1000.0, y, 0.0], [x_prod, y, 0.0]),
        }
        # Open-hole aquifer intervals have no duplicate radial formation volume.
        self.thermal_segments = {name: np.arange(g.num_segments) for name, g in self.geometries.items()}
        self.thermal_segments['INJECTOR'] = np.arange(40)
        self.thermal_segments['PRODUCER'] = np.arange(1, 41)

    def set_physics(self):
        from dartsflash.components import CompData
        from dartsflash.libflash import EoS
        from dartsflash.mixtures import IAPWS, DARTSFlash

        components, phases = ['H2O'], ['G', 'L']
        data = CompData(components, setprops=True)
        physics = IAPWSPhysics(phases, self.timer, state_spec=PhysicsBase.StateSpecification.PT, axes_step=[0.1, 2.0],
            axes_origin=[1.0, 273.15])
        pc = PropertyContainer(phases, components, Mw=data.Mw, eps_z=1e-11, temperature=None, rock_comp=0)
        mixture = IAPWS(iapws_ideal=True, ice_phase=False)
        mixture.init_flash(flash_type=DARTSFlash.FlashType.PTFlash)
        physics.set_mixture(mixture)
        pc.flash_ev = physics.get_flash_ev()
        pc.density_ev = {phase: EoSDensity(eos=mixture.eos['IAPWS'], root_flag=root)
            for phase, root in zip(phases, [EoS.MAX, EoS.MIN], strict=True)}
        pc.enthalpy_ev = {phase: EoSEnthalpy(eos=mixture.eos['IAPWS'], root_flag=root)
            for phase, root in zip(phases, [EoS.MAX, EoS.MIN], strict=True)}
        pc.viscosity_ev = {'G': ConstFunc(0.01), 'L': MaoDuan2009(components)}
        pc.conductivity_ev = {'G': ConstFunc(0.0), 'L': ConstFunc(0.56 * 86.4)}
        pc.rel_perm_ev = {'G': PhaseRelPerm('gas', swc=0.0, sgr=0.0, n=1.0), 'L': PhaseRelPerm('oil', swc=0.0, sgr=0.0, n=1.0)}
        pc.IFT_ev = IFT_multicomponent_MCM(components)
        physics.add_property_region(pc)
        pc.output_props = {'temperature': lambda: pc.temperature}
        for j, phase in enumerate(phases):
            pc.output_props['s' + phase] = lambda j=j: pc.sat[j]
            pc.output_props['rho' + phase] = lambda j=j: pc.dens[j]
            pc.output_props['mu' + phase] = lambda j=j: pc.mu[j]
            pc.output_props[f'xH2O_in_{phase}_mass'] = lambda j=j: pc.x_mass[j, 0]
        self.physics = physics

    def set_reservoir(self):
        aquifer = StructReservoir(self.timer, nx=61, ny=41, nz=1, dx=50.0, dy=50.0, dz=50.0, start_z=1975.0, permx=100.0, permy=100.0,
            permz=100.0, poro=0.21, rcond=3.0 * 86.4, hcap=5250.0)
        # Enlarge lateral boundary cells to a pore volume of 1e20 m3 each.
        for boundary in ('yz_minus', 'yz_plus', 'xz_minus', 'xz_plus'):
            aquifer.boundary_volumes[boundary] = 1e20 / 0.21
        envelopes = {}
        self.surrounding_grids = {}
        for name, geometry in self.geometries.items():
            selected = self.thermal_segments[name]
            builder = surface_pipe_surrounding_grid if name in ('INLET', 'OUTLET') else well_surrounding_grid
            grid = builder(num_segments=len(selected), pipe_inner_radius=geometry.pipe_IR, outer_radius=50.0,
                num_radial_cells=self.radial_cells)
            self.surrounding_grids[name] = grid
            nodes = geometry.xyz_nodes[selected[0] : selected[-1] + 2]
            envelope = TrajectoryRadialReservoir(self.timer, xyz_nodes=nodes, dr=grid.radial_cell_sizes, poro=grid.porosity,
                permr=grid.radial_permeability, permz=grid.axial_permeability, R0=geometry.pipe_IR,
                rcond=grid.thermal_conductivity, hcap=grid.heat_capacity)
            envelope.boundary_volumes['yz_plus'] = 1e20
            envelopes[name] = envelope
        self.reservoir = CoupledReservoir(self.timer, aquifer, envelopes)

    def set_solver(self):
        super().set_solver()
        self.nonlinear_solver = NewtonSolver(tolerance=1e-3, max_iterations=20, chop=ChopSpec(mode='local'), coupled_well_res_norm_method=2)
        self.linear_solver.spec = SuperLUSolverSpec(tolerance=1e-4, max_iterations=20)

    def run_timestep(self, dt, t, verbose=None):
        """Scale the raw residual tolerance with attempted step duration after day 30."""
        self.nonlinear_solver.spec.tolerance = max(1e-3, 1e-2 * dt) if t >= 30.0 else 1e-3
        return super().run_timestep(dt, t, verbose)

    def set_wells(self):
        for name, geometry in self.geometries.items():
            self.wells[name] = Pipe(name, geometry, self.physics, self.reservoir, None, prop_eval_method='OBL',
                drift_flux_model='tang_2019')
            self.reservoir.add_well(name, ms_well.MS_Type.DFM, well_geometry=geometry)
            selected = self.thermal_segments[name]
            wall_cells = np.full(geometry.num_segments, self.reservoir.slices[name].start, dtype=int)
            wall_cells[selected] += np.arange(len(selected)) * self.radial_cells
            if name in ('INLET', 'OUTLET'):
                selected = selected[selected != 0]
            add_numerical_well_lateral_heat_transfer(name, geometry, self.reservoir, wall_cells,
                float(self.surrounding_grids[name].radial_cell_sizes[0]), geometry_approximation='radial', well_segments_idx=selected)
        network = DFMPipeNetwork(self)
        network.connect('INJECTION_WELLHEAD', ('INLET', -1), ('INJECTOR', 0), 50.0, self.pipe_diameter, wall_roughness=self.roughness,
            prop_eval_method='OBL')
        network.connect('PRODUCTION_WELLHEAD', ('PRODUCER', -1), ('OUTLET', -1), 50.0, self.pipe_diameter, wall_roughness=self.roughness,
            prop_eval_method='OBL')
        self.reservoir.add_perforation('INJECTOR', (21, 21, 1), well_seg_idx=41, well_diameter=self.pipe_diameter,
            with_peaceman_for_dfm_well=True, well_indexD=0.0)
        self.reservoir.add_perforation('PRODUCER', (41, 21, 1), well_seg_idx=1, well_diameter=self.pipe_diameter,
            with_peaceman_for_dfm_well=True, well_indexD=0.0)
        self.pump_interfaces = {'INLET': self.geometries['INLET'].num_interfaces - 1, 'PRODUCER': 9}
        for name, heads in [('INLET', [250.0, 200.0, 80.0, 0.0]), ('PRODUCER', [450.0, 350.0, 140.0, 0.0])]:
            if name == 'INLET' and not self.surface_booster_enabled:
                continue
            pump = IncompressibleLiquidPump(EquipmentCurve([0.0, 0.03, 0.08, 0.15], heads),
                EquipmentCurve([0.0, 0.03, 0.08, 0.15], [0.55, 0.80, 0.72, 0.50]), 3000.0, 9.80665)
            self.wells[name].add_pump(self.pump_interfaces[name], pump, 3000.0)

    def _hydrostatic(self, reference):
        density = self.physics.property_containers[0].density_ev['L']

        def derivative(depth, pressure):
            temperature = self.surface_temperature + self.geothermal_gradient * depth
            return [density.evaluate(float(pressure[0]), temperature, [1.0]) * 9.80665 / 1e5]

        solution = solve_ivp(derivative, [0.0, 2000.0], [reference], dense_output=True, rtol=1e-8, atol=1e-8, max_step=100.0)
        if not solution.success:
            raise RuntimeError(solution.message)
        return solution.sol

    def set_initial_conditions(self):
        fluid_pressure = self._hydrostatic(10.0)
        surrounding_pressure = self._hydrostatic(self.surrounding_pressure_reference)
        depth = np.asarray(self.reservoir.mesh.depth)[: self.reservoir.mesh.n_res_blocks]
        pressure = surrounding_pressure(depth)[0]
        pressure[self.reservoir.slices['aquifer']] = fluid_pressure(depth[self.reservoir.slices['aquifer']])[0]
        temperature = self.surface_temperature + self.geothermal_gradient * depth
        self.physics.set_initial_conditions_from_array(mesh=self.reservoir.mesh,
            input_distribution={'pressure': pressure, 'temperature': temperature})
        for well in self.reservoir.wells:
            z = self.geometries[well.name].TVD_segments
            well.init_state = value_vector(np.column_stack([fluid_pressure(z)[0], self.surface_temperature + self.geothermal_gradient * z]).ravel())

    def set_well_controls(self):
        self.physics.set_well_controls(wctrl=self.reservoir.get_well('INLET').control, control_type=well_control_iface.MASS_RATE,
            is_inj=True, target=self.injection_mass_rate, phase_name='L', inj_composition=[], inj_temp=self.injection_temperature)
        self.physics.set_well_controls(wctrl=self.reservoir.get_well('OUTLET').control, control_type=well_control_iface.BHP, is_inj=False,
            target=self.outlet_pressure, inj_composition=[])
