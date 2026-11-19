from pathlib import Path

import numpy as np
from darts.engines import ms_well, value_vector, well_control_iface
from darts.linear_solvers import SuperLUSolverSpec
from darts.models.dfm_pipe_model import DFMPipeModel
from darts.nonlinear_solvers import ChopSpec, NewtonSolver
from darts.physics.base.physics import PhysicsBase
from darts.physics.base.property_container import PropertyContainer
from darts.physics.eos_physics import EoSPhysics
from darts.physics.properties.basic import ConstFunc, PhaseRelPerm
from darts.physics.properties.eos_properties import EoSDensity
from darts.physics.properties.viscosity import Fenghour1998
from darts.pipes.compressor_map import read_compressor_maps
from darts.pipes.compressor_properties import CompressorInletProperties
from darts.pipes.define_pipe_geometry import PipeGeometry
from darts.pipes.network import DFMPipeNetwork
from darts.pipes.pipe import Pipe
from darts.reservoirs.struct_reservoir import StructReservoir


class Model(DFMPipeModel):
    """
    Two hundred 10-m physical cells between pressure/temperature boundary nodes.
    """

    def __init__(self):
        super().__init__()
        self.diameter, self.roughness, self.speed = 0.1016, 2.5e-5, 10000.
        self.cell_length = 10.
        self.cell_centers = np.arange(5., 2000., self.cell_length)
        self.compressor_interface = 100
        self.positions = {'PIPE': np.r_[0., self.cell_centers[:-1]], 'OUTLET': np.array([2000., self.cell_centers[-1]])}
        self.history = []
        self.set_reservoir()
        self.set_physics()
        self.ts_control.dt_first = 0.001 / 86400
        self.ts_control.dt_min = 1e-12
        self.ts_control.dt_mult = 2.
        self.ts_control.dt_max = 0.05 / 86400
        self.ts_control.runtime = 10. / 86400

    def set_reservoir(self):
        self.reservoir = StructReservoir(self.timer, nx=2, ny=1, nz=1, dx=1., dy=1., dz=1., permx=1., permy=1., permz=1., poro=0.2, rcond=0., hcap=1000., depth=0.)
        self.reservoir.grav_acceleration_for_spe = 9.80665

    def set_physics(self):
        from dartsflash.components import CompData
        from dartsflash.libflash import EoS, SpanWagner
        from dartsflash.mixtures import DARTSFlash, Mixture

        self.equation_of_state = 'PR'
        phases, components = ['G', 'L'], ['CO2']
        data = CompData(['CO2'], setprops=True)
        mixture = Mixture(data)
        if self.equation_of_state == 'SW':
            mixture.set_vl_eos(vl_eos_name='SW', vl_eos=SpanWagner(data, True), root_order=[EoS.MAX, EoS.MIN])
        else:
            mixture.set_vl_eos(vl_eos_name='PR', root_order=[EoS.MAX, EoS.MIN])
        physics = EoSPhysics(components, phases, self.timer, state_spec=PhysicsBase.StateSpecification.PH, axes_step=[0.01, 0.02], axes_origin=[1., 150.], epsilon_z=1e-11)
        flash_bounds = {'t_min': 250., 't_max': 700.} if self.equation_of_state == 'SW' else {}
        mixture.init_pxflash(flash_type=DARTSFlash.FlashType.PHFlash, pxflash_ftol=1e-12, pxflash_ttol=1e-11, **flash_bounds)
        physics.set_mixture(mixture)
        pc = PropertyContainer(phases, components, Mw=data.Mw, temperature=None, rock_comp=0, eps_z=1e-11)
        pc.flash_ev = physics.get_flash_ev()
        pc.density_ev = {phase: EoSDensity(eos=mixture.eos[self.equation_of_state], root_flag=root) for phase, root in zip(phases, [EoS.MAX, EoS.MIN], strict=True)}
        pc.enthalpy_ev = {phase: physics.get_enthalpy_ev_from_flash(phase_idx=j) for j, phase in enumerate(phases)}
        pc.viscosity_ev = {phase: Fenghour1998() for phase in phases}
        pc.conductivity_ev = {phase: ConstFunc(0.) for phase in phases}
        pc.rel_perm_ev = {'G': PhaseRelPerm('gas', n=1.), 'L': PhaseRelPerm('oil', n=1.)}
        pc.IFT_ev = None
        pc.output_props = {'temperature': lambda: pc.temperature}
        # Native pipe-property interpolation requires phase fractions, densities and viscosities.
        for j, phase in enumerate(phases):
            pc.output_props['s' + phase] = lambda j=j: pc.sat[j]
            pc.output_props['rho' + phase] = lambda j=j: pc.dens[j]
            pc.output_props['mu' + phase] = lambda j=j: pc.mu[j]
            pc.output_props[f'xCO2_in_{phase}_mass'] = lambda j=j: pc.x_mass[j, 0]
        physics.add_property_region(pc)
        self.physics = physics

    def set_solver(self):
        super().set_solver()
        self.nonlinear_solver = NewtonSolver(tolerance=1e-7, max_iterations=20, chop=ChopSpec(mode='local'), coupled_well_res_norm_method=2)
        self.linear_solver.spec = SuperLUSolverSpec(tolerance=1e-10, max_iterations=20)

    def set_wells(self):
        for name, positions in self.positions.items():
            geometry = PipeGeometry(name, [self.cell_length] * len(positions), self.diameter, 90., self.roughness)
            # Boundary nodes lie on the end faces; physical storage remains 10 m per cell.
            geometry.z = np.abs(positions - positions[0])
            geometry.z_m, geometry.z_p = geometry.z[:-1], geometry.z[1:]
            distances = np.diff(geometry.z)
            geometry.D = np.r_[distances[0], distances, distances[-1]]
            geometry.TVD_segments[:] = 0.
            geometry.TVD_interfaces[:] = 0.
            geometry.TVD_faces[:] = 0.
            geometry.TVD_seg_interfaces[:] = 0.
            geometry.xyz_nodes[:, 2] = 0.
            self.wells[name] = Pipe(name, geometry, self.physics, self.reservoir, None, prop_eval_method='OBL', drift_flux_model='tang_2019', friction_model='colebrook_white', eps_p=1e-5, eps_temp=1e-4, enable_profile_parameter=False, enable_drift_velocity=False)
            self.reservoir.add_well(name, ms_well.MS_Type.DFM, well_geometry=geometry)
        network = DFMPipeNetwork(self)
        network.connect('OUTLET_CONTINUATION', ('PIPE', -1), ('OUTLET', -1), self.cell_length, self.diameter, wall_roughness=self.roughness, prop_eval_method='OBL', friction_model='colebrook_white', enable_profile_parameter=False, enable_drift_velocity=False)
        path = Path(__file__).resolve().parent / 'Compressor.cmp'
        self.compressor = read_compressor_maps(path)['CMPR-1']
        self.inlet_properties = CompressorInletProperties(self.physics.property_containers[0])
        # Physical cells 100 and 101 have centres at 995 and 1005 m.
        self.wells['PIPE'].add_compressor(self.compressor_interface, self.compressor, self.speed, self.inlet_properties, security_factor=1.2)

    def set_initial_conditions(self):
        self.physics.set_initial_conditions_from_array(self.reservoir.mesh, {'pressure': 10., 'temperature': 298.15})
        thermal = value_vector([0.])
        self.physics.thermal_var_operator.evaluate(value_vector([10., 298.15]), thermal)
        self.boundary_enthalpies = {}
        for well in self.reservoir.wells:
            well.init_state = value_vector(np.tile([10., thermal[0]], len(self.positions[well.name])))
            self.boundary_enthalpies[well.name] = thermal[0]

    def set_well_controls(self):
        self.physics.set_well_controls(self.reservoir.get_well('PIPE').control, well_control_iface.BHP, is_inj=False, target=10.)
        self.physics.set_well_controls(self.reservoir.get_well('OUTLET').control, well_control_iface.BHP, is_inj=False, target=10.)

    def apply_rhs_flux(self, dt, t):
        super().apply_rhs_flux(dt, t)
        engine = self.physics.engine
        state, rhs = np.asarray(engine.X).reshape(-1, 2), np.asarray(engine.RHS).reshape(-1, 2)
        rows, cols = np.asarray(engine.jac_rows), np.asarray(engine.jac_cols)
        jac = np.asarray(engine.jac_vals).reshape(-1, 2, 2)
        for well in self.reservoir.wells:
            if self.wells[well.name].native.diagnostic('vG')[0] <= 0:
                continue
            # A pressure boundary supplies 25 C gas on inflow and extrapolates enthalpy on outflow.
            block = well.well_head_idx
            rhs[block, 1] = state[block, 1] - self.boundary_enthalpies[well.name]
            jac[rows[block]:rows[block + 1], 1, :] = 0.
            diagonal = rows[block] + np.flatnonzero(cols[rows[block]:rows[block + 1]] == block)[0]
            jac[diagonal, 1, 1] = 1.

    def physical_state(self):
        state = np.asarray(self.physics.engine.X).reshape(-1, 2)
        pipe, outlet = self.reservoir.get_well('PIPE'), self.reservoir.get_well('OUTLET')
        return np.vstack([state[pipe.well_head_idx + 1:pipe.well_head_idx + pipe.num_segments], state[outlet.well_head_idx + 1]])

    def evaluate_temperatures(self, states):
        pc = self.physics.property_containers[0]
        result = []
        for state in states:
            pc.evaluate(state)
            result.append(pc.temperature)
        return np.asarray(result)

    def snapshot(self):
        state = self.physical_state()
        pipe_well, outlet_well = self.reservoir.get_well('PIPE'), self.reservoir.get_well('OUTLET')
        blocks = np.r_[np.arange(pipe_well.well_head_idx + 1, pipe_well.well_head_idx + pipe_well.num_segments), outlet_well.well_head_idx + 1]
        temperature = np.asarray(self.physics.engine.op_vals_arr).reshape(-1, self.physics.n_ops)[blocks, self.physics.well_operators.TEMP_OP]
        pipe = self.wells['PIPE'].native
        link = self.pipe_network.connections[0].pipe.native
        area, index = self.wells['PIPE'].geometry.pipe_internal_A, self.compressor_interface
        inlet_density = pipe.diagnostic('properties').reshape(-1, pipe_well.num_segments)[2, index]
        volume_rate = float(pipe.diagnostic('vG')[index] * area)
        return {'time_s': float(self.physics.engine.t * 86400), 'inlet_rate_m3_s': float(pipe.diagnostic('vG')[0] * area),
            'outlet_rate_m3_s': float(link.diagnostic('vG')[0] * area), 'compressor_mass_rate_kg_s': inlet_density * volume_rate,
            'compressor_power_W': float(pipe.diagnostic('equipment_power')[index]),
            'compressor_pressure_ratio': float(pipe.diagnostic('compressor_pressure_ratios')[index]),
            'compressor_surge_rate_m3_s': float(pipe.diagnostic('compressor_surge_volume_rates')[index]), 'compressor_speed_rpm': self.speed,
            'adjacent_cell_pressure_ratio': float(state[index, 0] / state[index - 1, 0]),
            'inlet_pressure_bar': float(state[0, 0]), 'outlet_pressure_bar': float(state[-1, 0]),
            'inlet_temperature_C': float(temperature[0] - 273.15), 'outlet_temperature_C': float(temperature[-1] - 273.15)}

    def after_converged_timestep(self):
        super().after_converged_timestep()
        self.history.append(self.snapshot())
