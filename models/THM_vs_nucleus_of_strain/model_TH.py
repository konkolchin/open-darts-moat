import os
import numpy as np
from darts.models.darts_model import DartsModel
from darts.physics.base.physics import PhysicsBase
from darts.physics.base.property_container import PropertyContainer
from darts.physics.properties.basic import ConstFunc, RockCompactionEvaluator
from darts.physics.properties.density import DensityBasic
from darts.physics.properties.enthalpy import EnthalpyBasic
from darts.physics.properties.flash import SinglePhase
from darts.engines import well_control_iface
from darts.tools.logging import fmt

from model import (select_well_perforations, set_case_well_controls, set_case_fluid_properties,
                   initial_state_depth_table, solver_tolerances)
from reservoir_TH import UnstructReservoirTH

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


class ModelTH(DartsModel):
    """
    Flow + heat (TH) twin of the THM model (model.Model): the same case data, fluid properties, initial
    state, wells and well controls, without the mechanics. With the mechanics -> flow coupling switched
    off in the THM run (idata.other.decouple_geomech) both models solve the same mass and energy
    balances; see UnstructReservoirTH for how the THM rock data is mapped onto the TPFA reservoir.
    """
    def __init__(self, model_folder, idata, mesh_filename, generate_mesh=True, rock_heat_capacity=None):
        '''
        :param model_folder: case name (see set_case.set_input_data)
        :param idata: input data of the case
        :param mesh_filename: mesh.msh of the TH run (generated there for rect_* cases)
        :param rock_heat_capacity: [kJ/m3/K]; None: idata.rock.heat_capacity, as in the THM model
        '''
        super().__init__()
        self.model_folder = model_folder
        self.idata = idata
        self.physics_type = idata.other.physics_type
        self.thermal = self.physics_type == 'single_phase_thermal'
        assert self.thermal, 'ModelTH is the twin of the thermal (single_phase_thermal) THM cases'

        self.timer.node["initialization"].start()
        self.reservoir = UnstructReservoirTH(timer=self.timer, idata=idata, mesh_filename=mesh_filename,
                                             generate_mesh=generate_mesh,
                                             rock_heat_capacity=rock_heat_capacity)
        # the storage regions (operator regions of the physics) come out of the discretization
        self.reservoir.init_reservoir(verbose=False)
        self.set_physics()
        self.timer.node["initialization"].stop()

    def set_physics(self):
        idata = self.idata
        components = ['H2O']
        phases = ['wat']
        state_spec = PhysicsBase.StateSpecification.PT
        # same OBL axes as THMCModel.set_physics: [p, z_1, ..., z_{nc-1}, T]
        nz = len(components) - 1
        ax_step = [idata.obl.p_step] + [idata.obl.z_step] * nz + [idata.obl.t_step]
        ax_origin = [idata.obl.p_origin] + [idata.obl.z_origin] * nz + [idata.obl.t_origin]
        self.physics = PhysicsBase(components, phases, self.timer, axes_step=ax_step, axes_origin=ax_origin,
                                   epsilon_z=idata.obl.epsilon_z, state_spec=state_spec,
                                   extrapolation_flag=True)
        for region, storage in enumerate(self.reservoir.storage_regions):
            # the property container of THMCModel.set_physics (thermoporoelasticity), with the rock
            # compressibility of the region instead of the engine-side one of the THM engine
            pc = PropertyContainer(phases_name=phases, components_name=components, Mw=[idata.fluid.Mw],
                                   eps_z=idata.obl.epsilon_z)
            pc.flash_ev = SinglePhase(nc=1)
            pc.density_ev = dict([('wat', DensityBasic(compr=idata.fluid.compressibility,
                                                       dens0=idata.fluid.density))])
            pc.viscosity_ev = dict([('wat', ConstFunc(idata.fluid.viscosity))])
            pc.rel_perm_ev = dict([('wat', ConstFunc(1.0))])
            pc.rock_compr_ev = RockCompactionEvaluator(pref=storage['p_ref'], compres=storage['compressibility'])
            pc.rock_density_ev = ConstFunc(idata.rock.density)
            pc.enthalpy_ev = dict([('wat', EnthalpyBasic(hcap=idata.fluid.heat_capacity, tref=0.0))])
            pc.conductivity_ev = dict([('wat', ConstFunc(idata.fluid.thermal_conductivity))])
            set_case_fluid_properties(pc, self.physics_type)
            self.physics.add_property_region(pc, region)

    def set_wells(self):
        res = self.reservoir
        centroids_3d = res.centers
        matrix_tags = np.array([res.discretizer.mat_cell_info_dict[i].prop_id for i in range(len(centroids_3d))])
        self.well_cell_ids = []
        for name, ids, wis in select_well_perforations(self.idata, centroids_3d, matrix_tags,
                                                       res.cell_nodes, res.perm_diag):
            self.well_cell_ids.append(ids)
            res.add_well(name)
            w = res.wells[-1]
            # well segments of UnstructReservoirMech.add_well
            w.well_transmissibility = 1e5
            w.segment_volume = 0.0785 * 40
            for cell_id, well_index in zip(ids, wis):
                res.add_perforation(name, res_cell_idx=int(cell_id), well_index=well_index, well_indexD=0.,
                                    ms_epm=True, verbose=True)
                print('well perf added to the cell', cell_id, 'with a center=', centroids_3d[cell_id])

    def set_well_controls(self):
        # closed during the initialization, as in the THM model (Model.set_boundary_conditions)
        for w in self.reservoir.wells:
            self.physics.set_well_controls(w.control, control_type=well_control_iface.MOLAR_RATE,
                                           is_inj=False, target=0., phase_name='wat')

    def set_well_controls_after_initialization(self):
        set_case_well_controls(self.physics, self.reservoir.wells, self.well_cell_ids,
                               self.initial_pressure, self.initial_temperature, self.idata)

    def shut_in_wells(self):
        # rate control with a zero target for all wells, from the next timestep on
        self.idata.other.wctrl_type = well_control_iface.MASS_RATE
        self.idata.other.delta_p = None
        self.idata.other.well_rate = 0.
        self.set_well_controls_after_initialization()

    def set_initial_conditions(self):
        # same depth table as Model.set_initial_conditions: the THM model spans it over the depths of the
        # cells and the boundary faces, which reach the top and the bottom of the mesh
        z_nodes = self.reservoir.discretizer.mesh_data.points[:, 2]
        input_depth, input_distribution = initial_state_depth_table(
            self.physics, self.idata, min_depth=z_nodes.min(), max_depth=z_nodes.max(), thermal=True,
            gravity=9.80665e-5)  # conn_mesh default, the gravity of this flow engine and of reservoir.py
        self.physics.set_initial_conditions_from_depth_table(self.reservoir.mesh, input_distribution=input_distribution,
                                                             input_depth=input_depth)
        n = len(self.reservoir.centers)
        s = np.asarray(self.reservoir.mesh.initial_state)
        self.initial_pressure = s[0::2][:n].copy()
        self.initial_temperature = s[1::2][:n].copy()
        print('Initial pressure: min/mean/max:', fmt(self.initial_pressure.min()), fmt(self.initial_pressure.mean()),
              fmt(self.initial_pressure.max()))
        print('Initial temperature: min/mean/max:', fmt(self.initial_temperature.min()),
              fmt(self.initial_temperature.mean()), fmt(self.initial_temperature.max()))
        rsv = self.reservoir.rsv
        print('Initial pressure rsv: min/mean/max:', fmt(self.initial_pressure[rsv].min()),
              fmt(self.initial_pressure[rsv].mean()), fmt(self.initial_pressure[rsv].max()))

    def set_solver(self):
        # time stepping and Newton settings of model.Model.set_solver
        self.ts_control.dt_first = 0.01
        self.ts_control.dt_mult = 8
        self.ts_control.dt_max = 5
        super().set_solver()
        tol_newton, tol_linear = solver_tolerances(self.idata)
        self.nonlinear_solver.spec.tolerance = tol_newton
        self.nonlinear_solver.spec.max_iterations = 20
        self.nonlinear_solver.spec.on_linear_nonconvergence = "cut"
        self.linear_solver.spec.tolerance = tol_linear

    def get_state(self):
        """Pressure [bar] and temperature [K] per matrix cell (discretizer order)."""
        n = len(self.reservoir.centers)
        X = np.array(self.physics.engine.X, copy=False)
        return X[0:2 * n:2].copy(), X[1:2 * n:2].copy()

    def write_to_vtk(self, output_directory, ith_step):
        p, T = self.get_state()
        time = self.physics.engine.t if ith_step > 0 else 0.0
        res = self.reservoir
        self.reservoir.write_to_vtk(output_directory, ith_step, time, {
            'pressure': p, 'temperature': T,
            'delta_pressure': p - self.initial_pressure, 'delta_temperature': T - self.initial_temperature,
            'poro': res.poro, 'perm': res.permx, 'op_num': res.op_num})
