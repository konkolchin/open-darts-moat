"""Elastic box on pm_discretizer: per-cell anisotropic stiffness, roller walls, pure elasticity (flow and Biot
coupling switched off)."""

import numpy as np

from darts.engines import Stiffness, pm_discretizer
from darts.input.input_data import InputData
from darts.linear_solvers.specs import FSCPRSolverSpec, GMRESSolverSpec
from darts.models.thmc_model import THMCModel
from darts.reservoirs.mesh.unstruct_discretizer import UnstructDiscretizer
from darts.reservoirs.unstruct_reservoir_mech import UnstructReservoirMech, bound_cond

from meshes import BND_TAGS, MATRIX_TAGS


class BoxReservoir(UnstructReservoirMech):
    def __init__(self, timer, idata: InputData, fluid_vars, stiffness_fn):
        super().__init__(timer, discretizer='pm_discretizer', fluid_vars=fluid_vars, thermoporoelasticity=False)
        self.set_uniform_initial_conditions(idata=idata)
        tags = {'matrix': idata.mesh.matrix_tags, 'fracture': [], 'fracture_shape': [], 'boundary': list(BND_TAGS.values())}
        d = self.unstr_discr = UnstructDiscretizer(mesh_file=idata.mesh.mesh_filename, physical_tags=tags)
        self.boundary_conditions = idata.boundary
        self.set_boundary_conditions_pm_discretizer()
        d.load_mesh(permx=1, permy=1, permz=1, frac_aper=0)
        d.calc_cell_neighbours()
        self.pm = pm_discretizer()
        self.init_faces_centers_pm_discretizer()
        self.init_uniform_properties(idata=idata)
        self.centroids = np.array([d.mat_cell_info_dict[i].centroid for i in range(d.mat_cells_tot)])
        for i, C in enumerate(stiffness_fn(self.centroids)):  # the C++ discretizer reads pm.stfs[cell] (bar)
            self.pm.stfs[i] = Stiffness((C / 1e5).flatten())
        self.init_arrays_boundary_condition()
        self.init_reservoir_main(idata=idata)
        self.set_pzt_bounds(p=self.p_init, z=None, t=self.t_init)


class Model(THMCModel):
    def __init__(self, mesh_filename: str, stiffness_fn):
        self.discretizer_name, self.mesh_filename, self.stiffness_fn = 'pm_discretizer', mesh_filename, stiffness_fn
        super().__init__()

    def set_input_data(self):
        self.idata = InputData(type_hydr='isothermal', type_mech='poroelasticity', init_type='uniform')
        f = self.idata.fluid
        f.Mw, f.density, f.compressibility, f.viscosity, f.heat_capacity, f.thermal_conductivity = 18.015, 18.015, 1e-5, 1., 167.2, 0.
        self.idata.mesh.mesh_filename = self.mesh_filename
        self.idata.mesh.matrix_tags = list(MATRIX_TAGS)
        self.idata.initial.initial_pressure, self.idata.initial.initial_displacements = 0, [0., 0., 0.]
        rock = self.idata.rock  # placeholders: flow and Biot terms are off, BoxReservoir sets the per-cell stiffness
        rock.porosity, rock.perm, rock.biot, rock.density, rock.compressibility = 0.1, 1.0, 0.0, 1.0, 0.0
        rock.stiffness = np.eye(6)
        bc = bound_cond()
        self.idata.boundary = {t: {'flow': bc.NO_FLOW, 'mech': bc.ROLLER} for t in BND_TAGS.values()}
        obl = self.idata.obl
        obl.epsilon_z, obl.p_step, obl.p_origin = 1e-10, 1.0, -5.
        super().set_input_data()

    def set_reservoir(self):
        self.reservoir = BoxReservoir(self.timer, self.idata, self.physics.vars, self.stiffness_fn)

    def set_solver(self):
        e = self.physics.engine
        fs = FSCPRSolverSpec(force_amg_asymmetric=True, n_res=self.reservoir.n_matrix, n_fracs=0, n_wells=0,
                             p_var=e.P_VAR, z_var=e.Z_VAR, u_var=e.U_VAR, nc=e.N_VARS - 3)
        self.linear_solver.spec = GMRESSolverSpec(prec=fs, tolerance=1e-12, max_iterations=500, restart=50)
        super().set_solver()
        self.nonlinear_solver.spec.tolerance = 1e-10  # RMS momentum residual per unit volume [bar/m]; the problem is linear
        self.nonlinear_solver.spec.max_iterations = 5
