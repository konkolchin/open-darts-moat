import os
import xml.dom.minidom

import meshio
import numpy as np
from scipy.linalg import null_space

from darts.discretizer import (
    BoundaryCondition,
    Mesh,
    THMBoundaryCondition,
    elem_loc,
    poro_mech_discretizer,
    stf_vector,
    thermoporo_mech_discretizer,
    vector_matrix33,
)
from darts.discretizer import Stiffness as disc_stiffness
from darts.discretizer import matrix33 as disc_matrix33
from darts.engines import (
    Face,
    conn_mesh,
    contact,
    contact_state,
    contact_vector,
    critical_stress,
    face_vector,
    index_vector,
    matrix,
    ms_well,
    ms_well_vector,
    value_vector,
    vector_matrix,
)
from darts.engines import Stiffness as engine_stiffness
from darts.engines import matrix33 as engine_matrix33
from darts.input.input_data import InputData


class bound_cond:
    '''
    General representation of boundary condition: a*p + b*f = r (a=1,b=0 - Dirichlet, a=0,b=1 - Neumann)
    '''

    def __init__(self):
        # flow
        self.NO_FLOW = {'a': 0.0, 'b': 1.0, 'r': 0.0}
        self.AQUIFER = lambda p: {'a': 1.0, 'b': 0.0, 'r': p}
        self.FLOW = lambda flow: {
            'a': 0.0,
            'b': 1.0,
            'r': flow,
        }  # TODO normed to area ? units?

        # mechanics
        # for mechanical boundary conditions, Dirichlet means setting displacements [m.] and Neumann means setting load [bars]
        # roller allows sliding along the boundary, but not moving away from it, so normal displacement is zero and shear stress is zero
        #  1*displ_n + 0*stress_n = 0, 'n' means normal to the boundary face
        #  0*displ_t + 1*stress_t = 0, 't' means parallel to the boundary face
        self.ROLLER = {
            'an': 1.0,
            'bn': 0.0,
            'rn': 0.0,
            'at': 0.0,
            'bt': 1.0,
            'rt': np.array([0, 0, 0]),
        }
        self.FREE = {
            'an': 0.0,
            'bn': 1.0,
            'rn': 0.0,
            'at': 0.0,
            'bt': 1.0,
            'rt': np.array([0, 0, 0]),
        }
        self.STUCK = lambda un, ut: {
            'an': 1.0,
            'bn': 0.0,
            'rn': un,
            'at': 1.0,
            'bt': 0.0,
            'rt': np.array(ut),
        }
        # Fn, Ft are normal and tangential load
        self.LOAD = lambda Fn, Ft: {
            'an': 0.0,
            'bn': 1.0,
            'rn': Fn,
            'at': 0.0,
            'bt': 1.0,
            'rt': np.array(Ft),
        }
        # the same as ROLLER except rn is non-zero
        self.STUCK_ROLLER = lambda un: {
            'an': 1.0,
            'bn': 0.0,
            'rn': un,
            'at': 0.0,
            'bt': 1.0,
            'rt': np.array([0.0, 0.0, 0.0]),
        }
        # doesn't allow shearing, but allows normal displacement and apply load in the normal direction
        self.STUCK_T_LOAD_N = lambda Fn, ut: {
            'an': 0.0,
            'bn': 1.0,
            'rn': Fn,
            'at': 1.0,
            'bt': 0.0,
            'rt': np.array(ut),
        }
        # | TYPE             |  a_n  |  b_n  |   r_n   |  a_t  |  b_t  |    r_t     |  comments          |
        # -------------------------------------------------------------------------------------------------
        # | ROLLER           |  1.0   |  0.0  |   0.0   |  0.0  |  1.0  |   [0,0,0] | un = 0, st = 0
        # | STUCK_ROLLER     |  1.0   |  0.0  |   un    |  0.0  |  1.0  |   [0,0,0] | un = Un, st = 0
        # | STUCK            |  1.0   |  0.0  |   un    |  1.0  |  0.0  |   ut      | un = Un, ut = Ut
        # | FREE             |  0.0   |  1.0  |   0.0   |  0.0  |  1.0  |   [0,0,0] | sn = 0, st = 0
        # | LOAD             |  0.0   |  1.0  |   Fn    |  0.0  |  1.0  |   Ft      | sn = Fn, st = Ft
        # | STUCK_T_LOAD_N   |  0.0   |  1.0  |   Fn    |  1.0  |  0.0  |   ut      | sn = Fn, ut = Ut


def set_domain_tags(
    matrix_tags,
    bnd_xm_tag=None,
    bnd_xp_tag=None,
    bnd_ym_tag=None,
    bnd_yp_tag=None,
    bnd_zm_tag=None,
    bnd_zp_tag=None,
    bnd_tags=None,  # list of boundary tags
    fracture_tags=None,
    frac_bnd_tags=None,
):
    '''
    :param matrix_tag: list of integers
    :param bnd_tags: list of integers
    :param fracture_tag: list of integers
    :param frac_bnd_tag: list of integers
    :return: dictionary of sets containing integer tags for each element type; dictionary of tags for 6 boundaries
    '''
    if frac_bnd_tags is None:
        frac_bnd_tags = []
    if fracture_tags is None:
        fracture_tags = []
    domain_tags = dict()
    domain_tags[elem_loc.MATRIX] = set(matrix_tags)
    domain_tags[elem_loc.FRACTURE] = set(fracture_tags)
    domain_tags[elem_loc.BOUNDARY] = set(bnd_tags)
    domain_tags[elem_loc.FRACTURE_BOUNDARY] = set(frac_bnd_tags)
    return domain_tags


def E_nu_from_Vp_Vs(density, Vp, Vs):
    G = density * Vs**2
    nu = 0.5 * (Vp**2 - 2 * Vs**2) / (Vp**2 - Vs**2)
    E = 2 * G * (1 + nu)
    return E, nu


def get_lambda_mu(E, nu):
    '''
    :param E: Young modulus [bars]
    :param nu: Poisson ratio
    :return: lambda and mu coefficitents for Stiffness matrix
    '''
    lam = E * nu / (1 + nu) / (1 - 2 * nu)
    mu = E / 2.0 / (1 + nu)
    return lam, mu


def get_bulk_modulus(E, nu):
    kd = E / 3.0 / (1 - 2 * nu)
    return kd


def get_biot_modulus(biot, poro0, kd, cf):
    eps = 1e-100  # avoid divizion by zero
    M = 1.0 / (
        get_rock_compressibility(kd=kd, biot=biot, poro0=poro0) + poro0 * cf + eps
    )
    return M


def get_rock_compressibility(kd, biot, poro0):
    if np.isscalar(biot):
        return (biot - poro0) * (1 - biot) / kd
    elif np.isscalar(biot[0]):
        return (biot - poro0) * (1 - biot) / kd
    elif biot.shape[-2:] == (3, 3):
        psi = np.trace(biot, axis1=biot.ndim - 2, axis2=biot.ndim - 1) / 3
        return (psi - poro0) * (1 - psi) / kd
    else:
        raise AssertionError()


def get_isotropic_stiffness(E, nu):
    la = nu * E / (1 + nu) / (1 - 2 * nu)
    mu = E / 2 / (1 + nu)
    if np.isscalar(la):
        return np.array(
            [
                [la + 2 * mu, la, la, 0, 0, 0],
                [la, la + 2 * mu, la, 0, 0, 0],
                [la, la, la + 2 * mu, 0, 0, 0],
                [0, 0, 0, mu, 0, 0],
                [0, 0, 0, 0, mu, 0],
                [0, 0, 0, 0, 0, mu],
            ]
        )
    else:  # If non-scalar, initialize an empty list to store matrices
        matrices = []
        # Iterate over each element in la (and mu if mu is also an array)
        for lam, m in zip(la, mu, strict=False):
            # Create a matrix for each pair of la and mu
            matrix = np.array(
                [
                    [lam + 2 * m, lam, lam, 0, 0, 0],
                    [lam, lam + 2 * m, lam, 0, 0, 0],
                    [lam, lam, lam + 2 * m, 0, 0, 0],
                    [0, 0, 0, m, 0, 0],
                    [0, 0, 0, 0, m, 0],
                    [0, 0, 0, 0, 0, m],
                ]
            )
            matrices.append(matrix)
        # Return the list of matrices
        return matrices


class UnstructReservoirMech:
    # TODO: inherit from UnstructReservoirBase to have add_well functions from there
    # TODO: create a py wrapper reservoir class UnstructReservoirCPP for C++ discretizer (flow only, MPFA)
    # TODO: create an abstract  class UnstructReservoirBase for existing Python class and UnstructReservoirCPP
    # TODO: add cache of discretizer, recompute if something changed (done locally in displaced_fault model)
    '''
    Class for Poroelasticity/ThermoPoroElasticity coupled model
    '''

    def __init__(
        self,
        timer,
        discretizer='mech_discretizer',
        thermoporoelasticity=False,
        fluid_vars=None,
    ):
        if fluid_vars is None:
            fluid_vars = ['p']
        self.timer = timer
        self.discretizer_name = discretizer
        self.thermoporoelasticity = thermoporoelasticity
        # Create mesh object (C++ object used by DARTS for all mesh related quantities):
        self.mesh = conn_mesh()
        self.n_dim = 3
        self.n_dim_sq = self.n_dim * self.n_dim
        self.bc_type = bound_cond()
        self.cell_property = fluid_vars + ['ux', 'uy', 'uz']
        ne = len(fluid_vars)
        nc = ne - thermoporoelasticity
        self.p_var = self.p_bc_var = 0
        self.z_var = self.p_var + 1 if nc > 1 else None
        self.t_var = self.p_var + nc if thermoporoelasticity else None
        self.t_bc_var = self.p_var + 1 if thermoporoelasticity else None
        self.u_var = self.p_var + ne
        self.u_bc_var = self.t_bc_var + 1 if thermoporoelasticity else self.p_bc_var + 1

        if thermoporoelasticity:
            assert discretizer == 'mech_discretizer'
        else:  # poroelasticity
            if discretizer == 'pm_discretizer':
                self.u_var = self.u_bc_var = 0
                self.p_var = self.p_bc_var = self.n_dim
                self.z_var = None
                self.t_var = None
                self.cell_property = ['ux', 'uy', 'uz', 'p']

        self.n_state = ne
        self.n_vars = self.n_state + self.n_dim
        self.n_bc_vars = 1 + thermoporoelasticity + self.n_dim

    def set_equilibrium(self, zero_conduction: bool = False):
        if self.discretizer_name == 'pm_discretizer':
            # store original transmissibilities
            self.tran = np.array(self.mesh.tran, copy=True)
            self.rhs = np.array(self.mesh.rhs, copy=True)
            self.tran_biot = np.array(self.mesh.tran_biot, copy=True)
            self.rhs_biot = np.array(self.mesh.rhs_biot, copy=True)

            # turn off some terms for evaluation of momentum equilibrium
            self.apply_geomechanics_mode(mode=1)

            self.unstr_discr.f[3::4] = 0.0  # self.p_init - self.unstr_discr.p_ref[:]
            self.f[:] = self.unstr_discr.f
        elif self.discretizer_name == 'mech_discretizer':
            # store original transmissibilities
            self.vol_strain_tran = np.array(self.mesh.vol_strain_tran, copy=True)
            self.vol_strain_rhs = np.array(self.mesh.vol_strain_rhs, copy=True)

            # turn off some terms for evaluation of momentum equilibrium
            self.decouple_geomech()

            if zero_conduction:
                self.darcy_tran = np.array(self.mesh.darcy_tran, copy=True)
                self.darcy_rhs = np.array(self.mesh.darcy_rhs, copy=True)
                darcy_tran = np.array(self.mesh.darcy_tran, copy=False)
                darcy_rhs = np.array(self.mesh.darcy_rhs, copy=False)
                darcy_tran[:] = 0.0
                darcy_rhs[:] = 0.0

                if self.thermoporoelasticity:
                    self.fourier_tran = np.array(self.mesh.fourier_tran, copy=True)
                    fourier_tran = np.array(self.mesh.fourier_tran, copy=False)
                    fourier_tran[:] = 0.0

    def turn_off_equilibrium(self, zero_conduction: bool = False):
        if self.discretizer_name == 'pm_discretizer':
            tran = np.array(self.mesh.tran, copy=False)
            rhs = np.array(self.mesh.rhs, copy=False)
            tran_biot = np.array(self.mesh.tran_biot, copy=False)
            rhs_biot = np.array(self.mesh.rhs_biot, copy=False)
            tran[12::16] = self.tran[12::16]
            tran[13::16] = self.tran[13::16]
            tran[14::16] = self.tran[14::16]
            tran[15::16] = self.tran[15::16]
            rhs[3::4] = self.rhs[3::4]

            tran_biot[12::16] = self.tran_biot[12::16]
            tran_biot[13::16] = self.tran_biot[13::16]
            tran_biot[14::16] = self.tran_biot[14::16]
            tran_biot[15::16] = self.tran_biot[15::16]

            rhs_biot[3::4] = self.rhs_biot[3::4]

        elif self.discretizer_name == 'mech_discretizer':
            vol_strain_tran = np.array(self.mesh.vol_strain_tran, copy=False)
            vol_strain_rhs = np.array(self.mesh.vol_strain_rhs, copy=False)
            vol_strain_tran[:] = self.vol_strain_tran
            vol_strain_rhs[:] = self.vol_strain_rhs

            if zero_conduction:
                darcy_tran = np.array(self.mesh.darcy_tran, copy=False)
                darcy_rhs = np.array(self.mesh.darcy_rhs, copy=False)
                darcy_tran[:] = self.darcy_tran
                darcy_rhs[:] = self.darcy_rhs

                if self.thermoporoelasticity:
                    fourier_tran = np.array(self.mesh.fourier_tran, copy=False)
                    fourier_tran[:] = self.fourier_tran

    def decouple_geomech(self):
        '''
        Turns off the mechanics -> flow coupling: the volumetric-strain terms of the mass (and energy)
        balance are zeroed, so deformation no longer changes porosity and pressure. Call it after
        turn_off_equilibrium, which restores these terms. Implemented for mech_discretizer only.
        '''
        if self.discretizer_name != 'mech_discretizer':
            raise NotImplementedError(
                'decouple_geomech is implemented for mech_discretizer only'
            )
        np.array(self.mesh.vol_strain_tran, copy=False)[:] = 0.0
        np.array(self.mesh.vol_strain_rhs, copy=False)[:] = 0.0

    def apply_geomechanics_mode(self, physics=None, mode: int = 0):
        '''
        :param physics: None if mode is 0 or 1
        :param mode:
            0 - nullify biot terms,
            1 - nullify biot and flow terms,
            2 - nullify biot and flow terms and set physics.engine.geomechanics_mode array to 1
        :return:
        '''
        if self.discretizer_name == 'pm_discretizer':
            np.array(self.mesh.block_m, copy=False)
            np.array(self.mesh.block_p, copy=False)
            np.array(self.mesh.offset, copy=False)
            tran = np.array(self.mesh.tran, copy=False)
            tran_biot = np.array(self.mesh.tran_biot, copy=False)
            rhs = np.array(self.mesh.rhs, copy=False)
            rhs_biot = np.array(self.mesh.rhs_biot, copy=False)

            if mode > 0:
                if mode == 2:
                    assert physics is not None, (
                        'physics should be passed when mode is 2'
                    )
                    geom_mode = np.array(physics.engine.geomechanics_mode, copy=False)
                    geom_mode[:] = 1
                tran[12::16] = 0.0
                tran[13::16] = 0.0
                tran[14::16] = 0.0
                tran[15::16] = 0.0
                rhs[3::4] = 0.0

            tran_biot[12::16] = 0.0
            tran_biot[13::16] = 0.0
            tran_biot[14::16] = 0.0
            tran_biot[15::16] = 0.0
            rhs_biot[3::4] = 0.0

        elif self.discretizer_name == 'mech_discretizer':
            raise AssertionError('Not implemented')

    def init_matrix_stiffness(self, props):
        self.unstr_discr.stiffness = {}
        self.unstr_discr.stf = {}
        # elastic moduli per region, read by write_to_vtk for the pm_discretizer output
        self.unstr_discr.E = {}
        self.unstr_discr.nu = {}
        for id, prop in props.items():
            self.unstr_discr.stiffness[id] = prop['stiffness']
            self.unstr_discr.stf[id] = self.unstr_discr.get_stiffness_submatrices(
                self.unstr_discr.stiffness[id]
            )
            if 'E' in prop and 'nu' in prop:
                self.unstr_discr.E[id] = prop['E']
                self.unstr_discr.nu[id] = prop['nu']

    def init_pm_discretizer(self):
        self.unstr_discr.x_new = np.ones(
            (self.unstr_discr.mat_cells_tot + self.unstr_discr.frac_cells_tot, 4)
        )
        self.unstr_discr.x_new[:, 0] = self.u_init[0]
        self.unstr_discr.x_new[:, 1] = self.u_init[1]
        self.unstr_discr.x_new[:, 2] = self.u_init[2]
        self.unstr_discr.x_new[:, 3] = self.p_init
        dt = 0.0
        self.pm.x_prev = value_vector(
            np.concatenate((self.unstr_discr.x_new.flatten(), self.bc_rhs_prev))
        )
        self.pm.init(
            self.unstr_discr.mat_cells_tot,
            self.unstr_discr.frac_cells_tot,
            index_vector(self.ref_contact_cells),
        )
        self.pm.reconstruct_gradients_per_cell(dt)
        self.pm.calc_all_fluxes_once(dt)

        self.mesh.init_pm(
            self.pm.cell_m,
            self.pm.cell_p,
            self.pm.stencil,
            self.pm.offset,
            self.pm.tran,
            self.pm.rhs,
            self.pm.tran_biot,
            self.pm.rhs_biot,
            self.unstr_discr.mat_cells_tot,
            self.unstr_discr.bound_faces_tot,
            self.unstr_discr.frac_cells_tot,
        )
        self.unstr_discr.store_volume_all_cells()
        self.unstr_discr.store_depth_all_cells()
        self.n_fracs = self.unstr_discr.frac_cells_tot
        self.n_matrix = self.unstr_discr.mat_cells_tot
        self.n_bounds = self.unstr_discr.bound_faces_tot

    def init_mech_discretizer(self, idata: InputData):
        self.discr_mesh = Mesh()
        self.discr_mesh.gmsh_mesh_processing(self.mesh_filename, self.domain_tags)

        self.a = np.max(
            [node.values[0] for node in self.discr_mesh.nodes]
        )  # max value of X coordinate
        self.b = np.max(
            [node.values[1] for node in self.discr_mesh.nodes]
        )  # max value of Y coordinate
        if self.thermoporoelasticity:
            self.discr = thermoporo_mech_discretizer()
        else:
            self.discr = poro_mech_discretizer()
        self.tags = np.array(self.discr_mesh.tags, copy=False)
        self.discr.set_mesh(self.discr_mesh)
        self.discr.init()

        self.n_matrix = (
            self.discr_mesh.region_ranges[elem_loc.MATRIX][1]
            - self.discr_mesh.region_ranges[elem_loc.MATRIX][0]
        )
        self.n_fracs = (
            self.discr_mesh.region_ranges[elem_loc.FRACTURE][1]
            - self.discr_mesh.region_ranges[elem_loc.FRACTURE][0]
        )
        self.n_bounds = (
            self.discr_mesh.region_ranges[elem_loc.BOUNDARY][1]
            - self.discr_mesh.region_ranges[elem_loc.BOUNDARY][0]
        )

        self.conns = np.array(self.discr_mesh.conns)
        self.centroids = np.array(self.discr_mesh.centroids)
        self.adj_matrix_cols = np.array(self.discr_mesh.adj_matrix_cols, copy=False)
        self.adj_matrix = np.array(self.discr_mesh.adj_matrix, copy=False)

        self.ref_contact_cells = np.zeros(self.n_fracs, dtype=np.intc)

        # TODO: instead of biot and kd, calc compressibility in python and pass this to engines
        # comp_mult = (biot_cur != 0) ? (biot_cur - poro[i]) * (1 - biot_cur) / kd[i] : 1.0 / kd[i];

        # self.kd_cur = np.zeros(self.n_matrix) # corresponds to drained_compressibility in conn_mesh
        # if not hasattr(self, 'porosity'):
        #    self.porosity = 0.
        # self.porosity = self.porosity + np.zeros(self.n_matrix + self.n_fracs)

    def init_arrays(self, idata: InputData):
        # Create numpy arrays wrapped around mesh data (no copying, this will severely slow down the process!)
        self.poro = np.array(self.mesh.poro, copy=False)
        self.volume = np.array(self.mesh.volume, copy=False)
        self.bc = np.array(self.mesh.bc, copy=False)
        self.bc_prev = np.array(self.mesh.bc_prev, copy=False)
        self.bc_ref = np.array(self.mesh.bc_ref, copy=False)
        self.mesh.f.resize(self.n_vars * (self.n_fracs + self.n_matrix))
        self.f = np.array(self.mesh.f, copy=False)
        self.rock_compressibility = np.array(self.mesh.rock_compressibility, copy=False)
        self.p_ref = np.array(self.mesh.ref_pressure, copy=False)
        hcap = np.array(self.mesh.heat_capacity, copy=False)
        if self.thermoporoelasticity:
            self.t_ref = np.array(self.mesh.ref_temperature, copy=False)
            self.th_expn_poro_arr = np.array(self.mesh.th_poro, copy=False)

        # specify properties
        self.poro[: self.n_matrix] = (
            self.porosity
            if np.isscalar(self.porosity)
            else self.porosity[: self.n_matrix]
        )
        self.poro[self.n_matrix :] = 1  # fractures
        if self.thermoporoelasticity:
            hcap[:] = self.hcap
        self.rock_compressibility[:] = self.cs

        if self.discretizer_name == 'mech_discretizer':
            volumes = np.array(self.discr_mesh.volumes, copy=False)
            self.volume[: self.n_matrix] = volumes[
                : self.n_matrix
            ]  # TODO init frac volumes
            self.bc_prev[:] = self.bc_rhs_prev
            self.bc[:] = self.bc_rhs
            self.p_ref[:] = self.p_init
            if self.thermoporoelasticity:
                self.t_ref[:] = self.t_init
                self.init_boundary_reference_temperature()
                if np.isscalar(idata.rock.th_expn_poro):
                    self.th_expn_poro_arr[:] = idata.rock.th_expn_poro
                else:
                    print('warning: only the first th_expn_poro will be used')
                    self.th_expn_poro_arr[:] = idata.rock.th_expn_poro[0]
        elif self.discretizer_name == 'pm_discretizer':
            self.volume[: self.unstr_discr.mat_cells_tot] = (
                self.unstr_discr.volume_all_cells[self.unstr_discr.frac_cells_tot :]
            )
            frac_apers = self.get_frac_apers(idata)
            if frac_apers is not None:  # set volume for fractures
                for i in range(
                    self.unstr_discr.mat_cells_tot,
                    self.unstr_discr.mat_cells_tot + self.unstr_discr.frac_cells_tot,
                ):
                    self.volume[i] = (
                        self.unstr_discr.faces[i][4].area
                        * frac_apers[i - self.unstr_discr.mat_cells_tot]
                    )
            # exclude fractures
            self.bc_prev[: 4 * self.unstr_discr.bound_faces_tot] = self.bc_rhs_prev
            self.bc[: 4 * self.unstr_discr.bound_faces_tot] = self.bc_rhs
            self.bc_ref[: 4 * self.unstr_discr.bound_faces_tot] = self.bc_rhs_ref

            self.p_ref[:] = self.unstr_discr.p_ref
            self.f[:] = self.unstr_discr.f

    def set_pzt_bounds(self, p, z=None, t=None):
        '''
        # sets boundary values of pressures, (inflow) fractions at boundaries, and temperatures
        # should be called after conn_mesh initialization
        :param p: pressure values, bars
        :param z: composition values TODO: implement
        :param t: temperatures values, degrees
        :return: None
        '''
        self.mesh.pz_bounds.resize(self.n_state * self.n_bounds)
        self.pz_bounds = np.array(self.mesh.pz_bounds, copy=False)
        if self.discretizer_name == 'mech_discretizer':
            self.pz_bounds[self.p_var :: self.n_state] = p
            if self.z_var is not None:
                self.pz_bounds[self.z_var :: self.n_state] = z
            if self.thermoporoelasticity:
                self.pz_bounds[self.t_var :: self.n_state] = t
        elif self.discretizer_name == 'pm_discretizer':
            self.pz_bounds[:] = p

    def init_boundary_reference_temperature(self, t_ref_bnd=None):
        '''
        Set mesh.bc_ref, the reference of the thermal boundary values (mech_discretizer only).

        The engine loads the skeleton with T - T_ref in the cells and bc - bc_ref on the boundary.
        The reference of a value a * T + b * q is a * T_ref with zero flux, so a Dirichlet face held
        at its reference adds no thermal traction and a Neumann face (a = 0) keeps a zero reference.

        Call it before m.init(): the engine copies mesh.ref_temperature into its reference state
        once, in init(), while it reads mesh.bc_ref at every assembly.

        :param t_ref_bnd: [K] reference temperature of each boundary face, in boundary order;
            None: that of the cell next to the face, which is exact only where the face has the
            reference temperature of its cell (uniform T_ref, or lateral faces under a vertical
            gradient); give the face values otherwise
        '''
        if not hasattr(self, 'id_boundary_conns') or not hasattr(self, 'cpp_bc'):
            return  # boundary conditions not set up
        a = np.array(self.cpp_bc.thermal.a)
        if t_ref_bnd is None:
            cells = np.array(
                [self.conns[c].elem_id1 for c in self.id_boundary_conns], dtype=np.intp
            )
            # a fresh view: adding wells reallocates mesh.ref_temperature, so a view cached
            # earlier (self.t_ref) may point at freed memory
            t_ref = np.array(self.mesh.ref_temperature, copy=False)
            t_ref_bnd = t_ref[cells]
        self.bc_ref[self.t_bc_var :: self.n_bc_vars] = a * np.asarray(t_ref_bnd)

    def set_bounds(self, p_z_t):
        '''
        :param p_z_t: array of boundary values: pressure, compositions, temperature
        '''
        self.mesh.pz_bounds.resize(self.n_state * self.n_bounds)
        self.pz_bounds = np.array(self.mesh.pz_bounds, copy=False)
        self.pz_bounds[:] = p_z_t

    def init_bc_rhs(self):
        if self.discretizer_name == 'mech_discretizer':
            for tag in self.domain_tags[elem_loc.BOUNDARY]:
                ids = (
                    np.where(self.tags == tag)[0]
                    - self.discr_mesh.region_ranges[elem_loc.BOUNDARY][0]
                )
                bc = self.boundary_conditions[tag]
                # flow
                self.bc_rhs[self.n_bc_vars * ids + self.p_bc_var] = bc['flow']['r']
                # energy
                if self.thermoporoelasticity:
                    self.bc_rhs[self.n_bc_vars * ids + self.t_bc_var] = bc['temp']['r']
                # mechanics
                for id in ids:
                    assert (
                        self.adj_matrix_cols[self.id_sorted[id]]
                        == id + self.discr_mesh.region_ranges[elem_loc.BOUNDARY][0]
                    )
                    conn = self.conns[self.id_boundary_conns[id]]
                    n = np.array(conn.n.values)
                    conn_c = np.array(conn.c.values)
                    c1 = np.array(self.centroids[conn.elem_id1].values)
                    if n.dot(conn_c - c1) < 0:
                        n *= -1.0
                    self.bc_rhs[
                        self.n_bc_vars * id + self.u_bc_var : self.n_bc_vars * id
                        + self.u_bc_var
                        + self.n_dim
                    ] = bc['mech']['rn'] * n + bc['mech']['rt']
        elif self.discretizer_name == 'pm_discretizer':
            self.pm.bc.clear()
            for id in range(len(self.unstr_discr.bound_face_info_dict)):
                n = self.get_normal_to_bound_face(id)
                # P = np.identity(3) - np.outer(n, n)
                mech = self.unstr_discr.boundary_conditions[
                    self.unstr_discr.bound_face_info_dict[id].prop_id
                ]['mech']
                flow = self.unstr_discr.boundary_conditions[
                    self.unstr_discr.bound_face_info_dict[id].prop_id
                ]['flow']
                bc = [
                    mech['an'],
                    mech['bn'],
                    mech['at'],
                    mech['bt'],
                    flow['a'],
                    flow['b'],
                ]
                self.pm.bc.append(matrix(bc, len(bc), 1))
                self.bc_rhs[
                    self.n_bc_vars * id + self.u_bc_var : self.n_bc_vars * id
                    + self.u_bc_var
                    + self.n_dim
                ] = mech['rn'] * n + mech['rt']
                self.bc_rhs[self.n_bc_vars * id + self.p_bc_var] = flow['r']

    def init_arrays_boundary_condition(self):
        self.set_vars_pm_discretizer()

        self.bc_rhs = np.zeros(self.n_bc_vars * self.n_bounds)
        self.bc_rhs_prev = np.zeros(self.n_bc_vars * self.n_bounds)
        self.bc_rhs_ref = np.zeros(self.n_bc_vars * self.n_bounds)
        self.pz_bounds_rhs = np.zeros(self.n_state * self.n_bounds)

        if self.discretizer_name == 'mech_discretizer':
            # mapping boundary connections: select the connections whose neighbour is a MATRIX boundary
            # element (region BOUNDARY), sorted ascending by element id so id_sorted[i] <-> boundary
            # element (BOUNDARY.first + i). Selecting by region (not by the largest adj_matrix_cols)
            # excludes FRAC_BOUND connections, whose FRACTURE_BOUNDARY neighbours have even higher ids.
            amc = np.asarray(self.adj_matrix_cols)
            bnd0, bnd1 = self.discr_mesh.region_ranges[elem_loc.BOUNDARY]
            sel = np.where((amc >= bnd0) & (amc < bnd1))[0]
            self.id_sorted = sel[np.argsort(amc[sel])]  # used in init_bc_rhs() further
            self.id_boundary_conns = self.adj_matrix[self.id_sorted]

            ap = np.ones(self.n_bounds)
            bp = np.zeros(self.n_bounds)
            amn = np.zeros(self.n_bounds)
            bmn = np.zeros(self.n_bounds)
            amt = np.zeros(self.n_bounds)
            bmt = np.zeros(self.n_bounds)
            if self.thermoporoelasticity:
                at = np.zeros(self.n_bounds)
                bt = np.zeros(self.n_bounds)

            for tag in self.domain_tags[elem_loc.BOUNDARY]:
                ids = (
                    np.where(self.tags == tag)[0]
                    - self.discr_mesh.region_ranges[elem_loc.BOUNDARY][0]
                )
                bc = self.boundary_conditions[tag]
                ap[ids] = bc['flow']['a']
                bp[ids] = bc['flow']['b']
                amn[ids] = bc['mech']['an']
                bmn[ids] = bc['mech']['bn']
                amt[ids] = bc['mech']['at']
                bmt[ids] = bc['mech']['bt']
                if self.thermoporoelasticity:
                    at[ids] = bc['temp']['a']
                    bt[ids] = bc['temp']['b']

            self.cpp_bc = THMBoundaryCondition()
            self.cpp_bc.flow.a = value_vector(ap)
            self.cpp_bc.flow.b = value_vector(bp)
            self.cpp_bc.mech_normal.a = value_vector(amn)
            self.cpp_bc.mech_normal.b = value_vector(bmn)
            self.cpp_bc.mech_tangen.a = value_vector(amt)
            self.cpp_bc.mech_tangen.b = value_vector(bmt)
            if self.thermoporoelasticity:
                self.cpp_bc.thermal.a = value_vector(at)
                self.cpp_bc.thermal.b = value_vector(bt)
            # to use base discretizer's class function reconstruct_pressure_gradients_per_cell
            # which doesn't know the new THMBoundaryCondition class yet
            self.cpp_flow = BoundaryCondition()
            self.cpp_flow.a = value_vector(ap)
            self.cpp_flow.b = value_vector(bp)
            if self.thermoporoelasticity:
                self.cpp_heat = BoundaryCondition()
                self.cpp_heat.a = value_vector(at)
                self.cpp_heat.b = value_vector(bt)
        elif self.discretizer_name == 'pm_discretizer':
            self.unstr_discr.p_ref = np.zeros(self.n_matrix + self.n_fracs)
            self.unstr_discr.p_ref[:] = self.p_init
            for bound_id in range(len(self.unstr_discr.bound_face_info_dict)):
                n = self.get_normal_to_bound_face(bound_id)
                np.identity(3) - np.outer(n, n)
                mech = self.unstr_discr.boundary_conditions[
                    self.unstr_discr.bound_face_info_dict[bound_id].prop_id
                ]['mech']
                flow = self.unstr_discr.boundary_conditions[
                    self.unstr_discr.bound_face_info_dict[bound_id].prop_id
                ]['flow']
                # if flow['a'] == 1.0:
                #    c = self.unstr_discr.bound_face_info_dict[bound_id].centroid
                #    if c[1] > 250 and c[1] < 750: bc.extend([flow['a'], flow['b'], 0.5 * self.p_init])
                #    else: bc.extend([0.0, 1.0, 0.0])
                # else:
                bc = [
                    mech['an'],
                    mech['bn'],
                    mech['at'],
                    mech['bt'],
                    flow['a'],
                    flow['b'],
                ]
                self.pm.bc.append(matrix(bc, len(bc), 1))
                self.bc_rhs[4 * bound_id : 4 * bound_id + 3] = (
                    mech['rn'] * n + mech['rt']
                )  # TODO use init_bc_rhs
                self.bc_rhs[4 * bound_id + 3] = flow['r']
                self.bc_rhs_prev[4 * bound_id : 4 * bound_id + 3] = np.array(
                    [0, 0, 0]
                )  # prev can be not inited if bnd cond doesn't change
                self.bc_rhs_prev[4 * bound_id + 3] = flow['r']
                self.bc_rhs_ref[4 * bound_id : 4 * bound_id + 3] = np.array([0, 0, 0])
                self.bc_rhs_ref[4 * bound_id + 3] = flow['r']
            # self.bc_rhs_prev = np.copy(self.bc_rhs)
            self.pm.bc_prev = self.pm.bc
            self.unstr_discr.f = np.zeros(
                4 * (self.unstr_discr.mat_cells_tot + self.unstr_discr.frac_cells_tot)
            )

    def init_bc_fractures(self):
        assert self.discretizer_name == 'pm_discretizer'
        for bound_id in range(
            len(self.unstr_discr.bound_face_info_dict),
            self.unstr_discr.bound_faces_tot + self.unstr_discr.frac_bound_faces_tot,
        ):
            mech = self.unstr_discr.boundary_conditions[
                self.unstr_discr.frac_bound_face_info_dict[bound_id].prop_id
            ]['mech']
            flow = self.unstr_discr.boundary_conditions[
                self.unstr_discr.frac_bound_face_info_dict[bound_id].prop_id
            ]['flow']
            bc = [mech['an'], mech['bn'], mech['at'], mech['bt'], flow['a'], flow['b']]
            self.pm.bc.append(matrix(bc, len(bc), 1))
        self.pm.bc_prev = self.pm.bc

    def set_boundary_conditions_pm_discretizer(self):
        if self.discretizer_name == 'pm_discretizer':
            self.unstr_discr.boundary_conditions = self.boundary_conditions
            for key in self.boundary_conditions.keys():
                self.boundary_conditions[key]['cells'] = []

    @staticmethod
    def gravity_direction_from_z_axis(z_axis_direction: str) -> str:
        '''
        Returns the gravity_direction of init_gravity() for idata.mesh.z_axis_direction:
        gravity points along +z when the z axis points downwards (z is depth), along -z otherwise
        '''
        directions = {'downwards': 'z+', 'upwards': 'z-'}
        if z_axis_direction not in directions:
            raise ValueError(
                f'Unknown z_axis_direction {z_axis_direction!r}, expected one of {list(directions)}'
            )
        return directions[z_axis_direction]

    def init_gravity(
        self,
        gravity_on: bool = False,
        gravity_coeff: float = None,
        gravity_direction: str = 'z+',
    ):
        '''
        sets gravity vector in discretizer
        '''
        if gravity_on:
            # standard acceleration of gravity (scipy's gravitational_constant is Newton's G)
            from scipy.constants import g as standard_gravity

            if gravity_coeff is None:
                # [m/s2] -> [bar/m per kg/m3], the density is applied in the engine
                g_coeff = standard_gravity / 1e5
            else:
                g_coeff = gravity_coeff

            if '-' in gravity_direction:  # TODO check/test
                g_coeff = -g_coeff
        else:
            g_coeff = 0.0

        if gravity_direction in ['x+', 'x-']:
            grav_vec = [g_coeff, 0.0, 0.0]
        elif gravity_direction in ['y+', 'y-']:
            grav_vec = [0.0, g_coeff, 0.0]
        elif gravity_direction in ['z+', 'z-']:
            grav_vec = [0.0, 0.0, g_coeff]
        else:
            raise ValueError(f'Unknown gravity_direction {gravity_direction!r}')
        grav_vec = matrix(grav_vec, 1, 3)  # n_dims=3
        if self.discretizer_name == 'mech_discretizer':
            self.discr.grav_vec = grav_vec
        elif self.discretizer_name == 'pm_discretizer':
            self.pm.grav = grav_vec

    def init_uniform_properties(self, idata: InputData):
        if self.discretizer_name == 'mech_discretizer':
            for _i, _cell_id in enumerate(
                range(
                    self.discr_mesh.region_ranges[elem_loc.MATRIX][0],
                    self.discr_mesh.region_ranges[elem_loc.MATRIX][1],
                )
            ):
                # self.discr.poro.append(idata.rock.porosity)  # for cell activity filtering
                if idata.rock.perm is None:
                    self.discr.perms.append(
                        disc_matrix33(
                            idata.rock.permx, idata.rock.permy, idata.rock.permz
                        )
                    )
                else:
                    self.discr.perms.append(disc_matrix33(idata.rock.perm))
                stif_tmp = np.array(idata.rock.stiffness).flatten().tolist()
                self.discr.stfs.append(disc_stiffness(stif_tmp))
                self.discr.biots.append(disc_matrix33(idata.rock.biot))

                if self.thermoporoelasticity:
                    self.discr.heat_conductions.append(
                        disc_matrix33(idata.rock.thermal_conductivity)
                    )
                    self.discr.thermal_expansions.append(
                        disc_matrix33(idata.rock.th_expn)
                    )
            # fracture-cell properties must exist before gradient reconstruction (perms are read for
            # MAT_FRAC connections); biots/stfs are read later by the fault traction discretization
            self._append_frac_properties(idata)
        elif self.discretizer_name == 'pm_discretizer':
            for _cell_id in range(self.unstr_discr.mat_cells_tot):
                perm = idata.rock.get_permxyz()
                if len(perm) == 3:  # permx, permy, permz
                    self.pm.perms.append(engine_matrix33(perm[0], perm[1], perm[2]))
                else:
                    self.pm.perms.append(engine_matrix33(perm))  # tensor
                self.pm.biots.append(engine_matrix33(idata.rock.biot))
                self.pm.stfs.append(
                    engine_stiffness(np.array(idata.rock.stiffness).flatten())
                )
        if self.thermoporoelasticity:
            self.hcap = idata.rock.heat_capacity
        self.porosity = idata.rock.porosity
        self.cs = idata.rock.compressibility

    def set_props_tags(
        self, idata: InputData, matrix_tags: list, prop_list: list = None
    ):
        # loop over idata.rock. objects and fill self.props, for example:
        # if idata.rock.poro=[0.2, 0.1], matrix_tags=[90,91]  =>  props = { 90: {'poro': 0.2}, 91: {'poro': 0.1}}
        if prop_list is None:
            prop_list = ['rock']
        self.props = {}
        for i, m in enumerate(matrix_tags):
            self.props[m] = dict()
            for k1 in idata.__dict__.keys():
                if k1 not in prop_list:
                    continue
                sub_obj = idata.__getattribute__(k1)
                for prop in sub_obj.__dict__.keys():
                    val = sub_obj.__getattribute__(prop)
                    if val is not None:
                        if np.isscalar(val):  # a single value
                            self.props[m][prop] = val
                        elif len(val) == 1:  # a list/array of one value
                            self.props[m][prop] = val[0]
                        else:  # a list/array
                            self.props[m][prop] = val[i]
                    else:  # val is None
                        # permeability can be given as the 'perm' tensor or as permx/permy/permz;
                        # whichever is None is skipped (init_heterogeneous_properties uses 'perm'
                        # if present, otherwise permx/permy/permz)
                        if prop == 'perm':
                            pass  # perm None -> permx/permy/permz are used instead
                        elif (
                            prop in ['permx', 'permy', 'permz']
                            and 'perm' in self.props[m]
                        ):
                            pass  # permx/y/z None -> the 'perm' tensor is used instead
                        else:
                            print('in set_props_tags: ', prop + ' is None')
                            exit(1)

    def init_heterogeneous_properties(self, idata: InputData = None):
        '''
        Set matrix properties from self.props[tag].

        Properties are evaluated once per distinct tag and the per-cell arrays are
        filled by indexing those, instead of looping over cells in Python: the tag
        count is small (a handful of material regions) while the cell count is not.

        :param idata: needed only for the mech_discretizer contact path, to append fracture-cell
                      properties before gradient reconstruction (see _append_frac_properties)
        '''
        if self.discretizer_name == 'mech_discretizer':
            m0, m1 = self.discr_mesh.region_ranges[elem_loc.MATRIX]
            tags, tag_ids = np.unique(self.tags[m0:m1], return_inverse=True)

            perms, biots, stfs, rconds, th_expns = [], [], [], [], []
            poro = np.zeros(len(tags))
            cs = np.zeros(len(tags))
            hcap = np.zeros(len(tags))
            for i, tag in enumerate(tags):
                props = self.props[tag]
                if 'perm' in props.keys():
                    kx = ky = kz = props['perm']
                else:
                    kx, ky, kz = props['permx'], props['permy'], props['permz']
                lam, mu = get_lambda_mu(props['E'], props['nu'])
                perms.append(disc_matrix33(kx, ky, kz))
                biots.append(disc_matrix33(props['biot']))
                stfs.append(disc_stiffness(lam, mu))
                if self.thermoporoelasticity:
                    rconds.append(disc_matrix33(props['thermal_conductivity']))
                    th_expns.append(disc_matrix33(props['th_expn']))
                    hcap[i] = props['heat_capacity']
                poro[i] = props['porosity']
                cs[i] = get_rock_compressibility(
                    kd=props['kd'], biot=props['biot'], poro0=props['porosity']
                )

            self.discr.perms = vector_matrix33([perms[i] for i in tag_ids])
            self.discr.biots = vector_matrix33([biots[i] for i in tag_ids])
            self.discr.stfs = stf_vector([stfs[i] for i in tag_ids])
            if self.thermoporoelasticity:
                self.discr.heat_conductions = vector_matrix33(
                    [rconds[i] for i in tag_ids]
                )
                self.discr.thermal_expansions = vector_matrix33(
                    [th_expns[i] for i in tag_ids]
                )

            self.porosity = np.zeros(self.n_matrix + self.n_fracs)
            self.cs = np.zeros(self.n_matrix + self.n_fracs)
            self.hcap = np.zeros(self.n_matrix + self.n_fracs)
            self.porosity[m0:m1] = poro[tag_ids]
            self.cs[m0:m1] = cs[tag_ids]
            if self.thermoporoelasticity:
                self.hcap[m0:m1] = hcap[tag_ids]

            # fracture-cell properties must exist before gradient reconstruction (see init_uniform_properties)
            if idata is not None:
                self._append_frac_properties(idata)
        elif self.discretizer_name == 'pm_discretizer':
            n_cells = self.unstr_discr.mat_cells_tot
            self.cs = np.zeros(n_cells + self.unstr_discr.frac_cells_tot)
            self.porosity = np.zeros(n_cells + self.unstr_discr.frac_cells_tot)
            self.hcap = np.zeros(n_cells + self.unstr_discr.frac_cells_tot)

            # the tag of a cell is its prop_id here, not self.tags
            prop_ids = np.array(
                [
                    self.unstr_discr.mat_cell_info_dict[cell_id].prop_id
                    for cell_id in range(n_cells)
                ]
            )
            tags, tag_ids = np.unique(prop_ids, return_inverse=True)

            stfs, perms, biots = [], [], []
            poro = np.zeros(len(tags))
            cs = np.zeros(len(tags))
            for i, tag in enumerate(tags):
                props = self.props[tag]
                if 'perm' in props.keys():
                    kx = ky = kz = props['perm']
                else:
                    kx, ky, kz = props['permx'], props['permy'], props['permz']
                lam, mu = get_lambda_mu(props['E'], props['nu'])
                stfs.append(engine_stiffness(lam, mu))
                perms.append(engine_matrix33(kx, ky, kz))
                biots.append(engine_matrix33(props['biot']))
                poro[i] = props['porosity']
                cs[i] = get_rock_compressibility(
                    kd=props['kd'], biot=props['biot'], poro0=props['porosity']
                )

            for i in tag_ids:
                self.pm.stfs.append(stfs[i])
                self.pm.perms.append(perms[i])
                self.pm.biots.append(biots[i])
            self.cs[:n_cells] = cs[tag_ids]
            self.porosity[:n_cells] = poro[tag_ids]

    def set_uniform_initial_conditions(self, idata: InputData):
        self.u_init = idata.initial.initial_displacements
        self.p_init = idata.initial.initial_pressure
        self.z_init = idata.initial.initial_composition
        if self.thermoporoelasticity:
            self.t_init = idata.initial.initial_temperature
        else:
            self.t_init = None

    def init_reservoir_main(self, idata: InputData):
        if not hasattr(self, 'ref_contact_cells'):
            self.ref_contact_cells = np.zeros(
                self.n_fracs, dtype=np.intc
            )  # array of reference cells for fractures
        # dimension - number of fracture cells; for each fracture it contains the same value - index of the first cell of this fracture
        # this needed to have normal vectors for one fracture cells oriented towards the same semi-space

        # allocate arrays in C++ (conn_mesh)
        if self.discretizer_name == 'mech_discretizer':
            if self.thermoporoelasticity:
                self.mesh.init_pme_mech_discretizer(
                    self.discr.cell_m,
                    self.discr.cell_p,
                    self.discr.flux_stencil,
                    self.discr.flux_offset,
                    self.discr.hooke,
                    self.discr.hooke_rhs,
                    self.discr.biot_traction,
                    self.discr.biot_traction_rhs,
                    self.discr.darcy,
                    self.discr.darcy_rhs,
                    self.discr.biot_vol_strain,
                    self.discr.biot_vol_strain_rhs,
                    self.discr.thermal_traction,
                    self.discr.fourier,
                    self.n_matrix,
                    self.n_bounds,
                    self.n_fracs,
                )
            else:
                self.mesh.init_pm_mech_discretizer(
                    self.discr.cell_m,
                    self.discr.cell_p,
                    self.discr.flux_stencil,
                    self.discr.flux_offset,
                    self.discr.hooke,
                    self.discr.hooke_rhs,
                    self.discr.biot_traction,
                    self.discr.biot_traction_rhs,
                    self.discr.darcy,
                    self.discr.darcy_rhs,
                    self.discr.biot_vol_strain,
                    self.discr.biot_vol_strain_rhs,
                    self.n_matrix,
                    self.n_bounds,
                    self.n_fracs,
                )
        elif self.discretizer_name == 'pm_discretizer':
            if self.thermoporoelasticity:
                print('thermoporoelasticity is not supported in', self.discretizer_name)
                raise AssertionError()
            self.init_pm_discretizer()
        self.init_arrays(idata)
        self.wells = []

    def update_trans(self, dt, x):
        if self.discretizer_name == 'mech_discretizer':
            self.bc[:] = self.bc_rhs
            self.bc_prev[:] = self.bc_rhs_prev
        elif self.discretizer_name == 'pm_discretizer':
            # update transient sources / sinks
            self.f[:] = self.unstr_discr.f
            # update boundaries at n+1 / n timesteps
            self.bc[: 4 * self.unstr_discr.bound_faces_tot] = self.bc_rhs
            self.bc_prev[: 4 * self.unstr_discr.bound_faces_tot] = self.bc_rhs_prev

    def update(self, dt, time):
        # update local array
        self.bc_rhs_prev = np.copy(self.bc_rhs)
        if self.discretizer_name == 'pm_discretizer':
            self.pm.bc_prev = self.pm.bc

    def set_vars_pm_discretizer(self):
        # make vars with the same name as in mech_discretize to avoid code duplication
        if self.discretizer_name == 'pm_discretizer':
            self.n_matrix = self.unstr_discr.mat_cells_tot
            self.n_fracs = self.unstr_discr.frac_cells_tot
            self.n_bounds = self.unstr_discr.bound_faces_tot
            self.n_elements = self.n_matrix + self.n_fracs

    def init_wells(self):
        # # Add wells to the DARTS mesh object and sort connection (DARTS related):
        if self.discretizer_name == 'mech_discretizer':
            # mesh.depth is filled with the centroid z below, so the hydrostatic term of the well
            # chain takes the signed z-component of the reservoir gravity vector: positive when
            # the z axis points downwards, negative when it points upwards
            g_constant = self.discr.grav_vec.values[2]
        else:
            g_constant = abs(getattr(self, 'grav', 9.80665e-5))
        # add_wells_mpfa takes the depths of the well segments and their hydrostatic terms from
        # mesh.depth, so the reservoir-cell depths are written there first. The well head depth is
        # set here as well: add_perforation runs before the discretizer fills the cell depths.
        if self.discretizer_name == 'mech_discretizer' and hasattr(self, 'discr_mesh'):
            depth = np.asarray(self.mesh.depth)
            for i, c in enumerate(self.discr_mesh.centroids[: self.n_matrix]):
                depth[i] = c.values[2]
            for w in self.wells:
                if w.perforations:
                    # The head connects to the first body segment (the one of perforations[0]),
                    # and the well control equation relates their pressures without a gravity
                    # term. The head is therefore placed at the depth of that segment, so that
                    # connection has no hydrostatic term; a non-zero one would be an unbalanced
                    # source in the mass balance of the first segment. The minimum or maximum
                    # depth over the perforations would differ from it in general and would
                    # depend on the direction of the z axis.
                    first_perf_res_id = int(w.perforations[0][1])
                    w.well_head_depth = float(depth[first_perf_res_id])
                    w.well_body_depth = w.well_head_depth
        self.mesh.add_wells_mpfa(ms_well_vector(self.wells), self.P_VAR, g_constant)
        if self.discretizer_name == 'mech_discretizer':
            if self.thermoporoelasticity:
                self.mesh.reverse_and_sort_pme_mech_discretizer()
            else:
                self.mesh.reverse_and_sort_pm_mech_discretizer()
        elif self.discretizer_name == 'pm_discretizer':
            self.mesh.reverse_and_sort_pm()
        # self.mesh.init_grav_coef()
        return 0

    def get_normal_to_bound_face(self, b_id):
        assert self.discretizer_name == 'pm_discretizer'
        cell = self.unstr_discr.bound_face_info_dict[b_id]
        cells = [self.unstr_discr.mat_cells_to_node[pt] for pt in cell.nodes_to_cell]
        cell_id = next(iter(set(cells[0]).intersection(*cells)))
        for face in self.unstr_discr.faces[cell_id].values():
            if face.cell_id1 == face.cell_id2 and face.face_id2 == b_id:
                t_face = (
                    cell.centroid
                    - self.unstr_discr.mat_cell_info_dict[cell_id].centroid
                )
                n = face.n
                if np.inner(t_face, n) < 0:
                    n = -n
                return n

    def init_faces_centers_pm_discretizer(self):
        assert self.discretizer_name == 'pm_discretizer'
        for cell_id in range(self.unstr_discr.mat_cells_tot):
            faces = self.unstr_discr.faces[cell_id]
            fs = face_vector()
            for face_id in range(len(faces)):
                face = faces[face_id]
                fs.append(
                    Face(
                        face.type.value,
                        face.cell_id1,
                        face.cell_id2,
                        face.face_id1,
                        face.face_id2,
                        face.area,
                        list(face.n),
                        list(face.centroid),
                        index_vector(face.pts_id),
                    )
                )
            self.pm.faces.append(fs)
            cell = self.unstr_discr.mat_cell_info_dict[cell_id]
            self.pm.cell_centers.append(
                matrix(list(cell.centroid), cell.centroid.size, 1)
            )

    def set_scheme_pm_discretizer(self, scheme='non_stabilized'):
        assert self.discretizer_name == 'pm_discretizer'
        if scheme == 'stabilized':
            from darts.discretizer.Discretizer import scheme_type

            self.pm.scheme = scheme_type.apply_eigen_splitting_new
            self.pm.min_alpha_stabilization = 0.5
        elif scheme == 'non_stabilized':
            pass
        else:
            print('Error: unsupported scheme', scheme)
            exit(1)

    def write_pm_conn_to_file(self, t_step, path='pm_conn.dat'):
        assert self.discretizer_name == 'pm_discretizer'
        # self.check_positive_negative_sides()
        path = 'pm_conn' + str(t_step) + '.dat'
        block_size = 4
        f = open(path, 'w')
        f.write(str(len(self.pm.cell_m)) + '\n')
        for i, cell_id1 in enumerate(self.pm.cell_m):
            cell_id2 = self.pm.cell_p[i]
            f.write(str(cell_id1) + '\t' + str(cell_id2) + '\n')

            for k in range(block_size):
                row = 'F' + str(k) + f'\t{self.pm.rhs[i * block_size + k]:.5e}'
                for j in range(self.pm.offset[i], self.pm.offset[i + 1]):
                    row += (
                        '\t'
                        + str(self.pm.stencil[j])
                        + '\t['
                        + ', '.join(
                            [
                                f'{self.pm.tran[n]:.5e}'
                                for n in range(
                                    (j * block_size + k) * block_size,
                                    (j * block_size + k + 1) * block_size,
                                )
                            ]
                        )
                        + ']'
                    )
                f.write(row + '\n')
            # Biot
            for k in range(block_size):
                row = 'b' + str(k) + f'\t{self.pm.rhs_biot[i * block_size + k]:.5e}'
                for j in range(self.pm.offset[i], self.pm.offset[i + 1]):
                    row += (
                        '\t'
                        + str(self.pm.stencil[j])
                        + '\t['
                        + ', '.join(
                            [
                                f'{self.pm.tran_biot[n]:.5e}'
                                for n in range(
                                    (j * block_size + k) * block_size,
                                    (j * block_size + k + 1) * block_size,
                                )
                            ]
                        )
                        + ']'
                    )
                f.write(row + '\n')
            # if self.pm.cell_p[i] < self.unstr_discr.mat_cells_tot:
            #     st = np.array(self.pm.stencil[self.pm.offset[i]:self.pm.offset[i+1]],dtype=np.intp)
            #     all_trans_biot = np.array(self.pm.tran_biot)[(self.pm.offset[i] * block_size) * block_size: (self.pm.offset[i + 1] * block_size) * block_size].reshape(self.pm.offset[i + 1] - self.pm.offset[i], block_size, block_size)
            #     sum = np.sum(all_trans_biot, axis=0)
            #     #sum_no_bound = np.sum(all_trans[st < self.unstr_discr.mat_cells_tot], axis=0)
            #     assert((abs(sum[:3,:3]) < 1.E-10).all())
        f.close()

    def add_well(self, well_name: str):
        '''
        Function to create an ms_well object and add it to the list of wells

        :param well_name: Well name
        :type well_name: str
        '''
        well = ms_well()
        well.name = well_name
        well.ms_type = ms_well.MS_Type.EPM

        well.well_transmissibility = 1e5
        well.segment_volume = 0.0785 * 40  # 2.5 * pi * 0.15**2 / 4
        well.well_head_depth = 0
        well.well_body_depth = 0
        # Since segment_volume is hard-coded, well_body_depth will is not used.
        well.segment_depth_increment = 0

        self.wells.append(well)

        return 0

    def get_well(self, well_name: str):
        '''
        Find well by name

        :param well_name: Well name
        :returns: :class:`ms_well` object
        '''
        for w in self.wells:
            if w.name == well_name:
                return w

    def add_perforation(
        self,
        well_name: str,
        res_cell_idx: int,
        well_diameter: float = 0.3048,
        well_index: float = None,
        well_indexD: float = None,
        skin: float = 0.0,
        ms_epm: bool = False,
        verbose: bool = False,
    ):
        '''
        Function to add a perforation to the well

        :param well_name: Name of well to add perforation to
        :type well_name: str
        :param res_cell_idx: Index of reservoir cell to be perforated
        :type res_cell_idx: int
        :param well_diameter: Internal diameter of the wellbore
        :type well_diameter: float
        :param well_index: Well index, default is calculated inside
        :type well_index: float
        :param well_indexD: Thermal well index, default is calculated inside
        :type well_indexD: float
        :param skin: Skin factor
        :type skin: float
        :param ms_epm: Whether the EPM well model uses a separate well segment per perforation or not (a single well segment for all perforations).
        :type ms_epm: bool
        :param verbose: Switch to set verbose level
        :type verbose: bool
        '''
        well = self.get_well(well_name)

        perforations = np.array(well.perforations, dtype=int)
        # res_cell_idx has index=1 in the perforation tuple: (well_block, res_cell_idx, well_index, well_indexD)
        res_indices = perforations[:, 1] if len(well.perforations) > 0 else []
        if res_cell_idx in res_indices:
            print(
                "There are at least 2 wells locating in the same grid block!!! The mesh file should be modified!"
            )
            exit()

        # update wellhead and well body depths
        res_indices = np.append(res_indices, res_cell_idx).astype(
            int
        )  # add current cell to previous perforation list
        # set well depth to the top perforation depth
        well.well_head_depth = np.array(self.mesh.depth, copy=False)[res_indices].min()
        well.well_body_depth = well.well_head_depth

        # The mechanical unstructured reservoir uses self.discr (the C++
        # mech discretizer), which has no calc_equivalent_well_index. Callers must
        # therefore supply well_index explicitly; the thermal well index defaults to
        # zero when not given (only used by thermoporoelastic physics).
        if well_index is None:
            raise ValueError(
                "well_index must be provided for the mechanical unstructured reservoir "
                "(the mech discretizer has no calc_equivalent_well_index)."
            )
        if well_indexD is None:
            well_indexD = 0.0

        assert well_index >= 0
        assert well_indexD >= 0

        # set well segment index (well block) equal to index of perforation layer
        if ms_epm:
            well_block = len(well.perforations)
        else:
            well_block = 0

        well.perforations = well.perforations + [
            (well_block, res_cell_idx, well_index, well_indexD)
        ]

        if verbose:
            print(
                f'Added perforation for well {well.name} to block {res_cell_idx:d} with WI={well_index:f}, WID={well_indexD:f}'
            )
        return

    def get_props_over_output(self, property_array, ith_step, engine):
        if self.discretizer_name == 'mech_discretizer':
            return None
        elif self.discretizer_name == 'pm_discretizer':
            n_vars = 4
            n_dim = 3
            fluxes = np.array(engine.fluxes, copy=False)
            np.array(engine.fluxes_biot, copy=False)
            cell_m = np.array(self.mesh.block_m, copy=False)
            cell_p = np.array(self.mesh.block_p, copy=False)

            # S_eng = vector_matrix(engine.contacts[0].S)
            # frac_prop = property_array[n_vars * self.unstr_discr.mat_cells_tot:n_vars * (self.unstr_discr.mat_cells_tot + self.unstr_discr.frac_cells_tot)].reshape(self.unstr_discr.frac_cells_tot, n_vars)
            # fstress = np.array(engine.contacts[0].fault_stress, copy=False)

            S = np.zeros((n_dim, n_dim))
            frac_data = {}
            # frac_data['tag'] = np.zeros(self.unstr_discr.frac_cells_tot, dtype=np.intp)
            frac_data['f_local'] = np.zeros((self.unstr_discr.output_face_tot, n_dim))

            ref_id = self.unstr_discr.output_face_to_face[0]
            ref_face = self.unstr_discr.faces[ref_id[0]][ref_id[1]]
            S[1:n_dim] = null_space(np.array([ref_face.n])).T
            S[0] = ref_face.n
            for face_id, ids in self.unstr_discr.output_face_to_face.items():
                # cell_id -= self.unstr_discr.mat_cells_tot
                # frac_data['tag'][cell_id] = int(cell.prop_id)
                face = self.unstr_discr.faces[ids[0]][ids[1]]
                sign = np.sign(
                    (
                        self.unstr_discr.mat_cell_info_dict[face.cell_id2].centroid
                        - self.unstr_discr.mat_cell_info_dict[face.cell_id1].centroid
                    ).dot(ref_face.n)
                )
                flux_ids = np.argwhere(
                    np.logical_and(cell_m == face.cell_id1, cell_p == face.cell_id2)
                )[0]
                flux = (
                    sign
                    * fluxes[n_vars * flux_ids[0] : n_vars * flux_ids[0] + n_dim]
                    / face.area
                )

                if len(flux_ids):
                    frac_data['f_local'][face_id] = S.dot(flux)
                else:
                    return 0

            for face_id in range(self.unstr_discr.output_face_tot):
                print(
                    str(face_id + self.unstr_discr.mat_cells_tot)
                    + ' '
                    + str(frac_data['f_local'][face_id][0] * 1.0e5)
                    + ' '
                    + str(frac_data['f_local'][face_id][1] * 1.0e5)
                    + ' '
                    + str(frac_data['f_local'][face_id][2] * 1.0e5)
                )

            return frac_data

    def get_fault_props(self, property_array, ith_step, engine):
        if self.discretizer_name == 'mech_discretizer':
            return None
        elif self.discretizer_name == 'pm_discretizer':
            n_vars = 4
            n_dim = 3
            np.array(engine.fluxes, copy=False)
            np.array(engine.fluxes_biot, copy=False)
            S_eng = vector_matrix(engine.contacts[0].S)
            frac_prop = property_array[
                n_vars * self.unstr_discr.mat_cells_tot : n_vars
                * (self.unstr_discr.mat_cells_tot + self.unstr_discr.frac_cells_tot)
            ].reshape(self.unstr_discr.frac_cells_tot, n_vars)
            fstress = np.array(engine.contacts[0].fault_stress, copy=False)

            frac_data = {}
            # frac_data['tag'] = np.zeros(self.unstr_discr.frac_cells_tot, dtype=np.intp)
            frac_data['g_local'] = np.zeros((self.unstr_discr.frac_cells_tot, n_dim))
            frac_data['f_local'] = np.zeros((self.unstr_discr.frac_cells_tot, n_dim))
            frac_data['mu'] = np.array(engine.contacts[0].mu, copy=False)

            for cell_id, _cell in self.unstr_discr.frac_cell_info_dict.items():
                cell_id -= self.unstr_discr.mat_cells_tot
                # frac_data['tag'][cell_id] = int(cell.prop_id)
                face = self.unstr_discr.faces[cell_id + self.unstr_discr.mat_cells_tot][
                    4
                ]
                S = np.array(S_eng[cell_id].values).reshape((n_dim, n_dim))
                f = fstress[n_dim * cell_id : n_dim * (cell_id + 1)] / face.area
                frac_data['f_local'][cell_id] = S.dot(f)
                frac_data['g_local'][cell_id] = S.dot(frac_prop[cell_id, :n_dim])

            phi = np.array(engine.contacts[0].phi, copy=False)
            # states = phi > 0
            frac_data['phi'] = phi

            return frac_data

    def add_initial_properties(self, cell_data):
        pass

    def write_to_vtk(self, output_directory, ith_step, engine, dt=0.0):
        if self.discretizer_name == 'mech_discretizer':
            self.write_to_vtk_mech_discretizer(output_directory, ith_step, engine, dt)
        elif self.discretizer_name == 'pm_discretizer':
            self.write_to_vtk_pm_discretizer(output_directory, ith_step, engine, dt)
        time = engine.t if ith_step > 0 else 0.0
        self.write_pvd_file(ith_step, time, output_directory)

    def write_to_vtk_mech_discretizer(self, output_directory, ith_step, engine, dt):
        '''
        Class method which writes output of unstructured grid to VTK format
        :param output_directory: directory of output files
        :param property_array: np.array containing all cell properties (N_cells x N_prop)
        :param cell_property: list with property names (visible in ParaView (format strings)
        :param ith_step: integer containing the output step
        :return:
        '''
        assert self.discretizer_name == 'mech_discretizer'

        # First check if output directory already exists:
        if not os.path.exists(output_directory):
            os.makedirs(output_directory)

        # Temporarily store mesh_data in copy:
        Mesh = meshio.read(self.mesh_filename)

        # Allocate empty new cell_data dictionary:
        property_array = np.array(engine.X, copy=False)
        available_matrix_geometries = ['hexahedron', 'wedge', 'tetra']

        # Stresses and velocities
        engine.eval_stresses_and_velocities()
        total_stresses = np.array(engine.total_stresses, copy=False)
        effective_stresses = np.array(engine.effective_stresses, copy=False)
        darcy_velocities = np.array(engine.darcy_velocities, copy=False)

        # Matrix
        geom_id = 0
        Mesh.cells = []
        cell_data = {}
        for ith_geometry in self.mesh_data.cells_dict.keys():
            if ith_geometry in available_matrix_geometries:
                Mesh.cells.append(self.mesh_data.cells[geom_id])
                # Add unknowns to dictionary:
                for i in range(self.n_vars):
                    if self.cell_property[i] not in cell_data:
                        cell_data[self.cell_property[i]] = []
                    cell_data[self.cell_property[i]].append(
                        property_array[i : self.n_vars * self.n_matrix : self.n_vars]
                    )

                # Add post-processed data to dictionary
                if 'velocity' not in cell_data:
                    cell_data['velocity'] = []
                cell_data['velocity'].append(
                    np.zeros((self.n_matrix, 3), dtype=np.float64)
                )
                for i in range(3):
                    cell_data['velocity'][-1][:, i] = darcy_velocities[i::3]
                if 'stress' not in cell_data:
                    cell_data['stress'] = []
                cell_data['stress'].append(
                    np.zeros((self.n_matrix, 6), dtype=np.float64)
                )
                if 'tot_stress' not in cell_data:
                    cell_data['tot_stress'] = []
                cell_data['tot_stress'].append(
                    np.zeros((self.n_matrix, 6), dtype=np.float64)
                )
                for i in range(6):
                    cell_data['stress'][-1][:, i] = effective_stresses[i::6]
                    cell_data['tot_stress'][-1][:, i] = total_stresses[i::6]

            geom_id += 1

        if ith_step == 0:
            self.add_initial_properties(cell_data)

        # Store solution for each time-step:
        mesh = meshio.Mesh(Mesh.points, Mesh.cells, cell_data=cell_data)
        meshio.write(f"{output_directory:s}/solution{ith_step:d}.vtu", mesh)

        print(f'Writing data to VTK file for {ith_step:d}-th reporting step')
        return 0

    def write_to_vtk_pm_discretizer(self, output_directory, ith_step, engine, dt):
        '''
        Class method which writes output of unstructured grid to VTK format
        :param output_directory: directory of output files
        :param property_array: np.array containing all cell properties (N_cells x N_prop)
        :param cell_property: list with property names (visible in ParaView (format strings)
        :param ith_step: integer containing the output step
        :return:
        '''
        assert self.discretizer_name == 'pm_discretizer'

        # First check if output directory already exists:
        if not os.path.exists(output_directory):
            os.makedirs(output_directory)

        # Temporarily store mesh_data in copy:
        Mesh = meshio.read(self.unstr_discr.mesh_file)

        # Allocate empty new cell_data dictionary:
        cell_property = ['u_x', 'u_y', 'u_z', 'p']
        props_num = len(cell_property)
        property_array = np.array(engine.X, copy=False)
        available_matrix_geometries = ['hexahedron', 'wedge', 'tetra']
        available_fracture_geometries = ['quad', 'triangle']

        # if ith_step != 0:
        np.array(engine.fluxes, copy=False)
        # fluxes_n = np.array(physics.engine.fluxes_n, copy=False)
        np.array(engine.fluxes_biot, copy=False)
        # engine_n_vars = physics.engine.get_n_vars()
        # vels = self.reconstruct_velocities(fluxes[physics.engine.P_VAR::engine_n_vars],
        #                                  fluxes_biot[physics.engine.P_VAR::engine_n_vars])
        self.mech_operators.eval_porosities(engine.X, self.mesh.bc)
        self.mech_operators.eval_stresses(
            engine.fluxes,
            engine.fluxes_biot,
            engine.X,
            self.mesh.bc,
            engine.op_vals_arr,
        )
        # else:
        #    self.mech_operators.eval_porosities(physics.engine.X, self.mesh.bc_prev)
        #    self.mech_operators.eval_stresses(physics.engine.X, self.mesh.bc_prev, physics.engine.op_vals_arr)

        dX = np.asarray(engine.dX, copy=False)

        if not hasattr(self, 'displs_initial'):
            self.displs_initial = dict()

        # Matrix
        Mesh.cells = []
        cell_data = {}
        start_geom_cell_id = 0
        for ith_geometry in self.unstr_discr.mesh_data.cells_dict.keys():
            if ith_geometry in available_matrix_geometries:
                Mesh.cells.append(
                    next(
                        cell
                        for cell in self.unstr_discr.mesh_data.cells
                        if cell.type == ith_geometry
                    )
                )
                # Add matrix data to dictionary:
                cell_size = self.unstr_discr.mesh_data.cells_dict[ith_geometry].shape[0]
                for i in range(props_num):
                    if cell_property[i] not in cell_data:
                        cell_data[cell_property[i]] = []

                    if self.cell_property[i] in ['ux', 'uy', 'uz']:
                        if self.cell_property[i] not in self.displs_initial:
                            self.displs_initial[self.cell_property[i]] = property_array[
                                props_num * start_geom_cell_id + i : props_num
                                * (cell_size + start_geom_cell_id) : props_num
                            ]
                        cell_data[cell_property[i]].append(
                            property_array[
                                props_num * start_geom_cell_id + i : props_num
                                * (cell_size + start_geom_cell_id) : props_num
                            ]
                            - self.displs_initial[self.cell_property[i]]
                        )
                    else:
                        cell_data[cell_property[i]].append(
                            property_array[
                                props_num * start_geom_cell_id + i : props_num
                                * (cell_size + start_geom_cell_id) : props_num
                            ]
                        )

                    if self.cell_property[i] == 'p':
                        pressure = cell_data[cell_property[i]][-1]
                        if not hasattr(self, 'pressure_initial'):
                            self.pressure_initial = pressure.copy()

                delta_pressure = pressure - self.pressure_initial
                if 'delta_pressure' not in cell_data:
                    cell_data['delta_pressure'] = []
                cell_data['delta_pressure'].append(
                    np.zeros(self.n_matrix, dtype=np.float64)
                )
                cell_data['delta_pressure'][-1][:] = delta_pressure

                if 'eps_vol' not in cell_data:
                    cell_data['eps_vol'] = []
                if 'porosity' not in cell_data:
                    cell_data['porosity'] = []
                if 'stress' not in cell_data:
                    cell_data['stress'] = []
                if 'tot_stress' not in cell_data:
                    cell_data['tot_stress'] = []

                cell_data['eps_vol'].append(
                    np.array(self.mech_operators.eps_vol, copy=False)
                )
                cell_data['porosity'].append(
                    np.array(self.mech_operators.porosities, copy=False)
                )
                cell_data['stress'].append(np.zeros((cell_size, 6), dtype=np.float64))
                cell_data['tot_stress'].append(
                    np.zeros((cell_size, 6), dtype=np.float64)
                )

                stress = np.array(self.mech_operators.stresses, copy=False)
                total_stress = np.array(self.mech_operators.total_stresses, copy=False)
                for i in range(6):
                    cell_data['stress'][-1][:, i] = stress[
                        6 * start_geom_cell_id + i : 6
                        * (start_geom_cell_id + cell_size) : 6
                    ]
                    cell_data['tot_stress'][-1][:, i] = total_stress[
                        6 * start_geom_cell_id + i : 6
                        * (start_geom_cell_id + cell_size) : 6
                    ]

                if True:  # ith_step == 0:
                    if 'E' not in cell_data:
                        cell_data['E'] = []
                    if 'poisson' not in cell_data:
                        cell_data['poisson'] = []
                    cell_data['E'].append(np.zeros(cell_size, dtype=np.float64))
                    cell_data['poisson'].append(np.zeros(cell_size, dtype=np.float64))
                    # elastic moduli of the region of every cell, NaN for a region without E, nu
                    E = getattr(self.unstr_discr, 'E', {})
                    poisson = getattr(self.unstr_discr, 'nu', {})
                    regions = [
                        cell.prop_id
                        for cell in self.unstr_discr.mat_cell_info_dict.values()
                        if cell.geometry_type == ith_geometry
                    ]
                    cell_data['E'][-1][:] = [E.get(r, np.nan) for r in regions]
                    cell_data['poisson'][-1][:] = [
                        poisson.get(r, np.nan) for r in regions
                    ]

                    if 'eff_stress' not in cell_data:
                        cell_data['eff_stress'] = []
                    cell_data['eff_stress'].append(
                        np.zeros((self.n_matrix, 6), dtype=np.float64)
                    )
                    for j in range(6):
                        cell_data['eff_stress'][-1][:, j] = (
                            np.fabs(cell_data['tot_stress'][-1][:, j]) - pressure
                        )

                    if hasattr(self, 'tot_stress_initial'):
                        if 'delta_tot_stress' not in cell_data:
                            cell_data['delta_tot_stress'] = []
                        cell_data['delta_tot_stress'].append(
                            np.zeros((cell_size, 6), dtype=np.float64)
                        )
                        for j in range(6):
                            cell_data['delta_tot_stress'][-1][:, j] = (
                                total_stress[j::6] - self.tot_stress_initial[j::6]
                            )

                        if 'delta_eff_stress' not in cell_data:
                            cell_data['delta_eff_stress'] = []
                        cell_data['delta_eff_stress'].append(
                            np.zeros((self.n_matrix, 6), dtype=np.float64)
                        )
                        for j in range(6):
                            cell_data['delta_eff_stress'][-1][:, j] = (
                                cell_data['delta_tot_stress'][-1][:, j] - delta_pressure
                            )

                        # compute strain from stress and geomech props
                        # https://en.wikipedia.org/wiki/Hooke%27s_law, In matrix form, Hooke's law for isotropic materials can be written as
                        if 'strain' not in cell_data:
                            cell_data['strain'] = []
                        cell_data['strain'].append(
                            np.zeros((self.n_matrix, 6), dtype=np.float64)
                        )
                        stress = cell_data['delta_eff_stress'][-1]
                        E = cell_data['E'][-1]
                        poisson = cell_data['poisson'][-1]
                        cell_data['strain'][-1][:, 0] = (
                            -(stress[:, 0] - poisson * (stress[:, 1] + stress[:, 2]))
                            / E
                        )
                        cell_data['strain'][-1][:, 1] = (
                            -(stress[:, 1] - poisson * (stress[:, 0] + stress[:, 2]))
                            / E
                        )
                        cell_data['strain'][-1][:, 2] = (
                            -(stress[:, 2] - poisson * (stress[:, 0] + stress[:, 1]))
                            / E
                        )
                        for k in range(3, 6):  # shear part
                            cell_data['strain'][-1][:, k] = (
                                -(2.0 + 2.0 * poisson) * stress[:, k] / E
                            )

                        # compute strain rate
                        if 'strain_rate' not in cell_data:
                            cell_data['strain_rate'] = []
                        cell_data['strain_rate'].append(
                            np.zeros((self.n_matrix, 6), dtype=np.float64)
                        )
                        days2sec = 86400.0
                        if not hasattr(self, 'strain_prev'):
                            cell_data['strain_rate'][-1][:, :] = 0.0
                        else:
                            cell_data['strain_rate'][-1] = (
                                (cell_data['strain'][-1] - self.strain_prev)
                                / dt
                                / days2sec
                            )
                        self.strain_prev = cell_data['strain'][-1]

                # if engine.momentum_inertia > 0.0 and dt != 0:  # dynamic simulation
                if dt != 0:
                    # velocity
                    days2sec = 86400
                    if 'v_x' not in cell_data:
                        cell_data['v_x'] = []
                    if 'v_y' not in cell_data:
                        cell_data['v_y'] = []
                    if 'v_z' not in cell_data:
                        cell_data['v_z'] = []
                    cell_data['v_x'].append(
                        -dX[
                            props_num * start_geom_cell_id : props_num
                            * (cell_size + start_geom_cell_id) : props_num
                        ]
                        / dt
                        / days2sec
                    )
                    cell_data['v_y'].append(
                        -dX[
                            props_num * start_geom_cell_id + 1 : props_num
                            * (cell_size + start_geom_cell_id) : props_num
                        ]
                        / dt
                        / days2sec
                    )
                    cell_data['v_z'].append(
                        -dX[
                            props_num * start_geom_cell_id + 2 : props_num
                            * (cell_size + start_geom_cell_id) : props_num
                        ]
                        / dt
                        / days2sec
                    )
                else:
                    if 'v_x' not in cell_data:
                        cell_data['v_x'] = []
                    if 'v_y' not in cell_data:
                        cell_data['v_y'] = []
                    if 'v_z' not in cell_data:
                        cell_data['v_z'] = []
                    cell_data['v_x'].append(
                        dX[
                            props_num * start_geom_cell_id : props_num
                            * (cell_size + start_geom_cell_id) : props_num
                        ]
                        * 0.0
                    )
                    cell_data['v_y'].append(
                        dX[
                            props_num * start_geom_cell_id + 1 : props_num
                            * (cell_size + start_geom_cell_id) : props_num
                        ]
                        * 0.0
                    )
                    cell_data['v_z'].append(
                        dX[
                            props_num * start_geom_cell_id + 2 : props_num
                            * (cell_size + start_geom_cell_id) : props_num
                        ]
                        * 0.0
                    )

                if 'cell_id' not in cell_data:
                    cell_data['cell_id'] = []
                cell_data['cell_id'].append(
                    np.array(
                        [
                            cell_id
                            for cell_id, cell in self.unstr_discr.mat_cell_info_dict.items()
                            if cell.geometry_type == ith_geometry
                        ],
                        dtype=np.int64,
                    )
                )
                # if ith_step == 0:
                #     cell_data[ith_geometry]['permx'] = self.permx[:]
                #     cell_data[ith_geometry]['permy'] = self.permy[:]
                #     cell_data[ith_geometry]['permz'] = self.permz[:]
                start_geom_cell_id += 1

        # Store solution for each time-step:
        mesh = meshio.Mesh(Mesh.points, Mesh.cells, cell_data=cell_data)
        meshio.write(f"{output_directory:s}/solution{ith_step:d}.vtu", mesh)

        # Faults and boundary surfaces
        if self.unstr_discr.frac_cells_tot > 0 or self.unstr_discr.output_faces_tot > 0:
            geom_id = 0
            Mesh.cells = []
            cell_data = {}
            for ith_geometry in self.unstr_discr.mesh_data.cells_dict.keys():
                if ith_geometry in available_fracture_geometries:
                    # fracture geometry
                    frac_ids = np.argwhere(
                        np.isin(
                            self.unstr_discr.mesh_data.cell_data['gmsh:physical'][
                                geom_id
                            ],
                            self.unstr_discr.physical_tags['fracture'],
                        )
                    )[:, 0]
                    if len(frac_ids):
                        Mesh.cells.append(
                            meshio.CellBlock(
                                ith_geometry,
                                data=self.unstr_discr.mesh_data.cells[geom_id].data[
                                    frac_ids
                                ],
                            )
                        )
                        data = property_array[
                            4 * self.unstr_discr.mat_cells_tot : 4
                            * (
                                self.unstr_discr.mat_cells_tot
                                + self.unstr_discr.frac_cells_tot
                            )
                        ].reshape(self.unstr_discr.frac_cells_tot, 4)
                        for i in range(props_num):
                            if cell_property[i] not in cell_data:
                                cell_data[cell_property[i]] = []
                            cell_data[cell_property[i]].append(data[:, i])

                    # output geometry
                    out_ids = np.argwhere(
                        np.isin(
                            self.unstr_discr.mesh_data.cell_data['gmsh:physical'][
                                geom_id
                            ],
                            self.unstr_discr.physical_tags['output'],
                        )
                    )[:, 0]
                    if len(out_ids):
                        Mesh.cells.append(
                            meshio.CellBlock(
                                ith_geometry,
                                data=self.unstr_discr.mesh_data.cells[geom_id].data[
                                    out_ids
                                ],
                            )
                        )

                geom_id += 1
            # faults output
            if self.unstr_discr.frac_cells_tot > 0:
                # self.write_fault_props(output_directory, property_array, ith_step, engine)
                frac_data = self.get_fault_props(property_array, ith_step, engine)
                for key, val in frac_data.items():
                    if key not in cell_data:
                        cell_data[key] = []
                    cell_data[key].append(val)
            # boundary surfaces output
            if self.unstr_discr.output_faces_tot > 0:
                out_data = self.get_props_over_output(property_array, ith_step, engine)
                for key, val in out_data.items():
                    if key not in cell_data:
                        cell_data[key] = []
                    cell_data[key].append(val)

            # Store solution for each time-step:
            mesh = meshio.Mesh(Mesh.points, Mesh.cells, cell_data=cell_data)
            meshio.write(f"{output_directory:s}/solution_fault{ith_step:d}.vtu", mesh)

        print(f'Writing data to VTK file for {ith_step:d}-th reporting step')

        if not hasattr(self, 'tot_stress_initial'):
            self.tot_stress_initial = total_stress.copy()

        return 0

    def write_pvd_file(self, ith_step, time, output_directory):
        # write *.pvd file for matrix and *.pvd file for faults if there are some
        if not hasattr(self, 'matpvd_doc'):  # do just once, at the first call
            self.matpvd_doc = xml.dom.minidom.parseString("<VTKFile/>")
            self.matpvd_root = self.matpvd_doc.documentElement
            self.matpvd_root.setAttribute("type", "Collection")
            self.matpvd_root.setAttribute("version", "0.1")
            self.matpvd_collection = self.matpvd_doc.createElement("Collection")

            self.faultpvd_doc = xml.dom.minidom.parseString("<VTKFile/>")
            self.faultpvd_root = self.faultpvd_doc.documentElement
            self.faultpvd_root.setAttribute("type", "Collection")
            self.faultpvd_root.setAttribute("version", "0.1")
            self.faultpvd_collection = self.faultpvd_doc.createElement("Collection")

        # matrix
        snap = self.matpvd_doc.createElement("DataSet")
        snap.setAttribute("timestep", str(time))
        snap.setAttribute("file", f'solution{ith_step:d}.vtu')
        self.matpvd_collection.appendChild(snap)
        root = self.matpvd_root
        root.appendChild(self.matpvd_collection)
        self.matpvd_doc.writexml(
            open(str(output_directory) + '/solution.pvd', 'w'),
            indent="  ",
            addindent="  ",
            newl='\n',
        )

        # faults or boundary surfaces
        faults = False
        if self.discretizer_name == 'pm_discretizer':
            if (
                self.unstr_discr.frac_cells_tot > 0
                or self.unstr_discr.output_faces_tot > 0
            ):
                faults = True

        if faults:
            snap = self.faultpvd_doc.createElement("DataSet")
            snap.setAttribute("timestep", str(time))
            snap.setAttribute("file", f'solution_fault{ith_step:d}.vtu')
            self.faultpvd_collection.appendChild(snap)
            root = self.faultpvd_root
            root.appendChild(self.faultpvd_collection)
            self.faultpvd_doc.writexml(
                open(str(output_directory) + '/solution_fault.pvd', 'w'),
                indent="  ",
                addindent="  ",
                newl='\n',
            )

    def get_parametrized_fault_props(self):
        ref_id = next(iter(self.unstr_discr.frac_cell_info_dict))
        tags = np.array(
            [cell.prop_id for cell in self.unstr_discr.frac_cell_info_dict.values()]
        )
        tag_ids = {}
        t0 = {}
        coords = {}
        z_coords = {}
        for tag in self.unstr_discr.physical_tags['fracture']:
            ids = np.argwhere(tags == tag)[:, 0]
            tag_ids[tag] = ref_id + ids
            n0 = self.unstr_discr.faces[ref_id + ids[0]][4].n[:2]
            t0[tag] = np.identity(2) - np.outer(n0, n0)
            coords[tag] = np.array(
                [self.unstr_discr.frac_cell_info_dict[i].centroid for i in tag_ids[tag]]
            )
            z_coords[tag] = np.unique(coords[tag][:, 2])

        def dist_sort_key(id):
            c_ref = self.unstr_discr.frac_cell_info_dict[
                list(self.unstr_discr.frac_cell_info_dict.keys())[0]
            ].centroid
            c = self.unstr_discr.frac_cell_info_dict[id].centroid
            return (c[0] - c_ref[0]) ** 2 + (c[1] - c_ref[1]) ** 2

        def eval_frac_proj(tag, coords):
            c_ref = self.unstr_discr.frac_cell_info_dict[
                list(self.unstr_discr.frac_cell_info_dict.keys())[0]
            ].centroid
            coords1 = np.copy(coords)
            coords1[0] -= c_ref[0]
            coords1[1] -= c_ref[1]
            return np.linalg.norm(t0[tag].dot(coords1), axis=0)

        output_layers = 1
        output_var_num = {
            tag: int(output_layers * inds.size / z_coords[tag].size)
            for tag, inds in tag_ids.items()
        }
        len(self.unstr_discr.physical_tags['fracture'])

        s = {tag: np.zeros(num) for tag, num in output_var_num.items()}
        # gap = np.zeros( (output_var_num, 3) )
        # Ftan = np.zeros( (output_var_num, 3) )
        # Fnorm = np.zeros( output_var_num )
        inds = {
            tag: np.zeros((output_layers, num), dtype=np.int64)
            for tag, num in output_var_num.items()
        }
        s_ref_prev = 0
        for tag, ids in tag_ids.items():
            counter = 0
            for index, z in enumerate(z_coords[tag][:output_layers]):
                z_inds = list(
                    ids[
                        np.argwhere(
                            np.logical_and(
                                coords[tag][:, 2] > z - 1.0e-5,
                                coords[tag][:, 2] < z + 1.0e-5,
                            )
                        )[:, 0]
                    ]
                )
                z_inds.sort(key=dist_sort_key)
                pts = self.unstr_discr.frac_cell_info_dict[
                    z_inds[0]
                ].coord_nodes_to_cell
                s_ref = np.min(eval_frac_proj(tag, pts[:, :2].T))
                inds[tag][index] = np.array(z_inds) - ref_id
                for id in z_inds:
                    c = self.unstr_discr.frac_cell_info_dict[id].centroid[:2]
                    s[tag][counter] = eval_frac_proj(tag, c) - s_ref + s_ref_prev
                    # gap[counter] = g[id - ref_id]
                    # Ftan[counter] = Ft[id - ref_id]
                    # Fnorm[counter] = Fn[id - ref_id]
                    counter += 1
                pts = self.unstr_discr.frac_cell_info_dict[
                    z_inds[-1]
                ].coord_nodes_to_cell
                s_ref_prev += np.max(eval_frac_proj(tag, pts[:, :2].T)) - s_ref
        z_output = {tag: z[:output_layers] for tag, z in z_coords.items()}
        return s, z_output, inds  # gap, Ftan, Fnorm

    def write_fault_props(self, output_directory, property_array, ith_step, engine):
        from matplotlib import pyplot as plt

        n_vars = 4
        n_dim = 3
        np.array(engine.fluxes, copy=False)
        np.array(engine.fluxes_biot, copy=False)
        s, z_coords, inds = self.get_parametrized_fault_props()
        x = property_array.reshape(int(property_array.size / n_vars), n_vars)[
            self.unstr_discr.mat_cells_tot : self.unstr_discr.mat_cells_tot
            + self.unstr_discr.frac_cells_tot
        ]
        g = {}
        glocal = {}
        flocal = {}
        mu = {}
        for tag, ids in inds.items():
            if ids.size * z_coords[tag].size < self.unstr_discr.frac_cells_tot:
                return 0

            g[tag] = np.array(x[ids[0], :n_dim])
            glocal[tag] = np.zeros((len(ids[0]), 3))
            flocal[tag] = np.zeros((len(ids[0]), 3))
            S_eng = vector_matrix(engine.contacts[0].S)
            mu[tag] = np.array(engine.contacts[0].mu, copy=False)
            fstress = np.array(engine.contacts[0].fault_stress, copy=False)
            for i, id in enumerate(ids[0]):
                face = self.unstr_discr.faces[id + self.unstr_discr.mat_cells_tot][4]
                S = np.array(S_eng[id].values).reshape((n_dim, n_dim))
                flocal[tag][i] = S.dot(
                    fstress[n_dim * id : n_dim * (id + 1)] / face.area
                )
                # n = self.unstr_discr.faces[self.unstr_discr.mat_cells_tot][max(self.unstr_discr.faces[self.unstr_discr.mat_cells_tot].keys())].n
                # S = np.zeros((n_dim, n_dim))
                # S[:n_dim - 1] = null_space(np.array([-n])).T
                # S[n_dim - 1] = -n
                glocal[tag][i] = S.dot(g[tag][i])

            # if ith_step == 0:
            self.fig, self.ax = plt.subplots(nrows=2, sharex=True, figsize=(12, 10))
            self.ax0 = self.ax[0].twinx()
            self.ax1 = self.ax[1].twinx()
            self.ax11 = self.ax[1].twinx()
            # self.ax[0].set_ylabel(r'normal gap, $g_N$')
            self.ax[0].set_ylabel(r'friction coefficient, $\mu$')
            self.ax0.set_ylabel(r'slip, $g_T$')
            self.ax[1].set_ylabel(r'normal traction, $F_N$')
            self.ax1.set_ylabel(r'tangential traction, $F_T$')
            self.ax[1].set_xlabel('distance')
            # self.ax1.set_ylabel('distance along fault')

            phi = np.array(engine.contacts[0].phi, copy=False)
            states = phi > 0
            for tag, s_cur in s.items():
                Fn = flocal[tag][:, 0]
                Ft = flocal[tag][:, 1]
                # self.ax[0].plot(s_cur, glocal[tag][:,0], color='b', linestyle='-', marker='o', label=str(tag) + r': $g_N$')
                if (mu[tag] != 0.0).all() and (Fn != 0.0).all():
                    self.ax[0].plot(
                        s_cur,
                        mu[tag],
                        color='b',
                        linestyle='-',
                        marker='o',
                        label=str(tag) + r': $\mu$',
                    )
                    self.ax[0].plot(
                        s_cur,
                        Ft / Fn,
                        color='r',
                        linestyle='--',
                        marker='o',
                        label=str(tag) + r': $\mu * SCU$',
                    )
                self.ax0.plot(
                    s_cur,
                    -glocal[tag][:, 1],
                    color='r',
                    linestyle='-',
                    marker='o',
                    label=str(tag) + r': $g_T$',
                )
                self.ax[1].plot(
                    s_cur,
                    Fn,
                    color='b',
                    linestyle='-',
                    marker='o',
                    label=str(tag) + r': $F_N$',
                )
                self.ax1.plot(
                    s_cur,
                    Ft,
                    color='r',
                    linestyle='-',
                    marker='o',
                    label=str(tag) + r': $F_T$',
                )
                self.ax11.plot(
                    s_cur, states[ids[0]], color='g', linestyle=':', marker='x'
                )
                if states[ids[0]][0] == 0:
                    self.ax11.text(0, 0, 'STUCK', fontsize=15)
                elif states[ids[0]][0] == 1:
                    self.ax11.text(0, 1, 'SLIP', fontsize=15)

                np.savetxt(
                    output_directory
                    + '/fault_step_'
                    + str(ith_step)
                    + '_tag_'
                    + str(tag)
                    + ".txt",
                    np.c_[
                        s_cur,
                        glocal[tag][:, 0],
                        glocal[tag][:, 1],
                        glocal[tag][:, 2],
                        Fn,
                        Ft,
                        mu[tag],
                    ],
                )

            self.ax[0].grid(axis='x')
            self.ax[1].grid(axis='x')
            self.ax0.grid(axis='y')
            self.ax1.grid(axis='y')
            self.ax[0].legend(loc='upper left')
            self.ax0.legend(loc='upper right')
            self.ax[1].legend(loc='upper left')
            self.ax1.legend(loc='upper right')
            if mu[tag].min() != mu[tag].max():
                self.ax[0].set_ylim([0.98 * mu[tag].min(), 1.02 * mu[tag].max()])
            else:
                self.ax[0].set_ylim([0.0, 1.0])
            # self.ax0.set_ylim([-0.0002, 0.0006])
            # self.ax[1].set_ylim([19, 21])
            # self.ax1.set_ylim([-0.1, 0.1])
            self.ax11.get_yaxis().set_visible(False)

            self.fig.tight_layout()
            self.fig.savefig(output_directory + '/fig_' + str(ith_step) + '.png')
            plt.close(self.fig)

    def get_frac_apers(self, idata: InputData):
        '''
        :param idata: InputData
        :return: numpy array of fracture apertures, size = number of fractures; None if no fractures
        '''
        frac_apers = None
        if hasattr(idata.other, 'frac_apers'):
            if np.isscalar(idata.other.frac_apers):  # one value for all fractures
                frac_apers = idata.other.frac_apers * np.ones(
                    self.unstr_discr.frac_cells_tot
                )
            else:  # if already an array (each fracture has its aperture)
                frac_apers = idata.other.frac_apers
        return frac_apers

    def _append_frac_properties(self, idata: InputData):
        '''
        Append fracture-cell entries to the mech discretizer property vectors (perms/biots/stfs).
        Must run before gradient reconstruction (perms are read for MAT_FRAC connections).
        '''
        if self.discretizer_name != 'mech_discretizer' or self.n_fracs == 0:
            return
        frac_range = self.discr_mesh.region_ranges[elem_loc.FRACTURE]
        biot_frac = (
            idata.rock.biot if np.isscalar(idata.rock.biot) else idata.rock.biot[0]
        )
        perm_frac = idata.other.perm_frac
        for _frac_id in range(frac_range[0], frac_range[1]):
            self.discr.perms.append(disc_matrix33(perm_frac))  # isotropic
            self.discr.biots.append(disc_matrix33(biot_frac))
            self.discr.stfs.append(
                disc_stiffness(0.0, 0.0)
            )  # unused (matrix stiffness drives the fault)
            if self.thermoporoelasticity:
                # give the fault a real heat conductivity (matrix value) so it conducts heat across
                # itself and its temperature DOF is constrained (a zero-conductivity fault leaves the
                # fault-cell energy row singular -> the thermal contact solve blows up). Thermal
                # expansion of the thin fault is left at zero (no fault thermal-stress term yet).
                kcond = idata.rock.thermal_conductivity
                kcond = kcond if np.isscalar(kcond) else kcond[0]
                self.discr.heat_conductions.append(disc_matrix33(kcond))
                self.discr.thermal_expansions.append(disc_matrix33(0.0))

    def init_fractures(self, idata: InputData):
        '''
        Initializes fractures in the unstructured discretizer:
        1.Appends data to: self.pm.cell_centers, self.pm.frac_apers, self.pm.faces, self.mesh.fault_normals, self.pm.perms
        self.pm.biots, self.p_init
        2. Initialize contacts
        :param idata: InputData (frac apertures, perm, biot, initial_pressure)
        :return:
        '''
        if self.discretizer_name == 'pm_discretizer':
            frac_apers = self.get_frac_apers(idata)  # pm path uses unstr_discr
            # fracture
            for frac_id in range(
                self.unstr_discr.mat_cells_tot,
                self.unstr_discr.mat_cells_tot + self.unstr_discr.frac_cells_tot,
            ):
                frac = self.unstr_discr.frac_cell_info_dict[frac_id]
                faces = self.unstr_discr.faces[frac_id]
                self.pm.cell_centers.append(
                    matrix(list(frac.centroid), frac.centroid.size, 1)
                )
                self.pm.frac_apers.append(
                    frac_apers[frac_id - self.unstr_discr.mat_cells_tot]
                )
                fs = face_vector()
                for face_id, face in faces.items():
                    face = faces[face_id]
                    fs.append(
                        Face(
                            face.type.value,
                            face.cell_id1,
                            face.cell_id2,
                            face.face_id1,
                            face.face_id2,
                            face.area,
                            list(face.n),
                            list(face.centroid),
                        )
                    )
                self.pm.faces.append(fs)

                face1 = faces[4]
                faces[5]
                self.mesh.fault_normals.append(face1.n[0])
                self.mesh.fault_normals.append(face1.n[1])
                self.mesh.fault_normals.append(face1.n[2])
                # Local basis
                S = np.zeros((self.n_dim, self.n_dim))
                S[: self.n_dim - 1] = null_space(np.array([face1.n])).T
                S[self.n_dim - 1] = face1.n
                Sinv = np.linalg.inv(S)
                K = np.zeros((self.n_dim, self.n_dim))
                for i in range(self.n_dim):
                    K[i, i] = idata.other.perm_frac
                K = Sinv.dot(K).dot(S)
                self.pm.perms.append(engine_matrix33(list(K.flatten())))
                self.pm.biots.append(engine_matrix33(idata.rock.biot))

                if not np.isscalar(self.p_init):
                    self.p_init[frac_id] = idata.initial.initial_pressure

            # contact
            self.ref_contact_cells = np.zeros(
                self.unstr_discr.frac_cells_tot, dtype=np.intc
            )
            self.contacts = contact_vector()
            for tag in self.unstr_discr.physical_tags['fracture']:
                con = contact()
                con.f_scale = 1.0e8  # multiplier for penalty parameter
                cell_ids = [
                    cell_id
                    for cell_id, cell in self.unstr_discr.frac_cell_info_dict.items()
                    if cell.prop_id == tag
                ]

                self.ref_contact_cells[
                    np.array(cell_ids, dtype=np.intp) - self.unstr_discr.mat_cells_tot
                ] = cell_ids[0]
                con.fault_tag = tag
                con.cell_ids = index_vector(cell_ids)

                con.friction_criterion = critical_stress.BIOT
                fric_coef = idata.other.friction * np.ones(len(cell_ids))
                con.mu0 = value_vector(fric_coef)
                con.mu = con.mu0

                self.contacts.append(con)
        elif self.discretizer_name == 'mech_discretizer':
            if self.n_fracs == 0:
                return

            frac_range = self.discr_mesh.region_ranges[elem_loc.FRACTURE]
            n_fracs = frac_range[1] - frac_range[0]
            # fracture-cell perms/biots/stfs are appended earlier (see _append_frac_properties)

            # reference fracture cell per fault (defines the gap sign convention); single fault here
            self.ref_contact_cells = np.full(n_fracs, frac_range[0], dtype=np.intc)
            self.discr.ref_contact_ids = index_vector(self.ref_contact_cells)

            # copy the per-fracture fault normals computed by the discretizer into conn_mesh
            # (the contact object reads mesh.fault_normals)
            self.mesh.fault_normals = value_vector(
                np.array(self.discr.fault_normals, copy=True)
            )

            # per-fracture fault face areas, from the matrix-fracture connections (the fault face
            # itself): the Terzaghi traction turns the fault pressure into a force with them, and
            # the slip area is reported with them. The fracture-cell volume does not give them, as
            # its thickness is not the aperture the python side knows.
            areas = np.zeros(n_fracs)
            for conn in self.discr_mesh.conns:
                for f, m in (
                    (conn.elem_id1, conn.elem_id2),
                    (conn.elem_id2, conn.elem_id1),
                ):
                    if frac_range[0] <= f < frac_range[1] and m < self.n_matrix:
                        areas[f - frac_range[0]] = conn.area
            assert np.all(areas > 0.0), 'fracture cells without a matrix neighbour'
            self.mesh.fault_areas = value_vector(areas)

            # build one contact object per fault tag
            self.contacts = contact_vector()
            E_rock = idata.rock.E if np.isscalar(idata.rock.E) else idata.rock.E[0]
            nu_rock = idata.rock.nu if np.isscalar(idata.rock.nu) else idata.rock.nu[0]
            lam_r, mu_r = get_lambda_mu(E_rock, nu_rock)
            young_rock = mu_r * (3 * lam_r + 2 * mu_r) / (lam_r + mu_r)
            for tag in self.domain_tags[elem_loc.FRACTURE]:
                con = contact()
                con.f_scale = 1.0e8
                cell_ids = [
                    c
                    for c in range(frac_range[0], frac_range[1])
                    if self.tags[c] == tag
                ]
                con.fault_tag = tag
                con.cell_ids = index_vector(cell_ids)
                con.friction_criterion = critical_stress.BIOT
                con.mu0 = value_vector(idata.other.friction * np.ones(len(cell_ids)))
                con.mu = con.mu0
                con.mu_rock = value_vector(mu_r * np.ones(len(cell_ids)))
                con.young_rock = value_vector(young_rock * np.ones(len(cell_ids)))
                self.contacts.append(con)

    def calc_slip_areas(self, engine):
        '''
        Calculates the ratio of slip area to the total fracture area and returns a list of these ratios for each fracture
        :param engine:
        :return:
        '''
        slip_areas = []
        if self.discretizer_name == 'pm_discretizer':
            full_area = 0.0
            slip_area = 0.0
            for contact in engine.contacts:
                cell_ids = np.array(contact.cell_ids, copy=True)
                for i in range(cell_ids.size):
                    # fracture-fracture connections are the first in the list, so take the latest that will be fracture to matrix connection
                    faces = self.unstr_discr.faces[cell_ids[i]]
                    curr_area = faces[len(faces) - 1].area
                    if contact.states[i] == contact_state.SLIP:
                        slip_area += curr_area
                    full_area += curr_area
                slip_areas.append(slip_area / full_area)
        elif self.discretizer_name == 'mech_discretizer':
            frac_range = self.discr_mesh.region_ranges[elem_loc.FRACTURE]
            fault_areas = np.array(self.mesh.fault_areas, copy=False)
            for contact in engine.contacts:
                cell_ids = np.array(contact.cell_ids, copy=True)
                slip_area = 0.0
                full_area = 0.0
                for i in range(cell_ids.size):
                    area = fault_areas[cell_ids[i] - frac_range[0]]
                    if contact.states[i] == contact_state.SLIP:
                        slip_area += area
                    full_area += area
                slip_areas.append(slip_area / full_area)
        return slip_areas
