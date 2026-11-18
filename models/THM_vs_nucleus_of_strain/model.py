import os
from scipy.interpolate import interp1d
import numpy as np
from darts.physics.base.property_container import PropertyContainer
from darts.physics.properties.density import DensityBasic
from darts.engines import well_control_iface
from darts.models.thmc_model import THMCModel
from darts.engines import sim_params
from darts.engines import contact_solver, contact_state, friction, critical_stress, normal_condition, value_vector, sd_props
from darts.nonlinear_solvers import MechanicsNewtonSolver
from darts.physics.base.initialize import Initialize
from darts.physics.properties.viscosity import MaoDuan2009
from darts.tools.logging import fmt

from reservoir import UnstructReservoirCustom

class MaoDuan2009Shifted(MaoDuan2009):
    """MaoDuan2009 viscosity driven by the model's relative temperature scale.

    MaoDuan2009 requires ABSOLUTE temperature in Kelvin, but this model runs on a
    relative temperature scale with baseline 0 (OBL range -50..50). This wrapper maps
    the model baseline T=0 to t_abs0 (default 373.15 K), so MaoDuan2009 always sees a
    physical absolute temperature (~323..423 K over the OBL range) and returns a
    positive viscosity instead of the negative values that previously stalled the well
    residual. See set_input_data() t_ref note.
    """
    def __init__(self, components, t_abs0=373.15, ions=None, combined_ions=None):
        super().__init__(components, ions, combined_ions)
        self.t_abs0 = t_abs0

    def evaluate(self, pressure, temperature, x, rho):
        return super().evaluate(pressure, temperature + self.t_abs0, x, rho)


class DensityBasicTdep(DensityBasic):
    """DensityBasic + linear thermal expansion.
    rho(p,T) = dens0 * (1 + compr*(p - p0) - thermal_expn*(T - t0))
    Unlike MaoDuan2009/Spivey2004, it does NOT need absolute Kelvin: t0 is the
    model's baseline temperature (this model uses a relative scale with baseline 0),
    so it stays well-behaved over the operating range and converges.
    """
    def __init__(self, dens0, compr=0.0, p0=1.0, thermal_expn=0.0, t0=0.0):
        super().__init__(dens0, compr, p0)
        self.thermal_expn = thermal_expn
        self.t0 = t0

    def evaluate(self, pressure, temperature: float = None, x: list = None):
        rho = super().evaluate(pressure, temperature, x)
        if temperature is not None and self.thermal_expn != 0.0:
            rho *= (1.0 - self.thermal_expn * (temperature - self.t0))
        return rho

def perforation_interval(centroids, candidate_ids, x, y, cell_lateral_size):
    """
    Depth range of the reservoir at a well, derived from the mesh.

    Takes the eligible cells standing over each other at the well's location - those
    within one cell width of the nearest one laterally - and returns the depth span
    of their centres. A width, rather than a fixed number of cells, is what makes
    this independent of how finely the layer is divided vertically: a column of 8
    cells and a column of 30 both come out whole.

    For a flat layer this reproduces rsv_top..rsv_bottom. Where a fault juxtaposes
    the layer (homog, heter, ...), each well gets the interval of its own side.

    :param centroids: (n, 3) cell centres.
    :param candidate_ids: indices of the cells a perforation may land in.
    :param x, y: well location.
    :param cell_lateral_size: lateral size of a cell at the well [m], from the mesh.
    :return: (z_top, z_bottom) of the eligible cells at the well.
    """
    lateral = np.hypot(centroids[candidate_ids, 0] - x, centroids[candidate_ids, 1] - y)
    radius = lateral.min() + cell_lateral_size
    z = centroids[candidate_ids[lateral <= radius], 2]
    return float(z.min()), float(z.max())


class ContactNewtonSolver(MechanicsNewtonSolver):
    """Mechanics Newton driver for the fault-contact runs.

    The third residual component is the larger of the thermal residual dev_e and the contact-gap
    residual dev_g. The return mapping often ends in a small stick/slip limit cycle whose
    displacement residual plateaus at a level set by the initial residual of the timestep, so
    dev_u is also accepted after six orders of reduction within the timestep. The gap residual
    (scaled penalty rows) has its own tolerance: near zero slip increments the slip direction of
    the return mapping flips, which keeps it from settling much below 1e-5.
    """
    _dev_u_0 = None  # displacement residual at the first iteration of the timestep
    gap_tolerance = 1e-4

    def run_timestep(self, dt, t, verbose=None):
        self._dev_u_0 = None
        return super().run_timestep(dt, t, verbose)

    def compute_mech_residual(self):
        engine = self.engine
        res = engine.calc_newton_dev()
        engine.dev_p = res[0]
        engine.dev_u = res[1]
        # mech engines return [mass, momentum, energy, gap]; nan where a component is absent
        finite = lambda v: v if v == v else 0.0
        dev_e = finite(res[2]) if len(res) > 3 else 0.0
        dev_g = finite(res[-1]) if len(res) > 2 else 0.0
        if self.model.reservoir.thermoporoelasticity:
            engine.dev_e = dev_e
        engine.dev_g = dev_g

        dev_u = res[1]
        if self._dev_u_0 is None:
            self._dev_u_0 = dev_u
        # rescaled so that the base test dev_u < tol becomes dev_u < max(tol, 1e-6 * dev_u_0)
        tol = self.spec.tolerance
        dev_u *= tol / max(tol, 1e-6 * self._dev_u_0)
        self._raw = (res[0], res[1], dev_e, dev_g)
        # rescaled so that the base test dev_g < tol becomes dev_g < gap_tolerance
        return res[0], dev_u, max(dev_e, dev_g * tol / self.gap_tolerance)

    def on_mech_iteration(self, i, dev_p, dev_u, dev_third, well_residual):
        dev_p, dev_u, dev_e, dev_g = self._raw
        slip = [sum(1 for s in c.states if s == contact_state.SLIP) for c in self.engine.contacts]
        print(f"{i}: rp = {dev_p:.3e}\tru = {dev_u:.3e}\tre = {dev_e:.3e}\trg = {dev_g:.3e}"
              f"\trwell = {well_residual:.3e}\tslip cells = {slip}")


class Model(THMCModel):
    def __init__(self, model_folder, idata=None,
                 decouple_geomech=False, generate_mesh=False, dummy='no',
                 solver_type='by_env_var', cache_discretization=None):
        '''
        :param model_folder: case name (see set_case.set_input_data)
        :param idata: input data of the case; built from model_folder when None. The physics and
            the wells come from it (idata.other.physics_type, idata.other.wells_type).
        '''
        self.model_folder = model_folder
        self.idata_in = idata
        # reuse the discretization of an earlier run with the same input, see
        # UnstructReservoirCustom.discretization_cache_key; None: idata.other.cache_discretization
        # (off by default, see cases/base.py)
        self.cache_discretization = cache_discretization
        self.discretizer_name = 'mech_discretizer'
        self.decouple_geomech = decouple_geomech
        self.generate_mesh = generate_mesh
        self.solver_type = solver_type  # 'superlu', 'fs_cpr', 'by_env_var'

        if dummy == 'yes':  # save time for proxy run
            return
        # call base class constructor
        super().__init__()


    def set_solver(self):
        # Open-source FS-CPR by default (mech_discretizer / engine_super_elastic_cpu).
        # The spec drives _apply_solver in the open-source build; in the proprietary
        # build it is ignored and the engine factory uses params.linear_type
        # (bos_fs_cpr).
        if getattr(self.idata.other, 'contact', False):
            self.set_solver_contact()
            return
        from darts.linear_solvers.specs import FSCPRSolverSpec, GMRESSolverSpec
        mesh = self.reservoir.mesh
        n_res_blks = mesh.n_res_blocks
        n_matrix = getattr(self.reservoir, 'n_matrix', n_res_blks)
        n_fracs_mesh = getattr(self.reservoir, 'n_fracs', 0)
        fs_cpr = FSCPRSolverSpec(
            force_amg_asymmetric=True,
            n_res=n_matrix + n_fracs_mesh,
            n_fracs=0,
            n_wells=mesh.n_blocks - n_res_blks,
        )
        # Single solver declaration: the spec drives _apply_solver on the open-source
        # CPU build; on the proprietary build _apply_solver applies
        # proprietary_linear_type (bos_fs_cpr) to params.linear_type. No model-level
        # params.linear_type needed (its open-source value was the engine default).
        # Pre-!280 this model solved at tolerance_linear=1e-8 / max_i_linear=5000.
        # The spec owns those parameters now, so it must carry the same values.
        # The spec is set here, before super().set_solver() below, so the platform
        # default is never materialized.
        self.linear_solver.spec = GMRESSolverSpec(prec=fs_cpr, tolerance=1e-6, max_iterations=200, restart=50,
                                  proprietary_linear_type=sim_params.cpu_gmres_fs_cpr)
        super().set_solver()
        self.ts_control.dt_first = 0.01
        self.ts_control.dt_mult = 8
        self.ts_control.dt_max = 5
        self.nonlinear_solver.spec.tolerance = 1e-6
        self.params.tolerance_linear = self.linear_solver.spec.tolerance
        self.params.max_i_linear = self.linear_solver.spec.max_iterations
        self.nonlinear_solver.spec.max_iterations = 20
        self.nonlinear_solver.spec.on_linear_nonconvergence = "cut"

    def set_solver_contact(self):
        # CONTACT_LINEAR selects the linear solver of the contact runs:
        #   superlu (default): direct solve, THMCModel default for mech_discretizer;
        #   pardiso: MKL Pardiso direct solve (optional pypardiso dependency), needed for the 3D
        #     meshes, which SuperLU is too slow to factorize;
        #   fs_cpr: GMRES with FS-CPR in its FS_UPG form, which eliminates the gap unknowns of the
        #     fault cells into the displacement AMG stage.
        contact_linear = os.environ.get('CONTACT_LINEAR', 'superlu')
        if contact_linear == 'pardiso':
            from darts.linear_solvers.specs import PardisoSolverSpec
            self.linear_solver.spec = PardisoSolverSpec()
        elif contact_linear == 'fs_cpr':
            from darts.linear_solvers.specs import FSCPRSolverSpec, GMRESSolverSpec
            mesh = self.reservoir.mesh
            n_fracs = self.reservoir.n_fracs
            fs_cpr = FSCPRSolverSpec(
                force_amg_asymmetric=True,
                n_res=mesh.n_res_blocks - n_fracs,
                n_fracs=n_fracs,
                n_wells=mesh.n_blocks - mesh.n_res_blocks,
                gap_sweeps=int(os.environ.get('CONTACT_GAP_SWEEPS', '1')),
            )
            self.linear_solver.spec = GMRESSolverSpec(prec=fs_cpr, tolerance=1e-6, max_iterations=200,
                                                      restart=50)
        super().set_solver()
        self.ts_control.dt_first = 0.01
        self.ts_control.dt_mult = 8
        self.ts_control.dt_max = 5
        spec = self.nonlinear_solver.spec
        spec.tolerance = 1e-6
        spec.max_iterations = 60
        spec.on_linear_nonconvergence = "cut"
        self.nonlinear_solver = ContactNewtonSolver(spec)
        self.nonlinear_solver.bind(self)

    def setup_contact(self):
        """Static Coulomb friction on the fault, solved by return mapping; call after init().

        The slip criterion is Terzaghi's, tau <= mu (sigma_n - p) with the full fault pressure, as
        in the fault post-processing (fault.py). The BIOT criterion would take the matrix Biot
        effective traction instead, sigma_n - biot * p.
        """
        engine = self.physics.engine
        engine.contact_solver = contact_solver.RETURN_MAPPING
        # the penalty rows of the gap equations are orders of magnitude above the momentum rows
        engine.scale_rows = True
        # only the gap rows (fault cells' displacement rows) are equilibrated: FS-CPR eliminates the
        # gap through its diagonal blocks, so it does not see their scaling, and its AMG stages work
        # on flow and momentum rows of physical scale. The Newton test (rp, ru) is then on the
        # physical residual, as in the runs without contact. CONTACT_SCALE_ROWS=all scales every row.
        engine.scale_rows_fault_only = os.environ.get('CONTACT_SCALE_ROWS', 'fault') != 'all'
        # under-relaxed Newton update: without it the return mapping falls into a period-2 cycle
        # (a large overshooting slip increment and back) once the whole fault slips
        engine.contact_newton_damping = float(os.environ.get('CONTACT_DAMPING', '0.5'))
        for con in engine.contacts:
            con.set_state(contact_state.SLIP)  # free to slip wherever the criterion allows it
            friction_law = getattr(self.idata.other, 'friction_law', 'static')
            if friction_law == 'static':
                con.friction_model = friction.STATIC
            elif friction_law == 'slip_weakening':
                # linear: mu = mu0 + (mu_dyn - mu0) |slip| / crit_distance up to crit_distance
                con.friction_model = friction.SLIP_DEPENDENT
                sd = sd_props()
                sd.mu_dyn = self.idata.other.friction_dyn
                sd.crit_distance = self.idata.other.slip_weakening_dc
                con.sd_props = sd
            else:
                raise ValueError('unknown idata.other.friction_law %r' % friction_law)
            con.friction_criterion = critical_stress.TERZAGHI
            con.normal_condition = normal_condition.ZERO_GAP_CHANGE
            # a single y layer is plane strain: no slip along strike (y). Left free, the strike
            # gap drifts and takes over the slip direction of the return mapping near zero shear.
            con.zero_strike_gap = self.idata.other.domain_h == self.idata.other.layer_dy
            con.mu0 = value_vector(self.idata.other.friction * np.ones(len(con.cell_ids)))
            con.mu = con.mu0
            eps_t_scale = float(os.environ.get('CONTACT_EPS_T_SCALE', '1.0'))
            if eps_t_scale != 1.0:
                con.eps_t = value_vector(np.asarray(con.eps_t) * eps_t_scale)
            print('contact on fault tag %d: %d cells, friction %g'
                  % (con.fault_tag, len(con.cell_ids), self.idata.other.friction)
                  + ('' if friction_law == 'static' else ', slip weakening to %g over %g m'
                     % (self.idata.other.friction_dyn, self.idata.other.slip_weakening_dc)))

    def release_contact(self):
        """Let the fault slip after the equilibration step.

        The engine holds every contact cell TRUE_STUCK while it finds the equilibrium, and a
        TRUE_STUCK cell never leaves that state by itself. The committed states (states_n) are
        reset too: a timestep cut restores them, which would otherwise stick the fault again.
        """
        for con in self.physics.engine.contacts:
            states = [contact_state.SLIP] * len(con.cell_ids)
            con.states = states
            con.states_n = states

    def set_reservoir(self):
        mesh_folder = self.idata.other.mesh_dir if self.idata.other.mesh_dir is not None else self.model_folder
        self.reservoir = UnstructReservoirCustom(timer=self.timer, fluid_vars=self.physics.vars,
                                                 idata=self.idata, model_folder=mesh_folder,
                                                 generate_mesh=self.generate_mesh,
                                                 cache_discretization=self.cache_discretization)

    def set_input_data(self):
        from set_case import set_input_data

        self.idata = self.idata_in if self.idata_in is not None else set_input_data(case=self.model_folder)
        self.physics_type = self.idata.other.physics_type
        self.wells_type = self.idata.other.wells_type
        self.thermal = self.physics_type == 'single_phase_thermal'

        super().set_input_data()
        return


    def set_physics(self):
        super().set_physics()
        if self.physics_type == 'single_phase':
            pass
        elif self.physics_type == 'single_phase_thermal':
            # pass
            # MaoDuan2009 requires ABSOLUTE temperature in Kelvin; this model runs on a relative
            # temperature scale with baseline 0 (OBL range -50..50). MaoDuan2009Shifted maps the
            # model baseline T=0 to 373.15 K (assume 100 degrees C in the reservoir)
            # so the correlation always sees a physical absolute temperature
            # and returns a positive viscosity. See set_input_data() t_ref note.
            components = self.physics.components
            property_container = self.physics.property_containers[0]
            property_container.viscosity_ev = dict([('wat', MaoDuan2009Shifted(components, t_abs0=373.15))])
            property_container.density_ev = dict([('wat', DensityBasicTdep(dens0=1000))])
        return

    def set_wells(self):
        #return
        centroids_3d = np.array([np.array([c.values[0], c.values[1], c.values[2]]) for
                              c in self.reservoir.discr_mesh.centroids])[:self.reservoir.n_matrix]

        if self.wells_type == 'none':
            well_names = []
            well_coords = []
        elif self.wells_type == 'prod':  # one well (prod)
            well_names = ['PRD1']
            well_coords = np.array([self.idata.other.prod_well_coords])
        elif self.wells_type == 'inj': # one well (inj)
            well_names = ['INJ1']
            well_coords = np.array([self.idata.other.inj_well_coords])
        elif self.wells_type == 'doublet':# two wells (doublet)
            well_names = ['PRD1', 'INJ1']
            well_coords = np.array([self.idata.other.prod_well_coords, self.idata.other.inj_well_coords])

        print('well_coords:', well_coords)
        print('centroids_mean depth:', centroids_3d[:, 2].mean())

        self.well_cell_ids = []

        nodes = np.array(self.reservoir.discr_mesh.nodes)
        elems = np.array(self.reservoir.discr_mesh.elems)

        def cell_nodes(cell_id):
            cell = elems[cell_id]
            pt_ids = self.reservoir.discr_mesh.elem_nodes[
                cell.pts_offset:cell.pts_offset + cell.n_pts]
            return np.array([nodes[i].values for i in pt_ids])

        step_z_perf = 1 # [m] should be smaller that cell dz

        # Which cells a perforation may land in. Cases that tag their reservoir
        # (damage_zone, no_*) say so through well_perforation_tags; the
        # struct-like cases have one tag everywhere and define the reservoir by
        # coordinates instead - the same box that gives those cells their
        # reservoir properties in set_heterogeneous_props_by_interpolation. Either
        # way a tiny centroid-distance difference cannot put a perforation into the
        # over- or underburden.
        o = self.idata.other
        perforation_tags = getattr(o, 'well_perforation_tags', None)
        if perforation_tags is not None:
            matrix_tags = np.asarray(self.reservoir.tags[:self.reservoir.n_matrix])
            candidate_ids = np.flatnonzero(np.isin(matrix_tags, perforation_tags))
            if candidate_ids.size == 0:
                raise ValueError(
                    f'No matrix cells found with well perforation tags {perforation_tags}'
                )
        else:
            in_reservoir = (
                (centroids_3d[:, 0] >= o.rsv_x1) & (centroids_3d[:, 0] <= o.rsv_x2)
                & (centroids_3d[:, 1] >= o.rsv_y1) & (centroids_3d[:, 1] <= o.rsv_y2)
                & (centroids_3d[:, 2] >= o.rsv_top) & (centroids_3d[:, 2] <= o.rsv_bottom)
            )
            candidate_ids = np.flatnonzero(in_reservoir)
            if candidate_ids.size == 0:
                raise ValueError('No matrix cells found inside the reservoir bounds')

        for i, coord in enumerate(well_coords): # process each well
            # Depth range to perforate, taken from the mesh: the cells around this
            # well's location, not a constant from the case. For a flat layer that
            # reproduces rsv_top..rsv_bottom; where a fault juxtaposes the layer
            # (homog, heter, ...) each well gets its own interval, ~200 m apart.
            # lateral size of the cell nearest the well, so the column is selected in
            # units of the local mesh rather than a hardcoded radius
            lateral = np.hypot(centroids_3d[candidate_ids, 0] - coord[0],
                               centroids_3d[candidate_ids, 1] - coord[1])
            pts_near = cell_nodes(int(candidate_ids[lateral.argmin()]))
            extent = pts_near.max(axis=0) - pts_near.min(axis=0)
            z1, z2 = perforation_interval(centroids_3d, candidate_ids, coord[0], coord[1],
                                          cell_lateral_size=0.5 * float(np.hypot(extent[0], extent[1])))
            # The derived interval should be the reservoir at this well. Where the
            # reservoir is one flat layer, that is rsv_top..rsv_bottom up to half a
            # cell at each end (the interval runs between cell centres). A larger
            # disagreement means the mesh and the case describe different things -
            # wrong perforation tags, a stale mesh, or a well outside the reservoir -
            # so say so rather than perforating silently in the wrong place.
            # Faulted cases juxtapose the layer, so there the check does not apply.
            if perforation_tags is None:
                half_cell = 0.5 * float(extent[2])
                for label, derived, expected in (('top', z1, o.rsv_top),
                                                 ('bottom', z2, o.rsv_bottom)):
                    if abs(derived - expected) > half_cell + step_z_perf:
                        print(f'[WARN] well {well_names[i]}: perforation interval {label} '
                              f'{derived:.1f} m is {derived - expected:.1f} m off the '
                              f'reservoir {label} {expected:.1f} m (cell {extent[2]:.1f} m); '
                              f'check the mesh, the reservoir bounds and the well location')
            if coord[2] is not None and coord[3] is not None:
                # a case may ask for less than the whole interval it crosses
                z1, z2 = max(z1, coord[2]), min(z2, coord[3] + step_z_perf)
            print(f'well {well_names[i]} perforation interval from the mesh: '
                  f'{z1:.1f} .. {z2:.1f} m')
            z_points = np.arange(z1, z2, step_z_perf)
            ids = set()
            for z in z_points: # find a cell with the closest center
                distances_sq = (
                    (centroids_3d[candidate_ids, 0] - coord[0]) ** 2
                    + (centroids_3d[candidate_ids, 1] - coord[1]) ** 2
                    + (centroids_3d[candidate_ids, 2] - z) ** 2
                )
                cell = candidate_ids[distances_sq.argmin()]
                ids.add(int(cell))
            ids_1 = list(ids)

            # sort perforations by depth
            perf_depths = centroids_3d[ids_1, 2]
            perf_sorted_indices = np.argsort(perf_depths)
            ids_1 = np.array(ids_1)[perf_sorted_indices]

            self.well_cell_ids.append(ids_1)
            # adding a well
            self.reservoir.add_well(well_names[i])
            # adding perforations
            for cell_id in ids_1:
                pts = cell_nodes(cell_id)
                # Calculate well_index (very primitive way....):
                rw = 0.0762 # m
                # onstruct a right hexahedron around cell nodes
                dx = np.max(pts, axis=0)[0] - np.min(pts, axis=0)[0]
                dy = np.max(pts, axis=0)[1] - np.min(pts, axis=0)[1]
                dz = np.max(pts, axis=0)[2] - np.min(pts, axis=0)[2]
                perm = np.array(self.reservoir.discr.perms[cell_id].values)
                mean_perm_xx = perm[0]
                mean_perm_yy = perm[4]
                mean_perm_zz = perm[8]
                rp_z = 0.28 * np.sqrt((mean_perm_yy / mean_perm_xx) ** 0.5 * dx ** 2 +
                                      (mean_perm_xx / mean_perm_yy) ** 0.5 * dy ** 2) / \
                       ((mean_perm_xx / mean_perm_yy) ** 0.25 + (mean_perm_yy / mean_perm_xx) ** 0.25)
                wi_x = 0.0
                wi_y = 0.0
                wi_z = 2 * np.pi * np.sqrt(mean_perm_xx * mean_perm_yy) * dz / np.log(rp_z / rw)
                well_index = np.sqrt(wi_x ** 2 + wi_y ** 2 + wi_z ** 2)
                # add perforation
                self.reservoir.add_perforation(self.reservoir.wells[-1].name, res_cell_idx=cell_id,
                                               well_index=well_index, well_indexD=0., ms_epm=True, verbose=True)
                print('well perf added to the cell', cell_id, 'with a center=', centroids_3d[cell_id], 'for the requested point=', centroids_3d[cell_id,:])

    def set_boundary_conditions(self): # for initial mechanical equilibrium initialization, wells are switched off
        for i, w in enumerate(self.reservoir.wells):
                self.physics.set_well_controls(w.control,
                                               control_type=well_control_iface.MOLAR_RATE,
                                               is_inj=False, target=0., phase_name='wat')


    def set_boundary_conditions_after_initialization(self): # set well controls
        #return
        """
        Class method called in the init() class method of parents class
        :return:
        """
        # Takes care of well controls, argument of the function is (in case of bhp) the bhp pressure and (in case of
        # rate) water/oil rate:

        for i, w in enumerate(self.reservoir.wells):
            p_cell = self.initial_pressure[self.well_cell_ids[i][0]] # from the first perforation of the current well
            t_cell = self.initial_temperature[self.well_cell_ids[i][0]]

            delta_temp_inj = self.idata.other.delta_temp_inj
            delta_p = self.idata.other.delta_p
            well_rate = self.idata.other.well_rate
            wctrl_type = self.idata.other.wctrl_type

            if 'PRD' in w.name:
                target = p_cell - delta_p if wctrl_type == well_control_iface.BHP else well_rate
                print('prod well', w.name, 'control', wctrl_type, 'target', fmt(target))
                self.physics.set_well_controls(wctrl=w.control,
                                               control_type=wctrl_type,
                                               is_inj=False,
                                               target=target)
            elif 'INJ' in w.name:
                inj = []
                inj_temp = None
                if self.physics_type == 'single_phase_thermal':
                    inj_temp = t_cell - delta_temp_inj
                target = p_cell + delta_p if wctrl_type == well_control_iface.BHP else well_rate
                print('inj well', w.name, 'control', wctrl_type, 'target ' + fmt(target), 'inj_temp = ' + fmt(inj_temp))
                self.physics.set_well_controls(wctrl=w.control,
                                               control_type=wctrl_type,
                                               is_inj=True,
                                               target=target,
                                               inj_composition=inj,
                                               inj_temp=inj_temp)
        return 0

    def shut_in_wells(self):
        # rate control with a zero target for all wells, from the next timestep on
        self.idata.other.wctrl_type = well_control_iface.MASS_RATE
        self.idata.other.delta_p = None
        self.idata.other.well_rate = 0.
        self.set_boundary_conditions_after_initialization()

    def set_initial_conditions(self):

        if True: # compute fluid equilibrium from given p,T at the surface
            # pressure gradient might vary as the density depends on the temperature
            boundary_state = {}
            if self.thermal:
                boundary_state['temperature'] = self.idata.initial.temperature_at_ref_depth
            boundary_state['pressure'] = self.idata.initial.pressure_at_ref_depth
            init = Initialize(physics=self.physics, algorithm='multilinear',
                              is_barycentric=False)

            nb = 100
            nc = self.physics.nc
            z = np.zeros((nb, nc))
            z[:, 0] = 1 - self.idata.obl.zero  # liquid is below GOC
            primary_specs = {var: z[:, i] for i, var in enumerate(self.physics.components[:-1])}
            # run initialization
            min_depth = self.reservoir.depths.min()
            max_depth = self.reservoir.depths.max()
            X = init.solve_up_and_downwards(depth_bottom=max_depth, depth_top=min_depth, depth_known=min_depth,
                           nb=nb, primary_specs=primary_specs, boundary_state=boundary_state,
                           dTdh=self.idata.initial.temperature_gradient).reshape((nb, self.physics.n_vars))
            input_distribution = {var: X[:, i] for i, var in enumerate(self.physics.vars)}
            set_initial_conditions_from_depth_table(self=self.physics, mesh=self.reservoir.mesh, input_depth=init.depths,
                                                                 input_distribution=input_distribution,
                                                                 input_displacement=self.reservoir.u_init,
                                                            depths=self.reservoir.depths[:self.reservoir.mesh.n_blocks])
        else:
            #self.reservoir.p_init[:] = 500  # uniform init pressure
            input_distribution = {'pressure': self.reservoir.p_init}
            input_distribution.update({comp: self.reservoir.z_init[i] for i, comp in enumerate(self.physics.components[:-1])})
            if self.reservoir.thermoporoelasticity:
                input_distribution['temperature'] = self.reservoir.t_init
                input_displacement = [0.0, 0.0, 0.0]
            else:
                input_displacement = self.reservoir.u_init

            self.physics.set_initial_conditions_from_array(self.reservoir.mesh,
                                                           input_distribution=input_distribution,
                                                           input_displacement=input_displacement)
        s = np.asarray(self.reservoir.mesh.initial_state)
        if self.reservoir.thermoporoelasticity:
            self.initial_pressure = s[0::2][:self.reservoir.n_matrix]
            self.initial_temperature = s[1::2][:self.reservoir.n_matrix]
        else:
            self.initial_pressure = s[:self.reservoir.n_matrix]
            self.initial_temperature = np.zeros_like(s)[:self.reservoir.n_matrix]
        print('Initial pressure: min/mean/max:', fmt(self.initial_pressure.min()), fmt(self.initial_pressure.mean()), fmt(self.initial_pressure.max()))
        print('Initial temperature: min/mean/max:', fmt(self.initial_temperature.min()), fmt(self.initial_temperature.mean()), fmt(self.initial_temperature.max()))

        centroids_3d = np.array([np.array([c.values[0], c.values[1], c.values[2]]) for
                              c in self.reservoir.discr_mesh.centroids])[:self.reservoir.n_matrix]
        eps = 1
        from functools import reduce
        rsv = reduce(np.logical_and, [self.reservoir.rsv_top - eps < centroids_3d[:,2], centroids_3d[:,2] < self.reservoir.rsv_bottom + eps])
        print('Initial pressure rsv: min/mean/max:', fmt(self.initial_pressure[rsv].min()), fmt(self.initial_pressure[rsv].mean()), fmt(self.initial_pressure[rsv].max()))
        print('Initial temperature rsv: min/mean/max:', fmt(self.initial_temperature[rsv].min()), fmt(self.initial_temperature[rsv].mean()), fmt(self.initial_temperature[rsv].max()))

        return 0


def set_initial_conditions_from_depth_table(self, mesh, input_distribution: dict, input_displacement: dict,
                                            input_depth, depths):
    """
    Function to set initial conditions from given distribution of properties over depth.

    :param mesh: conn_mesh object
    :param input_distribution: Initial distributions of unknowns over depth, must have keys equal to self.vars
                               and each entry is scalar or array of length equal to depths
    :param input_depth: Array of depths over which depth table has been specified
    """
    # Assertions of consistent depth table specification
    assert np.all([variable in input_distribution.keys() for variable in self.vars[1:self.nc]]), \
        "Initial state for must be specified for all primary variables"
    assert not self.thermal or ('temperature' in input_distribution.keys() or
                                'enthalpy' in input_distribution.keys()), \
        "Temperature or enthalpy must be specified for thermal models"
    input_depth = input_depth if hasattr(input_depth, "__len__") else np.array([input_depth])
    for key, input_values in input_distribution.items():
        input_values = input_values if hasattr(input_values, "__len__") else np.ones(len(input_depth)) * input_values
        assert len(input_values) == len(input_depth)

    # Get depths and primary variable arrays from mesh object
    #depths = np.asarray(mesh.depth)[:mesh.n_blocks]

    # adjust the size of initial_state array in c++
    mesh.initial_state.resize(mesh.n_blocks * self.n_vars)

    # Loop over variables to fill initial_state vector in c++
    for ith_var, variable in enumerate(self.vars):
        if variable == "enthalpy" and "enthalpy" not in input_distribution.keys():
            # If temperature has been provided, interpolate pressure and temperature to compute enthalpies
            p_itor = interp1d(input_depth, input_distribution['pressure'], kind='linear', fill_value='extrapolate')
            pressure = p_itor(depths)

            t_itor = interp1d(input_depth, input_distribution['temperature'], kind='linear', fill_value='extrapolate')
            temperature = t_itor(depths)

            values = np.empty(mesh.n_blocks)
            for j in range(mesh.n_blocks):
                state = np.array([pressure[j], temperature[j]])
                values[j] = self.property_containers[0].compute_total_enthalpy(state, temperature[j])
        else:
            # Else, interpolate primary variable
            itor = interp1d(input_depth, input_distribution[variable], kind='linear', fill_value='extrapolate')
            values = itor(depths)

        np.asarray(mesh.initial_state)[ith_var::self.n_vars] = values

    # set initial displacements
    for i in range(self.n_dim):
        np.asarray(mesh.displacement)[i::self.n_dim] = input_displacement[i]


class ModelProperties(PropertyContainer):
    def __init__(self, phases_name, components_name, eps_z=1e-11):
        # Call base class constructor
        self.nph = len(phases_name)
        Mw = np.ones(self.nph)
        super().__init__(phases_name=phases_name, components_name=components_name, Mw=Mw,
                         temperature=None, eps_z=eps_z)

    def evaluate(self, state, state_spec=None):
        super().evaluate(state, state_spec)
        return self.ph, self.sat, self.x, self.dens, self.dens_m, self.mu, self.kr, self.pc, self.mass_source
