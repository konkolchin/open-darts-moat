import os

import numpy as np

from darts.engines import (
    contact_solver,
    linear_solver_params,
    mech_operators,
    sim_params,
    timer_node,
)
from darts.linear_solvers import FSCPRSolverSpec, GMRESSolverSpec
from darts.models.darts_model import DartsModel
from darts.physics.base.property_container import PropertyContainer
from darts.physics.mech.poroelasticity import Poroelasticity
from darts.physics.properties.basic import ConstFunc
from darts.physics.properties.density import DensityBasic
from darts.physics.properties.enthalpy import EnthalpyBasic
from darts.physics.properties.flash import SinglePhase
from darts.reservoirs.unstruct_reservoir_mech import UnstructReservoirMech


class THMCModel(DartsModel):
    # Without a spec of its own, a model gets GMRES + FS-CPR from set_solver(), or the
    # direct solve of the engine factory (params.linear_type / engine.ls_params) when
    # it has fault contacts or elastodynamics.
    linear_solver_from_engine_factory = True
    # Set before init() by a model that switches elastodynamics on (a non-zero
    # engine.momentum_inertia, which engine.init() resets to 0) during the run.
    enable_dynamic_mode = False

    def __init__(self):
        super().__init__()
        # failed equilibrium attempts, counted by run_timestep() while
        # engine.find_equilibrium is set; run_equilibrium() sets the limit, None: no limit
        self._equilibrium_failures = 0
        self._equilibrium_max_attempts = None
        # boundary updates before every timestep, see update_transient_conditions()
        self.timer.node["update"] = timer_node()
        self.timer.node["initialization"].start()
        self.set_input_data()
        # the physics is only declared here; init() creates its engine
        self.set_physics()

        self.timer.node["initialization"].node["set_reservoir"] = timer_node()
        self.timer.node["initialization"].node["set_reservoir"].start()
        self.set_reservoir()
        self.timer.node["initialization"].node["set_reservoir"].stop()
        self.timer.node["initialization"].stop()

    def init(
        self,
        discr_type: str | None = None,
        platform: str = "cpu",
        restart: bool = False,
        verbose: int | None = None,
        **kwargs,
    ):
        """
        Initialize the model through :meth:`DartsModel.init`, then link the engine
        with the mechanics discretizer or the fault contacts.

        :param discr_type: must be ``None`` or :attr:`discretizer_name`; the discretizer
            is chosen by the model, which builds the reservoir in its constructor
        :param platform: 'cpu' only, the mechanics engines have no GPU version
        :param restart: see :meth:`DartsModel.init`
        :param verbose: see :meth:`DartsModel.init`
        :param kwargs: other arguments of :meth:`DartsModel.init`
        """
        assert discr_type in (None, self.discretizer_name), (
            f"discr_type={discr_type!r} differs from the model's discretizer_name={self.discretizer_name!r}"
        )
        super().init(
            discr_type=self.discretizer_name,
            platform=platform,
            restart=restart,
            verbose=verbose,
            **kwargs,
        )

        # The engine reads the discretization and the contacts at run time, after
        # engine.init() in reset() has allocated its arrays.
        engine = self.physics.engine
        engine_n_vars = engine.get_n_vars()
        if self.discretizer_name == 'mech_discretizer':
            engine.set_discretizer(self.reservoir.discr)
            engine.gravity = self.reservoir.discr.grav_vec.values
        elif self.discretizer_name == 'pm_discretizer' and hasattr(
            self.reservoir, 'contacts'
        ):
            for contact in self.reservoir.contacts:
                contact.N_VARS = engine_n_vars
                contact.U_VAR = engine.U_VAR
                contact.P_VAR = engine.P_VAR
                contact.NT = engine_n_vars
                contact.U_VAR_T = engine.U_VAR
                contact.P_VAR_T = engine.P_VAR
                contact.init_friction(self.reservoir.pm, self.reservoir.mesh)
                contact.init_fault()
            engine.contacts = self.reservoir.contacts

    def init_wells(self):
        """
        Pass the variable layout of the engine to the reservoir, which needs it to add
        the wells to the mesh, then add the wells.

        For pm_discretizer, the mechanics operators (porosity and stress evaluation for
        the output) are set up here as well: they are sized by the mesh before the
        well blocks are added to it.
        """
        engine = self.physics.engine
        self.reservoir.P_VAR = engine.P_VAR
        self.reservoir.U_VAR = engine.U_VAR
        if getattr(self, 'idata', None) is not None:
            if self.idata.type_mech == 'thermoporoelasticity':
                self.reservoir.T_VAR = engine.T_VAR

        if self.discretizer_name == 'pm_discretizer':
            self.reservoir.mech_operators = mech_operators()
            self.reservoir.mech_operators.init(
                self.reservoir.mesh,
                self.reservoir.pm,
                engine.P_VAR,
                engine.Z_VAR,
                engine.U_VAR,
                engine.get_n_vars(),
                engine.N_OPS,
                engine.NC,
                engine.ACC_OP,
                engine.FLUX_OP,
                engine.GRAV_OP,
            )
            self.reservoir.mech_operators.prepare()

        super().init_wells()

    def engine_state_layout(self) -> tuple[int, int]:
        """
        The mechanics engines store the displacements next to the flow variables of
        every block, so ``X`` has ``engine.get_n_vars()`` values per block and the
        flow variables start at ``engine.P_VAR``.
        """
        engine = self.physics.engine
        return engine.get_n_vars(), engine.P_VAR

    def update_transient_conditions(self, dt: float, time: float):
        """
        Update the boundary conditions and sources before the timestep that ends at
        ``time``: keep the current boundary values as the previous ones, then apply
        the new values to the mesh. Models with time-dependent boundaries or sources
        override this, set the new values between the two steps, and call
        :meth:`UnstructReservoirMech.update` / ``update_trans`` the same way.

        :param dt: timestep [days]
        :param time: time at the end of the timestep [days]
        """
        self.reservoir.update(dt=dt, time=time)
        self.reservoir.update_trans(dt, self.physics.engine.X)

    def run_timestep(self, dt: float, t: float, verbose: int | None = None):
        """
        Update the transient boundary conditions (except while searching the
        equilibrium, which is a static problem), then solve the timestep.
        """
        engine = self.physics.engine
        if not engine.find_equilibrium:
            self.timer.node["update"].start()
            self.update_transient_conditions(dt, t + dt)
            self.timer.node["update"].stop()
        converged = super().run_timestep(dt, t, verbose)

        if not converged and engine.find_equilibrium:
            self._equilibrium_failures += 1
            max_attempts = self._equilibrium_max_attempts
            if max_attempts is not None and self._equilibrium_failures >= max_attempts:
                raise RuntimeError(
                    f'Geomechanical equilibrium did not converge after {self._equilibrium_failures} '
                    'attempt(s); cutting dt does not change this static problem. Check the linear '
                    'solver output above (e.g. "displacement stage diverged" from FS-CPR).'
                )
        return converged

    def run_equilibrium(
        self,
        dt: float = 1.0e8,
        zero_conduction: bool = True,
        max_attempts: int | None = None,
    ):
        """
        Find the initial mechanical equilibrium and make it the reference state.

        The equilibrium is found with one long timestep in which the flow does not
        change the stresses (see :meth:`UnstructReservoirMech.set_equilibrium`).
        Afterwards :meth:`reinit` restores the coupling, stores the volumetric strain
        as the reference one and resets the time to 0, so the displacements of the
        following timesteps are relative to the equilibrium.
        ``ts_control.dt_first`` is restored on return. If the equilibrium fails (the
        error of :meth:`run_timestep` or :meth:`run` is raised again), the reservoir
        and the engine are also returned to the transient setup, without a reference
        strain.

        :param dt: length of the equilibrium timestep [days]
        :param zero_conduction: switch off the flow (and heat) conduction during the
            equilibrium step; mech_discretizer only
        :param max_attempts: stop with an error after this many failed attempts;
            ``None`` lets :meth:`run` cut the timestep as usual
        """
        engine = self.physics.engine
        self.reservoir.set_equilibrium(zero_conduction=zero_conduction)
        engine.find_equilibrium = True
        self._equilibrium_failures = 0
        self._equilibrium_max_attempts = max_attempts
        dt_first = self.ts_control.dt_first
        self.ts_control.dt_first = dt
        try:
            self.run(
                dt,
                save_well_data=False,
                save_well_data_after_run=False,
                save_reservoir_data=False,
            )
        except BaseException:
            self.reservoir.turn_off_equilibrium(zero_conduction)
            raise
        finally:
            self.ts_control.dt_first = dt_first
            engine.find_equilibrium = False
            self._equilibrium_max_attempts = None
        self.reinit(zero_conduction=zero_conduction)

    def reinit(self, zero_conduction):
        self.reservoir.turn_off_equilibrium(zero_conduction)
        self.reservoir.eps_vol_ref = np.array(
            self.reservoir.mesh.ref_eps_vol, copy=False
        )
        self.reservoir.eps_vol_ref[:] = self.physics.engine.eps_vol[:]
        self.physics.engine.t = 0.0

        # Contact mechanics is optional: a pm_discretizer model without fault contacts
        # (no reservoir.contacts, hence no setup_contact_friction) has nothing to set up here
        if self.discretizer_name == 'pm_discretizer' and getattr(
            self.reservoir, 'contacts', None
        ):
            self.physics.engine.contact_solver = (
                contact_solver.RETURN_MAPPING
            )  # local_iterations # flux_from_previous_iteration # return_mapping
            self.setup_contact_friction(
                contact_algorithm=self.physics.engine.contact_solver
            )

    def set_reservoir(self, timer):
        self.reservoir = UnstructReservoirMech(
            timer=timer,
            thermoporoelasticity=self.idata.type_mech == 'thermal',
            fluid_vars=self.physics.vars,
        )

    def set_solver(self):
        # Called from the base reset(), before engine.init, on every reset().
        super().set_solver()
        spec = self.nonlinear_solver.spec
        spec.tolerance = 1e-6  # Tolerance of newton residual norm ||residual||<tol_newt
        spec.chop.mode = "global"
        spec.chop.factor = 0.2
        spec.max_iterations = 10
        # geomechanics engines converge on a deviatoric per-component residual and
        # apply the C++ apply_newton_update composite directly: swap the runtime to
        # the shared MechanicsNewtonSolver (replaces the per-model copied loops).
        from darts.nonlinear_solvers import MechanicsNewtonSolver

        self.nonlinear_solver = MechanicsNewtonSolver(spec)
        self.nonlinear_solver.bind(self)

        # Linear solver: GMRES + the in-tree fixed-stress CPR unless the model chose a
        # spec. Contact mechanics and elastodynamics need a solver set up by the model
        # (e.g. an AdaptiveSolverSpec that follows the dynamic stage), so without one
        # they keep the solver of the engine factory configured below.
        if (
            self.linear_solver._solver_is_default()
            and not self.has_contacts_or_dynamics()
        ):
            mesh = self.reservoir.mesh
            engine = self.physics.engine
            # engine_pm_cpu puts displacement first and has no composition variable;
            # engine_super_elastic_cpu uses the FS-CPR default layout (None).
            pm = self.discretizer_name == 'pm_discretizer'
            self.linear_solver.spec = GMRESSolverSpec(
                tolerance=1e-8,  # well above the FGMRES round-off floor of these systems
                max_iterations=500,  # max Krylov iterations per solve
                print_level=0,  # solver verbosity
                # builds without the solver registry use their own FS-CPR
                proprietary_linear_type=sim_params.cpu_gmres_fs_cpr,
                restart=50,  # FGMRES restart (Krylov subspace dimension)
                prec=FSCPRSolverSpec(
                    tolerance=1e-5,  # unused: FS-CPR runs as a preconditioner
                    max_iterations=50,  # unused: single application per solve
                    print_level=0,  # preconditioner verbosity
                    proprietary_linear_type=None,
                    force_amg_asymmetric=True,  # nonsymmetric BoomerAMG settings
                    # matrix and fracture cells form the reservoir block
                    n_res=getattr(self.reservoir, 'n_matrix', mesh.n_res_blocks)
                    + getattr(self.reservoir, 'n_fracs', 0),
                    n_fracs=0,  # no gap-DOF rows
                    n_wells=mesh.n_blocks - mesh.n_res_blocks,
                    p_var=engine.P_VAR if pm else None,
                    z_var=engine.Z_VAR if pm else None,
                    u_var=engine.U_VAR if pm else None,
                    nc=engine.get_n_vars() - 3 if pm else None,
                    u_amg_max_iters=1,  # AMG V-cycles on the displacement stage
                    p_amg_max_iters=1,  # AMG V-cycles on the flow stage
                    p_stage_type=2,  # NE > 1: block-diagonal-decoupled systems AMG
                    stage_growth_cap=1.0e12,  # divergence guard of a stage
                    # l1-Jacobi: its convergence does not depend on the thread count
                    u_amg_relax_type=18,
                    p_amg_relax_type=None,  # flow-stage default smoother
                ),
            )
        # Solver of the engine factory. In the open-source build it serves only the
        # fallback path above: a direct SuperLU solve. A build without the solver
        # registry builds no spec, and its engine factory takes the solver from
        # params.linear_type (engine_super_elastic_cpu) or engine.ls_params
        # (engine_pm_cpu), so both name the proprietary FS-CPR there.
        engine_solver = (
            sim_params.cpu_superlu
            if self.linear_solver.open_source_solvers_available()
            else sim_params.cpu_gmres_fs_cpr
        )
        if self.discretizer_name == 'mech_discretizer':
            self.params.tolerance_linear = (
                1e-10  # Tolerance for linear solver ||Ax - b||<tol_linslv
            )
            self.params.linear_type = engine_solver
            self.params.max_i_linear = 5000
        elif self.discretizer_name == 'pm_discretizer':
            # Idempotent: set_solver() runs on every reset(), but ls_params is
            # appended once (subclasses then tune ls_params[-1]). engine_pm_cpu
            # solves with an injected spec-built solver when there is one.
            if len(self.physics.engine.ls_params) == 0:
                ls1 = linear_solver_params()
                ls1.linear_type = engine_solver
                ls1.tolerance_linear = 1.0e-12
                ls1.max_i_linear = 500
                self.physics.engine.ls_params.append(ls1)

    def has_contacts_or_dynamics(self) -> bool:
        """True for fault contacts or elastodynamics (``enable_dynamic_mode``)."""
        return (
            bool(getattr(self.reservoir, 'contacts', None)) or self.enable_dynamic_mode
        )

    def set_input_data(self):
        self.idata.check()

    def set_physics(self):
        # Create property containers:
        components = ['H2O']
        phases = ['wat']
        Mw = [self.idata.fluid.Mw]

        if self.idata.type_hydr == 'thermal':
            property_container = PropertyContainer(
                phases_name=phases,
                components_name=components,
                Mw=Mw,
                eps_z=self.idata.obl.epsilon_z,
            )
        else:
            property_container = PropertyContainer(
                phases_name=phases,
                components_name=components,
                Mw=Mw,
                eps_z=self.idata.obl.epsilon_z,
                temperature=1.0,
            )

        """ properties correlations """
        property_container.flash_ev = SinglePhase(nc=1)
        property_container.density_ev = dict(
            [
                (
                    'wat',
                    DensityBasic(
                        compr=self.idata.fluid.compressibility,
                        dens0=self.idata.fluid.density,
                    ),
                )
            ]
        )
        property_container.viscosity_ev = dict(
            [('wat', ConstFunc(self.idata.fluid.viscosity))]
        )

        property_container.rel_perm_ev = dict([('wat', ConstFunc(1.0))])
        # rock compressibility is treated inside engine
        property_container.rock_compr_ev = ConstFunc(1.0)
        property_container.rock_density_ev = ConstFunc(self.idata.rock.density)
        # create physics
        if self.idata.type_mech == 'thermoporoelasticity':
            property_container.enthalpy_ev = dict(
                [('wat', EnthalpyBasic(hcap=self.idata.fluid.heat_capacity, tref=0.0))]
            )
            property_container.conductivity_ev = dict(
                [('wat', ConstFunc(self.idata.fluid.thermal_conductivity))]
            )

            thermal = True
            state_spec = (
                Poroelasticity.StateSpecification.PT
                if thermal
                else Poroelasticity.StateSpecification.P
            )
            # Poroelasticity thermal: [p, z_1, ..., z_{nc-1}, T]
            nz = len(components) - 1
            ax_step = (
                [self.idata.obl.p_step]
                + [self.idata.obl.z_step] * nz
                + [self.idata.obl.t_step]
            )
            ax_origin = (
                [self.idata.obl.p_origin]
                + [self.idata.obl.z_origin] * nz
                + [self.idata.obl.t_origin]
            )
            self.physics = Poroelasticity(
                components,
                phases,
                self.timer,
                axes_step=ax_step,
                axes_origin=ax_origin,
                epsilon_z=self.idata.obl.epsilon_z,
                state_spec=state_spec,
                discretizer=self.discretizer_name,
                extrapolation_flag=True,
            )
        else:
            thermal = False
            state_spec = (
                Poroelasticity.StateSpecification.PT
                if thermal
                else Poroelasticity.StateSpecification.P
            )
            # Poroelasticity isothermal: [p, z_1, ..., z_{nc-1}]
            nz = len(components) - 1
            ax_step = [self.idata.obl.p_step] + [self.idata.obl.z_step] * nz
            ax_origin = [self.idata.obl.p_origin] + [self.idata.obl.z_origin] * nz
            self.physics = Poroelasticity(
                components,
                phases,
                self.timer,
                axes_step=ax_step,
                axes_origin=ax_origin,
                epsilon_z=self.idata.obl.epsilon_z,
                state_spec=state_spec,
                discretizer=self.discretizer_name,
                extrapolation_flag=True,
            )
        self.physics.add_property_region(property_container)
        return

    def set_wells(self):
        pass

    def add_wells(self):
        layers_num = 1
        # unstructured
        dist = 1.0e10
        mid = (
            np.min(self.reservoir.unstr_discr.mesh_data.points, axis=0)
            + np.max(self.reservoir.unstr_discr.mesh_data.points, axis=0)
        ) / 2
        id = -1
        for cell_id, cell in self.reservoir.unstr_discr.mat_cell_info_dict.items():
            cur_dist = (
                (cell.centroid[0] - mid[0]) ** 2
                + (cell.centroid[1] - mid[1]) ** 2
                + cell.centroid[2] ** 2
            )
            if dist > cur_dist:
                dist = cur_dist
                id = cell_id

        self.reservoir.add_well("PROD001", depth=0)
        for kk in range(layers_num):
            self.reservoir.add_perforation(
                self.reservoir.wells[-1],
                int(id + kk),
                well_index=self.reservoir.well_index,
            )

    def set_initial_conditions(self):
        input_distribution = {'pressure': self.reservoir.p_init}
        input_distribution.update(
            {
                comp: self.reservoir.z_init[i]
                for i, comp in enumerate(self.physics.components[:-1])
            }
        )
        if self.reservoir.thermoporoelasticity:
            input_distribution['temperature'] = self.reservoir.t_init

        self.physics.set_initial_conditions_from_array(
            self.reservoir.mesh,
            input_distribution=input_distribution,
            input_displacement=self.reservoir.u_init,
        )
        return 0

    def set_boundary_conditions(self):
        """
        Class method called in the init() class method of parents class
        :return:
        """
        return 0

    def set_op_list(self):
        self.op_list = [self.physics.acc_flux_itor[0], self.physics.acc_flux_w_itor]

    def set_contact_friction(self, contact_algorithm: contact_solver):
        pass

    def get_performance_data(self, is_last_ts: bool = False):
        """
        Function to get the needed performance data
        """
        perf_data = dict()
        engine = self.physics.engine
        perf_data['solution'] = np.copy(engine.X)
        # names of the unknowns in engine order: [p, (z..), (T), ux, uy, uz] or [ux, uy, uz, p]
        # get_n_vars() is the binding these engines expose; there is no N_VARS attribute
        variables = ['z'] * engine.get_n_vars()
        variables[engine.P_VAR] = 'p'
        # T_VAR equals U_VAR in isothermal engines
        t_var = getattr(engine, 'T_VAR', engine.U_VAR)
        if t_var < engine.U_VAR and t_var != engine.P_VAR:
            variables[t_var] = 'T'
        variables[engine.U_VAR : engine.U_VAR + 3] = ['ux', 'uy', 'uz']
        perf_data['variables'] = variables
        perf_data['reservoir blocks'] = self.reservoir.mesh.n_blocks

        if is_last_ts:
            perf_data['OBL axes_step'] = list(self.physics.axes_step)
            perf_data['OBL axes_origin'] = list(self.physics.axes_origin)
            perf_data['operators'] = self.physics.n_ops
            perf_data['timesteps'] = self.nonlinear_solver.stats.n_timesteps_total
            perf_data['wasted timesteps'] = (
                self.nonlinear_solver.stats.n_timesteps_wasted
            )
            perf_data['newton iterations'] = self.nonlinear_solver.stats.n_newton_total
            perf_data['wasted newton iterations'] = (
                self.nonlinear_solver.stats.n_newton_wasted
            )
            perf_data['linear iterations'] = self.nonlinear_solver.stats.n_linear_total
            perf_data['wasted linear iterations'] = (
                self.nonlinear_solver.stats.n_linear_wasted
            )
            # No wall-clock timings: they vary from run to run and would make reference
            # files differ between runs with identical results. Read them from self.timer.

        return perf_data

    def save_performance_data(self, data, file_name):
        import pickle

        """
        Function to save performance data for future comparison.
        :param file_name:
        :return:
        """
        os.makedirs(os.path.dirname(file_name), exist_ok=True)
        with open(file_name, "wb") as fp:
            pickle.dump(data, fp, 4)

    def load_performance_data(self, file_name=''):
        import os
        import pickle

        """
        Function to load the performance pkl file at previous simulation.
        :param file_name: performance filename
        """
        if os.path.exists(file_name):
            with open(file_name, "rb") as fp:
                return pickle.load(fp)
        else:
            print('PKL FILE', file_name, 'does not exist. Skipping.')
        return 0

    # it doesn't use model object, put inside the class just for the convenience of import
    def check_performance_data(
        self,
        ref_data,
        cur_data,
        prev_fail,
        diff_max_tol=1e-6,
        diff_max_normalized_tol=1e-4,
        rel_diff_tol=1,
        plot=False,
        png_suffix='',
    ):
        fail = 0
        # the difference lower than eps will not be accounted
        eps_sol = {'p': 1e-5, 'ux': 1e-5, 'uy': 1e-5, 'uz': 1e-5}
        get_eps = lambda var_name: (
            eps_sol[var_name] if var_name in eps_sol.keys() else 0.0
        )
        # data = self.get_performance_data()
        nb = ref_data['reservoir blocks']
        vars = cur_data['variables']
        nv = len(vars)
        # Check final solution - data[0]
        # Check every variable separately
        for v in range(nv):
            sol_et = ref_data['solution'][v : nb * nv : nv]
            sol_cur = cur_data['solution'][v : nb * nv : nv]
            sol_range = np.max(sol_et) - np.min(sol_et) + 1.0e-12
            # replace small values in solution with eps to avoid difference in normalized diff
            sol_et[np.fabs(sol_et) < get_eps(vars[v])] = 0.0
            sol_cur[np.fabs(sol_cur) < get_eps(vars[v])] = 0.0
            diff = sol_cur - sol_et
            diff_abs = np.abs(diff)
            diff_max_abs = diff_abs.max()
            diff_abs_max_normalized = np.max(diff_abs) / sol_range
            # fails unless within one of the two tolerances, so a NaN in either
            # solution fails
            if not (
                diff_max_abs <= diff_max_tol
                or diff_abs_max_normalized <= diff_max_normalized_tol
            ):
                fail += 1
                print(
                    f"#{fail} solution check failed for variable {v} {vars[v]} "
                    f"(range {sol_range:.2E}): max(abs(diff))/range {diff_abs_max_normalized:.2E} "
                    f"(tol {diff_max_normalized_tol:.2E}), max(abs(diff)) = {diff_max_abs:.2E}"
                )
            if plot:
                # plot two solutions and difference between them
                from matplotlib import pyplot as plt

                fig, (ax1, ax2) = plt.subplots(2, sharex=True)
                ax1.plot(sol_et, 'r', label='ref')
                ax1.plot(sol_cur, 'b--', label='cur')
                ax1.set_title(vars[v])
                ax1.legend()
                ax2.plot(diff, 'b')
                ax2.set_title('diff')
                plt.savefig(vars[v] + '_' + png_suffix + '.png', dpi=500)
                plt.clf()
                plt.close()

        for key, value in sorted(cur_data.items()):
            if key == 'solution' or not isinstance(value, int):
                continue
            reference = ref_data[key]

            if reference == 0:
                if value != 0:
                    print(f"#{fail} parameter {key} is {value:d} (was 0)")
                    fail += 1
            else:
                rel_diff = (value - ref_data[key]) / reference * 100
                if abs(rel_diff) > rel_diff_tol:
                    print(
                        f"#{fail} parameter {key} is {value:d} (was {reference:d}, {rel_diff:+.2f}%)"
                    )
                    fail += 1

        # decide after all parameters are checked
        if not fail:
            return 0
        else:
            return 1
