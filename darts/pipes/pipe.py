"""
Pipe configuration, thermodynamic backend selection, and native runtime access.

The mobile phases must be G/L or G/L_a/L_b. Two liquids share one effective
liquid velocity. Other phases have zero velocity; this is not a solid-blockage
model. Mobile liquid holdup is explicit, but the C0-adjusted non-gas terms retain
the form 1 - C0*sG and can treat immobile holdup as liquid-like. Source-boundary
momentum assumes no immobile phase in the source segment and uses the full pipe
area in its single-mobile-phase branches.

The coupled energy equation omits kinetic energy. Native equipment adds shaft
work; it does not introduce kinetic-energy storage or transport.
"""

import numpy as np

from darts.engines import (
    index_vector,
    pipe_connection_indices,
    pipe_drift_flux_model,
    pipe_drift_flux_parameters,
    pipe_runtime,
    pipe_runtime_config,
    value_vector,
)
from darts.pipes.define_pipe_geometry import PipeGeometry
from darts.pipes.property_operators import (
    PipeInterfacialTensionOperators,
    PipePropertyOperators,
)
from darts.pipes.ramp_up_rate import RampUpRate
from darts.pipes.set_initial_conditions import (
    LinearAmbientTemperature,
    SingleAmbientTemperature,
)


class Pipe:
    """
    Configure a drift-flux pipe whose numerical state is owned by C++.

    Python specifies geometry, fluid properties, initial conditions and sources.
    Native code owns accepted and trial state, closures, momentum, local
    derivatives and phase-velocity publication. ``direct`` property evaluation
    reuses the configured PropertyContainer through the engine evaluator API;
    ``OBL`` uses its existing compiled property interpolator.

    Reconfigure before running after changing geometry or physical settings.
    Reconfiguration resets pipe momentum history; changing a source schedule
    without resetting history is supported by :meth:`configure_sources`.
    """

    g = 9.80665
    bhagwat_ghajar_drift_flux_models = ("bai_2023", "bhagwat_ghajar_2014")
    supported_drift_flux_models = (
        "shi_t2well",
        "tang_2019",
        "bravo_2027",
        *bhagwat_ghajar_drift_flux_models,
    )

    def __init__(
        self,
        pipe_name: str,
        pipe_geometry: PipeGeometry,
        physics,
        reservoir,
        initial_conditions: SingleAmbientTemperature | LinearAmbientTemperature,
        source_sinks: dict | None = None,
        immobile_phase_names: list[str] | None = None,
        drift_flux_model: str = "shi_t2well",
        tang_parameter_set: str = "olgas",
        friction_model: str | None = None,
        Cmax: float = 1.2,
        Fv: float = 1.0,
        prop_eval_method: str = "direct",
        diff_method: str = "OBL",
        eps_p: float = 1e-4,
        eps_temp: float = 0.1,
        eps_z: float = 0.00001,
        enable_profile_parameter: bool = True,
        enable_drift_velocity: bool = True,
        exclude_top_control_block_from_velocity: bool = False,
        verbose: bool = False,
        native_source_residuals: bool = False,
    ):
        """
        Configure pipe geometry, gas/liquid closures and native runtime options.

        :param pipe_name: Pipe name, matching the geometry and reservoir well.
        :param pipe_geometry: Segment geometry; lengths and diameter are in m.
        :param physics: Pipe physics and its configured thermodynamic evaluators.
        :param reservoir: Reservoir or composite mesh containing the pipe cells.
        :param initial_conditions: Initial pipe state in physical segment order.
        :param source_sinks: Named RampUpRate sources belonging to this pipe.
                            These supply momentum; component/energy residuals
                            require native_source_residuals or a custom RHS hook.
        :param immobile_phase_names: Additional phases with zero pipe velocity,
                                    such as Ice. Phases outside np_fl are also
                                    immobile. Separate blockage physics is absent.
        :param drift_flux_model: shi_t2well for Holmes/Shi/T2Well; tang_2019 for
                                 Tang's all-inclination closure; bai_2023 for the
                                 CO2-specific B&G-family variant; bhagwat_ghajar_2014
                                 for the original B&G variant; bravo_2027 for
                                 Bravo's vertical gas/liquid equations 11-12.
                                 Bravo (Geothermics 143, 103862;
                                 DOI 10.1016/j.geothermics.2026.103862) uses
                                 water/nitrogen data at 20-180 degC; application
                                 to hotter flashing steam is extrapolation.
        :param tang_parameter_set: Tang coefficients: olgas or tuffp.
        :param friction_model: colebrook_white or wang_2014. None selects Wang
                               for Bai and Colebrook-White otherwise. Wang is
                               the supercritical-CO2 correlation adopted by Bai;
                               its Darcy factor is converted to Fanning units.
        :param Cmax: Shi maximum profile parameter, restricted to [1, 1.5].
                     Reference choices are 1.2 in the ECLIPSE treatment reported
                     by Shi et al., Drift-Flux Modeling of Two-Phase Flow in
                     Wellbores, and 1.0 in Tonken et al., A transient geothermal
                     wellbore simulator. Other values need physical calibration.
        :param Fv: Shi flooding-velocity multiplier; defaults to 1 and can be
                   calibrated against observations.
        :param prop_eval_method: direct uses configured property evaluators;
                                 OBL uses the compiled property interpolator.
                                 Interpolation near phase boundaries can produce
                                 small nonzero saturations for absent phases and
                                 destabilize velocities. Refine interpolation or
                                 use direct evaluation if this occurs. For OBL,
                                 output_props must contain sPHASE, rhoPHASE,
                                 muPHASE and xCOMPONENT_in_PHASE_mass for each
                                 mobile phase and fluid component.
        :param diff_method: OBL uses current engine operator derivatives;
                            numerical perturbs endpoint states. Accepted-state
                            drift/friction coefficients stay fixed. Compressor
                            edges use full numerical derivatives in either mode.
        :param eps_p: Numerical pressure perturbation [bar].
        :param eps_temp: Numerical thermal-primary-variable perturbation: K for
                         PT, or the configured enthalpy units for PH.
        :param eps_z: Numerical overall mole-fraction perturbation.
        :param enable_profile_parameter: If False, set the profile parameter to 1.
        :param enable_drift_velocity: If False, set drift velocity to zero.
        :param exclude_top_control_block_from_velocity: Use the neighboring
            physical segment's phase properties at the control edge, retaining
            both endpoint pressures in momentum. This avoids flashing an
            artificial wellhead PH pair: a rate-control row can have its own
            pressure but the first physical segment's enthalpy, producing
            nonphysical temperature or saturation in the control cell.
        :param verbose: Print pipe-configuration information.
        :param native_source_residuals: Assemble prescribed inflow component and
            energy sources natively, including enthalpy and potential energy.
            Do not duplicate these sources in a custom model RHS. Prescribed
            outflow residuals are not implemented by this option.
        """
        if pipe_name != pipe_geometry.pipe_name:
            raise ValueError("Pipe and geometry names must agree")
        pc = physics.property_containers[0]
        immobile = set(immobile_phase_names or [])
        if immobile - set(physics.phases):
            raise ValueError("An immobile phase is absent from the configured physics")
        mobile = [
            phase for phase in physics.phases[: pc.np_fl] if phase not in immobile
        ]
        if set(mobile) not in ({'G', 'L'}, {'G', 'L_a', 'L_b'}):
            raise ValueError("Pipe mobile phases must be G/L or G/L_a/L_b")
        self.name, self.geometry = pipe_name, pipe_geometry
        self.physics, self.reservoir = physics, reservoir
        self.initial_conditions = initial_conditions
        self.g_idx = physics.phases.index('G')
        self.n_mobile_phases = len(mobile)
        self.mobile_phase_indices = [self.g_idx]
        if self.n_mobile_phases == 2:
            self.l_idx = physics.phases.index('L')
            self.mobile_phase_indices.append(self.l_idx)
        else:
            self.la_idx, self.lb_idx = (
                physics.phases.index('L_a'),
                physics.phases.index('L_b'),
            )
            self.mobile_phase_indices.extend([self.la_idx, self.lb_idx])
        self.isothermal = not physics.thermal
        if self.isothermal and pc.temperature is None:
            raise ValueError(
                "Isothermal pipe physics requires a prescribed temperature"
            )
        self.system_temperature = pc.temperature
        self.p_idx = physics.vars.index('pressure')
        self.source_sinks = {} if source_sinks is None else source_sinks
        self.native_source_residuals = native_source_residuals
        if native_source_residuals and any(
            source.inflow_or_outflow != 'inflow'
            for source in self.source_sinks.values()
        ):
            raise NotImplementedError(
                'Native prescribed residuals currently support inflow only'
            )
        for source in self.source_sinks.values():
            if not isinstance(source, RampUpRate) or source.pipe_name != pipe_name:
                raise ValueError("Momentum sources must belong to this pipe")
        if drift_flux_model not in self.supported_drift_flux_models:
            raise ValueError(f"Unsupported drift flux model {drift_flux_model!r}")
        if tang_parameter_set not in ('olgas', 'tuffp'):
            raise ValueError("Tang parameter set must be olgas or tuffp")
        inclination = np.asarray(pipe_geometry.inclination_angle_radian)
        if drift_flux_model == 'shi_t2well':
            if np.any(np.cos(inclination) < 0) or not 1 <= Cmax <= 1.5:
                raise ValueError(
                    "Shi requires downward/horizontal geometry and Cmax in [1, 1.5]"
                )
        if drift_flux_model == 'bravo_2027' and np.any(
            np.abs(np.sin(inclination)) > 1e-10
        ):
            raise ValueError("Bravo drift requires vertical geometry")
        self.drift_flux_model, self.tang_parameter_set = (
            drift_flux_model,
            tang_parameter_set,
        )
        self.friction_model = friction_model or (
            'wang_2014' if drift_flux_model == 'bai_2023' else 'colebrook_white'
        )
        if self.friction_model not in ('colebrook_white', 'wang_2014'):
            raise ValueError("Unsupported pipe friction model")
        if prop_eval_method not in ('direct', 'OBL') or diff_method not in (
            'numerical',
            'OBL',
        ):
            raise ValueError("Unsupported pipe property or differentiation method")
        self.prop_eval_method, self.diff_method = prop_eval_method, diff_method
        self.eps_p, self.eps_temp, self.eps_z = eps_p, eps_temp, eps_z
        self.enable_profile_parameter, self.enable_drift_velocity = (
            enable_profile_parameter,
            enable_drift_velocity,
        )
        self.exclude_top_control_block_from_velocity = (
            exclude_top_control_block_from_velocity
        )
        self.Cmax, self.Fv = Cmax, Fv
        self.native = None
        self.pumps = []
        self.compressors = []
        if verbose:
            print(f'** Model of the pipe "{pipe_name}" is created!')

    def configure_native(self, block_ids=None, connection_ids=None):
        """
        Configure native storage and explicit mesh identities before a run.

        :param block_ids: Global segment block IDs in physical pipe order.
        :param connection_ids: One-way mesh connection IDs in physical pipe order.
        """
        physics, geometry = self.physics, self.geometry
        pc = physics.property_containers[0]
        well = self.reservoir.get_well(self.name)
        if well is None and (
            block_ids is None or self.exclude_top_control_block_from_velocity
        ):
            raise ValueError(
                "A standalone network pipe requires explicit block IDs and no wellhead exclusion"
            )
        cfg = pipe_runtime_config()
        cfg.thermal = physics.thermal
        cfg.n_vars, cfg.n_phases, cfg.n_components, cfg.n_ops = (
            physics.n_vars,
            physics.nph,
            pc.nc_fl,
            physics.n_ops,
        )
        cfg.phase_indices = index_vector(self.mobile_phase_indices)
        cfg.pressure_variable = self.p_idx
        operators = physics.reservoir_operators[0]
        cfg.pressure_operator, cfg.density_operator, cfg.saturation_operator = (
            operators.PRES_OP,
            operators.GRAV_OP,
            operators.SAT_OP,
        )
        blocks = (
            list(range(well.well_head_idx, well.well_head_idx + geometry.num_segments))
            if block_ids is None
            else list(block_ids)
        )
        if len(blocks) != geometry.num_segments or len(set(blocks)) != len(blocks):
            raise ValueError(
                "Pipe block IDs must be unique and match the segment count"
            )
        cfg.block_ids = index_vector(blocks)
        cfg.connection_ids = (
            pipe_connection_indices(physics.engine, cfg.block_ids)
            if connection_ids is None
            else index_vector(connection_ids)
        )
        cfg.distances = value_vector(geometry.z_p - geometry.z_m)
        cfg.transport_distances = value_vector(geometry.D)
        cfg.inclinations = value_vector(
            np.broadcast_to(
                geometry.inclination_angle_radian, geometry.num_interfaces
            ).copy()
        )
        cfg.area, cfg.perimeter = geometry.pipe_internal_A, geometry.perimeter
        parameters = pipe_drift_flux_parameters()
        parameters.model = {
            'shi_t2well': pipe_drift_flux_model.SHI,
            'tang_2019': pipe_drift_flux_model.TANG_TUFFP
            if self.tang_parameter_set == 'tuffp'
            else pipe_drift_flux_model.TANG_OLGAS,
            'bai_2023': pipe_drift_flux_model.BAI,
            'bhagwat_ghajar_2014': pipe_drift_flux_model.BHAGWAT_GHAJAR,
            'bravo_2027': pipe_drift_flux_model.BRAVO,
        }[self.drift_flux_model]
        parameters.diameter, parameters.relative_roughness = (
            geometry.pipe_ID,
            geometry.wall_roughness / geometry.pipe_ID,
        )
        parameters.gravity, parameters.profile_max, parameters.flooding_multiplier = (
            self.g,
            self.Cmax,
            self.Fv,
        )
        cfg.drift_flux = parameters
        cfg.enable_profile, cfg.enable_drift = (
            self.enable_profile_parameter,
            self.enable_drift_velocity,
        )
        cfg.exclude_control_properties = self.exclude_top_control_block_from_velocity
        if cfg.exclude_control_properties:
            cfg.control_property_segment = blocks.index(well.well_head_idx)
        cfg.wang_friction = self.friction_model == 'wang_2014'
        cfg.numerical_derivatives = self.diff_method == 'numerical'
        perturbations = np.full(physics.n_vars, self.eps_z)
        perturbations[self.p_idx] = self.eps_p
        if physics.thermal:
            perturbations[-1] = self.eps_temp
        cfg.perturbations = value_vector(perturbations)
        ift = getattr(pc, 'IFT_ev', None)
        self.ift_operators = (
            PipeInterfacialTensionOperators(ift, pc.nc_fl) if ift is not None else None
        )
        if self.prop_eval_method == 'direct':
            self.property_operators = PipePropertyOperators(
                pc, self.mobile_phase_indices, physics.n_vars
            )
            cfg.property_stride = self.property_operators.n_ops
            cfg.property_indices = index_vector(range(cfg.property_stride))
        else:
            if physics.n_state != physics.n_vars:
                raise NotImplementedError(
                    "Pipe property interpolation with history axes is not implemented"
                )
            self.property_operators = physics.property_itor[0]
            cfg.property_stride = int(
                getattr(physics, 'n_property_itor_ops', 0) or physics.n_ops
            )
            slots = physics.property_operators[0].props_idx
            required = []
            for phase_index in self.mobile_phase_indices:
                phase = physics.phases[phase_index]
                required.extend([f's{phase}', f'rho{phase}', f'mu{phase}'])
                required.extend(
                    f'x{component}_in_{phase}_mass'
                    for component in pc.components_name[: pc.nc_fl]
                )
            if set(required) - slots.keys():
                raise ValueError(
                    "The pipe property interpolator is missing required phase outputs"
                )
            cfg.property_indices = index_vector([slots[key] for key in required])
        native = pipe_runtime(cfg, self.property_operators)
        if well is not None:
            native.configure_well_boundary(well)
        if self.ift_operators is not None:
            native.set_interfacial_tension(self.ift_operators)
        for edge, pump, speed in self.pumps:
            native.add_pump(edge, pump, speed)
        for connection in self.compressors:
            native.add_compressor(*connection)
        self.native = native
        try:
            self.configure_sources()
        except Exception:
            self.native = None
            raise

    def add_pump(self, interface: int, pump, speed: float) -> None:
        """
        Attach a running incompressible liquid pump in physical pipe direction.

        :param interface: Zero-based connection between segments i and i+1.
        :param pump: Compiled head/efficiency characteristic, with SI flow and head.
        :param speed: Fixed speed in the characteristic's reference speed units.
        """
        if self.native is not None:
            raise RuntimeError("Attach pumps before configuring or evaluating the pipe")
        if not self.physics.thermal:
            raise ValueError("Pump coupling requires thermal physics for shaft work")
        if (
            not 0 <= interface < self.geometry.num_interfaces
            or any(edge == interface for edge, _, _ in self.pumps)
            or any(item[0] == interface for item in self.compressors)
        ):
            raise ValueError("Invalid or duplicate pump interface")
        self.pumps.append((interface, pump, speed))

    def add_compressor(
        self,
        interface: int,
        compressor,
        speed: float,
        inlet_properties,
        security_factor: float = 1.0,
    ) -> None:
        """
        Attach a gas compressor map at a prescribed running speed.

        Compressor connections use native finite differences of the complete
        EOS-backed calculation at configured pressure/composition/thermal steps.
        Other connections retain the selected differentiation method.
        Flash tolerances must resolve those perturbations and the OBL cell sizes.

        :param interface: Physical connection from segment i to segment i+1.
        :param compressor: Corrected mass-flow/speed pressure and temperature maps.
        :param speed: Actual rotational speed [rpm], strictly positive.
        :param inlet_properties: Evaluator returning inlet temperature [K] and gas mole fraction.
        :param security_factor: Multiplier (at least one) for the diagnostic surge flow.
        """
        if self.native is not None:
            raise RuntimeError(
                "Attach compressors before configuring or evaluating the pipe"
            )
        if not self.physics.thermal:
            raise ValueError(
                "Compressor coupling requires thermal physics for shaft work"
            )
        if not 0 <= interface < self.geometry.num_interfaces or any(
            item[0] == interface for item in self.pumps + self.compressors
        ):
            raise ValueError("Invalid or duplicate compressor interface")
        self.compressors.append(
            (interface, compressor, speed, inlet_properties, security_factor)
        )

    def apply_equipment_energy(self, engine, well, dt: float) -> None:
        """
        Add native shaft-work residuals and derivatives after engine assembly.
        """
        if self.pumps or self.compressors:
            self.native.apply_equipment_energy(engine, well, dt)

    def configure_sources(self):
        """
        Update prescribed source data without changing accepted momentum history.

        Ordinary RampUpRate momentum uses the source segment's phase properties.
        UpstreamRampUpRate supplies boundary-fluid momentum instead. Source rates
        are kmol/day, compositions are mole fractions, and molecular weights
        convert them to mass rates for the SI momentum calculation.
        """
        if self.native is None:
            return
        self.native.clear_sources()
        pc = self.physics.property_containers[0]
        for source in self.source_sinks.values():
            injection = source.inflow_or_outflow == 'inflow'
            mass = (
                float(np.dot(source.inj_fluid_props['composition'], pc.Mw))
                if injection
                else 0.0
            )
            upstream = hasattr(source, 'get_boundary_momentum_flux')
            momentum = (
                source.get_boundary_momentum_flux(
                    pc, self.geometry.pipe_internal_A, source.target_rate
                )
                if upstream
                else 0.0
            )
            self.native.add_source(
                source.segment_idx,
                source.target_rate,
                source.ramp_up_period,
                mass,
                upstream,
                momentum,
                injection,
            )
            if self.native_source_residuals:
                if not injection:
                    raise NotImplementedError(
                        'Native prescribed residuals currently support inflow only'
                    )
                self.native.add_prescribed_injection(
                    source.segment_idx,
                    source.target_rate,
                    source.ramp_up_period,
                    value_vector(source.inj_fluid_props['composition']),
                    mass,
                    source.inj_fluid_props.get('molar_enthalpy', 0.0),
                )

    def apply_prescribed_injections(self, engine, dt: float, time: float) -> None:
        """
        Assemble configured injection residuals in C++; omit matching custom RHS sources.
        """
        if self.native_source_residuals:
            self._ensure_native()
            self.native.apply_prescribed_injections(engine, dt, time)

    def _ensure_native(self):
        if self.native is None:
            self.configure_native()

    def _update_source_rates(self, iteration: int, time: float, update_attempt=True):
        if iteration == 0 and update_attempt:
            for source in self.source_sinks.values():
                source.update_current_molar_rate(time)

    def update_native(self, engine, well, dt: float, t: float, iteration: int):
        """
        Evaluate and publish native pipe velocities directly to the engine well.
        """
        self._ensure_native()
        self._update_source_rates(iteration, t)
        self.native.evaluate_engine(engine, well, dt, t, iteration)

    def reset_pipe_state(self):
        """
        Reset accepted and candidate native momentum history.
        """
        if self.__dict__.get('_network_managed', False):
            raise NotImplementedError(
                "Reset the complete model; independent connected-pipe history replay is unsupported"
            )
        if self.native is not None:
            self.native.reset()

    def invalidate_native(self):
        """
        Rebind geometry and block IDs on the next assembly after an engine reset.
        """
        self.native = None

    def accept_pipe_state(self):
        """
        Accept the candidate from a converged timestep.
        """
        self._ensure_native()
        self.native.accept()

    @property
    def is_first_first_iter(self) -> bool:
        """
        Whether the pipe has no accepted timestep history yet.
        """
        return self.native is None or self.native.accepted_steps == 0

    def eval_phase_vels(
        self, Xn_dfm_well, X_dfm_well, dt, simulation_time, iter_counter, flag
    ):
        """
        Reconstruct effective gas/liquid velocities [m/day] from local states.

        :param Xn_dfm_well: Accepted segment states, ordered block by block.
        :param X_dfm_well: Current segment states in the same order.
        :param dt: Timestep size [day].
        :param simulation_time: Time at the start of the timestep [day].
        :param iter_counter: Newton iteration within the attempt, starting at 0.
        :param flag: At iteration zero, 1 prepares the attempt from accepted
                     history; 0 reuses its frozen closures for perturbations.
                     Accepting a converged state is a separate operation.
        :return: Flattened gas velocities followed by effective-liquid velocities
                 [m/day], with one entry per interface in each group.
        """
        if self.__dict__.get('_network_managed', False):
            raise NotImplementedError(
                "Connected-pipe velocity reconstruction requires replay of the complete network"
            )
        self._ensure_native()
        self._update_source_rates(iter_counter, simulation_time, bool(flag))
        self.native.evaluate(
            value_vector(Xn_dfm_well),
            value_vector(X_dfm_well),
            dt,
            simulation_time,
            iter_counter,
            bool(flag),
            False,
            value_vector(),
        )
        return self.native.effective_velocities()

    def __getattr__(self, name: str):
        if name in {'vG', 'vL', 'vM', 'rhoM_face', 'rhoM_vM', 'C00', 'vD0'}:
            native = self.__dict__.get('native')
            if native is None:
                raise AttributeError(
                    f"Pipe diagnostic {name} requires an evaluated native state"
                )
            return native.diagnostic(name)
        raise AttributeError(name)
