from darts.engines import timer_node
from darts.physics.base.operator_evaluator import (
    PropertyOperators as BasePropertyOperators,
)
from darts.physics.base.operator_evaluator import (
    ThermalVarOperator,
    WellCtrlOperators,
)
from darts.physics.base.physics import PhysicsBase
from darts.physics.chemistry.fluid_space import (
    DirectFields,
    FluidFieldsEvaluator,
    FluidSpaceOperators,
)
from darts.physics.chemistry.operator_evaluator import (
    ConversionOperators,
    ReservoirOperators,
)


# Define our own operator evaluator class
class ElementBasedReactiveFlow(PhysicsBase):
    """
    This is the Physics class for element-based reactive flow.
    """

    def __init__(
        self,
        timer: timer_node,
        elements: list[str],
        phases: list[str],
        axes_step: list[float],
        axes_origin: list[float] = None,
        epsilon_z: float = 1e-9,
        sim_eps_multiplier: float = 10,
        extrapolation_flag: bool = True,
        cache: bool = True,
        fields_mode: str | None = None,
        composer: str = 'python',
        kinetic_fields: str = 'rates',
    ):
        """
        Constructor for ElementBasedReactiveFlow class.

        :param timer: Timer object.
        :param elements: List of elements.
        :param phases: List of phases.
        :param axes_step: Per-axis cell size [p_step, z_step_1, ..., z_step_{n_el-1}].
        :param axes_origin: Per-axis grid origin (defaults via Compositional).
        :param epsilon_z: Composition axis offset (default 1e-9).
        :param sim_eps_multiplier: Multiplier on epsilon_z to obtain sim_eps.
        :param extrapolation_flag: Enable extrapolation logic for z[last] < 0 (n_el >= 3).
        :param cache: Cache supporting points to disk between runs.
        :param fields_mode: Reservoir operator evaluation. ``None``: OBL table of the
            operators over the full state (default). ``'table'``: OBL table of the flash
            fields over the fluid sub-state only (no mineral axes) with exact analytic
            composition over the solid entries. ``'direct'``: per-cell flash with
            finite-difference gradients, no table. See :mod:`darts.physics.chemistry.fluid_space`.
            Pass it here (not as an attribute afterwards): parallel point-evaluation
            workers rebuild the physics from the constructor arguments.
        :param composer: Backend of the composition over the solid entries when
            ``fields_mode`` is set (ignored otherwise). ``'python'``: dual numbers in
            numpy on the host, with a CPU fields table also for a GPU engine (default).
            ``'native'``: the composition traced once into an operator program and run
            per cell by ``operator_set_program_evaluator`` (C++ on CPU, CUDA on GPU) on a
            fields table of the engine platform; needs ``fields_mode='table'``. The
            program keeps the constants of the laws as they are when the operators are
            created.
        :param kinetic_fields: The kinetics in the fields when ``fields_mode`` is set
            (ignored otherwise). ``'rates'``: the surface rate of each mineral, evaluated
            at the table nodes and interpolated (default). ``'log_kin_state'``: log10 of
            the saturation ratios and activities the kinetic laws read, the laws
            evaluated per cell, which keeps the relations between the saturation ratios
            of minerals that share species (e.g. calcite, dolomite and magnesite)
            between the table nodes; a law then provides ``kin_state_keys`` and takes
            the minimum as an argument of ``surface_rate()``, as ``KineticRate`` does.
            See :mod:`darts.physics.chemistry.fluid_space`.
        """
        if composer not in ('python', 'native'):
            raise ValueError(f"composer must be 'python' or 'native', got {composer!r}")
        vars = ["p"] + elements[:-1]
        self.initial_operators = {}
        self.output_property_containers = {}
        self.fields_mode = fields_mode
        self.composer = composer
        self.kinetic_fields = kinetic_fields
        self.fluid_fields_evaluators = {}

        super().__init__(
            components=elements,
            phases=phases,
            axes_step=axes_step,
            axes_origin=axes_origin,
            epsilon_z=epsilon_z,
            sim_eps_multiplier=sim_eps_multiplier,
            extrapolation_flag=extrapolation_flag,
            timer=timer,
            cache=cache,
        )
        self.vars = vars

    def set_operators(self):
        """
        Function to set operator objects: :class:`ReservoirOperators` for each of the reservoir regions,
        :class:`WellOperators` for the well segments, :class:`WellCtrlOperators` for well controls
        and a :class:`PropertyOperator` for the evaluation of properties.
        """
        self.check_property_containers()

        for region in self.regions:
            self.reservoir_operators[region] = ReservoirOperators(
                self.property_containers[region],
                self.thermal,
                extrapolation_flag=self.extrapolation_flag,
                dz=self.dz,
            )
            if self.fields_mode:
                # fluid-space evaluation: the reservoir operators are composed from flash
                # fields of the fluid sub-state (see _create_fluid_space_operators)
                self.fluid_fields_evaluators[region] = FluidFieldsEvaluator(
                    self.reservoir_operators[region], self.kinetic_fields
                )
            self.initial_operators[region] = ConversionOperators(
                self.property_containers[region],
                self.thermal,
                extrapolation_flag=self.extrapolation_flag,
                dz=self.dz,
            )
            self.property_operators[region] = BasePropertyOperators(
                self.output_property_containers[region],
                self.thermal,
                extrapolation_flag=self.extrapolation_flag,
                dz=self.dz,
            )
            # the output rates use the same kinetic laws, so their cache name carries the
            # same digest
            self.property_operators[region].cache_version = self.reservoir_operators[
                region
            ].cache_version.removeprefix(ReservoirOperators.CACHE_VERSION)

        self.well_ctrl_operators = WellCtrlOperators(
            self.property_containers[self.regions[0]],
            self.thermal,
            extrapolation_flag=self.extrapolation_flag,
            dz=self.dz,
        )

        self.thermal_var_operator = ThermalVarOperator(
            self.property_containers[self.regions[0]],
            self.thermal,
            is_pt=(self.state_spec <= PhysicsBase.StateSpecification.PT),
            extrapolation_flag=self.extrapolation_flag,
            dz=self.dz,
        )

    def add_property_region(
        self, property_container, output_property_container, region: int = 0
    ):
        super().add_property_region(property_container, region)
        self.output_property_containers[region] = output_property_container

    def _parallel_wrap_targets(self):
        """
        Chemistry has reservoir/initial/property per region, plus singular
        well_ctrl_operators and thermal_var_operator. There is no separate
        well_operators (acc_flux_w_itor aliases acc_flux_itor[0]).
        """
        targets = []
        for region in self.regions:
            if self.fields_mode:
                targets.append(('fluid_fields_evaluators', region))
            else:
                targets.append(('reservoir_operators', region))
            targets.append(('initial_operators', region))
            targets.append(('property_operators', region))
        targets.append(('well_ctrl_operators', None))
        targets.append(('thermal_var_operator', None))
        return targets

    def _create_fluid_space_operators(
        self, region, platform, itor_type, itor_precision, is_barycentric
    ):
        """
        Reservoir operator set of ``region`` composed from fluid-space fields
        (``self.fields_mode``). ``'table'`` interpolates the fields on an adaptive OBL
        grid over the fluid axes only, built by :meth:`create_interpolator` so cache,
        timers, hypercube cap and parallel point evaluation apply to it; ``'direct'``
        flashes every cell at every evaluation with finite-difference gradients. The
        engine operators and their exact gradients are composed per block from the
        fields (see :mod:`darts.physics.chemistry.fluid_space`):

        * ``composer='python'``: by :class:`FluidSpaceOperators` on the host, also for a
          GPU engine (through the host mirror), so the fields table is a CPU one;
        * ``composer='native'`` (``'table'`` only): by an
          ``operator_set_program_evaluator`` executing the traced composition on a
          fields table of the engine platform. The tracing :class:`FluidSpaceOperators`
          (a dual-number reference on the same table) and its program are kept in
          ``self.fluid_space_reference[region]`` and ``self.fluid_space_program[region]``.
        """
        if self.history.n_fields:
            raise NotImplementedError("fields_mode does not support history fields")
        native = self.composer == 'native'
        if native and self.fields_mode == 'direct':
            raise NotImplementedError(
                "composer='native' needs fields_mode='table' (the direct fields "
                "provider is evaluated in Python)"
            )
        if native and self.fields_mode == 'table':
            try:
                from darts.interpolators import operator_set_program_evaluator
            except ImportError as exc:
                raise ImportError(
                    "composer='native' needs darts.interpolators built with "
                    "operator_set_program_evaluator"
                ) from exc
        fields_ev = self.fluid_fields_evaluators[region]  # may be a ParallelEvaluator
        if self.fields_mode == 'table':
            provider, n_ops = self.create_interpolator(
                evaluator=fields_ev,
                timer_name=f'reservoir fields {region} interpolation',
                n_ops=fields_ev.n_fields,
                axes_step=[self.axes_step[a] for a in fields_ev.y_axes],
                axes_origin=[self.axes_origin[a] for a in fields_ev.y_axes],
                platform=platform if native else 'cpu',
                algorithm=itor_type,
                precision=itor_precision,
                region=f'{region}_fields1',  # field layout version, keeps caches apart
                is_barycentric=is_barycentric,
                include_history=False,
            )
        elif self.fields_mode == 'direct':
            provider, n_ops = DirectFields(fields_ev), fields_ev.n_fields
        else:
            raise ValueError(
                f"fields_mode must be 'table', 'direct' or None, got {self.fields_mode!r}"
            )
        self.fluid_fields_provider[region] = provider
        fluid_space_ops = FluidSpaceOperators(provider, n_ops, fields_ev, self.n_vars)
        if not native:
            return fluid_space_ops
        program = fluid_space_ops.trace()
        op_set = operator_set_program_evaluator(provider, program.to_native())
        self.fluid_space_reference[region] = fluid_space_ops
        self.fluid_space_program[region] = program
        if hasattr(op_set, 'init_timer_node'):
            self.create_itor_timers(op_set, f'reservoir {region} operator program')
        return op_set

    def set_interpolators(
        self,
        platform='cpu',
        itor_type='multilinear',
        itor_precision='d',
        is_barycentric: bool = False,
        parallel_evaluation: bool = False,
        n_workers: int = None,
        evaluator_factory_hook=None,
    ):
        """
        Function to set interpolator objects:
        - :class:`acc_flux_itor` main interpolator
        - :class:`comp_itor` initialization and porosity interpolator
        - :class:`property_itor` output property interpolator
        - :class:`well_ctrl_itor` well control interpolator
        - :class:`thermal_var_itor` well initialization interpolator
        :param platform: Platform to run the simulation
        :type platform: str (cpu or gpu)
        :param itor_type: Interpolator type
        :type itor_type: str (multilinear or linear)
        :param itor_precision: Interpolator precision
        :type itor_precision: str
        :param is_barycentric: Flag which turn on barycentric interpolation on Delaunay simplices
        :type is_barycentric: bool
        :param parallel_evaluation: Enable parallel batch evaluation via multiprocessing
        :type parallel_evaluation: bool
        :param n_workers: Number of worker processes (default: os.cpu_count())
        :type n_workers: int
        :param evaluator_factory_hook: Callable ``(attribute, region) -> factory`` for parallel evaluation
        :type evaluator_factory_hook: callable
        """
        # Optionally wrap every chemistry evaluator with ParallelEvaluator via a
        # single shared pool. Chemistry has no separate well_operators (well uses
        # acc_flux_itor[0]) but does have initial_operators per region.
        if parallel_evaluation:
            self._wrap_evaluators_parallel(
                self._parallel_wrap_targets(),
                evaluator_factory_hook,
                n_workers,
            )

        # Create actual accumulation and flux interpolator:
        # NOTE: every create_interpolator call passes region=str(region), exactly as
        # Compositional.set_interpolators does. The on-disk supporting-point cache
        # name is built from the evaluator CLASS name plus the shape parameters and
        # this tag, so without it the regions of a multi-region model -- whose
        # evaluators are all ReservoirOperators/ConversionOperators/PropertyOperators
        # of identical shape -- hash to ONE cache file and silently serve each other's
        # points. Regions differ precisely in their property container (kinetics,
        # rel perm, ...), so those points are not interchangeable.
        self.acc_flux_itor = {}
        self.fluid_fields_provider = {}
        self.fluid_space_reference = {}
        self.fluid_space_program = {}
        self.comp_itor = {}
        self.property_itor = {}
        for region in self.regions:
            if self.fields_mode:
                self.acc_flux_itor[region] = self._create_fluid_space_operators(
                    region, platform, itor_type, itor_precision, is_barycentric
                )
            else:
                self.acc_flux_itor[region], _ = self.create_interpolator(
                    evaluator=self.reservoir_operators[region],
                    timer_name=f'reservoir {region} interpolation',
                    n_ops=self.n_ops,
                    platform=platform,
                    algorithm=itor_type,
                    precision=itor_precision,
                    region=str(region),
                    is_barycentric=is_barycentric,
                )

            # ==============================================================================================================
            # Create initialization & porosity evaluator. This and the property interpolator are evaluated only from
            # host code (initialization, output), never by the engine: keep them on the CPU whatever the platform.
            self.comp_itor[region], n_comp_ops = self.create_interpolator(
                evaluator=self.initial_operators[region],
                timer_name=f'comp {region} interpolation',
                n_ops=len(self.initial_operators[region].props_name),
                platform='cpu',
                algorithm=itor_type,
                precision=itor_precision,
                region=str(region),
                is_barycentric=is_barycentric,
            )
            self.n_comp_itor_ops = n_comp_ops

            # ==============================================================================================================
            # Create property interpolator:
            self.property_itor[region], n_property_ops = self.create_interpolator(
                evaluator=self.property_operators[region],
                timer_name=f'property {region} interpolation',
                n_ops=len(self.property_operators[region].props_name),
                platform='cpu',
                algorithm=itor_type,
                precision=itor_precision,
                region=str(region),
                is_barycentric=is_barycentric,
            )
            self.n_property_itor_ops = n_property_ops
        self.acc_flux_w_itor = self.acc_flux_itor[0]

        # Well-control operators are evaluated on the host, one well state at a time: CPU whatever the platform.
        self.well_ctrl_itor, n_well_ctrl_ops = self.create_interpolator(
            self.well_ctrl_operators,
            n_ops=self.well_ctrl_operators.n_ops,
            timer_name='well controls interpolation',
            platform='cpu',
            algorithm=itor_type,
            precision=itor_precision,
        )
        self.n_well_ctrl_itor_ops = n_well_ctrl_ops
        self.thermal_var_itor, n_thermal_var_ops = self.create_interpolator(
            self.thermal_var_operator,
            n_ops=self.thermal_var_operator.n_ops,
            timer_name='well initialization',
            platform=platform,
            algorithm=itor_type,
            precision=itor_precision,
        )
        self.n_thermal_var_ops = n_thermal_var_ops
