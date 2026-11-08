import warnings

import numpy as np
from dartsflash.mixtures import DARTSFlash, Mixture

from darts.physics.base.history_extension import HistoryField
from darts.physics.base.physics import (
    Iterable,
    PhysicsBase,
    timer_node,
)
from darts.physics.properties.eos_properties import (
    EoSDensity,
    EoSEnthalpy,
    EoSEntropy,
    EoSFugacity,
)

# Default DARTSFlash.FlashType set_mixture() requests for a given
# PhysicsBase.StateSpecification, when the caller's init_flash_kwargs doesn't
# override it with an explicit flash_type. PH/PS each require exactly their own
# matching PXFlash flash type. P/PT defaults to PTFlash, though PTFlash vs
# NegativeFlash is really a per-model choice
_DEFAULT_FLASH_TYPE = {
    PhysicsBase.StateSpecification.P: DARTSFlash.FlashType.PTFlash,
    PhysicsBase.StateSpecification.PT: DARTSFlash.FlashType.PTFlash,
    PhysicsBase.StateSpecification.PH: DARTSFlash.FlashType.PHFlash,
    PhysicsBase.StateSpecification.PS: DARTSFlash.FlashType.PSFlash,
}


class EoSPhysics(PhysicsBase):
    """
    Implementation of EoS-based Physics
    - Inherited from PhysicsBase only; constructor signature matches PhysicsBase exactly
    - Composes a DARTS-flash Mixture instance, attached separately via :meth:`set_mixture`
    - Checks physics consistency with EoS and flash definition (components, phases, state specification)

    Usage:
        physics = EoSPhysics(components, phases, timer, axes_step, ...)  # same args as PhysicsBase
        mixture = Mixture(comp_data=comp_data)
        mixture.set_vl_eos(...); mixture.set_aq_eos(...); ...
        mixture.init_*flash(eos_order=[...])                            # init_ptflash/init_pxflash/init_negativeflash
        physics.set_mixture(mixture)                                    # checks components immediately
        physics.init_physics(...)                                       # checks phases/correlations
    """

    mixture_type: type = Mixture  # type of the flash object set_mixture() accepts

    def __init__(
        self,
        components: list,
        phases: list,
        timer: timer_node,
        axes_step: list[float],
        axes_origin: list[float] = None,
        epsilon_z: float = 1e-9,
        sim_eps_multiplier: float = 10,
        extrapolation_flag: bool = True,
        state_spec: PhysicsBase.StateSpecification = PhysicsBase.StateSpecification.P,
        cache: bool = False,
        history_fields: Iterable[HistoryField] | None = None,
        share_flash_operators: bool = True,
    ):
        """
        Constructor initializes PhysicsBase only.
        Attach a Mixture separately via :meth:`set_mixture` once it has been built
        (components must match ``components`` here).

        :param phases: List of phase labels, expected in flash output order (see
            ``self.flash_evs[region][self.state_spec].flash_params.eos_order`` and
            per-EoS ``root_order``)
        :param share_flash_operators: If True (default here -- unlike the plain
            ``PhysicsBase`` default of False), all operator sets of a region share
            one FlashOperators instance (see :meth:`~darts.physics.base.physics.PhysicsBase.set_operators`).
            EoS-based flashes are expensive enough that avoiding redundant evaluations is
            worth the point-store bookkeeping, unlike simpler analytical flashes. If False,
            each operator set builds its own private FlashOperators with no cross-operator-set
            reuse of tabulated flash results.
        :type share_flash_operators: bool
        """
        PhysicsBase.__init__(
            self,
            components=components,
            phases=phases,
            timer=timer,
            axes_step=axes_step,
            axes_origin=axes_origin,
            epsilon_z=epsilon_z,
            sim_eps_multiplier=sim_eps_multiplier,
            extrapolation_flag=extrapolation_flag,
            state_spec=state_spec,
            cache=cache,
            history_fields=history_fields,
            share_flash_operators=share_flash_operators,
        )

        self.flash_evs: dict[str | int | None, Mixture] = {}

    def set_mixture(
        self,
        mixture: Mixture,
        phases_to_eos: dict[tuple] = None,
        region: int = None,
        **init_flash_kwargs,
    ) -> None:
        """
        Attach a DARTS-flash Mixture to this physics object, calling its
        ``init_flash(**init_flash_kwargs)`` here rather than requiring the caller to
        do so beforehand. Stores the result as ``self.flash_evs[region]``: a single
        Mixture for a P/PT state_spec, or ``{PhysicsBase.StateSpecification.PT:
        <PT-Mixture>, self.state_spec: <PX-Mixture>}`` for a PH/PS one -- see
        ``PropertyContainer.check_properties()``, which requires exactly this shape.
        For PH/PS, the PT-flash entry is ``mixture.get_copy()`` -- a second, independent
        instance carrying over the same EoS configuration but not yet flash-
        initialized -- flash-initialized at PT instead of ``mixture``'s native type.

        If a property container has been added for ``region`` already, its ``flash_ev`` is set to the result;
        otherwise, use :meth:`get_flash_ev` after ``add_property_region()``.

        A region added with ``add_property_region(..., flash_region=other)`` shares the FlashOperators of region
        ``other``, so it also shares its flash: pass the same ``mixture`` object as for ``other``, which must be set
        first, and its flash objects are reused (``init_flash_kwargs`` are not used). The region must be added
        before ``set_mixture()`` for this to apply.

        Checks that the Mixture components + salts match the Physics.components, which may be followed by
        explicit-solid components.
        - TODO: Phase labels in Physics object are consistent with phase types specified in Mixture

        :param mixture: EoS-configured Mixture (``set_vl_eos``/``set_aq_eos`` etc.
                         already called), not yet flash-initialized -- this method
                         calls ``init_flash()`` on it.
        :param phases_to_eos: Dictionary of phase labels to phase types, default is None which throws warning
        :param region: Key of property region in PropertyContainers, defaults to 0
        :param init_flash_kwargs: Forwarded to every ``init_flash()`` call this makes
                         (``mixture``'s native one and, for PH/PS, its PT-flash
                         clone's one) -- e.g. ``eos_order=[...]``. Pass
                         ``flash_type=...`` here to override the default flash type
                         selected for ``mixture``'s *native* call (e.g.
                         ``NegativeFlash`` instead of ``PTFlash`` for a P/PT physics);
                         the PT-flash clone's call always uses ``PTFlash`` regardless.
        """
        region = region if region is not None else 0

        # A region sharing the FlashOperators of another region shares its flash
        shared_region = self.flash_region.get(region, region)
        if shared_region != region:
            assert shared_region in self.flash_evs, (
                f"Region {region} shares the flash of region {shared_region}: call set_mixture() for region "
                f"{shared_region} first"
            )
            assert mixture is self.flash_evs[shared_region][self.state_spec], (
                f"Region {region} shares the flash of region {shared_region}: pass the same mixture object as "
                f"for region {shared_region}"
            )
            self.flash_evs[region] = self.flash_evs[shared_region]
            if region in self.property_containers:
                self.property_containers[region].flash_ev = self.flash_evs[region]
            return

        assert isinstance(mixture, self.mixture_type), (
            f"Provide an object of type dartsflash.{self.mixture_type.__name__}"
        )

        # Assert that the physics' component list matches the composed Mixture's ``comp_data``; explicit-solid
        # components, which darts-flash does not hold, may follow the fluid ones.
        species = list(mixture.comp_data.species_with_salts)
        assert list(self.components)[: len(species)] == species, (
            f"Physics components {self.components} do not start with mixture.comp_data.species_with_salts "
            f"{species}"
        )

        # Create instance of flash evaluators for state specification, as well as PT (in case of PH/PS formulation)
        self.flash_evs[region] = self.get_flash_evs(
            mixture, self.state_spec, **init_flash_kwargs
        )
        if region in self.property_containers:
            self.property_containers[region].flash_ev = self.flash_evs[region]

    @staticmethod
    def get_flash_evs(
        mixture: Mixture,
        state_spec: PhysicsBase.StateSpecification,
        **init_flash_kwargs,
    ) -> dict:
        """
        Initialize the flash(es) of ``mixture`` for ``state_spec`` and return them as the
        ``flash_ev`` dict that ``PropertyContainer.check_properties()`` requires: ``{state_spec:
        <Mixture>}`` for a P/PT state_spec, or ``{PhysicsBase.StateSpecification.PT: <PT-Mixture>,
        state_spec: <PX-Mixture>}`` for a PH/PS one. For PH/PS, the PT-flash entry is
        ``mixture.get_copy()`` -- a second, independent instance carrying over the same EoS
        configuration but not yet flash-initialized -- flash-initialized at PT instead of
        ``mixture``'s native type.

        Static, so that it also serves a PhysicsBase with a custom PropertyContainer, which
        does not go through :meth:`set_mixture`.

        :param mixture: EoS-configured Mixture, not yet flash-initialized -- this method calls
                         ``init_flash()`` on it.
        :param state_spec: State specification of the physics
        :param init_flash_kwargs: Forwarded to every ``init_flash()`` call this makes
                         (``mixture``'s native one and, for PH/PS, its PT-flash clone's one)
                         -- e.g. ``eos_order=[...]``. Pass ``flash_type=...`` here to override
                         the default flash type selected for ``mixture``'s *native* call (e.g.
                         ``NegativeFlash`` instead of ``PTFlash`` for a P/PT physics); the
                         PT-flash clone's call always uses ``PTFlash`` regardless.
        """
        flash_type = init_flash_kwargs.pop(
            'flash_type', _DEFAULT_FLASH_TYPE[state_spec]
        )

        if state_spec > PhysicsBase.StateSpecification.PT:
            # PH/PS-formulation: needs a second instance of the same mixture,
            # flash-initialized at PT instead of mixture's native state_spec.
            pt_mixture = mixture.get_copy()
            mixture.init_flash(flash_type=flash_type, **init_flash_kwargs)
            pt_mixture.init_flash(
                flash_type=DARTSFlash.FlashType.PTFlash, **init_flash_kwargs
            )
            return {
                PhysicsBase.StateSpecification.PT: pt_mixture,
                state_spec: mixture,
            }
        mixture.init_flash(flash_type=flash_type, **init_flash_kwargs)
        return {state_spec: mixture}

    def init_physics(
        self,
        discr_type: str = 'tpfa',
        platform: str = 'cpu',
        itor_type: str = 'multilinear',
        itor_precision: str = 'd',
        verbose: bool = False,
        is_barycentric: bool = False,
        n_solid: int | None = None,
        parallel_evaluation: bool = False,
        n_workers: int | None = None,
        evaluator_factory_hook=None,
        verbose_evaluators: bool = False,
    ):
        """
        Check that set_mixture() has been called and call PhysicsBase.init_physics() wrapper
        """
        assert len(self.flash_evs) > 0, (
            "No Mixture attached - call set_mixture() before init_physics()"
        )

        # Call PhysicsBase.init_physics() logic
        PhysicsBase.init_physics(
            self,
            discr_type=discr_type,
            platform=platform,
            itor_type=itor_type,
            itor_precision=itor_precision,
            verbose=verbose,
            is_barycentric=is_barycentric,
            n_solid=n_solid,
            parallel_evaluation=parallel_evaluation,
            n_workers=n_workers,
            evaluator_factory_hook=evaluator_factory_hook,
            verbose_evaluators=verbose_evaluators,
        )

    def get_flash_ev(self, region: int = None):
        """
        This class serves as flash_ev provider for PropertyContainer objects: return
        ``self.flash_evs[region]`` -- a dict keyed by PhysicsBase.StateSpecification
        (see :meth:`set_mixture`), directly usable as ``property_container.flash_ev``.

        :param region: Key of property region in PropertyContainers, defaults to 0
        """
        region = region if region is not None else 0
        return self.flash_evs[region]

    def get_density_ev_from_flash(self, phase_idx: int, region: int = None):
        """
        Get EoSDensity object that evaluates phase mass density for specified phase from FlashResults

        Evaluates from the current flash result, so it is only valid after the PropertyContainer has run its flash
        for the state. There is a plain-EoS route too, for evaluating at an arbitrary (p, T, x) without a flash
        (e.g. pipe/well initialization): ``EoSDensity(eos=..., root_flag=...)``.

        :param phase_idx: Phase index in flash output
        :param region: Key of property region in PropertyContainers, defaults to 0
        """
        region = region if region is not None else 0
        return EoSDensity(
            flash_ev=self.flash_evs[region][self.state_spec],
            phase_idx=phase_idx,
            flash_results_getter=lambda: self.property_containers[region].flash_results,
        )

    def get_enthalpy_ev_from_flash(self, phase_idx: int, region: int = None):
        """
        Get EoSEnthalpy object that evaluates phase enthalpy for specified phase from FlashResults

        Evaluates from the current flash result, so it is only valid after the PropertyContainer has run its flash
        for the state. There is a plain-EoS route too, for evaluating at an arbitrary (p, T, x) without a flash
        (e.g. pipe/well initialization): ``EoSEnthalpy(eos=..., root_flag=...)``.

        :param phase_idx: Phase index in flash output
        :param region: Key of property region in PropertyContainers, defaults to 0
        """
        region = region if region is not None else 0
        return EoSEnthalpy(
            flash_ev=self.flash_evs[region][self.state_spec],
            phase_idx=phase_idx,
            flash_results_getter=lambda: self.property_containers[region].flash_results,
        )

    def get_entropy_ev_from_flash(self, phase_idx: int, region: int = None):
        """
        Get EoSEntropy object that evaluates phase entropy for specified phase from FlashResults

        Evaluates from the current flash result, so it is only valid after the PropertyContainer has run its flash
        for the state. There is a plain-EoS route too, for evaluating at an arbitrary (p, T, x) without a flash
        (e.g. pipe/well initialization): ``EoSEntropy(eos=..., root_flag=...)``.

        :param phase_idx: Phase index in flash output
        :param region: Key of property region in PropertyContainers, defaults to 0
        """
        region = region if region is not None else 0
        return EoSEntropy(
            flash_ev=self.flash_evs[region][self.state_spec],
            phase_idx=phase_idx,
            flash_results_getter=lambda: self.property_containers[region].flash_results,
        )

    def get_fugacity_ev_from_flash(self, phase_idx: int, region: int = None):
        """
        Get EoSFugacity object that evaluates component fugacities for specified phase from FlashResults

        Evaluates from the current flash result, so it is only valid after the PropertyContainer has run its flash
        for the state. There is a plain-EoS route too, for evaluating at an arbitrary (p, T, x) without a flash
        (e.g. pipe/well initialization): ``EoSFugacity(eos=..., root_flag=...)``.

        :param phase_idx: Phase index in flash output
        :param region: Key of property region in PropertyContainers, defaults to 0
        """
        region = region if region is not None else 0
        return EoSFugacity(
            flash_ev=self.flash_evs[region][self.state_spec],
            phase_idx=phase_idx,
            flash_results_getter=lambda: self.property_containers[region].flash_results,
        )

    def evaluate_flash(
        self,
        state_spec: dict = None,
        compositions: dict = None,
        obl_interval_multiplier: float = 1.0,
        region: int = None,
    ):
        """
        Evaluate flash over the given state-spec and composition ranges.

        Any state-spec or composition variable that is omitted (or given as ``None``) is
        swept over its full OBL axis range, sampled at ``flash_sweep_n`` points, coarsened
        by ``obl_interval_multiplier``. This pre-evaluation sweep only controls how finely
        the flash is pre-tabulated; it is independent of the (unbounded) OBL grid itself.

        :param state_spec: Dict of state-spec values (e.g. {'p': ..., 'T': ...});
                            a missing/``None`` entry is swept over its OBL axis range
        :type state_spec: dict
        :param compositions: Dict of component mole fractions; a missing/``None`` entry is
                              swept over its OBL axis range
        :type compositions: dict
        :param obl_interval_multiplier: Multiplier to OBL axis intervals used for the sweep,
                                        default 1
        :type obl_interval_multiplier: float
        :param region: Property region, defaults to 0
        :type region: int
        :returns: Flash results, as returned by ``DARTSFlash.evaluate_flash()``
        """
        region = region if region is not None else 0
        flash_ev = self.get_flash_ev(region)[self.state_spec]

        flash_sweep_n = 1024

        # Copy caller-provided dicts so we don't mutate them in place
        state_spec = dict(state_spec) if state_spec is not None else {}
        compositions = dict(compositions) if compositions is not None else {}

        def sweep(axis_idx: int) -> np.ndarray:
            n = int(flash_sweep_n // obl_interval_multiplier)
            return (
                np.arange(n) * (self.axes_step[axis_idx] * obl_interval_multiplier)
                + self.axes_origin[axis_idx]
            )

        # Fill in unspecified state-spec variables from OBL axes
        state_vars = [self.vars[0], self.vars[-1]] if self.thermal else [self.vars[0]]
        for i, spec in enumerate(state_vars):
            if state_spec.get(spec) is None:
                axis_idx = 0 if i == 0 else -1
                state_spec[spec] = sweep(axis_idx)

        if not set(state_spec.keys()) <= set(state_vars):
            warnings.warn(
                f"Not all specified variables in state_spec are primary variables: "
                f"expected {state_vars}, got {list(state_spec.keys())}",
                stacklevel=2,
            )

        # Fill in unspecified compositions from OBL axes; last component is dependent
        compositions[self.components[-1]] = 1.0
        for i, comp in enumerate(self.components[:-1]):
            if compositions.get(comp) is None:
                compositions[comp] = sweep(i + 1)

        return flash_ev.evaluate_flash(
            state_spec=state_spec, compositions=compositions, mole_fractions=True
        )
