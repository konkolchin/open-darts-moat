from dartsflash.mixtures import IAPWS, DARTSFlash

from darts.physics.base.history_extension import HistoryField
from darts.physics.base.physics import (
    Iterable,
    PhysicsBase,
    timer_node,
)
from darts.physics.eos_physics import _DEFAULT_FLASH_TYPE, EoSPhysics


class IAPWSPhysics(EoSPhysics):
    """
    Implementation of EoS-based Physics with IAPWS-specific implementation
    - Inherited from EoSPhysics;
    - Composes a DARTS-flash IAPWS(Mixture) instance, attached separately via :meth:`set_mixture`
    - Checks physics consistency with EoS and flash definition (components, phases, state specification)

    Usage:
        physics = IAPWSPhysics(phases, timer, axes_step, ...)  # same args as EoSPhysics except component-related args
        mixture = IAPWS(iapws_ideal: bool = True, ice_phase: bool = False)
        mixture.init_*flash()                            # init_ptflash/init_pxflash/init_negativeflash
        physics.set_mixture(mixture)                     # checks components immediately
        physics.init_physics(...)                        # checks phases/correlations
    """

    def __init__(
        self,
        phases: list,
        timer: timer_node,
        axes_step: list[float],
        axes_origin: list[float] = None,
        state_spec: PhysicsBase.StateSpecification = PhysicsBase.StateSpecification.P,
        cache: bool = False,
        history_fields: Iterable[HistoryField] | None = None,
    ):
        """
        Constructor initializes EoSPhysics logic and attaches an IAPWS instance to flash_evs[0].
        #TODO: create cleaner logic for multiple regions

        :param phases: List of phase labels, expected in flash output order (see
            ``self.flash_evs[region][self.state_spec].flash_params.eos_order`` and
            per-EoS ``root_order``)
        """
        EoSPhysics.__init__(
            self,
            components=["H2O"],
            phases=phases,
            timer=timer,
            axes_step=axes_step,
            axes_origin=axes_origin,
            state_spec=state_spec,
            cache=cache,
            history_fields=history_fields,
        )

        self.flash_evs: dict[str | int | None, IAPWS] = {}

    def set_mixture(
        self,
        mixture: IAPWS,
        phases_to_eos: dict[tuple] = None,
        region: int = None,
        **init_flash_kwargs,
    ) -> None:
        """
        Attach a DARTS-flash IAPWS instance to this physics object, calling its
        ``init_flash(**init_flash_kwargs)`` here rather than requiring the caller to
        do so beforehand. Stores the result as ``self.flash_evs[region]``: a single
        IAPWS instance for a P/PT state_spec, or ``{PhysicsBase.StateSpecification.PT:
        <PT-IAPWS>, self.state_spec: <PX-IAPWS>}`` for a PH/PS one -- see
        ``EoSPhysics.set_mixture()`` / ``PropertyContainer.check_properties()``. For
        PH/PS, the PT-flash entry is ``mixture.get_copy()`` -- a second, independent
        instance carrying over the same configuration but not yet flash-initialized
        -- flash-initialized at PT instead of ``mixture``'s native type.

        Checks that the IAPWS components + salts match the Physics.components.
        - TODO: Phase labels in Physics object are consistent with phase types specified in IAPWS

        :param mixture: EoS-configured IAPWS instance, not yet flash-initialized --
                         this method calls ``init_flash()`` on it.
        :param phases_to_eos: Dictionary of phase labels to phase types, default is None which throws warning
        :param region: Key of property region in PropertyContainers, defaults to 0
        :param init_flash_kwargs: Forwarded to every ``init_flash()`` call this makes;
                         see ``EoSPhysics.set_mixture()``.
        """
        assert isinstance(mixture, IAPWS), "Provide an object of type dartsflash.IAPWS"

        # Assert that the physics' component list matches the composed IAPWS's ``comp_data``.
        assert list(self.components) == list(mixture.comp_data.species_with_salts), (
            f"Physics components {self.components} do not match mixture.comp_data.species_with_salts "
            f"{mixture.comp_data.species_with_salts}"
        )

        region = region if region is not None else 0
        flash_type = init_flash_kwargs.pop(
            'flash_type', _DEFAULT_FLASH_TYPE[self.state_spec]
        )

        if self.state_spec > PhysicsBase.StateSpecification.PT:
            pt_mixture = mixture.get_copy()
            mixture.init_flash(flash_type=flash_type, **init_flash_kwargs)
            pt_mixture.init_flash(
                flash_type=DARTSFlash.FlashType.PTFlash, **init_flash_kwargs
            )
            self.flash_evs[region] = {
                PhysicsBase.StateSpecification.PT: pt_mixture,
                self.state_spec: mixture,
            }
        else:
            mixture.init_flash(flash_type=flash_type, **init_flash_kwargs)
            self.flash_evs[region] = {self.state_spec: mixture}
