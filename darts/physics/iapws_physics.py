from dartsflash.mixtures import IAPWS

from darts.physics.base.history_extension import HistoryField
from darts.physics.base.physics import (
    Iterable,
    PhysicsBase,
    timer_node,
)
from darts.physics.eos_physics import EoSPhysics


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

    mixture_type = IAPWS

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
