"""
Configured real-fluid EOS/PS-flash adapter for native compressor connections.
"""

import numpy as np

from darts.engines import operator_set_evaluator_iface
from darts.physics.properties.eos_properties import R


class CompressorThermodynamics(operator_set_evaluator_iface):
    """
    Supply raw thermodynamic outputs through the engine evaluator interface.

    Native code solves momentum, converts molar units, evaluates efficiency and
    work, and differentiates the complete connection. This adapter calls the
    configured property container and compiled EOS/PS flash; it performs no
    compressor constitutive calculation. EOS and PS flash must use the same
    fluid model, parameters and enthalpy/entropy references as the pipe.

    :param property_container: Pipe's fluid-property backend.
    :param eos: DARTS-flash gas EOS returning H/R and S/R, using bar and Kelvin.
    :param ps_flash: Independent matching DARTS-flash configured as PSFlash.
    :param gas_phase_index: Gas phase position in PS-flash results.
    """

    def __init__(self, property_container, eos, ps_flash, gas_phase_index: int = 0):
        super().__init__()
        from dartsflash.dartsflash import DARTSFlash
        from dartsflash.libflash import EoS

        if ps_flash.flash_type != DARTSFlash.FlashType.PSFlash:
            raise ValueError("Compressor thermodynamics requires a configured PS flash")
        pc = property_container
        if list(ps_flash.comp_data.species_with_salts) != list(
            pc.components_name[: pc.nc_fl]
        ):
            raise ValueError("Compressor PS-flash components must match the pipe")
        if not 0 <= gas_phase_index < len(pc.phases_name):
            raise ValueError("Invalid compressor PS-flash gas phase index")
        if ps_flash is pc.flash_ev:
            raise ValueError(
                "Compressor PS flash must be independent of the pipe flash"
            )
        if not any(candidate is eos for candidate in ps_flash.eos.values()):
            raise ValueError("Compressor EOS must belong to its PS flash")
        self.property_container = pc
        self.eos, self.ps_flash = eos, ps_flash
        self.gas_phase_index = gas_phase_index
        self.inlet_gas_index = pc.phases_name.index('G')
        self.gas_root = EoS.RootFlag.MAX

    def evaluate(self, state, values) -> int:
        pc = self.property_container
        point, out = np.asarray(state), np.asarray(values)
        pc.evaluate(point[:-1])
        composition = pc.x[self.inlet_gas_index, : pc.nc_fl].copy()
        self.eos.set_root_flag(self.gas_root)
        entropy = self.eos.S(point[0], pc.temperature, composition) * R
        inlet_h = self.eos.H(point[0], pc.temperature, composition)
        if point[-1] == point[0]:
            out[0] = out[1] = inlet_h * R
            out[2] = pc.nu[self.inlet_gas_index]
            out[3:] = composition
            return 0
        status = self.ps_flash.evaluate(point[-1], entropy, composition)
        if status != 0:
            raise RuntimeError("Compressor PS flash failed")
        result = self.ps_flash.get_flash_results()
        self.eos.set_root_flag(self.gas_root)
        out[0] = inlet_h * R
        out[1] = self.eos.H(point[-1], result.temperature, composition) * R
        out[2] = result.nu[self.gas_phase_index]
        out[3:] = composition
        return 0
