"""
Inlet fluid-property adapter for native compressor maps.
"""

import numpy as np

from darts.engines import operator_set_evaluator_iface


class CompressorInletProperties(operator_set_evaluator_iface):
    """
    Expose inlet temperature and gas mole fraction from the pipe property backend.

    Map interpolation, momentum and polytropic work are evaluated in C++.
    The property container determines temperature from either PT or PH states.

    :param property_container: Configured pipe fluid-property container.
    """

    def __init__(self, property_container):
        super().__init__()
        self.property_container = property_container
        self.gas_index = property_container.phases_name.index('G')

    def evaluate(self, state, values) -> int:
        pc = self.property_container
        pc.evaluate(np.asarray(state))
        np.asarray(values)[:] = [pc.temperature, pc.nu[self.gas_index]]
        return 0
