"""
Adapters from configured thermodynamics to native pipe property operators.
"""

import numpy as np

from darts.engines import operator_set_evaluator_iface


class PipeInterfacialTensionOperators(operator_set_evaluator_iface):
    """
    Adapt the configured IFT property to accepted gas/effective-liquid faces.

    Inputs contain rhoG, rhoL [kg/m3], then gas and liquid mass fractions.
    A two-liquid mixture has already been aggregated by the native runtime.
    The adapter evaluates only supplied two-phase faces and returns N/m.
    """

    def __init__(self, evaluator, n_components: int):
        super().__init__()
        if not callable(getattr(evaluator, 'evaluate', None)):
            raise TypeError('Pipe IFT requires a property with an evaluate method')
        self.evaluator = evaluator
        self.n_components = n_components

    def evaluate(self, state, values) -> int:
        point = np.asarray(state)
        nc = self.n_components
        if point.size != 2 + 2 * nc:
            raise ValueError('Pipe IFT input does not match its component count')
        values[0] = self.evaluator.evaluate(
            point[0], point[1], point[2 : 2 + nc], point[2 + nc :]
        )
        return 0

    def evaluate_batch(self, states, n_points: int, values, n_ops: int) -> int:
        if n_ops != 1:
            raise ValueError('Pipe IFT has exactly one output per face')
        nc = self.n_components
        points = np.asarray(states).reshape(n_points, 2 + 2 * nc)
        out = np.asarray(values).reshape(n_points)
        batch = getattr(self.evaluator, 'evaluate_batch', None)
        if callable(batch):
            result = np.asarray(
                batch(
                    points[:, 0],
                    points[:, 1],
                    points[:, 2 : 2 + nc],
                    points[:, 2 + nc :],
                )
            )
            if result.shape != (n_points,):
                raise ValueError('IFT batch property must return one value per face')
            out[:] = result
        else:
            for i in range(n_points):
                self.evaluate(points[i], out[i : i + 1])
        return 0


class PipePropertyOperators(operator_set_evaluator_iface):
    """
    Expose unmodified phase properties through the standard evaluator interface.

    The native runtime performs unit conversion, phase aggregation and transport.
    PropertyContainer remains the configured fluid-property backend.
    """

    def __init__(self, property_container, phase_indices: list[int], n_vars: int):
        super().__init__()
        self.property_container = property_container
        self.phase_indices = phase_indices
        self.n_vars = n_vars
        self.n_components = property_container.nc_fl
        self.phase_stride = 3 + self.n_components
        self.n_ops = len(phase_indices) * self.phase_stride

    def evaluate(self, state, values) -> int:
        pc = self.property_container
        pc.evaluate(np.asarray(state))
        out = np.asarray(values)
        mass_composition = pc.x_mass
        for local_phase, phase in enumerate(self.phase_indices):
            start = local_phase * self.phase_stride
            out[start : start + 3] = pc.sat[phase], pc.dens[phase], pc.mu[phase]
            out[start + 3 : start + self.phase_stride] = mass_composition[
                phase, : self.n_components
            ]
        return 0

    def evaluate_batch(self, states, n_points: int, values, n_ops: int) -> int:
        if n_ops != self.n_ops:
            raise ValueError("Pipe property operator count does not match its backend")
        points = np.asarray(states).reshape(n_points, self.n_vars)
        out = np.asarray(values).reshape(n_points, n_ops)
        for i in range(n_points):
            self.evaluate(points[i], out[i])
        return 0
