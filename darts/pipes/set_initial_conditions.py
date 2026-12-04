from numbers import Integral, Real
from typing import Literal

import numpy as np
from scipy.integrate import solve_ivp

from darts.pipes.define_pipe_geometry import PipeGeometry
from darts.pipes.units import *

g = 9.80665 * meter() / second() ** 2  # Gravitational acceleration


def _pipe_head_position_to_tvd(
    pipe_geom: PipeGeometry,
    pipe_head_position: int | float,
    pipe_head_position_type: Literal["segment_idx", "depth"],
) -> float:
    if isinstance(pipe_head_position, bool):
        raise TypeError("pipe_head_position must be a segment index or a depth")
    if pipe_head_position_type == "segment_idx":
        if not isinstance(pipe_head_position, Integral):
            raise TypeError("pipe_head_position must be an integer segment index")
        last_index = pipe_geom.num_segments - 1
        if pipe_head_position not in (0, last_index):
            raise ValueError(f"pipe_head_position must be 0 or {last_index}")
        return float(pipe_geom.TVD_segments[pipe_head_position])
    if pipe_head_position_type != "depth":
        raise ValueError(
            f"Unknown pipe_head_position_type: {pipe_head_position_type!r}"
        )
    if not isinstance(pipe_head_position, Real):
        raise TypeError("pipe_head_position must be a numeric depth")
    reference_depth = float(pipe_head_position)
    if not np.isfinite(reference_depth):
        raise ValueError("pipe_head_position must be a finite depth")
    return reference_depth


def _initial_fluid_at_depth(initial_conditions_dict: dict, depth: float):
    intervals = initial_conditions_dict["pipe_intervals"]
    for i in range(len(intervals) - 1, -1, -1):
        if intervals[i][0] <= depth <= intervals[i][1]:
            return (
                initial_conditions_dict["phases_names"][i],
                initial_conditions_dict["phases_compositions"][i],
            )
    raise ValueError(
        f"No initial fluid interval covers true vertical depth {depth:g} m"
    )


def _integrate_hydrostatic_pressure(
    dpdz,
    reference_depth: float,
    reference_pressure: float,
    target_depths,
) -> np.ndarray:
    """
    Integrate hydrostatic pressure from one reference depth to arbitrary depths.

    Target depths may be unordered, repeated, or non-monotonic along measured
    depth. This is required for U-shaped pipes, where the same true vertical
    depth occurs on both the descending and ascending legs.

    :param dpdz: Pressure-gradient callback accepted by ``scipy.solve_ivp``.
    :param reference_depth: True vertical depth at the pressure reference [m].
    :param reference_pressure: Pressure at ``reference_depth`` [bar].
    :param target_depths: True vertical depths at which pressure is requested [m].
    :return: Pressure at every target depth, in the original target order [bar].
    """
    target_depths = np.asarray(target_depths, dtype=float)
    if target_depths.ndim != 1 or target_depths.size == 0:
        raise ValueError("target_depths must be a non-empty one-dimensional array")
    if not np.all(np.isfinite(target_depths)):
        raise ValueError("target_depths must contain only finite values")

    pressures = np.full(target_depths.shape, float(reference_pressure))

    def integrate(mask: np.ndarray, descending: bool = False) -> None:
        if not np.any(mask):
            return

        unique_depths = np.unique(target_depths[mask])
        integration_depths = unique_depths[::-1] if descending else unique_depths
        solution = solve_ivp(
            dpdz,
            [reference_depth, integration_depths[-1]],
            [reference_pressure],
            t_eval=integration_depths,
        )
        if not solution.success:
            raise RuntimeError(
                f"Hydrostatic pressure integration failed: {solution.message}"
            )

        solution_pressures = solution.y[0]
        if descending:
            integration_depths = integration_depths[::-1]
            solution_pressures = solution_pressures[::-1]
        pressures[mask] = np.interp(
            target_depths[mask], integration_depths, solution_pressures
        )

    integrate(target_depths > reference_depth)
    integrate(target_depths < reference_depth, descending=True)
    return pressures


class SingleAmbientTemperature:
    """
    This class is used when the ambient temperature along the pipe is a single value, and so the temperature of
    the fluid in the pipe does not change along the pipe.
    """

    def __init__(
        self,
        pipe_name: str,
        pipe_geom: PipeGeometry,
        physics,
        ambient_temperature: float,
        pipe_head_pressure: float,
        pipe_head_position: int | float = 0.0,
        pipe_head_position_type: Literal["segment_idx", "depth"] = "depth",
        initial_conditions_dict: dict | None = None,
        verbose: bool = False,
    ):
        """
        :param pipe_name: Name of the pipe for which the initial conditions are going to be set
        :type pipe_name: str
        :param pipe_geom: Pipe geometry object
        :type pipe_geom: PipeGeometry
        :param physics: physics object is used for density calculations, etc.
        :param ambient_temperature: The temperature of the fluid surrounding the pipe
        :type ambient_temperature: float
        :param pipe_head_pressure: Pressure at the reference depth [bar].
        :param pipe_head_position: Reference TVD [m] or integer index of the first or last
            segment. The default is TVD 0. The fluid intervals must cover the depth range
            between the reference and the pipe.
        :param pipe_head_position_type: Interpret pipe_head_position as a TVD ('depth')
            or use the centroid of the indexed segment ('segment_idx').
        :param initial_conditions_dict: Initial fluid conditions in the pipe including the names of the phases present
        in the pipe, the composition of the phases [mole fractions], and the true vertical depth (TVD) intervals of the
        pipe in which those phases are present [meter].
        :type initial_conditions_dict: dict consisting three key-value pairs: list of strings, list of lists, list of lists
        :param verbose: Whether to display extra info about SingleAmbientTemperature
        :type verbose: boolean
        :return: Initial pressure and temperature profile along the pipe
        """
        assert pipe_name == pipe_geom.pipe_name, (
            "Pipe names for PipeGeometry and SingleAmbientTemperature are not identical!"
        )
        if initial_conditions_dict is None:
            raise TypeError("initial_conditions_dict is required")
        self.pipe_name = pipe_name
        self.pipe_geom = pipe_geom
        self.physics = physics
        self.ambient_temperature = ambient_temperature
        self.pipe_head_pressure = pipe_head_pressure
        self.pipe_head_position = pipe_head_position
        self.reference_depth = _pipe_head_position_to_tvd(
            pipe_geom, pipe_head_position, pipe_head_position_type
        )

        self.check_initial_fluid_conditions(initial_conditions_dict)
        self.initial_conditions_dict = initial_conditions_dict

        # Get initial conditions
        self.get_initial_temperature_profile()
        self.get_initial_pressure_profile()

        self.initial_conditions_vector = np.zeros(
            self.physics.n_vars * self.pipe_geom.num_segments
        )
        self.assemble_initial_conditions_vector()

        if verbose:
            print(
                f'** Initial conditions (SingleAmbientTemperature) of the pipe "{pipe_name}" are set!'
            )

    def check_initial_fluid_conditions(self, initial_conditions_dict):
        pc = self.physics.property_containers[0]
        for phase_name in initial_conditions_dict["phases_names"]:
            assert phase_name in pc.phases_name[: pc.np_fl], (
                f'The specified phase "{phase_name}" is not in the list of mobile phases defined in the physics!'
            )

        for phase_composition in initial_conditions_dict["phases_compositions"]:
            assert np.isclose(sum(phase_composition), 1, atol=1e-12, rtol=1e-12), (
                "Summation of initial fluid mole fractions must be equal to 1!"
            )
            assert len(phase_composition) == pc.nc, (
                "Number of specified initial fluid mole fractions must be equal to the number of components in the fluid!"
            )

        num_phase_compositions = len(initial_conditions_dict["phases_compositions"])
        num_phase_names = len(initial_conditions_dict["phases_names"])
        num_pipe_intervals = len(initial_conditions_dict["pipe_intervals"])

        assert num_pipe_intervals == num_phase_names == num_phase_compositions, (
            "Number of the specified pipe intervals and their corresponding fluid properties must be equal!"
        )

    def get_initial_temperature_profile(self):
        num_segments = self.pipe_geom.num_segments
        self.temp_init_segments = self.ambient_temperature * np.ones(num_segments)

    def get_initial_pressure_profile(self):
        pc = self.physics.property_containers[0]

        def dpdz(TVD, p):
            phase_name, composition = _initial_fluid_at_depth(
                self.initial_conditions_dict, TVD
            )
            density = pc.density_ev[phase_name].evaluate(
                p[0], self.ambient_temperature, composition[: pc.nc_fl]
            )

            return g * density * 1e-5  # Convert Pascal to bar

        p_seg_interfaces = _integrate_hydrostatic_pressure(
            dpdz,
            self.reference_depth,
            self.pipe_head_pressure,
            self.pipe_geom.TVD_seg_interfaces,
        )

        self.p_init_segments = p_seg_interfaces[0::2]
        # Pressures at interfaces are calculated. Maybe, they'll be used later.
        _p_init_interfaces = p_seg_interfaces[1::2]

    def assemble_initial_conditions_vector(self):
        self.initial_conditions_vector[0 :: self.physics.n_vars] = self.p_init_segments
        for var_idx in range(self.physics.nc - 1):
            for segment_idx in range(self.pipe_geom.num_segments):
                for interval_idx, pipe_interval in enumerate(
                    self.initial_conditions_dict["pipe_intervals"]
                ):
                    if (
                        pipe_interval[0]
                        <= self.pipe_geom.TVD_segments[segment_idx]
                        <= pipe_interval[1]
                    ):
                        self.initial_conditions_vector[
                            self.physics.n_vars * segment_idx + var_idx + 1
                        ] = self.initial_conditions_dict["phases_compositions"][
                            interval_idx
                        ][var_idx]

        if self.physics.thermal:
            self.initial_conditions_vector[
                self.physics.n_vars - 1 :: self.physics.n_vars
            ] = self.temp_init_segments

            if (
                self.physics.state_spec == self.physics.StateSpecification.PH
            ):  # replace T with H in the vector
                for seg_idx in range(self.pipe_geom.num_segments):
                    seg_state = self.initial_conditions_vector[
                        seg_idx * self.physics.n_vars : seg_idx * self.physics.n_vars
                        + self.physics.n_vars
                    ]
                    enth = self.physics.property_containers[0].compute_total_enthalpy(
                        seg_state
                    )
                    self.initial_conditions_vector[
                        seg_idx * self.physics.n_vars + self.physics.n_vars - 1
                    ] = enth


class LinearAmbientTemperature:
    """
    This class is used when the ambient temperature along the pipe changes linearly, and so the temperature of
    the fluid in the pipe changes linearly.
    """

    def __init__(
        self,
        pipe_name: str,
        pipe_geom: PipeGeometry,
        physics,
        pipe_head_pressure: float,
        pipe_head_temperature: float,
        temp_grad: float,
        pipe_head_position: int | float = 0.0,
        pipe_head_position_type: Literal["segment_idx", "depth"] = "depth",
        initial_conditions_dict: dict | None = None,
        verbose: bool = False,
    ):
        """
        :param pipe_name: Name of the pipe for which the initial conditions are going to be set
        :type pipe_name: str
        :param pipe_geom: Pipe geometry object
        :type pipe_geom: PipeGeometry
        :param physics: physics object is used for density calculations
        :param pipe_head_pressure: Pressure at the reference depth [bar].
        :param pipe_head_temperature: Temperature at the same reference depth [K].
        :param temp_grad: Temperature gradient [Kelvin/meter]
        :type temp_grad: float
        :param pipe_head_position: Reference TVD [m] or integer index of the first or last
            segment. The default is TVD 0. The fluid intervals must cover the depth range
            between the reference and the pipe.
        :param pipe_head_position_type: Interpret pipe_head_position as a TVD ('depth')
            or use the centroid of the indexed segment ('segment_idx').
        :param initial_conditions_dict: Initial fluid conditions in the pipe including the names of the phases present
        in the pipe, the composition of the phases [mole fractions], and the true vertical depth (TVD) intervals of the
        pipe in which those phases are present [meter].
        :type initial_conditions_dict: dict consisting three key-value pairs: list of strings, list of lists, list of lists
        :param verbose: Whether to display extra info about LinearAmbientTemperature
        :type verbose: boolean
        :return: Initial pressure and temperature profile along the pipe
        """
        assert pipe_name == pipe_geom.pipe_name, (
            "Pipe names for PipeGeometry and LinearAmbientTemperature are not identical!"
        )
        if initial_conditions_dict is None:
            raise TypeError("initial_conditions_dict is required")
        self.pipe_name = pipe_name
        self.pipe_geom = pipe_geom
        self.physics = physics
        self.pipe_head_pressure = pipe_head_pressure
        self.pipe_head_temperature = pipe_head_temperature
        self.temp_grad = temp_grad
        self.pipe_head_position = pipe_head_position
        self.reference_depth = _pipe_head_position_to_tvd(
            pipe_geom, pipe_head_position, pipe_head_position_type
        )

        self.check_initial_fluid_conditions(initial_conditions_dict)
        self.initial_conditions_dict = initial_conditions_dict

        # Get initial conditions
        self.get_initial_temperature_profile()
        self.get_initial_pressure_profile()

        self.initial_conditions_vector = np.zeros(
            self.physics.n_vars * self.pipe_geom.num_segments
        )
        self.assemble_initial_conditions_vector()

        if verbose:
            print(
                f'** Initial conditions (LinearAmbientTemperature) of the pipe "{pipe_name}" are set!'
            )

    def check_initial_fluid_conditions(self, initial_conditions_dict):
        pc = self.physics.property_containers[0]
        for phase_name in initial_conditions_dict["phases_names"]:
            assert phase_name in pc.phases_name[: pc.np_fl], (
                f'The specified phase "{phase_name}" is not in the list of mobile phases defined in the physics!'
            )

        for phase_composition in initial_conditions_dict["phases_compositions"]:
            assert np.isclose(sum(phase_composition), 1, atol=1e-12, rtol=1e-12), (
                "Summation of initial fluid mole fractions must be equal to 1!"
            )
            assert len(phase_composition) == pc.nc, (
                "Number of specified initial fluid mole fractions must be equal to the number of components in the fluid!"
            )

        num_phase_compositions = len(initial_conditions_dict["phases_compositions"])
        num_phase_names = len(initial_conditions_dict["phases_names"])
        num_pipe_intervals = len(initial_conditions_dict["pipe_intervals"])

        assert num_pipe_intervals == num_phase_names == num_phase_compositions, (
            "Number of the specified pipe intervals and their corresponding fluid properties must be equal!"
        )

    def get_initial_temperature_profile(self):
        self.temp_init_segments = np.array(
            self.pipe_head_temperature
            + self.temp_grad * (self.pipe_geom.TVD_segments - self.reference_depth)
        )
        self.temp_init_interfaces = np.array(
            self.pipe_head_temperature
            + self.temp_grad * (self.pipe_geom.TVD_interfaces - self.reference_depth)
        )  # Temperatures at interfaces are calculated even though they're not used in any part of the code.

        temp_init_seg_interfaces = np.zeros(
            self.pipe_geom.num_segments + self.pipe_geom.num_interfaces
        )
        temp_init_seg_interfaces[0::2] = self.temp_init_segments
        temp_init_seg_interfaces[1::2] = self.temp_init_interfaces
        self.temp_init_seg_interfaces = temp_init_seg_interfaces  # This is used to calculate pressures at segments and interfaces together even though the pressure values at interfaces are not used in any part of the code, but this variable is used for calculating initial pressure profile along the wellbore more easily.

    def get_initial_pressure_profile(self):
        pc = self.physics.property_containers[0]

        def dpdz(TVD, p):
            phase_name, composition = _initial_fluid_at_depth(
                self.initial_conditions_dict, TVD
            )
            temp = self.pipe_head_temperature + self.temp_grad * (
                TVD - self.reference_depth
            )
            density = pc.density_ev[phase_name].evaluate(
                p[0], temp, composition[: pc.nc_fl]
            )

            return g * density * 1e-5  # Convert Pas to bar

        p_seg_interfaces = _integrate_hydrostatic_pressure(
            dpdz,
            self.reference_depth,
            self.pipe_head_pressure,
            self.pipe_geom.TVD_seg_interfaces,
        )

        self.p_init_segments = p_seg_interfaces[0::2]
        # Pressures at interfaces are calculated. Maybe, they'll be used later.
        _p_init_interfaces = p_seg_interfaces[1::2]

    def assemble_initial_conditions_vector(self):
        self.initial_conditions_vector[0 :: self.physics.n_vars] = self.p_init_segments
        for var_idx in range(self.physics.nc - 1):
            for segment_idx in range(self.pipe_geom.num_segments):
                for interval_idx, pipe_interval in enumerate(
                    self.initial_conditions_dict["pipe_intervals"]
                ):
                    if (
                        pipe_interval[0]
                        <= self.pipe_geom.TVD_segments[segment_idx]
                        <= pipe_interval[1]
                    ):
                        self.initial_conditions_vector[
                            self.physics.n_vars * segment_idx + var_idx + 1
                        ] = self.initial_conditions_dict["phases_compositions"][
                            interval_idx
                        ][var_idx]

        if self.physics.thermal:
            self.initial_conditions_vector[
                self.physics.n_vars - 1 :: self.physics.n_vars
            ] = self.temp_init_segments

            if (
                self.physics.state_spec == self.physics.StateSpecification.PH
            ):  # replace T with H in the vector
                for seg_idx in range(self.pipe_geom.num_segments):
                    seg_state = self.initial_conditions_vector[
                        seg_idx * self.physics.n_vars : seg_idx * self.physics.n_vars
                        + self.physics.n_vars
                    ]
                    enth = self.physics.property_containers[0].compute_total_enthalpy(
                        seg_state
                    )
                    self.initial_conditions_vector[
                        seg_idx * self.physics.n_vars + self.physics.n_vars - 1
                    ] = enth
