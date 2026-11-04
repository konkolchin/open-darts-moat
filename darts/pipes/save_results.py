import os

import numpy as np
import pandas as pd

from darts.engines import index_vector, value_vector
from darts.models.darts_model import DartsModel
from darts.tools.hdf5_tools import load_hdf5_to_dict


def _get_full_overall_composition(state, pc):
    composition_state = state[1:-1] if pc.thermal else state[1:]
    return np.append(composition_state, 1.0 - np.sum(composition_state))


def _copy_property_value(value):
    if isinstance(value, np.ndarray):
        return value.copy()
    if isinstance(value, np.generic):
        return value.item()
    return value


def _append_unique(items, new_items):
    for item in new_items:
        if item not in items:
            items.append(item)


def _get_phase_rate_prop_names(phase_names):
    return [
        f"phase_{rate_type}_rate_{phase_name}"
        for rate_type in ("molar", "mass", "volumetric")
        for phase_name in phase_names
    ]


def _flatten_property_values(values):
    flattened_values = values.reshape(-1)
    try:
        return flattened_values.astype(float)
    except (TypeError, ValueError):
        return flattened_values


def _get_requested_well_properties(
    coupled_model: DartsModel,
    output_properties,
    include_overall_composition,
    include_phase_velocities,
    include_phase_rates,
):
    pc = coupled_model.physics.property_containers[0]
    primary_prop_names = list(coupled_model.physics.vars)
    secondary_prop_names = list(pc.output_props)
    phase_rate_prop_names = _get_phase_rate_prop_names(pc.phases_name)

    if output_properties is None:
        requested_props = []
        _append_unique(requested_props, primary_prop_names)
        _append_unique(requested_props, secondary_prop_names)
    else:
        if isinstance(output_properties, str):
            requested_props = [output_properties]
        else:
            requested_props = list(output_properties)
        if not all(isinstance(prop, str) for prop in requested_props):
            raise TypeError("All entries in output_properties must be strings.")

    if output_properties is None and "temperature" not in requested_props:
        requested_props.append("temperature")

    known_props = set(primary_prop_names)
    known_props.update(secondary_prop_names)
    known_props.update(["temperature", "z", "vG", "vL"])
    known_props.update(phase_rate_prop_names)
    unknown_props = [prop for prop in requested_props if prop not in known_props]
    if unknown_props:
        raise KeyError("Unknown well output properties: " + ", ".join(unknown_props))

    primary_prop_idxs = {
        prop: primary_prop_names.index(prop)
        for prop in requested_props
        if prop in primary_prop_names
    }
    requested_secondary_props = [
        prop
        for prop in requested_props
        if prop in secondary_prop_names and prop not in primary_prop_idxs
    ]

    return (
        primary_prop_idxs,
        requested_secondary_props,
        include_overall_composition,
        include_phase_velocities,
        include_phase_rates,
    )


def _pad_interface_values(interface_values, num_segments):
    segment_values = np.full(num_segments, np.nan, dtype=float)
    segment_values[: len(interface_values)] = interface_values
    return segment_values


def _get_upstream_interface_phase_props(segment_props, phase_velocity_matrix):
    num_interfaces, num_phases = phase_velocity_matrix.shape
    interface_props = np.zeros((num_interfaces, num_phases), dtype=float)

    for i in range(num_interfaces):
        for j in range(num_phases):
            if phase_velocity_matrix[i, j] >= 0:
                interface_props[i, j] = segment_props[i, j]
            else:
                interface_props[i, j] = segment_props[i + 1, j]

    return interface_props


def _evaluate_segment_phase_props(states, pc):
    num_segments = states.shape[0]
    saturations = np.zeros((num_segments, pc.nph), dtype=float)
    mass_densities = np.zeros((num_segments, pc.nph), dtype=float)
    molar_densities = np.zeros((num_segments, pc.nph), dtype=float)

    for i, state in enumerate(states):
        pc.evaluate(state)
        saturations[i, :] = pc.sat
        mass_densities[i, :] = pc.dens
        molar_densities[i, :] = pc.dens_m

    return saturations, mass_densities, molar_densities


def _get_phase_velocity_matrix(pipe, phase_velocities):
    num_interfaces = pipe.geometry.num_interfaces
    nph = pipe.physics.nph
    phase_velocity_matrix = np.zeros((num_interfaces, nph), dtype=float)

    vG = phase_velocities[:num_interfaces]
    vL = phase_velocities[num_interfaces:]
    phase_velocity_matrix[:, pipe.g_idx] = vG
    if pipe.n_mobile_phases == 2:
        phase_velocity_matrix[:, pipe.l_idx] = vL
    elif pipe.n_mobile_phases == 3:
        phase_velocity_matrix[:, pipe.la_idx] = vL
        phase_velocity_matrix[:, pipe.lb_idx] = vL

    return phase_velocity_matrix


def _get_phase_rates(pipe, states, phase_velocities, pc):
    saturations, mass_densities, molar_densities = _evaluate_segment_phase_props(
        states, pc
    )
    phase_velocity_matrix = _get_phase_velocity_matrix(pipe, phase_velocities)
    interface_saturations = _get_upstream_interface_phase_props(
        saturations, phase_velocity_matrix
    )
    interface_mass_densities = _get_upstream_interface_phase_props(
        mass_densities, phase_velocity_matrix
    )
    interface_molar_densities = _get_upstream_interface_phase_props(
        molar_densities, phase_velocity_matrix
    )

    volumetric_rates = (
        pipe.geometry.pipe_internal_A * interface_saturations * phase_velocity_matrix
    )
    mass_rates = volumetric_rates * interface_mass_densities
    molar_rates = volumetric_rates * interface_molar_densities

    return {
        "molar": molar_rates,
        "mass": mass_rates,
        "volumetric": volumetric_rates,
    }


def _evaluate_obl_properties(
    states: np.ndarray, physics, property_names: list[str], chunk_size: int = 4096
) -> dict[str, np.ndarray]:
    """
    Evaluate scalar output properties in bounded batches with the physics interpolator.

    :param states: Well states with shape (time, segment, interpolation variable).
    :param physics: Initialized physics with region-zero property operators.
    :param property_names: Names from the physics-managed property operator set.
    :param chunk_size: Maximum number of states in an interpolation batch.
                       The default of 4096 is a practical choice to reduce
                       Python-to-C++ call overhead while bounding memory use
                       for property values and derivatives; it is not a
                       benchmarked optimum or an accuracy parameter.
    :return: Property arrays with shape (time, segment).
    """
    if states.shape[-1] != physics.n_state:
        raise ValueError(
            "OBL export requires full interpolation states, including history variables."
        )
    if chunk_size < 1:
        raise ValueError("chunk_size must be positive.")
    prop_indices = physics.property_operators[0].props_idx
    missing = set(property_names) - prop_indices.keys()
    if missing:
        raise ValueError(
            f"Properties absent from the initialized OBL output operators: {sorted(missing)}"
        )
    flat_states = states.reshape(-1, states.shape[-1])
    n_ops = int(getattr(physics, 'n_property_itor_ops', 0) or physics.n_ops)
    result = {name: np.empty(len(flat_states)) for name in property_names}
    for start in range(0, len(flat_states), chunk_size):
        chunk = flat_states[start : start + chunk_size]
        values = value_vector(np.zeros(len(chunk) * n_ops))
        derivatives = value_vector(np.zeros(len(chunk) * n_ops * physics.n_state))
        physics.property_itor[0].evaluate_with_derivatives(
            value_vector(np.ascontiguousarray(chunk).ravel()),
            index_vector(np.arange(len(chunk), dtype=np.int32)),
            values,
            derivatives,
        )
        interpolated = np.asarray(values).reshape(len(chunk), n_ops)
        for name in property_names:
            result[name][start : start + len(chunk)] = interpolated[
                :, prop_indices[name]
            ]
    return {name: values.reshape(states.shape[:2]) for name, values in result.items()}


def _get_recorded_timesteps(coupled_model, saved_times):
    starts = np.asarray(coupled_model.ts_control.time, dtype=float)
    sizes = np.asarray(coupled_model.ts_control.time_step_size, dtype=float)
    saved_times = np.asarray(saved_times, dtype=float)
    if starts.shape != saved_times.shape or sizes.shape != saved_times.shape:
        raise ValueError(
            "Velocity reconstruction requires one recorded accepted timestep per saved well state."
        )
    if (
        not np.all(np.isfinite(starts))
        or not np.all(np.isfinite(sizes))
        or np.any(sizes <= 0)
        or not np.allclose(starts + sizes, saved_times, rtol=1e-12, atol=1e-14)
        or (len(starts) and not np.isclose(starts[0], 0.0, rtol=0, atol=1e-14))
        or not np.allclose(starts[1:], saved_times[:-1], rtol=1e-12, atol=1e-14)
    ):
        raise ValueError(
            "Recorded timesteps must form a complete history from initialization "
            "and align with the saved well states."
        )
    return starts, sizes


def save_dfm_well_props(
    well_name: str,
    coupled_model: DartsModel,
    output_properties=None,
    *,
    include_overall_composition: bool = False,
    include_phase_velocities: bool = False,
    include_phase_rates: bool = False,
    prop_eval_method: str = "OBL",
):
    """
    Store selected primary variables and phase properties of the well segments of the specified DFM well in a pickle
    file located in the output folder.

    :param well_name: Name of the well the properties of which will be saved
    :type well_name: str
    :param coupled_model: The instance of the DartsModel
    :type coupled_model: DartsModel
    :param output_properties: Optional property names to save. If omitted, primary
                              variables and PropertyContainer.output_props are saved.
    :param include_overall_composition: If True, save the full overall composition
                                        vector in column "z".
    :param include_phase_velocities: If True, evaluate and save vG and vL
                                     [m/day].
    :param include_phase_rates: If True, evaluate and save phase molar rates
                                [kmol/day], phase mass rates [kg/day], and phase
                                volumetric rates [m3/day].
    :param prop_eval_method: ``"direct"`` evaluates properties directly from property evaluators.
                             Use this mode if the pipe uses ``prop_eval_method="direct"``.
                             ``"OBL"`` evaluates properties using the initialized physics property
                             interpolator. Use this mode if the pipe uses ``prop_eval_method="OBL"``.
    :raises ValueError: If velocity or rate reconstruction is requested without
                        a complete accepted timestep history aligned with the saved states.

    """
    if prop_eval_method not in ("direct", "OBL"):
        raise ValueError("prop_eval_method must be 'direct' or 'OBL'.")
    # Find the index of the well in the cpp well list
    iw = None
    for idx, w in enumerate(coupled_model.reservoir.wells):
        if w.name == well_name:
            iw = idx
            break
    if iw is None:
        raise ValueError("The specified well name is not found!")

    # Get the time array, well primary variables, and other well info
    h5_well_file_path = coupled_model.well_filepath
    h5_well_dict = load_hdf5_to_dict(h5_well_file_path)

    # Get well geometry info
    num_segments = coupled_model.reservoir.wells[iw].num_segments
    cell_id = h5_well_dict["dynamic"]["cell_id"]
    well_head_idx = coupled_model.reservoir.wells[iw].well_head_idx
    well_bottom_idx = coupled_model.reservoir.wells[iw].well_bottom_idx
    well_segments_idxs = np.arange(well_head_idx, well_bottom_idx + 1)
    well_segments_idxs_in_well_h5 = coupled_model.output.find_values_in_an_array(
        well_segments_idxs, cell_id
    )

    time = h5_well_dict["dynamic"]["time"]
    X_well_h5 = h5_well_dict["dynamic"]["X"]
    X_well_segments = X_well_h5[:, well_segments_idxs_in_well_h5, :]
    num_timesteps = len(time)
    pc = coupled_model.physics.property_containers[0]

    (
        primary_prop_idxs,
        output_prop_names,
        include_overall_composition,
        include_phase_velocities,
        include_phase_rates,
    ) = _get_requested_well_properties(
        coupled_model,
        output_properties,
        include_overall_composition,
        include_phase_velocities,
        include_phase_rates,
    )

    data = {
        prop_name: X_well_segments[:, :, prop_idx].reshape(-1)
        for prop_name, prop_idx in primary_prop_idxs.items()
    }

    if include_overall_composition:
        data["z"] = [
            _get_full_overall_composition(X_well_segments[i, j, :], pc)
            for i in range(num_timesteps)
            for j in range(num_segments)
        ]

    should_evaluate_secondary_props = bool(output_prop_names)
    if should_evaluate_secondary_props and prop_eval_method == "OBL":
        output_prop_data = _evaluate_obl_properties(
            X_well_segments, coupled_model.physics, output_prop_names
        )
        data.update(
            {name: values.reshape(-1) for name, values in output_prop_data.items()}
        )
    elif should_evaluate_secondary_props:
        output_prop_data = {
            prop_name: np.empty((num_timesteps, num_segments), dtype=object)
            for prop_name in output_prop_names
        }

        output_prop_getters = {
            prop_name: pc.output_props[prop_name] for prop_name in output_prop_names
        }
        for i in range(num_timesteps):
            for j in range(num_segments):
                state = X_well_segments[i, j, :]
                pc.evaluate(state)

                for prop_name, get_prop_value in output_prop_getters.items():
                    output_prop_data[prop_name][i, j] = _copy_property_value(
                        get_prop_value()
                    )

        for prop_name, prop_values in output_prop_data.items():
            data[prop_name] = _flatten_property_values(prop_values)

    if include_phase_velocities or include_phase_rates:
        time_starts, time_step_sizes = _get_recorded_timesteps(coupled_model, time)
        pipe = coupled_model.wells[well_name]
        pipe.reset_pipe_state()
        iter_counter = 0
        flag = 1
        if include_phase_velocities:
            vG_data = np.empty((num_timesteps, num_segments), dtype=float)
            vL_data = np.empty((num_timesteps, num_segments), dtype=float)
        if include_phase_rates:
            phase_rate_data = {
                prop_name: np.empty((num_timesteps, num_segments), dtype=float)
                for prop_name in _get_phase_rate_prop_names(pc.phases_name)
            }

        for i, dt in enumerate(time_step_sizes):
            if i == 0:
                Xn_ms_well = coupled_model.wells[
                    well_name
                ].initial_conditions.initial_conditions_vector
            else:
                Xn_ms_well = X_well_segments[i - 1, :, :].flatten()
            X_ms_well = X_well_segments[i, :, :].flatten()

            phase_velocities = pipe.eval_phase_vels(
                Xn_ms_well, X_ms_well, dt, time_starts[i], iter_counter, flag
            )
            num_interfaces = pipe.geometry.num_interfaces
            if include_phase_velocities:
                vG_data[i, :] = _pad_interface_values(
                    phase_velocities[:num_interfaces], num_segments
                )
                vL_data[i, :] = _pad_interface_values(
                    phase_velocities[num_interfaces:], num_segments
                )
            if include_phase_rates:
                phase_rates = _get_phase_rates(
                    pipe, X_well_segments[i, :, :], phase_velocities, pc
                )
                for rate_type, rates in phase_rates.items():
                    for phase_idx, phase_name in enumerate(pc.phases_name):
                        prop_name = f"phase_{rate_type}_rate_{phase_name}"
                        phase_rate_data[prop_name][i, :] = _pad_interface_values(
                            rates[:, phase_idx], num_segments
                        )
            pipe.accept_pipe_state()

        if include_phase_velocities:
            data["vG"] = vG_data.reshape(-1)
            data["vL"] = vL_data.reshape(-1)
        if include_phase_rates:
            for prop_name, prop_values in phase_rate_data.items():
                data[prop_name] = prop_values.reshape(-1)

    data_frame = pd.DataFrame(data)

    # Save the data frame in a pickle file
    file_name = f"dfm_well_props_{well_name}.pkl"
    file_path = os.path.join(coupled_model.output_folder, file_name)
    data_frame.to_pickle(file_path)
