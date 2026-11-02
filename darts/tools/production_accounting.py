"""
Production reporting from well tables, with model-aware input preparation.

One module deliberately contains both the DataFrame arithmetic and the
DARTS-aware inventory/flash calculations. ``Output.store_well_time_data`` prepares the inputs;
``calculate_production_accounting`` reports from saved tables alone.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from os import PathLike

import numpy as np
import pandas as pd

VALID_WELL_ROLES = {"producer", "injector"}
_PHASE_TYPES = {
    "oil": "oil",
    "gas": "gas",
    "v": "gas",
    "vapor": "gas",
    "vapour": "gas",
    "wat": "water",
    "water": "water",
    "aqueous": "water",
    "aq": "water",
}


def _accounting_configuration(output, phases, mode, factors, rs=None, rv=None):
    if mode == "auto":
        from darts.physics.black_oil import BlackOilProperties
        from darts.physics.dead_oil import DeadOilProperties

        modes = {
            "dead_oil"
            if isinstance(container, DeadOilProperties)
            else "black_oil"
            if isinstance(container, BlackOilProperties)
            else "compositional"
            for container in output.physics.property_containers.values()
        }
        if len(modes) != 1:
            raise ValueError(
                "Mixed accounting models across regions; specify accounting_mode explicitly"
            )
        mode = modes.pop()
    if mode not in {"compositional", "dead_oil", "black_oil"}:
        raise ValueError(
            "accounting_mode must be 'auto', 'compositional', 'dead_oil', or 'black_oil'"
        )
    if factors is not None and not isinstance(factors, Mapping):
        raise ValueError(
            "formation_volume_factors must be a mapping keyed by exact physics phase names"
        )
    if mode == "compositional":
        if factors or rs is not None or rv is not None:
            raise ValueError(
                "Compositional accounting uses flashes; formation-volume factors and Rs/Rv must be omitted"
            )
        return mode, {}, None, None
    factors = {} if factors is None else factors
    missing = sorted(set(phases) - set(factors))
    unknown = sorted(set(factors) - set(phases), key=str)
    if missing or unknown:
        raise ValueError(
            "formation_volume_factors must match physics phases exactly: "
            f"missing={missing}, unknown={unknown}"
        )
    fvf = {}
    for phase in phases:
        value = factors[phase]
        if (
            value is None
            or not np.isscalar(value)
            or isinstance(value, str | bytes | bool | np.bool_)
            or not np.isfinite(value)
            or value <= 0.0
        ):
            raise ValueError(
                f"formation_volume_factors[{phase!r}] must be a finite positive constant"
            )
        fvf[phase] = float(value)
    if mode == "dead_oil":
        if rs is not None or rv is not None:
            raise ValueError(
                "Dead-oil accounting has no dissolved gas or vaporized oil; omit Rs/Rv"
            )
        return mode, fvf, None, None
    phase_types = {phase: _PHASE_TYPES.get(phase.lower()) for phase in phases}
    recognized = [kind for kind in phase_types.values() if kind is not None]
    if len(recognized) != len(set(recognized)):
        raise ValueError(
            "Black-oil accounting requires unambiguous oil and gas phase names"
        )
    if not {"oil", "gas"} <= set(phase_types.values()):
        raise ValueError("Black-oil accounting requires oil and gas phases")
    if rs is None:
        raise ValueError(
            "solution_gas_oil_ratio (Rs) is required for black_oil accounting"
        )
    rv = 0.0 if rv is None else rv
    for name, value in (
        ("solution_gas_oil_ratio", rs),
        ("vaporized_oil_gas_ratio", rv),
    ):
        if (
            not np.isscalar(value)
            or isinstance(value, str | bytes | bool | np.bool_)
            or not np.isfinite(value)
            or value < 0.0
        ):
            raise ValueError(f"{name} must be a finite nonnegative constant")
    return mode, fvf, float(rs), float(rv)


def _working_frame(time_data, inplace: bool) -> pd.DataFrame:
    if isinstance(time_data, pd.DataFrame):
        return time_data if inplace else time_data.copy(deep=True)
    if isinstance(time_data, Mapping):
        return pd.DataFrame(time_data)
    raise TypeError("time_data must be a pandas DataFrame or mapping of columns")


def _require_columns(time_data: pd.DataFrame, columns: Sequence[str]) -> None:
    missing = [column for column in columns if column not in time_data.columns]
    if missing:
        raise KeyError("Missing required time-data columns: " + ", ".join(missing))


def _validate_time(time_data: pd.DataFrame) -> np.ndarray:
    """
    Return a validated, strictly increasing time vector in days.

    :param time_data: Well time-series data containing a ``time`` column.
    :type time_data: pandas.DataFrame
    :return: Time vector [day].
    :rtype: numpy.ndarray
    """
    _require_columns(time_data, ["time"])
    time = time_data["time"].to_numpy(dtype=float)
    if time.ndim != 1 or time.size == 0:
        raise ValueError("time must be a non-empty one-dimensional array")
    if not np.all(np.isfinite(time)):
        raise ValueError("time contains non-finite values")
    if np.any(np.diff(time) <= 0.0):
        raise ValueError("time must be strictly increasing")
    return time


def _cumulative_integral(
    rate: Sequence[float],
    time: Sequence[float],
    method: str = "trapezoidal",
) -> np.ndarray:
    """
    Integrate a rate time series using the requested reporting convention.

    :param rate: Rate values.
    :type rate: Sequence[float]
    :param time: Strictly increasing reporting times.
    :type time: Sequence[float]
    :param method: ``trapezoidal``, ``left``, or ``right`` integration.
    :type method: str
    :return: Cumulative integral beginning at zero.
    :rtype: numpy.ndarray
    """
    rate = np.asarray(rate, dtype=float)
    time = np.asarray(time, dtype=float)
    if rate.shape != time.shape:
        raise ValueError("rate and time must have the same shape")
    if rate.ndim != 1:
        raise ValueError("rate and time must be one-dimensional")
    if not np.all(np.isfinite(rate)):
        raise ValueError("rate contains non-finite values")
    dt = np.diff(time)
    if np.any(dt <= 0.0):
        raise ValueError("time must be strictly increasing")
    method = method.lower()
    if method == "trapezoidal":
        increments = 0.5 * (rate[:-1] + rate[1:]) * dt
    elif method == "left":
        increments = rate[:-1] * dt
    elif method == "right":
        increments = rate[1:] * dt
    else:
        raise ValueError("integration must be 'trapezoidal', 'left', or 'right'")
    return np.concatenate(([0.0], np.cumsum(increments)))


def _resolve_well_roles(
    time_data: pd.DataFrame,
    well_names: Sequence[str],
    component_names: Sequence[str],
    well_roles: Mapping[str, str] | None = None,
    tolerance: float = 1e-12,
) -> dict[str, str]:
    """
    Validate roles or infer fixed roles from signed component molar rates.

    :return: Mapping of every well to ``producer`` or ``injector``.
    :rtype: dict[str, str]
    """
    names = list(well_names)
    if well_roles is not None:
        roles = {str(name): str(role).lower() for name, role in well_roles.items()}
        missing = [name for name in names if name not in roles]
        extra = [name for name in roles if name not in names]
        invalid = {
            name: role for name, role in roles.items() if role not in VALID_WELL_ROLES
        }
        if missing or extra or invalid:
            raise ValueError(
                f"Invalid well_roles: missing={missing}, unknown={extra}, invalid={invalid}"
            )
        return {name: roles[name] for name in names}
    roles = {}
    for well in names:
        columns = [
            f"well_{well}_molar_rate_{component}_by_sum_perfs"
            for component in component_names
        ]
        _require_columns(time_data, columns)
        total_rate = time_data[columns].sum(axis=1).to_numpy(dtype=float)
        has_injection = np.any(total_rate > tolerance)
        has_production = np.any(total_rate < -tolerance)
        if has_injection and has_production:
            raise ValueError(
                f"Well {well!r} changes flow direction; provide well_roles explicitly."
            )
        if not has_injection and not has_production:
            raise ValueError(
                f"Cannot infer a role for zero-rate well {well!r}; provide well_roles explicitly."
            )
        roles[well] = "injector" if has_injection else "producer"
    return roles


def _calculate_field_totals(
    time_data: pd.DataFrame,
    well_roles: Mapping[str, str],
    phase_names: Sequence[str],
    integration: str = "trapezoidal",
    conditions: Sequence[str] = ("rc", "sc"),
    inplace: bool = False,
) -> pd.DataFrame:
    """
    Calculate field phase rates and cumulative volumes.

    For each phase and condition, add the following columns. ``{phase}`` is
    a physics phase name, and ``{condition}`` is ``rc`` (reservoir conditions)
    or ``sc`` (standard conditions):

    * ``field_{phase}_production_rate_{condition}``: gross production rate.
    * ``field_{phase}_injection_rate_{condition}``: injection rate.
    * ``field_{phase}_net_production_rate_{condition}``: production rate minus
      injection rate.
    * ``cumulative_{phase}_production_{condition}``: cumulative gross production.
    * ``cumulative_{phase}_injection_{condition}``: cumulative injection.
    * ``cumulative_{phase}_net_production_{condition}``: cumulative production
      minus cumulative injection.

    Rates are in m3/day and cumulative volumes in m3 at the indicated conditions.
    Cumulative volumes start at zero at the first reporting time and use the
    requested integration convention (trapezoidal by default).

    ``VRR`` is the total reservoir-condition injection rate divided by the total
    reservoir-condition production rate across phases. It is dimensionless and
    is NaN when the production rate is zero or negative.

    :return: Time data with field rates, cumulative volumes, and VRR.
    :rtype: pandas.DataFrame
    """
    result = _working_frame(time_data, inplace)
    time = _validate_time(result)
    invalid = {
        well: role for well, role in well_roles.items() if role not in VALID_WELL_ROLES
    }
    if invalid:
        raise ValueError(f"Invalid well roles: {invalid}")
    for condition in conditions:
        if condition not in {"rc", "sc"}:
            raise ValueError("conditions may contain only 'rc' and 'sc'")
        suffix = "at_wh" if condition == "rc" else "at_wh_sc"
        for phase in phase_names:
            columns = {
                well: f"well_{well}_volumetric_rate_{phase}_{suffix}"
                for well in well_roles
            }
            _require_columns(result, list(columns.values()))
            production_rate = np.zeros(len(result), dtype=float)
            injection_rate = np.zeros(len(result), dtype=float)
            for well, column in columns.items():
                signed_rate = result[column].to_numpy(dtype=float)
                if not np.all(np.isfinite(signed_rate)):
                    raise ValueError(f"Column {column!r} contains non-finite values")
                if well_roles[well] == "producer":
                    production_rate -= signed_rate
                else:
                    injection_rate += signed_rate
            net_rate = production_rate - injection_rate
            result[f"field_{phase}_production_rate_{condition}"] = production_rate
            result[f"field_{phase}_injection_rate_{condition}"] = injection_rate
            result[f"field_{phase}_net_production_rate_{condition}"] = net_rate
            for direction, rate_values in (
                ("production", production_rate),
                ("injection", injection_rate),
                ("net_production", net_rate),
            ):
                result[f"cumulative_{phase}_{direction}_{condition}"] = (
                    _cumulative_integral(rate_values, time, integration)
                )
    production = (
        result[[f"field_{phase}_production_rate_rc" for phase in phase_names]]
        .sum(axis=1)
        .to_numpy(dtype=float)
    )
    injection = (
        result[[f"field_{phase}_injection_rate_rc" for phase in phase_names]]
        .sum(axis=1)
        .to_numpy(dtype=float)
    )
    result["VRR"] = np.divide(
        injection,
        production,
        out=np.full(len(result), np.nan, dtype=float),
        where=production > 0.0,
    )
    return result


def _calculate_injected_pore_volumes(
    field_totals: pd.DataFrame,
    pore_volume: float,
    phase_names: Sequence[str],
    volume_condition: str = "rc",
    column_name: str = "injected_pv",
    inplace: bool = False,
) -> pd.DataFrame:
    """
    Add cumulative injected pore volumes from field totals.

    :return: Enriched field-total data.
    :rtype: pandas.DataFrame
    """
    result = _working_frame(field_totals, inplace)
    pore_volume = float(pore_volume)
    if not np.isfinite(pore_volume) or pore_volume <= 0.0:
        raise ValueError("pore_volume must be finite and positive")
    if volume_condition not in {"rc", "sc"}:
        raise ValueError("volume_condition must be 'rc' or 'sc'")
    columns = [
        f"cumulative_{phase}_injection_{volume_condition}" for phase in phase_names
    ]
    _require_columns(result, columns)
    result[column_name] = (
        result[columns].sum(axis=1).to_numpy(dtype=float) / pore_volume
    )
    return result


def _calculate_production_gor(
    time_data: pd.DataFrame,
    producer_wells: Sequence[str],
    gas_phase: str = "gas",
    oil_phase: str = "oil",
    inplace: bool = False,
) -> pd.DataFrame:
    """
    Add standard-condition GOR for producers and for the field.

    :return: Enriched time data.
    :rtype: pandas.DataFrame
    """
    result = _working_frame(time_data, inplace)
    gas_total = np.zeros(len(result), dtype=float)
    oil_total = np.zeros(len(result), dtype=float)
    required = []
    for well in producer_wells:
        required.extend(
            [
                f"well_{well}_volumetric_rate_{gas_phase}_at_wh_sc",
                f"well_{well}_volumetric_rate_{oil_phase}_at_wh_sc",
            ]
        )
    _require_columns(result, required)
    for well in producer_wells:
        gas_rate = np.abs(result[f"well_{well}_volumetric_rate_{gas_phase}_at_wh_sc"])
        oil_rate = np.abs(result[f"well_{well}_volumetric_rate_{oil_phase}_at_wh_sc"])
        gor = np.divide(
            gas_rate,
            oil_rate,
            out=np.full(len(result), np.nan, dtype=float),
            where=oil_rate > 0.0,
        )
        result[f"well_{well}_GOR_m3_m3"] = gor
        result[f"well_{well}_GOR_scf_bbl"] = gor * (35.31467 / 6.289811)
        gas_total += gas_rate
        oil_total += oil_rate
    field_gor = np.divide(
        gas_total,
        oil_total,
        out=np.full(len(result), np.nan, dtype=float),
        where=oil_total > 0.0,
    )
    result["field_GOR_m3_m3"] = field_gor
    result["field_GOR_scf_bbl"] = field_gor * (35.31467 / 6.289811)
    return result


def _calculate_volume_recovery_factors(
    field_totals: pd.DataFrame,
    stoiip: float,
    oil_phase: str = "oil",
    inplace: bool = False,
) -> pd.DataFrame:
    """
    Add gross/net volume-based oil RFs using the selected accounting route.

    :return: Enriched field-total data.
    :rtype: pandas.DataFrame
    """
    result = _working_frame(field_totals, inplace)
    produced_column = f"cumulative_{oil_phase}_production_sc"
    injected_column = f"cumulative_{oil_phase}_injection_sc"
    _require_columns(result, [produced_column, injected_column])
    produced = result[produced_column].to_numpy(dtype=float)
    injected = result[injected_column].to_numpy(dtype=float)
    stoiip = float(stoiip)
    if not np.isfinite(stoiip) or stoiip <= 0.0:
        raise ValueError("STOIIP must be finite and positive")
    result["RF_volume_gross"] = produced / stoiip
    result["RF_volume_net"] = (produced - injected) / stoiip
    result["STOIIP"] = stoiip
    return result


def _calculate_mass_recovery_factors(
    time_data: pd.DataFrame,
    initial_component_masses: Mapping[str, float],
    well_roles: Mapping[str, str],
    component_names: Sequence[str],
    integration: str = "trapezoidal",
) -> pd.DataFrame:
    """
    Return gross and net mass-based component recovery factors.

    :return: Component mass-accounting data.
    :rtype: pandas.DataFrame
    """
    time = _validate_time(time_data)
    result = pd.DataFrame({"time": time})
    for component in component_names:
        columns = {
            well: f"well_{well}_mass_rate_{component}_by_sum_perfs"
            for well in well_roles
        }
        _require_columns(time_data, list(columns.values()))
        production_rate = np.zeros(len(time_data), dtype=float)
        injection_rate = np.zeros(len(time_data), dtype=float)
        for well, column in columns.items():
            signed_rate = time_data[column].to_numpy(dtype=float)
            if not np.all(np.isfinite(signed_rate)):
                raise ValueError(f"Column {column!r} contains non-finite values")
            if well_roles[well] == "producer":
                production_rate -= signed_rate
            else:
                injection_rate += signed_rate
        produced = _cumulative_integral(production_rate, time, integration)
        injected = _cumulative_integral(injection_rate, time, integration)
        initial_mass = float(initial_component_masses[component])
        if not np.isfinite(initial_mass) or initial_mass <= 0.0:
            raise ValueError(
                f"Initial mass for {component!r} must be finite and positive"
            )
        result[f"field_{component}_production_mass_rate"] = production_rate
        result[f"field_{component}_injection_mass_rate"] = injection_rate
        result[f"cumulative_produced_mass_{component}"] = produced
        result[f"cumulative_injected_mass_{component}"] = injected
        result[f"cumulative_net_produced_mass_{component}"] = produced - injected
        result[f"initial_mass_{component}"] = initial_mass
        result[f"RF_mass_gross_{component}"] = produced / initial_mass
        result[f"RF_mass_net_{component}"] = (produced - injected) / initial_mass
    return result


def _fluid_definition(self) -> tuple[list[str], list[str]]:
    containers = self.physics.property_containers
    if not containers:
        raise ValueError("Production accounting requires a property container.")
    first = next(iter(containers.values()))
    components = list(first.components_name[: first.nc_fl])
    phases = list(first.phases_name[: first.np_fl])
    for region, container in containers.items():
        region_components = list(container.components_name[: container.nc_fl])
        region_phases = list(container.phases_name[: container.np_fl])
        if region_components != components or region_phases != phases:
            raise ValueError(
                "Production accounting requires identical fluid component and "
                f"phase ordering in every property region; region {region!r} differs."
            )
    return components, phases


def _pore_volumes(self) -> np.ndarray:
    n_cells = int(self.reservoir.n)
    volumes = np.asarray(self.reservoir.mesh.volume, dtype=float)[:n_cells]
    porosity = np.asarray(self.reservoir.mesh.poro, dtype=float)[:n_cells]
    if volumes.size != n_cells or porosity.size != n_cells:
        raise ValueError("Volume and porosity are required for every reservoir cell.")
    pore_volumes = volumes * porosity
    if not np.all(np.isfinite(pore_volumes)) or np.any(pore_volumes < 0.0):
        raise ValueError("Reservoir pore volumes must be finite and non-negative.")
    if np.sum(pore_volumes) <= 0.0:
        raise ValueError("Total reservoir pore volume must be positive.")
    return pore_volumes


def _region_ids(self) -> np.ndarray:
    n_cells = int(self.reservoir.n)
    region_ids = np.asarray(self.op_num, dtype=int)[:n_cells]
    if region_ids.size != n_cells:
        raise ValueError("A property-region number is required for every cell.")
    missing = sorted(set(region_ids) - set(self.physics.property_containers))
    if missing:
        raise ValueError(f"Missing property-container regions: {missing}.")
    return region_ids


def _resolve_well_regions(
    self, well_regions: Mapping[str, int] | None
) -> dict[str, int]:
    wells = list(self.reservoir.wells)
    containers = self.physics.property_containers
    if well_regions is not None:
        regions = {str(name): int(region) for name, region in well_regions.items()}
        missing = [well.name for well in wells if well.name not in regions]
        extra = [
            name
            for name in regions
            if name not in [well.name for well in self.reservoir.wells]
        ]
        invalid = {
            name: region for name, region in regions.items() if region not in containers
        }
        if missing or extra or invalid:
            raise ValueError(
                "Invalid well_regions: "
                f"missing={missing}, unknown={extra}, unavailable={invalid}."
            )
        return regions

    cell_regions = _region_ids(self)
    regions = {}
    for well in wells:
        perforation_cells = [int(perf[1]) for perf in well.perforations]
        if not perforation_cells:
            raise ValueError(
                f"Well {well.name!r} has no perforations; provide well_regions."
            )
        if min(perforation_cells) < 0 or max(perforation_cells) >= len(cell_regions):
            raise ValueError(
                f"Well {well.name!r} references an invalid reservoir cell."
            )
        connected_regions = set(cell_regions[perforation_cells].tolist())
        if len(connected_regions) != 1:
            raise ValueError(
                f"Well {well.name!r} connects property regions "
                f"{sorted(connected_regions)}; provide one well_regions entry."
            )
        regions[well.name] = connected_regions.pop()
    return regions


def _standard_phase_state(
    container, pressure: float, temperature: float, composition: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    # run_flash mutates temperature and phase arrays. In isothermal physics
    # temperature is also the next reservoir evaluation's input, not just output.
    previous_temperature = container.temperature
    previous_x, previous_nu = container.x, container.nu
    saved_x, saved_nu = previous_x.copy(), previous_nu.copy()
    flash_type = getattr(getattr(container, "flash_ev", None), "flash_type", 0)
    flash_type_value = getattr(flash_type, "value", flash_type)
    # PH/PS evaluators expose their PT sub-flash for prescribed surface P and T.
    evaluate_PT = (
        bool(getattr(container, "evaluate_PT_bool", False)) or flash_type_value > 0
    )
    try:
        active = np.asarray(
            container.run_flash(
                pressure,
                temperature,
                composition,
                evaluate_PT=evaluate_PT,
            ),
            dtype=int,
        )
        nu = np.asarray(container.nu, dtype=float).copy()
        x = np.asarray(container.x, dtype=float).copy()
        dens_m = np.zeros(container.np_fl, dtype=float)
        molecular_weights = np.asarray(container.Mw[: container.nc_fl], dtype=float)
        for phase_index in active:
            mixture_mw = float(np.dot(molecular_weights, x[phase_index]))
            if not np.isfinite(mixture_mw) or mixture_mw <= 0.0:
                raise ValueError(
                    "standard-condition phase molecular weight is invalid."
                )
            phase = container.phases_name[phase_index]
            density_evaluator = container.density_ev[phase]
            density_mode = getattr(density_evaluator, "evaluate_PT_bool", None)
            try:
                if evaluate_PT and density_mode is not None:
                    density_evaluator.evaluate_PT_bool = True
                density = float(
                    density_evaluator.evaluate(pressure, temperature, x[phase_index])
                )
            finally:
                if density_mode is not None:
                    density_evaluator.evaluate_PT_bool = density_mode
            dens_m[phase_index] = density / mixture_mw
            if not np.isfinite(dens_m[phase_index]) or dens_m[phase_index] <= 0.0:
                raise ValueError(
                    f"standard-condition molar density for phase {phase!r} is invalid."
                )
        return active, nu, x, dens_m
    finally:
        container.temperature = previous_temperature
        previous_x[:] = saved_x
        previous_nu[:] = saved_nu
        container.x, container.nu = previous_x, previous_nu


def _convert_rates_to_standard_conditions(
    self,
    time_data,
    standard_pressure: float = 1.013235,
    standard_temperature: float = 288.15,
    well_regions: Mapping[str, int] | None = None,
    inplace: bool = False,
    formation_volume_factors: Mapping[str, float] | None = None,
    solution_gas_oil_ratio: float = 0.0,
    vaporized_oil_gas_ratio: float = 0.0,
) -> pd.DataFrame:
    """
    Convert well streams by a compositional flash or supplied phase-volume factors.

    PH/PS flash evaluators use their PT override so ``standard_temperature`` is
    interpreted as temperature. Flash-backed densities use the same PT result.

    :param time_data: Well time-series data containing component molar rates.
    :type time_data: pandas.DataFrame or Mapping
    :param standard_pressure: Standard pressure [bar].
    :type standard_pressure: float
    :param standard_temperature: Standard temperature [K].
    :type standard_temperature: float
    :param well_regions: Optional property-container region for each well.
    :type well_regions: Mapping[str, int], optional
    :param inplace: Modify an input DataFrame when True.
    :type inplace: bool
    :param formation_volume_factors: Validated phase-name to constant FVF mapping
        [reservoir m3/standard m3]. None selects the compositional flash route.
    :type formation_volume_factors: Mapping[str, float], optional
    :param solution_gas_oil_ratio: Rs [standard gas m3/stock-tank oil m3].
    :type solution_gas_oil_ratio: float
    :param vaporized_oil_gas_ratio: Rv [stock-tank oil m3/standard gas m3].
    :type vaporized_oil_gas_ratio: float
    :return: Time data with standard-condition phase-volume rates.
    :rtype: pandas.DataFrame
    """
    components, phases = _fluid_definition(self)
    result = _working_frame(time_data, inplace)
    if formation_volume_factors is not None:
        for well in self.reservoir.wells:
            standard = {}
            for phase in phases:
                column = f"well_{well.name}_volumetric_rate_{phase}_at_wh"
                _require_columns(result, [column])
                rate = result[column].to_numpy(dtype=float)
                if not np.all(np.isfinite(rate)):
                    raise ValueError(f"Column {column!r} contains non-finite values")
                standard[phase] = rate / formation_volume_factors[phase]
            oil = next(
                (p for p in phases if _PHASE_TYPES.get(p.lower()) == "oil"), None
            )
            gas = next(
                (p for p in phases if _PHASE_TYPES.get(p.lower()) == "gas"), None
            )
            if oil is not None and gas is not None:
                oil_rate, gas_rate = standard[oil].copy(), standard[gas].copy()
                standard[oil] = oil_rate + vaporized_oil_gas_ratio * gas_rate
                standard[gas] = gas_rate + solution_gas_oil_ratio * oil_rate
            for phase, rate in standard.items():
                result[f"well_{well.name}_volumetric_rate_{phase}_at_wh_sc"] = rate
        return result
    # Recompute with the requested conditions rather than reuse stale SC columns.
    regions = _resolve_well_regions(self, well_regions)
    n_times = len(result)

    for well in self.reservoir.wells:  # calculate rates per well!
        columns = [
            f"well_{well.name}_molar_rate_{component}_by_sum_perfs"
            for component in components
        ]
        missing = [column for column in columns if column not in result]
        if missing:
            raise KeyError("Missing required time-data columns: " + ", ".join(missing))
        component_rates = result[columns].to_numpy(dtype=float).T
        if not np.all(np.isfinite(component_rates)):
            raise ValueError(f"Component rates for well {well.name!r} are non-finite.")
        total_rate = np.sum(
            component_rates, axis=0
        )  # total number of moles being produced / day
        phase_rates = {phase: np.zeros(n_times, dtype=float) for phase in phases}
        container = self.physics.property_containers[regions[well.name]]

        # calcualte molar fraction
        for component_index, component in enumerate(components):
            result[f"well_{well.name}_molar_fraction_{component}"] = np.divide(
                component_rates[component_index],
                total_rate,
                out=np.zeros(n_times, dtype=float),
                where=np.abs(total_rate) > 0.0,
            )  # convert molar rates to molar fractions

        # per time step take the molar fraction and flash it at standard conditiosn
        for time_index, signed_total_rate in enumerate(total_rate):
            if abs(signed_total_rate) <= 0.0:
                continue
            composition = component_rates[:, time_index] / signed_total_rate
            if np.any(composition < -1e-10) or not np.isclose(np.sum(composition), 1.0):
                raise ValueError(
                    f"Component rates for well {well.name!r} do not define a valid "
                    f"composition at row {time_index}."
                )
            composition = np.maximum(composition, 0.0)
            composition /= np.sum(composition)  # zc
            active, nu, _, dens_m = _standard_phase_state(
                container,
                float(standard_pressure),
                float(standard_temperature),
                composition,
            )  # determine what phases the molar stream flashes into at standard conditions
            for phase_index in active:
                phase = phases[phase_index]
                phase_rates[phase][time_index] = (
                    signed_total_rate * nu[phase_index] / dens_m[phase_index]
                )  # sum(comp_rates) * phase_fraction / molar_phase_density --> (mol/day)/(mol/sm3) = sm3/day

        for phase, rates in phase_rates.items():
            result[f"well_{well.name}_volumetric_rate_{phase}_at_wh_sc"] = rates

    return result


def _calculate_reservoir_inventory(
    self,
    standard_pressure: float = 1.013235,
    standard_temperature: float = 288.15,
    oil_phase: str | None = "oil",
    ts_idx: int = 0,
) -> dict:
    """
    Calculate regional phase volumes, component masses, and standard oil volume.

    :param standard_pressure: Reference pressure [bar].
    :type standard_pressure: float
    :param standard_temperature: Reference temperature [K].
    :type standard_temperature: float
    :param oil_phase: Phase treated as stock-tank oil, or None to calculate
        only pore volume, reservoir phase volumes, and component masses.
    :type oil_phase: str, optional
    :param ts_idx: Saved reservoir timestep index; zero selects the initial state
        and -1 selects the last saved state. Inventories include the regional
        pressure-dependent rock-compaction factor used in fluid accumulation.
    :type ts_idx: int
    :return: Inventory and its saved reporting time [day].
    :rtype: dict
    """
    components, phases = _fluid_definition(self)
    if oil_phase is not None and oil_phase not in phases:
        raise ValueError(f"Phase {oil_phase!r} is required to calculate STOIIP.")
    pore_volumes = _pore_volumes(self)
    region_ids = _region_ids(self)
    variable_names = list(self.physics.vars)
    times, properties = self.output_properties(
        output_properties=variable_names, ts_idx=ts_idx, engine=False
    )
    states = np.column_stack(
        [
            np.asarray(properties[name], dtype=float).reshape(-1)[: self.reservoir.n]
            for name in variable_names
        ]
    )
    if states.shape != (self.reservoir.n, len(variable_names)) or not np.all(
        np.isfinite(states)
    ):
        raise ValueError(
            "Saved reservoir state must contain finite values for every reservoir cell."
        )
    phase_volumes = dict.fromkeys(phases, 0.0)
    component_masses = dict.fromkeys(components, 0.0)
    oil_volume_standard = np.nan if oil_phase is None else 0.0
    total_pore_volume = 0.0

    for region in np.unique(region_ids):
        container = self.physics.property_containers[int(region)]
        molecular_weights = np.asarray(container.Mw[: container.nc_fl], dtype=float)
        oil_index = phases.index(oil_phase) if oil_phase is not None else None
        for cell in np.flatnonzero(region_ids == region):
            container.evaluate(states[cell].copy())
            rock_compaction = getattr(container, "rock_compr_ev", None)
            compaction = (
                float(rock_compaction.evaluate(float(states[cell, 0])))
                if rock_compaction is not None
                else 1.0
            )
            if not np.isfinite(compaction) or compaction <= 0.0:
                raise ValueError(f"Invalid rock-compaction factor in cell {cell}.")
            cell_pore_volume = pore_volumes[cell] * compaction
            total_pore_volume += cell_pore_volume
            saturation = np.asarray(
                container.sat[: container.np_fl], dtype=float
            ).copy()
            dens_m = np.asarray(container.dens_m[: container.np_fl], dtype=float).copy()
            phase_composition = np.asarray(container.x, dtype=float).copy()
            if not (
                np.all(np.isfinite(saturation))
                and np.all(np.isfinite(dens_m))
                and np.all(np.isfinite(phase_composition))
            ):
                raise ValueError(
                    f"Invalid initial properties in reservoir cell {cell}."
                )

            for phase_index, phase in enumerate(phases):
                phase_volume = cell_pore_volume * max(saturation[phase_index], 0.0)
                phase_volumes[phase] += phase_volume
                if phase_volume == 0.0:
                    continue
                if dens_m[phase_index] <= 0.0:
                    raise ValueError(
                        f"Non-positive molar density for phase {phase!r} in cell {cell}."
                    )
                phase_moles = phase_volume * dens_m[phase_index]
                phase_mass = (
                    phase_moles * phase_composition[phase_index] * molecular_weights
                )
                for component_index, component in enumerate(components):
                    component_masses[component] += phase_mass[component_index]

            if oil_index is None:
                continue
            reservoir_oil_moles = (
                cell_pore_volume * saturation[oil_index] * dens_m[oil_index]
            )
            if reservoir_oil_moles <= 0.0:
                continue
            oil_composition = phase_composition[oil_index].copy()
            active, nu, _, standard_dens_m = _standard_phase_state(
                container,
                float(standard_pressure),
                float(standard_temperature),
                oil_composition,
            )
            if oil_index in active:
                oil_volume_standard += (
                    reservoir_oil_moles * nu[oil_index] / standard_dens_m[oil_index]
                )

    return {
        "time": float(np.asarray(times).reshape(-1)[0]),
        "pore_volume": float(total_pore_volume),
        "phase_volumes_reservoir": {
            key: float(value) for key, value in phase_volumes.items()
        },
        "component_masses": {
            key: float(value) for key, value in component_masses.items()
        },
        "oil_volume_standard": float(oil_volume_standard),
    }


def _prepare_accounting_data(
    output,
    time_data,
    standard_pressure: float = 1.01325,
    standard_temperature: float = 288.15,
    well_roles: Mapping[str, str] | None = None,
    well_regions: Mapping[str, int] | None = None,
    formation_volume_factors: Mapping[str, float] | None = None,
    accounting_mode: str = "auto",
    solution_gas_oil_ratio: float | None = None,
    vaporized_oil_gas_ratio: float | None = None,
) -> dict:
    """
    Add standard-condition rates, inventories, and repeated reporting metadata.

    Compositional accounting flashes well streams at standard P/T and the initial
    oil phase for STOIIP. Dead-oil accounting divides RC phase rates and initial
    oil volume by user-supplied FVFs. Black-oil accounting also adds Rs times
    stock-tank oil flow to gas flow and Rv times standard gas-phase flow to oil.
    Initial STOIIP includes vaporized oil in initial gas when Rv is supplied.

    Adds well_{well}_volumetric_rate_{phase}_at_wh_sc [m3/day],
    initial_pore_volume [m3], initial_mass_{component} [kg],
    initial_volume_{phase}_rc [m3], and STOIIP [standard m3] for oil.
    Inventories include rock compaction at the saved initial state. Repeated
    metadata include molecular weights [kg/kmol], well roles, standard P/T
    [bar/K], accounting_mode, formation_volume_factor_{phase}
    [reservoir m3/standard m3], and
    black-oil Rs/Rv [standard m3/standard m3]. The standalone report calculates
    field totals, cumulatives, GOR, injected PV, and RF from these inputs.

    :param output: Output supplying reservoir data and fluid evaluators.
    :type output: darts.models.output.Output
    :param time_data: Well rates and reporting times.
    :type time_data: pandas.DataFrame or Mapping
    :param standard_pressure: Standard pressure [bar].
    :type standard_pressure: float
    :param standard_temperature: Standard temperature [K].
    :type standard_temperature: float
    :param well_roles: Optional producer/injector mapping.
    :type well_roles: Mapping[str, str], optional
    :param well_regions: Optional property region per compositional well flash.
    :type well_regions: Mapping[str, int], optional
    :param formation_volume_factors: Constants keyed by exact physics phase names,
        e.g. {"oil": 1.2, "wat": 1.01}. All defined phases must be supplied in FVF
        modes, with no extra keys. Values are reservoir m3/standard m3. Omit for
        compositional accounting.
    :type formation_volume_factors: Mapping[str, float], optional
    :param accounting_mode: auto, compositional, dead_oil, or black_oil. Auto
        recognizes DeadOilProperties and BlackOilProperties; other containers
        use compositional accounting. Override for custom containers.
    :type accounting_mode: str
    :param solution_gas_oil_ratio: Rs, required for black oil; zero is allowed.
    :type solution_gas_oil_ratio: float, optional
    :param vaporized_oil_gas_ratio: Rv for black oil; defaults to zero.
    :type vaporized_oil_gas_ratio: float, optional
    :return: Equal-length columns for DataFrame/CSV storage.
    :rtype: dict
    """
    for name, value in (
        ("standard_pressure", standard_pressure),
        ("standard_temperature", standard_temperature),
    ):
        if not np.isscalar(value) or not np.isfinite(value) or value <= 0.0:
            raise ValueError(f"{name} must be finite and positive")
    result = _working_frame(time_data, False)
    _validate_time(result)
    components, phases = _fluid_definition(output)
    mode, factors, rs, rv = _accounting_configuration(
        output,
        phases,
        accounting_mode,
        formation_volume_factors,
        solution_gas_oil_ratio,
        vaporized_oil_gas_ratio,
    )
    roles = _resolve_well_roles(
        result, [well.name for well in output.reservoir.wells], components, well_roles
    )
    result = _convert_rates_to_standard_conditions(
        output,
        result,
        standard_pressure,
        standard_temperature,
        well_regions,
        inplace=True,
        formation_volume_factors=factors if mode != "compositional" else None,
        solution_gas_oil_ratio=rs or 0.0,
        vaporized_oil_gas_ratio=rv or 0.0,
    )
    oil = next((p for p in phases if _PHASE_TYPES.get(p.lower()) == "oil"), None)
    gas = next((p for p in phases if _PHASE_TYPES.get(p.lower()) == "gas"), None)
    inventory = _calculate_reservoir_inventory(
        output,
        standard_pressure=standard_pressure,
        standard_temperature=standard_temperature,
        oil_phase=oil if mode == "compositional" else None,
    )
    result["initial_pore_volume"] = inventory["pore_volume"]
    for component, mass in inventory["component_masses"].items():
        result[f"initial_mass_{component}"] = mass
    for phase, volume in inventory["phase_volumes_reservoir"].items():
        result[f"initial_volume_{phase}_rc"] = volume
    molecular_weights = output.physics.property_containers[0].Mw
    for index, component in enumerate(components):
        result[f"molecular_weight_{component}"] = float(molecular_weights[index])
    for well, role in roles.items():
        result[f"well_{well}_role"] = role
    result["standard_pressure"] = standard_pressure
    result["standard_temperature"] = standard_temperature
    result["accounting_mode"] = mode
    for phase, factor in factors.items():
        result[f"formation_volume_factor_{phase}"] = factor
    if mode == "black_oil":
        result["solution_gas_oil_ratio"] = rs
        result["vaporized_oil_gas_ratio"] = rv
    if oil is not None:
        if mode == "compositional":
            result["STOIIP"] = inventory["oil_volume_standard"]
        else:
            result["STOIIP"] = inventory["phase_volumes_reservoir"][oil] / factors[oil]
            if mode == "black_oil" and rv:
                result["STOIIP"] += (
                    rv * inventory["phase_volumes_reservoir"][gas] / factors[gas]
                )
    return {column: result[column].to_numpy() for column in result}


def _constant_column_value(time_data: pd.DataFrame, column: str):
    _require_columns(time_data, [column])
    values = time_data[column].to_numpy()
    if pd.isna(values).any() or not np.all(values == values[0]):
        raise ValueError(
            f"Accounting metadata column {column!r} must be constant and non-null"
        )
    return values[0]


def calculate_production_accounting(
    time_data,
    components: Sequence[str] | None = None,
    integration: str = "trapezoidal",
    inplace: bool = False,
) -> pd.DataFrame:
    """
    Calculate a production report from an enriched well table without model objects.

    Generate inputs with ``Output.store_well_time_data(production_accounting=True)``.
    Required metadata includes ``initial_pore_volume``, ``initial_mass_{component}``,
    ``initial_volume_{phase}_rc``, ``well_{well}_role``, ``standard_pressure`` and
    ``standard_temperature`` and ``accounting_mode``. Metadata must remain constant
    throughout the table. FVF modes also require their saved conversion constants.
    Well phase volumetric rates at reservoir and standard conditions and component
    mass rates must be present; this function does not perform flashes.

    Returns the input columns plus field rates/cumulative volumes at both conditions,
    ``VRR``, ``injected_pv``, and gross/net component mass RF. For an ``oil`` phase,
    adds volume RF using ``STOIIP`` from the selected accounting route.
    Producer and field GOR are added when
    both ``gas`` and ``oil`` phases and at least one producer are present.
    Rate/volume column patterns follow :func:`_calculate_field_totals`.
    Component RF columns are ``RF_mass_gross_{component}`` and
    ``RF_mass_net_{component}``; volume RF columns are ``RF_volume_gross``
    and ``RF_volume_net``. Legacy simple/compositional column variants require
    regeneration with the current input-preparation API.
    All RFs, VRR and injected PV are dimensionless; GOR is reported in m3/m3 and scf/bbl.
    Cumulatives start at zero at the first reporting time. File writing and plotting
    are left to the caller.

    :param time_data: Enriched well data or a path to a CSV containing those columns.
    :type time_data: pandas.DataFrame or Mapping or str or os.PathLike
    :param components: Components for mass recovery, or None to select the heaviest
        using saved ``molecular_weight_{component}`` columns.
    :type components: Sequence[str], optional
    :param integration: ``trapezoidal``, ``left``, or ``right`` integration.
    :type integration: str
    :param inplace: Modify an input DataFrame when True; otherwise return a copy.
    :type inplace: bool
    :return: Production accounting table suitable for pandas plotting or CSV export.
    :rtype: pandas.DataFrame
    """
    if isinstance(time_data, str | PathLike):
        time_data = pd.read_csv(time_data)
    result = _working_frame(time_data, inplace)
    _validate_time(result)
    phases = [
        column.removeprefix("initial_volume_").removesuffix("_rc")
        for column in result
        if column.startswith("initial_volume_") and column.endswith("_rc")
    ]
    fluid_components = [
        column.removeprefix("initial_mass_")
        for column in result
        if column.startswith("initial_mass_")
    ]
    role_columns = [
        column
        for column in result
        if column.startswith("well_") and column.endswith("_role")
    ]
    if not phases or not fluid_components or not role_columns:
        raise ValueError(
            "Missing accounting phase, component, or well-role metadata. Generate "
            "inputs with store_well_time_data(production_accounting=True)."
        )
    for column in ("standard_pressure", "standard_temperature"):
        value = float(_constant_column_value(result, column))
        if not np.isfinite(value) or value <= 0.0:
            raise ValueError(f"{column} must be finite and positive")
    legacy = [
        column
        for column in result
        if column in {"STOIIP_simple", "STOIIP_compositional"}
        or column.startswith(("RF_volume_gross_", "RF_volume_net_"))
    ]
    if legacy:
        raise ValueError(
            "Legacy STOIIP/RF columns found; regenerate accounting inputs with the current API"
        )
    mode = str(_constant_column_value(result, "accounting_mode"))
    if mode == "auto":
        raise ValueError("Saved accounting_mode must be resolved, not 'auto'")
    if mode == "black_oil":
        _require_columns(result, ["solution_gas_oil_ratio", "vaporized_oil_gas_ratio"])
    factors = {
        column.removeprefix("formation_volume_factor_"): _constant_column_value(
            result, column
        )
        for column in result
        if column.startswith("formation_volume_factor_")
    }
    _accounting_configuration(
        None,
        phases,
        mode,
        factors,
        _constant_column_value(result, "solution_gas_oil_ratio")
        if "solution_gas_oil_ratio" in result
        else None,
        _constant_column_value(result, "vaporized_oil_gas_ratio")
        if "vaporized_oil_gas_ratio" in result
        else None,
    )
    roles = {
        column.removeprefix("well_").removesuffix("_role"): str(
            _constant_column_value(result, column)
        )
        for column in role_columns
    }
    if components is None:
        weights = np.asarray(
            [
                _constant_column_value(result, f"molecular_weight_{component}")
                for component in fluid_components
            ],
            dtype=float,
        )
        if not np.all(np.isfinite(weights)) or np.any(weights <= 0.0):
            raise ValueError("Saved molecular weights must be finite and positive")
        selected = [fluid_components[int(np.argmax(weights))]]
    else:
        selected = list(components)
    unknown = sorted(set(selected) - set(fluid_components))
    if unknown:
        raise ValueError(f"Unknown fluid components: {unknown}")
    masses = {
        component: float(_constant_column_value(result, f"initial_mass_{component}"))
        for component in selected
    }
    result = _calculate_field_totals(result, roles, phases, integration, inplace=True)
    result = _calculate_injected_pore_volumes(
        result,
        float(_constant_column_value(result, "initial_pore_volume")),
        phases,
        inplace=True,
    )
    mass = _calculate_mass_recovery_factors(
        result, masses, roles, selected, integration
    )
    for column in mass:
        if column != "time":
            result[column] = mass[column].to_numpy()
    oil = next((p for p in phases if _PHASE_TYPES.get(p.lower()) == "oil"), None)
    gas = next((p for p in phases if _PHASE_TYPES.get(p.lower()) == "gas"), None)
    if oil is not None:
        result = _calculate_volume_recovery_factors(
            result,
            float(_constant_column_value(result, "STOIIP")),
            oil_phase=oil,
            inplace=True,
        )
        producers = [well for well, role in roles.items() if role == "producer"]
        if gas is not None and producers:
            result = _calculate_production_gor(
                result, producers, gas_phase=gas, oil_phase=oil, inplace=True
            )
    return result
