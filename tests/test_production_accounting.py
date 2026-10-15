from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from darts.models.output import Output
from darts.tools.production_accounting import (
    _calculate_field_totals as calculate_field_totals,
)
from darts.tools.production_accounting import (
    _calculate_injected_pore_volumes as calculate_injected_pore_volumes,
)
from darts.tools.production_accounting import (
    _calculate_mass_recovery_factors as calculate_mass_recovery_factors,
)
from darts.tools.production_accounting import (
    _calculate_production_gor as calculate_production_gor,
)
from darts.tools.production_accounting import (
    _calculate_reservoir_inventory,
    _convert_rates_to_standard_conditions,
    calculate_production_accounting,
)
from darts.tools.production_accounting import (
    _calculate_volume_recovery_factors as calculate_volume_recovery_factors,
)
from darts.tools.production_accounting import (
    _cumulative_integral as cumulative_integral,
)
from darts.tools.production_accounting import (
    _prepare_accounting_data as prepare_accounting_data,
)
from darts.tools.production_accounting import (
    _resolve_well_roles as resolve_well_roles,
)


def make_time_data():
    data = {"time": [0.0, 1.0, 2.0]}
    for component in ("C1", "C7-C80"):
        data[f"well_PROD_molar_rate_{component}_by_sum_perfs"] = [0.0, -5.0, -10.0]
        data[f"well_INJ_molar_rate_{component}_by_sum_perfs"] = [0.0, 1.0, 2.0]
        data[f"well_PROD_mass_rate_{component}_by_sum_perfs"] = [0.0, -100.0, -200.0]
        data[f"well_INJ_mass_rate_{component}_by_sum_perfs"] = [0.0, 20.0, 40.0]
    rates = {
        ("oil", "rc"): ([0.0, -10.0, -20.0], [0.0, 2.0, 4.0]),
        ("oil", "sc"): ([0.0, -10.0, -20.0], [0.0, 2.0, 4.0]),
        ("gas", "rc"): ([0.0, -20.0, -40.0], [0.0, 3.0, 6.0]),
        ("gas", "sc"): ([0.0, -20.0, -40.0], [0.0, 3.0, 6.0]),
    }
    for (phase, condition), (production, injection) in rates.items():
        suffix = "at_wh" if condition == "rc" else "at_wh_sc"
        data[f"well_PROD_volumetric_rate_{phase}_{suffix}"] = production
        data[f"well_INJ_volumetric_rate_{phase}_{suffix}"] = injection
    return pd.DataFrame(data)


def test_pure_accounting_calculates_gross_and_net_recovery():
    raw = make_time_data()
    roles = resolve_well_roles(raw, ["PROD", "INJ"], ["C1", "C7-C80"])
    totals = calculate_field_totals(raw, roles, ["oil", "gas"])
    totals = calculate_injected_pore_volumes(totals, 100.0, ["oil", "gas"])
    volume = calculate_volume_recovery_factors(totals, 100.0, 80.0)
    mass = calculate_mass_recovery_factors(raw, {"C7-C80": 1000.0}, roles, ["C7-C80"])

    np.testing.assert_allclose(cumulative_integral([0, 10, 20], [0, 1, 2]), [0, 5, 20])
    assert raw.columns.equals(make_time_data().columns)
    assert totals["injected_pv"].iloc[-1] == pytest.approx(0.10)
    assert volume["RF_volume_gross_simple"].iloc[-1] == pytest.approx(0.20)
    assert volume["RF_volume_net_compositional"].iloc[-1] == pytest.approx(0.20)
    assert mass["RF_mass_gross_C7-C80"].iloc[-1] == pytest.approx(0.20)
    assert mass["RF_mass_net_C7-C80"].iloc[-1] == pytest.approx(0.16)


def test_gor_is_production_only_and_nan_for_zero_oil_rate():
    result = calculate_production_gor(make_time_data(), ["PROD"])
    assert np.isnan(result["well_PROD_GOR_m3_m3"].iloc[0])
    np.testing.assert_allclose(result["well_PROD_GOR_m3_m3"].iloc[1:], [2.0, 2.0])
    assert "well_INJ_GOR_m3_m3" not in result


def test_missing_required_rate_is_not_treated_as_zero():
    raw = make_time_data().drop(columns=["well_INJ_volumetric_rate_oil_at_wh_sc"])
    with pytest.raises(KeyError, match="well_INJ_volumetric_rate_oil_at_wh_sc"):
        calculate_field_totals(
            raw, {"PROD": "producer", "INJ": "injector"}, ["oil", "gas"]
        )


class Density:
    def __init__(self, value):
        self.value = value

    def evaluate(self, pressure, temperature, composition):
        return self.value


class PropertyContainer:
    phases_name = ["gas", "oil"]
    components_name = ["C1", "C7-C80"]
    nc_fl = 2
    np_fl = 2
    thermal = False
    temperature = 350.0
    evaluate_PT_bool = False
    Mw = np.array([10.0, 20.0])

    def __init__(self, oil_saturation):
        self.oil_saturation = oil_saturation
        self.sat = np.zeros(2)
        self.dens_m = np.zeros(2)
        self.nu = np.zeros(2)
        self.x = np.zeros((2, 2))
        self.density_ev = {"gas": Density(10.0), "oil": Density(20.0)}

    def evaluate(self, state):
        self.sat[:] = [1.0 - self.oil_saturation, self.oil_saturation]
        self.dens_m[:] = [1.0, 1.0]
        self.x[:] = [[1.0, 0.0], [0.0, 1.0]]

    def run_flash(self, pressure, temperature, composition, evaluate_PT=False):
        self.nu[:] = composition
        self.x[:] = [[1.0, 0.0], [0.0, 1.0]]
        return np.flatnonzero(self.nu > 0.0)


def make_output():
    output = Output.__new__(Output)
    mesh = SimpleNamespace(
        volume=np.array([100.0, 100.0]),
        poro=np.array([0.2, 0.2]),
        op_num=np.array([0, 1]),
    )
    wells = [
        SimpleNamespace(name="PROD", perforations=[(0, 0, 1.0)]),
        SimpleNamespace(name="INJ", perforations=[(0, 1, 1.0)]),
    ]
    output.reservoir = SimpleNamespace(n=2, mesh=mesh, wells=wells)
    output.physics = SimpleNamespace(
        property_containers={0: PropertyContainer(0.5), 1: PropertyContainer(1.0)},
        vars=["pressure", "C1"],
    )
    output.op_num = mesh.op_num
    initial = {
        "pressure": np.array([[200.0, 300.0]]),
        "C1": np.array([[0.4, 0.2]]),
    }
    output.output_properties = lambda **kwargs: (np.array([0.0]), initial)
    return output


def test_output_inventory_uses_cell_regions_and_saved_state():
    output = make_output()
    inventory = _calculate_reservoir_inventory(
        output,
        standard_pressure=1.0,
        standard_temperature=288.15,
    )

    assert inventory["pore_volume"] == pytest.approx(40.0)
    assert inventory["phase_volumes_reservoir"] == pytest.approx(
        {"gas": 10.0, "oil": 30.0}
    )
    assert inventory["component_masses"] == pytest.approx(
        {"C1": 100.0, "C7-C80": 600.0}
    )
    assert inventory["oil_volume_standard"] == pytest.approx(30.0)


def test_standard_rate_flash_selects_region_per_well():
    output = make_output()
    converted = _convert_rates_to_standard_conditions(
        output,
        make_time_data().drop(
            columns=[column for column in make_time_data() if "_at_wh_sc" in column]
        ),
    )

    # The fake flash returns phase mole fractions and unit molar densities.
    np.testing.assert_allclose(
        converted["well_PROD_volumetric_rate_oil_at_wh_sc"], [0.0, -5.0, -10.0]
    )
    np.testing.assert_allclose(
        converted["well_INJ_volumetric_rate_gas_at_wh_sc"], [0.0, 1.0, 2.0]
    )


def test_output_full_accounting_returns_all_rf_bases():
    output = make_output()
    result = calculate_production_accounting(
        prepare_accounting_data(
            output, make_time_data(), oil_formation_volume_factor=1.5
        )
    )

    expected = {
        "injected_pv",
        "RF_volume_gross_simple",
        "RF_volume_net_simple",
        "RF_volume_gross_compositional",
        "RF_volume_net_compositional",
        "RF_mass_gross_C7-C80",
        "RF_mass_net_C7-C80",
        "field_GOR_m3_m3",
    }
    assert expected <= set(result.columns)
    assert result["STOIIP_simple"].iloc[0] == pytest.approx(20.0)


def test_standard_flash_restores_temperature_and_phase_arrays_on_failure():
    output = make_output()
    container = output.physics.property_containers[0]
    original_x, original_nu = container.x.copy(), container.nu.copy()

    def failing_flash(pressure, temperature, composition, evaluate_PT=False):
        container.temperature = temperature
        container.x[:] = 0.75
        container.nu[:] = 0.5
        raise RuntimeError("flash failed")

    container.run_flash = failing_flash
    with pytest.raises(RuntimeError, match="flash failed"):
        _convert_rates_to_standard_conditions(
            output,
            make_time_data().drop(
                columns=[column for column in make_time_data() if "_at_wh_sc" in column]
            ),
        )
    assert container.temperature == 350.0
    np.testing.assert_array_equal(container.x, original_x)
    np.testing.assert_array_equal(container.nu, original_nu)


def test_standard_flash_does_not_cool_later_reservoir_evaluations():
    output = make_output()
    for container in output.physics.property_containers.values():
        original_flash = container.run_flash

        def mutating_flash(
            pressure,
            temperature,
            composition,
            evaluate_PT=False,
            container=container,
            original_flash=original_flash,
        ):
            container.temperature = temperature
            return original_flash(pressure, temperature, composition, evaluate_PT)

        container.run_flash = mutating_flash
    calculate_production_accounting(
        prepare_accounting_data(
            output, make_time_data(), oil_formation_volume_factor=1.5
        )
    )
    for container in output.physics.property_containers.values():
        assert container.temperature == 350.0


@pytest.mark.parametrize(
    "components, expected",
    [(None, ["C1"]), (["C7-C80"], ["C7-C80"]), (["C1", "C7-C80"], ["C1", "C7-C80"])],
)
def test_component_rf_selects_requested_or_heaviest_components(components, expected):
    output = make_output()
    output.physics.property_containers[0].Mw = np.array([30.0, 20.0, 1000.0])
    raw = make_time_data()
    inventory = _calculate_reservoir_inventory(
        output,
    )

    result = calculate_production_accounting(
        prepare_accounting_data(output, raw), components=components
    )

    assert set(result.filter(like="RF_mass_gross_")) == {
        f"RF_mass_gross_{component}" for component in expected
    }
    for component in expected:
        assert result[f"RF_mass_gross_{component}"].iloc[-1] == pytest.approx(
            200.0 / inventory["component_masses"][component]
        )
        assert result[f"RF_mass_net_{component}"].iloc[-1] == pytest.approx(
            160.0 / inventory["component_masses"][component]
        )
    assert not any(column.startswith("RF_mass_") for column in raw)


@pytest.mark.parametrize(
    "enabled, has_oil", [(False, True), (True, True), (True, False)]
)
def test_store_well_time_data_accounting_inputs(
    monkeypatch, tmp_path, enabled, has_oil
):
    output = make_output()
    raw = make_time_data()
    if not has_oil:
        raw = raw.rename(columns=lambda name: name.replace("_oil_", "_aqueous_"))
        for container in output.physics.property_containers.values():
            container.phases_name = ["gas", "aqueous"]
            container.density_ev["aqueous"] = container.density_ev["oil"]
    clock = SimpleNamespace(start=lambda: None, stop=lambda: None)
    output.timer = SimpleNamespace(
        start=lambda: None, stop=lambda: None, node={"output_well_time_data": clock}
    )
    output.thermal = False
    output.well_filepath = "unused.h5"
    output.output_folder = str(tmp_path)
    monkeypatch.setattr(
        "darts.models.output.load_hdf5_to_dict",
        lambda path: {"dynamic": {"time": raw["time"].to_numpy()}},
    )
    output.get_wellhead_perf_connection_info = lambda: ([], [], [], [])
    output.store_bhp_bht = lambda *args: None
    requested = []

    def calculate_rates(h5_data, connections, transmissibility, thermal, rate_type):
        requested.append(rate_type)
        return rate_type

    def store_rates(time_data, rates, rate_type):
        for column in raw:
            if column != "time" and "_at_wh_sc" not in column:
                time_data[column] = raw[column].to_numpy()

    output.calc_rates_at_conns = calculate_rates
    output.store_perf_rates = lambda *args: None
    output.store_perf_rate_sums = store_rates
    output.store_wellhead_rates = store_rates
    data = output.store_well_time_data(
        phase_molar_rates=False,
        phase_mass_rates=False,
        phase_volumetric_rates=False,
        component_molar_rates=False,
        component_mass_rates=False,
        advective_heat_rates=False,
        save_output_files=True,
        production_accounting=enabled,
        standard_pressure=1.0,
        standard_temperature=290.0,
        oil_formation_volume_factor=1.5,
    )
    table = pd.DataFrame(data)
    if not enabled:
        assert list(table) == ["time"]
        assert requested == []
        return
    assert set(requested) == {
        "phase_volumetric_rates",
        "component_molar_rates",
        "component_mass_rates",
    }
    np.testing.assert_allclose(table["initial_pore_volume"], 40.0)
    np.testing.assert_allclose(table["initial_mass_C7-C80"], 600.0)
    np.testing.assert_allclose(table["molecular_weight_C7-C80"], 20.0)
    np.testing.assert_allclose(table["standard_pressure"], 1.0)
    np.testing.assert_allclose(table["standard_temperature"], 290.0)
    assert table["well_PROD_role"].tolist() == ["producer"] * len(raw)
    phase = "oil" if has_oil else "aqueous"
    np.testing.assert_allclose(table[f"initial_volume_{phase}_rc"], 30.0)
    np.testing.assert_allclose(
        table[f"well_PROD_volumetric_rate_{phase}_at_wh_sc"], [0.0, -5.0, -10.0]
    )
    if has_oil:
        np.testing.assert_allclose(table["STOIIP_compositional"], 30.0)
        np.testing.assert_allclose(table["STOIIP_simple"], 20.0)
    else:
        assert "STOIIP_compositional" not in table
        assert "STOIIP_simple" not in table
    pd.testing.assert_frame_equal(
        pd.read_pickle(tmp_path / "well_time_data.pkl"), table
    )
    csv_path = tmp_path / "accounting.csv"
    table.to_csv(csv_path, index=False)
    pd.testing.assert_frame_equal(pd.read_csv(csv_path), table, check_dtype=False)
    saved_excel = pd.read_excel(tmp_path / "well_time_data.xlsx")
    pd.testing.assert_frame_equal(saved_excel, table, check_dtype=False)


@pytest.mark.parametrize("has_oil", [True, False])
@pytest.mark.parametrize("input_kind", ["mapping", "dataframe", "csv"])
def test_standalone_report_from_saved_inputs(tmp_path, has_oil, input_kind):
    output = make_output()
    raw = make_time_data()
    raw = raw.drop(columns=[column for column in raw if "_at_wh_sc" in column])
    if not has_oil:
        raw = raw.rename(columns=lambda name: name.replace("_oil_", "_aqueous_"))
        for container in output.physics.property_containers.values():
            container.phases_name = ["gas", "aqueous"]
            container.density_ev["aqueous"] = container.density_ev["oil"]
    data = prepare_accounting_data(output, raw, oil_formation_volume_factor=1.5)
    frame = pd.DataFrame(data)
    if input_kind == "dataframe":
        data = frame
    elif input_kind == "csv":
        data = tmp_path / "inputs.csv"
        frame.to_csv(data, index=False)
    result = calculate_production_accounting(data)
    assert result["injected_pv"].iloc[-1] == pytest.approx(0.25)
    assert result["RF_mass_gross_C7-C80"].iloc[-1] == pytest.approx(200.0 / 600.0)
    assert result["RF_mass_net_C7-C80"].iloc[-1] == pytest.approx(160.0 / 600.0)
    assert "RF_mass_gross_C1" not in result
    assert result["field_gas_production_rate_sc"].iloc[-1] == pytest.approx(10.0)
    if has_oil:
        assert result["RF_volume_gross_simple"].iloc[-1] == pytest.approx(0.5)
        assert result["RF_volume_net_compositional"].iloc[-1] == pytest.approx(
            8.0 / 30.0
        )
        assert result["field_GOR_m3_m3"].iloc[-1] == pytest.approx(1.0)
    else:
        assert not any(column.startswith("RF_volume_") for column in result)
        assert "field_GOR_m3_m3" not in result
    assert "injected_pv" not in frame


def test_standalone_report_selection_integration_and_optional_simple_stoiip():
    data = pd.DataFrame(prepare_accounting_data(make_output(), make_time_data()))
    result = calculate_production_accounting(
        data, components=["C1"], integration="right"
    )
    assert result["RF_mass_gross_C1"].iloc[-1] == pytest.approx(3.0)
    assert result["RF_mass_net_C1"].iloc[-1] == pytest.approx(2.4)
    assert "RF_mass_gross_C7-C80" not in result
    assert "RF_volume_gross_simple" not in result
    assert "RF_volume_gross_compositional" in result
    result = calculate_production_accounting(
        data, components=["C1", "C7-C80"], inplace=True
    )
    assert result is data
    assert {"RF_mass_gross_C1", "RF_mass_gross_C7-C80"} <= set(result)


@pytest.mark.parametrize(
    "problem, error, message",
    [
        ("missing_metadata", ValueError, "production_accounting=True"),
        ("missing_rate", KeyError, "well_PROD_volumetric_rate_oil_at_wh_sc"),
        ("changing_inventory", ValueError, "initial_pore_volume"),
        ("invalid_weight", ValueError, "molecular weights"),
        ("unknown_component", ValueError, "Unknown fluid components"),
    ],
)
def test_standalone_report_rejects_incomplete_or_inconsistent_inputs(
    problem, error, message
):
    data = pd.DataFrame(prepare_accounting_data(make_output(), make_time_data()))
    components = None
    if problem == "missing_metadata":
        data = make_time_data()
    elif problem == "missing_rate":
        data = data.drop(columns=["well_PROD_volumetric_rate_oil_at_wh_sc"])
    elif problem == "changing_inventory":
        data.loc[1, "initial_pore_volume"] = 50.0
    elif problem == "invalid_weight":
        data["molecular_weight_C1"] = -1.0
    else:
        components = ["unknown"]
    with pytest.raises(error, match=message):
        calculate_production_accounting(data, components=components)


def test_reservoir_inventory_selects_saved_time_and_rock_compaction():
    output = make_output()
    for container in output.physics.property_containers.values():
        container.rock_compr_ev = SimpleNamespace(
            evaluate=lambda pressure: 1 + pressure / 1000
        )

    def saved_properties(output_properties, ts_idx, engine):
        assert not engine
        pressures = [200.0, 300.0] if ts_idx == 0 else [400.0, 500.0]
        return np.array([0.0 if ts_idx == 0 else 5.0]), {
            "pressure": np.array([pressures]),
            "C1": np.array([[0.4, 0.2]]),
        }

    output.output_properties = saved_properties
    initial = _calculate_reservoir_inventory(output, oil_phase=None, ts_idx=0)
    final = _calculate_reservoir_inventory(output, oil_phase=None, ts_idx=-1)
    assert initial["time"] == 0.0
    assert final["time"] == 5.0
    assert initial["pore_volume"] == pytest.approx(50.0)
    assert final["pore_volume"] == pytest.approx(58.0)
    assert initial["component_masses"] == pytest.approx({"C1": 120.0, "C7-C80": 760.0})
    assert final["component_masses"] == pytest.approx({"C1": 140.0, "C7-C80": 880.0})
