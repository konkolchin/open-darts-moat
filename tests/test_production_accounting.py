from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from darts.models.output import Output
from darts.tools.production_accounting import (
    _accounting_configuration,
    _calculate_reservoir_inventory,
    _convert_rates_to_standard_conditions,
    _standard_phase_state,
    calculate_production_accounting,
)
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
    volume = calculate_volume_recovery_factors(totals, 80.0)
    mass = calculate_mass_recovery_factors(raw, {"C7-C80": 1000.0}, roles, ["C7-C80"])

    np.testing.assert_allclose(cumulative_integral([0, 10, 20], [0, 1, 2]), [0, 5, 20])
    assert raw.columns.equals(make_time_data().columns)
    assert totals["injected_pv"].iloc[-1] == pytest.approx(0.10)
    assert volume["RF_volume_gross"].iloc[-1] == pytest.approx(0.25)
    assert volume["RF_volume_net"].iloc[-1] == pytest.approx(0.20)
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


def test_compositional_accounting_returns_unified_volume_recovery():
    output = make_output()
    result = calculate_production_accounting(
        prepare_accounting_data(output, make_time_data())
    )

    expected = {
        "injected_pv",
        "RF_volume_gross",
        "RF_volume_net",
        "RF_mass_gross_C7-C80",
        "RF_mass_net_C7-C80",
        "field_GOR_m3_m3",
    }
    assert expected <= set(result.columns)
    assert result["STOIIP"].iloc[0] == pytest.approx(30.0)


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
    calculate_production_accounting(prepare_accounting_data(output, make_time_data()))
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

    def calculate_rates(
        h5_data, connections, transmissibility, thermal, rate_type, **kwargs
    ):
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
        phase_molar_rate=False,
        phase_mass_rate=False,
        phase_volumetric_rate=False,
        component_molar_rate=False,
        component_mass_rate=False,
        energy_rate=False,
        save_output_files=True,
        production_accounting=enabled,
        standard_pressure=1.0,
        standard_temperature=290.0,
    )
    table = pd.DataFrame(data)
    if not enabled:
        assert list(table) == ["time"]
        assert requested == []
        return
    assert set(requested) == {
        "phase_volumetric_rate",
        "component_molar_rate",
        "component_mass_rate",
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
        np.testing.assert_allclose(table["STOIIP"], 30.0)
    else:
        assert "STOIIP" not in table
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
    data = prepare_accounting_data(output, raw)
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
        assert result["RF_volume_gross"].iloc[-1] == pytest.approx(10.0 / 30.0)
        assert result["RF_volume_net"].iloc[-1] == pytest.approx(8.0 / 30.0)
        assert result["field_GOR_m3_m3"].iloc[-1] == pytest.approx(1.0)
    else:
        assert not any(column.startswith("RF_volume_") for column in result)
        assert "field_GOR_m3_m3" not in result
    assert "injected_pv" not in frame


def test_standalone_report_selection_integration_and_inplace():
    data = pd.DataFrame(prepare_accounting_data(make_output(), make_time_data()))
    result = calculate_production_accounting(
        data, components=["C1"], integration="right"
    )
    assert result["RF_mass_gross_C1"].iloc[-1] == pytest.approx(3.0)
    assert result["RF_mass_net_C1"].iloc[-1] == pytest.approx(2.4)
    assert "RF_mass_gross_C7-C80" not in result
    assert "RF_volume_gross_simple" not in result
    assert "RF_volume_gross" in result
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


@pytest.mark.parametrize(
    "flash_type", [1, 2, SimpleNamespace(value=1), SimpleNamespace(value=2)]
)
@pytest.mark.parametrize("fail_density", [False, True])
def test_standard_conditions_force_pt_for_ph_ps_and_restore_density_mode(
    flash_type, fail_density
):
    container = PropertyContainer(0.5)
    container.flash_ev = SimpleNamespace(flash_type=flash_type)
    original_flash = container.run_flash
    original_x, original_nu = container.x.copy(), container.nu.copy()

    def flash(pressure, temperature, composition, evaluate_PT=False):
        assert evaluate_PT
        assert pressure == 1.01325 and temperature == 288.15
        container.temperature = temperature
        return original_flash(pressure, temperature, composition, evaluate_PT)

    density = SimpleNamespace(evaluate_PT_bool=False)

    def evaluate_density(pressure, temperature, composition):
        assert density.evaluate_PT_bool
        if fail_density:
            raise RuntimeError("density failed")
        return 20.0

    density.evaluate = evaluate_density
    container.run_flash = flash
    container.density_ev["oil"] = density
    if fail_density:
        with pytest.raises(RuntimeError, match="density failed"):
            _standard_phase_state(container, 1.01325, 288.15, np.array([0.0, 1.0]))
    else:
        active, nu, x, dens_m = _standard_phase_state(
            container, 1.01325, 288.15, np.array([0.0, 1.0])
        )
        np.testing.assert_array_equal(active, [1])
        assert dens_m[1] == pytest.approx(1.0)
    assert not container.evaluate_PT_bool
    assert not density.evaluate_PT_bool
    assert container.temperature == 350.0
    np.testing.assert_array_equal(container.x, original_x)
    np.testing.assert_array_equal(container.nu, original_nu)


@pytest.mark.parametrize("flash_name", ["PHFlash", "PSFlash"])
@pytest.mark.parametrize("density_source", ["eos", "flash"])
def test_real_ph_ps_standard_flash_matches_pt(flash_name, density_source):
    mixtures = pytest.importorskip("dartsflash.mixtures")
    from darts.physics.base.property_container import PropertyContainer as Fluid
    from darts.physics.properties.eos_properties import EoSDensity

    def make_container(name):
        mixture = mixtures.IAPWS(iapws_ideal=True, ice_phase=False)
        mixture.init_flash(
            flash_type=getattr(mixtures.DARTSFlash.FlashType, name),
            t_min=273.15,
            t_max=575.0,
            t_init=350.0,
        )
        container = Fluid(
            phases_name=["V", "L"], components_name=["H2O"], Mw=mixture.comp_data.Mw
        )
        container.flash_ev = mixture
        if density_source == "flash":
            container.density_ev = {
                phase: EoSDensity(flash_ev=mixture, phase_idx=i)
                for i, phase in enumerate(["V", "L"])
            }
        else:
            container.density_ev = {
                "V": EoSDensity(
                    eos=mixture.eos["IAPWS"], root_flag=mixtures.EoS.RootFlag.MAX
                ),
                "L": EoSDensity(
                    eos=mixture.eos["IAPWS"], root_flag=mixtures.EoS.RootFlag.MIN
                ),
            }
        return container

    reference = _standard_phase_state(
        make_container("PTFlash"), 1.01325, 288.15, np.array([1.0])
    )
    candidate = make_container(flash_name)
    result = _standard_phase_state(candidate, 1.01325, 288.15, np.array([1.0]))
    for actual, expected in zip(result, reference, strict=True):
        np.testing.assert_allclose(actual, expected, rtol=1e-8, atol=1e-10)
    assert candidate.flash_ev.flash_type.name == flash_name
    assert not candidate.evaluate_PT_bool
    assert all(
        not getattr(density, "evaluate_PT_bool", False)
        for density in candidate.density_ev.values()
    )


@pytest.mark.parametrize(
    "mode, rs, rv, expected_oil, expected_gas, stoiip",
    [
        ("dead_oil", None, None, 10.0, 400.0, 15.0),
        ("black_oil", 3.0, None, 10.0, 430.0, 15.0),
        ("black_oil", 3.0, 0.02, 18.0, 430.0, 17.0),
        ("black_oil", 0.0, 0.0, 10.0, 400.0, 15.0),
    ],
)
def test_fvf_accounting_converts_rates_and_inventory_without_surface_flash(
    tmp_path, mode, rs, rv, expected_oil, expected_gas, stoiip
):
    output = make_output()

    def forbidden_flash(*args, **kwargs):
        raise AssertionError("FVF accounting must not perform a surface flash")

    for container in output.physics.property_containers.values():
        container.run_flash = forbidden_flash
    prepared = prepare_accounting_data(
        output,
        make_time_data(),
        accounting_mode=mode,
        formation_volume_factors={"oil": 2.0, "gas": 0.1},
        solution_gas_oil_ratio=rs,
        vaporized_oil_gas_ratio=rv,
    )
    frame = pd.DataFrame(prepared)
    result = calculate_production_accounting(frame, components=["C1", "C7-C80"])
    assert result["field_oil_production_rate_sc"].iloc[-1] == pytest.approx(
        expected_oil
    )
    assert result["field_gas_production_rate_sc"].iloc[-1] == pytest.approx(
        expected_gas
    )
    assert result["STOIIP"].iloc[0] == pytest.approx(stoiip)
    assert result["RF_volume_gross"].iloc[-1] == pytest.approx(expected_oil / stoiip)
    assert result["RF_volume_net"].iloc[-1] == pytest.approx(
        result["cumulative_oil_net_production_sc"].iloc[-1] / stoiip
    )
    assert result["well_PROD_volumetric_rate_oil_at_wh_sc"].iloc[-1] < 0
    assert result["well_INJ_volumetric_rate_oil_at_wh_sc"].iloc[-1] > 0
    assert result["field_GOR_m3_m3"].iloc[-1] == pytest.approx(
        expected_gas / expected_oil
    )
    assert result["accounting_mode"].iloc[0] == mode
    assert result["formation_volume_factor_oil"].iloc[0] == 2.0
    assert result["formation_volume_factor_gas"].iloc[0] == 0.1
    assert not any(
        c.startswith(("RF_volume_gross_", "RF_volume_net_", "STOIIP_")) for c in result
    )
    path = tmp_path / "fvf.csv"
    frame.to_csv(path, index=False)
    pd.testing.assert_frame_equal(
        calculate_production_accounting(path, components=["C1", "C7-C80"]), result
    )


def test_dead_oil_water_factor_uses_exact_phase_name():
    output = make_output()
    raw = make_time_data().rename(columns=lambda c: c.replace("_gas_", "_wat_"))
    for container in output.physics.property_containers.values():
        container.phases_name = ["wat", "oil"]
    prepared = prepare_accounting_data(
        output,
        raw,
        accounting_mode="dead_oil",
        formation_volume_factors={"oil": 2.0, "wat": 1.25},
    )
    result = calculate_production_accounting(prepared)
    assert result["field_wat_production_rate_sc"].iloc[-1] == pytest.approx(32.0)
    assert result["formation_volume_factor_wat"].iloc[0] == 1.25
    assert "field_GOR_m3_m3" not in result
    with pytest.raises(ValueError, match="missing=.*wat.*unknown=.*water"):
        prepare_accounting_data(
            output,
            raw,
            accounting_mode="dead_oil",
            formation_volume_factors={"oil": 2.0, "water": 1.25},
        )


@pytest.mark.parametrize("mode", ["dead_oil", "black_oil"])
def test_accounting_mode_detects_known_property_containers(mode):
    from darts.physics.black_oil import BlackOilProperties
    from darts.physics.dead_oil import DeadOilProperties

    output = make_output()
    cls = DeadOilProperties if mode == "dead_oil" else BlackOilProperties
    output.physics.property_containers = {0: cls.__new__(cls)}
    actual, factors, rs, rv = _accounting_configuration(
        output,
        ["oil", "gas"],
        "auto",
        {"oil": 1.2, "gas": 0.01},
        rs=10.0 if mode == "black_oil" else None,
    )
    assert actual == mode
    assert factors == {"oil": 1.2, "gas": 0.01}


@pytest.mark.parametrize(
    "options, message",
    [
        ({"formation_volume_factors": None}, "missing="),
        ({"formation_volume_factors": {"gas": 0.01}}, "missing=.*oil"),
        ({"formation_volume_factors": {"oil": 1.2}}, "missing=.*gas"),
        (
            {"formation_volume_factors": {"oil": 0.0, "gas": 0.01}},
            "finite positive constant",
        ),
        (
            {"formation_volume_factors": {"oil": 1.2, "gas": -1.0}},
            "finite positive constant",
        ),
        (
            {"formation_volume_factors": {"oil": np.nan, "gas": 0.01}},
            "finite positive constant",
        ),
        (
            {"formation_volume_factors": {"oil": [1.2], "gas": 0.01}},
            "finite positive constant",
        ),
        (
            {"formation_volume_factors": {"oil": "1.2", "gas": 0.01}},
            "finite positive constant",
        ),
        (
            {"formation_volume_factors": {"oil": None, "gas": 0.01}},
            "finite positive constant",
        ),
        (
            {"formation_volume_factors": {"oil": 1.2, "gas": 0.01, "water": 1.0}},
            "unknown=.*water",
        ),
        (
            {"formation_volume_factors": {"Oil": 1.2, "gas": 0.01}},
            "missing=.*oil.*unknown=.*Oil",
        ),
        ({"formation_volume_factors": [1.2, 0.01]}, "must be a mapping"),
        ({"solution_gas_oil_ratio": 0.0}, "omit Rs/Rv"),
        ({"accounting_mode": "compositional"}, "Compositional accounting uses flashes"),
        ({"accounting_mode": "black_oil"}, "solution_gas_oil_ratio .*required"),
        (
            {"accounting_mode": "black_oil", "solution_gas_oil_ratio": -1.0},
            "nonnegative constant",
        ),
        (
            {
                "accounting_mode": "black_oil",
                "solution_gas_oil_ratio": 1.0,
                "vaporized_oil_gas_ratio": np.inf,
            },
            "nonnegative constant",
        ),
        ({"accounting_mode": "unknown"}, "accounting_mode must be"),
    ],
)
def test_accounting_route_rejects_missing_or_invalid_conversion_inputs(
    options, message
):
    inputs = dict(
        accounting_mode="dead_oil",
        formation_volume_factors={"oil": 1.2, "gas": 0.01},
    )
    inputs.update(options)
    with pytest.raises(ValueError, match=message):
        prepare_accounting_data(make_output(), make_time_data(), **inputs)


def test_saved_conversion_metadata_is_required_and_constant():
    data = pd.DataFrame(
        prepare_accounting_data(
            make_output(),
            make_time_data(),
            accounting_mode="dead_oil",
            formation_volume_factors={"oil": 1.2, "gas": 0.01},
        )
    )
    with pytest.raises(KeyError, match="accounting_mode"):
        calculate_production_accounting(data.drop(columns=["accounting_mode"]))
    with pytest.raises(ValueError, match="missing=.*oil"):
        calculate_production_accounting(
            data.drop(columns=["formation_volume_factor_oil"])
        )
    data.loc[1, "formation_volume_factor_oil"] = 1.3
    with pytest.raises(ValueError, match="must be constant"):
        calculate_production_accounting(data)


@pytest.mark.parametrize('storage_dtype', [np.float32, np.float64])
@pytest.mark.parametrize('mechanics_layout', [False, True])
@pytest.mark.parametrize(
    'rate_type',
    [
        'phase_molar_rate',
        'phase_mass_rate',
        'phase_volumetric_rate',
        'component_molar_rate',
        'component_mass_rate',
        'energy_rate',
        'energy_rate_relative_to_ref_state',
    ],
)
def test_well_rate_time_batches_preserve_gravity_upwinding_and_units(
    rate_type, mechanics_layout, storage_dtype
):
    """
    Check bounded batches against analytic rates with phase-dependent upwinding.
    """
    from darts.engines import well_control_iface

    thermal = rate_type.startswith('energy_rate')
    n_vars = 3 if thermal else 2
    n_state = n_vars + (storage_dtype == np.float64)
    n_ts, n_conns = 3001, 3
    pc = SimpleNamespace(nph=2, nc_fl=2, Mw=np.array([16.0, 100.0]))
    ne = 3 if thermal else 2
    flux_start, lambda_start, grav_start = 0, 2 * ne, 2 * ne + 2
    n_res_ops = grav_start + 4
    codes = [
        well_control_iface.MOLAR_RATE,
        well_control_iface.MASS_RATE,
        well_control_iface.VOLUMETRIC_RATE,
        well_control_iface.ADVECTIVE_HEAT_RATE,
    ]
    n_well_ops = (max(int(code) for code in codes) + 1) * 2 + 3
    calls = []

    def properties(states):
        p, z = states[:, 0], states[:, 1]
        mobility = (0.1 + 0.001 * p[:, None]) * np.column_stack((1 + z, 2 - z)) * 1.7
        density = (1 + 0.002 * p[:, None]) * np.array([2.0, 5.0])
        return mobility, density, np.column_stack((z, 1 - z))

    def evaluate(states, indices, values, derivatives, reservoir):
        a = np.asarray(states).reshape(-1, n_state)
        count = len(a)
        calls.append(count)
        assert count <= 4096
        np.testing.assert_array_equal(np.asarray(indices), np.arange(count))
        if n_state > n_vars:
            np.testing.assert_allclose(a[:, -1], 0.7)
        mobility, density, composition = properties(a)
        out = np.asarray(values).reshape(count, -1)
        out[:] = 0
        if reservoir:
            flux = np.zeros((count, 2, ne))
            flux[:, :, :2] = density[:, :, None] * composition[:, None, :]
            out[:, flux_start:lambda_start] = flux.reshape(count, -1)
            out[:, lambda_start:grav_start] = mobility
            out[:, grav_start : grav_start + 2] = np.column_stack(
                (100 + 0.1 * a[:, 0], 800 + 0.2 * a[:, 0])
            )
        else:
            molar = mobility * density
            mass = molar * (composition @ pc.Mw)[:, None]
            temperature = a[:, 2] if thermal else np.full(count, 300.0)
            heat = molar * temperature[:, None] * np.array([0.2, 0.4])
            for code, array in zip(codes, (molar, mass, mobility, heat), strict=True):
                first = int(code) * 2
                out[:, first : first + 2] = array

    reservoir_operator = SimpleNamespace(
        ne=ne,
        n_ops=n_res_ops,
        FLUX_OP=flux_start,
        LAMBDA_OP=lambda_start,
        GRAV_OP=grav_start,
        PC_OP=grav_start + 2,
    )
    offset = 3 if mechanics_layout else 0
    width = n_vars + offset
    engine = SimpleNamespace(get_n_vars=lambda: width, P_VAR=offset)
    physics = SimpleNamespace(
        property_containers={0: pc},
        reservoir_operators={0: reservoir_operator},
        well_ctrl_operators=SimpleNamespace(n_ops=n_well_ops),
        n_well_ctrl_itor_ops=n_well_ops,
        n_vars=n_vars,
        n_state=n_state,
        engine=engine,
        history=SimpleNamespace(
            fields=[SimpleNamespace(default=0.7)] if n_state > n_vars else []
        ),
        acc_flux_itor={
            0: SimpleNamespace(
                evaluate_with_derivatives=lambda *args: evaluate(*args, reservoir=True)
            )
        },
        well_ctrl_itor=SimpleNamespace(
            evaluate_with_derivatives=lambda *args: evaluate(*args, reservoir=False)
        ),
        StateSpecification=SimpleNamespace(PT='PT', PH='PH'),
        state_spec='PT',
    )
    output = Output.__new__(Output)
    output.physics = physics
    output._calc_ref_enthalpies = lambda composition, molar, **kwargs: np.broadcast_to(
        [20.0, 30.0], molar.shape
    )
    t = np.arange(n_ts, dtype=float)
    primary = np.zeros((n_ts, 3, n_vars))
    primary[:, :, 0] = np.array([100.0, 102.0, 97.0]) + np.sin(
        t[:, None] / 41
    ) * np.array([2.0, -1.0, 1.0])
    primary[:, :, 1] = 0.4 + 0.15 * np.sin(t[:, None] / 33 + np.array([0.0, 1.0, 2.0]))
    if thermal:
        primary[:, :, 2] = 300 + np.cos(t[:, None] / 37 + np.array([0.0, 1.0, 2.0]))
    stored = np.zeros((n_ts, 3, width), dtype=storage_dtype)
    stored[:, :, offset:] = primary
    primary = stored[:, :, offset:].astype(np.float64)
    names = (
        ['ux', 'uy', 'uz'][:offset]
        + ['pressure', 'z']
        + (['temperature'] if thermal else [])
    )
    m, p = np.array([0, 0, 1]), np.array([1, 2, 2])
    grav = np.array([0.03, -0.02, 0.01])
    trans = np.array([0.5, 1.2, 0.9])
    data = {
        'static': {'block_m': m, 'block_p': p, 'grav_coef': grav},
        'dynamic': {
            'time': t,
            'cell_id': np.arange(3),
            'X': stored,
            'variable_names': names,
        },
    }
    actual = output.calc_rates_at_conns(
        data, np.arange(n_conns), trans, thermal, rate_type
    )
    expected = np.empty_like(actual)
    for phase in range(2):
        pressure_m, pressure_p = primary[:, m, 0], primary[:, p, 0]
        density_m = 100 + 0.1 * pressure_m if phase == 0 else 800 + 0.2 * pressure_m
        density_p = 100 + 0.1 * pressure_p if phase == 0 else 800 + 0.2 * pressure_p
        potential = pressure_p - pressure_m + 0.5 * (density_m + density_p) * grav
        upstream = np.where((potential < 0)[:, :, None], primary[:, m], primary[:, p])
        pressure, composition = upstream[:, :, 0], upstream[:, :, 1]
        mobility = (
            (0.1 + 0.001 * pressure)
            * (1 + composition if phase == 0 else 2 - composition)
            * 1.7
        )
        molar = mobility * (1 + 0.002 * pressure) * (2 if phase == 0 else 5)
        if rate_type == 'phase_volumetric_rate':
            op = mobility
        elif rate_type == 'phase_mass_rate':
            op = molar * (16 * composition + 100 * (1 - composition))
        elif rate_type.startswith('energy_rate'):
            op = molar * upstream[:, :, 2] * (0.2 if phase == 0 else 0.4)
            if rate_type == 'energy_rate_relative_to_ref_state':
                op -= molar * (20 if phase == 0 else 30)
        else:
            op = molar
        if rate_type.startswith('component_'):
            comp_rate = molar[:, :, None] * np.stack(
                (composition, 1 - composition), axis=2
            )
            if rate_type == 'component_mass_rate':
                comp_rate *= pc.Mw
            expected[:, :, phase * 2 : (phase + 1) * 2] = (
                -comp_rate * trans[None, :, None] * potential[:, :, None]
            )
        else:
            expected[:, :, phase] = -op * trans * potential
    np.testing.assert_allclose(actual, expected, rtol=2e-14, atol=1e-10)
    assert len(calls) > 4
