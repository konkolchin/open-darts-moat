"""
Native DFM series equivalence and finite-volume plenum conservation.
"""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from darts.engines import (
    index_vector,
    ms_well,
    pipe_connection_indices,
    value_vector,
    well_control_iface,
)
from darts.pipes.define_pipe_geometry import PipeGeometry
from darts.pipes.network import DFMPipeNetwork
from darts.pipes.pipe import Pipe


def make_model(layout='series', controlled=False, reverse=False, bridge_pump=False):
    from dartsflash.mixtures import DARTSFlash

    root = Path(__file__).resolve().parents[1]
    path = root / 'models/dfm_well/1ph_1comp_thermal_dfm_well_vs_olga/model.py'
    spec = importlib.util.spec_from_file_location('network_ph_model', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    model = module.Model()
    model.physics.get_flash_ev().init_pxflash(
        flash_type=DARTSFlash.FlashType.PHFlash, pxflash_ftol=1e-12, pxflash_ttol=1e-11
    )
    count = 6 if layout == 'single' else 3
    names = (
        ['I1']
        if layout == 'single'
        else ['I1', 'B']
        if layout == 'series'
        else ['I1', 'B', 'C']
    )

    def wells():
        for name in names:
            diameter = (
                {'B': 0.08, 'C': 0.12}.get(name, 0.1) if layout == 'star' else 0.1
            )
            geometry = PipeGeometry(
                name, [10.0] * count, diameter, inclination_angle=90.0
            )
            geometry.TVD_segments[:] = 1000.0
            if name == 'I1':
                geometry.segment_volumes[0] = 1e4
            if name != 'I1' or layout == 'single':
                geometry.segment_volumes[-1] = 1e4
            model.wells[name] = Pipe(
                name,
                geometry,
                model.physics,
                model.reservoir,
                None,
                prop_eval_method='OBL',
                drift_flux_model='tang_2019',
            )
            model.reservoir.add_well(name, ms_well.MS_Type.DFM, well_geometry=geometry)
        if layout != 'single':
            network = DFMPipeNetwork(model)
            if layout == 'star':
                network.add_plenum('J', ('I1', -1), 0.5)
            first, second = (
                (('B', 0), ('I1', -1)) if reverse else (('I1', -1), ('B', 0))
            )
            link = network.connect(
                'AB',
                first,
                second,
                10.0,
                model.wells['B'].geometry.pipe_ID,
                prop_eval_method='OBL',
            )
            if bridge_pump:
                from darts.pipes.equipment import (
                    EquipmentCurve,
                    IncompressibleLiquidPump,
                )

                link.add_pump(
                    0,
                    IncompressibleLiquidPump(
                        EquipmentCurve([0.0, 0.05, 0.1], [1.0, 0.5, 0.0]),
                        EquipmentCurve([0.0, 0.05, 0.1], [0.8, 0.8, 0.8]),
                        3000,
                        9.80665,
                        rated_flow=0.05,
                        interpolation='suter',
                    ),
                    3000,
                )
            if layout == 'star':
                network.connect(
                    'AC',
                    ('I1', -1),
                    ('C', 0),
                    10.0,
                    model.wells['C'].geometry.pipe_ID,
                    prop_eval_method='OBL',
                )

    def initial_conditions():
        physics = model.physics
        physics.set_initial_conditions_from_array(
            mesh=model.reservoir.mesh,
            input_distribution={'pressure': 100.0, 'temperature': 280.0},
        )
        for well in model.reservoir.wells:
            if layout == 'star':
                pressures = (
                    [100.03, 100.02, 100.01]
                    if well.name == 'I1'
                    else [100.005, 100.0025, 100.0]
                )
            elif layout == 'single':
                pressures = np.linspace(100.01, 100.0, 6)
            elif well.name == 'I1':
                pressures = np.linspace(100.01, 100.0, 6)[:3]
            else:
                pressures = np.linspace(100.01, 100.0, 6)[3:]
            state = []
            for pressure in pressures:
                thermal = value_vector([0.0])
                physics.thermal_var_operator.evaluate(
                    value_vector([pressure, 280.0]), thermal
                )
                state.extend([pressure, thermal[0]])
            well.init_state = value_vector(state)

    def controls():
        if controlled:
            model.physics.set_well_controls(
                wctrl=model.reservoir.wells[0].control,
                control_type=well_control_iface.MASS_RATE,
                phase_name='L',
                is_inj=True,
                target=86.4,
                inj_composition=[],
                inj_temp=280.0,
            )

    model.set_wells, model.set_initial_conditions = wells, initial_conditions
    model.set_well_controls = controls
    model.apply_rhs_flux = lambda dt, t: None
    model.init()
    model.nonlinear_solver.spec.tolerance = 1e-6
    model.ts_control.dt_first = 0.01 / 86400
    model.ts_control.dt_max = 0.1 / 86400
    return model


def dense_jacobian(engine):
    n = len(engine.RHS)
    result = np.zeros((n, n))
    rows, cols = np.asarray(engine.jac_rows), np.asarray(engine.jac_cols)
    values = np.asarray(engine.jac_vals)
    for row in range(len(rows) - 1):
        for slot in range(rows[row], rows[row + 1]):
            result[row * 2 : row * 2 + 2, cols[slot] * 2 : cols[slot] * 2 + 2] = values[
                slot * 4 : slot * 4 + 4
            ].reshape(2, 2)
    return result


def uniform_pressure_model(layout='single'):
    model = make_model(layout)
    engine = model.physics.engine
    for well in model.reservoir.wells:
        blocks = slice(well.well_head_idx, well.well_head_idx + well.num_segments)
        np.asarray(engine.X).reshape(-1, 2)[blocks, 0] = 100.0
        np.asarray(engine.Xn).reshape(-1, 2)[blocks, 0] = 100.0
    dt = 1 / 86400
    model.assemble_dfm_linear_system(dt, 0, 0)
    return model, model.reservoir.wells[0], dt


def pressure_update(engine, index, increment, coefficient=1.0):
    np.asarray(engine.dX)[:] = 0.0
    np.asarray(engine.dX)[index] = -increment / coefficient
    engine.newton_update_coefficient = coefficient
    engine.apply_update(1 / 86400)


@pytest.mark.parametrize('layout', ['single', 'series'])
@pytest.mark.parametrize('direction', [-1, 1])
def test_sub_ulp_pressure_updates_change_pipe_and_network_velocities(
    layout, direction
) -> None:
    model, well, dt = uniform_pressure_model(layout)
    engine = model.physics.engine
    index = (well.well_head_idx + 2) * 2
    increment = direction * np.spacing(100.0) / 8
    runtimes = [model.wells['I1'].native]
    if layout == 'series':
        runtimes.append(model.pipe_network.connections[0].pipe.native)
    references = []
    for runtime in runtimes:
        blocks = list(runtime.block_ids)
        position = blocks.index(index // 2)
        derivatives = runtime.phase_velocity_derivatives().reshape(2, -1, 4) / 86400
        expected = np.zeros(len(blocks) - 1)
        if position > 0:
            expected[position - 1] = derivatives[1, position - 1, 2] * increment
        if position < len(blocks) - 1:
            expected[position] = derivatives[1, position, 0] * increment
        references.append((runtime.diagnostic('vL'), expected))
    pressure_update(engine, index, increment, coefficient=0.5)
    assert np.asarray(engine.X)[index] == 100.0
    assert engine.newton_update_coefficient == 1.0
    model.assemble_dfm_linear_system(dt, 0, 1)
    for runtime, (baseline, expected) in zip(runtimes, references, strict=True):
        np.testing.assert_allclose(
            runtime.diagnostic('vL') - baseline, expected, rtol=1e-6, atol=1e-28
        )
    for _ in range(7):
        pressure_update(engine, index, increment)
    assert np.asarray(engine.X)[index] == np.nextafter(100.0, direction * np.inf)
    model.assemble_dfm_linear_system(dt, 0, 2)
    for runtime, (baseline, expected) in zip(runtimes, references, strict=True):
        np.testing.assert_allclose(
            runtime.diagnostic('vL') - baseline, 8 * expected, rtol=1e-6, atol=1e-28
        )
    reservoir_pressure = np.asarray(engine.X)[0]
    for _ in range(8):
        pressure_update(engine, 0, np.spacing(reservoir_pressure) / 8)
    assert np.asarray(engine.X)[0] == reservoir_pressure


@pytest.mark.parametrize('accept_first', [False, True])
def test_pressure_corrections_follow_timestep_acceptance_and_rollback(
    accept_first,
) -> None:
    model, well, dt = uniform_pressure_model()
    engine, runtime = model.physics.engine, model.wells['I1'].native
    index = (well.well_head_idx + 2) * 2
    increment = np.spacing(100.0) / 8
    expected = runtime.diagnostic('vL')
    if accept_first:
        pressure_update(engine, index, increment)
        model.assemble_dfm_linear_system(dt, 0, 1)
        expected = runtime.diagnostic('vL')
        engine.post_newtonloop(dt, 0, 1)
    pressure_update(engine, index, increment)
    model.assemble_dfm_linear_system(dt, engine.t, 0)
    assert runtime.diagnostic('vL')[1] != expected[1]
    engine.post_newtonloop(dt, engine.t, 0)
    model.assemble_dfm_linear_system(dt, engine.t, 0)
    np.testing.assert_array_equal(runtime.diagnostic('vL'), expected)


def test_replaced_pressure_state_discards_its_old_correction() -> None:
    model, well, dt = uniform_pressure_model()
    engine, runtime = model.physics.engine, model.wells['I1'].native
    baseline = runtime.diagnostic('vL')
    index = (well.well_head_idx + 2) * 2
    pressure_update(engine, index, np.spacing(100.0) / 8)
    np.asarray(engine.X)[index] = np.nextafter(100.0, np.inf)
    model.assemble_dfm_linear_system(dt, 0, 1)
    actual = runtime.diagnostic('vL')
    blocks = list(runtime.block_ids)
    runtime.evaluate(
        value_vector(np.asarray(engine.Xn).reshape(-1, 2)[blocks].ravel()),
        value_vector(np.asarray(engine.X).reshape(-1, 2)[blocks].ravel()),
        dt,
        0,
        1,
        False,
        True,
        engine.op_ders_arr,
    )
    np.testing.assert_array_equal(actual, runtime.diagnostic('vL'))
    np.asarray(engine.X)[index] = 100.0
    model.assemble_dfm_linear_system(dt, 0, 2)
    np.testing.assert_array_equal(runtime.diagnostic('vL'), baseline)


def test_fixed_wellhead_pressure_discards_free_pressure_correction() -> None:
    model, well, dt = uniform_pressure_model()
    engine, runtime = model.physics.engine, model.wells['I1'].native
    baseline = runtime.diagnostic('vL')
    pressure_update(engine, well.well_head_idx * 2, np.spacing(100.0) / 8)
    model.assemble_dfm_linear_system(dt, 0, 1)
    assert runtime.diagnostic('vL')[0] != baseline[0]
    model.physics.set_well_controls(
        well.control, well_control_iface.BHP, is_inj=False, target=100.0
    )
    model.assemble_dfm_linear_system(dt, 0, 2)
    np.testing.assert_array_equal(runtime.diagnostic('vL'), baseline)


@pytest.mark.parametrize('controlled', [False, True])
@pytest.mark.parametrize('reverse', [False, True])
def test_series_split_matches_one_pipe_residual_and_jacobian(
    controlled, reverse
) -> None:
    reference, split = (
        make_model('single', controlled),
        make_model('series', controlled, reverse),
    )
    for model in [reference, split]:
        model.assemble_dfm_linear_system(0.01 / 86400, 0, 0)
    np.testing.assert_allclose(
        np.asarray(split.physics.engine.RHS),
        np.asarray(reference.physics.engine.RHS),
        rtol=1e-10,
        atol=1e-10,
    )
    np.testing.assert_allclose(
        dense_jacobian(split.physics.engine),
        dense_jacobian(reference.physics.engine),
        rtol=1e-10,
        atol=1e-8,
    )
    owner = split.reservoir.get_well(split.pipe_network.connections[0].first[0])
    assert len(owner.dfm_connection_indices) == 3
    assert (
        owner.dfm_connection_indices[0]
        == pipe_connection_indices(
            split.physics.engine,
            index_vector([owner.well_head_idx, owner.well_head_idx + 1]),
        )[0]
    )


@pytest.mark.parametrize('controlled', [False, True])
@pytest.mark.parametrize('reverse', [False, True])
def test_series_transient_and_accepted_momentum_match_unsplit_pipe(
    tmp_path, controlled, reverse
) -> None:
    reference, split = (
        make_model('single', controlled),
        make_model('series', controlled, reverse),
    )
    for name, model in [('reference', reference), ('split', split)]:
        model.set_output(output_folder=str(tmp_path / name))
        model.run(0.3 / 86400, verbose=0)
    np.testing.assert_allclose(
        np.asarray(split.physics.engine.X),
        np.asarray(reference.physics.engine.X),
        rtol=1e-9,
        atol=1e-8,
    )
    network = split.pipe_network
    a, b = split.wells['I1'].native, split.wells['B'].native
    link = network.connections[0].pipe.native
    np.testing.assert_allclose(
        a.diagnostic('right_transport')[-1],
        link.diagnostic('right_transport' if reverse else 'left_transport')[0],
        rtol=1e-12,
    )
    np.testing.assert_allclose(
        b.diagnostic('left_transport')[0],
        link.diagnostic('left_transport' if reverse else 'right_transport')[0],
        rtol=1e-12,
    )
    assert link.accepted_steps == a.accepted_steps == b.accepted_steps
    assert a.diagnostic('right_transport')[-1] > 0


def test_network_link_pump_work_is_added_once() -> None:
    model = make_model('series', bridge_pump=True)
    dt = 0.01 / 86400
    model.assemble_dfm_linear_system(dt, 0, 0)
    power = model.pipe_network.connections[0].pipe.native.diagnostic('equipment_power')[
        0
    ]
    assert power > 0
    np.testing.assert_allclose(
        np.asarray(model.physics.engine.RHS).reshape(-1, 2).sum(axis=0),
        [0.0, -dt * 86.4 * power],
        atol=1e-9,
        rtol=1e-9,
    )


def test_plenum_shared_storage_and_global_mass_energy_conservation() -> None:
    model = make_model('star')
    dt = 0.01 / 86400
    model.assemble_dfm_linear_system(dt, 0, 0)
    engine, network = model.physics.engine, model.pipe_network
    junction = model.reservoir.wells[0].well_head_idx + 2
    assert np.asarray(model.reservoir.mesh.volume)[junction] == 0.5
    assert all(
        list(link.pipe.native.block_ids)[0] == junction for link in network.connections
    )
    np.testing.assert_allclose(
        np.asarray(engine.RHS).reshape(-1, 2).sum(axis=0), 0.0, atol=1e-8
    )
    for link in network.connections:
        assert link.pipe.native.effective_velocities()[1] > 0
        assert link.pipe.native.diagnostic('left_transport')[0] == 0
    operator = model.physics.reservoir_operators[0]
    values = np.asarray(engine.op_vals_arr).reshape(-1, model.physics.n_ops)
    potential = np.asarray(model.reservoir.mesh.cell_spe)

    def flux(upstream, velocity, area):
        result = values[upstream, operator.FLUX_OP + 2 : operator.FLUX_OP + 4].copy()
        result[1] += values[upstream, operator.GRAV_OP + 1] * potential[upstream]
        return result * values[upstream, operator.SAT_OP + 1] * velocity * area

    inlet = model.wells['I1']
    incoming = flux(
        junction - 1,
        inlet.native.effective_velocities()[-1],
        inlet.geometry.pipe_internal_A,
    )
    outgoing = [
        flux(
            junction,
            link.pipe.native.effective_velocities()[1],
            link.pipe.geometry.pipe_internal_A,
        )
        for link in network.connections
    ]
    np.testing.assert_allclose(
        np.asarray(engine.RHS).reshape(-1, 2)[junction],
        dt * (sum(outgoing) - incoming),
        rtol=1e-10,
        atol=1e-10,
    )
    volumetric = [
        link.pipe.native.effective_velocities()[1] * link.pipe.geometry.pipe_internal_A
        for link in network.connections
    ]
    np.testing.assert_allclose(
        volumetric[1] / volumetric[0], (0.12 / 0.08) ** 2, rtol=1e-12
    )
    assert model.wells['I1'].native.diagnostic('right_transport')[-1] == 0
    owner = model.reservoir.wells[0]
    assert len(owner.dfm_connection_indices) == 4
    assert len(set(owner.dfm_connection_indices)) == 4


def test_plenum_transient_converges_and_reset_rebuilds_history(tmp_path) -> None:
    model = make_model('star')
    model.set_output(output_folder=str(tmp_path))
    model.run(0.1 / 86400, verbose=0)
    assert np.isfinite(np.asarray(model.physics.engine.X)).all()
    np.testing.assert_allclose(model.physics.engine.t, 0.1 / 86400, atol=1e-15, rtol=0)
    assert all(
        link.pipe.native.accepted_steps > 1 for link in model.pipe_network.connections
    )
    assert model.wells['I1'].native.diagnostic('right_transport')[-1] == 0
    for link in model.pipe_network.connections:
        assert link.pipe.native.diagnostic('left_transport')[0] == 0
        right = link.pipe.native.diagnostic('right_transport')[0]
        assert right > 0
        np.testing.assert_allclose(
            model.wells[link.second[0]].native.diagnostic('left_transport')[0],
            right,
            rtol=1e-12,
        )
    steps = model.wells['I1'].native.accepted_steps
    with pytest.raises(NotImplementedError, match='complete model'):
        model.wells['I1'].reset_pipe_state()
    assert model.wells['I1'].native.accepted_steps == steps
    model.wells['B'].native.reset()
    with pytest.raises(RuntimeError, match='history'):
        model.assemble_dfm_linear_system(0.01 / 86400, model.physics.engine.t, 0)
    model.reset()
    assert all(link.pipe.native is None for link in model.pipe_network.connections)
    model.assemble_dfm_linear_system(0.01 / 86400, 0, 0)
    assert all(
        link.pipe.native.accepted_steps == 0 for link in model.pipe_network.connections
    )
