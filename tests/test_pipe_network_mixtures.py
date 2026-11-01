"""
Component and energy transport through a two-inlet DFM plenum.
"""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from darts.engines import ms_well, value_vector
from darts.physics.base.physics import PhysicsBase
from darts.physics.base.property_container import PropertyContainer
from darts.physics.eos_physics import EoSPhysics
from darts.physics.properties.basic import ConstFunc, PhaseRelPerm
from darts.physics.properties.eos_properties import EoSDensity
from darts.pipes.define_pipe_geometry import PipeGeometry
from darts.pipes.network import DFMPipeNetwork
from darts.pipes.pipe import Pipe


def mixture_network(multiphase=False, compressor=False):
    from dartsflash.components import CompData
    from dartsflash.libflash import EoS
    from dartsflash.mixtures import DARTSFlash, Mixture

    path = (
        Path(__file__).resolve().parents[1]
        / 'models/dfm_well/1ph_1comp_thermal_dfm_well_vs_olga/model.py'
    )
    spec = importlib.util.spec_from_file_location('mixture_network_model', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    model = module.Model()
    components = ['C1', 'nC4'] if multiphase else ['CO2', 'N2']
    phases = ['G', 'L']
    data = CompData(components, setprops=True)
    physics = EoSPhysics(
        components,
        phases,
        model.timer,
        state_spec=PhysicsBase.StateSpecification.PT,
        axes_step=[0.01, 0.01, 0.5],
        axes_origin=[1.0, 0.0, 300.0],
        epsilon_z=1e-11,
    )
    model.physics = physics
    mixture = Mixture(data)
    mixture.set_vl_eos(vl_eos_name='PR', root_order=[EoS.MAX, EoS.MIN])
    mixture.init_flash(flash_type=DARTSFlash.FlashType.PTFlash)
    physics.set_mixture(mixture)
    pc = PropertyContainer(
        phases, components, Mw=data.Mw, temperature=None, rock_comp=0, eps_z=1e-11
    )
    pc.flash_ev = physics.get_flash_ev()
    pc.density_ev = {
        ph: EoSDensity(eos=mixture.eos['PR'], root_flag=root)
        for ph, root in zip(phases, [EoS.MAX, EoS.MIN], strict=False)
    }
    pc.enthalpy_ev = {
        ph: physics.get_enthalpy_ev_from_flash(phase_idx=j)
        for j, ph in enumerate(phases)
    }
    pc.viscosity_ev = {'G': ConstFunc(0.015), 'L': ConstFunc(0.2)}
    pc.conductivity_ev = {ph: ConstFunc(0.0) for ph in phases}
    pc.rel_perm_ev = {
        ph: PhaseRelPerm(kind, swc=0.0, sgr=0.0, n=1.0)
        for ph, kind in zip(phases, ['gas', 'oil'], strict=False)
    }
    pc.IFT_ev = ConstFunc(0.02)
    physics.add_property_region(pc)
    pc.output_props = {'temperature': lambda: pc.temperature}
    for j, ph in enumerate(phases):
        for prefix, attribute in [('s', 'sat'), ('rho', 'dens'), ('mu', 'mu')]:
            pc.output_props[prefix + ph] = lambda j=j, attribute=attribute: getattr(
                pc, attribute
            )[j]
        for i, component in enumerate(components):
            pc.output_props[f'x{component}_in_{ph}_mass'] = lambda j=j, i=i: pc.x_mass[
                j, i
            ]
    pressure = 20.0 if multiphase else 5.0
    temperature = 300.0 if multiphase else 320.0

    def wells():
        for name in ['I1', 'B', 'C']:
            geometry = PipeGeometry(name, [10.0] * 3, 0.1, inclination_angle=90.0)
            geometry.TVD_segments[:] = 1000.0
            model.wells[name] = Pipe(
                name,
                geometry,
                physics,
                model.reservoir,
                None,
                prop_eval_method='OBL',
                drift_flux_model='tang_2019',
            )
            model.reservoir.add_well(name, ms_well.MS_Type.DFM, well_geometry=geometry)
        network = DFMPipeNetwork(model)
        network.add_plenum('J', ('I1', -1), 0.02)
        network.connect('JB', ('I1', -1), ('B', 0), 10.0, 0.1, prop_eval_method='OBL')
        link = network.connect(
            'JC', ('I1', -1), ('C', 0), 10.0, 0.1, prop_eval_method='OBL'
        )
        if compressor:
            from darts.pipes.compressor_thermodynamics import CompressorThermodynamics
            from darts.pipes.equipment import EquipmentCurve, FixedSpeedGasCompressor

            ps = Mixture(CompData(components, setprops=True))
            ps.set_vl_eos(vl_eos_name='PR', root_order=[EoS.MAX, EoS.MIN])
            ps.init_pxflash(
                flash_type=DARTSFlash.FlashType.PSFlash,
                pxflash_ftol=1e-12,
                pxflash_ttol=1e-11,
            )
            link.add_compressor(
                0,
                FixedSpeedGasCompressor(
                    EquipmentCurve([0.0, 1.0], [1.25, 1.0]),
                    EquipmentCurve([0.0, 1.0], [0.7, 0.8]),
                ),
                CompressorThermodynamics(pc, ps.eos['PR'], ps),
            )

    def initial_conditions():
        physics.set_initial_conditions_from_array(
            mesh=model.reservoir.mesh,
            input_distribution={
                'pressure': pressure,
                physics.vars[1]: 0.5,
                'temperature': temperature,
            },
        )
        for well in model.reservoir.wells:
            offsets = {
                'I1': [0.03, 0.02, 0.0],
                'B': [0.01, 0.02, 0.03],
                'C': [-0.01, -0.02, -0.03],
            }[well.name]
            z = {'I1': [0.6, 0.6, 0.5], 'B': [0.4] * 3, 'C': [0.5] * 3}[well.name]
            well.init_state = value_vector(
                np.column_stack(
                    [pressure + np.asarray(offsets), z, [temperature] * 3]
                ).ravel()
            )

    model.set_wells = wells
    model.set_initial_conditions = initial_conditions
    model.set_well_controls = lambda: None
    model.apply_rhs_flux = lambda dt, t: None
    model.init()
    model.nonlinear_solver.spec.tolerance = 1e-7
    return model


@pytest.mark.parametrize(
    'multiphase,compressor', [(False, False), (True, False), (False, True)]
)
def test_two_inlet_component_energy_balance(multiphase, compressor):
    model = mixture_network(multiphase, compressor)
    dt = 0.001 / 86400
    model.assemble_dfm_linear_system(dt, 0.0, 0)
    engine, physics = model.physics.engine, model.physics
    links = model.pipe_network.connections
    power = sum(
        np.sum(link.pipe.native.diagnostic('equipment_power')) for link in links
    )
    np.testing.assert_allclose(
        np.asarray(engine.RHS).reshape(-1, 3).sum(axis=0),
        [0.0, 0.0, -dt * 86.4 * power],
        atol=1e-9,
        rtol=1e-9,
    )
    assert model.wells['I1'].native.effective_velocities()[1] > 0
    assert links[0].pipe.native.effective_velocities()[0] < 0
    assert links[1].pipe.native.effective_velocities()[0] > 0
    op = physics.reservoir_operators[0]
    values = np.asarray(engine.op_vals_arr).reshape(-1, physics.n_ops)
    junction = model.reservoir.wells[0].well_head_idx + 2
    saturation = values[junction, op.SAT_OP : op.SAT_OP + 2]
    if multiphase:
        assert np.all(saturation > 0.01)
    if compressor:
        assert power > 0
    potential = np.asarray(model.reservoir.mesh.cell_spe)

    def flux(left, right, velocities, area):
        result = np.zeros(3)
        for phase, velocity in enumerate(velocities):
            upstream = left if velocity > 0 else right
            transported = values[
                upstream, op.FLUX_OP + phase * 3 : op.FLUX_OP + (phase + 1) * 3
            ].copy()
            transported[-1] += (
                values[upstream, op.GRAV_OP + phase] * potential[upstream]
            )
            result += (
                transported * values[upstream, op.SAT_OP + phase] * velocity * area
            )
        return result

    inlet = model.wells['I1']
    velocities = np.asarray(inlet.native.effective_velocities()).reshape(2, -1)
    expected = -flux(
        junction - 1, junction, velocities[:, -1], inlet.geometry.pipe_internal_A
    )
    for link in links:
        left, right = link.pipe.native.block_ids
        expected += flux(
            left,
            right,
            link.pipe.native.effective_velocities(),
            link.pipe.geometry.pipe_internal_A,
        )
    np.testing.assert_allclose(
        np.asarray(engine.RHS).reshape(-1, 3)[junction],
        dt * expected,
        atol=1e-9,
        rtol=1e-9,
    )


@pytest.mark.parametrize(
    'multiphase,compressor', [(False, False), (True, False), (False, True)]
)
def test_mixture_network_accepts_successive_timesteps(multiphase, compressor):
    model = mixture_network(multiphase, compressor)
    dt = 0.0001 / 86400
    engine = model.physics.engine
    initial = np.asarray(engine.X).copy()
    for step in range(5):
        assert model.run_timestep(dt, step * dt, verbose=0)
        engine.t = (step + 1) * dt
        model.after_converged_timestep()
    state = np.asarray(engine.X).reshape(-1, 3)
    assert np.isfinite(state).all()
    assert np.all((state[:, 1] > 0.0) & (state[:, 1] < 1.0))
    assert np.max(np.abs(np.asarray(engine.X) - initial)) > 1e-8
    for link in model.pipe_network.connections:
        assert link.pipe.native.accepted_steps == 5
