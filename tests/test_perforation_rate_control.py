import numpy as np
import pytest

pytest.importorskip("darts.engines")

from darts.engines import value_vector, well_control_iface
from darts.models.darts_model import DartsModel
from darts.physics.base.physics import PhysicsBase
from darts.physics.base.property_container import PropertyContainer
from darts.reservoirs.struct_reservoir import StructReservoir


class _ConstantOnePhaseProperties(PropertyContainer):
    def __init__(self):
        super().__init__(
            phases_name=["water"],
            components_name=["water"],
            Mw=np.ones(1),
            eps_z=1e-12,
            temperature=300.0,
        )
        self.x = np.ones((1, 1))

    def check_properties(self, state_spec=None):
        """
        Validate the isothermal specification for directly computed properties.
        """
        assert state_spec == PhysicsBase.StateSpecification.P
        self.state_spec = state_spec

    def evaluate(self, state, state_spec=None):
        state_np = np.asarray(state)
        self.pressure = state_np[0]
        self.ph = np.array([0], dtype=np.intp)
        self.dens[0] = 1000.0
        self.dens_m[0] = 1000.0
        self.mu[0] = 1.0
        self.nu[0] = 1.0
        self.compute_saturation()
        self.kr[0] = 1.0
        self.pc[0] = 0.0
        return 0


class _PerforationRateModel(DartsModel):
    def __init__(self, perforated_cells, ms_epm, is_inj):
        super().__init__()
        self.perforated_cells = perforated_cells
        self.ms_epm = ms_epm
        self.is_inj = is_inj
        self.target = len(perforated_cells)

        self.reservoir = StructReservoir(
            self.timer,
            nx=3,
            ny=1,
            nz=1,
            dx=10.0,
            dy=10.0,
            dz=10.0,
            permx=100.0,
            permy=100.0,
            permz=100.0,
            poro=0.2,
            depth=1000.0,
        )
        self.physics = PhysicsBase(
            components=["water"],
            phases=["water"],
            timer=self.timer,
            state_spec=PhysicsBase.StateSpecification.P,
            axes_step=[5.0],
            axes_origin=[1.0],
        )
        self.physics.add_property_region(_ConstantOnePhaseProperties())

    def set_wells(self):
        self.reservoir.add_well("W")
        for cell in self.perforated_cells:
            self.reservoir.add_perforation(
                "W",
                res_cell_idx=(cell, 1, 1),
                well_index=1.0,
                well_indexD=0.0,
                ms_epm=self.ms_epm,
            )

    def set_initial_conditions(self):
        self.physics.set_initial_conditions_from_array(
            mesh=self.reservoir.mesh,
            input_distribution={self.physics.vars[0]: 200.0},
        )

    def set_well_controls(self):
        well = self.reservoir.wells[0]
        self.physics.set_well_controls(
            wctrl=well.control,
            control_type=well_control_iface.MOLAR_RATE,
            is_inj=self.is_inj,
            target=self.target,
            phase_name="water",
            rate_control_location=well_control_iface.PERFORATIONS,
        )


def _assemble_control(perforated_cells, ms_epm, is_inj):
    model = _PerforationRateModel(perforated_cells, ms_epm, is_inj)
    model.init()

    engine = model.physics.engine
    well = model.reservoir.wells[0]
    state = np.asarray(engine.X, dtype=float)
    pressure_offset = 1e-3 if is_inj else -1e-3
    state[well.well_head_idx] = 200.0 + pressure_offset
    for local_well_block, reservoir_block, _, _ in well.perforations:
        state[reservoir_block] = 200.0
        state[well.well_body_idx + local_well_block] = 200.0 + pressure_offset
    engine.X = value_vector(state)
    engine.assemble_linear_system(1.0)

    rows = np.asarray(engine.jac_rows, dtype=np.int64)
    cols = np.asarray(engine.jac_cols, dtype=np.int64)
    values = np.asarray(engine.jac_vals, dtype=float)
    row_begin = rows[well.well_head_idx]
    row_end = rows[well.well_head_idx + 1]
    row_jacobian = dict(
        zip(cols[row_begin:row_end], values[row_begin:row_end], strict=False)
    )
    return model, well, row_jacobian


@pytest.mark.parametrize("is_inj", [True, False])
def test_single_perforation_rate_control(is_inj):
    model, well, row_jacobian = _assemble_control([2], ms_epm=False, is_inj=is_inj)

    reservoir_block = well.perforations[0][1]
    assert model.physics.engine.RHS[well.well_head_idx] == pytest.approx(0.0, abs=1e-10)
    assert set(row_jacobian) == {
        reservoir_block,
        well.well_head_idx,
        well.well_body_idx,
    }
    assert row_jacobian[reservoir_block] == pytest.approx(-1000.0)
    assert row_jacobian[well.well_body_idx] == pytest.approx(1000.0)


@pytest.mark.parametrize("is_inj", [True, False])
def test_multiple_perforations_shared_epm_segment(is_inj):
    model, well, row_jacobian = _assemble_control([1, 3], ms_epm=False, is_inj=is_inj)

    reservoir_blocks = {perf[1] for perf in well.perforations}
    assert model.physics.engine.RHS[well.well_head_idx] == pytest.approx(0.0, abs=1e-10)
    assert set(row_jacobian) == reservoir_blocks | {
        well.well_head_idx,
        well.well_body_idx,
    }
    assert row_jacobian[well.well_body_idx] == pytest.approx(2000.0)
    for reservoir_block in reservoir_blocks:
        assert row_jacobian[reservoir_block] == pytest.approx(-1000.0)


@pytest.mark.parametrize("is_inj", [True, False])
def test_multiple_perforations_separate_epm_segments(is_inj):
    model, well, row_jacobian = _assemble_control([1, 3], ms_epm=True, is_inj=is_inj)

    reservoir_blocks = {perf[1] for perf in well.perforations}
    well_blocks = {well.well_body_idx + perf[0] for perf in well.perforations}
    assert model.physics.engine.RHS[well.well_head_idx] == pytest.approx(0.0, abs=1e-10)
    assert set(row_jacobian) == reservoir_blocks | well_blocks | {well.well_head_idx}
    for reservoir_block in reservoir_blocks:
        assert row_jacobian[reservoir_block] == pytest.approx(-1000.0)
    for well_block in well_blocks:
        assert row_jacobian[well_block] == pytest.approx(1000.0)
