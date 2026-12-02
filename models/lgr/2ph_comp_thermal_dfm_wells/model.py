import numpy as np
from darts.engines import ms_well, value_vector, well_control_iface

from darts.linear_solvers import SuperLUSolverSpec
from darts.models.dfm_pipe_model import DFMPipeModel
from darts.physics.base.physics import PhysicsBase
from darts.physics.base.property_container import PropertyContainer
from darts.physics.properties.basic import ConstFunc, PhaseRelPerm
from darts.physics.properties.density import DensityBasic
from darts.physics.properties.enthalpy import EnthalpyBasic
from darts.physics.properties.flash import ConstantK
from darts.pipes.define_pipe_geometry import PipeGeometry
from darts.pipes.interfacial_tension import IFT_multicomponent_MCM
from darts.pipes.pipe import Pipe
from darts.pipes.set_initial_conditions import LinearAmbientTemperature
from darts.reservoirs.adaptive_lgr import (
    AdaptiveLGRConfig,
    AdaptiveLGRMixin,
    initial_lgrs_from_config,
)
from darts.reservoirs.struct_reservoir import StructReservoir
from darts.reservoirs.struct_reservoir_with_lgr import StructReservoirWithLGR


class Model(AdaptiveLGRMixin, DFMPipeModel):
    def __init__(self, use_amr: bool = True):
        super().__init__()

        self.timer.node["initialization"].start()

        self.zero = 1e-8
        self.use_amr = use_amr
        self.parent_shape = (10, 1, 1)
        self.perforation_parent_cells = {
            "I1": (2, 1, 1),
            "P1": (9, 1, 1),
        }
        self.perforation_fractions = {
            "I1": (0.5, 0.5, 0.5),
            "P1": (0.5, 0.5, 0.5),
        }
        self.amr_config = AdaptiveLGRConfig(
            refine=(7, 7, 1),
            buffer_cells=1,
            gradient_threshold=0.25,
            indicator_variables=("CO2", "C1", "temperature"),
            seed_parent_cells=tuple(self.perforation_parent_cells.values()),
            patch_name_prefix="amr",
        )
        self.lgrs = initial_lgrs_from_config(self.parent_shape, self.amr_config)
        self.amr_history = []

        self.set_reservoir()
        self.reservoir.grav_acceleration_for_spe = 9.80665
        self.set_physics()
        self.ts_control.dt_first = 1e-7
        self.ts_control.dt_min = 1e-15
        self.ts_control.dt_mult = 2
        self.ts_control.dt_max = 1e-4
        self.ts_control.runtime = 0.01

        self.timer.node["initialization"].stop()

    def set_solver(self):
        if self.platform == "cpu":
            self.linear_solver.spec = SuperLUSolverSpec()
        super().set_solver()
        self.nonlinear_solver.spec.tolerance = 1e-3
        self.nonlinear_solver.spec.max_iterations = 12
        self.nonlinear_solver.spec.coupled_well_res_norm_method = 2
        self.linear_solver.spec.tolerance = 1e-4
        self.linear_solver.spec.max_iterations = 60

    def _make_parent_reservoir(self):
        parent = StructReservoir(
            self.timer,
            nx=self.parent_shape[0],
            ny=self.parent_shape[1],
            nz=self.parent_shape[2],
            dx=20.0,
            dy=20.0,
            dz=10.0,
            permx=100.0,
            permy=100.0,
            permz=10.0,
            poro=0.3,
            depth=2005.0,
            hcap=2200.0,
            rcond=120.0,
        )
        # TODO: Using large boundary cells below is required because the production well does not produce without a pump. Pump implementation is required.
        parent.boundary_volumes["yz_minus"] = 1e20
        parent.boundary_volumes["yz_plus"] = 1e20
        return parent

    def _make_lgr_reservoir(self, lgrs):
        return StructReservoirWithLGR(
            self.timer,
            self._make_parent_reservoir(),
            lgrs,
            lgr_coarse_fine_tran_mode="normal",
        )

    def set_reservoir(self):
        self.reservoir = self._make_lgr_reservoir(self.lgrs)

    def set_physics(self):
        epsilon = 1e-9
        components = ["CO2", "C1", "H2O"]
        phases = ["G", "L"]
        molecular_weights = [44.01, 16.04, 18.015]

        property_container = PropertyContainer(
            phases_name=phases,
            components_name=components,
            Mw=molecular_weights,
            eps_z=epsilon,
            temperature=None,
        )
        property_container.flash_ev = ConstantK(
            len(components), [4.0, 2.0, 0.1], self.zero
        )
        property_container.density_ev = {
            "G": DensityBasic(compr=1e-3, dens0=200.0),
            "L": DensityBasic(compr=1e-5, dens0=600.0),
        }
        property_container.viscosity_ev = {
            "G": ConstFunc(0.05),
            "L": ConstFunc(0.5),
        }
        property_container.rel_perm_ev = {
            "G": PhaseRelPerm("gas"),
            "L": PhaseRelPerm("oil"),
        }
        # EnthalpyBasic is multiplied by molar density in the energy operators,
        # so heat capacities are specified in kJ/kmol/K. With the old heat capacities,
        # the injection well with both WHP and rate control failed because of unexpected
        # temperature increase of the block below the top segment during injection.
        property_container.enthalpy_ev = {
            "G": EnthalpyBasic(hcap=37.0),
            "L": EnthalpyBasic(hcap=75.3),
        }
        property_container.conductivity_ev = {
            "G": ConstFunc(3.5),
            "L": ConstFunc(75.0),
        }
        property_container.rock_energy_ev = EnthalpyBasic(hcap=1.0)

        property_container.IFT_ev = IFT_multicomponent_MCM(components)

        property_container.output_props = {}
        property_container.output_props['temperature'] = lambda: (
            property_container.temperature
        )
        for j, ph in enumerate(phases):
            property_container.output_props['s' + ph] = lambda jj=j: (
                property_container.sat[jj]
            )
            property_container.output_props['rho' + ph] = lambda jj=j: (
                property_container.dens[jj]
            )
            property_container.output_props['mu' + ph] = lambda jj=j: (
                property_container.mu[jj]
            )
            for i, comp in enumerate(components):
                property_container.output_props[f'x{comp}_in_{ph}_mass'] = (
                    lambda jj=j, ii=i: property_container.x_mass[jj, ii]
                )

        composition_step = (1.0 - 3.0 * epsilon) / 199
        self.physics = PhysicsBase(
            components,
            phases,
            self.timer,
            state_spec=PhysicsBase.StateSpecification.PT,
            axes_origin=[1.0, epsilon, epsilon, 293.15],
            axes_step=[299.0 / 199, composition_step, composition_step, 280.0 / 199],
            epsilon_z=epsilon,
            extrapolation_flag=True,
        )
        self.physics.add_property_region(property_container)

    def set_wells(self):
        self.wells = {}
        self._add_dfm_well(
            well_name="I1",
            parent_cell=self.perforation_parent_cells["I1"],
            fractions=self.perforation_fractions["I1"],
        )
        self._add_dfm_well(
            well_name="P1",
            parent_cell=self.perforation_parent_cells["P1"],
            fractions=self.perforation_fractions["P1"],
        )

    def _add_dfm_well(
        self,
        well_name: str,
        parent_cell: tuple[int, int, int],
        fractions: tuple[float, float, float],
    ):
        segments_lengths = 50 * np.ones(40)
        segments_lengths = np.append(segments_lengths, 10)  # 10 is the reservoir thickness
        well_diameter = 0.1524
        well_geometry = PipeGeometry(
            well_name,
            segments_lengths,
            well_diameter,
            inclination_angle=0.0,
        )
        pipe_head_pressure = 1.0
        pipe_head_temperature = 25 + 273.15  # Kelvin
        temp_grad = 0.03  # deg C/meter
        pipe_head_segment_index = 0
        initial_conditions = LinearAmbientTemperature(
            pipe_name=well_name,
            pipe_geom=well_geometry,
            physics=self.physics,
            pipe_head_pressure=pipe_head_pressure,
            pipe_head_temperature=pipe_head_temperature,
            temp_grad=temp_grad,
            pipe_head_segment_index=pipe_head_segment_index,
            initial_conditions_dict={
                "phases_names": ["L"],
                "phases_compositions": [[0.01, 0.01, 0.98]],
                "pipe_intervals": [[0.0, well_geometry.pipe_length]],
            },
        )
        self.wells[well_name] = Pipe(
            well_name,
            well_geometry,
            self.physics,
            self.reservoir,
            initial_conditions,
            prop_eval_method="direct",
        )

        self.reservoir.add_well(
            well_name,
            ms_well.MS_Type.DFM,
            well_geometry=well_geometry,
        )
        res_cell_idx = self.reservoir.get_cell_index_in_parent_cell(
            parent_cell,
            fractions=fractions,
        )
        self.reservoir.add_perforation(
            well_name,
            res_cell_idx=res_cell_idx,
            well_seg_idx=well_geometry.num_segments,
            well_diameter=well_geometry.pipe_ID,
            well_indexD=None,
            with_peaceman_for_coupled_well_reservoir=True,
        )

    def set_initial_conditions(self):
        input_distribution = {
            self.physics.vars[0]: 118.74907,
            self.physics.vars[1]: 0.01,
            self.physics.vars[2]: 0.01,
            self.physics.vars[3]: 358.15000,
        }
        self.physics.set_initial_conditions_from_array(
            mesh=self.reservoir.mesh,
            input_distribution=input_distribution,
        )

        for well in self.reservoir.wells:
            initial_state = self.wells[
                well.name
            ].initial_conditions.initial_conditions_vector.copy()
            if well.name == "I1":
                # Seed downward flow so the initial injector rate equation has a pressure derivative.
                initial_state[0] = 1.001 * initial_state[self.physics.n_vars]
            well.init_state = value_vector(initial_state)

    def set_well_controls(self):
        injection_composition = [0.90, 0.099]
        for idx, well in enumerate(self.reservoir.wells):
            if idx == 0:
                self.physics.set_well_controls(
                    wctrl=well.control,
                    control_type=well_control_iface.MASS_RATE,
                    is_inj=True,
                    target=5 * 24 * 60 * 60,
                    inj_composition=injection_composition,
                    inj_temp=345.0,
                )
            else:
                self.physics.set_well_controls(
                    wctrl=well.control,
                    control_type=well_control_iface.BHP,
                    is_inj=False,
                    target=1.0,
                )
