from darts.engines import well_control_iface

from darts.linear_solvers import SuperLUSolverSpec
from darts.models.darts_model import DartsModel
from darts.physics.base.physics import PhysicsBase
from darts.physics.base.property_container import PropertyContainer
from darts.physics.properties.basic import ConstFunc, PhaseRelPerm
from darts.physics.properties.density import DensityBasic
from darts.physics.properties.enthalpy import EnthalpyBasic
from darts.physics.properties.flash import ConstantK
from darts.reservoirs.adaptive_lgr import (
    AdaptiveLGRConfig,
    AdaptiveLGRMixin,
    initial_lgrs_from_config,
)
from darts.reservoirs.struct_reservoir import StructReservoir
from darts.reservoirs.struct_reservoir_with_lgr import StructReservoirWithLGR


class Model(AdaptiveLGRMixin, DartsModel):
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
        self.set_physics()
        self.ts_control.dt_first = 1e-4
        self.ts_control.dt_min = 1e-15
        self.ts_control.dt_mult = 2
        self.ts_control.dt_max = 0.5
        self.ts_control.runtime = 50

        self.timer.node["initialization"].stop()

    def set_solver(self):
        if self.platform == "cpu":
            self.linear_solver.spec = SuperLUSolverSpec()
        super().set_solver()
        self.nonlinear_solver.spec.tolerance = 1e-3
        self.nonlinear_solver.spec.max_iterations = 12
        self.linear_solver.spec.tolerance = 1e-4
        self.linear_solver.spec.max_iterations = 60

    def _make_parent_reservoir(self):
        return StructReservoir(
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
            depth=1000.0,
            hcap=2200.0,
            rcond=120.0,
        )

    def _make_lgr_reservoir(self, lgrs):
        parent = self._make_parent_reservoir()
        return StructReservoirWithLGR(
            self.timer,
            parent,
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
        # so heat capacities are specified in kJ/kmol/K.
        property_container.enthalpy_ev = {
            "G": EnthalpyBasic(hcap=37.0),
            "L": EnthalpyBasic(hcap=75.3),
        }
        property_container.conductivity_ev = {
            "G": ConstFunc(3.5),
            "L": ConstFunc(75.0),
        }
        property_container.rock_energy_ev = EnthalpyBasic(hcap=1.0)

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
            property_container.output_props['miu' + ph] = lambda jj=j: (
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
            axes_step=[299.0 / 199, composition_step, composition_step, 180.0 / 199],
            epsilon_z=epsilon,
            extrapolation_flag=True,
        )
        self.physics.add_property_region(property_container)

    def set_wells(self):
        self.reservoir.add_well("I1")
        inj_cell = self.reservoir.get_cell_index_in_parent_cell(
            self.perforation_parent_cells["I1"]
        )
        self.reservoir.add_perforation(
            "I1",
            res_cell_idx=inj_cell,
            well_diameter=0.1524,
            well_indexD=None,
        )

        self.reservoir.add_well("P1")
        prod_cell = self.reservoir.get_cell_index_in_parent_cell(
            self.perforation_parent_cells["P1"]
        )
        self.reservoir.add_perforation(
            "P1",
            res_cell_idx=prod_cell,
            well_diameter=0.1524,
            well_indexD=None,
        )

    def set_initial_conditions(self):
        input_distribution = {
            self.physics.vars[0]: 100.0,
            self.physics.vars[1]: 0.1,
            self.physics.vars[2]: 0.2,
            self.physics.vars[3]: 350.0,
        }
        return self.physics.set_initial_conditions_from_array(
            mesh=self.reservoir.mesh,
            input_distribution=input_distribution,
        )

    def set_well_controls(self):
        injection_composition = [1.0 - 2.0 * self.zero, self.zero]
        for idx, well in enumerate(self.reservoir.wells):
            if idx == 0:
                self.physics.set_well_controls(
                    wctrl=well.control,
                    control_type=well_control_iface.BHP,
                    is_inj=True,
                    target=140.0,
                    inj_composition=injection_composition,
                    inj_temp=320.0,
                )
            else:
                self.physics.set_well_controls(
                    wctrl=well.control,
                    control_type=well_control_iface.BHP,
                    is_inj=False,
                    target=80.0,
                )
