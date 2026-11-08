import numpy as np
from darts.reservoirs.struct_reservoir import StructReservoir
from darts.models.darts_model import DartsModel
from darts.engines import sim_params
from darts.nonlinear_solvers import NewtonSolver, ChopSpec

from darts.physics.base.physics import PhysicsBase
from darts.physics.base.property_container import PropertyContainer

from darts.physics.properties.basic import ConstFunc, PhaseRelPerm
from properties import GasFoamRelPerm
from darts.physics.properties.flash import ConstantK
from darts.physics.properties.density import DensityBasic, DensityBrineCO2
from darts.physics.properties.enthalpy import EnthalpyBasic

import numpy as np

class Model_therm(DartsModel):
    def __init__(self):
        # Call base class constructor
        super().__init__()

        # Measure time spend on reading/initialization
        self.timer.node["initialization"].start()

        self.set_reservoir()
        self.set_physics()

        self.ts_control.dt_first = 0.001
        self.ts_control.dt_min = 1e-15
        self.ts_control.dt_mult = 2
        self.ts_control.dt_max = 10
        self.ts_control.runtime = 100

        self.timer.node["initialization"].stop()

    def set_solver(self):
        # Linear-solver settings live on self.linear_solver (the LinearSolverSpec).
        super().set_solver()  # platform default nonlinear + linear solvers
        self.nonlinear_solver = NewtonSolver(tolerance=1e-2, max_iterations=10,
            chop=ChopSpec(mode='local'))
        self.linear_solver.spec.tolerance = 1e-3
        self.linear_solver.spec.max_iterations = 50

    def set_reservoir(self):
        nx = 1000
        self.reservoir = StructReservoir(self.timer, nx=nx, ny=1, nz=1, dx=1, dy=10, dz=10, permx=100, permy=100,
                                         permz=10, poro=0.3, depth=1000, hcap=2200, rcond=181.44)

        return

    def set_wells(self):
        self.reservoir.add_well("I1")
        self.reservoir.add_perforation("I1", res_cell_idx=(1, 1, 1))
        self.reservoir.add_well("P1")
        self.reservoir.add_perforation("P1", res_cell_idx=(self.reservoir.nx, 1, 1))

    def set_physics(self):
        """Physical properties"""
        # Create property containers:
        self.zero = 1e-8
        components = ['CO2', 'H2O', 'SUR', 'OIL']
        phases = ['gas', 'wat', 'oil']
        nc = len(components)
        Mw = [44.01, 18.015, 30, 50]

        self.ini_stream = [self.zero, 0.8, self.zero]

        property_container = ModelProperties(phases_name=phases, components_name=components, Mw=Mw, min_z=self.zero/10)

        """ properties correlations """
        property_container.flash_ev = ConstantK(nc-1, [1e10, 1e-10, 1e-10], self.zero)
        property_container.density_ev = dict([('gas', DensityBasic(compr=1e-4, dens0=733)),
                                              ('oil', DensityBasic(compr=1e-5, dens0=800)),
                                              ('wat', DensityBrineCO2(components, compr=1e-6, dens0=980))])
        property_container.viscosity_ev = dict([('gas', ConstFunc(0.2611)),
                                                ('oil', ConstFunc(0.9)),
                                                ('wat', ConstFunc(0.511))])
        property_container.enthalpy_ev = dict([('wat', EnthalpyBasic(hcap=4.18)),
                                               ('oil', EnthalpyBasic(hcap=1.0)),
                                               ('gas', EnthalpyBasic(hcap=0.01))])
        property_container.rock_energy_ev = EnthalpyBasic(hcap=1.0)

        property_container.conductivity_ev = dict([('wat', ConstFunc(1.)),
                                                   ('oil', ConstFunc(1.)),
                                                   ('gas', ConstFunc(1.)),])

        pfoam = np.array([100, 0.35, 1000])
        property_container.rel_perm_ev = dict([('gas', GasFoamRelPerm("gas", pfoam, swc=0.2, sgr=0.2, n=1.3, kre=0.94)),
                                               ('oil', PhaseRelPerm("oil", swc=0.2, sgr=0.2, n=1.3, kre=0.94)),
                                               ('wat', PhaseRelPerm("wat", swc=0.2, sgr=0.2, n=4.2, kre=0.2))])

        """ Activate physics """
        thermal = True
        state_spec = PhysicsBase.StateSpecification.PT if thermal else PhysicsBase.StateSpecification.P
        # 1 p + (nc-1) z + 1 T
        nz = len(components) - 1
        ax_step = [1.0] + [1e-3] * nz + [0.18]
        ax_origin = [1.0] + [self.zero / 10] * nz + [273.15 + 20]
        self.physics = PhysicsBase(components, phases, self.timer, state_spec=state_spec,
                                     axes_step=ax_step, axes_origin=ax_origin,
                                     epsilon_z=self.zero / 10)
        self.physics.add_property_region(property_container)

        return

    def set_initial_conditions(self):
        input_distribution = {self.physics.vars[0]: 50.,
                              self.physics.vars[1]: self.ini_stream[0],
                              self.physics.vars[2]: self.ini_stream[1],
                              self.physics.vars[3]: self.ini_stream[2],
                              self.physics.vars[4]: 350,
                              }
        return self.physics.set_initial_conditions_from_array(mesh=self.reservoir.mesh,
                                                              input_distribution=input_distribution)

    def set_well_controls(self):
        from darts.engines import well_control_iface
        w = self.reservoir.wells[0]
        self.physics.set_well_controls(wctrl=w.control, control_type=well_control_iface.BHP,
                                       is_inj=False, target=50.)
        w = self.reservoir.wells[1]
        self.physics.set_well_controls(wctrl=w.control, control_type=well_control_iface.BHP,
                                       is_inj=False, target=50.)


class ModelProperties(PropertyContainer):
    def __init__(self, phases_name, components_name, Mw, min_z=1e-11):
        # Call base class constructor
        super().__init__(phases_name, components_name, Mw, min_z=min_z, temperature=None)

    def run_flash(self, pressure, temperature, zc, state_spec=None):
        flash_key = self.state_spec if state_spec is None else state_spec
        flash_ev = self.flash_ev[flash_key]

        zc_r = zc[:-1] / (1 - zc[-1])
        flash_ev.evaluate(pressure, temperature, zc_r)
        self.temperature = temperature
        flash_results = flash_ev.get_flash_results()
        nu = np.array(flash_results.nu)
        xr = np.array(flash_results.X).reshape(self.nph-1, self.nc-1)
        V = nu[0]

        if V <= 0:
            V = 0
            xr[1] = zc_r
            ph = [1, 2]
        elif V >= 1:
            V = 1
            xr[0] = zc_r
            ph = [0, 2]
        else:
            ph = [0, 1, 2]

        for i in range(self.nc - 1):
            for j in range(2):
                self.x[j][i] = xr[j][i]

        self.x[-1][-1] = 1

        self.nu[0] = V * (1 - zc[-1])
        self.nu[1] = (1 - V) * (1 - zc[-1])
        self.nu[2] = zc[-1]

        return np.array(ph, dtype=np.intp)
