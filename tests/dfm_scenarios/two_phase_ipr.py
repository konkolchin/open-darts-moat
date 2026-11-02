"""
Two-phase scenario of the linear IPR and the lateral heat of DFM wells: a well of 5
segments, one of which has an IPR connection with a pressure offset and an intercept to a
radial reservoir at its depth, with CO2-H2O or CO2-C1-H2O in the state specification P,
PT, PH or PS, uniform in the middle of an OBL cell of every axis: 100 bar, the composition
z and the thermal variable, or 320 K in P. On request the well exchanges heat with an
earth from 300 K at the wellhead to 350 K, except at its perforated segment, and a second
well, the same, perforates the second ring.
"""

import darts  # noqa: F401  (its libstdc++ must load before numpy's)

# isort: split
import numpy as np
from dartsflash.components import CompData
from dartsflash.libflash import EoS
from dartsflash.mixtures import DARTSFlash, Mixture

from darts.engines import ms_well, value_vector
from darts.models.dfm_model import DFMWellModel
from darts.physics.base.physics import PhysicsBase
from darts.physics.base.property_container import PropertyContainer
from darts.physics.eos_physics import EoSPhysics
from darts.physics.properties.basic import ConstFunc, PhaseRelPerm
from darts.physics.properties.density import Garcia2001
from darts.physics.properties.eos_properties import EoSDensity, EoSEnthalpy
from darts.physics.properties.viscosity import Fenghour1998, Islam2012
from darts.pipes.add_lateral_heat_exchange import (
    SemiAnalyticalWellLateralHeatTransfer,
    SemiAnalyticalWellLateralHeatTransferAssembler,
)
from darts.pipes.define_pipe_geometry import PipeGeometry
from darts.pipes.interfacial_tension import IFT_multicomponent_MCM
from darts.pipes.linear_dfm_well_ipr import (
    LinearDFMWellIPR,
    LinearDFMWellIPRConnection,
    PI_Type,
)
from darts.pipes.pipe import Pipe
from darts.reservoirs.struct_radial_reservoir import StructRadialReservoir

# the thermal variable of a two-phase state at 100 bar and z_CO2 = 0.52: T [K], molar
# enthalpy [kJ/kmol], molar entropy
THERMAL = dict(P=[], PT=320.0, PH=-24110.0, PS=-83.3)
THERMAL_AXIS = dict(
    P=([], []), PT=([273.15], [5.0]), PH=([-50000.0], [500.0]), PS=([-200.0], [1.0])
)
PI = {PI_Type.MOLAR: 1e3, PI_Type.MASS: 1e5, PI_Type.VOLUMETRIC: 1e2}


class Initial:
    """The state of the well segments."""

    def __init__(self, state):
        self.initial_conditions_vector = np.tile(state, 5)


class Model(DFMWellModel):
    def __init__(
        self,
        spec,
        pi_type,
        native=True,
        segment=3,
        z=0.52,
        thermal=None,
        heat=None,
        n_wells=1,
    ):
        """
        :param spec: State specification, 'P', 'PT', 'PH' or 'PS'
        :param pi_type: PI_Type of the connection
        :param native: Whether the engine evaluates the connection, or it is only stored
        :param segment: Segment of the connection, from 1 at the wellhead
        :param z: Overall composition, of CO2-H2O, or of CO2-C1-H2O for two values
        :param thermal: Thermal variable, by default that of THERMAL
        :param heat: Whether the engine assembles the lateral heat, which is only stored
            if False; None for a well without it
        :param n_wells: Number of wells, 1 or 2
        """
        super().__init__()
        self.pi_type, self.native, self.segment = pi_type, native, segment
        self.heat, self.n_wells = heat, n_wells
        self.state = np.r_[100.0, z, THERMAL[spec] if thermal is None else thermal]
        grid = dict(nr=2, nz=1, dr=5, dz=50, R0=0.05, R1=10, logspace=True)
        rock = dict(
            poro=0.2 * np.ones(2), permr=115 * np.ones(2), permz=115 * np.ones(2)
        )
        self.reservoir = StructRadialReservoir(
            self.timer, **grid, **rock, rcond=181.44, hcap=2200, depth=50 * segment - 25
        )
        self.reservoir.grav_acceleration_for_spe = 9.80665
        self.set_physics(
            spec, ["CO2", "C1", "H2O"] if np.size(z) == 2 else ["CO2", "H2O"]
        )

    def set_physics(self, spec, names):
        phases, flash = ["G", "L"], "PT" if spec == "P" else spec
        flash_type = getattr(DARTSFlash.FlashType, flash + "Flash")
        comp_data = CompData(names, setprops=True)
        mixture = Mixture(comp_data)
        mixture.set_vl_eos("PR", hybrid_aq_eos_name="Aq", root_order=[EoS.STABLE])
        mixture.set_aq_eos(aq_eos_name="Aq")
        limits = {} if flash == "PT" else dict(t_min=280.0, t_max=500.0, t_init=320.0)
        mixture.init_flash(flash_type=flash_type, eos_order=["PR", "Aq"], **limits)
        origin, step = THERMAL_AXIS[spec]
        self.physics = EoSPhysics(
            names,
            phases,
            self.timer,
            state_spec=getattr(PhysicsBase.StateSpecification, spec),
            axes_step=[2.0, *[0.05] * (len(names) - 1), *step],
            axes_origin=[1.0, *[0.0] * (len(names) - 1), *origin],
            epsilon_z=1e-11,
        )
        self.physics.set_mixture(mixture)
        pc = PropertyContainer(
            phases,
            names,
            Mw=comp_data.Mw,
            eps_z=1e-11,
            temperature=320.0 if spec == "P" else None,
            rock_comp=0,
        )
        pc.flash_ev = self.physics.get_flash_ev()
        pc.density_ev = dict(G=EoSDensity(eos=mixture.eos["PR"]), L=Garcia2001(names))
        # compute_total_enthalpy of the PT reference evaluates them outside a PX flash
        if flash == "PT":
            enthalpy = (
                EoSEnthalpy(eos=mixture.eos["PR"]),
                EoSEnthalpy(eos=mixture.eos["Aq"]),
            )
        else:
            enthalpy = [self.physics.get_enthalpy_ev_from_flash(j) for j in (0, 1)]
        pc.enthalpy_ev = dict(zip(phases, enthalpy, strict=True))
        pc.viscosity_ev = dict(G=Fenghour1998(), L=Islam2012(names))
        pc.conductivity_ev = dict(G=ConstFunc(10.0), L=ConstFunc(170.0))
        pc.rel_perm_ev = dict(
            G=PhaseRelPerm("gas", swc=0.0, sgr=0.0, n=1.0),
            L=PhaseRelPerm("oil", swc=0.0, sgr=0.0, n=1.0),
        )
        pc.IFT_ev = IFT_multicomponent_MCM(names)
        self.physics.add_property_region(pc)
        pc.output_props = {"temperature": lambda: pc.temperature}
        for j, ph in enumerate(phases):
            pc.output_props["s" + ph] = lambda jj=j: pc.sat[jj]
            pc.output_props["rho" + ph] = lambda jj=j: pc.dens[jj]
            pc.output_props["mu" + ph] = lambda jj=j: pc.mu[jj]
            for i, comp in enumerate(names):
                key = f"x{comp}_in_{ph}_mass"
                pc.output_props[key] = lambda jj=j, ii=i: pc.x_mass[jj, ii]

    def set_wells(self):
        for ring in range(1, self.n_wells + 1):
            name = f"I{ring}"
            geometry = PipeGeometry(name, 50 * np.ones(5), 0.1, 0.0, 2.5e-5, False)
            self.wells[name] = Pipe(
                name,
                geometry,
                self.physics,
                self.reservoir,
                Initial(self.state),
                verbose=False,
            )
            self.reservoir.add_well(name, ms_well.MS_Type.DFM, well_geometry=geometry)
            self.reservoir.add_perforation(
                name, (ring, 1, 1), self.segment, 0.1, well_index=0.0, well_indexD=0.0
            )
            pi = PI[self.pi_type]
            self.linear_ipr = LinearDFMWellIPR(
                self,
                [LinearDFMWellIPRConnection(name, 0, pi, self.pi_type, 0.2, 0.3 * pi)],
            )
            if self.heat is not None:
                evaluator = SemiAnalyticalWellLateralHeatTransfer(
                    name,
                    geometry,
                    dict(T=np.linspace(300.0, 350.0, 5), c=1250.0, K=2.1, rho=2650.0),
                    outermost_layer_OD=0.12,
                    Ui=50.0,
                    perforated_segments=[self.segment - 1],
                )
                self.lateral_heat = SemiAnalyticalWellLateralHeatTransferAssembler(
                    self, self.reservoir.get_well(name), evaluator
                )
        if not self.native:
            self.dfm_iprs.clear()
        if not self.heat:
            self.dfm_heat.clear()

    def set_initial_conditions(self):
        mesh = self.reservoir.mesh
        mesh.initial_state.resize(mesh.n_res_blocks * self.state.size)
        np.asarray(mesh.initial_state)[:] = np.tile(self.state, mesh.n_res_blocks)
        for w in self._dfm_wells():
            w.init_state = value_vector(np.tile(self.state, w.num_segments))
