from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from darts.physics.base.property_container import (
    PropertyContainer as BasePropertyContainer,
)

if TYPE_CHECKING:
    # Only for static analysis/type hints: darts.physics.base.physics imports (via
    # operator_evaluator.py) this module's base class, so importing it here for
    # real would be circular.
    from darts.physics.base.physics import PhysicsBase


class PropertyContainer(BasePropertyContainer):
    """
    This is the Property container class for the element-based reactive flow model.
    Chemical equilibrium is calculated using third-party geochemical equilibrium solver.
    """

    def __init__(
        self,
        phases,
        components_name,
        Mw,
        stoich_matrix,
        nc_sol=0,
        np_sol=0,
        eps_z=1e-11,
        temperature=None,
        fc_mask=None,
    ):
        """
        Constructor for PropertyContainer class.
        :param phases: dict mapping phase name -> index (order arbitrary)
        :type phases: dict[str, int]
        :param components_name: List of components names
        :type components_name: List[str]
        :param Mw: Dictionary of molar weights of components [kg/kmol]
        :type Mw: Dict[str, float]
        :param stoich_matrix: Stoichiometric matrix
        :type stoich_matrix: np.ndarray
        :param nc_sol: Number of components in solid phase
        :type nc_sol: int
        :param np_sol: Number of components in pure phase
        :type np_sol: int
        :param eps_z: Minimum composition value
        :type eps_z: float
        :param temperature: Temperature, for isothermal simulation
        :type temperature: float | None
        :param fc_mask: Fluid component mask
        :type fc_mask: List[bool]
        """

        # find key by value for disctionary
        phase_name = [
            list(phases.keys())[list(phases.values()).index(id)]
            for id in range(len(phases))
        ]
        super().__init__(
            phases_name=phase_name,
            components_name=components_name,
            Mw=Mw,
            nc_sol=nc_sol,
            np_sol=np_sol,
            eps_z=eps_z,
            temperature=temperature,
        )
        self.components_name = np.array(self.components_name)
        self.stoich_matrix = stoich_matrix

        # Define primary fluid constituents
        if fc_mask is None:
            self.fc_mask = self.nc * [True]
        else:
            self.fc_mask = fc_mask
        self.fc_idx = {
            comp: i for i, comp in enumerate(self.components_name[self.fc_mask])
        }
        self.Mw_array = np.array([self.Mw[c] for c in self.components_name])
        self.n_solid = (~self.fc_mask).sum()

        # Map user-provided phase names to roles (gas/aqueous) independent of order
        self.phase_idx = self._build_phase_index(phases)
        self.ph = np.array([self.phase_idx['gas'], self.phase_idx['aq']], dtype=np.intp)

        # to retrieve fluid component fractions from state
        self.f_mask_state = np.concatenate([[False], self.fc_mask[:-1]])
        # to retrieve solid component fractions from state
        self.s_mask_state = np.concatenate([[False], ~self.fc_mask[:-1]])

        # figure out spec
        self.minerals = self.components_name[~self.fc_mask]

        self.sat_overall = np.zeros(self.nph + 1)
        self.diffusivity = np.zeros((self.nph, self.nc))
        self.sat_minerals = np.zeros(self.n_solid)
        self.kin_rates = np.zeros(self.n_solid)
        self.rock_compr = np.zeros(self.n_solid)

        # Define custom evaluators
        self.rock_density_ev = {}
        self.rock_compr_ev = {}

    def check_properties(self, state_spec: PhysicsBase.StateSpecification = None):
        pass

    @staticmethod
    def _build_phase_index(phases: dict[str, int]) -> dict:
        """
        Build a mapping from logical roles ('gas', 'aq') to indices using the
        user-provided phases dict (phase name -> index), tolerant to aliases.
        """
        aliases = {
            'gas': {'gas', 'v', 'vap', 'vapor', 'vapour', 'gasphase', 'g'},
            'aq': {
                'aq',
                'aqueous',
                'liq',
                'liquid',
                'water',
                'wat',
                'brine',
                'liquidphase',
            },
        }

        role_to_idx: dict[str, int] = {}
        for name, idx in phases.items():
            low = name.lower()
            if low in aliases['gas']:
                role_to_idx.setdefault('gas', idx)
            if low in aliases['aq']:
                role_to_idx.setdefault('aq', idx)

        missing = {'gas', 'aq'} - set(role_to_idx)
        if missing:
            raise ValueError(
                f"Could not determine phase roles for {missing}. "
                f"Use recognizable phase names; got phases={phases}."
            )

        return role_to_idx

    def evaluate_flash(self, state, state_spec=None):
        """
        Run the geochemical equilibrium solve at the given state and store the raw
        flash outputs on this container.

        Only the expensive third-party equilibrium call lives here; the derived
        properties are computed from the stored outputs in :meth:`evaluate_properties`,
        so tabulated results (see :class:`~darts.physics.base.operator_evaluator.FlashOperators`)
        can be restored via :meth:`set_flash_results` without re-solving.
        Also captures the full-species molar fractions (``molar_aq_fractions``/``molar_gas_fractions``),
        so :class:`OutputPropertyContainer` sharing this container's tabulated flash via
        ``flash_region`` can read them from the row instead of re-solving.

        :param state: state variables [pres, comp_0, ..., comp_N-1, temperature (optional)]
        :type state: value_vector
        :param state_spec: Unused argument, added to conform to PropertyOperators API
        """
        (
            nu_v,
            x,
            y,
            rho_phases,
            kin_state,
            fluid_volume,
            molar_aq_fractions,
            molar_gas_fractions,
        ) = self.flash_ev.evaluate(state)
        self.flash_nu_v = nu_v
        # Kept for ConversionOperators (volumetric-to-molar initialization), which
        # reuses tabulated flash results through the same row contract.
        self.flash_fluid_volume = float(fluid_volume)
        self.flash_x_aq = np.asarray(x, dtype=float).copy()
        self.flash_y_gas = np.asarray(y, dtype=float).copy()
        self.flash_rho_phases = dict(rho_phases)
        self.kin_state = kin_state
        self.flash_molar_aq_fractions = np.asarray(
            molar_aq_fractions, dtype=float
        ).copy()
        self.flash_molar_gas_fractions = np.asarray(
            molar_gas_fractions, dtype=float
        ).copy()

    def flash_row_width(self) -> int:
        """
        Fixed float-row width needed to round-trip flash results through the C++ flash point store.
        Part of the mandatory flash-row contract together with :meth:`get_flash_snapshot`
        and :meth:`set_flash_results` -- overriding any one of the three requires overriding all three
        (see :func:`~darts.physics.base.operator_evaluator.assert_flash_snapshot_consistent`).

        Layout: nu_v (1) + x_aq (nc) + y_gas (nc) + rho_phases (2: 'aq', 'gas') +
        kin_state (3 fixed activities + one 'SR_<mineral>' per mineral) +
        molar_aq_fractions (n_aq species) + molar_gas_fractions (n_gas species) +
        fluid_volume (1). The species fractions are unused by this container's own
        :meth:`evaluate_properties` but let :class:`OutputPropertyContainer` share
        this row via ``flash_region`` instead of re-solving; ``fluid_volume`` is
        consumed by ``ConversionOperators`` during initialization.

        :return: Row width = 2*nc + n_solid + 7 + n_aq + n_gas
        :rtype: int
        """
        if len(self.flash_ev.mineral_names) != self.n_solid:
            raise ValueError(
                f"flash_ev.mineral_names ({len(self.flash_ev.mineral_names)}) must "
                f"match n_solid ({self.n_solid}) for the flash row layout to be valid"
            )
        n_aq = len(self.flash_ev.aqueous_species)
        n_gas = len(self.flash_ev.gas_species)
        return 2 * self.nc + self.n_solid + 7 + n_aq + n_gas

    def get_flash_snapshot(self, row) -> None:
        """
        Pack the raw flash outputs currently held by this container (set by :meth:`evaluate_flash`)
        into ``row``, so :meth:`set_flash_results` can restore them later without re-solving.

        :param row: Pre-allocated row of length >= :meth:`flash_row_width`
        :type row: numpy.ndarray
        """
        nc = self.nc
        row[0] = self.flash_nu_v
        row[1 : 1 + nc] = self.flash_x_aq
        row[1 + nc : 1 + 2 * nc] = self.flash_y_gas
        row[1 + 2 * nc] = self.flash_rho_phases['aq']
        row[2 + 2 * nc] = self.flash_rho_phases['gas']
        row[3 + 2 * nc] = self.kin_state['Act(H+)']
        row[4 + 2 * nc] = self.kin_state['Act(CO2)']
        row[5 + 2 * nc] = self.kin_state['Act(H2O)']
        base = 6 + 2 * nc
        for i, mineral in enumerate(self.flash_ev.mineral_names):
            row[base + i] = self.kin_state['SR_' + mineral]
        base_species = base + self.n_solid
        n_aq = len(self.flash_molar_aq_fractions)
        n_gas = len(self.flash_molar_gas_fractions)
        row[base_species : base_species + n_aq] = self.flash_molar_aq_fractions
        row[base_species + n_aq : base_species + n_aq + n_gas] = (
            self.flash_molar_gas_fractions
        )
        row[base_species + n_aq + n_gas] = self.flash_fluid_volume

    def set_flash_results(self, row, state, state_spec=None) -> None:
        """
        Restore raw flash outputs from a row produced by :meth:`get_flash_snapshot`,
        skipping the equilibrium solve.

        :param row: Row obtained from :meth:`get_flash_snapshot` (or read back from
                    the flash point store)
        :type row: numpy.ndarray
        :param state: state the row was taken at, not needed for this container's own flash outputs
        :type state: value_vector
        :param state_spec: Unused, added to conform to the PropertyContainer API
        """
        nc = self.nc
        self.flash_nu_v = float(row[0])
        self.flash_x_aq = row[1 : 1 + nc].copy()
        self.flash_y_gas = row[1 + nc : 1 + 2 * nc].copy()
        self.flash_rho_phases = {
            'aq': float(row[1 + 2 * nc]),
            'gas': float(row[2 + 2 * nc]),
        }
        kin_state = {
            'Act(H+)': float(row[3 + 2 * nc]),
            'Act(CO2)': float(row[4 + 2 * nc]),
            'Act(H2O)': float(row[5 + 2 * nc]),
        }
        base = 6 + 2 * nc
        for i, mineral in enumerate(self.flash_ev.mineral_names):
            kin_state['SR_' + mineral] = float(row[base + i])
        self.kin_state = kin_state
        base_species = base + self.n_solid
        n_aq = len(self.flash_ev.aqueous_species)
        n_gas = len(self.flash_ev.gas_species)
        self.flash_molar_aq_fractions = row[base_species : base_species + n_aq].copy()
        self.flash_molar_gas_fractions = row[
            base_species + n_aq : base_species + n_aq + n_gas
        ].copy()
        self.flash_fluid_volume = float(row[base_species + n_aq + n_gas])

    def evaluate_properties(self, state):
        """
        Evaluate derived phase properties from the flash outputs currently held by
        this container (set by :meth:`evaluate_flash` or :meth:`set_flash_results`).

        :param state: state variables [pres, comp_0, ..., comp_N-1, temperature (optional)]
        :type state: value_vector
        """
        nu_v = self.flash_nu_v
        x = self.flash_x_aq
        y = self.flash_y_gas
        rho_phases = self.flash_rho_phases
        idx_g = self.phase_idx['gas']
        idx_a = self.phase_idx['aq']
        self.nu_solid = state[self.s_mask_state]
        # convert to overall molar fraction
        self.nu[idx_g] = nu_v * (1 - self.nu_solid.sum())
        self.nu[idx_a] = 1 - nu_v - self.nu_solid.sum()

        pressure = state[0]
        # molar densities in kmol/m3
        self.dens_m[idx_a], self.dens_m[idx_g] = rho_phases['aq'], rho_phases['gas']
        self.dens_m_solid = np.array(
            [v.evaluate(pressure) / self.Mw[k] for k, v in self.rock_density_ev.items()]
        )

        # Get saturations
        if nu_v > 0:
            vol_sum = (
                self.nu[idx_g] / self.dens_m[idx_g]
                + self.nu[idx_a] / self.dens_m[idx_a]
                + (self.nu_solid / self.dens_m_solid).sum()
            )
            self.sat_overall[idx_g] = self.nu[idx_g] / self.dens_m[idx_g] / vol_sum
            self.sat_overall[idx_a] = self.nu[idx_a] / self.dens_m[idx_a] / vol_sum
            self.sat_overall[self.nph] = (
                self.nu_solid / self.dens_m_solid
            ).sum() / vol_sum
        else:
            vol_sum = (
                self.nu[idx_a] / self.dens_m[idx_a]
                + (self.nu_solid / self.dens_m_solid).sum()
            )
            self.sat_overall[idx_g] = 0
            self.sat_overall[idx_a] = self.nu[idx_a] / self.dens_m[idx_a] / vol_sum
            self.sat_overall[self.nph] = (
                self.nu_solid / self.dens_m_solid
            ).sum() / vol_sum
        self.sat_minerals = self.nu_solid / self.dens_m_solid / vol_sum

        # composition per phase (aligned with phases_name order)
        self.x.fill(0)
        self.x[idx_g] = y
        self.x[idx_a] = x

        self.pc = self.capillary_pressure_ev.evaluate(self.sat_overall)

        fluid_sat_sum = np.sum(self.sat_overall[: self.nph])
        for j in range(self.nph):
            M = np.sum(self.Mw_array * self.x[j])
            self.dens[j] = self.dens_m[j] * M
            self.sat[j] = (
                self.sat_overall[j] / fluid_sat_sum if fluid_sat_sum > 0 else 0.0
            )
            self.kr[j] = self.rel_perm_ev[self.phases_name[j]].evaluate(self.sat[j])
            self.diffusivity[j] = self.diffusion_ev[self.phases_name[j]].evaluate()

        # phase viscosities
        self.mu[idx_g] = self.viscosity_ev[self.phases_name[idx_g]].evaluate(
            pressure=pressure, temperature=self.temperature
        )
        self.mu[idx_a] = self.viscosity_ev[self.phases_name[idx_a]].evaluate(
            density=self.dens[idx_a], temperature=self.temperature
        )

        for i, k in enumerate(self.rock_compr_ev.keys()):
            self.rock_compr[i] = self.rock_compr_ev[k].evaluate(pressure)
            self.kin_rates[i] = self.kinetic_rate_ev[k].evaluate(
                self.kin_state,
                self.sat_minerals[i],
                self.dens_m_solid[i],
                self.temperature,
            )


class OutputPropertyContainer(PropertyContainer):
    """
    Helper that prepares chemistry species-based output properties

    state:
    p - pressure in [bar]
    z_{1}, ..., z_{n_m} - mineral molar fractions in rock + fluid mixture
    z_{n_m+1}, ..., z_{n_c-1} - fluid molar fractions in fluid only

    output properties:
    - molar fractions of aqueous fluid species in aqueous phase
    - molar fractions of vapourous fluid species in vapour phase
    - vapour saturation in fluid only
    - porosity
    - activity of H+
    - activity of CO2
    - saturation ratio of minerals
    - reaction rate of minerals

    Inherits :class:`PropertyContainer`'s ``evaluate_flash``/``flash_row_width``/
    ``get_flash_snapshot``/``set_flash_results`` unchanged,
    so this container can share a region's tabulated flash results via ``flash_region``
    (see :meth:`~PhysicsBase.add_property_region`) or run privately with no code duplication.
    Only :meth:`evaluate_properties` differs: species-level output quantities instead of
    :class:`PropertyContainer`'s phase properties (dens, mu, kr, ...).
    """

    def __init__(self, property_container, props_name: list[str] | None = None):
        self.property = property_container
        self.nc = property_container.nc
        self.nph = property_container.nph
        self.n_solid = property_container.n_solid
        self.flash_ev = property_container.flash_ev
        self.eps_z = property_container.eps_z

        self.x = np.zeros(len(self.flash_ev.aqueous_species))
        self.y = np.zeros(len(self.flash_ev.gas_species))
        self.satV = 0.0
        self.porosity = 0.0
        self.ActH = 0.0
        self.ActCO2 = 0.0
        self.SR = np.zeros(len(self.flash_ev.mineral_names))
        self.kin_rates = np.zeros(len(self.property.rock_compr_ev.keys()))

        self.output_props = {
            **{
                'x_' + species: (lambda i=i: self.x[i])
                for i, species in enumerate(self.flash_ev.aqueous_species)
            },
            **{
                'y_' + species: (lambda i=i: self.y[i])
                for i, species in enumerate(self.flash_ev.gas_species)
            },
            'satV': lambda: self.satV,
            'porosity': lambda: self.porosity,
            'ActH': lambda: self.ActH,
            'ActCO2': lambda: self.ActCO2,
            **{
                'SR_' + mineral: (lambda i=i: self.SR[i])
                for i, mineral in enumerate(self.flash_ev.mineral_names)
            },
            **{
                'rate_' + mineral: (lambda i=i: self.kin_rates[i])
                for i, mineral in enumerate(self.flash_ev.mineral_names)
            },
        }

    def evaluate_properties(self, state):
        """
        Evaluate output properties from the flash outputs currently held by this
        container (set by the inherited :meth:`PropertyContainer.evaluate_flash` or
        :meth:`PropertyContainer.set_flash_results`).

        :param state: state variables [pres, comp_0, ..., comp_N-1, temperature (optional)]
        :type state: value_vector
        """
        nu_v = self.flash_nu_v
        rho_phases = self.flash_rho_phases
        kin_state = self.kin_state
        self.x[:] = self.flash_molar_aq_fractions
        self.y[:] = self.flash_molar_gas_fractions

        nu_s_minerals = state[self.property.s_mask_state]
        nu_s = nu_s_minerals.sum()
        dens_m_solid = np.array(
            [
                v.evaluate(state[0]) / self.property.Mw[k]
                for k, v in self.property.rock_density_ev.items()
            ]
        )
        nu_s_rho_s = (nu_s_minerals / dens_m_solid).sum()
        nu_v = nu_v * (1 - nu_s)
        nu_a = 1 - nu_v - nu_s
        rho_a, rho_v = rho_phases['aq'], rho_phases['gas']

        if nu_v > 0:
            denom = nu_v / rho_v + nu_a / rho_a + nu_s_rho_s
            sv = nu_v / rho_v / denom
        else:
            denom = nu_a / rho_a + nu_s_rho_s
            sv = 0
        sa = nu_a / rho_a / denom
        ss = nu_s_rho_s / denom
        sv_sa_sum = sv + sa
        self.satV = sv / sv_sa_sum if sv_sa_sum > 0 else 0.0
        self.porosity = 1 - ss

        sat_minerals = nu_s_minerals / dens_m_solid / denom
        self.ActH = kin_state['Act(H+)']
        self.ActCO2 = kin_state['Act(CO2)']

        for i, mineral in enumerate(self.flash_ev.mineral_names):
            self.SR[i] = kin_state['SR_' + mineral]

        for i, k in enumerate(self.property.rock_compr_ev.keys()):
            self.kin_rates[i] = self.property.kinetic_rate_ev[k].evaluate(
                kin_state, sat_minerals[i], dens_m_solid[i], self.property.temperature
            )
