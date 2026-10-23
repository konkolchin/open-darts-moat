import abc
import json
import warnings
from pathlib import Path

import numpy as np


class Kinetics:
    def __init__(self, stoich: list):
        self.stoich = stoich

    @abc.abstractmethod
    def evaluate(self, pressure, temperature, x, sat):
        pass

    def evaluate_enthalpy(self, pressure, temperature, x, sat):
        return 0.0


class KineticBasic:
    def __init__(self, equi_prod, kin_rate_cte, ne, combined_ions=True):
        self.equi_prod = equi_prod
        self.kin_rate_cte = kin_rate_cte
        self.kinetic_rate = np.zeros(ne)
        self.combined_ions = combined_ions

    def evaluate(self, pressure, temperature, x, nu_sol):
        if self.combined_ions:
            ion_prod = (x[1][1] / 2) ** 2
            dQ = 1 - ion_prod / self.equi_prod
            self.kinetic_rate[1] = -self.kin_rate_cte * dQ * nu_sol
            self.kinetic_rate[-1] = -0.5 * self.kinetic_rate[1]
        else:
            ion_prod = x[1][1] * x[1][2]
            dQ = 1 - ion_prod / self.equi_prod
            self.kinetic_rate[1] = -self.kin_rate_cte * dQ * nu_sol
            self.kinetic_rate[2] = -self.kin_rate_cte * dQ * nu_sol
            self.kinetic_rate[-1] = -self.kinetic_rate[1]

        return self.kinetic_rate, dQ


class LawOfMassAction(Kinetics):
    """
    Law of Mass Action for kinetic reaction
    For reaction aA + bB <-> cC: rate = c * (1 - Q/K) with Q = [C]^c / [A]^a [B]^b
    """

    def __init__(
        self,
        stoich: list,
        nc_fl: int,
        fl_idx: int,
        equi_prod: float,
        kin_rate_cte: float,
    ):
        super().__init__(stoich)

        self.nc_fl = nc_fl
        self.fl_idx = fl_idx
        self.equi_prod = equi_prod
        self.kin_rate_cte = kin_rate_cte

    def evaluate(self, pressure, temperature, x, sat_sol):
        # For reaction aA + bB <-> cC
        # Calculate activity product Q = [C]^c / [A]^a [B]^b
        prod = 1.0
        for i in range(self.nc_fl):
            prod = (
                prod * x[self.fl_idx, i] ** self.stoich[i]
                if self.stoich[i] != 0
                else prod
            )

        # Calculate rate = c * As * (1-Q/K)
        dQ = 1.0 - prod / self.equi_prod
        rate = self.kin_rate_cte * sat_sol * dQ

        return [stoich * rate for stoich in self.stoich], dQ


class HydrateKinetics(Kinetics):
    def __init__(
        self,
        components: list,
        phases: list,
        Mw,
        hydrate_eos,
        fluid_eos: list,
        stoich: list = None,
        perm: float = 300.0,
        poro: float = 0.2,
        k: float = None,
        F_a=1.0,
        moridis: bool = True,
        enthalpy: bool = False,
    ):
        super().__init__(stoich)

        self.hydrate_eos = hydrate_eos
        self.fluid_eos = fluid_eos

        self.water_idx = components.index("H2O")
        self.guest_idx = 0 if self.water_idx == 1 else 1
        # self.hydrate_idx = components.index("H")

        self.a_idx = phases.index("Aq")
        self.v_idx = phases.index("V")
        self.h_idx = phases.index("sI")

        self.stoich = stoich
        if stoich is not None:
            self.nH = stoich[self.water_idx] / stoich[self.guest_idx]
        else:
            self.nH = None
        self.Mw = Mw

        self.K = (
            k if k is not None else 3.6e6 * 86400
        )  # reaction constant [kmol/(m^2 bar day)]
        self.F_a = F_a
        self.perm = perm * 1e-15  # mD to m2
        self.poro = poro

        if moridis:
            r_p = np.sqrt(45.0 * self.perm * (1 - self.poro) ** 2 / self.poro**3)
            self.A_s = (
                lambda sat: 0.879
                * self.F_a
                * (1 - self.poro)
                / r_p
                * sat[self.h_idx] ** (2.0 / 3.0)
            )
        else:
            self.K = 8.06 / Mw[-1] * 1e5 * 86400  # kg/m2.Pa.s
            r_p = 3.75e-4
            beta = 2.0 / 3.0
            self.A_s = lambda sat: (
                0.879
                * (1 - self.poro)
                / r_p
                * sat[self.v_idx] ** (2.0 / 3.0)
                * sat[self.a_idx] ** beta
                * (1 - sat[self.h_idx]) ** beta
            )

        self.enthalpy = enthalpy

    def calc_df(self, pressure, temperature, x):
        # Calculate fugacity difference between water in fluid phases and water in hydrate phase
        if x[0, 0] != 0.0:
            f0 = self.fluid_eos[0].fugacity(pressure, temperature, x[0, :])
        else:
            f0 = self.fluid_eos[1].fugacity(pressure, temperature, x[1, :])

        fwH = self.hydrate_eos.fw(pressure, temperature, f0)

        df = fwH - f0[self.water_idx]  # if df < 0 formation, if df > 0 dissociation
        xH = self.hydrate_eos.xH()

        return df, xH

    def evaluate(self, pressure, temperature, x, sat: list):
        df, xH = self.calc_df(pressure, temperature, x)

        # Reaction rate following Yin (2018)
        # surface area
        A_s = self.A_s(sat)

        # Thermodynamic parameters
        dE = -81e3  # activation energy [J/mol]
        R = 8.3145  # gas constant [J/(K.mol)]

        # K is reaction cons, A_s hydrate surface area, dE activation energy, driving force is fugacity difference
        self.rate = self.K * A_s * np.exp(dE / (R * temperature)) * df

        return [stoich * self.rate for stoich in self.stoich], df

    def evaluate_enthalpy(self, pressure, temperature, x, sat):
        if self.enthalpy:
            # Enthalpy change with dissociation (-ive, rate of hydrate component +ive)
            Cf = 33.72995  # J/kg cal/gmol
            if temperature - 273.15 > 0:
                C1, C2 = (13521, -4.02)
            else:
                C1, C2 = (6534, -11.97)
            en = Cf * (C1 + C2 / temperature) * 1e-3  # kJ/kg

            # Calculate molar weight of hydrate component
            if self.nH is None:
                mH = np.sum(x * self.Mw)
            else:
                mH = self.Mw[self.water_idx] * self.nH + self.Mw[self.guest_idx]

            H_diss = -en * mH  # kJ/kg * kg/kmol -> kJ/kmol

            return self.rate * H_diss  # rate [kmol/day] * [kJ/kmol] = [kJ/day]
        else:
            return 0.0


# ---------------------------
# Mineral kinetics working with databases
# ---------------------------


# Default databases directory; resolved relative to this module
_DEFAULT_DB_DIR = Path(__file__).parent / 'databases'


def _resolve_kinetic_db_path(kinetic_database: str | Path) -> Path:
    """Resolve path to kinetics JSON database.

    If `kinetic_database` is an existing path, use it. Otherwise, treat it as
    a name within the default databases directory and append .json.
    """
    candidate = Path(kinetic_database)
    if candidate.exists():
        return candidate
    named = _DEFAULT_DB_DIR / f"{str(kinetic_database)}.json"
    if named.exists():
        return named
    raise FileNotFoundError(
        f"Kinetics database not found: '{kinetic_database}'. "
        f"Checked '{candidate}' and '{named}'."
    )


def _load_kinetic_registry(db_path: Path) -> tuple[dict, dict]:
    """Minerals {formula: {mechanism: parameters}} and the database metadata ('_meta':
    'area_basis' of the rate constants, gas constant 'R'). A mechanism gives its rate
    constant as 'logk' at 'T_ref_K', or as the pre-exponential factor 'A' of A exp(-Ea/RT)."""
    with db_path.open('r', encoding='utf-8') as f:
        data = json.load(f)
    meta = data.pop('_meta', {})
    R = meta.get('R', ReactionMechanism.R_DEFAULT)
    # Normalize: compute pre-exponential factor k from logk when needed
    for mineral_name, mechanisms in data.items():
        if not isinstance(mechanisms, dict):
            raise ValueError(f"Invalid mechanisms block for {mineral_name}")
        for mechanism_name, params in mechanisms.items():
            if isinstance(params, dict) and 'k' not in params and 'logk' in params:
                try:
                    params['k'] = float(10 ** float(params['logk']))
                except Exception as exc:
                    raise ValueError(
                        f"Invalid logk for {mineral_name}/{mechanism_name}"
                    ) from exc
            elif isinstance(params, dict) and 'k' not in params and 'A' in params:
                params.setdefault('T_ref_K', 298.15)
                params['k'] = params['A'] * np.exp(
                    -params['Ea'] / (R * params['T_ref_K'])
                )
    return data, meta


# Each mechanism multiplies the rate by kin_state[key] ** parameter for these (key, parameter)
# pairs; 'basic' is the P&K / Kinec base term (negative order in a(H+)), 'sodium' the
# Na-catalysed term of Rimstidt (2015) with the total Na molality.
_MECHANISM_ORDERS = {
    'acidic': {'Act(H+)': 'n'},
    'neutral': {},
    'basic': {'Act(H+)': 'n'},
    'carbonate': {'Act(CO2)': 'n'},
    'carbonate_inhibited': {},
    'sodium': {'Act(H+)': 'n', 'm(Na)': 'n_Na'},
}
# ... and divides it by 1 + Kc * (sum of these kin_state entries): the aqueous-carbonate
# term of Oelkers & Addassi (2025)
_MECHANISM_INHIBITORS = {'carbonate_inhibited': ('Act(HCO3-)', 'Act(CO3-2)')}
_SUPPORTED_MECHANISMS = set(_MECHANISM_ORDERS)


class LinearReactionSurfaceArea:
    def __init__(self, initial_area_per_mol: float, area_basis: str | None = None):
        """
        Initialize the reaction surface area evaluator.
        :param initial_area_per_mol: initial area per mol [m2/mol]
        :type initial_area_per_mol: float
        :param area_basis: 'BET' or 'geometric' area, None if unspecified
        """
        self.s_init = initial_area_per_mol
        self.area_basis = area_basis

    def evaluate(self, vol_fraction):
        return self.s_init * vol_fraction


class ReactionMechanism:
    """
    Class representing an Arrhenius-type reaction mechanism
    with chemical affinity term (1-SR**p)**q.
    """

    R_DEFAULT = 8.314472  # universal gas constant [J/mol/K]

    def __init__(
        self,
        name,
        temperature_ref,
        k,
        Ea,
        *,
        p=1,
        q=1,
        orders=None,
        Kc=0.0,
        inhibitors=(),
        R=R_DEFAULT,
    ):
        # maximum saturation ratio threshold for chemical affinity term
        self.SR_threshold = 100
        # universal gas constant [J/mol/K]
        self.R = R
        # name of the mechanism
        self.name = name
        # reference temperature when rate parameters are given [K]
        self.temperature_ref = temperature_ref
        # pre-exponential factor [mol/m2/s]
        self.k = k
        # activation energy [J/mol]
        self.Ea = Ea
        # reaction orders {kin_state key: order}
        self.orders = orders or {}
        # Langmuir inhibition 1 / (1 + Kc * sum of the inhibitor kin_state entries)
        self.Kc, self.inhibitors = Kc, tuple(inhibitors)
        # chemical affinity parameter in (1-SR**p)**q term
        self.p = p
        # chemical affinity parameter in (1-SR**p)**q term
        self.q = q

    def evaluate(self, temperature, kin_state, SR, minimum=min):
        """
        Evaluate the reaction rate for a given temperature, speciation, and saturation ratio.
        :param temperature: temperature [K]
        :param kin_state: activities / molalities of the flash, by key
        :param SR: saturation ratio
        :param minimum: minimum of two values; a composition on dual numbers or traced
            values passes the ``A.minimum`` of its algebra
            (:mod:`darts.physics.base.op_program`)
        :return: reaction rate [mol/s/m2]
        """
        # calculate the Arrhenius factor
        k_arr = self.k * np.exp(
            (-self.Ea / self.R) * (1 / temperature - 1 / self.temperature_ref)
        )
        # impose maximum saturation ratio threshold on chemical affinity term
        SR_bound = minimum(SR, self.SR_threshold)
        # calculate the chemical affinity factor
        k_aff = (1 - SR_bound**self.p) ** self.q
        # activity / concentration dependence
        act = 1.0
        for key, order in self.orders.items():
            act = act * kin_state[key] ** order
        if self.inhibitors:
            act = act / (1.0 + self.Kc * sum(kin_state[k] for k in self.inhibitors))
        # calculate the reaction rate
        rate = k_arr * k_aff * act
        return rate


class KineticRate:
    """Evaluate mineral kinetic rates loaded from a kinetics database.

    Database may be a path or a named JSON in the default databases folder.
    """

    def __init__(
        self,
        min_z,
        mineral_name,
        mechanisms,
        surface_area_ev,
        kinetic_database: str | Path = 'PalandriKharaka',
        roughness: float | None = None,
    ):
        """Create a kinetic rate evaluator for a single mineral.

        Parameters
        - min_z: Composition floor of the simulation: the mineral reacts with the surface of
          its amount above it, and its amount up to the floor enters the accumulation at the
          mineral density, so a mineral held at the floor is inert
        - mineral_name: Mineral identifier, e.g. 'CaCO3'
        - mechanisms: List of mechanism names, e.g. ['acidic','neutral'], or None for all
          mechanisms the database lists for the mineral
        - surface_area_ev: Surface area evaluator, e.g. LinearReactionSurfaceArea
        - kinetic_database: Path or name of kinetics DB (without .json)
        - roughness: BET / geometric area ratio, given exactly when the database and the
          surface area evaluator state different 'area_basis'
        """
        self.min_z = min_z
        self.surface_area_ev = surface_area_ev

        db_path = _resolve_kinetic_db_path(kinetic_database)
        registry, meta = _load_kinetic_registry(db_path)

        self.mineral = self._validate_mineral(mineral_name, registry)
        mech_defs = registry[self.mineral]
        normalized_mechs = self._validate_mechanisms(mechanisms, mech_defs)
        # TST affinity 1 - SR^(1/sigma) unless a mechanism gives p, q
        sigma = mech_defs.get('sigma', 1.0)
        self.mechanisms = [
            ReactionMechanism(
                name=mech,
                temperature_ref=mech_defs[mech]['T_ref_K'],
                k=mech_defs[mech]['k'],
                Ea=mech_defs[mech]['Ea'],
                p=mech_defs[mech].get('p', 1.0 / sigma),
                q=mech_defs[mech].get('q', 1.0),
                orders={
                    key: mech_defs[mech][par]
                    for key, par in _MECHANISM_ORDERS[mech].items()
                },
                Kc=mech_defs[mech].get('Kc', 0.0),
                inhibitors=_MECHANISM_INHIBITORS.get(mech, ()),
                R=meta.get('R', ReactionMechanism.R_DEFAULT),
            )
            for mech in normalized_mechs
        ]
        self.area_factor = self._area_factor(
            meta.get('area_basis'),
            getattr(surface_area_ev, 'area_basis', None),
            roughness,
        )
        # the default set-up (the shipped P&K database with all its mechanisms and no area
        # conversion), whose OBL cache name carries no digest while its law is unchanged
        default = (
            db_path.resolve() == (_DEFAULT_DB_DIR / 'PalandriKharaka.json').resolve()
            and set(normalized_mechs) == set(self._validate_mechanisms(None, mech_defs))
            and self.area_factor == 1.0
        )
        self._default_law = self._law() if default else None

    def _law(self):
        return repr(
            ([sorted(vars(m).items()) for m in self.mechanisms], self.area_factor)
        )

    @property
    def cache_token(self):
        """Identifies the law in the OBL cache signature: all mechanism attributes and the
        area factor as they are when the cache is named; empty for the unchanged default."""
        law = self._law()
        return '' if law == self._default_law else law

    def evaluate(self, kin_state, solid_saturation, rho_s, temperature):
        """Compute kinetic rate [kmol/d/m3] for the configured mineral.

        Parameters
        - kin_state: Dict-like with activities/saturation ratios from the flash; expects
          'SR_<mineral>' and the keys of the mechanisms (_MECHANISM_ORDERS/_INHIBITORS)
        - solid_saturation: Solid saturation (volume fraction) of the mineral
        - rho_s: Solid molar density [kmol/m3]
        - temperature: Temperature [K]
        """
        if not self.mechanisms:
            return 0.0

        # calculate surface area [m2/mol]
        surface_area = self.surface_area_ev.evaluate(solid_saturation)

        # calculate kinetic rate [mol/s/m3]
        kinetic_rate = (
            -surface_area * (rho_s * 1000) * self.surface_rate(kin_state, temperature)
        )

        # convert to [kmol/d/m3]
        kinetic_rate = kinetic_rate * 60 * 60 * 24 / 1000
        return kinetic_rate

    def surface_rate(self, kin_state, temperature, minimum=min):
        """Rate per unit mineral surface [mol/s/m2] of the surface area evaluator: the
        sum over mechanisms of k_j(T) * prod(kin_state^orders) / (1 + Kc * inhibitors) *
        (1 - min(SR, cap)^p)^q, a function of the fluid speciation only (the
        :attr:`kin_state_keys` entries of ``kin_state``), times the BET / geometric
        conversion factor. Plain arithmetic and ``minimum`` (see
        :meth:`ReactionMechanism.evaluate`), so it also runs on dual numbers."""
        sr = kin_state['SR_' + self.mineral]
        return self.area_factor * sum(
            mech.evaluate(
                temperature=temperature, kin_state=kin_state, SR=sr, minimum=minimum
            )
            for mech in self.mechanisms
        )

    @property
    def kin_state_keys(self):
        """The ``kin_state`` entries :meth:`surface_rate` reads: 'SR_<mineral>', then the
        keys of the mechanisms in their order."""
        keys = [k for m in self.mechanisms for k in (*m.orders, *m.inhibitors)]
        return list(dict.fromkeys(['SR_' + self.mineral] + keys))

    @staticmethod
    def _area_factor(db_basis, area_basis, roughness):
        """Converts a rate per database area to a rate per surface-area-evaluator area."""
        for basis in (db_basis, area_basis):
            if basis not in (None, 'BET', 'geometric'):
                raise ValueError(f"area_basis must be 'BET' or 'geometric': {basis!r}")
        if db_basis is None or area_basis is None or db_basis == area_basis:
            if roughness is not None:
                raise ValueError(
                    f"roughness converts between two stated, different area bases, got "
                    f"{db_basis!r} (database) and {area_basis!r} (surface area)"
                )
            if db_basis is not None and area_basis is None:
                warnings.warn(
                    f"rates per {db_basis} area are applied unconverted: the surface "
                    f"area evaluator states no area_basis",
                    stacklevel=3,
                )
            return 1.0
        if roughness is None or not roughness > 0:
            raise ValueError(
                f"rates per {db_basis} area on a {area_basis} surface area need the "
                f"roughness (BET / geometric area) > 0, got {roughness!r}"
            )
        return roughness if db_basis == 'BET' else 1.0 / roughness

    @staticmethod
    def _validate_mineral(mineral_name: str, registry: dict) -> str:
        if not isinstance(mineral_name, str) or not mineral_name.strip():
            raise ValueError("'mineral_name' must be a non-empty string")
        mineral_key = mineral_name.strip()
        if mineral_key not in registry:
            supported = sorted(registry.keys())
            raise ValueError(
                f"Unsupported mineral '{mineral_name}'. Supported: {supported}"
            )
        return mineral_key

    @staticmethod
    def _validate_mechanisms(mechanisms, mech_defs: dict) -> list[str]:
        # the mineral's mechanisms; its other entries are metadata (phase, sigma)
        available = [m for m, p in mech_defs.items() if isinstance(p, dict)]
        if mechanisms is None:
            mechanisms = available
        if not isinstance(mechanisms, list | tuple) or len(mechanisms) == 0:
            raise ValueError("'mechanisms' must be a non-empty list of strings")
        clean: list[str] = []
        for mech in mechanisms:
            if not isinstance(mech, str):
                raise ValueError("Mechanism names must be strings")
            mk = mech.strip().lower()
            if mk not in _SUPPORTED_MECHANISMS:
                raise ValueError(
                    f"Unsupported mechanism '{mech}'. "
                    f"Supported: {sorted(_SUPPORTED_MECHANISMS)}"
                )
            if mk not in available:
                raise ValueError(
                    f"Mechanism '{mk}' is not available for this mineral. "
                    f"Available: {sorted(available)}"
                )
            if mk not in clean:
                clean.append(mk)
        return clean
