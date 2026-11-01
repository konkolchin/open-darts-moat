"""
Liquid-gas interfacial-tension.
"""

import numpy as np

# %% Parachors of some components for computing interfacial tension (IFT)
# Source: The book "The Properties of Petroleum Fluids, 2nd edition (McCain)" or PVTi
components_parachors = {
    "H2": 34,  # McCain and PVTi
    "N2": 41,  # McCain and PVTi
    "H2O": 53.1,  # PVTi
    "CO": 60,  # PVTi
    "CO2": 78,  # McCain and PVTi
    "H2S": 80,  # PVTi
    # Hydrocarbon components
    "C1": 77.0,  # McCain and PVTi
    "C2": 108.0,  # McCain and PVTi
    "C3": 150.3,  # McCain and PVTi
    "i-C4": 181.5,  # McCain and PVTi
    "n-C4": 189.9,  # McCain
    "i-C5": 225.0,  # McCain and PVTi
    "n-C5": 231.5,  # McCain and PVTi
    "n-C6": 271.0,  # McCain and PVTi --> In PVTi it is named C6 with no prefix
    "n-C7": 312.5,  # McCain and PVTi --> In PVTi it is named C7 with no prefix
    "n-C8": 351.5,  # McCain and PVTi --> In PVTi it is named C8 with no prefix
    "C9": 380,  # PVTi
    "C10": 404.9,  # PVTi
    "C11": 429.3,  # PVTi
    "C12": 453.8,  # PVTi
    "C13": 478.3,  # PVTi
    "C14": 502.8,  # PVTi
    "C15": 550.6,  # PVTi
    "C16": 585.2,  # PVTi
    "C17": 619.8,  # PVTi
    "C18": 654.4,  # PVTi
    "C19": 688.9,  # PVTi
    "C20": 723.6,  # PVTi
    "Benzene": 237.47,  # PVTi
    "Toluene": 283.67,  # PVTi
}

# %% Molecular weights of some components [g/mol]
components_molecular_weights = {
    "H2": 2.0158,  # Multiflash of OLGA
    # "N2"  : 28.01352,   # PVTsim
    "N2": 28.01348,  # Multiflash of OLGA
    "H2O": 18.0152,  # Multiflash of OLGA
    "CO": 28.011,  # Multiflash of OLGA
    "CO2": 44.0098,  # Multiflash of OLGA and PVTsim
    # "CO2" : 44.0095,   # NIST
    # "H2S" : 34.08,   # PVTsim
    "H2S": 34.08088,  # Multiflash of OLGA
    # Hydrocarbon components
    "C1": 16.04288,  # PVTsim
    "C2": 30.06982,  # PVTsim
    "C3": 44.09676,  # PVTsim
    "C4": 58.1237,  # PVTsim
    "C5": 72.15064,  # PVTsim
    "C6": 86.178,  # PVTsim
    "C7": 96,  # PVTsim
    "C8": 107,  # PVTsim
    "C9": 121,  # PVTsim
    "C10": 134,  # PVTsim
    "C11": 147,  # PVTsim
    "C12": 161,  # PVTsim
    "C13": 175,  # PVTsim
    "C14": 190,  # PVTsim
    "C15": 206,  # PVTsim
    "C16": 222,  # PVTsim
    "C17": 237,  # PVTsim
    "C18": 251,  # PVTsim
    "C19": 263,  # PVTsim
    "C20": 275,  # PVTsim
    "Benzene": 78.11399841,  # Multiflash of OLGA
    "Toluene": 92.14089966,  # Multiflash of OLGA
}


class IFT_multicomponent_MCM:
    """
    Multicomponent liquid-gas interfacial tension (IFT) from Macleod-Sugden (MCS).

    Parachors follow McCain, The Properties of Petroleum Fluids (2nd edition),
    and PVTi; molecular weights are in g/mol (numerically equal to kg/kmol).
    The correlation internally uses densities in g/cm3 and yields dyne/cm.
    These empirical units are converted inside the evaluator.

    For a pure component, IFT = (P * (rhoL_molar - rhoG_molar))**4 [dyne/cm],
    with molar densities in mol/cm3. For mixtures, the fourth-power argument
    sums P_i * (rhoL*xL_i - rhoG*xG_i) / MW_i using mass fractions.
    All density and dyne/cm-to-N/m conversions remain internal.
    """

    def __init__(self, components_names: list[str]):
        """
        Select tabulated molecular weights and parachors in component order.

        :param components_names: Component names as listed in the property tables.
        :raises KeyError: If a molecular weight or parachor is unavailable.
        """
        self.components_names = components_names
        num_components = len(components_names)

        # Get component molecular weights and parachors from the property tables
        self.MW = np.zeros(num_components)
        self.parachor = np.zeros(num_components)

        for i in range(num_components):
            try:
                self.MW[i] = components_molecular_weights[components_names[i]]
            except KeyError as err:
                raise KeyError(
                    f"Molecular weight of {components_names[i]} is not in the property table!"
                ) from err

            try:
                self.parachor[i] = components_parachors[components_names[i]]
            except KeyError as err:
                raise KeyError(
                    f"Parachor of {components_names[i]} is not in the property table!"
                ) from err

    def evaluate(self, rhoG, rhoL, xG_mass, xL_mass):
        """
        :param rhoG: Gas mass density [kg/m3], scalar or batch array.
        :param rhoL: Liquid mass density [kg/m3], scalar or batch array.
        :param xG_mass: Gas component mass fractions in configured component order.
        :param xL_mass: Liquid component mass fractions in the same order.
        :return: Liquid-gas interfacial tension [N/m], scalar or batch array.
        """
        gas_density = np.asarray(rhoG, dtype=float)
        liquid_density = np.asarray(rhoL, dtype=float)
        gas_composition = np.asarray(xG_mass, dtype=float)
        liquid_composition = np.asarray(xL_mass, dtype=float)
        count = len(self.MW)
        if (
            gas_composition.ndim == 0
            or liquid_composition.ndim == 0
            or gas_composition.shape[-1] != count
            or liquid_composition.shape[-1] != count
        ):
            raise ValueError(
                'IFT mass-fraction arrays must end with the configured component count'
            )
        # rho/MW is kmol/m3; 0.001 converts it to mol/cm3 for the parachor law.
        argument = np.sum(
            self.parachor
            * (
                liquid_density[..., None] * 0.001 * liquid_composition
                - gas_density[..., None] * 0.001 * gas_composition
            )
            / self.MW,
            axis=-1,
        )
        result = argument**4 * 0.001  # dyne/cm -> N/m
        return float(result) if result.ndim == 0 else result

    def evaluate_batch(self, rhoG, rhoL, xG_mass, xL_mass) -> np.ndarray:
        """
        Evaluate a batch through the same correlation as scalar evaluation.

        :param rhoG: Gas mass densities [kg/m3], shape (n,).
        :param rhoL: Liquid mass densities [kg/m3], shape (n,).
        :param xG_mass: Gas component mass fractions, shape (n, nc).
        :param xL_mass: Liquid component mass fractions, shape (n, nc).
        :return: Interfacial tensions [N/m], shape (n,).
        """
        return np.asarray(self.evaluate(rhoG, rhoL, xG_mass, xL_mass))
