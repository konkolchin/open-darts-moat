# %% Thermal properties of some materials for lateral heat transfer calculations
# Source: OLGA
"""
If the exact values of the properties of the following materials are not available, this file can be used.
This file contains the typical physical properties of some materials to define the heat transfer properties in thermal
computations. These values are typical values suggested by Schlumberger, and they may differ considerably from case to
case and product to product.

c: Specific heat capacity of the material in J/kg-C
K: Thermal conductivity of the material in W/m-C
rho: Material density in kg/m3
"""

mats_thermal_props = {
    "Bitumen Enamel": {"c": 1300, "K": 0.7, "rho": 1325},
    "Carbon Steel": {"c": 470, "K": 45, "rho": 7850},
    "Concrete Coating HD": {"c": 880, "K": 2.7, "rho": 3000},
    "Concrete Coating LD": {"c": 880, "K": 1.8, "rho": 2250},
    "FBE Coating": {
        "c": 1410,
        "K": 0.3,
        "rho": 1300,
    },  # FBE stands for Fusion Bond Epoxy
    "HYDRATE": {"c": 4000, "K": 0.5, "rho": 1000},
    "Poly Ethylene-foam": {"c": 2300, "K": 0.04, "rho": 32},
    "Poly Propylene": {"c": 2200, "K": 0.4, "rho": 960},
    "Poly Propylene-foam": {"c": 2000, "K": 0.17, "rho": 750},
    "Rock": {"c": 2500, "K": 3, "rho": 2100},
    "Stainless Steel": {"c": 450, "K": 20, "rho": 7850},
    "Subsea sandy soil": {"c": 1250, "K": 2.6, "rho": 1750},
    "Subsea silt and clay": {"c": 2000, "K": 1.3, "rho": 1350},
    "Syntactic Foam": {"c": 2000, "K": 0.1, "rho": 450},
}
