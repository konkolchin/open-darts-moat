"""Gringarten estimate of the thermal breakthrough time of a geothermal doublet.

The doublet perforates the whole reservoir thickness; the cold front moves as a plug,
slowed by the heat stored in the rock:
    t_b = pi * L^2 * H / (3 Q) * (phi + (1 - phi) * C_rock / C_water)
with L the well spacing, H the reservoir thickness, Q the rate and C the volumetric heat
capacities. The same plug-flow balance gives the cold-front radius around the injector
after injecting for a time t: r = sqrt(Q t / (pi H ratio)).

usage (from the model folder):  python gringarten_estimate.py [case ...]
Without cases it compares the thm_rect_97x97x90 defaults and the June thesis case.
"""
import sys

import numpy as np
import pandas as pd


def gringarten_estimate(well_spacing_m, reservoir_thickness_m, flow_rate_m3_day, porosity,
                        rock_heat_capacity_kj_m3_k, water_density_kg_m3, water_mw_kg_kmol,
                        water_heat_capacity_kj_kmol_k, time_years=30.0, name='Gringarten estimate'):
    # Mw has the same numerical value in g/mol and kg/kmol. Multiplying the
    # molar heat capacity by density/Mw gives water heat capacity in kJ/m3/K.
    water_heat_capacity_kj_m3_k = water_density_kg_m3 / water_mw_kg_kmol * water_heat_capacity_kj_kmol_k
    aquifer_to_water_heat_capacity_ratio = (
        porosity + (1.0 - porosity) * rock_heat_capacity_kj_m3_k / water_heat_capacity_kj_m3_k
    )
    thermal_breakthrough_days = (
        np.pi * well_spacing_m**2 * reservoir_thickness_m / (3.0 * flow_rate_m3_day)
        * aquifer_to_water_heat_capacity_ratio
    )
    front_radius_m = np.sqrt(flow_rate_m3_day * time_years * 365.25
                             / (np.pi * reservoir_thickness_m * aquifer_to_water_heat_capacity_ratio))
    return pd.Series(
        {
            'well spacing [m]': well_spacing_m,
            'reservoir thickness [m]': reservoir_thickness_m,
            'well rate [m3/day]': flow_rate_m3_day,
            'reservoir porosity [-]': porosity,
            'rock heat capacity [kJ/m3/K]': rock_heat_capacity_kj_m3_k,
            'water heat capacity [kJ/m3/K]': water_heat_capacity_kj_m3_k,
            'aquifer/water heat capacity ratio [-]': aquifer_to_water_heat_capacity_ratio,
            'thermal breakthrough [days]': thermal_breakthrough_days,
            'thermal breakthrough [years]': thermal_breakthrough_days / 365.25,
            f'cold-front radius at {time_years:g} yr [m]': front_radius_m,
        },
        name=name,
    )


def estimate_for_case(case, time_years=30.0):
    """The estimate with the inputs of a registered case, as model.py and reservoir.py use them."""
    import set_case

    idata = set_case.set_input_data(case)
    other = idata.other
    # june_fluid_props gives the water the rock heat capacity per kmol (model.set_physics)
    water_hcap = idata.rock.heat_capacity if getattr(other, 'june_fluid_props', False) \
        else idata.fluid.heat_capacity
    # june_zero_rock_heat_capacity keeps the rock heat capacity at 0 (reservoir.py)
    rock_hcap = 0.0 if getattr(other, 'june_zero_rock_heat_capacity', False) \
        else float(np.atleast_1d(idata.rock.heat_capacity)[0])
    return gringarten_estimate(
        well_spacing_m=abs(other.inj_well_coords[0] - other.prod_well_coords[0]),
        reservoir_thickness_m=other.rsv_bottom - other.rsv_top,
        flow_rate_m3_day=float(other.well_rate_m3_day),
        porosity=float(np.atleast_1d(idata.rock.porosity)[0]),
        rock_heat_capacity_kj_m3_k=rock_hcap,
        water_density_kg_m3=idata.fluid.density,
        water_mw_kg_kmol=idata.fluid.Mw,
        water_heat_capacity_kj_kmol_k=water_hcap,
        time_years=time_years,
        name=case,
    )


if __name__ == '__main__':
    sys.path.insert(0, '.')
    cases = sys.argv[1:] or ['thm_rect_97x97x90', 'thm_rect_97x97x90_june']
    with pd.option_context('display.float_format', '{:.4g}'.format, 'display.width', 200):
        print(pd.concat([estimate_for_case(c) for c in cases], axis=1))
