import os
from scipy import constants
import numpy as np

from .input_default import add_wells_idata
from .case_1 import input_data_case_1
from darts.tools.well_rates import read_doublet_rates_xlsx

def input_data_case_1_well_rates():
    idata = input_data_case_1()
    idata.geom['case_name'] = 'case_1_well_rates'

    # the wells have to be added to idata before their controls
    add_wells_idata(idata)
    control_times = read_doublet_rates_xlsx(
        idata,
        fname=os.path.join('examples', 'well_control_schedule.xlsx'),  # well control schedule: time, rate, temperature of the wells
        inj_well='I1', prod_well='P1',
        coarse_timestep=1./24,  # the file is a log with a record every 200 s: average it over 1-hour controls, days
        bhp_limit_inj=400.,  # BHP constraint for injection wells, bars
        bhp_limit_prod=50.,  # BHP constraint for production wells, bars
        # hydrostatic depth correction for BHP history, since it was measured at the depth 0 m instead of
        # the well top perforation depth; 1000. - water density, kg/m3; 1e-5 - convert Pa to bars
        bhp_correction=1000 * constants.g * (idata.geom['z_top'] - 0.) * 1e-5,
        start_date=None,  # days, if None - run from the beginning of the dataset
        end_date=None,  # days, if None - run until the end of the dataset
    )
    idata.sim.time_steps = np.diff(control_times)  # report at each well control switch

    return idata


def input_data_case_1_well_rates_plan(case_name, coarse_timestep):
    """
    case_1 with the monthly 5-year plan well_control_schedule_monthly.xlsx (see generate_well_control_schedule.py)
    :param coarse_timestep: None - one control per month; a timestep [days] - the controls averaged over it
    """
    idata = input_data_case_1()
    idata.geom['case_name'] = case_name

    add_wells_idata(idata)
    control_times = read_doublet_rates_xlsx(
        idata,
        fname=os.path.join('examples', 'well_control_schedule_monthly.xlsx'),
        inj_well='I1', prod_well='P1',
        coarse_timestep=coarse_timestep,
        bhp_limit_inj=400.,  # bars
        bhp_limit_prod=50.,  # bars
        bhp_correction=1000 * constants.g * (idata.geom['z_top'] - 0.) * 1e-5,
    )
    idata.sim.time_steps = np.diff(control_times)  # report at each well control switch

    return idata


def input_data_case_1_well_rates_monthly():
    return input_data_case_1_well_rates_plan('case_1_well_rates_monthly', coarse_timestep=None)


def input_data_case_1_well_rates_yearly():
    # the 2 days of the leap years beyond 5 * 365.25 days are not used
    return input_data_case_1_well_rates_plan('case_1_well_rates_yearly', coarse_timestep=365.25)
