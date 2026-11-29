import os
import numpy as np

from darts.input.input_data import InputData

from case_base import input_data_base
from case_generate_5x3x4 import input_data_case_5x3x4
from case_generate_51x51x1 import input_data_case_51x51x1
from case_generate_100x100x100 import input_data_case_100x100x100
from case_40x40x10 import input_data_case_40x40x10, input_data_case_40x40x10_hcap, input_data_case_40x40x10_regions
from darts.tools.well_rates import add_well_controls_from_sch
from sch_well_controls import schedule_name
from generate_sch_rates import ensure_decks


def set_input_data(idata: InputData, case: str):
    if 'generate_5x3x4' in case:
        input_data_case_5x3x4(idata, case)
    elif 'generate_51x51x1' in case:
        input_data_case_51x51x1(idata, case)
    elif 'generate_100x100x100' in case:
        input_data_case_100x100x100(idata, case)
    elif '40x40x10_hcap' in case:
        input_data_case_40x40x10_hcap(idata, case)
    elif '40x40x10_regions' in case:
        input_data_case_40x40x10_regions(idata, case)
    elif '40x40x10' in case:
        input_data_case_40x40x10(idata, case)
    else:
        input_data_base(idata, case)

    # well controls changing in time, read from the Eclipse schedule (meshes/<grid>/<name>.DATA)
    sch_name = schedule_name(case)
    if sch_name is not None:
        data_file = os.path.join('meshes', case[:case.find('_')], sch_name + '.DATA')
        ensure_decks(os.path.dirname(data_file))  # the decks are generated, not kept in the repository
        # '_coarse' in the case name: monthly report steps instead of a step per record of the file
        coarse_timestep = 365.25 / 12 if 'coarse' in case else None
        times = add_well_controls_from_sch(idata, data_file, inj_temp=300., bhp_limit_inj=300., bhp_limit_prod=70.,
                                           coarse_timestep=coarse_timestep)
        idata.sim.time_steps = np.diff(times)  # a report step per control interval: one control is applied per step
