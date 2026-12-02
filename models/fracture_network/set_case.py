
from examples.case_1 import input_data_case_1
from examples.case_1_burden import input_data_case_1_burden_O1, input_data_case_1_burden_O2
from examples.case_1_burden import input_data_case_1_burden_U1, input_data_case_1_burden_U2
from examples.case_1_burden import input_data_case_1_burden_O1_U1, input_data_case_1_burden_O2_U2
from examples.case_1_well_rates import input_data_case_1_well_rates
from examples.case_1_well_rates import input_data_case_1_well_rates_monthly, input_data_case_1_well_rates_yearly
from examples.case_2 import input_data_case_2
from examples.case_3 import input_data_case_3
from examples.case_4 import input_data_case_4
from examples.case_4 import input_data_case_4_no_conduction
from examples.case_4 import input_data_case_4_small_capacity
from examples.case_5 import input_data_case_5
from examples.whitby import input_data_case_whitby
from examples.case_debug import input_data_case_debug
from examples.case_simple_3d import input_data_case_3D_strike0_dip90, input_data_case_3D_strike0_dip45, input_data_case_3D_strike0_dip0, input_data_case_3D_no_fractures
from examples.input_default import add_wells_idata

def set_input_data(case: str):
    if case == 'case_1':
        input_data = input_data_case_1()
    elif case == 'case_1_burden_O1':
        input_data = input_data_case_1_burden_O1()
    elif case == 'case_1_burden_O2':
        input_data = input_data_case_1_burden_O2()
    elif case == 'case_1_burden_U1':
        input_data = input_data_case_1_burden_U1()
    elif case == 'case_1_burden_U2':
        input_data = input_data_case_1_burden_U2()
    elif case == 'case_1_burden_O1_U1':
        input_data = input_data_case_1_burden_O1_U1()
    elif case == 'case_1_burden_O2_U2':
        input_data = input_data_case_1_burden_O2_U2()
    elif case == 'case_1_well_rates':
        input_data = input_data_case_1_well_rates()
    elif case == 'case_1_well_rates_monthly':
        input_data = input_data_case_1_well_rates_monthly()
    elif case == 'case_1_well_rates_yearly':
        input_data = input_data_case_1_well_rates_yearly()
    elif case == 'case_2':
        input_data = input_data_case_2()
    elif case == 'case_3':
        input_data = input_data_case_3()
    elif case == 'case_4':
        input_data = input_data_case_4()
    elif case == 'case_4_no_conduction':
        input_data = input_data_case_4_no_conduction()
    elif case == 'case_4_small_capacity':
        input_data = input_data_case_4_small_capacity()
    elif case == 'case_5':
        input_data = input_data_case_5()
    elif case == 'whitby':
        input_data = input_data_case_whitby()
    elif case == 'case_debug':
        input_data = input_data_case_debug()
    elif case == 'case_3D_nofrac':
        input_data = input_data_case_3D_no_fractures()
    elif case == 'case_3D_strike0_dip90':
        input_data = input_data_case_3D_strike0_dip90()
    elif case == 'case_3D_strike0_dip45':
        input_data = input_data_case_3D_strike0_dip45()
    elif case == 'case_3D_strike0_dip0':
        input_data = input_data_case_3D_strike0_dip0()
    else:
        assert False, f'Wrong case {case}'

    # add the wells; the wells without controls defined by the case get the default ones in Model.reset()
    add_wells_idata(input_data)

    return input_data
