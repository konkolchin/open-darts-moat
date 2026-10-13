import os
from .input_default import input_data_default

def input_data_case_1():
    idata = input_data_default()

    idata.geom['case_name'] = 'case_1'

    # geometry
    idata.geom['frac_file'] = os.path.join('examples', 'frac_1.txt')

    # do not use cleaned mesh
    idata.geom['mesh_prefix'] = 'raw_lc'

    # cell sizes
    idata.geom['char_len'] = 50  # near fractures (characteristic length for cleaning and mesh generation) [m]
    idata.geom['char_len_boundary'] = 150  # grid size near grid boundaries [m]
    idata.geom['char_len_well'] = 50  # grid size near wells [m]

    # uniform initial pressure and temperature
    idata.initial.type ='uniform'
    idata.initial.initial_pressure = 350.  # bar
    idata.initial.initial_temperature = 348.15  # K

    # well locations
    idata.geom['well_coords'] = dict()
    # one perforation at the top layer
    idata.geom['well_coords']['I1'] = [100., 200., 2000., 2000.]  # X, Y, Z1, Z2
    idata.geom['well_coords']['P1'] = [800., 800., 2000., 2000.]  # X, Y, Z1, Z2
    # multiple perforations - through all depth of the reservoir
    #idata.geom['well_coords']['I1'] = [100., 200., 2000., 2020.]  # X, Y, Z1, Z2
    #idata.geom['well_coords']['P1'] = [800., 800., 2000., 2020.]  # X, Y, Z1, Z2

    # well in the matrix cells or in the fractures
    idata.geom['well_loc_type'] = 'wells_in_nearest_cell'

    # extrusion - number of layers by Z axis
    idata.geom['rsv_layers'] = 3

    idata.geom['z_top'] = 2000.  # [m]
    idata.geom['height_res'] = 20.  # [m]

    idata.geom['frac_aper'] = 1e-3  # (initial) fracture aperture [m]

    wctrl = idata.well_data.controls
    wctrl.inj_rate = 100.  # kg/day, mass rate control (BHP constraint: inj_bhp_constraint)
    wctrl.prod_rate = 100.  # kg/day, mass rate control (BHP constraint: prod_bhp_constraint)
    wctrl.delta_temp = 40  # inj_temp = initial_temp - delta_temp
    wctrl.delta_p_inj  = 30  # inj_bhp = initial_pressure + delta_p_inj
    wctrl.delta_p_prod = 30  # inj_prod = initial_pressure - delta_p_prod

    #idata.geom['box_data'] = np.array([[0, 0], [0, 1000], [1000, 0], [1000, 1000]])

    return idata


def input_data_case_1_high_rate():
    """case_1 with a producer rate target the low-pressure, tight reservoir cannot sustain (mass rate, kg/day).

    The producer depletes the 5 bar reservoir within a fraction of a day. The BHP constraint is attached only after
    the first run() call, so until then the pressure falls to the range where the water flash is not defined and
    the run stops with "IAPWS95.V() VAPOUR BRENT not converged".
    """
    idata = input_data_case_1()

    # same mesh as case_1, separate output folder
    idata.geom['output_name'] = 'case_1_high_rate'

    # low-pressure, tight reservoir
    idata.initial.initial_pressure = 5.  # bar
    idata.initial.initial_temperature = 330.  # K
    idata.rock.permx = 0.1  # mD
    idata.rock.permy = 0.1
    idata.rock.permz = 0.01

    wctrl = idata.well_data.controls
    wctrl.prod_rate = 1e3  # kg/day
    wctrl.inj_rate = None  # injector stays on BHP control
    wctrl.delta_p_prod = 0.5  # bar
    wctrl.prod_bhp_constraint = 2.4  # bar

    return idata


def input_data_case_1_high_rate_p_min():
    """case_1_high_rate with the OBL pressure origin and the lower bound of the Newton pressure update at 0 bar."""
    idata = input_data_case_1_high_rate()

    idata.geom['output_name'] = 'case_1_high_rate_p_min'
    idata.obl.p_origin = 0.  # bar
    idata.obl.p_min = 0.  # bar

    return idata
