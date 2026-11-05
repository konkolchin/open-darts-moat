from darts.engines import well_control_iface

from cases.base import input_data_struct_like

# Isothermal single-injector benchmark of the thesis chapter on the geomechanical proxy
# (proxy.tex, "Isothermal simulation with a single injection well"). It differs from the plain
# rect_NXxNYxNZ HM case only in the well and the duration: the injector is rate controlled and
# perforated in a single cell, so the pressure change is set by the injected mass rather than
# capped by a BHP offset, and it peaks at the perforation.
# The names start with rect_, so the box mesh is generated on the fly.


def _thesis_isothermal(mesh):
    idata = input_data_struct_like(model_folder=mesh, thermal=False)

    idata.other.wctrl_type = well_control_iface.MASS_RATE
    idata.other.delta_p = None
    idata.other.well_rate = 2000.0 * idata.fluid.density  # [kg/day] 2000 m3/day of water, 2000 tonnes per day

    # Z1 = Z2 makes model.set_wells perforate only the cell nearest this depth
    perf_depth = 0.5 * (idata.other.rsv_top + idata.other.rsv_bottom)  # [m] middle of the reservoir
    idata.other.inj_well_coords[2:4] = [perf_depth, perf_depth]

    idata.other.runtime_years = 1
    return idata


def rect_41x41x66_thesis():
    return _thesis_isothermal('rect_41x41x66')


def rect_83x83x90_thesis():
    return _thesis_isothermal('rect_83x83x90')
