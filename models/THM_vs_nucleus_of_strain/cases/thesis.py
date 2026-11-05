from darts.engines import well_control_iface

from cases.base import input_data_struct_like

# Benchmarks of the thesis chapter on the geomechanical proxy (proxy.tex):
# - isothermal, "Isothermal simulation with a single injection well": differs from the plain
#   rect_NXxNYxNZ HM case in the well and the duration. The injector is rate controlled and
#   perforated in a single cell, so the pressure change is set by the injected mass rather than
#   capped by a BHP offset, and it peaks at the perforation.
# - thermal, "Thermal simulation with a geothermal doublet": the thm_rect_NXxNYxNZ doublet (wells at
#   X = -+500 m, 2000 t/day, injection 40 K below the reservoir temperature) with the wells
#   perforated like the isothermal injector, for 30 years.
# The names start with [thm_]rect_, so the box mesh is generated on the fly.


def _perforate_mid_reservoir(well_coords, idata):
    # Z1 = Z2 makes model.set_wells perforate only the cell nearest this depth
    perf_depth = 0.5 * (idata.other.rsv_top + idata.other.rsv_bottom)  # [m] middle of the reservoir
    well_coords[2:4] = [perf_depth, perf_depth]


def _thesis_isothermal(mesh):
    idata = input_data_struct_like(model_folder=mesh, thermal=False)

    idata.other.wctrl_type = well_control_iface.MASS_RATE
    idata.other.delta_p = None
    idata.other.well_rate = 2000.0 * idata.fluid.density  # [kg/day] 2000 m3/day of water, 2000 tonnes per day

    _perforate_mid_reservoir(idata.other.inj_well_coords, idata)

    idata.other.runtime_years = 1
    return idata


def _thesis_thermal(mesh):
    # base_THM already runs the doublet under mass rate control at well_rate_m3_day = 2000 m3/day
    idata = input_data_struct_like(model_folder=mesh, thermal=True)

    _perforate_mid_reservoir(idata.other.inj_well_coords, idata)
    _perforate_mid_reservoir(idata.other.prod_well_coords, idata)

    idata.other.runtime_years = 30
    return idata


def rect_41x41x66_thesis():
    return _thesis_isothermal('rect_41x41x66')


def rect_83x83x90_thesis():
    return _thesis_isothermal('rect_83x83x90')


def thm_rect_97x97x90_thesis():
    return _thesis_thermal('rect_97x97x90')


def thm_rect_41x41x66_thesis():
    # the thermal benchmark on the coarse mesh: ~1/8 of the cells of 97x97x90, for quick checks
    return _thesis_thermal('rect_41x41x66')
