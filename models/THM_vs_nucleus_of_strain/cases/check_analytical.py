from cases.base import input_data_struct_like, _set_reservoir_bounds, recompute_rock_derived

# Cases whose stress change can be compared with the uniaxial-strain formulas of the README:
# poroelastic (HM, injection into a closed reservoir) and thermoelastic (THM, injection, then the
# wells shut in (rate 0) so the pressure equilibrates while the cooled zone stays; run() switches the
# wells off at idata.other.shut_in_time).
# The names start with rect_ (thm_rect_ for THM), so the box mesh is generated on the fly


def _rect(mesh, thermal):
    # the formulas assume a laterally uniform change over the whole reservoir thickness, so the wells
    # are open to all of it and the HM injector is BHP controlled (base_HM / base_THM)
    idata = input_data_struct_like(model_folder=mesh, thermal=thermal, proxy_benchmark_wells=False)
    idata.other.rsv_xy = 3000.0  # [m] reservoir half-width: a 6 x 6 km reservoir, 5 km from the sides of the 41 and 71 meshes
    _set_reservoir_bounds(idata)
    # high perm for faster pressure stabilization in the reservoir layers
    idata.rock.permx = idata.rock.permy = idata.rock.permz = 1000.0  # [mD]
    # almost impermeable to avoid pressure diffusion into under and over burden layers
    idata.rock.perm_non_rsv = 1e-6  # [mD]
    return idata


def _set_well_grid(idata, positions):
    # injectors and producers alternating like a checkerboard on the grid positions x positions [m]: every
    # neighbour along X or Y is of the other type, so the cold water sweeps the whole pattern
    z1, z2 = idata.other.inj_well_coords[2:4]
    inj, prod = [], []
    for i, x in enumerate(positions):
        for j, y in enumerate(positions):
            (inj if (i + j) % 2 == 0 else prod).append([x, y, z1, z2])
    idata.other.inj_wells_coords, idata.other.prod_wells_coords = inj, prod
    # the first well of each kind for the XZ plots and the vertical profiles at the wells
    idata.other.inj_well_coords, idata.other.prod_well_coords = list(inj[0]), list(prod[0])


def _check_thermoelastic(mesh):
    # thermoelastic check (THM): a grid of injectors and producers cools the reservoir for 100 years; after
    # 5 years shut in the pressure change is ~0 and the cooled zone remains.
    idata = _rect(mesh, thermal=True)

    # the formula holds for a cooled layer much wider than thick: a single doublet cools a disc of ~300 m
    # radius around its injector, less than the 400 m thickness. A 6 x 6 grid of wells ~900 m apart, at cell
    # centres of the 41 and 71 meshes, covers the reservoir up to 750 m from its sides; (0, 0) lies between
    # four wells, in the middle of the cooled zone
    _set_well_grid(idata, [-2250., -1300., -450., 450., 1300., 2250.])
    # [m3/day] per well: ~2.3 times over 100 years the water whose heat equals that of the rock in an injector's
    # 2 km2 share of the pattern, so the pattern cools almost to the injection temperature
    idata.other.well_rate_m3_day = 30000.0
    idata.other.well_rate = idata.other.well_rate_m3_day * idata.fluid.density  # [kg/day]

    # conduction 100x lower outside the reservoir (default 260 kJ/m/day/K everywhere), so the cooled
    # zone does not grow into the over- and underburden and stays a layer
    idata.rock.thermal_conductivity_non_rsv = 2.6  # [kJ/m/day/K]
    # every cell a nucleus-of-strain source (|dp| >= 0 MPa, |dT| >= 0 K): the thermal term of the library takes the
    # dT of the nearest source, which is then the cell of the point itself
    idata.other.nucleus_source_thresholds = (0.0, 0.0)

    idata.other.shut_in_time = 100 * 365.25  # [days] wells switched to rate 0 at this time
    idata.other.runtime_years = 105
    return idata


def _check_poroelastic(mesh):
    # poroelastic check (HM): one injector in the reservoir centre under BHP control (initial
    # pressure + bhp_delta_p) pressurizes the closed reservoir for 10 years (base_HM); with 1000 mD inside and
    # an impermeable surrounding the pressure change is nearly uniform, and no temperature change
    # is involved, so the well is not shut in.
    idata = _rect(mesh, thermal=False)
    idata.rock.biot = 1.0
    recompute_rock_derived(idata)
    idata.other.bhp_delta_p = idata.other.delta_p = 50.0  # [bar] (5 MPa)
    return idata


def thm_rect_17x17x15_check_analytical():
    return _check_thermoelastic('rect_17x17x15')


def rect_17x17x15_check_analytical():
    return _check_poroelastic('rect_17x17x15')


def thm_rect_41x41x66_check_analytical():
    return _check_thermoelastic('rect_41x41x66')


def rect_41x41x66_check_analytical():
    return _check_poroelastic('rect_41x41x66')


def thm_rect_71x71x66_check_analytical():
    return _check_thermoelastic('rect_71x71x66')


def rect_71x71x66_check_analytical():
    return _check_poroelastic('rect_71x71x66')
