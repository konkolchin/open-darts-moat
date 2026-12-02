import numpy as np
from cases.base import (
    base_HM,
    base_THM,
    set_zero_rate,
    set_depth_shift,
    recompute_rock_derived,
    set_single_y_layer,
    _set_reservoir_bounds,
    _set_wells,
    _set_mesh_tags,
)
from darts.reservoirs.unstruct_reservoir_mech import (
    get_rock_compressibility,
)


def homog():
    # Homogeneous geomechanical properties (E, nu, Biot, thermal expansion) only: porosity,
    # permeability and the thermal properties differ between the reservoir and the over- and
    # underburden (per mesh tag, below). heter adds heterogeneous geomechanical properties.
    return _homog(base_THM())


def _homog(idata):
    # the homog geometry, wells and rock on top of a base: base_THM (homog) or base_HM

    # override permeability (default is 10 mD)
    #idata.rock.permx = idata.rock.permy = idata.rock.permz = 1000.0  # [mD]

    # reservoir geometry (overrides defaults: rsv_top=2000, rsv_bottom=2400, rsv_xy=1000)
    idata.other.rsv_top = 2550.0    # [m]
    idata.other.rsv_bottom = 2600.0  # [m]
    idata.other.rsv_xy = 10000. # [m]

    # well placement (overrides defaults: doublet_shift=500, cell_shift=0)
    idata.other.doublet_shift = 500.0  # [m]

    # doublet rate (default 2000 m3/day); the injector and the producer share it (balanced doublet)
    idata.other.well_rate_m3_day = 8000.0  # [m3/day]
    #idata.other.cell_shift = 500.0     # [m]

    # mesh: Gmsh physical tags: rsv, overburden, underburden
    idata.other.matrix_tags = (99991, 99992, 99993)

    #idata.other.fault = (9991)


    # the fault dip comes from base.py (80 degrees); the variants below override it

    # domain size [m] and extrusion layer length [m] along y, passed to
    # gen_fault_msh_no_damage_zone by main.generate_unstructured_mesh
    idata.other.domain_w = 10000.0  # x extent; the fault crosses mid-depth at x = domain_w / 2
    idata.other.domain_h = 10000.0  # y extent (extrusion length)
    idata.other.layer_dy = 500.0    # extrusion layer length along y
    idata.other.reservoir_thickness = 300.0  # [m] same on both sides of the fault
    idata.other.fault_offset = 200.0         # [m] vertical juxtaposition/throw; 0 = no offset

    # recompute derived values that depend on the overridden parameters above
    _set_reservoir_bounds(idata)
    _set_wells(idata)
    _set_mesh_tags(idata)

    # both wells on the west side of the fault (the fault crosses z = 2500 m at x = domain_w / 2), at the
    # same x and 1 km apart along y: producer well_dy south and injector well_dy north of the domain middle.
    # The fault offsets the reservoir layer (tag 99991): it spans z ~ 2450..2750 m west of the fault and
    # z ~ 2250..2550 m east of it. Both wells request the depth range 2000..3000 m; since perforations are
    # restricted to the reservoir tag, each well is perforated over the whole west reservoir layer.
    x_fault, y_mid = idata.other.domain_w / 2., idata.other.domain_h / 2.
    well_offset = 500.  # [m] horizontal distance of the wells from the fault at mid-depth
    well_dy = 500.      # [m] y distance of each well from the domain middle
    idata.other.inj_well_coords = [x_fault - well_offset, y_mid + well_dy, 2000., 3000.]  # [X, Y, Z1, Z2]
    idata.other.prod_well_coords = [x_fault - well_offset, y_mid - well_dy, 2000., 3000.]  # [X, Y, Z1, Z2]
    idata.other.well_perforation_tags = (99991,)  # perforate the reservoir tag only

    idata.other.points_xy = []  # no black reference line
    idata.other.use_mesh_bounds_in_plot = True  # plot axes span the whole mesh
    # 2D slices through the well column at the injector depth: the YZ slice shows both wells, the XZ slice
    # the fault between them. y_mid lies on a boundary of the layer_dy-long mesh layers.
    idata.other.plot_slice_origin = [x_fault - well_offset, y_mid - idata.other.layer_dy / 2., 2575.]

    idata.other.set_props_by_tags = True  # rock props below are per matrix tag, in matrix_tags order

    rsv_poro = 0.2
    rsv_perm = 1000.0   # [mD]

    non_rsv_poro = 0.001
    non_rsv_perm = 0.001  # [mD]

    idata.rock.porosity = np.array([rsv_poro, non_rsv_poro, non_rsv_poro])

    perm = np.array([rsv_perm, non_rsv_perm,  non_rsv_perm])  # isotropic perm per tag
    idata.rock.permx = idata.rock.permy = perm
    idata.rock.permz = perm * 0.1  # vertical perm is 10x lower

    hcap_sand  = 2450.0  # [kJ/m3/K]
    hcap_shale = 2300.0  # [kJ/m3/K]
    idata.rock.heat_capacity = np.array([hcap_sand, hcap_shale, hcap_shale])

    rcond_sand  = 3.0 * 86.4  # [kJ/m/day/K]
    rcond_shale = 2.2 * 86.4  # [kJ/m/day/K]
    idata.rock.thermal_conductivity = np.array([rcond_sand, rcond_shale, rcond_shale])

    idata.rock.E = 20.0 * 1e4   # [bars]
    # the Poisson ratio comes from base.py (0.25), and with it K0 = nu/(1-nu) = 1/3

    # E and the per-tag porosity above replace the base values the derived quantities
    # (kd, compressibility, stiffness, th_expn) were computed from
    recompute_rock_derived(idata)

    idata.other.check_equil = True  # K0 check of the stress state after the equilibration step
    # column for the K0 equil-vs-analytic check: 10% in from the west boundary, clear
    # of the fault trace (at x = domain_w / 2) and the wells (at x_fault - well_offset)
    idata.other.equil_column_xy = (0.1 * idata.other.domain_w, 0.5 * idata.other.domain_h)

    # the fault offsets the reservoir layer, so a flat rsv_top/rsv_bottom line is wrong here
    idata.other.plot_rsv_lines = False

    return idata


def homog_equilibrium():
    # homog itself, the initial stress of the equilibration step under gravity, under the name the
    # initial-stress comparison uses next to homog_k0, heter_equilibrium and heter_k0
    return homog()


def homog_k0():
    # homog with the mechanics started from the prescribed K0 stress, without gravity in the
    # momentum balance (main.set_k0_initial_force), instead of the equilibration under gravity
    idata = homog()
    idata.other.initial_stress = 'k0'
    # the equilibrium check compares the engine stress with the K0 solution, and here the engine
    # stress is the change from the prescribed state (tot_stress_geo is the full one)
    idata.other.check_equil = False
    return idata


def homog_wells_west_x():
    # homog with both wells west of the fault on one line along x at the middle of the domain in y:
    # producer farthest west, then the injector well_offset from the fault, then the fault (where homog has it).
    # Both are perforated over the west reservoir block (z ~ 2450..2750 m).
    return _set_wells_west_x(homog())


def _set_wells_west_x(idata):
    # the homog_wells_west_x well layout on any homog-geometry case; returns idata
    x_fault, y_mid = idata.other.domain_w / 2., idata.other.domain_h / 2.
    well_offset = 500.    # [m] horizontal distance of the injector from the fault at mid-depth
    well_spacing = 1000.  # [m] producer - injector distance along x
    idata.other.inj_well_coords = [x_fault - well_offset, y_mid, 2000., 3000.]  # [X, Y, Z1, Z2]
    idata.other.prod_well_coords = [x_fault - well_offset - well_spacing, y_mid, 2000., 3000.]  # [X, Y, Z1, Z2]
    # y_mid lies on a boundary of the layer_dy-long mesh layers; the XZ slice through the middle of the
    # layer the wells perforate shows both wells and the fault
    idata.other.plot_slice_origin = [x_fault - well_offset, y_mid - idata.other.layer_dy / 2., 2575.]
    return idata


def homog_wells_west_x_2D():
    # homog_wells_west_x on a single y layer (quasi plane strain); the wells stay at their x
    return set_single_y_layer(homog_wells_west_x())


def homog_k0_2D():
    # homog_k0 on a single y layer; the wells go on one line along x (homog_wells_west_x),
    # since the homog doublet, 1 km apart along y, would collapse into one column
    return set_single_y_layer(_set_wells_west_x(homog_k0()))


def refine_mesh(idata, mesh_lc):
    # the same geometry on a finer mesh: mesh_lc is the far-field size of gen_fault_msh_no_damage_zone
    # (400 m by default), and the reservoir boundaries (0.5 lc) and the fault trace and wells (0.1 lc)
    # refine with it. The y layers (layer_dy) stay as they are. Returns idata so it can wrap a case builder.
    idata.other.mesh_lc = mesh_lc  # [m]
    return idata


def homog_k0_2D_lc200():
    # homog_k0_2D on a mesh twice as fine in the cross-section
    return refine_mesh(homog_k0_2D(), 200.)


def homog_k0_2D_lc100():
    # homog_k0_2D on a mesh four times as fine in the cross-section
    return refine_mesh(homog_k0_2D(), 100.)


def set_reservoir_perm(idata, perm):
    # reservoir (tag 99991) permeability in mD, the vertical one 10x lower as in _homog; returns idata
    for name, scale in (('permx', 1.), ('permy', 1.), ('permz', 0.1)):
        k = np.array(getattr(idata.rock, name), dtype=float)
        k[0] = perm * scale
        setattr(idata.rock, name, k)
    return idata


def homog_k0_2D_k10():
    # homog_k0_2D with a 10 mD reservoir: the sand is poorly connected and the pressure near the wells
    # changes by tens of bar, so the 2D fault crosses the criterion
    return set_reservoir_perm(homog_k0_2D(), 10.)


def homog_k0_2D_k10_lc200():
    return refine_mesh(homog_k0_2D_k10(), 200.)


def homog_k0_2D_k10_lc100():
    return refine_mesh(homog_k0_2D_k10(), 100.)


def refine_mesh_along_strike(idata, y0=4000., y1=6000., dy=250.):
    # shorter y layers (dy instead of layer_dy) between y0 and y1, where the wells and the cold patch on
    # the fault are: the fault faces there are dy long along strike. Returns idata.
    idata.other.mesh_y_fine = (y0, y1, dy)  # [m]
    # about 400 k cells and a 31 GB estimate on the 200 m section: over the default 80% of what a 64 GB
    # machine has available, while the estimate is within half a GB of the measured peak
    idata.other.max_memory_fraction = 0.9
    return idata


def _well_coords(idata):
    o = idata.other
    return [c for c in (getattr(o, 'inj_well_coords', None), getattr(o, 'prod_well_coords', None)) if c is not None]


def refine_fault_and_wells(idata, size=10., dist_min=20., dist_max=300.):
    # cells of `size` within dist_min of the fault trace and of the well columns (over the west reservoir block,
    # where the wells perforate), growing back to mesh_lc at dist_max (gen_fault_msh_no_damage_zone: fine_zones).
    # The section is extruded, so the fine band runs along the whole strike. Returns idata.
    o = idata.other
    thickness, offset = getattr(o, 'reservoir_thickness', 300.), getattr(o, 'fault_offset', 200.)
    mid = 2500. + getattr(o, 'depth_shift', 0.)
    z1, z2 = mid - (thickness - offset) / 2., mid + (thickness + offset) / 2.  # west block top and base
    o.mesh_fine_zones = dict(size=size, dist_min=dist_min, dist_max=dist_max,
                             wells_x=sorted({float(c[0]) for c in _well_coords(idata)}), wells_z=(z1, z2))
    return idata


def graded_y_layers(domain_h, wells_y, dy_core, dy_max=1000., ratio=1.3, margin=500.):
    # extrusion layers along y: a core of dy_core from about `margin` before the first well to `margin` after the
    # last, placed so that every well is at a layer centre (the well spacing must be a multiple of dy_core), then
    # layers growing by `ratio` up to dy_max towards y = 0 and y = domain_h, scaled to fill each side exactly
    wells_y = sorted(float(y) for y in wells_y)
    if any(abs((y - wells_y[0]) / dy_core - round((y - wells_y[0]) / dy_core)) > 1e-6 for y in wells_y):
        raise ValueError(f'the well spacing along y ({wells_y}) must be a multiple of dy_core = {dy_core:g} m')
    extra = dy_core * (np.ceil(margin / dy_core) + 0.5)
    y0, y1 = wells_y[0] - extra, wells_y[-1] + extra

    def side(length):
        sizes, total, h = [], 0., dy_core
        while True:
            h = min(h * ratio, dy_max)
            if total + h > length:
                if length - total > 0.5 * h or not sizes:
                    sizes.append(h)
                break
            sizes.append(h)
            total += h
        s = np.array(sizes)
        return s * length / s.sum()

    core = np.full(int(round((y1 - y0) / dy_core)), dy_core)
    return [float(v) for v in np.concatenate([side(y0)[::-1], core, side(domain_h - y1)])]


def grade_mesh_along_strike(idata, dy_core=50., dy_max=1000., ratio=1.3):
    # graded extrusion layers along y (graded_y_layers): dy_core around the wells, each well at a layer centre,
    # coarsening towards the y boundaries (gen_fault_msh_no_damage_zone: y_layers). Returns idata.
    o = idata.other
    o.mesh_y_layers = graded_y_layers(o.domain_h, [c[1] for c in _well_coords(idata)], dy_core, dy_max, ratio)
    o.max_memory_fraction = 0.9  # about 480 k cells with fine_zones on the 400 m section, as the refined mesh
    return idata


def homog_k0_fine():
    # homog_k0 with 10 m cells at the fault and the well column and 50 m y layers around the wells (notes/mesh.md)
    return grade_mesh_along_strike(refine_fault_and_wells(homog_k0()))


def homog_k0_2D_fine():
    # homog_k0_2D with 10 m cells at the fault and the well columns: the cross-section of homog_k0_fine
    return refine_fault_and_wells(homog_k0_2D())


def homog_k0_lc200_y250():
    # homog_k0 on a mesh twice as fine in the cross-section, with 250 m y layers over y 4 to 6 km
    return refine_mesh_along_strike(refine_mesh(homog_k0(), 200.))


def _swap_wells(idata):
    # the injector takes the producer's place and the other way round; returns idata
    o = idata.other
    o.inj_well_coords, o.prod_well_coords = o.prod_well_coords, o.inj_well_coords
    return idata


def homog_k0_2D_swap():
    # homog_k0_2D with the wells swapped: the producer 500 m from the fault, the injector 1 km
    # further west
    return _swap_wells(homog_k0_2D())


def homog_zero_rate():
    # homog with the wells shut in (rate 0): checks the initial state, nothing should change
    return set_zero_rate(homog())


def homog_deeper1km():
    # homog with the reservoir, the fault and the wells 1 km deeper; the domain grows downwards
    # (gen_fault_msh_no_damage_zone) so the free surface stays at z = 0
    return set_depth_shift(homog(), 1000.0)


def homog_coupled():
    # homog with the two-way coupling on: the mechanics feeds back into the
    # flow through the porosity update, instead of only being driven by it
    idata = homog()
    idata.other.decouple_geomech = False
    return idata


def homog_dip80():
    idata = homog()
    idata.other.fault_dip = 80.0
    return idata

def homog_offset0():
    idata = homog()
    idata.other.fault_offset = 0.0
    return idata

def homog_offset0_2D():
    # homog_offset0 on a single y layer, at the usual lc. ~4.4 k cells
    # against 88 k, so it runs in minutes - the coarse reference for the lc50 case below.
    return set_single_y_layer(homog_offset0())


def homog_offset0_2D_lc50():
    # as _2D but with the cross-section refined, lc 400 -> 50 m. Cells cost ~lc^-2, so
    # this is 5 M on the full 10 km domain (more memory than a workstation has) and ~250 k
    # on the single layer, which is what makes the refinement affordable.
    idata = homog_offset0_2D()
    idata.other.mesh_lc = 50.0
    return idata


def homog_offset0_dip80():
    idata = homog_offset0()
    idata.other.fault_dip = 80.
    return idata

def homog_offset0_dip80_biot07():
    idata = homog_offset0_dip80()
    idata.rock.biot = 0.7
    recompute_rock_derived(idata)
    return idata

def homog_vertical_hex():
    # homog with a vertical fault on a hexahedral mesh (gen_fault_msh_vertical_hex, see
    # main.generate_unstructured_mesh); the reservoir, the offset and the wells are those of homog
    idata = homog()
    idata.other.mesh_generator = 'vertical_hex'
    idata.other.fault_dip = 90.0
    return idata

def homog_vertical_hex_check_analytical():
    # isothermal homog_vertical_hex for the poroelastic uniaxial-strain formula: two producers, 500 m
    # east (PRD1, the homog producer) and 500 m west (PRD2) of the fault, one in each offset reservoir
    # block, under BHP control (initial pressure - delta_p) for 10 years (base_HM). The reservoir covers the whole domain, which with the roller sides is a
    # laterally infinite layer; with 1000 mD in it and an impermeable surrounding its pressure change
    # becomes nearly uniform on both sides of the fault (they connect where the offset layers overlap).
    idata = _check_analytical(_homog(base_HM()))
    idata.other.mesh_generator = 'vertical_hex'
    idata.other.fault_dip = 90.0
    return idata

def _check_analytical(idata):
    # the wells and the rock of the check_analytical cases on top of _homog(base_HM()): two producers
    # mirrored across the fault under BHP control, 1000 mD in the reservoir, impermeable around it
    idata.other.wells_type = 'prod'
    x_fault = idata.other.domain_w / 2.
    east, west = list(idata.other.prod_well_coords), list(idata.other.prod_well_coords)
    west[0] = 2 * x_fault - east[0]  # mirrored across the fault
    idata.other.prod_wells_coords = [east, west]
    # [bar] the BHP target is taken from the pressure of the shallowest perforation, ~225 bar here
    # (2270 m), so a drawdown above that would ask for a negative BHP
    idata.other.bhp_delta_p = idata.other.delta_p = 200.0
    perm = np.array([1000.0, 1e-6, 1e-6])  # [mD] reservoir, overburden, underburden; isotropic
    idata.rock.permx = idata.rock.permy = idata.rock.permz = perm
    idata.rock.perm_non_rsv = 1e-6  # [mD]
    return idata

def homog_vertical_hex_check_analytical_2D():
    # homog_vertical_hex_check_analytical on a single y layer (layer_dy, roller y faces: plane
    # strain), the wells at the middle of the layer. A single layer is cheap, so the section is refined:
    # 5x finer x cells at the fault (gen_fault_msh_vertical_hex: x_refine) and 5x finer z cells everywhere
    idata = set_single_y_layer(homog_vertical_hex_check_analytical())
    idata.other.mesh_x_refine = 5.0
    idata.other.mesh_z_refine = 5.0
    idata.other.bhp_delta_p = idata.other.delta_p = 200.0
    idata.rock.nu = 0.15
    # the stiffness, compressibility and K0 the elastic constants give
    recompute_rock_derived(idata)
    return idata

def homog_vertical_hex_check_analytical_limited_2D():
    # homog_vertical_hex_check_analytical_2D with a laterally limited reservoir: the reservoir layer is
    # reservoir (1000 mD) only for 4000 < x < 6000 m, around the fault at 5000 m, and seal outside
    # (gen_fault_msh_vertical_hex: rsv_x_range); the producers at x = 4500 / 5500 m stay inside
    idata = homog_vertical_hex_check_analytical_2D()
    idata.other.rsv_x_range = (4000., 6000.)  # [m]
    idata.other.rsv_x1, idata.other.rsv_x2 = idata.other.rsv_x_range  # the reservoir sides drawn in the plots
    return idata

def homog_vertical_hex_check_analytical_limited():
    # 3D counterpart of homog_vertical_hex_check_analytical_limited_2D: the whole homog domain (10 x 10 km),
    # the reservoir (1000 mD) only in the 2 x 2 km block 4000 < x, y < 6000 m around the fault and the
    # producers, seal around it (gen_fault_msh_vertical_hex: rsv_x_range, rsv_y_range). nu as in the 2D case;
    # z cells as in the 2D case; mesh_y_refine = 5 would refine the y layers to 100 m across the block,
    # graded to 500 m towards the y sides (805 k cells together with the z refinement)
    idata = homog_vertical_hex_check_analytical()
    idata.rock.nu = 0.15
    recompute_rock_derived(idata)
    idata.other.rsv_x_range = idata.other.rsv_y_range = (4000., 6000.)  # [m]
    #idata.other.mesh_y_refine = 5.0
    idata.other.mesh_z_refine = 5.0  # z cells as in the 2D case (~8 m over the fault depth range)
    idata.other.mesh_x_fault_cells = (2, 5.0)  # two 5 m columns on each side of the fault, the fault traction from them
    idata.other.mesh_x_rsv_cells = (2, 5.0)  # and on each side of the reservoir x boundaries (rsv_x_range)
    idata.other.plot_wells = False  # no well lines in the 2D slices
    # the THM slices zoomed around the reservoir block and the fault
    idata.other.plot_x_range, idata.other.plot_z_range = (3000., 7000.), (1500., 3500.)
    # the nucleus-of-strain slices cover the whole mesh as the THM ones, on a grid fine enough for the 300 m reservoir
    idata.other.proxy_plot_use_mesh_bounds = True
    idata.other.proxy_plot_nx, idata.other.proxy_plot_nz = 201, 101
    # the reservoir sides drawn in the plots
    idata.other.rsv_x1, idata.other.rsv_x2 = idata.other.rsv_x_range
    idata.other.rsv_y1, idata.other.rsv_y2 = idata.other.rsv_y_range
    return idata

def homog_vertical_hex_check_analytical_limited_nu025():
    # homog_vertical_hex_check_analytical_limited with nu = 0.25 (the base.py value) instead of 0.15
    idata = homog_vertical_hex_check_analytical_limited()
    idata.rock.nu = 0.25
    recompute_rock_derived(idata)
    return idata

def homog_vertical_hex_check_analytical_limited_offset0():
    # homog_vertical_hex_check_analytical_limited without the fault offset: the reservoir faces reservoir
    # along its whole thickness, no juxtaposition against the seal
    idata = homog_vertical_hex_check_analytical_limited()
    idata.other.fault_offset = 0.0
    return idata

def homog_vertical_hex_check_analytical_limited_offset0_6km():
    # homog_vertical_hex_check_analytical_limited_offset0 with the reservoir block 6 x 6 km (2000 < x, y < 8000 m)
    # instead of 2 x 2 km, 2 km from the roller sides
    idata = homog_vertical_hex_check_analytical_limited_offset0()
    idata.other.rsv_x_range = idata.other.rsv_y_range = (2000., 8000.)  # [m]
    idata.other.rsv_x1, idata.other.rsv_x2 = idata.other.rsv_x_range
    idata.other.rsv_y1, idata.other.rsv_y2 = idata.other.rsv_y_range
    return idata

def homog_vertical_hex_check_analytical_offset0_full():
    # homog_vertical_hex_check_analytical_limited_offset0 with the reservoir over the whole 10 x 10 km domain: with the
    # roller sides a laterally infinite layer, the setting of the uniaxial-strain formula
    idata = homog_vertical_hex_check_analytical_limited_offset0()
    idata.other.rsv_x_range = idata.other.rsv_y_range = None
    w = idata.other.domain_w
    idata.other.rsv_x1, idata.other.rsv_x2 = idata.other.rsv_y1, idata.other.rsv_y2 = -w, w  # as _set_reservoir_bounds
    idata.other.mesh_x_rsv_cells = None
    return idata

def homog_check_analytical_limited():
    # homog_vertical_hex_check_analytical_limited on the homog mesh (gen_fault_msh_no_damage_zone): the
    # fault dips (fault_dip of base.py) instead of being vertical. Isothermal, two producers mirrored across
    # the fault, the reservoir (1000 mD) only in the 2 x 2 km block 4000 < x, y < 6000 m, seal around it.
    # The fault x moves by (reservoir depth - 2500 m) / tan(dip) from x = 5000 m, < 50 m at 80 degrees
    idata = _check_analytical(_homog(base_HM()))
    idata.rock.nu = 0.15
    recompute_rock_derived(idata)
    idata.other.rsv_x_range = idata.other.rsv_y_range = (4000., 6000.)  # [m]
    # the reservoir sides drawn in the plots
    idata.other.rsv_x1, idata.other.rsv_x2 = idata.other.rsv_x_range
    idata.other.rsv_y1, idata.other.rsv_y2 = idata.other.rsv_y_range
    return idata

def homog_vertical_hex_check_analytical_inj_2D():
    # homog_vertical_hex_check_analytical_2D with injectors (INJ1, INJ2) instead of the producers,
    # at the same places: BHP initial pressure + delta_p, so dp = +15 MPa
    idata = homog_vertical_hex_check_analytical_2D()
    idata.other.wells_type = 'inj'
    idata.other.inj_wells_coords = [list(coords) for coords in idata.other.prod_wells_coords]
    idata.other.inj_well_coords = list(idata.other.inj_wells_coords[0])
    # [bar] the normal stress on the fault grows by ~0.6 dp only, so the effective normal stress drops by
    # ~0.4 dp; with 200 bar it became negative (an opened fault) along the reservoir contact
    idata.other.bhp_delta_p = idata.other.delta_p = 150.0
    return idata

def homog_vertical_hex_offset0():
    idata = homog_vertical_hex()
    idata.other.fault_offset = 0.0
    return idata

def homog_offset0_dip89():
    idata = homog_offset0()
    idata.other.fault_dip = 89.  # almost vertical fault
    return idata
