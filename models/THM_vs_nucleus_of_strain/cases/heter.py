import numpy as np
from cases.homog import *
from cases.homog import (_set_wells_west_x, _swap_wells, refine_mesh, refine_mesh_along_strike, set_reservoir_perm,
                         refine_fault_and_wells, grade_mesh_along_strike)
from cases.base import recompute_rock_derived, set_single_y_layer, set_zero_rate, _set_mesh_tags


def heter():
    # Inherits `homog` (same mesh, flow/thermal props) but with
    # HETEROGENEOUS geomechanical properties per tag: a softer sand reservoir
    # sandwiched between stiffer shale burdens.
    #
    # Per-tag array order follows homog / matrix_tags
    # (99991, 99992, 99993) = [reservoir(sand), overburden(shale), underburden(shale)].
    idata = homog()

    # Young's modulus
    E_sand  = 15.0 * 1e4   # [bars]  (1e4: [GPa] -> [bar])
    E_shale = 25.0 * 1e4  # [bars]
    idata.rock.E = np.array([E_sand, E_shale, E_shale])

    # Poisson ratio
    nu_sand  = 0.20
    nu_shale = 0.25
    idata.rock.nu = np.array([nu_sand, nu_shale, nu_shale])

    th_exp_sand = 1e-5  # [1/K] linear thermal expansion coefficient
    th_exp_shale = 1e-5  # [1/K] linear thermal expansion coefficient
    idata.rock.th_expn_orig = np.array([th_exp_sand, th_exp_shale, th_exp_shale])

    # recompute the per-tag derived quantities from the E, nu and th_expn_orig above
    recompute_rock_derived(idata)

    # the geometry is the homog one, but the mesh folder follows the case name so a later
    # geometry change here cannot silently reuse the homog mesh

    # the equilibration under gravity shears the fault where the sand and shale columns face each
    # other, since each wants its own uniaxial-strain state (notes/initial_stresses_heter.md); start
    # from the prescribed K0 state instead, one K for the whole domain and the biot of the
    # reservoir, with the mechanics gravity off (main.set_k0_initial_force)
    idata.other.initial_stress = 'k0'
    # K0 = nu/(1-nu) with nu = 0.25, the homog value, rather than the sand's nu = 0.20 (K0 = 0.25),
    # which leaves the 80-degree fault critically stressed before any injection
    k0 = 0.25 / (1. - 0.25)
    idata.other.geostatic = dict(idata.other.geostatic, kx=k0, ky=k0)
    # the engine stress is the change from the prescribed state, see homog_k0
    idata.other.check_equil = False

    return idata


def heter_equilibrium():
    # heter with the initial stress of the equilibration step under gravity, to compare against the
    # prescribed K0 one
    idata = heter()
    idata.other.initial_stress = 'equilibrium'
    idata.other.check_equil = True  # the engine stress is the full one here
    return idata


def heter_k0():
    # heter itself, the prescribed K0 stress with one K for the whole domain, under the name the
    # initial-stress comparison uses next to heter_equilibrium, homog_k0 and heter_k0_layers
    return heter()


def heter_k0_expan():
    # heter_k0 with the shale's linear thermal expansion half the sand's, so the cooled sand
    # contracts against shale that resists less; thermal conductivity and heat capacity already
    # differ per tag in homog
    idata = heter_k0()
    th_exp_sand = 1e-5  # [1/K]
    th_exp_shale = 0.5e-5  # [1/K]
    idata.rock.th_expn_orig = np.array([th_exp_sand, th_exp_shale, th_exp_shale])
    recompute_rock_derived(idata)
    return idata


def heter_k0_no_th_stress():
    # heter_k0 without thermal stress (thermal expansion 0): the flow and the temperature are the same
    # (the flow does not see the mechanics) and the mechanics are linear, so heter_k0 minus this case is
    # the stress change caused by the temperature alone
    idata = heter_k0()
    idata.rock.th_expn_orig = np.zeros(len(idata.other.matrix_tags))
    recompute_rock_derived(idata)
    return idata


def _split_reservoir_layers(idata, thicknesses, perms):
    # the reservoir split into horizontal layers from the top (gen_fault_msh_layered), each with its own
    # tag and horizontal permeability [mD]; the other rock properties of every layer are the reservoir's.
    # The first three tags keep their meaning (top layer, overburden, underburden), the layers below the
    # top one take new tags after them. Returns idata.
    n = len(thicknesses)
    n_tags = len(idata.other.matrix_tags)
    new_tags = tuple(99994 + i for i in range(n - 1))
    rock = idata.rock
    for name, value in list(vars(rock).items()):
        if isinstance(value, np.ndarray) and value.shape == (n_tags,):
            setattr(rock, name, np.concatenate([value, np.full(n - 1, value[0])]))
    rsv_slots = [0] + list(range(n_tags, n_tags + n - 1))
    perm = np.array(rock.permx, dtype=float)
    perm[rsv_slots] = perms
    rock.permx = rock.permy = perm
    rock.permz = perm * 0.1  # vertical perm is 10x lower, as in homog
    recompute_rock_derived(idata)

    idata.other.matrix_tags = tuple(idata.other.matrix_tags) + new_tags
    idata.other.well_perforation_tags = (idata.other.matrix_tags[0],) + new_tags
    idata.other.mesh_generator = 'layered'
    idata.other.rsv_layer_thicknesses = list(thicknesses)
    _set_mesh_tags(idata)
    return idata


def heter_k0_rsv_layers():
    # heter_k0 with the reservoir split into four 75 m layers of 500, 1000, 2000 and 500 mD from the top, the
    # thickness-weighted mean equal to the uniform reservoir permeability of heter_k0
    return _split_reservoir_layers(heter_k0(), thicknesses=[75., 75., 75., 75.], perms=[500., 1000., 2000., 500.])


def heter_k0_2D():
    # heter_k0 on a single y layer, with the wells on one line along x as in homog_k0_2D
    return set_single_y_layer(_set_wells_west_x(heter_k0()))


def heter_k0_2D_lc200():
    # heter_k0_2D on a mesh twice as fine in the cross-section
    return refine_mesh(heter_k0_2D(), 200.)


def heter_k0_2D_lc100():
    # heter_k0_2D on a mesh four times as fine in the cross-section
    return refine_mesh(heter_k0_2D(), 100.)


def heter_k0_2D_k10():
    # heter_k0_2D with a 10 mD reservoir and a sand stiffer than its burdens (E 20 GPa sand, 10 GPa shale)
    idata = set_reservoir_perm(heter_k0_2D(), 10.)
    idata.rock.E = np.array([20.0, 10.0, 10.0]) * 1e4  # [bar]
    recompute_rock_derived(idata)
    return idata


def heter_k0_2D_k10_no_th_stress():
    # heter_k0_2D_k10 without thermal stress, as heter_k0_no_th_stress: heter_k0_2D_k10 minus this case is
    # the stress change caused by the temperature alone, this case the poroelastic part (pressure, including
    # what diffuses into the over- and underburden)
    idata = heter_k0_2D_k10()
    idata.rock.th_expn_orig = np.zeros(len(idata.other.matrix_tags))
    recompute_rock_derived(idata)
    return idata


def heter_k0_2D_k10_lc200():
    return refine_mesh(heter_k0_2D_k10(), 200.)


def heter_k0_2D_k10_lc100():
    return refine_mesh(heter_k0_2D_k10(), 100.)


def heter_k0_lc200_y250():
    # heter_k0 on a mesh twice as fine in the cross-section, with 250 m y layers over y 4 to 6 km
    return refine_mesh_along_strike(refine_mesh(heter_k0(), 200.))


def heter_k0_fine():
    # heter_k0 with 10 m cells at the fault and the well column and 50 m y layers around the wells (notes/mesh.md)
    return grade_mesh_along_strike(refine_fault_and_wells(heter_k0()))


def heter_k0_2D_fine():
    # heter_k0_2D with 10 m cells at the fault and the well columns: the cross-section of heter_k0_fine
    return refine_fault_and_wells(heter_k0_2D())


def heter_k0_2D_rock_file():
    # heter_k0_2D with the rock properties per cell from a file on its mesh (rock_props.py): permeability,
    # porosity, E, nu, biot, heat capacity, conductivity and thermal expansion. check_rock_props_file.py writes the
    # file from the per-tag values of heter_k0_2D and checks that both cases set the same cell properties.
    idata = heter_k0_2D()
    idata.other.rock_props_file = 'results/single_phase_thermal_doublet_heter_k0_2D_rock_file/rock_props.vtu'
    idata.other.rock_props_fields = {'perm': 'PERM', 'porosity': 'PORO', 'E': 'YOUNG', 'nu': 'POISSON',
                                     'biot': 'BIOT', 'heat_capacity': 'HCAP', 'thermal_conductivity': 'RCOND',
                                     'th_expn_orig': 'ALPHA'}
    return idata


def heter_k0_2D_swap():
    # heter_k0_2D with the wells swapped, as in homog_k0_2D_swap
    return _swap_wells(heter_k0_2D())


def heter_k0_layers():
    # heter_k0 with a K0 per lithology, nu/(1-nu) of each: sand 0.25, shale 1/3. The sigma_h jump
    # across the fault where the reservoir faces the shale is balanced by the equilibration step.
    idata = heter_k0()
    idata.other.geostatic = dict(idata.other.geostatic,
                                 k_tags={tag: float(nu / (1. - nu)) for tag, nu in zip(idata.other.matrix_tags, idata.rock.nu)})
    return idata


def heter_k0_layers_04_05():
    # heter_k0_layers with K0 = 0.4 in the sand and 0.5 in the shale
    idata = heter_k0()
    sand, over, under = idata.other.matrix_tags
    idata.other.geostatic = dict(idata.other.geostatic, k_tags={sand: 0.4, over: 0.5, under: 0.5})
    return idata


def heter_zero_rate_2D():
    # heter (prescribed K0 state) on a single y layer with the wells shut in, for 1000 years: checks that the
    # initial state stays put. With no wells, any displacement or stress change since step 0 comes
    # from the pressure and temperature fields relaxing on their own.
    idata = set_single_y_layer(set_zero_rate(heter()))
    idata.other.runtime_years = 1000.
    idata.other.report_step = 50. * 365.25  # [days]
    return idata


def heter_offset0():
    # Same heterogeneous properties as heter, but with the fault's
    # vertical juxtaposition of the reservoir removed (fault_offset=0): the reservoir
    # sits at the same depth on both sides of the fault, only the reservoir_thickness
    # (kept the same) sets its thickness.
    idata = heter()
    idata.other.fault_offset = 0.0
    return idata
