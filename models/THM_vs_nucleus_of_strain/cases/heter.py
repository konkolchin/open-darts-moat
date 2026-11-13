import numpy as np
from cases.homog import *
from cases.homog import _set_hm_doublet, _set_contact, _set_slip_weakening
from cases.base import recompute_rock_derived


def heter(thermal=True):
    # Inherits `homog` (same mesh, flow/thermal props) but with
    # HETEROGENEOUS geomechanical properties per tag: a softer, more
    # compressible sand reservoir sandwiched between stiffer shale burdens.
    #
    # Per-tag array order follows homog / matrix_tags
    # (99991, 99992, 99993) = [reservoir(sand), overburden(shale), underburden(shale)].
    idata = homog(thermal=thermal)

    # Young's modulus
    E_sand  = 20.0 * 1e4   # [bars]  (1e4: [GPa] -> [bar])
    E_shale = 10.0 * 1e4  # [bars]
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

    return idata


def heter_offset0():
    # Same heterogeneous properties as heter, but with the fault's
    # vertical juxtaposition of the reservoir removed (fault_offset=0): the reservoir
    # sits at the same depth on both sides of the fault, only the reservoir_thickness
    # (kept the same) sets its thickness.
    idata = heter()
    idata.other.fault_offset = 0.0
    return idata


def _heter_1layer_biot09(thermal):
    # heter on a single y layer with Biot 0.9 and nu 0.25 in every tag (K0 = 1/3, as in
    # homog_1layer_biot09_nu025): the sand nu of heter (0.2) would put the fault in slip
    # from the start.
    return _biot09_props(set_single_y_layer(heter(thermal=thermal)))


def _biot09_props(idata):
    # Biot 0.9, nu 0.25 in every tag, and an E contrast of 1.5 (sand 15 GPa, shale 10 GPa):
    # with the contrast of heter (sand 20 GPa) the fault, where it puts sand against shale,
    # is past the Mohr-Coulomb limit in the initial equilibrium
    idata.rock.biot = 0.9
    idata.rock.nu = np.array([0.25, 0.25, 0.25])
    idata.rock.E = np.array([15.0, 10.0, 10.0]) * 1e4  # [bars]
    recompute_rock_derived(idata)
    return idata


def heter_1layer_biot09_hm():
    return _set_hm_doublet(_heter_1layer_biot09(thermal=False))


def heter_1layer_biot09_hm_contact():
    return _set_contact(heter_1layer_biot09_hm())


def heter_1layer_biot09_thm():
    return _heter_1layer_biot09(thermal=True)


def heter_1layer_biot09_thm_contact():
    return _set_contact(heter_1layer_biot09_thm())


def heter_1layer_biot09_hm_contact_sw():
    # heter_1layer_biot09_hm_contact with linear slip-weakening friction
    return _set_slip_weakening(heter_1layer_biot09_hm_contact())


def heter_1layer_biot09_thm_contact_sw():
    # heter_1layer_biot09_thm_contact with linear slip-weakening friction
    return _set_slip_weakening(heter_1layer_biot09_thm_contact())


def _heter_biot09(thermal, n_layers=None):
    # 3D counterpart of _heter_1layer_biot09
    idata = heter(thermal=thermal)
    if n_layers:
        set_single_y_layer(idata, n_layers)
    return _biot09_props(idata)


def heter_biot09_hm():
    return _set_hm_doublet(_heter_biot09(thermal=False))


def heter_biot09_hm_contact():
    return _set_contact(heter_biot09_hm())


def heter_biot09_thm():
    return _heter_biot09(thermal=True)


def heter_biot09_thm_contact():
    return _set_contact(heter_biot09_thm())


def heter_biot09_hm_contact_sw():
    # heter_biot09_hm_contact with linear slip-weakening friction
    return _set_slip_weakening(heter_biot09_hm_contact())


def heter_biot09_thm_contact_sw():
    # heter_biot09_thm_contact with linear slip-weakening friction
    return _set_slip_weakening(heter_biot09_thm_contact())


def heter_5layer_biot09_hm():
    return _set_hm_doublet(_heter_biot09(thermal=False, n_layers=5))


def heter_5layer_biot09_hm_contact():
    return _set_contact(heter_5layer_biot09_hm())


def heter_5layer_biot09_thm():
    return _heter_biot09(thermal=True, n_layers=5)


def heter_5layer_biot09_thm_contact():
    return _set_contact(heter_5layer_biot09_thm())


def _set_thexp_contrast(idata):
    # thermal expansion of the shale twice that of the sand
    idata.rock.th_expn_orig = np.array([1e-5, 2e-5, 2e-5])  # [1/K]
    recompute_rock_derived(idata)
    return idata


def heter_1layer_biot09_thexp_thm():
    return _set_thexp_contrast(heter_1layer_biot09_thm())


def heter_1layer_biot09_thexp_thm_contact():
    return _set_contact(heter_1layer_biot09_thexp_thm())
