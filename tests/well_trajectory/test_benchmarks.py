"""
Benchmarks of trajectory wells against other tools, their numbers embedded as facts with their sources.

B1, OPM SPE1 WELTRAJ: the connection factors that ResInsight computes for the WELTRAJ paths of the decks
SPE1CASE1_WELTRAJ.DATA, SPE1CASE1_WELTRAJ_2.DATA and SPE1CASE1_WELTRAJ_MSW.DATA of OPM opm-common (commit a490086c),
as its tests assert them (tests/parser/ConnectionTests.cpp:724-783, MultisegmentWellTests.cpp:2287-2329, the
latter also the MSW node MDs); the SPE1 grid is rebuilt here, no deck file is used.

B2, Norne: an extract of ten completion connections of the Norne history schedule (BC0407_HIST01122006.SCH, written
by Schlumberger SCHEDULE 2006.2) with the cells' corners, permeabilities and NTG and the cell sizes DX, DY, DZ of the
ECLIPSE 100 2014.2 INIT, from OPM opm-tests norne/ (commit 7486607ca477, Copyright (C) 2015 Statoil, now Equinor).
Contains information from the Norne field data, which is made available here under the Open Database License
(ODbL). The rows are the first three X, the first three Y and the first three Z connections of deviated wells in
the schedule's order, and the first Z connection of the next deviated well.
"""

import warnings

import numpy as np
import pytest

from darts.wells import Completion, Trajectory, WIOptions
from darts.wells.well_index import projection_cf

from .test_segments import build, struct

W = pytest.importorskip("darts.discretizer").WellCellSource

# B1: stations (x, y, TVD, MD) in ft, completion MD range, ResInsight's cells and CFs [cP·rb/(day·psi)]
SPE1_MAPAXES = (2000, 3100, 2000, 3000, 2100, 3000)  # map origin (2000, 3000) ft
WELTRAJ = {
    "WELTRAJ INJ": (
        [[500, 500, -100, 0], [500, 500, 8325, 8325], [2500, 2500, 8425, 8450]],
        None, (8325, 8400), [0, 100, 111, 211], [311.783, 7.79428, 38.9674, 62.3465],
    ),
    "WELTRAJ_2 INJ": (
        [[2500, 3500, -100, 0], [2500, 3500, 8325, 8325], [2750, 3750, 8375, 8375], [3500, 4500, 8400, 8400],
         [4500, 5500, 8425, 8425]],
        SPE1_MAPAXES, (8325, 8425), [0, 100, 200, 211, 222], [78.5921, 11.7884, 77.9007, 311.585, 155.784],
    ),
    "WELTRAJ_MSW PROD": (
        [[3400.0, 4500.0, 8325.0, 8325.0], [3858.19, 4688.67, 8374.6, 8825.0], [5326.76, 6005.95, 8403.97, 10825.0],
         [6500.0, 7300.0, 8410.0, 12571.74]],
        SPE1_MAPAXES, (8325, 12571.74), [11, 111, 211, 212, 222, 223, 233, 234, 244],
        [110.5461, 17.75799, 36.04859, 60.75019, 235.1933, 94.73938, 222.7472, 74.7769, 89.2022],
    ),
}  # fmt: skip
MSW_NODES = [
    8325.0,
    8425.8,
    8689.4,
    8935.1,
    9157.9,
    9838.8,
    10597.0,
    11321.0,
    11997.0,
    12369.0,
]  # truncated


@pytest.fixture(scope="module")
def spe1():
    """The SPE1 grid: 10 x 10 x 3, DX = DY = 1000 ft, DZ 20/30/50 ft, isotropic 500/50/200 mD, TOPS 8325 ft."""
    perm = np.repeat([500.0, 50.0, 200.0], 100)
    return struct(
        10,
        10,
        3,
        1000.0,
        1000.0,
        np.repeat([20.0, 30.0, 50.0], 100),
        (perm,) * 3,
        start_z=8325.0,
    )


@pytest.mark.parametrize("name", WELTRAJ)
def test_b1_spe1_weltraj(spe1, name):
    """B1: the cells of the completed path and its CFs with the ECLIPSE conventions (perm_axes='cell', FIELD Darcy
    constant 0.001127, diameter 0.5 ft, skin 0.1): within 2e-4 for WELTRAJ and _2 (the reference set mixes the E100
    and E300 FIELD constants), 1e-6 for _MSW, whose node MDs (the grid entry, then the cell pieces' mid-MDs) are
    within 2e-4 of the truncated reference."""
    stations, mapaxes, (top, bottom), cells, cfs = WELTRAJ[name]
    stations = np.array(stations, dtype=float)
    with warnings.catch_warnings():  # the decks' MDs may be shorter than their chords
        warnings.simplefilter("ignore", UserWarning)
        traj = Trajectory.from_xyz(stations[:, :3], stations[:, 3])
        traj = traj if mapaxes is None else traj.transformed(mapaxes=mapaxes)
    wi = WIOptions(perm_axes="cell", darcy=0.001127)
    seg, con, _ = build(
        spe1, traj, [Completion(top, bottom, diameter=0.5, skin=0.1)], wi=wi
    )
    order = np.argsort(seg["md_node"][con["segment"]])
    np.testing.assert_array_equal(con["cell"][order], cells)
    np.testing.assert_allclose(
        con["cf"][order], cfs, rtol=1e-6 if "MSW" in name else 2e-4
    )
    if "MSW" in name:
        nodes = np.r_[seg["md0"][seg["outlet"] == -1], np.sort(seg["md_node"])]
        np.testing.assert_allclose(nodes, MSW_NODES, rtol=2e-4)


# fmt: off
NORNE = [  # well, (I, J, K), dir, (PERMX, PERMY, PERMZ), NTG, (DX, DY, DZ), KH, Ro, D, skin, CF, corners
    ("B-2H", (17, 31, 9), "X", (562.4223, 562.4223, 50.618008), 0.9231578, (87.3409, 89.72006, 5.15975), 1285.863, 5.865, 0.216, 0.0, 17.246,
     ((457120.787, 7321565.499, 2623.058), (457161.465, 7321488.374, 2626.484), (457182.789, 7321629.7, 2624.004), (457224.504, 7321552.747, 2627.506),
      (457120.429, 7321564.929, 2628.259), (457160.988, 7321487.808, 2631.854), (457182.441, 7321629.237, 2628.963), (457224.075, 7321552.269, 2632.615))),
    ("B-2H", (19, 31, 9), "X", (441.5021, 441.5021, 39.73519), 0.9152383, (89.86436, 91.23991, 5.5175), 991.575, 6.044, 0.216, 0.0, 13.2,
     ((457203.19, 7321410.479, 2627.717), (457246.185, 7321330.646, 2626.449), (457266.812, 7321474.995, 2629.081), (457309.847, 7321396.773, 2626.036),
      (457202.535, 7321410.003, 2633.281), (457245.287, 7321330.392, 2632.118), (457266.264, 7321474.542, 2634.439), (457309.172, 7321396.404, 2631.515))),
    ("B-2H", (20, 31, 10), "X", (933.79, 933.79, 65.365295), 0.9948453, (69.42849, 91.9992, 16.6345), 2804.161, 6.593, 0.216, 0.0, 36.54,
     ((457245.287, 7321330.392, 2632.118), (457274.003, 7321266.409, 2631.763), (457309.172, 7321396.404, 2631.515), (457337.453, 7321332.961, 2630.21),
      (457242.669, 7321329.649, 2648.653), (457270.455, 7321266.507, 2648.647), (457307.144, 7321395.292, 2647.99), (457335.213, 7321332.109, 2646.854))),
    ("D-2H", (14, 26, 9), "Y", (690.9077, 690.9077, 62.181694), 0.8788899, (85.7373, 86.10425, 5.681), 1590.754, 5.741, 0.216, 0.0, 21.45,
     ((456700.503, 7321484.458, 2610.487), (456735.192, 7321405.178, 2614.096), (456760.96, 7321544.018, 2613.154), (456796.609, 7321466.848, 2616.643),
      (456700.381, 7321482.705, 2616.151), (456734.981, 7321403.526, 2619.922), (456760.949, 7321542.686, 2618.648), (456796.482, 7321465.452, 2622.383))),
    ("D-2H", (14, 25, 9), "Y", (649.7727, 649.7727, 58.47954), 0.8638963, (87.39382, 87.5364, 5.83725), 2921.561, 5.648, 0.216, 0.0, 39.557,
     ((456640.106, 7321423.189, 2609.244), (456673.657, 7321341.278, 2612.98), (456700.503, 7321484.458, 2610.487), (456735.192, 7321405.178, 2614.096),
      (456639.858, 7321420.95, 2615.096), (456673.336, 7321339.419, 2618.987), (456700.381, 7321482.705, 2616.151), (456734.981, 7321403.526, 2619.922))),
    ("D-2H", (14, 23, 9), "Y", (558.1357, 558.1357, 50.232212), 0.8352442, (85.20876, 92.58295, 6.222), 748.871, 5.554, 0.216, 0.0, 10.183,
     ((456518.956, 7321285.809, 2613.564), (456549.985, 7321207.854, 2614.737), (456579.69, 7321356.629, 2611.798), (456612.008, 7321275.961, 2614.081),
      (456518.258, 7321284.047, 2619.803), (456549.362, 7321206.472, 2621.066), (456579.242, 7321354.337, 2617.937), (456611.542, 7321274.146, 2620.262))),
    ("C-4H", (11, 35, 1), "Z", (592.7647, 592.7647, 118.55294), 0.9322034, (83.41908, 86.80058, 10.73075), 4253.571, 16.503, 0.216, 0.0, 45.314,
     ((457109.071, 7322271.803, 2536.997), (457151.031, 7322200.5, 2539.653), (457160.206, 7322341.649, 2535.564), (457203.469, 7322270.0, 2537.816),
      (457108.119, 7322273.095, 2547.816), (457150.166, 7322201.353, 2550.569), (457159.292, 7322342.875, 2546.173), (457202.639, 7322270.812, 2548.395))),
    ("C-4H", (11, 35, 2), "Z", (656.516, 656.516, 26.26064), 0.8450704, (83.86358, 86.78112, 11.9485), 4103.809, 16.588, 0.216, 0.0, 43.674,
     ((457108.119, 7322273.095, 2547.816), (457150.166, 7322201.353, 2550.569), (457159.292, 7322342.875, 2546.173), (457202.639, 7322270.812, 2548.395),
      (457107.058, 7322274.536, 2559.88), (457149.223, 7322202.283, 2562.469), (457158.262, 7322344.259, 2558.136), (457201.709, 7322271.723, 2560.262))),
    ("D-1H", (22, 22, 5), "Z", (107.794876, 107.794876, 14.013334), 0.8877551, (82.92929, 88.87093, 5.91625), 510.312, 15.511, 0.216, 0.0, 5.505,
     ((456719.582, 7320630.556, 2592.638), (456757.099, 7320555.097, 2589.272), (456784.758, 7320691.037, 2596.789), (456820.21, 7320617.357, 2592.738),
      (456719.049, 7320629.005, 2598.619), (456756.602, 7320553.785, 2595.14), (456784.191, 7320689.81, 2602.747), (456819.706, 7320616.328, 2598.596))),
    ("B-4H", (10, 32, 1), "Z", (1142.7032, 1142.7032, 228.54065), 0.9649123, (156.45781, 86.92065, 10.82375), 12025.229, 24.86, 0.216, 0.0, 118.457,
     ((456850.932, 7322179.163, 2529.41), (456958.344, 7322058.5, 2528.001), (456906.219, 7322246.438, 2527.334), (457009.781, 7322128.5, 2527.199),
      (456854.739, 7322177.456, 2540.311), (456957.166, 7322060.055, 2538.648), (456909.843, 7322244.8, 2538.335), (457008.706, 7322129.948, 2537.945))),
]
# fmt: on


def test_b2_norne_extract(record_property):
    """B2: (a) the hex_ecl sizes from each row's 8 corners equal the ECLIPSE INIT DX, DY (2e-4) and DZ (5e-4 m: ZCORN is
    float32); (b) the deck's CF is 0.008527·2π·KH/(ln(Ro/rw) + skin) within half a unit of the 3 printed decimals of
    CF, KH, Ro and the diameter; (c) r0 of the connection's axis from our sizes and the cell permeabilities, with NTG
    in r0 (OPM), is within 5 % of the deck's Ro on every row and within 2 % in the median of the rows. (c) leaves out
    D-1H (22, 22, 5): its deck KH and CF are those of a crossing about 35 degrees off the vertical (5.1 m of its DZ of
    5.9 m, 3.4 to 3.6 m horizontally), so its Ro is the effective radius of that projection, not the radius along K
    that (c) compares. Its r0/Ro - 1 and the medians of |r0/Ro - 1| with NTG in r0 and with NTG on Kh only
    (ResInsight) are recorded."""
    errors = {True: [], False: []}
    for well, _, direction, perm, ntg, dims, kh, ro, d, skin, cf, corners in NORNE:
        hexahedron = np.array(corners)[[0, 1, 3, 2, 4, 5, 7, 6]]  # CPG to VTK order
        D = np.abs(
            W.cells(hexahedron, np.array([0, 8]), np.arange(8)).frames(
                np.array([0]), "hex_ecl"
            )["D"][0]
        )
        np.testing.assert_allclose(D[:2], dims[:2], rtol=2e-4)
        assert abs(D[2] - dims[2]) <= 5e-4
        den = np.log(2 * ro / d) + skin
        printed = 5e-4 * (1 + cf / kh + cf / den * (1 / ro + 1 / d))
        assert abs(0.008527 * 2 * np.pi * kh / den - cf) <= printed
        axis, e = "XYZ".index(direction), {}
        for in_r0 in errors:
            args = (np.ones(3), np.diag(perm), D, d / 2, skin, ntg, in_r0, 0.008527)
            e[in_r0] = projection_cf(*args)[2][0, axis] / ro - 1
        if well == "D-1H":
            record_property("d1h_r0_error_ntg_in_r0", float(e[True]))
            continue
        assert abs(e[True]) <= 0.05, (well, direction)
        for in_r0 in errors:
            errors[in_r0].append(e[in_r0])
    assert len(errors[True]) == 9 and np.median(np.abs(errors[True])) <= 0.02
    record_property("median_r0_error_ntg_in_r0", float(np.median(np.abs(errors[True]))))
    record_property(
        "median_r0_error_resinsight", float(np.median(np.abs(errors[False])))
    )
