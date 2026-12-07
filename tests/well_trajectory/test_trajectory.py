"""
Test the well paths of ``darts.wells.trajectory`` and the paths through given cells of ``darts.wells.cell_path``.

The tests cover survey arcs and their resampling, the MD convention, map transforms, input checks, the fishbone
generator and the trajectory file of models/dfm_well/1ph_1comp_u_shaped_well.
"""

import warnings

import numpy as np
import pytest

from darts.pipes.define_pipe_geometry import PETREL_PipeGeometry
from darts.wells import Branch, Trajectory, mesh_view, path_through_cells

from .conftest import *


def tangent(inc, azi):
    i, a = np.radians(inc), np.radians(azi)
    return np.array([np.sin(i) * np.sin(a), np.sin(i) * np.cos(a), np.cos(i)])


def exact_arc(p1, inc_azi1, inc_azi2, length, s):
    """Return the points at arc lengths s of the arc from p1 that turns from inc_azi1 to inc_azi2 over length."""
    t1, t2 = tangent(*inc_azi1), tangent(*inc_azi2)
    beta = 2 * np.arctan2(np.linalg.norm(t2 - t1), np.linalg.norm(t2 + t1))
    if beta == 0:
        return p1 + np.outer(s, t1)
    r, normal = length / beta, (t2 - np.cos(beta) * t1) / np.sin(beta)
    bend = 2 * r * np.sin(s / (2 * r)) ** 2  # r·(1 - cos(s/r)) without cancellation
    return p1 + np.outer(bend, normal) + np.outer(r * np.sin(s / r), t1)


def rotate(v, axis, angle):
    """Rotate v right-handedly about the unit vector axis by angle [rad] (Rodrigues' rotation formula)."""
    c, s = np.cos(angle), np.sin(angle)
    return v * c + np.cross(axis, v) * s + axis * (axis @ v) * (1 - c)


ARCS = [  # inclination and azimuth at both stations [deg], leg MD [m]
    ((0, 30), (90, 30), 75 * np.pi),  # build from vertical, R = 150 m
    ((90, 0), (90, 90), 50 * np.pi),  # azimuth turn in a horizontal plane, R = 100 m
    ((60, 350), (150, 20), 400.0),  # build past horizontal, turning through north
    ((30, 10), (30.00001, 10), 50.0),  # dogleg 1.7e-7 rad, a ratio factor of nearly 1
    ((45, 120), (45, 120), 300.0),  # straight hold
]
# and a horizontal turn 1.1e-6 rad short of a reversal; turns within 1e-6 rad of one raise. Its rounding error
# grows like 1/(pi - dogleg), and computing the dogleg with atan2 keeps it near 1e-6 m
NEAR_REVERSAL = (90, 0), (90, 180 - np.degrees(1.1e-6)), 100.0
LEGS = [(a, 1e-9) for a in ARCS] + [(NEAR_REVERSAL, 1e-6)]  # the tolerances [m]
LEG_IDS = ["build", "turn", "past_horizontal", "tiny_dogleg", "hold", "near_reversal"]


def survey_leg(ia1, ia2, length, start=(0, 0, 0), **kwargs):
    md, inc, azi = [0, length], [ia1[0], ia2[0]], [ia1[1], ia2[1]]
    return Trajectory.from_survey(md, inc, azi, start, **kwargs).branches[0]


@pytest.mark.parametrize("arc, atol", LEGS, ids=LEG_IDS)
def test_survey_stations_on_exact_arcs(arc, atol):
    b = survey_leg(*arc, start=(10, -20, 1000))
    assert_close(b.xyz, exact_arc((10, -20, 1000), *arc, b.md), atol)
    assert b.md[0] == 0 and b.md[-1] == arc[2]


@pytest.mark.parametrize("sagitta", [0.1, 0.01, 0.001])
def test_sagitta_bound(sagitta):
    b = survey_leg(*ARCS[2], sagitta=sagitta)
    # an arc deviates most from its chord at its mid-MD
    mid = exact_arc(np.zeros(3), *ARCS[2], 0.5 * (b.md[:-1] + b.md[1:]))
    a, chord = b.xyz[:-1], np.diff(b.xyz, axis=0)
    dev = np.linalg.norm(np.cross(mid - a, chord), axis=1)
    dev /= np.linalg.norm(chord, axis=1)
    assert 0.9 * sagitta < dev.max() <= sagitta * (1 + 1e-9)


@pytest.mark.parametrize("dls", [3.0, 10.0])  # dogleg severity [deg/30 m]
def test_chord_fraction_md_error(dls):
    r = 30 * 180 / (np.pi * dls)
    traj = Trajectory([survey_leg((0, 0), (90, 0), r * np.pi / 2)])
    b, md = traj.branches[0], np.linspace(0, r * np.pi / 2, 100001)
    p = traj.position(md)
    # MD of the arc point on the ray from the arc's centre (y = r, z = 0) through p
    arc_md = r * np.arctan2(p[:, 2], r - p[:, 1])
    k = np.minimum(np.searchsorted(b.md, md, side="right") - 1, b.md.size - 2)
    assert np.max(np.abs(arc_md - md) / np.diff(b.md)[k]) < 1e-5


def test_extra_md_stations_on_arcs():
    faces = np.linspace(0, U_MD[-1], 61)
    extra = np.r_[faces, 0.5 * (faces[:-1] + faces[1:])]
    inc = [0, 0, 90, 90, 180, 180]
    traj = Trajectory.from_survey(U_MD, inc, [90] * 6, (0, 0, 0), extra_md=extra)
    b = traj.branches[0]
    assert np.isin(extra, b.md).all() and np.isin(U_MD, b.md).all()
    assert_close(b.xyz, u_shaped_exact(b.md), 1e-12)


@pytest.mark.parametrize("extra", [500 - 1e-10, 500 + 1e-10, 0.0])
def test_extra_md_next_to_a_station_merges(extra):
    md = [0, 500, 500 + 75 * np.pi]  # 500 m straight, then an R = 150 m build
    traj = Trajectory.from_survey(md, [0, 0, 90], [0] * 3, [0] * 3, extra_md=[extra])
    b = traj.branches[0]
    assert np.diff(b.md).min() > 1  # no near-zero chord
    assert np.diff(b.md[b.md > 499]).max() <= np.sqrt(8 * 150 * 0.01)  # sagitta 1 cm


def test_azimuth_offset_rotates_about_first_station():
    start = np.array([1000.0, 2000.0, 50.0])
    survey = ([0, 300, 700], [0, 60, 90], [10, 40, 80], start)
    base = Trajectory.from_survey(*survey).branches[0]
    turned = Trajectory.from_survey(*survey, azimuth_offset=25).branches[0]
    # azimuths are clockwise from +y, so the path turns clockwise about the start
    c, s, d = np.cos(np.radians(25)), np.sin(np.radians(25)), base.xyz - start
    d = np.column_stack((c * d[:, 0] + s * d[:, 1], c * d[:, 1] - s * d[:, 0], d[:, 2]))
    assert np.array_equal(base.md, turned.md)
    assert_close(turned.xyz, start + d, 1e-9)


# INJ of OPM SPE1CASE1_WELTRAJ_2 (opm-common a490086c) in map x, y and TVD [ft], with MD steps shorter than its chords
SPE1_INJ = np.array([(2500, 3500, -100), (2500, 3500, 8325), (2750, 3750, 8375)])
SPE1_INJ = np.r_[SPE1_INJ, [(3500, 4500, 8400), (4500, 5500, 8425)]]
SPE1_INJ_MD = [0, 8325, 8375, 8400, 8425]
SPE1_MAPAXES = (2000, 3100, 2000, 3000, 2100, 3000)  # map origin (2000, 3000) ft
FLIP_MAPAXES = (0, 0, 0, 10242.2, 10756.7, 10242.2)  # y flipped, as ResInsight TEST10K


@pytest.mark.parametrize(
    "mapaxes, grid_xy",
    [
        (SPE1_MAPAXES, SPE1_INJ[:, :2] - (2000, 3000)),
        (FLIP_MAPAXES, (0, 10242.2) + SPE1_INJ[:, :2] * (1, -1)),
    ],
)
def test_mapaxes_orthogonal(mapaxes, grid_xy):
    with pytest.warns(UserWarning, match="4 chord.s. longer than their MD increment"):
        traj = Trajectory.from_xyz(SPE1_INJ, SPE1_INJ_MD, name="INJ")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        b = traj.transformed(mapaxes=mapaxes, offset=(0, 0, -10)).branches[0]
    assert_close(b.xyz[:, :2], grid_xy, 1e-12)
    assert np.array_equal(b.xyz[:, 2], SPE1_INJ[:, 2] + 10)
    assert np.array_equal(b.md, SPE1_INJ_MD)


def test_mapaxes_non_orthogonal():
    # e_x = (1, 0) and e_y = (0.6, 0.8); projections by dot products would give (4.2, 3.8) and (0.6, 1)
    traj = Trajectory.from_xyz([(2004.2, 3001.6, 0), (2000.6, 3000.8, 10)])
    b = traj.transformed(mapaxes=(2060, 3080, 2000, 3000, 2100, 3000)).branches[0]
    assert_close(b.xyz[:, :2], [(3, 2), (0, 1)], 1e-12)
    # inverse of the grid-to-map transform p = o + x·e_x + y·e_y with skew axes
    o, ex, ey = np.array([[2000.0, 3000.0], [0.8, 0.6], [-0.28, 0.96]])
    grid = np.random.default_rng(0).uniform(0, 1000, (20, 2))
    p = np.column_stack((o + grid[:, :1] * ex + grid[:, 1:] * ey, np.arange(20.0)))
    traj = Trajectory.from_xyz(p, 1e4 * np.arange(20.0))  # MD above the chords
    b = traj.transformed(mapaxes=(*(o + 100 * ey), *o, *(o + 50 * ex))).branches[0]
    assert_close(b.xyz[:, :2], grid, 1e-12)


def test_rotation_and_offset():
    traj = Trajectory.from_xyz([(1, 0, 5), (0, 2, 6)])
    b = traj.transformed(angle=30, offset=(1, 2, 3)).branches[0]
    c, s = np.cos(np.radians(30)), np.sin(np.radians(30))
    assert_close(b.xyz, [(c - 1, s - 2, 2), (-2 * s - 1, 2 * c - 2, 3)], 1e-15)
    with pytest.raises(ValueError, match="not both"):
        traj.transformed(angle=30, mapaxes=(0, 1, 0, 0, 1, 0))
    # the docstring's recipe for a grid with map origin o = (1000, 2000) whose axes are turned 30 deg
    # counterclockwise: map = o + x·e_x + y·e_y + z·e_z
    grid = np.array([(300.0, 400.0, 0.0), (310.0, 400.0, 5.0)])
    p = (1000, 2000, 0) + grid @ [(c, s, 0), (-s, c, 0), (0, 0, 1)]
    shifted = Trajectory.from_xyz(p).transformed(offset=(1000, 2000, 0))
    assert_close(shifted.transformed(angle=-30).branches[0].xyz, grid, 1e-12)


# collinear axes, zero-length x and y axes, NaN
# fmt: off
@pytest.mark.parametrize("mapaxes", [
    (100, 0, 0, 0, 50, 0), (0, 100, 0, 0, 0, 0), (0, 0, 0, 0, 1, 0), (np.nan, 1, 0, 0, 1, 0),
])
# fmt: on
def test_degenerate_mapaxes_raise(mapaxes):
    with pytest.raises(ValueError, match="zero-length or collinear"):
        Trajectory.from_xyz([(0, 0, 0), (0, 0, 1)]).transformed(mapaxes=mapaxes)


LINE = [(0, 0, 0), (0, 0, 10), (0, 0, 20)]


# fmt: off
@pytest.mark.parametrize("md, xyz, match", [
    ([0, 10, 5], LINE, "MD must increase strictly at MD 10"),
    ([0, 10, 10], LINE, "MD must increase strictly at MD 10"),
    ([0, 10, 20], LINE[:2] + LINE[1:2], "zero-length chord at MD 10"),
    ([0, np.nan, 20], LINE, "finite"),
    ([5, 5], LINE[:1] * 2, "two stations"),
    ([0, 10], LINE, "shape"),
])
# fmt: on
def test_branch_qc_raises(md, xyz, match):
    with pytest.raises(ValueError, match=match):
        Trajectory.from_xyz(xyz, md)


def test_branch_qc_accepts():
    xyz = [(0, 0, 0), (0, 0, 0), (3, 4, 0), (3, 4, 0), (3, 4, 9)]
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # MD equal to the chord length does not warn
        traj = Trajectory.from_xyz(xyz)
    b = traj.branches[0]  # repeated stations dropped
    assert np.array_equal(b.md, [0, 5, 14]) and not b.md.flags.writeable


def test_rounding_is_not_a_short_chord():
    # chords of a few um between UTM coordinates carry rounding errors of about 1e-9 m, in the map and the grid
    # frame, and cumulative chord MDs carry rounding errors at the scale of the MD
    utm = (452311.37, 6712345.91, 2513.2)
    survey = [0, 300, 700, 1500], [0, 60, 90, 92], [10, 40, 80, 85], utm
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        traj = Trajectory.from_survey(*survey, extra_md=[300 + 3e-6, 700 - 3e-6])
        traj.transformed(mapaxes=(utm[0], utm[1] + 1, *utm[:2], utm[0] + 1, utm[1]))
        Trajectory.from_xyz([(0, 0, 0), (0, 0, 5000.3), (1e-7, 0, 5000.3)])


def test_position_is_exact_at_stations():
    traj = Trajectory.from_xyz([(0.7, 0, 0), (0.1, 0, 1)])  # 0.7 + (0.1 - 0.7) != 0.1
    assert np.array_equal(traj.position(traj.branches[0].md), traj.branches[0].xyz)


# fmt: off
@pytest.mark.parametrize("md, inc, extra_md, match", [
    ([0, 100], [0, 180], (), "antiparallel tangents at MD 0"),
    ([0, 100], [0, 190], (), "inclinations"),
    ([0, 100, 100], [0, 10, 20], (), "increasing MD"),
    ([0, 100], [0, 10], (np.nextafter(100.0, 101),), "extra_md"),
])
# fmt: on
def test_survey_qc_raises(md, inc, extra_md, match):
    with pytest.raises(ValueError, match=match):
        Trajectory.from_survey(md, inc, np.zeros(len(md)), (0, 0, 0), extra_md=extra_md)


def test_branches_and_kickoff():
    traj = Trajectory.from_xyz([(0, 0, 0), (0, 0, 1000)])
    # a first point 0.9 um off the parent counts as on it and moves onto it; MD continues by chord lengths
    assert traj.add_branch([(0, 9e-7, 400), (30, 0, 440)], name="L1") == 1
    b = traj.branches[1]
    assert np.array_equal(b.xyz[0], (0, 0, 400)) and np.array_equal(b.md, [400, 450])
    assert_close(traj.position(b.md.mean(), 1), b.xyz.mean(axis=0), 1e-12)
    # also with given MDs, the first point moves onto the end of L1
    assert traj.add_branch([(30, 9e-7, 440), (80, 0, 440)], [450, 500], 1) == 2
    assert np.array_equal(traj.branches[2].xyz[0], b.xyz[1])
    lateral = [(0, 0, 500), (100, 0, 500)]
    for kwargs, match in [
        ({"xyz": [(1e-3, 0, 500), (100, 0, 500)]}, "xyz.0. is not on branch 0"),
        ({"xyz": lateral, "md": [400, 500]}, "kick-off at MD 400.0 m is off branch"),
        ({"xyz": lateral, "md": [1200, 1300]}, r"MD not in \[0.0, 1000.0\] m"),
        ({"xyz": lateral, "md": [500, 600], "parent": 3}, "parent 3 is not an earlier"),
    ]:
        with pytest.raises(ValueError, match=match):
            traj.add_branch(**kwargs)
    with pytest.raises(ValueError, match="parent 0 is not an earlier"):
        Trajectory([Branch([0, 1], [(0, 0, 0), (0, 0, 1)], parent=0)])
    with pytest.raises(ValueError, match="needs a main bore"):
        Trajectory([])
    # the tree survives a skew MAPAXES (e_y = (0.6, 0.8)), which stretches offsets from a parent by up to 1/sin(skew)
    skew = traj.transformed(mapaxes=(2060, 3080, 2000, 3000, 2100, 3000))
    tree = [(b.parent, b.name) for b in skew.branches]
    assert tree == [(-1, "main"), (0, "L1"), (1, "")]


def test_fishbones_klovning():
    traj = Trajectory.from_xyz([(0, 0, 2000), (0, 1000, 2000)])  # horizontal along +y
    subs, klovning = [100.0, 160.0], dict(length=12, exit_angle=90, build_angle=0)
    ids = traj.add_fishbones(subs, n_laterals=4, **klovning)
    assert ids == list(range(1, 9))
    # the needles are normal to the bore, first down, then turned in 90 deg steps right-handed about +y
    radial = [(0, 0, 1), (1, 0, 0), (0, 0, -1), (-1, 0, 0)] * 2
    for idx, r, m in zip(ids, radial, np.repeat(subs, 4), strict=True):
        b = traj.branches[idx]
        assert b.parent == 0 and np.array_equal(b.xyz[0], traj.position(m))
        assert np.array_equal(b.md, m + np.arange(13.0))  # MD continues from the sub
        assert_close(b.xyz, b.xyz[0] + np.outer(np.arange(13.0), r), 1e-12)


@pytest.mark.parametrize("bore", [(1, 2, 2), (0, 0, 1)])
def test_fishbones_resinsight_defaults(bore):
    t = np.array(bore) / np.linalg.norm(bore)
    # the radial reference is +z (down) made normal to the bore, or +y for a vertical bore
    ref = np.array([0, 1, 0]) if bore == (0, 0, 1) else np.array([0, 0, 1]) - t[2] * t
    ref = ref / np.linalg.norm(ref)
    traj = Trajectory.from_xyz([(10, 20, 1000), (10, 20, 1000) + 600 * t])
    ids = traj.add_fishbones([250.0], rotation=336.0)  # 3 x 11 m, 35 deg, 6 deg/m
    for i, idx in enumerate(ids):
        b, r = traj.branches[idx], rotate(ref, t, np.radians(336.0 + 120.0 * i))
        # march in 1 m steps: start 35 deg off t towards r, then turn 6 deg about t × r per step
        d, pts = rotate(t, np.cross(t, r), np.radians(35.0)), [traj.position(250.0)]
        for _ in range(11):
            pts.append(pts[-1] + d)
            d = rotate(d, np.cross(t, r), np.radians(6.0))
        assert np.array_equal(b.md, 250 + np.arange(12.0))
        assert_close(b.xyz, pts, 1e-12)
    assert len(ids) == 3


def test_fishbone_last_step_is_the_remainder():
    traj = Trajectory.from_xyz([(0, 0, 0), (0, 0, 100)])
    (i,) = traj.add_fishbones(50, 1, length=2.5, exit_angle=90, build_angle=0)
    assert np.array_equal(traj.branches[i].md, [50, 51, 52, 52.5])
    assert_close(traj.branches[i].xyz[-1], (0, 2.5, 50), 1e-15)
    (i,) = traj.add_fishbones(50, 1, length=1e-10, exit_angle=90, build_angle=0)
    assert np.array_equal(traj.branches[i].md, [50, 50 + 1e-10])  # one short step


def test_u_shaped_file_matches_petrel_faces():
    path = MODELS / "dfm_well/1ph_1comp_u_shaped_well/u_shaped_trajectory.txt"
    traj = Trajectory.from_file(path)
    b = traj.branches[0]
    assert b.name == "u_shaped_trajectory" and b.md.size == 184
    assert b.md[-1] == 2371.232916912
    petrel = PETREL_PipeGeometry("U1", str(path), num_segments=60, pipe_ID=0.177413)
    faces = traj.position(np.linspace(b.md[0], b.md[-1], 61)) - b.xyz[0]
    assert np.array_equal(faces, petrel.xyz_nodes)  # the same interpolation


def test_from_file_columns(tmp_path):
    path = tmp_path / "well.dev"
    path.write_text("# WELL TRACE\nMD X Y Z TVD\n0 1 2 -0 0\n100 1 2 -100 100  # TD\n")
    traj = Trajectory.from_file(path, columns=("MD", "X", "Y", "TVD"), name="W")
    b = traj.branches[0]
    assert b.name == "W" and np.array_equal(b.xyz, [(1, 2, 0), (1, 2, 100)])
    with pytest.raises(ValueError, match="no columns .'DEPTH'."):
        Trajectory.from_file(path, columns=("MD", "X", "Y", "DEPTH"))


def test_path_through_cells_straightens_a_staircase():
    """
    Check that path_through_cells() straightens a staircase of cells.

    The 13 cells step alternately along I and J in one layer of a rotated, sheared and dipping grid, so the polyline
    through their centres turns by over 60 degrees at each cell; the path crosses them in order, and no other cell, with
    turns under 0.01 degrees. Fewer than three cells give their points; bad input raises.
    """
    n, k = 8, 3
    res = cpg(n=n, size=(80.0, 80.0, 5.0), angle=20.0, dip=3.0, shear=0.15)
    ids = np.array([(s + 1) // 2 + n * (s // 2 + n * k) for s in range(13)])
    g2l = np.asarray(res.discr_mesh.global_to_local)
    points = np.array([res.centroids_all_cells[g2l[c]].values for c in ids])
    view = mesh_view(res)
    stations = path_through_cells(view, ids, points)
    visits = view.trace(Trajectory.from_xyz(stations))["cell"]
    assert list(dict.fromkeys(visits.tolist())) == ids.tolist()

    def turns(q):
        d = np.diff(q, axis=0)
        t = d / np.linalg.norm(d, axis=1)[:, None]
        return np.degrees(np.arccos(np.clip((t[:-1] * t[1:]).sum(axis=1), -1, 1)))

    assert turns(points).min() > 60 and turns(stations).max() < 0.01
    assert np.array_equal(path_through_cells(view, ids[:2], points[:2]), points[:2])
    with pytest.raises(ValueError, match="points: shape"):
        path_through_cells(view, ids, points[:-1])
    with pytest.raises(ValueError, match="needs cell frames"):  # radial views have none
        path_through_cells(mesh_view(radial_reservoir()), [0, 1, 2], np.zeros((3, 3)))
