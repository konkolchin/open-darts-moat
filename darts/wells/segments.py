"""
Segments and connections of wells along arbitrary trajectories.

The traced pieces of a well (mesh_view(reservoir).trace) are split at the ends of its
completions. An EPM well gets nodes, one per (branch, cell visit) with a record, or one
body block; a DFM well gets a chain of control volumes (CVs) along its main bore. Each
node or CV has one connection (engine perforation record) per cell it is linked to,
with the CF and thermal WID summed over its completion groups. Tables are dicts of
numpy arrays: segments (one row per node or CV, every outlet before its children) and
connections (one row per record, ordered by segment and engine cell). Units: m, mD, CF
in m³·cP/(day·bar), WID in m, λ in kJ/(m·day·K), the earth profile in SI.
"""

import warnings
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from darts.wells.mesh_view import GAP, OVERLAP
from darts.wells.well_index import (
    WIOptions,
    projection_cf,
    projection_lengths,
    radial_cf,
    radial_wid,
    thermal_wid,
)

FLOW, HEAT, FRACTURE, SHUT = 0, 1, 2, 3  # connection kinds; HEAT and SHUT have WI 0
REGION_GRID, REGION_OUTSIDE, REGION_GAP = 0, 1, 2  # the class of most of a DFM CV
# [m] shortest in-grid length of a written matrix record and of a perforating stretch of
# a cell visit under open (or under shut) completions (MD rounding at cell faces)
MIN_RECORD = 1e-3
# shortest perforating stretch of a fracture visit per metre of aperture: longer than the
# slivers where the tracer's pushed-out prism edges overlap (a completion end on an edge)
MIN_FRACTURE = 1e-3
MIN_NODE_LENGTH = 0.5  # [m] shortest length of an EPM node volume
_PIECE = ("branch", "md0", "md1", "p0", "p1", "cell", "local")


@dataclass(frozen=True)
class Completion:
    """
    MD interval of one branch. A piece of the path is perforated where its MD lies in
    an open completion.

    :param md_top: Top MD [m].
    :param md_bottom: Bottom MD [m].
    :param branch: Branch index.
    :param diameter: Borehole diameter for the CF and WID [m]; None: the well's.
    :param skin: Skin factor.
    :param open: False: shut; its cells keep records with WI = 0 whose cf_open holds the
        CF for set_connection_factors.
    :param multiplier: CF multiplier, applied once, to the CF of this completion's
        pieces in a cell.
    :param thermal_resistance: Series casing and cement resistance per unit length R'
        [m·day·K/kJ]; None: the well's.
    """

    md_top: float
    md_bottom: float
    branch: int = 0
    diameter: float | None = None
    skin: float = 0.0
    open: bool = True
    multiplier: float = 1.0
    thermal_resistance: float | None = None

    def __post_init__(self):
        d, r = self.diameter, self.thermal_resistance
        ok = self.md_top < self.md_bottom and self.multiplier >= 0
        if not (ok and (d is None or d > 0) and (r is None or r >= 0)):
            raise ValueError(
                f"{self}: needs md_top < md_bottom, diameter > 0, multiplier >= 0 "
                "and thermal_resistance >= 0"
            )


@dataclass(frozen=True)
class SegmentRules:
    """
    Control volumes (CVs) of DFM wells, and the records of EPM 'cells' and DFM wells.

    :param min_length: Shorter CVs merge with their neighbours [m]; None: max(0.5, 0.25
        × the median length of the main bore's visits of active cells), at most
        max_length / 2, so that the parts of a split CV do not merge again.
    :param max_length: Longer CVs are split into equal parts; tubing CVs grade up to
        this length [m].
    :param top_length: Length of an unconnected segment 0 carved from the start of a
        path that starts inside a cell, at most max_length [m].
    :param max_lumped_length: Longest DFM lateral, lumped on the CV of its kick-off [m].
    :param required_md: Extra main-bore CV faces [m] (casing shoes, lithology tops).
    :param link_rule: 'per_segment': one record per (EPM node or DFM CV, cell);
        'one_per_cell': one per (well, cell), at the node or CV of the cell's home
        visit, its longest perforated visit, else its longest (ECLIPSE semantics); DFM
        homes avoid segment 0 where the cell has another visit.
    """

    min_length: float | None = None
    max_length: float = 50.0
    top_length: float | None = None
    max_lumped_length: float = 15.0
    required_md: tuple = ()
    link_rule: str = "per_segment"

    def __post_init__(self):
        rule = self.link_rule in ("per_segment", "one_per_cell")
        if not (self.max_length > 0 and rule):
            raise ValueError(
                f"{self}: needs max_length > 0 and link_rule 'per_segment' or "
                "'one_per_cell'"
            )


@dataclass(frozen=True, eq=False)  # generated __eq__ and __hash__ fail on numpy fields
class EarthProfile:
    """
    Formation around the well outside the grid, in the SI units of
    SemiAnalyticalWellLateralHeatTransfer.

    :param tvd_top: Layer tops [m], increasing; the last layer extends downward.
    :param conductivity: Per layer [W/(m·K)].
    :param density: Per layer [kg/m³].
    :param heat_capacity: Per layer [J/(kg·K)].
    :param temperature: T(tvd) [K], the function that initializes the reservoir.
    """

    tvd_top: np.ndarray
    conductivity: np.ndarray
    density: np.ndarray
    heat_capacity: np.ndarray
    temperature: Callable

    def __post_init__(self):
        names = ("tvd_top", "conductivity", "density", "heat_capacity")
        values = [np.ravel(np.asarray(getattr(self, n), dtype=float)) for n in names]
        if len({v.size for v in values}) != 1 or np.any(np.diff(values[0]) <= 0):
            raise ValueError("EarthProfile: one value per layer, tops increasing")
        for n, v in zip(names, values, strict=True):
            object.__setattr__(self, n, v)


def well_segments(intervals, view, trajectory, completions=None, *, model="epm",
                  segmentation="cells", diameter=0.2159, tubing_id=0.1524,
                  datum_md=None, node_depth=None, thermal=False,
                  thermal_resistance=0.0, earth=None, wi=None, rules=None,
                  fractures=True, name=""):  # fmt: skip
    """
    Segments and connections of one well. A record (connection) links a node or CV (EPM
    per cell visit, DFM per (CV, cell); per cell with 'single' or 'one_per_cell') to an
    active cell with at least MIN_RECORD (1 mm) of path there that is perforated (FLOW
    if a piece is open, else SHUT) or with thermal=True (HEAT, WI 0), and to the datum's
    cell (HEAT if not perforated); and to every fracture with open pieces (FRACTURE). A
    stretch of a cell visit under open (or under shut) completions shorter than
    MIN_RECORD does not perforate it, nor does one of a fracture visit shorter than
    MIN_FRACTURE (1e-3) times the aperture; adjacent completions of one kind count
    together. An EPM well needs a record, as its nodes are those of its records; a DFM
    well without one is a pipe without cell links, which warns if completions were
    given.

    :param intervals: The well's intervals table (view.trace(trajectory)).
    :param view: The reservoir's MeshView.
    :param trajectory: The well's Trajectory.
    :param completions: Completions; None: open hole along the in-grid path; []: none.
    :param model: 'epm' or 'dfm'.
    :param segmentation: EPM: 'cells' (nodes per cell visit) or 'single' (one block).
    :param diameter: Borehole diameter of the completions without one [m].
    :param tubing_id: Inner diameter of the segment volumes [m].
    :param datum_md: EPM: MD on the main bore of the BHP reference (the root node, at
        the datum's TVD, or its cell's depth with node_depth='cell'), inside an active
        cell; None: the node of the first perforated visit, else of the first open
        fracture or record (on M meshes the first main-bore node).
    :param node_depth: EPM nodes: 'path', 'cell' or None (the view's default). DFM
        nodes lie on the path, which is traced in the engine depth frame ('path').
    :param thermal: Heat links (WID) along every in-grid piece.
    :param thermal_resistance: Series resistance R' of the completions without one
        [m·day·K/kJ].
    :param earth: EarthProfile of a DFM well; its layer tops become CV faces where the
        path has no heat link: outside active cells, and with thermal=False also inside
        them (not in the top_length carve).
    :param wi: WIOptions; None: the defaults.
    :param rules: SegmentRules; None: the defaults.
    :param fractures: Connect fractures with open pieces (U, M).
    :param name: Well name for messages.
    :return: (segments, connections, stats). segments: branch, md0, md1 (the node's
        visit, or the CV), md_node, xyz_node, tvd_node (engine depth frame), outlet
        (row, -1 for the root), region, L_free and tvd_free (DFM: length and mean TVD of
        the pieces without a heat link), volume (π/4 tubing_id² times the CV length;
        EPM: times max(length of the node's matrix pieces, MIN_NODE_LENGTH (0.5 m)), so
        a FRACTURE node, whose path the matrix nodes hold, gets the floor), lam, rhoc
        (length-weighted (1 - φ)λ and heat capacity of the in-grid pieces) and for DFM
        md_face, xyz_face, tvd_face.
        connections: segment, cell (source id), local (engine id), kind, L and L_th (Σ
        ``|R·ΔP|`` of the open and of all pieces), R, D, k (cell frame, sizes, tensor),
        rw, skin, resistance (length-weighted), cf (engine WI: Σ multiplier·CF over the
        open completion groups), cf_open (over open and shut groups), kh, r0, n_clamped,
        wid (Σ over groups), depth_cell, depth_node. stats: the trace's counters with
        n_clamped, n_zero_cf (FLOW records without permeability), n_collapsed,
        merged_dz (the largest TVD offset of a visit with inflow or heat from the node
        it is aggregated to) and the MD lengths of the GAP and OVERLAP pieces,
        gap_length and overlap_length, which a report should show from MIN_RECORD on
        (faults of skew pillar pairs leave slivers of both).
    """
    where, wi, rules = f"well {name!r}", wi or WIOptions(), rules or SegmentRules()
    if model not in ("epm", "dfm") or segmentation not in ("cells", "single"):
        raise ValueError(f"{where}: model {model!r}, segmentation {segmentation!r}")
    if not (diameter > 0 and thermal_resistance >= 0):
        raise ValueError(f"{where}: needs diameter > 0 and thermal_resistance >= 0")
    if view.family == "M" and (model == "dfm" or thermal):
        raise NotImplementedError(
            f"{where}: DFM and thermal wells need the TPFA engines; the engines of M "
            "meshes (MPFA, elastic) have no DFM path and no heat conduction to wells"
        )
    if model == "dfm" and (datum_md is not None or node_depth == "cell"):
        raise ValueError(
            f"{where}: datum_md and node_depth='cell' are EPM options; DFM nodes lie on "
            "the path, traced in the engine depth frame (give a depth consistent with "
            "start_z and dz, or a view of your own)"
        )
    comps = _completions(completions, trajectory, where)
    cuts = {}  # completion ends per branch (infinite ones cut nothing)
    for c in comps:
        cuts[c.branch] = np.union1d(cuts.get(c.branch, []), [c.md_top, c.md_bottom])
    P = _split({k: np.asarray(intervals[k]) for k in _PIECE}, cuts)
    F = _split({k: np.asarray(intervals["f_" + k]) for k in _PIECE}, cuts)
    F = F if fractures else {k: v[:0] for k, v in F.items()}
    for t in (P, F):
        mid = 0.5 * (t["md0"] + t["md1"])  # pieces are split at the completion ends
        t["comp"] = np.full(mid.size, -1)
        for i, c in enumerate(comps):
            inside = (t["branch"] == c.branch) & (c.md_top < mid) & (mid < c.md_bottom)
            t["comp"][inside] = i
    opened = np.array([c.open for c in comps] + [False])  # comp -1: no completion
    state = lambda t: (t["comp"] >= 0) * (1 + opened[t["comp"]])  # none, shut, open
    run = _runs(P["branch"], P["cell"], state(P))  # a visit's stretch in one state
    P["comp"][np.bincount(run, P["len"])[run] < MIN_RECORD] = -1
    if F["len"].size:  # likewise for fracture visits, relative to the aperture
        ids, i = np.unique(F["cell"], return_inverse=True)
        floor = MIN_FRACTURE * view.fractures(ids)["aperture"][i]
        run = _fracture_visits(F, state(F))
        F["comp"][np.bincount(run, F["len"])[run] < floor] = -1
    P["open"], F["open"] = opened[P["comp"]], opened[F["comp"]]
    if model == "epm":  # both add columns to P and F; _dfm also splits them at CV faces
        args = (P, F, view, trajectory, segmentation, rules.link_rule, datum_md)
        seg, rec, dz = _epm(*args, node_depth, thermal, tubing_id, where)
    else:
        seg, rec, dz = _dfm(P, F, trajectory, rules, earth, thermal, tubing_id, where)
        if completions is not None and comps and not rec["cell"].size:
            msg = "no connection (no open or shut completion in an active cell)"
            warnings.warn(f"{where}: {msg}: a pipe without cell links", stacklevel=2)
    cells = np.unique(P["cell"][P["local"] >= 0])
    cd = view.cells(cells, wi.perm_axes)
    if wi.perm_axes == "cell" and view.family in ("U", "M"):
        far = int(np.sum(np.abs(np.diagonal(cd["R"], axis1=1, axis2=2)).min(1) < 0.9))
        if far:
            warnings.warn(
                f"{where}: perm_axes='cell' takes PERMX, PERMY, PERMZ along the cell "
                f"axes closest to x, y, z, an arbitrary choice in {far} cell(s) with an "
                "axis over 25 degrees off; perm_axes='model' does not depend on it",
                stacklevel=2,
            )
    own, ns = np.flatnonzero(P["seg"] >= 0), seg["md0"].size  # in-grid pieces owned
    w, s, ci = P["len"][own], P["seg"][own], np.searchsorted(cells, P["cell"][own])
    with np.errstate(invalid="ignore"):
        for key, prop in (("lam", "lam"), ("rhoc", "hcap")):
            seg[key] = np.bincount(s, w * cd[prop][ci], ns) / np.bincount(s, w, ns)
    args = (P, F, seg, rec, comps, view, cells, cd, diameter, thermal_resistance)
    con, stats = _connections(*args, thermal, wi, where)
    stats = dict(intervals.get("stats", {})) | stats | {"merged_dz": dz}
    length, flag = intervals["md1"] - intervals["md0"], intervals["flag"]
    stats["gap_length"] = float(length[(flag & GAP) > 0].sum())  # between cells
    stats["overlap_length"] = float(length[(flag & OVERLAP) > 0].sum())
    return seg, con, stats


def earth_thermal_props(geometry, earth: EarthProfile) -> tuple[dict, list[int]]:
    """
    Earth properties per segment of a DFM well for SemiAnalyticalWellLateralHeatTransfer,
    so that every piece of path exchanges heat with exactly one model: the numerical
    heat links over the pieces with a heat record, the semi-analytical model over the
    others (L_free; q is linear in L, so CVs with both are split exactly).

    :param geometry: The well's geometry (with a segments table) or segments table.
    :param earth: EarthProfile covering every segment with L_free > 0.
    :return: ({'T', 'K', 'rho', 'c', 'L'} arrays per segment, with L = L_free and T, K,
        rho, c at the mean TVD of the free pieces), and the segments with L_free = 0,
        to pass as perforated_segments; these carry their CV length and the values at
        their node TVD, clamped to the profile, as positive placeholders.
    """
    s = getattr(geometry, "segments", geometry)
    free, top = s["L_free"] > 0, earth.tvd_top[0]
    tvd = np.where(free, s["tvd_free"], np.maximum(s["tvd_node"], top))
    if np.any(tvd < top):
        raise ValueError(f"EarthProfile: free path at TVD {tvd.min()} m above {top} m")
    layer = np.searchsorted(earth.tvd_top, tvd, "right") - 1
    props = {"T": np.array([earth.temperature(z) for z in tvd], dtype=float)}
    props |= {"K": earth.conductivity[layer], "rho": earth.density[layer]}
    props |= {"c": earth.heat_capacity[layer]}
    props["L"] = np.where(free, s["L_free"], s["md1"] - s["md0"])
    return props, [int(i) for i in np.flatnonzero(~free)]


def _epm(P, F, view, traj, segmentation, link_rule, datum_md, node_depth, thermal,
         tubing_id, where):  # fmt: skip
    """
    Nodes of an EPM well and the record of each piece (P['rec'], F['rec'], -1: none).

    Matrix records are per (branch, visit) of an active cell ('cells' and
    'per_segment') or per cell, fracture records per fracture visit or per fracture. A
    node sits at the mid-MD of its record's visit (the home visit when aggregated), a
    fracture node at the mid-MD of its longest open piece. The root (BHP reference) is
    the datum's node, moved to datum_md, else the node of the first piece in (branch,
    MD) order of: a completion in a visit of at least MIN_RECORD with a record, an open
    fracture, any such visit; an aggregated record's node moves to that piece's visit.
    On M meshes, whose wells are chains from their first node, the root is the first
    main-bore node in MD order. Nodes are numbered breadth-first from the root (_tree).

    :return: segments, records {'cell', 'local', 'frac', 'seg'} (matrix records
        first) and merged_dz.
    """
    per_visit = segmentation == "cells" and link_rule == "per_segment"
    vi, V = _visits(P)
    dv = -1  # the datum's visit
    if datum_md is not None:
        on = (P["branch"] == 0) & (P["md0"] <= datum_md) & (datum_md <= P["md1"])
        on = np.flatnonzero(on & (P["local"] >= 0))
        if view.family == "M" or not on.size:
            raise ValueError(
                f"{where}: datum_md {datum_md} m must lie in an active cell of the main "
                "bore (not on M meshes): give a datum inside the grid, use a DFM well, "
                "or obtain the BHP at the datum by post-processing"
            )
        dv = vi[on[-1]]
    act = V["local"] >= 0
    g = _groups(np.arange(act.size) if per_visit else V["cell"], act)
    keep = (np.bincount(g[act], V["perf"][act]) > 0) | thermal
    keep &= np.bincount(g[act], V["len"][act]) >= MIN_RECORD
    if not (keep.any() or F["open"].any()):
        raise ValueError(
            f"{where}: no connection (no open or shut completion in an active cell, "
            "and thermal=False)"
        )
    if dv >= 0:
        keep[g[dv]] = True
    rec_v = _renumber(g, keep)
    P["rec"], nm = rec_v[vi], int(keep.sum())
    home = _home(rec_v, V["len"], V["perf"])  # node visit per matrix record
    fg = _groups(_fracture_visits(F) if per_visit else F["cell"], F["open"])
    F["rec"] = np.where(fg >= 0, nm + fg, -1)
    longest = _home(fg, F["len"], F["open"])  # node piece per fracture record
    rec = {k: np.r_[V[k][home], F[k][longest]] for k in ("cell", "local")}
    rec["frac"] = np.arange(rec["cell"].size) >= nm
    node = {k: np.r_[V[k][home], F[k][longest]] for k in ("branch", "md0", "md1")}
    v = -1  # a visit that the root's node moves to
    if view.family == "M" and segmentation == "cells":
        if np.any(node["branch"] != 0):
            raise NotImplementedError(
                f"{where}: nodes on laterals; EPM trees on M meshes need a tree layout "
                "in add_wells_mpfa (segmentation='single' lumps the laterals)"
            )
        root = int(np.argmin(node["md0"] + node["md1"]))
    elif dv >= 0:
        root, v = rec_v[dv], dv
    else:
        big = V["len"][vi] >= MIN_RECORD
        for t, at in ((P, big & (P["comp"] >= 0)), (F, F["open"]), (P, big), (P, True)):
            hit = np.flatnonzero(at & (t["rec"] >= 0))
            if hit.size:
                break
        root, v = t["rec"][hit[0]], vi[hit[0]] if t is P else -1
    if v >= 0:
        for k in node:
            node[k][root] = V[k][v]
    branch, md0, md1 = node["branch"], node["md0"], node["md1"]
    md = 0.5 * (md0 + md1)
    if dv >= 0:
        md[root] = datum_md
    xyz, fr = _points(traj, branch, md), rec["frac"]
    tvd = np.zeros(md.size)
    tvd[~fr] = view.node_tvd(rec["cell"][~fr], xyz[~fr, 2], node_depth)
    if fr.any():
        ids = rec["cell"][fr]
        if (node_depth or view.node_depth) == "cell":  # the fracture's engine depth
            tvd[fr] = view.fractures(ids)["depth"]
        else:  # the path; fractures (U, M) have no depth residual
            tvd[fr] = view.node_tvd(ids, xyz[fr, 2], node_depth)
    if segmentation == "single":  # one block at the root
        order, outlet, rec["seg"] = np.array([root]), np.array([-1]), 0 * rec["cell"]
    else:
        order, outlet = _tree(branch, md, root, traj)
        rec["seg"] = np.argsort(order)
    P["seg"] = np.where(P["rec"] >= 0, rec["seg"][P["rec"]], -1)
    ns, own = order.size, P["seg"] >= 0
    length = np.bincount(P["seg"][own], P["len"][own], ns)
    seg = {"branch": branch[order], "md0": md0[order], "md1": md1[order]}
    seg |= {"md_node": md[order], "xyz_node": xyz[order], "tvd_node": tvd[order]}
    seg |= {"outlet": outlet, "region": np.zeros(ns, np.uint8), "L_free": np.zeros(ns)}
    seg["tvd_free"] = np.full(ns, np.nan)
    seg["volume"] = np.pi / 4 * tubing_id**2 * np.maximum(length, MIN_NODE_LENGTH)
    if per_visit:
        return seg, rec, 0.0
    v = np.flatnonzero((rec_v >= 0) & (V["perf"] | thermal))  # with inflow or heat
    r = rec_v[v] if segmentation == "cells" else root  # the node of each visit
    return seg, rec, _merged_dz(traj, V, v, xyz[r, 2])


def _dfm(P, F, traj, rules, earth, thermal, tubing_id, where):
    """
    CVs of a DFM well along its main bore (_cv_faces) and the record of each piece;
    splits P and F in place at the CV faces (F with 'one_per_cell' only at the end of
    a top_length carve, else with a column 'unit', the fracture visit of each piece).
    Laterals up to max_lumped_length are lumped on the CV of their kick-off; a chord
    longer than its MD increment raises. Records are per (CV, cell), or per cell on the
    CV of the longest piece of its home visit ('one_per_cell'); fracture records per
    (CV, fracture) for each part of a fracture visit in a CV of at least MIN_RECORD,
    and on the CV of the visit's longest open piece for the shorter parts (a crossing
    cut at a CV face, edge slivers) or, with 'one_per_cell', for the whole fracture.
    Nodes and faces lie on the path (path TVD). Segment 0, the wellhead (control) CV,
    has no record: with top_length its main-bore path is unconnected, in cells and
    fractures; a perforation there otherwise (and on a needle from it) raises, and a
    heat link is dropped with a warning.

    :return: segments, records and merged_dz.
    """
    br, kick = traj.branches, np.zeros(len(traj.branches))  # main-bore kick-off MDs
    for b, branch in enumerate(br):  # parents precede their laterals
        if branch.short_chords().size:
            raise ValueError(
                f"{where}: branch {b} has chords longer than their MD increment, which "
                "a DFM pipe cannot hold (|ΔTVD| > ΔMD); give md=None or a survey"
            )
        length = branch.md[-1] - branch.md[0]
        if b and length > rules.max_lumped_length:
            raise NotImplementedError(
                f"{where}: branch {b} ({branch.name!r}) is {length:g} m long; DFM "
                f"laterals longer than max_lumped_length = {rules.max_lumped_length:g} "
                "m need branched DFM wells"
            )
        kick[b] = kick[branch.parent] if branch.parent > 0 else branch.md[0]
    args = (br[0].md[0], br[0].md[-1], rules, earth, thermal, where)
    faces, entry, exit_ = _cv_faces(P, *args)
    P |= _split(P, {0: faces[1:-1]})
    ncv = faces.size - 1

    def cv_of(t):  # the CV of a piece's mid-MD on the main bore, else of its kick-off
        md = np.where(t["branch"] == 0, 0.5 * (t["md0"] + t["md1"]), kick[t["branch"]])
        return np.minimum(np.searchsorted(faces, md, "right") - 1, ncv - 1)

    cv, carve = cv_of(P), rules.top_length is not None
    ok = (P["local"] >= 0) & ((P["comp"] >= 0) | thermal)
    ok &= ~(carve & (cv == 0) & (P["branch"] == 0))
    vi, V = _visits(P)
    nv, per_cell = vi[-1] + 1, rules.link_rule == "one_per_cell"
    rcv = cv  # the CV of each piece's record
    if per_cell:  # the CV of the longest piece of the cell's home visit
        other = ok & (cv != 0)  # the home avoids segment 0 where the cell has others
        _, ci = np.unique(P["cell"], return_inverse=True)
        use = other | ok & (np.bincount(ci, other)[ci] == 0)
        gv = _groups(V["cell"], np.bincount(vi, P["len"] * ok, nv) > 0)
        vperf = np.bincount(vi, use & (P["comp"] >= 0), nv) > 0
        vuse = np.where(np.bincount(vi, use, nv) > 0, gv, -1)
        is_home = np.zeros(nv, bool)
        is_home[_home(vuse, V["len"], vperf)] = True
        home = _home(np.where(use & is_home[vi], gv[vi], -1), P["len"], use)
        rcv = np.r_[cv[home], -1][gv[vi]]
    g = _groups(rcv * (P["cell"].max() + 1) + P["cell"], ok)
    keep = np.bincount(g[ok], P["len"][ok]) >= MIN_RECORD
    perf = np.bincount(g[ok], P["len"][ok] * (P["comp"][ok] >= 0)) >= MIN_RECORD
    first = _home(g, np.zeros(g.size), ok)  # a piece of each record
    at0 = keep & (rcv[first] == 0)
    if np.any(at0 & perf):
        raise ValueError(
            f"{where}: segment 0 (the wellhead CV) would perforate cell "
            f"{P['cell'][first][at0 & perf][0]}; extend the trajectory above the grid "
            "or set SegmentRules(top_length=...)"
        )
    if at0.any():
        msg = f"{where}: heat links of segment 0 (the wellhead CV) are dropped"
        warnings.warn(msg, stacklevel=3)
    keep &= ~at0
    P["rec"] = _renumber(g, keep)
    first, nm = first[keep], int(keep.sum())
    if carve:  # the carve's main-bore path is unconnected in fractures too
        F |= _split(F, {0: faces[1:2]})
        F["open"] &= (F["branch"] != 0) | (cv_of(F) != 0)
    fv = _groups(F["cell"] if per_cell else _fracture_visits(F), F["open"])
    fhome = np.r_[cv_of(F)[_home(fv, F["len"], F["open"])], -1]  # longest open piece
    fcv = fhome[fv]
    if not per_cell:  # a visit's parts of at least MIN_RECORD in other CVs join those
        F |= _split(F | {"unit": fv}, {0: faces[1:-1]})
        part, o = _groups(F["unit"] * ncv + cv_of(F), F["open"]), F["open"]
        big = np.r_[np.bincount(part[o], F["len"][o]) >= MIN_RECORD, False][part]
        fcv = np.where(big, cv_of(F), fhome[F["unit"]])
    fg = _groups(fcv * (F["cell"].max(initial=0) + 1) + F["cell"], F["open"])
    flong = _home(fg, F["len"], F["open"])
    if np.any(fcv[flong] == 0):
        raise ValueError(f"{where}: segment 0 (the wellhead CV) would cross a fracture")
    F["rec"] = np.where(fg >= 0, nm + fg, -1)
    rec = {k: np.r_[P[k][first], F[k][flong]] for k in ("cell", "local")}
    rec["frac"] = np.arange(nm + flong.size) >= nm
    rec["seg"] = np.r_[rcv[first], fcv[flong]]
    free = np.where(thermal & (P["rec"] >= 0), 0.0, P["len"])  # without a heat link
    L_free = np.bincount(cv, free, ncv)
    zmid, mid = 0.5 * (P["p0"][:, 2] + P["p1"][:, 2]), 0.5 * (P["md0"] + P["md1"])
    cls = np.where(P["local"] >= 0, REGION_GRID, REGION_GAP)
    cls = np.where((mid < entry) | (mid > exit_), REGION_OUTSIDE, cls)
    main = P["len"] * (P["branch"] == 0)  # the class with most of a CV's main bore
    region = np.argmax([np.bincount(cv, main * (cls == c), ncv) for c in range(3)], 0)
    md_node = 0.5 * (faces[:-1] + faces[1:])
    xyz_face, xyz_node = traj.position(faces), traj.position(md_node)
    seg = {"branch": np.zeros(ncv, np.int32), "md0": faces[:-1], "md1": faces[1:]}
    seg |= {"md_node": md_node, "xyz_node": xyz_node, "tvd_node": xyz_node[:, 2]}
    seg |= {"outlet": np.arange(ncv) - 1, "region": region.astype(np.uint8)}
    with np.errstate(invalid="ignore"):  # NaN where no path is free
        tvd_free = np.bincount(cv, free * zmid, ncv) / L_free
    seg |= {"L_free": L_free, "tvd_free": tvd_free}
    seg["volume"] = np.pi / 4 * tubing_id**2 * np.diff(faces)
    seg |= {"md_face": faces, "xyz_face": xyz_face, "tvd_face": xyz_face[:, 2]}
    P["seg"] = np.where(P["local"] >= 0, cv, -1)
    if not per_cell:  # else: the visits with a record piece and the CV of their record
        return seg, rec, 0.0
    v = np.flatnonzero(np.bincount(vi, P["rec"] >= 0, nv) > 0)
    r = P["rec"][_home(np.where(P["rec"] >= 0, vi, -1), P["len"], P["rec"] >= 0)]
    return seg, rec, _merged_dz(traj, V, v, xyz_node[rec["seg"][r], 2])


def _connections(P, F, seg, rec, comps, view, cells, cd, diameter, resistance,
                 thermal, wi, where):  # fmt: skip
    """
    Connections of the records: per completion group (branch, completion) of a record
    the CF of its perforated pieces (projection, radial or fracture), and, with
    thermal, the WID of all its pieces per (branch, completion or none); a record sums
    multiplier·CF over its open groups (cf) and over all (cf_open), and its WIDs. The
    QA columns rw, skin and resistance are length-weighted over the record's pieces
    under a completion, or over all where it has none.

    :return: connections ordered by (segment, local), and stats.
    """
    n, frac, mat = rec["cell"].size, rec["frac"], ~rec["frac"]
    c = comps + [Completion(-np.inf, np.inf)]  # comp -1: the well's defaults
    pick = lambda v, default: default if v is None else v
    rw = np.array([pick(x.diameter, diameter) for x in c]) / 2
    skin, mult = np.array([x.skin for x in c]), np.array([x.multiplier for x in c])
    res = np.array([pick(x.thermal_resistance, resistance) for x in c], dtype=float)
    radial = "k_r" in cd
    R, k = np.tile(np.eye(3), (n, 1, 1)), np.zeros((n, 3, 3))
    D, depth, lam, ntg = np.full((n, 3), np.nan), np.zeros(n), np.zeros(n), np.ones(n)
    rc, r_c = np.searchsorted(cells, rec["cell"][mat]), np.full(n, np.nan)
    if radial:
        k[mat], r_c[mat] = cd["k_r"][rc, None, None] * np.eye(3), cd["r_c"][rc]
    else:
        R[mat], D[mat], k[mat] = cd["R"][rc], cd["D"][rc], cd["k"][rc]
    depth[mat], lam[mat] = cd["depth"][rc], cd["lam"][rc]
    if wi.ntg is not None:
        ntg[mat] = np.asarray(wi.ntg, dtype=float)[rec["cell"][mat]]
    if frac.any():
        fd = view.fractures(rec["cell"][frac])
        R[frac], D[frac], k[frac], depth[frac] = fd["R"], fd["D"], fd["k"], fd["depth"]
    rows = [(t, np.flatnonzero(t["rec"] >= 0)) for t in (P, F)]
    get = lambda key: np.concatenate([t[key][i] for t, i in rows])
    r, b, comp, length, is_open = map(get, ("rec", "branch", "comp", "len", "open"))
    dP = np.einsum("nij,nj->ni", R[r], get("p1") - get("p0"))
    Lp, Lk = np.abs(dP), projection_lengths(dP, k[r])  # for QA and WIDs; for CFs
    if radial:  # the QA lengths of radial records: the MD along the axis
        Lp = length[:, None] * [0.0, 0.0, 1.0]
    labels = lambda rg: np.char.add(f"{where}, cell ", rec["cell"][rg].astype(str))
    perf = comp >= 0  # matrix pieces under a completion, open fracture pieces
    g, gr, gc = _group_rows(r, b, comp, perf)
    Lg, lg = _sums(g, Lk, perf, gr.size), np.bincount(g[perf], length[perf], gr.size)
    if radial:
        kr = k[gr, 0, 0]
        cf_g = radial_cf(lg, kr, r_c[gr], rw[gc], skin[gc], wi.darcy, labels(gr))
        kh_g, ncl_g = kr * lg, np.zeros(gr.size)
        r0_g = np.c_[np.full((gr.size, 2), np.nan), r_c[gr]]
    else:
        args = (rw[gc], skin[gc], ntg[gr], wi.ntg_in_r0, wi.darcy, labels(gr))
        cf_g, kh_g, r0_g, ncl_g = projection_cf(Lg, k[gr], D[gr], *args)
    if wi.fracture_cf is not None:  # the CF of a fracture contact, shared by length
        u = F.get("unit", F["rec"])[F["rec"] >= 0]  # a DFM visit, else the record
        f, piece = frac[r], np.zeros(r.size)  # a piece's share of its contact
        piece[f] = length[f] / np.bincount(u, length[f])[u]
        share = np.bincount(g[perf], piece[perf], gr.size)
        cf_g = np.where(frac[gr], wi.fracture_cf * share, cf_g)
    w, opened = mult[gc] * cf_g, np.array([x.open for x in c])[gc]
    con = {"segment": rec["seg"], "cell": rec["cell"], "local": rec["local"]}
    kind = np.where(np.bincount(r, perf, n) > 0, SHUT, HEAT)
    kind = np.where(np.bincount(r, is_open, n) > 0, FLOW, kind)
    con["kind"] = np.where(frac, FRACTURE, kind).astype(np.uint8)
    con |= {"L": _sums(r, Lp, is_open, n), "L_th": _sums(r, Lp, ~frac[r], n)}
    con |= {"R": R, "D": D, "k": k}
    cov = np.where(np.bincount(r, length * perf, n)[r] > 0, length * perf, length)
    for key, v in (("rw", rw), ("skin", skin), ("resistance", res)):
        con[key] = np.bincount(r, cov * v[comp], n) / np.bincount(r, cov, n)
    con |= {"cf": np.bincount(gr, w * opened, n), "cf_open": np.bincount(gr, w, n)}
    bare = np.bincount(gr, cf_g * opened, n)  # the CF before the multipliers
    zero = int(np.sum((con["kind"] == FLOW) & (bare == 0)))
    con["kh"], con["r0"] = np.bincount(gr, kh_g, n), np.full((n, 3), np.nan)
    np.fmax.at(con["r0"], gr, r0_g)  # the largest over the record's groups
    con["n_clamped"] = np.bincount(gr, ncl_g, n).astype(np.uint8)
    con["wid"] = np.zeros(n)
    if thermal:  # per (branch, completion or none) over all matrix pieces
        h = ~frac[r]
        g, gr, gc = _group_rows(r, b, comp, h)
        if radial:
            lt = np.bincount(g[h], length[h], gr.size)
            wid_g = radial_wid(lt, r_c[gr], rw[gc], lam[gr], res[gc], labels(gr))
        else:
            Lt = _sums(g, Lp, h, gr.size)
            wid_g = thermal_wid(Lt, D[gr], rw[gc], lam[gr], res[gc])
        con["wid"] = np.bincount(gr, wid_g, n)
    con |= {"depth_cell": depth, "depth_node": seg["tvd_node"][rec["seg"]]}
    if zero:
        warnings.warn(
            f"{where}: {zero} perforated cell(s) without permeability across the well "
            "keep their records with WI = 0",
            stacklevel=3,
        )
    order = np.lexsort((con["local"], con["segment"]))
    con = {key: v[order] for key, v in con.items()}
    stats = {"n_clamped": int(con["n_clamped"].sum()), "n_zero_cf": zero}
    return con, stats | {"n_collapsed": int(cd.get("n_collapsed", 0))}


def _completions(completions, trajectory, where):
    """Completions sorted by branch and MD and checked; None: open hole per branch."""
    n = len(trajectory.branches)
    if completions is None:
        return [Completion(-np.inf, np.inf, b) for b in range(n)]
    comps = sorted(completions, key=lambda c: (c.branch, c.md_top))
    for c in comps:
        if not 0 <= c.branch < n:
            raise ValueError(f"{where}: {c} is on no branch of the trajectory")
    for a, b in zip(comps[:-1], comps[1:], strict=True):
        if b.branch == a.branch and b.md_top < a.md_bottom:
            raise ValueError(f"{where}: completions {a} and {b} overlap")
    return comps


def _split(t, cuts):
    """Pieces of a table (branch, md0, md1, p0, p1 and per-row columns) cut at the
    MDs cuts[branch] strictly inside them, with the points by MD fraction (pieces are
    straight; a cut gives both pieces the same point), and their MD lengths 'len'."""
    rows, at = [np.zeros(0, int)], [np.zeros(0)]
    for b, c in cuts.items():
        r = np.flatnonzero(t["branch"] == b)
        lo = np.searchsorted(c, t["md0"][r], "right")
        n = np.searchsorted(c, t["md1"][r], "left") - lo
        rows.append(np.repeat(r, n))
        at.append(c[np.repeat(lo - np.cumsum(n) + n, n) + np.arange(n.sum())])
    owner = np.concatenate([np.arange(t["md0"].size), *rows])
    at = np.concatenate(at)
    md0, md1 = np.r_[t["md0"], at], np.r_[t["md1"], at]
    o0, o1 = np.lexsort((md0, owner)), np.lexsort((md1, owner))
    i = owner[o0]
    out = {k: v[i] for k, v in t.items()} | {"md0": md0[o0], "md1": md1[o1]}
    a, z, m0, m1 = t["p0"][i], t["p1"][i], t["md0"][i], t["md1"][i]
    for key, m in (("p0", out["md0"]), ("p1", out["md1"])):
        f = ((m - m0) / (m1 - m0))[:, None]
        out[key] = np.where(f == 1, z, a + f * (z - a))
    out["len"] = out["md1"] - out["md0"]
    return out


def _runs(*keys):
    """Run index (0, 1, ...) of each row; a run ends where any key changes."""
    new = np.zeros(len(keys[0]), bool)
    new[:1] = True
    for k in keys:
        new[1:] |= k[1:] != k[:-1]
    return np.cumsum(new) - 1


def _fracture_visits(F, *keys):
    """Visit index of each fracture piece: runs of MD-contiguous pieces of a branch in
    one fracture (so that a fracture crossed twice has two visits), in MD order per
    fracture, as pieces of other fractures can lie between them in trace order; per-piece
    keys split them further (e.g. into stretches of one completion state)."""
    o = np.lexsort((F["md0"], F["cell"], F["branch"]))
    gap = np.r_[False, F["md0"][o][1:] > F["md1"][o][:-1] + 1e-9]
    v = np.empty(o.size, int)
    v[o] = _runs(F["branch"][o], F["cell"][o], np.cumsum(gap), *(k[o] for k in keys))
    return v


def _visits(t):
    """Visits of a pieces table (runs of pieces of one branch in one cell): the visit
    of each piece, and per visit its branch, cell, local, md0, md1, len and perf (a
    completion covers some of it)."""
    vi = _runs(t["branch"], t["cell"])
    ids = np.arange(vi[-1] + 1 if vi.size else 0)
    first, last = np.searchsorted(vi, ids), np.searchsorted(vi, ids, "right") - 1
    V = {k: t[k][first] for k in ("branch", "cell", "local", "md0")}
    V |= {"md1": t["md1"][last], "len": np.bincount(vi, t["len"], ids.size)}
    V["perf"] = np.bincount(vi, t["comp"] >= 0, ids.size) > 0
    return vi, V


def _groups(key, mask):
    """Group of each row with mask, 0, 1, ... in the order of its key; -1 elsewhere."""
    g = np.full(len(key), -1)
    g[mask] = np.unique(key[mask], return_inverse=True)[1]
    return g


def _renumber(g, keep):
    """Rank of each row's group among the kept groups, -1 for none (or group -1)."""
    return np.r_[np.cumsum(keep) - 1, -1][np.where(np.r_[keep, False][g], g, -1)]


def _home(group, length, prefer):
    """Per group (in order) its first row by: prefer true, the greatest length, the
    smallest index; rows of group -1 take no part."""
    o = np.lexsort((np.arange(group.size), -length, ~prefer, group))
    o = o[group[o] >= 0]
    return o[np.unique(group[o], return_index=True)[1]]


def _group_rows(r, b, comp, mask):
    """Completion groups (record, branch, completion) of the rows with mask: the group
    of each row (-1 elsewhere), and per group its record and completion."""
    g, key = np.full(r.size, -1), np.stack([r, b, comp], axis=1)[mask]
    if not key.size:
        return g, np.zeros(0, int), np.zeros(0, int)
    u, inv = np.unique(key, axis=0, return_inverse=True)
    g[mask] = inv.ravel()
    return g, u[:, 0], u[:, 2]


def _sums(g, v, mask, n):
    """Sums per group 0, ..., n - 1 of the rows of v (m, 3) with mask."""
    out = np.zeros((n, 3))
    np.add.at(out, g[mask], v[mask])
    return out


def _points(trajectory, branch, md):
    """Points of the trajectory at the MDs on the branches."""
    out = np.zeros((md.size, 3))
    for b in np.unique(branch):
        out[branch == b] = trajectory.position(md[branch == b], int(b))
    return out


def _merged_dz(trajectory, V, v, z_node):
    """Largest TVD offset of the mid-MDs of the visits v from the nodes they attach to."""
    md = 0.5 * (V["md0"][v] + V["md1"][v])
    z = _points(trajectory, V["branch"][v], md)[:, 2]
    return float(np.abs(z - z_node).max(initial=0.0))


def _tree(branch, md, root, trajectory):
    """Breadth-first order of EPM nodes from the root and the outlet row of each row
    (-1 for the root). Consecutive nodes of a branch in MD order are linked, and the
    first node of a lateral to its parent's node with the largest MD up to the
    kick-off, else the parent's first node; a parent without nodes passes on to its own
    parent at its kick-off, and a lateral without such an ancestor links to the root
    unless the root is on it or on one of its descendants (which link it already)."""
    rank = np.argsort(np.lexsort((md, branch)))  # place in (branch, MD) order
    anc, p = set(), int(branch[root])  # the root's branch and its ancestors
    while p >= 0:
        anc.add(p)
        p = trajectory.branches[p].parent
    nodes, links = {}, [[] for _ in md]
    for i in np.argsort(rank):
        nodes.setdefault(int(branch[i]), []).append(int(i))
    for b, ids in nodes.items():  # link the chain of a branch, from where it attaches
        p, m = trajectory.branches[b].parent, trajectory.branches[b].md[0]
        while p >= 0 and p not in nodes:
            p, m = trajectory.branches[p].parent, trajectory.branches[p].md[0]
        if p >= 0:
            j = np.searchsorted(md[nodes[p]], m, "right") - 1
            ids = [nodes[p][max(j, 0)], *ids]
        elif b not in anc:
            ids = [root, *ids]
        for i, j in zip(ids, ids[1:], strict=False):
            links[i].append(j)
            links[j].append(i)
    order, up = [root], {root: -1}
    for i in order:  # breadth first; the list grows while it is walked
        for j in sorted(links[i], key=rank.__getitem__):
            if j not in up:
                up[j] = i
                order.append(j)
    row = {i: k for k, i in enumerate(order)} | {-1: -1}
    return np.array(order), np.array([row[up[i]] for i in order])


def _cv_faces(P, start, end, rules, earth, thermal, where):
    """
    Faces of the DFM CVs along the main bore from start to end: one CV per visit of an
    active cell and per stretch without one between them; tubing before the grid entry
    and after the grid exit graded from the length of the adjacent visit (_graded);
    faces at the required MDs (the grid entry, rules.required_md, start + top_length,
    and every crossing of an earth layer top by the path without heat links: outside
    active cells, with thermal=False also inside them except in the top_length carve);
    then longer CVs split into equal parts, shorter ones merged (_merge), and a lone CV
    halved (a Pipe needs two segments).

    :return: The faces, and the grid entry and exit MDs (end and start without cells).
    """
    q = np.flatnonzero(P["branch"] == 0)
    act = P["local"][q] >= 0
    run = _runs(np.where(act, _runs(P["cell"][q]), -1))  # visits and stretches
    faces = np.r_[P["md0"][q][np.searchsorted(run, np.arange(run[-1] + 1))], end]
    length = np.diff(faces)
    visits = length[np.unique(run[act])]
    required = [start, end] + [m for m in rules.required_md if start < m < end]
    entry, exit_ = end, start
    if act.any():
        r0, r1 = run[act][0], run[act][-1]
        entry, exit_ = faces[r0], faces[r1 + 1]
        above = entry - _graded(entry - start, length[r0], rules.max_length)[::-1]
        below = exit_ + _graded(end - exit_, length[r1], rules.max_length)
        faces = np.r_[start, above, faces[r0 : r1 + 2], below, end]
        required.append(entry)
    if (top := rules.top_length) is not None:
        if not (0 < top < length[0] and top <= rules.max_length):
            raise ValueError(
                f"{where}: top_length must lie in (0, {length[0]:g}) m, the first piece, "
                "and not exceed max_length"
            )
        required.append(start + top)
    if earth is not None:  # every crossing of a layer top (once at a station on it)
        free = q[~act] if thermal else q  # the pieces without heat links
        z0, z1 = P["p0"][free, 2][:, None], P["p1"][free, 2][:, None]
        tops = earth.tvd_top
        cross = (np.minimum(z0, z1) <= tops) & (tops < np.maximum(z0, z1))
        with np.errstate(divide="ignore", invalid="ignore"):
            f = (tops - z0) / (z1 - z0)
        md = P["md0"][free, None] + f * P["len"][free, None]
        cross &= (P["local"][free, None] < 0) | (md >= start + (top or 0))  # 1 carve CV
        required += list(md[cross])
    f = np.clip(np.r_[faces, required], start, end)
    req = np.r_[np.zeros(faces.size, bool), np.ones(len(required), bool)]
    o = np.argsort(f, kind="stable")
    new = np.r_[True, np.diff(f[o]) > 1e-9]  # faces within 1 nm are one face
    f, req = f[o][new], np.bincount(np.cumsum(new) - 1, req[o]) > 0
    n = np.maximum(np.ceil(np.diff(f) / rules.max_length), 1).astype(int)
    k = np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n)  # part of the split CV
    f = np.r_[np.repeat(f[:-1], n) + k * np.repeat(np.diff(f) / n, n), end]
    req = np.r_[np.repeat(req[:-1], n) & (k == 0), True]
    if (min_length := rules.min_length) is None:  # split parts exceed max_length / 2
        min_length = max(0.5, 0.25 * np.median(visits)) if visits.size else 0.5
        min_length = min(min_length, rules.max_length / 2)
    f = f[_merge(f, req, min_length)]
    return (f if f.size > 2 else np.linspace(start, end, 3)), entry, exit_


def _graded(length, first, longest):
    """Interior faces, as distances from the grid, of the tubing CVs over a stretch of
    the given length: CV k = 1, 2, ... from the grid is first·2^k long, at most
    longest, and the last one takes the remainder, which joins its neighbour when it is
    shorter than half its graded length."""
    faces, at, step = [], 0.0, first
    while length - at > (step := min(2 * step, longest)):
        at += step
        faces.append(at)
    if faces and length - at < step / 2:
        faces.pop()
    return np.array(faces)


def _merge(faces, required, min_length):
    """Indices of the faces kept when CVs shorter than min_length merge, greedily in MD
    order and never across a required face: consecutive short CVs join until their sum
    reaches min_length; a short remainder joins the previous CV, or the next one at the
    start of a stretch between required faces."""
    kept, rest = [0], False  # rest: the CVs after kept[-1] are a short remainder
    for j in range(1, faces.size):
        short = faces[j] - faces[j - 1] < min_length
        if rest and not short and not required[kept[-1]]:
            kept[-1] = j - 1  # the remainder joins the previous CV
        rest = short and faces[j] - faces[kept[-1]] < min_length
        if not rest or required[j]:
            if rest and not required[kept[-1]]:
                kept.pop()  # a remainder at the end of a stretch joins the previous CV
            kept.append(j)
            rest = False
    return np.array(kept)
