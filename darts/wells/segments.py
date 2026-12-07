"""
Build the segments and reservoir connections of wells along arbitrary trajectories.

``well_segments()`` builds the segments and connections tables of one well, dicts of
numpy arrays, from its trace. ``earth_thermal_props()`` returns the earth properties of
drift-flux-model (DFM) segments for the semi-analytical heat-transfer model.

Lengths are in m, permeabilities in mD, connection factors (CFs) in m³·cP/(day·bar),
heat-transfer indices (WIDs) in m and thermal conductivities λ in kJ/(m·day·K).
``EarthProfile`` and ``earth_thermal_props()`` use SI units.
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
REGION_GRID, REGION_OUTSIDE, REGION_GAP = 0, 1, 2  # where most of a DFM CV lies
# [m] shortest path of a matrix connection in its cell, and shortest perforating stretch
# of a visit under open, or under shut, completions; longer than MD round-off at faces
MIN_RECORD = 1e-3
# shortest perforating stretch of a fracture visit per metre of aperture; it exceeds the
# slivers that a completion end cuts where the tracer's pushed-out prism edges overlap
MIN_FRACTURE = 1e-3
MIN_NODE_LENGTH = 0.5  # [m] least length used for the volume of an EPM node
_PIECE = ("branch", "md0", "md1", "p0", "p1", "cell", "local")


@dataclass(frozen=True)
class Completion:
    """
    Completion interval: a measured-depth (MD) range on one branch of the well.

    An open completion connects the well to the active cells and fractures on its path.
    A shut one connects only the cells and adds its connection factor (CF) only to
    ``cf_open``, for reopening with ``set_connection_factors()``. A connection under
    shut completions only is ``SHUT``, with well index (WI) 0. Completions on one branch
    must not overlap.

    :param md_top: MD of the top of the interval [m].
    :param md_bottom: MD of the bottom of the interval [m].
    :param branch: Branch index, 0 for the main bore.
    :param diameter: Borehole diameter [m] for the CF and the heat-transfer index (WID).
        ``None`` uses the well's ``diameter``.
    :param skin: Skin factor of the CF.
    :param open: ``True`` for an open completion, ``False`` for a shut one.
    :param multiplier: Factor that multiplies the CF of this completion in each cell.
    :param thermal_resistance: Series thermal resistance R' of casing and cement per
        unit length [m·day·K/kJ]. ``None`` uses the well's ``thermal_resistance``.
    :raises ValueError: If ``md_top >= md_bottom``, ``diameter <= 0``,
        ``multiplier < 0`` or ``thermal_resistance < 0``.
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
    Rules for building the control volumes (CVs) of DFM wells and for assigning
    connections to segments. ``link_rule`` applies to DFM wells and to EPM wells with
    ``segmentation='cells'``, the other fields to DFM wells only.

    :param min_length: Shortest CV length [m]; shorter CVs merge with their neighbours.
        ``None`` uses 0.25 times the median length of the main bore's active cell
        visits, at least 0.5 m and at most ``max_length / 2``, which keeps split CVs
        from merging again.
    :param max_length: Longest CV length [m]; longer CVs are split into equal parts.
        Tubing CVs outside the grid double in length away from it, up to this length.
    :param top_length: Length [m] of segment 0, the wellhead CV, cut from the start of
        the main bore, or less if another CV face comes first. Segment 0 has no
        connections, so set this if the path starts in a cell. It must be positive, at
        most ``max_length``, and shorter than the main bore's first cell visit or
        stretch outside active cells. ``None`` cuts nothing.
    :param max_lumped_length: Longest lateral [m], which is lumped onto the CV holding
        its kick-off from the main bore. Longer laterals raise ``NotImplementedError``.
    :param required_md: Measured depths [m] on the main bore where a CV face must lie,
        for example at casing shoes or lithology tops. CVs never merge across them.
    :param link_rule: ``'per_segment'`` creates one connection per segment and cell or
        fracture, which in an EPM well is one per cell or fracture visit.
        ``'one_per_cell'`` creates one per cell or fracture for the whole well, as
        ECLIPSE does. A cell's connection lies on the node of its home visit, its
        longest visit under a completion, else its longest visit; in a DFM well, on the
        CV with the longest piece of that visit, avoiding segment 0 if possible. A
        fracture's connection lies on the segment of its longest open piece.
    :raises ValueError: If ``max_length <= 0`` or ``link_rule`` is not one of these.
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
    Layered rock, in the SI units of ``SemiAnalyticalWellLateralHeatTransfer``, that
    exchanges heat with a DFM well where the well has no heat connections to cells, for
    example outside the grid.

    :param tvd_top: True vertical depths (TVDs) of the layer tops [m], increasing. Each
        layer reaches down to the next top, the last one without limit.
    :param conductivity: Thermal conductivity of each layer [W/(m·K)].
    :param density: Density of each layer [kg/m³].
    :param heat_capacity: Specific heat capacity of each layer [J/(kg·K)].
    :param temperature: Function that returns the earth temperature [K] at a TVD [m],
        for example the one that sets the initial temperature of the reservoir.
    :raises ValueError: If the four arrays differ in length or the tops do not increase.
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
    Build the segments and reservoir connections of one well from its trace.

    An equivalent-porous-medium (EPM) well gets one node per connection, linked into a
    tree whose root is the bottom-hole pressure (BHP) reference, or with
    ``segmentation='single'`` one body block. A drift-flux-model (DFM) well gets a chain
    of control volumes (CVs) along its main bore. Its segment 0, the wellhead CV, has no
    connections, and a heat connection there is dropped with a warning. A DFM well can
    have no connections; then a non-empty list of completions gives a warning.

    A connection (engine perforation record) links a segment to an active cell where the
    segment has at least ``MIN_RECORD`` (1 mm) of path in that cell under completions,
    or of any path there with ``thermal=True``, or to a fracture that the path crosses
    under an open completion. An EPM well also connects its root to the cell at
    ``datum_md``. A stretch of a cell visit under open completions, or under shut ones,
    does not perforate the cell if it is shorter than ``MIN_RECORD``, nor does a stretch
    of a fracture visit shorter than ``MIN_FRACTURE`` (1e-3) times the aperture.

    :param intervals: Trace of the well from ``view.trace(trajectory, node_depth)``, one
        row per piece of the path in one cell or in none.
    :param view: Mesh view of the reservoir from ``mesh_view(reservoir)``.
    :param trajectory: The traced ``Trajectory``.
    :param completions: List of ``Completion``. ``None`` treats every branch as open
        hole, and an empty list adds no perforations.
    :param model: ``'epm'`` or ``'dfm'``.
    :param segmentation: EPM segmentation, ``'cells'`` (one node per connection) or
        ``'single'`` (one body block).
    :param diameter: Default borehole diameter [m], which a completion can override.
    :param tubing_id: Tubing inner diameter [m], which sets the segment volumes.
    :param datum_md: Measured depth (MD) [m] of the BHP reference of an EPM well, on the
        main bore inside an active cell; not on M meshes. The root node moves there.
        ``None`` puts the root at the node of the first visit under a completion, in
        branch and MD order, else of the first open fracture, else of the first
        connected visit; on M meshes with ``segmentation='cells'``, at the first
        main-bore node.
    :param node_depth: Depth of EPM nodes. ``'path'`` takes the true vertical depth
        (TVD) of the path, plus the cell's depth residual on S grids, ``'cell'`` the
        cell's depth, and ``None`` the view's default. A DFM well takes only ``'path'``
        or ``None``.
    :param thermal: Add heat connections along all the path in active cells.
    :param thermal_resistance: Default series thermal resistance R' [m·day·K/kJ], which
        a completion can override.
    :param earth: ``EarthProfile`` of a DFM well, or ``None``. Its layer tops become CV
        faces where the main bore crosses them without heat connections: outside active
        cells and, with ``thermal=False``, inside them past ``rules.top_length``.
    :param wi: ``WIOptions`` for the connection factors; ``None`` uses the defaults.
    :param rules: ``SegmentRules`` for CVs and connections; ``None`` uses the defaults.
    :param fractures: Connect fractures that open completions cross (U and M meshes).
    :param name: Well name for messages.
    :return: ``(segments, connections, stats)``. ``segments`` has one row per segment,
        each after its outlet, with the columns:

        - ``branch``, ``md0``, ``md1``: branch and MD range [m] of the EPM node's cell
          visit or fracture piece, or of the DFM CV.
        - ``md_node``, ``xyz_node``, ``tvd_node``: MD, point and TVD [m] of the node, in
          the middle of the range or at ``datum_md``; the TVD in the engine depth frame.
        - ``outlet``: row of the next segment towards the wellhead, -1 for the root.
        - ``region``: DFM only, where most of the CV's main bore lies: ``REGION_GRID``
          in active cells, ``REGION_OUTSIDE`` before the first or after the last one,
          ``REGION_GAP`` between them.
        - ``L_free``, ``tvd_free``: DFM only, length and mean TVD [m] of the CV's path
          without heat connections, lumped laterals included; NaN TVD without such path.
        - ``volume`` [m³]: π/4·``tubing_id``² times the CV length, or for an EPM node
          times its connections' matrix path, at least ``MIN_NODE_LENGTH`` (0.5 m).
        - ``lam``, ``rhoc``: length-weighted (1 - φ)λ [kJ/(m·day·K)] and heat capacity
          [kJ/(m³·K)] of the active cells on the segment's path, NaN without such cells.
        - ``md_face``, ``xyz_face``, ``tvd_face``: DFM only, MDs, points and TVDs [m] of
          the CV faces.

        ``connections`` has one row per connection, sorted by segment and engine cell:

        - ``segment``, ``cell``, ``local``: row in ``segments``, and trace id and engine
          id of the cell or fracture.
        - ``kind``: ``FLOW`` if some of the path is under an open completion, ``SHUT``
          if under shut completions only, ``HEAT`` if under none, else ``FRACTURE``.
          ``SHUT`` and ``HEAT`` connections have a well index (WI) of 0.
        - ``L``, ``L_th``: lengths [m] along the three cell axes of the path under open
          completions, and of all the path in matrix cells.
        - ``R``, ``D``, ``k``: frame of the cell or fracture with its axes as rows,
          sizes [m] along these axes, and permeability tensor [mD] in that frame.
        - ``rw``, ``skin``, ``resistance``: well radius [m], skin and R' [m·day·K/kJ],
          weighted by length over the path under completions, else over all the path.
        - ``cf``: connection factor (CF) [m³·cP/(day·bar)] that the engine uses as WI,
          the sum of multiplier × CF over the open completions. ``cf_open`` is the same
          sum over open and shut completions, used to reopen shut ones.
        - ``kh``, ``r0``, ``n_clamped``: permeability-thickness [mD·m], largest Peaceman
          radius on each cell axis [m] or NaN without permeability, and the number of
          radii raised to 1.1 times the well radius.
        - ``wid``: heat-transfer index (WID) [m] of all the path in matrix cells, 0
          without ``thermal``.
        - ``depth_cell``, ``depth_node``: engine depth of the cell or fracture, and TVD
          of the node [m].

        ``stats`` holds ``intervals['stats']`` and the counts ``n_clamped`` (raised
        radii), ``n_zero_cf`` (``FLOW`` connections with a CF of 0 because the cell has
        no permeability across the well, which cause a warning) and ``n_collapsed``
        (cells without a frame or with zero volume). ``merged_dz`` is the largest TVD
        difference [m] between the middle of a visit with inflow or heat and the node of
        its connection, with ``'single'`` or ``'one_per_cell'``; else 0. ``gap_length``
        and ``overlap_length`` are the trace lengths [m] in gaps between cells and in
        overlapping cells.
    :raises ValueError: If an option is invalid, completions overlap or lie on a missing
        branch, ``datum_md`` is on an M mesh or outside the active cells of the main
        bore, an EPM well has no connection, a DFM branch has a chord longer than its MD
        increment, segment 0 would perforate a cell or cross a fracture,
        ``rules.top_length`` is out of range, or a CF or WID of a cell cannot be
        computed: its permeability tensor is invalid, ln(r0/rw) + skin <= 0, or on a
        radial grid the borehole radius reaches the ring-0 cell centres.
    :raises NotImplementedError: For DFM or thermal wells on M meshes, EPM nodes on
        laterals on M meshes, and DFM laterals longer than ``rules.max_lumped_length``.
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
    cuts = {}  # completion ends per branch; infinite open-hole ends cut nothing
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
    opened = np.array([c.open for c in comps] + [False])  # comp -1 is no completion
    state = lambda t: (t["comp"] >= 0) * (1 + opened[t["comp"]])  # none, shut, open
    run = _runs(P["branch"], P["cell"], state(P))  # stretches of a visit in one state
    P["comp"][np.bincount(run, P["len"])[run] < MIN_RECORD] = -1
    if F["len"].size:  # likewise for fracture visits, relative to the aperture
        ids, i = np.unique(F["cell"], return_inverse=True)
        floor = MIN_FRACTURE * view.fractures(ids)["aperture"][i]
        run = _fracture_visits(F, state(F))
        F["comp"][np.bincount(run, F["len"])[run] < floor] = -1
    P["open"], F["open"] = opened[P["comp"]], opened[F["comp"]]
    if model == "epm":  # _epm and _dfm modify P and F in place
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
    own, ns = np.flatnonzero(P["seg"] >= 0), seg["md0"].size  # pieces with a segment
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
    Return the earth properties of each segment of a DFM well for
    ``SemiAnalyticalWellLateralHeatTransfer``.

    Pieces of the path with a heat connection to a cell exchange heat through that
    connection, and the semi-analytical model covers the rest, the free path. The
    model's heat flow is proportional to the length ``L`` it gets, so ``L = L_free``
    splits a CV with both kinds of pieces exactly.

    :param geometry: ``WellGeometry`` of a DFM well, or its segments table.
    :param earth: ``EarthProfile`` that covers every segment with free path.
    :return: ``(props, linked)``. ``props`` holds one value per segment of the
        temperature ``'T'`` [K], conductivity ``'K'`` [W/(m·K)], density ``'rho'``
        [kg/m³] and heat capacity ``'c'`` [J/(kg·K)] at the mean TVD of the free path,
        and the length ``'L'`` = ``L_free`` [m]. ``linked`` lists the segments without
        free path, to pass as ``perforated_segments``; their ``props`` are positive
        placeholders: the CV length, and the values at the node TVD or the profile top,
        whichever is deeper.
    :raises ValueError: If a segment's free path has its mean TVD above the profile.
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
    Build the nodes and connections of an EPM well, and add to ``P`` and ``F`` the
    connection ``rec`` of each piece and to ``P`` its segment row ``seg`` (-1 for none).
    Return the segments table, the connections as arrays ``cell``, ``local``, ``frac``
    and ``seg``, matrix connections first, and ``merged_dz``.
    """
    per_visit = segmentation == "cells" and link_rule == "per_segment"
    vi, V = _visits(P)
    dv = -1  # the visit at datum_md, -1 for none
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
    home = _home(rec_v, V["len"], V["perf"])  # node visit of each matrix connection
    fg = _groups(_fracture_visits(F) if per_visit else F["cell"], F["open"])
    F["rec"] = np.where(fg >= 0, nm + fg, -1)
    longest = _home(fg, F["len"], F["open"])  # node piece of each fracture connection
    rec = {k: np.r_[V[k][home], F[k][longest]] for k in ("cell", "local")}
    rec["frac"] = np.arange(rec["cell"].size) >= nm
    node = {k: np.r_[V[k][home], F[k][longest]] for k in ("branch", "md0", "md1")}
    v = -1  # the visit that the root node moves to, -1 for none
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
        else:  # the path TVD; fractures lie on U and M meshes, without depth residual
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
    Build the CVs and connections of a DFM well from its matrix pieces ``P`` and
    fracture pieces ``F``, and return them as ``_epm()`` does. Split ``P`` at the CV
    faces and add the columns ``rec``, the connection of each piece, and ``seg``, the CV
    of each piece in an active cell. Add ``rec`` to ``F``, which may be split at CV
    faces; with ``'per_segment'``, ``F`` gets the column ``unit``, the open fracture
    visit of each piece. A part of such a visit in one CV connects there if it is at
    least ``MIN_RECORD`` long, else in the CV of the visit's longest open piece.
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

    def cv_of(t):  # the CV at a main-bore piece's mid-MD or a lateral's kick-off MD
        md = np.where(t["branch"] == 0, 0.5 * (t["md0"] + t["md1"]), kick[t["branch"]])
        return np.minimum(np.searchsorted(faces, md, "right") - 1, ncv - 1)

    cv, carve = cv_of(P), rules.top_length is not None
    ok = (P["local"] >= 0) & ((P["comp"] >= 0) | thermal)
    ok &= ~(carve & (cv == 0) & (P["branch"] == 0))
    vi, V = _visits(P)
    nv, per_cell = vi[-1] + 1, rules.link_rule == "one_per_cell"
    rcv = cv  # the CV of each piece's connection
    if per_cell:  # the CV of the longest piece of the cell's home visit
        other = ok & (cv != 0)  # avoid segment 0 if the cell has pieces in other CVs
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
    first = _home(g, np.zeros(g.size), ok)  # one piece of each connection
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
    if carve:  # the main bore in segment 0 connects to no fractures either
        F |= _split(F, {0: faces[1:2]})
        F["open"] &= (F["branch"] != 0) | (cv_of(F) != 0)
    fv = _groups(F["cell"] if per_cell else _fracture_visits(F), F["open"])
    fhome = np.r_[cv_of(F)[_home(fv, F["len"], F["open"])], -1]  # longest open piece
    fcv = fhome[fv]
    if not per_cell:  # parts of a visit of at least MIN_RECORD connect in their own CV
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
    main = P["len"] * (P["branch"] == 0)  # the region with most of each CV's main bore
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
    if not per_cell:  # otherwise merged_dz compares visits with their connection's CV
        return seg, rec, 0.0
    v = np.flatnonzero(np.bincount(vi, P["rec"] >= 0, nv) > 0)
    r = P["rec"][_home(np.where(P["rec"] >= 0, vi, -1), P["len"], P["rec"] >= 0)]
    return seg, rec, _merged_dz(traj, V, v, xyz_node[rec["seg"][r], 2])


def _connections(P, F, seg, rec, comps, view, cells, cd, diameter, resistance,
                 thermal, wi, where):  # fmt: skip
    """
    Compute the connections table and the counters for ``stats``. A connection sums the
    CFs of its completion groups, its pieces on one branch under one completion, and
    with ``thermal`` the WIDs of all its matrix pieces, grouped the same way.
    ``diameter`` and ``resistance`` are the well's defaults.
    """
    n, frac, mat = rec["cell"].size, rec["frac"], ~rec["frac"]
    c = comps + [Completion(-np.inf, np.inf)]  # comp -1 takes the well's defaults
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
    Lp, Lk = np.abs(dP), projection_lengths(dP, k[r])  # Lp for L, L_th, WID; Lk for CF
    if radial:  # on radial grids, Lp is the MD length along the third axis
        Lp = length[:, None] * [0.0, 0.0, 1.0]
    labels = lambda rg: np.char.add(f"{where}, cell ", rec["cell"][rg].astype(str))
    perf = comp >= 0  # matrix pieces under a completion and open fracture pieces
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
        u = F.get("unit", F["rec"])[F["rec"] >= 0]  # a DFM visit, else the connection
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
    np.fmax.at(con["r0"], gr, r0_g)  # the largest over the connection's groups
    con["n_clamped"] = np.bincount(gr, ncl_g, n).astype(np.uint8)
    con["wid"] = np.zeros(n)
    if thermal:  # WIDs over all matrix pieces, per branch and completion or none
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
    """Check and sort the completions; ``None`` gives open hole on every branch."""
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
    """
    Return the pieces of ``t`` cut at the MDs ``cuts[branch]`` inside them, with end
    points interpolated linearly in MD and the MD length in the column ``len``.
    """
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
    """Return the index, from 0, of each row's run of equal values in all ``keys``."""
    new = np.zeros(len(keys[0]), bool)
    new[:1] = True
    for k in keys:
        new[1:] |= k[1:] != k[:-1]
    return np.cumsum(new) - 1


def _fracture_visits(F, *keys):
    """
    Return the visit index of each fracture piece of ``F``; a visit is a run of pieces
    of one branch in one fracture whose MD ranges join. ``keys`` split visits further.
    """
    o = np.lexsort((F["md0"], F["cell"], F["branch"]))
    gap = np.r_[False, F["md0"][o][1:] > F["md1"][o][:-1] + 1e-9]
    v = np.empty(o.size, int)
    v[o] = _runs(F["branch"][o], F["cell"][o], np.cumsum(gap), *(k[o] for k in keys))
    return v


def _visits(t):
    """
    Return the visit of each piece of ``t``, a run of pieces of one branch in one cell,
    and a visits table whose ``perf`` is true if a completion covers part of it.
    """
    vi = _runs(t["branch"], t["cell"])
    ids = np.arange(vi[-1] + 1 if vi.size else 0)
    first, last = np.searchsorted(vi, ids), np.searchsorted(vi, ids, "right") - 1
    V = {k: t[k][first] for k in ("branch", "cell", "local", "md0")}
    V |= {"md1": t["md1"][last], "len": np.bincount(vi, t["len"], ids.size)}
    V["perf"] = np.bincount(vi, t["comp"] >= 0, ids.size) > 0
    return vi, V


def _groups(key, mask):
    """Return each row's group, numbered in ``key`` order, or -1 outside ``mask``."""
    g = np.full(len(key), -1)
    g[mask] = np.unique(key[mask], return_inverse=True)[1]
    return g


def _renumber(g, keep):
    """Renumber the groups ``g`` that ``keep`` marks from 0; other rows get -1."""
    return np.r_[np.cumsum(keep) - 1, -1][np.where(np.r_[keep, False][g], g, -1)]


def _home(group, length, prefer):
    """
    Return one row per group, in group order: a row with ``prefer`` true first, then the
    greatest ``length``, then the smallest index. Group -1 is ignored.
    """
    o = np.lexsort((np.arange(group.size), -length, ~prefer, group))
    o = o[group[o] >= 0]
    return o[np.unique(group[o], return_index=True)[1]]


def _group_rows(r, b, comp, mask):
    """
    Group the rows in ``mask`` by connection ``r``, branch ``b`` and completion
    ``comp``. Return each row's group (-1 outside ``mask``) and each group's connection
    and completion.
    """
    g, key = np.full(r.size, -1), np.stack([r, b, comp], axis=1)[mask]
    if not key.size:
        return g, np.zeros(0, int), np.zeros(0, int)
    u, inv = np.unique(key, axis=0, return_inverse=True)
    g[mask] = inv.ravel()
    return g, u[:, 0], u[:, 2]


def _sums(g, v, mask, n):
    """Sum the rows of ``v`` (m, 3) in ``mask`` per group ``g`` into an (n, 3) array."""
    out = np.zeros((n, 3))
    np.add.at(out, g[mask], v[mask])
    return out


def _points(trajectory, branch, md):
    """Return the trajectory points at the MDs ``md`` on the branches ``branch``."""
    out = np.zeros((md.size, 3))
    for b in np.unique(branch):
        out[branch == b] = trajectory.position(md[branch == b], int(b))
    return out


def _merged_dz(trajectory, V, v, z_node):
    """
    Return the largest TVD difference [m] between the mid-MD points of the visits ``v``
    of ``V`` and the TVDs ``z_node`` of their nodes.
    """
    md = 0.5 * (V["md0"][v] + V["md1"][v])
    z = _points(trajectory, V["branch"][v], md)[:, 2]
    return float(np.abs(z - z_node).max(initial=0.0))


def _tree(branch, md, root, trajectory):
    """
    Link the EPM nodes into a tree and return their breadth-first order from ``root``
    and the outlet row of each row. Each branch is a chain in MD order. The first node
    of a lateral links to the last node at or before the kick-off on the nearest
    ancestor branch with nodes, else to that branch's first node. Without one, it links
    to the root unless the root is on the lateral or one of its descendants.
    """
    rank = np.argsort(np.lexsort((md, branch)))  # position in branch and MD order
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
    Return the CV faces of the main bore of a DFM well from ``start`` to ``end``, and
    the MDs of the grid entry and exit (``end`` and ``start`` without active cells).
    Each active cell visit or stretch between them is a CV, the tubing outside the grid
    is graded (``_graded()``), required faces are added, and CVs are split, merged
    (``_merge()``) and, if alone, halved. Raise ``ValueError`` for a bad
    ``rules.top_length``.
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
    if earth is not None:  # each crossing of a layer top, once if a station lies on it
        free = q[~act] if thermal else q  # main-bore pieces without heat links
        z0, z1 = P["p0"][free, 2][:, None], P["p1"][free, 2][:, None]
        tops = earth.tvd_top
        cross = (np.minimum(z0, z1) <= tops) & (tops < np.maximum(z0, z1))
        with np.errstate(divide="ignore", invalid="ignore"):
            f = (tops - z0) / (z1 - z0)
        md = P["md0"][free, None] + f * P["len"][free, None]
        # crossings in active cells count only past top_length; segment 0 stays one CV
        cross &= (P["local"][free, None] < 0) | (md >= start + (top or 0))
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
    """
    Return the interior faces of the tubing CVs over a stretch of ``length`` outside the
    grid, as distances [m] from it. CV k = 1, 2, ... from the grid is ``first * 2**k``
    long, at most ``longest``; a last remainder under half its CV joins the previous CV.
    """
    faces, at, step = [], 0.0, first
    while length - at > (step := min(2 * step, longest)):
        at += step
        faces.append(at)
    if faces and length - at < step / 2:
        faces.pop()
    return np.array(faces)


def _merge(faces, required, min_length):
    """
    Merge CVs shorter than ``min_length``, keeping every ``required`` face, and return
    the indices of the kept ``faces``. Consecutive short CVs combine until they reach
    ``min_length``; a short remainder joins the previous CV, or the next one if it
    starts at a required face.
    """
    kept, rest = [0], False  # rest marks a short remainder after kept[-1]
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
