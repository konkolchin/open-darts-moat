"""
Wells along arbitrary trajectories: build_well_geometry traces a well and computes its
segments and connections (darts.wells.segments), write_well creates its engine well and
appends it to reservoir.wells, as add_well and add_perforation do,
add_trajectory_well(s) do both, and set_connection_factors changes the WIs of a well in
time.
"""

import warnings
from dataclasses import dataclass

import numpy as np

from darts.pipes.define_pipe_geometry import TrajectoryPipeGeometry
from darts.tools.vtk_io import write_lines_vtp
from darts.wells.mesh_view import DEGENERATE, GAP, OUTSIDE, mesh_view, release
from darts.wells.segments import FLOW, FRACTURE, HEAT, MIN_RECORD, SHUT, well_segments

_KINDS = {"FLOW": FLOW, "SHUT": SHUT, "HEAT": HEAT, "FRACTURE": FRACTURE}


@dataclass(eq=False)  # generated __eq__ and __hash__ fail on numpy fields
class WellGeometry:
    """
    A well along a trajectory (build_well_geometry, write_well); model: 'epm' or 'dfm'.

    :param intervals: The traced pieces (MeshView.trace).
    :param segments: EPM nodes or DFM CVs, outlets first (well_segments).
    :param connections: One row per engine record, by segment and engine cell; cf is the
        WI that write_well writes (edit it before writing to replay given CFs).
    :param pipe_geometry: DFM: the TrajectoryPipeGeometry of the well's Pipe.
    :param stats: Counters of the tracer and of well_segments, with depth_residual (S)
        and merged_dz.
    :param family: Mesh family of the view.
    :param vtk_z: z per metre of TVD in the host's VTK frame: -1 on S, C, SR and TR,
        whose VTK output has z = -depth, but 1 on S grids given COORD and ZCORN (their
        VTK keeps z = ZCORN); else the view's z_sign (U, M: the mesh's z axis), or 1.
    """

    name: str
    model: str
    intervals: dict
    segments: dict
    connections: dict
    pipe_geometry: TrajectoryPipeGeometry | None
    stats: dict
    family: str = ""
    vtk_z: float = 1.0

    def summary(self) -> str:
        """
        Path lengths per region (active and inactive cells, gaps, outside the grid),
        overlaps, records per kind, clamped radii, closure fallbacks, the S depth
        residual and merged_dz; warns when gaps or overlaps reach MIN_RECORD (e.g.
        slivers at faults of skew pillar pairs).
        """
        t, s, kind = self.intervals, self.stats, self.connections["kind"]
        length, flag, local = t["md1"] - t["md0"], t["flag"], t["local"]
        parts = {"active": local >= 0, "inactive": (t["cell"] >= 0) & (local < 0)}
        parts |= {"gap": (flag & GAP) > 0, "outside": (flag & OUTSIDE) > 0}
        path = ", ".join(f"{k} {length[m].sum():.6g}" for k, m in parts.items())
        records = ", ".join(f"{k} {np.sum(kind == v)}" for k, v in _KINDS.items())
        gap, overlap = s["gap_length"], s["overlap_length"]
        if max(gap, overlap) >= MIN_RECORD:
            msg = f"{gap:g} m of path in gaps and {overlap:g} m in overlaps"
            warnings.warn(f"well {self.name!r}: {msg}", stacklevel=2)
        return (
            f"well {self.name!r} ({self.model}, {self.family}): path [m] {path}, "
            f"overlap {overlap:g}; records {records}; clamped radii {s['n_clamped']}, "
            f"zero-CF records {s['n_zero_cf']}, closure fallbacks "
            f"{s.get('n_fallback', 0)}; depth residual "
            f"{s.get('depth_residual', 0.0):g} m, merged_dz {s['merged_dz']:g} m"
        )

    def write_vtp(self, path, values=None) -> None:
        """
        Write the well to one VTK PolyData file, a polyline cell per branch through its
        piece ends, nodes and DFM CV faces, in the host's VTK frame (z = vtk_z·TVD),
        with the point data md, branch and segment: the row of segments whose node
        visit (EPM, not a fracture node) or CV (DFM) holds the point, the deeper one at
        a shared end, -1 for none (EPM path outside the node visits, DFM laterals:
        lumped on their kick-off CV); 0 everywhere for an EPM well of one block
        ('single').

        :param values: {name: one value per row of segments}, written as point data,
            NaN where segment is -1; e.g. the well's block states after init(): row k
            is engine block well_body_idx + k (EPM) or well_head_idx + k (DFM).
        :raises ValueError: for values of another length.
        """
        t, s, c = self.intervals, self.segments, self.connections
        n, nb, nmd, nxyz = s["md0"].size, s["branch"], s["md_node"], s["xyz_node"]
        if self.model == "dfm":  # and the CV faces, where the values change
            nb = np.r_[nb, np.zeros(s["md_face"].size, nb.dtype)]
            nmd, nxyz = np.r_[nmd, s["md_face"]], np.r_[nxyz, s["xyz_face"]]
        frac = np.isin(np.arange(n), c["segment"][c["kind"] == FRACTURE])
        frac &= self.model == "epm"  # EPM fracture nodes overlap the matrix visits
        points = []
        for b in np.unique(t["branch"]):
            r, on = t["branch"] == b, nb == b
            md = np.r_[t["md0"][r], t["md1"][r][-1:], nmd[on]]
            xyz = np.r_[t["p0"][r], t["p1"][r][-1:], nxyz[on]]
            md, i = np.unique(md, return_index=True)
            rows = np.flatnonzero((s["branch"] == b) & ~frac)
            rows = rows[np.argsort(s["md0"][rows], kind="stable")]
            k = np.r_[rows, -1][np.searchsorted(s["md0"][rows], md, "right") - 1]
            seg = np.where((k >= 0) & (md <= s["md1"][k]), k, -1)
            points.append((md, np.full(md.size, b), seg, xyz[i]))
        md, branch, seg, xyz = (np.concatenate(a) for a in zip(*points, strict=True))
        lines = np.split(np.arange(md.size), np.flatnonzero(np.diff(branch)) + 1)
        if self.model == "epm" and n == 1:  # one block holds the well
            seg[:] = 0
        data = {"md": md, "branch": branch, "segment": seg}
        for name, v in (values or {}).items():
            if np.shape(v) != (n,):
                msg = f"values[{name!r}] needs one value per row of segments ({n})"
                raise ValueError(f"well {self.name!r}: {msg}")
            data[name] = np.append(np.asarray(v, float), np.nan)[seg]  # -1: NaN
        xyz *= [1.0, 1.0, self.vtk_z]
        write_lines_vtp(path, xyz, lines=lines, point_data=data)


def build_well_geometry(reservoir, name, trajectory, completions=None, *, model="epm",
                        segmentation="cells", diameter=0.2159, tubing_id=0.1524,
                        roughness=5e-5, datum_md=None, node_depth=None, thermal=False,
                        thermal_resistance=0.0, earth=None, wi=None, rules=None,
                        fractures=True, view=None, intervals=None):  # fmt: skip
    """
    Geometry of a well in an initialized reservoir: its traced pieces, EPM nodes or DFM
    CVs and engine records with their CFs and WIDs (well_segments documents the rules
    and the other keywords), and for a DFM well its TrajectoryPipeGeometry.

    :param name: Well name, not used by a well of the reservoir.
    :param trajectory: Trajectory in the grid frame, z = TVD in the engine depth frame;
        None: the axis of a TrajectoryRadialReservoir.
    :param completions: None: open hole along the in-grid path; []: none.
    :param roughness: DFM: wall roughness of the pipe [m].
    :param view: MeshView to trace with; None: mesh_view(reservoir), cached on it.
    :param intervals: The well's table of view.trace(trajectory, node_depth), if traced.
    :raises ValueError: for a piece on a cell closure that no symbolic perturbation
        resolves (DEGENERATE), naming branch, MD, point and cells.
    """
    if any(w.name == name for w in reservoir.wells):
        raise ValueError(f"well {name!r}: the reservoir has a well of that name")
    view = mesh_view(reservoir) if view is None else view
    trajectory = view.default_trajectory() if trajectory is None else trajectory
    t = view.trace(trajectory, node_depth) if intervals is None else intervals
    bad = np.flatnonzero(t["flag"] & DEGENERATE)
    if bad.size:  # an outer edge hit exactly
        i = bad[0]
        point, cells = (t["p0"][i] + t["p1"][i]) / 2, t["deg_cell"][t["deg_row"] == i]
        raise ValueError(
            f"well {name!r}: branch {t['branch'][i]} at MD {t['md0'][i]:.9g} to "
            f"{t['md1'][i]:.9g} m (point {point}) is on the closure of cells "
            f"{cells.tolist()} and owned by none: move the path off that edge"
        )
    keys = dict(model=model, segmentation=segmentation, diameter=diameter, earth=earth)
    keys |= dict(tubing_id=tubing_id, datum_md=datum_md, node_depth=node_depth, wi=wi)
    keys |= dict(thermal=thermal, thermal_resistance=thermal_resistance, rules=rules)
    keys |= dict(fractures=fractures, name=name)
    seg, con, stats = well_segments(t, view, trajectory, completions, **keys)
    pipe = None
    if model == "dfm":  # with thermal=True its records conduct heat to the cells
        faces = (seg[a] for a in ("md_face", "tvd_face", "tvd_node", "xyz_face"))
        pipe = TrajectoryPipeGeometry(name, *faces, tubing_id, roughness, thermal)
    z = -1.0 if view.family in ("S", "C", "SR", "TR") else getattr(view, "z_sign", 1)
    if view.family == "S" and not np.isscalar(getattr(reservoir, "coord", 0)):
        z = 1.0  # S grids given COORD and ZCORN: init_vtk keeps z = ZCORN (GRDECL2VTK)
    return WellGeometry(name, model, t, seg, con, pipe, stats, view.family, float(z))


def write_well(reservoir, geometry: WellGeometry):
    """
    Create the engine well of a geometry, append it to reservoir.wells and register the
    geometry in reservoir.trajectory_wells. Its records (i_w, i_r, WI = cf, WID = 2·wid)
    are sorted by (i_w, i_r) and assigned once. EPM wells take explicit block depths and
    volumes (the wellhead at the root's) and, for trees, segment_outlets; on M meshes
    the legacy layout of add_wells_mpfa (blocks at their cells' depths, one volume). DFM
    wells copy the segment volumes of geometry.pipe_geometry, which a model may edit.

    :return: The ms_well.
    """
    from darts.engines import index_vector, ms_well, value_vector

    s, c, name = geometry.segments, geometry.connections, geometry.name
    if any(w.name == name for w in reservoir.wells):  # wells are found by name
        raise ValueError(f"well {name!r}: the reservoir has a well of that name")
    epm, m = geometry.model == "epm", geometry.family == "M"  # M: add_wells_mpfa layout
    i_w = c["segment"] - (0 if epm else 1)  # a DFM record of CV row s is on block s
    o = np.lexsort((c["local"], i_w))
    geometry.connections = c = {k: v[o] for k, v in c.items()}  # row j: record j
    w, kind = ms_well(), ms_well.MS_Type
    w.name, w.ms_type = name, kind.EPM if epm else kind.DFM
    w.mixture_head = True  # one head for all phases on its links to cells, from the cell's mixture density
    rows = zip(i_w[o], c["local"], c["cf"], 2 * c["wid"], strict=True)
    w.perforations = [(int(a), int(b), float(x), float(y)) for a, b, x, y in rows]
    if epm:
        w.well_transmissibility, w.segment_depth_increment = 1e5, 0.0
        w.well_head_depth = w.well_body_depth = float(s["tvd_node"][0])
        w.segment_volume = float(s["volume"].mean() if m else s["volume"][0])
        if not m:
            w.segment_depths = value_vector(np.r_[s["tvd_node"][0], s["tvd_node"]])
            w.segment_volumes = value_vector(np.r_[s["volume"][0], s["volume"]])
            out = s["outlet"] + 1  # the root's outlet: the wellhead
            if not np.array_equal(out, np.arange(out.size)):  # not a chain
                w.segment_outlets = index_vector(out.tolist())
    else:
        g = geometry.pipe_geometry
        w.segment_volumes = value_vector(g.segment_volumes)
        w.segment_depths, w.num_segments = value_vector(g.TVD_segments), g.num_segments
        w.well_transmissibility, w.check_perforation_depth = g.pipe_internal_A, False
    reservoir.wells.append(w)
    vars(reservoir).setdefault("trajectory_wells", {})[name] = geometry
    return w


def add_trajectory_well(reservoir, name, trajectory, completions=None, **options):
    """
    Build and write one well (build_well_geometry, write_well). Call it from the
    model's set_wells(), after init_reservoir(), as add_perforation is called.
    model='dfm' returns the geometry whose pipe_geometry the model passes to
    darts.pipes.pipe.Pipe; rising legs need a closure that accepts all inclinations,
    e.g. drift_flux_model='tang_2019'.

    :return: The WellGeometry.
    """
    geometry = build_well_geometry(reservoir, name, trajectory, completions, **options)
    write_well(reservoir, geometry)
    return geometry


def add_trajectory_wells(reservoir, wells: dict, **common) -> dict:
    """
    Build every well, traced in one call (per node_depth) with one tracer index that is
    released at the end, then write them in dict order, so a failing well leaves
    reservoir.wells untouched.

    :param wells: {name: {'trajectory': ..., 'completions': ..., keywords of
        build_well_geometry}}, which take precedence over common (view: common only).
    :return: {name: WellGeometry}.
    """
    specs = {n: common | s for n, s in wells.items()}
    try:
        view = common.get("view") or mesh_view(reservoir)
        for s in specs.values():
            s["trajectory"] = s.get("trajectory") or view.default_trajectory()
        for nd in {s.get("node_depth") for s in specs.values()}:
            names = [n for n, s in specs.items() if s.get("node_depth") == nd]
            tables = view.trace([specs[n]["trajectory"] for n in names], nd)
            for n, table in zip(names, tables, strict=True):
                specs[n] |= {"intervals": table, "view": view}
        geometries = {n: build_well_geometry(reservoir, n, **specs[n]) for n in specs}
    finally:
        release(reservoir)
    for g in geometries.values():
        write_well(reservoir, g)
    return geometries


def set_connection_factors(model, name, cf=None, scale=None) -> None:
    """
    Set the WIs of a well's records between time steps, e.g. to shut (scale=0), reopen
    or rescale completions: cf (one per record, in the order of well.perforations, that
    of geometry.connections for a well of write_well; None: the current WIs) times
    scale. They go to both directions of each record's link in mesh.tran (and to its
    device copy on a GPU engine, which assembles from it), to well.perforations (one new
    list: the binding returns copies), which the engine's time data and Output read, and
    for a well of write_well to connections['cf'] (cf=connections['cf_open'] reopens
    it); Output reports every stored step with the WIs current at its call.

    :param model: The model after init().
    :raises ValueError: for an unknown well, or a record without exactly one link.
    :raises NotImplementedError: on a mesh that keeps WIs in stencils (MPFA, elastic).
    :raises RuntimeError: for a well that init() has not put in the mesh.
    """
    res = model.reservoir
    names = [w.name for w in res.wells]
    if name not in names:
        raise ValueError(f"no well {name!r}")
    geometry = getattr(res, "trajectory_wells", {}).get(name)
    if geometry is not None and geometry.family == "M":
        msg = f"well {name!r} is on an M mesh; it needs TPFA engines"
        raise NotImplementedError(msg)
    i, mesh = names.index(name), res.mesh
    well, chain = res.wells[i], res.wells[: i + 1]
    # init() lays the wells out after the cells in list order; before it, indices are -1
    ends = [mesh.n_res_blocks, *(w.well_bottom_idx + 1 for w in chain)]
    if [w.well_head_idx for w in chain] != ends[:-1] or ends[-1] > mesh.n_blocks:
        raise RuntimeError(f"well {name!r} is not in the mesh: call after init()")
    perfs, scale = list(well.perforations), 1.0 if scale is None else scale
    cf = [q[2] for q in perfs] if cf is None else cf
    new = np.broadcast_to(np.multiply(cf, scale), len(perfs)).astype(float)
    m, p = np.asarray(mesh.block_m, np.int64), np.asarray(mesh.block_p, np.int64)
    span, tran = int(max(m.max(), p.max())) + 1, np.asarray(mesh.tran)
    if tran.size != m.size:  # the MPFA and elastic engines keep WIs in stencils
        msg = f"well {name!r} is on a mesh of stencils; it needs TPFA engines"
        raise NotImplementedError(msg)
    i_w, cell = np.array([q[:2] for q in perfs], np.int64).reshape(-1, 2).T
    block, key = well.well_body_idx + i_w, m * span + p  # sorted by (block_m, block_p)
    k = np.r_[block * span + cell, cell * span + block]  # add_wells links both ways
    j = np.searchsorted(key, k)
    if np.any(np.searchsorted(key, k, "right") - j != 1):
        raise ValueError(f"well {name!r}: a record has no single link in mesh.tran")
    tran[j] = np.r_[new, new]
    rows = zip(perfs, new, strict=True)
    well.perforations = [(a, b, float(x), d) for (a, b, _, d), x in rows]
    if geometry is not None:
        geometry.connections["cf"] = new
    device = getattr(model.physics.engine, "get_mesh_tran_d", lambda: None)()
    if device is not None:
        from darts.engines import copy_data_to_device

        copy_data_to_device(mesh.tran, device)
