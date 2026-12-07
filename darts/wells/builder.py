"""
Build and register wells along arbitrary trajectories.

``build_well_geometry()`` traces the well path and computes its segments and reservoir
connections. ``write_well()`` creates the engine well from that geometry and adds it to
the reservoir.

``add_trajectory_well()`` performs both steps for one well, and
``add_trajectory_wells()`` does so for several wells. Use ``set_connection_factors()``
to update a well's connection factors between timesteps.
"""

import warnings
from dataclasses import dataclass

import numpy as np

from darts.pipes.define_pipe_geometry import TrajectoryPipeGeometry
from darts.tools.vtk_io import write_lines_vtp
from darts.wells.mesh_view import DEGENERATE, GAP, OUTSIDE, mesh_view, release
from darts.wells.segments import FLOW, FRACTURE, HEAT, MIN_RECORD, SHUT, well_segments

_KINDS = {"FLOW": FLOW, "SHUT": SHUT, "HEAT": HEAT, "FRACTURE": FRACTURE}


@dataclass(eq=False)  # a generated __eq__ would fail on the numpy fields
class WellGeometry:
    """
    Geometry of one well along a trajectory, as built by :func:`build_well_geometry`.

    :param name: Well name.
    :param model: ``'epm'`` (equivalent porous medium) or ``'dfm'`` (drift-flux model).
    :param intervals: Trace of the trajectory from ``MeshView.trace()``, one row per
        piece of a chord in one cell or in no cell.
    :param segments: One row per EPM node or DFM control volume, each after its outlet.
    :param connections: One row per perforation record, sorted by segment and engine
        cell. To use other connection factors, edit ``cf`` before :func:`write_well`.
    :param pipe_geometry: ``TrajectoryPipeGeometry`` of the ``Pipe`` of a DFM well;
        ``None`` for an EPM well.
    :param stats: Diagnostic counters and lengths, which :meth:`summary` reports.
    :param family: Mesh family of the view, e.g. ``'S'``, ``'C'``, ``'U'`` or ``'M'``.
    :param vtk_z: Factor from TVD to the z of the reservoir's VTK output: -1 on S, C, SR
        and TR grids, but 1 on S grids given COORD and ZCORN; on other meshes the view's
        ``z_sign``, or 1 if the view has none.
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
        Return a one-line report of the well's path, connections and diagnostics.

        Warn if the path has at least MIN_RECORD (1 mm) in gaps between cells or in
        overlapping cells, such as slivers at faults between skewed pillar pairs.

        :return: The report.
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
        Write the well to a VTK PolyData file (.vtp), for example for ParaView.

        Each branch becomes one polyline, with z = ``vtk_z`` times TVD to line up with
        the reservoir's VTK output. The point data are ``md`` [m], ``branch`` and
        ``segment``: the row of ``segments`` whose cell visit or control volume holds
        the point, or -1 where none does, as on EPM path outside node visits and on DFM
        laterals. In an EPM well with one segment, ``segment`` is 0 everywhere.

        :param path: Path of the .vtp file.
        :param values: Extra point data, ``{name: array}`` with one value per row of
            ``segments``. Each point takes the value of its ``segment`` row, NaN for -1.
            Row k is engine block ``well_body_idx + k`` of an EPM well and
            ``well_head_idx + k`` of a DFM well.
        :raises ValueError: If an array in ``values`` has the wrong length.
        """
        t, s, c = self.intervals, self.segments, self.connections
        n, nb, nmd, nxyz = s["md0"].size, s["branch"], s["md_node"], s["xyz_node"]
        if self.model == "dfm":  # also the control-volume faces, where values change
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
            data[name] = np.append(np.asarray(v, float), np.nan)[seg]  # -1 gives NaN
        xyz *= [1.0, 1.0, self.vtk_z]
        write_lines_vtp(path, xyz, lines=lines, point_data=data)


def build_well_geometry(reservoir, name, trajectory, completions=None, *, model="epm",
                        segmentation="cells", diameter=0.2159, tubing_id=0.1524,
                        roughness=5e-5, datum_md=None, node_depth=None, thermal=False,
                        thermal_resistance=0.0, earth=None, wi=None, rules=None,
                        fractures=True, view=None, intervals=None):  # fmt: skip
    """
    Build the geometry and reservoir connections for a well trajectory.

    Trace the trajectory through the reservoir grid, or reuse a supplied trace. Build
    the EPM well segments or DFM control volumes and compute their connection factors
    and, with ``thermal=True``, heat-transfer indices. For a DFM well, also build the
    pipe geometry. Call ``write_well()`` to register the resulting geometry with the
    simulator.

    :param reservoir: Reservoir with an initialized grid.
    :param name: Well name, unique within the reservoir.
    :param trajectory: Well trajectory in the grid coordinate frame, with z given as
        true vertical depth (TVD, positive downward) in the simulator's depth frame.
        ``None`` uses the mesh view's default trajectory where supported (the axis of a
        ``TrajectoryRadialReservoir`` without explicit depths).
    :param completions: Completion intervals along the trajectory. ``None`` treats the
        in-grid path as open hole. An empty list adds no perforations.
    :param model: Well model, ``'epm'`` (equivalent porous medium) or ``'dfm'``
        (drift-flux model).
    :param segmentation: EPM segmentation. ``'cells'`` creates segments for cell visits
        with connections. ``'single'`` uses one well body block.
    :param diameter: Default borehole diameter [m] for calculating connection factors
        and heat-transfer indices. A completion can override it.
    :param tubing_id: Tubing inner diameter [m]. Sets segment volumes and the DFM pipe
        cross-sectional area.
    :param roughness: DFM pipe wall roughness [m].
    :param datum_md: EPM only, not on M meshes. Measured depth [m] of the bottomhole
        pressure reference on the main bore, inside an active cell. ``None`` uses the
        default reference selected by ``well_segments()``, usually the node of the first
        cell visit under a completion.
    :param node_depth: EPM depth rule. ``'path'`` uses the trajectory, ``'cell'`` uses
        the cell depths, and ``None`` uses the mesh view's default (``'cell'`` on M
        meshes, else ``'path'``). DFM segment centers follow the trajectory.
        ``'cell'`` raises ``ValueError`` for a DFM well.
    :param thermal: Add heat-transfer connections along the in-grid well path.
    :param thermal_resistance: Default series thermal resistance per unit length
        [m·day·K/kJ]. A completion can override it.
    :param earth: ``EarthProfile`` for DFM sections without reservoir heat connections.
        Its layer boundaries can define control-volume faces.
    :param wi: ``WIOptions`` for calculating well indices. ``None`` uses the defaults.
    :param rules: ``SegmentRules`` for building segments and assigning connections.
        ``None`` uses the defaults.
    :param fractures: Include connections through open completions that intersect
        fracture cells on supported meshes (U and M).
    :param view: Mesh view used to build the well. ``None`` obtains the reservoir's view
        through ``mesh_view(reservoir)``, which caches it on the reservoir until
        ``release(reservoir)``.
    :param intervals: Precomputed trace from ``view.trace(trajectory, node_depth)``.
        ``None`` traces the trajectory here.
    :return: ``WellGeometry`` containing the traced path, segments, connection records,
        diagnostics, and pipe geometry for DFM wells.
    :raises ValueError: If the well name is already in use, an input is invalid, an EPM
        well gets no connection, a DFM well would connect its wellhead control volume
        (segment 0), or the tracer cannot assign a piece on a cell boundary.
    :raises NotImplementedError: If DFM or thermal well connections are requested on an
        MPFA or elastic mesh (M), an EPM well on an M mesh has nodes on laterals, or a
        DFM lateral is longer than ``SegmentRules.max_lumped_length``.
    :raises TypeError: If ``view`` is ``None`` and no library view fits the reservoir.
    """
    if any(w.name == name for w in reservoir.wells):
        raise ValueError(f"well {name!r}: the reservoir has a well of that name")
    view = mesh_view(reservoir) if view is None else view
    trajectory = view.default_trajectory() if trajectory is None else trajectory
    t = view.trace(trajectory, node_depth) if intervals is None else intervals
    bad = np.flatnonzero(t["flag"] & DEGENERATE)
    if bad.size:  # possible only where the path hits an outer edge exactly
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
    if model == "dfm":  # with thermal=True, the records conduct heat to the cells
        faces = (seg[a] for a in ("md_face", "tvd_face", "tvd_node", "xyz_face"))
        pipe = TrajectoryPipeGeometry(name, *faces, tubing_id, roughness, thermal)
    z = -1.0 if view.family in ("S", "C", "SR", "TR") else getattr(view, "z_sign", 1)
    if view.family == "S" and not np.isscalar(getattr(reservoir, "coord", 0)):
        z = 1.0  # for S grids given COORD and ZCORN, the VTK output keeps z = ZCORN
    return WellGeometry(name, model, t, seg, con, pipe, stats, view.family, float(z))


def write_well(reservoir, geometry: WellGeometry):
    """
    Create the engine well from a well geometry and add it to the reservoir.

    Append the new ``ms_well`` to ``reservoir.wells`` and store the geometry in
    ``reservoir.trajectory_wells[name]``. Sort ``geometry.connections`` by well block
    and engine cell, and make row j perforation record j, with well index ``cf`` and
    thermal transmissibility ``2 * wid``, so that the record conducts ``wid`` times
    (1 - φ)λ of the cell. An EPM well gets the depths and volumes of its nodes, with the
    wellhead at the root node (the BHP reference); on M meshes, its blocks take the
    depths of their cells and share one volume, as in ``add_wells_mpfa``. A DFM well
    copies the segment depths and volumes of ``geometry.pipe_geometry``, which can be
    edited before this call.

    :param reservoir: Reservoir that the geometry was built for.
    :param geometry: Well geometry from :func:`build_well_geometry`.
    :return: The new ``ms_well``.
    :raises ValueError: If the reservoir already has a well of that name.
    """
    from darts.engines import index_vector, ms_well, value_vector

    s, c, name = geometry.segments, geometry.connections, geometry.name
    if any(w.name == name for w in reservoir.wells):  # wells are found by name
        raise ValueError(f"well {name!r}: the reservoir has a well of that name")
    epm, m = geometry.model == "epm", geometry.family == "M"  # M: add_wells_mpfa layout
    i_w = c["segment"] - (0 if epm else 1)  # DFM CV row s is body block s - 1
    o = np.lexsort((c["local"], i_w))
    geometry.connections = c = {k: v[o] for k, v in c.items()}  # row j is record j
    w, kind = ms_well(), ms_well.MS_Type
    w.name, w.ms_type = name, kind.EPM if epm else kind.DFM
    rows = zip(i_w[o], c["local"], c["cf"], 2 * c["wid"], strict=True)
    w.perforations = [(int(a), int(b), float(x), float(y)) for a, b, x, y in rows]
    if epm:
        w.well_transmissibility, w.segment_depth_increment = 1e5, 0.0
        w.well_head_depth = w.well_body_depth = float(s["tvd_node"][0])
        w.segment_volume = float(s["volume"].mean() if m else s["volume"][0])
        if not m:
            w.segment_depths = value_vector(np.r_[s["tvd_node"][0], s["tvd_node"]])
            w.segment_volumes = value_vector(np.r_[s["volume"][0], s["volume"]])
            out = s["outlet"] + 1  # the root's outlet -1 becomes 0, the wellhead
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
    Build one well along a trajectory and add it to the reservoir.

    Run :func:`build_well_geometry`, then :func:`write_well`. Call this function from
    the model's ``set_wells()``, after ``init_reservoir()``, in place of ``add_well()``
    and ``add_perforation()``. For a DFM well, pass ``pipe_geometry`` of the result to
    ``darts.pipes.pipe.Pipe``; if the well rises anywhere, the pipe needs a drift-flux
    closure for all inclinations, such as ``drift_flux_model='tang_2019'``.

    :param reservoir: Reservoir with an initialized grid.
    :param name: Well name, unique within the reservoir.
    :param trajectory: Trajectory in the grid frame; ``None`` uses the view's default.
    :param completions: Completion intervals. ``None`` treats the in-grid path as open
        hole, and an empty list adds no perforations.
    :param options: Keyword arguments of :func:`build_well_geometry`, such as the well
        model, segmentation, bore sizes, node depths, heat transfer or segment rules.
    :return: The :class:`WellGeometry` of the new well.
    """
    geometry = build_well_geometry(reservoir, name, trajectory, completions, **options)
    write_well(reservoir, geometry)
    return geometry


def add_trajectory_wells(reservoir, wells: dict, **common) -> dict:
    """
    Build several wells along trajectories and add them to the reservoir.

    Trace all wells with the same ``node_depth`` in one call and build each with
    :func:`build_well_geometry`. Only if all of them build, add them with
    :func:`write_well` in the order of ``wells``. At the end, also after an error,
    release the reservoir's cached mesh view, so that its tracer index can be freed.

    :param reservoir: Reservoir with an initialized grid.
    :param wells: ``{name: options}``, the options of a well being keyword arguments of
        :func:`build_well_geometry`, including ``trajectory`` (missing or ``None`` for
        the default one) and ``completions``. They override ``common``.
    :param common: Keyword arguments for all wells, such as the well model, bore sizes,
        heat transfer or segment rules. A ``view`` is taken from here only.
    :return: ``{name: WellGeometry}`` of the new wells, in the order of ``wells``.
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
    Set the connection factors of a well's perforation records between timesteps.

    Use it to shut (``scale=0``), reopen or rescale completions of any well, also one
    added by ``add_well()``. The new factors, ``cf * scale``, go to both directions of
    each well-cell connection in ``mesh.tran`` and its device copy on a GPU engine, to
    ``well.perforations``, and for a well of :func:`write_well` to ``connections['cf']``
    of its geometry. ``Output.store_well_time_data()`` computes the rates of all stored
    timesteps with the factors current at its call.

    :param model: Model after ``init()``.
    :param name: Well name.
    :param cf: Connection factors [m³·cP/(day·bar)], one per record in the order of
        ``well.perforations``, or one for all. ``None`` keeps the current values;
        ``geometry.connections['cf_open']`` reopens shut completions in matrix cells.
    :param scale: Factor, or one per record, that multiplies ``cf``; ``None`` means 1.
    :raises ValueError: If the reservoir has no well of that name, or a record does not
        have exactly one connection in ``mesh.tran``.
    :raises NotImplementedError: If the well is on an M mesh or the mesh keeps well
        indices in stencils (MPFA and elastic engines).
    :raises RuntimeError: If ``init()`` has not yet added the well to the mesh.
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
    # init() numbers the well blocks after the cells in list order, -1 until then
    ends = [mesh.n_res_blocks, *(w.well_bottom_idx + 1 for w in chain)]
    if [w.well_head_idx for w in chain] != ends[:-1] or ends[-1] > mesh.n_blocks:
        raise RuntimeError(f"well {name!r} is not in the mesh: call after init()")
    perfs, scale = list(well.perforations), 1.0 if scale is None else scale
    cf = [q[2] for q in perfs] if cf is None else cf
    new = np.broadcast_to(np.multiply(cf, scale), len(perfs)).astype(float)
    m, p = np.asarray(mesh.block_m, np.int64), np.asarray(mesh.block_p, np.int64)
    span, tran = int(max(m.max(), p.max())) + 1, np.asarray(mesh.tran)
    if tran.size != m.size:  # MPFA and elastic engines keep well indices in stencils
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
