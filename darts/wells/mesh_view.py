"""
Views of open-DARTS reservoirs for wells along arbitrary trajectories, per mesh family.

A view owns the exact tracer's cell source of its reservoir
(darts.discretizer.WellCellSource, whose index is built by the first trace and freed
with the view), maps trajectories into the source's frame and returns the pieces of
every branch in engine terms, and per-cell engine depths, frames, sizes, permeability
tensors and thermal properties.

Families: S StructReservoir, SR StructRadialReservoir, TR TrajectoryRadialReservoir,
C CPG_Reservoir, U UnstructReservoir and model-local TPFA reservoirs with a Python
UnstructDiscretizer, M UnstructReservoirMech (mech_discretizer) and model-local MPFA
reservoirs with a gmsh Mesh. Trajectories are in the grid frame with z = TVD (positive
down) in the engine depth frame (darts.wells.trajectory); every point and frame a view
returns is in that frame.
"""

import itertools
import sys
import warnings
from functools import cached_property
from typing import Protocol, runtime_checkable

import numpy as np

from darts.wells.trajectory import Trajectory

# Row flags: the tracer's (discretizer/src/mesh/well_trace.h) and INACTIVE, a piece in a
# cell without an engine cell
GAP, OUTSIDE, OVERLAP, BOUNDARY, DEGENERATE, INACTIVE = 1, 2, 4, 8, 16, 32
ADVICE = "; a MeshView of your own can be passed as mesh_view(reservoir, view=...)"
TR_ADVICE = (
    "; the trajectory must pass the TR face points, in the order of xyz_nodes, at its "
    "face MDs, e.g. Trajectory.from_xyz(reservoir.xyz_nodes, md=face_md), or for "
    "explicit TR depths a survey with stations at the faces and the segment mid-MDs "
    "(extra_md)"
)
_CACHE = "_darts_wells_mesh_view"
_STATS = "n_gathered n_candidates n_kernel n_locate n_fallback n_boundary n_overlap"
_STATS = (_STATS + " n_degenerate n_items index_bytes").split()
_ROW_STATS = dict(n_boundary=BOUNDARY, n_overlap=OVERLAP, n_degenerate=DEGENERATE)
_NO_FRACTURES = dict(s_branch=np.int32, s_chord=np.int32, s_id=np.int64, s_t0=float)
_NO_FRACTURES |= dict(s_t1=float, deg_row=np.int64, deg_cell=np.int64)
_PERMUTATIONS = np.array(list(itertools.permutations(range(3))))


@runtime_checkable
class MeshView(Protocol):
    """
    What darts.wells reads from a reservoir. The library views implement it per mesh
    family; mesh_view(reservoir, view=...) takes any object that does.

    family: 'S', 'SR', 'TR', 'C', 'U', 'M' (library views) or a name of the user's.
    node_depth: default node depth rule of the wells, 'path' or 'cell'.
    Views of meshes with fractures (U, M) also have fractures(ids), which returns per
    fracture local, depth, aperture [m], R, D and k as cells() does. Views of families
    other than S, C, SR and TR may have z_sign, the z per metre of TVD in the VTK output
    of their reservoir, for WellGeometry.vtk_z (default 1). default_trajectory() gives
    the path of a well built with trajectory=None on TR views without explicit depths;
    the other library views raise.
    """

    family: str
    node_depth: str

    def trace(self, trajectories, node_depth: str | None = None):
        """
        Trace wells in one call (the library views: one index for all their branches).

        :param trajectories: A Trajectory, or a sequence of them (one per well).
        :param node_depth: 'path', 'cell' or None (the view's default): the node depth
            rule of the wells, which on S also selects the trace frame.
        :return: Per trajectory (one dict for a Trajectory) the intervals table, numpy
            arrays with one row per piece of a chord in one cell or in no cell, ordered
            by branch and MD: branch, chord (i4); cell (i8, source id: S, SR, TR, C
            i + nx (j + ny k), U matrix ordinal, M element id; -1 none); local (i8,
            engine cell; -1 none or inactive); md0, md1 (chord-fraction MD); p0, p1
            (points (n, 3)); flag (u1: GAP, OUTSIDE, OVERLAP, BOUNDARY, DEGENERATE,
            INACTIVE); visit (i4, from 0 per well; consecutive pieces of a branch in one
            cell share it). Fracture pieces, empty arrays on meshes without fractures
            (U, M: the parts of chords inside fracture prisms): f_branch, f_chord,
            f_cell (U fracture ordinal, M element id), f_local, f_md0, f_md1, f_p0,
            f_p1. deg_row, deg_cell: the cells whose closure holds each DEGENERATE row.
            stats: the tracer's counters of the whole call, except n_boundary, n_overlap
            and n_degenerate, the well's rows with that flag; depth_shift (the trace
            frame's z shift) and depth_residual (S: the largest ``|residual|`` over the
            well's cells; else 0).
        """

    def cells(self, ids, perm_axes: str = "model", frame: str | None = None) -> dict:
        """
        Per-cell data for well indices and node depths.

        :param ids: Source cell ids (the intervals' cell, >= 0).
        :param perm_axes: 'model': the tensor the discretizer simulates, in the cell
            frame (S, C diag(k_I, k_J, k_K), the factors by which K scales the TPFA
            half transmissibilities of the I, J, K faces over K = 1; U, M the full
            R K Rᵀ); 'cell': the diagonal of K (PERMX, PERMY, PERMZ) along the frame
            axes, the ECLIPSE convention.
        :param frame: U, M: 'moments' (None) or 'hex_ecl' (hexahedra only); S, C:
            'hex_ecl'.
        :return: dict of local; depth (engine depth [m], NaN where inactive); residual
            (S depth residual [m], else 0); lam ((1 - poro) rock_cond of the engine
            cell); hcap; S, C, U, M: R (n, 3, 3) with rows e1, e2, e3 of the cell
            frame, D (n, 3) sizes [m], k (n, 3, 3) [mD] and n_collapsed, the number of
            cells without a frame (identity R) or of zero volume; SR, TR: k_r, the
            radial permeability [mD], and r_c, the radius of the ring-0 centre [m].
        """

    def node_tvd(self, cells, tvd, node_depth: str | None = None) -> np.ndarray:
        """
        Depths of EPM nodes in the engine depth frame: 'cell' the engine depth of the
        cell, 'path' the path TVD, on S plus the cell's depth residual, so that the head
        of a node-cell link is their geometric offset. DFM nodes stay at the path TVD.

        :param cells: Source cells holding the nodes.
        :param tvd: Path TVD of the nodes [m].
        """


def mesh_view(
    reservoir, view: MeshView | None = None, z_down: bool | None = None
) -> MeshView:
    """
    The view of a reservoir, cached on it until release(reservoir).

    :param reservoir: An initialized reservoir (after init_reservoir()).
    :param view: A MeshView of the user's, cached and returned in place of the
        library's: the way to trace meshes that the library views reject.
    :param z_down: M meshes only: True if the mesh z axis points down (z = TVD), False
        if up. Needed when gravity is off; otherwise the sign of discr.grav_vec[2]
        decides, and a given z_down must agree with it. A given z_down rebuilds the
        cached view.
    """
    if view is not None:
        if not isinstance(view, MeshView):
            raise TypeError(f"view: {type(view).__name__} does not implement MeshView")
        setattr(reservoir, _CACHE, view)
    elif getattr(reservoir, _CACHE, None) is None or z_down is not None:
        setattr(reservoir, _CACHE, _make_view(reservoir, z_down))
    return getattr(reservoir, _CACHE)


def release(reservoir) -> None:
    """Drop the cached view of a reservoir, which frees its tracer index."""
    vars(reservoir).pop(_CACHE, None)


def _make_view(res, z_down):
    """isinstance on the library classes, most derived first, then duck typing on the
    model-local MPFA and TPFA reservoirs. Nothing is imported: res cannot be an instance
    of a class whose module is not imported, for which isinstance(res, ()) is False."""
    library = (
        ("trajectory_radial_reservoir", "TrajectoryRadialReservoir", _TRView),
        ("struct_radial_reservoir", "StructRadialReservoir", _SRView),
        ("struct_reservoir", "StructReservoir", _SView),
        ("cpg_reservoir", "CPG_Reservoir", _CView),
        ("unstruct_radial_reservoir", "UnstructRadialReservoir", None),
        ("unstruct_reservoir", "UnstructReservoir", _UView),
        ("unstruct_reservoir_mech", "UnstructReservoirMech", _MView),
    )
    module = lambda name: sys.modules.get("darts.reservoirs." + name)
    hits = [v for m, n, v in library if isinstance(res, getattr(module(m), n, ()))]
    kind = getattr(res, "discr_type", None)
    if hits:
        cls = hits[0]
    elif kind == "mpfa" and hasattr(res, "discr_mesh") and hasattr(res, "discr"):
        cls = _MView
    elif kind == "tpfa" and hasattr(res, "unstr_discr"):
        cls = _UView
    else:
        raise TypeError(f"no mesh view for {type(res).__name__}" + ADVICE)
    if cls is None:
        raise ValueError(f"{type(res).__name__} is not supported" + ADVICE)
    if cls is _MView:
        return _MView(res, z_down)
    if z_down is not None:
        raise ValueError("z_down applies to gmsh (M) meshes only")
    return cls(res)


class _View(MeshView):
    """Trace driver and per-cell data of the library views (MeshView documents the
    contracts of the methods it declares)."""

    family, node_depth = "", "path"

    def __init__(self, reservoir):
        self.reservoir = reservoir

    def default_trajectory(self) -> Trajectory:
        """Path of a well built with trajectory=None, which only TR views can have."""
        msg = "the well needs a trajectory: only TR views can have a default one"
        raise ValueError(f"{self.family} view: {msg}")

    def trace(self, trajectories, node_depth=None):
        one = isinstance(trajectories, Trajectory)
        trajs = [trajectories] if one else list(trajectories)
        node_depth = self._mode(node_depth)
        if not trajs:
            return []
        branches = [b for t in trajs for b in t.branches]
        ptr = np.cumsum([0] + [b.md.size for b in branches])
        md = np.concatenate([b.md for b in branches])
        xyz = np.concatenate([b.xyz for b in branches])
        raw = self._raw(branches, ptr, self._frame(xyz, node_depth))
        wptr = np.cumsum([0] + [len(t.branches) for t in trajs])
        tables = self._tables(raw, ptr, md, xyz, wptr)
        for table in tables:
            self._check(table, node_depth)
        return tables[0] if one else tables

    def cells(self, ids, perm_axes="model", frame=None):
        if perm_axes not in ("model", "cell"):
            raise ValueError(f"perm_axes must be 'model' or 'cell': {perm_axes!r}")
        ids = np.asarray(ids, dtype=np.int64)
        local = self._local(ids)
        poro, cond = self._engine("poro", local), self._engine("rock_cond", local)
        return {
            "local": local,
            "depth": self._engine_depth(local),
            "residual": self._residual(ids),
            "lam": (1 - poro) * cond,
            "hcap": self._engine("heat_capacity", local),
        } | self._geometry(ids, perm_axes, frame)

    def node_tvd(self, cells, tvd, node_depth=None):
        cells = np.asarray(cells, dtype=np.int64)
        if self._mode(node_depth) == "cell":
            return self._engine_depth(self._local(cells))
        return np.asarray(tvd, dtype=float) + self._residual(cells)

    def _mode(self, node_depth):
        mode = self.node_depth if node_depth is None else node_depth
        if mode not in ("path", "cell"):
            raise ValueError(f"node_depth must be 'path', 'cell' or None: {mode!r}")
        return mode

    def _local(self, cell):
        """Engine ids of source cells (self.g2l), -1 for none."""
        cell = np.asarray(cell, dtype=np.int64)
        return np.where(cell >= 0, self.g2l[np.maximum(cell, 0)], -1).astype(np.int64)

    def _engine(self, name, local):
        """Engine array reservoir.mesh.<name> at engine ids, NaN for -1."""
        a = np.asarray(getattr(self.reservoir.mesh, name))
        return np.where(local >= 0, a[np.maximum(local, 0)], np.nan)

    def _engine_depth(self, local):
        return self._engine("depth", local)

    def _residual(self, ids):
        return np.zeros(np.shape(ids))

    def _frame(self, xyz, node_depth):
        """Trajectory points in the frame of the cell source."""
        return xyz

    def _raw(self, branches, ptr, xyz):
        return self.src.trace(ptr, xyz)

    def _check(self, table, node_depth):
        table["stats"].update(depth_shift=0.0, depth_residual=0.0)

    def _tables(self, raw, ptr, md, xyz, wptr):
        """Intervals tables per well (global branches wptr[w] .. wptr[w + 1] - 1) from
        the raw trace of all branches."""
        b, k, cell, t0, t1 = (raw[a] for a in ("branch", "chord", "cell", "t0", "t1"))
        i = ptr[b] + k
        md0, md1 = _lerp(md, i, t0), _lerp(md, i, t1)
        same = b[1:] == b[:-1]
        ends = np.flatnonzero(~same)  # the last row of every branch but the last
        first, last = np.r_[0, ends + 1], np.r_[ends, -1]
        # every branch is covered from its first to its last MD without gaps: pieces
        # are exact chord fractions, so equal ends meet exactly
        if not (
            np.array_equal(b[first], np.arange(ptr.size - 1))
            and np.array_equal(md0[first], md[ptr[:-1]])
            and np.array_equal(md1[last], md[ptr[1:] - 1])
            and np.array_equal(md0[1:][same], md1[:-1][same])
        ):
            raise RuntimeError("well trace: pieces do not cover every branch's MD")
        local = self._local(cell)
        inactive = np.where((cell >= 0) & (local < 0), INACTIVE, 0).astype(np.uint8)
        visit = np.cumsum(np.r_[True, ~same | (cell[1:] != cell[:-1])]) - 1
        rows = dict(branch=b, chord=k, cell=cell, local=local, md0=md0, md1=md1)
        rows.update(p0=_lerp(xyz, i, t0), p1=_lerp(xyz, i, t1))
        rows.update(flag=raw["flag"] | inactive, visit=visit)
        fb, fk, ft0, ft1 = (raw[a] for a in ("s_branch", "s_chord", "s_t0", "s_t1"))
        fi = ptr[fb] + fk
        # fracture ids are engine ids (U: fracture j, M: element id)
        fracs = dict(f_branch=fb, f_chord=fk, f_cell=raw["s_id"], f_local=raw["s_id"])
        fracs.update(f_md0=_lerp(md, fi, ft0), f_md1=_lerp(md, fi, ft1))
        fracs.update(f_p0=_lerp(xyz, fi, ft0), f_p1=_lerp(xyz, fi, ft1))
        degs = dict(deg_row=raw["deg_row"], deg_cell=raw["deg_cell"])
        r0 = np.searchsorted(b, wptr)  # rows, fracture pieces, DEGENERATE rows per well
        parts = [(rows, r0), (fracs, np.searchsorted(fb, wptr))]
        parts.append((degs, np.searchsorted(raw["deg_row"], r0)))
        tables = []
        for w in range(wptr.size - 1):
            t = {n: a[o[w] : o[w + 1]] for part, o in parts for n, a in part.items()}
            t["branch"] = (t["branch"] - wptr[w]).astype(np.int32)
            t["f_branch"] = (t["f_branch"] - wptr[w]).astype(np.int32)
            t["visit"] = (t["visit"] - t["visit"][0]).astype(np.int32)
            t["deg_row"] = t["deg_row"] - r0[w]
            n = {k: int(np.count_nonzero(t["flag"] & f)) for k, f in _ROW_STATS.items()}
            tables.append(t | {"stats": dict(raw["stats"]) | n})
        return tables


class _HexView(_View):
    """
    Hexahedral grids (S, C): hex_ecl frames (the symmetric ECLIPSE frame and OPM
    getCellDims sizes) with frame-diagonal tensors. The 'model' entry of a cell
    direction (I, J, K) is the factor by which K scales the CPG TPFA half
    transmissibilities A dᵀKn/|d|² of its two faces (discretizer.cpp) over K = 1:
    Σ_a W_a K_a / Σ_a W_a with the direction's TPFA weights W (WellCellSource.frames),
    as the cell centre, the corner mean, gives both faces d = ±m/2. It is exact where
    the faces are planar and unfaulted; on S it is kx, ky, kz.
    """

    def _geometry(self, ids, perm_axes, frame):
        if frame not in (None, "hex_ecl"):
            raise ValueError(f"{self.family} frames are 'hex_ecl', not {frame!r}")
        f, k = self.src.frames(ids, "hex_ecl"), self._k3(ids)
        if perm_axes == "model":  # K_d where W_d, about twice the volume, sums to 0
            w, s = f["W"], f["W"].sum(axis=2, keepdims=True)
            u = np.divide(w, s, out=np.zeros_like(w) + np.eye(3), where=s != 0)
            t = (u * k[:, None]).sum(axis=2)
            # strong skew and anisotropy can make t negative, where the TPFA has no
            # positive transmissibility; a negative or NaN K stays for projection_cf
            k = np.where((k >= 0).all(axis=1, keepdims=True), np.maximum(t, 0.0), k)
        k = k[:, :, None] * np.eye(3)
        return {"R": f["R"], "D": f["D"], "k": k, "n_collapsed": f["n_collapsed"]}


class _SView(_HexView):
    """
    StructReservoir: a tensor box grid in its geometric frame (x, y from 0; z from
    start_z, then cumsum(dz)), traced with trajectories shifted by c, the median offset
    of the engine depths (mesh.depth) from the geometric cell centres zc, so that
    consistent decks are traced in their engine depth frame. The residual r = depth -
    zc - c of a cell is added to the depth of EPM nodes in it; a well raises where it
    crosses a cell with |r| > dz/2 (node_depth='cell' warns: its nodes take the cell
    depths). The sign of the median depth step between vertically adjacent active
    cells orients the deck (a few inconsistent cells do not): negative (k counting
    upward) raises; zero (one depth over the layers, e.g. CoaxWell) gives no engine
    depth frame, so node_depth='cell' warns and traces at c = 0 (the start_z frame).
    """

    family = "S"

    def __init__(self, res):
        from darts.discretizer import WellCellSource

        super().__init__(res)
        if getattr(res, "is_cpg", False):
            raise ValueError("StructReservoir(is_cpg=True) is not supported" + ADVICE)
        d, (nx, ny, nz) = res.discretizer, (res.nx, res.ny, res.nz)
        dx, dy, dz = d.len_cell_xdir, d.len_cell_ydir, d.len_cell_zdir
        for name, a, axes, i in (("dx", dx, (1, 2), "i"), ("dy", dy, (0, 2), "j")):
            if np.any(np.ptp(a, axis=axes) > 1e-12 * np.abs(a).max(axis=axes)):
                raise ValueError(f"S grid: {name} must depend on {i} only" + ADVICE)
        self.g2l = np.asarray(d.global_to_local, dtype=np.int64)
        l2g, n = np.asarray(d.local_to_global), res.mesh.n_res_blocks
        if n != l2g.size:  # e.g. LGR variants
            raise ValueError(f"S grid: {n} engine cells, {l2g.size} active" + ADVICE)
        z0 = np.asarray(res.global_data["start_z"], dtype=float)
        z0 = z0.reshape(nx, ny, order="F") if z0.size == nx * ny else z0
        z0 = np.broadcast_to(z0, (nx, ny))[..., None]
        faces = z0 + np.cumsum(np.concatenate([np.zeros_like(z0), dz], axis=2), axis=2)
        x, y = np.r_[0, np.cumsum(dx[:, 0, 0])], np.r_[0, np.cumsum(dy[0, :, 0])]
        self.src = WellCellSource.box(x, y, faces)
        self.src.set_active((self.g2l >= 0).astype(np.uint8))
        depth = np.full(self.g2l.size, np.nan)
        depth[l2g] = np.asarray(res.mesh.depth)[: l2g.size]
        self.zc = d.centroids_all_cells[:, 2]
        self.c = float(np.median(depth[l2g] - self.zc[l2g])) if l2g.size else 0.0
        steps = np.diff(depth.reshape(nz, ny, nx), axis=0)
        steps = steps[~np.isnan(steps)]  # between vertically adjacent active cells
        step = np.median(steps) if steps.size else 1.0
        self.k_up, self.flat = bool(step < 0), bool(step == 0)

    def _c(self, node_depth):
        return 0.0 if node_depth == "cell" and self.flat else self.c

    def _residual(self, ids):
        return self._engine_depth(self._local(ids)) - self.zc[ids] - self.c

    def _frame(self, xyz, node_depth):
        if self.k_up:
            raise ValueError(
                "S grid: mesh.depth decreases with k (k counts upward), but the S "
                "frame has z = start_z + cumsum(dz) increasing with k" + ADVICE
            )
        if node_depth == "cell" and self.flat:
            warnings.warn(
                "S grid: mesh.depth is one depth over the layers, which gives no depth "
                "frame; node_depth='cell' traces in the start_z frame (c = 0)",
                stacklevel=3,
            )
        return xyz - [0.0, 0.0, self._c(node_depth)]

    def _check(self, table, node_depth):
        cells = table["cell"][table["local"] >= 0]
        r, dz = self._residual(cells), self.reservoir.discretizer.len_cell_zdir
        ijk = np.unravel_index(cells, dz.shape, order="F")
        residual = float(np.abs(r).max(initial=0))
        table["stats"].update(depth_shift=self._c(node_depth), depth_residual=residual)
        gross = np.abs(r) > 0.5 * dz[ijk]
        if not gross.any() or (node_depth == "cell" and self.flat):
            return
        b = np.argmax(np.where(gross, np.abs(r), -1.0))  # the worst gross cell
        i, j, k = (int(a[b]) for a in ijk)
        zc, r = self.zc[cells[b]], r[b]
        msg = (
            f"S grid: the well crosses cell (i, j, k) = ({i}, {j}, {k}) in layer k = "
            f"{k}, whose depth {zc + self.c + r:g} m is r = {r:+g} m off its geometric "
            f"centre {zc:g} m + c = {self.c:g} m (c: the median offset of mesh.depth "
            f"from start_z + cumsum(dz)), more than dz/2 = {dz[i, j, k] / 2:g} m"
        )
        if node_depth == "cell":
            warnings.warn(msg + "; its EPM nodes take the cell depths", stacklevel=3)
            return
        frame = " with the trajectory in the start_z frame (c = 0)" if self.flat else ""
        raise ValueError(
            msg + ". Give depth consistent with start_z and dz, a view of your own "
            f"(view=), or node_depth='cell'{frame}"
        )

    def _k3(self, ids):
        d = self.reservoir.discretizer
        perm = (d.perm_x_cell, d.perm_y_cell, d.perm_z_cell)
        return np.column_stack([a.ravel(order="F")[ids] for a in perm])


class _CView(_HexView):
    """
    CPG_Reservoir: the corner-point cells (COORD, ZCORN; every cell, active or not) as
    the fan surfaces of opmcpg's geometry, used as given: map-frame trajectories take
    the grid's MAPAXES through Trajectory.transformed(mapaxes=...).
    """

    family = "C"

    def __init__(self, res):
        from darts.discretizer import WellCellSource

        super().__init__(res)
        m = res.discr_mesh
        self.g2l = np.asarray(m.global_to_local).astype(np.int64)
        if self.g2l.size != m.nx * m.ny * m.nz:
            raise ValueError("C grid: global_to_local needs nx ny nz values" + ADVICE)
        coord, zcorn = np.asarray(m.coord), np.asarray(m.zcorn)
        self.src = WellCellSource.corner_point(m.nx, m.ny, m.nz, coord, zcorn)
        self.src.set_active((self.g2l >= 0).astype(np.uint8))

    def _k3(self, ids):
        r = self.reservoir
        return np.column_stack([np.ravel(a)[ids] for a in (r.permx, r.permy, r.permz)])


class _PolyView(_View):
    """
    Polyhedral meshes (U, M), traced in the mesh frame (z = z_sign TVD): frames from the
    cells' second moments (hex_ecl on request) with the full tensor R K Rᵀ, and fracture
    data. Subclasses give the tensors (_K) and fracture polygons in the mesh frame.
    """

    def _frame(self, xyz, node_depth):
        return xyz * self._sv

    def _geometry(self, ids, perm_axes, frame):
        if frame not in (None, "moments", "hex_ecl"):
            raise ValueError(f"frame must be 'moments' or 'hex_ecl', not {frame!r}")
        K = self._K(ids) * np.outer(self._sv, self._sv)  # in the trajectory frame
        f = self.src.frames(ids, frame or "moments")
        if frame == "hex_ecl":  # DZ takes the sign of the node order in the mesh frame
            R, D = f["R"] * self._sv, np.abs(f["D"])
        else:
            R, D = _moment_frames(f["M"] * self._sv[[0, 0, 2, 0, 2, 0]], K)
        k = np.diagonal(K, axis1=1, axis2=2)[:, :, None] * np.eye(3)
        k = R @ K @ R.transpose(0, 2, 1) if perm_axes == "model" else k
        return {"R": R, "D": D, "k": k, "n_collapsed": f["n_collapsed"]}

    def fractures(self, ids):
        """
        Per-fracture data for fracture well indices.

        :param ids: Fracture ids (the intervals' f_cell).
        :return: dict of local, depth (engine depth), aperture [m], R (n, 3, 3) with
            rows e1, e2 in the plane (largest extent first) and the normal e3, D (n, 3):
            the in-plane sizes sqrt(12 λ) of the area moments and the aperture, and k
            (n, 3, 3) [mD] in that frame.
        """
        ids = np.asarray(ids, dtype=np.int64)
        P, a, K = self._fracture_rows(ids)
        R, D = _polygon_frames(P * self._sv)
        k = R @ (K * np.outer(self._sv, self._sv)) @ R.transpose(0, 2, 1)
        out = {"local": ids, "depth": self._engine_depth(ids), "aperture": a}
        return out | {"R": R, "D": np.c_[D, a], "k": k}


class _UView(_PolyView):
    """
    UnstructReservoir and model-local TPFA reservoirs: matrix cells in the loader's
    order (the matrix rows of every geometry in discretizer.geom_order) as polyhedral
    rows, fracture polygons in the loader's fracture order as surfaces. Engine ids put
    fractures first: matrix cell i is frac_cells_tot + i, fracture j is j. The mesh z
    axis points down (all z >= 0) or up (all z <= 0), so the engine depth |z| is TVD.
    """

    family = "U"

    def __init__(self, res):
        from darts.discretizer import WellCellSource

        super().__init__(res)
        disc = res.unstr_discr if hasattr(res, "unstr_discr") else res.discretizer
        data, tags = disc.mesh_data, disc.mesh_data.cell_data_dict["gmsh:physical"]
        geo = [(data.cells_dict[g], tags[g]) for g in disc.geom_order]
        tagged = disc.physical_tags
        rows = lambda kind: [c[np.isin(t, list(tagged.get(kind, ())))] for c, t in geo]
        self.offsets, self.cell_nodes = _csr(rows("matrix"))
        self.f_offsets, self.f_nodes = _csr(rows("fracture"))
        n, self.n_frac = self.offsets.size - 1, self.f_offsets.size - 1
        if (n, self.n_frac) != (disc.mat_cells_tot, disc.frac_cells_tot):
            raise ValueError("U mesh: rows differ from the loader's cells" + ADVICE)
        self.points = np.asarray(data.points, dtype=float)
        z = self.points[self.cell_nodes, 2]
        if not (np.all(z >= 0) or np.all(z <= 0)):
            raise ValueError("U mesh: z has both signs, so |z| is no TVD" + ADVICE)
        self.z_sign = 1.0 if np.all(z >= 0) else -1.0
        self._sv = np.array([1.0, 1.0, self.z_sign])
        self.g2l = self.n_frac + np.arange(n)
        self.src = WellCellSource.cells(self.points, self.offsets, self.cell_nodes)
        k = [getattr(disc, f"perm_{a}_cell", None) for a in "xyz"]
        if k[0] is None:  # a cache hit: the loader stored no permeability
            k = [getattr(res, "perm" + a) for a in "xyz"]
        self.perm = np.stack([np.broadcast_to(np.asarray(a, float), n) for a in k], 1)
        fracs = disc.frac_cell_info_dict.values()  # in the loader's fracture order
        self.aperture = np.array([c.frac_aperture for c in fracs], dtype=float)
        if self.n_frac:  # fracture j has the id j
            ids, nodes = np.arange(self.n_frac), (self.f_offsets, self.f_nodes)
            self.src.set_surfaces(self.points, *nodes, ids, self.aperture)

    def _K(self, ids):
        return self.perm[ids][:, :, None] * np.eye(3)

    def _fracture_rows(self, ids):
        """Polygon vertices (n, 4, 3; a triangle repeats its last vertex), apertures and
        the parallel-plate permeability a²/12 of fractures, in the mesh frame."""
        start, n = self.f_offsets[ids], np.diff(self.f_offsets)[ids]
        corner = start[:, None] + np.minimum(np.arange(4), n[:, None] - 1)
        P, a = self.points[self.f_nodes[corner]], self.aperture[ids]
        return P, a, (a**2 / 12 * 1e15)[:, None, None] * np.eye(3)


class _MView(_PolyView):
    """
    UnstructReservoirMech (mech_discretizer) and model-local MPFA reservoirs: the MATRIX
    region of the gmsh Mesh by reference (cell c = element c) and its FRACTURE region as
    surfaces; engine id = element id. The mesh z axis points down (z = TVD) or up (z =
    -TVD), from the sign of discr.grav_vec[2] or z_down. Engine depth: the signed
    centroid z from discr_mesh.centroids, which init_wells writes into mesh.depth after
    set_wells (UnstructReservoirMech for the matrix cells only).
    """

    family, node_depth = "M", "cell"

    def __init__(self, res, z_down=None):
        from darts.discretizer import WellCellSource, elem_loc

        super().__init__(res)
        name = getattr(res, "discretizer_name", "mech_discretizer")
        if name != "mech_discretizer":
            raise NotImplementedError(
                f"{name}: wells along trajectories need mech_discretizer ({name} is "
                "isothermal, without well gravity, with another cell order)"
            )
        g = float(res.discr.grav_vec.values[2])
        if z_down is None and g == 0:
            raise ValueError("M mesh: gravity is off, so mesh_view() needs z_down")
        if z_down is not None and g and bool(z_down) != (g > 0):
            raise ValueError(f"z_down={z_down} contradicts discr.grav_vec[2] = {g}")
        self.z_sign = 1.0 if (g > 0 if z_down is None else z_down) else -1.0
        self._sv = np.array([1.0, 1.0, self.z_sign])
        self.mesh, ranges = res.discr_mesh, res.discr_mesh.region_ranges
        self.g2l = np.arange(*ranges[elem_loc.MATRIX], dtype=np.int64)
        self.f0, self.f1 = ranges.get(elem_loc.FRACTURE, (0, 0))
        self.src = WellCellSource.gmsh_mesh(self.mesh)

    @cached_property
    def _zc(self):
        """Signed centroid z of the elements, read once: the Mesh's centroids, elems and
        nodes reach Python as lists copied on every access."""
        return np.array([c.values[2] for c in self.mesh.centroids])

    @cached_property
    def _corners(self):
        """Vertices (n, 4, 3) of the FRACTURE elements from f0 on, in the mesh frame (a
        triangle repeats its last vertex)."""
        en, elems = np.asarray(self.mesh.elem_nodes), self.mesh.elems[self.f0 : self.f1]
        start = np.array([e.pts_offset for e in elems], dtype=np.int64)
        n = np.array([e.n_pts for e in elems], dtype=np.int64)
        nodes = np.array([v.values for v in self.mesh.nodes])
        return nodes[en[start[:, None] + np.minimum(np.arange(4), n[:, None] - 1)]]

    def _engine_depth(self, local):
        return np.where(local >= 0, self._zc[np.maximum(local, 0)], np.nan)

    def node_tvd(self, cells, tvd, node_depth=None):
        tvd = self.z_sign * np.asarray(tvd, dtype=float)  # the engine's signed z
        return super().node_tvd(cells, tvd, node_depth)

    def _K(self, ids):
        perms = self.reservoir.discr.perms
        return np.array([perms[int(c)].values for c in ids]).reshape(-1, 3, 3)

    def _fracture_rows(self, ids):
        """Element vertices (n, 4, 3), apertures (Mesh.init_apertures) and tensors
        (discr.perms where it holds the element, else the parallel plate a²/12) of
        fractures, in the mesh frame."""
        P = self._corners[ids - self.f0]
        ap = np.asarray(self.mesh.init_apertures, dtype=float)
        a = np.full(ids.size, ap[0]) if ap.size == 1 else ap[ids - self.f0]
        K = (a**2 / 12 * 1e15)[:, None, None] * np.eye(3)
        held = ids < len(self.reservoir.discr.perms)
        K[held] = self._K(ids[held])
        return P, a, K


class _RadialView(_View):
    """
    SR and TR: one ring-0 cell per layer or segment holds the well, which has no
    laterals. A branch is cut at the MDs of _axis; a piece lies in layer or segment n if
    its midpoint along x (SR TVD, TR MD) is in [faces[n], faces[n + 1]), else in none
    (cell -1). Per-cell data are the radial permeability and the ring-0 centre radius of
    the radial well index.
    """

    def __init__(self, res):
        super().__init__(res)
        self.g2l = np.asarray(res.discretizer.global_to_local, dtype=np.int64)
        self.ring0 = np.arange(res.nz) * res.nx

    def _raw(self, branches, ptr, xyz):
        parts = []
        for i, b in enumerate(branches):
            if b.parent != -1:  # one axis
                raise ValueError(f"{self.family}: no laterals ({b.name!r})" + ADVICE)
            cuts, faces, x = self._axis(b)
            k, t0, t1 = _md_pieces(b.md, cuts)
            mid = x[k] + 0.5 * (t0 + t1) * (x[k + 1] - x[k])
            cell = np.r_[-1, self.ring0, -1][np.searchsorted(faces, mid, "right")]
            parts.append((np.full(k.size, i), k, cell, t0, t1, _no_cell_flags(cell)))
        names = ("branch", "chord", "cell", "t0", "t1", "flag")
        types = (np.int32, np.int32, np.int64, float, float, np.uint8)
        cols = zip(names, types, zip(*parts, strict=True), strict=True)
        raw = {n: np.concatenate(c).astype(t) for n, t, c in cols}
        raw |= {n: np.zeros(0, t) for n, t in _NO_FRACTURES.items()}
        return raw | {"stats": dict.fromkeys(_STATS, 0)}

    def _geometry(self, ids, perm_axes, frame):
        if frame is not None:
            raise ValueError(f"{self.family} cells have no frame (radial well index)")
        k_r = self.reservoir.discretizer.perm_x_cell.ravel(order="F")[ids]
        return {"k_r": k_r, "r_c": np.full(ids.size, self.reservoir.r[0])}


class _SRView(_RadialView):
    """
    StructRadialReservoir: rings around a vertical axis. A well is a vertical main bore
    (x and y constant within 1e-6 m) cut at the ring-0 layer faces (engine depth -
    dz/2, and + dz/2 below the last layer).
    """

    family = "SR"

    def __init__(self, res):
        super().__init__(res)
        depth = self._engine_depth(self._local(self.ring0))
        dz = res.discretizer.len_cell_zdir[0, 0]
        # tops and the last bottom: one face between layers, no rounding slivers
        self.faces = np.r_[depth - 0.5 * dz, depth[-1] + 0.5 * dz[-1]]
        if not np.all(np.diff(self.faces) > 0):
            raise ValueError("SR grid: ring-0 depths must increase with k" + ADVICE)

    def _axis(self, b):
        if np.ptp(b.xyz[:, :2], axis=0).max() > 1e-6:  # x and y within 1e-6 m
            raise ValueError("SR grid: the well must be vertical" + ADVICE)
        z = b.xyz[:, 2]
        dz = np.diff(z)  # a chord without a TVD change crosses no layer face
        T = (self.faces - z[:-1, None]) / np.where(dz == 0, np.inf, dz)[:, None]
        cuts = (b.md[:-1, None] + T * np.diff(b.md)[:, None])[(T > 0) & (T < 1)]
        return cuts, self.faces, z  # layers by TVD


class _TRView(_RadialView):
    """
    TrajectoryRadialReservoir: rings swept along reservoir.xyz_nodes. A well is a main
    bore through the TR face points in their order (1e-6 m), cut at its face MDs (the
    first passage of each face after the previous one): one piece per segment and
    chord. Its MD between faces must equal the TR's axial_lengths where it has them
    (1e-9 relative), and its TVD at each segment's mid-MD the TR depth (1e-6 m), which
    is the chord centre unless the TR was given depths (e.g. on arcs).
    """

    family = "TR"

    def __init__(self, res):
        super().__init__(res)
        self.faces = np.asarray(res.xyz_nodes, dtype=float)

    def default_trajectory(self) -> Trajectory:
        """The path along the face points, MD from the axial lengths or the chords. A TR
        with depths off the chord centres has none: its trajectory must be given."""
        centres = 0.5 * (self.faces[:-1, 2] + self.faces[1:, 2])
        if np.any(np.abs(self._engine_depth(self._local(self.ring0)) - centres) > 1e-6):
            msg = "TR grid: the TR has explicit depths, so the trajectory must be given"
            raise ValueError(msg + TR_ADVICE)
        lengths = getattr(self.reservoir, "axial_lengths", None)
        md = None if lengths is None else np.r_[0.0, np.cumsum(lengths)]
        return Trajectory.from_xyz(self.faces, md, name="TR axis")

    def _axis(self, b):
        a, d, k0, last = b.xyz[:-1], np.diff(b.xyz, axis=0), 0, -np.inf
        mf = np.empty(len(self.faces))  # face MDs, searched from the previous face on
        for f, p in enumerate(self.faces):
            u = np.clip(((p - a[k0:]) * d[k0:]).sum(1) / (d[k0:] ** 2).sum(1), 0, 1)
            off = np.linalg.norm(a[k0:] + u[:, None] * d[k0:] - p, axis=1)
            md = b.md[k0:-1] + u * np.diff(b.md[k0:])
            on = np.flatnonzero(off <= 1e-6)
            if not on.size:
                after = f" after face {f - 1}" if f else ""
                msg = f"TR grid: face {f} at {p} is not on the trajectory{after}"
                raise ValueError(msg + TR_ADVICE)
            on = on[md[on] > last]  # the chord of the previous face also runs before it
            if not on.size:  # e.g. the TR axis run in reverse
                msg = f"TR grid: the trajectory passes face {f} before face {f - 1}"
                raise ValueError(msg + TR_ADVICE)
            mf[f] = last = md[on[0]]
            k0 += on[0]
        lengths, dmd = getattr(self.reservoir, "axial_lengths", None), np.diff(mf)
        if lengths is not None and not np.allclose(dmd, lengths, rtol=1e-9, atol=0):
            s = np.argmax(np.abs(dmd - lengths) / np.abs(lengths))
            raise ValueError(
                f"TR grid: the trajectory's MD between faces {s} and {s + 1} is "
                f"{dmd[s]} m, the TR axial length {lengths[s]} m" + TR_ADVICE
            )
        tvd = _at(b, 0.5 * (mf[:-1] + mf[1:]))[:, 2]
        depth = self._engine_depth(self._local(self.ring0))
        bad = np.flatnonzero(np.abs(tvd - depth) > 1e-6)
        if bad.size:
            s = bad[0]
            raise ValueError(
                f"TR grid: the trajectory's TVD at the mid-MD of segment {s} is "
                f"{tvd[s]} m, the TR depth {depth[s]} m" + TR_ADVICE
            )
        return mf, mf, b.md  # cut at the face MDs, segments by MD


def _lerp(a, i, t):
    """a[i] + t (a[i + 1] - a[i]) for values or rows of a, exactly a[i + 1] at t = 1."""
    t = t[:, None] if a.ndim == 2 else t
    return np.where(t == 1, a[i + 1], a[i] + t * (a[i + 1] - a[i]))


def _at(b, md):
    """Points of a branch at MDs (chord fractions)."""
    k = np.clip(np.searchsorted(b.md, md, "right") - 1, 0, b.md.size - 2)
    return _lerp(b.xyz, k, (md - b.md[k]) / (b.md[k + 1] - b.md[k]))


def _md_pieces(md, cuts):
    """Chord and chord fractions t0, t1 of the pieces of a branch (station MDs md) cut
    at the MDs cuts; cuts within 1 nm of a station are dropped: stations stay exact."""
    cuts = cuts[(cuts > md[0]) & (cuts < md[-1])]
    j = np.searchsorted(md, cuts)
    m = np.union1d(md, cuts[np.minimum(md[j] - cuts, cuts - md[j - 1]) > 1e-9])
    k = np.minimum(np.searchsorted(md, m[:-1], "right") - 1, md.size - 2)
    span = md[k + 1] - md[k]
    return k, (m[:-1] - md[k]) / span, (m[1:] - md[k]) / span


def _no_cell_flags(cell):
    """GAP for pieces without a cell between cells of the branch, OUTSIDE before the
    first and after the last."""
    on, n = np.flatnonzero(cell >= 0), np.arange(cell.size)
    inner = (n > on[0]) & (n < on[-1]) if on.size else np.zeros(cell.size, bool)
    return np.where(cell >= 0, 0, np.where(inner, GAP, OUTSIDE)).astype(np.uint8)


def _csr(blocks):
    """CSR offsets and node ids of blocks of equal-length rows."""
    sizes = [np.zeros(0)] + [np.full(len(b), b.shape[1]) for b in blocks]
    nodes = np.concatenate([np.zeros(0)] + [np.ravel(b) for b in blocks])
    offsets = np.r_[0, np.cumsum(np.concatenate(sizes))]
    return offsets.astype(np.int64), nodes.astype(np.int64)


def _moment_frames(m6, K):
    """
    Frames and sizes of cells from their central second moments: the eigenvectors of M,
    turned inside each eigenspace whose eigenvalues agree within 1e-9 tr(M) (cubes,
    regular tetrahedra) to diagonalize K there. Where K is isotropic on such an
    eigenspace the eigensolver's basis stays: the CF of a straight piece does not depend
    on it, that of a bent completion group does (well_index.projection_lengths). Sizes
    sqrt(12 λ) from the eigenvalues of M (the edges of a box). Axes are ordered and
    signed to lie closest to x, y, z.

    :param m6: Moments (n, 6) as (xx, xy, xz, yy, yz, zz).
    :param K: Permeability tensors (n, 3, 3) in the same frame.
    :return: R (n, 3, 3), rows e1, e2, e3, and D (n, 3).
    """
    w, V = np.linalg.eigh(m6[:, [0, 1, 2, 1, 3, 4, 2, 4, 5]].reshape(-1, 3, 3))
    near = np.diff(w, axis=1) <= 1e-9 * w.sum(axis=1, keepdims=True)
    for cols, sel in (
        ([0, 1, 2], near[:, 0] & near[:, 1]),
        ([0, 1], near[:, 0] & ~near[:, 1]),
        ([1, 2], ~near[:, 0] & near[:, 1]),
    ):
        B = V[sel][:, :, cols]
        u, Q = np.linalg.eigh(B.transpose(0, 2, 1) @ K[sel] @ B)
        turn = np.ptp(u, axis=1) > 1e-12 * np.abs(u).max(axis=1, initial=0.0)
        Vs = V[sel]
        Vs[:, :, cols] = np.where(turn[:, None, None], B @ Q, B)
        V[sel] = Vs
    order = _PERMUTATIONS[np.abs(V)[:, np.arange(3), _PERMUTATIONS].sum(2).argmax(1)]
    V = np.take_along_axis(V, order[:, None, :], axis=2)
    V *= np.where(np.diagonal(V, axis1=1, axis2=2) < 0, -1.0, 1.0)[:, None, :]
    D = np.sqrt(12 * np.maximum(np.take_along_axis(w, order, axis=1), 0))
    return V.transpose(0, 2, 1), D


def _polygon_frames(P):
    """
    Frames and in-plane sizes of fracture polygons from their area moments: rows e1, e2
    in the plane (largest extent first) and the normal e3; sizes sqrt(12 λ) (the sides
    of a rectangle). A quadrilateral is the fan of 4 triangles around its canonical
    centre, the tracer's surface; a triangle given as (v0, v1, v2, v2) is its own fan.

    :param P: Vertices (n, 4, 3).
    :return: R (n, 3, 3) and the in-plane sizes (n, 2).
    """
    P = P - P[:, :1]
    c = (((P[:, 0] + P[:, 2]) + (P[:, 1] + P[:, 3])) * 0.25)[:, None]
    a, b = P, np.roll(P, -1, axis=1)  # the triangles (a, b, c)
    area = 0.5 * np.linalg.norm(np.cross(a - c, b - c), axis=2)
    s, outer = a + b + c, lambda v: v[..., :, None] * v[..., None, :]
    A = area.sum(axis=1)[:, None, None]
    x = (area[..., None] * s).sum(axis=1) / (3 * A[:, 0])
    S = (area[..., None, None] * (outer(a) + outer(b) + outer(c) + outer(s))).sum(1)
    w, V = np.linalg.eigh(S / (12 * A) - outer(x))
    return V[:, :, ::-1].transpose(0, 2, 1), np.sqrt(12 * np.maximum(w[:, :0:-1], 0))
