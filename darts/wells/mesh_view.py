"""
Connect each open-DARTS reservoir type to the well tracer of :mod:`darts.wells`.

A mesh view builds the C++ well tracer, :class:`darts.discretizer.WellCellSource`, from
the cells of a reservoir, traces wells through them and returns the cell data for well
indices and node depths. :func:`mesh_view` returns the view of a reservoir and caches it
on the reservoir until :func:`release`. The library has one view per mesh family:

- ``StructReservoir`` (S), ``StructRadialReservoir`` (SR),
  ``TrajectoryRadialReservoir`` (TR) and ``CPG_Reservoir`` (C).
- ``UnstructReservoir`` and model-local TPFA reservoirs with a Python
  ``UnstructDiscretizer`` (U).
- ``UnstructReservoirMech`` with ``mech_discretizer`` and model-local MPFA reservoirs
  with a gmsh ``Mesh`` (M).

Trajectories are in the grid frame, with z the true vertical depth (TVD) [m], positive
down and measured from the same zero as the engine's cell depths. All points and frames
that a view returns are in this frame.
"""

import itertools
import sys
import warnings
from functools import cached_property
from typing import Protocol, runtime_checkable

import numpy as np

from darts.discretizer import WellCellSource, elem_loc
from darts.wells.trajectory import Trajectory

# Row flags of the tracer. INACTIVE, which only Python sets, marks a piece in a cell
# without an engine cell.
GAP, OUTSIDE, OVERLAP, BOUNDARY, DEGENERATE = (
    getattr(WellCellSource, f)
    for f in ("GAP", "OUTSIDE", "OVERLAP", "BOUNDARY", "DEGENERATE")
)
INACTIVE = 32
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
    Interface that :mod:`darts.wells` uses to trace wells through a reservoir mesh.

    The library views implement it; :func:`mesh_view` also accepts any other object that
    does. :mod:`darts.wells` uses these optional members where a view has them:

    - ``fractures(ids)``: ``local``, ``depth``, ``aperture`` [m], ``R``, ``D`` and ``k``
      of each fracture, as :meth:`cells` returns them for cells (U and M views).
    - ``z_sign``: the factor that turns TVD into the z of the reservoir's VTK output,
      stored as ``WellGeometry.vtk_z``; 1 if absent, unused for S, C, SR and TR.
    - ``default_trajectory()``: the trajectory for ``trajectory=None``. Of the library
      views, only TR without explicit depths has one; others raise ``ValueError``.

    :ivar family: ``'S'``, ``'SR'``, ``'TR'``, ``'C'``, ``'U'`` or ``'M'`` for the
        library views, which get family-specific rules, or a name of your own.
    :ivar node_depth: Default rule for EPM node depths: ``'path'`` (the TVD of the
        trajectory) or ``'cell'`` (the engine depth of the cell).
    """

    family: str
    node_depth: str

    def trace(self, trajectories, node_depth: str | None = None):
        """
        Trace well trajectories through the cells of the mesh.

        :param trajectories: A :class:`~darts.wells.Trajectory`, or a sequence of them,
            one per well; the library views trace them in one call of the tracer.
        :param node_depth: Rule for EPM node depths, ``'path'`` or ``'cell'``; ``None``
            uses :attr:`node_depth`. On S grids ``'cell'`` warns instead of raising for
            a depth residual above half the cell thickness, and does not shift the
            trajectory if all layers have one depth.
        :return: For one ``Trajectory`` its intervals table, else a list of tables in
            the same order. A table is a dict of numpy arrays with one row per piece of
            a chord (the line between two consecutive stations) in one cell or in no
            cell, ordered by branch and MD:

            - ``branch``, ``chord`` (int32): the branch and the chord in the branch.
            - ``cell`` (int64): the source cell id, -1 for none: i + nx (j + ny k) on S,
              C, SR and TR grids, the matrix cell index in the loader's order on U
              meshes, and the element id on M meshes.
            - ``local`` (int64): the engine cell index, -1 for none or an inactive cell.
            - ``md0``, ``md1``, ``p0``, ``p1``: MDs and points of the piece ends [m],
              linear along the chord.
            - ``flag`` (uint8): bit flags. ``GAP``: no cell, between pieces in cells.
              ``OUTSIDE``: no cell, before or after all pieces in cells. ``OVERLAP``:
              several cells contain the piece; the lowest active id owns it, else the
              lowest id. ``BOUNDARY``: on cell faces. ``DEGENERATE``: no owner can be
              decided (``cell`` is -1). ``INACTIVE``: the cell has no engine cell.
            - ``visit`` (int32): the visit number, from 0 in each well; consecutive
              pieces of a branch in one cell share a visit.
            - ``f_branch``, ``f_chord``, ``f_cell``, ``f_local``, ``f_md0``, ``f_md1``,
              ``f_p0``, ``f_p1``: the same for chord parts in fractures thickened to
              their aperture; ``f_cell`` and ``f_local`` are the fracture's engine id.
            - ``deg_row``, ``deg_cell``: pairs of a ``DEGENERATE`` row and a cell whose
              boundary contains it.
            - ``stats``: the tracer's counters for the call, except that ``n_boundary``,
              ``n_overlap`` and ``n_degenerate`` count the well's rows with that flag.
              On S grids, ``depth_shift`` is subtracted from z before tracing and
              ``depth_residual`` is the largest absolute residual of the well's active
              cells [m]; else both are 0.
        """

    def cells(self, ids, perm_axes: str = "model", frame: str | None = None) -> dict:
        """
        Return the per-cell data for well indices and node depths.

        :param ids: Source cell ids (>= 0), as in the ``cell`` column of :meth:`trace`.
        :param perm_axes: ``'model'``: the tensor that the discretizer simulates. On S
            and C grids, diag(k_I, k_J, k_K): the factors by which K scales the
            two-point flux approximation (TPFA) half transmissibilities of the I, J and
            K faces, relative to K = 1. On U and M meshes, R K Rᵀ. ``'cell'``: the
            diagonal of K (PERMX, PERMY, PERMZ) along the frame axes, as ECLIPSE does.
        :param frame: Cell frame. S and C: ``'hex_ecl'`` (also for ``None``), the
            symmetric ECLIPSE frame of a hexahedron. U and M: ``'moments'`` (also for
            ``None``), the principal axes of the second moments, or ``'hex_ecl'`` for
            hexahedra. SR and TR have no frame and accept only ``None``.
        :return: Dict of arrays with one entry per cell:

            - ``local``, ``depth``: engine index and depth [m], -1 and NaN if inactive.
            - ``residual``: on S grids, the engine depth minus the geometric centre
              depth, minus the median of this over the active cells [m]; else 0.
            - ``lam``: the rock thermal conductivity times (1 - porosity)
              [kJ/(m·day·K)]; ``hcap``: the volumetric heat capacity [kJ/(m³·K)].
            - S, C, U and M: ``R`` (n, 3, 3), rows e1, e2, e3 of the cell frame; ``D``
              (n, 3), the sizes along them [m]; ``k`` (n, 3, 3), the permeability in
              this frame [mD]; ``n_collapsed``, the number of cells with no frame
              (identity ``R``) or no volume.
            - SR and TR: ``k_r``, the radial permeability [mD], and ``r_c``, the radius
              of the centre of the ring-0 cells [m].
        """

    def node_tvd(self, cells, tvd, node_depth: str | None = None) -> np.ndarray:
        """
        Return the depths of EPM well nodes in the engine's depth frame.

        With ``'cell'`` a node takes the engine depth of its cell. With ``'path'`` it
        takes the TVD of its point on the trajectory, plus on S grids the depth residual
        of its cell, so that node and cell differ by their geometric vertical distance.
        On M meshes the depths are the signed mesh z, -TVD if the z axis points up.

        :param cells: Source cell ids of the cells that hold the nodes.
        :param tvd: TVD of the nodes' points on the trajectory [m].
        :param node_depth: ``'path'``, ``'cell'``, or ``None`` for :attr:`node_depth`.
        :return: Depth of each node [m].
        """


def mesh_view(
    reservoir, view: MeshView | None = None, z_down: bool | None = None
) -> MeshView:
    """
    Return the mesh view of a reservoir, cached on the reservoir until :func:`release`.

    :param reservoir: Initialized reservoir (after ``init_reservoir()``).
    :param view: View of your own that implements :class:`MeshView`, which replaces the
        cached view. ``None`` returns the cached view, or builds the library view.
    :param z_down: M meshes only: ``True`` if the mesh z axis points down (z = TVD),
        ``False`` if up (z = -TVD). Required when gravity is off; otherwise the sign of
        ``discr.grav_vec[2]`` gives the direction, and ``z_down`` must agree with it. A
        given ``z_down`` rebuilds the cached view. It is ignored when ``view`` is given.
    :return: The view of the reservoir.
    :raises TypeError: If ``view`` does not implement :class:`MeshView`, or no library
        view matches the type of the reservoir.
    :raises ValueError: If the library view does not support the reservoir or its grid,
        or ``z_down`` is given for a mesh other than M, missing for an M mesh without
        gravity, or contradicts gravity.
    :raises NotImplementedError: For an M reservoir without ``mech_discretizer``.
    """
    if view is not None:
        if not isinstance(view, MeshView):
            raise TypeError(f"view: {type(view).__name__} does not implement MeshView")
        setattr(reservoir, _CACHE, view)
    elif getattr(reservoir, _CACHE, None) is None or z_down is not None:
        setattr(reservoir, _CACHE, _make_view(reservoir, z_down))
    return getattr(reservoir, _CACHE)


def release(reservoir) -> None:
    """Drop the cached view of a reservoir, so that its tracer index can be freed."""
    vars(reservoir).pop(_CACHE, None)


def _make_view(res, z_down):
    """
    Build the library view of ``res``, giving ``z_down`` to an M view. Match the library
    classes most derived first, skipping those of modules not imported, then model-local
    MPFA (M) and TPFA (U) reservoirs by their attributes.
    """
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
    """
    Base class of the library views (see :class:`MeshView` for their methods). A
    subclass sets the cell source ``src`` and ``g2l``, which maps source cell ids to
    engine cell ids (-1 for none), and implements ``_geometry()``.
    """

    family, node_depth = "", "path"

    def __init__(self, reservoir):
        self.reservoir = reservoir

    def default_trajectory(self) -> Trajectory:
        """Raise ``ValueError``: only TR views have a default trajectory."""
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
        """Return the engine ids of the source cells ``cell``, -1 for none."""
        cell = np.asarray(cell, dtype=np.int64)
        return np.where(cell >= 0, self.g2l[np.maximum(cell, 0)], -1).astype(np.int64)

    def _engine(self, name, local):
        """Return ``reservoir.mesh.<name>`` at the engine ids ``local``, NaN for -1."""
        a = np.asarray(getattr(self.reservoir.mesh, name))
        return np.where(local >= 0, a[np.maximum(local, 0)], np.nan)

    def _engine_depth(self, local):
        return self._engine("depth", local)

    def _residual(self, ids):
        return np.zeros(np.shape(ids))

    def _frame(self, xyz, node_depth):
        """Return the trajectory points ``xyz`` in the frame of the cell source."""
        return xyz

    def _raw(self, branches, ptr, xyz):
        return self.src.trace(ptr, xyz)

    def _check(self, table, node_depth):
        table["stats"].update(depth_shift=0.0, depth_residual=0.0)

    def _tables(self, raw, ptr, md, xyz, wptr):
        """
        Split ``raw``, the trace of all branches, into one intervals table per well.
        Branch b has the stations ``ptr[b]`` to ``ptr[b + 1] - 1`` of ``md`` and
        ``xyz``, and well w the branches ``wptr[w]`` to ``wptr[w + 1] - 1``. Raise
        ``RuntimeError`` if the pieces do not cover the MD range of every branch.
        """
        b, k, cell, t0, t1 = (raw[a] for a in ("branch", "chord", "cell", "t0", "t1"))
        i = ptr[b] + k
        md0, md1 = _lerp(md, i, t0), _lerp(md, i, t1)
        same = b[1:] == b[:-1]
        ends = np.flatnonzero(~same)  # the last row of every branch but the last
        first, last = np.r_[0, ends + 1], np.r_[ends, -1]
        # The pieces must cover each branch from its first to its last MD without gaps.
        # Pieces are exact chord fractions, so adjacent pieces meet exactly.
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
        # Fracture ids are engine ids (fracture index on U meshes, element id on M).
        fracs = dict(f_branch=fb, f_chord=fk, f_cell=raw["s_id"], f_local=raw["s_id"])
        fracs.update(f_md0=_lerp(md, fi, ft0), f_md1=_lerp(md, fi, ft1))
        fracs.update(f_p0=_lerp(xyz, fi, ft0), f_p1=_lerp(xyz, fi, ft1))
        degs = dict(deg_row=raw["deg_row"], deg_cell=raw["deg_cell"])
        # Where each well starts among the rows, fracture pieces and DEGENERATE rows
        r0 = np.searchsorted(b, wptr)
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
    Base class of the views of hexahedral grids (S and C). For ``perm_axes='model'``,
    the entry of cell direction d (I, J or K) is Σ_a W_da K_a / Σ_a W_da, with the TPFA
    weights W of ``WellCellSource.frames``: the factor by which K scales the half
    transmissibilities ``A dᵀKn/|d|²`` of the two d faces in ``discretizer.cpp``, where
    d = ±m/2 runs from the cell centre (the corner mean) to the face centre and m joins
    the corner means of the two faces. This is exact for planar faces without faults; on
    S grids the entries equal kx, ky and kz.
    """

    def _geometry(self, ids, perm_axes, frame):
        if frame not in (None, "hex_ecl"):
            raise ValueError(f"{self.family} frames are 'hex_ecl', not {frame!r}")
        f, k = self.src.frames(ids, "hex_ecl"), self._k3(ids)
        if perm_axes == "model":  # K_d where the W_d sum, about twice the volume, is 0
            w, s = f["W"], f["W"].sum(axis=2, keepdims=True)
            u = np.divide(w, s, out=np.zeros_like(w) + np.eye(3), where=s != 0)
            t = (u * k[:, None]).sum(axis=2)
            # Strong skew and anisotropy can make t negative, where the TPFA has no
            # positive transmissibility: use 0. projection_cf rejects negative or NaN K.
            k = np.where((k >= 0).all(axis=1, keepdims=True), np.maximum(t, 0.0), k)
        k = k[:, :, None] * np.eye(3)
        return {"R": f["R"], "D": f["D"], "k": k, "n_collapsed": f["n_collapsed"]}


class _SView(_HexView):
    """
    View of a ``StructReservoir`` (family S). The tracer sees axis-aligned boxes in the
    grid's geometric frame: x and y start at 0, dx depends on i only and dy on j only,
    and the layer faces of each column lie at ``start_z`` plus the cumulative sum of dz.
    Trajectories are shifted by c, the median over the active cells of the engine depth
    (``mesh.depth``) minus the geometric centre depth zc; the shift is exact if the two
    differ by a constant. The residual r = depth - zc - c of a cell is added to the
    depth of its EPM nodes. Tracing a well across a cell with ``|r| > dz/2`` raises
    ``ValueError``, or warns with ``node_depth='cell'``. A negative median depth step
    between vertically adjacent active cells (k counting upward) makes tracing raise
    ``ValueError``. A zero step (one depth for all layers) gives no depth frame;
    ``node_depth='cell'`` then warns and traces without a shift.
    """

    family = "S"

    def __init__(self, res):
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
        if n != l2g.size:  # e.g. local grid refinement (LGR) variants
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
    View of a ``CPG_Reservoir`` (family C): every cell, active or not, from COORD and
    ZCORN, with the corners and triangle-fan faces of opmcpg. MAPAXES is not applied;
    convert map-frame trajectories with ``Trajectory.transformed(mapaxes=...)``.
    """

    family = "C"

    def __init__(self, res):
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
    Base class of the U and M views. It traces in the mesh frame (z = ``z_sign``·TVD)
    and returns frames and tensors in the trajectory frame. Subclasses give the
    permeability ``_K()`` and fracture polygons ``_fracture_rows()`` in the mesh frame.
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
        Return the per-fracture data for the well indices of fracture pieces.

        :param ids: Fracture ids, as in the ``f_cell`` column of :meth:`trace`.
        :return: Dict of arrays with one entry per fracture: ``local`` (the engine
            index, equal to the id), ``depth`` [m], ``aperture`` [m], and ``R``, ``D``
            and ``k`` as :meth:`cells` returns them. ``R`` has e1 and e2 in the fracture
            plane, e1 along the larger extent, and the normal e3. ``D`` holds sqrt(12 λ)
            along e1 and e2, for the eigenvalues λ of the second moments of area, and
            the aperture along e3.
        """
        ids = np.asarray(ids, dtype=np.int64)
        P, a, K = self._fracture_rows(ids)
        R, D = _polygon_frames(P * self._sv)
        k = R @ (K * np.outer(self._sv, self._sv)) @ R.transpose(0, 2, 1)
        out = {"local": ids, "depth": self._engine_depth(ids), "aperture": a}
        return out | {"R": R, "D": np.c_[D, a], "k": k}


class _UView(_PolyView):
    """
    View of an ``UnstructReservoir`` or a model-local TPFA reservoir (family U). The
    source holds the matrix cells in the loader's order (by element type, in the order
    of ``discretizer.geom_order``) and the fracture polygons as surfaces. The engine
    numbers fractures first: matrix cell i has the engine id ``frac_cells_tot + i`` and
    fracture j the id j. The engine depth is ``|z|`` of the cell centre, which is the
    TVD only if all node z are >= 0 or all are <= 0; the view requires this.
    """

    family = "U"

    def __init__(self, res):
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
        if k[0] is None:  # a cached mesh, for which the loader sets no permeability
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
        """
        Return the vertices (n, 4, 3), apertures and permeability tensors of the
        fractures ``ids`` in the mesh frame; a triangle repeats its last vertex. The
        permeability is the parallel-plate a²/12 in mD (times 1e15), as in the loader.
        """
        start, n = self.f_offsets[ids], np.diff(self.f_offsets)[ids]
        corner = start[:, None] + np.minimum(np.arange(4), n[:, None] - 1)
        P, a = self.points[self.f_nodes[corner]], self.aperture[ids]
        return P, a, (a**2 / 12 * 1e15)[:, None, None] * np.eye(3)


class _MView(_PolyView):
    """
    View of an ``UnstructReservoirMech`` with ``mech_discretizer``, or of a model-local
    MPFA reservoir (family M). The source references the MATRIX elements of the gmsh
    ``Mesh`` (source cell c is element c) and holds the FRACTURE elements as surfaces;
    engine ids are element ids. The engine depth is the signed centroid z, read from
    ``discr_mesh.centroids`` because ``mesh.depth`` gets it from ``init_wells()`` only
    after the wells are set, and in ``UnstructReservoirMech`` only for the matrix cells.
    """

    family, node_depth = "M", "cell"

    def __init__(self, res, z_down=None):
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
        """
        Return the signed centroid z of all elements, read once: the binding copies the
        Mesh's ``centroids``, ``elems`` and ``nodes`` into new lists on every access.
        """
        return np.array([c.values[2] for c in self.mesh.centroids])

    @cached_property
    def _corners(self):
        """
        Return the vertices (n, 4, 3) of all FRACTURE elements from ``f0`` on, in the
        mesh frame, computed once; a triangle repeats its last vertex.
        """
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
        """
        Return the vertices, apertures and permeability tensors of the fractures ``ids``
        in the mesh frame, with apertures from ``Mesh.init_apertures`` and tensors from
        ``discr.perms``, or the parallel-plate 1e15·a²/12 in mD for ids past its end.
        """
        P = self._corners[ids - self.f0]
        ap = np.asarray(self.mesh.init_apertures, dtype=float)
        a = np.full(ids.size, ap[0]) if ap.size == 1 else ap[ids - self.f0]
        K = (a**2 / 12 * 1e15)[:, None, None] * np.eye(3)
        held = ids < len(self.reservoir.discr.perms)
        K[held] = self._K(ids[held])
        return P, a, K


class _RadialView(_View):
    """
    Base class of the views of radial grids (SR and TR). The well has no laterals and
    runs along the grid axis through the innermost (ring-0) cell of each layer (SR) or
    segment (TR). ``_axis()`` gives the MDs that cut a branch into pieces; a piece lies
    in layer or segment n if the axial coordinate of its midpoint (TVD on SR, MD on TR)
    is in [faces[n], faces[n + 1]), else in no cell.
    """

    def __init__(self, res):
        super().__init__(res)
        self.g2l = np.asarray(res.discretizer.global_to_local, dtype=np.int64)
        self.ring0 = np.arange(res.nz) * res.nx

    def _raw(self, branches, ptr, xyz):
        parts = []
        for i, b in enumerate(branches):
            if b.parent != -1:  # a lateral; radial grids have one axis only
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
    View of a ``StructRadialReservoir`` (family SR): rings around a vertical axis. A
    well must be a vertical main bore, with x and y constant within 1e-6 m. It is cut at
    the layer faces, the ring-0 engine depths ± dz/2, which must increase with k.
    """

    family = "SR"

    def __init__(self, res):
        super().__init__(res)
        depth = self._engine_depth(self._local(self.ring0))
        dz = res.discretizer.len_cell_zdir[0, 0]
        # Use the layer tops and the last bottom, so adjacent layers share one face.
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
        return cuts, self.faces, z  # pieces go to layers by their TVD


class _TRView(_RadialView):
    """
    View of a ``TrajectoryRadialReservoir`` (family TR): rings swept along the polyline
    ``reservoir.xyz_nodes``. A well must be a main bore that passes the face points
    ``xyz_nodes`` in order, within 1e-6 m, and is cut at its face MDs, where it first
    passes each face point after the previous one. Tracing raises ``ValueError`` unless
    the MD between faces equals the ``axial_lengths`` (if given; relative tolerance
    1e-9), and the TVD at each segment's mid-MD equals the segment depth within 1e-6 m.
    That depth is the z of the chord centre unless the reservoir has explicit depths.
    """

    family = "TR"

    def __init__(self, res):
        super().__init__(res)
        self.faces = np.asarray(res.xyz_nodes, dtype=float)

    def default_trajectory(self) -> Trajectory:
        """
        Return the trajectory ``'TR axis'`` through the face points, with MDs from 0
        along the ``axial_lengths`` if the reservoir has them, else along the chords.
        Raise ``ValueError`` if a segment depth is over 1e-6 m off its chord centre.
        """
        centres = 0.5 * (self.faces[:-1, 2] + self.faces[1:, 2])
        if np.any(np.abs(self._engine_depth(self._local(self.ring0)) - centres) > 1e-6):
            msg = "TR grid: the TR has explicit depths, so the trajectory must be given"
            raise ValueError(msg + TR_ADVICE)
        lengths = getattr(self.reservoir, "axial_lengths", None)
        md = None if lengths is None else np.r_[0.0, np.cumsum(lengths)]
        return Trajectory.from_xyz(self.faces, md, name="TR axis")

    def _axis(self, b):
        a, d, k0, last = b.xyz[:-1], np.diff(b.xyz, axis=0), 0, -np.inf
        mf = np.empty(len(self.faces))  # face MDs, each found after the previous face
        for f, p in enumerate(self.faces):
            u = np.clip(((p - a[k0:]) * d[k0:]).sum(1) / (d[k0:] ** 2).sum(1), 0, 1)
            off = np.linalg.norm(a[k0:] + u[:, None] * d[k0:] - p, axis=1)
            md = b.md[k0:-1] + u * np.diff(b.md[k0:])
            on = np.flatnonzero(off <= 1e-6)
            if not on.size:
                after = f" after face {f - 1}" if f else ""
                msg = f"TR grid: face {f} at {p} is not on the trajectory{after}"
                raise ValueError(msg + TR_ADVICE)
            on = on[md[on] > last]  # chord k0 also extends before the previous face
            if not on.size:  # e.g. a trajectory along the TR axis in reverse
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
        return mf, mf, b.md  # cut at the face MDs; pieces go to segments by MD


def _lerp(a, i, t):
    """Return ``a[i] + t (a[i + 1] - a[i])``, exactly ``a[i + 1]`` where t = 1."""
    t = t[:, None] if a.ndim == 2 else t
    return np.where(t == 1, a[i + 1], a[i] + t * (a[i + 1] - a[i]))


def _at(b, md):
    """Return the points of branch ``b`` at the MDs ``md``, linear along its chords."""
    k = np.clip(np.searchsorted(b.md, md, "right") - 1, 0, b.md.size - 2)
    return _lerp(b.xyz, k, (md - b.md[k]) / (b.md[k + 1] - b.md[k]))


def _md_pieces(md, cuts):
    """
    Cut a branch with station MDs ``md`` at its stations and at the ``cuts`` farther
    than 1e-9 m from them. Return each piece's chord and chord fractions t0, t1.
    """
    cuts = cuts[(cuts > md[0]) & (cuts < md[-1])]
    j = np.searchsorted(md, cuts)
    m = np.union1d(md, cuts[np.minimum(md[j] - cuts, cuts - md[j - 1]) > 1e-9])
    k = np.minimum(np.searchsorted(md, m[:-1], "right") - 1, md.size - 2)
    span = md[k + 1] - md[k]
    return k, (m[:-1] - md[k]) / span, (m[1:] - md[k]) / span


def _no_cell_flags(cell):
    """
    Return the flags of a branch's pieces in cells ``cell``: 0 in a cell, else ``GAP``
    between pieces in cells and ``OUTSIDE`` before the first or after the last.
    """
    on, n = np.flatnonzero(cell >= 0), np.arange(cell.size)
    inner = (n > on[0]) & (n < on[-1]) if on.size else np.zeros(cell.size, bool)
    return np.where(cell >= 0, 0, np.where(inner, GAP, OUTSIDE)).astype(np.uint8)


def _csr(blocks):
    """
    Concatenate blocks of equal-length rows of node ids into compressed sparse row (CSR)
    arrays: int64 row offsets from 0 and the node ids.
    """
    sizes = [np.zeros(0)] + [np.full(len(b), b.shape[1]) for b in blocks]
    nodes = np.concatenate([np.zeros(0)] + [np.ravel(b) for b in blocks])
    offsets = np.r_[0, np.cumsum(np.concatenate(sizes))]
    return offsets.astype(np.int64), nodes.astype(np.int64)


def _moment_frames(m6, K):
    """
    Compute the frames R (n, 3, 3), with rows e1, e2, e3, and the sizes D (n, 3) [m] of
    cells from their central second moments per unit volume M, given as ``m6`` (n, 6) in
    the order xx, xy, xz, yy, yz, zz [m²]. The axes are the eigenvectors of M. Where
    eigenvalues agree within 1e-9 tr(M), as in a cube, the eigenspace axes are turned to
    diagonalize the permeability ``K`` (n, 3, 3, same frame) there, unless K is
    isotropic on it: the connection factor of a bent completion group depends on that
    choice (``well_index.projection_lengths``). The axes are then ordered and signed to
    lie closest to +x, +y and +z. The sizes are sqrt(12 λ) for the eigenvalues λ, the
    edges of a box.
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
    Compute the frames R (n, 3, 3) and in-plane sizes (n, 2) [m] of fracture polygons
    with vertices ``P`` (n, 4, 3) from their second moments of area (see
    ``_PolyView.fractures``). As in the tracer, a quadrilateral is the fan of 4
    triangles around its centre ((v0 + v2) + (v1 + v3)) / 4; a triangle, given as
    (v0, v1, v2, v2), is covered exactly by the same fan.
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
