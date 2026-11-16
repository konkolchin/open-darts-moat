"""Shared helpers of the well-trajectory tests: tensor grids as tracer cell sources (box, corner point, and
hexahedra, tetrahedra or prisms as polyhedral rows), corner-point corners in numpy, a trace wrapper, the slow
lane and a loader of model files."""

import importlib.util
import os

import numpy as np
import pytest

slow = pytest.mark.skipif(
    os.environ.get("DARTS_SLOW_TESTS") != "1", reason="slow lane: DARTS_SLOW_TESTS=1"
)


def load(path, name):
    """The module of a Python file (a model's model.py), imported under name."""
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# VTK corner (i, j, k) offsets of a hexahedron and the 6-tet (Kuhn, conforming) and 2-prism splits
HEX_IJK = np.array(
    [
        [0, 0, 0],
        [1, 0, 0],
        [1, 1, 0],
        [0, 1, 0],
        [0, 0, 1],
        [1, 0, 1],
        [1, 1, 1],
        [0, 1, 1],
    ]
)
TETS = [
    (0, 1, 2, 6),
    (0, 2, 3, 6),
    (0, 3, 7, 6),
    (0, 7, 4, 6),
    (0, 4, 5, 6),
    (0, 5, 1, 6),
]
PRISMS = [(0, 1, 2, 4, 5, 6), (0, 2, 3, 4, 6, 7)]


def hex_rows(xe, ye, ze):
    """Nodes and VTK-ordered hexahedra of the tensor grid xe x ye x ze, cell i + nx (j + ny k)."""
    nx, ny, nz = len(xe) - 1, len(ye) - 1, len(ze) - 1
    nodes = np.stack(np.meshgrid(xe, ye, ze, indexing='ij'), axis=-1).reshape(-1, 3)
    k, j, i = (
        a.ravel() for a in np.meshgrid(range(nz), range(ny), range(nx), indexing='ij')
    )
    ijk = np.stack([i, j, k], axis=1)[:, None, :] + HEX_IJK[None]
    return nodes, (ijk[..., 0] * (ny + 1) + ijk[..., 1]) * (nz + 1) + ijk[..., 2]


def cpg_arrays(xe, ye, ze):
    """COORD and ZCORN of the tensor grid with vertical pillars (layer depths ze shared by all columns)."""
    nx, ny, nz = len(xe) - 1, len(ye) - 1, len(ze) - 1
    X, Y = np.meshgrid(xe, ye, indexing='xy')  # pillar (i, j) at row j, column i
    coord = np.stack(
        [X, Y, np.full_like(X, ze[0]), X, Y, np.full_like(X, ze[-1])], axis=-1
    )
    zcorn = np.repeat(
        np.stack([ze[:-1], ze[1:]], axis=1), 4 * nx * ny, axis=1
    )  # (nz, top|bottom)
    return coord.ravel(), zcorn.reshape(nz, 2, 2 * ny, 2 * nx).ravel()


def cpg_corners(coord, zcorn, nx, ny, i, j, k):
    """CPG corners (8, 3) of cell (i, j, k) in CPG order (as Mesh::calc_cell_nodes), for oracles."""
    c = coord.reshape(ny + 1, nx + 1, 6)
    z = zcorn.reshape(-1, 2, 2 * ny, 2 * nx)[k][
        :, 2 * j : 2 * j + 2, 2 * i : 2 * i + 2
    ].reshape(2, 4)
    out = np.empty((8, 3))
    for n in range(8):
        xt, yt, zt, xb, yb, zb = c[j + n // 2 % 2, i + n % 2]
        zz = z[n // 4, n % 4]
        f = 0.0 if zt == zb else (zt - zz) / (zt - zb)
        out[n] = (xt + f * (xb - xt), yt + f * (yb - yt), zz)
    return out


def make_source(kind, xe, ye, ze, meshio_dir=None):
    """Tracer source of the tensor grid: 'box', 'cpg', or 'hex', 'tet', 'prism' rows (written and read back with
    meshio if meshio_dir is given). Returns (source, parent): parent maps source cell -> tensor-grid cell."""
    from darts.discretizer import WellCellSource as W

    xe, ye, ze = (np.asarray(v, dtype=float) for v in (xe, ye, ze))
    nx, ny, nz = len(xe) - 1, len(ye) - 1, len(ze) - 1
    if kind == 'box':
        return W.box(xe, ye, np.broadcast_to(ze, (nx, ny, nz + 1))), np.arange(
            nx * ny * nz
        )
    if kind == 'cpg':
        return W.corner_point(nx, ny, nz, *cpg_arrays(xe, ye, ze)), np.arange(
            nx * ny * nz
        )
    nodes, hexes = hex_rows(xe, ye, ze)
    split = {'hex': [tuple(range(8))], 'tet': TETS, 'prism': PRISMS}[kind]
    rows = np.concatenate([hexes[:, s] for s in split])
    parent = np.tile(np.arange(len(hexes)), len(split))
    if meshio_dir is not None:
        import meshio

        name = {'hex': 'hexahedron', 'tet': 'tetra', 'prism': 'wedge'}[kind]
        path = str(meshio_dir / f'{kind}.vtu')
        meshio.write(path, meshio.Mesh(nodes, [(name, rows)]))
        m = meshio.read(path)
        nodes, rows = m.points, m.cells_dict[name]
    return cells_source(nodes, rows), parent


def cells_source(nodes, rows):
    """Polyhedral source from a list or array of node-id rows."""
    from darts.discretizer import WellCellSource as W

    rows = [np.asarray(r, dtype=np.int64) for r in rows]
    offsets = np.cumsum([0] + [len(r) for r in rows])
    return W.cells(np.asarray(nodes, dtype=float), offsets, np.concatenate(rows))


def trace(src, *lines, n_threads=0):
    """Trace polylines (each (n, 3)) as branches 0, 1, ...; adds per piece its length, end points and start/end
    MD (cumulative chord length)."""
    lines = [np.asarray(v, dtype=float) for v in lines]
    xyz = np.concatenate(lines)
    ptr = np.cumsum([0] + [len(v) for v in lines])
    r = src.trace(ptr, xyz, n_threads=n_threads)
    i0 = ptr[r['branch']] + r['chord']
    d = xyz[i0 + 1] - xyz[i0]
    r['length'] = (r['t1'] - r['t0']) * np.linalg.norm(d, axis=1)
    r['p0'] = xyz[i0] + r['t0'][:, None] * d
    r['p1'] = xyz[i0] + r['t1'][:, None] * d
    md = np.concatenate(
        [np.r_[0, np.cumsum(np.linalg.norm(np.diff(v, axis=0), axis=1))] for v in lines]
    )
    r['md0'] = md[i0] + r['t0'] * (md[i0 + 1] - md[i0])
    r['md1'] = md[i0] + r['t1'] * (md[i0 + 1] - md[i0])
    return r
