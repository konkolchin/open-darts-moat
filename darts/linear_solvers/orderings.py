"""Cell (block-row) orderings for the linear system.

A permutation here is an int32 array ``perm`` with ``perm[k]`` = the ORIGINAL
block row (cell) placed at position ``k`` of the reordered system, the form
``GPUSolverSpec.cell_order`` takes. The GPU chain applies it symmetrically (block
rows and columns), so the solution comes back in the original cell order; what
changes is the elimination order of the ILU(0) stage and with it the length of
the dependency chain of its triangular solves.

Cells of a structured grid are numbered with ``i`` (x) fastest, then ``j``, then
``k``: ``cell = i + nx * (j + ny * k)``. Extra block rows after the reservoir
cells (well blocks) keep their place at the end.
"""

import numpy as np


def natural_permutation(n: int) -> np.ndarray:
    """Identity ordering of ``n`` block rows."""
    if n < 0:
        raise ValueError(f"n must be >= 0, got {n}")
    return np.arange(n, dtype=np.int32)


def tile_red_black_permutation(
    nx: int,
    ny: int,
    nz: int = 1,
    tile: int = 16,
    n_extra: int = 0,
    local_to_global=None,
) -> np.ndarray:
    """Red-black ordering of cubic tiles of the cells of a structured grid.

    The grid is cut into ``tile x tile x tile`` tiles (partial tiles at the
    upper edges; on one layer, ``tile x tile`` tiles of the plane), coloured
    ``((i // tile) + (j // tile) + (k // tile)) % 2``. The colour-0 cells come
    first, then the colour-1 cells, each group in natural order, so cells inside
    a tile keep their natural relative order. Tiles of one colour touch only at
    edges and corners, which a 5- or 7-point stencil does not couple, so an
    ILU(0) triangular solve eliminates the colour-0 tiles in parallel and then
    the colour-1 tiles: at most ``3 * tile - 2 + min(nz, tile)`` levels, reached
    once ``nx, ny >= 2 * tile`` (``3 * tile - 1`` on one layer, ``4 * tile - 2``
    once ``nz >= tile``), instead of the ``nx + ny + nz - 2`` of the natural order.
    An MPFA stencil or fault (non-neighbour) connections couple tiles of one
    colour, which keeps the order valid but adds levels. An unstructured mesh
    needs another ordering.

    :param n_extra: block rows after the reservoir blocks (well blocks),
        appended last in their original order.
    :param local_to_global: grid cell of every reservoir block (``None`` = block k
        is cell k); needed when the mesh drops inactive cells, e.g.
        ``reservoir.discretizer.local_to_global`` (``StructReservoir``) or
        ``reservoir.discr_mesh.local_to_global`` (``CPG_Reservoir``).
    :returns: int32 array, one entry per reservoir block plus ``n_extra``.
    """
    for name, value in (("nx", nx), ("ny", ny), ("nz", nz), ("tile", tile)):
        if value < 1:
            raise ValueError(f"{name} must be >= 1, got {value}")
    if n_extra < 0:
        raise ValueError(f"n_extra must be >= 0, got {n_extra}")
    n_cells = nx * ny * nz
    if local_to_global is None:
        local_to_global = np.arange(n_cells)
    cells = np.asarray(local_to_global)
    if cells.size and not 0 <= cells.min() <= cells.max() < n_cells:
        raise ValueError(f"local_to_global must hold grid cells 0..{n_cells - 1}")
    i = cells % nx
    j = (cells // nx) % ny
    k = cells // (nx * ny)
    colour = ((i // tile) + (j // tile) + (k // tile)) % 2
    # blocks of colour 0, then of colour 1, each in natural cell order
    blocks = np.lexsort((cells, colour))
    extra = cells.size + np.arange(n_extra)
    return np.concatenate([blocks, extra]).astype(np.int32)
