"""Cell (block-row) orderings for the linear system.

A permutation here is an int32 array ``perm`` with ``perm[k]`` = the ORIGINAL
block row (cell) placed at position ``k`` of the reordered system, the form
``GPUSolverSpec.cell_perm`` takes. The GPU chain applies it symmetrically (block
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
    nx: int, ny: int, nz: int = 1, tile: int = 16, n_extra: int = 0
) -> np.ndarray:
    """Red-black ordering of cubic tiles of cells.

    The grid is cut into ``tile x tile x tile`` tiles (partial tiles at the
    upper edges; on one layer, ``tile x tile`` tiles of the plane), coloured
    ``((i // tile) + (j // tile) + (k // tile)) % 2``. The colour-0 cells come
    first, then the colour-1 cells, each group in natural order, so cells inside
    a tile keep their natural relative order. Tiles of one colour touch only at
    edges and corners, which a 5- or 7-point stencil does not couple, so an
    ILU(0) triangular solve eliminates the colour-0 tiles in parallel and then
    the colour-1 tiles: ``3 * tile - 2 + min(nz, tile)`` levels (``3 * tile - 1``
    on one layer, ``4 * tile - 2`` once ``nz >= tile``) instead of the
    ``nx + ny + nz - 2`` of the natural order.

    :param n_extra: block rows after the ``nx * ny * nz`` cells (well blocks),
        appended last in their original order.
    :returns: int32 array of length ``nx * ny * nz + n_extra``.
    """
    for name, value in (("nx", nx), ("ny", ny), ("nz", nz), ("tile", tile)):
        if value < 1:
            raise ValueError(f"{name} must be >= 1, got {value}")
    if n_extra < 0:
        raise ValueError(f"n_extra must be >= 0, got {n_extra}")
    n_cells = nx * ny * nz
    cells = np.arange(n_cells, dtype=np.int32)
    i = cells % nx
    j = (cells // nx) % ny
    k = cells // (nx * ny)
    colour = ((i // tile) + (j // tile) + (k // tile)) % 2
    extra = n_cells + np.arange(n_extra, dtype=np.int32)
    return np.concatenate([cells[colour == 0], cells[colour == 1], extra]).astype(
        np.int32
    )
