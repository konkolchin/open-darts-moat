"""darts.linear_solvers.orderings: cell permutations for the GPU chain.

Pure numpy, no compiled extension needed.
"""

import numpy as np
import pytest

from darts.linear_solvers.orderings import (
    natural_permutation,
    tile_red_black_permutation,
)


def _ilu0_levels(nx, ny, nz, perm):
    """Level-schedule length of a triangular solve on the 7-point stencil of an
    ``nx x ny x nz`` grid whose cells are eliminated in the order ``perm``."""
    n = nx * ny * nz
    position = np.empty(n, dtype=np.int64)
    position[perm] = np.arange(n)
    level = np.zeros(n, dtype=np.int64)
    for cell in perm:
        i, j, k = cell % nx, (cell // nx) % ny, cell // (nx * ny)
        neighbours = []
        if i > 0:
            neighbours.append(cell - 1)
        if i + 1 < nx:
            neighbours.append(cell + 1)
        if j > 0:
            neighbours.append(cell - nx)
        if j + 1 < ny:
            neighbours.append(cell + nx)
        if k > 0:
            neighbours.append(cell - nx * ny)
        if k + 1 < nz:
            neighbours.append(cell + nx * ny)
        lower = [level[c] for c in neighbours if position[c] < position[cell]]
        level[cell] = 1 + max(lower, default=0)
    return int(level.max())


def test_natural_permutation_is_identity():
    perm = natural_permutation(7)
    assert perm.dtype == np.int32
    assert perm.tolist() == list(range(7))
    assert natural_permutation(0).size == 0
    with pytest.raises(ValueError):
        natural_permutation(-1)


@pytest.mark.parametrize("nx,ny,nz,tile,n_extra", [(5, 4, 1, 2, 0), (33, 17, 3, 16, 2)])
def test_tile_rb_is_a_permutation(nx, ny, nz, tile, n_extra):
    perm = tile_red_black_permutation(nx, ny, nz, tile, n_extra)
    n = nx * ny * nz + n_extra
    assert perm.dtype == np.int32
    assert perm.shape == (n,)
    assert np.array_equal(np.sort(perm), np.arange(n))


@pytest.mark.parametrize("nz", [2, 7])
def test_tile_rb_colouring_and_order(nz):
    nx, ny, tile = 7, 5, 3
    perm = tile_red_black_permutation(nx, ny, nz, tile)
    cells = np.arange(nx * ny * nz)
    i, j, k = cells % nx, (cells // nx) % ny, cells // (nx * ny)
    colour = ((i // tile) + (j // tile) + (k // tile)) % 2
    n0 = int((colour == 0).sum())
    first, second = perm[:n0], perm[n0:]
    # colour-0 cells first, colour-1 cells after, both groups in natural order
    assert np.all(colour[first] == 0)
    assert np.all(colour[second] == 1)
    assert np.all(np.diff(first) > 0)
    assert np.all(np.diff(second) > 0)
    # layers of one k-tile share the plane colouring: layer 1 is layer 0 shifted
    layer = nx * ny
    assert np.array_equal(
        first[first < layer] + layer, first[(first >= layer) & (first < 2 * layer)]
    )
    if nz > tile:
        # the next k-tile flips the colours of the plane
        assert np.array_equal(
            first[first < layer] + tile * layer,
            second[(second >= tile * layer) & (second < (tile + 1) * layer)],
        )


def test_tile_rb_extra_rows_last_in_order():
    nx, ny, n_extra = 6, 6, 3
    perm = tile_red_black_permutation(nx, ny, tile=2, n_extra=n_extra)
    assert perm[-n_extra:].tolist() == [36, 37, 38]
    assert perm[:-n_extra].max() < nx * ny


def test_tile_rb_numbers_only_the_mesh_blocks():
    # inactive cells: the full-grid order restricted to the active cells, in the
    # block numbering of the mesh (natural or any other), well blocks last
    nx, ny, nz, tile = 7, 5, 4, 3
    rng = np.random.default_rng(0)
    active = rng.random(nx * ny * nz) < 0.7
    full = tile_red_black_permutation(nx, ny, nz, tile)
    natural = np.flatnonzero(active)
    n = natural.size
    for local_to_global in (natural, rng.permutation(natural)):
        perm = tile_red_black_permutation(nx, ny, nz, tile, 2, local_to_global)
        block = np.empty(nx * ny * nz, dtype=np.int64)
        block[local_to_global] = np.arange(n)
        assert perm.dtype == np.int32
        assert perm.tolist() == block[full[active[full]]].tolist() + [n, n + 1]
    with pytest.raises(ValueError):
        tile_red_black_permutation(4, 4, local_to_global=[0, 5, -1])


def test_tile_rb_degenerate_tile_covers_grid():
    # one tile covering the whole plane = natural order
    perm = tile_red_black_permutation(4, 3, tile=16)
    assert perm.tolist() == list(range(12))


def test_tile_rb_rejects_bad_sizes():
    with pytest.raises(ValueError):
        tile_red_black_permutation(0, 4)
    with pytest.raises(ValueError):
        tile_red_black_permutation(4, 4, tile=0)
    with pytest.raises(ValueError):
        tile_red_black_permutation(4, 4, n_extra=-1)


# nx, ny >= 2 * tile: the bound of the docstring is reached
@pytest.mark.parametrize(
    "nx,ny,nz,tile",
    [(32, 32, 1, 8), (48, 48, 1, 16), (16, 16, 4, 8), (16, 16, 8, 4), (12, 12, 12, 4)],
)
def test_tile_rb_shortens_the_level_chain(nx, ny, nz, tile):
    natural = _ilu0_levels(nx, ny, nz, natural_permutation(nx * ny * nz))
    assert natural == nx + ny + nz - 2
    tiled = _ilu0_levels(nx, ny, nz, tile_red_black_permutation(nx, ny, nz, tile))
    assert tiled == 3 * tile - 2 + min(nz, tile)
    assert tiled < natural
