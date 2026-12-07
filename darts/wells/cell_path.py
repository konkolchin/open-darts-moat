"""
Build a smooth well path through a given sequence of cells with
``path_through_cells()``, for wells known only by the cells they are completed in, such
as the COMPDAT records of a deck without a directional survey.
"""

import numpy as np

from darts.wells.trajectory import Trajectory

TIE = 1e-8  # tie-break weight of the squared box coordinates of the waypoints


def path_through_cells(view, cells, points, shrink=0.8, spacing=2.0, rounds=8):
    """
    Compute the stations of a smooth path that passes through the given cells in order.

    A polyline through the cell centres turns at every cell where consecutive cells step
    along different grid axes, by about 90 degrees for a deviated well whose completed
    cells form a staircase in a grid not aligned with the well. Instead, each cell holds
    one waypoint that can move in a box around the cell's point, with the box edges
    along the cell's axes. The waypoints minimize the sum of 1 - cos(turn angle) over
    the polyline through them. The path is the natural cubic spline through the
    waypoints, parametrized by chord length, and it is traced to check that it visits
    every cell.

    :param view: Mesh view of the reservoir from ``mesh_view(reservoir)``, with cell
        frames: the S, C, U and M views have them, the radial (SR, TR) views do not.
    :param cells: Ids of the cells in path order, as in the ``cell`` column of a trace:
        i + nx·(j + ny·k) with zero-based i, j and k on S and C grids.
    :param points: Points inside the cells (n, 3), for example their centroids, in the
        trajectory frame with z = TVD [m].
    :param shrink: Half-size of a waypoint's box along each cell axis, as a fraction of
        the cell's half-size.
    :param spacing: Approximate largest distance between consecutive stations [m];
        every waypoint is also a station.
    :param rounds: Number of times the boxes of missed cells are halved before a missed
        cell's waypoint is fixed at its point.
    :return: Stations (m, 3) [m] from the first cell's waypoint to the last cell's, for
        ``Trajectory.from_xyz()``. For fewer than three cells, a copy of ``points``.
    :raises ValueError: If ``points`` does not have the shape (len(cells), 3), the view
        has no cell frames, or the path misses cells even with their points as
        waypoints.
    """
    from scipy.interpolate import CubicSpline
    from scipy.optimize import minimize

    cells, p = np.asarray(cells, dtype=np.int64), np.asarray(points, dtype=float)
    if p.shape != (cells.size, 3):
        raise ValueError(f"points: shape ({cells.size}, 3) expected, not {p.shape}")
    if cells.size < 3:  # no turn to remove
        return p.copy()
    geo = view.cells(cells)
    if "R" not in geo:
        raise ValueError(f"{view.family} view: path_through_cells needs cell frames")
    half, bounds = shrink * geo["D"] / 2, [(-1.0, 1.0)] * p.size
    for r in range(rounds + 2):
        a = geo["R"].transpose(0, 2, 1) * half[:, None, :]  # box coordinates -> offset
        x = minimize(
            _turns, np.zeros(p.size), (p, a), "L-BFGS-B", True, bounds=bounds
        ).x
        w = p + np.einsum("kia,ka->ki", a, x.reshape(-1, 3))
        s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(w, axis=0), axis=1))]
        grid = np.linspace(0.0, s[-1], int(np.ceil(s[-1] / spacing)) + 1)
        grid = grid[np.abs(grid[:, None] - s).min(axis=1) >= 0.01 * spacing]
        stations = CubicSpline(s, w, bc_type="natural")(np.sort(np.r_[grid, s]))
        missed = ~np.isin(cells, view.trace(Trajectory.from_xyz(stations))["cell"])
        if not missed.any():
            return stations
        half[missed] *= 0.5 if r < rounds else 0.0
    raise ValueError(f"the path misses cells {cells[missed].tolist()} at their points")


def _turns(x, p, a):
    """
    Return the objective of ``path_through_cells()`` and its gradient with respect to
    ``x``. The objective is the sum of 1 - cos(turn angle) over the polyline through the
    waypoints ``p + a·u``, where ``u`` is ``x`` as (n, 3), plus ``TIE`` times the sum of
    ``u²``.
    """
    u = x.reshape(-1, 3)
    d = np.diff(p + np.einsum("kia,ka->ki", a, u), axis=0)
    n = np.maximum(np.linalg.norm(d, axis=1), 1e-12)[:, None]
    t = d / n
    g = np.zeros_like(t)  # gradient with respect to the unit chords t
    g[:-1] -= t[1:]
    g[1:] -= t[:-1]
    g = (g - (g * t).sum(axis=1, keepdims=True) * t) / n  # with respect to the chords d
    gw = np.zeros_like(p)
    gw[1:] += g
    gw[:-1] -= g
    f = np.sum(1 - (t[:-1] * t[1:]).sum(axis=1)) + TIE * np.sum(u * u)
    return f, (np.einsum("kia,ki->ka", a, gw) + 2 * TIE * u).ravel()
