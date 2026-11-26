"""
Smooth well paths through given cells, for wells known by their completed cells only,
such as the COMPDAT records of a deck without a survey.
"""

import numpy as np

from darts.wells.trajectory import Trajectory

TIE = 1e-8  # weight of the squared box coordinates of the waypoints, a tie-break


def path_through_cells(view, cells, points, shrink=0.8, spacing=2.0, rounds=8):
    """
    Stations of a smooth path through cells, in their order.

    A polyline through the cells' centres turns at every cell where consecutive cells
    step along different grid axes, by about 90 degrees per cell for a deviated well
    whose completions make a staircase in a grid not aligned with it. Here each cell
    holds one waypoint, free in a box of the cell's frame around its point (view.cells:
    the frame rows R and half-sizes shrink·D/2). The waypoints minimize the sum of
    1 - cos of the turn angles of the polyline through them, and the path is the
    natural cubic spline through them in chord length, sampled every ``spacing`` metres
    and at the waypoints. The path is traced: a cell it misses gets half its box, and
    after ``rounds`` rounds its point as its waypoint.

    :param view: MeshView of the reservoir, of a family whose cells() gives frames (S,
        C, U, M).
    :param cells: Source ids of the cells (as the intervals' cell), in path order.
    :param points: Points (n, 3) inside the cells, e.g. their centroids, in the
        trajectory frame (z = TVD) [m].
    :param shrink: Largest move of a waypoint from its point along each frame axis, as a
        fraction of the cell's half-size.
    :param spacing: Largest station spacing along the path [m].
    :param rounds: Rounds of halved boxes before a missed cell takes its point.
    :return: Stations (m, 3) from the first cell's waypoint to the last's; the points for
        fewer than three cells.
    :raises ValueError: for points of another shape than (len(cells), 3), a view without
        cell frames (SR, TR), or cells that the path misses with their points as waypoints.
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
    """The sum of 1 - cos of the turn angles of the polyline through the waypoints
    p + a u (box coordinates u = x as (n, 3)) with the tie-break, and its gradient."""
    u = x.reshape(-1, 3)
    d = np.diff(p + np.einsum("kia,ka->ki", a, u), axis=0)
    n = np.maximum(np.linalg.norm(d, axis=1), 1e-12)[:, None]
    t = d / n
    g = np.zeros_like(t)  # by the unit chords t
    g[:-1] -= t[1:]
    g[1:] -= t[:-1]
    g = (g - (g * t).sum(axis=1, keepdims=True) * t) / n  # by the chords d
    gw = np.zeros_like(p)
    gw[1:] += g
    gw[:-1] -= g
    f = np.sum(1 - (t[:-1] * t[1:]).sum(axis=1)) + TIE * np.sum(u * u)
    return f, (np.einsum("kia,ki->ka", a, gw) + 2 * TIE * u).ravel()
