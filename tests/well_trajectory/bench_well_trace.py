"""
Performance harness of the exact well tracer (not collected by pytest): an S box grid of 400 x 400 x 60, a faulted
corner-point grid of 250 x 250 x 40 with inclined pillars, a structured-split tetrahedral mesh of 1e6 cells and a
hexahedral mesh with a 1 km core of 10 m cells in a 17 km domain, each with 1,000 random deviated and horizontal
wells of 1-3 km that stay in the reservoir below their kick-off; and one fishbone well (200 subs x 4 laterals of
12 m) on the tetrahedra. Reports source and index build times, the index size, trace times at 1, 8 and 16 threads
(tables checked bitwise equal), pieces in cells per second (and rows per second, OUTSIDE rows included), numpy
post-processing time per piece, the source's resident-set increase (Linux /proc) and the counters as JSON. Run it
on an idle node: `python bench_well_trace.py [--quick]` (`nproc --all`; shells may see nproc = 1).
"""

import argparse
import json
import time

import numpy as np
from conftest import TETS, hex_rows  # this folder is on sys.path when run as a script

from darts.discretizer import WellCellSource as W


def rss_mb():
    with open('/proc/self/status') as f:
        return next(int(v.split()[1]) for v in f if v.startswith('VmRSS:')) / 1024.0


def random_wells(rng, lo, hi, top, thickness, n, step=10.0):
    """n wells with heads in the middle 60 % of the map box [lo, hi], from 200 m above the reservoir top `top(x, y)`:
    vertical to a kick-off in the upper half of the reservoir, then 1-3 km of hold: horizontal (90 +- 2 degrees,
    undulating) for every second well, else deviated with a TVD drop of 30-90 % of the thickness left (at most
    0.9 of its length); stations every `step` m."""
    lo, hi, out = np.asarray(lo, float), np.asarray(hi, float), []
    for w in range(n):
        x0 = rng.uniform(lo + 0.2 * (hi - lo), hi - 0.2 * (hi - lo))
        z0 = top(*x0)
        kick = z0 + rng.uniform(0.1, 0.5) * thickness
        length, azi = rng.uniform(1000, 3000), rng.uniform(0, 2 * np.pi)
        s = np.arange(0.0, length + step, step)
        drop = rng.uniform(0.3, 0.9) * (z0 + thickness - kick)
        inc = (
            np.radians(90 + 2 * np.sin(s / 300.0))
            if w % 2
            else np.arccos(min(drop / length, 0.9)) + 0 * s
        )
        horiz = np.sin(inc) * step
        leg = np.stack(
            [
                x0[0] + np.cumsum(horiz * np.sin(azi)),
                x0[1] + np.cumsum(horiz * np.cos(azi)),
                kick + np.cumsum(np.cos(inc) * step),
            ],
            axis=1,
        )
        vertical = np.stack(
            [np.full(21, x0[0]), np.full(21, x0[1]), np.linspace(z0 - 200.0, kick, 21)],
            axis=1,
        )
        out.append(np.vstack([vertical, leg]))
    return out


def fishbone(x0, z, n_subs=200, n_lat=4, length=12.0, spacing=5.0):
    """A horizontal main bore along x and n_lat needles of `length` at 90 degrees per sub, 1 m steps."""
    main = np.stack(
        [
            x0[0] + np.arange(n_subs + 2) * spacing,
            np.full(n_subs + 2, x0[1]),
            np.full(n_subs + 2, z),
        ],
        axis=1,
    )
    lines = [main]
    for k in range(1, n_subs + 1):
        for i in range(n_lat):
            a = 2 * np.pi * i / n_lat
            d = np.array([0.0, np.cos(a), np.sin(a)])
            lines.append(main[k] + np.arange(0.0, length + 1.0)[:, None] * d)
    return lines


def post_process(r, xyz, ptr):
    """Representative numpy enrichment of the trace table: MD and end points of pieces, visit ids."""
    i0 = ptr[r['branch']] + r['chord']
    d = xyz[i0 + 1] - xyz[i0]
    md = np.zeros(len(xyz))
    seg = np.linalg.norm(np.diff(xyz, axis=0), axis=1)
    md[1:] = np.cumsum(seg)
    md -= np.repeat(md[ptr[:-1]], np.diff(ptr))
    md0 = md[i0] + r['t0'] * (md[i0 + 1] - md[i0])
    md1 = md[i0] + r['t1'] * (md[i0 + 1] - md[i0])
    p0 = xyz[i0] + r['t0'][:, None] * d
    p1 = xyz[i0] + r['t1'][:, None] * d
    new = np.ones(len(i0), bool)
    new[1:] = (r['cell'][1:] != r['cell'][:-1]) | (r['branch'][1:] != r['branch'][:-1])
    return md0, md1, p0, p1, np.cumsum(new) - 1


def bench(make, wells, threads, extra=None):
    rss0 = rss_mb()
    t = time.perf_counter()
    src = make()
    t_source, rss1 = time.perf_counter() - t, rss_mb()
    t = time.perf_counter()
    st = src.trace(np.array([0, 1]), np.zeros((1, 3)))[
        'stats'
    ]  # no chord: builds the index only
    t_index = time.perf_counter() - t
    xyz = np.concatenate(wells)
    ptr = np.cumsum([0] + [len(w) for w in wells])
    out = {
        'cells': src.n_cells,
        'wells': len(wells),
        'chords': int(len(xyz) - len(wells)),
        'source_s': t_source,
        'source_mb': rss1 - rss0,
        'index_s': t_index,
        'index_mb': st['index_bytes'] / 2**20,
    }
    ref = None
    for nt in threads:
        t = time.perf_counter()
        r = src.trace(ptr, xyz, n_threads=nt)
        dt = out[f'trace_s_{nt}'] = time.perf_counter() - t
        out[f'pieces_in_cells_per_s_{nt}'] = (r['cell'] >= 0).sum() / dt
        out[f'rows_per_s_{nt}'] = len(r['cell']) / dt
        ref = ref or r
        assert all(
            r[k].tobytes() == ref[k].tobytes()
            for k in ('branch', 'chord', 'cell', 't0', 't1', 'flag')
        ), nt
    t = time.perf_counter()
    post_process(r, xyz, ptr)
    out['post_us_per_piece'] = 1e6 * (time.perf_counter() - t) / len(r['cell'])
    out.update(
        rows=len(r['cell']),
        pieces_in_cells=int((r['cell'] >= 0).sum()),
        stats=r['stats'],
    )
    if extra:
        t = time.perf_counter()
        f = src.trace(
            np.cumsum([0] + [len(v) for v in extra]),
            np.concatenate(extra),
            n_threads=threads[-1],
        )
        out.update(
            fishbone_s=time.perf_counter() - t,
            fishbone_branches=len(extra),
            fishbone_rows=len(f['cell']),
        )
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument(
        '--quick', action='store_true', help='grids and well counts divided by about 10'
    )
    ap.add_argument('--threads', default='1,8,16')
    args = ap.parse_args()
    q = 0.1 if args.quick else 1.0
    threads = [int(v) for v in args.threads.split(',')]
    rng = np.random.default_rng(2026)
    n_wells = int(1000 * q)
    report = {}

    n = int(400 * np.sqrt(q))

    def box():
        dz = 2.0 + rng.uniform(0, 3, (n, n, 60))
        z = 2000.0 + 0.02 * np.arange(n)[:, None, None] * 25.0
        z = z + np.concatenate([np.zeros((n, n, 1)), np.cumsum(dz, axis=2)], axis=2)
        return W.box(np.arange(n + 1) * 25.0, np.arange(n + 1) * 25.0, z)

    wells = random_wells(
        rng, [0, 0], [n * 25.0] * 2, lambda x, y: 2000.0 + 0.02 * x, 200.0, n_wells
    )
    report[f'S_box_{n}x{n}x60'] = bench(box, wells, threads)

    n = int(250 * np.sqrt(q))

    def cpg():
        x, y = np.meshgrid(np.arange(n + 1) * 40.0, np.arange(n + 1) * 40.0)
        coord = np.stack(
            [x, y, 0 * x + 1800, x + 0.05 * y, y - 0.05 * x, 0 * x + 2600], axis=-1
        )  # inclined pillars
        xc = np.repeat(np.arange(n) * 40.0, 2) + np.tile(
            [0, 40.0], n
        )  # x (and y) of the ZCORN columns (rows)
        throw = 15.0 * ((np.arange(2 * n) // 2) >= n // 2)  # fault along i = n / 2
        top = 2000.0 + 0.03 * xc[None, :] + 0.02 * xc[:, None] + throw[None, :]
        p = (
            np.arange(2 * n) + 1
        ) // 2  # pillar of each ZCORN row and column: corners shared off the fault
        dz = rng.uniform(3, 8, (40, n + 1, n + 1))[:, p][:, :, p]
        depth = top[None] + np.cumsum(
            np.vstack([np.zeros((1, 2 * n, 2 * n)), dz]), axis=0
        )
        return W.corner_point(
            n, n, 40, coord.ravel(), np.stack([depth[:-1], depth[1:]], axis=1).ravel()
        )

    wells = random_wells(
        rng,
        [0, 0],
        [n * 40.0] * 2,
        lambda x, y: 2000.0 + 0.03 * x + 0.02 * y,
        200.0,
        n_wells,
    )
    report[f'C_cpg_{n}x{n}x40'] = bench(cpg, wells, threads)

    n = int(55 * q ** (1 / 3))

    def tets():
        e = np.linspace(0.0, 2000.0, n + 1)
        nodes, hexes = hex_rows(e, e, e + 1000.0)
        rows = np.concatenate([hexes[:, t] for t in TETS])
        return W.cells(nodes, np.arange(0, 4 * len(rows) + 1, 4), rows.ravel())

    wells = random_wells(
        rng, [0, 0], [2000.0] * 2, lambda x, y: 1000.0, 2000.0, n_wells
    )
    report[f'M_tets_{6 * n**3}'] = bench(
        tets, wells, threads, extra=fishbone((100.0, 1000.0), 2000.0)
    )

    n = int(100 * np.sqrt(q))

    def graded():
        h = 1000.0 / n
        d = h * 1.3 ** np.arange(1, 21)
        e = np.r_[-np.cumsum(d)[::-1], np.arange(n + 1) * h, 1000.0 + np.cumsum(d)]
        nodes, hexes = hex_rows(e, e, 2000.0 + np.arange(21) * 5.0)
        return W.cells(nodes, np.arange(0, 8 * len(hexes) + 1, 8), hexes.ravel())

    wells = random_wells(rng, [0, 0], [1000.0] * 2, lambda x, y: 2000.0, 100.0, n_wells)
    report[f'U_graded_{(n + 40) ** 2 * 20}'] = bench(graded, wells, threads)
    print(json.dumps(report, indent=1))


if __name__ == '__main__':
    main()
