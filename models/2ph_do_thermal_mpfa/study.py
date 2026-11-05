"""Convergence of the quarter five-spot schemes under grid and time-step refinement, and
profiles along the diagonal.

    python study.py jobs space > space.txt     # n = 16..256 at a fixed Courant number
    python study.py jobs time > time.txt       # n = 64, steps = 32..1024
    xargs -P 16 -L 1 python quarter_five_spot.py --out results < space.txt
    python study.py space results
    python study.py time results
    python study.py profiles results

Errors are L1 norms of the differences between successive refinement levels of one scheme, so no
single reference biases the observed orders, and against the finest level of that scheme. Two
runs are compared on the cells of the coarser one, to which the finer is averaged through a common
fine sampling grid (wedge grids are not nested). Pressure is in bar; water mass fraction z and
saturation Sw are fractions.
"""

import argparse
import glob
import json
import os
from collections import defaultdict
from itertools import product

import matplotlib.tri as mtri
import meshio
import numpy as np
from quarter_five_spot import RUNTIME, L, mesh_name
from scipy.spatial import cKDTree

MESHES = ("hex", "wedge")
N_SAMPLES = 1024  # per side of the sampling grid
FIELDS = ("p", "z", "sw")
REPORTS = (16, 32)  # report steps of quarter_five_spot.run_case: 1000 and 2000 days
# (scheme, time, limiter) of each study; plain BDF2 shows the oscillations MOOD removes
SPACE_SCHEMES = (
    ("spu", "backward_euler", "none"),
    ("weno2", "backward_euler", "none"),
    ("spu", "bdf2", "mood"),
    ("weno2", "bdf2", "mood"),
    ("weno2", "bdf2", "none"),
)
TIME_SCHEMES = (("weno2", "backward_euler", "none"), ("weno2", "bdf2", "mood"), ("weno2", "bdf2", "none"))
SPACE_LEVELS, TIME_N, TIME_STEPS, TIME_TOL = (16, 32, 64, 128, 256), 64, (32, 64, 128, 256, 512, 1024), 1e-6
LABEL = {"backward_euler": "BE", "bdf2": "BDF2", "none": "", "mood": "+MOOD"}
# Profile series of the MPFA runs: orange backward Euler, aqua BDF2; SPU dashed, WENO2 solid
PROFILE_RUNS = (
    ("spu", "backward_euler", "none", dict(color="#eb6834", dashes=(6, 4))),
    ("weno2", "backward_euler", "none", dict(color="#eb6834")),
    ("weno2", "bdf2", "none", dict(color="#1baf7a", dashes=(6, 4))),
    ("weno2", "bdf2", "mood", dict(color="#1baf7a")),
)
T_INIT, DT_INJ = 350.0, 30.0  # [K]


def jobs(kind):
    for mesh, layers in product(MESHES, (False, True)):
        case = f"--mesh {mesh} --flux mpfa" + " --layers" * layers
        if kind == "space":
            for (scheme, time, limiter), n in product(SPACE_SCHEMES, SPACE_LEVELS):
                if n == 256 and (scheme, time, limiter) in (("spu", "bdf2", "mood"), ("weno2", "bdf2", "none")):
                    continue  # comparison only
                threads = 4 if n == 256 else 1
                print(f"{case} --n {n} --scheme {scheme} --time {time} --limiter {limiter} --threads {threads}")
        else:
            for (scheme, time, limiter), steps in product(TIME_SCHEMES, TIME_STEPS):
                print(f"{case} --n {TIME_N} --scheme {scheme} --time {time} --limiter {limiter} --steps {steps} --tol {TIME_TOL:g}")


def cell_at(mesh_file, centroids, x, y):
    """Id of the cell that contains each point (x, y)."""
    if "hex" in os.path.basename(mesh_file):
        ids = cKDTree(centroids[:, :2]).query(np.column_stack((x.ravel(), y.ravel())))[1]
        return ids.reshape(x.shape)
    data = meshio.read(mesh_file)
    cells = data.cells_dict["wedge"]
    # Bottom triangles of the wedges, compressed to the nodes they use: trifinder rejects duplicates
    nodes, triangles = np.unique(cells[:, :3], return_inverse=True)
    triangles = triangles.reshape(-1, 3)
    points = data.points[nodes, :2]
    triangle_cell = cKDTree(centroids[:, :2]).query(points[triangles].mean(axis=1))[1]
    return triangle_cell[mtri.Triangulation(*points.T, triangles).get_trifinder()(x, y)]


def load_records(folder):
    """Run records, with the defaults of the options that older runs did not store."""
    records = []
    for path in glob.glob(os.path.join(folder, "*_*.json")):
        with open(path) as f:
            rec = json.load(f)
        rec.setdefault("time", "backward_euler")
        rec.setdefault("limiter", "none")
        rec.setdefault("steps", 2 * rec["n"])
        rec.setdefault("tol", 1e-4)
        rec["mesh_file"] = os.path.join(folder, mesh_name(rec["mesh"], rec["n"], rec["layers"]) + ".msh")
        records.append(rec)
    return records


class Sampler:
    """Fields of a run as cell averages on the common sampling grid."""

    def __init__(self, folder):
        centres = (np.arange(N_SAMPLES) + 0.5) * L / N_SAMPLES
        self.grid, self.folder, self.ids = np.meshgrid(centres, centres), folder, {}

    def cells(self, rec):
        """Cell of the run at each sampling point."""
        if rec["mesh_file"] not in self.ids:
            data = np.load(os.path.join(self.folder, rec["tag"] + ".npz"))
            self.ids[rec["mesh_file"]] = cell_at(rec["mesh_file"], data["centroids"], *self.grid).ravel()
        return self.ids[rec["mesh_file"]]

    def __call__(self, rec, field):
        return np.load(os.path.join(self.folder, rec["tag"] + ".npz"))[field][self.cells(rec)]


def l1(sample, a, b, field):
    """L1 difference of two runs on the cells of the coarser one, to which the finer is averaged:
    comparing the piecewise-constant fields themselves would add a first-order difference even
    between exact cell averages of a smooth field."""
    coarse, fine = (a, b) if a["cells"] <= b["cells"] else (b, a)
    ids = sample.cells(coarse)
    count = np.bincount(ids)
    restricted = np.bincount(ids, weights=sample(fine, field)) / np.maximum(count, 1)
    return float(np.abs(sample(coarse, field) - restricted[ids]).mean())


def orders(values, ratio=2.0):
    return [np.log(a / b) / np.log(ratio) if a > 0 and b > 0 else np.nan for a, b in zip(values, values[1:])]


def table(groups, sample, key, title):
    """Successive differences, their orders and the difference from the finest run, per group of
    runs that differ in `key` only; one block per report time."""
    for r in REPORTS:
        print(f"\n{title}, {r * RUNTIME / 32:.0f} days: |u_k - u_2k|, order, |u_k - u_finest|")
        print(f"{'mesh':6s}{'case':7s}{'scheme':18s}{key:>6s}{'NI':>7s}{'cuts':>5s}{'MOOD':>6s}" + "".join(f"{f:>24s}" for f in FIELDS))
        for (mesh, layers, scheme, time, limiter), runs in sorted(groups.items()):
            runs = sorted(runs, key=lambda run: run[key])
            diffs = {f: [l1(sample, a, b, f"{f}_{r}") for a, b in zip(runs, runs[1:])] for f in FIELDS}
            for k, run in enumerate(runs):
                row = f"{mesh:6s}{'layers' if layers else 'homog':7s}{scheme.upper() + ' ' + LABEL[time] + LABEL[limiter]:18s}"
                row += f"{run[key]:6d}{run['newton']:7d}{run['wasted_timesteps']:5d}{run.get('mood_passes', 0):6d}"
                for f in FIELDS:
                    d = diffs[f][k] if k < len(runs) - 1 else np.nan
                    o = orders(diffs[f])[k - 1] if 0 < k < len(runs) - 1 else np.nan
                    e = l1(sample, run, runs[-1], f"{f}_{r}") if k < len(runs) - 1 else np.nan
                    row += f"{d:10.2e}{o:6.2f}{e:8.1e}".replace("nan", "  -")
                print(row)


def space(folder):
    sample, groups = Sampler(folder), defaultdict(list)
    for rec in load_records(folder):
        if rec["flux"] == "mpfa" and rec["steps"] == 2 * rec["n"] and rec["tol"] == 1e-4:
            groups[rec["mesh"], rec["layers"], rec["scheme"], rec["time"], rec["limiter"]].append(rec)
    table(groups, sample, "n", "Grid refinement at a fixed Courant number (dt = runtime / 2n)")


def time_refinement(folder, n=TIME_N):
    sample, groups = Sampler(folder), defaultdict(list)
    for rec in load_records(folder):
        if rec["flux"] == "mpfa" and rec["n"] == n and rec["tol"] == TIME_TOL:
            groups[rec["mesh"], rec["layers"], rec["scheme"], rec["time"], rec["limiter"]].append(rec)
    table(groups, sample, "steps", f"Time-step refinement on the n = {n} grids")


def extrema(folder):
    """Saturation range of every run: the residual oil plateau bounds the maximum."""
    print(f"\n{'run':60s}{'Sw min':>9s}{'Sw max':>9s}{'z max':>10s}")
    for rec in sorted(load_records(folder), key=lambda r: r["tag"]):
        data = np.load(os.path.join(folder, rec["tag"] + ".npz"))
        print(f"{rec['tag']:60s}{data['sw_32'].min():9.4f}{data['sw_32'].max():9.4f}{data['z_32'].max():10.6f}")


def profiles(folder, n=64):
    """Water saturation and temperature of the MPFA runs on level n along the diagonal from the
    injector to the producer, the central streamline on isotropic rock, at half and full time;
    dotted lines mark the initial and injected states."""
    import matplotlib.pyplot as plt

    records = {
        (r["mesh"], r["layers"], r["scheme"], r["time"], r["limiter"], r["n"]): r
        for r in load_records(folder)
        if r["flux"] == "mpfa" and r["steps"] == 2 * r["n"] and r["tol"] == 1e-4
    }
    s = (np.arange(N_SAMPLES) + 0.5) * L / N_SAMPLES  # the points (s, s)
    ref = max((k[5] for k in records if k[2:5] == ("weno2", "bdf2", "mood")), default=None)
    runs = [(*r[:3], n, f"MPFA + {r[0].upper()}, {LABEL[r[1]]}{LABEL[r[2]]}", r[3]) for r in PROFILE_RUNS]
    if ref is not None and ref > n:
        runs.append(("weno2", "bdf2", "mood", ref, f"MPFA + WENO2, BDF2+MOOD, {ref}² (reference)", dict(color="#52514e", lw=1.0)))
    for mesh, step in product(MESHES, REPORTS):
        fig, axes = plt.subplots(2, 2, figsize=(11, 6.5), sharex=True, constrained_layout=True)
        for col, layers in enumerate((False, True)):
            for scheme, time, limiter, level, label, style in runs:
                rec = records.get((mesh, layers, scheme, time, limiter, level))
                if rec is None:
                    continue
                data = np.load(os.path.join(folder, rec["tag"] + ".npz"))
                ids = cell_at(rec["mesh_file"], data["centroids"], s, s)
                for ax, field in zip(axes[:, col], ("sw", "t")):
                    ax.plot(np.sqrt(2) * s, data[f"{field}_{step}"][ids], label=label, **{"lw": 1.5, **style})
            axes[0, col].set_title(f"{mesh}, {n}², {'rotated bands' if layers else 'isotropic'}, {step * RUNTIME / 32:.0f} days")
            axes[0, col].axhline(0.1, color="#8a8984", lw=0.8, ls=":")
            for value in (T_INIT - DT_INJ, T_INIT):
                axes[1, col].axhline(value, color="#8a8984", lw=0.8, ls=":")
            axes[1, col].set_xlabel("distance from the injector along the diagonal [m]")
        axes[0, 0].set_ylabel("water saturation")
        axes[1, 0].set_ylabel("temperature [K]")
        for ax in axes.flat:
            ax.grid(color="#e4e3df", lw=0.6)
            ax.set_xlim(0, np.sqrt(2) * L)
        axes[0, 0].legend(fontsize=8, frameon=False)
        fig.savefig(os.path.join(folder, f"profiles_{mesh}_{n}_{step}.png"), dpi=150)
        plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("jobs", "space", "time", "extrema", "profiles"))
    parser.add_argument("folder", nargs="?", default="results", help="results folder; jobs: space or time")
    parser.add_argument("--n", type=int, default=64, help="profiles and time: grid level")
    args = parser.parse_args()
    {
        "jobs": lambda: jobs(args.folder),
        "space": lambda: space(args.folder),
        "time": lambda: time_refinement(args.folder, args.n),
        "extrema": lambda: extrema(args.folder),
        "profiles": lambda: profiles(args.folder, args.n),
    }[args.action]()
