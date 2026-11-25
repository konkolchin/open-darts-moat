"""Convergence of TPFA/MPFA with SPU/WENO2 on the quarter five-spot under grid and time-step
refinement, and profiles of the transported fields along the diagonal.

    python study.py jobs space > space.txt     # n = 16..128, and MPFA references on n = 256
    python study.py jobs time > time.txt       # MPFA + WENO2, n = 64, steps = 32..1024
    xargs -P 16 -L 1 python quarter_five_spot.py --out results < space.txt
    python study.py space results
    python study.py time results
    python study.py extrema results
    python study.py profiles results

Errors are L1 norms against the reference, the finest MPFA + WENO2 run of the same mesh family and
case: TPFA does not converge to the right limit on the rotated bands, so its own finest run cannot
be the reference. Differences between successive refinement levels of one scheme give observed
orders that no single reference biases. Two runs are compared on the cells of the coarser one, to
which the finer is averaged through a common fine sampling grid (wedge grids are not nested).
Pressure is in bar, temperature in K; water mass fraction z and saturation Sw are fractions.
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

MESHES, FLUXES, SCHEMES = ("hex", "wedge"), ("tpfa", "mpfa"), ("spu", "weno2")
N_SAMPLES = 1024  # per side of the sampling grid
FIELDS = ("p", "z", "sw", "t")
REPORTS = (16, 32)  # report steps of quarter_five_spot.run_case: 1000 and 2000 days
SPACE_LEVELS, REF_LEVEL = (16, 32, 64, 128), 256
TIME_N, TIME_STEPS, TIME_TOL = 64, (32, 64, 128, 256, 512, 1024), 1e-6
# Profile series: TPFA blue, MPFA orange; SPU dashed, WENO2 solid
FLUX_COLOR = {"tpfa": "#2a78d6", "mpfa": "#eb6834"}
SCHEME_DASHES = {"spu": (6, 4), "weno2": ()}
T_INIT, DT_INJ, SW_INIT = 350.0, 30.0, 0.1  # [K], [K], [-]


def jobs(kind):
    for mesh, layers in product(MESHES, (False, True)):
        case = f"--mesh {mesh}" + " --layers" * layers
        if kind == "space":
            for flux, scheme, n in product(FLUXES, SCHEMES, SPACE_LEVELS):
                print(f"{case} --flux {flux} --n {n} --scheme {scheme} --threads 1")
            for scheme in SCHEMES:
                print(f"{case} --flux mpfa --n {REF_LEVEL} --scheme {scheme} --threads 8")
        else:
            for steps in TIME_STEPS:
                print(f"{case} --flux mpfa --n {TIME_N} --scheme weno2 --steps {steps} --tol {TIME_TOL:g}")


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


def table(groups, references, sample, key, title):
    """Per group of runs that differ in `key` only: the difference from the reference (with no
    references, the finest run of the group) and its order, and the difference of successive runs
    and its order; one block per report time."""
    for r in REPORTS:
        print(f"\n{title}, {r * RUNTIME / 32:.0f} days: |u_k - u_ref|, order, |u_k - u_2k|, order")
        head = f"{'mesh':6s}{'case':7s}{'flux':5s}{'scheme':7s}{key:>6s}{'NI':>7s}{'cuts':>5s}"
        print(head + "".join(f"{f:>30s}" for f in FIELDS))
        for (mesh, layers, flux, scheme), runs in sorted(groups.items()):
            runs = sorted(runs, key=lambda run: run[key])
            ref = runs[-1] if references is None else references.get((mesh, layers))
            errors = {f: [l1(sample, run, ref, f"{f}_{r}") if ref and run is not ref else np.nan for run in runs] for f in FIELDS}
            diffs = {f: [l1(sample, a, b, f"{f}_{r}") for a, b in zip(runs, runs[1:])] for f in FIELDS}
            for k, run in enumerate(runs):
                row = f"{mesh:6s}{'layers' if layers else 'homog':7s}{flux.upper():5s}{scheme.upper():7s}"
                row += f"{run[key]:6d}{run['newton']:7d}{run['wasted_timesteps']:5d}"
                for f in FIELDS:
                    e, oe = errors[f][k], orders(errors[f])[k - 1] if k > 0 else np.nan
                    d = diffs[f][k] if k < len(runs) - 1 else np.nan
                    o = orders(diffs[f])[k - 1] if 0 < k < len(runs) - 1 else np.nan
                    row += f"{e:9.2e}{oe:6.2f}{d:9.2e}{o:6.2f}".replace("nan", "  -")
                print(row)


def reference_runs(records):
    """The finest MPFA + WENO2 run on the default steps of every mesh family and case."""
    refs = {}
    for rec in records:
        if (rec["flux"], rec["scheme"], rec["steps"], rec["tol"]) == ("mpfa", "weno2", 2 * rec["n"], 1e-4):
            key = rec["mesh"], rec["layers"]
            if key not in refs or rec["n"] > refs[key]["n"]:
                refs[key] = rec
    return refs


def space(folder):
    sample, groups, records = Sampler(folder), defaultdict(list), load_records(folder)
    for rec in records:
        if rec["steps"] == 2 * rec["n"] and rec["tol"] == 1e-4:
            groups[rec["mesh"], rec["layers"], rec["flux"], rec["scheme"]].append(rec)
    title = "Grid refinement at a fixed Courant number (dt = runtime / 2n)"
    table(groups, reference_runs(records), sample, "n", title)


def time_refinement(folder, n=TIME_N):
    sample, groups = Sampler(folder), defaultdict(list)
    for rec in load_records(folder):
        if rec["n"] == n and rec["tol"] == TIME_TOL:
            groups[rec["mesh"], rec["layers"], rec["flux"], rec["scheme"]].append(rec)
    table(groups, None, sample, "steps", f"Time-step refinement on the n = {n} grids")


def extrema(folder):
    """Range of saturation and temperature of every run: the residual oil plateau bounds the
    water saturation from above, the injected and initial temperatures bound the temperature."""
    print(f"\n{'run':56s}{'Sw min':>9s}{'Sw max':>9s}{'z max':>10s}{'T min':>9s}{'T max':>9s}")
    for rec in sorted(load_records(folder), key=lambda r: r["tag"]):
        data = np.load(os.path.join(folder, rec["tag"] + ".npz"))
        sw, z, t = data["sw_32"], data["z_32"], data["t_32"]
        print(f"{rec['tag']:56s}{sw.min():9.4f}{sw.max():9.4f}{z.max():10.6f}{t.min():9.3f}{t.max():9.3f}")


def profiles(folder, n=64):
    """Water mass fraction, water saturation and temperature of every scheme on level n along the
    diagonal from the injector to the producer, the central streamline on isotropic rock, at half
    and full time, with the reference; dotted lines mark the initial and injected states."""
    import matplotlib.pyplot as plt

    records = load_records(folder)
    by_key = {
        (r["mesh"], r["layers"], r["flux"], r["scheme"], r["n"]): r
        for r in records
        if r["steps"] == 2 * r["n"] and r["tol"] == 1e-4
    }
    refs = reference_runs(records)
    s = (np.arange(N_SAMPLES) + 0.5) * L / N_SAMPLES  # the points (s, s)
    labels = {"z": "water mass fraction", "sw": "water saturation", "t": "temperature [K]"}
    for mesh, step in product(MESHES, REPORTS):
        fig, axes = plt.subplots(3, 2, figsize=(11, 9), sharex=True, constrained_layout=True)
        for col, layers in enumerate((False, True)):
            series = [
                (by_key.get((mesh, layers, flux, scheme, n)), f"{flux.upper()} + {scheme.upper()}",
                 dict(color=FLUX_COLOR[flux], dashes=SCHEME_DASHES[scheme], lw=1.5))
                for flux, scheme in product(FLUXES, SCHEMES)
            ]
            ref = refs.get((mesh, layers))
            if ref is not None and ref["n"] > n:
                series.append((ref, f"MPFA + WENO2, {ref['n']}² (reference)", dict(color="#52514e", lw=1.0)))
            for rec, label, style in series:
                if rec is None:
                    continue
                data = np.load(os.path.join(folder, rec["tag"] + ".npz"))
                ids = cell_at(rec["mesh_file"], data["centroids"], s, s)
                for ax, field in zip(axes[:, col], labels):
                    ax.plot(np.sqrt(2) * s, data[f"{field}_{step}"][ids], label=label, **style)
            axes[0, col].set_title(f"{mesh}, {n}², {'rotated bands' if layers else 'isotropic'}, {step * RUNTIME / 32:.0f} days")
            axes[1, col].axhline(SW_INIT, color="#8a8984", lw=0.8, ls=":")
            for value in (T_INIT - DT_INJ, T_INIT):
                axes[2, col].axhline(value, color="#8a8984", lw=0.8, ls=":")
            axes[2, col].set_xlabel("distance from the injector along the diagonal [m]")
        for ax, label in zip(axes[:, 0], labels.values()):
            ax.set_ylabel(label)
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
