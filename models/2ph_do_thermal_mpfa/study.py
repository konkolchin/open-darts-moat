"""Grid convergence and cost of TPFA/MPFA, SPU/WENO2 and backward Euler/BDF2 on the quarter
five-spot, and profiles along the diagonal.

    python study.py jobs > jobs.txt
    xargs -P 16 -L 1 python quarter_five_spot.py --out results < jobs.txt
    python study.py report results
    python study.py profiles results

Errors are L1 norms against the finest available MPFA + WENO2 backward Euler run on the same mesh
family: TPFA does not converge to the right limit on non-K-orthogonal grids, so its own finest run
cannot be the reference. Cell averages are sampled on a common fine grid, because wedge grids are
not nested.
"""

import argparse
import glob
import json
import os
from itertools import product

import matplotlib.tri as mtri
import meshio
import numpy as np
from quarter_five_spot import RUNTIME, L
from scipy.spatial import cKDTree

MESHES, FLUXES, SCHEMES = ("hex", "wedge"), ("tpfa", "mpfa"), ("spu", "weno2")
TIMES = ("backward_euler", "bdf2")
LEVELS, REF_LEVEL = (16, 32, 64, 128), 256
N_SAMPLES = 1024  # per side of the sampling grid
DT_INJ = 30.0  # temperature contrast between the initial state and the injected water [K]
REFERENCE = ("mpfa", "weno2", "backward_euler")
TIME_LABEL = {"backward_euler": "BE", "bdf2": "BDF2"}
# Profile series of the MPFA runs: orange backward Euler, aqua BDF2; SPU dashed, WENO2 solid
PROFILE_RUNS = (
    ("spu", "backward_euler", dict(color="#eb6834", dashes=(6, 4))),
    ("weno2", "backward_euler", dict(color="#eb6834")),
    ("spu", "bdf2", dict(color="#1baf7a", dashes=(6, 4))),
    ("weno2", "bdf2", dict(color="#1baf7a")),
)
T_INIT = 350.0  # [K]


def jobs():
    for mesh, layers, flux, scheme, n in product(MESHES, (False, True), FLUXES, SCHEMES, LEVELS):
        print(f"--mesh {mesh} --n {n} --flux {flux} --scheme {scheme}" + " --layers" * layers)
    for mesh, layers, scheme, n in product(MESHES, (False, True), SCHEMES, LEVELS):
        print(f"--mesh {mesh} --n {n} --flux mpfa --scheme {scheme} --time bdf2" + " --layers" * layers)
    for mesh, layers, time in product(MESHES, (False, True), TIMES):
        print(f"--mesh {mesh} --n {REF_LEVEL} --flux mpfa --scheme weno2 --time {time}" + " --layers" * layers)


def cell_at(mesh, n, centroids, folder, x, y):
    """Id of the cell that contains each point (x, y)."""
    if mesh == "hex":
        ids = cKDTree(centroids[:, :2]).query(np.column_stack((x.ravel(), y.ravel())))[1]
        return ids.reshape(x.shape)
    data = meshio.read(os.path.join(folder, f"{mesh}_{n}.msh"))
    cells = data.cells_dict["wedge"]
    # Bottom triangles of the wedges, compressed to the nodes they use: trifinder rejects duplicates
    nodes, triangles = np.unique(cells[:, :3], return_inverse=True)
    triangles = triangles.reshape(-1, 3)
    points = data.points[nodes, :2]
    triangle_cell = cKDTree(centroids[:, :2]).query(points[triangles].mean(axis=1))[1]
    return triangle_cell[mtri.Triangulation(*points.T, triangles).get_trifinder()(x, y)]


def load_records(folder):
    """Run statistics keyed by (mesh, layers, flux, scheme, time, n)."""
    records = {}
    for path in glob.glob(os.path.join(folder, "*_*.json")):  # not summary.json
        with open(path) as f:
            rec = json.load(f)
        rec.setdefault("time", "backward_euler")
        records[(rec["mesh"], rec["layers"], rec["flux"], rec["scheme"], rec["time"], rec["n"])] = rec
    return records


def report(folder):
    records = load_records(folder)
    centres = (np.arange(N_SAMPLES) + 0.5) * L / N_SAMPLES
    grid = np.meshgrid(centres, centres)

    def sampled(key, field):
        rec = records[key]
        data = np.load(os.path.join(folder, rec["tag"] + ".npz"))
        rec.setdefault("_ids", cell_at(key[0], key[5], data["centroids"], folder, *grid))
        return data[field][rec["_ids"]]

    rows = []
    # 16 and 32 are the half and final report steps of quarter_five_spot.run_case
    fields = [("sw_32", 1.0, "l1_sw"), ("t_32", DT_INJ, "l1_t"), ("sw_16", 1.0, "l1_sw_half"), ("t_16", DT_INJ, "l1_t_half")]
    for mesh, layers in product(MESHES, (False, True)):
        ref_level = max((k[5] for k in records if k[:5] == (mesh, layers, *REFERENCE)), default=None)
        if ref_level is None:
            print("no reference for", mesh, layers)
            continue
        refs = {field: sampled((mesh, layers, *REFERENCE, ref_level), field) for field, _, _ in fields}
        for flux, scheme, time, n in product(FLUXES, SCHEMES, TIMES, LEVELS):
            key = (mesh, layers, flux, scheme, time, n)
            if key not in records or n >= ref_level:
                continue
            rec = {k: v for k, v in records[key].items() if not k.startswith("_")}
            rec["ref_level"] = ref_level
            for field, scale, name in fields:
                rec[name] = float(np.abs(sampled(key, field) - refs[field]).mean() / scale)
            data = np.load(os.path.join(folder, rec["tag"] + ".npz"))
            rec["history"] = data["history"].tolist()
            # Solution ranges, to show spurious extrema
            rec["sw_range"] = [float(data["sw_32"].min()), float(data["sw_32"].max())]
            rec["t_range"] = [float(data["t_32"].min()), float(data["t_32"].max())]
            rows.append(rec)

    # The two mesh families should agree on the limit they converge to, and the reference
    # should not depend on the time integration
    def difference(a, b):
        return {name: float(np.abs(sampled(a, f) - sampled(b, f)).mean() / scale) for f, scale, name in fields}

    cross, time_difference = {}, {}
    for layers in (False, True):
        level = min(max(k[5] for k in records if k[:5] == (mesh, layers, *REFERENCE)) for mesh in MESHES)
        keys = [(mesh, layers, *REFERENCE, level) for mesh in MESHES]
        if all(k in records for k in keys):
            cross[str(layers)] = difference(*keys)
        for mesh in MESHES:
            keys = [(mesh, layers, "mpfa", "weno2", time, REF_LEVEL) for time in TIMES]
            if all(k in records for k in keys):
                time_difference[f"{mesh} {layers}"] = difference(*keys)

    with open(os.path.join(folder, "summary.json"), "w") as f:
        json.dump(dict(rows=rows, reference_difference=cross, reference_time_difference=time_difference), f, indent=1)

    def observed_order(previous_rec, rec, name):
        ratio = np.log(np.sqrt(rec["cells"] / previous_rec["cells"]))
        return f"{np.log(previous_rec[name] / rec[name]) / ratio:6.2f}"

    header = f"{'mesh':6s}{'layers':7s}{'flux':5s}{'scheme':6s}{'time':5s}{'n':>4s}{'cells':>7s}{'L1 Sw':>10s}{'order':>6s}{'L1 T':>10s}{'order':>6s}"
    print(header + f"{'wall':>8s}{'jac':>8s}{'lin':>8s}{'NI':>6s}{'LI':>7s}{'TS(w)':>10s}")
    previous = {}
    for r in rows:
        key = (r["mesh"], r["layers"], r["flux"], r["scheme"], r["time"])
        prev = previous.get(key)
        order_sw = observed_order(prev, r, "l1_sw") if prev else " " * 6
        order_t = observed_order(prev, r, "l1_t") if prev else " " * 6
        print(
            f"{r['mesh']:6s}{str(r['layers']):7s}{r['flux']:5s}{r['scheme']:6s}{TIME_LABEL[r['time']]:5s}{r['n']:4d}{r['cells']:7d}"
            f"{r['l1_sw']:10.2e}{order_sw}{r['l1_t']:10.2e}{order_t}"
            f"{r['wall']:8.0f}{r['jac_time']:8.0f}{r['lin_setup_time'] + r['lin_solve_time']:8.0f}"
            f"{r['newton']:6d}{r['linear']:7d}{r['timesteps']:6d}({r['wasted_timesteps']})"
        )
        previous[key] = r
    print("difference of the hex and wedge references:", cross)
    print("difference of the backward Euler and BDF2 references:", time_difference)


def profiles(folder, n=64):
    """Water saturation and temperature of the MPFA runs on level n along the diagonal from the
    injector to the producer, the central streamline on isotropic rock, at half and full time;
    dotted lines mark the initial and injected states. Prints the extrema of every MPFA run."""
    import matplotlib.pyplot as plt

    records = load_records(folder)
    s = (np.arange(N_SAMPLES) + 0.5) * L / N_SAMPLES  # the points (s, s)
    runs = [(scheme, time, n, f"MPFA + {scheme.upper()}, {TIME_LABEL[time]}", style) for scheme, time, style in PROFILE_RUNS]
    runs.append(("weno2", "backward_euler", REF_LEVEL, f"MPFA + WENO2, BE, {REF_LEVEL}² (reference)", dict(color="#52514e", lw=1.0)))
    for mesh, step in product(MESHES, (16, 32)):
        fig, axes = plt.subplots(2, 2, figsize=(11, 6.5), sharex=True, constrained_layout=True)
        for col, layers in enumerate((False, True)):
            for scheme, time, level, label, style in runs:
                rec = records.get((mesh, layers, "mpfa", scheme, time, level))
                if rec is None:
                    continue
                data = np.load(os.path.join(folder, rec["tag"] + ".npz"))
                ids = cell_at(mesh, level, data["centroids"], folder, s, s)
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

    print(f"{'mesh':6s}{'layers':7s}{'scheme':7s}{'time':5s}{'n':>4s}" + "".join(f"{f'{f} {k}':>18s}" for k in (16, 32) for f in ("Sw", "T")))
    for key in sorted(k for k in records if k[2] == "mpfa"):
        data = np.load(os.path.join(folder, records[key]["tag"] + ".npz"))
        ranges = "".join(f"{data[f'{f}_{k}'].min():9.4f}{data[f'{f}_{k}'].max():9.4f}" for k in (16, 32) for f in ("sw", "t"))
        print(f"{key[0]:6s}{str(key[1]):7s}{key[3]:7s}{TIME_LABEL[key[4]]:5s}{key[5]:4d}{ranges}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("jobs", "report", "profiles"))
    parser.add_argument("folder", nargs="?", default="results")
    parser.add_argument("--n", type=int, default=64, help="profiles: grid level")
    args = parser.parse_args()
    {"jobs": jobs, "report": lambda: report(args.folder), "profiles": lambda: profiles(args.folder, args.n)}[args.action]()
