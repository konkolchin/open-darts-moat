"""Grid convergence and cost of TPFA/MPFA and SPU/WENO2 on the quarter five-spot.

    python study.py jobs > jobs.txt
    xargs -P 16 -L 1 python quarter_five_spot.py --out results < jobs.txt
    python study.py report results

Errors are L1 norms against the finest available MPFA + WENO2 run on the same mesh family: TPFA
does not converge to the right limit on non-K-orthogonal grids, so its own finest run cannot be
the reference. Cell averages are sampled on a common fine grid, because wedge grids are not nested.
"""

import argparse
import glob
import json
import os
from itertools import product

import matplotlib.tri as mtri
import meshio
import numpy as np
from quarter_five_spot import L
from scipy.spatial import cKDTree

MESHES, FLUXES, SCHEMES = ("hex", "wedge"), ("tpfa", "mpfa"), ("spu", "weno2")
LEVELS, REF_LEVEL = (16, 32, 64, 128), 256
N_SAMPLES = 1024  # per side of the sampling grid
DT_INJ = 30.0  # temperature contrast between the initial state and the injected water [K]


def jobs():
    for mesh, layers, flux, scheme, n in product(MESHES, (False, True), FLUXES, SCHEMES, LEVELS):
        print(f"--mesh {mesh} --n {n} --flux {flux} --scheme {scheme}" + " --layers" * layers)
    for mesh, layers in product(MESHES, (False, True)):
        print(f"--mesh {mesh} --n {REF_LEVEL} --flux mpfa --scheme weno2" + " --layers" * layers)


def sampling_map(mesh, n, centroids, folder):
    """Cell id at every point of the N_SAMPLES x N_SAMPLES sampling grid."""
    centres = (np.arange(N_SAMPLES) + 0.5) * L / N_SAMPLES
    x, y = np.meshgrid(centres, centres)
    data = meshio.read(os.path.join(folder, f"{mesh}_{n}.msh"))
    cells = data.cells_dict["hexahedron" if mesh == "hex" else "wedge"]
    if mesh == "hex":
        ids = cKDTree(centroids[:, :2]).query(np.column_stack((x.ravel(), y.ravel())))[1]
        return ids.reshape(x.shape)
    # Bottom triangles of the wedges, compressed to the nodes they use: trifinder rejects duplicates
    nodes, triangles = np.unique(cells[:, :3], return_inverse=True)
    triangles = triangles.reshape(-1, 3)
    points = data.points[nodes, :2]
    triangle_cell = cKDTree(centroids[:, :2]).query(points[triangles].mean(axis=1))[1]
    return triangle_cell[mtri.Triangulation(*points.T, triangles).get_trifinder()(x, y)]


def report(folder):
    records = {}
    for path in glob.glob(os.path.join(folder, "*_*.json")):  # not summary.json
        with open(path) as f:
            rec = json.load(f)
        records[(rec["mesh"], rec["layers"], rec["flux"], rec["scheme"], rec["n"])] = rec

    def sampled(key, field):
        rec = records[key]
        data = np.load(os.path.join(folder, rec["tag"] + ".npz"))
        rec.setdefault("_ids", sampling_map(key[0], key[4], data["centroids"], folder))
        return data[field][rec["_ids"]]

    rows = []
    # 16 and 32 are the half and final report steps of quarter_five_spot.run_case
    fields = [("sw_32", 1.0, "l1_sw"), ("t_32", DT_INJ, "l1_t"), ("sw_16", 1.0, "l1_sw_half"), ("t_16", DT_INJ, "l1_t_half")]
    for mesh, layers in product(MESHES, (False, True)):
        ref_level = max((k[4] for k in records if k[:4] == (mesh, layers, "mpfa", "weno2")), default=None)
        if ref_level is None:
            print("no reference for", mesh, layers)
            continue
        refs = {field: sampled((mesh, layers, "mpfa", "weno2", ref_level), field) for field, _, _ in fields}
        for flux, scheme, n in product(FLUXES, SCHEMES, LEVELS):
            key = (mesh, layers, flux, scheme, n)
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

    # The two mesh families should agree on the limit they converge to
    cross = {}
    for layers in (False, True):
        level = min(max(k[4] for k in records if k[:4] == (mesh, layers, "mpfa", "weno2")) for mesh in MESHES)
        keys = [(mesh, layers, "mpfa", "weno2", level) for mesh in MESHES]
        if all(k in records for k in keys):
            cross[str(layers)] = {
                name: float(np.abs(sampled(keys[0], field) - sampled(keys[1], field)).mean() / scale)
                for field, scale, name in fields
            }

    with open(os.path.join(folder, "summary.json"), "w") as f:
        json.dump(dict(rows=rows, reference_difference=cross), f, indent=1)

    def observed_order(previous_rec, rec, name):
        ratio = np.log(np.sqrt(rec["cells"] / previous_rec["cells"]))
        return f"{np.log(previous_rec[name] / rec[name]) / ratio:6.2f}"

    header = f"{'mesh':6s}{'layers':7s}{'flux':5s}{'scheme':6s}{'n':>4s}{'cells':>7s}{'L1 Sw':>10s}{'order':>6s}{'L1 T':>10s}{'order':>6s}"
    print(header + f"{'wall':>8s}{'jac':>8s}{'lin':>8s}{'NI':>6s}{'LI':>7s}{'TS(w)':>10s}")
    previous = {}
    for r in rows:
        key = (r["mesh"], r["layers"], r["flux"], r["scheme"])
        prev = previous.get(key)
        order_sw = observed_order(prev, r, "l1_sw") if prev else " " * 6
        order_t = observed_order(prev, r, "l1_t") if prev else " " * 6
        print(
            f"{r['mesh']:6s}{str(r['layers']):7s}{r['flux']:5s}{r['scheme']:6s}{r['n']:4d}{r['cells']:7d}"
            f"{r['l1_sw']:10.2e}{order_sw}{r['l1_t']:10.2e}{order_t}"
            f"{r['wall']:8.0f}{r['jac_time']:8.0f}{r['lin_setup_time'] + r['lin_solve_time']:8.0f}"
            f"{r['newton']:6d}{r['linear']:7d}{r['timesteps']:6d}({r['wasted_timesteps']})"
        )
        previous[key] = r
    print("difference of the hex and wedge references:", cross)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("jobs", "report"))
    parser.add_argument("folder", nargs="?", default="results")
    args = parser.parse_args()
    jobs() if args.action == "jobs" else report(args.folder)
