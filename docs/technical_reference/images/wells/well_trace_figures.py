"""
Draw the figures of the well-trace and well-index pages of the technical reference.

Figures 1-4 illustrate docs/technical_reference/well_trace.md and figures 5-6 illustrate
docs/technical_reference/well_index.md. Run the script from the repository root with
open-DARTS installed. It writes the PNG files next to itself:

    python docs/technical_reference/images/wells/well_trace_figures.py

The pieces, rows and counters come from the C++ tracer, darts.discretizer.WellCellSource.
The tracer does not expose its bounding-volume hierarchy (BVH), so the class ``Tree``
rebuilds it by the rules of struct Tree in discretizer/src/mesh/well_trace.cpp to draw its
nodes. Figure 4 simulates the OpenMP schedule from the tracer's work per chord. Figure 5
uses darts.wells.well_index and figure 6 uses build_well_geometry() on a StructReservoir.
"""

import os
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from darts.discretizer import WellCellSource  # noqa: E402
from matplotlib.patches import FancyArrowPatch, Polygon, Rectangle  # noqa: E402

OUT = os.path.dirname(os.path.abspath(__file__))
RNG = np.random.default_rng(7)
C_CHORD = "#d62728"
C_PASS = "#1f77b4"
C_PRUNE = "#9a9a9a"
C_GATHER = "#c6dbef"
C_CAND = "#6baed6"
C_CROSS = "#fd8d3c"
plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "savefig.dpi": 150})


# Bounding-volume hierarchy with the rules of struct Tree in well_trace.cpp -----------------
class Tree:
    def __init__(self, lo, hi):
        n = len(lo)
        self.order = np.arange(n)
        self.nodes = []  # [lo, hi, first, count, depth, children]
        c2 = lo + hi  # box centres times 2
        todo = [(0, 0, n, 0)]
        self.nodes.append(None)
        while todo:
            k, a, m, depth = todo.pop()
            items = self.order[a : a + m]
            node = [lo[items].min(0), hi[items].max(0), a, m, depth, None]
            self.nodes[k] = node
            if m <= 8:
                continue
            ext = c2[items].max(0) - c2[items].min(0)
            ax = (
                (0 if ext[0] >= ext[2] else 2)
                if ext[0] >= ext[1]
                else (1 if ext[1] >= ext[2] else 2)
            )
            q = (m - 1) // 8
            left = 8 * (
                1 << (q.bit_length() - 1)
            )  # 8 * bit_floor((m - 1) / 8), which is at least m / 2
            # Sort by centre, ties by item id, so the left part matches nth_element in the C++ code.
            self.order[a : a + m] = items[np.lexsort((items, c2[items, ax]))]
            first = len(self.nodes)
            node[3], node[5] = 0, (first, first + 1)
            self.nodes += [None, None]
            todo.append((first, a, left, depth + 1))
            todo.append((first + 1, a + left, m - left, depth + 1))

    def query(self, p, q):
        """Return the sorted items of the leaves whose box meets the chord from p to q,
        and the visited nodes as (node index, slab-test result) pairs."""
        items, visited, stack = [], [], [0]
        while stack:
            k = stack.pop()
            lo, hi, first, count, _, children = self.nodes[k]
            ok = slab(p, q - p, lo, hi)
            visited.append((k, ok))
            if not ok:
                continue
            if count:
                items += list(self.order[first : first + count])
            else:
                stack += [children[0], children[1]]
        return np.array(sorted(items), dtype=int), visited


def slab(p, d, lo, hi):
    """Return True if the chord p + t * d, t in [0, 1], meets the closed box [lo, hi]."""
    ta, tb = 0.0, 1.0
    for x in range(3):
        if d[x] == 0.0:
            if p[x] < lo[x] or p[x] > hi[x]:
                return False
            continue
        t0, t1 = (lo[x] - p[x]) / d[x], (hi[x] - p[x]) / d[x]
        ta, tb = max(ta, min(t0, t1)), min(tb, max(t0, t1))
        if ta > tb:
            return False
    return True


def rect(ax, lo, hi, i=0, j=2, **kw):
    ax.add_patch(Rectangle((lo[i], lo[j]), hi[i] - lo[i], hi[j] - lo[j], **kw))


def polyline_points(xyz, ds):
    """Return the vertices of polyline xyz with equally spaced points at most ds apart
    added on each edge."""
    pts = [xyz[0]]
    for a, b in zip(xyz[:-1], xyz[1:], strict=True):
        n = max(1, int(np.ceil(np.linalg.norm(b - a) / ds)))
        pts += [a + (b - a) * (s / n) for s in range(1, n + 1)]
    return np.array(pts)


def trace(src, branches, n_threads=1):
    ptr = np.cumsum([0] + [len(b) for b in branches]).astype(np.int64)
    return src.trace(
        ptr, np.ascontiguousarray(np.vstack(branches), dtype=float), n_threads
    )


# Figure 1: BVH broad phase on an unstructured mesh --------------------------------------------
def graded_hex_mesh():
    """Return the nodes and cells (eight node indices each) of one layer (in y) of
    hexahedra on a graded, perturbed x-z grid, as input for WellCellSource.cells."""
    xs = np.concatenate(
        [
            np.linspace(0, 300, 7)[:-1],
            np.linspace(300, 700, 21)[:-1],
            np.linspace(700, 1000, 7),
        ]
    )
    zs = np.concatenate(
        [
            np.linspace(0, 120, 4)[:-1],
            np.linspace(120, 280, 11)[:-1],
            np.linspace(280, 400, 4),
        ]
    )
    X, Z = np.meshgrid(xs, zs, indexing="ij")
    hx = np.gradient(xs)[:, None] * np.ones_like(Z)
    hz = np.ones_like(X) * np.gradient(zs)[None, :]
    inner = np.zeros_like(X, bool)
    inner[1:-1, 1:-1] = True
    X = X + inner * RNG.uniform(-0.18, 0.18, X.shape) * hx
    Z = Z + inner * RNG.uniform(-0.18, 0.18, Z.shape) * hz + 25 * np.sin(X / 160)
    nx, nz = len(xs) - 1, len(zs) - 1
    nid = lambda i, k, j: (i * (nz + 1) + k) * 2 + j  # noqa: E731
    nodes = np.zeros(((nx + 1) * (nz + 1) * 2, 3))
    for i in range(nx + 1):
        for k in range(nz + 1):
            for j in range(2):
                nodes[nid(i, k, j)] = (X[i, k], 50.0 * j, Z[i, k])
    cells = []
    for i in range(nx):
        for k in range(nz):
            bottom = [nid(i, k, 0), nid(i + 1, k, 0), nid(i + 1, k, 1), nid(i, k, 1)]
            top = [
                nid(i, k + 1, 0),
                nid(i + 1, k + 1, 0),
                nid(i + 1, k + 1, 1),
                nid(i, k + 1, 1),
            ]
            cells.append(bottom + top)
    cells = np.array(cells, dtype=np.int64)
    return nodes, cells


def figure_bvh():
    nodes, cells = graded_hex_mesh()
    offsets = np.arange(0, 8 * len(cells) + 1, 8, dtype=np.int64)
    src = WellCellSource.cells(nodes, offsets, cells.ravel())
    corners = nodes[cells]
    lo, hi = corners.min(1), corners.max(1)
    tree = Tree(lo, hi)
    p, q = np.array([180.0, 25.0, 40.0]), np.array([820.0, 25.0, 330.0])
    gathered, visited = tree.query(p, q)
    cand = np.array([c for c in gathered if slab(p, q - p, lo[c], hi[c])], dtype=int)
    r = trace(src, [np.array([p, q])])
    crossed = r["cell"][r["cell"] >= 0]

    fig, axs = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True)
    leaves = [nd for nd in tree.nodes if nd[3]]
    cmap = plt.get_cmap("tab20")
    ax = axs[0]
    for li, nd in enumerate(leaves):
        for c in tree.order[nd[2] : nd[2] + nd[3]]:
            ax.add_patch(
                Polygon(
                    corners[c][[0, 1, 5, 4]][:, [0, 2]],
                    fc=cmap(li % 20),
                    ec="w",
                    lw=0.4,
                    alpha=0.75,
                )
            )
    for nd in tree.nodes:
        if nd[4] <= 3 and not nd[3]:
            rect(ax, nd[0], nd[1], fill=False, ec="k", lw=2.2 - 0.5 * nd[4], ls="-")
    ax.set_title(
        f"(a) Build: {len(cells)} cells, {len(tree.nodes)} nodes, {len(leaves)} leaves of 8 cells\n"
        "colour = leaf; black = node boxes of the 4 top levels (longest-axis splits)"
    )

    ax = axs[1]
    for c in range(len(cells)):
        fc = "white"
        if c in set(gathered):
            fc = C_GATHER
        if c in set(cand):
            fc = C_CAND
        if c in set(crossed):
            fc = C_CROSS
        ax.add_patch(
            Polygon(corners[c][[0, 1, 5, 4]][:, [0, 2]], fc=fc, ec="0.6", lw=0.4)
        )
    n_pass = n_prune = 0
    for k, ok in visited:
        nd = tree.nodes[k]
        if ok and nd[3]:
            rect(ax, nd[0], nd[1], fill=False, ec=C_PASS, lw=1.3)
            n_pass += 1
        elif not ok:
            rect(ax, nd[0], nd[1], fill=False, ec=C_PRUNE, lw=1.0, ls="--")
            n_prune += 1
    ax.set_title(
        f"(b) Query of one chord: {len(visited)} nodes visited, {n_prune} pruned (grey dashed)\n"
        f"{n_pass} leaves hit (blue) -> {len(gathered)} gathered -> "
        f"{len(cand)} candidates (cell box hit) -> {len(crossed)} crossed"
    )
    for ax in axs:
        ax.plot([p[0], q[0]], [p[2], q[2]], color=C_CHORD, lw=2.2, zorder=5)
        ax.plot(*np.array([p, q])[:, [0, 2]].T, "o", color=C_CHORD, ms=4, zorder=6)
        ax.set_xlim(-10, 1010)
        ax.set_ylim(450, -40)
        ax.set_aspect("equal")
        ax.set_xlabel("x [m]")
    axs[0].set_ylabel("depth z [m]")
    handles = [
        Rectangle((0, 0), 1, 1, fc=c, ec="0.6") for c in (C_GATHER, C_CAND, C_CROSS)
    ]
    axs[1].legend(
        handles,
        ["gathered (leaf hit)", "candidate", "crossed (exact trace)"],
        loc="lower left",
    )
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "well_trace_bvh.png"))
    plt.close(fig)


# Figure 2: structured sources, columns and layer bisection -------------------------------------
def box_grid(nx=16, ny=12, nz=14, dx=25.0, dz=8.0):
    x, y = np.arange(nx + 1) * dx, np.arange(ny + 1) * dx
    xc, yc = 0.5 * (x[1:] + x[:-1]), 0.5 * (y[1:] + y[:-1])
    top = 1000 + 30 * np.exp(
        -((xc[:, None] - 200) ** 2 + (yc[None, :] - 150) ** 2) / 120**2
    )
    top = top - 12.0 * (xc[:, None] > 260)  # a fault throw between columns
    zf = top[:, :, None] + dz * np.arange(nz + 1)[None, None, :]
    return x, y, zf


def figure_columns():
    x, y, zf = box_grid()
    nx, ny, nz = zf.shape[0], zf.shape[1], zf.shape[2] - 1
    src = WellCellSource.box(x, y, zf)
    col_lo = np.array([[x[i], y[j], zf[i, j, 0]] for j in range(ny) for i in range(nx)])
    col_hi = np.array(
        [[x[i + 1], y[j + 1], zf[i, j, -1]] for j in range(ny) for i in range(nx)]
    )
    tree = Tree(col_lo, col_hi)
    path = np.array(
        [
            [60.0, 60.0, 985.0],
            [95, 80, 1040],
            [165, 120, 1085],
            [300, 190, 1097],
            [385, 250, 1100],
        ]
    )
    stations = polyline_points(path, 30.0)
    r = trace(src, [stations])
    crossed = np.unique(r["cell"][r["cell"] >= 0])
    crossed_cols = np.unique(crossed % (nx * ny))
    gathered, cand_cols = set(), set()
    for a, b in zip(stations[:-1], stations[1:], strict=True):
        g, _ = tree.query(a, b)
        gathered |= set(g)
        cand_cols |= {c for c in g if slab(a, b - a, col_lo[c], col_hi[c])}

    fig = plt.figure(figsize=(12, 4.8))
    ax = fig.add_axes([0.05, 0.11, 0.5, 0.78])
    for c in range(nx * ny):
        fc = (
            C_CROSS
            if c in crossed_cols
            else C_CAND
            if c in cand_cols
            else C_GATHER
            if c in gathered
            else "w"
        )
        rect(ax, col_lo[c], col_hi[c], 0, 1, fc=fc, ec="0.65", lw=0.5)
    for nd in tree.nodes:
        if nd[3]:
            rect(ax, nd[0], nd[1], 0, 1, fill=False, ec="k", lw=1.2)
    ax.plot(stations[:, 0], stations[:, 1], "-o", color=C_CHORD, ms=2.5, lw=1.8)
    ax.axvline(260, color="0.3", lw=1, ls=":")
    ax.text(262, 5, "fault", fontsize=8, color="0.3")
    ax.set_aspect("equal")
    ax.set_xlim(0, x[-1])
    ax.set_ylim(0, y[-1])
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_title(
        f"(a) Plan view: the tree indexes {nx * ny} columns (black: leaves of 8), "
        f"not {nx * ny * nz} cells\nper chord: gathered columns -> column box hit -> layers by bisection"
    )
    handles = [
        Rectangle((0, 0), 1, 1, fc=c, ec="0.6") for c in (C_GATHER, C_CAND, C_CROSS)
    ]
    ax.legend(
        handles, ["gathered", "column box hit", "crossed"], loc="upper left", fontsize=8
    )

    # Layers within the chord's depth range in a column that the build section crosses steeply
    a, b = path[1], path[2]
    i, j = 4, 3
    col = i + nx * j
    d = b - a
    ta, tb = 0.0, 1.0
    for k in range(2):
        t0, t1 = (col_lo[col][k] - a[k]) / d[k], (col_hi[col][k] - a[k]) / d[k]
        ta, tb = max(ta, min(t0, t1)), min(tb, max(t0, t1))
    za, zb = sorted([a[2] + ta * d[2], a[2] + tb * d[2]])
    lo_k, hi_k = zf[i, j, :-1], zf[i, j, 1:]
    k0 = int(np.searchsorted(hi_k, za, side="left"))  # first layer with hi_k >= za
    k1 = int(np.searchsorted(lo_k, zb, side="right"))  # first layer with lo_k > zb
    ax2 = fig.add_axes([0.62, 0.11, 0.35, 0.78])
    for k in range(nz):
        sel = k0 <= k < k1
        ax2.add_patch(
            Rectangle(
                (0, lo_k[k]), 1, hi_k[k] - lo_k[k], fc=C_CAND if sel else "w", ec="0.4"
            )
        )
        ax2.text(1.05, 0.5 * (lo_k[k] + hi_k[k]), f"k={k}", va="center", fontsize=7)
    ax2.axhspan(za, zb, xmin=0.0, xmax=0.48, color=C_CHORD, alpha=0.25)
    ax2.plot([0.15, 0.85], [za, zb], color=C_CHORD, lw=2)
    ax2.annotate(
        "za: chord depth\nentering column",
        (0.0, za),
        (-1.45, za - 6),
        fontsize=8,
        arrowprops=dict(arrowstyle="->"),
    )
    ax2.annotate(
        "zb: leaving",
        (0.0, zb),
        (-1.45, zb + 4),
        fontsize=8,
        arrowprops=dict(arrowstyle="->"),
    )
    ax2.text(
        1.45,
        lo_k[k0],
        f"first k with hi_k >= za\n(bisection) -> {k0}",
        fontsize=8,
        va="top",
    )
    ax2.text(
        1.45,
        hi_k[k1 - 1],
        f"first k with lo_k > zb\n(bisection) -> {k1}",
        fontsize=8,
        va="bottom",
    )
    ax2.set_xlim(-1.6, 3.4)
    ax2.set_ylim(zf[i, j, -1] + 4, zf[i, j, 0] - 10)
    ax2.set_xticks([])
    ax2.set_ylabel("depth z [m]")
    ax2.set_title(
        f"(b) Column (i={i}, j={j}): layers {k0}..{k1 - 1} become candidates\n"
        "(linear scan only if lo_k, hi_k are not monotone in k)"
    )
    fig.savefig(os.path.join(OUT, "well_trace_columns.png"))
    plt.close(fig)
    return src, stations, r


# Figure 3: exact step with fan triangles, breakpoints and owners -------------------------------
def figure_exact(src, stations, r):
    fig = plt.figure(figsize=(12, 4.9))
    ax = fig.add_axes([0.0, 0.0, 0.36, 0.8], projection="3d", computed_zorder=False)
    c = np.array(
        [
            [0, 0, 0],
            [1, 0, 0],
            [1, 1, 0],
            [0, 1, 0],
            [0, 0, 1.0],
            [1, 0, 1.3],
            [1, 1, 0.8],
            [0, 1, 1.1],
        ]
    )
    for f in ([0, 1, 2, 3], [0, 1, 5, 4], [1, 2, 6, 5], [2, 3, 7, 6], [3, 0, 4, 7]):
        v = c[f]
        ax.plot(*np.vstack([v, v[:1]]).T, color="0.55", lw=0.8)
    top = c[[4, 5, 6, 7]]
    m = top.mean(0)
    for k in range(4):
        tri = np.array([top[k], top[(k + 1) % 4], m])
        ax.plot_trisurf(
            *tri.T, color=plt.get_cmap("Pastel1")(k), alpha=0.85, edgecolor="k", lw=0.6
        )
    P, Q = np.array([0.35, 0.3, 0.45]), np.array([0.75, 0.62, 1.75])
    # Point where the chord crosses a fan triangle, in plain floats since it is only drawn
    best = None
    for k in range(4):
        a, b, cc = top[k], top[(k + 1) % 4], m
        n = np.cross(b - a, cc - a)
        t = np.dot(n, a - P) / np.dot(n, Q - P)
        X = P + t * (Q - P)
        w = [
            np.dot(np.cross(v1 - v0, X - v0), n)
            for v0, v1 in ((a, b), (b, cc), (cc, a))
        ]
        if 0 <= t <= 1 and min(w) >= 0:
            best = (X, t)
    ax.plot(*np.array([P, Q]).T, color=C_CHORD, lw=2.2, zorder=15)
    ax.scatter(*np.array([P, Q]).T, color=C_CHORD, s=14)
    ax.text(*P, " P", color=C_CHORD)
    ax.text(*Q, " Q", color=C_CHORD)
    ax.scatter(*m, color="k", s=10)
    ax.text(
        m[0] - 0.05,
        m[1] + 0.1,
        m[2] + 0.12,
        "mean of\n4 corners",
        fontsize=7,
        ha="right",
        zorder=20,
    )
    if best is not None:
        ax.scatter(*best[0], color="k", s=30, marker="x", zorder=20)
        ax.text(
            best[0][0] + 0.08,
            best[0][1],
            best[0][2] - 0.08,
            f"t = {best[1]:.2f}",
            fontsize=8,
            zorder=20,
        )
    ax.view_init(elev=18, azim=-58)
    ax.set_axis_off()
    ax.set_title(
        "(a) Warped face = fan of 4 triangles (shared by neighbours)\n"
        "orient3d(a,b,c,P) and orient3d(a,b,c,Q) of opposite sign\n"
        "and 3 edge tests agree -> breakpoint t (exact predicates)",
        fontsize=9,
        y=1.08,
    )

    # (b) breakpoints, midpoints and owner cells of the real trace along the chord parameter
    ax = fig.add_axes([0.42, 0.56, 0.56, 0.3])
    sel = np.flatnonzero(r["chord"] == np.argmax(np.bincount(r["chord"])))
    k = r["chord"][sel[0]]
    cmap = plt.get_cmap("tab10")
    for n, row in enumerate(sel):
        t0, t1, cell = r["t0"][row], r["t1"][row], r["cell"][row]
        ax.add_patch(
            Rectangle((t0, 0), t1 - t0, 1, fc=cmap(n % 10), alpha=0.55, ec="k")
        )
        ax.plot(0.5 * (t0 + t1), 0.5, "k.", ms=6)
        ii, jj, kk = cell % 16, (cell // 16) % 12, cell // (16 * 12)
        label = f"({ii},{jj},{kk})" if cell >= 0 else "none\n(OUTSIDE)"
        ax.text(0.5 * (t0 + t1), 1.08, label, ha="center", fontsize=7)
        ax.axvline(t0, color="k", lw=0.8)
    ax.axvline(1, color="k", lw=0.8)
    ax.set_xlim(-0.01, 1.01)
    ax.set_ylim(0, 1.5)
    ax.set_yticks([])
    ax.set_xlabel("chord parameter t (P at 0, Q at 1)")
    ax.set_title(
        f"(b) Chord {k} of figure 2, real tracer rows: breakpoints (lines) cut it into intervals;\n"
        "each interval goes to the cell holding its midpoint (dot); its cell (i, j, k) above"
    )

    # (c) owner cell by ray parity, and a perturbed point on a shared face
    ax = fig.add_axes([0.42, 0.06, 0.26, 0.36])
    cellA = np.array([[0, 0], [1.1, 0.15], [1.2, 1.0], [0.1, 0.9]])
    cellB = np.array([[1.1, 0.15], [2.2, 0.0], [2.3, 1.1], [1.2, 1.0]])
    for poly, name in ((cellA, "A"), (cellB, "B")):
        ax.add_patch(Polygon(poly, fill=False, ec="k"))
        ax.text(*poly.mean(0) + [0.1, 0.22], name)
    M = np.array([0.5, 0.45])
    ax.plot(*M, "ko", ms=4)
    ax.annotate("", (2.6, 0.45), M, arrowprops=dict(arrowstyle="->", color=C_PASS))
    ax.text(0.45, 0.55, "M", fontsize=8)
    ax.text(
        1.15,
        -0.12,
        "the +x ray from M crosses 1 face of A: odd -> M inside A",
        fontsize=7,
        color=C_PASS,
        ha="center",
        va="top",
    )
    F = np.array([1.15, 0.6])
    ax.plot(*F, "s", color=C_CROSS, ms=4)
    ax.text(
        1.0,
        1.12,
        "M on the shared face: the point moved by +eps x\nlies in B -> owner B, flag BOUNDARY",
        fontsize=7,
        color=C_CROSS,
        ha="center",
    )
    ax.set_xlim(-0.1, 2.9)
    ax.set_ylim(-0.3, 1.35)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title("(c) Owner by exact ray parity", fontsize=9)

    ax = fig.add_axes([0.71, 0.06, 0.27, 0.36])
    ax.axis("off")
    ax.text(
        0,
        1,
        "Per chord (one thread):\n"
        "1. candidates from the index\n"
        "2. fan triangles of the candidates\n"
        "3. breakpoints: exact segment-triangle\n    tests; t computed after the decision\n"
        "4. owner of each interval: cell holding\n    its midpoint (ray parity, symbolic\n"
        "    perturbation on faces)\n"
        "5. merge adjacent intervals of one cell\n    -> rows (cell, t0, t1, flag)",
        va="top",
        fontsize=8,
        family="monospace",
    )
    fig.savefig(os.path.join(OUT, "well_trace_exact.png"))
    plt.close(fig)


# Figure 4: parallel tracing -----------------------------------------------------------------
def figure_parallel():
    # (a, b) simulate OpenMP schedule(dynamic, 16) on 4 threads with the real work of each chord
    x, y, zf = box_grid(nx=40, ny=40, nz=30, dx=25.0, dz=4.0)
    src = WellCellSource.box(x, y, zf)
    wells = []
    for w in range(3):
        y0 = 150 + 300 * w
        path = np.array(
            [
                [100.0, y0, 960],
                [160, y0 + 20, 1040],
                [400 + 120 * w, y0 + 60, 1080],
                [950, y0 + 80, 1090],
            ]
        )
        wells.append(polyline_points(path, 12.0))
    chords = [(a, b) for wl in wells for a, b in zip(wl[:-1], wl[1:], strict=True)]
    cost = np.array(
        [trace(src, [np.array([a, b])])["stats"]["n_kernel"] + 1.0 for a, b in chords]
    )
    nrows = np.array(
        [
            np.count_nonzero(trace(src, [np.array([a, b])])["cell"] >= 0)
            for a, b in chords
        ]
    )
    nt, chunk = 4, 16
    free = np.zeros(nt)
    sched = []  # (thread, start, end, first chord, last chord)
    for g0 in range(0, len(chords), chunk):
        tid = int(np.argmin(free))
        work = cost[g0 : g0 + chunk].sum()
        sched.append(
            (tid, free[tid], free[tid] + work, g0, min(g0 + chunk, len(chords)) - 1)
        )
        free[tid] += work

    fig = plt.figure(figsize=(12, 7.6))
    cmap = plt.get_cmap("Set2")
    ax = fig.add_axes([0.06, 0.6, 0.55, 0.32])
    for tid, s, e, g0, g1 in sched:
        ax.barh(tid, e - s, left=s, color=cmap(tid), ec="k", lw=0.5)
        if e - s > 0.05 * free.max():
            ax.text(
                0.5 * (s + e), tid, f"{g0}-{g1}", ha="center", va="center", fontsize=6
            )
    ax.set_yticks(range(nt), [f"thread {t}" for t in range(nt)])
    ax.invert_yaxis()
    ax.set_xlabel("work (exact segment-triangle tests, from the real tracer)")
    ax.set_title(
        f"(a) {len(chords)} chords of 3 wells, schedule(dynamic, 16): an idle thread takes the next 16 chords;\n"
        "chords differ in cost (candidate cells and triangles), so chunks finish out of order"
    )

    # (b) per-thread buffers, prefix sums and the result in chord order
    ax = fig.add_axes([0.06, 0.04, 0.55, 0.4])
    ax.axis("off")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    total = nrows.sum()
    fill = np.zeros(nt)
    ys = {t: 0.9 - 0.13 * t for t in range(nt)}
    offs = np.concatenate([[0], np.cumsum(nrows)])
    for tid, _, _, g0, g1 in sched:
        n = nrows[g0 : g1 + 1].sum()
        x0 = 0.12 + 0.86 * fill[tid] / total * 1.9
        w = 0.86 * n / total * 1.9
        ax.add_patch(Rectangle((x0, ys[tid]), w, 0.08, fc=cmap(tid), ec="k", lw=0.4))
        fill[tid] += n
        xr = 0.12 + 0.86 * offs[g0] / total
        wr = 0.86 * n / total
        ax.add_patch(Rectangle((xr, 0.08), wr, 0.1, fc=cmap(tid), ec="k", lw=0.4))
        if g0 % 64 == 0:
            ax.add_patch(
                FancyArrowPatch(
                    (x0 + w / 2, ys[tid]),
                    (xr + wr / 2, 0.18),
                    arrowstyle="->",
                    mutation_scale=7,
                    lw=0.6,
                    color="0.35",
                )
            )
    for t in range(nt):
        ax.text(0.0, ys[t] + 0.04, f"buffer {t}", va="center", fontsize=8)
    ax.text(0.0, 0.13, "result", va="center", fontsize=8)
    ax.text(
        0.12,
        0.02,
        "row offset of chord g = prefix sum of the row counts of chords 0..g-1; "
        "copies run in parallel",
        fontsize=8,
    )
    ax.set_title(
        "(b) Each thread appends its chords' rows to its own buffer (no locks); a span records where they are.\n"
        "Rows are then copied to the result in chord order, so it is bitwise identical for any thread count",
        loc="left",
    )

    # (c) time one large trace on 1 to 16 threads, after building the index once
    x, y, zf = box_grid(nx=250, ny=250, nz=60, dx=20.0, dz=2.0)
    big = WellCellSource.box(x, y, zf)
    trace(
        big, [np.array([[100.0, 100.0, 980.0], [110.0, 110.0, 990.0]])]
    )  # builds the index
    branches = []
    for w in range(24):
        a = 2 * np.pi * w / 24
        c0 = np.array([2500.0, 2500.0, 960.0])
        heel = c0 + [600 * np.cos(a), 600 * np.sin(a), 110]
        toe = c0 + [2300 * np.cos(a), 2300 * np.sin(a), 120 + 5 * np.sin(5 * a)]
        branches.append(
            polyline_points(np.array([c0 + [0, 0, 0], c0 + [0, 0, 60], heel, toe]), 2.0)
        )
    threads = [t for t in (1, 2, 4, 8, 16) if t <= os.cpu_count()]
    times, ref = [], None
    for t in threads:
        best = np.inf
        for _ in range(3):
            t0 = time.perf_counter()
            res = trace(big, branches, t)
            best = min(best, time.perf_counter() - t0)
        times.append(best)
        rows = np.column_stack([res["cell"], res["t0"], res["t1"]])
        same = ref is None or (
            rows.shape == ref.shape
            and np.array_equal(rows.view(np.uint8), ref.view(np.uint8))
        )
        assert same, f"rows differ for {t} threads"
        ref = rows if ref is None else ref
    n_chords = sum(len(b) - 1 for b in branches)
    ax = fig.add_axes([0.7, 0.2, 0.27, 0.6])
    ax.plot(threads, times[0] / np.array(times), "o-", color=C_PASS, label="measured")
    ax.plot(threads, threads, "--", color="0.5", label="ideal")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log", base=2)
    ax.set_xticks(threads, [str(t) for t in threads])
    ax.set_yticks(threads, [str(t) for t in threads])
    ax.set_xlabel("OpenMP threads (n_threads)")
    ax.set_ylabel("speedup of trace()")
    ax.legend(loc="upper left")
    ax.set_title(
        f"(c) {len(branches)} wells, {n_chords} chords,\n{250 * 250 * 60 / 1e6:.2f} M cells; "
        f"1 thread {1e3 * times[0]:.0f} ms (index built before)\nrows bitwise identical for all counts",
        fontsize=9,
    )
    fig.savefig(os.path.join(OUT, "well_trace_parallel.png"))
    plt.close(fig)
    return threads, times, n_chords


# Figure 5: projection well index of one cell --------------------------------------------------
def axis_cfs(L, k, D, rw, skin=0.0):
    """Return the connection factors of each piece as an (n, 4) array: CF_1, CF_2 and CF_3
    from its length along one cell axis alone, and the total CF, their quadrature sum.
    projection_cf computes them from L, k, D, rw and skin."""
    from darts.wells.well_index import projection_cf

    parts = [projection_cf(L * np.eye(3)[d], k, D, rw, skin)[0] for d in range(3)]
    return np.column_stack(parts + [projection_cf(L, k, D, rw, skin)[0]])


def figure_wi_projection():
    from darts.wells.well_index import projection_lengths

    fig = plt.figure(figsize=(12, 4.6))

    # (a) a dipping hexahedron with its hex_ecl frame and sizes, and a traced piece's projections
    dip, th, w = np.deg2rad(15.0), 8.0, 40.0
    top = lambda x: 10.0 + x * np.tan(dip)  # noqa: E731
    xs = [0.0, w, w, 0.0]
    nodes = []
    for dz in (0.0, th):  # VTK order with nodes 0-3 on the -K face and 4-7 on the +K face, z down
        for x, y in zip(xs, [0.0, 0.0, 20.0, 20.0], strict=True):
            nodes.append((x, y, top(x) + dz))
    nodes = np.array(nodes)
    src = WellCellSource.cells(
        nodes, np.array([0, 8], dtype=np.int64), np.arange(8, dtype=np.int64)
    )
    f = src.frames(np.array([0], dtype=np.int64), "hex_ecl")
    R, D = f["R"][0], f["D"][0]
    P, Q = np.array([-6.0, 10.0, 12.0]), np.array([46.0, 10.0, 27.0])
    r = trace(src, [np.array([P, Q])])
    i = int(np.flatnonzero(r["cell"] == 0)[0])
    p0, p1 = P + r["t0"][i] * (Q - P), P + r["t1"][i] * (Q - P)
    dP = R @ (p1 - p0)
    ax = fig.add_axes([0.04, 0.12, 0.3, 0.72])
    sec = nodes[[0, 1, 5, 4]][:, [0, 2]]
    ax.add_patch(Polygon(sec, fc="#f3f3f3", ec="k"))
    ax.plot([P[0], Q[0]], [P[2], Q[2]], color=C_CHORD, lw=1, ls="--")
    ax.plot([p0[0], p1[0]], [p0[2], p1[2]], color=C_CHORD, lw=2.5)
    c = sec.mean(0)
    for e, name in ((R[0], "e1"), (R[2], "e3")):
        ax.annotate("", c + 9 * e[[0, 2]], c, arrowprops=dict(arrowstyle="->", lw=1.6))
        ax.text(*(c + 10.5 * e[[0, 2]] + [0, 1.5]), name, fontsize=9)
    a = p0[[0, 2]]
    b = a + dP[0] * R[0][[0, 2]]
    ax.plot(*np.array([a, b]).T, color=C_PASS, lw=2)
    ax.plot(*np.array([b, p1[[0, 2]]]).T, color=C_CROSS, lw=2)
    ax.text(2, 8.5, f"L1 = {abs(dP[0]):.1f} m (along e1)", color=C_PASS, fontsize=8)
    ax.text(30, 31.5, f"L3 = {abs(dP[2]):.1f} m\n(along e3)", color=C_CROSS, fontsize=8)
    ax.set_xlim(-8, 48)
    ax.set_ylim(36, 2)
    ax.set_aspect("equal")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("depth z [m]")
    ax.set_title(
        "(a) Cell frame (hex_ecl): e3 normal to the face-centre\nvectors I, J; "
        f"DX, DY, DZ = {D[0]:.0f}, {D[1]:.0f}, {D[2]:.0f} m (OPM getCellDims).\n"
        "Traced piece (red) projected on the axes",
        fontsize=9,
    )

    # (b) Peaceman's anisotropic radius in the cross-section normal to axis 1
    k2, k3, D2, D3, rw = 100.0, 10.0, 20.0, 8.0, 0.1
    q = (k3 / k2) ** 0.25
    r0 = 0.28 * np.hypot(q * D2, D3 / q) / (q + 1 / q)
    ax = fig.add_axes([0.38, 0.12, 0.26, 0.72])
    ax.add_patch(Rectangle((-D2 / 2, -D3 / 2), D2, D3, fc="#f3f3f3", ec="k"))
    from matplotlib.patches import Ellipse

    ax.add_patch(Ellipse((0, 0), 2 * r0 / q, 2 * r0 * q, fill=False, ec=C_PASS, lw=1.8))
    ax.plot(0, 0, "o", color=C_CHORD, ms=5)
    ax.annotate("", (r0 / q, 0), (0, 0), arrowprops=dict(arrowstyle="->", color=C_PASS))
    ax.text(0.4, -0.35, f"r0 = {r0:.2f} m", color=C_PASS, fontsize=8)
    ax.text(
        -D2 / 2 + 0.4,
        -D3 / 2 + 1.6,
        f"k2 = {k2:.0f} mD along e2\nk3 = {k3:.0f} mD along e3",
        fontsize=8,
    )
    ax.text(-0.5, 2.6, f"well (rw = {rw} m)", fontsize=8, color=C_CHORD, ha="center")
    ax.annotate(
        "",
        (0, 0.15),
        (-0.5, 2.1),
        arrowprops=dict(arrowstyle="->", color=C_CHORD, lw=0.8),
    )
    ax.set_xlim(-D2 / 2 - 1, D2 / 2 + 1)
    ax.set_ylim(D3 / 2 + 1, -D3 / 2 - 1)
    ax.set_aspect("equal")
    ax.set_xlabel(f"e2: DY = {D2:.0f} m")
    ax.set_ylabel(f"e3: DZ = {D3:.0f} m")
    ax.set_title(
        "(b) Section across axis 1: Peaceman r0 of D2, D3, k2, k3\n"
        "(ellipse: the isobar of r0 in the anisotropic medium)\n"
        r"$CF_1 = 2\pi c_D \sqrt{k_2 k_3}\, L_1 / (\ln(r_0/r_w) + S)$",
        fontsize=9,
    )

    # (c) CF against inclination for a straight piece through the centre of a 25 x 25 x 5 m cell
    dx, dz, kh, kv, rw = 25.0, 5.0, 100.0, 10.0, 0.1
    box = WellCellSource.box(
        np.array([0.0, dx]), np.array([0.0, dx]), np.array([[[0.0, dz]]])
    )
    k = np.diag([kh, kh, kv])[None]
    inc = np.linspace(0.0, 90.0, 181)
    rows, length = [], []
    for a in np.deg2rad(inc):
        u = np.array([np.sin(a), 0.0, np.cos(a)])
        c0 = np.array([dx / 2, dx / 2, dz / 2])
        rr = trace(box, [np.array([c0 - 100 * u, c0 + 100 * u])])
        j = int(np.flatnonzero(rr["cell"] == 0)[0])
        piece = 200 * u * (rr["t1"][j] - rr["t0"][j])
        L = projection_lengths(piece[None], k)
        rows.append(axis_cfs(L, k, np.array([[dx, dx, dz]]), rw)[0])
        length.append(np.linalg.norm(piece))
    rows = np.array(rows)
    ax = fig.add_axes([0.7, 0.12, 0.25, 0.72])
    ax.plot(inc, rows[:, 0], color=C_PASS, label="CF1 (piece along x)")
    ax.plot(inc, rows[:, 2], color=C_CROSS, label="CF3 (piece along z)")
    ax.plot(inc, rows[:, 3], color="k", lw=2, label="CF = |(CF1, CF2, CF3)|")
    ax.set_xlabel("inclination [deg] (0 = vertical)")
    ax.set_ylabel("CF [m³·cP/(day·bar)]")
    ax2 = ax.twinx()
    ax2.plot(inc, length, color="0.5", ls=":", label="in-cell length")
    ax2.set_ylabel("in-cell length [m]", color="0.4")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=7)
    ax.set_title(
        f"(c) One {dx:.0f}×{dx:.0f}×{dz:.0f} m cell, kh = {kh:.0f}, kv = {kv:.0f} mD,\n"
        "piece through its centre (tracer + projection_cf):\n"
        "corner to corner (78.7°) it has length on both axes",
        fontsize=9,
    )
    fig.savefig(os.path.join(OUT, "well_index_projection.png"))
    plt.close(fig)


# Figure 6: well indices of a real well ------------------------------------------------------
def figure_wi_example():
    import warnings

    from darts.engines import timer_node

    from darts.reservoirs.struct_reservoir import StructReservoir
    from darts.wells import Completion, Trajectory, build_well_geometry
    from darts.wells.segments import FLOW, SHUT

    t = timer_node()
    t.node["initialization"] = timer_node()
    nx, ny, nz, dx, dz = 40, 3, 20, 25.0, 5.0
    k_layer = np.array(
        [
            60,
            80,
            120,
            200,
            300,
            250,
            150,
            90,
            60,
            40,
            30,
            50,
            120,
            400,
            600,
            500,
            300,
            150,
            80,
            50.0,
        ]
    )
    kx = np.repeat(k_layer, nx * ny)
    res = StructReservoir(
        t, nx, ny, nz, dx, dx, dz, kx, kx, 0.1 * kx, 0.2, start_z=1000.0
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res.init_reservoir()
    traj = Trajectory.from_xyz(
        [[60, 37.5, 985], [60, 37.5, 1015], [160, 37.5, 1068], [960, 37.5, 1080]]
    )
    comps = [
        Completion(40, 260),
        Completion(420, 700, skin=3.0),
        Completion(760, 980, open=False),
    ]
    g = build_well_geometry(res, "P1", traj, comps)
    con, iv = g.connections, g.intervals

    fig = plt.figure(figsize=(12, 8.2))
    # (a) pipeline
    ax = fig.add_axes([0.03, 0.84, 0.94, 0.12])
    ax.axis("off")
    ax.set_title(
        "(a) From traced pieces to connection factors (darts.wells.segments, well_index)",
        loc="left",
    )
    steps = [
        "trace()\npieces (cell, MD range,\np0, p1) per chord",
        "group per cell:\nbranch, completion\n(pieces of one completion)",
        "lengths along the cell\naxes: L_d = |R ΔP|_d\n(summed per group)",
        "per axis d: Peaceman r0,\nCF_d; CF = |(CF_1, CF_2, CF_3)|",
        "record per cell:\ncf = Σ multiplier·CF\nover open groups",
    ]
    for n, s in enumerate(steps):
        x0 = 0.005 + n * 0.2
        ax.add_patch(
            Rectangle(
                (x0, 0.05), 0.17, 0.9, fc="#eef4fb", ec=C_PASS, transform=ax.transAxes
            )
        )
        ax.text(
            x0 + 0.085,
            0.5,
            s,
            ha="center",
            va="center",
            fontsize=8,
            transform=ax.transAxes,
        )
        if n:
            ax.annotate(
                "",
                (x0, 0.5),
                (x0 - 0.03, 0.5),
                xycoords="axes fraction",
                arrowprops=dict(arrowstyle="->"),
            )

    # (b) section with permeability, trajectory and completions
    ax = fig.add_axes([0.07, 0.47, 0.86, 0.32])
    j = 1
    im = ax.imshow(
        np.tile(k_layer[:, None], (1, nx)),
        extent=(0, nx * dx, 1000 + nz * dz, 1000),
        aspect="auto",
        cmap="YlGn",
        norm=matplotlib.colors.LogNorm(),
    )
    cells_con = con["cell"]
    for cell, kind in zip(cells_con, con["kind"], strict=True):
        i, kk = cell % nx, cell // (nx * ny)
        assert (cell // nx) % ny == j
        style = (
            dict(ec="k", lw=1.1) if kind == FLOW else dict(ec="0.4", lw=0.8, ls="--")
        )
        ax.add_patch(Rectangle((i * dx, 1000 + kk * dz), dx, dz, fill=False, **style))
    xyz = np.vstack([iv["p0"], iv["p1"][-1:]])
    ax.plot(xyz[:, 0], xyz[:, 2], color="0.3", lw=1)
    colours = {0: C_PASS, 1: C_CROSS, 2: "0.55"}
    labels = {
        0: "completion 1 (open)",
        1: "completion 2 (open, skin 3)",
        2: "completion 3 (shut)",
    }
    for n, cp in enumerate(comps):
        sel = (iv["md1"] > cp.md_top) & (iv["md0"] < cp.md_bottom)
        for a, b in zip(iv["p0"][sel], iv["p1"][sel], strict=True):
            ax.plot(
                [a[0], b[0]],
                [a[2], b[2]],
                color=colours[n],
                lw=3.5,
                solid_capstyle="butt",
            )
        ax.plot([], [], color=colours[n], lw=3.5, label=labels[n])
    ax.set_xlim(0, nx * dx)
    ax.set_ylim(1000 + nz * dz, 1000)
    ax.set_xlabel("x [m]")
    ax.set_ylabel("TVD [m]")
    ax.legend(loc="lower left", fontsize=8, ncol=3)
    cb = fig.colorbar(im, ax=ax, pad=0.01, fraction=0.03)
    cb.set_label("kx = ky [mD] (kz = 0.1 kx)")
    cb.set_ticks(
        [30, 60, 100, 200, 400, 600], labels=["30", "60", "100", "200", "400", "600"]
    )
    cb.minorticks_off()
    ax.set_title(
        f"(b) StructReservoir {nx}×{ny}×{nz}, {dx:.0f}×{dx:.0f}×{dz:.0f} m cells, layered k; section j = {j}: "
        "the well's connection cells (solid: FLOW, dashed: SHUT)"
    )

    # (c) CF per connection along MD
    ax = fig.add_axes([0.07, 0.07, 0.86, 0.3])
    for cell, kind, cf, cfo in zip(
        cells_con, con["kind"], con["cf"], con["cf_open"], strict=True
    ):
        sel = iv["cell"] == cell
        m0, m1 = iv["md0"][sel].min(), iv["md1"][sel].max()
        n = next(
            n for n, cp in enumerate(comps) if cp.md_top < m1 and cp.md_bottom > m0
        )
        if kind == SHUT:
            ax.bar(
                m0,
                cfo,
                m1 - m0,
                align="edge",
                fc="none",
                ec="0.45",
                hatch="///",
                lw=0.8,
            )
        else:
            ax.bar(m0, cf, m1 - m0, align="edge", color=colours[n], ec="k", lw=0.4)
    for cp in comps:
        ax.axvspan(cp.md_top, cp.md_bottom, color="0.92", zorder=-1)
    big = int(np.argmax(con["cf"]))
    sel = iv["cell"] == cells_con[big]
    L = con["L"][big]
    ax.annotate(
        f"cell k = {cells_con[big] // (nx * ny)}: L = ({L[0]:.1f}, {L[1]:.1f}, {L[2]:.1f}) m,\n"
        f"Kh = {con['kh'][big]:.0f} mD·m, r0 = {con['r0'][big][0]:.2f} m, CF = {con['cf'][big]:.1f}",
        (iv["md0"][sel].min(), con["cf"][big]),
        (330, 0.92 * con["cf"][big]),
        fontsize=8,
        arrowprops=dict(arrowstyle="->"),
    )
    ax.set_xlim(0, iv["md1"].max())
    ax.set_xlabel("MD [m]")
    ax.set_ylabel("CF [m³·cP/(day·bar)]")
    ax.set_title(
        "(c) CF of every connection over its MD range (build_well_geometry): the build section crosses "
        "layers, so short pieces;\nskin 3 lowers completion 2; the shut completion keeps WI 0 "
        "and its CF in cf_open (hatched) for set_connection_factors()"
    )
    fig.savefig(os.path.join(OUT, "well_index_example.png"))
    plt.close(fig)
    return g


if __name__ == "__main__":
    figure_bvh()
    src, stations, r = figure_columns()
    figure_exact(src, stations, r)
    print(figure_parallel())
    figure_wi_projection()
    figure_wi_example()
