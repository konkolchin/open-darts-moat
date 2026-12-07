# How the tracer intersects the mesh

The tracer finds the parts of a well trajectory that lie in each cell of the mesh. It is written in C++
(`discretizer/src/mesh/well_trace.cpp`) and used from Python as `darts.discretizer.WellCellSource`.

A trajectory consists of branches: the main bore and its laterals. Each branch is a polyline through its stations.
The tracer cuts every branch into chords, the straight segments between consecutive stations, and every chord into
pieces that each lie in one cell or in no cell. Each piece becomes one row of the trace, with its cell, the chord
parameters t0 and t1 of its ends (0 at the first station of the chord, 1 at the next one) and a flag.

Each chord goes through two phases:

1. A broad phase collects a few candidate cells from a spatial index, so that the chord is not tested against every
   cell of the mesh.
2. An exact phase intersects the chord with the faces of these candidate cells only.

Chords do not depend on each other, so they are traced in parallel.

The tracer serves the mesh families S (`StructReservoir`), C (`CPG_Reservoir`, corner-point grids), U
(`UnstructReservoir` and model-local TPFA reservoirs) and M (`UnstructReservoirMech` and model-local MPFA
reservoirs). Radial grids (SR `StructRadialReservoir` and TR `TrajectoryRadialReservoir`) do not use it: their wells
follow the axis of the grid, and `darts.wells` cuts the trajectory at the faces of the innermost ring of cells
directly.

The figures come from `docs/technical_reference/images/wells/well_trace_figures.py`. Their pieces, rows and counters
are those of the real tracer. The tracer does not expose its tree, so the script rebuilds the tree in Python with the
rules of the C++ code, and the OpenMP schedule in figure 4a is simulated from per-chord counters of the tracer.

## Broad phase: a bounding-volume hierarchy

The spatial index is a bounding-volume hierarchy (BVH), not an octree or a uniform grid. A BVH is a binary tree in
which every node stores an axis-aligned box that encloses all the items below it. The tracer builds one tree over the
axis-aligned boxes of the cells (U and M meshes) or of the grid columns (S and C grids, see the next section). A
second tree indexes the fracture polygons, each thickened by its aperture.

The tree is built from the root down:

1. The root holds all items. A node with at most 8 items is a leaf. A node with more items is split in two.
2. The split runs along the axis on which the centres of the items' boxes are spread the widest.
3. The left child takes the `8·2^a` items with the smallest box centres along that axis, where `8·2^a` is the largest
   count of this form (8, 16, 32, ...) below the node's item count. That is at least half of the items. The right
   child takes the rest.
4. Items with equal centres are ordered by their id, so the tree does not depend on the sort implementation.

As a result, every leaf holds 8 items, except one leaf that holds the remaining 1 to 8, and every item is stored
once. Because the splits follow the items rather than fixed planes, the tree adapts to graded and locally refined
meshes (figure 1a).

To query the tree, a chord walks down from the root and tests at each node whether the chord meets the node's box.
This is a slab test: the chord is clipped against the three pairs of parallel planes that bound the box, and it meets
the box if a part of it remains. A node whose box the chord misses is pruned, together with all nodes below it. The
items of the leaves that the chord reaches are *gathered*. A gathered cell becomes a *candidate* if the chord also
meets the cell's own box (figure 1b).

All boxes are widened by 64 ulp (units in the last place, the spacing of double-precision numbers) of the largest
coordinate of the mesh and the chord. This margin covers the rounding errors of the box tests, so rounding never drops
a cell that the chord does cross.

![BVH over a graded unstructured mesh and the query of one chord](images/wells/well_trace_bvh.png)

**Figure 1.** (a) The leaves of the BVH over the 512 cells of a graded, distorted mesh (colour = leaf), and the node
boxes of the top four levels. (b) The query of one chord: the visited nodes that are pruned (grey dashed), the leaves
that the chord hits (blue), the gathered cells, the candidates, and the cells that the chord crosses according to the
exact trace.

## Structured and corner-point grids: columns, then layers

On S and C grids, the tree does not index the `nx·ny·nz` cells but the `nx·ny` columns of cells (the cells of all
layers at one i, j). The box of a column spans the column over all its layers: in x and y, the extent of its pillars
between the top and the bottom of the column, and in depth, the range of all its corners.

For a gathered column whose box the chord meets, the tracer selects the layers that the chord can cross:

1. It takes the depth range `[za, zb]` of the part of the chord inside the box of the column.
2. Each layer k of the column has the depth range `[lo_k, hi_k]` of its cell, from the smallest to the largest corner
   depth.
3. Two bisections over k find the first layer with `hi_k ≥ za` and the first layer with `lo_k > zb`. The layers from
   the first one up to, but not including, the second one are those whose depth range overlaps `[za, zb]`
   (figure 2b).
4. Each cell of these layers becomes a candidate if the chord meets its box, as on U and M meshes.

The bisection needs `lo_k` and `hi_k` that do not decrease with k. The index marks, when it is built, the columns
where they do decrease (e.g. layers that cross after a reverse fault), and such a column is scanned layer by layer
instead.

A grid of `nx·ny·nz` cells therefore costs a tree over `nx·ny` items and a few depth comparisons per column.

![Column index of a structured grid and layer bisection in one column](images/wells/well_trace_columns.png)

**Figure 2.** (a) Plan view of a 16 × 12 × 14 box grid with a dome and a fault throw: the BVH leaves over its 192
columns and, for the chords of one well, the gathered columns, the columns whose box a chord meets and the columns
that the well crosses. (b) The column (4, 3) on the build section: the depth range of the chord in the column, and the
layers that the two bisections select.

## Exact phase: breakpoints and owners

The faces of the candidate cells are split into triangles. A triangular face is used as it is. A quadrilateral face,
which is in general not planar, becomes a fan of 4 triangles around the mean of its corners v0, v1, v2, v3. The mean
is summed by diagonals: `((v0 + v2) + (v1 + v3)) / 4`.

The order of these additions matters. A neighbour that shares the 4 corners goes round the face the other way,
possibly starting from another corner. Floating-point addition is commutative (a + b equals b + a exactly) but not
associative ((a + b) + c can differ from a + (b + c) in the last bit). A sum in corner order could therefore give the
two cells different centres. The sum by diagonals gives both cells the same bits, so they build the same 4 triangles,
and the cell surfaces are watertight: neighbouring cells leave no gap and no overlap between them (figure 3a).

The exact phase then processes each chord P → Q in three steps:

1. **Breakpoints.** A breakpoint is a point where the chord crosses a fan triangle (a, b, c). The tracer decides this
   with Shewchuk's exact predicates, which compute the sign of a determinant without rounding errors. The chord
   crosses the triangle if both of these conditions hold:
   - `orient3d(a, b, c, P)` and `orient3d(a, b, c, Q)` have opposite signs, or one of them is zero. The sign of
     `orient3d(a, b, c, X)` tells on which side of the plane of the triangle the point X lies, and zero means that X
     lies in the plane.
   - The three edge tests agree: `orient3d(P, Q, a, b)`, `orient3d(P, Q, b, c)` and `orient3d(P, Q, c, a)` do not
     have opposite signs (a zero agrees with either sign). The line through P and Q then passes through the triangle
     or its boundary.

   A chord that lies in the plane of a triangle breaks where it crosses the lines through the triangle's edges, which
   the exact two-dimensional predicate `orient2d` decides. Such a chord can leave a cell across an edge where no
   triangle crosses it, and these breakpoints make sure that the change of cell is found. Breakpoints that are not
   needed do no harm: the intervals on both sides of such a breakpoint get the same owner and are merged again in
   step 3.

   The chord parameter t of a crossing is computed only after this exact decision, so rounding of t never decides
   whether a crossing exists.
2. **Owners.** The sorted breakpoints cut the chord into elementary intervals. Each interval belongs to the candidate
   cell that contains its midpoint M. The tracer decides this by exact ray parity (figure 3c): a ray from M in the +x
   direction crosses the fan triangles of a cell an odd number of times if M lies inside the cell, and an even number
   of times if M lies outside. A ray that hits an edge or a corner of a triangle exactly is handled by the symbolic
   perturbation described below. On S grids, whose cells are axis-aligned boxes, comparisons of coordinates replace
   the ray.
   - **M on a face.** M can lie exactly on the surface of a candidate, for example when the interval runs along a face
     between two cells. If M then lies inside no candidate, the tracer moves M symbolically, by an infinitesimal ε
     along +x, ε² along +y and ε³ along +z (the Simulation of Simplicity technique). The moved point is never
     computed: the exact predicates evaluate the limit ε → 0. The cell that holds the moved point owns the interval,
     and the row is flagged BOUNDARY. If no cell holds the moved point, for example on the outer surface of the mesh,
     the tracer tries the other signs and axis orders, 24 perturbations in a fixed order, so the decision is
     reproducible. If none of them resolves the owner, for example where the chord hits an acute outer edge of the
     mesh exactly or runs in a self-intersecting face, the row gets no cell and the flag DEGENERATE, and
     `build_well_geometry()` raises an error that names the cells.
   - **Overlapping cells.** If several cells contain M, the row is flagged OVERLAP. It goes to an active cell (a cell
     of the engine) before an inactive one, and among those to the cell with the lowest id.
3. **Rows.** Adjacent intervals with the same cell and flag are merged into one row (cell, t0, t1, flag). The parts of
   a branch that lie in no cell get their flag once the whole branch is traced: OUTSIDE before the first and after the
   last piece of the branch in the mesh, and GAP between them (figure 3b).

![Fan triangles of a warped face, breakpoints on a chord and ownership by ray parity](images/wells/well_trace_exact.png)

**Figure 3.** (a) A warped top face fanned into 4 triangles, and a chord that crosses one of them. (b) The rows of
chord 1 of figure 2, from the tracer: the breakpoints at the ends of the rows, the midpoints that decide the owners,
and the owning cells (i, j, k). The chord starts above the grid, so its first piece has no cell (OUTSIDE).
(c) Ownership by ray parity, and the symbolic perturbation that decides the owner of a midpoint on a shared face.

## Parallel tracing

`trace()` runs all its chords, from all branches and all wells of the call, through one OpenMP loop with
`schedule(dynamic, 16)`: a thread that becomes free takes the next 16 chords. This balances chords of very different
cost. A chord in thin layers or along faces has more candidates and triangles than a chord through a large cell
(figure 4a).

- **No locks.** Every thread has its own scratch buffers and appends the rows of its chords to its own output buffer,
  so the loop needs no locks, and no two threads write to the same data. For each chord, the thread records where the
  rows of the chord are in its buffer.
- **Chord order.** After the loop, prefix sums of the row counts per chord give the offset of each chord's rows in the
  result, and a second parallel loop copies the rows there, in chord order (figure 4b). The result is therefore
  bitwise identical for any thread count. The figure script checks this: it compares the rows traced with 1 to 16
  threads bit for bit.
- **Errors.** Exceptions do not leave the parallel region. Each thread keeps the error of its lowest-numbered failing
  chord. After the loop, the error of the lowest failing chord of all is raised, with its branch and chord numbers.
- **Thread count.** The number of threads is the argument `n_threads` of `WellCellSource.trace()`. `darts.wells` uses
  its default, 0, which means the OpenMP default (`OMP_NUM_THREADS`). `add_trajectory_wells()` traces all its wells in
  one call per `node_depth` setting (the depth rule of the EPM nodes, which on S grids also selects the depth frame of
  the trace). This gives the loop more chords than one call per well.
- **Index lifetime and size.** The index is built once, by the first trace on a reservoir, and later traces reuse it
  until `release(reservoir)`. `add_trajectory_wells()` releases it when it has built its wells. The index takes about
  18 B per column or cell (the tree nodes and the item order), plus 49 B per column on S and C grids (the box of the
  column and the flag that selects bisection or a scan). `g.stats` of a well geometry `g` reports `n_items` (the
  number of indexed items) and `index_bytes` (the size of the index). It also reports two counters summed over the
  chords of the trace call: `n_gathered` (items gathered from the tree) and `n_candidates` (cells whose box the chord
  meets).

![Dynamic OpenMP schedule of chords, per-thread buffers copied in chord order, and measured speedup](images/wells/well_trace_parallel.png)

**Figure 4.** (a) The `schedule(dynamic, 16)` of 228 chords of 3 wells on 4 threads. It is simulated with the work of
each chord taken from the tracer's counter `n_kernel`, the number of crossings that the exact tests find on the chord,
counted per triangle. (b) The rows in the per-thread buffers, and their place in the result. (c) The measured speedup of
`trace()` for 24 wells (28 392 chords) on a 250 × 250 × 60 box grid, with the index already built, on a 16-thread WSL2
machine. The speedup depends on the hardware.
