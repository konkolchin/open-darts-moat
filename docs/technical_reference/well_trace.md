# How the tracer intersects the mesh

The tracer (`discretizer/src/mesh/well_trace.cpp`, Python `darts.discretizer.WellCellSource`) cuts every branch of a
trajectory into chords, the straight segments between consecutive stations, and every chord into pieces, one per
cell it crosses. Each chord goes through two phases: a broad phase that collects a few candidate cells from a spatial
index, and an exact phase that intersects the chord with the faces of those candidates only. Chords are independent,
so they are traced in parallel. The figures come from
`docs/technical_reference/images/wells/well_trace_figures.py`: pieces, rows and counters are those of the real
tracer; the tree is rebuilt in Python with the rules of the C++ code, and the OpenMP schedule in figure 4a is
simulated from per-chord counters of the tracer.

**Broad phase: a bounding-volume hierarchy.** The index is a bounding-volume hierarchy (BVH), not an octree or a
uniform grid. It is built over the axis-aligned boxes of the cells (U, M) or of the grid columns (S, C), plus a
second tree over the fracture polygons, thickened by their aperture.

- Build: an inner node splits its items along the longest axis of their box centres. The left child takes the
  `8·2^a` items with the smallest centres, the largest such count below the node's item count, so at least half of
  them. Ties are broken by item id, so the tree does not depend on the sort implementation. Leaves hold 8 items and
  every item is stored once. Because the splits follow the items rather than fixed planes, the tree adapts to graded
  and locally refined meshes (figure 1a).
- Query: a chord walks down the tree with a slab test of its segment against each node box. A node whose box it
  misses is pruned with all its descendants. The items of the leaves it reaches are *gathered*, and a gathered cell
  becomes a *candidate* if the chord also meets its own box (figure 1b). Boxes are widened by 64 ulp of the
  coordinates, so rounding never drops a cell the chord does cross.

![BVH over a graded unstructured mesh and the query of one chord](images/wells/well_trace_bvh.png)

**Figure 1.** (a) Leaves of the BVH over 512 cells of a graded, distorted mesh (colour = leaf) and the node boxes of the
top four levels. (b) One chord: visited nodes that are pruned (grey dashed), leaves it hits (blue), gathered cells,
candidates and the cells crossed according to the exact trace.

**Structured and corner-point sources: columns, then layers.** For S and C meshes the tree indexes the `nx·ny`
columns, each column boxed by the extent of its pillars over all layers. A gathered column whose box the chord meets
gives the depth range `[za, zb]` of the chord inside that column. Two bisections on the layer depth ranges
`[lo_k, hi_k]` then give the first layer with `hi_k ≥ za` and the first with `lo_k > zb`, and the layers between them
become candidates (figure 2b). The bisection needs `lo_k` and `hi_k` that do not decrease with k; a column where they
do (e.g. layers that cross after a reverse fault) is scanned layer by layer. A grid of `nx·ny·nz` cells therefore
costs a tree over `nx·ny` items and a few depth comparisons per column.

![Column index of a structured grid and layer bisection in one column](images/wells/well_trace_columns.png)

**Figure 2.** (a) Plan view of a 16 × 12 × 14 box grid with a dome and a fault throw: the BVH leaves over its 192
columns, and per chord the gathered columns, the columns whose box the chord meets and the columns it crosses.
(b) The column (4, 3) on the build section: the depth range of the chord in the column and the layers that the two
bisections select.

**Exact phase: breakpoints and owners.** The candidates' faces are fanned into triangles. A quadrilateral face, which
is in general not planar, becomes the fan of 4 triangles around the mean of its corners v0, v1, v2, v3, summed by
diagonals: `((v0 + v2) + (v1 + v3)) / 4`. A neighbour that shares the 4 corners goes round the face the other way,
possibly from another corner; floating-point addition is commutative but not associative, so this grouping, unlike a
sum in corner order, gives both cells the same bits. They build the same 4 triangles, and the cell surfaces are
watertight (figure 3a).

1. Breakpoints: the chord P → Q crosses a fan triangle (a, b, c) where Shewchuk's exact `orient3d(a, b, c, P)` and
   `orient3d(a, b, c, Q)` have opposite signs, or one is zero, and the three edge tests agree. A chord in the plane
   of a triangle breaks where it crosses the triangle's edges (exact `orient2d`). The chord parameter t of a crossing
   is computed only after this exact decision, so rounding of t never decides whether a crossing exists.
2. Owners: the sorted breakpoints cut the chord into elementary intervals. Each interval belongs to the candidate cell
   that contains its midpoint M, which is decided by the parity of the faces of that cell that a +x ray from M
   crosses (exact ray parity, figure 3c). If M lies on a face, M is moved symbolically by +ε along x (then y, then
   z, in a fixed order, so the decision is reproducible), and the cell holding the moved point wins; the row is
   flagged BOUNDARY. Cells that contain M and overlap give OVERLAP, owned by the first active cell, then the lowest
   id.
3. Rows: adjacent intervals with the same cell and flag are merged into one row (cell, t0, t1, flag). The parts of a
   branch outside every cell become OUTSIDE before its first and after its last piece on the mesh, and GAP between
   them (figure 3b).

![Fan triangles of a warped face, breakpoints on a chord and ownership by ray parity](images/wells/well_trace_exact.png)

**Figure 3.** (a) A warped top face fanned into 4 triangles and a chord crossing one of them. (b) The rows of chord 1
of figure 2 from the tracer: breakpoints at the row ends, the midpoints that decide the owners and the owning cells
(i, j, k). The chord starts above the grid, so its first piece has no cell (OUTSIDE). (c) Ownership by ray parity,
and the symbolic perturbation that decides a midpoint on a shared face.

**Parallel tracing.** `trace()` runs its chords, from all branches and all wells of the call, through one OpenMP
loop with `schedule(dynamic, 16)`. A thread that becomes free takes the next 16 chords, which balances chords of
very different cost: a chord in thin layers or along faces has more candidates and triangles than a chord through a
large cell (figure 4a).

- Every thread has its own scratch buffers and appends its chords' rows to its own output buffer, so the loop has no
  locks and no shared writes. For each chord it records where its rows are in that buffer.
- After the loop, prefix sums of the row counts per chord give each chord's offset in the result, and a second
  parallel loop copies the rows there, in chord order (figure 4b). The result is therefore bitwise identical for any
  thread count. The script compares the rows for 1 to 16 threads bit for bit.
- Exceptions do not leave the parallel region: each thread keeps the error of its first failing chord, and the error
  of the lowest failing chord of all is raised afterwards with its branch and chord.
- The number of threads is `n_threads` of `WellCellSource.trace()`; `darts.wells` passes 0, i.e. the OpenMP default
  (`OMP_NUM_THREADS`). `add_trajectory_wells()` traces all wells in one call per `node_depth`, which gives the loop
  more chords than one call per well.
- The index is built once, by the first trace of a reservoir, and reused by later traces until `release(reservoir)`.
  It takes about 18 B per column or cell, plus 49 B per column for S and C. `g.stats` reports `n_items`,
  `index_bytes`, and per call `n_gathered` (items from the tree) and `n_candidates` (cells whose box the chord meets).

![Dynamic OpenMP schedule of chords, per-thread buffers copied in chord order, and measured speedup](images/wells/well_trace_parallel.png)

**Figure 4.** (a) The `schedule(dynamic, 16)` of 228 chords of 3 wells on 4 threads, simulated from the number of exact
segment-triangle tests per chord counted by the tracer. (b) Rows in the per-thread buffers and their place in the
result. (c) Measured speedup of `trace()` for 24 wells (28 392 chords) on a 250 × 250 × 60 box grid with the index
already built, on a 16-thread WSL2 machine; the speedup depends on the hardware.
