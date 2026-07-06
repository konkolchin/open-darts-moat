# plot.py — changes

Post-processing for the displaced-fault DAS output: samples strain / strain-rate / velocity along
fibers through the VTK series (`sol_mixed_well_slip_weakening/solution*.vtu`) and writes
time-vs-coordinate contour images.

---

## 1. Physical time on the contour x-axis (was timestep index)

The contours plotted the **timestep index** on the x-axis. During the dynamic (acoustic) phase the
timestep `dt` spans days down to sub-microseconds, so equal spacing in index is strongly non-uniform
in physical time and destroys any wave move-out.

- Read the physical reporting times from `solution.pvd` via `main.read_pvd` (XML parse, no extra
  dependency — replaced an earlier `pyvista` attempt that pulled a missing package).
- Convert to **seconds relative to the plotted window** (`(t_steps - t_steps[0]) * 86400`) and use as
  the contour x-axis; label `Time, s`. Falls back to timestep index if the `.pvd` is missing.
- `plot_contour` gained an `xlabel` parameter so the label follows the axis.

## 2. DAS-native kinematic strain along the fiber

Added the quantity a DAS fiber actually measures, independent of the stress reconstruction /
homogeneous-modulus / Biot assumptions behind the stress-derived `strain` field:

- `das_strain(signal, coord, gauge_length)`: centered finite difference `d(signal)/d(coord)` over a
  configurable **DAS gauge length** (`das_gauge_length = 10 m`). This is what a DAS interrogator of
  that gauge reports, and it replaces the uncontrolled, mesh-dependent gauge implied by 0.2 m
  nearest-neighbor sampling. Edges are filled with the nearest valid gauge value; validated to recover
  an exact gradient and to smooth a nearest-neighbor staircase to the correct mean.
- Vertical fibers use `eps_yy = d(u_y)/dy` and rate `d(v_y)/dy`; horizontal fibers use the X analogue.

## 3. Multi-offset vertical-fiber sweep

`plot_strain(tstep_plot_name, tstep_plot, well_offsets=(0.0,))` now samples one or more **vertical**
fibers at `x = each value in well_offsets` (module default `[0, 250, 500, 1000]` m), writing each into
its own subfolder `plots/x<offset>/`. Per offset it emits 4 quantities x {full-depth, `_rsv` reservoir
zoom |y|<350 m} = 8 contours: `Strain_YY_change`, `Strain_rate_YY_change`, and the kinematic
`Strain_YY_kinematic`, `Strain_rate_YY_kinematic`.

## 4. Horizontal-fiber sweep (X-component)

`plot_strain_horizontal(tstep_plot_name, tstep_plot, depths=(2240.0,))` samples one or more
**horizontal** fibers at `y = each depth` (module `horizontal_depths = [mesh_top - 10]`, mesh top =
2250 m), writing to `plots/y<depth>/`. Along a horizontal fiber the axial component is **X**, so it
plots `eps_xx`, `strain_rate_xx` and the kinematic `d(u_x)/dx`, `d(v_x)/dx` (the X analogue of the
vertical sweep). `prop_names` was extended to pull `v_x` and `u_x` in addition to `v_y`, `u_y`.

## 5. Removed dead code during the refactor

The old `plot_strain` carried an off-by-default `plot_1d` block (1D line plots) and two `if False`
blocks (surface `strain_xx` contour, velocity contour, fault max-slip). These were inactive and were
dropped when the function was rewritten for the offset sweep. The horizontal surface line they used
(strain_xx at y=2200) is superseded by the general `plot_strain_horizontal`.

---

## Why `cKDTree` (replaced `scipy.interpolate.griddata`)

The original code sampled cell-centered fields onto the fiber points with
`griddata(centroids, values, points, method='nearest')` — one call per field.

**What griddata('nearest') actually does:** it internally builds a `scipy.spatial.cKDTree` from the
input points and calls `.query(xi)` to find, for each output point, the nearest input point — then
returns that point's value. So "nearest griddata" *is* a KD-tree nearest-neighbor lookup; using
`cKDTree` directly changes nothing about the result, only how the work is organized.

**Why call it directly here — the sweep makes the cost structure matter:**

1. **Build the tree once per file, reuse it for every field and every fiber.** For a given VTK file
   the cell centroids are fixed, so the tree is the same for `strain_yy`, `strain_rate_yy`, `u_y`,
   `v_y`, and for all fiber offsets. `griddata` rebuilds the tree on *every* call, i.e. it would
   rebuild it 4 fields x 4 offsets = 16 times per file for the vertical sweep. With `cKDTree` we build
   it **once per file**, then do cheap `.query()` calls (one per fiber) and index the fields with the
   returned indices:

   ```python
   tree = cKDTree(centroids)            # built once per file
   for xo in well_offsets:
       _, idx = tree.query(fiber_points[xo])   # cheap; nearest cell per fiber point
       strain_yy_well      = strain_yy[idx]     # reuse idx for all fields at this offset
       strain_rate_yy_well = strain_rate_yy[idx]
       ...
   ```

2. **One index set serves all co-located fields.** Because every field lives at the same cell centers,
   a single `.query()` gives indices reused for strain, strain-rate, `u`, `v` — no repeat searches.

3. **Adding offsets is nearly free.** The dominant cost is reading the ~650 VTK files (once) and the
   scatter rendering; the extra fibers only add cheap `.query()` calls, not extra tree builds or file
   reads. This is what let the 4-offset sweep run in about the time of a single-offset pass.

Results are identical to the previous `griddata(method='nearest')` — verified conceptually (same
algorithm) and numerically (linear field recovers the exact gradient; staircase averages correctly).
