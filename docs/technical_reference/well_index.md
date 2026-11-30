# Connection factors and thermal well indices

- Per completion group (the pieces of one completion of one branch in one cell) and cell axis d,
  $\mathrm{CF}_d = 2\pi c_D \sqrt{\det K_d}\, L_d / (\ln(r_{0,d}/r_w) + S)$ with $K_d$ the 2×2
  permeability block across d ($\det K_d = k_a k_b$ for a diagonal tensor), $L_d$ the summed length of the
  pieces along d (scaled where k has off-diagonal entries, so that a straight piece gets the continuum Kh) and
  $r_{0,d}$ Peaceman's anisotropic radius (0.28); $\mathrm{CF} = (\sum_d \mathrm{CF}_d^2)^{1/2}$. A record
  sums `multiplier`·CF over its open groups (`cf`; each multiplier applies once) and over all groups (`cf_open`).
  $c_D$ = 0.008526714671916, as in `StructDiscretizer` (`WIOptions(darcy=...)`).
- Frames and sizes: ECLIPSE's symmetric frame and OPM's `getCellDims` (ECLIPSE INIT DX, DY, DZ) on S and C, the
  principal axes of the second moments with sizes sqrt(12λ) on U and M. `WIOptions(perm_axes='model')` (default)
  takes the tensor the discretizer simulates (S: diag(kx, ky, kz), C: the CPG TPFA's factor per cell direction, U and
  M: the full tensor); `'cell'` puts PERMX, PERMY, PERMZ along the cell axes (ECLIPSE; differs on rotated grids).
- `WIOptions(ntg=...)`, per source cell (S, C: i + nx·(j + ny·k); U: matrix cell ordinal; M: element id), scales Kh
  along the third axis and, with `ntg_in_r0=True` (OPM), DZ in r0; `ntg_in_r0=False` follows ResInsight. r0 below
  1.1·r_w is raised to it (`summary()`: clamped radii); ln(r0/r_w) + S ≤ 0 raises; a perforated cell without
  permeability across the well keeps a record with WI 0.
- Thermal WID (`thermal=True`), per group over all its in-cell pieces, perforated or not:
  $\mathrm{WID}_d = 2\pi L_d / (\ln(r_{0,d}/r_{wb}) + 2\pi (1 - \phi) \lambda R')$ with
  $r_{0,d} = 0.14 \sqrt{D_a^2 + D_b^2}$, in quadrature, without skin and NTG; R' [m·day·K/kJ] is the series
  resistance of casing and cement per unit length (`radial_resistance()`), λ in kJ/(m·day·K). The record's
  tranD = 2·WID makes the engine conduct WID·(1 − φ)λ of the cell.
- SR, TR: ring-0 records with $\mathrm{CF} = 2\pi c_D k_r L / (\ln(r_c/r_w) + S)$ (no NTG) and
  $\mathrm{WID} = 2\pi L / (\ln(r_c/r_{wb}) + 2\pi (1 - \phi) \lambda R')$, L the MD in the segment and r_c the
  radius of the ring-0 centre, which r_w must stay below: with rings that resolve the casing, pass `diameter=2·R0` and
  `thermal_resistance=0`.
- Fractures (U, M): FRACTURE records for the open pieces inside the fracture prisms (polygons thickened to their
  aperture), with the projection CF of the fracture or a constant per contact, `WIOptions(fracture_cf=...)`; no WID.
- How these formulas are applied to the traced pieces, with figures: the section below.

## How the well index is computed

The connection factor (CF, the WI of a perforation record) of a cell is computed from the pieces the tracer returns
in that cell ([How the tracer intersects the mesh](well_trace.md)), by the projection method of ECLIPSE, OPM and ResInsight. The formulas and
options are listed in the section above; this section shows how they are applied. Figures 5 and 6 are made
by the same script as figures 1–4 of the tracer page, with `darts.wells.well_index` and `build_well_geometry()`.

1. Pieces: every row of the trace is a straight piece with its cell, MD range and end points p0, p1. Pieces are cut
   at the completion ends, so a piece is either inside or outside each completion.
2. Completion groups: the perforated pieces of one cell are grouped by branch and completion. A group is the unit of
   one CF, so two completions in a cell (e.g. different skins) get two CFs, and a multilateral that passes a cell
   twice adds one CF per branch.
3. Cell frame and sizes: each cell has local axes e1, e2, e3 and sizes D1, D2, D3. On S and C they are ECLIPSE's
   symmetric frame of the face-centre vectors I and J, and OPM's `getCellDims` sizes DX, DY, DZ; on U and M, the
   principal axes of the cell's second moments, with sizes sqrt(12λ) (figure 5a).
4. Lengths along the axes: a piece ΔP = p1 − p0 is rotated into the cell frame, and its components |R ΔP|_d are the
   lengths L_d along the axes. Where the permeability tensor has off-diagonal entries, the lengths are scaled so that
   a straight piece gets the continuum Kh (`projection_lengths()`). A group sums the lengths of its pieces.
5. Peaceman per axis: for axis d, the section across it holds the two other sizes and permeabilities (figure 5b).
   Peaceman's anisotropic radius r0_d = 0.28·sqrt(q²·D_a² + D_b²/q²)/(q + 1/q), with q = (k_b/k_a)^(1/4), is the
   radius at which the pressure of steady radial flow to the well equals the cell pressure, and
   $\mathrm{CF}_d = 2\pi c_D \sqrt{k_a k_b}\, L_d / (\ln(r_{0,d}/r_w) + S)$. r0 below 1.1·r_w is raised to it.
6. Quadrature: $\mathrm{CF} = (\mathrm{CF}_1^2 + \mathrm{CF}_2^2 + \mathrm{CF}_3^2)^{1/2}$. A vertical well in a
   layer-cake cell uses only CF_3 (kx·ky across it), a horizontal well along x only CF_1 (ky·kz); a deviated piece
   combines them (figure 5c).
7. Records: a record, one cell of one well segment, sums `multiplier`·CF over its open groups into `cf`, which the engine uses as WI, and over
   all its groups into `cf_open`. A shut completion keeps its cells as records with WI 0, so that
   `set_connection_factors()` can open them later with `cf_open` (figure 6c).

![Cell frame and projected piece lengths, Peaceman radius across one axis, and CF versus inclination in one cell](images/wells/well_index_projection.png)

**Figure 5.** (a) The hex_ecl frame and sizes of a cell dipping 15°, from `WellCellSource.frames()`, and the lengths of a
traced piece along e1 and e3. (b) The section across axis 1: sizes D2, D3 and permeabilities k2, k3 give r0; the
ellipse is the isobar of radius r0 in the anisotropic medium. (c) CF of the piece through the centre of one
25 × 25 × 5 m cell (kh = 100 mD, kv = 10 mD), from the tracer and `projection_cf()`. Up to 78.7° the piece leaves
through the top and bottom, so L3 = 5 m and CF3 stays constant while L1 grows; beyond, it leaves through the sides
and L3 shrinks. The total peaks at the corner-to-corner piece, which has length on both axes.

![Pipeline from traced pieces to connection factors, and the CFs of a deviated well in a layered grid](images/wells/well_index_example.png)

**Figure 6.** (a) The steps from traced pieces to records. (b) A deviated well in a 40 × 3 × 20 `StructReservoir` with
layered permeability (kz = 0.1 kx), its three completions and its connection cells. (c) The CF of each connection,
from `build_well_geometry()`, over the MD range of its pieces. Along the build section the pieces are short and
mostly vertical in 5 m layers, so the CFs are small; in the horizontal section a cell holds 25 m of well, with a CF
proportional to the layer's permeability; completion 2 is lowered by its skin of 3; the shut completion 3 has WI 0
and keeps its CF in `cf_open` (hatched).

- Parallelism: the CFs are computed with NumPy, vectorized over all completion groups of a well, and are not
  threaded. Their cost is small next to the trace, which is the parallel part.
- QA: `g.connections` holds per record `L` (the lengths along the cell axes of its open pieces), `kh`, `r0` (the
  largest over its groups), `n_clamped` (radii raised to 1.1·r_w), `rw`, `skin`, `R`, `D` and `k`, so that a CF can
  be recomputed by hand. `g.stats['n_clamped']` and `n_zero_cf` count clamped radii and perforated cells without
  permeability across the well.
