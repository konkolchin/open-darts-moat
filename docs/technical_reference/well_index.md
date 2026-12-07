# Connection factors and thermal well indices

This page explains how `darts.wells` computes the connection factor and the thermal well index of each connection
between a well along an arbitrary trajectory and the cells of the mesh. The formulas are in
`darts/wells/well_index.py`, and `darts/wells/segments.py` applies them to the traced pieces of a well.

The page uses these terms:

- **Measured depth (MD)**: the length along the trajectory.
- **Trace and pieces**: the tracer cuts every straight chord of the trajectory into pieces, each in one cell or in
  none ([How the tracer intersects the mesh](well_trace.md)). Each piece has its cell, its MD range and its end
  points p0 and p1.
- **Segment**: a node of an EPM well (equivalent porous medium, `ms_well`) or a control volume (CV) of a DFM well
  (drift-flux model, a `Pipe` split into CVs).
- **Connection, or record**: the engine's perforation record that links one segment of the well to one cell. Its
  connection factor (CF) is the well index (WI) that the engine uses for the flow between the well and the cell, in
  m³·cP/(day·bar) for lengths in m and permeabilities in mD, the units of ECLIPSE METRIC CFs. Its thermal well index
  (WID, in m) scales the heat conduction between the well and the cell.
- **Completion**: an MD interval of one branch (`Completion`), open or shut, with its own diameter, skin, CF
  multiplier and thermal resistance. A piece is perforated if it lies in a completion.
- **Completion group**: the pieces of one completion of one branch in one record, and hence in one cell. One CF is
  computed per group.
- **Mesh families**: S `StructReservoir`, SR `StructRadialReservoir`, TR `TrajectoryRadialReservoir`, C
  `CPG_Reservoir` (corner-point grids), U `UnstructReservoir` and model-local TPFA reservoirs, M
  `UnstructReservoirMech` and model-local MPFA reservoirs.

## How the well index is computed

The CF of a record is computed from the pieces that the tracer returns in its cell, by the projection method of
ECLIPSE, OPM and ResInsight. The method applies Peaceman's well index (Peaceman 1983) separately along each of the
three local axes of the cell, to the length of the well along that axis, and then combines the three values. The steps
below describe the method, and figures 5 and 6 illustrate it. Both figures are made by the same script as figures 1–4
of the tracer page, with `darts.wells.well_index` and `build_well_geometry()`.

1. **Pieces.** Every row of the trace is a straight piece with its cell, MD range and end points p0 and p1. The pieces
   are cut at the ends of the completions, so each piece lies either entirely inside or entirely outside each
   completion.
2. **Completion groups.** The perforated pieces of each record are grouped by branch and completion, and one CF is
   computed per group. Two completions in one cell (for example with different skins) therefore get two CFs, and a
   multilateral well that passes a cell twice, on two branches, gets one CF per branch.
3. **Cell frame and sizes.** Each cell gets three orthogonal local axes e1, e2, e3 and the sizes D1, D2, D3 of the
   cell along them (figure 5a). On S and C grids, whose cells are hexahedra, the frame and sizes follow ECLIPSE and
   OPM:
   - The axes are ECLIPSE's symmetric frame of the face-centre vectors I and J. I points from the centre of the
     cell's −I face to the centre of its +I face (a face centre is the mean of the face's 4 corners), and J does the
     same for the J faces. e3 is normal to I and J. e1 and e2 are perpendicular to each other in the plane of I and
     J, close to I and J: e3 = I × J / |I × J|, then e1 = I + J × e3 and e2 = J − I × e3, each normalized.
   - The sizes are those of OPM's `getCellDims`, which equal the DX, DY and DZ of an ECLIPSE INIT file. DX and DY are
     the horizontal lengths of I and J. DZ is the z component of K, the vector from the centre of the −K face to the
     centre of the +K face.

   On U and M meshes, the axes are the principal axes of the cell's second moments: the eigenvectors of the tensor
   $\frac{1}{V}\int_V (x - x_c)(x - x_c)^T\, dV$, where V is the cell volume and $x_c$ its centroid. The size along
   an axis is sqrt(12λ), with λ the eigenvalue of that axis (not the thermal conductivity λ of the WID), because a box
   of side a has λ = a²/12. The axes are ordered and signed to lie closest to x, y and z.
4. **Lengths along the axes.** The vector ΔP = p1 − p0 of a piece is rotated into the cell frame by the matrix R whose
   rows are e1, e2 and e3. The components of the result are the lengths of the piece along the three axes,
   $L_d = |R\,\Delta P|_d$. If the permeability tensor has off-diagonal entries in the cell frame, the three lengths
   are scaled by one common factor (`projection_lengths()`). The factor makes the Kh of a straight piece (the
   permeability across the well times the well length) equal to its continuum value: the Kh of a straight well in a
   uniform medium with the same tensor, which does not depend on the orientation of the cell frame. A group sums the
   lengths of its pieces axis by axis.
5. **Peaceman's formula per axis.** For axis d, take the cross-section of the cell normal to d (figure 5b). It holds
   the other two axes, a and b, with the cell sizes $D_a$, $D_b$ and the permeabilities $k_a$, $k_b$ along them.
   Peaceman's anisotropic radius $r_{0,d} = 0.28\,\sqrt{q^2 D_a^2 + D_b^2/q^2}\,/\,(q + 1/q)$, with
   $q = (k_b/k_a)^{1/4}$, is the radius at which the pressure of steady radial flow to the well equals the cell
   pressure. The CF along axis d is then $\mathrm{CF}_d = 2\pi c_D \sqrt{k_a k_b}\, L_d / (\ln(r_{0,d}/r_w) + S)$.
   Here $r_w$ is the well radius (half the `diameter` of the completion, or of the well if the completion gives
   none), S is the skin of the completion, and $c_D$ = 0.008526714671916 is the Darcy constant of the CF units, the
   value that `StructDiscretizer` uses (`WIOptions(darcy=...)` changes it). A radius $r_{0,d}$ below $1.1\,r_w$ is
   raised to $1.1\,r_w$ (`projection_cf()`).

   For a tensor with off-diagonal entries, let $K_d$ be its 2×2 block across axis d. The CF is then
   $\mathrm{CF}_d = 2\pi c_D \sqrt{\det K_d}\, L_d / (\ln(r_{0,d}/r_w) + S)$, which is the formula above for a
   diagonal tensor ($\det K_d = k_a k_b$), and $r_{0,d}$ uses the diagonal entries $k_a$, $k_b$ of $K_d$. An axis
   without permeability across it ($\det K_d = 0$) has $\mathrm{CF}_d = 0$.
6. **Combining the axes.** The three axis values are combined in quadrature:
   $\mathrm{CF} = (\mathrm{CF}_1^2 + \mathrm{CF}_2^2 + \mathrm{CF}_3^2)^{1/2} = (\sum_d \mathrm{CF}_d^2)^{1/2}$.
   A vertical well in a box-shaped cell of a layered grid has length only along e3, so it uses only
   $\mathrm{CF}_3$, with kx·ky across the well. A horizontal well along x uses only $\mathrm{CF}_1$, with ky·kz. A
   deviated piece combines them (figure 5c).
7. **Records.** A record sums `multiplier`·CF over its groups in two ways:
   - `cf` is the sum over its open groups. The engine uses it as the WI.
   - `cf_open` is the sum over all its groups, open and shut.

   The multiplier of a completion applies once, to the CF of its group, however many pieces the group has. A shut
   completion keeps its cells as records, with WI 0 unless an open completion shares the record, so that
   `set_connection_factors()` can open them later with `cf_open` (figure 6c).

![Cell frame and projected piece lengths, Peaceman radius across one axis, and CF versus inclination in one cell](images/wells/well_index_projection.png)

**Figure 5.** (a) The hex_ecl frame and sizes (the S and C frame of step 3) of a cell dipping 15°, from
`WellCellSource.frames()`, and the lengths of a traced piece along e1 and e3. (b) The cross-section normal to axis 1:
the sizes D2 and D3 and the permeabilities k2 and k3 give r0. The ellipse is the isobar of radius r0 in the
anisotropic medium. (c) The CF of a straight piece through the centre of one 25 × 25 × 5 m cell (kh = 100 mD,
kv = 10 mD) as a function of its inclination, from the tracer and `projection_cf()`. Up to 78.7°, the piece leaves
the cell through its top and bottom faces, so L3 = 5 m and CF3 stays constant while L1 grows. At larger inclinations,
the piece leaves through the side faces, and L3 shrinks. The total CF peaks for the corner-to-corner piece, which has
its largest lengths along both axes at once.

![Pipeline from traced pieces to connection factors, and the CFs of a deviated well in a layered grid](images/wells/well_index_example.png)

**Figure 6.** (a) The steps from traced pieces to records. (b) A deviated well in a 40 × 3 × 20 `StructReservoir`
with layered permeability (kz = 0.1 kx), its three completions and its connection cells. (c) The CF of each
connection, from `build_well_geometry()`, drawn over the MD range of its pieces. Along the build section, the well
crosses one 5 m layer after another, so each cell holds only a short piece of it and the CFs are small. In the
horizontal section, a cell holds 25 m of the well, and its CF is proportional to the permeability of its layer.
Completion 2 has a skin of 3, which lowers its CFs. The shut completion 3 has WI 0 and keeps its CF in `cf_open`
(hatched).

## Options of the projection CF

`WIOptions` holds the options of the well index. Pass it as `wi=WIOptions(...)` to `build_well_geometry()`,
`add_trajectory_well()` or `add_trajectory_wells()`.

### Permeability axes

`WIOptions(perm_axes=...)` selects the permeability tensor in the cell frame.

- `'model'`, the default, takes the tensor that the discretizer simulates.
  - On S grids, this is diag(kx, ky, kz).
  - On C grids, it is the factor of the corner-point TPFA (two-point flux approximation) per cell direction: for each
    of the directions I, J and K, the factor by which the permeability scales the TPFA half-transmissibilities of the
    cell's two faces in that direction, relative to a unit permeability. The factor is exact where the faces are
    planar and unfaulted, and on S grids it equals kx, ky and kz.
  - On U and M meshes, it is the full tensor, rotated into the cell frame.
- `'cell'` puts PERMX, PERMY and PERMZ along the cell axes e1, e2 and e3, as ECLIPSE does. The two options differ on
  rotated grids. On U and M meshes, the cell axes are the moment axes closest to x, y and z. Where an axis is more
  than 25° off, this assignment is arbitrary, and `darts.wells` warns.

### Net-to-gross

`WIOptions(ntg=...)` gives the net-to-gross ratio (NTG) of each source cell. The array is indexed like the `cell` of
the trace: by i + nx·(j + ny·k) on S and C grids, by the matrix cell ordinal on U meshes, and by the element id on M
meshes. The default, `None`, means NTG = 1, since open-DARTS reads no NTG.

NTG multiplies the Kh of the third axis, $\sqrt{\det K_3}\, L_3$. With `ntg_in_r0=True`, the default, it also
multiplies the cell size DZ in the Peaceman radii, as OPM does. With `ntg_in_r0=False` it does not, as in
ResInsight. The radial CFs of SR and TR grids take no NTG.

### Limits and errors

- A Peaceman radius below $1.1\,r_w$ is raised to $1.1\,r_w$. `WellGeometry.summary()` reports the number of raised
  radii as clamped radii.
- If $\ln(r_0/r_w) + S \le 0$ on an axis that has permeability and length, the CF computation raises a `ValueError`
  that names the well and the cell.
- A perforated cell without permeability across the well keeps its record, with WI 0, and `darts.wells` warns.

## Thermal well index

With `thermal=True`, every record also gets a thermal well index (WID) for the heat conduction between its cell and
the well. Cells that the well crosses outside every completion then get records too, of kind HEAT, with WI 0 and
only a WID. The WID of a group is computed over all the group's pieces in the cell, perforated or not, and the pieces
outside every completion form one more group per branch. For each cell axis d (`thermal_wid()`):

$$\mathrm{WID}_d = 2\pi L_d / (\ln(r_{0,d}/r_{wb}) + 2\pi (1 - \phi) \lambda R')$$

- $L_d$ is the length of the group's pieces along axis d, as in step 4, without the scaling for off-diagonal
  permeability.
- $r_{0,d} = 0.14 \sqrt{D_a^2 + D_b^2}$ is Peaceman's radius for an isotropic medium, since heat conduction has a
  scalar conductivity. Like the radius of the CF, it is raised to $1.1\,r_{wb}$ where it is smaller.
- $r_{wb}$ is the borehole radius, half the `diameter` of the completion or of the well. It is the same value as
  $r_w$.
- φ is the porosity of the cell and λ its rock conductivity in kJ/(m·day·K), so $(1 - \phi)\lambda$ is the
  conductivity of the rock fraction.
- R' [m·day·K/kJ] is the series resistance of casing and cement per unit length: the `thermal_resistance` of the
  completion, or of the well if the completion gives none. `radial_resistance()` computes it from the radii and the
  conductivities of the layers.

The denominator adds two resistances per unit length in series: that of the formation between the borehole and
$r_{0,d}$, and that of casing and cement. The axis values are combined in quadrature, as for the CF. The WID uses no
skin and no NTG.

The engine receives tranD = 2·WID for the record. It conducts heat with tranD times the mean of (1 − φ)λ over the two
blocks of the connection. A well block has no rock (φ = 1, λ = 0), so the record conducts WID·(1 − φ)λ of the cell.

## Radial grids (SR and TR)

On radial grids, the well runs along the axis of the grid, in the innermost ring of cells (ring 0), and has no
laterals. One ring-0 cell per layer (SR) or per segment of the grid (TR) holds the well. The records use the exact
formulas of steady radial flow between the well and the centre of ring 0 instead of Peaceman's radius (`radial_cf()`,
`radial_wid()`):

$$\mathrm{CF} = 2\pi c_D k_r L / (\ln(r_c/r_w) + S)$$

$$\mathrm{WID} = 2\pi L / (\ln(r_c/r_{wb}) + 2\pi (1 - \phi) \lambda R')$$

- $k_r$ is the radial permeability of the cell. The CF takes no NTG.
- L is the MD length of the group's pieces in the ring-0 cell: the perforated pieces for the CF, all pieces for the
  WID.
- $r_c$ is the radius of the centre of ring 0. The well radius must stay below it ($r_w < r_c$), otherwise the builder
  raises an error.

If the rings of the grid resolve the casing, pass `diameter=2·R0` and `thermal_resistance=0`, where R0 is the inner
radius of the grid. The well radius is then the inner radius of the grid, and the resistance of the casing, which the
rings already hold, is not added a second time.

## Fractures (U and M)

On U and M meshes, the tracer also returns the pieces of the trajectory inside fracture prisms, which are the
fracture polygons thickened to their aperture. The open pieces inside a fracture get records of kind FRACTURE. These
records have no WID.

- By default, the CF of a fracture record is the projection CF of the fracture: the steps above, with the fracture
  element in place of a cell. Its axes are two directions in the fracture plane (the larger extent first) and the
  normal. Its sizes are the in-plane sizes sqrt(12λ) from the polygon's area moments and the aperture along the
  normal. Its permeability is the parallel-plate value 1e15·a²/12 mD for the aperture a in m, or on M meshes the
  element's tensor where the discretizer holds one.
- With `WIOptions(fracture_cf=...)`, every contact of the well with a fracture gets this constant CF instead. A
  contact is one fracture record or, for a DFM well with records per CV (`link_rule='per_segment'`), one visit of the
  well to the fracture. The value is shared among the contact's records and completion groups in proportion to their
  length, and each share is multiplied by its group's multiplier.

## Cost and checks

The CFs are computed with NumPy, vectorized over all completion groups of a well, without threads. Their cost is
small next to the trace, which is the parallel part.

A well geometry `g`, as `build_well_geometry()` or `add_trajectory_well()` returns it, has the table
`g.connections`, with one row per record. Besides `cf`, `cf_open`, `wid` and `kind`, it holds the following
diagnostics of the CF. They are per record, so recomputing a CF also needs the pieces and completion of each group.

| Column | Content |
| --- | --- |
| `L` | Lengths of the record's open pieces along the cell axes [m], from step 4 before the scaling for off-diagonal permeability |
| `kh` | Kh of the record [mD·m]: per group, the quadrature sum of the axis values $\sqrt{\det K_d}\, L_d$ (with NTG on the third axis), summed over the record's groups |
| `r0` | Peaceman radius per axis [m], the largest over the record's groups |
| `n_clamped` | Number of radii raised to $1.1\,r_w$ |
| `rw`, `skin` | Well radius [m] and skin, length-weighted over the record's perforated pieces, else over all its pieces |
| `R`, `D`, `k` | Cell frame (rows e1, e2, e3), cell sizes [m] and permeability tensor in the cell frame [mD] |

`g.stats['n_clamped']` counts the radii raised to $1.1\,r_w$, and `g.stats['n_zero_cf']` counts the perforated cells
without permeability across the well.
