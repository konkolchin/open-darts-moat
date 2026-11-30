# Wells along arbitrary trajectories

The package `darts.wells` builds EPM (equivalent porous medium, `ms_well`) and DFM (drift-flux model, `Pipe`) wells
along any path: deviated, horizontal and undulating wells, multilaterals and fishbones. A C++ tracer finds the exact
pieces of the path in every cell, and the connection factors (CF, the WI of a record) follow the projection method of
ECLIPSE, OPM and ResInsight ([Connection factors](well_index.md)). Mesh families: S `StructReservoir`, SR `StructRadialReservoir`, TR
`TrajectoryRadialReservoir`, C `CPG_Reservoir`, U `UnstructReservoir` and model-local TPFA reservoirs, M
`UnstructReservoirMech` and model-local MPFA reservoirs (support table below). The classes and functions are listed in
the [API reference](../api.rst).

## Building wells

Call the builder in the model's `set_wells()`, which `DartsModel.init()` runs after `init_reservoir()`, in place of
`add_well()` and `add_perforation()`. An EPM producer with fishbones:

```python
from darts.wells import Completion, Trajectory, add_trajectory_well

def set_wells(self):
    traj = Trajectory.from_survey(md, inc, azi, start=(x0, y0, tvd0))  # or Trajectory.from_xyz(points)
    needles = traj.add_fishbones([2500.0, 2520.0], n_laterals=4, length=12.0, exit_angle=90.0, build_angle=0.0)
    completions = [Completion(2400.0, 2600.0, skin=1.0)]  # the main bore, branch 0
    completions += [Completion(*traj.branches[b].md[[0, -1]], branch=b) for b in needles]  # each needle
    add_trajectory_well(self.reservoir, "P1", traj, completions)
```

- `Trajectory` is a tree of polylines, branch 0 the main bore, from `from_xyz()`, `from_survey()` (minimum curvature)
  or `from_file()` (e.g. a Petrel export); `add_branch()` and `add_fishbones()` add laterals and return their indices.
  A `Completion` is an MD interval of one branch (open or shut, diameter, skin, multiplier, thermal resistance): a
  lateral is perforated only by completions on its branch. `completions=None` is open hole on every branch, `[]` none.
- A well known only by its completed cells, such as the COMPDAT records of a deck without a survey: `stations =
  path_through_cells(mesh_view(reservoir), cells, points)` gives a smooth path through the cells in their order (source
  ids, as the trace's `cell`, and points inside them, e.g. their centroids) for `Trajectory.from_xyz()`. A polyline
  through the cells' centres turns by about 90° at every cell where the cells step along different grid axes; the path
  moves a waypoint inside each cell to remove these turns, and every cell keeps a piece of it (S, C, U and M meshes).
- In a `DFMPipeModel`, `g = add_trajectory_well(..., model="dfm")` returns the geometry whose `g.pipe_geometry` goes
  to `LinearAmbientTemperature` and `Pipe(..., drift_flux_model="tang_2019")` of `darts.pipes`, as in `set_wells()`
  of `models/dfm_well/1ph_1comp_u_shaped_well/model.py`.
- `build_well_geometry()` and `add_trajectory_well(**options)` take the keywords of
  `darts.wells.segments.well_segments()` and the DFM pipe's `roughness` (its inner diameter is `tubing_id`).
- `add_trajectory_wells(reservoir, {name: {'trajectory': t, ...}}, **common)` traces all wells in one call per
  `node_depth`, writes them only if all of them build and frees the tracer index; `add_trajectory_well()` keeps it
  cached on the reservoir until `release(reservoir)`.
- `g = build_well_geometry(...)`, then `write_well(reservoir, g)`, lets a model edit `g.connections['cf']` (e.g. a
  deck's CFs) or `g.pipe_geometry.segment_volumes` first. `g.connections` has a row per engine record, of `kind` FLOW,
  SHUT, HEAT or FRACTURE (constants of `darts.wells.segments`). CFs are in m³·cP/(day·bar), the units of ECLIPSE
  METRIC CFs, and WIDs in m. `reservoir.trajectory_wells[name]` holds the geometry of each written well.

## Frames and depths

- Trajectories are in the grid frame: x, y and the TVD z in metres, z positive down in the frame of `mesh.depth`.
  `Trajectory.transformed()` maps a map-frame path into it by an ECLIPSE `MAPAXES` record or by an offset and a
  rotation; corner-point grids are used as their COORD gives them. MD inside a chord is the chord fraction of the
  station MDs (OPM, ResInsight); a chord longer than its MD increment warns, and raises for a DFM well.
- `StructReservoir`: x and y start at 0, z at `start_z`. The trajectory is shifted by c, the median offset of
  `mesh.depth` from the geometric cell centres, and EPM nodes add the residual r = depth − centre − c of their cell,
  so that a node-cell head is their geometric offset (`summary()` reports the largest r). A well raises in a cell with
  |r| > dz/2, naming c, r and the layer (with `node_depth='cell'` it warns, and its nodes take the cells' depths), and
  any well raises where `mesh.depth` decreases with k. Recipes:
  - one depth over all layers (e.g. `CoaxWell`): `node_depth='cell'` with the trajectory in the `start_z` frame; the
    view warns and the nodes take the cells' depths;
  - layers displaced per column by more than dz/2 (e.g. SPE11c on a box grid): `node_depth='cell'` with the
    trajectory in the box frame of `start_z` and dz, its z plus c (`g.stats['depth_shift']`); the nodes take the
    cells' depths. A view of your own, `mesh_view(reservoir, view=...)`, can trace the displaced cells instead.
- `node_depth='path'` (default on TPFA meshes) puts EPM nodes on the path, `'cell'` (default on M meshes) at their
  cells' depths; DFM nodes always lie on the path. U meshes: z is the TVD if all node z ≥ 0, −TVD if all z ≤ 0. M
  meshes: the gravity vector gives the direction of z; with gravity off, call `mesh_view(reservoir, z_down=...)`
  before building.

## EPM wells

- `segmentation='cells'` (default): a node per visit of a branch to a cell with a record, at the visit's mid-MD (per
  fracture visit for FRACTURE records), so a re-entered cell has a record per visit. `'single'`: one body block with a
  record per cell. `SegmentRules(link_rule='one_per_cell')` keeps one record per cell, at its longest perforated visit
  (ECLIPSE); `summary()` reports the largest TVD offset so merged (`merged_dz`).
- Laterals form a tree: the first node of a lateral links to its parent's node with the largest MD up to the kick-off
  (`ms_well.segment_outlets`). The root, the BHP reference whose depth the wellhead takes, is the node at `datum_md`
  (main bore, active cell), else, in this order, that of the first visit under an open or shut completion (main bore
  first), of the first open fracture or of the first visit with a record (a well with HEAT records only). On M meshes
  it is the first main-bore node.
- Only visits with records have nodes; a chain link (T = 1e5, no friction) carries the hydrostatic head across a
  stretch without them. Node volumes are π/4·`tubing_id`²·max(L, 0.5 m), L the node's in-grid length. Blocks start
  at the BHP target (rate control: their cells' pressures), not hydrostatic: expect a short start-up transient.

## DFM wells

- The main bore is one `Pipe` from its first station (segment 0, the wellhead) to TD: a control volume (CV) per visit
  of an active cell and per stretch between them, tubing CVs outside the grid doubling from the adjacent CV up to
  `SegmentRules.max_length` (50 m), longer CVs split, CVs shorter than `min_length` merged, never across
  `required_md`, and a lone CV halved; a record per (CV, cell). Well controls act on segment 0 at its node,
  `g.pipe_geometry.TVD_segments[0]`, the middle of the first CV, which the tubing grading makes up to `max_length`
  long; `SegmentRules(required_md=[md0 + 1])`, md0 the MD of the first station, makes it at most 1 m long (it ends at
  the grid entry if that is closer) for a control at that station. Segment 0 has no record: a perforation there raises (extend the path above the grid or set
  `top_length`, whose carve is connected to neither cells nor fractures), a heat link is dropped with a warning.
- Laterals up to `max_lumped_length` (15 m), e.g. fishbone needles, are lumped onto the CV of their kick-off.
- `TrajectoryPipeGeometry` holds absolute node and face TVDs and the face points (`xyz_nodes`); inclinations follow
  from the node TVDs, beyond 90° on rising legs, which need a closure for all inclinations such as
  `drift_flux_model='tang_2019'` (the default `'shi_t2well'` raises). The TVD intervals of the initial conditions are
  absolute. `LinearDFMWellIPR` raises for a perforated node more than 1 mm off its cell's depth.

## Thermal wells and closed loops

- `thermal=True` gives every in-grid piece a heat link: cells without a completion get HEAT records (WI 0), so cased
  sections conduct with the cell's current (1 − φ)λ, and `add_numerical_well_lateral_heat_transfer()` raises for the
  pipe (heat counted twice). A closed loop is a heat-only DFM well, as in `models/dfm_well/1ph_1comp_u_shaped_well`:

  ```python
  g = build_well_geometry(res, "U1", traj, completions=[], model="dfm", thermal=True,
                          diameter=casing_id, tubing_id=casing_id, thermal_resistance=0.0)
  g.pipe_geometry.segment_volumes[-1] = 1e20  # the receiving outlet; read T_out in the segment before it
  write_well(res, g)
  ```

- Outside the grid, a DFM well takes `earth=EarthProfile(tvd_top, conductivity, density, heat_capacity, temperature)`
  (SI units; `temperature` the function that initializes the reservoir), whose layer tops become CV faces.
  `props, linked = earth_thermal_props(g, earth)` gives `SemiAnalyticalWellLateralHeatTransfer` the earth properties
  and free length `L` per segment, and `linked` as `perforated_segments`: each piece of path then exchanges heat with
  one model only.
- EPM wells have no nodes outside the grid, and HEAT nodes above an EPM well's root are stagnant. For the heat loss of
  a cased section, put a SHUT completion over it or `datum_md` at its top (the root and the BHP reference move
  there), or use a DFM well.

## Completion status in time and well rates

- `set_connection_factors(model, name, cf=None, scale=None)`, after `init()` and between time steps, sets the WIs of
  a well's records to `cf` (one per record of `well.perforations`, the rows of `connections`; default: the current)
  times `scale`: `scale=0` shuts, `cf=g.connections['cf_open']` reopens, also SHUT completions. It writes both
  directions in `mesh.tran` (and the GPU copy), `well.perforations` and `connections['cf']`; TPFA engines only. Wells
  of `add_well()` and `add_perforation()` take it too.
- The engine's `time_data` component rates per perforation are `operators·(p_well − p_cell)·WI` without the node-cell
  head, so they are not the fluxes of nodes off their cells' depths. `Output.store_well_time_data()` includes gravity
  (fluxes for physics without capillary pressure and with one operator region), but recomputes all stored steps with
  the WIs current at the call: steps before `set_connection_factors()` take the new WIs.

## Output and diagnostics

- `g.summary()` reports the path in active and inactive cells, gaps and outside the grid, overlaps, records per
  kind, clamped radii, the S depth residual and `merged_dz`; it warns from 1 mm of gaps or overlaps (fault slivers).
- `g.write_vtp(path, values=None)` writes the well to one VTP file, a polyline per branch through its piece ends,
  nodes and DFM CV faces, at z = `g.vtk_z`·TVD, the frame of the grid's VTK output: −TVD on S, C, SR and TR (+TVD on
  S grids given `coord` and `zcorn`), the mesh's z on U and M. Its point data are `md`, `branch` and `segment`, the
  row of `g.segments` whose node visit (EPM, not a FRACTURE node) or CV (DFM) holds the point, the deeper one at a
  shared end: −1 where none does (EPM path outside the node visits, lumped DFM needles), 0 everywhere in an EPM well
  of one block (`'single'`, or one node). `values={name: one value per row}` adds point data, NaN where `segment`
  is −1; row k is the engine block `well_body_idx + k` of an EPM well and `well_head_idx + k` of a DFM well. A
  ParaView time series: after the k-th `m.run()`, with `t[k] = m.physics.engine.t`,
  `X = np.reshape(m.physics.engine.X, (-1, m.physics.n_vars))` and `rows` the well's blocks,

  ```python
  g.write_vtp(f"{g.name}_ts{k}.vtp", {"pressure": X[rows, 0]})
  write_pvd(f"{g.name}.pvd", [(t[j], f"{g.name}_ts{j}.vtp") for j in range(k + 1)])  # darts.tools.vtk_io
  ```

- `Output.well_output_to_vtp()` writes each DFM pipe with the values of its own blocks per CV, at z = `vtk_z`·TVD of
  its geometry in `reservoir.trajectory_wells` (else −TVD).
- Tracer geometry: a hexahedral or corner-point cell is the closed surface of its faces, each quadrilateral the fan of
  4 triangles around the mean of its corners (OPM, ResInsight, opmcpg); neighbours build identical triangles. Every
  ownership decision uses exact predicates: a piece on cell surfaces (BOUNDARY) belongs to the cell holding its
  symbolically perturbed midpoint, an overlap to the first active cell. Pieces do not depend on the thread count.
- How the tracer finds the cells of a path, and how it runs in parallel:
  [How the tracer intersects the mesh](well_trace.md).
- A piece on the closure of cells that no perturbation resolves, possible only on an outer edge sharper than 90° hit
  exactly, is DEGENERATE: `build_well_geometry()` raises, naming branch, MD range, point and cells; move the path off
  that edge. Outer faces and edges of 90° or more, e.g. the sides and corner edges of a box grid, resolve as BOUNDARY.
  `mesh_view(reservoir).trace(traj)` returns the pieces for inspection, with their flags (GAP, OUTSIDE, OVERLAP,
  BOUNDARY, DEGENERATE, INACTIVE: constants of the module `darts.wells.mesh_view`).

## Support per mesh family

| Mesh family | Trace | EPM | EPM trees | DFM, needles ≤ 15 m | Heat records | Fractures | EPM nodes |
|---|---|---|---|---|---|---|---|
| S `StructReservoir` | exact | yes | yes | yes | yes | — | path, per-cell residual |
| SR `StructRadialReservoir` | vertical axis | yes | — | main bore | radial | — | path |
| TR `TrajectoryRadialReservoir` | its axis | yes | — | main bore | radial | — | path (TR depth) |
| C `CPG_Reservoir` | exact | yes | yes | yes | yes | — | path |
| U `UnstructReservoir`, model-local TPFA | exact | yes | yes | yes | yes | yes | path |
| M `UnstructReservoirMech` (`mech_discretizer`), model-local MPFA | exact | yes | no (E3) | no (E2) | no (E4) | yes | cell (E5) |
| M with `pm_discretizer` | no (E6) | | | | | | |

E1: DFM laterals over `max_lumped_length` (the `Pipe` momentum is a chain). E2: DFM wells on M. E3: EPM laterals
with nodes and `datum_md` on M (`segmentation='single'` lumps laterals). E4: heat records on M. E5: the MPFA and
elastic engines have no perforation gravity, so M nodes sit at their cells' depths. E6: `pm_discretizer`. Each of
E1-E4 and E6 raises with its reason. EPM wells run on the TPFA engines on CPU and GPU and, as chains at their cells'
depths, on the MPFA and elastic engines; DFM wells run on CPU. Adjoint WI controls take trajectory wells only as EPM
`segmentation='single'` wells whose records all have WI > 0, each cell perforated once over all wells.
`StructReservoir(is_cpg=True)`, `UnstructRadialReservoir` and S grids that are not tensor grids (LGR, pseudo-radial)
raise, advising a view of your own.

## Radial grids along curved trajectories

`TrajectoryRadialReservoir(timer, xyz_nodes, dr, poro, permr, permz, R0, ..., axial_lengths=None, depths=None)`
sweeps rings along the chords between `xyz_nodes`; `axial_lengths` (at least the chords) set the segment lengths of
the annulus volumes and transmissibilities, `depths` the cell depths (default: the chords' lengths and midpoint
depths). A well must pass the face points in order at its face MDs, with TVD at each mid-MD equal to the depth and,
where `axial_lengths` are given, MD between faces equal to them. Without `depths`, `trajectory=None` follows the face
points; for depths on arcs, give a survey with stations at the faces and mid-MDs, as the U-shaped model does:

```python
traj = Trajectory.from_survey(md, inc, azi, (0.0, 0.0, 0.0), extra_md=np.r_[faces, mids])
res = TrajectoryRadialReservoir(timer, traj.position(faces), dr, poro, permr, permz, R0,
                                axial_lengths=np.diff(faces), depths=traj.position(mids)[:, 2])
```

## Known limitations

- Absent-phase head: a well link takes the mean of the two blocks' phase densities, so a phase absent on one side
  gets half its head over a node-cell offset Δz, a bias of ρ·g·Δz/2 (0.25 bar for water at 5 m). `node_depth='cell'`
  removes the offset of EPM nodes; DFM nodes stay on the path.
- Well links conduct heat through the rock of the cell only; fluid conduction acts between reservoir cells.
- The engine limits E1-E6 of the support table.
- No BHP datum above the grid for EPM wells: use a datum inside the grid or a DFM well, or post-process the BHP.
- `connected_well_segments` (`conn_mesh.connect_segments`) checks only the indices given for EPM trajectory wells
  (their body blocks); the index of a well built with `add_well()` past its bottom block reaches the next well,
  possibly a trajectory well's head.
- The projection CF treats each piece in its cell. In isotropic cubic cells, a grid-consistent numerical WI of a
  slanted well (Aavatsmark and Klausen, 2003) is 0.86 to 1.04 times it, depending on the well's direction and on
  where it crosses the cells (1.00 for a vertical well through cell centres). open-DARTS has no numerical WI.
