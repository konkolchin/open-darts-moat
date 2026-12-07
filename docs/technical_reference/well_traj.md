# Wells along arbitrary trajectories

The package `darts.wells` builds wells along any path: deviated, horizontal and undulating wells, multilateral wells
and fishbones. It builds two kinds of wells:

- An **EPM well** (equivalent porous medium) is an engine well, `ms_well`, whose blocks exchange fluid with the
  reservoir cells along the path.
- A **DFM well** (drift-flux model) is a semi-explicit `Pipe` of `darts.pipes`, divided into control volumes (CVs)
  along the path.

A C++ tracer finds the exact pieces of the path inside every cell. The connection factors of the well are computed
from these pieces with the projection method of ECLIPSE, OPM and ResInsight, which
[Connection factors](well_index.md) describes. The classes and functions are listed in the
[API reference](../api.rst).

This page uses the following terms:

- **Trajectory**: the path of a well. It is a tree of polylines, called branches. Branch 0 is the main bore. Every
  other branch, a lateral, starts on its parent branch at its kick-off point. The points of a branch are its
  stations, and the straight line between two consecutive stations is a chord.
- **MD and TVD**: the measured depth (MD) is the length along the path. The true vertical depth (TVD) is the depth,
  positive down.
- **Trace**: the pieces of the trajectory inside each cell. Consecutive pieces of one branch in one cell form a
  visit, so a branch that leaves a cell and enters it again visits it twice.
- **Completion**: an MD interval of one branch where the well is open, or shut, to the formation.
- **Segment**: a block of the well in the engine: a node of an EPM well, or a CV of a DFM well.
- **Connection** (perforation record, or record): the link between a segment and a reservoir cell or a fracture, as
  `add_perforation()` creates it. Its connection factor (CF) is the well index (WI) that the engine uses for the
  record. Its thermal well index (WID) sets the heat conduction between the segment and the cell.
- **BHP and THP**: the bottom-hole pressure and the tubing-head pressure.

The wells can be built on six families of meshes. The section "Support per mesh family" below lists what each
family supports.

| Family | Reservoir classes |
|---|---|
| S | `StructReservoir` |
| SR | `StructRadialReservoir` |
| TR | `TrajectoryRadialReservoir` |
| C | `CPG_Reservoir` |
| U | `UnstructReservoir` and model-local TPFA reservoirs |
| M | `UnstructReservoirMech` and model-local MPFA reservoirs |

## Building wells

Build the wells in the model's `set_wells()`, which `DartsModel.init()` calls after `init_reservoir()`. There, call
the builder of `darts.wells` instead of `add_well()` and `add_perforation()`. This example builds an EPM producer
with fishbones:

```python
from darts.wells import Completion, Trajectory, add_trajectory_well

def set_wells(self):
    traj = Trajectory.from_survey(md, inc, azi, start=(x0, y0, tvd0))  # or Trajectory.from_xyz(points)
    needles = traj.add_fishbones([2500.0, 2520.0], n_laterals=4, length=12.0, exit_angle=90.0, build_angle=0.0)
    completions = [Completion(2400.0, 2600.0, skin=1.0)]  # the main bore, branch 0
    completions += [Completion(*traj.branches[b].md[[0, -1]], branch=b) for b in needles]  # each needle
    add_trajectory_well(self.reservoir, "P1", traj, completions)
```

The example takes the main bore from a directional survey. At each of the two subs, at MD 2500 m and 2520 m,
`add_fishbones()` adds 4 needles of 12 m and returns their branch indices. The main bore is completed from MD
2400 m to 2600 m with a skin of 1, and each needle over its whole length.

### Trajectories and completions

- `Trajectory` builds the main bore with one of three constructors:
  - `Trajectory.from_xyz()` from the points of the stations;
  - `Trajectory.from_survey()` from a directional survey of MD, inclination and azimuth, by the minimum-curvature
    method;
  - `Trajectory.from_file()` from a table file, e.g. a Petrel export.

  `add_branch()` and `add_fishbones()` add laterals and return their branch indices.
- A `Completion` is an MD interval of one branch. It is open or shut, and it can have its own diameter, skin, CF
  multiplier and thermal resistance. A lateral is perforated only by the completions on its own branch.
- `completions=None` makes the well open hole along every branch. `completions=[]` gives it no completion.

### Wells known only by their cells

A well may be known only by its completed cells, such as the COMPDAT records of a deck without a survey.
`path_through_cells()` builds a smooth path through such cells:

```python
stations = path_through_cells(mesh_view(reservoir), cells, points)
traj = Trajectory.from_xyz(stations)
```

- `cells` lists the cells in their order along the path, by their source ids: the ids that the trace reports in its
  `cell` column.
- `points` gives one point inside each cell, e.g. its centroid.

A polyline through the centres of such cells turns by about 90° at every cell where consecutive cells step along
different grid axes. `path_through_cells()` moves one waypoint inside each cell to make these turns as small as
possible, and every cell keeps a piece of the path. It works on S, C, U and M meshes.

### DFM wells

In a `DFMPipeModel`, `g = add_trajectory_well(..., model="dfm")` returns the geometry `g` of the well. Pass
`g.pipe_geometry` to `LinearAmbientTemperature` and to `Pipe(..., drift_flux_model="tang_2019")` of `darts.pipes`, as
`set_wells()` of `models/dfm_well/1ph_1comp_u_shaped_well/model.py` does.

### Options and several wells

- `build_well_geometry()` and `add_trajectory_well(**options)` take the keywords of
  `darts.wells.segments.well_segments()`. For a DFM well they also take the `roughness` of the pipe wall. The inner
  diameter of the pipe is `tubing_id`.
- `add_trajectory_wells(reservoir, {name: {'trajectory': t, ...}}, **common)` builds several wells. It traces all
  the wells in one call per value of `node_depth`, and it releases the index of the tracer at the end. It writes the
  wells only if all of them build, so a well that fails leaves `reservoir.wells` unchanged.
- `add_trajectory_well()` instead keeps the tracer index cached on the reservoir until you call
  `release(reservoir)`.

### Editing a well before it is written

`add_trajectory_well()` runs two steps, which a model can also call itself:

1. `g = build_well_geometry(...)` traces the well and computes its segments and connections.
2. `write_well(reservoir, g)` creates the engine well and appends it to `reservoir.wells`.

Between the two steps, the model can edit `g.connections['cf']`, e.g. to use the CFs of a deck, or
`g.pipe_geometry.segment_volumes`.

- `g.connections` has one row per engine record. The `kind` of a record is one of these constants of
  `darts.wells.segments`: FLOW (an open connection), SHUT (a shut completion, WI 0), HEAT (a heat link only, WI 0)
  or FRACTURE (a connection to a fracture).
- CFs are in m³·cP/(day·bar), the units of the CFs of ECLIPSE METRIC decks. WIDs are in m.
- `reservoir.trajectory_wells[name]` holds the geometry of each written well.

## Frames and depths

Trajectories are given in the grid frame: x, y and the TVD z, all in metres. z is positive down and uses the depth
reference of `mesh.depth`.

- `Trajectory.transformed()` maps a path from map coordinates into the grid frame, by an ECLIPSE `MAPAXES` record or
  by an offset and a rotation. Corner-point grids are used as their COORD gives them.
- Inside a chord, MD is interpolated linearly between the MDs of its two stations, as in OPM and ResInsight. A chord
  longer than its MD increment gives a warning, and a DFM well raises an error for it.

### StructReservoir grids

The geometric frame of a `StructReservoir` grid has x and y starting at 0, and z starting at `start_z`. Its engine
depths, `mesh.depth`, can differ from these geometric depths. The view of the grid reconciles the two in three steps:

1. It computes c, the median offset of `mesh.depth` from the geometric cell centres, and shifts the trajectory by c.
2. For each cell it computes the residual r = depth − centre − c. An EPM node adds the residual of its cell to its
   depth, so that the head between the node and its cell equals their geometric offset. `summary()` reports the
   largest r.
3. A well raises an error in a cell with |r| > dz/2. The message names c, r and the layer. With `node_depth='cell'`
   the well only warns, and its nodes take the depths of their cells.

Every well also raises an error if `mesh.depth` decreases with k, that is, if k counts upward. The view decides this
from the median depth step between vertically adjacent active cells, so a few inconsistent cells do not trigger it.

Two kinds of grids need `node_depth='cell'`:

- One depth over all layers (e.g. `CoaxWell`): give the trajectory in the `start_z` frame. The view warns, and the
  nodes take the depths of their cells.
- Layers displaced per column by more than dz/2 (e.g. SPE11c on a box grid): give the trajectory in the box frame of
  `start_z` and dz, with c added to its z. `g.stats['depth_shift']` reports c. The nodes take the depths of their
  cells. Instead of this, a view of your own, `mesh_view(reservoir, view=...)`, can trace the displaced cells.

### Node depths and the direction of z

- `node_depth='path'` puts the EPM nodes on the path. It is the default on TPFA meshes.
- `node_depth='cell'` puts the EPM nodes at the depths of their cells. It is the default on M meshes.
- DFM nodes always lie on the path.
- U meshes: z is the TVD if the z of all mesh nodes is ≥ 0, and −TVD if all of them are ≤ 0.
- M meshes: the gravity vector gives the direction of z. If gravity is off, call `mesh_view(reservoir, z_down=...)`
  before building the wells.

## EPM wells

### Nodes and records

`segmentation` and `SegmentRules(link_rule=...)` decide the nodes and records of an EPM well:

- `segmentation='cells'` (default): one node for each visit of a branch to a cell with a record, at the middle MD of
  the visit. A cell that the branch enters again therefore has one record per visit. FRACTURE records get one node
  per fracture visit, at the middle MD of its longest open piece.
- `segmentation='single'`: one body block, with one record per cell.
- `SegmentRules(link_rule='one_per_cell')`: one record per cell, as in ECLIPSE. It sits at the longest perforated
  visit of the cell, or at its longest visit if no visit is perforated.

With `'single'` and with `'one_per_cell'`, several visits share one node. `summary()` reports `merged_dz`, the
largest TVD offset between such a visit and its node.

### Laterals and the root

Laterals form a tree. The first node of a lateral links to the nearest ancestor branch with nodes, usually its parent:
to its node with the largest MD up to the kick-off from that branch, or else to its first node. If no ancestor has
nodes, it links to the root, unless the root lies on the lateral or one of its descendants. The engine well holds these
links in `ms_well.segment_outlets`.

The root of the tree is the node of the BHP reference, and the wellhead takes its depth. The root is the first of
these nodes that exists:

1. the node at `datum_md`, which must lie on the main bore in an active cell;
2. the node of the first visit under an open or shut completion, main bore first;
3. the node of the first open fracture;
4. the node of the first visit with a record, for a well with HEAT records only.

On M meshes with `segmentation='cells'`, the root is the first node of the main bore.

### Links, volumes and the initial state

- Only visits with records have nodes. Across a stretch without records, a chain link with transmissibility 1e5 and
  no friction carries the hydrostatic head from one node to the next.
- The volume of a node is π/4·`tubing_id`²·max(L, 0.5 m), where L is the in-grid length of the node.
- The well blocks start at the BHP target or, under a rate control, at the pressures of their cells. They do not
  start at hydrostatic pressures, so expect a short start-up transient.

## DFM wells

### Control volumes

The main bore of a DFM well is one `Pipe` from its first station to its total depth (TD). The first station is the
wellhead, and the CV there is segment 0. The CVs are built in these steps:

1. One CV for each visit of an active cell, and one for each stretch between such visits.
2. Tubing CVs outside the grid. Their length doubles from that of the adjacent CV, up to `SegmentRules.max_length`
   (50 m).
3. CVs longer than `max_length` are split into equal parts.
4. CVs shorter than `min_length` are merged with their neighbours, never across a required face such as an MD of
   `required_md`.
5. If only one CV remains, it is halved, because a `Pipe` needs two segments.

Each pair of a CV and a cell has at most one record, and with `SegmentRules(link_rule='one_per_cell')` each cell has
at most one. Laterals up to `max_lumped_length` (15 m) long, e.g. fishbone needles, are lumped onto the CV of their
kick-off.

### Segment 0 and the well control

Well controls act on segment 0, at its node `g.pipe_geometry.TVD_segments[0]`, the middle of the first CV. Because
of the tubing grading, this CV can be up to `max_length` long. For a control at the first station, make segment 0
short: `SegmentRules(required_md=[md0 + 1])`, with md0 the MD of the first station, makes it at most 1 m long. It
ends at the grid entry if that is closer.

Segment 0 has no record:

- A perforation in segment 0 raises an error. Extend the path above the grid, or set `top_length`: it carves
  segment 0 from the start of the path, and the carved part is connected to neither cells nor fractures.
- A heat link of segment 0 is dropped with a warning.

### Pipe geometry

- `TrajectoryPipeGeometry` holds the absolute TVDs of the nodes and faces, and the face points (`xyz_nodes`).
- The inclinations follow from the node TVDs. They exceed 90° on rising legs. Such legs need a drift-flux closure
  for all inclinations, such as `drift_flux_model='tang_2019'`. The default, `'shi_t2well'`, raises an error.
- The TVD intervals of the initial conditions are absolute depths.
- `LinearDFMWellIPR` raises an error for a perforated node more than 1 mm off the depth of its cell.

## Thermal wells and closed loops

- `thermal=True` gives the path in every active cell a heat link, except in segment 0 of a DFM well. Cells without a
  completion get HEAT records with WI 0, so cased sections conduct heat with the current (1 − φ)λ of their cells. For
  such a pipe, `add_numerical_well_lateral_heat_transfer()` raises an error, because it would count the same heat twice.
- A closed loop is a DFM well with heat links only, as in `models/dfm_well/1ph_1comp_u_shaped_well`:

  ```python
  g = build_well_geometry(res, "U1", traj, completions=[], model="dfm", thermal=True,
                          diameter=casing_id, tubing_id=casing_id, thermal_resistance=0.0)
  g.pipe_geometry.segment_volumes[-1] = 1e20  # the receiving outlet; read T_out in the segment before it
  write_well(res, g)
  ```

  The very large volume makes the last segment the receiving outlet of the loop. Read the outlet temperature T_out
  in the segment before it.
- Where a DFM well has no heat links, e.g. outside the grid, `SemiAnalyticalWellLateralHeatTransfer` can model its
  heat exchange with the earth. Give the builder the earth as `earth=EarthProfile(tvd_top, conductivity, density,
  heat_capacity, temperature)` in SI units, with `temperature` the function that initializes the reservoir. The layer
  tops of the profile become CV faces.
- `props, linked = earth_thermal_props(g, earth)` returns the earth properties and the free length `L` of each
  segment, for `SemiAnalyticalWellLateralHeatTransfer`. Pass `linked` to it as `perforated_segments`. Each piece of
  the path then exchanges heat with one model only.
- EPM wells have no nodes outside the grid, and HEAT nodes above the root of an EPM well are stagnant. To model the
  heat loss of a cased section, use one of these:
  - a SHUT completion over the section;
  - `datum_md` at the top of the section, which moves the root and the BHP reference there;
  - a DFM well.

## Completion status in time and well rates

`set_connection_factors(model, name, cf=None, scale=None)` changes the WIs of a well's records after `init()`,
between timesteps. It sets them to `cf` times `scale`:

- `cf` has one value per record of `well.perforations`, in the order of the rows of `connections`. By default it
  holds the current WIs.
- `scale=0` shuts the records.
- `cf=g.connections['cf_open']` reopens them, SHUT completions included.

It writes the new WIs to both directions of the links in `mesh.tran` (and to their GPU copy), to
`well.perforations` and to `connections['cf']`. It needs TPFA engines. Wells built with `add_well()` and
`add_perforation()` accept it too.

The well rates of the output need care:

- The engine's `time_data` component rates per perforation are `operators·(p_well − p_cell)·WI`. They leave out the
  head between a node and its cell, so they are not the fluxes of nodes that lie off the depths of their cells.
- `Output.store_well_time_data()` includes gravity. Its rates are the fluxes for physics without capillary pressure
  and with one operator region. However, it recomputes all stored steps with the WIs current at the call, so steps
  before a `set_connection_factors()` call take the new WIs.

## Output and diagnostics

### Summary and VTP files

- `g.summary()` reports the length of path in active cells, in inactive cells, in gaps and outside the grid; the
  overlaps; the number of records per kind; the clamped radii; the S depth residual; and `merged_dz`. It warns when
  the gaps or overlaps reach 1 mm (e.g. slivers at faults).
- `g.write_vtp(path, values=None)` writes the well to one VTP file:
  - The file holds one polyline per branch, through the ends of its pieces, its nodes and, for a DFM well, its CV
    faces.
  - The points are at z = `g.vtk_z`·TVD, the frame of the grid's VTK output: −TVD on S, C, SR and TR grids (+TVD on
    S grids given `coord` and `zcorn`), and the z of the mesh on U and M meshes.
  - The point data are `md`, `branch` and `segment`. `segment` is the row of `g.segments` whose node visit (EPM, not
    a FRACTURE node) or CV (DFM) holds the point; at an end shared by two rows it is the deeper row. It is −1 where
    no row holds the point (EPM path outside the node visits, lumped DFM needles), and 0 everywhere in an EPM well of
    one block (`'single'`, or one node).
  - `values={name: one value per row}` adds point data, NaN where `segment` is −1. Row k is the engine block
    `well_body_idx + k` of an EPM well and `well_head_idx + k` of a DFM well.

  For a ParaView time series, write one file after each `m.run()`. After the k-th run, with
  `t[k] = m.physics.engine.t`, `X = np.reshape(m.physics.engine.X, (-1, m.physics.n_vars))` and `rows` the blocks of
  the well:

  ```python
  g.write_vtp(f"{g.name}_ts{k}.vtp", {"pressure": X[rows, 0]})
  write_pvd(f"{g.name}.pvd", [(t[j], f"{g.name}_ts{j}.vtp") for j in range(k + 1)])  # darts.tools.vtk_io
  ```

- `Output.well_output_to_vtp()` writes each DFM pipe with the values of its own blocks per CV. The points are at
  z = `vtk_z`·TVD of the well's geometry in `reservoir.trajectory_wells`, or at −TVD for a well without one.

### How pieces are assigned to cells

- The tracer treats a hexahedral or corner-point cell as the closed surface of its faces. Each quadrilateral face is
  the fan of 4 triangles around the mean of its corners, as in OPM, ResInsight and opmcpg. Neighbouring cells build
  identical triangles.
- Every decision on which cell owns a piece uses exact predicates. A piece on cell surfaces (BOUNDARY) belongs to the
  cell that holds its symbolically perturbed midpoint. A piece in overlapping cells (OVERLAP) belongs to the first
  active cell. The pieces do not depend on the number of threads.
- [How the tracer intersects the mesh](well_trace.md) describes how the tracer finds the cells of a path and how it
  runs in parallel.
- A piece on the closure of cells that no perturbation resolves is DEGENERATE. This can happen where the path exactly
  hits an outer edge sharper than 90°, or on a self-intersecting cell face. `build_well_geometry()` then raises an error
  that names the branch, the MD range, the point and the cells: move the path off that edge or face. Outer faces and
  edges of 90° or more, e.g. the sides and corner edges of a box grid, resolve as BOUNDARY.
- `mesh_view(reservoir).trace(traj)` returns the pieces for inspection, with their flags. The flags are constants of
  the module `darts.wells.mesh_view`:
  - GAP: a piece in no cell, between cells of its branch;
  - OUTSIDE: a piece in no cell, before the first or after the last cell of its branch;
  - OVERLAP: a piece in overlapping cells;
  - BOUNDARY: a piece on cell surfaces;
  - DEGENERATE: a piece on a cell closure that no perturbation resolves;
  - INACTIVE: a piece in a cell without an engine cell.

## Support per mesh family

The columns of the table are:

- Trace: how the path is traced. "exact" traces any path through the cells. SR grids take a vertical well on their
  axis, and TR grids a well along their axis.
- EPM: EPM wells.
- EPM trees: EPM wells whose laterals have nodes.
- DFM, needles ≤ 15 m: DFM wells, whose laterals must not be longer than `max_lumped_length` (15 m, E1).
- Heat records: `thermal=True`. SR and TR grids use the radial WID.
- Fractures: FRACTURE records.
- EPM nodes: the default depth of EPM nodes, on the path or at the depths of their cells.

| Mesh family | Trace | EPM | EPM trees | DFM, needles ≤ 15 m | Heat records | Fractures | EPM nodes |
|---|---|---|---|---|---|---|---|
| S `StructReservoir` | exact | yes | yes | yes | yes | — | path, per-cell residual |
| SR `StructRadialReservoir` | vertical axis | yes | — | main bore | radial | — | path |
| TR `TrajectoryRadialReservoir` | its axis | yes | — | main bore | radial | — | path (TR depth) |
| C `CPG_Reservoir` | exact | yes | yes | yes | yes | — | path |
| U `UnstructReservoir`, model-local TPFA | exact | yes | yes | yes | yes | yes | path |
| M `UnstructReservoirMech` (`mech_discretizer`), model-local MPFA | exact | yes | no (E3) | no (E2) | no (E4) | yes | cell (E5) |
| M with `pm_discretizer` | no (E6) | | | | | | |

The notes E1 to E6 name the limits of the engines:

- E1: DFM laterals longer than `max_lumped_length`, because the momentum equation of a `Pipe` follows a chain of CVs.
- E2: DFM wells on M meshes.
- E3: EPM laterals with nodes, and `datum_md`, on M meshes. `segmentation='single'` lumps the laterals into one
  block.
- E4: heat records on M meshes.
- E5: the MPFA and elastic engines have no gravity term in the perforations, so M nodes sit at the depths of their
  cells.
- E6: `pm_discretizer`.

Each of E1 to E4 and E6 raises an error that gives its reason. In addition:

- EPM wells run on the TPFA engines, on CPU and GPU. On the MPFA and elastic engines they run as chains of nodes at
  the depths of their cells. DFM wells run on CPU.
- Adjoint WI controls accept trajectory wells only as EPM wells with `segmentation='single'` whose records all have
  WI > 0, and only if each cell is perforated once over all wells.
- `StructReservoir(is_cpg=True)`, `UnstructRadialReservoir` and S grids that are not tensor grids (LGR,
  pseudo-radial) raise an error that advises a view of your own.

## Radial grids along curved trajectories

`TrajectoryRadialReservoir(timer, xyz_nodes, dr, poro, permr, permz, R0, ..., axial_lengths=None, depths=None)` sweeps
rings of cells along the chords between the points `xyz_nodes`:

- `axial_lengths` set the segment lengths of the annulus volumes and transmissibilities. They must be at least the
  chord lengths. By default they are the chord lengths.
- `depths` set the depths of the cells of each segment. By default they are the depths of the chord midpoints.

A well in this grid must:

1. pass the face points in their order, at its face MDs;
2. have, at the middle MD of each segment, a TVD equal to the depth of the segment;
3. where `axial_lengths` are given, have an MD between faces equal to them.

Without `depths`, `trajectory=None` gives a well that follows the face points. For depths on arcs, give a survey with
stations at the faces and at the middle MDs, as the U-shaped model does:

```python
traj = Trajectory.from_survey(md, inc, azi, (0.0, 0.0, 0.0), extra_md=np.r_[faces, mids])
res = TrajectoryRadialReservoir(timer, traj.position(faces), dr, poro, permr, permz, R0,
                                axial_lengths=np.diff(faces), depths=traj.position(mids)[:, 2])
```

## Known limitations

- Absent-phase head: a well link uses the mean of the phase densities of its two blocks. A phase that is absent on
  one side therefore gets half its head over a node-cell offset Δz, a bias of ρ·g·Δz/2 (0.25 bar for water at 5 m).
  `node_depth='cell'` removes the offset of EPM nodes; DFM nodes stay on the path.
- Well links conduct heat only through the rock of the cell. Heat conduction through the fluid acts only between
  reservoir cells.
- The engine limits E1 to E6 of the support table.
- EPM wells have no BHP datum above the grid. Use a datum inside the grid or a DFM well, or post-process the BHP.
- `connected_well_segments` (`conn_mesh.connect_segments`) checks the segment indices only for EPM trajectory wells,
  where they must be body blocks. An index past the bottom block of a well built with `add_well()` reaches the next
  well, which may be the head of a trajectory well.
- The projection CF treats each piece in its own cell. In isotropic cubic cells, a grid-consistent numerical WI of a
  slanted well (Aavatsmark and Klausen, 2003) is 0.86 to 1.04 times the projection CF, depending on the direction of
  the well and on where it crosses the cells (1.00 for a vertical well through the cell centres). open-DARTS has no
  numerical WI.
