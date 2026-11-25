# Wells

## Well output (time_data)

### Well Time Data Units
* Time: day
* BHP: bar
* BHT: Kelvin
* Molar rate: kmol/day
* Mass rate: kg/day
* Volumetric rate: m^3/day
* Energy rate: kJ/day


### Well Time Data Key Guide

This guide explains how to access stored well time data (series) using the appropriate dictionary keys.\
Each key follows a **specific naming convention** depending on the type of time data you want to have.

---

### Key Naming Formats

#### 1. **Perforation Rates**

For accessing time-series rates **at individual perforations**:

`well_<well_name>_perf_<perf_number>_<rate_type>_rate_<phase_or_component_name> `

Where:

* `<well_name>` is the name of the well.
* `<perf_number>` is the perforation index (e.g., 0, 1, 2, ...).
* `<rate_type>` is one of:
  * `molar`
  * `mass`
  * `volumetric`
  * `energy`
* `<phase_or_component_name>` is taken from the phase names (e.g., `water`, `gas`, `oil`) or component names (e.g., `CO2`, `C1`).


Examples:

* `well_I1_perf_0_molar_rate_gas`
* `well_P1_perf_2_mass_rate_C1`
* `well_I2_perf_1_energy_rate_water`

Energy rates relative to the reference state do not take a `<rate_type>` and are named in full:

`well_<well_name>_perf_<perf_number>_energy_rate_relative_to_ref_state_<phase_name> `

Example:

* `well_I2_perf_1_energy_rate_relative_to_ref_state_water`


---

#### 2. **Well Rates (Calculated by Summing Rates Over All Perforations)**

For accessing **total well rates by summing rates over all perforations**:

`well_<well_name>_<rate_type>_rate_<phase_or_component_name>_by_sum_perfs `

Examples:

* `well_I1_molar_rate_gas_by_sum_perfs`
* `well_P1_mass_rate_C1_by_sum_perfs`
* `well_I2_energy_rate_water_by_sum_perfs`
* `well_I2_energy_rate_relative_to_ref_state_water_by_sum_perfs`


---

#### 3. Well rates (Calculated at **Wellhead)**

For accessing **rates at the wellhead**:

`well_<well_name>_<rate_type>_rate_<phase_or_component_name>_at_wh `

Examples:

* `well_I1_molar_rate_gas_at_wh`
* `well_P1_mass_rate_C1_at_wh`
* `well_I2_energy_rate_water_at_wh`
* `well_I2_energy_rate_relative_to_ref_state_water_at_wh`


---

#### 4. **Bottom-Hole Pressure (BHP) and Temperature (BHT)**

For accessing **Bottom-Hole Pressure** and **Bottom-Hole Temperature**:

`well_<well_name>_BHP
well_<well_name>_BHT
`

Examples:

* `well_I1_BHP`
* `well_P2_BHT`


---

### Selecting Which Rates Are Stored

`store_well_time_data()` and `plot_well_time_data()` take one boolean per rate type.
Each argument is named after the keys it produces, so `energy_rate=True` yields the
`..._energy_rate_<phase>` series:

| Argument | Default | Quantity |
| --- | --- | --- |
| `phase_molar_rate` | `True` | phase molar flow |
| `phase_mass_rate` | `True` | phase mass flow |
| `phase_volumetric_rate` | `True` | phase volumetric flow |
| `component_molar_rate` | `True` | component molar flow |
| `component_mass_rate` | `True` | component mass flow |
| `energy_rate` | `True` | phase flow times its enthalpy |
| `energy_rate_relative_to_ref_state` | `False` | phase flow times its enthalpy rise above the reference state |

### Notes

* Molar rates are not valid for dead-oil models.
* `BHT` is available for thermal scenarios; otherwise, it is a constant set to the initial reservoir temperature.
* Both energy rates are only available for thermal scenarios.
* `energy_rate` uses no reference state, so its value is shifted by whatever zero the
  enthalpy correlation of the model uses. Differences between two times or two wells are
  meaningful; a single absolute value is only meaningful together with that correlation.
* `energy_rate_relative_to_ref_state` subtracts the enthalpy of the same flowing phase
  composition at the reference state, so it does not depend on that zero.
  Set the arguments of `store_well_time_data()`:
  * `ref_pressure`: pressure in bar, default `1.01325` (1 atm);
  * `ref_temperature`: temperature in K, default `288.15` (15 deg C).

## Multi-segment wells

There is a `ms_epm` argument in `add_perforation` function.

### If `ms_epm = False`

When using multiple perforations with `ms_epm = False`, be cautious that the wellbore will consist of only **one segment**, and fluid flows between the wellbore segment and multiple reservoir cells through perforations.

If depths of reservoir cells are set correctly, there will be flow at perforations due to gravity as well, which does **not happen in reality**.

An example is given below with two perforations:

![image.png](images/wells/ms_epm_false_func.png)
![image.png](images/wells/ms_epm_false_diagram.png)

Therefore, to avoid flow due to gravity at perforations, it is better to always use `ms_epm = True`. In addition, the depths of the reservoir cells need to be specified correctly.

### If `ms_epm = True`

When using multiple perforations with `ms_epm = True`, the wellbore consists of **multiple segments** (one segment in front of each perforated reservoir cell), and this is a more accurate representation of fluid flow in the wellbore.
Be careful to use the correct depths for reservoir cells; otherwise, fluid flow between the reservoir and wellbore will be inaccurate.

An example is given below with two perforations:

![image.png](images/wells/ms_epm_true_func.png)
![image.png](images/wells/ms_epm_true_diagram.png)

(well-controls)=
## Well controls

`DartsModel.set_well_control(name, **control)` gives a well, EPM or DFM, a status, a rate target and pressure limits
(the fields of `darts.models.well_controls.WellControlSpec`), which the model switches on converged states. It is the
one interface for both well types: a model calls it in its `set_well_controls()` hook and later between `run()` calls.
Every EPM well needs a control (`init()` raises before the engine starts otherwise); a DFM well may have none, and its
wellhead is then a CV of the pipe without a control equation. Source and sink terms stay with `set_rhs_flux()`, which
`apply_rhs_flux()` adds to the residual in every Newton iteration, in cells without wells or in the CVs of such a pipe
(the OLGA benchmarks of `models/dfm_well`); they control no well:

```python
m.set_well_control("P1", rate=1000.0, bhp=150.0)  # on its rate, a BHP minimum
m.set_well_control("P2", bhp=150.0)  # on its BHP
m.set_well_control("P3", rate=1000.0, thp=15.0, bhp=35.0)  # a DFM producer: THP and BHP minima
m.set_well_control("P4", thp=28.0)  # a DFM producer on its THP
m.set_well_control("I1", rate=500.0, bhp=300.0, is_inj=True, inj_composition=[0.0])  # a BHP maximum
m.set_well_control("P5", status="stop")  # wellhead closed, perforations open (Eclipse STOP)
m.set_well_control("P6", status="shut")  # perforations closed (Eclipse SHUT)
```

- A well takes its control at its wellhead block. That of an EPM well is its head block, whose pressure is the BHP; an
  EPM well has no tubing and so no THP. That of a DFM well is segment 0, the top of its pipe, whose pressure is the
  THP; the BHP is that at `bhp_segment`, by default the CV of the shallowest record with a WI > 0. The rate is the
  engine's rate-control quantity into the wellhead block (from an EPM well's body block, across the interface below a
  DFM well's segment 0), in the units of the rate operators of `rate_type` (default `MOLAR_RATE`) in
  `physics.well_ctrl_operators`, of `phase_name` or total. Calls before `init()` take effect in it: before the engine
  initializes the well blocks from the controls, for EPM wells and for DFM wells whose control needs no state (not
  shut, no BHP limit); for the other DFM wells at its end. Later calls take effect at once.
- On every converged state of a timestep, a well on its rate that violates limits (by more than its `pressure_tol`,
  default 0) goes onto the most restrictive of their targets for the pressure of its control: an EPM well onto a BHP
  control at its BHP limit, a DFM well onto a THP control at its THP limit or, for its BHP limit, the THP plus the BHP
  limit minus the BHP of that state, so that a DFM well's BHP limit holds one converged state later. A well on a limit
  whose rate exceeds its target (by more than its `rate_tol` of it, default 0) goes back onto its rate; a well that
  stays on a limit takes the target of this state for the next timestep. A new control with a rate target and limits
  of the same well type (producer or injector) keeps a well that switched onto a limit there; any other new control
  starts on its rate target. A well switches at most once per timestep
  start, and a switch fails the attempt, which is repeated with the same dt up to
  `NonlinearSolverSpec.max_control_repeats` (2) times before the timestep is cut. With
  `NonlinearSolverSpec.switch_on_failure`, the last iterate of a failed attempt also takes a well on its rate onto a
  limit that it violates (a rate the well cannot deliver, whose drawdown makes Newton diverge), and the attempt is
  repeated likewise. Limits are minima of a producer and maxima of an injector.
- A shut well's records get WI 0 (`set_connection_factors()`): an EPM well flows nothing, a DFM pipe rests with zero
  phase velocities. Opened, it gets back its WIs, and a DFM pipe starts at rest. `m.well_controller` holds the `mode`
  ('shut', 'stop', 'rate' or 'limit') of each well and gives `pressure(name, segment)` and `rate(name)`.
- The controller owns the controls of all wells and keeps their engine constraints off. `set_well_controls_idata()`
  gives the wells the controls of `idata.well_data` through it, a rate with its `bhp_constraint` as a BHP limit.
  `physics.set_well_controls()` is not supported and raises.

(wells-trajectories)=
## Wells along arbitrary trajectories

The package `darts.wells` builds EPM (equivalent porous medium, `ms_well`) and DFM (drift-flux model, `Pipe`) wells
along any path: deviated, horizontal and undulating wells, multilaterals and fishbones. A C++ tracer finds the exact
pieces of the path in every cell, and the connection factors (CF, the WI of a record) follow the projection method of
ECLIPSE, OPM and ResInsight. Mesh families: S `StructReservoir`, SR `StructRadialReservoir`, TR
`TrajectoryRadialReservoir`, C `CPG_Reservoir`, U `UnstructReservoir` and model-local TPFA reservoirs, M
`UnstructReservoirMech` and model-local MPFA reservoirs (support table below). The classes and functions are listed in
the {ref}`API reference <api-wells>`.

### Building wells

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
- In a `DFMPipeModel`, `g = add_trajectory_well(..., model="dfm")` returns the geometry whose `g.pipe_geometry` goes
  to `LinearAmbientTemperature` and `Pipe(..., drift_flux_model="tang_2019")` of `darts.pipes`, as in `set_wells()`
  of `models/dfm_well/1ph_1comp_u_shaped_well/model.py`.
- `build_well_geometry()` and `add_trajectory_well(**options)` take the keywords of
  {py:func}`darts.wells.segments.well_segments` and the DFM pipe's `roughness` (its inner diameter is `tubing_id`).
- `add_trajectory_wells(reservoir, {name: {'trajectory': t, ...}}, **common)` traces all wells in one call per
  `node_depth`, writes them only if all of them build and frees the tracer index; `add_trajectory_well()` keeps it
  cached on the reservoir until `release(reservoir)`.
- `g = build_well_geometry(...)`, then `write_well(reservoir, g)`, lets a model edit `g.connections['cf']` (e.g. a
  deck's CFs) or `g.pipe_geometry.segment_volumes` first. `g.connections` has a row per engine record, of `kind` FLOW,
  SHUT, HEAT or FRACTURE (constants of `darts.wells.segments`). CFs are in m³·cP/(day·bar), the units of ECLIPSE
  METRIC CFs, and WIDs in m. `reservoir.trajectory_wells[name]` holds the geometry of each written well.

### Frames and depths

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
- A record's link of a well block and its cell carries one hydrostatic head for all phases, ρ·g·Δz over the
  node-cell offset Δz with the cell's mixture density ρ = Σ S_q·ρ_q (ECLIPSE's head between a connection and its
  grid block), so without capillary pressure all phases flow one way through it (`ms_well.mixture_head`, which
  `darts.wells` sets). Darcy links between cells and between an EPM well's blocks, and the records of wells of
  `add_well()` and `add_perforation()`, take the mean of the two blocks' densities per phase, a head per phase;
  the links between a DFM pipe's blocks take the pipe's phase velocities.

(well-connection-factors)=

### Connection factors and thermal well indices

- Per completion group (the pieces of one completion of one branch in one cell) and cell axis d,
  {math}`\mathrm{CF}_d = 2\pi c_D \sqrt{\det K_d}\, L_d / (\ln(r_{0,d}/r_w) + S)` with {math}`K_d` the 2×2
  permeability block across d ({math}`\det K_d = k_a k_b` for a diagonal tensor), {math}`L_d` the summed length of the
  pieces along d (scaled where k has off-diagonal entries, so that a straight piece gets the continuum Kh) and
  {math}`r_{0,d}` Peaceman's anisotropic radius (0.28); {math}`\mathrm{CF} = (\sum_d \mathrm{CF}_d^2)^{1/2}`. A record
  sums `multiplier`·CF over its open groups (`cf`; each multiplier applies once) and over all groups (`cf_open`).
  {math}`c_D` = 0.008526714671916, as in `StructDiscretizer` (`WIOptions(darcy=...)`).
- Frames and sizes: ECLIPSE's symmetric frame and OPM's `getCellDims` (ECLIPSE INIT DX, DY, DZ) on S and C, the
  principal axes of the second moments with sizes sqrt(12λ) on U and M. `WIOptions(perm_axes='model')` (default)
  takes the tensor the discretizer simulates (S: diag(kx, ky, kz), C: the CPG TPFA's factor per cell direction, U and
  M: the full tensor); `'cell'` puts PERMX, PERMY, PERMZ along the cell axes (ECLIPSE; differs on rotated grids).
- `WIOptions(ntg=...)`, per source cell (S, C: i + nx·(j + ny·k); U: matrix cell ordinal; M: element id), scales Kh
  along the third axis and, with `ntg_in_r0=True` (OPM), DZ in r0; `ntg_in_r0=False` follows ResInsight. r0 below
  1.1·r_w is raised to it (`summary()`: clamped radii); ln(r0/r_w) + S ≤ 0 raises; a perforated cell without
  permeability across the well keeps a record with WI 0.
- Thermal WID (`thermal=True`), per group over all its in-cell pieces, perforated or not:
  {math}`\mathrm{WID}_d = 2\pi L_d / (\ln(r_{0,d}/r_{wb}) + 2\pi (1 - \phi) \lambda R')` with
  {math}`r_{0,d} = 0.14 \sqrt{D_a^2 + D_b^2}`, in quadrature, without skin and NTG; R' [m·day·K/kJ] is the series
  resistance of casing and cement per unit length (`radial_resistance()`), λ in kJ/(m·day·K). The record's
  tranD = 2·WID makes the engine conduct WID·(1 − φ)λ of the cell.
- SR, TR: ring-0 records with {math}`\mathrm{CF} = 2\pi c_D k_r L / (\ln(r_c/r_w) + S)` (no NTG) and
  {math}`\mathrm{WID} = 2\pi L / (\ln(r_c/r_{wb}) + 2\pi (1 - \phi) \lambda R')`, L the MD in the segment and r_c the
  radius of the ring-0 centre, which r_w must stay below: with rings that resolve the casing, pass `diameter=2·R0` and
  `thermal_resistance=0`.
- Fractures (U, M): FRACTURE records for the open pieces inside the fracture prisms (polygons thickened to their
  aperture), with the projection CF of the fracture or a constant per contact, `WIOptions(fracture_cf=...)`; no WID.
- How these formulas are applied to the traced pieces, with figures: {ref}`well-index-algorithm`.

### EPM wells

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

### DFM wells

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

### Thermal wells and closed loops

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

### Completion status in time and well rates

- `set_connection_factors(model, name, cf=None, scale=None)`, after `init()` and between time steps, sets the WIs of
  a well's records to `cf` (one per record of `well.perforations`, the rows of `connections`; default: the current)
  times `scale`: `scale=0` shuts, `cf=g.connections['cf_open']` reopens, also SHUT completions. It writes both
  directions in `mesh.tran` (and the GPU copy), `well.perforations` and `connections['cf']`; TPFA engines only. Wells
  of `add_well()` and `add_perforation()` take it too.
- The engine's `time_data` component rates per perforation are `operators·(p_well − p_cell)·WI` without the node-cell
  head, so they are not the fluxes of nodes off their cells' depths. `Output.store_well_time_data()` includes gravity
  (fluxes for physics without capillary pressure and with one operator region), but recomputes all stored steps with
  the WIs current at the call: steps before `set_connection_factors()` take the new WIs.

### Output and diagnostics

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
  {ref}`well-trace-algorithm`.
- A piece on the closure of cells that no perturbation resolves, possible only on an outer edge sharper than 90° hit
  exactly, is DEGENERATE: `build_well_geometry()` raises, naming branch, MD range, point and cells; move the path off
  that edge. Outer faces and edges of 90° or more, e.g. the sides and corner edges of a box grid, resolve as BOUNDARY.
  `mesh_view(reservoir).trace(traj)` returns the pieces for inspection, with their flags (GAP, OUTSIDE, OVERLAP,
  BOUNDARY, DEGENERATE, INACTIVE: constants of the module `darts.wells.mesh_view`).

(well-trace-algorithm)=

### How the tracer intersects the mesh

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

```{figure} images/wells/well_trace_bvh.png
:alt: BVH over a graded unstructured mesh and the query of one chord
:width: 100%

Figure 1. (a) Leaves of the BVH over 512 cells of a graded, distorted mesh (colour = leaf) and the node boxes of the
top four levels. (b) One chord: visited nodes that are pruned (grey dashed), leaves it hits (blue), gathered cells,
candidates and the cells crossed according to the exact trace.
```

**Structured and corner-point sources: columns, then layers.** For S and C meshes the tree indexes the `nx·ny`
columns, each column boxed by the extent of its pillars over all layers. A gathered column whose box the chord meets
gives the depth range `[za, zb]` of the chord inside that column. Two bisections on the layer depth ranges
`[lo_k, hi_k]` then give the first layer with `hi_k ≥ za` and the first with `lo_k > zb`, and the layers between them
become candidates (figure 2b). The bisection needs `lo_k` and `hi_k` that do not decrease with k; a column where they
do (e.g. layers that cross after a reverse fault) is scanned layer by layer. A grid of `nx·ny·nz` cells therefore
costs a tree over `nx·ny` items and a few depth comparisons per column.

```{figure} images/wells/well_trace_columns.png
:alt: Column index of a structured grid and layer bisection in one column
:width: 100%

Figure 2. (a) Plan view of a 16 × 12 × 14 box grid with a dome and a fault throw: the BVH leaves over its 192
columns, and per chord the gathered columns, the columns whose box the chord meets and the columns it crosses.
(b) The column (4, 3) on the build section: the depth range of the chord in the column and the layers that the two
bisections select.
```

**Exact phase: breakpoints and owners.** The candidates' faces are fanned into triangles. A quadrilateral face, which
is in general not planar, becomes the fan of 4 triangles around the mean of its corners; the neighbour across the face
builds the same 4 triangles, so the cell surfaces are watertight (figure 3a).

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

```{figure} images/wells/well_trace_exact.png
:alt: Fan triangles of a warped face, breakpoints on a chord and ownership by ray parity
:width: 100%

Figure 3. (a) A warped top face fanned into 4 triangles and a chord crossing one of them. (b) The rows of chord 1
of figure 2 from the tracer: breakpoints at the row ends, the midpoints that decide the owners and the owning cells
(i, j, k). The chord starts above the grid, so its first piece has no cell (OUTSIDE). (c) Ownership by ray parity,
and the symbolic perturbation that decides a midpoint on a shared face.
```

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

```{figure} images/wells/well_trace_parallel.png
:alt: Dynamic OpenMP schedule of chords, per-thread buffers copied in chord order, and measured speedup
:width: 100%

Figure 4. (a) The `schedule(dynamic, 16)` of 228 chords of 3 wells on 4 threads, simulated from the number of exact
segment-triangle tests per chord counted by the tracer. (b) Rows in the per-thread buffers and their place in the
result. (c) Measured speedup of `trace()` for 24 wells (28 392 chords) on a 250 × 250 × 60 box grid with the index
already built, on a 16-thread WSL2 machine; the speedup depends on the hardware.
```

(well-index-algorithm)=

### How the well index is computed

The connection factor (CF, the WI of a perforation record) of a cell is computed from the pieces the tracer returns
in that cell ({ref}`well-trace-algorithm`), by the projection method of ECLIPSE, OPM and ResInsight. The formulas and
options are listed in {ref}`well-connection-factors`; this section shows how they are applied. Figures 5 and 6 are made
by the same script as figures 1–4, with `darts.wells.well_index` and `build_well_geometry()`.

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
   Peaceman's anisotropic radius r0_d = 0.28·sqrt(q·D_a² + D_b²/q)/(q + 1/q), with q = (k_b/k_a)^(1/4), is the radius
   at which the well's pressure equals the cell pressure, and
   {math}`\mathrm{CF}_d = 2\pi c_D \sqrt{k_a k_b}\, L_d / (\ln(r_{0,d}/r_w) + S)`. r0 below 1.1·r_w is raised to it.
6. Quadrature: {math}`\mathrm{CF} = (\mathrm{CF}_1^2 + \mathrm{CF}_2^2 + \mathrm{CF}_3^2)^{1/2}`. A vertical well in a
   layer-cake cell uses only CF_3 (kx·ky across it), a horizontal well along x only CF_1 (ky·kz); a deviated piece
   combines them (figure 5c).
7. Records: a record, one cell of one well segment, sums `multiplier`·CF over its open groups into `cf`, which the engine uses as WI, and over
   all its groups into `cf_open`. A shut completion keeps its cells as records with WI 0, so that
   `set_connection_factors()` can open them later with `cf_open` (figure 6c).

```{figure} images/wells/well_index_projection.png
:alt: Cell frame and projected piece lengths, Peaceman radius across one axis, and CF versus inclination in one cell
:width: 100%

Figure 5. (a) The hex_ecl frame and sizes of a cell dipping 15°, from `WellCellSource.frames()`, and the lengths of a
traced piece along e1 and e3. (b) The section across axis 1: sizes D2, D3 and permeabilities k2, k3 give r0; the
ellipse is the isobar of radius r0 in the anisotropic medium. (c) CF of the piece through the centre of one
25 × 25 × 5 m cell (kh = 100 mD, kv = 10 mD), from the tracer and `projection_cf()`. Up to 78.7° the piece leaves
through the top and bottom, so L3 = 5 m and CF3 stays constant while L1 grows; beyond, it leaves through the sides
and L3 shrinks. The total peaks at the corner-to-corner piece, which has length on both axes.
```

```{figure} images/wells/well_index_example.png
:alt: Pipeline from traced pieces to connection factors, and the CFs of a deviated well in a layered grid
:width: 100%

Figure 6. (a) The steps from traced pieces to records. (b) A deviated well in a 40 × 3 × 20 `StructReservoir` with
layered permeability (kz = 0.1 kx), its three completions and its connection cells. (c) The CF of each connection,
from `build_well_geometry()`, over the MD range of its pieces. Along the build section the pieces are short and
mostly vertical in 5 m layers, so the CFs are small; in the horizontal section a cell holds 25 m of well, with a CF
proportional to the layer's permeability; completion 2 is lowered by its skin of 3; the shut completion 3 has WI 0
and keeps its CF in `cf_open` (hatched).
```

- Parallelism: the CFs are computed with NumPy, vectorized over all completion groups of a well, and are not
  threaded. Their cost is small next to the trace, which is the parallel part.
- QA: `g.connections` holds per record `L` (the lengths along the cell axes of its open pieces), `kh`, `r0` (the
  largest over its groups), `n_clamped` (radii raised to 1.1·r_w), `rw`, `skin`, `R`, `D` and `k`, so that a CF can
  be recomputed by hand. `g.stats['n_clamped']` and `n_zero_cf` count clamped radii and perforated cells without
  permeability across the well.

### Support per mesh family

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

### Radial grids along curved trajectories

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

### Known limitations

- The mixture density of a record's head is the product of the interpolated saturations and densities. In an OBL
  hypercube where a phase appears, whose density is 0 at the vertices without it, it is lower than the mixture
  density, by up to a half in a hypercube between two single-phase states.
- The phases of an EPM well segregate along its chain links, a head per phase between nodes: a stopped multiphase
  well whose nodes lie on a sloping path can need more Newton iterations than with `node_depth='cell'`, whose nodes
  are level within a layer.
- Well links conduct heat through the rock of the cell only; fluid conduction acts between reservoir cells.
- The engine limits E1-E6 of the support table.
- No BHP datum above the grid for EPM wells: use a datum inside the grid or a DFM well, or post-process the BHP.
- `connected_well_segments` (`conn_mesh.connect_segments`) checks only the indices given for EPM trajectory wells
  (their body blocks); the index of a well built with `add_well()` past its bottom block reaches the next well,
  possibly a trajectory well's head.
- The projection CF treats each piece in its cell. In isotropic cubic cells, a grid-consistent numerical WI of a
  slanted well (Aavatsmark and Klausen, 2003) is 0.86 to 1.04 times it, depending on the well's direction and on
  where it crosses the cells (1.00 for a vertical well through cell centres). open-DARTS has no numerical WI.
