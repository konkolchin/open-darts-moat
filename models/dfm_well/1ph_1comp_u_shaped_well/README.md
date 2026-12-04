
# Geothermal heat extraction from a closed-loop U-shaped well with H$_2$O as working fluid

This example demonstrates geothermal heat extraction from a closed-loop
U-shaped well using liquid water as the working fluid. Cold water flows down
one leg, absorbs heat from the surrounding formation through the completion,
and returns to the surface through the ascending leg. The simulation follows
the transient pressure and temperature response of the well and the cooling of
the surrounding domain, without exchanging fluid with the formation.

The CPU test suite runs a 600-second model regression test. Running `main.py`
executes the full 20-year scenario with the reporting schedule described below.

The model represents the well as a single, continuous drift-flux model (DFM)
pipe with vertical descending and ascending legs joined to a horizontal
section by smooth, finite-radius turns. It demonstrates a standalone DFM well
along a trajectory with non-monotonic depth, built with `darts.wells`, and its
heat exchange with a trajectory-following completion and formation grid.
Pure-water properties are evaluated with the IAPWS formulation using pressure
and temperature as primary variables.

Liquid water is initially present in the well and throughout the radial grid.
A standard C++ liquid-phase mass-rate control injects water into segment 0 at
an injection temperature of 283.15 K. Its target increases linearly from zero
to 30 kg/s (`2,592,000 kg/day`) during the first 30 seconds and then remains
constant. The ramp changes the C++ control target; no Python source term is used.
The last segment has a volume of `1e20 m3`, so its pressure changes negligibly
and it acts as an approximate constant-pressure producer boundary during the
20-year simulation. Flow into that segment is the produced flow; the model
does not remove fluid from the large boundary volume.

The well has no reservoir perforations. Every DFM segment except segment 0 has
one heat-only connection (a well record with zero well index) to the innermost
cell of a trajectory-following radial grid. Segment 0 is excluded because its
equations are replaced by the well control. Each grid cell represents
a complete 360-degree annulus, so temperature and material properties are
assumed uniform around the well circumference. The radial grid therefore has
one simulation cell per radial layer per well segment.

Water flows directly inside the casing, whose inner diameter is 177.413 mm.
The radial completion grid starts at the inner casing surface and contains:

- 9.9195 mm of casing, represented by three radial cells;
- 23.3045 mm of cement, represented by three radial cells;
- near-well formation extending to a radius of 50 m.

Casing uses a thermal conductivity of 48 W/(m K) and volumetric heat capacity
of 3920 kJ/(m3 K). Cement and formation use 3 W/(m K) and 5250 kJ/(m3 K).
The radial grid contains 80 cells: three casing cells, three cement cells, and
74 formation cells. Its angular
subdivision into 12 sectors is only used to render the annular cells in the VTK
output; it does not introduce circumferential heat flow or additional unknowns.

Each outermost radial cell has a volume of `1e20 m3`, so its pressure and
temperature remain approximately at their initial values. This represents a
fixed far-field state at the outer radial boundary; the axial end layers keep
their geometric volumes.

The initial well temperature is 298.15 K at the first segment centroid,
with a gradient of 0.025 K/m. Each radial column starts at the temperature
of the corresponding well segment. The example has no perforations, and the
radial envelope is hydraulically passive with permeabilities of `1e-10 mD`.
Pressure is still required by the thermal engine. The radial grid therefore
uses its own hydrostatic profile starting at 200 bar, while the well uses a
profile starting at 10 bar. Both pressures are specified at the first segment
centroid. Both initializers use `pipe_head_position=0` with
`pipe_head_position_type="segment_idx"`.
Cooling contracts the nearly trapped pore water, causing its pressure to
decline. The higher radial-grid reference pressure provides headroom for
this decline at 1000 m depth to  maintain single-phase liquid conditions;
it does not impose a pressure on the flowing well.
Reservoir VTU files and well VTP files are written at every report time
through 20 years. Reports are dense during the first day, followed by reports
at 7, 30, 90, 180, and 365 days, and annually thereafter. The `tang_2019`
all-inclination drift-flux closure is used
because the ascending leg contains connections with inclination angles greater
than 90 degrees.

## Trajectory

![U-shaped well trajectory, dimensions, and flow direction](trajectory.svg)

The sketch uses the same horizontal and vertical scale. Arrows indicate flow
from the injection wellhead to the production wellhead.

The wellheads are 500 m apart at zero depth. Each vertical leg extends to
850 m depth. Two tangent quarter-circle turns with a radius of 150 m connect
the legs to a 200 m horizontal section at 1000 m depth. The model computes
this path from its survey (inclination 0, 90 and 180 degrees at the ends of the
legs and turns, azimuth towards the second wellhead) by minimum curvature,
which follows the turns exactly. Its measured depth (MD) of
1900 + 150π ≈ 2371.239 m is divided into 60 equal-MD pipe segments.

## Construction

`model.py` builds the well and its radial grid from one trajectory
(`u_shaped_trajectory`):

1. `Trajectory.from_survey` places survey stations at the faces and mid-MDs of
   the segments, so these points lie exactly on the turns.
2. `TrajectoryRadialReservoir` sweeps the radial grid through the face points.
   Each radial column spans one well segment. Its cells use the segment's MD
   length (`axial_lengths`) and the depth at its mid-MD (`depths`). A chord
   between two face points is up to 0.114 m shorter than the arc it spans, and
   its midpoint lies up to 1.30 m from the arc.
3. `build_well_geometry` with `completions=[]`, `model="dfm"` and
   `thermal=True` places each DFM segment node at the depth of its radial
   column. It adds a heat-only connection from each segment except segment 0
   to the innermost casing cell in that column. The borehole diameter equals
   the casing inner diameter. The radial grid accounts for the casing and
   cement thermal resistance. The thermal well index is 2πL/ln(r_c/R0), with L
   the segment's MD length, R0 the casing inner radius and r_c the radius of
   the innermost cell center.
4. The last segment's volume is set to `1e20 m3`, and `write_well` creates the
   well.

`u_shaped_trajectory.txt` samples the same path every degree on the turns,
with measured depth as cumulative chord length. The `darts.wells` tests use
it as a regression input.

Connection inclinations follow the change in vertical depth between segment
nodes, consistently with hydrostatic initialization. The pipe model uses a
one-dimensional momentum balance and has no separate bend-loss correlation.
The surrounding grid retains its local axisymmetric approximation, with one
complete annulus per radial layer and pipe segment.

## Analysis

Running `main.py` automatically writes PNG figures to
`output/analysis/`:

- `wellhead_time_series`: production and injection temperatures, wellhead pressures, and
  circulation pressure difference over the simulated years.
- `wellhead_time_series_startup`: the same quantities during the first 24 hours,
  using a logarithmic time axis to resolve the injection ramp and early thermal
  response.
- `well_profiles`: temperature, pressure, and temperature change along measured
  depth at selected report times.
- `final_well_temp_profile`: the final water temperature along the well path.
- `radial_temp_profiles`: radial completion/formation temperature profiles on
  the descending leg, at maximum depth, and on the ascending leg.
- `formation_cooling`: cooling relative to the initial state versus radius
  and measured depth at approximately years 1, 5, and 20.

Production temperature is sampled in the last physical flowing segment,
immediately upstream of the artificial receiving cell. The receiving cell's
nearly fixed temperature is not used as the production temperature. Inlet
pressure is sampled in the controlled wellhead segment, and the circulation
pressure difference is relative to the receiving cell's pressure.

The plotting script reads accepted-step well pressures and temperatures from
`well_data.h5`, and report-time formation temperatures from
`reservoir_solution.h5`. Output times and reservoir cell-center depths (at the
chord midpoints) also come from HDF5. At the end of a simulation,
`plot_results(model)` takes the geometry and initial well state directly from
the model object.
Temperature changes and circulation pressure differences are calculated while
plotting rather than recorded during simulation.

The PNG figures are generated automatically at the end of the run. To recreate them
without rerunning the simulation, use:

```bash
python plot_results.py
```

Standalone replotting takes measured depth from the model's trajectory
(`u_shaped_trajectory` in `model.py`) for the saved number of segments. It
reads the initial well VTP for trajectory and initial state, and the initial
reservoir VTU for radial boundaries. The model's trajectory must match the
saved simulation; this is checked against the VTP coordinates.

The default output directory is resolved relative to `plot_results.py`, so the
command works from other working directories too. A different simulation output
directory, or its analysis directory, can be supplied as a positional
argument.

The outer radial boundary is fixed near its initial temperature at a radius
of 50 m. Once cooling reaches this boundary, heat supply from the imposed
far-field state can influence the predicted long-term output. The radial
temperature and cooling plots expose this influence. A field-scale 20-year
forecast requires checking sensitivity to the radial domain size and its
boundary condition; extending the runtime alone does not establish it.
