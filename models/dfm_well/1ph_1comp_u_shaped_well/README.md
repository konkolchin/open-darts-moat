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

The well starts at the ambient temperature, 298.15 K at the surface rising by
0.025 K/m, and each radial column at the temperature of the corresponding well
segment. Because this standalone example has no perforations, the radial
envelope is hydraulically passive: all its permeabilities are `1e-10 mD`.
Pressure is still required by the thermal engine. The radial grid therefore
uses its own hydrostatic profile starting at 200 bar, while the well uses a
profile starting at 10 bar. All profiles start at the surface, so the initial
state does not depend on the number of segments. Cooling contracts the nearly
trapped pore water, causing its pressure to decline. The higher radial-grid
reference pressure provides headroom for this decline at 1000 m depth to
maintain single-phase liquid conditions; it does not impose a pressure on the
flowing well.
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
   The annuli of each segment take its MD length as axial length
   (`axial_lengths`) and the depth at its mid-MD (`depths`). A chord between two
   face points is up to 0.114 m shorter than the arc it spans, and its midpoint
   lies up to 1.30 m from the arc.
3. `build_well_geometry` with `completions=[]`, `model="dfm"` and
   `thermal=True` makes one DFM segment per annulus, with its node at the
   annulus depth, and one heat-only record from each segment except segment 0 to
   its innermost cell. The borehole diameter is the casing inner diameter and
   there is no series thermal resistance, because the radial grid resolves the
   casing and cement: the thermal well index is 2πL/ln(r_c/R0), with L the
   segment's MD length, R0 the casing inner radius and r_c the radius of the
   innermost cell centre.
4. The last segment's volume is set to `1e20 m3`, and `write_well` creates the
   well.

`u_shaped_trajectory.txt` samples the same path every degree on the turns,
with measured depth as cumulative chord length. The model does not use it; the
tests of `darts.wells` read it as a regression input, and `study_validation.py`
builds the earlier construction from it.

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

## Changes from the PETREL-based construction

Earlier versions of this model built the pipe with `PETREL_PipeGeometry` from
`u_shaped_trajectory.txt` (60 equal-MD segments of its 2371.233 m, faces
interpolated on its one-degree chords), swept the radial grid through those
face points with the chord lengths and chord-midpoint depths, placed the
segment nodes at the chord midpoints, added the heat links with
`add_numerical_well_lateral_heat_transfer`, whose `'radial'` coefficient is the
thermal well index above, and started the ambient profiles at the node of
segment 0, 19.76 m deep. At the 600-second regression horizon:

| Quantity | PETREL-based | Present |
|---|---|---|
| Production temperature (last segment upstream of the receiving one) | 309.31599 K | 309.80827 K |
| Inlet minus receiving-segment pressure | 0.891917 bar | 0.877818 bar |
| Conductive heat flow into the well | 1.33909e8 kJ/day | 1.36626e8 kJ/day |
| Time steps, Newton iterations | 63, 142 | 63, 143 |

`study_validation.py` (see Validation) runs the PETREL-based model (`git show
d5e2c5cfc:./model.py`) and a build of the present one whose differences to it
can be switched off; with all of them off, it reproduces the PETREL-based
results to 1.6e-12 relative in every unknown. Switched on one after another,
the differences change the production temperature (mK), the circulation
pressure difference (mbar) and the heat flow into the well (%) at 600 s (CI
lane) / 1 day / 1 year (main lane) by:

| Cause, in the order switched on | Temperature [mK] | Pressure difference [mbar] | Heat flow [%] |
|---|---|---|---|
| Exact turns instead of the one-degree chords: face points move by up to 5.9 mm, the path is 6.0 mm longer | 0.003 / 0.04 / 0.015 | 0.002 / 0.003 / 0.004 | 0.0003 / 0.0008 / 0.0008 |
| Annuli with the segments' MD lengths instead of the chords, up to 0.29 % longer in the turns | -0.004 / 3.41 / 1.31 | -0.002 / -0.059 / -0.019 | 0.050 / 0.068 / 0.070 |
| Annuli at the turn depths of the segment nodes instead of the chord midpoints | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| Segment nodes on the turns instead of the chord midpoints, up to 1.26 m deeper | 0.382 / 0.72 / 0.27 | -0.613 / -0.032 / -0.012 | 0.001 / 0.014 / 0.014 |
| Heat records of `build_well_geometry` instead of the helper's links | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| Ambient profiles started at the surface instead of segment 0's node | 492 / 85 / 32 | -13.5 / -1.63 / -0.82 | 1.98 / 1.68 / 1.68 |
| Total | 492 / 89 / 33 | -14.1 / -1.72 / -0.85 | 2.03 / 1.76 / 1.77 |

- The MD lengths add heat capacity and radial conductance to the annuli of the
  14 turn segments, where the well's thermal index already used the MD length;
  this raises the heat flow.
- The deeper turn nodes start up to 0.031 K warmer (0.025 K/m), with the
  annuli around them, and change the gravity terms of the turn connections;
  of the construction changes, this one makes the 600-second changes of the
  production temperature and the pressure difference.
- The annulus depths change no unknown by more than 3e-10 relative: the
  annuli are hydraulically passive, and their depths enter only the gravity
  and potential-energy terms of the pore water, which stays trapped in its
  cell.
- With the same segments, the builder's heat records and `write_well` give the
  solution of `add_well` with the helper's links, to the last bit.
- The ambient head values (298.15 K, 10 bar and 200 bar) stand for the
  surface. Started there instead of at segment 0's node, the profiles are
  0.494 K warmer at every depth and their pressures 1.9 bar higher. The water
  reaching the outlet in the first minutes comes up from depth 0.49 K warmer
  and lighter, which lowers the pressure difference, and the warmer formation
  supplies about 2 % more heat. Started at segment 0's node, the initial state
  moved with the number of segments; refining the segments takes it to the
  surface-started one.
- Each cause switched on alone changes the results by the same amounts within
  1 %, and within 5 % for the three smallest changes (below 0.005 mK, 0.002
  mbar and 0.002 %).

The construction changes of the first five rows (0.38 / 4.2 / 1.6 mK and
0.051 / 0.083 / 0.085 % together) are far below the discretization error of
the 60-segment model and below its time-step error: halving the segment length
changes the production temperature by 724 / 41 / 16 mK and the heat flow by
2.9 / 0.84 / 0.88 %; halving every time step changes them by 9.3 / 4.6 / 1.3 mK
and 0.068 / 0.087 / 0.071 %, which for a first-order scheme is about half the
time-step error at 1 day and 1 year and a third at 600 s (Validation).

## Validation

`study_validation.py` (not part of the test suite) runs the model, refined
builds and the builds above in two lanes: the CI lane runs 600 s with the
model's time steps, as the regression test does, and the main lane runs the
report steps and maximum time steps of `main.py` to one year, giving the
results of `main.py` at 1 day and 1 year. `python study_validation.py --out
DIR --jobs 16` runs every case in both lanes, the smallest time step in the CI
lane only (43 runs), in about 15 minutes, writes them to `DIR` and prints the
tables summarised here; `python study_validation.py run CASE LANE --out DIR`
runs one.

Geometry. At 60, 120 and 240 segments the face points and nodes lie on the
exact path within 1.1e-13 m, so every segment's MD length is its arc length,
and the pipe's segment lengths and node depths equal the annuli's
`axial_lengths` and `depths`, bit for bit. The chord between the face points
of a segment in a turn falls short of its arc, and the chord's midpoint lies
off the arc, by exactly the amounts of a circular arc of radius R = 150 m:

| Segments | MD length s [m] | Chord deficit s - 2R sin(s/2R) [m] | Arc-midpoint offset R(1 - cos(s/2R)) [m] |
|---|---|---|---|
| 60 | 39.521 | 0.11421 | 1.2997 |
| 120 | 19.760 | 0.014285 | 0.32527 |
| 240 | 9.8802 | 0.0017860 | 0.081341 |

Both fall as s^3/(24R^2) and s^2/(8R): by factors of 8.0 and 4.0 per halving.

Convergence. Each refinement changes one input; the initial state is the same
for every number of segments. Segment length (60 / 120 / 240 segments,
observed order in brackets); extrapolated at first order, the 60-segment
production temperature is 1.46 K too high at 600 s and 0.082 and 0.031 K too
low at 1 day and 1 year, its heat flow 6.1 % too high and 1.6 and 1.7 % too
low:

| Horizon | Production temperature [K] | Pressure difference [bar] | Heat flow [1e6 kJ/day] |
|---|---|---|---|
| 600 s | 309.808 / 309.084 / 308.718 (0.98) | 0.87782 / 0.88047 / 0.88177 (1.03) | 136.63 / 132.70 / 130.72 (0.99) |
| 1 day | 288.294 / 288.335 / 288.355 (1.04) | 1.58689 / 1.60248 / 1.61023 (1.01) | 55.228 / 55.694 / 55.921 (1.04) |
| 1 year | 285.091 / 285.107 / 285.115 (1.02) | 1.62682 / 1.64350 / 1.65178 (1.01) | 20.643 / 20.824 / 20.913 (1.02) |

Time steps. The changes from one level to the next, halving the maximum time
step alone (the first step kept at 1 s) or every step (the first one and the
maximum), at 600 s from the CI lane's 10 s down to 1.25 s and 0.625 s, at 1
day and 1 year down to an eighth of `main.py`'s steps, where both give the
same changes (observed orders in brackets):

| Horizon, steps halved | Production temperature [mK] | Pressure difference [mbar] | Heat flow [%] |
|---|---|---|---|
| 600 s, maximum | -8.69, -9.09, -5.89 (-0.06, 0.63) | -0.68, -0.22, +0.059 (1.63, 1.92) | -0.065, -0.058, -0.037 (0.15, 0.66) |
| 600 s, every | -9.30, -9.00, -5.59, -3.07 (0.05, 0.69, 0.86) | -0.64, -0.19, +0.035, +0.014 (1.71, 2.49, 1.35) | -0.068, -0.058, -0.035, -0.019 (0.24, 0.72, 0.87) |
| 1 day | -4.57, -2.29, -1.13 (1.00, 1.02) | +0.062, +0.031, +0.021 (1.00, 0.54) | -0.087, -0.044, -0.022 (1.00, 1.02) |
| 1 year | -1.34, -0.69, -0.35 (0.95, 0.99) | +0.015, +0.013, +0.006 (0.24, 1.00) | -0.071, -0.036, -0.018 (0.95, 0.99) |

Halving the maximum step alone changes the production temperature at 600 s
by -8.69 mK and then by -9.09 mK: the change grows, so the convergence
criterion (successive changes decrease) fails from the model's 10-second CI
step and holds from 5 s down. That step lies outside the asymptotic range
for the production temperature: c + a·h + b·h^2 in the step h reproduces the
changes of the every-step series within 0.12 % (a = 5.3e-3 K/s, b = -2.3e-4
K/s^2) and those of the heat flow within 1 %, and at h = 10 s the second-order
part is -43 % of the first-order one. Halving every step meets the criterion at
600 s, by 3 % at the first level; the pressure difference and the heat flow
meet it under both refinements, and at 1 day and 1 year the production
temperature and the heat flow converge at first order. The fit puts the time-step error at 10 s at 0.030 K and 0.20 % of
the heat flow. Halving only the first step changes the production
temperature by -1.10, -0.52, -0.25 mK (orders 1.08, 1.04) and the pressure
difference by +0.074, +0.037, +0.019 mbar. From 10 s to 0.625 s the pressure
difference changes by 0.78 mbar in all, with a change of sign at the finest
levels. A Newton tolerance of 1e-4 instead of 1e-2 moves none of these values
by more than 5e-7 K and 8e-7 bar.

The survey sagitta (0.01 and 0.001 m) changes no result, to the last bit: the
faces and mid-MDs are survey stations on the exact turns, so the resampling
between them enters neither the segments nor the annuli nor the heat records.

Energy balance. The study balances the well segments between the inlet and
the receiving segment together with the annuli inside the outer ring. In every
step it takes their energy change (fluid internal and potential energy, rock)
from the engine's accumulation terms, and the energy leaving them (advection
and potential energy at the inlet and the outlet, conduction through the
receiving segment's heat link and the outer ring) from the engine's fluxes. In
every run the imbalance is at most 7.8e-8 of the energy entering at the inlet
(the 963 steps of the smallest time step; the model: 1.7e-10 at 600 s, 9.3e-11
at 1 day, 3.1e-13 at 1 year, of 7.6e5, 1.12e8 and 4.10e10 kJ). These terms
make up every step's residual to rounding, and the imbalance equals the sum of
the energy residuals the Newton solver leaves: the discretization conserves
the energy of the well and its envelope. In one year 7.6e3 kJ enter through the
outer ring, 2e-7 of the inlet energy: the cooling has hardly reached the 50 m
boundary.
