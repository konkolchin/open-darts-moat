# Coupled surface pipelines, wells, and aquifer for geothermal energy recovery

Run `main.py` without arguments, including from an IDE, for **40 years (14600 days)**.

## Flow path and controls

`30 kg/s inlet → 1-km line (booster disabled) → 2-km injector → aquifer →
2-km producer with ESP → 1-km surface line → 5-bar absolute outlet`

- `INLET`: 1,000 m, 10 cells; liquid mass-rate injection control at 30 kg/s
  (2,592,000 kg/day), 283.15 K. The rate is prescribed from startup.
- Booster location: 100 m upstream of the injector wellhead, on interface 8
  of `INLET`. **Disabled** by `surface_booster_enabled = False`; this is a
  passive pipe connection. The producer's ESP remains enabled.
- `INJECTOR`: 41 cells of 50 m, downward orientation. The top and bottom
  centroids are at 0 and 2000 m; the bottom 50-m cell is
  open to the aquifer, using a Peaceman connection with zero skin.
- `PRODUCER`: 41 cells of 50 m, oriented from bottom to surface so its pump
  operates in the forward direction. Its bottom centroid is at 2000 m and its
  top centroid is at 0 m. Its open-hole interval is 1975–2025 m.
  The ESP is at 1525 m depth (interface 9). The producer is exactly 1000 m
  horizontally from the injector.
- `OUTLET`: 1,000 m, 10 cells. Its index 0 is the remote outlet; production
  flows toward decreasing indices. A 5-bar absolute production pressure
  control sets the outlet pressure while allowing production rate to respond
  to aquifer drawdown, friction and pump performance. It avoids a fixed
  production rate that would overconstrain the hydraulic system.

All pipes have 0.177413-m ID and 2.5e-5-m roughness, matching the U-shaped
example. Each well spans 2000 m between its end-cell centroids. Its 41 × 50 m
storage cells occupy 2050 m in total, with faces at -25 and 2025 m; the top
cell is centered at surface. Equal-area DFM network links connect adjacent
component endpoints with 50-m center-to-center distances, from the adjacent
surface-line cell centroid to the wellhead centroid at surface.
No extra storage volume is introduced at those links.

## Pumps

The fixed-speed pumps use **synthetic design curves**, not manufacturer
data. Their common actual volume-rate curve points are `[0, 0.03, 0.08, 0.15]` m3/s,
with efficiencies `[0.55, 0.80, 0.72, 0.50]`, at 3000 rpm. Both pump configurations use Suter interpolation with a rated flow of 0.03 m3/s. Head and torque-equivalent power are interpolated in Suter coordinates; efficiency defines power at the supplied curve points rather than being interpolated separately.

| Pump | Head at the four flow curve points [m] |
| --- | --- |
| Surface booster | 250, 200, 80, 0 |
| Submersible producer pump | 450, 350, 140, 0 |

The surface curve is retained as configuration for possible re-enabling;
no surface pump is attached while `surface_booster_enabled` is false.

At approximately 30 kg/s, the disabled booster's design curve would supply
about 200 m of water head. With the booster disabled, the inlet pressure
supplies the required head for the line and downstream losses. The inlet
pressure adjusts to satisfy the imposed mass rate; pump head is not an
independent pressure boundary. ESP flow is determined by the coupled solution.
Curves cover startup down to zero flow; extrapolation and reverse pump flow
are rejected. Native pump work enters the discharge cell's energy balance.
There is no pump-speed controller, cavitation/NPSH model or check-valve model.

## Aquifer and thermal completion

The homogeneous aquifer is 3050 × 2050 × 50 m, discretized into
61 × 41 × 1 cells (50 × 50 × 50 m). It extends from 1975 to 2025 m, with
cell centroids at 2000 m matching both perforated well cells. Porosity is 0.21,
isotropic permeability 100 mD, rock conductivity 3 W/(m K), and rock heat
capacity 5250 kJ/(m3 K). The 200 cells along the four lateral boundaries each
have pore volume 1e20 m3 (bulk volume 1e20 / 0.21 m3), approximating far-field
pressure and temperature storage. Interior cells retain their geometric volumes.
The single vertical layer has no enlarged top or bottom boundary.
The inlet is rate-controlled and the producer outlet is pressure-controlled,
so the aquifer pressure and production rate evolve together.

Water uses the same thermal PT IAPWS flash, density, enthalpy, Mao–Duan
viscosity, relative permeabilities, conductivity and surface-tension models as
`../1ph_1comp_u_shaped_well`. Native pipes use the configured OBL property
interpolator. Initial fluid pressure is hydrostatic from 10 bar at surface;
initial temperature is 298.15 K + 0.025 K/m depth. The intended operating phase
is liquid water; the two-phase-capable physics is retained to detect departures
from that regime, and the pumps reject non-liquid operating states.

Lateral heat exchange for the wells uses the reference example's **actual completion builder**,
loaded from its `completion.py`: 80 radial cells out to 50 m, including the same
three casing cells (9.9195-mm total thickness), three cement cells (23.3045 mm),
porosities, negligible hydraulic permeabilities and material thermal properties.
The casing conductivity is 48 W/(m K) and heat capacity 3920 kJ/(m3 K); cement
and formation use 3 W/(m K) and 5250 kJ/(m3 K). Radial well-to-wall heat exchange
uses the same logarithmic geometric approximation. Outer radial-cell volumes
are 1e20 m3 as in the reference, approximating undisturbed far-field temperature.

Each pipe has an independent swept radial thermal envelope. The surface lines
retain the same three steel cells (9.9195-mm total wall thickness), followed
directly by 77 geometrically growing **AIR** cells out to 50 m. Every AIR cell
uses porosity 1e-10 and radial/axial permeability 1e-10 mD. Its rock conductivity
is 0.02551 W/(m K), stored as 0.02551 * 86.4 kJ/(m day K), and rock volumetric
heat capacity is 1.184 * 1007 / 1000 = 1.192288 kJ/(m3 K). These constant air
properties are for 25 degC and 1 atm
([Cengel Table A-9](https://www.me.psu.edu/cimbala/me320/Links/Table_A_9_CC_Properties_of_Air.pdf)).
AIR is a thermal material in the rock fields; the negligible pore fluid still
uses the existing water physics. The envelope models conduction at ambient
temperature, without convection, radiation or weather forcing. Cased well envelopes stop at
1975 m; open-hole aquifer intervals have no duplicate formation envelope.
The completion envelopes have no hydraulic connection to the aquifer or pipe.
Their dummy fluid starts hydrostatic from a separate 400-bar surface reference
to provide pressure headroom during cooling. This applies to casing, cement
and the surrounding well formation; surface envelopes instead use steel/AIR.
The physical aquifer/pipe hydraulic state uses the 10-bar reference instead.
Controlled inlet/outlet cells have no lateral heat connection because their
energy equations are replaced by boundary controls.

## Running and output

From this directory, with a compatible open-DARTS build installed:

```text
python main.py
```

Reports cover startup, the first day, week/month milestones, and yearly times
through year 40. The timestep cap grows from seconds to half a day, then
increases to one day at year 20. Convergence still determines accepted timestep
sizes. Output goes to `output/`, including
`run.log`, HDF5 states and well histories, pipe VTPs, and separate aquifer and
completion-envelope VTK subfolders. Network-link VTK/replay is not available.
`pump_performance.csv` stores flow, pressure rise and fluid power for both
pumps at each report. Pipe VTPs are sliced explicitly by each pipe's block IDs.
Reservoir/completion VTK and pipe VTP fields use the matching names `pressure`
and `temperature`, without unit suffixes. Values remain in bar and Kelvin.
Generic structured-array plotting/xarray helpers do not represent the merged
mesh; use the VTK subfolders or HDF5 with its component block slices.

Inspect the completed run's convergence, pressures,
temperatures, phase saturations, production rate and pump operating points.

Supply `--output` to choose another output location.

The CPU test suite includes both `model.py` and `main.py`. Both use the default
two-minute duration configured in `model.py`. Model regression checks compare
reservoir and pipe states and solver iteration counts against the platform
reference in `ref/`; the main-script check also compares well time series.

Run `python main.py` or `python main.py --40-years` to simulate 40 years.

The horizontal swept thermal envelopes legitimately have constant vertical
depth. Their axial `nz` count follows the horizontal pipe, not vertical layers.
Only that specific structured-grid warning is filtered while constructing
verified horizontal envelopes. Other warnings are unaffected.
