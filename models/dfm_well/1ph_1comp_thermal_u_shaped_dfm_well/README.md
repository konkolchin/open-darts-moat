# Non-isothermal U-shaped DFM well

This example models a single, continuous DFM pipe with a descending leg, a
horizontal section, and an ascending leg. It uses the one-component thermal CO2
physics from `1ph_1comp_thermal_dfm_well_vs_olga`.

Injection is applied to segment 0 with `RampUpRate` and `set_rhs_flux`.
The last segment has a volume of `1e20 m3`, so its pressure changes negligibly over
the short example run and it acts as an approximate constant-pressure producer
boundary. Flow into that segment is the produced flow; the model does not
remove fluid from the large boundary volume.

The well has no reservoir perforations. Every DFM segment has one numerical
lateral heat-transfer connection to the innermost cell of a
trajectory-following radial grid. Each grid cell represents a complete
360-degree annulus, so temperature and material properties are assumed uniform
around the well circumference. The radial grid therefore has one simulation
cell per radial layer per well segment.

The completion dimensions and properties follow
- 6.4515 mm of tubing, represented by three radial cells;
- 32.255 mm of completion brine, represented by five radial cells;
- 9.9195 mm of casing, represented by three radial cells;
- 23.3045 mm of cement, represented by three radial cells;
- near-well formation extending to a radius of 10 m.

Tubing and casing use a thermal conductivity of 48 W/(m K) and volumetric heat
capacity of 3920 kJ/(m3 K). Completion brine uses 0.56 W/(m K) and
3850 kJ/(m3 K). Cement retains the formation thermal properties: 3 W/(m K) and
5250 kJ/(m3 K). The radial grid contains 60 cells in total. Its angular
subdivision into 12 sectors is only used to render the annular cells in the VTK
output; it does not introduce circumferential heat flow or additional unknowns.

The temperature in each radial column is initialized from the corresponding
well segment. Because this standalone example has no perforations, the radial
envelope is hydraulically passive: all its permeabilities are `1e-10 mD`.
Pressure is still a required state of the thermal-compositional engine, so each
radial column is initialized from its corresponding well segment. Reservoir
VTU files and well VTP files are written at every report time. The `tang_2019`
all-inclination drift-flux closure is used because the ascending leg contains
connections with inclination angles greater than 90 degrees.

## Sharp-elbow limitation

The current pipe model solves a scalar, one-dimensional momentum equation at
each connection. At a sharp change in direction, the connection inclination is
the arithmetic average of the two neighboring segment inclinations. Therefore,
the two 90-degree corners in this example are evaluated at 45 and 135 degrees,
respectively. This approximation affects the local gravity projection and the
inclination-dependent drift-flux closure.

The model does not include the vector momentum change, reaction force, bend
radius, or a local elbow-loss term such as `K rho v |v| / 2`. Consequently, this
example demonstrates continuous flow through a U-shaped pipe, but it should not
be used to predict pressure loss across sharp elbows without further model
development. For hydraulic studies sensitive to conditions near a bend, use a
smooth trajectory represented by several survey points and sufficient pipe
segments. A dedicated bend-loss term and a gravity projection based on the
actual elevation change between neighboring segment centroids should be added
when sharp elbows must be represented explicitly.

The trajectory-following radial grid uses the same local axisymmetric
approximation at an elbow: adjacent annular columns are connected along the
well path, but a sharp bend is not resolved as a true three-dimensional elbow.
The swept VTK cells use an averaged direction at the corner for visualization.
Use a finite-radius, sufficiently sampled trajectory when local temperatures or
heat fluxes around a bend are important.

## Convergence issues with lateral heat exchange
Now that lateral heat exchange is added to the well, there are convergence issues.
The reason is because of extreme cooling of the cells surrounding the wellhead
due to injection of liquid CO2 into a gas-filled low-pressure well. Please check
it further yourself.
