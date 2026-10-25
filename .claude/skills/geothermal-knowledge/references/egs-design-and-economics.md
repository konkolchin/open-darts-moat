# EGS design levers, heat extraction and economics

Tables behind the rules of SKILL.md.

## Heat extraction and power

| Item | Formula or rule | Magnitude |
|---|---|---|
| Conductive layer | delta ~ sqrt(alpha t), alpha = lambda / (rho c) of the rock [identity] | granite (2.9 W/m/K, 2.3 MJ/m3/K): 1.3e-6 m2/s, 2 m after a month, 35 m after 30 years [identity] |
| Isolated fractures | time to a given drawdown ~ (lambda A / (rho_w c_w Q))^2 / alpha, A the heat-exchange area, Q the rate [identity] | doubling the area per unit rate quadruples it; many fractures beat one [published: Gringarten et al. 1975] |
| Interacting fractures | once delta reaches half the spacing the rock between fractures is mined as a volume V, cooled through in (rho c) V / (rho_w c_w Q) [identity] | about 70 m spacing over 30 years in granite [identity] |
| Fracture flow | transmissivity ~ aperture^3 (cubic law) [identity] | a lognormal stage-aperture spread sigma_ln 0.25 is sigma_ln 0.75 in transmissivity [identity] |
| Binary (ORC) plant | eta = f (1 - T0 / Tm), Tm the log mean of production and injection temperature (K), T0 the sink, (1 - T0 / Tm) the Lorenz limit [identity] | f about 0.4 to 0.5 [practice]: eta 10 to 13 % at 150 to 220 C with 60 C injection and a 15 C sink at f = 0.45 [identity] |
| Pump work | W = Q dp / eta_p [identity] | 0.1 m3/s against 5 MPa at eta_p 0.75: 0.67 MW [identity] |
| Thermosiphon | dp = g integral (rho_inj - rho_prod) dz over the well columns [identity] | several times larger for CO2 than for water and growing with depth [practice] |
| CO2 direct turbine | expansion from the production wellhead to the condensing pressure, the condensate pumped to the injection wellhead [identity] | no turbine work from a wellhead below the condensing pressure [identity] |

## Design levers

| Lever | Physics | What to expect [practice] |
|---|---|---|
| Depth | temperature rises with the gradient, well cost faster than linearly [published: Lukawski et al. 2014]; bounded by the completion and pump rating | LCOE falls while the temperature gain outpaces the well cost; test the deepest allowed level |
| Rate | power rises, then drawdown and pump work win | an interior optimum, to be bracketed at each depth |
| Lateral length (stages at fixed spacing) | fracture area against the measured depth of two wells | flat near the optimum, so cost decides a tie |
| Stage spacing | area per metre of lateral ~ 1 / spacing; neighbouring fractures share rock below 2 delta [identity] | closer stages pay until their cooled layers merge |
| Well spacing | connected fractures (those reaching both wells) against early breakthrough | an interior optimum set by the fracture half-length |
| Working fluid | CO2: thermosiphon, direct turbine, wider wells; water: binary plant and pumps [published: Brown 2000; Pruess 2006] | compare the best design of each fluid, not one rate of each |
| Injection temperature | warmer injection takes less heat per kg but cools less rock [identity] | less cooling also lowers the thermal stress change |
| Propping, fracture shape | proppant spreads the flow; Shmin close to Sv can flatten the fractures | site scenarios, not decisions |

## Cost items

LCOE = (C0 + sum_y d_y (OM_y + M_y)) / sum_y d_y E_y with d_y = (1 + r)^-y, C0 the initial capital,
OM_y operation and maintenance, M_y make-up wells, E_y net electricity in year y [identity]; sum_y
d_y = 12.41 at r = 7 % over 30 years [identity].

| Item | Scales with | Published |
|---|---|---|
| Wells | measured depth (vertical, build, lateral) and bore | cost grows faster than linearly with depth and falls with repetition in a field [published: Lukawski et al. 2014]; Fervo's horizontal wells at Cape Station fell from $9.4M to $4.8M over the first four [published: Fervo Energy 2024]; the wellfield is 60 % or more of the capital of lower-grade EGS [published: Tester et al. 2006] |
| Stimulation | stages | |
| Plant, surface, other | net power, per kW | |
| Operation and maintenance | a share of the capital per year | |
| Make-up wells | thermal decline | a new doublet costs about the initial wellfield [practice] |
