# Physics selection, fluids, wells, grid and time step

Tables behind the rules of SKILL.md. Values hold at typical reservoir conditions (1 to 3 km depth,
30 to 120 C, 100 to 400 bar) unless stated [practice].

## Formulations

| Formulation | Unknowns per cell | Use when | Neglects or costs |
|---|---|---|---|
| Single-phase, slightly compressible | pressure (and temperature) | pressure build-up and interference, aquifer support, pressure-transient checks | no fronts; adequate for far-field pressure under injection [practice] |
| Black oil | pressure and 2 saturations (or a gas-oil ratio); oil, gas, water pseudo-components with PVT tables (Bo, Bg, Rs, viscosities) | depletion, waterflood, immiscible gas, aquifer drive | no composition change beyond dissolved gas; wrong above the minimum miscibility pressure [practice] |
| Compositional, cubic equation of state (Peng-Robinson 1976; Soave-Redlich-Kwong 1972) | pressure and nc-1 compositions | CO2-EOR and WAG, hydrogen with a cushion gas, condensates, gas mixing | a flash per cell and step; cost grows with the number of components; EOS parameters need tuning to laboratory data [practice] |
| CO2-brine, two phases, 2 or 3 components | pressure, saturation, dissolved CO2 (salt) | CO2 storage: plume, pressure, trapping [practice] | immiscible variants (no dissolution) overstate mobile CO2 past the injection period [identity] |
| Thermal (energy equation added) | temperature or enthalpy | geothermal doublets, hot or cold injection, Joule-Thomson cooling near CO2 wells, hydrates | rock heat capacity and conductivity must be given; over- and underburden exchange matters over decades [practice] |
| Poromechanics (coupled) | displacements | caprock integrity, fault slip, subsidence | an order of magnitude more cost; in studies replaced by pressure proxies (caps, build-up limits) [practice] |

## Fluid facts

| Fluid | Density | Viscosity | Notes |
|---|---|---|---|
| CO2 | 500 to 800 kg/m3 [published: Span and Wagner 1996] | 0.03 to 0.08 mPa s [published: Fenghour et al. 1998] | critical point 31 C, 73.8 bar [published: Span and Wagner 1996]; solubility in pure water 0.8 to 1.5 mol/kg at 100 to 300 bar and 40 to 100 C, about 20 % lower at 1 molal NaCl and about half at 4 molal [published: Duan and Sun 2003; Spycher et al. 2003]; dissolved CO2 raises brine density by about 1 % [practice] |
| Brine | 1,000 to 1,150 kg/m3 for 0 to 200 g/L salt | 0.3 to 1 mPa s (water: 0.8 at 30 C, 0.35 at 80 C) | compressibility about 4.5e-5 1/bar; pressure- and temperature-dependent properties from IAPWS-IF97 for thermal runs [practice] |
| Hydrogen | 7 to 8 kg/m3 at 100 bar, 40 C | about 0.009 mPa s | viscosity ratio 30 to 80 against brine; solubility about 1e-3 mole fraction; cushion gas (N2, CH4, CO2) mixing sets the withdrawn purity [practice]; cyclic operation needs hysteresis (Land trapping, Killough scanning curves) [published: Land 1968; Killough 1976] |
| Methane | 60 to 200 kg/m3 | 0.012 to 0.03 mPa s | the usual cushion gas and the gas-storage reference [practice] |
| Oil | 700 to 900 kg/m3 at reservoir conditions | 0.3 to 10 mPa s (light to medium) | formation volume factor 1.1 to 1.6; the solution gas-oil ratio sets the bubble point; miscibility with CO2 above the minimum miscibility pressure from a slim-tube test or an EOS tuned to it [practice] |

Thermal front in a layer (piston displacement, no conduction): v_T = v_pore * phi*c_w / (phi*c_w +
(1-phi)*c_r) [identity], volumetric heat capacities c_w = 4.2 MJ/m3/K (water) and c_r = 2.0 to 2.4
MJ/m3/K (sandstone, limestone) [practice]; at phi = 0.2 the front moves at 0.30 to 0.34 of the pore
velocity [identity]. Doublet in an infinite confined layer of thickness h at spacing L and rate Q,
no regional flow: hydraulic breakthrough along the direct streamline t = (pi/3) phi h L^2 / Q,
thermal breakthrough t_T = t / 0.32 at phi = 0.2 [identity] (the case of Gringarten and Sauty 1975
without heat exchange with the confining layers; conduction from them delays breakthrough, by about
8 % at 1,600 m spacing (94 against about 102 years) in one published check
[published: Wallmeier et al. 2025]); for h = 50 m, L = 1,000 m, phi = 0.2, Q = 8,400 m3/day: 3.4
and 10.6 years [identity]. Lauwerier (1955) gives the temperature with conduction into the
confining layers.

Trapping of CO2 by time scale: structural (immediate; holds while the capillary pressure of the CO2
column, about 0.05 bar per metre of column at a density contrast of 500 kg/m3, stays below the
seal's entry pressure) [identity], residual (years; residual gas saturation 0.1 to 0.35 by Land's
model, needs hysteresis), dissolution (decades; of the order of a few percent of the injected mass
per decade before convective fingers form, faster after), mineral (centuries) [practice]. A
reported trapped fraction depends on which mechanisms the formulation carries [identity].

Exact solutions and community references for cross-checks: Buckley-Leverett (1942) one-dimensional
two-phase displacement (the shock from the tangent to the fractional-flow curve); Theis (1935)
line-source pressure transient; Lauwerier (1955) hot or cold injection into a layer; Gringarten and
Sauty (1975) doublet breakthrough; Terzaghi one-dimensional consolidation for poromechanics; the SPE
comparative solution projects (SPE1 Odeh 1981, SPE10 Christie and Blunt 2001, SPE11 Nordbotten et
al. 2024). Cross-simulator agreement on single cases: on one same-deck waterflood three simulators
agreed within 0.2 to 2 bar in well pressures and 0.1 % in field cumulatives [local: Egg]; on one
20-year field case cumulatives differed by 2 to 12 %, 30 to 40 % of it from the injector-mobility
convention below [local: OLYMPUS]; a difference above a few percent is traced to a named convention
before the model passes Q2 [provisional].

## Wells

| Item | Rule |
|---|---|
| Well index | WI = 2 pi k h / (ln(r_e / r_w) + s) with k = sqrt(kx ky); r_e = 0.2 dx for isotropic square cells; anisotropic: r_e = 0.28 sqrt(sqrt(ky/kx) dx^2 + sqrt(kx/ky) dy^2) / ((ky/kx)^0.25 + (kx/ky)^0.25) [published: Peaceman 1978; Peaceman 1983] |
| Controls | one primary control per well and period (volume rate at surface or reservoir conditions, mass rate, or bottom-hole pressure) plus limits (pressure cap or floor, rate ceiling); the simulator switches to the limit at the step in which it binds and back when it frees [identity] |
| Observable | rate control: pressure is the datum; pressure control: rate is the datum; the control itself is never a datum; a well switched to its limit observes the other quantity from then on [identity] |
| Injector cap | injection pressure at most 90 % of the fracture pressure (40 CFR 146.88(a), US Class VI) [published: US EPA 2010], taken as the bottom-hole pressure at the top perforation against the fracture pressure there [practice]; fracture gradient 0.15 to 0.20 bar/m (0.65 to 0.9 psi/ft) [practice], 0.17 when unknown [provisional]; hydrostatic 0.10 to 0.11 bar/m [practice]; the cap moves with the depth of a relocated well [identity] |
| Producer limits | pressure floor above the bubble point when free gas must be avoided; liquid-rate ceiling from facilities; temperature floor for geothermal (for example 350 K); gas or CO2 production ceiling for EOR; a shut-in rule when a ceiling is exceeded [practice] |
| Injectivity convention | mobility of the injected fluid in the well block (one convention) against total mobility of the perforated cell (another); they differ by the mobility ratio [identity], several times on one case for a water injector in an oil zone [local: OLYMPUS] |
| Rate linearity | far from the well the build-up is proportional to the rate and additive over wells (superposition) [practice]; within 6 to 8 % on one CO2 case and additive over two wells within 1 to 5 %; not for the bottom-hole pressure (15 % off) nor near the well after a rate decrease (12 to 17 %) [local: Johansen box], where two-phase effects break it [practice] |

## Grid, initialization and time step

| Item | Rule |
|---|---|
| Vertical resolution | plumes under a seal: top layers a few metres thick where plume thickness or area is a result; thermal fronts and gravity tongues: at least 5 to 10 cells over the layer thickness [practice] |
| Lateral resolution | at least 20 cells between an injector and a producer whose breakthrough is a result; first-order upwinding smears a front over 3 to 5 cells [practice] |
| Convergence check | refine once by a factor of 2 in the direction that matters; accept when the quantity of interest moves by less than the tolerance of the claim [practice] |
| Faults | transmissibility multipliers 1e-3 to 1 on the fault faces; non-neighbour connections across throws; a fixed mask of fault-adjacent cells for constraints that does not move with the wells [practice] |
| Initial state | hydrostatic pressure with capillary-gravity contacts per equilibration region [identity]; test: with every well shut, no cell pressure moves by more than 0.1 bar and no saturation by more than 0.01 over the horizon [provisional] |
| Boundary | closed, a pore-volume multiplier on the edge cells (30 to 1,000 stands in for an aquifer [provisional]) or an analytic aquifer; declared, because it sets the far-field pressure support and enters the mass balance [identity] |
| Time step | first step 0.001 to 1 day after a control change [practice]; growth factor at most 2 [provisional] (simulator defaults 1.5 to 3); maximum step at most the report interval; cut by 2 to 4 on a Newton failure; Newton limit 10 to 20 iterations at a relative tolerance of about 1e-6 [practice] |
| Report grid | at most a year and at most a tenth of the horizon [provisional]; finer where an output constraint is checked [provisional] (a study tests outputs at report times only; the simulator enforces well limits at every step) [identity]; identical for every member and candidate [practice] |
| Mass balance | relative error of the order of the Newton tolerance [practice] (1e-6 gave about 1e-6 and 1e-3 about 1e-3 on one case [local: Johansen box]); gate at 1e-4 [provisional] |
