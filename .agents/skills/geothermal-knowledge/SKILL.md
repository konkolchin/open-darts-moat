---
name: geothermal-knowledge
description: Software-agnostic knowledge of geothermal systems at any site, above all enhanced geothermal systems (EGS) of horizontal wells and multistage propped fractures, covering heat extraction and drawdown, fracture connectivity, water or CO2 as working fluid, net power, LCOE and its costs, site feasibility, stress, slip tendency and induced seismicity, and a lean design search; read it before designing, running or judging an EGS or geothermal power study, then execute with the tooling skill.
---

# Geothermal and EGS knowledge

This file holds what is true of geothermal and enhanced geothermal systems regardless of software
(levers, costs and power in `references/egs-design-and-economics.md`, stress and seismicity in
`references/stimulation-and-seismicity.md`); running such a study on open-DARTS is the job of the
tooling skills `optimization-open-darts` and, for uncertainty, `ensemble-study-open-darts`; search
statistics are in `optimization-knowledge`, grid, time step, gates and doublets in
`reservoir-simulation-knowledge`.
Labels: [identity], [published: ...], [practice], [local: ...], [provisional] mark the status of
each rule (AGENTS.md of open-darts, Knowledge and tooling skills).

## Core concepts

- In a Fervo-type EGS many propped fractures join two horizontal laterals and the fluid takes up the
  heat the rock conducts to them [practice]; the cooled layer grows as sqrt(alpha t), 2 m after a
  month and 35 m after 30 years in granite [identity]; until the layers of neighbouring fractures
  meet, the time to a given drawdown grows with the square of the fracture area per unit rate
  [identity]: many fractures beat one [published: Gringarten et al. 1975].
- Transmissivity grows with the aperture cubed [identity], so flow concentrates in the most open
  fractures, which cool first; proppant evens aperture and flow [practice] (inflow along the whole
  lateral, no significant thermal short-circuit in a 37-day test [published: Norbeck and Latimer
  2023]). Flow circulates through fractures that reach both wells or connect to others that do, so
  well spacing against fracture half-length sets the connected share [practice].
- Water feeds a binary (ORC) plant and needs pumps [practice]; CO2 can drive a turbine directly, and
  its thermosiphon between the cold and the hot well reduces the pump work [published: Brown 2000];
  its higher mobility extracts heat faster at the same pressure drop [published: Pruess 2006]; it
  needs wider wells for the same pressure loss, and its losses, purchase and storage credits are
  priced or stated as excluded [practice].
- Net power is conversion efficiency times heat minus pump work, the efficiency rising with the
  production temperature [identity]; LCOE, discounted cost over discounted net electricity, is a
  ratio that can prefer a small cheap design to one earning more at a known price [identity]. Wells
  dominate: their cost grows faster than linearly with depth and falls with repetition [published:
  Lukawski et al. 2014; Fervo Energy 2024], 60 % or more of the capital of lower-grade EGS
  [published: Tester et al. 2006]; then come stimulation per stage, plant per kW, O&M, discounting
  and make-up wells [practice].
- Site parameters decide feasibility [practice]: temperature at depth (the basement gradient, not a
  basin mean); the completion and pump rating, about 220 to 230 C, that bounds the depth; the stress
  regime, as hydraulic fractures open against the least principal stress, vertical along SHmax in
  normal and strike-slip regimes (laterals along Shmin), horizontal in a thrust regime that defeats
  the design [published: Zoback 2007]; Shmin, which sets stimulation pressure, injection cap and
  margin to slip; matrix permeability, so low in crystalline rock that the matrix mainly conducts
  heat to the fractures.
- Induced seismicity comes from pressure, cooling, volume change and chemistry [published: Majer et
  al. 2007]; high-pressure stimulation caused the damaging events (Basel, ML 3.4 [published: Haring
  et al. 2008; Deichmann and Giardini 2009]); in balanced circulation cooling can dominate the
  stress change, at about 0.6 MPa per K of in-plane cooling of granite [identity]; the indicators
  are slip tendency [published: Morris et al. 1996], critical fracture area and rock volume
  [practice], and an unmeasured Shmin dominates their uncertainty [practice].

## Decision rules

- Write the problem as `optimization-knowledge` asks [practice]: LCOE minimized with its cost basis
  (market, industry maturity, currency year, discount rate, horizon, availability, O&M, make-up
  wells, exclusions); decisions bounded by the site (depth to the temperature rating, stages or
  lateral length, stage and well spacing, rate, fluid); limits (injection below Shmin or a declared
  cap, a minimum producer wellhead pressure); fracture realizations as scenarios.
- Expect, then test with a few runs [practice]: LCOE falls with depth while temperature outpaces
  well cost, so the optimum often lies on the depth bound; rate has an interior optimum that moves
  with depth and fracture area; lateral length and stage spacing trade fracture area against well
  cost; well spacing trades connectivity against breakthrough.
- When the decisions do not fit one grid (`optimization-knowledge`), screen one at a time around a
  reference design, then search the changes that pay jointly and bracket the rate [practice].
- Search each working fluid on its own, since plant, well bore and rate range differ, then compare
  the optima on common realizations [practice].
- Verify a one-realization optimum over fracture realizations before reporting it, as the searched
  draw is one sample of connectivity and aperture [practice].
- Evaluate the seismic indicators on the optimum and runners-up, or impose them as a limit, with the
  stress assumption and its range: the cheapest design need not be the safest [practice].
- Resolve the conductive layer: first cells of about a metre at the fractures, growing to the
  mid-plane, checked by the refinement rule of `reservoir-simulation-knowledge` [practice].

## Checks and pitfalls

- At fixed cost the mean LCOE exceeds the LCOE of the mean energy by a fraction of about the
  squared coefficient of variation of the energy, for a small scatter [identity]; name the robust
  form [practice].
- Coarse isotropic meshes underpredict early production temperatures, because they smear the
  conductive layer next to the fractures [practice]; time-step and Newton settings matter less than
  the mesh: test one tighter run first [provisional].
- The final production temperature does not rank designs: a design that ends colder can be cheaper
  [practice].
- Numbers beyond field evidence are labelled extrapolations [practice]: up to 63 L/s and 3.5 MWe
  equivalent from the Project Red doublet [published: Norbeck and Latimer 2023]; up to 25 kg/s per
  well in earlier EGS, 80 kg/s per producer assumed when mature [published: Tester et al. 2006].
- Well cost, fracture shape and propping are scenarios, reported apart from realization noise; say
  whether a CO2 design assumes a reservoir already filled with CO2 [practice].

## Reporting

- LCOE with its cost basis, first-year net power, net electricity over the horizon, capital split
  (wells and stimulation, plant), final temperature, active bounds, mesh level [practice].
- Best design per fluid and their paired difference; gain over the reference design on the same
  realizations; spread over realizations, or the optimum named nominal (one realization) [practice].
- Seismic indicators with the stress assumption and range (initial slip tendency, years to 10 %
  critical area, critical area and rock volume, tension) and what the model leaves out [practice].

## References

- Brown, D. W. (2000). A hot dry rock geothermal energy concept utilizing supercritical CO2 instead
  of water. Proc. 25th Workshop on Geothermal Reservoir Engineering, Stanford University, 233-238.
- Deichmann, N. and Giardini, D. (2009). Earthquakes induced by the stimulation of an enhanced
  geothermal system below Basel (Switzerland). Seismological Research Letters 80(5): 784-798.
- Eshelby, J. D. (1957). The determination of the elastic field of an ellipsoidal inclusion, and
  related problems. Proceedings of the Royal Society of London A 241(1226): 376-396.
- Fervo Energy (2024). Fervo Energy drilling results show rapid advancement of geothermal
  performance. Press release, 12 February 2024.
- Gringarten, A. C., Witherspoon, P. A. and Ohnishi, Y. (1975). Theory of heat extraction from
  fractured hot dry rock. Journal of Geophysical Research 80(8): 1120-1124.
- Hanks, T. C. and Kanamori, H. (1979). A moment magnitude scale. Journal of Geophysical Research
  84(B5): 2348-2350.
- Haring, M. O., Schanz, U., Ladner, F. and Dyer, B. C. (2008). Characterisation of the Basel 1
  enhanced geothermal system. Geothermics 37(5): 469-495.
- Kanamori, H. and Anderson, D. L. (1975). Theoretical basis of some empirical relations in
  seismology. Bulletin of the Seismological Society of America 65(5): 1073-1095.
- Lukawski, M. Z., Anderson, B. J., Augustine, C., Capuano, L. E., Beckers, K. F., Livesay, B. and
  Tester, J. W. (2014). Cost analysis of oil, gas, and geothermal well drilling. Journal of
  Petroleum Science and Engineering 118: 1-14.
- Majer, E. L., Baria, R., Stark, M., Oates, S., Bommer, J., Smith, B. and Asanuma, H. (2007).
  Induced seismicity associated with Enhanced Geothermal Systems. Geothermics 36(3): 185-222.
- McGarr, A. (2014). Maximum magnitude earthquakes induced by fluid injection. Journal of
  Geophysical Research: Solid Earth 119(2): 1008-1019.
- Morris, A., Ferrill, D. A. and Henderson, D. B. (1996). Slip-tendency analysis and fault
  reactivation. Geology 24(3): 275-278.
- Norbeck, J. H. and Latimer, T. (2023). Commercial-scale demonstration of a first-of-a-kind
  enhanced geothermal system. EarthArXiv preprint, doi:10.31223/X52X0B.
- Pruess, K. (2006). Enhanced geothermal systems (EGS) using CO2 as working fluid: a novel approach
  for generating renewable energy with simultaneous sequestration of carbon. Geothermics 35(4):
  351-367.
- Tester, J. W. et al. (2006). The Future of Geothermal Energy: Impact of Enhanced Geothermal
  Systems (EGS) on the United States in the 21st Century. MIT, INL/EXT-06-11746.
- Zoback, M. D. (2007). Reservoir Geomechanics. Cambridge University Press.
