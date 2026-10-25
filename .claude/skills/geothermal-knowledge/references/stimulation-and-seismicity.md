# Stress, stimulation and induced seismicity

Formulas and tables behind the rules of SKILL.md. Compression is positive; sigma' = sigma - p is the
effective stress with a Biot coefficient of 1 [identity].

## Stress state and fractures

| Regime | Principal stresses | Hydraulic fractures [published: Zoback 2007] | Transverse multistage design |
|---|---|---|---|
| Normal | Sv > SHmax > Shmin | vertical, along SHmax | laterals along Shmin [practice] |
| Strike-slip | SHmax > Sv > Shmin | vertical, along SHmax | laterals along Shmin; Shmin close to Sv can arrest height growth (flatter, T-shaped fractures) [practice] |
| Reverse (thrust) | SHmax > Shmin > Sv | horizontal | the parallel transverse fractures cannot form [practice] |

- Sv = integral of rho g dz [identity], about 23 to 27 MPa/km from sediments to crystalline rock
  [practice]; Shmin is measured by a mini-frac or extended leak-off test at the target depth
  [published: Zoback 2007]; unmeasured, it is a range, often a fraction of Sv [practice].
- Stimulation needs pressure above Shmin; circulation below it stops fracture growth [practice].
- Frictional limit of the crust: sigma1' / sigma3' <= (sqrt(mu^2 + 1) + mu)^2, 3.1 at mu = 0.6, with
  mu 0.6 to 1.0 for most rocks [published: Zoback 2007].

## Slip tendency and stress change

| Quantity | Formula | Magnitude |
|---|---|---|
| Slip tendency of a plane | Ts = tau / sigma_n' [published: Morris et al. 1996]; a cohesionless plane slips at Ts >= mu [identity] | mu = 0.6 a common lower bound [published: Zoback 2007] |
| Most critically oriented plane | Ts_max = (sigma1' - sigma3') / (2 sqrt(sigma1' sigma3')) [identity] | Ts_max = mu is the frictional limit above [identity] |
| Tension | sigma3' <= 0 [identity] | the fracture opens thermally |
| Coulomb stress change | dCFS = dtau - mu dsigma_n', positive towards failure [identity] | |
| Pore pressure | every effective normal stress falls by dp [identity] | small in a balanced doublet with the producer near the initial pressure [practice] |
| Cooling | a layer held in its plane loses E alpha dT / (1 - nu) of in-plane stress [identity] | 0.59 MPa/K for granite (E 55 GPa, alpha 8e-6 1/K, nu 0.25): tens of MPa next to fractures cooled by 100 K [identity] |

## Magnitudes

| Item | Value |
|---|---|
| Moment magnitude | Mw = (2/3) log10 M0 - 6.03, M0 in N m [published: Hanks and Kanamori 1979] |
| Circular rupture of radius r | M0 = (16/7) dsigma r^3 [published: Eshelby 1957], stress drop 3 to 10 MPa [published: Kanamori and Anderson 1975]; r = 200 m at 3 MPa is Mw 3.1 [identity] |
| Injected-volume bound | M0 at most about G dV, G the shear modulus, dV the injected volume, a bound derived under stated assumptions and consistent with case histories, not an absolute limit [published: McGarr 2014]; 11,500 m3 at 25 GPa is Mw 3.6 [identity] |
| Basel-1, 2006 | about 11,500 m3 in 6 days at up to 29.6 MPa wellhead pressure into the open hole of a 5 km well; an ML 2.6 stopped the injection and the ML 3.4 followed that day after shut-in [published: Haring et al. 2008; Deichmann and Giardini 2009] |
| Multistage stimulation | each stage pressurizes a fraction of an open-hole volume, which lowers the volume bound [practice] |
| Operation | a traffic-light protocol reduces or stops injection at declared magnitude or ground-motion thresholds [practice] |

The indicators show where planes could slip, not the number or size of events [practice].
