# Density-driven CO2 fingers with a deterministic onset: literature

Survey of 18 November 2026 for a published set-up in which the onset of a CO2 finger is prescribed and not left
to numerical noise, with numbers a simulator can be checked against. "Read" marks sources read in full text (the
publisher's copy, an author's copy or the thesis chapter that the paper reproduces); "abstract" marks sources of
which only the abstract was reached.

## Outcome

- No paper proposes a deterministic finger as a benchmark for comparing numerical schemes. The comparison papers
  on high-order transport and on hybrid upwinding use other tests, and the CO2 benchmarks (SPE11, FluidFlower)
  report fingers that are triggered by the grid and do not converge.
- The stability literature of convective dissolution has what is needed: direct numerical simulations of one
  horizontal Fourier mode on the diffusive boundary layer below a saturated top, with tabulated onset times.
  Two papers of the same group give them for the same case (Ra = 500, wavenumber 30 / H):
  **Tilton & Riaz (2014)**, a concentration mode of prescribed shape and magnitude at a prescribed time, and
  **Tilton (2018)**, a prescribed sinusoidal variation of the porosity. `model.py` implements both.
- Every two-phase study with a gas cap or a capillary transition zone triggers its fingers with random numbers,
  truncation errors or solver tolerances. `gas_cap.py` therefore has no published numbers to match; it carries
  the trigger of Tilton (2018) over to two phases.

## 1. One prescribed mode on the boundary layer (the reference)

All use the one-sided problem of Riaz et al. (2006): a closed layer of thickness H, saturated at the top
(c = 1), Boussinesq, with the scales H, U = K Δρ g / μ, φ H / U and Ra = U H / (φ D).

| Source | Trigger | Numbers given | Use |
| --- | --- | --- | --- |
| Tilton & Riaz (2014), J. Fluid Mech. 745, 251–278, [doi:10.1017/jfm.2014.72](https://doi.org/10.1017/jfm.2014.72). Read | c = c_b + c_p(z) (e^{ikx} + e^{−ikx}) at t_p, c_p ∝ ξ e^{−ξ²}, ξ = z √(Ra / (4 t_p)), scaled to the magnitude E_k = ε (Eqs. 2.4–2.6, 3.19) | Ra = 500, k = 30, t_p = 0.01: critical time t_c = 0.219; onset of nonlinear convection (minimum of the flux through the top) t_on = 2.629 for ε = 10⁻³ (2.606 from their expansion) and 5.487 for ε = 10⁻⁵; minimum onset over k for ε = 10⁻³ … 10⁻⁷ (Table 1) | reference of `model.py` (`eps_mode`) |
| Tilton (2018), J. Fluid Mech. 838, 129–147, [doi:10.1017/jfm.2017.861](https://doi.org/10.1017/jfm.2017.861). Read | porosity ⟨φ⟩ [1 + ε cos(kx) cos(2π (z − β λ_z) / λ_z)], uniform permeability, c = 0 initially; the porosity multiplies the storage and the diffusion term (Eq. 2.4) | Ra = 500, k = 30, λ_z = 1, β = 0, ε = 10⁻²: t_on = 3.446 (3.427 from the expansion); for small ε, t_on = 1.97 ε^(−0.132); growth starts at once (t_c = 0); the time at which the run starts (0.001 to 0.1) has a negligible effect | reference of `model.py` (`eps_poro`) |
| Riaz, Hesse, Tchelepi & Orr (2006), J. Fluid Mech. 548, 87–111, [doi:10.1017/S0022112005007494](https://doi.org/10.1017/S0022112005007494). Read | validation runs with "pure sinusoidal modes" (k = 4π, 8π); production runs with white noise | linear theory: t_c ≈ 146 / Ra, k_c ≈ 0.07 Ra; growth rates as curves only | origin of the problem and of the mode shape |
| Daniel, Tilton & Riaz (2013), J. Fluid Mech. 727, 456–487, [doi:10.1017/jfm.2013.277](https://doi.org/10.1017/jfm.2013.277). Read (thesis chapter) | one mode with an optimal profile, Ra = 500, k = 30, t_p = 0.1 | onset against amplitude as curves; one number (amplitude 0.1: 1.21) | needs their computed profile |
| Selim & Rees (2007), J. Porous Media 10, 1–16 and 17–34, [doi:10.1615/JPorMedia.v10.i1.10](https://doi.org/10.1615/JPorMedia.v10.i1.10), [.20](https://doi.org/10.1615/JPorMedia.v10.i1.20). Read | A η e^{−3η} cos(kx) at a prescribed time, five Fourier modes | curves only | precedent; no tabulated numbers |
| Rapaka, Chen, Pawar, Stauffer & Zhang (2008), J. Fluid Mech. 609, 285–303, [doi:10.1017/S0022112008002607](https://doi.org/10.1017/S0022112008002607). Read | most amplified perturbation of non-modal theory, one wavevector, 3-D | flux against time for four amplitudes, as curves | 3-D, low Ra |
| Farajzadeh, Salimi, Zitha & Bruining (2007), Int. J. Heat Mass Transfer 50, 5054–5064, [doi:10.1016/j.ijheatmasstransfer.2007.08.019](https://doi.org/10.1016/j.ijheatmasstransfer.2007.08.019). Read (thesis chapter) | top value 1 + 0.01 sin(2πx / λ), λ = H / 12 | growth rates per wavelength (Ra = 1000, 2000), 81 × 81 cells, no convergence study | twelve fingers that merge; weak as a reference |
| Azin, Raad, Osfouri & Fatehi (2013), Heat Mass Transfer 49, 1603–1612, [doi:10.1007/s00231-013-1199-7](https://doi.org/10.1007/s00231-013-1199-7). Summary of the full text | top value C_eq [1 + 0.001 sin(Kx / L)] | onset against K at Ra = 196 | weak as a reference |

Why this problem suits a comparison of schemes: the base state is known (erfc), the linear growth of the mode is a
one-dimensional problem (`theory.py`), half a wavelength between two symmetry planes holds exactly one finger, the
onset time is a single sharp number, and it shifts with the logarithm of the perturbation size, so anything a
scheme adds to or takes from the mode shows in it. Tilton & Riaz note that single-mode runs "do not produce the
late-time merging and splitting of fingers": the finger stays single.

Studies of the same problem with random triggers give bands, not numbers: Elenius & Johannsen (2012), Comput.
Geosci. 16, 901–911, [doi:10.1007/s10596-012-9294-2](https://doi.org/10.1007/s10596-012-9294-2) (read; 300
realisations, onset of nonlinear convection 4860 ± 115 in units of φ² μ² D / (K Δρ g)², late flux 0.02); Slim (2014), J. Fluid Mech. 741, 461–491,
[doi:10.1017/jfm.2013.673](https://doi.org/10.1017/jfm.2013.673) (read; late flux 0.017); Pau et al. (2010), Adv.
Water Resour. 33, 443–455, [doi:10.1016/j.advwatres.2010.01.009](https://doi.org/10.1016/j.advwatres.2010.01.009)
(read as preprint; "linear solvers with finite tolerances can introduce small non-uniform errors that can also
eventually lead to instability"); Hassanzadeh et al. (2007), AIChE J. 53, 1121–1131,
[doi:10.1002/aic.11157](https://doi.org/10.1002/aic.11157) (read as thesis chapter; "Numerical artifacts, such as
truncation errors, trigger the instabilities"). The review of Emami-Meybodi et al. (2015), Int. J. Greenhouse Gas Control 40, 238–266,
[doi:10.1016/j.ijggc.2015.04.003](https://doi.org/10.1016/j.ijggc.2015.04.003) (read as thesis chapter) tabulates
fourteen simulated onsets of convection with their seeding: the prefactors range from 845 to 5619.

## 2. Classic variable-density benchmarks

| Problem | Finding | Verdict |
| --- | --- | --- |
| Elder problem, Ra = 400 (Elder 1967, [doi:10.1017/S0022112067000576](https://doi.org/10.1017/S0022112067000576); Voss & Souza 1987, [doi:10.1029/WR023i010p01851](https://doi.org/10.1029/WR023i010p01851)) | the edges of the source start the fingers, but the outcome is not unique: three stationary solutions, the pattern changes with the grid level, and full and partial upwinding reach different branches on the finest grid (Frolkovič & De Schepper 2001, [doi:10.1016/S0309-1708(00)00025-7](https://doi.org/10.1016/S0309-1708(00)00025-7), read); eleven steady states, three of them stable (Johannsen 2002, [doi:10.1016/S0167-5648(02)80099-5](https://doi.org/10.1016/S0167-5648(02)80099-5), read) | rejected |
| Low-Rayleigh Elder problem, Ra = 60 (van Reeuwijk et al. 2009, Water Resour. Res. 45, W04416, [doi:10.1029/2008WR007421](https://doi.org/10.1029/2008WR007421); abstract and preprint) | unique; one broad, diffusion-dominated plume | deterministic, but no thin finger and no front to resolve |
| Horton–Rogers–Lapwood cell in a closed square | Nusselt numbers 2.651, 3.810, 4.523 at Ra = 100, 200, 300 (Steen & Aidun 1988, [doi:10.1017/S0022112088002708](https://doi.org/10.1017/S0022112088002708); table read in Geiger et al. 2006, [doi:10.1007/s11242-005-0109-y](https://doi.org/10.1007/s11242-005-0109-y)) | best tabulated numbers, deterministic if seeded with the mode; a steady cell, not a finger |
| Onset tests (Weatherill et al. 2004, [doi:10.1016/j.advwatres.2004.01.003](https://doi.org/10.1016/j.advwatres.2004.01.003), abstract; Voss et al. 2010, [doi:10.1007/s10040-009-0556-6](https://doi.org/10.1007/s10040-009-0556-6), read) | pass or fail on the critical Rayleigh number and the steady mode | no finger measures |
| Salt lake problem (Simmons et al. 1999, [doi:10.1029/1999WR900254](https://doi.org/10.1029/1999WR900254), abstract) | triggered by 1 % random noise | rejected |

## 3. Two phases: gas cap and capillary transition zone

None has a prescribed trigger.

- Elenius, Nordbotten & Kalisch (2012), IMA J. Appl. Math. 77, 771–787,
  [doi:10.1093/imamat/hxs054](https://doi.org/10.1093/imamat/hxs054), and (2014), Comput. Geosci. 18, 417–431,
  [doi:10.1007/s10596-014-9415-1](https://doi.org/10.1007/s10596-014-9415-1) (both read): the transition zone as a
  boundary condition (2012) or as a layer of reduced permeability (2014) in a single-phase model; random
  concentrations. With the zone the onset is earlier (2012: 31 against 146 in the linear analysis; 2014: 65 to 74)
  and the flux higher (2012: 0.075 against 0.020; 2014: 0.029 to 0.042 against 0.021).
- Martinez & Hesse (2016), Water Resour. Res. 52, 585–599,
  [doi:10.1002/2015WR017085](https://doi.org/10.1002/2015WR017085) (read): two-phase flow with dissolved CO2,
  van Genuchten capillarity; no perturbation ("finite tolerances"); the flux rises to about 3.5 times that of a
  closed top and tends to it as the capillary pressure vanishes.
- Emami-Meybodi & Hassanzadeh (2015), Adv. Water Resour. 76, 55–71,
  [doi:10.1016/j.advwatres.2014.11.011](https://doi.org/10.1016/j.advwatres.2014.11.011) (read as thesis chapter):
  compositional two-phase runs, triggered by truncation error.
- Fine-scale finite-volume runs behind the convective-mixing model of OPM Flow: Sandve et al. (2021), TCCS-11
  (read), and Mykkeltvedt et al. (2025), Transp. Porous Media 152, 9,
  [doi:10.1007/s11242-024-02141-5](https://doi.org/10.1007/s11242-024-02141-5) (summary of the full text): random
  porosity noise, 40 seeds, dissolution rate 0.040 (0.033 to 0.045).
- Kachuma et al. (2026), SPE J. 31, 680–696, [doi:10.2118/231182-PA](https://doi.org/10.2118/231182-PA) (read):
  the closest to a convergence test of fingers below a gas layer: a closed box of 50 m × 50 m with a
  gas layer on top and a random perturbation of the composition that is kept fixed under refinement; the finger
  pattern converges at cells of 12.5, 6.3 and 1.5 cm for D = 10⁻⁸, 5·10⁻⁹ and 10⁻⁹ m²/s. The random numbers are not
  published.

## 4. Comparisons of schemes

- Second-order and WENO transport (Lie et al. 2020, [doi:10.1007/s10596-019-9829-x](https://doi.org/10.1007/s10596-019-9829-x);
  Mykkeltvedt et al. 2017, [doi:10.1007/s10596-017-9676-6](https://doi.org/10.1007/s10596-017-9676-6); Kvashchuk et
  al. 2023, [doi:10.1007/s11242-023-01999-1](https://doi.org/10.1007/s11242-023-01999-1); all read) and hybrid
  upwinding (Hamon et al. 2016, [doi:10.1016/j.cma.2016.08.009](https://doi.org/10.1016/j.cma.2016.08.009), and 2018,
  [doi:10.1016/j.cma.2017.10.008](https://doi.org/10.1016/j.cma.2017.10.008); Bosma et al. 2022,
  [doi:10.1016/j.cma.2021.114288](https://doi.org/10.1016/j.cma.2021.114288); all read): convergence on smooth
  solutions, five-spot, SPE10, lock exchange and gravity segregation. No density-driven instability.
- Scovazzi et al. (2017), J. Comput. Phys. 335, 444–496,
  [doi:10.1016/j.jcp.2017.01.021](https://doi.org/10.1016/j.jcp.2017.01.021) (read): the closest precedent of the
  method, for viscous fingering: a smooth analytic perturbation of the permeability, K (1 + 0.01 cos(50πx / L)
  cos(50πy / L)), with the growth rates of linear theory as the measure. First-order upwind finite volumes "did not
  correctly capture the expected growth rates" and were sensitive to the mesh orientation; discontinuous Galerkin
  schemes of order one and two agreed with each other.
- Holme et al. (2025), SPE J. 30, 6313–6328, [doi:10.2118/223885-PA](https://doi.org/10.2118/223885-PA) (abstract):
  single-point upstream weighting against WENO on SPE11B; the fingers "form at locations where the discrete grid
  representation of the CO2-brine interface deviates from the true interface".

## 5. Evidence that the fingers of the CO2 benchmarks are triggered by the grid

- SPE11 results, Nordbotten et al. (2025), Int. J. Greenhouse Gas Control 148, 104519,
  [doi:10.1016/j.ijggc.2025.104519](https://doi.org/10.1016/j.ijggc.2025.104519) (read as arXiv:2507.15861): the
  measure of convective mixing differs by "a factor of 2 to 3" between submissions, and no submission is converged.
- Landa-Marbán et al. (2026), SPE J. 31, 2005–2016, [doi:10.2118/231853-PA](https://doi.org/10.2118/231853-PA)
  (read as accepted manuscript): "the onset and development of convective dissolution fingers remain highly
  resolution-dependent" down to sub-metre cells.
- FluidFlower study, Flemisch et al. (2024), Transp. Porous Media 151, 865–912,
  [doi:10.1007/s11242-023-01977-7](https://doi.org/10.1007/s11242-023-01977-7) (read as arXiv:2302.10986):
  "grid-dependent bursts in dissolution when the water-gas contact coincides with cell faces".

## Not reached

Diersch & Kolditz (2002) on the Elder problem; the journal texts of Holme et al. (2025), Tilton, Daniel & Riaz
(2013, Phys. Fluids 25, 092107) and Bestehorn & Firoozabadi (2012, Phys. Fluids 24, 114102), of which only the
abstracts were read; the last one studies porosity and permeability fluctuations of prescribed strength and length
scale and may hold further numbers.
