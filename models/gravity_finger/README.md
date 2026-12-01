# gravity_finger: one CO2 finger with a deterministic onset against published onset times

In SPE11 and similar models the fingers of CO2-rich brine start from round-off, solver tolerances and the steps of
the gridded gas-water contact, so two discretizations cannot be compared on them. Here the trigger is prescribed. A
closed layer of brine lies below a top that keeps it saturated with CO2; one horizontal Fourier mode of the unstable
boundary layer is triggered by a prescribed perturbation. The model holds half a wavelength between two planes of
symmetry, in which that mode grows into one finger (`results/finger.png`), and its onset time is known from the
direct numerical simulations of Tilton & Riaz (2014) and Tilton (2018). The literature behind this choice is in
`LITERATURE.md`.

## Problem

Boussinesq flow in a layer of thickness H, with lengths in H, velocities in U = K Δρ g / μ, time in ⟨φ⟩ H / U,
Ra = U H / (⟨φ⟩ D) and the porosity φ̂ = φ / ⟨φ⟩:

    ∇·u = 0,   u = −(∇p − c e_z),   φ̂ ∂c/∂t + u·∇c = (1/Ra) ∇·(φ̂ ∇c),
    c = 1, w = 0 at the top z = 0;   ∂c/∂z = 0, w = 0 at the bottom z = 1.

The reference case is Ra = 500 with the wavenumber k = 30 (half wavelength π / k = 0.105 H). The runs start at
t_p = 0.01 from the diffusion profile of a layer of uniform porosity, c = erfc(z √(Ra / (4 t_p))), with either of two
triggers:

| Trigger | Definition | Published |
|---|---|---|
| porosity variation, `eps_poro` (default 10⁻²) | φ̂ = 1 + ε cos(kx) cos(2πz); Tilton (2018), Eq. 4.2 | ε = 10⁻²: t_on = 3.446 |
| concentration mode, `eps_mode` | at t_p: c = erfc(ξ) + 2a ξ e^(−ξ²) cos(kx), ξ = z √(Ra / (4 t_p)), with a such that E_k = ε; Tilton & Riaz (2014), Eqs. 2.4–2.6 | ε = 10⁻³: t_on = 2.629; ε = 10⁻⁵: t_on = 5.487; t_c = 0.219 |

t_on, the onset of nonlinear convection, is the time at which the flux through the top stops falling:
J = −(1/Ra) ⟨∂c/∂z⟩ at z = 0, the mean over x, not weighted with the porosity (Tilton 2018, Eq. 3.16). t_c is the
time at which the magnitude of the mode, E_k = (∫ (u_k² + w_k² + c_k²) dz)^½, stops decaying; u_k and w_k are the
velocities that the mode c_k of the concentration drives below a closed top (`theory.py`), not those of the engine.
Both times are the lowest minimum of the series sampled every 0.02, from the cubic spline through the samples.

The porosity variation is the trigger to prefer when schemes are compared: it is a property of the rock and smooth
on the scale of the layer, so every mesh and every scheme sees the same trigger, and it carries over unchanged to
two phases (`gas_cap.py`). The concentration mode lives in a boundary layer that is 4.5 L thick at t_p (L below); it
adds the checks of t_c and of the linear growth of the mode (`theory.py`).

## Model

- `model.py`: nx × 1 × nz cells for the half wavelength, closed on all sides, below a row of boundary cells that
  hold c = 1. These are thin, so that their state sits at z = 0, impermeable, so that only diffusion crosses the
  top, and of a large volume (10¹² m³), so that their state stays fixed.
- Fluid: one aqueous phase of CO2 and H2O with constant viscosity. The density rises linearly with the CO2 mole
  fraction, by 10 kg/m³ at the saturation x_s = 0.02, and the CO2 has the molar mass (27.02 g/mol) that keeps the
  molar density constant. The molar balances of the engine are then the volume balances of the Boussinesq model,
  and every operator is linear in the composition, so the OBL interpolation is exact. The rock compressibility
  (10⁻⁶ /bar) is the only compressibility; it makes the pressure of the closed box unique. The concentration mode
  is slightly negative in its far tail (down to −1.4·10⁻⁷ for ε = 10⁻³), where the engine raises it to its floor
  of 10⁻¹¹ in mole fraction (c = 5·10⁻¹⁰).
- Dimensions: K = 100 mD, φ = 0.25, μ = 0.5 cP, D = 2·10⁻⁹ m²/s give U = 1.94·10⁻⁸ m/s and the length
  L = φ D / U = 2.58 cm, on which the instability scales. The layer is Ra L = 12.9 m thick and the model 1.35 m
  wide; the time unit is 5.29 years. Meshes are named by their cells per L, in both directions.
- Time steps grow to 2.5 L² / D times the vertical cell size in L (a Courant number of about 0.5 at the speed of the
  finger), so they are refined with the mesh. Transport is the default of the engine: single-point upstream
  weighting, implicit Euler.
- Three settings keep numerical noise below the trigger. The Newton residual is taken in the maximum norm with
  the tolerance 10⁻⁸: each cell against its own content (the default norm over the whole mesh is dominated by the
  volume of the boundary cells and stops after one iteration). The linear tolerance is 10⁻¹⁰. The pressure level is
  1 bar: no property depends on the pressure, and at 100 bar the round-off of the pressure differences alone
  holds the residual of a mobile gas phase near 10⁻⁸.

## Run and results

`python main.py` (9 minutes on 8 threads) runs the three published cases on the finest mesh of `--cells` (default:
0.25, 0.5 and 1 cell per L) and the first case of either trigger on every mesh, compares the first mode with linear
theory, repeats runs to check determinism, and writes `results/results.csv`, `results/series_*.csv` and three
figures. Its exit status is 0 if the three onset times on the finest mesh are within 2 % of the published ones; the
other checks are printed, not enforced.

Onset time t_on (published in the head of each column):

| Cells per L | Mesh | Porosity 10⁻² (3.446) | Mode 10⁻³ (2.629) | Mode 10⁻⁵ (5.487) |
|---|---|---|---|---|
| 0.25 | 13 × 125 | 3.3829 | 2.6145 | |
| 0.5 | 26 × 250 | 3.4025 | 2.6094 | |
| 1 | 52 × 500 | 3.4213 | 2.6168 | 5.4515 |
| 2 | 105 × 1000 | 3.4329 | 2.6228 | 5.4703 |
| zero cell size, from 0.25, 0.5 and 1 | | 3.4462 | 2.6307 | |
| zero cell size, from 0.5, 1 and 2 | | 3.4459 | 2.6305 | |

The mesh of 2 cells per L is from `python main.py --cells 0.5 1 2 --out results_fine` (about an hour on 8 threads).

- The onset times are 0.5 to 0.7 % below the published ones on 1 cell per L and 0.2 to 0.4 % below on 2. The
  parabola through three meshes ends at the published values within 0.1 %, from either triple
  (`results/convergence.png`); the mesh of 2 cells per L lies on the parabola of the three coarser ones, which
  predicts 3.4330 and 2.6229 for it. The difference of c from the finest mesh falls by the factor 3 that a
  first-order error gives when the cells are halved.
- The meshes are refined together with the time step. With the largest time step divided by 4 (scaled in
  `set_solver`) the porosity case gives 3.4264, 3.4248 and 3.4326 on 0.25, 0.5 and 1 cell per L, instead of
  3.3829, 3.4025 and 3.4213, and 3.4372 with a sixteenth on the coarsest mesh: the error of implicit Euler, which
  over-predicts the growth of the mode, advances the onset by 2.9 to 3.0 Δt on each mesh. That is 0.058 of the
  0.063 missing on 13 × 125 cells and 0.015 of the 0.025 missing on 52 × 500; what remains for the mesh is about
  0.005, 0.014 and 0.010, also early. For the concentration mode the time step advances the onset by 1.7 to 1.8 Δt
  (2.6406 and 2.6469 instead of 2.6145 on 13 × 125 cells, 2.6227 instead of 2.6094 on 26 × 250), and the error of
  the coarsest mesh, on which the mode is about one cell thick at t_p, has the other sign (+0.020), which is why
  that column is not monotone. Spatial schemes should therefore be compared with time steps well below the
  default, or with a second-order time integration.
- t_c = 0.2312, 0.2243, 0.2213 and 0.2199 on the four meshes; the paper gives 0.219, and the linear theory of
  `theory.py`, started from the mode of the initial state of the run, 0.2185 on 500 layers and 0.2186 on 1000. Up
  to t = 1.5 the magnitude of the mode follows that linear theory within 3.0 % on 52 × 500 cells and 1.9 % on
  105 × 1000 (`results/onset.png`). For ε = 10⁻⁵ the mode peaks at t = 7.8, as in their Fig. 5.
- The finger at the end of the run (mode 10⁻³, t = 6.4, meshes of 0.25 / 0.5 / 1 / 2 cells per L): c = 0.1 on its
  axis at 0.3735 / 0.3782 / 0.3806 / 0.3819 H, front (from c = 0.5 to 0.1) 0.1747 / 0.1764 / 0.1776 / 0.1782 H
  thick, half width 0.0490 / 0.0485 / 0.0483 / 0.0481 H, mean difference of c from the mesh of 2 cells per L
  1.5·10⁻³ and 5.1·10⁻⁴ on 0.5 and 1.
- Determinism (mode 10⁻³, 13 × 125 cells): a repeated run is identical bit for bit; 1 and 4 threads differ by
  2·10⁻¹⁴ in c (3·10⁻¹² with the porosity trigger) and give the same onset time to six decimals; a Newton tolerance
  of 10⁻⁶ changes c by 5·10⁻⁷. Without trigger the flux has no minimum, and the difference of c between the two
  axes, which solver noise alone produces until t = 6.4, is between 10⁻⁹ and 3·10⁻⁸ on the three meshes (it varies
  with the number of threads), against 0.43 with the trigger.

## Comparing schemes

    from pathlib import Path
    import numpy as np
    from main import simulate, turning_point
    from model import Model

    m = Model(nx=26, nz=250)                 # Ra = 500, k = 30, porosity variation of 0.01
    # set the scheme under test on `m` here, before simulate() initialises it
    rows, fields, stats = simulate(m, 7.2, Path('out'), snapshots=(7.2,))
    t, flux = (np.array([r[key] for r in rows]) for key in ('t', 'flux'))
    t_on = turning_point(t, flux, first=5)[0]            # published: 3.446

`rows` holds the measures of `Model.measures` every 0.02: the flux, the magnitude of the mode, the length of the
finger (`tip_finger`), the thickness of its front (`front`), its width (`half_width`) and the contrast between
the axes of finger and upwelling; `fields` holds c. The table above is the baseline of single-point upstream
weighting with implicit Euler. The onset time is the sharpest single number: it shifts only with the logarithm of
the trigger and has a published value. Front and width measure the smearing of the grown finger, for which the
finest mesh is the reference.

- WENO is not on this branch. On `avnovikov/weno` and `avnovikov/weno_bdf2_mood` the scheme is chosen with
  `m.discretization.transport = WENO2()`; the model has not been run there.
- PPU and IHU are the same scheme while one phase flows, and the density of an absent phase never enters, so this
  model cannot tell the six approximations apart; `gas_cap.py` can.

## Two phases: `gas_cap.py`

The single-phase model cannot tell PPU from IHU, nor the densities of the gravity term, so `gas_cap.py` replaces the
saturated top by what it stands for: a gas zone of 60 L above the brine layer, in capillary-gravity equilibrium
above the gas-water contact at z = 0. The capillary pressure is that of Brooks and Corey with λ = 2 and the entry
pressure p_e = h_c (ρ_w − ρ_g) g; the capillary length h_c = 10 L (p_e = 0.79 kPa) sets the thickness of the
transition zone. Relative permeabilities are s³, the gas has 700 kg/m³ and 0.05 cP, a constant-K flash keeps the
brine saturated wherever gas is present, and only the brine diffuses. The top layer of the gas zone has a large
volume and supplies gas at constant pressure. The trigger is the porosity variation, continued into the gas zone.
There are no published numbers for this variant (`LITERATURE.md`, Section 3).

`python gas_cap.py` (29 minutes on 8 threads) runs six approximations to t = 6 on the meshes of `--cells`:
PPU and IHU, each with three densities of a phase in the gravity term of a connection (`density`): `present`, the
mean over the cells that hold the phase (the saturation weights of the engine with the saturations replaced by 1 or 0
in the operators); `incipient`, the mean of the two cells with the density of the incipient phase where the phase is
absent; `saturation`, the mean weighted with the saturations. The operators hold the density of the incipient phase
where a phase is absent for all three (`darts/physics/base/absent_phase_density.py`). It writes
`results/gas_cap.csv`, `results/gas_cap_series.csv`, `results/gas_cap_fields.npz` and two figures. Here c is the
concentration of the brine below the contact (1 where gas is present), "dissolved" the CO2 dissolved there over what
the layer holds when saturated, J its rate of change and t_on the lowest minimum of J. By that measure the closed
top of `model.py` has t_on = 3.377, 3.402 and 3.423 on the three meshes. The contrast is c on the axis x = 0 minus c on the axis
x = π / k where they differ most; tip and front are those of the finger, on the axis the contrast selects.

| Cells per L | Scheme | t_on, present / incipient / saturation | Dissolved at t = 6 | Gas below the contact at t = 0.5 / 6 [L] | Tip at t = 6 [H] | Front at t = 6 [H] | Contrast at t = 6 |
|---|---|---|---|---|---|---|---|
| 0.25 | PPU | 3.461 / 3.461 / 3.459 | 0.137 | 0 / 0 | 0.324 | 0.133 | +0.36 |
| 0.25 | IHU | 2.285 / 2.285 / 2.284 | 0.200 | 2.40 / 5.85 | 0.427 | 0.161 | −0.35 |
| 0.5 | PPU | 3.269 / 3.269 / 3.269 | 0.143 | 0 / 0 | 0.342 | 0.139 | +0.35 |
| 0.5 | IHU | 2.789 / 2.789 / 2.789 | 0.178 | 1.08 / 1.61 | 0.391 | 0.148 | −0.38 |
| 1 | PPU | 3.242 / 3.242 / 3.242 | 0.145 | 0 / 0 | 0.344 | 0.138 | +0.38 |
| 1 | IHU | 3.808 / 3.808 / 3.808 | 0.150 | 0.48 / 0.49 | 0.331 | 0.109 | +0.42 |

The last five columns are for the incipient density.

- The density of the gravity term hardly matters here: the onset times of the three densities differ by less than
  0.002 with either scheme, because no front is driven by buoyancy into cells without the phase, as it is in
  `models/gravity_column`. The phase-present average gives the runs of the incipient density on every mesh, with
  either scheme.
- PPU keeps the brine layer free of gas on every mesh and its finger runs along x = 0, as triggered
  (`results/gas_cap_fields.png`). On the finest mesh the onset is 5 % earlier than below the closed top: the
  brine of the transition zone takes part in the convection, the trend of Elenius et al. (2014) and Martinez & Hesse
  (2016). On 26 × 250 cells a thin zone (`--h-c 2`) gives 3.52 and a thick one (`--h-c 50`) 2.82. The thin zone is
  not converged: on 52 × 500 cells it gives 3.41, and the saturated brine sits half a cell above the contact,
  behind a cell that gas partly fills.
- With IHU, gas spreads below the contact. A layer five to six cells thick forms within the first report interval
  and, on the two coarser meshes, keeps growing (`results/gas_cap_onset.png`). The brine in it is saturated, which
  adds to J, and it leaves a perturbation of the opposite sign to that of the trigger below it: at t = 1 on
  26 × 250 cells the contrast is −0.0033, against +0.0016 with PPU. On cells of 4 and 2 L the finger therefore
  runs along the other axis; on cells of 1 L it runs along x = 0 but starts later. IHU is not converged at 1 cell
  per L.
- `models/gravity_column` shows the cause in one dimension: IHU takes the mobilities of the gravity part and of
  the capillary part of the counter-current flux from different cells. At the contact the capillary part moves gas
  down with the mobility of the cell above, and the gravity part, which takes the gas mobility of the gas-free cell
  below, cannot balance it; a capillary-gravity equilibrium is not a steady state of the scheme.
- Under PPU the curves of J have steps (at t = 1.3 on cells of 1 L). The brine of the gas zone gains volume as CO2
  dissolves, since in the model fluid CO2 has the molar volume of water: about 1.5 L of column until t = 6. Each
  time it fills a layer of cells, the diffusion path to the brine layer grows by one cell. These are the
  grid-dependent "bursts" reported for the FluidFlower benchmark (`LITERATURE.md`, Section 5); the onset on cells
  of 1 L follows such a step and may carry a part of it. A brine in which dissolved CO2 has no volume was tried and
  did not run: the linear solver failed to converge, probably because the diffusion of the engine is equimolar and
  then moves water volume.

## Notes on open-DARTS

Found while building the model; the base classes are untouched.

- With boundary cells of a large volume the default residual norm of `NewtonSolver` accepts every step after one
  iteration; `Norm.LINF` is needed.
- `DartsModel.run` fails with "Time step size must be a positive value!" on the run after one whose last full time
  step ended within round-off of its end time. `main.simulate` lengthens the largest step by 10⁻⁹ to avoid it.
- Above 100,000 cells `DartsModel.init` warns that the mesh is too big for a direct linear solver, although
  GMRES with CPR is in use: the check also reads `params.linear_type`, which stays at its default.

## Files

- `model.py`: `Model` (mesh, fluid, both triggers, initial state, `measures()`); `theory.py`: magnitude and linear
  evolution of one mode; `main.py`: the verification and the figures; `gas_cap.py`: `GasCapModel` and the
  comparison of the six approximations; `LITERATURE.md`: the survey.
- Not in the CI model list (`models/run_test_suite2.py`), no reference pickle; `results/` and `results_fine/` are
  untracked.

## References

- Tilton, N. and Riaz, A. (2014). Nonlinear stability of gravitationally unstable, transient, diffusive boundary
  layers in porous media. J. Fluid Mech. 745, 251–278. doi:10.1017/jfm.2014.72
- Tilton, N. (2018). Onset of transient natural convection in porous media due to porosity perturbations.
  J. Fluid Mech. 838, 129–147. doi:10.1017/jfm.2017.861
- Riaz, A., Hesse, M., Tchelepi, H. A. and Orr, F. M. (2006). Onset of convection in a gravitationally unstable
  diffusive boundary layer in porous media. J. Fluid Mech. 548, 87–111. doi:10.1017/S0022112005007494
- Elenius, M. T., Nordbotten, J. M. and Kalisch, H. (2014). Convective mixing influenced by the capillary
  transition zone. Comput. Geosci. 18, 417–431. doi:10.1007/s10596-014-9415-1
- Martinez, M. J. and Hesse, M. A. (2016). Two-phase convective CO2 dissolution in saline aquifers.
  Water Resour. Res. 52, 585–599. doi:10.1002/2015WR017085
