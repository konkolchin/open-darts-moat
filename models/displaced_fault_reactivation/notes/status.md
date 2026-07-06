# Displaced-fault reactivation — strain-rate / DAS: status & conclusions

Model: `models/displaced_fault_reactivation`. Focus: the 2D "time vs strain-rate" DAS record
sampled along a vertical line during the dynamic (acoustic) rupture of the poroelastic simulation.

---

## 1. Consistency review of the original approach

Dynamic physics and the per-step strain-rate math were internally consistent and correctly scaled
in time, but the **plotted results were not a faithful acoustic/DAS record** and two derived fields
were wrong:

1. **Timestep-index x-axis (most important).** Contours used step index, not physical time. During
   the dynamic phase `dt` spans days → sub-microseconds, so equal index spacing is wildly
   non-uniform in time and destroys wave move-out.
2. **Velocity was wrong.** `v = -engine.dX/dt` used the last Newton increment (~0 at convergence),
   not the physical particle velocity.
3. **Strain used Terzaghi (biot=1) effective stress**, and subtracted pore pressure from the shear
   components too. Model uses `biot=0.9`; pore pressure is isotropic (normal components only).
4. **Strain came from a stress reconstruction** (homogeneous modulus, `E`/`nu` from first key only)
   rather than kinematically from displacement — the DAS-native quantity is `d u/dy`.
5. Nearest-neighbor sampling at 0.2 m over larger cells → uncontrolled, mesh-dependent gauge length.

Dynamic formulation itself is correct: central-difference inertia `rho*V*(u_{n+1}-2u_n+u_{n-1})/dt^2`
with `momentum_inertia` = rock density.

---

## 2. Fixes applied (all committed on `development`)

- **Physical-time contour axis** — read reporting times from `solution.pvd`, plot seconds relative
  to the window (`plot.py`).
- **Kinematic particle velocity** `(X - Xn1)/dt` (`unstruct_reservoir_mech.py`); `Xn1` already
  exposed via pybind (no rebuild needed for this one).
- **Biot effective stress for strain**: `sigma_tot - biot*p` on normals only, `sigma_tot` on shear;
  Terzaghi `delta_eff_stress` output left unchanged (`unstruct_reservoir_mech.py`).
- **DAS-native kinematic strain** `eps_yy = d(u_y)/dy` and rate `d(v_y)/dy`, centered difference over
  a configurable gauge (`das_gauge_length = 10 m`) (`plot.py`).
- **C++: expose the pm Jacobian** — `engine_pm_cpu::init` now calls `expose_jacobian()` (the
  elasticity engine already did). Required rebuild.
- **pypardiso wiring** — `use_pardiso` branch in the Newton loop via `get_linear_system()`, gated by
  `config['use_pardiso']`; plus `run_dynamic.py` / `smoke_pardiso.py`.

Change log detail in `CHANGES_strain_rate_DAS.md`.

---

## 3. Environment / build

- **Root cause the fixes "weren't active":** the model (run from the model dir) imports the installed
  site-packages wheel, not the repo source. Python edits to `darts/` only take effect after
  reinstalling (or copying the file into the install).
- **pypardiso path needs the pm Jacobian exposed** — the pm engine previously never called
  `expose_jacobian()`, so `get_linear_system()` asserted. That was the real blocker for pardiso.
- Rebuilt with VS2022 (`build_darts_cmake.bat -c -j 8`), 0 errors, wheel reinstalled.
- **Caveat: rebuilt WITHOUT `-p`**, so the reinstalled engine has **no C++ Phreeqc chemistry**.
  Irrelevant for this mech/DAS work; run an official `-p` build if Phreeqc chemistry models are needed.

---

## 4. Full dynamic run (pardiso)

- Config: `mode='mixed'`, `depletion='well'` (-250), `friction_law='slip_weakening'`,
  `new_setup_coarse.geo`, `use_pardiso=True`.
- 1002 converged steps, "Fully dynamic mode enabled", no failures — pardiso solved the entire
  quasi-static → dynamic rupture. Smoke test converged to machine precision (`ru`~1e-14).
- The rupture is a **~0.25 s acoustic event** (physical times 11.65842749–11.65843037 days).

---

## 5. Strain-rate contour interpretation (fiber on the fault, x=0)

- Physical-time axis (0–0.25 s) makes the record readable: nucleation as an intense negative spot
  (~-0.35 s^-1) at the fault depth (coordinate ~0) at t~0.03 s, then a radiating front.
- **Stress-derived vs kinematic agree** on sign/location/timing (independent derivations = strong
  validation). They differ as expected: kinematic (`d v_y/dy`) is tighter and ~30% higher peak
  (-0.5 s^-1); stress-derived is smoother. The kinematic `d u/dy` version is the truer DAS signal.

---

## 6. Vertical-fiber offset sweep (x = 0, 250, 500, 1000 m)

`plot.py` refactored: reads each VTU once, one KD-tree per file queried for all fibers, writes each
offset to `plots/x<offset>/`. Move-out across offsets (stress-derived `strain_rate_yy`):

| offset | peak \|eps_dot\| | onset | character |
|---|---|---|---|
| x=0    | ~0.35 s^-1  | ~0.03 s | near-field slip + radiating fan |
| x=250  | ~0.006 s^-1 | ~0.11 s | propagating oscillatory wavefield |
| x=500  | ~0.001 s^-1 | ~0.19 s | compact late-arriving packet |
| x=1000 | ~4e-9 s^-1  | ~0.21 s | wavefront barely reaching fiber in-window (≈ noise) |

Onset marches ~250 m per ~0.08 s (apparent move-out ~3000 m/s — this is the along-fiber apparent
front speed, NOT the body-wave speed; see §8). Amplitude decays into the far field. Clear physical
move-out + spreading = dynamic wave propagation behaving correctly.

---

## 7. Horizontal-fiber sweep (X-component), depth y = 2240 m (mesh top 2250 − 10 m)

`plot_strain_horizontal` added: samples along x at fixed depth, plots the X (axial-along-horizontal)
components `eps_xx`, `strain_rate_xx`, and kinematic `d u_x/dx`, `d v_x/dx`; writes to `plots/y<depth>/`.

- Mesh confirmed: X and Y both span -2250 → +2250 m, so mesh top = 2250 m; y=2240 is 10 m below the
  surface, inside the mesh.
- **Result at y=2240 shows essentially no dynamic signal** (~1e-11 s^-1 = numerical noise), smooth
  x-banding constant in time (residual static overburden strain). Physically expected: the rupture is
  deep (fault at y≈0), so this near-surface fiber is ~2240 m from the source and the wave does not
  arrive within the 0.25 s window.

---

## 8. Body-wave speeds and how far to extend the window

Corrected estimate (the earlier ~3000 m/s was the apparent along-fiber move-out, not a body wave).
From the model moduli (`lambda=27857 bar`, `mu=65000 bar`) and `rho=2406 kg/m^3` → `nu=0.15`,
`E=14.95 GPa`:

- **Vp = 2561 m/s**, **Vs = 1644 m/s**.
- Source (y≈0) → fiber (y=2240) distance ≈ 2240 m:
  - **P first arrival ≈ 0.87 s** (≈0.75 s if the slip zone reaches up to y≈+350 m).
  - **S arrival ≈ 1.36 s**.
- Current dynamic window ≈ 0.25 s, so to see the near-surface arrival:
  - **extend ~3.5×** (to ~0.9 s) for the P first arrival,
  - **extend ~5.5×** (to ~1.4 s) for S + early coda.
- In steps (~650 dynamic steps ≈ 0.25 s): P ≈ 2300 dynamic steps, S ≈ 3500. Requires raising the hard
  stop `main.py` `if m.ith_step > 1000: exit(0)` to ~2600 (P) / ~4000 (S), extending `plot.py`'s
  `during_slip` window end (currently 1000) to match, and re-running (~3.5–5.5× longer).
- Caveats at this location: only 10 m below the free surface → reflected P/S and Rayleigh waves make
  the arrival complex/possibly amplified; coarse far-field mesh smears/attenuates it numerically.

Faster alternative to see the rupture on a horizontal fiber without a re-run: set
`horizontal_depths=[0.0]` (a line through the source depth) — signal is already in the existing output.

---

## Outputs

- VTK series: `sol_mixed_well_slip_weakening/solution*.vtu` (+ `solution.pvd`).
- Plots: `sol_mixed_well_slip_weakening/plots/x{0,250,500,1000}/` (vertical, Y-component) and
  `plots/y2240/` (horizontal, X-component); 8 PNGs each (stress-derived + kinematic, full + `_rsv`).
- 4-column comparison page: `plots/strain_rate_offsets.html`.

## Open items

- `plot.py` (multi-offset vertical + horizontal sweep) is **uncommitted**.
- Decide: extend the window (long re-run) vs sample a horizontal line at source depth.
