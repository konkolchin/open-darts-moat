# Strain-rate / DAS output — consistency review and changes

Review and fixes for the `displaced_fault_reactivation` model's synthetic-DAS output:
the 2D "time vs strain-rate" record captured along a vertical line during the dynamic
(acoustic) rupture of a poroelastic simulation.

## Summary

The dynamic physics (central-difference inertia, `momentum_inertia` = rock density) and the
per-step strain-rate computation were internally consistent and correctly scaled in time, but the
**results as plotted were not a faithful acoustic/DAS record** and two of the derived fields were
wrong. The changes below fix the plotting axis, correct the velocity and the poroelastic strain,
add a DAS-native kinematic strain, and enable a direct (pypardiso) linear solver for the run.

All Python-only fixes take effect on the installed package; the linear-solver fix required a small
C++ change and a rebuild.

## Changes

### 1. Physical-time axis for the contours (`plot.py`)
`commit 129e8c99`

The strain/strain-rate "time vs coordinate" contours used the **timestep index** on the x-axis.
During the dynamic phase `dt` spans days down to sub-microseconds, so equal spacing in index is
strongly non-uniform in physical time and distorts apparent wave move-out/velocity along the fiber.

- Read the physical reporting times from `solution.pvd` (via `main.read_pvd`, no extra dependency)
  and use them, in **seconds relative to the plotted window**, as the contour x-axis.
- Falls back to timestep index if the `.pvd` is unavailable.

### 2. Physical particle velocity (`darts/reservoirs/unstruct_reservoir_mech.py`)
`commit f825ae82`

`write_to_vtk_pm_discretizer` computed `v = -engine.dX/dt`, but `engine.dX` holds the **last Newton
increment** (~0 at convergence), so `v_x/v_y/v_z` were not the physical velocity.

- Use the timestep displacement increment `(X - Xn1)/dt`. After `post_newtonloop`, `Xn == X`
  (current step) and `Xn1` holds the previous converged step, so `X - Xn1 = u(t+dt) - u(t)`.
- `Xn1` is already exposed via pybind — no rebuild needed for this fix.

### 3. Biot effective stress for strain reconstruction (`darts/reservoirs/unstruct_reservoir_mech.py`)
`commit efcc2621`

Strain was back-computed from `sigma_tot - p` (Biot coefficient implicitly 1) with pore pressure
wrongly subtracted from **all six** stress components including shear. The model uses `biot = 0.9`,
and pore pressure is isotropic so it enters only the normal components.

- Build a dedicated Biot effective stress for the Hooke inversion:
  `sigma_tot - biot*p` on the normal components (0..2), `sigma_tot` on the shear (3..5).
- `biot` read via `getattr(self, 'biot', 1.0)` so other models default to 1.0.
- The Terzaghi `delta_eff_stress` output field (used for failure/friction) is left unchanged.

### 4. DAS-native kinematic strain along the fiber (`plot.py`)
`commit 63c50629`

Added the quantity a DAS fiber actually measures, independent of the stress reconstruction,
homogeneous-modulus and Biot assumptions behind the stress-derived `strain` field.

- `eps_yy = d(u_y)/dy` and strain rate `d(v_y)/dy`, sampled along the vertical line and evaluated as
  a centered finite difference over a configurable **DAS gauge length** (`das_gauge_length`, default
  10 m). The explicit gauge replaces the uncontrolled, mesh-dependent gauge implied by 0.2 m
  nearest-neighbor sampling.
- New 1D plots and time-vs-depth contours emitted next to the existing ones for direct comparison.

### 5. Expose the poromechanics Jacobian to Python (`engines/src/mech/engine_pm_cpu.cpp`)
`commit 88aab4b6` — **C++ change, requires rebuild**

`engine_pm_cpu::init` built the Jacobian structure but never called `expose_jacobian()`, so
`jac_vals/jac_rows/jac_cols` stayed empty and `DartsModel.get_linear_system()` (the pypardiso path)
asserted "Jacobian is not exposed to python". The elasticity engine already exposes it in `init`.

- Call `this->expose_jacobian()` in `engine_pm_cpu::init` after `init_jacobian_structure_pm`.

### 6. Optional pypardiso linear solver + dynamic runner (`main.py`, `run_dynamic.py`)
`commit 34bc22ea`

- `use_pardiso` branch in the custom Newton loop solves `J dX = RHS` via `pypardiso.spsolve` using
  `get_linear_system()` (needs change #5). Gated by `config['use_pardiso']` so the quasi-static
  regression tests keep the built-in solver.
- `run_dynamic.py` runs the full well / slip-weakening dynamic simulation with pardiso.
- `smoke_pardiso.py` is a fast (init + 1 step) validation of the pardiso path.

## Build / environment notes

- Install `pypardiso`: `pip install pypardiso`.
- The C++ change (#5) requires a rebuild + reinstall:
  `helper_scripts\build_darts_cmake.bat -c -j 8` inside a VS2022 developer environment
  (`vcvars64.bat`), which reinstalls the wheel via `pip install .`.
- The rebuild above was done **without** `-p`, so the reinstalled engine has **no C++ Phreeqc
  chemistry**. Irrelevant for this mech/DAS model; run an official build with `-p` if Phreeqc-based
  chemistry models are needed.
- Note that when running the model from `models/displaced_fault_reactivation/`, `import darts`
  resolves to the **installed** package (site-packages), not the repo source tree — Python edits to
  `darts/` only take effect after reinstalling (or copying the file into the install).

## Validation

- pypardiso path smoke-tested (quasi-static, 1 step): Newton converged to machine precision
  (`ru` ~1e-14, `rg` ~5e-13), no "Jacobian not exposed" assert.
- Full dynamic run (`mode='mixed'`, `depletion='well'`, `friction_law='slip_weakening'`,
  `use_pardiso=True`): 1002 converged steps, dynamic acoustic mode activated, no failures. The
  rupture is a ~0.25 s event (physical times 11.65842749–11.65843037 days).
- The stress-derived and kinematic strain-rate contours agree on sign, location and timing of the
  rupture on the physical-time axis; they differ (kinematic more localized, ~30% higher peak) as
  expected from the two independent derivation routes — the kinematic `d u/dy` version is the truer
  DAS measurement.
