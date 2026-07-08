# Thermal (THERMOPOROELASTIC) fault contact for the mech_discretizer

_Started 2026-07-08. Status: energy side converges; momentum needs the fault thermal-stress term._

## Goal

Extend the `mech_discretizer` + `engine_super_elastic_cpu` frictional fault-slip contact (poroelastic,
static friction, RETURN_MAPPING — see [[mech_discretizer_contact]]) to the **THERMOPOROELASTIC** mode,
so the lab thermal cases (`lab_uniform_thermal`, `lab_2rocks_thermal`) can run fault contact with a
temperature field, heat conduction, and thermal stress.

Before this work the fault discretization was a hard gate: `mech_discretizer.cpp init()` did
`if constexpr (MODE == THERMOPOROELASTIC) { cout << "...not supported..."; exit(-1); }`, and both the
MAT_FRAC branch and the fracture loop in `calc_interface_approximations` were wrapped in
`if constexpr (MODE == POROELASTIC)`. All the poroelastic contact machinery (gap unknowns, traction,
Biot term, gap-gradient terms, FRAC_BOUND fault-edge BCs) only existed for the poroelastic template.

## Approach

The THERMOPOROELASTIC unknowns per cell are `[Ux, Uy, Uz, P, T]` (`N_VARS = ND + 2 = 5`); the
transmissibility blocks are U-first with `NT = ND + 1 + THERMAL = 5`, `U_VAR_T = 0`, `P_VAR_T = 3`
(and T at 4). The mech matrix discretization already fully supports thermal (`calc_matrix_matrix_mech`
builds `thermal_traction = A1n * t_beta`, and the flow `calc_matrix_matrix(..., with_thermal)` builds
`fourier`). The fault code just never carried the thermal slots.

Two physical couplings the fault needs in thermal mode:

1. **Heat conduction across the fault** — otherwise the fault-cell temperature DOF is unconstrained
   (its energy row is singular) and the whole solve diverges.
2. **Thermal stress on the fault** — the fault traction must include the thermal-expansion term, or
   the fault momentum balance is inconsistent with the (thermally stressed) surrounding matrix.

`calc_contact_traction_mech` and `calc_fault_vol_strain_mech` are written with `n_unknowns`, so they
already produce `ApproximationType<THERMOPOROELASTIC>` blocks (5-wide, U/P/T) with the T column left
zero — i.e. mechanically correct, thermal stress absent, no code change needed to *run*.

## Implementation (done)

- **Removed the `exit(-1)` gate** (`mech_discretizer.cpp init()`); the MAT_FRAC branch and the
  fracture loop now run for both modes (dropped the `if constexpr (MODE == POROELASTIC)` wrappers).
- **Sized the thermal trans slots** for every fault connection so `write_trans_mech`
  (which reads `flux.thermal_traction` and `flux.flow.fourier` for THERMOPOROELASTIC) is fed correctly:
  `flux.flow.fourier` (`LinearApproximation<Tvar>`, 1×stencil) and `flux.thermal_traction`
  (ND×stencil) on the connection's common stencil.
- **Heat conduction across the fault** — `calc_fault_fourier_twopoint(conn, stencil, fourier)`: a
  TPFA conductive flux `q = Fh (T1 - T2)`, `Fh = -lam1 lam2 / (lam1 d2 + lam2 d1)` (harmonic co-normal
  conductance), the heat analog of `Discretizer::calc_fault_fault` (which does the same for darcy).
  Written directly on the superset stencil (no `expand_to_stencil` on a possibly-wider `t_grads`
  stencil — fracture cells only get pressure gradients reconstructed, not temperature). Called on the
  MAT_FRAC, FRAC_MAT and FRAC_FRAC flow connections, scaled by `sign * conn.area`.
- **Fracture heat conductivity** — `_append_frac_properties` now appends
  `heat_conductions[fracture] = matrix thermal_conductivity` (was `0.0`); a zero-conductivity fault
  would zero `Fh` and re-singularize the energy row.
- **`thermal_traction` for the fault is currently zero** (the T column of the fault hooke block is 0).
  This is the deferred piece — see below.

## Bugs found and fixed along the way

- **Malformed config** — the uniform thermal case set `idata.rock.thermal_conductivity = [1e-1, 200.]`
  (a 2-element array). `disc_matrix33` needs a scalar or 3-vector; a 2-array produced a 2-value matrix
  and `matrix33::operator()` asserted out of range in the thermal gradient reconstruction. This would
  break *any* uniform thermal mech run, not just contact. Fixed to the scalar `200.` in the lab model.
- **FRAC_BOUND pre-count typo** — `reconstruct_pressure_temperature_gradients_per_cell`'s fracture
  loop counted `FRAC_FRAC || FRAC_FRAC` (duplicate) while the iteration advances `counter` for
  FRAC_BOUND too → `A_p(counter,…)` overflow once fault-edge connections exist. Same latent bug as the
  poroelastic reconstruction (see [[gap_gradient_terms]]); fixed to `FRAC_FRAC || FRAC_BOUND`.
- **`contact::set_state` no-op (general, not thermal-specific)** —
  `if (!states_n.size()) fill_n(states_n.begin(), states_n.size(), state)` fills **0** elements on an
  empty vector, so `states_n` stayed empty. On a timestep **cut** the engine restores
  `states = states_n` (empty) and the next assembly indexes `states[i]` out of range. Poroelastic only
  escaped it by converging on the first step without a cut; the thermal case cuts (harder load) and
  crashed. Fixed with `states_n.assign(states.size(), state)`.
- **`states_n` not exposed** — pybind only had `states`, so the FRAC_BOUND tip-pins in
  `setup_contact_friction` (which set `states_n` in a try/except) never reached `states_n` and were
  lost on a cut. Exposed `states_n` (writable) in `py_contact.cpp`.

## Debugging note: CRT assert dialogs via `_wassert`

The C `assert()` macro routes through `ucrtbased!_wassert -> MessageBoxW`, **not**
`_CrtDbgReport`. cdb scripts that only break on `_CrtDbgReport(W)` let those dialogs pop (and hang a
headless run). The cdb intercept scripts now also break on `ucrtbased!_wassert` (force-return past it
to log + continue, or `kn` + quit) so no dialog ever blocks a run.

## Result (lab `lab_uniform_thermal`, sawcut_resol_11, contact)

- Discretizer builds the thermal fault path cleanly (MPFA-MPSA trans, FRAC_BOUND detected: 16/25
  fault cells on an edge). Engine assembles with no asserts.
- **Energy/heat converges**: residual `rg`/`re` collapses `2e18 -> ~1e-13`; the temperature field is
  realistic (fault cooling to ~-31 C). The base *non-contact* thermal case converges 10/10.
- **Momentum floors at ~3%** (`ru` stalls ~0.033 with damping 0.5, plateaus ~0.34 undamped) and the
  step cuts. Cause: the fault traction omits the thermal-stress term while the matrix carries it, so
  the fault force balance is off by the thermal stress.

## TEST STATUS

The thermal+contact **case was run repeatedly** (manual harness under cdb), but it does **not pass**
end-to-end — the timestep does not converge, so there is no green test. No formal `pytest` regression
was added/run (Phase-6 item still open). What was run:

| What | Command / harness | Result |
|---|---|---|
| Thermal contact **init** | `_thermal_test.py` (`m.init()` only) | PASS — discretizer builds, MPFA trans OK |
| Thermal contact **full run** | `_thermal_run.py` (`case='lab_uniform_thermal', subcase='sawcut_resol_11', contact=True`) | **FAIL** — energy converges (`rg/re 2e18->1e-13`), **momentum floors ~3%**, step cuts out (0–1 steps depending on damping) |
| **Non-contact** thermal | `_thermal_nc.py` (`contact=False`) | PASS — 10/10 steps |
| Poroelastic contact **regression** | `disp_diag.py mech_discretizer` (`GAP_GRADIENTS=1`) | PASS — 20/20, gap taper `Ux[0,0.068]` unchanged (guards the shared `set_state` change) |

Convergence knobs tried on the failing case (all still cut): `CONTACT_DAMPING` ∈ {0.5, 1.0},
`MAX_NEWTON` ∈ {60, 120, 200}. Damped 0.5 reduces `ru` 0.37→0.033 then limit-cycles at ~0.033;
undamped plateaus at ~0.34. Temperature field is realistic in both (fault cooling ~-31 C).

Cheap diagnostic not yet run: set `th_expn ≈ 0` (removes thermal stress, keeps heat conduction) — if
the momentum floor collapses and the case converges, that confirms the floor is the missing
thermal-traction term (TODO below) before investing in it.

## TODOs

Fault **thermal-traction term** (for full momentum convergence). The fault force balance is
`traction = elastic(hooke) − Biot·p_f − thermal·(αT)`; the fault currently carries the first two but
**not** the thermal stress, while the surrounding matrix does (`flux.thermal_traction = A1n·t_beta`)
— that asymmetry is the ~3% floor. Two changes:

1. **`calc_contact_traction_mech`** (discretizer) — add the thermal term to the one-sided fault
   traction, mirroring the fault Biot term already built there. Physically the matrix `A1n·t_beta`
   shape (`A1n = th_exps[cell]*n`), co-normal / one-sided across the fault.
   - **Complication:** `t_beta` needs `t_grads`, but **fracture cells don't get temperature gradients
     reconstructed** (the reconstruction fracture loop does pressure only) — the same wall as the
     fourier. Clean route: a **two-point face temperature** `T_face` from the two cell temperatures
     (like `calc_fault_fourier_twopoint` does for heat), not a full MPFA `t_beta`. Keeps it consistent
     with the heat term and avoids reconstructing fracture `t_grads`.
   - Output: fill the **T column** of the fault hooke block (offset `T_VAR_T = 4`) with
     `−sign · A1n · (∂T_face/∂T_k)`, plus the fault's own thin-fault thermal stress `−α·T_f·n` on the
     gap cell if included.

2. **`contact::merge_tractions_mech`** (engine) — currently reconstructs the trial traction from only
   the U and P columns of `hooke_tran`:
   ```cpp
   for (v=0; v<ND; v++) Fcoef[...] += sign * hooke_tran_p[st*N_HOOKE + d*NT + (U_VAR_T+v)]; // gap
   Fpres_coef[...]                 += sign * hooke_tran_p[st*N_HOOKE + d*NT +  P_VAR_T];      // pressure
   // --- MISSING: the T column  d*NT + T_VAR_T(=4) ---
   ```
   Add a temperature term: an `Fther_coef` (like `Fpres_coef` but for the T unknowns), read
   `hooke_tran_p[... + T_VAR_T]`, fold `Fther_coef·T` into the trial traction `flux`, and add its
   Jacobian entries into the fault momentum rows at the temperature column (`P_VAR + 1` in the U-last
   engine order) per stencil cell — exactly mirroring the existing pressure-column handling. Wire
   `T_VAR_T` (and a `T_VAR`) in `thmc_model.py` next to the existing `NT / U_VAR_T / P_VAR_T`.

**Expected (diagnosis, not verified):** the ~3% momentum floor drops to the poroelastic floor
(~3e-4, below the 1e-3 tolerance) and the thermal contact case converges like the poroelastic one.

Also open (lower priority): the fault `thermal_traction` slot is currently sized-but-zero, so once (1)
emits a real thermal traction, decide whether to carry it in the hooke T column (read by
`merge_tractions_mech` as above) or in the separate `thermal_traction` array (would need its own read
in the merge); and add the Phase-6 `pytest` regression for the poroelastic sawcut so the shared
contact code is guarded automatically.

## Files

- `discretizer/src/mech_discretizer.{h,cpp}`: gate removed; thermal slot sizing;
  `calc_fault_fourier_twopoint`.
- `discretizer/src/discretizer.cpp`: thermal FRAC_BOUND pre-count fix.
- `engines/src/mech/contact.cpp`: `set_state` states_n fix.
- `engines/src/pybind11/py_contact.cpp`: expose `states_n`.
- `darts/reservoirs/unstruct_reservoir_mech.py`: fracture `heat_conductions` = matrix value.
- lab `model.py`: scalar `thermal_conductivity`.

Commits: `dbb857d3`, `d5130fdb` (open-darts_THM_vs_proxy); `0c7d8ea`, `76b6a9f` (lab repo).
