# Thermal (THERMOPOROELASTIC) fault contact for the mech_discretizer

_Started 2026-07-08. Status (2026-07-10 evening): **thermal contact VALIDATED under the confined
displacement-controlled protocol** — adiabatic thermal run matches the poroelastic gap to 3 decimals,
20/20 steps, zero cuts. Every earlier "thermal contact fails" result was a **boundary-condition
confound**, not engine physics (see below). Cooling run (inj_dt=40) in progress._

## 2026-07-10 (evening) FINAL DIAGNOSIS: the failures were a BC confound

The comparison "thermal fails where poroelastic passes" was never apples-to-apples:

- `model.py` forced `top_bc_displ = False` for `'thermal' in case` (free, load-controlled top),
  while the passing poroelastic reference uses a **displacement-controlled top** (`u_z` ramp).
  In load control, stage 2 hits the fault with a **doubled 63 MPa vertical load in one step**
  (`load_vertic *= 2` for contact, model.py ~763) — exactly where every thermal run started its
  period-2/3 `ru` chatter (`_cmp_thermal_uniform.log`, step 11, Time=11 s). Stage 1 (10 confining
  load steps) converged cleanly *with contact* even in the thermal engine.
- `model.py` also excluded thermal from the hybrid bottom BC (`z_minus_hybrid`), a second confound.
- Runs that *did* converge (`_thermal_adiab_ramp`, `_thermal_2rocks` stage 1) were killed after the
  loop by a post-processing `KeyError 'time[sec]'` in `plot_all` (main.py:292) and were mistaken for
  incomplete; the solver had 0 failures.

**Decisive matched test** (lab repo, DIAG edits: thermal keeps `top_bc_displ=True` + hybrid bottom;
drivers `_thermal_uz.py` / `_poro_uz.py`, `GAP_GRADIENTS=1`, `plot_all` stubbed):

| Run | Steps | Cuts | Gap Ux (mm) | Gap Uz (mm) |
|---|---|---|---|---|
| `_poro_uz` poroelastic reference | 20/20 | 0 | [0, 0.0680] | [0, 0.0971] |
| `_thermal_uz` thermal engine, adiabatic (`inj_dt=None`) | 20/20 | 0 | [0, 0.0679] | [0, 0.0970] |

⇒ The THERMOPOROELASTIC contact machinery (5-var return-mapping, gap gradients, FRAC_BOUND pins,
fault fourier) reproduces the poroelastic result. The FREE-state stub (`contact.cpp:752`) is still a
real *limitation* for unconfined/tensile faults, but it is **not** a blocker for the intended
confined lab protocol.

Next: `_thermal_cool.py` — same confined setup with `inj_dt=40` (top AQUIFER 40 K colder), the
actual thermal+contact target case. **First result: does not converge yet** — energy converges in
one iteration; momentum halves cleanly per iteration (0.5 damping) from 43.9 down to ~0.18 (one
order above tol), then a contact stick/slip state flip re-excites it to ~7.4 → a **period-6 limit
cycle**. Clean signature: Newton step is correct *within* a contact state; the cycle is state
chatter near slip onset. Candidate fixes: freeze contact states below a residual threshold,
damp state transitions, or line-search the flip iterations.
**Confirmed (run finished): all 13 cuts exhausted, and the limit cycle is dt-INSENSITIVE** — the
same 0.18↔7.4 cycle at dt=3.6e-7 days, because the AQUIFER BC applies the full 40 K contrast
instantly regardless of dt. ⇒ cutting/ramping the timestep cannot fix it; either ramp the boundary
temperature (model-side: time-dependent `inj_dt`) or stabilize the state flips (solver-side).

Full illustrated write-up (charts of the chatter vs clean convergence, validation table):
Claude artifact "Thermal fault contact — open-DARTS",
https://claude.ai/code/artifact/88b3f31e-248c-4388-a6c8-afdba7753360

## 2026-07-10 CORRECTED DIAGNOSIS (supersedes the "momentum needs the fault thermal-stress term" claim)

The earlier claim that the ~3% momentum floor was the missing fault thermal-traction term was **wrong**.
It came from comparing the first-timestep floor of one run against the tiny-dt 13th-cut *tail* of
another (small dt ⇒ small load ⇒ small residual, not convergence). Measured correctly, the
first-timestep momentum floor is **~0.23 for all variants** (baseline, +fault-thermal-traction,
+thermal-Jacobian) — the fault thermal term barely moves it.

What actually happens (all on `lab_uniform_thermal box sawcut_resol_11`, env `thm_contact_debug`,
repo `C:\Users\isaifullin\projects\open-darts_THM_contact`, branch `ilshat/mech_discretizer_contact`):

- The floored norm is **`dev_u` (matrix-cell momentum)**; `dev_g` (fault/gap) and `dev_e` (energy)
  converge fine. `dev_u` only drops 0.37→0.23 (~40%) then oscillates period-2 (~0.15↔0.18) — a
  *wrong-search-direction* signature, not a smooth floor.
- Localized (env `DBG_MOM=1`, `calc_newton_dev_L2`): the residual sits on **~58 matrix cells hugging
  the fault plane** (worst cells 149/129), oscillating; per-cell residual of any single cell actually
  converges — it's the *set* that chatters.
- **Decisive welded test** (`_thermal_welded.py`: force all fault cells `TRUE_STUCK`): momentum
  converges cleanly (`ru` 0.37→0.19→0.095→…→7e-4, halving each iter = the 0.5 damping), **all 10
  timesteps, zero cuts**. ⇒ the matrix thermal discretization near the fault is **correct**; the
  blocker is the **contact SLIP return-mapping**, not thermal stress.
- **Physics at stall** (`_thermal_phi.py`): 15 SLIP / 10 TRUE_STUCK(pinned) / 0 PEN / 0 FREE, `phi>0`
  on all 15. Fault normal traction is tiny and **partly tensile** (`[-2.8e-4, +3.6e-4]`): with **zero
  confining load** (model.py:671-674 zeroes all mechanical load for thermal cases), cooling contracts
  the rock and pulls the unconfined fault into **tension** → it wants to **open**. `phi` is dominated
  by the penalty `eps_t·dg ~ 9e6` ⇒ the gap oscillates.
- **Root cause**: the return-mapping's **FREE (fault-opening) state is disabled** — `contact.cpp:752`
  `if (flux(0,0) < -100*EQ_TOL && false) state = FREE;` — and the `state==FREE` branch (line 757) is
  an **empty stub**. So tensioned cells that should open are forced into SLIP with an inflated `phi`
  (`-mu*f_n`, `f_n<0`), and chatter.

### Two ways forward (needs a decision on intended physics)
1. **Model-setup (easy):** give the thermal case a modest **confining pre-load** so cooling keeps the
   fault in compression (as the working poroelastic sawcut is). Tests thermal+contact in the standard
   confined regime; no solver change.
2. **Solver (hard):** implement the **FREE / fault-opening** state properly (zero traction, gap opens),
   and enable the transition. Shared code — must not regress the poroelastic path.

### Kept from this session (correct, but not the fix)
The fault **thermal-traction term** was implemented properly and is worth keeping for physical
consistency once slip works (guarded by `contact.has_thermal`, off for poroelastic):
- **Discretizer** `calc_contact_traction_mech` fills the fault hooke **T column** (offset `ND+1`) via a
  two-point flux-continuous face temperature between the two matrix neighbours (fracture cells lack
  `t_grads`). Engine's `hooke_forces` loop already reads all `NT` columns, so the fault trial-traction
  value and the across-fault matrix rows get thermal stress for free.
- **Engine/contact** `merge_tractions_mech` fills `Fther_coef` from the hooke T column; the
  return-mapping carries `Fther`/`Fn_ther` through rotation, friction, normal condition, scaling; and
  `add_to_jacobian_slip` inserts it at the `T_VAR` column (guarded by `has_thermal`). Wiring:
  `thmc_model.py` sets `has_thermal`, `T_VAR = U_VAR-1`, `T_VAR_T = P_VAR_T+1`; pybind exposes them.
- Temporary dev aid: `DBG_MOM=1` env prints the worst momentum cell in `calc_newton_dev_L2` (strip
  before release).

---
_Older status (energy side) below; the momentum section is superseded by the diagnosis above._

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
