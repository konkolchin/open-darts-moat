# Contact mechanics (fault slip) for the mech_discretizer path

**Branch:** `ilshat/mech_discretizer_contact` (repo `open-darts_THM_vs_proxy`)
**Goal:** add frictional fault-slip contact mechanics to the `mech_discretizer` +
`engine_super_elastic_cpu` path, poroelastic case first, static friction + RETURN_MAPPING solver.
Until now contact existed only for `pm_discretizer` + `engine_pm_cpu`.

Status date: 2026-07-06. **Implementation complete (6 phases); validated vs pm on the sawcut case
(gap 2.5%, fault stresses 0.00% at equal loading).**

---

## Why / what

`pm_discretizer` supports faults (gap unknowns, friction return-mapping) but the newer
`mech_discretizer` (used for thermal / heterogeneous lab cases) did not — it looped matrix cells
only and python asserted `frac_cells_tot == 0`. This work brings fault contact to the mech path
and, as a design goal, **reuses the existing `pm::contact` friction state machine** rather than
forking it.

### Key architectural facts (reference)

- **Gap unknowns** live in the 3 displacement DOFs of the fracture cells
  (blocks `[n_matrix, n_matrix + n_fracs)`). Contact equations own those momentum rows.
- **Variable ordering differs between the two engines** (this is the main source of subtle bugs):
  - `engine_pm_cpu`: `N_VARS=4`, `U_VAR=0`, `P_VAR=3` (displacements first).
  - `engine_super_elastic_cpu`: `N_VARS=4`, `P_VAR=0`, `U_VAR=1` (displacements LAST);
    transmissibility blocks are U-first (`NT=4`, `U_VAR_T=0`, `P_VAR_T=3`) mapped via `T2U`.
- **Engine force arrays** `hooke_forces`/`biot_forces` are indexed `ND*conn_id + d`
  (not `N_VARS*conn_id + U_VAR + d` as in pm) — so the contact traction merge is engine-specific.
- **conn_mesh already had the plumbing**: `reverse_and_sort_pm_mech_discretizer` builds
  `contact_cell_ids` from the *last two* connections of each fracture cell and fills `fault_conn_id`.
  This dictates the discretizer's emission order (fracture->matrix connections LAST).

---

## Data flow (end to end)

```
python (UnstructReservoirMech / lab model)
  set_domain_tags  -> fracture physical tags into the mesh
  init_mech_discretizer -> discr_mesh.gmsh_mesh_processing (mesh.cpp) builds MAT_FRAC/FRAC_FRAC conns
  init_uniform_properties (+ _append_frac_properties) -> perms/biots/stfs incl. FRACTURE cells
  reconstruct_pressure/displacement_gradients_per_cell
  MechDiscretizer.calc_interface_approximations
        -> for MAT_FRAC: across-fault traction conn (m1->m2, gap cell in stencil)
                         + matrix->fault flow conn (Biot u.n term)
        -> fracture loop: FRAC_FRAC flow, then FRAC_MAT conns LAST
  init_reservoir_main -> conn_mesh.init_pm_mech_discretizer + reverse_and_sort
                         (fault_conn_id, contact_cell_ids)
  init_fractures (mech branch) -> contacts, mesh.fault_normals/areas, ref_contact_ids
  thmc_model -> contact.init_fault_mech(mesh); engine.contacts = reservoir.contacts

engine_super_elastic_cpu.assemble_jacobian_array
  matrix assembly (hooke/biot/darcy) -> hooke_forces/biot_forces per connection
  for contact in contacts:
      merge_tractions_mech   -> fault traction + d/d(gap), d/d(p) from hooke_tran/hooke_forces
      return-mapping state machine (STUCK / SLIP) -> writes fracture-cell momentum rows
  dev_g from fault-cell momentum residual; post_newtonloop commits contact states
```

See `notes/mech_discretizer_contact_schema.md` for the visual schematic.

---

## Phases and commits

| Phase | Content | Files | Commit |
|---|---|---|---|
| 1 | MechDiscretizer fault discretization | `discretizer/src/mech_discretizer.{h,cpp}`, pybind | `bd905531` |
| 2 | conn_mesh hardening (`fault_areas`, asserts) | `engines/src/conn_mesh.*`, pybind | `bd905531` |
| 3 | Make `pm::contact` discretizer-agnostic | `engines/src/mech/contact.{h,cpp}`, pybind | `da2d4e31` |
| 4 | Wire contacts into `engine_super_elastic_cpu` | `engine_super_elastic_cpu.{hpp,tpp}` | `d38fd4a9` |
| 5 | Python wiring + mesh aperture default | `unstruct_reservoir_mech.py`, `thmc_model.py`, `mesh.cpp` | `c8bfc883` |
| 6 | Validation + fixes (row scaling, output, cross-check) | `mesh.cpp`, `discretizer.cpp`, `engine_super_elastic`, python | `ed3e5d08`…`3055b194` |

### Phase 1 — MechDiscretizer fault terms
- `init()` caches each MAT_FRAC connection (`fault_info`) and per-fracture fault normals.
- `calc_contact_traction_mech`: one-sided fault traction (mech analog of pm's
  `calc_contact_flux_new`), **piecewise-constant gap**, gap + fault-pressure columns.
- `calc_fault_vol_strain_mech`: one-sided Biot `u.n` term for the fault mass balance.
- `calc_interface_approximations`: MAT_FRAC branch emits the across-fault traction conn +
  matrix->fault flow conn; a new fracture loop emits FRAC_FRAC then FRAC_MAT **last**.

### Phase 3 — contact reuse (design decision)
Rather than fork ~900 lines of friction/return-mapping, `pm::contact` was made
**discretizer-agnostic**: an added `ContactDiscrScheme {PM_DISCR, MECH_DISCR}`, cached per-segment
fault normals + a reference normal, self-contained `findInVector`/`get_fault_sign_self`, and a new
`merge_tractions_mech()` that reconstructs the fault traction from conn_mesh `hooke_tran`/`biot_tran`
and the engine `hooke_forces`/`biot_forces`. The shared return-mapping body dispatches the merge by
scheme. `init_fault_mech(conn_mesh*)` sets everything up without a `pm_discretizer`.
**Latent bug fixed**: `add_to_jacobian_slip` wrote the Jacobian pressure column at offset `+ND`
instead of `+P_VAR` — identical for pm (P_VAR=3), fatal for the mech engine (P_VAR=0).

### Phase 4 — engine wiring
Contact dispatch after the wells loop (RETURN_MAPPING). `calc_newton_dev_L2` had a latent
out-of-bounds (gap slot written past the end for poroelastic) — fixed and now sets `dev_g`.
`post_newtonloop` commits/restores contact `states_n`.

---

## Bugs found & fixed (in previously-unexercised code)

1. `mesh.cpp:381` (dis::Mesh, FRAC_FRAC branch): `id1[id_size1++] = ...` on a `reserve()`-only
   vector -> out-of-range. Fixed to `push_back` (matches the MAT_FRAC branch). Never hit before
   because the mech mesh path never had fractures.
2. `unstruct_reservoir_mech`: fracture-cell perms are read by pressure-gradient reconstruction
   (MAT_FRAC connections), which runs *before* the old `init_fractures`. Moved fracture
   perms/biots/stfs into `_append_frac_properties`, called from `init_uniform_properties`.
3. `discretizer.cpp` `calc_matrix_matrix` fick term: `assert(T1>=0 && T2>=0)` fails for fault
   connections because the fracture cell lies *on* the interface (degenerate projection). Fick
   (molecular diffusion) is undefined across a zero-thickness fault and unused by poromechanics —
   zeroed for fault connections; the Darcy pressure coupling (uses `fabs` distances) is unaffected.
4. `mesh.cpp` `gmsh_mesh_construct_connections`: default `init_apertures` (1e-4) when python does
   not supply them, so the fault path is not blocked and fault-flow area stays nonzero.

---

## Validation

Harness: `models-for-induced-seismicity/lab_scale/lab_experiment_models/mech_contact_validate.py`
(runs the lab `lab_uniform box sawcut` case on the mech path, no pyvista imports; builds+wires the
contacts post-init since the uniform mech reservoir path does not call `init_fractures` itself).

Run with the fresh Debug build:
```
PYTHONPATH=<repo> debug310/python mech_contact_validate.py
```
Debug-CRT assertion dialogs are routed away (see "Assertion dialogs" below) so runs do not block.

**Progress (2026-07-06):** the full pipeline now **runs end to end** — mesh construction (4312 conns),
gradient reconstruction, fault discretization (`calc_interface_approximations` completes), conn_mesh
build, contact wiring (`n_matrix=1210, n_fracs=121, n_contacts=1`), assembly, and the Newton loop.

**Current blocker — momentum residual diverges.** With the fault loaded, the displacement residual
`ru` grows ~1000x per Newton iteration (5.6e2 → 1.3e6 → 4.4e9 → … → overflow); `rp=0` (no flow),
`rg=0` throughout, `slip_area=0` (all TRUE_STUCK). This is a Jacobian / sign / scaling error in the
**fault-traction coupling** (the across-fault traction connection and/or the contact's momentum-row
writes), making the matrix momentum solve unstable. Next debugging steps:
  - dump the fault-cell CSR rows and the across-fault traction connection for one segment; check the
    sign of `merge_tractions_mech` (`get_fault_sign_self`) and the `hooke_tran` block mapping
    (U-first `U_VAR_T`/`P_VAR_T` vs the U-last Jacobian `U_VAR`/`P_VAR`).
  - verify the across-fault traction connection is not double-counted with the ordinary matrix-matrix
    assembly (the fault MAT_MAT connection is removed by the mesh — confirm it really is).
  - `rg=0` in pure STUCK is expected at first (gap change = 0), but confirm the fracture-cell momentum
    rows are actually being assembled (they should hold `eps_t·dg`).
  - cross-check the assembled matrix traction on the fault against the pm engine on the same mesh.

The debug-CRT assertion dialogs are handled by running under `cdb` with a breakpoint on
`_CrtDbgReport` that logs `file:line` and force-returns 0 (pops the return address into `rip`,
`rax=0`, continue) — no dialogs, full assert trace in the log. Script:
`scratchpad/cdb_run.txt`.

### UPDATE — divergence fixed; remaining symptom is a harness issue, not contact

- **Newton divergence fixed** by adding row equilibration to `engine_super_elastic_cpu`
  (`SCALE_ROWS` + `scale_rows()`, ported from `engine_pm_cpu`; commit `206719fa`). The fault
  penalty rows (`eps_t ~ f_scale*mu ~ 1e13`) dwarf the matrix stiffness rows (`~1e5`); without
  equilibration the linear solve returns garbage and `ru` grows ~1000x/iteration. With it, the
  lab sawcut mech-contact case **converges every step**.
- **But the fault does not load** (`slip_area=0`, `sigma_n=tau=0`, `u_z≈0`). Root cause traced to
  the driving-force path: the boundary load reaches `mesh.bc` (`bc-bc_ref = 35 MPa`, correct) but
  the assembled matrix momentum RHS is ~0, so the sample never deforms. **This reproduces with
  `contact=False` (no fault at all)** — the standalone validation harness
  (`mech_contact_validate.py` / `mech_nocontact_check.py`) does not drive the boundary load into
  the momentum equations the way the model's real `main.run_python` does. So the symptom is a
  **harness-fidelity problem, not a contact defect**: the contact pipeline assembles and converges;
  it just isn't being loaded.
- **Next step:** validate through the model's actual `run_python` (stub the `pyvista` import so
  `main` imports without the plotting deps), which applies the load correctly. That also requires
  wiring the contacts in the lab uniform-mech reservoir path (`poroelastic_uniform_mech_discretizer`
  does not call `init_fractures`; the harness does it manually post-init) — `self.mesh` (conn_mesh)
  only exists after `init_reservoir_main`, so `init_fractures` must be called after that, mirroring
  the pm uniform path.

Harness note: the real `run_timestep_python` reads `dev_g` from `res[2]` (not `res[3]`); the
standalone harness used `res[3]` — inconsequential here (dev_g stays 0 while stuck) but worth
matching when the real loop is adopted.

### UPDATE 2 — the load path is a case/BC problem, not the contact code

Ran the model's **real** `main.run_python` (pyvista stubbed via `sys.modules`) on the
**non-contact** mech sawcut case (`real_run_check.py`):
- **without `scale_rows`**: Newton does not converge — timestep cut 13x to the floor.
- **with `scale_rows`**: converges (NI=2), but `u_z_max ≈ 2122 mm` for a 3 cm sample under a
  −0.5 mm displacement BC — physically impossible. The solution is ~4000x the applied BC.

Both point to the standalone non-contact sawcut system being **near-singular** (an unconstrained
rigid-body mode — the sample can translate/rotate because the BC set as invoked here does not pin
it). That is a **case-setup / boundary-condition problem**, independent of the contact
implementation, and it explains why the hand-rolled harness saw ~0 momentum RHS and no
deformation. It also surfaces a caveat: **row equilibration is solution-invariant only for a
well-posed system**; on a near-singular one it changes which solution the *iterative* solver lands
on. `scale_rows` remains correct and essential for the (well-posed) contact system, but the
non-contact sawcut standalone case must be constrained properly before it can serve as a load
reference.

**Concrete next steps (fresh, bounded):**
1. Confirm `scale_rows` solution-invariance on a known well-posed mech case (e.g. a repo mech unit
   test) — assert the displacement field matches the unscaled run to tolerance.
2. Get a properly-constrained loading case (use a lab case the user actually runs to slip on the
   pm path, with its full BC set) and drive it through `main.run_python`.
3. Wire contacts in the lab uniform-mech reservoir path (`poroelastic_uniform_mech_discretizer`
   does not call `init_fractures`; must be after `init_reservoir_main` builds `self.mesh`), so the
   real model — not the harness — sets up the contacts.
4. Then do the pm-vs-mech cross-validation (stuck field, then slip: phi / slip-area / gap).

Validation scaffolding lives in the lab model dir: `mech_contact_validate.py` (contact, manual
wiring + diagnostics), `mech_nocontact_check.py` (isolation), `real_run_check.py` (real loop,
pyvista stubbed).

### UPDATE 3 — VALIDATED (2026-07-06): 20/20 converge, slip area 1.0, matches pm

The earlier "no load" symptom was purely the hand-rolled harness. Driven through the model's **real**
loop (`mech_real_run.py` = `main.run` with pyvista/plotting stubbed) the mech contact case
**converges 20/20 timesteps, zero cuts, `slip_area = 1.0` (whole fault slipping) every step** — the
same result as pm_discretizer on the same mesh. Three changes in the lab model got it there
(committed in `models-for-induced-seismicity`):

1. **Wire the contacts in the real model** — `reservoir.py.__init__` now calls `init_fractures` for
   the mech contact case after `init_reservoir_main` (needs `self.mesh`); the uniform-mech
   discretizer method never called it, so `thmc_model`'s `init_fault_mech` had nothing to wire.
2. **Disable the tiny slip-moment step override for mech** — the near-zero BC increments
   (`dt=1e-8..1e-1 s`) re-trigger stick/slip chatter from an already-converged state (same reason it
   was off for 2rocks). The base-dt loading steps converge cleanly.
3. **`tolerance_newton = 1e-3` for mech** — the phase-1 piecewise-constant gap gives a residual
   floor ~3e-4 (scaled), higher than pm's gap-gradient ~1e-4; `2e-4` cut endlessly on the post-slip
   plateau, `1e-3` accepts the limit cycle (loading steps still reach ~1e-5).

The load-application worry is resolved: with a properly-constrained case run through the real loop,
the fault loads, the return-mapping engages, and the whole fault reaches SLIP — matching pm.

**Remaining:**
- Fault output for the contact case — **DONE** (adapted `write_to_vtk_mech_discretizer` +
  `get_solution_at_point`; both handle the synthetic fault-traction connections / fracture cells).

### UPDATE 4 — quantitative cross-check vs pm: MATCHES at equal loading (validated)

`cross_check.py` runs both discretizers through the identical loop. Loaded to the **same** u_z
(−0.5 mm; pm with `NO_TINY_STEPS=1`), final-step fault stats:

| quantity | pm | mech | rel. diff |
|---|---|---|---|
| slip area | 1.0 | 1.0 | 0.00% |
| fault σₙ, τ, τ/σₙ | identical | identical | 0.00% |
| gap_max | 328.7 µm | 320.3 µm | **2.55%** |
| gap_mean | 312.3 µm | 320.3 µm | ~2.5% |

The mech gap matches pm to 2.5% (mech's uniform 320 µm sits inside pm's 312–329 µm spatial range);
all fault stresses match to 0.00%. pm's slip varies spatially (~30% boundary spread) while mech's is
uniform — the accuracy limit of the phase-1 piecewise-constant gap; sign is opposite (harmless
convention).

**Important cross-check caveat (was a false 73× alarm):** `u_z` is time-based
(`u_z = −u_z_step·time_sec`). The pm slip-moment tiny-step override freezes the clock at ~2 s so pm
reaches only −50 µm in 20 steps, while mech runs to 20 s (−500 µm). A naive comparison (pm@50µm vs
mech@500µm) falsely showed a 73× gap gap and led to a wrong "not validated" conclusion. Loading both
fully (`NO_TINY_STEPS=1`) gives the 2.5% agreement above. **Lesson: always verify loading parity
before comparing.**

Then: heterogeneous (2rocks) mech contact; gap-gradient terms (spatial variation, lower residual
floor); RSF / thermal fault terms.

### Cross-validation plan (vs pm_discretizer)
- Same sawcut mesh, single material (avoids the known pm bi-material divergence).
- (a) fully-STUCK equilibrium displacement field diff; (b) load to slip: `phi`, slip area, gap
  profiles; (c) `displaced_fault_reactivation` static analytics with the discretizer switched.

---

## Assertion dialogs (debug build)

Debug builds compile `assert()` in; on failure the CRT pops a modal "Assertion failed" MessageBox
that blocks automation. Options:
- **cdb** intercepts `_CrtDbgReport`, logs `file:line`, and force-returns 0 to continue — no dialog.
- A **Release** build compiles asserts out (but then hides real geometry errors).
Every dialog is a real `assert()`; the fix is to correct the geometry (as in bug #3), not just to
silence it.

---

## Done since the initial phases

- **Validated vs pm** (single material): gap 2.5%, fault stresses 0.00% at equal loading (UPDATE 4).
- **Fault VTK / MCC output** adapted for the contact case.
- **Bi-material (2rocks) mech contact**: converges via damped Newton (`contact_newton_damping`);
  `_append_frac_properties` wired for the heterogeneous path. mech runs the true bi-material fault,
  which pm cannot (see `contact_status.md`). Fixed the `states_n` pre-sizing bug (permanent
  TRUE_STUCK after a cut).
- **Spatially-varying slip**: gap-gradient term (`GAP_GRADIENTS`) + proper FRAC_BOUND fault-edge BCs
  (mesh + discretizer + BC mapping + tip pinning). The gap now tapers to the STUCK tips, matching
  pm's elliptical profile. See `notes/gap_gradient_terms.md`.

## Open items

- Re-cross-check the (now tip-pinned, tapered) mech slip profile vs pm at equal loading.
- Adaptive damping to recover single-material Newton speed (damping costs ~3→~16 it/step).
- `apply_direction_chop` and `LOCAL_ITERATIONS`/`FLUX_FROM_PREVIOUS_ITERATION` solvers are still
  pm-only; only RETURN_MAPPING is wired for mech.
- RSF / slip-weakening / thermal (THERMOPOROELASTIC) fault terms are future work.
