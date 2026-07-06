# Contact mechanics (fault slip) for the mech_discretizer path

**Branch:** `ilshat/mech_discretizer_contact` (repo `open-darts_THM_vs_proxy`)
**Goal:** add frictional fault-slip contact mechanics to the `mech_discretizer` +
`engine_super_elastic_cpu` path, poroelastic case first, static friction + RETURN_MAPPING solver.
Until now contact existed only for `pm_discretizer` + `engine_pm_cpu`.

Status date: 2026-07-06. **Implementation complete (6 phases), validation in progress.**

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
| 6 | Validation fixes (in progress) | `mesh.cpp`, `discretizer.cpp`, python | `ed3e5d08`, wip |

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

## Open items

- Complete the assembly / Newton solve and the pm cross-validation (Phase 6).
- Heterogeneous (2rocks) mech contact: `_append_frac_properties` for the heterogeneous property
  path needs `idata` (currently uniform only).
- `apply_direction_chop` and `LOCAL_ITERATIONS`/`FLUX_FROM_PREVIOUS_ITERATION` solvers are still
  pm-only; only RETURN_MAPPING is wired for mech.
- RSF / slip-weakening / thermal (THERMOPOROELASTIC) fault terms are future work.
