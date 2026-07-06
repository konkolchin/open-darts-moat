# MR: Contact mechanics (fault slip) for the mech_discretizer path

**Branch:** `ilshat/mech_discretizer_contact`
**Scope:** poroelastic, static friction, RETURN_MAPPING solver.

## Summary

Adds frictional fault-slip contact mechanics to the `mech_discretizer` +
`engine_super_elastic_cpu` path. Contact previously existed only for `pm_discretizer` +
`engine_pm_cpu`; the mech path asserted `frac_cells_tot == 0`. The `pm::contact` friction state
machine is **reused** (made discretizer-agnostic) rather than forked.

**Status: validated on the sawcut case.** On the same mesh (`lab_uniform box sawcut`, single
material), loaded to the same displacement, both discretizers converge 20/20 timesteps and match:
slip area and all fault stresses to 0.00%, and the **slip magnitude (gap) to 2.5%** (see cross-check
below). Poroelastic + static friction + RETURN_MAPPING; further physics (heterogeneous, RSF, thermal)
is future work.

## Motivation

`mech_discretizer` is used for the thermal / heterogeneous lab-scale models and is the path we want
for induced-seismicity work, but it had no fault support. This MR brings it to parity with the pm
path for the poroelastic, static-friction case, keeping a single friction/return-mapping
implementation shared by both discretizers.

## Design

- **Gap unknowns** are the three displacement DOFs of the fracture cells (blocks
  `[n_matrix, n_matrix + n_fracs)`); contact equations own those momentum rows.
- **`pm::contact` made discretizer-agnostic** (`ContactDiscrScheme {PM_DISCR, MECH_DISCR}`): it
  caches its own per-segment fault normals + a reference normal, and gains `merge_tractions_mech()`
  that reconstructs the fault traction from the mech engine's force layout. The shared
  return-mapping body dispatches the traction merge by scheme. `init_fault_mech(conn_mesh*)` sets it
  up without a `pm_discretizer`.
- **Variable-ordering awareness** (the main source of subtle bugs): `engine_pm_cpu` is U-first
  (`U_VAR=0, P_VAR=3`), `engine_super_elastic_cpu` is U-last (`P_VAR=0, U_VAR=1`) while its
  transmissibility blocks are U-first (`NT=4, U_VAR_T=0, P_VAR_T=3`, mapped via `T2U`). Force arrays
  are indexed `ND*conn + d` (not `N_VARS*conn + U_VAR + d`).

## Changes by component

### discretizer
- `mech_discretizer.{h,cpp}`: `FaultConnInfo`/`fault_info`, per-fracture `fault_normals`,
  `ref_contact_ids`, `get_fault_sign`. `calc_contact_traction_mech` (one-sided fault traction,
  piecewise-constant gap, gap + fault-pressure columns), `calc_fault_vol_strain_mech` (Biot `u·n`
  fault term). `calc_interface_approximations`: MAT_FRAC emits the across-fault traction connection
  (`m1→m2`, gap cell in stencil) + matrix→fault flow connection; fracture loop emits FRAC_FRAC then
  FRAC_MAT **last** (conn_mesh convention).
- `discretizer.cpp` `calc_matrix_matrix`: zero the **Fick** (molecular-diffusion) term for fault
  connections — its `T1,T2 ≥ 0` two-point assert is geometrically invalid when a fracture cell lies
  *on* the fault; Darcy pressure coupling (uses `fabs` distances) is unaffected.
- `mesh.cpp`: (a) default `init_apertures` (1e-4) when python doesn't supply them, so the fault
  path is not blocked; (b) fix the FRAC_FRAC branch (`id1.push_back` instead of `id1[i++] =` on a
  `reserve()`-only vector — out of range; never hit before because the mech mesh path never had
  fractures).

### engines
- `mech/contact.{h,cpp}`: `ContactDiscrScheme`, cached `seg_normals`/`ref_normal`,
  `get_fault_sign_self`, `findInVector`, `merge_tractions_mech`, `init_fault_mech`. **Fix latent
  bug**: `add_to_jacobian_slip` wrote the Jacobian pressure column at `+ND` instead of `+P_VAR` —
  identical for pm (P_VAR=3), fatal for the U-last mech engine (P_VAR=0).
- `mech/engine_super_elastic_cpu.{hpp,tpp}`: contact dispatch after the wells loop (RETURN_MAPPING);
  `dev_g` wired from the fault-cell momentum residual; contact `states_n` committed/restored in
  `post_newtonloop`. **Row equilibration** added (`SCALE_ROWS`/`scale_rows()`, ported from
  `engine_pm_cpu`) — essential: the fault penalty rows (`eps_t ~ 1e13`) dwarf the matrix stiffness
  rows (`~1e5`), so without it the linear solve diverges ~1000x/iteration.
- `conn_mesh.{h,cpp}`: `fault_areas`; asserts that the `contact_cell_ids` picks are `< n_matrix`.
- pybind: expose `init_fault_mech`, `mu_rock`, `young_rock` (contact); `scale_rows`, `fault_areas`.

### darts (python)
- `reservoirs/unstruct_reservoir_mech.py`: `init_fractures` mech branch (contacts, `fault_normals`/
  `fault_areas`, `ref_contact_ids`); `_append_frac_properties` appends fracture-cell perms/biots/stfs
  **before** gradient reconstruction (MAT_FRAC connections read fracture perms).
- `models/thmc_model.py`: mech branch wires `contact.init_fault_mech(mesh)` and the U-last/U-first
  index attributes, then `engine.contacts = reservoir.contacts`.

## Validation — pm vs mech cross-check

Case: `lab_uniform box sawcut_resol_11 contact=True`, single material, static friction μ = 0.6,
20-step synthetic loading. Both discretizers driven through the identical model loop
(`cross_check.py`, in the lab model dir).

Both **loaded to the same displacement** (u_z = −0.5 mm; pm run with `NO_TINY_STEPS=1` — see note):

| quantity | pm | mech | rel. diff |
|---|---|---|---|
| timesteps converged | 20/20 | 20/20 | — |
| slip area | 1.0 | 1.0 | **0.00%** |
| fault σₙ, τ, τ/σₙ | identical | identical | **0.00%** |
| gap_max | 328.7 µm | 320.3 µm | **2.55%** |
| gap_mean | 312.3 µm | 320.3 µm | ~2.5% |

The mech contact matches pm: slip area and all fault stresses to 0.00%, gap to 2.5% (mech's uniform
320 µm sits inside pm's 312–329 µm spatial range). pm's slip varies spatially (~30% boundary spread)
while mech's is uniform — the accuracy limit of the phase-1 **piecewise-constant gap** (pm uses gap
gradients); sign is opposite (harmless reference-side convention).

**Loading-parity caveat:** `u_z` is time-based (`u_z = −u_z_step·time_sec`), and the pm "slip-moment"
tiny-step override freezes the clock at ~2 s (u_z ≈ −50 µm) while mech runs to 20 s (−500 µm). A naive
cross-check compares pm@50µm vs mech@500µm and falsely shows a ~73× gap gap; load both fully
(`NO_TINY_STEPS=1`) for the apples-to-apples comparison above.

## Known limitations / follow-ups

- Poroelastic only; heterogeneous (2rocks) mech contact needs `_append_frac_properties` wired for
  the heterogeneous property path (needs `idata`).
- **Piecewise-constant gap** (phase 1): the return-mapping residual floor is ~3e-4 (scaled) vs pm's
  gap-gradient ~1e-4 — the lab model relaxes `tolerance_newton` to 1e-3 for mech. Gap-gradient terms
  would lower the floor.
- RETURN_MAPPING only (no `apply_direction_chop` / local-iteration solvers for mech yet).
- RSF / slip-weakening / thermal (THERMOPOROELASTIC) fault terms are future work.

## Test / reproduce

```
# lab-scale model (models-for-induced-seismicity):
run(discretizer='mech_discretizer', case='lab_uniform', mesh='box',
    subcase='sawcut_resol_11', contact=True)
# -> 20/20 converge, slip area 1.0; solution*.vtu + face_forces*.vtu written.
```

See `notes/mech_discretizer_contact.md` (full writeup) and
`notes/mech_discretizer_contact_schema.md` (schematic).
