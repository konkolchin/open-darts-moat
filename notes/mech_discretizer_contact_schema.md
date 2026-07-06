# mech_discretizer contact — visual schema

Interactive version: an Artifact was generated (see the studio schema). This file is the durable
ASCII companion.

## 1. Gap unknowns live in the fracture cells' displacement DOFs

```
 cell blocks:  [ 0 ................ n_matrix ) [ n_matrix ...... n_matrix+n_fracs )
               |      matrix cells           | |     fracture (fault) cells       |
               |  P, Ux, Uy, Uz  per cell    | |  P, Ux, Uy, Uz  per cell         |
                                                          \______  ______/
                                                                 \/
                                              the 3 displacement DOFs = the SLIP GAP
                                              contact equations overwrite these momentum rows
```

## 2. Two engines, opposite variable order  (the main source of indexing bugs)

```
 engine_pm_cpu (reference)         engine_super_elastic_cpu (new target)
 N_VARS = 4                        N_VARS = 4
   0  Ux   U_VAR = 0                 0  P    P_VAR = 0
   1  Uy                             1  Ux   U_VAR = 1
   2  Uz                             2  Uy
   3  P    P_VAR = 3                 3  Uz
 forces:  N_VARS*conn + U_VAR + d  forces:  ND*conn + d       (different stride!)
 trans block order == sim order    trans block U-first: NT=4, U_VAR_T=0, P_VAR_T=3  (mapped via T2U)
```

Latent bug this exposed: `add_to_jacobian_slip` wrote the pressure column at `+ND` instead of
`+P_VAR`. Same value for pm (P_VAR=3=ND), fatal for mech (P_VAR=0). Fixed.

## 3. Data flow

```
 PYTHON
   set_domain_tags  ─ fracture tags → mesh
   init_mech_discretizer ─ gmsh_mesh_processing → MAT_FRAC / FRAC_FRAC connections
   init_uniform_properties + _append_frac_properties ─ perms/biots/stfs incl. FRACTURE cells
   reconstruct_pressure/displacement_gradients_per_cell
        │
        ▼
 DISCRETIZER  MechDiscretizer.calc_interface_approximations
   per fault face:
     ├─ across-fault TRACTION conn   m1→m2 , gap cell in stencil          [mechanics]
     └─ matrix→fault FLOW conn       Biot u·n into the fault mass balance  [flow]
   fracture loop: FRAC_FRAC flow, then FRAC_MAT conns  ── emitted LAST ──┐
        │                                                                 │ (conn_mesh relies on this)
        ▼                                                                 │
 CONN_MESH  init_pm_mech_discretizer → reverse_and_sort  ◄────────────────┘
   last two conns of each fracture cell → contact_cell_ids, fault_conn_id
   carries fault_normals / fault_areas
        │
        ▼
 PYTHON  init_fractures (mech) → contacts, fault_normals/areas, ref_contact_ids
         thmc_model → contact.init_fault_mech(mesh); engine.contacts = reservoir.contacts
        │
        ▼
 ENGINE  engine_super_elastic_cpu.assemble_jacobian_array
   matrix assembly → hooke_forces / biot_forces  per connection
   for contact in contacts:                       ┌───────────── RETURN MAPPING ─────────────┐
       merge_tractions_mech ── rebuild τ, ∂τ/∂gap, ∂τ/∂p from hooke_tran + hooke_forces       │
       trial & yield  φ = |τ_t| − μ·σ_n     (rotate to fault-local basis)                     │
       STUCK: penalise gap change      SLIP: return-map the tangential traction               │
       write fracture cell's 3 momentum rows;  dev_g += residual there                        │
                                                  └──────────────────────────────────────────┘
   post_newtonloop: commit / restore contact states across Newton steps
```

## 4. Fick geometry fix (bug #3)

```
 matrix–matrix face (normal case)          matrix–fracture face (fault)
   x1 ───►│◄─── x2                            x1 ───►│  x2 (fracture cell sits ON the face)
          │ conn.c                                    │ conn.c ≈ x2
   T1 = (c−x1)·n / |..|²  ≥ 0                  T1 ≥ 0
   T2 = −(c−x2)·n / |..|² ≥ 0  ✓               T2 = −(c−x2)·n/|..|²  → NEGATIVE  ✗  assert fires
```

Molecular diffusion (Fick) across a zero-thickness fault is undefined and unused by poromechanics,
so the Fick term is zeroed for fault connections; the Darcy pressure coupling (uses |distance|) is
untouched.
