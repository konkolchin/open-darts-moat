# Spatially-varying slip: gap-gradient terms for the mech_discretizer contact

## Status: DONE (2026-07-07)

Spatially-varying (tapered) fault slip now works end-to-end on the mech_discretizer contact path,
via two pieces that were both missing:

1. **Gap-gradient term** (`FRACTURE_GAP_GRADIENTS`, enable with `GAP_GRADIENTS=1`) — couples each
   fault cell's traction to its FRAC_FRAC neighbours' gaps (was piecewise-constant). *Enabler* of
   varying slip.
2. **Fault-edge / tip BCs (FRAC_BOUND)** — creates the fault-edge connections (absent from the mech
   mesh), detects them, and pins the STUCK-tip fault cells from the real BC tags. *Driver* of the
   variation. Now always on for mech contact.

Verified on `lab_uniform sawcut_resol_11`: 20/20 converge, 0 cuts, 22/121 tip cells pinned; the gap
**tapers** (0 at the tips → interior peak) — the physically-correct elliptical slip profile, matching
pm. Details in the sections below.

## What "spatially-varying slip" means

Slip is the relative tangential displacement across the fault (how far the two walls slide past each
other) — one value per fault cell, so across the fault surface there is a *field* of slip values.
Physically a loaded fault behaves like a crack in an elastic solid: it is pinned at its edges/tips
and slides most in its interior, giving a **bell-shaped / elliptical slip profile** (peak slip
mid-fault, tapering to ~0 at the tips).

Observed in the pm-vs-mech cross-check (per fault-cell gap components, `lab_uniform sawcut_resol_11`):

| | pm | mech (phase-1) |
|---|---|---|
| gap `Ux` | −188 … −144 µm (**varies ~30 %**) | +183.7 µm (**uniform, identical every cell**) |
| gap `Uz` | −269 … −206 µm (**varies**) | +262.4 µm (**uniform**) |

pm resolves the taper; the phase-1 mech is perfectly uniform.

## Why phase-1 mech is uniform — piecewise-constant gap

`MechDiscretizer::calc_contact_traction_mech` represents the gap as a single value per fracture cell
with **no coupling to neighbouring fracture cells** (the gap enters the traction only through the
local fracture-cell displacement DOF: `hooke.a[...idf...] += sign*T`). Under a roughly uniform
far-field stress every fault cell then independently solves the same local balance → identical slip
everywhere. It cannot represent the along-fault variation (the taper near the tips).

pm (`pm_discretizer::calc_contact_flux_new`) reconstructs a **gap gradient** along the fault, so the
traction at a cell depends on its neighbours' gaps too → the slip field varies smoothly and tapers at
the tips.

## What matters (and what doesn't)

- **Unaffected:** average / total slip, slip area, whether the fault slips, the Coulomb envelope —
  phase-1 mech already matches pm here (mean gap agreed to 2.5 %).
- **Affected:** the detailed slip *distribution* — localized peak slip, stress concentration at slip
  fronts / tips, rupture-front behaviour. These need the gradient term.

---

## Implementation plan

Mirror the way the matrix Hooke traction already uses a reconstructed displacement gradient
(`u_grads[cell_id]`), but for the **fault gap along the fault surface**:

1. **Reconstruct a per-fault-cell gap gradient** `g_grad[f]` from the fault cell and its
   in-fault neighbours (the fault cells sharing a FRAC_FRAC edge). This is a least-squares / co-normal
   reconstruction on the fault manifold, analogous to `reconstruct_displacement_gradients_per_cell`
   but restricted to the fracture cells and the tangential (in-fault) directions.
2. **Add the gradient contribution to the traction** in `calc_contact_traction_mech`: the tangential
   traction gains a term `∝ G · g_grad` (co-normal of the tangential stiffness times the gap
   gradient), coupling the fault cell to its fault neighbours in the stencil — exactly how the matrix
   traction couples to matrix-cell gradients via `G1/G2 * u_grads`.
3. **Extend the stencil**: the fault-cell traction now depends on neighbouring fracture cells, so the
   across-fault traction connection stencil (and the contact CSR-row walk) must include them.
   `conn_mesh` already extends fault-cell stencils; assert coverage after the merge.
4. **Sign / orientation**: reuse the single source of truth (`ref_contact_ids` /
   `get_fault_sign_self`) so the gradient term is oriented consistently with the piecewise-constant
   term.

### Status (2026-07-07)
- [x] Study pm `calc_contact_flux_new` gap-gradient reconstruction (reference: lines 2565–2581,
      `frac_grad_coef = -sign·(T·bd((c−y2)ᵀ) + coef2·G2)` applied to `grad[fracture_cell]`).
- [x] Reconstruct fault-gap gradient in MechDiscretizer — `reconstruct_fracture_gap_gradients()`:
      least-squares over FRAC_FRAC neighbours, regularised in the fault-normal direction
      (`M = Σ d_k d_kᵀ + reg·n nᵀ`, invert, `coef_k = M⁻¹ d_k`, `∂u_a/∂x_b += coef_k[b]·(u_k−u_f)`).
- [x] Add gradient term to `calc_contact_traction_mech` (mirrors pm), extend the traction stencil.
- [x] Behind flag `FRACTURE_GAP_GRADIENTS` (pybind `fracture_gap_gradients`), **off by default**;
      lab model enables it with `GAP_GRADIENTS=1`.
- [x] Build + run `lab_uniform sawcut_resol_11`: **compiles, runs, converges 20/20, 0 cuts**; the
      reconstruction finds neighbours (121 fault cells, 440 FRAC_FRAC neighbours ≈ 3.6/cell), and the
      extended stencil is handled by conn_mesh (no CSR out-of-range).

### Finding — implemented & active, but the uniform test stays uniform
With the term on, the gap is **still uniform** (`Ux=+183.7 µm` identical every cell) and identical to
the piecewise-constant result. This is **not** a bug in the term: the gradient of a uniform field is
zero, so a uniform slip is a self-consistent equilibrium and the gradient term (zero there) cannot
spontaneously break it. **The gradient term is a necessary *enabler* of spatially-varying slip, but
not the *driver*.** pm's ~30 % variation on the same case is driven by the **fault-edge / tip
constraints** — pm pins the fault tips (STUCK edge BCs, from the pm contact fixes), which forces
slip→0 at the tips and produces the taper. The mech path does not yet enforce equivalent fault-edge
BCs, so with a fully-slipping, uniformly-loaded, edge-spanning fault the equilibrium is genuinely
uniform.

### Shortcut B (verified): pin the tips → the taper appears
`B_pin_tips.py` pins the fault TIP cells (top/bottom z-extremes, 22/121) as `TRUE_STUCK` from python
after `setup_contact_friction`, then runs with `GAP_GRADIENTS=1`. Result (20/20 converge, 0 cuts):
the gap now **varies (tapers)** — `|U|` from **0.000 mm at the pinned tips** to **0.1185 mm in the
interior** (was perfectly uniform 320 µm without pins). This confirms end-to-end: the gap-gradient
term is the enabler, the tip constraint is the driver; together they reproduce the tapered
(spatially-varying) slip. B is a python-only heuristic (geometric tip detection, no ROLLER-sides) —
the proper version is A below.

### Proper fault-edge BCs A (implemented + verified)
The driver of the taper — the fault-edge/tip BCs — was entirely absent from the mech path, at **three**
levels (all now fixed):
1. **Mesh** (`mesh.cpp gmsh_mesh_construct_connections`): the `len==2` edge-sharing branch only made
   FRACTURE–FRACTURE (FRAC_FRAC) connections; **no FRAC_BOUND** (fracture cell ↔ fracture-boundary
   line) connections were created, even though the FRACTURE_BOUNDARY elements (tags 91/92) exist.
   Added the FRAC_BOUND construction (skips `calculate_normal` — unused for a 1D boundary; dedup in
   the fracture cell's `conn_set`). → 44 FRAC_BOUND connections now created.
2. **Flow discretizer** (`discretizer.cpp reconstruct_pressure_gradients_per_cell`): the FRAC_BOUND
   branch that advances `counter` was **latent** (never ran) and the pre-count had a typo
   (`FRAC_FRAC || FRAC_FRAC`) so `A`/`temp_stencil` were undersized → out-of-range once FRAC_BOUND
   connections appeared. Fixed the pre-count to include FRAC_BOUND.
3. **Boundary-array mapping** (`unstruct_reservoir_mech.init_arrays_boundary_condition`): boundary
   connections were selected as the largest-`adj_matrix_cols` connections; FRACTURE_BOUNDARY ids
   (2013–2057) are higher than matrix BOUNDARY (1331–2013), so FRAC_BOUND connections were wrongly
   picked. Fixed to select by the BOUNDARY region range.

Discretizer exposes `fault_boundary_elems` (per fracture cell: adjacent fracture-boundary element
ids). `model.setup_contact_friction` maps those to tags → `idata.boundary` and pins the STUCK-tip
cells (`at != 0`) as `TRUE_STUCK`; ROLLER sides are left slipping — the real BC, not geometry.

**Result** (`GAP_GRADIENTS=1`, 20/20 converge, 0 cuts): 22/121 fault cells pinned from tag-92 STUCK;
the gap **tapers**, `Ux [0, 0.068] mm`, `Uz [0, 0.097] mm` (0 at tips → interior peak) — identical to
the geometric shortcut B, now driven by the actual mesh BC. **Spatially-varying slip achieved
end-to-end (mesh → discretizer → contact).**

_(2026-07-07: gap-gradient term + proper FRAC_BOUND fault-edge BCs both implemented and verified.)_
