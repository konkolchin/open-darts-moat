# Fix: coupled HM contact run of the lab homog cylinder

_2026-12-02. Lab model (models-for-induced-seismicity), case `lab_uniform Dinantian_sawcut cylinder`,
mech_discretizer contact, two-way coupled HM. Background analysis: [matrix_symmetry.md](matrix_symmetry.md)
sections 2–6._

## In brief

- **Symptom.** The coarse homog cylinder failed at about 0.0023 days with every linear solver, Pardiso
  included. The step-start flow residual and the pressure grew ×2.2–2.4 per step in the matrix cells
  next to the fault.
- **Cause.** In `MechDiscretizer::calc_fault_vol_strain_mech`, the volumetric strain (Biot) term of a matrix
  cell at its fault face used the face displacement *minus the cell displacement*, Bᵀn·(u_face − u_cell).
  The cell's other faces use the full u_face. With mixed forms, a rigid translation of the whole body
  changes the volume of every cell touching the fault. That is non-physical, and it makes the coupled
  system unstable.
- **Fix.** One line: add Bᵀn on the cell's own displacement entries, so the fault face also uses u_face.
  The fault cell's mass row uses the same term with the opposite sign and is corrected by the same line.
- **Result.** The coarse homog cylinder finishes all 49 steps with FS-CPR-G and with Pardiso, and the two
  agree to 1.4·10⁻⁷. The rigid-translation response drops from 0.41 to 10⁻¹⁵. Every mech contact mesh
  had the defect; only the coarse cylinder's time step put the spurious mode in the range where implicit
  Euler amplifies it.
- **Open.** pm_discretizer has the same omission (`calc_contact_flux_new` leaves out `A1_tilde`). It is
  not fixed yet.

## Why the old term is non-physical

![schematic](figures/fix_cyl_schematic.png)

_Figure 1. Left: two cells on either side of the fault shift together by a uniform u along the fault
normal. Right: the face contributions Bᵀn·u A to the volumetric strain of cell R. With u_face on every
face (fixed), the fault face cancels the outer face and the strain is zero, because Σ n A = 0 over a
closed cell. With u_face − u_cell on the fault face (old), that face gives 0 under a rigid motion. The
sum becomes −Bᵀn_f A_f·u: cell R appears to dilate and cell L, whose fault normal points the other way,
appears to compress._

A rigid motion must not change any cell's volume, so it must not drive any fluid flow. In the old code it
did, but only in the cells that touch the fault. The momentum rows still carried the consistent Biot
pressure term, so the mass rows of these cells no longer mirrored it. The effective storage of the
coupled system got negative directions, and the semi-discrete system got a growing mode.

![translation response](figures/fix_cyl_translation.png)

_Figure 2. Coarse cylinder: mass-row response to a rigid translation along the fault normal, relative to
the row's u-coefficient scale. Interior matrix cells only: boundary cells respond through their boundary
conditions. Left: old code (orange) and fixed (blue). Right: the old response on the 284 cells that touch
the fault, with opposite signs on the two sides and the largest values near the cylinder wall, where the
growing pressure mode lived (figure 3 of matrix_symmetry.md)._

## Effect of the fix, and why only the coarse cylinder failed

![growth](figures/fix_cyl_growth.png)

_Figure 3. Left: flow residual at the start of each step. The old coarse cylinder grows ×2.2–2.4 per step
until it fails. The fixed cylinder stays flat at 0.025. The box finishes in both versions; fixed, its
residual is lower. pm_discretizer, which has the same defect, finishes but grows about ×1.2 per step.
Right: implicit Euler multiplies a mode with growth rate θ by 1/(1 − θ·dt) per step. It amplifies only for
0 < θ·dt < 2. The dots show the old code's unstable mode for each mesh at dt = 12 s._

---

## Details

### Code

`discretizer/src/mech_discretizer.cpp`, `calc_fault_vol_strain_mech`: the cell's own displacement
entries of the fault-face volumetric-strain row get `B1n.values - row_coef.values` instead of
`-row_coef.values`, with `B1n = biots[cell_id] * n`. The face displacement on this side is
u_cell + r₁₁ det T₂ (u_m2 − u_cell − jump) + gradient terms. The correction part alone, without u_cell,
is the pm_discretizer contact form. The term is used twice:

- matrix → fault connection: +vs, in the matrix cell's mass row;
- fault → matrix connection: −vs, in the fault cell's mass row.

### What was tested offline (coarse cylinder Jacobian, step 4)

The Jacobian was rebuilt per connection from the discretizer arrays; the rebuild is exact to 2·10⁻¹⁶.
θ is the unstable eigenvalue of A_p x' + B_p x = 0, A_u x = 0, with J(dt) = A + dt·B.

| variant | unstable θ [1/s] | translation response |
|---|---|---|
| as assembled (old) | 0.045 | 0.33 |
| face displacement corrected, matrix and fault rows (**the fix**) | none | 8·10⁻¹⁶ |
| corrected, plus fault row with Biot 1 | none | 8·10⁻¹⁶ |
| corrected and moved to the fault row only | 0.055 | 0.41 |
| fault row with Biot 1 only | 0.043 | 0.33 |
| corrected in the matrix rows only | 0.34 | – |

The fault cells' Biot coefficient is the rock's, 0.72 for Dinantian; setting it to 1 is not needed.
(Figure 2 uses the dumped Jacobian of the fixed build with the identity term removed again, which gives
0.41 as the largest response.)

### Old-code mode per mesh (dt = 12 s)

| mesh | blocks | θ [1/s] | θ·dt | factor per step | observed |
|---|---|---|---|---|---|
| homog box | 1 331 | 0.0061 | 0.07 | 1.08 | finishes; residual drifts 0.021 → 0.023 |
| coarse homog cylinder | 2 950 | 0.045 | 0.54 | 2.2 | fails at ~0.0023 d |
| fine homog cylinder | 40 551 | 1.56 | 18.7 | −0.056 | finishes, residual flat |

With the fixed code none of the three has an unstable mode. The fine cylinder would have grown for
steps below about 1.3 s, for example after time-step cuts.

### Runs with the fix

Rebuilt engines, lab model with GMRES restart 200, 1 thread each, pinned to P-cores.

| run | before | after |
|---|---|---|
| coarse homog cylinder, FS-CPR-G | fails at 0.0024 d | finished, 49 steps, 214 s, 50.4 lin. iter. per Newton iter. |
| coarse homog cylinder, Pardiso | fails at 0.0023 d | finished, 221 s; FS-CPR-G matches it to 1.4·10⁻⁷ |
| homog box, FS-CPR-G | finished, 25.6 per Newton | finished, 22.2 per Newton |
| coarse homog cylinder, pm_discretizer (SuperLU) | – | finishes, residual 0.06 → 270 (pm not fixed) |

Cylinder top-point pressure stays below 0.80 MPa. The box results change by up to 2 % in pressure,
1–2·10⁻⁴ in fault and axial stresses, and 2·10⁻⁵ in axial displacement.

### Reproduce

Scratchpad scripts: `runs/diag_cyl.py` (`JDUMP_STEP` dumps J at dt and dt/2 with the discretizer arrays),
`runs/cpl/fixtest2.py` (offline variants), `runs/cpl/old_vs_new.py` (θ and the translation response for
the fixed and the old form), `runs/cpl/figs_fix.py` (these figures), `runs/chain_fix.sh` (runs).
