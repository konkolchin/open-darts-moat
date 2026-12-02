# Jacobian symmetry of contact runs, and the homog-cylinder instability

_2026-12-01. Lab model (models-for-induced-seismicity, lab_experiment_models), case `lab_uniform
Dinantian_sawcut cylinder` (2 808 matrix + 142 fault blocks, HM, block size 4: p, u/g ×3),
mech_discretizer contact, current lab settings (Dinantian φ = 0.01, gap rows scaled). Jacobians dumped
at the start of step 4, unscaled (`scale_rows = scale_rows_fault_only = False`), with Pardiso so the
linear solver plays no role. Scripts: scratchpad `runs/diag_cyl.py` (step-start states, Jacobian dump,
variant switches), `runs/cpl/eig.py`, `sym.py`, `schur.py`, `figs_sym.py`._

## 1. Is the contact Jacobian pattern-symmetric with non-symmetric values?

Only half true.

| | blocks without a transpose block | scalar entries without a transpose entry |
|---|---|---|
| no contact | 0 of 37 360 | 0 of 597 760 |
| contact | 934 of 40 541 | 18 910 of 621 213 |

**Pattern.** Symmetric without contact. With contact it is not: all the one-sided blocks couple a
fault cell with a matrix cell (figure 1). A gap row reaches the cells of its traction stencil, but not
all of those cells' rows reach back to that gap, and vice versa.

![block pattern](figures/symmetry_pattern.png)

_Figure 1. Block pattern, rows and columns from 2500 to the end. Grey: block present; red: block whose
transpose block is missing. Green lines: start of the fault cells._

**Values.** Not symmetric, with or without contact (figure 2). That is expected here and is why GMRES is
used:

- mech_discretizer builds elasticity and the Biot terms from multi-point stencils that are not
  symmetric (matrix u–u asymmetry 0.26 in both runs);
- the flux is multi-point (p–p 0.15);
- the gap rows have their two shear rows crossed (slide 6 of the deck), so the 3×3 gap blocks are far
  from symmetric (0.76);
- matrix u – gap: the momentum rows' gap columns and the gap rows' u columns have no symmetric
  counterpart at all (1.00);
- once cells slip, friction and the return mapping give a non-symmetric tangent anyway.

![value asymmetry](figures/symmetry_values.png)

_Figure 2. ‖X − Yᵀ‖ / ‖X‖ for X = block (rows a, columns b) and Y = block (rows b, columns a);
0 = symmetric._

Non-symmetric values are not a bug in themselves. One specific asymmetry is: the Biot coupling of
the matrix cells next to the fault (section 3).

## 2. The homog-cylinder failure

The coarse homog cylinder fails at about 0.0023 days with every solver (FS-CPR-G and Pardiso). With
Pardiso:

- Newton converges every step (the lab's damped Newton cuts the residual by 2²⁰ ≈ 10⁶), yet the
  step-start flow residual and the pressure grow by ×2.2–2.4 per step from step 2; by step 10 the
  pressure is ±7 400 bar.
- One fixed spatial mode with one growth factor in every cell. It lives in matrix cells within a few mm
  of the fault, strongest near the cylinder wall (r ≈ 0.95 R), with opposite signs on the two sides of
  the fault (figure 3).

![growing mode](figures/homog_cylinder_mode.png)

_Figure 3. Left: pressure change between step 9 and step 10, projected on the x–z plane (marker size =
amplitude). Right: amplitude against distance to the fault and radius._

- It grows like e^{λt}, independent of the time step:

  | time step | measured growth per step | 1/(1 − λ·dt), λ = 0.049 s⁻¹ |
  |---|---|---|
  | 12 s | 2.4 | 2.4 |
  | 6 s | 1.37–1.45 | 1.42 |
  | 3 s | 1.16 | 1.17 |

  So the semi-discrete (space-discretized) system has an eigenvalue with positive real part; implicit
  Euler reproduces it faithfully. It is not a time-stepping or Newton problem.

Variants (figure 4): friction 10 (no slip), contact penalty ×0.01 … ×100 and added fault storage
change nothing; fault Biot 0 makes it worse; fault permeability changes the rate (×2.6 per step at
10 mD, ×1.25 at 1e-4 mD, matrix 0.01 mD) but does not remove it. One-way coupling and the run without
contact finish all 49 steps.

![variants](figures/homog_cylinder_variants.png)

_Figure 4. Step-start flow residual of the variants (Pardiso, first 10 steps)._

## 3. Where the instability comes from

**Eigen-analysis.** The engine assembles the mass rows as accumulation + dt·flux and the momentum and
gap rows without dt: J(dt) = A + dt·B. Two Jacobians at the same state (dt and dt/2) give A and B. The
semi-discrete system is A_p x' + B_p x = 0 (mass rows), A_u x = 0 (momentum and gap rows); a mode
x e^{θt} grows when θ > 0.

| Jacobian | unstable θ |
|---|---|
| coupled, contact | 0.045 s⁻¹ → ×2.18 per 12 s step (observed 2.2–2.4) |
| one-way coupled, contact | none |
| coupled, no contact | none |

**Not the fault blocks.** Removing, one at a time or together, the gap rows' p columns (Terzaghi), the
fault p rows' u/g columns, the matrix p rows' gap columns or the matrix u rows' fault-p columns leaves
θ between 0.045 and 0.052 s⁻¹. Removing the fault p unknowns altogether (rows and columns) gives
θ = 0.047 s⁻¹. The mode has almost no gap component and only 2 % of its weight on fault pressures.

**Negative effective storage.** Eliminating the mechanics gives S p' + B_pp p = 0 with
S = A_pp − A_pU A_UU⁻¹ A_Up (U = all mechanical slots).

| | negative eigenvalues of S | most negative | largest positive |
|---|---|---|---|
| contact | 170 of 2 950 | −8.6·10⁻⁹ | 1·10⁻¹¹ |
| no contact | 31 of 2 808 | −1.4·10⁻¹² | 1·10⁻¹¹ |

All of the negative part comes through the matrix-cell displacements, none through the gap, and its
most negative direction sits in the matrix cells within ~1 mm of the fault near the wall: the same
cells as the growing mode. With a symmetric Biot coupling (A_pU = −c A_Upᵀ) S has no negative
eigenvalue in either case.

**Decisive test.** Replace the mass-row strain coupling by the transposed momentum pressure coupling
(one global scale c = 30) in a subset of cells:

| symmetric coupling in | unstable θ |
|---|---|
| nowhere (as assembled) | 0.045 s⁻¹ |
| the 546 fault-adjacent matrix cells only | **none** |
| the other 2 262 matrix cells instead | 0.22 s⁻¹ |

So the cause is the volumetric-strain (mass-row) term of the matrix cells next to the fault, which with
contact no longer mirrors the Biot pressure term of their momentum rows. Their stencils differ between
the two equations: cell 1442 reaches 2 cells across the fault in its mass row but 3 in its momentum
rows, and both reach fault cells. The fine cylinder (40 551 blocks) and the boxes do not cross the
stability margin; the coarse cylinder does.

## 4. Would dropping the p (T) unknowns of the fault cells fix it?

No. Removing the fault p unknowns from the Jacobian leaves the unstable mode (θ = 0.047 s⁻¹ against
0.045). The instability is in the matrix cells' Biot coupling next to the fault, not in the fault
pressure: low fault permeability only slows it because less flow feeds the mode. Dropping the fault p
would also remove the flow across the fault (the two sides touch only through the fault cells) and the
fault pressure of the Terzaghi slip criterion (see [pT_variable_fault.md](pT_variable_fault.md)).

## 5. The defect and the fix

**Defect.** `MechDiscretizer::calc_fault_vol_strain_mech` (the Biot u·n term of a matrix cell at its
fault face) wrote only the correction part of the face displacement,
Bᵀn · r₁₁ det T₂ (u_m2 − u_cell − jump) + gradient terms, i.e. Bᵀn·(u_face − u_cell). All other faces
(`calc_matrix_matrix_mech`) use the full face displacement Bᵀn·u_face. Mixing the two forms in one cell
leaves −Bᵀ(Σ_fault faces n A)·u_cell in its volumetric strain: a rigid translation along the fault
normal changes the strain of every fault-adjacent cell (up to 0.33 of the row scale; 1e-16 elsewhere).
The term is used twice: +vs in the matrix cell's mass row (matrix → fault connection) and −vs in the
fault cell's mass row (fault → matrix connection), so both rows carry the defect. The form comes from
pm_discretizer: `calc_contact_flux_new` also omits the cell's own Bᵀn (`A1_tilde`), which
`calc_matrix_flux` includes.

**Fix.** Add Bᵀn to the cell's own displacement entries in `calc_fault_vol_strain_mech` (one line; the
fault row follows automatically). Offline, on the rebuilt per-connection coupling (exact to 2e-16):

| variant | unstable θ | translation response |
|---|---|---|
| as assembled | 0.045 s⁻¹ | 0.33 |
| face displacement corrected (matrix and fault rows) | none | 8e-16 |
| corrected + fault row with Biot 1 | none | 8e-16 |
| corrected and moved to the fault row only | 0.055 s⁻¹ | 0.41 |
| fault row with Biot 1 only | 0.043 s⁻¹ | 0.33 |

Correcting only the matrix rows (without the fault-row counterpart) gives 0.34 s⁻¹. The fault cells'
Biot coefficient is the rock's (0.72 for Dinantian), not 1; 1 is not needed.

**Runs with the fix** (rebuilt engines, lab model with restart 200, 1 thread):

| run | before | after |
|---|---|---|
| coarse homog cylinder, FS-CPR-G | fails at 0.0024 d | finished, 49 steps, 214 s, 50.4 lin. iter. per Newton iter. |
| coarse homog cylinder, Pardiso | fails at 0.0023 d | finished, 221 s; FS-CPR-G matches it to 1.4e-7 |
| homog box, FS-CPR-G | finished, 25.6 per Newton | finished, 22.2 per Newton |

The step-start flow residual of the cylinder stays at 0.025 from step 4 to 49 (it grew ×2.4 per step
before); top-point pressure at most 0.80 MPa. Box results change by up to 2 % in pressure, 1–2e-4 in
fault stresses and axial stress, 2e-5 in axial displacement.

## 6. Why only the coarse homog cylinder failed

Every contact mesh had the defect. Fixed Jacobians dumped at step 4, with the identity term taken out
again to reproduce the old code:

| mesh (old code, dt = 12 s) | θ [1/s] | θ·dt | implicit-Euler factor 1/(1 − θ dt) | observed |
|---|---|---|---|---|
| homog box (1 331 blocks) | 0.0061 | 0.07 | 1.08 | finishes; step-start residual drifts 0.021 → 0.023 |
| coarse homog cylinder (2 950) | 0.045 | 0.54 | 2.2 | blows up at ~0.0023 d |
| fine homog cylinder (40 551) | 1.56 | 18.7 | −0.056 | finishes, residual flat |

All three are unstable in the semi-discrete sense; whether a run sees it depends on θ·dt. Implicit
Euler amplifies a mode only for 0 < θ·dt < 2, fastest near 1. The box grows too slowly to show within
49 steps; the fine cylinder's mode is so fast that the 12 s step lands it in the damped range (it would
grow for dt below ~1.3 s, e.g. after step cuts); the coarse cylinder sits near the worst value. With
the fix none of the three has an unstable mode.

**mech_discretizer only?** No: pm_discretizer has the same omission. The lab homog cylinder with
pm_discretizer contact (SuperLU) finishes its 49 steps, but its step-start residual grows from 0.06 to
270 (about ×1.2 per step); pm's output has no pressure column to check the solution. Not fixed there
yet: pm_discretizer is used by other models whose results would change.

## Next steps

- Decide on the same one-term fix in `pm_discretizer::calc_contact_flux_new` (affects other pm contact
  models).
- Rerun the field contact case (heter_biot09_thm_contact) and the regression models with mech contact:
  the fix changes their results slightly.
