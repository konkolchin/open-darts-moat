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

## Next steps

- Read how mech_discretizer builds the volumetric-strain stencil (mass rows) of a cell with contact
  faces, against the Biot force on those faces (momentum rows); find why they stop mirroring each other
  at fault faces.
- Then test the candidate change offline first (eig.py on the dumped Jacobian), and on the coarse
  cylinder run.
