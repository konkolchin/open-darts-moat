# p (and T) unknowns in the fault cells: questions and answers

_2026-12-01. mech_discretizer contact (`engine_super_elastic_cpu`), FS-CPR-G. Refers to the deck
"Contact preconditioner (FS-CPR-G)": slide 5 (storage), 6 (local), 7 (split), 17 (layout),
18 (formula), 14 (lab results)._

## 1. Is there a pressure unknown in a fault cell, or only the gap?

Both. Every block has NE + 3 slots (4 for HM, 5 for THM): p (and T), then three mechanical slots.
In a matrix cell the mechanical slots hold u; in a fault cell they hold the gap g. Block rows are
ordered matrix cells, fault cells, wells.

- The three mechanical rows of a fault cell are cleared and rewritten by the contact conditions
  (`engines/src/mech/engine_super_elastic_cpu.tpp`, ~line 1287, `add_to_jacobian_return_mapping`).
- The p row stays a real mass balance: Darcy fluxes to the neighbours plus accumulation. The
  accumulation uses a fixed porosity: for `i >= n_matrix` the Biot and compressibility multipliers
  are set to zero (~line 1164), so the fault pore volume does not change with pressure, strain or gap.
- The Newton test checks the fault-cell mass residual separately, normalised by its pore volume
  (~line 1859).
- In THM runs the T slot is an energy balance; the fault gets the matrix heat conductivity
  (`darts/reservoirs/unstruct_reservoir_mech.py`, fault setup near line 2262).

## 2. Why is the fault pressure needed?

1. **Slip criterion.** Slip starts when the shear traction reaches friction × effective normal
   stress, with effective normal stress = σₙ − p_fault (Terzaghi). Raising the fault pressure lowers
   the effective normal stress until the fault slips: the induced-seismicity mechanism the models
   study. The fault-cell p is that p_fault.
2. **Flow across the fault.** The cells on the two sides of the fault touch only through the fault
   cell (slide 5), so flow from one side to the other passes through the fault pressure. It also
   lets the fault have its own permeability (sealing or conductive).
3. **Uniform block size.** Keeping p in the fault cells keeps one block size, BCSR, from which
   FS-CPR-G reads the U, G and (P, T) fields without permuting the matrix.

With the fixed fault porosity the fault pressure mainly passes flow through and feeds the slip
criterion; it adds no storage that responds to slip.

## 3. Could the model run without p (T) in the fault?

Yes, with a different formulation (not checked whether open-darts already offers one):

- **Fault as an interface:** keep only the 3 gap unknowns per fault element and connect the cells on
  both sides directly by a flow transmissibility (optionally with a fault multiplier).
- **Fault pressure for Terzaghi reconstructed** from the neighbours: (p_L + p_R)/2, or the face
  pressure from the flow stencil, as mech_discretizer already does for the Biot forces. The gap rows
  then depend on the neighbours' p columns: the G–P coupling stays, it just points at matrix cells.
  T is handled the same way.
- **Block layout:** either keep a dummy slot with an algebraic row such as
  p_f − (p_L + p_R)/2 = 0 (no storage, no fluxes; BCSR and FS-CPR-G unchanged), or store the gaps in a
  gap-only block (changes in the engine, the BCSR assembly and FS-CPR's field extraction).
- **Lost:** flow along the fault (needs fault-to-fault connections, i.e. fault cells) and fault
  storage (small here anyway).
- **Gained:** fewer unknowns, and no thin high-contrast fault cells in the pressure system.
- **FS-CPR-G:** the gap elimination is unchanged, the pressure stage gets a smaller system, and the
  G–P coupling still enters through the back-substitution.

## 4. What permeability does the fault get?

An isotropic permeability equal to a matrix value; no separate fault value is set anywhere.

| model | value | where |
|---|---|---|
| field, `heter_biot09_thm_contact` | 10 mD | `cases/homog.py:208`, `_set_contact`: `idata.other.perm_frac = 10.0` (inherited by `heter`) |
| lab, Dinantian (homog box and cylinders) | 0.01 mD | `lab_experiment_models/model.py:580`: `perm_frac = rock.perm` |
| lab, Indiana | 10 mD | same |
| lab, two rocks (`2rocks_Din_top`) | 0.01 mD | first entry of the permeability array, Dinantian |

`unstruct_reservoir_mech.py:2262` gives every fault cell `perm_frac` as an isotropic tensor in
mech_discretizer, and the Biot coefficient of the first rock. The field-model comment states the
intent: with the reservoir value, flow across the fault is as without fault cells, and flow along it
is negligible through the 1e-4 m aperture the mesh gives them. So in all these runs the fault is
neither sealing nor conductive.

## 5. FS-CPR-G leaves p, T out of the gap elimination: does that change the solution?

No; it only changes how many GMRES iterations are needed.

- GMRES multiplies by the full Jacobian, G–(P,T) block included, and the Newton test uses the full
  residual. Whatever the preconditioner leaves out costs iterations, not accuracy.
- Evidence (slide 14): on the lab boxes FS-CPR-G and Pardiso need the same Newton iterations
  (980 each), and their loading curves at the top point agree to 4e-7 (homog box) and 3e-8
  (two-rock box); 1e-7 on the two-rock cylinder.
- The G–(P,T) block is used, one step later: the preconditioner solves pressure first, then moves
  it to the right-hand side of the U and G rows by b' = b − A_UG,P x_P, then eliminates the gap with
  the 3×3 blocks of A_GG (slides 7, 18). It is a block Gauss-Seidel over (P | U, G).
- The actual approximations are in the other direction: the pressure stage sees U and G only
  through the diagonal fixed-stress term diag(A_P,UG S_UG⁻¹ A_UG,P), and the pressure is not
  corrected again after the U-G stage. GMRES corrects both; slide 24 shows the pressure stage
  limits the iteration count.
- On the slides: slide 6 (card "p and T stay off the diagonal" and its notes) and slide 7 (panel 3
  and panel 2's list of approximations) cover this. Not stated: that the preconditioner cannot
  change the solution, and how many iterations each approximation costs.

## 6. Would dropping the fault p (T) unknowns fix the homog-cylinder failure?

No. The coarse homog cylinder (lab model, slide 15) fails with a pressure mode that grows ×2.2–2.4 per
step in the matrix cells next to the fault. Removing the fault p rows and columns from a dumped
Jacobian leaves that mode in place: growth rate 0.047 s⁻¹ against 0.045 s⁻¹ as assembled. The mode has
only 2 % of its weight on fault pressures. The cause is the Biot coupling of the 546 fault-adjacent
matrix cells: their mass-row volumetric-strain term does not mirror the Biot pressure term of their
momentum rows, and making that coupling symmetric in just those cells removes the mode. Low fault
permeability only slows the growth (less flow feeds the mode). Dropping the fault pressure would also
lose the flow across the fault and the fault pressure of the slip criterion (section 2). Details,
figures and the eigen-analysis: [matrix_symmetry.md](matrix_symmetry.md).

## Open checks

- **Slide 17 shows "aperture" in the P–G block** (flow rows depending on the gap). The fault
  accumulation has no gap dependence (fixed porosity) and no aperture term was found in
  `engine_super_elastic_cpu.tpp`. Check on a dumped Jacobian whether the fault p rows have nonzeros
  in the gap columns; fix the label if not.
- **Cost of the approximations, offline on a dumped Jacobian:** (a) drop A_G,P from the
  back-substitution, (b) replace the diagonal fixed-stress term by the exact pressure Schur
  complement; compare GMRES counts.
- **Lab two-rock order:** `model.py:522` says the first matrix type is the lower one, but
  `2rocks_Din_top` puts Dinantian first, i.e. at the bottom. Either the subcase name or the comment
  is off; not checked further.
