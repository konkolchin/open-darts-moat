# Fix: Jacobian of the Biot strain accumulation (two-way coupled runs with compressible fluid)

_2026-12-02. Commit `40abe9499` (`engines/src/mech/engine_super_elastic_cpu.tpp`). Found while testing
the fault-face fix ([fix_coupled_homog_cylinder.md](fix_coupled_homog_cylinder.md)) on the field model
THM_vs_nucleus_of_strain, case `heter_1layer_biot09_hm` run two-way coupled
(`decouple_geomech=False`)._

## In brief

- **Symptom.** Two-way coupled mech_discretizer runs with a compressible fluid could not get past dt of
  about 0.01 days. Newton reached a residual of about 10⁻⁷ and then diverged by about ×6 per iteration.
  The contact case failed in its first step. Switching to Pardiso or tighter linear tolerances did not
  help.
- **Not from this branch.** development (`1cc32e0ce`, dev310 environment) shows the same behaviour.
  The field cases run one-way by default (`cases/base.py`), and the THM ones use an incompressible
  fluid, so the bug never showed there.
- **Cause.** The mass rows contain the accumulation operator times the volumetric strain,
  ACC·biot_mult. The Jacobian took the derivatives of ACC (fluid compressibility, thermal expansion)
  with V·φ only. φ holds just the reference porosity poro − eps_vol_ref, so the current strain was
  missing from ∂(storage)/∂p.
- **Fix.** Use (V·φ + biot_mult)·∂ACC/∂state, which is what `engine_pm_cpu.cpp` already does. Fault cells
  use their biot_mult before it is cleared for the porosity.
- **Result.** The HM two-way coupled field case runs 10 years without time-step cuts, with and without
  contact. One-way runs are unchanged.

## Newton before and after

![Newton history](figures/fix_acc_newton.png)

_Figure 1. heter_1layer_biot09_hm, two-way coupled, no contact. Before the fix (orange), a 0.08-day step:
the residual drops below tolerance after one iteration, then grows until the step is cut back to
0.01 d. Every later step repeated this. After the fix (blue), the next step is eight times longer
(0.64 d) and converges quadratically in three iterations._

## Why the term matters here

For one cell, the mass accumulation is

  V·(φ_ref + c_s Δp)·ρ(p) + ρ(p)·Σ(vol_strain_tran·u) = V·φ·ACC + biot_mult·ACC,

with φ_ref = poro − eps_vol_ref. The derivative with respect to p needs (V·φ + biot_mult)·ρ'. The engine
used V·φ·ρ'. In other words, it took the porosity of the storage term at the reference strain, not
the current one.

In the burden layers the porosity is 0.001, while the volumetric strain from the equilibrium loading
has the same order or more. The pressure derivative was therefore wrong by a large factor, and Newton
could not converge. With an incompressible fluid ρ' = 0, the missing term vanishes, which is why the
THM cases ran. A small compressibility (10⁻⁶ 1/bar) also ran.

## Tests

How the cause was narrowed down: 30-day runs of the 1-layer heter case, two-way coupled, before the fix.

| case | fluid compressibility [1/bar] | linear solver | result |
|---|---|---|---|
| HM | 4.4·10⁻⁵ (case default) | FS-CPR, 10⁻⁶ | stuck at dt = 0.01 d |
| HM | 4.4·10⁻⁵ | Pardiso | stuck |
| HM | 4.4·10⁻⁵ | FS-CPR, 10⁻¹⁰ | stuck |
| HM | 0 | FS-CPR | 6 steps, no cuts |
| HM | 10⁻⁶ | FS-CPR | 6 steps, no cuts |
| THM | 0 (case default) | FS-CPR | 6 steps, no cuts; same on development |
| THM | 4.4·10⁻⁵ | FS-CPR | stuck; same on development |

With the fix:

| run | before | after |
|---|---|---|
| HM two-way coupled, contact (SuperLU), 10 years | fails in step 1 | 26 steps, no cuts, 811 Newton iterations |
| HM two-way coupled, no contact, 10 years | dt ≈ 0.01 d, 1 900 cuts in 22 days | 26 steps, no cuts, 99 Newton iterations (GMRES restart 200) |
| HM two-way coupled, no contact, Pardiso, 30 days | stuck | 6 steps, no cuts |
| THM two-way coupled, 4.4·10⁻⁵ 1/bar, 30 days | stuck | 6 steps, no cuts |
| HM one-way, 30 days | 19 Newton / 205 linear | identical |

**Linear solver.** With the model's non-contact settings (GMRES restart 50, at most 200 iterations),
FS-CPR now stalls and the step is cut on linear non-convergence. With restart 200 it needs at most 98
iterations per solve (mean 56). The correct storage is smaller than the old Jacobian's, so the pressure
block is less diagonally dominant. The lab model needed restart 200 for the same reason.
`THM_vs_nucleus_of_strain/model.py` still has restart 50.

**Suite** (poromechanics part, `run_test_suite2.py`): all solution checks pass. The performance checks of
seven mech tests fail:
- Terzaghi and Mandel, wedge and hex: ±1 Newton iteration, ±4 % linear iterations;
- Bai, rect, wedge and hex: 105–107 → 118 Newton iterations. Every step now takes two quadratically
  converging iterations; with the old Jacobian the first iteration sometimes happened to land below
  tolerance.

`terzaghi_pm_discretizer_wedge` also fails its linear-iteration check (−7 %), but it did so before this
change too.

## Open

- Set GMRES restart 200 for the non-contact solver of THM_vs_nucleus_of_strain.
- Refresh the iteration references of the seven suite tests.

## Reproduce

Scratchpad scripts: `runs/field_case.py`, which runs a case into a suffixed results folder. Its env
switches are `LIN=pardiso`, `LIN_TOL` (tolerance, with 2 000 iterations and restart 200), `FLUID_COMPR`
and `SIM_TIME`. `runs/dev_case.py` builds the same 1-layer case from development's case functions.
Run dev310 with its own `Library\bin` first on PATH; otherwise numpy loads another environment's BLAS
and crashes with 0xc06d007f. `runs/suite_mech.py` runs the suite's poromechanics part, and
`runs/cpl/figs_acc.py` draws figure 1.
