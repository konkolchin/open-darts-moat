# Slip-direction reversal in the contact return mapping

Branch `ilshat/mech_discretizer_contact`. Case: `heter_1layer_biot09_hm_contact` (2D, 1 layer, HM, rate-controlled doublet, Biot 0.9, ν 0.25, E sand 20 GPa / shale 10 GPa), `CONTACT_EPS_T_SCALE=1e-4`, `CONTACT_DAMPING=1.0`.

## Symptom

The run is fine up to t = 90 days (1–3 Newton iterations per step). The step from 90 days then does not converge, and every timestep cut fails the same way:

- Newton runs the full 60 iterations. The displacement residual `ru` is about 1e-11, while the gap residual `rg` alternates between 3.43e-3 and 2.92e-3 on every iteration. It is a cycle of length 2, not slow convergence.
- The timestep is halved 23 times, down to about 1e-20 days, with the same cycle every time. The run ends with `AssertionError: Time step size must be a positive value!` (or is stopped by hand before that).

A cycle that does not depend on the timestep shows that the problem is not the time integration. The pressure and the stress change by nothing in a timestep of 1e-20 days, so the contact problem itself has no stable iteration.

## What alternates

Per-iteration output of the contact states, `phi` and the gap of selected cells (a temporary print in `model.py`, since removed). The contact cells are the 27 fault cells, numbered along the fault.

- The active set is constant in both iterates: cells 0–11 and 20 are `SLIP`, cells 12–19 and 21–26 are `PEN_STUCK`. The states do not flip. The cycle is in the solution at fixed states.
- `phi` of the slipping cells alternates between two sets, for example cell 0: 3.3e6 and 3.1e7; cell 20: 1.1e7 and 6.2e7.
- Cell 20 is an isolated slipping cell between stuck cells. Its gap alternates between two opposite slips:

| iterate | g (cell 20), m | dg (cell 20), m |
|---|---|---|
| A | (−0.0024, 0, +0.0135) | (−0.0026, 0, +0.0149) |
| B | (+0.0138, 0, −0.0783) | (+0.0136, 0, −0.0769) |

- The neighbouring slipping cells keep the same sign but swing by about 10× with it (cell 0: dg_z −0.0039 against −0.0377; cell 6: −0.0158 against −0.0317).
- The slip of the rest of the fault is in the −z direction (g_z from −0.065 to −0.39 m). Iterate B of cell 20 agrees with it, iterate A does not.

## Why it happens

The return mapping (`contact::add_to_jacobian_return_mapping`, `MECH_DISCR` scheme) sets, for a cell in slip,

- `F_trial = flux_n + sign_trial * eps_t * dg` (tangential part),
- `phi = |F_trial| - mu * f_n`,
- the residual `flux - alpha * F_trial` with `alpha = 1 - phi / |F_trial|`,

so the friction traction is `mu * f_n * F_trial / |F_trial|`: it points along the trial traction.

- `flux_n` is the tangential traction at the end of the previous timestep, and `dg` is the gap increment of the current iterate.
- Where the shear traction at the previous step is small, as at the isolated cell 20, `eps_t * dg` dominates `F_trial`. The direction of the friction is then the direction of the current gap increment, which comes from the previous iteration.
- The equation is `f_t = -mu * f_n * sign(dg)` against a driving force that is roughly constant. It has a discontinuity at `dg = 0` and the Newton step jumps over it: if `dg > 0`, the friction opposes it and the next solution has `dg < 0` with a different size, and so on.
- The tangential penalty `eps_t` is scaled down by 1e-4 in these runs. A softer penalty makes `eps_t * dg` larger relative to `flux_n` for the same slip, so the trial direction depends on `dg` more strongly. This is why the cycle appears with the reduced `eps_t`, which was chosen to avoid other cycles (see `contact_in_field_scale_model.md`).
- The coupling through the elastic fault makes the neighbours follow: when cell 20 is in iterate A it carries a small and reversed load, so cells 0–11 carry less (small `phi`). When cell 20 is in B they carry more.

The global Newton damping (`contact_newton_damping`, 1.0 here, 0.5 in the notes of the earlier runs) does not remove it, as the cycle is a property of the discontinuous direction, not an overshoot.

The same cycle is the "exact period-2 cycle" noted in `contact_in_field_scale_model.md` for the Biot 0.7 case, where it cut some timesteps. In the heter case it appears at a place where cutting cannot help, so the run stops.

## Fix

Files: `engines/src/mech/contact.h`, `contact.cpp`, `engine_super_elastic_cpu.tpp`.

- `contact` keeps, per cell, the tangential gap increment of the previous Newton iteration (local frame, two components) and a flag `dir_reversed`.
- In `add_to_jacobian_return_mapping`, before the state update, the dot product of the current and the previous increment is taken. If it is negative (the previous increment was non-zero), the flag of the cell is set. The current increment is stored.
- A cell with the flag set is taken as `PEN_STUCK` (the elastic branch, `flux = flux_n + eps_t * dg` with no friction cap) and stays so until the end of the timestep.
- `post_newtonloop` clears the memory and the flags, after every attempt, converged or cut. A timestep cut therefore starts again with no flags.

Why stuck and not another direction: when the direction is undefined, the elastic branch is the only one with a well-defined, continuous residual. It lets the other cells converge to a consistent state in the same step; the cell is released at the next timestep and can slip in the correct direction when the shear traction `flux_n` has built up.

## Result

| Run | Before | After |
|---|---|---|
| heter 1-layer HM contact, 150 d | timestep collapse at 90 d | finishes, 34.7 s, no cuts |
| heter 1-layer HM contact, state at 150 d | n/a | 6 of 27 cells in SLIP, 21 in PEN_STUCK; 16 cells have slip above 1 mm, max slip 0.40 m |
| homog 1-layer HM contact (Biot 0.9, ν 0.25), 150 d | 15 slipping cells at 150 d, max slip 0.287 m, 1 cut | 14 cells in SLIP, 13 in PEN_STUCK; max slip 0.252 m, no cuts |

The homog result changes by 12% in the maximum slip, so the guard is not neutral: a cell is held stuck for the rest of the timestep after one reversal, also where the reversal is a real change of the slip direction and not the cycle. That freezes some slip in the step where it happens.

## Limits and open points

1. The rule is crude. A reversal during the first iterations of a step, while Newton is still far from the solution, is treated like a reversal at convergence. A better rule would fix the direction from the driving traction (the total traction computed from the bulk with the current gap) and not from `flux_n + eps_t * dg`, or would apply the guard only after a few iterations.
2. The runs of the other field-scale contact cases are in `contact_vs_no_contact_homog_heter.md` (section "After the direction-reversal fix"). The lab mech-contact cases (`models-for-induced-seismicity/lab_scale/lab_experiment_models`, box, `sawcut_resol_11`, contact, env `thm_contact`) against the last runs before the change (`use_thm_contact_env.md` of the lab repo):

   | Case | Before | After |
   |---|---|---|
   | lab_uniform | 20/20, 0 cuts, NI 345 | 20/20, 0 cuts, NI 341 |
   | lab_uniform_thermal, cooling 40 K | 20/20, 0 cuts, NI 320 | 20/20, 0 cuts, NI 320 |
   | lab_2rocks | steps 1–15, step 16 failed (12 cuts, ru oscillating) | 20/20, 0 cuts, NI 345 |

   The run times (243–257 s, 99 % linear solve) are not comparable with the earlier ones: they vary with the load of the machine.
3. `fault.py` reports the stress of the fault-adjacent cells, which is unreliable in contact runs. The numbers here come from `contact_state` and `slip_gap` of `fault*.vtu`.
