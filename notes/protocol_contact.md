# Lab-protocol cases + mech contact: why the stress plateau is wrong (2026-07-12)

_Status: root cause identified; strike-gap constraint implemented (`contact.zero_strike_gap`, off by
default); remaining blocker is the return-mapping stick/slip branch selection at near-zero shear._

## Symptom

Running the measured lab protocols (`Dinantian_sawcut`, `Indiana_sawcut`, `2rocks_*_top`) with
`mech_discretizer` + contact: runs converge numerically (55/55 steps, 0 cuts, with the load ramp +
no tip pinning), but the computed axial stress plateaus at **21–27 MPa vs ~107 MPa measured** —
the fault slides ~4–5x too easily. The **elastic (no-contact) runs match the measured elastic
slopes exactly**, so BCs/loads/stiffness are right. The synthetic sawcut case
(`lab_uniform box sawcut_resol_11 contact=True`) is healthy: fault shear sits exactly on the
friction envelope (tau/sigma_n = 0.600 = mu).

## Root cause (probe-verified, `output/_mu_probe*.py` in the lab repo)

In the protocol runs the fault cells' **strike-parallel (global Y) gap component runs away**
(3–5 METERS in a 6-cm sample) while tractions stay bounded. The trial-shear direction is then
hijacked by the runaway Y component (cos(shear,slip) flip-flops ±1), so friction resists only along
strike and the in-plane (X–Z) sliding becomes effectively **frictionless** (ft/fn = 0.000 measured,
vs 0.600 in the synthetic case; mu, eps_t, eps_n, S identical in both).

Why protocol and not synthetic: the protocol's proportional loading path (confinement and axial
displacement ramping together, and the measured protocol starting at sigma1 ~ sigma3) passes
through states with **near-zero fault shear**. The 3D Coulomb return mapping only constrains the
tangential direction parallel to the trial shear — the perpendicular tangential direction has zero
stiffness. With trial shear ~ 0 the slip direction comes from noise. `apply_direction_chop` (pm's
guard for this) is commented out even in pm and was never wired for mech.

Facts established along the way:
- NOT the ramp (same runaway without it), NOT mesh resolution (r11 == r21 signature), NOT
  `has_thermal` (byte-identical with it off), NOT the BCs (init-time config diff: identical bc
  dicts; only dt / load values differ).
- Tetrahedral meshes (new env knobs `HEX_CELLS=0`, `FAULT_REFINE=<mult<1>`, `resol_` respected for
  tetra) make it WORSE: Newton diverges in the ramp on both unrefined (20.7k cells) and
  fault-refined (16.9k cells, 948 fault cells) tetra meshes.
- PEN_STUCK initialization does not help: with zero initial traction phi = 0 >= 0 flips everything
  to SLIP in the first Newton iteration.
- An engine-level row overwrite of the "Y row" is WRONG: the contact equations are permuted
  (`permut` by |n| components) and the local tangent basis has t1 = strike ([0,1,0]), t2 = in-plane,
  so the global-Y Jacobian row holds the **in-plane** slip equation for this geometry.

## What is implemented (safe, off by default)

`contact.zero_strike_gap` (contact.h/.cpp + pybind): in the SLIP/PEN branch of
`add_to_jacobian_return_mapping`, BEFORE the rotation back to cartesian columns and the eps_n
scaling, the strike-tangential local equation (row rs = tangential row of S with the largest
global-Y component) is replaced by a stick penalty `eps_t * g_strike = 0`. Verified: strike gap
held at exactly 0, tractions stay physical (no NaN — note the Matrix slice API takes a FLAT index:
`F(rs * F.N, {F.N}, {1})`, not a row index).

## Remaining blocker

With the strike DOF pinned, the first protocol step limit-cycles (ru 3.31 <-> 9.12, period 2):
at near-zero shear the in-plane SLIP equation alternates between its two sub-branches each Newton
iteration (`Ft_trial_norm > EQ_TOL/100` slip mapping vs the else stick-penalty), because
`F_trial = flux_n + eps_t*dg` flips between ~0 and finite as dg toggles. The state logic
`phi >= 0 -> SLIP` also keeps all cells SLIP from iteration 1 (phi = 0 at zero traction).

Fix direction (not yet implemented): make the stuck branch the default at near-zero shear —
e.g. state update `phi >= tol_phi` (a small positive threshold scaled by mu*|f_n| or eps) instead
of `phi >= 0`, and/or hysteresis on the slip/stick sub-branch inside SLIP so a cell that entered
the stick sub-branch stays there within the Newton loop unless phi grows beyond a finite margin.
Must not regress: synthetic sawcut (uniform + 2rocks, 20/20) and the thermal T-constant cases.

## Session facts worth keeping

- 2rocks poroelastic regression bisect: `be8a339` FRAC_BOUND tip pinning breaks
  `lab_2rocks sawcut_resol_11` (dies step 1, 13 cuts); without pinning it converges 20/20.
  Pinning must not be applied to bi-material faults (or must be gated).
- The abrupt thermal-case load (`model.py` thermal block `time_stage_1=1` with dt=60: full 35 MPa
  in one step) was the reason `lab_uniform_thermal` contact chattered; with a gradual ramp and
  T held constant (`inj_dt=None`) BOTH `lab_uniform_thermal` and `lab_2rocks_thermal` converge
  10/10 with the fault slipping — the THERMOPOROELASTIC engine + contact + fault thermal-traction
  term is sound under mechanical loading.
- The mech engine is single-threaded by design (`thmc_model.py` exits if OpenMP threads != 1);
  Release builds (build_release/, pyds installed in darts/, Debug backups in
  darts/_debug_pyd_backup/) are ~10-60x faster than Debug for these meshes.
- Protocol contact runs need: load ramp prepended (measured protocols start at ~46 MPa preload),
  no tip pinning; Indiana (soft rock) additionally CONTACT_DAMPING=0.3 + longer ramp +
  MAX_NEWTON=250 (converging when killed).

Cross-links: [[mech_discretizer_contact]], [[thermal_fault]], [[gap_gradient_terms]].
