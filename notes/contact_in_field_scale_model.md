# Frictional contact in the field-scale model (THM_vs_nucleus_of_strain)

Branch `ilshat/mech_discretizer_contact`. These changes are not committed yet.

## Goal

The case is homog with one layer along Y, Biot = 0.7 and ν = 0.2, and the fault is in the slip condition.

The target run is HM (`thermal=False`). It uses pm::contact on the fault (MECH_DISCR scheme, RETURN_MAPPING). The baseline is the same model without contact, where slip is evaluated only in post-processing by `fault.py`.

## Environment

- Conda env is `thm_contact`. darts is not installed there in editable mode. Point `PYTHONPATH` at the repo root so that the repo `darts/` (cp311 Release pyds) is used.
- C++ build:
  - VS2022 Release, `OPENDARTS_CONFIG=MT`, build tree `build_release/`.
  - Build with `cmake --build build_release --config Release -j 8`.
  - Install with `cmake --install build_release --config Release`, which installs into `darts/`.
- Set `OMP_NUM_THREADS=1` when the Model is instantiated directly from a script.

## Cases (`cases/homog.py`)

- `homog(thermal=True)` uses `base_THM()` when thermal is on and `base_HM()` otherwise.
- `homog_1layer_biot07_nu02(thermal)`:
  - applies `set_single_y_layer`;
  - sets biot 0.7 and nu 0.2;
  - calls `recompute_rock_derived`.
- `homog_1layer_biot07_nu02_hm` is the HM doublet with MASS_RATE control.
- `homog_1layer_biot07_nu02_hm_contact` is the same with:
  - `other.contact = True`;
  - `friction = rock.friction`;
  - `perm_frac = 10`.
- `homog_1layer_biot09_nu025_hm` and `homog_1layer_biot09_nu025_hm_contact` use Biot 0.9 and ν 0.25 (K0 = 1/3).
  - With these values the fault starts stable and the injection brings it to slip.
  - The doublet and contact settings are shared through the helpers `_set_hm_doublet` and `_set_contact`.

## Code changes

### `reservoir.py`
- Contact is enabled through `idata.other.contact`. When it is on:
  - the mesh is `mesh_fault.msh`, with fault tag 9991 passed as `fracture_tags`;
  - the discretization cache is disabled;
  - `init_fractures` is called;
  - fracture-cell volumes are taken from `discr_mesh.volumes`. With zero volumes the linear system is singular during equilibration.
- `p_init` and `t_init` cover matrix and fracture cells.
- `init_heterogeneous_properties` receives `idata`.
- `_setup_fault_mapping` (contact branch):
  - maps fault faces to fracture cells with a KD-tree;
  - uses the two matrix neighbours of each fracture cell;
  - takes the engine connection in whichever direction it exists.
- `save_fault_traction` also writes `gap`, `slip_gap` and `contact_state` (0 TRUE_STUCK, 1 PEN_STUCK, 2 SLIP, 3 FREE).
- `write_to_vtk` indexes state, initial state, stresses, porosity, Biot and strain by `cell_ids`.
  - With `mesh_fault.msh` the engine cell order differs from the VTK block order. Without this indexing, cells were written with another cell's stress (|σ| up to 1.6e5 bar).

### `model.py`
- `ContactNewtonSolver(MechanicsNewtonSolver)`:
  - The u residual passes after a 1e-6 relative reduction within the timestep.
  - The gap check uses `gap_tolerance = 1e-4`.
  - Each iteration prints rp, ru, re, rg, rwell and the number of slipping cells.
- `set_solver_contact()`:
  - direct SuperLU;
  - dt_first 0.01 day, mult 8, max 5 days;
  - tolerance 1e-6, max 60 iterations;
  - cuts the timestep on linear non-convergence.
- `setup_contact()`:
  - RETURN_MAPPING with `scale_rows=True`;
  - `contact_newton_damping` from env `CONTACT_DAMPING` (default 0.5);
  - initial state SLIP;
  - STATIC friction, TERZAGHI criterion, ZERO_GAP_CHANGE normal condition;
  - `mu0 = mu = friction`;
  - `zero_strike_gap` when the domain is a single layer along Y;
  - `eps_t` multiplied by env `CONTACT_EPS_T_SCALE` (default 1.0, i.e. unchanged).
- `release_contact()` sets `states` and `states_n` back to SLIP after equilibration. During `find_equilibrium` the engine forces all contact cells to TRUE_STUCK, and that state would otherwise persist.

### `main.py`
- Calls `m.setup_contact()` after `m.init()`.
- Calls `m.release_contact()` once `find_equilibrium` is switched off.

### `darts/reservoirs/unstruct_reservoir_mech.py`
- In `init_fractures` (mech branch), `fault_areas` come from the matrix–fracture connection area. The previous value, volume / 1e-4, was about 15× too large. An assert checks that all areas are > 0.

### `engines/src/mech/contact.cpp` (`merge_tractions_mech`)
- TERZAGHI criterion (σn − p_fault, consistent with `fault.py`):
  - the fault pressure term is multiplied by the fault area;
  - the pressure Jacobian column `Fpres_coef` gets the same area factor.
- Connection orientation is taken from the sign of the Biot pressure coefficients projected on n. Three cells had their traction reversed because their connection pointed the other way.
- The orientation fix also affects the BIOT criterion path, so the lab mech-contact cases need to be rerun.

## Status

### Baselines without contact
- **THM, 60 years:** 100 % of the fault slips at step 0 and 63 % at the end.
- **HM, 10 years:** 100 % at step 0 and 66.7 % at the end.

### Contact run (HM)
- After the fixes, φ/area matches `fault.py`'s critical stress on all 27 fault cells (e.g. cell 4417: 32.99 vs 32.975 bar).
- Equilibration (dt = 1e8 days, all cells stuck) converges.
- The first step after release converges. The whole fault slips by 0.1–0.25 m.
- **With the default `eps_t` the following timesteps do not converge.** A smaller `eps_t` resolves this; see the next section.
  - All 27 cells stay in SLIP. rg wanders between 5e-4 and 6e-3 for 60 iterations and never reaches 1e-4.
  - With damping 0.5, rg decreases for a few iterations and then jumps back.
  - Changing `gap_tolerance` and `zero_strike_gap` did not help.
  - The timestep is cut to 0.01–0.08 day.
  - The last run, `run_contact_short.log`, was stopped at step 4, t = 0.81 day.

### Cause of the limit cycle: the tangential penalty
- Hysteresis on the stick/slip state would not help: all 27 cells stay in SLIP while Newton cycles.
- `init_fractures` sets `eps_t = f_scale * G = 1e8 * 8.3e4 ≈ 8.3e12`.
  - The return mapping's trial traction is `F_trial = f_n + eps_t * dg`. At this penalty a gap increment of 1e-5 m already outweighs the fault shear force (33 bar × area).
  - The friction direction therefore follows the sign of a tiny gap increment and flips between Newton iterates. The trace shows dg alternating between about 1e-5 m and 0.2–0.36 m.
- `eps_t` is writable from Python. Results of 30-day runs of `homog_1layer_biot07_nu02_hm_contact`:

| eps_t scale | damping | reaches 30 days | steps | timestep cuts |
|---|---|---|---|---|
| 1 | 0.5 | no, stalls at 0.81 day | – | many |
| 1e-4 (eps_t ≈ 8.3e8) | none | yes | 10 | 5 |
| 1e-3 | none | yes | 16 | about 10 |
| 1e-4 | 0.5 | yes | 19 | 11 |

- Some steps of the Biot 0.7 case still fall into an exact period-2 cycle and get cut. In the cycle all 27 cells are in SLIP, while the converged solution has 15–17 slipping cells.
- With the smaller penalty a stuck cell carries an elastic tangential displacement of about 0.4 mm. That is the accuracy cost of the smaller penalty.

### Biot 0.9, ν 0.25 case (fault stable at start, slips during injection)
- **Without contact** (`homog_1layer_biot09_nu025_hm`, 2 years, 30-day reports):

| time [days] | FSP max | mcc max [bar] | slip area |
|---|---|---|---|
| 0 | 0.39 | −22 | 0 % |
| 30 | 0.78 | 17 | 14.8 % |
| 60 | 1.41 | 48 | 29.6 % |
| ≥ 120 | 6.4 and rising | 80 and rising | 44.4 % (plateau) |

- **With contact** (`homog_1layer_biot09_nu025_hm_contact`, 150 days, 10-day reports, `CONTACT_EPS_T_SCALE=1e-4`, `CONTACT_DAMPING=1.0`):
  - 1 timestep cut and 1–3 Newton iterations per step; most steps converge to rg ≈ 1e-16.
  - Slip starts between 10 and 20 days. Slipping cells (`contact_state`) and max slip:

| time [days] | slipping cells (of 27) | max slip [m] |
|---|---|---|
| 10 | 0 | 3.7e-4 (stuck, elastic penalty displacement) |
| 20 | 5 | 0.015 |
| 30 | 10 | 0.053 |
| 50 | 14 | 0.125 |
| 80 | 15 | 0.198 |
| 150 | 15 (56 %) | 0.287 |

  - The `fault.py` stress check in the contact run still reports mcc up to +22 bar and a slip area of 22 %, which contradicts the contact states. It reads the reconstructed stresses of the fault-adjacent cells (see below). For contact runs use `contact_state` and `slip_gap`.

### Known limitations
- The engine reconstructs cell stresses for the 54 fault-adjacent cells from 6 connections against 5 geometric faces. This affects output only and has not been fixed. It also makes the `fault.py` slip check unreliable in contact runs.
- `fault0.vtu` shows all cells as SLIP. It is written after `set_state(SLIP)` and before equilibration, so only the label is wrong; the slip there is zero.

## Next steps

1. Choose the tangential penalty: make a scaled `eps_t` (about 1e-4 of the current one) the default for these cases, or fix `f_scale` / the scaling with area and cell size in `init_fractures`.
2. Remove the remaining period-2 cycles. One option: hold a cell stuck for the rest of the timestep once its slip direction reverses between Newton iterations.
3. Tighten the gap tolerance (1e-4): short steps pass in one iteration with rg ≈ 8e-5.
4. Fix the stress reconstruction of the fault-adjacent cells so that `fault.py` agrees with the contact states.
5. Rerun the lab mech-contact cases to check the orientation change in the BIOT path.

## Diagnostic scripts

These are in the session scratchpad, not in the repo:
- `diag_contact.py`: per-cell φ, fault stress and area at the first transient iteration.
- `diag_step2.py`: traces cells through the Newton iterations of step 2.
- `cmp_sol0.py`: compares two `solution0.vtu` files by cell centroid.
- `check_conns.py`: engine connections vs geometric faces per cell.
