# Contact vs no contact: homog and heter, 2D / 5 layers / 3D (THM_vs_nucleus_of_strain)

Branch `ilshat/mech_discretizer_contact`. Follows `contact_in_field_scale_model.md`.

## Goal

Run the homog and heter cases with and without frictional contact on the fault, in three sizes, and compare the fault state and the run time:

- first without contact, to check that the fault is stable at the start and slips during production and injection;
- then with contact.

## Setup

- Conda env `thm_contact`, `PYTHONPATH` = repo root (fresh Release MT build), `OMP_NUM_THREADS=1`, one engine thread.
- Contact runs: `CONTACT_EPS_T_SCALE=1e-4`, `CONTACT_DAMPING=1.0`.
- Biot 0.9, ν 0.25 in every tag (K0 = 1/3). For heter the per-tag E contrast is kept (sand 20 GPa, shale 10 GPa).
- THM runs: 730 days, 30-day reports. HM runs (heter): 150 days, 10-day reports.
- Sizes: 1 layer along y (2D), 5 layers, full domain (3D, 20 layers).
- A run was stopped when it printed nothing for 10 minutes, passed 40 GB, or passed 60 minutes. A stopped 3D contact case was repeated on 5 layers.

## Cases (`cases/homog.py`, `cases/heter.py`)

Each name has the variants `_hm`, `_hm_contact`, `_thm`, `_thm_contact`; the contact variants are the plain ones through `_set_contact`.

| Size | homog | heter |
|---|---|---|
| 1 layer | `homog_1layer_biot09_nu025_*` | `heter_1layer_biot09_*` |
| 5 layers | `homog_5layer_biot09_nu025_*` | `heter_5layer_biot09_*` |
| 3D | `homog_biot09_nu025_*` | `heter_biot09_*` |

- `heter` takes a `thermal` argument now (default True, as before).
- `set_single_y_layer(idata, n_layers=1)` sets `domain_h = n_layers * layer_dy`.

## Results

Sim time is the "Total elapsed" of the simulation loop. RAM is the peak working set, measured only for the runs started by the watchdog. n/m: not measured. FSP is the maximum over the fault. Slip area comes from `fault.py`.

| Size | Model | Contact | Status | Sim time | Peak RAM | FSP max start → end | Slip area start → end |
|---|---|---|---|---|---|---|---|
| 1 layer | homog THM | no | done | 17.7 s | n/m | 0.39 → 0.96 | 0 → 33 % |
| 1 layer | homog THM | yes | done | 34.0 s | n/m | 0.39 → 0.63 | 0 → 26 % |
| 1 layer | heter THM | no | done | 33.6 s | n/m | 0.71 → 1.37 | 15 % → 30 % |
| 1 layer | heter THM | yes | done | 79.0 s | n/m | 0.72 → 0.63 | 15 % → 11 % |
| 1 layer | heter HM | no | done | 7.2 s | n/m | 0.71 → 388 | 15 % → 44 % |
| 1 layer | heter HM | yes | failed: timestep collapse (period-2 cycle), stopped | n/a | n/m | n/a | n/a |
| 5 layers | homog THM | no | done | 212 s | 1.9 GB | 0.39 → 0.48 | 0 → 0 % |
| 5 layers | homog THM | yes | stopped at 60 min, reached 690 of 730 d | n/a | 5.2 GB | n/a | n/a |
| 5 layers | heter THM | no | done | 227 s | 2.0 GB | 0.71 → 0.82 | 15 % → 19 % |
| 5 layers | heter THM | yes | stopped at 60 min, reached 570 of 730 d | n/a | 5.1 GB | n/a | n/a |
| 5 layers | heter HM | no | done | 100 s | 1.6 GB | 0.71 → 1.14 | 15 % → 17 % |
| 5 layers | heter HM | yes | stopped at 60 min, reached 0.73 of 150 d | n/a | 3.7 GB | n/a | n/a |
| 3D | homog THM | no | done | 632 s | n/m | 0.39 → 0.46 | 0 → 0 % |
| 3D | homog THM | yes | stalled 26 min in the first Newton iteration, stopped | n/a | about 32 GB | n/a | n/a |
| 3D | heter THM | no | done | 1191 s | 7.0 GB | 0.71 → 0.79 | 15 % → 15 % |
| 3D | heter THM | yes | stalled (10 min without output) | n/a | 14.7 GB | n/a | n/a |
| 3D | heter HM | yes | stalled (10 min without output) | n/a | 12.8 GB | n/a | n/a |

## Findings

- **Homog, no contact.** In 1 layer the fault starts stable and slips under production and injection (33 % of the area, first slip at 30 days). In 5 layers and in 3D it does not slip in 730 days (mcc −13 and −17 bar at the end). The 1-layer plane-strain model overstates the slip.
- **Heter, no contact.** The fault is not stable at the start in any size: 15 % of its area slips at step 0, with mcc +14 bar, also with ν = 0.25 in every tag. The E contrast alone shifts the equilibrated stress on the fault. The heter cases do not meet the "stable at the start" condition yet. In 3D the slip area stays at 15 %.
- **Contact cost.**
  - 1 layer: 1.9× (homog) and 2.4× (heter) the no-contact time.
  - 5 layers: more than 60 minutes against 212 s (homog), at least 17×.
  - The 3D contact cases stall or use tens of GB.
  - The contact runs use the fault mesh with fracture cells, so the cost per layer is much higher. This was not profiled.
- **Heter HM contact** fails or crawls at every size (timestep collapse in 1 layer; 0.73 of 150 days in an hour at 5 layers).
- **`fault.py` in contact runs** reads reconstructed cell stresses (see `contact_in_field_scale_model.md`), so the contact slip areas above are not reliable. Use `contact_state` and `slip_gap` from the `fault*.vtu` files.

## Open points

1. Finish the 5-layer homog contact run with a longer cap (it reached 690 of 730 days) and compare its slip with the no-contact run.
2. Change the heter properties so that the fault starts stable (other E contrast or Biot).
3. Find why contact stalls in 3D and slows down at 5 layers (assembly or linear solve).
4. Remove the period-2 cycles that collapse the timestep in heter HM contact.

## After the direction-reversal fix

Same cases and limits as above, with the engine change from `contact_direction_reversal_fix.md` (a cell whose tangential gap increment reverses between Newton iterations is taken as `PEN_STUCK` for the rest of the timestep). Contact states and slip come from the last `fault*.vtu` (`contact_state`: 1 = PEN_STUCK, 2 = SLIP; `slip_gap` is the largest gap magnitude).

| Size | Model | Status | Sim time (before → after) | Peak RAM | Fault cells in SLIP / PEN_STUCK | Max slip |
|---|---|---|---|---|---|---|
| 1 layer | homog THM contact | done | 34.0 s → 72.1 s | 0.7 GB | 13 / 14 | 0.066 m |
| 1 layer | heter THM contact | done | 79.0 s → 78.6 s | 0.7 GB | 6 / 21 | 0.191 m |
| 1 layer | heter HM contact | done | failed → 34.7 s | n/m | 6 / 21 | 0.40 m |
| 5 layers | homog THM contact | done | stopped at 60 min (690 of 730 d) → 2138 s | 5.2 GB | 0 / 135 | 0 m |
| 5 layers | heter THM contact | done | stopped at 60 min (570 of 730 d) → 1908 s | 5.1 GB | 5 / 130 | 0.050 m |
| 5 layers | heter HM contact | done | stopped at 60 min (0.73 of 150 d) → 1194 s | 3.7 GB | 30 / 105 | 0.121 m |
| 3D | homog THM contact | stalled (10 min without output) | n/a | 14.8 GB | n/a | n/a |
| 3D | heter THM contact | stalled (10 min without output) | n/a | 14.9 GB | n/a | n/a |
| 3D | heter HM contact | stalled (10 min without output) | n/a | 13.0 GB | n/a | n/a |

- The three 5-layer contact runs now finish. Against the no-contact times (212 s, 227 s, 100 s) contact costs 10× (homog THM), 8.4× (heter THM) and 12× (heter HM).
- 5-layer homog contact has no slip, as the no-contact run (mcc −13 bar at the end). The 1-layer homog THM contact run slips little (0.066 m).
- 1-layer homog THM contact took 2.1× longer than before the fix, but at the same iteration count (601 → 622 NI) and with assembly and solve both 2× slower per iteration. A rerun of the same binary took 96 s of solve and 7.2 s of assembly (55 s and 2.45 s in the chain): the run time varies by this much with the load of the machine (other runs on it), so the difference is not the fix, which adds a dot product per contact cell per assembly.
- 3D contact still stalls in the first Newton iteration (about 13–15 GB at the stop, no output for 10 minutes), so the stall is not the reversal cycle. It is the direct linear solve: contact runs use SuperLU (`set_solver_contact`, the FS-CPR has no stage for the gap unknowns). At 5 layers the linear solve is 99.7 % of the simulation time (1167 of 1170 s, 300 solves, 3.9 s each; assembly 3.3 s), and the 3D model has 4× the unknowns (88 686 cells × 4 variables), so the first factorization alone does not finish in 10 minutes. The 5-layer contact slowdown (8–12×) has the same cause. A preconditioned iterative solve with a gap stage is needed for 3D.
- In the earlier version of `contact_direction_reversal_fix.md` the 1-layer HM states were counted with the wrong code: state 1 is PEN_STUCK, not SLIP. The table above and the note are corrected.
- The 1-layer THM numbers of the first table (slip area from `fault.py`) are not comparable with the SLIP counts here.

## Heter E contrast for a stable start

The step-0 slip of the heter cases (15 % of the fault, mcc +13.8 bar) comes from the E contrast: where the fault puts sand against shale, the initial equilibrium is past the Mohr-Coulomb limit. Step 0 of `heter_1layer_biot09_hm` without contact (Biot 0.9, ν 0.25):

| E sand / shale, GPa | Slip area at step 0 | mcc max at step 0 |
|---|---|---|
| 20 / 10 (heter) | 14.8 % | +13.8 bar |
| 10 / 20 | 25.9 % | +38.7 bar |
| 10 / 15 | 18.5 % | +12.0 bar |
| 15 / 10 | 0 | −3.6 bar |

The Biot 0.9 heter cases (`_heter_1layer_biot09`, `_heter_biot09`, through `_biot09_props`) now use sand 15 GPa / shale 10 GPa; `heter` itself is unchanged. With it the fault is stable at step 0 in all sizes (mcc −3.6 bar in 1 layer, 5 layers and 3D) and slips under injection from 10 days (1 layer: 7 % at 10 days, 41 % at 150 days; 5 layers: 0.7 % and 3D: 0.2 % at 10 days). The heter rows of the tables above were computed with sand 20 GPa.

## Pardiso for the contact runs

`CONTACT_LINEAR=pardiso` (`set_solver_contact`) replaces SuperLU by the MKL Pardiso direct solve (`pypardiso`, installed in `thm_contact`). Runs with E sand 15 GPa (previous section), `CONTACT_EPS_T_SCALE=1e-4`, `CONTACT_DAMPING=1.0`.

| Case | Solver | Status | Sim time | Peak RAM | Fault state at the end |
|---|---|---|---|---|---|
| 1 layer heter HM contact, 150 d | SuperLU | done | 25.0 s (NI 44) | n/m | max slip 0.50 m |
| 1 layer heter HM contact, 150 d | Pardiso, 1 thread | done | 14.2 s (NI 47) | n/m | max slip 0.43 m |
| 5 layers heter HM contact, 150 d | Pardiso, 1 thread | done | 133 s | 2.7 GB | max slip 0.084 m, 23 of 135 cells > 1 mm |
| 3D heter HM contact, 150 d | Pardiso, 1 thread | done, 196 steps, 0 cuts | 5393 s | 6–18 GB | max slip 0.077 m, 19 of 540 cells > 1 mm |
| 3D heter THM contact, 730 d | Pardiso, 1 thread | stalled: first solve > 10 min | n/a | 24.9 GB | n/a |
| 3D homog THM contact, 730 d | Pardiso, 1 thread | stalled: first solve > 10 min | n/a | 24.6 GB | n/a |
| 3D heter THM contact, 1 d | Pardiso, 8 MKL threads | done, 12 solves | 1250 s | 27.3 GB | no slip at 1 d |

- The 3D HM contact case runs with Pardiso (SuperLU did not finish the first solve). Its slip follows the 5-layer case within 10 % (0.053 against 0.054 m at 50 days, 0.077 against 0.084 m at 150 days).
- 3D THM (5 unknowns per cell) needs about 2 minutes per solve with 8 MKL threads and 25–27 GB at each factorization; 730 days (at least 146 steps with `dt_max` 5 days) would take about 5–6 hours per case. Not run.
- SuperLU and Pardiso agree to about 1e-10 in slip at most report steps of the 1-layer HM case, but at some steps the two runs end in different stick/slip states (4–14 of 27 cells), and they end 15 % apart in the maximum slip. The SLIP count also jumps between report steps in both (13 → 7 → 13 → 3 with SuperLU). The contact answer is not unique at round-off level with the reversal guard: whether a cell is held stuck in a step depends on a sign test of its gap increment.

## Heter thermal expansion contrast

`heter_1layer_biot09_thexp_thm(_contact)`: thermal expansion sand 1e-5, shale 2e-5 1/K (E sand 15 GPa). 730 days:

| Case | Step-0 mcc | End slip area / mcc max (no contact) | Max slip with contact |
|---|---|---|---|
| uniform 1e-5 | −3.7 bar | 25.9 % / 40.5 bar | 0.1614 m (12 cells > 1 mm) |
| shale 2e-5 | −3.7 bar | 25.9 % / 40.3 bar | 0.1612 m (12 cells > 1 mm) |

The contrast has no effect: the cooling stays in the sand (ΔT down to −32.7 K, 738 of 940 cells by more than 1 K), the shale changes by less than 2 K (overburden −1.9 K, underburden −0.9 K). For it to matter the shale has to cool (longer injection, or wells perforated near the sand-shale contact).
