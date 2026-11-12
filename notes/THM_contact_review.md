# Review: `ilshat/mech_discretizer_contact` after merging `development`

Merge commit: `06a7df90` (local, not pushed). `development` at `30e4b274`.

## Merge resolutions

- **`models/THM_vs_geomech_proxy/`**: `development` renamed it to `models/THM_vs_nucleus_of_strain/`
  (squashed MR `cee7072f`), and `geomechanics.py` moved to `darts/physics/geomechanics/nucleus_of_strain/`.
  The branch only carried the older pre-squash history there, so the old folder was removed from git
  (`git rm -r --cached`). The files remain on disk untracked, including the uncommitted edit to
  `gen_fault_msh.py` and the results folders.
- **`models/run_test_suite2.py`, `darts/models/output.py`, `darts/physics/mech/poroelasticity.py`**: took `development`.
- **`unstruct_reservoir_mech.init_heterogeneous_properties`**: kept `development`'s vectorized per-tag
  fill, re-added `if idata is not None: self._append_frac_properties(idata)`; docstring extended with
  the `idata` note.
- **`mech_discretizer.cpp` `keep_same_stencil_gradients`**: combined `development`'s `align_stencil`
  lambda (p and T gradients) with the branch's contact handling (skip fracture cells,
  `expand_to_stencil(u_grad, ...)`). p, T and u gradients now share the union stencil.
- **Third `mech_discretizer.cpp` hunk**: took the branch (new contact functions).
- **`thmc_model.py:290`**: `contact.N_VARS = self.physics.engine.get_n_vars()`, because
  `development` removed the static `engine.N_VARS` binding. This merged without a textual conflict but
  would crash the contact path.

## Build

- `build_release` (VS2022, Release, `OPENDARTS_CONFIG=MT`) regenerated with `cmake --fresh` and an
  explicit `Python_EXECUTABLE` from conda env `thm_contact_debug`; the old cache referenced a removed
  MSVC toolset and picked up a system Python.
- `thirdparty/hypre` and `thirdparty/superlu` submodules synced to their pins (HYPRE v3.1.0-38,
  SuperLU v7.0.1) and rebuilt into `thirdparty/install` (previously HYPRE 2.31, no SuperLU).
  The Debug `build/` uses the same install.
- Env `thm_contact_debug`: installed `pytest`; upgraded `open-darts-flash` 0.12.2 -> 0.14.0 (pinned
  in `pyproject.toml`).

## Tests

| Check | Result |
|---|---|
| `pre-commit` on changed Python files | pass |
| `pytest tests` (excluding GPU and Linux-only) | 145 passed, 1 skipped (includes THM `test_mech_discretizer_consistency`) |
| `discretizer/tests/compare_discretizers` (poro + thermo-poro) | pass |
| `models/displaced_fault_reactivation` `run_tests()` (shared contact code) | pass |
| `models/run_test_suite2.py` | 71 of 74 pass |

Suite failures, none caused by the branch:

- `terzaghi_pm_discretizer_rect` (linear iterations 1365 vs ref 1486, -8.1%) and
  `terzaghi_pm_discretizer_wedge` (6776 vs 6202, +9.3%). Pure `origin/development` built separately
  gives identical counts, so these fail on `development` too; the Windows references likely predate
  the CPR block-ILU(0) changes.
- `carbonated_water`: `IPhreeqc.dll` missing (build without Phreeqc).

Not validated: mech-discretizer contact end to end. The only harness is the lab model in
`models-for-induced-seismicity`, which still uses APIs removed from `development`
(`linear_solver_types`, `DataTS`, `set_solver_params`, `params.linear_type`, `ls_params`,
`params.first_ts`/`max_ts`) and reads `engine.N_VARS`.

## Findings

### Should fix

1. **Gap sign wrong for every fault after the first**
   (`darts/reservoirs/unstruct_reservoir_mech.py:2375`).
   `ref_contact_cells = np.full(n_fracs, frac_range[0])` gives the discretizer one sign reference
   for all fracture cells, while the loop at `:2404` builds one contact per fault tag and each
   contact's `get_fault_sign_self` uses its own `cell_ids[0]` as `ref_normal`. With more than one
   fault whose normals are not aligned, discretizer and contact disagree on the gap sign for faults
   2 onward. Fix: set the reference per tag to that tag's first cell.
2. **Temperature not damped in damped Newton**
   (`engines/src/engines/engine_super_elastic_cpu.tpp:1582`).
   The T update uses `newton_update_coefficient` instead of `nu_coef`, so with
   `contact_newton_damping > 0` temperature takes the full step while u, p and z are damped.

### Cleanup before MR

3. **Debug block** `DBG_MOM` in `calc_newton_dev` (`engine_super_elastic_cpu.tpp:1815`) calls
   `getenv` every Newton iteration and prints diagnostics.
4. **Duplicate row scaling**: `SCALE_ROWS` / `scale_rows()` (`engine_super_elastic_cpu.tpp:1288`,
   serial) duplicates `engine_base::dimensionalize_rows<N_VARS>()` (OpenMP, currently unused). The
   pybind `scale_rows` on the derived class shadows `engine_base::scale_rows` under the same Python
   name. Reusing the base version removes ~50 lines.
5. **Stale comments**:
   - `discretizer/src/mech_discretizer.cpp:125` says thermal-traction fault terms are zero, but
     `calc_contact_traction_mech` now adds a T term.
   - `mech_discretizer.cpp:1099` calls the fault insulating ("fourier zeroed below"), but the
     conduction is computed by `twopoint`.
   - `unstruct_reservoir_mech.py:2273`: "no fault thermal-stress term yet".
6. **History in code comments** (belongs in commit messages): `discretizer.cpp:564`
   ("was latent until..."), `contact.cpp:439` ("NOTE: the previous code did fill_n..."), and the
   "do NOT pre-size states_n" note in `init_fault_mech`. Also `conn_mesh.cpp:1683`: the pme variant
   copies the assert message `reverse_and_sort_pm_mech_discretizer` (asserts are debug-only).
7. **Single-material fault properties**: penalties use `idata.rock.E[0]` / `nu[0]`
   (`unstruct_reservoir_mech.py:2400`) for all segments; `biot_frac` and `kcond` use `[0]`;
   `fault_areas = volume / frac_apers[0]`. Wrong for heterogeneous or bi-material faults. Also,
   `init_heterogeneous_properties()` called without `idata` on a fractured mesh leaves property
   vectors short; an assert would catch it.

### MR readiness

8. Six `notes/*.md` files (~900 lines) would add a `notes/` folder that `development` does not have;
   `notes/thermal_fault.md` has an uncommitted local edit.
9. No `CHANGELOG.md` entry, and no in-repo test or model covers the mech-discretizer contact path.
   A small contact case in `run_test_suite2.py` would protect it.
10. **Behaviour changes**:
    - `FRAC_BOUND` connections are now created for any gmsh mesh with fracture-boundary tags
      (`mesh.cpp`); consumers were updated.
    - The Discretizer Fick term is zero for fault connections (`discretizer.cpp`
      `calc_matrix_matrix`), which also affects flow-only fractured models. Suite passes.
    - `mech_discretizer.cpp:169` exits if a fracture cell does not have exactly two matrix
      neighbours, so intersecting faults are unsupported.
11. **Compatibility**: `development`'s removal of `engine.N_VARS` breaks external scripts (the lab
    model reads it at `model.py:876-883`); they should switch to `get_n_vars()`.

### Checked and OK

- Hooke T-column sign: the engine sums hooke + biot + thermal forces, and the contact return mapping
  reads `hooke_forces`.
- pm-path sign through `get_fault_sign_self` unchanged.
- Stuck state is penalty-only, so it needs no thermal force term.
- `P_VAR` vs `ND` in `add_to_jacobian_slip` coincide for pm.
- `biot_traction = b1` equals the averaged value.
