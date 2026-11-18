# Cell stresses of contact runs: fault faces in `eval_stresses_and_velocities`

Branch `ilshat/mech_discretizer_contact`, fix in `79a80e7fa`
(`engines/src/mech/engine_super_elastic_cpu.tpp`). Found on 18-11-2026, after merging `development`
(`04712b137`).

## Summary

In a contact run, `engine_super_elastic_cpu::eval_stresses_and_velocities` read the cell-centred
stress and velocity reconstructions at the wrong place. The discretizer leaves the fault
(`MAT_FRAC`) faces out of those reconstructions, but the engine:

1. indexed them by `adj_matrix_offset`, which counts the fault faces;
2. counted both engine connections of each fault face (traction and flow).

So every matrix cell after the first fault-adjacent one used another cell's coefficients. The
fault-adjacent cells also used a wrong stride, and the last cells read past the end of
`stress_approx`.

- **What was wrong:** only the output computed there, which is the cell total and effective
  stresses, the strains derived from them in `write_to_vtk`, and the Darcy velocities.
- **What was not:** the solution itself (displacements, pressure, gaps, contact states) and the fault
  tractions, which come from the connection forces.
- **Why it showed up now:** `development` makes the discretizer allocate `stress_approx` at its exact
  size. The read past the end then became an access violation right after the equilibration step.

## Symptom

`THM_vs_nucleus_of_strain` contact cases, run on the merge build, died right after the equilibration step:

```
Windows fatal exception: access violation

Current thread 0x00001c80 (most recent call first):
  File "...\models\THM_vs_nucleus_of_strain\reservoir.py", line 525 in write_to_vtk
  File "...\darts\models\thmc_model.py", line 53 in reinit
  File "...\models\THM_vs_nucleus_of_strain\main.py", line 531 in run
```

Line 525 is `engine.eval_stresses_and_velocities()`. The cases without contact (`rect_17x17x15`,
`thm_rect_17x17x15`) were fine.

## Data layout

### Discretizer: the reconstruction leaves the fault faces out

`MechDiscretizer::calc_cell_centered_stress_velocity_approximations` builds, per matrix cell, a
least-squares map from face tractions to the cell stress (`SUM_N(ND) x ND*n_faces` = 6 x 3·n_faces)
and from face fluxes to the cell velocity. Fault faces do not take part:

```cpp
// count contributing connections per cell and compute per-cell output offsets
for (index_t loop_face_id = mesh->adj_matrix_offset[i]; ...)
{
  const auto& conn = mesh->conns[mesh->adj_matrix[loop_face_id]];
  if (conn.type != mesh::MAT_FRAC) { n_faces++; }
}
stress_offsets[i + 1] = stress_offsets[i] + SUM_N(ND) * ND * n_faces;
```

The slice of cell i therefore starts at `18 · (non-fault faces of cells < i)`.

### Discretizer: a fault face gives two engine connections

`calc_interface_approximations` emits, for a fault face of matrix cell i, the across-fault
traction connection (to the opposite matrix cell `m2`, with the gap in its stencil) and then the
matrix → fault flow connection (to the fracture cell `f`):

```cpp
// 1) across-fault traction connection (cell_id1 -> m2), both-sided average
cell_m.push_back(cell_id1);  cell_p.push_back(m2);
...
// 2) matrix -> fault fluid flow connection (continuous pressure) with Biot u*n term
cell_m.push_back(cell_id1);  cell_p.push_back(f);
```

Both have `block_m == i`, and both have `block_p` below `n_res_blocks`, so the engine's
"skip well connection" test lets them through.

### Engine: old indexing

```cpp
for (index_t face_id = 0; conn_id < n_conns && block_m[conn_id] == i;)
{
  j = block_p[conn_id];
  if (j >= n_res_blocks && j < n_blocks) { conn_id++;  continue; }   // wells only
  const auto& conn = conns[adj_matrix[adj_matrix_offset[i] + face_id]];
  ...                                // traction of connection conn_id -> slot `counter`
  counter++;  face_id++;  conn_id++;
}
// stresses
tmp1 = n_sym * ND * adj_matrix_offset[i] + c * ND * counter;   // <- counts fault faces
```

![layout](figures/eval_stresses_layout.png)

For a fault-adjacent cell, three things go wrong:
- `counter` is one more per fault face than the reconstruction has columns, so the component stride
  `c·ND·counter` is wrong.
- The fault face's two connections take two slots. The second one also advances `face_id`, so the
  faces after it are paired with the wrong adjacency entry (wrong normal and `t_face` in the
  effective-stress term).
- From the next cell on, `adj_matrix_offset[i]` exceeds the true slice start by one face per fault
  face seen so far.

## Measured (heter_1layer_biot09_hm_contact)

4406 matrix cells, 27 fault cells, 54 fault-adjacent matrix cells (each touches one fault face).

| quantity | value |
|---|---|
| `len(stress_approx)` | 395 568 (= 18 · 21 976 non-fault faces) |
| largest index read, old | 396 540 (972 past the end) |
| cells whose old `counter` ≠ reconstructed faces | 54 (6 vs 5) |
| first fault-adjacent cell / first shifted slice | 62 / 63 |
| cells reading past the end, old | 11 (the last ones) |
| shift at the last cell | 54 faces |

![offsets](figures/eval_stresses_offsets.png)

## Effect on the output

The figures below rebuild the total stress in Python from the engine's own face tractions
(`hooke_forces + biot_forces`) and `discr.stress_approx`, once with each indexing, at the
equilibrium state of the same run. The fixed version matches the engine's `total_stresses`
exactly (max difference 0.0). The old one is what the pre-fix engine computed, apart from the 11
cells whose read went past the array (left blank here; the old engine read whatever memory followed).

![maps](figures/eval_stresses_maps.png)

With the old indexing the field is wrong in almost the whole domain: everything after cell 63 reads a
neighbour's slice. The errors are of the order of the stress itself.

### Lab case

`lab_uniform sawcut_resol_11` (mech_discretizer, contact; `models-for-induced-seismicity/lab_scale/lab_experiment_models`),
run on 11-11-2026 (before the merge) and 18-11-2026 (merge + fix), top point (`top_point.csv`):

- Bit-identical: `U_x/U_y/U_z`, `P`, every `*_traction` column (fault normal/shear stress, FSP, MCC,
  slip area from the tractions), strains and times.
- Changed: `stress_*`, `total_stress_*` and the fault quantities computed from the cell stress
  (`Stress_normal`, `Stress_shear`, `FSP`, `MCC*`, `slip_area_stress`).

| last step | old | fixed |
|---|---|---|
| `total_stress_zz` [MPa] (axial load) | 5.5 | 191.9 |
| `total_stress_xx` [MPa] | 202.4 | 34.1 |
| fault shear from cell stress [MPa] | 40.3 | 59.9 |
| fault shear from tractions [MPa] | 50.0 | 50.0 |

![lab](figures/eval_stresses_lab.png)

The old zz and xx are swapped in effect: with the load along z, the axial stress of the top cell
came out near zero and the lateral one carried the load.

## Why it did not crash before

Before the merge, `stress_approx` was filled with `insert` at its end, so the vector had spare
capacity and the read past the end stayed inside its allocation:

```cpp
stress_approx.insert(std::end(stress_approx), std::begin(st_approx.values), std::end(st_approx.values));
```

`development` (OpenMP in the mech discretizer) sizes it exactly and writes each cell's slice in parallel:

```cpp
stress_approx.resize(stress_base + stress_offsets[n_matrix_cells]);
...
std::copy(std::begin(st_approx.values), std::end(st_approx.values),
          stress_approx.begin() + stress_base + stress_offsets[i]);
```

## Fix (`79a80e7fa`)

```cpp
// The cell-centred stress and velocity reconstructions of a matrix cell
// (MechDiscretizer::calc_cell_centered_stress_velocity_approximations) leave out its fault
// (MAT_FRAC) faces, so their slices are indexed by the count of the other faces, not by
// adj_matrix_offset, which counts the fault faces too.
std::vector<index_t> face_offset(n_matrix + 1, 0);
for (index_t i = 0; i < n_matrix; i++)
{
  index_t n_faces = 0;
  for (index_t k = adj_matrix_offset[i]; k < adj_matrix_offset[i + 1]; k++)
    if (conns[adj_matrix[k]].type != mesh::MAT_FRAC) n_faces++;
  face_offset[i + 1] = face_offset[i] + n_faces;
}
...
  // a fault face has two connections (the across-fault traction to the opposite matrix cell,
  // then the matrix->fault flow) and is not part of the stress reconstruction
  if (conn.type == mesh::MAT_FRAC) { conn_id += 2; face_id++; continue; }
...
tmp1 = n_sym * ND * face_offset[i] + c * ND * counter;   // stresses
tmp1 = ND * face_offset[i] + d * counter;                // Darcy velocities
```

Without contact there are no `MAT_FRAC` faces, so `face_offset == adj_matrix_offset` and nothing
changes.

## Checks

- Python rebuild of the fixed indexing = engine `total_stresses` (max |diff| 0.0), heter 1-layer HM,
  equilibrium state.
- The contact runs complete. 1-layer heter cases with the settings of the 13-11 record (FS-CPR / FS_UPG,
  single thread, `CONTACT_EPS_T_SCALE=1e-4`, `CONTACT_DAMPING=1.0`; HM `sim_time=150, report_step=10`,
  THM `sim_time=750, report_step=30`):

  | case | steps (cuts) | NI | LI | 13-11 record (steps / NI / LI) |
  |---|---|---|---|---|
  | heter 1L HM | 20 (0) | 73 | 1187 | 20 / 74 / 671 |
  | heter 1L THM | 30 (0) | 80 | 2167 | 30 / 76 / 1529 |

  Steps and Newton iterations agree. The higher GMRES counts are not from this fix
  (`eval_stresses_and_velocities` is output only). They come with the merge of `development`, which
  changed FS-CPR, the hypre AMG and GMRES; that is a separate issue.
- Lab `lab_uniform sawcut_resol_11`: 20/20 steps, solution bit-identical to the run before the merge
  (see above).

## What to redo

Stress-based outputs of contact runs made before `79a80e7fa` are wrong:
- `solution*.vtu`: `tot_stress`, `eff_stress`, `delta_*_stress`, `strain`, and `velocity` if written.
- Lab `top_point.csv`: the stress columns and the fault quantities without the `_traction` suffix.

The fault post-processing of `THM_vs_nucleus_of_strain` (`fault.py`, `fault<N>.vtu`, FSP) uses the
connection forces (`save_fault_traction`) and is not affected.

## Reproduce

```bash
# from models/THM_vs_nucleus_of_strain, merge build
export PYTHONPATH='D:\ilshat\open-darts_THM_contact;D:\ilshat\open-darts_THM_contact\models\THM_vs_nucleus_of_strain'
export OMP_NUM_THREADS=1 CONTACT_LINEAR=fs_cpr CONTACT_EPS_T_SCALE=1e-4 CONTACT_DAMPING=1.0
python ../../notes/scripts/eval_stresses_index_analysis.py heter_1layer_biot09_hm_contact stress_index_hm.npz
python ../../notes/scripts/eval_stresses_index_figures.py stress_index_hm.npz \
    <lab results>/mech_lab_uniform_box_sawcut_resol_11_contact__pre_merge_bak/top_point.csv \
    <lab results>/mech_lab_uniform_box_sawcut_resol_11_contact/top_point.csv ../../notes/figures
```

The analysis script stops the run at `reinit` (equilibrium state) and writes the npz. It does not
change the results folder beyond what `run()` writes up to that point.
