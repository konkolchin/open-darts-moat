# THM vs proxy (nucleus of strain): runtime and memory

Runs of `models/THM_vs_nucleus_of_strain`, 2026-11-04/05, branch `development` at `cb895cad2`
plus uncommitted edits (X/Y fix in the proxy wrappers, `cases/thesis.py`), conda env `dev311`.
The `*_thesis` cases of these runs are now the plain `rect_*` / `thm_rect_*` cases
(`cases/base.py::_set_proxy_benchmark_wells`); `rect_83x83x90` (BHP, old setup) below is now
`input_data_struct_like(..., proxy_benchmark_wells=False)`.

Machine: Intel Core i9-14900K (24 cores, 32 logical), 63.7 GB RAM, 95.7 GB commit limit (RAM + page file).

## THM

| Case | Cells | Physics, time | Engine threads | Wall time | Peak RSS | DARTS estimate |
|---|---|---|---|---|---|---|
| `rect_41x41x66_thesis` | 110,946 | HM, 1 year | default (via `main_nucleus_of_strain.py`) | 3 min 13 s | 7.58 GB | 6.77 GB |
| `rect_83x83x90_thesis` | 620,010 | HM, 1 year | 1 (`main.py`) | 32.6 min | 41.09 GB | 37.84 GB |
| `rect_83x83x90` (BHP, old setup) | 620,010 | HM, 10 years | default (via `main_nucleus_of_strain.py`) | 97 min | 41.38 GB | 37.84 GB |

Breakdown of `rect_83x83x90_thesis` (from the log and file timestamps):
- mesh generation ~1 min
- mesh processing 20.7 min (642,096 nodes, 663,668 elements): the largest part for a 1-year run
- discretization ~4 min
- simulation of 1 year ~6 min
- VTK plots after the run ~3 min

For `rect_83x83x90` (10 years) the mesh processing took 30.3 min and the simulation 55 min.

The DARTS estimate (`16 KB * vars * cells`) is printed before the run; the peak RSS was 1.09-1.12 times it.

## Proxy (nucleus of strain)

| Case | Threads | Wall time | Peak memory |
|---|---|---|---|
| `rect_41x41x66_thesis` | 24 | 1 min 45 s | not measured |
| `rect_83x83x90_thesis` | 24 | 16 min 52 s | ~3.4 GB (working set, sampled every 20 s) |

Modes `plot_horiz_line`, `plot_vertic_line`, `plot_2d_slices`. The proxy for `rect_83x83x90_thesis`
ran as its own process (`run_thm = False`), reading the THM vtu files.

The thread count does not change the proxy memory: `compute_geomech` sizes its outputs by the
number of evaluation points and the OpenMP loop shares the input arrays. Most of the wall time goes
to the 1D plots, which interpolate the THM fields with scipy `griddata(method='linear')` over all
cell centres.

## Estimate for `thm_rect_97x97x90` (thermal doublet, not run)

846,810 cells, 5 unknowns per cell (p, T, ux, uy, uz):
DARTS estimate 16 KB * 5 * 846,810 = 67.7 GB, so ~73 GB peak RSS at the ratio above.
More than the 63.7 GB RAM of this machine: it would page, and with 1 engine thread over 30 years
it would take hours. Run the THM part on a machine with >= 96 GB RAM, then the proxy here.
