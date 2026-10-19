# GPU performance of the 2D carbonated_water simulations: profile, bottlenecks and options

Study of 2026-10-11/12 on oahu (2 x A100 80 GB PCIe, CUDA 13.3), native composer, `fields_mode='table'`,
calcite + dolomite + magnesite (Reaktoro / supcrtbl), 2D 9 x 9 cm, 25^2 ... 800^2 cells; projections to 1600^2 and
3200^2. The study material is not part of the repository; the file names below refer to it: nsys reports (`ns400`,
`ns800`, `ns_tile8_800p`) with `analyze_nsys.py` / `analyze_api.py`, the standalone cuSPARSE benchmark
`bench/ilu_bench.cu`, AMGX configs `amgx/*.json`, the experiment runs `e_*` (driver `scaling/run2d.py`), the code map
`code_map_synth.md` / `code_maps.json`, notes `FINDINGS.md`.

## Summary

1. The linear solver is 84-89 % of the wall time and one thing dominates inside it: the two level-scheduled cuSPARSE
   triangular solves of the block ILU(0) (74 % of the GPU kernel time at 400^2, 68 % at 800^2). In natural cell
   numbering a 2D 5-point stencil has 2 nx - 1 dependency levels per solve, each costing ~6.5 us of in-kernel
   synchronisation whatever its size: the ILU apply costs ~26 nx us (5 / 10 / 21 ms at 200^2 / 400^2 / 800^2). Together
   with the doubling of linear iterations per Newton step at each refinement (22 / 42 / 72) this is why the time per
   linear iteration doubles with nx.
2. The "~5 % of bandwidth" is real for the solver as a whole (~10 % over kernel time at 800^2; 2 % for the ILU apply)
   but it is a symptom of the serial level chain, not a target: no kernel tuning, fp32 storage or launch batching
   shortens the chain. The lever is the elimination ORDER.
3. Red-black cell ordering removes the chain (2 levels) but ruins the preconditioner for this flow-aligned transport
   problem (4x the linear iterations, net 12 % slower at 200^2). Red-black ordering of square TILES with the natural
   order kept inside each tile keeps the ILU quality and removes the chain (3T - 1 levels per triangular solve, independent of nx):
   measured with identical physics (same timesteps and Newton counts), tile 8 / 16 / 32 at 200^2: 1.82x / 1.76x / 1.63x
   faster; tile 8 / 16 at 400^2: 1.93x / 2.08x (2282 / 2118 s instead of 4406 s); 800^2 to 0.2 d: tile 8 / 16 1.67x / 1.88x (5160 / 4583 s instead of 8635 s). Per linear iteration the gain
   is 2.6-3.2x (3.2x at 400^2); the standalone benchmark shows the apply stays O(N) up to 3200^2 and the per-Newton
   factorization drops from 0.3 / 3 / 15 s (800^2 / 1600^2 / 3200^2) to 0.03 / 0.06 / 0.24 s. The ordering needs no
   engine change at model level (`StructReservoir(global_to_local=...)`, `run2d.py --ordering tileT`); the production
   form is a cell permutation of the Schur-reduced system in the solver.
4. After the ordering fix the iteration is bandwidth-bound and the profile is flat: at 800^2 the ILU apply is 35 % of
   the kernel time, the two SpMVs 32 %, GMRES orthogonalisation 14 %, AMGX 7 %. The next levers are the CPR residual
   SpMV on the pressure column only, a custom 5x5 SpMV, a cheaper orthogonalisation (each 10-15 %), and then the
   iteration count itself (a second AMGX V-cycle cuts iterations 10-28 % but costs ~1 ms per iteration: neutral at
   800^2 with the tile ordering; the growth sits in the transport stage, section 3).
5. Memory, not speed, bounds the grid size: ~16 kB per cell for engine + solver (op_ders 4.2, 8x8 Jacobian 2.6, its
   block-permuted copy 2.8, GMRES basis 2.1, ...) plus the fields-table hash map (10.9 / 21.7 / 43.5 GB at 2^19 / 2^20 /
   2^21 slots, doubled while growing). 800^2 needs 25 GB (54 GB transient), 1600^2 ~57-78 GB (borderline on one A100),
   3200^2 166 GB before any table. 3200^2 on these A100s needs the memory items of section 4; a 32 GB RTX 5090 is not a
   scaling path (section 5).

## 1. Where the time goes

Whole-run timers of the study runs (one A100 per run, two runs sharing the node):

| | 200^2 | 400^2 | 800^2 |
|---|---|---|---|
| wall | 19.4 min | 73.4 min | 5.5 h |
| Newton iterations / linear iterations | 7259 / 152k | 7566 / 302k | 8973 / 596k |
| linear iterations per Newton | 22 | 42 | 72 |
| linear solver (solve + setup) | 84 % | 89 % | 89 % |
| solve time per linear iteration | 5.3 ms | 11.7 ms | 27.7 ms |
| setup per Newton (AMGX + ILU(0) + block permutation + Schur condense) | 22 ms | 50 ms | 137 ms |
| assembly per Newton (operators + Jacobian, incl. host hypercube generation) | 20 ms | 44 ms | 96 ms |

nsys kernel traces (90 s mid-run window at 400^2; 60 s early-injection window at 800^2), share of GPU kernel time:

| | 400^2 | 800^2 |
|---|---|---|
| ILU(0) triangular solves `bsrsv2_solve_{lower,upper}...byLevel_fast` (one kernel each) | 74 % (4.7 + 4.4 ms per apply) | 68 % (10.9 + 9.7 ms) |
| SpMV `bsrmv_small_core` (2 per iteration: GMRES product, CPR residual update) | 10.5 % (0.51 ms each) | 12 % (1.62 ms each) |
| ILU(0) factorization `bsrilu02` (once per Newton, level-scheduled too) | 4.0 % (18.5 ms) | 3.4 % (44 ms) |
| AMGX V-cycle on pressure (~75 kernels of 2-30 us) | 3.5 % (0.75 ms) | 3.9 % (0.8 ms) |
| cuBLAS (CGS2 gemv pairs, nrm2) | 3 % | 5.6 % |
| block_row_perm value copy + Schur condense (per Newton) | 2.8 % (7 + 6 ms) | 4.3 % (33 + 20 ms) |
| assembly, operator program, interpolation kernels | 1.6 % | 1.3 % |

GPU busy: 90 % of the 400^2 window (steady state); 48 % of the 800^2 window, where the other half is host-only time
with no CUDA call in flight = Reaktoro flashes of new supporting points while the fronts form (over the whole 800^2 run
the fields table including flashes is 4 %). Host<->device traffic is negligible (full RHS twice per Newton, op_vals
once per timestep: < 1 %). Hardware counters (ncu) are unavailable on this node (`RmProfilingAdminOnly=1`); bandwidth
figures below are kernel durations divided by known data volumes.

One GMRES iteration at 400^2 (11.5 ms wall, 81 kernels): bsrsv2 L 4.70 -> U 4.43 -> sum-up -> bsrmv 0.49 (GMRES
product) -> CGS2 (two gemv pairs, 0.45) -> nrm2 / scal / copy -> CPR reduce -> AMGX V-cycle 0.75 -> prolongate ->
bsrmv 0.54 (residual after the pressure correction) -> next ILU apply. Host syncs: 3 in GMRES (nrm2 result, two
`cublasGetVector` of the CGS2 coefficients) + 3 inside AMGX; ~0.4 ms per iteration at 800^2.

### 1.1 The level chain

cuSPARSE `bsrsv2` (policy USE_LEVEL) runs each triangular solve as one kernel that walks the dependency levels of the
factor. In the natural numbering (i fastest) of a 2D 5-point stencil, cell (i, j) sits at level i + j: nx + ny - 1
levels per solve (399 / 799 / 1599 at 200^2 / 400^2 / 800^2, + 2 for the well rows), each with only nx rows. Every level
costs ~6.5 us of grid-wide waiting whatever its size, so the ILU apply costs 2 (2 nx - 1) x 6.5 us: 5.2 / 10.4 / 20.8 ms
(measured 5.0 / 9.1 / 20.6 ms). The factorization is level-scheduled the same way: 18.5 -> 44 ms per Newton in the
runs; standalone 0.28 s at 800^2, 3.0 s at 1600^2, 15 s at 3200^2 per Newton iteration.

Cost model (code map, fitted to the three sizes): t_LI ~ 2 (2 nx - 1) x 6.4 us [level chain] + 6.3 ms x (nx / 800)^2
[O(N) work: SpMVs, CGS2, AMGX, glue]: 5.6 / 11.8 / 26.8 ms predicted vs 5.3 / 11.7 / 27.7 ms measured. Natural
ordering at 1600^2: 41 + 25 = 66 ms per linear iteration; at 3200^2: 82 + 101 = 183 ms.

### 1.2 Bandwidth

Per iteration at 800^2 the kernels move ~5.2 GB in 26.9 ms (~190 GB/s, 10 % of the 1.94 TB/s peak); the ILU apply alone
~0.9 GB in 20.6 ms (44 GB/s, 2 %); the SpMV runs at ~470 GB/s (24 %); the CGS2 gemv near peak. The standalone
benchmark reproduces it (`bsrsv2`, natural order: 9-28 GB/s at 200^2-800^2). After the ordering fix the iteration is
bandwidth-bound and bandwidth efficiency becomes the second lever: SpMV (24 % of peak with cuSPARSE's generic 5x5
`bsrmv`), the CGS2 basis traffic (grows with the Krylov dimension), the ILU apply at ~1.4 kB per cell (~200-280 GB/s in
cuSPARSE with 2-colour orderings). At 3200^2 the O(N) terms (101 ms) exceed the level term (82 ms) even in natural
ordering, so the SpMV and orthogonalisation work matters there too.

## 2. Cell ordering (the main lever)

Standalone cuSPARSE benchmark, 5x5 blocks, synthetic values, L+U solve per apply [ms] and setup (analysis + bsrilu02):

| nx | natural | red-black | tile 8 | tile 16 | tile 32 | tile 64 | setup natural | setup tile 16 | bsrmv |
|---|---|---|---|---|---|---|---|---|---|
| 200 | 5.0 | 0.19 | | | | | 26 | 4 | 0.09 |
| 400 | 11.8 | 0.79 | 0.65 | 0.79 | 1.68 | 2.44 | 71 | 6.6 | 0.35 |
| 800 | 26.0 | 3.06 | 3.61 | 3.15 | 2.57 | 3.15 | 284 | 29 | 1.47 |
| 1600 | 55.6 | 12.1 | 13.4 | 13.0 | 13.6 | 9.9 | 2968 | 58 | 5.9 |
| 3200 | 90.9 | 48.6 | 60.3 | 53.7 | 56.6 | 63.7 | 15010 | 242 | 17.2 |

Any 2-colour ordering makes the apply bandwidth-bound; the difference is preconditioner quality, measured end to end
(`run2d.py --ordering ...`; identical physics: same timesteps and Newton counts in every row; two runs sharing the node
as in the study):

| run | wall | linear iterations | per Newton | ms per iteration | solve s | setup s |
|---|---|---|---|---|---|---|
| 200^2 natural (baseline) | 1162 s | 152k | 21.0 | 5.33 | 812 | 160 |
| 200^2 red-black cells | 1300 s (+12 %) | 607k (4.0x) | 83 | 1.62 | 985 | 122 |
| 200^2 tile 8 | 638 s (1.82x faster) | 182k (+20 %) | 25.1 | 1.78 | 325 | 121 |
| 200^2 tile 16 | 660 s (1.76x) | 169k (+11 %) | 23.3 | 2.03 | 344 | 124 |
| 200^2 tile 32 | 713 s (1.63x) | 160k (+5 %) | 22.0 | 2.48 | 395 | 128 |
| 400^2 natural (baseline) | 4406 s | 302k | 39.9 | 11.74 | 3543 | 378 |
| 400^2 tile 8 | 2282 s (1.93x) | 407k (+35 %) | 53.8 | 3.67 | 1496 | 280 |
| 400^2 tile 16 | 2118 s (2.08x) | 346k (+15 %) | 45.8 | 3.83 | 1326 | 284 |
| 800^2 natural, to 0.2 d (baseline) | 8635 s | 239k | 54.6 | | | |
| 800^2 tile 8, to 0.2 d | 5160 s (1.67x) | 340k (+42 %) | 77.7 | 10.65 | 3616 | 477 |
| 800^2 tile 16, to 0.2 d | 4583 s (1.88x) | 287k (+20 %) | 65.9 | 10.52 | 3023 | 475 |

With red-black cells the ILU(0) loses the downstream (flow-aligned) elimination of the upwind transport part and the
iteration count keeps growing during the run (3.7x after breakthrough). Tiles keep it inside each tile and only every
other tile boundary is "against the flow": the level count per triangular solve is 3T - 1 + the well rows (23 for
T = 8, 47 for T = 16) instead of 2 nx - 1 -- the colour-0 tiles take waves 1..2T - 1 and each colour-1 cell starts
once its colour-0 neighbours are done (after T waves), so the two colours overlap in the level schedule. The iteration penalty grows with the grid for small tiles (tile 8: +20 % at 200^2, +35 %
at 400^2), so the tile size should grow with the grid (T ~ 16-32 at 800^2 and beyond; the apply cost is flat in T up to
64 at 1600^2+).

Post-fix profile (tile 8, 800^2, 60 s window at 1500 s): GPU busy 86 %; per GMRES iteration ~11.9 ms of kernels (was
~28): bsrsv2 L 2.78 + U 1.24 ms (35 %), bsrmv 2 x 1.63 ms (32 %), CGS2 1.7 ms (14 %), AMGX 0.8 ms (7 %), other cuBLAS
1.0 ms; per Newton: block_row_perm copy 32 ms, Schur condense 18 ms, bsrilu02 16 ms (was 44), AMGX setup ~15 ms,
assembly 11 ms.

Production implementation (code map, candidate A): permute the Schur-reduced system inside `linsolv_schur_elim`
(permute `reduced` rows_ptr / cols_ind once at init, map the block index in `se_condense_kernel` and the row index in
`se_reduce_rhs` / `se_backsub`), or a standalone cell-permutation wrapper modelled on `linsolv_block_row_perm` (one
extra csr copy, +1 kB per cell). Colouring: 2 colours of square tiles for 5-point stencils; a greedy tile colouring for
9-point / 3D 7-point / unstructured grids (4 colours suffice in practice); T ~ 16-32. The model-level `global_to_local`
route works today for structured grids but reorders outputs and the assembly's neighbour locality (+~6 kB per cell
of scattered reads per Newton, ~3 ms at 800^2).

## 3. Linear iteration count (pressure stage and tolerance)

Built-in AMGX config: classical AMG, D2 interpolation, AHAT strength 0.75, block-Jacobi 1+1 smoothing, one V-cycle per
apply, dense LU below 256 rows. A config file `amgx_config_bs1.json` in the run directory replaces it (no code change).
Linear iterations per Newton (identical Newton counts):

| config | 25^2 | 200^2 (full run, wall) | 800^2 to 0.2 d, tile 16 ordering |
|---|---|---|---|
| default | 7.4 | 21.0 (1162 s) | 65.9 (4583 s) |
| two V-cycles | 5.4 (-28 %) | 18.1 (-14 %; 1132 s, -2.6 %: +9 % per iteration) | 59.5 (-10 %; 4594 s, +0.2 %: +9 % per iteration, +2 % Newton) |
| MULTICOLOR_DILU 2+2 | 6.1 | 18.1 (-14 %; 1401 s, +21 %: +46 % per iteration) | - |
| two V-cycles + DILU + strength 0.25 | - | GPU linear solve fails after 0.1 d (10 failed solves, run aborted) | - |
| MULTICOLOR_DILU 1+1 / strength 0.25 + DILU / JACOBI_L1 2+2 / aggregation + DILU | 6.7 / 5.7 / 7.3 / 8.3 | - | - |

One V-cycle costs ~0.75 ms per iteration at 400^2-800^2 (latency-bound: ~75 tiny kernels): +9 % per iteration today
and ~+9 % once the ILU apply is cheap (11.5 vs 10.5 ms at 800^2); measured with the tile-16 ordering at 800^2 it is
neutral (-10 % iterations, +0.2 % wall), i.e. the AMGX configuration is not the lever for the iteration growth. The iteration growth per refinement (22 / 42 / 72) is not removed by any
AMGX setting tried; it is consistent with the transport part (ILU(0) stage) weakening as the Courant number per step
grows with resolution, which points at a stronger second stage (ILU with more fill inside tiles, line relaxation along
the flow) rather than at the pressure stage -- the next investigation after the ordering.

Other knobs: linear tolerance 1e-4 instead of 1e-6 (200^2: 939 s = -19 %, iterations -43 %, Newton +2.6 %; the final
state changes by up to 2e-4 in the mineral fractions); `DARTS_ILU0_JACOBI` (Jacobi-iterated triangular solves):
Newton fails in most steps (unusable here); `DARTS_CPR_STAGE2=mcsgs` (multicolour block SGS instead of ILU(0)): 4.0x
the iterations, 1432 s (+23 %) at 200^2; `DARTS_CPR_STAGE2=amgx` (AMGX on the full 5x5 system): fails at once.

## 4. Candidate code changes, ranked

Effects are relative to the per-iteration model of section 1.1 (800^2 unless stated); file references are in the code
map `code_map_synth.md` (section 5). Effort: S < 1 day, M a few days, L a week or more.

| # | Change | Effect | Risk | Effort |
|---|---|---|---|---|
| A | Tile-coloured cell ordering of the Schur-reduced system inside `linsolv_schur_elim` (permute `reduced` rows_ptr / cols_ind at init, block index map in `se_condense_kernel`, row map in `se_reduce_rhs` / `se_backsub`), or a cell-permutation wrapper modelled on `linsolv_block_row_perm` | ILU apply 20.6 -> ~3 ms, factorization 44 -> ~25 ms per Newton; per linear iteration 27 -> ~10 ms at 800^2 (measured 2.6-3.2x per iteration; wall 1.8-2.1x at 200^2-400^2, 1.9x at 800^2 to 0.2 d); keeps scaling to 1600^2 / 3200^2 (bench: 13 / 54 ms per apply vs 56 / 91, setup 58 / 242 ms vs 3 / 15 s) | ILU quality: +5-42 % iterations depending on tile size and grid (section 2); the tile size must grow with the grid | M (available today at model level) |
| B | Pressure-column SpMV for the CPR residual update: after `cpr_solve_prolongate` only the pressure entries of X are non-zero, so `full_B = B - A X` needs column 0 of every 5x5 block; pack those 5 doubles per block during `cpr_setup_kernel_no_first_diag` and run a fused kernel (also drops the D2D copy) | 1.62 ms -> ~0.3 ms per iteration: -5 % today, -15 % after A | none (exact) | S |
| C | Custom 5x5 BSR SpMV (one warp per block row, vectorised 200-B block loads) instead of cuSPARSE's generic `bsrmv` (24 % of peak) | 1.62 -> ~0.7 ms per SpMV: -3 % today, -10 % after A; at 3200^2 the SpMV is 17-27 ms per call | low | M |
| D | GMRES orthogonalisation: single CGS pass with selective re-orthogonalisation, coefficients kept on the device (no `cublasGetVector`), device-pointer `nrm2`, one scaled copy instead of `scal` + `copy`, skip the first-cycle `B - A 0` SpMV | CGS2 1.7 -> ~0.9 ms per iteration (-3 % today, -10 % after A); basis traffic grows with the Krylov dimension (m = 50: ~28 ms per iteration at 3200^2) | numerical; keep CGS2 as fallback | S-M |
| E | AMGX: two V-cycles (config only); `strength_threshold` / smoother variants need validation (the 2-cycle + DILU + 0.25 combination made the GPU solve fail at 200^2) | -14 % iterations at 200^2 for +9 % per iteration (natural ordering); -10 % iterations for +9 % per iteration at 800^2 with tile 16: neutral | config fragility (measured failure) | S |
| F | Fold `block_row_perm` into the Schur row maps and drop the permuted 8x8 copy | -33 ms per Newton (-1.5 % today, ~-5 % after A); -2.8 kB per cell (-28 GB at 3200^2); removes the int32 overflow of the permuted copy beyond ~6.7 M cells | low | M |
| G | Coalesced `se_condense_kernel` (warp per block), fuse the ILU value copy and max|a| scan, drop the `cudaDeviceSynchronize` and flag copies when there are no chains | 23 -> ~6 ms per Newton; -4 syncs per setup | low | S-M |
| H | Device-side Newton update (composition correction, chop, X -= dX as kernels) and a partial RHS mirror for the inlet flux | -3 copies of 41 MB and -3 serial host passes per Newton: -30-45 ms (-2 % today, -5 % after A) | low | M |
| I | Fused operator program + Jacobian assembly (no `op_ders_arr_d`, F / dF scratch) | time < 1 %; memory -4.2 kB per cell (-43 GB at 3200^2) | bitwise parity with the traced program to prove | L |
| J | fp32 ILU factors (the single-precision path exists but is not reachable from the chain builder) | ~0 today (latency-bound); -0.3 ms per iteration after A; -0.5 kB per cell | 1e4 permeability contrast in fp32 factors may raise iterations; no pivot boost on that path | S |
| K | Interpolator: `<5,69>` instantiation (-15 % table memory), merge the 2-state well call into the reservoir call, LRU instead of clear-all, device-side hypercube assembly from vertex data (hypercube copies duplicate every vertex up to 32x) | host hypercube generation 81 ms per Newton (3.6 %); the map is the memory ceiling (43.5 GB at 2^21 slots, 54.5 GB transient measured) | medium | S-L |
| L | AMGX values-only refresh with periodic rebuild | 32 -> ~6 ms per Newton setup | stale hierarchies caused wasted Newtons before (measured +12 % wall) | M |
| M | Multi-GPU: nothing exists in the chain (single cuBLAS / cuSPARSE handles, AMGX on one device) | needed for 3200^2 unless the memory items land | - | XL |

Sequence: A first (everything else is secondary while the level chain exists), then B + D (cheap, each 10-15 % after
A), G + F (setup and memory), then the memory items (F, I, J, K) for 1600^2 / 3200^2; E per size.

What does NOT work on this problem (measured): red-black cells (4x iterations), Jacobi-iterated triangular solves
(`DARTS_ILU0_JACOBI`: Newton fails), AMGX as the second stage (`DARTS_CPR_STAGE2=amgx`: fails at once), MULTICOLOR_DILU
2+2 smoothing (+46 % per iteration), the 2-cycle + DILU + strength-0.25 combination (solver failures).

## 5. Memory and the road to 1600^2 / 3200^2; RTX 5090

Device memory per cell (code map, verified formulas, 2D 5-point stencil): engine 8.2 kB (op_ders 4.16, Jacobian 2.56,
op_vals x2 1.04, state vectors 0.26, mesh 0.16) + solver 8.1 kB (permuted 8x8 copy 2.78, GMRES basis m = 50 2.12,
reduced 5x5 1.11, ILU copy ~1.09, AMGX ~0.45, CPR / Schur 0.5) = ~16 kB per cell, plus the fields-table hash map:
20.7 kB per slot, power-of-two slot counts, old and new map coexist while it grows (2^19 = 10.9 GB, 2^20 = 21.7 GB,
2^21 = 43.5 GB). Measured (nvidia-smi, 1/min): 800^2 plateau 25 GB with transients of 33.7 and 54.5 GB; 400^2 with a
1.2 M cap 46.8 GB; the default cap (20 per cell) is impossible on a GPU from 400^2 on.

| size | cells | engine + solver | with the map | one A100 (80 GB) | RTX 5090 (32 GB) |
|---|---|---|---|---|---|
| 800^2 | 0.64 M | 10.4 GB | 25 GB plateau, 54 GB transient | fits | plateau only: needs a pre-sized or in-place-rehashed map |
| 1600^2 | 2.56 M | 41.5 GB | ~57 GB; ~78 GB during a map doubling | borderline (map <= 2^20, no spikes) | no |
| 3200^2 | 10.24 M | 166 GB | - | no (2.1x over before any table) | no |

Also an int32 overflow: `csr_matrix<8>` sizes `n_non_zeros * 64` in `int`, so the block_row_perm copy overflows beyond
~6.7 M cells (~2590^2); the reduced 5x5 system survives to ~17 M cells. 3200^2 on one A100 needs at least: no permuted
copy (F, -28 GB), fused or fp32 op_ders (I, -43 / -21 GB), fp32 basis (-11 GB) and ILU (-5 GB), a vertex-based device
table (K, up to ~10x less than hypercube copies); realistically the reduced 5x5 system assembled without the full 8x8
Jacobian (-37 GB) or a two-GPU domain decomposition. Host memory is not a constraint (59 GB at 800^2 on a 1 TB node).

Throughput after A: 800^2 takes ~3 h instead of 5.5 (measured 1.9x to 0.2 d; ~2-2.5 h with the O(N) items B-D); 1600^2 (per iteration ~35-40 ms, ~2x the Newton steps, ~130 iterations per Newton if the doubling
continues) ~15-20 h on one A100; 3200^2 ~120-180 ms per iteration and ~250 per Newton, i.e. several days -- the
iteration growth per refinement (22 / 42 / 72) is then the dominant scaling term and a stronger second stage (ILU with
more fill inside tiles, or line relaxation along the flow) or a better pressure stage is the next research item.

RTX 5090 vs A100: today the solver is latency-chain-bound, so the 5090's higher clocks (and faster launches) explain its
SPE10 advantage (estimated 1.5-1.8x on the ILU term). After A the iteration is bandwidth-bound (5090 ~1.8 TB/s GDDR7 vs
A100 1.94 TB/s: parity) and FP64 throughput starts to matter (consumer Blackwell runs FP64 at 1/64 rate: ~1.6 vs 9.7
TFLOPS; the 5x5 block kernels need ~0.1-0.2 FLOP per byte, so this stays below the bandwidth limit but with little
margin). Its 32 GB fit 800^2 only at the 25 GB plateau (section 5 table) and nothing larger. Conclusion: not a scaling
path; the two A100s are, provided the memory items land and the second A100 is used for a second case (or, later, a
domain decomposition).


## 6. Recommendation

1. Implement the tile-coloured cell ordering in the solver (candidate A) with T ~ 16-32 chosen by grid size; it is the
   only change that removes the O(nx) level chain and it keeps the preconditioner: measured 1.8-2.1x end to end at
   200^2-400^2 and 1.9x at 800^2 (to 0.2 d), 2.6-3.2x per linear iteration, with the per-Newton factorization
   becoming O(N). Until it exists in the solver, the model-level `global_to_local` ordering gives the same effect for
   structured 2D grids (outputs must be mapped back; `run2d.py --ordering tile16` shows how).
2. Then the O(N) terms of the iteration, in this order: pressure-column SpMV for the CPR residual (B, exact, S), custom
   5x5 SpMV (C), orthogonalisation (D), Schur / permutation setup (F, G), device-side Newton update (H). Together these
   address ~60 % of the post-fix iteration (two SpMVs 32 %, CGS2 14 %, setup) and are each 10-15 %.
3. Treat the iteration-count growth per refinement as the next research item: it is not an AMGX-config problem (two
   V-cycles help 14-28 % at a cost; DILU and aggregation variants do not); the transport stage (ILU(0)) weakens with the
   Courant number per step, so a stronger second stage inside the tiles (ILU(k) / line relaxation along the flow) or a
   smaller nx-dependent timestep growth should be tried before anything else.
4. Memory before 1600^2 / 3200^2: drop the permuted 8x8 copy (F), fused or fp32 op_ders (I / J), a vertex-based device
   table (K), and the int32 overflow in `csr_matrix<8>`; 3200^2 on one A100 is out of reach without them, and
   multi-GPU would be a new project (nothing exists in the chain).
5. The RTX 5090 is not a scaling path (32 GB; parity in bandwidth once the chain is gone, weaker FP64); keep the A100s and
   use the second one for a second case.

---

Part 2 (2026-10-12): hardware-counter profiles with and without the tile ordering, the well row, the CPR-FSAI alternative
and mixed precision. The production options measured here (`cell_perm`, `ilu0_decouple_rows`, `cpr_global_stage` with the FSAI
stage, `spmv_kernel`) live on the branch `avnovikov/gpu_solver_options_dev`.

## 7. Hardware-counter profiling (Nsight Compute / Systems, 2026-10-12)

`RmProfilingAdminOnly` was cleared on oahu, so the kernels were profiled with ncu (CUDA 13.3, Nsight Compute 2026.2.1) on
GPU 0 only, one run at a time: a detailed capture (`--set full`, ~300 filtered kernels from the first Newton steps of injection
step 30) and a one-pass capture of every kernel of injection timestep 150 (t = 0.0134 d, 4 Newton steps) for the natural
ordering and for the tile-16 red-black ordering; nsys with sampled GPU metrics (`--gpu-metrics-set ga100`, 20 kHz) over the same
timestep; and the standalone cuSPARSE benchmark. Profiling windows are opened with `cudaProfilerStart/Stop` from the study
driver (`run2d.py --prof-ts`). Reports and scripts: `prof/ncu/` (`ncu_light.py`, `ncu_detail.py`, `nsys_gpumetrics.py`,
`cmp_light.py`, `traffic_model.py`), notes `prof/NCU_FINDINGS.md`.

### 7.1 With and without the tile ordering, same timestep (800^2)

One-pass capture of timestep 150 (identical physics: TS 1 / NI 4; LI 207 natural vs 241 tile-16, +16 %):

| family (per linear iteration) | natural ms | tile-16 ms | ratio |
|---|---|---|---|
| ILU L solve (bsrsv2) | 11.31 | 2.81 | 4.0 |
| ILU U solve (bsrsv2) | 10.04 | 1.23 | 8.2 |
| SpMV (2 x bsrmv) | 3.27 | 3.28 | 1.0 |
| AMGX V-cycle (~80 launches) | 1.90 | 1.83 | 1.0 |
| GMRES orthogonalisation (cuBLAS) | 0.71 | 0.68 | 1.0 |
| Schur elimination + row perm (setup) | 1.09 | 0.91 | 1.2 |
| ILU(0) factorisation (setup) | 0.85 | 0.26 | 3.2 |
| AMGX setup | 0.53 | 0.43 | 1.2 |
| assembly + interpolation + program | 0.63 | 0.54 | 1.2 |
| **kernel time per linear iteration** | **30.6** | **12.2** | **2.5** |
| kernel time per timestep | 6.34 s | 2.95 s | 2.15 |
| average DRAM throughput over kernel time | 222 GB/s (11.5 %) | 531 GB/s (27.4 %) | |

Only the two level-scheduled triangular solves and the factorisation change (44 -> 16 ms per Newton); every other family is
identical. The ncu numbers over-weight the ~80 tiny AMGX launches per iteration (gpu__time_duration carries ~10 us of
per-kernel overhead; nsys attributes ~0.8 ms per V-cycle).

The nsys timeline of the same timestep (no profiler overhead, GPU metrics sampled at 20 kHz):

| | natural | tile-16 |
|---|---|---|
| timestep wall (window) | 6.77 s | 3.39 s |
| GPU busy | 94 % | 87 % |
| DRAM throughput over the window | 225 GB/s (11.6 % of peak) | 478 GB/s (24.7 %) |
| ILU triangular solves | 70.0 % of kernel time, 3.6 % of DRAM peak while running | 33.8 %, 15 % |
| SpMV (bsrmv + AMGX csrmv) | 12.6 % | 31.4 % |
| cuBLAS (orthogonalisation) | 6.0 %, 68 % of DRAM peak | 14.2 %, 67 % |
| AMGX V-cycles (11.5k launches) | 3.2 % | 6.9 % |
| no kernel running | 6.4 % | 12.6 % |

After the ordering the iteration is a flat mix of SpMV, ILU and orthogonalisation at 15-67 % of the memory bandwidth, with
12.6 % of the time spent with no kernel running (host round trips of the CGS2 coefficients and the Python time loop) -- the
regime where fp32 storage (section 9) and the well-row fix pay.

### 7.2 The well row

In the tile-16 capture the L solve still costs 2.7 ms against 1.2 ms for the U solve with identical instruction and byte counts
(373 / 387 M instructions, 512 / 516 MB). The detailed report shows why: the average SM is busy 44 % of the L kernel while the
busiest SM is busy 99 % -- a single-SM tail of ~1.5 ms. The producer well is one block row with 800 off-diagonal blocks,
numbered last, so it is the last level of the L solve, processed serially by one warp; the same row is a serial 800-block dot
product in `bsrmv` (1.5-1.7 ms instead of 1.1 ms). The standalone benchmark reproduces it exactly (one extra row coupled to
the nx cells of the last column):

| nx | ordering | L | L + well | U | U + well | bsrmv | bsrmv + well |
|---|---|---|---|---|---|---|---|
| 400 | tile-16 | 0.40 | 1.09 | 0.40 | 0.40 | 0.27 | 0.49 |
| 800 | tile-16 | 1.23 | 2.76 | 1.21 | 1.22 | 1.08 | 1.51 |
| 1600 | tile-16 | 5.29 | 8.46 | 5.19 | 5.19 | 4.30 | 5.16 |

At 800^2 the well row is 1.5 + 2 x 0.43 = 2.4 ms of the 10.5 ms iteration (23 %), linear in nx. Removing the well row and
column from the STRUCTURE the ILU(0) factorises (`DARTS_ILU0_DECOUPLE_ROWS=K`, prototype patch: rows with more than K blocks
keep only their diagonal block in the factor; block-Jacobi on the well inside stage 2) was tested in situ at 200^2 with the
tile ordering: identical timesteps and Newton counts, +1.3 % linear iterations, and the ILU setup 2x cheaper. The SpMV tail
needs a long-row-aware SpMV (lever C) or the pressure-column residual update (lever B). Measured end to end at 200^2 on an idle GPU (identical timesteps and Newton
counts, 1692 / 6789): tile-16 664 s -> tile-16 + decoupled well row 604 s (-9 %; linear solve 2.03 -> 1.75 ms per
iteration, ILU setup 17.6 -> 15.8 ms per Newton), i.e. 1.93x the natural-order run (1166 s). At 400^2 the iteration cost drops 3.83 -> 3.18 ms (-17 %) but the run took
one hard step after breakthrough (t = 0.128 d) in 12 instead of 8 Newton iterations, which triggered a timestep cut and 10 %
more timesteps (1903 vs 1736), so the wall gain was 4 % (2038 vs 2118 s). That step needs ~340 linear iterations per Newton
step in both runs (several GMRES restart cycles): the chain is at its limit there and the pressure stage is the suspect
(section 8.6). At 800^2 (to 0.2 d) the production form of the two options (`cell_perm` tile 16 + `ilu0_decouple_rows` 8,
cuSPARSE SpMV) takes 4003 s against 4583 s for the mesh-level tile ordering and 8635 s for the natural order (2.16x): 8.94 vs
10.52 ms per iteration and a cheaper setup (67 vs 109 ms per Newton step, the cell permutation replacing the mesh permutation),
with identical timesteps and 3 % more linear iterations. At 400^2 the production form takes 1914 s (2118 s mesh-level tile ordering, 4406 s natural: 2.30x) with
the same changed timestep path as the prototype (3.10 vs 3.83 ms per iteration, setup 26.5 vs 37.6 ms per Newton step). At
200^2 the production options plus the custom SpMV take 539 s against 1166 s (2.16x) with identical timestep and Newton
counts.

### 7.3 Where the kernels stand against the hardware (detailed capture, tile-16, 800^2)

| kernel | ms | DRAM % peak | L1/L2/SM % | occupancy | diagnosis |
|---|---|---|---|---|---|
| bsrsv2 U solve | 1.19 | 22 | 47 / 44 / 54 | 95 % | 1.3 eligible warps per scheduler, 2.9-way shared bank conflicts, 20 of 32 B used per sector: latency-bound, not traffic-bound |
| bsrsv2 L solve | 2.70 | 10 | -- | 94 % | same + the well tail |
| bsrmv (5x5) | 1.70 | 22 | 67 / 22 / 26 | 91 % | 2.9 of 32 B per loaded sector (strided block reads), barrier stalls (8x8-thread blocks): cuSPARSE reaches 640 GB/s max in the benchmark |
| cuBLAS gemv (CGS2) | 0.07-0.93 | 68-85 | | | bandwidth-bound: nothing to gain |
| brp_values (setup) | 33.0 | 27 | | 95 % | one thread per block row streaming 64-double blocks: 28 sectors per request, CPI 13000 |
| se_condense (setup) | 18.0 | 23 | | 60 % | same pattern, 16 sectors per request |
| bsrilu02 (setup) | 16.0 | 5 | | 47 % | level-scheduled, average SM busy 43 % (tail) |
| assemble_jacobian | 11.1 | 19 | | 41 % | 70 registers, long_scoreboard stalls |
| interpolation | 2.1 x 4 | 61 | | | bandwidth-bound |

In the natural ordering the same two solves take 10.96 / 9.72 ms at 2.3-2.6 % of the DRAM bandwidth with perfectly coalesced
accesses (1.06 sectors per request) and CPI 64-67 dominated by long-scoreboard and branch-resolving stalls: the level chain,
nothing else. The orthogonalisation and the interpolation already run at 60-85 % of the memory bandwidth; the SpMV and the triangular solves
are latency/occupancy-bound at 22 % (a custom 5x5 SpMV with coalesced block loads and long-row splitting is the lever: 1.1 ->
~0.5 ms per call); the four setup kernels are one-thread-per-row and uncoalesced (54 of ~80 ms per Newton at 800^2; a
warp-per-row rewrite is the lever).

## 8. CPR-FSAI (Mavliutov, Franceschini, Janna, Comput. Geosci. 30:80, 2026) as the second stage

The paper replaces the ILU(0) global stage of CPR by a static FSAI (factorised sparse approximate inverse, M^-1 = F_U F_L with
the pattern of A, pre/post-filtered at 0.8 of the diagonal, scaled by diag(F_L A F_U)) after a three-step cell-local
decoupling (quasi-IMPES scaling, DRS filtering, CPD block-diagonal scaling). FSAI's apply is two SpMVs and its setup is one
small dense solve per row -- ideal for a GPU -- and the paper reports parity with ILU(0) in serial (Norne 6 vs 5 iterations,
SPE11C equal, Sleipner 2.1 vs 1.5 with 8 % slower solves) and 2-4x in strong scaling, where block-Jacobi ILU(0) degrades.

Analysis (block form, `fsai/fsai-maths/SPEC.md`, NumPy reference `fsai_ref.py`):

1. For block matrices a block FSAI is EXACTLY invariant to the paper's CPD left block-diagonal scaling (F_L' = B^-1 F_L B,
   D' = B^-1 D, same M^-1): the decoupling step is moot for a block implementation. D = blockdiag(F_L A F_U) collapses to the
   local Schur complement D_i = A_ii - A[i,S] A[S,S]^-1 A[S,i]: no pattern product is needed.
2. On an upwind transport chain the error after one FSAI(p) application contracts like rho^(p+1) (rho ~ CFL / (1 + CFL)),
   whereas ILU(0) in flow order is exact. The iteration ratio FSAI / ILU(0) therefore grows with the CFL number and the grid.
3. Offline screening on five REAL reduced 5x5 systems dumped from a 200^2 run (early injection to after breakthrough; dump
   facility `DARTS_CPR_DUMP_FULL`, loader `load_dump.py`; harness `fsai/screen/screen.py` with the CPR transcribed from
   `linsolv_cpr_gpu.cu` and the GMRES stopping rule of `linsolv_gmres_gpu.cpp`, verified against the dumped stage-2 output to
   1e-12 and adversarially re-run):

| stage 2 | factor nnz / nnz(A) | iterations, exact stage 1 (mean of 5) | iterations, one AMG V-cycle proxy stage 1 |
|---|---|---|---|
| block ILU(0), natural order | 1.0 | 12.6 | 25.0 |
| block ILU(0), tile-16 red-black order | 1.0 | 14.0 (+10 %) | 27.2 (+9 %) |
| block FSAI p = 1 | 1.2 | 50.4 | 65.2 |
| block FSAI p = 2 | 2.8 | 32.6 | 48.2 |
| block FSAI p = 3 | 5.2 | 26.8 | 40.8 |
| multicolour block SGS | 1.0 | 52.6 | 72.2 |
| block Jacobi | 0.2 | 96.8 | 116.6 |

   Solving the well row's local system or ordering the wells first recovers at most 2-4 iterations. With the measured apply
   costs (tile-16 ILU(0) L + U 2.4 ms + well tail; one bsrmv 1.1 ms at 800^2) FSAI p = 1 (apply ~1.3 ms, 2.3-3.3x the
   iterations) and p = 2 (apply ~3 ms, 1.7-2.2x) both lose to the tile-ordered ILU(0); p = 2 would beat the NATURAL-order
   ILU(0) by ~1.5x, which the ordering already beats by 2.6x per iteration at +16 % iterations.
4. Verdict: FSAI is GPU-friendly but not the right global stage for these transport-dominated OBL systems; keep block ILU(0)
   in the tile red-black ordering (and decouple the well row). FSAI's remaining advantages -- an embarrassingly parallel setup
   instead of the level-scheduled `bsrilu02` (16-44 ms per Newton) and ordering independence -- do not change this at 200^2-
   800^2; a GPU implementation (`linsolv_fsai_gpu`, prototype in `fsai/impl/`) is kept for completeness and for problems where
   ILU(0) is not flow-aligned.
5. In-situ confirmation (GPU implementation `linsolv_fsai_gpu`, 200^2, idle GPU, same physics: TS 1692, NI 6789 / 6829 /
   6815):

| stage 2 | wall [s] | linear iterations | ms per iteration (solve) | vs tile-16 ILU(0) |
|---|---|---|---|---|
| ILU(0) natural | 1166 | 149k | 5.32 | 1.76x slower |
| ILU(0) tile-16 | 664 | 166k | 2.03 | 1 |
| ILU(0) tile-16 + well row decoupled | 604 | 168k | 1.75 | 1.10x faster |
| FSAI p = 1 | 975 | 573k | 1.16 | 1.47x slower |
| FSAI p = 2 | 780 | 378k | 1.21 | 1.17x slower |

   FSAI has the cheapest apply of all (an iteration is then dominated by the AMGX V-cycle and the orthogonalisation) but
   needs 2.3-3.5x the iterations, exactly as the offline screening predicted; it beats the natural-order ILU(0) by
   1.2-1.5x and loses to the tile ordering.
6. Side finding: the pressure stage is weaker than assumed. One AMGX V-cycle leaves 27-39 % of the pressure residual (once
   106 %) on this badly scaled, non-symmetric pressure matrix (diagonal 4e-11 .. 3e3, half the rows with zero row sum), and an
   exact stage 1 halves the iteration count. The pressure-matrix scaling / AMG setup is the next research lever for the
   iteration count (section 3), ahead of any stage-2 change.

## 9. Precision: fp32 storage with fp64 arithmetic (Haugen & Ospina, ECMOR 2026, `168.pdf`)

The paper stores the block matrix and its ILU factors in fp32 and promotes every block to fp64 for the arithmetic (CPU SIMD
implementation in OPM): 1.5x per linear iteration on SPE10 and Norne in the bandwidth-bound regime, no systematic change in
timestep / Newton / linear-iteration counts, and no gain once the solver is latency- or cache-bound. The GPU analogue was
prototyped behind environment hooks (scratch overlay `precision/ov`, `README_fp32.md`; literature memo `precision/LITERATURE.md`):

- `DARTS_SPMV=custom`: a thread-per-component block SpMV (fp64) for both SpMVs of an iteration (GMRES matvec and the CPR
  residual update), with a second kernel spreading block rows of more than 64 blocks (the well row) over a thread block;
  `DARTS_SPMV=custom_f32`: the same kernel reading a fp32 copy of the values (refreshed once per Newton step in the CPR
  setup) with fp64 accumulation. Standalone at 800^2 (5x5 blocks, one 801-block well row): cuSPARSE bsrmv 2.30 ms, custom
  0.73 ms, custom_f32 0.55 ms (N = 2: 0.30 / 0.23 / 0.19 ms; N = 8: 3.36 / 1.46 / 0.86 ms); differences to the fp64
  reference 1e-15 (custom) and 5e-8 (custom_f32).
- `DARTS_ILU0_SP=1`: the existing single-precision cuSPARSE block ILU(0) stage (fp32 factors, solves in fp32 with
  double <-> float vector conversion), extended with the single-precision pivot boost.
- Not prototyped (ranked lower by the profile): fp32 Krylov basis (CB-GMRES; the orthogonalisation is 0.7 ms per iteration at
  80 % of the bandwidth: ~0.3 ms), AMGX in fp32 (latency-bound V-cycle: < 0.1 ms), a fully fp32 inner GMRES with fp64
  iterative refinement (1.2-1.4x potential, highest risk at tolerance 1e-6 with 1e4 permeability contrasts).

SPE10 (1.12 M cells, 2 unknowns, linear tolerance 1e-2), the complete run of the model's `main.py`: 10 reports of 200 days,
2000 days in 27 timesteps; one A100 (GPU 1, GPU 0 busy with CI), min of 3 repeats run round-robin. The fp32 rows are the
prototypes behind the environment hooks; the `cell_perm` / `spmv_kernel` / `ilu0_decouple_rows` rows are the solver options
of the GPU-solver branch. Count ranges are over the repeats: the fp64 variants reproduce their counts in every repeat, the
fp32 ones do not.

| variant | TS / NI / LI | run [s] | GMRES solve [s] | ms per LI |
|---|---|---|---|---|
| current chain (natural, cuSPARSE, fp64) | 27 / 109 / 951 | 20.10 | 7.99 | 8.4 |
| custom SpMV fp64 (`spmv_kernel='custom'`) | 27 / 109 / 951 | 19.91 | 7.79 | 8.2 |
| custom SpMV fp32 storage | 27 / 109-110 / 939-956 | 19.74 | 7.54 | 8.0 |
| fp32 ILU(0) | 27 / 109-112 / 950-954 | 19.61 | 7.60 | 8.0 |
| fp32 SpMV + fp32 ILU(0) | 27 / 109-111 / 941-951 | 19.23 | 7.19 | 7.6 |
| tile-8 (3D) order (`cell_perm`, or the mesh: same counts) | 27 / 105 / 964 | 18.63 | 6.92 | 7.2 |
| `cell_perm` tile-8 + custom SpMV | 27 / 105 / 964 | 18.46 | 6.72 | 7.0 |
| `cell_perm` tile-8 + custom SpMV + `ilu0_decouple_rows = 8` | 27 / 114 / 1110 | 19.95 | 7.64 | 6.9 |
| tile-8 + fp32 SpMV + fp32 ILU(0) | 27 / 108-109 / 986-1019 | 18.28 | 6.37 | 6.4 |

Over the complete run the linear solve is 43 % of the run (GMRES 40 %), the linear-solver setup 27 % (AMGX 20 %) and the
assembly 16 %. The first 200 days take 54 % of the run (17 TS / 61 NI / 402 LI with the ramp-up timesteps); the 200-day
steps from day 400 on need about 4.5 Newton and 55 linear iterations each. An iteration is launch-latency-bound with 2x2 blocks
(AMGX V-cycle 1.7 ms of 8.4 ms), so the precision levers give -10 % of the solve and the tile order -13 %, both -20 % (-9 %
of the run) -- the small-block regime the paper's model predicts. Of the branch's options, tile order + custom SpMV is the
best deterministic configuration: -16 % of the solve, -8 % of the run. The well-row decoupling, which pays on the 2D
mineral model, costs 15 % more linear and 9 % more Newton iterations here (five 85-perforation wells are short against the
level count of the tile order), so it is a per-model setting.

2D carbonated_water, 3 minerals, 200^2, tile-16 ordering, full runs on an idle GPU (identical timesteps, 1692):

| variant | wall [s] | Newton / linear iterations | ms per linear iteration | ILU setup ms per Newton |
|---|---|---|---|---|
| current chain (cuSPARSE bsrmv, fp64 ILU) | 660 | 6789 / 166k | 2.03 | 17.2 |
| custom SpMV, fp64 | 610 | 6789 / 166k | 1.76 | 17.1 |
| custom SpMV with fp32-stored matrix (both SpMVs) | 1248 | 7393 / 251k | 2.25 | 52.5 |
| single-precision cuSPARSE ILU(0) | 849 | 6789 / 166k | 2.36 | 33.9 |
| fp32 SpMV + single-precision ILU(0) | 794 | 7383 / 253k | 1.62 | 17.6 |
| production options (cell permutation + well decoupling), fp64 | 587 | 6789 / 168k | 1.74 | 14.1 |
| production options + fp32 SpMV + single-precision ILU(0) | 703 | 7398 / 259k | 1.37 | 14.3 |

At the linear tolerance of this model (1e-6) the fp32-stored matrix in the OUTER GMRES matvec costs 51 % more linear and 9 %
more Newton iterations (the Krylov residual stagnates near the fp32 perturbation level) and doubles the wall time; the
combined configuration at 400^2 reached the minimum timestep and failed. The single-precision cuSPARSE ILU(0) is slower end
to end (+29 %: twice the setup, per-apply double <-> float conversions, no faster triangular solves). The only lever that
pays is the custom fp64 SpMV: -13 % per iteration and -8 % wall at 200^2, -21 % per iteration and -14 % wall at 800^2 (4583 -> 3932 s to 0.2 d) with identical counts, and it also removes the well row's
serial dot product in the SpMV; it is wrapped as the `spmv_kernel` option. fp32 storage restricted to the preconditioner's
residual SpMV (<= 4 %) and a fp32 Krylov basis (~3 %) remain untested; the paper's 1.5x belongs to the bandwidth-bound,
loose-tolerance (1e-4) regime that this chain is not in.

## 10. The measured production configuration

All three options of the solver branch switched on (`cell_perm` = red-black tiles of 16 cells, `ilu0_decouple_rows` = 8,
`spmv_kernel` = `custom`; fp64 everywhere, cuSPARSE block ILU(0) as the global stage), one A100, 32 OBL workers, idle node:

| grid | current chain | tile ordering (mesh level, study) | production options | wall speed-up | ms per linear iteration (current -> production) |
|---|---|---|---|---|---|
| 200^2, full run | 1166 s | 664 s | 545 s | 2.14x | 5.3 -> 1.5 |
| 400^2, full run | 4406 s | 2118 s | 1914 s (without the custom SpMV) | 2.30x | 11.7 -> 3.1 |
| 800^2, to 0.2 d | 8635 s | 4583 s | 3324 s | 2.60x | 27.7 -> 6.7 |

Timestep counts are identical to the current chain at 200^2 and 800^2 (the 400^2 run takes one hard post-breakthrough step
in more Newton iterations and 10 % more timesteps). The remaining iteration cost at 800^2 (6.7 ms) is the AMGX V-cycle
(~0.8 ms), the two custom SpMVs (~0.9 ms), the ILU(0) solves without the well tail (~2.4 ms), the orthogonalisation (~0.7 ms)
and host round trips; the next levers are the pressure stage (section 8, item 6) and the setup kernels (section 7.3).
