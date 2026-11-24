// Unit test of the cell (block row + column) permutation of
// linsolv_block_row_perm, combined with its block-local equation permutation:
//   1. the permuted copy equals P A P^T built independently on the host:
//      columns sorted ascending in every row, diag_ind on the diagonal block,
//      values with the equation permutation applied per block row;
//   2. with an identity inner solver the inner RHS is the permuted B and the
//      solution comes back in the original cell order;
//   3. an inner GMRES on the permuted system reproduces the dense reference
//      solution of the original system;
//   4. (GPU builds with a device) the same chain on the device, inner GMRES +
//      cuSPARSE block ILU(0), against the unpermuted device chain and the
//      dense reference; a GPU build without a usable device runs the host
//      checks only and exits with 77, which ctest reports as skipped.
// The system is a 2D 5-point block grid with well rows numbered last (each
// coupled to a column of cells). Orderings: the tile red-black permutation of
// darts.linear_solvers.orderings (recomputed here) and a random permutation.
// Optional argv[1]: a permutation file written by orderings.py -- header
// "nx ny nz tile n_extra", then one entry per line -- cross-checks the Python
// and C++ tile formulas and is used in place of the C++ one.

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "csr_matrix.hpp"
#include "linsolv_block_row_perm.hpp"
#include "linsolv_block_sizes.hpp"
#include "linsolv_gmres.hpp"
#include "solver_configs.hpp"
#ifdef WITH_GPU
#include <cuda_runtime_api.h>
#include "linsolv_cusparse_ilu.hpp"
#include "linsolv_gmres_gpu.hpp"
#endif

using opendarts::config::index_t;
using opendarts::config::mat_float;

namespace
{
  // Dense Gaussian elimination with partial pivoting: reference solve.
  bool dense_solve(std::vector<mat_float> A, std::vector<mat_float> b,
      std::vector<mat_float> &x, int n)
  {
    x.assign(n, 0.0);
    for (int col = 0; col < n; col++)
    {
      int piv = col;
      for (int r = col + 1; r < n; r++)
        if (std::fabs(A[r * n + col]) > std::fabs(A[piv * n + col]))
          piv = r;
      if (A[piv * n + col] == 0.0)
        return false;
      if (piv != col)
      {
        for (int c = 0; c < n; c++)
          std::swap(A[col * n + c], A[piv * n + c]);
        std::swap(b[col], b[piv]);
      }
      for (int r = col + 1; r < n; r++)
      {
        const mat_float f = A[r * n + col] / A[col * n + col];
        if (f == 0.0)
          continue;
        for (int c = col; c < n; c++)
          A[r * n + c] -= f * A[col * n + c];
        b[r] -= f * b[col];
      }
    }
    for (int r = n - 1; r >= 0; r--)
    {
      mat_float s = b[r];
      for (int c = r + 1; c < n; c++)
        s -= A[r * n + c] * x[c];
      x[r] = s / A[r * n + r];
    }
    return true;
  }

  // Block system on an nx x ny 5-point grid plus n_wells well rows numbered
  // last; well w couples (both ways) to the column of cells i = (w + 1) * nx /
  // (n_wells + 1). Columns sorted ascending in every row, as the engine assembles.
  template <uint8_t N>
  struct block_system
  {
    index_t nx = 0, ny = 0, n_wells = 0, n_rows = 0;
    std::vector<index_t> rows_ptr, cols_ind, diag_ind;
    std::vector<mat_float> values;
    std::vector<mat_float> rhs;
    opendarts::linear_solvers::csr_matrix<N> matrix;

    void to_matrix()
    {
      matrix.init(n_rows, n_rows, (index_t)cols_ind.size());
      std::copy(rows_ptr.begin(), rows_ptr.end(), matrix.rows_ptr.begin());
      std::copy(cols_ind.begin(), cols_ind.end(), matrix.cols_ind.begin());
      matrix.diag_ind.resize(n_rows);
      std::copy(diag_ind.begin(), diag_ind.end(), matrix.diag_ind.begin());
      std::copy(values.begin(), values.end(), matrix.values.begin());
    }

    // dense expansion (scalar rows = block row * N + local row)
    void to_dense(std::vector<mat_float> &A) const
    {
      const size_t n = (size_t)n_rows * N;
      A.assign(n * n, 0.0);
      for (index_t i = 0; i < n_rows; i++)
        for (index_t b = rows_ptr[i]; b < rows_ptr[i + 1]; b++)
          for (int r = 0; r < N; r++)
            for (int c = 0; c < N; c++)
              A[((size_t)i * N + r) * n + (size_t)cols_ind[b] * N + c] = values[(size_t)b * N * N + r * N + c];
    }
  };

  template <uint8_t N>
  block_system<N> make_system(index_t nx, index_t ny, index_t n_wells, unsigned seed)
  {
    block_system<N> sys;
    sys.nx = nx;
    sys.ny = ny;
    sys.n_wells = n_wells;
    sys.n_rows = nx * ny + n_wells;
    std::mt19937 gen(seed);
    std::uniform_real_distribution<double> u(-0.5, 0.5);
    auto well_column = [&](index_t w) { return (w + 1) * nx / (n_wells + 1); };
    std::vector<std::vector<index_t>> nbrs((size_t)sys.n_rows);
    for (index_t j = 0; j < ny; j++)
      for (index_t i = 0; i < nx; i++)
      {
        const index_t c = i + nx * j;
        if (i > 0) nbrs[c].push_back(c - 1);
        if (i + 1 < nx) nbrs[c].push_back(c + 1);
        if (j > 0) nbrs[c].push_back(c - nx);
        if (j + 1 < ny) nbrs[c].push_back(c + nx);
        nbrs[c].push_back(c);
      }
    for (index_t w = 0; w < n_wells; w++)
    {
      const index_t wr = nx * ny + w;
      nbrs[wr].push_back(wr);
      for (index_t j = 0; j < ny; j++)
      {
        const index_t c = well_column(w) + nx * j;
        nbrs[wr].push_back(c);
        nbrs[c].push_back(wr);
      }
    }
    sys.rows_ptr.push_back(0);
    for (index_t i = 0; i < sys.n_rows; i++)
    {
      std::sort(nbrs[i].begin(), nbrs[i].end());
      for (index_t j : nbrs[i])
      {
        if (j == i)
          sys.diag_ind.push_back((index_t)sys.cols_ind.size());
        sys.cols_ind.push_back(j);
        std::vector<mat_float> B((size_t)N * N, 0.0);
        for (int r = 0; r < N; r++)
          for (int c = 0; c < N; c++)
            B[r * N + c] = (j == i ? 1.0 : 0.3) * u(gen);
        if (j == i)
          for (int r = 0; r < N; r++)
            B[r * N + r] += 4.0 + 0.5 * (mat_float)nbrs[i].size();   // diagonal dominance
        sys.values.insert(sys.values.end(), B.begin(), B.end());
      }
      sys.rows_ptr.push_back((index_t)sys.cols_ind.size());
    }
    sys.rhs.resize((size_t)sys.n_rows * N);
    for (auto &v : sys.rhs)
      v = u(gen);
    sys.to_matrix();
    return sys;
  }

  // darts.linear_solvers.orderings.tile_red_black_permutation(nx, ny, 1, tile, n_extra)
  std::vector<int> tile_rb_permutation(index_t nx, index_t ny, index_t tile, index_t n_extra)
  {
    std::vector<int> perm;
    for (int colour = 0; colour < 2; colour++)
      for (index_t c = 0; c < nx * ny; c++)
        if (((c % nx) / tile + (c / nx) / tile) % 2 == colour)
          perm.push_back((int)c);
    for (index_t e = 0; e < n_extra; e++)
      perm.push_back((int)(nx * ny + e));
    return perm;
  }

  bool read_permutation_file(const char *path, index_t &nx, index_t &ny, index_t &nz, index_t &tile,
      index_t &n_extra, std::vector<int> &perm)
  {
    std::ifstream f(path);
    if (!(f >> nx >> ny >> nz >> tile >> n_extra))
      return false;
    perm.clear();
    int v;
    while (f >> v)
      perm.push_back(v);
    return (index_t)perm.size() == nx * ny * nz + n_extra;
  }

  // Inner "solver" that records the RHS it receives and returns it as the
  // solution: isolates the wrapper's own permutations.
  template <uint8_t N>
  class identity_inner : public opendarts::linear_solvers::linear_solver
  {
  public:
    explicit identity_inner(bool on_device_) : on_device(on_device_) {}
    int set_prec(opendarts::linear_solvers::linear_solver *) override { return 0; }
    int init(opendarts::linear_solvers::csr_matrix_base *A, index_t, mat_float) override
    {
      n = (size_t)A->n_rows * N;
      return 0;
    }
    int setup(opendarts::linear_solvers::csr_matrix_base *) override { return 0; }
    int solve(mat_float *B, mat_float *X) override
    {
      last_b.resize(n);
#ifdef WITH_GPU
      if (on_device)
      {
        cudaMemcpy(last_b.data(), B, sizeof(mat_float) * n, cudaMemcpyDeviceToHost);
        cudaMemcpy(X, B, sizeof(mat_float) * n, cudaMemcpyDeviceToDevice);
        return 0;
      }
#endif
      std::copy(B, B + n, last_b.begin());
      std::copy(B, B + n, X);
      return 0;
    }
    int get_n_iters() override { return 0; }
    mat_float get_residual() override { return 0; }

    bool on_device;
    size_t n = 0;
    std::vector<mat_float> last_b;
  };

  // Independent host construction of the expected inner matrix: dense
  // P_c P_e A P_c^T, with P_e applied to every block row except the skipped ones.
  template <uint8_t N>
  void reference_dense(const block_system<N> &sys, const std::vector<int> &l2g, const std::vector<int> &eq_perm,
      const std::vector<int> &skip_rows, std::vector<mat_float> &R)
  {
    std::vector<mat_float> A;
    sys.to_dense(A);
    const size_t n = (size_t)sys.n_rows * N;
    R.assign(n * n, 0.0);
    std::vector<int> g2l((size_t)sys.n_rows);
    for (size_t k = 0; k < l2g.size(); k++)
      g2l[(size_t)l2g[k]] = (int)k;
    for (index_t g = 0; g < sys.n_rows; g++)
    {
      const bool permute = std::find(skip_rows.begin(), skip_rows.end(), (int)g) == skip_rows.end();
      for (int r = 0; r < N; r++)
      {
        const int sr = permute ? eq_perm[(size_t)r] : r;
        for (index_t h = 0; h < sys.n_rows; h++)
          for (int c = 0; c < N; c++)
            R[((size_t)g2l[(size_t)g] * N + r) * n + (size_t)g2l[(size_t)h] * N + c] =
                A[((size_t)g * N + sr) * n + (size_t)h * N + c];
      }
    }
  }

  template <uint8_t N>
  int check_structure_and_values(const opendarts::linear_solvers::csr_matrix<N> *P, const block_system<N> &sys,
      const std::vector<int> &l2g, const std::vector<int> &eq_perm, const std::vector<int> &skip_rows,
      const std::vector<mat_float> &values, const char *label)
  {
    const index_t n_rows = sys.n_rows;
    if (!P || P->n_rows != n_rows || P->rows_ptr[n_rows] != sys.rows_ptr[n_rows])
    {
      printf("  [%s] FAIL: permuted matrix size\n", label);
      return 1;
    }
    for (index_t k = 0; k < n_rows; k++)
    {
      bool ok = P->diag_ind[k] >= P->rows_ptr[k] && P->diag_ind[k] < P->rows_ptr[k + 1] &&
          P->cols_ind[P->diag_ind[k]] == k;
      for (index_t e = P->rows_ptr[k] + 1; e < P->rows_ptr[k + 1]; e++)
        ok = ok && P->cols_ind[e] > P->cols_ind[e - 1];
      if (!ok)
      {
        printf("  [%s] FAIL: row %d not sorted or diag_ind off the diagonal\n", label, (int)k);
        return 1;
      }
    }
    std::vector<mat_float> R, D;
    reference_dense(sys, l2g, eq_perm, skip_rows, R);
    const size_t n = (size_t)n_rows * N;
    D.assign(n * n, 0.0);
    for (index_t k = 0; k < n_rows; k++)
      for (index_t e = P->rows_ptr[k]; e < P->rows_ptr[k + 1]; e++)
        for (int r = 0; r < N; r++)
          for (int c = 0; c < N; c++)
            D[((size_t)k * N + r) * n + (size_t)P->cols_ind[e] * N + c] = values[(size_t)e * N * N + r * N + c];
    for (size_t q = 0; q < n * n; q++)
      if (D[q] != R[q])
      {
        printf("  [%s] FAIL: value mismatch at scalar (%zu, %zu): %g vs reference %g\n", label, q / n, q % n,
            (double)D[q], (double)R[q]);
        return 1;
      }
    printf("  [%s] ok: permuted copy == P A P^T\n", label);
    return 0;
  }

  template <uint8_t N>
  int check_identity_inner(const block_system<N> &sys, const std::vector<int> &l2g, const std::vector<int> &eq_perm,
      const std::vector<int> &skip_rows, const std::vector<mat_float> &b_inner, const std::vector<mat_float> &x,
      const char *label)
  {
    const index_t n_rows = sys.n_rows;
    for (index_t k = 0; k < n_rows; k++)
    {
      const index_t g = l2g[(size_t)k];
      const bool permute = std::find(skip_rows.begin(), skip_rows.end(), (int)g) == skip_rows.end();
      for (int r = 0; r < N; r++)
      {
        const mat_float expect = sys.rhs[(size_t)g * N + (permute ? eq_perm[(size_t)r] : r)];
        if (b_inner[(size_t)k * N + r] != expect || x[(size_t)g * N + r] != expect)
        {
          printf("  [%s] FAIL: inner RHS / scattered solution at block %d local %d\n", label, (int)k, r);
          return 1;
        }
      }
    }
    printf("  [%s] ok: inner RHS = P b, solution scattered back\n", label);
    return 0;
  }

  double max_rel_err(const std::vector<mat_float> &x, const std::vector<mat_float> &x_ref)
  {
    double err = 0.0, ref = 0.0;
    for (size_t i = 0; i < x.size(); i++)
    {
      err = std::max(err, std::fabs((double)x[i] - (double)x_ref[i]));
      ref = std::max(ref, std::fabs((double)x_ref[i]));
    }
    return err / (ref > 0 ? ref : 1.0);
  }

  std::vector<int> cyclic_shift(int n)
  {
    std::vector<int> p((size_t)n);
    for (int r = 0; r < n; r++)
      p[(size_t)r] = (r + n - 1) % n;
    return p;
  }

  std::vector<int> well_rows(index_t n_cells, index_t n_wells)
  {
    std::vector<int> w;
    for (index_t k = 0; k < n_wells; k++)
      w.push_back((int)(n_cells + k));
    return w;
  }

  // Host path: identity inner (structure, values, RHS, scatter) then GMRES inner.
  template <uint8_t N>
  int check_host(block_system<N> &sys, const std::vector<int> &l2g, const char *label)
  {
    using namespace opendarts::linear_solvers;
    const std::vector<int> eq_perm = cyclic_shift(N);
    const std::vector<int> skip = well_rows(sys.nx * sys.ny, sys.n_wells);
    int err = 0;
    static timer_node t_setup, t_solve;
    {
      linsolv_block_row_perm<N> wrapper(/*on_device=*/false, eq_perm, 0, skip);
      wrapper.set_cell_order(l2g);
      auto *inner = new identity_inner<N>(false);
      wrapper.set_prec(inner);
      wrapper.set_inner_owned(true);
      wrapper.init_timer_nodes(&t_setup, &t_solve);
      if (wrapper.init(&sys.matrix, 1, 1e-10) || wrapper.setup(&sys.matrix))
      {
        printf("  [%s] FAIL: init/setup\n", label);
        return 1;
      }
      err += check_structure_and_values<N>(wrapper.permuted_matrix(), sys, l2g, eq_perm, skip,
          wrapper.permuted_matrix()->values, label);
      std::vector<mat_float> x((size_t)sys.n_rows * N, 0.0);
      std::vector<mat_float> b = sys.rhs;
      if (wrapper.solve(b.data(), x.data()))
      {
        printf("  [%s] FAIL: solve (identity inner)\n", label);
        return 1;
      }
      err += check_identity_inner<N>(sys, l2g, eq_perm, skip, inner->last_b, x, label);
      bool rejected = false;
      try
      {
        wrapper.set_cell_order(l2g);
      }
      catch (const std::logic_error &)
      {
        rejected = true;
      }
      if (!rejected)
      {
        printf("  [%s] FAIL: set_cell_order() after init() was accepted\n", label);
        return 1;
      }
      printf("  [%s] ok: set_cell_order() after init() is rejected\n", label);
    }
    {
      linsolv_block_row_perm<N> wrapper(/*on_device=*/false, eq_perm, 0, skip);
      wrapper.set_cell_order(l2g);
      auto *inner = new linsolv_gmres<N>;
      gmres_solver_config gc;
      gc.restart = 80;
      gc.tolerance = 1e-14;
      gc.max_iterations = 2000;
      inner->reconfigure(gc);
      wrapper.set_prec(inner);
      wrapper.set_inner_owned(true);
      wrapper.init_timer_nodes(&t_setup, &t_solve);
      std::vector<mat_float> x((size_t)sys.n_rows * N, 0.0), b = sys.rhs;
      if (wrapper.init(&sys.matrix, 2000, 1e-14) || wrapper.setup(&sys.matrix) || wrapper.solve(b.data(), x.data()))
      {
        printf("  [%s] FAIL: GMRES chain\n", label);
        return 1;
      }
      std::vector<mat_float> A, x_ref;
      sys.to_dense(A);
      if (!dense_solve(A, sys.rhs, x_ref, (int)sys.n_rows * N))
      {
        printf("  [%s] FAIL: dense reference singular\n", label);
        return 1;
      }
      const double rel = max_rel_err(x, x_ref);
      if (!(rel < 1e-9))
      {
        printf("  [%s] FAIL: GMRES chain max rel err %.3e (%d iterations)\n", label, rel, wrapper.get_n_iters());
        return 1;
      }
      printf("  [%s] ok: GMRES chain max rel err %.3e (%d iterations)\n", label, rel, wrapper.get_n_iters());
    }
    return err;
  }

#ifdef WITH_GPU
  // Device path: identity inner, then GMRES + cuSPARSE ILU(0) against the same
  // chain on the unpermuted matrix and the dense reference.
  template <uint8_t N>
  int check_device(block_system<N> &sys, const std::vector<int> &l2g, const char *label)
  {
    using namespace opendarts::linear_solvers;
    const std::vector<int> eq_perm = cyclic_shift(N);
    const std::vector<int> skip = well_rows(sys.nx * sys.ny, sys.n_wells);
    const size_t n = (size_t)sys.n_rows * N;
    const index_t n_nnz = sys.rows_ptr[sys.n_rows];
    int err = 0;
    static timer_node t_setup, t_solve;

    if (sys.matrix.init_device(sys.n_rows, n_nnz) || sys.matrix.copy_struct_to_device() ||
        sys.matrix.copy_values_to_device())
    {
      printf("  [%s] FAIL: device matrix\n", label);
      return 1;
    }
    mat_float *b_d = nullptr, *x_d = nullptr;
    cudaMalloc((void **)&b_d, sizeof(mat_float) * n);
    cudaMalloc((void **)&x_d, sizeof(mat_float) * n);
    cudaMemcpy(b_d, sys.rhs.data(), sizeof(mat_float) * n, cudaMemcpyHostToDevice);
    std::vector<mat_float> x(n, 0.0), x_plain(n, 0.0);

    {
      linsolv_block_row_perm<N> wrapper(/*on_device=*/true, eq_perm, 0, skip);
      wrapper.set_cell_order(l2g);
      auto *inner = new identity_inner<N>(true);
      wrapper.set_prec(inner);
      wrapper.set_inner_owned(true);
      wrapper.init_timer_nodes(&t_setup, &t_solve);
      cudaMemset(x_d, 0, sizeof(mat_float) * n);
      if (wrapper.init(&sys.matrix, 1, 1e-10) || wrapper.setup(&sys.matrix) || wrapper.solve(b_d, x_d) ||
          cudaDeviceSynchronize() != cudaSuccess)
      {
        printf("  [%s] FAIL: init/setup/solve (identity inner, device)\n", label);
        return 1;
      }
      std::vector<mat_float> values((size_t)n_nnz * N * N);
      cudaMemcpy(values.data(), wrapper.permuted_matrix()->values_d, sizeof(mat_float) * values.size(),
          cudaMemcpyDeviceToHost);
      cudaMemcpy(x.data(), x_d, sizeof(mat_float) * n, cudaMemcpyDeviceToHost);
      err += check_structure_and_values<N>(wrapper.permuted_matrix(), sys, l2g, eq_perm, skip, values, label);
      err += check_identity_inner<N>(sys, l2g, eq_perm, skip, inner->last_b, x, label);
    }
    int iters_wrapped = 0, iters_plain = 0;
    {
      linsolv_block_row_perm<N> wrapper(/*on_device=*/true, eq_perm, 0, skip);
      wrapper.set_cell_order(l2g);
      auto *gmres = new linsolv_gmres_gpu<N>;
      gmres->set_prec(new linsolv_cusparse_ilu<N>());
      wrapper.set_prec(gmres);
      wrapper.set_inner_owned(true);
      wrapper.init_timer_nodes(&t_setup, &t_solve);
      cudaMemset(x_d, 0, sizeof(mat_float) * n);
      if (wrapper.init(&sys.matrix, 500, 1e-14) || wrapper.setup(&sys.matrix) || wrapper.solve(b_d, x_d) ||
          cudaDeviceSynchronize() != cudaSuccess)
      {
        printf("  [%s] FAIL: GMRES + ILU(0) chain (device)\n", label);
        return 1;
      }
      iters_wrapped = wrapper.get_n_iters();
      cudaMemcpy(x.data(), x_d, sizeof(mat_float) * n, cudaMemcpyDeviceToHost);
    }
    {
      linsolv_gmres_gpu<N> gmres;
      gmres.set_prec(new linsolv_cusparse_ilu<N>());
      gmres.init_timer_nodes(&t_setup, &t_solve);
      cudaMemset(x_d, 0, sizeof(mat_float) * n);
      if (gmres.init(&sys.matrix, 500, 1e-14) || gmres.setup(&sys.matrix) || gmres.solve(b_d, x_d) ||
          cudaDeviceSynchronize() != cudaSuccess)
      {
        printf("  [%s] FAIL: plain GMRES + ILU(0) (device)\n", label);
        return 1;
      }
      iters_plain = gmres.get_n_iters();
      cudaMemcpy(x_plain.data(), x_d, sizeof(mat_float) * n, cudaMemcpyDeviceToHost);
    }
    cudaFree(b_d);
    cudaFree(x_d);
    sys.matrix.free_device();

    std::vector<mat_float> A, x_ref;
    sys.to_dense(A);
    if (!dense_solve(A, sys.rhs, x_ref, (int)n))
    {
      printf("  [%s] FAIL: dense reference singular\n", label);
      return 1;
    }
    const double rel_ref = max_rel_err(x, x_ref), rel_plain = max_rel_err(x, x_plain);
    if (!(rel_ref < 1e-10) || !(rel_plain < 1e-10))
    {
      printf("  [%s] FAIL: device chain max rel err %.3e vs reference, %.3e vs unpermuted chain\n", label, rel_ref,
          rel_plain);
      return 1;
    }
    printf("  [%s] ok: device GMRES + ILU(0) max rel err %.3e vs reference, %.3e vs unpermuted chain (%d vs %d iterations)\n",
        label, rel_ref, rel_plain, iters_wrapped, iters_plain);
    return err;
  }
#endif

  template <uint8_t N>
  int run_case(index_t nx, index_t ny, index_t n_wells, index_t tile, unsigned seed, const std::vector<int> &file_perm,
      bool device)
  {
    int err = 0;
    auto sys = make_system<N>(nx, ny, n_wells, seed);
    std::vector<int> tile_perm = tile_rb_permutation(nx, ny, tile, n_wells);
    if (!file_perm.empty())
    {
      if (file_perm != tile_perm)
      {
        printf("  [N=%d] FAIL: permutation file differs from the C++ tile formula\n", (int)N);
        return 1;
      }
      printf("  [N=%d] ok: permutation file == C++ tile formula\n", (int)N);
    }
    std::vector<int> random_perm((size_t)sys.n_rows);
    std::iota(random_perm.begin(), random_perm.end(), 0);
    std::shuffle(random_perm.begin(), random_perm.end(), std::mt19937(seed + 1));
    std::vector<int> identity((size_t)sys.n_rows);
    std::iota(identity.begin(), identity.end(), 0);
    const std::string tag = "N=" + std::to_string((int)N) + " " + std::to_string((int)nx) + "x" +
        std::to_string((int)ny) + "+" + std::to_string((int)n_wells) + " wells";
    const std::string l_tile = tag + " tile" + std::to_string((int)tile), l_rand = tag + " random", l_id = tag + " identity";
    err += check_host<N>(sys, tile_perm, l_tile.c_str());
    err += check_host<N>(sys, random_perm, l_rand.c_str());
    err += check_host<N>(sys, identity, l_id.c_str());
#ifdef WITH_GPU
    if (device)
    {
      err += check_device<N>(sys, tile_perm, (l_tile + " device").c_str());
      err += check_device<N>(sys, random_perm, (l_rand + " device").c_str());
    }
#else
    (void)device;
#endif
    return err;
  }

  // run_case for a block size the solvers are built for; a larger one has no
  // instantiation in this build (OD_LINSOLV_NMAX) and is skipped.
  template <uint8_t N>
  int run_case_if_built(index_t nx, index_t ny, index_t n_wells, index_t tile, unsigned seed,
      const std::vector<int> &file_perm, bool device)
  {
    if constexpr (N <= opendarts::linear_solvers::linsolv_nmax)
      return run_case<N>(nx, ny, n_wells, tile, seed, file_perm, device);
    else
    {
      printf("block size %d: above OD_LINSOLV_NMAX = %d, skipped\n", (int)N, opendarts::linear_solvers::linsolv_nmax);
      return 0;
    }
  }
} // namespace

int main(int argc, char **argv)
{
  index_t nx = 12, ny = 10, nz = 1, tile = 4, n_extra = 2;
  std::vector<int> file_perm;
  if (argc > 1)
  {
    if (!read_permutation_file(argv[1], nx, ny, nz, tile, n_extra, file_perm) || nz != 1)
    {
      printf("block_row_perm_cell_order: cannot read a 2D permutation file from %s\n", argv[1]);
      return 2;
    }
    printf("permutation file %s: %dx%d, tile %d, %d extra rows\n", argv[1], (int)nx, (int)ny, (int)tile, (int)n_extra);
  }
  bool device = false;
#ifdef WITH_GPU
  int n_devices = 0;
  const cudaError_t status = cudaGetDeviceCount(&n_devices);
  device = status == cudaSuccess && n_devices > 0;
  if (!device)
    printf("no CUDA device (%s): the device checks are skipped\n", cudaGetErrorString(status));
#endif
  int err = 0;
  err += run_case<3>(nx, ny, n_extra, tile, 7u, file_perm, device);
  err += run_case_if_built<8>(nx, ny, n_extra, tile, 8u, file_perm, device);
  if (err)
  {
    printf("block_row_perm_cell_order: %d check(s) FAILED\n", err);
    return 1;
  }
  printf("block_row_perm_cell_order: all checks passed\n");
#ifdef WITH_GPU
  if (!device)
    return 77; // the device checks did not run
#endif
  return 0;
}
