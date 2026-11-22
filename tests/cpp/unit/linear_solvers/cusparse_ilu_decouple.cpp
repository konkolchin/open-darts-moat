// Unit test of the row decoupling of linsolv_cusparse_ilu<N>
// (set_decouple_rows): block rows with more than K blocks -- here one well
// row with 49 perforations, 50 blocks -- and the matching columns keep only
// their diagonal block in the factorised structure.
//
// Checks on a 2D five-point block matrix with that well row:
//   - the filtered structure: number of decoupled rows, nnzb, the block map
//     (every surviving block maps to its matrix block, the dropped blocks are
//     exactly the off-diagonal blocks of the well row and column)
//   - the preconditioner apply equals the undecoupled ILU(0) of the matrix
//     whose well row and column off-diagonal blocks are zero (zero entries of
//     the ILU(0) pattern yield zero factor entries), for the double, the
//     single-precision, the Jacobi-iterated and the transposed solves, and
//     after a repeated init()
//   - the apply differs from the undecoupled ILU(0) of the original matrix
//   - matrix-free mode (factorize_in_place) rejects the option at init().
// Without a usable CUDA device (and in a CPU build) the test exits with 77,
// which ctest reports as skipped (SKIP_RETURN_CODE), as the other GPU tests.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

#ifdef WITH_GPU
#include <cuda_runtime.h>

#include "csr_matrix.hpp"
#include "linsolv_cusparse_ilu.hpp"

using opendarts::config::index_t;
using opendarts::config::mat_float;

namespace
{
  constexpr int N = 4;
  constexpr int NX = 10, NY = 10, N_PERF = 49, WELL = NX * NY, NB = NX * NY + 1;
  constexpr int DECOUPLE_ROWS = 10; // only the well row (50 blocks) exceeds it

  struct lcg
  {
    unsigned long long s;
    explicit lcg(unsigned long long seed) : s(seed) {}
    double operator()()
    {
      s = s * 6364136223846793005ULL + 1442695040888963407ULL;
      return (double)((s >> 11) & ((1ULL << 53) - 1)) / (double)(1ULL << 52) - 1.0;
    }
  };

  // Five-point grid plus a well row perforating the first N_PERF cells;
  // sorted columns, random blocks, diagonally dominant diagonal blocks.
  void make_matrix(opendarts::linear_solvers::csr_matrix<N> &A, lcg &rng)
  {
    std::vector<std::vector<int>> cols(NB);
    for (int c = 0; c < NX * NY; c++)
    {
      const int ix = c % NX, iy = c / NX;
      cols[c].push_back(c);
      if (ix > 0)
        cols[c].push_back(c - 1);
      if (ix < NX - 1)
        cols[c].push_back(c + 1);
      if (iy > 0)
        cols[c].push_back(c - NX);
      if (iy < NY - 1)
        cols[c].push_back(c + NX);
    }
    cols[WELL].push_back(WELL);
    for (int c = 0; c < N_PERF; c++)
    {
      cols[c].push_back(WELL);
      cols[WELL].push_back(c);
    }
    int nnzb = 0;
    for (auto &row : cols)
    {
      std::sort(row.begin(), row.end());
      nnzb += (int)row.size();
    }
    A.init(NB, NB, nnzb);
    int pos = 0;
    for (int r = 0; r < NB; r++)
    {
      A.rows_ptr[r] = pos;
      for (int c : cols[r])
      {
        A.cols_ind[pos] = c;
        if (c == r)
          A.diag_ind[r] = pos;
        double *b = A.values.data() + (size_t)pos * N * N;
        for (int e = 0; e < N * N; e++)
          b[e] = rng();
        if (c == r)
          for (int d = 0; d < N; d++)
            b[d * N + d] += 4.0 * (double)cols[r].size();
        pos++;
      }
    }
    A.rows_ptr[NB] = pos;
  }

  // Copy with the off-diagonal blocks of the well row and column set to zero
  // (same structure).
  void zero_well_coupling(const opendarts::linear_solvers::csr_matrix<N> &A, opendarts::linear_solvers::csr_matrix<N> &Z)
  {
    Z.init(A.n_rows, A.n_cols, A.n_non_zeros);
    Z.rows_ptr = A.rows_ptr;
    Z.cols_ind = A.cols_ind;
    Z.diag_ind = A.diag_ind;
    Z.values = A.values;
    for (int r = 0; r < NB; r++)
      for (int k = A.rows_ptr[r]; k < A.rows_ptr[r + 1]; k++)
        if ((r == WELL || A.cols_ind[k] == WELL) && A.cols_ind[k] != r)
          std::fill(Z.values.begin() + (size_t)k * N * N, Z.values.begin() + (size_t)(k + 1) * N * N, 0.0);
  }

  bool to_device(opendarts::linear_solvers::csr_matrix<N> &A)
  {
    return A.init_device(A.n_rows, A.n_non_zeros) == 0 && A.copy_struct_to_device() == 0 && A.copy_values_to_device() == 0;
  }

  int report(const std::string &name, bool ok, const std::string &detail)
  {
    std::cout << "  [" << (ok ? "PASS" : "FAIL") << "] " << name << ": " << detail << std::endl;
    return ok ? 0 : 1;
  }

  double rel_max_diff(const std::vector<double> &x, const std::vector<double> &y)
  {
    double d = 0, m = 0;
    for (size_t i = 0; i < x.size(); i++)
    {
      if (!std::isfinite(x[i]))
        return INFINITY;
      d = std::max(d, std::fabs(x[i] - y[i]));
      m = std::max(m, std::fabs(y[i]));
    }
    return d / std::max(m, 1e-300);
  }

  // One preconditioner apply x = M^-1 r (or M^-T r) of a freshly built
  // ILU(0) on A; decouple_rows > 0 enables the decoupling.
  bool apply_ilu(opendarts::linear_solvers::csr_matrix<N> &A, int decouple_rows, int single_precision, bool transposed,
    bool reinit, const std::vector<double> &r, std::vector<double> &x, int *nnzb_out = nullptr, int *n_dec_out = nullptr)
  {
    ::timer_node t_setup, t_solve;
    opendarts::linear_solvers::linsolv_cusparse_ilu<N> P(0, single_precision);
    P.init_timer_nodes(&t_setup, &t_solve);
    P.set_decouple_rows(decouple_rows);
    if (P.init(&A, 1, 0.0) != 0 || (reinit && P.init(&A, 1, 0.0) != 0) || P.setup(&A) != 0)
      return false;
    mat_float *B_d = nullptr, *X_d = nullptr;
    const size_t bytes = sizeof(mat_float) * r.size();
    if (cudaMalloc((void **)&B_d, bytes) != cudaSuccess || cudaMalloc((void **)&X_d, bytes) != cudaSuccess)
      return false;
    cudaMemcpy(B_d, r.data(), bytes, cudaMemcpyHostToDevice);
    cudaMemset(X_d, 0, bytes);
    const int rc = transposed ? P.solve_transposed(B_d, X_d) : P.solve(B_d, X_d);
    const bool ok = rc == 0 && cudaDeviceSynchronize() == cudaSuccess;
    x.resize(r.size());
    cudaMemcpy(x.data(), X_d, bytes, cudaMemcpyDeviceToHost);
    if (nnzb_out)
      *nnzb_out = P.get_nnzb();
    if (n_dec_out)
      *n_dec_out = P.get_n_decoupled_rows();
    cudaFree(B_d);
    cudaFree(X_d);
    return ok;
  }

  int check_structure(opendarts::linear_solvers::csr_matrix<N> &A)
  {
    ::timer_node t_setup, t_solve;
    opendarts::linear_solvers::linsolv_cusparse_ilu<N> P;
    P.init_timer_nodes(&t_setup, &t_solve);
    P.set_decouple_rows(DECOUPLE_ROWS);
    if (P.init(&A, 1, 0.0) != 0)
      return report("filtered structure", false, "init failed");
    const int nnzb = A.n_non_zeros, nnzb_f = P.get_nnzb();
    std::vector<int> rows_ptr_f(NB + 1), cols_ind_f(nnzb_f), map(nnzb_f);
    cudaMemcpy(rows_ptr_f.data(), P.get_rows_ptr_d(), sizeof(int) * (NB + 1), cudaMemcpyDeviceToHost);
    cudaMemcpy(cols_ind_f.data(), P.get_cols_ind_d(), sizeof(int) * nnzb_f, cudaMemcpyDeviceToHost);
    cudaMemcpy(map.data(), P.get_decouple_map_d(), sizeof(int) * nnzb_f, cudaMemcpyDeviceToHost);

    int errors = 0;
    errors += report("decoupled row count", P.get_n_decoupled_rows() == 1, std::to_string(P.get_n_decoupled_rows()) + " (expected 1)");
    errors += report("filtered nnzb", nnzb_f == nnzb - 2 * N_PERF,
      std::to_string(nnzb) + " -> " + std::to_string(nnzb_f) + " (expected " + std::to_string(nnzb - 2 * N_PERF) + ")");
    // every filtered block maps to a block of the same row and column, in the
    // matrix order; the dropped blocks are exactly the well couplings
    bool map_ok = rows_ptr_f[0] == 0 && rows_ptr_f[NB] == nnzb_f;
    std::vector<char> kept(nnzb, 0);
    for (int r = 0; r < NB && map_ok; r++)
    {
      bool diag = false;
      for (int k = rows_ptr_f[r]; k < rows_ptr_f[r + 1]; k++)
      {
        const int src = map[k];
        map_ok = map_ok && src >= A.rows_ptr[r] && src < A.rows_ptr[r + 1] && cols_ind_f[k] == A.cols_ind[src]
          && (k == rows_ptr_f[r] || map[k - 1] < src);
        if (src >= 0 && src < nnzb)
          kept[src] = 1;
        diag = diag || cols_ind_f[k] == r;
      }
      map_ok = map_ok && diag;
    }
    for (int r = 0; r < NB && map_ok; r++)
      for (int k = A.rows_ptr[r]; k < A.rows_ptr[r + 1]; k++)
      {
        const bool well_coupling = (r == WELL || A.cols_ind[k] == WELL) && A.cols_ind[k] != r;
        map_ok = map_ok && (kept[k] != well_coupling);
      }
    errors += report("block map", map_ok, "surviving blocks map to their matrix blocks; dropped = well row/column off-diagonals");
    return errors;
  }
} // namespace
#endif // WITH_GPU

int main()
{
#ifdef WITH_GPU
  int devices = 0;
  const cudaError_t status = cudaGetDeviceCount(&devices);
  if (status == cudaSuccess && devices > 0)
  {
    lcg rng(20261012ULL);
    opendarts::linear_solvers::csr_matrix<N> A, Z;
    make_matrix(A, rng);
    zero_well_coupling(A, Z);
    if (!to_device(A) || !to_device(Z))
    {
      std::cout << "device matrix init failed" << std::endl;
      return 1;
    }
    std::vector<double> r((size_t)NB * N);
    for (double &v : r)
      v = rng();

    int errors = check_structure(A);
    std::vector<double> x_dec, x_ref, x_plain;
    char buf[160];

    // double precision: decoupled on A == plain on the zero-coupled copy
    bool ok = apply_ilu(A, DECOUPLE_ROWS, 0, false, false, r, x_dec) && apply_ilu(Z, 0, 0, false, false, r, x_ref)
      && apply_ilu(A, 0, 0, false, false, r, x_plain);
    double rel = ok ? rel_max_diff(x_dec, x_ref) : INFINITY;
    double rel_plain = ok ? rel_max_diff(x_plain, x_ref) : 0.0;
    snprintf(buf, sizeof(buf), "rel diff %.2e (tol 1e-13); undecoupled ILU(0) of A differs by %.2e", rel, rel_plain);
    errors += report("double-precision apply", ok && rel <= 1e-13 && rel_plain > 1e-6, buf);

    // repeated init() and transposed apply
    ok = apply_ilu(A, DECOUPLE_ROWS, 0, false, true, r, x_dec);
    rel = ok ? rel_max_diff(x_dec, x_ref) : INFINITY;
    snprintf(buf, sizeof(buf), "rel diff %.2e (tol 1e-13)", rel);
    errors += report("apply after a repeated init()", ok && rel <= 1e-13, buf);
    ok = apply_ilu(A, DECOUPLE_ROWS, 0, true, false, r, x_dec) && apply_ilu(Z, 0, 0, true, false, r, x_ref);
    rel = ok ? rel_max_diff(x_dec, x_ref) : INFINITY;
    snprintf(buf, sizeof(buf), "rel diff %.2e (tol 1e-13)", rel);
    errors += report("transposed apply", ok && rel <= 1e-13, buf);

    // single precision
    ok = apply_ilu(A, DECOUPLE_ROWS, 1, false, false, r, x_dec) && apply_ilu(Z, 0, 1, false, false, r, x_ref);
    rel = ok ? rel_max_diff(x_dec, x_ref) : INFINITY;
    snprintf(buf, sizeof(buf), "rel diff %.2e (tol 1e-5)", rel);
    errors += report("single-precision apply", ok && rel <= 1e-5, buf);

    // Jacobi-iterated triangular solves (environment-selected at construction)
    setenv("DARTS_ILU0_JACOBI", "3", 1);
    ok = apply_ilu(A, DECOUPLE_ROWS, 0, false, false, r, x_dec) && apply_ilu(Z, 0, 0, false, false, r, x_ref);
    unsetenv("DARTS_ILU0_JACOBI");
    rel = ok ? rel_max_diff(x_dec, x_ref) : INFINITY;
    snprintf(buf, sizeof(buf), "rel diff %.2e (tol 1e-13)", rel);
    errors += report("Jacobi-iterated apply", ok && rel <= 1e-13, buf);

    // matrix-free mode rejects the option
    {
      ::timer_node t_setup, t_solve;
      opendarts::linear_solvers::linsolv_cusparse_ilu<N> P(1, 0);
      P.init_timer_nodes(&t_setup, &t_solve);
      P.set_decouple_rows(DECOUPLE_ROWS);
      const int rc = P.init(&A, 1, 0.0);
      errors += report("matrix-free mode rejects decoupling", rc != 0, "init() returned " + std::to_string(rc));
    }

    std::cout << "linsolv_cusparse_ilu decoupling: "
              << (errors == 0 ? "all tests passed" : std::to_string(errors) + " test(s) FAILED") << std::endl;
    return errors == 0 ? 0 : 1;
  }
  std::cout << "cudaGetDeviceCount: " << cudaGetErrorString(status) << std::endl;
#endif
  std::cout << "linsolv_cusparse_ilu decoupling: SKIP (CUDA device unavailable)" << std::endl;
  return 77;
}
