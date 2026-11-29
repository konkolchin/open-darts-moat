// Unit test of the custom device block SpMV (spmv_kernel_t::custom,
// gpu_spmv_custom.hpp) against cusparseDbsrmv and a host reference (N = 1 against
// the host only: cuSPARSE bsrmv needs a block size above 1), on random
// 2D five-point block matrices (N = 1, 2, 5, 8 and OD_LINSOLV_NMAX: the
// smallest block, the engine's usual sizes and the block-size ceiling of the
// build, 8 only where the solvers are built for it) with three well
// rows of 101, 64 and 65 blocks (the long-row kernel, the thread-per-component
// kernel at its threshold and the long-row kernel just above it) and the
// matching well columns:
//   - the four device entry points of csr_matrix<N> (r = A v, r += A v,
//     r = alpha A v + beta r, the fused r = alpha A u + beta v) agree with the
//     cuSPARSE kernel to 1e-13 and with the host reference to 1e-12, also
//     after free_device() + init_device() (the structure cache is rebuilt)
//     and after a copy_struct_to_device() that moves the perforations between
//     the well rows with an unchanged block count (the cache is invalidated)
//   - the block_csr_matrix / gpu_bsr_spmv path (the engine Jacobian) likewise
//   - gpu_spmv_custom has a kernel up to max_block_size(), the block-size
//     ceiling of the build, checked at that size against the host reference,
//     and reports the next size as unsupported without launching
//   - a block size without a kernel instantiation falls back to cuSPARSE
//   - linsolv_block_row_perm and linsolv_schur_elim copy the setting onto the
//     permuted / reduced matrices they build.
// Without a usable CUDA device (and in a CPU build) the test exits with 77,
// which ctest reports as skipped (SKIP_RETURN_CODE), as the other GPU tests.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <random>
#include <string>
#include <vector>

#ifdef WITH_GPU
#include <cuda_runtime.h>

#include "block_csr_matrix.hpp"
#include "csr_matrix.hpp"
#include "gpu_spmv_custom.hpp"
#include "linsolv_block_sizes.hpp"
#include "gpu_spmv_kernel.hpp"
#include "linsolv_block_row_perm.hpp"
#include "linsolv_schur_elim.hpp"

using opendarts::config::index_t;
using opendarts::config::mat_float;
using opendarts::linear_solvers::spmv_kernel_t;

namespace
{
  constexpr int NX = 20, NY = 10, N_CELLS = NX * NY, WELL0 = N_CELLS;
  // perforation counts of the well rows: row lengths 101 (long-row kernel), 64
  // (thread-per-component kernel, at its threshold) and 65 (long-row kernel)
  const std::vector<int> WELL_PERFS = {100, 63, 64};
  // the same counts on other rows: equal block count, different row lengths
  const std::vector<int> MOVED_PERFS = {63, 64, 100};
  constexpr double TOL_CUSPARSE = 1e-13, TOL_HOST = 1e-12;

  struct bsr
  {
    int bs = 0, mb = 0, nnzb = 0;
    std::vector<index_t> rows_ptr, cols_ind, diag_ind;
    std::vector<double> values;
  };

  // Five-point grid plus one well row per entry of perfs, perforating that
  // many of the first cells (and the matching column entries); sorted
  // columns, random blocks.
  bsr make_matrix(int bs, std::mt19937 &gen, const std::vector<int> &perfs)
  {
    std::uniform_real_distribution<double> u(-1.0, 1.0);
    const int NB = N_CELLS + (int)perfs.size();
    std::vector<std::vector<int>> cols(NB);
    for (int c = 0; c < N_CELLS; c++)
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
    for (int k = 0; k < (int)perfs.size(); k++)
    {
      const int w = N_CELLS + k;
      cols[w].push_back(w);
      for (int c = 0; c < perfs[k]; c++)
      {
        cols[c].push_back(w);
        cols[w].push_back(c);
      }
    }
    bsr m;
    m.bs = bs;
    m.mb = NB;
    m.rows_ptr.assign(NB + 1, 0);
    for (int r = 0; r < NB; r++)
    {
      std::sort(cols[r].begin(), cols[r].end());
      m.rows_ptr[r + 1] = m.rows_ptr[r] + (index_t)cols[r].size();
      for (int c : cols[r])
      {
        if (c == r)
          m.diag_ind.push_back((index_t)m.cols_ind.size());
        m.cols_ind.push_back(c);
      }
    }
    m.nnzb = m.rows_ptr[NB];
    m.values.resize((size_t)m.nnzb * bs * bs);
    for (double &v : m.values)
      v = u(gen);
    return m;
  }

  // y = alpha * A * x + beta * v on the host.
  void reference(const bsr &m, double alpha, const std::vector<double> &x, double beta, const std::vector<double> &v,
    std::vector<double> &y)
  {
    const int bs = m.bs;
    y.assign((size_t)m.mb * bs, 0.0);
    for (int i = 0; i < m.mb; i++)
      for (int r = 0; r < bs; r++)
      {
        double acc = 0.0;
        for (index_t j = m.rows_ptr[i]; j < m.rows_ptr[i + 1]; j++)
          for (int c = 0; c < bs; c++)
            acc += m.values[(size_t)j * bs * bs + r * bs + c] * x[(size_t)m.cols_ind[j] * bs + c];
        y[(size_t)i * bs + r] = alpha * acc + beta * v[(size_t)i * bs + r];
      }
  }

  double rel_max_diff(const std::vector<double> &a, const std::vector<double> &b)
  {
    double d = 0, m = 0;
    for (size_t i = 0; i < a.size(); i++)
    {
      if (!std::isfinite(a[i]))
        return INFINITY;
      d = std::max(d, std::fabs(a[i] - b[i]));
      m = std::max(m, std::fabs(b[i]));
    }
    return d / std::max(m, 1e-300);
  }

  int report(const std::string &name, bool ok, const std::string &detail)
  {
    std::cout << "  [" << (ok ? "PASS" : "FAIL") << "] " << name << ": " << detail << std::endl;
    return ok ? 0 : 1;
  }

  std::string fmt(double rel, double tol)
  {
    char buf[64];
    snprintf(buf, sizeof(buf), "rel diff %.2e (tol %.0e)", rel, tol);
    return buf;
  }

  // Device vectors of one product: x (input), v (second operand), r (result).
  struct device_vectors
  {
    double *x = nullptr, *v = nullptr, *r = nullptr;
    size_t n = 0;
    bool init(const std::vector<double> &x_h, const std::vector<double> &v_h)
    {
      n = x_h.size();
      if (cudaMalloc((void **)&x, sizeof(double) * n) != cudaSuccess || cudaMalloc((void **)&v, sizeof(double) * n) != cudaSuccess ||
          cudaMalloc((void **)&r, sizeof(double) * n) != cudaSuccess)
        return false;
      cudaMemcpy(x, x_h.data(), sizeof(double) * n, cudaMemcpyHostToDevice);
      cudaMemcpy(v, v_h.data(), sizeof(double) * n, cudaMemcpyHostToDevice);
      return true;
    }
    void preset_r(const std::vector<double> &v_h) { cudaMemcpy(r, v_h.data(), sizeof(double) * n, cudaMemcpyHostToDevice); }
    bool fetch_r(std::vector<double> &out) const
    {
      out.resize(n);
      return cudaDeviceSynchronize() == cudaSuccess &&
             cudaMemcpy(out.data(), r, sizeof(double) * n, cudaMemcpyDeviceToHost) == cudaSuccess;
    }
    ~device_vectors()
    {
      cudaFree(x);
      cudaFree(v);
      cudaFree(r);
    }
  };

  // Host arrays of an initialised csr_matrix<N> of the same sizes.
  template <uint8_t N>
  void fill_host(const bsr &m, opendarts::linear_solvers::csr_matrix<N> &A)
  {
    std::copy(m.rows_ptr.begin(), m.rows_ptr.end(), A.rows_ptr.begin());
    std::copy(m.cols_ind.begin(), m.cols_ind.end(), A.cols_ind.begin());
    A.diag_ind.resize(m.mb);
    std::copy(m.diag_ind.begin(), m.diag_ind.end(), A.diag_ind.begin());
    std::copy(m.values.begin(), m.values.end(), A.values.begin());
  }

  template <uint8_t N>
  bool fill_csr(const bsr &m, opendarts::linear_solvers::csr_matrix<N> &A)
  {
    A.init(m.mb, m.mb, m.nnzb);
    fill_host(m, A);
    return A.init_device(m.mb, m.nnzb) == 0 && A.copy_struct_to_device() == 0 && A.copy_values_to_device() == 0;
  }

  // Host arrays of an initialised block_csr_matrix of the same sizes.
  void fill_host(const bsr &m, opendarts::linear_solvers::block_csr_matrix &B)
  {
    std::copy(m.rows_ptr.begin(), m.rows_ptr.end(), B.get_rows_ptr());
    std::copy(m.cols_ind.begin(), m.cols_ind.end(), B.get_cols_ind());
    std::copy(m.diag_ind.begin(), m.diag_ind.end(), B.get_diag_ind());
    std::copy(m.values.begin(), m.values.end(), B.get_values());
  }

  // Largest difference of the well rows' entries, per well, against a reference.
  std::string well_rows_tag(const bsr &m, int k)
  {
    const int len = m.rows_ptr[N_CELLS + k + 1] - m.rows_ptr[N_CELLS + k];
    return "well row " + std::to_string(k) + " (" + std::to_string(len) + " blocks, " +
        (len > opendarts::linear_solvers::gpu_spmv_custom::long_row_blocks ? "long-row" : "thread-per-component") +
        " kernel)";
  }

  double well_row_diff(const bsr &m, int k, const std::vector<double> &y, const std::vector<double> &y_ref)
  {
    double d = 0.0;
    for (int r = 0; r < m.bs; r++)
      d = std::max(d, std::fabs(y[(size_t)(N_CELLS + k) * m.bs + r] - y_ref[(size_t)(N_CELLS + k) * m.bs + r]));
    return d;
  }

  // The four entry points of one matrix object; results into out[0..3].
  template <uint8_t N>
  bool run_entry_points(opendarts::linear_solvers::csr_matrix<N> &A, device_vectors &d, const std::vector<double> &v_h,
    double alpha, double beta, std::vector<std::vector<double>> &out)
  {
    out.assign(4, {});
    cudaMemset(d.r, 0, sizeof(double) * d.n);
    if (A.matrix_vector_product_d0(d.x, d.r) || !d.fetch_r(out[0]))
      return false;
    d.preset_r(v_h);
    if (A.matrix_vector_product_d(d.x, d.r) || !d.fetch_r(out[1]))
      return false;
    d.preset_r(v_h);
    if (A.calc_lin_comb_d(alpha, d.x, beta, d.r) || !d.fetch_r(out[2]))
      return false;
    cudaMemset(d.r, 0, sizeof(double) * d.n);
    if (A.calc_lin_comb_d(alpha, beta, d.x, d.v, d.r) || !d.fetch_r(out[3]))
      return false;
    return true;
  }

  template <uint8_t N>
  int test_block_size(std::mt19937 &gen)
  {
    using namespace opendarts::linear_solvers;
    const bsr m = make_matrix(N, gen, WELL_PERFS);
    const bsr m2 = make_matrix(N, gen, MOVED_PERFS); // same sizes, perforations moved between the well rows
    const size_t n = (size_t)m.mb * N;
    std::uniform_real_distribution<double> u(-1.0, 1.0);
    std::vector<double> x(n), v(n);
    for (double &e : x)
      e = u(gen);
    for (double &e : v)
      e = u(gen);
    const double alpha = -1.0, beta = 1.0;
    const std::vector<double> zero(n, 0.0);
    std::vector<std::vector<double>> ref(4);
    reference(m, 1.0, x, 0.0, zero, ref[0]);
    reference(m, 1.0, x, 1.0, v, ref[1]);
    reference(m, alpha, x, beta, v, ref[2]);
    ref[3] = ref[2];
    std::vector<double> ref2;
    reference(m2, alpha, x, beta, v, ref2);
    const char *names[4] = {"r = A v", "r += A v", "r = alpha A v + beta r", "r = alpha A u + beta v (fused)"};
    const std::string tag = "N=" + std::to_string((int)N) + " ";

    int errors = 0;
    device_vectors d;
    csr_matrix<N> A_cus, A_cust;
    if (!d.init(x, v) || !fill_csr(m, A_cus) || !fill_csr(m, A_cust))
      return report(tag + "device setup", false, "allocation / copy failed");
    A_cust.set_spmv_kernel(spmv_kernel_t::custom);
    errors += report(tag + "kernel setting", A_cus.spmv_kernel() == spmv_kernel_t::cusparse &&
        A_cust.spmv_kernel() == spmv_kernel_t::custom, "default cusparse, set custom");

    // cuSPARSE bsrmv needs a block size above 1: the scalar case is checked against the host reference only.
    const bool with_cusparse = N > 1;
    std::vector<std::vector<double>> cus, cust;
    bool ok = run_entry_points(A_cust, d, v, alpha, beta, cust)
        && (!with_cusparse || run_entry_points(A_cus, d, v, alpha, beta, cus));
    if (!ok)
      return errors + report(tag + "csr_matrix products", false, "a product failed");
    for (int k = 0; k < 4; k++)
    {
      const double rh = rel_max_diff(cust[k], ref[k]);
      errors += report(tag + "csr_matrix " + names[k] + ", custom vs host", rh <= TOL_HOST, fmt(rh, TOL_HOST));
      if (!with_cusparse)
        continue;
      const double rc = rel_max_diff(cust[k], cus[k]), rch = rel_max_diff(cus[k], ref[k]);
      errors += report(tag + "csr_matrix " + names[k] + ", custom vs cuSPARSE", rc <= TOL_CUSPARSE, fmt(rc, TOL_CUSPARSE));
      errors += report(tag + "csr_matrix " + names[k] + ", cuSPARSE vs host", rch <= TOL_HOST, fmt(rch, TOL_HOST));
    }
    // each well row went through the kernel its length selects: its value is right
    for (int k = 0; k < (int)WELL_PERFS.size(); k++)
    {
      const double d_well = well_row_diff(m, k, cust[3], ref[3]);
      errors += report(tag + well_rows_tag(m, k), d_well <= 1e-12, "abs diff " + std::to_string(d_well));
    }
    // re-init: free_device() drops the structure cache, init_device() rebuilds it
    A_cust.free_device();
    if (!fill_csr(m, A_cust) || !run_entry_points(A_cust, d, v, alpha, beta, cust))
      errors += report(tag + "re-init", false, "init_device / product failed after free_device");
    else
    {
      const double tol = with_cusparse ? TOL_CUSPARSE : TOL_HOST;
      const double rc = with_cusparse ? rel_max_diff(cust[3], cus[3]) : rel_max_diff(cust[3], ref[3]);
      errors += report(tag + "re-init (free_device + init_device), fused product", rc <= tol, fmt(rc, tol));
    }
    // structure re-upload without free_device(): the same block count and
    // device buffers, the well rows cross the long-row threshold both ways
    if (m2.mb != m.mb || m2.nnzb != m.nnzb)
      errors += report(tag + "moved perforations", false, "the test matrices differ in size");
    else
    {
      fill_host(m2, A_cus);
      fill_host(m2, A_cust);
      std::vector<double> y_cus, y_cust;
      bool ok2 = A_cust.copy_struct_to_device() == 0 && A_cust.copy_values_to_device() == 0;
      if (with_cusparse)
      {
        ok2 = ok2 && A_cus.copy_struct_to_device() == 0 && A_cus.copy_values_to_device() == 0;
        cudaMemset(d.r, 0, sizeof(double) * n);
        ok2 = ok2 && A_cus.calc_lin_comb_d(alpha, beta, d.x, d.v, d.r) == 0 && d.fetch_r(y_cus);
      }
      cudaMemset(d.r, 0, sizeof(double) * n);
      ok2 = ok2 && A_cust.calc_lin_comb_d(alpha, beta, d.x, d.v, d.r) == 0 && d.fetch_r(y_cust);
      if (!ok2)
        errors += report(tag + "moved perforations (copy_struct_to_device)", false, "upload / product failed");
      else
      {
        const double rh = rel_max_diff(y_cust, ref2);
        if (with_cusparse)
        {
          const double rc = rel_max_diff(y_cust, y_cus);
          errors += report(tag + "csr_matrix moved perforations (copy_struct_to_device), custom vs cuSPARSE",
            rc <= TOL_CUSPARSE, fmt(rc, TOL_CUSPARSE));
        }
        errors += report(tag + "csr_matrix moved perforations (copy_struct_to_device), custom vs host", rh <= TOL_HOST,
          fmt(rh, TOL_HOST));
        for (int k = 0; k < (int)MOVED_PERFS.size(); k++)
        {
          const double d_well = well_row_diff(m2, k, y_cust, ref2);
          errors += report(tag + "moved " + well_rows_tag(m2, k), d_well <= 1e-12, "abs diff " + std::to_string(d_well));
        }
      }
    }
    A_cus.free_device();
    A_cust.free_device();

    // block_csr_matrix (the engine Jacobian) through gpu_bsr_spmv
    {
      block_csr_matrix B_cus, B_cust;
      for (block_csr_matrix *B : {&B_cus, &B_cust})
      {
        B->init(m.mb, m.mb, N, m.nnzb);
        fill_host(m, *B);
        B->sync_to_device();
      }
      B_cust.set_spmv_kernel(spmv_kernel_t::custom);
      std::vector<double> y_cus, y_cust, y0_cus, y0_cust;
      ok = true;
      if (with_cusparse)
      {
        cudaMemset(d.r, 0, sizeof(double) * n);
        ok = B_cus.calc_lin_comb_d(alpha, beta, d.x, d.v, d.r) == 0 && d.fetch_r(y_cus);
      }
      cudaMemset(d.r, 0, sizeof(double) * n);
      ok = ok && B_cust.calc_lin_comb_d(alpha, beta, d.x, d.v, d.r) == 0 && d.fetch_r(y_cust);
      if (with_cusparse)
        ok = ok && B_cus.matrix_vector_product_d0(d.x, d.r) == 0 && d.fetch_r(y0_cus);
      ok = ok && B_cust.matrix_vector_product_d0(d.x, d.r) == 0 && d.fetch_r(y0_cust);
      if (!ok)
        errors += report(tag + "block_csr_matrix products", false, "a product failed");
      else
      {
        const double rh = rel_max_diff(y_cust, ref[3]);
        errors += report(tag + "block_csr_matrix fused product, custom vs host", rh <= TOL_HOST, fmt(rh, TOL_HOST));
        if (with_cusparse)
        {
          const double rc = rel_max_diff(y_cust, y_cus), r0 = rel_max_diff(y0_cust, y0_cus);
          errors += report(tag + "block_csr_matrix fused product, custom vs cuSPARSE", rc <= TOL_CUSPARSE, fmt(rc, TOL_CUSPARSE));
          errors += report(tag + "block_csr_matrix r = A v, custom vs cuSPARSE", r0 <= TOL_CUSPARSE, fmt(r0, TOL_CUSPARSE));
        }
      }
      // structure re-upload through copy_struct_to_device(): the adapter's cache is invalidated
      if (ok && m2.mb == m.mb && m2.nnzb == m.nnzb)
      {
        fill_host(m2, B_cust);
        cudaMemset(d.r, 0, sizeof(double) * n);
        const bool ok2 = B_cust.copy_struct_to_device() == 0 && B_cust.copy_values_to_device() == 0 &&
            B_cust.calc_lin_comb_d(alpha, beta, d.x, d.v, d.r) == 0 && d.fetch_r(y_cust);
        const double rh = ok2 ? rel_max_diff(y_cust, ref2) : INFINITY;
        errors += report(tag + "block_csr_matrix moved perforations (copy_struct_to_device), custom vs host",
          ok2 && rh <= TOL_HOST, fmt(rh, TOL_HOST));
      }
    }
    return errors;
  }

  // Inner "solver" that only records the matrix it was initialised with.
  template <uint8_t N>
  class recording_inner : public opendarts::linear_solvers::linear_solver
  {
  public:
    int set_prec(opendarts::linear_solvers::linear_solver *) override { return 0; }
    int init(opendarts::linear_solvers::csr_matrix_base *A, index_t, mat_float) override
    {
      matrix = A;
      return 0;
    }
    int setup(opendarts::linear_solvers::csr_matrix_base *) override { return 0; }
    int solve(mat_float *, mat_float *) override { return 0; }
    int get_n_iters() override { return 0; }
    mat_float get_residual() override { return 0; }
    opendarts::linear_solvers::csr_matrix_base *matrix = nullptr;
  };

  // The wrappers copy the setting onto the matrices they hand to the inner chain.
  int test_propagation(std::mt19937 &gen)
  {
    using namespace opendarts::linear_solvers;
    constexpr uint8_t N = 5;
    static timer_node t_setup, t_solve;
    const bsr m = make_matrix(N, gen, WELL_PERFS);
    csr_matrix<N> A;
    if (!fill_csr(m, A))
      return report("propagation: device matrix", false, "init failed");
    A.set_spmv_kernel(spmv_kernel_t::custom);
    int errors = 0;
    {
      linsolv_block_row_perm<N> wrapper(/*on_device=*/true, std::vector<int>{4, 0, 1, 2, 3}, 0, std::vector<int>{WELL0});
      auto *inner = new recording_inner<N>();
      wrapper.set_prec(inner);
      wrapper.set_inner_owned(true);
      wrapper.init_timer_nodes(&t_setup, &t_solve);
      const bool ok = wrapper.init(&A, 1, 1e-10) == 0 && wrapper.permuted_matrix() &&
          inner->matrix == wrapper.permuted_matrix() && wrapper.permuted_matrix()->spmv_kernel() == spmv_kernel_t::custom;
      errors += report("linsolv_block_row_perm copies the kernel onto the permuted matrix", ok, ok ? "custom" : "not propagated");
      // re-init with an unchanged structure follows a changed setting
      A.set_spmv_kernel(spmv_kernel_t::cusparse);
      const bool ok2 = wrapper.init(&A, 1, 1e-10) == 0 && wrapper.permuted_matrix()->spmv_kernel() == spmv_kernel_t::cusparse;
      errors += report("linsolv_block_row_perm re-init follows the setting", ok2, ok2 ? "cusparse" : "stale");
      A.set_spmv_kernel(spmv_kernel_t::custom);
    }
    {
      linsolv_schur_elim<N, 1> wrapper(/*on_device=*/true, std::vector<int>{1}, std::vector<int>{1}, 0.0);
      auto *inner = new recording_inner<N - 1>();
      wrapper.set_prec(inner);
      wrapper.set_inner_owned(true);
      wrapper.init_timer_nodes(&t_setup, &t_solve);
      const bool ok = wrapper.init(&A, 1, 1e-10) == 0 && wrapper.reduced_matrix() &&
          inner->matrix == wrapper.reduced_matrix() && wrapper.reduced_matrix()->spmv_kernel() == spmv_kernel_t::custom;
      errors += report("linsolv_schur_elim copies the kernel onto the reduced matrix", ok, ok ? "custom" : "not propagated");
    }
    A.free_device();
    return errors;
  }

  // The kernels reach max_block_size(); the next size is reported unsupported
  // and nothing is launched (y keeps v).
  int test_dispatch_bounds(std::mt19937 &gen)
  {
    using opendarts::linear_solvers::gpu_spmv_custom;
    const int top = gpu_spmv_custom::max_block_size();
    int errors = 0;
    for (const int bs : {top, top + 1})
    {
      const bsr m = make_matrix(bs, gen, WELL_PERFS);
      const size_t n = (size_t)m.mb * bs;
      std::uniform_real_distribution<double> u(-1.0, 1.0);
      std::vector<double> x(n), v(n), y(n), y_ref;
      for (double &e : x)
        e = u(gen);
      for (double &e : v)
        e = u(gen);
      reference(m, -1.0, x, 1.0, v, y_ref);
      const std::vector<int> rows(m.rows_ptr.begin(), m.rows_ptr.end()), cols(m.cols_ind.begin(), m.cols_ind.end());
      int *rows_d = nullptr, *cols_d = nullptr;
      double *vals_d = nullptr, *x_d = nullptr, *y_d = nullptr;
      bool ok = cudaMalloc((void **)&rows_d, sizeof(int) * rows.size()) == cudaSuccess &&
                cudaMalloc((void **)&cols_d, sizeof(int) * cols.size()) == cudaSuccess &&
                cudaMalloc((void **)&vals_d, sizeof(double) * m.values.size()) == cudaSuccess &&
                cudaMalloc((void **)&x_d, sizeof(double) * n) == cudaSuccess &&
                cudaMalloc((void **)&y_d, sizeof(double) * n) == cudaSuccess &&
                cudaMemcpy(rows_d, rows.data(), sizeof(int) * rows.size(), cudaMemcpyHostToDevice) == cudaSuccess &&
                cudaMemcpy(cols_d, cols.data(), sizeof(int) * cols.size(), cudaMemcpyHostToDevice) == cudaSuccess &&
                cudaMemcpy(vals_d, m.values.data(), sizeof(double) * m.values.size(), cudaMemcpyHostToDevice) == cudaSuccess &&
                cudaMemcpy(x_d, x.data(), sizeof(double) * n, cudaMemcpyHostToDevice) == cudaSuccess &&
                cudaMemcpy(y_d, v.data(), sizeof(double) * n, cudaMemcpyHostToDevice) == cudaSuccess;
      int rc = -1;
      if (ok)
      {
        gpu_spmv_custom k;
        rc = k.bsrmv(bs, m.mb, m.nnzb, rows_d, cols_d, vals_d, -1.0, x_d, 1.0, y_d, y_d); // y = -A x + y, y = v
        ok = cudaDeviceSynchronize() == cudaSuccess &&
             cudaMemcpy(y.data(), y_d, sizeof(double) * n, cudaMemcpyDeviceToHost) == cudaSuccess;
      }
      for (void *p : {(void *)rows_d, (void *)cols_d, (void *)vals_d, (void *)x_d, (void *)y_d})
        cudaFree(p);
      if (bs == top)
      {
        const double rh = ok && rc == gpu_spmv_custom::ok ? rel_max_diff(y, y_ref) : INFINITY;
        errors += report("kernel at the largest block size " + std::to_string(bs), rh <= TOL_HOST, fmt(rh, TOL_HOST));
      }
      else
      {
        const bool untouched = ok && rel_max_diff(y, v) == 0.0;
        errors += report("block size " + std::to_string(bs) + " reported unsupported",
          rc == gpu_spmv_custom::unsupported && untouched, "return code " + std::to_string(rc));
      }
    }
    return errors;
  }

  // N = 1, 2, 5, 8 and NMAX, the block-size ceiling of the build; 8 only where
  // the solvers are built for it.
  template <int NMAX>
  int test_block_sizes(std::mt19937 &gen)
  {
    int errors = test_block_size<1>(gen);
    errors += test_block_size<2>(gen);
    errors += test_block_size<5>(gen);
    if constexpr (NMAX >= 8)
      errors += test_block_size<8>(gen);
    if constexpr (NMAX != 5 && NMAX != 8)
      errors += test_block_size<NMAX>(gen);
    return errors;
  }

  // A block size without a kernel instantiation runs cuSPARSE.
  int test_unsupported_block_size(std::mt19937 &gen)
  {
    using namespace opendarts::linear_solvers;
    const int bs = gpu_spmv_custom::max_block_size() + 1;
    const bsr m = make_matrix(bs, gen, WELL_PERFS);
    const size_t n = (size_t)m.mb * bs;
    std::uniform_real_distribution<double> u(-1.0, 1.0);
    std::vector<double> x(n), v(n), y, y_ref;
    for (double &e : x)
      e = u(gen);
    for (double &e : v)
      e = u(gen);
    reference(m, -1.0, x, 1.0, v, y_ref);
    device_vectors d;
    block_csr_matrix B;
    B.init(m.mb, m.mb, bs, m.nnzb);
    fill_host(m, B);
    B.sync_to_device();
    B.set_spmv_kernel(spmv_kernel_t::custom);
    if (!d.init(x, v))
      return report("unsupported block size", false, "allocation failed");
    cudaMemset(d.r, 0, sizeof(double) * n);
    const bool ok = B.calc_lin_comb_d(-1.0, 1.0, d.x, d.v, d.r) == 0 && d.fetch_r(y);
    const double rh = ok ? rel_max_diff(y, y_ref) : INFINITY;
    return report("block size " + std::to_string(bs) + " falls back to cuSPARSE", ok && rh <= TOL_HOST, fmt(rh, TOL_HOST));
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
    std::mt19937 gen(20261012u);
    int errors = 0;
    errors += test_block_sizes<opendarts::linear_solvers::linsolv_nmax>(gen);
    errors += test_propagation(gen);
    errors += test_dispatch_bounds(gen);
    errors += test_unsupported_block_size(gen);
    std::cout << "gpu_spmv_custom: " << (errors == 0 ? "all tests passed" : std::to_string(errors) + " test(s) FAILED")
              << std::endl;
    return errors == 0 ? 0 : 1;
  }
  std::cout << "cudaGetDeviceCount: " << cudaGetErrorString(status) << std::endl;
#endif
  std::cout << "gpu_spmv_custom: SKIP (CUDA device unavailable)" << std::endl;
  return 77;
}
