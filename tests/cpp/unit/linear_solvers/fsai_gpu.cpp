// Unit test of linsolv_fsai_gpu<N>, the block FSAI stage of the GPU CPR.
//
// A host reference of the same construction (static pattern of power p with
// hub exclusion, local dense systems, D_i = local Schur complement, identity
// fallbacks on rows over the cap / with a singular local system or D_i)
// computes x_ref = F_U D^-1 F_L r on a 2D five-point block matrix with one
// well row (the hub), and the device result must match it:
//   - pattern power 1 and 2, explicit and derived hub degree, N = 3 and N = 5
//   - diagonal-first block storage within the rows and a repeated init()
//   - value filter (small off-diagonal blocks enter the local systems as zero)
//   - exactly singular diagonal blocks (identity fallback rows, counted)
//   - a block-diagonal matrix, where the apply is the exact inverse.
// Without a CUDA device the test is skipped (exit 0), as the other GPU tests.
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
#include "linsolv_fsai_gpu.hpp"

using opendarts::config::index_t;
using opendarts::config::mat_float;

namespace
{
  // Host block-CSR matrix (N x N blocks, row-major within a block).
  struct host_bsr
  {
    int nb = 0;
    int N = 0;
    std::vector<int> rows_ptr, cols_ind;
    std::vector<double> values;
    int find(int r, int c) const
    {
      for (int k = rows_ptr[r]; k < rows_ptr[r + 1]; k++)
        if (cols_ind[k] == c)
          return k;
      return -1;
    }
    const double *block(int k) const { return values.data() + (size_t)k * N * N; }
  };

  // Deterministic uniform numbers in [-1, 1).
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

  // nx * ny cells with a five-point stencil plus one well row (index nx * ny)
  // perforating the n_perf first cells of the first column (x = 0). Random
  // blocks, diagonal blocks shifted to diagonal dominance (`shift` times the
  // number of blocks in the row). Sorted columns.
  host_bsr make_grid_matrix(int nx, int ny, int n_perf, int N, double shift, lcg &rng)
  {
    host_bsr A;
    A.N = N;
    const int n = nx * ny, well = n;
    A.nb = n + 1;
    std::vector<std::vector<int>> cols(A.nb);
    for (int c = 0; c < n; c++)
    {
      const int ix = c % nx, iy = c / nx;
      cols[c].push_back(c);
      if (ix > 0)
        cols[c].push_back(c - 1);
      if (ix < nx - 1)
        cols[c].push_back(c + 1);
      if (iy > 0)
        cols[c].push_back(c - nx);
      if (iy < ny - 1)
        cols[c].push_back(c + nx);
    }
    cols[well].push_back(well);
    for (int p = 0; p < n_perf; p++)
    {
      const int c = p * nx; // first column of the grid
      cols[c].push_back(well);
      cols[well].push_back(c);
    }
    A.rows_ptr.assign(A.nb + 1, 0);
    for (int r = 0; r < A.nb; r++)
    {
      std::sort(cols[r].begin(), cols[r].end());
      A.rows_ptr[r + 1] = A.rows_ptr[r] + (int)cols[r].size();
      for (int c : cols[r])
        A.cols_ind.push_back(c);
    }
    A.values.assign((size_t)A.cols_ind.size() * N * N, 0.0);
    for (int r = 0; r < A.nb; r++)
      for (int k = A.rows_ptr[r]; k < A.rows_ptr[r + 1]; k++)
      {
        double *b = A.values.data() + (size_t)k * N * N;
        for (int e = 0; e < N * N; e++)
          b[e] = rng();
        if (A.cols_ind[k] == r)
          for (int d = 0; d < N; d++)
            b[d * N + d] += shift * (A.rows_ptr[r + 1] - A.rows_ptr[r]);
      }
    return A;
  }

  // Dense LU with partial pivoting and the solver's rank test (pivot below
  // piv_rel times the maximum of the original column). Returns false when
  // singular. On success `a` holds L \ U and `piv` the row swaps.
  bool lu_factor(std::vector<double> &a, int m, std::vector<int> &piv, double piv_rel)
  {
    std::vector<double> colmax(m, 0.0);
    for (int c = 0; c < m; c++)
      for (int r = 0; r < m; r++)
        colmax[c] = std::max(colmax[c], std::fabs(a[r * m + c]));
    piv.assign(m, 0);
    for (int k = 0; k < m; k++)
    {
      int p = k;
      double pv = std::fabs(a[k * m + k]);
      for (int r = k + 1; r < m; r++)
        if (std::fabs(a[r * m + k]) > pv)
        {
          pv = std::fabs(a[r * m + k]);
          p = r;
        }
      if (!(pv > piv_rel * colmax[k]) || !std::isfinite(pv))
        return false;
      piv[k] = p;
      if (p != k)
        for (int c = 0; c < m; c++)
          std::swap(a[k * m + c], a[p * m + c]);
      for (int r = k + 1; r < m; r++)
        a[r * m + k] /= a[k * m + k];
      for (int r = k + 1; r < m; r++)
        for (int c = k + 1; c < m; c++)
          a[r * m + c] -= a[r * m + k] * a[k * m + c];
    }
    return true;
  }

  // X = A^-1 B for an m x nrhs right-hand side (row-major), A given as L \ U.
  void lu_solve(const std::vector<double> &lu, int m, const std::vector<int> &piv, std::vector<double> &b, int nrhs)
  {
    for (int k = 0; k < m; k++)
      if (piv[k] != k)
        for (int c = 0; c < nrhs; c++)
          std::swap(b[k * nrhs + c], b[piv[k] * nrhs + c]);
    for (int k = 0; k < m; k++)
      for (int r = k + 1; r < m; r++)
        for (int c = 0; c < nrhs; c++)
          b[r * nrhs + c] -= lu[r * m + k] * b[k * nrhs + c];
    for (int k = m - 1; k >= 0; k--)
    {
      for (int c = 0; c < nrhs; c++)
        b[k * nrhs + c] /= lu[k * m + k];
      for (int r = 0; r < k; r++)
        for (int c = 0; c < nrhs; c++)
          b[r * nrhs + c] -= lu[r * m + k] * b[k * nrhs + c];
    }
  }

  // Gauss-Jordan inverse with the solver's rank and condition tests.
  bool invert_small(std::vector<double> d, int N, std::vector<double> &inv, double piv_rel, double cond_max)
  {
    inv.assign(N * N, 0.0);
    for (int i = 0; i < N; i++)
      inv[i * N + i] = 1.0;
    std::vector<double> colmax(N, 0.0);
    double dmax = 0;
    for (int c = 0; c < N; c++)
      for (int r = 0; r < N; r++)
      {
        colmax[c] = std::max(colmax[c], std::fabs(d[r * N + c]));
        dmax = std::max(dmax, colmax[c]);
      }
    if (!std::isfinite(dmax))
      return false;
    for (int col = 0; col < N; col++)
    {
      int p = col;
      double pv = std::fabs(d[col * N + col]);
      for (int r = col + 1; r < N; r++)
        if (std::fabs(d[r * N + col]) > pv)
        {
          pv = std::fabs(d[r * N + col]);
          p = r;
        }
      if (!(pv > piv_rel * colmax[col]) || !std::isfinite(pv))
        return false;
      if (p != col)
        for (int c = 0; c < N; c++)
        {
          std::swap(d[col * N + c], d[p * N + c]);
          std::swap(inv[col * N + c], inv[p * N + c]);
        }
      const double ip = 1.0 / d[col * N + col];
      for (int c = 0; c < N; c++)
      {
        d[col * N + c] *= ip;
        inv[col * N + c] *= ip;
      }
      for (int r = 0; r < N; r++)
      {
        if (r == col)
          continue;
        const double f = d[r * N + col];
        if (f != 0)
          for (int c = 0; c < N; c++)
          {
            d[r * N + c] -= f * d[col * N + c];
            inv[r * N + c] -= f * inv[col * N + c];
          }
      }
    }
    double im = 0;
    for (double v : inv)
      im = std::max(im, std::fabs(v));
    return std::isfinite(im) && im * dmax <= cond_max;
  }

  struct ref_result
  {
    std::vector<double> x;
    std::vector<int> fallback_rows; // rows over the cap (identity, structural)
    int n_numerical = 0;            // rows with a singular local system or D_i
    int hub_degree = 0;
    int cap = 0;
  };

  // Host reference of the FSAI apply x = F_U D^-1 F_L r.
  ref_result fsai_reference(const host_bsr &A, int power, int hub_degree_in, double filter, const std::vector<double> &r)
  {
    const int N = A.N, nb = A.nb, NN = N * N;
    const double piv_rel = 1e-13, cond_max = 1e15;
    ref_result out;

    // symmetrised 1-hop pattern (self included), sorted
    std::vector<std::vector<int>> p1(nb);
    for (int i = 0; i < nb; i++)
    {
      p1[i].push_back(i);
      for (int k = A.rows_ptr[i]; k < A.rows_ptr[i + 1]; k++)
        if (A.cols_ind[k] != i)
        {
          p1[i].push_back(A.cols_ind[k]);
          p1[A.cols_ind[k]].push_back(i);
        }
    }
    for (auto &row : p1)
    {
      std::sort(row.begin(), row.end());
      row.erase(std::unique(row.begin(), row.end()), row.end());
    }
    std::vector<int> deg(nb);
    for (int i = 0; i < nb; i++)
      deg[i] = (int)p1[i].size() - 1;
    int hub_degree = hub_degree_in;
    if (hub_degree <= 0)
    {
      std::vector<int> d(deg);
      const size_t q = (size_t)(nb - 1) * 95 / 100;
      std::nth_element(d.begin(), d.begin() + q, d.end());
      hub_degree = std::max(2 * d[q], d[q] + 4);
    }
    out.hub_degree = hub_degree;
    std::vector<char> hub(nb, 0);
    for (int i = 0; i < nb; i++)
      hub[i] = deg[i] > hub_degree;

    // pattern power through non-hub intermediate rows
    std::vector<std::vector<int>> pp(p1);
    for (int hop = 1; hop < power; hop++)
    {
      std::vector<std::vector<int>> next(nb);
      for (int i = 0; i < nb; i++)
      {
        next[i] = pp[i];
        for (int k : pp[i])
          if (!hub[k])
            next[i].insert(next[i].end(), p1[k].begin(), p1[k].end());
        std::sort(next[i].begin(), next[i].end());
        next[i].erase(std::unique(next[i].begin(), next[i].end()), next[i].end());
      }
      pp.swap(next);
    }
    // lower sets and the cap: largest |S_i| of a non-hub row
    std::vector<std::vector<int>> S(nb);
    int cap = 0;
    for (int i = 0; i < nb; i++)
    {
      for (int j : pp[i])
        if (j < i)
          S[i].push_back(j);
      if (!hub[i])
        cap = std::max(cap, (int)S[i].size());
    }
    out.cap = cap;
    for (int i = 0; i < nb; i++)
      if ((int)S[i].size() > cap)
      {
        out.fallback_rows.push_back(i);
        S[i].clear();
      }

    // value filter metric
    std::vector<double> dn(nb, 0.0);
    for (int i = 0; i < nb; i++)
    {
      const double *b = A.block(A.find(i, i));
      double s = 0;
      for (int e = 0; e < NN; e++)
        s += b[e] * b[e];
      dn[i] = std::sqrt(s);
    }
    auto gather = [&](int row, int col, std::vector<double> &blk) -> void
    {
      blk.assign(NN, 0.0);
      const int k = A.find(row, col);
      if (k < 0)
        return;
      const double *b = A.block(k);
      if (filter > 0 && row != col)
      {
        double s = 0;
        for (int e = 0; e < NN; e++)
          s += b[e] * b[e];
        if (std::sqrt(s) < filter * std::sqrt(dn[row] * dn[col]))
          return;
      }
      for (int e = 0; e < NN; e++)
        blk[e] = b[e];
    };

    // factors: row i of D^-1 F_L (blocks over S_i, then the diagonal D_i^-1),
    // column i of F_U (blocks over S_i)
    std::vector<std::vector<double>> fl(nb), fu(nb), dinv(nb);
    std::vector<double> blk;
    for (int i = 0; i < nb; i++)
    {
      const int s = (int)S[i].size(), m = s * N;
      int status = 0;
      std::vector<double> G; // -A[i,S] A[S,S]^-1, N x m
      std::vector<double> Z; // -A[S,S]^-1 A[S,i], m x N
      if (s > 0)
      {
        std::vector<double> aloc((size_t)m * m, 0.0), ais((size_t)N * m, 0.0), asi((size_t)m * N, 0.0);
        for (int a = 0; a < s; a++)
        {
          for (int b = 0; b < s; b++)
          {
            gather(S[i][a], S[i][b], blk);
            for (int rr = 0; rr < N; rr++)
              for (int cc = 0; cc < N; cc++)
                aloc[(size_t)(a * N + rr) * m + b * N + cc] = blk[rr * N + cc];
          }
          gather(i, S[i][a], blk);
          for (int rr = 0; rr < N; rr++)
            for (int cc = 0; cc < N; cc++)
              ais[(size_t)rr * m + a * N + cc] = blk[rr * N + cc];
          gather(S[i][a], i, blk);
          for (int rr = 0; rr < N; rr++)
            for (int cc = 0; cc < N; cc++)
              asi[(size_t)(a * N + rr) * N + cc] = blk[rr * N + cc];
        }
        std::vector<int> piv;
        std::vector<double> lu(aloc);
        if (!lu_factor(lu, m, piv, piv_rel))
          status = 1;
        else
        {
          // Z = -A[S,S]^-1 A[S,i]
          Z = asi;
          for (double &v : Z)
            v = -v;
          lu_solve(lu, m, piv, Z, N);
          // G^T = -A[S,S]^-T A[i,S]^T
          std::vector<double> gt((size_t)m * N);
          for (int rr = 0; rr < N; rr++)
            for (int c = 0; c < m; c++)
              gt[(size_t)c * N + rr] = -ais[(size_t)rr * m + c];
          std::vector<double> lut((size_t)m * m);
          for (int a = 0; a < m; a++)
            for (int b = 0; b < m; b++)
              lut[(size_t)a * m + b] = aloc[(size_t)b * m + a];
          std::vector<int> pivt;
          lu_factor(lut, m, pivt, 0.0);
          lu_solve(lut, m, pivt, gt, N);
          G.assign((size_t)N * m, 0.0);
          for (int rr = 0; rr < N; rr++)
            for (int c = 0; c < m; c++)
              G[(size_t)rr * m + c] = gt[(size_t)c * N + rr];
          for (double v : Z)
            if (!std::isfinite(v))
              status = 1;
          for (double v : G)
            if (!std::isfinite(v))
              status = 1;
        }
      }
      // D_i = A_ii + A[i,S] Z (A_ii alone without a local system)
      std::vector<double> D(NN);
      {
        const double *aii = A.block(A.find(i, i));
        for (int e = 0; e < NN; e++)
          D[e] = aii[e];
        if (s > 0 && status == 0)
        {
          std::vector<double> ais_blk;
          for (int b = 0; b < s; b++)
          {
            gather(i, S[i][b], ais_blk);
            for (int rr = 0; rr < N; rr++)
              for (int cc = 0; cc < N; cc++)
              {
                double acc = 0;
                for (int cp = 0; cp < N; cp++)
                  acc += ais_blk[rr * N + cp] * Z[(size_t)(b * N + cp) * N + cc];
                D[rr * N + cc] += acc;
              }
          }
        }
      }
      if (!invert_small(D, N, dinv[i], piv_rel, cond_max))
      {
        dinv[i].assign(NN, 0.0);
        for (int d = 0; d < N; d++)
          dinv[i][d * N + d] = 1.0;
        status = 2;
      }
      fl[i].assign((size_t)s * NN, 0.0);
      fu[i].assign((size_t)s * NN, 0.0);
      if (s > 0 && status == 0)
      {
        for (int a = 0; a < s; a++)
          for (int rr = 0; rr < N; rr++)
            for (int cp = 0; cp < N; cp++)
            {
              double acc = 0;
              for (int k = 0; k < N; k++)
                acc += dinv[i][rr * N + k] * G[(size_t)k * m + a * N + cp];
              fl[i][(size_t)a * NN + rr * N + cp] = acc;
              fu[i][(size_t)a * NN + rr * N + cp] = Z[(size_t)(a * N + rr) * N + cp];
            }
      }
      if (status)
        out.n_numerical++;
    }

    // t = D^-1 F_L r ; x = F_U t
    std::vector<double> t((size_t)nb * N, 0.0);
    for (int i = 0; i < nb; i++)
    {
      for (int rr = 0; rr < N; rr++)
      {
        double acc = 0;
        for (int k = 0; k < N; k++)
          acc += dinv[i][rr * N + k] * r[(size_t)i * N + k];
        for (int a = 0; a < (int)S[i].size(); a++)
          for (int k = 0; k < N; k++)
            acc += fl[i][(size_t)a * NN + rr * N + k] * r[(size_t)S[i][a] * N + k];
        t[(size_t)i * N + rr] = acc;
      }
    }
    out.x = t;
    for (int i = 0; i < nb; i++)
      for (int a = 0; a < (int)S[i].size(); a++)
        for (int rr = 0; rr < N; rr++)
        {
          double acc = 0;
          for (int k = 0; k < N; k++)
            acc += fu[i][(size_t)a * NN + rr * N + k] * t[(size_t)i * N + k];
          out.x[(size_t)S[i][a] * N + rr] += acc;
        }
    return out;
  }

  bool check_cuda(cudaError_t e, const char *what)
  {
    if (e == cudaSuccess)
      return true;
    std::cout << "  CUDA error in " << what << ": " << cudaGetErrorString(e) << std::endl;
    return false;
  }

  // Device apply of linsolv_fsai_gpu<N> on A (optionally stored diagonal-first
  // within each row, optionally init() twice); returns false on a solver error.
  template <uint8_t N>
  bool fsai_device(const host_bsr &A, int power, double filter, int hub_degree, bool diag_first, bool reinit,
    const std::vector<double> &r, std::vector<double> &x, int &n_structural, int &n_numerical, std::vector<int> &fallback)
  {
    const int nb = A.nb, nnzb = (int)A.cols_ind.size();
    opendarts::linear_solvers::csr_matrix<N> M;
    M.init(nb, nb, nnzb);
    M.rows_ptr.assign(A.rows_ptr.begin(), A.rows_ptr.end());
    for (int i = 0; i < nb; i++)
    {
      std::vector<int> order;
      for (int k = A.rows_ptr[i]; k < A.rows_ptr[i + 1]; k++)
        order.push_back(k);
      if (diag_first)
        std::stable_partition(order.begin(), order.end(), [&](int k) { return A.cols_ind[k] == i; });
      int pos = A.rows_ptr[i];
      for (int k : order)
      {
        M.cols_ind[pos] = A.cols_ind[k];
        if (A.cols_ind[k] == i)
          M.diag_ind[i] = pos;
        std::copy(A.block(k), A.block(k) + N * N, M.values.begin() + (size_t)pos * N * N);
        pos++;
      }
    }
    if (M.init_device(nb, nnzb) || M.copy_struct_to_device() || M.copy_values_to_device())
    {
      std::cout << "  device matrix init failed" << std::endl;
      return false;
    }
    mat_float *B_d = nullptr, *X_d = nullptr;
    const size_t bytes = sizeof(mat_float) * r.size();
    if (!check_cuda(cudaMalloc((void **)&B_d, bytes), "cudaMalloc") || !check_cuda(cudaMalloc((void **)&X_d, bytes), "cudaMalloc"))
      return false;
    cudaMemcpy(B_d, r.data(), bytes, cudaMemcpyHostToDevice);
    cudaMemset(X_d, 0, bytes);

    opendarts::linear_solvers::linsolv_fsai_gpu<N> P(power, filter, hub_degree);
    bool ok = P.init(&M, 1, 0.0) == 0;
    if (ok && reinit)
      ok = P.init(&M, 1, 0.0) == 0;
    ok = ok && P.setup(&M) == 0 && P.solve(B_d, X_d) == 0;
    ok = ok && check_cuda(cudaDeviceSynchronize(), "solve");
    x.resize(r.size());
    cudaMemcpy(x.data(), X_d, bytes, cudaMemcpyDeviceToHost);
    n_structural = P.n_fallback_structural();
    n_numerical = P.n_fallback_numerical();
    fallback.assign(P.fallback_rows().begin(), P.fallback_rows().end());
    cudaFree(B_d);
    cudaFree(X_d);
    return ok;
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

  int report(const std::string &name, bool ok, const std::string &detail)
  {
    std::cout << "  [" << (ok ? "PASS" : "FAIL") << "] " << name << ": " << detail << std::endl;
    return ok ? 0 : 1;
  }

  // Device vs host reference on one matrix / parameter set.
  template <uint8_t N>
  int compare_case(const std::string &name, const host_bsr &A, int power, double filter, int hub_degree,
    bool diag_first, bool reinit, double tol, lcg &rng)
  {
    std::vector<double> r((size_t)A.nb * N);
    for (double &v : r)
      v = rng();
    const ref_result ref = fsai_reference(A, power, hub_degree, filter, r);
    std::vector<double> x;
    int n_structural = -1, n_numerical = -1;
    std::vector<int> fallback;
    if (!fsai_device<N>(A, power, filter, hub_degree, diag_first, reinit, r, x, n_structural, n_numerical, fallback))
      return report(name, false, "solver error");
    const double rel = rel_max_diff(x, ref.x);
    std::vector<int> fb_ref(ref.fallback_rows), fb_gpu(fallback);
    std::sort(fb_ref.begin(), fb_ref.end());
    std::sort(fb_gpu.begin(), fb_gpu.end());
    const bool ok = rel <= tol && fb_ref == fb_gpu && n_structural == (int)fb_ref.size()
      && n_numerical == ref.n_numerical;
    char buf[256];
    snprintf(buf, sizeof(buf), "N=%d p=%d hub>%d cap %d: rel diff %.2e (tol %.0e), structural fallback %d/%d, numerical %d/%d",
      (int)N, power, ref.hub_degree, ref.cap, rel, tol, n_structural, (int)fb_ref.size(), n_numerical, ref.n_numerical);
    return report(name, ok, buf);
  }

  template <uint8_t N>
  int run_all(lcg &rng)
  {
    int errors = 0;
    const int nx = 12, ny = 12, n_perf = 12;
    const host_bsr A = make_grid_matrix(nx, ny, n_perf, N, 4.0, rng);
    // the well (degree 12) is the only hub: derived threshold max(2 p95, p95 + 4) = 8
    errors += compare_case<N>("five-point + well, p=1, derived hub", A, 1, 0.0, 0, false, false, 1e-11, rng);
    errors += compare_case<N>("five-point + well, p=2, derived hub", A, 2, 0.0, 0, false, false, 1e-11, rng);
    errors += compare_case<N>("five-point + well, p=2, hub degree 8", A, 2, 0.0, 8, false, false, 1e-11, rng);
    errors += compare_case<N>("five-point + well, p=1, diagonal-first storage, re-init", A, 1, 0.0, 0, true, true, 1e-11, rng);
    errors += compare_case<N>("five-point + well, p=2, diagonal-first storage, re-init", A, 2, 0.0, 0, true, true, 1e-11, rng);

    // value filter: every other x-neighbour block scaled down so that it drops
    // out of the local systems at filter 1e-2
    {
      host_bsr Af(A);
      for (int i = 0; i < nx * ny; i += 2)
      {
        if ((i + 1) % nx == 0)
          continue; // no east neighbour
        const int k = Af.find(i, i + 1);
        for (int e = 0; e < N * N; e++)
          Af.values[(size_t)k * N * N + e] *= 1e-4;
      }
      errors += compare_case<N>("value filter 1e-2, p=1", Af, 1, 1e-2, 0, false, false, 1e-11, rng);
      errors += compare_case<N>("value filter 1e-2, p=2", Af, 2, 1e-2, 0, false, false, 1e-11, rng);
    }

    // exactly singular diagonal blocks: rows whose local system contains one
    // fall back to identity; row 0 has no local system and a zero D_0
    {
      host_bsr As(A);
      for (int j : {0, 3 * nx + 5, 7 * nx + 8})
      {
        const int k = As.find(j, j);
        for (int e = 0; e < N * N; e++)
          As.values[(size_t)k * N * N + e] = 0.0;
      }
      errors += compare_case<N>("singular diagonal blocks, p=1", As, 1, 0.0, 0, false, false, 1e-9, rng);
    }

    // block-diagonal matrix: the apply is the exact inverse
    {
      host_bsr Ad;
      Ad.N = N;
      Ad.nb = 40;
      Ad.rows_ptr.resize(Ad.nb + 1);
      for (int i = 0; i <= Ad.nb; i++)
        Ad.rows_ptr[i] = i;
      for (int i = 0; i < Ad.nb; i++)
        Ad.cols_ind.push_back(i);
      Ad.values.resize((size_t)Ad.nb * N * N);
      for (size_t k = 0; k < Ad.values.size(); k++)
        Ad.values[k] = rng() + ((k % (N * N)) % (N + 1) == 0 ? 3.0 : 0.0);
      std::vector<double> r((size_t)Ad.nb * N), x;
      for (double &v : r)
        v = rng();
      int n_structural = -1, n_numerical = -1;
      std::vector<int> fallback;
      bool ok = fsai_device<N>(Ad, 1, 0.0, 0, false, false, r, x, n_structural, n_numerical, fallback);
      double res = 0, nrm = 0;
      for (int i = 0; i < Ad.nb && ok; i++)
        for (int rr = 0; rr < N; rr++)
        {
          double acc = 0;
          for (int c = 0; c < N; c++)
            acc += Ad.values[(size_t)i * N * N + rr * N + c] * x[(size_t)i * N + c];
          res = std::max(res, std::fabs(acc - r[(size_t)i * N + rr]));
          nrm = std::max(nrm, std::fabs(r[(size_t)i * N + rr]));
        }
      char buf[128];
      snprintf(buf, sizeof(buf), "N=%d: |A x - r| / |r| = %.2e, fallbacks %d + %d", (int)N, res / nrm, n_structural, n_numerical);
      errors += report("block-diagonal matrix = exact inverse", ok && res / nrm <= 1e-12 && n_structural == 0 && n_numerical == 0, buf);
    }
    return errors;
  }
} // namespace
#endif // WITH_GPU

int main()
{
#ifdef WITH_GPU
  int devices = 0;
  if (cudaGetDeviceCount(&devices) == cudaSuccess && devices > 0)
  {
    lcg rng(20261012ULL);
    int errors = 0;
    errors += run_all<3>(rng);
    errors += run_all<5>(rng);
    std::cout << "linsolv_fsai_gpu: " << (errors == 0 ? "all tests passed" : std::to_string(errors) + " test(s) FAILED")
              << std::endl;
    return errors == 0 ? 0 : 1;
  }
#endif
  std::cout << "linsolv_fsai_gpu: SKIP (CUDA device unavailable)" << std::endl;
  return 0;
}
