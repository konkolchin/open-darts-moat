// Unit test of linsolv_pattern_reduce on a block grid whose matrix couples every cell to its four neighbours,
// to its second neighbours along the axes and to its diagonal neighbours (the graph of a second-order
// reconstruction on the five-point connection graph P), plus one block three cells away:
//   1. the collapsed copy has the structure of P; every block equals the block of the matrix plus the shares of
//      the collapsed blocks, computed independently here (one common neighbour for a second neighbour, two for
//      a diagonal one, none -- the diagonal block -- for the distant one), and every block row keeps its sum;
//   2. with a second chain a matrix with nonzero blocks outside P is set up on that chain as it is, and a
//      matrix without them on the chain of the copy, which then equals the matrix on P;
//   3. (GPU builds with a device) the device copy equals the host one; a GPU build without a usable device
//      runs the host checks only and exits with 77, which ctest reports as skipped.

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <map>
#include <random>
#include <utility>
#include <vector>

#include "csr_matrix.hpp"
#include "linsolv_pattern_reduce.hpp"
#ifdef WITH_GPU
#include <cuda_runtime_api.h>
#endif

using opendarts::config::index_t;
using opendarts::config::mat_float;
using opendarts::linear_solvers::csr_matrix;
using opendarts::linear_solvers::csr_matrix_base;

namespace
{
  constexpr uint8_t N = 2;
  constexpr int NN = N * N;
  using block_map = std::map<std::pair<index_t, index_t>, std::vector<mat_float>>;

  // Records the matrix of the last setup() and the full matrix it was told about.
  class recorder : public opendarts::linear_solvers::linsolv_iface
  {
  public:
    int set_prec(opendarts::linear_solvers::linsolv_iface *) override { return 0; }
    int init(csr_matrix_base *, index_t, mat_float) override { return 0; }
    int setup(csr_matrix_base *A) override
    {
      matrix = A;
      ++n_setups;
      return 0;
    }
    int solve(mat_float *, mat_float *) override { return 0; }
    void set_reference_matrix(csr_matrix_base *A) override { reference = A; }
    int get_n_iters() override { return 0; }
    mat_float get_residual() override { return 0; }

    csr_matrix_base *matrix = nullptr, *reference = nullptr;
    int n_setups = 0;
  };

  struct grid
  {
    index_t nx, ny;
    index_t cell(index_t i, index_t j) const { return i + nx * j; }
    bool inside(index_t i, index_t j) const { return i >= 0 && i < nx && j >= 0 && j < ny; }
  };

  // blocks of the matrix and the pattern P (block CSR, ascending columns)
  void build(const grid &g, block_map &blocks, std::vector<index_t> &p_rows, std::vector<index_t> &p_cols)
  {
    std::mt19937 gen(11);
    std::uniform_real_distribution<mat_float> value(-1.0, 1.0);
    static const int offsets[][2] = {{0, 0}, {1, 0}, {-1, 0}, {0, 1}, {0, -1}, {2, 0}, {-2, 0}, {0, 2}, {0, -2},
                                     {1, 1}, {1, -1}, {-1, 1}, {-1, -1}, {3, 0}};
    p_rows.assign(1, 0);
    for (index_t j = 0; j < g.ny; ++j)
      for (index_t i = 0; i < g.nx; ++i)
      {
        std::vector<index_t> row;
        for (int o = 0; o < 14; ++o)
        {
          const index_t ii = i + offsets[o][0], jj = j + offsets[o][1];
          if (!g.inside(ii, jj) || (o == 13 && (i != 1 || j != 2)))
            continue;
          std::vector<mat_float> block(NN);
          for (mat_float &v : block)
            v = value(gen) + (o == 0 ? 8.0 : 0.0);
          blocks[{g.cell(i, j), g.cell(ii, jj)}] = block;
          if (o < 5)
            row.push_back(g.cell(ii, jj));
        }
        std::sort(row.begin(), row.end());
        p_cols.insert(p_cols.end(), row.begin(), row.end());
        p_rows.push_back((index_t)p_cols.size());
      }
  }

  void to_matrix(const block_map &blocks, index_t n_rows, csr_matrix<N> &A)
  {
    A.init(n_rows, n_rows, (index_t)blocks.size());
    A.diag_ind.resize(n_rows);
    index_t e = 0;
    A.rows_ptr[0] = 0;
    for (const auto &b : blocks) // ordered by (row, column)
    {
      A.cols_ind[e] = b.first.second;
      if (b.first.first == b.first.second)
        A.diag_ind[b.first.first] = e;
      std::copy(b.second.begin(), b.second.end(), A.values.begin() + (size_t)e * NN);
      A.rows_ptr[b.first.first + 1] = ++e;
    }
  }

  // the copy a row path lumping of `blocks` onto P gives
  block_map collapse(const block_map &blocks, const std::vector<index_t> &p_rows, const std::vector<index_t> &p_cols)
  {
    auto in_p = [&](index_t i, index_t k)
    {
      return std::binary_search(p_cols.begin() + p_rows[i], p_cols.begin() + p_rows[i + 1], k);
    };
    block_map out;
    for (size_t i = 0; i + 1 < p_rows.size(); ++i)
      for (index_t q = p_rows[i]; q < p_rows[i + 1]; ++q)
        out[{(index_t)i, p_cols[q]}].assign(NN, 0.0);
    for (const auto &b : blocks)
    {
      const index_t i = b.first.first, k = b.first.second;
      std::vector<index_t> targets;
      if (in_p(i, k))
        targets.push_back(k);
      else
        for (index_t q = p_rows[i]; q < p_rows[i + 1]; ++q)
          if (p_cols[q] != i && in_p(p_cols[q], k))
            targets.push_back(p_cols[q]);
      if (targets.empty())
        targets.push_back(i);
      for (index_t j : targets)
        for (int rc = 0; rc < NN; ++rc)
          out[{i, j}][rc] += b.second[rc] / (mat_float)targets.size();
    }
    return out;
  }

  // largest difference between the values of a matrix with the structure of P and the expected blocks
  mat_float difference(const mat_float *values, const std::vector<index_t> &p_rows, const std::vector<index_t> &p_cols,
      const block_map &expected)
  {
    mat_float worst = 0;
    for (size_t i = 0; i + 1 < p_rows.size(); ++i)
      for (index_t q = p_rows[i]; q < p_rows[i + 1]; ++q)
        for (int rc = 0; rc < NN; ++rc)
          worst = std::max(worst, std::fabs(values[(size_t)q * NN + rc] - expected.at({(index_t)i, p_cols[q]})[rc]));
    return worst;
  }

  int check(bool ok, const char *what)
  {
    printf("  %s: %s\n", ok ? "ok" : "FAIL", what);
    return ok ? 0 : 1;
  }
} // namespace

int main()
{
  const grid g{7, 6};
  const index_t n_rows = g.nx * g.ny;
  block_map blocks;
  std::vector<index_t> p_rows, p_cols;
  build(g, blocks, p_rows, p_cols);
  csr_matrix<N> A;
  to_matrix(blocks, n_rows, A);
  const block_map expected = collapse(blocks, p_rows, p_cols);
  int err = 0;

  // 1. the collapsed copy
  {
    recorder inner;
    opendarts::linear_solvers::linsolv_pattern_reduce<N> reduce(false, p_rows, p_cols);
    reduce.set_prec(&inner);
    err += check(reduce.init(&A, 1, 0) == 0 && reduce.setup(&A) == 0, "init and setup");
    const csr_matrix<N> *copy = reduce.reduced_matrix();
    err += check(inner.matrix == copy && inner.reference == &A, "the inner chain gets the copy and is told the matrix");
    err += check(copy->rows_ptr == p_rows && std::equal(p_cols.begin(), p_cols.end(), copy->cols_ind.begin()),
        "the copy has the structure of the pattern");
    err += check(reduce.n_outside() == (index_t)(blocks.size() - p_cols.size()) && reduce.n_without_path() == 1,
        "counts of the collapsed blocks");
    err += check(difference(copy->values.data(), p_rows, p_cols, expected) < 1e-13, "values of the copy");
    mat_float worst = 0;
    for (index_t i = 0; i < n_rows; ++i)
      for (int rc = 0; rc < NN; ++rc)
      {
        mat_float sum = 0;
        for (index_t e = A.rows_ptr[i]; e < A.rows_ptr[i + 1]; ++e)
          sum += A.values[(size_t)e * NN + rc];
        for (index_t q = p_rows[i]; q < p_rows[i + 1]; ++q)
          sum -= copy->values[(size_t)q * NN + rc];
        worst = std::max(worst, std::fabs(sum));
      }
    err += check(worst < 1e-12, "block row sums are kept");
  }

  // 2. choice between the chain of the copy and the chain of the matrix
  {
    recorder inner, full;
    opendarts::linear_solvers::linsolv_pattern_reduce<N> reduce(false, p_rows, p_cols);
    reduce.set_prec(&inner);
    reduce.set_full_prec(&full);
    err += check(reduce.init(&A, 1, 0) == 0 && reduce.setup(&A) == 0, "init and setup with a second chain");
    err += check(full.matrix == &A && full.n_setups == 1 && inner.n_setups == 0 && !reduce.reduced_active(),
        "a matrix with blocks outside the pattern goes to the second chain");
    block_map confined = blocks;
    for (auto &b : confined)
      if (!std::binary_search(p_cols.begin() + p_rows[b.first.first], p_cols.begin() + p_rows[b.first.first + 1],
              b.first.second))
        b.second.assign(NN, 0.0);
    csr_matrix<N> B;
    to_matrix(confined, n_rows, B);
    std::copy(B.values.begin(), B.values.end(), A.values.begin());
    err += check(reduce.setup(&A) == 0 && inner.n_setups == 1 && full.n_setups == 1 && reduce.reduced_active(),
        "a matrix confined to the pattern goes to the chain of the copy");
    err += check(difference(reduce.reduced_matrix()->values.data(), p_rows, p_cols, collapse(confined, p_rows, p_cols)) == 0,
        "and the copy equals it on the pattern");
    to_matrix(blocks, n_rows, A);
  }

#ifdef WITH_GPU
  int n_devices = 0;
  const cudaError_t status = cudaGetDeviceCount(&n_devices);
  const bool device = status == cudaSuccess && n_devices > 0;
  if (!device)
    printf("no CUDA device (%s): the device checks are skipped\n", cudaGetErrorString(status));
  else
  {
    // 3. the device copy
    A.init_device(n_rows, (index_t)blocks.size());
    A.copy_struct_to_device();
    A.copy_values_to_device();
    recorder inner;
    opendarts::linear_solvers::linsolv_pattern_reduce<N> reduce(true, p_rows, p_cols);
    reduce.set_prec(&inner);
    err += check(reduce.init(&A, 1, 0) == 0 && reduce.setup(&A) == 0, "device init and setup");
    std::vector<mat_float> values(p_cols.size() * NN);
    cudaMemcpy(values.data(), reduce.reduced_matrix()->values_d, sizeof(mat_float) * values.size(), cudaMemcpyDeviceToHost);
    err += check(difference(values.data(), p_rows, p_cols, expected) < 1e-13, "values of the device copy");
    A.free_device();
  }
#endif
  if (err)
  {
    printf("pattern_reduce: %d check(s) FAILED\n", err);
    return 1;
  }
  printf("pattern_reduce: all checks passed\n");
#ifdef WITH_GPU
  if (!device)
    return 77; // the device checks did not run
#endif
  return 0;
}
