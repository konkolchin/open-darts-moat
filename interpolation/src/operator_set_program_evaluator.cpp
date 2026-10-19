#include "operator_set_program_evaluator.hpp"
#include "interpolator_base.hpp"

#include <algorithm>
#include <stdexcept>
#include <string>

#ifdef WITH_GPU
#ifndef __CUDACC__
#error "operator_set_program_evaluator.cpp holds CUDA kernels: compile it as CUDA in GPU builds"
#endif
#include <cuda_runtime.h>
#endif

namespace
{
/**
 * @brief Adds the host time of a scope to a timer node; no-op without a node.
 */
class host_timer_scope
{
public:
  explicit host_timer_scope(timer_node *node_) : node(node_)
  {
    if (node)
      node->start();
  }
  ~host_timer_scope()
  {
    if (node)
      node->stop();
  }
  host_timer_scope(const host_timer_scope &) = delete;
  host_timer_scope &operator=(const host_timer_scope &) = delete;

private:
  timer_node *node;
};

/**
 * @brief Sub-node of a timer node, nullptr without a parent.
 */
timer_node *sub_timer(timer_node *parent, const char *name)
{
  return parent ? &parent->node[name] : nullptr;
}

} // namespace

// ─── construction and statistics ───────────────────────────────────────────────

operator_set_program_evaluator::operator_set_program_evaluator(operator_set_gradient_evaluator_iface *fields_,
                                                               const op_program &program_)
    : fields(fields_), program(program_), max_chunk_cells(default_max_chunk_cells), single_idx(1, 0)
{
  if (!fields)
    throw std::invalid_argument("operator_set_program_evaluator: the fields table is null");
  const int table_ops = fields->get_n_ops();
  if (table_ops > 0 && table_ops != program.get_n_fields())
    throw std::invalid_argument("operator_set_program_evaluator: the fields table has " + std::to_string(table_ops) +
                                " operators per point, the program reads n_fields = " +
                                std::to_string(program.get_n_fields()));
  // the scratch arrays hold n_y coordinates and n_fields * n_y gradients per cell: a table of another dimension would
  // read and write past them
  if (const auto *itor = dynamic_cast<const interpolator_base *>(fields))
    if (itor->get_n_dims() != program.get_n_y())
      throw std::invalid_argument("operator_set_program_evaluator: the fields table spans " +
                                  std::to_string(itor->get_n_dims()) +
                                  " coordinates, the program reads n_y = " + std::to_string(program.get_n_y()));
  // a host evaluator serves the device entry through its host mirror, which needs the shape of the table
  if (auto *host_fields = dynamic_cast<operator_set_gradient_evaluator_cpu *>(fields))
    host_fields->set_host_mirror_shape(program.get_n_y(), program.get_n_fields());
}

operator_set_program_evaluator::~operator_set_program_evaluator()
{
#ifdef WITH_GPU
  free_device();
#endif
}

int operator_set_program_evaluator::get_n_ops() const
{
  return program.get_n_ops();
}

void operator_set_program_evaluator::set_max_chunk_cells(int cells)
{
  if (cells < 1)
    throw std::invalid_argument("operator_set_program_evaluator: max_chunk_cells must be positive, got " +
                                std::to_string(cells));
  max_chunk_cells = cells;
}

int operator_set_program_evaluator::table_axis(int axis) const
{
  return axis >= 0 && axis < program.get_n_vars() ? program.get_ypos()[axis] : -1;
}

int operator_set_program_evaluator::get_axis_n_points(int axis) const
{
  const int y = table_axis(axis);
  return y >= 0 ? fields->get_axis_n_points(y) : operator_set_gradient_evaluator_iface::get_axis_n_points(axis);
}

double operator_set_program_evaluator::get_axis_min(int axis) const
{
  const int y = table_axis(axis);
  return y >= 0 ? fields->get_axis_min(y) : operator_set_gradient_evaluator_iface::get_axis_min(axis);
}

double operator_set_program_evaluator::get_axis_max(int axis) const
{
  const int y = table_axis(axis);
  return y >= 0 ? fields->get_axis_max(y) : operator_set_gradient_evaluator_iface::get_axis_max(axis);
}

uint64_t operator_set_program_evaluator::get_n_interpolations() const
{
  return fields->get_n_interpolations();
}

uint64_t operator_set_program_evaluator::get_n_points_used() const
{
  return fields->get_n_points_used();
}

uint64_t operator_set_program_evaluator::get_n_points_total() const
{
  return fields->get_n_points_total();
}

// ─── host entry ────────────────────────────────────────────────────────────────

void operator_set_program_evaluator::check_host_arrays(const std::vector<double> &states,
                                                       const std::vector<int> &states_idxs,
                                                       const std::vector<double> &values,
                                                       const std::vector<double> &derivatives) const
{
  const auto range = std::minmax_element(states_idxs.begin(), states_idxs.end());
  if (*range.first < 0)
    throw std::out_of_range("operator_set_program_evaluator: negative block index " + std::to_string(*range.first));
  const size_t n_blocks = static_cast<size_t>(*range.second) + 1;
  const size_t nv = static_cast<size_t>(program.get_n_vars());
  const size_t n_ops = static_cast<size_t>(program.get_n_ops());
  if (states.size() < n_blocks * nv || values.size() < n_blocks * n_ops || derivatives.size() < n_blocks * n_ops * nv)
    throw std::out_of_range("operator_set_program_evaluator: block " + std::to_string(*range.second) +
                            " lies outside the arrays (" + std::to_string(states.size()) + " state, " +
                            std::to_string(values.size()) + " value and " + std::to_string(derivatives.size()) +
                            " derivative entries for " + std::to_string(nv) + " variables and " +
                            std::to_string(n_ops) + " operators per block)");
}

void operator_set_program_evaluator::reserve_host_scratch(size_t cells)
{
  if (cells <= host_cells)
    return;
  const size_t ny = static_cast<size_t>(program.get_n_y());
  const size_t nf = static_cast<size_t>(program.get_n_fields());
  Y_h.resize(cells * ny);
  F_h.resize(cells * nf);
  dF_h.resize(cells * nf * ny);
  host_cells = cells;
}

int operator_set_program_evaluator::evaluate(const std::vector<double> &state, std::vector<double> &values)
{
  const size_t nv = static_cast<size_t>(program.get_n_vars());
  const size_t n_ops = static_cast<size_t>(program.get_n_ops());
  if (state.size() < nv)
    throw std::invalid_argument("operator_set_program_evaluator::evaluate: the state holds " +
                                std::to_string(state.size()) + " values, the program has " + std::to_string(nv) +
                                " variables");
  if (values.size() < n_ops)
    values.resize(n_ops);
  single_derivatives.resize(n_ops * nv);
  return evaluate_with_derivatives(state, single_idx, values, single_derivatives);
}

int operator_set_program_evaluator::evaluate_with_derivatives(const std::vector<double> &states,
                                                              const std::vector<int> &states_idxs,
                                                              std::vector<double> &values,
                                                              std::vector<double> &derivatives)
{
  const size_t n = states_idxs.size();
  if (n == 0)
    return 0;
  check_host_arrays(states, states_idxs, values, derivatives);

  host_timer_scope total(timer);
  const size_t nv = static_cast<size_t>(program.get_n_vars());
  const size_t ny = static_cast<size_t>(program.get_n_y());
  const int *y_axes = program.get_y_axes().data();
  const size_t chunk = std::min(n, static_cast<size_t>(max_chunk_cells));
  reserve_host_scratch(chunk);

  long long n_bad = 0;
  for (size_t c0 = 0; c0 < n; c0 += chunk)
  {
    const int nc = static_cast<int>(std::min(chunk, n - c0));
    const int *idxs = states_idxs.data() + c0;

    // compact table coordinates of the chunk; the table is asked for points 0..nc-1
    {
      host_timer_scope stage(sub_timer(timer, "gather"));
      const size_t n_iota = iota_h.size();
      iota_h.resize(static_cast<size_t>(nc));
      for (size_t c = n_iota; c < iota_h.size(); ++c)
        iota_h[c] = static_cast<int>(c);
      const double *X = states.data();
      double *Y = Y_h.data();
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (nc >= op_program_omp_min_batch)
#endif
      for (int c = 0; c < nc; ++c)
      {
        const double *x = X + static_cast<size_t>(idxs[c]) * nv;
        double *y = Y + static_cast<size_t>(c) * ny;
        for (size_t j = 0; j < ny; ++j)
          y[j] = x[y_axes[j]];
      }
    }

    int rc;
    {
      host_timer_scope stage(sub_timer(timer, "fields"));
      rc = fields->evaluate_with_derivatives(Y_h, iota_h, F_h, dF_h);
    }
    if (rc < 0)
      return rc;

    {
      host_timer_scope stage(sub_timer(timer, "program"));
      n_bad += op_program_execute_cpu<op_program_cpu_tile>(program, nc, idxs, states.data(), F_h.data(),
                                                           dF_h.data(), values.data(), derivatives.data());
    }
  }
  return n_bad != 0 ? -2 : 0;
}

// ─── device entry ──────────────────────────────────────────────────────────────

#ifdef WITH_GPU
namespace op_program_gpu
{
constexpr int block_threads = 128;                     ///< threads per block of the program kernel, at most
constexpr size_t default_smem_bytes = 48 * 1024;       ///< dynamic shared memory per block without opt-in
constexpr int gather_threads = 256;                    ///< threads per block of the gather kernel
constexpr long long max_gather_blocks = 1 << 16;       ///< grid bound of the grid-stride gather kernel

static void check_cuda(cudaError_t err, const char *what)
{
  if (err != cudaSuccess)
    throw std::runtime_error(std::string("operator_set_program_evaluator: ") + what + ": " + cudaGetErrorString(err));
}

template <typename T>
void device_free(T *&ptr)
{
  if (ptr)
    cudaFree(ptr);
  ptr = nullptr;
}

template <typename T>
void device_alloc(T *&ptr, size_t count, const char *what)
{
  device_free(ptr);
  check_cuda(cudaMalloc(&ptr, std::max<size_t>(count, 1) * sizeof(T)), what);
}

template <typename T>
void device_upload(T *&ptr, const std::vector<T> &host, const char *what)
{
  device_alloc(ptr, host.size(), what);
  if (!host.empty())
    check_cuda(cudaMemcpy(ptr, host.data(), host.size() * sizeof(T), cudaMemcpyHostToDevice), what);
}

/**
 * @brief Gather the table coordinates of a chunk: Y[c*n_y + j] = X[idxs[c]*n_vars + y_axes[j]], iota[c] = c.
 */
__global__ void gather_kernel(const long long n_entries, const int n_y, const int n_vars,
                              const int *__restrict__ y_axes, const int *__restrict__ idxs,
                              const double *__restrict__ X, double *__restrict__ Y, int *__restrict__ iota)
{
  const long long stride = static_cast<long long>(gridDim.x) * blockDim.x;
  for (long long t = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x; t < n_entries; t += stride)
  {
    const long long c = t / n_y;
    const int j = static_cast<int>(t - c * n_y);
    Y[t] = __ldg(&X[static_cast<size_t>(__ldg(&idxs[c])) * n_vars + __ldg(&y_axes[j])]);
    if (j == 0)
      iota[c] = static_cast<int>(c);
  }
}

/**
 * @brief Arguments of the program kernel.
 */
struct program_kernel_args
{
  int n;                   ///< cells in the chunk
  int n_instructions;      ///< program length
  int n_passthrough;       ///< passthrough entries
  int n_vars;              ///< engine state variables (gradient columns)
  int n_y;                 ///< table coordinates
  int n_fields;            ///< fields per cell
  int n_ops;               ///< engine operators per block
  int n_regs;              ///< registers
  const int4 *code;        ///< two per instruction: (op, d, a, b), (c, m, ma, mb)
  const double *imm;       ///< immediate per instruction
  const int2 *passthrough; ///< (engine slot, field index) per entry
  const int *ypos;         ///< position of each state column in y_axes, or -1
  const int *idxs;         ///< engine block of every cell
  const double *X;         ///< engine states, n_vars per block
  const double *F;         ///< fields, n_fields per cell
  const double *dF;        ///< field gradients, n_fields * n_y per cell
  double *V;               ///< engine operator values, n_ops per block
  double *D;               ///< engine operator gradients, n_ops * n_vars per block
  unsigned int *status;    ///< set when a stored output is not finite
};

/**
 * @brief Run the program for a chunk of cells: L lanes per cell (L = power of two >= n_vars), lane k owns gradient
 *        column k.
 *
 * Every lane computes the value of each instruction redundantly and its own gradient column. Values are kept once
 * per cell, gradient columns once per lane, in shared memory: registers [n_regs][blockDim.x] of gradient columns
 * followed by [n_regs][cells per block] of values. A cell's lanes lie in one warp and execute the same instruction
 * stream; __syncwarp separates the operand reads of an instruction from the write of its destination, and that write
 * from the next instruction. Operand gradient columns outside the operand masks read as exact zeros, as in the host
 * executor. Lane 0 stores the values, lane k < n_vars gradient column k; lanes k >= n_vars only take part in the
 * synchronisation. Lanes of the cells past the end of the chunk compute on a copy of the last cell and store
 * nothing. A non-finite stored output sets the status word.
 */
template <int L>
__global__ void __launch_bounds__(block_threads) program_kernel(const program_kernel_args args)
{
  using opc = op_program_opcode;
  extern __shared__ double smem[];
  const int ts = static_cast<int>(blockDim.x);
  const int cpb = ts / L;
  const int tid = static_cast<int>(threadIdx.x);
  const int k = tid % L;  // gradient column of this lane
  const int lc = tid / L; // cell of this lane within the block
  const long long cell = static_cast<long long>(blockIdx.x) * cpb + lc;
  const bool active = cell < args.n;
  const size_t pos = static_cast<size_t>(active ? cell : args.n - 1);
  const size_t blk = static_cast<size_t>(__ldg(&args.idxs[pos]));
  const bool own = k < args.n_vars;
  const int yk = own ? __ldg(&args.ypos[k]) : -1;
  const size_t nv = static_cast<size_t>(args.n_vars);
  const size_t ny = static_cast<size_t>(args.n_y);
  const size_t nf = static_cast<size_t>(args.n_fields);
  const size_t n_ops = static_cast<size_t>(args.n_ops);
  double *const der = smem + tid;                                        // register r: der[r * ts]
  double *const val = smem + static_cast<size_t>(args.n_regs) * ts + lc; // register r: val[r * cpb]
  bool bad = false;

  // passthrough rows: table value, interpolant gradient in the y columns, exact zeros elsewhere
  if (active)
    for (int q = 0; q < args.n_passthrough; ++q)
    {
      const int2 e = __ldg(&args.passthrough[q]);
      const size_t slot = static_cast<size_t>(e.x), j = static_cast<size_t>(e.y);
      if (k == 0)
      {
        const double v = __ldg(&args.F[pos * nf + j]);
        args.V[blk * n_ops + slot] = v;
        bad |= !isfinite(v);
      }
      if (own)
      {
        const double dv = yk >= 0 ? __ldg(&args.dF[(pos * nf + j) * ny + yk]) : 0.0;
        args.D[(blk * n_ops + slot) * nv + k] = dv;
        bad |= !isfinite(dv);
      }
    }

  for (int pc = 0; pc < args.n_instructions; ++pc)
  {
    const int4 h = __ldg(&args.code[2 * pc]);     // op, d, a, b
    const int4 g = __ldg(&args.code[2 * pc + 1]); // c, m, ma, mb
    const opc op = static_cast<opc>(h.x);
    const unsigned int ma = static_cast<unsigned int>(g.z);
    const unsigned int mb = static_cast<unsigned int>(g.w);
    const double av = h.z >= 0 ? val[h.z * cpb] : 0.0;
    const double ad = (h.z >= 0 && ((ma >> k) & 1u)) ? der[h.z * ts] : 0.0;
    const double bv = h.w >= 0 ? val[h.w * cpb] : 0.0;
    const double bd = (h.w >= 0 && ((mb >> k) & 1u)) ? der[h.w * ts] : 0.0;

    if (op == opc::store)
    {
      // ma is the mask of the stored register: ad is an exact zero outside it
      if (active)
      {
        if (k == 0)
        {
          args.V[blk * n_ops + h.y] = av;
          bad |= !isfinite(av);
        }
        if (own)
        {
          args.D[(blk * n_ops + h.y) * nv + k] = ad;
          bad |= !isfinite(ad);
        }
      }
      continue;
    }

    double ov = 0.0, od = 0.0;
    switch (op)
    {
    case opc::state:
      ov = __ldg(&args.X[blk * nv + g.x]);
      od = k == g.x ? 1.0 : 0.0;
      break;
    case opc::field:
      ov = __ldg(&args.F[pos * nf + g.x]);
      od = yk >= 0 ? __ldg(&args.dF[(pos * nf + g.x) * ny + yk]) : 0.0;
      break;
    case opc::constant:
      ov = __ldg(&args.imm[pc]);
      break;
    case opc::add:
      ov = av + bv;
      od = ad + bd;
      break;
    case opc::sub:
      ov = av - bv;
      od = ad - bd;
      break;
    case opc::mul:
      ov = av * bv;
      od = ad * bv + bd * av;
      break;
    case opc::div:
    {
      const double inv = 1.0 / bv;
      ov = av * inv;
      od = ad * inv - bd * (av * inv * inv);
      break;
    }
    case opc::neg:
      ov = -av;
      od = -ad;
      break;
    case opc::powc:
    {
      const double e = __ldg(&args.imm[pc]);
      ov = pow(av, e);
      od = ad * (e * pow(av, e - 1.0));
      break;
    }
    case opc::exp:
      ov = exp(av);
      od = ad * ov;
      break;
    case opc::log:
      ov = log(av);
      od = ad * (1.0 / av);
      break;
    case opc::sqrt:
      ov = sqrt(av);
      od = ad * (0.5 / ov);
      break;
    case opc::le:
      ov = av <= bv ? 1.0 : 0.0;
      break;
    case opc::ge:
      ov = av >= bv ? 1.0 : 0.0;
      break;
    case opc::select:
    {
      const bool s = val[g.x * cpb] != 0.0;
      ov = s ? av : bv;
      od = s ? ad : bd;
      break;
    }
    case opc::store:
      break;
    }
    __syncwarp();
    if (k == 0)
      val[h.y * cpb] = ov;
    der[h.y * ts] = od;
    __syncwarp();
  }

  if (__any_sync(0xffffffffu, bad) && (tid & 31) == 0)
    atomicOr(args.status, 1u);
}

template <int L>
void launch_program_lanes(const program_kernel_args &args, int cells_per_block, size_t smem_bytes)
{
  const long long grid = (static_cast<long long>(args.n) + cells_per_block - 1) / cells_per_block;
  program_kernel<L><<<static_cast<unsigned int>(grid), L * cells_per_block, smem_bytes>>>(args);
}

static void launch_program(int lanes, const program_kernel_args &args, int cells_per_block, size_t smem_bytes)
{
  switch (lanes)
  {
  case 1:
    launch_program_lanes<1>(args, cells_per_block, smem_bytes);
    break;
  case 2:
    launch_program_lanes<2>(args, cells_per_block, smem_bytes);
    break;
  case 4:
    launch_program_lanes<4>(args, cells_per_block, smem_bytes);
    break;
  case 8:
    launch_program_lanes<8>(args, cells_per_block, smem_bytes);
    break;
  case 16:
    launch_program_lanes<16>(args, cells_per_block, smem_bytes);
    break;
  case 32:
    launch_program_lanes<32>(args, cells_per_block, smem_bytes);
    break;
  default:
    throw std::logic_error("operator_set_program_evaluator: unsupported lanes per cell " + std::to_string(lanes));
  }
}

/**
 * @brief Allow the program kernel with the given lanes per cell to use up to bytes of dynamic shared memory.
 */
static cudaError_t set_program_kernel_smem_limit(int lanes, int bytes)
{
  const cudaFuncAttribute attr = cudaFuncAttributeMaxDynamicSharedMemorySize;
  switch (lanes)
  {
  case 1:
    return cudaFuncSetAttribute(program_kernel<1>, attr, bytes);
  case 2:
    return cudaFuncSetAttribute(program_kernel<2>, attr, bytes);
  case 4:
    return cudaFuncSetAttribute(program_kernel<4>, attr, bytes);
  case 8:
    return cudaFuncSetAttribute(program_kernel<8>, attr, bytes);
  case 16:
    return cudaFuncSetAttribute(program_kernel<16>, attr, bytes);
  case 32:
    return cudaFuncSetAttribute(program_kernel<32>, attr, bytes);
  default:
    return cudaErrorInvalidValue;
  }
}
} // namespace op_program_gpu

void operator_set_program_evaluator::prepare_device()
{
  if (status_d) // set last: the program is on the device and the launch configuration is chosen
    return;

  const std::vector<op_program_instruction> &instructions = program.get_instructions();
  std::vector<int> code(8 * instructions.size());
  std::vector<double> imm(instructions.size());
  for (size_t i = 0; i < instructions.size(); ++i)
  {
    const op_program_instruction &ins = instructions[i];
    int *w = code.data() + 8 * i;
    w[0] = static_cast<int>(ins.op);
    w[1] = ins.d;
    w[2] = ins.a;
    w[3] = ins.b;
    w[4] = ins.c;
    w[5] = static_cast<int>(ins.m);
    w[6] = static_cast<int>(ins.ma);
    w[7] = static_cast<int>(ins.mb);
    imm[i] = ins.imm;
  }
  op_program_gpu::device_upload(code_d, code, "program upload");
  op_program_gpu::device_upload(imm_d, imm, "program upload");
  op_program_gpu::device_upload(passthrough_d, program.get_passthrough(), "program upload");
  op_program_gpu::device_upload(ypos_d, program.get_ypos(), "program upload");
  op_program_gpu::device_upload(y_axes_d, program.get_y_axes(), "program upload");

  // L lanes per cell, so that a cell never spans two warps; whole warps per block; as many cells per block as fit
  // in the default shared memory, up to block_threads threads
  int lanes = 1;
  while (lanes < program.get_n_vars())
    lanes *= 2;
  const size_t n_regs = static_cast<size_t>(program.get_n_regs());
  auto smem_bytes = [n_regs, lanes](int cells) {
    return n_regs * static_cast<size_t>(lanes * cells + cells) * sizeof(double);
  };
  const int min_cells = std::max(1, 32 / lanes);
  int cells = op_program_gpu::block_threads / lanes;
  while (cells > min_cells && smem_bytes(cells) > op_program_gpu::default_smem_bytes)
    cells /= 2;
  const size_t smem = smem_bytes(cells);
  if (smem > op_program_gpu::default_smem_bytes)
  {
    int device = 0, optin = 0;
    op_program_gpu::check_cuda(cudaGetDevice(&device), "cudaGetDevice");
    op_program_gpu::check_cuda(cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, device),
                               "cudaDeviceGetAttribute");
    if (smem > static_cast<size_t>(optin))
      throw std::runtime_error("operator_set_program_evaluator: the program needs " + std::to_string(smem) +
                               " bytes of shared memory per block (" + std::to_string(n_regs) +
                               " registers), the device provides " + std::to_string(optin));
    op_program_gpu::check_cuda(op_program_gpu::set_program_kernel_smem_limit(lanes, optin), "cudaFuncSetAttribute");
  }
  lanes_per_cell = lanes;
  cells_per_block = cells;
  kernel_smem_bytes = smem;

  op_program_gpu::device_alloc(status_d, 1, "status allocation");
}

void operator_set_program_evaluator::reserve_device_scratch(size_t cells)
{
  if (cells <= device_cells)
    return;
  const size_t ny = static_cast<size_t>(program.get_n_y());
  const size_t nf = static_cast<size_t>(program.get_n_fields());
  device_cells = 0;
  op_program_gpu::device_alloc(Y_d, cells * ny, "scratch allocation");
  op_program_gpu::device_alloc(iota_d, cells, "scratch allocation");
  op_program_gpu::device_alloc(F_d, cells * nf, "scratch allocation");
  op_program_gpu::device_alloc(dF_d, cells * nf * ny, "scratch allocation");
  device_cells = cells;
}

void operator_set_program_evaluator::free_device()
{
  op_program_gpu::device_free(code_d);
  op_program_gpu::device_free(imm_d);
  op_program_gpu::device_free(passthrough_d);
  op_program_gpu::device_free(ypos_d);
  op_program_gpu::device_free(y_axes_d);
  op_program_gpu::device_free(status_d);
  op_program_gpu::device_free(Y_d);
  op_program_gpu::device_free(iota_d);
  op_program_gpu::device_free(F_d);
  op_program_gpu::device_free(dF_d);
  op_program_gpu::device_free(single_idx_d);
  op_program_gpu::device_free(single_derivatives_d);
  device_cells = 0;
}

void operator_set_program_evaluator::launch_program_kernel(int nc, const int *idxs_d, const double *state_d,
                                                           double *values_d, double *derivatives_d)
{
  op_program_gpu::program_kernel_args args;
  args.n = nc;
  args.n_instructions = program.get_n_instructions();
  args.n_passthrough = program.get_n_passthrough();
  args.n_vars = program.get_n_vars();
  args.n_y = program.get_n_y();
  args.n_fields = program.get_n_fields();
  args.n_ops = program.get_n_ops();
  args.n_regs = program.get_n_regs();
  args.code = reinterpret_cast<const int4 *>(code_d);
  args.imm = imm_d;
  args.passthrough = reinterpret_cast<const int2 *>(passthrough_d);
  args.ypos = ypos_d;
  args.idxs = idxs_d;
  args.X = state_d;
  args.F = F_d;
  args.dF = dF_d;
  args.V = values_d;
  args.D = derivatives_d;
  args.status = status_d;
  op_program_gpu::launch_program(lanes_per_cell, args, cells_per_block, kernel_smem_bytes);
  op_program_gpu::check_cuda(cudaGetLastError(), "program kernel launch");
}

int operator_set_program_evaluator::evaluate_with_derivatives_d(int n_states_idxs, double *state_d,
                                                                int *states_idxs_d, double *values_d,
                                                                double *derivatives_d)
{
  if (n_states_idxs <= 0)
    return 0;

  host_timer_scope total(timer);
  prepare_device();
  const long long n = n_states_idxs;
  const long long chunk = std::min<long long>(n, max_chunk_cells);
  reserve_device_scratch(static_cast<size_t>(chunk));
  const int nv = program.get_n_vars();
  const int ny = program.get_n_y();

  op_program_gpu::check_cuda(cudaMemsetAsync(status_d, 0, sizeof(unsigned int)), "status reset");
  for (long long c0 = 0; c0 < n; c0 += chunk)
  {
    const int nc = static_cast<int>(std::min(chunk, n - c0));
    const int *idxs_d = states_idxs_d + c0;

    // compact table coordinates of the chunk; the table is asked for points 0..nc-1
    {
      host_timer_scope stage(sub_timer(timer, "gather"));
      const long long n_entries = static_cast<long long>(nc) * ny;
      const long long blocks =
          std::min((n_entries + op_program_gpu::gather_threads - 1) / op_program_gpu::gather_threads,
                   op_program_gpu::max_gather_blocks);
      op_program_gpu::gather_kernel<<<static_cast<unsigned int>(blocks), op_program_gpu::gather_threads>>>(
          n_entries, ny, nv, y_axes_d, idxs_d, state_d, Y_d, iota_d);
      op_program_gpu::check_cuda(cudaGetLastError(), "gather kernel launch");
    }

    int rc;
    {
      host_timer_scope stage(sub_timer(timer, "fields"));
      rc = fields->evaluate_with_derivatives_d(nc, Y_d, iota_d, F_d, dF_d);
    }
    if (rc < 0)
      return rc;

    {
      host_timer_scope stage(sub_timer(timer, "program"));
      launch_program_kernel(nc, idxs_d, state_d, values_d, derivatives_d);
    }
  }

  unsigned int status = 0;
  op_program_gpu::check_cuda(cudaMemcpy(&status, status_d, sizeof(status), cudaMemcpyDeviceToHost), "status read");
  return status != 0 ? -2 : 0;
}

int operator_set_program_evaluator::evaluate_d(double *state_d, double *values_d)
{
  if (!single_idx_d)
  {
    op_program_gpu::device_alloc(single_idx_d, 1, "scratch allocation");
    op_program_gpu::check_cuda(cudaMemset(single_idx_d, 0, sizeof(int)), "scratch initialisation");
  }
  if (!single_derivatives_d)
    op_program_gpu::device_alloc(single_derivatives_d,
                                 static_cast<size_t>(program.get_n_ops()) * static_cast<size_t>(program.get_n_vars()),
                                 "scratch allocation");
  return evaluate_with_derivatives_d(1, state_d, single_idx_d, values_d, single_derivatives_d);
}
#endif
