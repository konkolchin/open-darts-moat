#ifndef WENO_RECONSTRUCTION_GPU_CUH
#define WENO_RECONSTRUCTION_GPU_CUH

#include <cstdint>

#include "conn_mesh.h"
#include "globals.h"
#include "gpu_tools.h"

// Device version of the WENO2 face reconstruction of weno_reconstruction.hpp, shared by the
// TPFA and MPFA GPU engines. The face value of a candidate is the target value plus the candidate's
// slopes times the reference vector of the face (its centroid from the centroid of the target, in the
// reference coordinates of the target), so the weighted candidates reduce to one limited gradient per
// cell, phase and field: weno_gradient_kernel computes it and its derivatives once per assembly, and
// the assembly kernels only take the dot product with the reference vector. The fallbacks follow
// weno_reconstruct_scalar.

// Field slots per cell and phase, as in weno_prepare_fields: lambda, lambda * beta[NE], lambda * rho.
constexpr uint8_t WENO_GPU_LAMBDA_FIELD = 0;
constexpr uint8_t WENO_GPU_FLUX_FIELD = 1;

// Outcome of a face reconstruction.
enum weno_face_kind : int
{
  WENO_FACE_INVALID = 0,  // no reconstruction: value 0, no derivatives (as the CPU engines)
  WENO_FACE_FULL = 1,     // limited gradient: derivatives over the dependencies of the target
  WENO_FACE_TARGET = 2,   // the target value or the face bound: derivative only wrt the target
};

// Device copies of the conn_mesh WENO arrays and the WENO parameters. Side 0 is the connection's
// block_m (target i), side 1 its block_p (target j).
struct weno_device_view
{
  index_t n_res_blocks = 0;
  const index_t *cell_status = nullptr;
  const index_t *cell_candidate_offset = nullptr;
  const index_t *cell_dependency_offset = nullptr;
  const index_t *cell_dependency_cell = nullptr;
  const index_t *cell_target_dependency = nullptr;
  const index_t *candidate_support_dependency = nullptr; // 3 per candidate, local dependency index
  const index_t *candidate_support_cell = nullptr;       // 3 per candidate
  const value_t *candidate_inverse = nullptr;            // 9 per candidate
  const value_t *candidate_gamma = nullptr;
  const index_t *face_status[2] = {nullptr, nullptr};
  const value_t *face_reference[2] = {nullptr, nullptr}; // 3 per connection, of the target of the side
  const index_t *dependency_offset[2] = {nullptr, nullptr};
  const index_t *dependency_slot[2] = {nullptr, nullptr}; // BCSR block slot in the connection's row
  value_t epsilon = 0.0;
  value_t face_bound = 0.0;
  int power = 0;
  bool bound_fallback = false;
  const value_t *field_values = nullptr;      // [n_res_blocks * NP * FPP]
  const value_t *field_derivatives = nullptr; // [n_res_blocks * NP * FPP * N_VARS]
  // limited gradient of every field [n_res_blocks * NP * FPP * 3], its weno_face_kind and its derivatives
  // wrt the field in the dependencies of the cell [3 per dependency, phase and flux field]
  const value_t *gradient = nullptr;
  const uint8_t *gradient_kind = nullptr;
  const value_t *gradient_derivatives = nullptr;
  unsigned long long *counters = nullptr;     // [0] bound fallbacks, [1] geometry fallbacks
};

// Host owner of the device arrays behind a weno_device_view.
class weno_device_data
{
public:
  weno_device_view view;

  weno_device_data() = default;
  weno_device_data(const weno_device_data &) = delete;
  weno_device_data &operator=(const weno_device_data &) = delete;

  template <uint8_t NP, uint8_t FPP, uint8_t N_VARS>
  void upload(const conn_mesh *mesh, const sim_params *params)
  {
    // engine.init() runs again on the same engine (DartsModel.reset): release the arrays of the last upload
    for (void *ptr : owned)
      cudaFree(ptr);
    owned.clear();
    view.n_res_blocks = mesh->n_res_blocks;
    view.cell_status = upload_one(mesh->weno_cell_status);
    view.cell_candidate_offset = upload_one(mesh->weno_cell_candidate_offset);
    view.cell_dependency_offset = upload_one(mesh->weno_cell_dependency_offset);
    view.cell_dependency_cell = upload_one(mesh->weno_cell_dependency_cell);
    view.cell_target_dependency = upload_one(mesh->weno_cell_target_dependency);
    view.candidate_support_dependency = upload_one(mesh->weno_candidate_support_dependency);
    view.candidate_support_cell = upload_one(mesh->weno_candidate_support_cell);
    view.candidate_inverse = upload_one(mesh->weno_candidate_inverse);
    view.candidate_gamma = upload_one(mesh->weno_candidate_gamma);
    view.face_status[0] = upload_one(mesh->weno_face_status_m);
    view.face_status[1] = upload_one(mesh->weno_face_status_p);
    view.face_reference[0] = upload_one(mesh->weno_face_reference_m);
    view.face_reference[1] = upload_one(mesh->weno_face_reference_p);
    view.dependency_offset[0] = upload_one(mesh->weno_connection_dependency_offset_m);
    view.dependency_offset[1] = upload_one(mesh->weno_connection_dependency_offset_p);
    view.dependency_slot[0] = upload_one(mesh->weno_connection_dependency_slot_m);
    view.dependency_slot[1] = upload_one(mesh->weno_connection_dependency_slot_p);
    set_parameters(params);

    n_fields = static_cast<size_t>(mesh->n_res_blocks) * NP * FPP;
    field_values_d = allocate<value_t>(n_fields);
    field_derivatives_d = allocate<value_t>(n_fields * N_VARS);
    gradient_d = allocate<value_t>(3 * n_fields);
    gradient_kind_d = allocate<uint8_t>(n_fields);
    gradient_derivatives_d = allocate<value_t>(3 * mesh->weno_cell_dependency_cell.size() * NP * (FPP - 1));
    counters_d = allocate<unsigned long long>(2);
    cudaMemset(counters_d, 0, 2 * sizeof(unsigned long long));
    view.field_values = field_values_d;
    view.field_derivatives = field_derivatives_d;
    view.gradient = gradient_d;
    view.gradient_kind = gradient_kind_d;
    view.gradient_derivatives = gradient_derivatives_d;
    view.counters = counters_d;
  }

  // The WENO parameters can change between assemblies; they travel with the view at every launch.
  void set_parameters(const sim_params *params)
  {
    view.epsilon = params->weno_epsilon;
    view.face_bound = params->weno_face_bound;
    view.power = params->weno_power;
    view.bound_fallback = params->weno_bound_fallback;
  }

  value_t *field_values() { return field_values_d; }
  value_t *field_derivatives() { return field_derivatives_d; }

  // The limited gradients of the fields of weno_prepare_fields_kernel, for the face values of this assembly.
  template <uint8_t NP, uint8_t FPP>
  void reconstruct_gradients();

  // Adds the device counters to the engine's totals and resets them.
  void drain_counters(uint64_t &bound_fallbacks, uint64_t &geometry_fallbacks)
  {
    unsigned long long host[2] = {0, 0};
    cudaMemcpy(host, counters_d, sizeof(host), cudaMemcpyDeviceToHost);
    cudaMemset(counters_d, 0, sizeof(host));
    bound_fallbacks += host[0];
    geometry_fallbacks += host[1];
  }

  ~weno_device_data()
  {
    for (void *ptr : owned)
      cudaFree(ptr);
  }

private:
  std::vector<void *> owned;
  size_t n_fields = 0;
  value_t *field_values_d = nullptr;
  value_t *field_derivatives_d = nullptr;
  value_t *gradient_d = nullptr;
  uint8_t *gradient_kind_d = nullptr;
  value_t *gradient_derivatives_d = nullptr;
  unsigned long long *counters_d = nullptr;

  template <typename T>
  T *allocate(size_t size)
  {
    T *device = nullptr;
    CUDA_CHECK_RETURN(cudaMalloc((void **)&device, sizeof(T) * size));
    owned.push_back(device);
    return device;
  }

  template <typename T>
  const T *upload_one(const std::vector<T> &host)
  {
    if (host.empty())
      return nullptr;
    T *device = allocate<T>(host.size());
    CUDA_CHECK_RETURN(cudaMemcpy(device, host.data(), sizeof(T) * host.size(), cudaMemcpyHostToDevice));
    return device;
  }
};

// One thread per (cell, phase): the cell's fields and their derivatives, as weno_prepare_fields.
template <uint8_t NP, uint8_t NE, uint8_t N_VARS, uint16_t N_OPS, uint16_t FLUX_OP, uint16_t LAMBDA_OP,
          uint16_t GRAV_OP, bool POTENTIAL>
__global__ void weno_prepare_fields_kernel(const index_t n_res_blocks, const value_t *op_vals_arr,
                                           const value_t *op_ders_arr, value_t *values, value_t *derivatives)
{
  constexpr uint8_t FPP = 1 + NE + (POTENTIAL ? 1 : 0);
  const index_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= n_res_blocks * NP)
    return;
  const index_t cell = idx / NP;
  const uint8_t phase = idx % NP;
  const size_t field_base = (static_cast<size_t>(cell) * NP + phase) * FPP;
  const index_t lambda_op = cell * N_OPS + LAMBDA_OP + phase;
  const value_t lambda = op_vals_arr[lambda_op];
  values[field_base] = lambda;
  for (uint8_t v = 0; v < N_VARS; ++v)
    derivatives[field_base * N_VARS + v] = op_ders_arr[lambda_op * N_VARS + v];
  for (uint8_t e = 0; e < NE; ++e)
  {
    const index_t flux_op = cell * N_OPS + FLUX_OP + phase * NE + e;
    const value_t flux = op_vals_arr[flux_op];
    const size_t field = field_base + 1 + e;
    values[field] = lambda * flux;
    for (uint8_t v = 0; v < N_VARS; ++v)
      derivatives[field * N_VARS + v] =
        flux * op_ders_arr[lambda_op * N_VARS + v] + lambda * op_ders_arr[flux_op * N_VARS + v];
  }
  if constexpr (POTENTIAL)
  {
    const index_t density_op = cell * N_OPS + GRAV_OP + phase;
    const value_t density = op_vals_arr[density_op];
    const size_t field = field_base + 1 + NE;
    values[field] = lambda * density;
    for (uint8_t v = 0; v < N_VARS; ++v)
      derivatives[field * N_VARS + v] =
        density * op_ders_arr[lambda_op * N_VARS + v] + lambda * op_ders_arr[density_op * N_VARS + v];
  }
}

// Candidate of the target: its inverse support matrix, slopes, smoothness indicator and unnormalised weight.
template <uint8_t NP, uint8_t FPP>
__device__ inline void weno_candidate(const weno_device_view &w, index_t candidate, value_t target_value,
                                      uint8_t phase, uint8_t field, value_t inverse[9], value_t sigma[3],
                                      value_t &indicator, value_t &alpha)
{
  value_t difference[3];
  for (int s = 0; s < 3; ++s)
  {
    const index_t cell = w.candidate_support_cell[3 * candidate + s];
    difference[s] = w.field_values[(static_cast<size_t>(cell) * NP + phase) * FPP + field] - target_value;
  }
  for (int e = 0; e < 9; ++e)
    inverse[e] = w.candidate_inverse[9 * candidate + e];
  indicator = 0.0;
  for (int d = 0; d < 3; ++d)
  {
    value_t slope = 0.0;
    for (int s = 0; s < 3; ++s)
      slope += inverse[3 * d + s] * difference[s];
    sigma[d] = slope;
    indicator += slope * slope;
  }
  const value_t denominator = w.epsilon + indicator;
  value_t denominator_power = 1.0;
  for (int e = 0; e < w.power; ++e)
    denominator_power *= denominator;
  alpha = w.candidate_gamma[candidate] / denominator_power;
}

// One thread per (cell, phase, field): the limited gradient g = sum_k w_k sigma_k of the field over the
// candidates of the cell, and for the flux fields its derivatives wrt the field in every dependency,
//   dg = sum_k w_k dsigma_k + sum_k w_k (sigma_k - g) r_k,   r_k = -power / (epsilon + IS_k) dIS_k,
// as weno_reconstruct_scalar. The mobility field is reconstructed for its value only.
template <uint8_t NP, uint8_t FPP>
__global__ void weno_gradient_kernel(const weno_device_view w, const size_t n_fields, value_t *gradient,
                                     uint8_t *gradient_kind, value_t *gradient_derivatives)
{
  const size_t slot = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (slot >= n_fields)
    return;
  const index_t cell = static_cast<index_t>(slot / (NP * FPP));
  const uint8_t phase = (slot / FPP) % NP, field = slot % FPP;
  const index_t candidate_begin = w.cell_candidate_offset[cell];
  const index_t candidate_end = w.cell_candidate_offset[cell + 1];
  const index_t dependency_begin = w.cell_dependency_offset[cell];
  const index_t n_dependencies = w.cell_dependency_offset[cell + 1] - dependency_begin;
  const index_t target_dependency = w.cell_target_dependency[cell];
  const value_t target_value = w.field_values[slot];
  value_t inverse[9], sigma[3], indicator, alpha, alpha_sum = 0.0;
  value_t limited[3] = {0.0, 0.0, 0.0};
  uint8_t kind = WENO_FACE_INVALID;
  if (w.cell_status[cell] && candidate_end > candidate_begin && target_dependency >= 0 &&
      target_dependency < n_dependencies)
  {
    for (index_t candidate = candidate_begin; candidate < candidate_end; ++candidate)
    {
      weno_candidate<NP, FPP>(w, candidate, target_value, phase, field, inverse, sigma, indicator, alpha);
      alpha_sum += alpha;
      for (int d = 0; d < 3; ++d)
        limited[d] += alpha * sigma[d];
    }
    // without a valid weight sum the faces take the target value
    kind = alpha_sum > 0.0 && ::isfinite(alpha_sum) ? WENO_FACE_FULL : WENO_FACE_TARGET;
  }
  for (int d = 0; d < 3; ++d)
  {
    limited[d] = kind == WENO_FACE_FULL ? limited[d] / alpha_sum : 0.0;
    gradient[3 * slot + d] = limited[d];
  }
  gradient_kind[slot] = kind;
  if (kind != WENO_FACE_FULL || field < WENO_GPU_FLUX_FIELD)
    return;

  value_t *derivatives =
    gradient_derivatives + 3 * (static_cast<size_t>(dependency_begin) * NP * (FPP - 1) +
                                static_cast<size_t>(phase * (FPP - 1) + field - WENO_GPU_FLUX_FIELD) * n_dependencies);
  for (index_t dependency = 0; dependency < 3 * n_dependencies; ++dependency)
    derivatives[dependency] = 0.0;
  // the target enters every difference: its derivative is minus the sum over the supports
  value_t target_sum[3] = {0.0, 0.0, 0.0};
  for (index_t candidate = candidate_begin; candidate < candidate_end; ++candidate)
  {
    weno_candidate<NP, FPP>(w, candidate, target_value, phase, field, inverse, sigma, indicator, alpha);
    const value_t weight = alpha / alpha_sum;
    const value_t nonlinear_scale = -static_cast<value_t>(w.power) / (w.epsilon + indicator);
    for (int s = 0; s < 3; ++s)
    {
      value_t smoothness_coefficient = 0.0;
      for (int d = 0; d < 3; ++d)
        smoothness_coefficient += 2.0 * sigma[d] * inverse[3 * d + s];
      const index_t dependency = w.candidate_support_dependency[3 * candidate + s];
      for (int d = 0; d < 3; ++d)
      {
        const value_t derivative =
          weight * (inverse[3 * d + s] + (sigma[d] - limited[d]) * (nonlinear_scale * smoothness_coefficient));
        derivatives[3 * dependency + d] += derivative;
        target_sum[d] += derivative;
      }
    }
  }
  for (int d = 0; d < 3; ++d)
    derivatives[3 * target_dependency + d] -= target_sum[d];
}

template <uint8_t NP, uint8_t FPP>
void weno_device_data::reconstruct_gradients()
{
  weno_gradient_kernel<NP, FPP> KERNEL_1D_THREAD(n_fields, 256)(view, n_fields, gradient_d, gradient_kind_d,
                                                                gradient_derivatives_d);
}

// Face value of `field` of `phase` reconstructed from the target cell at the face with the given
// reference vector (a copy of its three entries in weno_device_view::face_reference, which the stores
// to the matrix then cannot make stale); `target_scale` is the derivative wrt the target's field for
// WENO_FACE_TARGET. `bound` reports a bound fallback, which the CPU engines count.
template <uint8_t NP, uint8_t FPP>
__device__ inline int weno_face_value(const weno_device_view &w, index_t target, uint8_t phase, uint8_t field,
                                      const value_t *reference, bool require_nonnegative, value_t &value,
                                      value_t &target_scale, bool &bound)
{
  value = 0.0;
  target_scale = 0.0;
  bound = false;
  const size_t slot = (static_cast<size_t>(target) * NP + phase) * FPP + field;
  const uint8_t kind = w.gradient_kind[slot];
  if (kind == WENO_FACE_INVALID)
    return WENO_FACE_INVALID;
  const value_t target_value = w.field_values[slot];
  const value_t *gradient = w.gradient + 3 * slot;
  const value_t face_value =
    target_value + (reference[0] * gradient[0] + reference[1] * gradient[1] + reference[2] * gradient[2]);
  if (kind == WENO_FACE_TARGET || !::isfinite(face_value) ||
      (w.bound_fallback && require_nonnegative && face_value < 0.0))
  {
    value = target_value;
    target_scale = 1.0;
    bound = true;
    return WENO_FACE_TARGET;
  }
  // A cell exports at most face_bound times its own value.
  const value_t face_limit = w.face_bound * ::fabs(target_value);
  if (w.face_bound > 0.0 && ::fabs(face_value) > face_limit)
  {
    const value_t face_sign = face_value < 0.0 ? -1.0 : 1.0;
    value = face_sign * face_limit;
    target_scale = face_sign * w.face_bound * (target_value < 0.0 ? -1.0 : 1.0);
    bound = true;
    return WENO_FACE_TARGET;
  }
  value = face_value;
  return WENO_FACE_FULL;
}

// Adds scale * d(face value)/d(X_dependency[v]) to equation row `eq`, column v, of the blocks of the
// target's dependencies, given the outcome of weno_face_value (kind, target_scale). `slots` are the BCSR
// block slots of the target's dependencies in the assembled row.
template <uint8_t NP, uint8_t FPP, uint8_t N_VARS>
__device__ inline void weno_scatter(const weno_device_view &w, index_t target, uint8_t phase, uint8_t field,
                                    const value_t *reference, const index_t *slots, int kind, value_t target_scale,
                                    value_t scale, uint8_t eq, uint8_t v, value_t *Jac)
{
  constexpr int N_VARS_SQ = N_VARS * N_VARS;
  if (kind == WENO_FACE_INVALID)
    return;
  const index_t dependency_begin = w.cell_dependency_offset[target];
  const index_t target_dependency = w.cell_target_dependency[target];
  auto field_derivative = [&](index_t local_dependency)
  {
    const index_t cell = w.cell_dependency_cell[dependency_begin + local_dependency];
    return w.field_derivatives[((static_cast<size_t>(cell) * NP + phase) * FPP + field) * N_VARS + v];
  };
  if (kind == WENO_FACE_TARGET)
  {
    Jac[slots[target_dependency] * N_VARS_SQ + eq * N_VARS + v] +=
      scale * target_scale * field_derivative(target_dependency);
    return;
  }
  // the bound is read once: the compiler cannot tell that the stores to Jac leave it unchanged
  const index_t n_dependencies = w.cell_dependency_offset[target + 1] - dependency_begin;
  const value_t *derivatives =
    w.gradient_derivatives + 3 * (static_cast<size_t>(dependency_begin) * NP * (FPP - 1) +
                                  static_cast<size_t>(phase * (FPP - 1) + field - WENO_GPU_FLUX_FIELD) *
                                    n_dependencies);
  for (index_t dependency = 0; dependency < n_dependencies; ++dependency)
  {
    const value_t derivative =
      (dependency == target_dependency ? 1.0 : 0.0) +
      (reference[0] * derivatives[3 * dependency] + reference[1] * derivatives[3 * dependency + 1] +
       reference[2] * derivatives[3 * dependency + 2]);
    Jac[slots[dependency] * N_VARS_SQ + eq * N_VARS + v] += scale * derivative * field_derivative(dependency);
  }
}

#endif // WENO_RECONSTRUCTION_GPU_CUH
