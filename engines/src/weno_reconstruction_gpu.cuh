#ifndef WENO_RECONSTRUCTION_GPU_CUH
#define WENO_RECONSTRUCTION_GPU_CUH

#include <cstdint>

#include "conn_mesh.h"
#include "globals.h"
#include "gpu_tools.h"

// Device version of the WENO2 face reconstruction of weno_reconstruction.hpp, shared by the
// TPFA and MPFA GPU engines. The algorithm, its fallbacks and the order of the face-value sum
// follow weno_reconstruct_scalar; the candidates are recomputed in every pass instead of being
// kept in per-thread arrays, and each pass adds the derivatives of one equation with respect to one variable.

// Field slots per cell and phase, as in weno_prepare_fields: lambda, lambda * beta[NE], lambda * rho.
constexpr uint8_t WENO_GPU_LAMBDA_FIELD = 0;
constexpr uint8_t WENO_GPU_FLUX_FIELD = 1;

// Outcome of a face reconstruction.
enum weno_face_kind : int
{
  WENO_FACE_INVALID = 0,  // no reconstruction: value 0, no derivatives (as the CPU engines)
  WENO_FACE_FULL = 1,     // weighted candidates: derivatives over the dependencies of the target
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
  const index_t *coefficient_offset[2] = {nullptr, nullptr};
  const value_t *coefficient[2] = {nullptr, nullptr};   // 3 per candidate of the target
  const index_t *dependency_offset[2] = {nullptr, nullptr};
  const index_t *dependency_slot[2] = {nullptr, nullptr}; // BCSR block slot in the connection's row
  value_t epsilon = 0.0;
  value_t face_bound = 0.0;
  int power = 0;
  bool bound_fallback = false;
  const value_t *field_values = nullptr;      // [n_res_blocks * NP * FPP]
  const value_t *field_derivatives = nullptr; // [n_res_blocks * NP * FPP * N_VARS]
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
    view.coefficient_offset[0] = upload_one(mesh->weno_connection_candidate_coefficient_offset_m);
    view.coefficient_offset[1] = upload_one(mesh->weno_connection_candidate_coefficient_offset_p);
    view.coefficient[0] = upload_one(mesh->weno_connection_candidate_coefficient_m);
    view.coefficient[1] = upload_one(mesh->weno_connection_candidate_coefficient_p);
    view.dependency_offset[0] = upload_one(mesh->weno_connection_dependency_offset_m);
    view.dependency_offset[1] = upload_one(mesh->weno_connection_dependency_offset_p);
    view.dependency_slot[0] = upload_one(mesh->weno_connection_dependency_slot_m);
    view.dependency_slot[1] = upload_one(mesh->weno_connection_dependency_slot_p);
    set_parameters(params);

    const size_t n_fields = static_cast<size_t>(mesh->n_res_blocks) * NP * FPP;
    allocate_device_data(&field_values_d, static_cast<int>(n_fields));
    allocate_device_data(&field_derivatives_d, static_cast<int>(n_fields * N_VARS));
    allocate_device_data(&counters_d, 2);
    cudaMemset(counters_d, 0, 2 * sizeof(unsigned long long));
    view.field_values = field_values_d;
    view.field_derivatives = field_derivatives_d;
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
    free_device_data(field_values_d);
    free_device_data(field_derivatives_d);
    if (counters_d)
      cudaFree(counters_d);
  }

private:
  std::vector<void *> owned;
  value_t *field_values_d = nullptr;
  value_t *field_derivatives_d = nullptr;
  unsigned long long *counters_d = nullptr;

  template <typename T>
  const T *upload_one(const std::vector<T> &host)
  {
    if (host.empty())
      return nullptr;
    T *device = nullptr;
    allocate_device_data(&device, static_cast<int>(host.size()));
    copy_data_to_device(host.data(), device, static_cast<int>(host.size()));
    owned.push_back(device);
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

// Candidate k of the target: its face value, smoothness indicator, slopes and unnormalised weight.
template <uint8_t NP, uint8_t FPP>
__device__ inline void weno_candidate(const weno_device_view &w, index_t candidate, const value_t *face_coefficient,
                                      index_t local_candidate, value_t target_value, uint8_t phase, uint8_t field,
                                      value_t &face_value, value_t &indicator, value_t sigma[3], value_t &alpha)
{
  value_t difference[3];
  for (int s = 0; s < 3; ++s)
  {
    const index_t cell = w.candidate_support_cell[3 * candidate + s];
    difference[s] = w.field_values[(static_cast<size_t>(cell) * NP + phase) * FPP + field] - target_value;
  }
  value_t smoothness = 0.0;
  face_value = target_value;
  for (int d = 0; d < 3; ++d)
  {
    value_t slope = 0.0;
    for (int s = 0; s < 3; ++s)
      slope += w.candidate_inverse[9 * candidate + 3 * d + s] * difference[s];
    sigma[d] = slope;
    smoothness += slope * slope;
  }
  for (int s = 0; s < 3; ++s)
    face_value += face_coefficient[3 * local_candidate + s] * difference[s];
  indicator = smoothness;
  const value_t denominator = w.epsilon + smoothness;
  value_t denominator_power = 1.0;
  for (int e = 0; e < w.power; ++e)
    denominator_power *= denominator;
  alpha = w.candidate_gamma[candidate] / denominator_power;
}

// Face value of `field` of `phase` reconstructed from the target cell; `target_scale` is the
// derivative wrt the target's field for WENO_FACE_TARGET. `bound` reports a bound fallback, which the
// CPU engines count.
template <uint8_t NP, uint8_t FPP>
__device__ int weno_face_value(const weno_device_view &w, index_t target, uint8_t phase, uint8_t field,
                               const value_t *face_coefficient, bool require_nonnegative, value_t &value,
                               value_t &target_scale, value_t &alpha_sum, bool &bound)
{
  value = 0.0;
  target_scale = 0.0;
  alpha_sum = 0.0;
  bound = false;
  if (target < 0 || target >= w.n_res_blocks || !w.cell_status[target])
    return WENO_FACE_INVALID;
  const index_t candidate_begin = w.cell_candidate_offset[target];
  const index_t n_candidates = w.cell_candidate_offset[target + 1] - candidate_begin;
  const index_t n_dependencies = w.cell_dependency_offset[target + 1] - w.cell_dependency_offset[target];
  const index_t target_dependency = w.cell_target_dependency[target];
  if (n_candidates <= 0 || n_dependencies <= 0 || target_dependency < 0 || target_dependency >= n_dependencies)
    return WENO_FACE_INVALID;

  const value_t target_value = w.field_values[(static_cast<size_t>(target) * NP + phase) * FPP + field];
  value_t candidate_value, indicator, sigma[3], alpha;
  for (index_t k = 0; k < n_candidates; ++k)
  {
    weno_candidate<NP, FPP>(w, candidate_begin + k, face_coefficient, k, target_value, phase, field,
                            candidate_value, indicator, sigma, alpha);
    alpha_sum += alpha;
  }
  if (!(alpha_sum > 0.0) || !::isfinite(alpha_sum))
  {
    value = target_value;
    target_scale = 1.0;
    bound = true;
    return WENO_FACE_TARGET;
  }
  value_t face_value = 0.0;
  for (index_t k = 0; k < n_candidates; ++k)
  {
    weno_candidate<NP, FPP>(w, candidate_begin + k, face_coefficient, k, target_value, phase, field,
                            candidate_value, indicator, sigma, alpha);
    face_value += (alpha / alpha_sum) * candidate_value;
  }
  if (!::isfinite(face_value) || (w.bound_fallback && require_nonnegative && face_value < 0.0))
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
// target's dependencies, given the outcome of weno_face_value (kind, face value, target_scale,
// alpha_sum). `slots` are the BCSR block slots of the target's dependencies in the assembled row.
template <uint8_t NP, uint8_t FPP, uint8_t N_VARS>
__device__ void weno_scatter(const weno_device_view &w, index_t target, uint8_t phase, uint8_t field,
                             const value_t *face_coefficient, const index_t *slots, int kind, value_t face_value,
                             value_t target_scale, value_t alpha_sum, value_t scale, uint8_t eq, uint8_t v,
                             value_t *Jac)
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
  const index_t target_position = slots[target_dependency] * N_VARS_SQ + eq * N_VARS + v;
  if (kind == WENO_FACE_TARGET)
  {
    Jac[target_position] += scale * target_scale * field_derivative(target_dependency);
    return;
  }

  // d(sum_k w_k q_k) = sum_k w_k dq_k + sum_k w_k (q_k - q_face) r_k, as weno_reconstruct_scalar; the
  // target's terms are summed over the candidates and added once.
  const index_t candidate_begin = w.cell_candidate_offset[target];
  const index_t n_candidates = w.cell_candidate_offset[target + 1] - candidate_begin;
  const value_t target_value = w.field_values[(static_cast<size_t>(target) * NP + phase) * FPP + field];
  value_t candidate_value, indicator, sigma[3], alpha;
  value_t target_sum = 0.0;
  for (index_t k = 0; k < n_candidates; ++k)
  {
    const index_t candidate = candidate_begin + k;
    weno_candidate<NP, FPP>(w, candidate, face_coefficient, k, target_value, phase, field, candidate_value,
                            indicator, sigma, alpha);
    const value_t weight = alpha / alpha_sum;
    const value_t nonlinear_scale = -static_cast<value_t>(w.power) / (w.epsilon + indicator);
    const value_t spread = candidate_value - face_value;
    // the target enters the candidate value with 1 - sum of the face coefficients and every difference
    value_t target_candidate = 1.0, target_indicator = 0.0;
    for (int s = 0; s < 3; ++s)
    {
      const value_t face_coefficient_s = face_coefficient[3 * k + s];
      value_t smoothness_coefficient = 0.0;
      for (int d = 0; d < 3; ++d)
        smoothness_coefficient += 2.0 * sigma[d] * w.candidate_inverse[9 * candidate + 3 * d + s];
      target_candidate -= face_coefficient_s;
      target_indicator -= smoothness_coefficient;
      const index_t dependency = w.candidate_support_dependency[3 * candidate + s];
      const value_t derivative = weight * (face_coefficient_s + spread * (nonlinear_scale * smoothness_coefficient));
      if (dependency == target_dependency)
        target_sum += derivative;
      else
        Jac[slots[dependency] * N_VARS_SQ + eq * N_VARS + v] += scale * derivative * field_derivative(dependency);
    }
    target_sum += weight * (target_candidate + spread * (nonlinear_scale * target_indicator));
  }
  Jac[target_position] += scale * target_sum * field_derivative(target_dependency);
}

#endif // WENO_RECONSTRUCTION_GPU_CUH
