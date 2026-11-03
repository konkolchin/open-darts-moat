#ifndef WENO_RECONSTRUCTION_HPP
#define WENO_RECONSTRUCTION_HPP

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>

#include "conn_mesh.h"
#include "globals.h"

// WENO2 reconstruction of one-sided face values from cell-centred fields, shared by the
// TPFA and MPFA Super CPU engines. Geometry and scatter indices are owned by conn_mesh.

// A candidate has at most three scalar dependencies in addition to the target cell. The
// setup-time cap is validated against these constants, which keeps the assembly allocation-free.
constexpr size_t WENO_MAX_CANDIDATES = 64;
constexpr size_t WENO_MAX_DEPENDENCIES = 1 + 3 * WENO_MAX_CANDIDATES;

struct WenoReconstruction
{
  value_t value = 0.0;
  index_t n_dependencies = 0;
  std::array<value_t, WENO_MAX_DEPENDENCIES> derivative{};
  bool bound_fallback = false;
};

inline void weno_check_setup(const conn_mesh* mesh, const sim_params* params, bool adjoint)
{
  if (params->transport_scheme != sim_params::WENO2)
  {
    if (mesh->weno_enabled)
      throw std::invalid_argument("WENO geometry was attached while the transport scheme is SPU");
    return;
  }
  if (!mesh->weno_enabled || !mesh->weno_finalized)
    throw std::invalid_argument("WENO2 requires finalized static geometry on conn_mesh");
  if (!(params->weno_epsilon > 0.0) || !std::isfinite(params->weno_epsilon) ||
      params->weno_power <= 0)
    throw std::invalid_argument("WENO2 epsilon and nonlinear-weight power must be positive");
  if (adjoint)
    throw std::invalid_argument("WENO2 adjoint/history-matching assembly is not implemented");
  for (index_t cell = 0; cell < mesh->n_res_blocks; ++cell)
  {
    const index_t candidate_count = mesh->weno_cell_candidate_offset[cell + 1] -
                                    mesh->weno_cell_candidate_offset[cell];
    const index_t dependency_count = mesh->weno_cell_dependency_offset[cell + 1] -
                                     mesh->weno_cell_dependency_offset[cell];
    if (candidate_count > static_cast<index_t>(WENO_MAX_CANDIDATES) ||
        dependency_count > static_cast<index_t>(WENO_MAX_DEPENDENCIES))
      throw std::invalid_argument("WENO2 setup exceeds the native fixed-size reconstruction limits");
  }
}

// Field layout per cell and phase: lambda, lambda * beta[NE] and, with POTENTIAL, lambda * rho.
template <uint8_t NP, uint8_t NE, uint8_t N_VARS, uint16_t N_OPS, uint16_t FLUX_OP, uint16_t LAMBDA_OP,
          uint16_t GRAV_OP, bool POTENTIAL>
void weno_prepare_fields(index_t n_res_blocks, const std::vector<value_t>& op_vals_arr,
                         const std::vector<value_t>& op_ders_arr, std::vector<value_t>& values,
                         std::vector<value_t>& derivatives)
{
  const uint8_t fields_per_phase = 1 + NE + (POTENTIAL ? 1 : 0);
  const size_t n_fields = static_cast<size_t>(n_res_blocks) * NP * fields_per_phase;
  values.resize(n_fields);
  derivatives.resize(n_fields * N_VARS);

  for (index_t cell = 0; cell < n_res_blocks; ++cell)
  {
    for (uint8_t phase = 0; phase < NP; ++phase)
    {
      const size_t field_base = (static_cast<size_t>(cell) * NP + phase) * fields_per_phase;
      const index_t lambda_op = cell * N_OPS + LAMBDA_OP + phase;
      const value_t lambda = op_vals_arr[lambda_op];
      values[field_base] = lambda;
      for (uint8_t variable = 0; variable < N_VARS; ++variable)
        derivatives[field_base * N_VARS + variable] = op_ders_arr[lambda_op * N_VARS + variable];

      for (uint8_t equation = 0; equation < NE; ++equation)
      {
        const index_t flux_op = cell * N_OPS + FLUX_OP + phase * NE + equation;
        const value_t flux = op_vals_arr[flux_op];
        const size_t field = field_base + 1 + equation;
        values[field] = lambda * flux;
        for (uint8_t variable = 0; variable < N_VARS; ++variable)
          derivatives[field * N_VARS + variable] =
            flux * op_ders_arr[lambda_op * N_VARS + variable] +
            lambda * op_ders_arr[flux_op * N_VARS + variable];
      }

      if constexpr (POTENTIAL)
      {
        const index_t density_op = cell * N_OPS + GRAV_OP + phase;
        const value_t density = op_vals_arr[density_op];
        const size_t field = field_base + 1 + NE;
        values[field] = lambda * density;
        for (uint8_t variable = 0; variable < N_VARS; ++variable)
          derivatives[field * N_VARS + variable] =
            density * op_ders_arr[lambda_op * N_VARS + variable] +
            lambda * op_ders_arr[density_op * N_VARS + variable];
      }
    }
  }
}

template <uint8_t NP, uint8_t FIELDS_PER_PHASE>
bool weno_reconstruct_scalar(const conn_mesh* mesh, const sim_params* params,
                             const std::vector<value_t>& field_values, index_t target_cell,
                             uint8_t phase, uint8_t field, const value_t* candidate_face_coefficient,
                             bool require_nonnegative, bool need_derivatives, WenoReconstruction& result)
{
  result.value = 0.0;
  result.n_dependencies = 0;
  result.bound_fallback = false;

  if (target_cell < 0 || target_cell >= mesh->n_res_blocks || phase >= NP ||
      field >= FIELDS_PER_PHASE || !mesh->weno_cell_status[target_cell])
    return false;

  const index_t candidate_begin = mesh->weno_cell_candidate_offset[target_cell];
  const index_t candidate_end = mesh->weno_cell_candidate_offset[target_cell + 1];
  const index_t dependency_begin = mesh->weno_cell_dependency_offset[target_cell];
  const index_t dependency_end = mesh->weno_cell_dependency_offset[target_cell + 1];
  const index_t n_candidates = candidate_end - candidate_begin;
  const index_t n_dependencies = dependency_end - dependency_begin;
  const index_t target_dependency = mesh->weno_cell_target_dependency[target_cell];
  if (n_candidates <= 0 || n_candidates > static_cast<index_t>(WENO_MAX_CANDIDATES) ||
      n_dependencies <= 0 || n_dependencies > static_cast<index_t>(WENO_MAX_DEPENDENCIES) ||
      target_dependency < 0 || target_dependency >= n_dependencies)
    return false;

  const auto field_index = [phase, field](index_t cell)
  {
    return (static_cast<size_t>(cell) * NP + phase) * FIELDS_PER_PHASE + field;
  };
  const value_t target_value = field_values[field_index(target_cell)];
  result.n_dependencies = n_dependencies;

  auto use_target_value = [&]()
  {
    result.value = target_value;
    if (need_derivatives)
    {
      std::fill_n(result.derivative.begin(), n_dependencies, 0.0);
      result.derivative[target_dependency] = 1.0;
    }
  };

  // Only the used prefixes are written before they are read, so these fixed-size
  // scratch arrays are intentionally left uninitialized (avoids a per-call
  // memset of the full WENO_MAX_* capacity in the assembly hot loop).
  std::array<value_t, WENO_MAX_CANDIDATES> candidate_value;
  std::array<value_t, WENO_MAX_CANDIDATES> indicator;
  std::array<value_t, WENO_MAX_CANDIDATES> weight;
  std::array<value_t, 3 * WENO_MAX_CANDIDATES> sigma;
  value_t alpha_sum = 0.0;

  for (index_t local_candidate = 0; local_candidate < n_candidates; ++local_candidate)
  {
    const index_t candidate = candidate_begin + local_candidate;
    value_t difference[3];
    for (index_t support = 0; support < 3; ++support)
    {
      const index_t support_cell = mesh->weno_candidate_support_cell[3 * candidate + support];
      difference[support] = field_values[field_index(support_cell)] - target_value;
    }

    value_t smoothness = 0.0;
    value_t face_value = target_value;
    for (index_t direction = 0; direction < 3; ++direction)
    {
      value_t slope = 0.0;
      for (index_t support = 0; support < 3; ++support)
        slope += mesh->weno_candidate_inverse[9 * candidate + 3 * direction + support] * difference[support];
      sigma[3 * local_candidate + direction] = slope;
      smoothness += slope * slope;
    }
    for (index_t support = 0; support < 3; ++support)
      face_value += candidate_face_coefficient[3 * local_candidate + support] *
                    difference[support];
    candidate_value[local_candidate] = face_value;
    indicator[local_candidate] = smoothness;

    const value_t denominator = params->weno_epsilon + smoothness;
    value_t denominator_power = 1.0;
    for (index_t exponent = 0; exponent < params->weno_power; ++exponent)
      denominator_power *= denominator;
    const value_t alpha = mesh->weno_candidate_gamma[candidate] / denominator_power;
    weight[local_candidate] = alpha;
    alpha_sum += alpha;
  }

  if (!(alpha_sum > 0.0) || !std::isfinite(alpha_sum))
  {
    use_target_value();
    result.bound_fallback = true;
    return false;
  }

  value_t face_value = 0.0;
  for (index_t local_candidate = 0; local_candidate < n_candidates; ++local_candidate)
  {
    weight[local_candidate] /= alpha_sum;
    face_value += weight[local_candidate] * candidate_value[local_candidate];
  }

  if (!std::isfinite(face_value) ||
      (params->weno_bound_fallback && require_nonnegative && face_value < 0.0))
  {
    use_target_value();
    result.bound_fallback = true;
    return false;
  }

  // A cell exports at most weno_face_bound times its own value. A plane through the neighbours
  // would otherwise keep draining a cell whose phase is immobile, which upstream weighting cannot do.
  const value_t face_limit = params->weno_face_bound * std::abs(target_value);
  if (params->weno_face_bound > 0.0 && std::abs(face_value) > face_limit)
  {
    const value_t face_sign = face_value < 0.0 ? -1.0 : 1.0;
    result.value = face_sign * face_limit;
    result.bound_fallback = true;
    if (need_derivatives)
    {
      std::fill_n(result.derivative.begin(), n_dependencies, 0.0);
      result.derivative[target_dependency] =
        face_sign * params->weno_face_bound * (target_value < 0.0 ? -1.0 : 1.0);
    }
    return true;
  }
  result.value = face_value;

  // The reconstructed value alone is needed for fields consumed only by output
  // quantities (e.g. phase mobility for CFL/velocity), so skip the analytic
  // sensitivities entirely when the caller does not scatter them.
  if (!need_derivatives)
    return true;

  // d(sum_k w_k q_k) = sum_k w_k dq_k +
  //                     sum_k w_k (q_k - q_face) r_k.
  // Each candidate touches at most the target and its three supports, so merge
  // those local coefficients instead of allocating a candidates-by-dependencies matrix.
  std::fill_n(result.derivative.begin(), n_dependencies, 0.0);
  for (index_t local_candidate = 0; local_candidate < n_candidates; ++local_candidate)
  {
    const index_t candidate = candidate_begin + local_candidate;
    index_t local_dependency[4] = {target_dependency, -1, -1, -1};
    value_t candidate_derivative[4] = {1.0, 0.0, 0.0, 0.0};
    value_t indicator_derivative[4] = {0.0, 0.0, 0.0, 0.0};
    index_t coefficient_count = 1;

    auto accumulate_coefficient = [&](index_t dependency, value_t candidate_coefficient,
                                      value_t indicator_coefficient)
    {
      for (index_t coefficient = 0; coefficient < coefficient_count; ++coefficient)
      {
        if (local_dependency[coefficient] == dependency)
        {
          candidate_derivative[coefficient] += candidate_coefficient;
          indicator_derivative[coefficient] += indicator_coefficient;
          return;
        }
      }
      local_dependency[coefficient_count] = dependency;
      candidate_derivative[coefficient_count] = candidate_coefficient;
      indicator_derivative[coefficient_count] = indicator_coefficient;
      ++coefficient_count;
    };

    for (index_t support = 0; support < 3; ++support)
    {
      const value_t face_coefficient =
        candidate_face_coefficient[3 * local_candidate + support];
      value_t smoothness_coefficient = 0.0;
      for (index_t direction = 0; direction < 3; ++direction)
      {
        const value_t inverse = mesh->weno_candidate_inverse[9 * candidate + 3 * direction + support];
        smoothness_coefficient += 2.0 * sigma[3 * local_candidate + direction] * inverse;
      }
      accumulate_coefficient(target_dependency, -face_coefficient, -smoothness_coefficient);
      accumulate_coefficient(mesh->weno_candidate_support_dependency[3 * candidate + support],
                             face_coefficient, smoothness_coefficient);
    }

    const value_t nonlinear_scale =
      -static_cast<value_t>(params->weno_power) /
      (params->weno_epsilon + indicator[local_candidate]);
    for (index_t coefficient = 0; coefficient < coefficient_count; ++coefficient)
    {
      const index_t dependency = local_dependency[coefficient];
      const value_t r = nonlinear_scale * indicator_derivative[coefficient];
      result.derivative[dependency] += weight[local_candidate] *
        (candidate_derivative[coefficient] +
         (candidate_value[local_candidate] - face_value) * r);
    }
  }
  return true;
}

#endif // WENO_RECONSTRUCTION_HPP
