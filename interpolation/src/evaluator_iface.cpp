#include "evaluator_iface.h"
#include "thrust/device_vector.h"
#include <algorithm>
#include <cuda_runtime.h>
#include <stdexcept>
//#include "thrust/host_ptr.h"

#ifdef WITH_GPU
int operator_set_gradient_evaluator_cpu::evaluate_with_derivatives_d(int n_states_idxs, double *state_d, int *states_idxs_d,
                                                                     double *values_d, double *derivatives_d)
{
  const size_t n_dims = mirror_n_dims, n_ops = mirror_n_ops;
  if (n_dims == 0 || n_ops == 0)
    throw std::runtime_error(
      "operator_set_gradient_evaluator_cpu::evaluate_with_derivatives_d: "
      "call set_host_mirror_shape(n_dims, n_ops) before handing a host evaluator to a GPU engine");
  if (n_states_idxs <= 0)
    return 0;

  // the requested indices, and the states up to the largest of them
  mirror_idxs.resize(n_states_idxs);
  cudaMemcpy(mirror_idxs.data(), states_idxs_d, sizeof(int) * n_states_idxs, cudaMemcpyDeviceToHost);
  const size_t n_states = (size_t)*std::max_element(mirror_idxs.begin(), mirror_idxs.end()) + 1;
  mirror_states.resize(n_states * n_dims);
  mirror_values.resize(n_states * n_ops);
  mirror_derivatives.resize(n_states * n_ops * n_dims);
  cudaMemcpy(mirror_states.data(), state_d, sizeof(double) * mirror_states.size(), cudaMemcpyDeviceToHost);

  int ret = evaluate_with_derivatives(mirror_states, mirror_idxs, mirror_values, mirror_derivatives);
  if (ret < 0)
    return ret;

  // copy back the requested states only, one transfer per run of consecutive indices:
  // the other entries of values_d and derivatives_d belong to other operator sets
  for (size_t p = 0; p < (size_t)n_states_idxs;)
  {
    size_t q = p + 1;
    while (q < (size_t)n_states_idxs && mirror_idxs[q] == mirror_idxs[q - 1] + 1)
      q++;
    const size_t first = mirror_idxs[p], count = q - p;
    cudaMemcpy(values_d + first * n_ops, mirror_values.data() + first * n_ops,
               sizeof(double) * count * n_ops, cudaMemcpyHostToDevice);
    cudaMemcpy(derivatives_d + first * n_ops * n_dims, mirror_derivatives.data() + first * n_ops * n_dims,
               sizeof(double) * count * n_ops * n_dims, cudaMemcpyHostToDevice);
    p = q;
  }
  return ret;
}

int operator_set_gradient_evaluator_cpu::evaluate_d(double *state_d, double *values_d)
{
  if (mirror_n_dims == 0 || mirror_n_ops == 0)
    throw std::runtime_error(
      "operator_set_gradient_evaluator_cpu::evaluate_d: "
      "call set_host_mirror_shape(n_dims, n_ops) before handing a host evaluator to a GPU engine");
  std::vector<double> state(mirror_n_dims), values(mirror_n_ops);
  cudaMemcpy(state.data(), state_d, sizeof(double) * state.size(), cudaMemcpyDeviceToHost);
  int ret = evaluate(state, values);
  cudaMemcpy(values_d, values.data(), sizeof(double) * values.size(), cudaMemcpyHostToDevice);
  return ret;
}

int operator_set_gradient_evaluator_gpu::evaluate(const std::vector<double> &state, std::vector<double> &values)
{
  // Send input data to device
  timer->start();
  timer->node["copy to device"].start();
  thrust::device_vector<double> state_d(state);

  // Allocate device output data
  thrust::device_vector<double> values_d;
  values_d.resize(values.size());

  timer->node["copy to device"].stop();
  timer->stop();
  int ret = evaluate_d(thrust::raw_pointer_cast(state_d.data()),
                       thrust::raw_pointer_cast(values_d.data()));
  timer->start();
  timer->node["copy to host"].start();

  // Send output data to host
  thrust::copy(values_d.begin(), values_d.end(), values.begin());

  timer->node["copy to host"].stop();
  timer->stop();
  return ret;
}

int operator_set_gradient_evaluator_gpu::evaluate_with_derivatives(const std::vector<double> &states,
                                                                   const std::vector<int> &states_idxs,
                                                                   std::vector<double> &values,
                                                                   std::vector<double> &derivatives)
{
  // Send input data to device
  timer->start();
  timer->node["copy to device"].start();
  thrust::device_vector<double> states_d(states);
  thrust::device_vector<int> states_idxs_d(states_idxs);

  // Allocate device output data
  thrust::device_vector<double> values_d;
  thrust::device_vector<double> derivatives_d;
  values_d.resize(values.size());
  derivatives_d.resize(derivatives.size());

  timer->node["copy to device"].stop();
  timer->stop();
  int ret = evaluate_with_derivatives_d(states_idxs.size(), thrust::raw_pointer_cast(states_d.data()),
                                        thrust::raw_pointer_cast(states_idxs_d.data()),
                                        thrust::raw_pointer_cast(values_d.data()),
                                        thrust::raw_pointer_cast(derivatives_d.data()));
  timer->start();
  timer->node["copy to host"].start();

  // Send output data to host
  thrust::copy(values_d.begin(), values_d.end(), values.begin());
  thrust::copy(derivatives_d.begin(), derivatives_d.end(), derivatives.begin());

  timer->node["copy to host"].stop();
  timer->stop();
  return ret;
}

#endif
