#ifndef OD_HIP_THRUST_CUDA_MEMORY_RESOURCE_H
#define OD_HIP_THRUST_CUDA_MEMORY_RESOURCE_H

// rocThrust's thrust/system/cuda/error.h is the CUDA error path and does not
// compile under HIP. The interpolator only needs pinned host memory; map that
// name onto the HIP system.

#include <thrust/system/hip/memory_resource.h>

namespace thrust
{
namespace cuda
{
using universal_host_pinned_memory_resource =
    thrust::system::hip::universal_host_pinned_memory_resource;
} // namespace cuda
} // namespace thrust

#endif
