#ifndef GPU_ASSEMBLY_TOOLS_CUH
#define GPU_ASSEMBLY_TOOLS_CUH

#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>

#include "globals.h"

// Helpers shared by the GPU assembly kernels of the TPFA and MPFA engines.

// Raises *bits to the bit pattern of the largest positive value of the calling threads (NaN ignored), which must pass
// the same address. They reduce first and issue one integer atomicMax: non-negative doubles order like their bits.
__device__ inline void atomic_max_positive(unsigned long long *bits, value_t value)
{
  namespace cg = cooperative_groups;
  const cg::coalesced_group active = cg::coalesced_threads();
  const value_t largest = cg::reduce(active, value > 0.0 ? value : 0.0, cg::greater<value_t>());
  if (active.thread_rank() == 0 && largest > 0.0)
    atomicMax(bits, static_cast<unsigned long long>(__double_as_longlong(largest)));
}

#endif // GPU_ASSEMBLY_TOOLS_CUH
