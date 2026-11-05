#include "pipe_kernels.h"

#ifndef __CUDACC__
#define DARTS_PIPE_HD

namespace darts_pipe {
#include "pipe_kernels.inl"
} // namespace darts_pipe

#undef DARTS_PIPE_HD
#endif
