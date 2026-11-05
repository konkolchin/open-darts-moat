#include "pipe_correlations.h"

#ifndef __CUDACC__
#define DARTS_CORRELATION_HD

namespace darts_pipe {
#include "pipe_correlations.inl"
} // namespace darts_pipe

#undef DARTS_CORRELATION_HD
#endif
