#include "pipe_heat_transfer.h"

#ifndef __CUDACC__
#define DARTS_HEAT_HD

namespace darts_pipe {
#include "pipe_heat_transfer.inl"
} // namespace darts_pipe

#undef DARTS_HEAT_HD
#endif
