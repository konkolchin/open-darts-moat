#ifndef OD_HIP_CUBLAS_V2_H
#define OD_HIP_CUBLAS_V2_H

// hipBLAS for the AMD GPU build. Shared solver sources still call cublasDdot
// and the rest; this header binds those names to hipBLAS.

#ifndef __HIP_PLATFORM_AMD__
#define __HIP_PLATFORM_AMD__
#endif
#include <hipblas/hipblas.h>

using cublasHandle_t = hipblasHandle_t;
using cublasStatus_t = hipblasStatus_t;

#define CUBLAS_STATUS_SUCCESS HIPBLAS_STATUS_SUCCESS
#define CUBLAS_OP_N HIPBLAS_OP_N
#define CUBLAS_OP_T HIPBLAS_OP_T

#define cublasCreate hipblasCreate
#define cublasDestroy hipblasDestroy
#define cublasSetPointerMode hipblasSetPointerMode
#define cublasGetPointerMode hipblasGetPointerMode
#define cublasSetStream hipblasSetStream
#define cublasGetStream hipblasGetStream
#define cublasDcopy hipblasDcopy
#define cublasDscal hipblasDscal
#define cublasDaxpy hipblasDaxpy
#define cublasDdot hipblasDdot
#define cublasDnrm2 hipblasDnrm2
#define cublasDgemv hipblasDgemv
#define cublasIdamax hipblasIdamax
#define cublasGetVector hipblasGetVector
#define cublasSetVector hipblasSetVector

#endif
