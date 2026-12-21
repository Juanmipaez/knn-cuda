/* cuda_util.cuh — error checking shared by every CUDA variant. */
#ifndef KNN_CUDA_UTIL_CUH
#define KNN_CUDA_UTIL_CUH

#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>

/* Wrap every CUDA runtime call: prints file:line and the error, then exits. */
#define CUDA_CHECK(call)                                                          \
    do {                                                                          \
        cudaError_t err_ = (call);                                                \
        if (err_ != cudaSuccess) {                                                \
            fprintf(stderr, "CUDA error at %s:%d: %s (%s)\n", __FILE__, __LINE__, \
                    cudaGetErrorString(err_), #call);                             \
            exit(1);                                                              \
        }                                                                         \
    } while (0)

/* Call right after a kernel launch: catches bad launch configs (async errors
 * show up at the next synchronizing CUDA_CHECK). */
#define CUDA_CHECK_LAUNCH() CUDA_CHECK(cudaGetLastError())

#endif
