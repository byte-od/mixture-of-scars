#pragma once
#include "cuda_runtime.h"

struct __half {
    unsigned short __x;
    __host__ __device__ __half() : __x(0) {}
};
typedef __half half;
__host__ __device__ inline __half __float2half(float) { return __half(); }
__host__ __device__ inline float __half2float(__half) { return 0.0f; }
