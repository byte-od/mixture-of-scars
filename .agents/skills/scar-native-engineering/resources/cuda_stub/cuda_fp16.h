#pragma once
#include "cuda_runtime.h"

struct __half {
    unsigned short __x;
    __host__ __device__ __half() : __x(0) {}
};
typedef __half half;
__host__ __device__ inline __half __float2half(float) { return __half(); }
__host__ __device__ inline __half __float2half_rn(float) { return __half(); }
__host__ __device__ inline float __half2float(__half) { return 0.0f; }
__host__ __device__ inline unsigned short __half_as_ushort(__half h) { return h.__x; }
__host__ __device__ inline __half __ushort_as_half(unsigned short u) { __half h; h.__x = u; return h; }
