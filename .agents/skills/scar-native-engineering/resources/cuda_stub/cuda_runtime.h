#pragma once
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <cmath>

#define __host__ __attribute__((host))
#define __device__ __attribute__((device))
#define __global__ __attribute__((global))
#define __shared__ __attribute__((shared))
#define __constant__ __attribute__((constant))
#define __forceinline__ inline __attribute__((always_inline))
#define __launch_bounds__(...)

#if defined(__GLIBC__) && defined(__THROW)
#define SCAR_STUB_NOEXCEPT __THROW
#else
#define SCAR_STUB_NOEXCEPT
#endif

extern "C" {
__device__ void* memcpy(void*, const void*, size_t) SCAR_STUB_NOEXCEPT;
__device__ void* memset(void*, int, size_t) SCAR_STUB_NOEXCEPT;
__device__ float fabsf(float) SCAR_STUB_NOEXCEPT;
__device__ double fabs(double) SCAR_STUB_NOEXCEPT;
__device__ float fmaxf(float, float) SCAR_STUB_NOEXCEPT;
__device__ float fminf(float, float) SCAR_STUB_NOEXCEPT;
__device__ double fmax(double, double) SCAR_STUB_NOEXCEPT;
__device__ double fmin(double, double) SCAR_STUB_NOEXCEPT;
__device__ float sqrtf(float) SCAR_STUB_NOEXCEPT;
__device__ double sqrt(double) SCAR_STUB_NOEXCEPT;
__device__ float cbrtf(float) SCAR_STUB_NOEXCEPT;
__device__ float floorf(float) SCAR_STUB_NOEXCEPT;
__device__ double floor(double) SCAR_STUB_NOEXCEPT;
__device__ float ceilf(float) SCAR_STUB_NOEXCEPT;
__device__ double ceil(double) SCAR_STUB_NOEXCEPT;
__device__ float roundf(float) SCAR_STUB_NOEXCEPT;
__device__ double round(double) SCAR_STUB_NOEXCEPT;
__device__ float truncf(float) SCAR_STUB_NOEXCEPT;
__device__ float fmaf(float, float, float) SCAR_STUB_NOEXCEPT;
__device__ double fma(double, double, double) SCAR_STUB_NOEXCEPT;
__device__ float cosf(float) SCAR_STUB_NOEXCEPT;
__device__ float sinf(float) SCAR_STUB_NOEXCEPT;
__device__ double cos(double) SCAR_STUB_NOEXCEPT;
__device__ double sin(double) SCAR_STUB_NOEXCEPT;
__device__ void sincosf(float, float*, float*) SCAR_STUB_NOEXCEPT;
__device__ float acosf(float) SCAR_STUB_NOEXCEPT;
__device__ float asinf(float) SCAR_STUB_NOEXCEPT;
__device__ float atan2f(float, float) SCAR_STUB_NOEXCEPT;
__device__ float tanhf(float) SCAR_STUB_NOEXCEPT;
__device__ float expf(float) SCAR_STUB_NOEXCEPT;
__device__ double exp(double) SCAR_STUB_NOEXCEPT;
__device__ float exp2f(float) SCAR_STUB_NOEXCEPT;
__device__ float logf(float) SCAR_STUB_NOEXCEPT;
__device__ double log(double) SCAR_STUB_NOEXCEPT;
__device__ float log2f(float) SCAR_STUB_NOEXCEPT;
__device__ float log1pf(float) SCAR_STUB_NOEXCEPT;
__device__ float powf(float, float) SCAR_STUB_NOEXCEPT;
__device__ float fmodf(float, float) SCAR_STUB_NOEXCEPT;
__device__ double fmod(double, double) SCAR_STUB_NOEXCEPT;
__device__ float ldexpf(float, int) SCAR_STUB_NOEXCEPT;
__device__ float frexpf(float, int*) SCAR_STUB_NOEXCEPT;
__device__ float copysignf(float, float) SCAR_STUB_NOEXCEPT;
__device__ float rsqrtf(float) SCAR_STUB_NOEXCEPT;
__device__ double rsqrt(double) SCAR_STUB_NOEXCEPT;
}
#if !defined(__GLIBCXX__) && (__cplusplus < 202302L)
namespace std {
__device__ inline bool isfinite(float x) { return (__builtin_fabsf(x) <= 3.402823466e+38f); }
__device__ inline bool isfinite(double x) { return (__builtin_fabs(x) <= 1.7976931348623157e+308); }
__device__ inline bool isnan(float x) { return x != x; }
__device__ inline bool isnan(double x) { return x != x; }
}
#endif

struct uint3 { unsigned int x, y, z; };
struct int3  { int x, y, z; };
struct float2 { float x, y; };
struct float4 { float x, y, z, w; };
struct uint4  { unsigned int x, y, z, w; };
struct dim3 {
    unsigned int x, y, z;
    __host__ __device__ constexpr dim3(unsigned int vx = 1, unsigned int vy = 1, unsigned int vz = 1) : x(vx), y(vy), z(vz) {}
};

extern __device__ const uint3 threadIdx;
extern __device__ const uint3 blockIdx;
extern __device__ const dim3 blockDim;
extern __device__ const dim3 gridDim;

__device__ void __syncthreads();
__device__ void __syncwarp(unsigned mask = 0xffffffffu);
__device__ void __threadfence();
__device__ void __threadfence_block();
__device__ unsigned int __float_as_uint(float x);
__device__ float __uint_as_float(unsigned int x);
__device__ int __float_as_int(float x);
__device__ float __int_as_float(int x);
__device__ unsigned long long __double_as_ull(double x);
__device__ double __ull_as_double(unsigned long long x);
__device__ long long __double_as_longlong(double x);
__device__ double __longlong_as_double(long long x);
__device__ int __double2hiint(double x);
__device__ int __double2loint(double x);
__device__ double __hiloint2double(int hi, int lo);
__device__ float __frsqrt_rn(float x);
__device__ float __fmaf_rn(float x, float y, float z);
__device__ double __fma_rn(double x, double y, double z);
__device__ int __float2int_rn(float x);
__device__ int __popc(unsigned int x);
__device__ int __popcll(unsigned long long x);
__device__ int __ffs(int x);
__device__ int __ffsll(long long x);
__device__ int __clz(int x);
__device__ int __clzll(long long x);
__device__ unsigned int __brev(unsigned int x);
__device__ unsigned int __ballot_sync(unsigned mask, int predicate);
__device__ int __any_sync(unsigned mask, int predicate);
__device__ int __all_sync(unsigned mask, int predicate);

template <typename T>
__device__ T __shfl_sync(unsigned mask, T var, int srcLane, int width = 32);
template <typename T>
__device__ T __shfl_xor_sync(unsigned mask, T var, int laneMask, int width = 32);
template <typename T>
__device__ T __shfl_down_sync(unsigned mask, T var, unsigned int delta, int width = 32);
template <typename T>
__device__ T __shfl_up_sync(unsigned mask, T var, unsigned int delta, int width = 32);

__device__ int atomicAdd(int* address, int val);
__device__ unsigned int atomicAdd(unsigned int* address, unsigned int val);
__device__ unsigned long long int atomicAdd(unsigned long long int* address, unsigned long long int val);
__device__ float atomicAdd(float* address, float val);
__device__ double atomicAdd(double* address, double val);
__device__ int atomicSub(int* address, int val);
__device__ unsigned int atomicSub(unsigned int* address, unsigned int val);
__device__ int atomicMax(int* address, int val);
__device__ unsigned int atomicMax(unsigned int* address, unsigned int val);
__device__ int atomicMin(int* address, int val);
__device__ unsigned int atomicMin(unsigned int* address, unsigned int val);
__device__ int atomicExch(int* address, int val);
__device__ unsigned int atomicExch(unsigned int* address, unsigned int val);
__device__ float atomicExch(float* address, float val);
__device__ unsigned int atomicCAS(unsigned int* address, unsigned int compare, unsigned int val);
__device__ int atomicCAS(int* address, int compare, int val);
__device__ unsigned long long int atomicCAS(unsigned long long int* address, unsigned long long int compare, unsigned long long int val);
__device__ unsigned int atomicOr(unsigned int* address, unsigned int val);
__device__ int atomicOr(int* address, int val);
__device__ unsigned int atomicAnd(unsigned int* address, unsigned int val);
__device__ int atomicAnd(int* address, int val);

enum cudaError_t {
    cudaSuccess = 0,
    cudaErrorInvalidValue = 1,
    cudaErrorMemoryAllocation = 2,
    cudaErrorNotReady = 600
};

enum cudaMemcpyKind {
    cudaMemcpyHostToHost = 0,
    cudaMemcpyHostToDevice = 1,
    cudaMemcpyDeviceToHost = 2,
    cudaMemcpyDeviceToDevice = 3,
    cudaMemcpyDefault = 4
};

#define cudaHostAllocDefault 0u
#define cudaHostAllocMapped  2u
#define cudaHostAllocPortable 1u
#define cudaEventDisableTiming 2u
#define cudaStreamNonBlocking 1u

enum cudaDeviceAttr {
    cudaDevAttrMaxSharedMemoryPerBlockOptin = 97
};
enum cudaFuncAttribute {
    cudaFuncAttributeMaxDynamicSharedMemorySize = 8
};
enum cudaLimit {
    cudaLimitStackSize = 0
};
enum cudaMemoryType {
    cudaMemoryTypeUnregistered = 0,
    cudaMemoryTypeHost = 1,
    cudaMemoryTypeDevice = 2,
    cudaMemoryTypeManaged = 3
};

typedef struct CUstream_st* cudaStream_t;
typedef struct CUevent_st* cudaEvent_t;
typedef struct CUgraph_st* cudaGraph_t;
typedef struct CUgraphExec_st* cudaGraphExec_t;
typedef struct CUgraphNode_st* cudaGraphNode_t;

enum cudaStreamCaptureMode {
    cudaStreamCaptureModeGlobal = 0,
    cudaStreamCaptureModeThreadLocal = 1,
    cudaStreamCaptureModeRelaxed = 2
};

enum cudaStreamCaptureStatus {
    cudaStreamCaptureStatusNone = 0,
    cudaStreamCaptureStatusActive = 1,
    cudaStreamCaptureStatusInvalidated = 2
};

struct cudaPointerAttributes {
    enum cudaMemoryType type;
    int device;
    void* devicePointer;
    void* hostPointer;
};

struct cudaDeviceProp {
    char name[256];
    size_t totalGlobalMem;
    size_t sharedMemPerBlock;
    size_t sharedMemPerMultiprocessor;
    int major;
    int minor;
    int multiProcessorCount;
    int warpSize;
};

extern "C" {
cudaError_t cudaConfigureCall(dim3 gridDim, dim3 blockDim, size_t sharedMem = 0, cudaStream_t stream = nullptr);
int __cudaPushCallConfiguration(dim3 gridDim, dim3 blockDim, size_t sharedMem = 0, void* stream = nullptr);
cudaError_t __cudaPopCallConfiguration(dim3* gridDim, dim3* blockDim, size_t* sharedMem, void* stream);
cudaError_t cudaLaunchKernel(const void* func, dim3 gridDim, dim3 blockDim, void** args, size_t sharedMem, cudaStream_t stream);

cudaError_t cudaMalloc(void** devPtr, size_t size);
cudaError_t cudaMallocAsync(void** devPtr, size_t size, cudaStream_t stream);
cudaError_t cudaFree(void* devPtr);
cudaError_t cudaFreeAsync(void* devPtr, cudaStream_t stream);
cudaError_t cudaHostAlloc(void** pHost, size_t size, unsigned int flags);
cudaError_t cudaMallocHost(void** ptr, size_t size);
cudaError_t cudaFreeHost(void* ptr);
cudaError_t cudaHostGetDevicePointer(void** pDevice, void* pHost, unsigned int flags);
cudaError_t cudaMemset(void* devPtr, int value, size_t count);
cudaError_t cudaMemsetAsync(void* devPtr, int value, size_t count, cudaStream_t stream = nullptr);
cudaError_t cudaMemcpy(void* dst, const void* src, size_t count, cudaMemcpyKind kind);
cudaError_t cudaMemcpyAsync(void* dst, const void* src, size_t count, cudaMemcpyKind kind, cudaStream_t stream = nullptr);
cudaError_t cudaMemcpy2DAsync(void* dst, size_t dpitch, const void* src, size_t spitch, size_t width, size_t height, cudaMemcpyKind kind, cudaStream_t stream = nullptr);
cudaError_t cudaDeviceGetAttribute(int* value, cudaDeviceAttr attr, int device);
cudaError_t cudaFuncSetAttribute(const void* func, cudaFuncAttribute attr, int value);
cudaError_t cudaDeviceGetLimit(size_t* pValue, cudaLimit limit);
cudaError_t cudaDeviceSetLimit(cudaLimit limit, size_t value);
cudaError_t cudaMemcpyToSymbol(const void* symbol, const void* src, size_t count, size_t offset = 0, cudaMemcpyKind kind = cudaMemcpyHostToDevice);
cudaError_t cudaMemcpyToSymbolAsync(const void* symbol, const void* src, size_t count, size_t offset = 0, cudaMemcpyKind kind = cudaMemcpyHostToDevice, cudaStream_t stream = nullptr);
cudaError_t cudaMemcpyFromSymbol(void* dst, const void* symbol, size_t count, size_t offset = 0, cudaMemcpyKind kind = cudaMemcpyDeviceToHost);
cudaError_t cudaDeviceSynchronize(void);
cudaError_t cudaGetLastError(void);
cudaError_t cudaPeekAtLastError(void);
const char* cudaGetErrorName(cudaError_t error);
const char* cudaGetErrorString(cudaError_t error);
cudaError_t cudaGetDeviceCount(int* count);
cudaError_t cudaGetDevice(int* device);
cudaError_t cudaSetDevice(int device);
cudaError_t cudaGetDeviceProperties(cudaDeviceProp* prop, int device);
cudaError_t cudaPointerGetAttributes(cudaPointerAttributes* attributes, const void* ptr);
cudaError_t cudaMemGetInfo(size_t* free, size_t* total);
cudaError_t cudaStreamCreate(cudaStream_t* pStream);
cudaError_t cudaStreamCreateWithFlags(cudaStream_t* pStream, unsigned int flags);
cudaError_t cudaStreamDestroy(cudaStream_t stream);
cudaError_t cudaStreamSynchronize(cudaStream_t stream);
cudaError_t cudaStreamWaitEvent(cudaStream_t stream, cudaEvent_t event, unsigned int flags = 0);
cudaError_t cudaEventCreate(cudaEvent_t* event);
cudaError_t cudaEventCreateWithFlags(cudaEvent_t* event, unsigned int flags);
cudaError_t cudaEventDestroy(cudaEvent_t event);
cudaError_t cudaEventRecord(cudaEvent_t event, cudaStream_t stream = nullptr);
cudaError_t cudaEventQuery(cudaEvent_t event);
cudaError_t cudaEventSynchronize(cudaEvent_t event);
cudaError_t cudaEventElapsedTime(float* ms, cudaEvent_t start, cudaEvent_t end);
cudaError_t cudaStreamBeginCapture(cudaStream_t stream, cudaStreamCaptureMode mode);
cudaError_t cudaStreamEndCapture(cudaStream_t stream, cudaGraph_t* pGraph);
cudaError_t cudaStreamIsCapturing(cudaStream_t stream, cudaStreamCaptureStatus* pCaptureStatus);
cudaError_t cudaGraphInstantiate(cudaGraphExec_t* pGraphExec, cudaGraph_t graph, unsigned long long flags = 0ULL);
cudaError_t cudaGraphLaunch(cudaGraphExec_t graphExec, cudaStream_t stream);
cudaError_t cudaGraphExecDestroy(cudaGraphExec_t graphExec);
cudaError_t cudaGraphDestroy(cudaGraph_t graph);
}

template <typename T>
inline cudaError_t cudaMalloc(T** devPtr, size_t size) {
    return cudaMalloc((void**)devPtr, size);
}
template <typename T>
inline cudaError_t cudaMallocAsync(T** devPtr, size_t size, cudaStream_t stream) {
    return cudaMallocAsync((void**)devPtr, size, stream);
}
template <typename T>
inline cudaError_t cudaFuncSetAttribute(T* func, cudaFuncAttribute attr, int value) {
    return cudaFuncSetAttribute((const void*)func, attr, value);
}
template <typename T>
inline cudaError_t cudaHostAlloc(T** pHost, size_t size, unsigned int flags) {
    return cudaHostAlloc((void**)pHost, size, flags);
}
template <typename T>
inline cudaError_t cudaMallocHost(T** ptr, size_t size) {
    return cudaMallocHost((void**)ptr, size);
}
