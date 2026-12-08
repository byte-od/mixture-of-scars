#pragma once
#include "cuda_fp16.h"

namespace nvcuda {
namespace wmma {

struct row_major {};
struct col_major {};
struct matrix_a {};
struct matrix_b {};
struct accumulator {};

enum layout_t {
    mem_row_major = 0,
    mem_col_major = 1
};

template <typename Use, int m, int n, int k, typename T, typename Layout = void>
struct fragment {
    static constexpr int num_elements = 8;
    T x[num_elements];
};

template <typename Use, int m, int n, int k, typename T, typename Layout>
__device__ inline void fill_fragment(fragment<Use, m, n, k, T, Layout>& f, const T& v) {
    for (int i = 0; i < fragment<Use, m, n, k, T, Layout>::num_elements; ++i) {
        f.x[i] = v;
    }
}

template <typename Use, int m, int n, int k, typename T, typename Layout>
__device__ inline void load_matrix_sync(fragment<Use, m, n, k, T, Layout>& a, const T* p, unsigned ldm) {
    (void)a;
    (void)p;
    (void)ldm;
}

template <int m, int n, int k, typename T>
__device__ inline void store_matrix_sync(T* p, const fragment<accumulator, m, n, k, T, void>& a, unsigned ldm, layout_t layout) {
    (void)p;
    (void)a;
    (void)ldm;
    (void)layout;
}

template <int m, int n, int k, typename TA, typename TB, typename TC, typename LA, typename LB>
__device__ inline void mma_sync(
    fragment<accumulator, m, n, k, TC, void>& d,
    const fragment<matrix_a, m, n, k, TA, LA>& a,
    const fragment<matrix_b, m, n, k, TB, LB>& b,
    const fragment<accumulator, m, n, k, TC, void>& c
) {
    (void)d;
    (void)a;
    (void)b;
    (void)c;
}

} // namespace wmma
} // namespace nvcuda
