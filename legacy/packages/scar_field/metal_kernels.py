"""Native Apple Metal Shading Language (`MSL`) Kernels for `ScarField` & `ScarCodec`.

Implements Zero-Sync (`WATCH_OPS == []`), Zero-Gaussian, `@torch.no_grad()`, FTZ-immune
integer-bit Sterbenz-Dekker `2^E` arithmetic and fused small-matrix linalg / `E8` /
`2-bit` Ternary / `Cayley-Woodbury` / `Halley` / `WY` / `Tsallis-1.5` / `F2` kernels
compiled lazily via `torch.mps.compile_shader`.

ABI Note (PyTorch `torch.mps.compile_shader`):
  PyTorch serializes Python integer tuple arguments as 64-bit `int64_t` (`long4`), NOT
  32-bit `uint4`. Every kernel in this module therefore uses individual scalar parameters
  (`constant uint&`, `constant int&`, `constant float&`) and 0-D device tensor pointers
  (`device const float*`, `device const int*`), never `constant uint4&` / `int4&`.
"""

from __future__ import annotations

import math
import threading
from typing import Any, Callable, Dict, Optional, Tuple, Union

import torch

from scar_field.triton_kernels import (
    _TRITON_AVAILABLE,
    triton_c1_cap_post_dot_2e,
    triton_cayley_woodbury_deriv_step,
    triton_cayley_woodbury_step,
    triton_jacobi_eigh_sym,
    triton_one_sided_jacobi_svd_k64,
    triton_qr_factorize_k64,
    triton_qr_mgs2_k64,
    triton_riemannian_exp_retract_2d,
    triton_saddle_probe_uv_bwd,
    triton_squash_uv_norm_2e_bwd,
    triton_unit_rows_2e_bwd,
    triton_unit_rows_2e_fwd,
    triton_unit_tril_inv_k64,
    tsallis15_spherical_cap_probs_fast,
    _cuda_tc_dtype,
)

_SHADER_LOCK = threading.RLock()
_SHADER_LIBS: Dict[str, Any] = {}
_MSL_SUPPORTED: bool = bool(
    hasattr(torch, "mps")
    and hasattr(torch.mps, "compile_shader")
    and hasattr(torch.backends, "mps")
    and torch.backends.mps.is_available()
)
_DUMMY_BUF_CACHE: Dict[Tuple[Optional[int], torch.dtype], torch.Tensor] = {}
_MSL_FLOAT_DTYPES = (torch.float32, torch.float16, torch.bfloat16)


def _get_dummy_buf(dev: torch.device, dtype: torch.dtype) -> torch.Tensor:
    key = (dev.index, dtype)
    buf = _DUMMY_BUF_CACHE.get(key)
    if buf is None or buf.device != dev:
        buf = torch.zeros((1,), dtype=dtype, device=dev)
        _DUMMY_BUF_CACHE[key] = buf
    return buf


def _get_shader_lib(family: str, source_builder: Callable[[], str]) -> Any:
    lib = _SHADER_LIBS.get(family)
    if lib is not None:
        return lib
    with _SHADER_LOCK:
        lib = _SHADER_LIBS.get(family)
        if lib is None:
            lib = torch.mps.compile_shader(source_builder())
            _SHADER_LIBS[family] = lib
        return lib


def _tg_size_for_dim(dim: int, max_tg: int = 256) -> int:
    if dim <= 128:
        return 32
    if dim <= 256:
        return min(64, max_tg)
    if dim <= 512:
        return min(128, max_tg)
    return max_tg


_MSL_COMMON_2E_HEADER = r"""
#include <metal_stdlib>
using namespace metal;

constant float SCAR_PI_F = 3.14159265358979323846f;
constant float SCAR_FLT_MAX_F = 3.4028234663852886e+38f;

inline bool scar_decode_f32(float x, thread uint& sign_out, thread int& exp_out, thread uint& mant_out) {
    uint b = as_type<uint>(x);
    sign_out = b & 0x80000000u;
    uint abs_b = b & 0x7FFFFFFFu;
    if (abs_b == 0u || abs_b >= 0x7F800000u) return false;
    if (abs_b >= 0x00800000u) {
        exp_out = int(abs_b >> 23) - 127;
        mant_out = abs_b & 0x007FFFFFu;
    } else {
        int lz = int(clz(abs_b)); // in [9, 31]
        exp_out = -118 - lz;      // in [-149, -127]
        mant_out = (abs_b << uint(lz - 8)) & 0x007FFFFFu;
    }
    return true;
}

inline float scar_ldexp_f32_parts(uint sign_bit, int e_in, uint mant, int shift, bool clamp_fmax = true) {
    int new_be = e_in + shift + 127;
    if (new_be >= 255) {
        return as_type<float>(sign_bit | (clamp_fmax ? 0x7F7FFFFFu : 0x7F800000u));
    }
    if (new_be >= 1) {
        return as_type<float>(sign_bit | (uint(new_be) << 23) | mant);
    }
    if (new_be > -24) {
        uint full_m = 0x00800000u | mant;
        uint rsh = uint(1 - new_be);
        uint q = full_m >> rsh;
        uint half_b = 1u << (rsh - 1u);
        uint rem = full_m & ((1u << rsh) - 1u);
        if (rem > half_b || (rem == half_b && (q & 1u) != 0u)) q += 1u;
        return as_type<float>(sign_bit | q);
    }
    return as_type<float>(sign_bit);
}

inline float scar_scale_f32_by_exp(float x, int shift, bool clamp_fmax = true) {
    uint sgn = 0u, mant = 0u;
    int e = 0;
    if (!scar_decode_f32(x, sgn, e, mant)) {
        uint b = as_type<uint>(x);
        return ((b & 0x7FFFFFFFu) == 0u) ? x : 0.0f;
    }
    return scar_ldexp_f32_parts(sgn, e, mant, shift, clamp_fmax);
}

inline float scar_scale_f32_preserve_nf(float x, int shift, bool clamp_fmax = true) {
    uint sgn = 0u, mant = 0u;
    int e = 0;
    if (!scar_decode_f32(x, sgn, e, mant)) {
        return x; // preserves +/-0.0, +/-Inf, NaN
    }
    return scar_ldexp_f32_parts(sgn, e, mant, shift, clamp_fmax);
}

inline int scar_extract_max_exp_from_abs_bits(uint max_abs_bits) {
    if (max_abs_bits == 0u || max_abs_bits >= 0x7F800000u) return 0;
    if (max_abs_bits >= 0x00800000u) return int(max_abs_bits >> 23) - 127;
    return -118 - int(clz(max_abs_bits));
}

inline float scar_pow2_normal_f32(int e) {
    int ec = clamp(e, -126, 127);
    return as_type<float>(uint(ec + 127) << 23);
}

inline float scar_rademacher_sign(uint col) {
    uint h = col * 2654435761u;
    h = ((h >> 16) ^ h) * 0x45D9F3Bu;
    return ((h & 1u) == 0u) ? 1.0f : -1.0f;
}

inline uint scar_tg_max_u(uint v, uint tid, uint tg_sz, threadgroup uint* red_u) {
    v = simd_max(v);
    if (tg_sz <= 32u) return v;
    uint sid = tid >> 5;
    uint lid = tid & 31u;
    if (lid == 0u) red_u[sid] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint n_sg = tg_sz >> 5;
    uint res = (tid < n_sg) ? red_u[tid] : 0u;
    if (sid == 0u) {
        res = simd_max(res);
        if (lid == 0u) red_u[0] = res;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint out_v = red_u[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return out_v;
}

inline float scar_tg_sum_f(float v, uint tid, uint tg_sz, threadgroup float* red_f) {
    v = simd_sum(v);
    if (tg_sz <= 32u) return v;
    uint sid = tid >> 5;
    uint lid = tid & 31u;
    if (lid == 0u) red_f[sid] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint n_sg = tg_sz >> 5;
    float res = (tid < n_sg) ? red_f[tid] : 0.0f;
    if (sid == 0u) {
        res = simd_sum(res);
        if (lid == 0u) red_f[0] = res;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float out_v = red_f[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return out_v;
}

inline float scar_tg_max_f(float v, uint tid, uint tg_sz, threadgroup float* red_f) {
    v = simd_max(v);
    if (tg_sz <= 32u) return v;
    uint sid = tid >> 5;
    uint lid = tid & 31u;
    if (lid == 0u) red_f[sid] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint n_sg = tg_sz >> 5;
    float res = (tid < n_sg) ? red_f[tid] : -INFINITY;
    if (sid == 0u) {
        res = simd_max(res);
        if (lid == 0u) red_f[0] = res;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float out_v = red_f[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return out_v;
}
"""


# ---------------------------------------------------------------------------
# Family 1: Core FTZ-Safe 2^E & C^1 Kernels
# ---------------------------------------------------------------------------

def _build_core_2e_source() -> str:
    return _MSL_COMMON_2E_HEADER + r"""
kernel void unit_rows_2e_kernel(
    device const float* x [[buffer(0)]],
    device float* u_out [[buffer(1)]],
    device float* nrm_out [[buffer(2)]],
    constant uint& N [[buffer(3)]],
    constant uint& D [[buffer(4)]],
    constant float& eps [[buffer(5)]],
    constant uint& flags [[buffer(6)]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tg_sz [[threads_per_threadgroup]]
) {
    if (tg_id >= N) return;
    const bool write_norm = (flags & 1u) != 0u;
    const bool sanitize_nf = (flags & 2u) != 0u;
    const bool zero_norm_eps = (flags & 4u) != 0u;

    threadgroup uint red_u[8];
    threadgroup float red_f[8];

    device const float* row_in = x + size_t(tg_id) * size_t(D);
    device float* row_u = u_out + size_t(tg_id) * size_t(D);

    uint local_max = 0u;
    uint local_nf = 0u;
    for (uint c = tid; c < D; c += tg_sz) {
        float v = row_in[c];
        uint ab = as_type<uint>(v) & 0x7FFFFFFFu;
        if (ab < 0x7F800000u) {
            local_max = max(local_max, ab);
        } else {
            local_nf = 1u;
        }
    }
    uint max_ab = scar_tg_max_u(local_max, tid, tg_sz, red_u);
    uint has_nf = scar_tg_max_u(local_nf, tid, tg_sz, red_u);
    int e_max = scar_extract_max_exp_from_abs_bits(max_ab);

    if (max_ab == 0u && (sanitize_nf || has_nf == 0u)) {
        for (uint c = tid; c < D; c += tg_sz) {
            row_u[c] = 0.0f;
        }
        if (write_norm && tid == 0u) {
            nrm_out[tg_id] = zero_norm_eps ? eps : 0.0f;
        }
        return;
    }

    float sum_sq = 0.0f;
    for (uint c = tid; c < D; c += tg_sz) {
        float v = row_in[c];
        float vs = sanitize_nf ? scar_scale_f32_by_exp(v, -e_max, true)
                               : scar_scale_f32_preserve_nf(v, -e_max, false);
        sum_sq += vs * vs;
    }
    sum_sq = scar_tg_sum_f(sum_sq, tid, tg_sz, red_f);
    float nrm_s = sqrt(sum_sq);
    float denom = (has_nf != 0u && !sanitize_nf) ? nrm_s : max(nrm_s, eps);
    float inv_nrm = 1.0f / denom;

    for (uint c = tid; c < D; c += tg_sz) {
        float v = row_in[c];
        float vs = sanitize_nf ? scar_scale_f32_by_exp(v, -e_max, true)
                               : scar_scale_f32_preserve_nf(v, -e_max, false);
        row_u[c] = vs * inv_nrm;
    }
    if (write_norm && tid == 0u) {
        float nrm_full = (has_nf != 0u && !sanitize_nf)
            ? scar_scale_f32_preserve_nf(nrm_s, e_max, true)
            : scar_scale_f32_by_exp(nrm_s, e_max, true);
        nrm_out[tg_id] = nrm_full;
    }
}

kernel void unit_rows_2e_cache_kernel(
    device const float* x [[buffer(0)]],
    device float* u_out [[buffer(1)]],
    device float* nrm_safe_out [[buffer(2)]],
    device float* s1_out [[buffer(3)]],
    device float* s2_out [[buffer(4)]],
    device uchar* is_zero_out [[buffer(5)]],
    constant uint& N [[buffer(6)]],
    constant uint& D [[buffer(7)]],
    constant float& eps [[buffer(8)]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tg_sz [[threads_per_threadgroup]]
) {
    if (tg_id >= N) return;
    threadgroup uint red_u[8];
    threadgroup float red_f[8];

    device const float* row_in = x + size_t(tg_id) * size_t(D);
    device float* row_u = u_out + size_t(tg_id) * size_t(D);

    uint local_max = 0u;
    for (uint c = tid; c < D; c += tg_sz) {
        uint ab = as_type<uint>(row_in[c]) & 0x7FFFFFFFu;
        if (ab < 0x7F800000u) local_max = max(local_max, ab);
    }
    uint max_ab = scar_tg_max_u(local_max, tid, tg_sz, red_u);
    int e_max = scar_extract_max_exp_from_abs_bits(max_ab);

    if (max_ab == 0u) {
        for (uint c = tid; c < D; c += tg_sz) {
            row_u[c] = 0.0f;
        }
        if (tid == 0u) {
            nrm_safe_out[tg_id] = eps;
            s1_out[tg_id] = 1.0f;
            s2_out[tg_id] = 1.0f;
            is_zero_out[tg_id] = 1u;
        }
        return;
    }

    float sum_sq = 0.0f;
    for (uint c = tid; c < D; c += tg_sz) {
        float vs = scar_scale_f32_by_exp(row_in[c], -e_max, true);
        sum_sq += vs * vs;
    }
    sum_sq = scar_tg_sum_f(sum_sq, tid, tg_sz, red_f);
    float nrm_s = sqrt(sum_sq);
    float nrm_safe = max(nrm_s, eps);
    float inv_nrm = 1.0f / nrm_safe;

    for (uint c = tid; c < D; c += tg_sz) {
        float vs = scar_scale_f32_by_exp(row_in[c], -e_max, true);
        row_u[c] = vs * inv_nrm;
    }
    if (tid == 0u) {
        int e_shift = -e_max;
        int e1 = (e_shift >= 0) ? (e_shift >> 1) : ((e_shift - 1) >> 1);
        int e2 = e_shift - e1;
        nrm_safe_out[tg_id] = nrm_safe;
        s1_out[tg_id] = scar_pow2_normal_f32(e1);
        s2_out[tg_id] = scar_pow2_normal_f32(e2);
        is_zero_out[tg_id] = 0u;
    }
}

kernel void unit_rows_bwd_2e_kernel(
    device const float* x [[buffer(0)]],
    device const float* g_u [[buffer(1)]],
    device float* grad_out [[buffer(2)]],
    device const int* g_exp_ptr [[buffer(3)]],
    constant uint& N [[buffer(4)]],
    constant uint& D [[buffer(5)]],
    constant float& eps [[buffer(6)]],
    constant uint& flags [[buffer(7)]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tg_sz [[threads_per_threadgroup]]
) {
    if (tg_id >= N) return;
    const bool has_g_exp = (flags & 1u) != 0u;
    const bool sanitize_x = (flags & 2u) != 0u;
    const bool g_exp_per_row = (flags & 4u) != 0u;

    threadgroup uint red_u[8];
    threadgroup float red_f[8];

    device const float* x_row = x + size_t(tg_id) * size_t(D);
    device const float* g_row = g_u + size_t(tg_id) * size_t(D);
    device float* out_row = grad_out + size_t(tg_id) * size_t(D);

    uint lmax_x = 0u, lmax_g = 0u, lnf_x = 0u, lnf_g = 0u;
    for (uint c = tid; c < D; c += tg_sz) {
        uint abx = as_type<uint>(x_row[c]) & 0x7FFFFFFFu;
        uint abg = as_type<uint>(g_row[c]) & 0x7FFFFFFFu;
        if (abx < 0x7F800000u) lmax_x = max(lmax_x, abx);
        else lnf_x = 1u;
        if (abg < 0x7F800000u) lmax_g = max(lmax_g, abg);
        else lnf_g = 1u;
    }
    uint max_x = scar_tg_max_u(lmax_x, tid, tg_sz, red_u);
    uint max_g = scar_tg_max_u(lmax_g, tid, tg_sz, red_u);
    uint has_nf_x = scar_tg_max_u(lnf_x, tid, tg_sz, red_u);
    uint has_nf_g = scar_tg_max_u(lnf_g, tid, tg_sz, red_u);

    if ((max_x == 0u && (sanitize_x || has_nf_x == 0u)) || (max_g == 0u && has_nf_g == 0u)) {
        for (uint c = tid; c < D; c += tg_sz) {
            out_row[c] = 0.0f;
        }
        return;
    }
    if (!sanitize_x && (has_nf_x != 0u || has_nf_g != 0u)) {
        for (uint c = tid; c < D; c += tg_sz) {
            out_row[c] = NAN;
        }
        return;
    }

    int e_x = scar_extract_max_exp_from_abs_bits(max_x);
    int e_g = scar_extract_max_exp_from_abs_bits(max_g);
    int g_exp_v = has_g_exp ? g_exp_ptr[g_exp_per_row ? tg_id : 0u] : 0;

    float s_xx = 0.0f;
    float s_gx = 0.0f;
    for (uint c = tid; c < D; c += tg_sz) {
        float xs = sanitize_x ? scar_scale_f32_by_exp(x_row[c], -e_x, true)
                              : scar_scale_f32_preserve_nf(x_row[c], -e_x, false);
        float gs = scar_scale_f32_preserve_nf(g_row[c], -e_g, false);
        s_xx += xs * xs;
        s_gx += gs * xs;
    }
    s_xx = scar_tg_sum_f(s_xx, tid, tg_sz, red_f);
    s_gx = scar_tg_sum_f(s_gx, tid, tg_sz, red_f);

    float nrm_s = max(sqrt(s_xx), eps);
    float inv_nrm = 1.0f / nrm_s;
    float dot_gu_over_nrm = s_gx / max(s_xx, eps * eps);
    int delta_e = e_g + g_exp_v - e_x;

    for (uint c = tid; c < D; c += tg_sz) {
        float xs = sanitize_x ? scar_scale_f32_by_exp(x_row[c], -e_x, true)
                              : scar_scale_f32_preserve_nf(x_row[c], -e_x, false);
        float gs = scar_scale_f32_preserve_nf(g_row[c], -e_g, false);
        float tang_s = (gs - dot_gu_over_nrm * xs) * inv_nrm;
        out_row[c] = scar_scale_f32_preserve_nf(tang_s, delta_e, true);
    }
}

kernel void unit_rows_bwd_2e_cached_kernel(
    device const float* g_u [[buffer(0)]],
    device const float* u [[buffer(1)]],
    device const float* nrm_safe [[buffer(2)]],
    device const float* s1 [[buffer(3)]],
    device const float* s2 [[buffer(4)]],
    device const uchar* is_zero [[buffer(5)]],
    device float* grad_out [[buffer(6)]],
    constant uint& N [[buffer(7)]],
    constant uint& D [[buffer(8)]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tg_sz [[threads_per_threadgroup]]
) {
    if (tg_id >= N) return;
    threadgroup uint red_u[8];
    threadgroup float red_f[8];

    device const float* g_row = g_u + size_t(tg_id) * size_t(D);
    device const float* u_row = u + size_t(tg_id) * size_t(D);
    device float* out_row = grad_out + size_t(tg_id) * size_t(D);

    if (is_zero[tg_id] != 0u) {
        for (uint c = tid; c < D; c += tg_sz) out_row[c] = 0.0f;
        return;
    }

    uint lmax_g = 0u;
    for (uint c = tid; c < D; c += tg_sz) {
        uint abg = as_type<uint>(g_row[c]) & 0x7FFFFFFFu;
        if (abg < 0x7F800000u) lmax_g = max(lmax_g, abg);
    }
    uint max_g = scar_tg_max_u(lmax_g, tid, tg_sz, red_u);
    if (max_g == 0u) {
        for (uint c = tid; c < D; c += tg_sz) out_row[c] = 0.0f;
        return;
    }
    int e_g = scar_extract_max_exp_from_abs_bits(max_g);

    uint sg1_e = 0u, sg2_e = 0u, m1 = 0u, m2 = 0u;
    int e1 = 0, e2 = 0;
    bool ok1 = scar_decode_f32(s1[tg_id], sg1_e, e1, m1);
    bool ok2 = scar_decode_f32(s2[tg_id], sg2_e, e2, m2);
    int e_shift_x = (ok1 ? e1 : 0) + (ok2 ? e2 : 0); // == -e_x
    int delta_e = e_g + e_shift_x;
    float ns = nrm_safe[tg_id];

    float dot_gu = 0.0f;
    for (uint c = tid; c < D; c += tg_sz) {
        float gs = scar_scale_f32_by_exp(g_row[c], -e_g, true);
        dot_gu += gs * u_row[c];
    }
    dot_gu = scar_tg_sum_f(dot_gu, tid, tg_sz, red_f);

    for (uint c = tid; c < D; c += tg_sz) {
        float gs = scar_scale_f32_by_exp(g_row[c], -e_g, true);
        float tang_s = (gs - dot_gu * u_row[c]) / ns;
        out_row[c] = scar_scale_f32_by_exp(tang_s, delta_e, true);
    }
}

kernel void riemannian_exp_retract_kernel(
    device const float* w0 [[buffer(0)]],
    device const float* delta [[buffer(1)]],
    device float* w_out [[buffer(2)]],
    constant uint& N [[buffer(3)]],
    constant uint& D [[buffer(4)]],
    constant float& dt [[buffer(5)]],
    constant float& eps [[buffer(6)]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tg_sz [[threads_per_threadgroup]]
) {
    if (tg_id >= N) return;
    threadgroup uint red_u[8];
    threadgroup float red_f[8];

    device const float* w_row = w0 + size_t(tg_id) * size_t(D);
    device const float* d_row = delta + size_t(tg_id) * size_t(D);
    device float* out_row = w_out + size_t(tg_id) * size_t(D);

    uint lmax_w = 0u, lmax_d = 0u;
    for (uint c = tid; c < D; c += tg_sz) {
        uint abw = as_type<uint>(w_row[c]) & 0x7FFFFFFFu;
        uint abd = as_type<uint>(d_row[c]) & 0x7FFFFFFFu;
        if (abw < 0x7F800000u) lmax_w = max(lmax_w, abw);
        if (abd < 0x7F800000u) lmax_d = max(lmax_d, abd);
    }
    uint max_w = scar_tg_max_u(lmax_w, tid, tg_sz, red_u);
    uint max_d = scar_tg_max_u(lmax_d, tid, tg_sz, red_u);
    int e_w = scar_extract_max_exp_from_abs_bits(max_w);
    int e_d = scar_extract_max_exp_from_abs_bits(max_d);

    uint dt_sgn = 0u, dt_mant = 0u;
    int e_dt = 0;
    bool dt_nz = scar_decode_f32(dt, dt_sgn, e_dt, dt_mant);
    float dt_s = dt_nz ? as_type<float>(dt_sgn | 0x3F800000u | dt_mant) : 0.0f;

    float s_ww = 0.0f;
    for (uint c = tid; c < D; c += tg_sz) {
        float ws = (max_w == 0u) ? 0.0f : scar_scale_f32_by_exp(w_row[c], -e_w, true);
        s_ww += ws * ws;
    }
    s_ww = scar_tg_sum_f(s_ww, tid, tg_sz, red_f);
    float inv_nw = (max_w == 0u) ? 0.0f : (1.0f / max(sqrt(s_ww), eps));

    if (max_d == 0u || !dt_nz) {
        for (uint c = tid; c < D; c += tg_sz) {
            float ws = (max_w == 0u) ? 0.0f : scar_scale_f32_by_exp(w_row[c], -e_w, true);
            out_row[c] = ws * inv_nw;
        }
        return;
    }

    float dot_du = 0.0f;
    for (uint c = tid; c < D; c += tg_sz) {
        float ws = (max_w == 0u) ? 0.0f : scar_scale_f32_by_exp(w_row[c], -e_w, true);
        float u0_c = ws * inv_nw;
        float ds_c = scar_scale_f32_by_exp(d_row[c], -e_d, true) * dt_s;
        dot_du += ds_c * u0_c;
    }
    dot_du = scar_tg_sum_f(dot_du, tid, tg_sz, red_f);

    uint lmax_t = 0u;
    for (uint c = tid; c < D; c += tg_sz) {
        float ws = (max_w == 0u) ? 0.0f : scar_scale_f32_by_exp(w_row[c], -e_w, true);
        float u0_c = ws * inv_nw;
        float ds_c = scar_scale_f32_by_exp(d_row[c], -e_d, true) * dt_s;
        float dtan_c = ds_c - dot_du * u0_c;
        uint abt = as_type<uint>(dtan_c) & 0x7FFFFFFFu;
        if (abt < 0x7F800000u) lmax_t = max(lmax_t, abt);
    }
    uint max_t = scar_tg_max_u(lmax_t, tid, tg_sz, red_u);
    if (max_t == 0u) {
        for (uint c = tid; c < D; c += tg_sz) {
            float ws = (max_w == 0u) ? 0.0f : scar_scale_f32_by_exp(w_row[c], -e_w, true);
            out_row[c] = ws * inv_nw;
        }
        return;
    }
    int e_t = scar_extract_max_exp_from_abs_bits(max_t);

    float sum_tt = 0.0f;
    for (uint c = tid; c < D; c += tg_sz) {
        float ws = (max_w == 0u) ? 0.0f : scar_scale_f32_by_exp(w_row[c], -e_w, true);
        float u0_c = ws * inv_nw;
        float ds_c = scar_scale_f32_by_exp(d_row[c], -e_d, true) * dt_s;
        float dtan_c = ds_c - dot_du * u0_c;
        float d_ss = scar_scale_f32_by_exp(dtan_c, -e_t, true);
        sum_tt += d_ss * d_ss;
    }
    sum_tt = scar_tg_sum_f(sum_tt, tid, tg_sz, red_f);
    float theta_ss = sqrt(sum_tt);
    if (theta_ss == 0.0f) {
        for (uint c = tid; c < D; c += tg_sz) {
            float ws = (max_w == 0u) ? 0.0f : scar_scale_f32_by_exp(w_row[c], -e_w, true);
            out_row[c] = ws * inv_nw;
        }
        return;
    }

    int e_theta = e_d + e_dt + e_t;
    float theta_raw = scar_scale_f32_by_exp(theta_ss, e_theta, false);
    bool over_theta = !isfinite(theta_raw) || (theta_raw > 1e30f);
    float theta_1 = scar_scale_f32_by_exp(theta_ss, clamp(e_t, -126, 20), true);
    float theta_trig = over_theta ? theta_1 : theta_raw;
    bool small = (!over_theta) && (theta_raw <= 1e-4f);
    float cos_c = cos(theta_trig);
    float sin_over_ss = small
        ? (1.0f - (theta_trig * theta_trig) / 6.0f) * scar_scale_f32_by_exp(1.0f, e_theta, true)
        : (sin(theta_trig) / theta_ss);

    // Compute w_exp max_abs and re-normalize onto S^{D-1}
    uint lmax_out = 0u;
    for (uint c = tid; c < D; c += tg_sz) {
        float ws = (max_w == 0u) ? 0.0f : scar_scale_f32_by_exp(w_row[c], -e_w, true);
        float u0_c = ws * inv_nw;
        float ds_c = scar_scale_f32_by_exp(d_row[c], -e_d, true) * dt_s;
        float dtan_c = ds_c - dot_du * u0_c;
        float d_ss = scar_scale_f32_by_exp(dtan_c, -e_t, true);
        float w_e = cos_c * u0_c + sin_over_ss * d_ss;
        uint abo = as_type<uint>(w_e) & 0x7FFFFFFFu;
        if (abo < 0x7F800000u) lmax_out = max(lmax_out, abo);
    }
    uint max_out = scar_tg_max_u(lmax_out, tid, tg_sz, red_u);
    int e_out = scar_extract_max_exp_from_abs_bits(max_out);
    float sum_oo = 0.0f;
    for (uint c = tid; c < D; c += tg_sz) {
        float ws = (max_w == 0u) ? 0.0f : scar_scale_f32_by_exp(w_row[c], -e_w, true);
        float u0_c = ws * inv_nw;
        float ds_c = scar_scale_f32_by_exp(d_row[c], -e_d, true) * dt_s;
        float dtan_c = ds_c - dot_du * u0_c;
        float d_ss = scar_scale_f32_by_exp(dtan_c, -e_t, true);
        float w_e = cos_c * u0_c + sin_over_ss * d_ss;
        float w_es = (max_out == 0u) ? 0.0f : scar_scale_f32_by_exp(w_e, -e_out, true);
        sum_oo += w_es * w_es;
    }
    sum_oo = scar_tg_sum_f(sum_oo, tid, tg_sz, red_f);
    float inv_no = 1.0f / max(sqrt(sum_oo), eps);
    for (uint c = tid; c < D; c += tg_sz) {
        float ws = (max_w == 0u) ? 0.0f : scar_scale_f32_by_exp(w_row[c], -e_w, true);
        float u0_c = ws * inv_nw;
        float ds_c = scar_scale_f32_by_exp(d_row[c], -e_d, true) * dt_s;
        float dtan_c = ds_c - dot_du * u0_c;
        float d_ss = scar_scale_f32_by_exp(dtan_c, -e_t, true);
        float w_e = cos_c * u0_c + sin_over_ss * d_ss;
        float w_es = (max_out == 0u) ? 0.0f : scar_scale_f32_by_exp(w_e, -e_out, true);
        out_row[c] = w_es * inv_no;
    }
}

kernel void scale_rows_2e_kernel(
    device const float* x [[buffer(0)]],
    device float* x_s [[buffer(1)]],
    device int* e_out [[buffer(2)]],
    device uchar* iz_out [[buffer(3)]],
    constant uint& N [[buffer(4)]],
    constant uint& D [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tg_sz [[threads_per_threadgroup]]
) {
    if (tg_id >= N) return;
    threadgroup uint red_u[8];

    device const float* row_in = x + size_t(tg_id) * size_t(D);
    device float* row_out = x_s + size_t(tg_id) * size_t(D);

    uint lmax = 0u;
    uint has_nz_raw = 0u;
    for (uint c = tid; c < D; c += tg_sz) {
        float v = row_in[c];
        uint ab = as_type<uint>(v) & 0x7FFFFFFFu;
        if (ab != 0u) has_nz_raw = 1u;
        if (ab < 0x7F800000u) lmax = max(lmax, ab);
    }
    uint max_ab = scar_tg_max_u(lmax, tid, tg_sz, red_u);
    uint nz_any = scar_tg_max_u(has_nz_raw, tid, tg_sz, red_u);
    int e_x = scar_extract_max_exp_from_abs_bits(max_ab);

    for (uint c = tid; c < D; c += tg_sz) {
        row_out[c] = scar_scale_f32_preserve_nf(row_in[c], -e_x, false);
    }
    if (tid == 0u) {
        e_out[tg_id] = e_x;
        iz_out[tg_id] = (nz_any == 0u) ? 1u : 0u;
    }
}

kernel void scale_by_pow2_kernel(
    device const float* x [[buffer(0)]],
    device const int* shift_ptr [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant uint& total [[buffer(3)]],
    constant uint& D [[buffer(4)]],
    constant uint& mode [[buffer(5)]],
    constant int& min_exp [[buffer(6)]],
    constant int& max_exp [[buffer(7)]],
    constant uint& flags [[buffer(8)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= total) return;
    const bool clamp_fmax = (flags & 1u) != 0u;
    const bool flush_below = (flags & 2u) != 0u;
    uint idx = (mode == 0u) ? 0u : ((mode == 1u) ? (gid / D) : gid);
    int sh_raw = shift_ptr[idx];
    float v = x[gid];
    uint ab = as_type<uint>(v) & 0x7FFFFFFFu;
    if (flush_below && sh_raw < min_exp && ab < 0x7F800000u) {
        out[gid] = 0.0f;
        return;
    }
    int sh = clamp(sh_raw, min_exp, max_exp);
    out[gid] = scar_scale_f32_preserve_nf(v, sh, clamp_fmax);
}

kernel void pow2_row_scales_2e_kernel(
    device const float* amax [[buffer(0)]],
    device float* s1_out [[buffer(1)]],
    device float* s2_out [[buffer(2)]],
    device uchar* iz_out [[buffer(3)]],
    constant uint& total [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= total) return;
    float a = amax[gid];
    uint ab = as_type<uint>(a) & 0x7FFFFFFFu;
    if (ab == 0u) {
        s1_out[gid] = 1.0f;
        s2_out[gid] = 1.0f;
        iz_out[gid] = 1u;
        return;
    }
    iz_out[gid] = 0u;
    if (ab >= 0x7F800000u) {
        s1_out[gid] = 1.0f;
        s2_out[gid] = 1.0f;
        return;
    }
    int e = scar_extract_max_exp_from_abs_bits(ab);
    int e_shift = -e;
    int e1 = (e_shift >= 0) ? (e_shift >> 1) : ((e_shift - 1) >> 1);
    int e2 = e_shift - e1;
    s1_out[gid] = scar_pow2_normal_f32(e1);
    s2_out[gid] = scar_pow2_normal_f32(e2);
}

kernel void pow2_exp_f32_kernel(
    device const float* amax [[buffer(0)]],
    device int* e_out [[buffer(1)]],
    device uchar* iz_out [[buffer(2)]],
    constant uint& total [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= total) return;
    float a = amax[gid];
    uint ab = as_type<uint>(a) & 0x7FFFFFFFu;
    if (ab == 0u) {
        e_out[gid] = 0;
        iz_out[gid] = 1u;
        return;
    }
    iz_out[gid] = 0u;
    if (ab >= 0x7F800000u) {
        e_out[gid] = 0;
        return;
    }
    e_out[gid] = scar_extract_max_exp_from_abs_bits(ab);
}

kernel void unscale_2e_pair_kernel(
    device const float* val [[buffer(0)]],
    device const float* s1 [[buffer(1)]],
    device const float* s2 [[buffer(2)]],
    device const float* sg1 [[buffer(3)]],
    device const float* sg2 [[buffer(4)]],
    device float* out [[buffer(5)]],
    constant uint& N [[buffer(6)]],
    constant uint& D [[buffer(7)]],
    uint gid [[thread_position_in_grid]]
) {
    uint total = N * D;
    if (gid >= total) return;
    uint row = gid / D;
    uint sg = 0u, m = 0u;
    int e1 = 0, e2 = 0, eg1 = 0, eg2 = 0;
    bool ok1 = scar_decode_f32(s1[row], sg, e1, m);
    bool ok2 = scar_decode_f32(s2[row], sg, e2, m);
    bool okg1 = scar_decode_f32(sg1[row], sg, eg1, m);
    bool okg2 = scar_decode_f32(sg2[row], sg, eg2, m);
    int shift = (ok1 ? e1 : 0) + (ok2 ? e2 : 0) - (okg1 ? eg1 : 0) - (okg2 ? eg2 : 0);
    out[gid] = scar_scale_f32_preserve_nf(val[gid], shift, false);
}

kernel void squash_uv_norm_2e_kernel(
    device const float* uv [[buffer(0)]],
    device float* uv_base_out [[buffer(1)]],
    device float* inv_1p_out [[buffer(2)]],
    constant uint& outer [[buffer(3)]],
    constant uint& D [[buffer(4)]],
    constant uint& inner [[buffer(5)]],
    uint gid [[thread_position_in_grid]]
) {
    uint total_lines = outer * inner;
    if (gid >= total_lines) return;
    uint o = gid / inner;
    uint i = gid - o * inner;
    size_t base_off = (size_t(o) * size_t(D)) * size_t(inner) + size_t(i);
    size_t stride = size_t(inner);

    uint max_ab = 0u;
    for (uint d = 0u; d < D; ++d) {
        float v = uv[base_off + size_t(d) * stride];
        uint ab = as_type<uint>(v) & 0x7FFFFFFFu;
        if (ab < 0x7F800000u) max_ab = max(max_ab, ab);
    }
    if (max_ab == 0u) {
        for (uint d = 0u; d < D; ++d) {
            uv_base_out[base_off + size_t(d) * stride] = 0.0f;
        }
        inv_1p_out[gid] = 1.0f;
        return;
    }
    int e_uv = scar_extract_max_exp_from_abs_bits(max_ab);
    if (e_uv >= 0) {
        float one_s = scar_scale_f32_by_exp(1.0f, -e_uv, true);
        float sum_sq = one_s * one_s;
        for (uint d = 0u; d < D; ++d) {
            float v = uv[base_off + size_t(d) * stride];
            float ws = scar_scale_f32_by_exp(v, -e_uv, true);
            sum_sq += ws * ws;
        }
        float inv_1p_s = rsqrt(sum_sq);
        for (uint d = 0u; d < D; ++d) {
            float v = uv[base_off + size_t(d) * stride];
            float ws = scar_scale_f32_by_exp(v, -e_uv, true);
            uv_base_out[base_off + size_t(d) * stride] = ws * inv_1p_s;
        }
        inv_1p_out[gid] = scar_scale_f32_by_exp(inv_1p_s, -e_uv, true);
    } else {
        float sum_sq_ws = 0.0f;
        for (uint d = 0u; d < D; ++d) {
            float v = uv[base_off + size_t(d) * stride];
            float ws = scar_scale_f32_by_exp(v, -e_uv, true);
            sum_sq_ws += ws * ws;
        }
        float sum_sq = 1.0f + ((e_uv >= -60) ? scar_scale_f32_by_exp(sum_sq_ws, 2 * e_uv, true) : 0.0f);
        float inv_1p_s = rsqrt(sum_sq);
        for (uint d = 0u; d < D; ++d) {
            float v = uv[base_off + size_t(d) * stride];
            float ws = scar_scale_f32_by_exp(v, -e_uv, true);
            uv_base_out[base_off + size_t(d) * stride] = scar_scale_f32_by_exp(ws * inv_1p_s, e_uv, false);
        }
        inv_1p_out[gid] = inv_1p_s;
    }
}

kernel void squash_uv_norm_2e_bwd_kernel(
    device const float* gu_base [[buffer(0)]],
    device const float* gv_base [[buffer(1)]],
    device const float* uv_base [[buffer(2)]],
    device const float* inv_1p [[buffer(3)]],
    device const int* e_tot_ptr [[buffer(4)]],
    device const uchar* iz_tot_ptr [[buffer(5)]],
    device float* out_raw [[buffer(6)]],
    constant uint& N [[buffer(7)]],
    constant uint& D [[buffer(8)]],
    constant uint& rb [[buffer(9)]],
    constant float& fmax_out [[buffer(10)]],
    constant uint& has_scale [[buffer(11)]],
    uint gid [[thread_position_in_grid]]
) {
    const uint two_rb = 2u * rb;
    const uint total_lines = N * two_rb;
    if (gid >= total_lines) return;
    const uint n = gid / two_rb;
    const uint rem = gid - n * two_rb;
    const uint side = (rem >= rb) ? 1u : 0u;
    const uint r_i = (side != 0u) ? (rem - rb) : rem;

    const size_t stride = size_t(rb);
    const size_t g_off = (size_t(n) * size_t(D)) * stride + size_t(r_i);
    const size_t uv_off = (size_t(n) * 2u + size_t(side)) * size_t(D) * stride + size_t(r_i);
    if (has_scale != 0u && iz_tot_ptr[n] != 0u) {
        for (uint d = 0u; d < D; ++d) {
            out_raw[uv_off + size_t(d) * stride] = 0.0f;
        }
        return;
    }
    const int e_ext = (has_scale != 0u) ? e_tot_ptr[n] : 0;
    device const float* g_src = (side == 0u) ? gu_base : gv_base;

    uint max_ab = 0u;
    for (uint d = 0u; d < D; ++d) {
        float gv = g_src[g_off + size_t(d) * stride];
        uint ab = as_type<uint>(gv) & 0x7FFFFFFFu;
        if (ab < 0x7F800000u && ab > max_ab) max_ab = ab;
    }
    if (max_ab == 0u) {
        for (uint d = 0u; d < D; ++d) {
            out_raw[uv_off + size_t(d) * stride] = 0.0f;
        }
        return;
    }
    int e_g = scar_extract_max_exp_from_abs_bits(max_ab);
    bool need_g = (e_g > 40 || e_g < -40);
    int eff_e = need_g ? e_g : 0;

    float dot_s = 0.0f;
    for (uint d = 0u; d < D; ++d) {
        float gv = g_src[g_off + size_t(d) * stride];
        uint ab = as_type<uint>(gv) & 0x7FFFFFFFu;
        float gfin = (ab < 0x7F800000u) ? gv : 0.0f;
        float gs = need_g ? scar_scale_f32_by_exp(gfin, -eff_e, true) : gfin;
        dot_s += uv_base[uv_off + size_t(d) * stride] * gs;
    }
    float inv1p_v = inv_1p[gid];
    int total_out_e = eff_e + e_ext;
    bool need_out_sc = (total_out_e != 0);
    for (uint d = 0u; d < D; ++d) {
        float gv = g_src[g_off + size_t(d) * stride];
        uint ab = as_type<uint>(gv) & 0x7FFFFFFFu;
        float gfin = (ab < 0x7F800000u) ? gv : 0.0f;
        float gs = need_g ? scar_scale_f32_by_exp(gfin, -eff_e, true) : gfin;
        float uv_v = uv_base[uv_off + size_t(d) * stride];
        float raw_s = inv1p_v * (gs - dot_s * uv_v);
        float raw_u = need_out_sc ? scar_scale_f32_by_exp(raw_s, total_out_e, true) : raw_s;
        out_raw[uv_off + size_t(d) * stride] = clamp(raw_u, -fmax_out, fmax_out);
    }
}

kernel void saddle_probe_uv_bwd_kernel(
    device const float* hs [[buffer(0)]],
    device const float* gs [[buffer(1)]],
    device const float* dots [[buffer(2)]],
    device const float* dt_ptr [[buffer(3)]],
    device const float* uv_base [[buffer(4)]],
    device const float* inv_1p [[buffer(5)]],
    device const int* e_tot_ptr [[buffer(6)]],
    device const uchar* iz_tot_ptr [[buffer(7)]],
    device float* out_raw [[buffer(8)]],
    constant uint& N [[buffer(9)]],
    constant uint& D [[buffer(10)]],
    constant uint& rb [[buffer(11)]],
    constant float& dt_const [[buffer(12)]],
    constant uint& dt_is_ptr [[buffer(13)]],
    constant float& fmax_out [[buffer(14)]],
    uint gid [[thread_position_in_grid]]
) {
    const uint two_rb = 2u * rb;
    const uint total_lines = N * two_rb;
    if (gid >= total_lines) return;
    const uint n = gid / two_rb;
    const uint rem = gid - n * two_rb;
    const uint side = (rem >= rb) ? 1u : 0u;
    const uint r_i = (side != 0u) ? (rem - rb) : rem;

    const size_t stride = size_t(rb);
    const size_t uv_off = (size_t(n) * 2u + size_t(side)) * size_t(D) * stride + size_t(r_i);
    if (iz_tot_ptr[n] != 0u) {
        for (uint d = 0u; d < D; ++d) {
            out_raw[uv_off + size_t(d) * stride] = 0.0f;
        }
        return;
    }

    const float dtn = (dt_is_ptr == 0u) ? dt_const : ((dt_is_ptr == 1u) ? dt_ptr[0] : dt_ptr[n]);
    const size_t d_off = size_t(n) * 2u * two_rb;
    const float c_g = (side == 0u) ? (-dtn * dots[d_off + rb + r_i]) : (dtn * dots[d_off + r_i]);
    const float c_h = (side == 0u) ? (dtn * dots[d_off + two_rb + rb + r_i]) : (-dtn * dots[d_off + two_rb + r_i]);
    const size_t nd_off = size_t(n) * size_t(D);

    uint max_ab = 0u;
    for (uint d = 0u; d < D; ++d) {
        float gv = c_g * gs[nd_off + d] + c_h * hs[nd_off + d];
        uint ab = as_type<uint>(gv) & 0x7FFFFFFFu;
        if (ab < 0x7F800000u && ab > max_ab) max_ab = ab;
    }
    if (max_ab == 0u) {
        for (uint d = 0u; d < D; ++d) {
            out_raw[uv_off + size_t(d) * stride] = 0.0f;
        }
        return;
    }
    int e_g = scar_extract_max_exp_from_abs_bits(max_ab);
    bool need_g = (e_g > 40 || e_g < -40);
    int eff_e = need_g ? e_g : 0;

    float dot_s = 0.0f;
    for (uint d = 0u; d < D; ++d) {
        float gv = c_g * gs[nd_off + d] + c_h * hs[nd_off + d];
        uint ab = as_type<uint>(gv) & 0x7FFFFFFFu;
        float gfin = (ab < 0x7F800000u) ? gv : 0.0f;
        float g_sc = need_g ? scar_scale_f32_by_exp(gfin, -eff_e, true) : gfin;
        dot_s += uv_base[uv_off + size_t(d) * stride] * g_sc;
    }
    float inv1p_v = inv_1p[gid];
    int total_out_e = eff_e + e_tot_ptr[n];
    bool need_out_sc = (total_out_e != 0);
    for (uint d = 0u; d < D; ++d) {
        float gv = c_g * gs[nd_off + d] + c_h * hs[nd_off + d];
        uint ab = as_type<uint>(gv) & 0x7FFFFFFFu;
        float gfin = (ab < 0x7F800000u) ? gv : 0.0f;
        float g_sc = need_g ? scar_scale_f32_by_exp(gfin, -eff_e, true) : gfin;
        float uv_v = uv_base[uv_off + size_t(d) * stride];
        float raw_s = inv1p_v * (g_sc - dot_s * uv_v);
        float raw_u = need_out_sc ? scar_scale_f32_by_exp(raw_s, total_out_e, true) : raw_s;
        out_raw[uv_off + size_t(d) * stride] = clamp(raw_u, -fmax_out, fmax_out);
    }
}

kernel void c1_cap_post_dot_2e_kernel(
    device const float* cos_sim_s [[buffer(0)]],
    device const int* e_hc [[buffer(1)]],
    device const uchar* iz_hc [[buffer(2)]],
    device const float* kappa [[buffer(3)]],
    device float* gates_out [[buffer(4)]],
    device float* pos_m_out [[buffer(5)]],
    device float* w_m_out [[buffer(6)]],
    device float* denom_m_out [[buffer(7)]],
    device int* e_m_out [[buffer(8)]],
    device float* pos_f_out [[buffer(9)]],
    device float* w_base_out [[buffer(10)]],
    constant uint& N [[buffer(11)]],
    constant uint& M [[buffer(12)]],
    uint gid [[thread_position_in_grid]]
) {
    uint total = N * M;
    if (gid >= total) return;
    uint r = gid / M;
    uint c = gid - r * M;

    float cs = (iz_hc[r] != 0u) ? 0.0f : cos_sim_s[gid];
    int eh = e_hc[r];
    int e_frame = max(eh, 0);
    float kap = kappa[c];

    float cos_sim_f = (eh <= 0) ? scar_scale_f32_preserve_nf(cs, eh, false) : cs;
    float kap_f = scar_scale_f32_preserve_nf(kap, -e_frame, false);
    float delta_f = cos_sim_f - kap_f;
    float pos_f = (delta_f > 0.0f) ? delta_f : 0.0f;

    float w_base = 1.0f - kap;
    float w_clamped = max(w_base, 0.08f);

    uint ab_p = as_type<uint>(pos_f) & 0x7FFFFFFFu;
    int e_pos_loc = (pos_f > 0.0f && ab_p < 0x7F800000u) ? scar_extract_max_exp_from_abs_bits(ab_p) : 0;
    int e_pos_tot = (pos_f > 0.0f) ? (e_pos_loc + e_frame) : 0;
    int e_m = max(e_pos_tot, 0);

    float pos_m = (pos_f > 0.0f) ? scar_scale_f32_preserve_nf(pos_f, e_frame - e_m, false) : 0.0f;
    float w_m = scar_scale_f32_preserve_nf(w_clamped, -e_m, false);
    float pos2_m = pos_m * pos_m;
    float denom_m = w_m * w_m + pos2_m;
    float gate = (pos_f > 0.0f) ? (pos2_m / max(denom_m, 1e-30f)) : 0.0f;

    gates_out[gid] = gate;
    pos_m_out[gid] = pos_m;
    w_m_out[gid] = w_m;
    denom_m_out[gid] = denom_m;
    e_m_out[gid] = e_m;
    pos_f_out[gid] = pos_f;
    w_base_out[gid] = w_base;
}

kernel void quantize_ternary_pure_kernel(
    device const float* w [[buffer(0)]],
    device float* q_f32_out [[buffer(1)]],
    device char* q_i8_out [[buffer(2)]],
    constant uint& N [[buffer(3)]],
    constant uint& D [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tg_sz [[threads_per_threadgroup]]
) {
    if (tg_id >= N) return;
    threadgroup uint red_u[8];
    threadgroup float red_f[8];

    device const float* row_in = w + size_t(tg_id) * size_t(D);
    device float* row_f = q_f32_out + size_t(tg_id) * size_t(D);
    device char* row_i = q_i8_out + size_t(tg_id) * size_t(D);

    uint lmax = 0u;
    uint lnf = 0u;
    for (uint c = tid; c < D; c += tg_sz) {
        uint ab = as_type<uint>(row_in[c]) & 0x7FFFFFFFu;
        if (ab < 0x7F800000u) lmax = max(lmax, ab);
        else lnf = 1u;
    }
    uint max_ab = scar_tg_max_u(lmax, tid, tg_sz, red_u);
    uint has_nf = scar_tg_max_u(lnf, tid, tg_sz, red_u);
    if (max_ab == 0u || has_nf != 0u) {
        for (uint c = tid; c < D; c += tg_sz) {
            row_f[c] = 0.0f;
            row_i[c] = char(0);
        }
        return;
    }
    int e_w = scar_extract_max_exp_from_abs_bits(max_ab);
    float sum_sq = 0.0f;
    for (uint c = tid; c < D; c += tg_sz) {
        float ws = scar_scale_f32_by_exp(row_in[c], -e_w, true);
        sum_sq += ws * ws;
    }
    sum_sq = scar_tg_sum_f(sum_sq, tid, tg_sz, red_f);
    float thresh_s = 0.68f * sqrt(sum_sq / float(D));

    for (uint c = tid; c < D; c += tg_sz) {
        float ws = scar_scale_f32_by_exp(row_in[c], -e_w, true);
        float qv = (ws > thresh_s) ? 1.0f : ((ws < -thresh_s) ? -1.0f : 0.0f);
        row_f[c] = qv;
        row_i[c] = char((ws > thresh_s) ? 1 : ((ws < -thresh_s) ? -1 : 0));
    }
}

kernel void rational_c1_ternary_pullback_kernel(
    device const float* grad_q [[buffer(0)]],
    device const float* w [[buffer(1)]],
    device float* grad_out [[buffer(2)]],
    device const int* g_exp_ptr [[buffer(3)]],
    constant uint& N [[buffer(4)]],
    constant uint& D [[buffer(5)]],
    constant float& fmax [[buffer(6)]],
    constant uint& flags [[buffer(7)]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tg_sz [[threads_per_threadgroup]]
) {
    if (tg_id >= N) return;
    const bool has_g_exp = (flags & 1u) != 0u;
    const bool g_exp_per_row = (flags & 2u) != 0u;

    threadgroup uint red_u[8];
    threadgroup float red_f[8];

    device const float* w_row = w + size_t(tg_id) * size_t(D);
    device const float* g_row = grad_q + size_t(tg_id) * size_t(D);
    device float* out_row = grad_out + size_t(tg_id) * size_t(D);

    uint lmax_w = 0u, lmax_g = 0u, lnf_w = 0u, lnf_g = 0u;
    for (uint c = tid; c < D; c += tg_sz) {
        uint abw = as_type<uint>(w_row[c]) & 0x7FFFFFFFu;
        uint abg = as_type<uint>(g_row[c]) & 0x7FFFFFFFu;
        if (abw < 0x7F800000u) lmax_w = max(lmax_w, abw);
        else lnf_w = 1u;
        if (abg < 0x7F800000u) lmax_g = max(lmax_g, abg);
        else lnf_g = 1u;
    }
    uint max_w = scar_tg_max_u(lmax_w, tid, tg_sz, red_u);
    uint max_g = scar_tg_max_u(lmax_g, tid, tg_sz, red_u);
    uint has_nf_w = scar_tg_max_u(lnf_w, tid, tg_sz, red_u);
    uint has_nf_g = scar_tg_max_u(lnf_g, tid, tg_sz, red_u);

    if ((max_w == 0u && has_nf_w == 0u) || (max_g == 0u && has_nf_g == 0u)) {
        for (uint c = tid; c < D; c += tg_sz) out_row[c] = 0.0f;
        return;
    }

    int e_w = scar_extract_max_exp_from_abs_bits(max_w);
    int e_g = scar_extract_max_exp_from_abs_bits(max_g);
    int g_exp_v = has_g_exp ? g_exp_ptr[g_exp_per_row ? tg_id : 0u] : 0;

    float sum_ww = 0.0f;
    for (uint c = tid; c < D; c += tg_sz) {
        float ws = scar_scale_f32_preserve_nf(w_row[c], -e_w, false);
        sum_ww += ws * ws;
    }
    sum_ww = scar_tg_sum_f(sum_ww, tid, tg_sz, red_f);
    float rms_safe = (max_w == 0u && has_nf_w == 0u) ? 1.0f : sqrt(sum_ww / float(D));
    float inv_rms = 1.0f / rms_safe;
    float tau2 = 0.68f * 0.68f;

    float dot_jz = 0.0f;
    for (uint c = tid; c < D; c += tg_sz) {
        float ws = scar_scale_f32_preserve_nf(w_row[c], -e_w, false);
        float zf = ws * inv_rms;
        float z2 = zf * zf;
        float denom = tau2 + z2 * fabs(zf);
        float psi_p = (3.0f * tau2 * z2) / (denom * denom);
        float gs = scar_scale_f32_preserve_nf(g_row[c], -e_g, true);
        dot_jz += (psi_p * gs) * zf;
    }
    dot_jz = scar_tg_sum_f(dot_jz, tid, tg_sz, red_f);
    float mean_jz = dot_jz / float(D);
    int delta_e = e_g + g_exp_v - e_w;

    for (uint c = tid; c < D; c += tg_sz) {
        float ws = scar_scale_f32_preserve_nf(w_row[c], -e_w, false);
        float zf = ws * inv_rms;
        float z2 = zf * zf;
        float denom = tau2 + z2 * fabs(zf);
        float psi_p = (3.0f * tau2 * z2) / (denom * denom);
        float gs = scar_scale_f32_preserve_nf(g_row[c], -e_g, true);
        float diff_s = (psi_p * gs - mean_jz * zf) * inv_rms;
        float res = scar_scale_f32_preserve_nf(diff_s, delta_e, true);
        if (!isnan(res)) res = clamp(res, -fmax, fmax);
        out_row[c] = res;
    }
}
"""


# ---------------------------------------------------------------------------
# Family 2: P0 / P1 Small-Matrix Linalg (QR, Jacobi Eigh/SVD, Cayley, Halley, WY)
# ---------------------------------------------------------------------------

def _build_linalg_k64_source() -> str:
    return _MSL_COMMON_2E_HEADER + r"""
#pragma clang fp reassociate(off)

inline void scar_two_sum(float a, float b, thread float& s, thread float& e) {
    s = a + b;
    float v = s - a;
    e = (a - (s - v)) + (b - v);
}

inline void scar_two_prod_fma(float a, float b, thread float& p, thread float& e) {
    p = a * b;
    e = fma(a, b, -p);
}

inline bool scar_qr_ortho_col_3pass(
    device float* q_mat,
    threadgroup float* red_8x16,
    threadgroup float* red_f,
    threadgroup float* dots,
    uint rows,
    uint cols,
    uint j,
    uint tid,
    uint sid,
    uint lid,
    float pass0_thresh
) {
    const uint TG = 256u;
    float sum_sq0 = 0.0f;
    for (uint r = tid; r < rows; r += TG) {
        float v = q_mat[size_t(r) * cols + j];
        sum_sq0 += v * v;
    }
    float init_nrm = sqrt(scar_tg_sum_f(sum_sq0, tid, TG, red_f));
    if (!(init_nrm > 1e-12f)) return false;
    float inv_init = 1.0f / init_nrm;
    for (uint r = tid; r < rows; r += TG) {
        q_mat[size_t(r) * cols + j] *= inv_init;
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    if (j == 0u) return true;

    for (uint pass = 0u; pass < 3u; ++pass) {
        for (uint i0 = 0u; i0 < j; i0 += 16u) {
            uint cnt = min(16u, j - i0);
            float acc[16];
            for (uint k = 0u; k < 16u; ++k) acc[k] = 0.0f;
            for (uint r = tid; r < rows; r += TG) {
                size_t row_off = size_t(r) * cols;
                float qj = q_mat[row_off + j];
                for (uint k = 0u; k < cnt; ++k) {
                    acc[k] += qj * q_mat[row_off + (i0 + k)];
                }
            }
            for (uint k = 0u; k < cnt; ++k) {
                float s_acc = simd_sum(acc[k]);
                if (lid == 0u) red_8x16[sid * 16u + k] = s_acc;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid < cnt) {
                float tot = 0.0f;
                for (uint s_i = 0u; s_i < 8u; ++s_i) tot += red_8x16[s_i * 16u + tid];
                dots[i0 + tid] = tot;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        for (uint r = tid; r < rows; r += TG) {
            size_t row_off = size_t(r) * cols;
            float qj = q_mat[row_off + j];
            for (uint i = 0u; i < j; ++i) {
                qj -= dots[i] * q_mat[row_off + i];
            }
            q_mat[row_off + j] = qj;
        }
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

        float sum_sq = 0.0f;
        for (uint r = tid; r < rows; r += TG) {
            float v = q_mat[size_t(r) * cols + j];
            sum_sq += v * v;
        }
        float nrm = sqrt(scar_tg_sum_f(sum_sq, tid, TG, red_f));
        float thresh = (pass == 0u) ? pass0_thresh : 1e-3f;
        if (!(nrm > thresh)) return false;
        float inv_nrm = 1.0f / nrm;
        for (uint r = tid; r < rows; r += TG) {
            q_mat[size_t(r) * cols + j] *= inv_nrm;
        }
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    }
    return true;
}

kernel void qr_mgs2_k64_kernel(
    device const float* mat [[buffer(0)]],
    device const float* fb_cols [[buffer(1)]],
    device float* Q_out [[buffer(2)]],
    constant uint& B [[buffer(3)]],
    constant uint& rows [[buffer(4)]],
    constant uint& cols [[buffer(5)]],
    constant uint& has_fb [[buffer(6)]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_id [[threadgroup_position_in_grid]]
) {
    if (tg_id >= B) return;
    const uint TG = 256u;
    threadgroup uint red_u[8];
    threadgroup float red_f[8];
    threadgroup float red_8x16[128];
    threadgroup float dots[64];
    threadgroup uint best_row_tg[1];

    size_t mat_stride = size_t(rows) * size_t(cols);
    device const float* m_in = mat + size_t(tg_id) * mat_stride;
    device const float* fb_in = fb_cols + size_t(tg_id) * mat_stride;
    device float* q_mat = Q_out + size_t(tg_id) * mat_stride;

    // Pass 0: per-column 2^E normalization into Q_out
    for (uint j = 0u; j < cols; ++j) {
        uint lmax = 0u;
        for (uint r = tid; r < rows; r += TG) {
            uint ab = as_type<uint>(m_in[size_t(r) * cols + j]) & 0x7FFFFFFFu;
            if (ab < 0x7F800000u) lmax = max(lmax, ab);
        }
        uint max_ab = scar_tg_max_u(lmax, tid, TG, red_u);
        int e_col = scar_extract_max_exp_from_abs_bits(max_ab);
        for (uint r = tid; r < rows; r += TG) {
            q_mat[size_t(r) * cols + j] = (max_ab == 0u)
                ? 0.0f
                : scar_scale_f32_by_exp(m_in[size_t(r) * cols + j], -e_col, true);
        }
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

    const uint sid = tid >> 5;
    const uint lid = tid & 31u;
    const float dn = float(max(2u, rows));

    for (uint j = 0u; j < cols; ++j) {
        bool ok = scar_qr_ortho_col_3pass(
            q_mat, red_8x16, red_f, dots, rows, cols, j, tid, sid, lid, 1e-6f
        );

        if (!ok && has_fb != 0u) {
            uint lmax_fb = 0u;
            for (uint r = tid; r < rows; r += TG) {
                uint ab = as_type<uint>(fb_in[size_t(r) * cols + j]) & 0x7FFFFFFFu;
                if (ab < 0x7F800000u) lmax_fb = max(lmax_fb, ab);
            }
            uint max_fb = scar_tg_max_u(lmax_fb, tid, TG, red_u);
            if (max_fb != 0u) {
                int e_fb = scar_extract_max_exp_from_abs_bits(max_fb);
                for (uint r = tid; r < rows; r += TG) {
                    q_mat[size_t(r) * cols + j] = scar_scale_f32_by_exp(
                        fb_in[size_t(r) * cols + j], -e_fb, true
                    );
                }
                threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
                ok = scar_qr_ortho_col_3pass(
                    q_mat, red_8x16, red_f, dots, rows, cols, j, tid, sid, lid, 1e-5f
                );
            }
        }

        if (!ok) {
            for (uint attempt = 0u; attempt < 4u && !ok; ++attempt) {
                uint seed_eff = 199u + attempt * 37u;
                float m_chirp = float((seed_eff * 7u + 1u) % max(3u, rows - 1u))
                              + 0.3819660113f * float(((seed_eff * 13u + 3u) % 17u) + 1u);
                float ph = (float(j + 1u) * 1.61803398875f + float(seed_eff) * 0.7548776662f) * (2.0f * SCAR_PI_F);
                for (uint r = tid; r < rows; r += TG) {
                    float fr = float(r) + 0.5f;
                    float ang = (2.0f * SCAR_PI_F / dn) * ((float(j) + 0.5f) * fr + m_chirp * (fr * fr) / dn);
                    q_mat[size_t(r) * cols + j] = cos(ang + ph) + sin(ang - ph);
                }
                threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
                ok = scar_qr_ortho_col_3pass(
                    q_mat, red_8x16, red_f, dots, rows, cols, j, tid, sid, lid, 1e-5f
                );
            }
        }

        if (!ok && j < rows) {
            // Guaranteed orthogonal direction via pigeonhole principle: argmin_r sum_{i<j} Q[r, i]^2
            float local_min_e = 1e30f;
            uint local_min_r = 0u;
            for (uint r = tid; r < rows; r += TG) {
                float e_row = 0.0f;
                size_t row_off = size_t(r) * cols;
                for (uint i = 0u; i < j; ++i) {
                    float v = q_mat[row_off + i];
                    e_row += v * v;
                }
                if (e_row < local_min_e) {
                    local_min_e = e_row;
                    local_min_r = r;
                }
            }
            float min_e = -scar_tg_max_f(-local_min_e, tid, TG, red_f);
            uint cand_r = (local_min_e <= min_e + 1e-7f) ? local_min_r : rows;
            uint best_r = TG;
            // Deterministic tie-break via minimum row index
            cand_r = simd_min(cand_r);
            if (lid == 0u) red_u[sid] = cand_r;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                uint mr = rows;
                for (uint s_i = 0u; s_i < 8u; ++s_i) mr = min(mr, red_u[s_i]);
                best_row_tg[0] = (mr < rows) ? mr : 0u;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            best_r = best_row_tg[0];
            for (uint r = tid; r < rows; r += TG) {
                q_mat[size_t(r) * cols + j] = (r == best_r) ? 1.0f : 0.0f;
            }
            threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
            scar_qr_ortho_col_3pass(
                q_mat, red_8x16, red_f, dots, rows, cols, j, tid, sid, lid, 1e-7f
            );
        }
    }
}

kernel void jacobi_eigh_sym_k64_kernel(
    device const float* gram [[buffer(0)]],
    device float* evals_out [[buffer(1)]],
    device float* evecs_out [[buffer(2)]],
    constant uint& B [[buffer(3)]],
    constant uint& k [[buffer(4)]],
    constant uint& n_sweeps [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_id [[threadgroup_position_in_grid]]
) {
    if (tg_id >= B) return;
    const uint sg = tid >> 5;
    const uint lane = tid & 31u;
    threadgroup float A[4096];
    threadgroup uint sg_max_buf[8];
    threadgroup uint p_s[32];
    threadgroup uint q_s[32];
    threadgroup float c_s[32];
    threadgroup float s_s[32];
    threadgroup uint rot_s[32];
    threadgroup uint any_rot_s[1];

    const uint k_pad = k + (k & 1u);
    const uint half_k = k_pad >> 1;
    const uint m_rounds = (k_pad > 1u) ? (k_pad - 1u) : 0u;

    device const float* g_in = gram + size_t(tg_id) * size_t(k) * size_t(k);
    device float* ev_out = evals_out + size_t(tg_id) * size_t(k);
    device float* vec_out = evecs_out + size_t(tg_id) * size_t(k) * size_t(k);

    uint lmax = 0u;
    const uint kk = k * k;
    for (uint idx = tid; idx < kk; idx += 256u) {
        uint r = idx / k;
        uint c = idx - r * k;
        float v_rc = g_in[r * k + c];
        float v_cr = g_in[c * k + r];
        uint abr = as_type<uint>(v_rc) & 0x7FFFFFFFu;
        uint abc = as_type<uint>(v_cr) & 0x7FFFFFFFu;
        float s = 0.5f * ((abr < 0x7F800000u ? v_rc : 0.0f) + (abc < 0x7F800000u ? v_cr : 0.0f));
        uint abs_s = as_type<uint>(s) & 0x7FFFFFFFu;
        if (abs_s < 0x7F800000u) lmax = max(lmax, abs_s);
    }
    uint sg_lmax = simd_max(lmax);
    if (lane == 0u) sg_max_buf[sg] = sg_lmax;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint max_ab = max(
        max(max(sg_max_buf[0], sg_max_buf[1]), max(sg_max_buf[2], sg_max_buf[3])),
        max(max(sg_max_buf[4], sg_max_buf[5]), max(sg_max_buf[6], sg_max_buf[7]))
    );
    int e_a = scar_extract_max_exp_from_abs_bits(max_ab);

    const uint kkp = k_pad * k_pad;
    for (uint idx = tid; idx < kkp; idx += 256u) {
        uint r = idx / k_pad;
        uint c = idx - r * k_pad;
        float val = 0.0f;
        if (r < k && c < k && max_ab != 0u) {
            float v_rc = g_in[r * k + c];
            float v_cr = g_in[c * k + r];
            uint abr = as_type<uint>(v_rc) & 0x7FFFFFFFu;
            uint abc = as_type<uint>(v_cr) & 0x7FFFFFFFu;
            float s = 0.5f * ((abr < 0x7F800000u ? v_rc : 0.0f) + (abc < 0x7F800000u ? v_cr : 0.0f));
            val = scar_scale_f32_by_exp(s, -e_a, true);
        }
        A[idx] = val;
    }
    for (uint idx = tid; idx < kk; idx += 256u) {
        uint r = idx / k;
        uint c = idx - r * k;
        vec_out[idx] = (r == c) ? 1.0f : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

    const uint rc = tid & 63u;
    const uint jg = tid >> 6;

    if (k > 1u && max_ab != 0u) {
        for (uint sw = 0u; sw < n_sweeps; ++sw) {
            for (uint rd = 0u; rd < m_rounds; ++rd) {
                if (sg == 0u) {
                    uint p = 0u, q = 0u;
                    float c_val = 1.0f, s_val = 0.0f;
                    uint do_rot = 0u;
                    if (lane < half_k) {
                        if (lane == 0u) {
                            p = 0u;
                            q = 1u + ((m_rounds - 1u - rd) % m_rounds);
                        } else {
                            p = 1u + ((lane - 1u + m_rounds - rd) % m_rounds);
                            q = 1u + ((m_rounds - lane - 1u + m_rounds - rd) % m_rounds);
                        }
                        if (p > q) { uint tmp = p; p = q; q = tmp; }
                        if (p < k && q < k) {
                            float app = A[p * k_pad + p];
                            float aqq = A[q * k_pad + q];
                            float apq = A[p * k_pad + q];
                            if (fabs(apq) > 1e-12f) {
                                do_rot = 1u;
                                float tau = (aqq - app) / (2.0f * apq);
                                float t = (tau >= 0.0f ? 1.0f : -1.0f) / (fabs(tau) + sqrt(1.0f + tau * tau));
                                c_val = rsqrt(1.0f + t * t);
                                s_val = t * c_val;
                            }
                        }
                        p_s[lane] = p;
                        q_s[lane] = q;
                        c_s[lane] = c_val;
                        s_s[lane] = s_val;
                        rot_s[lane] = do_rot;
                    }
                    uint ar = simd_max(do_rot);
                    if (lane == 0u) any_rot_s[0] = ar;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                if (any_rot_s[0] != 0u) {
                    if (rc < k) {
                        for (uint j = jg; j < half_k; j += 4u) {
                            if (rot_s[j] != 0u) {
                                uint pj = p_s[j];
                                uint qj = q_s[j];
                                float cj = c_s[j];
                                float sj = s_s[j];
                                float ap = A[pj * k_pad + rc];
                                float aq = A[qj * k_pad + rc];
                                A[pj * k_pad + rc] = cj * ap - sj * aq;
                                A[qj * k_pad + rc] = sj * ap + cj * aq;
                            }
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);

                    if (rc < k) {
                        for (uint j = jg; j < half_k; j += 4u) {
                            if (rot_s[j] != 0u) {
                                uint pj = p_s[j];
                                uint qj = q_s[j];
                                float cj = c_s[j];
                                float sj = s_s[j];
                                float ap = A[rc * k_pad + pj];
                                float aq = A[rc * k_pad + qj];
                                A[rc * k_pad + pj] = cj * ap - sj * aq;
                                A[rc * k_pad + qj] = sj * ap + cj * aq;

                                float vp = vec_out[rc * k + pj];
                                float vq = vec_out[rc * k + qj];
                                vec_out[rc * k + pj] = cj * vp - sj * vq;
                                vec_out[rc * k + qj] = sj * vp + cj * vq;
                            }
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
                }
            }
        }
    }

    for (uint i = tid; i < k; i += 256u) {
        ev_out[i] = (max_ab == 0u) ? 0.0f : scar_scale_f32_by_exp(A[i * k_pad + i], e_a, true);
    }
}

kernel void one_sided_jacobi_svd_k64_kernel(
    device const float* r0 [[buffer(0)]],
    device float* v_out [[buffer(1)]],
    constant uint& r_rows [[buffer(2)]],
    constant uint& n [[buffer(3)]],
    constant uint& n_sweeps [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup float B[4096];
    threadgroup float V[4096];

    const uint n_pad = n + (n & 1u);
    const uint half_n = n_pad >> 1;
    const uint m_rounds = (n_pad > 1u) ? (n_pad - 1u) : 0u;

    uint lmax_b = 0u;
    for (uint r = 0u; r < r_rows; ++r) {
        for (uint c = tid; c < n; c += 32u) {
            uint ab = as_type<uint>(r0[r * n + c]) & 0x7FFFFFFFu;
            if (ab < 0x7F800000u) lmax_b = max(lmax_b, ab);
        }
    }
    uint max_ab_b = simd_max(lmax_b);
    int e_b = scar_extract_max_exp_from_abs_bits(max_ab_b);

    for (uint r = 0u; r < r_rows; ++r) {
        for (uint c = tid; c < n_pad; c += 32u) {
            B[r * n_pad + c] = (c < n && max_ab_b != 0u)
                ? scar_scale_f32_by_exp(r0[r * n + c], -e_b, true)
                : 0.0f;
        }
    }
    for (uint r = 0u; r < n_pad; ++r) {
        for (uint c = tid; c < n_pad; c += 32u) {
            V[r * n_pad + c] = (r == c) ? 1.0f : 0.0f;
        }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    if (n > 1u && max_ab_b != 0u) {
        for (uint sw = 0u; sw < n_sweeps; ++sw) {
            for (uint rd = 0u; rd < m_rounds; ++rd) {
                uint p = 0u, q = 0u;
                if (tid < half_n) {
                    if (tid == 0u) {
                        p = 0u;
                        q = 1u + ((m_rounds - 1u - rd) % m_rounds);
                    } else {
                        p = 1u + ((tid - 1u + m_rounds - rd) % m_rounds);
                        q = 1u + ((m_rounds - tid - 1u + m_rounds - rd) % m_rounds);
                    }
                    if (p > q) { uint tmp = p; p = q; q = tmp; }
                }
                for (uint j = 0u; j < half_n; ++j) {
                    uint pj = simd_shuffle(p, ushort(j));
                    uint qj = simd_shuffle(q, ushort(j));
                    if (pj >= n || qj >= n) continue;

                    uint lmax = 0u;
                    for (uint r = tid; r < r_rows; r += 32u) {
                        uint abp = as_type<uint>(B[r * n_pad + pj]) & 0x7FFFFFFFu;
                        uint abq = as_type<uint>(B[r * n_pad + qj]) & 0x7FFFFFFFu;
                        if (abp < 0x7F800000u) lmax = max(lmax, abp);
                        if (abq < 0x7F800000u) lmax = max(lmax, abq);
                    }
                    uint pair_max = simd_max(lmax);
                    if (pair_max == 0u) continue;
                    int e_p = scar_extract_max_exp_from_abs_bits(pair_max);

                    float alpha = 0.0f, beta = 0.0f, gamma = 0.0f;
                    for (uint r = tid; r < r_rows; r += 32u) {
                        float bp = scar_scale_f32_by_exp(B[r * n_pad + pj], -e_p, true);
                        float bq = scar_scale_f32_by_exp(B[r * n_pad + qj], -e_p, true);
                        alpha += bp * bp;
                        beta += bq * bq;
                        gamma += bp * bq;
                    }
                    alpha = simd_sum(alpha);
                    beta = simd_sum(beta);
                    gamma = simd_sum(gamma);

                    if (fabs(gamma) <= 1e-7f * max(sqrt(alpha * beta), 1e-38f)) continue;

                    float tau = (beta - alpha) / (2.0f * gamma);
                    float t = (tau >= 0.0f ? 1.0f : -1.0f) / (fabs(tau) + sqrt(1.0f + tau * tau));
                    float c_val = rsqrt(1.0f + t * t);
                    float s_val = t * c_val;

                    for (uint r = tid; r < r_rows; r += 32u) {
                        float bp = B[r * n_pad + pj];
                        float bq = B[r * n_pad + qj];
                        B[r * n_pad + pj] = c_val * bp - s_val * bq;
                        B[r * n_pad + qj] = s_val * bp + c_val * bq;
                    }
                    for (uint r = tid; r < n; r += 32u) {
                        float vp = V[r * n_pad + pj];
                        float vq = V[r * n_pad + qj];
                        V[r * n_pad + pj] = c_val * vp - s_val * vq;
                        V[r * n_pad + qj] = s_val * vp + c_val * vq;
                    }
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
        }
    }

    for (uint r = 0u; r < n; ++r) {
        for (uint c = tid; c < n; c += 32u) {
            v_out[r * n + c] = V[r * n_pad + c];
        }
    }
}

kernel void gauss_jordan_inv_16_kernel(
    device const float* m_in [[buffer(0)]],
    device float* m_out [[buffer(1)]],
    constant uint& N [[buffer(2)]],
    constant uint& m [[buffer(3)]],
    constant float& dt [[buffer(4)]],
    constant uint& mode [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_id [[threadgroup_position_in_grid]]
) {
    // 4 SIMD groups per threadgroup (TG=128), 1 SIMD group (32 lanes) per matrix
    const uint sg_id = tid >> 5;
    const uint lane = tid & 31u;
    const uint mat_idx = tg_id * 4u + sg_id;
    if (mat_idx >= N) return;

    threadgroup float aug[4][16][32];
    threadgroup float rhs[4][16][16];

    device const float* src = m_in + size_t(mat_idx) * size_t(m) * size_t(m);
    device float* dst = m_out + size_t(mat_idx) * size_t(m) * size_t(m);

    const float half_dt = 0.5f * dt;
    uint lmax = 0u;
    if (lane < m) {
        for (uint r = 0u; r < m; ++r) {
            float v = src[r * m + lane];
            uint ab = as_type<uint>(v) & 0x7FFFFFFFu;
            float fv = (ab < 0x7F800000u) ? v : 0.0f;
            if (mode == 0u) {
                // already formed M
                lmax = max(lmax, as_type<uint>(fv) & 0x7FFFFFFFu);
            } else {
                // M = I - 0.5*dt*A
                float mv = ((r == lane) ? 1.0f : 0.0f) - half_dt * fv;
                lmax = max(lmax, as_type<uint>(mv) & 0x7FFFFFFFu);
            }
        }
    }
    uint max_ab = simd_max(lmax);
    int e_m = scar_extract_max_exp_from_abs_bits(max_ab);

    for (uint r = 0u; r < m; ++r) {
        if (lane < m) {
            float v = src[r * m + lane];
            uint ab = as_type<uint>(v) & 0x7FFFFFFFu;
            float fv = (ab < 0x7F800000u) ? v : 0.0f;
            float mv = (mode == 0u) ? fv : (((r == lane) ? 1.0f : 0.0f) - half_dt * fv);
            aug[sg_id][r][lane] = (max_ab == 0u) ? 0.0f : scar_scale_f32_by_exp(mv, -e_m, true);
            if (mode == 2u) {
                rhs[sg_id][r][lane] = ((r == lane) ? 1.0f : 0.0f) + half_dt * fv;
            }
        } else if (lane < 2u * m) {
            uint c_i = lane - m;
            aug[sg_id][r][lane] = (r == c_i) ? 1.0f : 0.0f;
        }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    for (uint k = 0u; k < m; ++k) {
        float col_val = (lane >= k && lane < m) ? fabs(aug[sg_id][lane][k]) : -1.0f;
        float piv_max = simd_max(col_val);
        uint cand_r = (col_val == piv_max && lane >= k && lane < m) ? lane : m;
        uint piv_r = simd_min(cand_r);
        if (piv_r >= m) piv_r = k;

        if (piv_r != k && lane < 2u * m) {
            float tmp = aug[sg_id][k][lane];
            aug[sg_id][k][lane] = aug[sg_id][piv_r][lane];
            aug[sg_id][piv_r][lane] = tmp;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        float piv = aug[sg_id][k][k];
        if (fabs(piv) <= 1e-30f) continue;
        float inv_piv = 1.0f / piv;
        if (lane < 2u * m) {
            aug[sg_id][k][lane] *= inv_piv;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        float piv_row_lane = (lane < 2u * m) ? aug[sg_id][k][lane] : 0.0f;
        for (uint r = 0u; r < m; ++r) {
            if (r == k) continue;
            float factor = aug[sg_id][r][k];
            if (lane < 2u * m) {
                aug[sg_id][r][lane] -= factor * piv_row_lane;
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (mode != 2u) {
        for (uint r = 0u; r < m; ++r) {
            if (lane < m) {
                float inv_s = aug[sg_id][r][m + lane];
                dst[r * m + lane] = (max_ab == 0u) ? ((r == lane) ? 1.0f : 0.0f)
                                                   : scar_scale_f32_by_exp(inv_s, -e_m, true);
            }
        }
    } else {
        for (uint r = 0u; r < m; ++r) {
            if (lane < m) {
                float acc = 0.0f;
                for (uint j = 0u; j < m; ++j) {
                    float m_inv_rj = (max_ab == 0u) ? ((r == j) ? 1.0f : 0.0f)
                                                    : scar_scale_f32_by_exp(aug[sg_id][r][m + j], -e_m, true);
                    acc += m_inv_rj * rhs[sg_id][j][lane];
                }
                dst[r * m + lane] = acc;
            }
        }
    }
}

kernel void spd_cholesky_inv_k64_kernel(
    device const float* g_in [[buffer(0)]],
    device float* g_out [[buffer(1)]],
    constant uint& N [[buffer(2)]],
    constant uint& m [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_id [[threadgroup_position_in_grid]]
) {
    if (tg_id >= N) return;
    threadgroup float L[4096];
    threadgroup float diag_inv[64];
    threadgroup uint red_u[8];

    device const float* src = g_in + size_t(tg_id) * size_t(m) * size_t(m);
    device float* dst = g_out + size_t(tg_id) * size_t(m) * size_t(m);

    uint lmax = 0u;
    for (uint r = 0u; r < m; ++r) {
        for (uint c = tid; c < m; c += 64u) {
            float v_rc = src[r * m + c];
            float v_cr = src[c * m + r];
            uint abr = as_type<uint>(v_rc) & 0x7FFFFFFFu;
            uint abc = as_type<uint>(v_cr) & 0x7FFFFFFFu;
            if (abr < 0x7F800000u && abr > lmax) lmax = abr;
            if (abc < 0x7F800000u && abc > lmax) lmax = abc;
        }
    }
    uint max_ab = scar_tg_max_u(lmax, tid, 64u, red_u);
    int e_g = scar_extract_max_exp_from_abs_bits(max_ab);

    for (uint r = 0u; r < m; ++r) {
        for (uint c = tid; c < m; c += 64u) {
            if (max_ab == 0u) {
                L[r * m + c] = (r == c) ? 1.0f : 0.0f;
            } else {
                float v_rc = src[r * m + c];
                float v_cr = src[c * m + r];
                uint abr = as_type<uint>(v_rc) & 0x7FFFFFFFu;
                uint abc = as_type<uint>(v_cr) & 0x7FFFFFFFu;
                float sr = (abr < 0x7F800000u) ? scar_scale_f32_by_exp(v_rc, -e_g, true) : 0.0f;
                float sc = (abc < 0x7F800000u) ? scar_scale_f32_by_exp(v_cr, -e_g, true) : 0.0f;
                L[r * m + c] = 0.5f * (sr + sc);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Cholesky G_s = L L^T (lower triangle of L)
    for (uint k = 0u; k < m; ++k) {
        if (tid == 0u) {
            float s = L[k * m + k];
            for (uint j = 0u; j < k; ++j) {
                float lkj = L[k * m + j];
                s -= lkj * lkj;
            }
            L[k * m + k] = sqrt(max(s, 1e-12f));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float lkk = L[k * m + k];
        float inv_lkk = 1.0f / lkk;
        uint r = k + 1u + tid;
        if (r < m) {
            float s = L[r * m + k];
            for (uint j = 0u; j < k; ++j) {
                s -= L[r * m + j] * L[k * m + j];
            }
            L[r * m + k] = s * inv_lkk;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Invert lower triangular L -> store Inv[r, c] (r > c) in upper triangle L[c * m + r], diag in diag_inv[c]
    if (tid < m) {
        uint c = tid;
        float dc = 1.0f / L[c * m + c];
        diag_inv[c] = dc;
        for (uint r = c + 1u; r < m; ++r) {
            float s = L[r * m + c] * dc;
            for (uint k = c + 1u; k < r; ++k) {
                s += L[r * m + k] * L[c * m + k];
            }
            L[c * m + r] = -s / L[r * m + r];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // G_s^{-1} = Inv^T Inv (scaled space)
    int shift_out = (max_ab == 0u) ? 0 : -e_g;
    for (uint r = 0u; r < m; ++r) {
        if (tid < m) {
            uint c = tid;
            uint k0 = max(r, c);
            float dot = 0.0f;
            for (uint k = k0; k < m; ++k) {
                float ikr = (k == r) ? diag_inv[r] : L[r * m + k];
                float ikc = (k == c) ? diag_inv[c] : L[c * m + k];
                dot += ikr * ikc;
            }
            dst[r * m + c] = dot;
        }
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

    // 1-step fma TwoProd/TwoSum Cholesky residual refinement when well-conditioned
    float max_dinv = 0.0f;
    for (uint i = 0u; i < m; ++i) {
        max_dinv = max(max_dinv, diag_inv[i]);
    }
    if (max_ab != 0u && max_dinv < 1e5f && isfinite(max_dinv)) {
        threadgroup float row_gs[64];
        float r_col[64];
        for (uint r = 0u; r < m; ++r) {
            if (tid < m) {
                float v1 = src[r * m + tid];
                float v2 = src[tid * m + r];
                uint ab1 = as_type<uint>(v1) & 0x7FFFFFFFu;
                uint ab2 = as_type<uint>(v2) & 0x7FFFFFFFu;
                float s1 = (ab1 < 0x7F800000u) ? scar_scale_f32_by_exp(v1, -e_g, true) : 0.0f;
                float s2 = (ab2 < 0x7F800000u) ? scar_scale_f32_by_exp(v2, -e_g, true) : 0.0f;
                row_gs[tid] = 0.5f * (s1 + s2);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid < m) {
                uint c = tid;
                float sum_hi = 0.0f;
                float sum_lo = 0.0f;
                for (uint j = 0u; j < m; ++j) {
                    float gs_rj = row_gs[j];
                    float x0_jc = dst[j * m + c];
                    float p = 0.0f, pe = 0.0f, s_hi = 0.0f, s_lo = 0.0f;
                    scar_two_prod_fma(gs_rj, x0_jc, p, pe);
                    scar_two_sum(sum_hi, p, s_hi, s_lo);
                    sum_hi = s_hi;
                    sum_lo += s_lo + pe;
                }
                float target = (r == c) ? 1.0f : 0.0f;
                float d_hi = 0.0f, d_lo = 0.0f;
                scar_two_sum(target, -sum_hi, d_hi, d_lo);
                r_col[r] = d_hi + (d_lo - sum_lo);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (tid < m) {
            // y_col = Inv * r_col (Inv is lower triangular: Inv[r,k] = L[k*m+r] for k < r)
            for (int r = int(m) - 1; r >= 0; --r) {
                uint ur = uint(r);
                float acc = diag_inv[ur] * r_col[ur];
                for (uint k = 0u; k < ur; ++k) {
                    acc += L[k * m + ur] * r_col[k];
                }
                r_col[ur] = acc;
            }
            // dx_col = Inv^T * y_col (Inv^T[r,k] = Inv[k,r] = L[r*m+k] for k > r)
            for (uint r = 0u; r < m; ++r) {
                float acc = diag_inv[r] * r_col[r];
                for (uint k = r + 1u; k < m; ++k) {
                    acc += L[r * m + k] * r_col[k];
                }
                r_col[r] = acc;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < m) {
            uint c = tid;
            for (uint r = 0u; r < m; ++r) {
                float x0 = dst[r * m + c];
                float x1 = x0 + r_col[r];
                L[r * m + c] = isfinite(x1) ? x1 : x0;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint r = 0u; r < m; ++r) {
            if (tid < m) {
                uint c = tid;
                float sym_x = 0.5f * (L[r * m + c] + L[c * m + r]);
                dst[r * m + c] = scar_scale_f32_by_exp(sym_x, shift_out, true);
            }
        }
    } else {
        for (uint r = 0u; r < m; ++r) {
            if (tid < m) {
                uint c = tid;
                dst[r * m + c] = scar_scale_f32_by_exp(dst[r * m + c], shift_out, true);
            }
        }
    }
}

kernel void solve_linear_k64_kernel(
    device const float* a_in [[buffer(0)]],
    device const float* b_in [[buffer(1)]],
    device float* x_out [[buffer(2)]],
    constant uint& n [[buffer(3)]],
    constant uint& m [[buffer(4)]],
    constant float& pivot_rtol [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_id [[threadgroup_position_in_grid]]
) {
    threadgroup float LU[4096];
    threadgroup float X_tile[2048];
    threadgroup int e_a_row[64];
    threadgroup uint a_row_pos[64];
    threadgroup uint piv[64];
    threadgroup uint red_u[8];
    threadgroup float red_f[8];

    const uint col_base = tg_id * 32u;
    const uint col = col_base + tid;
    const bool my_col = (tid < 32u) && (col < m);

    uint local_nf = 0u;
    for (uint idx = tid; idx < n * n; idx += 64u) {
        if ((as_type<uint>(a_in[idx]) & 0x7FFFFFFFu) >= 0x7F800000u) local_nf = 1u;
    }
    for (uint idx = tid; idx < n * m; idx += 64u) {
        if ((as_type<uint>(b_in[idx]) & 0x7FFFFFFFu) >= 0x7F800000u) local_nf = 1u;
    }
    uint has_nf = scar_tg_max_u(local_nf, tid, 64u, red_u);
    if (has_nf != 0u) {
        if (my_col) {
            for (uint r = 0u; r < n; ++r) x_out[r * m + col] = 0.0f;
        }
        return;
    }

    if (tid < n) {
        uint rmax = 0u;
        for (uint c = 0u; c < n; ++c) {
            uint ab = as_type<uint>(a_in[tid * n + c]) & 0x7FFFFFFFu;
            rmax = max(rmax, ab);
        }
        a_row_pos[tid] = (rmax != 0u) ? 1u : 0u;
        int er = scar_extract_max_exp_from_abs_bits(rmax);
        e_a_row[tid] = er;
        for (uint c = 0u; c < n; ++c) {
            LU[tid * n + c] = (rmax != 0u) ? scar_scale_f32_by_exp(a_in[tid * n + c], -er, true) : 0.0f;
        }
        piv[tid] = tid;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int e_sol = 0;
    bool has_act = false;
    if (my_col) {
        int max_de = -1000000;
        for (uint r = 0u; r < n; ++r) {
            if (a_row_pos[r] != 0u) {
                uint bab = as_type<uint>(b_in[r * m + col]) & 0x7FFFFFFFu;
                if (bab != 0u) {
                    int eb = scar_extract_max_exp_from_abs_bits(bab);
                    int de = eb - e_a_row[r];
                    if (!has_act || de > max_de) max_de = de;
                    has_act = true;
                }
            }
        }
        e_sol = has_act ? max_de : 0;
        for (uint r = 0u; r < n; ++r) {
            float val = 0.0f;
            if (has_act && a_row_pos[r] != 0u) {
                float bv = b_in[r * m + col];
                uint bab = as_type<uint>(bv) & 0x7FFFFFFFu;
                if (bab != 0u) {
                    int eb = scar_extract_max_exp_from_abs_bits(bab);
                    int shift_b = max((eb - e_a_row[r]) - e_sol, -150);
                    float b_sc = scar_scale_f32_by_exp(bv, -eb, true);
                    val = scar_scale_f32_by_exp(b_sc, shift_b, true);
                }
            }
            X_tile[r * 32u + tid] = val;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    bool all_piv_ok = true;
    for (uint k = 0u; k < n; ++k) {
        float col_abs = (tid >= k && tid < n) ? fabs(LU[tid * n + k]) : -1.0f;
        float max_abs = scar_tg_max_f(col_abs, tid, 64u, red_f);
        uint inv_cand = (tid >= k && tid < n && col_abs == max_abs) ? (n - tid) : 0u;
        uint best_inv = scar_tg_max_u(inv_cand, tid, 64u, red_u);
        uint piv_r = (best_inv > 0u) ? (n - best_inv) : k;
        if (piv_r != k) {
            if (tid < n) {
                float tmp = LU[k * n + tid];
                LU[k * n + tid] = LU[piv_r * n + tid];
                LU[piv_r * n + tid] = tmp;
            }
            if (my_col) {
                float tmp_x = X_tile[k * 32u + tid];
                X_tile[k * 32u + tid] = X_tile[piv_r * 32u + tid];
                X_tile[piv_r * 32u + tid] = tmp_x;
            }
            if (tid == 0u) {
                uint tp = piv[k];
                piv[k] = piv[piv_r];
                piv[piv_r] = tp;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float ukk = LU[k * n + k];
        if (fabs(ukk) <= pivot_rtol || !isfinite(ukk)) {
            all_piv_ok = false;
            uint r = k + 1u + tid;
            if (r < n) LU[r * n + k] = 0.0f;
        } else {
            float inv_ukk = 1.0f / ukk;
            uint r = k + 1u + tid;
            if (r < n) {
                float mult = LU[r * n + k] * inv_ukk;
                LU[r * n + k] = mult;
                for (uint c = k + 1u; c < n; ++c) {
                    LU[r * n + c] -= mult * LU[k * n + c];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (my_col) {
        if (!has_act) {
            for (uint r = 0u; r < n; ++r) x_out[r * m + col] = 0.0f;
            return;
        }
        // Forward substitution: L y = P b_eq
        for (uint r = 1u; r < n; ++r) {
            float s = X_tile[r * 32u + tid];
            for (uint j = 0u; j < r; ++j) {
                s -= LU[r * n + j] * X_tile[j * 32u + tid];
            }
            X_tile[r * 32u + tid] = s;
        }
        // Backward substitution: U x = y
        for (int r = int(n) - 1; r >= 0; --r) {
            uint ur = uint(r);
            float urr = LU[ur * n + ur];
            if (fabs(urr) <= pivot_rtol || !isfinite(urr)) {
                X_tile[ur * 32u + tid] = 0.0f;
            } else {
                float s = X_tile[ur * 32u + tid];
                for (uint j = ur + 1u; j < n; ++j) {
                    s -= LU[ur * n + j] * X_tile[j * 32u + tid];
                }
                X_tile[ur * 32u + tid] = s / urr;
            }
        }

        // 2 steps of fma TwoProd/TwoSum iterative refinement when non-singular
        if (all_piv_ok) {
            float dx_buf[64];
            for (uint it = 0u; it < 2u; ++it) {
                for (uint k = 0u; k < n; ++k) {
                    uint i = piv[k];
                    float b_eq_i = 0.0f;
                    if (a_row_pos[i] != 0u) {
                        float bv = b_in[i * m + col];
                        uint bab = as_type<uint>(bv) & 0x7FFFFFFFu;
                        if (bab != 0u) {
                            int eb = scar_extract_max_exp_from_abs_bits(bab);
                            int shift_b = max((eb - e_a_row[i]) - e_sol, -150);
                            float b_sc = scar_scale_f32_by_exp(bv, -eb, true);
                            b_eq_i = scar_scale_f32_by_exp(b_sc, shift_b, true);
                        }
                    }
                    float sum_hi = 0.0f;
                    float sum_lo = 0.0f;
                    if (a_row_pos[i] != 0u) {
                        int ei = e_a_row[i];
                        for (uint j = 0u; j < n; ++j) {
                            float a_ij = scar_scale_f32_by_exp(a_in[i * n + j], -ei, true);
                            float x_j = X_tile[j * 32u + tid];
                            float p = 0.0f, pe = 0.0f, s_hi = 0.0f, s_lo = 0.0f;
                            scar_two_prod_fma(a_ij, x_j, p, pe);
                            scar_two_sum(sum_hi, p, s_hi, s_lo);
                            sum_hi = s_hi;
                            sum_lo += s_lo + pe;
                        }
                    }
                    float d_hi = 0.0f, d_lo = 0.0f;
                    scar_two_sum(b_eq_i, -sum_hi, d_hi, d_lo);
                    dx_buf[k] = d_hi + (d_lo - sum_lo);
                }
                for (uint k = 1u; k < n; ++k) {
                    float s = dx_buf[k];
                    for (uint j = 0u; j < k; ++j) {
                        s -= LU[k * n + j] * dx_buf[j];
                    }
                    dx_buf[k] = s;
                }
                bool dx_fin = true;
                for (int k = int(n) - 1; k >= 0; --k) {
                    uint uk = uint(k);
                    float s = dx_buf[uk];
                    for (uint j = uk + 1u; j < n; ++j) {
                        s -= LU[uk * n + j] * dx_buf[j];
                    }
                    float v = s / LU[uk * n + uk];
                    if (!isfinite(v)) dx_fin = false;
                    dx_buf[uk] = v;
                }
                if (dx_fin) {
                    for (uint k = 0u; k < n; ++k) {
                        float cand = X_tile[k * 32u + tid] + dx_buf[k];
                        if (isfinite(cand)) X_tile[k * 32u + tid] = cand;
                    }
                }
            }
        }

        // Unscale by e_sol with overflow clamp to +/-FLT_MAX
        for (uint r = 0u; r < n; ++r) {
            float xv = X_tile[r * 32u + tid];
            if (!isfinite(xv) || xv == 0.0f) {
                x_out[r * m + col] = 0.0f;
            } else {
                x_out[r * m + col] = scar_scale_f32_by_exp(xv, e_sol, true);
            }
        }
    }
}

kernel void unit_tril_inv_k64_kernel(
    device const float* l_in [[buffer(0)]],
    device float* t_out [[buffer(1)]],
    constant uint& N [[buffer(2)]],
    constant uint& n [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tg_sz [[threads_per_threadgroup]]
) {
    if (tg_id >= N) return;
    threadgroup float M[4096];

    device const float* src = l_in + size_t(tg_id) * size_t(n) * size_t(n);
    device float* dst = t_out + size_t(tg_id) * size_t(n) * size_t(n);

    for (uint r = 0u; r < n; ++r) {
        for (uint c = tid; c < n; c += tg_sz) {
            M[r * n + c] = (r > c) ? src[r * n + c] : ((r == c) ? 1.0f : 0.0f);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < n) {
        uint c = tid;
        for (uint r = c + 1u; r < n; ++r) {
            float s = M[r * n + c]; // * T[c,c] == 1.0f
            for (uint k = c + 1u; k < r; ++k) {
                s += M[r * n + k] * M[c * n + k];
            }
            M[c * n + r] = -s;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint r = 0u; r < n; ++r) {
        for (uint c = tid; c < n; c += tg_sz) {
            dst[r * n + c] = (r < c) ? 0.0f : ((r == c) ? 1.0f : M[c * n + r]);
        }
    }
}
"""


# ---------------------------------------------------------------------------
# Family 3: Conway-Sloane E8 & Bottleneck #3 Fused E8 + FWHT-64 + Ternary + Vernier
# ---------------------------------------------------------------------------

def _build_e8_fused_source() -> str:
    return _MSL_COMMON_2E_HEADER + r"""
#include <metal_simdgroup_matrix>
constant uchar SCAR_D8_PAIR_LUT[8][8] = {
    {0u, 0u, 1u, 2u, 3u, 4u, 5u, 6u},
    {0u, 0u, 7u, 8u, 9u, 10u, 11u, 12u},
    {0u, 0u, 0u, 13u, 14u, 15u, 16u, 17u},
    {0u, 0u, 0u, 0u, 18u, 19u, 20u, 21u},
    {0u, 0u, 0u, 0u, 0u, 22u, 23u, 24u},
    {0u, 0u, 0u, 0u, 0u, 0u, 25u, 26u},
    {0u, 0u, 0u, 0u, 0u, 0u, 0u, 27u},
    {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u}
};

constant uchar SCAR_SPINOR_EVEN_LUT[256] = {
    113u,   0u,   0u, 114u,   0u, 115u, 116u,   0u,   0u, 117u, 118u,   0u, 119u,   0u,   0u, 120u,
      0u, 121u, 122u,   0u, 123u,   0u,   0u, 124u, 125u,   0u,   0u, 126u,   0u, 127u, 128u,   0u,
      0u, 129u, 130u,   0u, 131u,   0u,   0u, 132u, 133u,   0u,   0u, 134u,   0u, 135u, 136u,   0u,
    137u,   0u,   0u, 138u,   0u, 139u, 140u,   0u,   0u, 141u, 142u,   0u, 143u,   0u,   0u, 144u,
      0u, 145u, 146u,   0u, 147u,   0u,   0u, 148u, 149u,   0u,   0u, 150u,   0u, 151u, 152u,   0u,
    153u,   0u,   0u, 154u,   0u, 155u, 156u,   0u,   0u, 157u, 158u,   0u, 159u,   0u,   0u, 160u,
    161u,   0u,   0u, 162u,   0u, 163u, 164u,   0u,   0u, 165u, 166u,   0u, 167u,   0u,   0u, 168u,
      0u, 169u, 170u,   0u, 171u,   0u,   0u, 172u, 173u,   0u,   0u, 174u,   0u, 175u, 176u,   0u,
      0u, 177u, 178u,   0u, 179u,   0u,   0u, 180u, 181u,   0u,   0u, 182u,   0u, 183u, 184u,   0u,
    185u,   0u,   0u, 186u,   0u, 187u, 188u,   0u,   0u, 189u, 190u,   0u, 191u,   0u,   0u, 192u,
    193u,   0u,   0u, 194u,   0u, 195u, 196u,   0u,   0u, 197u, 198u,   0u, 199u,   0u,   0u, 200u,
      0u, 201u, 202u,   0u, 203u,   0u,   0u, 204u, 205u,   0u,   0u, 206u,   0u, 207u, 208u,   0u,
    209u,   0u,   0u, 210u,   0u, 211u, 212u,   0u,   0u, 213u, 214u,   0u, 215u,   0u,   0u, 216u,
      0u, 217u, 218u,   0u, 219u,   0u,   0u, 220u, 221u,   0u,   0u, 222u,   0u, 223u, 224u,   0u,
      0u, 225u, 226u,   0u, 227u,   0u,   0u, 228u, 229u,   0u,   0u, 230u,   0u, 231u, 232u,   0u,
    233u,   0u,   0u, 234u,   0u, 235u, 236u,   0u,   0u, 237u, 238u,   0u, 239u,   0u,   0u, 240u
};

kernel void conway_sloane_e8_pack_kernel(
    device const float* x_in [[buffer(0)]],
    device const float* lut_e8 [[buffer(1)]],
    device uchar* out_codes [[buffer(2)]],
    device float* out_deq_f32 [[buffer(3)]],
    device bfloat* out_deq_bf16 [[buffer(4)]],
    constant uint& n_blocks [[buffer(5)]],
    constant uint& flags [[buffer(6)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= n_blocks) return;
    const bool write_codes = (flags & 1u) != 0u;
    const bool write_f32 = (flags & 2u) != 0u;
    const bool write_bf16 = (flags & 4u) != 0u;

    device const float* x = x_in + size_t(gid) * 8;
    float x0 = x[0], x1 = x[1], x2 = x[2], x3 = x[3];
    float x4 = x[4], x5 = x[5], x6 = x[6], x7 = x[7];

    float best_s = 0.0f;
    uchar best_c = 0u;

    float xv[8] = {x0, x1, x2, x3, x4, x5, x6, x7};
    float max1 = -1.0f, max2 = -1.0f, min1 = INFINITY, sum_abs = 0.0f;
    int idx_max1 = 0, idx_max2 = 1, idx_min = 0, best_min_rank = 99;
    int m8 = 0, neg_cnt = 0;

    for (int k = 0; k < 8; ++k) {
        float xk = xv[k];
        float a = fabs(xk);
        sum_abs += a;
        if (a > max1) {
            max2 = max1; idx_max2 = idx_max1;
            max1 = a; idx_max1 = k;
        } else if (a > max2) {
            max2 = a; idx_max2 = k;
        }
        int is_pos = (xk > 0.0f) ? 1 : 0;
        int min_rank = (is_pos != 0) ? k : (15 - k);
        if (a < min1 || (a == min1 && min_rank < best_min_rank)) {
            min1 = a;
            idx_min = k;
            best_min_rank = min_rank;
        }
        if (is_pos != 0) {
            m8 |= (1 << (7 - k));
        } else {
            neg_cnt++;
        }
    }

    float s_d8 = 2.0f * (max1 + max2) - 4.0f;
    if (s_d8 > best_s) {
        int i = (idx_max1 < idx_max2) ? idx_max1 : idx_max2;
        int j = (idx_max1 < idx_max2) ? idx_max2 : idx_max1;
        int si = (xv[i] > 0.0f) ? 1 : 0;
        int sj = (xv[j] > 0.0f) ? 1 : 0;
        best_s = s_d8;
        best_c = uchar(1 + 4 * int(SCAR_D8_PAIR_LUT[i][j]) + 2 * si + sj);
    }

    float s_sp = sum_abs - ((neg_cnt & 1) != 0 ? (2.0f * min1) : 0.0f) - 4.0f;
    if (s_sp > best_s) {
        int m_even = ((neg_cnt & 1) != 0) ? (m8 ^ (1 << (7 - idx_min))) : m8;
        best_s = s_sp;
        best_c = SCAR_SPINOR_EVEN_LUT[m_even];
    }

    if (1.5f * sum_abs > 9.0f + best_s) {
        float a0 = x0 + x1, a1 = x0 - x1, a2 = x2 + x3, a3 = x2 - x3;
        float a4 = x4 + x5, a5 = x4 - x5, a6 = x6 + x7, a7 = x6 - x7;
        float b0 = a0 + a2, b1 = a1 + a3, b2 = a0 - a2, b3 = a1 - a3;
        float b4 = a4 + a6, b5 = a5 + a7, b6 = a4 - a6, b7 = a5 - a7;
        float z[8] = {
            b0 + b4, b1 + b5, b2 + b6, b3 + b7,
            b0 - b4, b1 - b5, b2 - b6, b3 - b7
        };
        float s_h0 = 1.5f * z[0] - 9.0f;
        if (s_h0 > best_s) {
            best_s = s_h0;
            best_c = 241u;
        }
        for (int r = 1; r < 8; ++r) {
            float zr = z[r];
            float s_hr = 1.5f * fabs(zr) - 9.0f;
            if (s_hr > best_s) {
                best_s = s_hr;
                best_c = uchar(242 + 2 * (r - 1) + ((zr < 0.0f) ? 1 : 0));
            }
        }
    }

    if (write_codes) out_codes[gid] = best_c;
    if (write_f32) {
        device const float* u = lut_e8 + size_t(best_c) * 8;
        device float* dst = out_deq_f32 + size_t(gid) * 8;
        for (uint d = 0u; d < 8u; ++d) dst[d] = u[d];
    }
    if (write_bf16) {
        device const float* u = lut_e8 + size_t(best_c) * 8;
        device bfloat* dst_b = out_deq_bf16 + size_t(gid) * 8;
        for (uint d = 0u; d < 8u; ++d) dst_b[d] = bfloat(u[d]);
    }
}

kernel void fwht64_rademacher_kernel(
    device const float* x_in [[buffer(0)]],
    device float* x_out [[buffer(1)]],
    constant uint& N [[buffer(2)]],
    constant uint& I [[buffer(3)]],
    constant uint& inverse [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_id [[threadgroup_position_in_grid]]
) {
    uint n_blk = I >> 6;
    uint total_blk = N * n_blk;
    if (tg_id >= total_blk) return;

    uint n = tg_id / n_blk;
    uint blk = (tg_id - n * n_blk) << 6;
    uint c0 = blk + 2u * tid;
    uint c1 = c0 + 1u;

    size_t row_off = size_t(n) * size_t(I);
    float v0 = x_in[row_off + c0];
    float v1 = x_in[row_off + c1];
    if (inverse == 0u) {
        v0 *= scar_rademacher_sign(c0);
        v1 *= scar_rademacher_sign(c1);
    }

    float a = v0 + v1;
    float b = v0 - v1;

    for (uint s = 0u; s < 5u; ++s) {
        uint mask = 1u << s;
        float ap = simd_shuffle_xor(a, ushort(mask));
        float bp = simd_shuffle_xor(b, ushort(mask));
        if ((tid & mask) == 0u) {
            a = a + ap;
            b = b + bp;
        } else {
            a = ap - a;
            b = bp - b;
        }
    }

    a *= 0.125f;
    b *= 0.125f;
    if (inverse != 0u) {
        a *= scar_rademacher_sign(c0);
        b *= scar_rademacher_sign(c1);
    }
    x_out[row_off + c0] = a;
    x_out[row_off + c1] = b;
}

kernel void ternary_a_proj_fwd_kernel(
    device const float* x_in [[buffer(0)]],
    device const uchar* a_tern [[buffer(1)]],
    device float* h_scar [[buffer(2)]],
    constant uint& N [[buffer(3)]],
    constant uint& I [[buffer(4)]],
    constant uint& R [[buffer(5)]],
    uint2 lid [[thread_position_in_threadgroup]],
    uint2 tgid [[threadgroup_position_in_grid]]
) {
    const uint tx = lid.x; // 0..31
    const uint ty = lid.y; // 0..7
    const uint tid = ty * 32u + tx;
    const uint n0 = tgid.y * 32u;
    const uint r0 = tgid.x * 32u;
    const uint r = r0 + tx;

    threadgroup float X_tile[32][65];
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const uint i_bytes = I >> 2;

    for (uint k0 = 0u; k0 < I; k0 += 64u) {
        for (uint m = 0u; m < 8u; ++m) {
            uint idx = tid + m * 256u;
            uint row = idx >> 6;
            uint col = idx & 63u;
            uint gn = n0 + row;
            X_tile[row][col] = (gn < N) ? x_in[size_t(gn) * size_t(I) + k0 + col] : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (r < R) {
            device const uchar* a_row = a_tern + size_t(r) * size_t(i_bytes) + (k0 >> 2);
            for (uint g4 = 0u; g4 < 16u; ++g4) {
                uchar pk = a_row[g4];
                float w0 = float(int(pk & 3u) - 1);
                float w1 = float(int((pk >> 2) & 3u) - 1);
                float w2 = float(int((pk >> 4) & 3u) - 1);
                float w3 = float(int((pk >> 6) & 3u) - 1);
                uint kb = g4 << 2;
                for (uint rn = 0u; rn < 4u; ++rn) {
                    uint lr = ty + 8u * rn;
                    acc[rn] += X_tile[lr][kb] * w0 + X_tile[lr][kb + 1u] * w1
                             + X_tile[lr][kb + 2u] * w2 + X_tile[lr][kb + 3u] * w3;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (r < R) {
        for (uint rn = 0u; rn < 4u; ++rn) {
            uint gn = n0 + ty + 8u * rn;
            if (gn < N) {
                h_scar[size_t(gn) * size_t(R) + r] = acc[rn];
            }
        }
    }
}

kernel void e8_vernier_ternary_b_gemm_fwd_kernel(
    device const float* x_rot_s [[buffer(0)]],
    device const uchar* codes_u8 [[buffer(1)]],
    device const float* lut_e8 [[buffer(2)]],
    device const uchar* b_tern [[buffer(3)]],
    device const float* h_scar [[buffer(4)]],
    device const uchar* vor_u8 [[buffer(5)]],
    device const char* vor_i8 [[buffer(6)]],
    device const half* bp_f16 [[buffer(7)]],
    device const float* h_fast [[buffer(8)]],
    device const float* tau_ptr [[buffer(9)]],
    device const float* gam_ptr [[buffer(10)]],
    device const int* e_out_ptr [[buffer(11)]],
    device float* y_out [[buffer(12)]],
    constant uint& N [[buffer(13)]],
    constant uint& I [[buffer(14)]],
    constant uint& O [[buffer(15)]],
    constant uint& R [[buffer(16)]],
    constant uint& R_p [[buffer(17)]],
    constant uint& vernier_bits [[buffer(18)]],
    constant float& v_delta [[buffer(19)]],
    constant float& tau_const [[buffer(20)]],
    constant float& gam_const [[buffer(21)]],
    constant uint& flags [[buffer(22)]],
    uint2 lid [[thread_position_in_threadgroup]],
    uint2 tgid [[threadgroup_position_in_grid]]
) {
    const uint tx = lid.x; // 0..63
    const uint ty = lid.y; // 0..3
    const uint tid = ty * 64u + tx;
    const uint n0 = tgid.y * 64u;
    const uint o0 = tgid.x * 64u;
    const uint o = o0 + tx;

    const bool tau_is_ptr = (flags & 1u) != 0u;
    const bool gam_is_ptr = (flags & 2u) != 0u;
    const bool has_e_out = (flags & 4u) != 0u;
    const bool e_out_per_row = (flags & 8u) != 0u;

    float tau_val = tau_is_ptr ? tau_ptr[0] : tau_const;
    float gam_val = gam_is_ptr ? gam_ptr[0] : gam_const;
    float inv_sqrt_i = rsqrt(float(I));
    float inv_sqrt_ir = (R > 0u) ? rsqrt(float(I) * float(R)) : 0.0f;

    threadgroup float lut_s[256][8];
    threadgroup float shared_xw[4608];
    threadgroup float* X_tile = &shared_xw[0];     // [64][36] = 2304
    threadgroup float* W_tile = &shared_xw[2304];  // [32][68] = 2176

    // Load E8 LUT [256, 8] into smem (256 threads, 8 floats/thread)
    for (uint d = 0u; d < 8u; ++d) {
        lut_s[tid][d] = lut_e8[size_t(tid) * 8u + d];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint sg = tid >> 5;
    const uint sg_n = sg >> 2; // 0..1 (32 rows each)
    const uint sg_o = sg & 3u; // 0..3 (16 cols each)
    simdgroup_float8x8 mc[4][2];
    for (uint rb = 0u; rb < 4u; ++rb) {
        mc[rb][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        mc[rb][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    const uint i_groups8 = I >> 3;
    const uint o_loc = tid >> 2; // 0..63
    const uint g_w = tid & 3u;   // 0..3
    const uint o_w = o0 + o_loc;
    const uint kb_w = g_w << 3;

    for (uint k0 = 0u; k0 < I; k0 += 32u) {
        for (uint m = 0u; m < 8u; ++m) {
            uint idx = tid + m * 256u;
            uint row = idx >> 5;
            uint col = idx & 31u;
            uint gn = n0 + row;
            X_tile[row * 36u + col] = (gn < N) ? x_rot_s[size_t(gn) * size_t(I) + k0 + col] : 0.0f;
        }
        if (o_w < O) {
            uchar code = codes_u8[size_t(o_w) * size_t(i_groups8) + (k0 >> 3) + g_w];
            float u0 = (code != 0u) ? lut_s[code][0] : 0.0f;
            float u1 = (code != 0u) ? lut_s[code][1] : 0.0f;
            float u2 = (code != 0u) ? lut_s[code][2] : 0.0f;
            float u3 = (code != 0u) ? lut_s[code][3] : 0.0f;
            float u4 = (code != 0u) ? lut_s[code][4] : 0.0f;
            float u5 = (code != 0u) ? lut_s[code][5] : 0.0f;
            float u6 = (code != 0u) ? lut_s[code][6] : 0.0f;
            float u7 = (code != 0u) ? lut_s[code][7] : 0.0f;
            if (vernier_bits == 4u) {
                device const uchar* v4 = vor_u8 + size_t(o_w) * size_t(I >> 1) + ((k0 + kb_w) >> 1);
                uchar b0 = v4[0], b1 = v4[1], b2 = v4[2], b3 = v4[3];
                u0 += float(int(b0 & 0xFu) - 8) * v_delta;
                u1 += float(int((b0 >> 4) & 0xFu) - 8) * v_delta;
                u2 += float(int(b1 & 0xFu) - 8) * v_delta;
                u3 += float(int((b1 >> 4) & 0xFu) - 8) * v_delta;
                u4 += float(int(b2 & 0xFu) - 8) * v_delta;
                u5 += float(int((b2 >> 4) & 0xFu) - 8) * v_delta;
                u6 += float(int(b3 & 0xFu) - 8) * v_delta;
                u7 += float(int((b3 >> 4) & 0xFu) - 8) * v_delta;
            } else if (vernier_bits == 8u) {
                device const char* v8 = vor_i8 + size_t(o_w) * size_t(I) + k0 + kb_w;
                u0 += float(v8[0]) * v_delta;
                u1 += float(v8[1]) * v_delta;
                u2 += float(v8[2]) * v_delta;
                u3 += float(v8[3]) * v_delta;
                u4 += float(v8[4]) * v_delta;
                u5 += float(v8[5]) * v_delta;
                u6 += float(v8[6]) * v_delta;
                u7 += float(v8[7]) * v_delta;
            }
            W_tile[kb_w * 68u + o_loc] = u0;
            W_tile[(kb_w + 1u) * 68u + o_loc] = u1;
            W_tile[(kb_w + 2u) * 68u + o_loc] = u2;
            W_tile[(kb_w + 3u) * 68u + o_loc] = u3;
            W_tile[(kb_w + 4u) * 68u + o_loc] = u4;
            W_tile[(kb_w + 5u) * 68u + o_loc] = u5;
            W_tile[(kb_w + 6u) * 68u + o_loc] = u6;
            W_tile[(kb_w + 7u) * 68u + o_loc] = u7;
        } else {
            for (uint d = 0u; d < 8u; ++d) {
                W_tile[(kb_w + d) * 68u + o_loc] = 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint ks = 0u; ks < 32u; ks += 8u) {
            simdgroup_float8x8 mb0, mb1;
            simdgroup_load(mb0, &W_tile[ks * 68u + sg_o * 16u], 68);
            simdgroup_load(mb1, &W_tile[ks * 68u + sg_o * 16u + 8u], 68);
            for (uint rb = 0u; rb < 4u; ++rb) {
                simdgroup_float8x8 ma;
                simdgroup_load(ma, &X_tile[(sg_n * 32u + rb * 8u) * 36u + ks], 36);
                simdgroup_multiply_accumulate(mc[rb][0], ma, mb0, mc[rb][0]);
                simdgroup_multiply_accumulate(mc[rb][1], ma, mb1, mc[rb][1]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint rb = 0u; rb < 4u; ++rb) {
        uint rbase = (sg_n * 32u + rb * 8u) * 68u + sg_o * 16u;
        simdgroup_store(mc[rb][0], &shared_xw[rbase], 68);
        simdgroup_store(mc[rb][1], &shared_xw[rbase + 8u], 68);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float acc_e8[16];
    for (uint rn = 0u; rn < 16u; ++rn) {
        acc_e8[rn] = shared_xw[(ty + 4u * rn) * 68u + tx];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float scale_e8 = tau_val * inv_sqrt_i;
    float acc_scar[16] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    threadgroup float* smem_h = &lut_s[0][0];
    threadgroup float* smem_b = &shared_xw[0];

    if (R > 0u && gam_val != 0.0f) {
        uint r_bytes = R >> 2;
        if (R <= 32u) {
            uint n_hs = 64u * R;
            for (uint k = tid; k < n_hs; k += 256u) {
                uint rn_l = k / R;
                uint kr_l = k - rn_l * R;
                uint gn_l = n0 + rn_l;
                smem_h[k] = (gn_l < N) ? h_scar[size_t(gn_l) * size_t(R) + kr_l] : 0.0f;
            }
            uint n_bt = 64u * r_bytes;
            for (uint k = tid; k < n_bt; k += 256u) {
                uint ol_l = k / r_bytes;
                uint kb_l = k - ol_l * r_bytes;
                uint go_l = o0 + ol_l;
                uchar pb = (go_l < O) ? b_tern[size_t(go_l) * size_t(r_bytes) + kb_l] : 0x55u;
                size_t boff = (size_t(ol_l) * size_t(R)) + (size_t(kb_l) << 2);
                smem_b[boff] = float(int(pb & 3u) - 1);
                smem_b[boff + 1u] = float(int((pb >> 2) & 3u) - 1);
                smem_b[boff + 2u] = float(int((pb >> 4) & 3u) - 1);
                smem_b[boff + 3u] = float(int((pb >> 6) & 3u) - 1);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (o < O) {
                for (uint kr = 0u; kr < R; ++kr) {
                    float bv = smem_b[tx * R + kr];
                    for (uint rn = 0u; rn < 16u; ++rn) {
                        acc_scar[rn] += smem_h[(ty + 4u * rn) * R + kr] * bv;
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        } else if (o < O) {
            device const uchar* b_row = b_tern + size_t(o) * size_t(r_bytes);
            for (uint kb = 0u; kb < r_bytes; ++kb) {
                uchar pb = b_row[kb];
                float w0 = float(int(pb & 3u) - 1);
                float w1 = float(int((pb >> 2) & 3u) - 1);
                float w2 = float(int((pb >> 4) & 3u) - 1);
                float w3 = float(int((pb >> 6) & 3u) - 1);
                uint rb = kb << 2;
                for (uint rn = 0u; rn < 16u; ++rn) {
                    uint gn = n0 + ty + 4u * rn;
                    if (gn < N) {
                        device const float* hs = h_scar + size_t(gn) * size_t(R) + rb;
                        acc_scar[rn] += hs[0] * w0 + hs[1] * w1 + hs[2] * w2 + hs[3] * w3;
                    }
                }
            }
        }
    }

    float acc_fast[16] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    if (R_p > 0u && tau_val != 0.0f) {
        if (R_p <= 32u) {
            uint n_hf = 64u * R_p;
            for (uint k = tid; k < n_hf; k += 256u) {
                uint rn_l = k / R_p;
                uint kp_l = k - rn_l * R_p;
                uint gn_l = n0 + rn_l;
                smem_h[k] = (gn_l < N) ? h_fast[size_t(gn_l) * size_t(R_p) + kp_l] : 0.0f;
            }
            uint n_bp = 64u * R_p;
            for (uint k = tid; k < n_bp; k += 256u) {
                uint ol_l = k / R_p;
                uint kp_l = k - ol_l * R_p;
                uint go_l = o0 + ol_l;
                float v = (go_l < O) ? float(bp_f16[size_t(go_l) * size_t(R_p) + kp_l]) : 0.0f;
                smem_b[k] = isfinite(v) ? v : 0.0f;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (o < O) {
                for (uint kp = 0u; kp < R_p; ++kp) {
                    float bpv = smem_b[tx * R_p + kp];
                    for (uint rn = 0u; rn < 16u; ++rn) {
                        acc_fast[rn] += smem_h[(ty + 4u * rn) * R_p + kp] * bpv;
                    }
                }
            }
        } else if (o < O) {
            device const half* bp_row = bp_f16 + size_t(o) * size_t(R_p);
            for (uint kp = 0u; kp < R_p; ++kp) {
                float bpv = float(bp_row[kp]);
                if (!isfinite(bpv)) bpv = 0.0f;
                for (uint rn = 0u; rn < 16u; ++rn) {
                    uint gn = n0 + ty + 4u * rn;
                    if (gn < N) {
                        acc_fast[rn] += h_fast[size_t(gn) * size_t(R_p) + kp] * bpv;
                    }
                }
            }
        }
    }

    if (o >= O) return;

    float scale_sc = gam_val * inv_sqrt_ir;
    for (uint rn = 0u; rn < 16u; ++rn) {
        uint gn = n0 + ty + 4u * rn;
        if (gn < N) {
            float val = acc_e8[rn] * scale_e8 + acc_scar[rn] * scale_sc + acc_fast[rn] * tau_val;
            if (has_e_out) {
                int eo = e_out_ptr[e_out_per_row ? gn : 0u];
                val = scar_scale_f32_by_exp(val, eo, true);
            }
            y_out[size_t(gn) * size_t(O) + o] = val;
        }
    }
}

kernel void ternary_b_t_proj_bwd_kernel(
    device const float* gy_in [[buffer(0)]],
    device const uchar* b_tern [[buffer(1)]],
    device float* g_xa_out [[buffer(2)]],
    device const float* gam_ptr [[buffer(3)]],
    constant uint& N [[buffer(4)]],
    constant uint& O [[buffer(5)]],
    constant uint& I [[buffer(6)]],
    constant uint& R [[buffer(7)]],
    constant float& gam_const [[buffer(8)]],
    constant uint& gam_is_ptr [[buffer(9)]],
    uint2 lid [[thread_position_in_threadgroup]],
    uint2 tgid [[threadgroup_position_in_grid]]
) {
    const uint tx = lid.x; // 0..31
    const uint ty = lid.y; // 0..7
    const uint tid = ty * 32u + tx;
    const uint n0 = tgid.y * 32u;
    const uint r0 = tgid.x * 32u;
    const uint r = r0 + tx;

    threadgroup float gy_tile[32][33];
    threadgroup uchar b_tile[32][8];

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const uint r_bytes = R >> 2;

    for (uint o0 = 0u; o0 < O; o0 += 32u) {
        for (uint m = 0u; m < 4u; ++m) {
            uint idx = tid + m * 256u; // 0..1023
            uint nl = idx >> 5;
            uint ol = idx & 31u;
            uint gn = n0 + nl;
            uint go = o0 + ol;
            gy_tile[nl][ol] = (gn < N && go < O) ? gy_in[size_t(gn) * size_t(O) + go] : 0.0f;
        }
        // Load 32 x 8 bytes of b_tern for ranks r0..r0+31
        {
            uint ol = tid >> 3; // 0..31
            uint rb = tid & 7u; // 0..7
            uint go = o0 + ol;
            uint grb = (r0 >> 2) + rb;
            b_tile[ol][rb] = (go < O && grb < r_bytes) ? b_tern[size_t(go) * size_t(r_bytes) + grb] : 0x55u;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (r < R) {
            uint rb_loc = tx >> 2;
            uint sh = (tx & 3u) << 1;
            uint cnt_o = min(32u, O - o0);
            for (uint ol = 0u; ol < cnt_o; ++ol) {
                uchar pb = b_tile[ol][rb_loc];
                float w = float(int((pb >> sh) & 3u) - 1);
                if (w != 0.0f) {
                    for (uint rn = 0u; rn < 4u; ++rn) {
                        acc[rn] += gy_tile[ty + 8u * rn][ol] * w;
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (r < R) {
        float gam_val = (gam_is_ptr != 0u) ? gam_ptr[0] : gam_const;
        float sc = gam_val * rsqrt(float(I) * float(R));
        for (uint rn = 0u; rn < 4u; ++rn) {
            uint gn = n0 + ty + 8u * rn;
            if (gn < N) {
                g_xa_out[size_t(gn) * size_t(R) + r] = acc[rn] * sc;
            }
        }
    }
}

kernel void e8_vernier_bwd_xr_fused_kernel(
    device const float* gy_in [[buffer(0)]],
    device const uchar* codes_u8 [[buffer(1)]],
    device const float* lut_e8 [[buffer(2)]],
    device const uchar* vor_u8 [[buffer(3)]],
    device const char* vor_i8 [[buffer(4)]],
    device const float* tau_ptr [[buffer(5)]],
    device float* grad_xr_out [[buffer(6)]],
    constant uint& N [[buffer(7)]],
    constant uint& O [[buffer(8)]],
    constant uint& I [[buffer(9)]],
    constant uint& vernier_bits [[buffer(10)]],
    constant float& v_delta [[buffer(11)]],
    constant float& tau_const [[buffer(12)]],
    constant uint& tau_is_ptr [[buffer(13)]],
    uint2 lid [[thread_position_in_threadgroup]],
    uint2 tgid [[threadgroup_position_in_grid]]
) {
    const uint tx = lid.x; // 0..63
    const uint ty = lid.y; // 0..3
    const uint tid = ty * 64u + tx; // 0..255
    const uint n0 = tgid.y * 64u;
    const uint i0 = tgid.x * 64u;
    const uint i = i0 + tx;

    threadgroup float lut_s[256][8];
    threadgroup float gy_tile[64][40];
    threadgroup float W_tile[32][72];

    for (uint d = 0u; d < 8u; ++d) {
        lut_s[tid][d] = lut_e8[size_t(tid) * 8u + d];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint sg = tid >> 5;
    const uint sg_n = sg >> 2;
    const uint sg_i = sg & 3u;
    simdgroup_float8x8 mc0[4];
    simdgroup_float8x8 mc1[4];
    for (uint rb = 0u; rb < 4u; ++rb) {
        mc0[rb] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        mc1[rb] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    const uint i_groups8 = I >> 3;
    const uint ol_w = tid >> 3;
    const uint gl_w = tid & 7u;
    const uint gg_w = (i0 >> 3) + gl_w;
    const uint k_base_w = gl_w << 3;

    for (uint o0 = 0u; o0 < O; o0 += 32u) {
        // Load gy_tile[64][32] (2048 floats -> 8 per thread)
        for (uint m = 0u; m < 8u; ++m) {
            uint idx = tid + m * 256u;
            uint nl = idx >> 5;
            uint ol = idx & 31u;
            uint gn = n0 + nl;
            uint go = o0 + ol;
            gy_tile[nl][ol] = (gn < N && go < O) ? gy_in[size_t(gn) * size_t(O) + go] : 0.0f;
        }
        // Cooperatively unpack W_tile[32][64] (256 threads = 32 O-rows x 8 E8 groups)
        uint go_w = o0 + ol_w;
        if (go_w < O && gg_w < i_groups8) {
            uchar code = codes_u8[size_t(go_w) * size_t(i_groups8) + gg_w];
            float w0 = (code != 0u) ? lut_s[code][0] : 0.0f;
            float w1 = (code != 0u) ? lut_s[code][1] : 0.0f;
            float w2 = (code != 0u) ? lut_s[code][2] : 0.0f;
            float w3 = (code != 0u) ? lut_s[code][3] : 0.0f;
            float w4 = (code != 0u) ? lut_s[code][4] : 0.0f;
            float w5 = (code != 0u) ? lut_s[code][5] : 0.0f;
            float w6 = (code != 0u) ? lut_s[code][6] : 0.0f;
            float w7 = (code != 0u) ? lut_s[code][7] : 0.0f;
            if (vernier_bits == 4u) {
                device const uchar* v4 = vor_u8 + size_t(go_w) * size_t(I >> 1) + ((i0 + k_base_w) >> 1);
                uchar b0 = v4[0], b1 = v4[1], b2 = v4[2], b3 = v4[3];
                w0 += float(int(b0 & 0xFu) - 8) * v_delta;
                w1 += float(int((b0 >> 4) & 0xFu) - 8) * v_delta;
                w2 += float(int(b1 & 0xFu) - 8) * v_delta;
                w3 += float(int((b1 >> 4) & 0xFu) - 8) * v_delta;
                w4 += float(int(b2 & 0xFu) - 8) * v_delta;
                w5 += float(int((b2 >> 4) & 0xFu) - 8) * v_delta;
                w6 += float(int(b3 & 0xFu) - 8) * v_delta;
                w7 += float(int((b3 >> 4) & 0xFu) - 8) * v_delta;
            } else if (vernier_bits == 8u) {
                device const char* v8 = vor_i8 + size_t(go_w) * size_t(I) + i0 + k_base_w;
                w0 += float(v8[0]) * v_delta;
                w1 += float(v8[1]) * v_delta;
                w2 += float(v8[2]) * v_delta;
                w3 += float(v8[3]) * v_delta;
                w4 += float(v8[4]) * v_delta;
                w5 += float(v8[5]) * v_delta;
                w6 += float(v8[6]) * v_delta;
                w7 += float(v8[7]) * v_delta;
            }
            W_tile[ol_w][k_base_w] = w0;
            W_tile[ol_w][k_base_w + 1u] = w1;
            W_tile[ol_w][k_base_w + 2u] = w2;
            W_tile[ol_w][k_base_w + 3u] = w3;
            W_tile[ol_w][k_base_w + 4u] = w4;
            W_tile[ol_w][k_base_w + 5u] = w5;
            W_tile[ol_w][k_base_w + 6u] = w6;
            W_tile[ol_w][k_base_w + 7u] = w7;
        } else {
            for (uint d = 0u; d < 8u; ++d) {
                W_tile[ol_w][k_base_w + d] = 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint os = 0u; os < 32u; os += 8u) {
            simdgroup_float8x8 mb0, mb1;
            simdgroup_load(mb0, &W_tile[os][sg_i * 16u], 72);
            simdgroup_load(mb1, &W_tile[os][sg_i * 16u + 8u], 72);
            for (uint rb = 0u; rb < 4u; ++rb) {
                simdgroup_float8x8 ma;
                simdgroup_load(ma, &gy_tile[sg_n * 32u + rb * 8u][os], 40);
                simdgroup_multiply_accumulate(mc0[rb], ma, mb0, mc0[rb]);
                simdgroup_multiply_accumulate(mc1[rb], ma, mb1, mc1[rb]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    float tau_val = (tau_is_ptr != 0u) ? tau_ptr[0] : tau_const;
    float sc = tau_val * rsqrt(float(I));
    for (uint half_n = 0u; half_n < 2u; ++half_n) {
        if (sg_n == half_n) {
            for (uint rb = 0u; rb < 4u; ++rb) {
                simdgroup_store(mc0[rb], &W_tile[rb * 8u][sg_i * 16u], 72);
                simdgroup_store(mc1[rb], &W_tile[rb * 8u][sg_i * 16u + 8u], 72);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (i < I) {
            uint base_n = n0 + half_n * 32u;
            for (uint rn = 0u; rn < 8u; ++rn) {
                uint gn = base_n + ty + 4u * rn;
                if (gn < N) {
                    grad_xr_out[size_t(gn) * size_t(I) + i] = W_tile[ty + 4u * rn][tx] * sc;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void fwht64_inv_plus_lowrank_bwd_kernel(
    device const float* grad_xr_s [[buffer(0)]],
    device const float* g_xa [[buffer(1)]],
    device const uchar* a_tern [[buffer(2)]],
    device const float* g_fast [[buffer(3)]],
    device const half* ap_f16 [[buffer(4)]],
    device const float* tau_ptr [[buffer(5)]],
    device const int* e_out_ptr [[buffer(6)]],
    device float* grad_x_out [[buffer(7)]],
    constant uint& N [[buffer(8)]],
    constant uint& I [[buffer(9)]],
    constant uint& R [[buffer(10)]],
    constant uint& R_p [[buffer(11)]],
    constant float& tau_const [[buffer(12)]],
    constant uint& flags [[buffer(13)]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_id [[threadgroup_position_in_grid]]
) {
    uint n_blk = I >> 6;
    uint total_blk = N * n_blk;
    if (tg_id >= total_blk) return;

    const bool tau_is_ptr = (flags & 1u) != 0u;
    const bool has_e_out = (flags & 2u) != 0u;
    const bool e_out_per_row = (flags & 4u) != 0u;

    uint n = tg_id / n_blk;
    uint blk = (tg_id - n * n_blk) << 6;
    uint c0 = blk + 2u * tid;
    uint c1 = c0 + 1u;
    size_t row_off = size_t(n) * size_t(I);

    float a = grad_xr_s[row_off + c0] + grad_xr_s[row_off + c1];
    float b = grad_xr_s[row_off + c0] - grad_xr_s[row_off + c1];

    for (uint s = 0u; s < 5u; ++s) {
        uint mask = 1u << s;
        float ap = simd_shuffle_xor(a, ushort(mask));
        float bp = simd_shuffle_xor(b, ushort(mask));
        if ((tid & mask) == 0u) {
            a = a + ap;
            b = b + bp;
        } else {
            a = ap - a;
            b = bp - b;
        }
    }

    a = a * 0.125f * scar_rademacher_sign(c0);
    b = b * 0.125f * scar_rademacher_sign(c1);

    if (R > 0u) {
        uint i_bytes = I >> 2;
        uint byte_idx = c0 >> 2; // c0 is even; c1 = c0 + 1 is in the SAME byte!
        uint sh0 = (c0 & 3u) << 1;
        uint sh1 = sh0 + 2u;
        device const float* gx_row = g_xa + size_t(n) * size_t(R);
        float s0 = 0.0f, s1 = 0.0f;
        for (uint r = 0u; r < R; ++r) {
            uchar pk = a_tern[size_t(r) * size_t(i_bytes) + byte_idx];
            float w0 = float(int((pk >> sh0) & 3u) - 1);
            float w1 = float(int((pk >> sh1) & 3u) - 1);
            float gxv = gx_row[r];
            s0 += gxv * w0;
            s1 += gxv * w1;
        }
        a += s0;
        b += s1;
    }

    if (R_p > 0u) {
        float tau_val = tau_is_ptr ? tau_ptr[0] : tau_const;
        device const float* gf_row = g_fast + size_t(n) * size_t(R_p);
        float s0 = 0.0f, s1 = 0.0f;
        for (uint kp = 0u; kp < R_p; ++kp) {
            float gfv = gf_row[kp];
            float ap0 = float(ap_f16[size_t(kp) * size_t(I) + c0]);
            float ap1 = float(ap_f16[size_t(kp) * size_t(I) + c1]);
            if (!isfinite(ap0)) ap0 = 0.0f;
            if (!isfinite(ap1)) ap1 = 0.0f;
            s0 += gfv * ap0;
            s1 += gfv * ap1;
        }
        a += s0 * tau_val;
        b += s1 * tau_val;
    }

    if (has_e_out) {
        int eo = e_out_ptr[e_out_per_row ? n : 0u];
        a = scar_scale_f32_by_exp(a, eo, true);
        b = scar_scale_f32_by_exp(b, eo, true);
    }

    grad_x_out[row_off + c0] = a;
    grad_x_out[row_off + c1] = b;
}
"""


# ---------------------------------------------------------------------------
# Family 3b: Fused Rank-2r Cayley Woodbury Step & Midpoint Adjoint (`r <= 8`)
# ---------------------------------------------------------------------------

def _build_cayley_2r_source() -> str:
    return _MSL_COMMON_2E_HEADER + r"""
kernel void cayley_fwd_halfstep_kernel(
    device const float* x_in [[buffer(0)]],
    device const float* u_in [[buffer(1)]],
    device const float* v_in [[buffer(2)]],
    device const float* dt_ptr [[buffer(3)]],
    device float* x_out [[buffer(4)]],
    constant uint& N [[buffer(5)]],
    constant uint& D [[buffer(6)]],
    constant uint& r [[buffer(7)]],
    constant float& dt_const [[buffer(8)]],
    constant uint& dt_is_ptr [[buffer(9)]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_id [[threadgroup_position_in_grid]]
) {
    if (tg_id >= N) return;
    const uint sg = tid >> 5;
    const uint lane = tid & 31u;
    const uint m = 2u * r;
    const float dt_n = (dt_is_ptr == 0u) ? dt_const : ((dt_is_ptr == 1u) ? dt_ptr[0] : dt_ptr[tg_id]);
    const float alpha = 0.5f * dt_n;

    const size_t row_d = size_t(tg_id) * size_t(D);
    const size_t row_dr = size_t(tg_id) * size_t(D) * size_t(r);
    const uint row_i = tid >> 4;
    const uint col_j = tid & 15u;

    uint lmax_x = 0u;
    for (uint d = tid; d < D; d += 256u) {
        uint abx = as_type<uint>(x_in[row_d + d]) & 0x7FFFFFFFu;
        if (abx < 0x7F800000u && abx > lmax_x) lmax_x = abx;
    }
    uint lmax_uv = 0u;
    const uint dr_elems = D * r;
    for (uint k = tid; k < dr_elems; k += 256u) {
        uint abu = as_type<uint>(u_in[row_dr + k]) & 0x7FFFFFFFu;
        uint abv = as_type<uint>(v_in[row_dr + k]) & 0x7FFFFFFFu;
        if (abu < 0x7F800000u && abu > lmax_uv) lmax_uv = abu;
        if (abv < 0x7F800000u && abv > lmax_uv) lmax_uv = abv;
    }
    uint sg_max_x = simd_max(lmax_x);
    uint sg_max_uv = simd_max(lmax_uv);
    threadgroup uint sg_x_buf[8];
    threadgroup uint sg_uv_buf[8];
    if (lane == 0u) {
        sg_x_buf[sg] = sg_max_x;
        sg_uv_buf[sg] = sg_max_uv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint max_ab_x = max(
        max(max(sg_x_buf[0], sg_x_buf[1]), max(sg_x_buf[2], sg_x_buf[3])),
        max(max(sg_x_buf[4], sg_x_buf[5]), max(sg_x_buf[6], sg_x_buf[7]))
    );
    int e_x = scar_extract_max_exp_from_abs_bits(max_ab_x);
    bool is_zx = (max_ab_x == 0u);
    bool need_x = (!is_zx) && (e_x > 40 || e_x < -40);
    int eff_ex = need_x ? e_x : 0;

    uint max_ab_uv = max(
        max(max(sg_uv_buf[0], sg_uv_buf[1]), max(sg_uv_buf[2], sg_uv_buf[3])),
        max(max(sg_uv_buf[4], sg_uv_buf[5]), max(sg_uv_buf[6], sg_uv_buf[7]))
    );
    int e_uv = scar_extract_max_exp_from_abs_bits(max_ab_uv);
    bool is_zuv = (max_ab_uv == 0u);
    bool need_uv = (!is_zuv) && (e_uv > 10 || e_uv < -10);
    int eff_euv = need_uv ? e_uv : 0;

    float diag_val = 1.0f;
    float alpha_eff = alpha;
    float two_alpha_uv = 2.0f * alpha;
    if (is_zuv) {
        alpha_eff = 0.0f;
        two_alpha_uv = 0.0f;
    } else if (need_uv) {
        uint ab_a = as_type<uint>(fabs(alpha)) & 0x7FFFFFFFu;
        if (ab_a == 0u || ab_a >= 0x7F800000u) {
            alpha_eff = 0.0f;
            two_alpha_uv = 0.0f;
        } else {
            int e_a = scar_extract_max_exp_from_abs_bits(ab_a);
            float alpha_s = scar_scale_f32_by_exp(alpha, -e_a, false);
            int e_k = e_a + 2 * eff_euv;
            if (e_k <= 0) {
                diag_val = 1.0f;
                alpha_eff = scar_scale_f32_by_exp(alpha_s, e_k, true);
            } else {
                diag_val = (e_k >= 127) ? 0.0f : scar_scale_f32_by_exp(1.0f, -e_k, true);
                alpha_eff = alpha_s;
            }
            two_alpha_uv = 2.0f * alpha_eff;
        }
    }

    threadgroup float gram[16][17];
    threadgroup float uvt_x[16];
    threadgroup float uv_c[32][17];
    threadgroup float x_c[32];
    threadgroup float aug[16][18];
    threadgroup float wp_s[16];
    threadgroup uint col_perm[16];

    float g_acc = 0.0f;
    float uvt_x_acc = 0.0f;

    for (uint d0 = 0u; d0 < D; d0 += 32u) {
        uint cnt = min(32u, D - d0);
        uint nr_elems = cnt * r;
        for (uint k = tid; k < nr_elems; k += 256u) {
            uint dl = k / r;
            uint rl = k - dl * r;
            size_t idx_dr = row_dr + size_t(d0) * size_t(r) + k;
            float uf = u_in[idx_dr];
            float vf = v_in[idx_dr];
            uv_c[dl][rl] = is_zuv ? 0.0f : (need_uv ? scar_scale_f32_by_exp(uf, -eff_euv, true) : uf);
            uv_c[dl][r + rl] = is_zuv ? 0.0f : (need_uv ? scar_scale_f32_by_exp(vf, -eff_euv, true) : vf);
        }
        if (tid < cnt) {
            float xv = x_in[row_d + d0 + tid];
            uint abx = as_type<uint>(xv) & 0x7FFFFFFFu;
            float xfin = (abx < 0x7F800000u) ? xv : 0.0f;
            x_c[tid] = is_zx ? 0.0f : (need_x ? scar_scale_f32_by_exp(xfin, -eff_ex, true) : xfin);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (row_i < m && col_j < m && row_i <= col_j) {
            for (uint dl = 0u; dl < cnt; ++dl) {
                g_acc += uv_c[dl][row_i] * uv_c[dl][col_j];
            }
        }
        if (tid < m) {
            for (uint dl = 0u; dl < cnt; ++dl) {
                uvt_x_acc += uv_c[dl][tid] * x_c[dl];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (row_i < m && col_j < m && row_i <= col_j) {
        gram[row_i][col_j] = g_acc;
        gram[col_j][row_i] = g_acc;
    }
    if (tid < m) {
        uvt_x[tid] = uvt_x_acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        uint lmax_m = 0u;
        uint lmax_b = 0u;
        if (lane < m) {
            for (uint row = 0u; row < m; ++row) {
                uint sr = (row < r) ? (row + r) : (row - r);
                float qtp = (lane < r) ? gram[sr][lane] : -gram[sr][lane];
                float mv = ((row == lane) ? diag_val : 0.0f) + alpha_eff * qtp;
                uint ab = as_type<uint>(mv) & 0x7FFFFFFFu;
                if (ab < 0x7F800000u && ab > lmax_m) lmax_m = ab;
            }
            uint sr_b = (lane < r) ? (lane + r) : (lane - r);
            float rv = uvt_x[sr_b];
            uint abr = as_type<uint>(rv) & 0x7FFFFFFFu;
            if (abr < 0x7F800000u) lmax_b = abr;
        }
        uint max_ab_m = simd_max(lmax_m);
        uint max_ab_b = simd_max(lmax_b);
        int e_m = scar_extract_max_exp_from_abs_bits(max_ab_m);
        int e_b = scar_extract_max_exp_from_abs_bits(max_ab_b);

        for (uint row = 0u; row < m; ++row) {
            uint sr = (row < r) ? (row + r) : (row - r);
            if (lane < m) {
                float qtp = (lane < r) ? gram[sr][lane] : -gram[sr][lane];
                float mv = ((row == lane) ? diag_val : 0.0f) + alpha_eff * qtp;
                uint ab = as_type<uint>(mv) & 0x7FFFFFFFu;
                float mf = (ab < 0x7F800000u) ? mv : 0.0f;
                aug[row][lane] = (max_ab_m == 0u) ? 0.0f : scar_scale_f32_by_exp(mf, -e_m, true);
            } else if (lane == m) {
                float rv = uvt_x[sr];
                uint abr = as_type<uint>(rv) & 0x7FFFFFFFu;
                float rf = (abr < 0x7F800000u) ? rv : 0.0f;
                aug[row][m] = (max_ab_b == 0u) ? 0.0f : scar_scale_f32_by_exp(rf, -e_b, true);
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        const float piv_tol = (diag_val == 0.0f) ? 1e-5f : 1e-30f;
        const uint n_cols = m + 1u;
        if (lane < m) col_perm[lane] = lane;
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint k = 0u; k < m; ++k) {
            float best_val = -1.0f;
            uint best_row = m;
            if (lane >= k && lane < m) {
                for (uint row = k; row < m; ++row) {
                    float av = fabs(aug[row][lane]);
                    if (av > best_val) { best_val = av; best_row = row; }
                }
            }
            float piv_max = simd_max(best_val);
            uint cand_c = (best_val == piv_max && lane >= k && lane < m) ? lane : m;
            uint piv_c = simd_min(cand_c);
            if (piv_c >= m) piv_c = k;
            uint piv_r = simd_shuffle(best_row, ushort(piv_c));
            if (piv_r >= m) piv_r = k;
            if (piv_r != k && lane < n_cols) {
                float tmp = aug[k][lane];
                aug[k][lane] = aug[piv_r][lane];
                aug[piv_r][lane] = tmp;
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            if (piv_c != k) {
                if (lane < m) {
                    float tmpc = aug[lane][k];
                    aug[lane][k] = aug[lane][piv_c];
                    aug[lane][piv_c] = tmpc;
                }
                if (lane == 0u) {
                    uint tp = col_perm[k];
                    col_perm[k] = col_perm[piv_c];
                    col_perm[piv_c] = tp;
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            float piv = aug[k][k];
            if (fabs(piv) <= piv_tol) {
                if (lane >= m && lane < n_cols) aug[k][lane] = 0.0f;
                simdgroup_barrier(mem_flags::mem_threadgroup);
                continue;
            }
            float inv_piv = 1.0f / piv;
            if (lane < n_cols) {
                aug[k][lane] *= inv_piv;
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            float piv_row_lane = (lane < n_cols) ? aug[k][lane] : 0.0f;
            for (uint row = 0u; row < m; ++row) {
                if (row == k) continue;
                float factor = aug[row][k];
                if (lane < n_cols) {
                    aug[row][lane] -= factor * piv_row_lane;
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (lane < m) {
            uint orig = col_perm[lane];
            float ws = aug[lane][m];
            float w = (max_ab_b == 0u) ? 0.0f : scar_scale_f32_by_exp(ws, e_b - e_m, true);
            wp_s[orig] = (orig < r) ? w : -w;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint d0 = 0u; d0 < D; d0 += 32u) {
        uint cnt = min(32u, D - d0);
        uint nr_elems = cnt * r;
        for (uint k = tid; k < nr_elems; k += 256u) {
            uint dl = k / r;
            uint rl = k - dl * r;
            size_t idx_dr = row_dr + size_t(d0) * size_t(r) + k;
            float uf = u_in[idx_dr];
            float vf = v_in[idx_dr];
            uv_c[dl][rl] = is_zuv ? 0.0f : (need_uv ? scar_scale_f32_by_exp(uf, -eff_euv, true) : uf);
            uv_c[dl][r + rl] = is_zuv ? 0.0f : (need_uv ? scar_scale_f32_by_exp(vf, -eff_euv, true) : vf);
        }
        if (tid < cnt) {
            float xv = x_in[row_d + d0 + tid];
            uint abx = as_type<uint>(xv) & 0x7FFFFFFFu;
            float xfin = (abx < 0x7F800000u) ? xv : 0.0f;
            x_c[tid] = is_zx ? 0.0f : (need_x ? scar_scale_f32_by_exp(xfin, -eff_ex, true) : xfin);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid < cnt) {
            float pw = 0.0f;
            for (uint j = 0u; j < m; ++j) {
                pw += uv_c[tid][j] * wp_s[j];
            }
            float ys = x_c[tid] - two_alpha_uv * pw;
            x_out[row_d + d0 + tid] = is_zx ? 0.0f : (need_x ? scar_scale_f32_by_exp(ys, eff_ex, true) : ys);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void cayley_bwd_halfstep_kernel(
    device const float* y_in [[buffer(0)]],
    device const float* u_in [[buffer(1)]],
    device const float* v_in [[buffer(2)]],
    device const float* gy_in [[buffer(3)]],
    device const float* dt_ptr [[buffer(4)]],
    device float* xp_out [[buffer(5)]],
    device float* gx_out [[buffer(6)]],
    device float* gu_out [[buffer(7)]],
    device float* gv_out [[buffer(8)]],
    constant uint& N [[buffer(9)]],
    constant uint& D [[buffer(10)]],
    constant uint& r [[buffer(11)]],
    constant float& dt_const [[buffer(12)]],
    constant uint& dt_is_ptr [[buffer(13)]],
    constant float& fmax_gx [[buffer(14)]],
    constant float& fmax_uv [[buffer(15)]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_id [[threadgroup_position_in_grid]]
) {
    if (tg_id >= N) return;
    const uint sg = tid >> 5;
    const uint lane = tid & 31u;
    const uint m = 2u * r;
    const float dt_n = (dt_is_ptr == 0u) ? dt_const : ((dt_is_ptr == 1u) ? dt_ptr[0] : dt_ptr[tg_id]);
    const float alpha = 0.5f * dt_n;

    const size_t row_d = size_t(tg_id) * size_t(D);
    const size_t row_dr = size_t(tg_id) * size_t(D) * size_t(r);
    const uint row_i = tid >> 4;
    const uint col_j = tid & 15u;

    // Pre-scan y and gy rows for exact 2^E scaling
    uint lmax_y = 0u;
    uint lmax_g = 0u;
    for (uint d = tid; d < D; d += 256u) {
        float yv = y_in[row_d + d];
        uint aby = as_type<uint>(yv) & 0x7FFFFFFFu;
        if (aby < 0x7F800000u && aby > lmax_y) lmax_y = aby;
        float gv = gy_in[row_d + d];
        uint ab = as_type<uint>(gv) & 0x7FFFFFFFu;
        if (ab < 0x7F800000u && ab > lmax_g) lmax_g = ab;
    }
    uint lmax_uv = 0u;
    const uint dr_elems = D * r;
    for (uint k = tid; k < dr_elems; k += 256u) {
        uint abu = as_type<uint>(u_in[row_dr + k]) & 0x7FFFFFFFu;
        uint abv = as_type<uint>(v_in[row_dr + k]) & 0x7FFFFFFFu;
        if (abu < 0x7F800000u && abu > lmax_uv) lmax_uv = abu;
        if (abv < 0x7F800000u && abv > lmax_uv) lmax_uv = abv;
    }
    uint sg_max_y = simd_max(lmax_y);
    uint sg_max = simd_max(lmax_g);
    uint sg_max_uv = simd_max(lmax_uv);
    threadgroup uint sg_y_buf[8];
    threadgroup uint sg_max_buf[8];
    threadgroup uint sg_uv_buf[8];
    if (lane == 0u) {
        sg_y_buf[sg] = sg_max_y;
        sg_max_buf[sg] = sg_max;
        sg_uv_buf[sg] = sg_max_uv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint max_ab_y = max(
        max(max(sg_y_buf[0], sg_y_buf[1]), max(sg_y_buf[2], sg_y_buf[3])),
        max(max(sg_y_buf[4], sg_y_buf[5]), max(sg_y_buf[6], sg_y_buf[7]))
    );
    uint max_ab_g = max(
        max(max(sg_max_buf[0], sg_max_buf[1]), max(sg_max_buf[2], sg_max_buf[3])),
        max(max(sg_max_buf[4], sg_max_buf[5]), max(sg_max_buf[6], sg_max_buf[7]))
    );
    uint max_ab_uv = max(
        max(max(sg_uv_buf[0], sg_uv_buf[1]), max(sg_uv_buf[2], sg_uv_buf[3])),
        max(max(sg_uv_buf[4], sg_uv_buf[5]), max(sg_uv_buf[6], sg_uv_buf[7]))
    );
    int e_y = scar_extract_max_exp_from_abs_bits(max_ab_y);
    bool is_zy = (max_ab_y == 0u);
    bool need_y = (!is_zy) && (e_y > 40 || e_y < -40);
    int eff_ey = need_y ? e_y : 0;

    int e_g = scar_extract_max_exp_from_abs_bits(max_ab_g);
    bool is_zg = (max_ab_g == 0u);
    bool need_g = (!is_zg) && (e_g > 40 || e_g < -40);
    int eff_eg = need_g ? e_g : 0;

    int e_uv = scar_extract_max_exp_from_abs_bits(max_ab_uv);
    bool is_zuv = (max_ab_uv == 0u);
    bool need_uv = (!is_zuv) && (e_uv > 10 || e_uv < -10);
    int eff_euv = need_uv ? e_uv : 0;

    float diag_val = 1.0f;
    float alpha_eff = alpha;
    float two_alpha_uv = 2.0f * alpha;
    float l0_scale = -alpha;
    float l1_scale = 0.5f;
    if (is_zuv) {
        alpha_eff = 0.0f;
        two_alpha_uv = 0.0f;
        l0_scale = 0.0f;
        l1_scale = 0.0f;
    } else if (need_uv) {
        uint ab_a = as_type<uint>(fabs(alpha)) & 0x7FFFFFFFu;
        if (ab_a == 0u || ab_a >= 0x7F800000u) {
            alpha_eff = 0.0f;
            two_alpha_uv = 0.0f;
            l0_scale = 0.0f;
        } else {
            int e_a = scar_extract_max_exp_from_abs_bits(ab_a);
            float alpha_s = scar_scale_f32_by_exp(alpha, -e_a, false);
            int e_k = e_a + 2 * eff_euv;
            if (e_k <= 0) {
                diag_val = 1.0f;
                alpha_eff = scar_scale_f32_by_exp(alpha_s, e_k, true);
                l0_scale = -scar_scale_f32_by_exp(alpha_s, e_a + eff_euv, true);
            } else {
                diag_val = (e_k >= 127) ? 0.0f : scar_scale_f32_by_exp(1.0f, -e_k, true);
                alpha_eff = alpha_s;
                l0_scale = -scar_scale_f32_by_exp(alpha_s, -eff_euv, true);
            }
            two_alpha_uv = 2.0f * alpha_eff;
        }
        l1_scale = scar_scale_f32_by_exp(0.5f, -eff_euv, true);
    }

    threadgroup float gram[16][17];
    threadgroup float uvt_y[16];
    threadgroup float uvt_gy[16];
    threadgroup float uv_c[32][17];
    threadgroup float y_c[32];
    threadgroup float gy_c[32];
    threadgroup float aug[16][18];
    threadgroup float wp_s[16];
    threadgroup uint col_perm[16];
    threadgroup float zq_s[16];
    threadgroup float lhs0_c[32];
    threadgroup float lhs1_c[32];

    float g_acc = 0.0f;
    float uvt_y_acc = 0.0f;
    float uvt_gy_acc = 0.0f;

    for (uint d0 = 0u; d0 < D; d0 += 32u) {
        uint cnt = min(32u, D - d0);
        uint nr_elems = cnt * r;
        for (uint k = tid; k < nr_elems; k += 256u) {
            uint dl = k / r;
            uint rl = k - dl * r;
            size_t idx_dr = row_dr + size_t(d0) * size_t(r) + k;
            float uf = u_in[idx_dr];
            float vf = v_in[idx_dr];
            uv_c[dl][rl] = is_zuv ? 0.0f : (need_uv ? scar_scale_f32_by_exp(uf, -eff_euv, true) : uf);
            uv_c[dl][r + rl] = is_zuv ? 0.0f : (need_uv ? scar_scale_f32_by_exp(vf, -eff_euv, true) : vf);
        }
        if (tid < cnt) {
            float yv = y_in[row_d + d0 + tid];
            uint aby = as_type<uint>(yv) & 0x7FFFFFFFu;
            float yfin = (aby < 0x7F800000u) ? yv : 0.0f;
            y_c[tid] = is_zy ? 0.0f : (need_y ? scar_scale_f32_by_exp(yfin, -eff_ey, true) : yfin);
            float gv = gy_in[row_d + d0 + tid];
            uint ab = as_type<uint>(gv) & 0x7FFFFFFFu;
            float gfin = (ab < 0x7F800000u) ? gv : 0.0f;
            gy_c[tid] = is_zg ? 0.0f : (need_g ? scar_scale_f32_by_exp(gfin, -eff_eg, true) : gfin);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (row_i < m && col_j < m && row_i <= col_j) {
            for (uint dl = 0u; dl < cnt; ++dl) {
                g_acc += uv_c[dl][row_i] * uv_c[dl][col_j];
            }
        }
        if (tid < m) {
            for (uint dl = 0u; dl < cnt; ++dl) {
                float uvt = uv_c[dl][tid];
                uvt_y_acc += uvt * y_c[dl];
                uvt_gy_acc += uvt * gy_c[dl];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (row_i < m && col_j < m && row_i <= col_j) {
        gram[row_i][col_j] = g_acc;
        gram[col_j][row_i] = g_acc;
    }
    if (tid < m) {
        uvt_y[tid] = uvt_y_acc;
        uvt_gy[tid] = uvt_gy_acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        uint lmax_m = 0u;
        uint lmax_b0 = 0u;
        uint lmax_b1 = 0u;
        if (lane < m) {
            for (uint row = 0u; row < m; ++row) {
                uint sr = (row < r) ? (row + r) : (row - r);
                float qtp = (lane < r) ? gram[sr][lane] : -gram[sr][lane];
                float mv = ((row == lane) ? diag_val : 0.0f) - alpha_eff * qtp;
                uint ab = as_type<uint>(mv) & 0x7FFFFFFFu;
                if (ab < 0x7F800000u && ab > lmax_m) lmax_m = ab;
            }
            uint sr_b = (lane < r) ? (lane + r) : (lane - r);
            float rv0 = uvt_y[sr_b];
            float rv1 = uvt_gy[sr_b];
            uint abr0 = as_type<uint>(rv0) & 0x7FFFFFFFu;
            uint abr1 = as_type<uint>(rv1) & 0x7FFFFFFFu;
            if (abr0 < 0x7F800000u) lmax_b0 = abr0;
            if (abr1 < 0x7F800000u) lmax_b1 = abr1;
        }
        uint max_ab_m = simd_max(lmax_m);
        uint max_ab_b0 = simd_max(lmax_b0);
        uint max_ab_b1 = simd_max(lmax_b1);
        int e_m = scar_extract_max_exp_from_abs_bits(max_ab_m);
        int e_b0 = scar_extract_max_exp_from_abs_bits(max_ab_b0);
        int e_b1 = scar_extract_max_exp_from_abs_bits(max_ab_b1);

        for (uint row = 0u; row < m; ++row) {
            uint sr = (row < r) ? (row + r) : (row - r);
            if (lane < m) {
                float qtp = (lane < r) ? gram[sr][lane] : -gram[sr][lane];
                float mv = ((row == lane) ? diag_val : 0.0f) - alpha_eff * qtp;
                uint ab = as_type<uint>(mv) & 0x7FFFFFFFu;
                float mf = (ab < 0x7F800000u) ? mv : 0.0f;
                aug[row][lane] = (max_ab_m == 0u) ? 0.0f : scar_scale_f32_by_exp(mf, -e_m, true);
            } else if (lane == m) {
                float rv0 = uvt_y[sr];
                uint abr0 = as_type<uint>(rv0) & 0x7FFFFFFFu;
                float rf0 = (abr0 < 0x7F800000u) ? rv0 : 0.0f;
                aug[row][m] = (max_ab_b0 == 0u) ? 0.0f : scar_scale_f32_by_exp(rf0, -e_b0, true);
            } else if (lane == m + 1u) {
                float rv1 = uvt_gy[sr];
                uint abr1 = as_type<uint>(rv1) & 0x7FFFFFFFu;
                float rf1 = (abr1 < 0x7F800000u) ? rv1 : 0.0f;
                aug[row][m + 1u] = (max_ab_b1 == 0u) ? 0.0f : scar_scale_f32_by_exp(rf1, -e_b1, true);
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        const float piv_tol = (diag_val == 0.0f) ? 1e-5f : 1e-30f;
        const uint n_cols = m + 2u;
        if (lane < m) col_perm[lane] = lane;
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint k = 0u; k < m; ++k) {
            float best_val = -1.0f;
            uint best_row = m;
            if (lane >= k && lane < m) {
                for (uint row = k; row < m; ++row) {
                    float av = fabs(aug[row][lane]);
                    if (av > best_val) { best_val = av; best_row = row; }
                }
            }
            float piv_max = simd_max(best_val);
            uint cand_c = (best_val == piv_max && lane >= k && lane < m) ? lane : m;
            uint piv_c = simd_min(cand_c);
            if (piv_c >= m) piv_c = k;
            uint piv_r = simd_shuffle(best_row, ushort(piv_c));
            if (piv_r >= m) piv_r = k;
            if (piv_r != k && lane < n_cols) {
                float tmp = aug[k][lane];
                aug[k][lane] = aug[piv_r][lane];
                aug[piv_r][lane] = tmp;
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            if (piv_c != k) {
                if (lane < m) {
                    float tmpc = aug[lane][k];
                    aug[lane][k] = aug[lane][piv_c];
                    aug[lane][piv_c] = tmpc;
                }
                if (lane == 0u) {
                    uint tp = col_perm[k];
                    col_perm[k] = col_perm[piv_c];
                    col_perm[piv_c] = tp;
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            float piv = aug[k][k];
            if (fabs(piv) <= piv_tol) {
                if (lane >= m && lane < n_cols) aug[k][lane] = 0.0f;
                simdgroup_barrier(mem_flags::mem_threadgroup);
                continue;
            }
            float inv_piv = 1.0f / piv;
            if (lane < n_cols) {
                aug[k][lane] *= inv_piv;
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            float piv_row_lane = (lane < n_cols) ? aug[k][lane] : 0.0f;
            for (uint row = 0u; row < m; ++row) {
                if (row == k) continue;
                float factor = aug[row][k];
                if (lane < n_cols) {
                    aug[row][lane] -= factor * piv_row_lane;
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (lane < m) {
            uint orig = col_perm[lane];
            float wf_s = aug[lane][m];
            float wf = (max_ab_b0 == 0u) ? 0.0f : scar_scale_f32_by_exp(wf_s, e_b0 - e_m, true);
            float sol1_s = aug[lane][m + 1u];
            float sol1 = (max_ab_b1 == 0u) ? 0.0f : scar_scale_f32_by_exp(sol1_s, e_b1 - e_m, true);
            float mz = (-two_alpha_uv) * sol1;
            wp_s[orig] = (orig < r) ? wf : -wf;
            zq_s[orig] = (orig < r) ? -mz : mz;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint d0 = 0u; d0 < D; d0 += 32u) {
        uint cnt = min(32u, D - d0);
        uint nr_elems = cnt * r;
        for (uint k = tid; k < nr_elems; k += 256u) {
            uint dl = k / r;
            uint rl = k - dl * r;
            size_t idx_dr = row_dr + size_t(d0) * size_t(r) + k;
            float uf = u_in[idx_dr];
            float vf = v_in[idx_dr];
            uv_c[dl][rl] = is_zuv ? 0.0f : (need_uv ? scar_scale_f32_by_exp(uf, -eff_euv, true) : uf);
            uv_c[dl][r + rl] = is_zuv ? 0.0f : (need_uv ? scar_scale_f32_by_exp(vf, -eff_euv, true) : vf);
        }
        if (tid < cnt) {
            float yv = y_in[row_d + d0 + tid];
            uint aby = as_type<uint>(yv) & 0x7FFFFFFFu;
            float yfin = (aby < 0x7F800000u) ? yv : 0.0f;
            y_c[tid] = is_zy ? 0.0f : (need_y ? scar_scale_f32_by_exp(yfin, -eff_ey, true) : yfin);
            float gv = gy_in[row_d + d0 + tid];
            uint ab = as_type<uint>(gv) & 0x7FFFFFFFu;
            float gfin = (ab < 0x7F800000u) ? gv : 0.0f;
            gy_c[tid] = is_zg ? 0.0f : (need_g ? scar_scale_f32_by_exp(gfin, -eff_eg, true) : gfin);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid < cnt) {
            float uvw = 0.0f;
            float uvz = 0.0f;
            for (uint j = 0u; j < m; ++j) {
                float uvj = uv_c[tid][j];
                uvw += uvj * wp_s[j];
                uvz += uvj * zq_s[j];
            }
            float xp = y_c[tid] + two_alpha_uv * uvw;
            float gxs = gy_c[tid] + uvz;
            xp_out[row_d + d0 + tid] = is_zy ? 0.0f : (need_y ? scar_scale_f32_by_exp(xp, eff_ey, true) : xp);
            float gx_u = is_zg ? 0.0f : (need_g ? scar_scale_f32_by_exp(gxs, eff_eg, true) : gxs);
            gx_out[row_d + d0 + tid] = clamp(gx_u, -fmax_gx, fmax_gx);
            lhs0_c[tid] = l0_scale * (gy_c[tid] + gxs);
            lhs1_c[tid] = l1_scale * (xp + y_c[tid]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint k = tid; k < nr_elems; k += 256u) {
            uint dl = k / r;
            uint rl = k - dl * r;
            float l0 = lhs0_c[dl];
            float l1 = lhs1_c[dl];
            float gu_s = l0 * wp_s[rl] + l1 * zq_s[rl];
            float gv_s = l0 * wp_s[r + rl] + l1 * zq_s[r + rl];
            bool zero_guv = is_zg || is_zy;
            int exp_guv = eff_eg + eff_ey;
            float gu_u = zero_guv ? 0.0f : ((exp_guv != 0) ? scar_scale_f32_by_exp(gu_s, exp_guv, true) : gu_s);
            float gv_u = zero_guv ? 0.0f : ((exp_guv != 0) ? scar_scale_f32_by_exp(gv_s, exp_guv, true) : gv_s);
            size_t idx_dr = row_dr + size_t(d0) * size_t(r) + k;
            gu_out[idx_dr] = clamp(gu_u, -fmax_uv, fmax_uv);
            gv_out[idx_dr] = clamp(gv_u, -fmax_uv, fmax_uv);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void cayley_fwd_halfstep_d128_kernel(
    device const float* x_in [[buffer(0)]],
    device const float* u_in [[buffer(1)]],
    device const float* v_in [[buffer(2)]],
    device const float* dt_ptr [[buffer(3)]],
    device float* x_out [[buffer(4)]],
    constant uint& N [[buffer(5)]],
    constant uint& D [[buffer(6)]],
    constant uint& r [[buffer(7)]],
    constant float& dt_const [[buffer(8)]],
    constant uint& dt_is_ptr [[buffer(9)]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_id [[threadgroup_position_in_grid]]
) {
    if (tg_id >= N) return;
    const uint sg = tid >> 5;
    const uint lane = tid & 31u;
    const uint m = 2u * r;
    const uint n_tri = (m * (m + 1u)) >> 1;
    const float dt_n = (dt_is_ptr == 0u) ? dt_const : ((dt_is_ptr == 1u) ? dt_ptr[0] : dt_ptr[tg_id]);
    const float alpha = 0.5f * dt_n;

    const size_t row_d = size_t(tg_id) * size_t(D);
    const size_t row_dr = size_t(tg_id) * size_t(D) * size_t(r);

    threadgroup float uv_c[128][17];
    threadgroup uint sg_x_buf[4];
    threadgroup uint sg_uv_buf[4];
    threadgroup float sg_red[4][16];
    threadgroup float gram[16][17];
    threadgroup float uvt_x[16];
    threadgroup float aug[16][18];
    threadgroup float wp_s[16];
    threadgroup uint col_perm[16];

    uint lmax_uv = 0u;
    const uint dr_elems = D * r;
    for (uint k = tid; k < dr_elems; k += 128u) {
        uint dl = k / r;
        uint rl = k - dl * r;
        size_t idx_dr = row_dr + size_t(k);
        float uf = u_in[idx_dr];
        float vf = v_in[idx_dr];
        uint abu = as_type<uint>(uf) & 0x7FFFFFFFu;
        uint abv = as_type<uint>(vf) & 0x7FFFFFFFu;
        if (abu < 0x7F800000u && abu > lmax_uv) lmax_uv = abu;
        if (abv < 0x7F800000u && abv > lmax_uv) lmax_uv = abv;
        uv_c[dl][rl] = uf;
        uv_c[dl][r + rl] = vf;
    }
    uint sg_max_uv = simd_max(lmax_uv);
    if (lane == 0u) sg_uv_buf[sg] = sg_max_uv;
    float x_raw = (tid < D) ? x_in[row_d + tid] : 0.0f;
    uint abx = as_type<uint>(x_raw) & 0x7FFFFFFFu;
    uint lmax_x = (tid < D && abx < 0x7F800000u) ? abx : 0u;
    float xfin = (abx < 0x7F800000u) ? x_raw : 0.0f;
    uint sg_max_x = simd_max(lmax_x);
    if (lane == 0u) sg_x_buf[sg] = sg_max_x;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint max_ab_x = max(max(sg_x_buf[0], sg_x_buf[1]), max(sg_x_buf[2], sg_x_buf[3]));
    int e_x = scar_extract_max_exp_from_abs_bits(max_ab_x);
    bool is_zx = (max_ab_x == 0u);
    bool need_x = (!is_zx) && (e_x > 40 || e_x < -40);
    int eff_ex = need_x ? e_x : 0;
    float x_d = is_zx ? 0.0f : (need_x ? scar_scale_f32_by_exp(xfin, -eff_ex, true) : xfin);

    uint max_ab_uv = max(max(sg_uv_buf[0], sg_uv_buf[1]), max(sg_uv_buf[2], sg_uv_buf[3]));
    int e_uv = scar_extract_max_exp_from_abs_bits(max_ab_uv);
    bool is_zuv = (max_ab_uv == 0u);
    bool need_uv = (!is_zuv) && (e_uv > 10 || e_uv < -10);
    int eff_euv = need_uv ? e_uv : 0;

    float diag_val = 1.0f;
    float alpha_eff = alpha;
    float two_alpha_uv = 2.0f * alpha;
    if (is_zuv) {
        alpha_eff = 0.0f;
        two_alpha_uv = 0.0f;
    } else if (need_uv) {
        uint ab_a = as_type<uint>(fabs(alpha)) & 0x7FFFFFFFu;
        if (ab_a == 0u || ab_a >= 0x7F800000u) {
            alpha_eff = 0.0f;
            two_alpha_uv = 0.0f;
        } else {
            int e_a = scar_extract_max_exp_from_abs_bits(ab_a);
            float alpha_s = scar_scale_f32_by_exp(alpha, -e_a, false);
            int e_k = e_a + 2 * eff_euv;
            if (e_k <= 0) {
                diag_val = 1.0f;
                alpha_eff = scar_scale_f32_by_exp(alpha_s, e_k, true);
            } else {
                diag_val = (e_k >= 127) ? 0.0f : scar_scale_f32_by_exp(1.0f, -e_k, true);
                alpha_eff = alpha_s;
            }
            two_alpha_uv = 2.0f * alpha_eff;
        }
    }

    if (is_zuv) {
        for (uint k = tid; k < dr_elems; k += 128u) {
            uint dl = k / r;
            uint rl = k - dl * r;
            uv_c[dl][rl] = 0.0f;
            uv_c[dl][r + rl] = 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    } else if (need_uv) {
        for (uint k = tid; k < dr_elems; k += 128u) {
            uint dl = k / r;
            uint rl = k - dl * r;
            uv_c[dl][rl] = scar_scale_f32_by_exp(uv_c[dl][rl], -eff_euv, true);
            uv_c[dl][r + rl] = scar_scale_f32_by_exp(uv_c[dl][r + rl], -eff_euv, true);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint p = tid; p < n_tri; p += 128u) {
        uint i = 0u;
        uint rem = p;
        for (uint row_len = m; rem >= row_len; --row_len) {
            rem -= row_len;
            ++i;
        }
        uint j = i + rem;
        float g_acc = 0.0f;
        for (uint dl = 0u; dl < D; ++dl) {
            g_acc += uv_c[dl][i] * uv_c[dl][j];
        }
        gram[i][j] = g_acc;
        gram[j][i] = g_acc;
    }
    for (uint i = 0u; i < m; ++i) {
        float uv_i = (tid < D) ? uv_c[tid][i] : 0.0f;
        float sx = simd_sum(uv_i * x_d);
        if (lane == 0u) sg_red[sg][i] = sx;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        if (lane < m) {
            uvt_x[lane] = sg_red[0][lane] + sg_red[1][lane] + sg_red[2][lane] + sg_red[3][lane];
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        uint lmax_m = 0u;
        uint lmax_b = 0u;
        if (lane < m) {
            for (uint row = 0u; row < m; ++row) {
                uint sr = (row < r) ? (row + r) : (row - r);
                float qtp = (lane < r) ? gram[sr][lane] : -gram[sr][lane];
                float mv = ((row == lane) ? diag_val : 0.0f) + alpha_eff * qtp;
                uint ab = as_type<uint>(mv) & 0x7FFFFFFFu;
                if (ab < 0x7F800000u && ab > lmax_m) lmax_m = ab;
            }
            uint sr_b = (lane < r) ? (lane + r) : (lane - r);
            float rv = uvt_x[sr_b];
            uint abr = as_type<uint>(rv) & 0x7FFFFFFFu;
            if (abr < 0x7F800000u) lmax_b = abr;
        }
        uint max_ab_m = simd_max(lmax_m);
        uint max_ab_b = simd_max(lmax_b);
        int e_m = scar_extract_max_exp_from_abs_bits(max_ab_m);
        int e_b = scar_extract_max_exp_from_abs_bits(max_ab_b);

        for (uint row = 0u; row < m; ++row) {
            uint sr = (row < r) ? (row + r) : (row - r);
            if (lane < m) {
                float qtp = (lane < r) ? gram[sr][lane] : -gram[sr][lane];
                float mv = ((row == lane) ? diag_val : 0.0f) + alpha_eff * qtp;
                uint ab = as_type<uint>(mv) & 0x7FFFFFFFu;
                float mf = (ab < 0x7F800000u) ? mv : 0.0f;
                aug[row][lane] = (max_ab_m == 0u) ? 0.0f : scar_scale_f32_by_exp(mf, -e_m, true);
            } else if (lane == m) {
                float rv = uvt_x[sr];
                uint abr = as_type<uint>(rv) & 0x7FFFFFFFu;
                float rf = (abr < 0x7F800000u) ? rv : 0.0f;
                aug[row][m] = (max_ab_b == 0u) ? 0.0f : scar_scale_f32_by_exp(rf, -e_b, true);
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        const float piv_tol = (diag_val == 0.0f) ? 1e-5f : 1e-30f;
        const uint n_cols = m + 1u;
        if (lane < m) col_perm[lane] = lane;
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint k = 0u; k < m; ++k) {
            float best_val = -1.0f;
            uint best_row = m;
            if (lane >= k && lane < m) {
                for (uint row = k; row < m; ++row) {
                    float av = fabs(aug[row][lane]);
                    if (av > best_val) { best_val = av; best_row = row; }
                }
            }
            float piv_max = simd_max(best_val);
            uint cand_c = (best_val == piv_max && lane >= k && lane < m) ? lane : m;
            uint piv_c = simd_min(cand_c);
            if (piv_c >= m) piv_c = k;
            uint piv_r = simd_shuffle(best_row, ushort(piv_c));
            if (piv_r >= m) piv_r = k;
            if (piv_r != k && lane < n_cols) {
                float tmp = aug[k][lane];
                aug[k][lane] = aug[piv_r][lane];
                aug[piv_r][lane] = tmp;
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            if (piv_c != k) {
                if (lane < m) {
                    float tmpc = aug[lane][k];
                    aug[lane][k] = aug[lane][piv_c];
                    aug[lane][piv_c] = tmpc;
                }
                if (lane == 0u) {
                    uint tp = col_perm[k];
                    col_perm[k] = col_perm[piv_c];
                    col_perm[piv_c] = tp;
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            float piv = aug[k][k];
            if (fabs(piv) <= piv_tol) {
                if (lane >= m && lane < n_cols) aug[k][lane] = 0.0f;
                simdgroup_barrier(mem_flags::mem_threadgroup);
                continue;
            }
            float inv_piv = 1.0f / piv;
            if (lane < n_cols) {
                aug[k][lane] *= inv_piv;
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            float piv_row_lane = (lane < n_cols) ? aug[k][lane] : 0.0f;
            for (uint row = 0u; row < m; ++row) {
                if (row == k) continue;
                float factor = aug[row][k];
                if (lane < n_cols) {
                    aug[row][lane] -= factor * piv_row_lane;
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (lane < m) {
            uint orig = col_perm[lane];
            float ws = aug[lane][m];
            float w = (max_ab_b == 0u) ? 0.0f : scar_scale_f32_by_exp(ws, e_b - e_m, true);
            wp_s[orig] = (orig < r) ? w : -w;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < D) {
        float pw = 0.0f;
        for (uint j = 0u; j < m; ++j) {
            pw += uv_c[tid][j] * wp_s[j];
        }
        float ys = x_d - two_alpha_uv * pw;
        x_out[row_d + tid] = is_zx ? 0.0f : (need_x ? scar_scale_f32_by_exp(ys, eff_ex, true) : ys);
    }
}

kernel void cayley_bwd_halfstep_d128_kernel(
    device const float* y_in [[buffer(0)]],
    device const float* u_in [[buffer(1)]],
    device const float* v_in [[buffer(2)]],
    device const float* gy_in [[buffer(3)]],
    device const float* dt_ptr [[buffer(4)]],
    device float* xp_out [[buffer(5)]],
    device float* gx_out [[buffer(6)]],
    device float* gu_out [[buffer(7)]],
    device float* gv_out [[buffer(8)]],
    constant uint& N [[buffer(9)]],
    constant uint& D [[buffer(10)]],
    constant uint& r [[buffer(11)]],
    constant float& dt_const [[buffer(12)]],
    constant uint& dt_is_ptr [[buffer(13)]],
    constant float& fmax_gx [[buffer(14)]],
    constant float& fmax_uv [[buffer(15)]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_id [[threadgroup_position_in_grid]]
) {
    if (tg_id >= N) return;
    const uint sg = tid >> 5;
    const uint lane = tid & 31u;
    const uint m = 2u * r;
    const uint n_tri = (m * (m + 1u)) >> 1;
    const float dt_n = (dt_is_ptr == 0u) ? dt_const : ((dt_is_ptr == 1u) ? dt_ptr[0] : dt_ptr[tg_id]);
    const float alpha = 0.5f * dt_n;

    const size_t row_d = size_t(tg_id) * size_t(D);
    const size_t row_dr = size_t(tg_id) * size_t(D) * size_t(r);

    threadgroup uint sg_y_buf[4];
    threadgroup uint sg_max_buf[4];
    threadgroup uint sg_uv_buf[4];
    threadgroup float uv_c[128][17];
    threadgroup float sg_red[4][32];
    threadgroup float gram[16][17];
    threadgroup float uvt_y[16];
    threadgroup float uvt_gy[16];
    threadgroup float aug[16][18];
    threadgroup float wp_s[16];
    threadgroup uint col_perm[16];
    threadgroup float zq_s[16];

    float y_raw = (tid < D) ? y_in[row_d + tid] : 0.0f;
    uint aby = as_type<uint>(y_raw) & 0x7FFFFFFFu;
    uint lmax_y = (tid < D && aby < 0x7F800000u) ? aby : 0u;
    float yfin = (aby < 0x7F800000u) ? y_raw : 0.0f;
    uint sg_max_y = simd_max(lmax_y);
    if (lane == 0u) sg_y_buf[sg] = sg_max_y;
    float gfin = 0.0f;
    uint lmax_g = 0u;
    if (tid < D) {
        float gv = gy_in[row_d + tid];
        uint ab = as_type<uint>(gv) & 0x7FFFFFFFu;
        if (ab < 0x7F800000u) {
            gfin = gv;
            lmax_g = ab;
        }
    }
    uint sg_max = simd_max(lmax_g);
    if (lane == 0u) sg_max_buf[sg] = sg_max;

    uint lmax_uv = 0u;
    const uint dr_elems = D * r;
    for (uint k = tid; k < dr_elems; k += 128u) {
        uint dl = k / r;
        uint rl = k - dl * r;
        size_t idx_dr = row_dr + size_t(k);
        float uf = u_in[idx_dr];
        float vf = v_in[idx_dr];
        uint abu = as_type<uint>(uf) & 0x7FFFFFFFu;
        uint abv = as_type<uint>(vf) & 0x7FFFFFFFu;
        if (abu < 0x7F800000u && abu > lmax_uv) lmax_uv = abu;
        if (abv < 0x7F800000u && abv > lmax_uv) lmax_uv = abv;
        uv_c[dl][rl] = uf;
        uv_c[dl][r + rl] = vf;
    }
    uint sg_max_uv = simd_max(lmax_uv);
    if (lane == 0u) sg_uv_buf[sg] = sg_max_uv;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint max_ab_y = max(max(sg_y_buf[0], sg_y_buf[1]), max(sg_y_buf[2], sg_y_buf[3]));
    int e_y = scar_extract_max_exp_from_abs_bits(max_ab_y);
    bool is_zy = (max_ab_y == 0u);
    bool need_y = (!is_zy) && (e_y > 40 || e_y < -40);
    int eff_ey = need_y ? e_y : 0;
    float y_d = is_zy ? 0.0f : (need_y ? scar_scale_f32_by_exp(yfin, -eff_ey, true) : yfin);

    uint max_ab_g = max(max(sg_max_buf[0], sg_max_buf[1]), max(sg_max_buf[2], sg_max_buf[3]));
    int e_g = scar_extract_max_exp_from_abs_bits(max_ab_g);
    bool is_zg = (max_ab_g == 0u);
    bool need_g = (!is_zg) && (e_g > 40 || e_g < -40);
    int eff_eg = need_g ? e_g : 0;
    float gy_d = is_zg ? 0.0f : (need_g ? scar_scale_f32_by_exp(gfin, -eff_eg, true) : gfin);

    uint max_ab_uv = max(max(sg_uv_buf[0], sg_uv_buf[1]), max(sg_uv_buf[2], sg_uv_buf[3]));
    int e_uv = scar_extract_max_exp_from_abs_bits(max_ab_uv);
    bool is_zuv = (max_ab_uv == 0u);
    bool need_uv = (!is_zuv) && (e_uv > 10 || e_uv < -10);
    int eff_euv = need_uv ? e_uv : 0;

    float diag_val = 1.0f;
    float alpha_eff = alpha;
    float two_alpha_uv = 2.0f * alpha;
    float l0_scale = -alpha;
    float l1_scale = 0.5f;
    if (is_zuv) {
        alpha_eff = 0.0f;
        two_alpha_uv = 0.0f;
        l0_scale = 0.0f;
        l1_scale = 0.0f;
    } else if (need_uv) {
        uint ab_a = as_type<uint>(fabs(alpha)) & 0x7FFFFFFFu;
        if (ab_a == 0u || ab_a >= 0x7F800000u) {
            alpha_eff = 0.0f;
            two_alpha_uv = 0.0f;
            l0_scale = 0.0f;
        } else {
            int e_a = scar_extract_max_exp_from_abs_bits(ab_a);
            float alpha_s = scar_scale_f32_by_exp(alpha, -e_a, false);
            int e_k = e_a + 2 * eff_euv;
            if (e_k <= 0) {
                diag_val = 1.0f;
                alpha_eff = scar_scale_f32_by_exp(alpha_s, e_k, true);
                l0_scale = -scar_scale_f32_by_exp(alpha_s, e_a + eff_euv, true);
            } else {
                diag_val = (e_k >= 127) ? 0.0f : scar_scale_f32_by_exp(1.0f, -e_k, true);
                alpha_eff = alpha_s;
                l0_scale = -scar_scale_f32_by_exp(alpha_s, -eff_euv, true);
            }
            two_alpha_uv = 2.0f * alpha_eff;
        }
        l1_scale = scar_scale_f32_by_exp(0.5f, -eff_euv, true);
    }

    if (is_zuv) {
        for (uint k = tid; k < dr_elems; k += 128u) {
            uint dl = k / r;
            uint rl = k - dl * r;
            uv_c[dl][rl] = 0.0f;
            uv_c[dl][r + rl] = 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    } else if (need_uv) {
        for (uint k = tid; k < dr_elems; k += 128u) {
            uint dl = k / r;
            uint rl = k - dl * r;
            uv_c[dl][rl] = scar_scale_f32_by_exp(uv_c[dl][rl], -eff_euv, true);
            uv_c[dl][r + rl] = scar_scale_f32_by_exp(uv_c[dl][r + rl], -eff_euv, true);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint p = tid; p < n_tri; p += 128u) {
        uint i = 0u;
        uint rem = p;
        for (uint row_len = m; rem >= row_len; --row_len) {
            rem -= row_len;
            ++i;
        }
        uint j = i + rem;
        float g_acc = 0.0f;
        for (uint dl = 0u; dl < D; ++dl) {
            g_acc += uv_c[dl][i] * uv_c[dl][j];
        }
        gram[i][j] = g_acc;
        gram[j][i] = g_acc;
    }
    for (uint i = 0u; i < m; ++i) {
        float uv_i = (tid < D) ? uv_c[tid][i] : 0.0f;
        float sy = simd_sum(uv_i * y_d);
        float sgy = simd_sum(uv_i * gy_d);
        if (lane == 0u) {
            sg_red[sg][i] = sy;
            sg_red[sg][m + i] = sgy;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        if (lane < m) {
            uint gyp = m + lane;
            uvt_y[lane] = sg_red[0][lane] + sg_red[1][lane] + sg_red[2][lane] + sg_red[3][lane];
            uvt_gy[lane] = sg_red[0][gyp] + sg_red[1][gyp] + sg_red[2][gyp] + sg_red[3][gyp];
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        uint lmax_m = 0u;
        uint lmax_b0 = 0u;
        uint lmax_b1 = 0u;
        if (lane < m) {
            for (uint row = 0u; row < m; ++row) {
                uint sr = (row < r) ? (row + r) : (row - r);
                float qtp = (lane < r) ? gram[sr][lane] : -gram[sr][lane];
                float mv = ((row == lane) ? diag_val : 0.0f) - alpha_eff * qtp;
                uint ab = as_type<uint>(mv) & 0x7FFFFFFFu;
                if (ab < 0x7F800000u && ab > lmax_m) lmax_m = ab;
            }
            uint sr_b = (lane < r) ? (lane + r) : (lane - r);
            float rv0 = uvt_y[sr_b];
            float rv1 = uvt_gy[sr_b];
            uint abr0 = as_type<uint>(rv0) & 0x7FFFFFFFu;
            uint abr1 = as_type<uint>(rv1) & 0x7FFFFFFFu;
            if (abr0 < 0x7F800000u) lmax_b0 = abr0;
            if (abr1 < 0x7F800000u) lmax_b1 = abr1;
        }
        uint max_ab_m = simd_max(lmax_m);
        uint max_ab_b0 = simd_max(lmax_b0);
        uint max_ab_b1 = simd_max(lmax_b1);
        int e_m = scar_extract_max_exp_from_abs_bits(max_ab_m);
        int e_b0 = scar_extract_max_exp_from_abs_bits(max_ab_b0);
        int e_b1 = scar_extract_max_exp_from_abs_bits(max_ab_b1);

        for (uint row = 0u; row < m; ++row) {
            uint sr = (row < r) ? (row + r) : (row - r);
            if (lane < m) {
                float qtp = (lane < r) ? gram[sr][lane] : -gram[sr][lane];
                float mv = ((row == lane) ? diag_val : 0.0f) - alpha_eff * qtp;
                uint ab = as_type<uint>(mv) & 0x7FFFFFFFu;
                float mf = (ab < 0x7F800000u) ? mv : 0.0f;
                aug[row][lane] = (max_ab_m == 0u) ? 0.0f : scar_scale_f32_by_exp(mf, -e_m, true);
            } else if (lane == m) {
                float rv0 = uvt_y[sr];
                uint abr0 = as_type<uint>(rv0) & 0x7FFFFFFFu;
                float rf0 = (abr0 < 0x7F800000u) ? rv0 : 0.0f;
                aug[row][m] = (max_ab_b0 == 0u) ? 0.0f : scar_scale_f32_by_exp(rf0, -e_b0, true);
            } else if (lane == m + 1u) {
                float rv1 = uvt_gy[sr];
                uint abr1 = as_type<uint>(rv1) & 0x7FFFFFFFu;
                float rf1 = (abr1 < 0x7F800000u) ? rv1 : 0.0f;
                aug[row][m + 1u] = (max_ab_b1 == 0u) ? 0.0f : scar_scale_f32_by_exp(rf1, -e_b1, true);
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        const float piv_tol = (diag_val == 0.0f) ? 1e-5f : 1e-30f;
        const uint n_cols = m + 2u;
        if (lane < m) col_perm[lane] = lane;
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint k = 0u; k < m; ++k) {
            float best_val = -1.0f;
            uint best_row = m;
            if (lane >= k && lane < m) {
                for (uint row = k; row < m; ++row) {
                    float av = fabs(aug[row][lane]);
                    if (av > best_val) { best_val = av; best_row = row; }
                }
            }
            float piv_max = simd_max(best_val);
            uint cand_c = (best_val == piv_max && lane >= k && lane < m) ? lane : m;
            uint piv_c = simd_min(cand_c);
            if (piv_c >= m) piv_c = k;
            uint piv_r = simd_shuffle(best_row, ushort(piv_c));
            if (piv_r >= m) piv_r = k;
            if (piv_r != k && lane < n_cols) {
                float tmp = aug[k][lane];
                aug[k][lane] = aug[piv_r][lane];
                aug[piv_r][lane] = tmp;
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            if (piv_c != k) {
                if (lane < m) {
                    float tmpc = aug[lane][k];
                    aug[lane][k] = aug[lane][piv_c];
                    aug[lane][piv_c] = tmpc;
                }
                if (lane == 0u) {
                    uint tp = col_perm[k];
                    col_perm[k] = col_perm[piv_c];
                    col_perm[piv_c] = tp;
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            float piv = aug[k][k];
            if (fabs(piv) <= piv_tol) {
                if (lane >= m && lane < n_cols) aug[k][lane] = 0.0f;
                simdgroup_barrier(mem_flags::mem_threadgroup);
                continue;
            }
            float inv_piv = 1.0f / piv;
            if (lane < n_cols) {
                aug[k][lane] *= inv_piv;
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            float piv_row_lane = (lane < n_cols) ? aug[k][lane] : 0.0f;
            for (uint row = 0u; row < m; ++row) {
                if (row == k) continue;
                float factor = aug[row][k];
                if (lane < n_cols) {
                    aug[row][lane] -= factor * piv_row_lane;
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (lane < m) {
            uint orig = col_perm[lane];
            float wf_s = aug[lane][m];
            float wf = (max_ab_b0 == 0u) ? 0.0f : scar_scale_f32_by_exp(wf_s, e_b0 - e_m, true);
            float sol1_s = aug[lane][m + 1u];
            float sol1 = (max_ab_b1 == 0u) ? 0.0f : scar_scale_f32_by_exp(sol1_s, e_b1 - e_m, true);
            float mz = (-two_alpha_uv) * sol1;
            wp_s[orig] = (orig < r) ? wf : -wf;
            zq_s[orig] = (orig < r) ? -mz : mz;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < D) {
        float uvw = 0.0f;
        float uvz = 0.0f;
        for (uint j = 0u; j < m; ++j) {
            float uvj = uv_c[tid][j];
            uvw += uvj * wp_s[j];
            uvz += uvj * zq_s[j];
        }
        float xp = y_d + two_alpha_uv * uvw;
        float gxs = gy_d + uvz;
        xp_out[row_d + tid] = is_zy ? 0.0f : (need_y ? scar_scale_f32_by_exp(xp, eff_ey, true) : xp);
        float gx_u = is_zg ? 0.0f : (need_g ? scar_scale_f32_by_exp(gxs, eff_eg, true) : gxs);
        gx_out[row_d + tid] = clamp(gx_u, -fmax_gx, fmax_gx);
        float l0 = l0_scale * (gy_d + gxs);
        float l1 = l1_scale * (xp + y_d);
        size_t base_dr = row_dr + size_t(tid) * size_t(r);
        for (uint rl = 0u; rl < r; ++rl) {
            float gu_s = l0 * wp_s[rl] + l1 * zq_s[rl];
            float gv_s = l0 * wp_s[r + rl] + l1 * zq_s[r + rl];
            bool zero_guv = is_zg || is_zy;
            int exp_guv = eff_eg + eff_ey;
            float gu_u = zero_guv ? 0.0f : ((exp_guv != 0) ? scar_scale_f32_by_exp(gu_s, exp_guv, true) : gu_s);
            float gv_u = zero_guv ? 0.0f : ((exp_guv != 0) ? scar_scale_f32_by_exp(gv_s, exp_guv, true) : gv_s);
            gu_out[base_dr + rl] = clamp(gu_u, -fmax_uv, fmax_uv);
            gv_out[base_dr + rl] = clamp(gv_u, -fmax_uv, fmax_uv);
        }
    }
}
"""


# ---------------------------------------------------------------------------
# Family 4: P2 Helpers (Tsallis-1.5 Cap & F2 Causal Boundaries / Wave Pool)
# ---------------------------------------------------------------------------

def _build_p2_helpers_source() -> str:
    return _MSL_COMMON_2E_HEADER + r"""
kernel void tsallis15_cap_v256_kernel(
    device const float* scores [[buffer(0)]],
    device float* probs_out [[buffer(1)]],
    device float* lam_out [[buffer(2)]],
    constant uint& N [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_id [[threadgroup_position_in_grid]]
) {
    if (tg_id >= N) return;
    device const float* row = scores + size_t(tg_id) * 256u;
    device float* out = probs_out + size_t(tg_id) * 256u;

    float z[8];
    float lmax = -INFINITY;
    for (uint k = 0u; k < 8u; ++k) {
        float v = row[tid + k * 32u];
        z[k] = v;
        lmax = max(lmax, v);
    }
    float z_max = simd_max(lmax);
    for (uint k = 0u; k < 8u; ++k) z[k] -= z_max;

    float lo = -2.0f;
    float hi = 0.0f;
    float lam = -2.0f;
    for (uint it = 0u; it < 11u; ++it) {
        float l_sq = 0.0f;
        float l_d = 0.0f;
        for (uint k = 0u; k < 8u; ++k) {
            float d = max(z[k] - lam, 0.0f);
            l_sq += d * d;
            l_d += d;
        }
        float f_val = 0.25f * simd_sum(l_sq) - 1.0f;
        float df = -0.5f * simd_sum(l_d);
        if (f_val >= 0.0f) lo = lam;
        if (f_val <= 0.0f) hi = lam;
        float nw = lam - f_val / min(df, -1e-8f);
        lam = (nw >= lo && nw <= hi) ? nw : 0.5f * (lo + hi);
    }

    float l_p = 0.0f;
    float p[8];
    for (uint k = 0u; k < 8u; ++k) {
        float u = max(0.5f * (z[k] - lam), 0.0f);
        float pk = u * u;
        p[k] = pk;
        l_p += pk;
    }
    float psum = max(simd_sum(l_p), 1e-12f);
    float inv_p = 1.0f / psum;
    for (uint k = 0u; k < 8u; ++k) {
        out[tid + k * 32u] = p[k] * inv_p;
    }
    if (tid == 0u) lam_out[tg_id] = lam + z_max;
}

kernel void tsallis15_cap_gen_kernel(
    device const float* scores [[buffer(0)]],
    device float* probs_out [[buffer(1)]],
    device float* lam_out [[buffer(2)]],
    constant uint& N [[buffer(3)]],
    constant uint& V [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tg_sz [[threads_per_threadgroup]]
) {
    if (tg_id >= N) return;
    threadgroup float red_f[8];
    device const float* row = scores + size_t(tg_id) * size_t(V);
    device float* out = probs_out + size_t(tg_id) * size_t(V);

    float lmax = -INFINITY;
    for (uint c = tid; c < V; c += tg_sz) lmax = max(lmax, row[c]);
    float z_max = scar_tg_max_f(lmax, tid, tg_sz, red_f);

    float lo = -2.0f;
    float hi = 0.0f;
    float lam = -2.0f;
    for (uint it = 0u; it < 11u; ++it) {
        float l_sq = 0.0f;
        float l_d = 0.0f;
        for (uint c = tid; c < V; c += tg_sz) {
            float d = max((row[c] - z_max) - lam, 0.0f);
            l_sq += d * d;
            l_d += d;
        }
        float f_val = 0.25f * scar_tg_sum_f(l_sq, tid, tg_sz, red_f) - 1.0f;
        float df = -0.5f * scar_tg_sum_f(l_d, tid, tg_sz, red_f);
        if (f_val >= 0.0f) lo = lam;
        if (f_val <= 0.0f) hi = lam;
        float nw = lam - f_val / min(df, -1e-8f);
        lam = (nw >= lo && nw <= hi) ? nw : 0.5f * (lo + hi);
    }

    float l_p = 0.0f;
    for (uint c = tid; c < V; c += tg_sz) {
        float u = max(0.5f * ((row[c] - z_max) - lam), 0.0f);
        l_p += u * u;
    }
    float psum = max(scar_tg_sum_f(l_p, tid, tg_sz, red_f), 1e-12f);
    float inv_p = 1.0f / psum;
    for (uint c = tid; c < V; c += tg_sz) {
        float u = max(0.5f * ((row[c] - z_max) - lam), 0.0f);
        out[c] = (u * u) * inv_p;
    }
    if (tid == 0u) lam_out[tg_id] = lam + z_max;
}

kernel void f2_causal_boundaries_kernel(
    device const float* surprise [[buffer(0)]],
    device const int* byte_ids [[buffer(1)]],
    device const int* prior_age [[buffer(2)]],
    device uchar* is_break_out [[buffer(3)]],
    device int* final_age_out [[buffer(4)]],
    constant uint& B [[buffer(5)]],
    constant uint& T [[buffer(6)]],
    constant float& theta [[buffer(7)]],
    constant int& max_p [[buffer(8)]],
    constant int& h_len [[buffer(9)]],
    constant uint& flags [[buffer(10)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= B) return;
    const bool has_bytes = (flags & 1u) != 0u;
    const bool break_on_ctrl = (flags & 2u) != 0u;
    const bool has_prior_age = (flags & 4u) != 0u;

    device const float* s_row = surprise + size_t(gid) * size_t(T);
    device const int* id_row = byte_ids + size_t(gid) * size_t(T);
    device uchar* brk_row = is_break_out + size_t(gid) * size_t(T);

    if (max_p <= 1) {
        for (uint t = 0u; t < T; ++t) brk_row[t] = 1u;
        final_age_out[gid] = 1;
        return;
    }

    int age_in = has_prior_age ? prior_age[gid] : 1;
    uint t_start = has_prior_age ? uint(h_len) : 1u;
    if (has_prior_age) {
        for (uint j = 0u; j < t_start; ++j) {
            brk_row[j] = (int(j) <= (h_len - age_in)) ? 1u : 0u;
        }
    } else {
        brk_row[0] = 1u;
    }

    int eff_age0 = (age_in <= 0 || age_in >= max_p) ? 0 : age_in;
    int last_rb = -1;
    int last_phase = (age_in <= 0) ? 0 : (age_in - 1);
    for (uint t = t_start; t < T; ++t) {
        int pos = int(t - t_start);
        bool rb = (s_row[t] >= theta);
        if (break_on_ctrl && has_bytes && id_row[t] <= 4) rb = true;
        if (rb) last_rb = pos;
        int phase = (last_rb >= 0) ? (pos - last_rb) : (eff_age0 + pos);
        brk_row[t] = ((phase % max_p) == 0) ? 1u : 0u;
        last_phase = phase;
    }
    if (T > t_start) {
        final_age_out[gid] = (last_phase % max_p) + 1;
    } else {
        final_age_out[gid] = (age_in <= 0) ? 1 : age_in;
    }
}

kernel void f2_causal_coalesce_pair_kernel(
    device const float* hf [[buffer(0)]],
    device const float* hw [[buffer(1)]],
    device const uchar* is_break [[buffer(2)]],
    device float* hf_out [[buffer(3)]],
    device float* hw_out [[buffer(4)]],
    constant uint& B [[buffer(5)]],
    constant uint& T [[buffer(6)]],
    constant uint& Df [[buffer(7)]],
    constant uint& Dw [[buffer(8)]],
    constant uint& max_p [[buffer(9)]],
    constant float& decay [[buffer(10)]],
    constant float& mix [[buffer(11)]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tg_sz [[threads_per_threadgroup]]
) {
    uint total_bt = B * T;
    if (tg_id >= total_bt) return;
    threadgroup uint red_u[8];
    threadgroup float red_f[8];

    uint b = tg_id / T;
    uint t = tg_id - b * T;
    device const uchar* brk_b = is_break + size_t(b) * size_t(T);

    // Causal contiguous span length <= max_p stopping at is_break == 1
    uint win_len = 1u;
    uint max_back = min(max_p, t + 1u);
    for (uint k = 1u; k < max_back; ++k) {
        if (brk_b[t - k + 1u] != 0u) break;
        win_len += 1u;
    }

    // Pool + project + mix + project for hf and hw
    for (uint branch = 0u; branch < 2u; ++branch) {
        uint D = (branch == 0u) ? Df : Dw;
        device const float* h_src = (branch == 0u) ? hf : hw;
        device float* h_dst = (branch == 0u) ? hf_out : hw_out;
        size_t b_off = size_t(b) * size_t(T) * size_t(D);

        uint lmax_h0 = 0u;
        uint lmax_w = 0u;
        for (uint c = tid; c < D; c += tg_sz) {
            uint ab0 = as_type<uint>(h_src[b_off + size_t(t) * size_t(D) + c]) & 0x7FFFFFFFu;
            if (ab0 < 0x7F800000u) {
                lmax_h0 = max(lmax_h0, ab0);
                lmax_w = max(lmax_w, ab0);
            }
            for (uint k = 1u; k < win_len; ++k) {
                uint ab = as_type<uint>(h_src[b_off + size_t(t - k) * size_t(D) + c]) & 0x7FFFFFFFu;
                if (ab < 0x7F800000u) lmax_w = max(lmax_w, ab);
            }
        }
        uint max_h0_ab = scar_tg_max_u(lmax_h0, tid, tg_sz, red_u);
        uint max_w_ab = scar_tg_max_u(lmax_w, tid, tg_sz, red_u);
        int e_h0 = scar_extract_max_exp_from_abs_bits(max_h0_ab);
        int e_win = scar_extract_max_exp_from_abs_bits(max_w_ab);

        uint lmax_p = 0u;
        for (uint c = tid; c < D; c += tg_sz) {
            float acc_s = (max_w_ab == 0u) ? 0.0f : scar_scale_f32_by_exp(h_src[b_off + size_t(t) * size_t(D) + c], -e_win, true);
            float dk = decay;
            for (uint k = 1u; k < win_len; ++k) {
                float hk_s = (max_w_ab == 0u) ? 0.0f : scar_scale_f32_by_exp(h_src[b_off + size_t(t - k) * size_t(D) + c], -e_win, true);
                acc_s += dk * hk_s;
                dk *= decay;
            }
            uint ab = as_type<uint>(acc_s) & 0x7FFFFFFFu;
            if (ab < 0x7F800000u) lmax_p = max(lmax_p, ab);
        }
        uint max_p_ab = scar_tg_max_u(lmax_p, tid, tg_sz, red_u);
        int ep = scar_extract_max_exp_from_abs_bits(max_p_ab);
        float sum_pp = 0.0f;
        for (uint c = tid; c < D; c += tg_sz) {
            float acc_s = (max_w_ab == 0u) ? 0.0f : scar_scale_f32_by_exp(h_src[b_off + size_t(t) * size_t(D) + c], -e_win, true);
            float dk = decay;
            for (uint k = 1u; k < win_len; ++k) {
                float hk_s = (max_w_ab == 0u) ? 0.0f : scar_scale_f32_by_exp(h_src[b_off + size_t(t - k) * size_t(D) + c], -e_win, true);
                acc_s += dk * hk_s;
                dk *= decay;
            }
            float ac_n = (max_p_ab == 0u) ? 0.0f : scar_scale_f32_by_exp(acc_s, -ep, true);
            sum_pp += ac_n * ac_n;
        }
        sum_pp = scar_tg_sum_f(sum_pp, tid, tg_sz, red_f);
        float inv_np = (max_p_ab == 0u) ? 0.0f : (1.0f / max(sqrt(sum_pp), 1e-8f));

        int e_max = (max_p_ab != 0u && max_h0_ab != 0u)
            ? max(e_h0, 0)
            : ((max_h0_ab != 0u) ? e_h0 : 0);

        uint lmax_m = 0u;
        for (uint c = tid; c < D; c += tg_sz) {
            float h0 = h_src[b_off + size_t(t) * size_t(D) + c];
            float acc_s = (max_w_ab == 0u) ? 0.0f : scar_scale_f32_by_exp(h0, -e_win, true);
            float dk = decay;
            for (uint k = 1u; k < win_len; ++k) {
                float hk_s = (max_w_ab == 0u) ? 0.0f : scar_scale_f32_by_exp(h_src[b_off + size_t(t - k) * size_t(D) + c], -e_win, true);
                acc_s += dk * hk_s;
                dk *= decay;
            }
            float ac_n = (max_p_ab == 0u) ? 0.0f : scar_scale_f32_by_exp(acc_s, -ep, true);
            float hp = ac_n * inv_np;
            float h0_s = (max_h0_ab == 0u) ? 0.0f : scar_scale_f32_by_exp(h0, -e_max, true);
            float hp_s = (max_p_ab == 0u) ? 0.0f : scar_scale_f32_by_exp(hp, -e_max, true);
            float hm = (1.0f - mix) * h0_s + mix * hp_s;
            uint ab = as_type<uint>(hm) & 0x7FFFFFFFu;
            if (ab < 0x7F800000u) lmax_m = max(lmax_m, ab);
        }
        uint max_m_ab = scar_tg_max_u(lmax_m, tid, tg_sz, red_u);
        int em = scar_extract_max_exp_from_abs_bits(max_m_ab);
        float sum_mm = 0.0f;
        for (uint c = tid; c < D; c += tg_sz) {
            float h0 = h_src[b_off + size_t(t) * size_t(D) + c];
            float acc_s = (max_w_ab == 0u) ? 0.0f : scar_scale_f32_by_exp(h0, -e_win, true);
            float dk = decay;
            for (uint k = 1u; k < win_len; ++k) {
                float hk_s = (max_w_ab == 0u) ? 0.0f : scar_scale_f32_by_exp(h_src[b_off + size_t(t - k) * size_t(D) + c], -e_win, true);
                acc_s += dk * hk_s;
                dk *= decay;
            }
            float ac_n = (max_p_ab == 0u) ? 0.0f : scar_scale_f32_by_exp(acc_s, -ep, true);
            float hp = ac_n * inv_np;
            float h0_s = (max_h0_ab == 0u) ? 0.0f : scar_scale_f32_by_exp(h0, -e_max, true);
            float hp_s = (max_p_ab == 0u) ? 0.0f : scar_scale_f32_by_exp(hp, -e_max, true);
            float hm = (1.0f - mix) * h0_s + mix * hp_s;
            float hms = (max_m_ab == 0u) ? 0.0f : scar_scale_f32_by_exp(hm, -em, true);
            sum_mm += hms * hms;
        }
        sum_mm = scar_tg_sum_f(sum_mm, tid, tg_sz, red_f);
        float inv_nm = (max_m_ab == 0u) ? 0.0f : (1.0f / max(sqrt(sum_mm), 1e-8f));

        for (uint c = tid; c < D; c += tg_sz) {
            float h0 = h_src[b_off + size_t(t) * size_t(D) + c];
            float acc_s = (max_w_ab == 0u) ? 0.0f : scar_scale_f32_by_exp(h0, -e_win, true);
            float dk = decay;
            for (uint k = 1u; k < win_len; ++k) {
                float hk_s = (max_w_ab == 0u) ? 0.0f : scar_scale_f32_by_exp(h_src[b_off + size_t(t - k) * size_t(D) + c], -e_win, true);
                acc_s += dk * hk_s;
                dk *= decay;
            }
            float ac_n = (max_p_ab == 0u) ? 0.0f : scar_scale_f32_by_exp(acc_s, -ep, true);
            float hp = ac_n * inv_np;
            float h0_s = (max_h0_ab == 0u) ? 0.0f : scar_scale_f32_by_exp(h0, -e_max, true);
            float hp_s = (max_p_ab == 0u) ? 0.0f : scar_scale_f32_by_exp(hp, -e_max, true);
            float hm = (1.0f - mix) * h0_s + mix * hp_s;
            float hms = (max_m_ab == 0u) ? 0.0f : scar_scale_f32_by_exp(hm, -em, true);
            h_dst[b_off + size_t(t) * size_t(D) + c] = hms * inv_nm;
        }
    }
}
"""


# ---------------------------------------------------------------------------
# Python Reference Fallbacks (Zero-Sync, Zero-Gaussian, `@torch.no_grad()`)
# ---------------------------------------------------------------------------

def _pow2_row_scales_ref(amax: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    is_zero = amax == 0.0
    if amax.dtype == torch.float64:
        _, exp_p = torch.frexp(amax)
        tot_exp = -exp_p
        e1 = torch.div(tot_exp, 2, rounding_mode="floor")
        e2 = tot_exp - e1
        ones = torch.ones_like(amax)
        return torch.ldexp(ones, e1), torch.ldexp(ones, e2), is_zero
    is_sub = (amax > 0.0) & (amax < 1.17549435e-38)
    boost = torch.where(is_sub, 18446744073709551616.0, 1.0)
    amax_n = (amax * boost).contiguous()
    exp_bits = (amax_n.view(torch.int32) >> 23) & 0xFF
    valid = (amax_n > 0.0) & (exp_bits > 0) & (exp_bits < 255)
    e_shift = torch.where(valid, 127 - exp_bits + torch.where(is_sub, 64, 0), 0)
    e1 = torch.div(e_shift, 2, rounding_mode="floor")
    e2 = e_shift - e1
    s1 = ((127 + e1).clamp(1, 254).to(torch.int32) << 23).view(torch.float32)
    s2 = ((127 + e2).clamp(1, 254).to(torch.int32) << 23).view(torch.float32)
    return s1, s2, is_zero


def _pow2_exp_f32_ref(amax: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    af = amax if amax.dtype == torch.float32 else amax.float()
    is_zero = af == 0.0
    is_sub = (af > 0.0) & (af < 1.17549435e-38)
    boost = torch.where(is_sub, 18446744073709551616.0, 1.0)
    amax_n = (af * boost).contiguous()
    exp_bits = (amax_n.view(torch.int32) >> 23) & 0xFF
    valid = (amax_n > 0.0) & (exp_bits > 0) & (exp_bits < 255)
    e_val = torch.where(valid, exp_bits - 127 - torch.where(is_sub, 64, 0), 0).to(torch.int32)
    return e_val, is_zero


def _normalize_row_exp_for_ref(
    g_exp: torch.Tensor, target_shape: Tuple[int, ...], device: torch.device, dtype: torch.dtype
) -> torch.Tensor:
    ge = g_exp.detach().to(device=device, dtype=dtype)
    if ge.numel() == 1:
        return ge.reshape(*([1] * len(target_shape)))
    lead = target_shape[:-1]
    if ge.ndim == len(lead) and ge.shape == lead:
        return ge.unsqueeze(-1)
    n_rows = 1
    for s in lead:
        n_rows *= int(s)
    if ge.shape == (n_rows,) or ge.shape == (n_rows, 1):
        return ge.reshape(*lead, 1)
    return ge.expand(*lead, 1)


def _scale_by_pow2_ref(x: torch.Tensor, shift_exp: torch.Tensor, min_exp: int = -250, max_exp: int = 250) -> torch.Tensor:
    too_small = shift_exp < min_exp
    sc_exp = shift_exp.clamp(min_exp, max_exp)
    if min_exp < -250 or max_exp > 250:
        e1 = torch.div(sc_exp, 3, rounding_mode="floor")
        rem = sc_exp - e1
        e2 = torch.div(rem, 2, rounding_mode="floor")
        e3 = rem - e2
        s1 = ((127 + e1).clamp(1, 254).to(torch.int32) << 23).view(torch.float32)
        s2 = ((127 + e2).clamp(1, 254).to(torch.int32) << 23).view(torch.float32)
        s3 = ((127 + e3).clamp(1, 254).to(torch.int32) << 23).view(torch.float32)
        out = ((x * s1) * s2) * s3
    else:
        e1 = torch.div(sc_exp, 2, rounding_mode="floor")
        e2 = sc_exp - e1
        s1 = ((127 + e1).clamp(1, 254).to(torch.int32) << 23).view(torch.float32)
        s2 = ((127 + e2).clamp(1, 254).to(torch.int32) << 23).view(torch.float32)
        out = (x * s1) * s2
    return torch.where(too_small & torch.isfinite(x), torch.zeros_like(out), out)


# ---------------------------------------------------------------------------
# Public P0 / P1 / P2 / Bottleneck #3 Kernel Wrappers
# ---------------------------------------------------------------------------

def _as_f32_contig(x: torch.Tensor) -> torch.Tensor:
    if x.dtype == torch.float32 and x.is_contiguous() and not x.requires_grad:
        return x
    xf = x if not x.requires_grad else x.detach()
    if xf.dtype != torch.float32:
        xf = xf.float()
    return xf if xf.is_contiguous() else xf.contiguous()


def _as_dev_dtype_contig(x: torch.Tensor, dev: torch.device, dtype: torch.dtype) -> torch.Tensor:
    if x.device == dev and x.dtype == dtype and x.is_contiguous() and not x.requires_grad:
        return x
    xt = x if not x.requires_grad else x.detach()
    if xt.device != dev or xt.dtype != dtype:
        xt = xt.to(device=dev, dtype=dtype)
    return xt if xt.is_contiguous() else xt.contiguous()


@torch.no_grad()
def msl_unit_rows_2e(
    x: torch.Tensor,
    eps: float = 1e-12,
    sanitize_nonfinite: bool = True,
    zero_norm_eps: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """FTZ-safe Sterbenz-Dekker `2^E` row unit-sphere projection returning `(unit_x, norm_x)`."""
    if x.numel() == 0:
        return x.clone(), x.new_empty((*x.shape[:-1], 1))
    orig_dtype = x.dtype
    if x.device.type == "mps":
        if _MSL_SUPPORTED and orig_dtype in _MSL_FLOAT_DTYPES:
            xf = _as_f32_contig(x)
            d_dim = int(xf.shape[-1])
            n_rows = int(xf.numel() // d_dim)
            lead = x.shape[:-1]
            u_out = torch.empty(x.shape, dtype=torch.float32, device=xf.device)
            nrm_out = torch.empty((*lead, 1), dtype=torch.float32, device=xf.device)
            tg = _tg_size_for_dim(d_dim)
            flags = 1 | (2 if sanitize_nonfinite else 0) | (4 if zero_norm_eps else 0)
            lib = _get_shader_lib("core_2e", _build_core_2e_source)
            lib.unit_rows_2e_kernel(
                xf if xf.ndim == 2 else xf.view(n_rows, d_dim),
                u_out if u_out.ndim == 2 else u_out.view(n_rows, d_dim),
                nrm_out if nrm_out.ndim == 2 else nrm_out.view(n_rows, 1),
                int(n_rows),
                int(d_dim),
                float(eps),
                int(flags),
                threads=(n_rows * tg, 1, 1),
                group_size=(tg, 1, 1),
            )
            fmax = torch.finfo(orig_dtype).max
            if orig_dtype == torch.float32:
                return u_out, nrm_out.clamp(-fmax, fmax)
            return u_out.to(orig_dtype), nrm_out.clamp(-fmax, fmax).to(orig_dtype)

    if x.device.type == "cuda":
        if _TRITON_AVAILABLE and orig_dtype in _MSL_FLOAT_DTYPES:
            res_tri = triton_unit_rows_2e_fwd(
                x,
                eps=eps,
                sanitize_nonfinite=sanitize_nonfinite,
                zero_norm_eps=zero_norm_eps,
                write_norm=True,
            )
            if res_tri is not None:
                return res_tri

    work_dtype = torch.float64 if orig_dtype == torch.float64 else torch.float32
    wf_raw = x.detach().to(work_dtype)
    wf = torch.where(torch.isfinite(wf_raw), wf_raw, torch.zeros_like(wf_raw)) if sanitize_nonfinite else wf_raw
    amax = wf.abs().amax(dim=-1, keepdim=True)
    s1, s2, is_zero = _pow2_row_scales_ref(amax)
    ws = (wf * s1) * s2
    nrm_s = torch.linalg.vector_norm(ws, ord=2, dim=-1, keepdim=True)
    nrm_safe = torch.where(is_zero, ws.new_full(nrm_s.shape, float(eps)), nrm_s).clamp(min=float(eps))
    u = (ws / nrm_safe).to(orig_dtype)
    fmax = torch.finfo(orig_dtype).max
    nrm_raw = (nrm_s / s1) / s2
    nrm = torch.where(
        is_zero,
        ws.new_full(nrm_s.shape, float(eps) if zero_norm_eps else 0.0),
        nrm_raw,
    ).clamp(-fmax, fmax).to(orig_dtype)
    return u, nrm


@torch.no_grad()
def msl_project_rows_to_unit_sphere(w: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Projects rows onto `S^{D-1}` preserving `NaN`/`Inf` propagation (`sanitize_nonfinite=False`)."""
    if w.numel() == 0:
        return w.clone()
    orig_dtype = w.dtype
    if w.device.type == "mps":
        if _MSL_SUPPORTED and orig_dtype in _MSL_FLOAT_DTYPES:
            wf = _as_f32_contig(w)
            d_dim = int(wf.shape[-1])
            n_rows = int(wf.numel() // d_dim)
            u_out = torch.empty(w.shape, dtype=torch.float32, device=wf.device)
            dummy_nrm = _get_dummy_buf(wf.device, torch.float32)
            tg = _tg_size_for_dim(d_dim)
            lib = _get_shader_lib("core_2e", _build_core_2e_source)
            lib.unit_rows_2e_kernel(
                wf if wf.ndim == 2 else wf.view(n_rows, d_dim),
                u_out if u_out.ndim == 2 else u_out.view(n_rows, d_dim),
                dummy_nrm,
                int(n_rows),
                int(d_dim),
                float(eps),
                0,
                threads=(n_rows * tg, 1, 1),
                group_size=(tg, 1, 1),
            )
            return u_out if orig_dtype == torch.float32 else u_out.to(orig_dtype)

    if w.device.type == "cuda":
        if _TRITON_AVAILABLE and orig_dtype in _MSL_FLOAT_DTYPES:
            res_tri = triton_unit_rows_2e_fwd(
                w,
                eps=eps,
                sanitize_nonfinite=False,
                zero_norm_eps=False,
                write_norm=False,
            )
            if res_tri is not None:
                return res_tri[0]

    work_dtype = torch.float64 if orig_dtype == torch.float64 else torch.float32
    wf = w.to(work_dtype)
    amax = wf.detach().abs().amax(dim=-1, keepdim=True)
    s1, s2, _ = _pow2_row_scales_ref(amax)
    ws = (wf * s1) * s2
    nrm_s = torch.linalg.vector_norm(ws, ord=2, dim=-1, keepdim=True).clamp(min=float(eps))
    return (ws / nrm_s).to(orig_dtype)


@torch.no_grad()
def msl_unit_rows_2e_cache(
    x: torch.Tensor, eps: float = 1e-8
) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Returns `(unit_x, (nrm_safe, s1, s2, is_zero))` with `sanitize_nonfinite=True` for `_slice_2e_cache`."""
    if x.numel() == 0:
        empty_c = x.new_empty((*x.shape[:-1], 1), dtype=torch.float32)
        ones_c = x.new_ones((*x.shape[:-1], 1), dtype=torch.float32)
        zero_b = torch.ones((*x.shape[:-1], 1), dtype=torch.bool, device=x.device)
        return x.clone(), (empty_c, ones_c, ones_c, zero_b)
    orig_dtype = x.dtype
    if x.device.type == "mps":
        if _MSL_SUPPORTED and orig_dtype in _MSL_FLOAT_DTYPES:
            xf = _as_f32_contig(x)
            d_dim = int(xf.shape[-1])
            n_rows = int(xf.numel() // d_dim)
            lead = x.shape[:-1]
            c_shape = (*lead, 1)
            u_out = torch.empty(x.shape, dtype=torch.float32, device=xf.device)
            nrm_safe = torch.empty(c_shape, dtype=torch.float32, device=xf.device)
            s1 = torch.empty(c_shape, dtype=torch.float32, device=xf.device)
            s2 = torch.empty(c_shape, dtype=torch.float32, device=xf.device)
            iz_u8 = torch.empty(c_shape, dtype=torch.uint8, device=xf.device)
            tg = _tg_size_for_dim(d_dim)
            lib = _get_shader_lib("core_2e", _build_core_2e_source)
            lib.unit_rows_2e_cache_kernel(
                xf if xf.ndim == 2 else xf.view(n_rows, d_dim),
                u_out if u_out.ndim == 2 else u_out.view(n_rows, d_dim),
                nrm_safe if nrm_safe.ndim == 2 else nrm_safe.view(n_rows, 1),
                s1 if s1.ndim == 2 else s1.view(n_rows, 1),
                s2 if s2.ndim == 2 else s2.view(n_rows, 1),
                iz_u8 if iz_u8.ndim == 2 else iz_u8.view(n_rows, 1),
                int(n_rows),
                int(d_dim),
                float(eps),
                threads=(n_rows * tg, 1, 1),
                group_size=(tg, 1, 1),
            )
            return (
                u_out if orig_dtype == torch.float32 else u_out.to(orig_dtype),
                (nrm_safe, s1, s2, iz_u8.to(torch.bool)),
            )

    work_dtype = torch.float64 if orig_dtype == torch.float64 else torch.float32
    wf_raw = x.detach().to(work_dtype)
    wf = torch.where(torch.isfinite(wf_raw), wf_raw, torch.zeros_like(wf_raw))
    amax = wf.abs().amax(dim=-1, keepdim=True)
    s1, s2, is_zero = _pow2_row_scales_ref(amax)
    ws = (wf * s1) * s2
    nrm_s = torch.linalg.vector_norm(ws, ord=2, dim=-1, keepdim=True)
    nrm_safe = torch.where(is_zero, ws.new_full(nrm_s.shape, float(eps)), nrm_s)
    u = (ws / nrm_safe).to(orig_dtype)
    return u, (nrm_safe, s1, s2, is_zero)


@torch.no_grad()
def msl_unit_rows_bwd_2e(
    x: torch.Tensor,
    g_u: torch.Tensor,
    eps: float = 1e-12,
    g_exp: Optional[torch.Tensor] = None,
    sanitize_nonfinite: bool = False,
) -> torch.Tensor:
    """Exact Sterbenz-Dekker `2^E` degree-(-1) Riemannian sphere tangent pullback."""
    if x.numel() == 0:
        return torch.zeros_like(x)
    orig_dtype = x.dtype
    if x.device.type == "mps":
        if _MSL_SUPPORTED and orig_dtype in _MSL_FLOAT_DTYPES:
            xf = x.detach().float().contiguous()
            gf = g_u.detach().float().contiguous()
            d_dim = int(xf.shape[-1])
            n_rows = int(xf.numel() // d_dim)
            out_flat = torch.empty((n_rows, d_dim), dtype=torch.float32, device=xf.device)
            has_ge: bool = g_exp is not None
            if g_exp is not None:
                ge_t = g_exp.detach().to(device=xf.device, dtype=torch.int32)
                if ge_t.numel() == 1:
                    ge_buf = ge_t.contiguous().reshape(1)
                    ge_per_row = False
                else:
                    lead_shape = (*x.shape[:-1], 1)
                    if ge_t.ndim == x.ndim - 1 and ge_t.shape == x.shape[:-1]:
                        ge_buf = ge_t.contiguous().reshape(n_rows)
                    elif ge_t.shape == (n_rows,) or ge_t.shape == (n_rows, 1):
                        ge_buf = ge_t.contiguous().reshape(n_rows)
                    else:
                        ge_buf = ge_t.expand(lead_shape).contiguous().reshape(n_rows)
                    ge_per_row = n_rows > 1
            else:
                ge_buf = _get_dummy_buf(xf.device, torch.int32)
                ge_per_row = False
            flags = (1 if has_ge else 0) | (2 if sanitize_nonfinite else 0) | (4 if ge_per_row else 0)
            tg = _tg_size_for_dim(d_dim)
            lib = _get_shader_lib("core_2e", _build_core_2e_source)
            lib.unit_rows_bwd_2e_kernel(
                xf.reshape(n_rows, d_dim),
                gf.reshape(n_rows, d_dim),
                out_flat,
                ge_buf,
                int(n_rows),
                int(d_dim),
                float(eps),
                int(flags),
                threads=(n_rows * tg, 1, 1),
                group_size=(tg, 1, 1),
            )
            fmax = torch.finfo(orig_dtype).max
            return out_flat.reshape(x.shape).clamp(-fmax, fmax).to(orig_dtype)

    if x.device.type == "cuda":
        if _TRITON_AVAILABLE and orig_dtype in _MSL_FLOAT_DTYPES:
            res_tri = triton_unit_rows_2e_bwd(
                x,
                g_u,
                eps=eps,
                g_exp=g_exp,
                sanitize_nonfinite=sanitize_nonfinite,
            )
            if res_tri is not None:
                return res_tri

    work_dtype = torch.float64 if orig_dtype == torch.float64 else torch.float32
    wf = x.detach().to(work_dtype)
    if sanitize_nonfinite:
        wf = torch.where(torch.isfinite(wf), wf, torch.zeros_like(wf))
    gf = g_u.detach().to(work_dtype)
    amax = wf.abs().amax(dim=-1, keepdim=True)
    s1, s2, is_zero = _pow2_row_scales_ref(amax)
    ws = (wf * s1) * s2
    nrm_s = torch.linalg.vector_norm(ws, ord=2, dim=-1, keepdim=True)
    nrm_safe = torch.where(is_zero, ws.new_full(nrm_s.shape, float(eps)), nrm_s)
    wu = ws / nrm_safe
    if g_exp is None:
        amax_g = gf.abs().amax(dim=-1, keepdim=True)
        sg1, sg2, is_zero_g = _pow2_row_scales_ref(amax_g)
        gf_s = (gf * sg1) * sg2
        tang_s = gf_s - (gf_s * wu).sum(dim=-1, keepdim=True) * wu
        out = msl_unscale_2e_pair(tang_s / nrm_safe, s1, s2, sg1, sg2)
    else:
        fin_gf = torch.where(torch.isfinite(gf), gf.abs(), torch.zeros_like(gf))
        amax_g = fin_gf.amax(dim=-1, keepdim=True)
        is_zero_g = (gf == 0.0).all(dim=-1, keepdim=True)
        if work_dtype == torch.float32:
            e_w, _ = _pow2_exp_f32_ref(amax)
            e_g_loc, _ = _pow2_exp_f32_ref(amax_g)
            gf_s = _scale_by_pow2_ref(gf, -e_g_loc)
            tang_s = gf_s - (gf_s * wu).sum(dim=-1, keepdim=True) * wu
            ge_ref = _normalize_row_exp_for_ref(g_exp, x.shape, gf.device, torch.int32)
            shift = e_g_loc + ge_ref - e_w
            out = _scale_by_pow2_ref(tang_s / nrm_safe, shift, min_exp=-375, max_exp=375)
        else:
            sg1, sg2, _ = _pow2_row_scales_ref(amax_g)
            gf_s = (gf * sg1) * sg2
            tang_s = gf_s - (gf_s * wu).sum(dim=-1, keepdim=True) * wu
            ge_ref = _normalize_row_exp_for_ref(g_exp, x.shape, gf.device, torch.int64)
            out = torch.ldexp(
                msl_unscale_2e_pair(tang_s / nrm_safe, s1, s2, sg1, sg2),
                ge_ref,
            )
    out = torch.where(is_zero | is_zero_g, torch.zeros_like(out), out)
    fmax = torch.finfo(orig_dtype).max
    out = out.clamp(-fmax, fmax)
    if not sanitize_nonfinite:
        row_nf = (~torch.isfinite(wf)).any(dim=-1, keepdim=True) | (~torch.isfinite(gf)).any(dim=-1, keepdim=True)
        out = torch.where(row_nf, torch.full_like(out, float("nan")), out)
    return out.to(orig_dtype)


msl_unit_rows_2e_bwd = msl_unit_rows_bwd_2e


@torch.no_grad()
def msl_unit_rows_bwd_2e_cached(
    grad_u: torch.Tensor,
    u: torch.Tensor,
    nrm_safe: torch.Tensor,
    s1: torch.Tensor,
    s2: torch.Tensor,
    is_zero: torch.Tensor,
) -> torch.Tensor:
    """Cached-2^E variant of `_unit_rows_bwd_2e(grad_u, u, nrm_cache)`."""
    if grad_u.numel() == 0:
        return torch.zeros_like(grad_u)
    orig_dtype = grad_u.dtype
    if grad_u.device.type == "mps":
        if _MSL_SUPPORTED and orig_dtype in _MSL_FLOAT_DTYPES and nrm_safe.dtype in _MSL_FLOAT_DTYPES:
            gf = _as_f32_contig(grad_u)
            uf = _as_f32_contig(u)
            dev = gf.device
            nrm_c = _as_dev_dtype_contig(nrm_safe, dev, torch.float32)
            s1_c = _as_dev_dtype_contig(s1, dev, torch.float32)
            s2_c = _as_dev_dtype_contig(s2, dev, torch.float32)
            iz_c = _as_dev_dtype_contig(is_zero, dev, torch.uint8)
            d_dim = int(gf.shape[-1])
            n_rows = int(gf.numel() // d_dim)
            out_buf = torch.empty(grad_u.shape, dtype=torch.float32, device=dev)
            tg = _tg_size_for_dim(d_dim)
            lib = _get_shader_lib("core_2e", _build_core_2e_source)
            lib.unit_rows_bwd_2e_cached_kernel(
                gf if gf.ndim == 2 else gf.view(n_rows, d_dim),
                uf if uf.ndim == 2 else uf.view(n_rows, d_dim),
                nrm_c if nrm_c.ndim == 1 else nrm_c.view(n_rows),
                s1_c if s1_c.ndim == 1 else s1_c.view(n_rows),
                s2_c if s2_c.ndim == 1 else s2_c.view(n_rows),
                iz_c if iz_c.ndim == 1 else iz_c.view(n_rows),
                out_buf if out_buf.ndim == 2 else out_buf.view(n_rows, d_dim),
                int(n_rows),
                int(d_dim),
                threads=(n_rows * tg, 1, 1),
                group_size=(tg, 1, 1),
            )
            fmax = torch.finfo(orig_dtype).max
            out_c = out_buf.clamp(-fmax, fmax)
            return out_c if orig_dtype == torch.float32 else out_c.to(orig_dtype)

    work_dtype = nrm_safe.dtype
    gf = grad_u.detach().to(work_dtype)
    uf = u.detach().to(work_dtype)
    amax_g = torch.where(torch.isfinite(gf), gf.abs(), torch.zeros_like(gf)).amax(dim=-1, keepdim=True)
    sg1, sg2, is_zero_g = _pow2_row_scales_ref(amax_g)
    gf_s = (gf * sg1) * sg2
    tang_s = gf_s - (gf_s * uf).sum(dim=-1, keepdim=True) * uf
    out = msl_unscale_2e_pair(tang_s / nrm_safe, s1, s2, sg1, sg2)
    out = torch.where(is_zero | is_zero_g, torch.zeros_like(out), out)
    fmax = torch.finfo(orig_dtype).max
    return out.clamp(-fmax, fmax).to(orig_dtype)


@torch.no_grad()
def msl_riemannian_exp_retract_2d(
    w: torch.Tensor,
    g: torch.Tensor,
    dt: float = 1.0,
    eps: float = 1e-7,
) -> torch.Tensor:
    """Single-dispatch FTZ-safe Riemannian exponential retraction `Exp_{u_0}(dt * g)` onto `S^{D-1}`."""
    if w.numel() == 0:
        return w.clone()
    orig_dtype = w.dtype
    if w.device.type == "mps":
        if _MSL_SUPPORTED and orig_dtype in _MSL_FLOAT_DTYPES:
            wf = w.detach().float().contiguous()
            gf = g.detach().float().contiguous()
            if wf.shape != gf.shape:
                wf, gf = torch.broadcast_tensors(wf, gf)
                wf = wf.contiguous()
                gf = gf.contiguous()
            d_dim = int(wf.shape[-1])
            n_rows = int(wf.numel() // d_dim)
            out_flat = torch.empty((n_rows, d_dim), dtype=torch.float32, device=wf.device)
            tg = _tg_size_for_dim(d_dim)
            lib = _get_shader_lib("core_2e", _build_core_2e_source)
            lib.riemannian_exp_retract_kernel(
                wf.reshape(n_rows, d_dim),
                gf.reshape(n_rows, d_dim),
                out_flat,
                int(n_rows),
                int(d_dim),
                float(dt),
                float(eps),
                threads=(n_rows * tg, 1, 1),
                group_size=(tg, 1, 1),
            )
            return out_flat.reshape(wf.shape).to(orig_dtype)

    if w.device.type == "cuda":
        if _TRITON_AVAILABLE and orig_dtype in _MSL_FLOAT_DTYPES:
            res_tri = triton_riemannian_exp_retract_2d(w, g, dt=dt, eps=eps)
            if res_tri is not None:
                return res_tri

    u0 = msl_project_rows_to_unit_sphere(w.float(), eps=float(eps))
    df = g.float() * float(dt)
    s1_d, s2_d, is_zd = _pow2_row_scales_ref(df.detach().abs().amax(dim=-1, keepdim=True))
    df_s = (df * s1_d) * s2_d
    d_tan_s = df_s - (df_s * u0).sum(dim=-1, keepdim=True) * u0
    s1_t, s2_t, is_zt = _pow2_row_scales_ref(d_tan_s.detach().abs().amax(dim=-1, keepdim=True))
    d_s = (d_tan_s * s1_t) * s2_t
    theta_ss = torch.linalg.vector_norm(d_s, ord=2, dim=-1, keepdim=True)
    is_z = is_zd | is_zt | (theta_ss == 0.0)
    theta_1 = torch.where(is_z, torch.zeros_like(theta_ss), (theta_ss / s1_t) / s2_t)
    theta_raw = torch.where(is_z, torch.zeros_like(theta_1), (theta_1 / s1_d) / s2_d)
    over_theta = (~is_z) & (torch.isinf(theta_raw) | (theta_raw > 1e30))
    theta_trig = torch.where(over_theta, theta_1, theta_raw)
    theta_ss_safe = torch.where(is_z, torch.ones_like(theta_ss), theta_ss)
    d_unit = torch.where(is_z, torch.zeros_like(d_s), d_s / theta_ss_safe)
    small = (~over_theta) & (theta_raw <= 1e-4)
    d_tan_small = torch.where(small, (d_tan_s / s1_d) / s2_d, torch.zeros_like(d_tan_s))
    w_small = torch.cos(theta_trig) * u0 + (1.0 - (theta_trig * theta_trig) / 6.0) * d_tan_small
    w_large = torch.cos(theta_trig) * u0 + torch.sin(theta_trig) * d_unit
    w_exp = torch.where(small, w_small, w_large)
    return msl_project_rows_to_unit_sphere(w_exp, eps=float(eps)).to(orig_dtype)


@torch.no_grad()
def msl_scale_rows_2e(x_2d: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Row-wise `2^E` normalization returning `(x_s, e_x, is_all_zero)`."""
    if x_2d.numel() == 0:
        lead = x_2d.shape[:-1]
        return (
            x_2d.clone(),
            torch.zeros((*lead, 1), dtype=torch.int32, device=x_2d.device),
            torch.ones((*lead, 1), dtype=torch.bool, device=x_2d.device),
        )
    if x_2d.device.type == "mps":
        if _MSL_SUPPORTED and x_2d.dtype in _MSL_FLOAT_DTYPES:
            xf = _as_f32_contig(x_2d)
            d_dim = int(xf.shape[-1])
            n_rows = int(xf.numel() // d_dim)
            c_shape = (*x_2d.shape[:-1], 1)
            xs_out = torch.empty(x_2d.shape, dtype=torch.float32, device=xf.device)
            e_out = torch.empty(c_shape, dtype=torch.int32, device=xf.device)
            iz_u8 = torch.empty(c_shape, dtype=torch.uint8, device=xf.device)
            tg = _tg_size_for_dim(d_dim)
            lib = _get_shader_lib("core_2e", _build_core_2e_source)
            lib.scale_rows_2e_kernel(
                xf if xf.ndim == 2 else xf.view(n_rows, d_dim),
                xs_out if xs_out.ndim == 2 else xs_out.view(n_rows, d_dim),
                e_out if e_out.ndim == 2 else e_out.view(n_rows, 1),
                iz_u8 if iz_u8.ndim == 2 else iz_u8.view(n_rows, 1),
                int(n_rows),
                int(d_dim),
                threads=(n_rows * tg, 1, 1),
                group_size=(tg, 1, 1),
            )
            return xs_out, e_out, iz_u8.to(torch.bool)

    is_all_zero = (x_2d == 0.0).all(dim=-1, keepdim=True)
    fin_abs = torch.where(torch.isfinite(x_2d), x_2d.abs(), torch.zeros_like(x_2d))
    amax = fin_abs.amax(dim=-1, keepdim=True)
    e_x, _ = _pow2_exp_f32_ref(amax)
    x_s = _scale_by_pow2_ref(x_2d, -e_x)
    return x_s, e_x, is_all_zero


@torch.no_grad()
def msl_scale_by_pow2(
    x: torch.Tensor,
    shift_exp: torch.Tensor,
    min_exp: int = -250,
    max_exp: int = 250,
    clamp_fmax: bool = False,
    flush_below_min: bool = True,
) -> torch.Tensor:
    """FTZ-safe `x * 2^{shift_exp}` across scalar, row-wise, or element-wise `shift_exp`."""
    if x.numel() == 0:
        return x.clone()
    if x.device.type == "mps":
        if _MSL_SUPPORTED and x.dtype in _MSL_FLOAT_DTYPES:
            xf = _as_f32_contig(x)
            se = _as_dev_dtype_contig(shift_exp, xf.device, torch.int32)
            out_shape = xf.shape
            total = int(xf.numel())
            d_dim = int(xf.shape[-1]) if xf.ndim >= 1 else 1
            n_rows = int(total // d_dim)
            if se.numel() == 1:
                mode = 0
                se_c = se if se.ndim == 1 else se.view(1)
            elif (
                xf.ndim >= 2
                and se.ndim == xf.ndim
                and se.shape[:-1] == xf.shape[:-1]
                and int(se.shape[-1]) == 1
                and int(se.numel()) == n_rows
            ):
                mode = 1
                se_c = se if se.ndim == 1 else se.view(n_rows)
            elif se.shape == xf.shape:
                mode = 2
                se_c = se if se.ndim == 1 else se.view(total)
            else:
                mode = 2
                xf_b, se_b = torch.broadcast_tensors(xf, se)
                out_shape = xf_b.shape
                xf = xf_b.contiguous()
                total = int(xf.numel())
                d_dim = int(xf.shape[-1]) if xf.ndim >= 1 else 1
                se_c = se_b.contiguous().reshape(total)
            out = torch.empty(out_shape, dtype=torch.float32, device=xf.device)
            flags = (1 if clamp_fmax else 0) | (2 if flush_below_min else 0)
            tg = 256
            lib = _get_shader_lib("core_2e", _build_core_2e_source)
            lib.scale_by_pow2_kernel(
                xf if xf.ndim == 1 else xf.view(total),
                se_c,
                out if out.ndim == 1 else out.view(total),
                int(total),
                int(d_dim),
                int(mode),
                int(min_exp),
                int(max_exp),
                int(flags),
                threads=((total + tg - 1) // tg * tg, 1, 1),
                group_size=(tg, 1, 1),
            )
            return out if x.dtype == torch.float32 else out.to(x.dtype)

    return _scale_by_pow2_ref(x, shift_exp, min_exp=min_exp, max_exp=max_exp)


@torch.no_grad()
def msl_pow2_row_scales_2e(amax: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Computes exact power-of-2 row scale factors `(s1, s2, is_zero)` for `amax >= 0`."""
    if amax.numel() == 0:
        return (
            torch.ones_like(amax),
            torch.ones_like(amax),
            torch.ones_like(amax, dtype=torch.bool),
        )
    if amax.device.type == "mps":
        if _MSL_SUPPORTED and amax.dtype in _MSL_FLOAT_DTYPES:
            af = _as_f32_contig(amax)
            total = int(af.numel())
            s1 = torch.empty(amax.shape, dtype=torch.float32, device=af.device)
            s2 = torch.empty(amax.shape, dtype=torch.float32, device=af.device)
            iz_u8 = torch.empty(amax.shape, dtype=torch.uint8, device=af.device)
            tg = 256
            lib = _get_shader_lib("core_2e", _build_core_2e_source)
            lib.pow2_row_scales_2e_kernel(
                af if af.ndim == 1 else af.view(total),
                s1 if s1.ndim == 1 else s1.view(total),
                s2 if s2.ndim == 1 else s2.view(total),
                iz_u8 if iz_u8.ndim == 1 else iz_u8.view(total),
                int(total),
                threads=((total + tg - 1) // tg * tg, 1, 1),
                group_size=(tg, 1, 1),
            )
            return s1, s2, iz_u8.to(torch.bool)
    return _pow2_row_scales_ref(amax)


@torch.no_grad()
def msl_pow2_exp_f32(amax: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Returns `(e_val: int32, is_zero: bool)` such that `amax ~ [1, 2) * 2^e_val`."""
    if amax.numel() == 0:
        return (
            torch.zeros_like(amax, dtype=torch.int32),
            torch.ones_like(amax, dtype=torch.bool),
        )
    if amax.device.type == "mps":
        if _MSL_SUPPORTED and amax.dtype in _MSL_FLOAT_DTYPES:
            af = _as_f32_contig(amax)
            total = int(af.numel())
            e_out = torch.empty(amax.shape, dtype=torch.int32, device=af.device)
            iz_u8 = torch.empty(amax.shape, dtype=torch.uint8, device=af.device)
            tg = 256
            lib = _get_shader_lib("core_2e", _build_core_2e_source)
            lib.pow2_exp_f32_kernel(
                af if af.ndim == 1 else af.view(total),
                e_out if e_out.ndim == 1 else e_out.view(total),
                iz_u8 if iz_u8.ndim == 1 else iz_u8.view(total),
                int(total),
                threads=((total + tg - 1) // tg * tg, 1, 1),
                group_size=(tg, 1, 1),
            )
            return e_out, iz_u8.to(torch.bool)
    return _pow2_exp_f32_ref(amax)


@torch.no_grad()
def msl_unscale_2e_pair(
    val: torch.Tensor,
    s1: torch.Tensor,
    s2: torch.Tensor,
    sg1: torch.Tensor,
    sg2: torch.Tensor,
) -> torch.Tensor:
    """Applies `(s1 * s2) / (sg1 * sg2)` to `val` without overflow or Metal FTZ."""
    if val.numel() == 0:
        return val.clone()
    if val.device.type == "mps":
        if _MSL_SUPPORTED and val.dtype in _MSL_FLOAT_DTYPES and s1.dtype in _MSL_FLOAT_DTYPES:
            vf = val.detach().float().contiguous()
            d_dim = int(vf.shape[-1])
            n_rows = int(vf.numel() // d_dim)
            if (
                int(s1.numel()) == n_rows
                and int(s2.numel()) == n_rows
                and int(sg1.numel()) == n_rows
                and int(sg2.numel()) == n_rows
            ):
                out = torch.empty((n_rows * d_dim,), dtype=torch.float32, device=vf.device)
                tg = 256
                total = n_rows * d_dim
                lib = _get_shader_lib("core_2e", _build_core_2e_source)
                lib.unscale_2e_pair_kernel(
                    vf.reshape(total),
                    s1.detach().float().contiguous().reshape(n_rows),
                    s2.detach().float().contiguous().reshape(n_rows),
                    sg1.detach().float().contiguous().reshape(n_rows),
                    sg2.detach().float().contiguous().reshape(n_rows),
                    out,
                    int(n_rows),
                    int(d_dim),
                    threads=((total + tg - 1) // tg * tg, 1, 1),
                    group_size=(tg, 1, 1),
                )
                return out.reshape(val.shape).to(val.dtype)

    same_side = (s1 >= 1.0) == (sg1 >= 1.0)
    r1 = torch.where(same_side, s1 / sg1, torch.ones_like(s1))
    r2 = torch.where(same_side, s2 / sg2, torch.ones_like(s2))
    out_same = (val * r1) * r2
    out_opp = (((val * s1) / sg1) * s2) / sg2
    return torch.where(same_side, out_same, out_opp)


@torch.no_grad()
def msl_squash_uv_norm_2e(uv: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Computes `(uv / sqrt(1 + ||uv||_2^2), 1 / sqrt(1 + ||uv||_2^2))` along `dim=2`."""
    if uv.numel() == 0:
        return uv.clone(), uv.new_ones((*uv.shape[:2], 1, *uv.shape[3:]))
    if uv.device.type == "mps":
        if _MSL_SUPPORTED and uv.dtype in _MSL_FLOAT_DTYPES and uv.ndim >= 3:
            uvf = uv.detach().float().contiguous()
            outer = int(uvf.shape[0] * uvf.shape[1])
            d_dim = int(uvf.shape[2])
            inner = 1
            for s in uvf.shape[3:]:
                inner *= int(s)
            uv_out = torch.empty_like(uvf)
            inv_out = torch.empty((*uvf.shape[:2], 1, *uvf.shape[3:]), dtype=torch.float32, device=uvf.device)
            total_lines = outer * inner
            tg = 256
            lib = _get_shader_lib("core_2e", _build_core_2e_source)
            lib.squash_uv_norm_2e_kernel(
                uvf.reshape(-1),
                uv_out.reshape(-1),
                inv_out.reshape(-1),
                int(outer),
                int(d_dim),
                int(inner),
                threads=((total_lines + tg - 1) // tg * tg, 1, 1),
                group_size=(tg, 1, 1),
            )
            return uv_out.to(uv.dtype), inv_out.to(uv.dtype)

    uv_c = torch.where(torch.isfinite(uv), uv, torch.zeros_like(uv))
    amax = uv_c.detach().abs().amax(dim=2, keepdim=True)
    s1, s2, _ = _pow2_row_scales_ref(amax)
    scale_down = amax > 1.0
    s1_d = torch.where(scale_down, s1, torch.ones_like(s1))
    s2_d = torch.where(scale_down, s2, torch.ones_like(s2))
    one_s = (torch.ones_like(amax) * s1_d) * s2_d
    ws = (uv_c * s1_d) * s2_d
    inv_1p_s = torch.rsqrt(one_s * one_s + (ws * ws).sum(dim=2, keepdim=True))
    uv_base = ws * inv_1p_s
    inv_1p = (inv_1p_s * s1_d) * s2_d
    return uv_base, inv_1p


@torch.no_grad()
def msl_squash_uv_norm_2e_bwd(
    gu_base: torch.Tensor,
    gv_base: torch.Tensor,
    uv_base: torch.Tensor,
    inv_1p: torch.Tensor,
    e_tot: Optional[torch.Tensor] = None,
    iz_tot: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Fused 1-dispatch `2^E` backward of `msl_squash_uv_norm_2e` returning `[N, 2, D, rb]`."""
    n_rows, d_dim, rb = int(gu_base.shape[0]), int(gu_base.shape[1]), int(gu_base.shape[2])
    if gu_base.numel() == 0:
        return gu_base.new_zeros((n_rows, 2, d_dim, rb))
    fmax = float(torch.finfo(torch.float32).max)
    if (
        _MSL_SUPPORTED
        and gu_base.device.type == "mps"
        and gu_base.dtype in _MSL_FLOAT_DTYPES
        and gv_base.dtype in _MSL_FLOAT_DTYPES
    ):
        guf = _as_f32_contig(gu_base)
        gvf = _as_f32_contig(gv_base)
        dev = guf.device
        uvf = _as_dev_dtype_contig(uv_base, dev, torch.float32)
        invf = _as_dev_dtype_contig(inv_1p, dev, torch.float32)
        has_sc = (e_tot is not None) and (iz_tot is not None)
        if has_sc:
            assert e_tot is not None and iz_tot is not None
            et_buf = _as_dev_dtype_contig(e_tot, dev, torch.int32).view(n_rows)
            iz_buf = _as_dev_dtype_contig(iz_tot, dev, torch.uint8).view(n_rows)
        else:
            et_buf = _get_dummy_buf(dev, torch.int32)
            iz_buf = _get_dummy_buf(dev, torch.uint8)
        out = torch.empty((n_rows, 2, d_dim, rb), dtype=torch.float32, device=dev)
        total_lines = n_rows * 2 * rb
        tg = 256
        lib = _get_shader_lib("core_2e", _build_core_2e_source)
        lib.squash_uv_norm_2e_bwd_kernel(
            guf.view(-1),
            gvf.view(-1),
            uvf.view(-1),
            invf.view(-1),
            et_buf,
            iz_buf,
            out.view(-1),
            int(n_rows),
            int(d_dim),
            int(rb),
            float(fmax),
            1 if has_sc else 0,
            threads=((total_lines + tg - 1) // tg * tg, 1, 1),
            group_size=(tg, 1, 1),
        )
        return out

    if gu_base.device.type == "cuda":
        if _TRITON_AVAILABLE and gu_base.dtype in _MSL_FLOAT_DTYPES and gv_base.dtype in _MSL_FLOAT_DTYPES:
            res_tri = triton_squash_uv_norm_2e_bwd(
                gu_base,
                gv_base,
                uv_base,
                inv_1p,
                e_tot=e_tot,
                iz_tot=iz_tot,
            )
            if res_tri is not None:
                return res_tri

    g_uv = torch.nan_to_num(torch.stack((gu_base.float(), gv_base.float()), dim=1), nan=0.0, posinf=0.0, neginf=0.0)
    amax = g_uv.abs().amax(dim=2, keepdim=True)
    need = (amax > 1e12) | ((amax > 0.0) & (amax < 1e-12))
    s1, s2, iz = _pow2_row_scales_ref(amax)
    s1 = torch.where(need, s1, torch.ones_like(s1))
    s2 = torch.where(need, s2, torch.ones_like(s2))
    g_s = (g_uv * s1) * s2
    raw_s = inv_1p.float() * (g_s - (uv_base.float() * g_s).sum(dim=2, keepdim=True) * uv_base.float())
    out_raw = torch.where(iz, torch.zeros_like(raw_s), (raw_s / s1) / s2).clamp(-fmax, fmax)
    if e_tot is not None and iz_tot is not None:
        out_raw = torch.where(
            iz_tot.reshape(n_rows, 1, 1, 1),
            torch.zeros_like(out_raw),
            _scale_by_pow2_ref(out_raw, e_tot.reshape(n_rows, 1, 1, 1), min_exp=-375, max_exp=375),
        ).clamp(-fmax, fmax)
    return out_raw


@torch.no_grad()
def msl_saddle_probe_uv_bwd(
    hs: torch.Tensor,
    gs: torch.Tensor,
    dots: torch.Tensor,
    dt_k: Union[float, torch.Tensor],
    uv_base: torch.Tensor,
    inv_1p: torch.Tensor,
    e_tot: torch.Tensor,
    iz_tot: torch.Tensor,
) -> Optional[torch.Tensor]:
    """Fused 1-dispatch outer-product + `squash_uv_norm_2e_bwd` + `2^e_tot` for saddle probe on MPS."""
    n_rows, d_dim = int(hs.shape[0]), int(hs.shape[1])
    rb = int(uv_base.shape[-1])
    if hs.device.type == "cuda":
        if _TRITON_AVAILABLE and hs.dtype in _MSL_FLOAT_DTYPES and n_rows > 0 and d_dim > 0 and rb > 0:
            return triton_saddle_probe_uv_bwd(
                hs,
                gs,
                dt_k,
                uv_base,
                inv_1p=inv_1p,
                dots=dots,
                e_tot=e_tot,
                iz_tot=iz_tot,
            )
    if (
        not _MSL_SUPPORTED
        or hs.device.type != "mps"
        or hs.dtype not in _MSL_FLOAT_DTYPES
        or n_rows == 0
        or d_dim == 0
        or rb == 0
    ):
        return None
    hs_c = _as_f32_contig(hs)
    dev = hs_c.device
    gs_c = _as_dev_dtype_contig(gs, dev, torch.float32)
    dots_c = _as_dev_dtype_contig(dots, dev, torch.float32)
    uv_c = _as_dev_dtype_contig(uv_base, dev, torch.float32)
    inv_c = _as_dev_dtype_contig(inv_1p, dev, torch.float32)
    et_c = _as_dev_dtype_contig(e_tot, dev, torch.int32).view(n_rows)
    iz_c = _as_dev_dtype_contig(iz_tot, dev, torch.uint8).view(n_rows)
    if isinstance(dt_k, torch.Tensor):
        dt_t = _as_dev_dtype_contig(dt_k, dev, torch.float32)
        if dt_t.numel() == 1:
            dt_is_ptr = 1
            dt_const = 0.0
            dt_ptr = dt_t if dt_t.ndim == 1 else dt_t.view(1)
        elif dt_t.numel() == n_rows:
            dt_is_ptr = 2
            dt_const = 0.0
            dt_ptr = dt_t if dt_t.ndim == 1 else dt_t.view(n_rows)
        else:
            return None
    else:
        dt_is_ptr = 0
        dt_const = float(dt_k)
        dt_ptr = _get_dummy_buf(dev, torch.float32)

    out = torch.empty((n_rows, 2, d_dim, rb), dtype=torch.float32, device=dev)
    fmax = float(torch.finfo(torch.float32).max)
    total_lines = n_rows * 2 * rb
    tg = 256
    lib = _get_shader_lib("core_2e", _build_core_2e_source)
    lib.saddle_probe_uv_bwd_kernel(
        hs_c.view(-1),
        gs_c.view(-1),
        dots_c.view(-1),
        dt_ptr,
        uv_c.view(-1),
        inv_c.view(-1),
        et_c,
        iz_c,
        out.view(-1),
        int(n_rows),
        int(d_dim),
        int(rb),
        float(dt_const),
        int(dt_is_ptr),
        float(fmax),
        threads=((total_lines + tg - 1) // tg * tg, 1, 1),
        group_size=(tg, 1, 1),
    )
    return out


@torch.no_grad()
def msl_c1_cap_post_dot_2e(
    cos_sim_s: torch.Tensor,
    e_hc: torch.Tensor,
    iz_hc: torch.Tensor,
    kappa: torch.Tensor,
) -> Tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    """Fuses post-GEMM `2^E` spherical cap gating (`gates, pos_m, w_m, denom_m, e_m, pos_f, w_base`)."""
    if cos_sim_s.numel() == 0:
        n_r, m_c = cos_sim_s.shape[0], cos_sim_s.shape[1]
        z_nm = cos_sim_s.new_zeros((n_r, m_c))
        z_i = cos_sim_s.new_zeros((n_r, m_c), dtype=torch.int32)
        w_base = 1.0 - kappa.unsqueeze(0)
        return z_nm, z_nm.clone(), z_nm.clone(), z_nm.clone(), z_i, z_nm.clone(), w_base
    if cos_sim_s.device.type == "mps":
        if _MSL_SUPPORTED and cos_sim_s.dtype in _MSL_FLOAT_DTYPES:
            cs_c = _as_f32_contig(cos_sim_s)
            dev_c = cs_c.device
            n_r, m_c = int(cs_c.shape[0]), int(cs_c.shape[1])
            eh_c = _as_dev_dtype_contig(e_hc, dev_c, torch.int32)
            iz_c = _as_dev_dtype_contig(iz_hc, dev_c, torch.uint8)
            kap_c = _as_dev_dtype_contig(kappa, dev_c, torch.float32)
            gates = torch.empty((n_r, m_c), dtype=torch.float32, device=dev_c)
            pos_m = torch.empty((n_r, m_c), dtype=torch.float32, device=dev_c)
            w_m = torch.empty((n_r, m_c), dtype=torch.float32, device=dev_c)
            denom_m = torch.empty((n_r, m_c), dtype=torch.float32, device=dev_c)
            e_m = torch.empty((n_r, m_c), dtype=torch.int32, device=dev_c)
            pos_f = torch.empty((n_r, m_c), dtype=torch.float32, device=dev_c)
            w_base = torch.empty((n_r, m_c), dtype=torch.float32, device=dev_c)
            total = n_r * m_c
            tg = 256
            lib = _get_shader_lib("core_2e", _build_core_2e_source)
            lib.c1_cap_post_dot_2e_kernel(
                cs_c.view(total),
                eh_c if eh_c.ndim == 1 else eh_c.view(n_r),
                iz_c if iz_c.ndim == 1 else iz_c.view(n_r),
                kap_c if kap_c.ndim == 1 else kap_c.view(m_c),
                gates.view(total),
                pos_m.view(total),
                w_m.view(total),
                denom_m.view(total),
                e_m.view(total),
                pos_f.view(total),
                w_base.view(total),
                int(n_r),
                int(m_c),
                threads=((total + tg - 1) // tg * tg, 1, 1),
                group_size=(tg, 1, 1),
            )
            return gates, pos_m, w_m, denom_m, e_m, pos_f, w_base[:1]

    if cos_sim_s.device.type == "cuda":
        if _TRITON_AVAILABLE and cos_sim_s.dtype in _MSL_FLOAT_DTYPES:
            res_tri = triton_c1_cap_post_dot_2e(cos_sim_s, e_hc, iz_hc, kappa)
            if res_tri is not None:
                return res_tri

    cs = torch.where(iz_hc, torch.zeros_like(cos_sim_s), cos_sim_s)
    e_frame = torch.clamp(e_hc, min=0)
    cos_sim_f = torch.where(e_hc <= 0, _scale_by_pow2_ref(cs, e_hc, min_exp=-375, max_exp=375), cs)
    kap_f = _scale_by_pow2_ref(kappa.unsqueeze(0), -e_frame, min_exp=-375, max_exp=375)
    delta_f = cos_sim_f - kap_f
    pos_f = torch.where(delta_f > 0.0, delta_f, torch.zeros_like(delta_f))
    w_base = 1.0 - kappa.unsqueeze(0)
    w_clamped = w_base.clamp(min=0.08)
    e_pos_loc, _ = _pow2_exp_f32_ref(pos_f)
    e_pos_tot = torch.where(pos_f > 0.0, e_pos_loc + e_frame, torch.zeros_like(e_frame))
    e_m = torch.maximum(e_pos_tot, torch.zeros_like(e_pos_tot))
    pos_m = torch.where(pos_f > 0.0, _scale_by_pow2_ref(pos_f, e_frame - e_m, min_exp=-375, max_exp=375), torch.zeros_like(pos_f))
    w_m = _scale_by_pow2_ref(w_clamped, -e_m, min_exp=-375, max_exp=375)
    pos2_m = pos_m * pos_m
    denom_m = w_m * w_m + pos2_m
    gates = torch.where(pos_f > 0.0, pos2_m / denom_m.clamp(min=1e-30), torch.zeros_like(pos2_m))
    return gates, pos_m, w_m, denom_m, e_m, pos_f, w_base


@torch.no_grad()
def msl_quantize_ternary_pure(w: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Pure `@torch.no_grad()` ternary projection `{-1, 0, +1}` returning `(q_f, q_i8)`."""
    if w.numel() == 0:
        return w.clone(), w.to(torch.int8)
    orig_dtype = w.dtype
    if w.device.type == "mps":
        if _MSL_SUPPORTED and orig_dtype in _MSL_FLOAT_DTYPES:
            wf = w.detach().float().contiguous()
            d_dim = int(wf.shape[-1])
            n_rows = int(wf.numel() // d_dim)
            q_f = torch.empty((n_rows, d_dim), dtype=torch.float32, device=wf.device)
            q_i8 = torch.empty((n_rows, d_dim), dtype=torch.int8, device=wf.device)
            tg = _tg_size_for_dim(d_dim)
            lib = _get_shader_lib("core_2e", _build_core_2e_source)
            lib.quantize_ternary_pure_kernel(
                wf.reshape(n_rows, d_dim),
                q_f,
                q_i8,
                int(n_rows),
                int(d_dim),
                threads=(n_rows * tg, 1, 1),
                group_size=(tg, 1, 1),
            )
            return q_f.reshape(w.shape).to(orig_dtype), q_i8.reshape(w.shape)

    work_dtype = torch.float64 if orig_dtype == torch.float64 else torch.float32
    wf = w.detach().to(work_dtype)
    amax = wf.abs().amax(dim=-1, keepdim=True)
    s1, s2, _ = _pow2_row_scales_ref(amax)
    ws = (wf * s1) * s2
    rms_s = torch.sqrt(torch.mean(ws * ws, dim=-1, keepdim=True))
    thresh_s = 0.68 * rms_s
    q = torch.where(ws > thresh_s, 1.0, torch.where(ws < -thresh_s, -1.0, 0.0))
    return q.to(orig_dtype), q.to(torch.int8)


@torch.no_grad()
def msl_rational_c1_ternary_pullback(
    grad_q: torch.Tensor, w: torch.Tensor, g_exp: Optional[torch.Tensor] = None
) -> torch.Tensor:
    """Closed-form Riemannian tangent pullback of `q_tilde(z) = z^3 / (tau^2 + |z|^3)` (`0` STE)."""
    if w.numel() == 0:
        return torch.zeros_like(w)
    orig_dtype = w.dtype
    if w.device.type == "mps":
        if _MSL_SUPPORTED and orig_dtype in _MSL_FLOAT_DTYPES:
            wf = w.detach().float().contiguous()
            gf = grad_q.detach().float().contiguous()
            d_dim = int(wf.shape[-1])
            n_rows = int(wf.numel() // d_dim)
            out_flat = torch.empty((n_rows, d_dim), dtype=torch.float32, device=wf.device)
            has_ge: bool = g_exp is not None
            if g_exp is not None:
                ge_t = g_exp.detach().to(device=wf.device, dtype=torch.int32)
                if ge_t.numel() == 1:
                    ge_buf = ge_t.contiguous().reshape(1)
                    ge_per_row = False
                else:
                    lead_shape = (*w.shape[:-1], 1)
                    if ge_t.ndim == w.ndim - 1 and ge_t.shape == w.shape[:-1]:
                        ge_buf = ge_t.contiguous().reshape(n_rows)
                    elif ge_t.shape == (n_rows,) or ge_t.shape == (n_rows, 1):
                        ge_buf = ge_t.contiguous().reshape(n_rows)
                    else:
                        ge_buf = ge_t.expand(lead_shape).contiguous().reshape(n_rows)
                    ge_per_row = n_rows > 1
            else:
                ge_buf = _get_dummy_buf(wf.device, torch.int32)
                ge_per_row = False
            flags = (1 if has_ge else 0) | (2 if ge_per_row else 0)
            fmax = float(torch.finfo(orig_dtype).max)
            tg = _tg_size_for_dim(d_dim)
            lib = _get_shader_lib("core_2e", _build_core_2e_source)
            lib.rational_c1_ternary_pullback_kernel(
                gf.reshape(n_rows, d_dim),
                wf.reshape(n_rows, d_dim),
                out_flat,
                ge_buf,
                int(n_rows),
                int(d_dim),
                fmax,
                int(flags),
                threads=(n_rows * tg, 1, 1),
                group_size=(tg, 1, 1),
            )
            return out_flat.reshape(w.shape).to(orig_dtype)

    work_dtype = torch.float64 if orig_dtype == torch.float64 else torch.float32
    wf = w.detach().to(work_dtype)
    gf = grad_q.detach().to(work_dtype)
    amax = wf.abs().amax(dim=-1, keepdim=True)
    s1, s2, is_zero = _pow2_row_scales_ref(amax)
    ws = (wf * s1) * s2
    rms_s = torch.sqrt(torch.mean(ws * ws, dim=-1, keepdim=True))
    rms_safe = torch.where(is_zero, torch.ones_like(rms_s), rms_s)
    zf = torch.where(is_zero, torch.zeros_like(ws), ws / rms_safe)
    tau2 = 0.68 * 0.68
    z2 = zf * zf
    denom = tau2 + z2 * zf.abs()
    psi_prime = (3.0 * tau2 * z2) / (denom * denom)
    if g_exp is None:
        amax_g = gf.abs().amax(dim=-1, keepdim=True)
        sg1, sg2, is_zero_g = _pow2_row_scales_ref(amax_g)
        gf_s = (gf * sg1) * sg2
        jg_s = psi_prime * gf_s
        radial_proj_s = (jg_s * zf).mean(dim=-1, keepdim=True) * zf
        out = msl_unscale_2e_pair((jg_s - radial_proj_s) / rms_safe, s1, s2, sg1, sg2)
    else:
        fin_gf = torch.where(torch.isfinite(gf), gf.abs(), torch.zeros_like(gf))
        amax_g = fin_gf.amax(dim=-1, keepdim=True)
        is_zero_g = (gf == 0.0).all(dim=-1, keepdim=True)
        if work_dtype == torch.float32:
            e_w, _ = _pow2_exp_f32_ref(amax)
            e_g_loc, _ = _pow2_exp_f32_ref(amax_g)
            gf_s = _scale_by_pow2_ref(gf, -e_g_loc)
            jg_s = psi_prime * gf_s
            radial_proj_s = (jg_s * zf).mean(dim=-1, keepdim=True) * zf
            ge_ref = _normalize_row_exp_for_ref(g_exp, w.shape, gf.device, torch.int32)
            shift = e_g_loc + ge_ref - e_w
            out = _scale_by_pow2_ref((jg_s - radial_proj_s) / rms_safe, shift, min_exp=-375, max_exp=375)
        else:
            sg1, sg2, _ = _pow2_row_scales_ref(amax_g)
            gf_s = (gf * sg1) * sg2
            jg_s = psi_prime * gf_s
            radial_proj_s = (jg_s * zf).mean(dim=-1, keepdim=True) * zf
            ge_ref = _normalize_row_exp_for_ref(g_exp, w.shape, gf.device, torch.int64)
            out = torch.ldexp(
                msl_unscale_2e_pair((jg_s - radial_proj_s) / rms_safe, s1, s2, sg1, sg2),
                ge_ref,
            )
    out = torch.where(is_zero | is_zero_g, torch.zeros_like(out), out)
    fmax = torch.finfo(orig_dtype).max
    return out.clamp(-fmax, fmax).to(orig_dtype)


@torch.no_grad()
def msl_qr_orthonormal_cols(
    mat: torch.Tensor, fb_cols: Optional[torch.Tensor] = None
) -> torch.Tensor:
    """2-pass MGS column orthonormalization (`rows >= cols`, `1 <= cols <= 64`) with deterministic harmonic fallback."""
    if mat.numel() == 0:
        return mat.clone()
    orig_dtype = mat.dtype
    rows = int(mat.shape[-2])
    cols = int(mat.shape[-1])
    if mat.device.type == "mps":
        if _MSL_SUPPORTED and orig_dtype in _MSL_FLOAT_DTYPES and rows >= cols and 1 <= cols <= 64:
            mf = mat.detach().float().contiguous()
            b_cnt = int(mf.numel() // (rows * cols))
            q_out = torch.empty((b_cnt, rows, cols), dtype=torch.float32, device=mf.device)
            has_fb: bool = fb_cols is not None
            fb_c = (
                fb_cols.detach().to(device=mf.device, dtype=torch.float32).contiguous().reshape(b_cnt, rows, cols)
                if fb_cols is not None
                else _get_dummy_buf(mf.device, torch.float32)
            )
            lib = _get_shader_lib("linalg_k64", _build_linalg_k64_source)
            lib.qr_mgs2_k64_kernel(
                mf.reshape(b_cnt, rows, cols),
                fb_c,
                q_out,
                int(b_cnt),
                int(rows),
                int(cols),
                1 if has_fb else 0,
                threads=(b_cnt * 256, 1, 1),
                group_size=(256, 1, 1),
            )
            return q_out.reshape(mat.shape).to(orig_dtype)

    if mat.device.type == "cuda":
        if _TRITON_AVAILABLE and orig_dtype in _MSL_FLOAT_DTYPES and rows >= cols and 1 <= cols <= 64:
            q_tri = triton_qr_mgs2_k64(mat, fb_cols=fb_cols)
            if q_tri is not None:
                return q_tri

    if mat.device.type == "cpu":
        q_cpu, _ = torch.linalg.qr(torch.where(torch.isfinite(mat), mat, torch.zeros_like(mat)), mode="reduced")
        return q_cpu.to(orig_dtype)

    from scar_codec.core import _mps_safe_qr

    mat_f = torch.where(torch.isfinite(mat), mat, torch.zeros_like(mat)).float()
    q_res, _ = _mps_safe_qr(mat_f, mode="reduced")
    return q_res.to(orig_dtype)


@torch.no_grad()
def msl_qr_factorize(
    mat: torch.Tensor, mode: str = "reduced"
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Batched `2^E`-scaled QR factorization (`rows >= cols`, `1 <= cols <= 64`, `mode in ('reduced', 'q', 'r')`)."""
    orig_dtype = mat.dtype
    dev = mat.device
    rows = int(mat.shape[-2])
    cols = int(mat.shape[-1])
    if mat.numel() == 0:
        k = min(rows, cols)
        r_rows = rows if mode == "complete" else k
        q_cols = rows if mode == "complete" else k
        if mode == "q":
            return torch.eye(rows, q_cols, dtype=orig_dtype, device=dev), torch.empty((0,), dtype=orig_dtype, device=dev)
        if mode == "r":
            return torch.empty((0,), dtype=orig_dtype, device=dev), torch.zeros((*mat.shape[:-2], r_rows, cols), dtype=orig_dtype, device=dev)
        return torch.eye(rows, q_cols, dtype=orig_dtype, device=dev), torch.zeros((*mat.shape[:-2], r_rows, cols), dtype=orig_dtype, device=dev)

    if dev.type == "mps":
        if _MSL_SUPPORTED and orig_dtype in _MSL_FLOAT_DTYPES and rows >= cols and 1 <= cols <= 64 and mode in ("reduced", "q", "r"):
            mf = mat.detach().float().contiguous()
            q = msl_qr_orthonormal_cols(mf)
            if mode == "q":
                return q.to(orig_dtype), torch.empty((0,), dtype=orig_dtype, device=dev)
            m_t_sc, e_col, iz_col = msl_scale_rows_2e(mf.transpose(-2, -1).contiguous())
            m_col_sc = m_t_sc.transpose(-2, -1)
            e_col_row = e_col.transpose(-2, -1)
            iz_col_row = iz_col.transpose(-2, -1)
            r_sc = torch.triu(torch.matmul(q.transpose(-2, -1), m_col_sc))
            r_out = torch.where(
                iz_col_row,
                torch.zeros_like(r_sc),
                msl_scale_by_pow2(r_sc, e_col_row, min_exp=-250, max_exp=250, clamp_fmax=True),
            )
            if mode == "r":
                return torch.empty((0,), dtype=orig_dtype, device=dev), r_out.to(orig_dtype)
            return q.to(orig_dtype), r_out.to(orig_dtype)

    if dev.type == "cuda":
        if _TRITON_AVAILABLE and orig_dtype in _MSL_FLOAT_DTYPES and rows >= cols and 1 <= cols <= 64 and mode in ("reduced", "q", "r"):
            res_qr = triton_qr_factorize_k64(mat, mode=mode)
            if res_qr is not None:
                return res_qr

    if dev.type == "cpu":
        q_c, r_c = torch.linalg.qr(mat, mode="complete" if mode == "complete" else "reduced")
        if mode == "q":
            return q_c.to(orig_dtype), torch.empty((0,), dtype=orig_dtype, device=dev)
        if mode == "r":
            return torch.empty((0,), dtype=orig_dtype, device=dev), r_c.to(orig_dtype)
        return q_c.to(orig_dtype), r_c.to(orig_dtype)

    from scar_codec.core import _mps_safe_qr

    return _mps_safe_qr(mat, mode=mode)


@torch.no_grad()
def msl_jacobi_eigh_sym(gram: torch.Tensor, n_sweeps: int = 0) -> Tuple[torch.Tensor, torch.Tensor]:
    """Single-dispatch cyclic Jacobi eigensolver (`k <= 64`) returning `(evals_desc, evecs)`."""
    k = int(gram.shape[-1])
    orig_dtype = gram.dtype
    dev = gram.device
    if gram.numel() == 0 or k == 0:
        return torch.empty((*gram.shape[:-2], 0), dtype=orig_dtype, device=dev), torch.empty_like(gram)
    sweeps = int(n_sweeps) if int(n_sweeps) > 0 else (10 if k <= 32 else 12)
    if dev.type == "mps":
        if _MSL_SUPPORTED and orig_dtype in _MSL_FLOAT_DTYPES and 1 <= k <= 64:
            gf = gram.detach().float().contiguous()
            b_cnt = int(gf.numel() // (k * k))
            evals_raw = torch.empty((b_cnt, k), dtype=torch.float32, device=dev)
            evecs_raw = torch.empty((b_cnt, k, k), dtype=torch.float32, device=dev)
            lib = _get_shader_lib("linalg_k64", _build_linalg_k64_source)
            lib.jacobi_eigh_sym_k64_kernel(
                gf.reshape(b_cnt, k, k),
                evals_raw,
                evecs_raw,
                int(b_cnt),
                int(k),
                int(sweeps),
                threads=(b_cnt * 256, 1, 1),
                group_size=(256, 1, 1),
            )
            order = torch.argsort(evals_raw, dim=-1, descending=True)
            evals_desc = torch.gather(evals_raw, -1, order)
            evecs_desc = torch.gather(evecs_raw, -1, order.unsqueeze(-2).expand(b_cnt, k, k))
            lead = gram.shape[:-2]
            return evals_desc.reshape(*lead, k).to(orig_dtype), evecs_desc.reshape(*lead, k, k).to(orig_dtype)

    if dev.type == "cuda":
        if _TRITON_AVAILABLE and orig_dtype in _MSL_FLOAT_DTYPES and 1 <= k <= 64:
            res_eig = triton_jacobi_eigh_sym(gram, n_sweeps=sweeps)
            if res_eig is not None:
                return res_eig

    if dev.type == "cpu":
        g_sym = 0.5 * (gram + gram.transpose(-2, -1))
        evals_a, evecs_a = torch.linalg.eigh(g_sym)
        order = torch.argsort(evals_a, dim=-1, descending=True)
        evals_desc = torch.gather(evals_a, -1, order)
        evecs_desc = torch.gather(evecs_a, -1, order.unsqueeze(-2).expand_as(evecs_a))
        return evals_desc.to(orig_dtype), evecs_desc.to(orig_dtype)

    from scar_codec.core import _abs_amax_bits_and_pow2_torch, _ldexp_no_ftz_mps, _mps_safe_svd, _round_robin_sched_pure, _scale_no_ftz_mps

    gf = gram.detach().float()
    g_sym = 0.5 * (gf + gf.transpose(-2, -1))
    g_sym = torch.where(torch.isfinite(g_sym), g_sym, torch.zeros_like(g_sym))
    if k <= 64:
        lead = g_sym.shape[:-2]
        b_cnt = int(g_sym.numel() // (k * k))
        g_flat = g_sym.reshape(b_cnt, k, k)
        _, is_pos, _, inv_p2, exp_a = _abs_amax_bits_and_pow2_torch(g_flat, dim=(-2, -1), keepdim=True)
        a_sc = torch.where(is_pos, _scale_no_ftz_mps(g_flat, inv_p2, exp_a), torch.zeros_like(g_flat))
        k_pad = k + (k & 1)
        if k_pad > k:
            a_work = torch.zeros((b_cnt, k_pad, k_pad), dtype=torch.float32, device=dev)
            a_work[:, :k, :k] = a_sc
        else:
            a_work = a_sc.clone()
        v_work = torch.eye(k_pad, dtype=torch.float32, device=dev).unsqueeze(0).expand(b_cnt, k_pad, k_pad).clone()
        if k > 1:
            p_sched, q_sched, _ = _round_robin_sched_pure(k_pad, dev)
            for _ in range(sweeps):
                for rd in range(k_pad - 1):
                    p_idx = p_sched[rd]
                    q_idx = q_sched[rd]
                    app = a_work[:, p_idx, p_idx]
                    aqq = a_work[:, q_idx, q_idx]
                    apq = a_work[:, p_idx, q_idx]
                    active = (p_idx < k) & (q_idx < k) & (apq.abs() > 1e-12)
                    safe_apq = torch.where(active, apq, torch.ones_like(apq))
                    tau = (aqq - app) / (2.0 * safe_apq)
                    sgn_tau = torch.where(tau >= 0.0, 1.0, -1.0)
                    t = torch.where(active, sgn_tau / (tau.abs() + torch.sqrt(1.0 + tau * tau)), torch.zeros_like(tau))
                    c_val = torch.rsqrt(1.0 + t * t).unsqueeze(-1)
                    s_val = (t * c_val.squeeze(-1)).unsqueeze(-1)
                    ap_r = a_work[:, p_idx, :]
                    aq_r = a_work[:, q_idx, :]
                    a_work[:, p_idx, :] = c_val * ap_r - s_val * aq_r
                    a_work[:, q_idx, :] = s_val * ap_r + c_val * aq_r
                    c_col = c_val.transpose(-2, -1)
                    s_col = s_val.transpose(-2, -1)
                    ap_c = a_work[:, :, p_idx]
                    aq_c = a_work[:, :, q_idx]
                    a_work[:, :, p_idx] = c_col * ap_c - s_col * aq_c
                    a_work[:, :, q_idx] = s_col * ap_c + c_col * aq_c
                    vp_c = v_work[:, :, p_idx]
                    vq_c = v_work[:, :, q_idx]
                    v_work[:, :, p_idx] = c_col * vp_c - s_col * vq_c
                    v_work[:, :, q_idx] = s_col * vp_c + c_col * vq_c
        diag_sc = torch.diagonal(a_work[:, :k, :k], dim1=-2, dim2=-1)
        evals_raw = torch.where(
            is_pos.squeeze(-1),
            _ldexp_no_ftz_mps(diag_sc, exp_a.squeeze(-1)),
            torch.zeros_like(diag_sc),
        )
        order = torch.argsort(evals_raw, dim=-1, descending=True)
        evals_desc = torch.gather(evals_raw, -1, order)
        evecs_desc = torch.gather(v_work[:, :k, :k], -1, order.unsqueeze(-2).expand(b_cnt, k, k))
        return evals_desc.reshape(*lead, k).to(orig_dtype), evecs_desc.reshape(*lead, k, k).to(orig_dtype)

    lead = g_sym.shape[:-2]
    b_cnt = int(g_sym.numel() // (k * k))
    g_flat = g_sym.reshape(b_cnt, k, k)
    u_list = [_mps_safe_svd(g_flat[bi], full_matrices=False)[0] for bi in range(b_cnt)]
    u_s = torch.stack(u_list, dim=0).reshape(*lead, k, k)
    ray = (u_s * torch.matmul(g_sym, u_s)).sum(dim=-2)
    order = torch.argsort(ray, dim=-1, descending=True)
    return torch.gather(ray, -1, order).to(orig_dtype), torch.gather(u_s, -1, order.unsqueeze(-2).expand_as(u_s)).to(orig_dtype)


@torch.no_grad()
def msl_one_sided_jacobi_svd_k64(r0: torch.Tensor, n_sweeps: int = 0) -> torch.Tensor:
    """Single-dispatch One-Sided Hestenes-Jacobi right singular vector basis `V_raw` (`r_rows, n <= 64`)."""
    r_rows, n = int(r0.shape[-2]), int(r0.shape[-1])
    sweeps = int(n_sweeps) if int(n_sweeps) > 0 else (8 if n <= 16 else 12)
    if r0.device.type == "mps":
        if _MSL_SUPPORTED and r0.dtype in _MSL_FLOAT_DTYPES and r_rows <= 64 and 1 <= n <= 64:
            rf = r0.detach().float().contiguous()
            v_out = torch.empty((n, n), dtype=torch.float32, device=rf.device)
            lib = _get_shader_lib("linalg_k64", _build_linalg_k64_source)
            lib.one_sided_jacobi_svd_k64_kernel(
                rf,
                v_out,
                int(r_rows),
                int(n),
                int(sweeps),
                threads=(32, 1, 1),
                group_size=(32, 1, 1),
            )
            return v_out.to(r0.dtype)
    if r0.device.type == "cuda":
        if _TRITON_AVAILABLE and r0.dtype in _MSL_FLOAT_DTYPES and 1 <= n <= 128 and r_rows >= 1:
            v_tri = triton_one_sided_jacobi_svd_k64(r0, n_sweeps=sweeps)
            if v_tri is not None:
                return v_tri
    raise RuntimeError("msl_one_sided_jacobi_svd_k64 requires MPS/CUDA float32/16 input with cols <= 64/128")


@torch.no_grad()
def msl_skew_cayley_inv(
    a_or_m: torch.Tensor,
    dt: float = 1.0,
    already_formed: bool = True,
    full_cayley: bool = False,
) -> torch.Tensor:
    """Fused partial-pivoted Gauss-Jordan inverse (`m <= 16`) with `2^E` pre-scaling.

    - `already_formed=True`: returns `M^{-1}` (`_fast_skew_cayley_inv_cuda`).
    - `already_formed=False, full_cayley=False`: returns `(I - 0.5*dt*A)^{-1}`.
    - `already_formed=False, full_cayley=True`: returns `(I - 0.5*dt*A)^{-1}(I + 0.5*dt*A)`.
    """
    if a_or_m.numel() == 0:
        return a_or_m.clone()
    orig_dtype = a_or_m.dtype
    m = int(a_or_m.shape[-1])
    if a_or_m.device.type == "mps":
        if _MSL_SUPPORTED and orig_dtype in _MSL_FLOAT_DTYPES and 1 <= m <= 16:
            mf = a_or_m.detach().float().contiguous()
            n_mats = int(mf.numel() // (m * m))
            out = torch.empty((n_mats, m, m), dtype=torch.float32, device=mf.device)
            mode = 0 if already_formed else (2 if full_cayley else 1)
            n_tg = (n_mats + 3) // 4
            lib = _get_shader_lib("linalg_k64", _build_linalg_k64_source)
            lib.gauss_jordan_inv_16_kernel(
                mf.reshape(n_mats, m, m),
                out,
                int(n_mats),
                int(m),
                float(dt),
                int(mode),
                threads=(n_tg * 128, 1, 1),
                group_size=(128, 1, 1),
            )
            return out.reshape(a_or_m.shape).to(orig_dtype)

    eye_m = torch.eye(m, dtype=torch.float32, device=a_or_m.device)
    if already_formed:
        mat = a_or_m.float()
    else:
        mat = eye_m - 0.5 * float(dt) * a_or_m.float()
    if a_or_m.device.type == "cpu":
        inv = torch.linalg.inv(mat)
    else:
        from scar_field.cayley_geodesic import _fast_skew_cayley_inv_cuda

        inv = _fast_skew_cayley_inv_cuda(mat, eye_m)
    if not already_formed and full_cayley:
        inv = torch.matmul(inv, eye_m + 0.5 * float(dt) * a_or_m.float())
    return inv.to(orig_dtype)


@torch.no_grad()
def msl_cayley_woodbury_step(
    x: torch.Tensor,
    u: torch.Tensor,
    v: torch.Tensor,
    dt: Union[float, torch.Tensor],
    step_mask: Optional[torch.Tensor] = None,
) -> Optional[torch.Tensor]:
    """Fused 1-dispatch rank-`2r` Cayley Woodbury step (`r<=8` MPS / `r<=16` CUDA Triton); returns `None` if unsupported."""
    r = int(u.shape[-1])
    if x.device.type == "cuda":
        if (
            _TRITON_AVAILABLE
            and x.dtype in _MSL_FLOAT_DTYPES
            and 1 <= r <= 16
            and x.numel() > 0
            and int(v.shape[-1]) == r
        ):
            return triton_cayley_woodbury_step(x, u, v, dt, step_mask=step_mask)
        return None
    if (
        not _MSL_SUPPORTED
        or x.device.type != "mps"
        or x.dtype not in _MSL_FLOAT_DTYPES
        or r < 1
        or r > 8
        or x.numel() == 0
        or x.shape != u.shape[:-1]
        or v.shape != u.shape
    ):
        return None
    orig_dtype = x.dtype
    xf = _as_f32_contig(x)
    dev = xf.device
    uf = _as_dev_dtype_contig(u, dev, torch.float32)
    vf = _as_dev_dtype_contig(v, dev, torch.float32)
    d_dim = int(xf.shape[-1])
    n_rows = int(xf.numel() // d_dim)
    if step_mask is not None:
        sm_t = _as_dev_dtype_contig(step_mask, dev, torch.float32)
        sm_flat = sm_t.view(1) if sm_t.numel() == 1 else sm_t.view(n_rows)
        if isinstance(dt, torch.Tensor):
            dt_raw = _as_dev_dtype_contig(dt, dev, torch.float32)
            dt_flat = dt_raw.view(1) if dt_raw.numel() == 1 else dt_raw.view(n_rows)
            dt_t = sm_flat * dt_flat
        else:
            dt_t = sm_flat * float(dt)
        if dt_t.numel() == 1:
            dt_is_ptr = 1
            dt_const = 0.0
            dt_ptr = dt_t.view(1)
        elif dt_t.numel() == n_rows:
            dt_is_ptr = 2
            dt_const = 0.0
            dt_ptr = dt_t.view(n_rows)
        else:
            return None
    elif isinstance(dt, torch.Tensor):
        dt_t = _as_dev_dtype_contig(dt, dev, torch.float32)
        if dt_t.numel() == 1:
            dt_is_ptr = 1
            dt_const = 0.0
            dt_ptr = dt_t if dt_t.ndim == 1 else dt_t.view(1)
        elif dt_t.numel() == n_rows:
            dt_is_ptr = 2
            dt_const = 0.0
            dt_ptr = dt_t if dt_t.ndim == 1 else dt_t.view(n_rows)
        else:
            return None
    else:
        dt_is_ptr = 0
        dt_const = float(dt)
        dt_ptr = _get_dummy_buf(dev, torch.float32)

    out = torch.empty(x.shape, dtype=torch.float32, device=dev)
    lib = _get_shader_lib("cayley_2r", _build_cayley_2r_source)
    if d_dim <= 128:
        lib.cayley_fwd_halfstep_d128_kernel(
            xf if xf.ndim == 2 else xf.view(n_rows, d_dim),
            uf if uf.ndim == 3 else uf.view(n_rows, d_dim, r),
            vf if vf.ndim == 3 else vf.view(n_rows, d_dim, r),
            dt_ptr,
            out if out.ndim == 2 else out.view(n_rows, d_dim),
            int(n_rows),
            int(d_dim),
            int(r),
            float(dt_const),
            int(dt_is_ptr),
            threads=(n_rows * 128, 1, 1),
            group_size=(128, 1, 1),
        )
    else:
        lib.cayley_fwd_halfstep_kernel(
            xf if xf.ndim == 2 else xf.view(n_rows, d_dim),
            uf if uf.ndim == 3 else uf.view(n_rows, d_dim, r),
            vf if vf.ndim == 3 else vf.view(n_rows, d_dim, r),
            dt_ptr,
            out if out.ndim == 2 else out.view(n_rows, d_dim),
            int(n_rows),
            int(d_dim),
            int(r),
            float(dt_const),
            int(dt_is_ptr),
            threads=(n_rows * 256, 1, 1),
            group_size=(256, 1, 1),
        )
    return out if orig_dtype == torch.float32 else out.to(orig_dtype)


@torch.no_grad()
def msl_cayley_woodbury_deriv_step(
    x: torch.Tensor,
    u: torch.Tensor,
    v: torch.Tensor,
    dt: Union[float, torch.Tensor],
    step_mask: Optional[torch.Tensor] = None,
) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    """Fused 1-dispatch rank-`2r` Cayley Woodbury step + scale/gate derivative `(y, dy)` on CUDA Triton (`1 <= r <= 16`)."""
    r = int(u.shape[-1])
    if x.device.type == "cuda":
        if (
            _TRITON_AVAILABLE
            and x.dtype in _MSL_FLOAT_DTYPES
            and 1 <= r <= 16
            and x.numel() > 0
            and int(v.shape[-1]) == r
        ):
            return triton_cayley_woodbury_deriv_step(x, u, v, dt, step_mask=step_mask)
    return None


@torch.no_grad()
def msl_cayley_adjoint_halfstep(
    y_cur: torch.Tensor,
    u: torch.Tensor,
    v: torch.Tensor,
    dt_sub: Union[float, torch.Tensor],
    grad_y: torch.Tensor,
) -> Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Fused 1-dispatch rank-`2r` Cayley reversal + exact midpoint adjoint (`1 <= r <= 8`) on MPS."""
    r = int(u.shape[-1])
    if (
        not _MSL_SUPPORTED
        or y_cur.device.type != "mps"
        or y_cur.dtype not in _MSL_FLOAT_DTYPES
        or grad_y.dtype not in _MSL_FLOAT_DTYPES
        or r < 1
        or r > 8
        or y_cur.numel() == 0
        or y_cur.shape != u.shape[:-1]
        or v.shape != u.shape
        or grad_y.shape != y_cur.shape
    ):
        return None
    y_dtype = y_cur.dtype
    gy_dtype = grad_y.dtype
    yf = _as_f32_contig(y_cur)
    dev = yf.device
    uf = _as_dev_dtype_contig(u, dev, torch.float32)
    vf = _as_dev_dtype_contig(v, dev, torch.float32)
    gyf = _as_dev_dtype_contig(grad_y, dev, torch.float32)
    d_dim = int(yf.shape[-1])
    n_rows = int(yf.numel() // d_dim)
    if isinstance(dt_sub, torch.Tensor):
        dt_t = _as_dev_dtype_contig(dt_sub, dev, torch.float32)
        if dt_t.numel() == 1:
            dt_is_ptr = 1
            dt_const = 0.0
            dt_ptr = dt_t if dt_t.ndim == 1 else dt_t.view(1)
        elif dt_t.numel() == n_rows:
            dt_is_ptr = 2
            dt_const = 0.0
            dt_ptr = dt_t if dt_t.ndim == 1 else dt_t.view(n_rows)
        else:
            return None
    else:
        dt_is_ptr = 0
        dt_const = float(dt_sub)
        dt_ptr = _get_dummy_buf(dev, torch.float32)

    xp_out = torch.empty(y_cur.shape, dtype=torch.float32, device=dev)
    gx_out = torch.empty(grad_y.shape, dtype=torch.float32, device=dev)
    gu_out = torch.empty(u.shape, dtype=torch.float32, device=dev)
    gv_out = torch.empty(v.shape, dtype=torch.float32, device=dev)
    fmax_gx = float(torch.finfo(gy_dtype).max)
    fmax_uv = float(torch.finfo(torch.float32).max)

    lib = _get_shader_lib("cayley_2r", _build_cayley_2r_source)
    if d_dim <= 128:
        lib.cayley_bwd_halfstep_d128_kernel(
            yf if yf.ndim == 2 else yf.view(n_rows, d_dim),
            uf if uf.ndim == 3 else uf.view(n_rows, d_dim, r),
            vf if vf.ndim == 3 else vf.view(n_rows, d_dim, r),
            gyf if gyf.ndim == 2 else gyf.view(n_rows, d_dim),
            dt_ptr,
            xp_out if xp_out.ndim == 2 else xp_out.view(n_rows, d_dim),
            gx_out if gx_out.ndim == 2 else gx_out.view(n_rows, d_dim),
            gu_out if gu_out.ndim == 3 else gu_out.view(n_rows, d_dim, r),
            gv_out if gv_out.ndim == 3 else gv_out.view(n_rows, d_dim, r),
            int(n_rows),
            int(d_dim),
            int(r),
            float(dt_const),
            int(dt_is_ptr),
            float(fmax_gx),
            float(fmax_uv),
            threads=(n_rows * 128, 1, 1),
            group_size=(128, 1, 1),
        )
    else:
        lib.cayley_bwd_halfstep_kernel(
            yf if yf.ndim == 2 else yf.view(n_rows, d_dim),
            uf if uf.ndim == 3 else uf.view(n_rows, d_dim, r),
            vf if vf.ndim == 3 else vf.view(n_rows, d_dim, r),
            gyf if gyf.ndim == 2 else gyf.view(n_rows, d_dim),
            dt_ptr,
            xp_out if xp_out.ndim == 2 else xp_out.view(n_rows, d_dim),
            gx_out if gx_out.ndim == 2 else gx_out.view(n_rows, d_dim),
            gu_out if gu_out.ndim == 3 else gu_out.view(n_rows, d_dim, r),
            gv_out if gv_out.ndim == 3 else gv_out.view(n_rows, d_dim, r),
            int(n_rows),
            int(d_dim),
            int(r),
            float(dt_const),
            int(dt_is_ptr),
            float(fmax_gx),
            float(fmax_uv),
            threads=(n_rows * 256, 1, 1),
            group_size=(256, 1, 1),
        )
    return (
        xp_out if y_dtype == torch.float32 else xp_out.to(y_dtype),
        gx_out if gy_dtype == torch.float32 else gx_out.to(gy_dtype),
        gu_out,
        gv_out,
    )


@torch.no_grad()
def msl_halley_spd_inv(g_mat: torch.Tensor, n_steps: int = 7) -> torch.Tensor:
    """Fused `2^E`-scaled Cholesky SPD inverse (`m <= 64`) in 1 threadgroup dispatch."""
    if g_mat.numel() == 0:
        return g_mat.clone()
    orig_dtype = g_mat.dtype
    m = int(g_mat.shape[-1])
    if g_mat.device.type == "mps":
        if _MSL_SUPPORTED and orig_dtype in _MSL_FLOAT_DTYPES and 1 <= m <= 64:
            gf = g_mat.detach().float().contiguous()
            n_mats = int(gf.numel() // (m * m))
            out = torch.empty((n_mats, m, m), dtype=torch.float32, device=gf.device)
            lib = _get_shader_lib("linalg_k64", _build_linalg_k64_source)
            lib.spd_cholesky_inv_k64_kernel(
                gf.reshape(n_mats, m, m),
                out,
                int(n_mats),
                int(m),
                threads=(n_mats * 64, 1, 1),
                group_size=(64, 1, 1),
            )
            return out.reshape(g_mat.shape).to(orig_dtype)

    eye_m = torch.eye(m, dtype=torch.float32, device=g_mat.device)
    gf = g_mat.float()
    l1_norm = gf.abs().sum(dim=-1).amax(dim=-1, keepdim=True).unsqueeze(-1).clamp(min=1e-4)
    g_inv = (1.85 / l1_norm) * eye_m
    for _ in range(int(n_steps)):
        r_m = eye_m - torch.matmul(gf, g_inv)
        g_inv = torch.matmul(g_inv, eye_m + torch.matmul(r_m, eye_m + r_m))
    return g_inv.to(orig_dtype)


@torch.no_grad()
def msl_solve_linear_k64(
    a_mat: torch.Tensor,
    b_rhs: torch.Tensor,
    pivot_rtol: float = 1e-12,
) -> torch.Tensor:
    """Single-dispatch `2^E`-equilibrated LU + 2-step `fma` `TwoProd`/`TwoSum` IR linear solver (`1 <= n <= 64`)."""
    orig_dtype = a_mat.dtype
    dev = a_mat.device
    is_1d = b_rhs.ndim == 1
    b_2d = b_rhs.unsqueeze(1) if is_1d else b_rhs
    n = int(a_mat.shape[0])
    m = int(b_2d.shape[1])
    if n == 0 or m == 0:
        out_empty = torch.zeros((n, m), dtype=orig_dtype, device=dev)
        return out_empty.squeeze(1) if is_1d else out_empty
    if dev.type == "mps" and _MSL_SUPPORTED and orig_dtype in _MSL_FLOAT_DTYPES and 1 <= n <= 64:
        af = a_mat.detach().float().contiguous()
        bf = b_2d.detach().float().contiguous()
        out = torch.empty((n, m), dtype=torch.float32, device=dev)
        n_tg = (m + 31) // 32
        lib = _get_shader_lib("linalg_k64", _build_linalg_k64_source)
        lib.solve_linear_k64_kernel(
            af,
            bf,
            out,
            int(n),
            int(m),
            float(pivot_rtol),
            threads=(n_tg * 64, 1, 1),
            group_size=(64, 1, 1),
        )
        res = out.to(orig_dtype)
        return res.squeeze(1) if is_1d else res
    from scar_codec.core import _mps_safe_solve_spd_or_linear

    return _mps_safe_solve_spd_or_linear(a_mat, b_rhs, pivot_rtol=pivot_rtol)


@torch.no_grad()
def msl_block_unit_tril_inv(l_strict: torch.Tensor) -> torch.Tensor:
    """Exact `(I + l_strict)^{-1}` for strictly lower-triangular `l_strict` (`[..., n, n]`, `n <= 64`)."""
    if l_strict.numel() == 0:
        return l_strict.clone()
    orig_dtype = l_strict.dtype
    n = int(l_strict.shape[-1])
    if l_strict.device.type == "mps":
        if _MSL_SUPPORTED and orig_dtype in _MSL_FLOAT_DTYPES and 1 <= n <= 64:
            lf = l_strict.detach().float().contiguous()
            n_mats = int(lf.numel() // (n * n))
            out = torch.empty((n_mats, n, n), dtype=torch.float32, device=lf.device)
            tg = 32 if n <= 32 else 64
            lib = _get_shader_lib("linalg_k64", _build_linalg_k64_source)
            lib.unit_tril_inv_k64_kernel(
                lf.reshape(n_mats, n, n),
                out,
                int(n_mats),
                int(n),
                threads=(n_mats * tg, 1, 1),
                group_size=(tg, 1, 1),
            )
            return out.reshape(l_strict.shape).to(orig_dtype)

    if l_strict.device.type == "cuda":
        if _TRITON_AVAILABLE and orig_dtype in _MSL_FLOAT_DTYPES and 1 <= n <= 64:
            res_tri = triton_unit_tril_inv_k64(l_strict)
            if res_tri is not None:
                return res_tri

    eye_n = torch.eye(n, dtype=l_strict.dtype, device=l_strict.device)
    if l_strict.device.type == "cpu":
        return torch.linalg.solve_triangular(eye_n + l_strict, eye_n.expand_as(l_strict), upper=False, unitriangular=True)
    # Recursive power-of-2 / column fallback on non-MSL paths
    t = eye_n.expand_as(l_strict).clone()
    p = -l_strict
    for _ in range(int(math.ceil(math.log2(max(2, n))))):
        t = t + torch.matmul(p, t)
        p = torch.matmul(p, p)
    return t


msl_unit_tril_inv_k64 = msl_block_unit_tril_inv


# ---------------------------------------------------------------------------
# Conway-Sloane E8 Packing & Bottleneck #3 Fused E8 + FWHT-64 + Ternary + Vernier
# ---------------------------------------------------------------------------

@torch.no_grad()
def msl_conway_sloane_e8_encode(
    w_rot_scaled: torch.Tensor,
    lut_e8: torch.Tensor,
    need_codes: bool = False,
    need_dequant_f32: bool = True,
    need_dequant_bf16: bool = False,
) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor]]:
    """Bit-exact Conway-Sloane `E8` encoder/dequantizer matching `scar_codec/c_kernels.c`."""
    lead = w_rot_scaled.shape[:-1]
    in_f = int(w_rot_scaled.shape[-1])
    if in_f % 8 != 0:
        raise ValueError(f"Last dimension ({in_f}) must be divisible by 8")
    n_blocks = int(w_rot_scaled.numel() // 8)
    dev = w_rot_scaled.device
    if n_blocks == 0:
        tc_dt = _cuda_tc_dtype(dev) if dev.type == "cuda" else torch.bfloat16
        return (
            torch.empty((*lead, in_f // 8), dtype=torch.uint8, device=dev) if need_codes else None,
            torch.empty((*lead, in_f), dtype=torch.float32, device=dev) if need_dequant_f32 else None,
            torch.empty((*lead, in_f), dtype=tc_dt, device=dev) if need_dequant_bf16 else None,
        )

    if dev.type == "mps":
        if _MSL_SUPPORTED and w_rot_scaled.dtype in _MSL_FLOAT_DTYPES:
            xf = w_rot_scaled.detach().float().contiguous()
            lut_c = lut_e8.detach().to(device=dev, dtype=torch.float32).contiguous()
            codes_out = (
                torch.empty((*lead, in_f // 8), dtype=torch.uint8, device=dev)
                if need_codes
                else _get_dummy_buf(dev, torch.uint8)
            )
            deq_f32 = (
                torch.empty((*lead, in_f), dtype=torch.float32, device=dev)
                if need_dequant_f32
                else _get_dummy_buf(dev, torch.float32)
            )
            deq_bf16 = (
                torch.empty((*lead, in_f), dtype=torch.bfloat16, device=dev)
                if need_dequant_bf16
                else _get_dummy_buf(dev, torch.bfloat16)
            )
            flags = (1 if need_codes else 0) | (2 if need_dequant_f32 else 0) | (4 if need_dequant_bf16 else 0)
            tg = 256
            lib = _get_shader_lib("e8_fused", _build_e8_fused_source)
            lib.conway_sloane_e8_pack_kernel(
                xf.reshape(n_blocks, 8),
                lut_c.reshape(256, 8),
                codes_out.reshape(-1),
                deq_f32.reshape(-1),
                deq_bf16.reshape(-1),
                int(n_blocks),
                int(flags),
                threads=((n_blocks + tg - 1) // tg * tg, 1, 1),
                group_size=(tg, 1, 1),
            )
            return (
                codes_out if need_codes else None,
                deq_f32 if need_dequant_f32 else None,
                deq_bf16 if need_dequant_bf16 else None,
            )

    from scar_field.triton_kernels import conway_sloane_e8_cuda_fast

    w2d = w_rot_scaled.reshape(-1, in_f)
    c2d, df2d, db2d = conway_sloane_e8_cuda_fast(
        w2d, lut_e8, need_codes=need_codes, need_dequant_f32=need_dequant_f32, need_dequant_bf16=need_dequant_bf16
    )
    return (
        c2d.reshape(*lead, in_f // 8) if c2d is not None else None,
        df2d.reshape(*lead, in_f) if df2d is not None else None,
        db2d.reshape(*lead, in_f) if db2d is not None else None,
    )


@torch.no_grad()
def msl_conway_sloane_e8_pack_u8(x: torch.Tensor) -> torch.Tensor:
    """Packs `[..., D]` (`D % 8 == 0`) directly into `[..., D // 8]` Gosset `E8` `uint8` codes."""
    lut_e8 = _get_e8_lut_on_dev(x.device, None)
    codes, _, _ = msl_conway_sloane_e8_encode(x, lut_e8, need_codes=True, need_dequant_f32=False, need_dequant_bf16=False)
    assert codes is not None
    return codes


_E8_LUT_DEV_CACHE: Dict[Tuple[str, Optional[int]], torch.Tensor] = {}


def _get_e8_lut_on_dev(dev: torch.device, lut_e8: Optional[torch.Tensor]) -> torch.Tensor:
    if lut_e8 is not None and lut_e8.device == dev and lut_e8.dtype == torch.float32 and lut_e8.is_contiguous():
        return lut_e8
    if lut_e8 is not None:
        return lut_e8.detach().to(device=dev, dtype=torch.float32).contiguous()
    key = (dev.type, dev.index)
    cached = _E8_LUT_DEV_CACHE.get(key)
    if cached is None or cached.device != dev:
        vac = torch.zeros((1, 8), dtype=torch.float32, device=dev)
        ij = torch.triu_indices(8, 8, offset=1, device=dev)
        bits2 = torch.arange(4, device=dev, dtype=torch.int64)
        si = torch.where((bits2 & 2) == 0, -2.0, 2.0)
        sj = torch.where((bits2 & 1) == 0, -2.0, 2.0)
        d8_rows = torch.zeros((28, 4, 8), dtype=torch.float32, device=dev)
        p_ar = torch.arange(28, device=dev, dtype=torch.int64).unsqueeze(1)
        d8_rows[p_ar, bits2.unsqueeze(0), ij[0].unsqueeze(1)] = si.unsqueeze(0)
        d8_rows[p_ar, bits2.unsqueeze(0), ij[1].unsqueeze(1)] = sj.unsqueeze(0)
        d8_rows = d8_rows.reshape(112, 8)
        k128 = torch.arange(128, device=dev, dtype=torch.int64)
        top7 = (k128.unsqueeze(1) >> torch.arange(6, -1, -1, device=dev, dtype=torch.int64)) & 1
        b7 = top7.sum(dim=1, keepdim=True) & 1
        all8 = torch.cat((top7, b7), dim=1)
        spinors = torch.where(all8 == 0, -1.0, 1.0)
        h = torch.ones((1, 1), dtype=torch.float32, device=dev)
        for _ in range(3):
            h = torch.cat((torch.cat((h, h), dim=1), torch.cat((h, -h), dim=1)), dim=0)
        h8 = (h / math.sqrt(8.0)) * math.sqrt(18.0)
        h_tail = torch.stack((h8[1:], -h8[1:]), dim=1).reshape(14, 8)
        h_rows = torch.cat((h8[:1], h_tail), dim=0)
        cached = torch.cat((vac, d8_rows, spinors, h_rows), dim=0).contiguous()
        _E8_LUT_DEV_CACHE[key] = cached
    return cached


@torch.no_grad()
def msl_fwht64_rademacher(x: torch.Tensor, inverse: bool = False) -> torch.Tensor:
    """Register-only 6-stage `FWHT-64 + Rademacher` transform (`x.shape[-1] % 64 == 0`)."""
    if x.numel() == 0:
        return x.clone()
    orig_dtype = x.dtype
    in_f = int(x.shape[-1])
    if in_f % 64 != 0:
        raise ValueError(f"Last dimension ({in_f}) must be divisible by 64")
    if x.device.type == "mps":
        if _MSL_SUPPORTED and orig_dtype in _MSL_FLOAT_DTYPES:
            xf = _as_f32_contig(x)
            n_rows = int(xf.numel() // in_f)
            out = torch.empty(x.shape, dtype=torch.float32, device=xf.device)
            n_blk_total = n_rows * (in_f // 64)
            lib = _get_shader_lib("e8_fused", _build_e8_fused_source)
            lib.fwht64_rademacher_kernel(
                xf if xf.ndim == 2 else xf.view(n_rows, in_f),
                out if out.ndim == 2 else out.view(n_rows, in_f),
                int(n_rows),
                int(in_f),
                1 if inverse else 0,
                threads=(n_blk_total * 32, 1, 1),
                group_size=(32, 1, 1),
            )
            return out if orig_dtype == torch.float32 else out.to(orig_dtype)

    from scar_field.e8_lattice import fwht64_rademacher, rademacher_signs_det

    return fwht64_rademacher(x, rademacher_signs_det(in_f, x.device), inverse=inverse)


def _prepare_scalar_and_exp_args(
    tau_s: Union[torch.Tensor, float],
    gam_s: Union[torch.Tensor, float],
    e_tau: Optional[torch.Tensor],
    e_gam: Optional[torch.Tensor],
    e_x: Optional[torch.Tensor],
    dev: torch.device,
) -> Tuple[
    Union[torch.Tensor, float],
    Union[torch.Tensor, float],
    Optional[torch.Tensor],
    bool,
]:
    if e_tau is None and e_gam is None:
        return tau_s, gam_s, e_x, (e_x is not None)
    e_tau_t = _as_dev_dtype_contig(e_tau, dev, torch.int32) if e_tau is not None else torch.zeros((), dtype=torch.int32, device=dev)
    e_gam_t = _as_dev_dtype_contig(e_gam, dev, torch.int32) if e_gam is not None else torch.zeros((), dtype=torch.int32, device=dev)

    tau_host_zero = (not isinstance(tau_s, torch.Tensor)) and (float(tau_s) == 0.0)
    gam_host_zero = (not isinstance(gam_s, torch.Tensor)) and (float(gam_s) == 0.0)

    if tau_host_zero and gam_host_zero:
        e_comb = torch.zeros((), dtype=torch.int32, device=dev)
        tau_eff: Union[torch.Tensor, float] = 0.0
        gam_eff: Union[torch.Tensor, float] = 0.0
    elif tau_host_zero:
        gam_t = _as_dev_dtype_contig(gam_s, dev, torch.float32) if isinstance(gam_s, torch.Tensor) else torch.full((), float(gam_s), dtype=torch.float32, device=dev)
        iz_gam = gam_t == 0.0
        e_comb = torch.where(iz_gam, 0, e_gam_t)
        tau_eff = 0.0
        gam_eff = torch.where(iz_gam, 0.0, gam_t)
    elif gam_host_zero:
        tau_t = _as_dev_dtype_contig(tau_s, dev, torch.float32) if isinstance(tau_s, torch.Tensor) else torch.full((), float(tau_s), dtype=torch.float32, device=dev)
        iz_tau = tau_t == 0.0
        e_comb = torch.where(iz_tau, 0, e_tau_t)
        tau_eff = torch.where(iz_tau, 0.0, tau_t)
        gam_eff = 0.0
    else:
        tau_t = _as_dev_dtype_contig(tau_s, dev, torch.float32) if isinstance(tau_s, torch.Tensor) else torch.full((), float(tau_s), dtype=torch.float32, device=dev)
        gam_t = _as_dev_dtype_contig(gam_s, dev, torch.float32) if isinstance(gam_s, torch.Tensor) else torch.full((), float(gam_s), dtype=torch.float32, device=dev)
        iz_tau = tau_t == 0.0
        iz_gam = gam_t == 0.0
        e_comb = torch.where(
            iz_tau,
            torch.where(iz_gam, 0, e_gam_t),
            torch.where(iz_gam, e_tau_t, torch.maximum(e_tau_t, e_gam_t)),
        )
        tau_eff = torch.where(
            iz_tau,
            0.0,
            msl_scale_by_pow2(tau_t, e_tau_t - e_comb, min_exp=-250, max_exp=250),
        )
        gam_eff = torch.where(
            iz_gam,
            0.0,
            msl_scale_by_pow2(gam_t, e_gam_t - e_comb, min_exp=-250, max_exp=250),
        )

    e_out = (_as_dev_dtype_contig(e_x, dev, torch.int32) + e_comb) if e_x is not None else e_comb
    return tau_eff, gam_eff, e_out, True


def _flatten_e_out_for_rows(
    e_out_t: torch.Tensor,
    lead: Tuple[int, ...],
    n_rows: int,
    dev: torch.device,
) -> Tuple[torch.Tensor, bool]:
    eo_t = e_out_t.detach().to(device=dev, dtype=torch.int32)
    if eo_t.numel() == 1:
        return eo_t.contiguous().reshape(1), False
    if eo_t.ndim == len(lead) and eo_t.shape == lead:
        eo_buf = eo_t.contiguous().reshape(n_rows)
    elif eo_t.shape == (n_rows,) or eo_t.shape == (n_rows, 1):
        eo_buf = eo_t.contiguous().reshape(n_rows)
    else:
        eo_buf = eo_t.expand(*lead, 1).contiguous().reshape(n_rows)
    return eo_buf, n_rows > 1


@torch.no_grad()
def msl_e8_fwht64_ternary_vernier_fwd(
    x_2e: torch.Tensor,
    codes_u8: torch.Tensor,
    a_tern: Optional[torch.Tensor],
    b_tern: Optional[torch.Tensor],
    tau_s: Union[torch.Tensor, float],
    gam_s: Union[torch.Tensor, float],
    vor_packed: Optional[torch.Tensor] = None,
    v_delta: float = 0.0,
    vernier_bits: int = 0,
    ap_f16: Optional[torch.Tensor] = None,
    bp_f16: Optional[torch.Tensor] = None,
    e_tau: Optional[torch.Tensor] = None,
    e_gam: Optional[torch.Tensor] = None,
    e_x: Optional[torch.Tensor] = None,
    lut_e8: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Fused `Rademacher + FWHT-64 + 1-bit E8 LUT + 2-bit Ternary + 4/8-bit Vernier + FP16 Fast-Plasticity` forward.

    Unpacks `codes_u8`, `a_tern`, `b_tern`, and `vor_packed` solely inside registers/smem (`0` FP32 `[O, I]` DRAM alloc!).
    Returns `(y [..., O], x_rot_s [..., I])`.
    """
    out_f = int(codes_u8.shape[0])
    in_f = int(x_2e.shape[-1])
    orig_dtype = x_2e.dtype
    dev = x_2e.device
    if x_2e.numel() == 0 or out_f == 0 or in_f == 0:
        return (
            torch.zeros((*x_2e.shape[:-1], out_f), dtype=orig_dtype, device=dev),
            torch.zeros_like(x_2e, dtype=torch.float32),
        )

    lead = x_2e.shape[:-1]
    n_rows = int(x_2e.numel() // in_f)
    if a_tern is not None and b_tern is not None and a_tern.numel() > 0 and b_tern.numel() > 0:
        if int(a_tern.shape[0]) % 4 != 0:
            raise ValueError(f"a_tern scar_rank ({int(a_tern.shape[0])}) must be divisible by 4")

    if dev.type == "mps":
        if _MSL_SUPPORTED and orig_dtype in _MSL_FLOAT_DTYPES and in_f % 64 == 0:
            xf_c = _as_f32_contig(x_2e)
            xf_raw = xf_c if xf_c.ndim == 2 else xf_c.view(n_rows, in_f)
            if e_x is None:
                xf, e_x_loc, iz_x_loc = msl_scale_rows_2e(xf_raw)
                e_x_arg: Optional[torch.Tensor] = e_x_loc
            else:
                xf = xf_raw
                e_x_arg = e_x
                e_x_loc = None
                iz_x_loc = None
            x_rot_s = msl_fwht64_rademacher(xf, inverse=False)

            tau_eff, gam_eff, e_out_t, has_e_out = _prepare_scalar_and_exp_args(
                tau_s, gam_s, e_tau, e_gam, e_x_arg, dev
            )

            gam_is_zero_host = (not isinstance(gam_eff, torch.Tensor)) and (float(gam_eff) == 0.0)
            r_rank = (
                int(a_tern.shape[0])
                if (a_tern is not None and b_tern is not None and a_tern.numel() > 0 and b_tern.numel() > 0 and not gam_is_zero_host)
                else 0
            )
            lib = _get_shader_lib("e8_fused", _build_e8_fused_source)
            if r_rank > 0:
                assert a_tern is not None and b_tern is not None
                h_scar = torch.empty((n_rows, r_rank), dtype=torch.float32, device=dev)
                gx_a = (r_rank + 31) // 32
                gy_a = (n_rows + 31) // 32
                lib.ternary_a_proj_fwd_kernel(
                    xf,
                    _as_dev_dtype_contig(a_tern, dev, torch.uint8),
                    h_scar,
                    int(n_rows),
                    int(in_f),
                    int(r_rank),
                    threads=(gx_a * 32, gy_a * 8, 1),
                    group_size=(32, 8, 1),
                )
                b_tern_buf = _as_dev_dtype_contig(b_tern, dev, torch.uint8)
            else:
                h_scar = _get_dummy_buf(dev, torch.float32)
                b_tern_buf = _get_dummy_buf(dev, torch.uint8)

            r_p = int(ap_f16.shape[0]) if (ap_f16 is not None and bp_f16 is not None and ap_f16.numel() > 0 and bp_f16.numel() > 0) else 0
            if r_p > 0:
                assert ap_f16 is not None and bp_f16 is not None
                ap_c = _as_dev_dtype_contig(ap_f16, dev, torch.float16)
                ap_f32 = torch.nan_to_num(ap_c.float(), nan=0.0, posinf=0.0, neginf=0.0)
                h_fast = torch.matmul(xf, ap_f32.T).contiguous()
                bp_buf = _as_dev_dtype_contig(bp_f16, dev, torch.float16)
            else:
                h_fast = _get_dummy_buf(dev, torch.float32)
                bp_buf = _get_dummy_buf(dev, torch.float16)

            v_bits = int(vernier_bits) if (vor_packed is not None and int(vernier_bits) in (4, 8)) else 0
            if v_bits == 4 and vor_packed is not None:
                vor_u8 = _as_dev_dtype_contig(vor_packed, dev, torch.uint8)
                vor_i8 = _get_dummy_buf(dev, torch.int8)
            elif v_bits == 8 and vor_packed is not None:
                vor_u8 = _get_dummy_buf(dev, torch.uint8)
                vor_i8 = _as_dev_dtype_contig(vor_packed, dev, torch.int8)
            else:
                vor_u8 = _get_dummy_buf(dev, torch.uint8)
                vor_i8 = _get_dummy_buf(dev, torch.int8)

            tau_is_ptr = 1 if isinstance(tau_eff, torch.Tensor) else 0
            tau_const = 0.0 if isinstance(tau_eff, torch.Tensor) else float(tau_eff)
            if isinstance(tau_eff, torch.Tensor):
                te_c = _as_dev_dtype_contig(tau_eff, dev, torch.float32)
                tau_ptr = te_c if (te_c.ndim == 1 and te_c.numel() == 1) else te_c.reshape(-1)[:1]
            else:
                tau_ptr = _get_dummy_buf(dev, torch.float32)

            gam_is_ptr = 1 if isinstance(gam_eff, torch.Tensor) else 0
            gam_const = 0.0 if isinstance(gam_eff, torch.Tensor) else float(gam_eff)
            if isinstance(gam_eff, torch.Tensor):
                ge_c = _as_dev_dtype_contig(gam_eff, dev, torch.float32)
                gam_ptr = ge_c if (ge_c.ndim == 1 and ge_c.numel() == 1) else ge_c.reshape(-1)[:1]
            else:
                gam_ptr = _get_dummy_buf(dev, torch.float32)

            if e_out_t is not None and has_e_out:
                eo_buf, eo_per_row = _flatten_e_out_for_rows(e_out_t, lead, n_rows, dev)
            else:
                eo_buf = _get_dummy_buf(dev, torch.int32)
                eo_per_row = False
                has_e_out = False

            flags = tau_is_ptr | (gam_is_ptr << 1) | ((1 if has_e_out else 0) << 2) | ((1 if eo_per_row else 0) << 3)
            y_out = torch.empty((*lead, out_f), dtype=torch.float32, device=dev)
            lut_dev = _get_e8_lut_on_dev(dev, lut_e8)

            gx = (out_f + 63) // 64
            gy = (n_rows + 63) // 64
            lib.e8_vernier_ternary_b_gemm_fwd_kernel(
                x_rot_s,
                _as_dev_dtype_contig(codes_u8, dev, torch.uint8),
                lut_dev,
                b_tern_buf,
                h_scar,
                vor_u8,
                vor_i8,
                bp_buf,
                h_fast,
                tau_ptr,
                gam_ptr,
                eo_buf,
                y_out if y_out.ndim == 2 else y_out.view(n_rows, out_f),
                int(n_rows),
                int(in_f),
                int(out_f),
                int(r_rank),
                int(r_p),
                int(v_bits),
                float(v_delta),
                float(tau_const),
                float(gam_const),
                int(flags),
                threads=(gx * 64, gy * 4, 1),
                group_size=(64, 4, 1),
            )
            if iz_x_loc is not None:
                y_out = torch.where(iz_x_loc.view(*lead, 1), 0.0, y_out)
                xr_s_out = msl_scale_by_pow2(x_rot_s, e_x_loc, min_exp=-250, max_exp=250, clamp_fmax=True)
                xr_s_out = torch.where(iz_x_loc, 0.0, xr_s_out)
                xr_ret = xr_s_out if xr_s_out.shape == x_2e.shape else xr_s_out.view(*lead, in_f)
            else:
                xr_ret = x_rot_s if x_rot_s.shape == x_2e.shape else x_rot_s.view(*lead, in_f)
            return (y_out if orig_dtype == torch.float32 else y_out.to(orig_dtype)), xr_ret

    # PyTorch Reference Fallback (CPU / CUDA / unsupported shape)
    from scar_field.e8_lattice import fwht64_rademacher, rademacher_signs_det, unpack_ternary_2bit

    xf = x_2e.detach().float().reshape(n_rows, in_f)
    signs = rademacher_signs_det(in_f, dev)
    x_rot = fwht64_rademacher(xf, signs, inverse=False)
    lut_dev = _get_e8_lut_on_dev(dev, lut_e8)
    w_rot = lut_dev[codes_u8.to(device=dev, dtype=torch.long)].reshape(out_f, in_f)
    if vor_packed is not None and vernier_bits == 4:
        vp = vor_packed.to(device=dev, dtype=torch.int16)
        v_lo = (vp & 0xF) - 8
        v_hi = ((vp >> 4) & 0xF) - 8
        v_dec = torch.stack((v_lo, v_hi), dim=-1).reshape(out_f, in_f).float() * float(v_delta)
        w_rot = w_rot + v_dec
    elif vor_packed is not None and vernier_bits == 8:
        w_rot = w_rot + vor_packed.to(device=dev, dtype=torch.float32) * float(v_delta)

    tau_eff, gam_eff, e_out_t, has_e_out = _prepare_scalar_and_exp_args(tau_s, gam_s, e_tau, e_gam, e_x, dev)
    inv_sqrt_i = 1.0 / math.sqrt(float(in_f))
    y = torch.matmul(x_rot, w_rot.T) * (tau_eff * inv_sqrt_i)
    if a_tern is not None and b_tern is not None and a_tern.numel() > 0 and b_tern.numel() > 0:
        r_rank = int(a_tern.shape[0])
        a_f = unpack_ternary_2bit(a_tern.to(dev))
        b_f = unpack_ternary_2bit(b_tern.to(dev))
        y = y + torch.matmul(torch.matmul(xf, a_f.T), b_f.T) * (gam_eff / math.sqrt(float(in_f * max(1, r_rank))))
    if ap_f16 is not None and bp_f16 is not None and ap_f16.numel() > 0 and bp_f16.numel() > 0:
        ap_f = torch.where(torch.isfinite(ap_f16.to(dev).float()), ap_f16.to(dev).float(), 0.0)
        bp_f = torch.where(torch.isfinite(bp_f16.to(dev).float()), bp_f16.to(dev).float(), 0.0)
        y = y + tau_eff * torch.matmul(torch.matmul(xf, ap_f.T), bp_f.T)
    if has_e_out and e_out_t is not None:
        eo_buf, _ = _flatten_e_out_for_rows(e_out_t, lead, n_rows, dev)
        y = _scale_by_pow2_ref(y, eo_buf.reshape(-1, 1), min_exp=-375, max_exp=375)
    return y.reshape(*lead, out_f).to(orig_dtype), x_rot.reshape(*lead, in_f)


@torch.no_grad()
def msl_e8_fwht64_ternary_vernier_bwd_x(
    gy_r_s: torch.Tensor,
    codes_u8: torch.Tensor,
    a_tern: Optional[torch.Tensor],
    b_tern: Optional[torch.Tensor],
    tau_s: Union[torch.Tensor, float],
    gam_s: Union[torch.Tensor, float],
    vor_packed: Optional[torch.Tensor] = None,
    v_delta: float = 0.0,
    vernier_bits: int = 0,
    ap_f16: Optional[torch.Tensor] = None,
    bp_f16: Optional[torch.Tensor] = None,
    e_tau: Optional[torch.Tensor] = None,
    e_gam: Optional[torch.Tensor] = None,
    e_x: Optional[torch.Tensor] = None,
    lut_e8: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Fused input adjoint `(gy @ (W_e8 + W_vor)) @ FWHT64^{-1} + (gy @ B_tern) @ A_tern + (gy @ bp) @ ap`."""
    out_f = int(codes_u8.shape[0])
    in_f = int(codes_u8.shape[1]) * 8
    orig_dtype = gy_r_s.dtype
    dev = gy_r_s.device
    if gy_r_s.numel() == 0 or out_f == 0 or in_f == 0:
        return torch.zeros((*gy_r_s.shape[:-1], in_f), dtype=orig_dtype, device=dev)

    lead = gy_r_s.shape[:-1]
    n_rows = int(gy_r_s.numel() // out_f)
    if a_tern is not None and b_tern is not None and a_tern.numel() > 0 and b_tern.numel() > 0:
        if int(a_tern.shape[0]) % 4 != 0:
            raise ValueError(f"a_tern scar_rank ({int(a_tern.shape[0])}) must be divisible by 4")

    if dev.type == "mps":
        if _MSL_SUPPORTED and orig_dtype in _MSL_FLOAT_DTYPES and in_f % 64 == 0:
            gy_c = _as_f32_contig(gy_r_s)
            gy_f_raw = gy_c if gy_c.ndim == 2 else gy_c.view(n_rows, out_f)
            if e_x is None:
                gy_f, e_gy_loc, iz_gy_loc = msl_scale_rows_2e(gy_f_raw)
                e_gy_arg: Optional[torch.Tensor] = e_gy_loc
            else:
                gy_f = gy_f_raw
                e_gy_arg = e_x
                iz_gy_loc = None
            tau_eff, gam_eff, e_out_t, has_e_out = _prepare_scalar_and_exp_args(
                tau_s, gam_s, e_tau, e_gam, e_gy_arg, dev
            )
            tau_is_ptr = 1 if isinstance(tau_eff, torch.Tensor) else 0
            tau_const = 0.0 if isinstance(tau_eff, torch.Tensor) else float(tau_eff)
            if isinstance(tau_eff, torch.Tensor):
                te_c = _as_dev_dtype_contig(tau_eff, dev, torch.float32)
                tau_ptr = te_c if (te_c.ndim == 1 and te_c.numel() == 1) else te_c.reshape(-1)[:1]
            else:
                tau_ptr = _get_dummy_buf(dev, torch.float32)

            gam_is_ptr = 1 if isinstance(gam_eff, torch.Tensor) else 0
            gam_const = 0.0 if isinstance(gam_eff, torch.Tensor) else float(gam_eff)
            if isinstance(gam_eff, torch.Tensor):
                ge_c = _as_dev_dtype_contig(gam_eff, dev, torch.float32)
                gam_ptr = ge_c if (ge_c.ndim == 1 and ge_c.numel() == 1) else ge_c.reshape(-1)[:1]
            else:
                gam_ptr = _get_dummy_buf(dev, torch.float32)

            lib = _get_shader_lib("e8_fused", _build_e8_fused_source)

            gam_is_zero_host = (not isinstance(gam_eff, torch.Tensor)) and (float(gam_eff) == 0.0)
            r_rank = (
                int(a_tern.shape[0])
                if (a_tern is not None and b_tern is not None and a_tern.numel() > 0 and b_tern.numel() > 0 and not gam_is_zero_host)
                else 0
            )
            if r_rank > 0:
                assert b_tern is not None and a_tern is not None
                g_xa = torch.empty((n_rows, r_rank), dtype=torch.float32, device=dev)
                gx_b = (r_rank + 31) // 32
                gy_b = (n_rows + 31) // 32
                lib.ternary_b_t_proj_bwd_kernel(
                    gy_f,
                    _as_dev_dtype_contig(b_tern, dev, torch.uint8),
                    g_xa,
                    gam_ptr,
                    int(n_rows),
                    int(out_f),
                    int(in_f),
                    int(r_rank),
                    float(gam_const),
                    int(gam_is_ptr),
                    threads=(gx_b * 32, gy_b * 8, 1),
                    group_size=(32, 8, 1),
                )
                a_tern_buf = _as_dev_dtype_contig(a_tern, dev, torch.uint8)
            else:
                g_xa = _get_dummy_buf(dev, torch.float32)
                a_tern_buf = _get_dummy_buf(dev, torch.uint8)

            r_p = int(ap_f16.shape[0]) if (ap_f16 is not None and bp_f16 is not None and ap_f16.numel() > 0 and bp_f16.numel() > 0) else 0
            if r_p > 0:
                assert bp_f16 is not None and ap_f16 is not None
                bp_c = _as_dev_dtype_contig(bp_f16, dev, torch.float16)
                bp_f32 = torch.nan_to_num(bp_c.float(), nan=0.0, posinf=0.0, neginf=0.0)
                g_fast = torch.matmul(gy_f, bp_f32).contiguous()
                ap_buf = _as_dev_dtype_contig(ap_f16, dev, torch.float16)
            else:
                g_fast = _get_dummy_buf(dev, torch.float32)
                ap_buf = _get_dummy_buf(dev, torch.float16)

            v_bits = int(vernier_bits) if (vor_packed is not None and int(vernier_bits) in (4, 8)) else 0
            if v_bits == 4 and vor_packed is not None:
                vor_u8 = _as_dev_dtype_contig(vor_packed, dev, torch.uint8)
                vor_i8 = _get_dummy_buf(dev, torch.int8)
            elif v_bits == 8 and vor_packed is not None:
                vor_u8 = _get_dummy_buf(dev, torch.uint8)
                vor_i8 = _as_dev_dtype_contig(vor_packed, dev, torch.int8)
            else:
                vor_u8 = _get_dummy_buf(dev, torch.uint8)
                vor_i8 = _get_dummy_buf(dev, torch.int8)

            grad_xr_s = torch.empty((n_rows, in_f), dtype=torch.float32, device=dev)
            lut_dev = _get_e8_lut_on_dev(dev, lut_e8)
            gx_xr = (in_f + 63) // 64
            gy_xr = (n_rows + 63) // 64
            lib.e8_vernier_bwd_xr_fused_kernel(
                gy_f,
                _as_dev_dtype_contig(codes_u8, dev, torch.uint8),
                lut_dev,
                vor_u8,
                vor_i8,
                tau_ptr,
                grad_xr_s,
                int(n_rows),
                int(out_f),
                int(in_f),
                int(v_bits),
                float(v_delta),
                float(tau_const),
                int(tau_is_ptr),
                threads=(gx_xr * 64, gy_xr * 4, 1),
                group_size=(64, 4, 1),
            )

            if e_out_t is not None and has_e_out:
                eo_buf, eo_per_row = _flatten_e_out_for_rows(e_out_t, lead, n_rows, dev)
            else:
                eo_buf = _get_dummy_buf(dev, torch.int32)
                eo_per_row = False
                has_e_out = False

            flags = tau_is_ptr | ((1 if has_e_out else 0) << 1) | ((1 if eo_per_row else 0) << 2)
            grad_x = torch.empty((*lead, in_f), dtype=torch.float32, device=dev)
            n_blk_total = n_rows * (in_f // 64)
            lib.fwht64_inv_plus_lowrank_bwd_kernel(
                grad_xr_s,
                g_xa,
                a_tern_buf,
                g_fast,
                ap_buf,
                tau_ptr,
                eo_buf,
                grad_x if grad_x.ndim == 2 else grad_x.view(n_rows, in_f),
                int(n_rows),
                int(in_f),
                int(r_rank),
                int(r_p),
                float(tau_const),
                int(flags),
                threads=(n_blk_total * 32, 1, 1),
                group_size=(32, 1, 1),
            )
            if iz_gy_loc is not None:
                grad_x = torch.where(iz_gy_loc.view(*lead, 1), 0.0, grad_x)
            fmax = torch.finfo(orig_dtype).max
            grad_c = grad_x.clamp(-fmax, fmax)
            return grad_c if orig_dtype == torch.float32 else grad_c.to(orig_dtype)

    from scar_field.e8_lattice import fwht64_rademacher, rademacher_signs_det, unpack_ternary_2bit

    gy_f = gy_r_s.detach().float().reshape(n_rows, out_f)
    signs = rademacher_signs_det(in_f, dev)
    lut_dev = _get_e8_lut_on_dev(dev, lut_e8)
    w_rot = lut_dev[codes_u8.to(device=dev, dtype=torch.long)].reshape(out_f, in_f)
    if vor_packed is not None and vernier_bits == 4:
        vp = vor_packed.to(device=dev, dtype=torch.int16)
        v_lo = (vp & 0xF) - 8
        v_hi = ((vp >> 4) & 0xF) - 8
        v_dec = torch.stack((v_lo, v_hi), dim=-1).reshape(out_f, in_f).float() * float(v_delta)
        w_rot = w_rot + v_dec
    elif vor_packed is not None and vernier_bits == 8:
        w_rot = w_rot + vor_packed.to(device=dev, dtype=torch.float32) * float(v_delta)

    tau_eff, gam_eff, e_out_t, has_e_out = _prepare_scalar_and_exp_args(tau_s, gam_s, e_tau, e_gam, e_x, dev)
    inv_sqrt_i = 1.0 / math.sqrt(float(in_f))
    grad_xr = torch.matmul(gy_f, w_rot) * (tau_eff * inv_sqrt_i)
    grad_x = fwht64_rademacher(grad_xr, signs, inverse=True)
    if a_tern is not None and b_tern is not None and a_tern.numel() > 0 and b_tern.numel() > 0:
        r_rank = int(a_tern.shape[0])
        a_f = unpack_ternary_2bit(a_tern.to(dev))
        b_f = unpack_ternary_2bit(b_tern.to(dev))
        grad_x = grad_x + torch.matmul(torch.matmul(gy_f, b_f), a_f) * (gam_eff / math.sqrt(float(in_f * max(1, r_rank))))
    if ap_f16 is not None and bp_f16 is not None and ap_f16.numel() > 0 and bp_f16.numel() > 0:
        ap_f = torch.where(torch.isfinite(ap_f16.to(dev).float()), ap_f16.to(dev).float(), 0.0)
        bp_f = torch.where(torch.isfinite(bp_f16.to(dev).float()), bp_f16.to(dev).float(), 0.0)
        grad_x = grad_x + tau_eff * torch.matmul(torch.matmul(gy_f, bp_f), ap_f)
    if has_e_out and e_out_t is not None:
        eo_buf, _ = _flatten_e_out_for_rows(e_out_t, lead, n_rows, dev)
        grad_x = _scale_by_pow2_ref(grad_x, eo_buf.reshape(-1, 1), min_exp=-375, max_exp=375)
    fmax = torch.finfo(orig_dtype).max
    return grad_x.reshape(*lead, in_f).clamp(-fmax, fmax).to(orig_dtype)


# ---------------------------------------------------------------------------
# P2 Helpers: Tsallis-1.5 Spherical Cap & F2 Causal Boundaries / Wave Pool
# ---------------------------------------------------------------------------

@torch.no_grad()
def msl_tsallis15_cap(scores: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Zero-sort `Tsallis-1.5` spherical-cap projection returning `(probs, lambda)`."""
    if scores.ndim == 0:
        raise ValueError("scores must have at least 1 dimension")
    orig_dtype = scores.dtype
    v_dim = int(scores.shape[-1])
    if scores.numel() == 0 or v_dim == 0:
        return torch.empty_like(scores), scores.new_empty((*scores.shape[:-1], 1))

    if scores.device.type == "mps":
        if _MSL_SUPPORTED and orig_dtype in _MSL_FLOAT_DTYPES:
            zf = scores.detach().float().contiguous()
            n_rows = int(zf.numel() // v_dim)
            probs_flat = torch.empty((n_rows, v_dim), dtype=torch.float32, device=zf.device)
            lam_flat = torch.empty((n_rows, 1), dtype=torch.float32, device=zf.device)
            lib = _get_shader_lib("p2_helpers", _build_p2_helpers_source)
            if v_dim == 256:
                lib.tsallis15_cap_v256_kernel(
                    zf.reshape(n_rows, 256),
                    probs_flat,
                    lam_flat,
                    int(n_rows),
                    threads=(n_rows * 32, 1, 1),
                    group_size=(32, 1, 1),
                )
            else:
                tg = _tg_size_for_dim(v_dim)
                lib.tsallis15_cap_gen_kernel(
                    zf.reshape(n_rows, v_dim),
                    probs_flat,
                    lam_flat,
                    int(n_rows),
                    int(v_dim),
                    threads=(n_rows * tg, 1, 1),
                    group_size=(tg, 1, 1),
                )
            return probs_flat.reshape(scores.shape).to(orig_dtype), lam_flat.reshape(*scores.shape[:-1], 1).to(orig_dtype)

    if scores.device.type == "cuda":
        if _TRITON_AVAILABLE and orig_dtype in _MSL_FLOAT_DTYPES and 2 <= v_dim <= 4096:
            return tsallis15_spherical_cap_probs_fast(scores)

    zf = scores.float()
    z_max = zf.amax(dim=-1, keepdim=True)
    zs = zf - z_max
    lo = torch.full_like(z_max, -2.0)
    hi = torch.zeros_like(z_max)
    lam = lo.clone()
    for _ in range(11):
        diff = (zs - lam).clamp(min=0.0)
        f_val = 0.25 * (diff * diff).sum(dim=-1, keepdim=True) - 1.0
        lo = torch.where(f_val >= 0.0, lam, lo)
        hi = torch.where(f_val <= 0.0, lam, hi)
        df = -0.5 * diff.sum(dim=-1, keepdim=True)
        nw = lam - f_val / df.clamp(max=-1e-8)
        lam = torch.where((nw >= lo) & (nw <= hi), nw, 0.5 * (lo + hi))
    u = (0.5 * (zs - lam)).clamp(min=0.0)
    probs = u * u
    probs = probs / probs.sum(dim=-1, keepdim=True).clamp(min=1e-12)
    return probs.to(orig_dtype), (lam + z_max).to(orig_dtype)


@torch.no_grad()
def msl_f2_causal_boundaries(
    surprise: torch.Tensor,
    byte_ids: Optional[torch.Tensor] = None,
    coalesce_theta: float = 0.32,
    max_patch_bytes: int = 6,
    break_on_ctrl: bool = True,
    prior_patch_age: Optional[torch.Tensor] = None,
    hist_len: int = 0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Strictly causal `F2` pulse boundary mask returning `(is_break [B, T], final_age [B])`."""
    if surprise.numel() == 0 or surprise.shape[1] == 0:
        empty_brk = torch.zeros_like(surprise, dtype=torch.bool)
        bsz_e = int(surprise.shape[0]) if surprise.ndim >= 1 else 0
        age_e = (
            prior_patch_age.to(device=surprise.device, dtype=torch.int32).reshape(bsz_e).clone()
            if prior_patch_age is not None
            else torch.zeros(bsz_e, dtype=torch.int32, device=surprise.device)
        )
        return empty_brk, age_e

    bsz, seq_len = int(surprise.shape[0]), int(surprise.shape[1])
    max_p = max(1, int(max_patch_bytes))
    h_eff = max(0, min(seq_len, int(hist_len)))
    dev = surprise.device

    if dev.type == "mps":
        if _MSL_SUPPORTED and surprise.dtype in _MSL_FLOAT_DTYPES:
            sf = surprise.detach().float().contiguous()
            has_bytes: bool = byte_ids is not None
            ids_buf = (
                byte_ids.detach().to(device=dev, dtype=torch.int32).contiguous()
                if byte_ids is not None
                else _get_dummy_buf(dev, torch.int32)
            )
            has_prior: bool = prior_patch_age is not None
            age_buf = (
                prior_patch_age.detach().to(device=dev, dtype=torch.int32).contiguous().reshape(bsz)
                if prior_patch_age is not None
                else _get_dummy_buf(dev, torch.int32)
            )
            brk_u8 = torch.empty((bsz, seq_len), dtype=torch.uint8, device=dev)
            fin_age = torch.empty((bsz,), dtype=torch.int32, device=dev)
            flags = (1 if has_bytes else 0) | (2 if break_on_ctrl else 0) | (4 if has_prior else 0)
            tg = min(32, max(1, bsz))
            lib = _get_shader_lib("p2_helpers", _build_p2_helpers_source)
            lib.f2_causal_boundaries_kernel(
                sf,
                ids_buf,
                age_buf,
                brk_u8,
                fin_age,
                int(bsz),
                int(seq_len),
                float(coalesce_theta),
                int(max_p),
                int(h_eff),
                int(flags),
                threads=((bsz + tg - 1) // tg * tg, 1, 1),
                group_size=(tg, 1, 1),
            )
            return brk_u8.to(torch.bool), fin_age

    from scar_field.byte_shock_simplex import compute_causal_pulse_boundaries

    res = compute_causal_pulse_boundaries(
        surprise,
        byte_ids=byte_ids,
        coalesce_theta=coalesce_theta,
        max_patch_bytes=max_patch_bytes,
        break_on_ctrl=break_on_ctrl,
        prior_patch_age=prior_patch_age,
        hist_len=hist_len,
        return_final_age=True,
    )
    assert isinstance(res, tuple)
    return res


@torch.no_grad()
def msl_f2_causal_coalesce(
    hf: torch.Tensor,
    hw: torch.Tensor,
    is_break: torch.Tensor,
    max_patch_bytes: int = 6,
    decay: float = 0.85,
    pulse_mix: float = 0.35,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Fused causal bounded-window wave pool + `2^E` unit-sphere mix for `(hf, hw)` in 1 dispatch."""
    if hf.numel() == 0 or hf.shape[1] <= 1 or int(max_patch_bytes) <= 1 or float(pulse_mix) <= 0.0:
        return msl_project_rows_to_unit_sphere(hf), msl_project_rows_to_unit_sphere(hw)

    bsz, seq_len, df = int(hf.shape[0]), int(hf.shape[1]), int(hf.shape[2])
    dw = int(hw.shape[2])
    max_p = max(1, int(max_patch_bytes))
    mix = min(1.0, max(0.0, float(pulse_mix)))

    if hf.device.type == "mps":
        if _MSL_SUPPORTED and hf.dtype in _MSL_FLOAT_DTYPES and hw.dtype in _MSL_FLOAT_DTYPES:
            hff = hf.detach().float().contiguous()
            hwf = hw.detach().float().contiguous()
            brk_u8 = is_break.detach().to(device=hf.device, dtype=torch.uint8).contiguous()
            hf_out = torch.empty_like(hff)
            hw_out = torch.empty_like(hwf)
            tg = _tg_size_for_dim(max(df, dw))
            n_bt = bsz * seq_len
            lib = _get_shader_lib("p2_helpers", _build_p2_helpers_source)
            lib.f2_causal_coalesce_pair_kernel(
                hff,
                hwf,
                brk_u8,
                hf_out,
                hw_out,
                int(bsz),
                int(seq_len),
                int(df),
                int(dw),
                int(max_p),
                float(decay),
                float(mix),
                threads=(n_bt * tg, 1, 1),
                group_size=(tg, 1, 1),
            )
            return hf_out.to(hf.dtype), hw_out.to(hw.dtype)

    from scar_field.byte_shock_simplex import causal_coalesce_wave_pool

    hf_p = causal_coalesce_wave_pool(hf, is_break, max_patch_bytes=max_p, decay=decay)
    hw_p = causal_coalesce_wave_pool(hw, is_break, max_patch_bytes=max_p, decay=decay)
    return (
        msl_project_rows_to_unit_sphere((1.0 - mix) * hf + mix * hf_p).to(hf.dtype),
        msl_project_rows_to_unit_sphere((1.0 - mix) * hw + mix * hw_p).to(hw.dtype),
    )
