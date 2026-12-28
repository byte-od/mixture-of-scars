/*
 * native/src/metal/scar_codec_shaders.metal
 *
 * Sovereign Scientific ScarCodec Apple Metal Zero-Copy Kernels (Paper 1/1b):
 *   SC2DSCAR v2 encode/decode/gather/quantize, Behrens-Scharf oblique projector,
 *   SCARNDv1 3D spectral-Tucker encode/decode/project/Gram, SZR6 v2, and E8-MS.
 * Compiled independently to scar_codec.metallib with -fno-fast-math.
 */

#include "scar_metal_common.metal.inc"

using ScarMslSci2DGatherParams = ScarGpuSci2DGatherParams;
using ScarMslObliqueProjParams = ScarGpuObliqueProjParams;
using ScarMslSci2DQuantParams  = ScarGpuSci2DQuantParams;
using ScarMslNdSynthParams     = ScarGpuNdSynthParams;
using ScarMslNdProjParams      = ScarGpuNdProjParams;
using ScarMslNd3DSpike         = ScarGpuNd3DSpike;
using ScarMslZarrPatchEntryU64  = ScarGpuZarrPatchEntryU64;
using ScarMslSzr6UnpackParams   = ScarGpuSzr6UnpackParams;
using ScarMslSci2DEncPrepParams = ScarGpuSci2DEncPrepParams;
using ScarMslSci2DEncRecParams  = ScarGpuSci2DEncRecParams;
using ScarMslNdGramParams       = ScarGpuNdGramParams;
/* Exact 0-ULP FP64-equivalent bilateral unscaling of (double)v * (double)bscale * (double)rmq * (double)cmq * 2^(re+ce):
 * 24b*24b*11b = 59b exact -> 53b RNE -> *11b = 64b exact -> 53b RNE -> FP32 RNE (zero pre-rounding vs CPU/CUDA FP64!) */
inline float msl_unscale_bilateral_prod_2e_f32(
    float v,
    uint bs_raw,
    ushort rm_f16,
    int re,
    ushort cm_f16,
    int ce
) {
    int e_v = 0, e_bs = 0, e_rm = 0, e_cm = 0;
    float m_v  = msl_frexp_ieee_bits(as_type<uint>(v), e_v);
    float m_bs = msl_frexp_ieee_bits(bs_raw, e_bs);
    if (m_v == 0.0f || m_bs == 0.0f) return 0.0f;
    float rmq  = msl_sanitize_f32(msl_f16_to_f32(rm_f16));
    float cmq  = msl_sanitize_f32(msl_f16_to_f32(cm_f16));
    float m_rm = msl_frexp_ieee_bits(as_type<uint>(rmq), e_rm);
    float m_cm = msl_frexp_ieee_bits(as_type<uint>(cmq), e_cm);
    if (m_rm == 0.0f || m_cm == 0.0f) return 0.0f;
    uint bv = as_type<uint>(m_v), bbs = as_type<uint>(m_bs);
    uint brm = as_type<uint>(m_rm), bcm = as_type<uint>(m_cm);
    uint sign = (bv ^ bbs ^ brm ^ bcm) & 0x80000000u;
    ulong u_v  = ulong(0x00800000u | (bv  & 0x007FFFFFu));
    ulong u_bs = ulong(0x00800000u | (bbs & 0x007FFFFFu));
    ulong u_rm = ulong(0x00800000u | (brm & 0x007FFFFFu)) >> 13u;
    ulong u_cm = ulong(0x00800000u | (bcm & 0x007FFFFFu)) >> 13u;
    ulong p1 = u_v * u_bs * u_rm; /* 24b * 24b * 11b <= 59b exact in ulong */
    uint lz1 = uint(clz(p1));
    ulong p1_53 = scar_core_shr_rne_u64(p1 << lz1, 11u);
    int e1 = e_v + e_bs + e_rm + (5 - int(lz1));
    if (p1_53 >= (1UL << 53)) { p1_53 >>= 1u; ++e1; }
    ulong p2 = p1_53 * u_cm;      /* 53b * 11b <= 64b exact in ulong */
    uint lz2 = uint(clz(p2));
    ulong p2_53 = scar_core_shr_rne_u64(p2 << lz2, 11u);
    int E = e1 + e_cm + re + ce - int(lz2);
    if (p2_53 >= (1UL << 53)) { p2_53 >>= 1u; ++E; }
    return msl_round_u64_norm_to_f32(sign, p2_53 << 11u, E);
}
/* 64-lane cooperative threadgroup butterfly FWHT-64 (normalized: (1/8) * H_64 * x, prescale-safe at +-FLT_MAX) */
inline void msl_fwht64_tg(threadgroup float* s_buf, uint tid) {
    float orig = msl_sanitize_f32(s_buf[tid]);
    s_buf[tid] = msl_abs_f32(orig);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = 32u; stride > 0u; stride >>= 1u) {
        if (tid < stride) {
            float o = s_buf[tid + stride];
            if (o > s_buf[tid]) s_buf[tid] = o;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    bool prescale = (s_buf[0] > SCAR_FWHT64_PRESCALE_THRESH_F32);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    s_buf[tid] = prescale ? (orig * SCAR_FWHT64_PRESCALE_DOWN) : orig;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = 1u; stride < 64u; stride <<= 1u) {
        uint partner = tid ^ stride;
        float a = s_buf[tid];
        float b = s_buf[partner];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        s_buf[tid] = ((tid & stride) == 0u) ? (a + b) : (b - a);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (prescale) {
        s_buf[tid] = msl_sanitize_f32(clamp(s_buf[tid], -SCAR_FWHT64_CLAMP_PRE8_F32, SCAR_FWHT64_CLAMP_PRE8_F32) * SCAR_FWHT64_PRESCALE_UP);
    } else {
        s_buf[tid] *= SCAR_FWHT64_NORM_SCALE;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}
inline ulong msl_popcnt_lookup(
    device const uchar* base,
    uint sec_off,
    uint dir_words,
    uint active_cnt,
    uint blk
) {
    if (sec_off == 0u || active_cnt == 0u) return 0UL;
    device const ulong* dir = (device const ulong*)(base + sec_off + 8u);
    device const ulong* words = dir + dir_words;
    device const uint*  pref = (device const uint*)(words + active_cnt);
    uint w = blk >> 6;
    if (w >= dir_words) return 0UL;
    ulong slot = 0UL;
    if (!scar_core_popcnt_dir_slot_u64(dir[w], pref[w], blk & 63u, active_cnt, &slot)) return 0UL;
    return words[slot];
}
/* Single-source double-float fused multiply-add: acc + a * (b_hi + b_lo) */
inline float2 msl_dd_fma_f32(float2 acc, float a, float b_hi, float b_lo) {
    float2 p_hi = msl_two_prod(a, b_hi);
    float  p_lo = msl_sanitize_f32(a * b_lo);
    return msl_dd_add(acc, msl_dd_add(p_hi, float2(p_lo, 0.0f)));
}
/* Strict double-float less-than comparator: a < b */
inline bool msl_dd_lt(float2 a, float2 b) {
    return (a.x < b.x) || (a.x == b.x && a.y < b.y);
}

/* ============================================================================
 * 13. Sovereign Scientific ScarCodec AOT Kernels (MIG-02 / MIG-06 / CHG-05):
 *     - scar_metal_sci2d_gather_kernel: Single-source SC2DSCAR v2 O(1) gather
 *       (unit lattice codeword -> FWHT-64 * 0.125 * signs64 -> post-butterfly
 *       bscale with 2^{-10}/2^{+10} split above 1e35f, bilateral Ruiz 2^E,
 *       per-rank 2-bit ternary scar, Gate G0 sentinel -1.0f, POPCNT & CSR spikes)
 *     - scar_metal_oblique_proj_apply_kernel: 2-pass in-place-safe O(dim*R)
 *       Behrens-Scharf / GoldenSlice oblique projector with per-frame 2^E
 *       equilibration and double-float (48-bit) compensated summation.
 * ============================================================================ */

/* Single-source FTZ-immune (v_lat * bscale) -> normalized (mantissa, exp2) split for Metal Sci2D decode & enc_rec_bits */
inline void msl_sci2d_frexp_prod_f32(float v_lat, uint bs_raw, thread float& out_m, thread int& out_e) {
    out_m = 0.0f;
    out_e = 0;
    int e_v = 0, e_bs = 0;
    float m_v = msl_frexp_ieee_bits(as_type<uint>(v_lat), e_v);
    float m_bs = msl_frexp_ieee_bits(bs_raw, e_bs);
    if (m_v != 0.0f && m_bs != 0.0f) {
        float p_lat = m_v * m_bs;
        int e_p = 0;
        out_m = msl_frexp_ieee_bits(as_type<uint>(p_lat), e_p);
        out_e = e_v + e_bs + e_p;
    }
}

/* Single-source SC2DSCAR v2 Block-64 decode core (shared by gather & full-matrix decode) */
inline void msl_sci2d_decode_one_block64(
    device const uchar* blob,
    device const float* e8_lut,
    device const float* d4_lut_default,
    device const float* signs64,
    constant ScarMslSci2DGatherParams& P,
    uint r,
    uint cb,
    uint tid,
    threadgroup float* s_buf,
    thread uint& out_u32,
    thread uint& out_valid
) {
    uint c0 = cb << 6;
    uint rem = P.cols - c0;
    uint valid = (rem >= 64u) ? 64u : rem;
    out_valid = valid;

    if ((P.subflags2d & SCAR_SCI2D_SUBFLAG_RAW_BYPASS) != 0u) {
        if (tid < valid) {
            device const uint* raw_u = (device const uint*)(blob + P.codes_offset);
            out_u32 = raw_u[ulong(r) * ulong(P.cols) + ulong(c0 + tid)];
        } else {
            out_u32 = 0u;
        }
        return;
    }

    uint blk = r * P.blocks_per_row + cb;
    device const float* scales = (device const float*)(blob + P.scales_offset);
    /* Classify bscale via raw IEEE-754 bits to avoid Apple Silicon GPU hardware FTZ on subnormals */
    uint bs_raw = ((device const uint*)(blob + P.scales_offset))[blk];
    uint bs_exp = (bs_raw >> 23) & 0xFFu;
    uint bs_mag = bs_raw & 0x7FFFFFFFu;
    bool bs_finite = (bs_exp < 0xFFu);
    bool bs_is_neg = bs_finite && ((bs_raw & 0x80000000u) != 0u) && (bs_mag != 0u);
    bool bs_is_pos = (scar_core_f32_bits_is_pos_finite(bs_raw) != 0);
    ushort mu_h = ((P.subflags2d & SCAR_SCI2D_SUBFLAG_BLOCK_MEAN_F16) != 0u && P.block_means_offset != 0u)
                      ? ((device const ushort*)(blob + P.block_means_offset))[blk]
                      : ushort(0u);
    bool mu_nz = (scar_core_f16_is_finite_nonzero(uint(mu_h)) != 0);
    ulong zm = ((P.subflags2d & SCAR_SCI2D_SUBFLAG_POPCNT_ZMASK) != 0u)
                   ? msl_popcnt_lookup(blob, P.zmask_offset, P.dir_words, P.zmask_active_cnt, blk)
                   : 0UL;
    ulong nzm = ((P.subflags2d & SCAR_SCI2D_SUBFLAG_NEG_ZERO_MASK) != 0u)
                    ? msl_popcnt_lookup(blob, P.nzero_offset, P.dir_words, P.nzero_active_cnt, blk)
                    : 0UL;
    ulong nm = ((P.subflags2d & SCAR_SCI2D_SUBFLAG_POPCNT_NANMASK) != 0u)
                   ? msl_popcnt_lookup(blob, P.nan_offset, P.dir_words, P.nan_active_cnt, blk)
                   : 0UL;

    threadgroup uint* s_u32 = (threadgroup uint*)s_buf;

    /* Gate G0 fast path ONLY for negative sentinel (-1.0f) or (bscale == 0.0f && scar_rank == 0 && !mu_nz) */
    if (bs_is_neg || (!bs_is_pos && P.scar_rank == 0u && !mu_nz)) {
        uint g0_bits = 0u;
        if (tid < valid) {
            if (((nm >> tid) & 1UL) != 0UL) {
                g0_bits = SCAR_IEEE_F32_QNAN_BITS;
            } else if (((nzm >> tid) & 1UL) != 0UL) {
                g0_bits = SCAR_IEEE_F32_NEG_ZERO_BITS;
            }
        }
        s_u32[tid] = g0_bits;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    } else {
        /* CHG-05: Load UNIT lattice codeword first, run FWHT-64 * 0.125 * signs64,
         * and combine lattice + scar in unified IEEE-754 (mantissa, exp2) space
         * (100% immune to Apple Silicon GPU FTZ on subnormal bscale/gamma & overflow > 1e35f). */
        float cw = 0.0f;
        if (bs_is_pos) {
            if (P.codec_mode == SCAR_SCI2D_CODEC_GOSSET_E8) {
                uint oct = tid >> 3;
                uint lane = tid & 7u;
                uchar code = blob[P.codes_offset + ulong(blk) * 8UL + oct];
                cw = e8_lut[uint(code) * 8u + lane];
            } else {
                device const float* d4 = ((P.subflags2d & SCAR_SCI2D_SUBFLAG_ADAPTIVE_D4) != 0u)
                                             ? (scales + P.num_blocks)
                                             : d4_lut_default;
                uint tet = tid >> 2;
                uint lane = tid & 3u;
                uchar code = blob[P.codes_offset + ulong(blk) * 16UL + tet];
                cw = msl_sanitize_f32(d4[uint(code) * 4u + lane]);
            }
        }
        s_buf[tid] = cw;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float v_lat = 0.0f;
        float lat_m = 0.0f;
        int lat_e = 0;
        if (bs_is_pos) {
            msl_fwht64_tg(s_buf, tid);
            v_lat = s_buf[tid] * signs64[tid];
            if (P.scar_rank > 0u || mu_nz) {
                msl_sci2d_frexp_prod_f32(v_lat, bs_raw, lat_m, lat_e);
            }
        }

        uint out_bits = 0u;
        if (tid < valid) {
            if (((nm >> tid) & 1UL) != 0UL) {
                out_bits = SCAR_IEEE_F32_QNAN_BITS;
            } else if (((zm >> tid) & 1UL) != 0UL) {
                out_bits = (((nzm >> tid) & 1UL) != 0UL) ? SCAR_IEEE_F32_NEG_ZERO_BITS : 0u;
            } else {
                device const uchar* p_deq = blob + P.deq_offset;
                device const ushort* row_m = (device const ushort*)p_deq;
                device const short*  row_e = (device const short*)(p_deq + ulong(P.rows) * 2UL);
                device const ushort* col_m = (device const ushort*)(p_deq + ulong(P.rows) * 4UL);
                device const short*  col_e = (device const short*)(p_deq + ulong(P.rows) * 4UL + ulong(P.cols) * 2UL);
                uint c = c0 + tid;
                if (P.scar_rank == 0u && !mu_nz) {
                    float out_v = bs_is_pos
                        ? msl_unscale_bilateral_prod_2e_f32(v_lat, bs_raw, row_m[r], int(row_e[r]), col_m[c], int(col_e[c]))
                        : 0.0f;
                    out_bits = as_type<uint>(out_v);
                } else {
                    float sc_m = 0.0f;
                    int sc_e = 0;
                    if (P.scar_rank > 0u) {
                        device const uint* gammas_u = (device const uint*)(blob + P.gamma_offset);
                        uint ta_rb = scar_core_ternary_row_bytes(P.cols);
                        uint tb_rb = scar_core_ternary_row_bytes(P.scar_rank);
                        device const uchar* tb_row = blob + P.tb_offset + ulong(r) * ulong(tb_rb);
                        for (uint k = 0u; k < P.scar_rank; ++k) {
                            float bv = msl_unpack_ternary_elem(tb_row, ulong(k));
                            if (bv == 0.0f) continue;
                            device const uchar* ta_row = blob + P.ta_offset + ulong(k) * ulong(ta_rb);
                            float av = msl_unpack_ternary_elem(ta_row, ulong(c));
                            if (av == 0.0f) continue;
                            int e_g = 0;
                            float m_g = msl_frexp_ieee_bits(gammas_u[k], e_g);
                            if (m_g != 0.0f) {
                                msl_add_scaled_2e_f32(sc_m, sc_e, (bv * av) * m_g, e_g, sc_m, sc_e);
                            }
                        }
                    }
                    if (mu_nz) {
                        float mu_f = scar_core_f16_bits_to_f32(uint(mu_h));
                        int mu_e = 0;
                        float mu_m = msl_frexp_ieee_bits(as_type<uint>(mu_f), mu_e);
                        if (mu_m != 0.0f) {
                            msl_add_scaled_2e_f32(sc_m, sc_e, mu_m, mu_e, sc_m, sc_e);
                        }
                    }
                    float eq_m = 0.0f;
                    int eq_e = 0;
                    msl_add_scaled_2e_f32(sc_m, sc_e, lat_m, lat_e, eq_m, eq_e);
                    float out_v = msl_unscale_bilateral_2e_f32(eq_m, row_m[r], int(row_e[r]) + eq_e, col_m[c], int(col_e[c]));
                    out_bits = as_type<uint>(out_v);
                }
            }
        }
        s_u32[tid] = out_bits;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if ((P.subflags2d & SCAR_SCI2D_SUBFLAG_ROW_SPIKE_CSR) != 0u && P.num_spikes > 0u && tid < valid) {
        device const uint* row_offs = (device const uint*)(blob + P.spikes_offset);
        ulong offs_aligned = scar_core_align64_u64((ulong(P.rows) + 1UL) * 4UL);
        device const uint* sp_u32 = (device const uint*)(blob + P.spikes_offset + offs_aligned);
        uint lo = row_offs[r];
        uint hi = row_offs[r + 1u];
        uint target_c = c0 + tid;
        while (lo < hi) {
            uint mid = lo + ((hi - lo) >> 1);
            if (sp_u32[ulong(mid) * 2UL] < target_c) lo = mid + 1u;
            else hi = mid;
        }
        if (lo < row_offs[r + 1u] && sp_u32[ulong(lo) * 2UL] == target_c) {
            s_u32[tid] = sp_u32[ulong(lo) * 2UL + 1UL];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    out_u32 = (tid < valid) ? s_u32[tid] : 0u;
}

kernel void scar_metal_sci2d_gather_kernel(
    device const uchar* blob            [[buffer(0)]],
    device const float* e8_lut          [[buffer(1)]],
    device const float* d4_lut_default  [[buffer(2)]],
    device const float* signs64         [[buffer(3)]],
    device const uint*  row_indices     [[buffer(4)]],
    device const uint*  col_blk_indices [[buffer(5)]],
    device float*       out_blocks64    [[buffer(6)]],
    constant ScarMslSci2DGatherParams& P [[buffer(7)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]]
) {
    if (tg_id >= P.num_queries || tid >= 64u) return;
    threadgroup float s_buf[64];

    uint r = row_indices[tg_id];
    uint cb = col_blk_indices[tg_id];
    device uint* out_u = (device uint*)(out_blocks64 + ulong(tg_id) * 64UL);
    if (r >= P.rows || cb >= P.blocks_per_row) {
        out_u[tid] = 0u;
        return;
    }

    uint out_u32 = 0u;
    uint valid = 0u;
    msl_sci2d_decode_one_block64(blob, e8_lut, d4_lut_default, signs64, P, r, cb, tid, s_buf, out_u32, valid);
    out_u[tid] = (tid < valid) ? out_u32 : 0u;
}

kernel void scar_metal_sci2d_decode_kernel(
    device const uchar* blob            [[buffer(0)]],
    device const float* e8_lut          [[buffer(1)]],
    device const float* d4_lut_default  [[buffer(2)]],
    device const float* signs64         [[buffer(3)]],
    device float*       out_mat         [[buffer(4)]],
    constant ScarMslSci2DGatherParams& P [[buffer(5)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]]
) {
    if (tg_id >= P.num_blocks || tid >= 64u) return;
    threadgroup float s_buf[64];

    uint r = tg_id / P.blocks_per_row;
    uint cb = tg_id - r * P.blocks_per_row;
    if (r >= P.rows || cb >= P.blocks_per_row) return;

    uint out_u32 = 0u;
    uint valid = 0u;
    msl_sci2d_decode_one_block64(blob, e8_lut, d4_lut_default, signs64, P, r, cb, tid, s_buf, out_u32, valid);
    if (tid < valid) {
        ((device uint*)out_mat)[ulong(r) * ulong(P.cols) + ulong((cb << 6) + tid)] = out_u32;
    }
}

/* Template-specialized LUT SRAM for persistent grid-stride Block-64 quantizer (0 dead SRAM in E8, 1x D4 load/TG) */
template <bool UseE8> struct MslQuantLutSmem;
template <> struct MslQuantLutSmem<true> {
    half  e8_h[256][8]; /* 4 KiB 0-ULP exact Gosset E8 LUT */
    float d4[1][4];
    float d4_hn2[1];
};
template <> struct MslQuantLutSmem<false> {
    half  e8_h[1][8];
    float d4[256][4];   /* 4 KiB D4 VQ4 LUT staged ONCE per persistent TG */
    float d4_hn2[256];  /* 1 KiB */
};

/* Single-pass E8 O(8) Conway-Sloane / Cooperative 64-thread D4 VQ4 candidate evaluator (48-bit DD) */
template <bool UseE8>
inline float2 msl_sci2d_quant_eval_cand64(
    threadgroup const float*                 s_z,
    threadgroup const MslQuantLutSmem<UseE8>& s_lut,
    uint                                     d4_max_u,
    uint                                     d4_min_nz_u,
    float                                    sc_try,
    int                                      sc_try_exp,
    uint                                     tid,
    threadgroup uchar*                       s_cand_c,
    threadgroup float*                       s_cand_u,
    threadgroup float*                       s_red,
    threadgroup uint*                        s_ured,
    thread float&                            out_sc_eq,
    thread int&                              out_sc_exp
) {
    float inv_sc = scar_core_quant_safe_inv_scale_f32(sc_try);

    if (UseE8) {
        if (tid < 8u) {
            float v8[8];
            uint base8 = tid << 3;
            for (uint d = 0u; d < 8u; ++d) {
                v8[d] = msl_sanitize_f32(s_z[base8 + d] * inv_sc);
            }
            s_cand_c[tid] = scar_core_conway_sloane_encode_vec8(v8);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint code = uint(s_cand_c[tid >> 3]);
        s_cand_u[tid] = float(s_lut.e8_h[code][tid & 7u]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    } else {
        /* 16 tetrads x 4 threads/tetrad x 64 LUT entries/thread + 2-step simd_shuffle_xor quad reduce */
        uint tet  = tid >> 2;
        uint lane = tid & 3u;
        uint base4 = tet << 2;
        float v0 = msl_sanitize_f32(s_z[base4 + 0u] * inv_sc);
        float v1 = msl_sanitize_f32(s_z[base4 + 1u] * inv_sc);
        float v2 = msl_sanitize_f32(s_z[base4 + 2u] * inv_sc);
        float v3 = msl_sanitize_f32(s_z[base4 + 3u] * inv_sc);
        uint amax_v4_u = max(
            max(as_type<uint>(v0) & 0x7FFFFFFFu, as_type<uint>(v1) & 0x7FFFFFFFu),
            max(as_type<uint>(v2) & 0x7FFFFFFFu, as_type<uint>(v3) & 0x7FFFFFFFu)
        );
        const uint kHiBits = as_type<uint>(SCAR_QUANT_D4_AMAX_F64_THRESH_F32);
        const uint kLoBits = as_type<uint>(SCAR_QUANT_D4_AMIN_F64_THRESH_F32);
        int   best_exp  = -1000000000;
        float best_mant = 0.0f;
        uint  best_c    = 0u;
        if (amax_v4_u != 0u && d4_max_u != 0u) {
            uint c_start = lane << 6;
            uint c_end   = c_start + 64u;
            bool d4_fast = (sc_try_exp == 0) &&
                           (d4_max_u <= kHiBits) && (d4_min_nz_u >= kLoBits) &&
                           (amax_v4_u <= kHiBits) && (amax_v4_u >= kLoBits);
            if (d4_fast) {
                float best_s = 0.0f;
                for (uint c = c_start; c < c_end; ++c) {
                    if (c == 0u) continue;
                    float sc = ((v0 * s_lut.d4[c][0] + v2 * s_lut.d4[c][2])
                              + (v1 * s_lut.d4[c][1] + v3 * s_lut.d4[c][3]))
                              - s_lut.d4_hn2[c];
                    if (sc > best_s) {
                        best_s = sc;
                        best_c = c;
                    }
                }
                if (best_s > 0.0f) {
                    best_mant = msl_frexp_ieee_bits(as_type<uint>(best_s), best_exp);
                }
            } else {
                /* Exact 2^E exponent-mantissa Voronoi search: 100% FTZ-immune & overflow-free
                 * across the entire [2^-149, FLT_MAX] x [2^-149, FLT_MAX] range, including
                 * mixed-scale custom LUTs and subnormal Pass-2 scales (sc_try_exp != 0). */
                int e_v_raw = 0;
                (void)msl_frexp_ieee_bits(amax_v4_u, e_v_raw);
                int e_v_eff = e_v_raw - sc_try_exp;
                float sv0 = msl_ldexp_2e_ftz_safe(v0, -e_v_raw);
                float sv1 = msl_ldexp_2e_ftz_safe(v1, -e_v_raw);
                float sv2 = msl_ldexp_2e_ftz_safe(v2, -e_v_raw);
                float sv3 = msl_ldexp_2e_ftz_safe(v3, -e_v_raw);
                for (uint c = c_start; c < c_end; ++c) {
                    if (c == 0u) continue;
                    float u0 = s_lut.d4[c][0], u1 = s_lut.d4[c][1], u2 = s_lut.d4[c][2], u3 = s_lut.d4[c][3];
                    uint umax_u = max(
                        max(as_type<uint>(u0) & 0x7FFFFFFFu, as_type<uint>(u1) & 0x7FFFFFFFu),
                        max(as_type<uint>(u2) & 0x7FFFFFFFu, as_type<uint>(u3) & 0x7FFFFFFFu)
                    );
                    if (umax_u == 0u) continue;
                    int e_u_c = 0;
                    (void)msl_frexp_ieee_bits(umax_u, e_u_c);
                    int de = e_u_c - e_v_eff;
                    if (de >= 3) continue;
                    float su0 = msl_ldexp_2e_ftz_safe(u0, -e_u_c);
                    float su1 = msl_ldexp_2e_ftz_safe(u1, -e_u_c);
                    float su2 = msl_ldexp_2e_ftz_safe(u2, -e_u_c);
                    float su3 = msl_ldexp_2e_ftz_safe(u3, -e_u_c);
                    float dot_su = (sv0 * su0 + sv2 * su2) + (sv1 * su1 + sv3 * su3);
                    if (dot_su <= 0.0f) continue;
                    float n2_su = (su0 * su0 + su2 * su2) + (su1 * su1 + su3 * su3);
                    float inner = 0.0f;
                    int inner_exp_off = de;
                    if (de >= -96) {
                        inner = dot_su - 0.5f * msl_pow2_exact_f32(de) * n2_su;
                    } else {
                        int e_d = 0;
                        (void)msl_frexp_ieee_bits(as_type<uint>(dot_su), e_d);
                        if (e_d - de >= 30) {
                            inner = dot_su;
                        } else {
                            inner = msl_ldexp_2e_ftz_safe(dot_su, -de) - 0.5f * n2_su;
                            inner_exp_off = 2 * de;
                        }
                    }
                    if (inner <= 0.0f) continue;
                    int e_in = 0;
                    float m_in = msl_frexp_ieee_bits(as_type<uint>(inner), e_in);
                    int sc_exp = inner_exp_off + e_in;
                    if (sc_exp > best_exp || (sc_exp == best_exp && m_in > best_mant)) {
                        best_exp  = sc_exp;
                        best_mant = m_in;
                        best_c    = c;
                    }
                }
            }
        }
        int   oe1 = simd_shuffle_xor(best_exp, ushort(1));
        float om1 = simd_shuffle_xor(best_mant, ushort(1));
        uint  oc1 = simd_shuffle_xor(best_c, ushort(1));
        if (oe1 > best_exp || (oe1 == best_exp && (om1 > best_mant || (om1 == best_mant && oc1 < best_c)))) {
            best_exp = oe1; best_mant = om1; best_c = oc1;
        }
        int   oe2 = simd_shuffle_xor(best_exp, ushort(2));
        float om2 = simd_shuffle_xor(best_mant, ushort(2));
        uint  oc2 = simd_shuffle_xor(best_c, ushort(2));
        if (oe2 > best_exp || (oe2 == best_exp && (om2 > best_mant || (om2 == best_mant && oc2 < best_c)))) {
            best_exp = oe2; best_mant = om2; best_c = oc2;
        }
        if (lane == 0u) s_cand_c[tet] = uchar(best_c);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint code = uint(s_cand_c[tet]);
        s_cand_u[tid] = s_lut.d4[code][lane];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    float zi = s_z[tid];
    float ui = s_cand_u[tid];
    float ui_s = ui;
    int e_u = 0;
    if (!UseE8) {
        const uint kHiBits = as_type<uint>(SCAR_QUANT_D4_AMAX_F64_THRESH_F32);
        const uint kLoBits = as_type<uint>(SCAR_QUANT_D4_AMIN_F64_THRESH_F32);
        uint u_amax_u = msl_tg_reduce_max_uint(as_type<uint>(ui) & 0x7FFFFFFFu, s_ured, tid, 64u);
        if (u_amax_u == 0u) {
            out_sc_eq = 0.0f;
            out_sc_exp = 0;
            return msl_tg_reduce_sum_dd(msl_two_prod(zi, zi), s_red, tid, 64u);
        }
        if (u_amax_u > kHiBits || u_amax_u < kLoBits) {
            float us1 = 1.0f, us2 = 1.0f, uis1 = 1.0f, uis2 = 1.0f;
            int u_iz = 0;
            msl_pow2_scales_from_amax_bits_2e(u_amax_u, us1, us2, uis1, uis2, e_u, u_iz);
            ui_s = (u_iz == 0) ? msl_scale_2e_ftz_safe(ui, us1, us2, -e_u) : 0.0f;
        }
    }
    float2 dot_zu_dd = msl_tg_reduce_sum_dd(msl_two_prod(zi, ui_s), s_red, tid, 64u);
    float2 dot_uu_dd = msl_tg_reduce_sum_dd(msl_two_prod(ui_s, ui_s), s_red, tid, 64u);
    float dot_zu = dot_zu_dd.x + dot_zu_dd.y;
    float dot_uu = dot_uu_dd.x + dot_uu_dd.y;
    float sc_eq = (dot_uu > 0.0f && dot_zu > 0.0f) ? msl_sanitize_f32(dot_zu / dot_uu) : 0.0f;
    out_sc_eq = sc_eq;
    out_sc_exp = -e_u;

    float2 prod_dd = msl_two_prod(sc_eq, ui_s);
    float2 diff_dd = msl_dd_add(float2(zi, 0.0f), float2(-prod_dd.x, -prod_dd.y));
    float di = msl_sanitize_f32(diff_dd.x + diff_dd.y);
    return msl_tg_reduce_sum_dd(msl_two_prod(di, di), s_red, tid, 64u);
}

inline void msl_sci2d_quant_write_zero_blk(
    uint blk_id,
    uint tid,
    uint code_bytes,
    uint scale_bits,
    device uchar* out_codes,
    device float* out_scales,
    device float* out_rec,
    uint has_out_rec
) {
    if (tid == 0u) ((device uint*)out_scales)[blk_id] = scale_bits;
    if (tid < code_bytes) out_codes[ulong(blk_id) * ulong(code_bytes) + tid] = 0u;
    if (has_out_rec != 0u) ((device uint*)out_rec)[ulong(blk_id) * 64UL + tid] = 0u;
}

template <bool UseE8> struct MslQuantSmem {
    float                  s_z[64];
    float                  s_work[64];
    float                  s_best_u[64];
    float                  s_cand_u[64];
    float                  s_red[64];
    uint                   s_ured[4];
    uchar                  s_best_c[16];
    uchar                  s_cand_c[16];
    MslQuantLutSmem<UseE8> s_lut;
};

/* Single-source persistent grid-stride Block-64 GPU Quantizer (stage LUT ONCE per TG!) */
template <bool UseE8>
inline void msl_sci2d_quantize_blocks_impl(
    device const float*               blocks64_in,
    device const float*               e8_lut,
    device const float*               d4_lut,
    device const float*               signs64,
    device uchar*                     out_codes,
    device float*                     out_scales,
    device float*                     out_rec,
    constant ScarMslSci2DQuantParams& P,
    threadgroup MslQuantSmem<UseE8>&  sm,
    uint tg_pos,
    uint num_tgs,
    uint tid
) {
    if (tid >= 64u) return;

    const uint code_bytes = UseE8 ? 8u : 16u;
    const float sg = (P.has_signs64 != 0u) ? msl_sanitize_f32(signs64[tid]) : 1.0f;

    /* Stage LUT ONCE per persistent threadgroup (eliminates 99%+ redundant global LUT traffic!) */
    uint d4_max_u = 0u;
    uint d4_min_nz_u = 0x7FFFFFFFu;
    if (UseE8) {
        for (uint k = 0u; k < 4u; ++k) {
            uint c = tid + (k << 6);
            for (uint d = 0u; d < 8u; ++d) {
                sm.s_lut.e8_h[c][d] = half(e8_lut[c * 8u + d]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    } else {
        uint loc_max_u = 0u;
        uint loc_min_nz_u = 0x7FFFFFFFu;
        const uint kHiBits = as_type<uint>(SCAR_QUANT_D4_AMAX_F64_THRESH_F32);
        const uint kLoBits = as_type<uint>(SCAR_QUANT_D4_AMIN_F64_THRESH_F32);
        for (uint k = 0u; k < 4u; ++k) {
            uint c = tid + (k << 6);
            if (c == 0u) {
                sm.s_lut.d4[0][0] = 0.0f; sm.s_lut.d4[0][1] = 0.0f; sm.s_lut.d4[0][2] = 0.0f; sm.s_lut.d4[0][3] = 0.0f;
                sm.s_lut.d4_hn2[0] = 0.0f;
            } else {
                float u0 = msl_sanitize_f32(d4_lut[c * 4u + 0u]);
                float u1 = msl_sanitize_f32(d4_lut[c * 4u + 1u]);
                float u2 = msl_sanitize_f32(d4_lut[c * 4u + 2u]);
                float u3 = msl_sanitize_f32(d4_lut[c * 4u + 3u]);
                sm.s_lut.d4[c][0] = u0; sm.s_lut.d4[c][1] = u1; sm.s_lut.d4[c][2] = u2; sm.s_lut.d4[c][3] = u3;
                uint b0 = as_type<uint>(u0) & 0x7FFFFFFFu;
                uint b1 = as_type<uint>(u1) & 0x7FFFFFFFu;
                uint b2 = as_type<uint>(u2) & 0x7FFFFFFFu;
                uint b3 = as_type<uint>(u3) & 0x7FFFFFFFu;
                uint am_u = max(max(b0, b1), max(b2, b3));
                if (am_u > loc_max_u) loc_max_u = am_u;
                if (b0 != 0u && b0 < loc_min_nz_u) loc_min_nz_u = b0;
                if (b1 != 0u && b1 < loc_min_nz_u) loc_min_nz_u = b1;
                if (b2 != 0u && b2 < loc_min_nz_u) loc_min_nz_u = b2;
                if (b3 != 0u && b3 < loc_min_nz_u) loc_min_nz_u = b3;
                sm.s_lut.d4_hn2[c] = (am_u <= kHiBits && am_u >= kLoBits)
                                         ? (0.5f * ((u0 * u0 + u2 * u2) + (u1 * u1 + u3 * u3)))
                                         : 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        d4_max_u    = msl_tg_reduce_max_uint(loc_max_u, sm.s_ured, tid, 64u);
        d4_min_nz_u = msl_tg_reduce_min_uint(loc_min_nz_u, sm.s_ured, tid, 64u);
    }

    for (uint blk = tg_pos; blk < P.num_blocks; blk += num_tgs) {
        float xi = msl_sanitize_f32(blocks64_in[ulong(blk) * 64UL + tid]);
        uint max_in_u = msl_tg_reduce_max_uint(as_type<uint>(xi) & 0x7FFFFFFFu, sm.s_ured, tid, 64u);
        float bs1 = 1.0f, bs2 = 1.0f, binv1 = 1.0f, binv2 = 1.0f;
        int be_exp = 0, bis_z = 0;
        msl_pow2_scales_from_amax_bits_2e(max_in_u, bs1, bs2, binv1, binv2, be_exp, bis_z);
        if (bis_z != 0) {
            uint z_bits = (P.emit_g0_mask != 0u) ? as_type<uint>(SCAR_SCI2D_G0_SCALE_SENTINEL) : 0u;
            msl_sci2d_quant_write_zero_blk(blk, tid, code_bytes, z_bits, out_codes, out_scales, out_rec, P.has_out_rec);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            continue;
        }
        xi = msl_scale_2e_ftz_safe(xi, bs1, bs2, -be_exp);

        sm.s_work[tid] = xi * sg;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        msl_fwht64_tg(sm.s_work, tid);
        float zi = msl_sanitize_f32(sm.s_work[tid]);
        sm.s_z[tid] = zi;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float2 sum_sq_dd = msl_tg_reduce_sum_dd(msl_two_prod(zi, zi), sm.s_red, tid, 64u);
        float sum_sq = max(0.0f, sum_sq_dd.x + sum_sq_dd.y);
        float rms = sqrt(sum_sq * (1.0f / 64.0f));
        float max_z = msl_tg_reduce_max(msl_abs_f32(zi), sm.s_red, tid, 64u);

        float cands[3] = { 1.0f, 0.0f, 0.0f };
        uint n_stages = 1u;
        if (P.biorthogonal != 0u) {
            scar_core_quant_build_cands3(UseE8 ? 1 : 0, rms, max_z, cands);
            n_stages = 4u;
        } else {
            cands[0] = scar_core_quant_init_scale_f32(UseE8 ? 1 : 0, int(P.init_by_rms != 0u), rms, max_z);
        }
        float  best_sc     = 0.0f;
        int    best_sc_exp = 0;
        float2 best_err    = float2(SCAR_FLT_MAX_F32, SCAR_FLT_MAX_F32);
        for (uint st = 0u; st < n_stages; ++st) {
            float try_sc  = (st < 3u) ? cands[st] : best_sc;
            int   try_exp = (st < 3u) ? 0         : best_sc_exp;
            if (st > 0u && (!(try_sc > SCAR_QUANT_SCALE_MIN_F32) || !scar_core_isfinite_f32(try_sc))) {
                continue;
            }
            float sc_t = 0.0f;
            int sc_exp_t = 0;
            float2 err_t = msl_sci2d_quant_eval_cand64<UseE8>(
                sm.s_z, sm.s_lut, d4_max_u, d4_min_nz_u, try_sc, try_exp,
                tid, sm.s_cand_c, sm.s_cand_u, sm.s_red, sm.s_ured, sc_t, sc_exp_t
            );
            if (st == 0u || msl_dd_lt(err_t, best_err)) {
                best_err = err_t;
                best_sc = sc_t;
                best_sc_exp = sc_exp_t;
                sm.s_best_u[tid] = sm.s_cand_u[tid];
                if (tid < code_bytes) sm.s_best_c[tid] = sm.s_cand_c[tid];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        int tot_e = be_exp + best_sc_exp;
        float sc_opt = (best_sc > 0.0f && scar_core_isfinite_f32(best_sc))
                           ? msl_ldexp_2e_ftz_safe(best_sc, tot_e)
                           : 0.0f;
        uint sc_u = as_type<uint>(sc_opt);
        bool sc_pos = (scar_core_f32_bits_is_pos_finite(sc_u) != 0);
        if (!sc_pos) {
            msl_sci2d_quant_write_zero_blk(blk, tid, code_bytes, 0u, out_codes, out_scales, out_rec, P.has_out_rec);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            continue;
        }

        if (tid == 0u) ((device uint*)out_scales)[blk] = sc_u;
        if (tid < code_bytes) out_codes[ulong(blk) * ulong(code_bytes) + tid] = sm.s_best_c[tid];

        if (P.has_out_rec != 0u) {
            float u_best = sm.s_best_u[tid];
            uint u_rec_amax_u = msl_tg_reduce_max_uint(as_type<uint>(u_best) & 0x7FFFFFFFu, sm.s_ured, tid, 64u);
            if (u_rec_amax_u == 0u) {
                ((device uint*)out_rec)[ulong(blk) * 64UL + tid] = 0u;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                continue;
            }
            float urs1 = 1.0f, urs2 = 1.0f, uris1 = 1.0f, uris2 = 1.0f;
            int e_u_rec = 0, ur_iz = 0;
            msl_pow2_scales_from_amax_bits_2e(u_rec_amax_u, urs1, urs2, uris1, uris2, e_u_rec, ur_iz);
            sm.s_work[tid] = (ur_iz == 0) ? msl_scale_2e_ftz_safe(u_best, urs1, urs2, -e_u_rec) : 0.0f;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            msl_fwht64_tg(sm.s_work, tid);
            float s_lat = (P.has_signs64 != 0u) ? msl_sanitize_f32(sm.s_work[tid] * sg) : sm.s_work[tid];
            uint s_lat_u = as_type<uint>(s_lat);
            float rv = 0.0f;
            if ((s_lat_u & 0x7FFFFFFFu) != 0u) {
                int e_lat = 0, e_sc = 0;
                float m_lat = msl_frexp_ieee_bits(s_lat_u, e_lat);
                float m_sc  = msl_frexp_ieee_bits(sc_u, e_sc);
                rv = msl_ldexp_2e_ftz_safe(m_lat * m_sc, e_lat + e_sc + e_u_rec);
            }
            ((device uint*)out_rec)[ulong(blk) * 64UL + tid] = as_type<uint>(rv);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void scar_metal_sci2d_quantize_blocks_kernel(
    device const float*               blocks64_in [[buffer(0)]],
    device const float*               e8_lut      [[buffer(1)]],
    device const float*               d4_lut      [[buffer(2)]],
    device const float*               signs64     [[buffer(3)]],
    device uchar*                     out_codes   [[buffer(4)]],
    device float*                     out_scales  [[buffer(5)]],
    device float*                     out_rec     [[buffer(6)]],
    constant ScarMslSci2DQuantParams& P           [[buffer(7)]],
    uint tg_pos  [[threadgroup_position_in_grid]],
    uint num_tgs [[threadgroups_per_grid]],
    uint tid     [[thread_index_in_threadgroup]]
) {
    threadgroup MslQuantSmem<false> sm;
    msl_sci2d_quantize_blocks_impl<false>(
        blocks64_in, e8_lut, d4_lut, signs64, out_codes, out_scales, out_rec, P, sm, tg_pos, num_tgs, tid
    );
}

kernel void scar_metal_sci2d_quantize_blocks_e8_kernel(
    device const float*               blocks64_in [[buffer(0)]],
    device const float*               e8_lut      [[buffer(1)]],
    device const float*               d4_lut      [[buffer(2)]],
    device const float*               signs64     [[buffer(3)]],
    device uchar*                     out_codes   [[buffer(4)]],
    device float*                     out_scales  [[buffer(5)]],
    device float*                     out_rec     [[buffer(6)]],
    constant ScarMslSci2DQuantParams& P           [[buffer(7)]],
    uint tg_pos  [[threadgroup_position_in_grid]],
    uint num_tgs [[threadgroups_per_grid]],
    uint tid     [[thread_index_in_threadgroup]]
) {
    threadgroup MslQuantSmem<true> sm;
    msl_sci2d_quantize_blocks_impl<true>(
        blocks64_in, e8_lut, d4_lut, signs64, out_codes, out_scales, out_rec, P, sm, tg_pos, num_tgs, tid
    );
}

/* Normalized double-float + 32-bit exponent: (v.x + v.y) * 2^e, where v == (0,0) & e == 0
 * or |v.x| in [0.5, 1.0) — 100% immune to Apple Silicon GPU hardware FTZ & FP32 overflow/underflow
 * across the entire [2^-149, +-FLT_MAX]^3 product/sum space (shared by tiled-32 & fallback oblique kernels). */
struct MslDdExp {
    float2 v;
    int    e;
};

inline MslDdExp msl_dd_exp_norm(float2 s, int e) {
    MslDdExp r;
    float sx = msl_sanitize_f32(s.x);
    if ((as_type<uint>(sx) & 0x7FFFFFFFu) == 0u) {
        r.v = float2(0.0f, 0.0f);
        r.e = 0;
        return r;
    }
    int es = 0;
    float mx = msl_frexp_ieee_bits(as_type<uint>(sx), es);
    float sy = msl_sanitize_f32(s.y);
    float my = 0.0f;
    if ((as_type<uint>(sy) & 0x7FFFFFFFu) != 0u) {
        int ey = 0;
        float m_sy = msl_frexp_ieee_bits(as_type<uint>(sy), ey);
        int dy = ey - es;
        if (dy >= -70 && dy <= 0) {
            my = m_sy * msl_pow2_exact_f32(dy);
        } else if (dy > 0) {
            my = msl_ldexp_2e_ftz_safe(m_sy, dy);
        }
    }
    float2 ren = msl_two_sum(mx, my);
    if ((as_type<uint>(ren.x) & 0x7FFFFFFFu) == 0u) {
        r.v = float2(0.0f, 0.0f);
        r.e = 0;
        return r;
    }
    int er = 0;
    float fx = msl_frexp_ieee_bits(as_type<uint>(ren.x), er);
    float fy = (er == 0) ? ren.y
                         : ((er >= -120 && er <= 120) ? (ren.y * msl_pow2_exact_f32(-er)) : 0.0f);
    r.v = float2(fx, fy);
    r.e = e + es + er;
    return r;
}

inline MslDdExp msl_dd_exp_from_f32(float x) {
    MslDdExp r;
    float sx = msl_sanitize_f32(x);
    uint xb = as_type<uint>(sx);
    if ((xb & 0x7FFFFFFFu) == 0u) {
        r.v = float2(0.0f, 0.0f);
        r.e = 0;
        return r;
    }
    int ex = 0;
    r.v = float2(msl_frexp_ieee_bits(xb, ex), 0.0f);
    r.e = ex;
    return r;
}

inline MslDdExp msl_dd_exp_mul_f32(float a, float b) {
    float sa = msl_sanitize_f32(a);
    float sb = msl_sanitize_f32(b);
    uint ua = as_type<uint>(sa), ub = as_type<uint>(sb);
    if ((ua & 0x7FFFFFFFu) == 0u || (ub & 0x7FFFFFFFu) == 0u) {
        MslDdExp z; z.v = float2(0.0f, 0.0f); z.e = 0; return z;
    }
    int ea = 0, eb = 0;
    float ma = msl_frexp_ieee_bits(ua, ea);
    float mb = msl_frexp_ieee_bits(ub, eb);
    return msl_dd_exp_norm(msl_two_prod(ma, mb), ea + eb);
}

inline MslDdExp msl_dd_exp_mul_dd(MslDdExp a, float b) {
    float sb = msl_sanitize_f32(b);
    uint ub = as_type<uint>(sb);
    if ((as_type<uint>(a.v.x) & 0x7FFFFFFFu) == 0u || (ub & 0x7FFFFFFFu) == 0u) {
        MslDdExp z; z.v = float2(0.0f, 0.0f); z.e = 0; return z;
    }
    int eb = 0;
    float mb = msl_frexp_ieee_bits(ub, eb);
    float2 p = msl_dd_add(msl_two_prod(a.v.x, mb), float2(a.v.y * mb, 0.0f));
    return msl_dd_exp_norm(p, a.e + eb);
}

inline MslDdExp msl_dd_exp_add(MslDdExp a, MslDdExp b) {
    if ((as_type<uint>(a.v.x) & 0x7FFFFFFFu) == 0u) return b;
    if ((as_type<uint>(b.v.x) & 0x7FFFFFFFu) == 0u) return a;
    if (a.e < b.e) { MslDdExp tmp = a; a = b; b = tmp; }
    int de = a.e - b.e;
    if (de >= 56) return a;
    float sc = msl_pow2_exact_f32(-de); /* de in [0, 55] -> sc in [2^-55, 1.0], strictly normal */
    float2 bs = float2(b.v.x * sc, b.v.y * sc);
    return msl_dd_exp_norm(msl_dd_add(a.v, bs), a.e);
}

inline uint msl_dd_exp_to_f32_bits(MslDdExp a) {
    if ((as_type<uint>(a.v.x) & 0x7FFFFFFFu) == 0u) return 0u;
    float sum = msl_sanitize_f32(a.v.x + a.v.y);
    return as_type<uint>(msl_ldexp_2e_ftz_safe(sum, a.e));
}

inline MslDdExp msl_tg_reduce_sum_dd_exp(
    MslDdExp val,
    threadgroup float* s_hi,
    threadgroup float* s_lo,
    threadgroup int*   s_exp,
    uint tid,
    uint tg_size
) {
    uint lane    = tid & 31u;
    uint simd_id = tid >> 5u;
    MslDdExp sg = val;
    for (uint mask = 16u; mask >= 1u; mask >>= 1u) {
        MslDdExp o;
        o.v.x = simd_shuffle_xor(sg.v.x, ushort(mask));
        o.v.y = simd_shuffle_xor(sg.v.y, ushort(mask));
        o.e   = simd_shuffle_xor(sg.e,   ushort(mask));
        if ((tid ^ mask) < tg_size) {
            sg = msl_dd_exp_add(sg, o);
        }
    }
    uint n_simds = (tg_size + 31u) >> 5u;
    if (lane == 0u) {
        s_hi[simd_id]  = sg.v.x;
        s_lo[simd_id]  = sg.v.y;
        s_exp[simd_id] = sg.e;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    MslDdExp tot;
    tot.v = float2(0.0f, 0.0f);
    tot.e = 0;
    if (tid == 0u) {
        for (uint s = 0u; s < n_simds; ++s) {
            MslDdExp sv;
            sv.v = float2(s_hi[s], s_lo[s]);
            sv.e = s_exp[s];
            tot = msl_dd_exp_add(tot, sv);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return tot;
}

/* Shared fast-path guard for 48-bit DD oblique projection (algebraic zero-FTZ / zero-overflow proof):
 * With basis entries in [2^-16, 2^+16] and frame span <= 24 (2*16 + 24 + 69 = 125 <= 125),
 * EVERY nonzero product, fma tail, coeff_{hi,lo}, and Pass-2 u_j*coeff_{hi,lo} term is an exact
 * integer multiple of 2^-125 > 2^-126 (closed under addition -> zero FTZ erasure at any rank!)
 * and |u_j * coeff| <= 2^53 << 1e37f (zero FMA cutoff / zero overflow). */
inline bool msl_oblique_is_fast_range(ulong D, uint u_max_u, uint u_min_u, int te, uint amin_in_u, int is_z) {
    if (D > 1048576UL) return false;
    if (u_max_u > 0x47800000u || u_min_u < 0x37800000u) return false; /* basis entries in [2^-16, 2^+16] */
    if (is_z == 0 && amin_in_u != 0x7FFFFFFFu) {
        int e_min_in = 0;
        (void)msl_frexp_ieee_bits(amin_in_u, e_min_in);
        if ((te - (e_min_in - 1)) > 24) return false;
    }
    return true;
}

inline void msl_oblique_scan_basis_local(
    device const float* u_tilde_j,
    device const float* u_j,
    ulong n_u,
    uint tid,
    ulong stride,
    thread uint& out_max_u,
    thread uint& out_min_u
) {
    uint loc_max = 0u;
    uint loc_min = 0x7FFFFFFFu;
    for (ulong idx = ulong(tid); idx < n_u; idx += stride) {
        uint a1 = as_type<uint>(msl_sanitize_f32(u_tilde_j[idx])) & 0x7FFFFFFFu;
        uint a2 = as_type<uint>(msl_sanitize_f32(u_j[idx]))       & 0x7FFFFFFFu;
        if (a1 > loc_max) loc_max = a1;
        if (a2 > loc_max) loc_max = a2;
        if (a1 != 0u && a1 < loc_min) loc_min = a1;
        if (a2 != 0u && a2 < loc_min) loc_min = a2;
    }
    out_max_u = loc_max;
    out_min_u = loc_min;
}

template <uint CoeffStride>
inline uint msl_oblique_pass2_elem_fast(
    float raw_x,
    device const float* u_j_row,
    threadgroup const float* coeff_hi,
    threadgroup const float* coeff_lo,
    uint R,
    uint col_off,
    float s1,
    float s2,
    float is1,
    float is2,
    int te
) {
    float xs = msl_scale_2e_ftz_safe(raw_x, s1, s2, -te);
    float2 sub = float2(0.0f, 0.0f);
    for (uint r = 0u; r < R; ++r) {
        float uj = msl_sanitize_f32(u_j_row[r]);
        uint ci = r * CoeffStride + col_off;
        sub = msl_dd_fma_f32(sub, uj, coeff_hi[ci], coeff_lo[ci]);
    }
    float2 diff = msl_dd_add(float2(xs, 0.0f), float2(-sub.x, -sub.y));
    float res_s = msl_sanitize_f32(diff.x + diff.y);
    return as_type<uint>(msl_scale_2e_ftz_safe(res_s, is1, is2, te));
}

template <uint CoeffStride>
inline uint msl_oblique_pass2_elem_dd_exp(
    float raw_x,
    device const float* u_j_row,
    threadgroup const float* coeff_hi,
    threadgroup const float* coeff_lo,
    threadgroup const short* coeff_e,
    uint R,
    uint col_off
) {
    MslDdExp xv = msl_dd_exp_from_f32(raw_x);
    MslDdExp sub; sub.v = float2(0.0f, 0.0f); sub.e = 0;
    for (uint r = 0u; r < R; ++r) {
        uint ci = r * CoeffStride + col_off;
        MslDdExp cr;
        cr.v = float2(coeff_hi[ci], coeff_lo[ci]);
        cr.e = int(coeff_e[ci]);
        sub = msl_dd_exp_add(sub, msl_dd_exp_mul_dd(cr, u_j_row[r]));
    }
    sub.v = -sub.v;
    return msl_dd_exp_to_f32_bits(msl_dd_exp_add(xv, sub));
}

/* Single-source templated coalesced 32-frame tiled oblique projector (128 threads = 4x32,
 * MaxR=16 -> 7.69 KiB TG SRAM for high occupancy; MaxR=64 -> 22.69 KiB TG SRAM <= 32 KiB;
 * shares 1x coalesced HBM read of in_dt across all 4 simdgroups via x_tile[8][32]; 100% in-place safe). */
template <uint MaxR>
struct MslObliqueTiledSmem {
    float coeff_hi[MaxR * 32u];
    float coeff_lo[MaxR * 32u];
    float x_tile[8][32];
    uint  amax4_u[4][32];
    uint  amin4_u[4][32];
    float s1[32];
    float s2[32];
    float is1[32];
    float is2[32];
    int   e_exp[32];
    uint  u_max4[4];
    uint  u_min4[4];
    short coeff_e[MaxR * 32u];
    uchar is_z[32];
    uchar tile_fast;
    uchar pad_[3];
};

template <uint MaxR>
inline void msl_oblique_proj_apply_tiled32_impl(
    device const float* u_j,
    device const float* u_tilde_j,
    device const float* in_dt,
    device float*       out_dt,
    constant ScarMslObliqueProjParams& P,
    threadgroup MslObliqueTiledSmem<MaxR>& sm,
    uint tg_id,
    uint tid
) {
    ulong D = ulong(P.dim);
    ulong T = ulong(P.num_frames);
    uint  R = P.eff_rank;
    ulong t0 = ulong(tg_id) << 5;
    if (t0 >= T || R == 0u || R > MaxR || tid >= 128u) return;

    uint  ry = tid >> 5;   /* 0..3 (4 simdgroups) */
    uint  fx = tid & 31u;  /* 0..31 (32 contiguous frames -> 100% coalesced 128B bursts!) */
    ulong t  = t0 + ulong(fx);
    bool valid_t = (t < T);

    /* Step 0: Cooperative basis dynamic-range scan (4 floats/thread for 64x8 in L1; shares Step 1 barrier) */
    uint loc_umax_u = 0u, loc_umin_u = 0x7FFFFFFFu;
    msl_oblique_scan_basis_local(u_tilde_j, u_j, D * ulong(R), tid, 128UL, loc_umax_u, loc_umin_u);
    uint sg_umax = simd_max(loc_umax_u);
    uint sg_umin = simd_min(loc_umin_u);
    if (fx == 0u) {
        sm.u_max4[ry] = sg_umax;
        sm.u_min4[ry] = sg_umin;
    }

    /* Step 1: Coalesced FTZ-immune per-frame 2^E max + min_nz scan (exact down to 2^-149) */
    uint loc_amax_u = 0u;
    uint loc_amin_u = 0x7FFFFFFFu;
    if (valid_t) {
        for (ulong d = ulong(ry); d < D; d += 4UL) {
            uint ab = as_type<uint>(msl_sanitize_f32(in_dt[d * T + t])) & 0x7FFFFFFFu;
            if (ab > loc_amax_u) loc_amax_u = ab;
            if (ab != 0u && ab < loc_amin_u) loc_amin_u = ab;
        }
    }
    sm.amax4_u[ry][fx] = loc_amax_u;
    sm.amin4_u[ry][fx] = loc_amin_u;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (ry == 0u) {
        uint am_u    = max(max(sm.amax4_u[0][fx], sm.amax4_u[1][fx]), max(sm.amax4_u[2][fx], sm.amax4_u[3][fx]));
        uint amin_u  = min(min(sm.amin4_u[0][fx], sm.amin4_u[1][fx]), min(sm.amin4_u[2][fx], sm.amin4_u[3][fx]));
        uint u_max_u = max(max(sm.u_max4[0], sm.u_max4[1]), max(sm.u_max4[2], sm.u_max4[3]));
        uint u_min_u = min(min(sm.u_min4[0], sm.u_min4[1]), min(sm.u_min4[2], sm.u_min4[3]));
        float ts1 = 1.0f, ts2 = 1.0f, tis1 = 1.0f, tis2 = 1.0f;
        int te = 0, tiz = 1;
        msl_pow2_scales_from_amax_bits_2e(am_u, ts1, ts2, tis1, tis2, te, tiz);
        sm.s1[fx]    = ts1;
        sm.s2[fx]    = ts2;
        sm.is1[fx]   = tis1;
        sm.is2[fx]   = tis2;
        sm.e_exp[fx] = te;
        sm.is_z[fx]  = uchar(tiz != 0 ? 1u : 0u);
        uint f_fast  = msl_oblique_is_fast_range(D, u_max_u, u_min_u, te, amin_u, tiz) ? 1u : 0u;
        uint t_fast  = simd_min(f_fast);
        if (fx == 0u) sm.tile_fast = uchar(t_fast);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    bool is_z      = (sm.is_z[fx] != 0u);
    bool tile_fast = (sm.tile_fast != 0u);
    constexpr uint R_PER_SG = MaxR >> 2;

    if (tile_fast) {
        float s1  = sm.s1[fx];
        float s2  = sm.s2[fx];
        float is1 = sm.is1[fx];
        float is2 = sm.is2[fx];
        int   te  = sm.e_exp[fx];

        /* Fast Path (Pass 1): Shared 1x coalesced load of in_dt[d0..d0+7][t] + 48-bit DD accumulation */
        float2 acc[R_PER_SG];
        for (uint q = 0u; q < R_PER_SG; ++q) acc[q] = float2(0.0f, 0.0f);

        for (ulong d0 = 0UL; d0 < D; d0 += 8UL) {
            ulong d_a = d0 + ulong(ry);
            ulong d_b = d0 + ulong(ry) + 4UL;
            sm.x_tile[ry][fx]      = (valid_t && !is_z && d_a < D)
                                         ? msl_scale_2e_ftz_safe(in_dt[d_a * T + t], s1, s2, -te)
                                         : 0.0f;
            sm.x_tile[ry + 4u][fx] = (valid_t && !is_z && d_b < D)
                                         ? msl_scale_2e_ftz_safe(in_dt[d_b * T + t], s1, s2, -te)
                                         : 0.0f;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (valid_t && !is_z) {
                uint k_end = uint(min(8UL, D - d0));
                for (uint k = 0u; k < k_end; ++k) {
                    float xd = sm.x_tile[k][fx];
                    ulong u_row = (d0 + ulong(k)) * ulong(R);
                    for (uint q = 0u; q < R_PER_SG; ++q) {
                        uint r = ry + (q << 2);
                        if (r < R) {
                            float ut = msl_sanitize_f32(u_tilde_j[u_row + ulong(r)]);
                            acc[q] = msl_dd_add(acc[q], msl_two_prod(ut, xd));
                        }
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        for (uint q = 0u; q < R_PER_SG; ++q) {
            uint r = ry + (q << 2);
            if (r < R) {
                uint ci = r * 32u + fx;
                sm.coeff_hi[ci] = msl_sanitize_f32(acc[q].x);
                sm.coeff_lo[ci] = msl_sanitize_f32(acc[q].y);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        /* Fast Path (Pass 2): Coalesced in-place-safe write out_dt[d, t] */
        if (valid_t) {
            for (ulong d = ulong(ry); d < D; d += 4UL) {
                ulong idx = d * T + t;
                if (is_z) {
                    out_dt[idx] = 0.0f;
                } else {
                    ((device uint*)out_dt)[idx] = msl_oblique_pass2_elem_fast<32u>(
                        in_dt[idx], u_j + d * ulong(R), sm.coeff_hi, sm.coeff_lo, R, fx, s1, s2, is1, is2, te
                    );
                }
            }
        }
    } else {
        /* Exact MslDdExp Path: 100% FTZ-immune & overflow-free for high-contrast frames & extreme bases */
        MslDdExp acc[R_PER_SG];
        for (uint q = 0u; q < R_PER_SG; ++q) { acc[q].v = float2(0.0f, 0.0f); acc[q].e = 0; }

        for (ulong d0 = 0UL; d0 < D; d0 += 8UL) {
            ulong d_a = d0 + ulong(ry);
            ulong d_b = d0 + ulong(ry) + 4UL;
            sm.x_tile[ry][fx]      = (valid_t && !is_z && d_a < D) ? msl_sanitize_f32(in_dt[d_a * T + t]) : 0.0f;
            sm.x_tile[ry + 4u][fx] = (valid_t && !is_z && d_b < D) ? msl_sanitize_f32(in_dt[d_b * T + t]) : 0.0f;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (valid_t && !is_z) {
                uint k_end = uint(min(8UL, D - d0));
                for (uint k = 0u; k < k_end; ++k) {
                    float xd = sm.x_tile[k][fx];
                    ulong u_row = (d0 + ulong(k)) * ulong(R);
                    for (uint q = 0u; q < R_PER_SG; ++q) {
                        uint r = ry + (q << 2);
                        if (r < R) {
                            acc[q] = msl_dd_exp_add(acc[q], msl_dd_exp_mul_f32(u_tilde_j[u_row + ulong(r)], xd));
                        }
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        for (uint q = 0u; q < R_PER_SG; ++q) {
            uint r = ry + (q << 2);
            if (r < R) {
                uint ci = r * 32u + fx;
                sm.coeff_hi[ci] = acc[q].v.x;
                sm.coeff_lo[ci] = acc[q].v.y;
                sm.coeff_e[ci]  = short(acc[q].e);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (valid_t) {
            for (ulong d = ulong(ry); d < D; d += 4UL) {
                ulong idx = d * T + t;
                if (is_z) {
                    out_dt[idx] = 0.0f;
                } else {
                    ((device uint*)out_dt)[idx] = msl_oblique_pass2_elem_dd_exp<32u>(
                        in_dt[idx], u_j + d * ulong(R), sm.coeff_hi, sm.coeff_lo, sm.coeff_e, R, fx
                    );
                }
            }
        }
    }
}

kernel void scar_metal_oblique_proj_apply_tiled32_r16_kernel(
    device const float* u_j       [[buffer(0)]],
    device const float* u_tilde_j [[buffer(1)]],
    device const float* in_dt     [[buffer(2)]],
    device float*       out_dt    [[buffer(3)]],
    constant ScarMslObliqueProjParams& P [[buffer(4)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]]
) {
    threadgroup MslObliqueTiledSmem<16u> sm;
    msl_oblique_proj_apply_tiled32_impl<16u>(u_j, u_tilde_j, in_dt, out_dt, P, sm, tg_id, tid);
}

kernel void scar_metal_oblique_proj_apply_tiled32_kernel(
    device const float* u_j       [[buffer(0)]],
    device const float* u_tilde_j [[buffer(1)]],
    device const float* in_dt     [[buffer(2)]],
    device float*       out_dt    [[buffer(3)]],
    constant ScarMslObliqueProjParams& P [[buffer(4)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]]
) {
    threadgroup MslObliqueTiledSmem<64u> sm;
    msl_oblique_proj_apply_tiled32_impl<64u>(u_j, u_tilde_j, in_dt, out_dt, P, sm, tg_id, tid);
}

kernel void scar_metal_oblique_proj_apply_kernel(
    device const float* u_j       [[buffer(0)]], /* [dim, eff_rank] row-major */
    device const float* u_tilde_j [[buffer(1)]], /* [dim, eff_rank] row-major */
    device const float* in_dt     [[buffer(2)]], /* [dim, num_frames] row-major (may alias out_dt) */
    device float*       out_dt    [[buffer(3)]], /* [dim, num_frames] row-major */
    constant ScarMslObliqueProjParams& P [[buffer(4)]],
    uint t       [[threadgroup_position_in_grid]],
    uint tid     [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]
) {
    if (t >= P.num_frames) return;
    ulong D = ulong(P.dim);
    ulong T = ulong(P.num_frames);
    uint  R = P.eff_rank;
    if (R == 0u) {
        for (ulong d = ulong(tid); d < D; d += ulong(tg_size)) {
            ulong idx = d * T + ulong(t);
            ((device uint*)out_dt)[idx] = as_type<uint>(msl_sanitize_f32(in_dt[idx]));
        }
        return;
    }
    if (R > SCAR_OBLIQUE_PROJ_MAX_RANK) return;

    threadgroup float s_coeff_hi[SCAR_OBLIQUE_PROJ_MAX_RANK];
    threadgroup float s_coeff_lo[SCAR_OBLIQUE_PROJ_MAX_RANK];
    threadgroup short s_coeff_e[SCAR_OBLIQUE_PROJ_MAX_RANK];
    threadgroup float s_red[64];
    threadgroup float s_red_lo[16];
    threadgroup int   s_red_e[16];
    threadgroup uint  s_ured[16];

    /* Basis + frame dynamic-range scan (FTZ-immune down to 2^-149 .. +-FLT_MAX) */
    uint loc_umax_u = 0u, loc_umin_u = 0x7FFFFFFFu;
    msl_oblique_scan_basis_local(u_tilde_j, u_j, D * ulong(R), tid, ulong(tg_size), loc_umax_u, loc_umin_u);
    uint u_max_u = msl_tg_reduce_max_uint(loc_umax_u, s_ured, tid, tg_size);
    uint u_min_u = msl_tg_reduce_min_uint(loc_umin_u, s_ured, tid, tg_size);

    uint local_amax_u = 0u, local_amin_u = 0x7FFFFFFFu;
    for (ulong d = ulong(tid); d < D; d += ulong(tg_size)) {
        uint ab = as_type<uint>(msl_sanitize_f32(in_dt[d * T + ulong(t)])) & 0x7FFFFFFFu;
        if (ab > local_amax_u) local_amax_u = ab;
        if (ab != 0u && ab < local_amin_u) local_amin_u = ab;
    }
    uint amax_u = msl_tg_reduce_max_uint(local_amax_u, s_ured, tid, tg_size);
    uint amin_u = msl_tg_reduce_min_uint(local_amin_u, s_ured, tid, tg_size);

    float s1, s2, inv_s1, inv_s2;
    int e_exp, is_z;
    msl_pow2_scales_from_amax_bits_2e(amax_u, s1, s2, inv_s1, inv_s2, e_exp, is_z);
    if (is_z != 0) {
        for (ulong d = ulong(tid); d < D; d += ulong(tg_size)) {
            out_dt[d * T + ulong(t)] = 0.0f;
        }
        return;
    }

    if (msl_oblique_is_fast_range(D, u_max_u, u_min_u, e_exp, amin_u, is_z)) {
        /* Pass 1: finish ALL s_coeff[0..R-1] BEFORE writing out_dt (in-place safe!) */
        for (uint r = 0u; r < R; ++r) {
            float2 acc = float2(0.0f, 0.0f);
            for (ulong k = ulong(tid); k < D; k += ulong(tg_size)) {
                float xk = msl_scale_2e_ftz_safe(in_dt[k * T + ulong(t)], s1, s2, -e_exp);
                float ut = msl_sanitize_f32(u_tilde_j[k * ulong(R) + ulong(r)]);
                acc = msl_dd_add(acc, msl_two_prod(ut, xk));
            }
            float2 tot = msl_tg_reduce_sum_dd(acc, s_red, tid, tg_size);
            if (tid == 0u) {
                s_coeff_hi[r] = msl_sanitize_f32(tot.x);
                s_coeff_lo[r] = msl_sanitize_f32(tot.y);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        /* Pass 2: out[d, t] = 2^e * (in_s[d, t] - sum_r U_j[d, r] * coeff[r]) */
        for (ulong d = ulong(tid); d < D; d += ulong(tg_size)) {
            ulong idx = d * T + ulong(t);
            ((device uint*)out_dt)[idx] = msl_oblique_pass2_elem_fast<1u>(
                in_dt[idx], u_j + d * ulong(R), s_coeff_hi, s_coeff_lo, R, 0u, s1, s2, inv_s1, inv_s2, e_exp
            );
        }
    } else {
        /* Exact MslDdExp Path: 100% FTZ-immune & overflow-free */
        for (uint r = 0u; r < R; ++r) {
            MslDdExp acc; acc.v = float2(0.0f, 0.0f); acc.e = 0;
            for (ulong k = ulong(tid); k < D; k += ulong(tg_size)) {
                acc = msl_dd_exp_add(acc, msl_dd_exp_mul_f32(u_tilde_j[k * ulong(R) + ulong(r)], in_dt[k * T + ulong(t)]));
            }
            MslDdExp tot = msl_tg_reduce_sum_dd_exp(acc, s_red, s_red_lo, s_red_e, tid, tg_size);
            if (tid == 0u) {
                s_coeff_hi[r] = tot.v.x;
                s_coeff_lo[r] = tot.v.y;
                s_coeff_e[r]  = short(tot.e);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (ulong d = ulong(tid); d < D; d += ulong(tg_size)) {
            ulong idx = d * T + ulong(t);
            ((device uint*)out_dt)[idx] = msl_oblique_pass2_elem_dd_exp<1u>(
                in_dt[idx], u_j + d * ulong(R), s_coeff_hi, s_coeff_lo, s_coeff_e, R, 0u
            );
        }
    }
}

/* ============================================================================
 * 13. P4: 3D Spectral-Tucker SCARNDv1 & SZR6 v2 (14-Dtype) Zero-Copy GPU Kernels
 *     Algebraic FTZ/Overflow Proof for Fast 48-bit DD Path:
 *       - HUGE = 2^+16 (0x47800000u), TINY = 2^-40 (0x2B800000u), FALLBACK = 2^-40.
 *       - When !HUGE && !TINY: every nonzero factor in [2^-40, 2^+16] is an exact
 *         multiple of 2^-63 -> every product & fma tail is an exact multiple of
 *         2^-126 (ZERO FTZ under arbitrary cancellation) and |sum| <= 2048*2^32 = 2^43
 *         (ZERO overflow).
 *       - When !HUGE && TINY && |res_fast| >= 2^-40: every FTZ-dropped term is
 *         <= 2^+16 * 2^-126 = 2^-110 -> total error over <= 2048 terms <= 2^-99
 *         <= 2^-59 * |res_fast| (< 1/64 binary64 ULP).
 *       - Otherwise exact MslDdExp fallback executes (0-ULP FTZ-immune & overflow-free).
 * ============================================================================ */

#define SCAR_MSL_ND_HUGE_MAG_BITS      0x47800000u /* 2^+16 = 65536.0f */
#define SCAR_MSL_ND_TINY_MAG_BITS      0x2B800000u /* 2^-40 */
#define SCAR_MSL_ND_FALLBACK_MAG_BITS  0x2B800000u /* 2^-40 */
#define SCAR_MSL_ND_FLAG_HUGE          1u
#define SCAR_MSL_ND_FLAG_TINY          2u

inline uint msl_nd_range_flags_f32(float v) {
    uint mag = as_type<uint>(v) & 0x7FFFFFFFu;
    return ((mag > SCAR_MSL_ND_HUGE_MAG_BITS) ? SCAR_MSL_ND_FLAG_HUGE : 0u) |
           ((mag != 0u && mag < SCAR_MSL_ND_TINY_MAG_BITS) ? SCAR_MSL_ND_FLAG_TINY : 0u);
}

inline bool msl_nd_needs_dd_exp_fallback(uint flags, float res_fast) {
    if ((flags & SCAR_MSL_ND_FLAG_HUGE) != 0u) return true;
    if ((flags & SCAR_MSL_ND_FLAG_TINY) == 0u) return false;
    return (as_type<uint>(res_fast) & 0x7FFFFFFFu) < SCAR_MSL_ND_FALLBACK_MAG_BITS;
}

/* 3D Tucker Synthesis: dst[t, m] = zf[m] ? 0.0f : clamp(sum_{k=0}^{k_spec-1} U_spec[t, k] * emap[k, m])
 * Grid: ((m_spatial + 127) / 128, (d0 + 7) / 8, 1), TG: (128, 1, 1). 1 KiB TG SRAM! */
kernel void scar_metal_nd_synth_3d_kernel(
    device const uchar* blob            [[buffer(0)]], /* SCARNDv1 container bytes */
    device const float* emap            [[buffer(1)]], /* [k_spec, m_spatial] decoded 2D eigenmaps */
    device float*       dst_3d          [[buffer(2)]], /* [d0, m_spatial] */
    constant ScarMslNdSynthParams& P    [[buffer(3)]],
    uint2 tg_id                         [[threadgroup_position_in_grid]],
    uint  tid                           [[thread_index_in_threadgroup]]
) {
    if (tid >= SCAR_ND_TILE_M) return;
    ulong m_sp = ulong(P.m_spatial);
    uint  d0   = P.d0;
    uint  k_sp = P.k_spec;
    ulong m    = (ulong(tg_id.x) << SCAR_ND_TILE_M_SHIFT) + ulong(tid);
    uint  t0   = tg_id.y << SCAR_ND_TILE_T_SHIFT;
    bool  valid_m = (m < m_sp);

    bool is_zf = false;
    if (valid_m && (P.flags & SCAR_ND_FLAG_ZERO_FIBER) != 0u) {
        device const ulong* zf = (device const ulong*)(blob + P.zfiber_offset);
        is_zf = (((zf[m >> 6] >> (m & 63UL)) & 1UL) != 0UL);
    }
    bool is_nf = false;
    if (valid_m && (P.flags & SCAR_ND_FLAG_NAN_FIBER) != 0u) {
        device const ulong* nf = (device const ulong*)(blob + P.nan_fiber_offset);
        is_nf = (((nf[m >> 6] >> (m & 63UL)) & 1UL) != 0UL);
    }
    bool skip_tucker = is_zf || is_nf;

    device const float* u_spec = (device const float*)(blob + P.u_spec_offset);
    threadgroup float s_u[SCAR_ND_TILE_T][SCAR_ND_K_TILE];
    threadgroup uint  s_u_flags[SCAR_ND_TILE_T];

    float2 acc_fast[SCAR_ND_TILE_T];
    for (uint r = 0u; r < SCAR_ND_TILE_T; ++r) acc_fast[r] = float2(0.0f, 0.0f);
    uint u_flags_seen = 0u;
    uint e_flags_seen = 0u;

    for (uint k0 = 0u; k0 < k_sp; k0 += SCAR_ND_K_TILE) {
        uint k_tile = min(SCAR_ND_K_TILE, k_sp - k0);
        uint rr0 = tid >> 5;       /* 0..3 */
        uint kk  = tid & 31u;      /* 0..31 */
        uint r0  = rr0;
        uint r1  = rr0 + 4u;
        float uv0 = (t0 + r0 < d0 && kk < k_tile)
            ? msl_sanitize_f32(u_spec[ulong(t0 + r0) * ulong(k_sp) + ulong(k0 + kk)])
            : 0.0f;
        float uv1 = (t0 + r1 < d0 && kk < k_tile)
            ? msl_sanitize_f32(u_spec[ulong(t0 + r1) * ulong(k_sp) + ulong(k0 + kk)])
            : 0.0f;
        s_u[r0][kk] = uv0;
        s_u[r1][kk] = uv1;
        uint sg_f0 = simd_or(msl_nd_range_flags_f32(uv0));
        uint sg_f1 = simd_or(msl_nd_range_flags_f32(uv1));
        if (kk == 0u) {
            s_u_flags[r0] = sg_f0;
            s_u_flags[r1] = sg_f1;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (valid_m && !skip_tucker) {
            u_flags_seen |= s_u_flags[0] | s_u_flags[1] | s_u_flags[2] | s_u_flags[3] |
                            s_u_flags[4] | s_u_flags[5] | s_u_flags[6] | s_u_flags[7];
            for (uint k = 0u; k < k_tile; ++k) {
                float ek = msl_sanitize_f32(emap[ulong(k0 + k) * m_sp + m]);
                e_flags_seen |= msl_nd_range_flags_f32(ek);
                for (uint r = 0u; r < SCAR_ND_TILE_T; ++r) {
                    acc_fast[r] = msl_dd_add(acc_fast[r], msl_two_prod(s_u[r][k], ek));
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (valid_m) {
        device uint* dst_u = (device uint*)dst_3d;
        uint all_flags = u_flags_seen | e_flags_seen;
        bool has_popcnt_nan = ((P.flags & SCAR_ND_FLAG_POPCNT_NANMASK) != 0u) && (P.nan_active_cnt > 0u);
        for (uint r = 0u; r < SCAR_ND_TILE_T; ++r) {
            uint t = t0 + r;
            if (t >= d0) break;
            ulong flat_idx = ulong(t) * m_sp + m;
            uint bits = 0u;
            if (is_nf) {
                bits = SCAR_IEEE_F32_QNAN_BITS;
            } else if (!is_zf) {
                bool is_vox_nan = false;
                if (has_popcnt_nan) {
                    ulong nm_w = msl_popcnt_lookup(blob, P.nan_popcnt_offset, P.nan_dir_words, P.nan_active_cnt, uint(flat_idx >> 6));
                    is_vox_nan = (((nm_w >> (flat_idx & 63UL)) & 1UL) != 0UL);
                }
                if (is_vox_nan) {
                    bits = SCAR_IEEE_F32_QNAN_BITS;
                } else {
                    float res_fast = msl_sanitize_f32(acc_fast[r].x + acc_fast[r].y);
                    if (msl_nd_needs_dd_exp_fallback(all_flags, res_fast)) {
                        MslDdExp acc_e;
                        acc_e.v = float2(0.0f, 0.0f);
                        acc_e.e = 0;
                        ulong u_base = ulong(t) * ulong(k_sp);
                        for (uint k = 0u; k < k_sp; ++k) {
                            acc_e = msl_dd_exp_add(acc_e, msl_dd_exp_mul_f32(u_spec[u_base + ulong(k)], emap[ulong(k) * m_sp + m]));
                        }
                        bits = msl_dd_exp_to_f32_bits(acc_e);
                    } else {
                        bits = as_type<uint>(res_fast);
                    }
                }
            }
            dst_u[flat_idx] = bits;
        }
    }
}

/* Bit-exact 3D spike overlay (preserves sNaN/qNaN/-NaN/+-Inf/-0.0f via ScarMslNd3DSpike) */
kernel void scar_metal_nd_apply_spikes3d_kernel(
    device const uchar* blob            [[buffer(0)]],
    device uint*        dst_3d_u32      [[buffer(1)]],
    constant ScarMslNdSynthParams& P    [[buffer(2)]],
    uint gid                            [[thread_position_in_grid]]
) {
    if (gid >= P.num_3d_spikes) return;
    device const ScarMslNd3DSpike* sp = (device const ScarMslNd3DSpike*)(blob + P.spikes3d_offset);
    ScarMslNd3DSpike e = sp[gid];
    ulong total = ulong(P.d0) * ulong(P.m_spatial);
    if (ulong(e.flat_idx) < total) {
        dst_3d_u32[e.flat_idx] = e.exact_bits;
    }
}

/* 3D Tucker Spectral Projection: out_emap[k, m] = clamp(sum_{t=0}^{d0-1} U_spec[t, k] * work_3d[t, m])
 * Grid: ((m_spatial + 127) / 128, (k_spec + 7) / 8, 1), TG: (128, 1, 1). 1 KiB TG SRAM! */
kernel void scar_metal_nd_project_3d_kernel(
    device const float* work_3d         [[buffer(0)]], /* [d0, m_spatial] */
    device const float* u_spec          [[buffer(1)]], /* [d0, k_spec] */
    device float*       out_emap        [[buffer(2)]], /* [k_spec, m_spatial] */
    constant ScarMslNdProjParams& P     [[buffer(3)]],
    uint2 tg_id                         [[threadgroup_position_in_grid]],
    uint  tid                           [[thread_index_in_threadgroup]]
) {
    if (tid >= SCAR_ND_TILE_M) return;
    ulong m_sp = ulong(P.m_spatial);
    uint  d0   = P.d0;
    uint  k_sp = P.k_spec;
    ulong m    = (ulong(tg_id.x) << SCAR_ND_TILE_M_SHIFT) + ulong(tid);
    uint  k0   = tg_id.y << SCAR_ND_TILE_T_SHIFT;
    bool  valid_m = (m < m_sp);

    threadgroup float s_u[SCAR_ND_K_TILE][SCAR_ND_TILE_T];
    threadgroup uint  s_u_flags[4];

    float2 acc_fast[SCAR_ND_TILE_T];
    for (uint r = 0u; r < SCAR_ND_TILE_T; ++r) acc_fast[r] = float2(0.0f, 0.0f);
    uint u_flags_seen = 0u;
    uint w_flags_seen = 0u;

    for (uint t0 = 0u; t0 < d0; t0 += SCAR_ND_K_TILE) {
        uint t_tile = min(SCAR_ND_K_TILE, d0 - t0);
        uint sg_id = tid >> 5;
        uint lane  = tid & 31u;
        uint loc_f = 0u;
        for (uint idx = tid; idx < SCAR_ND_K_TILE * SCAR_ND_TILE_T; idx += SCAR_ND_TILE_M) {
            uint tt = idx >> SCAR_ND_TILE_T_SHIFT;
            uint kr = idx & (SCAR_ND_TILE_T - 1u);
            float uv = (tt < t_tile && k0 + kr < k_sp)
                ? msl_sanitize_f32(u_spec[ulong(t0 + tt) * ulong(k_sp) + ulong(k0 + kr)])
                : 0.0f;
            s_u[tt][kr] = uv;
            loc_f |= msl_nd_range_flags_f32(uv);
        }
        uint sg_f = simd_or(loc_f);
        if (lane == 0u) s_u_flags[sg_id] = sg_f;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (valid_m) {
            u_flags_seen |= s_u_flags[0] | s_u_flags[1] | s_u_flags[2] | s_u_flags[3];
            for (uint tt = 0u; tt < t_tile; ++tt) {
                float wt = msl_sanitize_f32(work_3d[ulong(t0 + tt) * m_sp + m]);
                w_flags_seen |= msl_nd_range_flags_f32(wt);
                for (uint r = 0u; r < SCAR_ND_TILE_T; ++r) {
                    acc_fast[r] = msl_dd_add(acc_fast[r], msl_two_prod(s_u[tt][r], wt));
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (valid_m) {
        device uint* dst_u = (device uint*)out_emap;
        uint all_flags = u_flags_seen | w_flags_seen;
        for (uint r = 0u; r < SCAR_ND_TILE_T; ++r) {
            uint k = k0 + r;
            if (k >= k_sp) break;
            float res_fast = msl_sanitize_f32(acc_fast[r].x + acc_fast[r].y);
            uint  bits;
            if (msl_nd_needs_dd_exp_fallback(all_flags, res_fast)) {
                MslDdExp acc_e;
                acc_e.v = float2(0.0f, 0.0f);
                acc_e.e = 0;
                for (uint t = 0u; t < d0; ++t) {
                    acc_e = msl_dd_exp_add(acc_e, msl_dd_exp_mul_f32(u_spec[ulong(t) * ulong(k_sp) + ulong(k)], work_3d[ulong(t) * m_sp + m]));
                }
                bits = msl_dd_exp_to_f32_bits(acc_e);
            } else {
                bits = as_type<uint>(res_fast);
            }
            dst_u[ulong(k) * m_sp + m] = bits;
        }
    }
}

/* Single-source width-based scalar store (reuses scar_core_zarr_dtype_natural_align + scar_core_maybe_bswap*) */
inline void msl_szr6_store_scalar(device uchar* dst_u8, ulong elem_slot, uint align_b, ulong val, int be) {
    if (align_b == 1u) {
        dst_u8[elem_slot] = uchar(val & 0xFFUL);
    } else if (align_b == 2u) {
        ((device ushort*)dst_u8)[elem_slot] = ushort(scar_core_maybe_bswap16_u32(uint(val), be));
    } else if (align_b == 4u) {
        ((device uint*)dst_u8)[elem_slot] = scar_core_maybe_bswap32(uint(val), be);
    } else if (align_b == 8u) {
        ((device ulong*)dst_u8)[elem_slot] = scar_core_maybe_bswap64(val, be);
    }
}

/* SZR6 v2 14-Dtype Unpack (handles RAW_CHUNK LE->LE/BE and decoded f32_rec -> all 14 dtypes LE/BE) */
kernel void scar_metal_szr6_v2_unpack_kernel(
    device const uchar* src_blob        [[buffer(0)]], /* Full SZR6 v2 bytes (for RAW_CHUNK) */
    device const uint*  f32_rec_u32     [[buffer(1)]], /* Decoded float32 bit patterns (dummy if RAW_CHUNK) */
    device uchar*       dst_u8          [[buffer(2)]], /* Naturally aligned contiguous output */
    constant ScarMslSzr6UnpackParams& P [[buffer(3)]],
    uint gid                            [[thread_position_in_grid]]
) {
    if (gid >= P.numel) return;
    uint dt      = P.dtype_u32;
    int  be      = (P.dst_big_endian != 0u) ? 1 : 0;
    uint align_b = scar_core_zarr_dtype_natural_align(dt);
    uint n_parts = (scar_core_zarr_dtype_is_complex(dt) != 0) ? 2u : 1u;

    if ((P.zflags & SCAR_ZND_FLAG_RAW_CHUNK) != 0u) {
        device const uchar* raw_p = src_blob + P.raw_pay_offset;
        for (uint part = 0u; part < n_parts; ++part) {
            ulong slot = ulong(gid) * ulong(n_parts) + ulong(part);
            ulong v = 0UL;
            if (align_b == 1u)      v = ulong(raw_p[slot]);
            else if (align_b == 2u) v = ulong(((device const ushort*)raw_p)[slot]);
            else if (align_b == 4u) v = ulong(((device const uint*)raw_p)[slot]);
            else if (align_b == 8u) v = ((device const ulong*)raw_p)[slot];
            msl_szr6_store_scalar(dst_u8, slot, align_b, v, be);
        }
        return;
    }

    int eff_exp2 = ((P.zflags & SCAR_ZND_FLAG_F64_EXP2E) != 0u) ? P.f64_exp2_val : 0;
    if (scar_core_zarr_dtype_is_int(dt) != 0) {
        ulong u = scar_core_f32_exp2_to_u64_modular_pred(as_type<float>(f32_rec_u32[gid]), eff_exp2, dt);
        if (dt == SCAR_ZARR_DT_BOOL) u = (u != 0UL) ? 1UL : 0UL;
        msl_szr6_store_scalar(dst_u8, ulong(gid), align_b, u, be);
        return;
    }

    for (uint part = 0u; part < n_parts; ++part) {
        ulong slot = ulong(gid) * ulong(n_parts) + ulong(part);
        uint  fb   = f32_rec_u32[slot];
        ulong out_v = 0UL;
        if (dt == SCAR_ZARR_DT_F16) {
            out_v = ulong(scar_core_f32_to_f16_bits(as_type<float>(fb)));
        } else if (dt == SCAR_ZARR_DT_F32 || dt == SCAR_ZARR_DT_C64) {
            out_v = ulong(fb);
        } else if (dt == SCAR_ZARR_DT_F64 || dt == SCAR_ZARR_DT_C128) {
            out_v = scar_core_f32_ldexp_to_f64_bits(as_type<float>(fb), eff_exp2, 1);
        }
        msl_szr6_store_scalar(dst_u8, slot, align_b, out_v, be);
    }
}

/* SZR6 v2 Parallel Patch Overlay (EXACT_ELEM_U64 modular delta + F64_PATCH exact overwrite) */
kernel void scar_metal_szr6_v2_apply_patches_kernel(
    device const uchar* src_blob        [[buffer(0)]],
    device uchar*       dst_u8          [[buffer(1)]],
    constant ScarMslSzr6UnpackParams& P [[buffer(2)]],
    uint gid                            [[thread_position_in_grid]]
) {
    if (gid >= P.num_patches) return;
    device const ScarMslZarrPatchEntryU64* patches = (device const ScarMslZarrPatchEntryU64*)(src_blob + P.patch_offset);
    ScarMslZarrPatchEntryU64 pe = patches[gid];
    uint  ei      = pe.elem_idx;
    ulong payload = pe.payload_u64;
    uint  dt      = P.dtype_u32;
    int   be      = (P.dst_big_endian != 0u) ? 1 : 0;
    uint  align_b = scar_core_zarr_dtype_natural_align(dt);
    ulong f_lim   = (scar_core_zarr_dtype_is_complex(dt) != 0) ? (ulong(P.numel) * 2UL) : ulong(P.numel);

    if ((P.zflags & SCAR_ZND_FLAG_EXACT_ELEM_U64) != 0u) {
        if (ulong(ei) >= ulong(P.numel)) return;
        ulong cur = 0UL;
        if (align_b == 1u) {
            cur = (dt == SCAR_ZARR_DT_BOOL) ? ((dst_u8[ei] != uchar(0u)) ? 1UL : 0UL) : ulong(dst_u8[ei]);
        } else if (align_b == 2u) {
            cur = ulong(scar_core_maybe_bswap16_u32(uint(((device ushort*)dst_u8)[ei]), be));
        } else if (align_b == 4u) {
            cur = ulong(scar_core_maybe_bswap32(((device uint*)dst_u8)[ei], be));
        } else if (align_b == 8u) {
            cur = scar_core_maybe_bswap64(((device ulong*)dst_u8)[ei], be);
        }
        ulong res = cur + payload;
        if (dt == SCAR_ZARR_DT_BOOL) res = (res != 0UL) ? 1UL : 0UL;
        msl_szr6_store_scalar(dst_u8, ulong(ei), align_b, res, be);
    } else if ((P.zflags & SCAR_ZND_FLAG_F64_PATCH) != 0u) {
        if (ulong(ei) >= f_lim) return;
        msl_szr6_store_scalar(dst_u8, ulong(ei), align_b, payload, be);
    }
}

/* ============================================================================
 * 16. Round P5: Full End-to-End GPU Scientific Encode (SC2DSCAR v2 & SCARNDv1)
 *     FTZ-Immune IEEE-754 Total-Order Bitonic Median Infill, 600-Decade Ruiz
 *     Bilateral 2^E + FP16 Equilibration, Pad64, RecBits & 3D Spectral Gram
 * ============================================================================ */

inline uint msl_median_pair_f32_bits(uint lo_u, uint hi_u) {
    int ea = 0, eb = 0;
    float ma = msl_frexp_ieee_bits(lo_u, ea);
    float mb = msl_frexp_ieee_bits(hi_u, eb);
    MslDdExp a; a.v = float2(ma, 0.0f); a.e = ((lo_u & 0x7FFFFFFFu) != 0u) ? (ea - 1) : 0;
    MslDdExp b; b.v = float2(mb, 0.0f); b.e = ((hi_u & 0x7FFFFFFFu) != 0u) ? (eb - 1) : 0;
    return msl_dd_exp_to_f32_bits(msl_dd_exp_add(a, b));
}

/* Fused Step 1: Classify G0 / zmask / nzero / nanmask + Local Bitonic Median Infill + Row/Col Amax (64T/TG) */
kernel void scar_metal_sci2d_enc_classify_infill_amax_kernel(
    device const uint*                 src_u32       [[buffer(0)]],
    device uint*                       x_work_u32    [[buffer(1)]],
    device uchar*                      block_is_g0   [[buffer(2)]],
    device ulong*                      block_zmask   [[buffer(3)]],
    device ulong*                      block_nzero   [[buffer(4)]],
    device ulong*                      block_nan     [[buffer(5)]],
    device atomic_uint*                row_amax_u32  [[buffer(6)]],
    device atomic_uint*                col_amax_u32  [[buffer(7)]],
    device atomic_uint*                meta_counts   [[buffer(8)]], /* [3]: {partial_z, neg_zero, nan} */
    constant ScarMslSci2DEncPrepParams& P            [[buffer(9)]],
    uint tg_pos  [[threadgroup_position_in_grid]],
    uint num_tgs [[threadgroups_per_grid]],
    uint tid     [[thread_index_in_threadgroup]]
) {
    if (tid >= 64u) return;
    threadgroup ulong s_zm[2];
    threadgroup ulong s_nzm[2];
    threadgroup ulong s_nm[2];
    threadgroup uint  s_nz[2];
    threadgroup uint  s_sort[64];
    threadgroup uint  s_ured[4];

    const uint simd_id = tid >> 5;
    const uint lane    = tid & 31u;

    for (uint blk = tg_pos; blk < P.num_blocks; blk += num_tgs) {
        uint r     = blk / P.blocks_per_row;
        uint cb    = blk - r * P.blocks_per_row;
        uint c0    = cb << 6;
        uint valid = (c0 + 64u <= P.cols) ? 64u : (P.cols - c0);
        ulong idx  = ulong(r) * ulong(P.cols) + ulong(c0 + tid);

        uint raw_b = (tid < valid) ? src_u32[idx] : 0u;
        uint abs_b = raw_b & 0x7FFFFFFFu;
        bool in_v  = (tid < valid);
        bool is_pz = in_v && (raw_b == 0x00000000u);
        bool is_nz0= in_v && (raw_b == SCAR_IEEE_F32_NEG_ZERO_BITS);
        bool is_zm = is_pz || is_nz0;
        bool is_nm = in_v && (abs_b > 0x7F800000u);
        bool is_inf= in_v && (abs_b == 0x7F800000u);
        bool is_fin_nz = in_v && !is_zm && !is_nm && !is_inf;

        uint lo_zm  = simd_or((simd_id == 0u && is_zm)  ? (1u << lane) : 0u);
        uint hi_zm  = simd_or((simd_id == 1u && is_zm)  ? (1u << lane) : 0u);
        uint lo_nzm = simd_or((simd_id == 0u && is_nz0) ? (1u << lane) : 0u);
        uint hi_nzm = simd_or((simd_id == 1u && is_nz0) ? (1u << lane) : 0u);
        uint lo_nm  = simd_or((simd_id == 0u && is_nm)  ? (1u << lane) : 0u);
        uint hi_nm  = simd_or((simd_id == 1u && is_nm)  ? (1u << lane) : 0u);
        uint nzc_s  = simd_sum(is_fin_nz ? 1u : 0u);

        if (lane == 0u) {
            s_zm[simd_id]  = (simd_id == 0u) ? ulong(lo_zm)  : (ulong(hi_zm)  << 32);
            s_nzm[simd_id] = (simd_id == 0u) ? ulong(lo_nzm) : (ulong(hi_nzm) << 32);
            s_nm[simd_id]  = (simd_id == 0u) ? ulong(lo_nm)  : (ulong(hi_nm)  << 32);
            s_nz[simd_id]  = nzc_s;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        ulong zm     = s_zm[0]  | s_zm[1];
        ulong nzm    = s_nzm[0] | s_nzm[1];
        ulong nm     = s_nm[0]  | s_nm[1];
        uint  nz_cnt = s_nz[0]  + s_nz[1];

        uchar is_g0 = (nz_cnt == 0u) ? uchar(1u) : uchar(0u);
        ulong eff_zm  = (is_g0 == 0u && P.preserve_exact_zeros != 0u) ? zm : 0UL;
        ulong eff_nzm = (is_g0 != 0u || eff_zm != 0UL) ? nzm : 0UL;
        ulong infill_mask = (is_g0 == 0u) ? (eff_zm | nm) : 0UL;

        uint w_bits = is_fin_nz ? raw_b : 0u;
        if (infill_mask != 0UL) {
            /* 6-stage bitonic sort over exact IEEE-754 total-order uint keys (FTZ-immune!) */
            s_sort[tid] = is_fin_nz ? scar_core_f32_bits_to_total_order(raw_b) : 0xFFFFFFFFu;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint k_sz = 2u; k_sz <= 64u; k_sz <<= 1) {
                for (uint j_st = k_sz >> 1; j_st > 0u; j_st >>= 1) {
                    uint ixj = tid ^ j_st;
                    if (ixj > tid) {
                        uint a = s_sort[tid];
                        uint b = s_sort[ixj];
                        bool asc = ((tid & k_sz) == 0u);
                        if ((asc && a > b) || (!asc && a < b)) {
                            s_sort[tid] = b;
                            s_sort[ixj] = a;
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
            uint fill_b = 0u;
            if ((nz_cnt & 1u) != 0u) {
                fill_b = scar_core_total_order_to_f32_bits(s_sort[nz_cnt >> 1]);
            } else {
                uint lo_b = scar_core_total_order_to_f32_bits(s_sort[(nz_cnt >> 1) - 1u]);
                uint hi_b = scar_core_total_order_to_f32_bits(s_sort[nz_cnt >> 1]);
                fill_b = msl_median_pair_f32_bits(lo_b, hi_b);
            }
            if (in_v && (((infill_mask >> tid) & 1UL) != 0UL)) {
                w_bits = fill_b;
            }
        }

        if (in_v) {
            x_work_u32[idx] = w_bits;
        }
        uint w_abs = in_v ? (w_bits & 0x7FFFFFFFu) : 0u;
        uint row_blk_max = msl_tg_reduce_max_uint(w_abs, s_ured, tid, 64u);
        if (tid == 0u) {
            block_is_g0[blk] = is_g0;
            block_zmask[blk] = eff_zm;
            block_nzero[blk] = eff_nzm;
            block_nan[blk]   = nm;
            if (eff_zm != 0UL)  atomic_fetch_add_explicit(&meta_counts[0], 1u, memory_order_relaxed);
            if (eff_nzm != 0UL) atomic_fetch_add_explicit(&meta_counts[1], 1u, memory_order_relaxed);
            if (nm != 0UL)      atomic_fetch_add_explicit(&meta_counts[2], 1u, memory_order_relaxed);
            if (row_blk_max != 0u) {
                uint cur_r = atomic_load_explicit(&row_amax_u32[r], memory_order_relaxed);
                if (row_blk_max > cur_r) {
                    atomic_fetch_max_explicit(&row_amax_u32[r], row_blk_max, memory_order_relaxed);
                }
            }
        }
        if (w_abs != 0u) {
            uint c = c0 + tid;
            uint cur_c = atomic_load_explicit(&col_amax_u32[c], memory_order_relaxed);
            if (w_abs > cur_c) {
                atomic_fetch_max_explicit(&col_amax_u32[c], w_abs, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

#define SCAR_MSL_RUIZ_KEY_EXP_BIAS   1024
#define SCAR_MSL_RUIZ_KEY_EXP_MAX    2047
#define SCAR_MSL_RUIZ_KEY_MANT_BITS  21u
#define SCAR_MSL_RUIZ_KEY_MANT_MASK  0x1FFFFFu
#define SCAR_MSL_RUIZ_KEY_F32_SHIFT  2u

/* FTZ-immune Ruiz 2^E + FP16 equilibration from normalized (m_in in [0.5, 1.0), e_in) with optional [0.25, 4.0] deadband */
inline void msl_ruiz_equilibrate_from_exp_mant(
    float m_in,
    int e_in,
    bool use_deadband,
    thread ushort& out_m_f16,
    thread short& out_exp2,
    thread float& out_m_q
) {
    if (!(m_in > 0.0f) || !scar_core_isfinite_f32(m_in)) {
        out_m_f16 = SCAR_FP16_ONE_BITS;
        out_exp2  = short(0);
        out_m_q   = 1.0f;
        return;
    }
    /* Exact [0.25, 4.0] identity deadband: 0.25 = 0.5 * 2^-1, 4.0 = 0.5 * 2^+3 */
    if (use_deadband && ((e_in >= -1 && e_in <= 2) || (e_in == 3 && m_in == 0.5f))) {
        out_m_f16 = SCAR_FP16_ONE_BITS;
        out_exp2  = short(0);
        out_m_q   = 1.0f;
        return;
    }
    float m = m_in * 2.0f; /* [1.0, 2.0) */
    int   e = e_in - 1;
    if (e < -300) { e = -300; m = 1.0f; }
    if (e >  130) { e =  130; m = 2.0f - (1.0f / 1024.0f); }
    ushort mf = scar_core_f32_to_f16_bits(m);
    if (mf >= SCAR_FP16_TWO_BITS) {
        if (e < 130) { ++e; mf = SCAR_FP16_ONE_BITS; }
        else { mf = SCAR_FP16_MAX_LT2_BITS; }
    }
    if (mf < SCAR_FP16_ONE_BITS) mf = SCAR_FP16_ONE_BITS;
    out_m_f16 = mf;
    out_exp2  = short(e);
    out_m_q   = msl_f16_to_f32(mf);
}

/* Step 2 Pass-1 Ruiz on GPU (1 TG x 256T): Zero-Sync col_first spread decision -> meta_counts[3] + Pass-1 axis */
kernel void scar_metal_sci2d_enc_ruiz_pass1_kernel(
    device const uint*                 row_amax_u32 [[buffer(0)]],
    device const uint*                 col_amax_u32 [[buffer(1)]],
    device uint*                       meta_counts  [[buffer(2)]],
    device ushort*                     row_m_f16    [[buffer(3)]],
    device short*                      row_exp2     [[buffer(4)]],
    device float*                      row_m_q      [[buffer(5)]],
    device ushort*                     col_m_f16    [[buffer(6)]],
    device short*                      col_exp2     [[buffer(7)]],
    device float*                      col_m_q      [[buffer(8)]],
    constant ScarMslSci2DEncPrepParams& P           [[buffer(9)]],
    uint tid [[thread_index_in_threadgroup]]
) {
    if (tid >= SCAR_GPU_1D_BLOCK_256) return;
    threadgroup uint s_ured[8];
    threadgroup uint s_cf;

    uint r_max_loc = 0u, r_min_loc = 0x7FFFFFFFu;
    for (uint r = tid; r < P.rows; r += SCAR_GPU_1D_BLOCK_256) {
        uint v = row_amax_u32[r] & 0x7FFFFFFFu;
        if (v > 0u && v < 0x7F800000u) {
            if (v > r_max_loc) r_max_loc = v;
            if (v < r_min_loc) r_min_loc = v;
        }
    }
    uint c_max_loc = 0u, c_min_loc = 0x7FFFFFFFu;
    for (uint c = tid; c < P.cols; c += SCAR_GPU_1D_BLOCK_256) {
        uint v = col_amax_u32[c] & 0x7FFFFFFFu;
        if (v > 0u && v < 0x7F800000u) {
            if (v > c_max_loc) c_max_loc = v;
            if (v < c_min_loc) c_min_loc = v;
        }
    }
    uint r_max_u = msl_tg_reduce_max_uint(r_max_loc, s_ured, tid, SCAR_GPU_1D_BLOCK_256);
    uint r_min_u = msl_tg_reduce_min_uint(r_min_loc, s_ured, tid, SCAR_GPU_1D_BLOCK_256);
    uint c_max_u = msl_tg_reduce_max_uint(c_max_loc, s_ured, tid, SCAR_GPU_1D_BLOCK_256);
    uint c_min_u = msl_tg_reduce_min_uint(c_min_loc, s_ured, tid, SCAR_GPU_1D_BLOCK_256);

    if (tid == 0u) {
        float rm_sp = 0.5f, cm_sp = 0.5f;
        int   re_sp = 1,    ce_sp = 1;
        if (r_max_u > 0u && r_min_u < 0x7F800000u) {
            int ema = 0, emi = 0, er = 0;
            float mma = msl_frexp_ieee_bits(r_max_u, ema);
            float mmi = msl_frexp_ieee_bits(r_min_u, emi);
            rm_sp = msl_frexp_ieee_bits(as_type<uint>(mma / mmi), er);
            re_sp = ema - emi + er;
        }
        if (c_max_u > 0u && c_min_u < 0x7F800000u) {
            int ema = 0, emi = 0, er = 0;
            float mma = msl_frexp_ieee_bits(c_max_u, ema);
            float mmi = msl_frexp_ieee_bits(c_min_u, emi);
            cm_sp = msl_frexp_ieee_bits(as_type<uint>(mma / mmi), er);
            ce_sp = ema - emi + er;
        }
        int th_e = 0;
        float th_m = msl_frexp_ieee_bits(as_type<uint>(SCAR_BSCALE_SPLIT_THRESH_F32), th_e);
        bool col_gt_thr = (ce_sp > th_e) || (ce_sp == th_e && cm_sp > th_m);
        bool col_gt_row = (ce_sp > re_sp) || (ce_sp == re_sp && cm_sp > rm_sp);
        uint cf = (col_gt_thr && col_gt_row) ? 1u : 0u;
        meta_counts[3] = cf;
        s_cf = cf;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (s_cf != 0u) {
        for (uint c = tid; c < P.cols; c += SCAR_GPU_1D_BLOCK_256) {
            int ec = 0;
            float mc = msl_frexp_ieee_bits(col_amax_u32[c] & 0x7FFFFFFFu, ec);
            ushort mf; short ef; float mq;
            msl_ruiz_equilibrate_from_exp_mant(mc, ec, false, mf, ef, mq);
            col_m_f16[c] = mf; col_exp2[c] = ef; col_m_q[c] = mq;
        }
    } else {
        for (uint r = tid; r < P.rows; r += SCAR_GPU_1D_BLOCK_256) {
            int er = 0;
            float mr = msl_frexp_ieee_bits(row_amax_u32[r] & 0x7FFFFFFFu, er);
            ushort mf; short ef; float mq;
            msl_ruiz_equilibrate_from_exp_mant(mr, er, false, mf, ef, mq);
            row_m_f16[r] = mf; row_exp2[r] = ef; row_m_q[r] = mq;
        }
    }
}

/* Step 2 Pass-2 Ruiz Scaled Axis Amax (600-decade FTZ-immune monotonic 32-bit key, Zero-Sync GPU col_first) */
kernel void scar_metal_sci2d_enc_ruiz_pass2_amax_kernel(
    device const uint*                 x_work_u32   [[buffer(0)]],
    device const float*                row_m_q      [[buffer(1)]],
    device const short*                row_exp2     [[buffer(2)]],
    device const uint*                 row_amax_u32 [[buffer(3)]],
    device const float*                col_m_q      [[buffer(4)]],
    device const short*                col_exp2     [[buffer(5)]],
    device const uint*                 col_amax_u32 [[buffer(6)]],
    device const uint*                 meta_counts  [[buffer(7)]],
    device atomic_uint*                axis2_amax_enc [[buffer(8)]],
    constant ScarMslSci2DEncPrepParams& P           [[buffer(9)]],
    uint gid     [[thread_position_in_grid]],
    uint gstride [[threads_per_grid]]
) {
    uint col_first = meta_counts[3];
    ulong numel = ulong(P.rows) * ulong(P.cols);
    for (ulong idx = ulong(gid); idx < numel; idx += ulong(gstride)) {
        uint w_u = x_work_u32[idx];
        uint abs_u = w_u & 0x7FFFFFFFu;
        if (abs_u == 0u || abs_u >= 0x7F800000u) continue;

        uint r = uint(idx / ulong(P.cols));
        uint c = uint(idx - ulong(r) * ulong(P.cols));
        uint a1 = (col_first != 0u) ? c : r;
        uint a2 = (col_first != 0u) ? r : c;
        uint a1_amax = (col_first != 0u) ? col_amax_u32[a1] : row_amax_u32[a1];
        if (a1_amax == 0u) continue;

        float a1_mq = (col_first != 0u) ? col_m_q[a1] : row_m_q[a1];
        int   a1_e2 = int((col_first != 0u) ? col_exp2[a1] : row_exp2[a1]);
        int ew = 0, er = 0;
        float mw = msl_frexp_ieee_bits(abs_u, ew);
        float rat = mw / a1_mq;
        float mr = msl_frexp_ieee_bits(as_type<uint>(rat), er);
        int e_tot = ew - a1_e2 + er;
        int e_bias = clamp(e_tot + SCAR_MSL_RUIZ_KEY_EXP_BIAS, 1, SCAR_MSL_RUIZ_KEY_EXP_MAX);
        uint m21 = (as_type<uint>(mr) & 0x007FFFFFu) >> SCAR_MSL_RUIZ_KEY_F32_SHIFT;
        uint enc = (uint(e_bias) << SCAR_MSL_RUIZ_KEY_MANT_BITS) | m21;

        uint cur = atomic_load_explicit(&axis2_amax_enc[a2], memory_order_relaxed);
        if (enc > cur) {
            atomic_fetch_max_explicit(&axis2_amax_enc[a2], enc, memory_order_relaxed);
        }
    }
}

/* Step 2 Pass-2 Finalize on GPU (1 TG x 256T): Zero-Sync decode 32-bit key + deadband [0.25, 4.0] */
kernel void scar_metal_sci2d_enc_ruiz_pass2_finalize_kernel(
    device const uint*                 axis2_amax_enc [[buffer(0)]],
    device const uint*                 meta_counts    [[buffer(1)]],
    device ushort*                     row_m_f16      [[buffer(2)]],
    device short*                      row_exp2       [[buffer(3)]],
    device float*                      row_m_q        [[buffer(4)]],
    device ushort*                     col_m_f16      [[buffer(5)]],
    device short*                      col_exp2       [[buffer(6)]],
    device float*                      col_m_q        [[buffer(7)]],
    constant ScarMslSci2DEncPrepParams& P             [[buffer(8)]],
    uint tid [[thread_index_in_threadgroup]]
) {
    if (tid >= SCAR_GPU_1D_BLOCK_256) return;
    uint col_first = meta_counts[3];
    uint n_a2 = (col_first != 0u) ? P.rows : P.cols;
    for (uint a2 = tid; a2 < n_a2; a2 += SCAR_GPU_1D_BLOCK_256) {
        uint enc = axis2_amax_enc[a2];
        float ma = 0.0f;
        int   ea = 0;
        if (enc != 0u) {
            ea = int(enc >> SCAR_MSL_RUIZ_KEY_MANT_BITS) - SCAR_MSL_RUIZ_KEY_EXP_BIAS;
            uint m23 = (enc & SCAR_MSL_RUIZ_KEY_MANT_MASK) << SCAR_MSL_RUIZ_KEY_F32_SHIFT;
            ma = as_type<float>(0x3F000000u | m23);
        }
        ushort mf; short ef; float mq;
        msl_ruiz_equilibrate_from_exp_mant(ma, ea, col_first != 0u, mf, ef, mq);
        if (col_first != 0u) {
            row_m_f16[a2] = mf; row_exp2[a2] = ef; row_m_q[a2] = mq;
        } else {
            col_m_f16[a2] = mf; col_exp2[a2] = ef; col_m_q[a2] = mq;
        }
    }
}

/* Step 2 Apply Bilateral Ruiz 2^E + FP16 Directly into Padded [num_blocks * 64] Buffer (0 host repacking!)
 * Also applies mean tail-padding for valid < 64 & masked lanes, computes per-block FP16 DC mean,
 * and atomically accumulates scale-invariant Q8 auto-gate stats into meta_counts[4..6]. */
kernel void scar_metal_sci2d_enc_ruiz_apply_pad64_kernel(
    device const uint*                 x_work_u32       [[buffer(0)]],
    device const uchar*                block_is_g0      [[buffer(1)]],
    device const ulong*                block_zmask      [[buffer(2)]],
    device const ulong*                block_nan        [[buffer(3)]],
    device const float*                row_m_q          [[buffer(4)]],
    device const short*                row_exp2         [[buffer(5)]],
    device const uint*                 row_amax_u32     [[buffer(6)]],
    device const float*                col_m_q          [[buffer(7)]],
    device const short*                col_exp2         [[buffer(8)]],
    device const uint*                 col_amax_u32     [[buffer(9)]],
    device uint*                       out_blk64_u      [[buffer(10)]],
    device ushort*                     out_blk_means    [[buffer(11)]],
    device atomic_uint*                meta_counts      [[buffer(12)]],
    constant ScarMslSci2DEncPrepParams& P               [[buffer(13)]],
    uint tg_pos  [[threadgroup_position_in_grid]],
    uint num_tgs [[threadgroups_per_grid]],
    uint tid     [[thread_index_in_threadgroup]]
) {
    if (tid >= 64u) return;
    threadgroup float s_eq[64];
    threadgroup float s_sum[64];
    threadgroup float s_tot[64];
    threadgroup uint  s_cnt[64];

    for (uint blk = tg_pos; blk < P.num_blocks; blk += num_tgs) {
        uint r     = blk / P.blocks_per_row;
        uint cb    = blk - r * P.blocks_per_row;
        uint c0    = cb << 6;
        uint valid = (c0 + 64u <= P.cols) ? 64u : (P.cols - c0);
        bool is_g0 = (block_is_g0[blk] != 0u);
        ulong skip = is_g0 ? ~0UL : (block_zmask[blk] | block_nan[blk]);
        bool active_lane = (!is_g0 && tid < valid && (((skip >> tid) & 1UL) == 0UL));

        float eq_v = 0.0f;
        if (active_lane && row_amax_u32[r] != 0u) {
            uint c = c0 + tid;
            if (col_amax_u32[c] != 0u) {
                uint w_u = x_work_u32[ulong(r) * ulong(P.cols) + ulong(c)];
                if ((w_u & 0x7FFFFFFFu) != 0u) {
                    int ew = 0;
                    float mw = msl_frexp_ieee_bits(w_u, ew);
                    float q  = mw / (row_m_q[r] * col_m_q[c]);
                    int tot_e = int(row_exp2[r]) + int(col_exp2[c]);
                    eq_v = msl_ldexp_2e_ftz_safe(q, ew - tot_e);
                }
            }
        }
        s_eq[tid]  = eq_v;
        s_sum[tid] = active_lane ? eq_v : 0.0f;
        s_tot[tid] = active_lane ? (eq_v * eq_v) : 0.0f;
        s_cnt[tid] = active_lane ? 1u : 0u;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint stride = 32u; stride > 0u; stride >>= 1u) {
            if (tid < stride) {
                s_sum[tid] += s_sum[tid + stride];
                s_tot[tid] += s_tot[tid + stride];
                s_cnt[tid] += s_cnt[tid + stride];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        uint cnt = s_cnt[0];
        float mu_f = (cnt > 0u) ? msl_sanitize_f32(s_sum[0] / float(cnt)) : 0.0f;
        float out_v = active_lane ? s_eq[tid] : (is_g0 ? 0.0f : mu_f);
        out_blk64_u[ulong(blk) * 64UL + tid] = as_type<uint>(out_v);

        if (tid == 0u) {
            ushort mu_h = ushort(0u);
            if (!is_g0 && cnt > 0u && P.allow_block_mean != 0u) {
                uint h32 = scar_core_sci2d_quant_mean_f16_f32(mu_f);
                atomic_fetch_add_explicit(&meta_counts[5], 1u, memory_order_relaxed);
                uint q8 = 0u;
                int dc_ok = scar_core_sci2d_blkmean_eval_dc_f32(s_sum[0], s_tot[0], cnt, h32, &q8);
                if (q8 > 0u) {
                    /* Exact 64-bit atomic carry accumulation into (meta_counts[4] lo32, meta_counts[6] hi32) */
                    uint old_lo = atomic_fetch_add_explicit(&meta_counts[4], q8, memory_order_relaxed);
                    if (old_lo > (0xFFFFFFFFu - q8)) {
                        atomic_fetch_add_explicit(&meta_counts[6], 1u, memory_order_relaxed);
                    }
                }
                mu_h = (dc_ok != 0) ? ushort(h32) : ushort(0u);
            }
            out_blk_means[blk] = mu_h;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

/* Step 2b Zero-Sync Auto-Gated Block-64 DC Centering (runs in the same command buffer!) */
kernel void scar_metal_sci2d_enc_center_blk64_kernel(
    device const uchar*                block_is_g0      [[buffer(0)]],
    device const ulong*                block_zmask      [[buffer(1)]],
    device const ulong*                block_nan        [[buffer(2)]],
    device uint*                       io_blk64_u       [[buffer(3)]],
    device ushort*                     io_blk_means     [[buffer(4)]],
    device uint*                       meta_counts      [[buffer(5)]],
    constant ScarMslSci2DEncPrepParams& P               [[buffer(6)]],
    uint tg_pos  [[threadgroup_position_in_grid]],
    uint num_tgs [[threadgroups_per_grid]],
    uint tid     [[thread_index_in_threadgroup]]
) {
    if (tid >= 64u) return;
    ulong dc_q8_sum64 = (ulong(meta_counts[6]) << 32) | ulong(meta_counts[4]);
    bool do_mean = (P.allow_block_mean != 0u &&
                    scar_core_sci2d_blkmean_q8_gate_passes_u64(dc_q8_sum64, ulong(meta_counts[5])) != 0);
    if (tg_pos == 0u && tid == 0u) {
        meta_counts[7] = do_mean ? 1u : 0u;
    }
    for (uint blk = tg_pos; blk < P.num_blocks; blk += num_tgs) {
        if (!do_mean) {
            if (tid == 0u) io_blk_means[blk] = ushort(0u);
            continue;
        }
        if (block_is_g0[blk] != 0u) {
            if (tid == 0u) io_blk_means[blk] = ushort(0u);
            continue;
        }
        uint r     = blk / P.blocks_per_row;
        uint cb    = blk - r * P.blocks_per_row;
        uint c0    = cb << 6;
        uint valid = (c0 + 64u <= P.cols) ? 64u : (P.cols - c0);
        ulong skip = block_zmask[blk] | block_nan[blk];
        bool active_lane = (tid < valid && (((skip >> tid) & 1UL) == 0UL));
        float mu_q = scar_core_f16_bits_to_f32(uint(io_blk_means[blk]));
        float v = active_lane ? msl_sanitize_f32(as_type<float>(io_blk64_u[ulong(blk) * 64UL + tid]) - mu_q) : 0.0f;
        io_blk64_u[ulong(blk) * 64UL + tid] = as_type<uint>(v);
    }
}

/* Step 5 Reconstruct Exact IEEE-754 rec_bits Directly from (codes, scales, block_means, LUT, signs64, deq) —
 * 100% immune to FP32 subnormal truncation & 0-ULP bit-identical to CPU/CUDA/Metal decoders! */
kernel void scar_metal_sci2d_enc_rec_bits_kernel(
    device const uchar*               codes_u8    [[buffer(0)]],
    device const uint*                scales_u32  [[buffer(1)]],
    device const ushort*              blk_means   [[buffer(2)]],
    device const uint*                meta_counts [[buffer(3)]],
    device const float*               e8_lut      [[buffer(4)]],
    device const float*               d4_lut      [[buffer(5)]],
    device const float*               signs64     [[buffer(6)]],
    device const uchar*               block_is_g0 [[buffer(7)]],
    device const ulong*               block_zmask [[buffer(8)]],
    device const ulong*               block_nzero [[buffer(9)]],
    device const ulong*               block_nan   [[buffer(10)]],
    device const ushort*              row_m_f16   [[buffer(11)]],
    device const short*               row_exp2    [[buffer(12)]],
    device const ushort*              col_m_f16   [[buffer(13)]],
    device const short*               col_exp2    [[buffer(14)]],
    device uint*                      out_rec_u32 [[buffer(15)]],
    constant ScarMslSci2DEncRecParams& P          [[buffer(16)]],
    uint tg_pos  [[threadgroup_position_in_grid]],
    uint num_tgs [[threadgroups_per_grid]],
    uint tid     [[thread_index_in_threadgroup]]
) {
    if (tid >= 64u) return;
    threadgroup float s_buf[64];
    const float sg = signs64[tid];
    const bool use_bm = (meta_counts[7] != 0u);

    for (uint blk = tg_pos; blk < P.num_blocks; blk += num_tgs) {
        uint r     = blk / P.blocks_per_row;
        uint cb    = blk - r * P.blocks_per_row;
        uint c0    = cb << 6;
        uint valid = (c0 + 64u <= P.cols) ? 64u : (P.cols - c0);

        uint bs_raw = scales_u32[blk];
        bool bs_pos = (scar_core_f32_bits_is_pos_finite(bs_raw) != 0);
        ushort mu_h = use_bm ? blk_means[blk] : ushort(0u);
        bool mu_nz  = (scar_core_f16_is_finite_nonzero(uint(mu_h)) != 0);
        bool is_g0  = (block_is_g0[blk] != 0u) || (!bs_pos && !mu_nz);

        float v_lat = 0.0f;
        if (!is_g0 && bs_pos) {
            float cw = 0.0f;
            if (P.codec_mode == SCAR_SCI2D_CODEC_GOSSET_E8) {
                uchar code = codes_u8[ulong(blk) * 8UL + (tid >> 3)];
                cw = e8_lut[uint(code) * 8u + (tid & 7u)];
            } else {
                uchar code = codes_u8[ulong(blk) * 16UL + (tid >> 2)];
                cw = msl_sanitize_f32(d4_lut[uint(code) * 4u + (tid & 3u)]);
            }
            s_buf[tid] = cw;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            msl_fwht64_tg(s_buf, tid);
            v_lat = s_buf[tid] * sg;
        }
        if (tid < valid) {
            uint c = c0 + tid;
            ulong zm  = block_zmask[blk];
            ulong nzm = block_nzero[blk];
            ulong nm  = block_nan[blk];
            uint rb = 0u;
            if (((nm >> tid) & 1UL) != 0UL) {
                rb = SCAR_IEEE_F32_QNAN_BITS;
            } else if (is_g0 || (((zm >> tid) & 1UL) != 0UL)) {
                rb = (((nzm >> tid) & 1UL) != 0UL) ? SCAR_IEEE_F32_NEG_ZERO_BITS : 0x00000000u;
            } else if (!mu_nz) {
                float rv = msl_unscale_bilateral_prod_2e_f32(v_lat, bs_raw, row_m_f16[r], int(row_exp2[r]), col_m_f16[c], int(col_exp2[c]));
                rb = as_type<uint>(rv);
            } else {
                float lat_m = 0.0f;
                int lat_e = 0;
                if (bs_pos) {
                    msl_sci2d_frexp_prod_f32(v_lat, bs_raw, lat_m, lat_e);
                }
                float mu_f = scar_core_f16_bits_to_f32(uint(mu_h));
                int mu_e = 0;
                float mu_m = msl_frexp_ieee_bits(as_type<uint>(mu_f), mu_e);
                float eq_m = 0.0f;
                int eq_e = 0;
                msl_add_scaled_2e_f32(mu_m, mu_e, lat_m, lat_e, eq_m, eq_e);
                float rv = msl_unscale_bilateral_2e_f32(eq_m, row_m_f16[r], int(row_exp2[r]) + eq_e, col_m_f16[c], int(col_exp2[c]));
                rb = as_type<uint>(rv);
            }
            out_rec_u32[ulong(r) * ulong(P.cols) + ulong(c)] = rb;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

/* Round P5: 3D Spectral Gram G[i, j] = (gs1*gs2)^2 * sum_m W[i,m]*W[j,m] via 100% FTZ-immune MslDdExp */
kernel void scar_metal_nd_gram_kernel(
    device const float*          work_3d      [[buffer(0)]],
    device const ulong*          zfiber       [[buffer(1)]],
    device float4*               out_gram_dde [[buffer(2)]], /* [d0 * d0]: (v.x, v.y, as_type<float>(e), 0) */
    constant ScarMslNdGramParams& P           [[buffer(3)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint  tid    [[thread_index_in_threadgroup]]
) {
    uint i = tg_pos.y;
    uint j = tg_pos.x;
    if (i >= P.d0 || j >= P.d0 || j < i || tid >= SCAR_GPU_1D_BLOCK_256) return;

    float gs1 = as_type<float>(P.gs1_bits);
    float gs2 = as_type<float>(P.gs2_bits);
    ulong ms  = ulong(P.m_spatial);
    ulong stp = ulong(max(P.step_m, 1u));
    ulong n_samples = (ms + stp - 1UL) / stp;

    MslDdExp acc;
    acc.v = float2(0.0f, 0.0f);
    acc.e = 0;
    for (ulong s = ulong(tid); s < n_samples; s += ulong(SCAR_GPU_1D_BLOCK_256)) {
        ulong m = s * stp;
        if (P.has_zfiber != 0u && (((zfiber[m >> 6] >> (m & 63UL)) & 1UL) != 0UL)) continue;
        /* Pass raw FP32 directly into FTZ-immune msl_dd_exp_mul_f32 (zero subnormal wipeout!) */
        acc = msl_dd_exp_add(acc, msl_dd_exp_mul_f32(work_3d[ulong(i) * ms + m], work_3d[ulong(j) * ms + m]));
    }

    threadgroup float s_hi[8];
    threadgroup float s_lo[8];
    threadgroup int   s_exp[8];
    MslDdExp tot = msl_tg_reduce_sum_dd_exp(acc, s_hi, s_lo, s_exp, tid, SCAR_GPU_1D_BLOCK_256);
    if (tid == 0u) {
        tot = msl_dd_exp_mul_dd(tot, gs1);
        tot = msl_dd_exp_mul_dd(tot, gs2);
        tot = msl_dd_exp_mul_dd(tot, gs1);
        tot = msl_dd_exp_mul_dd(tot, gs2);
        float4 res = float4(tot.v.x, tot.v.y, as_type<float>(tot.e), 0.0f);
        out_gram_dde[ulong(i) * ulong(P.d0) + ulong(j)] = res;
        if (i != j) {
            out_gram_dde[ulong(j) * ulong(P.d0) + ulong(i)] = res;
        }
    }
}

/* Paper 0 Theorem 2(3): Gosset E8-MultiShell 0-ULP Block-64 encode + decode kernel (1.25 bpp).
 * Each 64-thread threadgroup processes one 64-element block (8 octades):
 *   - encodes each octade via scar_core_conway_sloane_encode_vec8_ms (codes in [0..240], 2-bit shell in [0..3])
 *   - packs the 8x2-bit shells into uint16_t via scar_core_e8_ms_pack_blk64
 *   - unpacks & reconstructs mu_g * LUT_E8[code_g] (0-ULP dyadic multipliers) into out_rec64. */
kernel void scar_metal_e8_ms_encode_decode_block64_kernel(
    device const float*  in_blocks64  [[buffer(0)]],
    device const float*  e8_lut256    [[buffer(1)]],
    device uchar*        out_codes8   [[buffer(2)]],
    device ushort*       out_shells16 [[buffer(3)]],
    device float*        out_rec64    [[buffer(4)]],
    constant uint&       num_blocks   [[buffer(5)]],
    uint                 tg_idx       [[threadgroup_position_in_grid]],
    uint                 tid          [[thread_index_in_threadgroup]]
) {
    if (tg_idx >= num_blocks) return;

    threadgroup float s_x[64];
    threadgroup uchar s_c[8];
    threadgroup uchar s_sh[8];
    threadgroup uint  s_packed;

    ulong base64 = ulong(tg_idx) * 64UL;
    if (tid < 64u) {
        s_x[tid] = msl_sanitize_f32(in_blocks64[base64 + ulong(tid)]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 8u) {
        float v8[8];
        uint o = tid << 3;
        for (uint k = 0u; k < 8u; ++k) {
            v8[k] = s_x[o + k];
        }
        uchar sh2 = 0u;
        uchar code = scar_core_conway_sloane_encode_vec8_ms(v8, &sh2);
        s_c[tid] = code;
        s_sh[tid] = sh2;
        out_codes8[ulong(tg_idx) * 8UL + ulong(tid)] = code;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        uchar sh_local[8];
        for (uint g = 0u; g < 8u; ++g) sh_local[g] = s_sh[g];
        uint pk = scar_core_e8_ms_pack_blk64(sh_local);
        s_packed = pk;
        out_shells16[tg_idx] = ushort(pk);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 64u) {
        uint oct  = tid >> 3;
        uint lane = tid & 7u;
        uint code = uint(s_c[oct]);
        uint sh2  = scar_core_e8_ms_unpack_octad(s_packed, oct);
        out_rec64[base64 + ulong(tid)] = (code != 0u && code <= 240u)
            ? (scar_core_e8_ms_shell_mul_f32(sh2) * e8_lut256[code * 8u + lane])
            : 0.0f;
    }
}

