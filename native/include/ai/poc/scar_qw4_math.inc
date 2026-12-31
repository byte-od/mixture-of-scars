/*
 * native/include/scar_qw4_math.inc
 *
 * Route-1 PoC (Qwen4-35B-SCache, Paper 2b) Single-Source Constants & Stateless
 * FP32/Integer Helpers shared identically across C11, C++20, NVIDIA CUDA, and
 * Apple Metal Shading Language (MSL).
 *
 * Strictly isolated from core / codec / titan translation units (Phase 1 DAG).
 * Universal Law-7 2^E, orthogonal duality, Tsallis-1.5, Local-16 BiorthogonalDualWheel,
 * and SC2DSCAR v2 primitives remain in native/include/core/scar_math_2e_core.inc.
 */

#ifndef SCAR_QW4_MATH_INC
#define SCAR_QW4_MATH_INC

#ifndef __METAL_VERSION__
#include "scar_math_2e.h"
#endif

#if defined(__cplusplus) && !defined(__METAL_VERSION__)
extern "C" {
#endif

#ifndef SCAR_M2E_FN
#define SCAR_QW4_MATH_OWNED_M2E 1
#ifdef __METAL_VERSION__
#define SCAR_M2E_FN          inline
#define SCAR_M2E_U32         uint
#define SCAR_M2E_U64         ulong
#define SCAR_M2E_THR_PTR(T)  thread T*
#define SCAR_M2E_F32_BITS    msl_f32_to_bits
#define SCAR_M2E_BITS_F32    msl_bits_to_f32
#define SCAR_M2E_SQRTF(x)    sqrt(x)
#else
#define SCAR_M2E_FN          SCAR_HD
#define SCAR_M2E_U32         uint32_t
#define SCAR_M2E_U64         uint64_t
#define SCAR_M2E_THR_PTR(T)  T*
#define SCAR_M2E_F32_BITS    scar_f32_to_bits
#define SCAR_M2E_BITS_F32    scar_bits_to_f32
#define SCAR_M2E_SQRTF(x)    sqrtf(x)
#endif
#endif /* SCAR_M2E_FN */

#define SCAR_MOE_MAX_TOPK                     8u
#define SCAR_QW4_VACUUM_TOKEN_SENTINEL        0xFFFFFFFFu

/* Wave 2C: Single-source PoC codec policy (SCAR_ENABLE_V1=0 allows Pareto v2/v3 frontier {1,2,5,6,7,9};
 * SCAR_ENABLE_V1=1 also allows legacy PoC modes {0=D4_VQ4, 3=TWISTED_DUAL_E8, 4=RACE4_TWISTED_E8, 8=HOLO4_E8H_14B}).
 * Paper 1 D4_VQ4 and libscar_codec scientific/Colab codecs remain 100% live in codec/. */
SCAR_M2E_FN int scar_core_qw4_codec_enabled(SCAR_M2E_U32 codec_mode) {
    if (codec_mode == (SCAR_M2E_U32)SCAR_SCI2D_CODEC_GOSSET_E8 ||
        codec_mode == (SCAR_M2E_U32)SCAR_SCI2D_CODEC_INT4_BLK64 ||
        codec_mode == (SCAR_M2E_U32)SCAR_SCI2D_CODEC_TWISTED_TRIPLE_E8 ||
        codec_mode == (SCAR_M2E_U32)SCAR_SCI2D_CODEC_JOINT_RACE4_E8 ||
        codec_mode == (SCAR_M2E_U32)SCAR_SCI2D_CODEC_E8H_12B ||
        codec_mode == (SCAR_M2E_U32)SCAR_SCI2D_CODEC_E8H_14B_PURE) {
        return 1;
    }
    if (scar_core_v1_enabled() &&
        (codec_mode == (SCAR_M2E_U32)SCAR_SCI2D_CODEC_D4_VQ4 ||
         codec_mode == (SCAR_M2E_U32)SCAR_SCI2D_CODEC_TWISTED_DUAL_E8 ||
         codec_mode == (SCAR_M2E_U32)SCAR_SCI2D_CODEC_RACE4_TWISTED_E8 ||
         codec_mode == (SCAR_M2E_U32)SCAR_SCI2D_CODEC_HOLO4_E8H_14B)) {
        return 1;
    }
    return 0;
}
/* Deterministic 64-bit prime-multiplier N-gram hash for PLE/Engram O(1) lookup (zero div-by-zero). */
SCAR_M2E_FN SCAR_M2E_U64 scar_core_engram_ngram_hash_u64(
    SCAR_M2E_U32 t0,
    SCAR_M2E_U32 t1,
    SCAR_M2E_U32 t2,
    SCAR_M2E_U32 ngram_n,
    SCAR_M2E_U64 m0,
    SCAR_M2E_U64 m1,
    SCAR_M2E_U64 m2,
    SCAR_M2E_U64 head_seed,
    SCAR_M2E_U64 mod_v
) {
    if (mod_v == (SCAR_M2E_U64)0ULL) return (SCAR_M2E_U64)0ULL;
    SCAR_M2E_U64 h = (SCAR_M2E_U64)t0 * m0;
    if (ngram_n >= (SCAR_M2E_U32)2u) h ^= (SCAR_M2E_U64)t1 * m1;
    if (ngram_n >= (SCAR_M2E_U32)3u) h ^= (SCAR_M2E_U64)t2 * m2;
    h ^= head_seed;
    return h % mod_v;
}
/* Canonical Qw4 SlidingRing/Biorth salience decay bounds [0.9f, 0.99999f] (prevents FP32 freeze & preserves 128k+). */
#define SCAR_QW4_SAL_DECAY_MIN_F32 0.9f
#define SCAR_QW4_SAL_DECAY_MAX_F32 0.99999f
SCAR_M2E_FN float scar_core_qw4_clamp_sal_decay_f32(float d) {
    if (!scar_core_isfinite_f32(d)) return 0.9995f;
    if (d < SCAR_QW4_SAL_DECAY_MIN_F32) return SCAR_QW4_SAL_DECAY_MIN_F32;
    if (d > SCAR_QW4_SAL_DECAY_MAX_F32) return SCAR_QW4_SAL_DECAY_MAX_F32;
    return d;
}
/* Wave S1 (B2): Full-head isotropic W_fast [256x256] uniform 2^E decay (tau = 8192 = 2^13, zero intra-head rotation). */
#define SCAR_QW4_WFAST_MAX_SUB_D         256u
#define SCAR_QW4_WFAST_UNIFORM_TAU_F32   8192.0f
SCAR_M2E_FN float scar_core_qw4_wfast_alpha_uniform_f32(void) {
    return scar_core_c1_decay_f32(1.0f / SCAR_QW4_WFAST_UNIFORM_TAU_F32);
}
/* Wave S1 (B4b): Pythagorean Law-7 2^E scale-invariant W_fast surprise in [0, 1]:
 * surp = clamp_1(sqrt(err2 / (vn2 + pn2))) with independent numerator & denominator 2^E exponent scaling
 * (100% AGX DAZ/FTZ-immune & underflow-free even on (1e-20f, FLT_MAX, 0) / (1e-42f, 1, 0) / (2^-126f, 1, 1);
 * fail-closed on NaN/+-Inf/negative in any arg; orthogonal -> 1.0f preserving Wave 2G-2 anti-freeze). */
SCAR_M2E_FN float scar_core_qw4_wfast_surp_2e_f32(float err2_s, float vn2_s, float pn2_s) {
    SCAR_M2E_U32 ue = SCAR_M2E_F32_BITS(err2_s);
    SCAR_M2E_U32 uv = SCAR_M2E_F32_BITS(vn2_s);
    SCAR_M2E_U32 up = SCAR_M2E_F32_BITS(pn2_s);
    if (!scar_core_f32_bits_is_pos_finite(ue)) return 0.0f;
    if ((uv & (SCAR_M2E_U32)0x7F800000u) == (SCAR_M2E_U32)0x7F800000u ||
        (up & (SCAR_M2E_U32)0x7F800000u) == (SCAR_M2E_U32)0x7F800000u) return 0.0f;
    if (((uv & (SCAR_M2E_U32)0x80000000u) != (SCAR_M2E_U32)0u && (uv & (SCAR_M2E_U32)0x7FFFFFFFu) != (SCAR_M2E_U32)0u) ||
        ((up & (SCAR_M2E_U32)0x80000000u) != (SCAR_M2E_U32)0u && (up & (SCAR_M2E_U32)0x7FFFFFFFu) != (SCAR_M2E_U32)0u)) {
        return 0.0f;
    }
    SCAR_M2E_U32 uv_ok = uv & (SCAR_M2E_U32)0x7FFFFFFFu;
    SCAR_M2E_U32 up_ok = up & (SCAR_M2E_U32)0x7FFFFFFFu;
    if (uv_ok == (SCAR_M2E_U32)0u && up_ok == (SCAR_M2E_U32)0u) return 1.0f;
    SCAR_M2E_U32 uden_max = (uv_ok >= up_ok) ? uv_ok : up_ok;
    int e_den = 0;
    (void)scar_core_frexp_ieee_bits(uden_max, &e_den);
    float vn_s = (uv_ok != (SCAR_M2E_U32)0u) ? scar_core_ldexp_bits_f32(SCAR_M2E_BITS_F32(uv_ok), -e_den) : 0.0f;
    float pn_s = (up_ok != (SCAR_M2E_U32)0u) ? scar_core_ldexp_bits_f32(SCAR_M2E_BITS_F32(up_ok), -e_den) : 0.0f;
    float den  = vn_s + pn_s; /* strictly in [0.5f, 2.0f): normal & AGX DAZ/FTZ-immune */
    if (!(den > 0.0f) || !scar_core_isfinite_f32(den)) return 1.0f;
    int ed_off = 0, ee = 0;
    float dm = scar_core_frexp_ieee_bits(SCAR_M2E_F32_BITS(den), &ed_off);
    float em = scar_core_frexp_ieee_bits(ue, &ee);
    if (!(dm > 0.0f) || !(em > 0.0f)) return 0.0f;
    int e_den_tot = e_den + ed_off;
    if (ee > e_den_tot || (ee == e_den_tot && em >= dm)) return 1.0f;
    int diff_e = ee - e_den_tot; /* strictly <= 0 */
    float q = em / dm;           /* strictly in (0.5f, 2.0f): normal */
    if ((diff_e & 1) != 0) {
        q *= 2.0f;               /* strictly in (1.0f, 4.0f): normal */
        diff_e -= 1;             /* even <= 0 */
    }
    float s = SCAR_M2E_SQRTF(q); /* strictly in (0.707f, 2.0f): normal */
    if (!scar_core_isfinite_f32(s) || !(s > 0.0f)) return 0.0f;
    return scar_core_clamp_unit_f32(scar_core_ldexp_bits_f32(s, diff_e / 2));
}
/* Overflow-safe dilated causal conv1d circular ring length: (conv_k - 1) * max(dilation, 1) + 1 (0u on uint32 overflow). */
SCAR_M2E_FN SCAR_M2E_U32 scar_core_ple_conv_ring_len(SCAR_M2E_U32 conv_k, SCAR_M2E_U32 dilation) {
    if (conv_k <= (SCAR_M2E_U32)1u) return (SCAR_M2E_U32)1u;
    SCAR_M2E_U64 d = (dilation > (SCAR_M2E_U32)0u) ? (SCAR_M2E_U64)dilation : (SCAR_M2E_U64)1u;
    SCAR_M2E_U64 r = (SCAR_M2E_U64)(conv_k - (SCAR_M2E_U32)1u) * d + (SCAR_M2E_U64)1u;
    return (r > (SCAR_M2E_U64)0xFFFFFFFFu) ? (SCAR_M2E_U32)0u : (SCAR_M2E_U32)r;
}
/* Single-source Route-1 Qw4 SCache, recent-ring, sampler & batched prefill capacities (shared across C11 / C++20 / CUDA / Metal MSL). */
#define SCAR_QW4_RECENT_RING_CAP          64u
#define SCAR_QW4_MIN_RING_LEN              4u
#define SCAR_QW4_ELASTIC_MIN_CAP          16u
#define SCAR_QW4_DEFAULT_CLI_RING_LEN    512u
#define SCAR_QW4_DEFAULT_CLI_MULTI_BANK_RING_LEN 1280u
#define SCAR_QW4_MAX_RING_LEN           2048u
#define SCAR_QW4_MIN_BIORTH_SLOTS          4u
#define SCAR_QW4_DEFAULT_CLI_BIORTH_SLOTS 1024u
#define SCAR_QW4_DEFAULT_CLI_SAL_DECAY_F32 0.99995f
#define SCAR_QW4_MAX_BIORTH_BUCKET_SLOTS 512u
#define SCAR_QW4_MAX_BIORTH_SLOTS        512u
#define SCAR_QW4_MAX_BIORTH_TOTAL_SLOTS 8192u
#define SCAR_QW4_MAX_SINK_LEN              8u
#define SCAR_QW4_MAX_RING_BANKS            8u
#define SCAR_QW4_MAX_BIORTH_BUCKETS      128u
#define SCAR_QW4_MAX_JOINT_SLOTS         (SCAR_QW4_MAX_RING_LEN + SCAR_QW4_MAX_SINK_LEN + SCAR_QW4_MAX_BIORTH_TOTAL_SLOTS)
#define SCAR_QW4_STATE_MAX_ATTN_Q15      (1u << 30)
#define SCAR_QW4_BANK_EPHEMERAL          0x01u /* 0 = persisted in SCARQW4S v2; 1 = 0B on wire, cleared on unpack */
#define SCAR_QW4_BANK_PROMOTE            0x02u /* 1 = eviction runs W_fast + Biorth + RRR drain; 0 = pure ring overwrite */
#define SCAR_QW4_BANK_ELASTIC            0x04u /* Stage 2D-3: 2-Zone min-attention elastic eviction outside FIFO tail */
#define SCAR_QW4_BANK_SUPERSEDE          0x08u /* Stage 2D-2: ArtifactRing hole-free tag supersede */
#define SCAR_QW4_BANK_FREEZE_ONCE        0x10u /* Stage 2D-2: GoalPin write-once bank */
#define SCAR_QW4_BANK_ACTIVE_MASK        (SCAR_QW4_BANK_EPHEMERAL | SCAR_QW4_BANK_PROMOTE | SCAR_QW4_BANK_ELASTIC | SCAR_QW4_BANK_SUPERSEDE | SCAR_QW4_BANK_FREEZE_ONCE) /* Stage 2D-3 active policies */
/* Stage 2D-2: Per-token route_ids[] byte encoding (bits [0..2]=bank 0..7; bit6=SUPERSEDE_BEFORE; bit7=CLEAR_BEFORE). */
#define SCAR_QW4_ROUTE_BANK_MASK         0x07u
#define SCAR_QW4_ROUTE_SUPERSEDE_BEFORE  0x40u
#define SCAR_QW4_ROUTE_CLEAR_BEFORE      0x80u
#define SCAR_QW4_ROUTE_KNOWN_MASK        (SCAR_QW4_ROUTE_BANK_MASK | SCAR_QW4_ROUTE_SUPERSEDE_BEFORE | SCAR_QW4_ROUTE_CLEAR_BEFORE)
/* Stage 2D-2/2D-3/2H-2: ScarGpuQw4ScacheParams.bank_ctrl_flags bit layout (bits [0..7]=mode flags; bits [8..15]=clear_mask). */
#define SCAR_QW4_SC_CTRL_RING_FP16       0x01u
#define SCAR_QW4_SC_CTRL_HAS_RING_TAG    0x02u
#define SCAR_QW4_SC_CTRL_RING_ELASTIC    0x04u
#define SCAR_QW4_SC_CTRL_BIORTH_FP16     0x08u
#define SCAR_QW4_SC_CTRL_HAS_Q_GATE      0x10u
#define SCAR_QW4_SC_CTRL_CLEAR_SHIFT     8u
/* Stage 2D-3 / Exp 5: Reactive cycle-repulsion & non-stacking pre-temp repulsion constants + helper. */
#define SCAR_QW4_REACTIVE_MAX_PERIOD     16u
#define SCAR_QW4_REACTIVE_DEFAULT_PEN_F32 0.35f
#define SCAR_QW4_REACTIVE_MAX_PEN_F32    8.0f
/* Exp 5 DRY: Single-source non-stacking pre-temp repulsion penalty shared by C99, Metal & CUDA.
 * Applies max(in_recent ? al : 0, in_cycle_or_next ? r : 0) once per token (zero 3x stacking). */
SCAR_M2E_FN float scar_core_qw4_repulsion_pen_f32(
    int in_recent,
    int in_cycle_or_next,
    float al_pen,
    float r_pen
) {
    float al = (in_recent != 0) ? scar_core_sanitize_f32(al_pen) : 0.0f;
    float rp = (in_cycle_or_next != 0) ? scar_core_sanitize_f32(r_pen) : 0.0f;
    if (!(al > 0.0f)) al = 0.0f;
    if (!(rp > 0.0f)) rp = 0.0f;
    return (al >= rp) ? al : rp;
}
/* Stage 2D-2: Law-7 2^E-equilibrated per-(slot, hkv) Ring K/V FP16 exact constants (e_store = e_exp - 13 in [-161, +115]). */
#define SCAR_QW4_RING_FP16_EXP_SHIFT     13
#define SCAR_QW4_RING_FP16_EXP_MIN       (-161)
#define SCAR_QW4_RING_FP16_EXP_MAX       115
#define SCAR_QW4_RING_FP16_CEIL_ABS_U16  0x6FFFu /* 8188.0f: 8188 * 2^115 = 3.401e38 < FLT_MAX */
#define SCAR_QW4_RING_FP16_NORM_MAX_U16  0x7000u /* 8192.0f: 8192 * 2^114 = 2^127 < FLT_MAX */
#define SCAR_QW4_MAX_HEAD_DIM           1024u
#define SCAR_QW4_SAMP_NUM_TGS           64u
#define SCAR_QW4_SAMP_MAX_CANDS       1024u
#define SCAR_QW4_SAMP_META_WORDS         5u
#define SCAR_QW4_SAMP_FILTER_MARGIN_F32 2.0001f
#define SCAR_QW4_PREFILL_MAX_BATCH     128u
#define SCAR_QW4_GEMM_TM                 8u
#define SCAR_QW4_RAW_GEMM_TM             8u
#define SCAR_QW4_GEMV_ROWS_PER_TG          8u
#define SCAR_QW4_GEMV_MAX_ROWS_PER_TG     16u
#define SCAR_QW4_GEMV_HW16_MAX_ROWS_PER_TG 32u
#define SCAR_QW4_REPAIR_IND_STRIDE        16u /* Bytes per MTLDispatchThreadgroupsIndirectArguments slot */
#define SCAR_QW4_REPAIR_IND_SLOTS         16u /* Disjoint indirect repair slots for concurrent B=1 GEMV waves */
#define SCAR_QW4_RAW_GEMV_ROWS_PER_TG     16u
#define SCAR_QW4_HC_UP_CHANNELS_PER_TG     4u
#define SCAR_QW4_GEMM_ROWS_PER_TG          4u
#define SCAR_QW4_SPEC_EWMA_INIT_Q10      512u
#define SCAR_QW4_ENGRAM_IO_PAGE_BYTES  16384u
#define SCAR_QW4_ENGRAM_BATCH_MAX_LOOKUPS 32768u
/* Adaptive SC2DSCAR v2 B=1 Block-GEMV rows/SIMDgroup (4 SGs/TG = 128 threads; {4, 8, 16} rows/TG all divide 64):
 *   - work_rows >= 512 (MoE 8x1024/2048, Dense >= 512, lm_head 248320): 4 rows/SG (16 rows/TG), -50% TGs & 2x x_rot reuse
 *   - work_rows >= 64  (ple_key_proj 256 -> 32 TGs): 2 rows/SG (8 rows/TG), full multi-core occupancy
 *   - work_rows <  64  (dn_in_a/b 32 -> 8 TGs): 1 row/SG (4 rows/TG), zero idle SIMDgroups. */
SCAR_M2E_FN SCAR_M2E_U32 scar_core_qw4_block_gemv_rows_per_sg(SCAR_M2E_U32 rows, SCAR_M2E_U32 n_slots) {
    SCAR_M2E_U64 work_rows = (SCAR_M2E_U64)rows * (SCAR_M2E_U64)((n_slots > (SCAR_M2E_U32)0u) ? n_slots : (SCAR_M2E_U32)1u);
    if (work_rows >= (SCAR_M2E_U64)512u) return (SCAR_M2E_U32)(SCAR_QW4_GEMV_MAX_ROWS_PER_TG >> 2);
    if (work_rows >= (SCAR_M2E_U64)64u)  return (SCAR_M2E_U32)(SCAR_QW4_GEMV_ROWS_PER_TG >> 2);
    return (SCAR_M2E_U32)1u;
}
SCAR_M2E_FN SCAR_M2E_U32 scar_core_qw4_block_gemv_rows_per_tg(SCAR_M2E_U32 rows, SCAR_M2E_U32 n_slots) {
    return scar_core_qw4_block_gemv_rows_per_sg(rows, n_slots) << 2;
}
/* Adaptive 16-lane half-warp B=1 Block-GEMV rows/half-warp (8 half-warps/TG = 128 threads; {8, 16, 32} rows/TG divide 64):
 *   - work_rows > 1024 (MoE GU/DN, Dense >= 2048, HC_UP 8192, lm_head 248320): 4 rows/hw (32 rows/TG, ~92 GB/s)
 *   - work_rows >  256 (qsa_k/v 512, sh_gate/up 512 -> 32 TGs): 2 rows/hw (16 rows/TG)
 *   - work_rows <= 256 (hc_down 256 -> 32 TGs, dn_in_a/b 32 -> 4 TGs): 1 row/hw (8 rows/TG). */
SCAR_M2E_FN SCAR_M2E_U32 scar_core_qw4_block_gemv_hw16_rows_per_hw(SCAR_M2E_U32 rows, SCAR_M2E_U32 n_slots) {
    SCAR_M2E_U64 work_rows = (SCAR_M2E_U64)rows * (SCAR_M2E_U64)((n_slots > (SCAR_M2E_U32)0u) ? n_slots : (SCAR_M2E_U32)1u);
    if (work_rows > (SCAR_M2E_U64)1024u) return (SCAR_M2E_U32)(SCAR_QW4_GEMV_HW16_MAX_ROWS_PER_TG >> 3);
    if (work_rows > (SCAR_M2E_U64)256u)  return (SCAR_M2E_U32)2u;
    return (SCAR_M2E_U32)1u;
}
SCAR_M2E_FN SCAR_M2E_U32 scar_core_qw4_block_gemv_hw16_rows_per_tg(SCAR_M2E_U32 rows, SCAR_M2E_U32 n_slots) {
    return scar_core_qw4_block_gemv_hw16_rows_per_hw(rows, n_slots) << 3;
}
/* Wave M4 DRY: Single-source wide-col short-row standalone pure INT4 B=1 GEMV eligibility & grid
 * (64 lanes/row = 2 SGs/row, 2 rows/TG, 128 threads/TG -> 4x more TGs & 60+ GB/s on hc_down [256x8192] & qsa_k/v [512x2048]). */
#define SCAR_QW4_GEMV_I4_WIDE_ROWS_PER_TG 2u
#define SCAR_QW4_GEMV_I4_WIDE_MAX_ROWS    512u
#define SCAR_QW4_GEMV_I4_WIDE_MIN_BPR     32u
SCAR_M2E_FN int scar_core_qw4_use_i4_wide_gemv(
    SCAR_M2E_U32 rows,
    SCAR_M2E_U32 bpr,
    SCAR_M2E_U32 codec_mode,
    SCAR_M2E_U32 subflags2d,
    SCAR_M2E_U32 scar_rank,
    SCAR_M2E_U32 num_col_spikes
) {
    return (codec_mode == (SCAR_M2E_U32)SCAR_SCI2D_CODEC_INT4_BLK64 &&
            (subflags2d & (SCAR_M2E_U32)SCAR_SCI2D_SUBFLAG_FP16_SCALES) != (SCAR_M2E_U32)0u &&
            scar_rank == (SCAR_M2E_U32)0u &&
            num_col_spikes == (SCAR_M2E_U32)0u &&
            rows > (SCAR_M2E_U32)0u &&
            rows <= (SCAR_M2E_U32)SCAR_QW4_GEMV_I4_WIDE_MAX_ROWS &&
            bpr >= (SCAR_M2E_U32)SCAR_QW4_GEMV_I4_WIDE_MIN_BPR) ? 1 : 0;
}
/* Wave M4 DRY: Single-source host+GPU eligibility & SRAM bounds for 1-TG fused HC_UP RAW_ACT + prep_tiles_blk64 + prep_scar. */
#define SCAR_QW4_HC_FUSED_PREP_MAX_COLS  256u
#define SCAR_QW4_HC_FUSED_PREP_MAX_TILES 4u
SCAR_M2E_FN int scar_core_qw4_can_fuse_hc_raw_act_prep(
    SCAR_M2E_U32 cols,
    SCAR_M2E_U32 bpr,
    SCAR_M2E_U32 codec_mode,
    SCAR_M2E_U32 subflags2d
) {
    return (cols > (SCAR_M2E_U32)0u &&
            cols <= (SCAR_M2E_U32)SCAR_QW4_HC_FUSED_PREP_MAX_COLS &&
            bpr >= (SCAR_M2E_U32)1u &&
            bpr <= (SCAR_M2E_U32)SCAR_QW4_HC_FUSED_PREP_MAX_TILES &&
            cols <= (bpr << 6) &&
            codec_mode == (SCAR_M2E_U32)SCAR_SCI2D_CODEC_INT4_BLK64 &&
            (subflags2d & (SCAR_M2E_U32)SCAR_SCI2D_SUBFLAG_FWHT_WIDE) == (SCAR_M2E_U32)0u) ? 1 : 0;
}
/* Wave M4 DRY: Single-source host+GPU eligibility & SRAM bounds for B=1 fused DeltaNet Conv1d + Matrix Recurrence. */
#define SCAR_QW4_DN_B1_MAX_HEAD_DIM 256u
#define SCAR_QW4_DN_B1_MAX_CONV_K   16u
SCAR_M2E_FN int scar_core_qw4_can_fuse_dn_conv_recur(
    SCAR_M2E_U32 num_k_heads,
    SCAR_M2E_U32 num_v_heads,
    SCAR_M2E_U32 k_head_dim,
    SCAR_M2E_U32 v_head_dim,
    SCAR_M2E_U32 conv_kernel
) {
    return (num_k_heads > (SCAR_M2E_U32)0u &&
            num_v_heads >= num_k_heads &&
            (num_v_heads % num_k_heads) == (SCAR_M2E_U32)0u &&
            k_head_dim >= (SCAR_M2E_U32)1u &&
            k_head_dim <= (SCAR_M2E_U32)SCAR_QW4_DN_B1_MAX_HEAD_DIM &&
            v_head_dim >= (SCAR_M2E_U32)1u &&
            v_head_dim <= (SCAR_M2E_U32)SCAR_QW4_DN_B1_MAX_HEAD_DIM &&
            conv_kernel >= (SCAR_M2E_U32)1u &&
            conv_kernel <= (SCAR_M2E_U32)SCAR_QW4_DN_B1_MAX_CONV_K) ? 1 : 0;
}
/* Wave M3/U2 DRY: Single-source fast-GEMV / small-B specialization bitmask (C11/C++20/CUDA/Metal MSL). */
#define SCAR_QW4_FAST_GEMV_I4       0x01u
#define SCAR_QW4_FAST_GEMV_E8H      0x02u
#define SCAR_QW4_FAST_GEMV_JRACE4   0x04u
#define SCAR_QW4_FAST_GEMV_I4_SCAR  0x08u
#define SCAR_QW4_FAST_GEMV_FALLBACK 0x80u

/* Wave M3 DRY: Single-source fast B=1 GEMV slot eligibility shared by host dispatch (scar_qw4_metal_priv.h)
 * and GPU fail-closed mixed-MoE filtering (scar_qw4_shaders.metal). Returns 1 iff one of the 4 fast B=1 PSOs
 * (i4, i4_scar, e8h, jrace4) handles this (codec_mode, subflags2d, scar_rank, num_col_spikes) combination. */
SCAR_M2E_FN int scar_core_qw4_is_fast_gemv_slot(
    SCAR_M2E_U32 codec_mode,
    SCAR_M2E_U32 subflags2d,
    SCAR_M2E_U32 scar_rank,
    SCAR_M2E_U32 num_col_spikes
) {
    if ((subflags2d & (SCAR_M2E_U32)SCAR_SCI2D_SUBFLAG_FP16_SCALES) == (SCAR_M2E_U32)0u) return 0;
    if (codec_mode == (SCAR_M2E_U32)SCAR_SCI2D_CODEC_INT4_BLK64) {
        return (scar_rank == (SCAR_M2E_U32)0u ||
                (subflags2d & (SCAR_M2E_U32)SCAR_SCI2D_SUBFLAG_INT4_SCAR) != (SCAR_M2E_U32)0u) ? 1 : 0;
    }
    if (scar_rank == (SCAR_M2E_U32)0u && num_col_spikes == (SCAR_M2E_U32)0u &&
        (codec_mode == (SCAR_M2E_U32)SCAR_SCI2D_CODEC_E8H_12B ||
         codec_mode == (SCAR_M2E_U32)SCAR_SCI2D_CODEC_E8H_14B_PURE ||
         codec_mode == (SCAR_M2E_U32)SCAR_SCI2D_CODEC_JOINT_RACE4_E8)) {
        return 1;
    }
    return 0;
}
/* Adaptive RAW_FP16 B=1 GEMV rows/SIMDgroup (4 SGs/TG = 128 threads):
 *   - rows >= 512 (hc_up 8192 -> 512 TGs): 4 rows/SG (16 rows/TG), 4x x_in4 reuse
 *   - rows >  256 (257..511 -> 33..64 TGs): 2 rows/SG (8 rows/TG), balanced reuse/occupancy
 *   - rows <= 256 (moe_gate/hc_down/qsa_kv 256 -> 64 TGs, dn_in_a/b 32 -> 8 TGs, hc_inject 4 -> 1 TG): 1 row/SG (4 rows/TG), saturates Apple M2 10-core GPU! */
SCAR_M2E_FN SCAR_M2E_U32 scar_core_qw4_raw_gemv_rows_per_sg(SCAR_M2E_U32 rows) {
    if (rows >= (SCAR_M2E_U32)512u) return (SCAR_M2E_U32)(SCAR_QW4_RAW_GEMV_ROWS_PER_TG >> 2);
    if (rows >  (SCAR_M2E_U32)256u) return (SCAR_M2E_U32)(SCAR_QW4_GEMV_ROWS_PER_TG >> 2);
    return (SCAR_M2E_U32)1u;
}
SCAR_M2E_FN SCAR_M2E_U32 scar_core_qw4_raw_gemv_rows_per_tg(SCAR_M2E_U32 rows) {
    return scar_core_qw4_raw_gemv_rows_per_sg(rows) << 2;
}
/* Wave 2M-1 DRY: Overflow-safe GPU row threadgroup/CTA count shared by Metal & CUDA (clamped to [1, SCAR_QW4_MAX_ROW_TGS]). */
#define SCAR_QW4_MAX_ROW_TGS 32768u
SCAR_M2E_FN SCAR_M2E_U32 scar_core_qw4_row_tgs_u32(
    SCAR_M2E_U32 rows,
    SCAR_M2E_U32 rows_per_tg
) {
    if (rows == (SCAR_M2E_U32)0u || rows_per_tg == (SCAR_M2E_U32)0u) return (SCAR_M2E_U32)1u;
    SCAR_M2E_U32 tgs = (SCAR_M2E_U32)1u + (rows - (SCAR_M2E_U32)1u) / rows_per_tg;
    if (tgs > (SCAR_M2E_U32)SCAR_QW4_MAX_ROW_TGS) tgs = (SCAR_M2E_U32)SCAR_QW4_MAX_ROW_TGS;
    return tgs;
}
/* Stage 2F-2 / Wave 2J-2 / Wave 2J-4 / Wave U2B: Apple7+ simdgroup_matrix<half,8,8> SRAM-tiled prefill GEMM constants.
 * i4_sgm: 64x64 unified SC2DSCAR v2 (all codecs 0..8) + low-rank scar (4 SGs x 32x32 when t_cnt>32, 4x1 16x32 half-skip when t_cnt<=32, 21,616 B <= 21,840 B -> 3 TGs/core).
 * raw_f16_sgm: 32x32 x K_STEP=64 (4 SGs x 16x16, ~9.5 KiB <= 16 KiB, preserving 32 TGs on hc_down [256x8192]). */
#define SCAR_QW4_SGM_TM                  64u
#define SCAR_QW4_SGM_ROWS_PER_TG         64u
#define SCAR_QW4_SGM_RAW_TM              32u
#define SCAR_QW4_SGM_RAW_ROWS_PER_TG     32u
#define SCAR_QW4_SGM_RAW_MIN_ROWS        8u
#define SCAR_QW4_SGM_BLOCK_MIN_ROWS      16u
#define SCAR_QW4_SGM_BLOCK_MIN_BPR       4u
#define SCAR_QW4_SGM_MIN_BATCH           4u
#define SCAR_QW4_SGM_RAW_MIN_BATCH       10u /* > SCAR_QW4_SPEC_MAX_BATCH (9u): keeps all spec B=2..9 in exact FP32 regime */
#define SCAR_QW4_SGM_MOE_MIN_BATCH       16u
#define SCAR_QW4_MOE_FAST_DECODE_MAX_BATCH 32u
/* Wave M5-D DRY: Single-source sparse-MoE fast decode wave preference (eliminates B=16..31 SGM cliff on E>=64
 * without splitting qw4_next_moe_indirect_win or demoting non-fast/small-E SGM models or V1=1 Wave-LRU). */
SCAR_M2E_FN int scar_core_qw4_moe_prefer_fast_decode(
    SCAR_M2E_U32 batch_size,
    SCAR_M2E_U32 num_experts,
    int fast_decode_ok,
    int sgm_eligible
) {
    if (fast_decode_ok == 0 || batch_size == (SCAR_M2E_U32)0u) return 0;
    if (batch_size < (SCAR_M2E_U32)SCAR_QW4_SGM_MOE_MIN_BATCH) return 1;
    if (sgm_eligible == 0) return (batch_size < (SCAR_M2E_U32)SCAR_QW4_MOE_FAST_DECODE_MAX_BATCH) ? 1 : 0;
    return (batch_size < (SCAR_M2E_U32)SCAR_QW4_MOE_FAST_DECODE_MAX_BATCH &&
            num_experts >= (SCAR_M2E_U32)64u) ? 1 : 0;
}
/* Wave 2J-3: Sovereign Speculative Decode bounded O(1) constants (C11 / C++20 / CUDA / Metal MSL). */
#define SCAR_QW4_SPEC_MAX_DRAFT          8u
#define SCAR_QW4_SPEC_MAX_BATCH          (1u + SCAR_QW4_SPEC_MAX_DRAFT)
#define SCAR_QW4_SMALL_B_I4_ROWS_PER_TG  32u /* Wave U2-A: 32 rows/TG (4 lanes/row) cooperative 2 KiB s_x INT4 small-B */
#define SCAR_QW4_SMALL_B_MOE_ROWS_PER_TG 16u /* Wave U2-C: 16 rows/TG (8 lanes/row) cooperative s_x E8H/JRACE4 grouped MoE */
/* Wave U2 DRY: Single-source small-B (2 <= B <= SCAR_QW4_SPEC_MAX_BATCH=9) cooperative s_x INT4/INT4_SCAR GEMM eligibility.
 * Keeps all speculative batch sizes B=2..9 in one exact FP32 regime (0-ULP Wave S2 parity B=9==B=5) and avoids
 * 64x64 SGM padding & 21.6 KiB SRAM occupancy cliff on spec-verify / small-batch dense & lm_head projections. */
SCAR_M2E_FN int scar_core_qw4_use_i4_small_b_gemm(
    SCAR_M2E_U32 batch_size,
    SCAR_M2E_U32 codec_mode,
    SCAR_M2E_U32 subflags2d,
    SCAR_M2E_U32 scar_rank
) {
    if (batch_size < (SCAR_M2E_U32)2u || batch_size > (SCAR_M2E_U32)SCAR_QW4_SPEC_MAX_BATCH) return 0;
    if (codec_mode != (SCAR_M2E_U32)SCAR_SCI2D_CODEC_INT4_BLK64) return 0;
    if ((subflags2d & (SCAR_M2E_U32)SCAR_SCI2D_SUBFLAG_FP16_SCALES) == (SCAR_M2E_U32)0u) return 0;
    if (scar_rank > (SCAR_M2E_U32)64u) return 0;
    if (scar_rank != (SCAR_M2E_U32)0u &&
        (subflags2d & (SCAR_M2E_U32)SCAR_SCI2D_SUBFLAG_INT4_SCAR) == (SCAR_M2E_U32)0u) {
        return 0;
    }
    return 1;
}
/* Wave U2 DRY: Single-source deduplicated grouped fast MoE (E8H / JOINT_RACE4_E8, Full-ZC) eligibility (2 <= B <= 32).
 * Unlocks 40%-80% real-code expert deduplication via GPU counting sort + TM=8 zero-cold-bloat kernels; preserves
 * SGM at B=16..32 for dense-like small-E (E < 64) models and keeps V1=1 LRU/Slab-Stream (lru_enabled!=0) untouched. */
SCAR_M2E_FN int scar_core_qw4_use_moe_small_b_grouped(
    SCAR_M2E_U32 batch_size,
    SCAR_M2E_U32 num_experts,
    SCAR_M2E_U32 fast_mask_gu,
    SCAR_M2E_U32 fast_mask_dn,
    SCAR_M2E_U32 max_scar_gu,
    SCAR_M2E_U32 max_scar_dn,
    int any_spikes_gu,
    int any_spikes_dn,
    int lru_enabled
) {
    const SCAR_M2E_U32 k_allowed = (SCAR_M2E_U32)(SCAR_QW4_FAST_GEMV_E8H | SCAR_QW4_FAST_GEMV_JRACE4);
    if (lru_enabled != 0 || num_experts == (SCAR_M2E_U32)0u || batch_size < (SCAR_M2E_U32)2u) return 0;
    if (batch_size > (SCAR_M2E_U32)SCAR_QW4_MOE_FAST_DECODE_MAX_BATCH) return 0;
    if (batch_size >= (SCAR_M2E_U32)SCAR_QW4_SGM_MOE_MIN_BATCH && num_experts < (SCAR_M2E_U32)64u) return 0;
    if (max_scar_gu != (SCAR_M2E_U32)0u || max_scar_dn != (SCAR_M2E_U32)0u ||
        any_spikes_gu != 0 || any_spikes_dn != 0) {
        return 0;
    }
    if (fast_mask_gu == (SCAR_M2E_U32)0u || fast_mask_dn == (SCAR_M2E_U32)0u) return 0;
    if (((fast_mask_gu | fast_mask_dn) & (~k_allowed)) != (SCAR_M2E_U32)0u) return 0;
    return 1;
}
#define SCAR_QW4_SPEC_RING_CAP           32768u
#define SCAR_QW4_SPEC_H2_SIZE            65536u
#define SCAR_QW4_SPEC_H4_SIZE            65536u
#define SCAR_QW4_SPEC_MAX_HOPS           16u
#define SCAR_QW4_SPEC_MAX_4G_HOPS        4u
#define SCAR_QW4_SPEC_MAX_MATCH_EXT      16u
#define SCAR_QW4_SPEC_LOW_M8_THRESH_F32  1.50f
#define SCAR_QW4_SGM_MAX_EXP_SPAN        8
#define SCAR_QW4_SGM_F16_SCALE_EXP_MIN   1u /* 2^-14: since |q|>=1, |q*bs|>=2^-14 (strictly normal FP16) */
#define SCAR_QW4_SGM_LAT_F16_SCALE_EXP_MIN 3u /* 2^-12: non-zero |E8*smul|>=2^-1 & |D4|>2^-2 => |w*bs|>2^-14 (strictly normal FP16) */
#define SCAR_QW4_SGM_F16_SCALE_EXP_MAX  26u /* 2^+11 (<2^12): guarantees |8*bs| < 32768 < 65504 (zero FP16 overflow) */
#define SCAR_QW4_SGM_MAX_XROT_ABS_F32    32.0f      /* sqrt(1024): exact Cauchy-Schwarz |x_rot| upper bound across FWHT-64/512/1024 & INT4 */
/* Stage 2F-3 / Wave 2I-3: Cross-microbatch MoE grouping & double-buffered LayerMoESlab streaming thresholds. */
#define SCAR_QW4_MOE_GROUP_MAX_BATCH   2048u
#define SCAR_QW4_MOE_GROUP_MAX_ASSIGN  (SCAR_QW4_MOE_GROUP_MAX_BATCH * SCAR_MOE_MAX_TOPK)
#define SCAR_QW4_MOE_COUNT_SORT_MAX_E 1024u
#define SCAR_QW4_SLAB_STREAM_MIN_S     128u
#define SCAR_QW4_MOE_MAX_ASSIGN        (SCAR_QW4_PREFILL_MAX_BATCH * SCAR_MOE_MAX_TOPK)
#define SCAR_QW4_MOE_SORT_EID_SHIFT     10u
#define SCAR_QW4_FAST_TILE_E_SPAN       64
#define SCAR_QW4_FAST_BS_MIN_BITS       0x38800000u /* 2^-14 (normal FP16 scale floor) */
#define SCAR_QW4_FAST_PDOT_MIN_BITS     0x33800000u /* 2^-24 (guarantees |term| >= 2^-102, ULP >= 2^-125 > 2^-126 -> 0 AGX FTZ even on 24b cancel!) */
#define SCAR_QW4_FAST_PDOT_MAX_BITS     0x67800000u /* 2^+80 (guarantees |pdot*bs| < 2^96 << 2^128 even for unnormalized FWHT_WIDE) */
#define SCAR_QW4_SGM_HOLDER_REL_TOL_F32  5.0e-4f    /* ~2^-11 FP16 half-ULP: < 1e-3 Gate 27x bound, catches [2^-10, 260.5*2^-33] */
#define SCAR_QW4_SGM_HOLDER_MIN_ABS_BITS 0x08800000u /* 2^-110: tol * 2^-110 > 2^-121 >> 2^-126 (100% AGX FTZ-immune) */
#define SCAR_QW4_SGM_POST_SCAR_CANCEL_RATIO_F32 0.00390625f /* 2^-8: >=8-bit scar/spike cancellation delegates cell to exact 2^E Step C */
#define SCAR_QW4_WFAST_DISP_GAIN_F32     0.25f
/* Canonical Block-GEMV tile width (64 for standard Block-64, or fwht_width in {512,1024} when FWHT_WIDE). */
SCAR_M2E_FN SCAR_M2E_U32 scar_core_qw4_gemv_tile_w(SCAR_M2E_U32 subflags2d, SCAR_M2E_U32 fwht_width) {
    if ((subflags2d & (SCAR_M2E_U32)SCAR_SCI2D_SUBFLAG_FWHT_WIDE) != (SCAR_M2E_U32)0u &&
        fwht_width >= (SCAR_M2E_U32)64u) {
        return fwht_width;
    }
    return (SCAR_M2E_U32)64u;
}
SCAR_M2E_FN SCAR_M2E_U32 scar_core_qw4_gemv_num_tiles(
    SCAR_M2E_U32 blocks_per_row,
    SCAR_M2E_U32 subflags2d,
    SCAR_M2E_U32 fwht_width
) {
    SCAR_M2E_U32 tw = scar_core_qw4_gemv_tile_w(subflags2d, fwht_width);
    if (tw == (SCAR_M2E_U32)0u) return (SCAR_M2E_U32)0u;
    SCAR_M2E_U64 pc = (SCAR_M2E_U64)blocks_per_row << 6;
    if ((pc % (SCAR_M2E_U64)tw) != (SCAR_M2E_U64)0u) return (SCAR_M2E_U32)0u;
    SCAR_M2E_U64 nt = pc / (SCAR_M2E_U64)tw;
    return (nt > (SCAR_M2E_U64)0xFFFFFFFFu) ? (SCAR_M2E_U32)0u : (SCAR_M2E_U32)nt;
}
/* Wave 2J-1b DRY: Sink-excluded Tsallis-1.5 dispersion gate for W_fast associative gist (zero log()! AGX-FTZ immune). */
SCAR_M2E_FN float scar_core_qw4_wfast_disp_gate_f32(float p_ns, float p_ns_32) {
    if (!scar_core_isfinite_f32(p_ns) || !scar_core_isfinite_f32(p_ns_32)) return 0.0f;
    float pc = scar_core_clamp_unit_f32(p_ns);
    if (!(pc > 1.0e-6f)) return SCAR_QW4_WFAST_DISP_GAIN_F32;
    float p32  = (p_ns_32 > 0.0f) ? p_ns_32 : 0.0f;
    float den  = pc * SCAR_M2E_SQRTF(pc);
    float conc = (den > 0.0f && scar_core_isfinite_f32(den)) ? scar_core_clamp_unit_f32(p32 / den) : 0.0f;
    float u    = scar_core_clamp_unit_f32(1.0f - conc);
    return SCAR_QW4_WFAST_DISP_GAIN_F32 * (u * u);
}
/* Wave 2J-2: Per-cell Law-7 Holder sub-half guard shared by Metal SGM GEMMs, C99 tests & CUDA WMMA. */
SCAR_M2E_FN int scar_core_qw4_sgm_holder_fail_f32(float raw_v, float row_max_w, float sub_a) {
    SCAR_M2E_U32 raw_u  = SCAR_M2E_F32_BITS(raw_v);
    SCAR_M2E_U32 raw_ax = raw_u & (SCAR_M2E_U32)0x7FFFFFFFu;
    SCAR_M2E_U32 w_u    = SCAR_M2E_F32_BITS(row_max_w);
    SCAR_M2E_U32 w_ax   = w_u & (SCAR_M2E_U32)0x7FFFFFFFu;
    SCAR_M2E_U32 s_u    = SCAR_M2E_F32_BITS(sub_a);
    SCAR_M2E_U32 s_ax   = s_u & (SCAR_M2E_U32)0x7FFFFFFFu;
    if (raw_ax >= (SCAR_M2E_U32)0x7F800000u ||
        w_ax   >= (SCAR_M2E_U32)0x7F800000u ||
        s_ax   >= (SCAR_M2E_U32)0x7F800000u ||
        w_u    >  (SCAR_M2E_U32)0x80000000u ||
        s_u    >  (SCAR_M2E_U32)0x80000000u) {
        return 1;
    }
    if (s_ax == (SCAR_M2E_U32)0u) return 0;
    if (w_ax == (SCAR_M2E_U32)0u) return (raw_ax == (SCAR_M2E_U32)0u) ? 0 : 1;
    if (raw_ax < (SCAR_M2E_U32)SCAR_QW4_SGM_HOLDER_MIN_ABS_BITS) return 1;
    float lhs = row_max_w * sub_a;
    float rhs = SCAR_QW4_SGM_HOLDER_REL_TOL_F32 * scar_core_abs_f32(raw_v);
    return (!scar_core_isfinite_f32(lhs) || lhs > rhs) ? 1 : 0;
}
/* Wave 2J-4 R2/R4: Post-(scar + spike) Law-7 bilinear cancellation guard for unified SGM GEMMs. */
SCAR_M2E_FN int scar_core_qw4_sgm_post_scar_fail_f32(
    float pre_raw_v,
    float post_raw_v,
    float row_max_w,
    float sub_a
) {
    SCAR_M2E_U32 pre_u   = SCAR_M2E_F32_BITS(pre_raw_v);
    SCAR_M2E_U32 pre_ax  = pre_u & (SCAR_M2E_U32)0x7FFFFFFFu;
    SCAR_M2E_U32 post_u  = SCAR_M2E_F32_BITS(post_raw_v);
    SCAR_M2E_U32 post_ax = post_u & (SCAR_M2E_U32)0x7FFFFFFFu;
    SCAR_M2E_U32 w_u     = SCAR_M2E_F32_BITS(row_max_w);
    SCAR_M2E_U32 w_ax    = w_u & (SCAR_M2E_U32)0x7FFFFFFFu;
    SCAR_M2E_U32 s_u     = SCAR_M2E_F32_BITS(sub_a);
    SCAR_M2E_U32 s_ax    = s_u & (SCAR_M2E_U32)0x7FFFFFFFu;
    if (pre_ax  >= (SCAR_M2E_U32)0x7F800000u ||
        post_ax >= (SCAR_M2E_U32)0x7F800000u ||
        w_ax    >= (SCAR_M2E_U32)0x7F800000u ||
        s_ax    >= (SCAR_M2E_U32)0x7F800000u ||
        w_u     >  (SCAR_M2E_U32)0x80000000u ||
        s_u     >  (SCAR_M2E_U32)0x80000000u) {
        return 1;
    }
    if (w_ax == (SCAR_M2E_U32)0u) return (pre_ax == (SCAR_M2E_U32)0u) ? 0 : 1;
    if (scar_core_qw4_sgm_holder_fail_f32(post_raw_v, row_max_w, sub_a) != 0) return 1;
    if (pre_ax != (SCAR_M2E_U32)0u && post_ax < pre_ax) {
        if (pre_ax < (SCAR_M2E_U32)SCAR_QW4_SGM_HOLDER_MIN_ABS_BITS) return 1;
        if (post_ax == (SCAR_M2E_U32)0u ||
            scar_core_abs_f32(post_raw_v) < SCAR_QW4_SGM_POST_SCAR_CANCEL_RATIO_F32 * scar_core_abs_f32(pre_raw_v)) {
            return 1;
        }
    }
    return 0;
}
/* Wave 2J-4 / U2B / U2C-1 DRY: Exact per-codec Law-7 L_inf lattice upper-bound multiplier for SGM Holder sub-half guard
 * (all codecs 0..9 strictly <= 8.0f, preserving SCAR_QW4_SGM_F16_SCALE_EXP_MAX = 26u with 0 FP16 overflow). */
SCAR_M2E_FN float scar_core_qw4_sgm_row_mw_mul_f32(SCAR_M2E_U32 codec_mode, SCAR_M2E_U32 subflags2d) {
    if (codec_mode == (SCAR_M2E_U32)SCAR_SCI2D_CODEC_INT4_BLK64)       return 8.0f;
    if (codec_mode == (SCAR_M2E_U32)SCAR_SCI2D_CODEC_D4_VQ4)           return 2.5f;
    if (codec_mode == (SCAR_M2E_U32)SCAR_SCI2D_CODEC_TWISTED_DUAL_E8 ||
        codec_mode == (SCAR_M2E_U32)SCAR_SCI2D_CODEC_RACE4_TWISTED_E8) return 3.625f;
    if (codec_mode == (SCAR_M2E_U32)SCAR_SCI2D_CODEC_TWISTED_TRIPLE_E8)return 4.5f;
    if (codec_mode == (SCAR_M2E_U32)SCAR_SCI2D_CODEC_JOINT_RACE4_E8)   return 4.0f;
    if (codec_mode == (SCAR_M2E_U32)SCAR_SCI2D_CODEC_E8H_12B)          return 2.5f;
    if (codec_mode == (SCAR_M2E_U32)SCAR_SCI2D_CODEC_HOLO4_E8H_14B ||
        codec_mode == (SCAR_M2E_U32)SCAR_SCI2D_CODEC_E8H_14B_PURE)     return 3.5f;
    if ((subflags2d & (SCAR_M2E_U32)SCAR_SCI2D_SUBFLAG_E8_MULTISHELL) != (SCAR_M2E_U32)0u) {
        return 2.0f * SCAR_E8_MS_SHELL3_F32;
    }
    return 2.0f;
}
#define SCAR_QW4_MOE_IND_PREP_GU         0u
#define SCAR_QW4_MOE_IND_SCAR_GU         1u
#define SCAR_QW4_MOE_IND_GU              2u
#define SCAR_QW4_MOE_IND_PREP_DN         3u
#define SCAR_QW4_MOE_IND_SCAR_DN         4u
#define SCAR_QW4_MOE_IND_DN              5u
#define SCAR_QW4_MOE_IND_COUNT           6u
#define SCAR_QW4_SO2_BASE_FREQ_F32       1.0e7f
#define SCAR_QW4_SCACHE_RING_BETA_F32    0.5f
#define SCAR_QW4_SCACHE_RING_BETA_MAX_F32 4.0f
#define SCAR_QW4_BIORTH_DEDUP_COS_F32    0.985f
#define SCAR_QW4_BIORTH_DEDUP_VCOS_F32   0.95f
#define SCAR_QW4_BIORTH_SAL_CAP_F32      1.50f
#define SCAR_QW4_BIORTH_RECALL_CAP_F32   1.40f /* Wave 2G-2 anti-freeze cap: 1.40 * 0.85 = 1.19 < 1.3725 passive surp=0.95 needle */
#define SCAR_QW4_BIORTH_AGE_FLOOR_F32    0.85f /* Wave 2G-2 non-rotting C1 rational age floor (keeps needles >= 85% forever) */
#define SCAR_QW4_BIORTH_AGE_SPAN_F32     (1.0f - SCAR_QW4_BIORTH_AGE_FLOOR_F32) /* 0.15f decay span */
#define SCAR_QW4_BIORTH_SPAN_MOM_F32     0.65f
#define SCAR_QW4_BIORTH_RECALL_BOOST_F32 0.01f
#define SCAR_QW4_RING_ATTN_RAMP_MIN_AGE  4u
#define SCAR_QW4_RING_ATTN_MIN_AGE       16u
#define SCAR_QW4_RING_NB_RADIUS          8u
#define SCAR_QW4_RING_NB_MAX_BIRTH_DIFF  12u
#define SCAR_QW4_Q15_BASE_SCALE_U32      32768u
#define SCAR_QW4_BIORTH_MUT_MIN_NOPE_DIM 32u
#define SCAR_QW4_BIORTH_MUT_NOPE_MIN_N2_F32 0.05f
#define SCAR_QW4_BIORTH_MUT_NOPE_COS_F32 0.975f
#define SCAR_QW4_BIORTH_MUT_VCOS_MAX_F32 0.80f
#define SCAR_QW4_BIORTH_MUT_SAL_MARGIN_F32 0.75f
#define SCAR_QW4_SC_META_HDR_LEN         8u
#define SCAR_QW4_SC_META_PER_KV          2u
#define SCAR_QW4_SC_META_INNOV_IDX       3u
#define SCAR_QW4_SC_META_BIORTH_EVICT_IDX    5u
#define SCAR_QW4_SC_META_EVICT_STEP_IDX      6u
#define SCAR_QW4_SC_META_EVICT_BANK_IDX      7u
#define SCAR_QW4_SC_META_KV_BCNT_OFF         0u
#define SCAR_QW4_SC_META_KV_SEMA_OFF         1u
#define SCAR_QW4_SC_META_BANK_WORDS          4u
#define SCAR_QW4_SC_META_BANK_RPOS_OFF       0u
#define SCAR_QW4_SC_META_BANK_RVAL_OFF       1u
#define SCAR_QW4_SC_META_BANK_WC_OFF         2u
#define SCAR_QW4_SC_META_BANK_FLAGS_OFF      3u
#define SCAR_QW4_SC_META_BSPEC_OFFSET_OFF    0u
#define SCAR_QW4_SC_META_BSPEC_CAP_OFF       1u
#define SCAR_QW4_SC_META_BSPEC_POL_OFF       2u
#define SCAR_QW4_SC_META_BSPEC_EL_FLOOR_OFF  3u /* Wave 1A-2: Ephemeral per-(layer,bank) self-certifying O(1) elastic floor hint (pad0, 0 ABI) */
#define SCAR_QW4_SC_PRE_SGM_K_TILE                    32u
#define SCAR_QW4_SC_RECALL_FAST_CANDS                 64u
/* Wave L1: Overflow-safe deterministic Q15 attention quantum per GQA ratio (512 * gqa_rep * unit <= 2^30 << UINT32_MAX). */
SCAR_M2E_FN SCAR_M2E_U32 scar_core_qw4_q15_unit_u32(SCAR_M2E_U32 gqa_rep) {
    if (gqa_rep <= (SCAR_M2E_U32)64u) return (SCAR_M2E_U32)SCAR_QW4_Q15_BASE_SCALE_U32;
    SCAR_M2E_U32 div = ((gqa_rep - (SCAR_M2E_U32)1u) >> (SCAR_M2E_U32)6u) + (SCAR_M2E_U32)1u;
    SCAR_M2E_U32 q = (SCAR_M2E_U32)SCAR_QW4_Q15_BASE_SCALE_U32 / div;
    return (q > (SCAR_M2E_U32)0u) ? q : (SCAR_M2E_U32)1u;
}
/* Wave L1: Deterministic NaN/negative/overflow-safe probability -> Q15 integer conversion (C99 == Metal atomic parity). */
SCAR_M2E_FN SCAR_M2E_U32 scar_core_qw4_prob_to_q15_u32(float p, SCAR_M2E_U32 q15_unit) {
    if (q15_unit == (SCAR_M2E_U32)0u) return (SCAR_M2E_U32)0u;
    float pc = scar_core_clamp_unit_f32(p);
    float fq = pc * (float)q15_unit + 0.5f;
    if (!(fq < (float)q15_unit)) return q15_unit;
    return (SCAR_M2E_U32)fq;
}
/* Wave L1: C1 rational non-local attention-saturated salience in [0.80, 1.35] (zero exp/log, GQA-normalized). */
SCAR_M2E_FN float scar_core_qw4_attn_sat_sal_f32(SCAR_M2E_U32 q15_sum, SCAR_M2E_U32 gqa_rep) {
    SCAR_M2E_U32 rep  = (gqa_rep > (SCAR_M2E_U32)0u) ? gqa_rep : (SCAR_M2E_U32)1u;
    SCAR_M2E_U32 unit = scar_core_qw4_q15_unit_u32(rep);
    float a = (float)q15_sum / ((float)unit * (float)rep);
    if (!scar_core_isfinite_f32(a) || a < 0.0f) a = 0.0f;
    return 0.80f + 0.55f * (a / (a + 1.0f));
}
/* Step 2C / Wave 2G-2 DRY: Law-7 fail-closed BiorthogonalDualWheel recall salience reinforcement (C99 == Metal MSL == CUDA).
 * Sanitizes bsal into [+0.0f, SCAR_QW4_BIORTH_SAL_CAP_F32] and caps recall-only reinforcement at
 * max(base, SCAR_QW4_BIORTH_RECALL_CAP_F32 = 1.40f) so aged recall-saturated slots (1.40 * 0.85 = 1.19f)
 * remain evictable by novel passive needles (s_attn=0.80, surp=0.95 -> 1.3725f) even under r_perp^2 < 1. */
SCAR_M2E_FN float scar_core_qw4_biorth_recall_boost_f32(
    float bsal,
    SCAR_M2E_U32 qh_acc,
    SCAR_M2E_U32 gqa_rep
) {
    float base = 0.0f;
    if (scar_core_isfinite_f32(bsal)) {
        if (bsal > SCAR_QW4_BIORTH_SAL_CAP_F32) base = SCAR_QW4_BIORTH_SAL_CAP_F32;
        else if (bsal > 0.0f) base = bsal;
    } else if (bsal > 0.0f) {
        base = SCAR_QW4_BIORTH_SAL_CAP_F32;
    }
    if (qh_acc == (SCAR_M2E_U32)0u || gqa_rep == (SCAR_M2E_U32)0u) return base;
    SCAR_M2E_U32 unit = scar_core_qw4_q15_unit_u32(gqa_rep);
    if (unit == (SCAR_M2E_U32)0u) return base;
    float den = (float)unit * (float)gqa_rep;
    if (!scar_core_isfinite_f32(den) || !(den > 0.0f)) return base;
    float boost = SCAR_QW4_BIORTH_RECALL_BOOST_F32 * ((float)qh_acc / den);
    if (!scar_core_isfinite_f32(boost) || !(boost > 0.0f)) return base;
    float cap = (base > SCAR_QW4_BIORTH_RECALL_CAP_F32) ? base : SCAR_QW4_BIORTH_RECALL_CAP_F32;
    float ns  = base + boost;
    if (!scar_core_isfinite_f32(ns) || ns > cap) ns = cap;
    return ns;
}
/* Wave L1/2E-2/2G-2: Anti-freeze surprise-prioritized base salience in [0, SCAR_QW4_BIORTH_SAL_CAP_F32].
 * Passive high-surprise needles (s_attn=0.80, surp=0.95 -> 1.3725) strictly outscore both popular low-surprise
 * filler (1.20, 0.10 -> 0.535) AND aged recall-saturated slots (1.40 * 0.85 = 1.19), preventing 16K-64K freeze. */
SCAR_M2E_FN float scar_core_qw4_biorth_base_sal_f32(float s_attn, float surp) {
    float sa = scar_core_isfinite_f32(s_attn) ? s_attn : 0.80f;
    if (!(sa > 0.0f)) sa = 0.0f;
    else if (sa > SCAR_QW4_BIORTH_SAL_CAP_F32) sa = SCAR_QW4_BIORTH_SAL_CAP_F32;
    float sp = scar_core_clamp_unit_f32(surp);
    float v  = 0.35f * sa + 1.15f * sp;
    if (!scar_core_isfinite_f32(v) || !(v > 0.0f)) return 0.0f;
    return (v > SCAR_QW4_BIORTH_SAL_CAP_F32) ? SCAR_QW4_BIORTH_SAL_CAP_F32 : v;
}
/* Wave L1/2G-2: Non-rotting C1 rational age factor in (0.85, 1.00] parameterized by sal_decay (zero exp/log, wrap-safe).
 * Keeps needles >= 85% salient forever (filler 0.535 can never evict), preserves anti-freeze under r_perp^2 < 1,
 * and allows stale equal-salience filler to drain naturally into .uscar v2 via RRR. */
SCAR_M2E_FN float scar_core_qw4_biorth_age_factor_f32(
    SCAR_M2E_U32 cur_step,
    SCAR_M2E_U32 birth_step,
    float sal_decay
) {
    if (cur_step <= birth_step) return 1.0f;
    float d = scar_core_qw4_clamp_sal_decay_f32(sal_decay);
    float x = (float)(cur_step - birth_step) * (1.0f - d);
    if (!scar_core_isfinite_f32(x) || x < 0.0f) return SCAR_QW4_BIORTH_AGE_FLOOR_F32;
    return SCAR_QW4_BIORTH_AGE_FLOOR_F32 + SCAR_QW4_BIORTH_AGE_SPAN_F32 / (1.0f + x);
}
SCAR_M2E_FN int scar_core_qw4_biorth_nope_enabled(SCAR_M2E_U32 hd, SCAR_M2E_U32 rot_dim) {
    return (hd > rot_dim && (hd - rot_dim) >= (SCAR_M2E_U32)SCAR_QW4_BIORTH_MUT_MIN_NOPE_DIM) ? 1 : 0;
}
/* Wave 2M-2 DRY: Pure-integer distance-ramped Q15 ring attention scaler (0-ULP C99/Metal/CUDA, zero FP drift).
 * age < 4 -> 0u; age in [4..15] -> (qv * (age - 3)) / 13; age >= 16 -> qv. */
SCAR_M2E_FN SCAR_M2E_U32 scar_core_qw4_ring_age_scale_q15_u32(
    SCAR_M2E_U32 qv,
    SCAR_M2E_U32 ring_age
) {
    if (qv == (SCAR_M2E_U32)0u || ring_age < (SCAR_M2E_U32)SCAR_QW4_RING_ATTN_RAMP_MIN_AGE) {
        return (SCAR_M2E_U32)0u;
    }
    if (ring_age >= (SCAR_M2E_U32)SCAR_QW4_RING_ATTN_MIN_AGE) return qv;
    SCAR_M2E_U64 num = (SCAR_M2E_U64)qv * (SCAR_M2E_U64)(ring_age - (SCAR_M2E_U32)(SCAR_QW4_RING_ATTN_RAMP_MIN_AGE - 1u));
    SCAR_M2E_U64 den = (SCAR_M2E_U64)(SCAR_QW4_RING_ATTN_MIN_AGE - (SCAR_QW4_RING_ATTN_RAMP_MIN_AGE - 1u));
    return (SCAR_M2E_U32)(num / den);
}
/* Wave 2M-2 DRY: Raw Q15 forward ring-neighbor salience merge applied BEFORE attn_sat_sal (exact 2^-1 shift). */
SCAR_M2E_FN SCAR_M2E_U32 scar_core_qw4_ring_nb_merge_q15_u32(
    SCAR_M2E_U32 q_self,
    SCAR_M2E_U32 max_nb_q15
) {
    SCAR_M2E_U32 half_nb = max_nb_q15 >> (SCAR_M2E_U32)1u;
    return (half_nb > q_self) ? half_nb : q_self;
}
/* Wave 2M-2 DRY: Unsigned overflow-free strict future birth-step predicate (1 <= b_cand - b_evict <= max_diff). */
SCAR_M2E_FN int scar_core_qw4_ring_future_within_u32(
    SCAR_M2E_U32 b_cand,
    SCAR_M2E_U32 b_evict,
    SCAR_M2E_U32 max_diff
) {
    return (b_cand > b_evict && (b_cand - b_evict) <= max_diff) ? 1 : 0;
}
/* Wave 2M-2 DRY: Single-source ring-neighbor Q15 max scanner shared by C99, Apple Metal (!chunk_en & chunk_en), and NVIDIA CUDA.
 * When birth_opt == NULL (FIFO single bank), scans strictly forward +1..+8 chronological slots;
 * when birth_opt != NULL (multi-bank / elastic), scans physical +-1..+-8 within [b_off, b_off + b_cap) filtered to future birth in [1..12]. */
SCAR_M2E_FN SCAR_M2E_U32 scar_core_qw4_ring_nb_max_q15_u32(
#ifdef __METAL_VERSION__
    device const SCAR_M2E_U32* attn_h,
    device const SCAR_M2E_U32* birth_opt,
#else
    const SCAR_M2E_U32* attn_h,
    const SCAR_M2E_U32* birth_opt,
#endif
    SCAR_M2E_U32 b_off,
    SCAR_M2E_U32 b_cap,
    SCAR_M2E_U32 vslot,
    SCAR_M2E_U32 evict_step
) {
#ifndef __METAL_VERSION__
    if (!attn_h) return (SCAR_M2E_U32)0u;
#endif
    if (b_cap <= (SCAR_M2E_U32)1u) return (SCAR_M2E_U32)0u;
    if (vslot >= b_cap) vslot %= b_cap;
    SCAR_M2E_U32 lim = birth_opt ? (b_cap >> (SCAR_M2E_U32)1u) : (b_cap - (SCAR_M2E_U32)1u);
    SCAR_M2E_U32 max_d = (lim < (SCAR_M2E_U32)SCAR_QW4_RING_NB_RADIUS)
        ? lim : (SCAR_M2E_U32)SCAR_QW4_RING_NB_RADIUS;
    SCAR_M2E_U32 max_nb = (SCAR_M2E_U32)0u;
    for (SCAR_M2E_U32 d = (SCAR_M2E_U32)1u; d <= max_d; ++d) {
        SCAR_M2E_U32 sf = (vslot < b_cap - d) ? (vslot + d) : (vslot - (b_cap - d));
        SCAR_M2E_U32 nf = b_off + sf;
        if (!birth_opt ||
            scar_core_qw4_ring_future_within_u32(birth_opt[nf], evict_step, (SCAR_M2E_U32)SCAR_QW4_RING_NB_MAX_BIRTH_DIFF) != 0) {
            SCAR_M2E_U32 qf = attn_h[nf];
            if (qf > max_nb) max_nb = qf;
        }
        if (birth_opt && (d + d < b_cap)) {
            SCAR_M2E_U32 sb_s = (vslot >= d) ? (vslot - d) : (b_cap - (d - vslot));
            SCAR_M2E_U32 nb_s = b_off + sb_s;
            if (scar_core_qw4_ring_future_within_u32(birth_opt[nb_s], evict_step, (SCAR_M2E_U32)SCAR_QW4_RING_NB_MAX_BIRTH_DIFF) != 0) {
                SCAR_M2E_U32 qb = attn_h[nb_s];
                if (qb > max_nb) max_nb = qb;
            }
        }
    }
    return max_nb;
}
/* Wave L1 (L-C) R3 DRY: Single-source global victim + second-minimum finder (zero inversion on partial rescue;
 * shared identically across C99, Apple Metal, and NVIDIA CUDA; fail-closed on b_sub == 0u). */
SCAR_M2E_FN void scar_core_qw4_biorth_find_victim(
#ifdef __METAL_VERSION__
    device const float*        uloo_h,
    device const float*        bsal_h,
    device const SCAR_M2E_U32* bb_h,
#else
    const float*               uloo_h,
    const float*               bsal_h,
    const SCAR_M2E_U32*        bb_h,
#endif
    SCAR_M2E_U32               b_sub,
    SCAR_M2E_U32               cur_step,
    float                      sal_decay,
    SCAR_M2E_THR_PTR(SCAR_M2E_U32) out_worst,
    SCAR_M2E_THR_PTR(float)        out_worst_score,
    SCAR_M2E_THR_PTR(float)        out_worst_age,
    SCAR_M2E_THR_PTR(float)        out_second_score
) {
    if (b_sub == (SCAR_M2E_U32)0u) {
        *out_worst        = (SCAR_M2E_U32)0u;
        *out_worst_score  = 0.0f;
        *out_worst_age    = 1.0f;
        *out_second_score = SCAR_FLT_MAX_F32;
        return;
    }
    SCAR_M2E_U32 w_idx = (SCAR_M2E_U32)0u;
    float w_age = scar_core_qw4_biorth_age_factor_f32(cur_step, bb_h[0], sal_decay);
    float w_sc  = scar_core_biorth_slot_score_f32(uloo_h[0], bsal_h[0], w_age);
    float s2_sc = SCAR_FLT_MAX_F32;
    for (SCAR_M2E_U32 m = (SCAR_M2E_U32)1u; m < b_sub; ++m) {
        float ag_m = scar_core_qw4_biorth_age_factor_f32(cur_step, bb_h[m], sal_decay);
        float sc_m = scar_core_biorth_slot_score_f32(uloo_h[m], bsal_h[m], ag_m);
        if (sc_m < w_sc) {
            s2_sc = w_sc;
            w_sc  = sc_m;
            w_idx = m;
            w_age = ag_m;
        } else if (sc_m < s2_sc) {
            s2_sc = sc_m;
        }
    }
    *out_worst        = w_idx;
    *out_worst_score  = w_sc;
    *out_worst_age    = w_age;
    *out_second_score = s2_sc;
}

/* Wave 2M-2 DRY: Single-source per-bank elastic eviction predicate (Bank 0 waits for sink_cnt >= sink_len;
 * EPHEMERAL ThinkRing banks b > 0 elastically evict immediately once full). */
SCAR_M2E_FN int scar_core_qw4_bank_should_elastic_evict(
    int evicting_now,
    SCAR_M2E_U32 wb,
    SCAR_M2E_U32 b_pol,
    SCAR_M2E_U32 sink_cnt,
    SCAR_M2E_U32 sink_len
) {
    if (evicting_now == 0 || (b_pol & (SCAR_M2E_U32)SCAR_QW4_BANK_ELASTIC) == (SCAR_M2E_U32)0u) {
        return 0;
    }
    return (wb != (SCAR_M2E_U32)0u || sink_cnt >= sink_len) ? 1 : 0;
}
/* Wave M5-F DRY: Underflow-safe single-bank (or tail_len==0) elastic tail birth floor (C11 / CUDA / Metal MSL).
 * Returns cur_step when tail_len == 0 (0 slots protected), else saturates cur_step - tail_len at 0u. */
SCAR_M2E_FN SCAR_M2E_U32 scar_core_qw4_elastic_single_bank_floor(
    SCAR_M2E_U32 cur_step,
    SCAR_M2E_U32 tail_len
) {
    if (tail_len == (SCAR_M2E_U32)0u) return cur_step;
    return (cur_step > tail_len) ? (cur_step - tail_len) : (SCAR_M2E_U32)0u;
}
/* Wave L1: Rank-aware overcomplete Biorth Gram ridge (guards Local-16 Cholesky when bcnt > gram_dim; identical in C99, Metal & CUDA). */
SCAR_M2E_FN float scar_core_qw4_biorth_ridge_f32(SCAR_M2E_U32 bcnt, SCAR_M2E_U32 head_dim) {
    return (bcnt > head_dim) ? 5.0e-3f : SCAR_BIORTH_LAMBDA_DEFAULT_F32;
}
/* Wave 2D-0 / L1 DRY: Unified GPU d_sc_meta layout across ScarRingBank (K<=8) & Multi-Bucket Biorth (K_b<=128):
 * [0..7]: global hdr | [8 .. 8 + 2*n_kv*K_b): per-(hkv,bkt) (BCNT, SEMA) | (when K>=2): bank_state[4*K] + bank_spec[4*K]. */
SCAR_M2E_FN SCAR_M2E_U32 scar_core_qw4_sc_meta_kv_off(SCAR_M2E_U32 hkv, SCAR_M2E_U32 bkt, SCAR_M2E_U32 num_buckets) {
    SCAR_M2E_U32 kb = (num_buckets > (SCAR_M2E_U32)0u) ? num_buckets : (SCAR_M2E_U32)1u;
    return (SCAR_M2E_U32)SCAR_QW4_SC_META_HDR_LEN + (SCAR_M2E_U32)SCAR_QW4_SC_META_PER_KV * (hkv * kb + bkt);
}
SCAR_M2E_FN SCAR_M2E_U32 scar_core_qw4_sc_meta_bank_state_off(SCAR_M2E_U32 n_kv, SCAR_M2E_U32 num_buckets, SCAR_M2E_U32 bank) {
    SCAR_M2E_U32 nk = (n_kv > (SCAR_M2E_U32)0u) ? n_kv : (SCAR_M2E_U32)1u;
    SCAR_M2E_U32 kb = (num_buckets > (SCAR_M2E_U32)0u) ? num_buckets : (SCAR_M2E_U32)1u;
    return (SCAR_M2E_U32)SCAR_QW4_SC_META_HDR_LEN + (SCAR_M2E_U32)SCAR_QW4_SC_META_PER_KV * nk * kb +
           (SCAR_M2E_U32)SCAR_QW4_SC_META_BANK_WORDS * bank;
}
SCAR_M2E_FN SCAR_M2E_U32 scar_core_qw4_sc_meta_bank_spec_off(
    SCAR_M2E_U32 n_kv,
    SCAR_M2E_U32 num_buckets,
    SCAR_M2E_U32 num_banks,
    SCAR_M2E_U32 bank
) {
    SCAR_M2E_U32 nk = (n_kv > (SCAR_M2E_U32)0u) ? n_kv : (SCAR_M2E_U32)1u;
    SCAR_M2E_U32 kb = (num_buckets > (SCAR_M2E_U32)0u) ? num_buckets : (SCAR_M2E_U32)1u;
    SCAR_M2E_U32 nb = (num_banks > (SCAR_M2E_U32)0u) ? num_banks : (SCAR_M2E_U32)1u;
    return (SCAR_M2E_U32)SCAR_QW4_SC_META_HDR_LEN + (SCAR_M2E_U32)SCAR_QW4_SC_META_PER_KV * nk * kb +
           (SCAR_M2E_U32)SCAR_QW4_SC_META_BANK_WORDS * (nb + bank);
}
SCAR_M2E_FN SCAR_M2E_U32 scar_core_qw4_sc_meta_len_ex(SCAR_M2E_U32 n_kv, SCAR_M2E_U32 num_banks, SCAR_M2E_U32 num_buckets) {
    SCAR_M2E_U32 nk = (n_kv > (SCAR_M2E_U32)0u) ? n_kv : (SCAR_M2E_U32)1u;
    SCAR_M2E_U32 nb = (num_banks > (SCAR_M2E_U32)0u) ? num_banks : (SCAR_M2E_U32)1u;
    SCAR_M2E_U32 kb = (num_buckets > (SCAR_M2E_U32)0u) ? num_buckets : (SCAR_M2E_U32)1u;
    SCAR_M2E_U64 r  = (SCAR_M2E_U64)SCAR_QW4_SC_META_HDR_LEN +
                      (SCAR_M2E_U64)SCAR_QW4_SC_META_PER_KV * (SCAR_M2E_U64)nk * (SCAR_M2E_U64)kb;
    if (nb >= (SCAR_M2E_U32)2u) {
        r += (SCAR_M2E_U64)SCAR_QW4_SC_META_BANK_WORDS * (SCAR_M2E_U64)nb * (SCAR_M2E_U64)2u;
    }
    return (r > (SCAR_M2E_U64)0xFFFFFFFFu) ? (SCAR_M2E_U32)0u : (SCAR_M2E_U32)r;
}
/* Wave L1: Single-source uint32 element count of per-layer GPU SCache metadata buffer [8 + 2 * n_kv] (0 on u32 overflow). */
SCAR_M2E_FN SCAR_M2E_U32 scar_core_qw4_sc_meta_len(SCAR_M2E_U32 n_kv) {
    return scar_core_qw4_sc_meta_len_ex(n_kv, (SCAR_M2E_U32)1u, (SCAR_M2E_U32)1u);
}
/* Wave 2D-0 DRY: Bit-packed ScarGpuQw4ScacheParams.bank_cfg ([0..7]=num_banks, [8..15]=write_bank, [16..23]=read_mask, [24..31]=biorth_buckets). */
SCAR_M2E_FN SCAR_M2E_U32 scar_core_qw4_pack_bank_cfg(
    SCAR_M2E_U32 num_banks,
    SCAR_M2E_U32 write_bank,
    SCAR_M2E_U32 read_mask,
    SCAR_M2E_U32 biorth_buckets
) {
    SCAR_M2E_U32 nb = (num_banks > (SCAR_M2E_U32)0u) ? (num_banks & (SCAR_M2E_U32)0xFFu) : (SCAR_M2E_U32)1u;
    SCAR_M2E_U32 wb = write_bank & (SCAR_M2E_U32)0xFFu;
    SCAR_M2E_U32 rm = read_mask & (SCAR_M2E_U32)0xFFu;
    SCAR_M2E_U32 kb = (biorth_buckets > (SCAR_M2E_U32)0u) ? (biorth_buckets & (SCAR_M2E_U32)0xFFu) : (SCAR_M2E_U32)1u;
    return nb | (wb << (SCAR_M2E_U32)8u) | (rm << (SCAR_M2E_U32)16u) | (kb << (SCAR_M2E_U32)24u);
}
SCAR_M2E_FN SCAR_M2E_U32 scar_core_qw4_bank_cfg_num_banks(SCAR_M2E_U32 bank_cfg) {
    SCAR_M2E_U32 nb = bank_cfg & (SCAR_M2E_U32)0xFFu;
    return (nb > (SCAR_M2E_U32)0u) ? nb : (SCAR_M2E_U32)1u;
}
SCAR_M2E_FN SCAR_M2E_U32 scar_core_qw4_bank_cfg_write_bank(SCAR_M2E_U32 bank_cfg) {
    return (bank_cfg >> (SCAR_M2E_U32)8u) & (SCAR_M2E_U32)0xFFu;
}
SCAR_M2E_FN SCAR_M2E_U32 scar_core_qw4_bank_cfg_read_mask(SCAR_M2E_U32 bank_cfg) {
    SCAR_M2E_U32 rm = (bank_cfg >> (SCAR_M2E_U32)16u) & (SCAR_M2E_U32)0xFFu;
    return (rm != (SCAR_M2E_U32)0u) ? rm : (SCAR_M2E_U32)0xFFu;
}
SCAR_M2E_FN SCAR_M2E_U32 scar_core_qw4_bank_cfg_biorth_buckets(SCAR_M2E_U32 bank_cfg) {
    SCAR_M2E_U32 kb = (bank_cfg >> (SCAR_M2E_U32)24u) & (SCAR_M2E_U32)0xFFu;
    return (kb > (SCAR_M2E_U32)0u) ? kb : (SCAR_M2E_U32)1u;
}
/* Wave 2D-0 DRY: Overflow-free saturating Q15 addition strictly clamped to SCAR_QW4_STATE_MAX_ATTN_Q15 (1u<<30).
 * Commutative & associative across threads (fixes uint32 wrap at R=2048, gqa_rep=64 and long-lived banks). */
SCAR_M2E_FN SCAR_M2E_U32 scar_core_qw4_q15_sat_add_u32(SCAR_M2E_U32 cur, SCAR_M2E_U32 add) {
    SCAR_M2E_U32 cap = (SCAR_M2E_U32)SCAR_QW4_STATE_MAX_ATTN_Q15;
    if (cur >= cap) return cap;
    SCAR_M2E_U32 rem = cap - cur;
    return (add >= rem) ? cap : (cur + add);
}
/* Wave 2D-0 DRY: Exact global slot age from persisted ring_birth[gslot] (valid across non-consecutive multi-bank writes). */
SCAR_M2E_FN SCAR_M2E_U32 scar_core_qw4_ring_birth_age_u32(SCAR_M2E_U32 step_idx, SCAR_M2E_U32 birth_step) {
    return (step_idx >= birth_step) ? (step_idx - birth_step) : (SCAR_M2E_U32)0u;
}
/* Wave 2D-2/2D-3 DRY: Single-source ScarGpuQw4ScacheParams.bank_ctrl_flags pack/unpack (C11 / C++20 / CUDA / Metal MSL). */
SCAR_M2E_FN SCAR_M2E_U32 scar_core_qw4_pack_bank_ctrl(
    int ring_fp16,
    int has_tag,
    int ring_elastic,
    SCAR_M2E_U32 clear_mask
) {
    SCAR_M2E_U32 f = (SCAR_M2E_U32)0u;
    if (ring_fp16    != 0) f |= (SCAR_M2E_U32)SCAR_QW4_SC_CTRL_RING_FP16;
    if (has_tag      != 0) f |= (SCAR_M2E_U32)SCAR_QW4_SC_CTRL_HAS_RING_TAG;
    if (ring_elastic != 0) f |= (SCAR_M2E_U32)SCAR_QW4_SC_CTRL_RING_ELASTIC;
    f |= ((clear_mask & (SCAR_M2E_U32)0xFFu) << (SCAR_M2E_U32)SCAR_QW4_SC_CTRL_CLEAR_SHIFT);
    return f;
}
SCAR_M2E_FN int scar_core_qw4_bank_ctrl_ring_fp16(SCAR_M2E_U32 bank_ctrl_flags) {
    return ((bank_ctrl_flags & (SCAR_M2E_U32)SCAR_QW4_SC_CTRL_RING_FP16) != (SCAR_M2E_U32)0u) ? 1 : 0;
}
SCAR_M2E_FN int scar_core_qw4_bank_ctrl_has_tag(SCAR_M2E_U32 bank_ctrl_flags) {
    return ((bank_ctrl_flags & (SCAR_M2E_U32)SCAR_QW4_SC_CTRL_HAS_RING_TAG) != (SCAR_M2E_U32)0u) ? 1 : 0;
}
SCAR_M2E_FN int scar_core_qw4_bank_ctrl_elastic(SCAR_M2E_U32 bank_ctrl_flags) {
    return ((bank_ctrl_flags & (SCAR_M2E_U32)SCAR_QW4_SC_CTRL_RING_ELASTIC) != (SCAR_M2E_U32)0u) ? 1 : 0;
}
SCAR_M2E_FN int scar_core_qw4_bank_ctrl_biorth_fp16(SCAR_M2E_U32 bank_ctrl_flags) {
    return ((bank_ctrl_flags & (SCAR_M2E_U32)SCAR_QW4_SC_CTRL_BIORTH_FP16) != (SCAR_M2E_U32)0u) ? 1 : 0;
}
SCAR_M2E_FN int scar_core_qw4_bank_ctrl_has_q_gate(SCAR_M2E_U32 bank_ctrl_flags) {
    return ((bank_ctrl_flags & (SCAR_M2E_U32)SCAR_QW4_SC_CTRL_HAS_Q_GATE) != (SCAR_M2E_U32)0u) ? 1 : 0;
}
SCAR_M2E_FN SCAR_M2E_U32 scar_core_qw4_bank_ctrl_clear_mask(SCAR_M2E_U32 bank_ctrl_flags) {
    return (bank_ctrl_flags >> (SCAR_M2E_U32)SCAR_QW4_SC_CTRL_CLEAR_SHIFT) & (SCAR_M2E_U32)0xFFu;
}
/* Wave 2G-1/2H-1/2H-2/2I-1/2I-2/2J-3/S2/1A-2 DRY: Upper bits [16..27] of ScarGpuQw4ScacheParams.bank_ctrl_flags for
 * T_blk<=64 score precompute, chunked SCache, pre-quantized Q_rot FP16, exact per-draft Q15 stash, and deferred W_fast
 * (0 ABI growth: bit 16 = pre_en, bits [17..23] = sub_b / t_blk in [0..127], bit 24 = chunk_en, bit 25 = q_pre_f16,
 *  bit 26 = spec_q15_stash, bit 27 = defer_wfast). */
#define SCAR_QW4_SC_PRE_BLK                 64u
#define SCAR_QW4_MAX_CHUNK_JOINT_SLOTS      (SCAR_QW4_MAX_JOINT_SLOTS + SCAR_QW4_SC_PRE_BLK)
#define SCAR_QW4_SC_CTRL_PRE_EN_BIT         0x00010000u
#define SCAR_QW4_SC_CTRL_PRE_SUB_SHIFT      17u
#define SCAR_QW4_SC_CTRL_PRE_SUB_MASK       0x7Fu
#define SCAR_QW4_SC_CTRL_CHUNK_BIT          0x01000000u
#define SCAR_QW4_SC_CTRL_Q_PRE_F16          0x02000000u
#define SCAR_QW4_SC_CTRL_SPEC_Q15_STASH     0x04000000u
#define SCAR_QW4_SC_CTRL_DEFER_WFAST        0x08000000u
#define SCAR_QW4_WFAST_DEFER_MIN_BATCH      4u
#define SCAR_QW4_WFAST_ROWS_PER_TG          8u
#define SCAR_QW4_Q_PRE_F16_MIN_HD           4u
#define SCAR_QW4_SO2_PREP_QPRE_F16_BIT      0x80000000u
SCAR_M2E_FN SCAR_M2E_U32 scar_core_qw4_pack_sc_pre_ctrl(
    int pre_en,
    SCAR_M2E_U32 sub_b_or_tblk
) {
    SCAR_M2E_U32 f = (SCAR_M2E_U32)0u;
    if (pre_en != 0) f |= (SCAR_M2E_U32)SCAR_QW4_SC_CTRL_PRE_EN_BIT;
    f |= ((sub_b_or_tblk & (SCAR_M2E_U32)SCAR_QW4_SC_CTRL_PRE_SUB_MASK) << (SCAR_M2E_U32)SCAR_QW4_SC_CTRL_PRE_SUB_SHIFT);
    return f;
}
SCAR_M2E_FN int scar_core_qw4_sc_pre_ctrl_en(SCAR_M2E_U32 bank_ctrl_flags) {
    return ((bank_ctrl_flags & (SCAR_M2E_U32)SCAR_QW4_SC_CTRL_PRE_EN_BIT) != (SCAR_M2E_U32)0u) ? 1 : 0;
}
SCAR_M2E_FN SCAR_M2E_U32 scar_core_qw4_sc_pre_ctrl_sub_b(SCAR_M2E_U32 bank_ctrl_flags) {
    return (bank_ctrl_flags >> (SCAR_M2E_U32)SCAR_QW4_SC_CTRL_PRE_SUB_SHIFT) & (SCAR_M2E_U32)SCAR_QW4_SC_CTRL_PRE_SUB_MASK;
}
SCAR_M2E_FN int scar_core_qw4_sc_pre_ctrl_chunk(SCAR_M2E_U32 bank_ctrl_flags) {
    return ((bank_ctrl_flags & (SCAR_M2E_U32)SCAR_QW4_SC_CTRL_CHUNK_BIT) != (SCAR_M2E_U32)0u) ? 1 : 0;
}
SCAR_M2E_FN int scar_core_qw4_bank_ctrl_q_pre_f16(SCAR_M2E_U32 bank_ctrl_flags) {
    return ((bank_ctrl_flags & (SCAR_M2E_U32)SCAR_QW4_SC_CTRL_Q_PRE_F16) != (SCAR_M2E_U32)0u) ? 1 : 0;
}
SCAR_M2E_FN int scar_core_qw4_bank_ctrl_spec_q15_stash(SCAR_M2E_U32 bank_ctrl_flags) {
    return ((bank_ctrl_flags & (SCAR_M2E_U32)SCAR_QW4_SC_CTRL_SPEC_Q15_STASH) != (SCAR_M2E_U32)0u) ? 1 : 0;
}
SCAR_M2E_FN int scar_core_qw4_bank_ctrl_defer_wfast(SCAR_M2E_U32 bank_ctrl_flags) {
    return ((bank_ctrl_flags & (SCAR_M2E_U32)SCAR_QW4_SC_CTRL_DEFER_WFAST) != (SCAR_M2E_U32)0u) ? 1 : 0;
}
/* Wave S2 (B6.4): Per-KV-head uint32 word stride of lazy spec_verify Q15 draft stash
 * [SCAR_QW4_SPEC_MAX_DRAFT, n_kv, rl + bmax + SCAR_QW4_SPEC_MAX_DRAFT] (sb >= 1 only;
 * u < sb <= 8 -> u in [0..7]). Returns 0 on invalid/overflowing inputs (fail-closed). */
SCAR_M2E_FN SCAR_M2E_U32 scar_core_qw4_spec_q15_head_stride(SCAR_M2E_U32 rl, SCAR_M2E_U32 bmax) {
    if (rl == (SCAR_M2E_U32)0u || bmax == (SCAR_M2E_U32)0u) return (SCAR_M2E_U32)0u;
    SCAR_M2E_U64 tot = (SCAR_M2E_U64)rl + (SCAR_M2E_U64)bmax + (SCAR_M2E_U64)SCAR_QW4_SPEC_MAX_DRAFT;
    return (tot > (SCAR_M2E_U64)0xFFFFFFFFULL) ? (SCAR_M2E_U32)0u : (SCAR_M2E_U32)tot;
}
/* Wave 2J-3 / 2K-2 / U1 DRY: Single-source speculative draft horizon selector with strict positive 2-gram
 * consensus on Full-ZC & SSD, hardware-aligned tile horizons K in {0, 3, 7} (B in {1, 4, 8} <= RAW_GEMM_TM),
 * censored-renewal EWMA throttling, and match_len>=6 verbatim exemption (Component 7 m_8 / max_prob + vacuum guard). */
SCAR_M2E_FN SCAR_M2E_U32 scar_core_qw4_spec_draft_horizon_ex(
    SCAR_M2E_U32 match_len,
    SCAR_M2E_U32 max_draft,
    float last_max_prob,
    SCAR_M2E_U32 last_support_size,
    float last_cap_margin_m8,
    SCAR_M2E_U32 last_is_vac,
    SCAR_M2E_U32 recent_same_2g,
    SCAR_M2E_U32 recent_diff_2g,
    SCAR_M2E_U32 ssd_stream_mode,
    SCAR_M2E_U32 rolling_acc_pct
) {
    if (last_is_vac != (SCAR_M2E_U32)0u || match_len < (SCAR_M2E_U32)2u || max_draft == (SCAR_M2E_U32)0u) {
        return (SCAR_M2E_U32)0u;
    }
    SCAR_M2E_U32 cap = (max_draft > (SCAR_M2E_U32)SCAR_QW4_SPEC_MAX_DRAFT)
        ? (SCAR_M2E_U32)SCAR_QW4_SPEC_MAX_DRAFT : max_draft;
    const int is_ssd = (ssd_stream_mode != (SCAR_M2E_U32)0u) ? 1 : 0;
    SCAR_M2E_U32 h = (match_len >= (SCAR_M2E_U32)4u) ? (SCAR_M2E_U32)7u : (SCAR_M2E_U32)3u;
    if (match_len == (SCAR_M2E_U32)2u) {
        const float        min_mp   = is_ssd ? 0.85f : 0.80f;
        const SCAR_M2E_U32 min_acc2 = is_ssd ? (SCAR_M2E_U32)50u : (SCAR_M2E_U32)45u;
        if (recent_same_2g < (SCAR_M2E_U32)1u || recent_diff_2g != (SCAR_M2E_U32)0u ||
            !scar_core_isfinite_f32(last_max_prob) || last_max_prob < min_mp || last_max_prob > 1.0001f ||
            rolling_acc_pct < min_acc2) {
            return (SCAR_M2E_U32)0u;
        }
        if (is_ssd) h = (SCAR_M2E_U32)2u;
    } else if (match_len == (SCAR_M2E_U32)3u) {
        if (rolling_acc_pct < (SCAR_M2E_U32)35u) return (SCAR_M2E_U32)0u;
    } else if (match_len < (SCAR_M2E_U32)6u &&
               rolling_acc_pct < (is_ssd ? (SCAR_M2E_U32)35u : (SCAR_M2E_U32)30u)) {
        h = (SCAR_M2E_U32)3u;
    }
    float m8 = scar_core_sanitize_f32(last_cap_margin_m8);
    float mp = scar_core_sanitize_f32(last_max_prob);
    if ((m8 > 0.0f && m8 < SCAR_QW4_SPEC_LOW_M8_THRESH_F32) ||
        (m8 <= 0.0f && last_support_size > (SCAR_M2E_U32)8u && mp > 0.0f && mp < 0.35f)) {
        if (h > (SCAR_M2E_U32)3u) h = (SCAR_M2E_U32)3u;
    }
    return (h < cap) ? h : cap;
}
SCAR_M2E_FN SCAR_M2E_U32 scar_core_qw4_spec_draft_horizon(
    SCAR_M2E_U32 match_len,
    SCAR_M2E_U32 max_draft,
    float last_max_prob,
    SCAR_M2E_U32 last_support_size,
    float last_cap_margin_m8,
    SCAR_M2E_U32 last_is_vac
) {
    return scar_core_qw4_spec_draft_horizon_ex(
        match_len, max_draft, last_max_prob, last_support_size, last_cap_margin_m8, last_is_vac,
        (SCAR_M2E_U32)1u, (SCAR_M2E_U32)0u, (SCAR_M2E_U32)0u, (SCAR_M2E_U32)100u);
}
/* Wave 2J-3 DRY: Single-source lossless speculative token acceptance predicate (C99 / Metal / CUDA). */
SCAR_M2E_FN int scar_core_qw4_spec_accept_match(
    SCAR_M2E_U32 is_vacuum,
    SCAR_M2E_U32 chosen_token,
    SCAR_M2E_U32 draft_token
) {
    if (is_vacuum != (SCAR_M2E_U32)0u || chosen_token == (SCAR_M2E_U32)SCAR_QW4_VACUUM_TOKEN_SENTINEL) return 0;
    return (chosen_token == draft_token) ? 1 : 0;
}
SCAR_M2E_FN SCAR_M2E_U32 scar_core_qw4_so2_prep_rot_dim(SCAR_M2E_U32 aux1) {
    return aux1 & ~(SCAR_M2E_U32)SCAR_QW4_SO2_PREP_QPRE_F16_BIT;
}
SCAR_M2E_FN int scar_core_qw4_so2_prep_qpre_f16(SCAR_M2E_U32 aux1) {
    return ((aux1 & (SCAR_M2E_U32)SCAR_QW4_SO2_PREP_QPRE_F16_BIT) != (SCAR_M2E_U32)0u) ? 1 : 0;
}
/* Wave 2I-2 DRY: Adaptive SCache chunk block size so small rings (b_cap_eff in [128, 255]) keep 4-dispatch chunked SCache
 * active (eff_pre_blk=32) while larger rings (>= 256) and non-chunked anchor layers stay at SCAR_QW4_SC_PRE_BLK=64. */
SCAR_M2E_FN SCAR_M2E_U32 scar_core_qw4_sc_eff_pre_blk(SCAR_M2E_U32 b_cap_eff, int can_chunk) {
    if (can_chunk != 0 &&
        b_cap_eff >= (SCAR_M2E_U32)128u &&
        b_cap_eff < (SCAR_M2E_U32)(4u * SCAR_QW4_SC_PRE_BLK)) {
        return (SCAR_M2E_U32)32u;
    }
    return (SCAR_M2E_U32)SCAR_QW4_SC_PRE_BLK;
}
/* Wave 2I-2 DRY: Byte footprint of packed [q_meta(2*u32) | q_f16(hd*half)] per head inside dead d_work_e + o0_off
 * (q_meta FIRST guarantees 8B alignment of q_f16 for half4 loads when hd%4==0 and fits <= 4*t_cnt*n_q*hd iff hd>=4). */
SCAR_M2E_FN SCAR_M2E_U64 scar_core_qw4_q_pre_f16_bytes(
    SCAR_M2E_U32 t_cnt,
    SCAR_M2E_U32 n_q,
    SCAR_M2E_U32 hd
) {
    return ((SCAR_M2E_U64)t_cnt * (SCAR_M2E_U64)n_q) * ((SCAR_M2E_U64)8ULL + (SCAR_M2E_U64)2ULL * (SCAR_M2E_U64)hd);
}
/* Wave 2H-2 DRY: Single-source co-located GPU sc_biorth_knorm uint32 layout (0 extra GPU bindings under BIORTH_FP16!).
 *   [0 .. n_kv * bmax)          : sc_biorth_knorm[n_kv, bmax] (packed 2^E norm)
 *   [n_kv * bmax .. 2*n_kv*bmax): sc_biorth_kv_exp[n_kv, bmax] (iff biorth_fp16 != 0) */
SCAR_M2E_FN SCAR_M2E_U32 scar_core_qw4_biorth_knorm_words(
    SCAR_M2E_U32 n_kv,
    SCAR_M2E_U32 bmax,
    int biorth_fp16
) {
    SCAR_M2E_U32 base = n_kv * bmax;
    return (biorth_fp16 != 0) ? (base * (SCAR_M2E_U32)2u) : base;
}
SCAR_M2E_FN SCAR_M2E_U32 scar_core_qw4_biorth_bkvexp_off(SCAR_M2E_U32 n_kv, SCAR_M2E_U32 bmax) {
    return n_kv * bmax;
}
/* Wave 2H-2 / Wave L1 DRY: Single-source d_work_sc float offset & chunk-stash metadata pack/unpack helpers
 * shared by scar_qw4_calc_work_sc_bytes, Metal 6a/6b, CUDA, and tests.
 * Layout: [qu_D(D) | k_phase0(kv_out) | k_old_rot(kv_out) | v_old_stash(kv_out) | s_attn(n_kv) | surp(n_kv) |
 *          chunk_stash(SCAR_QW4_SC_PRE_BLK * (2*kv_out + 3*n_kv + 1))] (zero d_L_h!). */
SCAR_M2E_FN SCAR_M2E_U32 scar_core_qw4_chunk_meta_pack_u32(SCAR_M2E_U32 bk) {
    return (SCAR_M2E_U32)0x80000000u | (bk & (SCAR_M2E_U32)0xFFu);
}
SCAR_M2E_FN int scar_core_qw4_chunk_meta_valid(SCAR_M2E_U32 meta) {
    return ((meta & (SCAR_M2E_U32)0x80000000u) != (SCAR_M2E_U32)0u) ? 1 : 0;
}
SCAR_M2E_FN SCAR_M2E_U32 scar_core_qw4_chunk_meta_bucket(SCAR_M2E_U32 meta) {
    return meta & (SCAR_M2E_U32)0xFFu;
}
SCAR_M2E_FN SCAR_M2E_U32 scar_core_qw4_work_sc_chunk_rec_floats(SCAR_M2E_U32 kv_out, SCAR_M2E_U32 n_kv) {
    return (SCAR_M2E_U32)2u * kv_out + (SCAR_M2E_U32)3u * n_kv + (SCAR_M2E_U32)1u;
}
SCAR_M2E_FN SCAR_M2E_U32 scar_core_qw4_work_sc_chunk_off(
    SCAR_M2E_U32 d_model,
    SCAR_M2E_U32 kv_out,
    SCAR_M2E_U32 n_kv
) {
    return d_model + (SCAR_M2E_U32)3u * kv_out + (SCAR_M2E_U32)2u * n_kv;
}
/* Wave 1A-2 DRY: Overflow-safe 16B-aligned deferred chunk W_fast staging tail inside d_work_sc
 * (0 new GPU bindings on 6a-1, 0 edits to 6b chunk_stash layout):
 *   [wfast_ku(PRE_BLK * kv_stride) | wfast_pred(PRE_BLK * kv_stride) | wfast_flags(PRE_BLK)]. */
SCAR_M2E_FN SCAR_M2E_U32 scar_core_qw4_wfast_kv_stride(SCAR_M2E_U32 kv_out) {
    if (kv_out == (SCAR_M2E_U32)0u || kv_out > (SCAR_M2E_U32)0xFFFFFFFCu) return (SCAR_M2E_U32)0u;
    return (kv_out + (SCAR_M2E_U32)3u) & ~(SCAR_M2E_U32)3u;
}
SCAR_M2E_FN SCAR_M2E_U32 scar_core_qw4_work_sc_wfast_ku_off(
    SCAR_M2E_U32 d_model,
    SCAR_M2E_U32 kv_out,
    SCAR_M2E_U32 n_kv
) {
    SCAR_M2E_U64 chk_off = (SCAR_M2E_U64)d_model + (SCAR_M2E_U64)3ULL * (SCAR_M2E_U64)kv_out + (SCAR_M2E_U64)2ULL * (SCAR_M2E_U64)n_kv;
    SCAR_M2E_U64 rec     = (SCAR_M2E_U64)2ULL * (SCAR_M2E_U64)kv_out + (SCAR_M2E_U64)3ULL * (SCAR_M2E_U64)n_kv + (SCAR_M2E_U64)1ULL;
    SCAR_M2E_U64 end_chk = chk_off + (SCAR_M2E_U64)SCAR_QW4_SC_PRE_BLK * rec;
    SCAR_M2E_U64 aligned = (end_chk + (SCAR_M2E_U64)3ULL) & ~(SCAR_M2E_U64)3ULL;
    return (aligned > (SCAR_M2E_U64)0xFFFFFFFFULL) ? (SCAR_M2E_U32)0u : (SCAR_M2E_U32)aligned;
}
SCAR_M2E_FN SCAR_M2E_U32 scar_core_qw4_work_sc_wfast_pred_off(
    SCAR_M2E_U32 d_model,
    SCAR_M2E_U32 kv_out,
    SCAR_M2E_U32 n_kv
) {
    SCAR_M2E_U32 ku_off = scar_core_qw4_work_sc_wfast_ku_off(d_model, kv_out, n_kv);
    SCAR_M2E_U32 kvs    = scar_core_qw4_wfast_kv_stride(kv_out);
    if (ku_off == (SCAR_M2E_U32)0u || kvs == (SCAR_M2E_U32)0u) return (SCAR_M2E_U32)0u;
    SCAR_M2E_U64 off = (SCAR_M2E_U64)ku_off + (SCAR_M2E_U64)SCAR_QW4_SC_PRE_BLK * (SCAR_M2E_U64)kvs;
    return (off > (SCAR_M2E_U64)0xFFFFFFFFULL) ? (SCAR_M2E_U32)0u : (SCAR_M2E_U32)off;
}
SCAR_M2E_FN SCAR_M2E_U32 scar_core_qw4_work_sc_wfast_flags_off(
    SCAR_M2E_U32 d_model,
    SCAR_M2E_U32 kv_out,
    SCAR_M2E_U32 n_kv
) {
    SCAR_M2E_U32 pr_off = scar_core_qw4_work_sc_wfast_pred_off(d_model, kv_out, n_kv);
    SCAR_M2E_U32 kvs    = scar_core_qw4_wfast_kv_stride(kv_out);
    if (pr_off == (SCAR_M2E_U32)0u || kvs == (SCAR_M2E_U32)0u) return (SCAR_M2E_U32)0u;
    SCAR_M2E_U64 off = (SCAR_M2E_U64)pr_off + (SCAR_M2E_U64)SCAR_QW4_SC_PRE_BLK * (SCAR_M2E_U64)kvs;
    return (off > (SCAR_M2E_U64)0xFFFFFFFFULL) ? (SCAR_M2E_U32)0u : (SCAR_M2E_U32)off;
}
SCAR_M2E_FN int scar_core_qw4_can_defer_chunk_wfast(
    SCAR_M2E_U32 t_cnt,
    SCAR_M2E_U32 kv_dim,
    SCAR_M2E_U32 h_kv_sub,
    SCAR_M2E_U32 sub_d,
    SCAR_M2E_U32 n_kv,
    SCAR_M2E_U32 hd
) {
    if (t_cnt < (SCAR_M2E_U32)SCAR_QW4_WFAST_DEFER_MIN_BATCH ||
        t_cnt > (SCAR_M2E_U32)SCAR_QW4_SC_PRE_BLK ||
        kv_dim == (SCAR_M2E_U32)0u ||
        sub_d < (SCAR_M2E_U32)4u ||
        sub_d > (SCAR_M2E_U32)SCAR_QW4_WFAST_MAX_SUB_D ||
        (sub_d & (SCAR_M2E_U32)3u) != (SCAR_M2E_U32)0u) {
        return 0;
    }
    if ((SCAR_M2E_U64)h_kv_sub * (SCAR_M2E_U64)sub_d != (SCAR_M2E_U64)kv_dim ||
        (SCAR_M2E_U64)n_kv * (SCAR_M2E_U64)hd != (SCAR_M2E_U64)kv_dim) {
        return 0;
    }
    return 1;
}
/* Wave 2G-1/2I-1 DRY: Exact dirty-slot bitset word counts for T_blk<=64 score precompute
 * Layout: [0..ring_words-1] = physical ring slots; [ring_words + hkv*biorth_words ..] = physical biorth slots. */
SCAR_M2E_FN SCAR_M2E_U32 scar_core_qw4_sc_dirty_ring_words(SCAR_M2E_U32 rl) {
    return (rl + (SCAR_M2E_U32)31u) >> (SCAR_M2E_U32)5u;
}
SCAR_M2E_FN SCAR_M2E_U32 scar_core_qw4_sc_dirty_biorth_words(SCAR_M2E_U32 bmax) {
    return (bmax + (SCAR_M2E_U32)31u) >> (SCAR_M2E_U32)5u;
}
SCAR_M2E_FN SCAR_M2E_U32 scar_core_qw4_sc_dirty_log_words(
    SCAR_M2E_U32 rl,
    SCAR_M2E_U32 n_kv,
    SCAR_M2E_U32 bmax
) {
    return scar_core_qw4_sc_dirty_ring_words(rl) + n_kv * scar_core_qw4_sc_dirty_biorth_words(bmax);
}
/* Wave 2G-1 DRY: Single-source DeltaNet tile-geometry helper shared between Metal host grid sizing, MSL kernels, and tests. */
SCAR_M2E_FN SCAR_M2E_U32 scar_core_qw4_dn_v_tile(
    SCAR_M2E_U32 kd,
    SCAR_M2E_U32 vd,
    SCAR_M2E_U32 tg_size
) {
    if (tg_size == (SCAR_M2E_U32)128u && kd <= (SCAR_M2E_U32)128u) return (SCAR_M2E_U32)8u;
    if (tg_size == (SCAR_M2E_U32)128u && kd <= (SCAR_M2E_U32)256u) return (SCAR_M2E_U32)4u;
    return (vd > (SCAR_M2E_U32)0u) ? vd : (SCAR_M2E_U32)1u;
}
/* Persistent GPU .uscar v2 O(1) hit counter buffer layout (16B-aligned stride: [0..3]=last step, [4..7]=prefill accum) */
#define SCAR_QW4_HIT_BUF_WORDS              8u
#define SCAR_QW4_HIT_BUF_STRIDE             4u
#define SCAR_QW4_HIT_BUF_USCAR_OFF          0u
/* Wave 2K-1 DRY: Single-source .uscar v2 GQA query/observation fold factor (C99 == Metal == CUDA).
 * Floor division o_in / d_model clamped >= 1u (guards d_model == 0 and o_in < d_model without ceiling OOB). */
SCAR_M2E_FN SCAR_M2E_U32 scar_core_qw4_uscar_q_fold(SCAR_M2E_U32 o_in, SCAR_M2E_U32 d_model) {
    return (d_model > (SCAR_M2E_U32)0u && o_in > d_model) ? (o_in / d_model) : (SCAR_M2E_U32)1u;
}
/* Wave S1 (B1): Single-source .uscar v2 mutually orthogonal per-KV-head & V_rem subspace geometry (C11/C++20/CUDA/MSL).
 * Active iff an exact orthogonal decomposition fits in R^D without norm collapse:
 *   - n_kv == 1 && hd <= d_model (Slice(0) = [0..hd), optional V_rem if d_model - hd >= 32), OR
 *   - n_kv >= 2 && n_kv * hd + 32 <= d_model (Slice(0) (+) ... (+) Slice(n_kv-1) (+) V_rem, rem_dim >= 32).
 * Tight MHA (n_kv >= 2 && d_model - n_kv*hd < 32) falls back cleanly to unified full-D folding (per_kv = 0). */
#define SCAR_QW4_SCACHE_FINISH_USCAR_NONE        0u
#define SCAR_QW4_SCACHE_FINISH_USCAR_LEGACY      1u
#define SCAR_QW4_SCACHE_FINISH_USCAR_PER_KV      2u
#define SCAR_QW4_SCACHE_FINISH_USCAR_PER_KV_REM  3u
SCAR_M2E_FN int scar_core_qw4_uscar_per_kv_enabled(
    SCAR_M2E_U32 n_kv,
    SCAR_M2E_U32 hd,
    SCAR_M2E_U32 d_model
) {
    if (n_kv == (SCAR_M2E_U32)0u || hd == (SCAR_M2E_U32)0u) return 0;
    SCAR_M2E_U64 k_out = (SCAR_M2E_U64)n_kv * (SCAR_M2E_U64)hd;
    if (n_kv == (SCAR_M2E_U32)1u) return (k_out <= (SCAR_M2E_U64)d_model) ? 1 : 0;
    return (k_out + (SCAR_M2E_U64)32u <= (SCAR_M2E_U64)d_model) ? 1 : 0;
}
SCAR_M2E_FN SCAR_M2E_U32 scar_core_qw4_uscar_rem_dim(
    SCAR_M2E_U32 n_kv,
    SCAR_M2E_U32 hd,
    SCAR_M2E_U32 d_model
) {
    if (scar_core_qw4_uscar_per_kv_enabled(n_kv, hd, d_model) == 0) return (SCAR_M2E_U32)0u;
    SCAR_M2E_U32 rem = d_model - n_kv * hd;
    return (rem >= (SCAR_M2E_U32)32u) ? rem : (SCAR_M2E_U32)0u;
}
SCAR_M2E_FN SCAR_M2E_U32 scar_core_qw4_uscar_query_rows(
    SCAR_M2E_U32 n_q,
    SCAR_M2E_U32 n_kv,
    SCAR_M2E_U32 hd,
    SCAR_M2E_U32 d_model
) {
    if (scar_core_qw4_uscar_per_kv_enabled(n_kv, hd, d_model) == 0) return (SCAR_M2E_U32)1u;
    return (scar_core_qw4_uscar_rem_dim(n_kv, hd, d_model) > (SCAR_M2E_U32)0u)
        ? (n_q + (SCAR_M2E_U32)1u) : n_q;
}
SCAR_M2E_FN SCAR_M2E_U32 scar_core_qw4_uscar_finish_aux0(
    int want_uscar,
    SCAR_M2E_U32 n_kv,
    SCAR_M2E_U32 hd,
    SCAR_M2E_U32 d_model
) {
    if (want_uscar == 0) return (SCAR_M2E_U32)SCAR_QW4_SCACHE_FINISH_USCAR_NONE;
    if (scar_core_qw4_uscar_per_kv_enabled(n_kv, hd, d_model) == 0) {
        return (SCAR_M2E_U32)SCAR_QW4_SCACHE_FINISH_USCAR_LEGACY;
    }
    return (scar_core_qw4_uscar_rem_dim(n_kv, hd, d_model) > (SCAR_M2E_U32)0u)
        ? (SCAR_M2E_U32)SCAR_QW4_SCACHE_FINISH_USCAR_PER_KV_REM
        : (SCAR_M2E_U32)SCAR_QW4_SCACHE_FINISH_USCAR_PER_KV;
}
/* Single-source 20+12 bit ep.num_groups pack/unpack for SCACHE_FINISH (gqa_rep, hd) & USCAR_CAP_OBS (n_kv, hd).
 * Supports hi up to 1,048,575 (>> 65536 max o_in) and hd up to 4095 (>= SCAR_QW4_MAX_HEAD_DIM = 1024). */
SCAR_M2E_FN SCAR_M2E_U32 scar_core_qw4_uscar_pack_geom_u32(SCAR_M2E_U32 hi, SCAR_M2E_U32 hd) {
    return (hi << (SCAR_M2E_U32)12u) | (hd & (SCAR_M2E_U32)0xFFFu);
}
SCAR_M2E_FN SCAR_M2E_U32 scar_core_qw4_uscar_unpack_hi_u32(SCAR_M2E_U32 packed) {
    return packed >> (SCAR_M2E_U32)12u;
}
SCAR_M2E_FN SCAR_M2E_U32 scar_core_qw4_uscar_unpack_hd_u32(SCAR_M2E_U32 packed) {
    return packed & (SCAR_M2E_U32)0xFFFu;
}
/* Wave 2D-2/2D-3 DRY: Single-source co-located ring_aux (ring_attn_q15 GPU buffer) row counts & offsets (0 extra GPU bindings!).
 * Layout of uint32_t rows (each of length ring_len), with has_birth = (nb >= 2 || is_elastic):
 *   [0 .. n_kv)                            : ring_attn_q15[n_kv, rl]
 *   [n_kv]                                 : ring_birth[rl]           (iff has_birth != 0)
 *   [n_kv + has_birth]                     : ring_tag[rl]             (iff has_tag != 0)
 *   [n_kv + has_birth + has_tag .. +n_kv)  : ring_kv_exp[n_kv, rl]    (iff ring_fp16 != 0) */
SCAR_M2E_FN int scar_core_qw4_ring_aux_has_birth(SCAR_M2E_U32 nb, int is_elastic) {
    return (nb >= (SCAR_M2E_U32)2u || is_elastic != 0) ? 1 : 0;
}
SCAR_M2E_FN SCAR_M2E_U32 scar_core_qw4_ring_aux_birth_off(SCAR_M2E_U32 n_kv, SCAR_M2E_U32 rl) {
    return n_kv * rl;
}
SCAR_M2E_FN SCAR_M2E_U32 scar_core_qw4_ring_aux_tag_off(SCAR_M2E_U32 n_kv, SCAR_M2E_U32 rl, int has_birth) {
    return (n_kv + ((has_birth != 0) ? (SCAR_M2E_U32)1u : (SCAR_M2E_U32)0u)) * rl;
}
SCAR_M2E_FN SCAR_M2E_U32 scar_core_qw4_ring_aux_kvexp_off(
    SCAR_M2E_U32 n_kv,
    SCAR_M2E_U32 rl,
    int has_birth,
    int has_tag
) {
    SCAR_M2E_U32 r = n_kv + ((has_birth != 0) ? (SCAR_M2E_U32)1u : (SCAR_M2E_U32)0u)
                          + ((has_tag   != 0) ? (SCAR_M2E_U32)1u : (SCAR_M2E_U32)0u);
    return r * rl;
}
SCAR_M2E_FN SCAR_M2E_U32 scar_core_qw4_ring_aux_rows(
    SCAR_M2E_U32 n_kv,
    int has_birth,
    int has_tag,
    int ring_fp16
) {
    SCAR_M2E_U32 r = n_kv;
    if (has_birth != 0) r += (SCAR_M2E_U32)1u;
    if (has_tag   != 0) r += (SCAR_M2E_U32)1u;
    if (ring_fp16 != 0) r += n_kv;
    return r;
}
/* Wave 2D-3 DRY: Single-source 2-Zone Elastic Bank-0 FIFO tail length (25% of cap_0, requires cap_0 >= 16). */
SCAR_M2E_FN SCAR_M2E_U32 scar_core_qw4_elastic_tail_len(SCAR_M2E_U32 cap_0) {
    return (cap_0 >= (SCAR_M2E_U32)SCAR_QW4_ELASTIC_MIN_CAP) ? (cap_0 >> (SCAR_M2E_U32)2u) : (SCAR_M2E_U32)0u;
}
SCAR_M2E_FN SCAR_M2E_U32 scar_core_qw4_biorth_bucket_from_proj(
    float s0, float s1, float s2, float s3, float s4, float s5, float s6, SCAR_M2E_U32 kb
) {
    if (kb <= (SCAR_M2E_U32)1u) return (SCAR_M2E_U32)0u;
    SCAR_M2E_U32 b0 = (scar_core_sanitize_f32(s0) >= 0.0f) ? (SCAR_M2E_U32)1u : (SCAR_M2E_U32)0u;
    if (kb == (SCAR_M2E_U32)2u) return b0;
    SCAR_M2E_U32 b1 = (scar_core_sanitize_f32(s1) >= 0.0f) ? (SCAR_M2E_U32)1u : (SCAR_M2E_U32)0u;
    if (kb <= (SCAR_M2E_U32)4u) return (b0 | (b1 << (SCAR_M2E_U32)1u)) % kb;
    SCAR_M2E_U32 b2 = (scar_core_sanitize_f32(s2) >= 0.0f) ? (SCAR_M2E_U32)1u : (SCAR_M2E_U32)0u;
    if (kb <= (SCAR_M2E_U32)8u) return (b0 | (b1 << (SCAR_M2E_U32)1u) | (b2 << (SCAR_M2E_U32)2u)) % kb;
    SCAR_M2E_U32 b3 = (scar_core_sanitize_f32(s3) >= 0.0f) ? (SCAR_M2E_U32)1u : (SCAR_M2E_U32)0u;
    if (kb <= (SCAR_M2E_U32)16u) {
        return (b0 | (b1 << (SCAR_M2E_U32)1u) | (b2 << (SCAR_M2E_U32)2u) | (b3 << (SCAR_M2E_U32)3u)) % kb;
    }
    SCAR_M2E_U32 b4 = (scar_core_sanitize_f32(s4) >= 0.0f) ? (SCAR_M2E_U32)1u : (SCAR_M2E_U32)0u;
    if (kb <= (SCAR_M2E_U32)32u) {
        return (b0 | (b1 << (SCAR_M2E_U32)1u) | (b2 << (SCAR_M2E_U32)2u) |
                (b3 << (SCAR_M2E_U32)3u) | (b4 << (SCAR_M2E_U32)4u)) % kb;
    }
    SCAR_M2E_U32 b5 = (scar_core_sanitize_f32(s5) >= 0.0f) ? (SCAR_M2E_U32)1u : (SCAR_M2E_U32)0u;
    if (kb <= (SCAR_M2E_U32)64u) {
        return (b0 | (b1 << (SCAR_M2E_U32)1u) | (b2 << (SCAR_M2E_U32)2u) |
                (b3 << (SCAR_M2E_U32)3u) | (b4 << (SCAR_M2E_U32)4u) | (b5 << (SCAR_M2E_U32)5u)) % kb;
    }
    SCAR_M2E_U32 b6 = (scar_core_sanitize_f32(s6) >= 0.0f) ? (SCAR_M2E_U32)1u : (SCAR_M2E_U32)0u;
    return (b0 | (b1 << (SCAR_M2E_U32)1u) | (b2 << (SCAR_M2E_U32)2u) |
            (b3 << (SCAR_M2E_U32)3u) | (b4 << (SCAR_M2E_U32)4u) |
            (b5 << (SCAR_M2E_U32)5u) | (b6 << (SCAR_M2E_U32)6u)) % kb;
}
/* Wave 2K-1 DRY: SO(2)-time-invariant NoPE start channel for H_8 Walsh-Rademacher bucket routing.
 * Skips proper-time rotated channels [0..rot_dim-1] whenever an active NoPE subspace exists (hd - rot_dim >= MIN_NOPE_DIM),
 * falling back cleanly to 0u on full-rotary synthetic fixtures (e.g. hd == rot_dim == 64). */
SCAR_M2E_FN SCAR_M2E_U32 scar_core_qw4_biorth_route_c_start(SCAR_M2E_U32 hd, SCAR_M2E_U32 rot_dim) {
    return (rot_dim > (SCAR_M2E_U32)0u && scar_core_qw4_biorth_nope_enabled(hd, rot_dim) != 0)
        ? rot_dim : (SCAR_M2E_U32)0u;
}
/* Wave 2G-2/2H-2/2K-1 DRY: Single-source complete 7-character H_8 Walsh-Rademacher bucket router over [c_start..hd-1]
 * (C99 == Metal MSL == CUDA). Evaluates characters at exact channel index c for 0.0-ULP sequential/SIMD32 identity. */
SCAR_M2E_FN SCAR_M2E_U32 scar_core_qw4_biorth_route_bucket_ex_f32(
#ifdef __METAL_VERSION__
    threadgroup const float* ku,
#else
    const float* ku,
#endif
    SCAR_M2E_U32 c_start,
    SCAR_M2E_U32 hd,
    SCAR_M2E_U32 kb
) {
    if (kb <= (SCAR_M2E_U32)1u || hd == (SCAR_M2E_U32)0u) return (SCAR_M2E_U32)0u;
    SCAR_M2E_U32 cs = (c_start < hd) ? c_start : (SCAR_M2E_U32)0u;
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f, s4 = 0.0f, s5 = 0.0f, s6 = 0.0f;
    for (SCAR_M2E_U32 c = cs; c < hd; ++c) {
        float kc = ku[c];
        s0 += kc * scar_core_walsh_sign0_f32(c);
        if (kb > (SCAR_M2E_U32)2u)  s1 += kc * scar_core_walsh_sign1_f32(c);
        if (kb > (SCAR_M2E_U32)4u)  s2 += kc * scar_core_walsh_sign2_f32(c);
        if (kb > (SCAR_M2E_U32)8u)  s3 += kc * scar_core_walsh_sign3_f32(c);
        if (kb > (SCAR_M2E_U32)16u) s4 += kc * scar_core_walsh_sign4_f32(c);
        if (kb > (SCAR_M2E_U32)32u) s5 += kc * scar_core_walsh_sign5_f32(c);
        if (kb > (SCAR_M2E_U32)64u) s6 += kc * scar_core_walsh_sign6_f32(c);
    }
    return scar_core_qw4_biorth_bucket_from_proj(s0, s1, s2, s3, s4, s5, s6, kb);
}
/* Wave 2H-2 DRY: O(log2 kb) binary-search prefix-sum mapper from linear Biorth slot m_lin to (bk, m_loc)
 * (shared across Apple Metal MSL & NVIDIA CUDA; O(1) division when all_full != 0). */
SCAR_M2E_FN void scar_core_qw4_map_biorth_slot_pref(
    SCAR_M2E_U32 m_lin,
    SCAR_M2E_U32 kb,
    SCAR_M2E_U32 b_sub,
    int all_full,
#ifdef __METAL_VERSION__
    threadgroup const SCAR_M2E_U32* bpref,
#else
    const SCAR_M2E_U32* bpref,
#endif
    SCAR_M2E_THR_PTR(SCAR_M2E_U32) out_bk,
    SCAR_M2E_THR_PTR(SCAR_M2E_U32) out_mloc
) {
    if (kb <= (SCAR_M2E_U32)1u) {
        *out_bk   = (SCAR_M2E_U32)0u;
        *out_mloc = m_lin;
        return;
    }
    if (all_full != 0) {
        SCAR_M2E_U32 bk = m_lin / b_sub;
        *out_bk   = bk;
        *out_mloc = m_lin - bk * b_sub;
        return;
    }
    SCAR_M2E_U32 lo = (SCAR_M2E_U32)0u;
    SCAR_M2E_U32 hi = kb;
    while (lo + (SCAR_M2E_U32)1u < hi) {
        SCAR_M2E_U32 mid = (lo + hi) >> (SCAR_M2E_U32)1u;
        if (m_lin < bpref[mid]) hi = mid;
        else                    lo = mid;
    }
    *out_bk   = lo;
    *out_mloc = m_lin - bpref[lo];
}
SCAR_M2E_FN int scar_core_qw4_biorth_buckets_valid(SCAR_M2E_U32 biorth_buckets) {
    return (biorth_buckets >= (SCAR_M2E_U32)1u &&
            biorth_buckets <= (SCAR_M2E_U32)SCAR_QW4_MAX_BIORTH_BUCKETS &&
            (biorth_buckets & (biorth_buckets - (SCAR_M2E_U32)1u)) == (SCAR_M2E_U32)0u) ? 1 : 0;
}
SCAR_M2E_FN int scar_core_qw4_biorth_geom_valid(
    SCAR_M2E_U32 biorth_slots,
    SCAR_M2E_U32 biorth_buckets,
    SCAR_M2E_U32 max_total_slots
) {
    if (!scar_core_qw4_biorth_buckets_valid(biorth_buckets)) return 0;
    if (biorth_slots < (SCAR_M2E_U32)SCAR_QW4_MIN_BIORTH_SLOTS ||
        biorth_slots > max_total_slots ||
        (biorth_slots % biorth_buckets) != (SCAR_M2E_U32)0u) {
        return 0;
    }
    SCAR_M2E_U32 b_sub = biorth_slots / biorth_buckets;
    return (b_sub >= (SCAR_M2E_U32)SCAR_QW4_MIN_BIORTH_SLOTS &&
            b_sub <= (SCAR_M2E_U32)SCAR_QW4_MAX_BIORTH_BUCKET_SLOTS) ? 1 : 0;
}
/* Wave L1 (L-C) DRY: Power-of-2 Biorth bucket auto-derivation when --biorth-buckets is omitted.
 * With Sparse Active-Set Local Biorth (k <= 16, zero G^{-1}), flat-pool kb == 1 works cleanly up to 512 slots
 * (eliminating cross-hyperplane supersede blind spots on agent-pro b=256 and keeping b_sub <= 512 L2-resident!).
 * For slots > 512 (e.g. 1024 -> 2, 2048 -> 4, 4096 -> 8, 8192 -> 16), picks the smallest valid power-of-2 kb
 * keeping b_sub <= SCAR_QW4_MAX_BIORTH_BUCKET_SLOTS (512u) to preserve multi-TG GPU parallelism at 128K! */
SCAR_M2E_FN SCAR_M2E_U32 scar_core_qw4_auto_biorth_buckets(SCAR_M2E_U32 biorth_slots) {
    if (biorth_slots <= (SCAR_M2E_U32)SCAR_QW4_MAX_BIORTH_BUCKET_SLOTS) {
        return (SCAR_M2E_U32)1u;
    }
    for (SCAR_M2E_U32 kb = (SCAR_M2E_U32)2u; kb <= (SCAR_M2E_U32)SCAR_QW4_MAX_BIORTH_BUCKETS; kb <<= (SCAR_M2E_U32)1u) {
        if (scar_core_qw4_biorth_geom_valid(biorth_slots, kb, (SCAR_M2E_U32)SCAR_QW4_MAX_BIORTH_TOTAL_SLOTS)) {
            return kb;
        }
    }
    return (SCAR_M2E_U32)1u;
}
/* Wave 2D-3 DRY: Single-source ScarGpuQw4SampleParams.cycle_meta pack/unpack & recent-ring chronological index. */
SCAR_M2E_FN SCAR_M2E_U32 scar_core_qw4_pack_samp_cycle_meta(SCAR_M2E_U32 recent_pos, SCAR_M2E_U32 cycle_period) {
    return (recent_pos & (SCAR_M2E_U32)0xFFu) | ((cycle_period & (SCAR_M2E_U32)0xFFu) << (SCAR_M2E_U32)8u);
}
SCAR_M2E_FN SCAR_M2E_U32 scar_core_qw4_samp_cycle_rpos(SCAR_M2E_U32 cycle_meta) {
    return cycle_meta & (SCAR_M2E_U32)0xFFu;
}
SCAR_M2E_FN SCAR_M2E_U32 scar_core_qw4_samp_cycle_period(SCAR_M2E_U32 cycle_meta) {
    return (cycle_meta >> (SCAR_M2E_U32)8u) & (SCAR_M2E_U32)0xFFu;
}
SCAR_M2E_FN SCAR_M2E_U32 scar_core_qw4_recent_chron_idx(
    SCAR_M2E_U32 rlen,
    SCAR_M2E_U32 rpos,
    SCAR_M2E_U32 rev_offset
) {
    SCAR_M2E_U32 cap = (SCAR_M2E_U32)SCAR_QW4_RECENT_RING_CAP;
    if (rlen == (SCAR_M2E_U32)0u || rev_offset >= rlen) return (SCAR_M2E_U32)0u;
    if (rlen < cap) return (rlen - (SCAR_M2E_U32)1u - rev_offset) & (cap - (SCAR_M2E_U32)1u);
    return (rpos + (cap - (SCAR_M2E_U32)1u) - rev_offset) & (cap - (SCAR_M2E_U32)1u);
}
SCAR_M2E_FN int scar_core_qw4_ring_fp16_exp_from_amax_u32(SCAR_M2E_U32 amax_bits) {
    SCAR_M2E_U32 mag = amax_bits & (SCAR_M2E_U32)0x7FFFFFFFu;
    if (mag == (SCAR_M2E_U32)0u || mag > (SCAR_M2E_U32)0x7F800000u) return 0;
    int e_exp = scar_core_f32_amax_exp_from_bits(mag);
    int e_store = e_exp - SCAR_QW4_RING_FP16_EXP_SHIFT;
    if (e_store < SCAR_QW4_RING_FP16_EXP_MIN) e_store = SCAR_QW4_RING_FP16_EXP_MIN;
    if (e_store > SCAR_QW4_RING_FP16_EXP_MAX) e_store = SCAR_QW4_RING_FP16_EXP_MAX;
    return e_store;
}
SCAR_M2E_FN SCAR_M2E_U32 scar_core_qw4_ring_fp16_max_abs_u16(int e_store) {
    return (e_store >= SCAR_QW4_RING_FP16_EXP_MAX)
        ? (SCAR_M2E_U32)SCAR_QW4_RING_FP16_CEIL_ABS_U16
        : (SCAR_M2E_U32)SCAR_QW4_RING_FP16_NORM_MAX_U16;
}
SCAR_M2E_FN SCAR_M2E_U32 scar_core_qw4_ring_fp16_encode_elem_u16(float x, int e_store) {
    float xs = scar_core_sanitize_f32(x);
    if ((SCAR_M2E_F32_BITS(xs) & (SCAR_M2E_U32)0x7FFFFFFFu) == (SCAR_M2E_U32)0u) return (SCAR_M2E_U32)0u;
    float y = scar_core_ldexp_bits_f32(xs, -e_store);
    SCAR_M2E_U32 h = scar_core_f32_to_f16_bits(y);
    SCAR_M2E_U32 sign = h & (SCAR_M2E_U32)0x8000u;
    SCAR_M2E_U32 mag  = h & (SCAR_M2E_U32)0x7FFFu;
    SCAR_M2E_U32 cap  = scar_core_qw4_ring_fp16_max_abs_u16(e_store);
    if (mag > cap) mag = cap;
    return (mag == (SCAR_M2E_U32)0u) ? (SCAR_M2E_U32)0u : (sign | mag);
}
SCAR_M2E_FN float scar_core_qw4_ring_fp16_decode_elem_f32(SCAR_M2E_U32 h_u16, int e_store) {
    if ((h_u16 & (SCAR_M2E_U32)0x7FFFu) == (SCAR_M2E_U32)0u) return 0.0f;
    float f = scar_core_f16_bits_to_f32(h_u16 & (SCAR_M2E_U32)0xFFFFu);
    return scar_core_ldexp_bits_f32(f, e_store);
}
SCAR_M2E_FN SCAR_M2E_U32 scar_core_qw4_ring_fp16_pack_exp_u32(int k_exp, int v_exp) {
    if (k_exp < SCAR_QW4_RING_FP16_EXP_MIN) k_exp = SCAR_QW4_RING_FP16_EXP_MIN;
    if (k_exp > SCAR_QW4_RING_FP16_EXP_MAX) k_exp = SCAR_QW4_RING_FP16_EXP_MAX;
    if (v_exp < SCAR_QW4_RING_FP16_EXP_MIN) v_exp = SCAR_QW4_RING_FP16_EXP_MIN;
    if (v_exp > SCAR_QW4_RING_FP16_EXP_MAX) v_exp = SCAR_QW4_RING_FP16_EXP_MAX;
    SCAR_M2E_U32 lo = ((SCAR_M2E_U32)(k_exp + 65536)) & (SCAR_M2E_U32)0xFFFFu;
    SCAR_M2E_U32 hi = ((SCAR_M2E_U32)(v_exp + 65536)) & (SCAR_M2E_U32)0xFFFFu;
    return lo | (hi << 16);
}
SCAR_M2E_FN int scar_core_qw4_ring_fp16_unpack_k_exp(SCAR_M2E_U32 packed) {
    SCAR_M2E_U32 lo = packed & (SCAR_M2E_U32)0xFFFFu;
    return (lo >= (SCAR_M2E_U32)0x8000u) ? ((int)lo - 65536) : (int)lo;
}
SCAR_M2E_FN int scar_core_qw4_ring_fp16_unpack_v_exp(SCAR_M2E_U32 packed) {
    SCAR_M2E_U32 hi = (packed >> 16) & (SCAR_M2E_U32)0xFFFFu;
    return (hi >= (SCAR_M2E_U32)0x8000u) ? ((int)hi - 65536) : (int)hi;
}
/* Wave D1: Single-source Qw4 <-> .uscar v2 Online RRR & Zero-Sync Biorth Drain constants (C11 + CUDA + Metal MSL) */
#define SCAR_QW4_USCAR_INJ_SCALE_F32        0.5f
#define SCAR_QW4_USCAR_TARGET_GAIN_F32      0.25f
#define SCAR_QW4_USCAR_DRAIN_GAIN_F32       0.20f
#define SCAR_QW4_USCAR_REMEMBER_KAPPA_F32   0.25f
#define SCAR_QW4_USCAR_DRAIN_KAPPA_F32      0.60f
#define SCAR_QW4_USCAR_RIDGE_LAMBDA_F32     0.05f
#define SCAR_QW4_USCAR_MAX_OBS              64u
#define SCAR_QW4_USCAR_DEFAULT_RANK         8u
#define SCAR_QW4_USCAR_REMEMBER_MAX_TOKENS  1024u
#define SCAR_QW4_RRR_DRAIN_REC_META_FLOATS  2u
#define SCAR_QW4_USCAR_CAP_ROW_PAD_FLOATS   4u
#define SCAR_QW4_SC_USCAR_BIT_QUERY         1u
#define SCAR_QW4_SC_USCAR_BIT_DRAIN         2u
#define SCAR_QW4_SC_USCAR_BIT_DISP_GATE     4u
#define SCAR_QW4_USCAR_CLUSTER_COS_F32      0.55f
#define SCAR_QW4_USCAR_CLUSTER_MAX_OBS      16u
#define SCAR_QW4_USCAR_KAPPA_MARGIN_F32     0.08f
#define SCAR_QW4_USCAR_KAPPA_MIN_F32        0.35f
#define SCAR_QW4_USCAR_KAPPA_MAX_F32        0.65f
#define SCAR_QW4_USCAR_KAPPA_SINGLETON_F32  0.50f
#define SCAR_QW4_RRR_DRAIN_RING_CAP         256u
#define SCAR_QW4_RRR_DRAIN_MIN_BATCH        8u
#define SCAR_QW4_RRR_DRAIN_WINDOW_OBS       16u
#define SCAR_QW4_RRR_DRAIN_MAX_WINDOWS      8u
#define SCAR_QW4_RRR_DRAIN_RING_HASHES      64u
#define SCAR_QW4_RRR_DRAIN_HASH_BASE        0x5252524452414940ULL
#define SCAR_QW4_RRR_DRAIN_HASH_MASK        0xFFFFFFFFFFFFFFC0ULL
#define SCAR_QW4_AUTO_RRR_PREFILL_STRIDE    2048u
/* Canonical anchor SCache ordinal (3/4 depth): l_anchor = 27 on 35B (10 SCache layers -> ord 6 -> layer 27),
 * or ord 0 on 1-SCache fixtures, always invariant across CPU and Metal. */
SCAR_M2E_FN SCAR_M2E_U32 scar_core_qw4_uscar_anchor_sc_ord(SCAR_M2E_U32 num_sc_layers) {
    return (num_sc_layers > (SCAR_M2E_U32)1u)
        ? (((SCAR_M2E_U32)3u * (num_sc_layers - (SCAR_M2E_U32)1u)) / (SCAR_M2E_U32)4u)
        : (SCAR_M2E_U32)0u;
}
/* Single-source Biorth drain record float stride: [k_ev(hd), v_ev(hd), birth, score] */
SCAR_M2E_FN SCAR_M2E_U32 scar_core_qw4_rrr_drain_rec_floats(SCAR_M2E_U32 hd) {
    return (SCAR_M2E_U32)2u * hd + (SCAR_M2E_U32)SCAR_QW4_RRR_DRAIN_REC_META_FLOATS;
}
/* Single-source Metal Online-RRR capture row float stride: [qu_D(D), y_fold(D), innov, pad(3)] */
SCAR_M2E_FN SCAR_M2E_U32 scar_core_qw4_uscar_cap_row_floats(SCAR_M2E_U32 d_model) {
    return (SCAR_M2E_U32)2u * d_model + (SCAR_M2E_U32)SCAR_QW4_USCAR_CAP_ROW_PAD_FLOATS;
}
/* Step 2B: Single-source QW4 cross-backend constants, ABI modes & stateless 2^E helpers (C11 + C++20 + CUDA + Metal MSL) */
#define SCAR_QW4_EMPTY_EXP_SENTINEL         (-1000000)
#define SCAR_QW4_EMPTY_EXP_FLOOR            (-999999)
#define SCAR_QW4_WFAST_LR_F32               0.25f
#define SCAR_QW4_HC4_MEAN_SCALE_F32         0.25f
/* Raw FP16 GEMV/GEMM C^1 activation modes */
#define SCAR_QW4_RAW_ACT_NONE               0u
#define SCAR_QW4_RAW_ACT_C1_LOGISTIC        1u
#define SCAR_QW4_RAW_ACT_C1_X_LOGISTIC      2u
#define SCAR_QW4_RAW_ACT_TWO_C1_LOGISTIC    3u
#define SCAR_QW4_RAW_ACT_HC4_CONTRACT       4u
/* ScarGpuQw4ElemParams.mode canonical dispatch modes */
#define SCAR_QW4_ELEM_MODE_RMS_2E           0u
#define SCAR_QW4_ELEM_MODE_C1_GATE_MUL      1u
#define SCAR_QW4_ELEM_MODE_RES_ADD          2u
#define SCAR_QW4_ELEM_MODE_MOE_ACCUM        3u
#define SCAR_QW4_ELEM_MODE_HC_COLLAPSE      4u
#define SCAR_QW4_ELEM_MODE_SCACHE_FINISH    5u
#define SCAR_QW4_ELEM_MODE_HC_CONTRACT      6u
#define SCAR_QW4_ELEM_MODE_QSA_DEINTERLEAVE 7u
#define SCAR_QW4_ELEM_MODE_USCAR_CAP_OBS    8u
#define SCAR_QW4_ELEM_MODE_DN_PREP_QK       9u
#define SCAR_QW4_ELEM_MODE_SCACHE_PREP_Q_SO2 10u
#define SCAR_QW4_ELEM_MODE_CALIB_ACCUM       11u
#define SCAR_QW4_ELEM_MODE_MOE_WARM_COUNT    12u
#define SCAR_QW4_ELEM_MODE_RAW_ACT           13u /* In-place 2^E alpha-scaled SCAR_QW4_RAW_ACT_* epilogue (ep.dim, aux0=use_alpha, aux1=act_mode, alpha) */
#define SCAR_QW4_ELEM_MODE_HC4_CONTRACT_RMS_2E 14u /* Wave M4: Fused hc=4 contraction + 2^E RMS norm (Grid=(1,B,1), 0 d_x_in DRAM traffic) */
#define SCAR_QW4_ELEM_MODE_RES_ADD_HC_RMS_2E   15u /* Wave M4: Fused residual add into h_state + next HC 2^E RMS norm into d_h_tmp (Grid=(hc,B,1)) */
/* Wave M4 DRY: Single-source ep.aux0 bit-31 fused C^1 gate-mul flag for k_qw4_gemv_prep_tiles[_blk64]. */
#define SCAR_QW4_PREP_AUX0_C1_GATE_MUL_BIT  0x80000000u
SCAR_M2E_FN int scar_core_qw4_prep_aux0_c1_gate_mul(SCAR_M2E_U32 aux0) {
    return ((aux0 & (SCAR_M2E_U32)SCAR_QW4_PREP_AUX0_C1_GATE_MUL_BIT) != (SCAR_M2E_U32)0u) ? 1 : 0;
}
SCAR_M2E_FN SCAR_M2E_U32 scar_core_qw4_prep_aux0_slot(SCAR_M2E_U32 aux0) {
    return aux0 & (SCAR_M2E_U32)(~SCAR_QW4_PREP_AUX0_C1_GATE_MUL_BIT);
}
/* Wave M4 DRY: Single-source ep.aux0 pack/unpack for SCAR_QW4_ELEM_MODE_RES_ADD_HC_RMS_2E (bit0=has_inj, bit1=has_w). */
SCAR_M2E_FN SCAR_M2E_U32 scar_core_qw4_pack_res_hc_rms_aux0(int has_inj, int has_w) {
    SCAR_M2E_U32 f = (SCAR_M2E_U32)0u;
    if (has_inj != 0) f |= (SCAR_M2E_U32)1u;
    if (has_w   != 0) f |= (SCAR_M2E_U32)2u;
    return f;
}
SCAR_M2E_FN int scar_core_qw4_res_hc_rms_has_inj(SCAR_M2E_U32 aux0) {
    return ((aux0 & (SCAR_M2E_U32)1u) != (SCAR_M2E_U32)0u) ? 1 : 0;
}
SCAR_M2E_FN int scar_core_qw4_res_hc_rms_has_w(SCAR_M2E_U32 aux0) {
    return ((aux0 & (SCAR_M2E_U32)2u) != (SCAR_M2E_U32)0u) ? 1 : 0;
}
/* Wave 2G-1 DRY: Backward-compatible ScarGpuQw4ElemParams.aux0 pack/unpack for SCAR_QW4_ELEM_MODE_RMS_2E
 * (bit 0 = has_w, bit 1 = skip_rms, bit 2 = apply_z_gate, bits [3..31] = explicit row_stride; 0/1 match legacy has_w!). */
#define SCAR_QW4_RMS_AUX0_HAS_W_BIT         0x01u
#define SCAR_QW4_RMS_AUX0_SKIP_RMS_BIT      0x02u
#define SCAR_QW4_RMS_AUX0_Z_GATE_BIT        0x04u
#define SCAR_QW4_RMS_AUX0_STRIDE_SHIFT      3u
SCAR_M2E_FN SCAR_M2E_U32 scar_core_qw4_pack_rms_aux0(
    int has_w,
    int skip_rms,
    int apply_z_gate,
    SCAR_M2E_U32 row_stride
) {
    SCAR_M2E_U32 f = (SCAR_M2E_U32)0u;
    if (has_w        != 0) f |= (SCAR_M2E_U32)SCAR_QW4_RMS_AUX0_HAS_W_BIT;
    if (skip_rms     != 0) f |= (SCAR_M2E_U32)SCAR_QW4_RMS_AUX0_SKIP_RMS_BIT;
    if (apply_z_gate != 0) f |= (SCAR_M2E_U32)SCAR_QW4_RMS_AUX0_Z_GATE_BIT;
    f |= (row_stride << (SCAR_M2E_U32)SCAR_QW4_RMS_AUX0_STRIDE_SHIFT);
    return f;
}
SCAR_M2E_FN int scar_core_qw4_rms_aux0_has_w(SCAR_M2E_U32 aux0) {
    return ((aux0 & (SCAR_M2E_U32)SCAR_QW4_RMS_AUX0_HAS_W_BIT) != (SCAR_M2E_U32)0u) ? 1 : 0;
}
SCAR_M2E_FN int scar_core_qw4_rms_aux0_skip_rms(SCAR_M2E_U32 aux0) {
    return ((aux0 & (SCAR_M2E_U32)SCAR_QW4_RMS_AUX0_SKIP_RMS_BIT) != (SCAR_M2E_U32)0u) ? 1 : 0;
}
SCAR_M2E_FN int scar_core_qw4_rms_aux0_apply_z_gate(SCAR_M2E_U32 aux0) {
    return ((aux0 & (SCAR_M2E_U32)SCAR_QW4_RMS_AUX0_Z_GATE_BIT) != (SCAR_M2E_U32)0u) ? 1 : 0;
}
SCAR_M2E_FN SCAR_M2E_U32 scar_core_qw4_rms_aux0_row_stride(SCAR_M2E_U32 aux0) {
    return aux0 >> (SCAR_M2E_U32)SCAR_QW4_RMS_AUX0_STRIDE_SHIFT;
}
/* ScarGpuEngramFuseParams.flags bitmask (exact bit order: bit0=CONV, bit1=NORM_KEY, bit2=NORM_QUERY, bit3=NORM_CONV) */
#define SCAR_QW4_ENGRAM_FLAG_HAS_CONV       0x01u
#define SCAR_QW4_ENGRAM_FLAG_HAS_NORM_KEY   0x02u
#define SCAR_QW4_ENGRAM_FLAG_HAS_NORM_QUERY 0x04u
#define SCAR_QW4_ENGRAM_FLAG_HAS_NORM_CONV  0x08u
#define SCAR_QW4_ENGRAM_FLAG_BATCH_CONV_ONLY 0x10u
/* Single-source 2^E FTZ-safe .uscar v2 query/observation fold mean across q_fold tiles of stride D (C11/C++20/CUDA/MSL). */
SCAR_M2E_FN float scar_core_qw4_fold_mean_2e_f32(
#ifdef __METAL_VERSION__
    device const float* src,
#else
    const float* src,
#endif
    SCAR_M2E_U32 c,
    SCAR_M2E_U32 D,
    SCAR_M2E_U32 o_in,
    SCAR_M2E_U32 q_fold
) {
    if (q_fold <= (SCAR_M2E_U32)1u) {
        return (c < o_in) ? scar_core_sanitize_f32(src[c]) : 0.0f;
    }
    SCAR_M2E_U32 inv_qf_u = SCAR_M2E_F32_BITS(1.0f / (float)q_fold);
    float ym = 0.0f;
    int   ye = 0;
    for (SCAR_M2E_U32 f = (SCAR_M2E_U32)0u; f < q_fold; ++f) {
        SCAR_M2E_U64 src_i = (SCAR_M2E_U64)f * (SCAR_M2E_U64)D + (SCAR_M2E_U64)c;
        if (src_i < (SCAR_M2E_U64)o_in) {
            scar_core_fma_2e_bits(SCAR_M2E_F32_BITS(scar_core_sanitize_f32(src[src_i])), inv_qf_u, &ym, &ye);
        }
    }
    return (ym != 0.0f) ? scar_core_ldexp_bits_f32(ym, ye) : 0.0f;
}
/* Wave S1 (B1): Exact-count per-coordinate 2^E fold mean for V_rem when o_in % rem_dim != 0 (e.g. Qwen4 4096 % 1536). */
SCAR_M2E_FN float scar_core_qw4_fold_mean_rem_2e_f32(
#ifdef __METAL_VERSION__
    device const float* src,
#else
    const float* src,
#endif
    SCAR_M2E_U32 r,
    SCAR_M2E_U32 rem_dim,
    SCAR_M2E_U32 o_in
) {
    if (rem_dim == (SCAR_M2E_U32)0u || r >= o_in) return 0.0f;
    SCAR_M2E_U32 cnt = (SCAR_M2E_U32)1u + (o_in - (SCAR_M2E_U32)1u - r) / rem_dim;
    return scar_core_qw4_fold_mean_2e_f32(src, r, rem_dim, o_in, cnt);
}
/* Wave S1 (B1 + R3) DRY: Single-source per-coordinate .uscar v2 query/observation fold across all 3 regimes
 * (!per_kv legacy/tight-MHA, per_kv + V_rem, per_kv MQA rem_dim == 0; C11/C++20/CUDA/Metal MSL, bounds-checked). */
SCAR_M2E_FN float scar_core_qw4_uscar_fold_coord_2e_f32(
#ifdef __METAL_VERSION__
    device const float* src,
#else
    const float* src,
#endif
    SCAR_M2E_U32 c,
    SCAR_M2E_U32 D,
    SCAR_M2E_U32 o_in,
    SCAR_M2E_U32 n_kv,
    SCAR_M2E_U32 hd,
    SCAR_M2E_U32 q_fold
) {
    if (c >= D || D == (SCAR_M2E_U32)0u || o_in == (SCAR_M2E_U32)0u) return 0.0f;
    if (scar_core_qw4_uscar_per_kv_enabled(n_kv, hd, D) == 0) {
        SCAR_M2E_U32 qf = (q_fold > (SCAR_M2E_U32)0u) ? q_fold : scar_core_qw4_uscar_q_fold(o_in, D);
        return scar_core_qw4_fold_mean_2e_f32(src, c, D, o_in, qf);
    }
    SCAR_M2E_U32 k_out   = n_kv * hd;
    SCAR_M2E_U32 rem_dim = scar_core_qw4_uscar_rem_dim(n_kv, hd, D);
    if (rem_dim > (SCAR_M2E_U32)0u) {
        return (c >= k_out) ? scar_core_qw4_fold_mean_rem_2e_f32(src, c - k_out, rem_dim, o_in) : 0.0f;
    }
    /* Reachable only for MQA (n_kv == 1u, k_out == hd > 0u, D - hd < 32u). */
    if (c >= hd) return 0.0f;
    SCAR_M2E_U32 gqa_rep = (o_in >= hd) ? (o_in / hd) : (SCAR_M2E_U32)1u;
    return scar_core_qw4_fold_mean_2e_f32(src, c, hd, o_in, gqa_rep);
}
/* Wave L2 (L-A) DRY: Unconditioned Tsallis-1.5 non-sink concentration gate for .uscar v2 Slice(hkv) injection.
 * Uses c_eff = clamp(p_ns_32, 0, 1) (unconditioned, NOT p_ns_32 / p_ns^(3/2)) so sink fallback (p_sink=0.85, p1=0.15)
 * opens cleanly (g_u ~ 0.44) while sharp G09 Ring/Biorth hits (p1=0.95) stay muted (g_u < 0.003).
 * Applied ONLY to per-KV Slice(hkv) rows [0..n_q-1]; V_rem row n_q remains ungated at SCAR_QW4_USCAR_INJ_SCALE_F32. */
SCAR_M2E_FN float scar_core_qw4_uscar_disp_gate_f32(float p_ns_32) {
    float c = scar_core_clamp_unit_f32(p_ns_32);
    float d = 1.0f - c;
    return SCAR_QW4_USCAR_INJ_SCALE_F32 * (d * d);
}
/* Wave L2 (L-A) DRY: Empirical adaptive spherical cap horizon kappa_c for clustered per-KV RRR cartridges. */
SCAR_M2E_FN float scar_core_qw4_uscar_adaptive_kappa_f32(float c_min, SCAR_M2E_U32 count) {
    if (count <= (SCAR_M2E_U32)1u) return SCAR_QW4_USCAR_KAPPA_SINGLETON_F32;
    float cm = scar_core_sanitize_f32(c_min);
    float k  = cm - SCAR_QW4_USCAR_KAPPA_MARGIN_F32;
    if (k < SCAR_QW4_USCAR_KAPPA_MIN_F32) k = SCAR_QW4_USCAR_KAPPA_MIN_F32;
    if (k > SCAR_QW4_USCAR_KAPPA_MAX_F32) k = SCAR_QW4_USCAR_KAPPA_MAX_F32;
    return k;
}
/* Wave S1 (B1 + R4) / Wave L2 (L-A/R2) DRY: Single-source .uscar v2 SCACHE_FINISH per-coordinate scaled injection
 * across LEGACY, PER_KV, and PER_KV_REM regimes (C11/C++20/CUDA/Metal MSL, fail-closed bounds-checked).
 * Reads per-head unconditioned dispersion gate g_u(hq) from tail buf_b[q_rows*D + hq] for Slice(hkv)
 * while keeping V_rem row n_q and LEGACY ungated at SCAR_QW4_USCAR_INJ_SCALE_F32. */
SCAR_M2E_FN float scar_core_qw4_uscar_finish_inj_f32(
#ifdef __METAL_VERSION__
    device const float* buf_b,
#else
    const float* buf_b,
#endif
    SCAR_M2E_U32 idx,
    SCAR_M2E_U32 o_in,
    SCAR_M2E_U32 D,
    SCAR_M2E_U32 aux0,
    SCAR_M2E_U32 packed_geom
) {
#ifndef __METAL_VERSION__
    if (!buf_b) return 0.0f;
#endif
    if (D == (SCAR_M2E_U32)0u || idx >= o_in ||
        aux0 == (SCAR_M2E_U32)SCAR_QW4_SCACHE_FINISH_USCAR_NONE ||
        aux0 > (SCAR_M2E_U32)SCAR_QW4_SCACHE_FINISH_USCAR_PER_KV_REM) {
        return 0.0f;
    }
    if (aux0 == (SCAR_M2E_U32)SCAR_QW4_SCACHE_FINISH_USCAR_LEGACY) {
        return scar_core_sanitize_f32(SCAR_QW4_USCAR_INJ_SCALE_F32 * scar_core_sanitize_f32(buf_b[idx % D]));
    }
    SCAR_M2E_U32 gqa_rep = scar_core_qw4_uscar_unpack_hi_u32(packed_geom);
    SCAR_M2E_U32 hd      = scar_core_qw4_uscar_unpack_hd_u32(packed_geom);
    if (gqa_rep == (SCAR_M2E_U32)0u || hd == (SCAR_M2E_U32)0u || (o_in % hd) != (SCAR_M2E_U32)0u) {
        return 0.0f;
    }
    SCAR_M2E_U32 n_q = o_in / hd;
    if ((n_q % gqa_rep) != (SCAR_M2E_U32)0u) return 0.0f;
    SCAR_M2E_U32 n_kv = n_q / gqa_rep;
    if (scar_core_qw4_uscar_per_kv_enabled(n_kv, hd, D) == 0) return 0.0f;
    SCAR_M2E_U32 hq  = idx / hd;
    SCAR_M2E_U32 d_i = idx - hq * hd;
    SCAR_M2E_U32 hkv = hq / gqa_rep;
    SCAR_M2E_U64 col = (SCAR_M2E_U64)hkv * (SCAR_M2E_U64)hd + (SCAR_M2E_U64)d_i;
    if (col >= (SCAR_M2E_U64)D) return 0.0f;
    SCAR_M2E_U32 q_rows = (aux0 == (SCAR_M2E_U32)SCAR_QW4_SCACHE_FINISH_USCAR_PER_KV_REM)
        ? (n_q + (SCAR_M2E_U32)1u) : n_q;
    float g_slice = SCAR_QW4_USCAR_INJ_SCALE_F32;
    float g_raw = scar_core_sanitize_f32(buf_b[(SCAR_M2E_U64)q_rows * (SCAR_M2E_U64)D + (SCAR_M2E_U64)hq]);
    if (!(g_raw > 0.0f)) g_slice = 0.0f;
    else if (g_raw < SCAR_QW4_USCAR_INJ_SCALE_F32) g_slice = g_raw;
    float inj = scar_core_sanitize_f32(g_slice * scar_core_sanitize_f32(buf_b[(SCAR_M2E_U64)hq * (SCAR_M2E_U64)D + col]));
    if (aux0 == (SCAR_M2E_U32)SCAR_QW4_SCACHE_FINISH_USCAR_PER_KV_REM) {
        SCAR_M2E_U32 rem_dim = scar_core_qw4_uscar_rem_dim(n_kv, hd, D);
        if (rem_dim > (SCAR_M2E_U32)0u) {
            SCAR_M2E_U32 k_out = n_kv * hd;
            float v_rem = scar_core_sanitize_f32(buf_b[(SCAR_M2E_U64)n_q * (SCAR_M2E_U64)D + (SCAR_M2E_U64)k_out + (SCAR_M2E_U64)(idx % rem_dim)]);
            inj = scar_core_sanitize_f32(inj + scar_core_sanitize_f32(SCAR_QW4_USCAR_INJ_SCALE_F32 * v_rem));
        }
    }
    return inj;
}
/* Wave 2K-2 DRY: Single-source 0.0-ULP Hyper-Connection 4-stream gated contraction (C11/C++20/CUDA/Metal MSL).
 * Checks fast-normal [2^-40, 2^40] on sanitized h0..h3 AND post-logistic g0..g3 (AGX-FTZ immune at raw <= -80),
 * uses explicit pairwise scalar association under -ffp-contract=off/-fno-fast-math so B=1 fused GEMV == B>1 HC_CONTRACT,
 * and falls back to exact 2^E Sterbenz-Dekker accumulation + FTZ-safe ldexp when any input/gate is extreme/subnormal. */
SCAR_M2E_FN float scar_core_qw4_hc4_contract_2e_f32(
    float h0_in, float h1_in, float h2_in, float h3_in,
    float raw0_in, float raw1_in, float raw2_in, float raw3_in
) {
    float h0 = scar_core_sanitize_f32(h0_in);
    float h1 = scar_core_sanitize_f32(h1_in);
    float h2 = scar_core_sanitize_f32(h2_in);
    float h3 = scar_core_sanitize_f32(h3_in);
    float g0 = scar_core_c1_logistic_f32(scar_core_sanitize_f32(raw0_in));
    float g1 = scar_core_c1_logistic_f32(scar_core_sanitize_f32(raw1_in));
    float g2 = scar_core_c1_logistic_f32(scar_core_sanitize_f32(raw2_in));
    float g3 = scar_core_c1_logistic_f32(scar_core_sanitize_f32(raw3_in));
    if (scar_core_f32_is_fast_normal(h0) && scar_core_f32_is_fast_normal(h1) &&
        scar_core_f32_is_fast_normal(h2) && scar_core_f32_is_fast_normal(h3) &&
        scar_core_f32_is_fast_normal(g0) && scar_core_f32_is_fast_normal(g1) &&
        scar_core_f32_is_fast_normal(g2) && scar_core_f32_is_fast_normal(g3)) {
        float s01 = h0 * g0 + h1 * g1;
        float s23 = h2 * g2 + h3 * g3;
        return scar_core_sanitize_f32((s01 + s23) * SCAR_QW4_HC4_MEAN_SCALE_F32);
    }
    float acc_m = 0.0f;
    int   acc_e = 0;
    scar_core_fma_2e_bits(SCAR_M2E_F32_BITS(h0), SCAR_M2E_F32_BITS(g0), &acc_m, &acc_e);
    scar_core_fma_2e_bits(SCAR_M2E_F32_BITS(h1), SCAR_M2E_F32_BITS(g1), &acc_m, &acc_e);
    scar_core_fma_2e_bits(SCAR_M2E_F32_BITS(h2), SCAR_M2E_F32_BITS(g2), &acc_m, &acc_e);
    scar_core_fma_2e_bits(SCAR_M2E_F32_BITS(h3), SCAR_M2E_F32_BITS(g3), &acc_m, &acc_e);
    return (acc_m != 0.0f)
        ? scar_core_sanitize_f32(scar_core_ldexp_bits_f32(acc_m, scar_core_sat_add_i32(acc_e, -2)))
        : 0.0f;
}
SCAR_M2E_FN int scar_core_qw4_biorth_all_full(SCAR_M2E_U32 bcnt, SCAR_M2E_U32 kb, SCAR_M2E_U32 b_sub) {
    return (kb <= (SCAR_M2E_U32)1u || bcnt == kb * b_sub) ? 1 : 0;
}
SCAR_M2E_FN float scar_core_qw4_apply_raw_act_f32(float x, SCAR_M2E_U32 act_mode) {
    float res = scar_core_sanitize_f32(x);
    if (act_mode == (SCAR_M2E_U32)SCAR_QW4_RAW_ACT_C1_LOGISTIC)      return scar_core_c1_logistic_f32(res);
    if (act_mode == (SCAR_M2E_U32)SCAR_QW4_RAW_ACT_C1_X_LOGISTIC)    return scar_core_c1_x_logistic_f32(res);
    if (act_mode == (SCAR_M2E_U32)SCAR_QW4_RAW_ACT_TWO_C1_LOGISTIC)  return 2.0f * scar_core_c1_logistic_f32(res);
    return res;
}
SCAR_M2E_FN float scar_core_qw4_biorth_sal_ema_f32(float s_base, float prev_ema) {
    float dec = prev_ema * SCAR_QW4_BIORTH_SPAN_MOM_F32;
    float v = (s_base > dec) ? s_base : dec;
    if (!scar_core_isfinite_f32(v) || v < 0.0f) return 0.0f;
    return (v > SCAR_QW4_BIORTH_SAL_CAP_F32) ? SCAR_QW4_BIORTH_SAL_CAP_F32 : v;
}
SCAR_M2E_FN SCAR_M2E_U32 scar_core_qw4_ring_age_u32(
    SCAR_M2E_U32 cur_slot,
    SCAR_M2E_U32 slot,
    SCAR_M2E_U32 ring_len
) {
    if (ring_len == (SCAR_M2E_U32)0u) return (SCAR_M2E_U32)0u;
    return (cur_slot >= slot) ? (cur_slot - slot) : (cur_slot + ring_len - slot);
}
SCAR_M2E_FN void scar_core_qw4_deltanet_gates_f32(
    float a_log_v,
    float dt_bias_v,
    float a_raw_v,
    float b_raw_v,
    SCAR_M2E_THR_PTR(float) out_alpha,
    SCAR_M2E_THR_PTR(float) out_beta
) {
    float al   = scar_core_sanitize_f32(a_log_v);
    float dt   = scar_core_sanitize_f32(dt_bias_v);
    float sp   = scar_core_c1_softpos_f32(scar_core_sanitize_f32(a_raw_v) + dt);
    float rate = scar_core_c1_exp_rate_f32(al) * sp;
    *out_alpha = scar_core_c1_decay_f32(rate);
    *out_beta  = scar_core_c1_logistic_f32(scar_core_sanitize_f32(b_raw_v));
}
/* Wave S1 (B4c): Latency-invariant relative-age + exact phrase-guarded in-place NoPE supersede eligibility (C11/C++20/CUDA/MSL).
 * Enforces exact k = 1.0f within the same-phrase window (evict_step - slot_birth <= 12, zero ring-residency leak!)
 * and applies relative age_factor(evict_step, slot_birth) * 0.75x strictly when diff > 12, scaling unclamped finite
 * slot_sal via 2^E frexp/ldexp_bits + pure-bit IEEE-754 total order (100% AGX DAZ/FTZ-immune, fail-closed on NaN/+-Inf). */
SCAR_M2E_FN int scar_core_qw4_biorth_supersede_eligible_ex_f32(
    SCAR_M2E_U32 evict_step,
    SCAR_M2E_U32 slot_birth,
    float cand_sal,
    float slot_sal,
    float sal_decay
) {
    if (evict_step <= slot_birth) return 0;
    SCAR_M2E_U32 uc = SCAR_M2E_F32_BITS(cand_sal);
    SCAR_M2E_U32 us = SCAR_M2E_F32_BITS(slot_sal);
    if (!scar_core_f32_bits_is_pos_finite(uc)) return 0;
    if ((us & (SCAR_M2E_U32)0x7F800000u) == (SCAR_M2E_U32)0x7F800000u) return 0;
    if (!scar_core_f32_bits_is_pos_finite(us)) return 1;
    SCAR_M2E_U32 diff = evict_step - slot_birth;
    SCAR_M2E_U32 ue = us;
    if (diff > (SCAR_M2E_U32)SCAR_QW4_RING_NB_MAX_BIRTH_DIFF) {
        float k = scar_core_qw4_biorth_age_factor_f32(evict_step, slot_birth, sal_decay) *
                  SCAR_QW4_BIORTH_MUT_SAL_MARGIN_F32;
        int es = 0;
        float ms = scar_core_frexp_ieee_bits(us, &es);
        float eff_slot_sal = scar_core_ldexp_bits_f32(ms * k, es);
        ue = SCAR_M2E_F32_BITS(eff_slot_sal);
        if ((ue & (SCAR_M2E_U32)0x7F800000u) == (SCAR_M2E_U32)0x7F800000u) return 0;
    }
    return (scar_core_f32_bits_to_total_order(uc) >= scar_core_f32_bits_to_total_order(ue)) ? 1 : 0;
}

#ifdef SCAR_QW4_MATH_OWNED_M2E
#undef SCAR_M2E_SQRTF
#undef SCAR_M2E_BITS_F32
#undef SCAR_M2E_F32_BITS
#undef SCAR_M2E_THR_PTR
#undef SCAR_M2E_U64
#undef SCAR_M2E_U32
#undef SCAR_M2E_FN
#undef SCAR_QW4_MATH_OWNED_M2E
#endif

#if defined(__cplusplus) && !defined(__METAL_VERSION__)
}
#endif

#endif /* SCAR_QW4_MATH_INC */
