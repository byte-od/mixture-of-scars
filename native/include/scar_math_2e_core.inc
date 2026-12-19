/*
 * native/include/scar_math_2e_core.inc
 *
 * Canonical Single-Source IEEE-754 Bit-Exact Sterbenz-Dekker 2^E Core,
 * C^1 Spherical Cap Resonance, and Non-Vacuum Token-to-Byte Mapping
 * shared identically across C99/C11, C++20, NVIDIA CUDA (scar_math_2e.h),
 * and Apple Metal Shading Language (src/metal/scar_infer_shaders.metal).
 *
 * Required caller macros before #include "scar_math_2e_core.inc":
 *   SCAR_M2E_FN          : function qualifier (SCAR_HD or inline)
 *   SCAR_M2E_U32         : 32-bit unsigned integer type (uint32_t or uint)
 *   SCAR_M2E_U64         : 64-bit unsigned integer type (uint64_t or ulong)
 *   SCAR_M2E_U8          : 8-bit unsigned integer type (uint8_t or uchar)
 *   SCAR_M2E_THR_PTR(T)  : pointer to thread-local scalar (T* or thread T*)
 *   SCAR_M2E_F32_BITS(x) : bit-exact float -> u32 reinterpretation
 *   SCAR_M2E_BITS_F32(u) : bit-exact u32 -> float reinterpretation
 *   SCAR_M2E_FLT_MAX     : maximum finite IEEE-754 binary32 (3.402823466e+38f)
 *   SCAR_M2E_SQRTF(x)    : single-precision square root (sqrtf in C/CUDA, sqrt in MSL)
 *   SCAR_M2E_COSF(x)     : single-precision cosine (cosf in C/CUDA, cos in MSL)
 *   SCAR_M2E_SINF(x)     : single-precision sine (sinf in C/CUDA, sin in MSL)
 *   SCAR_M2E_POWF(a, b)  : single-precision power (powf in C/CUDA, pow in MSL)
 *   SCAR_M2E_FLOORF(x)   : single-precision floor (floorf in C/CUDA, floor in MSL)
 *   SCAR_M2E_POPCNT64(x) : 64-bit population count (__builtin_popcountll / __popcll / popcount)
 *   SCAR_M2E_CS_REAL     : Conway-Sloane E8 accumulator real type (double in C/CUDA, float in MSL)
 *   SCAR_M2E_CS_ABS(x)   : absolute value on SCAR_M2E_CS_REAL (fabs in C/CUDA, scar_core_abs_f32 in MSL)
 */

/* Canonical single-source IEEE-754, Sci2D, Frontend, SCache, Cayley, MoS & Point3D constants
 * (compile-time macros only — zero mutable VRAM globals; shared by C11, C++20, CUDA & Metal MSL) */
#ifndef SCAR_IEEE_F32_QNAN_BITS
#define SCAR_IEEE_F32_QNAN_BITS               0x7FC00000u
#endif
#ifndef SCAR_IEEE_F32_NEG_ZERO_BITS
#define SCAR_IEEE_F32_NEG_ZERO_BITS           0x80000000u
#endif
#ifndef SCAR_FP16_MAX_F32
#define SCAR_FP16_MAX_F32                     65504.0f
#endif
#ifndef SCAR_FP16_ONE_BITS
#define SCAR_FP16_ONE_BITS                    0x3C00u
#define SCAR_FP16_MAX_LT2_BITS                0x3FFFu
#define SCAR_FP16_TWO_BITS                    0x4000u
#endif
#ifndef SCAR_SCI2D_CODEC_D4_VQ4
#define SCAR_SCI2D_CODEC_D4_VQ4               0u
#define SCAR_SCI2D_CODEC_GOSSET_E8            1u
#define SCAR_SCI2D_G0_SCALE_SENTINEL          (-1.0f)
#define SCAR_SCI2D_SUBFLAG_RAW_BYPASS         0x0001u
#define SCAR_SCI2D_SUBFLAG_BILATERAL_DEQ      0x0002u
#define SCAR_SCI2D_SUBFLAG_PER_RANK_GAMMA     0x0004u
#define SCAR_SCI2D_SUBFLAG_POPCNT_ZMASK       0x0008u
#define SCAR_SCI2D_SUBFLAG_NEG_ZERO_MASK      0x0010u
#define SCAR_SCI2D_SUBFLAG_ROW_SPIKE_CSR      0x0020u
#define SCAR_SCI2D_SUBFLAG_ADAPTIVE_D4        0x0040u
#define SCAR_SCI2D_SUBFLAG_BIORTH_DUAL        0x0080u
#define SCAR_SCI2D_SUBFLAG_POPCNT_NANMASK     0x0100u
#define SCAR_SCI2D_SUBFLAG_BLOCK_MEAN_F16     0x0200u
#define SCAR_SCI2D_SUBFLAG_KNOWN_MASK         0x03FFu
/* Single-source Q8 scale-invariant auto-gate for BLOCK_MEAN_F16 (15% avg per-block DC energy:
 * dc_sum_q8 * 100ULL > active_cnt * 3840ULL; zero uint32 overflow up to 16.7M blocks). */
#define SCAR_SCI2D_BLKMEAN_Q8_SCALE           256u
#define SCAR_SCI2D_BLKMEAN_Q8_THR_NUM         3840u
#define SCAR_SCI2D_BLKMEAN_Q8_THR_DEN         100u
#endif
/* Single-source Gosset E8-MultiShell 0-ULP dyadic radial multipliers (Paper 0 Theorem 2:
 * {1/2, 13/16, 9/8, 13/8} + 0x00 vacuum = 5 concentric shells covering 240/240 E8 root cones;
 * bit-exact in binary16 & binary32; 2 bits/octad = 16 bits/Block-64 = +0.25 bpp). */
#ifndef SCAR_E8_MS_NUM_SHELLS
#define SCAR_CS_PRESCALE_AMAX_F32             1.0e6f
#define SCAR_E8_MS_NUM_SHELLS                 4u
#define SCAR_E8_MS_SHELL0_F32                 0.50f
#define SCAR_E8_MS_SHELL1_F32                 0.8125f
#define SCAR_E8_MS_SHELL2_F32                 1.125f
#define SCAR_E8_MS_SHELL3_F32                 1.625f
#endif
/* Single-source SCARNDv1 & SZR6 v2 constants shared by C11, C++20, CUDA & Metal MSL */
#ifndef SCAR_ND_MAX_DIMS
#define SCAR_ND_MAX_DIMS                      32u
#define SCAR_ND_MAX_D0                        2048u
#define SCAR_ND_FLAG_ZERO_FIBER               0x01u
#define SCAR_ND_FLAG_NAN_FIBER                0x02u
#define SCAR_ND_FLAG_HAS_SPIKES3D             0x04u
#define SCAR_ND_FLAG_RAW_BYPASS               0x08u
#define SCAR_ND_FLAG_POPCNT_NANMASK           0x10u
#define SCAR_ND_FLAG_KNOWN_MASK               0x1Fu
#endif
#ifndef SCAR_ZARR_DT_BOOL
#define SCAR_ZARR_DT_BOOL                     0u
#define SCAR_ZARR_DT_I8                       1u
#define SCAR_ZARR_DT_I16                      2u
#define SCAR_ZARR_DT_I32                      3u
#define SCAR_ZARR_DT_I64                      4u
#define SCAR_ZARR_DT_U8                       5u
#define SCAR_ZARR_DT_U16                      6u
#define SCAR_ZARR_DT_U32                      7u
#define SCAR_ZARR_DT_U64                      8u
#define SCAR_ZARR_DT_F16                      9u
#define SCAR_ZARR_DT_F32                      10u
#define SCAR_ZARR_DT_F64                      11u
#define SCAR_ZARR_DT_C64                      12u
#define SCAR_ZARR_DT_C128                     13u
#endif
#ifndef SCAR_ZND_FLAG_RAW_CHUNK
#define SCAR_ZND_FLAG_RAW_CHUNK               0x0001u
#define SCAR_ZND_FLAG_AUTH_V64                0x0002u
#define SCAR_ZND_FLAG_BIG_ENDIAN              0x0004u
#define SCAR_ZND_FLAG_ND_TUCKER               0x0008u
#define SCAR_ZND_FLAG_F64_EXP2E               0x0010u
#define SCAR_ZND_FLAG_F64_PATCH               0x0020u
#define SCAR_ZND_FLAG_EXACT_ELEM_U64          0x0040u
#define SCAR_ZND_FLAG_KNOWN_MASK              0x007Fu
#endif
/* Single-source GPU tile/block geometry constants for SCARNDv1 & SZR6 v2 (CUDA & Metal MSL) */
#ifndef SCAR_ND_TILE_M
#define SCAR_ND_TILE_M                        128u
#define SCAR_ND_TILE_M_SHIFT                  7u
#define SCAR_ND_TILE_T                        8u
#define SCAR_ND_TILE_T_SHIFT                  3u
#define SCAR_ND_K_TILE                        32u
#define SCAR_GPU_1D_BLOCK_256                 256u
#define SCAR_GPU_1D_BLOCK_256_SHIFT           8u
#define SCAR_METAL_GEMM_O_TILE_ROWS           256u
#endif
#ifndef SCAR_BSCALE_SPLIT_THRESH_F32
#define SCAR_BSCALE_SPLIT_THRESH_F32          1.0e35f
#define SCAR_BSCALE_SPLIT_FACTOR_F32          1024.0f
#endif
/* Block-64 quantization 2^E pre-scale window & candidate tournament factors (C99, CUDA & Metal MSL) */
#ifndef SCAR_QUANT_PRESCALE_LO_F32
#define SCAR_QUANT_PRESCALE_LO_F32            1e-28f
#define SCAR_QUANT_PRESCALE_HI_F32            1e28f
#define SCAR_QUANT_SCALE_MIN_F32              1e-35f
#define SCAR_QUANT_E8_PEAK_DIV_F32            2.25f
#define SCAR_QUANT_E8_RMS_GAIN_F32            1.15f
#define SCAR_QUANT_E8_RMS_LO_F32              0.75f
#define SCAR_QUANT_D4_PEAK_DIV_F32            2.15f
#define SCAR_QUANT_D4_RMS_GAIN_F32            1.10f
#define SCAR_QUANT_D4_MAXZ_DIV_F32            3.67695526f
#define SCAR_QUANT_D4_AMAX_F64_THRESH_F32     256.0f
#define SCAR_QUANT_D4_AMIN_F64_THRESH_F32     1e-12f
#endif
#ifndef SCAR_OBLIQUE_PROJ_MAX_RANK
#define SCAR_OBLIQUE_PROJ_MAX_RANK            256u
#endif

#ifndef SCAR_UNIT_NORM_EPS_F32
#define SCAR_UNIT_NORM_EPS_F32                1e-12f
#endif
#ifndef SCAR_TRICOMPASS_SINGULAR_NORM_MIN_F32
#define SCAR_TRICOMPASS_SINGULAR_NORM_MIN_F32 1e-4f
#endif
#ifndef SCAR_TRICOMPASS_SINGULAR_NORM_SQ_F32
#define SCAR_TRICOMPASS_SINGULAR_NORM_SQ_F32  1e-8f
#endif
#ifndef SCAR_F2_CTRL_BYTE_MAX_U8
#define SCAR_F2_CTRL_BYTE_MAX_U8              4u
#endif
#ifndef SCAR_F2_CTRL_SURPRISE_FLOOR_F32
#define SCAR_F2_CTRL_SURPRISE_FLOOR_F32       0.82f
#endif
#ifndef SCAR_F2_FIR_DECAY_F32
#define SCAR_F2_FIR_DECAY_F32                 0.80f
#endif
#ifndef SCAR_F2_POOL_DECAY_F32
#define SCAR_F2_POOL_DECAY_F32                0.85f
#endif

/* ByteShockFrontEnd wave superposition, repetition harmonics, morpheme span & HEAD_SCALARS[0..15] */
#define SCAR_WAVE_NUM_TAPS                    7u
#define SCAR_WAVE_ROLL_STRIDE                 7u
#define SCAR_WAVE_LAGS_INIT                   { 0, 1, 2, 3, 5, 8, 13 }
#define SCAR_WAVE_REP1_SHIFT                  5u
#define SCAR_WAVE_REP2_SHIFT                  13u
#define SCAR_WAVE_REP3_SHIFT                  21u
#define SCAR_WAVE_REP1_W_F32                  0.42f
#define SCAR_WAVE_REP2_W_F32                  0.38f
#define SCAR_WAVE_REP3_W_F32                  0.34f
#define SCAR_MORPHEME_MAX_SPAN                12u
#define SCAR_MORPHEME_ROLL_STRIDE             3u
#define SCAR_MORPHEME_DECAY_F32               0.88f
#define SCAR_MORPHEME_MIX_W_F32               0.28f
#define SCAR_RECENT_BYTES_CAP                 64u

#define SCAR_HS_MIX_FORM                      0u
#define SCAR_HS_MIX_WORLD                     1u
#define SCAR_HS_MIX_BUS                       2u
#define SCAR_HS_HEAD_TEMP                     3u
#define SCAR_HS_CAP_GAIN                      4u
#define SCAR_HS_REFLEX_TEMP                   5u
#define SCAR_HS_NGRAM_BASE                    6u
#define SCAR_HS_TIER_WY                       13u
#define SCAR_HS_TIER_RING                     14u
#define SCAR_HS_TIER_BIORTH                   15u
#define SCAR_HS_COUNT                         16u

/* Tsallis-1.5, Vacuum 0x00, Cap-Gain & Readout constants */
#define SCAR_TSALLIS15_BISECT_ITERS_F32       28
#define SCAR_TSALLIS15_BISECT_ITERS_F64       36
#define SCAR_TSALLIS15_BISECT_ITERS_EVAL      52
#define SCAR_TSALLIS15_LO_F32                 (-2.0f)
#define SCAR_TSALLIS15_SHIFT_MIN_F32          (-16.0f)
#define SCAR_TSALLIS15_PSUM_EPS_F32           1e-20f
#define SCAR_VAC_WORLD_W_F32                  0.70f
#define SCAR_VAC_BUS_W_F32                    0.30f
#define SCAR_CAP_MARGIN_TOP_K                 8u
#define SCAR_CAP_GAIN_MAX_F32                 4.0f
#define SCAR_CAP_MARGIN_SLOPE_F32             6.0f
#define SCAR_HEAD_HF_RAW_SKIP_W_F32           0.25f
#define SCAR_REFLEX_LOSS_WEIGHT_F32           0.15f
#define SCAR_REFLEX_TEMP_DEFAULT_F32          8.0f

/* SCache Chunkwise WY, 1-Hop Key, SlidingRing, BiorthogonalDualWheel, Projectors, ProperTime & Ghost-Jump */
#define SCAR_SCACHE_COS_INIT_F32              (-2.0f) /* Strictly below cosine [-1, 1] for deterministic max-cos init */
#define SCAR_FLT_MAX_F32                      3.402823466e+38f
#define SCAR_WY_DECAY_SLOPE_F32               0.02f
#define SCAR_WY_GAMMA_MIN_F32                 0.5f
#define SCAR_WY_GAMMA_MAX_F32                 1.0f
#define SCAR_WY_BETA_BASE_F32                 0.15f
#define SCAR_WY_BETA_SPAN_F32                 0.85f
#define SCAR_KEY_1HOP_CUR_W_F32               0.72f
#define SCAR_KEY_1HOP_PREV_W_F32              0.28f
#define SCAR_KEY_1HOP_ROLL_SHIFT              7u
#define SCAR_RING_KAPPA_F32                   0.035f
#define SCAR_RING_WSUM_EPS_F32                1e-6f
#define SCAR_BIORTH_KAPPA_F32                 0.025f
#define SCAR_BIORTH_HGATE_GAIN_F32            2.0f
#define SCAR_BIORTH_DUAL_CLAMP_MAX_F32        1.5f
#define SCAR_BIORTH_HASH_BITS                 8u
#define SCAR_BIORTH_HASH_STRIDE               8u
#define SCAR_BIORTH_LAMBDA_DEFAULT_F32        1e-3f
#define SCAR_BIORTH_LAMBDA_MIN_F32            1e-6f
#define SCAR_BIORTH_CHOL_DIAG_SQ_MIN_F32      1e-12f
#define SCAR_BIORTH_CHOL_DIAG_MIN_F32         1e-6f
#define SCAR_BIORTH_SELF_GAIN_MIN_F32         1e-6f
#define SCAR_BIORTH_INACTIVE_EXP              (-1000000000)
#define SCAR_BIORTH_ACTIVE_EXP_FLOOR          (-100000000)
#define SCAR_BIORTH_UNIT_EXP_BAND             2
#define SCAR_BIORTH_EXP_CLAMP                 150
#define SCAR_GOLDEN_SLICE_ROWS                8u
#define SCAR_GOLDEN_GRAD_CLAMP_F32            10.0f
#define SCAR_BEHRENS_RANK                     8u
#define SCAR_BEHRENS_TOTAL_ROWS               16u
#define SCAR_BEHRENS_INIT_DAMP_F32            0.15f
#define SCAR_BEHRENS_GRAD_CLAMP_F32           10.0f
#define SCAR_TRICOMPASS_BUS_MIX_F32           0.20f
#define SCAR_CTRL_PROMPT_START_U8             0x02u
#define SCAR_CTRL_PROMPT_END_U8               0x03u
#define SCAR_STATE_UNIT_N2_MIN_F32            0.25f
#define SCAR_STATE_UNIT_N2_MAX_F32            4.0f
#define SCAR_STATE_UNIT_AMAX_LO_F32           1e-4f
#define SCAR_STATE_UNIT_AMAX_HI_F32           2.0f
#define SCAR_STATE_UNIT_N2_FALLBACK_EPS_F32   1e-24f
#define SCAR_SAT_FP32_AMAX_FALLBACK_F32       1.0e15f
#define SCAR_PROPER_TIME_CLAMP_F32            1.0e6f
#define SCAR_PROPER_TIME_BASE_F32             1000.0f
#define SCAR_PROPER_TIME_BLOCK_DIM            64u
#define SCAR_USCAR_TOP_M_MAX                  2u
#define SCAR_USCAR_DEFAULT_KAPPA_F32          0.15f

#define SCAR_GHOST_MAX_BRANCHES               64u
#define SCAR_GHOST_MAX_HORIZON                32u
#define SCAR_GHOST_MAX_VIRT_DELTAS            34u
#define SCAR_GHOST_PREFIX_HIST_MAX            16u
#define SCAR_GHOST_VIRT_SURPRISE_F32          0.50f
#define SCAR_GHOST_FLOW_RANK_CAP              8u
#define SCAR_GHOST_PENALTY_MAX_F32            1.0e6f
#define SCAR_GHOST_LOOP_KAPPA_F32             0.78f
#define SCAR_GHOST_NGRAM_LONG_LEN             6u
#define SCAR_GHOST_NGRAM_SHORT_LEN            4u
#define SCAR_GHOST_NGRAM_SHORT_WIN            16u
#define SCAR_GHOST_TRANS_LOGIT_W_F32          0.05f
#define SCAR_GHOST_VAL_POLE_W_F32             0.25f
#define SCAR_GHOST_HPREV_N2_MIN_F32           1e-8f
#define SCAR_SCOUTS_VALUE_SHOCK_W_F32         0.35f
#define SCAR_SCOUTS_WSAL_MAX_F32              2.0f
#define SCAR_SCOUTS_SAL_GAIN_SLOPE_F32        0.5f

/* FWHT-64, Cayley-Woodbury Schur+Strang, BlockCayley Mixer, MoS & PointScarFlow 3D */
#define SCAR_FWHT64_NORM_SCALE                0.125f
#define SCAR_FWHT64_PRESCALE_DOWN             0.015625f
#define SCAR_FWHT64_PRESCALE_UP               8.0f
#define SCAR_FWHT64_PRESCALE_THRESH_F32       5.31691198e36f
#define SCAR_FWHT64_CLAMP_PRE8_F32            4.25352958651173079329e37f
#define SCAR_CAYLEY_R_TILE_MAX                16
#define SCAR_CAYLEY_FLOW_DT                   0.35f
#define SCAR_CAYLEY_CYCLE_TAU_STRIDE          0.25f
#define SCAR_CAYLEY_SCHUR_PIV_F32             1e-7f
#define SCAR_CAYLEY_SCHUR_MAX_SCALE_F32       1.0e2f
#define SCAR_CAYLEY_GJ_PIV_F32                1e-12f
#define SCAR_CAYLEY_UV_CLAMP_ABS              1.0e8f
#define SCAR_BLOCK_CAYLEY_DT_MIX              0.20f
#define SCAR_BLOCK_CAYLEY_DET_EPS_F32         1e-12f
#define SCAR_MOS_MAX_TOPK                     4u
#define SCAR_MOS_GAMMA_READ_MAX               64.0f
#define SCAR_MOS_KAPPA_CLAMP_LO               (-1.0f)
#define SCAR_MOS_KAPPA_DORMANT_CEIL           1.05f

#define SCAR_P3D_NUM_ANCHORS                  16u
#define SCAR_P3D_HARMONIC_BANDS               15u
#define SCAR_CAP_RES_DENOM_MIN_F32            1e-6f
#define SCAR_P3D_CAP_TEMP                     6.0f
#define SCAR_P3D_GOLDEN_RATIO_INV             0.61803398875f
#define SCAR_P3D_TWO_PI_F32                   6.283185307179586f
#define SCAR_P3D_HALF_PI_F32                  1.57079632679f
#define SCAR_P3D_FREQ_PHI                     1.61803398875f
#define SCAR_P3D_FREQ_SILVER                  2.41421356f
#define SCAR_P3D_FREQ_PI                      3.14159265359f
#define SCAR_P3D_PT_TRIG_CLAMP                1.0e6f
#define SCAR_P3D_ANCHOR_CAP_W                 0.5f
#define SCAR_P3D_OT_ANCHOR_W                  0.65f
#define SCAR_P3D_OT_CENTROID_W                0.35f
#define SCAR_P3D_VEL_OT_W                     0.75f
#define SCAR_P3D_VEL_E8_W                     0.25f
#define SCAR_P3D_E8_OUT_CHUNKS                21u

SCAR_M2E_FN int scar_core_isfinite_f32(float x) {
    return (SCAR_M2E_F32_BITS(x) & (SCAR_M2E_U32)0x7F800000u) != (SCAR_M2E_U32)0x7F800000u;
}

SCAR_M2E_FN int scar_core_isnan_f32(float x) {
    SCAR_M2E_U32 b = SCAR_M2E_F32_BITS(x) & (SCAR_M2E_U32)0x7FFFFFFFu;
    return b > (SCAR_M2E_U32)0x7F800000u;
}

SCAR_M2E_FN float scar_core_abs_f32(float x) {
    return SCAR_M2E_BITS_F32(SCAR_M2E_F32_BITS(x) & (SCAR_M2E_U32)0x7FFFFFFFu);
}

SCAR_M2E_FN float scar_core_sanitize_f32(float x) {
    SCAR_M2E_U32 b = SCAR_M2E_F32_BITS(x);
    SCAR_M2E_U32 mag = b & (SCAR_M2E_U32)0x7FFFFFFFu;
    if (mag > (SCAR_M2E_U32)0x7F800000u) return 0.0f; /* NaN -> +0.0f */
    if (mag == (SCAR_M2E_U32)0x7F800000u) {
        return (b & (SCAR_M2E_U32)0x80000000u) ? -SCAR_M2E_FLT_MAX : SCAR_M2E_FLT_MAX;
    }
    return x;
}

SCAR_M2E_FN float scar_core_pow2_exact_f32(int e) {
    if (e < -126) e = -126;
    if (e > 127)  e = 127;
    SCAR_M2E_U32 bits = ((SCAR_M2E_U32)(e + 127)) << 23;
    return SCAR_M2E_BITS_F32(bits);
}

SCAR_M2E_FN SCAR_M2E_U32 scar_core_clz32(SCAR_M2E_U32 x) {
    if (x == (SCAR_M2E_U32)0u) return (SCAR_M2E_U32)32u;
    SCAR_M2E_U32 n = (SCAR_M2E_U32)0u;
    if ((x & (SCAR_M2E_U32)0xFFFF0000u) == (SCAR_M2E_U32)0u) { n += (SCAR_M2E_U32)16u; x <<= 16; }
    if ((x & (SCAR_M2E_U32)0xFF000000u) == (SCAR_M2E_U32)0u) { n += (SCAR_M2E_U32)8u;  x <<= 8;  }
    if ((x & (SCAR_M2E_U32)0xF0000000u) == (SCAR_M2E_U32)0u) { n += (SCAR_M2E_U32)4u;  x <<= 4;  }
    if ((x & (SCAR_M2E_U32)0xC0000000u) == (SCAR_M2E_U32)0u) { n += (SCAR_M2E_U32)2u;  x <<= 2;  }
    if ((x & (SCAR_M2E_U32)0x80000000u) == (SCAR_M2E_U32)0u) { n += (SCAR_M2E_U32)1u; }
    return n;
}

SCAR_M2E_FN void scar_core_pow2_scales_from_amax_2e(
    float amax,
    SCAR_M2E_THR_PTR(float) out_s1,
    SCAR_M2E_THR_PTR(float) out_s2,
    SCAR_M2E_THR_PTR(float) out_inv_s1,
    SCAR_M2E_THR_PTR(float) out_inv_s2,
    SCAR_M2E_THR_PTR(int) out_exp,
    SCAR_M2E_THR_PTR(int) out_is_zero
) {
    SCAR_M2E_U32 bits = SCAR_M2E_F32_BITS(amax) & (SCAR_M2E_U32)0x7FFFFFFFu;
    if (bits == (SCAR_M2E_U32)0u || bits > (SCAR_M2E_U32)0x7F800000u) {
        *out_s1 = 1.0f;
        *out_s2 = 1.0f;
        *out_inv_s1 = 1.0f;
        *out_inv_s2 = 1.0f;
        *out_exp = 0;
        *out_is_zero = 1;
        return;
    }
    if (bits == (SCAR_M2E_U32)0x7F800000u) {
        bits = (SCAR_M2E_U32)0x7F7FFFFFu; /* Clamp +Inf to FLT_MAX */
    }
    int raw_exp = (int)((bits >> 23) & (SCAR_M2E_U32)0xFFu);
    int e_unbiased;
    if (raw_exp == 0) {
        /* Pure integer CLZ extraction: 100% immune to GPU DAZ/FTZ on FP32 subnormals [2^-149 .. 2^-127] */
        e_unbiased = -118 - (int)scar_core_clz32(bits);
    } else {
        e_unbiased = raw_exp - 127;
    }
    int neg_e = -e_unbiased;
    int e1 = neg_e / 2;
    int e2 = neg_e - e1;
    *out_s1 = scar_core_pow2_exact_f32(e1);
    *out_s2 = scar_core_pow2_exact_f32(e2);
    *out_inv_s1 = scar_core_pow2_exact_f32(-e1);
    *out_inv_s2 = scar_core_pow2_exact_f32(-e2);
    *out_exp = e_unbiased;
    *out_is_zero = 0;
}

SCAR_M2E_FN float scar_core_c1_cap_resonance(float cos_sim, float kappa) {
    if (!scar_core_isfinite_f32(cos_sim) || !scar_core_isfinite_f32(kappa) || kappa >= 1.0f) return 0.0f;
    if (kappa < -2.0f) kappa = -2.0f;
    if (cos_sim <= kappa) return 0.0f;
    if (cos_sim >= 1.0f) return 1.0f;
    float denom = 1.0f - kappa;
    if (denom < SCAR_CAP_RES_DENOM_MIN_F32) denom = SCAR_CAP_RES_DENOM_MIN_F32;
    float u = (cos_sim - kappa) / denom;
    if (!(u > 0.0f)) return 0.0f;
    if (u >= 1.0f) return 1.0f;
    return u * u * (3.0f - 2.0f * u);
}

SCAR_M2E_FN float scar_core_c1_cap_resonance_deriv(float cos_sim, float kappa) {
    if (!scar_core_isfinite_f32(cos_sim) || !scar_core_isfinite_f32(kappa) || kappa >= 1.0f) return 0.0f;
    if (kappa < -2.0f) kappa = -2.0f;
    if (cos_sim <= kappa || cos_sim >= 1.0f) return 0.0f;
    float denom = 1.0f - kappa;
    if (denom < SCAR_CAP_RES_DENOM_MIN_F32) denom = SCAR_CAP_RES_DENOM_MIN_F32;
    float u = (cos_sim - kappa) / denom;
    if (!(u > 0.0f) || u >= 1.0f) return 0.0f;
    return (6.0f * u * (1.0f - u)) / denom;
}

SCAR_M2E_FN SCAR_M2E_U8 scar_core_vocab_token_to_nonvac_byte(SCAR_M2E_U32 v) {
    if (v == (SCAR_M2E_U32)0u) return (SCAR_M2E_U8)0u;
    return (v <= (SCAR_M2E_U32)255u)
        ? (SCAR_M2E_U8)v
        : (SCAR_M2E_U8)((SCAR_M2E_U32)1u + ((v - (SCAR_M2E_U32)1u) % (SCAR_M2E_U32)255u));
}

/* Single-source active-gate for unified E8 + 2-bit ternary scar operators */
SCAR_M2E_FN int scar_core_op_is_active(float tau_base, SCAR_M2E_U32 rank_scar, float gamma_scar) {
    float t = scar_core_sanitize_f32(tau_base);
    float g = scar_core_sanitize_f32(gamma_scar);
    return (t != 0.0f) || (rank_scar > (SCAR_M2E_U32)0u && g != 0.0f);
}

/* Overflow-safe packed 2-bit ternary row byte width: ceil(logical_cols / 4) */
SCAR_M2E_FN SCAR_M2E_U32 scar_core_ternary_row_bytes(SCAR_M2E_U32 logical_cols) {
    return (logical_cols >> (SCAR_M2E_U32)2u) + (((logical_cols & (SCAR_M2E_U32)3u) != (SCAR_M2E_U32)0u) ? (SCAR_M2E_U32)1u : (SCAR_M2E_U32)0u);
}

/* Exact mask of active low 2-bit slots in the final packed byte of a ternary row */
SCAR_M2E_FN SCAR_M2E_U8 scar_core_ternary_tail_mask(SCAR_M2E_U32 logical_cols) {
    SCAR_M2E_U32 rem = logical_cols & (SCAR_M2E_U32)3u;
    return (rem == (SCAR_M2E_U32)0u)
        ? (SCAR_M2E_U8)0xFFu
        : (SCAR_M2E_U8)(((SCAR_M2E_U32)1u << ((SCAR_M2E_U32)2u * rem)) - (SCAR_M2E_U32)1u);
}

/* Branchless SWAR detector: returns 1 iff any of the 4 2-bit slots in byte b equals invalid 0b11 */
SCAR_M2E_FN int scar_core_ternary_byte_has_invalid_11(SCAR_M2E_U8 b) {
    SCAR_M2E_U32 u = (SCAR_M2E_U32)b;
    return (((u & (SCAR_M2E_U32)0x55u) & ((u >> (SCAR_M2E_U32)1u) & (SCAR_M2E_U32)0x55u)) != (SCAR_M2E_U32)0u) ? 1 : 0;
}

/* Single-source ASCII/control delimiter byte classifier for ByteShockFrontEnd */
SCAR_M2E_FN int scar_core_is_delimiter_byte(SCAR_M2E_U8 b) {
    SCAR_M2E_U32 u = (SCAR_M2E_U32)b;
    if (u <= (SCAR_M2E_U32)0x2Fu) return 1;
    if ((u >= (SCAR_M2E_U32)0x3Au && u <= (SCAR_M2E_U32)0x40u) ||
        (u >= (SCAR_M2E_U32)0x5Bu && u <= (SCAR_M2E_U32)0x60u) ||
        (u >= (SCAR_M2E_U32)0x7Bu && u <= (SCAR_M2E_U32)0x7Eu)) {
        return 1;
    }
    return 0;
}

/* Overflow-free algebraic sigmoid 0.5 * (1 + x / sqrt(1 + x^2)) in [0, 1] across +-FLT_MAX */
SCAR_M2E_FN float scar_core_algebraic_sigmoid_f32(float x) {
    float sx = scar_core_sanitize_f32(x);
    if (scar_core_abs_f32(sx) > 1.0e6f) {
        return (sx >= 0.0f) ? 1.0f : 0.0f;
    }
    return 0.5f * (1.0f + sx / SCAR_M2E_SQRTF(1.0f + sx * sx));
}

/* Single-source 2-bit packed ternary element decoder: 0b01 -> +1.0f, 0b10 -> -1.0f, else 0.0f */
SCAR_M2E_FN float scar_core_unpack_ternary_elem(SCAR_M2E_U8 byte_val, SCAR_M2E_U32 sub_idx) {
    SCAR_M2E_U32 code = ((SCAR_M2E_U32)byte_val >> ((sub_idx & (SCAR_M2E_U32)3u) << (SCAR_M2E_U32)1u)) & (SCAR_M2E_U32)3u;
    if (code == (SCAR_M2E_U32)1u) return 1.0f;
    if (code == (SCAR_M2E_U32)2u) return -1.0f;
    return 0.0f;
}

/* Sanitizing clamp into [0.0f, 1.0f] (NaN -> +0.0f, -0.0f -> +0.0f, +Inf -> 1.0f) */
SCAR_M2E_FN float scar_core_clamp_unit_f32(float x) {
    float s = scar_core_sanitize_f32(x);
    if (s <= 0.0f) return 0.0f;
    if (s >= 1.0f) return 1.0f;
    return s;
}

/* Singular cancellation guard for Tri-Compass Delta-Origin & Causal-Velocity unit vectors:
 * returns 1 iff nrm is non-finite or strictly below 1e-4f (i.e. ||delta||_2^2 < 1e-8). */
SCAR_M2E_FN int scar_core_tricompass_is_singular_norm_f32(float nrm) {
    if (!scar_core_isfinite_f32(nrm)) return 1;
    return (nrm < SCAR_TRICOMPASS_SINGULAR_NORM_MIN_F32) ? 1 : 0;
}

/* Single-source F2 causal 0.80 FIR closure + pulse boundary step shared across C99, Metal MSL, and CUDA.
 * Preserves exact cross-window semantics:
 *   - At t == 0: FIR carry is gated strictly on (prev_plen > 0u) and a window-start pulse break
 *     unconditionally resets *patch_len_io = 1u across all 3 backends.
 *   - Control bytes (byte_id <= 4u) enforce surprise floor 0.82f and always trigger a pulse break.
 *   - Returns 1 if byte t starts a new pulse, 0 otherwise. */
SCAR_M2E_FN int scar_core_f2_boundary_step_f32(
    SCAR_M2E_U8 byte_id,
    float s_raw_in,
    SCAR_M2E_U32 t,
    SCAR_M2E_U32 prev_plen,
    float coalesce_theta,
    SCAR_M2E_U32 max_patch_bytes,
    SCAR_M2E_THR_PTR(float) prev_s_raw_io,
    SCAR_M2E_THR_PTR(SCAR_M2E_U32) patch_len_io,
    SCAR_M2E_THR_PTR(float) out_s_fin
) {
    SCAR_M2E_U32 max_p = (max_patch_bytes < (SCAR_M2E_U32)1u) ? (SCAR_M2E_U32)1u : max_patch_bytes;
    float s_raw = scar_core_clamp_unit_f32(s_raw_in);
    float s_base = ((SCAR_M2E_U32)byte_id <= (SCAR_M2E_U32)SCAR_F2_CTRL_BYTE_MAX_U8 &&
                    s_raw < SCAR_F2_CTRL_SURPRISE_FLOOR_F32)
        ? SCAR_F2_CTRL_SURPRISE_FLOOR_F32
        : s_raw;
    float fir = SCAR_F2_FIR_DECAY_F32 * scar_core_clamp_unit_f32(*prev_s_raw_io);
    float s_fin = ((t > (SCAR_M2E_U32)0u || prev_plen > (SCAR_M2E_U32)0u) && fir > s_base)
        ? fir
        : s_base;
    *prev_s_raw_io = s_raw;
    *out_s_fin = s_fin;

    float theta = scar_core_sanitize_f32(coalesce_theta);
    int is_brk = (t == (SCAR_M2E_U32)0u) ||
                 (s_fin >= theta) ||
                 ((SCAR_M2E_U32)byte_id <= (SCAR_M2E_U32)SCAR_F2_CTRL_BYTE_MAX_U8) ||
                 (*patch_len_io >= max_p);
    if (is_brk) {
        *patch_len_io = (SCAR_M2E_U32)1u;
        return 1;
    }
    *patch_len_io = *patch_len_io + (SCAR_M2E_U32)1u;
    return 0;
}

/* Single-source Block-64 cyclic roll & default HEAD_SCALARS[0..15] */
SCAR_M2E_FN SCAR_M2E_U32 scar_core_rolled64_src_col(SCAR_M2E_U32 col, SCAR_M2E_U32 shift) {
    return (col & ~(SCAR_M2E_U32)63u) + ((col - shift) & (SCAR_M2E_U32)63u);
}

SCAR_M2E_FN SCAR_M2E_U32 scar_core_rolled64_dst_col(SCAR_M2E_U32 col, SCAR_M2E_U32 shift) {
    return (col & ~(SCAR_M2E_U32)63u) + ((col + shift) & (SCAR_M2E_U32)63u);
}

SCAR_M2E_FN float scar_core_default_head_scalar_f32(SCAR_M2E_U32 idx, int is_lean) {
    switch (idx) {
        case 0u:  return 0.22f;
        case 1u:  return 0.22f;
        case 2u:  return 0.56f;
        case 3u:  return 10.0f;
        case 4u:  return 0.35f;
        case 5u:  return SCAR_REFLEX_TEMP_DEFAULT_F32;
        case 6u:  return 0.40f;
        case 7u:  return 0.20f;
        case 8u:  return 0.13f;
        case 9u:  return 0.10f;
        case 10u: return 0.07f;
        case 11u: return 0.06f;
        case 12u: return 0.04f;
        case 13u: return is_lean ? 1.00f : 0.50f;
        case 14u: return is_lean ? 0.00f : 0.25f;
        case 15u: return is_lean ? 0.00f : 0.25f;
        default:  return 0.0f;
    }
}

/* Single-source Tsallis-1.5 bracket, world-support & adaptive cap temperature */
SCAR_M2E_FN float scar_core_tsallis15_hi_f32(SCAR_M2E_U32 V) {
    SCAR_M2E_U32 v_eff = (V > (SCAR_M2E_U32)1u) ? V : (SCAR_M2E_U32)1u;
    return -2.0f / SCAR_M2E_SQRTF((float)v_eff);
}

SCAR_M2E_FN float scar_core_world_support_f32(float cw, float cb) {
    return SCAR_VAC_WORLD_W_F32 * scar_core_sanitize_f32(cw) + SCAR_VAC_BUS_W_F32 * scar_core_sanitize_f32(cb);
}

SCAR_M2E_FN int scar_core_vacuum_should_abstain_f32(float max_world_support, float vacuum_kappa) {
    return (scar_core_sanitize_f32(max_world_support) < scar_core_sanitize_f32(vacuum_kappa)) ? 1 : 0;
}

SCAR_M2E_FN float scar_core_adaptive_cap_temp_f32(float head_temp, float cap_gain_raw, float m8) {
    float ht = scar_core_sanitize_f32(head_temp);
    float cg = scar_core_sanitize_f32(cap_gain_raw);
    if (cg < 0.0f) cg = 0.0f;
    else if (cg > SCAR_CAP_GAIN_MAX_F32) cg = SCAR_CAP_GAIN_MAX_F32;
    float mm = scar_core_sanitize_f32(m8);
    if (mm < 0.0f) mm = 0.0f;
    return scar_core_sanitize_f32(ht / (1.0f + cg / (1.0f + SCAR_CAP_MARGIN_SLOPE_F32 * mm)));
}

/* Single-source SCache Chunkwise WY multi-timescale gamma_i(g) [0.5, 2.0], write beta, bus channel,
 * dimension-scaled Ring/Biorth cones, dimension-invariant RRR energy denominator & ProperTime */
SCAR_M2E_FN float scar_core_wy_decay_slope_g_f32(SCAR_M2E_U32 g, SCAR_M2E_U32 G) {
    if (G <= (SCAR_M2E_U32)1u || g == (SCAR_M2E_U32)0u) return SCAR_WY_DECAY_SLOPE_F32;
    SCAR_M2E_U32 sh = (g < (SCAR_M2E_U32)4u) ? g : (SCAR_M2E_U32)4u;
    float scale = 1.0f / (float)((SCAR_M2E_U32)1u << (sh * (SCAR_M2E_U32)2u));
    return SCAR_WY_DECAY_SLOPE_F32 * scale;
}

SCAR_M2E_FN float scar_core_wy_gamma_g_f32(float beta, SCAR_M2E_U32 g, SCAR_M2E_U32 G) {
    float slope = scar_core_wy_decay_slope_g_f32(g, G);
    float gm = 1.0f - slope * scar_core_sanitize_f32(beta);
    if (gm < SCAR_WY_GAMMA_MIN_F32) return SCAR_WY_GAMMA_MIN_F32;
    if (gm > SCAR_WY_GAMMA_MAX_F32) return SCAR_WY_GAMMA_MAX_F32;
    return gm;
}

SCAR_M2E_FN float scar_core_wy_gamma_f32(float beta) {
    return scar_core_wy_gamma_g_f32(beta, (SCAR_M2E_U32)0u, (SCAR_M2E_U32)1u);
}

SCAR_M2E_FN float scar_core_rrr_energy_denom_f32(SCAR_M2E_U32 G, SCAR_M2E_U32 d_sub, SCAR_M2E_U32 dk) {
    SCAR_M2E_U32 min_d = (d_sub < dk) ? d_sub : dk;
    if (min_d == (SCAR_M2E_U32)0u) min_d = (SCAR_M2E_U32)1u;
    if (min_d > (SCAR_M2E_U32)4u) min_d = (SCAR_M2E_U32)4u;
    SCAR_M2E_U32 g_eff = (G > (SCAR_M2E_U32)0u) ? G : (SCAR_M2E_U32)1u;
    return (float)g_eff * (float)min_d;
}

SCAR_M2E_FN float scar_core_wy_beta_f32(float surp, float b_raw) {
    return scar_core_clamp_unit_f32(surp) *
           (SCAR_WY_BETA_BASE_F32 + SCAR_WY_BETA_SPAN_F32 * scar_core_algebraic_sigmoid_f32(b_raw));
}

SCAR_M2E_FN SCAR_M2E_U32 scar_core_wy_bus_channel(
    SCAR_M2E_U32 db,
    SCAR_M2E_U32 G,
    SCAR_M2E_U32 d_sub,
    SCAR_M2E_U32 g,
    SCAR_M2E_U32 s
) {
    return (G > (SCAR_M2E_U32)0u && G <= (db >> (SCAR_M2E_U32)4u) &&
            (db % ((SCAR_M2E_U32)16u * G)) == (SCAR_M2E_U32)0u)
        ? (((s >> (SCAR_M2E_U32)4u) * ((SCAR_M2E_U32)16u * G)) + g * (SCAR_M2E_U32)16u + (s & (SCAR_M2E_U32)15u))
        : (g * d_sub + s);
}

SCAR_M2E_FN float scar_core_biorth_hgate_f32(float max_cos) {
    float g = SCAR_BIORTH_HGATE_GAIN_F32 * scar_core_c1_cap_resonance(max_cos, SCAR_BIORTH_KAPPA_F32);
    return (g > 1.0f) ? 1.0f : g;
}

SCAR_M2E_FN float scar_core_biorth_clamp_dual_f32(float dc) {
    float s = scar_core_sanitize_f32(dc);
    if (s <= 0.0f) return 0.0f;
    return (s >= SCAR_BIORTH_DUAL_CLAMP_MAX_F32) ? SCAR_BIORTH_DUAL_CLAMP_MAX_F32 : s;
}

SCAR_M2E_FN float scar_core_clamp_proper_time_f32(float pt) {
    float s = scar_core_sanitize_f32(pt);
    if (s < -SCAR_PROPER_TIME_CLAMP_F32) return -SCAR_PROPER_TIME_CLAMP_F32;
    if (s >  SCAR_PROPER_TIME_CLAMP_F32) return  SCAR_PROPER_TIME_CLAMP_F32;
    return s;
}

SCAR_M2E_FN float scar_core_proper_time_inv_freq_f32(SCAR_M2E_U32 k, SCAR_M2E_U32 block_dim) {
    float bd = (block_dim >= (SCAR_M2E_U32)2u) ? (float)block_dim : 2.0f;
    return SCAR_M2E_POWF(SCAR_PROPER_TIME_BASE_F32, (-2.0f * (float)k) / bd);
}

/* Single-source Ghost-Jump, Harmonic Tau4, Rademacher0, BlockCayley inv_det & MoS gate */
SCAR_M2E_FN float scar_core_ghost_clamp_penalty_f32(float pen) {
    float s = scar_core_sanitize_f32(pen);
    if (s <= 0.0f) return 0.0f;
    return (s >= SCAR_GHOST_PENALTY_MAX_F32) ? SCAR_GHOST_PENALTY_MAX_F32 : s;
}

SCAR_M2E_FN float scar_core_ghost_temp_denom_f32(float head_temp) {
    float a = scar_core_abs_f32(scar_core_sanitize_f32(head_temp));
    if (a < 1.0f) return 1.0f;
    return (a > SCAR_GHOST_PENALTY_MAX_F32) ? SCAR_GHOST_PENALTY_MAX_F32 : a;
}

SCAR_M2E_FN float scar_core_ghost_trans_conf_f32(float prev_p, float prev_l, float head_temp) {
    float td = scar_core_ghost_temp_denom_f32(head_temp);
    return scar_core_sanitize_f32(scar_core_sanitize_f32(prev_p) +
           SCAR_GHOST_TRANS_LOGIT_W_F32 * (scar_core_sanitize_f32(prev_l) / td));
}

/* Phrase-level & 3-char-run anti-loop score in {0.0f, 0.5f, 1.0f} (single source across C11, Metal MSL & CUDA):
 *   - Allows valid English double letters ("ll", "ee"), spaces, and repeated vowels inside words,
 *   - Strongly penalizes 3+ identical-byte runs ("aaa") and repeated 6-byte phrases in the last 64 bytes
 *     ("the bird and the bird") or 4-byte immediate cycles in the last 16 bytes ("to to "). */
SCAR_M2E_FN float scar_core_ghost_ngram_repeat_score_f32(
#ifdef __METAL_VERSION__
    device const uchar* ctx,
#else
    const SCAR_M2E_U8* ctx,
#endif
    SCAR_M2E_U32 clen,
    SCAR_M2E_U8 cand_b
) {
#ifndef __METAL_VERSION__
    if (!ctx) return 0.0f;
#endif
    if (clen < (SCAR_M2E_U32)2u) return 0.0f;
    SCAR_M2E_U32 len = clen;
    if (len > (SCAR_M2E_U32)SCAR_RECENT_BYTES_CAP) {
        ctx = ctx + (len - (SCAR_M2E_U32)SCAR_RECENT_BYTES_CAP);
        len = (SCAR_M2E_U32)SCAR_RECENT_BYTES_CAP;
    }
    if (ctx[len - (SCAR_M2E_U32)1u] == cand_b && ctx[len - (SCAR_M2E_U32)2u] == cand_b) {
        return 1.0f;
    }
    if (len >= (SCAR_M2E_U32)SCAR_GHOST_NGRAM_LONG_LEN) {
        SCAR_M2E_U32 suf_len = (SCAR_M2E_U32)(SCAR_GHOST_NGRAM_LONG_LEN - 1u);
        for (SCAR_M2E_U32 start = (SCAR_M2E_U32)0u; start + suf_len < len; ++start) {
            if (ctx[start + suf_len] != cand_b) continue;
            int match = 1;
            for (SCAR_M2E_U32 k = (SCAR_M2E_U32)0u; k < suf_len; ++k) {
                if (ctx[start + k] != ctx[len - suf_len + k]) {
                    match = 0;
                    break;
                }
            }
            if (match) return 1.0f;
        }
    }
    if (len >= (SCAR_M2E_U32)SCAR_GHOST_NGRAM_SHORT_LEN) {
        SCAR_M2E_U32 suf4 = (SCAR_M2E_U32)(SCAR_GHOST_NGRAM_SHORT_LEN - 1u);
        SCAR_M2E_U32 lo = (len > (SCAR_M2E_U32)SCAR_GHOST_NGRAM_SHORT_WIN)
            ? (len - (SCAR_M2E_U32)SCAR_GHOST_NGRAM_SHORT_WIN)
            : (SCAR_M2E_U32)0u;
        for (SCAR_M2E_U32 start = lo; start + suf4 < len; ++start) {
            if (ctx[start + suf4] != cand_b) continue;
            if (ctx[start] == ctx[len - (SCAR_M2E_U32)3u] &&
                ctx[start + (SCAR_M2E_U32)1u] == ctx[len - (SCAR_M2E_U32)2u] &&
                ctx[start + (SCAR_M2E_U32)2u] == ctx[len - (SCAR_M2E_U32)1u]) {
                return 0.5f;
            }
        }
    }
    return 0.0f;
}

/* Single-source Ghost-Jump n-gram penalized logit score (C11, CUDA & Metal MSL) with full intermediate sanitization */
SCAR_M2E_FN float scar_core_ghost_penalized_score_f32(
    float raw_logit,
#ifdef __METAL_VERSION__
    device const uchar* ctx,
#else
    const SCAR_M2E_U8* ctx,
#endif
    SCAR_M2E_U32 clen,
    float pen_w,
    float eff_temp_pen,
    SCAR_M2E_U32 v
) {
    float sc_v = scar_core_sanitize_f32(raw_logit);
    if (pen_w > 0.0f && clen >= (SCAR_M2E_U32)2u) {
        SCAR_M2E_U8 cand_b = scar_core_vocab_token_to_nonvac_byte(v);
        float rep_sc = scar_core_ghost_ngram_repeat_score_f32(ctx, clen, cand_b);
        if (rep_sc > 0.0f) {
            sc_v = scar_core_sanitize_f32(
                sc_v - scar_core_sanitize_f32(pen_w * scar_core_sanitize_f32(eff_temp_pen * rep_sc))
            );
        }
    }
    return sc_v;
}

SCAR_M2E_FN void scar_core_encode_tau4(float tau_val, SCAR_M2E_THR_PTR(float) out4) {
    const float pi  = SCAR_P3D_FREQ_PI;
    const float phi = SCAR_P3D_FREQ_PHI;
    float t = scar_core_sanitize_f32(tau_val);
    if (t < -SCAR_P3D_PT_TRIG_CLAMP) t = -SCAR_P3D_PT_TRIG_CLAMP;
    else if (t > SCAR_P3D_PT_TRIG_CLAMP) t = SCAR_P3D_PT_TRIG_CLAMP;
    out4[0] = SCAR_M2E_COSF(pi * t);
    out4[1] = SCAR_M2E_SINF(pi * t);
    out4[2] = SCAR_M2E_COSF(pi * phi * t);
    out4[3] = SCAR_M2E_SINF(pi * phi * t);
}

SCAR_M2E_FN int scar_core_popcnt_dir_slot_u64(
    SCAR_M2E_U64 dir_word,
    SCAR_M2E_U32 prefix_val,
    SCAR_M2E_U32 bit,
    SCAR_M2E_U32 active_cnt,
    SCAR_M2E_THR_PTR(SCAR_M2E_U64) out_slot
) {
    if (bit >= (SCAR_M2E_U32)64u) return 0;
    if (((dir_word >> bit) & (SCAR_M2E_U64)1ULL) == (SCAR_M2E_U64)0ULL) return 0;
    SCAR_M2E_U64 below = (bit == (SCAR_M2E_U32)0u)
        ? (SCAR_M2E_U64)0ULL
        : (((SCAR_M2E_U64)1ULL << bit) - (SCAR_M2E_U64)1ULL);
    SCAR_M2E_U64 slot = (SCAR_M2E_U64)prefix_val + SCAR_M2E_POPCNT64(dir_word & below);
    if (slot >= (SCAR_M2E_U64)active_cnt) return 0;
    *out_slot = slot;
    return 1;
}

SCAR_M2E_FN SCAR_M2E_U32 scar_core_model_qkv_rows(SCAR_M2E_U32 dk, SCAR_M2E_U32 db, SCAR_M2E_U32 ng) {
    return ((SCAR_M2E_U32)2u * dk + db + ng + (SCAR_M2E_U32)63u) & ~(SCAR_M2E_U32)63u;
}

SCAR_M2E_FN SCAR_M2E_U64 scar_core_splitmix64(SCAR_M2E_U64 x) {
    x += (SCAR_M2E_U64)0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * (SCAR_M2E_U64)0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * (SCAR_M2E_U64)0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

SCAR_M2E_FN float scar_core_rademacher_sign(SCAR_M2E_U64 seed, SCAR_M2E_U32 idx) {
    SCAR_M2E_U64 h = scar_core_splitmix64(seed ^ ((SCAR_M2E_U64)idx * (SCAR_M2E_U64)0xD1B54A32D192ED03ULL));
    return ((h & (SCAR_M2E_U64)1ULL) != (SCAR_M2E_U64)0ULL) ? -1.0f : 1.0f;
}

SCAR_M2E_FN float scar_core_rademacher0_sign(SCAR_M2E_U32 col_idx) {
    return scar_core_rademacher_sign((SCAR_M2E_U64)0ULL, col_idx);
}

/* Portable exact upper 64 bits of 64x64 -> 128 unsigned product (zero __uint128_t, C11/C++20/CUDA/MSL) */
SCAR_M2E_FN SCAR_M2E_U64 scar_core_mulhi_u64(SCAR_M2E_U64 a, SCAR_M2E_U64 b) {
    SCAR_M2E_U64 a_lo = (SCAR_M2E_U64)((SCAR_M2E_U32)a);
    SCAR_M2E_U64 a_hi = a >> 32;
    SCAR_M2E_U64 b_lo = (SCAR_M2E_U64)((SCAR_M2E_U32)b);
    SCAR_M2E_U64 b_hi = b >> 32;
    SCAR_M2E_U64 p00  = a_lo * b_lo;
    SCAR_M2E_U64 p01  = a_lo * b_hi;
    SCAR_M2E_U64 p10  = a_hi * b_lo;
    SCAR_M2E_U64 p11  = a_hi * b_hi;
    SCAR_M2E_U64 mid  = (p00 >> 32) + (SCAR_M2E_U64)((SCAR_M2E_U32)p01) + (SCAR_M2E_U64)((SCAR_M2E_U32)p10);
    return p11 + (p01 >> 32) + (p10 >> 32) + (mid >> 32);
}

/* Single-source 128-bit Split-Modular 8D Kronecker QMC fractional 64-bit word (24 distinct prime sqrt irrationals).
 * Shared bit-exact across C11, C++20, NVIDIA CUDA, and Apple Metal MSL (zero FP64 hardware dependency, zero PRNG/Gaussian). */
SCAR_M2E_FN SCAR_M2E_U64 scar_core_noble8_kronecker_frac64(SCAR_M2E_U64 step, int row, int col) {
    const SCAR_M2E_U64 s_hi[8] = {
        (SCAR_M2E_U64)0x6A09E667F3BCC908ULL, (SCAR_M2E_U64)0xBB67AE8584CAA73BULL,
        (SCAR_M2E_U64)0x3C6EF372FE94F82BULL, (SCAR_M2E_U64)0xA54FF53A5F1D36F1ULL,
        (SCAR_M2E_U64)0x510E527FADE682D1ULL, (SCAR_M2E_U64)0x9B05688C2B3E6C1FULL,
        (SCAR_M2E_U64)0x1F83D9ABFB41BD6BULL, (SCAR_M2E_U64)0x5BE0CD19137E2179ULL
    };
    const SCAR_M2E_U64 s_lo[8] = {
        (SCAR_M2E_U64)0xB2FB1366EA957D3FULL, (SCAR_M2E_U64)0x25742D7078B83B89ULL,
        (SCAR_M2E_U64)0xE73980C0B9DB9069ULL, (SCAR_M2E_U64)0xCEA7E61FC37A20D5ULL,
        (SCAR_M2E_U64)0xDE49E330E42B4CBBULL, (SCAR_M2E_U64)0xDBD99E6FF3C90BDDULL,
        (SCAR_M2E_U64)0x23C4654C2A217583ULL, (SCAR_M2E_U64)0x867F5E3B72221265ULL
    };
    const SCAR_M2E_U64 r_hi[8] = {
        (SCAR_M2E_U64)0xCBBB9D5DC1059ED8ULL, (SCAR_M2E_U64)0x629A292A367CD507ULL,
        (SCAR_M2E_U64)0x9159015A3070DD17ULL, (SCAR_M2E_U64)0x152FECD8F70E5939ULL,
        (SCAR_M2E_U64)0x67332667FFC00B31ULL, (SCAR_M2E_U64)0x8EB44A8768581511ULL,
        (SCAR_M2E_U64)0xDB0C2E0D64F98FA7ULL, (SCAR_M2E_U64)0x47B5481DBEFA4FA4ULL
    };
    const SCAR_M2E_U64 r_lo[8] = {
        (SCAR_M2E_U64)0xE7730EAFF25E24A3ULL, (SCAR_M2E_U64)0x98E67012D90CBB6DULL,
        (SCAR_M2E_U64)0x787E4C89702262E9ULL, (SCAR_M2E_U64)0x9FCA38787E7DB8A7ULL,
        (SCAR_M2E_U64)0x1A031DC4770D1AD7ULL, (SCAR_M2E_U64)0x68F4BE59840A4B05ULL,
        (SCAR_M2E_U64)0x1FE946C25E1600C5ULL, (SCAR_M2E_U64)0x5435B943AFB1B4C7ULL
    };
    const SCAR_M2E_U64 o_hi[8] = {
        (SCAR_M2E_U64)0xAE5F9156E7B6D99BULL, (SCAR_M2E_U64)0xCF6C85D39D1A1E15ULL,
        (SCAR_M2E_U64)0x2F73477D6A4563CAULL, (SCAR_M2E_U64)0x6D1826CAFD82E1EDULL,
        (SCAR_M2E_U64)0x8B43D4570A51B936ULL, (SCAR_M2E_U64)0xE360B596DC380C3FULL,
        (SCAR_M2E_U64)0x1C456002CE13E9F8ULL, (SCAR_M2E_U64)0x6F19633143A0AF0EULL
    };
    const SCAR_M2E_U64 o_lo[8] = {
        (SCAR_M2E_U64)0x4540857882D1764FULL, (SCAR_M2E_U64)0x132D6AC529C7DD75ULL,
        (SCAR_M2E_U64)0x0B70B47609320469ULL, (SCAR_M2E_U64)0x96897AAA79ACF931ULL,
        (SCAR_M2E_U64)0x8779E0C20B406E21ULL, (SCAR_M2E_U64)0x0EC19AFD93FC9A49ULL,
        (SCAR_M2E_U64)0xD041F1A25CAAD87FULL, (SCAR_M2E_U64)0x8D893349ED194B83ULL
    };
    SCAR_M2E_U32 k   = ((SCAR_M2E_U32)col) & (SCAR_M2E_U32)7u;
    SCAR_M2E_U64 n_s = step + (SCAR_M2E_U64)1ULL;
    SCAR_M2E_U64 n_r = (row < 0) ? ~((SCAR_M2E_U64)(-(row + 1))) : (SCAR_M2E_U64)row;
    int col_o        = (col >= 0) ? (col >> 3) : -(((-(col + 1)) >> 3) + 1);
    SCAR_M2E_U64 n_o = (col_o < 0) ? ~((SCAR_M2E_U64)(-(col_o + 1))) : (SCAR_M2E_U64)col_o;
    SCAR_M2E_U64 f_s = n_s * s_hi[k] + scar_core_mulhi_u64(n_s, s_lo[k]);
    SCAR_M2E_U64 f_r = n_r * r_hi[k] + scar_core_mulhi_u64(n_r, r_lo[k]);
    SCAR_M2E_U64 f_o = n_o * o_hi[k] + scar_core_mulhi_u64(n_o, o_lo[k]);
    return f_s + f_r + f_o + (s_hi[k] >> 1);
}

/* Canonical open-unit QMC bounds [2^-24, 1 - 2^-24] & single-source sanitize+clamp (C11/C++20/CUDA/MSL) */
#define SCAR_QMC_U01_MIN_F32                  5.96046448e-8f
#define SCAR_QMC_U01_MAX_F32                  0.99999994f

SCAR_M2E_FN float scar_core_clamp_qmc_u01_f32(float u_qmc) {
    if (scar_core_isnan_f32(u_qmc)) return 0.5f;
    float u = scar_core_sanitize_f32(u_qmc);
    if (u <= SCAR_QMC_U01_MIN_F32) return SCAR_QMC_U01_MIN_F32;
    if (u >= SCAR_QMC_U01_MAX_F32) return SCAR_QMC_U01_MAX_F32;
    return u;
}

/* Deterministic 128-bit Noble-8 QMC quantile in (0, 1) (exact 23-bit uniform midpoints across C11/C++20/CUDA/Metal MSL) */
SCAR_M2E_FN float scar_core_noble8_qmc_u01_f32(SCAR_M2E_U64 step, int row, int col) {
    SCAR_M2E_U64 frac64 = scar_core_noble8_kronecker_frac64(step, row, col);
    SCAR_M2E_U32 top23  = (SCAR_M2E_U32)(frac64 >> 41);
    float u = ((float)top23 + 0.5f) * (1.0f / 8388608.0f);
    return scar_core_clamp_qmc_u01_f32(u);
}

/* Safe 2x2 BlockCayley determinant inverse: returns 1.0f fallback on singular/non-finite det (never 1e12f!) */
SCAR_M2E_FN float scar_core_safe_inv_det_f32(float det) {
    return (scar_core_isfinite_f32(det) && det > SCAR_BLOCK_CAYLEY_DET_EPS_F32) ? (1.0f / det) : 1.0f;
}

SCAR_M2E_FN float scar_core_mos_effective_gate(float cos_sim, float raw_kappa, float raw_gamma) {
    if (!scar_core_isfinite_f32(raw_kappa) || !scar_core_isfinite_f32(raw_gamma)) return 0.0f;
    float kap = raw_kappa;
    if (kap < SCAR_MOS_KAPPA_CLAMP_LO) kap = SCAR_MOS_KAPPA_CLAMP_LO;
    if (kap > SCAR_MOS_KAPPA_DORMANT_CEIL) kap = SCAR_MOS_KAPPA_DORMANT_CEIL;
    float gam = raw_gamma;
    if (gam < 0.0f) gam = 0.0f;
    if (gam > SCAR_MOS_GAMMA_READ_MAX) gam = SCAR_MOS_GAMMA_READ_MAX;
    if (!(gam > 0.0f)) return 0.0f;
    return gam * scar_core_c1_cap_resonance(cos_sim, kap);
}

/* Single-source PointScarFlow 3D Fibonacci S^2 seed, target crystal dirs & clamped 64D harmonic embedding */
SCAR_M2E_FN void scar_core_p3d_fibonacci_s2_point(
    SCAR_M2E_U32 idx,
    SCAR_M2E_U32 n_pts,
    SCAR_M2E_THR_PTR(float) out3
) {
    SCAR_M2E_U32 n_eff = (n_pts > (SCAR_M2E_U32)0u) ? n_pts : (SCAR_M2E_U32)1u;
    float y = 1.0f - (2.0f * ((float)idx + 0.5f)) / (float)n_eff;
    float r2 = 1.0f - y * y;
    float r = (r2 > 0.0f) ? SCAR_M2E_SQRTF(r2) : 0.0f;
    float prod = (float)idx * SCAR_P3D_GOLDEN_RATIO_INV;
    float frac = prod - SCAR_M2E_FLOORF(prod);
    float th = SCAR_P3D_TWO_PI_F32 * frac;
    out3[0] = r * SCAR_M2E_COSF(th);
    out3[1] = y;
    out3[2] = r * SCAR_M2E_SINF(th);
}

SCAR_M2E_FN void scar_core_p3d_target_crystal_dir(SCAR_M2E_U32 idx, SCAR_M2E_THR_PTR(float) out3) {
    float y = 1.0f - (2.0f * ((float)idx + 0.5f)) / (float)SCAR_P3D_NUM_ANCHORS;
    float r2 = 1.0f - y * y;
    float r = (r2 > 0.0f) ? SCAR_M2E_SQRTF(r2) : 0.0f;
    float prod = (float)idx * SCAR_P3D_GOLDEN_RATIO_INV;
    float frac = prod - SCAR_M2E_FLOORF(prod);
    float th = SCAR_P3D_TWO_PI_F32 * frac;
    float rad = 0.85f + 0.30f * SCAR_M2E_COSF(3.0f * th);
    out3[0] = rad * r * SCAR_M2E_COSF(th);
    out3[1] = rad * y;
    out3[2] = rad * r * SCAR_M2E_SINF(th);
}

SCAR_M2E_FN void scar_core_p3d_harmonic_band4(
    SCAR_M2E_U32 f,
    float px_in,
    float py_in,
    float pz_in,
    float tau_val,
    SCAR_M2E_THR_PTR(float) out4
) {
    float px = scar_core_sanitize_f32(px_in);
    float py = scar_core_sanitize_f32(py_in);
    float pz = scar_core_sanitize_f32(pz_in);
    if (px < -SCAR_P3D_PT_TRIG_CLAMP) px = -SCAR_P3D_PT_TRIG_CLAMP;
    else if (px > SCAR_P3D_PT_TRIG_CLAMP) px = SCAR_P3D_PT_TRIG_CLAMP;
    if (py < -SCAR_P3D_PT_TRIG_CLAMP) py = -SCAR_P3D_PT_TRIG_CLAMP;
    else if (py > SCAR_P3D_PT_TRIG_CLAMP) py = SCAR_P3D_PT_TRIG_CLAMP;
    if (pz < -SCAR_P3D_PT_TRIG_CLAMP) pz = -SCAR_P3D_PT_TRIG_CLAMP;
    else if (pz > SCAR_P3D_PT_TRIG_CLAMP) pz = SCAR_P3D_PT_TRIG_CLAMP;

    float t = scar_core_sanitize_f32(tau_val);
    if (t < -SCAR_P3D_PT_TRIG_CLAMP) t = -SCAR_P3D_PT_TRIG_CLAMP;
    else if (t > SCAR_P3D_PT_TRIG_CLAMP) t = SCAR_P3D_PT_TRIG_CLAMP;

    float freq = SCAR_P3D_HALF_PI_F32 * (float)(f + (SCAR_M2E_U32)1u);
    float phase = scar_core_sanitize_f32(
        px * freq +
        py * (freq * SCAR_P3D_FREQ_PHI) +
        pz * (freq * SCAR_P3D_FREQ_SILVER) +
        t * SCAR_P3D_FREQ_PI
    );
    SCAR_M2E_U32 m0 = f % (SCAR_M2E_U32)3u;
    SCAR_M2E_U32 m1 = (f + (SCAR_M2E_U32)1u) % (SCAR_M2E_U32)3u;
    float pf0 = (m0 == (SCAR_M2E_U32)0u) ? px : ((m0 == (SCAR_M2E_U32)1u) ? py : pz);
    float pf1 = (m1 == (SCAR_M2E_U32)0u) ? px : ((m1 == (SCAR_M2E_U32)1u) ? py : pz);
    out4[0] = SCAR_M2E_COSF(phase);
    out4[1] = SCAR_M2E_SINF(phase);
    out4[2] = SCAR_M2E_COSF(scar_core_sanitize_f32(freq * pf0));
    out4[3] = SCAR_M2E_SINF(scar_core_sanitize_f32(freq * pf1));
}

SCAR_M2E_FN void scar_core_p3d_harmonic_embed64(
    float px_in,
    float py_in,
    float pz_in,
    float tau_val,
    SCAR_M2E_THR_PTR(float) emb64
) {
    for (SCAR_M2E_U32 f = (SCAR_M2E_U32)0u; f < (SCAR_M2E_U32)SCAR_P3D_HARMONIC_BANDS; ++f) {
        scar_core_p3d_harmonic_band4(f, px_in, py_in, pz_in, tau_val, emb64 + f * (SCAR_M2E_U32)4u);
    }
    scar_core_encode_tau4(tau_val, emb64 + (SCAR_M2E_U32)(SCAR_P3D_HARMONIC_BANDS * 4u));
}

/* Single-source Gosset E8-MultiShell 0-ULP dyadic multiplier & 2-bit Block-64 pack/unpack helpers */
SCAR_M2E_FN float scar_core_e8_ms_shell_mul_f32(SCAR_M2E_U32 shell_idx) {
    SCAR_M2E_U32 s = shell_idx & (SCAR_M2E_U32)3u;
    if (s == (SCAR_M2E_U32)0u) return SCAR_E8_MS_SHELL0_F32;
    if (s == (SCAR_M2E_U32)1u) return SCAR_E8_MS_SHELL1_F32;
    if (s == (SCAR_M2E_U32)2u) return SCAR_E8_MS_SHELL2_F32;
    return SCAR_E8_MS_SHELL3_F32;
}

SCAR_M2E_FN SCAR_M2E_U32 scar_core_e8_ms_pack_blk64(SCAR_M2E_THR_PTR(const SCAR_M2E_U8) shells8) {
    SCAR_M2E_U32 packed = (SCAR_M2E_U32)0u;
    for (SCAR_M2E_U32 g = (SCAR_M2E_U32)0u; g < (SCAR_M2E_U32)8u; ++g) {
        packed |= ((SCAR_M2E_U32)(shells8[g] & (SCAR_M2E_U8)3u)) << (g << (SCAR_M2E_U32)1u);
    }
    return packed;
}

SCAR_M2E_FN SCAR_M2E_U32 scar_core_e8_ms_unpack_octad(SCAR_M2E_U32 packed16, SCAR_M2E_U32 oct) {
    return (packed16 >> ((oct & (SCAR_M2E_U32)7u) << (SCAR_M2E_U32)1u)) & (SCAR_M2E_U32)3u;
}

/* Single-source O(8) directional Conway-Sloane maximizer over the 240 minimal E8 roots
 * (112 D8 roots + 128 even-parity spinors, all ||u||^2 = 8 -> half_norm2 = 4.0).
 * Shared 100% DRY by both 1-shell E8+H_8 and 5-shell E8-MultiShell encoders. */
SCAR_M2E_FN SCAR_M2E_U8 scar_core_conway_sloane_best240_vec8(
    SCAR_M2E_THR_PTR(const SCAR_M2E_CS_REAL) x,
    SCAR_M2E_THR_PTR(const SCAR_M2E_CS_REAL) ax,
    SCAR_M2E_CS_REAL sum_abs,
    SCAR_M2E_THR_PTR(SCAR_M2E_CS_REAL) out_best_dot
) {
    /* 1. D8 roots (1..112): two +-2.0, ||u||^2 = 8 */
    int i1 = 0, i2 = 1;
    if (ax[1] > ax[0]) {
        i1 = 1;
        i2 = 0;
    }
    for (int k = 2; k < 8; ++k) {
        if (ax[k] > ax[i1]) {
            i2 = i1;
            i1 = k;
        } else if (ax[k] > ax[i2]) {
            i2 = k;
        }
    }
    SCAR_M2E_CS_REAL dot_d8 = (SCAR_M2E_CS_REAL)2.0 * (ax[i1] + ax[i2]);
    int ia = (i1 < i2) ? i1 : i2;
    int ib = (i1 < i2) ? i2 : i1;
    int pair_idx = (ia * (15 - ia)) / 2 + (ib - ia - 1);
    int s_bits = ((x[ia] < (SCAR_M2E_CS_REAL)0.0) ? 2 : 0) | ((x[ib] < (SCAR_M2E_CS_REAL)0.0) ? 1 : 0);
    SCAR_M2E_U8 code_d8 = (SCAR_M2E_U8)(1 + 4 * pair_idx + s_bits);

    /* 2. Even-parity spinors (113..240): (+-1)^8, code = 113 + (even_mask >> 1) */
    int mask = 0;
    int pop = 0;
    int min_idx = 0;
    SCAR_M2E_CS_REAL min_abs = ax[0];
    for (int b = 0; b < 8; ++b) {
        if (x[b] < (SCAR_M2E_CS_REAL)0.0) {
            mask |= (1 << b);
            pop ^= 1;
        }
        if (ax[b] < min_abs) {
            min_abs = ax[b];
            min_idx = b;
        }
    }
    SCAR_M2E_CS_REAL dot_sp = sum_abs - (pop ? ((SCAR_M2E_CS_REAL)2.0 * min_abs) : (SCAR_M2E_CS_REAL)0.0);
    if (dot_sp > dot_d8) {
        int even_mask = pop ? (mask ^ (1 << min_idx)) : mask;
        *out_best_dot = dot_sp;
        return (SCAR_M2E_U8)(113 + (even_mask >> 1));
    }
    *out_best_dot = dot_d8;
    return code_d8;
}

/* Single-source sanitize + FTZ-immune 2^E prescaling preamble for Conway-Sloane E8 encoders.
 * Returns 0 on exact vacuum/zero (caller returns 0x00), 1 on nonzero with x[8], ax[8], sum_abs, c4, c9 populated. */
SCAR_M2E_FN int scar_core_conway_sloane_prepare_vec8(
    SCAR_M2E_THR_PTR(const float) x_raw,
    SCAR_M2E_THR_PTR(SCAR_M2E_CS_REAL) x,
    SCAR_M2E_THR_PTR(SCAR_M2E_CS_REAL) ax,
    SCAR_M2E_THR_PTR(SCAR_M2E_CS_REAL) out_sum_abs,
    SCAR_M2E_THR_PTR(SCAR_M2E_CS_REAL) out_c4,
    SCAR_M2E_THR_PTR(SCAR_M2E_CS_REAL) out_c9
) {
    float xs[8];
    float amax = 0.0f;
    for (int k = 0; k < 8; ++k) {
        float v = scar_core_sanitize_f32(x_raw[k]);
        xs[k] = v;
        float av = scar_core_abs_f32(v);
        if (av > amax) amax = av;
    }
    if (amax == 0.0f) return 0;

    SCAR_M2E_CS_REAL c4 = (SCAR_M2E_CS_REAL)4.0;
    SCAR_M2E_CS_REAL c9 = (SCAR_M2E_CS_REAL)9.0;
    if (amax > SCAR_CS_PRESCALE_AMAX_F32) {
        float s1 = 1.0f, s2 = 1.0f, inv1 = 1.0f, inv2 = 1.0f;
        int e_sc = 0, is_z = 0;
        scar_core_pow2_scales_from_amax_2e(amax, &s1, &s2, &inv1, &inv2, &e_sc, &is_z);
        (void)inv1;
        (void)inv2;
        (void)e_sc;
        if (is_z) return 0;
        for (int k = 0; k < 8; ++k) {
            xs[k] = (xs[k] * s1) * s2;
        }
        /* Two-step multiply avoids Metal FP32 FTZ flushing s1*s2 = 2^-127 at amax == FLT_MAX */
        c4 = ((SCAR_M2E_CS_REAL)4.0 * (SCAR_M2E_CS_REAL)s1) * (SCAR_M2E_CS_REAL)s2;
        c9 = ((SCAR_M2E_CS_REAL)9.0 * (SCAR_M2E_CS_REAL)s1) * (SCAR_M2E_CS_REAL)s2;
    }

    SCAR_M2E_CS_REAL sum_abs = (SCAR_M2E_CS_REAL)0.0;
    for (int k = 0; k < 8; ++k) {
        SCAR_M2E_CS_REAL v = (SCAR_M2E_CS_REAL)xs[k];
        x[k] = v;
        ax[k] = SCAR_M2E_CS_ABS(v);
        sum_abs += ax[k];
    }
    *out_sum_abs = sum_abs;
    *out_c4 = c4;
    *out_c9 = c9;
    return 1;
}

/* Single-source O(8) Conway-Sloane Gosset E8 encoder (1.000 bpp + 0x00 Vacuum + H_8 Shell)
 * shared across C99, C++20, NVIDIA CUDA (FP64 SCAR_M2E_CS_REAL), and Apple Metal MSL (FP32 + 2^E).
 * Immune to +-FLT_MAX, NaN, +/-Inf, and subnormals via exact power-of-two scaling above 1e6f. */
SCAR_M2E_FN SCAR_M2E_U8 scar_core_conway_sloane_encode_vec8(SCAR_M2E_THR_PTR(const float) x_raw) {
    SCAR_M2E_CS_REAL x[8];
    SCAR_M2E_CS_REAL ax[8];
    SCAR_M2E_CS_REAL sum_abs = (SCAR_M2E_CS_REAL)0.0;
    SCAR_M2E_CS_REAL c4 = (SCAR_M2E_CS_REAL)4.0;
    SCAR_M2E_CS_REAL c9 = (SCAR_M2E_CS_REAL)9.0;
    if (!scar_core_conway_sloane_prepare_vec8(x_raw, x, ax, &sum_abs, &c4, &c9)) {
        return (SCAR_M2E_U8)0u;
    }

    SCAR_M2E_CS_REAL best_score   = (SCAR_M2E_CS_REAL)0.0;
    SCAR_M2E_CS_REAL best_half_n2 = (SCAR_M2E_CS_REAL)0.0;
    SCAR_M2E_U8      best_code    = (SCAR_M2E_U8)0u;

    /* 1 & 2. Minimal 240 E8 roots (D8 + even-parity spinors, ||u||^2 = 8 -> half_norm2 = 4.0) */
    SCAR_M2E_CS_REAL dot240 = (SCAR_M2E_CS_REAL)0.0;
    SCAR_M2E_U8 code240 = scar_core_conway_sloane_best240_vec8(x, ax, sum_abs, &dot240);
    SCAR_M2E_CS_REAL s_240 = dot240 - c4;
    if (s_240 > best_score) {
        best_score   = s_240;
        best_half_n2 = c4;
        best_code    = code240;
    }

    /* 3. H_8 outer shell (241..255): +-1.5 Sylvester Hadamard rows, ||u||^2 = 18 -> half_norm2 = 9.0 */
    if ((SCAR_M2E_CS_REAL)1.5 * sum_abs > c9 + best_score) {
        SCAR_M2E_CS_REAL a0 = x[0] + x[1], a1 = x[0] - x[1], a2 = x[2] + x[3], a3 = x[2] - x[3];
        SCAR_M2E_CS_REAL a4 = x[4] + x[5], a5 = x[4] - x[5], a6 = x[6] + x[7], a7 = x[6] - x[7];
        SCAR_M2E_CS_REAL b0 = a0 + a2, b1 = a1 + a3, b2 = a0 - a2, b3 = a1 - a3;
        SCAR_M2E_CS_REAL b4 = a4 + a6, b5 = a5 + a7, b6 = a4 - a6, b7 = a5 - a7;
        SCAR_M2E_CS_REAL w[8] = {
            b0 + b4, b1 + b5, b2 + b6, b3 + b7,
            b0 - b4, b1 - b5, b2 - b6, b3 - b7
        };
        SCAR_M2E_CS_REAL s_h0 = (SCAR_M2E_CS_REAL)1.5 * w[0] - c9;
        if (s_h0 > best_score || (s_h0 == best_score && c9 < best_half_n2)) {
            best_score   = s_h0;
            best_half_n2 = c9;
            best_code    = (SCAR_M2E_U8)241u;
        }
        for (int r = 1; r < 8; ++r) {
            SCAR_M2E_CS_REAL wr = w[r];
            SCAR_M2E_CS_REAL s_hr = (SCAR_M2E_CS_REAL)1.5 * SCAR_M2E_CS_ABS(wr) - c9;
            if (s_hr > best_score || (s_hr == best_score && c9 < best_half_n2)) {
                best_score   = s_hr;
                best_half_n2 = c9;
                best_code    = (SCAR_M2E_U8)(242 + 2 * (r - 1) + ((wr < (SCAR_M2E_CS_REAL)0.0) ? 1 : 0));
            }
        }
    }
    return best_code;
}

/* Single-source fast FP32 O(8) Conway-Sloane Gosset E8 encoder with exact fallback to
 * scar_core_conway_sloane_encode_vec8 (FP64 on C99/CUDA) for extremes (> 1e5f / < 1e-12f)
 * or near-tie Voronoi boundaries (margin <= 1e-4 * (1 + amax)). Unlocks 64x ALU throughput
 * on 1:64 FP64 GPUs (L4/T4) while guaranteeing 0-mismatch bit-exactness against FP64! */
SCAR_M2E_FN SCAR_M2E_U8 scar_core_conway_sloane_encode_vec8_fast_f32(SCAR_M2E_THR_PTR(const float) x_raw) {
    float x[8];
    float ax[8];
    float amax = 0.0f;
    float sum_abs = 0.0f;
    for (int k = 0; k < 8; ++k) {
        float v = scar_core_sanitize_f32(x_raw[k]);
        x[k] = v;
        float av = scar_core_abs_f32(v);
        ax[k] = av;
        if (av > amax) amax = av;
        sum_abs += av;
    }
    if (amax == 0.0f) return (SCAR_M2E_U8)0u;
    if (amax > 1.0e5f || amax < 1.0e-12f) {
        return scar_core_conway_sloane_encode_vec8(x_raw);
    }

    float eps_tie = 1.0e-4f * (1.0f + amax);

    /* 1. D8 roots (1..112): two +-2.0, ||u||^2 = 8 */
    int i1 = 0, i2 = 1;
    if (ax[1] > ax[0]) {
        i1 = 1;
        i2 = 0;
    }
    for (int k = 2; k < 8; ++k) {
        if (ax[k] > ax[i1]) {
            i2 = i1;
            i1 = k;
        } else if (ax[k] > ax[i2]) {
            i2 = k;
        }
    }
    float dot_d8 = 2.0f * (ax[i1] + ax[i2]);
    int ia = (i1 < i2) ? i1 : i2;
    int ib = (i1 < i2) ? i2 : i1;
    int pair_idx = (ia * (15 - ia)) / 2 + (ib - ia - 1);
    int s_bits = ((x[ia] < 0.0f) ? 2 : 0) | ((x[ib] < 0.0f) ? 1 : 0);
    SCAR_M2E_U8 code_d8 = (SCAR_M2E_U8)(1 + 4 * pair_idx + s_bits);

    /* 2. Even-parity spinors (113..240): (+-1)^8 */
    int mask = 0;
    int pop = 0;
    int min_idx = 0;
    float min_abs = ax[0];
    for (int b = 0; b < 8; ++b) {
        if (x[b] < 0.0f) {
            mask |= (1 << b);
            pop ^= 1;
        }
        if (ax[b] < min_abs) {
            min_abs = ax[b];
            min_idx = b;
        }
    }
    float dot_sp = sum_abs - (pop ? (2.0f * min_abs) : 0.0f);
    if (scar_core_abs_f32(dot_sp - dot_d8) <= eps_tie) {
        return scar_core_conway_sloane_encode_vec8(x_raw);
    }

    float dot240 = dot_d8;
    SCAR_M2E_U8 code240 = code_d8;
    if (dot_sp > dot_d8) {
        int even_mask = pop ? (mask ^ (1 << min_idx)) : mask;
        dot240 = dot_sp;
        code240 = (SCAR_M2E_U8)(113 + (even_mask >> 1));
    }

    float s_240 = dot240 - 4.0f;
    if (scar_core_abs_f32(s_240) <= eps_tie) {
        return scar_core_conway_sloane_encode_vec8(x_raw);
    }
    float best_score = 0.0f;
    SCAR_M2E_U8 best_code = (SCAR_M2E_U8)0u;
    if (s_240 > 0.0f) {
        best_score = s_240;
        best_code = code240;
    }

    /* 3. H_8 outer shell (241..255): +-1.5 Sylvester Hadamard rows, ||u||^2 = 18 -> half_norm2 = 9.0 */
    if (1.5f * sum_abs > 9.0f + best_score - eps_tie) {
        float a0 = x[0] + x[1], a1 = x[0] - x[1], a2 = x[2] + x[3], a3 = x[2] - x[3];
        float a4 = x[4] + x[5], a5 = x[4] - x[5], a6 = x[6] + x[7], a7 = x[6] - x[7];
        float b0 = a0 + a2, b1 = a1 + a3, b2 = a0 - a2, b3 = a1 - a3;
        float b4 = a4 + a6, b5 = a5 + a7, b6 = a4 - a6, b7 = a5 - a7;
        float w[8] = {
            b0 + b4, b1 + b5, b2 + b6, b3 + b7,
            b0 - b4, b1 - b5, b2 - b6, b3 - b7
        };
        float s_h0 = 1.5f * w[0] - 9.0f;
        if (scar_core_abs_f32(s_h0 - best_score) <= eps_tie) {
            return scar_core_conway_sloane_encode_vec8(x_raw);
        }
        if (s_h0 > best_score) {
            best_score = s_h0;
            best_code = (SCAR_M2E_U8)241u;
        }
        for (int r = 1; r < 8; ++r) {
            float wr = w[r];
            float s_hr = 1.5f * scar_core_abs_f32(wr) - 9.0f;
            if (scar_core_abs_f32(s_hr - best_score) <= eps_tie) {
                return scar_core_conway_sloane_encode_vec8(x_raw);
            }
            if (s_hr > best_score) {
                best_score = s_hr;
                best_code = (SCAR_M2E_U8)(242 + 2 * (r - 1) + ((wr < 0.0f) ? 1 : 0));
            }
        }
    }
    return best_code;
}

/* Single-source O(8) Gosset E8-MultiShell 0-ULP encoder (Paper 0 Theorem 2(3)):
 * Covers 240/240 (100%) minimal E8 root cones across 5 concentric shells (vacuum 0x00 + 4 dyadic
 * multipliers {0.50, 0.8125, 1.125, 1.625}), eliminating the 93.75% H_8 outer-shell dead-zone.
 * Returns root code in [0..240] and writes 2-bit radial shell index [0..3] to *out_shell2 (0 on vacuum). */
SCAR_M2E_FN SCAR_M2E_U8 scar_core_conway_sloane_encode_vec8_ms(
    SCAR_M2E_THR_PTR(const float) x_raw,
    SCAR_M2E_THR_PTR(SCAR_M2E_U8) out_shell2
) {
    SCAR_M2E_CS_REAL x[8];
    SCAR_M2E_CS_REAL ax[8];
    SCAR_M2E_CS_REAL sum_abs = (SCAR_M2E_CS_REAL)0.0;
    SCAR_M2E_CS_REAL c4 = (SCAR_M2E_CS_REAL)4.0;
    SCAR_M2E_CS_REAL c9 = (SCAR_M2E_CS_REAL)9.0;
    if (!scar_core_conway_sloane_prepare_vec8(x_raw, x, ax, &sum_abs, &c4, &c9)) {
        *out_shell2 = (SCAR_M2E_U8)0u;
        return (SCAR_M2E_U8)0u;
    }
    (void)c9;

    SCAR_M2E_CS_REAL dot240 = (SCAR_M2E_CS_REAL)0.0;
    SCAR_M2E_U8 code240 = scar_core_conway_sloane_best240_vec8(x, ax, sum_abs, &dot240);

    SCAR_M2E_CS_REAL best_score = (SCAR_M2E_CS_REAL)0.0;
    SCAR_M2E_U8      best_code  = (SCAR_M2E_U8)0u;
    SCAR_M2E_U8      best_sh    = (SCAR_M2E_U8)0u;

    for (SCAR_M2E_U32 sh = (SCAR_M2E_U32)0u; sh < (SCAR_M2E_U32)SCAR_E8_MS_NUM_SHELLS; ++sh) {
        SCAR_M2E_CS_REAL mu = (SCAR_M2E_CS_REAL)scar_core_e8_ms_shell_mul_f32(sh);
        SCAR_M2E_CS_REAL sc = mu * dot240 - c4 * (mu * mu);
        if (sc > best_score) {
            best_score = sc;
            best_code  = code240;
            best_sh    = (SCAR_M2E_U8)sh;
        }
    }
    *out_shell2 = best_sh;
    return best_code;
}

/* Single-source post-butterfly bscale split & Block-64 quantizer scale/tournament helpers (C99/CUDA/MSL) */
SCAR_M2E_FN float scar_core_apply_bscale_split_f32(float s_lat, float sc_opt) {
    if (scar_core_abs_f32(sc_opt) > SCAR_BSCALE_SPLIT_THRESH_F32) {
        float s_half = sc_opt * (1.0f / SCAR_BSCALE_SPLIT_FACTOR_F32);
        return scar_core_sanitize_f32((s_lat * s_half) * SCAR_BSCALE_SPLIT_FACTOR_F32);
    }
    return scar_core_sanitize_f32(s_lat * sc_opt);
}

SCAR_M2E_FN float scar_core_quant_safe_inv_scale_f32(float sc_try) {
    return (sc_try > SCAR_QUANT_SCALE_MIN_F32 && scar_core_isfinite_f32(sc_try))
               ? (1.0f / sc_try)
               : 1.0f;
}

SCAR_M2E_FN void scar_core_quant_build_cands3(
    int use_e8,
    float rms,
    float max_z,
    SCAR_M2E_THR_PTR(float) out_cands3
) {
    if (use_e8 != 0) {
        float c_peak = max_z / SCAR_QUANT_E8_PEAK_DIV_F32;
        float c_rms  = rms * SCAR_QUANT_E8_RMS_GAIN_F32;
        out_cands3[0] = (c_peak > c_rms) ? c_peak : c_rms;
        out_cands3[1] = rms;
        out_cands3[2] = SCAR_QUANT_E8_RMS_LO_F32 * rms;
    } else {
        float c_peak = max_z / SCAR_QUANT_D4_PEAK_DIV_F32;
        float c_rms  = rms * SCAR_QUANT_D4_RMS_GAIN_F32;
        out_cands3[0] = (c_peak > c_rms) ? c_peak : c_rms;
        out_cands3[1] = rms;
        out_cands3[2] = max_z / SCAR_QUANT_D4_MAXZ_DIV_F32;
    }
}

SCAR_M2E_FN float scar_core_quant_init_scale_f32(
    int use_e8,
    int use_rms_init,
    float rms,
    float max_z
) {
    float sc_init = 1.0f;
    if (use_e8 != 0 && use_rms_init != 0) {
        sc_init = (rms > SCAR_QUANT_SCALE_MIN_F32) ? rms : 1.0f;
    } else if (use_e8 == 0 && use_rms_init != 0) {
        float c_peak = max_z / SCAR_QUANT_D4_PEAK_DIV_F32;
        float c_rms  = rms * SCAR_QUANT_D4_RMS_GAIN_F32;
        sc_init = (c_peak > c_rms) ? c_peak : c_rms;
        if (!(sc_init > SCAR_QUANT_SCALE_MIN_F32) || !scar_core_isfinite_f32(sc_init)) {
            sc_init = 1.0f;
        }
    } else {
        sc_init = (max_z > SCAR_QUANT_SCALE_MIN_F32) ? (max_z / SCAR_QUANT_D4_MAXZ_DIV_F32) : 1.0f;
    }
    return sc_init;
}

/* ============================================================================
 * Single-Source Bit-Exact Endian, FP16 RNE, Binary32*2^E -> Binary64, and
 * SZR6 v2 14-Dtype Modular Integer Prediction (C11, C++20, CUDA & Metal MSL)
 * Zero FP64 hardware or libm dependency — 0-ULP bit-exact across all backends.
 * ============================================================================ */

SCAR_M2E_FN SCAR_M2E_U32 scar_core_bswap16_u32(SCAR_M2E_U32 x) {
    return ((x & (SCAR_M2E_U32)0x00FFu) << (SCAR_M2E_U32)8u) |
           ((x >> (SCAR_M2E_U32)8u) & (SCAR_M2E_U32)0x00FFu);
}

SCAR_M2E_FN SCAR_M2E_U32 scar_core_bswap32(SCAR_M2E_U32 x) {
    return ((x & (SCAR_M2E_U32)0x000000FFu) << (SCAR_M2E_U32)24u) |
           ((x & (SCAR_M2E_U32)0x0000FF00u) << (SCAR_M2E_U32)8u)  |
           ((x >> (SCAR_M2E_U32)8u)  & (SCAR_M2E_U32)0x0000FF00u) |
           ((x >> (SCAR_M2E_U32)24u) & (SCAR_M2E_U32)0x000000FFu);
}

SCAR_M2E_FN SCAR_M2E_U64 scar_core_bswap64(SCAR_M2E_U64 x) {
    SCAR_M2E_U64 lo = (SCAR_M2E_U64)scar_core_bswap32((SCAR_M2E_U32)(x & (SCAR_M2E_U64)0xFFFFFFFFULL));
    SCAR_M2E_U64 hi = (SCAR_M2E_U64)scar_core_bswap32((SCAR_M2E_U32)(x >> (SCAR_M2E_U64)32u));
    return (lo << (SCAR_M2E_U64)32u) | hi;
}

SCAR_M2E_FN SCAR_M2E_U32 scar_core_maybe_bswap16_u32(SCAR_M2E_U32 x, int do_swap) {
    return (do_swap != 0) ? scar_core_bswap16_u32(x) : (x & (SCAR_M2E_U32)0xFFFFu);
}

SCAR_M2E_FN SCAR_M2E_U32 scar_core_maybe_bswap32(SCAR_M2E_U32 x, int do_swap) {
    return (do_swap != 0) ? scar_core_bswap32(x) : x;
}

SCAR_M2E_FN SCAR_M2E_U64 scar_core_maybe_bswap64(SCAR_M2E_U64 x, int do_swap) {
    return (do_swap != 0) ? scar_core_bswap64(x) : x;
}

SCAR_M2E_FN SCAR_M2E_U64 scar_core_nd_tiles_128x8_u64(SCAR_M2E_U32 m_spatial, SCAR_M2E_U32 ny) {
    SCAR_M2E_U64 mt = ((SCAR_M2E_U64)m_spatial + (SCAR_M2E_U64)(SCAR_ND_TILE_M - 1u)) >> (SCAR_M2E_U64)SCAR_ND_TILE_M_SHIFT;
    SCAR_M2E_U64 nt = ((SCAR_M2E_U64)ny + (SCAR_M2E_U64)(SCAR_ND_TILE_T - 1u)) >> (SCAR_M2E_U64)SCAR_ND_TILE_T_SHIFT;
    return mt * nt;
}

SCAR_M2E_FN SCAR_M2E_U64 scar_core_ceil_div_256_u64(SCAR_M2E_U64 n) {
    return (n + (SCAR_M2E_U64)(SCAR_GPU_1D_BLOCK_256 - 1u)) >> (SCAR_M2E_U64)SCAR_GPU_1D_BLOCK_256_SHIFT;
}

/* Exact 64-bit unsigned right shift with IEEE-754 round-to-nearest-even (1 <= shift <= 53) */
SCAR_M2E_FN SCAR_M2E_U64 scar_core_shr_rne_u64(SCAR_M2E_U64 sig, SCAR_M2E_U32 shift) {
    SCAR_M2E_U64 q        = sig >> shift;
    SCAR_M2E_U64 half_ulp = (SCAR_M2E_U64)1ULL << (shift - (SCAR_M2E_U32)1u);
    SCAR_M2E_U64 rem_mask = ((SCAR_M2E_U64)1ULL << shift) - (SCAR_M2E_U64)1ULL;
    SCAR_M2E_U64 rem      = sig & rem_mask;
    if (rem > half_ulp || (rem == half_ulp && (q & (SCAR_M2E_U64)1ULL) != (SCAR_M2E_U64)0ULL)) {
        ++q;
    }
    return q;
}

SCAR_M2E_FN SCAR_M2E_U32 scar_core_zarr_dtype_elem_bytes(SCAR_M2E_U32 dt) {
    switch (dt) {
        case SCAR_ZARR_DT_BOOL:
        case SCAR_ZARR_DT_I8:
        case SCAR_ZARR_DT_U8:   return (SCAR_M2E_U32)1u;
        case SCAR_ZARR_DT_I16:
        case SCAR_ZARR_DT_U16:
        case SCAR_ZARR_DT_F16:  return (SCAR_M2E_U32)2u;
        case SCAR_ZARR_DT_I32:
        case SCAR_ZARR_DT_U32:
        case SCAR_ZARR_DT_F32:  return (SCAR_M2E_U32)4u;
        case SCAR_ZARR_DT_I64:
        case SCAR_ZARR_DT_U64:
        case SCAR_ZARR_DT_F64:
        case SCAR_ZARR_DT_C64:  return (SCAR_M2E_U32)8u;
        case SCAR_ZARR_DT_C128: return (SCAR_M2E_U32)16u;
        default:                return (SCAR_M2E_U32)0u;
    }
}

SCAR_M2E_FN SCAR_M2E_U32 scar_core_zarr_dtype_natural_align(SCAR_M2E_U32 dt) {
    switch (dt) {
        case SCAR_ZARR_DT_BOOL:
        case SCAR_ZARR_DT_I8:
        case SCAR_ZARR_DT_U8:   return (SCAR_M2E_U32)1u;
        case SCAR_ZARR_DT_I16:
        case SCAR_ZARR_DT_U16:
        case SCAR_ZARR_DT_F16:  return (SCAR_M2E_U32)2u;
        case SCAR_ZARR_DT_I32:
        case SCAR_ZARR_DT_U32:
        case SCAR_ZARR_DT_F32:
        case SCAR_ZARR_DT_C64:  return (SCAR_M2E_U32)4u;
        case SCAR_ZARR_DT_I64:
        case SCAR_ZARR_DT_U64:
        case SCAR_ZARR_DT_F64:
        case SCAR_ZARR_DT_C128: return (SCAR_M2E_U32)8u;
        default:                return (SCAR_M2E_U32)0u;
    }
}

SCAR_M2E_FN int scar_core_zarr_dtype_is_int(SCAR_M2E_U32 dt) {
    return (dt <= (SCAR_M2E_U32)SCAR_ZARR_DT_U64) ? 1 : 0;
}

SCAR_M2E_FN int scar_core_zarr_dtype_is_complex(SCAR_M2E_U32 dt) {
    return (dt == (SCAR_M2E_U32)SCAR_ZARR_DT_C64 || dt == (SCAR_M2E_U32)SCAR_ZARR_DT_C128) ? 1 : 0;
}

/* Bit-exact IEEE-754 binary32 -> binary16 RNE conversion (returns low 16 bits in SCAR_M2E_U32) */
SCAR_M2E_FN SCAR_M2E_U32 scar_core_f32_to_f16_bits(float x) {
    SCAR_M2E_U32 bits = SCAR_M2E_F32_BITS(x);
    SCAR_M2E_U32 sign = (bits >> (SCAR_M2E_U32)16u) & (SCAR_M2E_U32)0x8000u;
    int exp           = (int)((bits >> (SCAR_M2E_U32)23u) & (SCAR_M2E_U32)0xFFu);
    SCAR_M2E_U32 mant = bits & (SCAR_M2E_U32)0x007FFFFFu;

    if (exp == 255) {
        if (mant == (SCAR_M2E_U32)0u) {
            return sign | (SCAR_M2E_U32)0x7C00u;
        }
        return sign | (SCAR_M2E_U32)0x7E00u | (mant >> (SCAR_M2E_U32)13u);
    }

    int h_exp = exp - 127 + 15;
    if (h_exp >= 31) {
        return sign | (SCAR_M2E_U32)0x7C00u;
    }
    if (h_exp <= 0) {
        if (h_exp < -10) {
            return sign;
        }
        SCAR_M2E_U32 sig      = mant | (SCAR_M2E_U32)0x00800000u;
        SCAR_M2E_U32 shift    = (SCAR_M2E_U32)(14 - h_exp);
        SCAR_M2E_U32 half_ulp = (SCAR_M2E_U32)1u << (shift - (SCAR_M2E_U32)1u);
        SCAR_M2E_U32 rem_mask = ((SCAR_M2E_U32)1u << shift) - (SCAR_M2E_U32)1u;
        SCAR_M2E_U32 rem      = sig & rem_mask;
        SCAR_M2E_U32 h_mant   = sig >> shift;
        if (rem > half_ulp || (rem == half_ulp && (h_mant & (SCAR_M2E_U32)1u) != (SCAR_M2E_U32)0u)) {
            ++h_mant;
        }
        return sign | h_mant;
    }

    SCAR_M2E_U32 rem    = mant & (SCAR_M2E_U32)0x1FFFu;
    SCAR_M2E_U32 h_mant = mant >> (SCAR_M2E_U32)13u;
    if (rem > (SCAR_M2E_U32)0x1000u ||
        (rem == (SCAR_M2E_U32)0x1000u && (h_mant & (SCAR_M2E_U32)1u) != (SCAR_M2E_U32)0u)) {
        ++h_mant;
        if (h_mant == (SCAR_M2E_U32)0x0400u) {
            h_mant = (SCAR_M2E_U32)0u;
            ++h_exp;
            if (h_exp >= 31) {
                return sign | (SCAR_M2E_U32)0x7C00u;
            }
        }
    }
    return sign | ((SCAR_M2E_U32)h_exp << (SCAR_M2E_U32)10u) | h_mant;
}

/* Bit-exact, 100% FTZ-immune IEEE-754 binary16 -> binary32 pure-integer converter
 * (shared across C11, C++20, NVIDIA CUDA & Apple Metal MSL; preserves subnormal fp16 [2^-24..2^-15] exactly) */
SCAR_M2E_FN float scar_core_f16_bits_to_f32(SCAR_M2E_U32 h_u32) {
    SCAR_M2E_U32 h    = h_u32 & (SCAR_M2E_U32)0xFFFFu;
    SCAR_M2E_U32 sign = (h & (SCAR_M2E_U32)0x8000u) << (SCAR_M2E_U32)16u;
    SCAR_M2E_U32 exp  = (h >> (SCAR_M2E_U32)10u) & (SCAR_M2E_U32)0x1Fu;
    SCAR_M2E_U32 mant = h & (SCAR_M2E_U32)0x03FFu;

    if (exp == (SCAR_M2E_U32)0u) {
        if (mant == (SCAR_M2E_U32)0u) {
            return SCAR_M2E_BITS_F32(sign);
        }
        int e = -14;
        while ((mant & (SCAR_M2E_U32)0x0400u) == (SCAR_M2E_U32)0u) {
            mant <<= (SCAR_M2E_U32)1u;
            --e;
        }
        mant &= (SCAR_M2E_U32)0x03FFu;
        return SCAR_M2E_BITS_F32(sign | ((SCAR_M2E_U32)(e + 127) << (SCAR_M2E_U32)23u) | (mant << (SCAR_M2E_U32)13u));
    }
    if (exp == (SCAR_M2E_U32)31u) {
        if (mant == (SCAR_M2E_U32)0u) {
            return SCAR_M2E_BITS_F32(sign | (SCAR_M2E_U32)0x7F800000u);
        }
        return SCAR_M2E_BITS_F32(sign | (SCAR_M2E_U32)SCAR_IEEE_F32_QNAN_BITS | (mant << (SCAR_M2E_U32)13u));
    }
    return SCAR_M2E_BITS_F32(sign | ((exp + (SCAR_M2E_U32)(127u - 15u)) << (SCAR_M2E_U32)23u) | (mant << (SCAR_M2E_U32)13u));
}

/* Single-source IEEE-754 binary16 finite non-zero predicate (shared across C11/C++20/CUDA/Metal MSL) */
SCAR_M2E_FN int scar_core_f16_is_finite_nonzero(SCAR_M2E_U32 h_u32) {
    SCAR_M2E_U32 h = h_u32 & (SCAR_M2E_U32)0xFFFFu;
    return ((h & (SCAR_M2E_U32)0x7C00u) != (SCAR_M2E_U32)0x7C00u) &&
           ((h & (SCAR_M2E_U32)0x7FFFu) != (SCAR_M2E_U32)0u);
}

/* Single-source finite FP16 block-mean quantizer (clamps +-SCAR_FP16_MAX_F32, flushes +-0/Inf/NaN -> 0) */
SCAR_M2E_FN SCAR_M2E_U32 scar_core_sci2d_quant_mean_f16_f32(float mu_f) {
    if (!scar_core_isfinite_f32(mu_f)) return (SCAR_M2E_U32)0u;
    if (mu_f > SCAR_FP16_MAX_F32) mu_f = SCAR_FP16_MAX_F32;
    else if (mu_f < -SCAR_FP16_MAX_F32) mu_f = -SCAR_FP16_MAX_F32;
    SCAR_M2E_U32 h = scar_core_f32_to_f16_bits(mu_f);
    return scar_core_f16_is_finite_nonzero(h) ? h : (SCAR_M2E_U32)0u;
}

/* Single-source global Q8 auto-gate for SC2DSCAR v2 BLOCK_MEAN_F16 (64-bit overflow-proof up to 2^32 blocks) */
SCAR_M2E_FN int scar_core_sci2d_blkmean_q8_gate_passes_u64(SCAR_M2E_U64 dc_q8_sum, SCAR_M2E_U64 act_blks) {
    return (act_blks > (SCAR_M2E_U64)0u) &&
           (dc_q8_sum * (SCAR_M2E_U64)SCAR_SCI2D_BLKMEAN_Q8_THR_DEN >
            act_blks  * (SCAR_M2E_U64)SCAR_SCI2D_BLKMEAN_Q8_THR_NUM);
}

/* Single-source per-block FP32 DC energy evaluator (Metal MSL): outputs Q8 [0..256] and returns 1 iff block DC > 15% */
SCAR_M2E_FN int scar_core_sci2d_blkmean_eval_dc_f32(
    float sum_v,
    float tot_e,
    SCAR_M2E_U32 cnt,
    SCAR_M2E_U32 mu_h,
    SCAR_M2E_THR_PTR(SCAR_M2E_U32) out_q8
) {
    SCAR_M2E_U32 q8 = (SCAR_M2E_U32)0u;
    int pass = 0;
    if (scar_core_f16_is_finite_nonzero(mu_h) && cnt > (SCAR_M2E_U32)0u &&
        tot_e > 0.0f && scar_core_isfinite_f32(tot_e) && scar_core_isfinite_f32(sum_v)) {
        float mu_q = scar_core_f16_bits_to_f32(mu_h);
        float dc_e = mu_q * (2.0f * sum_v - (float)cnt * mu_q);
        if (dc_e > 0.0f && scar_core_isfinite_f32(dc_e)) {
            float frac = dc_e / tot_e;
            if (frac > 1.0f) frac = 1.0f;
            if (frac < 0.0f) frac = 0.0f;
            q8 = (SCAR_M2E_U32)(frac * (float)SCAR_SCI2D_BLKMEAN_Q8_SCALE + 0.5f);
            if (frac * (float)SCAR_SCI2D_BLKMEAN_Q8_SCALE * (float)SCAR_SCI2D_BLKMEAN_Q8_THR_DEN >
                (float)SCAR_SCI2D_BLKMEAN_Q8_THR_NUM) {
                pass = 1;
            }
        }
    }
    *out_q8 = q8;
    return pass;
}

/* Bit-exact IEEE-754 binary64 bit pattern of ldexp((double)v, exp2_val) using pure 64-bit integer math.
 * When clamp_finite_overflow != 0, finite binary32 values overflowing binary64 clamp to +-DBL_MAX
 * (exact match to scar_ldexp_f32_to_f64_finite_safe). Handles +-0.0, subnormals down to 2^-1074
 * (with RNE rounding), normal values, +-Inf, and quiet NaN payloads identically on C11/CUDA/Metal MSL. */
SCAR_M2E_FN SCAR_M2E_U64 scar_core_f32_ldexp_to_f64_bits(float v, int exp2_val, int clamp_finite_overflow) {
    SCAR_M2E_U32 bits   = SCAR_M2E_F32_BITS(v);
    SCAR_M2E_U64 sign64 = ((SCAR_M2E_U64)(bits & (SCAR_M2E_U32)0x80000000u)) << (SCAR_M2E_U64)32u;
    SCAR_M2E_U32 exp32  = (bits >> (SCAR_M2E_U32)23u) & (SCAR_M2E_U32)0xFFu;
    SCAR_M2E_U32 mant32 = bits & (SCAR_M2E_U32)0x007FFFFFu;

    if (exp32 == (SCAR_M2E_U32)0xFFu) {
        if (mant32 == (SCAR_M2E_U32)0u) {
            return sign64 | (SCAR_M2E_U64)0x7FF0000000000000ULL;
        }
        return sign64 | (SCAR_M2E_U64)0x7FF8000000000000ULL | (((SCAR_M2E_U64)mant32) << (SCAR_M2E_U64)29u);
    }
    if (exp32 == (SCAR_M2E_U32)0u && mant32 == (SCAR_M2E_U32)0u) {
        return sign64;
    }

    int unbiased_e;
    if (exp32 == (SCAR_M2E_U32)0u) {
        unbiased_e = -126;
        while ((mant32 & (SCAR_M2E_U32)0x00800000u) == (SCAR_M2E_U32)0u) {
            mant32 <<= (SCAR_M2E_U32)1u;
            --unbiased_e;
        }
        mant32 &= (SCAR_M2E_U32)0x007FFFFFu;
    } else {
        unbiased_e = (int)exp32 - 127;
    }

    if (exp2_val > 4096)  exp2_val = 4096;
    if (exp2_val < -4096) exp2_val = -4096;
    int e64 = unbiased_e + exp2_val + 1023;
    if (e64 >= 2047) {
        return sign64 | (clamp_finite_overflow != 0
            ? (SCAR_M2E_U64)0x7FEFFFFFFFFFFFFFULL
            : (SCAR_M2E_U64)0x7FF0000000000000ULL);
    }
    if (e64 >= 1) {
        return sign64 | (((SCAR_M2E_U64)(SCAR_M2E_U32)e64) << (SCAR_M2E_U64)52u) |
               (((SCAR_M2E_U64)mant32) << (SCAR_M2E_U64)29u);
    }

    int shift = 1 - e64;
    if (shift >= 54) {
        return sign64;
    }
    SCAR_M2E_U64 sig = ((SCAR_M2E_U64)1ULL << (SCAR_M2E_U64)52u) |
                       (((SCAR_M2E_U64)mant32) << (SCAR_M2E_U64)29u);
    return sign64 | scar_core_shr_rne_u64(sig, (SCAR_M2E_U32)shift);
}

/* Bit-exact 0-ULP RNE integer/bool modular predictor for SZR6 v2 (exact match to
 * scar_f64_to_u64_modular_pred(ldexp((double)v, exp2_val), dtype) across C11/CUDA/Metal MSL). */
SCAR_M2E_FN SCAR_M2E_U64 scar_core_f32_exp2_to_u64_modular_pred(float v, int exp2_val, SCAR_M2E_U32 dtype_code) {
    if (!scar_core_isfinite_f32(v)) return (SCAR_M2E_U64)0ULL;
    SCAR_M2E_U64 bits64 = scar_core_f32_ldexp_to_f64_bits(v, exp2_val, 0);
    SCAR_M2E_U32 exp64  = (SCAR_M2E_U32)((bits64 >> (SCAR_M2E_U64)52u) & (SCAR_M2E_U64)0x7FFULL);
    if (exp64 == (SCAR_M2E_U32)0x7FFu) return (SCAR_M2E_U64)0ULL;

    int neg = ((bits64 >> (SCAR_M2E_U64)63u) != (SCAR_M2E_U64)0ULL) ? 1 : 0;
    SCAR_M2E_U64 mant52 = bits64 & (SCAR_M2E_U64)0x000FFFFFFFFFFFFFULL;
    int over64 = 0;
    SCAR_M2E_U64 mag = (SCAR_M2E_U64)0ULL;

    if (exp64 == (SCAR_M2E_U32)0u) {
        mag = (SCAR_M2E_U64)0ULL;
    } else {
        int ue = (int)exp64 - 1023;
        if (ue < -1) {
            mag = (SCAR_M2E_U64)0ULL;
        } else if (ue == -1) {
            /* |x| in [0.5, 1.0): exact 0.5 rounds to even 0; strictly > 0.5 rounds to 1 */
            mag = (mant52 != (SCAR_M2E_U64)0ULL) ? (SCAR_M2E_U64)1ULL : (SCAR_M2E_U64)0ULL;
        } else if (ue <= 51) {
            SCAR_M2E_U64 sig = ((SCAR_M2E_U64)1ULL << (SCAR_M2E_U64)52u) | mant52;
            mag = scar_core_shr_rne_u64(sig, (SCAR_M2E_U32)(52 - ue));
        } else if (ue <= 63) {
            SCAR_M2E_U64 sig = ((SCAR_M2E_U64)1ULL << (SCAR_M2E_U64)52u) | mant52;
            mag = sig << (SCAR_M2E_U32)(ue - 52);
        } else {
            over64 = 1;
        }
    }

    switch (dtype_code) {
        case SCAR_ZARR_DT_BOOL:
            return (!neg && (over64 != 0 || mag >= (SCAR_M2E_U64)1ULL)) ? (SCAR_M2E_U64)1ULL : (SCAR_M2E_U64)0ULL;
        case SCAR_ZARR_DT_I8:
            if (neg) {
                SCAR_M2E_U64 m = (over64 != 0 || mag > (SCAR_M2E_U64)128ULL) ? (SCAR_M2E_U64)128ULL : mag;
                return (SCAR_M2E_U64)0ULL - m;
            }
            return (over64 != 0 || mag > (SCAR_M2E_U64)127ULL) ? (SCAR_M2E_U64)127ULL : mag;
        case SCAR_ZARR_DT_U8:
            if (neg) return (SCAR_M2E_U64)0ULL;
            return (over64 != 0 || mag > (SCAR_M2E_U64)255ULL) ? (SCAR_M2E_U64)255ULL : mag;
        case SCAR_ZARR_DT_I16:
            if (neg) {
                SCAR_M2E_U64 m = (over64 != 0 || mag > (SCAR_M2E_U64)32768ULL) ? (SCAR_M2E_U64)32768ULL : mag;
                return (SCAR_M2E_U64)0ULL - m;
            }
            return (over64 != 0 || mag > (SCAR_M2E_U64)32767ULL) ? (SCAR_M2E_U64)32767ULL : mag;
        case SCAR_ZARR_DT_U16:
            if (neg) return (SCAR_M2E_U64)0ULL;
            return (over64 != 0 || mag > (SCAR_M2E_U64)65535ULL) ? (SCAR_M2E_U64)65535ULL : mag;
        case SCAR_ZARR_DT_I32:
            if (neg) {
                SCAR_M2E_U64 m = (over64 != 0 || mag > (SCAR_M2E_U64)2147483648ULL) ? (SCAR_M2E_U64)2147483648ULL : mag;
                return (SCAR_M2E_U64)0ULL - m;
            }
            return (over64 != 0 || mag > (SCAR_M2E_U64)2147483647ULL) ? (SCAR_M2E_U64)2147483647ULL : mag;
        case SCAR_ZARR_DT_U32:
            if (neg) return (SCAR_M2E_U64)0ULL;
            return (over64 != 0 || mag > (SCAR_M2E_U64)4294967295ULL) ? (SCAR_M2E_U64)4294967295ULL : mag;
        case SCAR_ZARR_DT_I64:
            if (neg) {
                SCAR_M2E_U64 m = (over64 != 0 || mag >= (SCAR_M2E_U64)0x8000000000000000ULL)
                    ? (SCAR_M2E_U64)0x8000000000000000ULL
                    : mag;
                return (SCAR_M2E_U64)0ULL - m;
            }
            return (over64 != 0 || mag >= (SCAR_M2E_U64)0x8000000000000000ULL)
                ? (SCAR_M2E_U64)0x7FFFFFFFFFFFFFFFULL
                : mag;
        case SCAR_ZARR_DT_U64:
            if (neg) return (SCAR_M2E_U64)0ULL;
            return (over64 != 0) ? (SCAR_M2E_U64)0xFFFFFFFFFFFFFFFFULL : mag;
        default:
            return (SCAR_M2E_U64)0ULL;
    }
}

/* Single-source IEEE-754 total-order uint32 bijection for FTZ-immune GPU bitonic median infill (C99, CUDA & MSL) */
SCAR_M2E_FN SCAR_M2E_U32 scar_core_f32_bits_to_total_order(SCAR_M2E_U32 b) {
    return ((b & (SCAR_M2E_U32)0x80000000u) != (SCAR_M2E_U32)0u) ? (~b) : (b ^ (SCAR_M2E_U32)0x80000000u);
}

SCAR_M2E_FN SCAR_M2E_U32 scar_core_total_order_to_f32_bits(SCAR_M2E_U32 k) {
    return ((k & (SCAR_M2E_U32)0x80000000u) != (SCAR_M2E_U32)0u) ? (k ^ (SCAR_M2E_U32)0x80000000u) : (~k);
}
