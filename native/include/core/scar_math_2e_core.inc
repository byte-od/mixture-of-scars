/*
 * native/include/scar_math_2e_core.inc
 *
 * Canonical Single-Source IEEE-754 Bit-Exact Sterbenz-Dekker 2^E Core,
 * C^1 Spherical Cap Resonance, and Non-Vacuum Token-to-Byte Mapping
 * shared identically across C99/C11, C++20, NVIDIA CUDA (scar_math_2e.h),
 * and Apple Metal Shading Language (src/metal/scar_metal_common.metal.inc).
 *
 * Required caller macros before #include "scar_math_2e_core.inc":
 *   SCAR_M2E_FN          : function qualifier (SCAR_HD or inline)
 *   SCAR_M2E_U32         : 32-bit unsigned integer type (uint32_t or uint)
 *   SCAR_M2E_U64         : 64-bit unsigned integer type (uint64_t or ulong)
 *   SCAR_M2E_I64         : 64-bit signed integer type (int64_t or long)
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

/* Canonical single-source build gate for legacy v1 compatibility paths (0 = default v2/v3, 1 = legacy v1). */
#ifndef SCAR_ENABLE_V1
#define SCAR_ENABLE_V1                        0
#endif
#if (SCAR_ENABLE_V1 != 0) && (SCAR_ENABLE_V1 != 1)
#error "SCAR_ENABLE_V1 must be 0 or 1"
#endif
SCAR_M2E_FN int scar_core_v1_enabled(void) {
    return (SCAR_ENABLE_V1 != 0) ? 1 : 0;
}

/* Canonical .uscar v2 binary ABI header offsets, flags & rotation cap (verified via compile-time offsetof asserts in scar_api.h) */
#ifndef SCAR_USCAR_HDR_DIR_OFFSET_BYTE
#define SCAR_USCAR_HDR_DIR_OFFSET_BYTE        40u
#define SCAR_USCAR_HDR_META_OFFSET_BYTE       48u
#define SCAR_USCAR_FLAG_WIPED_0X00            0x80u
#define SCAR_USCAR_SROT_CAP                   4096u
#endif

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
#define SCAR_FP16_NORM_MIN_BITS               0x0400u /* Minimum positive normal IEEE-754 binary16 (2^-14) */
#define SCAR_FP16_ONE_BITS                    0x3C00u
#define SCAR_FP16_MAX_LT2_BITS                0x3FFFu
#define SCAR_FP16_TWO_BITS                    0x4000u
#define SCAR_FP16_EXP_MASK                    0x7C00u
#define SCAR_FP16_SIGN_MASK                   0x8000u
#define SCAR_FP16_ABS_MASK                    0x7FFFu
#define SCAR_FP16_POS_MAX_BITS                0x7BFFu
#define SCAR_FP16_NEG_MAX_BITS                0xFBFFu
#endif
#ifndef SCAR_SCI2D_CODEC_D4_VQ4
#define SCAR_SCI2D_CODEC_D4_VQ4               0u
#define SCAR_SCI2D_CODEC_GOSSET_E8            1u
#define SCAR_SCI2D_CODEC_INT4_BLK64           2u
#define SCAR_SCI2D_CODEC_TWISTED_DUAL_E8      3u /* 16 B/blk64 codes [c1[8],c2[8]] + 2 B FP16 scale = 18 B (2.25 bpw) */
#define SCAR_SCI2D_CODEC_RACE4_TWISTED_E8     4u /* 16 B/blk64 codes + 2 B shells_offset rot_sel_u16 + 2 B scale = 20 B (2.50 bpw, 16B/4B-aligned) */
#define SCAR_SCI2D_CODEC_TWISTED_TRIPLE_E8    5u /* 24 B/blk64 codes [c1[8],c2[8],c3[8]] + 2 B FP16 scale = 26 B (3.25 bpw) */
#define SCAR_SCI2D_CODEC_JOINT_RACE4_E8       6u /* 16 B/blk64 codes [c1[8],c2[8]] + 2 B shells_offset rot_sel_u16 + 2 B scale (4 co-rotated planes (I,Q0)..(Q2,Q3)) */
#define SCAR_SCI2D_CODEC_E8H_12B              7u /* 12 B/blk64 split-planar [oi[8],h4_pack[4]] + 2 B scale (Construction-A [8,4,4] E8H, 1.531 bpw w/ TILE512) */
#define SCAR_SCI2D_CODEC_HOLO4_E8H_14B        8u /* 12 B/blk64 [oi[8],h4_pack[4]] + 2 B shells_offset rot_sel_u16 + 2 B scale (4 orientations I,Q0..Q2, 1.781 bpw w/ TILE512) */
#define SCAR_SCI2D_CODEC_E8H_14B_PURE         9u /* 12 B/blk64 [oi_lo8[8],h4_pack[4]] + 2 B shells_offset oi_hi2_u16 + 2 B scale (1019 S8-isotropic odd orbits, FWHT_WIDE mandatory, 1.781 bpw w/ TILE512) */
#define SCAR_E8H10_MAX_ORBIT                  1019u /* Max valid 10-bit S8-isotropic odd orbit index (oi=0 vacuum, 1..1019 active, 1020..1023 forbidden) */
#define SCAR_E8H10_LUT_LEN                    1024u /* 1024 x uint16_t = 2048 B canonical E8H-10b orbit table (0 extra SRAM in 2 KiB E8 LUT SMEM) */
#define SCAR_E8H_PACKED_C4_BYTE_OFF           (SCAR_E8H10_LUT_LEN * 2u) /* 2048 B (2 KiB-aligned): start of pre-decoded int8[8] (uint2) 2*E8H table */
#define SCAR_E8H_PACKED_METAL_LUT_BYTES       (SCAR_E8H_PACKED_C4_BYTE_OFF + (SCAR_E8H10_LUT_LEN + 256u) * 8u) /* 12288 B (12 KiB; 8 KiB active table fits M2 L1D!) */
#define SCAR_TWISTED_E8_RHO1_F32              0.5625f /* Exact dyadic 9/16 (2^-1 + 2^-4) for Leaf-2 twisted residual */
#define SCAR_TWISTED_E8_RHO2_F32              0.3125f /* Exact dyadic 5/16 (2^-2 + 2^-4) for Leaf-3 twisted residual */
#define SCAR_TWISTED_E8_NUM_ORIENTS           4u      /* Discrete orientation choices m in {0..3} for RACE4 / JOINT_RACE4 / HOLO4_E8H */
#define SCAR_TWISTED_E8_MAX_EXTRA_PLANES      4u      /* Max unscaled orthogonal Q_m^T x planes ({Q_0..Q_3}, shared by all Twisted-E8 & HOLO4_E8H) */
#define SCAR_TWISTED_E8_XROT_TOTAL_PLANES     (1u + SCAR_TWISTED_E8_MAX_EXTRA_PLANES) /* 1 base + 4 rotated planes = 5 */
#define SCAR_SCI2D_G0_SCALE_SENTINEL          (-1.0f)
#define SCAR_SCI2D_G0_SCALE_F16_SENTINEL      0xBC00u /* -1.0 in IEEE-754 binary16 */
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
#define SCAR_SCI2D_SUBFLAG_FP16_SCALES        0x0400u /* Block-64 scales stored as uint16_t binary16 (2 B/blk) */
#define SCAR_SCI2D_SUBFLAG_E8_MULTISHELL      0x0800u /* E8 2-bit radial shells co-located at codes_offset + align64 */
#define SCAR_SCI2D_SUBFLAG_INT4_SCAR          0x1000u /* INT4-B64 symmetric scars + co-located FP16 scales in TA/TB */
#define SCAR_SCI2D_SUBFLAG_FWHT_WIDE          0x2000u /* Wide FWHT-1024 (cols%1024==0) or FWHT-512 (cols%512==0) */
#define SCAR_SCI2D_SUBFLAG_COL_SPIKE_FP16     0x4000u /* Exact sparse FP16 columns (mutually exclusive with ROW_SPIKE_CSR) */
#define SCAR_SCI2D_SUBFLAG_SCALE_TILE512      0x8000u /* 1 FP16 scale per 512-col tile (8 Block-64s -> blk >> 3; requires FP16_SCALES & cols%512==0) */
#define SCAR_SCI2D_SUBFLAG_LEGACY_MASK        0x03FFu /* Subflags supported by legacy scientific GPU decode/gather */
#define SCAR_SCI2D_SUBFLAG_KNOWN_MASK         0xFFFFu
#define SCAR_SCI2D_SUBFLAG_GEMV_SUPPORTED_MASK 0xFC86u /* BILATERAL_DEQ|PER_RANK_GAMMA|BIORTH_DUAL|FP16_SCALES|E8_MULTISHELL|INT4_SCAR|FWHT_WIDE|COL_SPIKE_FP16|SCALE_TILE512 */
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
#define SCAR_E8_MS_PACK_SHELL1_U16            0x5555u /* 8x Shell-1 (0.8125f) packed per Block-64 */
#define SCAR_E8_MS_L8_DITHER_MAX_F32          0.08f   /* Strictly < 0.15625f Shell-0 half-width (zero L8 thrashing) */
#define SCAR_E8_MS_RADIAL_RMS_CEIL            1.80    /* Above outer Shell-3 (1.625): compressive safeguard ceiling */
#define SCAR_E8_MS_RADIAL_RMS_TARGET          1.50    /* Compressive safeguard target (preserves Shell-2/3 dynamic range) */
/* Wave 6A (V1.2): Kurtosis-gated Lloyd-Max dyadic shells (exact binary16/32; activated ONLY when
 * post-FWHT block kurtosis k4 <= 3.2 and low-energy fraction p_low < 0.02 — zero regression on tails). */
#define SCAR_E8_MS_LM_SHELL0_F32              0.5625f
#define SCAR_E8_MS_LM_SHELL1_F32              0.8125f
#define SCAR_E8_MS_LM_SHELL2_F32              1.0625f
#define SCAR_E8_MS_LM_SHELL3_F32              1.4375f
#define SCAR_E8_MS_GATE_KURT_MAX_F32          3.2f
#define SCAR_E8_MS_GATE_PLOW_MAX_F32          0.02f
#define SCAR_E8_MS_GATE_LOW_RMS_FRAC_F32      0.30f
#define SCAR_D4_CANON_INV_SQRT2_F32           0.7071067811865475f
#define SCAR_D4_CANON_SQRT2_F32               1.4142135623730951f
#define SCAR_SCI2D_IMP_DEFAULT_ALPHA_F32      0.75f
#define SCAR_SCI2D_IMP_ALPHA_MAX_F32          2.0f
#define SCAR_SCI2D_IMP_MIN_POS_F32            1.0e-12f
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
#define SCAR_METAL_GEMM_MAX_O_TILES           65535u
#define SCAR_METAL_MAX_MODEL_DIM              2048u
#define SCAR_GEMM_PRE_FLAG_ROW_ZERO           0x0001u
#define SCAR_GEMM_PRE_FLAG_NEED_2E            0x0002u
#define SCAR_GEMM_2E_DEADBAND_LO_BITS         0x3F000000u /* 0.5f exact IEEE-754 */
#define SCAR_GEMM_2E_DEADBAND_HI_BITS         0x3F800000u /* 1.0f exact IEEE-754 */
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
#define SCAR_MH_HEAD_DIM                      64u
#define SCAR_MH_STAGE_RES_SCALE_F32           0.5f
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
#define SCAR_BIORTH_SAL_DECAY_F32             0.995f
#define SCAR_GOLDEN_SLICE_ROWS                8u
#define SCAR_GOLDEN_GRAD_CLAMP_F32            10.0f
#define SCAR_BEHRENS_RANK                     8u
#define SCAR_BEHRENS_TOTAL_ROWS               16u
#define SCAR_BEHRENS_INIT_DAMP_F32            0.15f
#define SCAR_BEHRENS_GRAD_CLAMP_F32           10.0f
#define SCAR_TRICOMPASS_BUS_MIX_F32           0.20f
#define SCAR_CTRL_PROMPT_START_U8             0x02u
#define SCAR_CTRL_PROMPT_END_U8               0x03u
#define SCAR_CTRL_DOC_END_U8                  0x04u
#define SCAR_STATE_UNIT_N2_MIN_F32            0.25f
#define SCAR_STATE_UNIT_N2_MAX_F32            4.0f
#define SCAR_STATE_UNIT_AMAX_LO_F32           1e-4f
#define SCAR_STATE_UNIT_AMAX_HI_F32           2.0f
#define SCAR_STATE_UNIT_N2_FALLBACK_EPS_F32   1e-24f
#define SCAR_SAT_FP32_AMAX_FALLBACK_F32       1.0e15f
#define SCAR_PROPER_TIME_CLAMP_F32            1.0e6f
#define SCAR_PROPER_TIME_BASE_F32             1000.0f
#define SCAR_PROPER_TIME_BLOCK_DIM            64u
#define SCAR_USCAR_TOP_M_MAX                  6u
#define SCAR_USCAR_DEFAULT_TOP_M              2u
#define SCAR_USCAR_CTRL_HIT_IDX               SCAR_USCAR_TOP_M_MAX
#define SCAR_USCAR_CTRL_WORDS                 (SCAR_USCAR_TOP_M_MAX + 1u)
#define SCAR_USCAR_BKT_TSALLIS_BETA_F32       8.0f
#define SCAR_USCAR_THETA_SPLIT_MIN_F32        0.45f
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
#define SCAR_CAYLEY_R_TILE_MAX                24
#define SCAR_CAYLEY_R_TILE_TRI                ((SCAR_CAYLEY_R_TILE_MAX * (SCAR_CAYLEY_R_TILE_MAX + 1)) / 2)
#define SCAR_CAYLEY_FLOW_DT                   0.35f
#define SCAR_CAYLEY_STRANG_MAX_DT_F32         0.50f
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
#define SCAR_MOS_EXEC_FLAG_ENABLED            0x01u
#define SCAR_MOS_EXEC_FLAG_DUAL_CONE          0x02u
#define SCAR_MOS_DUAL_CONE_EPS_F32            0.0000152587890625f /* exact 2^-16 */
/* Semi-bent + odd-weight cubic Boolean mask on F2^5: f(p) = b0*b1 ^ b2*b3 ^ b4*(b0^b2) ^ (p==0).
 * Breaks H_32 <-> I_32 commutation in R_mix = H_64 * J_signed * H_64 so all 32/32 pairs mix densely
 * (max_entry=0.3125, L1=4.75) while preserving exact R^T = -R, R^2 = -I, R^T R = I! */
#define SCAR_MOS_RMIX_PAIR_SIGN_MASK_U32      0x22D27889u

#define SCAR_P3D_NUM_ANCHORS                  16u
#define SCAR_P3D_HARMONIC_BANDS               15u
#define SCAR_CAP_RES_DENOM_MIN_F32            1e-6f
#define SCAR_P3D_CAP_TEMP                     6.0f
#define SCAR_P3D_OT_TEMP_F32                  4.0f /* 1 / eps_OT with eps_OT = 0.25 (V2.3 smooth Tsallis-1.5 OT) */
#define SCAR_P3D_POLAR_R_MIN_F32              0.50f
#define SCAR_P3D_POLAR_R_MAX_F32              1.25f
#define SCAR_P3D_ANTIPODAL_COS_HI_F32         (-0.90f)
#define SCAR_P3D_ANTIPODAL_WIDTH_F32          0.10f
#define SCAR_P3D_ANTIPODAL_TWIST_F32          0.08f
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

/* Single-source IEEE-754 normal-range scalar guard: |x| in {+-0.0f} U [2^-40, 2^40].
 * Rejects subnormals, +-Inf, qNaN and sNaN purely on integer magnitude bits (zero FP ops).
 * Note: returns 1 for +-0.0f (does NOT guarantee x != 0 before division or sign-sensitive ops). */
#define SCAR_FAST_NORM_ABS_LO_BITS 0x2B800000u /* 2^-40 */
#define SCAR_FAST_NORM_ABS_HI_BITS 0x53800000u /* 2^+40 */
SCAR_M2E_FN int scar_core_f32_is_fast_normal(float x) {
    SCAR_M2E_U32 ax = SCAR_M2E_F32_BITS(x) & (SCAR_M2E_U32)0x7FFFFFFFu;
    return (ax == (SCAR_M2E_U32)0u ||
            (ax >= (SCAR_M2E_U32)SCAR_FAST_NORM_ABS_LO_BITS &&
             ax <= (SCAR_M2E_U32)SCAR_FAST_NORM_ABS_HI_BITS)) ? 1 : 0;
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

SCAR_M2E_FN SCAR_M2E_U32 scar_core_clz64(SCAR_M2E_U64 x) {
    SCAR_M2E_U32 hi = (SCAR_M2E_U32)(x >> (SCAR_M2E_U32)32u);
    return (hi != (SCAR_M2E_U32)0u)
        ? scar_core_clz32(hi)
        : ((SCAR_M2E_U32)32u + scar_core_clz32((SCAR_M2E_U32)(x & (SCAR_M2E_U64)0xFFFFFFFFULL)));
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

/* Single-source SCache Chunkwise WY multi-timescale gamma_i(g) [0.5, 1.0], Multi-Head Block-Diagonal
 * (H = db/64, d_sub = d_k_head = 64, log-spaced tau_h in [4..8192] indexed by h & 15), write beta,
 * bus channel, Ring write gate, interleaved memory stage placement & ProperTime */
SCAR_M2E_FN int scar_core_mh_geometry_valid(SCAR_M2E_U32 db, SCAR_M2E_U32 dk, SCAR_M2E_U32 G) {
    return (db >= (SCAR_M2E_U32)SCAR_MH_HEAD_DIM &&
            (db & ((SCAR_M2E_U32)SCAR_MH_HEAD_DIM - (SCAR_M2E_U32)1u)) == (SCAR_M2E_U32)0u &&
            dk == db &&
            G == (db >> (SCAR_M2E_U32)6u)) ? 1 : 0;
}

SCAR_M2E_FN SCAR_M2E_U32 scar_core_wy_head_key_dim(SCAR_M2E_U32 dk, int is_mh) {
    return (is_mh != 0) ? (SCAR_M2E_U32)SCAR_MH_HEAD_DIM : dk;
}

SCAR_M2E_FN SCAR_M2E_U32 scar_core_wy_head_key_off(SCAR_M2E_U32 g, int is_mh) {
    return (is_mh != 0) ? (g * (SCAR_M2E_U32)SCAR_MH_HEAD_DIM) : (SCAR_M2E_U32)0u;
}

/* Compile-time 16-entry log-spaced Multi-Head WY decay slope LUT: slope[i] = 0.25 * 2^(-11*i/15), tau in [4..8192].
 * Indexed by (g & 15u) so 7-axis isometric width expansion H: 16 -> 24 -> 32 is 0-ULP invariant! */
SCAR_M2E_FN float scar_core_wy_mh_decay_slope_f32(SCAR_M2E_U32 g) {
    switch (g & (SCAR_M2E_U32)15u) {
        case 0u:  return 0.25000000f;
        case 1u:  return 0.15035494f;
        case 2u:  return 0.09042646f;
        case 3u:  return 0.05438411f;
        case 4u:  return 0.03270768f;
        case 5u:  return 0.01967105f;
        case 6u:  return 0.01183056f;
        case 7u:  return 0.00711513f;
        case 8u:  return 0.00427918f;
        case 9u:  return 0.00257358f;
        case 10u: return 0.00154780f;
        case 11u: return 0.00093088f;
        case 12u: return 0.00055985f;
        case 13u: return 0.00033671f;
        case 14u: return 0.00020250f;
        default:  return 0.0001220703125f;
    }
}

SCAR_M2E_FN float scar_core_wy_decay_slope_g_f32(SCAR_M2E_U32 g, SCAR_M2E_U32 G) {
    if (G <= (SCAR_M2E_U32)1u || g == (SCAR_M2E_U32)0u) return SCAR_WY_DECAY_SLOPE_F32;
    SCAR_M2E_U32 sh = (g < (SCAR_M2E_U32)4u) ? g : (SCAR_M2E_U32)4u;
    float scale = 1.0f / (float)((SCAR_M2E_U32)1u << (sh * (SCAR_M2E_U32)2u));
    return SCAR_WY_DECAY_SLOPE_F32 * scale;
}

SCAR_M2E_FN float scar_core_wy_decay_slope_ex_f32(SCAR_M2E_U32 g, SCAR_M2E_U32 G, int is_mh) {
    return (is_mh != 0) ? scar_core_wy_mh_decay_slope_f32(g) : scar_core_wy_decay_slope_g_f32(g, G);
}

SCAR_M2E_FN float scar_core_wy_gamma_ex_f32(float beta, SCAR_M2E_U32 g, SCAR_M2E_U32 G, int is_mh) {
    float slope = scar_core_wy_decay_slope_ex_f32(g, G, is_mh);
    float gm = 1.0f - slope * scar_core_sanitize_f32(beta);
    if (gm < SCAR_WY_GAMMA_MIN_F32) return SCAR_WY_GAMMA_MIN_F32;
    if (gm > SCAR_WY_GAMMA_MAX_F32) return SCAR_WY_GAMMA_MAX_F32;
    return gm;
}

SCAR_M2E_FN float scar_core_wy_gamma_g_f32(float beta, SCAR_M2E_U32 g, SCAR_M2E_U32 G) {
    return scar_core_wy_gamma_ex_f32(beta, g, G, 0);
}

SCAR_M2E_FN float scar_core_wy_gamma_f32(float beta) {
    return scar_core_wy_gamma_g_f32(beta, (SCAR_M2E_U32)0u, (SCAR_M2E_U32)1u);
}

SCAR_M2E_FN float scar_core_rrr_energy_denom_ex_f32(
    SCAR_M2E_U32 G,
    SCAR_M2E_U32 d_sub,
    SCAR_M2E_U32 dk,
    int is_mh
) {
    SCAR_M2E_U32 min_d = (d_sub < dk) ? d_sub : dk;
    if (min_d == (SCAR_M2E_U32)0u) min_d = (SCAR_M2E_U32)1u;
    if (min_d > (SCAR_M2E_U32)4u) min_d = (SCAR_M2E_U32)4u;
    /* In MH mode, v is globally saturated (||v||_2^2 < 1 across all H heads), so total ||W_fast||_F^2
     * is H-invariant (not O(H)); keep denom O(1) in H so RRR scales identically from H=2 to H=32. */
    SCAR_M2E_U32 g_eff = (is_mh != 0)
        ? (SCAR_M2E_U32)1u
        : ((G > (SCAR_M2E_U32)0u) ? G : (SCAR_M2E_U32)1u);
    return (float)g_eff * (float)min_d;
}

SCAR_M2E_FN float scar_core_rrr_energy_denom_f32(SCAR_M2E_U32 G, SCAR_M2E_U32 d_sub, SCAR_M2E_U32 dk) {
    return scar_core_rrr_energy_denom_ex_f32(G, d_sub, dk, 0);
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

SCAR_M2E_FN SCAR_M2E_U32 scar_core_wy_bus_channel_ex(
    SCAR_M2E_U32 db,
    SCAR_M2E_U32 G,
    SCAR_M2E_U32 d_sub,
    SCAR_M2E_U32 g,
    SCAR_M2E_U32 s,
    int is_mh
) {
    return (is_mh != 0) ? (g * d_sub + s) : scar_core_wy_bus_channel(db, G, d_sub, g, s);
}

/* Single-source SlidingRing write gate: MH decouples SlidingRing writes from Gate G0 s1_g0_theta */
SCAR_M2E_FN int scar_core_ring_should_write_f32(float surp, float s1_g0_theta, int is_mh) {
    return (is_mh != 0) ? 1 : ((scar_core_sanitize_f32(surp) >= s1_g0_theta) ? 1 : 0);
}

/* Single-source T=0 interleaved inner MH-WY stage placement: m_l = (l * M) / L_mem for l = 1 .. L_mem - 1 */
SCAR_M2E_FN int scar_core_cycle_has_interleaved_mem(
    SCAR_M2E_U32 m,
    SCAR_M2E_U32 num_cycles,
    SCAR_M2E_U32 num_mem_stages
) {
    if (num_mem_stages <= (SCAR_M2E_U32)1u || num_cycles <= (SCAR_M2E_U32)1u ||
        num_mem_stages > num_cycles || m == (SCAR_M2E_U32)0u || m >= num_cycles) {
        return 0;
    }
    for (SCAR_M2E_U32 l = (SCAR_M2E_U32)1u; l < num_mem_stages; ++l) {
        SCAR_M2E_U32 m_l = (l * num_cycles) / num_mem_stages;
        if (m_l == m) return 1;
    }
    return 0;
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

/* Single-source FTZ-immune multiplicative salience decay (sanitized, decay capped <= 1.0, flushes < 1e-30 to 0). */
SCAR_M2E_FN float scar_core_decay_salience_f32(float raw_sal, float decay) {
    if (!scar_core_isfinite_f32(raw_sal) || !(raw_sal > 0.0f)) return 0.0f;
    if (!scar_core_isfinite_f32(decay) || !(decay > 0.0f)) return 0.0f;
    float d_eff = (decay > 1.0f) ? 1.0f : decay;
    float ns = raw_sal * d_eff;
    return (ns < 1.0e-30f) ? 0.0f : ns;
}

/* Single-source FTZ-immune multiplicative salience decay for BiorthogonalDualWheel (prevents slot freeze) */
SCAR_M2E_FN float scar_core_biorth_decay_salience_f32(float raw_sal) {
    return scar_core_decay_salience_f32(raw_sal, SCAR_BIORTH_SAL_DECAY_F32);
}

SCAR_M2E_FN float scar_core_clamp_proper_time_f32(float pt) {
    float s = scar_core_sanitize_f32(pt);
    if (s < -SCAR_PROPER_TIME_CLAMP_F32) return -SCAR_PROPER_TIME_CLAMP_F32;
    if (s >  SCAR_PROPER_TIME_CLAMP_F32) return  SCAR_PROPER_TIME_CLAMP_F32;
    return s;
}

SCAR_M2E_FN float scar_core_so2_inv_freq_base_f32(SCAR_M2E_U32 k, SCAR_M2E_U32 block_dim, float base_freq) {
    float bd = (block_dim >= (SCAR_M2E_U32)2u) ? (float)block_dim : 2.0f;
    float bf = (scar_core_isfinite_f32(base_freq) && base_freq >= 1.0f) ? base_freq : SCAR_PROPER_TIME_BASE_F32;
    return SCAR_M2E_POWF(bf, (-2.0f * (float)k) / bd);
}

SCAR_M2E_FN float scar_core_proper_time_inv_freq_f32(SCAR_M2E_U32 k, SCAR_M2E_U32 block_dim) {
    return scar_core_so2_inv_freq_base_f32(k, block_dim, SCAR_PROPER_TIME_BASE_F32);
}

/* Exact FP32 double-float (48-bit) Knuth-TwoSum Cody-Waite 2*pi range-reduced SO(2) phase angle in [-pi, pi]
 * for any uint32 step_u32 in [0..UINT32_MAX] and any inv_freq (accurate to < 1e-6 rad under -ffp-contract=off). */
SCAR_M2E_FN float scar_core_so2_angle_u32_f32(SCAR_M2E_U32 step_u32, int neg_sign, float inv_freq) {
    float ifq = scar_core_sanitize_f32(inv_freq);
    if (step_u32 == (SCAR_M2E_U32)0u || ifq == 0.0f) return 0.0f;
    /* Exact 8-bit mantissa decomposition of 2*pi: with |ifq| <= pi, |q| <= 256 (9 bits) => q*c0, q*c1, q*c2 are 0-ULP exact! */
    const float c0         = 6.28125f;                /* 0x1.92p+2  */
    const float c1         = 0.00193023681640625f;    /* 0x1.fap-10 */
    const float c2         = 5.066394805908203125e-6f;/* 0x1.54p-18 */
    const float c3         = 3.968374073793e-9f;      /* tail       */
    const float inv_two_pi = 0.15915494309189535f;
    const float pi_val     = 3.14159265358979323846f;
    const float two_pi_val = 6.28318530717958647692f;
    /* Pre-reduce |ifq| > pi modulo 2*pi into [-pi, pi] via overflow-free power-of-two scaling (0-cost for |ifq| <= pi). */
    if (ifq > pi_val || ifq < -pi_val) {
        float sign_ifq = (ifq < 0.0f) ? -1.0f : 1.0f;
        float ax = (ifq < 0.0f) ? -ifq : ifq;
        float s = two_pi_val;
        while (s <= ax * 0.5f) {
            s *= 2.0f;
        }
        while (ax > pi_val && s >= two_pi_val) {
            if (ax >= s) ax -= s;
            s *= 0.5f;
        }
        if (ax > pi_val) ax -= two_pi_val;
        ifq = sign_ifq * ax;
        if (ifq == 0.0f) return 0.0f;
    }
    /* Exact 12-bit split of ifq (|ifq| <= pi) so byte_v * ifq_hi and byte_v * ifq_lo are 0-ULP exact! */
    SCAR_M2E_U32 ifq_bits = SCAR_M2E_F32_BITS(ifq);
    float ifq_hi = SCAR_M2E_BITS_F32(ifq_bits & (SCAR_M2E_U32)0xFFFFF000u);
    float ifq_lo = ifq - ifq_hi;
    const float c_parts[4] = { c0, c1, c2, c3 };
    float r_hi = 0.0f;
    float r_lo = 0.0f;
    for (int sh = 24; sh >= 0; sh -= 8) {
        r_hi *= 256.0f;
        r_lo *= 256.0f;
        SCAR_M2E_U32 byte_v = (step_u32 >> (SCAR_M2E_U32)sh) & (SCAR_M2E_U32)0xFFu;
        if (byte_v != (SCAR_M2E_U32)0u) {
            float p_hi = (float)byte_v * ifq_hi;
            float p_lo = (float)byte_v * ifq_lo;
            float s1 = r_hi + p_hi;
            float v1 = s1 - r_hi;
            float e1 = (r_hi - (s1 - v1)) + (p_hi - v1);
            r_hi = s1; r_lo += e1;
            float rn1 = r_hi + r_lo;
            float vn1 = rn1 - r_hi;
            r_lo = (r_hi - (rn1 - vn1)) + (r_lo - vn1);
            r_hi = rn1;

            float s2 = r_hi + p_lo;
            float v2 = s2 - r_hi;
            float e2 = (r_hi - (s2 - v2)) + (p_lo - v2);
            r_hi = s2; r_lo += e2;
            float rn2 = r_hi + r_lo;
            float vn2 = rn2 - r_hi;
            r_lo = (r_hi - (rn2 - vn2)) + (r_lo - vn2);
            r_hi = rn2;
        }
        float q = SCAR_M2E_FLOORF((r_hi + r_lo) * inv_two_pi + 0.5f);
        if (q != 0.0f) {
            for (int ci = 0; ci < 4; ++ci) {
                float qc = -q * c_parts[ci];
                float sk = r_hi + qc;
                float vk = sk - r_hi;
                float ek = (r_hi - (sk - vk)) + (qc - vk);
                r_hi = sk; r_lo += ek;
                float rnk = r_hi + r_lo;
                float vnk = rnk - r_hi;
                r_lo = (r_hi - (rnk - vnk)) + (r_lo - vnk);
                r_hi = rnk;
            }
        }
    }
    float ang = r_hi + r_lo;
    if (ang >  pi_val) ang -= two_pi_val;
    if (ang < -pi_val) ang += two_pi_val;
    if (ang >  pi_val) ang  =  pi_val;
    if (ang < -pi_val) ang  = -pi_val;
    ang = scar_core_sanitize_f32(ang);
    return (neg_sign != 0) ? -ang : ang;
}

/* Overflow-safe planar SO(2) pair rotation (prescales amax > 1e37f to prevent +-FLT_MAX -> Inf/NaN). */
SCAR_M2E_FN void scar_core_so2_rotate_pair_f32(
    float x0_in,
    float x1_in,
    float ang,
    SCAR_M2E_THR_PTR(float) out_y0,
    SCAR_M2E_THR_PTR(float) out_y1
) {
    float x0 = scar_core_sanitize_f32(x0_in);
    float x1 = scar_core_sanitize_f32(x1_in);
    float a  = scar_core_sanitize_f32(ang);
    float c  = SCAR_M2E_COSF(a);
    float s  = SCAR_M2E_SINF(a);
    float ax0 = scar_core_abs_f32(x0);
    float ax1 = scar_core_abs_f32(x1);
    float amax = (ax0 >= ax1) ? ax0 : ax1;
    if (amax > 1.0e37f) {
        float y0 = (x0 * 0.5f) * c - (x1 * 0.5f) * s;
        float y1 = (x0 * 0.5f) * s + (x1 * 0.5f) * c;
        *out_y0 = scar_core_sanitize_f32(y0 * 2.0f);
        *out_y1 = scar_core_sanitize_f32(y1 * 2.0f);
    } else {
        *out_y0 = scar_core_sanitize_f32(x0 * c - x1 * s);
        *out_y1 = scar_core_sanitize_f32(x0 * s + x1 * c);
    }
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
    const float pi_v = SCAR_P3D_FREQ_PI;
    const float phi  = SCAR_P3D_FREQ_PHI;
    float t = scar_core_sanitize_f32(tau_val);
    if (t < -SCAR_P3D_PT_TRIG_CLAMP) t = -SCAR_P3D_PT_TRIG_CLAMP;
    else if (t > SCAR_P3D_PT_TRIG_CLAMP) t = SCAR_P3D_PT_TRIG_CLAMP;
    out4[0] = SCAR_M2E_COSF(pi_v * t);
    out4[1] = SCAR_M2E_SINF(pi_v * t);
    out4[2] = SCAR_M2E_COSF(pi_v * phi * t);
    out4[3] = SCAR_M2E_SINF(pi_v * phi * t);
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

/* Full-rank isotropic unit-RMS Zero-Gaussian 23-bit midpoint coordinate in [-sqrt(3), +sqrt(3)]
 * via deterministic SplitMix64 over (probe_idx, layer_idx, col_idx) (E[z]=0, E[z^2]=1, E[z_c z_c']=0 for c!=c'). */
SCAR_M2E_FN float scar_core_qmc_iso_unit_rms_f32(SCAR_M2E_U32 probe_idx, SCAR_M2E_U32 layer_idx, SCAR_M2E_U32 col_idx) {
    SCAR_M2E_U64 key = ((SCAR_M2E_U64)layer_idx * (SCAR_M2E_U64)0xD1B54A32D192ED03ULL) ^
                       ((SCAR_M2E_U64)probe_idx * (SCAR_M2E_U64)0x94D049BB133111EBULL) ^
                       (SCAR_M2E_U64)col_idx;
    SCAR_M2E_U64 h     = scar_core_splitmix64(key);
    SCAR_M2E_U32 top23 = (SCAR_M2E_U32)(h >> 41);
    float u = ((float)top23 + 0.5f) * (1.0f / 8388608.0f);
    return 1.7320508075688772f * (2.0f * u - 1.0f);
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

/* Wave 6A (V2.2): Single-source 2nd-Order Palindromic Strang Cayley-Woodbury schedule (2K-1 substeps
 * for num_tiles > 1 && |dt| <= SCAR_CAYLEY_STRANG_MAX_DT_F32, falling back symmetrically to Lie-Trotter
 * for num_tiles == 1 or |dt| > 0.50f so forward(+dt) & reverse(-dt) are always 0.0-ULP algebraic inverses). */
SCAR_M2E_FN int scar_core_cayley_strang_use_palindrome(int num_tiles, float dt_full) {
    return (num_tiles > 1 && num_tiles <= 1073741823 &&
            scar_core_isfinite_f32(dt_full) &&
            scar_core_abs_f32(dt_full) <= SCAR_CAYLEY_STRANG_MAX_DT_F32) ? 1 : 0;
}

SCAR_M2E_FN int scar_core_cayley_strang_num_substeps(int num_tiles, float dt_full) {
    if (num_tiles <= 0) return 0;
    return scar_core_cayley_strang_use_palindrome(num_tiles, dt_full) ? (2 * num_tiles - 1) : num_tiles;
}

SCAR_M2E_FN void scar_core_cayley_strang_substep(
    int num_tiles,
    int substep,
    int reverse_order,
    float dt_full,
    SCAR_M2E_THR_PTR(int) out_tile_idx,
    SCAR_M2E_THR_PTR(float) out_dt_sub
) {
    if (num_tiles <= 0) {
        *out_tile_idx = 0;
        *out_dt_sub   = 0.0f;
        return;
    }
    if (scar_core_cayley_strang_use_palindrome(num_tiles, dt_full)) {
        int n_sub = 2 * num_tiles - 1;
        int s = reverse_order ? (n_sub - 1 - substep) : substep;
        if (s < 0) s = 0;
        if (s >= n_sub) s = n_sub - 1;
        if (s < num_tiles - 1) {
            *out_tile_idx = s;
            *out_dt_sub   = 0.5f * dt_full;
        } else if (s == num_tiles - 1) {
            *out_tile_idx = num_tiles - 1;
            *out_dt_sub   = dt_full;
        } else {
            *out_tile_idx = (n_sub - 1) - s;
            *out_dt_sub   = 0.5f * dt_full;
        }
        return;
    }
    int t_idx = reverse_order ? (num_tiles - 1 - substep) : substep;
    if (t_idx < 0) t_idx = 0;
    if (t_idx >= num_tiles) t_idx = num_tiles - 1;
    *out_tile_idx = t_idx;
    *out_dt_sub   = dt_full;
}

/* Wave 7A-2: Single-source lower-triangular symmetric index for packed Cayley Gram blocks
 * (shared across C11, C++20, CUDA & Apple Metal MSL; shrinks s_vtv/s_utu from R^2 -> R*(R+1)/2). */
SCAR_M2E_FN SCAR_M2E_U32 scar_core_tri_sym_idx(SCAR_M2E_U32 i, SCAR_M2E_U32 j) {
    SCAR_M2E_U32 hi = (i >= j) ? i : j;
    SCAR_M2E_U32 lo = (i >= j) ? j : i;
    return ((hi * (hi + (SCAR_M2E_U32)1u)) >> 1) + lo;
}

/* Wave 6A (V2.4): Single-source strictly Block-64-local skew-orthogonal mixing operator
 *   R_mix(x) = H_64 * J_64 * H_64 * x,  where J_64(a, b) = (-b, +a) on adjacent pairs.
 * Properties: R_mix^T * R_mix = I_64, R_mix^T = -R_mix (so <R_mix x, x> == 0 for ALL x and backward
 * transpose is simply -R_mix!), 100% invariant under 7-axis isometric width expansion, 0 extra Metal SRAM. */
SCAR_M2E_FN void scar_core_fwht64_inplace_norm_f32(SCAR_M2E_THR_PTR(float) v) {
    for (int len = 1; len < 64; len <<= 1) {
        int step = len << 1;
        for (int i = 0; i < 64; i += step) {
            for (int j = 0; j < len; ++j) {
                float a = v[i + j];
                float b = v[i + j + len];
                v[i + j]       = a + b;
                v[i + j + len] = a - b;
            }
        }
    }
    for (int i = 0; i < 64; ++i) {
        v[i] = scar_core_sanitize_f32(v[i] * SCAR_FWHT64_NORM_SCALE);
    }
}

SCAR_M2E_FN void scar_core_mos_rmix_block64_f32(SCAR_M2E_THR_PTR(float) v) {
    float amax = 0.0f;
    for (int i = 0; i < 64; ++i) {
        float x = scar_core_sanitize_f32(v[i]);
        v[i] = x;
        float ax = scar_core_abs_f32(x);
        if (ax > amax) amax = ax;
    }
    if (amax == 0.0f) return;
    int need_ps = (amax >= SCAR_FWHT64_PRESCALE_THRESH_F32) ? 1 : 0;
    if (need_ps) {
        for (int i = 0; i < 64; ++i) v[i] *= SCAR_FWHT64_PRESCALE_DOWN;
    }
    scar_core_fwht64_inplace_norm_f32(v);
    for (int i = 0; i < 64; i += 2) {
        SCAR_M2E_U32 p = (SCAR_M2E_U32)(i >> 1);
        float cp = (((SCAR_M2E_U32)SCAR_MOS_RMIX_PAIR_SIGN_MASK_U32 >> p) & (SCAR_M2E_U32)1u) ? -1.0f : 1.0f;
        float a = v[i];
        float b = v[i + 1];
        v[i]     = -cp * b;
        v[i + 1] =  cp * a;
    }
    scar_core_fwht64_inplace_norm_f32(v);
    if (need_ps) {
        for (int i = 0; i < 64; ++i) v[i] = scar_core_sanitize_f32((v[i] * SCAR_FWHT64_PRESCALE_UP) * SCAR_FWHT64_PRESCALE_UP);
    }
}

/* Wave 6A (V2.4): Single-source cancellation-free C^1 Dual-Cone Antithetic MoS Gate (forward-only + full derivs).
 * Uses rationalized g_raw = (g_+^2 + g_-^2) / (sqrt(g_+^2 + g_-^2 + eps^2) + eps) with exact 0.0f out-of-cone. */
SCAR_M2E_FN float scar_core_mos_dual_cone_gate(float c0, float c1, float raw_kappa, float raw_gamma) {
    if (!scar_core_isfinite_f32(raw_kappa) || !scar_core_isfinite_f32(raw_gamma)) return 0.0f;
    float kap = raw_kappa;
    if (kap < SCAR_MOS_KAPPA_CLAMP_LO) kap = SCAR_MOS_KAPPA_CLAMP_LO;
    if (kap > SCAR_MOS_KAPPA_DORMANT_CEIL) kap = SCAR_MOS_KAPPA_DORMANT_CEIL;
    float gam = raw_gamma;
    if (gam < 0.0f) gam = 0.0f;
    if (gam > SCAR_MOS_GAMMA_READ_MAX) gam = SCAR_MOS_GAMMA_READ_MAX;
    if (!(gam > 0.0f)) return 0.0f;
    float gp = scar_core_c1_cap_resonance( c0, kap) + scar_core_c1_cap_resonance( c1, kap);
    float gm = scar_core_c1_cap_resonance(-c0, kap) + scar_core_c1_cap_resonance(-c1, kap);
    if (!(gp > 0.0f) && !(gm > 0.0f)) return 0.0f;
    float s2 = gp * gp + gm * gm;
    float eps = SCAR_MOS_DUAL_CONE_EPS_F32;
    float r = SCAR_M2E_SQRTF(s2 + eps * eps);
    float g_raw = s2 / (r + eps);
    if (g_raw > 1.0f) g_raw = 1.0f;
    return gam * g_raw;
}

SCAR_M2E_FN float scar_core_mos_dual_cone_gate_and_deriv(
    float c0,
    float c1,
    float raw_kappa,
    float raw_gamma,
    SCAR_M2E_THR_PTR(float) out_dg_dc0,
    SCAR_M2E_THR_PTR(float) out_dg_dc1,
    SCAR_M2E_THR_PTR(float) out_dg_dkap,
    SCAR_M2E_THR_PTR(float) out_dg_dgam
) {
    *out_dg_dc0  = 0.0f;
    *out_dg_dc1  = 0.0f;
    *out_dg_dkap = 0.0f;
    *out_dg_dgam = 0.0f;
    if (!scar_core_isfinite_f32(raw_kappa) || !scar_core_isfinite_f32(raw_gamma)) return 0.0f;
    float kap = raw_kappa;
    if (kap < SCAR_MOS_KAPPA_CLAMP_LO) kap = SCAR_MOS_KAPPA_CLAMP_LO;
    if (kap > SCAR_MOS_KAPPA_DORMANT_CEIL) kap = SCAR_MOS_KAPPA_DORMANT_CEIL;
    float gam = raw_gamma;
    if (gam < 0.0f) gam = 0.0f;
    if (gam > SCAR_MOS_GAMMA_READ_MAX) gam = SCAR_MOS_GAMMA_READ_MAX;
    if (!(gam > 0.0f)) return 0.0f;

    float cp0 = scar_core_c1_cap_resonance( c0, kap);
    float cp1 = scar_core_c1_cap_resonance( c1, kap);
    float cm0 = scar_core_c1_cap_resonance(-c0, kap);
    float cm1 = scar_core_c1_cap_resonance(-c1, kap);
    float gp = cp0 + cp1;
    float gm = cm0 + cm1;
    if (!(gp > 0.0f) && !(gm > 0.0f)) return 0.0f;

    float s2  = gp * gp + gm * gm;
    float eps = SCAR_MOS_DUAL_CONE_EPS_F32;
    float r   = SCAR_M2E_SQRTF(s2 + eps * eps);
    float g_raw = s2 / (r + eps);
    int gam_in_range = (raw_gamma <= SCAR_MOS_GAMMA_READ_MAX) ? 1 : 0;
    int kap_in_range = (raw_kappa >= SCAR_MOS_KAPPA_CLAMP_LO && raw_kappa <= SCAR_MOS_KAPPA_DORMANT_CEIL) ? 1 : 0;
    if (g_raw >= 1.0f) {
        *out_dg_dgam = gam_in_range ? 1.0f : 0.0f;
        return gam;
    }

    *out_dg_dgam = gam_in_range ? g_raw : 0.0f;
    float w_gp = (gp / r) * gam;
    float w_gm = (gm / r) * gam;

    float dcp0 = scar_core_c1_cap_resonance_deriv( c0, kap);
    float dcp1 = scar_core_c1_cap_resonance_deriv( c1, kap);
    float dcm0 = scar_core_c1_cap_resonance_deriv(-c0, kap);
    float dcm1 = scar_core_c1_cap_resonance_deriv(-c1, kap);

    *out_dg_dc0 = w_gp * dcp0 - w_gm * dcm0;
    *out_dg_dc1 = w_gp * dcp1 - w_gm * dcm1;

    if (kap_in_range) {
        float denom_k = 1.0f - kap;
        if (denom_k < SCAR_CAP_RES_DENOM_MIN_F32) denom_k = SCAR_CAP_RES_DENOM_MIN_F32;
        float inv_dk = 1.0f / denom_k;
        /* Gate each product on non-zero derivative so c0/c1 = NaN or +-Inf never forms 0 * Inf = NaN! */
        float dkap_p = ((dcp0 != 0.0f) ? (-dcp0 * (1.0f - c0) * inv_dk) : 0.0f)
                     + ((dcp1 != 0.0f) ? (-dcp1 * (1.0f - c1) * inv_dk) : 0.0f);
        float dkap_m = ((dcm0 != 0.0f) ? (-dcm0 * (1.0f + c0) * inv_dk) : 0.0f)
                     + ((dcm1 != 0.0f) ? (-dcm1 * (1.0f + c1) * inv_dk) : 0.0f);
        *out_dg_dkap = w_gp * dkap_p + w_gm * dkap_m;
    }
    return gam * g_raw;
}

/* Wave 6A (V2.3) + Wave U1.2: Single-source thread-local Safeguarded Quadratic Active-Set Tsallis-1.5 solver
 * for small V <= 16 (Welford centered variance + exact KKT active-set certificate + anti-stall bisection;
 * zero SMEM, zero FP64, zero barriers — shared identically across C99, CUDA & Apple Metal MSL!). */
SCAR_M2E_FN void scar_core_tsallis15_probs_small_f32(
    SCAR_M2E_THR_PTR(const float) scores,
    SCAR_M2E_THR_PTR(float) probs,
    int V
) {
    if (V <= 0) return;
    if (V > 16) V = 16;
    if (V == 1) {
        probs[0] = 1.0f;
        return;
    }
    float z[16];
    float zmax = -SCAR_M2E_FLT_MAX;
    for (int i = 0; i < V; ++i) {
        float s = scar_core_sanitize_f32(scores[i]);
        z[i] = s;
        if (s > zmax) zmax = s;
    }
    float dz[16];
    for (int i = 0; i < V; ++i) {
        float d = z[i] - zmax;
        if (!scar_core_isfinite_f32(d)) d = -SCAR_M2E_FLT_MAX;
        dz[i] = d;
    }
    float lo = SCAR_TSALLIS15_LO_F32;
    float hi = scar_core_tsallis15_hi_f32((SCAR_M2E_U32)V);
    float tau = 0.5f * (lo + hi);
    int non_halving = 0;
    int converged = 0;
    for (int it = 0; it < SCAR_TSALLIS15_BISECT_ITERS_F32; ++it) {
        int k = 0;
        float mu = 0.0f;
        float m2 = 0.0f;
        float s2 = 0.0f;
        float min_act = 1.0f;
        float max_inact = SCAR_TSALLIS15_LO_F32;
        for (int i = 0; i < V; ++i) {
            float zi = dz[i];
            if (zi > SCAR_TSALLIS15_LO_F32) {
                if (zi > tau) {
                    ++k;
                    float delta = zi - mu;
                    mu += delta / (float)k;
                    m2 += delta * (zi - mu);
                    float diff = zi - tau;
                    s2 += diff * diff;
                    if (zi < min_act) min_act = zi;
                } else if (zi > max_inact) {
                    max_inact = zi;
                }
            }
        }
        float old_w = hi - lo;
        if (s2 > 4.0f) lo = tau;
        else           hi = tau;
        float new_w = hi - lo;

        float tau_q = 0.0f;
        if (k > 0 && m2 < 4.0f) {
            tau_q = mu - SCAR_M2E_SQRTF((4.0f - m2) / (float)k);
            if (scar_core_isfinite_f32(tau_q) && tau_q < 0.0f && max_inact <= tau_q && tau_q <= min_act) {
                tau = tau_q;
                converged = 1;
                break;
            }
        }
        float mid = 0.5f * (lo + hi);
        if (new_w <= 1.0e-7f || mid <= lo || mid >= hi) {
            tau = mid;
            converged = 1;
            break;
        }
        if (new_w > 0.5f * old_w) ++non_halving;
        else                      non_halving = 0;
        float pad = 0.05f * new_w;
        if (non_halving < 2 && tau_q >= lo + pad && tau_q <= hi - pad) {
            tau = tau_q;
        } else {
            tau = mid;
            non_halving = 0;
        }
    }
    if (!converged) tau = 0.5f * (lo + hi);
    float sum_p = 0.0f;
    for (int i = 0; i < V; ++i) {
        float diff = dz[i] - tau;
        float p = (diff > 0.0f) ? (0.25f * diff * diff) : 0.0f;
        probs[i] = p;
        sum_p += p;
    }
    if (sum_p > 0.0f && scar_core_isfinite_f32(sum_p)) {
        float inv_s = 1.0f / sum_p;
        for (int i = 0; i < V; ++i) probs[i] *= inv_s;
    } else {
        float inv_v = 1.0f / (float)V;
        for (int i = 0; i < V; ++i) probs[i] = inv_v;
    }
}

/* Wave 6A (V2.3): Single-source PointScarFlow 3D Polar R_+ x S^2 + Smooth Tsallis-1.5 OT (zero hard argmax)
 * + C^1 Antipodal Escape Step shared identically across C99, CUDA & Apple Metal MSL! */
SCAR_M2E_FN void scar_core_p3d_polar_ot_e8_step_f32(
    SCAR_M2E_THR_PTR(float) pt,
#ifdef __METAL_VERSION__
    device const float* vf64,
    device const float* p_dirs3,
    device const float* w_cap,
    device const float* target_centroid,
#else
    const float* vf64,
    const float* p_dirs3,
    const float* w_cap,
    const float* target_centroid,
#endif
    float dt
) {
    float ptx = scar_core_sanitize_f32(pt[0]);
    float pty = scar_core_sanitize_f32(pt[1]);
    float ptz = scar_core_sanitize_f32(pt[2]);
    float dt_s = scar_core_sanitize_f32(dt);

    /* 1. Polar decomposition pt = r_in * u_hat (with 2^E-safe norm) */
    float p_amax = scar_core_abs_f32(ptx);
    if (scar_core_abs_f32(pty) > p_amax) p_amax = scar_core_abs_f32(pty);
    if (scar_core_abs_f32(ptz) > p_amax) p_amax = scar_core_abs_f32(ptz);
    float r_in = 0.0f;
    float ux = 0.0f, uy = 1.0f, uz = 0.0f;
    if (p_amax > 1e-12f) {
        float s1, s2, inv1, inv2;
        int e_exp, iz;
        scar_core_pow2_scales_from_amax_2e(p_amax, &s1, &s2, &inv1, &inv2, &e_exp, &iz);
        float sx = (ptx * s1) * s2;
        float sy = (pty * s1) * s2;
        float sz = (ptz * s1) * s2;
        float sn = SCAR_M2E_SQRTF(sx * sx + sy * sy + sz * sz);
        if (sn > 1e-12f) {
            float inv_sn = 1.0f / sn;
            ux = sx * inv_sn;
            uy = sy * inv_sn;
            uz = sz * inv_sn;
            r_in = scar_core_sanitize_f32((sn * inv1) * inv2);
        }
    }

    /* 2. Smooth Tsallis-1.5 OT anchor blend over all 16 structural poles (zero hard argmax!) */
    float scores[16];
    float p_ot[16];
    for (int m = 0; m < (int)SCAR_P3D_NUM_ANCHORS; ++m) {
        float d0 = scar_core_sanitize_f32(p_dirs3[m * 3 + 0]);
        float d1 = scar_core_sanitize_f32(p_dirs3[m * 3 + 1]);
        float d2 = scar_core_sanitize_f32(p_dirs3[m * 3 + 2]);
        float dot_pd = scar_core_sanitize_f32(ptx * d0 + pty * d1 + ptz * d2);
        scores[m] = SCAR_P3D_OT_TEMP_F32 * (dot_pd + SCAR_P3D_ANCHOR_CAP_W * scar_core_sanitize_f32(w_cap[m]));
    }
    scar_core_tsallis15_probs_small_f32(scores, p_ot, (int)SCAR_P3D_NUM_ANCHORS);

    float ax = 0.0f, ay = 0.0f, az = 0.0f;
    for (int m = 0; m < (int)SCAR_P3D_NUM_ANCHORS; ++m) {
        float pm = p_ot[m];
        if (pm > 0.0f) {
            ax += pm * scar_core_sanitize_f32(p_dirs3[m * 3 + 0]);
            ay += pm * scar_core_sanitize_f32(p_dirs3[m * 3 + 1]);
            az += pm * scar_core_sanitize_f32(p_dirs3[m * 3 + 2]);
        }
    }
    float tx = SCAR_P3D_OT_ANCHOR_W * ax + SCAR_P3D_OT_CENTROID_W * scar_core_sanitize_f32(target_centroid[0]);
    float ty = SCAR_P3D_OT_ANCHOR_W * ay + SCAR_P3D_OT_CENTROID_W * scar_core_sanitize_f32(target_centroid[1]);
    float tz = SCAR_P3D_OT_ANCHOR_W * az + SCAR_P3D_OT_CENTROID_W * scar_core_sanitize_f32(target_centroid[2]);

    float vx_ot = tx - ptx;
    float vy_ot = ty - pty;
    float vz_ot = tz - ptz;

    const float inv_chunks = 1.0f / (float)SCAR_P3D_E8_OUT_CHUNKS;
    float vx_e8 = 0.0f, vy_e8 = 0.0f, vz_e8 = 0.0f;
    for (SCAR_M2E_U32 j = (SCAR_M2E_U32)0u; j < (SCAR_M2E_U32)SCAR_P3D_E8_OUT_CHUNKS; ++j) {
        vx_e8 += inv_chunks * scar_core_sanitize_f32(vf64[j * (SCAR_M2E_U32)3u + (SCAR_M2E_U32)0u]);
        vy_e8 += inv_chunks * scar_core_sanitize_f32(vf64[j * (SCAR_M2E_U32)3u + (SCAR_M2E_U32)1u]);
        vz_e8 += inv_chunks * scar_core_sanitize_f32(vf64[j * (SCAR_M2E_U32)3u + (SCAR_M2E_U32)2u]);
    }
    float vx = scar_core_sanitize_f32(SCAR_P3D_VEL_OT_W * vx_ot + SCAR_P3D_VEL_E8_W * scar_core_sanitize_f32(vx_e8));
    float vy = scar_core_sanitize_f32(SCAR_P3D_VEL_OT_W * vy_ot + SCAR_P3D_VEL_E8_W * scar_core_sanitize_f32(vy_e8));
    float vz = scar_core_sanitize_f32(SCAR_P3D_VEL_OT_W * vz_ot + SCAR_P3D_VEL_E8_W * scar_core_sanitize_f32(vz_e8));

    /* 3. Polar velocity split (radial v_rad + strictly tangent v_tan) & C^1 antipodal escape */
    float v_rad = scar_core_sanitize_f32(vx * ux + vy * uy + vz * uz);
    float vtx   = scar_core_sanitize_f32(vx - v_rad * ux);
    float vty   = scar_core_sanitize_f32(vy - v_rad * uy);
    float vtz   = scar_core_sanitize_f32(vz - v_rad * uz);

    /* 2^E-prescaled target normalization (immune to target_centroid ~ 1e20f squaring overflow in FP32!) */
    float t_amax = scar_core_abs_f32(tx);
    if (scar_core_abs_f32(ty) > t_amax) t_amax = scar_core_abs_f32(ty);
    if (scar_core_abs_f32(tz) > t_amax) t_amax = scar_core_abs_f32(tz);
    if (t_amax > 1e-6f && scar_core_isfinite_f32(t_amax)) {
        float ts1, ts2, tinv1, tinv2;
        int te_exp, tiz;
        scar_core_pow2_scales_from_amax_2e(t_amax, &ts1, &ts2, &tinv1, &tinv2, &te_exp, &tiz);
        float stx = (tx * ts1) * ts2;
        float sty = (ty * ts1) * ts2;
        float stz = (tz * ts1) * ts2;
        float stn = SCAR_M2E_SQRTF(stx * stx + sty * sty + stz * stz);
        if (stn > 1e-12f && scar_core_isfinite_f32(stn)) {
            float inv_tn = 1.0f / stn;
            float thx = stx * inv_tn, thy = sty * inv_tn, thz = stz * inv_tn;
            float cos_ut = ux * thx + uy * thy + uz * thz;
            float u_anti = scar_core_clamp_unit_f32((SCAR_P3D_ANTIPODAL_COS_HI_F32 - cos_ut) / SCAR_P3D_ANTIPODAL_WIDTH_F32);
            if (u_anti > 0.0f) {
                float s_anti = u_anti * u_anti;
                /* Fixed reference axis selected from target t_hat (never flips w.r.t. u inside antipodal cone!) */
                float ref_x = (scar_core_abs_f32(thx) < 0.9f) ? 1.0f : 0.0f;
                float ref_y = (scar_core_abs_f32(thx) < 0.9f) ? 0.0f : 1.0f;
                float ref_z = 0.0f;
                float ru = ref_x * ux + ref_y * uy + ref_z * uz;
                float ex = ref_x - ru * ux;
                float ey = ref_y - ru * uy;
                float ez = ref_z - ru * uz;
                float en = SCAR_M2E_SQRTF(ex * ex + ey * ey + ez * ez);
                if (en > 1e-6f) {
                    float tw = (SCAR_P3D_ANTIPODAL_TWIST_F32 * s_anti) / en;
                    vtx += tw * ex;
                    vty += tw * ey;
                    vtz += tw * ez;
                }
            }
        }
    }

    /* 4. Exact Polar R_+ x S^2 retraction: ||u_hat + dt * v_tan|| >= 1.0 (non-singular!) & r in [0.50, 1.25] */
    float nux = scar_core_sanitize_f32(ux + dt_s * vtx);
    float nuy = scar_core_sanitize_f32(uy + dt_s * vty);
    float nuz = scar_core_sanitize_f32(uz + dt_s * vtz);
    float u_amax = scar_core_abs_f32(nux);
    if (scar_core_abs_f32(nuy) > u_amax) u_amax = scar_core_abs_f32(nuy);
    if (scar_core_abs_f32(nuz) > u_amax) u_amax = scar_core_abs_f32(nuz);
    if (u_amax > 1e-12f) {
        float s1, s2, inv1, inv2;
        int e_exp, iz;
        scar_core_pow2_scales_from_amax_2e(u_amax, &s1, &s2, &inv1, &inv2, &e_exp, &iz);
        float sx = (nux * s1) * s2;
        float sy = (nuy * s1) * s2;
        float sz = (nuz * s1) * s2;
        float un = SCAR_M2E_SQRTF(sx * sx + sy * sy + sz * sz);
        if (un > 1e-12f) {
            float inv_un = 1.0f / un;
            ux = sx * inv_un;
            uy = sy * inv_un;
            uz = sz * inv_un;
        }
    }

    float r_new = scar_core_sanitize_f32(r_in + dt_s * v_rad);
    if (r_new < SCAR_P3D_POLAR_R_MIN_F32) r_new = SCAR_P3D_POLAR_R_MIN_F32;
    if (r_new > SCAR_P3D_POLAR_R_MAX_F32) r_new = SCAR_P3D_POLAR_R_MAX_F32;

    pt[0] = scar_core_sanitize_f32(r_new * ux);
    pt[1] = scar_core_sanitize_f32(r_new * uy);
    pt[2] = scar_core_sanitize_f32(r_new * uz);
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
SCAR_M2E_FN float scar_core_e8_ms_shell_mul_ex_f32(SCAR_M2E_U32 shell_idx, int use_lm) {
    SCAR_M2E_U32 s = shell_idx & (SCAR_M2E_U32)3u;
    if (use_lm != 0) {
        if (s == (SCAR_M2E_U32)0u) return SCAR_E8_MS_LM_SHELL0_F32;
        if (s == (SCAR_M2E_U32)1u) return SCAR_E8_MS_LM_SHELL1_F32;
        if (s == (SCAR_M2E_U32)2u) return SCAR_E8_MS_LM_SHELL2_F32;
        return SCAR_E8_MS_LM_SHELL3_F32;
    }
    if (s == (SCAR_M2E_U32)0u) return SCAR_E8_MS_SHELL0_F32;
    if (s == (SCAR_M2E_U32)1u) return SCAR_E8_MS_SHELL1_F32;
    if (s == (SCAR_M2E_U32)2u) return SCAR_E8_MS_SHELL2_F32;
    return SCAR_E8_MS_SHELL3_F32;
}

SCAR_M2E_FN float scar_core_e8_ms_shell_mul_f32(SCAR_M2E_U32 shell_idx) {
    return scar_core_e8_ms_shell_mul_ex_f32(shell_idx, 0);
}

/* Wave 6A (V1.2): 2^E-prescaled Block-64 kurtosis + low-energy octad gate for E8-MultiShell M_LM vs M_canon.
 * Evaluated on post-FWHT-64 block z_rot[64]; immune to subnormals (1e-42) and +-FLT_MAX via 2^E prescaling.
 * Returns 1 ONLY when raw kurtosis k4 <= 3.2 and low-energy octad fraction p_low < 0.02 (zero regression on tails). */
SCAR_M2E_FN int scar_core_e8_ms_should_use_lm_block64(SCAR_M2E_THR_PTR(const float) blk64) {
    float x[64];
    float amax = 0.0f;
    for (int i = 0; i < 64; ++i) {
        float v = scar_core_sanitize_f32(blk64[i]);
        x[i] = v;
        float av = scar_core_abs_f32(v);
        if (av > amax) amax = av;
    }
    if (amax == 0.0f) return 0;
    float s1, s2, inv1, inv2;
    int e_exp, is_z;
    scar_core_pow2_scales_from_amax_2e(amax, &s1, &s2, &inv1, &inv2, &e_exp, &is_z);
    if (is_z != 0) return 0;

    float m2 = 0.0f;
    float m4 = 0.0f;
    float oct_n2[8];
    for (int g = 0; g < 8; ++g) {
        float on2 = 0.0f;
        for (int k = 0; k < 8; ++k) {
            float xs = (x[g * 8 + k] * s1) * s2;
            float x2 = xs * xs;
            on2 += x2;
            m4  += x2 * x2;
        }
        oct_n2[g] = on2;
        m2 += on2;
    }
    m2 *= (1.0f / 64.0f);
    m4 *= (1.0f / 64.0f);
    if (!(m2 > 0.0f) || !scar_core_isfinite_f32(m2) || !scar_core_isfinite_f32(m4)) return 0;
    float k4 = m4 / (m2 * m2);
    if (!scar_core_isfinite_f32(k4) || k4 > SCAR_E8_MS_GATE_KURT_MAX_F32) return 0;

    /* Scale-invariant low-energy octad fraction p_low: octad RMS < 0.30 * block RMS */
    float low_n2_thresh = (SCAR_E8_MS_GATE_LOW_RMS_FRAC_F32 * SCAR_E8_MS_GATE_LOW_RMS_FRAC_F32) * (8.0f * m2);
    int n_low = 0;
    for (int g = 0; g < 8; ++g) {
        if (oct_n2[g] < low_n2_thresh) ++n_low;
    }
    float p_low = (float)n_low * 0.125f;
    return (p_low < SCAR_E8_MS_GATE_PLOW_MAX_F32) ? 1 : 0;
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
 * Immune to +-FLT_MAX, NaN, +/-Inf, and subnormals via exact power-of-two scaling above 1e6f.
 * Wave 6A (V1.2): when sym_h8 != 0, skips asymmetric code 241 (+1.5 h_0) so the active codebook
 * {0, 1..240, 242..255} is 100% Z_2-antipodal with zero changes to scar_build_canonical_e8_lut256! */
SCAR_M2E_FN SCAR_M2E_U8 scar_core_conway_sloane_encode_vec8_ex(
    SCAR_M2E_THR_PTR(const float) x_raw,
    int sym_h8
) {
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

    /* 3. H_8 outer shell (241..255; or Z_2-symmetric H_8* = 242..255 when sym_h8 != 0) */
    if ((SCAR_M2E_CS_REAL)1.5 * sum_abs > c9 + best_score) {
        SCAR_M2E_CS_REAL a0 = x[0] + x[1], a1 = x[0] - x[1], a2 = x[2] + x[3], a3 = x[2] - x[3];
        SCAR_M2E_CS_REAL a4 = x[4] + x[5], a5 = x[4] - x[5], a6 = x[6] + x[7], a7 = x[6] - x[7];
        SCAR_M2E_CS_REAL b0 = a0 + a2, b1 = a1 + a3, b2 = a0 - a2, b3 = a1 - a3;
        SCAR_M2E_CS_REAL b4 = a4 + a6, b5 = a5 + a7, b6 = a4 - a6, b7 = a5 - a7;
        SCAR_M2E_CS_REAL w[8] = {
            b0 + b4, b1 + b5, b2 + b6, b3 + b7,
            b0 - b4, b1 - b5, b2 - b6, b3 - b7
        };
        if (sym_h8 == 0) {
            SCAR_M2E_CS_REAL s_h0 = (SCAR_M2E_CS_REAL)1.5 * w[0] - c9;
            if (s_h0 > best_score || (s_h0 == best_score && c9 < best_half_n2)) {
                best_score   = s_h0;
                best_half_n2 = c9;
                best_code    = (SCAR_M2E_U8)241u;
            }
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

SCAR_M2E_FN SCAR_M2E_U8 scar_core_conway_sloane_encode_vec8(SCAR_M2E_THR_PTR(const float) x_raw) {
    return scar_core_conway_sloane_encode_vec8_ex(x_raw, 0);
}

/* Single-source fast FP32 O(8) D8 + Even-Parity Spinor best-240 core (shared by E8 & E8-MultiShell fast encoders).
 * Returns 1 if clean (non-tie between D8 and Spinors), or 0 if caller must fall back to exact FP64 encoder. */
SCAR_M2E_FN int scar_core_conway_sloane_best240_fast_f32(
    SCAR_M2E_THR_PTR(const float) x,
    SCAR_M2E_THR_PTR(const float) ax,
    float sum_abs,
    float eps_tie,
    SCAR_M2E_THR_PTR(float) out_dot240,
    SCAR_M2E_THR_PTR(SCAR_M2E_U8) out_code240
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
        return 0;
    }

    if (dot_sp > dot_d8) {
        int even_mask = pop ? (mask ^ (1 << min_idx)) : mask;
        *out_dot240  = dot_sp;
        *out_code240 = (SCAR_M2E_U8)(113 + (even_mask >> 1));
    } else {
        *out_dot240  = dot_d8;
        *out_code240 = code_d8;
    }
    return 1;
}

/* Single-source fast FP32 O(8) Conway-Sloane Gosset E8 encoder with exact fallback to
 * scar_core_conway_sloane_encode_vec8_ex (forwarding sym_h8!) for extremes or near-ties. */
SCAR_M2E_FN SCAR_M2E_U8 scar_core_conway_sloane_encode_vec8_fast_f32_ex(
    SCAR_M2E_THR_PTR(const float) x_raw,
    int sym_h8
) {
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
        return scar_core_conway_sloane_encode_vec8_ex(x_raw, sym_h8);
    }

    float eps_tie = 1.0e-4f * (1.0f + amax);
    float dot240 = 0.0f;
    SCAR_M2E_U8 code240 = (SCAR_M2E_U8)0u;
    if (!scar_core_conway_sloane_best240_fast_f32(x, ax, sum_abs, eps_tie, &dot240, &code240)) {
        return scar_core_conway_sloane_encode_vec8_ex(x_raw, sym_h8);
    }

    float s_240 = dot240 - 4.0f;
    if (scar_core_abs_f32(s_240) <= eps_tie) {
        return scar_core_conway_sloane_encode_vec8_ex(x_raw, sym_h8);
    }
    float best_score = 0.0f;
    SCAR_M2E_U8 best_code = (SCAR_M2E_U8)0u;
    if (s_240 > 0.0f) {
        best_score = s_240;
        best_code = code240;
    }

    /* 3. H_8 outer shell (241..255; or Z_2-symmetric 242..255 when sym_h8 != 0) */
    if (1.5f * sum_abs > 9.0f + best_score - eps_tie) {
        float a0 = x[0] + x[1], a1 = x[0] - x[1], a2 = x[2] + x[3], a3 = x[2] - x[3];
        float a4 = x[4] + x[5], a5 = x[4] - x[5], a6 = x[6] + x[7], a7 = x[6] - x[7];
        float b0 = a0 + a2, b1 = a1 + a3, b2 = a0 - a2, b3 = a1 - a3;
        float b4 = a4 + a6, b5 = a5 + a7, b6 = a4 - a6, b7 = a5 - a7;
        float w[8] = {
            b0 + b4, b1 + b5, b2 + b6, b3 + b7,
            b0 - b4, b1 - b5, b2 - b6, b3 - b7
        };
        if (sym_h8 == 0) {
            float s_h0 = 1.5f * w[0] - 9.0f;
            if (scar_core_abs_f32(s_h0 - best_score) <= eps_tie) {
                return scar_core_conway_sloane_encode_vec8_ex(x_raw, sym_h8);
            }
            if (s_h0 > best_score) {
                best_score = s_h0;
                best_code = (SCAR_M2E_U8)241u;
            }
        }
        for (int r = 1; r < 8; ++r) {
            float wr = w[r];
            float s_hr = 1.5f * scar_core_abs_f32(wr) - 9.0f;
            if (scar_core_abs_f32(s_hr - best_score) <= eps_tie) {
                return scar_core_conway_sloane_encode_vec8_ex(x_raw, sym_h8);
            }
            if (s_hr > best_score) {
                best_score = s_hr;
                best_code = (SCAR_M2E_U8)(242 + 2 * (r - 1) + ((wr < 0.0f) ? 1 : 0));
            }
        }
    }
    return best_code;
}

SCAR_M2E_FN SCAR_M2E_U8 scar_core_conway_sloane_encode_vec8_fast_f32(SCAR_M2E_THR_PTR(const float) x_raw) {
    return scar_core_conway_sloane_encode_vec8_fast_f32_ex(x_raw, 0);
}

/* Single-source O(8) Gosset E8-MultiShell 0-ULP encoder (Paper 0 Theorem 2(3) + Wave 6A V1.2 use_lm).
 * Covers 240/240 (100%) minimal E8 root cones across 5 concentric shells (vacuum 0x00 + 4 dyadic
 * multipliers: M_canon when use_lm==0, M_LM when use_lm!=0). */
SCAR_M2E_FN SCAR_M2E_U8 scar_core_conway_sloane_encode_vec8_ms_ex(
    SCAR_M2E_THR_PTR(const float) x_raw,
    int use_lm,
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
        SCAR_M2E_CS_REAL mu = (SCAR_M2E_CS_REAL)scar_core_e8_ms_shell_mul_ex_f32(sh, use_lm);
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

SCAR_M2E_FN SCAR_M2E_U8 scar_core_conway_sloane_encode_vec8_ms(
    SCAR_M2E_THR_PTR(const float) x_raw,
    SCAR_M2E_THR_PTR(SCAR_M2E_U8) out_shell2
) {
    return scar_core_conway_sloane_encode_vec8_ms_ex(x_raw, 0, out_shell2);
}

/* Wave 7A-4: Single-source fast FP32 O(8) E8-MultiShell encoder with cancellation-free exact dyadic
 * radial Voronoi thresholds 4*(mu_k + mu_{k+1}) and 0-mismatch exact FP64 fallback on extremes/near-ties. */
SCAR_M2E_FN SCAR_M2E_U8 scar_core_conway_sloane_encode_vec8_ms_fast_f32_ex(
    SCAR_M2E_THR_PTR(const float) x_raw,
    int use_lm,
    SCAR_M2E_THR_PTR(SCAR_M2E_U8) out_shell2
) {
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
    if (amax == 0.0f) {
        *out_shell2 = (SCAR_M2E_U8)0u;
        return (SCAR_M2E_U8)0u;
    }
    if (amax > 1.0e5f || amax < 1.0e-12f) {
        return scar_core_conway_sloane_encode_vec8_ms_ex(x_raw, use_lm, out_shell2);
    }

    float eps_tie = 1.0e-4f * (1.0f + amax);
    float dot240 = 0.0f;
    SCAR_M2E_U8 code240 = (SCAR_M2E_U8)0u;
    if (!scar_core_conway_sloane_best240_fast_f32(x, ax, sum_abs, eps_tie, &dot240, &code240)) {
        return scar_core_conway_sloane_encode_vec8_ms_ex(x_raw, use_lm, out_shell2);
    }

    /* Exact dyadic Voronoi radial midpoints 4*(mu_k + mu_{k+1}) between shells derived compile-time
     * from canonical shell macros (zero score cancellation, zero magic-literal drift!):
     * M_canon -> {2.0, 5.25, 7.75, 11.0} | M_LM -> {2.25, 5.5, 7.5, 10.0} */
    float t0 = (use_lm != 0) ? (4.0f * SCAR_E8_MS_LM_SHELL0_F32)
                             : (4.0f * SCAR_E8_MS_SHELL0_F32);
    float t1 = (use_lm != 0) ? (4.0f * (SCAR_E8_MS_LM_SHELL0_F32 + SCAR_E8_MS_LM_SHELL1_F32))
                             : (4.0f * (SCAR_E8_MS_SHELL0_F32 + SCAR_E8_MS_SHELL1_F32));
    float t2 = (use_lm != 0) ? (4.0f * (SCAR_E8_MS_LM_SHELL1_F32 + SCAR_E8_MS_LM_SHELL2_F32))
                             : (4.0f * (SCAR_E8_MS_SHELL1_F32 + SCAR_E8_MS_SHELL2_F32));
    float t3 = (use_lm != 0) ? (4.0f * (SCAR_E8_MS_LM_SHELL2_F32 + SCAR_E8_MS_LM_SHELL3_F32))
                             : (4.0f * (SCAR_E8_MS_SHELL2_F32 + SCAR_E8_MS_SHELL3_F32));

    if (scar_core_abs_f32(dot240 - t0) <= eps_tie ||
        scar_core_abs_f32(dot240 - t1) <= eps_tie ||
        scar_core_abs_f32(dot240 - t2) <= eps_tie ||
        scar_core_abs_f32(dot240 - t3) <= eps_tie) {
        return scar_core_conway_sloane_encode_vec8_ms_ex(x_raw, use_lm, out_shell2);
    }

    if (dot240 < t0) {
        *out_shell2 = (SCAR_M2E_U8)0u;
        return (SCAR_M2E_U8)0u;
    }
    SCAR_M2E_U8 sh = (dot240 < t1) ? (SCAR_M2E_U8)0u
                   : ((dot240 < t2) ? (SCAR_M2E_U8)1u
                   : ((dot240 < t3) ? (SCAR_M2E_U8)2u : (SCAR_M2E_U8)3u));
    *out_shell2 = sh;
    return code240;
}

SCAR_M2E_FN SCAR_M2E_U8 scar_core_conway_sloane_encode_vec8_ms_fast_f32(
    SCAR_M2E_THR_PTR(const float) x_raw,
    SCAR_M2E_THR_PTR(SCAR_M2E_U8) out_shell2
) {
    return scar_core_conway_sloane_encode_vec8_ms_fast_f32_ex(x_raw, 0, out_shell2);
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

/* Exact 64-bit unsigned right shift with IEEE-754 round-to-nearest-even (1 <= shift <= 63) */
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
    return ((h & (SCAR_M2E_U32)SCAR_FP16_EXP_MASK) != (SCAR_M2E_U32)SCAR_FP16_EXP_MASK) &&
           ((h & (SCAR_M2E_U32)SCAR_FP16_ABS_MASK) != (SCAR_M2E_U32)0u);
}

/* Single-source IEEE-754 binary16 finite signed quantizer (clamps +-SCAR_FP16_MAX_F32, flushes +-0/Inf/NaN -> 0) */
SCAR_M2E_FN SCAR_M2E_U32 scar_core_f32_to_f16_finite_bits(float v) {
    if (!scar_core_isfinite_f32(v)) return (SCAR_M2E_U32)0u;
    if (v > SCAR_FP16_MAX_F32) v = SCAR_FP16_MAX_F32;
    else if (v < -SCAR_FP16_MAX_F32) v = -SCAR_FP16_MAX_F32;
    SCAR_M2E_U32 h = scar_core_f32_to_f16_bits(v);
    if ((h & (SCAR_M2E_U32)SCAR_FP16_EXP_MASK) == (SCAR_M2E_U32)SCAR_FP16_EXP_MASK) {
        return ((h & (SCAR_M2E_U32)SCAR_FP16_SIGN_MASK) != (SCAR_M2E_U32)0u)
            ? (SCAR_M2E_U32)SCAR_FP16_NEG_MAX_BITS
            : (SCAR_M2E_U32)SCAR_FP16_POS_MAX_BITS;
    }
    return ((h & (SCAR_M2E_U32)SCAR_FP16_ABS_MASK) != (SCAR_M2E_U32)0u) ? h : (SCAR_M2E_U32)0u;
}

/* Single-source IEEE-754 binary16 positive block-scale quantizer (<=0/non-finite -> 0, >65504 -> 0x7BFF) */
SCAR_M2E_FN SCAR_M2E_U32 scar_core_f32_to_f16_pos_scale_bits(float sc) {
    if (!scar_core_isfinite_f32(sc) || !(sc > 0.0f)) return (SCAR_M2E_U32)0u;
    if (sc > SCAR_FP16_MAX_F32) return (SCAR_M2E_U32)SCAR_FP16_POS_MAX_BITS;
    SCAR_M2E_U32 h = scar_core_f32_to_f16_bits(sc);
    if ((h & (SCAR_M2E_U32)SCAR_FP16_SIGN_MASK) != (SCAR_M2E_U32)0u ||
        (h & (SCAR_M2E_U32)SCAR_FP16_EXP_MASK) == (SCAR_M2E_U32)SCAR_FP16_EXP_MASK) {
        return (SCAR_M2E_U32)SCAR_FP16_POS_MAX_BITS;
    }
    return ((h & (SCAR_M2E_U32)SCAR_FP16_ABS_MASK) != (SCAR_M2E_U32)0u) ? h : (SCAR_M2E_U32)0u;
}

/* Single-source finite FP16 block-mean quantizer (clamps +-SCAR_FP16_MAX_F32, flushes +-0/Inf/NaN -> 0) */
SCAR_M2E_FN SCAR_M2E_U32 scar_core_sci2d_quant_mean_f16_f32(float mu_f) {
    return scar_core_f32_to_f16_finite_bits(mu_f);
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

/* ============================================================================
 * Single-Source SC2DSCAR v2 Extended Codec & Symmetric INT4-B64
 * Helpers (C11, C++20, CUDA & Metal MSL)
 * ============================================================================ */

/* Returns byte stride per Block-64 code block (0u on unknown codec_mode -> fail-closed).
 * Note: RACE4/JOINT_RACE4 store 16 B/blk64 [c1[8],c2[8]] (16B/4B-aligned), E8H/HOLO4_E8H store 12 B/blk64
 * split-planar [oi[8],h4_pack[4]] (4B-aligned, never 8B-cast), and rot_sel_u16 codecs co-locate 2 B/blk64
 * at shells_offset (align64(num_blocks * code_stride)). */
SCAR_M2E_FN SCAR_M2E_U32 scar_core_sci2d_code_stride(SCAR_M2E_U32 codec_mode) {
    if (codec_mode == (SCAR_M2E_U32)SCAR_SCI2D_CODEC_D4_VQ4)           return (SCAR_M2E_U32)16u;
    if (codec_mode == (SCAR_M2E_U32)SCAR_SCI2D_CODEC_GOSSET_E8)        return (SCAR_M2E_U32)8u;
    if (codec_mode == (SCAR_M2E_U32)SCAR_SCI2D_CODEC_INT4_BLK64)       return (SCAR_M2E_U32)32u;
    if (codec_mode == (SCAR_M2E_U32)SCAR_SCI2D_CODEC_TWISTED_DUAL_E8)  return (SCAR_M2E_U32)16u;
    if (codec_mode == (SCAR_M2E_U32)SCAR_SCI2D_CODEC_RACE4_TWISTED_E8) return (SCAR_M2E_U32)16u;
    if (codec_mode == (SCAR_M2E_U32)SCAR_SCI2D_CODEC_TWISTED_TRIPLE_E8)return (SCAR_M2E_U32)24u;
    if (codec_mode == (SCAR_M2E_U32)SCAR_SCI2D_CODEC_JOINT_RACE4_E8)   return (SCAR_M2E_U32)16u;
    if (codec_mode == (SCAR_M2E_U32)SCAR_SCI2D_CODEC_E8H_12B)          return (SCAR_M2E_U32)12u;
    if (codec_mode == (SCAR_M2E_U32)SCAR_SCI2D_CODEC_HOLO4_E8H_14B)    return (SCAR_M2E_U32)12u;
    if (codec_mode == (SCAR_M2E_U32)SCAR_SCI2D_CODEC_E8H_14B_PURE)     return (SCAR_M2E_U32)12u;
    return (SCAR_M2E_U32)0u;
}

/* Composite Gosset-E8 root codecs whose code bytes are strictly <= 240 (excludes E8H where oi in 0..255). */
SCAR_M2E_FN int scar_core_sci2d_is_twisted_e8(SCAR_M2E_U32 codec_mode) {
    return (codec_mode == (SCAR_M2E_U32)SCAR_SCI2D_CODEC_TWISTED_DUAL_E8 ||
            codec_mode == (SCAR_M2E_U32)SCAR_SCI2D_CODEC_RACE4_TWISTED_E8 ||
            codec_mode == (SCAR_M2E_U32)SCAR_SCI2D_CODEC_TWISTED_TRIPLE_E8 ||
            codec_mode == (SCAR_M2E_U32)SCAR_SCI2D_CODEC_JOINT_RACE4_E8) ? 1 : 0;
}

/* Construction-A Extended Hamming [8,4,4] 8-bit odd-orbit codecs (12 B/blk64 split-planar [oi[8],h4_pack[4]]). */
SCAR_M2E_FN int scar_core_sci2d_is_e8h(SCAR_M2E_U32 codec_mode) {
    return (codec_mode == (SCAR_M2E_U32)SCAR_SCI2D_CODEC_E8H_12B ||
            codec_mode == (SCAR_M2E_U32)SCAR_SCI2D_CODEC_HOLO4_E8H_14B) ? 1 : 0;
}

/* Construction-A Extended Hamming [8,4,4] 10-bit S8-isotropic odd-orbit codec (12 B + 2 B oi_hi2_u16 sidecar, FWHT_WIDE mandatory). */
SCAR_M2E_FN int scar_core_sci2d_is_e8h10(SCAR_M2E_U32 codec_mode) {
    return (codec_mode == (SCAR_M2E_U32)SCAR_SCI2D_CODEC_E8H_14B_PURE) ? 1 : 0;
}

/* Single-source predicate for 2-bit per-octad rotation selector sidecar at shells_offset (RACE4/JOINT_RACE4/HOLO4_E8H). */
SCAR_M2E_FN int scar_core_sci2d_has_rot_sel_u16(SCAR_M2E_U32 codec_mode) {
    return (codec_mode == (SCAR_M2E_U32)SCAR_SCI2D_CODEC_RACE4_TWISTED_E8 ||
            codec_mode == (SCAR_M2E_U32)SCAR_SCI2D_CODEC_JOINT_RACE4_E8 ||
            codec_mode == (SCAR_M2E_U32)SCAR_SCI2D_CODEC_HOLO4_E8H_14B) ? 1 : 0;
}

/* Single-source predicate for co-located uint16_t[num_blocks] sidecar at codes_offset + align64(raw_codes_bytes):
 *   - GOSSET_E8 + E8_MULTISHELL            : 2-bit radial shell index per octad
 *   - RACE4 / JOINT_RACE4 / HOLO4_E8H_14B  : 2-bit orthogonal orientation m in {0..3} per octad
 *   - E8H_14B_PURE                         : 2-bit high orbit index oi_hi2 per octad (oi = lo8 | (hi2 << 8)) */
SCAR_M2E_FN int scar_core_sci2d_has_aux_u16(SCAR_M2E_U32 codec_mode, SCAR_M2E_U32 subflags2d) {
    if (codec_mode == (SCAR_M2E_U32)SCAR_SCI2D_CODEC_GOSSET_E8 &&
        (subflags2d & (SCAR_M2E_U32)SCAR_SCI2D_SUBFLAG_E8_MULTISHELL) != (SCAR_M2E_U32)0u) {
        return 1;
    }
    if (scar_core_sci2d_is_e8h10(codec_mode) != 0) {
        return 1;
    }
    return scar_core_sci2d_has_rot_sel_u16(codec_mode);
}

/* Single-source predicate: returns 1 iff rot_sel_u16 orientation applies to octad/sub4 codes (c1, c2):
 *   - RACE4_TWISTED_E8 : active iff c2 != 0
 *   - JOINT_RACE4_E8   : active iff (c1 | c2) != 0 */
SCAR_M2E_FN int scar_core_sci2d_twisted_rot_active(
    SCAR_M2E_U32 codec_mode,
    SCAR_M2E_U32 c1,
    SCAR_M2E_U32 c2
) {
    if (codec_mode == (SCAR_M2E_U32)SCAR_SCI2D_CODEC_RACE4_TWISTED_E8) {
        return (c2 != (SCAR_M2E_U32)0u) ? 1 : 0;
    }
    if (codec_mode == (SCAR_M2E_U32)SCAR_SCI2D_CODEC_JOINT_RACE4_E8) {
        return ((c1 | c2) != (SCAR_M2E_U32)0u) ? 1 : 0;
    }
    return 0;
}

/* Number of unscaled pre-rotated Q_pl^T x planes needed in B=1 Block-GEMV orthogonal duality:
 * Dual=1 (Q0), Triple=2 (Q0..Q1), Holo4_E8H=3 (Q0..Q2), Race4/JointRace4=4 (Q0..Q3), E8H_12B/INT4/E8/D4=0. */
SCAR_M2E_FN SCAR_M2E_U32 scar_core_sci2d_twisted_extra_planes(SCAR_M2E_U32 codec_mode) {
    if (codec_mode == (SCAR_M2E_U32)SCAR_SCI2D_CODEC_TWISTED_DUAL_E8)   return (SCAR_M2E_U32)1u;
    if (codec_mode == (SCAR_M2E_U32)SCAR_SCI2D_CODEC_TWISTED_TRIPLE_E8) return (SCAR_M2E_U32)2u;
    if (codec_mode == (SCAR_M2E_U32)SCAR_SCI2D_CODEC_HOLO4_E8H_14B)     return (SCAR_M2E_U32)3u;
    if (codec_mode == (SCAR_M2E_U32)SCAR_SCI2D_CODEC_RACE4_TWISTED_E8 ||
        codec_mode == (SCAR_M2E_U32)SCAR_SCI2D_CODEC_JOINT_RACE4_E8)    return (SCAR_M2E_U32)SCAR_TWISTED_E8_MAX_EXTRA_PLANES;
    return (SCAR_M2E_U32)0u;
}

/* Deterministic FWHT_WIDE transform width: 1024 if cols%1024==0, 512 if cols%512==0, else 0 (invalid). */
SCAR_M2E_FN SCAR_M2E_U32 scar_core_sci2d_fwht_wide_width(SCAR_M2E_U32 cols) {
    if (cols >= (SCAR_M2E_U32)1024u && (cols & (SCAR_M2E_U32)1023u) == (SCAR_M2E_U32)0u) return (SCAR_M2E_U32)1024u;
    if (cols >= (SCAR_M2E_U32)512u  && (cols & (SCAR_M2E_U32)511u)  == (SCAR_M2E_U32)0u) return (SCAR_M2E_U32)512u;
    return (SCAR_M2E_U32)0u;
}

/* Single-source Block-64 -> scale-array shift, index & count for SCALE_TILE512 (0x8000u):
 * 1 shared FP16 scale per 512-col tile (8 consecutive Block-64s -> blk >> 3; exact bijection
 * because SCALE_TILE512 requires FP16_SCALES and cols >= 512 && cols % 512 == 0). */
SCAR_M2E_FN SCAR_M2E_U32 scar_core_sci2d_scale_shift(SCAR_M2E_U32 subflags2d) {
    return ((subflags2d & (SCAR_M2E_U32)SCAR_SCI2D_SUBFLAG_SCALE_TILE512) != (SCAR_M2E_U32)0u)
        ? (SCAR_M2E_U32)3u : (SCAR_M2E_U32)0u;
}

SCAR_M2E_FN SCAR_M2E_U32 scar_core_sci2d_scale_idx(SCAR_M2E_U32 blk, SCAR_M2E_U32 subflags2d) {
    return blk >> scar_core_sci2d_scale_shift(subflags2d);
}

SCAR_M2E_FN SCAR_M2E_U64 scar_core_sci2d_num_scales_u64(SCAR_M2E_U64 num_blocks, SCAR_M2E_U32 subflags2d) {
    return num_blocks >> scar_core_sci2d_scale_shift(subflags2d);
}

/* Symmetric signed INT4 [-7..+7] 4-bit two's-complement pack/unpack (LSB-first: even=lo, odd=hi;
 * nibble 0x8 (-8) is reserved/invalid so 0x00 always unpacks cleanly to (0, 0)). */
SCAR_M2E_FN SCAR_M2E_U8 scar_core_int4_pack_pair_u8(int q0, int q1) {
    if (q0 < -7) q0 = -7;
    if (q0 >  7) q0 =  7;
    if (q1 < -7) q1 = -7;
    if (q1 >  7) q1 =  7;
    SCAR_M2E_U32 lo = ((SCAR_M2E_U32)q0) & (SCAR_M2E_U32)0x0Fu;
    SCAR_M2E_U32 hi = ((SCAR_M2E_U32)q1) & (SCAR_M2E_U32)0x0Fu;
    return (SCAR_M2E_U8)(lo | (hi << (SCAR_M2E_U32)4u));
}

SCAR_M2E_FN int scar_core_int4_unpack_nibble_i32(SCAR_M2E_U32 nib4) {
    SCAR_M2E_U32 n = nib4 & (SCAR_M2E_U32)0x0Fu;
    return ((n & (SCAR_M2E_U32)0x08u) != (SCAR_M2E_U32)0u)
        ? ((int)n - 16)
        : (int)n;
}

SCAR_M2E_FN int scar_core_int4_byte_sym_valid(SCAR_M2E_U8 packed) {
    SCAR_M2E_U32 lo = ((SCAR_M2E_U32)packed) & (SCAR_M2E_U32)0x0Fu;
    SCAR_M2E_U32 hi = (((SCAR_M2E_U32)packed) >> (SCAR_M2E_U32)4u) & (SCAR_M2E_U32)0x0Fu;
    return (lo != (SCAR_M2E_U32)0x08u && hi != (SCAR_M2E_U32)0x08u) ? 1 : 0;
}

/* 64-byte alignment helper in 64-bit unsigned arithmetic (safe across C11/C++20/CUDA/Metal MSL; zero 32-bit mask truncation). */
SCAR_M2E_FN SCAR_M2E_U64 scar_core_align64_u64(SCAR_M2E_U64 n) {
    return (n + (SCAR_M2E_U64)63ULL) & ~(SCAR_M2E_U64)63ULL;
}

/* Relative byte offset of co-located FP16 block scales inside an INT4-B64 slab [rows, dim]: align64(rows * blks * 32). */
SCAR_M2E_FN SCAR_M2E_U64 scar_core_int4_blk64_scales_off(SCAR_M2E_U32 rows, SCAR_M2E_U32 dim) {
    SCAR_M2E_U64 blks = ((SCAR_M2E_U64)dim + (SCAR_M2E_U64)63ULL) >> (SCAR_M2E_U64)6u;
    return scar_core_align64_u64((SCAR_M2E_U64)rows * blks * (SCAR_M2E_U64)32ULL);
}

/* Co-located INT4-B64 slab bytes for [rows, dim]: align64(rows * blks * 32) + rows * blks * 2 (FP16 scales). */
SCAR_M2E_FN SCAR_M2E_U64 scar_core_int4_blk64_slab_bytes(SCAR_M2E_U32 rows, SCAR_M2E_U32 dim) {
    SCAR_M2E_U64 blks = ((SCAR_M2E_U64)dim + (SCAR_M2E_U64)63ULL) >> (SCAR_M2E_U64)6u;
    SCAR_M2E_U64 total_blks = (SCAR_M2E_U64)rows * blks;
    return scar_core_int4_blk64_scales_off(rows, dim) + total_blks * (SCAR_M2E_U64)2ULL;
}

/* Relative byte offset of FP16 column values inside a COL_SPIKE_FP16 section: align64(num_col_spikes * 4). */
SCAR_M2E_FN SCAR_M2E_U64 scar_core_col_spike_vals_rel_off(SCAR_M2E_U32 num_col_spikes) {
    return scar_core_align64_u64((SCAR_M2E_U64)num_col_spikes * (SCAR_M2E_U64)4ULL);
}

/* ============================================================================
 * 12. Sovereign C^1 Algebraic Gates, 2^E Positive Rates & Universal Helpers
 *     (100% Zero-Transcendental / Zero-SiLU / Overflow-Immune)
 * ============================================================================ */

#ifndef SCAR_LOG2E_F32
#define SCAR_LOG2E_F32                        1.4426950408889634f
#define SCAR_EXP2_HORNER_C1_F32               0.69314718f
#define SCAR_EXP2_HORNER_C2_F32               0.24022651f
#define SCAR_EXP2_HORNER_C3_F32               0.05550411f
#define SCAR_EXP2_HORNER_C4_F32               0.00961813f
#define SCAR_EXP2_HORNER_C5_F32               0.00133336f
#define SCAR_EXP2_HORNER_C6_F32               0.00017071f
#endif

/* Pure 2^E + degree-6 polynomial positive rate mapping for [-87, 88] (zero libm expf, strictly normal FP32). */
SCAR_M2E_FN float scar_core_c1_exp_rate_f32(float a_log) {
    float a = scar_core_sanitize_f32(a_log);
    if (a < -87.0f) return 0.0f;
    if (a >  88.0f) a = 88.0f;
    float t = a * SCAR_LOG2E_F32; /* a * log2(e) */
    int ei = (int)t;
    if ((float)ei > t) --ei;
    float f = t - (float)ei;
    if (f < 0.0f) f = 0.0f;
    if (f > 1.0f) f = 1.0f;
    if (ei < -126) ei = -126;
    if (ei >  126) ei =  126;
    float p = 1.0f + f * (SCAR_EXP2_HORNER_C1_F32 + f * (SCAR_EXP2_HORNER_C2_F32 + f * (SCAR_EXP2_HORNER_C3_F32 +
              f * (SCAR_EXP2_HORNER_C4_F32 + f * (SCAR_EXP2_HORNER_C5_F32 + f * SCAR_EXP2_HORNER_C6_F32)))));
    return scar_core_pow2_exact_f32(ei) * p;
}

/* Smooth 2^E rational logistic in [0, 1] with exact f(0)=0.5, f'(0)=0.25 and exact exponential tails (zero libm). */
SCAR_M2E_FN float scar_core_c1_logistic_f32(float x) {
    float sx = scar_core_sanitize_f32(x);
    if (sx >= 0.0f) {
        if (sx >= 87.0f) return 1.0f;
        float u = scar_core_c1_exp_rate_f32(-sx);
        return 1.0f / (1.0f + u);
    }
    if (sx <= -87.0f) return 0.0f;
    float u = scar_core_c1_exp_rate_f32(sx);
    return u / (1.0f + u);
}

/* Smooth C^1 self-gated activation x * c1_logistic(x) (zero SiLU / zero libm / -Inf*0-safe). */
SCAR_M2E_FN float scar_core_c1_x_logistic_f32(float x) {
    float sx = scar_core_sanitize_f32(x);
    return scar_core_sanitize_f32(sx * scar_core_c1_logistic_f32(sx));
}

/* FTZ-immune exact 2^E signed square root: sign(x) * sqrt(|x|), zero ad-hoc eps (C11/C++20/CUDA/MSL). */
SCAR_M2E_FN float scar_core_signed_sqrt_f32(float x) {
    float sx = scar_core_sanitize_f32(x);
    SCAR_M2E_U32 b = SCAR_M2E_F32_BITS(sx);
    SCAR_M2E_U32 mag = b & (SCAR_M2E_U32)0x7FFFFFFFu;
    if (mag == (SCAR_M2E_U32)0u) return 0.0f;
    SCAR_M2E_U32 sign = b & (SCAR_M2E_U32)0x80000000u;
    SCAR_M2E_U32 exp_u = (mag >> 23) & (SCAR_M2E_U32)0xFFu;
    int e_unb;
    SCAR_M2E_U32 norm_m;
    if (exp_u != (SCAR_M2E_U32)0u) {
        e_unb = (int)exp_u - 127;
        norm_m = mag & (SCAR_M2E_U32)0x007FFFFFu;
    } else {
        SCAR_M2E_U32 mant = mag & (SCAR_M2E_U32)0x007FFFFFu;
        SCAR_M2E_U32 lz = scar_core_clz32(mant);
        SCAR_M2E_U32 shift = lz - (SCAR_M2E_U32)8u;
        norm_m = (mant << shift) & (SCAR_M2E_U32)0x007FFFFFu;
        e_unb = -118 - (int)lz;
    }
    float m = SCAR_M2E_BITS_F32((SCAR_M2E_U32)0x3F800000u | norm_m);
    if ((e_unb & 1) != 0) {
        m *= 2.0f;
        e_unb -= 1;
    }
    float res = SCAR_M2E_SQRTF(m) * scar_core_pow2_exact_f32(e_unb / 2);
    return (sign != (SCAR_M2E_U32)0u) ? -res : res;
}

/* Cancellation-free, FTZ-immune & overflow-immune 2^E rational softpos >= 0 (max(x,0)+2*atanh(u/(2+u)), zero libm). */
SCAR_M2E_FN float scar_core_c1_softpos_f32(float x) {
    float sx = scar_core_sanitize_f32(x);
    float ax = scar_core_abs_f32(sx);
    float base = (sx > 0.0f) ? sx : 0.0f;
    if (ax >= 87.0f) return base;
    float u = scar_core_c1_exp_rate_f32(-ax);
    if (ax >= 17.0f) return base + u;
    float v = u / (2.0f + u);
    float v2 = v * v;
    float ln1p_u = 2.0f * v * (1.0f + v2 * (0.33333334f + v2 * (0.20000000f +
                   v2 * (0.14285714f + v2 * (0.11111111f + v2 * 0.09090909f)))));
    return base + ln1p_u;
}

/* Smooth 2^E exponential decay in [0, 1] for r >= 0 (zero libm expf, strictly normal FP32). */
SCAR_M2E_FN float scar_core_c1_decay_f32(float rate) {
    float r = scar_core_sanitize_f32(rate);
    if (!(r > 0.0f)) return 1.0f;
    if (r > 87.0f) return 0.0f;
    float d = scar_core_c1_exp_rate_f32(-r);
    return (d > 1.0f) ? 1.0f : d;
}

#define SCAR_TSALLIS15_VAC_SUM_CEIL_F32  (1.0f - 1.0e-5f)
#define SCAR_TSALLIS15_VAC_SUM_TRIG_F32  (1.0f + 1.0e-5f)
#define SCAR_BIORTH_DD_ABS_MIN_BITS                   0x33800000u /* 2^-24 (Law-7 48-bit DD normal floor: 0 AGX FTZ even on 24b cancel) */
#define SCAR_BIORTH_DD_ABS_MAX_BITS                   0x49742400u /* 1e6f (Law-7 48-bit DD normal ceiling for unit Biorth keys) */
/* Wave L1 (L-C): Sparse Active-Set Local Biorth (k <= 16) stateless constants & helpers (0 persistent G^{-1}, C11/C++20/CUDA/Metal MSL). */
#define SCAR_BIORTH_LOCAL_K_MAX                       16u
#define SCAR_BIORTH_LOCAL_VERIFY_MAX                  2u
/* Wave 2H-1 (Stage A-1): Bit-exact 32-bit 2^E packed Biorth key norm (9-bit biased exp [1..511] + 23-bit mantissa; 0u = exact zero). */
#define SCAR_BIORTH_KNORM_EXP_BIAS                    256u
#define SCAR_BIORTH_KNORM_EB_MIN                      108u /* e = -148 (2^-149 min subnormal -> 0.5 * 2^-148) */
#define SCAR_BIORTH_KNORM_EB_MAX                      392u /* e = +136 (covers sqrt(1024) * FLT_MAX = 2^134) */

/* Wave 2H-1: Fail-closed SPD quadratic-form bounds for g^T (K K^T + lam I)^{-1} g on unit keys (exact math: 0 <= p <= 1). */
SCAR_M2E_FN int scar_core_biorth_proj_sq_ok_f32(float p) {
    return (scar_core_isfinite_f32(p) && p >= -1.0e-4f && p <= 1.01f) ? 1 : 0;
}

/* Wave 2E-2 DRY: Squared Behrens-Scharf orthogonal residual energy admission & eviction scorers (Law-7 FTZ/overflow safe).
 * Dimensionally matches r_perp^2 = ||P_perp k||^2 against u_loo^2 = 1 / (G + lambda I)^{-1}_{mm} without sqrt compression. */
SCAR_M2E_FN float scar_core_biorth_cand_score_f32(float r_perp_sq, float s_eff) {
    float r2 = scar_core_clamp_unit_f32(r_perp_sq);
    float se = scar_core_sanitize_f32(s_eff);
    if (!(r2 > 0.0f) || !(se > 0.0f)) return 0.0f;
    return scar_core_sanitize_f32(r2 * se);
}

SCAR_M2E_FN float scar_core_biorth_slot_score_f32(float u_loo, float bsal, float age_f) {
    float u  = scar_core_clamp_unit_f32(u_loo);
    float bs = scar_core_sanitize_f32(bsal);
    float af = scar_core_clamp_unit_f32(age_f);
    if (!(u > 0.0f) || !(bs > 0.0f) || !(af > 0.0f)) return 0.0f;
    return scar_core_sanitize_f32(((u * bs) * u) * af);
}

/* Wave L1: Exact strictly-monotonic ridge Behrens-Scharf LOO uniqueness 1 / sqrt((G + lambda I)^{-1}_{mm}) in [0, 1]. */
SCAR_M2E_FN float scar_core_loo_uniqueness_f32(float inv_gram_diag) {
    if (!scar_core_isfinite_f32(inv_gram_diag) || !(inv_gram_diag > 1.0e-12f)) return 0.0f;
    return scar_core_clamp_unit_f32(1.0f / SCAR_M2E_SQRTF(inv_gram_diag));
}

/* Wave L1 (L-C): Deterministic Top-k (k <= 16) active-set insertion ordered by |g| descending, tie-break smaller slot index. */
SCAR_M2E_FN void scar_core_biorth_local_topk_insert(
#ifdef __METAL_VERSION__
    threadgroup SCAR_M2E_U32* idx,
    threadgroup float*        g_arr,
#else
    SCAR_M2E_U32* idx,
    float*        g_arr,
#endif
    SCAR_M2E_THR_PTR(SCAR_M2E_U32) io_k,
    SCAR_M2E_U32 slot,
    float g_val
) {
    float ag = scar_core_abs_f32(g_val);
    if (!scar_core_isfinite_f32(ag) || !(ag > 0.0f)) return;
    SCAR_M2E_U32 k = *io_k;
    if (k > (SCAR_M2E_U32)SCAR_BIORTH_LOCAL_K_MAX) k = (SCAR_M2E_U32)SCAR_BIORTH_LOCAL_K_MAX;
    SCAR_M2E_U32 pos = k;
    while (pos > (SCAR_M2E_U32)0u) {
        float prev_ag = scar_core_abs_f32(g_arr[pos - (SCAR_M2E_U32)1u]);
        SCAR_M2E_U32 prev_idx = idx[pos - (SCAR_M2E_U32)1u];
        if (!(ag > prev_ag || (ag == prev_ag && slot < prev_idx))) break;
        if (pos < (SCAR_M2E_U32)SCAR_BIORTH_LOCAL_K_MAX) {
            g_arr[pos] = g_arr[pos - (SCAR_M2E_U32)1u];
            idx[pos]   = prev_idx;
        }
        pos--;
    }
    if (pos < (SCAR_M2E_U32)SCAR_BIORTH_LOCAL_K_MAX) {
        g_arr[pos] = g_val;
        idx[pos]   = slot;
        if (k < (SCAR_M2E_U32)SCAR_BIORTH_LOCAL_K_MAX) k++;
        *io_k = k;
    }
}

/* Wave L1 (L-C): In-place local k x k (k <= 16, stride 16) Cholesky factorization of symmetric lower triangle G_S + lam*I. */
SCAR_M2E_FN int scar_core_biorth_local_chol_factor_f32(
#ifdef __METAL_VERSION__
    threadgroup float* L_k16,
#else
    float* L_k16,
#endif
    SCAR_M2E_U32 ke
) {
    if (ke == (SCAR_M2E_U32)0u || ke > (SCAR_M2E_U32)SCAR_BIORTH_LOCAL_K_MAX) return 0;
    for (SCAR_M2E_U32 i = (SCAR_M2E_U32)0u; i < ke; ++i) {
        SCAR_M2E_U32 ri = i * (SCAR_M2E_U32)SCAR_BIORTH_LOCAL_K_MAX;
        for (SCAR_M2E_U32 j = (SCAR_M2E_U32)0u; j <= i; ++j) {
            SCAR_M2E_U32 rj = j * (SCAR_M2E_U32)SCAR_BIORTH_LOCAL_K_MAX;
            float s = L_k16[ri + j];
            if (!scar_core_isfinite_f32(s)) return 0;
            for (SCAR_M2E_U32 m = (SCAR_M2E_U32)0u; m < j; ++m) {
                s -= L_k16[ri + m] * L_k16[rj + m];
            }
            if (i == j) {
                if (!scar_core_isfinite_f32(s) || !(s > SCAR_BIORTH_CHOL_DIAG_SQ_MIN_F32)) return 0;
                L_k16[ri + i] = SCAR_M2E_SQRTF(s);
            } else {
                float lv = s / L_k16[rj + j];
                if (!scar_core_isfinite_f32(lv)) return 0;
                L_k16[ri + j] = lv;
            }
        }
    }
    return 1;
}

/* Wave L1 (L-C): In-place local k x k (k <= 16) upper-triangular back-solve L^T w = y into yw_io
 * (descending i = ke-1..0 reads y[i] once; shared by local_chol_solve and Step 5/7 adm_L_valid fast path; fail-closed on ke > 16). */
SCAR_M2E_FN int scar_core_biorth_local_chol_backsolve_f32(
#ifdef __METAL_VERSION__
    threadgroup const float* L_k16,
    threadgroup float*       yw_io,
#else
    const float* L_k16,
    float*       yw_io,
#endif
    SCAR_M2E_U32 ke
) {
    if (ke == (SCAR_M2E_U32)0u) return 1;
    if (ke > (SCAR_M2E_U32)SCAR_BIORTH_LOCAL_K_MAX) return 0;
    for (SCAR_M2E_U32 ii = ke; ii > (SCAR_M2E_U32)0u; --ii) {
        SCAR_M2E_U32 i = ii - (SCAR_M2E_U32)1u;
        float s = yw_io[i];
        if (!scar_core_isfinite_f32(s)) return 0;
        for (SCAR_M2E_U32 m = i + (SCAR_M2E_U32)1u; m < ke; ++m) {
            s -= L_k16[m * (SCAR_M2E_U32)SCAR_BIORTH_LOCAL_K_MAX + i] * yw_io[m];
        }
        float d = L_k16[i * (SCAR_M2E_U32)SCAR_BIORTH_LOCAL_K_MAX + i];
        if (!scar_core_isfinite_f32(d) || !(d > SCAR_BIORTH_CHOL_DIAG_MIN_F32)) return 0;
        float wi = s / d;
        if (!scar_core_isfinite_f32(wi)) return 0;
        yw_io[i] = wi;
    }
    return 1;
}

/* Wave L1 (L-C): In-place local k x k (k <= 16) Cholesky triangular solve: L y = g_rhs -> proj_sq = ||y||_2^2,
 * optional in-place backward solve L^T w = y into yw_io (fail-closed on ke > 16; initializes *out_proj_sq = 0.0f). */
SCAR_M2E_FN int scar_core_biorth_local_chol_solve_f32(
#ifdef __METAL_VERSION__
    threadgroup const float* L_k16,
    threadgroup const float* g_rhs,
    threadgroup float*       yw_io,
#else
    const float* L_k16,
    const float* g_rhs,
    float*       yw_io,
#endif
    SCAR_M2E_U32 ke,
    int compute_w,
    SCAR_M2E_THR_PTR(float) out_proj_sq
) {
    *out_proj_sq = 0.0f;
    if (ke == (SCAR_M2E_U32)0u) return 1;
    if (ke > (SCAR_M2E_U32)SCAR_BIORTH_LOCAL_K_MAX) return 0;
    float proj = 0.0f;
    for (SCAR_M2E_U32 i = (SCAR_M2E_U32)0u; i < ke; ++i) {
        SCAR_M2E_U32 ri = i * (SCAR_M2E_U32)SCAR_BIORTH_LOCAL_K_MAX;
        float s = g_rhs[i];
        if (!scar_core_isfinite_f32(s)) return 0;
        for (SCAR_M2E_U32 m = (SCAR_M2E_U32)0u; m < i; ++m) {
            s -= L_k16[ri + m] * yw_io[m];
        }
        float d = L_k16[ri + i];
        if (!scar_core_isfinite_f32(d) || !(d > SCAR_BIORTH_CHOL_DIAG_MIN_F32)) return 0;
        float yi = s / d;
        if (!scar_core_isfinite_f32(yi)) return 0;
        yw_io[i] = yi;
        proj += yi * yi;
    }
    if (scar_core_biorth_proj_sq_ok_f32(proj) == 0) return 0;
    if (compute_w != 0 && scar_core_biorth_local_chol_backsolve_f32(L_k16, yw_io, ke) == 0) return 0;
    *out_proj_sq = scar_core_clamp_unit_f32(proj);
    return 1;
}

/* Wave L1 (L-C): In-place exact diagonal of (G_S + lam*I)^{-1} = ||L^{-1} e_j||_2^2 for j in [0..ke-1]
 * (0 scratch arrays: iteration j only touches d_out[j..ke-1] disjoint from finalized d_out[0..j-1]; fail-closed on ke > 16). */
SCAR_M2E_FN int scar_core_biorth_local_chol_inv_diag_f32(
#ifdef __METAL_VERSION__
    threadgroup const float* L_k16,
    threadgroup float*       d_out,
#else
    const float* L_k16,
    float*       d_out,
#endif
    SCAR_M2E_U32 ke
) {
    if (ke == (SCAR_M2E_U32)0u) return 1;
    if (ke > (SCAR_M2E_U32)SCAR_BIORTH_LOCAL_K_MAX) return 0;
    for (SCAR_M2E_U32 j = (SCAR_M2E_U32)0u; j < ke; ++j) {
        float djj = 0.0f;
        for (SCAR_M2E_U32 i = j; i < ke; ++i) {
            SCAR_M2E_U32 ri = i * (SCAR_M2E_U32)SCAR_BIORTH_LOCAL_K_MAX;
            float s = (i == j) ? 1.0f : 0.0f;
            for (SCAR_M2E_U32 m = j; m < i; ++m) {
                s -= L_k16[ri + m] * d_out[m];
            }
            float d = L_k16[ri + i];
            if (!scar_core_isfinite_f32(d) || !(d > SCAR_BIORTH_CHOL_DIAG_MIN_F32)) return 0;
            float ci = s / d;
            if (!scar_core_isfinite_f32(ci)) return 0;
            d_out[i] = ci;
            djj += ci * ci;
        }
        if (!scar_core_isfinite_f32(djj) || !(djj > SCAR_BIORTH_CHOL_DIAG_SQ_MIN_F32)) return 0;
        d_out[j] = djj;
    }
    return 1;
}

/* Wave L1 (L-C) R4: New-slot LOO uniqueness u_loo = clamp(sqrt(lam + r_perp_sq), 0, 1) (direct sqrt: monotonic across FLT_MAX, 0 div!). */
SCAR_M2E_FN float scar_core_biorth_local_new_uloo_f32(float r_perp_sq, float lam) {
    if (!scar_core_isfinite_f32(r_perp_sq) || !scar_core_isfinite_f32(lam) || !(lam > 0.0f)) return 0.0f;
    float alpha = scar_core_clamp_unit_f32(r_perp_sq) + lam;
    if (!scar_core_isfinite_f32(alpha) || !(alpha > SCAR_BIORTH_CHOL_DIAG_SQ_MIN_F32)) return 0.0f;
    if (alpha >= 1.0f) return 1.0f;
    return scar_core_clamp_unit_f32(SCAR_M2E_SQRTF(alpha));
}

/* Wave L1 (L-C): Strictly monotonic rank-1 bordered neighbor u_loo tightening (never inflates duplicates; fail-closed on extreme/NaN). */
SCAR_M2E_FN float scar_core_biorth_local_tighten_uloo_f32(
    float u_old,
    float d_old,
    float w_i,
    float alpha
) {
    float uo = scar_core_clamp_unit_f32(u_old);
    if (!scar_core_isfinite_f32(d_old) || !scar_core_isfinite_f32(w_i) || !scar_core_isfinite_f32(alpha) ||
        !(d_old > SCAR_BIORTH_CHOL_DIAG_SQ_MIN_F32) || !(alpha > SCAR_BIORTH_CHOL_DIAG_SQ_MIN_F32)) {
        return 0.0f;
    }
    float d_new = d_old + (w_i * w_i) / alpha;
    if (!scar_core_isfinite_f32(d_new) || !(d_new > SCAR_BIORTH_CHOL_DIAG_SQ_MIN_F32)) return 0.0f;
    float ut = scar_core_loo_uniqueness_f32(d_new);
    return (ut < uo) ? ut : uo;
}

/* Wave L1 (L-C) R3: Exact zero-false-negative branch-and-bound predicate for Lazy Eviction Verification
 * covering BOTH strict minima (cur_sc < sec_score -> max_sc >= min(sec_score, cand_score)) AND exact tied
 * minima (cur_sc == sec_score < cand_score -> max_sc > cur_sc, defeating equal-salience & post-poison deadlocks). */
SCAR_M2E_FN int scar_core_biorth_local_verify_worth_it_f32(
    float u_loo,
    float bsal,
    float age_f,
    float cand_score,
    float sec_score
) {
    if (!scar_core_isfinite_f32(cand_score) || !scar_core_isfinite_f32(sec_score)) return 0;
    float u = scar_core_clamp_unit_f32(u_loo);
    if (!(u < 1.0f)) return 0;
    float cur_sc = scar_core_biorth_slot_score_f32(u, bsal, age_f);
    if (!(cur_sc < cand_score) || sec_score < cur_sc) return 0;
    float max_sc = scar_core_biorth_slot_score_f32(1.0f, bsal, age_f);
    if (sec_score == cur_sc) return (max_sc > cur_sc) ? 1 : 0;
    float eff_t = (sec_score < cand_score) ? sec_score : cand_score;
    return (max_sc >= eff_t) ? 1 : 0;
}

/* Wave L2 (L-A) DRY: Single-source .uscar v2 GPU/CPU bounds guard, exact E8 centroid cosine,
 * top-m (<= 6) bucket insertion, and Tsallis-1.5 multi-probe bitmask (C11 / C++20 / CUDA / Metal MSL). */
SCAR_M2E_FN int scar_core_uscar_range_ok_u64(
    SCAR_M2E_U64 off,
    SCAR_M2E_U64 len,
    SCAR_M2E_U64 byte_len,
    SCAR_M2E_U64 align_mask
) {
    if (off < (SCAR_M2E_U64)64ULL || (off & align_mask) != (SCAR_M2E_U64)0ULL) return 0;
    if (off > byte_len || len > (byte_len - off)) return 0;
    return 1;
}

SCAR_M2E_FN SCAR_M2E_U32 scar_core_uscar_e8_code_n2_u32(SCAR_M2E_U32 cd) {
    if (cd == (SCAR_M2E_U32)0u) return (SCAR_M2E_U32)0u;
    return (cd <= (SCAR_M2E_U32)240u) ? (SCAR_M2E_U32)8u : (SCAR_M2E_U32)18u;
}

SCAR_M2E_FN float scar_core_uscar_e8_cos_from_dot_f32(float dot_c, SCAR_M2E_U32 n2_int) {
    if (n2_int == (SCAR_M2E_U32)0u || !scar_core_isfinite_f32(dot_c)) return -SCAR_M2E_FLT_MAX;
    float c = dot_c / SCAR_M2E_SQRTF((float)n2_int);
    return scar_core_isfinite_f32(c) ? c : -SCAR_M2E_FLT_MAX;
}

SCAR_M2E_FN void scar_core_uscar_bkt_topk_insert(
    SCAR_M2E_THR_PTR(SCAR_M2E_U32) top_b,
    SCAR_M2E_THR_PTR(float)        top_s,
    SCAR_M2E_THR_PTR(SCAR_M2E_U32) io_k,
    SCAR_M2E_U32                   cap,
    SCAR_M2E_U32                   bkt_id,
    float                          score
) {
    if (bkt_id == (SCAR_M2E_U32)0xFFFFFFFFu || !scar_core_isfinite_f32(score) || cap == (SCAR_M2E_U32)0u) return;
    if (cap > (SCAR_M2E_U32)SCAR_USCAR_TOP_M_MAX) cap = (SCAR_M2E_U32)SCAR_USCAR_TOP_M_MAX;
    SCAR_M2E_U32 k = *io_k;
    if (k > cap) k = cap;
    SCAR_M2E_U32 pos = k;
    while (pos > (SCAR_M2E_U32)0u) {
        float prev_s = top_s[pos - (SCAR_M2E_U32)1u];
        SCAR_M2E_U32 prev_b = top_b[pos - (SCAR_M2E_U32)1u];
        if (score > prev_s || (score == prev_s && bkt_id < prev_b)) {
            if (pos < cap) {
                top_s[pos] = prev_s;
                top_b[pos] = prev_b;
            }
            pos--;
        } else {
            break;
        }
    }
    if (pos < cap) {
        top_s[pos] = score;
        top_b[pos] = bkt_id;
        if (k < cap) *io_k = k + (SCAR_M2E_U32)1u;
    }
}

SCAR_M2E_FN SCAR_M2E_U32 scar_core_uscar_bkt_tsallis_mask_u32(
    SCAR_M2E_THR_PTR(const float) top_s,
    SCAR_M2E_U32                  k
) {
    if (k == (SCAR_M2E_U32)0u) return (SCAR_M2E_U32)0u;
    if (k > (SCAR_M2E_U32)SCAR_USCAR_TOP_M_MAX) k = (SCAR_M2E_U32)SCAR_USCAR_TOP_M_MAX;
    if (k == (SCAR_M2E_U32)1u) return (SCAR_M2E_U32)1u;
    float z[SCAR_USCAR_TOP_M_MAX];
    float p[SCAR_USCAR_TOP_M_MAX];
    for (SCAR_M2E_U32 i = (SCAR_M2E_U32)0u; i < k; ++i) {
        z[i] = SCAR_USCAR_BKT_TSALLIS_BETA_F32 * scar_core_sanitize_f32(top_s[i]);
        p[i] = 0.0f;
    }
    scar_core_tsallis15_probs_small_f32(z, p, (int)k);
    SCAR_M2E_U32 mask = (SCAR_M2E_U32)1u; /* Top-1 always probed */
    for (SCAR_M2E_U32 i = (SCAR_M2E_U32)1u; i < k; ++i) {
        if (p[i] > 0.0f) mask |= ((SCAR_M2E_U32)1u << i);
    }
    return mask;
}

/* Wave 2J-1b DRY: Exact 1-pass closed-form Tsallis-1.5 pre-cap_gain epistemic vacuum helpers (28x cheaper than a 2nd bisection!).
 * Identity: for shifted logits u_i = z_i - zmax <= 0 and kappa in (0, 1], p_max < kappa <=> tau* > -2*sqrt(kappa)
 * <=> sum_i max(0.5*(z_i - zmax) + sqrt(kappa), 0)^2 > 1.0f. Uses 0.5*z - 0.5*zmax to prevent +-FLT_MAX overflow. */
SCAR_M2E_FN float scar_core_tsallis15_vac_sqrt_k_f32(float vacuum_kappa) {
    float vk = scar_core_sanitize_f32(vacuum_kappa);
    SCAR_M2E_U32 vb = SCAR_M2E_F32_BITS(vk);
    if ((vb & (SCAR_M2E_U32)0x7FFFFFFFu) == (SCAR_M2E_U32)0u ||
        (vb & (SCAR_M2E_U32)0x80000000u) != (SCAR_M2E_U32)0u) return 0.0f;
    if (vk > 1.0f) return 2.0f;
    return scar_core_signed_sqrt_f32(vk);
}

SCAR_M2E_FN float scar_core_tsallis15_vac_term_f32(float z, float zmax, float sqrt_k) {
    if (!scar_core_isfinite_f32(sqrt_k) || !(sqrt_k > 0.0f)) return 0.0f;
    float u = (0.5f * z - 0.5f * zmax) + sqrt_k;
    if (!(u > 0.0f)) return 0.0f;
    if (u > 16.0f) u = 16.0f;
    return u * u;
}

SCAR_M2E_FN int scar_core_tsallis15_vac_allows_cap_gain_f32(float s_vac) {
    return (scar_core_isfinite_f32(s_vac) && s_vac <= SCAR_TSALLIS15_VAC_SUM_CEIL_F32) ? 1 : 0;
}

/* Wave 1A DRY: Temperature-invariant raw T=1.0 Top-8 epistemic vacuum trigger (0 B VRAM, 0 false positives).
 * Theorem: For raw Top-K (K <= 8) logits, sum_{i<K} max(0.5*(z_i - zmax) + sqrt(k), 0)^2 <= F_V(-2*sqrt(k)),
 * so sum > SCAR_TSALLIS15_VAC_SUM_TRIG_F32 (1 + 1e-5) guarantees p_max^V(T=1) < vacuum_kappa unconditionally, with exact
 * equivalence whenever |S(T=1)| <= 8. On trigger, solves exact small Tsallis-1.5 on the <= 8 raw logits so callers preserve
 * the invariant (is_vacuum == 1 && max_prob < vacuum_kappa). */
SCAR_M2E_FN int scar_core_tsallis15_raw_top8_vac_triggers_f32(
    SCAR_M2E_THR_PTR(const float) top8_raw,
    SCAR_M2E_U32                  n_top,
    float                         vacuum_kappa,
    SCAR_M2E_THR_PTR(float)       out_raw_maxp_opt,
    SCAR_M2E_THR_PTR(SCAR_M2E_U32) out_raw_supp_opt
) {
    float sqrt_k = scar_core_tsallis15_vac_sqrt_k_f32(vacuum_kappa);
    if (!(sqrt_k > 0.0f)) return 0;
    if (n_top == (SCAR_M2E_U32)0u || top8_raw == 0 || !scar_core_isfinite_f32(top8_raw[0])) {
        if (out_raw_maxp_opt != 0) *out_raw_maxp_opt = 0.0f;
        if (out_raw_supp_opt != 0) *out_raw_supp_opt = (SCAR_M2E_U32)0u;
        return 1;
    }
    SCAR_M2E_U32 lim = (n_top < (SCAR_M2E_U32)SCAR_CAP_MARGIN_TOP_K) ? n_top : (SCAR_M2E_U32)SCAR_CAP_MARGIN_TOP_K;
    float z_loc[SCAR_CAP_MARGIN_TOP_K];
    float zmax = top8_raw[0];
    z_loc[0] = zmax;
    for (SCAR_M2E_U32 i = (SCAR_M2E_U32)1u; i < lim; ++i) {
        float zi = top8_raw[i];
        if (!scar_core_isfinite_f32(zi)) {
            if (out_raw_maxp_opt != 0) *out_raw_maxp_opt = 0.0f;
            if (out_raw_supp_opt != 0) *out_raw_supp_opt = (SCAR_M2E_U32)0u;
            return 1;
        }
        z_loc[i] = zi;
        if (zi > zmax) zmax = zi;
    }
    float s_vac = 0.0f;
    for (SCAR_M2E_U32 i = (SCAR_M2E_U32)0u; i < lim; ++i) {
        s_vac += scar_core_tsallis15_vac_term_f32(z_loc[i], zmax, sqrt_k);
    }
    if (!scar_core_isfinite_f32(s_vac) || !(s_vac > SCAR_TSALLIS15_VAC_SUM_TRIG_F32)) return 0;

    float p_loc[SCAR_CAP_MARGIN_TOP_K];
    if (lim == (SCAR_M2E_U32)1u) {
        p_loc[0] = 1.0f;
    } else {
        scar_core_tsallis15_probs_small_f32(z_loc, p_loc, (int)lim);
    }
    float maxp = 0.0f;
    SCAR_M2E_U32 supp = (SCAR_M2E_U32)0u;
    for (SCAR_M2E_U32 i = (SCAR_M2E_U32)0u; i < lim; ++i) {
        if (p_loc[i] > 0.0f) {
            supp++;
            if (p_loc[i] > maxp) maxp = p_loc[i];
        }
    }
    if (out_raw_maxp_opt != 0) *out_raw_maxp_opt = maxp;
    if (out_raw_supp_opt != 0) *out_raw_supp_opt = supp;
    return 1;
}

#define SCAR_CS_BALL_EPS_F32                1.0e-4f
#define SCAR_CS_PRUNE_MARGIN_F32            1.0e-3f
#define SCAR_CS_SAT_CEIL_F32                1.0e37f

/* Wave 2D-4 DRY: Provably 0.0-ULP fail-closed Cauchy-Schwarz upper bound on scale * <q, k_j> for k_j in ball(c, r_nope, r_rot).
 * Includes c_norm anti-cancellation error guard, rejects saturated dot >= 1e37, and rejects subnormal operands (AGX FTZ safety). */
SCAR_M2E_FN float scar_core_cs_ball_upper_bound_f32(
    float dot_q_c,
    float q_nope_norm,
    float r_nope,
    float q_rot_norm,
    float r_rot,
    float c_norm,
    float scale
) {
    float pos_inf = SCAR_M2E_BITS_F32((SCAR_M2E_U32)0x7F800000u);
    SCAR_M2E_U32 b_dc = SCAR_M2E_F32_BITS(dot_q_c)     & (SCAR_M2E_U32)0x7FFFFFFFu;
    SCAR_M2E_U32 b_qn = SCAR_M2E_F32_BITS(q_nope_norm) & (SCAR_M2E_U32)0x7FFFFFFFu;
    SCAR_M2E_U32 b_rn = SCAR_M2E_F32_BITS(r_nope)      & (SCAR_M2E_U32)0x7FFFFFFFu;
    SCAR_M2E_U32 b_qr = SCAR_M2E_F32_BITS(q_rot_norm)  & (SCAR_M2E_U32)0x7FFFFFFFu;
    SCAR_M2E_U32 b_rr = SCAR_M2E_F32_BITS(r_rot)       & (SCAR_M2E_U32)0x7FFFFFFFu;
    SCAR_M2E_U32 b_cn = SCAR_M2E_F32_BITS(c_norm)      & (SCAR_M2E_U32)0x7FFFFFFFu;
    SCAR_M2E_U32 b_sc = SCAR_M2E_F32_BITS(scale)       & (SCAR_M2E_U32)0x7FFFFFFFu;
    const SCAR_M2E_U32 sub_lim = (SCAR_M2E_U32)0x00800000u;
    if ((b_dc != 0u && b_dc < sub_lim) || (b_qn != 0u && b_qn < sub_lim) ||
        (b_rn != 0u && b_rn < sub_lim) || (b_qr != 0u && b_qr < sub_lim) ||
        (b_rr != 0u && b_rr < sub_lim) || (b_cn != 0u && b_cn < sub_lim) ||
        (b_sc != 0u && b_sc < sub_lim)) {
        return pos_inf;
    }
    if (!scar_core_isfinite_f32(dot_q_c)     || scar_core_abs_f32(dot_q_c) >= SCAR_CS_SAT_CEIL_F32 ||
        !scar_core_isfinite_f32(q_nope_norm) || q_nope_norm < 0.0f ||
        !scar_core_isfinite_f32(r_nope)      || r_nope      < 0.0f ||
        !scar_core_isfinite_f32(q_rot_norm)  || q_rot_norm  < 0.0f ||
        !scar_core_isfinite_f32(r_rot)       || r_rot       < 0.0f ||
        !scar_core_isfinite_f32(c_norm)      || c_norm      < 0.0f ||
        !scar_core_isfinite_f32(scale)       || !(scale     > 0.0f)) {
        return pos_inf;
    }
    float q_norm_ub = q_nope_norm + q_rot_norm;
    float rad_term  = q_nope_norm * r_nope + q_rot_norm * r_rot;
    float err_term  = SCAR_CS_BALL_EPS_F32 * (scar_core_abs_f32(dot_q_c) + q_norm_ub * c_norm + 1.0f);
    float raw_ub    = dot_q_c + rad_term * (1.0f + SCAR_CS_BALL_EPS_F32) + err_term;
    float ub        = raw_ub * scale;
    return scar_core_isfinite_f32(ub) ? ub : pos_inf;
}

/* Wave 2D-4 DRY: Fail-closed exact Tsallis-1.5 block pruning predicate (shared by SCache & ScarPhysicalSCacheO1).
 * Returns 1 iff upper_bound + (1e-3 + 1e-4 * max(|upper_bound|, |tau_lb|)) < tau_lb (guaranteeing p_j == 0.0f for all j in B). */
SCAR_M2E_FN int scar_core_tsallis15_can_prune_f32(float upper_bound, float tau_lb) {
    if (!scar_core_isfinite_f32(upper_bound) || !scar_core_isfinite_f32(tau_lb)) return 0;
    float abs_u = scar_core_abs_f32(upper_bound);
    float abs_t = scar_core_abs_f32(tau_lb);
    float mag   = (abs_u >= abs_t) ? abs_u : abs_t;
    float mrg   = SCAR_CS_PRUNE_MARGIN_F32 + SCAR_CS_BALL_EPS_F32 * mag;
    if (!scar_core_isfinite_f32(mrg)) return 0;
    float lim   = upper_bound + mrg;
    if (!scar_core_isfinite_f32(lim)) return 0;
    return (lim < tau_lb) ? 1 : 0;
}

/* Wave 2D-3/2E-2/2G-2/2H-2 DRY: Complete 7-character orthogonal H_8 Walsh-Rademacher router signs for Multi-Bucket Biorth
 * (K_b in {1,2,4,8,16,32,64,128}). Masks {0x55, 0xAA, 0xFF, 0x33, 0x66, 0x11, 0x44} reduce mod 8 to {5, 2, 7, 3, 6, 1, 4} —
 * all 7 non-zero elements of Z_2^3 \ {0}, strictly zero-mean & pairwise orthogonal over every 8-element block (hd >= 8,
 * zero PRNG, zero learnable router, 0.0-ULP identical across C99 / Metal / CUDA; kb <= 32 bit-identical to 2G-2). */
SCAR_M2E_FN float scar_core_walsh_mask8_f32(SCAR_M2E_U32 c, SCAR_M2E_U32 mask8) {
    SCAR_M2E_U32 v = c & mask8 & (SCAR_M2E_U32)0xFFu;
    v ^= (v >> (SCAR_M2E_U32)4u);
    v ^= (v >> (SCAR_M2E_U32)2u);
    v ^= (v >> (SCAR_M2E_U32)1u);
    return ((v & (SCAR_M2E_U32)1u) != (SCAR_M2E_U32)0u) ? -1.0f : 1.0f;
}

SCAR_M2E_FN float scar_core_walsh_sign0_f32(SCAR_M2E_U32 c) {
    return scar_core_walsh_mask8_f32(c, (SCAR_M2E_U32)0x55u);
}

SCAR_M2E_FN float scar_core_walsh_sign1_f32(SCAR_M2E_U32 c) {
    return scar_core_walsh_mask8_f32(c, (SCAR_M2E_U32)0xAAu);
}

SCAR_M2E_FN float scar_core_walsh_sign2_f32(SCAR_M2E_U32 c) {
    return scar_core_walsh_mask8_f32(c, (SCAR_M2E_U32)0xFFu);
}

SCAR_M2E_FN float scar_core_walsh_sign3_f32(SCAR_M2E_U32 c) {
    return scar_core_walsh_mask8_f32(c, (SCAR_M2E_U32)0x33u);
}

SCAR_M2E_FN float scar_core_walsh_sign4_f32(SCAR_M2E_U32 c) {
    return scar_core_walsh_mask8_f32(c, (SCAR_M2E_U32)0x66u);
}

SCAR_M2E_FN float scar_core_walsh_sign5_f32(SCAR_M2E_U32 c) {
    return scar_core_walsh_mask8_f32(c, (SCAR_M2E_U32)0x11u);
}

SCAR_M2E_FN float scar_core_walsh_sign6_f32(SCAR_M2E_U32 c) {
    return scar_core_walsh_mask8_f32(c, (SCAR_M2E_U32)0x44u);
}

/* Wave 2D-3 DRY: Overflow-free Component-7 exact top-8 cap margin m_8 = top1 - mean(top1..top_k) (k <= 8)
 * and adaptive inverse temperature inv_T_eff = inv_T_0 * (1 + clamp(cap_gain, 0, 4) / (1 + 6 * m_8)). */
SCAR_M2E_FN float scar_core_top8_margin_term_f32(float top0, float top_j, SCAR_M2E_U32 k_cap) {
    if (k_cap <= (SCAR_M2E_U32)1u) return 0.0f;
    float t0 = scar_core_sanitize_f32(top0);
    float tj = scar_core_sanitize_f32(top_j);
    float d  = 0.5f * t0 - 0.5f * tj;
    if (!(d > 0.0f)) return 0.0f;
    return d / (float)k_cap;
}

SCAR_M2E_FN float scar_core_top8_margin_finish_f32(float half_avg_diff) {
    float h = scar_core_sanitize_f32(half_avg_diff);
    if (!(h > 0.0f)) return 0.0f;
    return scar_core_sanitize_f32(h * 2.0f);
}

SCAR_M2E_FN float scar_core_adaptive_inv_temp_f32(float inv_temp_base, float cap_gain, float m8) {
    float it0 = scar_core_sanitize_f32(inv_temp_base);
    if (!(it0 > 0.0f)) return 1.0f;
    float cg = scar_core_sanitize_f32(cap_gain);
    if (!(cg > 0.0f)) return it0;
    if (cg > SCAR_CAP_GAIN_MAX_F32) cg = SCAR_CAP_GAIN_MAX_F32;
    float m = scar_core_sanitize_f32(m8);
    if (!(m > 0.0f)) m = 0.0f;
    float den = 1.0f + SCAR_CAP_MARGIN_SLOPE_F32 * m;
    if (!scar_core_isfinite_f32(den) || !(den >= 1.0f)) return it0;
    float eff = it0 * (1.0f + cg / den);
    return (scar_core_isfinite_f32(eff) && eff > 0.0f) ? eff : it0;
}

/* Wave 2D-2 DRY: Pure-integer-bit Law-7 IEEE-754 ldexp(x, e) (zero FP32 multiplies -> 100% Apple AGX DAZ/FTZ-immune
 * across subnormals 2^-149 .. FLT_MAX; NaN -> +0.0f, overflow clamped to +-FLT_MAX, exact RNE subnormal rounding). */
SCAR_M2E_FN float scar_core_ldexp_bits_f32(float x, int e) {
    SCAR_M2E_U32 u    = SCAR_M2E_F32_BITS(x);
    SCAR_M2E_U32 sign = u & (SCAR_M2E_U32)0x80000000u;
    SCAR_M2E_U32 mag  = u & (SCAR_M2E_U32)0x7FFFFFFFu;
    if (mag == (SCAR_M2E_U32)0u || mag > (SCAR_M2E_U32)0x7F800000u) return 0.0f;
    if (mag == (SCAR_M2E_U32)0x7F800000u) return SCAR_M2E_BITS_F32(sign | (SCAR_M2E_U32)0x7F7FFFFFu);
    int be = (int)(mag >> 23);
    SCAR_M2E_U32 mant = mag & (SCAR_M2E_U32)0x007FFFFFu;
    if (be == 0) {
        int lz = (int)scar_core_clz32(mant); /* in [9..31] */
        int sh = lz - 8;                     /* in [1..23] */
        mant = (mant << sh) & (SCAR_M2E_U32)0x007FFFFFu;
        be = 1 - sh;                         /* in [-22..0] */
    }
    if (e > 512)  return SCAR_M2E_BITS_F32(sign | (SCAR_M2E_U32)0x7F7FFFFFu);
    if (e < -512) return 0.0f;
    int nbe = be + e;
    if (nbe >= 255) return SCAR_M2E_BITS_F32(sign | (SCAR_M2E_U32)0x7F7FFFFFu);
    if (nbe >= 1)   return SCAR_M2E_BITS_F32(sign | ((SCAR_M2E_U32)nbe << 23) | mant);
    int rsh = 1 - nbe; /* >= 1 */
    if (rsh > 24) return 0.0f;
    SCAR_M2E_U32 sig      = (SCAR_M2E_U32)0x00800000u | mant;
    SCAR_M2E_U32 q        = sig >> rsh;
    SCAR_M2E_U32 rem      = sig & (((SCAR_M2E_U32)1u << rsh) - (SCAR_M2E_U32)1u);
    SCAR_M2E_U32 half_lsb = (SCAR_M2E_U32)1u << (rsh - 1);
    if (rem > half_lsb || (rem == half_lsb && (q & (SCAR_M2E_U32)1u) != (SCAR_M2E_U32)0u)) q += (SCAR_M2E_U32)1u;
    return (q != (SCAR_M2E_U32)0u) ? SCAR_M2E_BITS_F32(sign | q) : 0.0f;
}

SCAR_M2E_FN int scar_core_f32_amax_exp_from_bits(SCAR_M2E_U32 amax_bits) {
    SCAR_M2E_U32 mag = amax_bits & (SCAR_M2E_U32)0x7FFFFFFFu;
    if (mag == (SCAR_M2E_U32)0u || mag > (SCAR_M2E_U32)0x7F800000u) return 0;
    if (mag == (SCAR_M2E_U32)0x7F800000u) mag = (SCAR_M2E_U32)0x7F7FFFFFu;
    SCAR_M2E_U32 raw_exp = mag >> 23;
    return (raw_exp != (SCAR_M2E_U32)0u)
        ? ((int)raw_exp - 126)
        : (-117 - (int)scar_core_clz32(mag));
}

/* Wave 2G-2 DRY: Law-7 AGX-FTZ/overflow-immune 2^E amax-prescaled cosine similarity for Biorth value-guarded dedup
 * (shared verbatim across C11 / C++20 / CUDA / Metal MSL; both-zero -> 1.0f, one-zero -> 0.0f, NaN-sanitized). */
SCAR_M2E_FN float scar_core_vec_cos_2e_f32(
#ifdef __METAL_VERSION__
    device const float* a,
    device const float* b,
#else
    const float* a,
    const float* b,
#endif
    SCAR_M2E_U32 len
) {
    SCAR_M2E_U32 ma = (SCAR_M2E_U32)0u, mb = (SCAR_M2E_U32)0u;
    for (SCAR_M2E_U32 c = (SCAR_M2E_U32)0u; c < len; ++c) {
        SCAR_M2E_U32 ua = SCAR_M2E_F32_BITS(scar_core_sanitize_f32(a[c])) & (SCAR_M2E_U32)0x7FFFFFFFu;
        SCAR_M2E_U32 ub = SCAR_M2E_F32_BITS(scar_core_sanitize_f32(b[c])) & (SCAR_M2E_U32)0x7FFFFFFFu;
        if (ua > ma) ma = ua;
        if (ub > mb) mb = ub;
    }
    if (ma == (SCAR_M2E_U32)0u && mb == (SCAR_M2E_U32)0u) return 1.0f;
    if (ma == (SCAR_M2E_U32)0u || mb == (SCAR_M2E_U32)0u) return 0.0f;
    int ea = scar_core_f32_amax_exp_from_bits(ma);
    int eb = scar_core_f32_amax_exp_from_bits(mb);
    float dot = 0.0f, na2 = 0.0f, nb2 = 0.0f;
    for (SCAR_M2E_U32 c = (SCAR_M2E_U32)0u; c < len; ++c) {
        float sa = scar_core_ldexp_bits_f32(scar_core_sanitize_f32(a[c]), -ea);
        float sb = scar_core_ldexp_bits_f32(scar_core_sanitize_f32(b[c]), -eb);
        dot += sa * sb;
        na2 += sa * sa;
        nb2 += sb * sb;
    }
    float den = SCAR_M2E_SQRTF(na2) * SCAR_M2E_SQRTF(nb2);
    if (!scar_core_isfinite_f32(den) || !(den > 0.0f)) return 0.0f;
    float cs = dot / den;
    if (!scar_core_isfinite_f32(cs)) return 0.0f;
    if (cs > 1.0f) return 1.0f;
    if (cs < -1.0f) return -1.0f;
    return cs;
}

/* Stage B-2 DRY (H1): Finite-sanitized FP16 -> FP32 decode (NaN/Inf -> 0.0f, AGX subnormal FTZ-immune). */
SCAR_M2E_FN float scar_core_f16_bits_to_f32_finite(SCAR_M2E_U32 h_bits) {
    SCAR_M2E_U32 h = h_bits & (SCAR_M2E_U32)0xFFFFu;
    if ((h & (SCAR_M2E_U32)SCAR_FP16_EXP_MASK) == (SCAR_M2E_U32)SCAR_FP16_EXP_MASK) return 0.0f;
#ifdef __METAL_VERSION__
    if ((h & (SCAR_M2E_U32)SCAR_FP16_EXP_MASK) != (SCAR_M2E_U32)0u) return float(as_type<half>((ushort)h));
#endif
    return scar_core_f16_bits_to_f32(h);
}

/* Wave 2H-2 DRY: Law-7 scale-invariant 2^E cosine similarity between FP32 vector a and 2^E-FP16 stored vector b_f16
 * (the common 2^ve > 0 scale cancels identically in cosine; shared verbatim across C11 / C++20 / CUDA / Metal MSL). */
SCAR_M2E_FN float scar_core_vec_cos_2e_f32_f16(
#ifdef __METAL_VERSION__
    device const float* a,
    device const ushort* b_f16,
#else
    const float* a,
    const uint16_t* b_f16,
#endif
    SCAR_M2E_U32 len
) {
    SCAR_M2E_U32 ma = (SCAR_M2E_U32)0u, mb = (SCAR_M2E_U32)0u;
    for (SCAR_M2E_U32 c = (SCAR_M2E_U32)0u; c < len; ++c) {
        SCAR_M2E_U32 ua = SCAR_M2E_F32_BITS(scar_core_sanitize_f32(a[c])) & (SCAR_M2E_U32)0x7FFFFFFFu;
        float bf = scar_core_f16_bits_to_f32_finite((SCAR_M2E_U32)b_f16[c]);
        SCAR_M2E_U32 ub = SCAR_M2E_F32_BITS(bf) & (SCAR_M2E_U32)0x7FFFFFFFu;
        if (ua > ma) ma = ua;
        if (ub > mb) mb = ub;
    }
    if (ma == (SCAR_M2E_U32)0u && mb == (SCAR_M2E_U32)0u) return 1.0f;
    if (ma == (SCAR_M2E_U32)0u || mb == (SCAR_M2E_U32)0u) return 0.0f;
    int ea = scar_core_f32_amax_exp_from_bits(ma);
    int eb = scar_core_f32_amax_exp_from_bits(mb);
    float dot = 0.0f, na2 = 0.0f, nb2 = 0.0f;
    for (SCAR_M2E_U32 c = (SCAR_M2E_U32)0u; c < len; ++c) {
        float sa = scar_core_ldexp_bits_f32(scar_core_sanitize_f32(a[c]), -ea);
        float bf = scar_core_f16_bits_to_f32_finite((SCAR_M2E_U32)b_f16[c]);
        float sb = scar_core_ldexp_bits_f32(bf, -eb);
        dot += sa * sb;
        na2 += sa * sa;
        nb2 += sb * sb;
    }
    float den = SCAR_M2E_SQRTF(na2) * SCAR_M2E_SQRTF(nb2);
    if (!scar_core_isfinite_f32(den) || !(den > 0.0f)) return 0.0f;
    float cs = dot / den;
    if (!scar_core_isfinite_f32(cs)) return 0.0f;
    if (cs > 1.0f) return 1.0f;
    if (cs < -1.0f) return -1.0f;
    return cs;
}

/* Tsallis-1.5 K-simplex centroid curvature alignment (1 / sqrt(K) for K >= 2, else 1.0). */
SCAR_M2E_FN float scar_core_tsallis15_simplex_inv_temp_f32(SCAR_M2E_U32 k) {
    if (k < (SCAR_M2E_U32)2u) return 1.0f;
    return 1.0f / SCAR_M2E_SQRTF((float)k);
}

/* Effective Component-5 planar SO(2) phase dim for an SCache head: min(cfg_dim, head_dim) rounded down to even. */
SCAR_M2E_FN SCAR_M2E_U32 scar_core_so2_eff_dim(SCAR_M2E_U32 cfg_so2_dim, SCAR_M2E_U32 head_dim) {
    if (cfg_so2_dim == (SCAR_M2E_U32)0u || head_dim < (SCAR_M2E_U32)2u) return (SCAR_M2E_U32)0u;
    SCAR_M2E_U32 d = (cfg_so2_dim < head_dim) ? cfg_so2_dim : head_dim;
    return d & ~(SCAR_M2E_U32)1u;
}

/* Natural zero-preserving spherical saturation radius sigma_0 = 1e-3 for 2^E multi-head norms
 * (smoothly damps silent heads with RMS ~ 1e-5 instead of amplifying noise by 60,000x). */
#define SCAR_SAT_RADIUS_F32 1.0e-3f

/* Computes 1 / sqrt(mean_sq_y + (sigma_0 * 2^(-scale_exp))^2) in 2^E-scaled coordinates y = x * 2^(-scale_exp).
 * 100% overflow-, underflow- & Metal AGX FTZ-immune across all finite mean_sq_y and scale_exp in [INT_MIN, INT_MAX]. */
SCAR_M2E_FN float scar_core_sat_inv_rms_2e_f32(float mean_sq_y, int scale_exp) {
    float ms = scar_core_sanitize_f32(mean_sq_y);
    SCAR_M2E_U32 ms_bits = SCAR_M2E_F32_BITS(ms);
    if (ms_bits == (SCAR_M2E_U32)0u || (ms_bits & (SCAR_M2E_U32)0x80000000u) != (SCAR_M2E_U32)0u) return 0.0f;
    if (scale_exp >= 20) {
        if (ms >= 1.0e-10f) {
            float r = SCAR_M2E_SQRTF(ms);
            return (r > 0.0f && scar_core_isfinite_f32(r)) ? scar_core_sanitize_f32(1.0f / r) : 0.0f;
        }
        /* Small/subnormal ms (< 1e-10): FTZ-immune 2^E sqrt + exact hypot blend with sigma_y (zero 19->20 jump!). */
        float r_ms = scar_core_signed_sqrt_f32(ms);
        if (!(r_ms > 0.0f)) return 0.0f;
        if (scale_exp >= 116) return scar_core_sanitize_f32(1.0f / r_ms);
        float sig_y = SCAR_SAT_RADIUS_F32 * scar_core_pow2_exact_f32(-scale_exp);
        float hi = (r_ms >= sig_y) ? r_ms : sig_y;
        float lo = (r_ms >= sig_y) ? sig_y : r_ms;
        float u  = lo / hi;
        return scar_core_sanitize_f32((1.0f / hi) / SCAR_M2E_SQRTF(1.0f + u * u));
    }
    if (scale_exp <= -30) {
        if (scale_exp <= -136) return 0.0f;
        /* Split 2^scale_exp = 2^(-10) * 2^(scale_exp + 10) so both powers stay strictly normal in [-125, -10]. */
        float base = (1000.0f * scar_core_pow2_exact_f32(-10)) * scar_core_pow2_exact_f32(scale_exp + 10);
        if (ms <= 16.0f) return base;
        float sb = SCAR_M2E_SQRTF(ms) * base;
        if (!scar_core_isfinite_f32(sb)) return 0.0f;
        if (sb >= 1.0e4f) return base / sb;
        return base / SCAR_M2E_SQRTF(1.0f + sb * sb);
    }
    float sig_y  = SCAR_SAT_RADIUS_F32 * scar_core_pow2_exact_f32(-scale_exp);
    float sig_sq = sig_y * sig_y;
    float den    = ms + sig_sq;
    if (!scar_core_isfinite_f32(den) || !(den > 0.0f)) {
        float s_ms = ms * scar_core_pow2_exact_f32(-64);
        float r = SCAR_M2E_SQRTF(s_ms);
        return (r > 0.0f && scar_core_isfinite_f32(r)) ? (scar_core_pow2_exact_f32(-32) / r) : 0.0f;
    }
    float r = SCAR_M2E_SQRTF(den);
    return (r > 0.0f && scar_core_isfinite_f32(r)) ? scar_core_sanitize_f32(1.0f / r) : 0.0f;
}

SCAR_M2E_FN int scar_core_f32_bits_is_pos_finite(SCAR_M2E_U32 u) {
    return ((u & (SCAR_M2E_U32)0x80000000u) == (SCAR_M2E_U32)0u &&
            u != (SCAR_M2E_U32)0u &&
            (u & (SCAR_M2E_U32)0x7F800000u) != (SCAR_M2E_U32)0x7F800000u) ? 1 : 0;
}

SCAR_M2E_FN int scar_core_f32_bits_is_nonzero_finite(SCAR_M2E_U32 u) {
    SCAR_M2E_U32 ax = u & (SCAR_M2E_U32)0x7FFFFFFFu;
    return (ax != (SCAR_M2E_U32)0u && (ax & (SCAR_M2E_U32)0x7F800000u) != (SCAR_M2E_U32)0x7F800000u) ? 1 : 0;
}

/* Stage B-2 DRY (H1): Pure-integer sNaN-safe, AGX-FTZ-immune IEEE-754 frexp from binary32 bits.
 * Returns m in (-1, -0.5] U [0.5, 1) with x = m * 2^(*out_e); returns 0.0f and *out_e = 0 on +-0/Inf/NaN. */
SCAR_M2E_FN float scar_core_frexp_ieee_bits(SCAR_M2E_U32 u, SCAR_M2E_THR_PTR(int) out_e) {
    SCAR_M2E_U32 sign = u & (SCAR_M2E_U32)0x80000000u;
    SCAR_M2E_U32 mag  = u & (SCAR_M2E_U32)0x7FFFFFFFu;
    SCAR_M2E_U32 raw_exp = mag >> (SCAR_M2E_U32)23u;
    if (mag == (SCAR_M2E_U32)0u || raw_exp == (SCAR_M2E_U32)0xFFu) {
        *out_e = 0;
        return 0.0f;
    }
    SCAR_M2E_U32 mant = mag & (SCAR_M2E_U32)0x007FFFFFu;
    if (raw_exp == (SCAR_M2E_U32)0u) {
        SCAR_M2E_U32 lz = scar_core_clz32(mant); /* in [9..31] */
        SCAR_M2E_U32 sh = lz - (SCAR_M2E_U32)8u; /* in [1..23] */
        mant = (mant << sh) & (SCAR_M2E_U32)0x007FFFFFu;
        *out_e = -117 - (int)lz;
    } else {
        *out_e = (int)raw_exp - 126;
    }
    return SCAR_M2E_BITS_F32(sign | (SCAR_M2E_U32)0x3F000000u | mant);
}

/* Stage B-2 DRY (H1): UB-free saturating signed 32-bit integer addition (C11/C++20/CUDA/Metal MSL). */
SCAR_M2E_FN int scar_core_sat_add_i32(int a, int b) {
    const int k_max = 2147483647;
    const int k_min = (-2147483647 - 1);
    if (b > 0 && a > k_max - b) return k_max;
    if (b < 0 && a < k_min - b) return k_min;
    return a + b;
}

/* Single-source saturating signed 64-bit -> 32-bit clamp (preserves full int32 range without premature [-512,512] truncation). */
SCAR_M2E_FN int scar_core_sat_i64_to_i32(SCAR_M2E_I64 v) {
    const SCAR_M2E_I64 k_max = (SCAR_M2E_I64)2147483647;
    const SCAR_M2E_I64 k_min = (SCAR_M2E_I64)(-2147483647 - 1);
    if (v > k_max) return 2147483647;
    if (v < k_min) return (-2147483647 - 1);
    return (int)v;
}

/* Single-source IEEE-754 RNE rounder from normalized 64-bit mantissa (bit 63 == 1) + binary exponent E (0.0-ULP vs FP64). */
SCAR_M2E_FN float scar_core_round_u64_norm_to_f32(
    SCAR_M2E_U32 sign,
    SCAR_M2E_U64 prod_norm,
    int E
) {
    if (E > 128) return SCAR_M2E_BITS_F32(sign | (SCAR_M2E_U32)0x7F7FFFFFu);
    if (E >= -125) {
        SCAR_M2E_U64 q = scar_core_shr_rne_u64(prod_norm, (SCAR_M2E_U32)40u);
        if (q >= (SCAR_M2E_U64)0x01000000ULL) {
            q >>= (SCAR_M2E_U32)1u;
            ++E;
        }
        if (E > 128) return SCAR_M2E_BITS_F32(sign | (SCAR_M2E_U32)0x7F7FFFFFu);
        SCAR_M2E_U32 exp_u = (SCAR_M2E_U32)(E + 126);
        return SCAR_M2E_BITS_F32(sign | (exp_u << (SCAR_M2E_U32)23u) | ((SCAR_M2E_U32)q & (SCAR_M2E_U32)0x007FFFFFu));
    }
    if (E >= -148) {
        SCAR_M2E_U32 shift = (SCAR_M2E_U32)40u + (SCAR_M2E_U32)(-125 - E); /* strictly in [41, 63] */
        SCAR_M2E_U32 q = (SCAR_M2E_U32)scar_core_shr_rne_u64(prod_norm, shift);
        return SCAR_M2E_BITS_F32(sign | q);
    }
    if (E == -149) {
        SCAR_M2E_U32 q = (prod_norm > ((SCAR_M2E_U64)1ULL << (SCAR_M2E_U32)63u)) ? (SCAR_M2E_U32)1u : (SCAR_M2E_U32)0u;
        return SCAR_M2E_BITS_F32(sign | q);
    }
    return SCAR_M2E_BITS_F32(sign);
}

/* Single-source 0.0-ULP 46-bit integer-product & FTZ-immune bilateral Ruiz 2^E + FP16 unscaling
 * (shared verbatim across C11, C++20, CUDA & Apple Metal MSL; accepts full int64 total_e without overflow). */
SCAR_M2E_FN float scar_core_unscale_bilateral_2e_f32(
    float eq_v,
    SCAR_M2E_U32 rm_f16,
    SCAR_M2E_U32 cm_f16,
    SCAR_M2E_I64 total_e
) {
    int e_eq = 0, e_rm = 0, e_cm = 0;
    eq_v = scar_core_sanitize_f32(eq_v);
    float m_eq = scar_core_frexp_ieee_bits(SCAR_M2E_F32_BITS(eq_v), &e_eq);
    if (m_eq == 0.0f) return 0.0f;
    float rmq = scar_core_f16_bits_to_f32_finite(rm_f16 & (SCAR_M2E_U32)0xFFFFu);
    float cmq = scar_core_f16_bits_to_f32_finite(cm_f16 & (SCAR_M2E_U32)0xFFFFu);
    float m_rm = scar_core_frexp_ieee_bits(SCAR_M2E_F32_BITS(rmq), &e_rm);
    float m_cm = scar_core_frexp_ieee_bits(SCAR_M2E_F32_BITS(cmq), &e_cm);
    if (m_rm == 0.0f || m_cm == 0.0f) return 0.0f;
    SCAR_M2E_U32 beq = SCAR_M2E_F32_BITS(m_eq);
    SCAR_M2E_U32 brm = SCAR_M2E_F32_BITS(m_rm);
    SCAR_M2E_U32 bcm = SCAR_M2E_F32_BITS(m_cm);
    SCAR_M2E_U32 sign = (beq ^ brm ^ bcm) & (SCAR_M2E_U32)0x80000000u;
    if (total_e > (SCAR_M2E_I64)1024)  return SCAR_M2E_BITS_F32(sign | (SCAR_M2E_U32)0x7F7FFFFFu);
    if (total_e < (SCAR_M2E_I64)(-1024)) return SCAR_M2E_BITS_F32(sign);
    /* Exact 24b * 11b * 11b = 46b product in uint64 (zero intermediate rounding, 0.0-ULP == FP64) */
    SCAR_M2E_U64 u_eq = (SCAR_M2E_U64)((SCAR_M2E_U32)0x00800000u | (beq & (SCAR_M2E_U32)0x007FFFFFu));
    SCAR_M2E_U64 u_rm = (SCAR_M2E_U64)((SCAR_M2E_U32)0x00800000u | (brm & (SCAR_M2E_U32)0x007FFFFFu)) >> (SCAR_M2E_U32)13u;
    SCAR_M2E_U64 u_cm = (SCAR_M2E_U64)((SCAR_M2E_U32)0x00800000u | (bcm & (SCAR_M2E_U32)0x007FFFFFu)) >> (SCAR_M2E_U32)13u;
    SCAR_M2E_U64 prod = u_eq * u_rm * u_cm;
    SCAR_M2E_U32 lz   = scar_core_clz64(prod);
    SCAR_M2E_U64 prod_norm = prod << lz; /* leading 1 at bit 63 */
    int E = e_eq + e_rm + e_cm + (int)total_e + (18 - (int)lz);
    return scar_core_round_u64_norm_to_f32(sign, prod_norm, E);
}

/* Stage B-2 DRY (H1): Exponent-frame addition (a_m * 2^a_e) + (b_m * 2^b_e) with exact cutoff diff > 27,
 * FTZ-immune scar_core_pow2_exact_f32(-diff), UB-free unsigned exponent diff, saturating int32 exponents,
 * and full finite sanitization. */
SCAR_M2E_FN void scar_core_add_scaled_2e_f32(
    float a_m,
    int a_e,
    float b_m,
    int b_e,
    SCAR_M2E_THR_PTR(float) out_m,
    SCAR_M2E_THR_PTR(int) out_e
) {
    int a_ok = scar_core_f32_bits_is_nonzero_finite(SCAR_M2E_F32_BITS(a_m));
    int b_ok = scar_core_f32_bits_is_nonzero_finite(SCAR_M2E_F32_BITS(b_m));
    if (!a_ok && !b_ok) {
        *out_m = 0.0f;
        *out_e = 0;
        return;
    }
    if (!a_ok || !b_ok) {
        float m = b_ok ? b_m : a_m;
        int   e = b_ok ? b_e : a_e;
        int fe = 0;
        float fm = scar_core_frexp_ieee_bits(SCAR_M2E_F32_BITS(m), &fe);
        *out_m = fm;
        *out_e = (fm != 0.0f) ? scar_core_sat_add_i32(e, fe) : 0;
        return;
    }
    int fa = 0, fb = 0;
    a_m = scar_core_frexp_ieee_bits(SCAR_M2E_F32_BITS(a_m), &fa);
    b_m = scar_core_frexp_ieee_bits(SCAR_M2E_F32_BITS(b_m), &fb);
    a_e = scar_core_sat_add_i32(a_e, fa);
    b_e = scar_core_sat_add_i32(b_e, fb);
    if (b_e > a_e) {
        float tm = a_m; a_m = b_m; b_m = tm;
        int   te = a_e; a_e = b_e; b_e = te;
    }
    SCAR_M2E_U32 diff = (SCAR_M2E_U32)a_e - (SCAR_M2E_U32)b_e;
    if (diff > (SCAR_M2E_U32)27u) {
        *out_m = a_m;
        *out_e = a_e;
        return;
    }
    float sum = a_m + b_m * scar_core_pow2_exact_f32(-(int)diff);
    int fe = 0;
    float fm = scar_core_frexp_ieee_bits(SCAR_M2E_F32_BITS(sum), &fe);
    *out_m = fm;
    *out_e = (fm != 0.0f) ? scar_core_sat_add_i32(a_e, fe) : 0;
}

/* Stage B-2 DRY (H1): Exponent-frame FMA (acc_m * 2^acc_e) += (x_u * y_u) * 2^extra_e from raw f32 bits. */
SCAR_M2E_FN void scar_core_fma_2e_bits_exp(
    SCAR_M2E_U32 x_u,
    SCAR_M2E_U32 y_u,
    int extra_e,
    SCAR_M2E_THR_PTR(float) acc_m,
    SCAR_M2E_THR_PTR(int) acc_e
) {
    if (!scar_core_f32_bits_is_nonzero_finite(x_u) || !scar_core_f32_bits_is_nonzero_finite(y_u)) return;
    int xe = 0, ye = 0;
    float xm = scar_core_frexp_ieee_bits(x_u, &xe);
    float ym = scar_core_frexp_ieee_bits(y_u, &ye);
    float nm = 0.0f;
    int ne = 0;
    scar_core_add_scaled_2e_f32(*acc_m, *acc_e, xm * ym, scar_core_sat_add_i32(xe + ye, extra_e), &nm, &ne);
    *acc_m = nm;
    *acc_e = ne;
}

SCAR_M2E_FN void scar_core_fma_2e_bits(
    SCAR_M2E_U32 x_u,
    SCAR_M2E_U32 y_u,
    SCAR_M2E_THR_PTR(float) acc_m,
    SCAR_M2E_THR_PTR(int) acc_e
) {
    scar_core_fma_2e_bits_exp(x_u, y_u, 0, acc_m, acc_e);
}

/* Wave 2H-1 (Stage A-1): Bit-exact 32-bit 2^E Biorth key norm pack/unpack/validate (0.0-ULP mantissa, Law-7 exact across [-255,+255]). */
SCAR_M2E_FN SCAR_M2E_U32 scar_core_knorm_pack_u32(float nm, int ne) {
    SCAR_M2E_U32 u = SCAR_M2E_F32_BITS(nm);
    if (!scar_core_f32_bits_is_pos_finite(u)) return (SCAR_M2E_U32)0u;
    int fe = 0;
    float fm = scar_core_frexp_ieee_bits(u, &fe);
    if (fm == 0.0f) return (SCAR_M2E_U32)0u;
    int eb = scar_core_sat_add_i32(scar_core_sat_add_i32(ne, fe), (int)SCAR_BIORTH_KNORM_EXP_BIAS);
    if (eb < 1)   eb = 1;
    if (eb > 511) eb = 511;
    SCAR_M2E_U32 mant = SCAR_M2E_F32_BITS(fm) & (SCAR_M2E_U32)0x007FFFFFu;
    return (((SCAR_M2E_U32)eb) << (SCAR_M2E_U32)23u) | mant;
}

SCAR_M2E_FN void scar_core_knorm_unpack_f32(
    SCAR_M2E_U32 pk,
    SCAR_M2E_THR_PTR(float) out_m,
    SCAR_M2E_THR_PTR(int) out_e
) {
    SCAR_M2E_U32 eb = pk >> (SCAR_M2E_U32)23u;
    if (eb == (SCAR_M2E_U32)0u) {
        *out_m = 0.0f;
        *out_e = 0;
        return;
    }
    *out_m = SCAR_M2E_BITS_F32((SCAR_M2E_U32)0x3F000000u | (pk & (SCAR_M2E_U32)0x007FFFFFu));
    *out_e = (int)eb - (int)SCAR_BIORTH_KNORM_EXP_BIAS;
}

SCAR_M2E_FN int scar_core_knorm_valid_u32(SCAR_M2E_U32 pk) {
    if (pk == (SCAR_M2E_U32)0u) return 1;
    SCAR_M2E_U32 eb = pk >> (SCAR_M2E_U32)23u;
    return (eb >= (SCAR_M2E_U32)SCAR_BIORTH_KNORM_EB_MIN &&
            eb <= (SCAR_M2E_U32)SCAR_BIORTH_KNORM_EB_MAX) ? 1 : 0;
}

SCAR_M2E_FN float scar_core_fwht_inv_sqrt_f32(SCAR_M2E_U32 n) {
    if (n == (SCAR_M2E_U32)64u)   return 0.125f;
    if (n == (SCAR_M2E_U32)512u)  return 0.044194173824159216f;
    if (n == (SCAR_M2E_U32)1024u) return 0.03125f;
    return (n > (SCAR_M2E_U32)0u) ? (1.0f / SCAR_M2E_SQRTF((float)n)) : 0.0f;
}

/* Wave 2J-4 DRY: 0.0-ULP canonical D4 VQ4 shell multipliers factoring g_sci_d4_lut[256][4] into char4[-5..+5] * shell_mul
 * (bit-locked to scar_sci_build_default_d4_lut across C11 / C++20 / CUDA / Metal MSL). */
SCAR_M2E_FN float scar_core_d4_canon_shell_mul_f32(SCAR_M2E_U32 code) {
    if (code == (SCAR_M2E_U32)0u || code > (SCAR_M2E_U32)248u) return 0.0f;
    if (code <= (SCAR_M2E_U32)8u || code >= (SCAR_M2E_U32)241u) return 0.5f;
    if (code <= (SCAR_M2E_U32)24u) return 0.5f * SCAR_D4_CANON_INV_SQRT2_F32;
    return SCAR_D4_CANON_INV_SQRT2_F32;
}

SCAR_M2E_FN float scar_core_d4_canon_inv_shell_mul_f32(SCAR_M2E_U32 code) {
    if (code == (SCAR_M2E_U32)0u || code > (SCAR_M2E_U32)248u) return 0.0f;
    if (code <= (SCAR_M2E_U32)8u || code >= (SCAR_M2E_U32)241u) return 2.0f;
    if (code <= (SCAR_M2E_U32)24u) return 2.0f * SCAR_D4_CANON_SQRT2_F32;
    return SCAR_D4_CANON_SQRT2_F32;
}

/* Wave 2L-2 DRY: Pure-bit Law-7 inv_temp sanitizer (shared across C99, Metal & CUDA). */
SCAR_M2E_FN float scar_core_sanitize_inv_temp_f32(float inv_temp) {
    return scar_core_f32_bits_is_pos_finite(SCAR_M2E_F32_BITS(inv_temp)) ? inv_temp : 1.0f;
}

/* Single-source Uniform3+SignMask Weyl-breaking O(8) Givens stage (24 compile-time IEEE-754 float constants,
 * 0 libm, 0 extra LUT, ||Q_m^T Q_m - I_8|| < 1e-6). Per-stage parameter selection folds compile-time stage/transpose
 * and keeps only 3 scalars (c, s, neg_mask) live at once (-6 peak GPRs in hot GPU kernels). */
SCAR_M2E_FN void scar_core_twisted_e8_apply_stage_f32(
    SCAR_M2E_THR_PTR(float) v,
    SCAR_M2E_U32 m,
    int stage,
    int transpose
) {
    if (stage < 0 || stage > 2) return;
    SCAR_M2E_U32 idx = m & (SCAR_M2E_U32)3u;
    float c = 1.0f, s = 0.0f;
    SCAR_M2E_U32 neg_mask = (SCAR_M2E_U32)0u;
    if (stage == 0) {
        if      (idx == (SCAR_M2E_U32)0u) { c = 0.855906268f; s = 0.517130990f; neg_mask = (SCAR_M2E_U32)0x5u; }
        else if (idx == (SCAR_M2E_U32)1u) { c = 0.543760483f; s = 0.839240453f; neg_mask = (SCAR_M2E_U32)0x3u; }
        else if (idx == (SCAR_M2E_U32)2u) { c = 0.953926651f; s = 0.300039906f; neg_mask = (SCAR_M2E_U32)0x6u; }
        else                              { c = 0.677646437f; s = 0.735387861f; neg_mask = (SCAR_M2E_U32)0x9u; }
    } else if (stage == 1) {
        if      (idx == (SCAR_M2E_U32)0u) { c = 0.610421688f; s = 0.792076614f; neg_mask = (SCAR_M2E_U32)0x3u; }
        else if (idx == (SCAR_M2E_U32)1u) { c = 0.908799682f; s = 0.417232714f; neg_mask = (SCAR_M2E_U32)0x6u; }
        else if (idx == (SCAR_M2E_U32)2u) { c = 0.422934597f; s = 0.906160210f; neg_mask = (SCAR_M2E_U32)0x9u; }
        else                              { c = 0.821746409f; s = 0.569853349f; neg_mask = (SCAR_M2E_U32)0x5u; }
    } else {
        if      (idx == (SCAR_M2E_U32)0u) { c = 0.930928393f; s = 0.365201762f; neg_mask = (SCAR_M2E_U32)0x6u; }
        else if (idx == (SCAR_M2E_U32)1u) { c = 0.743845130f; s = 0.668352020f; neg_mask = (SCAR_M2E_U32)0x9u; }
        else if (idx == (SCAR_M2E_U32)2u) { c = 0.832341274f; s = 0.554263479f; neg_mask = (SCAR_M2E_U32)0x5u; }
        else                              { c = 0.478998303f; s = 0.877815827f; neg_mask = (SCAR_M2E_U32)0x3u; }
    }
    if (transpose != 0) s = -s;
    int stride = 1 << stage;
    int p = 0;
    for (int i = 0; i < 8; i += (stride << 1)) {
        for (int j = 0; j < stride; ++j, ++p) {
            float sp = (((neg_mask >> (SCAR_M2E_U32)p) & (SCAR_M2E_U32)1u) != (SCAR_M2E_U32)0u) ? (-s) : s;
            float x = v[i + j];
            float y = v[i + j + stride];
            v[i + j]          = c * x - sp * y;
            v[i + j + stride] = sp * x + c * y;
        }
    }
}

/* Lean in-place 3-stage O(8) butterfly v <- (transpose ? Q_m^T : Q_m) * v for guaranteed-bounded finite octads
 * (canonical Gosset E8 roots |u|<=2.0f or tile-prescaled s_tile |v|<=32.0f; zero dead sanitize/prescale bloat). */
SCAR_M2E_FN void scar_core_twisted_e8_butterfly_inplace_f32(
    SCAR_M2E_U32 m,
    int transpose,
    SCAR_M2E_THR_PTR(float) v
) {
    if (transpose != 0) {
        scar_core_twisted_e8_apply_stage_f32(v, m, 2, 1);
        scar_core_twisted_e8_apply_stage_f32(v, m, 1, 1);
        scar_core_twisted_e8_apply_stage_f32(v, m, 0, 1);
    } else {
        scar_core_twisted_e8_apply_stage_f32(v, m, 0, 0);
        scar_core_twisted_e8_apply_stage_f32(v, m, 1, 0);
        scar_core_twisted_e8_apply_stage_f32(v, m, 2, 0);
    }
}

/* Lean in-place accumulator of one canonical Gosset E8 residual plane into an octad:
 * io_u is rotated in-place (io_u <- Q_m * io_u) and accumulated io_w8[k] += rho * io_u[k] (-8 GPRs vs copying v[8]). */
SCAR_M2E_FN void scar_core_twisted_e8_add_plane_f32(
    SCAR_M2E_U32 m,
    float rho,
    SCAR_M2E_THR_PTR(float) io_u,
    SCAR_M2E_THR_PTR(float) io_w8
) {
    scar_core_twisted_e8_butterfly_inplace_f32(m, 0, io_u);
    for (int k = 0; k < 8; ++k) io_w8[k] += rho * io_u[k];
}

/* ============================================================================
 * 13. Construction-A Extended Hamming [8,4,4] E8H Single-Source Lattice Core
 *     (C11, C++20, CUDA & Metal MSL; 0 static arrays, 0 #ifdef, 0 .local spill)
 * ============================================================================ */

/* Single-source split-planar E8H 4-bit Hamming nibble unpacker (even octad = low nibble, odd octad = high nibble). */
SCAR_M2E_FN SCAR_M2E_U32 scar_core_e8h_unpack_h4(SCAR_M2E_U32 h_pair_byte, SCAR_M2E_U32 octad_idx) {
    return ((octad_idx & (SCAR_M2E_U32)1u) != (SCAR_M2E_U32)0u)
        ? ((h_pair_byte >> (SCAR_M2E_U32)4u) & (SCAR_M2E_U32)0x0Fu)
        : (h_pair_byte & (SCAR_M2E_U32)0x0Fu);
}

/* Branchless 3-op 32-bit RM(1,3) [8,4,4] Extended Hamming codeword bitmask (weights {0,4,8}, 100% antipodal).
 * Systematic generators {0x1E,0x2D,0x4B,0x87} have parity matrix P4 = 1*1^T - I4 over F_2^4:
 * high nibble = h4, low nibble = h4 flipped iff popcount(h4) is odd ((0x6996u >> h4) & 1u) — 0 memory/64b regs! */
SCAR_M2E_FN SCAR_M2E_U32 scar_core_e8h_hamming84_mask(SCAR_M2E_U32 h4) {
    SCAR_M2E_U32 h   = h4 & (SCAR_M2E_U32)15u;
    SCAR_M2E_U32 odd = ((SCAR_M2E_U32)0x6996u >> h) & (SCAR_M2E_U32)1u;
    SCAR_M2E_U32 p4  = (h ^ ((SCAR_M2E_U32)0u - odd)) & (SCAR_M2E_U32)15u;
    return (h << (SCAR_M2E_U32)4u) | p4;
}

/* 2-bit E8H orbit digit -> Construction-A h=0 signed coordinate in 2*E8 (every non-zero coord == +1 mod 4):
 *   0 -> +1, 1 -> -3, 2 -> +5, 3 -> 0 (vacuum sentinel 0xFFFFu). */
SCAR_M2E_FN int scar_core_e8h_digit_to_signed_i32(SCAR_M2E_U32 d2) {
    SCAR_M2E_U32 d = d2 & (SCAR_M2E_U32)3u;
    if (d == (SCAR_M2E_U32)0u) return  1;
    if (d == (SCAR_M2E_U32)1u) return -3;
    if (d == (SCAR_M2E_U32)2u) return  5;
    return 0;
}

/* Exact 255 minimum-norm odd orbits in {1,3,5}^8 (n2 <= 48) + oi=0 exact vacuum (0xFFFFu -> digit 3 = 0).
 * Stateless switch compiles cleanly with 0 #ifdefs, 0 -Wunused-const-variable, 0 MSL constant errors & 0 CUDA .local spills;
 * hot GPU kernels call it once per TG/CTA into existing 2 KiB E8 LUT SMEM (Metal) / 512 B SMEM (CUDA). */
SCAR_M2E_FN SCAR_M2E_U32 scar_core_e8h_orbit_pack_u16(SCAR_M2E_U32 oi) {
    switch (oi & (SCAR_M2E_U32)0xFFu) {
        case   0u: return (SCAR_M2E_U32)0xFFFFu; case   1u: return (SCAR_M2E_U32)0x0000u; case   2u: return (SCAR_M2E_U32)0x4000u; case   3u: return (SCAR_M2E_U32)0x1000u;
        case   4u: return (SCAR_M2E_U32)0x0400u; case   5u: return (SCAR_M2E_U32)0x0100u; case   6u: return (SCAR_M2E_U32)0x0040u; case   7u: return (SCAR_M2E_U32)0x0010u;
        case   8u: return (SCAR_M2E_U32)0x0004u; case   9u: return (SCAR_M2E_U32)0x0001u; case  10u: return (SCAR_M2E_U32)0x5000u; case  11u: return (SCAR_M2E_U32)0x4400u;
        case  12u: return (SCAR_M2E_U32)0x1400u; case  13u: return (SCAR_M2E_U32)0x4100u; case  14u: return (SCAR_M2E_U32)0x1100u; case  15u: return (SCAR_M2E_U32)0x0500u;
        case  16u: return (SCAR_M2E_U32)0x4040u; case  17u: return (SCAR_M2E_U32)0x1040u; case  18u: return (SCAR_M2E_U32)0x0440u; case  19u: return (SCAR_M2E_U32)0x0140u;
        case  20u: return (SCAR_M2E_U32)0x4010u; case  21u: return (SCAR_M2E_U32)0x1010u; case  22u: return (SCAR_M2E_U32)0x0410u; case  23u: return (SCAR_M2E_U32)0x0110u;
        case  24u: return (SCAR_M2E_U32)0x0050u; case  25u: return (SCAR_M2E_U32)0x4004u; case  26u: return (SCAR_M2E_U32)0x1004u; case  27u: return (SCAR_M2E_U32)0x0404u;
        case  28u: return (SCAR_M2E_U32)0x0104u; case  29u: return (SCAR_M2E_U32)0x0044u; case  30u: return (SCAR_M2E_U32)0x0014u; case  31u: return (SCAR_M2E_U32)0x4001u;
        case  32u: return (SCAR_M2E_U32)0x1001u; case  33u: return (SCAR_M2E_U32)0x0401u; case  34u: return (SCAR_M2E_U32)0x0101u; case  35u: return (SCAR_M2E_U32)0x0041u;
        case  36u: return (SCAR_M2E_U32)0x0011u; case  37u: return (SCAR_M2E_U32)0x0005u; case  38u: return (SCAR_M2E_U32)0x8000u; case  39u: return (SCAR_M2E_U32)0x2000u;
        case  40u: return (SCAR_M2E_U32)0x5400u; case  41u: return (SCAR_M2E_U32)0x0800u; case  42u: return (SCAR_M2E_U32)0x5100u; case  43u: return (SCAR_M2E_U32)0x4500u;
        case  44u: return (SCAR_M2E_U32)0x1500u; case  45u: return (SCAR_M2E_U32)0x0200u; case  46u: return (SCAR_M2E_U32)0x5040u; case  47u: return (SCAR_M2E_U32)0x4440u;
        case  48u: return (SCAR_M2E_U32)0x1440u; case  49u: return (SCAR_M2E_U32)0x4140u; case  50u: return (SCAR_M2E_U32)0x1140u; case  51u: return (SCAR_M2E_U32)0x0540u;
        case  52u: return (SCAR_M2E_U32)0x0080u; case  53u: return (SCAR_M2E_U32)0x5010u; case  54u: return (SCAR_M2E_U32)0x4410u; case  55u: return (SCAR_M2E_U32)0x1410u;
        case  56u: return (SCAR_M2E_U32)0x4110u; case  57u: return (SCAR_M2E_U32)0x1110u; case  58u: return (SCAR_M2E_U32)0x0510u; case  59u: return (SCAR_M2E_U32)0x4050u;
        case  60u: return (SCAR_M2E_U32)0x1050u; case  61u: return (SCAR_M2E_U32)0x0450u; case  62u: return (SCAR_M2E_U32)0x0150u; case  63u: return (SCAR_M2E_U32)0x0020u;
        case  64u: return (SCAR_M2E_U32)0x5004u; case  65u: return (SCAR_M2E_U32)0x4404u; case  66u: return (SCAR_M2E_U32)0x1404u; case  67u: return (SCAR_M2E_U32)0x4104u;
        case  68u: return (SCAR_M2E_U32)0x1104u; case  69u: return (SCAR_M2E_U32)0x0504u; case  70u: return (SCAR_M2E_U32)0x4044u; case  71u: return (SCAR_M2E_U32)0x1044u;
        case  72u: return (SCAR_M2E_U32)0x0444u; case  73u: return (SCAR_M2E_U32)0x0144u; case  74u: return (SCAR_M2E_U32)0x4014u; case  75u: return (SCAR_M2E_U32)0x1014u;
        case  76u: return (SCAR_M2E_U32)0x0414u; case  77u: return (SCAR_M2E_U32)0x0114u; case  78u: return (SCAR_M2E_U32)0x0054u; case  79u: return (SCAR_M2E_U32)0x0008u;
        case  80u: return (SCAR_M2E_U32)0x5001u; case  81u: return (SCAR_M2E_U32)0x4401u; case  82u: return (SCAR_M2E_U32)0x1401u; case  83u: return (SCAR_M2E_U32)0x4101u;
        case  84u: return (SCAR_M2E_U32)0x1101u; case  85u: return (SCAR_M2E_U32)0x0501u; case  86u: return (SCAR_M2E_U32)0x4041u; case  87u: return (SCAR_M2E_U32)0x1041u;
        case  88u: return (SCAR_M2E_U32)0x0441u; case  89u: return (SCAR_M2E_U32)0x0141u; case  90u: return (SCAR_M2E_U32)0x4011u; case  91u: return (SCAR_M2E_U32)0x1011u;
        case  92u: return (SCAR_M2E_U32)0x0411u; case  93u: return (SCAR_M2E_U32)0x0111u; case  94u: return (SCAR_M2E_U32)0x0051u; case  95u: return (SCAR_M2E_U32)0x4005u;
        case  96u: return (SCAR_M2E_U32)0x1005u; case  97u: return (SCAR_M2E_U32)0x0405u; case  98u: return (SCAR_M2E_U32)0x0105u; case  99u: return (SCAR_M2E_U32)0x0045u;
        case 100u: return (SCAR_M2E_U32)0x0015u; case 101u: return (SCAR_M2E_U32)0x0002u; case 102u: return (SCAR_M2E_U32)0x9000u; case 103u: return (SCAR_M2E_U32)0x6000u;
        case 104u: return (SCAR_M2E_U32)0x8400u; case 105u: return (SCAR_M2E_U32)0x2400u; case 106u: return (SCAR_M2E_U32)0x4800u; case 107u: return (SCAR_M2E_U32)0x1800u;
        case 108u: return (SCAR_M2E_U32)0x8100u; case 109u: return (SCAR_M2E_U32)0x2100u; case 110u: return (SCAR_M2E_U32)0x5500u; case 111u: return (SCAR_M2E_U32)0x0900u;
        case 112u: return (SCAR_M2E_U32)0x4200u; case 113u: return (SCAR_M2E_U32)0x1200u; case 114u: return (SCAR_M2E_U32)0x0600u; case 115u: return (SCAR_M2E_U32)0x8040u;
        case 116u: return (SCAR_M2E_U32)0x2040u; case 117u: return (SCAR_M2E_U32)0x5440u; case 118u: return (SCAR_M2E_U32)0x0840u; case 119u: return (SCAR_M2E_U32)0x5140u;
        case 120u: return (SCAR_M2E_U32)0x4540u; case 121u: return (SCAR_M2E_U32)0x1540u; case 122u: return (SCAR_M2E_U32)0x0240u; case 123u: return (SCAR_M2E_U32)0x4080u;
        case 124u: return (SCAR_M2E_U32)0x1080u; case 125u: return (SCAR_M2E_U32)0x0480u; case 126u: return (SCAR_M2E_U32)0x0180u; case 127u: return (SCAR_M2E_U32)0x8010u;
        case 128u: return (SCAR_M2E_U32)0x2010u; case 129u: return (SCAR_M2E_U32)0x5410u; case 130u: return (SCAR_M2E_U32)0x0810u; case 131u: return (SCAR_M2E_U32)0x5110u;
        case 132u: return (SCAR_M2E_U32)0x4510u; case 133u: return (SCAR_M2E_U32)0x1510u; case 134u: return (SCAR_M2E_U32)0x0210u; case 135u: return (SCAR_M2E_U32)0x5050u;
        case 136u: return (SCAR_M2E_U32)0x4450u; case 137u: return (SCAR_M2E_U32)0x1450u; case 138u: return (SCAR_M2E_U32)0x4150u; case 139u: return (SCAR_M2E_U32)0x1150u;
        case 140u: return (SCAR_M2E_U32)0x0550u; case 141u: return (SCAR_M2E_U32)0x0090u; case 142u: return (SCAR_M2E_U32)0x4020u; case 143u: return (SCAR_M2E_U32)0x1020u;
        case 144u: return (SCAR_M2E_U32)0x0420u; case 145u: return (SCAR_M2E_U32)0x0120u; case 146u: return (SCAR_M2E_U32)0x0060u; case 147u: return (SCAR_M2E_U32)0x8004u;
        case 148u: return (SCAR_M2E_U32)0x2004u; case 149u: return (SCAR_M2E_U32)0x5404u; case 150u: return (SCAR_M2E_U32)0x0804u; case 151u: return (SCAR_M2E_U32)0x5104u;
        case 152u: return (SCAR_M2E_U32)0x4504u; case 153u: return (SCAR_M2E_U32)0x1504u; case 154u: return (SCAR_M2E_U32)0x0204u; case 155u: return (SCAR_M2E_U32)0x5044u;
        case 156u: return (SCAR_M2E_U32)0x4444u; case 157u: return (SCAR_M2E_U32)0x1444u; case 158u: return (SCAR_M2E_U32)0x4144u; case 159u: return (SCAR_M2E_U32)0x1144u;
        case 160u: return (SCAR_M2E_U32)0x0544u; case 161u: return (SCAR_M2E_U32)0x0084u; case 162u: return (SCAR_M2E_U32)0x5014u; case 163u: return (SCAR_M2E_U32)0x4414u;
        case 164u: return (SCAR_M2E_U32)0x1414u; case 165u: return (SCAR_M2E_U32)0x4114u; case 166u: return (SCAR_M2E_U32)0x1114u; case 167u: return (SCAR_M2E_U32)0x0514u;
        case 168u: return (SCAR_M2E_U32)0x4054u; case 169u: return (SCAR_M2E_U32)0x1054u; case 170u: return (SCAR_M2E_U32)0x0454u; case 171u: return (SCAR_M2E_U32)0x0154u;
        case 172u: return (SCAR_M2E_U32)0x0024u; case 173u: return (SCAR_M2E_U32)0x4008u; case 174u: return (SCAR_M2E_U32)0x1008u; case 175u: return (SCAR_M2E_U32)0x0408u;
        case 176u: return (SCAR_M2E_U32)0x0108u; case 177u: return (SCAR_M2E_U32)0x0048u; case 178u: return (SCAR_M2E_U32)0x0018u; case 179u: return (SCAR_M2E_U32)0x8001u;
        case 180u: return (SCAR_M2E_U32)0x2001u; case 181u: return (SCAR_M2E_U32)0x5401u; case 182u: return (SCAR_M2E_U32)0x0801u; case 183u: return (SCAR_M2E_U32)0x5101u;
        case 184u: return (SCAR_M2E_U32)0x4501u; case 185u: return (SCAR_M2E_U32)0x1501u; case 186u: return (SCAR_M2E_U32)0x0201u; case 187u: return (SCAR_M2E_U32)0x5041u;
        case 188u: return (SCAR_M2E_U32)0x4441u; case 189u: return (SCAR_M2E_U32)0x1441u; case 190u: return (SCAR_M2E_U32)0x4141u; case 191u: return (SCAR_M2E_U32)0x1141u;
        case 192u: return (SCAR_M2E_U32)0x0541u; case 193u: return (SCAR_M2E_U32)0x0081u; case 194u: return (SCAR_M2E_U32)0x5011u; case 195u: return (SCAR_M2E_U32)0x4411u;
        case 196u: return (SCAR_M2E_U32)0x1411u; case 197u: return (SCAR_M2E_U32)0x4111u; case 198u: return (SCAR_M2E_U32)0x1111u; case 199u: return (SCAR_M2E_U32)0x0511u;
        case 200u: return (SCAR_M2E_U32)0x4051u; case 201u: return (SCAR_M2E_U32)0x1051u; case 202u: return (SCAR_M2E_U32)0x0451u; case 203u: return (SCAR_M2E_U32)0x0151u;
        case 204u: return (SCAR_M2E_U32)0x0021u; case 205u: return (SCAR_M2E_U32)0x5005u; case 206u: return (SCAR_M2E_U32)0x4405u; case 207u: return (SCAR_M2E_U32)0x1405u;
        case 208u: return (SCAR_M2E_U32)0x4105u; case 209u: return (SCAR_M2E_U32)0x1105u; case 210u: return (SCAR_M2E_U32)0x0505u; case 211u: return (SCAR_M2E_U32)0x4045u;
        case 212u: return (SCAR_M2E_U32)0x1045u; case 213u: return (SCAR_M2E_U32)0x0445u; case 214u: return (SCAR_M2E_U32)0x0145u; case 215u: return (SCAR_M2E_U32)0x4015u;
        case 216u: return (SCAR_M2E_U32)0x1015u; case 217u: return (SCAR_M2E_U32)0x0415u; case 218u: return (SCAR_M2E_U32)0x0115u; case 219u: return (SCAR_M2E_U32)0x0055u;
        case 220u: return (SCAR_M2E_U32)0x0009u; case 221u: return (SCAR_M2E_U32)0x4002u; case 222u: return (SCAR_M2E_U32)0x1002u; case 223u: return (SCAR_M2E_U32)0x0402u;
        case 224u: return (SCAR_M2E_U32)0x0102u; case 225u: return (SCAR_M2E_U32)0x0042u; case 226u: return (SCAR_M2E_U32)0x0012u; case 227u: return (SCAR_M2E_U32)0x0006u;
        /* 28 cyclic-balanced n2=48 orbits (24 of (1^5,(-3)^2,5) + 4 of (1^3,(-3)^5)): exact |v_k|=5 isotropy & 0.693% min variance anisotropy. */
        case 228u: return (SCAR_M2E_U32)0x0016u; case 229u: return (SCAR_M2E_U32)0x0058u; case 230u: return (SCAR_M2E_U32)0x0160u; case 231u: return (SCAR_M2E_U32)0x0580u;
        case 232u: return (SCAR_M2E_U32)0x1600u; case 233u: return (SCAR_M2E_U32)0x5800u; case 234u: return (SCAR_M2E_U32)0x6001u; case 235u: return (SCAR_M2E_U32)0x8005u;
        case 236u: return (SCAR_M2E_U32)0x0046u; case 237u: return (SCAR_M2E_U32)0x0118u; case 238u: return (SCAR_M2E_U32)0x0460u; case 239u: return (SCAR_M2E_U32)0x1180u;
        case 240u: return (SCAR_M2E_U32)0x4600u; case 241u: return (SCAR_M2E_U32)0x1801u; case 242u: return (SCAR_M2E_U32)0x6004u; case 243u: return (SCAR_M2E_U32)0x8011u;
        case 244u: return (SCAR_M2E_U32)0x0412u; case 245u: return (SCAR_M2E_U32)0x1048u; case 246u: return (SCAR_M2E_U32)0x4120u; case 247u: return (SCAR_M2E_U32)0x0481u;
        case 248u: return (SCAR_M2E_U32)0x1204u; case 249u: return (SCAR_M2E_U32)0x4810u; case 250u: return (SCAR_M2E_U32)0x2041u; case 251u: return (SCAR_M2E_U32)0x8104u;
        case 252u: return (SCAR_M2E_U32)0x5450u; case 253u: return (SCAR_M2E_U32)0x5141u; case 254u: return (SCAR_M2E_U32)0x4505u; case 255u: return (SCAR_M2E_U32)0x1514u;
        default:   return (SCAR_M2E_U32)0xFFFFu;
    }
}

/* 2-bit E8H-10b orbit digit -> Construction-A h=0 signed coordinate in 2*E8 (all 4 digits == +1 mod 4):
 *   0 -> +1, 1 -> -3, 2 -> +5, 3 -> -7 (vacuum oi==0 and forbidden oi>=1020 use explicit 0xFFFFu sentinel). */
SCAR_M2E_FN int scar_core_e8h10_digit_to_signed_i32(SCAR_M2E_U32 d2) {
    int mag = (int)(((d2 & (SCAR_M2E_U32)3u) << (SCAR_M2E_U32)1u) | (SCAR_M2E_U32)1u);
    return ((d2 & (SCAR_M2E_U32)1u) != (SCAR_M2E_U32)0u) ? (-mag) : mag;
}

/* Single-source Construction-A E8H / E8H-10b shell-start index boundaries (sh in 0..8 -> n2 = 8*(sh+1); 0u out of range). */
SCAR_M2E_FN SCAR_M2E_U32 scar_core_e8h_shell_edge_u32(SCAR_M2E_U32 sh) {
    switch (sh) {
        case 0u: return (SCAR_M2E_U32)1u;
        case 1u: return (SCAR_M2E_U32)2u;
        case 2u: return (SCAR_M2E_U32)10u;
        case 3u: return (SCAR_M2E_U32)38u;
        case 4u: return (SCAR_M2E_U32)102u;
        case 5u: return (SCAR_M2E_U32)228u;
        case 6u: return (SCAR_M2E_U32)452u;
        case 7u: return (SCAR_M2E_U32)796u;
        case 8u: return (SCAR_M2E_U32)1020u;
        default: return (SCAR_M2E_U32)0u;
    }
}

/* Single-source 10-bit E8H orbit index unpacker (combines lo8 code byte with 2-bit hi field in shells_offset uint16). */
SCAR_M2E_FN SCAR_M2E_U32 scar_core_e8h10_unpack_oi(
    SCAR_M2E_U32 lo8,
    SCAR_M2E_U32 hi16,
    SCAR_M2E_U32 octad_idx
) {
    return (lo8 & (SCAR_M2E_U32)0xFFu) |
           (scar_core_e8_ms_unpack_octad(hi16, octad_idx) << (SCAR_M2E_U32)8u);
}

/* Single-source Construction-A E8H / E8H-10b octad decode from canonical uint16 orbit pack at 0.5f scale.
 * Fail-closed: pk == 0xFFFFu (vacuum oi==0 or forbidden oi>=1020) always decodes to exact zero. */
SCAR_M2E_FN void scar_core_e8h10_decode_pack_octad_f32(
    SCAR_M2E_U32 pk,
    SCAR_M2E_U32 h4,
    SCAR_M2E_THR_PTR(float) out8
) {
    if ((pk & (SCAR_M2E_U32)0xFFFFu) == (SCAR_M2E_U32)0xFFFFu) {
        for (int k = 0; k < 8; ++k) out8[k] = 0.0f;
        return;
    }
    SCAR_M2E_U32 hm = scar_core_e8h_hamming84_mask(h4);
    for (int k = 0; k < 8; ++k) {
        int s = scar_core_e8h10_digit_to_signed_i32((pk >> (SCAR_M2E_U32)(k * 2)) & (SCAR_M2E_U32)3u);
        if (((hm >> (SCAR_M2E_U32)k) & (SCAR_M2E_U32)1u) != (SCAR_M2E_U32)0u) s = -s;
        out8[k] = (float)s * 0.5f;
    }
}

/* Single-source Construction-A E8H octad decode at canonical 0.5f scale (RMS ~ 1.0) with optional outer P_m (0=I, 1..3=Q_{0..2}). */
SCAR_M2E_FN void scar_core_e8h_decode_octad_f32(
    SCAR_M2E_U32 oi,
    SCAR_M2E_U32 h4,
    SCAR_M2E_U32 rot_m,
    SCAR_M2E_THR_PTR(float) out8
) {
    SCAR_M2E_U32 idx = oi & (SCAR_M2E_U32)0xFFu;
    if (idx == (SCAR_M2E_U32)0u) {
        for (int k = 0; k < 8; ++k) out8[k] = 0.0f;
        return;
    }
    scar_core_e8h10_decode_pack_octad_f32(scar_core_e8h_orbit_pack_u16(idx), h4, out8);
    SCAR_M2E_U32 rm = rot_m & (SCAR_M2E_U32)3u;
    if (rm != (SCAR_M2E_U32)0u) {
        scar_core_twisted_e8_butterfly_inplace_f32(rm - (SCAR_M2E_U32)1u, 0, out8);
    }
}
