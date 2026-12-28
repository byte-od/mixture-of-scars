/*
 * native/include/scar_operator_core.h
 *
 * Canonical Single-Source DRY Layer for Unified Scar Operators (libscar_codec):
 *   1. Bit-exact IEEE-754 binary16 (FP16) RNE conversion & 2^E + FP16 column equilibration (d_eq_f16)
 *   2. Canonical E8 / 2-bit Ternary / UVV / xa_scratch / .sfield.scar v9 sizing contracts
 *   3. Strict 2-bit ternary matrix validator (rejects 0b11 slots and non-zero trailing tail bits)
 *   4. Single-source .sfield.scar v9 descriptor validators (F32/E8+Ternary/MoS) shared by CPU/Metal/CUDA/Expander
 *   5. Deterministic Zero-Gaussian 2D equilibrated ternary scar factorizer & row evaluator (Wave 3 .scar v6 & SZR6)
 */

#ifndef SCAR_OPERATOR_CORE_H
#define SCAR_OPERATOR_CORE_H

#include "scar_api.h"
#include "scar_containers.h"
#include "scar_math_2e.h"

#ifdef __cplusplus
extern "C" {
#endif

/* ============================================================================
 * 0. Sovereign Multi-Core Chunk Dispatcher (Apple GCD / POSIX pthreads, 0 malloc)
 *    Re-entrancy-safe (nested calls run sequentially) with SCAR_NUM_THREADS override.
 * ============================================================================ */

#define SCAR_PARALLEL_MAX_WORKERS 16u

typedef void (*ScarParallelChunkFn)(size_t chunk_idx, size_t total_chunks, void* user_ctx);

/* Sets programmatic max worker threads (0 = auto / SCAR_NUM_THREADS env, 1 = sequential,
 * max SCAR_PARALLEL_MAX_WORKERS). Returns previous override value. */
uint32_t scar_parallel_set_max_threads(uint32_t max_threads);

/* Returns active worker cap (>= 1, <= SCAR_PARALLEL_MAX_WORKERS) honoring programmatic override & SCAR_NUM_THREADS. */
uint32_t scar_parallel_get_max_threads(void);

/* Executes fn(chunk_idx, total_chunks, user_ctx) for chunk_idx in [0, total_chunks). */
void scar_parallel_chunks_run(size_t total_chunks, size_t min_chunks_for_mt, ScarParallelChunkFn fn, void* user_ctx);

/* ============================================================================
 * 1. Bit-Exact IEEE-754 Binary16 (FP16) Conversion & 2^E + FP16 Equilibration
 * ============================================================================ */

SCAR_HD uint16_t scar_f32_to_f16_bits(float x) {
    return (uint16_t)scar_core_f32_to_f16_bits(x);
}

SCAR_HD float scar_f16_bits_to_f32(uint16_t h) {
    return scar_core_f16_bits_to_f32((uint32_t)h);
}

/* Single-source finite FP16 block-mean quantizer & per-block DC energy gate (C99 + CUDA device) */
SCAR_HD uint16_t scar_sci2d_quant_mean_f16(double mu_d, float* out_mu_q) {
    if (!scar_isfinite_f64(mu_d)) mu_d = 0.0;
    if (mu_d > (double)SCAR_FP16_MAX_F32) mu_d = (double)SCAR_FP16_MAX_F32;
    else if (mu_d < -(double)SCAR_FP16_MAX_F32) mu_d = -(double)SCAR_FP16_MAX_F32;
    uint16_t h = (uint16_t)scar_core_sci2d_quant_mean_f16_f32((float)mu_d);
    if (out_mu_q != NULL) *out_mu_q = scar_f16_bits_to_f32(h);
    return h;
}

SCAR_HD int scar_sci2d_blkmean_eval_dc_f64(
    double sum_v,
    double tot_e,
    uint32_t cnt,
    uint16_t mu_h,
    uint32_t* out_q8_opt
) {
    uint32_t q8 = 0u;
    int pass = 0;
    if (scar_core_f16_is_finite_nonzero((uint32_t)mu_h) && cnt > 0u &&
        tot_e > 0.0 && scar_isfinite_f64(tot_e) && scar_isfinite_f64(sum_v)) {
        double mu_q = (double)scar_f16_bits_to_f32(mu_h);
        double dc_e = mu_q * (2.0 * sum_v - (double)cnt * mu_q);
        if (dc_e > 0.0 && scar_isfinite_f64(dc_e)) {
            double frac = dc_e / tot_e;
            if (frac > 1.0) frac = 1.0;
            if (frac < 0.0) frac = 0.0;
            q8 = (uint32_t)(frac * (double)SCAR_SCI2D_BLKMEAN_Q8_SCALE + 0.5);
            if (frac * (double)SCAR_SCI2D_BLKMEAN_Q8_SCALE * (double)SCAR_SCI2D_BLKMEAN_Q8_THR_DEN >
                (double)SCAR_SCI2D_BLKMEAN_Q8_THR_NUM) {
                pass = 1;
            }
        }
    }
    if (out_q8_opt != NULL) *out_q8_opt = q8;
    return pass;
}

/* Single-source overflow-safe POPCNT sparse bitplane section byte size & Law-1 header bounds validator
 * (shared across SC2DSCAR v2, SCARNDv1 & public scar_scientific_codec.h GPU validators). */
static inline uint64_t scar_popcnt_section_bytes_u64(uint32_t dir_words, uint32_t active_blocks) {
    return 8ULL + (uint64_t)dir_words * 12ULL + (uint64_t)active_blocks * 8ULL;
}

static inline int scar_popcnt_validate_header_bounds(
    const uint8_t* base,
    size_t byte_len,
    uint32_t sec_off,
    uint32_t dir_words,
    uint32_t num_blocks,
    uint32_t* out_active,
    uint64_t* out_sec_bytes
) {
    if (base == NULL || (sec_off & 63u) != 0u || sec_off < 64u) return -1;
    uint64_t file_len = (uint64_t)byte_len;
    uint64_t off64    = (uint64_t)sec_off;
    if (off64 > file_len || 8ULL > file_len - off64) return -1;
    uint32_t active = 0u, dw = 0u;
    memcpy(&active, base + sec_off, 4u);
    memcpy(&dw, base + sec_off + 4u, 4u);
    if (dw != dir_words || active == 0u || active > num_blocks) return -1;
    uint64_t sec_bytes = scar_popcnt_section_bytes_u64(dir_words, active);
    if (sec_bytes > file_len - off64) return -1;
    if (out_active != NULL)    *out_active    = active;
    if (out_sec_bytes != NULL) *out_sec_bytes = sec_bytes;
    return 0;
}

/* Overflow/underflow-immune per-channel 2^E + FP16 equilibration across [1e-45f .. FLT_MAX] */
SCAR_HD void scar_equilibrate_amax_2e_f16(
    float amax,
    uint16_t* out_m_f16,
    int16_t* out_exp2,
    float* out_fwd_s1,
    float* out_fwd_s2,
    float* out_m_q
) {
    float s1 = 1.0f, s2 = 1.0f, inv_s1 = 1.0f, inv_s2 = 1.0f;
    int e_exp = 0, is_zero = 1;
    scar_pow2_scales_from_amax_2e(amax, &s1, &s2, &inv_s1, &inv_s2, &e_exp, &is_zero);
    (void)inv_s1;
    (void)inv_s2;

    if (is_zero) {
        if (out_m_f16)  *out_m_f16  = SCAR_FP16_ONE_BITS; /* +1.0f */
        if (out_exp2)   *out_exp2   = 0;
        if (out_fwd_s1) *out_fwd_s1 = 1.0f;
        if (out_fwd_s2) *out_fwd_s2 = 1.0f;
        if (out_m_q)    *out_m_q    = 1.0f;
        return;
    }

    uint32_t abits = scar_f32_to_bits(scar_core_abs_f32(scar_sanitize_f32(amax))) & 0x7FFFFFFFu;
    if (abits == 0x7F800000u) abits = 0x7F7FFFFFu;
    uint32_t araw_exp = (abits >> 23) & 0xFFu;
    uint32_t norm_m = (araw_exp == 0u)
        ? ((abits << (scar_core_clz32(abits) - 8u)) & 0x007FFFFFu)
        : (abits & 0x007FFFFFu);
    float m = scar_bits_to_f32(0x3F800000u | norm_m);
    if (!(m > 0.0f)) m = 1.0f;
    uint16_t m_f16 = scar_f32_to_f16_bits(m);
    if (m_f16 == SCAR_FP16_TWO_BITS && e_exp < 127) {
        /* Normalize RNE carry 2.0f -> (1.0f, e_exp + 1) while keeping FP32 (m_q * inv_s1) * inv_s2 finite */
        m_f16 = SCAR_FP16_ONE_BITS;
        ++e_exp;
        int neg_e = -e_exp;
        int e1 = neg_e / 2;
        int e2 = neg_e - e1;
        s1 = scar_pow2_exact_f32(e1);
        s2 = scar_pow2_exact_f32(e2);
    } else if (m_f16 >= SCAR_FP16_TWO_BITS) {
        /* Monotonic finite FP32 ceiling at e_exp == 127: 1.9990234375f * 2^127 <= FLT_MAX (R2-MATH-01) */
        m_f16 = SCAR_FP16_MAX_LT2_BITS;
    }
    if ((m_f16 & SCAR_FP16_SIGN_MASK) != 0u || (m_f16 & SCAR_FP16_EXP_MASK) == SCAR_FP16_EXP_MASK || (m_f16 & SCAR_FP16_ABS_MASK) == 0u) {
        m_f16 = SCAR_FP16_ONE_BITS;
    }
    float m_q = scar_f16_bits_to_f32(m_f16);
    if (out_m_f16)  *out_m_f16  = m_f16;
    if (out_exp2)   *out_exp2   = (int16_t)e_exp;
    if (out_fwd_s1) *out_fwd_s1 = s1;
    if (out_fwd_s2) *out_fwd_s2 = s2;
    if (out_m_q)    *out_m_q    = m_q;
}

/* Fail-closed decoder for stored (m_f16, exp2) 1-axis column equilibration factors */
SCAR_HD int scar_decode_equilibration_2e_f16(
    uint16_t m_f16,
    int16_t exp2,
    float* out_m_q,
    float* out_inv_s1,
    float* out_inv_s2
) {
    if ((m_f16 & SCAR_FP16_SIGN_MASK) != 0u || (m_f16 & SCAR_FP16_EXP_MASK) == SCAR_FP16_EXP_MASK || (m_f16 & SCAR_FP16_ABS_MASK) == 0u) {
        return -1;
    }
    if (exp2 < -160 || exp2 > 130) {
        return -1;
    }
    int e_int = (int)exp2;
    int e1 = e_int / 2;
    int e2 = e_int - e1;
    if (out_m_q)    *out_m_q    = scar_f16_bits_to_f32(m_f16);
    if (out_inv_s1) *out_inv_s1 = scar_pow2_exact_f32(e1);
    if (out_inv_s2) *out_inv_s2 = scar_pow2_exact_f32(e2);
    return 0;
}

/* Pure IEEE-754 FP64 -> (m_f16, exp2 in [-300, +130]) bilateral Ruiz equilibration encoder.
 * Eliminates the float32 2^-149 subnormal bottleneck during Pass-2 bilateral equilibration
 * while preserving the algebraic upper bound exp2 <= +130 for all float32 inputs. */
SCAR_HD void scar_equilibrate_amax_2e_f64_f16(
    double amax_d,
    uint16_t* out_m_f16,
    int16_t* out_exp2,
    float* out_m_q
) {
    uint64_t u = scar_f64_to_bits(amax_d);
    uint64_t mag = u & 0x7FFFFFFFFFFFFFFFULL;
    if (mag == 0ULL || mag >= 0x7FF0000000000000ULL) {
        if (out_m_f16) *out_m_f16 = SCAR_FP16_ONE_BITS; /* +1.0f */
        if (out_exp2)  *out_exp2  = 0;
        if (out_m_q)   *out_m_q   = 1.0f;
        return;
    }
    int raw_e = (int)(mag >> 52);
    int e_exp = 0;
    double m_d = 1.0;
    if (raw_e == 0) {
        e_exp = -300;
        m_d = 1.0;
    } else {
        e_exp = raw_e - 1023;
        uint64_t m_bits = 0x3FF0000000000000ULL | (mag & 0x000FFFFFFFFFFFFFULL);
        memcpy(&m_d, &m_bits, sizeof(m_d));
        if (e_exp < -300) {
            e_exp = -300;
            m_d = 1.0;
        } else if (e_exp > 130) {
            e_exp = 130;
            m_d = 1.9990234375; /* max FP16 < 2.0 (0x3FFF) */
        }
    }
    uint16_t m_f16 = scar_f32_to_f16_bits((float)m_d);
    if (m_f16 == SCAR_FP16_TWO_BITS && e_exp < 130) {
        m_f16 = SCAR_FP16_ONE_BITS;
        ++e_exp;
    } else if (m_f16 >= SCAR_FP16_TWO_BITS) {
        m_f16 = SCAR_FP16_MAX_LT2_BITS; /* Monotonic ceiling at e_exp == 130 (V701-ADV-03) */
    }
    if ((m_f16 & SCAR_FP16_SIGN_MASK) != 0u || (m_f16 & SCAR_FP16_EXP_MASK) == SCAR_FP16_EXP_MASK || (m_f16 & SCAR_FP16_ABS_MASK) == 0u) {
        m_f16 = SCAR_FP16_ONE_BITS;
    }
    float m_q = scar_f16_bits_to_f32(m_f16);
    if (out_m_f16) *out_m_f16 = m_f16;
    if (out_exp2)  *out_exp2  = (int16_t)e_exp;
    if (out_m_q)   *out_m_q   = m_q;
}

/* Fail-closed decoder for bilateral (row/col) Ruiz 2^E + FP16 factors (exp2 in [-300, +130]) */
SCAR_HD int scar_decode_bilateral_equilibration_2e_f16(
    uint16_t m_f16,
    int16_t exp2,
    float* out_m_q
) {
    if ((m_f16 & SCAR_FP16_SIGN_MASK) != 0u || (m_f16 & SCAR_FP16_EXP_MASK) == SCAR_FP16_EXP_MASK || (m_f16 & SCAR_FP16_ABS_MASK) == 0u) {
        return -1;
    }
    if (exp2 < -300 || exp2 > 130) {
        return -1;
    }
    if (out_m_q) *out_m_q = scar_f16_bits_to_f32(m_f16);
    return 0;
}

/* Single-source relative-error reference for 2D/ND multiscale spike emission (V701-ADV-01 & R2-ADV-01):
 *   Shared across SC2DSCAR v2, SC2DSCAR v3, and SCARNDv1 (flat 1D .scar v6 preserves its Phase-0
 *   single-scale global-amax range-relative contract `|err| <= max_rel_err * max(amax, 2^-149)`).
 *   1. For strict relative tolerances `0.0 < max_rel_err < 1.0`, returns `max(abs_orig, kMinSubF64)`:
 *      eliminates the 1/max_rel_err jump discontinuity, prevents bleed onto exact `0.0f` when
 *      `preserve_exact_zeros == 0`, and enforces strict global monotonicity `tol(r1) < tol(r2)`
 *      for every `0 < r1 < r2 < +inf`.
 *   2. For `max_rel_err >= 1.0` (e.g. pure-quantization `0`-spike evaluation at `1e9`), returns
 *      `max(base_ref, abs_orig)` where `base_ref = max(min(local_ref, upper_cap), kMinSubF64)`,
 *      guaranteeing `tol(1.0^-) <= tol(1.0^+)` globally across all inputs. */
SCAR_HD double scar_bilateral_rel_elem_ref_f64(
    double abs_orig,
    double local_ref,
    double upper_cap,
    double max_rel_err
) {
    const double kMinSubF64 = SCAR_FLT_TRUE_MIN_F64; /* FLT_TRUE_MIN = 2^-149 */
    if (max_rel_err > 0.0 && max_rel_err < 1.0) {
        return (abs_orig > kMinSubF64) ? abs_orig : kMinSubF64;
    }
    double base_ref = (local_ref > 0.0) ? local_ref : upper_cap;
    if (upper_cap > 0.0 && upper_cap < base_ref) {
        base_ref = upper_cap;
    }
    if (!(base_ref > kMinSubF64)) {
        base_ref = kMinSubF64;
    }
    if (!(abs_orig > 0.0)) {
        return base_ref;
    }
    return (abs_orig > base_ref) ? abs_orig : base_ref;
}

/* Single-source scalar FP64 bilateral Ruiz 2^E + FP16 equilibration with optional [0.25, 4.0] deadband (C99 & CUDA) */
SCAR_HD void scar_sci2d_ruiz_equilibrate_elem_f64(
    double a,
    int use_deadband,
    uint16_t* out_m_f16,
    int16_t* out_exp2,
    float* out_m_q
) {
    if (a > 0.0 && scar_isfinite_f64(a) &&
        (!use_deadband || a < SCAR_SCI2D_RUIZ_ID_LO_F64 || a > SCAR_SCI2D_RUIZ_ID_HI_F64)) {
        uint16_t mf = SCAR_FP16_ONE_BITS;
        int16_t  ef = 0;
        float    mq = 1.0f;
        scar_equilibrate_amax_2e_f64_f16(a, &mf, &ef, &mq);
        *out_m_f16 = mf;
        *out_exp2  = ef;
        *out_m_q   = mq;
    } else {
        *out_m_f16 = SCAR_FP16_ONE_BITS;
        *out_exp2  = 0;
        *out_m_q   = 1.0f;
    }
}

/* Single-source bilateral Ruiz column-first spread decision (> 1e35 col spread & col > row; C99 & CUDA) */
SCAR_HD int scar_sci2d_ruiz_choose_col_first_f64(
    double row_max_a,
    double row_min_nz,
    double col_max_a,
    double col_min_nz
) {
    double row_spread = (row_max_a > 0.0 && row_min_nz < DBL_MAX) ? (row_max_a / row_min_nz) : 1.0;
    double col_spread = (col_max_a > 0.0 && col_min_nz < DBL_MAX) ? (col_max_a / col_min_nz) : 1.0;
    return (col_spread > SCAR_SCI2D_RUIZ_COL_SPREAD_THRESH_F64 && col_spread > row_spread) ? 1 : 0;
}

/* Fail-closed tolerance validator shared across SC2DSCAR v2, SCARNDv1 & SZR6 v2 (R2-ADV-02):
 * Rejects NaN, +/-Inf, or negative values in max_rel_err / abs_tolerance via pure IEEE-754
 * bit inspection (no <math.h> isfinite dependency in CUDA/device headers). */
SCAR_HD int scar_sci2d_config_validate_tolerances(float max_rel_err, double abs_tolerance) {
    if (!scar_isfinite_f32(max_rel_err) || max_rel_err < 0.0f) {
        return -1;
    }
    if (!scar_isfinite_f64(abs_tolerance) || abs_tolerance < 0.0) {
        return -1;
    }
    return 0;
}

/* ============================================================================
 * 2. Canonical Single-Source Operator & Workspace Sizing Contracts
 * ============================================================================ */

SCAR_HD uint64_t scar_op_e8_bytes(uint32_t rows, uint32_t cols) {
    return (uint64_t)rows * (uint64_t)(cols >> 3);
}

/* Wave 6C (SCARFD10): Co-located 2-section E8-MultiShell slab sizing (1.250 bpw = codes_u8 + 64B-align + shells_u16) */
SCAR_HD uint64_t scar_op_e8_shells_bytes(uint32_t rows, uint32_t cols) {
    return (uint64_t)rows * (uint64_t)(cols >> 6) * 2ULL;
}

SCAR_HD uint64_t scar_op_e8_shells_offset(uint32_t rows, uint32_t cols) {
    uint64_t c_bytes = scar_op_e8_bytes(rows, cols);
    return SCAR_ALIGN64_U64(c_bytes);
}

SCAR_HD uint64_t scar_op_e8_ms_slab_bytes(uint32_t rows, uint32_t cols) {
    return scar_op_e8_shells_offset(rows, cols) + scar_op_e8_shells_bytes(rows, cols);
}

SCAR_HD uint64_t scar_op_ta_bytes(uint32_t rank_scar, uint32_t cols) {
    return (uint64_t)rank_scar * (uint64_t)scar_ternary_row_bytes(cols);
}

SCAR_HD uint64_t scar_op_tb_bytes(uint32_t rows, uint32_t rank_scar) {
    return (uint64_t)rows * (uint64_t)scar_ternary_row_bytes(rank_scar);
}

/* Per-row float stride for cuda_e8_ternary_gemm_fwd xa_scratch: reserves +2 trailing slots for (d_row_exp, d_row_flags + d_any_ext) */
SCAR_HD uint32_t scar_op_xa_scratch_per_row_floats(uint32_t r_tot) {
    uint32_t need = r_tot + 2u;
    return (need < 4u) ? 4u : need;
}

SCAR_HD size_t scar_op_uvv_vor_bytes(uint32_t rows, uint32_t cols, uint32_t vernier_bits) {
    if (vernier_bits == 8u) return (size_t)rows * (size_t)cols;
    if (vernier_bits == 4u) return (size_t)rows * (size_t)(cols >> 1);
    return 0u;
}

SCAR_HD size_t scar_op_uvv_mom_bytes(uint32_t rows, uint32_t cols, uint32_t vernier_bits) {
    if (vernier_bits == 4u) return (size_t)rows * (size_t)(cols >> 1);
    return (size_t)rows * (size_t)cols;
}

SCAR_HD uint32_t scar_sfield_v9_max_descriptors(uint32_t num_cycles) {
    return 40u + 29u * num_cycles;
}

/* ============================================================================
 * 3. Strict 2-Bit Ternary Matrix & .sfield.scar v9 Single-Source Validators
 * ============================================================================ */

int scar_ternary_matrix_validate_2bit(const uint8_t* packed, uint32_t rows, uint32_t logical_cols);
int scar_e8_ms_validate_codes_le240(const uint8_t* codes, uint64_t n_bytes);

const ScarTensorDescV9* scar_sfield_v9_find_desc(
    const ScarTensorDescV9* descs,
    uint32_t n_descs,
    uint16_t lid
);

ScarTensorDescV9* scar_sfield_v9_find_mut_desc(
    ScarTensorDescV9* descs,
    uint32_t n_descs,
    uint16_t lid
);

/* Safe parser for FLOW_F_MOS_KG(0)->gamma_scar encoded mos_top_k (immune to NaN/+Inf UB!) */
SCAR_HD uint32_t scar_sfield_v9_parse_mos_top_k(float encoded_gamma_scar, uint32_t fallback_k) {
    if (scar_isfinite_f32(encoded_gamma_scar) && encoded_gamma_scar >= 1.0f &&
        encoded_gamma_scar <= SCAR_MOS_GAMMA_READ_MAX) {
        uint32_t tk = (uint32_t)(encoded_gamma_scar + 0.5f);
        return (tk > SCAR_MOS_MAX_TOPK) ? SCAR_MOS_MAX_TOPK : tk;
    }
    return (fallback_k > SCAR_MOS_MAX_TOPK) ? SCAR_MOS_MAX_TOPK : fallback_k;
}

typedef struct {
    const float* byte_form_poles;
    const float* byte_world_poles;
    const float* reflex_poles;
    const float* out_form_anchors;
    const float* out_world_anchors;
    const float* out_bus_anchors;
    const float* value_pole;
    const float* golden_u_lang;
    const float* behrens_scharf;
    const float* head_scalars;
    const float* point3d_poles;
} ScarSFieldV9CorePtrs;

/* Single-source .sfield.scar v9 config extraction + core F32 descriptor validation (CPU/Metal/CUDA):
 *   Returns  0 on success
 *   Returns -8 on header geometry / threshold validation failure
 *   Returns -9 on core F32 descriptor validation failure */
int scar_sfield_v9_extract_config_and_core_f32(
    const uint8_t* base,
    size_t file_len,
    const ScarFieldHeaderV9* hdr,
    const ScarTensorDescV9* descs,
    uint32_t n_descs,
    const ScarEngineConfig* cfg_override,
    uint32_t min_vocab_size,
    uint32_t max_dim_cap,
    uint32_t max_d_key_cap,
    ScarEngineConfig* out_cfg,
    ScarSFieldV9CorePtrs* out_ptrs_opt
);

/* Validates an F32 pole/buffer descriptor (POLE_F32 or BUF_F32).
 * Fail-closed: if the descriptor is present in `descs` (even when required == 0),
 * any kind/dim/alignment/bounds/NaN/Inf violation returns -1. */
int scar_sfield_v9_validate_f32_desc(
    const uint8_t* base,
    size_t file_len,
    const ScarTensorDescV9* descs,
    uint32_t n_descs,
    uint16_t lid,
    uint16_t exp_kind,
    uint32_t min_rows,
    uint32_t min_cols,
    uint64_t min_bytes,
    int required,
    const ScarTensorDescV9** out_desc_opt,
    const float** out_ptr_opt
);

/* Validates a unified E8 + 2-bit ternary scar operator (E8_CODES + optional TERN_PACKED TA/TB).
 * When de->rank == 0 and allow_dormant_tri_ta_tb != 0, validates V3-10 dormant TRI_COMPASS TA/TB
 * against hdr_scar_rank while outputting *out_da_opt = NULL and *out_db_opt = NULL. */
int scar_sfield_v9_validate_e8_scar_op(
    const uint8_t* base,
    size_t file_len,
    const ScarTensorDescV9* descs,
    uint32_t n_descs,
    uint16_t lid_e8,
    uint16_t lid_ta,
    uint16_t lid_tb,
    uint32_t min_rows,
    uint32_t max_rows,
    uint32_t min_cols,
    uint32_t max_cols,
    uint32_t hdr_scar_rank,
    int required,
    int allow_dormant_tri_ta_tb,
    const ScarTensorDescV9** out_de_opt,
    const ScarTensorDescV9** out_da_opt,
    const ScarTensorDescV9** out_db_opt
);

/* Returns 1 if any of the 10 MoS descriptors (FLOW_{F,W}_MOS_{P,KG,U,A,B}) exists in cycles [0..num_cycles-1]. */
int scar_sfield_v9_has_any_mos_desc(
    const ScarTensorDescV9* descs,
    uint32_t n_descs,
    uint32_t num_cycles
);

/* Single-source MoS header/descriptor presence reconciler (shared by CPU, Metal, and CUDA v9 loaders).
 * If neither SCAR_SFIELD_FLAG_HAS_MOS nor any MoS descriptor is present, zeros *io_num_mos_experts and *io_mos_rank
 * and returns 0. If any MoS descriptor or flag is present, requires flag_has_mos and 1 <= *io_num_mos_experts <= SCAR_MAX_MOS_EXPERTS. */
int scar_sfield_v9_reconcile_mos_presence(
    const ScarTensorDescV9* descs,
    uint32_t n_descs,
    uint32_t num_cycles,
    uint32_t hdr_flags,
    uint32_t* io_num_mos_experts,
    uint32_t* io_mos_rank
);

/* Reconciles SCAR_SFIELD_FLAG_HAS_3D against POINT3D_{POLES,VEL_E8,VEL_TA,VEL_TB} descriptors 1:1 fail-closed
 * (alignment-safe via memcpy; preserves legacy rank==0 unscarred 3D compat when HAS_3D is set). */
int scar_sfield_v9_reconcile_3d_presence(
    const void* descs_raw,
    uint32_t n_descs,
    uint32_t hdr_flags,
    uint32_t* out_enable_point_3d
);

/* Reconciles SCAR_SFIELD_FLAG_SCACHE_MH against (db, dk, G, LEAN_CORE) and CYCLE_MEM_QKV_{E8,TA,TB}(m)
 * descriptors fail-closed (alignment-safe via memcpy; derives num_mem_stages = 1 + count(m in 1..M-1)). */
int scar_sfield_v9_reconcile_mh_presence(
    const void* descs_raw,
    uint32_t n_descs,
    uint32_t num_cycles,
    uint32_t hdr_flags,
    uint32_t db,
    uint32_t dk,
    uint32_t G,
    uint32_t* out_enable_mh,
    uint32_t* out_num_mem_stages
);

/* Validates a 5-descriptor MoS expert bank (MOS_P, MOS_KG, MOS_U, MOS_A, MOS_B). */
int scar_sfield_v9_validate_mos_bank(
    const uint8_t* base,
    size_t file_len,
    const ScarTensorDescV9* descs,
    uint32_t n_descs,
    uint16_t lid_p,
    uint16_t lid_kg,
    uint16_t lid_u,
    uint16_t lid_a,
    uint16_t lid_b,
    uint32_t num_experts,
    uint32_t d_cond,
    uint32_t d_in,
    uint32_t d_target,
    uint32_t* out_mos_rank,
    const ScarTensorDescV9** out_dp_opt,
    const ScarTensorDescV9** out_dkg_opt,
    const ScarTensorDescV9** out_du_opt,
    const ScarTensorDescV9** out_da_opt,
    const ScarTensorDescV9** out_db_opt
);

/* ============================================================================
 * 4. Deterministic Zero-Gaussian 2D Equilibrated Ternary Scar Factorizer
 *    (Used by Wave 3 2D .scar v6 & SZR6 Zarr v3 Codec)
 * ============================================================================ */

size_t scar_fit_2d_scratch_bytes(uint32_t rows, uint32_t cols, uint32_t max_scar_rank);

int scar_fit_2d_equilibrated_scar_f32_with_arena(
    const float* src,
    uint32_t rows,
    uint32_t cols,
    uint32_t max_scar_rank,
    uint16_t* out_deq_f16,      /* [cols] */
    int16_t* out_col_exp2,      /* [cols] */
    float* out_col_amax,        /* [cols] optional */
    uint8_t* out_ta_2bit,       /* [max_scar_rank, (cols+3)>>2] when max_scar_rank > 0 */
    uint8_t* out_tb_2bit,       /* [rows, (max_scar_rank+3)>>2] when max_scar_rank > 0 */
    uint32_t* out_eff_rank,     /* <= max_scar_rank */
    float* out_gamma_scar,
    float* out_residual_eq,     /* [rows * cols] deflated equilibrated residual (0.0f on zero/NaN/Inf slots) */
    ScarScratchArena* arena     /* Optional pre-allocated 64B arena (zero malloc!) */
);

int scar_fit_2d_equilibrated_scar_f32(
    const float* src,
    uint32_t rows,
    uint32_t cols,
    uint32_t max_scar_rank,
    uint16_t* out_deq_f16,      /* [cols] */
    int16_t* out_col_exp2,      /* [cols] */
    float* out_col_amax,        /* [cols] optional */
    uint8_t* out_ta_2bit,       /* [max_scar_rank, (cols+3)>>2] when max_scar_rank > 0 */
    uint8_t* out_tb_2bit,       /* [rows, (max_scar_rank+3)>>2] when max_scar_rank > 0 */
    uint32_t* out_eff_rank,     /* <= max_scar_rank */
    float* out_gamma_scar,
    float* out_residual_eq      /* [rows * cols] deflated equilibrated residual (0.0f on zero/NaN/Inf slots) */
);

void scar_eval_2d_ternary_scar_row_f32(
    const uint8_t* ta_2bit,
    const uint8_t* tb_2bit,
    uint32_t row_idx,
    uint32_t cols,
    uint32_t eff_rank,
    float gamma_scar,
    float* out_row_f32          /* [cols] */
);

/* Bilateral Ruiz 2^E + FP16 & Per-Rank gamma_ranks[eff_rank] 2D Scar Factorizer (Stage A3 / SC2DSCAR v3) */
size_t scar_fit_2d_bilateral_scratch_bytes(uint32_t rows, uint32_t cols, uint32_t max_scar_rank);

int scar_fit_2d_bilateral_scar_f32_with_arena(
    const float* src,
    uint32_t rows,
    uint32_t cols,
    uint32_t max_scar_rank,
    uint16_t* out_col_f16,      /* [cols] */
    int16_t* out_col_exp2,      /* [cols] */
    float* out_col_amax,        /* [cols] optional */
    uint16_t* out_row_f16,      /* [rows] */
    int16_t* out_row_exp2,      /* [rows] */
    uint8_t* out_ta_2bit,       /* [max_scar_rank, (cols+3)>>2] when max_scar_rank > 0 */
    uint8_t* out_tb_2bit,       /* [rows, (max_scar_rank+3)>>2] when max_scar_rank > 0 */
    float* out_gamma_ranks,     /* [max_scar_rank] descending positive per-rank scales when max_scar_rank > 0 */
    uint32_t* out_eff_rank,     /* <= max_scar_rank */
    float* out_residual_eq,     /* [rows * cols] deflated equilibrated residual (0.0f on zero/NaN/Inf slots) */
    ScarScratchArena* arena     /* Optional pre-allocated 64B arena (zero malloc!) */
);

void scar_eval_2d_ternary_scar_slice_ranks_f32(
    const uint8_t* ta_2bit,
    const uint8_t* tb_2bit,
    const uint8_t* gamma_ranks_bytes, /* [eff_rank] packed little-endian f32 (unaligned-safe) */
    uint32_t row_idx,
    uint32_t col_start,
    uint32_t slice_len,
    uint32_t cols,
    uint32_t eff_rank,
    float* out_slice_f32              /* [slice_len] */
);

void scar_eval_2d_ternary_scar_row_ranks_f32(
    const uint8_t* ta_2bit,
    const uint8_t* tb_2bit,
    const float* gamma_ranks,   /* [eff_rank] */
    uint32_t row_idx,
    uint32_t cols,
    uint32_t eff_rank,
    float* out_row_f32          /* [cols] */
);

/* Single-source 2-sweep transactional ALS/ICM 5x5 per-rank deflated 2-bit ternary scar factorizer
 * on an already equilibrated float32 matrix `x_fit [rows, cols]` (with optional `nz_mask [rows*cols]`).
 * Writes packed `out_ta_2bit`, `out_tb_2bit`, descending `out_gamma_ranks`, `*out_eff_rank`,
 * and optionally exact FP64 residual `out_residual_opt [rows, cols]` against `x_orig_for_res_opt` (or `x_fit`). */
int scar_extract_2d_deflated_ternary_ranks_f32(
    const float* x_fit,
    const float* x_orig_for_res_opt,
    const uint8_t* nz_mask_opt,
    uint32_t rows,
    uint32_t cols,
    uint32_t max_scar_rank,
    uint8_t* out_ta_2bit,
    uint8_t* out_tb_2bit,
    float* out_gamma_ranks,
    uint32_t* out_eff_rank,
    float* out_residual_opt,
    ScarScratchArena* arena
);

/* Single-source FP64 SPD Cholesky factorization & triangular solve (in-place lower factor in `a_mat [n*n]`,
 * zero malloc). When `clamp_floor != 0`, non-positive / near-singular pivots are clamped to `sqrt(diag_floor_abs)`;
 * when `clamp_floor == 0`, strict SPD is enforced and pivots `<= diag_floor_abs` return -1. */
int scar_spd_cholesky_factor_f64(
    double* a_mat,
    uint32_t n,
    double diag_floor_abs,
    int clamp_floor
);

/* Solves (L L^T) x = b given pre-factored lower-triangular `L_mat [n*n]` (supports in-place `b_rhs == x_out`). */
int scar_spd_cholesky_solve_from_L_f64(
    const double* L_mat,
    const double* b_rhs,
    double* x_out,
    uint32_t n
);

/* Single-source FP64 SPD Cholesky solver A x = b (in-place lower factor in `a_mat [n*n]`,
 * solution written to `x_out [n]`, zero malloc). Returns 0 on success, -1 if non-SPD/non-finite. */
int scar_spd_cholesky_solve_f64(
    double* a_mat,
    const double* b_rhs,
    double* x_out,
    uint32_t n
);

/* Single-source CPU MoS Top-K router & 2-bit ternary generator factor builder (shared by scar_engine_cpu.c
 * and scar_lean_cpu.c). Appends `r_added <= min(top_k, SCAR_MOS_MAX_TOPK, num_experts) * mos_rank` pairs
 * into `(u_append, v_append)`, and optionally records active `(out_best_e_opt, out_best_g_opt)` for pullback. */
int scar_mos_append_factors_f32(
    const float* poles_f32,     /* [num_experts, d_pole] */
    const float* kg_f32,        /* [2 * num_experts]: kappas[E], gammas[E] */
    const uint8_t* u_2bit,      /* [num_experts * mos_rank, (d_target+3)>>2] */
    const uint8_t* a_2bit,      /* [num_experts * mos_rank, (d_ab+3)>>2] */
    const uint8_t* b_2bit,      /* [num_experts * mos_rank, (d_target+3)>>2] */
    uint32_t num_experts,
    uint32_t mos_rank,
    uint32_t top_k,
    const float* h_cond_pole,   /* [d_pole] */
    uint32_t d_pole,
    const float* cond_ab,       /* [d_ab] */
    uint32_t d_ab,
    uint32_t d_target,
    int dual_cone,              /* 0 = unilateral cap, 1 = Wave 6A Block-64 Dual-Cone MoS */
    float* u_append,            /* [k_cap * mos_rank, d_target] */
    float* v_append,            /* [k_cap * mos_rank, d_target] */
    int* out_best_e_opt,        /* optional [SCAR_MOS_MAX_TOPK] */
    float* out_best_g_opt       /* optional [SCAR_MOS_MAX_TOPK] */
);

/* Single-source GoldenSlice P_perp_lang = I - U_lang^T U_lang projection (CPU / Lean / Metal host).
 * Safe when src == dst or overlapping; rejects d_world > INT32_MAX; FP64-sanitized against +-FLT_MAX/NaN.
 * When normalize_unit != 0, applies FTZ-immune 2^E unit normalization to dst. */
void scar_goldenslice_project_f32(
    const float* src,
    const float* u_lang,
    uint32_t d_world,
    int normalize_unit,
    float* dst
);

/* Single-source Block-64 planar SO(2) relativistic proper-time rotation on pairs (b64 + k, b64 + 32 + k)
 * with canonical inverse frequency scar_proper_time_inv_freq(k, 64). FP64-sanitized & wraparound-safe.
 * Pass -prop_t for exact O(1) inverse. */
void scar_proper_time_so2_rotate_block64_f32(
    float* vec,
    uint32_t dim,
    float prop_t
);

/* Single-source C99 Tri-Compass 3-segment perceptual input builder [GoldenSlice | Delta-Origin | Velocity]
 * (3 * d_world floats) with singular cancellation guard and h_prev update. */
void scar_tricompass_build_f32(
    const float* hw,
    const float* golden_u_lang,
    const float* h_orig,
    float* h_prev_io,
    uint32_t d_world,
    float* tri_out_3dw
);

/* Single-source C99 64-byte causal boundary ring updater (SCAR_RECENT_BYTES_CAP). */
void scar_recent_bytes_push_u8(
    uint8_t* recent,
    uint32_t* io_rlen,
    const uint8_t* seq,
    uint32_t T
);

/* Single-source C99 causal t=-1 frontend history tail wave + rep1..3 reconstruction. */
void scar_frontend_reconstruct_hist_tail_f32(
    const uint8_t* recent,
    uint32_t rlen,
    const float* byte_form_poles,
    uint32_t vocab_size,
    uint32_t df,
    const float ngram_w[SCAR_WAVE_NUM_TAPS],
    float* out_hf_tail
);

/* ============================================================================
 * 5. Single-Source O(1) ScarBusStateO1 Arena Layout (CPU / Metal / CUDA)
 * ============================================================================ */

typedef struct {
    uint32_t batch_size;
    uint32_t d_bus;
    uint32_t d_key;
    uint32_t d_world;
    uint32_t num_subspaces;
    uint32_t ring_len;
    uint32_t biorth_slots;
    uint32_t biorth_buckets; /* Canonicalized: (raw_bbk > 0 && bs >= raw_bbk) ? raw_bbk : 1u */
    uint32_t enable_scache_mh;
    uint32_t num_mem_stages; /* L_mem >= 1 (1 = Stage 0 only; >1 = Stage 0 + w_fast_inner) */
    uint32_t w_fast_key_dim; /* d_k_head = 64 in MH mode, else d_key */
    int      has_ring;
    int      has_biorth;
    int      has_tri_hist;
    size_t   prefix_bytes;   /* 64B-aligned prefix (64 on Metal, 0 on CPU/CUDA) */
    size_t   total_bytes;    /* Strictly O(1) in sequence length T */
    size_t   off_w_fast;
    size_t   off_w_fast_inner;
    size_t   off_k_prev;
    size_t   off_has_prev_key;
    size_t   off_proper_time;
    size_t   off_ring_keys;
    size_t   off_ring_vals;
    size_t   off_ring_valid;
    size_t   off_ring_head;
    size_t   off_biorth_keys;
    size_t   off_biorth_dual_keys;
    size_t   off_biorth_vals;
    size_t   off_biorth_world_anchors;
    size_t   off_biorth_salience;
    size_t   off_biorth_valid;
    size_t   off_h_origin;
    size_t   off_h_prev;
    size_t   off_recent_bytes;
    size_t   off_recent_len;
    size_t   off_rrr_drain_count;
    size_t   off_f2_prev_s_raw;
    size_t   off_f2_patch_len;
} ScarBusArenaLayout;

int scar_bus_state_compute_layout(
    const ScarEngineConfig* cfg,
    uint32_t batch_size,
    size_t prefix_bytes,
    int has_tri_compass_op,
    ScarBusArenaLayout* out_lay
);

void scar_bus_state_bind_arena(
    ScarBusStateO1* out_st,
    void* arena_base,
    int on_device,
    const ScarBusArenaLayout* lay
);

/* Single-source Law-1/Law-8 validator for ScarBusStateO1 shared across CPU, Lean, Metal & CUDA:
 *   Returns  0 on success
 *   Returns -1 on NULL engine/cfg/state/arena_ptr
 *   Returns -2 on batch/dim/flag/required-pointer mismatch
 *   Returns -3 on alignment, arena size, prefix overlap, or out-of-bounds slab pointer */
int scar_bus_state_validate(
    const ScarEngineConfig* cfg,
    const ScarBusStateO1* state,
    uint32_t req_B,
    int expected_on_device,
    size_t prefix_bytes,
    int has_tri_compass_op,
    ScarBusArenaLayout* out_lay_opt
);

/* ============================================================================
 * 5b. Single-Source Auto-Grow Plan, E8 Block Counter & Stall/Plateau Tracker
 * ============================================================================ */

typedef struct {
    uint32_t d0;
    uint32_t d1;
    uint32_t dk1;
    uint32_t M0;
    uint32_t M1;
    uint32_t E0;
    uint32_t E1;
    uint32_t K0;
    uint32_t K1;
    uint32_t batch_size;
    uint32_t seq_len;
    uint32_t total_steps;
    uint32_t min_p1;
    uint32_t max_p1;
    uint32_t check_every;
} ScarAutoGrowPlan;

typedef struct {
    float ema_loss_cap;
    float prev_win_loss;
    float ema_jump_rate;
    float ema_grad_norm;
    int   initialized;
} ScarAutoGrowTracker;

int scar_auto_grow_resolve_plan(
    const ScarAutoGrowConfig* ag,
    ScarAutoGrowPlan* out_plan
);

uint64_t scar_model_count_e8_blocks(
    const ScarEngineConfig* cfg,
    int has_tri_compass,
    int has_point_3d
);

/* Updates auto-grow stall/plateau EMA tracker and returns non-zero trigger code when promotion fires */
uint32_t scar_auto_grow_tracker_update(
    ScarAutoGrowTracker* trk,
    uint32_t steps_executed,
    float loss_tsallis_cap,
    float grad_norm,
    uint32_t e8_transitions,
    uint64_t total_e8_blocks,
    uint32_t min_p1,
    uint32_t max_p1,
    float voronoi_thresh,
    float plateau_tol,
    float min_live_grad,
    int check_plateau_now
);

/* ============================================================================
 * 6. Single-Source VirtualGhostJumpDelta Arena Header & 10-Span Law-1 Verifier
 *    Shared identically across CPU, Apple Metal, and NVIDIA CUDA backends.
 * ============================================================================ */

#define SCAR_GHOST_ARENA_MAGIC 0x53434152474A4D50ULL /* "SCARGJMP" */

typedef struct {
    uint64_t magic;
    uint32_t d_cap;
    uint32_t max_branches;
    uint32_t horizon_steps;
    uint32_t pad0;
    size_t   off_cand_bytes;
    size_t   off_branch_seq;
    size_t   off_pref_hw_raw;
    size_t   off_branch_hw_flow;
    size_t   off_branch_hw_raw;
    size_t   off_virt_dk;
    size_t   off_virt_du;
    size_t   off_virt_gm;
    size_t   off_work_f32;
} ScarGhostArenaHeader;

/* Validates header magic, dimensions, 8B base alignment, 4B float-slab alignment,
 * overflow-free bounds, and global 10-span disjointness (header + all 9 slabs
 * including off_work_f32). Returns 0 on success, -1 on any Law-1 violation. */
int scar_ghost_arena_verify_header(
    const void* delta_arena,
    size_t byte_footprint,
    uint32_t req_branches,
    uint32_t req_horizon,
    uint32_t min_d_cap,
    ScarGhostArenaHeader* out_hdr
);

/* Single-source PointScarFlow 3D Polar R_+ x S^2 + Smooth Tsallis-1.5 OT + E8 step (delegates 100% DRY!) */
static inline void scar_point3d_ot_e8_step_f32(
    float* pt,
    const float* vf64,
    const float* p_dirs3,
    const float* w_cap,
    const float* target_centroid,
    float dt
) {
    scar_core_p3d_polar_ot_e8_step_f32(pt, vf64, p_dirs3, w_cap, target_centroid, dt);
}

/* Single-source scale-invariant Block-64 Kalman nullspace projector:
 *   P_null = lambda_eff * (C_sym + lambda_eff * I_64)^(-1), lambda_eff = 1e-2 * tr(C) / 64,
 * evaluated after 2^E prescaling so subnormals (5.6e-41f) through FLT_MAX are 100% scale-invariant. */
void scar_block64_nullspace_projector_from_cov_f32(
    const float* cov_blocks,
    uint32_t num_blocks,
    float* out_null_mats
);

/* Deterministic Zero-Gaussian Harmonic Unit Frame Builder (Fresnel + MGS2 QR / GF(8) MUB) */
void scar_build_harmonic_unit_frame_f32(float* out_mat, int rows, int cols, uint64_t phase_seed);

/* Unrestricted-Rank Symplectic Cayley-Woodbury via 2x2 Schur Complement + Strang (O(1) inverse) */
void scar_cayley_woodbury_schur_strang_step_f32(
    const float* x,         /* [D] unit input */
    const float* u_cols,    /* [r_tot, D] row-major factors U_j */
    const float* v_cols,    /* [r_tot, D] row-major factors V_j */
    int D,
    int r_tot,
    float dt,               /* +dt for forward, -dt for exact O(1) algebraic inverse! */
    int reverse_strang,     /* 0 on forward, 1 on exact inverse */
    float* y_out            /* [D] unit output */
);

#ifdef __cplusplus
}
#endif

#endif /* SCAR_OPERATOR_CORE_H */
