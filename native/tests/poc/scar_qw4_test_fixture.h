/*
 * native/tests/scar_qw4_test_fixture.h
 *
 * Single-Source Route 1 PoC (Qwen4-35B-SCache) Test Fixture Builder
 * Shared between test_c99_phase0.c (Gate 29) and test_metal_phase1.mm (Gate 27).
 * Strictly isolated from Makefile.physics (never included by test_scar_scientific_adversarial.c).
 */

#ifndef SCAR_QW4_TEST_FIXTURE_H
#define SCAR_QW4_TEST_FIXTURE_H

#include "scar_qw4_engine.h"
#include "scar_codec_internal.h"

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

static inline void scar_test_qw4_fill_harmonic(
    float* dst,
    uint32_t rows,
    uint32_t cols,
    uint32_t seed,
    float scale
) {
    for (uint32_t r = 0u; r < rows; ++r) {
        for (uint32_t c = 0u; c < cols; ++c) {
            uint64_t h = scar_core_splitmix64(((uint64_t)seed << 32) ^ ((uint64_t)r * 2654435761ULL) ^ (uint64_t)c);
            double ang = (double)(h & 0xFFFFULL) * ((2.0 * SCAR_PI_F64) / 65536.0);
            dst[(size_t)r * (size_t)cols + c] = (float)(sin(ang) * (double)scale);
        }
    }
}

static inline uint8_t* scar_test_qw4_encode_mat(
    uint32_t rows,
    uint32_t cols,
    uint32_t codec_mode,
    int use_fp16_sc,
    int use_e8_ms,
    uint32_t scar_rank,
    int use_int4_scar,
    int use_fwht_wide,
    uint32_t num_col_spikes,
    uint32_t seed,
    float scale,
    size_t* out_len
) {
    size_t numel = (size_t)rows * (size_t)cols;
    float* w = (float*)malloc(numel * sizeof(float));
    if (w == NULL) return NULL;
    scar_test_qw4_fill_harmonic(w, rows, cols, seed, scale);
    if (num_col_spikes > 0u) {
        for (uint32_t k = 0u; k < num_col_spikes && k < cols; ++k) {
            uint32_t c = (k * 7u + 3u) % cols;
            for (uint32_t r = 0u; r < rows; ++r) {
                w[(size_t)r * (size_t)cols + c] *= 16.0f;
            }
        }
    }
    ScarSci2DExtConfig ec;
    scar_sci2d_default_ext_config(&ec, codec_mode);
    ec.use_fp16_scales   = (use_fp16_sc != 0) ? 1u : 0u;
    ec.use_e8_multishell = (codec_mode == SCAR_SCI2D_CODEC_GOSSET_E8 && use_e8_ms != 0) ? 1u : 0u;
    ec.scar_rank         = scar_rank;
    ec.use_int4_scar     = (scar_rank > 0u && use_int4_scar != 0) ? 1u : 0u;
    ec.use_fwht_wide     = (use_fwht_wide != 0) ? 1u : 0u;
    ec.num_col_spikes    = num_col_spikes;

    size_t need = scar_sci2d_encode_extended_to_buf(w, rows, cols, &ec, NULL, 0u);
    if (need == 0u) { free(w); return NULL; }
    uint8_t* blob = (uint8_t*)malloc(need);
    if (blob == NULL) { free(w); return NULL; }
    size_t got = scar_sci2d_encode_extended_to_buf(w, rows, cols, &ec, blob, need);
    free(w);
    if (got == 0u) { free(blob); return NULL; }
    *out_len = got;
    return blob;
}

static inline int scar_test_qw4_append_mat(
    ScarQw4StreamWriter* wr,
    uint32_t layer_idx,
    uint32_t sub_id,
    uint32_t rows,
    uint32_t cols,
    uint32_t codec_mode,
    int use_e8_ms,
    uint32_t scar_rank,
    int use_int4_scar,
    uint32_t num_col_spikes,
    uint32_t seed,
    float scale
) {
    size_t blen = 0u;
    uint8_t* blob = scar_test_qw4_encode_mat(
        rows, cols, codec_mode, 1, use_e8_ms, scar_rank, use_int4_scar, 0, num_col_spikes, seed, scale, &blen);
    if (blob == NULL) return -1;
    int rc = scar_qw4_writer_append_tensor(
        wr, scar_qw4_make_tensor_id(layer_idx, sub_id), layer_idx,
        SCAR_QW4_TKIND_SC2D_BLOB, sub_id, rows, cols, 0u, blob, (uint64_t)blen);
    free(blob);
    return rc;
}

static inline int scar_test_qw4_append_f32(
    ScarQw4StreamWriter* wr,
    uint32_t layer_idx,
    uint32_t sub_id,
    uint32_t n,
    float val
) {
    float* buf = (float*)malloc((size_t)n * sizeof(float));
    if (buf == NULL) return -1;
    for (uint32_t i = 0u; i < n; ++i) buf[i] = val;
    int rc = scar_qw4_writer_append_tensor(
        wr, scar_qw4_make_tensor_id(layer_idx, sub_id), layer_idx,
        SCAR_QW4_TKIND_RAW_FP32, sub_id, n, 1u, 0u,
        (const uint8_t*)buf, (uint64_t)n * sizeof(float));
    free(buf);
    return rc;
}

static inline int scar_test_qw4_append_f16(
    ScarQw4StreamWriter* wr,
    uint32_t layer_idx,
    uint32_t sub_id,
    uint32_t rows,
    uint32_t cols,
    uint32_t seed,
    float scale
) {
    size_t n = (size_t)rows * (size_t)cols;
    float* tmp = (float*)malloc(n * sizeof(float));
    uint16_t* hbuf = (uint16_t*)malloc(n * sizeof(uint16_t));
    if (!tmp || !hbuf) { free(tmp); free(hbuf); return -1; }
    scar_test_qw4_fill_harmonic(tmp, rows, cols, seed, scale);
    for (size_t i = 0u; i < n; ++i) hbuf[i] = (uint16_t)scar_core_f32_to_f16_bits(tmp[i]);
    free(tmp);
    int rc = scar_qw4_writer_append_tensor(
        wr, scar_qw4_make_tensor_id(layer_idx, sub_id), layer_idx,
        SCAR_QW4_TKIND_RAW_FP16, sub_id, rows, cols, 0u,
        (const uint8_t*)hbuf, (uint64_t)n * 2ULL);
    free(hbuf);
    return rc;
}

static inline int scar_test_qw4_append_mat_t2(
    ScarQw4StreamWriter* wr,
    uint32_t layer_idx,
    uint32_t sub_id,
    uint32_t rows,
    uint32_t cols,
    uint32_t codec_mode,
    int use_e8_ms,
    uint32_t scar_rank,
    int use_int4_scar,
    uint32_t num_col_spikes,
    uint32_t seed,
    float scale,
    int promote_raw_f16
) {
    if (promote_raw_f16 && scar_qw4_sub_allows_raw_f16_mat(sub_id)) {
        return scar_test_qw4_append_f16(wr, layer_idx, sub_id, rows, cols, seed, scale);
    }
    return scar_test_qw4_append_mat(wr, layer_idx, sub_id, rows, cols, codec_mode, use_e8_ms,
                                    scar_rank, use_int4_scar, num_col_spikes, seed, scale);
}

/* Builds complete synthetic Route 1 Qwen4-SCache bundle exercising ALL organs:
 *   - D=64, V=128, E=4, K=2, INTER=64, 2 layers, HC=4 (lowrank=16)
 *   - L0: Gated DeltaNet + MoE + Shared Expert + HC=4
 *   - L1: PLE/Engram (SCARENG1 E8-MS) + Transplanted SCache MH O(1) + .uscar v2 + MoE + Shared + HC=4
 *   - use_final_hc_only != 0: omits FINAL_NORM and emits root hyper_connection_mixer (FINAL_HC) with
 *     lowrank = 5*D > 4*D matching official Qwen/Qwen4-35B-A3B layout & stress-testing scratch sizing!
 *   - SCARBPE1 binary tokenizer + .uscar v2 with guaranteed-hit cartridge for GDPR wipe testing. */
/* Optional fixture flags for use_final_hc_only bitmask in scar_test_qw4_build_full_fixture_custom:
 *   bit 0 (1): emit FINAL_HC instead of FINAL_NORM
 *   bit 1 (2): emit Tier-2 promoted {DN_IN_A, DN_IN_B, QSA_K_PROJ, QSA_V_PROJ} as RAW_FP16
 *   bit 2 (4): adversarial — emit non-allowlisted DN_IN_QKV as RAW_FP16 (must be rejected!)
 *   bit 3 (8): adversarial — poison 1 FP16 element of DN_IN_A with 0x7E00 (qNaN, must be rejected!)
 *   bit 4 (16): non-contiguous MOESLAB1 — pack all gate_up blobs before all down blobs (exercises Split-Blob parallel pread!)
 *   bit 5 (32): omit HC + INPUT_NORM + POST_ATTN_NORM on all layers (exercises norm_in == d_batch_h_state @ norm_in_off!)
 *   bit 6 (64): emit separate RAW_FP16 EMBED_TOKENS & LM_HEAD (Apex Backbone)
 *   bit 7 (128): emit tied RAW_FP16 EMBED_TOKENS without separate LM_HEAD
 *   bit 8 (256): encode dense/MoE/embed projections with Twisted-E8 (Dual/Race4/Triple)
 *   bit 9 (512): adversarial — poison RAW_FP16 EMBED_TOKENS with 0x7E00 (qNaN, must be rejected!)
 *   bit 10 (1024): encode all 6 HC {DOWN,UP} matrices as INT4_BLK64 SC2D_BLOB (HC-INT4)
 *   bit 11 (2048): encode embed/dense/MoE with Wave U2B codecs (JOINT_RACE4_E8, E8H_12B; +HOLO4_E8H_14B when V1=1)
 *   bit 12 (4096): explicitly emit legacy v1 codecs (D4_VQ4, TWISTED_DUAL_E8, RACE4_TWISTED_E8, HOLO4_E8H_14B) for V1=0 fail-closed & V1=1 compat tests */
#define SCAR_TEST_QW4_FIX_FINAL_HC        1
#define SCAR_TEST_QW4_FIX_RAW_F16_T2      2
#define SCAR_TEST_QW4_FIX_BAD_RAW_F16_QKV 4
#define SCAR_TEST_QW4_FIX_BAD_NAN_F16     8
#define SCAR_TEST_QW4_FIX_SPLIT_MOE_BLOB  16
#define SCAR_TEST_QW4_FIX_NO_HC_NO_NORM   32
#define SCAR_TEST_QW4_FIX_APEX_HEADS_F16  64
#define SCAR_TEST_QW4_FIX_APEX_TIED_HEAD  128
#define SCAR_TEST_QW4_FIX_TWISTED_E8_MOE  256
#define SCAR_TEST_QW4_FIX_BAD_NAN_EMBED   512
#define SCAR_TEST_QW4_FIX_HC_INT4         1024
#define SCAR_TEST_QW4_FIX_WAVE_U2B_CODECS 2048
#define SCAR_TEST_QW4_FIX_LEGACY_V1_CODECS 4096
#define SCAR_TEST_QW4_FIX_FAST_MOE_SMALL_B 8192

static inline int scar_test_qw4_build_full_fixture_custom(
    const char* p_model,
    const char* p_engram,
    const char* p_bpe,
    const char* p_uscar,
    uint64_t* out_cartridge_hash,
    int use_final_hc_only,
    uint32_t moe_inter_override,
    uint32_t top_k_override,
    int include_moe
) {
    const int flag_fhc       = (use_final_hc_only & SCAR_TEST_QW4_FIX_FINAL_HC) != 0;
    const int flag_raw_t2    = (use_final_hc_only & SCAR_TEST_QW4_FIX_RAW_F16_T2) != 0;
    const int flag_bad_qkv   = (use_final_hc_only & SCAR_TEST_QW4_FIX_BAD_RAW_F16_QKV) != 0;
    const int flag_bad_nan   = (use_final_hc_only & SCAR_TEST_QW4_FIX_BAD_NAN_F16) != 0;
    const int flag_split_moe = (use_final_hc_only & SCAR_TEST_QW4_FIX_SPLIT_MOE_BLOB) != 0;
    const int flag_no_hcn    = (use_final_hc_only & SCAR_TEST_QW4_FIX_NO_HC_NO_NORM) != 0;
    const int flag_apex_hdr  = (use_final_hc_only & SCAR_TEST_QW4_FIX_APEX_HEADS_F16) != 0;
    const int flag_apex_tied = (use_final_hc_only & SCAR_TEST_QW4_FIX_APEX_TIED_HEAD) != 0;
    const int flag_twisted   = (use_final_hc_only & SCAR_TEST_QW4_FIX_TWISTED_E8_MOE) != 0;
    const int flag_bad_emb   = (use_final_hc_only & SCAR_TEST_QW4_FIX_BAD_NAN_EMBED) != 0;
    const int flag_hc_int4   = (use_final_hc_only & SCAR_TEST_QW4_FIX_HC_INT4) != 0;
    const int flag_u2b       = (use_final_hc_only & SCAR_TEST_QW4_FIX_WAVE_U2B_CODECS) != 0;
    const int flag_legacy_v1 = (use_final_hc_only & SCAR_TEST_QW4_FIX_LEGACY_V1_CODECS) != 0;
    const int flag_fast_moe  = (use_final_hc_only & SCAR_TEST_QW4_FIX_FAST_MOE_SMALL_B) != 0;
    const uint32_t D = 64u, V = 128u, HC = flag_no_hcn ? 1u : 4u, HC_LR = 16u;
    const uint32_t E = include_moe ? 4u : 0u;
    const uint32_t K = include_moe ? ((top_k_override > 0u && top_k_override <= 4u) ? top_k_override : 2u) : 0u;
    const uint32_t INTER = (moe_inter_override >= 64u && (moe_inter_override & 63u) == 0u) ? moe_inter_override : 64u;
    const uint32_t FINAL_HC_LR = 5u * D; /* > 4*D: permanently guards root lowrank scratch sizing! */
    const uint32_t ENG_H = 4u, ENG_RD = 64u, ENG_DIM = ENG_H * ENG_RD; /* 256 */
    const uint32_t NUM_LAYERS = 2u;

    ScarQw4StreamWriter wr;
    memset(&wr, 0, sizeof(wr));
    if (scar_qw4_writer_begin(&wr, p_model, SCAR_QW4_FLAG_HAS_SCACHE_10 | SCAR_QW4_FLAG_HAS_ENGRAM_EXT,
                              D, NUM_LAYERS, V, E, K, 256u) != 0) {
        return -1;
    }

    /* Root tensors */
    int emb_rc = 0, lm_rc = 0;
    if (flag_bad_emb) {
        uint16_t* bad_e = (uint16_t*)calloc((size_t)V * (size_t)D, sizeof(uint16_t));
        if (bad_e == NULL) { scar_qw4_writer_abort(&wr); return -1; }
        bad_e[17] = 0x7E00u; /* FP16 qNaN inside RAW_FP16 embed_tokens */
        emb_rc = scar_qw4_writer_append_tensor(
            &wr, scar_qw4_make_tensor_id(0xFFFFFFFFu, SCAR_QW4_SUB_EMBED_TOKENS), 0xFFFFFFFFu,
            SCAR_QW4_TKIND_RAW_FP16, SCAR_QW4_SUB_EMBED_TOKENS, V, D, 0u,
            (const uint8_t*)bad_e, (uint64_t)V * (uint64_t)D * 2ULL);
        free(bad_e);
        lm_rc = scar_test_qw4_append_f16(&wr, 0xFFFFFFFFu, SCAR_QW4_SUB_LM_HEAD, V, D, 12u, 0.25f);
    } else if (flag_apex_hdr || flag_apex_tied) {
        emb_rc = scar_test_qw4_append_f16(&wr, 0xFFFFFFFFu, SCAR_QW4_SUB_EMBED_TOKENS, V, D, 11u, 0.35f);
        if (!flag_apex_tied) {
            lm_rc = scar_test_qw4_append_f16(&wr, 0xFFFFFFFFu, SCAR_QW4_SUB_LM_HEAD, V, D, 12u, 0.25f);
        }
    } else {
        uint32_t emb_cm = flag_legacy_v1 ? SCAR_SCI2D_CODEC_HOLO4_E8H_14B
                        : (flag_u2b
                            ? (scar_core_v1_enabled() ? SCAR_SCI2D_CODEC_HOLO4_E8H_14B : SCAR_SCI2D_CODEC_E8H_12B)
                            : (flag_twisted
                                ? (scar_core_v1_enabled() ? SCAR_SCI2D_CODEC_RACE4_TWISTED_E8 : SCAR_SCI2D_CODEC_JOINT_RACE4_E8)
                                : SCAR_SCI2D_CODEC_GOSSET_E8));
        emb_rc = scar_test_qw4_append_mat(&wr, 0xFFFFFFFFu, SCAR_QW4_SUB_EMBED_TOKENS, V, D,
                                          emb_cm, (emb_cm == SCAR_SCI2D_CODEC_GOSSET_E8) ? 1 : 0,
                                          0u, 0, 0u, 11u, 0.35f);
        lm_rc  = scar_test_qw4_append_mat(&wr, 0xFFFFFFFFu, SCAR_QW4_SUB_LM_HEAD, V, D, SCAR_SCI2D_CODEC_INT4_BLK64, 0, 4u, 1, 2u, 12u, 0.25f);
    }
    if (emb_rc != 0 || lm_rc != 0) {
        scar_qw4_writer_abort(&wr);
        return -1;
    }
    if (flag_fhc) {
        if (scar_test_qw4_append_f32(&wr, 0xFFFFFFFFu, SCAR_QW4_SUB_FINAL_HC_NORM, HC * D, 0.1f) != 0 ||
            scar_test_qw4_append_mat_t2(&wr, 0xFFFFFFFFu, SCAR_QW4_SUB_FINAL_HC_DOWN, FINAL_HC_LR, HC * D, SCAR_SCI2D_CODEC_INT4_BLK64, 0, 0u, 0, 2u, 13u, 0.1f, !flag_hc_int4) != 0 ||
            scar_test_qw4_append_mat_t2(&wr, 0xFFFFFFFFu, SCAR_QW4_SUB_FINAL_HC_UP, HC * D, FINAL_HC_LR, SCAR_SCI2D_CODEC_INT4_BLK64, 0, 0u, 0, 2u, 14u, 0.1f, !flag_hc_int4) != 0) {
            scar_qw4_writer_abort(&wr);
            return -1;
        }
    } else {
        if (scar_test_qw4_append_f32(&wr, 0xFFFFFFFFu, SCAR_QW4_SUB_FINAL_NORM, D, 0.1f) != 0) {
            scar_qw4_writer_abort(&wr);
            return -1;
        }
    }

    /* L0: Asymmetric GQA DeltaNet (nk=1, nv=2, kd=32, vd=32 -> qkv_tot=2*32+64=128=2*D) + HC=4
     * Permanently exercises real Qwen4-35B asymmetric GQA ratio nv/nk = 2 (matches nk=16, nv=32). */
    int dn_a_rc = 0;
    if (flag_bad_nan) {
        uint16_t bad_h[2u * 64u];
        memset(bad_h, 0, sizeof(bad_h));
        bad_h[5] = 0x7E00u; /* FP16 qNaN */
        dn_a_rc = scar_qw4_writer_append_tensor(
            &wr, scar_qw4_make_tensor_id(0u, SCAR_QW4_SUB_DN_IN_A), 0u,
            SCAR_QW4_TKIND_RAW_FP16, SCAR_QW4_SUB_DN_IN_A, 2u, D, 0u,
            (const uint8_t*)bad_h, sizeof(bad_h));
    } else {
        const uint32_t dn_ab_cm = flag_legacy_v1 ? SCAR_SCI2D_CODEC_D4_VQ4 : SCAR_SCI2D_CODEC_GOSSET_E8;
        dn_a_rc = scar_test_qw4_append_mat_t2(&wr, 0u, SCAR_QW4_SUB_DN_IN_A, 2u, D, dn_ab_cm, 0, 0u, 0, 0u, 23u, 0.1f, flag_raw_t2);
    }
    if ((!flag_no_hcn && scar_test_qw4_append_f32(&wr, 0u, SCAR_QW4_SUB_INPUT_NORM, D, 0.1f) != 0) ||
        (!flag_no_hcn && scar_test_qw4_append_f32(&wr, 0u, SCAR_QW4_SUB_POST_ATTN_NORM, D, 0.1f) != 0) ||
        (flag_bad_qkv
            ? scar_test_qw4_append_f16(&wr, 0u, SCAR_QW4_SUB_DN_IN_QKV, 2u * D, D, 21u, 0.2f)
            : scar_test_qw4_append_mat_t2(&wr, 0u, SCAR_QW4_SUB_DN_IN_QKV, 2u * D, D,
                                          flag_u2b ? SCAR_SCI2D_CODEC_JOINT_RACE4_E8
                                          : (flag_twisted ? SCAR_SCI2D_CODEC_TWISTED_TRIPLE_E8 : SCAR_SCI2D_CODEC_GOSSET_E8),
                                          (flag_u2b || flag_twisted) ? 0 : 1, 2u, 0, 0u, 21u, 0.2f, flag_raw_t2)) != 0 ||
        scar_test_qw4_append_mat_t2(&wr, 0u, SCAR_QW4_SUB_DN_IN_Z, D, D, SCAR_SCI2D_CODEC_GOSSET_E8, 0, 0u, 0, 0u, 22u, 0.2f, flag_raw_t2) != 0 ||
        dn_a_rc != 0 ||
        scar_test_qw4_append_mat_t2(&wr, 0u, SCAR_QW4_SUB_DN_IN_B, 2u, D,
                                    flag_legacy_v1 ? SCAR_SCI2D_CODEC_D4_VQ4 : SCAR_SCI2D_CODEC_GOSSET_E8,
                                    0, 0u, 0, 0u, 24u, 0.1f, flag_raw_t2) != 0 ||
        scar_test_qw4_append_mat_t2(&wr, 0u, SCAR_QW4_SUB_DN_OUT_PROJ, D, D, SCAR_SCI2D_CODEC_INT4_BLK64, 0, 2u, 1, 1u, 25u, 0.2f, flag_raw_t2) != 0 ||
        scar_test_qw4_append_f16(&wr, 0u, SCAR_QW4_SUB_DN_CONV1D, 2u * D, 4u, 26u, 0.25f) != 0 ||
        scar_test_qw4_append_f32(&wr, 0u, SCAR_QW4_SUB_DN_A_LOG, 2u, -0.5f) != 0 ||
        scar_test_qw4_append_f32(&wr, 0u, SCAR_QW4_SUB_DN_DT_BIAS, 2u, 0.1f) != 0 ||
        scar_test_qw4_append_f32(&wr, 0u, SCAR_QW4_SUB_DN_NORM, 32u, 1.0f) != 0) {
        scar_qw4_writer_abort(&wr);
        return -1;
    }

    /* L1: PLE/Engram (including norm_key/query/conv + dilated conv1d + RAW_I64 metadata) + SCache MH O(1) */
    const int64_t ple_mults[3] = { 1315423911LL, 2654435761LL, 1000003LL };
    const int64_t ple_hoff[4]  = { 0LL, 16LL, 32LL, 48LL };
    const int64_t ple_hvoc[4]  = { 16LL, 16LL, 16LL, 16LL };
    if ((!flag_no_hcn && scar_test_qw4_append_f32(&wr, 1u, SCAR_QW4_SUB_INPUT_NORM, D, 0.1f) != 0) ||
        (!flag_no_hcn && scar_test_qw4_append_f32(&wr, 1u, SCAR_QW4_SUB_POST_ATTN_NORM, D, 0.1f) != 0) ||
        scar_test_qw4_append_mat(&wr, 1u, SCAR_QW4_SUB_PLE_KEY_PROJ, HC * D, ENG_DIM, SCAR_SCI2D_CODEC_GOSSET_E8, 1, 0u, 0, 0u, 30u, 0.15f) != 0 ||
        scar_test_qw4_append_mat(&wr, 1u, SCAR_QW4_SUB_PLE_VALUE_PROJ, D, ENG_DIM, SCAR_SCI2D_CODEC_GOSSET_E8, 1, 0u, 0, 0u, 31u, 0.15f) != 0 ||
        scar_test_qw4_append_f32(&wr, 1u, SCAR_QW4_SUB_PLE_NORM_KEY, HC * D, 0.1f) != 0 ||
        scar_test_qw4_append_f32(&wr, 1u, SCAR_QW4_SUB_PLE_NORM_QUERY, HC * D, 0.1f) != 0 ||
        scar_test_qw4_append_f32(&wr, 1u, SCAR_QW4_SUB_PLE_NORM_CONV, HC * D, 0.1f) != 0 ||
        scar_test_qw4_append_f16(&wr, 1u, SCAR_QW4_SUB_PLE_CONV1D, HC * D, 4u, 32u, 0.25f) != 0 ||
        scar_qw4_writer_append_tensor(&wr, scar_qw4_make_tensor_id(1u, SCAR_QW4_SUB_PLE_MULTIPLIERS), 1u,
                                      SCAR_QW4_TKIND_RAW_I64, SCAR_QW4_SUB_PLE_MULTIPLIERS, 3u, 1u, 0u,
                                      (const uint8_t*)ple_mults, sizeof(ple_mults)) != 0 ||
        scar_qw4_writer_append_tensor(&wr, scar_qw4_make_tensor_id(1u, SCAR_QW4_SUB_PLE_HEAD_OFFSETS), 1u,
                                      SCAR_QW4_TKIND_RAW_I64, SCAR_QW4_SUB_PLE_HEAD_OFFSETS, 4u, 1u, 0u,
                                      (const uint8_t*)ple_hoff, sizeof(ple_hoff)) != 0 ||
        scar_qw4_writer_append_tensor(&wr, scar_qw4_make_tensor_id(1u, SCAR_QW4_SUB_PLE_HEAD_VOCABS), 1u,
                                      SCAR_QW4_TKIND_RAW_I64, SCAR_QW4_SUB_PLE_HEAD_VOCABS, 4u, 1u, 0u,
                                      (const uint8_t*)ple_hvoc, sizeof(ple_hvoc)) != 0 ||
        /* Asymmetric GQA QSA matching Qwen4-35B ratio: o_in=2*D (128), kv_out=D/2 (32), hd=16 -> n_q=8, n_kv=2 (4:1 GQA), has_q_gate=1 */
        scar_test_qw4_append_mat_t2(&wr, 1u, SCAR_QW4_SUB_QSA_Q_PROJ, 4u * D, D,
                                    flag_u2b ? SCAR_SCI2D_CODEC_E8H_12B
                                    : (flag_twisted
                                        ? (scar_core_v1_enabled() ? SCAR_SCI2D_CODEC_RACE4_TWISTED_E8 : SCAR_SCI2D_CODEC_JOINT_RACE4_E8)
                                        : SCAR_SCI2D_CODEC_GOSSET_E8),
                                    (flag_u2b || flag_twisted) ? 0 : 1, 2u, 1, 0u, 33u, 0.2f, flag_raw_t2) != 0 ||
        scar_test_qw4_append_mat_t2(&wr, 1u, SCAR_QW4_SUB_QSA_K_PROJ, D / 2u, D, SCAR_SCI2D_CODEC_GOSSET_E8, 1, 0u, 0, 0u, 34u, 0.2f, flag_raw_t2) != 0 ||
        scar_test_qw4_append_mat_t2(&wr, 1u, SCAR_QW4_SUB_QSA_V_PROJ, D / 2u, D, SCAR_SCI2D_CODEC_GOSSET_E8, 1, 0u, 0, 0u, 35u, 0.2f, flag_raw_t2) != 0 ||
        scar_test_qw4_append_mat_t2(&wr, 1u, SCAR_QW4_SUB_QSA_O_PROJ, D, 2u * D, SCAR_SCI2D_CODEC_GOSSET_E8, 1, 2u, 0, 1u, 36u, 0.2f, flag_raw_t2) != 0 ||
        scar_test_qw4_append_f32(&wr, 1u, SCAR_QW4_SUB_QSA_Q_NORM, 16u, 0.1f) != 0 ||
        scar_test_qw4_append_f32(&wr, 1u, SCAR_QW4_SUB_QSA_K_NORM, 16u, 0.1f) != 0) {
        scar_qw4_writer_abort(&wr);
        return -1;
    }

    /* Hyper-Connections (hc_count=4 unless flag_no_hcn) + optional MoE on both layers */
    for (uint32_t l = 0u; l < NUM_LAYERS; ++l) {
        if (!flag_no_hcn &&
            (scar_test_qw4_append_f32(&wr, l, SCAR_QW4_SUB_HC_ATTN_NORM, HC * D, 0.1f) != 0 ||
             scar_test_qw4_append_mat_t2(&wr, l, SCAR_QW4_SUB_HC_ATTN_DOWN, HC_LR, HC * D, SCAR_SCI2D_CODEC_INT4_BLK64, 0, 0u, 0, 0u, 40u + l * 10u, 0.1f, !flag_hc_int4) != 0 ||
             scar_test_qw4_append_mat_t2(&wr, l, SCAR_QW4_SUB_HC_ATTN_UP, HC * D, HC_LR, SCAR_SCI2D_CODEC_INT4_BLK64, 0, 0u, 0, 0u, 41u + l * 10u, 0.1f, !flag_hc_int4) != 0 ||
             scar_test_qw4_append_f16(&wr, l, SCAR_QW4_SUB_HC_ATTN_INJECT, HC, HC * D, 42u + l * 10u, 0.1f) != 0 ||
             scar_test_qw4_append_f32(&wr, l, SCAR_QW4_SUB_HC_MLP_NORM, HC * D, 0.1f) != 0 ||
             scar_test_qw4_append_mat_t2(&wr, l, SCAR_QW4_SUB_HC_MLP_DOWN, HC_LR, HC * D, SCAR_SCI2D_CODEC_INT4_BLK64, 0, 0u, 0, 0u, 43u + l * 10u, 0.1f, !flag_hc_int4) != 0 ||
             scar_test_qw4_append_mat_t2(&wr, l, SCAR_QW4_SUB_HC_MLP_UP, HC * D, HC_LR, SCAR_SCI2D_CODEC_INT4_BLK64, 0, 0u, 0, 0u, 44u + l * 10u, 0.1f, !flag_hc_int4) != 0 ||
             scar_test_qw4_append_f16(&wr, l, SCAR_QW4_SUB_HC_MLP_INJECT, HC, HC * D, 45u + l * 10u, 0.1f) != 0)) {
            scar_qw4_writer_abort(&wr);
            return -1;
        }
        if (!include_moe) continue;
        /* include_moe == 2: L0 has_shared=1, L1 has_shared=0 (exercises both MTLSharedEvent overlap & non-shared drain!) */
        const uint32_t layer_has_shared = (include_moe == 2 && l == 1u) ? 0u : 1u;
        if (scar_test_qw4_append_f16(&wr, l, SCAR_QW4_SUB_MOE_GATE, E, D, 50u + l * 10u, 0.2f) != 0) {
            scar_qw4_writer_abort(&wr);
            return -1;
        }
        if (layer_has_shared != 0u &&
            scar_test_qw4_append_f16(&wr, l, SCAR_QW4_SUB_MOE_SHARED_GATE, 1u, D, 51u + l * 10u, 0.2f) != 0) {
            scar_qw4_writer_abort(&wr);
            return -1;
        }
        uint8_t* eblobs[11];
        size_t elens[11];
        ScarMoeSlabEntryInput ents[11];
        memset(eblobs, 0, sizeof(eblobs));
        uint32_t idx = 0u;
        int e_ok = 1;
        /* Single DRY loop for both contiguous (gu0,dn0,gu1,dn1,...) and Split-Blob (gu0..gu{E-1}, dn0..dn{E-1}) layouts. */
        for (uint32_t step = 0u; e_ok && step < 2u * E; ++step) {
            const uint32_t e  = flag_split_moe ? (step % E) : (step >> 1);
            const uint32_t pk = flag_split_moe ? (step / E) : (step & 1u);
            const uint32_t cm = flag_legacy_v1
                ? ((e == 0u) ? SCAR_SCI2D_CODEC_D4_VQ4 :
                   (e == 1u) ? SCAR_SCI2D_CODEC_TWISTED_DUAL_E8 :
                   (e == 2u) ? SCAR_SCI2D_CODEC_RACE4_TWISTED_E8 : SCAR_SCI2D_CODEC_HOLO4_E8H_14B)
                : (flag_fast_moe
                    ? (((e & 1u) == 0u) ? SCAR_SCI2D_CODEC_JOINT_RACE4_E8 : SCAR_SCI2D_CODEC_E8H_12B)
                    : (flag_u2b
                    ? ((e == 0u) ? SCAR_SCI2D_CODEC_JOINT_RACE4_E8 :
                       (e == 1u) ? SCAR_SCI2D_CODEC_E8H_12B :
                       (scar_core_v1_enabled() ? SCAR_SCI2D_CODEC_HOLO4_E8H_14B : SCAR_SCI2D_CODEC_JOINT_RACE4_E8))
                    : (flag_twisted
                        ? (scar_core_v1_enabled()
                            ? ((e == 0u) ? SCAR_SCI2D_CODEC_TWISTED_DUAL_E8 :
                               (e == 1u) ? SCAR_SCI2D_CODEC_RACE4_TWISTED_E8 : SCAR_SCI2D_CODEC_TWISTED_TRIPLE_E8)
                            : ((e == 0u) ? SCAR_SCI2D_CODEC_TWISTED_TRIPLE_E8 :
                               (e == 1u) ? SCAR_SCI2D_CODEC_JOINT_RACE4_E8 : SCAR_SCI2D_CODEC_TWISTED_TRIPLE_E8))
                        : ((e == 0u) ? SCAR_SCI2D_CODEC_GOSSET_E8 :
                           (e == 1u) ? SCAR_SCI2D_CODEC_TWISTED_TRIPLE_E8 : SCAR_SCI2D_CODEC_INT4_BLK64))));
            const int use_ms_e   = (cm == SCAR_SCI2D_CODEC_GOSSET_E8) ? 1 : 0;
            const uint32_t sr_gu = flag_fast_moe ? 0u : ((flag_u2b || flag_twisted) ? ((e == 3u) ? 2u : 0u) : ((e & 1u) ? 2u : 0u));
            const uint32_t sp_gu = (!flag_fast_moe && (flag_u2b || flag_twisted) && e == 3u) ? 1u : 0u;
            if (pk == 0u) {
                eblobs[idx] = scar_test_qw4_encode_mat(2u * INTER, D, cm, 1, use_ms_e, sr_gu, (e == 3u) ? 1 : 0, 0, sp_gu, 600u + l * 100u + e * 2u, 0.15f, &elens[idx]);
            } else {
                eblobs[idx] = scar_test_qw4_encode_mat(D, INTER, cm, 1, use_ms_e, 0u, 0, 0, 0u, 601u + l * 100u + e * 2u, 0.15f, &elens[idx]);
            }
            if (!eblobs[idx]) { e_ok = 0; break; }
            ents[idx].expert_id = e; ents[idx].proj_kind = pk; ents[idx].blob = eblobs[idx]; ents[idx].byte_len = (uint32_t)elens[idx];
            idx++;
        }
        if (e_ok && layer_has_shared != 0u) {
            eblobs[idx] = scar_test_qw4_encode_mat(INTER, D, SCAR_SCI2D_CODEC_GOSSET_E8, 1, 1, 0u, 0, 0, 0u, 800u + l, 0.15f, &elens[idx]);
            ents[idx].expert_id = E; ents[idx].proj_kind = 2u; ents[idx].blob = eblobs[idx]; ents[idx].byte_len = (uint32_t)elens[idx]; idx++;
            eblobs[idx] = scar_test_qw4_encode_mat(INTER, D, SCAR_SCI2D_CODEC_GOSSET_E8, 1, 1, 0u, 0, 0, 0u, 801u + l, 0.15f, &elens[idx]);
            ents[idx].expert_id = E; ents[idx].proj_kind = 3u; ents[idx].blob = eblobs[idx]; ents[idx].byte_len = (uint32_t)elens[idx]; idx++;
            eblobs[idx] = scar_test_qw4_encode_mat(D, INTER, SCAR_SCI2D_CODEC_GOSSET_E8, 1, 1, 0u, 0, 0, 0u, 802u + l, 0.15f, &elens[idx]);
            ents[idx].expert_id = E; ents[idx].proj_kind = 4u; ents[idx].blob = eblobs[idx]; ents[idx].byte_len = (uint32_t)elens[idx]; idx++;
            if (!eblobs[8] || !eblobs[9] || !eblobs[10]) e_ok = 0;
        }
        size_t ssz = e_ok ? scar_qw4_pack_moe_slab_to_buf(E, layer_has_shared, K, ents, idx, NULL, 0u) : 0u;
        uint8_t* slab = (ssz > 0u) ? (uint8_t*)malloc(ssz) : NULL;
        int sl_rc = -1;
        if (slab && scar_qw4_pack_moe_slab_to_buf(E, layer_has_shared, K, ents, idx, slab, ssz) == ssz) {
            sl_rc = scar_qw4_writer_append_tensor(
                &wr, scar_qw4_make_tensor_id(l, SCAR_QW4_SUB_MOE_SLAB), l,
                SCAR_QW4_TKIND_LAYER_MOE_SLAB, SCAR_QW4_SUB_MOE_SLAB, E, INTER, layer_has_shared, slab, (uint64_t)ssz);
        }
        free(slab);
        for (uint32_t j = 0u; j < 11u; ++j) free(eblobs[j]);
        if (sl_rc != 0) { scar_qw4_writer_abort(&wr); return -1; }
    }
    if (scar_qw4_writer_commit(&wr) != 0) return -1;

    /* SCARENG1 external table (4 heads x 16 rows = 64 rows, row_dim=64, E8-MS) */
    if (p_engram != NULL) {
        const int64_t mults[3] = { 1315423911LL, 2654435761LL, 1000003LL };
        const int64_t hoff[4]  = { 0LL, 16LL, 32LL, 48LL };
        const int64_t hvoc[4]  = { 16LL, 16LL, 16LL, 16LL };
        ScarEngramStreamWriter ew;
        memset(&ew, 0, sizeof(ew));
        if (scar_engram_writer_begin(&ew, p_engram, ENG_RD, 1, ENG_H, 3u, 64ULL, mults, hoff, hvoc) != 0) return -1;
        float* rows_f = (float*)malloc(64u * ENG_RD * sizeof(float));
        if (!rows_f) { scar_engram_writer_abort(&ew); return -1; }
        scar_test_qw4_fill_harmonic(rows_f, 64u, ENG_RD, 901u, 0.3f);
        int erc = scar_engram_writer_append_rows_f32(&ew, rows_f, 64ULL);
        free(rows_f);
        if (erc != 0 || scar_engram_writer_commit(&ew) != 0) { scar_engram_writer_abort(&ew); return -1; }
    }

    /* SCARBPE1 binary tokenizer (128 byte tokens) */
    if (p_bpe != NULL) {
        uint32_t offs[129];
        uint8_t strs[128];
        for (uint32_t i = 0u; i < 128u; ++i) {
            offs[i] = i;
            strs[i] = (uint8_t)i;
        }
        offs[128] = 128u;
        size_t bsz = scar_bpe_pack_to_buf(128u, 0u, 1u, 2u, offs, strs, 128u, NULL, NULL, 0u);
        uint8_t* bbuf = (uint8_t*)malloc(bsz);
        if (!bbuf) return -1;
        size_t bgot = scar_bpe_pack_to_buf(128u, 0u, 1u, 2u, offs, strs, 128u, NULL, bbuf, bsz);
        int brc = (bgot == bsz) ? scar_write_buffer_atomic(p_bpe, bbuf, bsz) : -1;
        free(bbuf);
        if (brc != 0) return -1;
    }

    /* .uscar v2 store (num_buckets=1, horizon_kappa=-1.0f -> guaranteed recall hit before GDPR 0x00 wipe!) */
    if (p_uscar != NULL) {
        const uint64_t chash = 0xDEAD00C0DE123456ULL;
        if (out_cartridge_hash != NULL) *out_cartridge_hash = chash;
        if (uscar_v2_create_file(p_uscar, D, D, 1u, 8u, 4u) != 0) return -1;
        ScarMmapView um;
        if (scar_mmap_open(p_uscar, 1, &um) != 0) return -1;
        float q_obs[4 * 64], y_obs[4 * 64];
        scar_build_harmonic_unit_frame_f32(q_obs, 4, (int)D, 7777ULL);
        scar_build_harmonic_unit_frame_f32(y_obs, 4, (int)D, 8888ULL);
        for (int i = 0; i < 4 * 64; ++i) y_obs[i] *= 2.0f;
        int mrc = uscar_v2_mint_rrr_cartridge(&um, chash, q_obs, y_obs, 4, 4u, 1.0e-2f, -1.0f);
        scar_mmap_close(&um);
        if (mrc != 0) return -1;
    }
    return 0;
}

static inline int scar_test_qw4_build_full_fixture_ex(
    const char* p_model,
    const char* p_engram,
    const char* p_bpe,
    const char* p_uscar,
    uint64_t* out_cartridge_hash,
    int use_final_hc_only
) {
    return scar_test_qw4_build_full_fixture_custom(
        p_model, p_engram, p_bpe, p_uscar, out_cartridge_hash, use_final_hc_only, 64u, 2u, 1);
}

static inline int scar_test_qw4_build_full_fixture(
    const char* p_model,
    const char* p_engram,
    const char* p_bpe,
    const char* p_uscar,
    uint64_t* out_cartridge_hash
) {
    return scar_test_qw4_build_full_fixture_ex(p_model, p_engram, p_bpe, p_uscar, out_cartridge_hash, 0);
}

static inline uint8_t* scar_test_qw4_pack_e8h14b_pure_tile512(
    uint32_t rows,
    uint32_t cols,
    uint32_t seed,
    size_t* out_len
) {
    if (rows == 0u || cols == 0u || (cols % 512u) != 0u || out_len == NULL) return NULL;
    const uint32_t bpr = cols >> 6;
    const uint32_t nb  = rows * bpr;
    const uint32_t n_tiles = rows * (cols / 512u);
    uint16_t* rm   = (uint16_t*)malloc((size_t)rows * sizeof(uint16_t));
    int16_t*  re   = (int16_t*)calloc((size_t)rows, sizeof(int16_t));
    uint16_t* cm   = (uint16_t*)malloc((size_t)cols * sizeof(uint16_t));
    int16_t*  ce   = (int16_t*)calloc((size_t)cols, sizeof(int16_t));
    uint16_t* sc   = (uint16_t*)malloc((size_t)n_tiles * sizeof(uint16_t));
    uint8_t*  cd   = (uint8_t*)calloc((size_t)nb * 12u, 1u);
    uint16_t* hi16 = (uint16_t*)calloc((size_t)nb, sizeof(uint16_t));
    if (!rm || !re || !cm || !ce || !sc || !cd || !hi16) {
        free(rm); free(re); free(cm); free(ce); free(sc); free(cd); free(hi16);
        return NULL;
    }
    for (uint32_t r = 0u; r < rows; ++r) rm[r] = SCAR_FP16_ONE_BITS;
    for (uint32_t c = 0u; c < cols; ++c) cm[c] = SCAR_FP16_ONE_BITS;
    for (uint32_t t = 0u; t < n_tiles; ++t) {
        sc[t] = (uint16_t)scar_core_f32_to_f16_bits(0.06f + 0.01f * (float)((t + seed) & 7u));
    }
    static const uint16_t k_special_ois[8] = { 0u, 1u, 255u, 256u, 512u, 768u, 1019u, 452u };
    for (uint32_t b = 0u; b < nb; ++b) {
        uint16_t h16 = 0u;
        for (uint32_t g = 0u; g < 8u; ++g) {
            uint16_t oi = (b == 0u)
                ? k_special_ois[g]
                : (uint16_t)(1u + (((b + seed) * 97u + g * 131u + 255u) % SCAR_E8H10_MAX_ORBIT));
            uint8_t h4 = (oi == 0u) ? 0u : (uint8_t)(((b + seed) * 3u + g * 5u + 1u) & 15u);
            cd[(size_t)b * 12u + g] = (uint8_t)(oi & 0xFFu);
            cd[(size_t)b * 12u + 8u + (g >> 1)] |= (uint8_t)((g & 1u) ? (h4 << 4u) : h4);
            h16 |= (uint16_t)(((oi >> 8u) & 3u) << (2u * g));
        }
        hi16[b] = h16;
    }
    ScarSci2DPrecomputedSpec sp;
    memset(&sp, 0, sizeof(sp));
    sp.rows = rows; sp.cols = cols;
    sp.codec_mode = SCAR_SCI2D_CODEC_E8H_14B_PURE;
    sp.subflags2d = SCAR_SCI2D_SUBFLAG_BILATERAL_DEQ | SCAR_SCI2D_SUBFLAG_FP16_SCALES |
                    SCAR_SCI2D_SUBFLAG_FWHT_WIDE | SCAR_SCI2D_SUBFLAG_SCALE_TILE512;
    sp.row_m_f16 = rm; sp.row_exp2 = re;
    sp.col_m_f16 = cm; sp.col_exp2 = ce;
    sp.codes_u8 = cd; sp.e8_shells_u16 = hi16; sp.block_scales = sc;
    size_t need = scar_sci2d_pack_precomputed_to_buf(&sp, NULL, 0u);
    uint8_t* blob = (need > 0u) ? (uint8_t*)malloc(need) : NULL;
    size_t got = (blob != NULL) ? scar_sci2d_pack_precomputed_to_buf(&sp, blob, need) : 0u;
    free(rm); free(re); free(cm); free(ce); free(sc); free(cd); free(hi16);
    if (got != need || need == 0u) { free(blob); return NULL; }
    *out_len = got;
    return blob;
}

/* Compact D=512, INTER=512 Active-Pareto v2/v3 E2E Fixture (Wave 2C Quantum Observer Specialist Gate):
 * Exercises ALL 6 active v2/v3 codecs simultaneously under BOTH SCAR_ENABLE_V1=0 and SCAR_ENABLE_V1=1:
 *   - Untied RAW_FP16 embed_tokens (triggers Full-ZC embed_host_pread!)
 *   - LM_HEAD: INT4_BLK64 + FWHT_WIDE(512) + INT4_SCAR r=4 + COL_SPIKE_FP16=2
 *   - FINAL_HC + Layer HC: HC-INT4 (INT4_BLK64)
 *   - Layer 0 (DeltaNet + MoE) & Layer 1 (SCache MH O(1) + .uscar v2 + MoE):
 *     * Dense: GOSSET_E8+E8_MULTISHELL, INT4_BLK64+FWHT_WIDE, Tier-2 RAW_FP16 {DN_IN_A/B, QSA_K/V}
 *     * Routed Experts (4): e0=TWISTED_TRIPLE_E8(5)+FWHT_WIDE, e1=JOINT_RACE4_E8(6)+FWHT_WIDE,
 *       e2=E8H_12B(7)+FWHT_WIDE, e3=E8H_14B_PURE(9)+FWHT_WIDE+SCALE_TILE512 (oi in {0,1,255,256,512,768,1019})! */
static inline int scar_test_qw4_build_active_pareto_v3_fixture(
    const char* p_model,
    const char* p_uscar,
    uint64_t* out_cartridge_hash
) {
    const uint32_t D = 512u, V = 64u, HC = 4u, HC_LR = 16u, FINAL_HC_LR = 64u;
    const uint32_t E = 4u, K = 2u, INTER = 512u, NUM_LAYERS = 2u;

    ScarQw4StreamWriter wr;
    memset(&wr, 0, sizeof(wr));
    if (scar_qw4_writer_begin(&wr, p_model, SCAR_QW4_FLAG_HAS_SCACHE_10,
                              D, NUM_LAYERS, V, E, K, 256u) != 0) {
        return -1;
    }

    /* Root: untied RAW_FP16 embed_tokens + INT4_BLK64 FWHT-512 lm_head + HC-INT4 FINAL_HC */
    size_t lm_len = 0u;
    uint8_t* lm_blob = scar_test_qw4_encode_mat(
        V, D, SCAR_SCI2D_CODEC_INT4_BLK64, 1, 0, 4u, 1, 1, 2u, 9012u, 0.20f, &lm_len);
    if (lm_blob == NULL ||
        scar_test_qw4_append_f16(&wr, 0xFFFFFFFFu, SCAR_QW4_SUB_EMBED_TOKENS, V, D, 9011u, 0.25f) != 0 ||
        scar_qw4_writer_append_tensor(&wr, scar_qw4_make_tensor_id(0xFFFFFFFFu, SCAR_QW4_SUB_LM_HEAD), 0xFFFFFFFFu,
                                      SCAR_QW4_TKIND_SC2D_BLOB, SCAR_QW4_SUB_LM_HEAD, V, D, 0u, lm_blob, (uint64_t)lm_len) != 0 ||
        scar_test_qw4_append_f32(&wr, 0xFFFFFFFFu, SCAR_QW4_SUB_FINAL_HC_NORM, HC * D, 0.1f) != 0 ||
        scar_test_qw4_append_mat(&wr, 0xFFFFFFFFu, SCAR_QW4_SUB_FINAL_HC_DOWN, FINAL_HC_LR, HC * D, SCAR_SCI2D_CODEC_INT4_BLK64, 0, 0u, 0, 2u, 9013u, 0.1f) != 0 ||
        scar_test_qw4_append_mat(&wr, 0xFFFFFFFFu, SCAR_QW4_SUB_FINAL_HC_UP, HC * D, FINAL_HC_LR, SCAR_SCI2D_CODEC_INT4_BLK64, 0, 0u, 0, 2u, 9014u, 0.1f) != 0) {
        free(lm_blob);
        scar_qw4_writer_abort(&wr);
        return -1;
    }
    free(lm_blob);

    /* L0: Asymmetric GQA DeltaNet (nk=4, nv=8, kd=64, vd=64 -> qkv_tot=2*256+512=1024=2*D, z=512=D) */
    {
        size_t qkv_l = 0u, out_l = 0u;
        uint8_t* b_qkv = scar_test_qw4_encode_mat(2u * D, D, SCAR_SCI2D_CODEC_INT4_BLK64, 1, 0, 4u, 1, 1, 2u, 9021u, 0.15f, &qkv_l);
        uint8_t* b_out = scar_test_qw4_encode_mat(D, D, SCAR_SCI2D_CODEC_INT4_BLK64, 1, 0, 2u, 1, 1, 1u, 9025u, 0.15f, &out_l);
        int ok0 = (b_qkv != NULL && b_out != NULL &&
            scar_test_qw4_append_f32(&wr, 0u, SCAR_QW4_SUB_INPUT_NORM, D, 0.1f) == 0 &&
            scar_test_qw4_append_f32(&wr, 0u, SCAR_QW4_SUB_POST_ATTN_NORM, D, 0.1f) == 0 &&
            scar_qw4_writer_append_tensor(&wr, scar_qw4_make_tensor_id(0u, SCAR_QW4_SUB_DN_IN_QKV), 0u,
                                          SCAR_QW4_TKIND_SC2D_BLOB, SCAR_QW4_SUB_DN_IN_QKV, 2u * D, D, 0u, b_qkv, (uint64_t)qkv_l) == 0 &&
            scar_test_qw4_append_mat(&wr, 0u, SCAR_QW4_SUB_DN_IN_Z, D, D, SCAR_SCI2D_CODEC_GOSSET_E8, 1, 0u, 0, 0u, 9022u, 0.15f) == 0 &&
            scar_test_qw4_append_f16(&wr, 0u, SCAR_QW4_SUB_DN_IN_A, 8u, D, 9023u, 0.1f) == 0 &&
            scar_test_qw4_append_f16(&wr, 0u, SCAR_QW4_SUB_DN_IN_B, 8u, D, 9024u, 0.1f) == 0 &&
            scar_qw4_writer_append_tensor(&wr, scar_qw4_make_tensor_id(0u, SCAR_QW4_SUB_DN_OUT_PROJ), 0u,
                                          SCAR_QW4_TKIND_SC2D_BLOB, SCAR_QW4_SUB_DN_OUT_PROJ, D, D, 0u, b_out, (uint64_t)out_l) == 0 &&
            scar_test_qw4_append_f16(&wr, 0u, SCAR_QW4_SUB_DN_CONV1D, 2u * D, 4u, 9026u, 0.2f) == 0 &&
            scar_test_qw4_append_f32(&wr, 0u, SCAR_QW4_SUB_DN_A_LOG, 8u, -0.5f) == 0 &&
            scar_test_qw4_append_f32(&wr, 0u, SCAR_QW4_SUB_DN_DT_BIAS, 8u, 0.1f) == 0 &&
            scar_test_qw4_append_f32(&wr, 0u, SCAR_QW4_SUB_DN_NORM, 64u, 1.0f) == 0);
        free(b_qkv);
        free(b_out);
        if (!ok0) { scar_qw4_writer_abort(&wr); return -1; }
    }

    /* L1: Transplanted SCache MH O(1) (o_in=D=512, kv_out=128, hd=64 -> n_q=8, n_kv=2, has_q_gate=1) */
    {
        size_t q_l = 0u, o_l = 0u;
        uint8_t* b_q = scar_test_qw4_encode_mat(2u * D, D, SCAR_SCI2D_CODEC_INT4_BLK64, 1, 0, 2u, 1, 1, 1u, 9033u, 0.15f, &q_l);
        uint8_t* b_o = scar_test_qw4_encode_mat(D, D, SCAR_SCI2D_CODEC_GOSSET_E8, 1, 1, 2u, 0, 1, 1u, 9036u, 0.15f, &o_l);
        int ok1 = (b_q != NULL && b_o != NULL &&
            scar_test_qw4_append_f32(&wr, 1u, SCAR_QW4_SUB_INPUT_NORM, D, 0.1f) == 0 &&
            scar_test_qw4_append_f32(&wr, 1u, SCAR_QW4_SUB_POST_ATTN_NORM, D, 0.1f) == 0 &&
            scar_qw4_writer_append_tensor(&wr, scar_qw4_make_tensor_id(1u, SCAR_QW4_SUB_QSA_Q_PROJ), 1u,
                                          SCAR_QW4_TKIND_SC2D_BLOB, SCAR_QW4_SUB_QSA_Q_PROJ, 2u * D, D, 0u, b_q, (uint64_t)q_l) == 0 &&
            scar_test_qw4_append_f16(&wr, 1u, SCAR_QW4_SUB_QSA_K_PROJ, 128u, D, 9034u, 0.15f) == 0 &&
            scar_test_qw4_append_f16(&wr, 1u, SCAR_QW4_SUB_QSA_V_PROJ, 128u, D, 9035u, 0.15f) == 0 &&
            scar_qw4_writer_append_tensor(&wr, scar_qw4_make_tensor_id(1u, SCAR_QW4_SUB_QSA_O_PROJ), 1u,
                                          SCAR_QW4_TKIND_SC2D_BLOB, SCAR_QW4_SUB_QSA_O_PROJ, D, D, 0u, b_o, (uint64_t)o_l) == 0 &&
            scar_test_qw4_append_f32(&wr, 1u, SCAR_QW4_SUB_QSA_Q_NORM, 64u, 0.1f) == 0 &&
            scar_test_qw4_append_f32(&wr, 1u, SCAR_QW4_SUB_QSA_K_NORM, 64u, 0.1f) == 0);
        free(b_q);
        free(b_o);
        if (!ok1) { scar_qw4_writer_abort(&wr); return -1; }
    }

    /* HC-INT4 + MoE (4 active Pareto expert codecs {5, 6, 7, 9+SCALE_TILE512} + INT4 shared expert) */
    static const uint32_t k_active_exp_cm[4] = {
        SCAR_SCI2D_CODEC_TWISTED_TRIPLE_E8,
        SCAR_SCI2D_CODEC_JOINT_RACE4_E8,
        SCAR_SCI2D_CODEC_E8H_12B,
        SCAR_SCI2D_CODEC_E8H_14B_PURE
    };
    for (uint32_t l = 0u; l < NUM_LAYERS; ++l) {
        if (scar_test_qw4_append_f32(&wr, l, SCAR_QW4_SUB_HC_ATTN_NORM, HC * D, 0.1f) != 0 ||
            scar_test_qw4_append_mat(&wr, l, SCAR_QW4_SUB_HC_ATTN_DOWN, HC_LR, HC * D, SCAR_SCI2D_CODEC_INT4_BLK64, 0, 0u, 0, 0u, 9040u + l * 10u, 0.1f) != 0 ||
            scar_test_qw4_append_mat(&wr, l, SCAR_QW4_SUB_HC_ATTN_UP, HC * D, HC_LR, SCAR_SCI2D_CODEC_INT4_BLK64, 0, 0u, 0, 0u, 9041u + l * 10u, 0.1f) != 0 ||
            scar_test_qw4_append_f16(&wr, l, SCAR_QW4_SUB_HC_ATTN_INJECT, HC, HC * D, 9042u + l * 10u, 0.1f) != 0 ||
            scar_test_qw4_append_f32(&wr, l, SCAR_QW4_SUB_HC_MLP_NORM, HC * D, 0.1f) != 0 ||
            scar_test_qw4_append_mat(&wr, l, SCAR_QW4_SUB_HC_MLP_DOWN, HC_LR, HC * D, SCAR_SCI2D_CODEC_INT4_BLK64, 0, 0u, 0, 0u, 9043u + l * 10u, 0.1f) != 0 ||
            scar_test_qw4_append_mat(&wr, l, SCAR_QW4_SUB_HC_MLP_UP, HC * D, HC_LR, SCAR_SCI2D_CODEC_INT4_BLK64, 0, 0u, 0, 0u, 9044u + l * 10u, 0.1f) != 0 ||
            scar_test_qw4_append_f16(&wr, l, SCAR_QW4_SUB_HC_MLP_INJECT, HC, HC * D, 9045u + l * 10u, 0.1f) != 0 ||
            scar_test_qw4_append_f16(&wr, l, SCAR_QW4_SUB_MOE_GATE, E, D, 9050u + l * 10u, 0.15f) != 0 ||
            scar_test_qw4_append_f16(&wr, l, SCAR_QW4_SUB_MOE_SHARED_GATE, 1u, D, 9051u + l * 10u, 0.15f) != 0) {
            scar_qw4_writer_abort(&wr);
            return -1;
        }
        uint8_t* eblobs[11];
        size_t   elens[11];
        ScarMoeSlabEntryInput ents[11];
        memset(eblobs, 0, sizeof(eblobs));
        uint32_t idx = 0u;
        int e_ok = 1;
        for (uint32_t e = 0u; e_ok && e < E; ++e) {
            const uint32_t cm = k_active_exp_cm[e];
            if (cm == SCAR_SCI2D_CODEC_E8H_14B_PURE) {
                eblobs[idx] = scar_test_qw4_pack_e8h14b_pure_tile512(2u * INTER, D, 9600u + l * 100u + e * 2u, &elens[idx]);
                if (!eblobs[idx]) { e_ok = 0; break; }
                ents[idx] = (ScarMoeSlabEntryInput){ e, 0u, eblobs[idx], (uint32_t)elens[idx] }; idx++;
                eblobs[idx] = scar_test_qw4_pack_e8h14b_pure_tile512(D, INTER, 9601u + l * 100u + e * 2u, &elens[idx]);
                if (!eblobs[idx]) { e_ok = 0; break; }
                ents[idx] = (ScarMoeSlabEntryInput){ e, 1u, eblobs[idx], (uint32_t)elens[idx] }; idx++;
            } else {
                eblobs[idx] = scar_test_qw4_encode_mat(2u * INTER, D, cm, 1, 0, 0u, 0, 1, 0u, 9600u + l * 100u + e * 2u, 0.12f, &elens[idx]);
                if (!eblobs[idx]) { e_ok = 0; break; }
                ents[idx] = (ScarMoeSlabEntryInput){ e, 0u, eblobs[idx], (uint32_t)elens[idx] }; idx++;
                eblobs[idx] = scar_test_qw4_encode_mat(D, INTER, cm, 1, 0, 0u, 0, 1, 0u, 9601u + l * 100u + e * 2u, 0.12f, &elens[idx]);
                if (!eblobs[idx]) { e_ok = 0; break; }
                ents[idx] = (ScarMoeSlabEntryInput){ e, 1u, eblobs[idx], (uint32_t)elens[idx] }; idx++;
            }
        }
        if (e_ok) {
            eblobs[idx] = scar_test_qw4_encode_mat(INTER, D, SCAR_SCI2D_CODEC_INT4_BLK64, 1, 0, 0u, 0, 1, 2u, 9800u + l, 0.12f, &elens[idx]);
            ents[idx] = (ScarMoeSlabEntryInput){ E, 2u, eblobs[idx], (uint32_t)elens[idx] }; idx++;
            eblobs[idx] = scar_test_qw4_encode_mat(INTER, D, SCAR_SCI2D_CODEC_INT4_BLK64, 1, 0, 0u, 0, 1, 2u, 9801u + l, 0.12f, &elens[idx]);
            ents[idx] = (ScarMoeSlabEntryInput){ E, 3u, eblobs[idx], (uint32_t)elens[idx] }; idx++;
            eblobs[idx] = scar_test_qw4_encode_mat(D, INTER, SCAR_SCI2D_CODEC_INT4_BLK64, 1, 0, 0u, 0, 1, 2u, 9802u + l, 0.12f, &elens[idx]);
            ents[idx] = (ScarMoeSlabEntryInput){ E, 4u, eblobs[idx], (uint32_t)elens[idx] }; idx++;
            if (!eblobs[8] || !eblobs[9] || !eblobs[10]) e_ok = 0;
        }
        size_t ssz = e_ok ? scar_qw4_pack_moe_slab_to_buf(E, 1u, K, ents, idx, NULL, 0u) : 0u;
        uint8_t* slab = (ssz > 0u) ? (uint8_t*)malloc(ssz) : NULL;
        int sl_rc = -1;
        if (slab && scar_qw4_pack_moe_slab_to_buf(E, 1u, K, ents, idx, slab, ssz) == ssz) {
            sl_rc = scar_qw4_writer_append_tensor(
                &wr, scar_qw4_make_tensor_id(l, SCAR_QW4_SUB_MOE_SLAB), l,
                SCAR_QW4_TKIND_LAYER_MOE_SLAB, SCAR_QW4_SUB_MOE_SLAB, E, INTER, 1u, slab, (uint64_t)ssz);
        }
        free(slab);
        for (uint32_t k = 0u; k < 11u; ++k) free(eblobs[k]);
        if (sl_rc != 0) { scar_qw4_writer_abort(&wr); return -1; }
    }

    if (scar_qw4_writer_commit(&wr) != 0) {
        scar_qw4_writer_abort(&wr);
        return -1;
    }

    if (p_uscar != NULL) {
        const uint64_t chash = 0x563350415245544FULL; /* "V3PARETO" */
        if (out_cartridge_hash != NULL) *out_cartridge_hash = chash;
        if (uscar_v2_create_file(p_uscar, D, D, 1u, 8u, 4u) != 0) return -1;
        ScarMmapView um;
        if (scar_mmap_open(p_uscar, 1, &um) != 0) return -1;
        float* q_obs = (float*)malloc(4u * (size_t)D * sizeof(float));
        float* y_obs = (float*)malloc(4u * (size_t)D * sizeof(float));
        int mrc = -1;
        if (q_obs && y_obs) {
            scar_build_harmonic_unit_frame_f32(q_obs, 4, (int)D, 7777ULL);
            scar_build_harmonic_unit_frame_f32(y_obs, 4, (int)D, 8888ULL);
            for (size_t i = 0u; i < 4u * (size_t)D; ++i) y_obs[i] *= 1.5f;
            mrc = uscar_v2_mint_rrr_cartridge(&um, chash, q_obs, y_obs, 4, 4u, 1.0e-2f, -1.0f);
        }
        free(q_obs); free(y_obs);
        scar_mmap_close(&um);
        if (mrc != 0) return -1;
    }
    return 0;
}

static inline void scar_test_qw4_reseal_state_crcs(uint8_t* buf, size_t len) {
    if (buf == NULL || len < (size_t)SCAR_QW4_STATE_RECENT_OFFSET) return;
    ScarQw4StateHeaderV1 hdr;
    memcpy(&hdr, buf, sizeof(hdr));
    hdr.payload_crc32 = scar_crc32_compute(
        buf + (size_t)SCAR_QW4_STATE_RECENT_OFFSET,
        len - (size_t)SCAR_QW4_STATE_RECENT_OFFSET, 0u);
    memcpy(buf, &hdr, sizeof(hdr));
    hdr.hdr_crc32 = scar_crc32_compute(buf, offsetof(ScarQw4StateHeaderV1, hdr_crc32), 0u);
    memcpy(buf, &hdr, sizeof(hdr));
}

#ifdef __cplusplus
}
#endif

#endif /* SCAR_QW4_TEST_FIXTURE_H */
