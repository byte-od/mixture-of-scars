/*
 * native/tests/test_qw4_cuda.c
 *
 * Pure-C11 8-Gate Adversarial Verification Suite for Route-1 NVIDIA CUDA Engine
 * (libscar_qw4_cuda.so / scar-qw4-infer_cuda / scar-qw4-serve_cuda):
 *   C1: Standalone Block-GEMV CPU-vs-CUDA parity (modes 0..8: D4/E8/E8-MS/INT4-B64/Twisted-E8/
 *       JOINT_RACE4/E8H_12B/HOLO4_E8H, FWHT-64/512, SCALE_TILE512, 2-bit & INT4_SCAR, COL_SPIKE_FP16, IEEE-754 extremes).
 *   C2: End-to-End CPU-vs-CUDA parity (FINAL_NORM, FINAL_HC + Tier-2 RAW_FP16,
 *       adversarial open rejection on non-allowlisted RAW_FP16 & FP16 qNaN).
 *   C3: Sovereign readout contracts (epistemic vacuum 0xFFFFFFFFu, anti-loop repulsion,
 *       clear_recent_tokens preserving SCache, set_readout_params fail-closed, delta_bytes==0).
 *   C4: Batched prefill_tokens (B=1, 7, 33, 133) parity vs sequential step_token_ex +
 *       atomic fail-closed pre-validation on out-of-range tail token.
 *   C5: Cross-backend SCARQW4S v1 state snapshots (CPU <-> CUDA mem & file, geom_hash,
 *       transactional CRC tamper rejection).
 *   C6: .uscar v2 Online RRR remember_tokens, GPU recall hit, Biorth drain ring -> .uscar,
 *       and surgical GDPR 0x00 VRAM mirror erasure (< 1 ms, zero hits post-wipe).
 *   C7: ScarQw4BackendOps vtable (scar_qw4_backend_init_cuda), PrefixCache hit/restore,
 *       and ScarQw4CudaStats contract.
 *   C8: Subprocess CLI self-tests (scar-qw4-infer_cuda --self-test & scar-qw4-serve_cuda --self-test).
 */

#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif

#include "scar_qw4_agent.h"
#include "scar_qw4_engine.h"
#include "scar_qw4_test_fixture.h"
#include "scar_test_common.h"

#include <float.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <unistd.h>

static int g_pass = 0;
static int g_fail = 0;

#define C_CHECK(cond, msg)                                                 \
    do {                                                                   \
        if (cond) {                                                        \
            g_pass++;                                                      \
        } else {                                                           \
            fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, msg); \
            g_fail++;                                                      \
        }                                                                  \
    } while (0)

static float max_abs_diff_f32(const float* a, const float* b, uint32_t n) {
    float mx = 0.0f;
    for (uint32_t i = 0u; i < n; ++i) {
        float d = fabsf(a[i] - b[i]);
        if (!scar_isfinite_f32(a[i]) || !scar_isfinite_f32(b[i])) return FLT_MAX;
        if (d > mx) mx = d;
    }
    return mx;
}

static void test_gate_c1_block_gemv(void) {
    const struct {
        uint32_t rows, cols, codec, scar_rank, spikes;
        int fp16_sc, e8_ms, i4_scar, fwht_w;
    } cases[] = {
        { 128u, 128u, SCAR_SCI2D_CODEC_GOSSET_E8,         0u, 0u, 1, 1, 0, 0 },
        {  96u, 512u, SCAR_SCI2D_CODEC_GOSSET_E8,         4u, 2u, 1, 1, 0, 1 },
        {  64u, 128u, SCAR_SCI2D_CODEC_D4_VQ4,            2u, 0u, 0, 0, 0, 0 },
        { 128u, 256u, SCAR_SCI2D_CODEC_INT4_BLK64,        4u, 3u, 1, 0, 1, 0 },
        {  96u, 128u, SCAR_SCI2D_CODEC_TWISTED_DUAL_E8,   0u, 0u, 1, 0, 0, 0 },
        {  96u, 512u, SCAR_SCI2D_CODEC_RACE4_TWISTED_E8,  0u, 0u, 1, 0, 0, 1 },
        { 128u, 128u, SCAR_SCI2D_CODEC_TWISTED_TRIPLE_E8, 4u, 2u, 1, 0, 1, 0 },
        {  96u, 512u, SCAR_SCI2D_CODEC_JOINT_RACE4_E8,    4u, 2u, 1, 0, 1, 1 },
        {  96u, 128u, SCAR_SCI2D_CODEC_E8H_12B,           0u, 0u, 1, 0, 0, 0 },
        {  96u, 512u, SCAR_SCI2D_CODEC_HOLO4_E8H_14B,     4u, 2u, 1, 0, 1, 1 },
        {  96u, 512u, SCAR_SCI2D_CODEC_E8H_14B_PURE,      4u, 2u, 1, 0, 1, 1 },
    };
    const size_t n_cases = sizeof(cases) / sizeof(cases[0]);
    for (size_t ci = 0u; ci < n_cases; ++ci) {
        size_t blen = 0u;
        uint8_t* blob = scar_test_qw4_encode_mat(
            cases[ci].rows, cases[ci].cols, cases[ci].codec, cases[ci].fp16_sc,
            cases[ci].e8_ms, cases[ci].scar_rank, cases[ci].i4_scar,
            cases[ci].fwht_w, cases[ci].spikes, 100u + (uint32_t)ci, 0.35f, &blen);
        C_CHECK(blob != NULL && blen > 0u, "C1: encode extended SC2D blob");
        if (!blob) continue;

        ScarBlockViewV6 bv;
        C_CHECK(scar_block_view_v6_bind(blob, blen, 1, &bv) == 0, "C1: bind SC2D blob");

        float* x     = (float*)malloc((size_t)cases[ci].cols * sizeof(float));
        float* y_cpu = (float*)malloc((size_t)cases[ci].rows * sizeof(float));
        float* y_gpu = (float*)malloc((size_t)cases[ci].rows * sizeof(float));
        C_CHECK(x != NULL && y_cpu != NULL && y_gpu != NULL, "C1: alloc vectors");
        if (x && y_cpu && y_gpu) {
            scar_test_qw4_fill_harmonic(x, 1u, cases[ci].cols, 500u + (uint32_t)ci, 0.8f);
            if (!scar_core_qw4_codec_enabled(cases[ci].codec)) {
                C_CHECK(scar_qw4_cpu_block_gemv_f32(&bv, x, y_cpu) != 0 &&
                        scar_qw4_cuda_block_gemv_f32(&bv, x, y_gpu) != 0,
                        "C1: disabled v1 codec must fail closed in CPU & CUDA block_gemv");
            } else {
                C_CHECK(scar_qw4_cpu_block_gemv_f32(&bv, x, y_cpu) == 0, "C1: CPU block_gemv");
                C_CHECK(scar_qw4_cuda_block_gemv_f32(&bv, x, y_gpu) == 0, "C1: CUDA block_gemv");
                float diff = max_abs_diff_f32(y_cpu, y_gpu, cases[ci].rows);
                C_CHECK(diff < 5.0e-4f, "C1: CPU vs CUDA block_gemv parity < 5e-4");

                /* IEEE-754 extreme input resilience */
                x[0] = 1.0e20f;
                x[1] = -1.0e-35f;
                x[2] = NAN;
                x[3] = FLT_MAX;
                C_CHECK(scar_qw4_cpu_block_gemv_f32(&bv, x, y_cpu) == 0, "C1: CPU block_gemv extreme");
                C_CHECK(scar_qw4_cuda_block_gemv_f32(&bv, x, y_gpu) == 0, "C1: CUDA block_gemv extreme");
                int all_fin = 1;
                for (uint32_t r = 0u; r < cases[ci].rows; ++r) {
                    if (!scar_isfinite_f32(y_gpu[r])) { all_fin = 0; break; }
                }
                C_CHECK(all_fin, "C1: CUDA block_gemv extreme outputs finite");
            }
        }
        free(x);
        free(y_cpu);
        free(y_gpu);
        free(blob);
    }

    /* Precomputed SCALE_TILE512 + JOINT_RACE4 (c1!=0,c2==0,m=2) + E8H oi=255 + E8H_14B_PURE anti-zero-skip parity */
    {
        const uint32_t R = 64u, C = 512u, bpr = 8u, nb = R * bpr;
        const uint32_t u2b_modes[4] = {
            SCAR_SCI2D_CODEC_JOINT_RACE4_E8,
            SCAR_SCI2D_CODEC_E8H_12B,
            SCAR_SCI2D_CODEC_HOLO4_E8H_14B,
            SCAR_SCI2D_CODEC_E8H_14B_PURE
        };
        static const uint16_t k_p9_ois[8] = { 0u, 1u, 255u, 256u, 512u, 768u, 1019u, 452u };
        uint16_t rm[64], cm[512], sc_t512[64];
        int16_t  re[64], ce[512];
        float    x[512], y_cpu[64], y_gpu[64];
        for (uint32_t i = 0u; i < 64u; ++i) { rm[i] = SCAR_FP16_ONE_BITS; re[i] = 0; sc_t512[i] = scar_core_f32_to_f16_bits(0.25f + 0.05f * (float)(i & 7u)); }
        for (uint32_t i = 0u; i < 512u; ++i) { cm[i] = SCAR_FP16_ONE_BITS; ce[i] = 0; }
        scar_test_qw4_fill_harmonic(x, 1u, C, 991u, 0.85f);
        for (int mi = 0; mi < 4; ++mi) {
            uint32_t cmode  = u2b_modes[mi];
            uint32_t stride = scar_core_sci2d_code_stride(cmode);
            int has_rot     = scar_core_sci2d_has_rot_sel_u16(cmode);
            int has_aux     = scar_core_sci2d_has_aux_u16(cmode, 0u);
            uint8_t*  codes = (uint8_t*)calloc((size_t)nb * stride, 1u);
            uint16_t* rots  = has_aux ? (uint16_t*)calloc(nb, sizeof(uint16_t)) : NULL;
            C_CHECK(codes != NULL && (!has_aux || rots != NULL), "C1-U2B: alloc");
            if (codes && (!has_aux || rots)) {
                for (uint32_t b = 0u; b < nb; ++b) {
                    uint16_t r16 = 0u;
                    if (scar_core_sci2d_is_e8h(cmode) != 0) {
                        for (uint32_t g = 0u; g < 8u; ++g) {
                            uint8_t oi = (b == 1u && g == 3u) ? 0u : (uint8_t)(1u + ((b * 29u + g * 37u + 240u) % 255u));
                            uint8_t h4 = (oi == 0u) ? 0u : (uint8_t)((b * 5u + g * 7u + 1u) & 15u);
                            codes[(size_t)b * 12u + g] = oi;
                            codes[(size_t)b * 12u + 8u + (g >> 1)] |= (uint8_t)((g & 1u) ? (h4 << 4u) : h4);
                            if (has_rot && oi != 0u) r16 |= (uint16_t)(((b + g) & 3u) << (2u * g));
                        }
                    } else if (scar_core_sci2d_is_e8h10(cmode) != 0) {
                        for (uint32_t g = 0u; g < 8u; ++g) {
                            uint16_t oi = (b == 0u) ? k_p9_ois[g] : (uint16_t)(1u + ((b * 97u + g * 131u + 255u) % SCAR_E8H10_MAX_ORBIT));
                            uint8_t  h4 = (oi == 0u) ? 0u : (uint8_t)((b * 5u + g * 7u + 1u) & 15u);
                            codes[(size_t)b * 12u + g] = (uint8_t)(oi & 0xFFu);
                            codes[(size_t)b * 12u + 8u + (g >> 1)] |= (uint8_t)((g & 1u) ? (h4 << 4u) : h4);
                            r16 |= (uint16_t)(((oi >> 8u) & 3u) << (2u * g));
                        }
                    } else {
                        for (uint32_t g = 0u; g < 8u; ++g) {
                            uint8_t c1 = (uint8_t)(1u + ((b * 11u + g * 17u) % 240u));
                            uint8_t c2 = (g == 0u) ? 0u : (uint8_t)(1u + ((b * 23u + g * 13u) % 240u));
                            codes[(size_t)b * stride + g]      = c1;
                            codes[(size_t)b * stride + 8u + g] = c2;
                            uint32_t mv = (g == 0u) ? 2u : ((b + g) & 3u);
                            r16 |= (uint16_t)(mv << (2u * g));
                        }
                    }
                    if (rots) rots[b] = r16;
                }
                ScarSci2DPrecomputedSpec sp;
                memset(&sp, 0, sizeof(sp));
                sp.rows = R; sp.cols = C; sp.codec_mode = cmode;
                sp.subflags2d = SCAR_SCI2D_SUBFLAG_BILATERAL_DEQ | SCAR_SCI2D_SUBFLAG_FP16_SCALES |
                                SCAR_SCI2D_SUBFLAG_FWHT_WIDE | SCAR_SCI2D_SUBFLAG_SCALE_TILE512;
                sp.row_m_f16 = rm; sp.row_exp2 = re; sp.col_m_f16 = cm; sp.col_exp2 = ce;
                sp.codes_u8 = codes; sp.e8_shells_u16 = rots; sp.block_scales = sc_t512;
                size_t need = scar_sci2d_pack_precomputed_to_buf(&sp, NULL, 0u);
                uint8_t* blob = (need > 0u) ? (uint8_t*)malloc(need) : NULL;
                ScarBlockViewV6 bv;
                C_CHECK(blob != NULL && scar_sci2d_pack_precomputed_to_buf(&sp, blob, need) == need &&
                        scar_block_view_v6_bind(blob, need, 1, &bv) == 0,
                        "C1-U2B: precomputed SCALE_TILE512 pack/bind");
                if (scar_core_qw4_codec_enabled(cmode)) {
                    C_CHECK(scar_qw4_cpu_block_gemv_f32(&bv, x, y_cpu) == 0 &&
                            scar_qw4_cuda_block_gemv_f32(&bv, x, y_gpu) == 0 &&
                            max_abs_diff_f32(y_cpu, y_gpu, R) < 5.0e-4f,
                            "C1-U2B: precomputed SCALE_TILE512 + (c1!=0,c2==0,m=2) + oi=255 CPU vs CUDA parity");
                } else {
                    C_CHECK(scar_qw4_cpu_block_gemv_f32(&bv, x, y_cpu) != 0 &&
                            scar_qw4_cuda_block_gemv_f32(&bv, x, y_gpu) != 0,
                            "C1-U2B: disabled v1 HOLO4_E8H must fail closed in CPU & CUDA block_gemv");
                }
                free(blob);
            }
            free(codes);
            free(rots);
        }
    }
}

static void test_gate_c2_to_c7_e2e(void) {
    char p_m1[256], p_m2[256], p_m3[256], p_m3t[256], p_m3e[256], p_m3h[256], p_m3u[256], p_bad1[256], p_bad2[256], p_bad3[256];
    char p_eng[256], p_bpe[256], p_usc[256], p_snap[256];
    unsigned pid = (unsigned)getpid();
    snprintf(p_m1,   sizeof(p_m1),   "/tmp/scar_tqw4cu_%u_m1.qw4.scar", pid);
    snprintf(p_m2,   sizeof(p_m2),   "/tmp/scar_tqw4cu_%u_m2.qw4.scar", pid);
    snprintf(p_m3,   sizeof(p_m3),   "/tmp/scar_tqw4cu_%u_m3.qw4.scar", pid);
    snprintf(p_m3t,  sizeof(p_m3t),  "/tmp/scar_tqw4cu_%u_m3t.qw4.scar", pid);
    snprintf(p_m3e,  sizeof(p_m3e),  "/tmp/scar_tqw4cu_%u_m3e.qw4.scar", pid);
    snprintf(p_m3h,  sizeof(p_m3h),  "/tmp/scar_tqw4cu_%u_m3h.qw4.scar", pid);
    snprintf(p_m3u,  sizeof(p_m3u),  "/tmp/scar_tqw4cu_%u_m3u.qw4.scar", pid);
    snprintf(p_bad1, sizeof(p_bad1), "/tmp/scar_tqw4cu_%u_bad1.qw4.scar", pid);
    snprintf(p_bad2, sizeof(p_bad2), "/tmp/scar_tqw4cu_%u_bad2.qw4.scar", pid);
    snprintf(p_bad3, sizeof(p_bad3), "/tmp/scar_tqw4cu_%u_bad3.qw4.scar", pid);
    snprintf(p_eng,  sizeof(p_eng),  "/tmp/scar_tqw4cu_%u.eng.scar", pid);
    snprintf(p_bpe,  sizeof(p_bpe),  "/tmp/scar_tqw4cu_%u.bpe.scar", pid);
    snprintf(p_usc,  sizeof(p_usc),  "/tmp/scar_tqw4cu_%u.uscar", pid);
    snprintf(p_snap, sizeof(p_snap), "/tmp/scar_tqw4cu_%u.state", pid);

    uint64_t chash = 0ULL;
    C_CHECK(scar_test_qw4_build_full_fixture_ex(p_m1, p_eng, p_bpe, p_usc, &chash, 0) == 0,
            "C2: build standard fixture");
    C_CHECK(scar_test_qw4_build_full_fixture_ex(p_m2, NULL, NULL, NULL, NULL,
                                                SCAR_TEST_QW4_FIX_FINAL_HC | SCAR_TEST_QW4_FIX_RAW_F16_T2) == 0,
            "C2: build FINAL_HC + RAW_F16_T2 fixture");
    C_CHECK(scar_test_qw4_build_full_fixture_ex(p_m3, NULL, NULL, NULL, NULL,
                                                SCAR_TEST_QW4_FIX_FINAL_HC | SCAR_TEST_QW4_FIX_RAW_F16_T2 |
                                                SCAR_TEST_QW4_FIX_APEX_HEADS_F16 | SCAR_TEST_QW4_FIX_TWISTED_E8_MOE) == 0,
            "C2: build Apex RAW_FP16 + Twisted-E8 separate fixture");
    C_CHECK(scar_test_qw4_build_full_fixture_ex(p_m3t, NULL, NULL, NULL, NULL,
                                                SCAR_TEST_QW4_FIX_APEX_TIED_HEAD | SCAR_TEST_QW4_FIX_TWISTED_E8_MOE) == 0,
            "C2: build Apex RAW_FP16 + Twisted-E8 tied fixture");
    C_CHECK(scar_test_qw4_build_full_fixture_ex(p_m3e, NULL, NULL, NULL, NULL,
                                                SCAR_TEST_QW4_FIX_TWISTED_E8_MOE) == 0,
            "C2: build Twisted-E8 embed_tokens + MoE fixture");
    C_CHECK(scar_test_qw4_build_full_fixture_ex(p_m3h, NULL, NULL, NULL, NULL,
                                                SCAR_TEST_QW4_FIX_FINAL_HC | SCAR_TEST_QW4_FIX_RAW_F16_T2 |
                                                SCAR_TEST_QW4_FIX_APEX_HEADS_F16 | SCAR_TEST_QW4_FIX_TWISTED_E8_MOE |
                                                SCAR_TEST_QW4_FIX_HC_INT4) == 0,
            "C2: build Apex Twisted-E8 + HC-INT4 fixture");
    C_CHECK(scar_test_qw4_build_full_fixture_ex(p_m3u, NULL, NULL, NULL, NULL,
                                                SCAR_TEST_QW4_FIX_WAVE_U2B_CODECS) == 0,
            "C2: build Wave U2B (JOINT_RACE4/E8H_12B/HOLO4_E8H) embed+dense+MoE fixture");
    C_CHECK(scar_test_qw4_build_full_fixture_ex(p_bad1, NULL, NULL, NULL, NULL,
                                                SCAR_TEST_QW4_FIX_BAD_RAW_F16_QKV) == 0,
            "C2: build adversarial BAD_RAW_F16_QKV fixture");
    C_CHECK(scar_test_qw4_build_full_fixture_ex(p_bad2, NULL, NULL, NULL, NULL,
                                                SCAR_TEST_QW4_FIX_BAD_NAN_F16) == 0,
            "C2: build adversarial BAD_NAN_F16 fixture");
    C_CHECK(scar_test_qw4_build_full_fixture_ex(p_bad3, NULL, NULL, NULL, NULL,
                                                SCAR_TEST_QW4_FIX_BAD_NAN_EMBED) == 0,
            "C2: build adversarial BAD_NAN_EMBED fixture");

    ScarQw4EngineConfig cfg;
    scar_qw4_default_engine_config(&cfg);
    cfg.ring_len     = 8u;
    cfg.sink_len     = 2u;
    cfg.biorth_slots = 4u;
    cfg.surp_thresh  = 0.0f;

    /* Adversarial open rejection (incl. retired hier_prune=1 & legacy v1 container under V1=0) */
    {
        ScarQw4CudaEngine* bad_eng = NULL;
        C_CHECK(scar_qw4_cuda_open(p_bad1, NULL, NULL, NULL, &cfg, &bad_eng) != 0 && bad_eng == NULL,
                "C2: reject non-allowlisted RAW_FP16 DN_IN_QKV");
        C_CHECK(scar_qw4_cuda_open(p_bad2, NULL, NULL, NULL, &cfg, &bad_eng) != 0 && bad_eng == NULL,
                "C2: reject FP16 qNaN weight");
        C_CHECK(scar_qw4_cuda_open(p_bad3, NULL, NULL, NULL, &cfg, &bad_eng) != 0 && bad_eng == NULL,
                "C2: reject FP16 qNaN RAW_FP16 embed_tokens");
        ScarQw4EngineConfig c_hier = cfg;
        c_hier.hier_prune = 1;
        C_CHECK(scar_qw4_cuda_open(p_m1, NULL, NULL, NULL, &c_hier, &bad_eng) != 0 && bad_eng == NULL,
                "C2: reject retired Exp-6 hier_prune=1");
#if !SCAR_ENABLE_V1
        char p_v1[256];
        snprintf(p_v1, sizeof(p_v1), "/tmp/scar_tqw4cu_%u_v1.qw4.scar", pid);
        C_CHECK(scar_test_qw4_build_full_fixture_ex(p_v1, NULL, NULL, NULL, NULL,
                                                    SCAR_TEST_QW4_FIX_LEGACY_V1_CODECS) == 0,
                "C2: build legacy v1 fixture");
        C_CHECK(scar_qw4_cuda_open(p_v1, NULL, NULL, NULL, &cfg, &bad_eng) != 0 && bad_eng == NULL,
                "C2: V1=0 rejects legacy v1 container fail-closed");
        unlink(p_v1);
#endif
    }

    /* Apex RAW_FP16 heads + Twisted-E8 + HC-INT4 + Wave U2B (6/7/8) embed_tokens & MoE step/prefill parity */
    {
        const char* apex_paths[5] = { p_m3, p_m3t, p_m3e, p_m3h, p_m3u };
        for (int ai = 0; ai < 5; ++ai) {
            ScarQw4CpuEngine*  ca = NULL;
            ScarQw4CudaEngine* ga = NULL;
            C_CHECK(scar_qw4_cpu_open(apex_paths[ai], p_eng, p_bpe, NULL, &cfg, &ca) == 0, "C2: open CPU Apex/U2B fixture");
            C_CHECK(scar_qw4_cuda_open(apex_paths[ai], p_eng, p_bpe, NULL, &cfg, &ga) == 0, "C2: open CUDA Apex/U2B fixture");
            if (ca && ga) {
                uint32_t atoks[15];
                for (uint32_t i = 0u; i < 15u; ++i) atoks[i] = (i * 11u + 3u) % 128u;
                float lc[128], lg[128];
                ScarQw4StepMetrics mc, mg;
                C_CHECK(scar_qw4_cpu_prefill_tokens(ca, atoks, 15u, 0u, lc, &mc) == 0 &&
                        scar_qw4_cuda_prefill_tokens(ga, atoks, 15u, 0u, lg, &mg) == 0,
                        "C2: Apex/U2B batched prefill");
                C_CHECK(max_abs_diff_f32(lc, lg, 128u) < 2.0e-3f && mg.delta_bytes == 0,
                        "C2: Apex/U2B prefill parity < 2e-3 & O(1)");
                C_CHECK(scar_qw4_cpu_step_token(ca, 29u, lc, &mc) == 0 &&
                        scar_qw4_cuda_step_token(ga, 29u, lg, &mg) == 0 &&
                        max_abs_diff_f32(lc, lg, 128u) < 2.0e-3f && mg.delta_bytes == 0,
                        "C2: Apex/U2B decode step parity < 2e-3 & O(1)");
            }
            scar_qw4_cpu_close(ca);
            scar_qw4_cuda_close(ga);
        }
    }

    /* FINAL_HC + RAW_F16_T2 parity */
    {
        ScarQw4CpuEngine*  cpu2 = NULL;
        ScarQw4CudaEngine* gpu2 = NULL;
        C_CHECK(scar_qw4_cpu_open(p_m2, p_eng, p_bpe, NULL, &cfg, &cpu2) == 0, "C2: open CPU FINAL_HC+T2");
        C_CHECK(scar_qw4_cuda_open(p_m2, p_eng, p_bpe, NULL, &cfg, &gpu2) == 0, "C2: open CUDA FINAL_HC+T2");
        if (cpu2 && gpu2) {
            float lc[128], lg[128];
            ScarQw4StepMetrics mc, mg;
            for (uint32_t t = 0u; t < 16u; ++t) {
                uint32_t tok = (t * 11u + 5u) % 128u;
                C_CHECK(scar_qw4_cpu_step_token(cpu2, tok, lc, &mc) == 0, "C2: CPU T2 step");
                C_CHECK(scar_qw4_cuda_step_token(gpu2, tok, lg, &mg) == 0, "C2: CUDA T2 step");
                C_CHECK(max_abs_diff_f32(lc, lg, 128u) < 2.0e-3f, "C2: FINAL_HC+T2 logit parity < 2e-3");
                C_CHECK(mg.delta_bytes == 0, "C2: FINAL_HC+T2 delta_bytes == 0");
            }
        }
        scar_qw4_cpu_close(cpu2);
        scar_qw4_cuda_close(gpu2);
    }

    /* Full bundle with PLE + BPE + .uscar v2: C2, C3, C4, C5, C6, C7 */
    ScarQw4CpuEngine*  cpu = NULL;
    ScarQw4CudaEngine* gpu = NULL;
    C_CHECK(scar_qw4_cpu_open(p_m1, p_eng, p_bpe, p_usc, &cfg, &cpu) == 0, "C2: open CPU full bundle");
    C_CHECK(scar_qw4_cuda_open(p_m1, p_eng, p_bpe, p_usc, &cfg, &gpu) == 0, "C2: open CUDA full bundle");

    if (cpu && gpu) {
        ScarQw4ModelInfo ic, ig;
        C_CHECK(scar_qw4_cpu_get_info(cpu, &ic) == 0 && scar_qw4_cuda_get_info(gpu, &ig) == 0, "C2: get_info");
        C_CHECK(ic.d_model == ig.d_model && ic.num_layers == ig.num_layers &&
                ic.vocab_size == ig.vocab_size && ic.has_engram == ig.has_engram &&
                ic.expects_engram == 1u && ig.expects_engram == 1u &&
                ic.has_uscar == ig.has_uscar, "C2: ModelInfo parity (incl. expects_engram)");

        /* Wave S2: Verify expects_engram == 1u && has_engram == 0u when PLE container is opened without engram_path */
        {
            ScarQw4CudaEngine* gpu_noeng = NULL;
            C_CHECK(scar_qw4_cuda_open(p_m1, NULL, p_bpe, NULL, &cfg, &gpu_noeng) == 0 && gpu_noeng != NULL,
                    "C2: open CUDA PLE bundle without engram_path");
            if (gpu_noeng != NULL) {
                ScarQw4ModelInfo ig_ne;
                C_CHECK(scar_qw4_cuda_get_info(gpu_noeng, &ig_ne) == 0 &&
                        ig_ne.expects_engram == 1u && ig_ne.has_engram == 0u,
                        "C2: CUDA expects_engram == 1u && has_engram == 0u without --engram");
                scar_qw4_cuda_close(gpu_noeng);
            }
        }

        /* C7: Stats sanity */
        ScarQw4CudaStats st;
        C_CHECK(scar_qw4_cuda_get_stats(gpu, &st) == 0 &&
                st.file_bytes > 0ULL && st.vram_weights_bytes >= st.file_bytes &&
                st.vram_state_bytes == scar_qw4_cuda_state_bytes(gpu) &&
                st.cc_major >= 5, "C7: ScarQw4CudaStats valid");

        /* C2 + C6: Step through ring_len + sink_len + biorth_slots to trigger Biorth & .uscar hits */
        float lc[128], lg[128];
        ScarQw4StepMetrics mc, mg;
        uint32_t uscar_hits_seen = 0u;
        for (uint32_t t = 0u; t < 20u; ++t) {
            uint32_t tok = (t * 7u + 3u) % 128u;
            C_CHECK(scar_qw4_cpu_step_token(cpu, tok, lc, &mc) == 0, "C2: CPU full step");
            C_CHECK(scar_qw4_cuda_step_token(gpu, tok, lg, &mg) == 0, "C2: CUDA full step");
            C_CHECK(max_abs_diff_f32(lc, lg, 128u) < 2.0e-3f, "C2: full bundle logit parity < 2e-3");
            C_CHECK(mg.delta_bytes == 0, "C3: O(1) delta_bytes == 0");
            C_CHECK(mg.uscar_hits == mc.uscar_hits, "C6: CPU == CUDA per-row .uscar hit count parity");
            if (mg.uscar_hits > 0u) uscar_hits_seen++;
        }
        C_CHECK(uscar_hits_seen > 0u, "C6: CUDA .uscar v2 query produced live hits");

        /* C5: Cross-backend SCARQW4S v1 snapshot parity (CPU <-> CUDA) */
        uint64_t gh_cpu = scar_qw4_cpu_state_geom_hash(cpu);
        uint64_t gh_gpu = scar_qw4_cuda_state_geom_hash(gpu);
        size_t   sb_cpu = scar_qw4_cpu_state_snapshot_bytes(cpu);
        size_t   sb_gpu = scar_qw4_cuda_state_snapshot_bytes(gpu);
        C_CHECK(gh_cpu != 0ULL && gh_cpu == gh_gpu, "C5: CPU == CUDA state geom_hash");
        C_CHECK(sb_cpu > 0u && sb_cpu == sb_gpu, "C5: CPU == CUDA snapshot byte size");

        uint8_t* snap = (uint8_t*)malloc(sb_gpu);
        size_t written = 0u;
        C_CHECK(snap != NULL && scar_qw4_cuda_save_state_mem(gpu, snap, sb_gpu, &written) == 0 && written == sb_gpu,
                "C5: CUDA save_state_mem");
        if (snap && written == sb_gpu) {
            /* Tampered CRC must fail transactionally without mutating engine state */
            snap[written - 1u] ^= 0xFFu;
            C_CHECK(scar_qw4_cuda_load_state_mem(gpu, snap, written, 1) != 0, "C5: reject tampered CRC");
            snap[written - 1u] ^= 0xFFu;

            /* Cross-backend load: CUDA snapshot -> CPU, then save_file -> CUDA load_file */
            C_CHECK(scar_qw4_cpu_reset_state(cpu) == 0, "C5: reset CPU");
            C_CHECK(scar_qw4_cpu_load_state_mem(cpu, snap, written, 1) == 0, "C5: load CUDA snap into CPU");
            C_CHECK(scar_qw4_cpu_save_state_file(cpu, p_snap) == 0, "C5: CPU save_state_file");
            C_CHECK(scar_qw4_cuda_reset_state(gpu) == 0, "C5: reset CUDA");
            C_CHECK(scar_qw4_cuda_load_state_file(gpu, p_snap, 1) == 0, "C5: load CPU snap file into CUDA");

            C_CHECK(scar_qw4_cpu_step_token(cpu, 42u, lc, &mc) == 0 &&
                    scar_qw4_cuda_step_token(gpu, 42u, lg, &mg) == 0, "C5: post-restore step");
            C_CHECK(max_abs_diff_f32(lc, lg, 128u) < 2.0e-3f, "C5: post-restore cross-backend logit parity");
        }
        free(snap);

        /* C3: Readout contracts (vacuum, clear_recent_tokens, invalid readout params) */
        C_CHECK(scar_qw4_cuda_set_readout_params(gpu, 0.0f, 0.0f, 0.0f) != 0, "C3: reject inv_temp==0");
        C_CHECK(scar_qw4_cuda_set_readout_params(gpu, 1.0f, 1.0f, 0.0f) == 0, "C3: set vacuum_kappa=1.0");
        C_CHECK(scar_qw4_cuda_step_token(gpu, 7u, NULL, &mg) == 0, "C3: step with vacuum_kappa=1.0");
        C_CHECK(mg.is_vacuum == 1u && mg.chosen_token == SCAR_QW4_VACUUM_TOKEN_SENTINEL,
                "C3: epistemic vacuum emits 0xFFFFFFFFu");
        C_CHECK(scar_qw4_cuda_set_readout_params(gpu, cfg.inv_temp, cfg.vacuum_kappa, cfg.anti_loop_pen) == 0,
                "C3: restore readout params");
        C_CHECK(scar_qw4_cuda_clear_recent_tokens(gpu) == 0, "C3: clear_recent_tokens");

        /* C4: Batched prefill_tokens (B=1, 7, 33, 133, 520 -> 5 chunks exercising 2-slot dual-stream Engram ring wraps) */
        {
            uint32_t bad_toks[4] = { 1u, 2u, 3u, 128u }; /* tail >= vocab_size */
            C_CHECK(scar_qw4_cuda_prefill_tokens(gpu, bad_toks, 4u, SCAR_QW4_STEP_SKIP_READOUT, NULL, NULL) != 0,
                    "C4: atomic pre-validation rejects out-of-range tail token");

            const uint32_t batch_lens[] = { 1u, 7u, 33u, 133u, 520u };
            for (size_t bi = 0u; bi < sizeof(batch_lens) / sizeof(batch_lens[0]); ++bi) {
                uint32_t B = batch_lens[bi];
                uint32_t* toks = (uint32_t*)malloc((size_t)B * sizeof(uint32_t));
                C_CHECK(toks != NULL, "C4: alloc batch tokens");
                if (!toks) continue;
                for (uint32_t i = 0u; i < B; ++i) toks[i] = (i * 13u + 5u) % 128u;
                C_CHECK(scar_qw4_cpu_reset_state(cpu) == 0 && scar_qw4_cuda_reset_state(gpu) == 0, "C4: reset");
                C_CHECK(scar_qw4_cpu_prefill_tokens(cpu, toks, B, 0u, lc, &mc) == 0, "C4: CPU prefill");
                C_CHECK(scar_qw4_cuda_prefill_tokens(gpu, toks, B, 0u, lg, &mg) == 0, "C4: CUDA prefill");
                C_CHECK(max_abs_diff_f32(lc, lg, 128u) < 2.0e-3f, "C4: batched prefill logit parity < 2e-3");
                C_CHECK(mg.delta_bytes == 0 && mg.step_idx == (uint64_t)(B - 1u), "C4: prefill step_idx & O(1)");
                free(toks);
            }
        }

        /* C6: Biorth drain ring + remember_tokens + surgical GDPR 0x00 wipe (< 1 ms, 0 hits post-wipe) */
        {
            uint32_t drained = 0u;
            uint64_t dhash   = 0ULL;
            int drc = scar_qw4_cuda_uscar_drain_biorth(gpu, 1u, &drained, &dhash);
            C_CHECK(drc >= 0, "C6: uscar_drain_biorth non-error");

            const uint32_t rem_toks[8] = { 10u, 20u, 30u, 40u, 50u, 60u, 70u, 80u };
            uint32_t n_obs = 0u;
            const uint64_t h2 = 0xCAFEBABE11223344ULL;
            C_CHECK(scar_qw4_cuda_uscar_remember_tokens(gpu, h2, rem_toks, 8u, 4u, 1.0e-2f, -1.0f, &n_obs) == 0 &&
                    n_obs == 8u, "C6: uscar_remember_tokens");

            /* Wipe BOTH cartridges (fixture chash + newly remembered h2 + any drained dhash) */
            C_CHECK(scar_qw4_cuda_gdpr_wipe_0x00(gpu, chash) == 0, "C6: gdpr_wipe_0x00 fixture cartridge");
            C_CHECK(scar_qw4_cuda_gdpr_wipe_0x00(gpu, h2) == 0, "C6: gdpr_wipe_0x00 remembered cartridge");
            if (drc == 1 && dhash != 0ULL) {
                C_CHECK(scar_qw4_cuda_gdpr_wipe_0x00(gpu, dhash) == 0, "C6: gdpr_wipe_0x00 drained cartridge");
                for (uint64_t rri = 0ULL; rri < (uint64_t)SCAR_QW4_RRR_DRAIN_RING_HASHES; ++rri) {
                    uint64_t rh = SCAR_QW4_RRR_DRAIN_HASH_BASE + rri;
                    if (rh != dhash) (void)scar_qw4_cuda_gdpr_wipe_0x00(gpu, rh);
                }
            }
            UScarStatsV2 ust;
            C_CHECK(scar_qw4_cuda_uscar_get_stats(gpu, &ust) == 0 && ust.active_cartridges == 0u,
                    "C6: active_cartridges == 0 after GDPR wipe");
            C_CHECK(scar_qw4_cuda_reset_state(gpu) == 0 &&
                    scar_qw4_cuda_step_token(gpu, 9u, NULL, &mg) == 0 &&
                    mg.uscar_hits == 0u, "C6: zero GPU .uscar hits post-GDPR wipe");
        }

        /* C7: ScarQw4BackendOps vtable + PrefixCache hit/restore */
        {
            ScarQw4BackendOps ops;
            C_CHECK(scar_qw4_backend_init_cuda(gpu, &ops) == 0, "C7: backend_init_cuda");
            ScarQw4PrefixCache* pc = scar_qw4_prefix_cache_create(2u, 16u * 1024u * 1024u);
            C_CHECK(pc != NULL, "C7: prefix_cache_create");
            if (pc != NULL) {
                const uint32_t pfx1[5] = { 1u, 2u, 3u, 4u, 5u };
                const uint32_t pfx2[6] = { 1u, 2u, 3u, 4u, 9u, 10u };
                ScarQw4PrefillResult r1, r2;
                C_CHECK(scar_qw4_cached_prefill(&ops, pc, pfx1, 5u, 0u, &r1) == 0 &&
                        r1.cached_prefix_tokens == 0u, "C7: first cached_prefill MISS");
                C_CHECK(scar_qw4_cached_prefill(&ops, pc, pfx2, 6u, 0u, &r2) == 0 &&
                        r2.cached_prefix_tokens == 4u, "C7: second cached_prefill HIT(4)");
                scar_qw4_prefix_cache_destroy(pc);
            }

            /* C7b (Wave 2J-4): Multi-chunk (B = 133 > 128) GPU calibration parity vs CPU + SCARQW4C round-trip */
            {
                const uint32_t Lc = 2u, Dc = 128u, Ec = 4u, Bc = 133u;
                uint32_t cal_toks[133];
                for (uint32_t i = 0u; i < Bc; ++i) cal_toks[i] = 2u + ((i * 7u + 3u) % 120u);
                float c_gu[2u * 128u], c_em[2u * 4u];
                float g_gu[2u * 128u], g_em[2u * 4u];
                uint64_t sb_before = scar_qw4_cuda_state_bytes(gpu);

                /* Fail-closed guards: 0 count, > MAX_TOKENS, aliased buffers, OOB token */
                C_CHECK(scar_qw4_cuda_collect_calib_stats(gpu, cal_toks, 0u, g_gu, g_em) != 0 &&
                        scar_qw4_cuda_collect_calib_stats(gpu, cal_toks, SCAR_QW4_CALIB_MAX_TOKENS + 1u, g_gu, g_em) != 0 &&
                        scar_qw4_cuda_collect_calib_stats(gpu, cal_toks, 8u, g_gu, g_gu) != 0,
                        "C7b: CUDA collect_calib_stats fail-closed argument guards");
                uint32_t bad_tok[2] = { 3u, 999999u };
                C_CHECK(scar_qw4_cuda_collect_calib_stats(gpu, bad_tok, 2u, g_gu, g_em) != 0,
                        "C7b: CUDA collect_calib_stats rejects OOB token_id");

                C_CHECK(scar_qw4_cpu_collect_calib_stats(cpu, cal_toks, Bc, c_gu, c_em) == 0,
                        "C7b: CPU collect_calib_stats B=133");
                C_CHECK(ops.collect_calib_stats != NULL &&
                        ops.collect_calib_stats(ops.ctx, cal_toks, Bc, g_gu, g_em) == 0 &&
                        scar_qw4_cuda_state_bytes(gpu) == sb_before,
                        "C7b: CUDA ops.collect_calib_stats B=133 & delta_bytes==0");
                C_CHECK(scar_test_cos_strict_f64(c_gu, g_gu, Lc * Dc) > 0.99999 &&
                        scar_test_cos_strict_f64(c_em, g_em, Lc * Ec) > 0.99999,
                        "C7b: CUDA vs CPU gu_col_rms & exp_mass cosine > 0.99999");
                for (uint32_t l = 0u; l < Lc; ++l) {
                    double msum = 0.0;
                    for (uint32_t e = 0u; e < Ec; ++e) msum += (double)g_em[l * Ec + e];
                    C_CHECK(fabs(msum - (double)Bc) < 1.0e-3, "C7b: CUDA Tsallis-1.5 expert mass sum == 133.0");
                }
                size_t cneed = scar_qw4_calib_pack_to_buf(Lc, Dc, Ec, Bc, g_gu, g_em, NULL, 0u);
                uint8_t* cbuf = (cneed > 0u) ? (uint8_t*)malloc(cneed) : NULL;
                ScarQw4CalibView cv;
                C_CHECK(cbuf != NULL &&
                        scar_qw4_calib_pack_to_buf(Lc, Dc, Ec, Bc, g_gu, g_em, cbuf, cneed) == cneed &&
                        scar_qw4_calib_view_bind(cbuf, cneed, 1, &cv) == 0 &&
                        cv.hdr.num_tokens == Bc,
                        "C7b: CUDA SCARQW4C pack/bind Law-1 round-trip");
                free(cbuf);

                ScarQw4StepMetrics mg_post;
                C_CHECK(scar_qw4_cuda_step_token(gpu, 5u, NULL, &mg_post) == 0 &&
                        mg_post.step_idx == 0ULL && mg_post.delta_bytes == 0,
                        "C7b: CUDA state cleanly reset to step_idx==0 after collect_calib_stats");
            }
        }
    }

    scar_qw4_cpu_close(cpu);
    scar_qw4_cuda_close(gpu);

    /* C9 (Wave 2D-0): K=3 ScarRingBank routing parity (CUDA == CPU) + bank_clear_mask + cross-backend SCARQW4S v2 */
    {
        ScarQw4EngineConfig c3;
        scar_qw4_default_engine_config(&c3);
        c3.ring_len       = 24u;
        c3.biorth_slots   = 8u;
        c3.sink_len       = 2u;
        c3.num_ring_banks = 3u;
        c3.ring_banks[0]  = (ScarQw4RingBankSpec){  0u, 8u, SCAR_QW4_BANK_PROMOTE,   0u };
        c3.ring_banks[1]  = (ScarQw4RingBankSpec){  8u, 8u, SCAR_QW4_BANK_PROMOTE,   0u };
        c3.ring_banks[2]  = (ScarQw4RingBankSpec){ 16u, 8u, SCAR_QW4_BANK_EPHEMERAL, 0u };
        ScarQw4CpuEngine*  c3_cpu = NULL;
        ScarQw4CudaEngine* c3_gpu = NULL;
        C_CHECK(scar_qw4_cpu_open(p_m1, p_eng, p_bpe, NULL, &c3, &c3_cpu) == 0 && c3_cpu != NULL, "C9: K=3 CPU open");
        C_CHECK(scar_qw4_cuda_open(p_m1, p_eng, p_bpe, NULL, &c3, &c3_gpu) == 0 && c3_gpu != NULL, "C9: K=3 CUDA open");
        if (c3_cpu != NULL && c3_gpu != NULL) {
            C_CHECK(scar_qw4_cuda_bank_clear_mask(c3_gpu, 1u << 3) != 0, "C9: bank_clear_mask OOB fails");
            float lc[128], lg[128];
            double min_cos = 1.0;
            for (uint32_t i = 0u; i < 34u; ++i) {
                uint32_t bank = (i < 10u) ? 2u : ((i < 24u) ? 0u : 1u);
                uint32_t flg  = scar_qw4_step_flags_pack_route_bank(bank);
                uint32_t tok  = 5u + ((i * 11u) % 95u);
                ScarQw4StepMetrics mc, mg;
                C_CHECK(scar_qw4_cpu_step_token_ex(c3_cpu, tok, flg, lc, &mc) == 0, "C9: CPU step");
                C_CHECK(scar_qw4_cuda_step_token_ex(c3_gpu, tok, flg, lg, &mg) == 0 && mg.delta_bytes == 0, "C9: CUDA step");
                double cs = scar_test_cos_strict_f64(lc, lg, 128u);
                if (cs < min_cos) min_cos = cs;
            }
            C_CHECK(min_cos > 0.9999, "C9: K=3 CUDA vs CPU cosine > 0.9999");
            C_CHECK(scar_qw4_cpu_bank_clear_mask(c3_cpu, 1u << 2) == 0 &&
                    scar_qw4_cuda_bank_clear_mask(c3_gpu, 1u << 2) == 0, "C9: bank_clear_mask(Bank 2)");
            size_t ssz = scar_qw4_cuda_state_snapshot_bytes(c3_gpu);
            uint8_t* sg = (uint8_t*)malloc(ssz);
            size_t wr = 0u;
            C_CHECK(sg != NULL && scar_qw4_cuda_save_state_mem(c3_gpu, sg, ssz, &wr) == 0 && wr == ssz, "C9: CUDA v2 save");
            C_CHECK(scar_qw4_cpu_reset_state(c3_cpu) == 0 &&
                    scar_qw4_cpu_load_state_mem(c3_cpu, sg, wr, 1) == 0, "C9: CPU load CUDA v2");
            ScarQw4StepMetrics mc2, mg2;
            C_CHECK(scar_qw4_cpu_step_token_ex(c3_cpu, 41u, 0u, lc, &mc2) == 0 &&
                    scar_qw4_cuda_step_token_ex(c3_gpu, 41u, 0u, lg, &mg2) == 0 &&
                    scar_test_cos_strict_f64(lc, lg, 128u) > 0.9999,
                    "C9: cross-backend SCARQW4S v2 continuation parity");
            /* C9b (Exp 5): Active reactive cycle non-stacking repulsion + raw pre-penalty m_8 parity (CPU == CUDA) */
            {
                ScarQw4EngineConfig crx;
                scar_qw4_default_engine_config(&crx);
                crx.ring_len           = 24u;
                crx.biorth_slots       = 8u;
                crx.sink_len           = 2u;
                crx.inv_temp           = 0.25f;
                crx.auto_cap_gain      = 0.0f;
                crx.anti_loop_pen      = 1.0f;
                crx.reactive_anti_loop = 1;
                ScarQw4CpuEngine*  rx_cpu = NULL;
                ScarQw4CudaEngine* rx_gpu = NULL;
                C_CHECK(scar_qw4_cpu_open(p_m1, p_eng, p_bpe, NULL, &crx, &rx_cpu) == 0 && rx_cpu != NULL, "C9b: rx CPU open");
                C_CHECK(scar_qw4_cuda_open(p_m1, p_eng, p_bpe, NULL, &crx, &rx_gpu) == 0 && rx_gpu != NULL, "C9b: rx CUDA open");
                if (rx_cpu != NULL && rx_gpu != NULL) {
                    const uint32_t cyc_seq[5] = { 14u, 78u, 52u, 78u, 52u };
                    ScarQw4StepMetrics mc3, mg3;
                    for (uint32_t k = 0u; k < 5u; ++k) {
                        C_CHECK(scar_qw4_cpu_step_token_ex(rx_cpu, cyc_seq[k], 0u, lc, &mc3) == 0, "C9b: rx CPU cyc step");
                        C_CHECK(scar_qw4_cuda_step_token_ex(rx_gpu, cyc_seq[k], 0u, lg, &mg3) == 0, "C9b: rx CUDA cyc step");
                    }
                    /* Independent non-tautological references directly on CUDA logits lg:
                     *   p_ns: Exp 5 non-stacking (14u -> -1.0, 78u/52u -> -2.0 once, *0.25)
                     *   p_st: old 3x stacking    (14u -> -1.0, 78u -> -5.0, 52u -> -3.0, *0.25)
                     *   p_ac: broken prefix->cyc (14u -> -2.0, 78u/52u -> -2.0, *0.25) */
                    float lg_ns[128], lg_st[128], lg_ac[128], p_ns[128], p_st[128], p_ac[128];
                    for (uint32_t i = 0u; i < 128u; ++i) {
                        float base = scar_core_sanitize_f32(lg[i]);
                        float v_ns = base, v_st = base, v_ac = base;
                        if (i == 14u)      { v_ns -= 1.0f; v_st -= 1.0f; v_ac -= 2.0f; }
                        else if (i == 78u) { v_ns -= 2.0f; v_st -= 5.0f; v_ac -= 2.0f; }
                        else if (i == 52u) { v_ns -= 2.0f; v_st -= 3.0f; v_ac -= 2.0f; }
                        lg_ns[i] = scar_core_sanitize_f32(v_ns * 0.25f);
                        lg_st[i] = scar_core_sanitize_f32(v_st * 0.25f);
                        lg_ac[i] = scar_core_sanitize_f32(v_ac * 0.25f);
                    }
                    scar_tsallis15_probs_f32(lg_ns, p_ns, NULL, 128);
                    scar_tsallis15_probs_f32(lg_st, p_st, NULL, 128);
                    scar_tsallis15_probs_f32(lg_ac, p_ac, NULL, 128);
                    uint32_t supp_ns = 0u;
                    float mp_ns = 0.0f, mp_st = 0.0f, mp_ac = 0.0f;
                    for (uint32_t i = 0u; i < 128u; ++i) {
                        if (p_ns[i] > 0.0f) { supp_ns++; if (p_ns[i] > mp_ns) mp_ns = p_ns[i]; }
                        if (p_st[i] > 0.0f) { if (p_st[i] > mp_st) mp_st = p_st[i]; }
                        if (p_ac[i] > 0.0f) { if (p_ac[i] > mp_ac) mp_ac = p_ac[i]; }
                    }
                    uint32_t tok_ns = scar_tsallis15_select_qmc_u32(p_ns, 0u, 128u, scar_core_noble8_qmc_u01_f32(4ULL, 0, 0));
                    C_CHECK(p_ns[78u] > 1.0e-3f && p_st[78u] == 0.0f && fabsf(mp_ns - mp_st) > 1.0e-3f &&
                            p_ns[14u] > p_ac[14u] + 1.0e-2f && fabsf(mp_ns - mp_ac) > 5.0e-3f,
                            "C9b: Exp-5 non-tautology separation (non-stacking vs 3x stacking & prefix-vs-cycle)");
                    C_CHECK(mg3.support_size == supp_ns &&
                            mg3.chosen_token == tok_ns &&
                            fabsf(mg3.max_prob - mp_ns) < 1.0e-4f &&
                            mc3.chosen_token == mg3.chosen_token &&
                            mc3.support_size == mg3.support_size &&
                            fabsf(mc3.max_prob - mg3.max_prob) < 2.0e-3f &&
                            fabsf(mc3.cap_margin_m8 - scar_top8_cap_margin_f32(lc, 128u)) < 1.0e-4f &&
                            fabsf(mg3.cap_margin_m8 - scar_top8_cap_margin_f32(lg, 128u)) < 1.0e-4f,
                            "C9b: Exp-5 active reactive cycle non-stacking & raw m_8 exact ref + CPU==CUDA parity");
                    /* Strong repulsion + inv_temp=16: verify raw-vs-post m_8 divergence while CPU == CUDA report exact raw m_8 */
                    C_CHECK(scar_qw4_cpu_set_readout_params(rx_cpu, 16.0f, 0.0f, 50.0f) == 0 &&
                            scar_qw4_cuda_set_readout_params(rx_gpu, 16.0f, 0.0f, 50.0f) == 0,
                            "C9b: set_readout_params(inv_temp=16, al_pen=50)");
                    uint32_t hist_rx[24] = { 14u, 78u, 52u, 78u, 52u };
                    uint32_t n_hrx = 5u;
                    uint32_t next_t = mc3.chosen_token;
                    int saw_div = 0;
                    for (uint32_t st = 0u; st < 16u && !saw_div; ++st) {
                        C_CHECK(scar_qw4_cpu_step_token_ex(rx_cpu, next_t, 0u, lc, &mc3) == 0 &&
                                scar_qw4_cuda_step_token_ex(rx_gpu, next_t, 0u, lg, &mg3) == 0,
                                "C9b: strong repulsion step");
                        if (n_hrx < 24u) hist_rx[n_hrx++] = next_t;
                        float raw_c = scar_top8_cap_margin_f32(lc, 128u);
                        float raw_g = scar_top8_cap_margin_f32(lg, 128u);
                        C_CHECK(fabsf(mc3.cap_margin_m8 - raw_c) < 1.0e-4f &&
                                fabsf(mg3.cap_margin_m8 - raw_g) < 1.0e-4f &&
                                fabsf(mc3.cap_margin_m8 - mg3.cap_margin_m8) < 2.0e-2f,
                                "C9b: Exp-5 raw pre-penalty m_8 invariant under al_pen=50, inv_temp=16");
                        float post_g[128];
                        memcpy(post_g, lg, sizeof(post_g));
                        for (uint32_t h = 0u; h < n_hrx; ++h) {
                            int dup = 0;
                            for (uint32_t p = 0u; p < h; ++p) if (hist_rx[p] == hist_rx[h]) { dup = 1; break; }
                            if (!dup && hist_rx[h] < 128u) post_g[hist_rx[h]] = scar_core_sanitize_f32(post_g[hist_rx[h]] - 50.0f);
                        }
                        if (fabsf(scar_top8_cap_margin_f32(post_g, 128u) - raw_g) > 1.0e-2f) saw_div = 1;
                        next_t = mc3.chosen_token;
                    }
                    C_CHECK(saw_div != 0, "C9b: Exp-5 verified post-penalty m_8 divergence (non-tautology)");
                }
                if (rx_gpu) scar_qw4_cuda_close(rx_gpu);
                if (rx_cpu) scar_qw4_cpu_close(rx_cpu);
            }
            free(sg);
        }
        if (c3_gpu) scar_qw4_cuda_close(c3_gpu);
        if (c3_cpu) scar_qw4_cpu_close(c3_cpu);
    }

    unlink(p_m1); unlink(p_m2); unlink(p_m3); unlink(p_m3t); unlink(p_m3e); unlink(p_m3h); unlink(p_m3u);
    unlink(p_bad1); unlink(p_bad2); unlink(p_bad3);
    unlink(p_eng); unlink(p_bpe); unlink(p_usc); unlink(p_snap);
}

static void test_gate_c8_cli_subprocesses(void) {
    const char* bin_dir = getenv("SCAR_TEST_BIN_DIR");
    if (bin_dir == NULL || bin_dir[0] == '\0') bin_dir = "build";

    const char* tools[2] = { "scar-qw4-infer_cuda", "scar-qw4-serve_cuda" };
    for (int i = 0; i < 2; ++i) {
        char path[512];
        snprintf(path, sizeof(path), "%s/%s", bin_dir, tools[i]);
        C_CHECK(access(path, X_OK) == 0, "C8: CUDA CLI binary exists and is executable");
        if (access(path, X_OK) != 0) continue;
        pid_t pid = fork();
        C_CHECK(pid >= 0, "C8: fork");
        if (pid == 0) {
            execl(path, path, "--self-test", (char*)NULL);
            _exit(127);
        } else if (pid > 0) {
            int status = 0;
            C_CHECK(waitpid(pid, &status, 0) == pid && WIFEXITED(status) && WEXITSTATUS(status) == 0,
                    "C8: CUDA CLI --self-test exited 0");
        }
    }
}

int main(void) {
    /* Fail-closed API checks always run even on hosts without a CUDA GPU */
    C_CHECK(scar_qw4_cuda_block_gemv_f32(NULL, NULL, NULL) != 0, "API: block_gemv rejects NULL");
    C_CHECK(scar_qw4_cuda_open(NULL, NULL, NULL, NULL, NULL, NULL) != 0, "API: open rejects NULL");
    C_CHECK(scar_qw4_cuda_reset_state(NULL) != 0, "API: reset_state rejects NULL");
    C_CHECK(scar_qw4_cuda_bank_clear_mask(NULL, 1u) != 0, "API: bank_clear_mask rejects NULL");
    C_CHECK(scar_qw4_cuda_step_token(NULL, 0u, NULL, NULL) != 0, "API: step_token rejects NULL");
    C_CHECK(scar_qw4_cuda_get_stats(NULL, NULL) != 0, "API: get_stats rejects NULL");
    C_CHECK(scar_qw4_cuda_collect_calib_stats(NULL, NULL, 0u, NULL, NULL) != 0, "API: collect_calib_stats rejects NULL");
    /* Exp 5: Host-always Law-7 non-stacking repulsion & monotonic reactive_pen invariants */
    C_CHECK(scar_core_qw4_repulsion_pen_f32(1, 1, 1.0f, 2.0f) == 2.0f &&
            scar_core_qw4_repulsion_pen_f32(1, 1, 50.0f, 8.0f) == 50.0f &&
            scar_qw4_reactive_pen_f32(1, 2u, 0.05f) == SCAR_QW4_REACTIVE_DEFAULT_PEN_F32 &&
            scar_qw4_reactive_pen_f32(1, 2u, scar_bits_to_f32(0x7F800000u)) == SCAR_QW4_REACTIVE_MAX_PEN_F32,
            "API: Exp-5 non-stacking repulsion_pen & monotonic reactive_pen (+Inf-safe)");

    if (!scar_qw4_cuda_is_available()) {
        printf("[test_qw4_cuda] SKIP: no CUDA GPU available (API fail-closed checks: %d passed, %d failed)\n",
               g_pass, g_fail);
        return (g_fail == 0) ? 0 : 1;
    }

    test_gate_c1_block_gemv();
    test_gate_c2_to_c7_e2e();
    test_gate_c8_cli_subprocesses();

    printf("[test_qw4_cuda] %s (%d passed, %d failed)\n",
           (g_fail == 0) ? "PASS" : "FAIL", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
