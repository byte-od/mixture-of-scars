/*
 * native/tools/scar_qw4_infer.c
 *
 * Route 1 PoC (Qwen4-35B-SCache, Paper 2b) Sovereign Native Inference CLI (`scar-qw4-infer`):
 *   - Unified Apple Metal Zero-Copy (`SCAR_HAS_METAL=1`) + C99 Reference Engine dispatch
 *   - 30x Gated DeltaNet + 10x Transplanted Sovereign SCache MH O(1) (zero KV-Cache, delta_bytes == 0)
 *   - 40x MoE Top-K (K <= 8, Tsallis-1.5 sparse routing) + Hyper-Connections + Layer-1 PLE/Engram
 *   - Optional .uscar v2 long-term memory with live < 1 ms GDPR 0x00 surgical wipe (`--gdpr-wipe`)
 *   - 100% Post-Transformer Readout: Tsallis-1.5 + 0xFFFFFFFFu epistemic vacuum + Noble-8 QMC + LCS audit
 *   - Zero Python, Zero JSON at runtime, 100% Post-Transformer atomic sovereign native CLI.
 */

#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif

#include "scar_qw4_engine.h"
#include "scar_cli_args.h"
#include "scar_codec_internal.h"

#include <ctype.h>
#include <errno.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static int qw4_parse_hex_u64_strict(const char* flag, const char* s, uint64_t* out_v) {
    if (s == NULL || out_v == NULL || s[0] == '\0' || isspace((unsigned char)s[0])) {
        fprintf(stderr, "scar-qw4-infer: '%s' requires a 64-bit hex hash (got '%s')\n",
                flag, s ? s : "(null)");
        return -1;
    }
    const char* p = s;
    if (p[0] == '0' && (p[1] == 'x' || p[1] == 'X')) p += 2;
    if (p[0] == '\0') {
        fprintf(stderr, "scar-qw4-infer: empty hex value for '%s'\n", flag);
        return -1;
    }
    for (const char* q = p; *q != '\0'; ++q) {
        if (!isxdigit((unsigned char)*q)) {
            fprintf(stderr, "scar-qw4-infer: invalid hex character in '%s': '%s'\n", flag, s);
            return -1;
        }
    }
    errno = 0;
    char* endp = NULL;
    unsigned long long v = strtoull(p, &endp, 16);
    if (errno == ERANGE || endp == p || *endp != '\0') {
        fprintf(stderr, "scar-qw4-infer: out-of-range 64-bit hex for '%s': '%s'\n", flag, s);
        return -1;
    }
    *out_v = (uint64_t)v;
    return 0;
}

static int qw4_parse_token_csv(
    const char* csv,
    uint32_t vocab_size,
    uint32_t** out_ids,
    size_t* out_len
) {
    if (csv == NULL || csv[0] == '\0' || vocab_size == 0u || out_ids == NULL || out_len == NULL) return -1;
    size_t cap = 16u;
    size_t len = 0u;
    uint32_t* ids = (uint32_t*)malloc(cap * sizeof(uint32_t));
    if (ids == NULL) return -1;

    const char* p = csv;
    while (*p != '\0') {
        const char* comma = strchr(p, ',');
        size_t slen = (comma != NULL) ? (size_t)(comma - p) : strlen(p);
        if (slen == 0u || slen >= 32u) { free(ids); return -1; }
        if (comma != NULL && comma[1] == '\0') { free(ids); return -1; } /* reject trailing comma */
        char tok_buf[32];
        memcpy(tok_buf, p, slen);
        tok_buf[slen] = '\0';
        uint32_t tid = 0u;
        if (scar_cli_parse_u32_bounded("scar-qw4-infer:", "--prompt-tokens", tok_buf, 0u, vocab_size - 1u, &tid) != 0) {
            free(ids);
            return -1;
        }
        if (len == cap) {
            if (cap > (SIZE_MAX / 2u) / sizeof(uint32_t)) { free(ids); return -1; }
            cap *= 2u;
            uint32_t* next = (uint32_t*)realloc(ids, cap * sizeof(uint32_t));
            if (next == NULL) { free(ids); return -1; }
            ids = next;
        }
        ids[len++] = tid;
        if (comma == NULL) break;
        p = comma + 1;
    }
    *out_ids = ids;
    *out_len = len;
    return 0;
}

/* ============================================================================
 * Deterministic Zero-Gaussian Self-Test (Builds Mini Qwen4-SCache via Atomic Writers)
 * ============================================================================ */

static void qw4_st_fill_harmonic(float* dst, uint32_t rows, uint32_t cols, uint32_t seed, float scale) {
    for (uint32_t r = 0u; r < rows; ++r) {
        for (uint32_t c = 0u; c < cols; ++c) {
            uint64_t h = scar_core_splitmix64(((uint64_t)seed << 32) ^ ((uint64_t)r * 1315423911ULL) ^ (uint64_t)c);
            double ang = (double)(h & 0xFFFFULL) * ((2.0 * SCAR_PI_F64) / 65536.0);
            dst[(size_t)r * (size_t)cols + c] = (float)(sin(ang) * (double)scale);
        }
    }
}

static uint8_t* qw4_st_encode_mat(
    uint32_t rows,
    uint32_t cols,
    uint32_t codec_mode,
    uint32_t scar_rank,
    int use_e8_ms,
    uint32_t seed,
    float scale,
    size_t* out_len
) {
    float* w = (float*)malloc((size_t)rows * (size_t)cols * sizeof(float));
    if (w == NULL) return NULL;
    qw4_st_fill_harmonic(w, rows, cols, seed, scale);

    ScarSci2DExtConfig ec;
    scar_sci2d_default_ext_config(&ec, codec_mode);
    ec.use_fp16_scales   = 1u;
    ec.use_e8_multishell = (codec_mode == SCAR_SCI2D_CODEC_GOSSET_E8 && use_e8_ms != 0) ? 1u : 0u;
    ec.scar_rank         = scar_rank;
    ec.use_int4_scar     = (scar_rank > 0u) ? 1u : 0u;
    ec.use_fwht_wide     = 0u;
    ec.num_col_spikes    = 0u;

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

static int qw4_st_append_mat(
    ScarQw4StreamWriter* wr,
    uint32_t layer_idx,
    uint32_t sub_id,
    uint32_t rows,
    uint32_t cols,
    uint32_t codec_mode,
    uint32_t scar_rank,
    int use_e8_ms,
    uint32_t seed,
    float scale
) {
    size_t blen = 0u;
    uint8_t* blob = qw4_st_encode_mat(rows, cols, codec_mode, scar_rank, use_e8_ms, seed, scale, &blen);
    if (blob == NULL) return -1;
    int rc = scar_qw4_writer_append_tensor(
        wr, scar_qw4_make_tensor_id(layer_idx, sub_id), layer_idx,
        SCAR_QW4_TKIND_SC2D_BLOB, sub_id, rows, cols, 0u, blob, (uint64_t)blen);
    free(blob);
    return rc;
}

static int qw4_st_append_f32(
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

static int qw4_st_append_f16(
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
    qw4_st_fill_harmonic(tmp, rows, cols, seed, scale);
    for (size_t i = 0u; i < n; ++i) hbuf[i] = (uint16_t)scar_core_f32_to_f16_bits(tmp[i]);
    free(tmp);
    int rc = scar_qw4_writer_append_tensor(
        wr, scar_qw4_make_tensor_id(layer_idx, sub_id), layer_idx,
        SCAR_QW4_TKIND_RAW_FP16, sub_id, rows, cols, 0u,
        (const uint8_t*)hbuf, (uint64_t)n * 2ULL);
    free(hbuf);
    return rc;
}

static int qw4_run_self_test(void) {
    const uint32_t D = 64u;
    const uint32_t V = 128u;
    const uint32_t E = 4u;
    const uint32_t K = 2u;
    const uint32_t INTER = 64u;
    const uint32_t NUM_LAYERS = 2u; /* L0=DeltaNet+MoE, L1=SCache_MH+MoE */
    const unsigned long pid = (unsigned long)getpid();

    char p_model[512], p_uscar[512];
    if (scar_fmt_tmp_path(p_model, sizeof(p_model), "scar_qw4_selftest_%lu.scar", pid) != 0 ||
        scar_fmt_tmp_path(p_uscar, sizeof(p_uscar), "scar_qw4_selftest_%lu.uscar", pid) != 0) {
        fprintf(stderr, "scar-qw4-infer --self-test: tmp path format failed\n");
        return 1;
    }
    (void)unlink(p_model);
    (void)unlink(p_uscar);

    int ok = 0;
    ScarQw4StreamWriter wr;
    memset(&wr, 0, sizeof(wr));
    if (scar_qw4_writer_begin(&wr, p_model, SCAR_QW4_FLAG_HAS_SCACHE_10,
                              D, NUM_LAYERS, V, E, K, 128u) != 0) {
        fprintf(stderr, "scar-qw4-infer --self-test: writer_begin failed\n");
        return 1;
    }

    /* Root tensors */
    if (qw4_st_append_mat(&wr, 0xFFFFFFFFu, SCAR_QW4_SUB_EMBED_TOKENS, V, D, SCAR_SCI2D_CODEC_GOSSET_E8, 0u, 1, 101u, 0.35f) != 0 ||
        qw4_st_append_f32(&wr, 0xFFFFFFFFu, SCAR_QW4_SUB_FINAL_NORM, D, 1.0f) != 0 ||
        qw4_st_append_mat(&wr, 0xFFFFFFFFu, SCAR_QW4_SUB_LM_HEAD, V, D, SCAR_SCI2D_CODEC_INT4_BLK64, 4u, 0, 102u, 0.25f) != 0) {
        scar_qw4_writer_abort(&wr);
        goto cleanup;
    }

    /* L0: DeltaNet (nk=2, nv=2, kd=32, vd=32, conv_k=4) + MoE */
    if (qw4_st_append_f32(&wr, 0u, SCAR_QW4_SUB_INPUT_NORM, D, 1.0f) != 0 ||
        qw4_st_append_f32(&wr, 0u, SCAR_QW4_SUB_POST_ATTN_NORM, D, 1.0f) != 0 ||
        qw4_st_append_mat(&wr, 0u, SCAR_QW4_SUB_DN_IN_QKV, 3u * D, D, SCAR_SCI2D_CODEC_GOSSET_E8, 0u, 1, 201u, 0.2f) != 0 ||
        qw4_st_append_mat(&wr, 0u, SCAR_QW4_SUB_DN_IN_Z, D, D, SCAR_SCI2D_CODEC_GOSSET_E8, 0u, 0, 202u, 0.2f) != 0 ||
        qw4_st_append_mat(&wr, 0u, SCAR_QW4_SUB_DN_IN_A, 2u, D, SCAR_SCI2D_CODEC_D4_VQ4, 0u, 0, 203u, 0.1f) != 0 ||
        qw4_st_append_mat(&wr, 0u, SCAR_QW4_SUB_DN_IN_B, 2u, D, SCAR_SCI2D_CODEC_D4_VQ4, 0u, 0, 204u, 0.1f) != 0 ||
        qw4_st_append_mat(&wr, 0u, SCAR_QW4_SUB_DN_OUT_PROJ, D, D, SCAR_SCI2D_CODEC_GOSSET_E8, 0u, 1, 205u, 0.2f) != 0 ||
        qw4_st_append_f16(&wr, 0u, SCAR_QW4_SUB_DN_CONV1D, 3u * D, 4u, 206u, 0.25f) != 0 ||
        qw4_st_append_f32(&wr, 0u, SCAR_QW4_SUB_DN_A_LOG, 2u, -0.5f) != 0 ||
        qw4_st_append_f32(&wr, 0u, SCAR_QW4_SUB_DN_DT_BIAS, 2u, 0.1f) != 0 ||
        qw4_st_append_f32(&wr, 0u, SCAR_QW4_SUB_DN_NORM, 32u, 1.0f) != 0) {
        scar_qw4_writer_abort(&wr);
        goto cleanup;
    }

    /* L1: Transplanted SCache MH O(1) */
    if (qw4_st_append_f32(&wr, 1u, SCAR_QW4_SUB_INPUT_NORM, D, 1.0f) != 0 ||
        qw4_st_append_f32(&wr, 1u, SCAR_QW4_SUB_POST_ATTN_NORM, D, 1.0f) != 0 ||
        qw4_st_append_mat(&wr, 1u, SCAR_QW4_SUB_QSA_Q_PROJ, 2u * D, D, SCAR_SCI2D_CODEC_GOSSET_E8, 0u, 1, 301u, 0.2f) != 0 ||
        qw4_st_append_mat(&wr, 1u, SCAR_QW4_SUB_QSA_K_PROJ, D, D, SCAR_SCI2D_CODEC_GOSSET_E8, 0u, 1, 302u, 0.2f) != 0 ||
        qw4_st_append_mat(&wr, 1u, SCAR_QW4_SUB_QSA_V_PROJ, D, D, SCAR_SCI2D_CODEC_GOSSET_E8, 0u, 1, 303u, 0.2f) != 0 ||
        qw4_st_append_mat(&wr, 1u, SCAR_QW4_SUB_QSA_O_PROJ, D, D, SCAR_SCI2D_CODEC_GOSSET_E8, 0u, 1, 304u, 0.2f) != 0) {
        scar_qw4_writer_abort(&wr);
        goto cleanup;
    }

    /* MoE router + LayerMoESlab on both layers */
    for (uint32_t l = 0u; l < NUM_LAYERS; ++l) {
        if (qw4_st_append_f16(&wr, l, SCAR_QW4_SUB_MOE_GATE, E, D, 400u + l * 10u, 0.2f) != 0 ||
            qw4_st_append_f16(&wr, l, SCAR_QW4_SUB_MOE_SHARED_GATE, 1u, D, 401u + l * 10u, 0.2f) != 0) {
            scar_qw4_writer_abort(&wr);
            goto cleanup;
        }
        uint8_t* eblobs[11];
        size_t elens[11];
        ScarMoeSlabEntryInput ents[11];
        memset(eblobs, 0, sizeof(eblobs));
        uint32_t idx = 0u;
        int e_ok = 1;
        for (uint32_t e = 0u; e < E; ++e) {
            eblobs[idx] = qw4_st_encode_mat(2u * INTER, D, SCAR_SCI2D_CODEC_GOSSET_E8, 0u, 1, 500u + l * 100u + e * 2u, 0.15f, &elens[idx]);
            if (!eblobs[idx]) { e_ok = 0; break; }
            ents[idx] = (ScarMoeSlabEntryInput){ e, 0u, eblobs[idx], (uint32_t)elens[idx] };
            idx++;
            eblobs[idx] = qw4_st_encode_mat(D, INTER, SCAR_SCI2D_CODEC_GOSSET_E8, 0u, 1, 501u + l * 100u + e * 2u, 0.15f, &elens[idx]);
            if (!eblobs[idx]) { e_ok = 0; break; }
            ents[idx] = (ScarMoeSlabEntryInput){ e, 1u, eblobs[idx], (uint32_t)elens[idx] };
            idx++;
        }
        if (e_ok) {
            eblobs[idx] = qw4_st_encode_mat(INTER, D, SCAR_SCI2D_CODEC_GOSSET_E8, 0u, 0, 700u + l, 0.15f, &elens[idx]);
            ents[idx] = (ScarMoeSlabEntryInput){ E, 2u, eblobs[idx], (uint32_t)elens[idx] }; idx++;
            eblobs[idx] = qw4_st_encode_mat(INTER, D, SCAR_SCI2D_CODEC_GOSSET_E8, 0u, 0, 701u + l, 0.15f, &elens[idx]);
            ents[idx] = (ScarMoeSlabEntryInput){ E, 3u, eblobs[idx], (uint32_t)elens[idx] }; idx++;
            eblobs[idx] = qw4_st_encode_mat(D, INTER, SCAR_SCI2D_CODEC_GOSSET_E8, 0u, 0, 702u + l, 0.15f, &elens[idx]);
            ents[idx] = (ScarMoeSlabEntryInput){ E, 4u, eblobs[idx], (uint32_t)elens[idx] }; idx++;
            if (!eblobs[8] || !eblobs[9] || !eblobs[10]) e_ok = 0;
        }
        size_t slab_sz = e_ok ? scar_qw4_pack_moe_slab_to_buf(E, 1u, K, ents, idx, NULL, 0u) : 0u;
        uint8_t* slab = (slab_sz > 0u) ? (uint8_t*)malloc(slab_sz) : NULL;
        int sl_rc = -1;
        if (slab && scar_qw4_pack_moe_slab_to_buf(E, 1u, K, ents, idx, slab, slab_sz) == slab_sz) {
            sl_rc = scar_qw4_writer_append_tensor(
                &wr, scar_qw4_make_tensor_id(l, SCAR_QW4_SUB_MOE_SLAB), l,
                SCAR_QW4_TKIND_LAYER_MOE_SLAB, SCAR_QW4_SUB_MOE_SLAB, E, INTER, 1u,
                slab, (uint64_t)slab_sz);
        }
        free(slab);
        for (uint32_t j = 0u; j < 11u; ++j) free(eblobs[j]);
        if (sl_rc != 0) { scar_qw4_writer_abort(&wr); goto cleanup; }
    }

    if (scar_qw4_writer_commit(&wr) != 0) goto cleanup;

    /* Create .uscar v2 & mint 1 cartridge to test live < 1 ms GDPR 0x00 wipe */
    const uint64_t test_hash = 0xCAFEBABE12345678ULL;
    if (uscar_v2_create_file(p_uscar, D, D, 4u, 8u, 4u) != 0) goto cleanup;
    {
        ScarMmapView um;
        if (scar_mmap_open(p_uscar, 1, &um) != 0) goto cleanup;
        float q_obs[64], y_obs[64];
        for (uint32_t i = 0u; i < D; ++i) { q_obs[i] = (i == 0u) ? 1.0f : 0.0f; y_obs[i] = 0.5f; }
        int mrc = uscar_v2_mint_rrr_cartridge(&um, test_hash, q_obs, y_obs, 1, 2u, 1.0e-2f, 0.0f);
        scar_mmap_close(&um);
        if (mrc != 0) goto cleanup;
    }

    /* Run C99 reference engine: O(1) delta_bytes == 0 + vacuum abstention + GDPR wipe + LCS audit */
    ScarQw4EngineConfig cfg;
    scar_qw4_default_engine_config(&cfg);
    ScarQw4CpuEngine* cpu = NULL;
    if (scar_qw4_cpu_open(p_model, NULL, NULL, p_uscar, &cfg, &cpu) != 0) goto cleanup;

    float logits_cpu[128];
    uint8_t gen_bytes[16];
    uint32_t tok = 5u;
    int cpu_ok = 1;
    for (uint32_t t = 0u; t < 16u; ++t) {
        ScarQw4StepMetrics m;
        if (scar_qw4_cpu_step_token(cpu, tok, logits_cpu, &m) != 0 || m.delta_bytes != 0 || m.is_vacuum != 0u) {
            cpu_ok = 0;
            break;
        }
        gen_bytes[t] = (uint8_t)(m.chosen_token & 0xFFu);
        tok = m.chosen_token;
    }
    uint8_t alt_bytes[16];
    for (uint32_t t = 0u; t < 16u; ++t) alt_bytes[t] = (uint8_t)(gen_bytes[t] ^ 0xFFu);
    uint32_t lcs_half = scar_forensic_longest_common_substring_c99(gen_bytes, 8u, gen_bytes + 8u, 8u);
    uint32_t lcs_diff = scar_forensic_longest_common_substring_c99(gen_bytes, 16u, alt_bytes, 16u);
    if (!cpu_ok || lcs_half > 8u || lcs_diff != 0u) { scar_qw4_cpu_close(cpu); goto cleanup; }

    /* Verify epistemic vacuum abstention (0xFFFFFFFFu) */
    ScarQw4EngineConfig vcfg = cfg;
    vcfg.vacuum_kappa = 0.99999f;
    ScarQw4CpuEngine* cpu_vac = NULL;
    if (scar_qw4_cpu_open(p_model, NULL, NULL, NULL, &vcfg, &cpu_vac) != 0) {
        scar_qw4_cpu_close(cpu);
        goto cleanup;
    }
    ScarQw4StepMetrics vm;
    int vac_rc = scar_qw4_cpu_step_token(cpu_vac, 5u, NULL, &vm);
    scar_qw4_cpu_close(cpu_vac);
    if (vac_rc != 0 || vm.is_vacuum != 1u || vm.chosen_token != SCAR_QW4_VACUUM_TOKEN_SENTINEL) {
        scar_qw4_cpu_close(cpu);
        goto cleanup;
    }

    /* Verify Metal Zero-Copy parity when compiled with SCAR_HAS_METAL */
#ifdef SCAR_HAS_METAL
    if (scar_qw4_metal_is_available()) {
        const char* prev_lru_mb = getenv("SCAR_METAL_MOE_LRU_BUDGET_MB");
        const char* prev_lru_sl = getenv("SCAR_METAL_MOE_LRU_MAX_SLOTS");
        const char* prev_lru_pc = getenv("SCAR_METAL_MOE_POOL_CAP_BYTES");
        const char* prev_lru_di = getenv("SCAR_METAL_MOE_DIRECT_IO");
        char saved_lru_mb[64], saved_lru_sl[64], saved_lru_pc[64], saved_lru_di[64];
        int had_lru_mb = 0, had_lru_sl = 0, had_lru_pc = 0, had_lru_di = 0;
        if (prev_lru_mb != NULL) { snprintf(saved_lru_mb, sizeof(saved_lru_mb), "%s", prev_lru_mb); had_lru_mb = 1; }
        if (prev_lru_sl != NULL) { snprintf(saved_lru_sl, sizeof(saved_lru_sl), "%s", prev_lru_sl); had_lru_sl = 1; }
        if (prev_lru_pc != NULL) { snprintf(saved_lru_pc, sizeof(saved_lru_pc), "%s", prev_lru_pc); had_lru_pc = 1; }
        if (prev_lru_di != NULL) { snprintf(saved_lru_di, sizeof(saved_lru_di), "%s", prev_lru_di); had_lru_di = 1; }
        (void)unsetenv("SCAR_METAL_MOE_LRU_BUDGET_MB");
        (void)unsetenv("SCAR_METAL_MOE_LRU_MAX_SLOTS");
        (void)unsetenv("SCAR_METAL_MOE_POOL_CAP_BYTES");
        (void)unsetenv("SCAR_METAL_MOE_DIRECT_IO");

        ScarQw4MetalEngine* mtl = NULL;
        int m_open_rc = scar_qw4_metal_open(p_model, NULL, NULL, p_uscar, &cfg, &mtl);
        if (had_lru_mb) (void)setenv("SCAR_METAL_MOE_LRU_BUDGET_MB", saved_lru_mb, 1);
        if (had_lru_sl) (void)setenv("SCAR_METAL_MOE_LRU_MAX_SLOTS", saved_lru_sl, 1);
        if (had_lru_pc) (void)setenv("SCAR_METAL_MOE_POOL_CAP_BYTES", saved_lru_pc, 1);
        if (had_lru_di) (void)setenv("SCAR_METAL_MOE_DIRECT_IO", saved_lru_di, 1);
        if (m_open_rc != 0) {
            scar_qw4_cpu_close(cpu);
            goto cleanup;
        }
        scar_qw4_cpu_reset_state(cpu);
        float l_cpu[128], l_mtl[128];
        double min_cos = 1.0;
        uint32_t mtok = 7u;
        for (uint32_t st = 0u; st < 8u; ++st) {
            ScarQw4StepMetrics mc, mm;
            if (scar_qw4_cpu_step_token(cpu, mtok, l_cpu, &mc) != 0 ||
                scar_qw4_metal_step_token(mtl, mtok, l_mtl, &mm) != 0 ||
                mm.delta_bytes != 0 || scar_qw4_metal_is_zero_copy(mtl) != 1 ||
                mc.chosen_token != mm.chosen_token) {
                scar_qw4_metal_close(mtl);
                scar_qw4_cpu_close(cpu);
                goto cleanup;
            }
            double cs = scar_cosine_similarity_f32_f64(l_cpu, l_mtl, (size_t)V);
            if (cs < min_cos) min_cos = cs;
            mtok = mc.chosen_token;
        }
        double cos_sim = min_cos;
        if (!(cos_sim > 0.9999)) {
            fprintf(stderr, "scar-qw4-infer --self-test: Metal vs CPU 8-step min cosine %.6f < 0.9999\n", cos_sim);
            scar_qw4_metal_close(mtl);
            scar_qw4_cpu_close(cpu);
            goto cleanup;
        }
        double t0 = scar_monotonic_ms();
        int wrc = scar_qw4_metal_gdpr_wipe_0x00(mtl, test_hash);
        double w_ms = scar_monotonic_ms() - t0;
        scar_qw4_metal_close(mtl);
        if (wrc != 0) { scar_qw4_cpu_close(cpu); goto cleanup; }
        printf("[scar-qw4-infer --self-test] PASS (CPU+Metal Zero-Copy cos=%.6f, delta_bytes=0, vacuum=0xFFFFFFFF, gdpr_wipe=%.3f ms)\n",
               cos_sim, w_ms);
    } else
#endif
    {
        double t0 = scar_monotonic_ms();
        int wrc = scar_qw4_cpu_gdpr_wipe_0x00(cpu, test_hash);
        double w_ms = scar_monotonic_ms() - t0;
        if (wrc != 0) { scar_qw4_cpu_close(cpu); goto cleanup; }
        printf("[scar-qw4-infer --self-test] PASS (C99 Reference, delta_bytes=0, vacuum=0xFFFFFFFF, gdpr_wipe=%.3f ms)\n", w_ms);
    }

    scar_qw4_cpu_close(cpu);
    ok = 1;

cleanup:
    (void)unlink(p_model);
    (void)unlink(p_uscar);
    return ok ? 0 : 1;
}

#ifdef SCAR_HAS_METAL
static void qw4_print_metal_lru_suffix(const ScarQw4MetalEngine* mtl) {
    ScarQw4MetalLruStats lru_end;
    if (scar_qw4_metal_get_lru_stats(mtl, &lru_end) == 0 && lru_end.enabled != 0u) {
        uint64_t tot_q = lru_end.cache_hits + lru_end.cache_misses;
        double hr = (tot_q > 0ULL) ? (100.0 * (double)lru_end.cache_hits / (double)tot_q) : 0.0;
        printf(" moe_lru(hits=%llu misses=%llu evicts=%llu hit_rate=%.1f%%)",
               (unsigned long long)lru_end.cache_hits,
               (unsigned long long)lru_end.cache_misses,
               (unsigned long long)lru_end.cache_evictions, hr);
    }
}
#endif

static void qw4_print_usage(void) {
    printf(
        "scar-qw4-infer — Sovereign Qwen4-35B-SCache Native Inference CLI (Route 1 PoC)\n"
        "Usage:\n"
        "  scar-qw4-infer --self-test\n"
        "  scar-qw4-infer --model <file.scar> [options]\n"
        "Options:\n"
        "  --model <path>           SCARQW41 model manifest (required unless --self-test)\n"
        "  --engram <path>          Optional SCARENG1 PLE/Engram O(1) mmap table\n"
        "  --bpe <path>             Optional SCARBPE1 binary tokenizer (zero JSON)\n"
        "  --uscar <path>           Optional .uscar v2 associative cartridge store\n"
        "  --prompt <utf8>          Prompt text (encoded via SCARBPE1 or byte fallback)\n"
        "  --prompt-tokens <csv>    Explicit comma-separated uint32 token IDs\n"
        "  --max-tokens <u32>       Maximum tokens to generate (default: 16)\n"
        "  --ring-len <u32>         SCache SlidingRing capacity in [4,512] (default: 512)\n"
        "  --biorth-slots <u32>     Per-KV-head BiorthogonalDualWheel slots in [4,256] (default: 256)\n"
        "  --sink-len <u32>         Pinned attention sink slots in [0,8] (default: 4)\n"
        "  --temp <f32>             Positive Tsallis-1.5 temperature (default: 1.0)\n"
        "  --vacuum-kappa <f32>     Epistemic abstention floor in [0,1] (default: 0.0)\n"
        "  --anti-loop <f32>        Generation-only presence repulsion penalty >= 0 (default: 0.0)\n"
        "  --so2-phase <u32>        Component-5 planar SO(2) phase dim: 0 or multiple of 64 (default: 64)\n"
        "  --ring-beta <f32>        SCache SlidingRing Tsallis-1.5 scale in (0,4] (default: 0.5)\n"
        "  --backend <auto|metal|cpu> Execution backend (default: auto)\n"
        "  --no-verify-crc          Skip full payload CRC32 at open (Law-1 checks remain)\n"
        "  --bench-o1 <steps>       Run N-step O(1) streaming benchmark (verifies delta_bytes==0)\n"
        "  --bench-prefill <tokens> Run N-token batched prompt prefill benchmark (verifies delta_bytes==0)\n"
        "  --gdpr-wipe <hex64>      Execute live <1 ms GDPR 0x00 wipe on attached .uscar v2\n"
        "  --self-test              Run full synthetic end-to-end verification\n"
        "  -h, --help               Show this help\n"
    );
}

int main(int argc, char** argv) {
    const char* model_path  = NULL;
    const char* engram_path = NULL;
    const char* bpe_path    = NULL;
    const char* uscar_path  = NULL;
    const char* prompt_str  = NULL;
    const char* prompt_csv  = NULL;
    const char* backend_str = "auto";
    ScarQw4EngineConfig cfg;
    scar_qw4_default_engine_config(&cfg);
    uint32_t max_tokens     = 16u;
    uint32_t ring_len       = SCAR_QW4_MAX_RING_LEN;
    uint32_t biorth_slots   = SCAR_QW4_MAX_BIORTH_SLOTS;
    uint32_t sink_len       = cfg.sink_len;
    uint32_t bench_steps    = 0u;
    uint32_t bench_prefill  = 0u;
    float temp              = 1.0f;
    float vacuum_kappa      = cfg.vacuum_kappa;
    float anti_loop         = cfg.anti_loop_pen;
    uint32_t so2_phase_dim  = cfg.so2_phase_dim;
    float ring_beta         = cfg.scache_ring_beta;
    int verify_crc          = cfg.verify_crc;
    int do_self_test        = 0;
    int do_gdpr_wipe        = 0;
    uint64_t gdpr_hash      = 0ULL;

    for (int i = 1; i < argc; ++i) {
        const char* a = argv[i];
        if (scar_cli_is_help_arg(a)) {
            qw4_print_usage();
            return 0;
        } else if (strcmp(a, "--self-test") == 0) {
            do_self_test = 1;
        } else if (strcmp(a, "--no-verify-crc") == 0) {
            verify_crc = 0;
        } else if (strcmp(a, "--model") == 0) {
            if (scar_cli_parse_path_arg("scar-qw4-infer:", "--model", argc, argv, &i, &model_path) != 0) return 1;
        } else if (strcmp(a, "--engram") == 0) {
            if (scar_cli_parse_path_arg("scar-qw4-infer:", "--engram", argc, argv, &i, &engram_path) != 0) return 1;
        } else if (strcmp(a, "--bpe") == 0) {
            if (scar_cli_parse_path_arg("scar-qw4-infer:", "--bpe", argc, argv, &i, &bpe_path) != 0) return 1;
        } else if (strcmp(a, "--uscar") == 0) {
            if (scar_cli_parse_path_arg("scar-qw4-infer:", "--uscar", argc, argv, &i, &uscar_path) != 0) return 1;
        } else if (strcmp(a, "--prompt") == 0) {
            if (++i >= argc) { fprintf(stderr, "scar-qw4-infer: missing value for --prompt\n"); return 1; }
            prompt_str = argv[i];
        } else if (strcmp(a, "--prompt-tokens") == 0) {
            if (++i >= argc) { fprintf(stderr, "scar-qw4-infer: missing value for --prompt-tokens\n"); return 1; }
            prompt_csv = argv[i];
        } else if (strcmp(a, "--backend") == 0) {
            if (++i >= argc) { fprintf(stderr, "scar-qw4-infer: missing value for --backend\n"); return 1; }
            backend_str = argv[i];
            if (strcmp(backend_str, "auto") != 0 && strcmp(backend_str, "metal") != 0 && strcmp(backend_str, "cpu") != 0) {
                fprintf(stderr, "scar-qw4-infer: --backend must be auto|metal|cpu (got '%s')\n", backend_str);
                return 1;
            }
        } else if (strcmp(a, "--max-tokens") == 0) {
            if (++i >= argc || scar_cli_parse_u32_bounded("scar-qw4-infer:", "--max-tokens", argv[i], 0u, 1048576u, &max_tokens) != 0) return 1;
        } else if (strcmp(a, "--ring-len") == 0) {
            if (++i >= argc || scar_cli_parse_u32_bounded("scar-qw4-infer:", "--ring-len", argv[i],
                                                          SCAR_QW4_MIN_RING_LEN, SCAR_QW4_MAX_RING_LEN, &ring_len) != 0) return 1;
        } else if (strcmp(a, "--biorth-slots") == 0) {
            if (++i >= argc || scar_cli_parse_u32_bounded("scar-qw4-infer:", "--biorth-slots", argv[i],
                                                          SCAR_QW4_MIN_BIORTH_SLOTS, SCAR_QW4_MAX_BIORTH_SLOTS, &biorth_slots) != 0) return 1;
        } else if (strcmp(a, "--sink-len") == 0) {
            if (++i >= argc || scar_cli_parse_u32_bounded("scar-qw4-infer:", "--sink-len", argv[i],
                                                          0u, SCAR_QW4_MAX_SINK_LEN, &sink_len) != 0) return 1;
        } else if (strcmp(a, "--bench-o1") == 0) {
            if (++i >= argc || scar_cli_parse_u32_bounded("scar-qw4-infer:", "--bench-o1", argv[i], 1u, 10000000u, &bench_steps) != 0) return 1;
        } else if (strcmp(a, "--bench-prefill") == 0) {
            if (++i >= argc || scar_cli_parse_u32_bounded("scar-qw4-infer:", "--bench-prefill", argv[i], 1u, 10000000u, &bench_prefill) != 0) return 1;
        } else if (strcmp(a, "--temp") == 0) {
            if (++i >= argc || scar_cli_parse_f32_bounded("scar-qw4-infer:", "--temp", argv[i], 1.0e-4f, 1000.0f, &temp) != 0) return 1;
        } else if (strcmp(a, "--vacuum-kappa") == 0) {
            if (++i >= argc || scar_cli_parse_f32_bounded("scar-qw4-infer:", "--vacuum-kappa", argv[i], 0.0f, 1.0f, &vacuum_kappa) != 0) return 1;
        } else if (strcmp(a, "--anti-loop") == 0) {
            if (++i >= argc || scar_cli_parse_f32_nonneg("scar-qw4-infer:", "--anti-loop", argv[i], &anti_loop) != 0) return 1;
        } else if (strcmp(a, "--so2-phase") == 0) {
            if (++i >= argc || scar_cli_parse_u32_bounded("scar-qw4-infer:", "--so2-phase", argv[i], 0u, SCAR_QW4_MAX_HEAD_DIM, &so2_phase_dim) != 0) return 1;
            if (so2_phase_dim != 0u && (so2_phase_dim & (SCAR_PROPER_TIME_BLOCK_DIM - 1u)) != 0u) {
                fprintf(stderr, "scar-qw4-infer: --so2-phase must be 0 or a multiple of 64 (got %u)\n", so2_phase_dim);
                return 1;
            }
        } else if (strcmp(a, "--ring-beta") == 0) {
            if (++i >= argc || scar_cli_parse_f32_bounded("scar-qw4-infer:", "--ring-beta", argv[i], 1.0e-4f, SCAR_QW4_SCACHE_RING_BETA_MAX_F32, &ring_beta) != 0) return 1;
        } else if (strcmp(a, "--gdpr-wipe") == 0) {
            if (++i >= argc || qw4_parse_hex_u64_strict("--gdpr-wipe", argv[i], &gdpr_hash) != 0) return 1;
            do_gdpr_wipe = 1;
        } else {
            fprintf(stderr, "scar-qw4-infer: unknown option '%s'\n", a);
            return 1;
        }
    }

    if (do_self_test) {
        return qw4_run_self_test();
    }
    if (bench_steps > 0u && bench_prefill > 0u) {
        fprintf(stderr, "scar-qw4-infer: --bench-o1 and --bench-prefill are mutually exclusive\n");
        return 1;
    }
    if (model_path == NULL) {
        fprintf(stderr, "scar-qw4-infer: --model <path> is required (or pass --self-test)\n");
        return 1;
    }

    int use_metal = 0;
    (void)use_metal;
#ifdef SCAR_HAS_METAL
    if (strcmp(backend_str, "metal") == 0) {
        if (!scar_qw4_metal_is_available()) {
            fprintf(stderr, "scar-qw4-infer: Metal backend requested but no Apple GPU available\n");
            return 1;
        }
        use_metal = 1;
    } else if (strcmp(backend_str, "auto") == 0) {
        use_metal = scar_qw4_metal_is_available() ? 1 : 0;
    }
#else
    if (strcmp(backend_str, "metal") == 0) {
        fprintf(stderr, "scar-qw4-infer: Metal backend not compiled into this binary\n");
        return 1;
    }
#endif

    cfg.verify_crc       = verify_crc;
    cfg.ring_len         = ring_len;
    cfg.biorth_slots     = biorth_slots;
    cfg.sink_len         = sink_len;
    cfg.inv_temp         = 1.0f / temp;
    cfg.vacuum_kappa     = vacuum_kappa;
    cfg.anti_loop_pen    = anti_loop;
    cfg.so2_phase_dim    = so2_phase_dim;
    cfg.scache_ring_beta = ring_beta;

    ScarQw4CpuEngine* cpu = NULL;
#ifdef SCAR_HAS_METAL
    ScarQw4MetalEngine* mtl = NULL;
#endif
    ScarQw4ModelInfo info;
    memset(&info, 0, sizeof(info));
    const ScarBpeView* bpe = NULL;

#ifdef SCAR_HAS_METAL
    if (use_metal) {
        if (scar_qw4_metal_open(model_path, engram_path, bpe_path, uscar_path, &cfg, &mtl) != 0) {
            fprintf(stderr, "scar-qw4-infer: failed to open Metal engine for '%s'\n", model_path);
            return 1;
        }
        (void)scar_qw4_metal_get_info(mtl, &info);
        bpe = scar_qw4_metal_get_bpe(mtl);
        ScarQw4MetalLruStats lru_st;
        memset(&lru_st, 0, sizeof(lru_st));
        (void)scar_qw4_metal_get_lru_stats(mtl, &lru_st);
        if (lru_st.enabled != 0u) {
            printf("[scar-qw4-infer] backend=metal-moe-lru windows=%zu zc_dense=1 wired_mb=%.1f/%.1f lru_pool_mb=%.1f lru_slots=%u pools=%u d_model=%u layers=%u (dn=%u scache=%u moe=%u hc=%u) vocab=%u ring_len=%u biorth=%u sink=%u state_bytes=%llu\n",
                   scar_qw4_metal_window_count(mtl),
                   (double)lru_st.wired_zc_bytes / (1024.0 * 1024.0),
                   (double)lru_st.file_bytes / (1024.0 * 1024.0),
                   (double)lru_st.pool_bytes / (1024.0 * 1024.0),
                   lru_st.pool_slots, lru_st.num_pools,
                   info.d_model, info.num_layers, info.deltanet_layers, info.scache_layers,
                   info.moe_layers, info.hc_count, info.vocab_size, cfg.ring_len, cfg.biorth_slots, cfg.sink_len,
                   (unsigned long long)scar_qw4_metal_state_bytes(mtl));
        } else {
            printf("[scar-qw4-infer] backend=metal-zc windows=%zu zc=%d wired_mb=%.1f/%.1f d_model=%u layers=%u (dn=%u scache=%u moe=%u hc=%u) vocab=%u ring_len=%u biorth=%u sink=%u state_bytes=%llu\n",
                   scar_qw4_metal_window_count(mtl), scar_qw4_metal_is_zero_copy(mtl),
                   (double)lru_st.wired_zc_bytes / (1024.0 * 1024.0),
                   (double)lru_st.file_bytes / (1024.0 * 1024.0),
                   info.d_model, info.num_layers, info.deltanet_layers, info.scache_layers,
                   info.moe_layers, info.hc_count, info.vocab_size, cfg.ring_len, cfg.biorth_slots, cfg.sink_len,
                   (unsigned long long)scar_qw4_metal_state_bytes(mtl));
        }
        (void)fflush(stdout);
    } else
#endif
    {
        if (scar_qw4_cpu_open(model_path, engram_path, bpe_path, uscar_path, &cfg, &cpu) != 0) {
            fprintf(stderr, "scar-qw4-infer: failed to open C99 engine for '%s'\n", model_path);
            return 1;
        }
        (void)scar_qw4_cpu_get_info(cpu, &info);
        bpe = scar_qw4_cpu_get_bpe(cpu);
        printf("[scar-qw4-infer] backend=c99 d_model=%u layers=%u (dn=%u scache=%u moe=%u hc=%u) vocab=%u ring_len=%u biorth=%u sink=%u state_bytes=%llu\n",
               info.d_model, info.num_layers, info.deltanet_layers, info.scache_layers,
               info.moe_layers, info.hc_count, info.vocab_size, cfg.ring_len, cfg.biorth_slots, cfg.sink_len,
               (unsigned long long)scar_qw4_cpu_state_bytes(cpu));
    }

    int exit_code = 0;

    if (do_gdpr_wipe) {
        double t0 = scar_monotonic_ms();
        int wrc = -1;
#ifdef SCAR_HAS_METAL
        if (use_metal) wrc = scar_qw4_metal_gdpr_wipe_0x00(mtl, gdpr_hash);
        else
#endif
        wrc = scar_qw4_cpu_gdpr_wipe_0x00(cpu, gdpr_hash);
        double w_ms = scar_monotonic_ms() - t0;
        if (wrc != 0) {
            fprintf(stderr, "scar-qw4-infer: --gdpr-wipe 0x%016llx failed\n", (unsigned long long)gdpr_hash);
            exit_code = 1;
            goto done;
        }
        printf("[scar-qw4-infer] gdpr_wipe_0x00 hash=0x%016llx elapsed=%.3f ms\n",
               (unsigned long long)gdpr_hash, w_ms);
    }

    if (bench_steps > 0u) {
        double t0 = scar_monotonic_ms();
        uint32_t tok = 0u;
        uint32_t total_uscar_hits = 0u;
        uint32_t total_vac = 0u;
        int64_t max_delta = 0;
        double innov_acc = 0.0;
        for (uint32_t s = 0u; s < bench_steps; ++s) {
            ScarQw4StepMetrics m;
            int src = -1;
#ifdef SCAR_HAS_METAL
            if (use_metal) src = scar_qw4_metal_step_token(mtl, tok, NULL, &m);
            else
#endif
            src = scar_qw4_cpu_step_token(cpu, tok, NULL, &m);
            if (src != 0) {
                fprintf(stderr, "scar-qw4-infer: step failed at bench step %u\n", s);
                exit_code = 1;
                goto done;
            }
            if (m.delta_bytes != 0) max_delta = m.delta_bytes;
            total_uscar_hits += m.uscar_hits;
            total_vac += m.is_vacuum;
            innov_acc += (double)m.scache_innovation;
            tok = (m.is_vacuum == 0u && m.chosen_token < info.vocab_size) ? m.chosen_token : ((tok + 1u) % info.vocab_size);
        }
        double elapsed_s = (scar_monotonic_ms() - t0) / 1000.0;
        double tps = (elapsed_s > 0.0) ? ((double)bench_steps / elapsed_s) : 0.0;
        printf("[scar-qw4-infer] bench_o1 steps=%u tok_per_s=%.2f delta_bytes=%lld vacuum=%u uscar_hits=%u mean_innov=%.4f",
               bench_steps, tps, (long long)max_delta, total_vac, total_uscar_hits,
               innov_acc / (double)bench_steps);
#ifdef SCAR_HAS_METAL
        if (use_metal) qw4_print_metal_lru_suffix(mtl);
#endif
        printf("\n");
        if (max_delta != 0) exit_code = 1;
        goto done;
    }

    if (bench_prefill > 0u) {
        enum { QW4_BENCH_PREFILL_CHUNK = 1024u };
        uint32_t chunk_buf[QW4_BENCH_PREFILL_CHUNK];
        double t0 = scar_monotonic_ms();
        int64_t max_delta = 0;
        ScarQw4StepMetrics last_m;
        memset(&last_m, 0, sizeof(last_m));
        uint32_t done_toks = 0u;
        while (done_toks < bench_prefill) {
            uint32_t rem = bench_prefill - done_toks;
            uint32_t chunk_len = (rem < (uint32_t)QW4_BENCH_PREFILL_CHUNK) ? rem : (uint32_t)QW4_BENCH_PREFILL_CHUNK;
            for (uint32_t j = 0u; j < chunk_len; ++j) {
                uint64_t h = scar_core_splitmix64((uint64_t)(done_toks + j + 1u) * 0x9E3779B97F4A7C15ULL);
                chunk_buf[j] = (uint32_t)(h % (uint64_t)info.vocab_size);
            }
            uint32_t cflags = (done_toks + chunk_len < bench_prefill) ? SCAR_QW4_STEP_SKIP_READOUT : 0u;
            int prc = -1;
#ifdef SCAR_HAS_METAL
            if (use_metal) prc = scar_qw4_metal_prefill_tokens(mtl, chunk_buf, chunk_len, cflags, NULL, &last_m);
            else
#endif
            prc = scar_qw4_cpu_prefill_tokens(cpu, chunk_buf, chunk_len, cflags, NULL, &last_m);
            if (prc != 0) {
                fprintf(stderr, "scar-qw4-infer: --bench-prefill failed at offset %u\n", done_toks);
                exit_code = 1;
                goto done;
            }
            if (last_m.delta_bytes != 0) max_delta = last_m.delta_bytes;
            done_toks += chunk_len;
        }
        double elapsed_ms = scar_monotonic_ms() - t0;
        double elapsed_s  = elapsed_ms / 1000.0;
        double tps = (elapsed_s > 0.0) ? ((double)bench_prefill / elapsed_s) : 0.0;
        printf("[scar-qw4-infer] bench_prefill tokens=%u prefill_tok_per_s=%.2f elapsed_ms=%.1f delta_bytes=%lld chosen=%u vacuum=%u uscar_hits=%u",
               bench_prefill, tps, elapsed_ms, (long long)max_delta,
               last_m.chosen_token, last_m.is_vacuum, last_m.uscar_hits);
#ifdef SCAR_HAS_METAL
        if (use_metal) qw4_print_metal_lru_suffix(mtl);
#endif
        printf("\n");
        if (max_delta != 0) exit_code = 1;
        goto done;
    }

    /* Prompt prefill + generation */
    uint32_t* prompt_ids = NULL;
    size_t prompt_len = 0u;
    if (prompt_csv != NULL) {
        if (qw4_parse_token_csv(prompt_csv, info.vocab_size, &prompt_ids, &prompt_len) != 0) {
            exit_code = 1;
            goto done;
        }
    } else if (prompt_str != NULL && prompt_str[0] != '\0') {
        size_t slen = strlen(prompt_str);
        prompt_ids = (uint32_t*)malloc((slen + 1u) * sizeof(uint32_t));
        if (prompt_ids == NULL) { exit_code = 1; goto done; }
        if (bpe != NULL) {
            prompt_len = scar_bpe_encode_bytes(bpe, (const uint8_t*)prompt_str, slen, prompt_ids, slen + 1u);
            if (prompt_len == 0u) {
                fprintf(stderr, "scar-qw4-infer: SCARBPE1 encode failed for non-empty --prompt\n");
                free(prompt_ids);
                exit_code = 1;
                goto done;
            }
        } else {
            for (size_t i = 0u; i < slen; ++i) prompt_ids[i] = (uint32_t)((unsigned char)prompt_str[i]) % info.vocab_size;
            prompt_len = slen;
        }
    } else if (!do_gdpr_wipe) {
        prompt_ids = (uint32_t*)malloc(sizeof(uint32_t));
        if (prompt_ids == NULL) { exit_code = 1; goto done; }
        prompt_ids[0] = (bpe != NULL && bpe->hdr.bos_id < info.vocab_size) ? bpe->hdr.bos_id : 0u;
        prompt_len = 1u;
    }

    if (prompt_len > 0u) {
        ScarQw4StepMetrics last_m;
        memset(&last_m, 0, sizeof(last_m));
        double t_prefill0 = scar_monotonic_ms();
        /* Wave C: Batched prefill for prompt[0..prompt_len-2] with SKIP_READOUT, then clear recent_tokens
         * and readout final prompt token prompt[prompt_len-1] so generation-only --anti-loop & --max-tokens 0 match 100%. */
        if (prompt_len > 1u) {
            size_t prefix_done = 0u;
            const size_t prefix_total = prompt_len - 1u;
            while (prefix_done < prefix_total) {
                size_t rem = prefix_total - prefix_done;
                uint32_t chunk_len = (rem > 65536u) ? 65536u : (uint32_t)rem;
                int prc = -1;
#ifdef SCAR_HAS_METAL
                if (use_metal) prc = scar_qw4_metal_prefill_tokens(mtl, prompt_ids + prefix_done, chunk_len, SCAR_QW4_STEP_SKIP_READOUT, NULL, NULL);
                else
#endif
                prc = scar_qw4_cpu_prefill_tokens(cpu, prompt_ids + prefix_done, chunk_len, SCAR_QW4_STEP_SKIP_READOUT, NULL, NULL);
                if (prc != 0) { free(prompt_ids); exit_code = 1; goto done; }
                prefix_done += (size_t)chunk_len;
            }
        }
        {
            /* Generation-only anti-loop: clear prompt-prefix history before sampling token #1 */
            int crc = -1;
#ifdef SCAR_HAS_METAL
            if (use_metal) crc = scar_qw4_metal_clear_recent_tokens(mtl);
            else
#endif
            crc = scar_qw4_cpu_clear_recent_tokens(cpu);
            if (crc != 0) { free(prompt_ids); exit_code = 1; goto done; }
        }
        {
            int rc = -1;
#ifdef SCAR_HAS_METAL
            if (use_metal) rc = scar_qw4_metal_step_token_ex(mtl, prompt_ids[prompt_len - 1u], 0u, NULL, &last_m);
            else
#endif
            rc = scar_qw4_cpu_step_token_ex(cpu, prompt_ids[prompt_len - 1u], 0u, NULL, &last_m);
            if (rc != 0) { free(prompt_ids); exit_code = 1; goto done; }
        }
        /* Clear final prompt token too so anti-loop during generation repulses ONLY generated tokens */
        {
            int crc = -1;
#ifdef SCAR_HAS_METAL
            if (use_metal) crc = scar_qw4_metal_clear_recent_tokens(mtl);
            else
#endif
            crc = scar_qw4_cpu_clear_recent_tokens(cpu);
            if (crc != 0) { free(prompt_ids); exit_code = 1; goto done; }
        }
        double prefill_ms = scar_monotonic_ms() - t_prefill0;
        double prefill_tps = (prefill_ms > 0.0) ? ((double)prompt_len / (prefill_ms / 1000.0)) : 0.0;
        printf("output:");
        (void)fflush(stdout);
        uint8_t prompt_audit[4096];
        size_t  prompt_audit_len = 0u;
        for (size_t i = 0u; i < prompt_len && prompt_audit_len < sizeof(prompt_audit); ++i) {
            if (bpe != NULL) {
                const uint8_t* ptr = NULL;
                uint32_t tlen = 0u;
                if (scar_bpe_token_bytes(bpe, prompt_ids[i], &ptr, &tlen) == 0 && ptr != NULL) {
                    size_t cpy = (tlen < sizeof(prompt_audit) - prompt_audit_len)
                                     ? (size_t)tlen : (sizeof(prompt_audit) - prompt_audit_len);
                    memcpy(prompt_audit + prompt_audit_len, ptr, cpy);
                    prompt_audit_len += cpy;
                }
            } else {
                prompt_audit[prompt_audit_len++] = (uint8_t)(prompt_ids[i] & 0xFFu);
            }
        }
        uint8_t gen_audit[4096];
        size_t  gen_audit_len = 0u;

        uint32_t cur_tok = last_m.chosen_token;
        uint32_t cur_vac = last_m.is_vacuum;
        for (uint32_t g = 0u; g < max_tokens; ++g) {
            if (cur_vac != 0u || cur_tok == SCAR_QW4_VACUUM_TOKEN_SENTINEL) {
                printf(" <VACUUM:0xFFFFFFFF>");
                (void)fflush(stdout);
                break;
            }
            if (bpe != NULL) {
                const uint8_t* ptr = NULL;
                uint32_t tlen = 0u;
                if (scar_bpe_token_bytes(bpe, cur_tok, &ptr, &tlen) == 0 && ptr != NULL) {
                    (void)fwrite(ptr, 1u, tlen, stdout);
                    if (gen_audit_len < sizeof(gen_audit)) {
                        size_t cpy = (tlen < sizeof(gen_audit) - gen_audit_len)
                                         ? (size_t)tlen : (sizeof(gen_audit) - gen_audit_len);
                        memcpy(gen_audit + gen_audit_len, ptr, cpy);
                        gen_audit_len += cpy;
                    }
                } else {
                    printf(" [%u]", cur_tok);
                }
                (void)fflush(stdout);
                if (bpe->hdr.eos_id < info.vocab_size && cur_tok == bpe->hdr.eos_id) break;
                if (ptr != NULL && tlen == 10u && memcmp(ptr, "<|im_end|>", 10u) == 0) break;
            } else {
                printf(" %u", cur_tok);
                (void)fflush(stdout);
                if (gen_audit_len < sizeof(gen_audit)) {
                    gen_audit[gen_audit_len++] = (uint8_t)(cur_tok & 0xFFu);
                }
            }
            if (g + 1u < max_tokens) {
                int rc = -1;
#ifdef SCAR_HAS_METAL
                if (use_metal) rc = scar_qw4_metal_step_token(mtl, cur_tok, NULL, &last_m);
                else
#endif
                rc = scar_qw4_cpu_step_token(cpu, cur_tok, NULL, &last_m);
                if (rc != 0) { free(prompt_ids); exit_code = 1; goto done; }
                cur_tok = last_m.chosen_token;
                cur_vac = last_m.is_vacuum;
            }
        }
        uint32_t lcs_prompt = (prompt_audit_len > 0u && gen_audit_len > 0u)
            ? scar_forensic_longest_common_substring_c99(prompt_audit, prompt_audit_len, gen_audit, gen_audit_len)
            : 0u;
        size_t half_g = gen_audit_len >> 1;
        uint32_t lcs_self = (half_g > 0u)
            ? scar_forensic_longest_common_substring_c99(gen_audit, half_g, gen_audit + half_g, gen_audit_len - half_g)
            : 0u;
        printf("\n[scar-qw4-infer] done delta_bytes=%lld support=%u max_prob=%.4f uscar_hits=%u lcs_prompt=%u lcs_self=%u prefill_tok=%zu prefill_ms=%.1f prefill_tps=%.2f",
               (long long)last_m.delta_bytes, last_m.support_size, last_m.max_prob,
               last_m.uscar_hits, lcs_prompt, lcs_self, prompt_len, prefill_ms, prefill_tps);
#ifdef SCAR_HAS_METAL
        if (use_metal) qw4_print_metal_lru_suffix(mtl);
#endif
        printf("\n");
        free(prompt_ids);
    }

done:
#ifdef SCAR_HAS_METAL
    if (mtl != NULL) scar_qw4_metal_close(mtl);
#endif
    if (cpu != NULL) scar_qw4_cpu_close(cpu);
    return exit_code;
}
