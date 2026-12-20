/*
 * native/tests/test_scar_lean_native.c
 *
 * Rigorous Verification Suite for Sovereign Python-Free C99 SIMD Scar Lean (8-Stage L1..L8):
 *   Gate 1: scar_lean_default_config + .sfield.scar v9 Lean container (SCAR_SFIELD_FLAG_LEAN_CORE,
 *           omitted redundant organs, reduced byte size, 64B alignment, valid CRC32 + tamper rejection)
 *   Gate 2: Strict SCache O(1) invariance (delta_bytes == 0 across T in {32, 128, 512, 2048}, < 20 KB at d=64, B=1)
 *   Gate 3: T=0 @no_grad pure crystal training (20 steps) reducing loss_total & loss_tsallis_cap,
 *           0 NaN/Inf, max_norm_err < 1e-5, real E8 & 2-bit transitions, 0x00 ooc_mask, & IEEE-754 2^E extremes
 *   Gate 4: Zero Export / Anneal Shock (0.0 drift: ScarLeanCpuTrainer -> scar_lean_cpu_export_v9 -> ScarCpuEngine
 *           produces logit_cos > 0.999999 exact!)
 *   Gate 5: Unrestricted Cayley rank > 8 (base_rank=12, mos_top_k=2, mos_rank=4 -> total_cayley_rank=20)
 *           + .uscar v2 O(1) cartridge integration + Isometric 64 -> 128 Lean expansion (w_fast_err == 0.0, act_err < 1e-5)
 *           + ProperTime SO(2) toggle + Wave-2 / M5 cosine LR / CLI checks.
 *   Gate 6..7: Wave-2 Lean 3D Unified Scar r=5, M=2 O(1)-in-M inline cycle, GoldenSlice Stiefel adjoint,
 *           dual best/final + .best.uscar CLI export & O(1) 12-slot 2-level WY replay.
 */

#if !defined(_POSIX_C_SOURCE) || _POSIX_C_SOURCE < 200809L
#define _POSIX_C_SOURCE 200809L
#endif

#include "scar_test_common.h"
#include "scar_model_layout.h"

#include <float.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

#define CHECK_TRUE SCAR_TEST_CHECK_TRUE

/* ============================================================================
 * Gate 1: scar_lean_default_config & Lean .sfield.scar v9 Container Integrity
 * ============================================================================ */
static int test_gate1_lean_config_and_container(void) {
    ScarEngineConfig cfg_lean, cfg_full;
    scar_lean_default_config(&cfg_lean, 64u);
    scar_default_config(&cfg_full, 64u);

    CHECK_TRUE(cfg_lean.num_cycles == 1u, "num_cycles != 1");
    CHECK_TRUE(cfg_lean.base_rank == 4u && cfg_lean.scar_rank == 4u, "base_rank/scar_rank != 4");
    CHECK_TRUE(cfg_lean.num_mos_experts == 4u && cfg_lean.mos_top_k == 1u && cfg_lean.mos_rank == 4u, "MoS defaults mismatch");
    CHECK_TRUE(cfg_lean.wy_chunk_size == 16u, "wy_chunk_size != 16");
    CHECK_TRUE(cfg_lean.ring_len == 0u && cfg_lean.biorth_slots == 0u && cfg_lean.biorth_buckets == 1u, "SCache lean caps mismatch");
    CHECK_TRUE(cfg_lean.f2_max_patch_bytes == 1u && cfg_lean.f2_coalesce_theta == 0.0f, "F2 1:1 defaults mismatch");
    CHECK_TRUE(cfg_lean.s1_g0_theta == 0.0f && fabsf(cfg_lean.s2_surprise_theta - 0.32f) < 1e-6f, "S1/S2 theta mismatch");
    CHECK_TRUE(fabsf(cfg_lean.vacuum_kappa - 0.18f) < 1e-6f, "vacuum_kappa != 0.18");
    CHECK_TRUE(cfg_lean.vernier_bits == 0u && cfg_lean.fast_scar_rank == 0u, "L8 pure crystal vernier != 0");
    CHECK_TRUE(cfg_lean.lean_mode == 1u && cfg_lean.enable_proper_time_phase == 0u, "lean_mode / proper_time mismatch");

    char p_lean[512], p_full[512];
    int pid = (int)getpid();
    (void)scar_fmt_tmp_path(p_lean, sizeof(p_lean), "test_scar_lean_g1_%d.sfield.scar", pid);
    (void)scar_fmt_tmp_path(p_full, sizeof(p_full), "test_scar_full_g1_%d.sfield.scar", pid);

    const char* seed = "Scar Lean Sovereign Crystal Seed UTF-8 Corpus.\n";
    CHECK_TRUE(scar_build_crystal_model_v9(p_lean, &cfg_lean, (const uint8_t*)seed, strlen(seed)) == 0,
               "scar_build_crystal_model_v9(lean) failed");
    CHECK_TRUE(scar_build_crystal_model_v9(p_full, &cfg_full, (const uint8_t*)seed, strlen(seed)) == 0,
               "scar_build_crystal_model_v9(full) failed");

    ScarMmapView mv_lean, mv_full;
    CHECK_TRUE(scar_mmap_open(p_lean, 0, &mv_lean) == 0, "mmap lean failed");
    CHECK_TRUE(scar_mmap_open(p_full, 0, &mv_full) == 0, "mmap full failed");
    CHECK_TRUE(mv_lean.byte_len < mv_full.byte_len, "Lean v9 container not smaller than Full container");

    const uint8_t* base = (const uint8_t*)mv_lean.base_ptr;
    ScarFieldHeaderV9 hdr;
    memcpy(&hdr, base, sizeof(hdr));
    CHECK_TRUE(memcmp(hdr.magic, SCAR_SFIELD_MAGIC_V10, 8u) == 0 && hdr.version == SCAR_SFIELD_VERSION_V10, "Invalid SCARFD10 header");
    uint32_t exp_flags = SCAR_SFIELD_FLAG_CRYSTAL_ONLY | SCAR_SFIELD_FLAG_HAS_MOS | SCAR_SFIELD_FLAG_LEAN_CORE;
    CHECK_TRUE(hdr.flags == exp_flags, "Lean hdr.flags mismatch");
    CHECK_TRUE(scar_crc32_compute(&hdr, offsetof(ScarFieldHeaderV9, hdr_crc32), 0u) == hdr.hdr_crc32, "hdr_crc32 mismatch");
    CHECK_TRUE(scar_crc32_compute(base + 64u, mv_lean.byte_len - 64u, 0u) == hdr.payload_crc32, "payload_crc32 mismatch");

    const ScarTensorDescV9* ds = (const ScarTensorDescV9*)(const void*)(base + hdr.desc_offset);
    for (uint32_t i = 0u; i < hdr.num_descriptors; ++i) {
        CHECK_TRUE((ds[i].byte_offset & 63ULL) == 0ULL, "Descriptor not 64B-aligned");
        uint32_t tcrc = scar_crc32_compute(base + ds[i].byte_offset, (size_t)ds[i].byte_len, 0u);
        CHECK_TRUE(tcrc == ds[i].tensor_crc32, "Descriptor tensor_crc32 mismatch");
    }

    /* Verify GOLDEN_U_LANG is MANDATORY in Lean, while redundant organs & default 3D are omitted */
    CHECK_TRUE(!scar_test_v9_has_lid(ds, hdr.num_descriptors, SCAR_LID_VALUE_POLE), "VALUE_POLE present in Lean");
    CHECK_TRUE(scar_test_v9_has_lid(ds, hdr.num_descriptors, SCAR_LID_GOLDEN_U_LANG), "Mandatory GOLDEN_U_LANG missing in Lean!");
    CHECK_TRUE(!scar_test_v9_has_lid(ds, hdr.num_descriptors, SCAR_LID_BEHRENS_SCHARF), "BEHRENS_SCHARF present in Lean");
    CHECK_TRUE(!scar_test_v9_has_lid(ds, hdr.num_descriptors, SCAR_LID_POINT3D_POLES), "POINT3D_POLES present in default Lean");
    CHECK_TRUE(!scar_test_v9_has_lid(ds, hdr.num_descriptors, SCAR_LID_TRI_COMPASS_E8), "TRI_COMPASS_E8 present in Lean");
    CHECK_TRUE(!scar_test_v9_has_lid(ds, hdr.num_descriptors, SCAR_LID_POINT3D_VEL_E8), "POINT3D_VEL_E8 present in default Lean");
    CHECK_TRUE(!scar_test_v9_has_lid(ds, hdr.num_descriptors, (uint16_t)SCAR_LID_MIX_W_E8(0)), "MIX_W_E8 present in Lean");
    CHECK_TRUE(!scar_test_v9_has_lid(ds, hdr.num_descriptors, (uint16_t)SCAR_LID_MIX_F_E8(0)), "MIX_F_E8 present in Lean");

    /* Verify U_lang @ U_lang^T == I_8 (< 1e-6) */
    for (uint32_t i = 0u; i < hdr.num_descriptors; ++i) {
        if (ds[i].layer_id == SCAR_LID_GOLDEN_U_LANG) {
            const float* gu = (const float*)(const void*)(base + ds[i].byte_offset);
            for (int a = 0; a < 8; ++a) {
                for (int b = 0; b < 8; ++b) {
                    float dp = 0.0f;
                    for (uint32_t d = 0u; d < hdr.d_world; ++d) dp += gu[a * hdr.d_world + d] * gu[b * hdr.d_world + d];
                    float target = (a == b) ? 1.0f : 0.0f;
                    CHECK_TRUE(fabsf(dp - target) < 1e-5f, "GOLDEN_U_LANG rows not orthonormal");
                }
            }
        }
    }

    /* Verify HEAD_SCALARS tier_mix == {1, 0, 0} and bus_caps == (0, 0) */
    int found_hs = 0;
    for (uint32_t i = 0u; i < hdr.num_descriptors; ++i) {
        if (ds[i].layer_id == SCAR_LID_HEAD_SCALARS) {
            uint32_t rl = 99u, bs = 99u;
            scar_unpack_sfield_bus_caps(ds[i].rank, hdr.flags, &rl, &bs);
            CHECK_TRUE(rl == 0u && bs == 0u, "Unpacked bus_caps != (0, 0)");
            const float* hs = (const float*)(const void*)(base + ds[i].byte_offset);
            CHECK_TRUE(hs[SCAR_HS_TIER_WY] == 1.0f && hs[SCAR_HS_TIER_RING] == 0.0f && hs[SCAR_HS_TIER_BIORTH] == 0.0f, "Lean tier_mix != {1, 0, 0}");
            found_hs = 1;
        }
    }
    CHECK_TRUE(found_hs == 1, "HEAD_SCALARS descriptor missing in Lean container");

    size_t lean_len = mv_lean.byte_len;
    size_t full_len = mv_full.byte_len;
    scar_mmap_close(&mv_lean);
    scar_mmap_close(&mv_full);

    /* Tamper payload byte -> verify scar_cpu_engine_load_mmap rejects corrupted container */
    {
        ScarMmapView tmv;
        CHECK_TRUE(scar_mmap_open(p_full, 1, &tmv) == 0, "tamper open failed");
        ((uint8_t*)tmv.base_ptr)[tmv.byte_len - 32u] ^= 0x5Au;
        scar_mmap_close(&tmv);
        ScarCpuEngine* bad_eng = NULL;
        CHECK_TRUE(scar_cpu_engine_load_mmap(p_full, NULL, &bad_eng) != 0 && bad_eng == NULL,
                   "Failed to reject corrupted SCARFDv9 payload_crc32");
    }

    unlink(p_lean);
    unlink(p_full);
    printf("[PASS] Gate 1: Lean SCARFDv9 container verified (%zu B vs Full %zu B, flags=0x%02X, CRC32 OK)\n",
           lean_len, full_len, exp_flags);
    return 0;
}

/* ============================================================================
 * Gate 2: Strict SCache O(1) Invariance (delta_bytes == 0, < 20 KB at d=64, B=1)
 * ============================================================================ */
static int test_gate2_scache_o1_invariance(void) {
    char p_lean[512];
    (void)scar_fmt_tmp_path(p_lean, sizeof(p_lean), "test_scar_lean_g2_%d.sfield.scar", (int)getpid());

    ScarEngineConfig cfg;
    scar_lean_default_config(&cfg, 64u);
    CHECK_TRUE(scar_build_crystal_model_v9(p_lean, &cfg, NULL, 0u) == 0, "build lean g2 failed");

    ScarCpuEngine* eng = NULL;
    CHECK_TRUE(scar_cpu_engine_load_mmap(p_lean, NULL, &eng) == 0 && eng != NULL, "load lean g2 failed");

    ScarBusStateO1 st;
    CHECK_TRUE(scar_cpu_bus_state_init(eng, 1u, &st) == 0, "bus_state_init failed");
    const size_t base_bytes = st.total_allocated_bytes;
    void* const base_arena  = st.arena_ptr;

    CHECK_TRUE(base_bytes > 0u && base_bytes < 20480u, "Lean SCache footprint >= 20 KB at d=64, B=1");
    CHECK_TRUE(st.ring_keys == NULL && st.biorth_keys == NULL && st.h_origin == NULL, "Disabled tiers not NULL");

    const uint32_t horizons[4] = {32u, 128u, 512u, 2048u};
    for (int h = 0; h < 4; ++h) {
        uint32_t T = horizons[h];
        uint8_t* seq  = (uint8_t*)malloc(T);
        float* logits = (float*)malloc((size_t)T * 256u * sizeof(float));
        float* probs  = (float*)malloc((size_t)T * 256u * sizeof(float));
        uint8_t* acts = (uint8_t*)malloc(T);
        for (uint32_t t = 0u; t < T; ++t) {
            seq[t] = (uint8_t)(32u + ((t * 13u + 7u) % 90u));
        }
        uint32_t np = 0u;
        CHECK_TRUE(scar_cpu_forward_sequence(eng, &st, seq, 1u, T, logits, probs, acts, &np) == 0,
                   "scar_cpu_forward_sequence failed");
        CHECK_TRUE(np == T, "1:1 pulse count mismatch in Lean default");
        CHECK_TRUE(st.total_allocated_bytes == base_bytes && st.arena_ptr == base_arena,
                   "SCache O(1) delta_bytes != 0 violation!");
        for (uint32_t i = 0u; i < T * 256u; ++i) {
            CHECK_TRUE(scar_isfinite_f32(logits[i]) && scar_isfinite_f32(probs[i]), "Non-finite logit/prob");
        }
        free(seq); free(logits); free(probs); free(acts);
    }

    /* Verify PointScarFlow 3D gracefully declines (-1) and Ghost-Jump succeeds with 0 state mutation on Lean */
    {
        float zw[64] = {1.0f}, xyz[16 * 3];
        CHECK_TRUE(scar_cpu_point_flow_3d_infer(eng, zw, 16u, 4u, xyz) != 0,
                   "3D flow should return non-zero when 3D descriptors are omitted");

        VirtualGhostJumpDelta gj;
        CHECK_TRUE(scar_ghost_jump_init(&gj, 3u, 2u, 64u) == 0, "ghost_jump_init failed");
        uint32_t crc0 = scar_crc32_compute(st.arena_ptr, st.total_allocated_bytes, 0u);
        const uint8_t pref[6] = {'S', 'c', 'a', 'r', '!', '!'};
        uint8_t best_br[2]; float br_sc[3];
        CHECK_TRUE(scar_cpu_speculative_ghost_jump(eng, &st, &gj, pref, 6u, 1.5f, best_br, br_sc) == 0,
                   "Ghost-Jump on Lean model failed");
        uint32_t crc1 = scar_crc32_compute(st.arena_ptr, st.total_allocated_bytes, 0u);
        CHECK_TRUE(crc0 == crc1, "Ghost-Jump mutated Lean ScarBusStateO1!");
        scar_ghost_jump_free(&gj);
    }

    scar_cpu_bus_state_free(&st);
    scar_cpu_engine_free(eng);
    unlink(p_lean);
    printf("[PASS] Gate 2: SCache O(1) strictly invariant (%zu B < 20 KB, delta_bytes == 0 across T=32..2048)\n",
           base_bytes);
    return 0;
}

/* ============================================================================
 * Gate 3 & Gate 4: T=0 @no_grad Training (20 Steps) + 0.0-Drift SCARFDv9 Export
 *                  + IEEE-754 2^E Adversarial Extremes
 * ============================================================================ */
static int test_gate3_and_gate4_training_and_zero_drift_export(void) {
    /* Adversarial IEEE-754 2^E normalization & backward check (+-FLT_MAX, 1e20, 1e-42, +-0.0, NaN) */
    {
        float x_ext[64], u_ext[64], dy_ext[64], dx_ext[64];
        memset(x_ext, 0, sizeof(x_ext));
        memset(dy_ext, 0, sizeof(dy_ext));
        x_ext[0] = 1e20f; x_ext[1] = -1e20f; x_ext[2] = -0.0f; x_ext[3] = scar_bits_to_f32(SCAR_IEEE_F32_QNAN_BITS);
        dy_ext[0] = 1e18f; dy_ext[1] = 2e18f;
        scar_unit_row_2e_f32(x_ext, u_ext, 64, SCAR_UNIT_NORM_EPS_F32);
        scar_unit_row_bwd_2e_f32(x_ext, u_ext, dy_ext, dx_ext, 64, SCAR_UNIT_NORM_EPS_F32);
        CHECK_TRUE(fabsf(sqrtf(u_ext[0] * u_ext[0] + u_ext[1] * u_ext[1]) - 1.0f) < 1e-5f, "1e20 unit_2e failed");
        for (int i = 0; i < 64; ++i) {
            CHECK_TRUE(scar_isfinite_f32(u_ext[i]) && scar_isfinite_f32(dx_ext[i]), "1e20/NaN bwd_2e non-finite");
        }

        memset(x_ext, 0, sizeof(x_ext));
        x_ext[0] = 1.4e-42f; x_ext[1] = -1.4e-42f; /* deep subnormal */
        scar_unit_row_2e_f32(x_ext, u_ext, 64, SCAR_UNIT_NORM_EPS_F32);
        CHECK_TRUE(fabsf(sqrtf(u_ext[0] * u_ext[0] + u_ext[1] * u_ext[1]) - 1.0f) < 1e-4f, "subnormal 1e-42 unit_2e failed");

        memset(x_ext, 0, sizeof(x_ext));
        x_ext[0] = 0.5f * FLT_MAX; x_ext[1] = -0.5f * FLT_MAX;
        scar_unit_row_2e_f32(x_ext, u_ext, 64, SCAR_UNIT_NORM_EPS_F32);
        CHECK_TRUE(fabsf(sqrtf(u_ext[0] * u_ext[0] + u_ext[1] * u_ext[1]) - 1.0f) < 1e-5f, "FLT_MAX unit_2e failed");
    }

    ScarEngineConfig cfg;
    scar_lean_default_config(&cfg, 64u);
    const char* pattern = "ScarLean::GossetE8->SCacheO1->CayleyWoodbury->Tsallis15!\n";
    size_t pat_len = strlen(pattern);

    ScarLeanCpuTrainer* tr = NULL;
    CHECK_TRUE(scar_lean_cpu_init_from_t0(&cfg, (const uint8_t*)pattern, pat_len, NULL, &tr) == 0 && tr != NULL,
               "scar_lean_cpu_init_from_t0 failed");

    const uint32_t B = 4u, T = 64u;
    ScarBusStateO1 st;
    CHECK_TRUE(scar_lean_cpu_bus_state_init(tr, B, &st) == 0, "scar_lean_cpu_bus_state_init failed");
    const size_t base_scache = st.total_allocated_bytes;

    uint8_t batch[4 * 64];
    uint8_t ooc_mask[4 * 64];
    memset(ooc_mask, 0, sizeof(ooc_mask));
    for (uint32_t b = 0u; b < B; ++b) {
        for (uint32_t t = 0u; t < T; ++t) {
            batch[b * T + t] = (uint8_t)pattern[(b * 11u + t) % pat_len];
        }
    }
    /* Include 2 out-of-cone 0x00 supervision positions in batch row 3 */
    ooc_mask[3 * T + 60] = 1u;
    ooc_mask[3 * T + 61] = 1u;

    ScarLeanStepMetrics m_first, m_last;
    memset(&m_first, 0, sizeof(m_first));
    memset(&m_last, 0, sizeof(m_last));
    uint32_t tot_e8_jumps = 0u;
    uint32_t tot_tern_flips = 0u;
    float worst_norm_err = 0.0f;

    for (int step = 0; step < 20; ++step) {
        /* Reset transient recurrent state per epoch on fixed pattern so loss measures true model learning */
        memset(st.arena_ptr, 0, st.total_allocated_bytes);

        ScarLeanStepMetrics m;
        CHECK_TRUE(scar_lean_cpu_train_step_no_grad(tr, &st, batch, ooc_mask, B, T, 0.10f, 0.10f, &m) == 0,
                   "scar_lean_cpu_train_step_no_grad failed");
        CHECK_TRUE(m.nan_inf_count == 0u && scar_isfinite_f32(m.loss_total) && scar_isfinite_f32(m.grad_norm),
                   "NaN/Inf encountered during @no_grad training");
        CHECK_TRUE(m.max_norm_err < 1e-5f, "Symplectic / sphere max_norm_err >= 1e-5");
        CHECK_TRUE(m.scache_state_bytes == base_scache && st.total_allocated_bytes == base_scache,
                   "SCache O(1) mutated size during training");

        if (step == 0) m_first = m;
        m_last = m;
        tot_e8_jumps   += m.e8_cell_transitions;
        tot_tern_flips += m.ternary_flips;
        if (m.max_norm_err > worst_norm_err) worst_norm_err = m.max_norm_err;
    }

    CHECK_TRUE(m_last.loss_total < m_first.loss_total * 0.80f, "loss_total did not decrease significantly over 20 steps");
    CHECK_TRUE(m_last.loss_tsallis_cap < m_first.loss_tsallis_cap * 0.80f, "loss_tsallis_cap did not decrease significantly");
    CHECK_TRUE(tot_e8_jumps > 0u, "Zero Gosset E8 Voronoi cell transitions over 20 steps");
    CHECK_TRUE(tot_tern_flips > 0u, "Zero 2-bit ternary scar flips over 20 steps");

    printf("[PASS] Gate 3: 20-step @no_grad pure crystal training: loss_total %.4f -> %.4f | tsallis_cap %.4f -> %.4f | e8_jumps=%u | tern_flips=%u | max_norm_err=%.2e\n",
           m_first.loss_total, m_last.loss_total, m_first.loss_tsallis_cap, m_last.loss_tsallis_cap,
           tot_e8_jumps, tot_tern_flips, worst_norm_err);

    /* Gate 4: Export .sfield.scar v9 and verify ZERO drift (logit_cos > 0.999999 exact!) */
    char p_exp[512];
    (void)scar_fmt_tmp_path(p_exp, sizeof(p_exp), "test_scar_lean_g4_%d.sfield.scar", (int)getpid());
    CHECK_TRUE(scar_lean_cpu_export_v9(tr, p_exp) == 0, "scar_lean_cpu_export_v9 failed");

    ScarCpuEngine* eng_reloaded = NULL;
    CHECK_TRUE(scar_cpu_engine_load_mmap(p_exp, NULL, &eng_reloaded) == 0 && eng_reloaded != NULL,
               "Failed reloading exported Lean SCARFDv9");

    ScarBusStateO1 st_live, st_reload;
    CHECK_TRUE(scar_lean_cpu_bus_state_init(tr, B, &st_live) == 0 &&
               scar_cpu_bus_state_init(eng_reloaded, B, &st_reload) == 0,
               "Gate 4 bus state init failed");

    float* log_live   = (float*)malloc((size_t)B * T * 256u * sizeof(float));
    float* log_reload = (float*)malloc((size_t)B * T * 256u * sizeof(float));
    uint8_t* act_live   = (uint8_t*)malloc((size_t)B * T);
    uint8_t* act_reload = (uint8_t*)malloc((size_t)B * T);

    CHECK_TRUE(scar_lean_cpu_forward_sequence(tr, &st_live, batch, B, T, log_live, NULL, act_live, NULL) == 0,
               "live trainer forward failed");
    CHECK_TRUE(scar_cpu_forward_sequence(eng_reloaded, &st_reload, batch, B, T, log_reload, NULL, act_reload, NULL) == 0,
               "reloaded engine forward failed");

    float cos_drift = scar_test_cos_f32(log_live, log_reload, (size_t)B * T * 256u);
    float max_logit_diff = 0.0f;
    for (size_t i = 0u; i < (size_t)B * T * 256u; ++i) {
        max_logit_diff = scar_test_fmax_nan_prop_f32(max_logit_diff, fabsf(log_live[i] - log_reload[i]));
    }
    CHECK_TRUE(scar_isfinite_f32(cos_drift) && cos_drift > 0.999999f &&
               scar_isfinite_f32(max_logit_diff) && max_logit_diff < 1e-6f,
               "Export anneal drift != 0.0!");
    CHECK_TRUE(memcmp(act_live, act_reload, (size_t)B * T) == 0, "Exported actions mismatch");

    printf("[PASS] Gate 4: Zero Export Drift verified (logit_cos = %.7f, max_abs_diff = %.2e)\n",
           cos_drift, max_logit_diff);

    free(log_live); free(log_reload); free(act_live); free(act_reload);
    scar_cpu_bus_state_free(&st_live);
    scar_cpu_bus_state_free(&st_reload);
    scar_cpu_bus_state_free(&st);
    scar_cpu_engine_free(eng_reloaded);
    scar_lean_cpu_free(tr);
    unlink(p_exp);
    return 0;
}

/* ============================================================================
 * Gate 5: Unrestricted Rank 20 (> 8) + .uscar v2 + Isometric 64->128 + ProperTime Toggle
 * ============================================================================ */
static int test_gate5_high_rank_uscar_isometric_and_proper_time(void) {
    int pid = (int)getpid();
    char p_uscar[512], p_lean64[512], p_lean128[512], p_pt0[512], p_pt1[512];
    (void)scar_fmt_tmp_path(p_uscar, sizeof(p_uscar), "test_scar_lean_g5_%d.uscar",       pid);
    (void)scar_fmt_tmp_path(p_lean64, sizeof(p_lean64), "test_scar_lean_g5_64_%d.sfield.scar", pid);
    (void)scar_fmt_tmp_path(p_lean128, sizeof(p_lean128), "test_scar_lean_g5_128_%d.sfield.scar", pid);
    (void)scar_fmt_tmp_path(p_pt0, sizeof(p_pt0), "test_scar_lean_pt0_%d.sfield.scar", pid);
    (void)scar_fmt_tmp_path(p_pt1, sizeof(p_pt1), "test_scar_lean_pt1_%d.sfield.scar", pid);

    /* 5a. Build & mint a real .uscar v2 O(1) cartridge */
    CHECK_TRUE(uscar_v2_create_file(p_uscar, 64u, 64u, 8u, 8u, 4u) == 0, "uscar_v2_create_file failed");
    {
        ScarMmapView umv;
        CHECK_TRUE(scar_mmap_open(p_uscar, 1, &umv) == 0, "uscar mmap open failed");
        float q_obs[8 * 64], y_obs[8 * 64];
        scar_build_harmonic_unit_frame_f32(q_obs, 8, 64, 31337ULL);
        scar_build_harmonic_unit_frame_f32(y_obs, 8, 64, 73313ULL);
        /* Ensure high alignment across observations so pole cone kappa=-0.10 captures runtime queries */
        for (int i = 1; i < 8; ++i) {
            for (int d = 0; d < 64; ++d) q_obs[i * 64 + d] = 0.90f * q_obs[d] + 0.10f * q_obs[i * 64 + d];
            scar_unit_row_2e_f32(q_obs + i * 64, q_obs + i * 64, 64, SCAR_UNIT_NORM_EPS_F32);
        }
        CHECK_TRUE(uscar_v2_mint_rrr_cartridge(&umv, 0xCAFEBABE1234ULL, q_obs, y_obs, 8, 4u, 1e-3f, -0.50f) == 0,
                   "uscar_v2_mint_rrr_cartridge failed");
        scar_mmap_close(&umv);
    }

    /* 5b. Unlock beyond Python prototype ceiling: base_rank=12, mos_top_k=2, mos_rank=4 -> total_cayley_rank=20 > 8! */
    ScarEngineConfig cfg20;
    scar_lean_default_config(&cfg20, 64u);
    cfg20.base_rank       = 12u;
    cfg20.mos_top_k       = 2u;
    cfg20.mos_rank        = 4u;
    cfg20.num_mos_experts = 6u;

    const char* seed = "Unrestricted Rank-20 Schur+Strang Cayley + USCARv2 + Isometric 64->128.\n";
    ScarLeanCpuTrainer* tr20 = NULL;
    CHECK_TRUE(scar_lean_cpu_init_from_t0(&cfg20, (const uint8_t*)seed, strlen(seed), p_uscar, &tr20) == 0 && tr20 != NULL,
               "init_from_t0(rank=20 + uscar) failed");

    ScarBusStateO1 st20;
    CHECK_TRUE(scar_lean_cpu_bus_state_init(tr20, 2u, &st20) == 0, "bus_state_init(rank=20) failed");

    uint8_t b_seq[2 * 32];
    for (int i = 0; i < 64; ++i) b_seq[i] = (uint8_t)seed[(size_t)i % strlen(seed)];

    ScarLeanStepMetrics m20_first, m20_last;
    memset(&m20_first, 0, sizeof(m20_first));
    memset(&m20_last, 0, sizeof(m20_last));
    for (int s = 0; s < 10; ++s) {
        memset(st20.arena_ptr, 0, st20.total_allocated_bytes);
        ScarLeanStepMetrics m20;
        CHECK_TRUE(scar_lean_cpu_train_step_no_grad(tr20, &st20, b_seq, NULL, 2u, 32u, 0.08f, 0.08f, &m20) == 0,
                   "train_step(rank=20) failed");
        CHECK_TRUE(m20.nan_inf_count == 0u && m20.max_norm_err < 1e-5f,
                   "Rank-20 Strang+Schur symplectic norm/inversion error >= 1e-5");
        if (s == 0) m20_first = m20;
        m20_last = m20;
    }
    CHECK_TRUE(m20_last.loss_total < m20_first.loss_total * 0.92f,
               "BUG-14 Rank-20 (>16) 10-step loss_total did not descend cleanly");

    /* V6-HOST-03: Non-finite / negative LRs rejected & lr=(0,0) leaves weights 100% frozen even with warm momentum! */
    {
        CHECK_TRUE(scar_lean_cpu_train_step_no_grad(tr20, &st20, b_seq, NULL, 2u, 32u, (float)NAN, 0.08f, NULL) != 0 &&
                   scar_lean_cpu_train_step_no_grad(tr20, &st20, b_seq, NULL, 2u, 32u, 0.08f, (float)INFINITY, NULL) != 0 &&
                   scar_lean_cpu_train_step_no_grad(tr20, &st20, b_seq, NULL, 2u, 32u, -0.01f, 0.08f, NULL) != 0,
                   "V6-HOST-03 failed to reject NaN/Inf/negative LR!");
        ScarBusStateO1 s_pre, s_post;
        CHECK_TRUE(scar_lean_cpu_bus_state_init(tr20, 1u, &s_pre) == 0 &&
                   scar_lean_cpu_bus_state_init(tr20, 1u, &s_post) == 0,
                   "V6-HOST-03 bus init failed");
        float l_pre[32 * 256], l_post[32 * 256];
        CHECK_TRUE(scar_lean_cpu_forward_sequence(tr20, &s_pre, b_seq, 1u, 32u, l_pre, NULL, NULL, NULL) == 0,
                   "V6-HOST-03 pre forward failed");
        memset(st20.arena_ptr, 0, st20.total_allocated_bytes);
        ScarLeanStepMetrics m_z;
        CHECK_TRUE(scar_lean_cpu_train_step_no_grad(tr20, &st20, b_seq, NULL, 2u, 32u, 0.0f, 0.0f, &m_z) == 0 &&
                   m_z.e8_cell_transitions == 0u && m_z.ternary_flips == 0u,
                   "V6-HOST-03 lr=(0,0) mutated E8 or ternary weights via residual momentum!");
        CHECK_TRUE(scar_lean_cpu_forward_sequence(tr20, &s_post, b_seq, 1u, 32u, l_post, NULL, NULL, NULL) == 0,
                   "V6-HOST-03 post forward failed");
        CHECK_TRUE(scar_test_all_finite_f32(l_pre, 32u * 256u) &&
                   memcmp(l_pre, l_post, sizeof(l_pre)) == 0,
                   "V6-HOST-03 lr=(0,0) drifted forward logits!");
        scar_cpu_bus_state_free(&s_pre);
        scar_cpu_bus_state_free(&s_post);
    }

    CHECK_TRUE(scar_lean_cpu_export_v9(tr20, p_lean64) == 0, "export rank-20 lean64 failed");

    /* Verify .uscar v2 cartridge actively modulates reloaded engine logits (and 0.0-drift vs trainer!) */
    {
        ScarCpuEngine *eng_with_u = NULL, *eng_no_u = NULL;
        CHECK_TRUE(scar_cpu_engine_load_mmap(p_lean64, p_uscar, &eng_with_u) == 0, "load with uscar failed");
        CHECK_TRUE(scar_cpu_engine_load_mmap(p_lean64, NULL,    &eng_no_u)   == 0, "load without uscar failed");

        ScarBusStateO1 s_tr, s_wu, s_nu;
        CHECK_TRUE(scar_lean_cpu_bus_state_init(tr20, 1u, &s_tr) == 0 &&
                   scar_cpu_bus_state_init(eng_with_u, 1u, &s_wu) == 0 &&
                   scar_cpu_bus_state_init(eng_no_u,   1u, &s_nu) == 0,
                   "USCARv2 bus init failed");

        float l_tr[32 * 256], l_wu[32 * 256], l_nu[32 * 256];
        CHECK_TRUE(scar_lean_cpu_forward_sequence(tr20, &s_tr, b_seq, 1u, 32u, l_tr, NULL, NULL, NULL) == 0 &&
                   scar_cpu_forward_sequence(eng_with_u, &s_wu, b_seq, 1u, 32u, l_wu, NULL, NULL, NULL) == 0 &&
                   scar_cpu_forward_sequence(eng_no_u,   &s_nu, b_seq, 1u, 32u, l_nu, NULL, NULL, NULL) == 0,
                   "USCARv2 forward failed");

        CHECK_TRUE(scar_test_cos_f32(l_tr, l_wu, 32u * 256u) > 0.999999f, "Rank-20 + USCARv2 export parity failed");
        float uscar_delta = 0.0f;
        for (int i = 0; i < 32 * 256; ++i) {
            float d = fabsf(l_wu[i] - l_nu[i]);
            if (d > uscar_delta) uscar_delta = d;
        }
        CHECK_TRUE(uscar_delta > 1e-4f, "USCARv2 cartridge had zero effect on Lean forward");

        scar_cpu_bus_state_free(&s_tr);
        scar_cpu_bus_state_free(&s_wu);
        scar_cpu_bus_state_free(&s_nu);
        scar_cpu_engine_free(eng_with_u);
        scar_cpu_engine_free(eng_no_u);
    }

    /* 5c. Isometric Geodesic Expansion 64 -> 128 of trained Scar Lean model (w_fast_err == 0.0, act_err < 1e-5!) */
    CHECK_TRUE(scar_expand_model_v9_isometric(p_lean64, p_lean128, 128u, 128u, 128u, 128u, 2u) == 0,
               "scar_expand_model_v9_isometric(64 -> 128) failed");

    {
        ScarMmapView mv128;
        CHECK_TRUE(scar_mmap_open(p_lean128, 0, &mv128) == 0, "mmap lean128 failed");
        ScarFieldHeaderV9 h128;
        memcpy(&h128, mv128.base_ptr, sizeof(h128));
        CHECK_TRUE((h128.flags & SCAR_SFIELD_FLAG_LEAN_CORE) != 0u, "Expanded model lost SCAR_SFIELD_FLAG_LEAN_CORE");
        const ScarTensorDescV9* ds128 = (const ScarTensorDescV9*)((const uint8_t*)mv128.base_ptr + h128.desc_offset);
        CHECK_TRUE(!scar_test_v9_has_lid(ds128, h128.num_descriptors, SCAR_LID_TRI_COMPASS_E8), "Expanded Lean added TRI_COMPASS");
        CHECK_TRUE(!scar_test_v9_has_lid(ds128, h128.num_descriptors, (uint16_t)SCAR_LID_MIX_W_E8(0)), "Expanded Lean added MIX_W");
        scar_mmap_close(&mv128);

        ScarCpuEngine *eng64 = NULL, *eng128 = NULL;
        CHECK_TRUE(scar_cpu_engine_load_mmap(p_lean64,  NULL, &eng64)  == 0, "load lean64 failed");
        CHECK_TRUE(scar_cpu_engine_load_mmap(p_lean128, NULL, &eng128) == 0, "load lean128 failed");

        ScarBusStateO1 st64, st128;
        CHECK_TRUE(scar_cpu_bus_state_init(eng64,  1u, &st64) == 0 &&
                   scar_cpu_bus_state_init(eng128, 1u, &st128) == 0,
                   "Isometric 64->128 bus init failed");

        float l64[32 * 256], l128[32 * 256];
        uint32_t np64 = 0u, np128 = 0u;
        CHECK_TRUE(scar_cpu_forward_sequence(eng64,  &st64,  b_seq, 1u, 32u, l64,  NULL, NULL, &np64)  == 0, "fwd64 failed");
        CHECK_TRUE(scar_cpu_forward_sequence(eng128, &st128, b_seq, 1u, 32u, l128, NULL, NULL, &np128) == 0, "fwd128 failed");
        CHECK_TRUE(np64 == np128, "Expanded pulse count mismatch");

        /* Check exact 0.0f zero-bleed in padded subspaces & < 1e-6f isometric fidelity in active block */
        float w_fast_err = 0.0f;
        float w_pad_err  = 0.0f;
        const uint32_t G = 4u;
        for (uint32_t g = 0u; g < G; ++g) {
            const float* w64  = st64.w_fast  + (size_t)g * 16u * 64u;
            const float* w128 = st128.w_fast + (size_t)g * 32u * 128u;
            for (uint32_t s = 0u; s < 32u; ++s) {
                for (uint32_t k = 0u; k < 128u; ++k) {
                    if (s < 16u && k < 64u) {
                        float diff = fabsf(w128[s * 128u + k] - w64[s * 64u + k]);
                        w_fast_err = scar_test_fmax_nan_prop_f32(w_fast_err, diff);
                    } else {
                        float pd = fabsf(w128[s * 128u + k]);
                        w_pad_err = scar_test_fmax_nan_prop_f32(w_pad_err, pd);
                    }
                }
            }
        }

        float max_l_abs = 1.0f;
        float max_l_err = 0.0f;
        for (int i = 0; i < 32 * 256; ++i) {
            max_l_abs = scar_test_fmax_nan_prop_f32(max_l_abs, fabsf(l64[i]));
            float df_i = fabsf(l128[i] - l64[i]);
            max_l_err = scar_test_fmax_nan_prop_f32(max_l_err, df_i);
        }
        float act_err = max_l_err / max_l_abs;
        float cos_iso = scar_test_cos_f32(l64, l128, 32u * 256u);

        CHECK_TRUE(w_pad_err == 0.0f && w_fast_err < 1e-6f, "Isometric Lean 64->128 w_fast_err >= 1e-6 or pad != 0!");
        CHECK_TRUE(act_err < 1e-5f && cos_iso > 0.999999f, "Isometric Lean 64->128 act_err >= 1e-5!");

        printf("       -> Isometric Lean 64->128 (rank=20): w_fast_err=%.2e, pad_err=%.1e, act_err=%.2e, logit_cos=%.7f\n",
               w_fast_err, w_pad_err, act_err, cos_iso);

        scar_cpu_bus_state_free(&st64);
        scar_cpu_bus_state_free(&st128);
        scar_cpu_engine_free(eng64);
        scar_cpu_engine_free(eng128);
    }

    /* 5d. Toggle enable_proper_time_phase = 0 vs 1 (both train & export with 0.0 drift, distinct SO(2) dynamics!) */
    {
        ScarEngineConfig c0, c1;
        scar_lean_default_config(&c0, 64u); c0.enable_proper_time_phase = 0u;
        scar_lean_default_config(&c1, 64u); c1.enable_proper_time_phase = 1u;

        ScarLeanCpuTrainer *t0 = NULL, *t1 = NULL;
        CHECK_TRUE(scar_lean_cpu_init_from_t0(&c0, (const uint8_t*)seed, strlen(seed), NULL, &t0) == 0, "init pt0 failed");
        CHECK_TRUE(scar_lean_cpu_init_from_t0(&c1, (const uint8_t*)seed, strlen(seed), NULL, &t1) == 0, "init pt1 failed");

        ScarBusStateO1 s0, s1;
        CHECK_TRUE(scar_lean_cpu_bus_state_init(t0, 2u, &s0) == 0 &&
                   scar_lean_cpu_bus_state_init(t1, 2u, &s1) == 0,
                   "ProperTime bus init failed");

        ScarLeanStepMetrics m0, m1;
        CHECK_TRUE(scar_lean_cpu_train_step_no_grad(t0, &s0, b_seq, NULL, 2u, 32u, 0.0f, 0.0f, &m0) == 0, "step pt0 failed");
        CHECK_TRUE(scar_lean_cpu_train_step_no_grad(t1, &s1, b_seq, NULL, 2u, 32u, 0.0f, 0.0f, &m1) == 0, "step pt1 failed");
        /* Even with ProperTime SO(2) ON, -ang inverse in L6 must recover pre-phase hf_p to < 1e-5! */
        CHECK_TRUE(m1.max_norm_err < 1e-5f, "ProperTime SO(2) -ang L6 inversion error >= 1e-5");

        CHECK_TRUE(scar_lean_cpu_export_v9(t0, p_pt0) == 0, "export pt0 failed");
        CHECK_TRUE(scar_lean_cpu_export_v9(t1, p_pt1) == 0, "export pt1 failed");

        ScarCpuEngine *e0 = NULL, *e1 = NULL;
        CHECK_TRUE(scar_cpu_engine_load_mmap(p_pt0, NULL, &e0) == 0, "load pt0 failed");
        CHECK_TRUE(scar_cpu_engine_load_mmap(p_pt1, NULL, &e1) == 0, "load pt1 failed");

        ScarBusStateO1 es0, es1;
        CHECK_TRUE(scar_cpu_bus_state_init(e0, 1u, &es0) == 0 &&
                   scar_cpu_bus_state_init(e1, 1u, &es1) == 0,
                   "ProperTime reload bus init failed");

        float l0[32 * 256], l1[32 * 256];
        CHECK_TRUE(scar_cpu_forward_sequence(e0, &es0, b_seq, 1u, 32u, l0, NULL, NULL, NULL) == 0 &&
                   scar_cpu_forward_sequence(e1, &es1, b_seq, 1u, 32u, l1, NULL, NULL, NULL) == 0,
                   "ProperTime reload forward failed");

        float pt_diff = 0.0f;
        for (int i = 0; i < 32 * 256; ++i) {
            float d = fabsf(l1[i] - l0[i]);
            if (d > pt_diff) pt_diff = d;
        }
        CHECK_TRUE(pt_diff > 1e-3f, "enable_proper_time_phase=1 produced identical logits to 0");

        /* 5e. Verify Block-64 ProperTime SO(2) preserves EXACT day-0 isometric 64->128 expansion! */
        char p_pt1_128[512];
        (void)scar_fmt_tmp_path(p_pt1_128, sizeof(p_pt1_128), "scar_lean_pt1_128_%d.sfield.scar", pid);
        CHECK_TRUE(scar_expand_model_v9_isometric(p_pt1, p_pt1_128, 128u, 128u, 128u, 64u, 2u) == 0, "expand pt1 64->128 failed");
        ScarCpuEngine* e1_128 = NULL;
        CHECK_TRUE(scar_cpu_engine_load_mmap(p_pt1_128, NULL, &e1_128) == 0, "load pt1_128 failed");
        ScarBusStateO1 es1_128;
        CHECK_TRUE(scar_cpu_bus_state_init(e1_128, 1u, &es1_128) == 0, "pt1_128 bus init failed");
        float l1_128[32 * 256];
        CHECK_TRUE(scar_cpu_forward_sequence(e1_128, &es1_128, b_seq, 1u, 32u, l1_128, NULL, NULL, NULL) == 0,
                   "pt1_128 forward failed");
        float cos_pt_iso = scar_test_cos_f32(l1, l1_128, 32u * 256u);
        CHECK_TRUE(cos_pt_iso > 0.999999f, "ProperTime SO(2) broke isometric 64->128 expansion!");
        scar_cpu_bus_state_free(&es1_128);
        scar_cpu_engine_free(e1_128);
        unlink(p_pt1_128);

        /* 5f. Verify asymmetric (df=64, dw=64, db=256, dk=192) + P1 opt-in + V1 domain consolidation! */
        ScarEngineConfig casym;
        scar_lean_default_config(&casym, 64u);
        casym.d_bus = 256u;
        casym.d_key = 192u;
        casym.enable_p1_contrastive = 1u;
        ScarLeanCpuTrainer* tasym = NULL;
        CHECK_TRUE(scar_lean_cpu_init_from_t0(&casym, (const uint8_t*)seed, strlen(seed), NULL, &tasym) == 0, "init asym failed");
        ScarBusStateO1 sasym;
        CHECK_TRUE(scar_lean_cpu_bus_state_init(tasym, 2u, &sasym) == 0, "asym bus init failed");
        ScarLeanStepMetrics masym;
        CHECK_TRUE(scar_lean_cpu_train_step_no_grad(tasym, &sasym, b_seq, NULL, 2u, 32u, 0.08f, 0.08f, &masym) == 0, "step1 asym failed");
        CHECK_TRUE(scar_lean_cpu_consolidate_v1_domain(tasym, 0.50f) == 0, "consolidate v1 cpu failed");
        CHECK_TRUE(scar_lean_cpu_train_step_no_grad(tasym, &sasym, b_seq, NULL, 2u, 32u, 0.08f, 0.08f, &masym) == 0, "step2 asym v1 failed");
        CHECK_TRUE(masym.nan_inf_count == 0u, "NaN/Inf in asymmetric V1+P1 step");
        scar_cpu_bus_state_free(&sasym);
        scar_lean_cpu_free(tasym);

        /* 5g. Verify Optional 3D in Scar Lean (OFF rejects 3D; ON trains B=4 ASan, FD sensitivity, & export parity)
         *     AND Zero-Shock Automatic Promotion `Scar Lean (64, M=1) -> Titan (128, M=3)` (logit_cos > 0.999999)! */
        {
            float zw0[64], xyz0[48];
            CHECK_TRUE(scar_cpu_encode_world_prompt(e0, b_seq, 32u, zw0) == 0, "encode_world_prompt failed");
            CHECK_TRUE(scar_cpu_point_flow_3d_infer(e0, zw0, 16u, 4u, xyz0) != 0, "3D should fail when enable_point_3d==0");

            ScarEngineConfig c3d;
            scar_lean_default_config(&c3d, 64u);
            c3d.enable_point_3d = 1u;
            ScarLeanCpuTrainer* t3d = NULL;
            CHECK_TRUE(scar_lean_cpu_init_from_t0(&c3d, (const uint8_t*)seed, strlen(seed), NULL, &t3d) == 0, "init t3d failed");
            ScarBusStateO1 s3d;
            CHECK_TRUE(scar_lean_cpu_bus_state_init(t3d, 4u, &s3d) == 0, "bus_state_init t3d B=4 failed");

            uint8_t b3d[4 * 32];
            for (uint32_t i = 0u; i < 4u * 32u; ++i) {
                b3d[i] = (uint8_t)seed[(i + (i / 32u) * 7u) % strlen(seed)];
            }

            ScarLeanStepMetrics m3d_first, m3d_last;
            memset(&m3d_first, 0, sizeof(m3d_first));
            memset(&m3d_last, 0, sizeof(m3d_last));
            for (int step = 0; step < 8; ++step) {
                memset(s3d.arena_ptr, 0, s3d.total_allocated_bytes);
                ScarLeanStepMetrics m3d;
                CHECK_TRUE(scar_lean_cpu_train_step_no_grad(t3d, &s3d, b3d, NULL, 4u, 32u, 0.08f, 0.08f, &m3d) == 0,
                           "step t3d B=4 failed");
                CHECK_TRUE(m3d.loss_point_flow_3d > 0.0f && m3d.nan_inf_count == 0u && m3d.max_norm_err < 1e-5f,
                           "t3d B=4 metrics invalid");
                if (step == 0) m3d_first = m3d;
                m3d_last = m3d;
            }
            CHECK_TRUE(m3d_last.loss_point_flow_3d < m3d_first.loss_point_flow_3d,
                       "BUG-25 Lean 3D loss_point_flow_3d failed to decrease over 8 steps");

            float xyz_on[48];
            CHECK_TRUE(scar_lean_cpu_point_flow_3d_infer(t3d, zw0, 16u, 4u, xyz_on) == 0, "lean 3D infer failed when enabled");
            for (int k = 0; k < 48; ++k) {
                CHECK_TRUE(isfinite(xyz_on[k]), "Non-finite 3D coordinate in Lean PointScarFlow");
            }

            /* Central FD sensitivity check on scar_lean_cpu_point_flow_3d_infer w.r.t. z_world */
            {
                float dz[64], z_p[64], z_m[64], xyz_p[48], xyz_m[48];
                scar_build_harmonic_unit_frame_f32(dz, 1, 64, 9191ULL);
                const float eps = 1.0e-3f;
                for (int d = 0; d < 64; ++d) {
                    z_p[d] = zw0[d] + eps * dz[d];
                    z_m[d] = zw0[d] - eps * dz[d];
                }
                scar_unit_row_2e_f32(z_p, z_p, 64, SCAR_UNIT_NORM_EPS_F32);
                scar_unit_row_2e_f32(z_m, z_m, 64, SCAR_UNIT_NORM_EPS_F32);
                CHECK_TRUE(scar_lean_cpu_point_flow_3d_infer(t3d, z_p, 16u, 4u, xyz_p) == 0 &&
                           scar_lean_cpu_point_flow_3d_infer(t3d, z_m, 16u, 4u, xyz_m) == 0,
                           "BUG-25 3D central FD infer failed");
                double fd_sq = 0.0;
                for (int k = 0; k < 48; ++k) {
                    double g = ((double)xyz_p[k] - (double)xyz_m[k]) / (2.0 * (double)eps);
                    CHECK_TRUE(isfinite(g), "BUG-25 3D central FD non-finite");
                    fd_sq += g * g;
                }
                double fd_rms = sqrt(fd_sq / 48.0);
                CHECK_TRUE(fd_rms > 1e-4, "BUG-25 3D central FD sensitivity w.r.t. z_world vanished");
            }

            /* Export t3d -> verify SCAR_SFIELD_FLAG_HAS_3D & 0.0-drift parity against scar_cpu_point_flow_3d_infer */
            char p_3d_exp[512];
            (void)scar_fmt_tmp_path(p_3d_exp, sizeof(p_3d_exp), "scar_lean_3d_%d.sfield.scar", pid);
            CHECK_TRUE(scar_lean_cpu_export_v9(t3d, p_3d_exp) == 0, "BUG-25 3D export failed");
            ScarMmapView mv3d;
            CHECK_TRUE(scar_mmap_open(p_3d_exp, 0, &mv3d) == 0, "BUG-25 3D mmap open failed");
            ScarFieldHeaderV9 h3d;
            memcpy(&h3d, mv3d.base_ptr, sizeof(h3d));
            CHECK_TRUE((h3d.flags & SCAR_SFIELD_FLAG_HAS_3D) != 0u, "BUG-25 exported 3D missing SCAR_SFIELD_FLAG_HAS_3D");
            scar_mmap_close(&mv3d);

            ScarCpuEngine* e3d = NULL;
            CHECK_TRUE(scar_cpu_engine_load_mmap(p_3d_exp, NULL, &e3d) == 0 && e3d != NULL, "BUG-25 3D reload failed");
            float xyz_eng[48];
            CHECK_TRUE(scar_cpu_point_flow_3d_infer(e3d, zw0, 16u, 4u, xyz_eng) == 0, "BUG-25 engine 3D infer failed");
            float max_3d_diff = 0.0f;
            for (int k = 0; k < 48; ++k) {
                float d = fabsf(xyz_eng[k] - xyz_on[k]);
                if (d > max_3d_diff) max_3d_diff = d;
            }
            CHECK_TRUE(max_3d_diff < 1e-5f, "BUG-25 Lean vs Exported Engine 3D infer parity failed");
            scar_cpu_engine_free(e3d);
            unlink(p_3d_exp);

            scar_cpu_bus_state_free(&s3d);
            scar_lean_cpu_free(t3d);

            /* Automatic Zero-Shock Promotion: Scar Lean (p_pt0: d=64, M=1) -> Full Titan (d=128, M=3)! */
            char p_prom_titan[512];
            (void)scar_fmt_tmp_path(p_prom_titan, sizeof(p_prom_titan), "scar_promoted_titan128_%d.sfield.scar", pid);
            CHECK_TRUE(scar_promote_lean_to_titan_v9(p_pt0, p_prom_titan, 128u, 128u, 128u, 64u, 3u) == 0,
                       "scar_promote_lean_to_titan_v9 failed");
            ScarCpuEngine* etit = NULL;
            CHECK_TRUE(scar_cpu_engine_load_mmap(p_prom_titan, NULL, &etit) == 0, "load promoted Titan failed");
            ScarBusStateO1 stit;
            CHECK_TRUE(scar_cpu_bus_state_init(etit, 1u, &stit) == 0, "init promoted Titan state failed");
            CHECK_TRUE(stit.ring_len == 16u && stit.biorth_slots == 16u, "Promoted Titan missing Ring/DualWheel state");
            float l_tit[32 * 256], zw_tit[128], xyz_tit[48];
            CHECK_TRUE(scar_cpu_forward_sequence(etit, &stit, b_seq, 1u, 32u, l_tit, NULL, NULL, NULL) == 0, "forward promoted Titan failed");
            float cos_prom = scar_test_cos_f32(l0, l_tit, 32u * 256u);
            CHECK_TRUE(cos_prom > 0.999999f, "Zero-shock Lean -> Titan promotion drifted on Day-0!");
            CHECK_TRUE(scar_cpu_encode_world_prompt(etit, b_seq, 32u, zw_tit) == 0, "encode_world_prompt Titan failed");
            CHECK_TRUE(scar_cpu_point_flow_3d_infer(etit, zw_tit, 16u, 4u, xyz_tit) == 0, "Promoted Titan 3D infer failed");
            scar_cpu_bus_state_free(&stit);
            scar_cpu_engine_free(etit);
            unlink(p_prom_titan);
        }

        scar_cpu_bus_state_free(&es0); scar_cpu_bus_state_free(&es1);
        scar_cpu_bus_state_free(&s0);  scar_cpu_bus_state_free(&s1);
        scar_cpu_engine_free(e0);      scar_cpu_engine_free(e1);
        scar_lean_cpu_free(t0);        scar_lean_cpu_free(t1);
    }

    /* 5h. BUG-14 + Wave 6A/7A-2: Direct 2-tile (r_tot=SCAR_CAYLEY_R_TILE_MAX+8) Palindromic Strang (dt=0.35) &
     *     Lie-Trotter fallback (dt=0.75 > 0.50) central FD + exact -dt inverse */
    {
        const int D_fd = 64;
        const int r_t0 = SCAR_CAYLEY_R_TILE_MAX;
        const int r_t1 = 8;
        const int r_fd = r_t0 + r_t1;
        float x0[64], c_w[64], y_f[64], x_rec[64];
        float* u_f = (float*)malloc((size_t)r_fd * D_fd * sizeof(float));
        float* v_f = (float*)malloc((size_t)r_fd * D_fd * sizeof(float));
        scar_build_harmonic_unit_frame_f32(x0,  1,    D_fd, 4101ULL);
        scar_build_harmonic_unit_frame_f32(c_w, 1,    D_fd, 4202ULL);
        scar_build_harmonic_unit_frame_f32(u_f, r_fd, D_fd, 4303ULL);
        scar_build_harmonic_unit_frame_f32(v_f, r_fd, D_fd, 4404ULL);

        const float test_dts[2] = { 0.35f, 0.75f };
        for (int ti = 0; ti < 2; ++ti) {
            const float dt_fd = test_dts[ti];
            const int is_pal = (fabsf(dt_fd) <= SCAR_CAYLEY_STRANG_MAX_DT_F32) ? 1 : 0;

            scar_cayley_woodbury_schur_strang_step_f32(x0, u_f, v_f, D_fd, r_fd, +dt_fd, 0, y_f);
            scar_cayley_woodbury_schur_strang_step_f32(y_f, u_f, v_f, D_fd, r_fd, -dt_fd, 1, x_rec);
            double inv_e2 = 0.0;
            for (int d = 0; d < D_fd; ++d) {
                double df = (double)x_rec[d] - (double)x0[d];
                inv_e2 += df * df;
            }
            CHECK_TRUE(sqrt(inv_e2) < 1e-5, "BUG-14/6A-1 2-tile r_tot=R_TILE_MAX+8 exact -dt inverse failed");

            float g_ana[64];
            memset(g_ana, 0, sizeof(g_ana));
            if (is_pal) {
                /* 3-substep Palindromic Strang: C0(dt/2) -> C1(dt) -> C0(dt/2); sum BOTH tile-0 midpoint contributions! */
                float dt_h = 0.5f * dt_fd;
                float x1[64], x2[64], gx2[64], gx1[64], gx0[64];
                scar_cayley_woodbury_schur_strang_step_f32(x0,  u_f,              v_f,              D_fd, r_t0, +dt_h,  0, x1);
                scar_cayley_woodbury_schur_strang_step_f32(x1,  u_f + r_t0 * D_fd, v_f + r_t0 * D_fd, D_fd, r_t1, +dt_fd, 0, x2);
                scar_cayley_woodbury_schur_strang_step_f32(c_w, u_f,              v_f,              D_fd, r_t0, -dt_h,  0, gx2);
                scar_cayley_woodbury_schur_strang_step_f32(gx2, u_f + r_t0 * D_fd, v_f + r_t0 * D_fd, D_fd, r_t1, -dt_fd, 0, gx1);
                scar_cayley_woodbury_schur_strang_step_f32(gx1, u_f,              v_f,              D_fd, r_t0, -dt_h,  0, gx0);
                double pvA = 0.0, vmA = 0.0, pvB = 0.0, vmB = 0.0;
                float mA[64], pA[64], mB[64], pB[64];
                for (int d = 0; d < D_fd; ++d) {
                    mA[d] = 0.5f * (x0[d] + x1[d]);  pA[d] = 0.5f * (gx0[d] + gx1[d]);
                    mB[d] = 0.5f * (x2[d] + y_f[d]); pB[d] = 0.5f * (gx2[d] + c_w[d]);
                    pvA += (double)pA[d] * (double)v_f[d]; vmA += (double)v_f[d] * (double)mA[d];
                    pvB += (double)pB[d] * (double)v_f[d]; vmB += (double)v_f[d] * (double)mB[d];
                }
                for (int d = 0; d < D_fd; ++d) {
                    g_ana[d] = (float)((double)dt_h * ((pvA * (double)mA[d] - vmA * (double)pA[d]) +
                                                       (pvB * (double)mB[d] - vmB * (double)pB[d])));
                }
            } else {
                /* Lie-Trotter fallback (|dt| > 0.50): C0(dt) -> C1(dt) */
                float x1[64], gx1[64], gx0[64];
                scar_cayley_woodbury_schur_strang_step_f32(x0,  u_f,              v_f,              D_fd, r_t0, +dt_fd, 0, x1);
                scar_cayley_woodbury_schur_strang_step_f32(c_w, u_f + r_t0 * D_fd, v_f + r_t0 * D_fd, D_fd, r_t1, -dt_fd, 0, gx1);
                scar_cayley_woodbury_schur_strang_step_f32(gx1, u_f,              v_f,              D_fd, r_t0, -dt_fd, 0, gx0);
                float m0[64], p0[64];
                double pv = 0.0, vm = 0.0;
                for (int d = 0; d < D_fd; ++d) {
                    m0[d] = 0.5f * (x0[d] + x1[d]);
                    p0[d] = 0.5f * (gx0[d] + gx1[d]);
                    pv += (double)p0[d] * (double)v_f[d];
                    vm += (double)v_f[d] * (double)m0[d];
                }
                for (int d = 0; d < D_fd; ++d) {
                    g_ana[d] = dt_fd * (float)(pv * (double)m0[d] - vm * (double)p0[d]);
                }
            }

            float g_fd[64];
            const float eps = 1e-3f;
            for (int d = 0; d < D_fd; ++d) {
                float orig = u_f[d];
                float yp[64], ym[64];
                u_f[d] = orig + eps;
                scar_cayley_woodbury_schur_strang_step_f32(x0, u_f, v_f, D_fd, r_fd, +dt_fd, 0, yp);
                u_f[d] = orig - eps;
                scar_cayley_woodbury_schur_strang_step_f32(x0, u_f, v_f, D_fd, r_fd, +dt_fd, 0, ym);
                u_f[d] = orig;
                double lp = 0.0, lm = 0.0;
                for (int j = 0; j < D_fd; ++j) {
                    lp += (double)c_w[j] * (double)yp[j];
                    lm += (double)c_w[j] * (double)ym[j];
                }
                g_fd[d] = (float)((lp - lm) / (2.0 * (double)eps));
            }

            double n_ana = 0.0, n_fd = 0.0;
            for (int d = 0; d < D_fd; ++d) {
                n_ana += (double)g_ana[d] * (double)g_ana[d];
                n_fd  += (double)g_fd[d]  * (double)g_fd[d];
            }
            float cos_fd = scar_test_cos_f32(g_ana, g_fd, (size_t)D_fd);
            double ratio = sqrt(n_fd) / fmax(sqrt(n_ana), 1e-12);
            CHECK_TRUE(cos_fd > 0.999f && ratio >= 0.98 && ratio <= 1.02,
                       "BUG-14/6A-1 2-tile Strang/Lie-Trotter dt central FD mismatch");
        }
        free(u_f);
        free(v_f);
    }

    /* 5i. BUG-18: scar_rank=5, mos_rank=3 Lean trainer + promoted Titan export parity
     *     (Note: raw r_s={5,13} SIMD GEMM trailing-byte poison parity is already verified in test_c99_phase0 Gate 2) */
    {
        ScarEngineConfig c18;
        scar_lean_default_config(&c18, 64u);
        c18.scar_rank = 5u;
        c18.mos_rank  = 3u;
        ScarLeanCpuTrainer* tr18 = NULL;
        CHECK_TRUE(scar_lean_cpu_init_from_t0(&c18, (const uint8_t*)seed, strlen(seed), NULL, &tr18) == 0 && tr18 != NULL,
                   "BUG-18 init_from_t0(scar_rank=5, mos_rank=3) failed");
        ScarBusStateO1 st18, st18_e;
        CHECK_TRUE(scar_lean_cpu_bus_state_init(tr18, 2u, &st18) == 0, "BUG-18 bus_state_init failed");
        for (int s = 0; s < 2; ++s) {
            ScarLeanStepMetrics m18;
            CHECK_TRUE(scar_lean_cpu_train_step_no_grad(tr18, &st18, b_seq, NULL, 2u, 32u, 0.05f, 0.05f, &m18) == 0 &&
                       m18.nan_inf_count == 0u,
                       "BUG-18 train_step scar_rank=5, mos_rank=3 failed");
        }
        char p18_exp[512], p18_prom[512];
        (void)scar_fmt_tmp_path(p18_exp, sizeof(p18_exp), "scar_lean_bug18_%d.sfield.scar", pid);
        (void)scar_fmt_tmp_path(p18_prom, sizeof(p18_prom), "scar_lean_bug18_prom_%d.sfield.scar", pid);
        CHECK_TRUE(scar_lean_cpu_export_v9(tr18, p18_exp) == 0, "BUG-18 export failed");
        {
            ScarMmapView mv18;
            CHECK_TRUE(scar_mmap_open(p18_exp, 0, &mv18) == 0, "BUG-18 mmap check failed");
            const uint8_t* b18 = (const uint8_t*)mv18.base_ptr;
            ScarFieldHeaderV9 h18;
            memcpy(&h18, b18, sizeof(h18));
            CHECK_TRUE(h18.scar_rank == 5u,
                       "R2-1 scar_build_crystal_model_v9 rounded unaligned scar_rank=5!");
            const ScarTensorDescV9* d18 = (const ScarTensorDescV9*)(const void*)(b18 + h18.desc_offset);
            int seen_qkv_r5 = 0, seen_src_mos_r3 = 0;
            for (uint32_t i = 0u; i < h18.num_descriptors; ++i) {
                if (d18[i].layer_id == SCAR_LID_BUS_QKV_E8 && d18[i].rank == 5u) seen_qkv_r5 = 1;
                if (d18[i].layer_id == SCAR_LID_FLOW_F_MOS_U(0u) && d18[i].rank == 3u &&
                    d18[i].rows == h18.num_mos_experts * 3u) seen_src_mos_r3 = 1;
            }
            scar_mmap_close(&mv18);
            CHECK_TRUE(seen_qkv_r5 == 1 && seen_src_mos_r3 == 1,
                       "R2-1 BUS_QKV_E8 rank != 5 or FLOW_F_MOS_U rank != 3!");
        }
        CHECK_TRUE(scar_promote_and_grow_v9(p18_exp, p18_prom, 128u, 128u, 128u, 64u, 2u, 8u, 2u, 1, 0) == 0,
                   "R2-1 scar_promote_and_grow_v9 rejected unaligned scar_rank=5 / mos_rank=3!");
        {
            ScarMmapView mv18p;
            CHECK_TRUE(scar_mmap_open(p18_prom, 0, &mv18p) == 0, "R2-1 promoted mmap failed");
            ScarFieldHeaderV9 h18p;
            memcpy(&h18p, mv18p.base_ptr, sizeof(h18p));
            const ScarTensorDescV9* d18p = (const ScarTensorDescV9*)((const uint8_t*)mv18p.base_ptr + h18p.desc_offset);
            int seen_mos_r3 = 0;
            for (uint32_t i = 0u; i < h18p.num_descriptors; ++i) {
                if (d18p[i].layer_id == SCAR_LID_FLOW_F_MOS_U(0u) && d18p[i].rank == 3u && d18p[i].rows == 8u * 3u) seen_mos_r3 = 1;
            }
            scar_mmap_close(&mv18p);
            CHECK_TRUE(h18p.scar_rank == 5u && seen_mos_r3 == 1,
                       "R2-1 promoted Titan container lost exact scar_rank=5 / mos_rank=3!");
            ScarCpuEngine* e18p = NULL;
            CHECK_TRUE(scar_cpu_engine_load_mmap(p18_prom, NULL, &e18p) == 0 && e18p != NULL,
                       "R2-1 promoted Titan unaligned load failed");
            ScarBusStateO1 s18p;
            CHECK_TRUE(scar_cpu_bus_state_init(e18p, 1u, &s18p) == 0, "R2-1 promoted bus init failed");
            float l18p[8 * 256];
            CHECK_TRUE(scar_cpu_forward_sequence(e18p, &s18p, b_seq, 1u, 8u, l18p, NULL, NULL, NULL) == 0 &&
                       scar_test_all_finite_f32(l18p, 8u * 256u),
                       "R2-1 promoted Titan unaligned forward failed");
            scar_cpu_bus_state_free(&s18p);
            scar_cpu_engine_free(e18p);
        }
        unlink(p18_prom);
        ScarCpuEngine* e18 = NULL;
        CHECK_TRUE(scar_cpu_engine_load_mmap(p18_exp, NULL, &e18) == 0 && e18 != NULL, "BUG-18 reload failed");
        ScarBusStateO1 se18;
        CHECK_TRUE(scar_lean_cpu_bus_state_init(tr18, 1u, &st18_e) == 0 &&
                   scar_cpu_bus_state_init(e18, 1u, &se18) == 0,
                   "BUG-18 reload bus init failed");
        float l18_a[32 * 256], l18_b[32 * 256];
        CHECK_TRUE(scar_lean_cpu_forward_sequence(tr18, &st18_e, b_seq, 1u, 32u, l18_a, NULL, NULL, NULL) == 0 &&
                   scar_cpu_forward_sequence(e18, &se18, b_seq, 1u, 32u, l18_b, NULL, NULL, NULL) == 0,
                   "BUG-18 forward failed");
        CHECK_TRUE(scar_test_cos_f32(l18_a, l18_b, 32u * 256u) > 0.999999f, "BUG-18 0.0-drift export failed");
        scar_cpu_bus_state_free(&st18_e);
        scar_cpu_bus_state_free(&se18);
        scar_cpu_engine_free(e18);
        unlink(p18_exp);
        scar_cpu_bus_state_free(&st18);
        scar_lean_cpu_free(tr18);
    }

    /* 5j. BUG-27: wy_chunk_size in {1, 16, 64} invariance at B=2, T=100 (f2_max_patch_bytes=1) + export round-trip */
    {
        const uint32_t wy_sizes[3] = {1u, 16u, 64u};
        const uint32_t B_wy = 2u, T_wy = 100u;
        uint8_t* seq_wy = (uint8_t*)malloc((size_t)B_wy * T_wy);
        for (uint32_t i = 0u; i < B_wy * T_wy; ++i) {
            seq_wy[i] = (uint8_t)seed[(i * 5u + (i / T_wy) * 13u) % strlen(seed)];
        }
        float* logits_wy[3] = {NULL, NULL, NULL};
        ScarLeanStepMetrics m_wy[3];
        char p_wy_exp[3][512];
        for (int wi = 0; wi < 3; ++wi) {
            (void)scar_fmt_tmp_path(p_wy_exp[wi], sizeof(p_wy_exp[wi]), "scar_lean_wy%u_%d.sfield.scar", wy_sizes[wi], pid);
            logits_wy[wi] = (float*)malloc((size_t)B_wy * T_wy * 256u * sizeof(float));

            ScarEngineConfig cwy;
            scar_lean_default_config(&cwy, 64u);
            cwy.f2_max_patch_bytes = 1u;
            cwy.wy_chunk_size      = wy_sizes[wi];
            ScarLeanCpuTrainer* twy = NULL;
            CHECK_TRUE(scar_lean_cpu_init_from_t0(&cwy, (const uint8_t*)seed, strlen(seed), NULL, &twy) == 0 && twy != NULL,
                       "BUG-27 init_from_t0 failed");
            ScarBusStateO1 swy;
            CHECK_TRUE(scar_lean_cpu_bus_state_init(twy, B_wy, &swy) == 0, "BUG-27 bus_state_init failed");
            CHECK_TRUE(scar_lean_cpu_train_step_no_grad(twy, &swy, seq_wy, NULL, B_wy, T_wy, 0.05f, 0.05f, &m_wy[wi]) == 0 &&
                       m_wy[wi].nan_inf_count == 0u,
                       "BUG-27 train_step failed");
            memset(swy.arena_ptr, 0, swy.total_allocated_bytes);
            uint32_t np_wy = 0u;
            CHECK_TRUE(scar_lean_cpu_forward_sequence(twy, &swy, seq_wy, B_wy, T_wy, logits_wy[wi], NULL, NULL, &np_wy) == 0 &&
                       np_wy == B_wy * T_wy,
                       "BUG-27 forward_sequence failed");

            if (wi == 0 || wi == 2) {
                CHECK_TRUE(scar_lean_cpu_export_v9(twy, p_wy_exp[wi]) == 0, "BUG-27 export failed");
                ScarMmapView mvwy;
                CHECK_TRUE(scar_mmap_open(p_wy_exp[wi], 0, &mvwy) == 0, "BUG-27 mmap open failed");
                const uint8_t* bwy = (const uint8_t*)mvwy.base_ptr;
                const ScarFieldHeaderV9* hwy = (const ScarFieldHeaderV9*)bwy;
                const ScarTensorDescV9* dwy = (const ScarTensorDescV9*)(bwy + hwy->desc_offset);
                uint32_t got_f2 = 0u, got_wy = 0u;
                for (uint32_t d = 0u; d < hwy->num_descriptors; ++d) {
                    if (dwy[d].layer_id == SCAR_LID_GOLDEN_U_LANG) {
                        scar_unpack_golden_exec_caps(dwy[d].rank, dwy[d].tau_base, dwy[d].gamma_scar,
                                                     &got_f2, &got_wy, NULL, NULL);
                        break;
                    }
                }
                CHECK_TRUE(got_wy == wy_sizes[wi], "BUG-27 GOLDEN_U_LANG wy_chunk_size mismatch");
                scar_mmap_close(&mvwy);

                ScarCpuEngine* ewy = NULL;
                CHECK_TRUE(scar_cpu_engine_load_mmap(p_wy_exp[wi], NULL, &ewy) == 0 && ewy != NULL, "BUG-27 reload failed");
                ScarBusStateO1 sewy;
                CHECK_TRUE(scar_cpu_bus_state_init(ewy, B_wy, &sewy) == 0, "BUG-27 reload bus init failed");
                float* l_rel = (float*)malloc((size_t)B_wy * T_wy * 256u * sizeof(float));
                CHECK_TRUE(scar_cpu_forward_sequence(ewy, &sewy, seq_wy, B_wy, T_wy, l_rel, NULL, NULL, NULL) == 0,
                           "BUG-27 reloaded forward failed");
                CHECK_TRUE(scar_test_cos_f32(logits_wy[wi], l_rel, (size_t)B_wy * T_wy * 256u) > 0.999999f,
                           "BUG-27 export round-trip logit_cos failed");
                free(l_rel);
                scar_cpu_bus_state_free(&sewy);
                scar_cpu_engine_free(ewy);
                unlink(p_wy_exp[wi]);
            }
            scar_cpu_bus_state_free(&swy);
            scar_lean_cpu_free(twy);
        }
        for (int wi = 1; wi < 3; ++wi) {
            CHECK_TRUE(fabsf(m_wy[wi].loss_total - m_wy[0].loss_total) < 1e-5f, "BUG-27 wy_chunk_size loss_total mismatch");
            CHECK_TRUE(fabsf(m_wy[wi].grad_norm  - m_wy[0].grad_norm)  < 1e-5f, "BUG-27 wy_chunk_size grad_norm mismatch");
            CHECK_TRUE(scar_test_cos_f32(logits_wy[wi], logits_wy[0], (size_t)B_wy * T_wy * 256u) > 0.999999f,
                       "BUG-27 wy_chunk_size forward logit_cos mismatch");
        }
        for (int wi = 0; wi < 3; ++wi) free(logits_wy[wi]);
        free(seq_wy);
    }

    /* 5k. V7-HOST-01: lr==(0.0f, 0.0f) strict weight freeze + lr_pole=FLT_MAX tangent retraction stability */
    {
        char p_frz0[512], p_frz1[512];
        (void)scar_fmt_tmp_path(p_frz0, sizeof(p_frz0), "scar_lean_frz0_%d.sfield.scar", pid);
        (void)scar_fmt_tmp_path(p_frz1, sizeof(p_frz1), "scar_lean_frz1_%d.sfield.scar", pid);
        ScarEngineConfig cfrz;
        scar_lean_default_config(&cfrz, 64u);
        ScarLeanCpuTrainer* tfrz = NULL;
        CHECK_TRUE(scar_lean_cpu_init_from_t0(&cfrz, (const uint8_t*)seed, strlen(seed), NULL, &tfrz) == 0 && tfrz != NULL,
                   "V7-HOST-01 init failed");
        CHECK_TRUE(scar_lean_cpu_export_v9(tfrz, p_frz0) == 0, "V7-HOST-01 pre-export failed");
        ScarBusStateO1 sfrz;
        CHECK_TRUE(scar_lean_cpu_bus_state_init(tfrz, 2u, &sfrz) == 0, "V7-HOST-01 bus init failed");
        uint8_t bfrz[64];
        for (int i = 0; i < 64; ++i) bfrz[i] = (uint8_t)seed[(size_t)i % strlen(seed)];
        ScarLeanStepMetrics mfrz;
        CHECK_TRUE(scar_lean_cpu_train_step_no_grad(tfrz, &sfrz, bfrz, NULL, 2u, 32u, 0.0f, 0.0f, &mfrz) == 0 &&
                   mfrz.nan_inf_count == 0u && mfrz.e8_cell_transitions == 0u && mfrz.ternary_flips == 0u,
                   "V7-HOST-01 lr==(0,0) step failed");
        CHECK_TRUE(scar_lean_cpu_export_v9(tfrz, p_frz1) == 0, "V7-HOST-01 post-export failed");

        ScarMmapView mv_f0, mv_f1;
        CHECK_TRUE(scar_mmap_open(p_frz0, 0, &mv_f0) == 0 && scar_mmap_open(p_frz1, 0, &mv_f1) == 0, "V7-HOST-01 mmap failed");
        int bit_identical = (mv_f0.byte_len == mv_f1.byte_len) &&
                            (memcmp(mv_f0.base_ptr, mv_f1.base_ptr, mv_f0.byte_len) == 0);
        scar_mmap_close(&mv_f0);
        scar_mmap_close(&mv_f1);
        unlink(p_frz0);
        unlink(p_frz1);
        CHECK_TRUE(bit_identical, "V7-HOST-01 lr==(0,0) mutated model weights!");

        ScarLeanStepMetrics mbig;
        CHECK_TRUE(scar_lean_cpu_train_step_no_grad(tfrz, &sfrz, bfrz, NULL, 2u, 32u, 0.05f, FLT_MAX, &mbig) == 0 &&
                   mbig.nan_inf_count == 0u && scar_isfinite_f32(mbig.loss_total) && mbig.max_norm_err < 1e-4f,
                   "V7-HOST-01 lr_pole=FLT_MAX produced NaN/Inf or sphere norm drift!");

        /* R5-HOST-02: Poisoned state->w_fast (NaN/FLT_MAX) & state->k_prev (NaN) self-heals in Stage L3 + Stage 7a */
        sfrz.has_prev_key[0] = 1u;
        sfrz.k_prev[0] = (float)NAN;
        sfrz.w_fast[0] = (float)NAN;
        sfrz.w_fast[1] = FLT_MAX;
        ScarLeanStepMetrics mr5;
        CHECK_TRUE(scar_lean_cpu_train_step_no_grad(tfrz, &sfrz, bfrz, NULL, 2u, 32u, 0.05f, 0.01f, &mr5) == 0 &&
                   mr5.nan_inf_count == 0u && scar_isfinite_f32(mr5.loss_total) && scar_isfinite_f32(mr5.grad_norm),
                   "R5-HOST-02 poisoned w_fast/k_prev produced NaN/Inf in Lean trainer!");

        /* V4-03: Verify head_scalars[4] (cap_gain) updates analytically under @no_grad and preserves 0.0-drift export */
        char p_cg0[512], p_cg1[512];
        (void)scar_fmt_tmp_path(p_cg0, sizeof(p_cg0), "scar_lean_v403_0_%d.sfield.scar", pid);
        (void)scar_fmt_tmp_path(p_cg1, sizeof(p_cg1), "scar_lean_v403_1_%d.sfield.scar", pid);
        CHECK_TRUE(scar_lean_cpu_export_v9(tfrz, p_cg0) == 0, "V4-03 pre-export failed");
        ScarLeanStepMetrics mcg;
        CHECK_TRUE(scar_lean_cpu_train_step_no_grad(tfrz, &sfrz, bfrz, NULL, 2u, 32u, 0.04f, 0.25f, &mcg) == 0 &&
                   mcg.nan_inf_count == 0u, "V4-03 train step failed");
        CHECK_TRUE(scar_lean_cpu_export_v9(tfrz, p_cg1) == 0, "V4-03 post-export failed");
        float cg_pre = -1.0f, cg_post = -1.0f;
        for (int pass = 0; pass < 2; ++pass) {
            ScarMmapView mvcg;
            CHECK_TRUE(scar_mmap_open(pass == 0 ? p_cg0 : p_cg1, 0, &mvcg) == 0, "V4-03 mmap failed");
            const uint8_t* bcg = (const uint8_t*)mvcg.base_ptr;
            ScarFieldHeaderV9 hcg;
            memcpy(&hcg, bcg, sizeof(hcg));
            const ScarTensorDescV9* dcg = (const ScarTensorDescV9*)(bcg + hcg.desc_offset);
            for (uint32_t i = 0u; i < hcg.num_descriptors; ++i) {
                if (dcg[i].layer_id == SCAR_LID_HEAD_SCALARS) {
                    const float* hsp = (const float*)(const void*)(bcg + dcg[i].byte_offset);
                    if (pass == 0) cg_pre = hsp[SCAR_HS_CAP_GAIN];
                    else cg_post = hsp[SCAR_HS_CAP_GAIN];
                }
            }
            scar_mmap_close(&mvcg);
        }
        CHECK_TRUE(cg_post >= 0.0f && cg_post <= 4.0f && fabsf(cg_post - cg_pre) > 1e-6f,
                   "V4-03 head_scalars[4] (cap_gain) remained frozen during Scar Lean training!");
        unlink(p_cg0);
        unlink(p_cg1);

        scar_cpu_bus_state_free(&sfrz);
        scar_lean_cpu_free(tfrz);
    }

    /* 5l. M5 Cosine LR + Noble-8 QMC Dither Cooling & scar_lean CLI --cosine-lr / --lr-min-scale Validation */
    {
        /* Verify Noble-8 QMC dither stays strictly inside open (-0.5f, +0.5f) AND d + 0.5f stays in (0.0f, 1.0f) under RNE */
        for (uint64_t ds = 0ULL; ds < 4096ULL; ++ds) {
            float d = scar_noble8_kronecker_dither(ds * 982451653ULL, (int)(ds & 63ULL), (int)((ds >> 3) & 63ULL));
            CHECK_TRUE(scar_isfinite_f32(d) && d >= -0.49999994f && d <= 0.49999994f &&
                       (d + 0.5f) < 1.0f && (d + 0.5f) > 0.0f,
                       "scar_noble8_kronecker_dither rounded to +-0.5f!");
        }

        ScarEngineConfig c_cos;
        scar_lean_default_config(&c_cos, 64u);
        ScarLeanCpuTrainer* t_cos = NULL;
        CHECK_TRUE(scar_lean_cpu_init_from_t0(&c_cos, (const uint8_t*)seed, strlen(seed), NULL, &t_cos) == 0 && t_cos != NULL,
                   "M5 cosine+QMC init failed");
        ScarBusStateO1 s_cos;
        CHECK_TRUE(scar_lean_cpu_bus_state_init(t_cos, 2u, &s_cos) == 0, "M5 cosine+QMC bus init failed");
        float l_cos0 = 0.0f, l_cos_end = 0.0f;
        for (int s = 0; s < 8; ++s) {
            memset(s_cos.arena_ptr, 0, s_cos.total_allocated_bytes);
            float sc = scar_cli_cosine_lr_scale((uint32_t)s, 8u, 1, 0.10f);
            ScarLeanStepMetrics mc;
            CHECK_TRUE(scar_lean_cpu_train_step_no_grad(t_cos, &s_cos, b_seq, NULL, 2u, 32u, 0.08f * sc, 0.08f * sc, &mc) == 0 &&
                       mc.nan_inf_count == 0u,
                       "M5 cosine+QMC train_step failed");
            if (s == 0) l_cos0 = mc.loss_total;
            l_cos_end = mc.loss_total;
        }
        CHECK_TRUE(l_cos_end < l_cos0, "M5 cosine+QMC loss did not descend");

        /* IEEE-754 extremes on lr_e8: subnormal 1.4e-42f and FLT_MAX must stay 100% finite (no 8*FLT_MAX overflow!) */
        ScarLeanStepMetrics m_sub, m_fmax;
        CHECK_TRUE(scar_lean_cpu_train_step_no_grad(t_cos, &s_cos, b_seq, NULL, 2u, 32u, 1.4e-42f, 1.4e-42f, &m_sub) == 0 &&
                   m_sub.nan_inf_count == 0u && scar_isfinite_f32(m_sub.loss_total) && scar_isfinite_f32(m_sub.grad_norm),
                   "lr_e8=1.4e-42f subnormal failed");
        CHECK_TRUE(scar_lean_cpu_train_step_no_grad(t_cos, &s_cos, b_seq, NULL, 2u, 32u, FLT_MAX, 0.05f, &m_fmax) == 0 &&
                   m_fmax.nan_inf_count == 0u && scar_isfinite_f32(m_fmax.loss_total) && scar_isfinite_f32(m_fmax.grad_norm),
                   "lr_e8=FLT_MAX produced Inf/NaN!");
        scar_cpu_bus_state_free(&s_cos);
        scar_lean_cpu_free(t_cos);

        static const char* const kLeanBins[8] = {
            "build_san/scar_lean_cpu",
            "./scar_lean_cpu",
            "build/scar_lean_cpu",
            "native/build/scar_lean_cpu",
            "build_san/scar_lean_metal",
            "./scar_lean",
            "build/scar_lean",
            "native/build/scar_lean"
        };
        const char* lean_bin = scar_test_find_cli_bin(kLeanBins, 8u);
        CHECK_TRUE(lean_bin != NULL, "Gate 5l: scar_lean CLI binary not found (refusing silent skip!)");
        {
            char p_cli_ok[512], p_cli_ok_best[512], p_cli_bad[512], p_cli_bad_best[512], cmd[2048];
            (void)scar_fmt_tmp_path(p_cli_ok,  sizeof(p_cli_ok),  "scar_lean_cli_cos_%d.sfield.scar",     pid);
            (void)scar_fmt_tmp_path(p_cli_bad, sizeof(p_cli_bad), "scar_lean_cli_bad_%d.sfield.scar",     pid);
            (void)scar_cli_derive_best_sfield_path(p_cli_ok,  p_cli_ok_best,  sizeof(p_cli_ok_best));
            (void)scar_cli_derive_best_sfield_path(p_cli_bad, p_cli_bad_best, sizeof(p_cli_bad_best));
            unlink(p_cli_ok);
            unlink(p_cli_ok_best);
            unlink(p_cli_bad);
            unlink(p_cli_bad_best);

            /* Positive cases: standard --cosine-lr, --steps 1 boundary (0.0), and --auto-grow with subnormal 1e-42 */
            static const char* const kGoodArgs[3] = {
                "--steps 3 --cosine-lr --lr-min-scale 0.20",
                "--steps 1 --cosine-lr --lr-min-scale 0.0",
                "--steps 4 --auto-grow --grow-d-world 64 --grow-cycles 1 --grow-experts 4 --cosine-lr --lr-min-scale 1e-42"
            };
            for (int gi = 0; gi < 3; ++gi) {
                unlink(p_cli_ok);
                unlink(p_cli_ok_best);
                snprintf(cmd, sizeof(cmd),
                         "%s train --d-model 64 --batch 1 --seq-len 16 %s --out %s >/dev/null 2>&1",
                         lean_bin, kGoodArgs[gi], p_cli_ok);
                int rc_ok = system(cmd);
                CHECK_TRUE(rc_ok != -1 && WIFEXITED(rc_ok) && WEXITSTATUS(rc_ok) == 0 &&
                           access(p_cli_ok, F_OK) == 0 && access(p_cli_ok_best, F_OK) == 0,
                           "scar_lean positive --cosine-lr / --lr-min-scale CLI failed or missed .best.sfield.scar");
                ScarCpuEngine* e_cli = NULL;
                CHECK_TRUE(scar_cpu_engine_load_mmap(p_cli_ok, NULL, &e_cli) == 0 && e_cli != NULL,
                           "scar_lean --cosine-lr exported invalid v9 container");
                scar_cpu_engine_free(e_cli);
                e_cli = NULL;
                CHECK_TRUE(scar_cpu_engine_load_mmap(p_cli_ok_best, NULL, &e_cli) == 0 && e_cli != NULL,
                           "scar_lean --cosine-lr exported invalid .best v9 container");
                scar_cpu_engine_free(e_cli);
                unlink(p_cli_ok);
                unlink(p_cli_ok_best);
            }

            /* Negative cases: > 1.0, < 0.0, -0.0, -1e-50 (underflow), nan, inf, leading space */
            static const char* const kBadArgs[7] = {
                "--lr-min-scale 1.50",
                "--lr-min-scale -0.10",
                "--lr-min-scale -0.0",
                "--lr-min-scale -1e-50",
                "--lr-min-scale nan",
                "--lr-min-scale inf",
                "--lr-min-scale ' 0.20'"
            };
            for (int bi = 0; bi < 7; ++bi) {
                unlink(p_cli_bad);
                snprintf(cmd, sizeof(cmd),
                         "%s train --d-model 64 --steps 2 --batch 1 --seq-len 16 %s --out %s >/dev/null 2>&1",
                         lean_bin, kBadArgs[bi], p_cli_bad);
                int rcb = system(cmd);
                CHECK_TRUE(scar_test_cli_rejected_cleanly(rcb) && access(p_cli_bad, F_OK) != 0,
                           "scar_lean failed to cleanly reject invalid --lr-min-scale");
            }
            snprintf(cmd, sizeof(cmd),
                     "%s train --d-model 64 --steps 2 --batch 1 --seq-len 16 --out %s --lr-min-scale >/dev/null 2>&1",
                     lean_bin, p_cli_bad);
            int rc_miss = system(cmd);
            CHECK_TRUE(scar_test_cli_rejected_cleanly(rc_miss) && access(p_cli_bad, F_OK) != 0,
                       "scar_lean failed to reject trailing --lr-min-scale without value");
            unlink(p_cli_bad);

            /* Wave 1: `scar_lean eval` CLI happy-path & fail-closed negative checks */
            char p_eval_sh[512];
            CHECK_TRUE(scar_fmt_tmp_path(p_eval_sh, sizeof(p_eval_sh), "scar_lean_eval_cli_%d.scarshard", pid) == 0,
                       "scar_lean eval shard tmp path failed");
            uint8_t eval_corp[1024];
            for (size_t i = 0u; i < sizeof(eval_corp); ++i) {
                eval_corp[i] = (uint8_t)("Scar Lean canonical eval CLI check.\n"[i % 36u]);
            }
            CHECK_TRUE(scar_shard_pack_utf8(p_eval_sh, eval_corp, sizeof(eval_corp), 128u) == 0,
                       "scar_lean eval pack shard failed");
            snprintf(cmd, sizeof(cmd),
                     "%s eval --model %s --val-shard %s --backend cpu --batch 1 --seq-len 32 --windows 2 --ghost-branches 2 --ghost-horizon 4 >/dev/null 2>&1",
                     lean_bin, p_lean64, p_eval_sh);
            int rc_ev_ok = system(cmd);
            CHECK_TRUE(rc_ev_ok != -1 && WIFEXITED(rc_ev_ok) && WEXITSTATUS(rc_ev_ok) == 0,
                       "scar_lean eval positive CLI failed");

            snprintf(cmd, sizeof(cmd), "%s eval --model %s --val-shard %s --backend bogus >/dev/null 2>&1",
                     lean_bin, p_lean64, p_eval_sh);
            int rc_ev_bad = system(cmd);
            CHECK_TRUE(scar_test_cli_rejected_cleanly(rc_ev_bad),
                       "scar_lean eval failed to reject invalid --backend");

            snprintf(cmd, sizeof(cmd), "%s eval --model %s --val-shard %s --unknown-flag >/dev/null 2>&1",
                     lean_bin, p_lean64, p_eval_sh);
            int rc_ev_unk = system(cmd);
            CHECK_TRUE(scar_test_cli_rejected_cleanly(rc_ev_unk),
                       "scar_lean eval failed to reject unknown flag");

            snprintf(cmd, sizeof(cmd), "%s eval --model %s --val-shard %s --backend cpu --batch 1 --seq-len 16 --windows 2 --ghost-branches 0 --ghost-horizon 0 >/dev/null 2>&1",
                     lean_bin, p_lean64, p_eval_sh);
            int rc_ev_g0 = system(cmd);
            CHECK_TRUE(rc_ev_g0 != -1 && WIFEXITED(rc_ev_g0) && WEXITSTATUS(rc_ev_g0) == 0,
                       "scar_lean eval failed on --ghost-branches 0 --ghost-horizon 0");

            snprintf(cmd, sizeof(cmd), "%s eval --model %s --val-shard %s --ghost-branches 2 --ghost-horizon 0 >/dev/null 2>&1",
                     lean_bin, p_lean64, p_eval_sh);
            int rc_ev_gh0 = system(cmd);
            CHECK_TRUE(scar_test_cli_rejected_cleanly(rc_ev_gh0),
                       "scar_lean eval failed to reject --ghost-branches 2 --ghost-horizon 0");

            snprintf(cmd, sizeof(cmd), "%s eval --model %s --val-shard %s --ref-shard '' >/dev/null 2>&1",
                     lean_bin, p_lean64, p_eval_sh);
            int rc_ev_er = system(cmd);
            CHECK_TRUE(scar_test_cli_rejected_cleanly(rc_ev_er),
                       "scar_lean eval failed to reject empty --ref-shard");

            snprintf(cmd, sizeof(cmd), "%s eval --model %s --val-shard %s --uscar '' >/dev/null 2>&1",
                     lean_bin, p_lean64, p_eval_sh);
            int rc_ev_eu = system(cmd);
            CHECK_TRUE(scar_test_cli_rejected_cleanly(rc_ev_eu),
                       "scar_lean eval failed to reject empty --uscar");
            unlink(p_eval_sh);
        }
    }

    scar_cpu_bus_state_free(&st20);
    scar_lean_cpu_free(tr20);
    unlink(p_uscar);
    unlink(p_lean64);
    unlink(p_lean128);
    unlink(p_pt0);
    unlink(p_pt1);

    printf("[PASS] Gate 5: Rank-20 (>8) Cayley + USCARv2 + Isometric 64->128 + ProperTime SO(2) toggle verified\n");
    return 0;
}

/* ============================================================================
 * Gate 6 (Wave 2): Lean PointScarFlow 3D Unified Scar (scar_rank=5, POINT3D_VEL_TA/TB)
 * ============================================================================ */
static int test_gate6_lean_3d_unified_scar_rank5(void) {
    const int pid = (int)getpid();
    char p_3d5[512];
    CHECK_TRUE(scar_fmt_tmp_path(p_3d5, sizeof(p_3d5), "scar_lean_g6_3d_r5_%d.sfield.scar", pid) == 0,
               "Gate 6: tmp path failed");

    const char* seed6 = "Wave-2 Lean PointScarFlow 3D Unified Scar Operator (scar_rank=5, TA/TB).\n";
    ScarEngineConfig c6;
    scar_lean_default_config(&c6, 64u);
    c6.enable_point_3d = 1u;
    c6.scar_rank       = 5u;

    ScarLeanCpuTrainer* tr6 = NULL;
    CHECK_TRUE(scar_lean_cpu_init_from_t0(&c6, (const uint8_t*)seed6, strlen(seed6), NULL, &tr6) == 0 && tr6 != NULL,
               "Gate 6: init Lean 3D r=5 failed");
    ScarBusStateO1 st6;
    CHECK_TRUE(scar_lean_cpu_bus_state_init(tr6, 2u, &st6) == 0, "Gate 6: bus state init failed");

    uint8_t seq6[2 * 32];
    for (size_t i = 0u; i < sizeof(seq6); ++i) seq6[i] = (uint8_t)seed6[(i + (i / 32u) * 5u) % strlen(seed6)];
    uint64_t total_tern_flips = 0ULL;
    float last_loss_3d = 0.0f;
    for (int s = 0; s < 4; ++s) {
        memset(st6.arena_ptr, 0, st6.total_allocated_bytes);
        ScarLeanStepMetrics m6;
        CHECK_TRUE(scar_lean_cpu_train_step_no_grad(tr6, &st6, seq6, NULL, 2u, 32u, 0.08f, 0.08f, &m6) == 0,
                   "Gate 6: train step failed");
        CHECK_TRUE(m6.nan_inf_count == 0u && scar_isfinite_f32(m6.loss_point_flow_3d) && m6.loss_point_flow_3d > 0.0f,
                   "Gate 6: invalid 3D loss or NaN/Inf");
        total_tern_flips += m6.ternary_flips;
        last_loss_3d = m6.loss_point_flow_3d;
    }

    CHECK_TRUE(scar_lean_cpu_export_v9(tr6, p_3d5) == 0, "Gate 6: export v9 failed");

    /* Verify POINT3D_VEL_E8/TA/TB present with rank == 5 and trailing 2-bit slots masked to 00 */
    {
        ScarMmapView mv;
        CHECK_TRUE(scar_mmap_open(p_3d5, 0, &mv) == 0, "Gate 6: mmap open failed");
        const uint8_t* b = (const uint8_t*)mv.base_ptr;
        ScarFieldHeaderV9 h;
        memcpy(&h, b, sizeof(h));
        const ScarTensorDescV9* ds = (const ScarTensorDescV9*)(const void*)(b + h.desc_offset);
        int seen_e8 = 0, seen_ta = 0, seen_tb = 0;
        for (uint32_t i = 0u; i < h.num_descriptors; ++i) {
            if (ds[i].layer_id == (uint16_t)SCAR_LID_POINT3D_VEL_E8) {
                CHECK_TRUE(ds[i].rank == 5u && scar_isfinite_f32(ds[i].gamma_scar), "Gate 6: P3D_E8 rank != 5");
                seen_e8 = 1;
            } else if (ds[i].layer_id == (uint16_t)SCAR_LID_POINT3D_VEL_TA) {
                CHECK_TRUE(ds[i].rows == 5u && ds[i].cols == 128u && ds[i].byte_len == scar_op_ta_bytes(5u, 128u), "Gate 6: P3D_TA dims invalid");
                seen_ta = 1;
            } else if (ds[i].layer_id == (uint16_t)SCAR_LID_POINT3D_VEL_TB) {
                CHECK_TRUE(ds[i].rows == 64u && ds[i].cols == 5u && ds[i].byte_len == scar_op_tb_bytes(64u, 5u), "Gate 6: P3D_TB dims invalid");
                CHECK_TRUE(scar_test_check_2bit_ternary(b + ds[i].byte_offset, 64u, 5u),
                           "Gate 6: P3D_TB trailing 2-bit slots unmasked or invalid");
                seen_tb = 1;
            }
        }
        scar_mmap_close(&mv);
        CHECK_TRUE(seen_e8 && seen_ta && seen_tb, "Gate 6: missing POINT3D_VEL_E8/TA/TB in exported Lean v9");
    }

    /* Verify exact 0.0-drift 3D inference parity between live trainer and reloaded CPU engine */
    ScarCpuEngine* e6 = NULL;
    CHECK_TRUE(scar_cpu_engine_load_mmap(p_3d5, NULL, &e6) == 0 && e6 != NULL, "Gate 6: reload failed");
    float zw6[64], xyz_tr[16 * 3], xyz_eng[16 * 3];
    CHECK_TRUE(scar_cpu_encode_world_prompt(e6, seq6, 32u, zw6) == 0 &&
               scar_lean_cpu_point_flow_3d_infer(tr6, zw6, 16u, 4u, xyz_tr) == 0 &&
               scar_cpu_point_flow_3d_infer(e6, zw6, 16u, 4u, xyz_eng) == 0,
               "Gate 6: 3D infer failed");
    float max_diff = 0.0f;
    for (int k = 0; k < 48; ++k) {
        CHECK_TRUE(scar_isfinite_f32(xyz_tr[k]) && scar_isfinite_f32(xyz_eng[k]), "Gate 6: non-finite 3D output");
        float d = fabsf(xyz_tr[k] - xyz_eng[k]);
        if (d > max_diff) max_diff = d;
    }
    CHECK_TRUE(max_diff < 1e-5f, "Gate 6: Lean trainer vs exported engine 3D scar parity drifted!");

    scar_cpu_engine_free(e6);
    scar_cpu_bus_state_free(&st6);
    scar_lean_cpu_free(tr6);
    unlink(p_3d5);
    printf("[PASS] Gate 6: Wave 2 Lean 3D Unified Scar r=5 (loss_3d=%.4f, tern_flips=%llu, max_3d_diff=%.2e)\n",
           last_loss_3d, (unsigned long long)total_tern_flips, max_diff);
    return 0;
}

/* ============================================================================
 * Gate 7 (Milestone M7-1): O(1)-in-M Cycle Workspace + Analytical GoldenSlice
 *                          Stiefel Update (U U^T = I_8) + scar_rank>=1 Guard
 * ============================================================================ */
static int test_gate7_m71_multicycle_and_goldenslice_adjoint(void) {
    const int pid = (int)getpid();
    char p_u0[512], p_u1[512], p_bad[512];
    CHECK_TRUE(scar_fmt_tmp_path(p_u0, sizeof(p_u0), "scar_lean_g7_u0_%d.sfield.scar", pid) == 0 &&
               scar_fmt_tmp_path(p_u1, sizeof(p_u1), "scar_lean_g7_u1_%d.sfield.scar", pid) == 0 &&
               scar_fmt_tmp_path(p_bad, sizeof(p_bad), "scar_lean_g7_bad_%d.sfield.scar", pid) == 0,
               "Gate 7: tmp path failed");

    const char* seed7 =
        "Milestone M7-1 Multi-Cycle O(1) Cayley Inline Update & GoldenSlice Analytical Adjoint.\n"
        "Stiefel manifold U U^T = I_8 preserved via 2-pass FP64 MGS2 orthonormalization.\n";

    /* 7a. scar_lean_cpu_init_from_t0 & CLI reject scar_rank == 0u */
    {
        ScarEngineConfig c0;
        scar_lean_default_config(&c0, 64u);
        c0.scar_rank = 0u;
        ScarLeanCpuTrainer* tr0 = NULL;
        CHECK_TRUE(scar_lean_cpu_init_from_t0(&c0, (const uint8_t*)seed7, strlen(seed7), NULL, &tr0) != 0 && tr0 == NULL,
                   "Gate 7a: scar_lean_cpu_init_from_t0 accepted scar_rank == 0u!");

        const char* lean_cands[4] = {
            "./build_san/scar_lean_cpu", "./scar_lean_cpu", "./build/scar_lean_cpu", "./native/build/scar_lean_cpu"
        };
        const char* lean_bin = scar_test_find_cli_bin(lean_cands, 4u);
        CHECK_TRUE(lean_bin != NULL, "Gate 7a: scar_lean_cpu binary not found!");
        {
            char cmd[1024];
            snprintf(cmd, sizeof(cmd), "%s train --d-model 64 --steps 1 --scar-rank 0 --out %s >/dev/null 2>&1", lean_bin, p_bad);
            CHECK_TRUE(scar_test_cli_rejected_cleanly(system(cmd)),
                       "Gate 7a: scar_lean_cpu train accepted --scar-rank 0!");
            unlink(p_bad);
        }
    }

    /* 7b. M = 2 cycles: inline E8 update (no O(M*m_act) cyc_cache), GoldenSlice updates & stays U U^T = I_8, loss descends */
    ScarEngineConfig c7;
    scar_lean_default_config(&c7, 64u);
    c7.num_cycles      = 2u;
    c7.scar_rank       = 4u;
    c7.num_mos_experts = 4u;
    c7.mos_top_k       = 1u;
    c7.s2_surprise_theta = 0.05f; /* Ensure cycle m=1 activates along with m=0! */

    ScarLeanCpuTrainer* tr7 = NULL;
    CHECK_TRUE(scar_lean_cpu_init_from_t0(&c7, (const uint8_t*)seed7, strlen(seed7), NULL, &tr7) == 0 && tr7 != NULL,
               "Gate 7b: init M=2 trainer failed");
    CHECK_TRUE(scar_lean_cpu_export_v9(tr7, p_u0) == 0, "Gate 7b: export initial v9 failed");

    float u0[8 * 64], u1[8 * 64];
    {
        ScarMmapView mv0;
        CHECK_TRUE(scar_mmap_open(p_u0, 0, &mv0) == 0, "Gate 7b: mmap u0 failed");
        const uint8_t* b = (const uint8_t*)mv0.base_ptr;
        ScarFieldHeaderV9 h;
        memcpy(&h, b, sizeof(h));
        const ScarTensorDescV9* ds = (const ScarTensorDescV9*)(const void*)(b + h.desc_offset);
        const ScarTensorDescV9* dg = scar_sfield_v9_find_desc(ds, h.num_descriptors, SCAR_LID_GOLDEN_U_LANG);
        CHECK_TRUE(dg != NULL && dg->byte_len == sizeof(u0), "Gate 7b: missing GOLDEN_U_LANG in u0");
        memcpy(u0, b + dg->byte_offset, sizeof(u0));
        scar_mmap_close(&mv0);
    }

    ScarBusStateO1 st7;
    CHECK_TRUE(scar_lean_cpu_bus_state_init(tr7, 2u, &st7) == 0, "Gate 7b: bus state init failed");

    uint8_t seq7[2 * 64];
    const size_t sl7 = strlen(seed7);
    for (size_t i = 0u; i < sizeof(seq7); ++i) {
        seq7[i] = (uint8_t)seed7[(i + (i / 64u) * 11u) % sl7];
    }

    float loss_start = 0.0f, loss_end = 0.0f;
    float u_step1[8 * 64];
    for (int s = 0; s < 8; ++s) {
        memset(st7.arena_ptr, 0, st7.total_allocated_bytes);
        ScarLeanStepMetrics m7;
        CHECK_TRUE(scar_lean_cpu_train_step_no_grad(tr7, &st7, seq7, NULL, 2u, 64u, 0.08f, 0.08f, &m7) == 0,
                   "Gate 7b: M=2 train step failed");
        CHECK_TRUE(m7.nan_inf_count == 0u && scar_isfinite_f32(m7.loss_total) && scar_isfinite_f32(m7.grad_norm) &&
                   m7.grad_norm > 0.0f && m7.max_norm_err < 1e-4f,
                   "Gate 7b: invalid M=2 metrics or norm drift");
        if (s == 0) {
            loss_start = m7.loss_total;
            CHECK_TRUE(scar_lean_cpu_export_v9(tr7, p_u1) == 0, "Gate 7b: export step1 v9 failed");
            ScarMmapView mv_s1;
            CHECK_TRUE(scar_mmap_open(p_u1, 0, &mv_s1) == 0, "Gate 7b: mmap step1 failed");
            const uint8_t* bs1 = (const uint8_t*)mv_s1.base_ptr;
            ScarFieldHeaderV9 hs1;
            memcpy(&hs1, bs1, sizeof(hs1));
            const ScarTensorDescV9* ds1 = (const ScarTensorDescV9*)(const void*)(bs1 + hs1.desc_offset);
            const ScarTensorDescV9* dg1 = scar_sfield_v9_find_desc(ds1, hs1.num_descriptors, SCAR_LID_GOLDEN_U_LANG);
            CHECK_TRUE(dg1 != NULL && dg1->byte_len == sizeof(u_step1), "Gate 7b: missing GOLDEN_U_LANG in step1");
            memcpy(u_step1, bs1 + dg1->byte_offset, sizeof(u_step1));
            scar_mmap_close(&mv_s1);
        }
        loss_end = m7.loss_total;
    }
    CHECK_TRUE(loss_end < loss_start, "Gate 7b: M=2 loss failed to descend across 8 steps!");

    /* Directional finite-difference check on GOLDEN_U_LANG step1 update: L_FY(U0 + eps*dU) < L_FY(U0 - eps*dU) */
    double fd_diff = 0.0;
    {
        ScarMmapView mv0;
        CHECK_TRUE(scar_mmap_open(p_u0, 0, &mv0) == 0, "Gate 7b FD: mmap u0 failed");
        uint8_t* img_copy = (uint8_t*)scar_aligned_alloc64(mv0.byte_len);
        CHECK_TRUE(img_copy != NULL, "Gate 7b FD: OOM");
        float* log_fd = (float*)malloc(2u * 64u * 256u * sizeof(float));
        CHECK_TRUE(log_fd != NULL, "Gate 7b FD: OOM logits");
        double loss_pm[2] = { 0.0, 0.0 };
        const double signs_pm[2] = { 0.25, -0.25 };
        for (int side = 0; side < 2; ++side) {
            memcpy(img_copy, mv0.base_ptr, mv0.byte_len);
            ScarFieldHeaderV9 hf;
            memcpy(&hf, img_copy, sizeof(hf));
            ScarTensorDescV9* df = (ScarTensorDescV9*)(void*)(img_copy + hf.desc_offset);
            ScarTensorDescV9* dgf = NULL;
            for (uint32_t i = 0u; i < hf.num_descriptors; ++i) {
                if (df[i].layer_id == SCAR_LID_GOLDEN_U_LANG) { dgf = &df[i]; break; }
            }
            CHECK_TRUE(dgf != NULL, "Gate 7b FD: missing GOLDEN_U_LANG");
            float* gu = (float*)(void*)(img_copy + dgf->byte_offset);
            for (size_t i = 0u; i < 8u * 64u; ++i) {
                gu[i] = (float)((double)u0[i] + signs_pm[side] * ((double)u_step1[i] - (double)u0[i]));
            }
            dgf->tensor_crc32 = scar_crc32_compute(img_copy + dgf->byte_offset, (size_t)dgf->byte_len, 0u);
            memcpy(img_copy, &hf, sizeof(hf));
            scar_test_reseal_v9_hdr_payload_only(img_copy, mv0.byte_len);

            FILE* f_fd = fopen(p_bad, "wb");
            CHECK_TRUE(f_fd != NULL && fwrite(img_copy, 1u, mv0.byte_len, f_fd) == mv0.byte_len,
                       "Gate 7b FD: write perturbed v9 failed");
            fclose(f_fd);

            ScarCpuEngine* efd = NULL;
            CHECK_TRUE(scar_cpu_engine_load_mmap(p_bad, NULL, &efd) == 0 && efd != NULL,
                       "Gate 7b FD: load perturbed v9 failed");
            ScarBusStateO1 sfd;
            CHECK_TRUE(scar_cpu_bus_state_init(efd, 2u, &sfd) == 0, "Gate 7b FD: bus state init failed");
            CHECK_TRUE(scar_cpu_forward_sequence(efd, &sfd, seq7, 2u, 64u, log_fd, NULL, NULL, NULL) == 0,
                       "Gate 7b FD: forward failed");
            double sum_l = 0.0;
            for (uint32_t b = 0u; b < 2u; ++b) {
                for (uint32_t t = 0u; t + 1u < 64u; ++t) {
                    uint32_t tgt = (uint32_t)seq7[b * 64u + t + 1u];
                    sum_l += scar_tsallis15_fenchel_young_loss_f64(log_fd + (b * 64u + t) * 256u, 256u, tgt, NULL, NULL);
                }
            }
            loss_pm[side] = sum_l / (2.0 * 63.0);
            scar_cpu_bus_state_free(&sfd);
            scar_cpu_engine_free(efd);
            unlink(p_bad);
        }
        fd_diff = loss_pm[0] - loss_pm[1];
        CHECK_TRUE(fd_diff < 0.0, "Gate 7b FD: GoldenSlice analytical update did not descend exact Tsallis-1.5 L_FY!");
        free(log_fd);
        free(img_copy);
        scar_mmap_close(&mv0);
    }

    CHECK_TRUE(scar_lean_cpu_export_v9(tr7, p_u1) == 0, "Gate 7b: export updated v9 failed");
    {
        ScarMmapView mv1;
        CHECK_TRUE(scar_mmap_open(p_u1, 0, &mv1) == 0, "Gate 7b: mmap u1 failed");
        const uint8_t* b = (const uint8_t*)mv1.base_ptr;
        ScarFieldHeaderV9 h;
        memcpy(&h, b, sizeof(h));
        const ScarTensorDescV9* ds = (const ScarTensorDescV9*)(const void*)(b + h.desc_offset);
        const ScarTensorDescV9* dg = scar_sfield_v9_find_desc(ds, h.num_descriptors, SCAR_LID_GOLDEN_U_LANG);
        CHECK_TRUE(dg != NULL && dg->byte_len == sizeof(u1), "Gate 7b: missing GOLDEN_U_LANG in u1");
        memcpy(u1, b + dg->byte_offset, sizeof(u1));
        scar_mmap_close(&mv1);
    }

    float max_delta_u = 0.0f;
    for (size_t i = 0u; i < 8u * 64u; ++i) {
        CHECK_TRUE(scar_isfinite_f32(u1[i]), "Gate 7b: non-finite element in updated golden_u_lang");
        float d = fabsf(u1[i] - u0[i]);
        if (d > max_delta_u) max_delta_u = d;
    }
    CHECK_TRUE(max_delta_u > 1e-4f, "Gate 7b: golden_u_lang did NOT update analytically!");

    double max_ortho_err = 0.0;
    for (int l = 0; l < 8; ++l) {
        for (int k = 0; k < 8; ++k) {
            double dot = 0.0;
            for (int d = 0; d < 64; ++d) {
                dot += (double)u1[l * 64 + d] * (double)u1[k * 64 + d];
            }
            double target = (l == k) ? 1.0 : 0.0;
            double err = fabs(dot - target);
            if (err > max_ortho_err) max_ortho_err = err;
        }
    }
    CHECK_TRUE(max_ortho_err < 1e-4, "Gate 7b: golden_u_lang violated Stiefel orthonormality U U^T = I_8!");

    /* Verify zero-drift forward parity after inline M=2 + GoldenSlice update */
    ScarCpuEngine* eng7 = NULL;
    CHECK_TRUE(scar_cpu_engine_load_mmap(p_u1, NULL, &eng7) == 0 && eng7 != NULL, "Gate 7b: reload M=2 crystal failed");
    ScarBusStateO1 st_e7;
    CHECK_TRUE(scar_cpu_bus_state_init(eng7, 2u, &st_e7) == 0, "Gate 7b: eng7 bus state init failed");
    memset(st7.arena_ptr, 0, st7.total_allocated_bytes);
    float* log_tr = (float*)malloc(2u * 64u * 256u * sizeof(float));
    float* log_eg = (float*)malloc(2u * 64u * 256u * sizeof(float));
    CHECK_TRUE(log_tr && log_eg, "Gate 7b: OOM logits");
    CHECK_TRUE(scar_lean_cpu_forward_sequence(tr7, &st7, seq7, 2u, 64u, log_tr, NULL, NULL, NULL) == 0 &&
               scar_cpu_forward_sequence(eng7, &st_e7, seq7, 2u, 64u, log_eg, NULL, NULL, NULL) == 0,
               "Gate 7b: parity forward failed");
    float max_ld = 0.0f;
    for (size_t i = 0u; i < 2u * 64u * 256u; ++i) {
        float d = fabsf(log_tr[i] - log_eg[i]);
        max_ld = scar_test_fmax_nan_prop_f32(max_ld, d);
    }
    CHECK_TRUE(scar_test_err_within_f64((double)max_ld, 1e-5), "Gate 7b: live M=2 trainer vs exported engine drifted!");

    free(log_tr); free(log_eg);
    scar_cpu_bus_state_free(&st_e7);
    scar_cpu_engine_free(eng7);
    scar_cpu_bus_state_free(&st7);
    scar_lean_cpu_free(tr7);
    unlink(p_u0); unlink(p_u1);

    /* Gate 7c (SOV-01): scar_lean_cpu CLI train exports BOTH atomic best (.best.sfield.scar) & final crystals */
    {
        const char* lean_cands[4] = {
            "./build_san/scar_lean_cpu", "./scar_lean_cpu", "./build/scar_lean_cpu", "./native/build/scar_lean_cpu"
        };
        const char* lean_bin = scar_test_find_cli_bin(lean_cands, 4u);
        CHECK_TRUE(lean_bin != NULL, "Gate 7c: scar_lean_cpu binary not found");

        char p_final[512], p_best[512], p_us[512], p_best_us[512], p_stel[512], cmd[2048];
        int pid7 = (int)getpid();
        (void)scar_fmt_tmp_path(p_final, sizeof(p_final), "scar_g7_sov01_%d.sfield.scar", pid7);
        (void)scar_fmt_tmp_path(p_us,    sizeof(p_us),    "scar_g7_sov01_%d.uscar", pid7);
        (void)scar_fmt_tmp_path(p_stel,  sizeof(p_stel),  "scar_g7_sov01_%d.stel", pid7);
        CHECK_TRUE(scar_cli_derive_best_sfield_path(p_final, p_best, sizeof(p_best)) == 0 &&
                   scar_cli_derive_best_uscar_path(p_us, p_best_us, sizeof(p_best_us)) == 0,
                   "Gate 7c: V701-SOV-01 path derivation failed");
        unlink(p_final); unlink(p_best); unlink(p_us); unlink(p_best_us); unlink(p_stel);

        CHECK_TRUE(uscar_v2_create_file(p_us, 64u, 64u, 4u, 4u, 4u) == 0,
                   "Gate 7c: V701-SOV-01 create temp .uscar v2 failed");

        /* Standard CPU train + --uscar exports final, .best.sfield.scar, AND .best.uscar */
        snprintf(cmd, sizeof(cmd),
                 "%s train --d-model 64 --batch 2 --seq-len 32 --steps 2 --uscar %s --out %s >/dev/null 2>&1",
                 lean_bin, p_us, p_final);
        int rc_cli = system(cmd);
        CHECK_TRUE(rc_cli != -1 && WIFEXITED(rc_cli) && WEXITSTATUS(rc_cli) == 0,
                   "Gate 7c: SOV-01 scar_lean_cpu train --uscar failed");

        ScarMmapView mv_f, mv_b, mv_u;
        memset(&mv_f, 0, sizeof(mv_f)); mv_f.fd = -1;
        memset(&mv_b, 0, sizeof(mv_b)); mv_b.fd = -1;
        memset(&mv_u, 0, sizeof(mv_u)); mv_u.fd = -1;
        CHECK_TRUE(scar_mmap_open(p_final, 0, &mv_f) == 0 &&
                   scar_sfield_v9_verify_layout_bytes((const uint8_t*)mv_f.base_ptr, mv_f.byte_len, 1) == 0,
                   "Gate 7c: SOV-01 final .sfield.scar missing or invalid");
        CHECK_TRUE(scar_mmap_open(p_best, 0, &mv_b) == 0 &&
                   scar_sfield_v9_verify_layout_bytes((const uint8_t*)mv_b.base_ptr, mv_b.byte_len, 1) == 0,
                   "Gate 7c: SOV-01 .best.sfield.scar missing or invalid");
        CHECK_TRUE(scar_mmap_open(p_best_us, 0, &mv_u) == 0 &&
                   uscar_v2_verify_full_bytes((const uint8_t*)mv_u.base_ptr, mv_u.byte_len) == 0,
                   "Gate 7c: V701-SOV-01 .best.uscar missing or invalid");
        scar_mmap_close(&mv_f);
        scar_mmap_close(&mv_b);
        scar_mmap_close(&mv_u);

        /* CPU --auto-grow + --uscar also exports valid .best.sfield.scar and .best.uscar */
        unlink(p_final); unlink(p_best); unlink(p_best_us);
        snprintf(cmd, sizeof(cmd),
                 "%s train --d-model 64 --batch 2 --seq-len 32 --steps 4 --auto-grow --grow-d-world 64 --grow-cycles 1 --grow-experts 4 --uscar %s --out %s >/dev/null 2>&1",
                 lean_bin, p_us, p_final);
        rc_cli = system(cmd);
        CHECK_TRUE(rc_cli != -1 && WIFEXITED(rc_cli) && WEXITSTATUS(rc_cli) == 0,
                   "Gate 7c: V701-SOV-01 scar_lean_cpu train --auto-grow --uscar failed");
        CHECK_TRUE(scar_mmap_open(p_final, 0, &mv_f) == 0 &&
                   scar_sfield_v9_verify_layout_bytes((const uint8_t*)mv_f.base_ptr, mv_f.byte_len, 1) == 0 &&
                   scar_mmap_open(p_best, 0, &mv_b) == 0 &&
                   scar_sfield_v9_verify_layout_bytes((const uint8_t*)mv_b.base_ptr, mv_b.byte_len, 1) == 0 &&
                   scar_mmap_open(p_best_us, 0, &mv_u) == 0 &&
                   uscar_v2_verify_full_bytes((const uint8_t*)mv_u.base_ptr, mv_u.byte_len) == 0,
                   "Gate 7c: V701-SOV-01 CPU --auto-grow missed valid final/.best.sfield.scar/.best.uscar");
        scar_mmap_close(&mv_f);
        scar_mmap_close(&mv_b);
        scar_mmap_close(&mv_u);

        /* V701-SOV-01 anti-aliasing fail-closed: --out == --uscar and --out == --stel rejected without corrupting --uscar */
        snprintf(cmd, sizeof(cmd),
                 "%s train --d-model 64 --batch 1 --seq-len 16 --steps 1 --uscar %s --out %s >/dev/null 2>&1",
                 lean_bin, p_us, p_us);
        CHECK_TRUE(scar_test_cli_rejected_cleanly(system(cmd)),
                   "Gate 7c: V701-SOV-01 accepted --out aliasing --uscar!");
        snprintf(cmd, sizeof(cmd),
                 "%s train --d-model 64 --batch 1 --seq-len 16 --steps 1 --stel %s --out %s >/dev/null 2>&1",
                 lean_bin, p_stel, p_stel);
        CHECK_TRUE(scar_test_cli_rejected_cleanly(system(cmd)) && access(p_stel, F_OK) != 0,
                   "Gate 7c: V701-SOV-01 accepted --out aliasing --stel or created aliased .stel!");

        /* R2-SOV-02: CPU/Metal --auto-grow (d=64 -> td=128) auto-creates --uscar at td=128, promotes BOTH final & best to td=128, and passes infer */
        {
            char p_ag_f[512], p_ag_b[512], p_ag_u[512], p_ag_bu[512];
            (void)scar_fmt_tmp_path(p_ag_f, sizeof(p_ag_f), "scar_g7_r2ag_%d.sfield.scar", pid7);
            (void)scar_fmt_tmp_path(p_ag_u, sizeof(p_ag_u), "scar_g7_r2ag_%d.uscar",       pid7);
            CHECK_TRUE(scar_cli_derive_best_sfield_path(p_ag_f, p_ag_b, sizeof(p_ag_b)) == 0 &&
                       scar_cli_derive_best_uscar_path(p_ag_u, p_ag_bu, sizeof(p_ag_bu)) == 0,
                       "Gate 7c: R2-SOV-02 path derivation failed");
            unlink(p_ag_f); unlink(p_ag_b); unlink(p_ag_u); unlink(p_ag_bu);

            /* --uscar does NOT exist beforehand; must auto-create at td=128 and promote both final & best to d_world=128 */
            snprintf(cmd, sizeof(cmd),
                     "%s train --d-model 64 --batch 2 --seq-len 32 --steps 8 --auto-grow --uscar %s --out %s >/dev/null 2>&1",
                     lean_bin, p_ag_u, p_ag_f);
            rc_cli = system(cmd);
            CHECK_TRUE(rc_cli != -1 && WIFEXITED(rc_cli) && WEXITSTATUS(rc_cli) == 0,
                       "Gate 7c: R2-SOV-02 scar_lean_cpu train --auto-grow with missing --uscar failed");

            ScarMmapView mv_af, mv_ab, mv_au, mv_abu;
            memset(&mv_af, 0, sizeof(mv_af)); mv_af.fd = -1;
            memset(&mv_ab, 0, sizeof(mv_ab)); mv_ab.fd = -1;
            memset(&mv_au, 0, sizeof(mv_au)); mv_au.fd = -1;
            memset(&mv_abu, 0, sizeof(mv_abu)); mv_abu.fd = -1;
            CHECK_TRUE(scar_mmap_open(p_ag_f, 0, &mv_af) == 0 &&
                       scar_sfield_v9_verify_layout_bytes((const uint8_t*)mv_af.base_ptr, mv_af.byte_len, 1) == 0 &&
                       scar_mmap_open(p_ag_b, 0, &mv_ab) == 0 &&
                       scar_sfield_v9_verify_layout_bytes((const uint8_t*)mv_ab.base_ptr, mv_ab.byte_len, 1) == 0 &&
                       scar_mmap_open(p_ag_u, 0, &mv_au) == 0 &&
                       uscar_v2_verify_full_bytes((const uint8_t*)mv_au.base_ptr, mv_au.byte_len) == 0 &&
                       scar_mmap_open(p_ag_bu, 0, &mv_abu) == 0 &&
                       uscar_v2_verify_full_bytes((const uint8_t*)mv_abu.base_ptr, mv_abu.byte_len) == 0,
                       "Gate 7c: R2-SOV-02 auto-grow outputs missing or failed CRC/layout check");
            ScarFieldHeaderV9 hf9, hb9;
            UScarHeaderV2 hu2, hbu2;
            memcpy(&hf9,  mv_af.base_ptr,  sizeof(hf9));
            memcpy(&hb9,  mv_ab.base_ptr,  sizeof(hb9));
            memcpy(&hu2,  mv_au.base_ptr,  sizeof(hu2));
            memcpy(&hbu2, mv_abu.base_ptr, sizeof(hbu2));
            CHECK_TRUE(hf9.d_world == 128u && hb9.d_world == 128u &&
                       hu2.d_world == 128u && hu2.d_bus == 128u &&
                       hbu2.d_world == 128u && hbu2.d_bus == 128u &&
                       (hf9.flags & SCAR_SFIELD_FLAG_LEAN_CORE) == 0u &&
                       (hb9.flags & SCAR_SFIELD_FLAG_LEAN_CORE) == 0u,
                       "Gate 7c: R2-SOV-02 final/best/uscar/best.uscar dimension mismatch after auto-grow!");
            scar_mmap_close(&mv_af); scar_mmap_close(&mv_ab);
            scar_mmap_close(&mv_au); scar_mmap_close(&mv_abu);

            /* Both (final, uscar) and (best, best.uscar) must load and infer cleanly on CPU */
            snprintf(cmd, sizeof(cmd),
                     "%s infer --backend cpu --model %s --uscar %s --gen-bytes 8 >/dev/null 2>&1",
                     lean_bin, p_ag_f, p_ag_u);
            rc_cli = system(cmd);
            CHECK_TRUE(rc_cli != -1 && WIFEXITED(rc_cli) && WEXITSTATUS(rc_cli) == 0,
                       "Gate 7c: R2-SOV-02 CPU infer failed on auto-grow final + uscar!");
            snprintf(cmd, sizeof(cmd),
                     "%s infer --backend cpu --model %s --uscar %s --gen-bytes 8 >/dev/null 2>&1",
                     lean_bin, p_ag_b, p_ag_bu);
            rc_cli = system(cmd);
            CHECK_TRUE(rc_cli != -1 && WIFEXITED(rc_cli) && WEXITSTATUS(rc_cli) == 0,
                       "Gate 7c: R2-SOV-02 CPU infer failed on auto-grow best + best.uscar!");

            /* On macOS with local Metal GPU, also verify Zero-Copy Metal infer on BOTH final & best */
#ifdef __APPLE__
            if (getenv("GITHUB_ACTIONS") == NULL) {
                const char* m_cands[4] = {
                    "./build_san/scar_lean_metal", "./scar_lean_metal", "./build/scar_lean_metal", "./native/build/scar_lean_metal"
                };
                const char* m_bin = scar_test_find_cli_bin(m_cands, 4u);
                CHECK_TRUE(m_bin != NULL, "Gate 7c: scar_lean_metal binary not found on local macOS");
                snprintf(cmd, sizeof(cmd),
                         "/usr/bin/lockf -k /tmp/scar_mps_gpu.lock %s infer --backend metal --model %s --uscar %s --gen-bytes 8 >/dev/null 2>&1",
                         m_bin, p_ag_f, p_ag_u);
                rc_cli = system(cmd);
                CHECK_TRUE(rc_cli != -1 && WIFEXITED(rc_cli) && WEXITSTATUS(rc_cli) == 0,
                           "Gate 7c: R2-SOV-02 Metal infer failed on auto-grow final + uscar!");
                snprintf(cmd, sizeof(cmd),
                         "/usr/bin/lockf -k /tmp/scar_mps_gpu.lock %s infer --backend metal --model %s --uscar %s --gen-bytes 8 >/dev/null 2>&1",
                         m_bin, p_ag_b, p_ag_bu);
                rc_cli = system(cmd);
                CHECK_TRUE(rc_cli != -1 && WIFEXITED(rc_cli) && WEXITSTATUS(rc_cli) == 0,
                           "Gate 7c: R2-SOV-02 Metal infer failed on auto-grow best + best.uscar!");
            } else {
                printf("  [Gate 7c] [SKIP] GITHUB_ACTIONS headless macOS runner: skipping live Metal GPU infer\n");
            }
#endif

            /* Fail-closed checks: --auto-grow --steps 1 rejected, and pre-existing d=64 --uscar with td=128 rejected without corruption */
            snprintf(cmd, sizeof(cmd),
                     "%s train --d-model 64 --batch 1 --seq-len 16 --steps 1 --auto-grow --out %s >/dev/null 2>&1",
                     lean_bin, p_ag_f);
            CHECK_TRUE(scar_test_cli_rejected_cleanly(system(cmd)),
                       "Gate 7c: R2-SOV-01/02 accepted --auto-grow --steps 1!");

            snprintf(cmd, sizeof(cmd),
                     "%s train --d-model 64 --batch 2 --seq-len 32 --steps 4 --auto-grow --uscar %s --out %s >/dev/null 2>&1",
                     lean_bin, p_us, p_ag_f);
            CHECK_TRUE(scar_test_cli_rejected_cleanly(system(cmd)),
                       "Gate 7c: R2-SOV-02 accepted mismatched pre-existing d=64 --uscar for td=128!");
            CHECK_TRUE(scar_mmap_open(p_us, 0, &mv_au) == 0 &&
                       uscar_v2_verify_full_bytes((const uint8_t*)mv_au.base_ptr, mv_au.byte_len) == 0,
                       "Gate 7c: R2-SOV-02 mismatched --uscar rejection corrupted pre-existing .uscar!");
            scar_mmap_close(&mv_au);

            /* R3-SOV-01: Pre-existing 0-byte corrupt --uscar and dangling --uscar symlink must fail closed without clobbering */
            {
                char p_zero_u[512], p_dang_u[512], p_dang_tgt[512];
                (void)scar_fmt_tmp_path(p_zero_u,   sizeof(p_zero_u),   "scar_g7_r3z_%d.uscar",    pid7);
                (void)scar_fmt_tmp_path(p_dang_u,   sizeof(p_dang_u),   "scar_g7_r3d_%d.uscar",    pid7);
                (void)scar_fmt_tmp_path(p_dang_tgt, sizeof(p_dang_tgt), "scar_g7_r3miss_%d.uscar", pid7);
                unlink(p_zero_u); unlink(p_dang_u); unlink(p_dang_tgt);
                FILE* fz = fopen(p_zero_u, "wb");
                CHECK_TRUE(fz != NULL, "Gate 7c: R3-SOV-01 create 0-byte .uscar");
                fclose(fz);
                snprintf(cmd, sizeof(cmd),
                         "%s train --d-model 64 --batch 2 --seq-len 32 --steps 4 --auto-grow --uscar %s --out %s >/dev/null 2>&1",
                         lean_bin, p_zero_u, p_ag_f);
                struct stat st_z;
                CHECK_TRUE(scar_test_cli_rejected_cleanly(system(cmd)) &&
                           lstat(p_zero_u, &st_z) == 0 && st_z.st_size == 0,
                           "Gate 7c: R3-SOV-01 overwrote or accepted pre-existing 0-byte --uscar!");

                CHECK_TRUE(symlink(p_dang_tgt, p_dang_u) == 0, "Gate 7c: R3-SOV-01 create dangling symlink");
                snprintf(cmd, sizeof(cmd),
                         "%s train --d-model 64 --batch 2 --seq-len 32 --steps 4 --auto-grow --uscar %s --out %s >/dev/null 2>&1",
                         lean_bin, p_dang_u, p_ag_f);
                struct stat st_d;
                CHECK_TRUE(scar_test_cli_rejected_cleanly(system(cmd)) &&
                           lstat(p_dang_u, &st_d) == 0 && S_ISLNK(st_d.st_mode),
                           "Gate 7c: R3-SOV-01 overwrote or accepted dangling --uscar symlink!");
                unlink(p_zero_u); unlink(p_dang_u); unlink(p_dang_tgt);
            }

            unlink(p_ag_f); unlink(p_ag_b); unlink(p_ag_u); unlink(p_ag_bu);

            /* Gate 7d (Full-Native 5-Auditor Hardening):
             * 1. O(1) 12-slot 2-level sqrt(N_chunks) WY backward with N_chunks > 12 (T=768, wy_chunk_size=16)
             *    exercises BOTH cached_local==1 and cached_local==0 replay branches cleanly!
             * 2. --3d-out to unwritable path fails closed (non-zero CLI exit, no silent swallow). */
            {
                ScarEngineConfig c_wy;
                scar_lean_default_config(&c_wy, 64u);
                c_wy.num_cycles    = 1u;
                c_wy.wy_chunk_size = 16u;
                c_wy.f2_coalesce_theta = 0.0f; /* Force high pulse count (> 12 chunks!) */
                ScarLeanCpuTrainer* tr_wy = NULL;
                CHECK_TRUE(scar_lean_cpu_init_from_t0(&c_wy, (const uint8_t*)"wy_o1_ckpt_seed", 15u, NULL, &tr_wy) == 0 && tr_wy != NULL,
                           "Gate 7d WY O(1) init failed");
                ScarBusStateO1 st_wy;
                CHECK_TRUE(scar_lean_cpu_bus_state_init(tr_wy, 1u, &st_wy) == 0, "Gate 7d WY O(1) bus init failed");
                const uint32_t T_long = 768u;
                uint8_t* seq_long = (uint8_t*)malloc(T_long);
                CHECK_TRUE(seq_long != NULL, "Gate 7d OOM");
                for (uint32_t i = 0u; i < T_long; ++i) {
                    seq_long[i] = (uint8_t)('A' + (i % 26u));
                }
                size_t sb_wy0 = st_wy.total_allocated_bytes;
                ScarLeanStepMetrics m_wy0, m_wy1;
                CHECK_TRUE(scar_lean_cpu_train_step_no_grad(tr_wy, &st_wy, seq_long, NULL, 1u, T_long, 0.05f, 0.05f, &m_wy0) == 0 &&
                           scar_isfinite_f32(m_wy0.loss_total) && m_wy0.grad_norm > 0.0f &&
                           st_wy.total_allocated_bytes == sb_wy0,
                           "Gate 7d O(1) 12-slot WY step 0 failed");
                CHECK_TRUE(scar_lean_cpu_train_step_no_grad(tr_wy, &st_wy, seq_long, NULL, 1u, T_long, 0.05f, 0.05f, &m_wy1) == 0 &&
                           scar_isfinite_f32(m_wy1.loss_total) && m_wy1.loss_total < m_wy0.loss_total &&
                           st_wy.total_allocated_bytes == sb_wy0,
                           "Gate 7d O(1) 12-slot WY step 1 did not decrease loss");
                free(seq_long);
                scar_cpu_bus_state_free(&st_wy);
                scar_lean_cpu_free(tr_wy);

                /* Verify --3d-out error is surfaced (not silently swallowed!) */
                char p_3d_m[256];
                CHECK_TRUE(scar_fmt_tmp_path(p_3d_m, sizeof(p_3d_m), "scar_g7d_3d_%d.sfield.scar", (int)getpid()) == 0,
                           "Gate 7d tmp path failed");
                unlink(p_3d_m);
                ScarEngineConfig c_3d;
                scar_lean_default_config(&c_3d, 64u);
                c_3d.enable_point_3d = 1u;
                CHECK_TRUE(scar_build_crystal_model_v9(p_3d_m, &c_3d, (const uint8_t*)"g7d_3d", 6u) == 0,
                           "Gate 7d init 3d model failed");
                char cmd_ply[1024];
                snprintf(cmd_ply, sizeof(cmd_ply),
                         "%s infer --backend cpu --model %s --prompt hi --gen-bytes 2 --3d --3d-points 16 --3d-steps 2 --3d-out /nonexistent_scar_dir_7d_%d/out.ply >/dev/null 2>&1",
                         lean_bin, p_3d_m, (int)getpid());
                CHECK_TRUE(scar_test_cli_rejected_cleanly(system(cmd_ply)),
                           "Gate 7d: --3d-out unwritable path was silently swallowed (exited 0)!");
                unlink(p_3d_m);
            }

            /* Gate 7e (Wave 6A): Dual-Cone MoS + Polar 4-Step PointScarFlow 3D + sym_h8 Lean training & export parity */
            {
                ScarEngineConfig c6a;
                scar_lean_default_config(&c6a, 64u);
                c6a.num_cycles = 1u;
                c6a.base_rank = 20u;
                c6a.num_mos_experts = 4u;
                c6a.mos_top_k = 2u;
                c6a.mos_rank = 6u; /* r_tot = 32 > SCAR_CAYLEY_R_TILE_MAX (24) -> exercises 2K-1 Palindromic Strang adjoint! */
                c6a.enable_point_3d = 1u;
                c6a.enable_mos_dual_cone = 1u;
                const char* s6a = "Wave 6A Palindromic Strang + Dual-Cone MoS + Polar 4-Step PointScarFlow 3D!";
                ScarLeanCpuTrainer* tr6 = NULL;
                CHECK_TRUE(scar_lean_cpu_init_from_t0(&c6a, (const uint8_t*)s6a, strlen(s6a), NULL, &tr6) == 0 && tr6 != NULL,
                           "Gate 7e Wave 6A Lean init failed");
                ScarBusStateO1 st6;
                CHECK_TRUE(scar_lean_cpu_bus_state_init(tr6, 1u, &st6) == 0, "Gate 7e bus init failed");
                ScarLeanStepMetrics m0, m_last;
                memset(&m0, 0, sizeof(m0));
                memset(&m_last, 0, sizeof(m_last));
                for (int s = 0; s < 6; ++s) {
                    ScarLeanStepMetrics ms;
                    CHECK_TRUE(scar_lean_cpu_train_step_no_grad(tr6, &st6, (const uint8_t*)s6a, NULL, 1u, (uint32_t)strlen(s6a),
                                                                0.04f, 0.04f, &ms) == 0 &&
                               scar_isfinite_f32(ms.loss_total) && scar_isfinite_f32(ms.loss_point_flow_3d) &&
                               ms.loss_point_flow_3d >= 0.0f && ms.grad_norm > 0.0f,
                               "Gate 7e Wave 6A Lean train step failed");
                    if (s == 0) m0 = ms;
                    m_last = ms;
                }
                CHECK_TRUE(m_last.loss_total < m0.loss_total, "Gate 7e Wave 6A loss did not descend");
                char p6a[256];
                CHECK_TRUE(scar_fmt_tmp_path(p6a, sizeof(p6a), "scar_g7e_6a_%d.sfield.scar", (int)getpid()) == 0,
                           "Gate 7e tmp path");
                unlink(p6a);
                CHECK_TRUE(scar_lean_cpu_export_v9(tr6, p6a) == 0, "Gate 7e export v9 failed");
                ScarCpuEngine* e6 = NULL;
                CHECK_TRUE(scar_cpu_engine_load_mmap(p6a, NULL, &e6) == 0 && e6 != NULL, "Gate 7e reload v9 failed");
                ScarEngineConfig g6;
                CHECK_TRUE(scar_cpu_engine_get_config(e6, &g6) == 0 && g6.enable_mos_dual_cone == 1u && g6.enable_point_3d == 1u,
                           "Gate 7e reload lost dual_cone or point_3d flag");
                float z_w[64], xyz_out[16 * 3];
                scar_build_harmonic_unit_frame_f32(z_w, 1, 64, 6006ULL);
                CHECK_TRUE(scar_cpu_point_flow_3d_infer(e6, z_w, 16u, 4u, xyz_out) == 0 &&
                           scar_test_all_finite_f32(xyz_out, 16u * 3u),
                           "Gate 7e exported Polar 3D inference failed");
                scar_cpu_engine_free(e6);
                unlink(p6a);
                scar_cpu_bus_state_free(&st6);
                scar_lean_cpu_free(tr6);
            }
        }

        unlink(p_final); unlink(p_best); unlink(p_us); unlink(p_best_us); unlink(p_stel);
    }

    printf("[PASS] Gate 7: M7-1/SOV-01 M=2 O(1)-in-M inline cycle + GoldenSlice Stiefel adjoint + dual best/final CLI export (loss %.4f->%.4f, fd_dL=%.2e, dU=%.4f, ortho_err=%.2e, export_diff=%.2e)\n",
           loss_start, loss_end, fd_diff, max_delta_u, max_ortho_err, max_ld);
    return 0;
}

int main(void) {
    printf("=== Sovereign Native C99 SIMD Scar Lean (8-Stage L1..L8) Verification Suite ===\n");
    if (test_gate1_lean_config_and_container() != 0) return 1;
    if (test_gate2_scache_o1_invariance() != 0) return 1;
    if (test_gate3_and_gate4_training_and_zero_drift_export() != 0) return 1;
    if (test_gate5_high_rank_uscar_isometric_and_proper_time() != 0) return 1;
    if (test_gate6_lean_3d_unified_scar_rank5() != 0) return 1;
    if (test_gate7_m71_multicycle_and_goldenslice_adjoint() != 0) return 1;
    printf("=== ALL 7 SOVEREIGN SCAR LEAN C99 GATES PASSED 100%% ===\n");
    return 0;
}
