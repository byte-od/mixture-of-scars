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
 *           + ProperTime SO(2) toggle (enable_proper_time_phase = 0 vs 1)
 */

#if !defined(_POSIX_C_SOURCE) || _POSIX_C_SOURCE < 200809L
#define _POSIX_C_SOURCE 200809L
#endif

#include "scar_model_layout.h"

#include <float.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <unistd.h>

extern int scar_expand_model_v9_isometric(
    const char* in_path,
    const char* out_path,
    uint32_t target_d_form,
    uint32_t target_d_world,
    uint32_t target_d_bus,
    uint32_t target_d_key,
    uint32_t target_cycles
);

#define CHECK_TRUE(cond, msg)                                                              \
    do {                                                                                   \
        if (!(cond)) {                                                                     \
            fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, (msg));              \
            return 1;                                                                      \
        }                                                                                  \
    } while (0)

static float vec_cos_f32(const float* a, const float* b, size_t n) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0u; i < n; ++i) {
        double va = (double)a[i];
        double vb = (double)b[i];
        dot += va * vb;
        na  += va * va;
        nb  += vb * vb;
    }
    if (na <= 1e-30 || nb <= 1e-30) return 0.0f;
    return (float)(dot / (sqrt(na) * sqrt(nb)));
}

static int has_lid_in_v9(const ScarTensorDescV9* ds, uint32_t nd, uint16_t lid) {
    for (uint32_t i = 0u; i < nd; ++i) {
        if (ds[i].layer_id == lid) return 1;
    }
    return 0;
}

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
    CHECK_TRUE(memcmp(hdr.magic, "SCARFDv9", 8u) == 0 && hdr.version == 9u, "Invalid v9 header");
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
    CHECK_TRUE(!has_lid_in_v9(ds, hdr.num_descriptors, SCAR_LID_VALUE_POLE), "VALUE_POLE present in Lean");
    CHECK_TRUE(has_lid_in_v9(ds, hdr.num_descriptors, SCAR_LID_GOLDEN_U_LANG), "Mandatory GOLDEN_U_LANG missing in Lean!");
    CHECK_TRUE(!has_lid_in_v9(ds, hdr.num_descriptors, SCAR_LID_BEHRENS_SCHARF), "BEHRENS_SCHARF present in Lean");
    CHECK_TRUE(!has_lid_in_v9(ds, hdr.num_descriptors, SCAR_LID_POINT3D_POLES), "POINT3D_POLES present in default Lean");
    CHECK_TRUE(!has_lid_in_v9(ds, hdr.num_descriptors, SCAR_LID_TRI_COMPASS_E8), "TRI_COMPASS_E8 present in Lean");
    CHECK_TRUE(!has_lid_in_v9(ds, hdr.num_descriptors, SCAR_LID_POINT3D_VEL_E8), "POINT3D_VEL_E8 present in default Lean");
    CHECK_TRUE(!has_lid_in_v9(ds, hdr.num_descriptors, (uint16_t)SCAR_LID_MIX_W_E8(0)), "MIX_W_E8 present in Lean");
    CHECK_TRUE(!has_lid_in_v9(ds, hdr.num_descriptors, (uint16_t)SCAR_LID_MIX_F_E8(0)), "MIX_F_E8 present in Lean");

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
    for (uint32_t i = 0u; i < hdr.num_descriptors; ++i) {
        if (ds[i].layer_id == SCAR_LID_HEAD_SCALARS) {
            uint32_t rl = 99u, bs = 99u;
            scar_unpack_sfield_bus_caps(ds[i].rank, hdr.flags, &rl, &bs);
            CHECK_TRUE(rl == 0u && bs == 0u, "Unpacked bus_caps != (0, 0)");
            const float* hs = (const float*)(const void*)(base + ds[i].byte_offset);
            CHECK_TRUE(hs[13] == 1.0f && hs[14] == 0.0f && hs[15] == 0.0f, "Lean tier_mix != {1, 0, 0}");
        }
    }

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
        x_ext[0] = 1e20f; x_ext[1] = -1e20f; x_ext[2] = -0.0f; x_ext[3] = scar_bits_to_f32(0x7FC00000u);
        dy_ext[0] = 1e18f; dy_ext[1] = 2e18f;
        scar_unit_row_2e_f32(x_ext, u_ext, 64, 1e-12f);
        scar_unit_row_bwd_2e_f32(x_ext, u_ext, dy_ext, dx_ext, 64, 1e-12f);
        CHECK_TRUE(fabsf(sqrtf(u_ext[0] * u_ext[0] + u_ext[1] * u_ext[1]) - 1.0f) < 1e-5f, "1e20 unit_2e failed");
        for (int i = 0; i < 64; ++i) {
            CHECK_TRUE(scar_isfinite_f32(u_ext[i]) && scar_isfinite_f32(dx_ext[i]), "1e20/NaN bwd_2e non-finite");
        }

        memset(x_ext, 0, sizeof(x_ext));
        x_ext[0] = 1.4e-42f; x_ext[1] = -1.4e-42f; /* deep subnormal */
        scar_unit_row_2e_f32(x_ext, u_ext, 64, 1e-12f);
        CHECK_TRUE(fabsf(sqrtf(u_ext[0] * u_ext[0] + u_ext[1] * u_ext[1]) - 1.0f) < 1e-4f, "subnormal 1e-42 unit_2e failed");

        memset(x_ext, 0, sizeof(x_ext));
        x_ext[0] = 0.5f * FLT_MAX; x_ext[1] = -0.5f * FLT_MAX;
        scar_unit_row_2e_f32(x_ext, u_ext, 64, 1e-12f);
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
    scar_lean_cpu_bus_state_init(tr, B, &st_live);
    scar_cpu_bus_state_init(eng_reloaded, B, &st_reload);

    float* log_live   = (float*)malloc((size_t)B * T * 256u * sizeof(float));
    float* log_reload = (float*)malloc((size_t)B * T * 256u * sizeof(float));
    uint8_t* act_live   = (uint8_t*)malloc((size_t)B * T);
    uint8_t* act_reload = (uint8_t*)malloc((size_t)B * T);

    CHECK_TRUE(scar_lean_cpu_forward_sequence(tr, &st_live, batch, B, T, log_live, NULL, act_live, NULL) == 0,
               "live trainer forward failed");
    CHECK_TRUE(scar_cpu_forward_sequence(eng_reloaded, &st_reload, batch, B, T, log_reload, NULL, act_reload, NULL) == 0,
               "reloaded engine forward failed");

    float cos_drift = vec_cos_f32(log_live, log_reload, (size_t)B * T * 256u);
    float max_logit_diff = 0.0f;
    for (size_t i = 0u; i < (size_t)B * T * 256u; ++i) {
        float df_i = fabsf(log_live[i] - log_reload[i]);
        if (df_i > max_logit_diff) max_logit_diff = df_i;
    }
    CHECK_TRUE(cos_drift > 0.999999f && max_logit_diff < 1e-6f, "Export anneal drift != 0.0!");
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
            scar_unit_row_2e_f32(q_obs + i * 64, q_obs + i * 64, 64, 1e-12f);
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
        scar_lean_cpu_bus_state_init(tr20, 1u, &s_pre);
        scar_lean_cpu_bus_state_init(tr20, 1u, &s_post);
        float l_pre[32 * 256], l_post[32 * 256];
        scar_lean_cpu_forward_sequence(tr20, &s_pre, b_seq, 1u, 32u, l_pre, NULL, NULL, NULL);
        memset(st20.arena_ptr, 0, st20.total_allocated_bytes);
        ScarLeanStepMetrics m_z;
        CHECK_TRUE(scar_lean_cpu_train_step_no_grad(tr20, &st20, b_seq, NULL, 2u, 32u, 0.0f, 0.0f, &m_z) == 0 &&
                   m_z.e8_cell_transitions == 0u && m_z.ternary_flips == 0u,
                   "V6-HOST-03 lr=(0,0) mutated E8 or ternary weights via residual momentum!");
        scar_lean_cpu_forward_sequence(tr20, &s_post, b_seq, 1u, 32u, l_post, NULL, NULL, NULL);
        CHECK_TRUE(memcmp(l_pre, l_post, sizeof(l_pre)) == 0,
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
        scar_lean_cpu_bus_state_init(tr20, 1u, &s_tr);
        scar_cpu_bus_state_init(eng_with_u, 1u, &s_wu);
        scar_cpu_bus_state_init(eng_no_u,   1u, &s_nu);

        float l_tr[32 * 256], l_wu[32 * 256], l_nu[32 * 256];
        scar_lean_cpu_forward_sequence(tr20, &s_tr, b_seq, 1u, 32u, l_tr, NULL, NULL, NULL);
        scar_cpu_forward_sequence(eng_with_u, &s_wu, b_seq, 1u, 32u, l_wu, NULL, NULL, NULL);
        scar_cpu_forward_sequence(eng_no_u,   &s_nu, b_seq, 1u, 32u, l_nu, NULL, NULL, NULL);

        CHECK_TRUE(vec_cos_f32(l_tr, l_wu, 32u * 256u) > 0.999999f, "Rank-20 + USCARv2 export parity failed");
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
        CHECK_TRUE(!has_lid_in_v9(ds128, h128.num_descriptors, SCAR_LID_TRI_COMPASS_E8), "Expanded Lean added TRI_COMPASS");
        CHECK_TRUE(!has_lid_in_v9(ds128, h128.num_descriptors, (uint16_t)SCAR_LID_MIX_W_E8(0)), "Expanded Lean added MIX_W");
        scar_mmap_close(&mv128);

        ScarCpuEngine *eng64 = NULL, *eng128 = NULL;
        CHECK_TRUE(scar_cpu_engine_load_mmap(p_lean64,  NULL, &eng64)  == 0, "load lean64 failed");
        CHECK_TRUE(scar_cpu_engine_load_mmap(p_lean128, NULL, &eng128) == 0, "load lean128 failed");

        ScarBusStateO1 st64, st128;
        scar_cpu_bus_state_init(eng64,  1u, &st64);
        scar_cpu_bus_state_init(eng128, 1u, &st128);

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
                        if (diff > w_fast_err) w_fast_err = diff;
                    } else {
                        float pd = fabsf(w128[s * 128u + k]);
                        if (pd > w_pad_err) w_pad_err = pd;
                    }
                }
            }
        }

        float max_l_abs = 1.0f;
        float max_l_err = 0.0f;
        for (int i = 0; i < 32 * 256; ++i) {
            if (fabsf(l64[i]) > max_l_abs) max_l_abs = fabsf(l64[i]);
            float df_i = fabsf(l128[i] - l64[i]);
            if (df_i > max_l_err) max_l_err = df_i;
        }
        float act_err = max_l_err / max_l_abs;
        float cos_iso = vec_cos_f32(l64, l128, 32u * 256u);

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
        scar_lean_cpu_bus_state_init(t0, 2u, &s0);
        scar_lean_cpu_bus_state_init(t1, 2u, &s1);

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
        scar_cpu_bus_state_init(e0, 1u, &es0);
        scar_cpu_bus_state_init(e1, 1u, &es1);

        float l0[32 * 256], l1[32 * 256];
        scar_cpu_forward_sequence(e0, &es0, b_seq, 1u, 32u, l0, NULL, NULL, NULL);
        scar_cpu_forward_sequence(e1, &es1, b_seq, 1u, 32u, l1, NULL, NULL, NULL);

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
        scar_cpu_bus_state_init(e1_128, 1u, &es1_128);
        float l1_128[32 * 256];
        scar_cpu_forward_sequence(e1_128, &es1_128, b_seq, 1u, 32u, l1_128, NULL, NULL, NULL);
        float cos_pt_iso = vec_cos_f32(l1, l1_128, 32u * 256u);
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
        scar_lean_cpu_bus_state_init(tasym, 2u, &sasym);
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
                scar_unit_row_2e_f32(z_p, z_p, 64, 1e-12f);
                scar_unit_row_2e_f32(z_m, z_m, 64, 1e-12f);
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
            float cos_prom = vec_cos_f32(l0, l_tit, 32u * 256u);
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

    /* 5h. BUG-14: Direct 2-tile (r_tot=24 > 16) Lie-Trotter dt central FD & -dt exact inverse */
    {
        const int D_fd = 64, r_fd = 24;
        const float dt_fd = 0.35f;
        float x0[64], c_w[64], y_f[64], x_rec[64];
        float* u_f = (float*)malloc((size_t)r_fd * D_fd * sizeof(float));
        float* v_f = (float*)malloc((size_t)r_fd * D_fd * sizeof(float));
        scar_build_harmonic_unit_frame_f32(x0,  1,    D_fd, 4101ULL);
        scar_build_harmonic_unit_frame_f32(c_w, 1,    D_fd, 4202ULL);
        scar_build_harmonic_unit_frame_f32(u_f, r_fd, D_fd, 4303ULL);
        scar_build_harmonic_unit_frame_f32(v_f, r_fd, D_fd, 4404ULL);

        scar_cayley_woodbury_schur_strang_step_f32(x0, u_f, v_f, D_fd, r_fd, +dt_fd, 0, y_f);
        scar_cayley_woodbury_schur_strang_step_f32(y_f, u_f, v_f, D_fd, r_fd, -dt_fd, 1, x_rec);
        double inv_e2 = 0.0;
        for (int d = 0; d < D_fd; ++d) {
            double df = (double)x_rec[d] - (double)x0[d];
            inv_e2 += df * df;
        }
        CHECK_TRUE(sqrt(inv_e2) < 1e-5, "BUG-14 2-tile r_tot=24 exact -dt inverse failed");

        /* Compute intermediate x_1 = C_0(x0) and adjoint gx_1 = C_1(-dt)(c_w), gx_0 = C_0(-dt)(gx_1) */
        float x1[64], gx1[64], gx0[64];
        scar_cayley_woodbury_schur_strang_step_f32(x0,  u_f,            v_f,            D_fd, 16, +dt_fd, 0, x1);
        scar_cayley_woodbury_schur_strang_step_f32(c_w, u_f + 16 * D_fd, v_f + 16 * D_fd, D_fd, 8,  -dt_fd, 0, gx1);
        scar_cayley_woodbury_schur_strang_step_f32(gx1, u_f,            v_f,            D_fd, 16, -dt_fd, 0, gx0);

        float m0[64], p0[64], g_ana[64], g_fd[64];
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
        float cos_fd = vec_cos_f32(g_ana, g_fd, (size_t)D_fd);
        double ratio = sqrt(n_fd) / fmax(sqrt(n_ana), 1e-12);
        CHECK_TRUE(cos_fd > 0.999f && ratio >= 0.98 && ratio <= 1.02,
                   "BUG-14 2-tile Lie-Trotter dt central FD mismatch");
        free(u_f);
        free(v_f);
    }

    /* 5i. BUG-18: r_s = 5, 13 GEMM parity with trailing-byte poison + scar_rank=5, mos_rank=5 Lean trainer */
    {
        float lut[256][8];
        scar_build_canonical_e8_lut256(lut);
        const int N = 2, O = 64, I = 128;
        float xg[2 * 128], sg[128], y_s[2 * 64];
        uint8_t cg[64 * 16];
        for (int i = 0; i < N * I; ++i) xg[i] = scar_noble8_kronecker_dither(71ULL, i / I, i % I);
        for (int i = 0; i < I; ++i) sg[i] = scar_rademacher_sign(13ULL, i & 63);
        for (int i = 0; i < O * (I / 8); ++i) cg[i] = (uint8_t)((i * 29u + 5u) & 0xFFu);

        const int rs_list[2] = {5, 13};
        const uint8_t poisons[2] = {0xAAu, 0xAAu};
        for (int ri = 0; ri < 2; ++ri) {
            int rs = rs_list[ri];
            int tb_st = (rs + 3) >> 2;
            uint8_t* ta = (uint8_t*)malloc((size_t)rs * (I / 4));
            uint8_t* tb = (uint8_t*)malloc((size_t)O * tb_st);
            for (int i = 0; i < rs * (I / 4); ++i) ta[i] = scar_pack_ternary4(1, 0, -1, 1);
            uint8_t keep = (uint8_t)((1u << (2u * (uint32_t)(rs & 3))) - 1u);
            uint8_t pois = (uint8_t)(poisons[ri] & (uint8_t)(~keep));
            for (int o = 0; o < O; ++o) {
                for (int q = 0; q < tb_st; ++q) tb[(size_t)o * tb_st + q] = scar_pack_ternary4(-1, 1, 0, 1);
                tb[(size_t)o * tb_st + (tb_st - 1)] = (uint8_t)((tb[(size_t)o * tb_st + (tb_st - 1)] & keep) | pois);
            }
            scar_simd_e8_ternary_gemm_f32(xg, cg, ta, tb, sg, 0.70f, 0.25f, y_s, N, O, I, rs);
            float max_d = 0.0f;
            for (int n = 0; n < N; ++n) {
                float xr[128], zt[16];
                for (int b = 0; b < I; b += 64) {
                    for (int k = 0; k < 64; ++k) xr[b + k] = xg[n * I + b + k] * sg[b + k];
                    scar_fwht64_inplace(xr + b);
                    for (int k = 0; k < 64; ++k) xr[b + k] *= 0.125f;
                }
                for (int r = 0; r < rs; ++r) {
                    float acc = 0.0f;
                    for (int c = 0; c < I; ++c) acc += xr[c] * scar_unpack_ternary_elem(ta + (size_t)r * (I / 4), (size_t)c);
                    zt[r] = acc;
                }
                for (int o = 0; o < O; ++o) {
                    float de8 = 0.0f;
                    for (int g = 0; g < I / 8; ++g) {
                        uint8_t code = cg[o * (I / 8) + g];
                        for (int d = 0; d < 8; ++d) de8 += xr[g * 8 + d] * lut[code][d];
                    }
                    float db_v = 0.0f;
                    for (int r = 0; r < rs; ++r) db_v += zt[r] * scar_unpack_ternary_elem(tb + (size_t)o * tb_st, (size_t)r);
                    float ref = de8 * (0.70f / sqrtf((float)I)) + db_v * (0.25f / sqrtf((float)(I * rs)));
                    float df = fabsf(y_s[n * O + o] - ref);
                    if (df > max_d) max_d = df;
                }
            }
            free(ta); free(tb);
            CHECK_TRUE(max_d < 1e-5f, "BUG-18 Lean test r_s=5/13 GEMM parity failed");
        }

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
                       scar_isfinite_f32(l18p[0]),
                       "R2-1 promoted Titan unaligned forward failed");
            scar_cpu_bus_state_free(&s18p);
            scar_cpu_engine_free(e18p);
        }
        unlink(p18_prom);
        ScarCpuEngine* e18 = NULL;
        CHECK_TRUE(scar_cpu_engine_load_mmap(p18_exp, NULL, &e18) == 0 && e18 != NULL, "BUG-18 reload failed");
        ScarBusStateO1 se18;
        scar_lean_cpu_bus_state_init(tr18, 1u, &st18_e);
        scar_cpu_bus_state_init(e18, 1u, &se18);
        float l18_a[32 * 256], l18_b[32 * 256];
        CHECK_TRUE(scar_lean_cpu_forward_sequence(tr18, &st18_e, b_seq, 1u, 32u, l18_a, NULL, NULL, NULL) == 0 &&
                   scar_cpu_forward_sequence(e18, &se18, b_seq, 1u, 32u, l18_b, NULL, NULL, NULL) == 0,
                   "BUG-18 forward failed");
        CHECK_TRUE(vec_cos_f32(l18_a, l18_b, 32u * 256u) > 0.999999f, "BUG-18 0.0-drift export failed");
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
                scar_cpu_bus_state_init(ewy, B_wy, &sewy);
                float* l_rel = (float*)malloc((size_t)B_wy * T_wy * 256u * sizeof(float));
                CHECK_TRUE(scar_cpu_forward_sequence(ewy, &sewy, seq_wy, B_wy, T_wy, l_rel, NULL, NULL, NULL) == 0,
                           "BUG-27 reloaded forward failed");
                CHECK_TRUE(vec_cos_f32(logits_wy[wi], l_rel, (size_t)B_wy * T_wy * 256u) > 0.999999f,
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
            CHECK_TRUE(vec_cos_f32(logits_wy[wi], logits_wy[0], (size_t)B_wy * T_wy * 256u) > 0.999999f,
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
                    if (pass == 0) cg_pre = hsp[4];
                    else cg_post = hsp[4];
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
        /* Verify Noble-8 QMC dither stays strictly inside open (-0.5f, +0.5f) AND upper bound + 0.5f < 1.0f under RN ties-to-even */
        volatile float qmc_hi = 0.49999994f;
        CHECK_TRUE((qmc_hi + 0.5f) < 1.0f && (-qmc_hi + 0.5f) > 0.0f, "QMC clamp + 0.5f rounded to boundary!");
        for (uint64_t ds = 0ULL; ds < 4096ULL; ++ds) {
            float d = scar_noble8_kronecker_dither(ds * 982451653ULL, (int)(ds & 63ULL), (int)((ds >> 3) & 63ULL));
            CHECK_TRUE(d >= -0.49999994f && d <= 0.49999994f && (d + 0.5f) < 1.0f && (d + 0.5f) > 0.0f,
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
            float prog = (float)s / 7.0f;
            float sc = 0.10f + 0.90f * 0.5f * (1.0f + cosf(3.14159265358979323846f * prog));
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

        static const char* const kLeanBins[7] = {
            "build_san/scar_lean_metal",
            "build/scar_lean_cpu",
            "build/scar_lean",
            "./scar_lean_cpu",
            "./scar_lean",
            "native/build/scar_lean_cpu",
            "native/build/scar_lean"
        };
        const char* lean_bin = NULL;
        for (int bi = 0; bi < 7; ++bi) {
            if (access(kLeanBins[bi], X_OK) == 0) {
                lean_bin = kLeanBins[bi];
                break;
            }
        }
        if (lean_bin != NULL) {
            char p_cli_ok[512], p_cli_bad[512], cmd[2048];
            (void)scar_fmt_tmp_path(p_cli_ok,  sizeof(p_cli_ok),  "scar_lean_cli_cos_%d.sfield.scar",     pid);
            (void)scar_fmt_tmp_path(p_cli_bad, sizeof(p_cli_bad), "scar_lean_cli_bad_%d.sfield.scar",     pid);
            unlink(p_cli_ok);
            unlink(p_cli_bad);

            /* Positive cases: standard --cosine-lr, --steps 1 boundary (0.0), and --auto-grow with subnormal 1e-42 */
            static const char* const kGoodArgs[3] = {
                "--steps 3 --cosine-lr --lr-min-scale 0.20",
                "--steps 1 --cosine-lr --lr-min-scale -0.0",
                "--steps 4 --auto-grow --grow-d-world 64 --grow-cycles 1 --grow-experts 4 --cosine-lr --lr-min-scale 1e-42"
            };
            for (int gi = 0; gi < 3; ++gi) {
                unlink(p_cli_ok);
                snprintf(cmd, sizeof(cmd),
                         "%s train --d-model 64 --batch 1 --seq-len 16 %s --out %s >/dev/null 2>&1",
                         lean_bin, kGoodArgs[gi], p_cli_ok);
                int rc_ok = system(cmd);
                CHECK_TRUE(rc_ok != -1 && WIFEXITED(rc_ok) && WEXITSTATUS(rc_ok) == 0 && access(p_cli_ok, F_OK) == 0,
                           "scar_lean positive --cosine-lr / --lr-min-scale CLI failed");
                ScarCpuEngine* e_cli = NULL;
                CHECK_TRUE(scar_cpu_engine_load_mmap(p_cli_ok, NULL, &e_cli) == 0 && e_cli != NULL,
                           "scar_lean --cosine-lr exported invalid v9 container");
                scar_cpu_engine_free(e_cli);
                unlink(p_cli_ok);
            }

            /* Negative cases: > 1.0, < 0.0, nan, inf, leading space, and missing trailing value */
            static const char* const kBadArgs[5] = {
                "--lr-min-scale 1.50",
                "--lr-min-scale -0.10",
                "--lr-min-scale nan",
                "--lr-min-scale inf",
                "--lr-min-scale ' 0.20'"
            };
            for (int bi = 0; bi < 5; ++bi) {
                unlink(p_cli_bad);
                snprintf(cmd, sizeof(cmd),
                         "%s train --d-model 64 --steps 2 --batch 1 --seq-len 16 %s --out %s >/dev/null 2>&1",
                         lean_bin, kBadArgs[bi], p_cli_bad);
                int rcb = system(cmd);
                CHECK_TRUE(rcb != -1 && WIFEXITED(rcb) && WEXITSTATUS(rcb) > 0 && WEXITSTATUS(rcb) < 126 &&
                           access(p_cli_bad, F_OK) != 0,
                           "scar_lean failed to cleanly reject invalid --lr-min-scale");
            }
            snprintf(cmd, sizeof(cmd),
                     "%s train --d-model 64 --steps 2 --batch 1 --seq-len 16 --out %s --lr-min-scale >/dev/null 2>&1",
                     lean_bin, p_cli_bad);
            int rc_miss = system(cmd);
            CHECK_TRUE(rc_miss != -1 && WIFEXITED(rc_miss) && WEXITSTATUS(rc_miss) > 0 && WEXITSTATUS(rc_miss) < 126 &&
                       access(p_cli_bad, F_OK) != 0,
                       "scar_lean failed to reject trailing --lr-min-scale without value");
            unlink(p_cli_bad);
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

int main(void) {
    printf("=== Sovereign Native C99 SIMD Scar Lean (8-Stage L1..L8) Verification Suite ===\n");
    if (test_gate1_lean_config_and_container() != 0) return 1;
    if (test_gate2_scache_o1_invariance() != 0) return 1;
    if (test_gate3_and_gate4_training_and_zero_drift_export() != 0) return 1;
    if (test_gate5_high_rank_uscar_isometric_and_proper_time() != 0) return 1;
    printf("=== ALL 5 SOVEREIGN SCAR LEAN C99 GATES PASSED 100%% ===\n");
    return 0;
}
