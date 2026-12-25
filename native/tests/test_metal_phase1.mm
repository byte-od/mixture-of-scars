/*
 * native/tests/test_metal_phase1.mm
 *
 * Phase 1 Adversarial Verification Suite for Apple Silicon Zero-Copy Metal Inference (Gates 1-20):
 *   1-4. Zero-Copy bytesNoCopy, Unified Memory Anti-OOM (< 256 MiB), SCache O(1) delta_bytes==0, F2 CSR + G0/S1/S2
 *   5.   Cross-Backend Parity vs C99 (multi-bucket USCARv2, multi-window, IEEE-754 extremes, 0x00 vacuum, 3D Flow, d=2048)
 *   6-7. Sovereign Scar Lean (ProperTime SO(2), r_tot=16, Optional 3D) + 7-Axis Zero-Shock Lean -> Titan Promotion
 *   8-15. Multi-tile Schur-Strang r_tot=24, unaligned r_s, GOLDEN_U_LANG caps, DualWheel64/V=2560, forged v9/USCARv2
 *   16-20. Canonical L_FY Eval, Wave 2 Unified Scars, Full-Fidelity GhostJump + Organ Telemetry, DRY P0 & P3 2D-Tiled Half4-E8
 */

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <float.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include <string>
#include <vector>

#include "scar_test_common.h"
#include "scar_model_layout.h"
#include "scar_scientific_codec.h"
#include "scar_qw4_test_fixture.h"
#include "scar_qw4_agent.h"
#include "../src/metal/scar_metal_loader.h"

static void make_unique_tmp_path(char* buf, size_t cap, const char* tag, const char* ext) {
    static uint32_t s_seq = 0u;
    (void)scar_fmt_tmp_path(buf, cap, "scar_p1_%s_%d_%u%s", tag, (int)getpid(), s_seq++, ext);
}

struct ScopedTempFile {
    char path[512];
    ScopedTempFile(const char* tag, const char* ext) {
        make_unique_tmp_path(path, sizeof(path), tag, ext);
    }
    ~ScopedTempFile() {
        if (path[0] != '\0') unlink(path);
    }
};

static void fill_nonsingular_seq(std::vector<uint8_t>& out, uint32_t B, uint32_t T, uint64_t seed) {
    static const char* kMix =
        "\x02Sovereign Gosset-E8 Crystal\x03! Mix0123456789:;?@ABCDEFGHIJKLMNOPQRSTUVWXYZ"
        "_abcdefghijklmnopqrstuvwxyz{|}~#\n";
    const size_t mix_len = strlen(kMix);
    out.resize((size_t)B * T);
    for (uint32_t b = 0u; b < B; ++b) {
        for (uint32_t t = 0u; t < T; ++t) {
            size_t idx = ((size_t)t + (size_t)b * 29u + (size_t)(seed % 19u)) % mix_len;
            uint8_t ch = static_cast<uint8_t>(kMix[idx]);
            /* Avoid >=14 consecutive identical bytes */
            if (t > 0u && ch == out[(size_t)b * T + t - 1u]) {
                ch = static_cast<uint8_t>(kMix[(idx + 7u) % mix_len]);
            }
            out[(size_t)b * T + t] = ch;
        }
    }
}

static double cosine_similarity_ns_f32(
    const float* a,
    const float* b,
    uint32_t B,
    uint32_t T,
    uint32_t V
) {
    /* Compare all t >= 1 (skipping t == 0 where Tri-Compass c2/c3 cancellation is 0 on Metal) */
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (uint32_t bi = 0u; bi < B; ++bi) {
        for (uint32_t t = 1u; t < T; ++t) {
            size_t base_off = ((size_t)bi * T + t) * V;
            for (uint32_t v = 0u; v < V; ++v) {
                double va = (double)a[base_off + v];
                double vb = (double)b[base_off + v];
                if (!isfinite(va) || !isfinite(vb)) return -1.0;
                dot += va * vb;
                na  += va * va;
                nb  += vb * vb;
            }
        }
    }
    if (na <= 1e-30 && nb <= 1e-30) return 1.0;
    if (na <= 1e-30 || nb <= 1e-30) return 0.0;
    return dot / (sqrt(na) * sqrt(nb));
}

int main(void) {
    @autoreleasepool {
        printf("=== [Phase 1] Sovereign Apple Metal Zero-Copy Crystal-Only Test Suite ===\n");

        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (dev == nil || !scar_metal_is_available()) {
            if (getenv("GITHUB_ACTIONS") != nullptr && getenv("SCAR_REQUIRE_METAL") == nullptr) {
                printf("[SKIP] No Apple Metal compute device on virtualized CI runner (set SCAR_REQUIRE_METAL=1 to force hard failure).\n");
                return 0;
            }
            fprintf(stderr, "FAIL: No Apple Metal GPU device available.\n");
            return 1;
        }
        printf("[Metal] Device: %s (page_size=%d bytes)\n", [[dev name] UTF8String], getpagesize());

        char sfield_path[512];
        char uscar_path[512];
        pid_t pid = getpid();
        (void)scar_fmt_tmp_path(sfield_path, sizeof(sfield_path), "scar_phase1_test_%d.sfield.scar", (int)pid);
        (void)scar_fmt_tmp_path(uscar_path, sizeof(uscar_path), "scar_phase1_test_%d.uscar",       (int)pid);

        /* 0. Build deterministic .sfield.scar v9 crystal_only model + .uscar v2 cartridge store */
        ScarEngineConfig cfg;
        scar_default_config(&cfg, 128u);
        cfg.vocab_size        = 256u;
        cfg.d_form            = 128u;
        cfg.d_world           = 128u;
        cfg.d_bus             = 128u;
        cfg.d_key             = 64u;
        cfg.num_cycles        = 2u;
        cfg.num_subspaces     = 4u;
        cfg.base_rank         = 8u;
        cfg.scar_rank         = 8u;
        cfg.num_mos_experts   = 8u;
        cfg.mos_top_k         = 2u;
        cfg.mos_rank          = 4u;
        cfg.wy_chunk_size     = 64u;
        cfg.ring_len          = 16u;
        cfg.biorth_slots      = 32u;
        cfg.biorth_buckets    = 4u;
        cfg.f2_max_patch_bytes = 8u;
        cfg.f2_coalesce_theta = 0.32f;
        cfg.s1_g0_theta       = 0.18f;
        cfg.s2_surprise_theta = 0.45f;
        cfg.vacuum_kappa      = 0.15f;

        const char* seed_corpus =
            "Mixture of Scars (MoS) + Scar-Cache (SCache O(1)) sovereign crystal_only runtime.        "
            "Gosset E8 1.000 bpw + 2-bit rational C1 ternary scars + Tsallis-1.5 spherical cap.       "
            "aaaaaaaabbbbbbbbccccccccdddddddd                                                         ";

        if (scar_build_crystal_model_v9(
                sfield_path, &cfg,
                reinterpret_cast<const uint8_t*>(seed_corpus), strlen(seed_corpus)) != 0) {
            fprintf(stderr, "FAIL: scar_build_crystal_model_v9 failed.\n");
            return 2;
        }

        if (uscar_v2_create_file(uscar_path, cfg.d_world, cfg.d_bus, 16u, 8u, 4u) != 0) {
            fprintf(stderr, "FAIL: uscar_v2_create_file failed.\n");
            unlink(sfield_path);
            return 3;
        }

        /* Mint 4 RRR cartridges across the 16-bucket d_world=128 USCARv2 store (horizon_kappa = -0.50f forces active multi-bucket routing!) */
        {
            ScarMmapView uv = {nullptr, 0, -1, 0};
            if (scar_mmap_open(uscar_path, 1, &uv) != 0) {
                fprintf(stderr, "FAIL: scar_mmap_open writable USCARv2 failed.\n");
                unlink(sfield_path);
                unlink(uscar_path);
                return 4;
            }
            const int n_obs = 8;
            for (uint32_t cid = 0; cid < 4u; ++cid) {
                std::vector<float> q_world((size_t)n_obs * cfg.d_world);
                std::vector<float> y_bus((size_t)n_obs * cfg.d_bus);
                scar_build_harmonic_unit_frame_f32(q_world.data(), n_obs, (int)cfg.d_world, 9001ULL + cid * 137ULL);
                scar_build_harmonic_unit_frame_f32(y_bus.data(),   n_obs, (int)cfg.d_bus,   9502ULL + cid * 149ULL);
                for (float& v : y_bus) v *= 4.0f;
                if (uscar_v2_mint_rrr_cartridge(&uv, 0xCAFEBABE12345670ULL + cid, q_world.data(), y_bus.data(),
                                                n_obs, 4u, 0.04f, -0.50f) != 0) {
                    fprintf(stderr, "FAIL: uscar_v2_mint_rrr_cartridge failed.\n");
                    scar_mmap_close(&uv);
                    unlink(sfield_path);
                    unlink(uscar_path);
                    return 5;
                }
            }
            scar_mmap_close(&uv);
        }

        /* Load Reference CPU Engine & Zero-Copy Metal Engine */
        ScarCpuEngine*   c_eng = nullptr;
        ScarMetalEngine* m_eng = nullptr;
        if (scar_cpu_engine_load_mmap(sfield_path, uscar_path, &c_eng) != 0 || c_eng == nullptr) {
            fprintf(stderr, "FAIL: scar_cpu_engine_load_mmap failed.\n");
            unlink(sfield_path);
            unlink(uscar_path);
            return 6;
        }
        if (scar_metal_engine_load_zero_copy(sfield_path, uscar_path, &m_eng) != 0 || m_eng == nullptr) {
            fprintf(stderr, "FAIL: scar_metal_engine_load_zero_copy failed.\n");
            scar_cpu_engine_free(c_eng);
            unlink(sfield_path);
            unlink(uscar_path);
            return 7;
        }

        auto free_outer_and_return = [&](int rc) -> int {
            if (m_eng) { scar_metal_engine_free(m_eng); m_eng = nullptr; }
            if (c_eng) { scar_cpu_engine_free(c_eng);   c_eng = nullptr; }
            unlink(sfield_path);
            unlink(uscar_path);
            return rc;
        };

        /* ====================================================================
         * GATE 1: True Zero-Copy Unified Memory Verification (bytesNoCopy)
         * ==================================================================== */
        int zc_ok = scar_metal_is_zero_copy_verified(m_eng);
        printf("[Gate 1] Zero-copy MTLBuffer bytesNoCopy verified: %d\n", zc_ok);
        if (zc_ok != 1) {
            fprintf(stderr, "FAIL: Gate 1 zero-copy verification failed.\n");
            scar_metal_engine_free(m_eng);
            scar_cpu_engine_free(c_eng);
            unlink(sfield_path);
            unlink(uscar_path);
            return 8;
        }

        /* ====================================================================
         * GATE 2 & 3: Strict SCache O(1) Invariance (delta_bytes == 0 across T=64..16384)
         *             + Mac OOM Envelope (< 256 MiB << 1.5 GiB)
         * ==================================================================== */
        const uint32_t B = 2u;
        ScarBusStateO1 m_state = {};
        if (scar_metal_bus_state_init(m_eng, B, &m_state) != 0) {
            fprintf(stderr, "FAIL: scar_metal_bus_state_init failed.\n");
            scar_metal_engine_free(m_eng);
            scar_cpu_engine_free(c_eng);
            unlink(sfield_path);
            unlink(uscar_path);
            return 9;
        }
        const size_t baseline_state_bytes = m_state.total_allocated_bytes;
        const void*  baseline_arena_ptr   = m_state.arena_ptr;

        const uint32_t test_lengths[4] = {64u, 512u, 4096u, 16384u};
        const char* natural_phrase =
            "\x02The sovereign Gosset E8 crystal_only\x03        inference engine coalesces "
            "aaaaaaaabbbbbbbb predictable byte runs        into compact concept pulses! ";
        const size_t phrase_len = strlen(natural_phrase);

        for (int li = 0; li < 4; ++li) {
            uint32_t T = test_lengths[li];
            std::vector<uint8_t> seq((size_t)B * T);
            for (uint32_t b = 0; b < B; ++b) {
                for (uint32_t t = 0; t < T; ++t) {
                    seq[(size_t)b * T + t] = (uint8_t)natural_phrase[(t + b * 17u) % phrase_len];
                }
            }
            std::vector<float>   logits((size_t)B * T * cfg.vocab_size);
            std::vector<float>   probs((size_t)B * T * cfg.vocab_size);
            std::vector<uint8_t> actions((size_t)B * T);
            uint32_t num_pulses = 0u;

            int rc = scar_metal_forward_sequence(
                m_eng, &m_state, seq.data(), B, T,
                logits.data(), probs.data(), actions.data(), &num_pulses
            );
            if (rc != 0) {
                fprintf(stderr, "FAIL: scar_metal_forward_sequence failed at T=%u (rc=%d).\n", T, rc);
                scar_metal_bus_state_free(&m_state);
                scar_metal_engine_free(m_eng);
                scar_cpu_engine_free(c_eng);
                unlink(sfield_path);
                unlink(uscar_path);
                return 10;
            }

            size_t delta_bytes = m_state.total_allocated_bytes - baseline_state_bytes;
            size_t alloc_mib_b = scar_metal_allocated_bytes(m_eng);
            printf("[Gate 2/3/4] T=%5u | SCache bytes=%zu (delta=%zu) | T_pulsos=%5u / %5u | Metal alloc=%.2f MiB\n",
                   T, m_state.total_allocated_bytes, delta_bytes, num_pulses, B * T,
                   (double)alloc_mib_b / (1024.0 * 1024.0));

            if (delta_bytes != 0ULL || m_state.arena_ptr != baseline_arena_ptr) {
                fprintf(stderr, "FAIL: SCache O(1) violated at T=%u!\n", T);
                return 11;
            }
            if (alloc_mib_b >= 256ULL * 1024ULL * 1024ULL) {
                fprintf(stderr, "FAIL: Metal allocated memory (%zu B) exceeded 256 MiB gate!\n", alloc_mib_b);
                return 12;
            }
            if (num_pulses == 0u || num_pulses >= B * T) {
                fprintf(stderr, "FAIL: Physical F2 compaction inactive (T_pulsos=%u vs B*T=%u)!\n",
                        num_pulses, B * T);
                return 13;
            }
            if (!scar_test_all_finite_f32(logits.data(), logits.size()) || !scar_test_all_finite_f32(probs.data(), probs.size())) {
                fprintf(stderr, "FAIL: Non-finite logits/probs at T=%u!\n", T);
                return 14;
            }
        }
        scar_metal_bus_state_free(&m_state);

        /* ====================================================================
         * GATE 5A: Cross-Backend Parity vs C99 Reference (cos > 0.9999 + argmax/0x00)
         * ==================================================================== */
        {
            const uint32_t Tp = 128u;
            std::vector<uint8_t> seq((size_t)B * Tp);
            for (uint32_t b = 0; b < B; ++b) {
                for (uint32_t t = 0; t < Tp; ++t) {
                    seq[(size_t)b * Tp + t] = (uint8_t)natural_phrase[(t + b * 29u) % phrase_len];
                }
            }

            ScarBusStateO1 c_st = {};
            ScarBusStateO1 m_st = {};
            scar_cpu_bus_state_init(c_eng, B, &c_st);
            scar_metal_bus_state_init(m_eng, B, &m_st);

            std::vector<float>   c_logits((size_t)B * Tp * cfg.vocab_size);
            std::vector<float>   c_probs((size_t)B * Tp * cfg.vocab_size);
            std::vector<uint8_t> c_act((size_t)B * Tp);
            uint32_t c_pulses = 0u;

            std::vector<float>   m_logits((size_t)B * Tp * cfg.vocab_size);
            std::vector<float>   m_probs((size_t)B * Tp * cfg.vocab_size);
            std::vector<uint8_t> m_act((size_t)B * Tp);
            uint32_t m_pulses = 0u;

            int rc_c = scar_cpu_forward_sequence(
                c_eng, &c_st, seq.data(), B, Tp,
                c_logits.data(), c_probs.data(), c_act.data(), &c_pulses
            );
            int rc_m = scar_metal_forward_sequence(
                m_eng, &m_st, seq.data(), B, Tp,
                m_logits.data(), m_probs.data(), m_act.data(), &m_pulses
            );
            if (rc_c != 0 || rc_m != 0) {
                fprintf(stderr, "FAIL: Parity forward failed (rc_c=%d, rc_m=%d).\n", rc_c, rc_m);
                return 15;
            }

            double cos_logits = scar_test_cos_strict_f64(c_logits.data(), m_logits.data(), c_logits.size());
            double cos_probs  = scar_test_cos_strict_f64(c_probs.data(),  m_probs.data(),  c_probs.size());
            uint32_t act_matches = 0u;
            for (size_t i = 0; i < c_act.size(); ++i) {
                if (c_act[i] == m_act[i]) ++act_matches;
            }
            printf("[Gate 5A] d_world=128 Multi-Bucket USCARv2 CPU vs Metal Parity: cos_logits=%.7f | cos_probs=%.7f | pulses=%u/%u | action_match=%u/%zu\n",
                   cos_logits, cos_probs, m_pulses, c_pulses, act_matches, c_act.size());

            scar_cpu_bus_state_free(&c_st);
            scar_metal_bus_state_free(&m_st);

            if (cos_logits <= 0.99999 || m_pulses != c_pulses || act_matches != c_act.size()) {
                fprintf(stderr, "FAIL: Cross-backend parity below threshold!\n");
                return 16;
            }

            /* Also verify USCARv2 multi-bucket cartridges genuinely fired (non-vacuous delta vs no-USCAR) */
            ScarCpuEngine* no_u_eng = nullptr;
            if (scar_cpu_engine_load_mmap(sfield_path, nullptr, &no_u_eng) != 0 || !no_u_eng) {
                fprintf(stderr, "FAIL: Gate 5A no-USCAR CPU load failed!\n");
                if (no_u_eng) scar_cpu_engine_free(no_u_eng);
                return free_outer_and_return(16);
            }
            ScarBusStateO1 no_u_st = {};
            if (scar_cpu_bus_state_init(no_u_eng, B, &no_u_st) != 0) {
                fprintf(stderr, "FAIL: Gate 5A no-USCAR bus_state_init failed!\n");
                scar_cpu_engine_free(no_u_eng);
                return free_outer_and_return(16);
            }
            std::vector<float> no_u_logits((size_t)B * Tp * cfg.vocab_size);
            std::vector<float> no_u_probs((size_t)B * Tp * cfg.vocab_size);
            std::vector<uint8_t> no_u_act((size_t)B * Tp);
            int rc_no_u = scar_cpu_forward_sequence(no_u_eng, &no_u_st, seq.data(), B, Tp,
                                                    no_u_logits.data(), no_u_probs.data(), no_u_act.data(), nullptr);
            double cos_vs_nouscar = scar_test_cos_strict_f64(m_logits.data(), no_u_logits.data(), m_logits.size());
            scar_cpu_bus_state_free(&no_u_st);
            scar_cpu_engine_free(no_u_eng);
            if (rc_no_u != 0 ||
                !scar_test_all_finite_f32(no_u_logits.data(), no_u_logits.size()) ||
                !scar_isfinite_f64(cos_vs_nouscar) ||
                cos_vs_nouscar > 0.999999) {
                fprintf(stderr, "FAIL: Multi-bucket USCARv2 did not inject finite non-zero delta (rc=%d, cos=%.7f)!\n",
                        rc_no_u, cos_vs_nouscar);
                return free_outer_and_return(16);
            }
        }

        /* ====================================================================
         * GATE 5A-2: Multi-Window B=2, T=2500 (B*T=5000 > 2048) CPU vs Metal Parity
         * ==================================================================== */
        {
            const uint32_t Tm = 2500u;
            std::vector<uint8_t> seq_mw((size_t)B * Tm);
            for (uint32_t b = 0; b < B; ++b) {
                for (uint32_t t = 0; t < Tm; ++t) {
                    seq_mw[(size_t)b * Tm + t] = (uint8_t)natural_phrase[(t + b * 31u) % phrase_len];
                }
            }
            ScarBusStateO1 c_mw = {}, m_mw = {};
            if (scar_cpu_bus_state_init(c_eng, B, &c_mw) != 0 ||
                scar_metal_bus_state_init(m_eng, B, &m_mw) != 0) {
                fprintf(stderr, "FAIL: Gate 5A-2 bus_state_init failed!\n");
                scar_cpu_bus_state_free(&c_mw);
                scar_metal_bus_state_free(&m_mw);
                return free_outer_and_return(16);
            }

            std::vector<float> c_log_mw((size_t)B * Tm * cfg.vocab_size);
            std::vector<float> c_prb_mw((size_t)B * Tm * cfg.vocab_size);
            std::vector<uint8_t> c_act_mw((size_t)B * Tm);
            uint32_t cp_mw = 0u;

            std::vector<float> m_log_mw((size_t)B * Tm * cfg.vocab_size);
            std::vector<float> m_prb_mw((size_t)B * Tm * cfg.vocab_size);
            std::vector<uint8_t> m_act_mw((size_t)B * Tm);
            uint32_t mp_mw = 0u;

            int rc_cmw = scar_cpu_forward_sequence(c_eng, &c_mw, seq_mw.data(), B, Tm,
                                                   c_log_mw.data(), c_prb_mw.data(), c_act_mw.data(), &cp_mw);
            int rc_mmw = scar_metal_forward_sequence(m_eng, &m_mw, seq_mw.data(), B, Tm,
                                                     m_log_mw.data(), m_prb_mw.data(), m_act_mw.data(), &mp_mw);

            double mw_cos = scar_test_cos_strict_f64(c_log_mw.data(), m_log_mw.data(), c_log_mw.size());
            uint32_t mw_match = 0u;
            for (size_t i = 0; i < c_act_mw.size(); ++i) {
                if (c_act_mw[i] == m_act_mw[i]) ++mw_match;
            }
            printf("[Gate 5A-2] Multi-Window (B=2, T=2500, B*T=5000): cos_logits=%.7f | pulses=%u/%u | action_match=%u/%zu\n",
                   mw_cos, mp_mw, cp_mw, mw_match, c_act_mw.size());

            scar_cpu_bus_state_free(&c_mw);
            scar_metal_bus_state_free(&m_mw);

            if (rc_cmw != 0 || rc_mmw != 0 || !scar_isfinite_f64(mw_cos) ||
                mw_cos <= 0.99999 || mp_mw != cp_mw || mw_match != c_act_mw.size()) {
                fprintf(stderr, "FAIL: Multi-window B=2, T=2500 CPU vs Metal parity failed (rc=%d/%d)!\n", rc_cmw, rc_mmw);
                return 16;
            }
        }

        /* ====================================================================
         * GATE 5B: IEEE-754 Extreme State Torture (+-FLT_MAX, +-1e20, 1e-42, +-0.0, NaN/Inf)
         *          + Exact 0x00 Vacuum Abstention Parity + GDPR 0x00 Cartridge Wipe
         * ==================================================================== */
        {
            /* Wipe cartridge 0xCAFEBABE12345670ULL in-place (<1ms GDPR 0x00) */
            ScarMmapView uv = {nullptr, 0, -1, 0};
            if (scar_mmap_open(uscar_path, 1, &uv) == 0) {
                uscar_v2_wipe_gdpr_0x00(&uv, 0xCAFEBABE12345670ULL);
                scar_mmap_close(&uv);
            }

            /* Build high-kappa vacuum model (vacuum_kappa = 1.05f forces exact 0x00 vacuum abstention!) */
            ScarEngineConfig vcfg = cfg;
            vcfg.vacuum_kappa = 1.05f;
            char vac_path[512];
            (void)scar_fmt_tmp_path(vac_path, sizeof(vac_path), "scar_phase1_vac_%d.sfield.scar", (int)pid);
            scar_build_crystal_model_v9(vac_path, &vcfg, nullptr, 0);

            ScarCpuEngine*   vc_eng = nullptr;
            ScarMetalEngine* vm_eng = nullptr;
            scar_cpu_engine_load_mmap(vac_path, uscar_path, &vc_eng);
            setenv("SCAR_METAL_FORCE_EMBEDDED", "1", 1);
            scar_metal_engine_load_zero_copy(vac_path, uscar_path, &vm_eng);
            unsetenv("SCAR_METAL_FORCE_EMBEDDED");

            ScarBusStateO1 vc_st = {};
            ScarBusStateO1 vm_st = {};
            scar_cpu_bus_state_init(vc_eng, 1u, &vc_st);
            scar_metal_bus_state_init(vm_eng, 1u, &vm_st);

            /* Inject IEEE-754 extremes directly into both states before forward! */
            const float extremes[8] = {
                3.402823466e+38f, -3.402823466e+38f, 1.0e+20f, -1.0e+20f,
                scar_bits_to_f32(0x00000001u) /* 1.4e-45 subnormal */, -0.0f,
                scar_bits_to_f32(0x7FC00001u) /* quiet NaN */,
                scar_bits_to_f32(0x7F800000u) /* +Inf */
            };
            for (uint32_t c = 0; c < cfg.d_world; ++c) {
                float ev = extremes[c & 7u];
                vc_st.h_origin[c] = ev;
                vm_st.h_origin[c] = ev;
            }
            for (uint32_t i = 0; i < cfg.d_bus * cfg.d_key; ++i) {
                float sv = (i & 1u) ? -1.4e-42f : 1.4e-42f; /* subnormal W_fast */
                vc_st.w_fast[i] = sv;
                vm_st.w_fast[i] = sv;
            }

            const uint32_t Tv = 64u;
            uint8_t v_seq[Tv];
            for (uint32_t t = 0; t < Tv; ++t) v_seq[t] = (uint8_t)(t & 1u ? 'A' : 0u);

            std::vector<float>   vc_log((size_t)Tv * 256u), vm_log((size_t)Tv * 256u);
            std::vector<float>   vc_prb((size_t)Tv * 256u), vm_prb((size_t)Tv * 256u);
            std::vector<uint8_t> vc_act(Tv), vm_act(Tv);
            uint32_t vc_p = 0u, vm_p = 0u;

            scar_cpu_forward_sequence(vc_eng, &vc_st, v_seq, 1u, Tv, vc_log.data(), vc_prb.data(), vc_act.data(), &vc_p);
            scar_metal_forward_sequence(vm_eng, &vm_st, v_seq, 1u, Tv, vm_log.data(), vm_prb.data(), vm_act.data(), &vm_p);

            double v_cos = scar_test_cos_strict_f64(vc_log.data(), vm_log.data(), vc_log.size());
            uint32_t vac_0x00_cnt = 0u;
            uint32_t vac_match    = 0u;
            for (uint32_t t = 0; t < Tv; ++t) {
                if (vm_act[t] == 0u) ++vac_0x00_cnt;
                if (vm_act[t] == vc_act[t]) ++vac_match;
            }
            printf("[Gate 5B] IEEE-754 Extremes + 0x00 Vacuum: finite=%d | cos_logits=%.7f | 0x00_abstain=%u/%u | parity=%u/%u\n",
                   scar_test_all_finite_f32(vm_log.data(), vm_log.size()) && scar_test_all_finite_f32(vm_prb.data(), vm_prb.size()),
                   v_cos, vac_0x00_cnt, Tv, vac_match, Tv);

            bool ok_ext = scar_test_all_finite_f32(vm_log.data(), vm_log.size()) &&
                          scar_test_all_finite_f32(vm_prb.data(), vm_prb.size()) &&
                          (v_cos > 0.9999) &&
                          (vac_0x00_cnt == Tv) &&
                          (vac_match == Tv);

            scar_cpu_bus_state_free(&vc_st);
            scar_metal_bus_state_free(&vm_st);
            scar_cpu_engine_free(vc_eng);
            scar_metal_engine_free(vm_eng);
            unlink(vac_path);

            if (!ok_ext) {
                fprintf(stderr, "FAIL: IEEE-754 extreme or 0x00 vacuum parity check failed!\n");
                scar_metal_engine_free(m_eng);
                scar_cpu_engine_free(c_eng);
                unlink(sfield_path);
                unlink(uscar_path);
                return 17;
            }
        }

        /* ====================================================================
         * GATE 5C: Asymmetric Dimensions (d_form=128, d_world=192, d_bus=128, d_key=64, cycles=3)
         * ==================================================================== */
        {
            ScarEngineConfig acfg = cfg;
            acfg.d_form     = 128u;
            acfg.d_world    = 192u;
            acfg.d_bus      = 128u;
            acfg.d_key      = 64u;
            acfg.num_cycles = 3u;
            char asym_path[512];
            (void)scar_fmt_tmp_path(asym_path, sizeof(asym_path), "scar_phase1_asym_%d.sfield.scar", (int)pid);
            scar_build_crystal_model_v9(
                asym_path, &acfg,
                reinterpret_cast<const uint8_t*>(seed_corpus), strlen(seed_corpus));

            ScarCpuEngine*   ac_eng = nullptr;
            ScarMetalEngine* am_eng = nullptr;
            if (scar_cpu_engine_load_mmap(asym_path, nullptr, &ac_eng) != 0 ||
                scar_metal_engine_load_zero_copy(asym_path, nullptr, &am_eng) != 0 ||
                !ac_eng || !am_eng) {
                fprintf(stderr, "FAIL: Gate 5C asymmetric engine load failed!\n");
                if (ac_eng) scar_cpu_engine_free(ac_eng);
                if (am_eng) scar_metal_engine_free(am_eng);
                unlink(asym_path);
                return free_outer_and_return(18);
            }

            ScarBusStateO1 ac_st = {}, am_st = {};
            if (scar_cpu_bus_state_init(ac_eng, 1u, &ac_st) != 0 ||
                scar_metal_bus_state_init(am_eng, 1u, &am_st) != 0) {
                fprintf(stderr, "FAIL: Gate 5C asymmetric bus_state_init failed!\n");
                scar_cpu_bus_state_free(&ac_st);
                scar_metal_bus_state_free(&am_st);
                scar_cpu_engine_free(ac_eng);
                scar_metal_engine_free(am_eng);
                unlink(asym_path);
                return free_outer_and_return(18);
            }

            const uint32_t Ta = 96u;
            std::vector<uint8_t> a_seq(Ta);
            for (uint32_t t = 0; t < Ta; ++t) a_seq[t] = (uint8_t)natural_phrase[t % phrase_len];
            std::vector<float> ac_log(Ta * 256u), am_log(Ta * 256u);
            std::vector<float> ac_prb(Ta * 256u), am_prb(Ta * 256u);
            std::vector<uint8_t> ac_act(Ta), am_act(Ta);
            uint32_t ac_p = 0u, am_p = 0u;

            int rc_ac = scar_cpu_forward_sequence(ac_eng, &ac_st, a_seq.data(), 1u, Ta, ac_log.data(), ac_prb.data(), ac_act.data(), &ac_p);
            int rc_am = scar_metal_forward_sequence(am_eng, &am_st, a_seq.data(), 1u, Ta, am_log.data(), am_prb.data(), am_act.data(), &am_p);

            double a_cos = scar_test_cos_strict_f64(ac_log.data(), am_log.data(), ac_log.size());
            uint32_t a_match = 0u;
            for (uint32_t t = 0; t < Ta; ++t) if (ac_act[t] == am_act[t]) ++a_match;
            printf("[Gate 5C] Asymmetric (128/192/128/64, c=3): cos_logits=%.7f | pulses=%u/%u | action_match=%u/%u\n",
                   a_cos, am_p, ac_p, a_match, Ta);

            scar_cpu_bus_state_free(&ac_st);
            scar_metal_bus_state_free(&am_st);
            scar_cpu_engine_free(ac_eng);
            scar_metal_engine_free(am_eng);
            unlink(asym_path);

            if (rc_ac != 0 || rc_am != 0 || !scar_isfinite_f64(a_cos) ||
                a_cos <= 0.9999 || am_p != ac_p || a_match != Ta) {
                fprintf(stderr, "FAIL: Asymmetric parity failed (rc=%d/%d)!\n", rc_ac, rc_am);
                scar_metal_engine_free(m_eng);
                scar_cpu_engine_free(c_eng);
                unlink(sfield_path);
                unlink(uscar_path);
                return 18;
            }
        }

        /* ====================================================================
         * GATE 5D: PointScarFlow 3D Metal vs CPU Parity (<= 4 MiB, cos > 0.99999)
         * ==================================================================== */
        {
            const uint32_t n_pts = 512u;
            const uint32_t n_steps = 8u;
            std::vector<float> z_world(cfg.d_world);
            scar_build_harmonic_unit_frame_f32(z_world.data(), 1, (int)cfg.d_world, 7777ULL);

            std::vector<float> c_xyz((size_t)n_pts * 3u, 0.0f);
            std::vector<float> m_xyz((size_t)n_pts * 3u, 0.0f);

            int rc_c3d = scar_cpu_point_flow_3d_infer(c_eng, z_world.data(), n_pts, n_steps, c_xyz.data());
            int rc_m3d = scar_metal_point_flow_3d_infer(m_eng, z_world.data(), n_pts, n_steps, m_xyz.data());
            double cos_3d = scar_test_cos_strict_f64(c_xyz.data(), m_xyz.data(), c_xyz.size());
            printf("[Gate 5D] PointScarFlow 3D (pts=%u, steps=%u): rc=(%d,%d) | finite=%d | cos_xyz=%.7f\n",
                   n_pts, n_steps, rc_c3d, rc_m3d, scar_test_all_finite_f32(m_xyz.data(), m_xyz.size()), cos_3d);

            if (rc_c3d != 0 || rc_m3d != 0 || !scar_test_all_finite_f32(m_xyz.data(), m_xyz.size()) || cos_3d <= 0.99999) {
                fprintf(stderr, "FAIL: PointScarFlow 3D Metal vs CPU parity failed!\n");
                return 19;
            }
        }

        /* ====================================================================
         * GATE 5E: Tied 1e20f / FLT_MAX Tsallis-1.5 Metal Head + USCARv2 CRC32 Tamper Gate
         * ==================================================================== */
        {
            /* 1. Verify scar_metal_engine_load_zero_copy rejects tampered USCARv2 payload_crc32 */
            char bad_uscar[512];
            (void)scar_fmt_tmp_path(bad_uscar, sizeof(bad_uscar), "scar_phase1_bad_%d.uscar", (int)pid);
            if (uscar_v2_create_file(bad_uscar, cfg.d_world, cfg.d_bus, 4u, 8u, 4u) != 0) {
                fprintf(stderr, "FAIL: Gate 5E uscar_v2_create_file failed!\n");
                return free_outer_and_return(20);
            }
            ScarMmapView bmv = {nullptr, 0, -1, 0};
            if (scar_mmap_open(bad_uscar, 1, &bmv) != 0 || bmv.byte_len <= 128u) {
                fprintf(stderr, "FAIL: Gate 5E mmap open for USCARv2 tamper failed!\n");
                scar_mmap_close(&bmv);
                unlink(bad_uscar);
                return free_outer_and_return(20);
            }
            static_cast<uint8_t*>(bmv.base_ptr)[128] ^= 0x40u;
            scar_mmap_close(&bmv);
            ScarMetalEngine* bad_meng = nullptr;
            int bad_rc = scar_metal_engine_load_zero_copy(sfield_path, bad_uscar, &bad_meng);
            unlink(bad_uscar);
            if (bad_rc == 0 || bad_meng != nullptr) {
                fprintf(stderr, "FAIL: scar_metal_engine_load_zero_copy accepted tampered USCARv2!\n");
                if (bad_meng) scar_metal_engine_free(bad_meng);
                return free_outer_and_return(20);
            }

            /* 2. Tied 1e20f / FLT_MAX Tsallis-1.5 on Metal GPU (head_temp = 1e22f + identical anchors -> tied FLT_MAX/1e20f!) */
            char tie_path[512];
            (void)scar_fmt_tmp_path(tie_path, sizeof(tie_path), "scar_phase1_tie_%d.sfield.scar", (int)pid);
            if (scar_build_crystal_model_v9(tie_path, &cfg, nullptr, 0) != 0) {
                fprintf(stderr, "FAIL: Gate 5E scar_build_crystal_model_v9 failed!\n");
                return free_outer_and_return(21);
            }
            ScarMmapView tmv = {nullptr, 0, -1, 0};
            if (scar_mmap_open(tie_path, 1, &tmv) != 0) {
                fprintf(stderr, "FAIL: Gate 5E mmap open for tie crystal failed!\n");
                unlink(tie_path);
                return free_outer_and_return(21);
            }
            {
                uint8_t* tb = static_cast<uint8_t*>(tmv.base_ptr);
                ScarFieldHeaderV9 th;
                memcpy(&th, tb, sizeof(th));
                ScarTensorDescV9* tds = reinterpret_cast<ScarTensorDescV9*>(tb + th.desc_offset);
                for (uint32_t i = 0; i < th.num_descriptors; ++i) {
                    if (tds[i].layer_id == SCAR_LID_HEAD_SCALARS) {
                        float* hs = reinterpret_cast<float*>(tb + tds[i].byte_offset);
                        hs[SCAR_HS_HEAD_TEMP]   = 3.4e38f; /* Extreme head_temp drives top tied anchors to +-FLT_MAX */
                        hs[SCAR_HS_REFLEX_TEMP] = 1.0e20f; /* Extreme reflex_temp drives reflex Tsallis-1.5 to 1e20f */
                        tds[i].tensor_crc32 = scar_crc32_compute(hs, (size_t)tds[i].byte_len, 0u);
                    } else if (tds[i].layer_id == SCAR_LID_OUT_FORM_ANCHORS ||
                               tds[i].layer_id == SCAR_LID_OUT_WORLD_ANCHORS ||
                               tds[i].layer_id == SCAR_LID_OUT_BUS_ANCHORS ||
                               tds[i].layer_id == SCAR_LID_REFLEX_POLES) {
                        /* Make tokens 0..3 identical so all 4 tie at exact maximum score (+FLT_MAX / +1e20f)! */
                        float* anc = reinterpret_cast<float*>(tb + tds[i].byte_offset);
                        uint32_t cols = tds[i].cols;
                        for (uint32_t v = 1u; v < 4u; ++v) {
                            memcpy(anc + (size_t)v * cols, anc, (size_t)cols * sizeof(float));
                        }
                        for (uint32_t v = 4u; v < 256u; ++v) {
                            for (uint32_t c = 0u; c < cols; ++c) anc[(size_t)v * cols + c] = -anc[c];
                        }
                        tds[i].tensor_crc32 = scar_crc32_compute(anc, (size_t)tds[i].byte_len, 0u);
                    }
                }
                memcpy(tb, &th, sizeof(th));
                scar_test_reseal_v9_hdr_payload_only(tb, tmv.byte_len);
                scar_mmap_close(&tmv);
            }

            ScarMetalEngine* tm_eng = nullptr;
            if (scar_metal_engine_load_zero_copy(tie_path, nullptr, &tm_eng) != 0 || !tm_eng) {
                fprintf(stderr, "FAIL: Gate 5E Metal tie crystal load failed!\n");
                if (tm_eng) scar_metal_engine_free(tm_eng);
                unlink(tie_path);
                return free_outer_and_return(21);
            }
            ScarBusStateO1 tm_st = {};
            if (scar_metal_bus_state_init(tm_eng, 1u, &tm_st) != 0) {
                fprintf(stderr, "FAIL: Gate 5E Metal tie bus_state_init failed!\n");
                scar_metal_engine_free(tm_eng);
                unlink(tie_path);
                return free_outer_and_return(21);
            }
            const uint8_t tie_seq[8] = {'A', 'B', 'C', 'D', 'E', 'F', 'G', 'H'};
            std::vector<float> t_log(8u * 256u), t_prb(8u * 256u);
            uint8_t t_act[8];
            int rc_tie = scar_metal_forward_sequence(tm_eng, &tm_st, tie_seq, 1u, 8u, t_log.data(), t_prb.data(), t_act, nullptr);

            bool tie_ok = (rc_tie == 0) && scar_test_all_finite_f32(t_prb.data(), t_prb.size());
            for (uint32_t t = 0u; t < 8u; ++t) {
                double psum = 0.0;
                for (uint32_t v = 0u; v < 256u; ++v) psum += (double)t_prb[(size_t)t * 256u + v];
                if (!scar_test_err_within_f64(fabs(psum - 1.0), 1e-4)) tie_ok = false;
            }
            printf("[Gate 5E] Metal Tied 1e20f/FLT_MAX Tsallis-1.5 + USCARv2 CRC32 Tamper Gate: ok=%d\n", tie_ok ? 1 : 0);

            scar_metal_bus_state_free(&tm_st);
            scar_metal_engine_free(tm_eng);
            unlink(tie_path);
            if (!tie_ok) {
                fprintf(stderr, "FAIL: Metal tied 1e20f/FLT_MAX Tsallis-1.5 sum==1.0 failed!\n");
                return 21;
            }
        }

        /* ====================================================================
         * GATE 5F: Full Width d_model = 2048 (d_key = 2048 = SCAR_METAL_MAX_MODEL_DIM)
         *          B=2 Multi-chunk streaming (b>0 stride + has_prev 1-hop k_prev +
         *          super-unit amax<=2 / NaN / 1e30 / 1e-42 subnormal sanitization)
         *          + CPU Parity (< 1.5 GiB) + Fail-Closed Rejection for d_key > 2048
         * ==================================================================== */
        {
            ScarEngineConfig cfg2k;
            scar_default_config(&cfg2k, SCAR_METAL_MAX_MODEL_DIM);
            cfg2k.d_key           = SCAR_METAL_MAX_MODEL_DIM;
            cfg2k.num_cycles      = 2u;
            cfg2k.base_rank       = 4u;
            cfg2k.scar_rank       = 4u;
            cfg2k.num_mos_experts = 4u;
            cfg2k.mos_rank        = 4u;

            char path2k[512];
            (void)scar_fmt_tmp_path(path2k, sizeof(path2k), "scar_phase1_2048_%d.sfield.scar", (int)pid);
            if (scar_build_crystal_model_v9(path2k, &cfg2k, nullptr, 0) != 0) {
                fprintf(stderr, "FAIL: scar_build_crystal_model_v9(d_model=2048, d_key=2048) failed!\n");
                return 22;
            }

            ScarCpuEngine*   c2k_eng = nullptr;
            ScarMetalEngine* m2k_eng = nullptr;
            if (scar_cpu_engine_load_mmap(path2k, nullptr, &c2k_eng) != 0 ||
                scar_metal_engine_load_zero_copy(path2k, nullptr, &m2k_eng) != 0) {
                fprintf(stderr, "FAIL: loading d_model=2048 (d_key=2048) engine failed!\n");
                if (c2k_eng != nullptr) scar_cpu_engine_free(c2k_eng);
                if (m2k_eng != nullptr) scar_metal_engine_free(m2k_eng);
                unlink(path2k);
                return 23;
            }

            const uint32_t B2k = 2u;
            const uint32_t T2k = 16u;
            ScarBusStateO1 c2k_st = {}, m2k_st = {};
            if (scar_cpu_bus_state_init(c2k_eng, B2k, &c2k_st) != 0 ||
                scar_metal_bus_state_init(m2k_eng, B2k, &m2k_st) != 0) {
                fprintf(stderr, "FAIL: bus_state_init(d_model=2048, d_key=2048, B=2) failed!\n");
                scar_cpu_bus_state_free(&c2k_st);
                scar_metal_bus_state_free(&m2k_st);
                scar_cpu_engine_free(c2k_eng);
                scar_metal_engine_free(m2k_eng);
                unlink(path2k);
                return 23;
            }

            std::vector<uint8_t> seq2k((size_t)B2k * T2k);
            for (uint32_t b = 0; b < B2k; ++b) {
                for (uint32_t t = 0; t < T2k; ++t) {
                    seq2k[(size_t)b * T2k + t] = (uint8_t)natural_phrase[(t + b * 7u) % phrase_len];
                }
            }
            std::vector<float> c2k_log((size_t)B2k * T2k * 256u), m2k_log((size_t)B2k * T2k * 256u);
            std::vector<float> c2k_prb((size_t)B2k * T2k * 256u), m2k_prb((size_t)B2k * T2k * 256u);
            std::vector<uint8_t> c2k_act((size_t)B2k * T2k), m2k_act((size_t)B2k * T2k);
            uint32_t c2k_p = 0u, m2k_p = 0u;

            int rc_c2k = scar_cpu_forward_sequence(c2k_eng, &c2k_st, seq2k.data(), B2k, T2k,
                                                   c2k_log.data(), c2k_prb.data(), c2k_act.data(), &c2k_p);
            int rc_m2k = scar_metal_forward_sequence(m2k_eng, &m2k_st, seq2k.data(), B2k, T2k,
                                                     m2k_log.data(), m2k_prb.data(), m2k_act.data(), &m2k_p);
            double cos2k_a = scar_test_cos_strict_f64(c2k_log.data(), m2k_log.data(), c2k_log.size());

            /* Streaming chunk 2: persistent k_prev_state (has_prev==1, 1-hop roll64 at d_key=2048, B=2) */
            uint32_t c2k_p2 = 0u, m2k_p2 = 0u;
            int rc_c2k2 = scar_cpu_forward_sequence(c2k_eng, &c2k_st, seq2k.data(), B2k, T2k,
                                                    c2k_log.data(), c2k_prb.data(), c2k_act.data(), &c2k_p2);
            int rc_m2k2 = scar_metal_forward_sequence(m2k_eng, &m2k_st, seq2k.data(), B2k, T2k,
                                                      m2k_log.data(), m2k_prb.data(), m2k_act.data(), &m2k_p2);
            double cos2k_b = scar_test_cos_strict_f64(c2k_log.data(), m2k_log.data(), c2k_log.size());

            /* Chunk 3: b=0 amax>2 extreme (1e30+NAN+±4); b=1 super-unit amax<=2 (1.5f -> n2=4608 > 4.0) */
            for (uint32_t c = 0u; c < cfg2k.d_key; ++c) {
                float v0 = (c == 0u) ? 1.0e30f : ((c == 1u) ? NAN : ((c & 1u) ? -4.0f : 4.0f));
                float v1 = 1.5f;
                c2k_st.k_prev[c] = v0;
                m2k_st.k_prev[c] = v0;
                c2k_st.k_prev[(size_t)cfg2k.d_key + c] = v1;
                m2k_st.k_prev[(size_t)cfg2k.d_key + c] = v1;
            }
            c2k_st.has_prev_key[0] = 1u; c2k_st.has_prev_key[1] = 1u;
            m2k_st.has_prev_key[0] = 1u; m2k_st.has_prev_key[1] = 1u;
            uint32_t c2k_p3 = 0u, m2k_p3 = 0u;
            int rc_c2k3 = scar_cpu_forward_sequence(c2k_eng, &c2k_st, seq2k.data(), B2k, T2k,
                                                    c2k_log.data(), c2k_prb.data(), c2k_act.data(), &c2k_p3);
            int rc_m2k3 = scar_metal_forward_sequence(m2k_eng, &m2k_st, seq2k.data(), B2k, T2k,
                                                      m2k_log.data(), m2k_prb.data(), m2k_act.data(), &m2k_p3);
            double cos2k_c = scar_test_cos_strict_f64(c2k_log.data(), m2k_log.data(), c2k_log.size());

            /* Chunk 4: b=0 NAN + 1.0f (amax<=2, non-finite); b=1 pure 1e-42f subnormals (finite n2<=4) */
            for (uint32_t c = 0u; c < cfg2k.d_key; ++c) {
                float v0 = (c == 0u) ? NAN : 1.0f;
                float v1 = 1.0e-42f;
                c2k_st.k_prev[c] = v0;
                m2k_st.k_prev[c] = v0;
                c2k_st.k_prev[(size_t)cfg2k.d_key + c] = v1;
                m2k_st.k_prev[(size_t)cfg2k.d_key + c] = v1;
            }
            uint32_t c2k_p4 = 0u, m2k_p4 = 0u;
            int rc_c2k4 = scar_cpu_forward_sequence(c2k_eng, &c2k_st, seq2k.data(), B2k, T2k,
                                                    c2k_log.data(), c2k_prb.data(), c2k_act.data(), &c2k_p4);
            int rc_m2k4 = scar_metal_forward_sequence(m2k_eng, &m2k_st, seq2k.data(), B2k, T2k,
                                                      m2k_log.data(), m2k_prb.data(), m2k_act.data(), &m2k_p4);
            double cos2k_d = scar_test_cos_strict_f64(c2k_log.data(), m2k_log.data(), c2k_log.size());

            size_t alloc2k = scar_metal_allocated_bytes(m2k_eng);
            double cos2k = std::min(std::min(cos2k_a, cos2k_b), std::min(cos2k_c, cos2k_d));
            int kp_fin_ok = scar_test_all_finite_f32(m2k_st.k_prev, (size_t)B2k * cfg2k.d_key);
            double cos_kp = scar_test_cos_strict_f64(c2k_st.k_prev, m2k_st.k_prev, (size_t)B2k * cfg2k.d_key);

            scar_cpu_bus_state_free(&c2k_st);
            scar_metal_bus_state_free(&m2k_st);
            scar_cpu_engine_free(c2k_eng);
            scar_metal_engine_free(m2k_eng);
            unlink(path2k);

            /* Fail-closed check: d_key = SCAR_METAL_MAX_MODEL_DIM + 64 (2112) must be rejected with rc == -8 */
            ScarEngineConfig cfg_over;
            scar_default_config(&cfg_over, 64u);
            cfg_over.d_key           = SCAR_METAL_MAX_MODEL_DIM + 64u;
            cfg_over.num_cycles      = 1u;
            cfg_over.base_rank       = 4u;
            cfg_over.scar_rank       = 4u;
            cfg_over.num_mos_experts = 0u;
            char path_over[512];
            (void)scar_fmt_tmp_path(path_over, sizeof(path_over), "scar_phase1_dk2112_%d.sfield.scar", (int)pid);
            int rc_over_build = scar_build_crystal_model_v9(path_over, &cfg_over, nullptr, 0);
            ScarMetalEngine* m_over = nullptr;
            int rc_over_load = (rc_over_build == 0)
                ? scar_metal_engine_load_zero_copy(path_over, nullptr, &m_over)
                : -999;
            if (m_over != nullptr) scar_metal_engine_free(m_over);
            unlink(path_over);

            printf("[Gate 5F] d_model=2048 (d_key=2048, B=2): cos=(%.7f,%.7f,%.7f,%.7f) | cos_kp=%.7f | kp_fin=%d | p=%u | over2112_rc=%d | alloc=%.2f MiB (< 1536 MiB)\n",
                   cos2k_a, cos2k_b, cos2k_c, cos2k_d, cos_kp, kp_fin_ok, c2k_p, rc_over_load,
                   (double)alloc2k / (1024.0 * 1024.0));

            if (rc_c2k != 0 || rc_m2k != 0 || rc_c2k2 != 0 || rc_m2k2 != 0 ||
                rc_c2k3 != 0 || rc_m2k3 != 0 || rc_c2k4 != 0 || rc_m2k4 != 0 ||
                cos2k <= 0.99999 || cos_kp <= 0.99999 || c2k_p < 4u ||
                m2k_p != c2k_p || m2k_p2 != c2k_p2 || m2k_p3 != c2k_p3 || m2k_p4 != c2k_p4 ||
                !kp_fin_ok || rc_over_build != 0 || rc_over_load != -8 ||
                alloc2k >= (1536ULL * 1024ULL * 1024ULL)) {
                fprintf(stderr, "FAIL: d_model=2048 (d_key=2048, B=2) Metal parity, extreme/super-unit/subnormal k_prev, or over-cap fail-closed gate failed!\n");
                return 24;
            }
        }

        /* ====================================================================
         * GATE 6: Sovereign Scar Lean 8-Stage Zero-Copy
         *         (ProperTime OFF & ON + Lean SCache < 20 KB + Unrestricted Rank r=16 + USCARv2)
         * ==================================================================== */
        {
            /* 6A. d=64, B=1 Scar Lean (ProperTime OFF & ProperTime ON) across T = 64, 512, 4096 */
            char lean_off_path[512];
            char lean_on_path[512];
            (void)scar_fmt_tmp_path(lean_off_path, sizeof(lean_off_path), "scar_phase1_lean_off_%d.sfield.scar", (int)pid);
            (void)scar_fmt_tmp_path(lean_on_path, sizeof(lean_on_path), "scar_phase1_lean_on_%d.sfield.scar",  (int)pid);

            ScarEngineConfig lcfg_off, lcfg_on;
            scar_lean_default_config(&lcfg_off, 64u);
            lcfg_off.lean_mode                = 1u;
            lcfg_off.enable_proper_time_phase = 0u;

            scar_lean_default_config(&lcfg_on, 64u);
            lcfg_on.lean_mode                = 1u;
            lcfg_on.enable_proper_time_phase = 1u;

            if (scar_build_crystal_model_v9(lean_off_path, &lcfg_off,
                                            reinterpret_cast<const uint8_t*>(seed_corpus), strlen(seed_corpus)) != 0 ||
                scar_build_crystal_model_v9(lean_on_path, &lcfg_on,
                                            reinterpret_cast<const uint8_t*>(seed_corpus), strlen(seed_corpus)) != 0) {
                fprintf(stderr, "FAIL: scar_build_crystal_model_v9 (Scar Lean d=64) failed!\n");
                return 25;
            }

            ScarCpuEngine*   lc_off = nullptr;
            ScarMetalEngine* lm_off = nullptr;
            ScarCpuEngine*   lc_on  = nullptr;
            ScarMetalEngine* lm_on  = nullptr;

            if (scar_cpu_engine_load_mmap(lean_off_path, nullptr, &lc_off) != 0 ||
                scar_metal_engine_load_zero_copy(lean_off_path, nullptr, &lm_off) != 0 ||
                scar_cpu_engine_load_mmap(lean_on_path, nullptr, &lc_on) != 0 ||
                scar_metal_engine_load_zero_copy(lean_on_path, nullptr, &lm_on) != 0) {
                fprintf(stderr, "FAIL: loading Scar Lean d=64 engines failed!\n");
                unlink(lean_off_path);
                unlink(lean_on_path);
                return 26;
            }

            if (scar_metal_is_zero_copy_verified(lm_off) != 1 ||
                scar_metal_is_zero_copy_verified(lm_on) != 1) {
                fprintf(stderr, "FAIL: Scar Lean d=64 zero-copy bytesNoCopy verification failed!\n");
                return 27;
            }

            ScarBusStateO1 cst_off = {}, mst_off = {};
            ScarBusStateO1 cst_on  = {}, mst_on  = {};
            scar_cpu_bus_state_init(lc_off, 1u, &cst_off);
            scar_metal_bus_state_init(lm_off, 1u, &mst_off);
            scar_cpu_bus_state_init(lc_on,  1u, &cst_on);
            scar_metal_bus_state_init(lm_on,  1u, &mst_on);

            const size_t lean_st_bytes_off = mst_off.total_allocated_bytes;
            const void*  lean_arena_off    = mst_off.arena_ptr;
            const size_t lean_st_bytes_on  = mst_on.total_allocated_bytes;
            const void*  lean_arena_on     = mst_on.arena_ptr;

            if (lean_st_bytes_off >= 20480ULL || lean_st_bytes_on >= 20480ULL) {
                fprintf(stderr, "FAIL: Scar Lean d=64, B=1 SCache state (%zu B) exceeded 20 KB envelope!\n",
                        lean_st_bytes_off);
                return 28;
            }

            const uint32_t lean_Ts[3] = {64u, 512u, 4096u};
            double min_cos_off = 1.0, min_cos_on = 1.0, cos_off_vs_on = 1.0;

            for (int ti = 0; ti < 3; ++ti) {
                uint32_t Tl = lean_Ts[ti];
                std::vector<uint8_t> lseq(Tl);
                for (uint32_t t = 0; t < Tl; ++t) {
                    lseq[t] = (uint8_t)natural_phrase[(t * 3u + ti * 11u) % phrase_len];
                }
                std::vector<float> cl_off((size_t)Tl * 256u), ml_off((size_t)Tl * 256u);
                std::vector<float> cp_off((size_t)Tl * 256u), mp_off((size_t)Tl * 256u);
                std::vector<uint8_t> ca_off(Tl), ma_off(Tl);
                uint32_t np_coff = 0u, np_moff = 0u;

                std::vector<float> cl_on((size_t)Tl * 256u), ml_on((size_t)Tl * 256u);
                std::vector<float> cp_on((size_t)Tl * 256u), mp_on((size_t)Tl * 256u);
                std::vector<uint8_t> ca_on(Tl), ma_on(Tl);
                uint32_t np_con = 0u, np_mon = 0u;

                int r0 = scar_cpu_forward_sequence(lc_off, &cst_off, lseq.data(), 1u, Tl,
                                                   cl_off.data(), cp_off.data(), ca_off.data(), &np_coff);
                int r1 = scar_metal_forward_sequence(lm_off, &mst_off, lseq.data(), 1u, Tl,
                                                     ml_off.data(), mp_off.data(), ma_off.data(), &np_moff);
                int r2 = scar_cpu_forward_sequence(lc_on, &cst_on, lseq.data(), 1u, Tl,
                                                   cl_on.data(), cp_on.data(), ca_on.data(), &np_con);
                int r3 = scar_metal_forward_sequence(lm_on, &mst_on, lseq.data(), 1u, Tl,
                                                     ml_on.data(), mp_on.data(), ma_on.data(), &np_mon);
                if (r0 != 0 || r1 != 0 || r2 != 0 || r3 != 0) {
                    fprintf(stderr, "FAIL: Scar Lean forward failed at T=%u (%d,%d,%d,%d)!\n", Tl, r0, r1, r2, r3);
                    return 29;
                }

                if (mst_off.total_allocated_bytes != lean_st_bytes_off || mst_off.arena_ptr != lean_arena_off ||
                    mst_on.total_allocated_bytes  != lean_st_bytes_on  || mst_on.arena_ptr  != lean_arena_on) {
                    fprintf(stderr, "FAIL: Scar Lean SCache O(1) delta != 0 at T=%u!\n", Tl);
                    return 30;
                }

                double c_off = scar_test_cos_strict_f64(cl_off.data(), ml_off.data(), cl_off.size());
                double c_on  = scar_test_cos_strict_f64(cl_on.data(),  ml_on.data(),  cl_on.size());
                if (c_off < min_cos_off) min_cos_off = c_off;
                if (c_on  < min_cos_on)  min_cos_on  = c_on;
                if (ti == 0) {
                    cos_off_vs_on = scar_test_cos_strict_f64(ml_off.data(), ml_on.data(), ml_off.size());
                }

                uint32_t m_off = 0u, m_on = 0u;
                for (uint32_t t = 0; t < Tl; ++t) {
                    if (ca_off[t] == ma_off[t]) ++m_off;
                    if (ca_on[t]  == ma_on[t])  ++m_on;
                }
                const uint32_t max_qmc_boundary_flips = (Tl >= 512u) ? (Tl / 512u) : 0u;
                if (c_off <= 0.999999 || c_on <= 0.999999 ||
                    np_moff != np_coff || np_mon != np_con ||
                    (Tl - m_off) > max_qmc_boundary_flips || (Tl - m_on) > max_qmc_boundary_flips) {
                    fprintf(stderr,
                            "FAIL: Scar Lean d=64 parity at T=%u (cos_off=%.7f, cos_on=%.7f, act=%u/%u, %u/%u)!\n",
                            Tl, c_off, c_on, m_off, Tl, m_on, Tl);
                    return 31;
                }
            }

            printf("[Gate 6A] Sovereign Scar Lean d=64, B=1 (T=64..4096): SCache=%.2f KiB (delta=0) | cos_off=%.7f | cos_on=%.7f | off_vs_on=%.6f\n",
                   (double)lean_st_bytes_off / 1024.0, min_cos_off, min_cos_on, cos_off_vs_on);

            scar_cpu_bus_state_free(&cst_off);
            scar_metal_bus_state_free(&mst_off);
            scar_cpu_bus_state_free(&cst_on);
            scar_metal_bus_state_free(&mst_on);
            scar_cpu_engine_free(lc_off);
            scar_metal_engine_free(lm_off);
            scar_cpu_engine_free(lc_on);
            scar_metal_engine_free(lm_on);
            unlink(lean_off_path);
            unlink(lean_on_path);

            if (!scar_isfinite_f64(cos_off_vs_on) || cos_off_vs_on > 0.99999) {
                fprintf(stderr, "FAIL: ProperTime SO(2) flag had no observable finite effect on logits (cos=%.7f)!\n", cos_off_vs_on);
                return 32;
            }

            /* 6B. Unrestricted Rank r_tot = 16 > 8 (base_rank=8, mos_top_k=2, mos_rank=4) + ProperTime ON + USCARv2 */
            char lean_r16_path[512];
            (void)scar_fmt_tmp_path(lean_r16_path, sizeof(lean_r16_path), "scar_phase1_lean_r16_%d.sfield.scar", (int)pid);

            ScarEngineConfig lcfg_r16;
            scar_lean_default_config(&lcfg_r16, 128u);
            lcfg_r16.lean_mode                = 1u;
            lcfg_r16.enable_proper_time_phase = 1u;
            lcfg_r16.num_cycles               = 2u;
            lcfg_r16.base_rank                = 8u;
            lcfg_r16.scar_rank                = 8u;
            lcfg_r16.num_mos_experts          = 8u;
            lcfg_r16.mos_top_k                = 2u;
            lcfg_r16.mos_rank                 = 4u; /* r_tot = 8 + 2 * 4 = 16 > 8! */

            if (scar_build_crystal_model_v9(lean_r16_path, &lcfg_r16,
                                            reinterpret_cast<const uint8_t*>(seed_corpus), strlen(seed_corpus)) != 0) {
                fprintf(stderr, "FAIL: scar_build_crystal_model_v9 (Scar Lean r_tot=16) failed!\n");
                return 33;
            }

            /* Set MoS horizon kappa = -0.25f so top_k=2 specialists unconditionally fire (r_tot = 16 on every pulse!) */
            {
                ScarMmapView mv16 = {nullptr, 0, -1, 0};
                if (scar_mmap_open(lean_r16_path, 1, &mv16) != 0) {
                    fprintf(stderr, "FAIL: Gate 6B mmap open for r_tot=16 failed!\n");
                    unlink(lean_r16_path);
                    return free_outer_and_return(33);
                }
                {
                    uint8_t* b16 = static_cast<uint8_t*>(mv16.base_ptr);
                    ScarFieldHeaderV9 h16;
                    memcpy(&h16, b16, sizeof(h16));
                    ScarTensorDescV9* ds16 = reinterpret_cast<ScarTensorDescV9*>(b16 + h16.desc_offset);
                    for (uint32_t i = 0; i < h16.num_descriptors; ++i) {
                        for (uint32_t m = 0; m < h16.num_cycles; ++m) {
                            if (ds16[i].layer_id == SCAR_LID_FLOW_F_MOS_KG(m) ||
                                ds16[i].layer_id == SCAR_LID_FLOW_W_MOS_KG(m)) {
                                float* kg = reinterpret_cast<float*>(b16 + ds16[i].byte_offset);
                                for (uint32_t e = 0; e < h16.num_mos_experts; ++e) {
                                    kg[e] = -0.25f; /* guarantees >= 2 active experts -> r_tot = 16! */
                                }
                                ds16[i].tensor_crc32 = scar_crc32_compute(kg, (size_t)ds16[i].byte_len, 0u);
                            }
                        }
                    }
                    memcpy(b16, &h16, sizeof(h16));
                    scar_test_reseal_v9_hdr_payload_only(b16, mv16.byte_len);
                    scar_mmap_close(&mv16);
                }
            }

            ScarCpuEngine*   lc_r16 = nullptr;
            ScarMetalEngine* lm_r16 = nullptr;
            if (scar_cpu_engine_load_mmap(lean_r16_path, uscar_path, &lc_r16) != 0 ||
                scar_metal_engine_load_zero_copy(lean_r16_path, uscar_path, &lm_r16) != 0) {
                fprintf(stderr, "FAIL: loading Scar Lean r_tot=16 + USCARv2 failed!\n");
                unlink(lean_r16_path);
                return 34;
            }
            int zc_r16 = scar_metal_is_zero_copy_verified(lm_r16);

            const uint32_t Br16 = 2u;
            const uint32_t Tr16 = 192u;
            std::vector<uint8_t> seq_r16((size_t)Br16 * Tr16);
            for (uint32_t b = 0; b < Br16; ++b) {
                for (uint32_t t = 0; t < Tr16; ++t) {
                    seq_r16[(size_t)b * Tr16 + t] = (uint8_t)natural_phrase[(t + b * 23u) % phrase_len];
                }
            }

            ScarBusStateO1 cst_r16 = {}, mst_r16 = {};
            if (scar_cpu_bus_state_init(lc_r16, Br16, &cst_r16) != 0 ||
                scar_metal_bus_state_init(lm_r16, Br16, &mst_r16) != 0) {
                fprintf(stderr, "FAIL: Gate 6B bus_state_init failed!\n");
                scar_cpu_bus_state_free(&cst_r16);
                scar_metal_bus_state_free(&mst_r16);
                scar_cpu_engine_free(lc_r16);
                scar_metal_engine_free(lm_r16);
                unlink(lean_r16_path);
                return free_outer_and_return(34);
            }

            std::vector<float> cl_r16((size_t)Br16 * Tr16 * 256u), ml_r16((size_t)Br16 * Tr16 * 256u);
            std::vector<float> cp_r16((size_t)Br16 * Tr16 * 256u), mp_r16((size_t)Br16 * Tr16 * 256u);
            std::vector<uint8_t> ca_r16((size_t)Br16 * Tr16), ma_r16((size_t)Br16 * Tr16);
            uint32_t np_cr16 = 0u, np_mr16 = 0u;

            int rc_cr16 = scar_cpu_forward_sequence(lc_r16, &cst_r16, seq_r16.data(), Br16, Tr16,
                                                    cl_r16.data(), cp_r16.data(), ca_r16.data(), &np_cr16);
            int rc_mr16 = scar_metal_forward_sequence(lm_r16, &mst_r16, seq_r16.data(), Br16, Tr16,
                                                      ml_r16.data(), mp_r16.data(), ma_r16.data(), &np_mr16);

            double cos_r16 = scar_test_cos_strict_f64(cl_r16.data(), ml_r16.data(), cl_r16.size());
            double cos_prb_r16 = scar_test_cos_strict_f64(cp_r16.data(), mp_r16.data(), cp_r16.size());
            uint32_t act_r16 = 0u;
            for (size_t i = 0; i < ca_r16.size(); ++i) {
                if (ca_r16[i] == ma_r16[i]) ++act_r16;
            }

            printf("[Gate 6B] Sovereign Scar Lean (r_tot=16, ProperTime ON, USCARv2, bytesNoCopy=%d): cos_logits=%.7f | cos_probs=%.7f | pulses=%u/%u | act=%u/%zu\n",
                   zc_r16, cos_r16, cos_prb_r16, np_mr16, np_cr16, act_r16, ca_r16.size());

            scar_cpu_bus_state_free(&cst_r16);
            scar_metal_bus_state_free(&mst_r16);
            scar_cpu_engine_free(lc_r16);
            scar_metal_engine_free(lm_r16);
            unlink(lean_r16_path);

            if (rc_cr16 != 0 || rc_mr16 != 0 || zc_r16 != 1 ||
                cos_r16 <= 0.999999 || np_mr16 != np_cr16 || act_r16 != ca_r16.size()) {
                fprintf(stderr, "FAIL: Gate 6B Scar Lean r_tot=16 + USCARv2 parity failed!\n");
                return 35;
            }

            /* 6C. Scar Lean Optional 3D + Zero-Shock Lean -> Titan Promotion (Metal <-> CPU Parity!) */
            char lean_3d_path[512], prom_titan_path[512];
            (void)scar_fmt_tmp_path(lean_3d_path, sizeof(lean_3d_path), "scar_phase1_lean3d_%d.sfield.scar",   (int)pid);
            (void)scar_fmt_tmp_path(prom_titan_path, sizeof(prom_titan_path), "scar_phase1_prom_tit_%d.sfield.scar", (int)pid);

            ScarEngineConfig lcfg_3d;
            scar_lean_default_config(&lcfg_3d, 64u);
            lcfg_3d.enable_point_3d = 1u;
            if (scar_build_crystal_model_v9(lean_3d_path, &lcfg_3d,
                                            reinterpret_cast<const uint8_t*>(seed_corpus), strlen(seed_corpus)) != 0 ||
                scar_promote_lean_to_titan_v9(lean_3d_path, prom_titan_path, 128u, 128u, 128u, 64u, 3u) != 0) {
                fprintf(stderr, "FAIL: building Lean+3D or promoting Lean -> Titan failed!\n");
                return 36;
            }

            ScarCpuEngine *c_l3d = nullptr, *c_ptit = nullptr;
            ScarMetalEngine *m_l3d = nullptr, *m_ptit = nullptr;
            if (scar_cpu_engine_load_mmap(lean_3d_path, nullptr, &c_l3d) != 0 ||
                scar_metal_engine_load_zero_copy(lean_3d_path, nullptr, &m_l3d) != 0 ||
                scar_cpu_engine_load_mmap(prom_titan_path, nullptr, &c_ptit) != 0 ||
                scar_metal_engine_load_zero_copy(prom_titan_path, nullptr, &m_ptit) != 0) {
                fprintf(stderr, "FAIL: loading Lean+3D / promoted Titan failed!\n");
                return 37;
            }

            std::vector<float> zw64(64), xyz_c(128 * 3), xyz_m(128 * 3);
            int rc_enc6c = scar_cpu_encode_world_prompt(c_l3d, reinterpret_cast<const uint8_t*>(natural_phrase), (uint32_t)phrase_len, zw64.data());
            int rc_3dc = scar_cpu_point_flow_3d_infer(c_l3d, zw64.data(), 128u, 8u, xyz_c.data());
            int rc_3dm = scar_metal_point_flow_3d_infer(m_l3d, zw64.data(), 128u, 8u, xyz_m.data());
            double cos_l3d = scar_test_cos_strict_f64(xyz_c.data(), xyz_m.data(), xyz_c.size());

            ScarBusStateO1 s_l3d = {}, s_mtit = {};
            int rc_init6c_c = scar_cpu_bus_state_init(c_l3d, 1u, &s_l3d);
            int rc_init6c_m = scar_metal_bus_state_init(m_ptit, 1u, &s_mtit);
            std::vector<float> log_lean64(64 * 256), log_tit128_m(64 * 256);
            int rc_fwd6c_c = (rc_init6c_c == 0) ? scar_cpu_forward_sequence(c_l3d, &s_l3d, reinterpret_cast<const uint8_t*>(natural_phrase), 1u, 64u,
                                                                            log_lean64.data(), nullptr, nullptr, nullptr) : -1;
            int rc_fwd6c_m = (rc_init6c_m == 0) ? scar_metal_forward_sequence(m_ptit, &s_mtit, reinterpret_cast<const uint8_t*>(natural_phrase), 1u, 64u,
                                                                              log_tit128_m.data(), nullptr, nullptr, nullptr) : -1;
            double cos_prom_cm = scar_test_cos_strict_f64(log_lean64.data(), log_tit128_m.data(), log_lean64.size());

            printf("[Gate 6C] Lean Optional 3D + Zero-Shock Lean(64,M=1)->Titan(128,M=3): cos_3d=%.7f | cos_promoted_metal=%.7f\n",
                   cos_l3d, cos_prom_cm);

            scar_cpu_bus_state_free(&s_l3d);
            scar_metal_bus_state_free(&s_mtit);
            scar_cpu_engine_free(c_l3d);
            scar_metal_engine_free(m_l3d);
            scar_cpu_engine_free(c_ptit);
            scar_metal_engine_free(m_ptit);
            unlink(lean_3d_path);
            unlink(prom_titan_path);

            if (rc_enc6c != 0 || rc_3dc != 0 || rc_3dm != 0 ||
                rc_init6c_c != 0 || rc_init6c_m != 0 || rc_fwd6c_c != 0 || rc_fwd6c_m != 0 ||
                cos_l3d <= 0.999999 || cos_prom_cm <= 0.999999) {
                fprintf(stderr, "FAIL: Gate 6C Lean Optional 3D or Zero-Shock Lean->Titan promotion failed!\n");
                return 38;
            }
        }

        /* ====================================================================
         * GATE 7: 7-Axis Zero-Shock Promotion & MoS Growth on Zero-Copy Apple Metal
         *         (Trained Lean d=64,M=1,E=2,K=2 -> Titan d=128,M=3,E=8,K=2, 3D=1 & 3D=0)
         * ==================================================================== */
        {
            char g7_lean_path[512], g7_tit3d_path[512], g7_titno3d_path[512];
            (void)scar_fmt_tmp_path(g7_lean_path, sizeof(g7_lean_path), "scar_phase1_g7_lean_%d.sfield.scar",    (int)pid);
            (void)scar_fmt_tmp_path(g7_tit3d_path, sizeof(g7_tit3d_path), "scar_phase1_g7_tit3d_%d.sfield.scar",   (int)pid);
            (void)scar_fmt_tmp_path(g7_titno3d_path, sizeof(g7_titno3d_path), "scar_phase1_g7_titno3d_%d.sfield.scar", (int)pid);

            ScarEngineConfig g7_cfg;
            scar_lean_default_config(&g7_cfg, 64u);
            g7_cfg.num_mos_experts = 2u;
            g7_cfg.mos_top_k       = 2u;
            g7_cfg.enable_point_3d = 0u;

            ScarLeanCpuTrainer* g7_tr = nullptr;
            if (scar_lean_cpu_init_from_t0(&g7_cfg, reinterpret_cast<const uint8_t*>(seed_corpus), strlen(seed_corpus), nullptr, &g7_tr) != 0 || !g7_tr) {
                fprintf(stderr, "FAIL: Gate 7 scar_lean_cpu_init_from_t0 failed!\n");
                return 39;
            }
            ScarBusStateO1 g7_tr_st = {};
            if (scar_lean_cpu_bus_state_init(g7_tr, 2u, &g7_tr_st) != 0) {
                fprintf(stderr, "FAIL: Gate 7 scar_lean_cpu_bus_state_init failed!\n");
                scar_lean_cpu_free(g7_tr);
                return free_outer_and_return(39);
            }
            std::vector<uint8_t> g7_batch(2u * 64u), g7_ooc(2u * 64u, 0u);
            for (size_t i = 0; i < g7_batch.size(); ++i) {
                g7_batch[i] = static_cast<uint8_t>(natural_phrase[(i * 7u) % phrase_len]);
            }
            for (int s = 0; s < 4; ++s) {
                ScarLeanStepMetrics sm = {};
                if (scar_lean_cpu_train_step_no_grad(g7_tr, &g7_tr_st, g7_batch.data(), g7_ooc.data(), 2u, 64u, 0.05f, 0.05f, &sm) != 0) {
                    fprintf(stderr, "FAIL: Gate 7 train_step_no_grad failed at step %d!\n", s);
                    scar_cpu_bus_state_free(&g7_tr_st);
                    scar_lean_cpu_free(g7_tr);
                    return free_outer_and_return(40);
                }
            }
            if (scar_lean_cpu_consolidate_v1_domain(g7_tr, 0.50f) != 0) {
                fprintf(stderr, "FAIL: Gate 7 consolidate_v1_domain failed!\n");
                scar_cpu_bus_state_free(&g7_tr_st);
                scar_lean_cpu_free(g7_tr);
                return free_outer_and_return(40);
            }
            int exp_rc = scar_lean_cpu_export_v9(g7_tr, g7_lean_path);
            scar_cpu_bus_state_free(&g7_tr_st);
            scar_lean_cpu_free(g7_tr);
            if (exp_rc != 0) {
                fprintf(stderr, "FAIL: Gate 7 scar_lean_cpu_export_v9 failed!\n");
                return 40;
            }

            if (scar_promote_and_grow_v9(g7_lean_path, g7_tit3d_path,   128u, 128u, 128u, 64u, 3u, 8u, 2u, 1, 1) != 0 ||
                scar_promote_and_grow_v9(g7_lean_path, g7_titno3d_path, 128u, 128u, 128u, 64u, 3u, 8u, 2u, 1, 0) != 0) {
                fprintf(stderr, "FAIL: Gate 7 scar_promote_and_grow_v9 failed!\n");
                unlink(g7_lean_path);
                return 41;
            }

            ScarMetalEngine *m_g7_lean = nullptr, *m_g7_t3d = nullptr, *m_g7_tno3d = nullptr;
            ScarCpuEngine   *c_g7_tno3d = nullptr;
            if (scar_metal_engine_load_zero_copy(g7_lean_path,    nullptr, &m_g7_lean)  != 0 ||
                scar_metal_engine_load_zero_copy(g7_tit3d_path,   nullptr, &m_g7_t3d)   != 0 ||
                scar_metal_engine_load_zero_copy(g7_titno3d_path, nullptr, &m_g7_tno3d) != 0 ||
                scar_cpu_engine_load_mmap(g7_titno3d_path,        nullptr, &c_g7_tno3d) != 0) {
                fprintf(stderr, "FAIL: Gate 7 Metal/CPU load on promoted Titan (including --enable-3d 0) failed!\n");
                return 42;
            }
            scar_cpu_engine_free(c_g7_tno3d);

            int zc_a = scar_metal_is_zero_copy_verified(m_g7_lean);
            int zc_b = scar_metal_is_zero_copy_verified(m_g7_t3d);
            int zc_c = scar_metal_is_zero_copy_verified(m_g7_tno3d);

            const uint32_t Tg7 = 96u;
            std::vector<uint8_t> seq_g7(2u * Tg7);
            for (size_t i = 0; i < seq_g7.size(); ++i) {
                seq_g7[i] = static_cast<uint8_t>(natural_phrase[(i + 13u) % phrase_len]);
            }

            ScarBusStateO1 st_ml = {}, st_mt3 = {}, st_mt0 = {};
            if (scar_metal_bus_state_init(m_g7_lean,  2u, &st_ml)  != 0 ||
                scar_metal_bus_state_init(m_g7_t3d,   2u, &st_mt3) != 0 ||
                scar_metal_bus_state_init(m_g7_tno3d, 2u, &st_mt0) != 0) {
                fprintf(stderr, "FAIL: Gate 7 Metal bus_state_init failed!\n");
                scar_metal_bus_state_free(&st_ml);
                scar_metal_bus_state_free(&st_mt3);
                scar_metal_bus_state_free(&st_mt0);
                scar_metal_engine_free(m_g7_lean);
                scar_metal_engine_free(m_g7_t3d);
                scar_metal_engine_free(m_g7_tno3d);
                unlink(g7_lean_path);
                unlink(g7_tit3d_path);
                unlink(g7_titno3d_path);
                return free_outer_and_return(42);
            }
            const size_t base_mt3_bytes = st_mt3.total_allocated_bytes;

            std::vector<float> log_ml(2u * Tg7 * 256u), log_mt3(2u * Tg7 * 256u), log_mt0(2u * Tg7 * 256u);
            std::vector<float> prb_ml(2u * Tg7 * 256u), prb_mt3(2u * Tg7 * 256u), prb_mt0(2u * Tg7 * 256u);
            std::vector<uint8_t> act_ml(2u * Tg7), act_mt3(2u * Tg7), act_mt0(2u * Tg7);
            uint32_t np_ml = 0u, np_mt3 = 0u, np_mt0 = 0u;

            int rc_g7_ml  = scar_metal_forward_sequence(m_g7_lean,  &st_ml,  seq_g7.data(), 2u, Tg7, log_ml.data(),  prb_ml.data(),  act_ml.data(),  &np_ml);
            int rc_g7_mt3 = scar_metal_forward_sequence(m_g7_t3d,   &st_mt3, seq_g7.data(), 2u, Tg7, log_mt3.data(), prb_mt3.data(), act_mt3.data(), &np_mt3);
            int rc_g7_mt0 = scar_metal_forward_sequence(m_g7_tno3d, &st_mt0, seq_g7.data(), 2u, Tg7, log_mt0.data(), prb_mt0.data(), act_mt0.data(), &np_mt0);

            double cos_7ax_3d   = scar_test_cos_strict_f64(log_ml.data(), log_mt3.data(), log_ml.size());
            double cos_7ax_no3d = scar_test_cos_strict_f64(log_ml.data(), log_mt0.data(), log_ml.size());
            uint32_t match_7ax = 0u;
            for (size_t i = 0; i < act_ml.size(); ++i) {
                if (act_ml[i] == act_mt3[i] && act_ml[i] == act_mt0[i]) ++match_7ax;
            }

            /* Verify SCache O(1) delta_bytes == 0 on T=1024 for the 7-axis grown Titan Metal engine */
            std::vector<uint8_t> seq_1k(2u * 1024u);
            for (size_t i = 0; i < seq_1k.size(); ++i) seq_1k[i] = static_cast<uint8_t>(natural_phrase[i % phrase_len]);
            std::vector<float> log_1k(2u * 1024u * 256u), prb_1k(2u * 1024u * 256u);
            std::vector<uint8_t> act_1k(2u * 1024u);
            uint32_t np_1k = 0u;
            int rc_g7_1k = scar_metal_forward_sequence(m_g7_t3d, &st_mt3, seq_1k.data(), 2u, 1024u, log_1k.data(), prb_1k.data(), act_1k.data(), &np_1k);
            size_t g7_delta_b = st_mt3.total_allocated_bytes - base_mt3_bytes;

            /* Verify optional 3D behavior on grown Titan: 3D=1 succeeds, 3D=0 cleanly returns -1 */
            std::vector<float> zw128(128, 0.0f), xyz_g7(96 * 3, 0.0f);
            zw128[0] = 1.0f;
            int rc_3d_on  = scar_metal_point_flow_3d_infer(m_g7_t3d,   zw128.data(), 96u, 6u, xyz_g7.data());
            int rc_3d_off = scar_metal_point_flow_3d_infer(m_g7_tno3d, zw128.data(), 96u, 6u, xyz_g7.data());

            printf("[Gate 7] 7-Axis Zero-Shock Promotion on Metal (d=64->128, M=1->3, E=2->8, K=2->2, bytesNoCopy=%d/%d/%d): cos_3d=%.7f | cos_no3d=%.7f | act=%u/%zu | SCache_dB=%zu | 3D(on=%d,off=%d)\n",
                   zc_a, zc_b, zc_c, cos_7ax_3d, cos_7ax_no3d, match_7ax, act_ml.size(), g7_delta_b, rc_3d_on, rc_3d_off);

            scar_metal_bus_state_free(&st_ml);
            scar_metal_bus_state_free(&st_mt3);
            scar_metal_bus_state_free(&st_mt0);
            scar_metal_engine_free(m_g7_lean);
            scar_metal_engine_free(m_g7_t3d);
            scar_metal_engine_free(m_g7_tno3d);
            unlink(g7_lean_path);
            unlink(g7_tit3d_path);
            unlink(g7_titno3d_path);
            if (rc_g7_ml != 0 || rc_g7_mt3 != 0 || rc_g7_mt0 != 0 || rc_g7_1k != 0) {
                fprintf(stderr, "FAIL: Gate 7 Metal forward_sequence failed (rc=%d/%d/%d/%d)!\n",
                        rc_g7_ml, rc_g7_mt3, rc_g7_mt0, rc_g7_1k);
                return free_outer_and_return(43);
            }

            if (zc_a != 1 || zc_b != 1 || zc_c != 1 ||
                cos_7ax_3d <= 0.999999 || cos_7ax_no3d <= 0.999999 ||
                match_7ax != act_ml.size() || g7_delta_b != 0ULL ||
                rc_3d_on != 0 || !scar_test_all_finite_f32(xyz_g7.data(), xyz_g7.size()) || rc_3d_off >= 0) {
                fprintf(stderr, "FAIL: Gate 7 7-Axis Zero-Shock Promotion on Metal failed!\n");
                return 43;
            }
        }

        /* ====================================================================
         * GATE 8 (BUG-14): r_tot = 24 > 16 Multi-Tile Lie-Trotter Schur-Strang Parity
         * ==================================================================== */
        {
            ScopedTempFile g8_f("g8_r24", ".sfield.scar");
            ScarEngineConfig cfg14;
            scar_default_config(&cfg14, 128u);
            cfg14.num_cycles      = 2u;
            cfg14.base_rank       = 16u;
            cfg14.scar_rank       = 8u;
            cfg14.num_mos_experts = 8u;
            cfg14.mos_top_k       = 2u;
            cfg14.mos_rank        = 4u; /* r_tot = 16 + 2 * 4 = 24 == SCAR_CAYLEY_R_TILE_MAX (exact undivided Cayley!) */

            if (scar_build_crystal_model_v9(g8_f.path, &cfg14,
                                            reinterpret_cast<const uint8_t*>(seed_corpus), strlen(seed_corpus)) != 0) {
                fprintf(stderr, "FAIL: Gate 8 scar_build_crystal_model_v9 failed!\n");
                scar_metal_engine_free(m_eng); scar_cpu_engine_free(c_eng);
                unlink(sfield_path); unlink(uscar_path);
                return 44;
            }
            {
                ScarMmapView mv14 = {nullptr, 0, -1, 0};
                if (scar_mmap_open(g8_f.path, 1, &mv14) != 0) {
                    scar_metal_engine_free(m_eng); scar_cpu_engine_free(c_eng);
                    unlink(sfield_path); unlink(uscar_path);
                    return 44;
                }
                uint8_t* b14 = static_cast<uint8_t*>(mv14.base_ptr);
                ScarFieldHeaderV9 h14;
                memcpy(&h14, b14, sizeof(h14));
                ScarTensorDescV9* ds14 = reinterpret_cast<ScarTensorDescV9*>(b14 + h14.desc_offset);
                for (uint32_t i = 0u; i < h14.num_descriptors; ++i) {
                    for (uint32_t m = 0u; m < h14.num_cycles; ++m) {
                        if (ds14[i].layer_id == SCAR_LID_FLOW_F_MOS_KG(m) ||
                            ds14[i].layer_id == SCAR_LID_FLOW_W_MOS_KG(m)) {
                            float* kg = reinterpret_cast<float*>(b14 + ds14[i].byte_offset);
                            for (uint32_t e = 0u; e < h14.num_mos_experts; ++e) kg[e] = -0.25f;
                        }
                    }
                }
                scar_test_reseal_v9_crcs(b14, mv14.byte_len);
                scar_mmap_close(&mv14);
            }

            ScarCpuEngine*   c14 = nullptr;
            ScarMetalEngine* m14 = nullptr;
            if (scar_cpu_engine_load_mmap(g8_f.path, nullptr, &c14) != 0 ||
                scar_metal_engine_load_zero_copy(g8_f.path, nullptr, &m14) != 0) {
                fprintf(stderr, "FAIL: Gate 8 load r_tot=24 engine failed!\n");
                if (c14) scar_cpu_engine_free(c14);
                if (m14) scar_metal_engine_free(m14);
                scar_metal_engine_free(m_eng); scar_cpu_engine_free(c_eng);
                unlink(sfield_path); unlink(uscar_path);
                return 44;
            }
            const uint32_t B14 = 2u, T14 = 64u;
            std::vector<uint8_t> seq14;
            fill_nonsingular_seq(seq14, B14, T14, 14ULL);
            ScarBusStateO1 cst14 = {}, mst14 = {};
            scar_cpu_bus_state_init(c14, B14, &cst14);
            scar_metal_bus_state_init(m14, B14, &mst14);
            std::vector<float> cl14((size_t)B14 * T14 * 256u), ml14((size_t)B14 * T14 * 256u);
            std::vector<float> cp14((size_t)B14 * T14 * 256u), mp14((size_t)B14 * T14 * 256u);
            std::vector<uint8_t> ca14((size_t)B14 * T14), ma14((size_t)B14 * T14);
            uint32_t np_c14 = 0u, np_m14 = 0u;

            int rc_c14 = scar_cpu_forward_sequence(c14, &cst14, seq14.data(), B14, T14, cl14.data(), cp14.data(), ca14.data(), &np_c14);
            int rc_m14 = scar_metal_forward_sequence(m14, &mst14, seq14.data(), B14, T14, ml14.data(), mp14.data(), ma14.data(), &np_m14);
            double cos_ns14 = cosine_similarity_ns_f32(cl14.data(), ml14.data(), B14, T14, 256u);
            uint32_t act14 = 0u;
            for (size_t i = 0u; i < ca14.size(); ++i) if (ca14[i] == ma14[i]) ++act14;
            printf("[Gate 8] BUG-14 r_tot=24 (>16) Multi-Tile Schur-Strang: rc=(%d,%d) | cos_ns=%.7f | pulses=%u/%u | act=%u/%zu\n",
                   rc_c14, rc_m14, cos_ns14, np_m14, np_c14, act14, ca14.size());

            scar_cpu_bus_state_free(&cst14);
            scar_metal_bus_state_free(&mst14);
            scar_cpu_engine_free(c14);
            scar_metal_engine_free(m14);

            if (rc_c14 != 0 || rc_m14 != 0 || !scar_test_all_finite_f32(ml14.data(), ml14.size()) ||
                cos_ns14 <= 0.99999 || np_m14 != np_c14 || act14 != ca14.size()) {
                fprintf(stderr, "FAIL: Gate 8 r_tot=24 multi-tile Schur-Strang parity failed!\n");
                scar_metal_engine_free(m_eng); scar_cpu_engine_free(c_eng);
                unlink(sfield_path); unlink(uscar_path);
                return 44;
            }
        }

        /* ====================================================================
         * GATE 9 (BUG-18): Unaligned r_s in {5, 13, 261} Ternary Stride (r_s+3)>>2 + 0xAA Poison
         * ==================================================================== */
        {
            const uint32_t kRanks[3] = {5u, 13u, 261u};
            for (int ri = 0; ri < 3; ++ri) {
                uint32_t rs = kRanks[ri];
                uint32_t rs_ceil = (rs + 3u) & ~3u;
                ScopedTempFile g9_f("g9_rs", ".sfield.scar");

                ScarEngineConfig rcfg;
                scar_lean_default_config(&rcfg, 128u);
                rcfg.scar_rank = rs_ceil;
                if (scar_build_crystal_model_v9(g9_f.path, &rcfg,
                                                reinterpret_cast<const uint8_t*>(seed_corpus), strlen(seed_corpus)) != 0) {
                    fprintf(stderr, "FAIL: Gate 9 build rs_ceil=%u failed!\n", rs_ceil);
                    scar_metal_engine_free(m_eng); scar_cpu_engine_free(c_eng);
                    unlink(sfield_path); unlink(uscar_path);
                    return 45;
                }

                {
                    ScarMmapView mv9 = {nullptr, 0, -1, 0};
                    if (scar_mmap_open(g9_f.path, 1, &mv9) != 0) {
                        scar_metal_engine_free(m_eng); scar_cpu_engine_free(c_eng);
                        unlink(sfield_path); unlink(uscar_path);
                        return 45;
                    }
                    uint8_t* b9 = static_cast<uint8_t*>(mv9.base_ptr);
                    ScarFieldHeaderV9 h9;
                    memcpy(&h9, b9, sizeof(h9));
                    h9.scar_rank = static_cast<uint16_t>(rs);
                    memcpy(b9, &h9, sizeof(h9));
                    ScarTensorDescV9* ds9 = reinterpret_cast<ScarTensorDescV9*>(b9 + h9.desc_offset);

                    const uint16_t e8_lids[3] = {(uint16_t)SCAR_LID_BUS_QKV_E8, (uint16_t)SCAR_LID_FLOW_F_E8(0), (uint16_t)SCAR_LID_FLOW_W_E8(0)};
                    const uint16_t ta_lids[3] = {(uint16_t)SCAR_LID_BUS_QKV_TERN_A, (uint16_t)SCAR_LID_FLOW_F_TA(0), (uint16_t)SCAR_LID_FLOW_W_TA(0)};
                    const uint16_t tb_lids[3] = {(uint16_t)SCAR_LID_BUS_QKV_TERN_B, (uint16_t)SCAR_LID_FLOW_F_TB(0), (uint16_t)SCAR_LID_FLOW_W_TB(0)};

                    uint32_t tb_stride = scar_ternary_row_bytes(rs);
                    uint32_t tb_ceil_stride = scar_ternary_row_bytes(rs_ceil);
                    uint8_t keep_mask = scar_ternary_tail_mask(rs);
                    uint8_t poison_bits = static_cast<uint8_t>(0xAAu & (~keep_mask));

                    for (int k = 0; k < 3; ++k) {
                        ScarTensorDescV9* de = scar_sfield_v9_find_mut_desc(ds9, h9.num_descriptors, e8_lids[k]);
                        ScarTensorDescV9* da = scar_sfield_v9_find_mut_desc(ds9, h9.num_descriptors, ta_lids[k]);
                        ScarTensorDescV9* db = scar_sfield_v9_find_mut_desc(ds9, h9.num_descriptors, tb_lids[k]);
                        if (!de || !da || !db) {
                            scar_mmap_close(&mv9);
                            scar_metal_engine_free(m_eng); scar_cpu_engine_free(c_eng);
                            unlink(sfield_path); unlink(uscar_path);
                            return 45;
                        }
                        de->rank = rs;
                        de->gamma_scar = 0.35f;
                        da->rows = rs;
                        da->rank = rs;
                        da->byte_len = scar_op_ta_bytes(rs, de->cols);

                        uint8_t* tb_ptr = b9 + db->byte_offset;
                        for (uint32_t r = 0u; r < de->rows; ++r) {
                            if (r > 0u && tb_stride != tb_ceil_stride) {
                                memmove(tb_ptr + (size_t)r * tb_stride, tb_ptr + (size_t)r * tb_ceil_stride, tb_stride);
                            }
                            uint8_t& last_b = tb_ptr[(size_t)r * tb_stride + (tb_stride - 1u)];
                            /* Ensure non-zero active + poisoned trailing 2-bit lanes (-1 = 0b10 -> 0xAA) */
                            last_b = static_cast<uint8_t>((last_b & keep_mask) | poison_bits);
                        }
                        db->cols = rs;
                        db->rank = rs;
                        db->byte_len = scar_op_tb_bytes(de->rows, rs);
                    }
                    scar_test_reseal_v9_crcs(b9, mv9.byte_len);
                    scar_mmap_close(&mv9);
                }

                /* ADV-03: non-zero unused tail bits (0xAA poison) MUST be rejected fail-closed by both CPU & Metal */
                {
                    ScarCpuEngine*   c9_bad = nullptr;
                    ScarMetalEngine* m9_bad = nullptr;
                    int rc_cb = scar_cpu_engine_load_mmap(g9_f.path, nullptr, &c9_bad);
                    int rc_mb = scar_metal_engine_load_zero_copy(g9_f.path, nullptr, &m9_bad);
                    if (c9_bad) scar_cpu_engine_free(c9_bad);
                    if (m9_bad) scar_metal_engine_free(m9_bad);
                    if (rc_cb == 0 || rc_mb == 0) {
                        fprintf(stderr, "FAIL: Gate 9 ADV-03 accepted 0xAA tail-poisoned r_s=%u (rc_c=%d, rc_m=%d)!\n",
                                rs, rc_cb, rc_mb);
                        scar_metal_engine_free(m_eng); scar_cpu_engine_free(c_eng);
                        unlink(sfield_path); unlink(uscar_path);
                        return 45;
                    }
                }

                /* Canonicalize unused trailing 2-bit slots to 0 (keeping active slots non-zero) and verify CPU/Metal parity */
                {
                    ScarMmapView mv9 = {nullptr, 0, -1, 0};
                    if (scar_mmap_open(g9_f.path, 1, &mv9) != 0) {
                        scar_metal_engine_free(m_eng); scar_cpu_engine_free(c_eng);
                        unlink(sfield_path); unlink(uscar_path);
                        return 45;
                    }
                    uint8_t* b9 = static_cast<uint8_t*>(mv9.base_ptr);
                    ScarFieldHeaderV9 h9;
                    memcpy(&h9, b9, sizeof(h9));
                    ScarTensorDescV9* ds9 = reinterpret_cast<ScarTensorDescV9*>(b9 + h9.desc_offset);
                    const uint16_t tb_lids[3] = {(uint16_t)SCAR_LID_BUS_QKV_TERN_B, (uint16_t)SCAR_LID_FLOW_F_TB(0), (uint16_t)SCAR_LID_FLOW_W_TB(0)};
                    uint32_t tb_stride = scar_ternary_row_bytes(rs);
                    uint8_t keep_mask = scar_ternary_tail_mask(rs);
                    for (int k = 0; k < 3; ++k) {
                        ScarTensorDescV9* db = scar_sfield_v9_find_mut_desc(ds9, h9.num_descriptors, tb_lids[k]);
                        if (!db) {
                            scar_mmap_close(&mv9);
                            scar_metal_engine_free(m_eng); scar_cpu_engine_free(c_eng);
                            unlink(sfield_path); unlink(uscar_path);
                            return 45;
                        }
                        uint8_t* tb_ptr = b9 + db->byte_offset;
                        for (uint32_t r = 0u; r < db->rows; ++r) {
                            uint8_t& last_b = tb_ptr[(size_t)r * tb_stride + (tb_stride - 1u)];
                            last_b = static_cast<uint8_t>(last_b & keep_mask);
                            if (last_b == 0u) last_b = 0x02u; /* Active slot 0 = -1, unused upper bits strictly 0 */
                        }
                    }
                    scar_test_reseal_v9_crcs(b9, mv9.byte_len);
                    scar_mmap_close(&mv9);
                }

                ScarCpuEngine*   c9 = nullptr;
                ScarMetalEngine* m9 = nullptr;
                int rc_c9 = scar_cpu_engine_load_mmap(g9_f.path, nullptr, &c9);
                int rc_m9 = scar_metal_engine_load_zero_copy(g9_f.path, nullptr, &m9);
                int zc9   = (m9 != nullptr) ? scar_metal_is_zero_copy_verified(m9) : 0;
                if (rc_c9 != 0 || rc_m9 != 0 || zc9 != 1) {
                    fprintf(stderr, "FAIL: Gate 9 load r_s=%u failed (rc_c=%d, rc_m=%d, zc=%d)!\n", rs, rc_c9, rc_m9, zc9);
                    if (c9) scar_cpu_engine_free(c9);
                    if (m9) scar_metal_engine_free(m9);
                    scar_metal_engine_free(m_eng); scar_cpu_engine_free(c_eng);
                    unlink(sfield_path); unlink(uscar_path);
                    return 45;
                }

                ScarBusStateO1 cst9 = {}, mst9 = {};
                scar_cpu_bus_state_init(c9, 2u, &cst9);
                scar_metal_bus_state_init(m9, 2u, &mst9);
                std::vector<uint8_t> seq9;
                fill_nonsingular_seq(seq9, 2u, 64u, 180ULL + rs);
                std::vector<float> cl9(2u * 64u * 256u), ml9(2u * 64u * 256u);
                std::vector<float> cp9(2u * 64u * 256u), mp9(2u * 64u * 256u);
                std::vector<uint8_t> ca9(2u * 64u), ma9(2u * 64u);
                uint32_t np_c9 = 0u, np_m9 = 0u;

                int fc9 = scar_cpu_forward_sequence(c9, &cst9, seq9.data(), 2u, 64u, cl9.data(), cp9.data(), ca9.data(), &np_c9);
                int fm9 = scar_metal_forward_sequence(m9, &mst9, seq9.data(), 2u, 64u, ml9.data(), mp9.data(), ma9.data(), &np_m9);
                double cos9 = scar_test_cos_strict_f64(cl9.data(), ml9.data(), cl9.size());
                uint32_t act9 = 0u;
                for (size_t i = 0u; i < ca9.size(); ++i) if (ca9[i] == ma9[i]) ++act9;

                printf("[Gate 9] BUG-18/ADV-03 r_s=%3u (tb_stride=%2u, 0xAA tail-poison rejected + canonical parity): rc=(%d,%d) | cos=%.7f | pulses=%u/%u | act=%u/%zu\n",
                       rs, scar_ternary_row_bytes(rs), fc9, fm9, cos9, np_m9, np_c9, act9, ca9.size());

                scar_cpu_bus_state_free(&cst9);
                scar_metal_bus_state_free(&mst9);
                scar_cpu_engine_free(c9);
                scar_metal_engine_free(m9);

                if (fc9 != 0 || fm9 != 0 || !scar_test_all_finite_f32(ml9.data(), ml9.size()) ||
                    cos9 <= 0.999999 || np_m9 != np_c9 || act9 != ca9.size()) {
                    fprintf(stderr, "FAIL: Gate 9 BUG-18 r_s=%u parity failed!\n", rs);
                    scar_metal_engine_free(m_eng); scar_cpu_engine_free(c_eng);
                    unlink(sfield_path); unlink(uscar_path);
                    return 45;
                }
            }
        }

        /* ====================================================================
         * GATE 10 (BUG-19): SCAR_LID_GOLDEN_U_LANG Custom Exec Caps (Lean + Titan) & Legacy Fallback
         * ==================================================================== */
        {
            /* 10A: Lean custom caps */
            ScopedTempFile g10a_f("g10a_lean", ".sfield.scar");
            ScarEngineConfig lcfg;
            scar_lean_default_config(&lcfg, 64u);
            lcfg.f2_max_patch_bytes = 4u;
            lcfg.f2_coalesce_theta  = 0.99f;
            lcfg.wy_chunk_size      = 32u;
            lcfg.s1_g0_theta        = 0.25f;
            lcfg.s2_surprise_theta  = 0.55f;
            const char* seed_a = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
            if (scar_build_crystal_model_v9(g10a_f.path, &lcfg,
                                            reinterpret_cast<const uint8_t*>(seed_a), strlen(seed_a)) != 0) {
                scar_metal_engine_free(m_eng); scar_cpu_engine_free(c_eng);
                unlink(sfield_path); unlink(uscar_path);
                return 46;
            }
            {
                ScarMmapView mv10 = {nullptr, 0, -1, 0};
                scar_mmap_open(g10a_f.path, 0, &mv10);
                const uint8_t* b10 = static_cast<const uint8_t*>(mv10.base_ptr);
                const ScarFieldHeaderV9* h10 = reinterpret_cast<const ScarFieldHeaderV9*>(b10);
                const ScarTensorDescV9* ds10 = reinterpret_cast<const ScarTensorDescV9*>(b10 + h10->desc_offset);
                bool found_gu = false;
                for (uint32_t i = 0u; i < h10->num_descriptors; ++i) {
                    if (ds10[i].layer_id == SCAR_LID_GOLDEN_U_LANG) {
                        found_gu = (ds10[i].rank == scar_pack_golden_exec_caps(4u, 32u) &&
                                    fabsf(ds10[i].tau_base - 0.25f) < 1e-6f &&
                                    fabsf(ds10[i].gamma_scar - 0.55f) < 1e-6f);
                        break;
                    }
                }
                scar_mmap_close(&mv10);
                if (!found_gu) {
                    fprintf(stderr, "FAIL: Gate 10A GOLDEN_U_LANG descriptor caps mismatch!\n");
                    scar_metal_engine_free(m_eng); scar_cpu_engine_free(c_eng);
                    unlink(sfield_path); unlink(uscar_path);
                    return 46;
                }
            }
            ScarCpuEngine*   c10a = nullptr;
            ScarMetalEngine* m10a = nullptr;
            scar_cpu_engine_load_mmap(g10a_f.path, nullptr, &c10a);
            scar_metal_engine_load_zero_copy(g10a_f.path, nullptr, &m10a);
            ScarBusStateO1 cst10a = {}, mst10a = {};
            scar_cpu_bus_state_init(c10a, 1u, &cst10a);
            scar_metal_bus_state_init(m10a, 1u, &mst10a);

            std::vector<uint8_t> seq10a(128u);
            for (uint32_t t = 0u; t < 64u; ++t) seq10a[t] = static_cast<uint8_t>('a');
            std::vector<uint8_t> tail10;
            fill_nonsingular_seq(tail10, 1u, 64u, 101ULL);
            memcpy(seq10a.data() + 64u, tail10.data(), 64u);

            std::vector<float> cl10a(128u * 256u), ml10a(128u * 256u);
            std::vector<uint8_t> ca10a(128u), ma10a(128u);
            uint32_t np_c10a = 0u, np_m10a = 0u;
            int r_c10a = scar_cpu_forward_sequence(c10a, &cst10a, seq10a.data(), 1u, 128u, cl10a.data(), nullptr, ca10a.data(), &np_c10a);
            int r_m10a = scar_metal_forward_sequence(m10a, &mst10a, seq10a.data(), 1u, 128u, ml10a.data(), nullptr, ma10a.data(), &np_m10a);
            double cos10a = scar_test_cos_strict_f64(cl10a.data(), ml10a.data(), cl10a.size());
            uint32_t act10a = 0u;
            for (uint32_t i = 0u; i < 128u; ++i) if (ca10a[i] == ma10a[i]) ++act10a;
            scar_cpu_bus_state_free(&cst10a); scar_metal_bus_state_free(&mst10a);
            scar_cpu_engine_free(c10a); scar_metal_engine_free(m10a);
            if (r_c10a != 0 || r_m10a != 0 || np_m10a != np_c10a || np_m10a >= 128u || cos10a <= 0.999999 || act10a != 128u) {
                fprintf(stderr, "FAIL: Gate 10A Lean custom exec caps failed (np=%u/%u, cos=%.7f, act=%u)!\n",
                        np_m10a, np_c10a, cos10a, act10a);
                scar_metal_engine_free(m_eng); scar_cpu_engine_free(c_eng);
                unlink(sfield_path); unlink(uscar_path);
                return 46;
            }

            /* 10B: Titan custom caps + 10C: Legacy zero-descriptor fallback */
            ScopedTempFile g10b_f("g10b_tit", ".sfield.scar");
            ScarEngineConfig tcfg10;
            scar_default_config(&tcfg10, 128u);
            tcfg10.num_cycles         = 2u;
            tcfg10.f2_max_patch_bytes = 4u;
            tcfg10.wy_chunk_size      = 32u;
            tcfg10.s1_g0_theta        = 0.15f;
            tcfg10.s2_surprise_theta  = 0.35f;
            if (scar_build_crystal_model_v9(g10b_f.path, &tcfg10,
                                            reinterpret_cast<const uint8_t*>(seed_corpus), strlen(seed_corpus)) != 0) {
                scar_metal_engine_free(m_eng); scar_cpu_engine_free(c_eng);
                unlink(sfield_path); unlink(uscar_path);
                return 46;
            }
            std::vector<uint8_t> seq10b(128u);
            const char* abcd = "abcd";
            for (uint32_t t = 0u; t < 64u; ++t) seq10b[t] = static_cast<uint8_t>(abcd[t & 3u]);
            memcpy(seq10b.data() + 64u, tail10.data(), 64u);

            ScarCpuEngine*   c10b = nullptr;
            ScarMetalEngine* m10b = nullptr;
            scar_cpu_engine_load_mmap(g10b_f.path, nullptr, &c10b);
            scar_metal_engine_load_zero_copy(g10b_f.path, nullptr, &m10b);
            ScarBusStateO1 cst10b = {}, mst10b = {};
            scar_cpu_bus_state_init(c10b, 1u, &cst10b);
            scar_metal_bus_state_init(m10b, 1u, &mst10b);
            std::vector<float> cl10b(128u * 256u), ml10b(128u * 256u);
            std::vector<uint8_t> ca10b(128u), ma10b(128u);
            uint32_t np_c10b = 0u, np_m10b = 0u;
            int r_c10b = scar_cpu_forward_sequence(c10b, &cst10b, seq10b.data(), 1u, 128u, cl10b.data(), nullptr, ca10b.data(), &np_c10b);
            int r_m10b = scar_metal_forward_sequence(m10b, &mst10b, seq10b.data(), 1u, 128u, ml10b.data(), nullptr, ma10b.data(), &np_m10b);
            double cos_ns10b = cosine_similarity_ns_f32(cl10b.data(), ml10b.data(), 1u, 128u, 256u);
            uint32_t act10b = 0u;
            for (uint32_t i = 0u; i < 128u; ++i) if (ca10b[i] == ma10b[i]) ++act10b;
            scar_cpu_bus_state_free(&cst10b); scar_metal_bus_state_free(&mst10b);
            scar_cpu_engine_free(c10b); scar_metal_engine_free(m10b);
            if (r_c10b != 0 || r_m10b != 0 || np_m10b != np_c10b || cos_ns10b <= 0.99999 || act10b != 128u) {
                fprintf(stderr, "FAIL: Gate 10B Titan custom exec caps failed!\n");
                scar_metal_engine_free(m_eng); scar_cpu_engine_free(c_eng);
                unlink(sfield_path); unlink(uscar_path);
                return 46;
            }

            /* 10C: Legacy zero-descriptor fallback */
            {
                ScarMmapView mvl = {nullptr, 0, -1, 0};
                scar_mmap_open(g10b_f.path, 1, &mvl);
                uint8_t* bl = static_cast<uint8_t*>(mvl.base_ptr);
                ScarFieldHeaderV9 hl;
                memcpy(&hl, bl, sizeof(hl));
                ScarTensorDescV9* dsl = reinterpret_cast<ScarTensorDescV9*>(bl + hl.desc_offset);
                for (uint32_t i = 0u; i < hl.num_descriptors; ++i) {
                    if (dsl[i].layer_id == SCAR_LID_GOLDEN_U_LANG) {
                        dsl[i].rank = 0u; dsl[i].tau_base = 0.0f; dsl[i].gamma_scar = 0.0f;
                    } else if (dsl[i].layer_id == SCAR_LID_VALUE_POLE) {
                        dsl[i].tau_base = 0.22f; dsl[i].gamma_scar = 0.52f;
                    }
                }
                scar_test_reseal_v9_crcs(bl, mvl.byte_len);
                scar_mmap_close(&mvl);
            }
            ScarCpuEngine*   c10c = nullptr;
            ScarMetalEngine* m10c = nullptr;
            int lc10c = scar_cpu_engine_load_mmap(g10b_f.path, nullptr, &c10c);
            int lm10c = scar_metal_engine_load_zero_copy(g10b_f.path, nullptr, &m10c);
            if (lc10c != 0 || lm10c != 0) {
                fprintf(stderr, "FAIL: Gate 10C legacy fallback load failed!\n");
                if (c10c) scar_cpu_engine_free(c10c);
                if (m10c) scar_metal_engine_free(m10c);
                scar_metal_engine_free(m_eng); scar_cpu_engine_free(c_eng);
                unlink(sfield_path); unlink(uscar_path);
                return 46;
            }
            ScarBusStateO1 cst10c = {}, mst10c = {};
            int rc_i10c_c = scar_cpu_bus_state_init(c10c, 1u, &cst10c);
            int rc_i10c_m = scar_metal_bus_state_init(m10c, 1u, &mst10c);
            std::vector<float> cl10c(128u * 256u), ml10c(128u * 256u);
            std::vector<uint8_t> ca10c(128u), ma10c(128u);
            uint32_t np_c10c = 0u, np_m10c = 0u;
            int rc_f10c_c = (rc_i10c_c == 0) ? scar_cpu_forward_sequence(c10c, &cst10c, seq10b.data(), 1u, 128u, cl10c.data(), nullptr, ca10c.data(), &np_c10c) : -1;
            int rc_f10c_m = (rc_i10c_m == 0) ? scar_metal_forward_sequence(m10c, &mst10c, seq10b.data(), 1u, 128u, ml10c.data(), nullptr, ma10c.data(), &np_m10c) : -1;
            double cos_ns10c = cosine_similarity_ns_f32(cl10c.data(), ml10c.data(), 1u, 128u, 256u);
            uint32_t act10c = 0u;
            for (uint32_t i = 0u; i < 128u; ++i) if (ca10c[i] == ma10c[i]) ++act10c;
            scar_cpu_bus_state_free(&cst10c); scar_metal_bus_state_free(&mst10c);
            scar_cpu_engine_free(c10c); scar_metal_engine_free(m10c);
            printf("[Gate 10] BUG-19 GOLDEN_U_LANG Caps: Lean(cos=%.7f, p=%u) | Titan(cos_ns=%.7f, p=%u) | Legacy(cos_ns=%.7f, p=%u)\n",
                   cos10a, np_m10a, cos_ns10b, np_m10b, cos_ns10c, np_m10c);
            if (rc_i10c_c != 0 || rc_i10c_m != 0 || rc_f10c_c != 0 || rc_f10c_m != 0 ||
                np_m10c != np_c10c || act10c != 128u || !scar_isfinite_f64(cos_ns10c) || cos_ns10c <= 0.99999) {
                fprintf(stderr, "FAIL: Gate 10C legacy fallback parity failed!\n");
                scar_metal_engine_free(m_eng); scar_cpu_engine_free(c_eng);
                unlink(sfield_path); unlink(uscar_path);
                return 46;
            }
        }

        /* ====================================================================
         * GATE 11 (BUG-30): slots_per_bkt = 64 (>32 m_tile) + V = 1024 & V = 2560 (>2048 fallback)
         * ==================================================================== */
        {
            /* 11A: slots_per_bkt = 64 > 32 */
            ScopedTempFile g11a_f("g11a_dw64", ".sfield.scar");
            ScarEngineConfig cfg11a;
            scar_default_config(&cfg11a, 128u);
            cfg11a.num_cycles        = 1u;
            cfg11a.biorth_slots      = 256u;
            cfg11a.biorth_buckets    = 4u; /* 64 slots/bucket > 32! */
            cfg11a.s2_surprise_theta = 0.05f;
            cfg11a.s1_g0_theta       = 0.02f;
            if (scar_build_crystal_model_v9(g11a_f.path, &cfg11a,
                                            reinterpret_cast<const uint8_t*>(seed_corpus), strlen(seed_corpus)) != 0) {
                scar_metal_engine_free(m_eng); scar_cpu_engine_free(c_eng);
                unlink(sfield_path); unlink(uscar_path);
                return 47;
            }
            ScarCpuEngine*   c11a = nullptr;
            ScarMetalEngine* m11a = nullptr;
            int rc_c11a = scar_cpu_engine_load_mmap(g11a_f.path, nullptr, &c11a);
            int rc_m11a = scar_metal_engine_load_zero_copy(g11a_f.path, nullptr, &m11a);
            if (rc_c11a != 0 || rc_m11a != 0) {
                if (c11a) scar_cpu_engine_free(c11a);
                if (m11a) scar_metal_engine_free(m11a);
                scar_metal_engine_free(m_eng); scar_cpu_engine_free(c_eng);
                unlink(sfield_path); unlink(uscar_path);
                return 47;
            }
            ScarBusStateO1 cst11a = {}, mst11a = {};
            scar_cpu_bus_state_init(c11a, 1u, &cst11a);
            scar_metal_bus_state_init(m11a, 1u, &mst11a);
            const uint32_t T11a = 220u;
            std::vector<uint8_t> seq11a;
            fill_nonsingular_seq(seq11a, 1u, T11a, 111ULL);
            std::vector<float> cl11a(T11a * 256u), ml11a(T11a * 256u);
            std::vector<float> cp11a(T11a * 256u), mp11a(T11a * 256u);
            std::vector<uint8_t> ca11a(T11a), ma11a(T11a);
            uint32_t np_c11a = 0u, np_m11a = 0u;
            rc_c11a = scar_cpu_forward_sequence(c11a, &cst11a, seq11a.data(), 1u, T11a, cl11a.data(), cp11a.data(), ca11a.data(), &np_c11a);
            rc_m11a = scar_metal_forward_sequence(m11a, &mst11a, seq11a.data(), 1u, T11a, ml11a.data(), mp11a.data(), ma11a.data(), &np_m11a);
            double cos11a = cosine_similarity_ns_f32(cl11a.data(), ml11a.data(), 1u, T11a, 256u);
            uint32_t act11a = 0u;
            for (uint32_t i = 0u; i < T11a; ++i) if (ca11a[i] == ma11a[i]) ++act11a;
            scar_cpu_bus_state_free(&cst11a); scar_metal_bus_state_free(&mst11a);
            scar_cpu_engine_free(c11a); scar_metal_engine_free(m11a);
            if (rc_c11a != 0 || rc_m11a != 0 || !scar_test_all_finite_f32(ml11a.data(), ml11a.size()) ||
                np_m11a != np_c11a || cos11a <= 0.99999 || act11a != T11a) {
                fprintf(stderr, "FAIL: Gate 11A slots_per_bkt=64 parity failed (cos_ns=%.7f, act=%u/%u)!\n",
                        cos11a, act11a, T11a);
                scar_metal_engine_free(m_eng); scar_cpu_engine_free(c_eng);
                unlink(sfield_path); unlink(uscar_path);
                return 47;
            }

            /* 11B: Arbitrary V = 1024 (>512) & V = 2560 (>2048 fallback) */
            const uint32_t kVocabs[2] = {1024u, 2560u};
            for (int vi = 0; vi < 2; ++vi) {
                uint32_t Vv = kVocabs[vi];
                ScopedTempFile g11b_f("g11b_v", ".sfield.scar");
                ScarEngineConfig cfg11b;
                scar_default_config(&cfg11b, 128u);
                cfg11b.vocab_size  = Vv;
                cfg11b.num_cycles  = 1u;
                cfg11b.s1_g0_theta = 0.18f;
                if (scar_build_crystal_model_v9(g11b_f.path, &cfg11b,
                                                reinterpret_cast<const uint8_t*>(seed_corpus), strlen(seed_corpus)) != 0) {
                    scar_metal_engine_free(m_eng); scar_cpu_engine_free(c_eng);
                    unlink(sfield_path); unlink(uscar_path);
                    return 47;
                }
                ScarCpuEngine*   c11b = nullptr;
                ScarMetalEngine* m11b = nullptr;
                int rc_c11b = scar_cpu_engine_load_mmap(g11b_f.path, nullptr, &c11b);
                int rc_m11b = scar_metal_engine_load_zero_copy(g11b_f.path, nullptr, &m11b);
                if (rc_c11b != 0 || rc_m11b != 0) {
                    if (c11b) scar_cpu_engine_free(c11b);
                    if (m11b) scar_metal_engine_free(m11b);
                    scar_metal_engine_free(m_eng); scar_cpu_engine_free(c_eng);
                    unlink(sfield_path); unlink(uscar_path);
                    return 47;
                }
                const uint32_t B11b = 2u, T11b = 96u;
                ScarBusStateO1 cst11b = {}, mst11b = {};
                scar_cpu_bus_state_init(c11b, B11b, &cst11b);
                scar_metal_bus_state_init(m11b, B11b, &mst11b);
                std::vector<uint8_t> seq11b;
                fill_nonsingular_seq(seq11b, B11b, T11b, 200ULL + Vv);
                std::vector<float> cl11b((size_t)B11b * T11b * Vv), ml11b((size_t)B11b * T11b * Vv);
                std::vector<float> cp11b((size_t)B11b * T11b * Vv), mp11b((size_t)B11b * T11b * Vv);
                std::vector<uint8_t> ca11b((size_t)B11b * T11b), ma11b((size_t)B11b * T11b);
                uint32_t np_c11b = 0u, np_m11b = 0u;
                rc_c11b = scar_cpu_forward_sequence(c11b, &cst11b, seq11b.data(), B11b, T11b, cl11b.data(), cp11b.data(), ca11b.data(), &np_c11b);
                rc_m11b = scar_metal_forward_sequence(m11b, &mst11b, seq11b.data(), B11b, T11b, ml11b.data(), mp11b.data(), ma11b.data(), &np_m11b);

                double cos11b = cosine_similarity_ns_f32(cl11b.data(), ml11b.data(), B11b, T11b, Vv);
                bool psum_ok = scar_test_all_finite_f32(ml11b.data(), ml11b.size()) && scar_test_all_finite_f32(mp11b.data(), mp11b.size());
                for (size_t bt = 0u; bt < (size_t)B11b * T11b && psum_ok; ++bt) {
                    double s = 0.0;
                    for (uint32_t v = 0u; v < Vv; ++v) s += (double)mp11b[bt * Vv + v];
                    if (fabs(s - 1.0) > 1e-4) psum_ok = false;
                }
                uint32_t act11b = 0u;
                for (size_t i = 0u; i < ca11b.size(); ++i) if (ca11b[i] == ma11b[i]) ++act11b;
                printf("[Gate 11] BUG-30 DualWheel64 (cos_ns=%.7f) & V=%4u: rc=(%d,%d) | cos_ns=%.7f | psum_ok=%d | act=%u/%zu\n",
                       cos11a, Vv, rc_c11b, rc_m11b, cos11b, psum_ok ? 1 : 0, act11b, ca11b.size());

                scar_cpu_bus_state_free(&cst11b); scar_metal_bus_state_free(&mst11b);
                scar_cpu_engine_free(c11b); scar_metal_engine_free(m11b);
                if (rc_c11b != 0 || rc_m11b != 0 || !psum_ok || np_m11b != np_c11b || cos11b <= 0.99999 || act11b != ca11b.size()) {
                    fprintf(stderr, "FAIL: Gate 11B V=%u parity failed!\n", Vv);
                    scar_metal_engine_free(m_eng); scar_cpu_engine_free(c_eng);
                    unlink(sfield_path); unlink(uscar_path);
                    return 47;
                }
            }
        }

        /* ====================================================================
         * GATE 12 (BUG-30 + Finding 3): 20 MOS_* -9 + 8 Finding 3 -9 + d_bus%G -8 Rejections
         * ==================================================================== */
        {
            auto fail_g12 = [&]() -> int {
                scar_metal_engine_free(m_eng);
                scar_cpu_engine_free(c_eng);
                unlink(sfield_path);
                unlink(uscar_path);
                return 48;
            };
            ScopedTempFile g12_base("g12_base", ".sfield.scar");
            ScarEngineConfig cfg12;
            scar_default_config(&cfg12, 128u);
            cfg12.num_cycles      = 1u;
            cfg12.num_mos_experts = 4u;
            cfg12.mos_top_k       = 2u;
            cfg12.mos_rank        = 4u;
            cfg12.enable_point_3d = 1u;
            if (scar_build_crystal_model_v9(g12_base.path, &cfg12,
                                            reinterpret_cast<const uint8_t*>(seed_corpus), strlen(seed_corpus)) != 0) {
                return fail_g12();
            }
            std::vector<uint8_t> base_img;
            {
                ScarMmapView bmv = {nullptr, 0, -1, 0};
                if (scar_mmap_open(g12_base.path, 0, &bmv) != 0) {
                    return fail_g12();
                }
                base_img.assign(static_cast<const uint8_t*>(bmv.base_ptr),
                                static_cast<const uint8_t*>(bmv.base_ptr) + bmv.byte_len);
                scar_mmap_close(&bmv);
            }

            auto test_mutated_rc = [&](std::vector<uint8_t> mut_img, int expected_rc, const char* label) -> bool {
                scar_test_reseal_v9_crcs(mut_img.data(), mut_img.size());
                ScopedTempFile mf("g12_mut", ".sfield.scar");
                FILE* fp = fopen(mf.path, "wb");
                if (!fp) return false;
                size_t wr = fwrite(mut_img.data(), 1u, mut_img.size(), fp);
                fclose(fp);
                if (wr != mut_img.size()) return false;
                ScarMetalEngine* bad_eng = nullptr;
                int rc = scar_metal_engine_load_zero_copy(mf.path, nullptr, &bad_eng);
                if (bad_eng != nullptr) scar_metal_engine_free(bad_eng);
                if (rc != expected_rc || bad_eng != nullptr) {
                    fprintf(stderr, "FAIL: Gate 12 [%s] got rc=%d (expected %d)\n", label, rc, expected_rc);
                    return false;
                }
                return true;
            };

            const uint16_t mos_lids[10] = {
                (uint16_t)SCAR_LID_FLOW_F_MOS_P(0), (uint16_t)SCAR_LID_FLOW_F_MOS_KG(0),
                (uint16_t)SCAR_LID_FLOW_F_MOS_U(0), (uint16_t)SCAR_LID_FLOW_F_MOS_A(0),
                (uint16_t)SCAR_LID_FLOW_F_MOS_B(0),
                (uint16_t)SCAR_LID_FLOW_W_MOS_P(0), (uint16_t)SCAR_LID_FLOW_W_MOS_KG(0),
                (uint16_t)SCAR_LID_FLOW_W_MOS_U(0), (uint16_t)SCAR_LID_FLOW_W_MOS_A(0),
                (uint16_t)SCAR_LID_FLOW_W_MOS_B(0)
            };
            int passed_checks = 0;
            for (int mi = 0; mi < 10; ++mi) {
                /* (a) Omit descriptor */
                {
                    std::vector<uint8_t> m_img = base_img;
                    ScarFieldHeaderV9 h;
                    memcpy(&h, m_img.data(), sizeof(h));
                    ScarTensorDescV9* ds = reinterpret_cast<ScarTensorDescV9*>(m_img.data() + h.desc_offset);
                    int found_idx = -1;
                    for (uint32_t i = 0u; i < h.num_descriptors; ++i) {
                        if (ds[i].layer_id == mos_lids[mi]) { found_idx = (int)i; break; }
                    }
                    if (found_idx < 0) return fail_g12();
                    for (uint32_t i = (uint32_t)found_idx; i + 1u < h.num_descriptors; ++i) ds[i] = ds[i + 1u];
                    memset(&ds[h.num_descriptors - 1u], 0, sizeof(ScarTensorDescV9));
                    h.num_descriptors -= 1u;
                    memcpy(m_img.data(), &h, sizeof(h));
                    if (!test_mutated_rc(std::move(m_img), -9, "MOS_omit")) {
                        return fail_g12();
                    }
                    ++passed_checks;
                }
                /* (b) Truncate byte_len -= 1 */
                {
                    std::vector<uint8_t> m_img = base_img;
                    ScarFieldHeaderV9 h;
                    memcpy(&h, m_img.data(), sizeof(h));
                    ScarTensorDescV9* ds = reinterpret_cast<ScarTensorDescV9*>(m_img.data() + h.desc_offset);
                    for (uint32_t i = 0u; i < h.num_descriptors; ++i) {
                        if (ds[i].layer_id == mos_lids[mi]) { ds[i].byte_len -= 1ULL; break; }
                    }
                    if (!test_mutated_rc(std::move(m_img), -9, "MOS_trunc")) {
                        return fail_g12();
                    }
                    ++passed_checks;
                }
            }

            /* Helper to grow a descriptor's E8 backing bytes so upper-bound check (> max_*) triggers directly */
            auto grow_e8_desc = [](std::vector<uint8_t>& img, uint16_t lid, uint32_t add_rows, uint32_t add_cols, uint32_t set_rows) {
                ScarFieldHeaderV9 h;
                memcpy(&h, img.data(), sizeof(h));
                ScarTensorDescV9* ds = reinterpret_cast<ScarTensorDescV9*>(img.data() + h.desc_offset);
                for (uint32_t i = 0u; i < h.num_descriptors; ++i) {
                    if (ds[i].layer_id == lid) {
                        if (set_rows > 0u) ds[i].rows = set_rows;
                        else ds[i].rows += add_rows;
                        ds[i].cols += add_cols;
                        uint64_t new_blen = scar_op_e8_ms_slab_bytes(ds[i].rows, ds[i].cols);
                        size_t new_off = SCAR_ALIGN64(img.size());
                        img.resize(new_off + (size_t)SCAR_ALIGN64(new_blen), 0u);
                        ds = reinterpret_cast<ScarTensorDescV9*>(img.data() + h.desc_offset);
                        ds[i].byte_offset = new_off;
                        ds[i].byte_len    = new_blen;
                        ds[i].rank        = 0u; /* disable tern so check_e8_and_tern passes up to upper-bound check */
                        break;
                    }
                }
            };

            /* Finding 3 items 1..6 */
            { std::vector<uint8_t> m = base_img; grow_e8_desc(m, (uint16_t)SCAR_LID_FLOW_F_E8(0), 0u, 64u, 0u); if (!test_mutated_rc(std::move(m), -9, "FLOW_F_cols")) return fail_g12(); ++passed_checks; }
            { std::vector<uint8_t> m = base_img; grow_e8_desc(m, (uint16_t)SCAR_LID_FLOW_W_E8(0), 0u, 64u, 0u); if (!test_mutated_rc(std::move(m), -9, "FLOW_W_cols")) return fail_g12(); ++passed_checks; }
            { std::vector<uint8_t> m = base_img; grow_e8_desc(m, (uint16_t)SCAR_LID_BUS_QKV_E8,   64u, 0u, 0u); if (!test_mutated_rc(std::move(m), -9, "BUS_QKV_rows")) return fail_g12(); ++passed_checks; }
            { std::vector<uint8_t> m = base_img; grow_e8_desc(m, (uint16_t)SCAR_LID_TRI_COMPASS_E8, 0u, 64u, 0u); if (!test_mutated_rc(std::move(m), -9, "TRI_cols")) return fail_g12(); ++passed_checks; }
            { std::vector<uint8_t> m = base_img; grow_e8_desc(m, (uint16_t)SCAR_LID_POINT3D_VEL_E8, 0u, 0u, 65u); if (!test_mutated_rc(std::move(m), -9, "P3D_VEL_rows")) return fail_g12(); ++passed_checks; }
            { std::vector<uint8_t> m = base_img; grow_e8_desc(m, (uint16_t)SCAR_LID_MIX_W_E8(0), 1u, 0u, 0u); if (!test_mutated_rc(std::move(m), -9, "MIX_W_rows")) return fail_g12(); ++passed_checks; }

            /* Finding 3 items 7 & 8: base_rank=52 (>48) and r_tot=80 (>64) */
            {
                ScopedTempFile f52("g12_br52", ".sfield.scar");
                ScarEngineConfig c52;
                scar_default_config(&c52, 64u);
                c52.num_cycles = 1u; c52.base_rank = 52u; c52.num_mos_experts = 0u;
                scar_build_crystal_model_v9(f52.path, &c52, nullptr, 0u);
                ScarMetalEngine* e52 = nullptr;
                int rc52 = scar_metal_engine_load_zero_copy(f52.path, nullptr, &e52);
                if (e52) scar_metal_engine_free(e52);
                if (rc52 != -9 || e52 != nullptr) {
                    fprintf(stderr, "FAIL: Gate 12 base_rank=52 expected -9, got %d\n", rc52);
                    return fail_g12();
                }
                ++passed_checks;
            }
            {
                ScopedTempFile f80("g12_rt80", ".sfield.scar");
                ScarEngineConfig c80;
                scar_default_config(&c80, 64u);
                c80.num_cycles = 1u; c80.base_rank = 48u; c80.num_mos_experts = 4u; c80.mos_top_k = 4u; c80.mos_rank = 8u;
                scar_build_crystal_model_v9(f80.path, &c80, nullptr, 0u);
                ScarMetalEngine* e80 = nullptr;
                int rc80 = scar_metal_engine_load_zero_copy(f80.path, nullptr, &e80);
                if (e80) scar_metal_engine_free(e80);
                if (rc80 != -9 || e80 != nullptr) {
                    fprintf(stderr, "FAIL: Gate 12 r_tot=80 expected -9, got %d\n", rc80);
                    return fail_g12();
                }
                ++passed_checks;
            }

            /* Finding 3 item 9: d_bus % G != 0 -> -8 */
            {
                std::vector<uint8_t> m = base_img;
                ScarFieldHeaderV9 h;
                memcpy(&h, m.data(), sizeof(h));
                h.num_subspaces = 3u; /* 128 % 3 != 0 */
                memcpy(m.data(), &h, sizeof(h));
                if (!test_mutated_rc(std::move(m), -8, "d_bus_mod_G")) {
                    return fail_g12();
                }
                ++passed_checks;
            }
            printf("[Gate 12] BUG-30 & Finding 3 Adversarial Descriptor/Header Rejections: %d/29 passed\n", passed_checks);
        }

        /* ====================================================================
         * GATE 13 (BUG-30): B=2, T=5000 (3-Window Zero-Sync) + 3D Pre-Alloc & >32K Multi-Chunk
         * ==================================================================== */
        {
            /* 13A: B=2, T=5000 (3 windows: 2048 + 2048 + 904) inside 1 MTLCommandBuffer */
            const uint32_t T13 = 5000u;
            std::vector<uint8_t> seq13;
            fill_nonsingular_seq(seq13, B, T13, 1301ULL);
            ScarBusStateO1 c_st13 = {}, m_st13 = {};
            scar_cpu_bus_state_init(c_eng, B, &c_st13);
            scar_metal_bus_state_init(m_eng, B, &m_st13);
            const size_t base_b13 = m_st13.total_allocated_bytes;
            const void*  base_p13 = m_st13.arena_ptr;

            std::vector<float> cl13((size_t)B * T13 * cfg.vocab_size), ml13((size_t)B * T13 * cfg.vocab_size);
            std::vector<float> cp13((size_t)B * T13 * cfg.vocab_size), mp13((size_t)B * T13 * cfg.vocab_size);
            std::vector<uint8_t> ca13((size_t)B * T13), ma13((size_t)B * T13);
            uint32_t np_c13 = 0u, np_m13 = 0u;

            int rc_c13 = scar_cpu_forward_sequence(c_eng, &c_st13, seq13.data(), B, T13, cl13.data(), cp13.data(), ca13.data(), &np_c13);
            int rc_m13 = scar_metal_forward_sequence(m_eng, &m_st13, seq13.data(), B, T13, ml13.data(), mp13.data(), ma13.data(), &np_m13);
            double cos_ns13 = cosine_similarity_ns_f32(cl13.data(), ml13.data(), B, T13, cfg.vocab_size);
            uint32_t act13 = 0u;
            uint32_t insup13 = 0u;
            for (size_t i = 0u; i < ca13.size(); ++i) {
                if (ca13[i] == ma13[i]) ++act13;
                if (ma13[i] == 0u) {
                    ++insup13;
                } else {
                    const float* mrow = mp13.data() + i * (size_t)cfg.vocab_size;
                    bool found_sup = false;
                    for (uint32_t v = 1u; v < cfg.vocab_size; ++v) {
                        if (mrow[v] > 0.0f && scar_vocab_token_to_nonvac_byte(v) == ma13[i]) {
                            found_sup = true;
                            break;
                        }
                    }
                    if (found_sup) ++insup13;
                }
            }
            size_t dbytes13 = m_st13.total_allocated_bytes - base_b13;
            bool ptr_ok13   = (m_st13.arena_ptr == base_p13);
            scar_cpu_bus_state_free(&c_st13);
            scar_metal_bus_state_free(&m_st13);

            if (rc_c13 != 0 || rc_m13 != 0 || dbytes13 != 0ULL || !ptr_ok13 ||
                np_m13 != np_c13 || cos_ns13 <= 0.99999 ||
                insup13 != ca13.size() || act13 * 1000u < ca13.size() * 995u) {
                fprintf(stderr, "FAIL: Gate 13A B=2,T=5000 Zero-Sync failed (dB=%zu, cos_ns=%.7f, act=%u/%zu, insup=%u/%zu)!\n",
                        dbytes13, cos_ns13, act13, ca13.size(), insup13, ca13.size());
                scar_metal_engine_free(m_eng); scar_cpu_engine_free(c_eng);
                unlink(sfield_path); unlink(uscar_path);
                return 49;
            }

            /* 13B: 3D Pre-Alloc & Multi-Chunk > 32768 */
            ScarMetalEngine* p3d_eng = nullptr;
            if (scar_metal_engine_load_zero_copy(sfield_path, nullptr, &p3d_eng) != 0 || !p3d_eng) {
                scar_metal_engine_free(m_eng); scar_cpu_engine_free(c_eng);
                unlink(sfield_path); unlink(uscar_path);
                return 49;
            }
            const size_t alloc_load = scar_metal_allocated_bytes(p3d_eng);
            const char* sv_env = getenv("MTL_SHADER_VALIDATION");
            bool sv_on = (sv_env != nullptr && strcmp(sv_env, "1") == 0);

            std::vector<float> zw13(cfg.d_world);
            scar_build_harmonic_unit_frame_f32(zw13.data(), 1, (int)cfg.d_world, 1337ULL);

            std::vector<float> xyz_1k(1024u * 3u), xyz_32k(32768u * 3u), xyz_40k_m(40000u * 3u), xyz_40k_c(40000u * 3u);
            int r_1k   = scar_metal_point_flow_3d_infer(p3d_eng, zw13.data(), 1024u,  4u, xyz_1k.data());
            int r_32k  = scar_metal_point_flow_3d_infer(p3d_eng, zw13.data(), 32768u, 4u, xyz_32k.data());
            size_t alloc_32k = scar_metal_allocated_bytes(p3d_eng);
            int r_40k1 = scar_metal_point_flow_3d_infer(p3d_eng, zw13.data(), 40000u, 4u, xyz_40k_m.data());
            size_t alloc_40k_1 = scar_metal_allocated_bytes(p3d_eng);
            int r_40k2 = scar_metal_point_flow_3d_infer(p3d_eng, zw13.data(), 40000u, 4u, xyz_40k_m.data());
            size_t alloc_40k_2 = scar_metal_allocated_bytes(p3d_eng);
            int r_40kc = scar_cpu_point_flow_3d_infer(c_eng, zw13.data(), 40000u, 4u, xyz_40k_c.data());
            double cos_40k = scar_test_cos_strict_f64(xyz_40k_c.data(), xyz_40k_m.data(), xyz_40k_c.size());

            scar_metal_engine_free(p3d_eng);
            printf("[Gate 13] BUG-30 B=2,T=5000 (3-win cos_ns=%.7f, dB=0) | 3D 40K cos=%.7f (alloc: load=%zu, 32K=%zu, 40K=%zu/%zu, sv=%d)\n",
                   cos_ns13, cos_40k, alloc_load, alloc_32k, alloc_40k_1, alloc_40k_2, sv_on ? 1 : 0);

            bool alloc_ok = sv_on || (alloc_32k == alloc_load && alloc_40k_2 == alloc_40k_1);
            if (r_1k != 0 || r_32k != 0 || r_40k1 != 0 || r_40k2 != 0 || r_40kc != 0 ||
                !scar_test_all_finite_f32(xyz_32k.data(), xyz_32k.size()) ||
                !scar_test_all_finite_f32(xyz_40k_m.data(), xyz_40k_m.size()) ||
                cos_40k <= 0.99999 || !alloc_ok) {
                fprintf(stderr, "FAIL: Gate 13B 3D pre-alloc or multi-chunk >32K failed!\n");
                scar_metal_engine_free(m_eng); scar_cpu_engine_free(c_eng);
                unlink(sfield_path); unlink(uscar_path);
                return 49;
            }
        }

        /* ====================================================================
         * GATE 14 (V3 Peer-Validated): V3-03 vocab_size=300 Non-Vacuum Token 256,
         *         V3-14 ScarBusStateO1 & B*T Validation, and V2-06 Promoted KG
         * ==================================================================== */
        {
            /* 14A: V3-03 vocab_size=300 where token 256 wins in-cone -> action == 1 (!= 0x00) on BOTH CPU & Metal */
            ScopedTempFile f300("g14_v300", ".sfield.scar");
            ScarEngineConfig c300;
            scar_lean_default_config(&c300, 64u);
            c300.vocab_size   = 300u;
            c300.vacuum_kappa = -1.0f;
            if (scar_build_crystal_model_v9(f300.path, &c300,
                                            reinterpret_cast<const uint8_t*>(seed_corpus), strlen(seed_corpus)) != 0) {
                fprintf(stderr, "FAIL: Gate 14A build vocab_size=300 failed!\n");
                return 50;
            }

            const uint8_t seq300[4] = {'S', 'c', 'a', 'r'};
            uint32_t win_v = 1u;
            {
                ScarCpuEngine* e0 = nullptr;
                scar_cpu_engine_load_mmap(f300.path, nullptr, &e0);
                ScarBusStateO1 s0 = {};
                scar_cpu_bus_state_init(e0, 1u, &s0);
                std::vector<float> l0(4u * 300u, 0.0f);
                scar_cpu_forward_sequence(e0, &s0, seq300, 1u, 4u, l0.data(), nullptr, nullptr, nullptr);
                float best_l = l0[1];
                for (uint32_t v = 2u; v < 300u; ++v) {
                    if (l0[v] > best_l) { best_l = l0[v]; win_v = v; }
                }
                scar_cpu_bus_state_free(&s0);
                scar_cpu_engine_free(e0);
            }

            ScarMmapView mv300 = {nullptr, 0, -1, 0};
            if (scar_mmap_open(f300.path, 1, &mv300) == 0) {
                uint8_t* b3 = static_cast<uint8_t*>(mv300.base_ptr);
                ScarFieldHeaderV9 h3;
                memcpy(&h3, b3, sizeof(h3));
                ScarTensorDescV9* ds3 = reinterpret_cast<ScarTensorDescV9*>(b3 + h3.desc_offset);
                for (uint32_t i = 0u; i < h3.num_descriptors; ++i) {
                    if (ds3[i].layer_id == SCAR_LID_OUT_FORM_ANCHORS ||
                        ds3[i].layer_id == SCAR_LID_OUT_WORLD_ANCHORS ||
                        ds3[i].layer_id == SCAR_LID_OUT_BUS_ANCHORS) {
                        float* anc = reinterpret_cast<float*>(b3 + ds3[i].byte_offset);
                        uint32_t cols = ds3[i].cols;
                        std::vector<float> wrow(cols);
                        memcpy(wrow.data(), anc + (size_t)win_v * cols, cols * sizeof(float));
                        for (uint32_t v = 0u; v < 300u; ++v) {
                            for (uint32_t c = 0u; c < cols; ++c) anc[(size_t)v * cols + c] = -wrow[c];
                        }
                        memcpy(anc + 256ULL * cols, wrow.data(), cols * sizeof(float));
                    } else if (ds3[i].layer_id == SCAR_LID_HEAD_SCALARS) {
                        float* hs = reinterpret_cast<float*>(b3 + ds3[i].byte_offset);
                        hs[SCAR_HS_HEAD_TEMP] = 20.0f;
                    }
                }
                scar_test_reseal_v9_crcs(b3, mv300.byte_len);
                scar_mmap_close(&mv300);
            }

            ScarCpuEngine*   ec300 = nullptr;
            ScarMetalEngine* em300 = nullptr;
            if (scar_cpu_engine_load_mmap(f300.path, nullptr, &ec300) != 0 ||
                scar_metal_engine_load_zero_copy(f300.path, nullptr, &em300) != 0) {
                fprintf(stderr, "FAIL: Gate 14A load vocab_size=300 failed!\n");
                return 50;
            }
            ScarBusStateO1 sc300 = {}, sm300 = {};
            scar_cpu_bus_state_init(ec300, 1u, &sc300);
            scar_metal_bus_state_init(em300, 1u, &sm300);
            std::vector<float> prb_c300(4u * 300u), prb_m300(4u * 300u);
            uint8_t act_c300[4] = {}, act_m300[4] = {};
            int rc_c300 = scar_cpu_forward_sequence(ec300, &sc300, seq300, 1u, 4u, nullptr, prb_c300.data(), act_c300, nullptr);
            int rc_m300 = scar_metal_forward_sequence(em300, &sm300, seq300, 1u, 4u, nullptr, prb_m300.data(), act_m300, nullptr);

            /* 14B: V3-14 + V4-HOST-01/02 ScarBusStateO1 Lean->Titan / out-of-arena / optional-3D rejection on Metal */
            ScarBusStateO1 bad_mst = sm300;
            bad_mst.d_world = 128u;
            int rc_bad_dim = scar_metal_forward_sequence(em300, &bad_mst, seq300, 1u, 4u, nullptr, nullptr, nullptr, nullptr);
            ScarBusStateO1 bad_ptr_mst = sm300;
            bad_ptr_mst.w_fast = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(sm300.arena_ptr) + sm300.total_allocated_bytes);
            int rc_bad_ptr = scar_metal_forward_sequence(em300, &bad_ptr_mst, seq300, 1u, 4u, nullptr, nullptr, nullptr, nullptr);

            /* Lean ScarBusStateO1 passed to Titan ScarMetalEngine (same d=128) must be cleanly rejected (< 0) */
            ScopedTempFile f_lean128("g14_lean128", ".sfield.scar");
            ScopedTempFile f_tit128("g14_tit128",   ".sfield.scar");
            ScarEngineConfig cl128, ct128;
            scar_lean_default_config(&cl128, 128u);
            scar_default_config(&ct128, 128u);
            ct128.d_key = 128u;
            cl128.d_key = 128u;
            int rc_lean_vs_tit = 0; /* fail-closed: must be set < 0 by genuine forward_sequence rejection */
            if (scar_build_crystal_model_v9(f_lean128.path, &cl128, reinterpret_cast<const uint8_t*>(seed_corpus), strlen(seed_corpus)) == 0 &&
                scar_build_crystal_model_v9(f_tit128.path,  &ct128, reinterpret_cast<const uint8_t*>(seed_corpus), strlen(seed_corpus)) == 0) {
                ScarMetalEngine *ml128 = nullptr, *mt128 = nullptr;
                if (scar_metal_engine_load_zero_copy(f_lean128.path, nullptr, &ml128) == 0 &&
                    scar_metal_engine_load_zero_copy(f_tit128.path,  nullptr, &mt128) == 0 &&
                    ml128 && mt128) {
                    ScarBusStateO1 sl128 = {};
                    if (scar_metal_bus_state_init(ml128, 1u, &sl128) == 0) {
                        rc_lean_vs_tit = scar_metal_forward_sequence(mt128, &sl128, seq300, 1u, 4u, nullptr, nullptr, nullptr, nullptr);
                        scar_metal_bus_state_free(&sl128);
                    }
                }
                if (ml128) scar_metal_engine_free(ml128);
                if (mt128) scar_metal_engine_free(mt128);
            }

            /* V4-HOST-02: HAS_3D == 0 + malformed POINT3D_VEL_E8 rejected (-9) on Metal */
            int rc_bad_opt3d = 0;
            {
                ScarMmapView mv_o3d = {nullptr, 0, -1, 0};
                if (scar_mmap_open(f_tit128.path, 1, &mv_o3d) == 0) {
                    uint8_t* bo = static_cast<uint8_t*>(mv_o3d.base_ptr);
                    ScarFieldHeaderV9 ho;
                    memcpy(&ho, bo, sizeof(ho));
                    ho.flags &= ~static_cast<uint32_t>(SCAR_SFIELD_FLAG_HAS_3D);
                    ScarTensorDescV9* dso = reinterpret_cast<ScarTensorDescV9*>(bo + ho.desc_offset);
                    for (uint32_t i = 0u; i < ho.num_descriptors; ++i) {
                        if (dso[i].layer_id == SCAR_LID_POINT3D_VEL_E8) dso[i].rows = 32u;
                    }
                    memcpy(bo, &ho, sizeof(ho));
                    scar_test_reseal_v9_crcs(bo, mv_o3d.byte_len);
                    scar_mmap_close(&mv_o3d);
                    ScarMetalEngine* mbad3d = nullptr;
                    rc_bad_opt3d = scar_metal_engine_load_zero_copy(f_tit128.path, nullptr, &mbad3d);
                    if (mbad3d) scar_metal_engine_free(mbad3d);
                }
            }

            VirtualGhostJumpDelta gj14 = {};
            scar_ghost_jump_init(&gj14, 2u, 2u, 64u);
            uint8_t gj_br[2] = {}; float gj_sc[2] = {};
            int rc_bad_gj  = scar_metal_speculative_ghost_jump(em300, &bad_mst, &gj14, seq300, 4u, 1.0f, gj_br, gj_sc);
            int rc_bad_bt  = scar_metal_forward_sequence(em300, &sm300, seq300, 1u, 2147483648u, nullptr, nullptr, nullptr, nullptr);
            scar_ghost_jump_free(&gj14);

            /* V5-HOST-01 Metal: mismatched d=128 .uscar v2 rejected on d=64 ScarMetalEngine */
            ScopedTempFile f_usc128("g14_usc128", ".uscar");
            uscar_v2_create_file(f_usc128.path, 128u, 128u, 16u, 8u, 4u);
            ScarMetalEngine* mbad_usc = nullptr;
            int rc_bad_usc = scar_metal_engine_load_zero_copy(f300.path, f_usc128.path, &mbad_usc);
            if (mbad_usc) scar_metal_engine_free(mbad_usc);

            /* V6-METAL-01 + V6-HOST-02: Unpadded BUS_QKV_E8.rows == 196 (< 256) parity & NaN tau_base rejection */
            ScopedTempFile f_qkv196("g14_qkv196", ".sfield.scar");
            ScarEngineConfig cq196;
            scar_default_config(&cq196, 64u);
            cq196.d_key = 64u;
            cq196.num_cycles = 1u;
            scar_build_crystal_model_v9(f_qkv196.path, &cq196, reinterpret_cast<const uint8_t*>(seed_corpus), strlen(seed_corpus));
            {
                ScarMmapView mv196 = {nullptr, 0, -1, 0};
                if (scar_mmap_open(f_qkv196.path, 1, &mv196) == 0) {
                    uint8_t* b196 = static_cast<uint8_t*>(mv196.base_ptr);
                    ScarFieldHeaderV9 h196;
                    memcpy(&h196, b196, sizeof(h196));
                    ScarTensorDescV9* ds196 = reinterpret_cast<ScarTensorDescV9*>(b196 + h196.desc_offset);
                    for (uint32_t i = 0u; i < h196.num_descriptors; ++i) {
                        if (ds196[i].layer_id == SCAR_LID_BUS_QKV_E8) {
                            ds196[i].rows = 196u; /* exact 2*dk + db + G = 196 < 256 */
                        } else if (ds196[i].layer_id == SCAR_LID_BUS_QKV_TERN_B) {
                            ds196[i].rows = 196u;
                        }
                    }
                    scar_test_reseal_v9_crcs(b196, mv196.byte_len);
                    scar_mmap_close(&mv196);
                }
            }
            ScarCpuEngine*   cq_eng = nullptr;
            ScarMetalEngine* mq_eng = nullptr;
            double cos_qkv196 = 0.0;
            if (scar_cpu_engine_load_mmap(f_qkv196.path, nullptr, &cq_eng) == 0 &&
                scar_metal_engine_load_zero_copy(f_qkv196.path, nullptr, &mq_eng) == 0) {
                ScarBusStateO1 sc196 = {}, sm196 = {};
                scar_cpu_bus_state_init(cq_eng, 1u, &sc196);
                scar_metal_bus_state_init(mq_eng, 1u, &sm196);
                std::vector<uint8_t> sq196;
                fill_nonsingular_seq(sq196, 1u, 32u, 919ULL);
                std::vector<float> lc196(32u * 256u), lm196(32u * 256u);
                if (scar_cpu_forward_sequence(cq_eng, &sc196, sq196.data(), 1u, 32u, lc196.data(), nullptr, nullptr, nullptr) == 0 &&
                    scar_metal_forward_sequence(mq_eng, &sm196, sq196.data(), 1u, 32u, lm196.data(), nullptr, nullptr, nullptr) == 0 &&
                    scar_test_all_finite_f32(lm196.data(), lm196.size())) {
                    cos_qkv196 = cosine_similarity_ns_f32(lc196.data(), lm196.data(), 1u, 32u, 256u);
                }
                scar_cpu_bus_state_free(&sc196);
                scar_metal_bus_state_free(&sm196);
            }
            if (cq_eng) scar_cpu_engine_free(cq_eng);
            if (mq_eng) scar_metal_engine_free(mq_eng);

            int rc_nan_tau = 0;
            {
                ScarMmapView mv196 = {nullptr, 0, -1, 0};
                if (scar_mmap_open(f_qkv196.path, 1, &mv196) == 0) {
                    uint8_t* b196 = static_cast<uint8_t*>(mv196.base_ptr);
                    ScarFieldHeaderV9 h196;
                    memcpy(&h196, b196, sizeof(h196));
                    ScarTensorDescV9* ds196 = reinterpret_cast<ScarTensorDescV9*>(b196 + h196.desc_offset);
                    for (uint32_t i = 0u; i < h196.num_descriptors; ++i) {
                        if (ds196[i].layer_id == SCAR_LID_BUS_QKV_E8) ds196[i].tau_base = (float)NAN;
                    }
                    scar_test_reseal_v9_crcs(b196, mv196.byte_len);
                    scar_mmap_close(&mv196);
                }
                ScarMetalEngine* m_nantau = nullptr;
                rc_nan_tau = scar_metal_engine_load_zero_copy(f_qkv196.path, nullptr, &m_nantau);
                if (m_nantau) scar_metal_engine_free(m_nantau);
            }

            /* V7-METAL-C99-01/02: NaN HEAD_SCALARS rejection + +-FLT_MAX head_scalars/MOS_KG/Ghost-Jump/poisoned state finiteness */
            int rc_nan_hs = 0;
            bool v7_metal_finite = false;
            {
                ScopedTempFile f_v7("g14_v7_ext", ".sfield.scar");
                ScarEngineConfig cv7;
                scar_default_config(&cv7, 64u);
                cv7.d_key = 64u;
                cv7.num_cycles = 1u;
                cv7.enable_proper_time_phase = 1u;
                scar_build_crystal_model_v9(f_v7.path, &cv7, reinterpret_cast<const uint8_t*>(seed_corpus), strlen(seed_corpus));
                {
                    ScarMmapView mv7 = {nullptr, 0, -1, 0};
                    if (scar_mmap_open(f_v7.path, 1, &mv7) == 0) {
                        uint8_t* b7 = static_cast<uint8_t*>(mv7.base_ptr);
                        ScarFieldHeaderV9 h7;
                        memcpy(&h7, b7, sizeof(h7));
                        ScarTensorDescV9* ds7 = reinterpret_cast<ScarTensorDescV9*>(b7 + h7.desc_offset);
                        for (uint32_t i = 0u; i < h7.num_descriptors; ++i) {
                            if (ds7[i].layer_id == SCAR_LID_HEAD_SCALARS) {
                                float* hs7 = reinterpret_cast<float*>(b7 + ds7[i].byte_offset);
                                hs7[SCAR_HS_MIX_FORM] = FLT_MAX; hs7[SCAR_HS_MIX_WORLD] = -FLT_MAX; hs7[SCAR_HS_HEAD_TEMP] = FLT_MAX; hs7[SCAR_HS_REFLEX_TEMP] = FLT_MAX; hs7[SCAR_HS_TIER_WY] = FLT_MAX;
                            } else if (ds7[i].layer_id == static_cast<uint16_t>(SCAR_LID_FLOW_F_MOS_KG(0))) {
                                float* kg7 = reinterpret_cast<float*>(b7 + ds7[i].byte_offset);
                                kg7[cv7.num_mos_experts] = FLT_MAX;
                            } else if (ds7[i].layer_id == SCAR_LID_BUS_QKV_E8) {
                                ds7[i].tau_base = 1.0e35f;
                            }
                        }
                        scar_test_reseal_v9_crcs(b7, mv7.byte_len);
                        scar_mmap_close(&mv7);
                    }
                }
                ScarMetalEngine* mv7_eng = nullptr;
                if (scar_metal_engine_load_zero_copy(f_v7.path, nullptr, &mv7_eng) == 0 && mv7_eng != nullptr) {
                    ScarBusStateO1 sv7 = {};
                    if (scar_metal_bus_state_init(mv7_eng, 1u, &sv7) == 0) {
                        sv7.f2_patch_len[0]  = 2u;
                        sv7.f2_prev_s_raw[0] = FLT_MAX;
                        sv7.proper_time[0]   = FLT_MAX;
                        sv7.w_fast[0]        = static_cast<float>(NAN);
                        const uint8_t sq7[8] = {'A', 'A', 'A', 'B', 'C', 'D', 'E', 'F'};
                        std::vector<float> lm7(8u * 256u), pm7(8u * 256u);
                        int rf7 = scar_metal_forward_sequence(mv7_eng, &sv7, sq7, 1u, 8u, lm7.data(), pm7.data(), nullptr, nullptr);
                        VirtualGhostJumpDelta gj7 = {};
                        scar_ghost_jump_init(&gj7, 2u, 3u, 64u);
                        uint8_t gj7_b[3] = {}; float gj7_s[2] = {};
                        int rg7 = scar_metal_speculative_ghost_jump(mv7_eng, &sv7, &gj7, sq7, 4u, FLT_MAX, gj7_b, gj7_s);
                        scar_ghost_jump_free(&gj7);
                        v7_metal_finite = (rf7 == 0 && rg7 == 0 &&
                                           scar_test_all_finite_f32(lm7.data(), lm7.size()) &&
                                           scar_test_all_finite_f32(pm7.data(), pm7.size()) &&
                                           scar_isfinite_f32(gj7_s[0]) && scar_isfinite_f32(gj7_s[1]) &&
                                           sv7.f2_prev_s_raw[0] >= 0.0f && sv7.f2_prev_s_raw[0] <= 1.0f &&
                                           fabsf(sv7.proper_time[0]) <= 1.0e6f && scar_isfinite_f32(sv7.w_fast[0]));

                        /* R5-HOST-03: Poisoned Ring/Biorth/h_prev/k_prev state in Metal forward + Ghost-Jump (pen=0 & pen=1) */
                        sv7.has_prev_key[0] = 1u;
                        for (uint32_t d = 0u; d < 64u; ++d) sv7.k_prev[d] = FLT_MAX;
                        for (uint32_t d = 0u; d < 64u; ++d) sv7.h_prev[d] = FLT_MAX;
                        if (sv7.ring_len > 0u) {
                            sv7.ring_valid[0] = 1u;
                            for (uint32_t d = 0u; d < 64u; ++d) sv7.ring_keys[d] = FLT_MAX;
                            sv7.ring_vals[0] = static_cast<float>(NAN);
                        }
                        if (sv7.biorth_slots > 0u) {
                            sv7.biorth_valid[0] = 1u;
                            for (uint32_t d = 0u; d < 64u; ++d) {
                                sv7.biorth_keys[d] = FLT_MAX;
                                sv7.biorth_dual_keys[d] = FLT_MAX;
                                sv7.biorth_world_anchors[d] = FLT_MAX;
                            }
                            sv7.biorth_vals[0] = static_cast<float>(NAN);
                        }
                        scar_ghost_jump_init(&gj7, 2u, 3u, 64u);
                        float gj_r5_0[2] = {}, gj_r5_1[2] = {};
                        int rg5_0 = scar_metal_speculative_ghost_jump(mv7_eng, &sv7, &gj7, sq7, 4u, 0.0f, gj7_b, gj_r5_0);
                        int rg5_1 = scar_metal_speculative_ghost_jump(mv7_eng, &sv7, &gj7, sq7, 4u, 1.0f, gj7_b, gj_r5_1);
                        scar_ghost_jump_free(&gj7);
                        int rf5 = scar_metal_forward_sequence(mv7_eng, &sv7, sq7, 1u, 8u, lm7.data(), pm7.data(), nullptr, nullptr);
                        v7_metal_finite = v7_metal_finite &&
                                          (rg5_0 == 0 && rg5_1 == 0 && rf5 == 0 &&
                                           scar_test_all_finite_f32(lm7.data(), lm7.size()) &&
                                           scar_test_all_finite_f32(pm7.data(), pm7.size()) &&
                                           scar_isfinite_f32(gj_r5_0[0]) && scar_isfinite_f32(gj_r5_0[1]) &&
                                           scar_isfinite_f32(gj_r5_1[0]) && scar_isfinite_f32(gj_r5_1[1]));
                        scar_metal_bus_state_free(&sv7);
                    }
                    scar_metal_engine_free(mv7_eng);
                }
                {
                    /* R5-HOST-01: Inject NaN into BYTE_FORM_POLES -> rejected by Metal zero-copy loader (-9) */
                    ScopedTempFile f_nan_bfp("g14_nan_bfp", ".sfield.scar");
                    scar_build_crystal_model_v9(f_nan_bfp.path, &cv7, reinterpret_cast<const uint8_t*>(seed_corpus), strlen(seed_corpus));
                    ScarMmapView mvb = {nullptr, 0, -1, 0};
                    if (scar_mmap_open(f_nan_bfp.path, 1, &mvb) == 0) {
                        uint8_t* bb = static_cast<uint8_t*>(mvb.base_ptr);
                        ScarFieldHeaderV9 hb;
                        memcpy(&hb, bb, sizeof(hb));
                        ScarTensorDescV9* dsb = reinterpret_cast<ScarTensorDescV9*>(bb + hb.desc_offset);
                        for (uint32_t i = 0u; i < hb.num_descriptors; ++i) {
                            if (dsb[i].layer_id == SCAR_LID_BYTE_FORM_POLES) {
                                float* bfp = reinterpret_cast<float*>(bb + dsb[i].byte_offset);
                                bfp[0] = static_cast<float>(NAN);
                            }
                        }
                        scar_test_reseal_v9_crcs(bb, mvb.byte_len);
                        scar_mmap_close(&mvb);
                    }
                    ScarMetalEngine* m_nanbfp = nullptr;
                    if (scar_metal_engine_load_zero_copy(f_nan_bfp.path, nullptr, &m_nanbfp) != -9) {
                        v7_metal_finite = false;
                    }
                    if (m_nanbfp) scar_metal_engine_free(m_nanbfp);
                }
                {
                    ScarMmapView mv7 = {nullptr, 0, -1, 0};
                    if (scar_mmap_open(f_v7.path, 1, &mv7) == 0) {
                        uint8_t* b7 = static_cast<uint8_t*>(mv7.base_ptr);
                        ScarFieldHeaderV9 h7;
                        memcpy(&h7, b7, sizeof(h7));
                        ScarTensorDescV9* ds7 = reinterpret_cast<ScarTensorDescV9*>(b7 + h7.desc_offset);
                        for (uint32_t i = 0u; i < h7.num_descriptors; ++i) {
                            if (ds7[i].layer_id == SCAR_LID_HEAD_SCALARS) {
                                float* hs7 = reinterpret_cast<float*>(b7 + ds7[i].byte_offset);
                                hs7[SCAR_HS_MIX_FORM] = static_cast<float>(NAN);
                            }
                        }
                        scar_test_reseal_v9_crcs(b7, mv7.byte_len);
                        scar_mmap_close(&mv7);
                    }
                    ScarMetalEngine* m_nanhs = nullptr;
                    rc_nan_hs = scar_metal_engine_load_zero_copy(f_v7.path, nullptr, &m_nanhs);
                    if (m_nanhs) scar_metal_engine_free(m_nanhs);
                }
                /* Round-6: num_cycles > SCAR_MAX_MACRO_CYCLES (-8) and NaN USCARv2 biorth_lambda (-11) */
                {
                    ScopedTempFile f_cyc("r6_cyc2039", ".sfield.scar");
                    scar_build_crystal_model_v9(f_cyc.path, &cv7, reinterpret_cast<const uint8_t*>(seed_corpus), strlen(seed_corpus));
                    ScarMmapView mvc = {nullptr, 0, -1, 0};
                    if (scar_mmap_open(f_cyc.path, 1, &mvc) == 0) {
                        uint8_t* bc = static_cast<uint8_t*>(mvc.base_ptr);
                        ScarFieldHeaderV9 hc;
                        memcpy(&hc, bc, sizeof(hc));
                        hc.num_cycles = static_cast<uint16_t>(SCAR_MAX_MACRO_CYCLES + 1u);
                        memcpy(bc, &hc, sizeof(hc));
                        scar_test_reseal_v9_crcs(bc, mvc.byte_len);
                        scar_mmap_close(&mvc);
                    }
                    ScarMetalEngine* m_cyc = nullptr;
                    if (scar_metal_engine_load_zero_copy(f_cyc.path, nullptr, &m_cyc) != -8) {
                        v7_metal_finite = false;
                    }
                    if (m_cyc) scar_metal_engine_free(m_cyc);

                    ScopedTempFile f_ok_sf("r6_ok_sf", ".sfield.scar");
                    ScopedTempFile f_nan_us("r6_nan_lam", ".uscar");
                    scar_build_crystal_model_v9(f_ok_sf.path, &cv7, reinterpret_cast<const uint8_t*>(seed_corpus), strlen(seed_corpus));
                    uscar_v2_create_file(f_nan_us.path, 64u, 64u, 4u, 8u, 4u);
                    ScarMmapView mvu = {nullptr, 0, -1, 0};
                    if (scar_mmap_open(f_nan_us.path, 1, &mvu) == 0) {
                        UScarHeaderV2 uh;
                        memcpy(&uh, mvu.base_ptr, sizeof(uh));
                        uh.biorth_lambda = static_cast<float>(NAN);
                        memcpy(mvu.base_ptr, &uh, sizeof(uh));
                        scar_test_reseal_uscar_v2_crcs(static_cast<uint8_t*>(mvu.base_ptr), mvu.byte_len);
                        scar_mmap_close(&mvu);
                    }
                    ScarMetalEngine* m_nanu = nullptr;
                    if (scar_metal_engine_load_zero_copy(f_ok_sf.path, f_nan_us.path, &m_nanu) != -11) {
                        v7_metal_finite = false;
                    }
                    if (m_nanu) scar_metal_engine_free(m_nanu);

                    /* Round-8 (R8-HOST-01 & R8-HOST-02): negative vacuum_kappa = -1.0f + gamma_scar = 8.0f in MOS_KG loads & matches CPU */
                    ScopedTempFile f_r8("r8_negk_topk8", ".sfield.scar");
                    ScarEngineConfig cr8 = cv7;
                    cr8.vacuum_kappa = -1.0f;
                    cr8.num_mos_experts = 8u;
                    cr8.mos_rank = 4u;
                    cr8.mos_top_k = 8u;
                    if (scar_build_crystal_model_v9(f_r8.path, &cr8, reinterpret_cast<const uint8_t*>(seed_corpus), strlen(seed_corpus)) != 0) {
                        v7_metal_finite = false;
                    }
                    ScarMmapView mvr8 = {nullptr, 0, -1, 0};
                    if (scar_mmap_open(f_r8.path, 1, &mvr8) == 0) {
                        uint8_t* br8 = static_cast<uint8_t*>(mvr8.base_ptr);
                        ScarFieldHeaderV9 hr8;
                        memcpy(&hr8, br8, sizeof(hr8));
                        ScarTensorDescV9* dr8 = reinterpret_cast<ScarTensorDescV9*>(br8 + hr8.desc_offset);
                        for (uint32_t i = 0u; i < hr8.num_descriptors; ++i) {
                            if (dr8[i].layer_id == static_cast<uint16_t>(SCAR_LID_FLOW_F_MOS_KG(0)) ||
                                dr8[i].layer_id == static_cast<uint16_t>(SCAR_LID_FLOW_W_MOS_KG(0))) {
                                dr8[i].gamma_scar = 8.0f;
                            } else if (dr8[i].layer_id == SCAR_LID_OUT_WORLD_ANCHORS ||
                                       dr8[i].layer_id == SCAR_LID_OUT_BUS_ANCHORS) {
                                memset(br8 + dr8[i].byte_offset, 0, static_cast<size_t>(dr8[i].byte_len));
                            } else if (dr8[i].layer_id == SCAR_LID_OUT_FORM_ANCHORS) {
                                memset(br8 + dr8[i].byte_offset, 0, 64u * sizeof(float));
                            }
                        }
                        scar_test_reseal_v9_crcs(br8, mvr8.byte_len);
                        scar_mmap_close(&mvr8);
                    } else {
                        v7_metal_finite = false;
                    }
                    ScarCpuEngine* c_r8 = nullptr;
                    ScarMetalEngine* m_r8 = nullptr;
                    if (scar_cpu_engine_load_mmap(f_r8.path, nullptr, &c_r8) != 0 ||
                        scar_metal_engine_load_zero_copy(f_r8.path, nullptr, &m_r8) != 0) {
                        v7_metal_finite = false;
                    } else {
                        ScarBusStateO1 sc_r8 = {}, sm_r8 = {};
                        if (scar_cpu_bus_state_init(c_r8, 1u, &sc_r8) != 0 ||
                            scar_metal_bus_state_init(m_r8, 1u, &sm_r8) != 0) {
                            v7_metal_finite = false;
                        } else {
                            std::vector<float> lc_r8(4u * 256u), lm_r8(4u * 256u), pc_r8(4u * 256u), pm_r8(4u * 256u);
                            uint8_t ac_r8[4] = {0, 0, 0, 0}, am_r8[4] = {0, 0, 0, 0};
                            const uint8_t sq_r8[4] = {'S', 'C', 'A', 'R'};
                            int rc_cr8 = scar_cpu_forward_sequence(c_r8, &sc_r8, sq_r8, 1u, 4u, lc_r8.data(), pc_r8.data(), ac_r8, nullptr);
                            int rc_mr8 = scar_metal_forward_sequence(m_r8, &sm_r8, sq_r8, 1u, 4u, lm_r8.data(), pm_r8.data(), am_r8, nullptr);
                            double cos_r8 = scar_test_cos_strict_f64(lc_r8.data(), lm_r8.data(), lc_r8.size());
                            if (rc_cr8 != 0 || rc_mr8 != 0 || !scar_isfinite_f64(cos_r8) ||
                                cos_r8 <= 0.999999 || ac_r8[0] == 0u || am_r8[0] == 0u || ac_r8[0] != am_r8[0]) {
                                v7_metal_finite = false;
                            }
                        }
                        scar_cpu_bus_state_free(&sc_r8);
                        scar_metal_bus_state_free(&sm_r8);
                    }
                    if (c_r8) scar_cpu_engine_free(c_r8);
                    if (m_r8) scar_metal_engine_free(m_r8);

                    /* V4-03, V4-07, & V4-08 Metal Zero-Copy Regressions:
                     * 1. Active cap_gain = 1.85f CPU <-> Metal forward + Ghost-Jump parity
                     * 2. Duplicate layer_id (-9), overlapping v9 tensor (-9), & overlapping USCARv2 (-11) rejected
                     * 3. V=1024 Metal Ghost-Jump + gj.d_world mismatch (-1) rejected */
                    ScopedTempFile f_v4_cg("v4_capgain_v1k", ".sfield.scar");
                    ScarEngineConfig cv4 = cv7;
                    cv4.vocab_size = 1024u;
                    if (scar_build_crystal_model_v9(f_v4_cg.path, &cv4, reinterpret_cast<const uint8_t*>(seed_corpus), strlen(seed_corpus)) != 0) {
                        v7_metal_finite = false;
                    }
                    {
                        ScarMmapView mvv4 = {nullptr, 0, -1, 0};
                        if (scar_mmap_open(f_v4_cg.path, 1, &mvv4) == 0) {
                            uint8_t* bv4 = static_cast<uint8_t*>(mvv4.base_ptr);
                            ScarFieldHeaderV9 hv4;
                            memcpy(&hv4, bv4, sizeof(hv4));
                            ScarTensorDescV9* dv4 = reinterpret_cast<ScarTensorDescV9*>(bv4 + hv4.desc_offset);
                            for (uint32_t i = 0u; i < hv4.num_descriptors; ++i) {
                                if (dv4[i].layer_id == SCAR_LID_HEAD_SCALARS) {
                                    float* hsv4 = reinterpret_cast<float*>(bv4 + dv4[i].byte_offset);
                                    hsv4[SCAR_HS_CAP_GAIN] = 1.85f;
                                }
                            }
                            scar_test_reseal_v9_crcs(bv4, mvv4.byte_len);
                            scar_mmap_close(&mvv4);
                        } else {
                            v7_metal_finite = false;
                        }
                    }
                    ScarCpuEngine* c_v4 = nullptr;
                    ScarMetalEngine* m_v4 = nullptr;
                    if (scar_cpu_engine_load_mmap(f_v4_cg.path, nullptr, &c_v4) != 0 ||
                        scar_metal_engine_load_zero_copy(f_v4_cg.path, nullptr, &m_v4) != 0) {
                        v7_metal_finite = false;
                    } else {
                        ScarBusStateO1 sc_v4 = {}, sm_v4 = {};
                        if (scar_cpu_bus_state_init(c_v4, 1u, &sc_v4) != 0 ||
                            scar_metal_bus_state_init(m_v4, 1u, &sm_v4) != 0) {
                            v7_metal_finite = false;
                        } else {
                            const uint8_t sq_v4[8] = {'S', 'C', 'A', 'R', 'V', '4', 'O', 'K'};
                            std::vector<float> lc_v4(8u * 1024u), lm_v4(8u * 1024u);
                            int rc_cv4 = scar_cpu_forward_sequence(c_v4, &sc_v4, sq_v4, 1u, 8u, lc_v4.data(), nullptr, nullptr, nullptr);
                            int rc_mv4 = scar_metal_forward_sequence(m_v4, &sm_v4, sq_v4, 1u, 8u, lm_v4.data(), nullptr, nullptr, nullptr);
                            double cos_v4 = scar_test_cos_strict_f64(lc_v4.data(), lm_v4.data(), lc_v4.size());
                            if (rc_cv4 != 0 || rc_mv4 != 0 || !scar_isfinite_f64(cos_v4) || cos_v4 <= 0.999999) {
                                v7_metal_finite = false;
                            }
                            VirtualGhostJumpDelta gj_bad_dw = {}, gj_ok_v4 = {};
                            if (scar_ghost_jump_init(&gj_bad_dw, 4u, 2u, 128u) != 0 ||
                                scar_ghost_jump_init(&gj_ok_v4, 4u, 2u, 64u) != 0) {
                                v7_metal_finite = false;
                            } else {
                                uint8_t gj_bytes_m[2] = {0, 0};
                                float gj_sc_m[4] = {0, 0, 0, 0};
                                if (scar_metal_speculative_ghost_jump(m_v4, &sm_v4, &gj_bad_dw, sq_v4, 8u, 0.20f, gj_bytes_m, gj_sc_m) >= 0 ||
                                    scar_metal_speculative_ghost_jump(m_v4, &sm_v4, &gj_ok_v4,  sq_v4, 8u, 0.20f, gj_bytes_m, gj_sc_m) != 0 ||
                                    gj_bytes_m[0] == 0u || !scar_isfinite_f32(gj_sc_m[0])) {
                                    v7_metal_finite = false;
                                }
                            }
                            scar_ghost_jump_free(&gj_bad_dw);
                            scar_ghost_jump_free(&gj_ok_v4);
                        }
                        scar_cpu_bus_state_free(&sc_v4);
                        scar_metal_bus_state_free(&sm_v4);
                    }
                    if (c_v4) scar_cpu_engine_free(c_v4);
                    if (m_v4) scar_metal_engine_free(m_v4);

                    /* V4-07 overlap & duplicate layer_id checks on Metal */
                    ScopedTempFile f_v4_ov("v4_overlap", ".sfield.scar");
                    scar_build_crystal_model_v9(f_v4_ov.path, &cv7, reinterpret_cast<const uint8_t*>(seed_corpus), strlen(seed_corpus));
                    {
                        ScarMmapView mvov = {nullptr, 0, -1, 0};
                        if (scar_mmap_open(f_v4_ov.path, 1, &mvov) == 0) {
                            uint8_t* bov = static_cast<uint8_t*>(mvov.base_ptr);
                            ScarFieldHeaderV9 hov;
                            memcpy(&hov, bov, sizeof(hov));
                            ScarTensorDescV9* dov = reinterpret_cast<ScarTensorDescV9*>(bov + hov.desc_offset);
                            dov[1].byte_offset = dov[0].byte_offset;
                            scar_test_reseal_v9_crcs(bov, mvov.byte_len);
                            scar_mmap_close(&mvov);
                        }
                        ScarMetalEngine* m_ov = nullptr;
                        if (scar_metal_engine_load_zero_copy(f_v4_ov.path, nullptr, &m_ov) != -9) {
                            v7_metal_finite = false;
                        }
                        if (m_ov) scar_metal_engine_free(m_ov);
                    }
                    /* V5-02: forged hdr.scar_rank (0 / 65535) vs descriptor rank must be rejected by Metal Zero-Copy */
                    {
                        ScopedTempFile f_v5_rk("v5_rank", ".sfield.scar");
                        scar_build_crystal_model_v9(f_v5_rk.path, &cv7, reinterpret_cast<const uint8_t*>(seed_corpus), strlen(seed_corpus));
                        ScarMetalEngine* m_rk = nullptr;
                        if (cv7.scar_rank == 0u || scar_metal_engine_load_zero_copy(f_v5_rk.path, nullptr, &m_rk) != 0) {
                            v7_metal_finite = false; /* positive control: genuine crystal must load */
                        }
                        if (m_rk) { scar_metal_engine_free(m_rk); m_rk = nullptr; }
                        const uint16_t forged_rk[2] = {0u, 65535u};
                        for (int fi = 0; fi < 2; ++fi) {
                            ScarMmapView mvrk = {nullptr, 0, -1, 0};
                            if (scar_mmap_open(f_v5_rk.path, 1, &mvrk) == 0) {
                                uint8_t* brk = static_cast<uint8_t*>(mvrk.base_ptr);
                                ScarFieldHeaderV9 hrk;
                                memcpy(&hrk, brk, sizeof(hrk));
                                hrk.scar_rank = forged_rk[fi];
                                memcpy(brk, &hrk, sizeof(hrk));
                                scar_test_reseal_v9_crcs(brk, mvrk.byte_len);
                                scar_mmap_close(&mvrk);
                            } else {
                                v7_metal_finite = false;
                            }
                            const int exp_rk_rc = (forged_rk[fi] == 0u) ? -8 : -9;
                            if (scar_metal_engine_load_zero_copy(f_v5_rk.path, nullptr, &m_rk) != exp_rk_rc) {
                                v7_metal_finite = false; /* scar_rank==0 rejected by ADV-03 header check (-8), mismatch by descriptor check (-9) */
                            }
                            if (m_rk) { scar_metal_engine_free(m_rk); m_rk = nullptr; }
                        }
                    }
                    ScopedTempFile f_v4_us("v4_overlap_us", ".uscar");
                    uscar_v2_create_file(f_v4_us.path, 64u, 64u, 4u, 8u, 4u);
                    {
                        ScarMmapView mvuo = {nullptr, 0, -1, 0};
                        if (scar_mmap_open(f_v4_us.path, 1, &mvuo) == 0) {
                            uint8_t* buo = static_cast<uint8_t*>(mvuo.base_ptr);
                            UScarHeaderV2 uho;
                            memcpy(&uho, buo, sizeof(uho));
                            UScarBucketDirEntry* udo = reinterpret_cast<UScarBucketDirEntry*>(buo + uho.dir_offset);
                            udo[0].dual_poles_off = udo[0].poles_block_off + 64ULL;
                            scar_test_reseal_uscar_v2_crcs(buo, mvuo.byte_len);
                            scar_mmap_close(&mvuo);
                        }
                        ScarMetalEngine* m_uov = nullptr;
                        if (scar_metal_engine_load_zero_copy(f_ok_sf.path, f_v4_us.path, &m_uov) != -11) {
                            v7_metal_finite = false;
                        }
                        if (m_uov) scar_metal_engine_free(m_uov);
                    }
                }
            }

            scar_cpu_bus_state_free(&sc300);
            scar_metal_bus_state_free(&sm300);
            scar_cpu_engine_free(ec300);
            scar_metal_engine_free(em300);

            printf("[Gate 14] V3-03 V=300 token256(p_m=%.4f, act_c=%u, act_m=%u) | V3..V7 bad_dim=(%d,%d) bad_ptr=%d lean_tit=%d opt3d=%d bad_bt=%d bad_usc=%d qkv196_cos=%.7f nan_tau=%d nan_hs=%d v7_fin=%d\n",
                   prb_m300[256], (unsigned)act_c300[0], (unsigned)act_m300[0],
                   rc_bad_dim, rc_bad_gj, rc_bad_ptr, rc_lean_vs_tit, rc_bad_opt3d, rc_bad_bt, rc_bad_usc, cos_qkv196, rc_nan_tau, rc_nan_hs, v7_metal_finite ? 1 : 0);

            if (rc_c300 != 0 || rc_m300 != 0 || !scar_isfinite_f32(prb_m300[256]) || prb_m300[256] <= 0.90f ||
                act_c300[0] != 1u || act_m300[0] != 1u ||
                rc_bad_dim >= 0 || rc_bad_gj >= 0 || rc_bad_ptr >= 0 ||
                rc_lean_vs_tit >= 0 || rc_bad_opt3d != -9 || rc_bad_bt >= 0 || rc_bad_usc >= 0 ||
                !scar_isfinite_f64(cos_qkv196) || cos_qkv196 <= 0.999999 || rc_nan_tau != -9 || rc_nan_hs != -9 || !v7_metal_finite) {
                fprintf(stderr, "FAIL: Gate 14 V3-03/V3-14/V4 Metal verification failed!\n");
                scar_metal_engine_free(m_eng); scar_cpu_engine_free(c_eng);
                unlink(sfield_path); unlink(uscar_path);
                return 50;
            }
        }

        /* ====================================================================
         * Gate 15: Round-2 Peer-Review Regressions (JIT #include, Unaligned Ranks,
         *          Ghost-Jump ProperTime SO(2) + V=4 K_br=8, & USCARv2 Bijection)
         * ==================================================================== */
        {
            bool ok_15a = true, ok_15b = true, ok_15c = true;

            /* 15a. SCAR_METAL_FORCE_JIT=1 runtime MSL source compilation (#include "scar_math_2e_core.inc")
             *      + unaligned scar_rank=5, mos_rank=3 promoted 64 -> 128 Zero-Copy parity */
            ScopedTempFile f_r53_src("r2_rank53_src", ".sfield.scar");
            ScopedTempFile f_r53_prm("r2_rank53_prm", ".sfield.scar");
            ScarEngineConfig cr53;
            scar_lean_default_config(&cr53, 64u);
            cr53.scar_rank = 5u;
            cr53.mos_rank  = 3u;
            if (scar_build_crystal_model_v9(f_r53_src.path, &cr53,
                    reinterpret_cast<const uint8_t*>(seed_corpus), strlen(seed_corpus)) != 0 ||
                scar_promote_and_grow_v9(f_r53_src.path, f_r53_prm.path,
                    128u, 128u, 128u, 64u, 2u, 8u, 2u, 1, 0) != 0) {
                ok_15a = false;
            } else {
                ScarMmapView mvr53 = {nullptr, 0, -1, 0};
                if (scar_mmap_open(f_r53_prm.path, 0, &mvr53) == 0) {
                    const uint8_t* br53 = static_cast<const uint8_t*>(mvr53.base_ptr);
                    ScarFieldHeaderV9 hr53;
                    memcpy(&hr53, br53, sizeof(hr53));
                    const ScarTensorDescV9* dr53 = reinterpret_cast<const ScarTensorDescV9*>(br53 + hr53.desc_offset);
                    bool seen_mos3 = false;
                    for (uint32_t i = 0u; i < hr53.num_descriptors; ++i) {
                        if (dr53[i].layer_id == SCAR_LID_FLOW_F_MOS_U(0u) && dr53[i].rank == 3u && dr53[i].rows == 8u * 3u) {
                            seen_mos3 = true;
                        }
                    }
                    if (hr53.scar_rank != 5u || !seen_mos3) ok_15a = false;
                    scar_mmap_close(&mvr53);
                } else {
                    ok_15a = false;
                }

                setenv("SCAR_METAL_FORCE_JIT", "1", 1);
                ScarCpuEngine* ec53 = nullptr;
                ScarMetalEngine* em53 = nullptr;
                int rc_c53 = scar_cpu_engine_load_mmap(f_r53_prm.path, nullptr, &ec53);
                int rc_m53 = scar_metal_engine_load_zero_copy(f_r53_prm.path, nullptr, &em53);
                unsetenv("SCAR_METAL_FORCE_JIT");
                if (rc_c53 != 0 || rc_m53 != 0 || ec53 == nullptr || em53 == nullptr) {
                    ok_15a = false;
                } else {
                    ScarBusStateO1 sc53 = {}, sm53 = {};
                    scar_cpu_bus_state_init(ec53, 1u, &sc53);
                    scar_metal_bus_state_init(em53, 1u, &sm53);
                    const uint8_t sq53[12] = {'R', 'A', 'N', 'K', '5', 'M', 'O', 'S', '3', 'J', 'I', 'T'};
                    std::vector<float> lc53(12u * 256u), lm53(12u * 256u);
                    if (scar_cpu_forward_sequence(ec53, &sc53, sq53, 1u, 12u, lc53.data(), nullptr, nullptr, nullptr) != 0 ||
                        scar_metal_forward_sequence(em53, &sm53, sq53, 1u, 12u, lm53.data(), nullptr, nullptr, nullptr) != 0 ||
                        cosine_similarity_ns_f32(lc53.data(), lm53.data(), 1u, 12u, 256u) <= 0.99999) {
                        ok_15a = false;
                    }
                    scar_cpu_bus_state_free(&sc53);
                    scar_metal_bus_state_free(&sm53);
                }
                if (ec53) scar_cpu_engine_free(ec53);
                if (em53) scar_metal_engine_free(em53);
            }

            /* 15b. Metal Ghost-Jump ProperTime SO(2) + V=4, K_br=8 finite fallback (zero -FLT_MAX, non-mutating) */
            ScopedTempFile f_gj4("r2_gj_v4_pt", ".sfield.scar");
            ScarEngineConfig cgj4;
            scar_default_config(&cgj4, 64u);
            cgj4.vocab_size               = 4u;
            cgj4.enable_proper_time_phase = 1u;
            cgj4.vacuum_kappa             = 0.0f;
            if (scar_build_crystal_model_v9(f_gj4.path, &cgj4,
                    reinterpret_cast<const uint8_t*>(seed_corpus), strlen(seed_corpus)) != 0) {
                ok_15b = false;
            } else {
                ScarMetalEngine* em4 = nullptr;
                if (scar_metal_engine_load_zero_copy(f_gj4.path, nullptr, &em4) != 0 || em4 == nullptr) {
                    ok_15b = false;
                } else {
                    ScarBusStateO1 sm4 = {};
                    scar_metal_bus_state_init(em4, 1u, &sm4);
                    VirtualGhostJumpDelta gj_m = {};
                    scar_ghost_jump_init(&gj_m, 8u, 2u, 64u);
                    const uint8_t pref4[4] = {1u, 2u, 3u, 1u};
                    uint8_t bm0[2] = {}, bm1[2] = {};
                    float sc_m0[8] = {}, sc_m1[8] = {};

                    sm4.proper_time[0] = 0.0f;
                    if (scar_metal_speculative_ghost_jump(em4, &sm4, &gj_m, pref4, 4u, 0.20f, bm0, sc_m0) != 0 ||
                        bm0[0] == 0u || sm4.proper_time[0] != 0.0f) {
                        ok_15b = false;
                    }

                    sm4.proper_time[0] = 3.5f;
                    if (scar_metal_speculative_ghost_jump(em4, &sm4, &gj_m, pref4, 4u, 0.20f, bm1, sc_m1) != 0 ||
                        bm1[0] == 0u || sm4.proper_time[0] != 3.5f) {
                        ok_15b = false;
                    }

                    float max_pt_delta = 0.0f;
                    for (int k = 0; k < 8; ++k) {
                        if (!scar_isfinite_f32(sc_m0[k]) || sc_m0[k] <= -1.0e10f ||
                            !scar_isfinite_f32(sc_m1[k]) || sc_m1[k] <= -1.0e10f) {
                            ok_15b = false;
                        }
                        max_pt_delta = fmaxf(max_pt_delta, fabsf(sc_m1[k] - sc_m0[k]));
                    }
                    if (max_pt_delta <= 1.0e-5f) {
                        ok_15b = false;
                    }

                    scar_ghost_jump_free(&gj_m);
                    scar_metal_bus_state_free(&sm4);
                }
                if (em4) scar_metal_engine_free(em4);
            }

            /* 15c. USCARv2 unwiped r_eff==0 & duplicate wiped slot_meta_ids rejected (-11) on Metal */
            ScopedTempFile f_ok_m15("r2_ok_sf15", ".sfield.scar");
            ScopedTempFile f_us_m15("r2_bad_us15", ".uscar");
            ScarEngineConfig c15;
            scar_default_config(&c15, 64u);
            if (scar_build_crystal_model_v9(f_ok_m15.path, &c15, nullptr, 0u) != 0 ||
                uscar_v2_create_file(f_us_m15.path, 64u, 64u, 4u, 8u, 4u) != 0) {
                ok_15c = false;
            } else {
                ScarMmapView mvu15 = {nullptr, 0, -1, 0};
                if (scar_mmap_open(f_us_m15.path, 1, &mvu15) == 0) {
                    float k15[8 * 64], v15[8 * 64];
                    scar_build_harmonic_unit_frame_f32(k15, 8, 64, 911ULL);
                    scar_build_harmonic_unit_frame_f32(v15, 8, 64, 912ULL);
                    int rc_m0 = uscar_v2_mint_rrr_cartridge(&mvu15, 501ULL, k15, v15, 8, 4u, 1e-4f, 0.05f);
                    int rc_m1 = uscar_v2_mint_rrr_cartridge(&mvu15, 502ULL, k15 + 64, v15 + 64, 7, 4u, 1e-4f, 0.05f);
                    int rc_w1 = uscar_v2_wipe_gdpr_0x00(&mvu15, 502ULL);
                    if (rc_m0 != 0 || rc_m1 != 0 || rc_w1 != 0) ok_15c = false;
                    uint32_t m0 = 0u;
                    uint32_t m1 = 1u;

                    uint8_t* bu15 = static_cast<uint8_t*>(mvu15.base_ptr);
                    UScarHeaderV2 hu15;
                    memcpy(&hu15, bu15, sizeof(hu15));
                    UScarCartridgeMeta* mt15 = reinterpret_cast<UScarCartridgeMeta*>(bu15 + hu15.meta_offset);
                    uint16_t sv_r = mt15[m0].r_eff;
                    uint32_t sv_c = mt15[m0].slot_crc32;
                    mt15[m0].r_eff = 0u; /* preserve valid non-zero slot_crc32 so r_eff==0 check itself triggers! */
                    scar_test_reseal_uscar_v2_crcs(bu15, mvu15.byte_len);
                    scar_mmap_close(&mvu15);

                    ScarMetalEngine* em_bad_r0 = nullptr;
                    if (scar_metal_engine_load_zero_copy(f_ok_m15.path, f_us_m15.path, &em_bad_r0) != -11) {
                        ok_15c = false;
                    }
                    if (em_bad_r0) scar_metal_engine_free(em_bad_r0);

                    if (scar_mmap_open(f_us_m15.path, 1, &mvu15) == 0) {
                        bu15 = static_cast<uint8_t*>(mvu15.base_ptr);
                        memcpy(&hu15, bu15, sizeof(hu15));
                        mt15 = reinterpret_cast<UScarCartridgeMeta*>(bu15 + hu15.meta_offset);
                        UScarBucketDirEntry* dr15 = reinterpret_cast<UScarBucketDirEntry*>(bu15 + hu15.dir_offset);
                        mt15[m0].r_eff = sv_r;
                        uint32_t* sm15 = reinterpret_cast<uint32_t*>(
                            bu15 + dr15[mt15[m1].bucket_id].self_gain_off + (size_t)hu15.max_leaf_cap * sizeof(float));
                        sm15[mt15[m1].local_slot] = m0; /* duplicate meta_id! */
                        scar_test_reseal_uscar_v2_crcs(bu15, mvu15.byte_len);
                        scar_mmap_close(&mvu15);
                    } else {
                        ok_15c = false;
                    }
                    ScarMetalEngine* em_bad_dup = nullptr;
                    if (scar_metal_engine_load_zero_copy(f_ok_m15.path, f_us_m15.path, &em_bad_dup) != -11) {
                        ok_15c = false;
                    }
                    if (em_bad_dup) scar_metal_engine_free(em_bad_dup);

                    /* R3: Active slot_crc32==0 & non-zero wiped payload (-11) + corrupted v9 tensor_crc32 (-9) */
                    if (scar_mmap_open(f_us_m15.path, 1, &mvu15) == 0) {
                        bu15 = static_cast<uint8_t*>(mvu15.base_ptr);
                        memcpy(&hu15, bu15, sizeof(hu15));
                        mt15 = reinterpret_cast<UScarCartridgeMeta*>(bu15 + hu15.meta_offset);
                        UScarBucketDirEntry* dr15 = reinterpret_cast<UScarBucketDirEntry*>(bu15 + hu15.dir_offset);
                        uint32_t* sm15 = reinterpret_cast<uint32_t*>(
                            bu15 + dr15[mt15[m1].bucket_id].self_gain_off + (size_t)hu15.max_leaf_cap * sizeof(float));
                        sm15[mt15[m1].local_slot] = m1;
                        mt15[m0].slot_crc32 = 0u; /* active slot_crc32 == 0 bypass attempt! */
                        scar_test_reseal_uscar_v2_crcs(bu15, mvu15.byte_len);
                        scar_mmap_close(&mvu15);
                    } else {
                        ok_15c = false;
                    }
                    ScarMetalEngine* em_bad_scrc0 = nullptr;
                    if (scar_metal_engine_load_zero_copy(f_ok_m15.path, f_us_m15.path, &em_bad_scrc0) != -11) {
                        ok_15c = false;
                    }
                    if (em_bad_scrc0) scar_metal_engine_free(em_bad_scrc0);

                    if (scar_mmap_open(f_us_m15.path, 1, &mvu15) == 0) {
                        bu15 = static_cast<uint8_t*>(mvu15.base_ptr);
                        memcpy(&hu15, bu15, sizeof(hu15));
                        mt15 = reinterpret_cast<UScarCartridgeMeta*>(bu15 + hu15.meta_offset);
                        mt15[m0].slot_crc32 = sv_c;
                        bu15[mt15[m1].pole_off] = 0x7Fu; /* non-0x00 residual inside GDPR wiped slot! */
                        scar_test_reseal_uscar_v2_crcs(bu15, mvu15.byte_len);
                        scar_mmap_close(&mvu15);
                    } else {
                        ok_15c = false;
                    }
                    ScarMetalEngine* em_bad_wipe_nz = nullptr;
                    if (scar_metal_engine_load_zero_copy(f_ok_m15.path, f_us_m15.path, &em_bad_wipe_nz) != -11) {
                        ok_15c = false;
                    }
                    if (em_bad_wipe_nz) scar_metal_engine_free(em_bad_wipe_nz);

                    ScarMmapView mv_tc15 = {nullptr, 0, -1, 0};
                    if (scar_mmap_open(f_ok_m15.path, 1, &mv_tc15) == 0) {
                        uint8_t* btc15 = static_cast<uint8_t*>(mv_tc15.base_ptr);
                        ScarFieldHeaderV9 htc15;
                        memcpy(&htc15, btc15, sizeof(htc15));
                        ScarTensorDescV9* dtc15 = reinterpret_cast<ScarTensorDescV9*>(btc15 + htc15.desc_offset);
                        dtc15[0].tensor_crc32 ^= 0x1u;
                        scar_test_reseal_v9_hdr_payload_only(btc15, mv_tc15.byte_len);
                        scar_mmap_close(&mv_tc15);
                    } else {
                        ok_15c = false;
                    }
                    ScarMetalEngine* em_bad_tcrc = nullptr;
                    if (scar_metal_engine_load_zero_copy(f_ok_m15.path, nullptr, &em_bad_tcrc) != -9) {
                        ok_15c = false;
                    }
                    if (em_bad_tcrc) scar_metal_engine_free(em_bad_tcrc);
                } else {
                    ok_15c = false;
                }
            }

            bool r2_ok = ok_15a && ok_15b && ok_15c;
            printf("[Gate 15] Round-2 Metal JIT+rank(5,3)=%d | GhostJump(SO2,V=4,K=8)=%d | USCARv2 bijection=%d\n",
                   ok_15a ? 1 : 0, ok_15b ? 1 : 0, ok_15c ? 1 : 0);
            if (!r2_ok) {
                fprintf(stderr, "FAIL: Gate 15 Round-2 Metal regressions failed!\n");
                scar_metal_engine_free(m_eng); scar_cpu_engine_free(c_eng);
                unlink(sfield_path); unlink(uscar_path);
                return 51;
            }
        }

        /* ====================================================================
         * GATE 16 (Wave 1): Sovereign Canonical Tsallis-1.5 L_FY Evaluator on Apple Metal Zero-Copy
         * ==================================================================== */
        {
            ScopedTempFile g16_sh("g16_eval", ".scarshard");
            std::vector<uint8_t> g16_corp(2048u);
            const char* g16_txt =
                "Apple Metal Zero-Copy Canonical Evaluation: Tsallis-1.5 Fenchel-Young spherical cap loss, "
                "continuous multi-window O(1) SCache streaming, 0x00 vacuum abstention, and GhostJump LCS.\n";
            size_t g16_tlen = strlen(g16_txt);
            for (size_t i = 0u; i < g16_corp.size(); ++i) {
                g16_corp[i] = static_cast<uint8_t>(g16_txt[i % g16_tlen]);
            }
            for (size_t i = 20u; i < g16_corp.size(); i += 64u) {
                g16_corp[i] = 0x00u; /* explicit 0x00 OOC targets */
            }
            if (scar_shard_pack_utf8(g16_sh.path, g16_corp.data(), g16_corp.size(), 256u) != 0) {
                scar_metal_engine_free(m_eng); scar_cpu_engine_free(c_eng);
                unlink(sfield_path); unlink(uscar_path);
                return 52;
            }
            ScarMmapView sh16 = {nullptr, 0, -1, 0};
            if (scar_mmap_open(g16_sh.path, 0, &sh16) != 0) {
                scar_metal_engine_free(m_eng); scar_cpu_engine_free(c_eng);
                unlink(sfield_path); unlink(uscar_path);
                return 52;
            }
            ScarCanonicalEvalConfig ecfg16;
            scar_canonical_eval_default_config(&ecfg16);
            ecfg16.batch_size     = 2u;
            ecfg16.seq_len        = 64u;
            ecfg16.num_windows    = 3u;
            ecfg16.ghost_branches = 3u;
            ecfg16.ghost_horizon  = 4u;

            ScarCanonicalEvalReport r_cpu = {}, r_mtl = {}, r_mtl2 = {};
            int rc_c16 = scar_cpu_evaluate_canonical(sfield_path, uscar_path, &sh16, &sh16, &ecfg16, &r_cpu);
            int rc_m16 = scar_metal_evaluate_canonical(sfield_path, uscar_path, &sh16, &sh16, &ecfg16, &r_mtl);
            size_t alloc_after_1 = scar_metal_allocated_bytes(m_eng);
            ecfg16.num_windows = 6u;
            int rc_m16_2 = scar_metal_evaluate_canonical(sfield_path, uscar_path, &sh16, &sh16, &ecfg16, &r_mtl2);
            size_t alloc_after_2 = scar_metal_allocated_bytes(m_eng);
            scar_mmap_close(&sh16);

            const uint64_t exp_t16 = (uint64_t)2u * ((uint64_t)3u * 64ULL - 1ULL);
            bool g16_ok = (rc_c16 == 0 && rc_m16 == 0 && rc_m16_2 == 0 &&
                           r_mtl.backend_used == SCAR_EVAL_BACKEND_METAL &&
                           r_mtl.zero_copy_verified == 1 &&
                           r_mtl.scache_delta_bytes == 0u &&
                           r_mtl2.scache_delta_bytes == 0u &&
                           r_mtl2.scache_bytes_wN == r_mtl.scache_bytes_wN &&
                           alloc_after_2 <= alloc_after_1 + (256ULL * 1024ULL) &&
                           r_mtl.scache_bytes_w1 > 0u &&
                           r_mtl.scache_bytes_wN == r_mtl.scache_bytes_w1 &&
                           r_mtl.total_in_cone_targets + r_mtl.total_ooc_targets == exp_t16 &&
                           r_mtl.total_in_cone_targets == r_cpu.total_in_cone_targets &&
                           r_mtl.total_ooc_targets == r_cpu.total_ooc_targets &&
                           r_mtl.total_ooc_targets > 0ULL &&
                           r_mtl.total_compacted_pulses == r_cpu.total_compacted_pulses &&
                           r_mtl.uscar_active_cartridges == r_cpu.uscar_active_cartridges &&
                           r_mtl.uscar_active_cartridges >= 1u &&
                           std::isfinite(r_mtl.loss_fy_stream) && std::isfinite(r_mtl.loss_fy_reset) &&
                           std::isfinite(r_mtl.loss_vac_fy) &&
                           std::fabs(r_mtl.loss_fy_stream - r_cpu.loss_fy_stream) < 1e-3 &&
                           std::fabs(r_mtl.loss_fy_reset  - r_cpu.loss_fy_reset)  < 1e-3 &&
                           std::fabs(r_mtl.loss_vac_fy    - r_cpu.loss_vac_fy)    < 1e-3 &&
                           r_mtl.ghost_gen_bytes == 16u &&
                           r_mtl.ghost_max_lcs_bytes <= r_mtl.ghost_gen_bytes);

            /* Tampered shard must fail closed on Metal evaluator too */
            {
                ScarMmapView sh16_rw = {nullptr, 0, -1, 0};
                if (scar_mmap_open(g16_sh.path, 1, &sh16_rw) == 0) {
                    static_cast<uint8_t*>(sh16_rw.base_ptr)[sh16_rw.byte_len - 1u] ^= 0xFFu;
                    scar_mmap_close(&sh16_rw);
                }
                if (scar_mmap_open(g16_sh.path, 0, &sh16) == 0) {
                    ScarCanonicalEvalReport r_bad = {};
                    if (scar_metal_evaluate_canonical(sfield_path, uscar_path, &sh16, nullptr, &ecfg16, &r_bad) == 0) {
                        g16_ok = false;
                    }
                    scar_mmap_close(&sh16);
                } else {
                    g16_ok = false;
                }
            }
            printf("[Gate 16] Metal Canonical Eval (Wave 1): zero_copy=%d | L_FY_stream=%.5f (cpu=%.5f) | L_FY_reset=%.5f | F2=%.2fx | USCAR=%u | LCS=%u/%u B | delta=%zu B\n",
                   r_mtl.zero_copy_verified, r_mtl.loss_fy_stream, r_cpu.loss_fy_stream, r_mtl.loss_fy_reset,
                   r_mtl.f2_compression_ratio, r_mtl.uscar_active_cartridges,
                   r_mtl.ghost_max_lcs_bytes, r_mtl.ghost_gen_bytes, r_mtl.scache_delta_bytes);
            if (!g16_ok) {
                fprintf(stderr, "FAIL: Gate 16 Metal Canonical Evaluator failed!\n");
                scar_metal_engine_free(m_eng); scar_cpu_engine_free(c_eng);
                unlink(sfield_path); unlink(uscar_path);
                return 52;
            }
        }

        /* ====================================================================
         * GATE 17 (Wave 2): Unified Scar Operator on MIX_W, MIX_F, POINT3D_VEL
         *                   (r_s=5), Pure-Scar Mixer Activation, Orphan Rejection,
         *                   & Legacy d1024 Zero-Copy Compat
         * ==================================================================== */
        {
            ScopedTempFile g17_f("g17_wave2", ".sfield.scar");
            ScarEngineConfig cfg17;
            scar_default_config(&cfg17, 128u);
            cfg17.num_cycles      = 2u;
            cfg17.scar_rank       = 5u;
            cfg17.enable_point_3d = 1u;
            if (scar_build_crystal_model_v9(g17_f.path, &cfg17,
                                            reinterpret_cast<const uint8_t*>(seed_corpus), strlen(seed_corpus)) != 0) {
                scar_metal_engine_free(m_eng); scar_cpu_engine_free(c_eng);
                unlink(sfield_path); unlink(uscar_path);
                return 53;
            }

            std::vector<uint8_t> seq17;
            fill_nonsingular_seq(seq17, 2u, 64u, 1717ULL);
            std::vector<float> zw17(128u);
            scar_build_harmonic_unit_frame_f32(zw17.data(), 1, 128, 1729ULL);

            /* 17A: Baseline r_s=5 Titan forward + PointScarFlow 3D parity */
            double cos_fwd17 = 0.0, cos_3d17 = 0.0;
            bool ok_17a = false;
            {
                ScarCpuEngine*   c17 = nullptr;
                ScarMetalEngine* m17 = nullptr;
                if (scar_cpu_engine_load_mmap(g17_f.path, nullptr, &c17) == 0 &&
                    scar_metal_engine_load_zero_copy(g17_f.path, nullptr, &m17) == 0) {
                    ScarBusStateO1 cs17 = {}, ms17 = {};
                    scar_cpu_bus_state_init(c17, 2u, &cs17);
                    scar_metal_bus_state_init(m17, 2u, &ms17);
                    std::vector<float> cl(2u * 64u * 256u), ml(2u * 64u * 256u);
                    std::vector<uint8_t> ca(2u * 64u), ma(2u * 64u);
                    uint32_t npc = 0u, npm = 0u;
                    int rfc = scar_cpu_forward_sequence(c17, &cs17, seq17.data(), 2u, 64u, cl.data(), nullptr, ca.data(), &npc);
                    int rfm = scar_metal_forward_sequence(m17, &ms17, seq17.data(), 2u, 64u, ml.data(), nullptr, ma.data(), &npm);
                    cos_fwd17 = cosine_similarity_ns_f32(cl.data(), ml.data(), 2u, 64u, 256u);
                    uint32_t act_m = 0u;
                    for (size_t i = 0u; i < ca.size(); ++i) if (ca[i] == ma[i]) ++act_m;

                    std::vector<float> xyz_c(256u * 3u), xyz_m(256u * 3u);
                    int r3c = scar_cpu_point_flow_3d_infer(c17, zw17.data(), 256u, 4u, xyz_c.data());
                    int r3m = scar_metal_point_flow_3d_infer(m17, zw17.data(), 256u, 4u, xyz_m.data());
                    cos_3d17 = scar_test_cos_strict_f64(xyz_c.data(), xyz_m.data(), xyz_c.size());
                    ok_17a = (rfc == 0 && rfm == 0 && r3c == 0 && r3m == 0 &&
                              npc == npm && act_m == ca.size() &&
                              scar_test_all_finite_f32(ml.data(), ml.size()) && scar_test_all_finite_f32(xyz_m.data(), xyz_m.size()) &&
                              cos_fwd17 > 0.99999 && cos_3d17 > 0.99999);
                    scar_cpu_bus_state_free(&cs17);
                    scar_metal_bus_state_free(&ms17);
                }
                if (c17) scar_cpu_engine_free(c17);
                if (m17) scar_metal_engine_free(m17);
            }

            /* 17B: Pure-scar mixer activation (tau_base=0.0f, gamma_scar=0.50f vs 0.0f) CPU vs Metal parity */
            double cos_scar17 = 0.0;
            float scar_delta17 = 0.0f;
            bool ok_17b = false;
            {
                std::vector<float> ml_off(2u * 64u * 256u), ml_on(2u * 64u * 256u), cl_on(2u * 64u * 256u);
                for (int pass = 0; pass < 2; ++pass) {
                    ScarMmapView rw = {nullptr, 0, -1, 0};
                    if (scar_mmap_open(g17_f.path, 1, &rw) == 0) {
                        uint8_t* b = static_cast<uint8_t*>(rw.base_ptr);
                        ScarFieldHeaderV9 h;
                        memcpy(&h, b, sizeof(h));
                        ScarTensorDescV9* ds = reinterpret_cast<ScarTensorDescV9*>(b + h.desc_offset);
                        for (uint32_t i = 0u; i < h.num_descriptors; ++i) {
                            if (ds[i].layer_id == (uint16_t)SCAR_LID_MIX_W_E8(0) ||
                                ds[i].layer_id == (uint16_t)SCAR_LID_MIX_F_E8(0)) {
                                ds[i].tau_base   = 0.0f;
                                ds[i].gamma_scar = (pass == 0) ? 0.0f : 0.50f;
                            }
                        }
                        scar_test_reseal_v9_crcs(b, rw.byte_len);
                        scar_mmap_close(&rw);
                    }
                    ScarCpuEngine*   ce = nullptr;
                    ScarMetalEngine* me = nullptr;
                    if (scar_cpu_engine_load_mmap(g17_f.path, nullptr, &ce) == 0 &&
                        scar_metal_engine_load_zero_copy(g17_f.path, nullptr, &me) == 0) {
                        ScarBusStateO1 cs = {}, ms = {};
                        scar_cpu_bus_state_init(ce, 2u, &cs);
                        scar_metal_bus_state_init(me, 2u, &ms);
                        if (pass == 0) {
                            scar_metal_forward_sequence(me, &ms, seq17.data(), 2u, 64u, ml_off.data(), nullptr, nullptr, nullptr);
                        } else {
                            int r1 = scar_cpu_forward_sequence(ce, &cs, seq17.data(), 2u, 64u, cl_on.data(), nullptr, nullptr, nullptr);
                            int r2 = scar_metal_forward_sequence(me, &ms, seq17.data(), 2u, 64u, ml_on.data(), nullptr, nullptr, nullptr);
                            cos_scar17 = cosine_similarity_ns_f32(cl_on.data(), ml_on.data(), 2u, 64u, 256u);
                            for (size_t i = 0u; i < ml_on.size(); ++i) {
                                float d = fabsf(ml_on[i] - ml_off[i]);
                                if (d > scar_delta17) scar_delta17 = d;
                            }
                            ok_17b = (r1 == 0 && r2 == 0 && cos_scar17 > 0.99999 && scar_delta17 > 1e-4f);
                        }
                        scar_cpu_bus_state_free(&cs);
                        scar_metal_bus_state_free(&ms);
                    }
                    if (ce) scar_cpu_engine_free(ce);
                    if (me) scar_metal_engine_free(me);
                }
            }

            /* 17C: Adversarial -9 rejections (missing MIX_W_TA(0) when rank==5 & orphan POINT3D_VEL_TA) */
            bool ok_17c = true;
            {
                std::vector<uint8_t> base17;
                {
                    ScarMmapView mv = {nullptr, 0, -1, 0};
                    if (scar_mmap_open(g17_f.path, 0, &mv) == 0) {
                        base17.assign(static_cast<const uint8_t*>(mv.base_ptr),
                                      static_cast<const uint8_t*>(mv.base_ptr) + mv.byte_len);
                        scar_mmap_close(&mv);
                    } else {
                        ok_17c = false;
                    }
                }
                for (int mode = 0; mode < 2 && ok_17c; ++mode) {
                    std::vector<uint8_t> mut = base17;
                    ScarFieldHeaderV9 h;
                    memcpy(&h, mut.data(), sizeof(h));
                    ScarTensorDescV9* ds = reinterpret_cast<ScarTensorDescV9*>(mut.data() + h.desc_offset);
                    if (mode == 1) h.flags &= ~static_cast<uint32_t>(SCAR_SFIELD_FLAG_HAS_3D);
                    uint32_t out_n = 0u;
                    for (uint32_t i = 0u; i < h.num_descriptors; ++i) {
                        uint16_t lid = ds[i].layer_id;
                        if (mode == 0 && lid == (uint16_t)SCAR_LID_MIX_W_TA(0)) continue;
                        if (mode == 1 && (lid == (uint16_t)SCAR_LID_POINT3D_VEL_E8 ||
                                          lid == (uint16_t)SCAR_LID_POINT3D_POLES ||
                                          lid == (uint16_t)SCAR_LID_POINT3D_VEL_TB)) continue;
                        ds[out_n++] = ds[i];
                    }
                    memset(&ds[out_n], 0, (size_t)(h.num_descriptors - out_n) * sizeof(ScarTensorDescV9));
                    h.num_descriptors = out_n;
                    memcpy(mut.data(), &h, sizeof(h));
                    scar_test_reseal_v9_crcs(mut.data(), mut.size());

                    ScopedTempFile mf("g17_bad", ".sfield.scar");
                    FILE* fp = fopen(mf.path, "wb");
                    if (!fp || fwrite(mut.data(), 1u, mut.size(), fp) != mut.size()) {
                        if (fp) fclose(fp);
                        ok_17c = false;
                        break;
                    }
                    fclose(fp);
                    ScarMetalEngine* mb = nullptr;
                    int rcb = scar_metal_engine_load_zero_copy(mf.path, nullptr, &mb);
                    if (mb) scar_metal_engine_free(mb);
                    if (rcb != -9 || mb != nullptr) ok_17c = false;
                }
            }

            /* 17D: Live legacy d1024 Zero-Copy forward compatibility (if crystal exists locally) */
            bool ok_17d = true;
            const char* live_leg17 = "artifacts/scar_titan_colab/scar_titan_d1024_autogrow.sfield.scar";
            if (access(live_leg17, R_OK) != 0) {
                live_leg17 = "../artifacts/scar_titan_colab/scar_titan_d1024_autogrow.sfield.scar";
            }
            if (access(live_leg17, R_OK) == 0) {
                bool is_lfs_ptr = false;
                FILE* fl17 = fopen(live_leg17, "rb");
                if (fl17 != nullptr) {
                    char hdr42[42];
                    size_t nr = fread(hdr42, 1u, sizeof(hdr42), fl17);
                    fclose(fl17);
                    if (nr == sizeof(hdr42) && memcmp(hdr42, "version https://git-lfs.github.com/spec/v1", 42u) == 0) {
                        is_lfs_ptr = true;
                    }
                }
                if (!is_lfs_ptr) {
                    /* SCARFD10 pure-native contract: legacy SCARFDv9 on disk must fail closed cleanly (-6) without mutation */
                    ScarMetalEngine* mlive = nullptr;
                    int lrc = scar_metal_engine_load_zero_copy(live_leg17, nullptr, &mlive);
                    ok_17d = (lrc != 0 && mlive == nullptr);
                    if (mlive) scar_metal_engine_free(mlive);
                } else {
                    printf("[Gate 17D] [SKIP] %s is a Git-LFS pointer stub (optional live legacy check skipped)\n", live_leg17);
                }
            } else {
                printf("[Gate 17D] [SKIP] Optional live legacy crystal not present locally (skipped)\n");
            }

            printf("[Gate 17] Wave 2 Unified Scar Metal (r=5): fwd_cos=%.7f | 3d_cos=%.7f | pure_scar_cos=%.7f (delta=%.3e) | neg=%d | legacy=%d\n",
                   cos_fwd17, cos_3d17, cos_scar17, scar_delta17, ok_17c ? 1 : 0, ok_17d ? 1 : 0);
            if (!(ok_17a && ok_17b && ok_17c && ok_17d)) {
                fprintf(stderr, "FAIL: Gate 17 Wave 2 Metal Unified Scar verification failed!\n");
                scar_metal_engine_free(m_eng); scar_cpu_engine_free(c_eng);
                unlink(sfield_path); unlink(uscar_path);
                return 53;
            }
        }

        /* ====================================================================
         * GATE 18 (M7-1B): Full-Fidelity d_key Metal Ghost-Jump (d_key=64 != d_world=128),
         *                  VirtualGhostJumpDelta Arena Population, Bit-Identical SCache,
         *                  and Dynamic Gate G0/S1/S2 + .uscar v2 Query Hit Telemetry
         * ==================================================================== */
        {
            /* 18A: Full-fidelity d_key != d_world (dw=128, dk=64) Ghost-Jump + arena population + zero mutation */
            bool ok_18a = false;
            double cos_gj_vdk = 0.0, cos_gj_vdu = 0.0, cos_gj_pref = 0.0;
            {
                ScarBusStateO1 m_st18 = {}, c_st18 = {};
                if (scar_metal_bus_state_init(m_eng, 1u, &m_st18) == 0 &&
                    scar_cpu_bus_state_init(c_eng, 1u, &c_st18) == 0) {
                    std::vector<uint8_t> warm18;
                    fill_nonsingular_seq(warm18, 1u, 96u, 1801ULL);
                    int rf_m = scar_metal_forward_sequence(m_eng, &m_st18, warm18.data(), 1u, 96u, nullptr, nullptr, nullptr, nullptr);
                    int rf_c = scar_cpu_forward_sequence(c_eng, &c_st18, warm18.data(), 1u, 96u, nullptr, nullptr, nullptr, nullptr);

                    /* Snapshot entire Metal ScarBusStateO1 payload (after 64B MetalBusArenaPrefix) */
                    const size_t snap_len = m_st18.total_allocated_bytes - 64u;
                    std::vector<uint8_t> st_before(snap_len);
                    memcpy(st_before.data(), static_cast<const uint8_t*>(m_st18.arena_ptr) + 64u, snap_len);

                    const uint32_t K18 = 4u, H18 = 4u;
                    VirtualGhostJumpDelta gj_m = {}, gj_c = {};
                    int ri_m = scar_ghost_jump_init(&gj_m, K18, H18, cfg.d_world);
                    int ri_c = scar_ghost_jump_init(&gj_c, K18, H18, cfg.d_world);

                    const uint8_t pref18[12] = {'S', 'o', 'v', 'e', 'r', 'e', 'i', 'g', 'n', 'E', '8', '!'};
                    uint8_t best_m[4] = {}, best_c[4] = {}, best_null[4] = {};
                    float scores_m[4] = {}, scores_c[4] = {}, scores_null[4] = {};

                    int rg_m = (ri_m == 0) ? scar_metal_speculative_ghost_jump(m_eng, &m_st18, &gj_m, pref18, 12u, 0.35f, best_m, scores_m) : -1;
                    int rg_c = (ri_c == 0) ? scar_cpu_speculative_ghost_jump(c_eng, &c_st18, &gj_c, pref18, 12u, 0.35f, best_c, scores_c) : -1;

                    /* Verify 100% bit-identical ScarBusStateO1 (zero mutation!) */
                    const bool zero_mut = (memcmp(st_before.data(), static_cast<const uint8_t*>(m_st18.arena_ptr) + 64u, snap_len) == 0);

                    /* Verify lightweight NULL-arena descriptor produces identical outputs */
                    VirtualGhostJumpDelta gj_null = {};
                    gj_null.max_branches  = K18;
                    gj_null.horizon_steps = H18;
                    gj_null.d_world       = cfg.d_world;
                    int rg_null = scar_metal_speculative_ghost_jump(m_eng, &m_st18, &gj_null, pref18, 12u, 0.35f, best_null, scores_null);
                    bool null_match = (rg_null == 0 && memcmp(best_m, best_null, H18) == 0 &&
                                       scar_test_all_finite_f32(scores_m, K18) &&
                                       scar_test_all_finite_f32(scores_null, K18));
                    for (uint32_t k = 0u; k < K18 && null_match; ++k) {
                        if (!scar_test_err_within_f64(fabs((double)scores_m[k] - (double)scores_null[k]), 1e-6)) null_match = false;
                    }

                    /* Inspect every populated VirtualGhostJumpDelta arena slab */
                    bool slabs_ok = (rf_m == 0 && rf_c == 0 && rg_m == 0 && rg_c == 0 && zero_mut && null_match);
                    if (slabs_ok) {
                        ScarGhostArenaHeader hm = {}, hc = {};
                        memcpy(&hm, gj_m.delta_arena, sizeof(hm));
                        memcpy(&hc, gj_c.delta_arena, sizeof(hc));
                        const uint8_t* am = static_cast<const uint8_t*>(gj_m.delta_arena);
                        const uint8_t* ac = static_cast<const uint8_t*>(gj_c.delta_arena);

                        /* 1. Distinct non-zero starter bytes */
                        const uint8_t* cand_m = am + hm.off_cand_bytes;
                        for (uint32_t a = 0u; a < K18; ++a) {
                            if (cand_m[a] == 0u || !scar_isfinite_f32(scores_m[a])) slabs_ok = false;
                            for (uint32_t b = a + 1u; b < K18; ++b) {
                                if (cand_m[a] == cand_m[b]) slabs_ok = false;
                            }
                        }

                        /* 2. branch_seq populated & matches winning out_best_branch_bytes */
                        uint32_t best_br = 0u;
                        for (uint32_t b = 1u; b < K18; ++b) {
                            if (scores_m[b] > scores_m[best_br]) best_br = b;
                        }
                        const uint8_t* bseq_m = am + hm.off_branch_seq;
                        for (uint32_t b = 0u; b < K18; ++b) {
                            for (uint32_t s = 0u; s < H18; ++s) {
                                if (bseq_m[b * hm.horizon_steps + s] == 0u) slabs_ok = false;
                            }
                        }
                        for (uint32_t s = 0u; s < H18; ++s) {
                            if (best_m[s] == 0u || bseq_m[best_br * hm.horizon_steps + s] != best_m[s]) {
                                slabs_ok = false;
                            }
                        }

                        /* 3. pref_hw_raw & branch_hw_flow / branch_hw_raw unit norms + CPU parity */
                        auto l2_norm_f32 = [](const float* v, uint32_t n) -> double {
                            double sq = 0.0;
                            for (uint32_t i = 0u; i < n; ++i) sq += (double)v[i] * (double)v[i];
                            return sqrt(sq);
                        };
                        const float* pref_m = reinterpret_cast<const float*>(am + hm.off_pref_hw_raw);
                        const float* pref_c = reinterpret_cast<const float*>(ac + hc.off_pref_hw_raw);
                        /* Note: CPU stores up to 16 prefix steps; last prefix step is at index min(12,16)-1 = 11 */
                        cos_gj_pref = scar_test_cos_strict_f64(pref_m, pref_c + (size_t)11u * hc.d_cap, cfg.d_world);
                        if (!scar_test_all_finite_f32(pref_m, cfg.d_world) ||
                            !scar_test_err_within_f64(fabs(l2_norm_f32(pref_m, cfg.d_world) - 1.0), 1e-3) ||
                            !scar_isfinite_f64(cos_gj_pref) || cos_gj_pref < 0.9999) {
                            slabs_ok = false;
                        }

                        const float* bflow_m = reinterpret_cast<const float*>(am + hm.off_branch_hw_flow);
                        const float* braw_m  = reinterpret_cast<const float*>(am + hm.off_branch_hw_raw);
                        for (uint32_t b = 0u; b < K18 && slabs_ok; ++b) {
                            for (uint32_t s = 0u; s < H18 && slabs_ok; ++s) {
                                const float* pf = bflow_m + ((size_t)b * hm.horizon_steps + s) * hm.d_cap;
                                const float* pr = braw_m  + ((size_t)b * hm.horizon_steps + s) * hm.d_cap;
                                if (!scar_test_all_finite_f32(pf, cfg.d_world) || !scar_test_all_finite_f32(pr, cfg.d_world) ||
                                    fabs(l2_norm_f32(pf, cfg.d_world) - 1.0) > 1e-2 ||
                                    fabs(l2_norm_f32(pr, cfg.d_world) - 1.0) > 1e-2) {
                                    slabs_ok = false;
                                }
                            }
                        }

                        /* 4. virt_dk (dk=64), virt_du (db=128), virt_gm (G=4): true d_key projection & CPU parity */
                        const float* vdk_m = reinterpret_cast<const float*>(am + hm.off_virt_dk);
                        const float* vdk_c = reinterpret_cast<const float*>(ac + hc.off_virt_dk);
                        const float* vdu_m = reinterpret_cast<const float*>(am + hm.off_virt_du);
                        const float* vdu_c = reinterpret_cast<const float*>(ac + hc.off_virt_du);
                        const float* vgm_m = reinterpret_cast<const float*>(am + hm.off_virt_gm);

                        cos_gj_vdk = scar_test_cos_strict_f64(vdk_m, vdk_c, cfg.d_key);
                        cos_gj_vdu = scar_test_cos_strict_f64(vdu_m, vdu_c, cfg.d_bus);
                        if (cos_gj_vdk < 0.999 || cos_gj_vdu < 0.999) {
                            slabs_ok = false;
                        }
                        /* Prove virt_dk[1] is a true BUS_QKV_E8 d_key=64 projection, NOT hw_flow[0..63] shortcut */
                        const float* best_hw0 = bflow_m + ((size_t)best_br * hm.horizon_steps) * hm.d_cap;
                        double cos_vs_shortcut = fabs(scar_test_cos_strict_f64(vdk_m + hm.d_cap, best_hw0, cfg.d_key));
                        if (!scar_isfinite_f64(cos_vs_shortcut) || cos_vs_shortcut > 0.98) {
                            slabs_ok = false;
                        }
                        for (uint32_t st = 0u; st <= H18 && slabs_ok; ++st) {
                            const float* dk_s = vdk_m + (size_t)st * hm.d_cap;
                            const float* du_s = vdu_m + (size_t)st * hm.d_cap;
                            const float* gm_s = vgm_m + (size_t)st * hm.d_cap;
                            if (!scar_test_all_finite_f32(dk_s, cfg.d_key) || fabs(l2_norm_f32(dk_s, cfg.d_key) - 1.0) > 1e-3 ||
                                !scar_test_all_finite_f32(du_s, cfg.d_bus) || l2_norm_f32(du_s, cfg.d_bus) < 1e-5) {
                                slabs_ok = false;
                            }
                            for (uint32_t g = 0u; g < cfg.num_subspaces; ++g) {
                                if (!scar_isfinite_f32(gm_s[g]) || gm_s[g] < 0.5f || gm_s[g] > 1.0f) {
                                    slabs_ok = false;
                                }
                            }
                        }

                        /* 5. Adversarial: forged ScarGhostArenaHeader cases must fail closed without mutating header */
                        auto check_forged_hdr = [&](const ScarGhostArenaHeader& forged) {
                            memcpy(gj_m.delta_arena, &forged, sizeof(forged));
                            int rc_bad = scar_metal_speculative_ghost_jump(
                                m_eng, &m_st18, &gj_m, pref18, 12u, 0.35f, best_null, scores_null
                            );
                            ScarGhostArenaHeader after_h = {};
                            memcpy(&after_h, gj_m.delta_arena, sizeof(after_h));
                            if (rc_bad == 0 || after_h.magic != forged.magic ||
                                memcmp(&after_h, &forged, sizeof(forged)) != 0) {
                                slabs_ok = false;
                            }
                            memcpy(gj_m.delta_arena, &hm, sizeof(hm));
                        };
                        {
                            /* 5a. Corrupted magic */
                            ScarGhostArenaHeader bad_h = hm;
                            bad_h.magic ^= 1ULL;
                            check_forged_hdr(bad_h);
                        }
                        {
                            /* 5b. Header overwrite attempt (off_cand_bytes = 0) */
                            ScarGhostArenaHeader bad_h = hm;
                            bad_h.off_cand_bytes = 0u;
                            check_forged_hdr(bad_h);
                        }
                        {
                            /* 5c. Overlapping slabs (off_virt_dk == off_virt_du) */
                            ScarGhostArenaHeader bad_h = hm;
                            bad_h.off_virt_dk = bad_h.off_virt_du;
                            check_forged_hdr(bad_h);
                        }
                        {
                            /* 5d. Unaligned float* slab (sizeof(ScarGhostArenaHeader) + 1 and pure off+1) */
                            ScarGhostArenaHeader bad_h = hm;
                            bad_h.off_pref_hw_raw = sizeof(ScarGhostArenaHeader) + 1u;
                            check_forged_hdr(bad_h);
                            bad_h = hm;
                            bad_h.off_pref_hw_raw = hm.off_pref_hw_raw + 1u;
                            check_forged_hdr(bad_h);
                        }
                        {
                            /* 5e. 32-bit wrap attempt (horizon_steps = 0xFFFFFFFFu) */
                            ScarGhostArenaHeader bad_h = hm;
                            bad_h.horizon_steps = 0xFFFFFFFFu;
                            check_forged_hdr(bad_h);
                        }
                        {
                            /* 5f. Undersized d_cap (< G) */
                            ScarGhostArenaHeader bad_h = hm;
                            bad_h.d_cap = 0u;
                            check_forged_hdr(bad_h);
                        }
                        {
                            /* 5g (ADV-04). Misaligned 9th slab off_work_f32 (+2B) */
                            ScarGhostArenaHeader bad_h = hm;
                            bad_h.off_work_f32 = hm.off_work_f32 + 2u;
                            check_forged_hdr(bad_h);
                        }
                        {
                            /* 5h (ADV-04). Truncated 9th slab off_work_f32 (arena -4B) */
                            size_t saved_bytes = gj_m.byte_footprint;
                            gj_m.byte_footprint = saved_bytes - 4u;
                            int rc_trunc = scar_metal_speculative_ghost_jump(
                                m_eng, &m_st18, &gj_m, pref18, 12u, 0.35f, best_null, scores_null
                            );
                            gj_m.byte_footprint = saved_bytes;
                            if (rc_trunc == 0) slabs_ok = false;
                        }
                        /* 5i (ADV-03). Metal loader rejects illegal 0b11 lane in TERN_PACKED
                         * (forged shdr.scar_rank==0 / 65535 is already strictly verified in Gate 14B V5-02). */
                        {
                            ScarMmapView mv18a = {nullptr, 0, -1, 0};
                            if (scar_mmap_open(sfield_path, 0, &mv18a) == 0 && mv18a.byte_len >= 128u) {
                                std::vector<uint8_t> b_t11(mv18a.byte_len);
                                memcpy(b_t11.data(), mv18a.base_ptr, mv18a.byte_len);
                                scar_mmap_close(&mv18a);
                                ScopedTempFile bad_v9_f("g18_adv03", ".sfield.scar");

                                ScarFieldHeaderV9 h1;
                                memcpy(&h1, b_t11.data(), sizeof(h1));
                                bool found_ta = false;
                                for (uint32_t di = 0u; di < h1.num_descriptors; ++di) {
                                    ScarTensorDescV9 d9;
                                    memcpy(&d9, b_t11.data() + h1.desc_offset + (size_t)di * sizeof(d9), sizeof(d9));
                                    if (d9.kind == SCAR_TKIND_TERN_PACKED && d9.byte_len > 0u) {
                                        b_t11[d9.byte_offset] |= 0x03u;
                                        d9.tensor_crc32 = scar_crc32_compute(b_t11.data() + d9.byte_offset, (size_t)d9.byte_len, 0u);
                                        memcpy(b_t11.data() + h1.desc_offset + (size_t)di * sizeof(d9), &d9, sizeof(d9));
                                        found_ta = true;
                                        break;
                                    }
                                }
                                scar_test_reseal_v9_hdr_payload_only(b_t11.data(), b_t11.size());
                                FILE* fp = fopen(bad_v9_f.path, "wb");
                                bool wr = (fp != nullptr && fwrite(b_t11.data(), 1u, b_t11.size(), fp) == b_t11.size());
                                if (fp) fclose(fp);
                                ScarMetalEngine* bad_me = nullptr;
                                int lrc = wr ? scar_metal_engine_load_zero_copy(bad_v9_f.path, nullptr, &bad_me) : 0;
                                if (bad_me) scar_metal_engine_free(bad_me);
                                if (!found_ta || !wr || lrc == 0 || bad_me != nullptr) slabs_ok = false;
                            } else {
                                scar_mmap_close(&mv18a);
                                slabs_ok = false;
                            }
                        }
                    }

                    ok_18a = slabs_ok;
                    scar_ghost_jump_free(&gj_m);
                    scar_ghost_jump_free(&gj_c);
                    scar_metal_bus_state_free(&m_st18);
                    scar_cpu_bus_state_free(&c_st18);
                }
            }

            /* 18A-fresh: Unwarmed ScarBusStateO1 (has_prev_key == 0) Metal Ghost-Jump (WAR/non-uniform barrier deadlock guard) */
            bool ok_18f = false;
            double cos_gj_vdk_fresh = 0.0;
            {
                ScarBusStateO1 m_stf = {}, c_stf = {};
                if (scar_metal_bus_state_init(m_eng, 1u, &m_stf) == 0 &&
                    scar_cpu_bus_state_init(c_eng, 1u, &c_stf) == 0) {
                    const size_t snap_f = m_stf.total_allocated_bytes - 64u;
                    std::vector<uint8_t> stf_before(snap_f);
                    memcpy(stf_before.data(), static_cast<const uint8_t*>(m_stf.arena_ptr) + 64u, snap_f);

                    const uint32_t Kf = 4u, Hf = 4u;
                    VirtualGhostJumpDelta gj_mf = {}, gj_cf = {};
                    int ri_mf = scar_ghost_jump_init(&gj_mf, Kf, Hf, cfg.d_world);
                    int ri_cf = scar_ghost_jump_init(&gj_cf, Kf, Hf, cfg.d_world);
                    const uint8_t pref_f[12] = {'F', 'r', 'e', 's', 'h', 'G', 'J', 'K', 'p', '0', '!', '!'};
                    uint8_t best_mf[4] = {}, best_cf[4] = {};
                    float scores_mf[4] = {}, scores_cf[4] = {};

                    const bool was_fresh = (m_stf.has_prev_key[0] == 0u && c_stf.has_prev_key[0] == 0u);
                    int rg_mf = (ri_mf == 0) ? scar_metal_speculative_ghost_jump(m_eng, &m_stf, &gj_mf, pref_f, 12u, 0.35f, best_mf, scores_mf) : -1;
                    int rg_cf = (ri_cf == 0) ? scar_cpu_speculative_ghost_jump(c_eng, &c_stf, &gj_cf, pref_f, 12u, 0.35f, best_cf, scores_cf) : -1;
                    const bool zero_mut_f = (memcmp(stf_before.data(), static_cast<const uint8_t*>(m_stf.arena_ptr) + 64u, snap_f) == 0);

                    if (was_fresh && rg_mf == 0 && rg_cf == 0 && zero_mut_f && m_stf.has_prev_key[0] == 0u) {
                        bool fin_ok = true;
                        for (uint32_t k = 0u; k < Kf; ++k) {
                            if (!scar_isfinite_f32(scores_mf[k])) fin_ok = false;
                        }
                        for (uint32_t s = 0u; s < Hf; ++s) {
                            if (best_mf[s] == 0u) fin_ok = false;
                        }
                        ScarGhostArenaHeader hmf = {}, hcf = {};
                        memcpy(&hmf, gj_mf.delta_arena, sizeof(hmf));
                        memcpy(&hcf, gj_cf.delta_arena, sizeof(hcf));
                        const float* vdk_mf = reinterpret_cast<const float*>(static_cast<const uint8_t*>(gj_mf.delta_arena) + hmf.off_virt_dk);
                        const float* vdk_cf = reinterpret_cast<const float*>(static_cast<const uint8_t*>(gj_cf.delta_arena) + hcf.off_virt_dk);
                        cos_gj_vdk_fresh = scar_test_cos_strict_f64(vdk_mf, vdk_cf, cfg.d_key);
                        ok_18f = fin_ok && scar_test_all_finite_f32(vdk_mf, cfg.d_key) && (cos_gj_vdk_fresh > 0.999);
                    }
                    scar_ghost_jump_free(&gj_mf);
                    scar_ghost_jump_free(&gj_cf);
                    scar_metal_bus_state_free(&m_stf);
                    scar_cpu_bus_state_free(&c_stf);
                }
            }

            /* 18B: Dynamic Gate G0 / S1 / S2 + .uscar v2 query hit telemetry in scar_metal_evaluate_canonical */
            bool ok_18b = false;
            ScarCanonicalEvalReport r18 = {}, r18_no_u = {};
            {
                ScopedTempFile sh18_f("g18_eval", ".scarshard");
                ScopedTempFile us18_f("g18_eval", ".uscar");
                std::vector<uint8_t> corp18(2048u);
                const char* txt18 =
                    "Dynamic organ telemetry gate G0 S1 S2 and zero-copy USCARv2 cartridge recall on Apple Metal. "
                    "aaaaaaaabbbbbbbb predictable runs mixed with sharp concept shocks!\n";
                const size_t t18_len = strlen(txt18);
                for (size_t i = 0u; i < corp18.size(); ++i) {
                    corp18[i] = static_cast<uint8_t>(txt18[i % t18_len]);
                }
                if (scar_shard_pack_utf8(sh18_f.path, corp18.data(), corp18.size(), 256u) == 0 &&
                    uscar_v2_create_file(us18_f.path, cfg.d_world, cfg.d_bus, 4u, 8u, 4u) == 0) {
                    /* Mint a cartridge aligned to the corpus world embedding so recall hits deterministically */
                    ScarMmapView uv18 = {nullptr, 0, -1, 0};
                    if (scar_mmap_open(us18_f.path, 1, &uv18) == 0) {
                        const int n_obs18 = 8;
                        std::vector<float> qw18((size_t)n_obs18 * cfg.d_world);
                        std::vector<float> yb18((size_t)n_obs18 * cfg.d_bus);
                        for (int oi = 0; oi < n_obs18; ++oi) {
                            scar_metal_encode_world_prompt(
                                m_eng,
                                corp18.data() + (size_t)oi * 16u,
                                64u,
                                qw18.data() + (size_t)oi * cfg.d_world
                            );
                        }
                        scar_build_harmonic_unit_frame_f32(yb18.data(), n_obs18, (int)cfg.d_bus, 18009ULL);
                        for (float& v : yb18) v *= 3.0f;
                        int rm18 = uscar_v2_mint_rrr_cartridge(
                            &uv18, 0x18181818AAAABBBBULL, qw18.data(), yb18.data(),
                            n_obs18, 4u, 0.02f, -0.50f
                        );
                        scar_mmap_close(&uv18);

                        ScarMmapView mv18 = {nullptr, 0, -1, 0};
                        if (rm18 == 0 && scar_mmap_open(sh18_f.path, 0, &mv18) == 0) {
                            ScarCanonicalEvalConfig ec18;
                            scar_canonical_eval_default_config(&ec18);
                            ec18.batch_size     = 2u;
                            ec18.seq_len        = 64u;
                            ec18.num_windows    = 3u;
                            ec18.ghost_branches = 3u;
                            ec18.ghost_horizon  = 4u;

                            int re_u  = scar_metal_evaluate_canonical(sfield_path, us18_f.path, &mv18, &mv18, &ec18, &r18);
                            int re_nu = scar_metal_evaluate_canonical(sfield_path, nullptr,     &mv18, &mv18, &ec18, &r18_no_u);
                            scar_mmap_close(&mv18);

                            ok_18b = (re_u == 0 && re_nu == 0 &&
                                      r18.total_compacted_pulses > 0ULL &&
                                      (r18.total_g0_pulses + r18.total_s1_pulses + r18.total_s2_pulses == r18.total_compacted_pulses) &&
                                      r18.uscar_active_cartridges == 1u &&
                                      r18.uscar_query_hits > 0ULL &&
                                      r18_no_u.total_compacted_pulses > 0ULL &&
                                      (r18_no_u.total_g0_pulses + r18_no_u.total_s1_pulses + r18_no_u.total_s2_pulses == r18_no_u.total_compacted_pulses) &&
                                      r18_no_u.uscar_query_hits == 0ULL);
                        }
                    }
                }
            }

            printf("[Gate 18] M7-1B Metal GhostJump(dk=64!=dw=128): ok=%d (vdk_cos=%.6f vdu_cos=%.6f pref_cos=%.6f) | Fresh(has_kp=0): ok=%d (vdk_cos=%.6f) | OrganTel: ok=%d (G0=%llu S1=%llu S2=%llu tot=%llu uscar_hits=%llu)\n",
                   ok_18a ? 1 : 0, cos_gj_vdk, cos_gj_vdu, cos_gj_pref,
                   ok_18f ? 1 : 0, cos_gj_vdk_fresh,
                   ok_18b ? 1 : 0,
                   (unsigned long long)r18.total_g0_pulses,
                   (unsigned long long)r18.total_s1_pulses,
                   (unsigned long long)r18.total_s2_pulses,
                   (unsigned long long)r18.total_compacted_pulses,
                   (unsigned long long)r18.uscar_query_hits);
            if (!(ok_18a && ok_18f && ok_18b)) {
                fprintf(stderr, "FAIL: Gate 18 M7-1B Metal GhostJump / Organ Telemetry verification failed!\n");
                scar_metal_engine_free(m_eng); scar_cpu_engine_free(c_eng);
                unlink(sfield_path); unlink(uscar_path);
                return 54;
            }
        }

        /* ============================================================================
         * Gate 19: Wave DRY-1..4 Metal P0 Regressions
         *   (19a) mos_top_k == +Inf -> safe parse (zero UB!) + fail-closed MoS bank rejection on load
         *   (19b) +-FLT_MAX-scale poles -> msl_fwht64_simd32_norm & singular BlockCayley det immunity
         * ============================================================================ */
        {
            ScopedTempFile p19_f("g19_dry_p0", ".sfield.scar");
            int ok_19a = 0, ok_19b = 0, ok_19c = 0;
            if (scar_copy_file_atomic(sfield_path, p19_f.path) == 0) {
                /* 19a: +Inf in MOS_KG(0)->gamma_scar MUST parse without UB and be rejected fail-closed */
                ScarMmapView mv19 = {nullptr, 0, -1, 0};
                if (scar_mmap_open(p19_f.path, 1, &mv19) == 0) {
                    uint8_t* b19 = reinterpret_cast<uint8_t*>(mv19.base_ptr);
                    ScarFieldHeaderV9 h19;
                    memcpy(&h19, b19, sizeof(h19));
                    ScarTensorDescV9* ds19 = reinterpret_cast<ScarTensorDescV9*>(b19 + h19.desc_offset);
                    ScarTensorDescV9* d_mkg0 = scar_sfield_v9_find_mut_desc(ds19, h19.num_descriptors, (uint16_t)SCAR_LID_FLOW_F_MOS_KG(0));
                    ScarTensorDescV9* d_mw0  = scar_sfield_v9_find_mut_desc(ds19, h19.num_descriptors, (uint16_t)SCAR_LID_MIX_W_E8(0));
                    ScarTensorDescV9* d_bwp  = scar_sfield_v9_find_mut_desc(ds19, h19.num_descriptors, (uint16_t)SCAR_LID_BYTE_WORLD_POLES);
                    if (d_mkg0 != nullptr && d_mw0 != nullptr && d_bwp != nullptr) {
                        float orig_mkg0_g = d_mkg0->gamma_scar;
                        d_mkg0->gamma_scar = scar_bits_to_f32(0x7F800000u); /* +Inf */
                        scar_test_reseal_v9_crcs(b19, mv19.byte_len);
                        scar_mmap_close(&mv19);

                        ScarMetalEngine* m19_bad = nullptr;
                        int rc_bad = scar_metal_engine_load_zero_copy(p19_f.path, nullptr, &m19_bad);
                        ok_19a = (rc_bad != 0 && m19_bad == nullptr);
                        if (m19_bad != nullptr) scar_metal_engine_free(m19_bad);

                        /* 19b: Restore valid MOS_KG(0)->gamma_scar, zero MIX_W (singular BlockCayley det)
                         * and set BYTE_WORLD_POLES['A'] = +-0.5*FLT_MAX (msl_fwht64_simd32_norm extreme test) */
                        if (scar_mmap_open(p19_f.path, 1, &mv19) == 0) {
                            b19 = reinterpret_cast<uint8_t*>(mv19.base_ptr);
                            memcpy(&h19, b19, sizeof(h19));
                            ds19   = reinterpret_cast<ScarTensorDescV9*>(b19 + h19.desc_offset);
                            d_mkg0 = scar_sfield_v9_find_mut_desc(ds19, h19.num_descriptors, (uint16_t)SCAR_LID_FLOW_F_MOS_KG(0));
                            d_mw0  = scar_sfield_v9_find_mut_desc(ds19, h19.num_descriptors, (uint16_t)SCAR_LID_MIX_W_E8(0));
                            d_bwp  = scar_sfield_v9_find_mut_desc(ds19, h19.num_descriptors, (uint16_t)SCAR_LID_BYTE_WORLD_POLES);
                            d_mkg0->gamma_scar = orig_mkg0_g;
                            d_mw0->tau_base    = 0.0f;
                            d_mw0->gamma_scar  = 0.0f;
                            float* pole_A = reinterpret_cast<float*>(b19 + d_bwp->byte_offset) + (size_t)'A' * h19.d_world;
                            for (uint32_t d = 0u; d < h19.d_world; ++d) {
                                pole_A[d] = ((d & 1u) == 0u) ? (0.5f * FLT_MAX) : (-0.5f * FLT_MAX);
                            }
                            scar_test_reseal_v9_crcs(b19, mv19.byte_len);
                            scar_mmap_close(&mv19);

                            ScarMetalEngine* m19 = nullptr;
                            if (scar_metal_engine_load_zero_copy(p19_f.path, nullptr, &m19) == 0 && m19 != nullptr) {
                                ScarBusStateO1 s19;
                                memset(&s19, 0, sizeof(s19));
                                if (scar_metal_bus_state_init(m19, 1u, &s19) == 0) {
                                    std::vector<uint8_t> seq19(32u, (uint8_t)'A');
                                    std::vector<float> l19(32u * h19.vocab_size, 0.0f);
                                    std::vector<float> p19(32u * h19.vocab_size, 0.0f);
                                    std::vector<uint8_t> a19(32u, 0u);
                                    uint32_t np19 = 0u;
                                    int rc19 = scar_metal_forward_sequence(m19, &s19, seq19.data(), 1u, 32u,
                                                                           l19.data(), p19.data(), a19.data(), &np19);
                                    ok_19b = (rc19 == 0 &&
                                              scar_test_all_finite_f32(l19.data(), l19.size()) &&
                                              scar_test_all_finite_f32(p19.data(), p19.size()));

                                    /* 19c (PAIR #1 / ADV #1): Rejected oversized (>1.5 GiB) workspace MUST NOT
                                     * corrupt live eng->off_* offsets on subsequent valid forward calls! */
                                    ScarBusStateO1 s19_big;
                                    memset(&s19_big, 0, sizeof(s19_big));
                                    const uint32_t kBigB = 3072u;
                                    if (ok_19b && scar_metal_bus_state_init(m19, kBigB, &s19_big) == 0) {
                                        std::vector<uint8_t> seq_big((size_t)kBigB * 64u, (uint8_t)'B');
                                        uint32_t np_big = 0u;
                                        int rc_big = scar_metal_forward_sequence(
                                            m19, &s19_big, seq_big.data(), kBigB, 64u,
                                            nullptr, nullptr, nullptr, &np_big
                                        );
                                        scar_metal_bus_state_free(&s19_big);
                                        std::vector<float> l19_after(32u * h19.vocab_size, 0.0f);
                                        std::vector<float> p19_after(32u * h19.vocab_size, 0.0f);
                                        std::vector<uint8_t> a19_after(32u, 0u);
                                        uint32_t np_after = 0u;
                                        int rc_after = scar_metal_forward_sequence(
                                            m19, &s19, seq19.data(), 1u, 32u,
                                            l19_after.data(), p19_after.data(), a19_after.data(), &np_after
                                        );
                                        ok_19c = (rc_big < 0 && rc_after == 0 &&
                                                  scar_test_all_finite_f32(l19_after.data(), l19_after.size()) &&
                                                  scar_test_all_finite_f32(p19_after.data(), p19_after.size()));
                                    }
                                    scar_metal_bus_state_free(&s19);
                                }
                                scar_metal_engine_free(m19);
                            }
                        }
                    } else {
                        scar_mmap_close(&mv19);
                    }
                }
            }
            ScarEngineConfig m_got_cfg, c_got_cfg;
            bool ok_19d = (scar_metal_engine_get_config(nullptr, &m_got_cfg) != 0 &&
                           scar_metal_engine_get_config(m_eng, nullptr) != 0 &&
                           scar_metal_engine_get_config(m_eng, &m_got_cfg) == 0 &&
                           scar_cpu_engine_get_config(c_eng, &c_got_cfg) == 0 &&
                           m_got_cfg.d_world == c_got_cfg.d_world &&
                           m_got_cfg.vocab_size == c_got_cfg.vocab_size &&
                           m_got_cfg.num_mos_experts == c_got_cfg.num_mos_experts &&
                           m_got_cfg.mos_top_k == c_got_cfg.mos_top_k &&
                           m_got_cfg.mos_top_k <= m_got_cfg.num_mos_experts);
            /* PAIR-R23-01: Metal get_config must return mos_top_k clamped to <= num_mos_experts
             * even when FLOW_F_MOS_KG(0).gamma_scar encodes top_k > E (e.g. E=1, gamma_scar=4.0f). */
            if (ok_19d) {
                ScopedTempFile guard_r23("scar_m19_r23", ".sfield.scar");
                const char* sf_r23 = guard_r23.path;
                ScarEngineConfig cfg_r23;
                scar_default_config(&cfg_r23, 64u);
                cfg_r23.num_cycles = 1u;
                cfg_r23.num_mos_experts = 1u;
                cfg_r23.mos_rank = 2u;
                cfg_r23.mos_top_k = 1u;
                if (scar_build_crystal_model_v9(sf_r23, &cfg_r23, reinterpret_cast<const uint8_t*>("r23_mos"), 7u) == 0) {
                    ScarMmapView mv_r23;
                    if (scar_mmap_open(sf_r23, 1, &mv_r23) == 0) {
                        uint8_t* b_r23 = static_cast<uint8_t*>(mv_r23.base_ptr);
                        ScarFieldHeaderV9 h_r23;
                        memcpy(&h_r23, b_r23, sizeof(h_r23));
                        ScarTensorDescV9* ds_r23 = reinterpret_cast<ScarTensorDescV9*>(b_r23 + h_r23.desc_offset);
                        ScarTensorDescV9* dkg0 = scar_sfield_v9_find_mut_desc(ds_r23, h_r23.num_descriptors, (uint16_t)SCAR_LID_FLOW_F_MOS_KG(0));
                        if (dkg0 != nullptr) {
                            dkg0->gamma_scar = 4.0f;
                            scar_test_reseal_v9_crcs(b_r23, mv_r23.byte_len);
                        }
                        scar_mmap_close(&mv_r23);
                        ScarMetalEngine* m_r23 = nullptr;
                        ScarCpuEngine*   c_r23 = nullptr;
                        ScarEngineConfig gm_r23, gc_r23;
                        bool r23_ok = (scar_metal_engine_load_zero_copy(sf_r23, nullptr, &m_r23) == 0 && m_r23 != nullptr &&
                                       scar_cpu_engine_load_mmap(sf_r23, nullptr, &c_r23) == 0 && c_r23 != nullptr &&
                                       scar_metal_engine_get_config(m_r23, &gm_r23) == 0 &&
                                       scar_cpu_engine_get_config(c_r23, &gc_r23) == 0 &&
                                       gm_r23.num_mos_experts == 1u && gm_r23.mos_top_k == 1u &&
                                       gc_r23.num_mos_experts == 1u && gc_r23.mos_top_k == 1u);
                        if (m_r23) scar_metal_engine_free(m_r23);
                        if (c_r23) scar_cpu_engine_free(c_r23);
                        if (!r23_ok) ok_19d = false;
                    } else {
                        ok_19d = false;
                    }
                } else {
                    ok_19d = false;
                }
            }
            printf("[Gate 19] Wave DRY-1..4 Metal P0 Regressions (+Inf mos_top_k reject=%d, +-FLT_MAX FWHT-64 & singular BlockCayley=%d, OOM ws no-corrupt=%d, get_config=%d)\n",
                   ok_19a ? 1 : 0, ok_19b ? 1 : 0, ok_19c ? 1 : 0, ok_19d ? 1 : 0);
            if (!(ok_19a && ok_19b && ok_19c && ok_19d)) {
                fprintf(stderr, "FAIL: Gate 19 Metal P0 regression check failed!\n");
                scar_metal_engine_free(m_eng); scar_cpu_engine_free(c_eng);
                unlink(sfield_path); unlink(uscar_path);
                return 55;
            }
        }

        /* =====================================================================
         * Gate 20: P3 Apple Metal 2D Output-Tiled GEMM (half4 0-ULP E8 LUT + rx0..rx7)
         *          + Cayley s_cond_ab SRAM Tile + Parallel MoS (E=11) + Coalesced SCache/Head:
         *          Tests non-128-mult D=192, r_tot=20 (>16), r_s=5 across:
         *            (a) Autoregressive T=1 x 12 (N_max=1 <= 64, 2D o_tiles, use_s_yacc=1)
         *            (b) Prefill T=48 (N_max=48 <= 64, 2D o_tiles, mixed use_s_yacc)
         *            (c) Batch B=2, T=80 (N_max=160 > 64, indirect buffer path)
         * ===================================================================== */
        {
            ScopedTempFile p3_f("scar_p3_g20", ".sfield.scar");
            ScarEngineConfig cfg20;
            scar_default_config(&cfg20, 192u);
            cfg20.d_key           = 128u;
            cfg20.num_cycles      = 2u;
            cfg20.base_rank       = 12u;
            cfg20.scar_rank       = 5u;
            cfg20.num_mos_experts = 11u; /* non-multiple of 8 SIMD groups! */
            cfg20.mos_top_k       = 2u;
            cfg20.mos_rank        = 4u;  /* r_tot = 20 > 16 multi-tile Cayley */
            cfg20.s1_g0_theta     = 0.15f;
            if (scar_build_crystal_model_v9(p3_f.path, &cfg20,
                                            reinterpret_cast<const uint8_t*>(seed_corpus), strlen(seed_corpus)) != 0) {
                fprintf(stderr, "FAIL: Gate 20 build crystal failed!\n");
                scar_metal_engine_free(m_eng); scar_cpu_engine_free(c_eng);
                unlink(sfield_path); unlink(uscar_path);
                return 56;
            }
            ScarCpuEngine*   c20 = nullptr;
            ScarMetalEngine* m20 = nullptr;
            if (scar_cpu_engine_load_mmap(p3_f.path, nullptr, &c20) != 0 ||
                scar_metal_engine_load_zero_copy(p3_f.path, nullptr, &m20) != 0 || !c20 || !m20) {
                if (c20) scar_cpu_engine_free(c20);
                if (m20) scar_metal_engine_free(m20);
                fprintf(stderr, "FAIL: Gate 20 load failed!\n");
                scar_metal_engine_free(m_eng); scar_cpu_engine_free(c_eng);
                unlink(sfield_path); unlink(uscar_path);
                return 56;
            }
            /* (a) Autoregressive T=1 x 12 + (b) Prefill T=48 */
            ScarBusStateO1 cst20 = {}, mst20 = {};
            scar_cpu_bus_state_init(c20, 1u, &cst20);
            scar_metal_bus_state_init(m20, 1u, &mst20);
            const size_t sc20_b0 = mst20.total_allocated_bytes;
            std::vector<uint8_t> seq20_a;
            fill_nonsingular_seq(seq20_a, 1u, 60u, 2020ULL);
            bool ok_t1 = true;
            double min_cos_t1 = 1.0;
            for (uint32_t s = 0u; s < 12u; ++s) {
                std::vector<float> lc(256u), lm(256u), pc(256u), pm(256u);
                uint8_t ac = 0u, am = 0u;
                uint32_t npc = 0u, npm = 0u;
                int rcc = scar_cpu_forward_sequence(c20, &cst20, &seq20_a[s], 1u, 1u, lc.data(), pc.data(), &ac, &npc);
                int rcm = scar_metal_forward_sequence(m20, &mst20, &seq20_a[s], 1u, 1u, lm.data(), pm.data(), &am, &npm);
                double cs = scar_test_cos_strict_f64(lc.data(), lm.data(), 256u);
                if (cs < min_cos_t1) min_cos_t1 = cs;
                if (rcc != 0 || rcm != 0 || npc != npm || ac != am || cs <= 0.99999) ok_t1 = false;
            }
            std::vector<float> lc48(48u * 256u), lm48(48u * 256u), pc48(48u * 256u), pm48(48u * 256u);
            std::vector<uint8_t> ac48(48u), am48(48u);
            uint32_t npc48 = 0u, npm48 = 0u;
            int rcc48 = scar_cpu_forward_sequence(c20, &cst20, &seq20_a[12], 1u, 48u, lc48.data(), pc48.data(), ac48.data(), &npc48);
            int rcm48 = scar_metal_forward_sequence(m20, &mst20, &seq20_a[12], 1u, 48u, lm48.data(), pm48.data(), am48.data(), &npm48);
            double cos48 = cosine_similarity_ns_f32(lc48.data(), lm48.data(), 1u, 48u, 256u);
            bool ok_t48 = (rcc48 == 0 && rcm48 == 0 && npc48 == npm48 && cos48 > 0.99999 && ac48 == am48 &&
                           mst20.total_allocated_bytes == sc20_b0);
            scar_cpu_bus_state_free(&cst20);
            scar_metal_bus_state_free(&mst20);

            /* (c) Large batch B=2, T=80 (N_max=160 > 64 -> indirect path) */
            ScarBusStateO1 cst20b = {}, mst20b = {};
            scar_cpu_bus_state_init(c20, 2u, &cst20b);
            scar_metal_bus_state_init(m20, 2u, &mst20b);
            std::vector<uint8_t> seq20_b;
            fill_nonsingular_seq(seq20_b, 2u, 80u, 2021ULL);
            std::vector<float> lcb(160u * 256u), lmb(160u * 256u), pcb(160u * 256u), pmb(160u * 256u);
            std::vector<uint8_t> acb(160u), amb(160u);
            uint32_t npcb = 0u, npmb = 0u;
            int rccb = scar_cpu_forward_sequence(c20, &cst20b, seq20_b.data(), 2u, 80u, lcb.data(), pcb.data(), acb.data(), &npcb);
            int rcmb = scar_metal_forward_sequence(m20, &mst20b, seq20_b.data(), 2u, 80u, lmb.data(), pmb.data(), amb.data(), &npmb);
            double cosb = cosine_similarity_ns_f32(lcb.data(), lmb.data(), 2u, 80u, 256u);
            bool ok_b160 = (rccb == 0 && rcmb == 0 && npcb == npmb && cosb > 0.99999 && acb == amb);
            scar_cpu_bus_state_free(&cst20b);
            scar_metal_bus_state_free(&mst20b);
            scar_cpu_engine_free(c20);
            scar_metal_engine_free(m20);

            /* (d) Adversarial Gate G0 (d_tier_counts==0 under 2D direct o_tiles>1, N_max=16<=64)
             *     + need_row_2e (+-FLT_MAX pole) under !use_s_yacc (B=2, T=80 -> indirect tile_o>256) */
            bool ok_g0_ext = false;
            {
                ScopedTempFile p3_g0_f("scar_p3_g20_g0", ".sfield.scar");
                ScarEngineConfig cg0 = cfg20;
                cg0.s1_g0_theta = 2.0f; /* forces Gate G0 (0 S12/S2 pulses) under 2D direct o_tiles > 1 */
                if (scar_build_crystal_model_v9(p3_g0_f.path, &cg0,
                                                reinterpret_cast<const uint8_t*>(seed_corpus), strlen(seed_corpus)) == 0) {
                    ScarCpuEngine* cg0_e = nullptr;
                    ScarMetalEngine* mg0_e = nullptr;
                    if (scar_cpu_engine_load_mmap(p3_g0_f.path, nullptr, &cg0_e) == 0 &&
                        scar_metal_engine_load_zero_copy(p3_g0_f.path, nullptr, &mg0_e) == 0 && cg0_e && mg0_e) {
                        ScarBusStateO1 cs_g0 = {}, ms_g0 = {};
                        scar_cpu_bus_state_init(cg0_e, 1u, &cs_g0);
                        scar_metal_bus_state_init(mg0_e, 1u, &ms_g0);
                        std::vector<uint8_t> sq16(16u, (uint8_t)'A');
                        std::vector<float> lc16(16u * 256u), lm16(16u * 256u), pc16(16u * 256u), pm16(16u * 256u);
                        std::vector<uint8_t> ac16(16u), am16(16u);
                        uint32_t npc16 = 0u, npm16 = 0u;
                        int rcc16 = scar_cpu_forward_sequence(cg0_e, &cs_g0, sq16.data(), 1u, 16u, lc16.data(), pc16.data(), ac16.data(), &npc16);
                        int rcm16 = scar_metal_forward_sequence(mg0_e, &ms_g0, sq16.data(), 1u, 16u, lm16.data(), pm16.data(), am16.data(), &npm16);
                        double cos16 = cosine_similarity_ns_f32(lc16.data(), lm16.data(), 1u, 16u, 256u);
                        bool g0_ok = (rcc16 == 0 && rcm16 == 0 && npc16 == npm16 && cos16 > 0.99999 && ac16 == am16);
                        scar_cpu_bus_state_free(&cs_g0);
                        scar_metal_bus_state_free(&ms_g0);
                        scar_cpu_engine_free(cg0_e);
                        scar_metal_engine_free(mg0_e);

                        /* Build a fresh S2-forced crystal (s1_g0_theta=0, s2_surprise_theta=0), mutate byte world
                         * pole 'A' to +-0.5*FLT_MAX, and run indirect B=2,T=80 (!use_s_yacc device fence + need_row_2e!) */
                        bool ext_ok = false;
                        ScopedTempFile p3_ex_f("scar_p3_g20_ex", ".sfield.scar");
                        ScarEngineConfig cex = cfg20;
                        cex.s1_g0_theta       = 0.0f;
                        cex.s2_surprise_theta = 0.0f;
                        ScarMmapView mv_ex;
                        if (g0_ok &&
                            scar_build_crystal_model_v9(p3_ex_f.path, &cex,
                                                        reinterpret_cast<const uint8_t*>(seed_corpus), strlen(seed_corpus)) == 0 &&
                            scar_mmap_open(p3_ex_f.path, 1, &mv_ex) == 0) {
                            uint8_t* bex = static_cast<uint8_t*>(mv_ex.base_ptr);
                            ScarFieldHeaderV9 hex;
                            memcpy(&hex, bex, sizeof(hex));
                            ScarTensorDescV9* dex = reinterpret_cast<ScarTensorDescV9*>(bex + hex.desc_offset);
                            ScarTensorDescV9* dbw = scar_sfield_v9_find_mut_desc(dex, hex.num_descriptors, (uint16_t)SCAR_LID_BYTE_WORLD_POLES);
                            if (dbw != nullptr) {
                                float* pa = reinterpret_cast<float*>(bex + dbw->byte_offset) + (size_t)'A' * hex.d_world;
                                for (uint32_t d = 0u; d < hex.d_world; ++d) pa[d] = ((d & 1u) == 0u) ? (0.5f * FLT_MAX) : (-0.5f * FLT_MAX);
                                scar_test_reseal_v9_crcs(bex, mv_ex.byte_len);
                            }
                            scar_mmap_close(&mv_ex);

                            ScarMetalEngine* mex = nullptr;
                            if (scar_metal_engine_load_zero_copy(p3_ex_f.path, nullptr, &mex) == 0 && mex != nullptr) {
                                ScarBusStateO1 msex = {};
                                if (scar_metal_bus_state_init(mex, 2u, &msex) == 0) {
                                    std::vector<uint8_t> sqex(160u, (uint8_t)'A');
                                    std::vector<float> lex(160u * 256u), pex(160u * 256u);
                                    std::vector<uint8_t> aex(160u);
                                    uint32_t npex = 0u;
                                    int rcex = scar_metal_forward_sequence(mex, &msex, sqex.data(), 2u, 80u, lex.data(), pex.data(), aex.data(), &npex);
                                    ext_ok = (rcex == 0 && npex > 0u &&
                                              scar_test_all_finite_f32(lex.data(), lex.size()) &&
                                              scar_test_all_finite_f32(pex.data(), pex.size()));
                                    scar_metal_bus_state_free(&msex);
                                }
                                scar_metal_engine_free(mex);
                            }
                        }
                        ok_g0_ext = (g0_ok && ext_ok);
                    } else {
                        if (cg0_e) scar_cpu_engine_free(cg0_e);
                        if (mg0_e) scar_metal_engine_free(mg0_e);
                    }
                }
            }

            printf("[Gate 20] P3 Metal 2D-Tiled Half4-E8 + Cayley-SRAM (D=192, E=11, r_tot=20, r_s=5): T1(ok=%d cos=%.7f) T48(ok=%d cos=%.7f) B2x80(ok=%d cos=%.7f) G0+2E(ok=%d)\n",
                   ok_t1 ? 1 : 0, min_cos_t1, ok_t48 ? 1 : 0, cos48, ok_b160 ? 1 : 0, cosb, ok_g0_ext ? 1 : 0);
            if (!(ok_t1 && ok_t48 && ok_b160 && ok_g0_ext)) {
                fprintf(stderr, "FAIL: Gate 20 P3 Metal parity failed!\n");
                scar_metal_engine_free(m_eng); scar_cpu_engine_free(c_eng);
                unlink(sfield_path); unlink(uscar_path);
                return 56;
            }
        }

        /* Gate 21: Paper 0 Theorem 2(3) — Apple Metal GPU execution of E8-MultiShell 0-ULP kernel
         * across all 240 minimal root cones + IEEE-754 extremes (+-FLT_MAX, NaN, +-Inf, subnormals) */
        {
            int gate21_rc = 0;
            @autoreleasepool {
                id<MTLLibrary> lib_ms = scar_metal_load_library_common(
                    dev, (const void*)&scar_metal_engine_load_zero_copy, "Gate21",
                    @[@"scar_metal_e8_ms_encode_decode_block64_kernel"]);
                id<MTLComputePipelineState> pso_ms = (lib_ms != nil)
                    ? scar_metal_make_pso_common(dev, lib_ms, "scar_metal_e8_ms_encode_decode_block64_kernel", "Gate21")
                    : nil;
                id<MTLCommandQueue> q_ms = [dev newCommandQueue];
                if (pso_ms == nil || q_ms == nil) {
                    fprintf(stderr, "FAIL: Gate 21 could not load scar_metal_e8_ms_encode_decode_block64_kernel!\n");
                    gate21_rc = 57;
                } else {
                    /* 31 blocks = 248 octades: 240 minimal E8 root rays (at SHELL3) + 8 adversarial extreme octades */
                    const uint32_t nblk_ms = 31u;
                    float lut_ms[256][8];
                    scar_build_canonical_e8_lut256(lut_ms);
                    std::vector<float> h_in((size_t)nblk_ms * 64u, 0.0f);
                    for (uint32_t r = 1u; r <= 240u; ++r) {
                        for (uint32_t k = 0u; k < 8u; ++k) {
                            h_in[(size_t)(r - 1u) * 8u + k] = SCAR_E8_MS_SHELL3_F32 * lut_ms[r][k];
                        }
                    }
                    /* Block 30 (octades 240..247): vacuum, NaN, subnormal, +-FLT_MAX, +-Inf, shells 0..2 */
                    size_t b30 = 30u * 64u;
                    h_in[b30 + 8u + 0u]  = (float)NAN;
                    h_in[b30 + 16u + 0u] = 1.4e-45f;
                    h_in[b30 + 24u + 0u] = FLT_MAX; h_in[b30 + 24u + 1u] = -FLT_MAX;
                    h_in[b30 + 32u + 0u] = INFINITY; h_in[b30 + 32u + 1u] = -INFINITY;
                    for (uint32_t k = 0u; k < 8u; ++k) {
                        h_in[b30 + 40u + k] = SCAR_E8_MS_SHELL0_F32 * lut_ms[120][k];
                        h_in[b30 + 48u + k] = SCAR_E8_MS_SHELL1_F32 * lut_ms[17][k];
                        h_in[b30 + 56u + k] = SCAR_E8_MS_SHELL2_F32 * lut_ms[200][k];
                    }

                    id<MTLBuffer> buf_in  = [dev newBufferWithBytes:h_in.data() length:h_in.size() * sizeof(float) options:MTLResourceStorageModeShared];
                    id<MTLBuffer> buf_lut = [dev newBufferWithBytes:lut_ms length:sizeof(lut_ms) options:MTLResourceStorageModeShared];
                    id<MTLBuffer> buf_cd  = [dev newBufferWithLength:(size_t)nblk_ms * 8u options:MTLResourceStorageModeShared];
                    id<MTLBuffer> buf_sh  = [dev newBufferWithLength:(size_t)nblk_ms * sizeof(uint16_t) options:MTLResourceStorageModeShared];
                    id<MTLBuffer> buf_rec = [dev newBufferWithLength:(size_t)nblk_ms * 64u * sizeof(float) options:MTLResourceStorageModeShared];
                    id<MTLCommandBuffer> cmd_ms = [q_ms commandBuffer];
                    id<MTLComputeCommandEncoder> enc_ms = (cmd_ms != nil) ? [cmd_ms computeCommandEncoder] : nil;

                    if (buf_in == nil || buf_lut == nil || buf_cd == nil || buf_sh == nil || buf_rec == nil ||
                        cmd_ms == nil || enc_ms == nil) {
                        fprintf(stderr, "FAIL: Gate 21 Metal buffer or encoder allocation failed!\n");
                        if (enc_ms != nil) [enc_ms endEncoding];
                        gate21_rc = 57;
                    } else {
                        [enc_ms setComputePipelineState:pso_ms];
                        [enc_ms setBuffer:buf_in  offset:0 atIndex:0];
                        [enc_ms setBuffer:buf_lut offset:0 atIndex:1];
                        [enc_ms setBuffer:buf_cd  offset:0 atIndex:2];
                        [enc_ms setBuffer:buf_sh  offset:0 atIndex:3];
                        [enc_ms setBuffer:buf_rec offset:0 atIndex:4];
                        [enc_ms setBytes:&nblk_ms length:sizeof(nblk_ms) atIndex:5];
                        [enc_ms dispatchThreadgroups:MTLSizeMake(nblk_ms, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                        [enc_ms endEncoding];
                        [cmd_ms commit];
                        [cmd_ms waitUntilCompleted];
                        if ([cmd_ms status] != MTLCommandBufferStatusCompleted) {
                            fprintf(stderr, "FAIL: Gate 21 Metal command buffer did not complete (status=%ld)!\n",
                                    (long)[cmd_ms status]);
                            gate21_rc = 58;
                        } else {
                            const uint8_t*  g_cd  = (const uint8_t*)[buf_cd contents];
                            const uint16_t* g_sh  = (const uint16_t*)[buf_sh contents];
                            const float*    g_rec = (const float*)[buf_rec contents];
                            int ms_mismatches = 0;
                            int ms_outer_240  = 0;
                            for (uint32_t oct = 0u; oct < nblk_ms * 8u; ++oct) {
                                uint8_t c_sh = 0u;
                                uint8_t c_cd = scar_conway_sloane_encode_vec8_ms_fast(&h_in[(size_t)oct * 8u], &c_sh);
                                uint8_t m_cd = g_cd[oct];
                                uint32_t m_sh = scar_core_e8_ms_unpack_octad((uint32_t)g_sh[oct >> 3], oct & 7u);
                                if (c_cd != m_cd || (uint32_t)c_sh != m_sh) ++ms_mismatches;
                                if (oct < 240u && m_cd == (uint8_t)(oct + 1u) && m_sh == 3u) ++ms_outer_240;
                                float mu = (m_cd != 0u) ? scar_core_e8_ms_shell_mul_f32(m_sh) : 0.0f;
                                for (uint32_t k = 0u; k < 8u; ++k) {
                                    float exp_v = mu * lut_ms[m_cd][k];
                                    if (g_rec[(size_t)oct * 8u + k] != exp_v) ++ms_mismatches;
                                }
                            }
                            printf("[Gate 21] Paper 0 Metal E8-MultiShell 0-ULP GPU Kernel: outer_240=%d/240, mismatches=%d\n",
                                   ms_outer_240, ms_mismatches);
                            if (ms_outer_240 != 240 || ms_mismatches != 0) {
                                fprintf(stderr, "FAIL: Gate 21 Metal E8-MultiShell GPU verification failed!\n");
                                gate21_rc = 58;
                            }
                        }
                    }
                }
            }
            if (gate21_rc != 0) {
                scar_metal_engine_free(m_eng); scar_cpu_engine_free(c_eng);
                unlink(sfield_path); unlink(uscar_path);
                return gate21_rc;
            }
        }

        /* --------------------------------------------------------------------
         * Gate 22: Wave 6A Metal Zero-Copy Parity (SCAR_SFIELD_FLAG_MOS_DUAL_CONE +
         *          Palindromic Strang r_tot=24 + Polar R_+ x S^2 PointScarFlow 3D!)
         * -------------------------------------------------------------------- */
        {
            ScopedTempFile f_6a("wave6a_dc_strang_p3d", ".sfield.scar");
            ScarEngineConfig c6a;
            scar_default_config(&c6a, 128u);
            c6a.num_cycles = 2u;
            c6a.base_rank = 24u;
            c6a.scar_rank = 4u;
            c6a.num_mos_experts = 8u;
            c6a.mos_top_k = 2u;
            c6a.mos_rank = 6u; /* r_tot = 24 + 2*6 = 36 > SCAR_CAYLEY_R_TILE_MAX (24) -> 2K-1 Palindromic Strang on Metal! */
            c6a.enable_mos_dual_cone = 1u;
            c6a.enable_point_3d = 1u;
            const char* s6a = "Wave 6A Metal Zero-Copy Dual-Cone R_mix + Palindromic Strang + Polar PointScarFlow 3D!";
            if (scar_build_crystal_model_v9(f_6a.path, &c6a, reinterpret_cast<const uint8_t*>(s6a), strlen(s6a)) != 0) {
                fprintf(stderr, "FAIL: Gate 22 build Wave 6A v9 failed!\n");
                scar_metal_engine_free(m_eng); scar_cpu_engine_free(c_eng);
                unlink(sfield_path); unlink(uscar_path);
                return 59;
            }
            ScarCpuEngine* c6 = nullptr;
            ScarMetalEngine* m6 = nullptr;
            if (scar_cpu_engine_load_mmap(f_6a.path, nullptr, &c6) != 0 ||
                scar_metal_engine_load_zero_copy(f_6a.path, nullptr, &m6) != 0) {
                fprintf(stderr, "FAIL: Gate 22 load Wave 6A engines failed!\n");
                if (c6) scar_cpu_engine_free(c6);
                if (m6) scar_metal_engine_free(m6);
                scar_metal_engine_free(m_eng); scar_cpu_engine_free(c_eng);
                unlink(sfield_path); unlink(uscar_path);
                return 60;
            }
            ScarEngineConfig g6m = {};
            int dc_cfg_ok = (scar_metal_engine_get_config(m6, &g6m) == 0 && g6m.enable_mos_dual_cone == 1u) ? 1 : 0;
            ScarBusStateO1 bs_c6 = {}, bs_m6 = {};
            int g22_ok = dc_cfg_ok &&
                         scar_cpu_bus_state_init(c6, 1u, &bs_c6) == 0 &&
                         scar_metal_bus_state_init(m6, 1u, &bs_m6) == 0;
            double cos_6a_log = 0.0, cos_6a_3d = 0.0;
            if (g22_ok) {
                const uint32_t T6 = 64u;
                std::vector<float> lc(T6 * 256u), lm(T6 * 256u), pc(T6 * 256u), pm(T6 * 256u);
                std::vector<uint8_t> ac(T6), am(T6);
                int rcc = scar_cpu_forward_sequence(c6, &bs_c6, reinterpret_cast<const uint8_t*>(s6a), 1u, T6, lc.data(), pc.data(), ac.data(), nullptr);
                int rcm = scar_metal_forward_sequence(m6, &bs_m6, reinterpret_cast<const uint8_t*>(s6a), 1u, T6, lm.data(), pm.data(), am.data(), nullptr);
                cos_6a_log = scar_test_cos_strict_f64(lc.data(), lm.data(), lc.size());
                std::vector<float> z6(128u), xyzc(128u * 3u), xyzm(128u * 3u);
                scar_build_harmonic_unit_frame_f32(z6.data(), 1, 128, 6022ULL);
                int r3c = scar_cpu_point_flow_3d_infer(c6, z6.data(), 128u, 6u, xyzc.data());
                int r3m = scar_metal_point_flow_3d_infer(m6, z6.data(), 128u, 6u, xyzm.data());
                cos_6a_3d = scar_test_cos_strict_f64(xyzc.data(), xyzm.data(), xyzc.size());
                g22_ok = (rcc == 0 && rcm == 0 && r3c == 0 && r3m == 0 &&
                          scar_isfinite_f64(cos_6a_log) && cos_6a_log > 0.99999 &&
                          scar_isfinite_f64(cos_6a_3d) && cos_6a_3d > 0.99999 &&
                          ac == am);
            }
            scar_cpu_bus_state_free(&bs_c6);
            scar_metal_bus_state_free(&bs_m6);
            scar_cpu_engine_free(c6);
            scar_metal_engine_free(m6);
            printf("[Gate 22] Wave 6A/7A-2 Metal (Dual-Cone MoS + Palindromic Strang r_tot=36 + Polar 3D): dc_cfg=%d | cos_logits=%.7f | cos_3d=%.7f\n",
                   dc_cfg_ok, cos_6a_log, cos_6a_3d);
            if (!g22_ok) {
                fprintf(stderr, "FAIL: Gate 22 Wave 6A Metal parity failed!\n");
                scar_metal_engine_free(m_eng); scar_cpu_engine_free(c_eng);
                unlink(sfield_path); unlink(uscar_path);
                return 61;
            }
        }

        /* --------------------------------------------------------------------
         * Gate 23: Wave 6B Metal Zero-Copy Acceleration & Multi-Window mmap:
         *   23a. Multi-Window ScarMetalZeroCopyFile (64 KiB cap -> >=4 windows,
         *        no split tensors, adversarial bounds/env parser, end-to-end
         *        multi-window ScarMetalEngine forward + GhostJump parity!)
         *   23b. 1-TG Pre-Stage + half4 Octad FMA + Per-Block-64 2^E scale
         *        (O=3072=12 tiles, I=1280>1024, r_s=265>256 & %4!=0, mixed-scale
         *        [4.0, 1e-6], subnormals 1.4e-42, NaN/+-Inf/+-FLT_MAX, zero row,
         *        and r_s=0 cross-SIMD barrier!)
         *   23c. Zero-Sync scar_metal_encode_oblique_proj_into (2 stages in 1
         *        MTLCommandBuffer with non-zero offsets vs C99 reference!)
         *   23d. Single-token decode micro-benchmark (1-TG Pre-Stage vs fused)
         * -------------------------------------------------------------------- */
        {
            int g23_rc = 0;
            /* 23a. Multi-Window Zero-Copy mmap & end-to-end multi-window engine */
            ScopedTempFile f_6b("wave6b_mw", ".sfield.scar");
            ScarEngineConfig c6b;
            scar_default_config(&c6b, 256u);
            c6b.num_cycles      = 2u;
            c6b.base_rank       = 12u;
            c6b.scar_rank       = 13u;
            c6b.num_mos_experts = 8u;
            c6b.mos_top_k       = 2u;
            c6b.mos_rank        = 4u;
            c6b.enable_point_3d = 0u;
            const char* s6b = "Wave 6B Multi-Window mmap <= 2 GiB + 1-TG Pre-Stage + half4 Octad FMA + Unlimited o_tiles!";
            bool ok_23a = false;
            size_t mw_win_cnt = 0u;
            double cos_mw_log = 0.0, cos_mw_gj = 0.0;
            if (scar_build_crystal_model_v9(f_6b.path, &c6b, reinterpret_cast<const uint8_t*>(s6b), strlen(s6b)) == 0) {
                /* Direct ScarMetalZeroCopyFile unit test with 64 KiB window cap */
                ScarMetalZeroCopyFile zc_mw;
                if (scar_metal_zc_mmap_open(f_6b.path, false, &zc_mw) == 0 && zc_mw.mmap_ptr != nullptr) {
                    const uint8_t* raw_b = static_cast<const uint8_t*>(zc_mw.mmap_ptr);
                    ScarFieldHeaderV9 h6b = {};
                    memcpy(&h6b, raw_b, sizeof(h6b));
                    std::vector<ScarMetalZcSpan> sp6b;
                    sp6b.reserve(h6b.num_descriptors);
                    for (uint32_t i = 0u; i < h6b.num_descriptors; ++i) {
                        ScarTensorDescV9 d_i = {};
                        memcpy(&d_i, raw_b + h6b.desc_offset + (size_t)i * sizeof(ScarTensorDescV9), sizeof(d_i));
                        if (d_i.byte_len > 0ULL) {
                            sp6b.push_back({(size_t)d_i.byte_offset, (size_t)d_i.byte_len});
                        }
                    }
                    /* Adversarial: num_spans == 0 when aligned_len > win_cap MUST fail closed */
                    bool bad_nospan = (scar_metal_zc_attach_windows(dev, &zc_mw, nullptr, 0u, 65536u) != 0);
                    /* Adversarial (Pair P1-2): 0 < override < page_sz clamps to page_sz (multi-window, NOT 1 window!) */
                    bool sub_pg_ok = (scar_metal_zc_attach_windows(dev, &zc_mw, sp6b.data(), sp6b.size(), 4096u) == 0 &&
                                      zc_mw.window_count() > 1u && zc_mw.verify_zero_copy());
                    bool att_ok = (scar_metal_zc_attach_windows(dev, &zc_mw, sp6b.data(), sp6b.size(), 65536u) == 0);
                    mw_win_cnt = zc_mw.window_count();
                    bool zc_v = zc_mw.verify_zero_copy();
                    bool tot_ok = (zc_mw.total_window_bytes() >= zc_mw.file_len);
                    bool span_bytes_ok = true;
                    @autoreleasepool {
                        for (const ScarMetalZcSpan& sp : sp6b) {
                            id<MTLBuffer> wb = nil;
                            NSUInteger wo = 0u;
                            if (scar_metal_zc_resolve(&zc_mw, sp.off, sp.len, &wb, &wo) != 0 || wb == nil) {
                                span_bytes_ok = false;
                                break;
                            }
                            const uint8_t* wp = static_cast<const uint8_t*>([wb contents]) + wo;
                            if (memcmp(wp, raw_b + sp.off, sp.len) != 0) {
                                span_bytes_ok = false;
                                break;
                            }
                        }
                    }
                    /* Adversarial resolve rejections: len=0, EOF over-read, overflow */
                    id<MTLBuffer> dummy_b = nil;
                    NSUInteger dummy_o = 0u;
                    bool bad_res = (scar_metal_zc_resolve(&zc_mw, 0u, 0u, &dummy_b, &dummy_o) != 0) &&
                                   (scar_metal_zc_resolve(&zc_mw, zc_mw.file_len, 1u, &dummy_b, &dummy_o) != 0) &&
                                   (scar_metal_zc_resolve(&zc_mw, SIZE_MAX, 64u, &dummy_b, &dummy_o) != 0);
                    /* Single-window test on USCARv2 file (Law-10 zero-autorelease predicate!) */
                    ScarMetalZeroCopyFile zc_us;
                    bool us_ok = (scar_metal_zc_mmap_open(uscar_path, true, &zc_us) == 0 &&
                                  scar_metal_zc_attach_single_window(dev, &zc_us) == 0 &&
                                  zc_us.window_count() == 1u &&
                                  zc_us.has_single_buffer() &&
                                  zc_us.verify_zero_copy());
                    zc_us.release_all();
                    zc_mw.release_all();

                    /* Env parser adversarial checks (save & restore pre-existing env var!) */
                    const size_t pg = (size_t)getpagesize();
                    const size_t cap_ref = scar_metal_zc_default_window_cap(dev, pg);
                    const char* prev_env_p = getenv("SCAR_METAL_ZC_WINDOW_BYTES");
                    std::string prev_env_s = (prev_env_p != nullptr) ? std::string(prev_env_p) : std::string();
                    const bool had_prev_env = (prev_env_p != nullptr);
                    setenv("SCAR_METAL_ZC_WINDOW_BYTES", "-1", 1);
                    bool env_neg = (scar_metal_zc_parse_env_window_bytes(pg, cap_ref) == 0u);
                    setenv("SCAR_METAL_ZC_WINDOW_BYTES", "abc", 1);
                    bool env_abc = (scar_metal_zc_parse_env_window_bytes(pg, cap_ref) == 0u);
                    setenv("SCAR_METAL_ZC_WINDOW_BYTES", " 65536", 1);
                    bool env_spc = (scar_metal_zc_parse_env_window_bytes(pg, cap_ref) == 0u);
                    setenv("SCAR_METAL_ZC_WINDOW_BYTES", "65536", 1);
                    bool env_ok  = (scar_metal_zc_parse_env_window_bytes(pg, cap_ref) == 65536u);

                    /* End-to-end multi-window engine load + forward + GhostJump under SCAR_METAL_ZC_WINDOW_BYTES=65536 */
                    ScarCpuEngine* c_mw = nullptr;
                    ScarMetalEngine* m_mw = nullptr;
                    int r_lc = scar_cpu_engine_load_mmap(f_6b.path, nullptr, &c_mw);
                    int r_lm = scar_metal_engine_load_zero_copy(f_6b.path, nullptr, &m_mw);
                    if (had_prev_env) setenv("SCAR_METAL_ZC_WINDOW_BYTES", prev_env_s.c_str(), 1);
                    else unsetenv("SCAR_METAL_ZC_WINDOW_BYTES");

                    bool eng_mw_ok = false;
                    if (r_lc == 0 && r_lm == 0 && c_mw != nullptr && m_mw != nullptr &&
                        scar_metal_is_zero_copy_verified(m_mw) == 1) {
                        ScarBusStateO1 bs_cmw = {}, bs_mmw = {};
                        if (scar_cpu_bus_state_init(c_mw, 1u, &bs_cmw) == 0 &&
                            scar_metal_bus_state_init(m_mw, 1u, &bs_mmw) == 0) {
                            const uint32_t T6b = 48u;
                            std::vector<float> lc(T6b * 256u), lm(T6b * 256u), pc(T6b * 256u), pm(T6b * 256u);
                            std::vector<uint8_t> ac(T6b), am(T6b);
                            int rfc = scar_cpu_forward_sequence(c_mw, &bs_cmw, reinterpret_cast<const uint8_t*>(s6b), 1u, T6b, lc.data(), pc.data(), ac.data(), nullptr);
                            int rfm = scar_metal_forward_sequence(m_mw, &bs_mmw, reinterpret_cast<const uint8_t*>(s6b), 1u, T6b, lm.data(), pm.data(), am.data(), nullptr);
                            cos_mw_log = scar_test_cos_strict_f64(lc.data(), lm.data(), lc.size());

                            VirtualGhostJumpDelta gj_c = {}, gj_m = {};
                            int rigc = scar_ghost_jump_init(&gj_c, 4u, 3u, c6b.d_world);
                            int rigm = scar_ghost_jump_init(&gj_m, 4u, 3u, c6b.d_world);
                            uint8_t bc[3] = {}, bm[3] = {};
                            float sc_c[4] = {}, sc_m[4] = {};
                            int rgc = (rigc == 0) ? scar_cpu_speculative_ghost_jump(c_mw, &bs_cmw, &gj_c, reinterpret_cast<const uint8_t*>(s6b), 16u, 0.25f, bc, sc_c) : -1;
                            int rgm = (rigm == 0) ? scar_metal_speculative_ghost_jump(m_mw, &bs_mmw, &gj_m, reinterpret_cast<const uint8_t*>(s6b), 16u, 0.25f, bm, sc_m) : -1;
                            scar_ghost_jump_free(&gj_c);
                            scar_ghost_jump_free(&gj_m);
                            cos_mw_gj = scar_test_cos_strict_f64(sc_c, sc_m, 4u);

                            eng_mw_ok = (rfc == 0 && rfm == 0 && rgc == 0 && rgm == 0 &&
                                         scar_isfinite_f64(cos_mw_log) && cos_mw_log > 0.99999 &&
                                         scar_isfinite_f64(cos_mw_gj) && cos_mw_gj > 0.99999 &&
                                         ac == am && memcmp(bc, bm, 3u) == 0);
                            scar_cpu_bus_state_free(&bs_cmw);
                            scar_metal_bus_state_free(&bs_mmw);
                        }
                    }
                    if (c_mw) scar_cpu_engine_free(c_mw);
                    if (m_mw) scar_metal_engine_free(m_mw);

                    ok_23a = (bad_nospan && sub_pg_ok && att_ok && mw_win_cnt >= 4u && zc_v && tot_ok &&
                              span_bytes_ok && bad_res && us_ok &&
                              env_neg && env_abc && env_spc && env_ok && eng_mw_ok);
                }
            }

            /* 23b/23c/23d. Direct GPU kernel tests: 1-TG Pre-Stage extremes, Zero-Sync Oblique Proj, & Speedup */
            bool ok_23b = false, ok_23c = false, ok_23d = false;
            double cos_mix = 0.0, cos_sub = 0.0, cos_r0 = 0.0, cos_obl = 0.0, speedup_6b = 0.0;
            @autoreleasepool {
                id<MTLLibrary> lib6b = scar_metal_load_library_common(
                    dev, (const void*)&scar_metal_engine_load_zero_copy, "Gate23",
                    @[@"k_e8_fwht64_gemm_prestage", @"k_e8_fwht64_ternary_gemm_pre", @"k_e8_fwht64_ternary_gemm",
                      @"scar_metal_oblique_proj_apply_kernel", @"scar_metal_oblique_proj_apply_tiled32_r16_kernel",
                      @"scar_metal_oblique_proj_apply_tiled32_kernel"]);
                id<MTLCommandQueue> q6b = [dev newCommandQueue];
                if (lib6b != nil && q6b != nil) {
                    id<MTLComputePipelineState> pso_pre  = scar_metal_make_pso_common(dev, lib6b, "k_e8_fwht64_gemm_prestage", "Gate23");
                    id<MTLComputePipelineState> pso_cons = scar_metal_make_pso_common(dev, lib6b, "k_e8_fwht64_ternary_gemm_pre", "Gate23");
                    id<MTLComputePipelineState> pso_fus  = scar_metal_make_pso_common(dev, lib6b, "k_e8_fwht64_ternary_gemm", "Gate23");
                    id<MTLComputePipelineState> pso_ofb  = scar_metal_make_pso_common(dev, lib6b, "scar_metal_oblique_proj_apply_kernel", "Gate23");
                    id<MTLComputePipelineState> pso_o16  = scar_metal_make_pso_common(dev, lib6b, "scar_metal_oblique_proj_apply_tiled32_r16_kernel", "Gate23");
                    id<MTLComputePipelineState> pso_o64  = scar_metal_make_pso_common(dev, lib6b, "scar_metal_oblique_proj_apply_tiled32_kernel", "Gate23");

                    if (pso_pre && pso_cons && pso_fus && pso_ofb && pso_o16 && pso_o64) {
                        /* 23b: O=3072 (12 tiles), I=1280 (>1024), r_s=265 (>256 & %4!=0), N=6 adversarial rows */
                        const uint32_t N6 = 6u, O6 = 3072u, I6 = 1280u, RS6 = 265u;
                        const uint32_t e8_g = I6 / 8u;
                        const uint32_t a_rb = scar_ternary_row_bytes(I6);
                        const uint32_t b_rb = scar_ternary_row_bytes(RS6);
                        std::vector<float> h_x((size_t)N6 * I6, 0.0f);
                        std::vector<uint8_t> h_codes((size_t)O6 * e8_g, 0u);
                        std::vector<uint8_t> h_ta((size_t)RS6 * a_rb, 0u);
                        std::vector<uint8_t> h_tb((size_t)O6 * b_rb, 0u);

                        /* Deterministic weights; force vacuum 0x00 on block 0 (first 8 octads) to stress Row 1 mixed-scale! */
                        for (uint32_t o = 0u; o < O6; ++o) {
                            for (uint32_t g = 0u; g < e8_g; ++g) {
                                h_codes[(size_t)o * e8_g + g] = (g < 8u) ? 0u : (uint8_t)(1u + ((o * 31u + g * 17u) % 240u));
                            }
                            for (uint32_t bi = 0u; bi < b_rb; ++bi) {
                                uint8_t pk = 0u;
                                for (uint32_t s = 0u; s < 4u && (bi * 4u + s) < RS6; ++s) {
                                    uint32_t v = (o * 7u + bi * 13u + s * 3u) % 5u;
                                    uint8_t cd = (v == 0u) ? 1u : ((v == 1u) ? 2u : 0u);
                                    pk |= (uint8_t)(cd << (s * 2u));
                                }
                                h_tb[(size_t)o * b_rb + bi] = pk;
                            }
                        }
                        for (uint32_t r = 0u; r < RS6; ++r) {
                            for (uint32_t bi = 0u; bi < a_rb; ++bi) {
                                uint8_t pk = 0u;
                                for (uint32_t s = 0u; s < 4u && (bi * 4u + s) < I6; ++s) {
                                    uint32_t v = (r * 11u + bi * 5u + s * 7u) % 5u;
                                    uint8_t cd = (v == 0u) ? 1u : ((v == 1u) ? 2u : 0u);
                                    pk |= (uint8_t)(cd << (s * 2u));
                                }
                                h_ta[(size_t)r * a_rb + bi] = pk;
                            }
                        }
                        /* Row 0: normal unit frame; Row 1: mixed-scale [4.0 in blk0, 1e-6 in blk1..19];
                         * Row 2: pure subnormals 1.4e-42f; Row 3: NaN + +-Inf + +-0.5*FLT_MAX; Row 4: exact zero;
                         * Row 5: 34-decade contrast [1e30f in blk0 (vacuum E8), 1e-4f in blk1..19 -> e_blk ~ -113]! */
                        scar_build_harmonic_unit_frame_f32(h_x.data(), 1, I6, 6231ULL);
                        for (uint32_t c = 0u; c < 64u; ++c) h_x[(size_t)1u * I6 + c] = ((c & 1u) ? 4.0f : -4.0f);
                        for (uint32_t c = 64u; c < I6; ++c) h_x[(size_t)1u * I6 + c] = 1e-6f * (((c * 13u) & 1u) ? 1.0f : -0.75f);
                        for (uint32_t c = 0u; c < I6; ++c) h_x[(size_t)2u * I6 + c] = 1.4e-42f * (((c * 7u + 1u) & 1u) ? 1.0f : -1.0f);
                        h_x[(size_t)3u * I6 + 0u] = (float)NAN;
                        h_x[(size_t)3u * I6 + 1u] = INFINITY;
                        h_x[(size_t)3u * I6 + 2u] = -INFINITY;
                        for (uint32_t c = 64u; c < 128u; ++c) h_x[(size_t)3u * I6 + c] = ((c & 1u) ? 0.5f * FLT_MAX : -0.5f * FLT_MAX);
                        for (uint32_t c = 0u; c < 64u; ++c) h_x[(size_t)5u * I6 + c] = ((c & 1u) ? 1e30f : -1e30f);
                        for (uint32_t c = 64u; c < I6; ++c) h_x[(size_t)5u * I6 + c] = 1e-4f * (((c * 17u + 1u) & 1u) ? 1.0f : -0.5f);

                        std::vector<float> h_signs(I6, 1.0f);
                        const float* can_s64 = scar_get_canonical_signs64();
                        for (uint32_t c = 0u; c < I6; ++c) h_signs[c] = can_s64[c & 63u];

                        std::vector<uint16_t> h_sh1((size_t)O6 * (I6 >> 6u), SCAR_E8_MS_PACK_SHELL1_U16);
                        std::vector<float> y_cpu_rs((size_t)N6 * O6, 0.0f);
                        std::vector<float> y_cpu_r0((size_t)N6 * O6, 0.0f);
                        scar_simd_e8_ms_ternary_gemm_f32(h_x.data(), h_codes.data(), h_sh1.data(), h_ta.data(), h_tb.data(),
                                                         h_signs.data(), 1.0f, 0.5f, y_cpu_rs.data(),
                                                         (int)N6, (int)O6, (int)I6, (int)RS6);
                        scar_simd_e8_ms_ternary_gemm_f32(h_x.data(), h_codes.data(), h_sh1.data(), nullptr, nullptr,
                                                         h_signs.data(), 1.0f, 0.0f, y_cpu_r0.data(),
                                                         (int)N6, (int)O6, (int)I6, 0);

                        id<MTLBuffer> bx    = [dev newBufferWithBytes:h_x.data() length:h_x.size() * sizeof(float) options:MTLResourceStorageModeShared];
                        id<MTLBuffer> bc    = [dev newBufferWithBytes:h_codes.data() length:h_codes.size() options:MTLResourceStorageModeShared];
                        id<MTLBuffer> bsh1  = [dev newBufferWithBytes:h_sh1.data() length:h_sh1.size() * sizeof(uint16_t) options:MTLResourceStorageModeShared];
                        id<MTLBuffer> bta   = [dev newBufferWithBytes:h_ta.data() length:h_ta.size() options:MTLResourceStorageModeShared];
                        id<MTLBuffer> btb   = [dev newBufferWithBytes:h_tb.data() length:h_tb.size() options:MTLResourceStorageModeShared];
                        id<MTLBuffer> bs64  = [dev newBufferWithBytes:scar_get_canonical_signs64() length:64u * sizeof(float) options:MTLResourceStorageModeShared];
                        id<MTLBuffer> blut  = [dev newBufferWithBytes:scar_get_canonical_e8_lut() length:256u * 8u * sizeof(float) options:MTLResourceStorageModeShared];
                        id<MTLBuffer> bzero = [dev newBufferWithLength:4096 options:MTLResourceStorageModeShared];
                        id<MTLBuffer> bmeta = [dev newBufferWithLength:(size_t)N6 * sizeof(ScarGpuGemmPreMeta) options:MTLResourceStorageModeShared];
                        id<MTLBuffer> bxrh  = [dev newBufferWithLength:(size_t)N6 * I6 * sizeof(uint16_t) options:MTLResourceStorageModeShared];
                        id<MTLBuffer> bblk  = [dev newBufferWithLength:(size_t)N6 * (I6 >> 6u) * sizeof(float) options:MTLResourceStorageModeShared];
                        id<MTLBuffer> bzt   = [dev newBufferWithLength:(size_t)N6 * RS6 * sizeof(float) options:MTLResourceStorageModeShared];
                        id<MTLBuffer> by1   = [dev newBufferWithLength:(size_t)N6 * O6 * sizeof(float) options:MTLResourceStorageModeShared];
                        id<MTLBuffer> by0   = [dev newBufferWithLength:(size_t)N6 * O6 * sizeof(float) options:MTLResourceStorageModeShared];
                        if (bzero) memset([bzero contents], 0, 4096);

                        auto run_pre_gemm = [&](uint32_t rs_v, float gam_v, id<MTLBuffer> out_y) -> bool {
                            ScarGpuGemmParams gp = {};
                            gp.N_max = N6; gp.O = O6; gp.I = I6; gp.r_s = rs_v;
                            gp.tau_base = 1.0f; gp.gamma_scar = gam_v;
                            gp.use_indirect = 0u; gp.tier_slot = 0u;
                            id<MTLCommandBuffer> cmd = [q6b commandBuffer];
                            id<MTLComputeCommandEncoder> enc = (cmd != nil) ? [cmd computeCommandEncoder] : nil;
                            if (!cmd || !enc) return false;
                            const NSUInteger ptg = scar_metal_clamped_tg_256(pso_pre);
                            const NSUInteger ctg = scar_metal_clamped_tg_256(pso_cons);
                            [enc setComputePipelineState:pso_pre];
                            [enc setBytes:&gp length:sizeof(gp) atIndex:0];
                            [enc setBuffer:bx offset:0 atIndex:1];
                            [enc setBuffer:(rs_v > 0u ? bta : bzero) offset:0 atIndex:2];
                            [enc setBuffer:bs64 offset:0 atIndex:3];
                            [enc setBuffer:bzero offset:0 atIndex:4];
                            [enc setBuffer:bzero offset:0 atIndex:5];
                            [enc setBuffer:bmeta offset:0 atIndex:6];
                            [enc setBuffer:bxrh offset:0 atIndex:7];
                            [enc setBuffer:bblk offset:0 atIndex:8];
                            [enc setBuffer:bzt offset:0 atIndex:9];
                            [enc dispatchThreadgroups:MTLSizeMake(N6, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(ptg, 1u, 1u)];

                            const uint32_t ot = (O6 + SCAR_METAL_GEMM_O_TILE_ROWS - 1u) / SCAR_METAL_GEMM_O_TILE_ROWS;
                            [enc setComputePipelineState:pso_cons];
                            [enc setBytes:&gp length:sizeof(gp) atIndex:0];
                            [enc setBuffer:bmeta offset:0 atIndex:1];
                            [enc setBuffer:bxrh offset:0 atIndex:2];
                            [enc setBuffer:bblk offset:0 atIndex:3];
                            [enc setBuffer:bzt offset:0 atIndex:4];
                            [enc setBuffer:bc offset:0 atIndex:5];
                            [enc setBuffer:(rs_v > 0u ? btb : bzero) offset:0 atIndex:6];
                            [enc setBuffer:blut offset:0 atIndex:7];
                            [enc setBuffer:bzero offset:0 atIndex:8];
                            [enc setBuffer:bzero offset:0 atIndex:9];
                            [enc setBuffer:out_y offset:0 atIndex:10];
                            [enc setBuffer:bsh1 offset:0 atIndex:11];
                            [enc dispatchThreadgroups:MTLSizeMake(N6, ot, 1u) threadsPerThreadgroup:MTLSizeMake(ctg, 1u, 1u)];
                            [enc endEncoding];
                            return scar_metal_commit_and_wait_common(cmd, -1) == 0;
                        };

                        if (bx && bc && bsh1 && bta && btb && bs64 && blut && bzero && bmeta && bxrh && bblk && bzt && by1 && by0 &&
                            run_pre_gemm(RS6, 0.5f, by1) && run_pre_gemm(0u, 0.0f, by0)) {
                            const float* gm1 = static_cast<const float*>([by1 contents]);
                            const float* gm0 = static_cast<const float*>([by0 contents]);
                            double cos_norm = scar_test_cos_strict_f64(y_cpu_rs.data(), gm1, O6);
                            /* Note: Row 1 has E8 vacuum on block 0, so base E8 depends purely on 1e-6 blocks!
                             * Test r_s=0 mixed-scale (pure E8!) AND r_s=265 mixed-scale! */
                            cos_mix = scar_test_cos_strict_f64(y_cpu_r0.data() + O6, gm0 + O6, O6);
                            double cos_mix_rs = scar_test_cos_strict_f64(y_cpu_rs.data() + O6, gm1 + O6, O6);
                            cos_sub = scar_test_cos_strict_f64(y_cpu_rs.data() + 2u * O6, gm1 + 2u * O6, O6);
                            cos_r0  = scar_test_cos_strict_f64(y_cpu_r0.data(), gm0, O6);
                            bool row3_fin = scar_test_all_finite_f32(gm1 + 3u * O6, O6);
                            bool row3_nz = false;
                            for (uint32_t o = 0u; o < O6; ++o) {
                                if (fabsf(gm1[(size_t)3u * O6 + o]) > 0.0f) { row3_nz = true; break; }
                            }
                            bool row4_zero = true;
                            for (uint32_t o = 0u; o < O6; ++o) {
                                if (gm1[(size_t)4u * O6 + o] != 0.0f || gm0[(size_t)4u * O6 + o] != 0.0f) {
                                    row4_zero = false;
                                    break;
                                }
                            }
                            /* Row 5 (34-decade contrast [1e30f, 1e-4f]): verify non-zero & finite parity vs CPU */
                            bool row5_ok = scar_test_all_finite_f32(gm0 + 5u * O6, O6) &&
                                           scar_test_all_finite_f32(gm1 + 5u * O6, O6);
                            double cos_row5 = scar_test_cos_strict_f64(y_cpu_r0.data() + 5u * O6, gm0 + 5u * O6, O6);
                            ok_23b = (cos_norm > 0.99999 && cos_mix > 0.99999 && cos_mix_rs > 0.99999 &&
                                      cos_sub > 0.99999 && cos_r0 > 0.99999 &&
                                      row3_fin && row3_nz && row4_zero && row5_ok && cos_row5 > 0.99999);
                        }

                        /* 23c: Zero-Sync scar_metal_encode_oblique_proj_into (2 stages in 1 MTLCommandBuffer with offsets) */
                        {
                            const uint32_t d_ob = 64u, nf_ob = 48u, r_ob = 8u;
                            std::vector<float> uj(d_ob * r_ob), ut(d_ob * r_ob), xin(d_ob * nf_ob), yref1(d_ob * nf_ob), yref(d_ob * nf_ob);
                            scar_test_build_m56_oblique_basis(d_ob, r_ob, uj.data(), ut.data());
                            scar_test_fill_m56_oblique_frames(xin.data(), d_ob, nf_ob);
                            ScarObliqueProjector proj_ref = {};
                            proj_ref.dim = d_ob; proj_ref.eff_rank = r_ob;
                            proj_ref.u_j = uj.data(); proj_ref.u_tilde_j = ut.data();
                            scar_oblique_projector_apply_2e_f32(&proj_ref, xin.data(), nf_ob, yref1.data());
                            scar_oblique_projector_apply_2e_f32(&proj_ref, yref1.data(), nf_ob, yref.data());
                            /* Apply twice (idempotent projection: P^2 == P) with 256B non-zero offsets! */
                            const size_t pad = 256u;
                            const size_t ub = uj.size() * sizeof(float);
                            const size_t xb = xin.size() * sizeof(float);
                            id<MTLBuffer> bu_slab = [dev newBufferWithLength:pad + 2u * ub options:MTLResourceStorageModeShared];
                            id<MTLBuffer> bx_slab = [dev newBufferWithLength:pad + 3u * xb options:MTLResourceStorageModeShared];
                            if (bu_slab && bx_slab) {
                                uint8_t* up = static_cast<uint8_t*>([bu_slab contents]);
                                uint8_t* xp = static_cast<uint8_t*>([bx_slab contents]);
                                memcpy(up + pad, uj.data(), ub);
                                memcpy(up + pad + ub, ut.data(), ub);
                                memcpy(xp + pad, xin.data(), xb);
                                id<MTLCommandBuffer> cmd = [q6b commandBuffer];
                                id<MTLComputeCommandEncoder> enc = (cmd != nil) ? [cmd computeCommandEncoder] : nil;
                                if (cmd && enc) {
                                    /* Adversarial Law-8 & overlap checks: misaligned offset, OOB offset, partial overlap */
                                    int rc_mis = scar_metal_encode_oblique_proj_into(
                                        enc, pso_ofb, pso_o16, pso_o64,
                                        bu_slab, pad + 2u, bu_slab, pad + ub,
                                        bx_slab, pad, bx_slab, pad + xb, d_ob, nf_ob, r_ob);
                                    int rc_oob = scar_metal_encode_oblique_proj_into(
                                        enc, pso_ofb, pso_o16, pso_o64,
                                        bu_slab, pad, bu_slab, pad + ub,
                                        bx_slab, pad, bx_slab, pad + 3u * xb, d_ob, nf_ob, r_ob);
                                    int rc_ovl = scar_metal_encode_oblique_proj_into(
                                        enc, pso_ofb, pso_o16, pso_o64,
                                        bu_slab, pad, bu_slab, pad + ub,
                                        bx_slab, pad, bx_slab, pad + 64u, d_ob, nf_ob, r_ob);
                                    int rc1 = scar_metal_encode_oblique_proj_into(
                                        enc, pso_ofb, pso_o16, pso_o64,
                                        bu_slab, pad, bu_slab, pad + ub,
                                        bx_slab, pad, bx_slab, pad + xb,
                                        d_ob, nf_ob, r_ob);
                                    int rc2 = scar_metal_encode_oblique_proj_into(
                                        enc, pso_ofb, pso_o16, pso_o64,
                                        bu_slab, pad, bu_slab, pad + ub,
                                        bx_slab, pad + xb, bx_slab, pad + 2u * xb,
                                        d_ob, nf_ob, r_ob);
                                    [enc endEncoding];
                                    if (rc_mis != 0 && rc_oob != 0 && rc_ovl != 0 &&
                                        rc1 == 0 && rc2 == 0 && scar_metal_commit_and_wait_common(cmd, -1) == 0) {
                                        const float* yout = reinterpret_cast<const float*>(xp + pad + 2u * xb);
                                        cos_obl = scar_test_cos_strict_f64(yref.data(), yout, yref.size());
                                        ok_23c = (scar_isfinite_f64(cos_obl) && cos_obl > 0.999999);
                                    }
                                }
                            }
                        }

                        /* 23d: Decode micro-benchmark (N=1, O=16384=64 tiles, I=1024, r_s=32): 1-TG Pre-Stage vs Fused */
                        {
                            const uint32_t Ob = 16384u, Ib = 1024u, RSb = 32u, ot_b = Ob / SCAR_METAL_GEMM_O_TILE_ROWS;
                            id<MTLBuffer> bxb  = [dev newBufferWithLength:Ib * sizeof(float) options:MTLResourceStorageModeShared];
                            id<MTLBuffer> bcb  = [dev newBufferWithLength:(size_t)scar_op_e8_bytes(Ob, Ib) options:MTLResourceStorageModeShared];
                            id<MTLBuffer> bshb = [dev newBufferWithLength:(size_t)scar_op_e8_shells_bytes(Ob, Ib) options:MTLResourceStorageModeShared];
                            id<MTLBuffer> btab = [dev newBufferWithLength:(size_t)RSb * scar_ternary_row_bytes(Ib) options:MTLResourceStorageModeShared];
                            id<MTLBuffer> btbb = [dev newBufferWithLength:(size_t)Ob * scar_ternary_row_bytes(RSb) options:MTLResourceStorageModeShared];
                            id<MTLBuffer> byb  = [dev newBufferWithLength:Ob * sizeof(float) options:MTLResourceStorageModeShared];
                            if (bxb && bcb && bshb && btab && btbb && byb && bs64 && blut && bzero && bmeta && bxrh && bblk && bzt) {
                                scar_build_harmonic_unit_frame_f32(static_cast<float*>([bxb contents]), 1, Ib, 7777ULL);
                                memset([bcb contents], 17, (size_t)scar_op_e8_bytes(Ob, Ib));
                                memset([bshb contents], 0x55, (size_t)scar_op_e8_shells_bytes(Ob, Ib));
                                memset([btab contents], 0x55, (size_t)RSb * scar_ternary_row_bytes(Ib));
                                memset([btbb contents], 0x55, (size_t)Ob * scar_ternary_row_bytes(RSb));
                                ScarGpuGemmParams gpb = {1u, Ob, Ib, RSb, 1.0f, 0.5f, 0u, 0u};
                                const NSUInteger ptg = scar_metal_clamped_tg_256(pso_pre);
                                const NSUInteger ctg = scar_metal_clamped_tg_256(pso_cons);
                                const NSUInteger ftg = scar_metal_clamped_tg_256(pso_fus);
                                const int iters = 16;

                                auto run_bench = [&](bool use_pre) -> double {
                                    /* Warmup + timed batch inside 1 cmd buffer */
                                    for (int w = 0; w < 2; ++w) {
                                        double t0 = CFAbsoluteTimeGetCurrent();
                                        id<MTLCommandBuffer> cmd = [q6b commandBuffer];
                                        id<MTLComputeCommandEncoder> enc = (cmd != nil) ? [cmd computeCommandEncoder] : nil;
                                        if (!cmd || !enc) return -1.0;
                                        int reps = (w == 0) ? 2 : iters;
                                        for (int r = 0; r < reps; ++r) {
                                            if (use_pre) {
                                                [enc setComputePipelineState:pso_pre];
                                                [enc setBytes:&gpb length:sizeof(gpb) atIndex:0];
                                                [enc setBuffer:bxb offset:0 atIndex:1];
                                                [enc setBuffer:btab offset:0 atIndex:2];
                                                [enc setBuffer:bs64 offset:0 atIndex:3];
                                                [enc setBuffer:bzero offset:0 atIndex:4];
                                                [enc setBuffer:bzero offset:0 atIndex:5];
                                                [enc setBuffer:bmeta offset:0 atIndex:6];
                                                [enc setBuffer:bxrh offset:0 atIndex:7];
                                                [enc setBuffer:bblk offset:0 atIndex:8];
                                                [enc setBuffer:bzt offset:0 atIndex:9];
                                                [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(ptg, 1u, 1u)];

                                                [enc setComputePipelineState:pso_cons];
                                                [enc setBytes:&gpb length:sizeof(gpb) atIndex:0];
                                                [enc setBuffer:bmeta offset:0 atIndex:1];
                                                [enc setBuffer:bxrh offset:0 atIndex:2];
                                                [enc setBuffer:bblk offset:0 atIndex:3];
                                                [enc setBuffer:bzt offset:0 atIndex:4];
                                                [enc setBuffer:bcb offset:0 atIndex:5];
                                                [enc setBuffer:btbb offset:0 atIndex:6];
                                                [enc setBuffer:blut offset:0 atIndex:7];
                                                [enc setBuffer:bzero offset:0 atIndex:8];
                                                [enc setBuffer:bzero offset:0 atIndex:9];
                                                [enc setBuffer:byb offset:0 atIndex:10];
                                                [enc setBuffer:bshb offset:0 atIndex:11];
                                                [enc dispatchThreadgroups:MTLSizeMake(1u, ot_b, 1u) threadsPerThreadgroup:MTLSizeMake(ctg, 1u, 1u)];
                                            } else {
                                                [enc setComputePipelineState:pso_fus];
                                                [enc setBytes:&gpb length:sizeof(gpb) atIndex:0];
                                                [enc setBuffer:bxb offset:0 atIndex:1];
                                                [enc setBuffer:bcb offset:0 atIndex:2];
                                                [enc setBuffer:btab offset:0 atIndex:3];
                                                [enc setBuffer:btbb offset:0 atIndex:4];
                                                [enc setBuffer:bs64 offset:0 atIndex:5];
                                                [enc setBuffer:blut offset:0 atIndex:6];
                                                [enc setBuffer:bzero offset:0 atIndex:7];
                                                [enc setBuffer:bzero offset:0 atIndex:8];
                                                [enc setBuffer:byb offset:0 atIndex:9];
                                                [enc setBuffer:bshb offset:0 atIndex:10];
                                                [enc dispatchThreadgroups:MTLSizeMake(1u, ot_b, 1u) threadsPerThreadgroup:MTLSizeMake(ftg, 1u, 1u)];
                                            }
                                        }
                                        [enc endEncoding];
                                        if (scar_metal_commit_and_wait_common(cmd, -1) != 0) return -1.0;
                                        double dt = CFAbsoluteTimeGetCurrent() - t0;
                                        if (w == 1) return dt;
                                    }
                                    return -1.0;
                                };
                                double t_fus = run_bench(false);
                                double t_pre = run_bench(true);
                                if (t_fus > 0.0 && t_pre > 0.0) {
                                    speedup_6b = t_fus / t_pre;
                                    ok_23d = true;
                                }
                            }
                        }
                    }
                }
            }

            printf("[Gate 23] Wave 6B Metal (Multi-Win mmap wins=%zu cos=%.7f gj=%.7f | 1-TG PreStage+half4 mix=%.7f sub=%.7f r0=%.7f | ObliqueZS cos=%.7f | DecodeSpeedup=%.2fx): ok=(%d,%d,%d,%d)\n",
                   mw_win_cnt, cos_mw_log, cos_mw_gj, cos_mix, cos_sub, cos_r0, cos_obl, speedup_6b,
                   ok_23a ? 1 : 0, ok_23b ? 1 : 0, ok_23c ? 1 : 0, ok_23d ? 1 : 0);
            if (!(ok_23a && ok_23b && ok_23c && ok_23d)) {
                fprintf(stderr, "FAIL: Gate 23 Wave 6B Metal verification failed!\n");
                g23_rc = 62;
            }
            if (g23_rc != 0) {
                scar_metal_engine_free(m_eng); scar_cpu_engine_free(c_eng);
                unlink(sfield_path); unlink(uscar_path);
                return g23_rc;
            }
        }

        /* ====================================================================
         * GATE 24: Titan Phase 1 Metal Contracts
         *   24a. Bit-exact causality invariance (B=2, ring>0, biorth>0, M=2, MoS>0, F2=(0.0,1))
         *   24b. BiorthogonalDualWheel 0.995f salience decay CPU==Metal parity over 160 steps
         *   24c. scar_metal_evaluate_canonical with d_key=1536 (>1024) & ghost_branches=2
         * ==================================================================== */
        {
            bool ok_24a = false, ok_24b = false, ok_24c = false;
            float max_causal_diff = -1.0f;
            double cos_bio = 0.0;
            float eval_loss_1536 = -1.0f;

            /* 24a & 24b: causal invariance + Biorth decay parity */
            {
                ScopedTempFile g24_f("g24_causal_bio", ".sfield.scar");
                ScarEngineConfig c24;
                scar_default_config(&c24, 128u);
                c24.num_cycles          = 2u;
                c24.ring_len            = 8u;
                c24.biorth_slots        = 8u;
                c24.biorth_buckets      = 2u;
                c24.num_mos_experts     = 4u;
                c24.mos_top_k           = 2u;
                c24.f2_coalesce_theta   = 0.0f;
                c24.f2_max_patch_bytes  = 1u;
                if (scar_build_crystal_model_v9(g24_f.path, &c24,
                                                reinterpret_cast<const uint8_t*>(seed_corpus), strlen(seed_corpus)) == 0) {
                    ScarCpuEngine*   c24e = nullptr;
                    ScarMetalEngine* m24e = nullptr;
                    if (scar_cpu_engine_load_mmap(g24_f.path, nullptr, &c24e) == 0 &&
                        scar_metal_engine_load_zero_copy(g24_f.path, nullptr, &m24e) == 0) {
                        /* 24a: B=2, T=64 causal invariance */
                        const uint32_t B24 = 2u, T24 = 64u;
                        std::vector<uint8_t> sA(B24 * T24), sB(B24 * T24);
                        for (uint32_t b = 0u; b < B24; ++b) {
                            for (uint32_t t = 0u; t < T24; ++t) {
                                uint8_t p = static_cast<uint8_t>('a' + ((t + 5u * b) % 26u));
                                sA[b * T24 + t] = (t < 32u) ? p : static_cast<uint8_t>('A' + ((t + b) % 26u));
                                sB[b * T24 + t] = (t < 32u) ? p : static_cast<uint8_t>('z' - ((t + 3u * b) % 26u));
                            }
                        }
                        ScarBusStateO1 msa = {}, msb = {};
                        if (scar_metal_bus_state_init(m24e, B24, &msa) == 0 &&
                            scar_metal_bus_state_init(m24e, B24, &msb) == 0) {
                            std::vector<float> la(B24 * T24 * 256u), lb(B24 * T24 * 256u);
                            std::vector<uint8_t> aa(B24 * T24), ab(B24 * T24);
                            uint32_t npa = 0u, npb = 0u;
                            if (scar_metal_forward_sequence(m24e, &msa, sA.data(), B24, T24, la.data(), nullptr, aa.data(), &npa) == 0 &&
                                scar_metal_forward_sequence(m24e, &msb, sB.data(), B24, T24, lb.data(), nullptr, ab.data(), &npb) == 0) {
                                max_causal_diff = 0.0f;
                                uint32_t act_mis = 0u;
                                for (uint32_t b = 0u; b < B24; ++b) {
                                    for (uint32_t t = 0u; t < 32u; ++t) {
                                        size_t idx = (size_t)b * T24 + t;
                                        if (aa[idx] != ab[idx]) act_mis++;
                                        for (uint32_t v = 0u; v < 256u; ++v) {
                                            float d = fabsf(la[idx * 256u + v] - lb[idx * 256u + v]);
                                            if (d > max_causal_diff) max_causal_diff = d;
                                        }
                                    }
                                }
                                ok_24a = (npa == B24 * T24 && npb == B24 * T24 && max_causal_diff == 0.0f && act_mis == 0u);
                            }
                        }
                        scar_metal_bus_state_free(&msa);
                        scar_metal_bus_state_free(&msb);

                        /* 24b: Biorth salience decay CPU==Metal parity + GPU anti-freeze over 160 steps */
                        const uint32_t Tb = 160u;
                        std::vector<uint8_t> sb_seq(Tb);
                        for (uint32_t t = 0u; t < Tb; ++t) sb_seq[t] = static_cast<uint8_t>(33u + ((t * 41u + 7u) % 90u));
                        ScarBusStateO1 cb_st = {}, mb_st = {};
                        if (scar_cpu_bus_state_init(c24e, 1u, &cb_st) == 0 &&
                            scar_metal_bus_state_init(m24e, 1u, &mb_st) == 0) {
                            /* Seed all 8 slots identically on CPU and Metal unified memory to 4.0f (anti-freeze check!) */
                            for (uint32_t s = 0u; s < 8u; ++s) {
                                cb_st.biorth_valid[s]    = 1u;
                                cb_st.biorth_salience[s] = 4.0f;
                                mb_st.biorth_valid[s]    = 1u;
                                mb_st.biorth_salience[s] = 4.0f;
                            }
                            std::vector<float> clb(Tb * 256u), mlb(Tb * 256u);
                            std::vector<uint8_t> cab(Tb), mab(Tb);
                            if (scar_cpu_forward_sequence(c24e, &cb_st, sb_seq.data(), 1u, Tb, clb.data(), nullptr, cab.data(), nullptr) == 0 &&
                                scar_metal_forward_sequence(m24e, &mb_st, sb_seq.data(), 1u, Tb, mlb.data(), nullptr, mab.data(), nullptr) == 0) {
                                cos_bio = scar_test_cos_strict_f64(clb.data(), mlb.data(), clb.size());
                                uint32_t am = 0u;
                                for (uint32_t t = 0u; t < Tb; ++t) if (cab[t] == mab[t]) am++;
                                float max_m_sal = 0.0f;
                                bool sal_parity = true;
                                for (uint32_t s = 0u; s < 8u; ++s) {
                                    float ms = mb_st.biorth_salience[s];
                                    if (!scar_isfinite_f32(ms) || ms < 0.0f || fabsf(ms - cb_st.biorth_salience[s]) > 1e-4f) {
                                        sal_parity = false;
                                    }
                                    if (ms > max_m_sal) max_m_sal = ms;
                                }
                                ok_24b = (scar_isfinite_f64(cos_bio) && cos_bio > 0.99999 && am == Tb &&
                                          sal_parity && max_m_sal < 3.6f);
                            }
                        }
                        scar_cpu_bus_state_free(&cb_st);
                        scar_metal_bus_state_free(&mb_st);
                    }
                    if (c24e) scar_cpu_engine_free(c24e);
                    if (m24e) scar_metal_engine_free(m24e);
                }
            }

            /* 24c: scar_metal_evaluate_canonical with d_key = 1536 (> 1024) & ghost_branches = 2 */
            {
                ScopedTempFile g24_dk("g24_dk1536", ".sfield.scar");
                ScopedTempFile g24_sh("g24_dk1536", ".scarshard");
                ScarEngineConfig cdk;
                scar_lean_default_config(&cdk, 128u);
                cdk.d_key              = 1536u;
                cdk.f2_coalesce_theta  = 0.0f;
                cdk.f2_max_patch_bytes = 1u;
                std::vector<uint8_t> sh_bytes(512u);
                for (size_t i = 0u; i < sh_bytes.size(); ++i) sh_bytes[i] = static_cast<uint8_t>(seed_corpus[i % strlen(seed_corpus)]);
                if (scar_build_crystal_model_v9(g24_dk.path, &cdk, sh_bytes.data(), sh_bytes.size()) == 0 &&
                    scar_shard_pack_utf8(g24_sh.path, sh_bytes.data(), sh_bytes.size(), 64u) == 0) {
                    ScarMmapView sh_mv = {nullptr, 0, -1, 0};
                    if (scar_mmap_open(g24_sh.path, 0, &sh_mv) == 0) {
                        ScarCanonicalEvalConfig ec;
                        scar_canonical_eval_default_config(&ec);
                        ec.backend        = SCAR_EVAL_BACKEND_METAL;
                        ec.batch_size     = 1u;
                        ec.seq_len        = 64u;
                        ec.num_windows    = 2u;
                        ec.ghost_branches = 2u;
                        ec.ghost_horizon  = 4u;
                        ScarCanonicalEvalReport er;
                        memset(&er, 0, sizeof(er));
                        if (scar_metal_evaluate_canonical(g24_dk.path, nullptr, &sh_mv, nullptr, &ec, &er) == 0 &&
                            scar_isfinite_f64(er.loss_fy_stream) && er.loss_fy_stream >= 0.0 &&
                            er.scache_delta_bytes == 0u && er.ghost_gen_bytes > 0u && er.zero_copy_verified == 1) {
                            eval_loss_1536 = static_cast<float>(er.loss_fy_stream);
                            ok_24c = true;
                        }
                    }
                    if (sh_mv.base_ptr) scar_mmap_close(&sh_mv);
                }
            }

            /* 24d: Phase 2b Titan enable_point_3d == 0 Metal zero-copy parity & fail-closed 3D infer */
            bool ok_24d = false;
            double cos_no3d = 0.0;
            {
                ScopedTempFile g24_n3("g24_tit_no3d", ".sfield.scar");
                ScarEngineConfig cn3;
                scar_default_config(&cn3, 128u);
                cn3.num_cycles      = 2u;
                cn3.enable_point_3d = 0u;
                if (scar_build_crystal_model_v9(g24_n3.path, &cn3,
                                                reinterpret_cast<const uint8_t*>(seed_corpus), strlen(seed_corpus)) == 0) {
                    ScarCpuEngine*   ce3 = nullptr;
                    ScarMetalEngine* me3 = nullptr;
                    if (scar_cpu_engine_load_mmap(g24_n3.path, nullptr, &ce3) == 0 &&
                        scar_metal_engine_load_zero_copy(g24_n3.path, nullptr, &me3) == 0) {
                        ScarEngineConfig gm3;
                        memset(&gm3, 0, sizeof(gm3));
                        ScarBusStateO1 cs3 = {}, ms3 = {};
                        if (scar_metal_engine_get_config(me3, &gm3) == 0 &&
                            gm3.lean_mode == 0u && gm3.enable_point_3d == 0u &&
                            scar_cpu_bus_state_init(ce3, 1u, &cs3) == 0 &&
                            scar_metal_bus_state_init(me3, 1u, &ms3) == 0) {
                            std::vector<float> cl3(32u * 256u), ml3(32u * 256u);
                            std::vector<uint8_t> ca3(32u), ma3(32u);
                            std::vector<float> zw3(128u, 0.0f), xyz3(16u * 3u, 0.0f);
                            zw3[0] = 1.0f;
                            if (scar_cpu_forward_sequence(ce3, &cs3, reinterpret_cast<const uint8_t*>(seed_corpus), 1u, 32u, cl3.data(), nullptr, ca3.data(), nullptr) == 0 &&
                                scar_metal_forward_sequence(me3, &ms3, reinterpret_cast<const uint8_t*>(seed_corpus), 1u, 32u, ml3.data(), nullptr, ma3.data(), nullptr) == 0 &&
                                scar_metal_point_flow_3d_infer(me3, zw3.data(), 16u, 4u, xyz3.data()) != 0) {
                                cos_no3d = scar_test_cos_strict_f64(cl3.data(), ml3.data(), cl3.size());
                                uint32_t am3 = 0u;
                                for (uint32_t t = 0u; t < 32u; ++t) if (ca3[t] == ma3[t]) am3++;
                                ok_24d = (scar_isfinite_f64(cos_no3d) && cos_no3d > 0.99999 && am3 == 32u);
                            }
                        }
                        scar_cpu_bus_state_free(&cs3);
                        scar_metal_bus_state_free(&ms3);
                    }
                    if (ce3) scar_cpu_engine_free(ce3);
                    if (me3) scar_metal_engine_free(me3);
                }
            }

            printf("[Gate 24] Titan Phase 1+2b Metal (CausalDiff=%.2e | BiorthDecayCos=%.7f | Eval_dk1536_Ghost loss=%.4f | TitanNo3D cos=%.7f): ok=(%d,%d,%d,%d)\n",
                   max_causal_diff, cos_bio, eval_loss_1536, cos_no3d,
                   ok_24a ? 1 : 0, ok_24b ? 1 : 0, ok_24c ? 1 : 0, ok_24d ? 1 : 0);
            if (!(ok_24a && ok_24b && ok_24c && ok_24d)) {
                fprintf(stderr, "FAIL: Gate 24 Titan Phase 1+2b Metal verification failed!\n");
                scar_metal_engine_free(m_eng); scar_cpu_engine_free(c_eng);
                unlink(sfield_path); unlink(uscar_path);
                return 63;
            }
        }

        /* Gate 25 (Phase 3B / M5.14b): Gate Iso-MH4 Metal Zero-Copy Parity + 7-Axis Promotion + Ghost-Jump + Canonical Eval */
        {
            ScopedTempFile f_mh_base("g25_mh4_base", ".sfield.scar");
            ScopedTempFile f_mh_grow("g25_mh4_g192", ".sfield.scar");
            ScopedTempFile f_mh_sh("g25_mh4_eval", ".scarshard");

            ScarEngineConfig cmh;
            scar_default_config(&cmh, 128u);
            cmh.d_key                = 128u;
            cmh.num_subspaces        = 2u;
            cmh.num_cycles           = 4u;
            cmh.base_rank            = 2u;
            cmh.scar_rank            = 8u;
            cmh.num_mos_experts      = 4u;
            cmh.mos_top_k            = 2u;
            cmh.mos_rank             = 4u;
            cmh.enable_point_3d      = 0u;
            cmh.enable_scache_mh     = 1u;
            cmh.num_mem_stages       = 2u;
            cmh.f2_coalesce_theta    = 0.0f;
            cmh.f2_max_patch_bytes   = 1u;
            cmh.s1_g0_theta          = 0.0f;
            cmh.s2_surprise_theta    = 0.0f;

            bool ok_25a = false, ok_25b = false, ok_25c = false;
            double cos_base_cm = 0.0, cos_iso_m = 0.0, cos_grow_cm = 0.0;
            float max_iso_diff = 999.0f;
            float eval_mh_loss = -1.0f;

            const char* mh_seq = "Sovereign Metal Zero-Copy MH4 7-axis isometric test sequence across 4 interleaved stages!";
            const uint32_t T_mh = static_cast<uint32_t>(strlen(mh_seq));
            const size_t log_n = static_cast<size_t>(T_mh) * 256u;

            if (scar_build_crystal_model_v9(f_mh_base.path, &cmh,
                                            reinterpret_cast<const uint8_t*>(seed_corpus), strlen(seed_corpus)) == 0 &&
                scar_promote_and_grow_v9_ex(f_mh_base.path, f_mh_grow.path,
                                            192u, 192u, 192u, 192u, 6u, 8u, 2u, 0, -1, 4u) == 0) {
                ScarCpuEngine*   ce_b = nullptr;
                ScarMetalEngine* me_b = nullptr;
                ScarCpuEngine*   ce_g = nullptr;
                ScarMetalEngine* me_g = nullptr;
                std::vector<float> cl_b(log_n), ml_b(log_n), cl_g(log_n), ml_g(log_n);
                std::vector<uint8_t> ca_b(T_mh), ma_b(T_mh), ca_g(T_mh), ma_g(T_mh);

                if (scar_cpu_engine_load_mmap(f_mh_base.path, nullptr, &ce_b) == 0 &&
                    scar_metal_engine_load_zero_copy(f_mh_base.path, nullptr, &me_b) == 0) {
                    ScarEngineConfig gm_b;
                    memset(&gm_b, 0, sizeof(gm_b));
                    ScarBusStateO1 cs_b = {}, ms_b = {};
                    if (scar_metal_engine_get_config(me_b, &gm_b) == 0 &&
                        gm_b.enable_scache_mh == 1u && gm_b.num_mem_stages == 2u &&
                        scar_cpu_bus_state_init(ce_b, 1u, &cs_b) == 0 &&
                        scar_metal_bus_state_init(me_b, 1u, &ms_b) == 0) {
                        const size_t mb_init = ms_b.total_allocated_bytes;
                        if (scar_cpu_forward_sequence(ce_b, &cs_b, reinterpret_cast<const uint8_t*>(mh_seq), 1u, T_mh,
                                                      cl_b.data(), nullptr, ca_b.data(), nullptr) == 0 &&
                            scar_metal_forward_sequence(me_b, &ms_b, reinterpret_cast<const uint8_t*>(mh_seq), 1u, T_mh,
                                                        ml_b.data(), nullptr, ma_b.data(), nullptr) == 0 &&
                            ms_b.total_allocated_bytes == mb_init) {
                            cos_base_cm = scar_test_cos_strict_f64(cl_b.data(), ml_b.data(), log_n);
                            uint32_t act_eq = 0u;
                            for (uint32_t t = 0u; t < T_mh; ++t) if (ca_b[t] == ma_b[t]) act_eq++;

                            /* Ghost-Jump MH4 CPU vs Metal parity (root virtual delta vdk/vdu cos > 0.99999 + finite scores) */
                            VirtualGhostJumpDelta gj_c = {}, gj_m = {};
                            uint8_t gb_c[4] = {}, gb_m[4] = {};
                            float   gs_c[2] = {}, gs_m[2] = {};
                            bool gj_ok = false;
                            if (scar_ghost_jump_init(&gj_c, 2u, 4u, 128u) == 0 &&
                                scar_ghost_jump_init(&gj_m, 2u, 4u, 128u) == 0 &&
                                scar_cpu_speculative_ghost_jump(ce_b, &cs_b, &gj_c, reinterpret_cast<const uint8_t*>(mh_seq), 16u, 0.25f, gb_c, gs_c) == 0 &&
                                scar_metal_speculative_ghost_jump(me_b, &ms_b, &gj_m, reinterpret_cast<const uint8_t*>(mh_seq), 16u, 0.25f, gb_m, gs_m) == 0 &&
                                gj_c.delta_arena != nullptr && gj_m.delta_arena != nullptr) {
                                ScarGhostArenaHeader hc = {}, hm = {};
                                memcpy(&hc, gj_c.delta_arena, sizeof(hc));
                                memcpy(&hm, gj_m.delta_arena, sizeof(hm));
                                const float* vdk_c = reinterpret_cast<const float*>(static_cast<const uint8_t*>(gj_c.delta_arena) + hc.off_virt_dk);
                                const float* vdk_m = reinterpret_cast<const float*>(static_cast<const uint8_t*>(gj_m.delta_arena) + hm.off_virt_dk);
                                const float* vdu_c = reinterpret_cast<const float*>(static_cast<const uint8_t*>(gj_c.delta_arena) + hc.off_virt_du);
                                const float* vdu_m = reinterpret_cast<const float*>(static_cast<const uint8_t*>(gj_m.delta_arena) + hm.off_virt_du);
                                double vdk_cos = scar_test_cos_strict_f64(vdk_c, vdk_m, 128u);
                                double vdu_cos = scar_test_cos_strict_f64(vdu_c, vdu_m, 128u);
                                gj_ok = scar_isfinite_f32(gs_m[0]) && scar_isfinite_f32(gs_m[1]) &&
                                        scar_isfinite_f64(vdk_cos) && vdk_cos > 0.99999 &&
                                        scar_isfinite_f64(vdu_cos) && vdu_cos > 0.99999 &&
                                        fabsf(gs_c[0] - gs_m[0]) < 0.05f && fabsf(gs_c[1] - gs_m[1]) < 0.05f;
                            }
                            scar_ghost_jump_free(&gj_c);
                            scar_ghost_jump_free(&gj_m);

                            ok_25a = (scar_isfinite_f64(cos_base_cm) && cos_base_cm > 0.99999 &&
                                      act_eq == T_mh && gj_ok);
                        }
                    }
                    scar_cpu_bus_state_free(&cs_b);
                    scar_metal_bus_state_free(&ms_b);
                }

                if (ok_25a &&
                    scar_cpu_engine_load_mmap(f_mh_grow.path, nullptr, &ce_g) == 0 &&
                    scar_metal_engine_load_zero_copy(f_mh_grow.path, nullptr, &me_g) == 0) {
                    ScarEngineConfig gm_g;
                    memset(&gm_g, 0, sizeof(gm_g));
                    ScarBusStateO1 cs_g = {}, ms_g = {};
                    if (scar_metal_engine_get_config(me_g, &gm_g) == 0 &&
                        gm_g.d_world == 192u && gm_g.d_key == 192u && gm_g.num_subspaces == 3u &&
                        gm_g.enable_scache_mh == 1u && gm_g.num_mem_stages == 4u &&
                        scar_cpu_bus_state_init(ce_g, 1u, &cs_g) == 0 &&
                        scar_metal_bus_state_init(me_g, 1u, &ms_g) == 0) {
                        const size_t mg_init = ms_g.total_allocated_bytes;
                        if (scar_cpu_forward_sequence(ce_g, &cs_g, reinterpret_cast<const uint8_t*>(mh_seq), 1u, T_mh,
                                                      cl_g.data(), nullptr, ca_g.data(), nullptr) == 0 &&
                            scar_metal_forward_sequence(me_g, &ms_g, reinterpret_cast<const uint8_t*>(mh_seq), 1u, T_mh,
                                                        ml_g.data(), nullptr, ma_g.data(), nullptr) == 0 &&
                            ms_g.total_allocated_bytes == mg_init) {
                            cos_iso_m   = scar_test_cos_strict_f64(ml_b.data(), ml_g.data(), log_n);
                            cos_grow_cm = scar_test_cos_strict_f64(cl_g.data(), ml_g.data(), log_n);
                            max_iso_diff = 0.0f;
                            for (size_t i = 0u; i < log_n; ++i) {
                                float dfv = fabsf(ml_b[i] - ml_g[i]);
                                if (dfv > max_iso_diff) max_iso_diff = dfv;
                            }
                            ok_25b = (scar_isfinite_f64(cos_iso_m) && cos_iso_m > 0.999999 &&
                                      max_iso_diff < 1e-5f &&
                                      scar_isfinite_f64(cos_grow_cm) && cos_grow_cm > 0.99999);
                        }
                    }
                    scar_cpu_bus_state_free(&cs_g);
                    scar_metal_bus_state_free(&ms_g);
                }

                if (ce_b) scar_cpu_engine_free(ce_b);
                if (me_b) scar_metal_engine_free(me_b);
                if (ce_g) scar_cpu_engine_free(ce_g);
                if (me_g) scar_metal_engine_free(me_g);

                /* 25c: Canonical Metal Zero-Copy evaluation on promoted d=192 L_mem=4 MH4 crystal */
                std::vector<uint8_t> sh_mh(512u);
                for (size_t i = 0u; i < sh_mh.size(); ++i) sh_mh[i] = static_cast<uint8_t>(seed_corpus[i % strlen(seed_corpus)]);
                if (scar_shard_pack_utf8(f_mh_sh.path, sh_mh.data(), sh_mh.size(), 64u) == 0) {
                    ScarMmapView sh_mv = {nullptr, 0, -1, 0};
                    if (scar_mmap_open(f_mh_sh.path, 0, &sh_mv) == 0) {
                        ScarCanonicalEvalConfig ec;
                        scar_canonical_eval_default_config(&ec);
                        ec.backend        = SCAR_EVAL_BACKEND_METAL;
                        ec.batch_size     = 1u;
                        ec.seq_len        = 64u;
                        ec.num_windows    = 2u;
                        ec.ghost_branches = 2u;
                        ec.ghost_horizon  = 4u;
                        ScarCanonicalEvalReport er;
                        memset(&er, 0, sizeof(er));
                        if (scar_metal_evaluate_canonical(f_mh_grow.path, nullptr, &sh_mv, nullptr, &ec, &er) == 0 &&
                            scar_isfinite_f64(er.loss_fy_stream) && er.loss_fy_stream >= 0.0 &&
                            er.scache_delta_bytes == 0u && er.ghost_gen_bytes > 0u && er.zero_copy_verified == 1) {
                            eval_mh_loss = static_cast<float>(er.loss_fy_stream);
                            ok_25c = true;
                        }
                    }
                    if (sh_mv.base_ptr) scar_mmap_close(&sh_mv);
                }
            }

            printf("[Gate 25] Gate Iso-MH4 Metal Zero-Copy (BaseCPU=Metal=%.7f | Iso128->192_L4 cos=%.7f diff=%.2e | GrowCPU=Metal=%.7f | EvalLoss=%.4f): ok=(%d,%d,%d)\n",
                   cos_base_cm, cos_iso_m, max_iso_diff, cos_grow_cm, eval_mh_loss,
                   ok_25a ? 1 : 0, ok_25b ? 1 : 0, ok_25c ? 1 : 0);
            if (!(ok_25a && ok_25b && ok_25c)) {
                fprintf(stderr, "FAIL: Gate 25 Gate Iso-MH4 Metal Zero-Copy verification failed!\n");
                scar_metal_engine_free(m_eng); scar_cpu_engine_free(c_eng);
                unlink(sfield_path); unlink(uscar_path);
                return 64;
            }
        }

        /* =====================================================================
         * Gate 26: SCARFD10 Pure-Native E8-MultiShell Metal Zero-Copy Gate
         * ===================================================================== */
        {
            bool ok_26a = false, ok_26b = false, ok_26c = false;
            double cos_pre_ms = 0.0, cos_fus_ms = 0.0, cos_e2e_ms = 0.0;
            @autoreleasepool {
                id<MTLDevice> dev26 = MTLCreateSystemDefaultDevice();
                id<MTLLibrary> lib26 = dev26 ? scar_metal_load_library_common(
                    dev26, (const void*)&scar_metal_engine_load_zero_copy, "Gate26",
                    @[@"k_e8_fwht64_gemm_prestage", @"k_e8_fwht64_ternary_gemm_pre", @"k_e8_fwht64_ternary_gemm"]) : nil;
                id<MTLCommandQueue> q26 = dev26 ? [dev26 newCommandQueue] : nil;
                if (dev26 && lib26 && q26) {
                    id<MTLComputePipelineState> p_pre = scar_metal_make_pso_common(dev26, lib26, "k_e8_fwht64_gemm_prestage", "Gate26");
                    id<MTLComputePipelineState> p_cns = scar_metal_make_pso_common(dev26, lib26, "k_e8_fwht64_ternary_gemm_pre", "Gate26");
                    id<MTLComputePipelineState> p_fus = scar_metal_make_pso_common(dev26, lib26, "k_e8_fwht64_ternary_gemm", "Gate26");
                    if (p_pre && p_cns && p_fus) {
                        const uint32_t N26 = 3u, O26 = 64u, I26 = 128u, RS26 = 8u;
                        const uint32_t ng26 = I26 >> 3u, nb26 = I26 >> 6u;
                        const uint32_t arb26 = scar_ternary_row_bytes(I26), brb26 = scar_ternary_row_bytes(RS26);
                        std::vector<float> hx((size_t)N26 * I26);
                        std::vector<uint8_t> hcd((size_t)O26 * ng26);
                        std::vector<uint16_t> hsh((size_t)O26 * nb26);
                        std::vector<uint8_t> hta((size_t)RS26 * arb26), htb((size_t)O26 * brb26);
                        scar_build_harmonic_unit_frame_f32(hx.data(), (int)N26, (int)I26, 2626ULL);
                        for (uint32_t o = 0u; o < O26; ++o) {
                            for (uint32_t g = 0u; g < ng26; ++g) hcd[(size_t)o * ng26 + g] = (uint8_t)(1u + ((o * 23u + g * 11u) % 240u));
                            for (uint32_t b = 0u; b < nb26; ++b) {
                                uint8_t sh8[8];
                                for (int k = 0; k < 8; ++k) sh8[k] = (uint8_t)((o + b * 3u + (uint32_t)k) & 3u);
                                hsh[(size_t)o * nb26 + b] = scar_core_e8_ms_pack_blk64(sh8);
                            }
                            for (uint32_t k = 0u; k < brb26; ++k) {
                                uint8_t pk = 0u;
                                for (uint32_t s = 0u; s < 4u; ++s) pk |= (uint8_t)(((o * 7u + k * 13u + s * 3u) % 3u) << (s * 2u));
                                htb[(size_t)o * brb26 + k] = pk;
                            }
                        }
                        for (uint32_t r = 0u; r < RS26; ++r) {
                            for (uint32_t k = 0u; k < arb26; ++k) {
                                uint8_t pk = 0u;
                                for (uint32_t s = 0u; s < 4u; ++s) pk |= (uint8_t)(((r * 11u + k * 5u + s * 7u) % 3u) << (s * 2u));
                                hta[(size_t)r * arb26 + k] = pk;
                            }
                        }
                        std::vector<float> hsgn(I26);
                        const float* cs64 = scar_get_canonical_signs64();
                        for (uint32_t c = 0u; c < I26; ++c) hsgn[c] = cs64[c & 63u];
                        std::vector<float> ycpu((size_t)N26 * O26);
                        scar_simd_e8_ms_ternary_gemm_f32(hx.data(), hcd.data(), hsh.data(), hta.data(), htb.data(),
                                                         hsgn.data(), 1.15f, 0.30f, ycpu.data(), (int)N26, (int)O26, (int)I26, (int)RS26);

                        id<MTLBuffer> bx = [dev26 newBufferWithBytes:hx.data() length:hx.size() * 4u options:MTLResourceStorageModeShared];
                        id<MTLBuffer> bc = [dev26 newBufferWithBytes:hcd.data() length:hcd.size() options:MTLResourceStorageModeShared];
                        id<MTLBuffer> bs = [dev26 newBufferWithBytes:hsh.data() length:hsh.size() * 2u options:MTLResourceStorageModeShared];
                        id<MTLBuffer> ba = [dev26 newBufferWithBytes:hta.data() length:hta.size() options:MTLResourceStorageModeShared];
                        id<MTLBuffer> bb = [dev26 newBufferWithBytes:htb.data() length:htb.size() options:MTLResourceStorageModeShared];
                        id<MTLBuffer> bs64 = [dev26 newBufferWithBytes:cs64 length:64u * 4u options:MTLResourceStorageModeShared];
                        id<MTLBuffer> blut = [dev26 newBufferWithBytes:scar_get_canonical_e8_lut() length:256u * 8u * 4u options:MTLResourceStorageModeShared];
                        id<MTLBuffer> bz = [dev26 newBufferWithLength:256u options:MTLResourceStorageModeShared];
                        id<MTLBuffer> bmeta = [dev26 newBufferWithLength:(size_t)N26 * sizeof(ScarGpuGemmPreMeta) options:MTLResourceStorageModeShared];
                        id<MTLBuffer> bxrh  = [dev26 newBufferWithLength:(size_t)N26 * I26 * 2u options:MTLResourceStorageModeShared];
                        id<MTLBuffer> bblk  = [dev26 newBufferWithLength:(size_t)N26 * nb26 * 4u options:MTLResourceStorageModeShared];
                        id<MTLBuffer> bzt   = [dev26 newBufferWithLength:(size_t)N26 * RS26 * 4u options:MTLResourceStorageModeShared];
                        id<MTLBuffer> bypre = [dev26 newBufferWithLength:(size_t)N26 * O26 * 4u options:MTLResourceStorageModeShared];
                        id<MTLBuffer> byfus = [dev26 newBufferWithLength:(size_t)N26 * O26 * 4u options:MTLResourceStorageModeShared];
                        if (bz) memset([bz contents], 0, 256u);

                        if (bx && bc && bs && ba && bb && bs64 && blut && bz && bmeta && bxrh && bblk && bzt && bypre && byfus) {
                            ScarGpuGemmParams gp = {};
                            gp.N_max = N26; gp.O = O26; gp.I = I26; gp.r_s = RS26;
                            gp.tau_base = 1.15f; gp.gamma_scar = 0.30f;
                            id<MTLCommandBuffer> cmd = [q26 commandBuffer];
                            id<MTLComputeCommandEncoder> enc = cmd ? [cmd computeCommandEncoder] : nil;
                            if (cmd && enc) {
                                [enc setComputePipelineState:p_pre];
                                [enc setBytes:&gp length:sizeof(gp) atIndex:0];
                                [enc setBuffer:bx offset:0 atIndex:1];
                                [enc setBuffer:ba offset:0 atIndex:2];
                                [enc setBuffer:bs64 offset:0 atIndex:3];
                                [enc setBuffer:bz offset:0 atIndex:4];
                                [enc setBuffer:bz offset:0 atIndex:5];
                                [enc setBuffer:bmeta offset:0 atIndex:6];
                                [enc setBuffer:bxrh offset:0 atIndex:7];
                                [enc setBuffer:bblk offset:0 atIndex:8];
                                [enc setBuffer:bzt offset:0 atIndex:9];
                                [enc dispatchThreadgroups:MTLSizeMake(N26, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(scar_metal_clamped_tg_256(p_pre), 1u, 1u)];

                                const uint32_t ot = (O26 + SCAR_METAL_GEMM_O_TILE_ROWS - 1u) / SCAR_METAL_GEMM_O_TILE_ROWS;
                                [enc setComputePipelineState:p_cns];
                                [enc setBytes:&gp length:sizeof(gp) atIndex:0];
                                [enc setBuffer:bmeta offset:0 atIndex:1];
                                [enc setBuffer:bxrh offset:0 atIndex:2];
                                [enc setBuffer:bblk offset:0 atIndex:3];
                                [enc setBuffer:bzt offset:0 atIndex:4];
                                [enc setBuffer:bc offset:0 atIndex:5];
                                [enc setBuffer:bb offset:0 atIndex:6];
                                [enc setBuffer:blut offset:0 atIndex:7];
                                [enc setBuffer:bz offset:0 atIndex:8];
                                [enc setBuffer:bz offset:0 atIndex:9];
                                [enc setBuffer:bypre offset:0 atIndex:10];
                                [enc setBuffer:bs offset:0 atIndex:11];
                                [enc dispatchThreadgroups:MTLSizeMake(N26, ot, 1u) threadsPerThreadgroup:MTLSizeMake(scar_metal_clamped_tg_256(p_cns), 1u, 1u)];

                                [enc setComputePipelineState:p_fus];
                                [enc setBytes:&gp length:sizeof(gp) atIndex:0];
                                [enc setBuffer:bx offset:0 atIndex:1];
                                [enc setBuffer:bc offset:0 atIndex:2];
                                [enc setBuffer:ba offset:0 atIndex:3];
                                [enc setBuffer:bb offset:0 atIndex:4];
                                [enc setBuffer:bs64 offset:0 atIndex:5];
                                [enc setBuffer:blut offset:0 atIndex:6];
                                [enc setBuffer:bz offset:0 atIndex:7];
                                [enc setBuffer:bz offset:0 atIndex:8];
                                [enc setBuffer:byfus offset:0 atIndex:9];
                                [enc setBuffer:bs offset:0 atIndex:10];
                                [enc dispatchThreadgroups:MTLSizeMake(N26, O26, 1u) threadsPerThreadgroup:MTLSizeMake(64u, 1u, 1u)];
                                [enc endEncoding];
                                if (scar_metal_commit_and_wait_common(cmd, -1) == 0) {
                                    cos_pre_ms = scar_test_cos_strict_f64(ycpu.data(), static_cast<const float*>([bypre contents]), (size_t)N26 * O26);
                                    cos_fus_ms = scar_test_cos_strict_f64(ycpu.data(), static_cast<const float*>([byfus contents]), (size_t)N26 * O26);
                                    ok_26a = (cos_pre_ms > 0.99999 && cos_fus_ms > 0.99999);
                                }
                            }
                        }
                    }
                }
            }

            /* 26b & 26c: End-to-end SCARFD10 model with forced 4-shell patterns in BUS_QKV + FLOW_F + Ghost-Jump v_shells */
            {
                ScopedTempFile f26("g26_ms", ".sfield.scar");
                ScarEngineConfig c26;
                scar_default_config(&c26, 128u);
                c26.d_key = 128u; c26.num_subspaces = 2u; c26.enable_scache_mh = 1u; c26.num_mem_stages = 2u;
                c26.num_cycles = 2u; c26.base_rank = 4u; c26.scar_rank = 4u;
                c26.num_mos_experts = 4u; c26.mos_top_k = 2u; c26.mos_rank = 4u;
                c26.enable_point_3d = 0u;
                if (scar_build_crystal_model_v9(f26.path, &c26, (const uint8_t*)seed_corpus, strlen(seed_corpus)) == 0) {
                    ScarMmapView mv26 = {nullptr, 0, -1, 0};
                    if (scar_mmap_open(f26.path, 1, &mv26) == 0) {
                        uint8_t* b26 = static_cast<uint8_t*>(mv26.base_ptr);
                        ScarFieldHeaderV9 h26;
                        memcpy(&h26, b26, sizeof(h26));
                        ScarTensorDescV9* ds26 = reinterpret_cast<ScarTensorDescV9*>(b26 + h26.desc_offset);
                        for (uint32_t i = 0u; i < h26.num_descriptors; ++i) {
                            if (ds26[i].kind == SCAR_TKIND_E8_CODES &&
                                (ds26[i].layer_id == SCAR_LID_BUS_QKV_E8 || ds26[i].layer_id == SCAR_LID_FLOW_F_E8(0))) {
                                uint64_t so = scar_op_e8_shells_offset(ds26[i].rows, ds26[i].cols);
                                uint16_t* sh = reinterpret_cast<uint16_t*>(b26 + ds26[i].byte_offset + so);
                                size_t nu = (size_t)ds26[i].rows * (size_t)(ds26[i].cols >> 6u);
                                for (size_t k = 0u; k < nu; ++k) sh[k] = (k & 1u) ? 0xFFFFu : 0xE4E4u;
                            }
                        }
                        scar_test_reseal_v9_crcs(b26, mv26.byte_len);
                        scar_mmap_close(&mv26);

                        ScarCpuEngine* ce26 = nullptr;
                        ScarMetalEngine* me26 = nullptr;
                        if (scar_cpu_engine_load_mmap(f26.path, nullptr, &ce26) == 0 &&
                            scar_metal_engine_load_zero_copy(f26.path, nullptr, &me26) == 0) {
                            ScarBusStateO1 cs26 = {}, ms26 = {};
                            if (scar_cpu_bus_state_init(ce26, 1u, &cs26) == 0 &&
                                scar_metal_bus_state_init(me26, 1u, &ms26) == 0) {
                                std::vector<uint8_t> seq26(24u);
                                for (size_t i = 0u; i < 24u; ++i) seq26[i] = static_cast<uint8_t>(seed_corpus[i % strlen(seed_corpus)]);
                                std::vector<float> lc26(24u * 256u), lm26(24u * 256u);
                                if (scar_cpu_forward_sequence(ce26, &cs26, seq26.data(), 1u, 24u, lc26.data(), nullptr, nullptr, nullptr) == 0 &&
                                    scar_metal_forward_sequence(me26, &ms26, seq26.data(), 1u, 24u, lm26.data(), nullptr, nullptr, nullptr) == 0) {
                                    cos_e2e_ms = scar_test_cos_strict_f64(lc26.data(), lm26.data(), lc26.size());
                                    ok_26b = (scar_isfinite_f64(cos_e2e_ms) && cos_e2e_ms > 0.99999 &&
                                              scar_metal_is_zero_copy_verified(me26) == 1);
                                }
                                VirtualGhostJumpDelta gjc26 = {}, gjm26 = {};
                                uint8_t best_c26[4] = {0}, best_m26[4] = {0};
                                float sc_c26[3] = {0}, sc_m26[3] = {0};
                                if (scar_ghost_jump_init(&gjc26, 3u, 4u, 128u) == 0 &&
                                    scar_ghost_jump_init(&gjm26, 3u, 4u, 128u) == 0) {
                                    if (scar_cpu_speculative_ghost_jump(ce26, &cs26, &gjc26, seq26.data(), 12u, 0.2f, best_c26, sc_c26) == 0 &&
                                        scar_metal_speculative_ghost_jump(me26, &ms26, &gjm26, seq26.data(), 12u, 0.2f, best_m26, sc_m26) == 0) {
                                        ok_26c = (best_c26[0] != 0u && best_c26[0] == best_m26[0]);
                                    }
                                    scar_ghost_jump_free(&gjc26);
                                    scar_ghost_jump_free(&gjm26);
                                }
                            }
                            scar_cpu_bus_state_free(&cs26);
                            scar_metal_bus_state_free(&ms26);
                        }
                        if (ce26) scar_cpu_engine_free(ce26);
                        if (me26) scar_metal_engine_free(me26);
                    }
                }
            }

            printf("[Gate 26] SCARFD10 MultiShell Metal Zero-Copy (pre=%.7f | fus=%.7f | e2e_CPU==Metal=%.7f): ok=(%d,%d,%d)\n",
                   cos_pre_ms, cos_fus_ms, cos_e2e_ms, ok_26a ? 1 : 0, ok_26b ? 1 : 0, ok_26c ? 1 : 0);
            if (!(ok_26a && ok_26b && ok_26c)) {
                fprintf(stderr, "FAIL: Gate 26 SCARFD10 MultiShell Metal Zero-Copy verification failed!\n");
                scar_metal_engine_free(m_eng); scar_cpu_engine_free(c_eng);
                unlink(sfield_path); unlink(uscar_path);
                return 65;
            }
        }

        /* =====================================================================
         * Gate 27: Marco 3 Route 1 Qwen4-35B-SCache Apple Metal Zero-Copy Parity:
         *   (27a) Standalone Block-GEMV Metal vs C99 across ALL 4 codecs x FWHT-64/512/1024
         *         x FP16/FP32 x 2-bit/INT4_SCAR x COL_SPIKE_FP16 x non-64-mult x extreme 1e-32
         *   (27b) Full multi-layer DeltaNet + Transplanted SCache MH + GPU-only MoE Top-K
         *         + Shared + HC=4 + PLE/Engram + BPE + .uscar v2: CPU == Metal (cos > 0.9999,
         *         exact token match, delta_bytes == 0) + Multi-Window ZC (>= 2 windows)
         *   (27c) Coherent < 1 ms GDPR 0x00 wipe on Metal (prefer_shared_map = true) +
         *         0xFFFFFFFFu epistemic vacuum abstention parity.
         * ===================================================================== */
        {
            bool ok_27a = true, ok_27b = false, ok_27c = false;
            double max_rel_27a = 0.0;
            double min_cos_27b = 1.0;
            size_t win_cnt_27b = 0u;

            /* 27a: Standalone Block-GEMV Metal vs C99 */
            struct G27GemvCase {
                uint32_t rows, cols, codec, scar_rank, col_spikes;
                int fp16_sc, e8_ms, int4_scar, fwht_w;
                float scale;
            };
            const G27GemvCase g27_cases[8] = {
                { 48u,  128u, SCAR_SCI2D_CODEC_GOSSET_E8,  0u, 0u, 1, 0, 0, 0, 0.4f },
                { 48u,  192u, SCAR_SCI2D_CODEC_GOSSET_E8,  4u, 3u, 1, 1, 0, 0, 0.4f },
                { 36u,  128u, SCAR_SCI2D_CODEC_D4_VQ4,     4u, 2u, 0, 0, 0, 0, 0.5f },
                { 40u,  128u, SCAR_SCI2D_CODEC_INT4_BLK64, 6u, 3u, 1, 0, 1, 0, 0.3f },
                { 32u,  512u, SCAR_SCI2D_CODEC_GOSSET_E8,  4u, 2u, 1, 1, 1, 1, 0.3f },
                { 24u, 1024u, SCAR_SCI2D_CODEC_INT4_BLK64, 4u, 4u, 1, 0, 1, 1, 0.3f },
                { 29u,   77u, SCAR_SCI2D_CODEC_GOSSET_E8,  2u, 2u, 1, 1, 1, 0, 1.0e-32f },
                { 32u,  128u, SCAR_SCI2D_CODEC_GOSSET_E8,  2u, 0u, 1, 1, 0, 0, 1.0e-32f } /* empty tile 1 + negative-exp tile 0 */
            };
            for (size_t ci = 0u; ci < 8u; ++ci) {
                const G27GemvCase& tc = g27_cases[ci];
                size_t blen = 0u;
                uint8_t* blob = scar_test_qw4_encode_mat(
                    tc.rows, tc.cols, tc.codec, tc.fp16_sc, tc.e8_ms, tc.scar_rank,
                    tc.int4_scar, tc.fwht_w, tc.col_spikes, (uint32_t)(3000u + ci), tc.scale, &blen);
                ScarBlockViewV6 bv;
                if (!blob || scar_block_view_v6_bind(blob, blen, 1, &bv) != 0) {
                    free(blob); ok_27a = false; break;
                }
                std::vector<float> xin(tc.cols), yc(tc.rows), ym(tc.rows);
                scar_test_qw4_fill_harmonic(xin.data(), 1u, tc.cols, (uint32_t)(4000u + ci), (ci == 6u) ? 1.0e28f : 1.5f);
                if (ci == 7u) {
                    for (uint32_t c = 64u; c < tc.cols; ++c) xin[c] = 0.0f;
                }
                if (scar_qw4_cpu_block_gemv_f32(&bv, xin.data(), yc.data()) != 0 ||
                    scar_qw4_metal_block_gemv_f32(&bv, xin.data(), ym.data()) != 0) {
                    free(blob); ok_27a = false; break;
                }
                double e2 = 0.0, r2 = 0.0;
                for (uint32_t r = 0u; r < tc.rows; ++r) {
                    if (!scar_isfinite_f32(ym[r])) { ok_27a = false; break; }
                    double d = (double)ym[r] - (double)yc[r];
                    e2 += d * d; r2 += (double)yc[r] * (double)yc[r];
                }
                double rel = (r2 > 0.0) ? sqrt(e2 / r2) : sqrt(e2);
                if (rel > max_rel_27a) max_rel_27a = rel;
                if (!(rel < 1.0e-4)) ok_27a = false;
                free(blob);
            }

            /* 27a-ext: Challenger R2-P0 regression — zero-weight huge-x tile (1e35f) + active tiny-x tile (1e-10f) */
            {
                const uint32_t R = 32u, C = 128u;
                std::vector<float> w_zw((size_t)R * C, 0.0f);
                for (uint32_t r = 0u; r < R; ++r) {
                    for (uint32_t c = 64u; c < C; ++c) {
                        uint64_t h = scar_core_splitmix64(((uint64_t)9100u << 32) ^ ((uint64_t)r * 2654435761ULL) ^ c);
                        w_zw[(size_t)r * C + c] = (float)(sin((double)(h & 0xFFFFULL) * ((2.0 * SCAR_PI_F64) / 65536.0)) * 0.8);
                    }
                }
                ScarSci2DExtConfig ec_zw;
                scar_sci2d_default_ext_config(&ec_zw, SCAR_SCI2D_CODEC_GOSSET_E8);
                ec_zw.use_fp16_scales = 1u;
                ec_zw.use_e8_multishell = 1u;
                size_t zlen = scar_sci2d_encode_extended_to_buf(w_zw.data(), R, C, &ec_zw, nullptr, 0u);
                uint8_t* zblob = (zlen > 0u) ? (uint8_t*)malloc(zlen) : nullptr;
                ScarBlockViewV6 zbv;
                if (!zblob || scar_sci2d_encode_extended_to_buf(w_zw.data(), R, C, &ec_zw, zblob, zlen) != zlen ||
                    scar_block_view_v6_bind(zblob, zlen, 1, &zbv) != 0) {
                    ok_27a = false;
                } else {
                    std::vector<float> xin(C), yc(R), ym(R);
                    for (uint32_t c = 0u; c < 64u; ++c) xin[c] = (c & 1u) ? 1.0e35f : -1.0e35f;
                    for (uint32_t c = 64u; c < C; ++c) xin[c] = ((c & 1u) ? 1.0e-10f : -1.0e-10f) * (1.0f + 0.01f * (float)(c - 64u));
                    if (scar_qw4_cpu_block_gemv_f32(&zbv, xin.data(), yc.data()) != 0 ||
                        scar_qw4_metal_block_gemv_f32(&zbv, xin.data(), ym.data()) != 0) {
                        ok_27a = false;
                    } else {
                        double e2 = 0.0, r2 = 0.0;
                        for (uint32_t r = 0u; r < R; ++r) {
                            if (!scar_isfinite_f32(ym[r])) { ok_27a = false; break; }
                            double d = (double)ym[r] - (double)yc[r];
                            e2 += d * d; r2 += (double)yc[r] * (double)yc[r];
                        }
                        double rel = (r2 > 0.0) ? sqrt(e2 / r2) : 1.0;
                        if (rel > max_rel_27a) max_rel_27a = rel;
                        if (!(r2 > 0.0) || !(rel < 1.0e-4)) ok_27a = false;
                    }
                }
                free(zblob);
            }

            /* 27b & 27c: Full Multi-Layer Fixture + Multi-Window ZC + GDPR Wipe + Vacuum */
            {
                ScopedTempFile f_mod("g27_qw4", ".scar");
                ScopedTempFile f_eng("g27_qw4", ".scareng");
                ScopedTempFile f_bpe("g27_qw4", ".scarbpe");
                ScopedTempFile f_usc("g27_qw4", ".uscar");
                uint64_t chash27 = 0ULL;
                if (scar_test_qw4_build_full_fixture(f_mod.path, f_eng.path, f_bpe.path, f_usc.path, &chash27) == 0) {
                    ScarQw4EngineConfig cfg27;
                    scar_qw4_default_engine_config(&cfg27);
                    /* Exercise BOTH pre-eviction (t<8), sink pinning (t=8..9) and post-eviction W_fast + Biorth (t>=10) */
                    cfg27.ring_len = 8u;
                    cfg27.sink_len = 2u;
                    /* RAII isolation of optional LRU env overrides across all of Gates 27b-27f */
                    struct ScopedLruEnv {
                        bool had_mb = false, had_sl = false, had_pc = false, had_dio = false;
                        std::string val_mb, val_sl, val_pc, val_dio;
                        ScopedLruEnv() {
                            const char* a = getenv("SCAR_METAL_MOE_LRU_BUDGET_MB");
                            const char* b = getenv("SCAR_METAL_MOE_LRU_MAX_SLOTS");
                            const char* c = getenv("SCAR_METAL_MOE_POOL_CAP_BYTES");
                            const char* d = getenv("SCAR_METAL_MOE_DIRECT_IO");
                            if (a != nullptr) { had_mb = true;  val_mb = a; }
                            if (b != nullptr) { had_sl = true;  val_sl = b; }
                            if (c != nullptr) { had_pc = true;  val_pc = c; }
                            if (d != nullptr) { had_dio = true; val_dio = d; }
                            unsetenv("SCAR_METAL_MOE_LRU_BUDGET_MB");
                            unsetenv("SCAR_METAL_MOE_LRU_MAX_SLOTS");
                            unsetenv("SCAR_METAL_MOE_POOL_CAP_BYTES");
                            unsetenv("SCAR_METAL_MOE_DIRECT_IO");
                        }
                        ~ScopedLruEnv() {
                            if (had_mb)  setenv("SCAR_METAL_MOE_LRU_BUDGET_MB",   val_mb.c_str(),  1);
                            else         unsetenv("SCAR_METAL_MOE_LRU_BUDGET_MB");
                            if (had_sl)  setenv("SCAR_METAL_MOE_LRU_MAX_SLOTS",   val_sl.c_str(),  1);
                            else         unsetenv("SCAR_METAL_MOE_LRU_MAX_SLOTS");
                            if (had_pc)  setenv("SCAR_METAL_MOE_POOL_CAP_BYTES",  val_pc.c_str(),  1);
                            else         unsetenv("SCAR_METAL_MOE_POOL_CAP_BYTES");
                            if (had_dio) setenv("SCAR_METAL_MOE_DIRECT_IO",       val_dio.c_str(), 1);
                            else         unsetenv("SCAR_METAL_MOE_DIRECT_IO");
                        }
                    } env_guard;

                    /* Force multi-window ScarMetalZeroCopyFile split (32 KiB windows) */
                    setenv("SCAR_METAL_ZC_WINDOW_BYTES", "32768", 1);
                    ScarQw4CpuEngine*   c27 = nullptr;
                    ScarQw4MetalEngine* m27 = nullptr;
                    int oc = scar_qw4_cpu_open(f_mod.path, f_eng.path, f_bpe.path, f_usc.path, &cfg27, &c27);
                    int om = scar_qw4_metal_open(f_mod.path, f_eng.path, f_bpe.path, f_usc.path, &cfg27, &m27);
                    unsetenv("SCAR_METAL_ZC_WINDOW_BYTES");

                    if (oc == 0 && om == 0 && c27 != nullptr && m27 != nullptr) {
                        win_cnt_27b = scar_qw4_metal_window_count(m27);
                        bool step_ok = (scar_qw4_metal_is_zero_copy(m27) == 1 && win_cnt_27b >= 2u);
                        uint32_t tok = 12u;
                        uint32_t pre_toks[16] = {};
                        uint32_t m_hits_pre = 0u, c_hits_pre = 0u;
                        uint32_t evict_innov_hits = 0u;
                        std::vector<float> lc(128u), lm(128u);
                        for (uint32_t t = 0u; t < 16u; ++t) {
                            pre_toks[t] = tok;
                            ScarQw4StepMetrics mc = {}, mm = {};
                            if (scar_qw4_cpu_step_token(c27, tok, lc.data(), &mc) != 0 ||
                                scar_qw4_metal_step_token(m27, tok, lm.data(), &mm) != 0) {
                                step_ok = false; break;
                            }
                            double cs = scar_test_cos_strict_f64(lc.data(), lm.data(), 128u);
                            if (cs < min_cos_27b) min_cos_27b = cs;
                            if (!(cs > 0.9999) || mc.chosen_token != mm.chosen_token ||
                                mc.step_idx != t || mm.step_idx != t ||
                                mm.delta_bytes != 0 || mc.delta_bytes != 0 ||
                                fabsf(mc.scache_innovation - mm.scache_innovation) > 1.0e-3f) {
                                step_ok = false; break;
                            }
                            if (t >= cfg27.ring_len && mm.scache_innovation > 0.0f) evict_innov_hits++;
                            c_hits_pre += mc.uscar_hits;
                            m_hits_pre += mm.uscar_hits;
                            tok = mc.chosen_token;
                        }
                        ok_27b = (step_ok && c_hits_pre >= 1u && c_hits_pre == m_hits_pre && evict_innov_hits >= 4u);

                        /* 27c: Coherent < 1 ms GDPR 0x00 wipe on Metal (single-fd MAP_SHARED) -> replay EXACT pre_toks[0..15]! */
                        bool wipe_ok = false, vac_ok = false, al_ok = false;
                        if (scar_qw4_metal_gdpr_wipe_0x00(m27, chash27) == 0 &&
                            scar_qw4_cpu_reset_state(c27) == 0 &&
                            scar_qw4_metal_reset_state(m27) == 0) {
                            uint32_t c_post = 0u, m_post = 0u;
                            bool replay_ok = true;
                            for (uint32_t t = 0u; t < 16u; ++t) {
                                ScarQw4StepMetrics mc2 = {}, mm2 = {};
                                if (scar_qw4_cpu_step_token(c27, pre_toks[t], lc.data(), &mc2) != 0 ||
                                    scar_qw4_metal_step_token(m27, pre_toks[t], lm.data(), &mm2) != 0 ||
                                    !(scar_test_cos_strict_f64(lc.data(), lm.data(), 128u) > 0.9999)) {
                                    replay_ok = false; break;
                                }
                                c_post += mc2.uscar_hits;
                                m_post += mm2.uscar_hits;
                            }
                            wipe_ok = (replay_ok && c_post == 0u && m_post == 0u);
                        }
                        ScarQw4EngineConfig vcfg27 = cfg27;
                        vcfg27.vacuum_kappa = 0.99999f;
                        ScarQw4MetalEngine* mvac = nullptr;
                        if (scar_qw4_metal_open(f_mod.path, f_eng.path, f_bpe.path, nullptr, &vcfg27, &mvac) == 0 && mvac != nullptr) {
                            ScarQw4StepMetrics vm = {};
                            if (scar_qw4_metal_step_token(mvac, 10u, nullptr, &vm) == 0 &&
                                vm.is_vacuum == 1u && vm.chosen_token == SCAR_QW4_VACUUM_TOKEN_SENTINEL) {
                                vac_ok = true;
                            }
                            scar_qw4_metal_close(mvac);
                        }
                        ScarQw4EngineConfig acfg27 = cfg27;
                        acfg27.anti_loop_pen = 50.0f;
                        ScarQw4CpuEngine* cal27 = nullptr;
                        ScarQw4MetalEngine* mal27 = nullptr;
                        if (scar_qw4_cpu_open(f_mod.path, f_eng.path, f_bpe.path, nullptr, &acfg27, &cal27) == 0 &&
                            scar_qw4_metal_open(f_mod.path, f_eng.path, f_bpe.path, nullptr, &acfg27, &mal27) == 0) {
                            ScarQw4StepMetrics amc = {}, amm = {};
                            if (scar_qw4_cpu_step_token(cal27, 12u, nullptr, &amc) == 0 &&
                                scar_qw4_metal_step_token(mal27, 12u, nullptr, &amm) == 0 &&
                                amc.is_vacuum == 0u && amm.is_vacuum == 0u &&
                                amc.chosen_token == amm.chosen_token && amm.chosen_token != 12u) {
                                al_ok = true;
                            }
                        }
                        if (mal27) scar_qw4_metal_close(mal27);
                        if (cal27) scar_qw4_cpu_close(cal27);

                        /* Gate 27d: Official Qwen4 root hyper_connection_mixer (FINAL_HC without FINAL_NORM, lowrank=5*D) CPU == Metal */
                        bool fhc_ok = false;
                        {
                            ScopedTempFile f_mod_hc("m3_fhc_mod", ".qw4.scar");
                            ScopedTempFile f_eng_hc("m3_fhc_eng", ".eng.scar");
                            ScopedTempFile f_bpe_hc("m3_fhc_bpe", ".bpe.scar");
                            if (scar_test_qw4_build_full_fixture_ex(f_mod_hc.path, f_eng_hc.path, f_bpe_hc.path, nullptr, nullptr, 1) == 0) {
                                ScarQw4CpuEngine* cf = nullptr;
                                ScarQw4MetalEngine* mf = nullptr;
                                if (scar_qw4_cpu_open(f_mod_hc.path, f_eng_hc.path, f_bpe_hc.path, nullptr, &cfg27, &cf) == 0 &&
                                    scar_qw4_metal_open(f_mod_hc.path, f_eng_hc.path, f_bpe_hc.path, nullptr, &cfg27, &mf) == 0) {
                                    bool step_ok = true;
                                    for (uint32_t t = 0u; t < 4u; ++t) {
                                        std::vector<float> lc(128u, 0.0f), lm(128u, 0.0f);
                                        ScarQw4StepMetrics sc = {}, sm = {};
                                        if (scar_qw4_cpu_step_token(cf, 20u + t, lc.data(), &sc) != 0 ||
                                            scar_qw4_metal_step_token(mf, 20u + t, lm.data(), &sm) != 0 ||
                                            sc.delta_bytes != 0ULL || sm.delta_bytes != 0ULL ||
                                            sc.chosen_token != sm.chosen_token ||
                                            !(scar_test_cos_strict_f64(lc.data(), lm.data(), 128u) > 0.99999)) {
                                            step_ok = false; break;
                                        }
                                    }
                                    fhc_ok = step_ok;
                                }
                                if (mf) scar_qw4_metal_close(mf);
                                if (cf) scar_qw4_cpu_close(cf);
                            }
                        }

                        /* Gate 27e: ring_len=512 CPU==Metal parity + scar_qw4_metal_clear_recent_tokens */
                        bool r512_clr_ok = false;
                        {
                            ScarQw4EngineConfig r512_b = cfg27;
                            r512_b.ring_len      = SCAR_QW4_MAX_RING_LEN;
                            r512_b.inv_temp      = 0.01f;
                            r512_b.anti_loop_pen = 0.0f;
                            ScarQw4EngineConfig r512_a = r512_b;
                            r512_a.anti_loop_pen = 50.0f;

                            ScarQw4CpuEngine*   c_clr  = nullptr;
                            ScarQw4MetalEngine* m_base = nullptr;
                            ScarQw4MetalEngine* m_keep = nullptr;
                            ScarQw4MetalEngine* m_clr  = nullptr;
                            if (scar_qw4_metal_clear_recent_tokens(nullptr) != 0 &&
                                scar_qw4_cpu_open(f_mod.path, f_eng.path, f_bpe.path, nullptr, &r512_a, &c_clr) == 0 &&
                                scar_qw4_metal_open(f_mod.path, f_eng.path, f_bpe.path, nullptr, &r512_b, &m_base) == 0 &&
                                scar_qw4_metal_open(f_mod.path, f_eng.path, f_bpe.path, nullptr, &r512_a, &m_keep) == 0 &&
                                scar_qw4_metal_open(f_mod.path, f_eng.path, f_bpe.path, nullptr, &r512_a, &m_clr) == 0) {
                                uint64_t sb0 = scar_qw4_metal_state_bytes(m_clr);
                                ScarQw4StepMetrics sc0 = {}, sb_m0 = {}, sk_m0 = {}, scl_m0 = {};
                                ScarQw4StepMetrics sc1 = {}, sb_m1 = {}, sk_m1 = {}, scl_m1 = {};
                                std::vector<float> lc1(128u, 0.0f), lmb1(128u, 0.0f), lmc1(128u, 0.0f);
                                if (scar_qw4_cpu_step_token(c_clr,   10u, nullptr, &sc0)    == 0 &&
                                    scar_qw4_metal_step_token(m_base, 10u, nullptr, &sb_m0) == 0 &&
                                    scar_qw4_metal_step_token(m_keep, 10u, nullptr, &sk_m0) == 0 &&
                                    scar_qw4_metal_step_token(m_clr,  10u, nullptr, &scl_m0)== 0 &&
                                    scar_qw4_cpu_clear_recent_tokens(c_clr)   == 0 &&
                                    scar_qw4_metal_clear_recent_tokens(m_clr) == 0 &&
                                    scar_qw4_metal_state_bytes(m_clr) == sb0 &&
                                    scar_qw4_cpu_step_token(c_clr,    11u, lc1.data(),  &sc1)    == 0 &&
                                    scar_qw4_metal_step_token(m_base, 11u, lmb1.data(), &sb_m1)  == 0 &&
                                    scar_qw4_metal_step_token(m_keep, 11u, nullptr,     &sk_m1)  == 0 &&
                                    scar_qw4_metal_step_token(m_clr,  11u, lmc1.data(), &scl_m1) == 0 &&
                                    scl_m1.step_idx == 1u && scl_m1.delta_bytes == 0 &&
                                    scl_m1.scache_innovation == 0.0f &&
                                    sb_m1.support_size == 128u && scl_m1.support_size == 127u &&
                                    sk_m1.support_size == 126u && sc1.support_size == 127u &&
                                    sc1.chosen_token == scl_m1.chosen_token &&
                                    memcmp(lmb1.data(), lmc1.data(), 128u * sizeof(float)) == 0 &&
                                    scar_test_cos_strict_f64(lc1.data(), lmc1.data(), 128u) > 0.99999) {
                                    r512_clr_ok = true;
                                }
                            }
                            if (m_clr)  scar_qw4_metal_close(m_clr);
                            if (m_keep) scar_qw4_metal_close(m_keep);
                            if (m_base) scar_qw4_metal_close(m_base);
                            if (c_clr)  scar_qw4_cpu_close(c_clr);
                        }

                        /* Gate 27f: Option C — Budgeted MoE Expert LRU Mode + Gap-Aware ZC Windows + Adversarial Guards */
                        bool lru_ok = false;
                        {
                            /* 27f-0: Direct unit check of scar_metal_zc_attach_windows_ex(max_gap_bytes=0) zero-bridging */
                            bool gap_unit_ok = false;
                            {
                                ScopedTempFile f_gap("g27f_gap", ".bin");
                                const size_t gap_file_sz = 128u * 1024u;
                                std::vector<uint8_t> zeros(gap_file_sz, 0x5Au);
                                if (scar_write_buffer_atomic(f_gap.path, zeros.data(), zeros.size()) == 0) {
                                    id<MTLDevice> dev_g = MTLCreateSystemDefaultDevice();
                                    ScarMetalZeroCopyFile zc_gap;
                                    if (dev_g != nil && scar_metal_zc_mmap_open(f_gap.path, false, &zc_gap) == 0) {
                                        const ScarMetalZcSpan gspans[2] = { {0u, 4096u}, {98304u, 4096u} };
                                        if (scar_metal_zc_attach_windows_ex(dev_g, &zc_gap, gspans, 2u, 0u, 0u) == 0 &&
                                            zc_gap.verify_zero_copy() &&
                                            zc_gap.window_count() == 2u &&
                                            zc_gap.total_window_bytes() < zc_gap.aligned_len) {
                                            id<MTLBuffer> b0 = nil, b1 = nil, bg = nil;
                                            NSUInteger o0 = 0u, o1 = 0u, og = 0u;
                                            if (scar_metal_zc_resolve(&zc_gap, 0u, 4096u, &b0, &o0) == 0 &&
                                                scar_metal_zc_resolve(&zc_gap, 98304u, 4096u, &b1, &o1) == 0 &&
                                                scar_metal_zc_resolve(&zc_gap, 49152u, 4096u, &bg, &og) != 0) {
                                                gap_unit_ok = true;
                                            }
                                            b0 = nil; b1 = nil; bg = nil;
                                        }
                                        zc_gap.release_all();
                                    }
                                    dev_g = nil;
                                }
                            }

                            /* 27f-1 & 27f-2: Larger routed MoE slabs (INTER=256 -> >100 KiB/layer) guaranteeing unwired pages */
                            bool lru_min_ok = false, lru_hit_ok = false, lru_adv_ok = false;
                            {
                                ScopedTempFile f_lm("g27f_lru", ".qw4.scar");
                                ScopedTempFile f_le("g27f_lru", ".eng.scar");
                                ScopedTempFile f_lb("g27f_lru", ".bpe.scar");
                                if (scar_test_qw4_build_full_fixture_custom(
                                        f_lm.path, f_le.path, f_lb.path, nullptr, nullptr, 0, 256u, 2u, 1) == 0) {
                                    ScarQw4CpuEngine* c_ref = nullptr;
                                    ScarQw4MetalEngine* m_zc = nullptr;
                                    setenv("SCAR_METAL_MOE_LRU_BUDGET_MB", "0", 1);
                                    unsetenv("SCAR_METAL_MOE_LRU_MAX_SLOTS");
                                    int rc_c  = scar_qw4_cpu_open(f_lm.path, f_le.path, f_lb.path, nullptr, &cfg27, &c_ref);
                                    int rc_zc = scar_qw4_metal_open(f_lm.path, f_le.path, f_lb.path, nullptr, &cfg27, &m_zc);

                                    /* Sub-case A: MAX_SLOTS == K (2) -> minimum pin-safe boundary */
                                    setenv("SCAR_METAL_MOE_LRU_BUDGET_MB", "1", 1);
                                    setenv("SCAR_METAL_MOE_LRU_MAX_SLOTS", "2", 1);
                                    ScarQw4MetalEngine* m_min = nullptr;
                                    int rc_min = scar_qw4_metal_open(f_lm.path, f_le.path, f_lb.path, nullptr, &cfg27, &m_min);

                                    /* Sub-case B: MAX_SLOTS = 5 (< 8 total experts across 2 layers) -> hits + misses + evictions */
                                    setenv("SCAR_METAL_MOE_LRU_BUDGET_MB", "1", 1);
                                    setenv("SCAR_METAL_MOE_LRU_MAX_SLOTS", "5", 1);
                                    ScarQw4MetalEngine* m_hit = nullptr;
                                    int rc_hit = scar_qw4_metal_open(f_lm.path, f_le.path, f_lb.path, nullptr, &cfg27, &m_hit);

                                    if (rc_c == 0 && rc_zc == 0 && rc_min == 0 && rc_hit == 0 &&
                                        c_ref != nullptr && m_zc != nullptr && m_min != nullptr && m_hit != nullptr) {
                                        ScarQw4MetalLruStats st_zc = {}, st_min = {}, st_hit = {};
                                        bool open_ok = (scar_qw4_metal_get_lru_stats(nullptr, &st_zc) != 0 &&
                                                        scar_qw4_metal_get_lru_stats(m_zc, &st_zc) == 0 &&
                                                        st_zc.enabled == 0u && scar_qw4_metal_is_zero_copy(m_zc) == 1 &&
                                                        scar_qw4_metal_get_lru_stats(m_min, &st_min) == 0 &&
                                                        st_min.enabled == 1u && scar_qw4_metal_is_zero_copy(m_min) == 0 &&
                                                        st_min.pool_slots == 2u &&
                                                        st_min.wired_zc_bytes > 0ULL && st_min.wired_zc_bytes < st_min.file_bytes &&
                                                        scar_qw4_metal_get_lru_stats(m_hit, &st_hit) == 0 &&
                                                        st_hit.enabled == 1u && st_hit.pool_slots == 5u &&
                                                        st_hit.wired_zc_bytes > 0ULL && st_hit.wired_zc_bytes < st_hit.file_bytes);
                                        bool min_steps_ok = open_ok;
                                        bool hit_steps_ok = open_ok;
                                        std::vector<float> lc_f(128u), lzc(128u), lmin(128u), lhit(128u);
                                        uint32_t tok_f = 9u;
                                        for (uint32_t t = 0u; t < 12u && (min_steps_ok || hit_steps_ok); ++t) {
                                            ScarQw4StepMetrics mc = {}, mzc = {}, mmin = {}, mhit = {};
                                            if (scar_qw4_cpu_step_token(c_ref, tok_f, lc_f.data(), &mc) != 0 ||
                                                scar_qw4_metal_step_token(m_zc, tok_f, lzc.data(), &mzc) != 0 ||
                                                scar_qw4_metal_step_token(m_min, tok_f, lmin.data(), &mmin) != 0 ||
                                                scar_qw4_metal_step_token(m_hit, tok_f, lhit.data(), &mhit) != 0) {
                                                min_steps_ok = false; hit_steps_ok = false; break;
                                            }
                                            double cos_min_zc = scar_test_cos_strict_f64(lzc.data(), lmin.data(), 128u);
                                            double cos_hit_zc = scar_test_cos_strict_f64(lzc.data(), lhit.data(), 128u);
                                            double cos_hit_c  = scar_test_cos_strict_f64(lc_f.data(), lhit.data(), 128u);
                                            if (!(cos_min_zc > 0.99999) || mmin.chosen_token != mzc.chosen_token || mmin.delta_bytes != 0) {
                                                min_steps_ok = false;
                                            }
                                            if (!(cos_hit_zc > 0.99999) || !(cos_hit_c > 0.9999) ||
                                                mhit.chosen_token != mzc.chosen_token || mhit.delta_bytes != 0) {
                                                hit_steps_ok = false;
                                            }
                                            tok_f = mc.chosen_token;
                                        }
                                        (void)scar_qw4_metal_get_lru_stats(m_min, &st_min);
                                        (void)scar_qw4_metal_get_lru_stats(m_hit, &st_hit);
                                        lru_min_ok = (min_steps_ok && st_min.cache_misses > 0ULL && st_min.cache_evictions > 0ULL);

                                        /* Verify reset_state() preserves warm LRU cache cleanly and replays bit-identically */
                                        bool reset_ok = false;
                                        if (hit_steps_ok && st_hit.cache_hits > 0ULL && st_hit.cache_misses > 0ULL &&
                                            scar_qw4_metal_reset_state(m_zc) == 0 && scar_qw4_metal_reset_state(m_hit) == 0) {
                                            ScarQw4StepMetrics mzc0 = {}, mhit0 = {};
                                            if (scar_qw4_metal_step_token(m_zc, 9u, lzc.data(), &mzc0) == 0 &&
                                                scar_qw4_metal_step_token(m_hit, 9u, lhit.data(), &mhit0) == 0 &&
                                                mhit0.chosen_token == mzc0.chosen_token && mhit0.delta_bytes == 0 &&
                                                scar_test_cos_strict_f64(lzc.data(), lhit.data(), 128u) > 0.99999) {
                                                reset_ok = true;
                                            }
                                        }
                                        lru_hit_ok = (hit_steps_ok && reset_ok);
                                    }
                                     /* Sub-case C (Wave A): Multi-Pool (P>=2) + Lazy Law-1 (verify_crc=0) + S3-FIFO + Direct IO + SKIP_READOUT */
                                     bool lru_wavea_ok = false;
                                     {
                                         ScarQw4EngineConfig cfg_lazy = cfg27;
                                         cfg_lazy.verify_crc = 0u;
                                         /* Each slot in INTER=256 fixture is ~30-60 KiB -> pool_cap = 131072 (128 KiB) forces P >= 2 pools for 5 slots! */
                                         setenv("SCAR_METAL_MOE_LRU_BUDGET_MB",  "1",      1);
                                         setenv("SCAR_METAL_MOE_LRU_MAX_SLOTS",  "5",      1);
                                         setenv("SCAR_METAL_MOE_POOL_CAP_BYTES", "131072", 1);
                                         setenv("SCAR_METAL_MOE_DIRECT_IO",      "1",      1);
                                         ScarQw4MetalEngine* m_mp = nullptr;
                                         int rc_mp = scar_qw4_metal_open(f_lm.path, f_le.path, f_lb.path, nullptr, &cfg_lazy, &m_mp);
                                         unsetenv("SCAR_METAL_MOE_POOL_CAP_BYTES");
                                         unsetenv("SCAR_METAL_MOE_DIRECT_IO");

                                         bool mp_ok = false;
                                         if (rc_mp == 0 && m_mp != nullptr && c_ref != nullptr && m_zc != nullptr) {
                                             ScarQw4MetalLruStats st_mp = {};
                                             if (scar_qw4_metal_get_lru_stats(m_mp, &st_mp) == 0 &&
                                                 st_mp.enabled == 1u && st_mp.pool_slots == 5u &&
                                                 st_mp.num_pools >= 2u && st_mp.num_pools <= SCAR_METAL_MOE_MAX_POOLS &&
                                                 scar_qw4_cpu_reset_state(c_ref) == 0 &&
                                                 scar_qw4_metal_reset_state(m_zc) == 0) {
                                                 bool steps_ok = true;
                                                 std::vector<float> lc_mp(128u), lzc_mp(128u), lmp(128u);
                                                 uint32_t tok_mp = 9u;
                                                 for (uint32_t t = 0u; t < 12u; ++t) {
                                                     ScarQw4StepMetrics mc = {}, mzc = {}, mmp = {};
                                                     if (scar_qw4_cpu_step_token(c_ref, tok_mp, lc_mp.data(), &mc) != 0 ||
                                                         scar_qw4_metal_step_token(m_zc, tok_mp, lzc_mp.data(), &mzc) != 0 ||
                                                         scar_qw4_metal_step_token(m_mp, tok_mp, lmp.data(), &mmp) != 0 ||
                                                         mmp.chosen_token != mzc.chosen_token || mmp.delta_bytes != 0 ||
                                                         !(scar_test_cos_strict_f64(lzc_mp.data(), lmp.data(), 128u) > 0.99999) ||
                                                         !(scar_test_cos_strict_f64(lc_mp.data(), lmp.data(), 128u) > 0.9999)) {
                                                         steps_ok = false; break;
                                                     }
                                                     tok_mp = mc.chosen_token;
                                                 }
                                                 (void)scar_qw4_metal_get_lru_stats(m_mp, &st_mp);
                                                 mp_ok = (steps_ok && st_mp.cache_hits > 0ULL &&
                                                          st_mp.cache_misses > 0ULL && st_mp.cache_evictions > 0ULL);
                                             }
                                         }

                                         /* SKIP_READOUT parity on BOTH C99 and Metal (3 skipped prefill steps + 1 readout step == 4 full steps) */
                                         bool skip_ok = false;
                                         if (mp_ok && c_ref != nullptr && m_mp != nullptr) {
                                             const uint32_t ptoks[4] = { 9u, 17u, 23u, 31u };
                                             std::vector<float> lc_full(128u), lc_skip(128u), lm_full(128u), lm_skip(128u);
                                             ScarQw4StepMetrics mc_full = {}, mc_skip = {}, mm_full = {}, mm_skip = {};
                                             bool f_ok = (scar_qw4_cpu_reset_state(c_ref) == 0 && scar_qw4_metal_reset_state(m_mp) == 0);
                                             for (uint32_t t = 0u; f_ok && t < 4u; ++t) {
                                                 if (scar_qw4_cpu_step_token_ex(c_ref, ptoks[t], 0u, (t == 3u) ? lc_full.data() : nullptr, &mc_full) != 0 ||
                                                     scar_qw4_metal_step_token_ex(m_mp, ptoks[t], 0u, (t == 3u) ? lm_full.data() : nullptr, &mm_full) != 0) {
                                                     f_ok = false;
                                                 }
                                             }
                                             bool s_ok = (f_ok && scar_qw4_cpu_reset_state(c_ref) == 0 && scar_qw4_metal_reset_state(m_mp) == 0);
                                             for (uint32_t t = 0u; s_ok && t < 4u; ++t) {
                                                 const uint32_t fl = (t < 3u) ? SCAR_QW4_STEP_SKIP_READOUT : 0u;
                                                 if (scar_qw4_cpu_step_token_ex(c_ref, ptoks[t], fl, (t == 3u) ? lc_skip.data() : nullptr, &mc_skip) != 0 ||
                                                     scar_qw4_metal_step_token_ex(m_mp, ptoks[t], fl, (t == 3u) ? lm_skip.data() : nullptr, &mm_skip) != 0) {
                                                     s_ok = false;
                                                 }
                                                 if (s_ok && t < 3u) {
                                                     if (mc_skip.chosen_token != SCAR_QW4_VACUUM_TOKEN_SENTINEL ||
                                                         mm_skip.chosen_token != SCAR_QW4_VACUUM_TOKEN_SENTINEL ||
                                                         mc_skip.delta_bytes != 0 || mm_skip.delta_bytes != 0) {
                                                         s_ok = false;
                                                     }
                                                 }
                                             }
                                             /* Fail-closed checks: unknown flag (~SCAR_QW4_STEP_KNOWN_MASK) and SKIP_READOUT with non-NULL out_logits_opt */
                                             const uint32_t bad_step_flag = SCAR_QW4_STEP_KNOWN_MASK + 1u;
                                             bool fc_ok = (scar_qw4_cpu_step_token_ex(c_ref, 9u, bad_step_flag, nullptr, nullptr) != 0 &&
                                                           scar_qw4_metal_step_token_ex(m_mp, 9u, bad_step_flag, nullptr, nullptr) != 0 &&
                                                           scar_qw4_cpu_step_token_ex(c_ref, 9u, SCAR_QW4_STEP_SKIP_READOUT, lc_skip.data(), nullptr) != 0 &&
                                                           scar_qw4_metal_step_token_ex(m_mp, 9u, SCAR_QW4_STEP_SKIP_READOUT, lm_skip.data(), nullptr) != 0);
                                             if (s_ok && fc_ok &&
                                                 mc_full.step_idx == 3u && mc_skip.step_idx == 3u &&
                                                 mm_full.step_idx == 3u && mm_skip.step_idx == 3u &&
                                                 mc_full.chosen_token == mc_skip.chosen_token &&
                                                 mm_full.chosen_token == mm_skip.chosen_token &&
                                                 mc_skip.chosen_token == mm_skip.chosen_token &&
                                                 memcmp(lc_full.data(), lc_skip.data(), 128u * sizeof(float)) == 0 &&
                                                 memcmp(lm_full.data(), lm_skip.data(), 128u * sizeof(float)) == 0) {
                                                 skip_ok = true;
                                             }
                                         }
                                         if (m_mp) scar_qw4_metal_close(m_mp);
                                         lru_wavea_ok = (mp_ok && skip_ok);
                                     }

                                     if (m_hit) scar_qw4_metal_close(m_hit);
                                     if (m_min) scar_qw4_metal_close(m_min);
                                     if (m_zc)  scar_qw4_metal_close(m_zc);
                                     if (c_ref) scar_qw4_cpu_close(c_ref);

                                     /* Adversarial fail-closed env checks */
                                     const char* bad_mb[] = { "abc", "-1", "99999999999999999999999" };
                                     lru_adv_ok = lru_wavea_ok;
                                     unsetenv("SCAR_METAL_MOE_LRU_MAX_SLOTS");
                                     unsetenv("SCAR_METAL_MOE_POOL_CAP_BYTES");
                                     unsetenv("SCAR_METAL_MOE_DIRECT_IO");
                                     for (size_t bi = 0u; bi < sizeof(bad_mb) / sizeof(bad_mb[0]); ++bi) {
                                         setenv("SCAR_METAL_MOE_LRU_BUDGET_MB", bad_mb[bi], 1);
                                         ScarQw4MetalEngine* mbad = nullptr;
                                         if (scar_qw4_metal_open(f_lm.path, f_le.path, f_lb.path, nullptr, &cfg27, &mbad) == 0 || mbad != nullptr) {
                                             lru_adv_ok = false;
                                             if (mbad) scar_qw4_metal_close(mbad);
                                         }
                                     }
                                     const char* bad_sl[] = { "abc", "0", "1" }; /* K=2, so 0 and 1 must fail closed */
                                     setenv("SCAR_METAL_MOE_LRU_BUDGET_MB", "1", 1);
                                     for (size_t bi = 0u; bi < sizeof(bad_sl) / sizeof(bad_sl[0]); ++bi) {
                                         setenv("SCAR_METAL_MOE_LRU_MAX_SLOTS", bad_sl[bi], 1);
                                         ScarQw4MetalEngine* mbad = nullptr;
                                         if (scar_qw4_metal_open(f_lm.path, f_le.path, f_lb.path, nullptr, &cfg27, &mbad) == 0 || mbad != nullptr) {
                                             lru_adv_ok = false;
                                             if (mbad) scar_qw4_metal_close(mbad);
                                         }
                                     }
                                     unsetenv("SCAR_METAL_MOE_LRU_MAX_SLOTS");
                                     const char* bad_pc[] = { "abc", "0", "1" }; /* < 1 slot -> fail closed */
                                     for (size_t bi = 0u; bi < sizeof(bad_pc) / sizeof(bad_pc[0]); ++bi) {
                                         setenv("SCAR_METAL_MOE_POOL_CAP_BYTES", bad_pc[bi], 1);
                                         ScarQw4MetalEngine* mbad = nullptr;
                                         if (scar_qw4_metal_open(f_lm.path, f_le.path, f_lb.path, nullptr, &cfg27, &mbad) == 0 || mbad != nullptr) {
                                             lru_adv_ok = false;
                                             if (mbad) scar_qw4_metal_close(mbad);
                                         }
                                     }
                                     unsetenv("SCAR_METAL_MOE_POOL_CAP_BYTES");
                                     const char* bad_dio[] = { "abc", "2", "-1" };
                                     for (size_t bi = 0u; bi < sizeof(bad_dio) / sizeof(bad_dio[0]); ++bi) {
                                         setenv("SCAR_METAL_MOE_DIRECT_IO", bad_dio[bi], 1);
                                         ScarQw4MetalEngine* mbad = nullptr;
                                         if (scar_qw4_metal_open(f_lm.path, f_le.path, f_lb.path, nullptr, &cfg27, &mbad) == 0 || mbad != nullptr) {
                                             lru_adv_ok = false;
                                             if (mbad) scar_qw4_metal_close(mbad);
                                         }
                                     }
                                     unsetenv("SCAR_METAL_MOE_DIRECT_IO");
                                }
                            }

                            /* 27f-3: K=1, pool_slots=1 intrusive DLL edge case + 0-MoE dense-only safety (zero SIGFPE) */
                            bool lru_edge_ok = false;
                            {
                                ScopedTempFile f_k1("g27f_k1", ".qw4.scar");
                                ScopedTempFile f_dn("g27f_dn", ".qw4.scar");
                                bool k1_ok = false, dn_ok = false;
                                if (scar_test_qw4_build_full_fixture_custom(
                                        f_k1.path, nullptr, nullptr, nullptr, nullptr, 0, 64u, 1u, 1) == 0) {
                                    setenv("SCAR_METAL_MOE_LRU_BUDGET_MB", "1", 1);
                                    setenv("SCAR_METAL_MOE_LRU_MAX_SLOTS", "1", 1);
                                    ScarQw4MetalEngine* mk1 = nullptr;
                                    ScarQw4CpuEngine*   ck1 = nullptr;
                                    if (scar_qw4_cpu_open(f_k1.path, nullptr, nullptr, nullptr, &cfg27, &ck1) == 0 &&
                                        scar_qw4_metal_open(f_k1.path, nullptr, nullptr, nullptr, &cfg27, &mk1) == 0) {
                                        ScarQw4MetalLruStats sk1 = {};
                                        std::vector<float> lc_k1(128u), lm_k1(128u);
                                        ScarQw4StepMetrics mc = {}, mm = {};
                                        if (scar_qw4_metal_get_lru_stats(mk1, &sk1) == 0 &&
                                            sk1.enabled == 1u && sk1.pool_slots == 1u &&
                                            scar_qw4_cpu_step_token(ck1, 5u, lc_k1.data(), &mc) == 0 &&
                                            scar_qw4_metal_step_token(mk1, 5u, lm_k1.data(), &mm) == 0 &&
                                            mm.delta_bytes == 0 && mc.chosen_token == mm.chosen_token &&
                                            scar_test_cos_strict_f64(lc_k1.data(), lm_k1.data(), 128u) > 0.9999) {
                                            k1_ok = true;
                                        }
                                    }
                                    if (mk1) scar_qw4_metal_close(mk1);
                                    if (ck1) scar_qw4_cpu_close(ck1);
                                }
                                if (scar_test_qw4_build_full_fixture_custom(
                                        f_dn.path, nullptr, nullptr, nullptr, nullptr, 0, 64u, 0u, 0) == 0) {
                                    setenv("SCAR_METAL_MOE_LRU_BUDGET_MB", "1", 1);
                                    unsetenv("SCAR_METAL_MOE_LRU_MAX_SLOTS");
                                    ScarQw4MetalEngine* mdn = nullptr;
                                    ScarQw4CpuEngine*   cdn = nullptr;
                                    if (scar_qw4_cpu_open(f_dn.path, nullptr, nullptr, nullptr, &cfg27, &cdn) == 0 &&
                                        scar_qw4_metal_open(f_dn.path, nullptr, nullptr, nullptr, &cfg27, &mdn) == 0) {
                                        ScarQw4MetalLruStats sdn = {};
                                        std::vector<float> lc_dn(128u), lm_dn(128u);
                                        ScarQw4StepMetrics mc = {}, mm = {};
                                        if (scar_qw4_metal_get_lru_stats(mdn, &sdn) == 0 &&
                                            sdn.enabled == 0u && scar_qw4_metal_is_zero_copy(mdn) == 1 &&
                                            scar_qw4_cpu_step_token(cdn, 6u, lc_dn.data(), &mc) == 0 &&
                                            scar_qw4_metal_step_token(mdn, 6u, lm_dn.data(), &mm) == 0 &&
                                            mm.delta_bytes == 0 && mc.chosen_token == mm.chosen_token &&
                                            scar_test_cos_strict_f64(lc_dn.data(), lm_dn.data(), 128u) > 0.9999) {
                                            dn_ok = true;
                                        }
                                    }
                                    if (mdn) scar_qw4_metal_close(mdn);
                                    if (cdn) scar_qw4_cpu_close(cdn);
                                }
                                lru_edge_ok = (k1_ok && dn_ok);
                            }

                            lru_ok = (gap_unit_ok && lru_min_ok && lru_hit_ok && lru_adv_ok && lru_edge_ok);
                            if (!lru_ok) {
                                fprintf(stderr, "  [Gate 27f LRU detail] gap=%d min=%d hit=%d adv=%d edge=%d\n",
                                        gap_unit_ok?1:0, lru_min_ok?1:0, lru_hit_ok?1:0, lru_adv_ok?1:0, lru_edge_ok?1:0);
                            }
                        }

                        /* Gate 27g (Wave B): AGX Shader Turbo & MTLSharedEvent Adversarial Verification:
                         *   (27g-1) INT4_BLK64 + extreme Law-1 gamma hoist ({1e30f, 1e-35f, 0.0f, 2.5f}) vs C99
                         *   (27g-2) k_qw4_raw_f16_gemv 128-col active-pair mask (1e35*0 + 1e-10*1), FP16 subnormals (+-0x0001u), +-Inf, -0.0, odd cols=5
                         *   (27g-3) 3-stage k_qw4_tsallis15_stage1/2/3: sparse fast-path, ccnt==1024 full bitonic sort, flat V=2048 fallback (>1024),
                         *           duplicate recent_tokens @ 3e38f anti-loop, and all-NaN vacuum
                         *   (27g-4) Post-eviction SCache MH (surp_thresh=0 -> active BiorthDualWheel) + LRU mixed L0(has_shared=1)/L1(has_shared=0) */
                        bool waveb_ok = false;
                        {
                            /* 27g-1: Extreme gamma hoist in k_qw4_gemv_prep_scar + 4-lane INT4_BLK64 GEMV */
                            bool g27_b1_ok = false;
                            {
                                size_t blen_g = 0u;
                                uint8_t* gblob = scar_test_qw4_encode_mat(
                                    32u, 128u, SCAR_SCI2D_CODEC_INT4_BLK64, 1, 0, 4u, 0, 0, 2u, 7777u, 0.35f, &blen_g);
                                if (gblob != nullptr) {
                                    ScarBlockViewV6 gbv;
                                    if (scar_block_view_v6_bind(gblob, blen_g, 0, &gbv) == 0 && gbv.gamma_ranks != nullptr) {
                                        size_t goff = (size_t)(reinterpret_cast<const uint8_t*>(gbv.gamma_ranks) - gblob);
                                        const float ext_g[4] = { 1.0e30f, 1.0e-35f, 0.0f, 2.5f };
                                        if (goff + sizeof(ext_g) <= blen_g) {
                                            memcpy(gblob + goff, ext_g, sizeof(ext_g));
                                        }
                                        if (scar_block_view_v6_bind(gblob, blen_g, 0, &gbv) == 0) {
                                            std::vector<float> xin(128u), yc(32u), ym(32u);
                                            scar_test_qw4_fill_harmonic(xin.data(), 1u, 128u, 7778u, 1.0e-18f);
                                            if (scar_qw4_cpu_block_gemv_f32(&gbv, xin.data(), yc.data()) == 0 &&
                                                scar_qw4_metal_block_gemv_f32(&gbv, xin.data(), ym.data()) == 0) {
                                                double e2 = 0.0, r2 = 0.0;
                                                bool fin = true;
                                                for (uint32_t r = 0u; r < 32u; ++r) {
                                                    if (!scar_isfinite_f32(ym[r])) { fin = false; break; }
                                                    double d = (double)ym[r] - (double)yc[r];
                                                    e2 += d * d; r2 += (double)yc[r] * (double)yc[r];
                                                }
                                                double rel = (r2 > 0.0) ? sqrt(e2 / r2) : sqrt(e2);
                                                g27_b1_ok = (fin && r2 > 0.0 && rel < 1.0e-4);
                                            }
                                        }
                                    }
                                    free(gblob);
                                }
                            }

                            /* 27g-2 & 27g-3: Direct Metal kernel verification of k_qw4_raw_f16_gemv + 3-stage sampler */
                            bool g27_b2_ok = false, g27_b4_ok = false;
                            {
                                id<MTLDevice> dev_b = MTLCreateSystemDefaultDevice();
                                id<MTLCommandQueue> q_b = (dev_b != nil) ? [dev_b newCommandQueue] : nil;
                                NSArray<NSString*>* req_b = @[
                                    @"k_qw4_raw_f16_gemv",
                                    @"k_qw4_tsallis15_stage1",
                                    @"k_qw4_tsallis15_stage2",
                                    @"k_qw4_tsallis15_stage3"
                                ];
                                id<MTLLibrary> lib_b = (dev_b != nil) ? scar_metal_load_library_common(
                                    dev_b, (const void*)&scar_metal_engine_load_zero_copy, "Gate27g", req_b) : nil;
                                id<MTLComputePipelineState> p_raw = (lib_b != nil) ? scar_metal_make_pso_common(dev_b, lib_b, "k_qw4_raw_f16_gemv", "Gate27g") : nil;
                                id<MTLComputePipelineState> p_s1  = (lib_b != nil) ? scar_metal_make_pso_common(dev_b, lib_b, "k_qw4_tsallis15_stage1", "Gate27g") : nil;
                                id<MTLComputePipelineState> p_s2  = (lib_b != nil) ? scar_metal_make_pso_common(dev_b, lib_b, "k_qw4_tsallis15_stage2", "Gate27g") : nil;
                                id<MTLComputePipelineState> p_s3  = (lib_b != nil) ? scar_metal_make_pso_common(dev_b, lib_b, "k_qw4_tsallis15_stage3", "Gate27g") : nil;

                                if (q_b != nil && p_raw != nil && p_s1 != nil && p_s2 != nil && p_s3 != nil) {
                                    MTLResourceOptions shr = MTLResourceStorageModeShared;
                                    /* 27g-2a: 128-col chunk with (x=1e35, w=0), (x=1e-10, w=1.0), FP16 subnormals (+0x0001u & -0x8001u), +-Inf, -0.0 */
                                    std::vector<uint16_t> w128(3u * 128u, 0u);
                                    std::vector<float>    x128(128u, 0.0f);
                                    x128[0]  = 1.0e35f;  w128[0]  = 0x0000u; /* 0.0 * 1e35 -> MUST NOT poison chunk_e! */
                                    x128[1]  = static_cast<float>(NAN); w128[1] = 0x3C00u; /* 1.0 * NaN -> 0 */
                                    x128[2]  = 1.0f;     w128[2]  = 0x7C00u; /* FP16 +Inf weight -> 0 */
                                    x128[3]  = 1.0f;     w128[3]  = 0xFC00u; /* FP16 -Inf weight -> 0 */
                                    x128[4]  = 1.0e-10f; w128[4]  = 0x3C00u; /* 1.0 * 1e-10 = 1e-10 */
                                    x128[8]  = 2.0e-10f; w128[8]  = 0x7E00u; /* FP16 NaN weight -> 0 */
                                    x128[12] = 1.0e35f;  w128[12] = 0x8000u; /* FP16 -0.0 * 1e35 -> MUST NOT poison chunk_e! */
                                    /* Row 1: +FP16 subnormal 0x0001u (+2^-24) * 1.0e-10f */
                                    w128[128u + 4u] = 0x0001u;
                                    /* Row 2: -FP16 subnormal 0x8001u (-2^-24) * 1.0e-10f */
                                    w128[256u + 4u] = 0x8001u;
                                    id<MTLBuffer> bw128 = [dev_b newBufferWithBytes:w128.data() length:w128.size() * sizeof(uint16_t) options:shr];
                                    id<MTLBuffer> bx128 = [dev_b newBufferWithBytes:x128.data() length:x128.size() * sizeof(float) options:shr];
                                    id<MTLBuffer> by128 = [dev_b newBufferWithLength:3u * sizeof(float) options:shr];

                                    /* 27g-2b: odd cols=5 scalar fallback (aux1 = 0) */
                                    const uint16_t w5[2u * 5u] = { 0x3C00u, 0x4000u, 0x0000u, 0x3C00u, 0xBC00u,
                                                                   0x3C00u, 0x0000u, 0x3C00u, 0x0000u, 0x4000u };
                                    const float    x5[5u]      = { 1.0f, 2.0f, 3.0f, 4.0f, 5.0f };
                                    id<MTLBuffer> bw5 = [dev_b newBufferWithBytes:w5 length:sizeof(w5) options:shr];
                                    id<MTLBuffer> bx5 = [dev_b newBufferWithBytes:x5 length:sizeof(x5) options:shr];
                                    id<MTLBuffer> by5 = [dev_b newBufferWithLength:2u * sizeof(float) options:shr];

                                    id<MTLCommandBuffer> cb_r = [q_b commandBuffer];
                                    id<MTLComputeCommandEncoder> ec_r = [cb_r computeCommandEncoder];
                                    ScarGpuQw4ElemParams ep128 = {};
                                    ep128.dim = 3u; ep128.group_dim = 128u; ep128.mode = 0u; ep128.aux0 = 0u; ep128.aux1 = 1u;
                                    [ec_r setComputePipelineState:p_raw];
                                    [ec_r setBuffer:bw128 offset:0 atIndex:0];
                                    [ec_r setBuffer:bx128 offset:0 atIndex:1];
                                    [ec_r setBuffer:by128 offset:0 atIndex:2];
                                    [ec_r setBytes:&ep128 length:sizeof(ep128) atIndex:3];
                                    [ec_r dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                                    ScarGpuQw4ElemParams ep5 = {};
                                    ep5.dim = 2u; ep5.group_dim = 5u; ep5.mode = 0u; ep5.aux0 = 0u; ep5.aux1 = 0u;
                                    [ec_r setBuffer:bw5 offset:0 atIndex:0];
                                    [ec_r setBuffer:bx5 offset:0 atIndex:1];
                                    [ec_r setBuffer:by5 offset:0 atIndex:2];
                                    [ec_r setBytes:&ep5 length:sizeof(ep5) atIndex:3];
                                    [ec_r dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                                    [ec_r endEncoding];
                                    if (scar_metal_commit_and_wait_common(cb_r, -1) == 0) {
                                        const float* y128 = static_cast<const float*>([by128 contents]);
                                        const float* y5p  = static_cast<const float*>([by5 contents]);
                                        const float exp_sub = scar_core_f16_bits_to_f32(0x0001u) * 1.0e-10f;
                                        g27_b2_ok = (fabsf(y128[0] - 1.0e-10f) <= 1.0e-15f &&
                                                     fabsf(y128[1] - exp_sub) <= exp_sub * 1.0e-4f &&
                                                     fabsf(y128[2] + exp_sub) <= exp_sub * 1.0e-4f &&
                                                     fabsf(y5p[0] - 4.0f) <= 1.0e-5f &&
                                                     fabsf(y5p[1] - 14.0f) <= 1.0e-5f);
                                    }

                                    /* 27g-3: 3-stage sampler across V=2048 (sparse fast-path, flat >1024 fallback, 3e38 dup anti-loop, all-NaN) */
                                    const uint32_t Vs = 2048u;
                                    id<MTLBuffer> b_lin  = [dev_b newBufferWithLength:Vs * sizeof(float) options:shr];
                                    id<MTLBuffer> b_lwk  = [dev_b newBufferWithLength:Vs * sizeof(float) options:shr];
                                    id<MTLBuffer> b_pwk  = [dev_b newBufferWithLength:Vs * sizeof(float) options:shr];
                                    id<MTLBuffer> b_rec  = [dev_b newBufferWithLength:SCAR_QW4_RECENT_RING_CAP * sizeof(uint32_t) options:shr];
                                    id<MTLBuffer> b_fin  = [dev_b newBufferWithLength:SCAR_QW4_SAMP_NUM_TGS * sizeof(uint32_t) options:shr];
                                    id<MTLBuffer> b_zmx  = [dev_b newBufferWithLength:SCAR_QW4_SAMP_NUM_TGS * sizeof(float) options:shr];
                                    id<MTLBuffer> b_cnt  = [dev_b newBufferWithLength:sizeof(uint32_t) options:shr];
                                    id<MTLBuffer> b_cidx = [dev_b newBufferWithLength:SCAR_QW4_SAMP_MAX_CANDS * sizeof(uint32_t) options:shr];
                                    id<MTLBuffer> b_cval = [dev_b newBufferWithLength:SCAR_QW4_SAMP_MAX_CANDS * sizeof(float) options:shr];
                                    id<MTLBuffer> b_meta = [dev_b newBufferWithLength:SCAR_QW4_SAMP_META_WORDS * sizeof(uint32_t) options:shr];

                                    auto run_samp3 = [&](const std::vector<float>& logits, const uint32_t* rec, uint32_t rlen,
                                                         float pen, float u_qmc, float vkap, uint32_t out_m[4]) -> bool {
                                        memcpy([b_lin contents], logits.data(), Vs * sizeof(float));
                                        memset([b_rec contents], 0, SCAR_QW4_RECENT_RING_CAP * sizeof(uint32_t));
                                        if (rlen > 0u && rec != nullptr) memcpy([b_rec contents], rec, rlen * sizeof(uint32_t));
                                        ScarGpuQw4SampleParams sp = {};
                                        sp.vocab_size = Vs; sp.inv_temp = 1.0f; sp.vacuum_kappa = vkap;
                                        sp.u_qmc = u_qmc; sp.anti_loop_pen = pen; sp.recent_len = rlen;
                                        id<MTLCommandBuffer> cbs = [q_b commandBuffer];
                                        id<MTLComputeCommandEncoder> ecs = [cbs computeCommandEncoder];
                                        [ecs setComputePipelineState:p_s1];
                                        [ecs setBytes:&sp length:sizeof(sp) atIndex:0];
                                        [ecs setBuffer:b_lin offset:0 atIndex:1];
                                        [ecs setBuffer:b_lwk offset:0 atIndex:2];
                                        [ecs setBuffer:b_rec offset:0 atIndex:3];
                                        [ecs setBuffer:b_fin offset:0 atIndex:4];
                                        [ecs setBuffer:b_zmx offset:0 atIndex:5];
                                        [ecs setBuffer:b_cnt offset:0 atIndex:6];
                                        [ecs dispatchThreadgroups:MTLSizeMake(SCAR_QW4_SAMP_NUM_TGS, 1, 1)
                                            threadsPerThreadgroup:MTLSizeMake(scar_metal_clamped_tg_256(p_s1), 1, 1)];
                                        [ecs setComputePipelineState:p_s2];
                                        [ecs setBytes:&sp length:sizeof(sp) atIndex:0];
                                        [ecs setBuffer:b_lwk offset:0 atIndex:1];
                                        [ecs setBuffer:b_fin offset:0 atIndex:2];
                                        [ecs setBuffer:b_zmx offset:0 atIndex:3];
                                        [ecs setBuffer:b_cnt offset:0 atIndex:4];
                                        [ecs setBuffer:b_cidx offset:0 atIndex:5];
                                        [ecs setBuffer:b_cval offset:0 atIndex:6];
                                        [ecs dispatchThreadgroups:MTLSizeMake(SCAR_QW4_SAMP_NUM_TGS, 1, 1)
                                            threadsPerThreadgroup:MTLSizeMake(scar_metal_clamped_tg_256(p_s2), 1, 1)];
                                        [ecs setComputePipelineState:p_s3];
                                        [ecs setBytes:&sp length:sizeof(sp) atIndex:0];
                                        [ecs setBuffer:b_lwk offset:0 atIndex:1];
                                        [ecs setBuffer:b_pwk offset:0 atIndex:2];
                                        [ecs setBuffer:b_fin offset:0 atIndex:3];
                                        [ecs setBuffer:b_zmx offset:0 atIndex:4];
                                        [ecs setBuffer:b_cnt offset:0 atIndex:5];
                                        [ecs setBuffer:b_cidx offset:0 atIndex:6];
                                        [ecs setBuffer:b_cval offset:0 atIndex:7];
                                        [ecs setBuffer:b_meta offset:0 atIndex:8];
                                        [ecs dispatchThreadgroups:MTLSizeMake(1, 1, 1)
                                            threadsPerThreadgroup:MTLSizeMake(scar_metal_clamped_tg_256(p_s3), 1, 1)];
                                        [ecs endEncoding];
                                        if (scar_metal_commit_and_wait_common(cbs, -1) != 0) return false;
                                        memcpy(out_m, [b_meta contents], 4u * sizeof(uint32_t));
                                        return true;
                                    };

                                    uint32_t sm1[4] = {}, sm2[4] = {}, sm3[4] = {}, sm4[4] = {};
                                    /* Case 1: Sparse 5 peaks (fast path + ascending-ID bitonic sort) */
                                    std::vector<float> l_sp(Vs, -10.0f);
                                    l_sp[17] = 5.0f; l_sp[503] = 5.2f; l_sp[1021] = 4.9f; l_sp[1500] = 5.1f; l_sp[2040] = 4.8f;
                                    std::vector<float> p_sp_c(Vs, 0.0f);
                                    scar_tsallis15_probs_f32(l_sp.data(), p_sp_c.data(), nullptr, (int)Vs);
                                    uint32_t c_tok1 = scar_tsallis15_select_qmc_u32(p_sp_c.data(), 0u, Vs, 0.618f);
                                    bool ok_s1 = (run_samp3(l_sp, nullptr, 0u, 0.0f, 0.618f, 0.0f, sm1) &&
                                                  sm1[1] == 0u && sm1[0] == c_tok1 && sm1[2] <= 5u &&
                                                  *static_cast<const uint32_t*>([b_cnt contents]) == 5u);

                                    /* Case 2: Flat V=2048 logits (cand_cnt > 1024 -> full-vocab fallback!) */
                                    std::vector<float> l_fl(Vs, 1.0f);
                                    std::vector<float> p_fl_c(Vs, 0.0f);
                                    scar_tsallis15_probs_f32(l_fl.data(), p_fl_c.data(), nullptr, (int)Vs);
                                    uint32_t c_tok2 = scar_tsallis15_select_qmc_u32(p_fl_c.data(), 0u, Vs, 0.371f);
                                    bool ok_s2 = (run_samp3(l_fl, nullptr, 0u, 0.0f, 0.371f, 0.0f, sm2) &&
                                                  sm2[1] == 0u && sm2[0] == c_tok2 && sm2[2] == Vs &&
                                                  *static_cast<const uint32_t*>([b_cnt contents]) > SCAR_QW4_SAMP_MAX_CANDS &&
                                                  fabsf(scar_bits_to_f32(sm2[3]) - (1.0f / (float)Vs)) < 1.0e-5f);

                                    /* Case 3: Presence-once anti-loop on duplicate recent_tokens @ 3e38f:
                                     *   FLT_MAX - 3e38 = +4.028e37 > 0 (penalized ONCE even though 42 appears twice -> 42 wins!)
                                     *   2.0e38  - 3e38 = -1.000e38 < 0 (single 3e38 repulsion flips winner to 99!) */
                                    std::vector<float> l_al(Vs, -1.0e38f);
                                    l_al[42] = FLT_MAX;
                                    l_al[99] = 0.0f;
                                    uint32_t dup_rec[4] = { 42u, 7u, 42u, 13u };
                                    uint32_t sm3b[4] = {};
                                    bool ok_s3a = (run_samp3(l_al, dup_rec, 4u, 3.0e38f, 0.5f, 0.0f, sm3) &&
                                                   sm3[1] == 0u && sm3[0] == 42u);
                                    l_al[42] = 2.0e38f;
                                    bool ok_s3b = (run_samp3(l_al, dup_rec, 4u, 3.0e38f, 0.5f, 0.0f, sm3b) &&
                                                   sm3b[1] == 0u && sm3b[0] == 99u);
                                    bool ok_s3 = (ok_s3a && ok_s3b);

                                    /* Case 4: All-NaN logits -> epistemic vacuum 0xFFFFFFFFu */
                                    std::vector<float> l_nn(Vs, static_cast<float>(NAN));
                                    bool ok_s4 = (run_samp3(l_nn, nullptr, 0u, 0.0f, 0.5f, 0.0f, sm4) &&
                                                  sm4[1] == 1u && sm4[0] == SCAR_QW4_VACUUM_TOKEN_SENTINEL && sm4[2] == 0u);

                                    /* Case 5: Exact boundary ccnt == 1024 (full bitonic sort with tg_size=256 < n_pad=1024) */
                                    uint32_t sm5[4] = {};
                                    std::vector<float> l_b1k(Vs, -10.0f);
                                    for (uint32_t i = 0u; i < SCAR_QW4_SAMP_MAX_CANDS; ++i) {
                                        l_b1k[i * 2u + 1u] = 2.0f + 0.0005f * (float)(i & 127u);
                                    }
                                    std::vector<float> p_b1k_c(Vs, 0.0f);
                                    scar_tsallis15_probs_f32(l_b1k.data(), p_b1k_c.data(), nullptr, (int)Vs);
                                    uint32_t c_tok5 = scar_tsallis15_select_qmc_u32(p_b1k_c.data(), 0u, Vs, 0.731f);
                                    bool ok_s5 = (run_samp3(l_b1k, nullptr, 0u, 0.0f, 0.731f, 0.0f, sm5) &&
                                                  sm5[1] == 0u && sm5[0] == c_tok5 &&
                                                  *static_cast<const uint32_t*>([b_cnt contents]) == SCAR_QW4_SAMP_MAX_CANDS);

                                    g27_b4_ok = (ok_s1 && ok_s2 && ok_s3 && ok_s4 && ok_s5);
                                }
                            }

                            /* 27g-4: Post-eviction SCache MH (surp_thresh=0 -> active BiorthDualWheel) +
                             *        MoE LRU with mixed L0(has_shared=1 overlap) & L1(has_shared=0 fallback + in_flight_cmd drain) */
                            bool g27_b36_ok = false;
                            {
                                ScopedTempFile f_ns("g27g_nosh", ".qw4.scar");
                                if (scar_test_qw4_build_full_fixture_custom(
                                        f_ns.path, nullptr, nullptr, nullptr, nullptr, 0, 64u, 2u, 2) == 0) {
                                    ScarQw4EngineConfig cfg_b = cfg27;
                                    cfg_b.ring_len    = 6u;
                                    cfg_b.surp_thresh = 0.0f; /* force active BiorthogonalDualWheel consolidation */
                                    setenv("SCAR_METAL_MOE_LRU_BUDGET_MB", "1", 1);
                                    setenv("SCAR_METAL_MOE_LRU_MAX_SLOTS", "4", 1);
                                    ScarQw4CpuEngine*   cb = nullptr;
                                    ScarQw4MetalEngine* mb = nullptr;
                                    int rc_cb = scar_qw4_cpu_open(f_ns.path, nullptr, nullptr, nullptr, &cfg_b, &cb);
                                    int rc_mb = scar_qw4_metal_open(f_ns.path, nullptr, nullptr, nullptr, &cfg_b, &mb);
                                    unsetenv("SCAR_METAL_MOE_LRU_BUDGET_MB");
                                    unsetenv("SCAR_METAL_MOE_LRU_MAX_SLOTS");
                                    if (rc_cb == 0 && rc_mb == 0 && cb != nullptr && mb != nullptr) {
                                        ScarQw4MetalLruStats st_ns = {};
                                        bool st_ok = (scar_qw4_metal_get_lru_stats(mb, &st_ns) == 0 &&
                                                      st_ns.enabled == 1u && scar_qw4_metal_is_zero_copy(mb) == 0);
                                        std::vector<float> lcb(128u), lmb(128u);
                                        uint32_t tb = 7u;
                                        for (uint32_t t = 0u; st_ok && t < 14u; ++t) {
                                            ScarQw4StepMetrics scb = {}, smb = {};
                                            if (scar_qw4_cpu_step_token(cb, tb, lcb.data(), &scb) != 0 ||
                                                scar_qw4_metal_step_token(mb, tb, lmb.data(), &smb) != 0 ||
                                                scb.chosen_token != smb.chosen_token || smb.delta_bytes != 0 ||
                                                !(scar_test_cos_strict_f64(lcb.data(), lmb.data(), 128u) > 0.9999)) {
                                                st_ok = false; break;
                                            }
                                            tb = scb.chosen_token;
                                        }
                                        g27_b36_ok = st_ok;
                                    }
                                    if (mb) scar_qw4_metal_close(mb);
                                    if (cb) scar_qw4_cpu_close(cb);
                                }
                            }
                            waveb_ok = (g27_b1_ok && g27_b2_ok && g27_b4_ok && g27_b36_ok);
                        }

                        /* Gate 27h (Wave C/B1/B2): Batched Prompt Prefill (B <= SCAR_QW4_PREFILL_MAX_BATCH=128, weight-reusing GEMM, Zero-Sync GPU MoE sort/indirect,
                         *   pin-safe LRU sub-waves U > pool_slots, Law-7 per-token 2^E isolation, atomic fail-closed):
                         *   (27h-1) Full ZC + C99 parity across ragged counts {1,7,13,B_max,B_max+1,B_max+6} (>64 recent ring + anti_loop=0.3),
                         *           mid-batch EOS, post-eviction SCache (ring_len=6, surp_thresh=0), .uscar v2 hits, + 4 decode steps
                         *   (27h-2) Budgeted MoE LRU sub-waves (U > pool_slots=2) on mixed has_shared=1/0 fixture (count=B_max+3 + 4 decode steps)
                         *   (27h-3) Direct Law-7 cross-token 2^E isolation on k_qw4_block_gemm (TM=8, INT4+E8MS) & k_qw4_raw_f16_gemm (TM=8, 128 & 5)
                         *   (27h-4) Atomic fail-closed rejections (count=0, NULL, bad flags, OOB in Chunk 1 leaves state untouched) & SKIP_READOUT */
                        bool wavec_ok = false;
                        {
                            /* 27h-1: Full ZC + C99 parity across ragged batches + mid-batch EOS + anti-loop >64 + post-prefill continuation */
                            bool g27_c1_ok = true;
                            {
                                ScarQw4EngineConfig cfg_c = cfg27;
                                cfg_c.ring_len       = 6u;
                                cfg_c.biorth_buckets = 4u; /* b_sub=8 < hd=16 avoids artificial 2x-overcomplete ridge tie-flip under unit(k_old_rot) */
                                cfg_c.surp_thresh    = 0.0f;
                                cfg_c.anti_loop_pen  = 0.3f;
                                ScarQw4CpuEngine*   c_pre = nullptr;
                                ScarQw4CpuEngine*   c_seq = nullptr;
                                ScarQw4MetalEngine* m_pre = nullptr;
                                ScarQw4MetalEngine* m_seq = nullptr;
                                if (scar_qw4_cpu_open(f_mod.path, f_eng.path, f_bpe.path, f_usc.path, &cfg_c, &c_pre) == 0 &&
                                    scar_qw4_cpu_open(f_mod.path, f_eng.path, f_bpe.path, f_usc.path, &cfg_c, &c_seq) == 0 &&
                                    scar_qw4_metal_open(f_mod.path, f_eng.path, f_bpe.path, f_usc.path, &cfg_c, &m_pre) == 0 &&
                                    scar_qw4_metal_open(f_mod.path, f_eng.path, f_bpe.path, f_usc.path, &cfg_c, &m_seq) == 0) {
                                    const ScarBpeView* bv = scar_qw4_metal_get_bpe(m_pre);
                                    const uint32_t eos_t = (bv != nullptr && bv->hdr.eos_id < 128u) ? bv->hdr.eos_id : 2u;
                                    const uint32_t counts[6] = { 1u, 7u, 13u, SCAR_QW4_PREFILL_MAX_BATCH, SCAR_QW4_PREFILL_MAX_BATCH + 1u, SCAR_QW4_PREFILL_MAX_BATCH + 6u };
                                    std::vector<float> lc_p(128u), lc_s(128u), lm_p(128u), lm_s(128u);
                                    for (uint32_t ci = 0u; g27_c1_ok && ci < 6u; ++ci) {
                                        const uint32_t cnt = counts[ci];
                                        std::vector<uint32_t> ptoks(cnt);
                                        for (uint32_t k = 0u; k < cnt; ++k) {
                                            uint64_t h = scar_core_splitmix64(((uint64_t)ci + 1ULL) * 0x9E3779B97F4A7C15ULL ^ (uint64_t)(k + 1u));
                                            ptoks[k] = (uint32_t)(h % 128u);
                                        }
                                        if (cnt >= 7u) ptoks[3] = eos_t; /* mid-batch EOS must NOT abort or corrupt prefill */
                                        if (scar_qw4_cpu_reset_state(c_pre) != 0 || scar_qw4_cpu_reset_state(c_seq) != 0 ||
                                            scar_qw4_metal_reset_state(m_pre) != 0 || scar_qw4_metal_reset_state(m_seq) != 0) {
                                            g27_c1_ok = false; break;
                                        }
                                        ScarQw4StepMetrics mcp = {}, mcs = {}, mmp = {}, mms = {};
                                        for (uint32_t k = 0u; k < cnt; ++k) {
                                            const uint32_t fl = (k + 1u < cnt) ? SCAR_QW4_STEP_SKIP_READOUT : 0u;
                                            if (scar_qw4_cpu_step_token_ex(c_seq, ptoks[k], fl, (fl == 0u) ? lc_s.data() : nullptr, &mcs) != 0 ||
                                                scar_qw4_metal_step_token_ex(m_seq, ptoks[k], fl, (fl == 0u) ? lm_s.data() : nullptr, &mms) != 0) {
                                                g27_c1_ok = false; break;
                                            }
                                        }
                                        if (!g27_c1_ok) break;
                                        if (scar_qw4_cpu_prefill_tokens(c_pre, ptoks.data(), cnt, 0u, lc_p.data(), &mcp) != 0 ||
                                            scar_qw4_metal_prefill_tokens(m_pre, ptoks.data(), cnt, 0u, lm_p.data(), &mmp) != 0 ||
                                            mcp.delta_bytes != 0 || mmp.delta_bytes != 0 ||
                                            mcp.step_idx != cnt - 1u || mmp.step_idx != cnt - 1u ||
                                            mcp.chosen_token != mcs.chosen_token || mmp.chosen_token != mms.chosen_token ||
                                            mmp.chosen_token != mcs.chosen_token ||
                                            mmp.uscar_hits != mms.uscar_hits || mcp.uscar_hits != mcs.uscar_hits ||
                                            memcmp(lc_p.data(), lc_s.data(), 128u * sizeof(float)) != 0 ||
                                            !(scar_test_cos_strict_f64(lm_s.data(), lc_s.data(), 128u) > 0.9999) ||
                                            !(scar_test_cos_strict_f64(lm_p.data(), lm_s.data(), 128u) > 0.995) ||
                                            !(scar_test_cos_strict_f64(lm_p.data(), lc_s.data(), 128u) > 0.995)) {
                                            fprintf(stderr, "  [Gate 27h-c1 prefill fail] ci=%u cnt=%u tok=(cp:%u cs:%u mp:%u ms:%u) uh=(cp:%u cs:%u mp:%u ms:%u) cos_sc=%.7f cos_mm=%.7f cos_mc=%.7f\n",
                                                    ci, cnt, mcp.chosen_token, mcs.chosen_token, mmp.chosen_token, mms.chosen_token,
                                                    mcp.uscar_hits, mcs.uscar_hits, mmp.uscar_hits, mms.uscar_hits,
                                                    scar_test_cos_strict_f64(lm_s.data(), lc_s.data(), 128u),
                                                    scar_test_cos_strict_f64(lm_p.data(), lm_s.data(), 128u),
                                                    scar_test_cos_strict_f64(lm_p.data(), lc_s.data(), 128u));
                                            g27_c1_ok = false; break;
                                        }
                                        /* Post-prefill continuation: 4 sequential decode steps must remain bit-exact/cos>0.995 (exact token match) */
                                        uint32_t ntok = mcs.chosen_token;
                                        for (uint32_t d = 0u; g27_c1_ok && d < 4u; ++d) {
                                            if (ntok >= 128u) ntok = (d + 11u) % 128u;
                                            if (scar_qw4_cpu_step_token(c_pre, ntok, lc_p.data(), &mcp) != 0 ||
                                                scar_qw4_cpu_step_token(c_seq, ntok, lc_s.data(), &mcs) != 0 ||
                                                scar_qw4_metal_step_token(m_pre, ntok, lm_p.data(), &mmp) != 0 ||
                                                scar_qw4_metal_step_token(m_seq, ntok, lm_s.data(), &mms) != 0 ||
                                                mmp.delta_bytes != 0 || mmp.chosen_token != mms.chosen_token ||
                                                mmp.chosen_token != mcs.chosen_token ||
                                                memcmp(lc_p.data(), lc_s.data(), 128u * sizeof(float)) != 0 ||
                                                !(scar_test_cos_strict_f64(lm_s.data(), lc_s.data(), 128u) > 0.995) ||
                                                !(scar_test_cos_strict_f64(lm_p.data(), lm_s.data(), 128u) > 0.995) ||
                                                !(scar_test_cos_strict_f64(lm_p.data(), lc_s.data(), 128u) > 0.995)) {
                                                fprintf(stderr, "  [Gate 27h-c1 decode fail] ci=%u cnt=%u d=%u tok=(cp:%u cs:%u mp:%u ms:%u) cos_sc=%.7f cos_mm=%.7f cos_mc=%.7f\n",
                                                        ci, cnt, d, mcp.chosen_token, mcs.chosen_token, mmp.chosen_token, mms.chosen_token,
                                                        scar_test_cos_strict_f64(lm_s.data(), lc_s.data(), 128u),
                                                        scar_test_cos_strict_f64(lm_p.data(), lm_s.data(), 128u),
                                                        scar_test_cos_strict_f64(lm_p.data(), lc_s.data(), 128u));
                                                g27_c1_ok = false; break;
                                            }
                                            ntok = mcs.chosen_token;
                                        }
                                    }
                                } else {
                                    g27_c1_ok = false;
                                }
                                if (m_seq) scar_qw4_metal_close(m_seq);
                                if (m_pre) scar_qw4_metal_close(m_pre);
                                if (c_seq) scar_qw4_cpu_close(c_seq);
                                if (c_pre) scar_qw4_cpu_close(c_pre);
                            }

                            /* 27h-2: Budgeted MoE LRU multi-wave sub-batching (U > pool_slots=2) + mixed has_shared=1/0 */
                            bool g27_c2_ok = false;
                            {
                                ScopedTempFile f_wlru("g27h_lru", ".qw4.scar");
                                if (scar_test_qw4_build_full_fixture_custom(
                                        f_wlru.path, nullptr, nullptr, nullptr, nullptr, 0, 64u, 2u, 2) == 0) {
                                    ScarQw4EngineConfig cfg_wl = cfg27;
                                    cfg_wl.ring_len    = 6u;
                                    cfg_wl.surp_thresh = 0.0f;
                                    setenv("SCAR_METAL_MOE_LRU_BUDGET_MB", "1", 1);
                                    setenv("SCAR_METAL_MOE_LRU_MAX_SLOTS", "2", 1); /* forces U > pool_slots sub-waves! */
                                    ScarQw4CpuEngine*   cl = nullptr;
                                    ScarQw4MetalEngine* ml = nullptr;
                                    int rc_cl = scar_qw4_cpu_open(f_wlru.path, nullptr, nullptr, nullptr, &cfg_wl, &cl);
                                    int rc_ml = scar_qw4_metal_open(f_wlru.path, nullptr, nullptr, nullptr, &cfg_wl, &ml);
                                    unsetenv("SCAR_METAL_MOE_LRU_BUDGET_MB");
                                    unsetenv("SCAR_METAL_MOE_LRU_MAX_SLOTS");
                                    if (rc_cl == 0 && rc_ml == 0 && cl != nullptr && ml != nullptr) {
                                        ScarQw4MetalLruStats st_wl = {};
                                        bool ok_l = (scar_qw4_metal_get_lru_stats(ml, &st_wl) == 0 &&
                                                     st_wl.enabled == 1u && st_wl.pool_slots == 2u);
                                        const uint32_t cnt_l = SCAR_QW4_PREFILL_MAX_BATCH + 3u;
                                        std::vector<uint32_t> ltoks(cnt_l);
                                        for (uint32_t k = 0u; k < cnt_l; ++k) ltoks[k] = (uint32_t)((k * 13u + 5u) % 128u);
                                        std::vector<float> lc_l(128u), lm_l(128u);
                                        ScarQw4StepMetrics mcl = {}, mml = {};
                                        for (uint32_t k = 0u; ok_l && k < cnt_l; ++k) {
                                            const uint32_t fl = (k + 1u < cnt_l) ? SCAR_QW4_STEP_SKIP_READOUT : 0u;
                                            if (scar_qw4_cpu_step_token_ex(cl, ltoks[k], fl, (fl == 0u) ? lc_l.data() : nullptr, &mcl) != 0) ok_l = false;
                                        }
                                        if (ok_l) {
                                            if (scar_qw4_metal_prefill_tokens(ml, ltoks.data(), cnt_l, 0u, lm_l.data(), &mml) != 0 ||
                                                mml.delta_bytes != 0 || mml.chosen_token != mcl.chosen_token ||
                                                mml.step_idx != cnt_l - 1u ||
                                                !(scar_test_cos_strict_f64(lc_l.data(), lm_l.data(), 128u) > 0.9999)) {
                                                ok_l = false;
                                            }
                                        }
                                        uint32_t ntok = mcl.chosen_token;
                                        for (uint32_t d = 0u; ok_l && d < 4u; ++d) {
                                            if (ntok >= 128u) ntok = (d + 19u) % 128u;
                                            if (scar_qw4_cpu_step_token(cl, ntok, lc_l.data(), &mcl) != 0 ||
                                                scar_qw4_metal_step_token(ml, ntok, lm_l.data(), &mml) != 0 ||
                                                mml.delta_bytes != 0 || mml.chosen_token != mcl.chosen_token ||
                                                !(scar_test_cos_strict_f64(lc_l.data(), lm_l.data(), 128u) > 0.9999)) {
                                                ok_l = false; break;
                                            }
                                            ntok = mcl.chosen_token;
                                        }
                                        g27_c2_ok = ok_l;
                                    }
                                    if (ml) scar_qw4_metal_close(ml);
                                    if (cl) scar_qw4_cpu_close(cl);
                                }
                            }

                            /* 27h-3: Direct Law-7 cross-token 2^E isolation on k_qw4_block_gemm (TM=8) & k_qw4_raw_f16_gemm (TM=8) */
                            bool g27_c3_ok = false;
                            {
                                id<MTLDevice> dev_c = MTLCreateSystemDefaultDevice();
                                id<MTLCommandQueue> q_c = (dev_c != nil) ? [dev_c newCommandQueue] : nil;
                                NSArray<NSString*>* req_c = @[
                                    @"k_qw4_gemv_prep_tiles",
                                    @"k_qw4_gemv_prep_scar",
                                    @"k_qw4_block_gemm",
                                    @"k_qw4_raw_f16_gemm"
                                ];
                                id<MTLLibrary> lib_c = (dev_c != nil) ? scar_metal_load_library_common(
                                    dev_c, (const void*)&scar_metal_engine_load_zero_copy, "Gate27h", req_c) : nil;
                                id<MTLComputePipelineState> p_pt  = (lib_c != nil) ? scar_metal_make_pso_common(dev_c, lib_c, "k_qw4_gemv_prep_tiles", "Gate27h") : nil;
                                id<MTLComputePipelineState> p_ps  = (lib_c != nil) ? scar_metal_make_pso_common(dev_c, lib_c, "k_qw4_gemv_prep_scar",  "Gate27h") : nil;
                                id<MTLComputePipelineState> p_bg  = (lib_c != nil) ? scar_metal_make_pso_common(dev_c, lib_c, "k_qw4_block_gemm",      "Gate27h") : nil;
                                id<MTLComputePipelineState> p_rg  = (lib_c != nil) ? scar_metal_make_pso_common(dev_c, lib_c, "k_qw4_raw_f16_gemm",    "Gate27h") : nil;

                                if (q_c != nil && p_pt != nil && p_ps != nil && p_bg != nil && p_rg != nil) {
                                    MTLResourceOptions shr = MTLResourceStorageModeShared;
                                    const uint32_t R = 32u, C = 128u, B8 = SCAR_QW4_GEMM_TM;
                                    scar_ensure_global_luts();
                                    id<MTLBuffer> b_e8  = [dev_c newBufferWithBytes:scar_get_canonical_e8_lut()    length:256u * 8u * sizeof(float) options:shr];
                                    id<MTLBuffer> b_d4  = [dev_c newBufferWithBytes:scar_sci_get_default_d4_lut()  length:256u * 4u * sizeof(float) options:shr];
                                    id<MTLBuffer> b_s64 = [dev_c newBufferWithBytes:scar_sci_get_default_signs64() length:64u * sizeof(float)       options:shr];
                                    id<MTLBuffer> b_dum = [dev_c newBufferWithLength:256u  options:shr];
                                    memset([b_dum contents], 0, 256u);

                                    /* Test BOTH INT4_BLK64 (scar=4, spikes=2) and E8-MS (scar=2, spikes=2) */
                                    bool bg_both_ok = true;
                                    for (int cm = 0; cm < 2 && bg_both_ok; ++cm) {
                                        size_t blen_c = 0u;
                                        uint8_t* cblob = (cm == 0)
                                            ? scar_test_qw4_encode_mat(R, C, SCAR_SCI2D_CODEC_INT4_BLK64, 1, 0, 4u, 0, 0, 2u, 8801u, 0.35f, &blen_c)
                                            : scar_test_qw4_encode_mat(R, C, SCAR_SCI2D_CODEC_GOSSET_E8,  1, 1, 2u, 0, 0, 2u, 8802u, 0.35f, &blen_c);
                                        ScarBlockViewV6 cbv;
                                        ScarGpuBlockGemvParams gp = {};
                                        if (cblob == nullptr || scar_block_view_v6_bind(cblob, blen_c, 0, &cbv) != 0 ||
                                            scar_sci2d_build_block_gemv_params(&cbv, &gp) != 0) {
                                            bg_both_ok = false;
                                            free(cblob);
                                            break;
                                        }

                                        /* 8 tokens in the SAME micro-tile with extreme 55-decade Law-7 contrast + 0 + NaN/+-Inf/-0.0 */
                                        std::vector<float> xb((size_t)B8 * C, 0.0f);
                                        scar_test_qw4_fill_harmonic(xb.data() + 0u * C, 1u, C, 8810u, 1.0e30f);
                                        scar_test_qw4_fill_harmonic(xb.data() + 1u * C, 1u, C, 8811u, 1.0e-25f);
                                        /* token 2: exact all-zero empty tile */
                                        scar_test_qw4_fill_harmonic(xb.data() + 3u * C, 1u, C, 8813u, 1.0f);
                                        xb[3u * C + 0u] = static_cast<float>(NAN);
                                        xb[3u * C + 1u] = static_cast<float>(INFINITY);
                                        xb[3u * C + 2u] = -static_cast<float>(INFINITY);
                                        for (uint32_t c = 0u; c < C; ++c) xb[4u * C + c] = -0.0f;
                                        scar_test_qw4_fill_harmonic(xb.data() + 5u * C, 1u, C, 8815u, 1.0e-18f);
                                        scar_test_qw4_fill_harmonic(xb.data() + 6u * C, 1u, C, 8816u, 1.0e20f);
                                        scar_test_qw4_fill_harmonic(xb.data() + 7u * C, 1u, C, 8817u, 0.25f);

                                        const uint32_t pcols = gp.blocks_per_row << 6;
                                        const uint32_t tile_w = scar_core_qw4_gemv_tile_w(gp.subflags2d, gp.fwht_width);
                                        const uint32_t ntiles = pcols / tile_w;
                                        id<MTLBuffer> b_bl = [dev_c newBufferWithBytes:cblob length:blen_c options:shr];
                                        id<MTLBuffer> b_x  = [dev_c newBufferWithBytes:xb.data() length:xb.size() * sizeof(float) options:shr];
                                        id<MTLBuffer> b_xm = [dev_c newBufferWithLength:(size_t)B8 * pcols * sizeof(float) options:shr];
                                        id<MTLBuffer> b_xe = [dev_c newBufferWithLength:(size_t)B8 * pcols * sizeof(int)   options:shr];
                                        id<MTLBuffer> b_xr = [dev_c newBufferWithLength:(size_t)B8 * pcols * sizeof(float) options:shr];
                                        id<MTLBuffer> b_te = [dev_c newBufferWithLength:(size_t)B8 * ntiles * sizeof(int)  options:shr];
                                        id<MTLBuffer> b_zs = [dev_c newBufferWithLength:(size_t)B8 * 64u * sizeof(float)   options:shr];
                                        id<MTLBuffer> b_ze = [dev_c newBufferWithLength:(size_t)B8 * 64u * sizeof(int)     options:shr];
                                        id<MTLBuffer> b_y  = [dev_c newBufferWithLength:(size_t)B8 * R * sizeof(float)     options:shr];

                                        id<MTLCommandBuffer> cbg = [q_c commandBuffer];
                                        id<MTLComputeCommandEncoder> ecg = [cbg computeCommandEncoder];
                                        ScarGpuQw4ElemParams ep = {};
                                        ep.dim = pcols; ep.group_dim = ntiles; ep.mode = 0u; ep.aux0 = B8; ep.aux1 = C; ep.num_groups = 0u;
                                        [ecg setComputePipelineState:p_pt];
                                        [ecg setBytes:&gp length:sizeof(gp) atIndex:0];
                                        [ecg setBuffer:b_bl offset:0 atIndex:1];
                                        [ecg setBuffer:b_dum offset:0 atIndex:2];
                                        [ecg setBuffer:b_dum offset:0 atIndex:3];
                                        [ecg setBuffer:b_x offset:0 atIndex:4];
                                        [ecg setBuffer:b_s64 offset:0 atIndex:5];
                                        [ecg setBuffer:b_xm offset:0 atIndex:6];
                                        [ecg setBuffer:b_xe offset:0 atIndex:7];
                                        [ecg setBuffer:b_xr offset:0 atIndex:8];
                                        [ecg setBuffer:b_te offset:0 atIndex:9];
                                        [ecg setBytes:&ep length:sizeof(ep) atIndex:10];
                                        [ecg setBuffer:b_dum offset:0 atIndex:11];
                                        [ecg setBuffer:b_dum offset:0 atIndex:12];
                                        [ecg setBuffer:b_bl offset:0 atIndex:14];
                                        [ecg setBuffer:b_bl offset:0 atIndex:15];
                                        [ecg setBuffer:b_bl offset:0 atIndex:16];
                                        [ecg dispatchThreadgroups:MTLSizeMake(ntiles, B8, 1)
                                            threadsPerThreadgroup:MTLSizeMake(scar_metal_clamped_tg_256(p_pt), 1, 1)];

                                        [ecg setComputePipelineState:p_ps];
                                        [ecg setBytes:&gp length:sizeof(gp) atIndex:0];
                                        [ecg setBuffer:b_bl offset:0 atIndex:1];
                                        [ecg setBuffer:b_dum offset:0 atIndex:2];
                                        [ecg setBuffer:b_dum offset:0 atIndex:3];
                                        [ecg setBuffer:b_xm offset:0 atIndex:4];
                                        [ecg setBuffer:b_xe offset:0 atIndex:5];
                                        [ecg setBuffer:b_te offset:0 atIndex:6];
                                        [ecg setBuffer:b_zs offset:0 atIndex:7];
                                        [ecg setBuffer:b_ze offset:0 atIndex:8];
                                        [ecg setBytes:&ep length:sizeof(ep) atIndex:9];
                                        [ecg setBuffer:b_dum offset:0 atIndex:11];
                                        [ecg setBuffer:b_bl offset:0 atIndex:14];
                                        [ecg setBuffer:b_bl offset:0 atIndex:15];
                                        [ecg setBuffer:b_bl offset:0 atIndex:16];
                                        [ecg dispatchThreadgroups:MTLSizeMake(gp.scar_rank, B8, 1)
                                            threadsPerThreadgroup:MTLSizeMake(scar_metal_clamped_tg_256(p_ps), 1, 1)];

                                        ep.aux1 = R;
                                        [ecg setComputePipelineState:p_bg];
                                        [ecg setBytes:&gp length:sizeof(gp) atIndex:0];
                                        [ecg setBuffer:b_bl offset:0 atIndex:1];
                                        [ecg setBuffer:b_dum offset:0 atIndex:2];
                                        [ecg setBuffer:b_dum offset:0 atIndex:3];
                                        [ecg setBuffer:b_xm offset:0 atIndex:4];
                                        [ecg setBuffer:b_xe offset:0 atIndex:5];
                                        [ecg setBuffer:b_xr offset:0 atIndex:6];
                                        [ecg setBuffer:b_te offset:0 atIndex:7];
                                        [ecg setBuffer:b_zs offset:0 atIndex:8];
                                        [ecg setBuffer:b_ze offset:0 atIndex:9];
                                        [ecg setBuffer:b_e8 offset:0 atIndex:10];
                                        [ecg setBuffer:b_d4 offset:0 atIndex:11];
                                        [ecg setBuffer:b_y  offset:0 atIndex:12];
                                        [ecg setBytes:&ep length:sizeof(ep) atIndex:13];
                                        [ecg setBuffer:b_bl offset:0 atIndex:14];
                                        [ecg setBuffer:b_bl offset:0 atIndex:15];
                                        [ecg setBuffer:b_bl offset:0 atIndex:16];
                                        [ecg setBuffer:b_dum offset:0 atIndex:17];
                                        [ecg setBuffer:b_dum offset:0 atIndex:18];
                                        [ecg dispatchThreadgroups:MTLSizeMake((R + SCAR_QW4_GEMM_ROWS_PER_TG - 1u) / SCAR_QW4_GEMM_ROWS_PER_TG, 1u, 1u)
                                            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                                        [ecg endEncoding];
                                        if (scar_metal_commit_and_wait_common(cbg, -1) != 0) {
                                            bg_both_ok = false;
                                        } else {
                                            const float* ym = static_cast<const float*>([b_y contents]);
                                            std::vector<float> yc(R);
                                            for (uint32_t t = 0u; t < B8 && bg_both_ok; ++t) {
                                                if (scar_qw4_cpu_block_gemv_f32(&cbv, xb.data() + (size_t)t * C, yc.data()) != 0) {
                                                    bg_both_ok = false; break;
                                                }
                                                double e2 = 0.0, r2 = 0.0;
                                                for (uint32_t r = 0u; r < R; ++r) {
                                                    const float mv = ym[(size_t)t * R + r];
                                                    if (!scar_isfinite_f32(mv)) { bg_both_ok = false; break; }
                                                    double d = (double)mv - (double)yc[r];
                                                    e2 += d * d; r2 += (double)yc[r] * (double)yc[r];
                                                }
                                                if (t == 2u || t == 4u) {
                                                    if (e2 != 0.0) bg_both_ok = false;
                                                } else {
                                                    double rel = (r2 > 0.0) ? sqrt(e2 / r2) : sqrt(e2);
                                                    if (!(r2 > 0.0) || !(rel < 1.0e-4)) bg_both_ok = false;
                                                }
                                            }
                                        }
                                        free(cblob);
                                    }

                                    /* Direct k_qw4_raw_f16_gemm (TM=8) Law-7 cross-token test: cols=128 (vec4 hybrid fast+slow) + cols=5 (odd scalar) */
                                    bool rg_ok = false;
                                    {
                                        const uint32_t B4 = SCAR_QW4_RAW_GEMM_TM;
                                        std::vector<uint16_t> w128(3u * 128u, 0u);
                                        w128[0]          = 0x0000u; /* 0.0 */
                                        w128[4]          = 0x3C00u; /* 1.0 */
                                        w128[128u + 4u]  = 0x0001u; /* +FP16 subnormal */
                                        w128[256u + 4u]  = 0x8001u; /* -FP16 subnormal */
                                        std::vector<float> x4(B4 * 128u, 0.0f);
                                        x4[0u * 128u + 0u] = 1.0e35f;  x4[0u * 128u + 4u] = 1.0e30f; /* tok 0: huge (slow) */
                                        x4[1u * 128u + 0u] = 1.0e35f;  x4[1u * 128u + 4u] = 1.0e-25f;/* tok 1: tiny isolated (slow) */
                                        /* tok 2: all-zero (fast) */
                                        x4[3u * 128u + 0u] = static_cast<float>(NAN);
                                        x4[3u * 128u + 4u] = 1.0e-10f; /* tok 3: NaN sanitized (slow) */
                                        if (B4 >= 8u) {
                                            x4[4u * 128u + 4u] = 2.5f;     /* tok 4: normal fast-path + FP16 subnormal weights */
                                            x4[5u * 128u + 4u] = -3.75f;   /* tok 5: negative normal fast-path */
                                            x4[6u * 128u + 4u] = 1.0e-35f; /* tok 6: extreme tiny (slow) */
                                            x4[7u * 128u + 0u] = static_cast<float>(INFINITY);
                                            x4[7u * 128u + 4u] = 4.0f;     /* tok 7: 0*Inf sanitized (slow) */
                                        }
                                        id<MTLBuffer> bw128 = [dev_c newBufferWithBytes:w128.data() length:w128.size() * sizeof(uint16_t) options:shr];
                                        id<MTLBuffer> bx4   = [dev_c newBufferWithBytes:x4.data()   length:x4.size() * sizeof(float)     options:shr];
                                        id<MTLBuffer> by4   = [dev_c newBufferWithLength:B4 * 4u * sizeof(float) options:shr]; /* explicit y_stride=4 */

                                        const uint16_t w5[2u * 5u] = { 0x3C00u, 0x4000u, 0x0000u, 0x3C00u, 0xBC00u,
                                                                       0x3C00u, 0x0000u, 0x3C00u, 0x0000u, 0x4000u };
                                        std::vector<float> x5b(B4 * 5u, 0.0f);
                                        const float x5_seed[4u * 5u] = {
                                            1.0e20f, 2.0e20f, 3.0e20f, 4.0e20f, 5.0e20f,
                                            1.0e-20f, 2.0e-20f, 3.0e-20f, 4.0e-20f, 5.0e-20f,
                                            0.0f, 0.0f, 0.0f, 0.0f, 0.0f,
                                            1.0f, 2.0f, 3.0f, 4.0f, 5.0f
                                        };
                                        memcpy(x5b.data(), x5_seed, sizeof(x5_seed));
                                        for (uint32_t t = 4u; t < B4; ++t) {
                                            const float s = (t & 1u) ? -2.0f : 2.0f;
                                            for (uint32_t j = 0u; j < 5u; ++j) x5b[t * 5u + j] = s * (float)(j + 1u);
                                        }
                                        id<MTLBuffer> bw5  = [dev_c newBufferWithBytes:w5  length:sizeof(w5)  options:shr];
                                        id<MTLBuffer> bx5  = [dev_c newBufferWithBytes:x5b.data() length:x5b.size() * sizeof(float) options:shr];
                                        id<MTLBuffer> by5  = [dev_c newBufferWithLength:B4 * 2u * sizeof(float) options:shr];

                                        id<MTLCommandBuffer> cbr = [q_c commandBuffer];
                                        id<MTLComputeCommandEncoder> ecr = [cbr computeCommandEncoder];
                                        ScarGpuQw4ElemParams ep128 = {};
                                        ep128.dim = 3u; ep128.group_dim = 128u; ep128.mode = 0u; ep128.aux0 = 2u; ep128.aux1 = 4u; ep128.num_groups = B4;
                                        [ecr setComputePipelineState:p_rg];
                                        [ecr setBuffer:bw128 offset:0 atIndex:0];
                                        [ecr setBuffer:bx4   offset:0 atIndex:1];
                                        [ecr setBuffer:by4   offset:0 atIndex:2];
                                        [ecr setBytes:&ep128 length:sizeof(ep128) atIndex:3];
                                        [ecr dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                                        ScarGpuQw4ElemParams ep5 = {};
                                        ep5.dim = 2u; ep5.group_dim = 5u; ep5.mode = 0u; ep5.aux0 = 0u; ep5.aux1 = 2u; ep5.num_groups = B4;
                                        [ecr setBuffer:bw5 offset:0 atIndex:0];
                                        [ecr setBuffer:bx5 offset:0 atIndex:1];
                                        [ecr setBuffer:by5 offset:0 atIndex:2];
                                        [ecr setBytes:&ep5 length:sizeof(ep5) atIndex:3];
                                        [ecr dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                                        [ecr endEncoding];
                                        if (scar_metal_commit_and_wait_common(cbr, -1) == 0) {
                                            const float* y4 = static_cast<const float*>([by4 contents]);
                                            const float* y5 = static_cast<const float*>([by5 contents]);
                                            const float sub = scar_core_f16_bits_to_f32(0x0001u);
                                            rg_ok = (fabsf(y4[0u * 4u + 0u] - 1.0e30f) <= 1.0e26f &&
                                                     fabsf(y4[1u * 4u + 0u] - 1.0e-25f) <= 1.0e-29f &&
                                                     y4[2u * 4u + 0u] == 0.0f &&
                                                     fabsf(y4[3u * 4u + 0u] - 1.0e-10f) <= 1.0e-14f &&
                                                     fabsf(y4[3u * 4u + 1u] - sub * 1.0e-10f) <= sub * 1.0e-14f &&
                                                     fabsf(y4[3u * 4u + 2u] + sub * 1.0e-10f) <= sub * 1.0e-14f &&
                                                     fabsf(y5[0u * 2u + 0u] - 4.0e20f)  <= 1.0e16f &&
                                                     fabsf(y5[1u * 2u + 0u] - 4.0e-20f) <= 1.0e-24f &&
                                                     y5[2u * 2u + 0u] == 0.0f &&
                                                     fabsf(y5[3u * 2u + 0u] - 4.0f)  <= 1.0e-5f &&
                                                     fabsf(y5[3u * 2u + 1u] - 14.0f) <= 1.0e-5f);
                                            if (rg_ok && B4 >= 8u) {
                                                rg_ok = (fabsf(y4[4u * 4u + 0u] - 2.5f) <= 1.0e-5f &&
                                                         fabsf(y4[4u * 4u + 1u] - sub * 2.5f) <= sub * 1.0e-4f &&
                                                         fabsf(y4[4u * 4u + 2u] + sub * 2.5f) <= sub * 1.0e-4f &&
                                                         fabsf(y4[5u * 4u + 0u] + 3.75f) <= 1.0e-5f &&
                                                         fabsf(y4[6u * 4u + 0u] - 1.0e-35f) <= 1.0e-39f &&
                                                         fabsf(y4[7u * 4u + 0u] - 4.0f) <= 1.0e-5f &&
                                                         fabsf(y5[4u * 2u + 0u] - 8.0f)  <= 1.0e-5f &&
                                                         fabsf(y5[4u * 2u + 1u] - 28.0f) <= 1.0e-5f &&
                                                         fabsf(y5[5u * 2u + 0u] + 8.0f)  <= 1.0e-5f &&
                                                         fabsf(y5[5u * 2u + 1u] + 28.0f) <= 1.0e-5f);
                                            }
                                        }
                                    }
                                    g27_c3_ok = (bg_both_ok && rg_ok);
                                }
                            }

                            /* 27h-4: Atomic fail-closed prefill rejections & SKIP_READOUT contract */
                            bool g27_c4_ok = false;
                            {
                                ScarQw4CpuEngine*   c_fc = nullptr;
                                ScarQw4MetalEngine* m_fc = nullptr;
                                if (scar_qw4_cpu_open(f_mod.path, f_eng.path, f_bpe.path, f_usc.path, &cfg27, &c_fc) == 0 &&
                                    scar_qw4_metal_open(f_mod.path, f_eng.path, f_bpe.path, f_usc.path, &cfg27, &m_fc) == 0) {
                                    std::vector<float> dummy_l(128u), lc_ref(128u), lm_ref(128u), lc_after(128u), lm_after(128u);
                                    const uint32_t bad_oob_len = SCAR_QW4_PREFILL_MAX_BATCH + 8u;
                                    std::vector<uint32_t> bad_oob(bad_oob_len);
                                    for (uint32_t k = 0u; k < bad_oob_len; ++k) bad_oob[k] = k % 128u;
                                    bad_oob[SCAR_QW4_PREFILL_MAX_BATCH + 3u] = 128u; /* OOB in Chunk 1 (> SCAR_QW4_PREFILL_MAX_BATCH) */
                                    ScarQw4StepMetrics m_ref_c = {}, m_ref_m = {}, m_aft_c = {}, m_aft_m = {};
                                    bool ref_ok = (scar_qw4_cpu_step_token(c_fc, 9u, lc_ref.data(), &m_ref_c) == 0 &&
                                                   scar_qw4_metal_step_token(m_fc, 9u, lm_ref.data(), &m_ref_m) == 0 &&
                                                   scar_qw4_cpu_reset_state(c_fc) == 0 &&
                                                   scar_qw4_metal_reset_state(m_fc) == 0);
                                    bool rej_ok = ref_ok &&
                                        (scar_qw4_cpu_prefill_tokens(c_fc, bad_oob.data(), 0u, 0u, nullptr, nullptr) != 0) &&
                                        (scar_qw4_metal_prefill_tokens(m_fc, bad_oob.data(), 0u, 0u, nullptr, nullptr) != 0) &&
                                        (scar_qw4_cpu_prefill_tokens(c_fc, nullptr, 4u, 0u, nullptr, nullptr) != 0) &&
                                        (scar_qw4_metal_prefill_tokens(m_fc, nullptr, 4u, 0u, nullptr, nullptr) != 0) &&
                                        (scar_qw4_cpu_prefill_tokens(c_fc, bad_oob.data(), 4u, SCAR_QW4_STEP_SKIP_READOUT, dummy_l.data(), nullptr) != 0) &&
                                        (scar_qw4_metal_prefill_tokens(m_fc, bad_oob.data(), 4u, SCAR_QW4_STEP_SKIP_READOUT, dummy_l.data(), nullptr) != 0) &&
                                        (scar_qw4_cpu_prefill_tokens(c_fc, bad_oob.data(), 4u, SCAR_QW4_STEP_KNOWN_MASK + 1u, nullptr, nullptr) != 0) &&
                                        (scar_qw4_metal_prefill_tokens(m_fc, bad_oob.data(), 4u, SCAR_QW4_STEP_KNOWN_MASK + 1u, nullptr, nullptr) != 0) &&
                                        (scar_qw4_cpu_prefill_tokens(c_fc, bad_oob.data(), bad_oob_len, 0u, nullptr, nullptr) != 0) &&
                                        (scar_qw4_metal_prefill_tokens(m_fc, bad_oob.data(), bad_oob_len, 0u, nullptr, nullptr) != 0);
                                    /* Atomic guarantee: rejected multi-chunk OOB MUST NOT have mutated state via Chunk 0! */
                                    bool atom_ok = rej_ok &&
                                        (scar_qw4_cpu_step_token(c_fc, 9u, lc_after.data(), &m_aft_c) == 0) &&
                                        (scar_qw4_metal_step_token(m_fc, 9u, lm_after.data(), &m_aft_m) == 0) &&
                                        (m_aft_c.step_idx == 0u && m_aft_m.step_idx == 0u) &&
                                        (memcmp(lc_ref.data(), lc_after.data(), 128u * sizeof(float)) == 0) &&
                                        (memcmp(lm_ref.data(), lm_after.data(), 128u * sizeof(float)) == 0);
                                    /* SKIP_READOUT contract */
                                    bool skip_ok = false;
                                    if (atom_ok && scar_qw4_cpu_reset_state(c_fc) == 0 && scar_qw4_metal_reset_state(m_fc) == 0) {
                                        const uint32_t stoks[11] = { 1u, 3u, 5u, 7u, 11u, 13u, 17u, 19u, 23u, 29u, 31u };
                                        ScarQw4StepMetrics msc = {}, msm = {}, msc11 = {}, msm11 = {};
                                        if (scar_qw4_cpu_prefill_tokens(c_fc, stoks, 10u, SCAR_QW4_STEP_SKIP_READOUT, nullptr, &msc) == 0 &&
                                            scar_qw4_metal_prefill_tokens(m_fc, stoks, 10u, SCAR_QW4_STEP_SKIP_READOUT, nullptr, &msm) == 0 &&
                                            msc.chosen_token == SCAR_QW4_VACUUM_TOKEN_SENTINEL && msc.is_vacuum == 0u && msc.delta_bytes == 0 && msc.step_idx == 9u &&
                                            msm.chosen_token == SCAR_QW4_VACUUM_TOKEN_SENTINEL && msm.is_vacuum == 0u && msm.delta_bytes == 0 && msm.step_idx == 9u &&
                                            scar_qw4_cpu_step_token(c_fc, stoks[10], lc_after.data(), &msc11) == 0 &&
                                            scar_qw4_metal_step_token(m_fc, stoks[10], lm_after.data(), &msm11) == 0 &&
                                            msc11.step_idx == 10u && msm11.step_idx == 10u &&
                                            msc11.chosen_token == msm11.chosen_token &&
                                            scar_test_cos_strict_f64(lc_after.data(), lm_after.data(), 128u) > 0.9999) {
                                            skip_ok = true;
                                        }
                                    }
                                    g27_c4_ok = skip_ok;
                                }
                                if (m_fc) scar_qw4_metal_close(m_fc);
                                if (c_fc) scar_qw4_cpu_close(c_fc);
                            }
                            wavec_ok = (g27_c1_ok && g27_c2_ok && g27_c3_ok && g27_c4_ok);
                            if (!wavec_ok) {
                                fprintf(stderr, "  [Gate 27h detail] c1=%d c2=%d c3=%d c4=%d\n",
                                        g27_c1_ok?1:0, g27_c2_ok?1:0, g27_c3_ok?1:0, g27_c4_ok?1:0);
                            }
                        }

                        /* Gate 27i (Wave Q — Quality Restoration):
                         *   (27i-1) Single-source SO(2) Cody-Waite angle at step=1e7 & UINT32_MAX, +-FLT_MAX pair rotation,
                         *           Tsallis-1.5 simplex 1/sqrt(K), SO(2) on/off parity (C99 == Metal) across post-eviction Biorth dedup
                         *   (27i-2) Fail-closed validation of so2_phase_dim, so2_base_freq, scache_ring_beta on C99 & Metal
                         *   (27i-3) BPE dynamic unmerged <think>/</think> vs merged <> + Qwen4 \s+(?!\S) multi-space split */
                        bool waveq_ok = false;
                        {
                            bool g27_q1_ok = true;
                            {
                                /* Verify Knuth-TwoSum Cody-Waite SO(2) precision across ALL k=0..31 at step=1e7 & UINT32_MAX,
                                 * plus adversarial 0x3F7C5FFF, +-FLT_MAX, +-INFINITY, 1e8f, NAN, midpoint & salience decay! */
                                const float inv_f0 = scar_core_so2_inv_freq_base_f32(0u, 64u, SCAR_QW4_SO2_BASE_FREQ_F32);
                                const uint32_t big_steps[2] = { 10000000u, 0xFFFFFFFFu };
                                for (uint32_t kk = 0u; kk < 32u; ++kk) {
                                    const float inv_fk = scar_core_so2_inv_freq_base_f32(kk, 64u, SCAR_QW4_SO2_BASE_FREQ_F32);
                                    for (int bi = 0; bi < 2; ++bi) {
                                        float a_cw = scar_core_so2_angle_u32_f32(big_steps[bi], 0, inv_fk);
                                        double ref = fmod((double)big_steps[bi] * (double)inv_fk, 2.0 * SCAR_PI_F64);
                                        if (ref >  SCAR_PI_F64) ref -= 2.0 * SCAR_PI_F64;
                                        if (ref < -SCAR_PI_F64) ref += 2.0 * SCAR_PI_F64;
                                        double diff = fabs((double)a_cw - ref);
                                        if (diff > SCAR_PI_F64) diff = fabs(diff - 2.0 * SCAR_PI_F64);
                                        if (!scar_isfinite_f32(a_cw) || fabsf(a_cw) > (float)SCAR_PI_F64 + 1.0e-5f || !(diff < 1.0e-5)) {
                                            g27_q1_ok = false;
                                        }
                                    }
                                }
                                /* Adversarial near-2pi cancellation frequency (0x3F7C5FFF) at UINT32_MAX */
                                {
                                    uint32_t adv_bits = 0x3F7C5FFFu;
                                    float adv_ifq = 0.0f;
                                    memcpy(&adv_ifq, &adv_bits, sizeof(float));
                                    float a_adv = scar_core_so2_angle_u32_f32(0xFFFFFFFFu, 0, adv_ifq);
                                    double ref_adv = fmod((double)0xFFFFFFFFu * (double)adv_ifq, 2.0 * SCAR_PI_F64);
                                    if (ref_adv >  SCAR_PI_F64) ref_adv -= 2.0 * SCAR_PI_F64;
                                    if (ref_adv < -SCAR_PI_F64) ref_adv += 2.0 * SCAR_PI_F64;
                                    double d_adv = fabs((double)a_adv - ref_adv);
                                    if (d_adv > SCAR_PI_F64) d_adv = fabs(d_adv - 2.0 * SCAR_PI_F64);
                                    if (!scar_isfinite_f32(a_adv) || !(d_adv < 1.0e-5)) g27_q1_ok = false;
                                }
                                /* Adversarial |inv_freq| > pi (+-FLT_MAX, +-INFINITY, 1e8f, NAN) MUST stay finite in [-pi, pi] */
                                {
                                    const float bad_ifqs[6] = { FLT_MAX, -FLT_MAX, (float)INFINITY, -(float)INFINITY, 1.0e8f, (float)NAN };
                                    const uint32_t bad_st[3] = { 1u, 2u, 0xFFFFFFFFu };
                                    for (int ii = 0; ii < 6; ++ii) {
                                        for (int si = 0; si < 3; ++si) {
                                            float ab = scar_core_so2_angle_u32_f32(bad_st[si], si & 1, bad_ifqs[ii]);
                                            if (!scar_isfinite_f32(ab) || fabsf(ab) > (float)SCAR_PI_F64 + 1.0e-5f) g27_q1_ok = false;
                                        }
                                    }
                                }
                                /* Salience decay + Wave L1 non-rotting age & LOO uniqueness helpers */
                                {
                                    if (scar_core_decay_salience_f32(1.0e-31f, 0.9995f) != 0.0f ||
                                        scar_core_decay_salience_f32((float)NAN, 0.99f) != 0.0f ||
                                        !(scar_core_qw4_biorth_age_factor_f32(2048u, 0u, 0.9995f) > 0.92f) ||
                                        scar_core_qw4_loo_uniqueness_f32(4.0f) != 0.5f) {
                                        g27_q1_ok = false;
                                    }
                                }
                                float ry0 = 0.0f, ry1 = 0.0f;
                                scar_core_so2_rotate_pair_f32(FLT_MAX, -FLT_MAX, 0.78539816f, &ry0, &ry1);
                                if (!scar_isfinite_f32(ry0) || !scar_isfinite_f32(ry1)) g27_q1_ok = false;
                                if (!(fabsf(inv_f0 - 1.0f) < 1.0e-6f) ||
                                    !(fabsf(scar_core_tsallis15_simplex_inv_temp_f32(8u) - 0.35355339f) < 1.0e-5f) ||
                                    scar_core_qw4_so2_eff_dim(64u, 256u) != 64u ||
                                    scar_core_qw4_so2_eff_dim(64u, 16u)  != 16u ||
                                    scar_core_qw4_so2_eff_dim(0u,  256u) != 0u) {
                                    g27_q1_ok = false;
                                }
                                /* Verify SO(2) ON vs OFF parity (C99 == Metal) + actual effect on logits post-eviction */
                                ScarQw4EngineConfig cfg_on = cfg27, cfg_off = cfg27;
                                cfg_on.ring_len = 6u;  cfg_on.surp_thresh = 0.0f;  cfg_on.so2_phase_dim = 64u;
                                cfg_off.ring_len = 6u; cfg_off.surp_thresh = 0.0f; cfg_off.so2_phase_dim = 0u;
                                ScarQw4CpuEngine *cq_on = nullptr, *cq_off = nullptr;
                                ScarQw4MetalEngine *mq_on = nullptr, *mq_off = nullptr;
                                if (scar_qw4_cpu_open(f_mod.path, f_eng.path, f_bpe.path, f_usc.path, &cfg_on, &cq_on) == 0 &&
                                    scar_qw4_metal_open(f_mod.path, f_eng.path, f_bpe.path, f_usc.path, &cfg_on, &mq_on) == 0 &&
                                    scar_qw4_cpu_open(f_mod.path, f_eng.path, f_bpe.path, f_usc.path, &cfg_off, &cq_off) == 0 &&
                                    scar_qw4_metal_open(f_mod.path, f_eng.path, f_bpe.path, f_usc.path, &cfg_off, &mq_off) == 0) {
                                    uint32_t qtoks[20];
                                    for (uint32_t k = 0u; k < 20u; ++k) qtoks[k] = (k % 5u == 0u) ? 7u : ((k * 11u + 3u) % 128u);
                                    std::vector<float> lc_on(128u), lm_on(128u), lc_off(128u), lm_off(128u);
                                    ScarQw4StepMetrics mco = {}, mmo = {}, mcf = {}, mmf = {};
                                    if (scar_qw4_cpu_prefill_tokens(cq_on, qtoks, 20u, 0u, lc_on.data(), &mco) != 0 ||
                                        scar_qw4_metal_prefill_tokens(mq_on, qtoks, 20u, 0u, lm_on.data(), &mmo) != 0 ||
                                        scar_qw4_cpu_prefill_tokens(cq_off, qtoks, 20u, 0u, lc_off.data(), &mcf) != 0 ||
                                        scar_qw4_metal_prefill_tokens(mq_off, qtoks, 20u, 0u, lm_off.data(), &mmf) != 0 ||
                                        mco.delta_bytes != 0 || mmo.delta_bytes != 0 ||
                                        mco.chosen_token != mmo.chosen_token || mcf.chosen_token != mmf.chosen_token ||
                                        !(scar_test_cos_strict_f64(lc_on.data(), lm_on.data(), 128u) > 0.9999) ||
                                        !(scar_test_cos_strict_f64(lc_off.data(), lm_off.data(), 128u) > 0.9999) ||
                                        memcmp(lm_on.data(), lm_off.data(), 128u * sizeof(float)) == 0) {
                                        g27_q1_ok = false;
                                    }
                                } else {
                                    g27_q1_ok = false;
                                }
                                if (mq_off) scar_qw4_metal_close(mq_off);
                                if (cq_off) scar_qw4_cpu_close(cq_off);
                                if (mq_on)  scar_qw4_metal_close(mq_on);
                                if (cq_on)  scar_qw4_cpu_close(cq_on);
                            }

                            /* 27i-2: Fail-closed Wave Q config validation on C99 & Metal */
                            bool g27_q2_ok = true;
                            {
                                ScarQw4EngineConfig bads[6];
                                for (int i = 0; i < 6; ++i) bads[i] = cfg27;
                                bads[0].so2_phase_dim    = 32u;   /* not multiple of 64 */
                                bads[1].so2_phase_dim    = 2048u; /* > MAX_HEAD_DIM */
                                bads[2].so2_base_freq    = 5.0f;  /* < 10.0 */
                                bads[3].so2_base_freq    = static_cast<float>(NAN);
                                bads[4].scache_ring_beta = 0.0f;  /* must be > 0 */
                                bads[5].scache_ring_beta = 5.0f;  /* > 4.0 */
                                for (int i = 0; i < 6; ++i) {
                                    ScarQw4CpuEngine* cb = nullptr;
                                    ScarQw4MetalEngine* mb = nullptr;
                                    if (scar_qw4_cpu_open(f_mod.path, nullptr, nullptr, nullptr, &bads[i], &cb) == 0 || cb != nullptr ||
                                        scar_qw4_metal_open(f_mod.path, nullptr, nullptr, nullptr, &bads[i], &mb) == 0 || mb != nullptr) {
                                        g27_q2_ok = false;
                                    }
                                    if (cb) scar_qw4_cpu_close(cb);
                                    if (mb) scar_qw4_metal_close(mb);
                                }
                            }

                            /* 27i-3: BPE dynamic unmerged <think>/</think> vs merged <> + Qwen4 \s+(?!\S) multi-space split */
                            bool g27_q3_ok = false;
                            {
                                const char* toks_str[10] = { " ", "a", "\n", "<", ">", "  ", "   ", " a", "<>", "<think>" };
                                uint32_t offs[11];
                                uint8_t sblob[128];
                                uint32_t cur_off = 0u;
                                for (int i = 0; i < 10; ++i) {
                                    uint32_t tl = (uint32_t)strlen(toks_str[i]);
                                    offs[i] = cur_off;
                                    memcpy(sblob + cur_off, toks_str[i], tl);
                                    cur_off += tl;
                                }
                                offs[10] = cur_off;
                                ScarBpeMergeEntry merges[4] = {
                                    { 0u, 0u, 5u }, /* " " + " " -> "  " */
                                    { 5u, 0u, 6u }, /* "  " + " " -> "   " */
                                    { 0u, 1u, 7u }, /* " " + "a" -> " a" */
                                    { 3u, 4u, 8u }  /* "<" + ">" -> "<>" (MERGED!) */
                                };
                                uint8_t bbuf[4096];
                                size_t bl = scar_bpe_pack_to_buf(10u, 4u, 0u, 9u, offs, sblob, cur_off, merges, bbuf, sizeof(bbuf));
                                ScarBpeView bv;
                                if (bl > 0u && scar_bpe_view_bind(bbuf, bl, 1, &bv) == 0) {
                                    uint32_t ids1[16], ids2[16], ids3[16];
                                    /* "    a" -> ["   "(6), " a"(7)] via \s+(?!\S) split */
                                    size_t n1 = scar_bpe_encode_bytes(&bv, reinterpret_cast<const uint8_t*>("    a"), 5u, ids1, 16u);
                                    /* "<think><>" -> [<think>(9), <>(8)] (unmerged tag atomic, merged <> intact) */
                                    size_t n2 = scar_bpe_encode_bytes(&bv, reinterpret_cast<const uint8_t*>("<think><>"), 9u, ids2, 16u);
                                    /* "   \n" -> ["   "(6), "\n"(2)] (do NOT split before newline!) */
                                    size_t n3 = scar_bpe_encode_bytes(&bv, reinterpret_cast<const uint8_t*>("   \n"), 4u, ids3, 16u);
                                    g27_q3_ok = (n1 == 2u && ids1[0] == 6u && ids1[1] == 7u &&
                                                 n2 == 2u && ids2[0] == 9u && ids2[1] == 8u &&
                                                 n3 == 2u && ids3[0] == 6u && ids3[1] == 2u);
                                }
                            }
                            waveq_ok = (g27_q1_ok && g27_q2_ok && g27_q3_ok);
                        }

                        /* Gate 27j (Wave T2 — Tier-2 Dual RAW_FP16 {DN_IN_{A,B}, QSA_{K,V}_PROJ}):
                         *   (27j-1) Exact C99 == Metal Zero-Copy parity on single-token decode AND Wave C batched prefill
                         *           (B=8 > 1) when {DN_IN_A, DN_IN_B, QSA_K_PROJ, QSA_V_PROJ} are RAW_FP16
                         *   (27j-2) Fail-closed rejection on BOTH C99 & Metal of:
                         *           (a) RAW_FP16 on non-allowlisted DN_IN_QKV
                         *           (b) Poisoned FP16 qNaN (0x7E00) inside allowlisted DN_IN_A */
                        bool wavet2_ok = false;
                        {
                            bool g27_t2_1 = false, g27_t2_2 = false;
                            ScopedTempFile f_t2_m("g27j_t2_mod", ".qw4.scar");
                            ScopedTempFile f_t2_e("g27j_t2_eng", ".eng.scar");
                            ScopedTempFile f_t2_b("g27j_t2_bpe", ".bpe.scar");
                            ScopedTempFile f_t2_u("g27j_t2_usc", ".uscar");
                            ScopedTempFile f_bad_qkv("g27j_bad_qkv", ".qw4.scar");
                            ScopedTempFile f_bad_nan("g27j_bad_nan", ".qw4.scar");
                            uint64_t ch_t2 = 0ULL;
                            if (f_t2_m.path[0] != '\0' && f_t2_e.path[0] != '\0' &&
                                f_t2_b.path[0] != '\0' && f_t2_u.path[0] != '\0' &&
                                scar_test_qw4_build_full_fixture_custom(
                                    f_t2_m.path, f_t2_e.path, f_t2_b.path, f_t2_u.path, &ch_t2,
                                    SCAR_TEST_QW4_FIX_FINAL_HC | SCAR_TEST_QW4_FIX_RAW_F16_T2, 64u, 2u, 1) == 0) {
                                ScarQw4CpuEngine* c_t2 = nullptr;
                                ScarQw4MetalEngine* m_t2 = nullptr;
                                if (scar_qw4_cpu_open(f_t2_m.path, f_t2_e.path, f_t2_b.path, f_t2_u.path, &cfg27, &c_t2) == 0 &&
                                    scar_qw4_metal_open(f_t2_m.path, f_t2_e.path, f_t2_b.path, f_t2_u.path, &cfg27, &m_t2) == 0) {
                                    uint32_t t2_toks[8] = { 5u, 17u, 42u, 9u, 73u, 11u, 29u, 64u };
                                    std::vector<float> lc_s(128u), lm_s(128u), lc_p(128u), lm_p(128u);
                                    ScarQw4StepMetrics mcs = {}, mms = {}, mcp = {}, mmp = {};
                                    bool seq_ok = true;
                                    for (int s = 0; s < 8; ++s) {
                                        if (scar_qw4_cpu_step_token(c_t2, t2_toks[s], lc_s.data(), &mcs) != 0 ||
                                            scar_qw4_metal_step_token(m_t2, t2_toks[s], lm_s.data(), &mms) != 0 ||
                                            mcs.delta_bytes != 0 || mms.delta_bytes != 0) {
                                            seq_ok = false; break;
                                        }
                                    }
                                    bool pre_ok = (scar_qw4_cpu_reset_state(c_t2) == 0 &&
                                                   scar_qw4_metal_reset_state(m_t2) == 0 &&
                                                   scar_qw4_cpu_prefill_tokens(c_t2, t2_toks, 8u, 0u, lc_p.data(), &mcp) == 0 &&
                                                   scar_qw4_metal_prefill_tokens(m_t2, t2_toks, 8u, 0u, lm_p.data(), &mmp) == 0 &&
                                                   mcp.delta_bytes == 0 && mmp.delta_bytes == 0);
                                    if (seq_ok && pre_ok &&
                                        mcs.chosen_token == mms.chosen_token &&
                                        mcp.chosen_token == mmp.chosen_token &&
                                        mcs.chosen_token == mmp.chosen_token &&
                                        scar_test_cos_strict_f64(lc_s.data(), lm_s.data(), 128u) > 0.99999 &&
                                        scar_test_cos_strict_f64(lc_p.data(), lm_p.data(), 128u) > 0.99999 &&
                                        scar_test_cos_strict_f64(lm_s.data(), lm_p.data(), 128u) > 0.99999) {
                                        g27_t2_1 = true;
                                    }
                                }
                                if (m_t2) scar_qw4_metal_close(m_t2);
                                if (c_t2) scar_qw4_cpu_close(c_t2);
                            }
                            if (f_bad_qkv.path[0] != '\0' && f_bad_nan.path[0] != '\0' &&
                                scar_test_qw4_build_full_fixture_custom(
                                    f_bad_qkv.path, nullptr, nullptr, nullptr, nullptr,
                                    SCAR_TEST_QW4_FIX_BAD_RAW_F16_QKV, 64u, 2u, 1) == 0 &&
                                scar_test_qw4_build_full_fixture_custom(
                                    f_bad_nan.path, nullptr, nullptr, nullptr, nullptr,
                                    SCAR_TEST_QW4_FIX_BAD_NAN_F16, 64u, 2u, 1) == 0) {
                                ScarQw4CpuEngine *cb1 = nullptr, *cb2 = nullptr;
                                ScarQw4MetalEngine *mb1 = nullptr, *mb2 = nullptr;
                                g27_t2_2 = (scar_qw4_cpu_open(f_bad_qkv.path, nullptr, nullptr, nullptr, &cfg27, &cb1) != 0 && cb1 == nullptr &&
                                            scar_qw4_metal_open(f_bad_qkv.path, nullptr, nullptr, nullptr, &cfg27, &mb1) != 0 && mb1 == nullptr &&
                                            scar_qw4_cpu_open(f_bad_nan.path, nullptr, nullptr, nullptr, &cfg27, &cb2) != 0 && cb2 == nullptr &&
                                            scar_qw4_metal_open(f_bad_nan.path, nullptr, nullptr, nullptr, &cfg27, &mb2) != 0 && mb2 == nullptr &&
                                            scar_qw4_sub_allows_raw_f16_mat(SCAR_QW4_SUB_DN_IN_A) == 1 &&
                                            scar_qw4_sub_allows_raw_f16_mat(SCAR_QW4_SUB_DN_IN_B) == 1 &&
                                            scar_qw4_sub_allows_raw_f16_mat(SCAR_QW4_SUB_QSA_K_PROJ) == 1 &&
                                            scar_qw4_sub_allows_raw_f16_mat(SCAR_QW4_SUB_QSA_V_PROJ) == 1 &&
                                            scar_qw4_sub_allows_raw_f16_mat(SCAR_QW4_SUB_DN_IN_QKV) == 0 &&
                                            scar_qw4_sub_allows_raw_f16_mat(SCAR_QW4_SUB_LM_HEAD) == 0);
                                if (cb1) scar_qw4_cpu_close(cb1);
                                if (cb2) scar_qw4_cpu_close(cb2);
                                if (mb1) scar_qw4_metal_close(mb1);
                                if (mb2) scar_qw4_metal_close(mb2);
                            }
                            wavet2_ok = (g27_t2_1 && g27_t2_2);
                        }

                        /* Gate 27k (Wave L1 — Long-Horizon Sovereign SCache O(1)):
                         *   (27k-1) Exact 0.0-ULP bit-identity for T <= ring_len (sink=4/biorth=6 vs sink=0/biorth=256)
                         *   (27k-2) Post-eviction n_kv=2 long-horizon C99 == Metal parity (T=64, ring=20 > min_age=16, sink=4, biorth=6)
                         *           actively exercising ring_attn_q15 atomics, LOO Biorth eviction, parallel Cholesky/TRSM & prefill==step
                         *   (27k-3) Edge configs: sink_len=0 (no nil buffer!) & biorth_slots=256 > hd=16 rank-deficient Cholesky (44 evicts) */
                        bool wavel1_ok = false;
                        {
                            bool g27_l1_1 = false, g27_l1_2 = false, g27_l1_3 = false;
                            ScarQw4EngineConfig cfg_l1 = cfg27;
                            cfg_l1.ring_len = 20u; cfg_l1.sink_len = 4u; cfg_l1.biorth_slots = 6u; cfg_l1.surp_thresh = 0.0f;
                            ScarQw4EngineConfig cfg_l1_zero = cfg_l1;
                            cfg_l1_zero.sink_len = 0u; cfg_l1_zero.biorth_slots = SCAR_QW4_MAX_BIORTH_SLOTS;
                            ScarQw4CpuEngine *cl1 = nullptr, *cl1z = nullptr;
                            ScarQw4MetalEngine *ml1 = nullptr, *ml1z = nullptr;
                            if (scar_qw4_cpu_open(f_mod.path, f_eng.path, f_bpe.path, f_usc.path, &cfg_l1, &cl1) == 0 &&
                                scar_qw4_metal_open(f_mod.path, f_eng.path, f_bpe.path, f_usc.path, &cfg_l1, &ml1) == 0 &&
                                scar_qw4_cpu_open(f_mod.path, f_eng.path, f_bpe.path, f_usc.path, &cfg_l1_zero, &cl1z) == 0 &&
                                scar_qw4_metal_open(f_mod.path, f_eng.path, f_bpe.path, f_usc.path, &cfg_l1_zero, &ml1z) == 0) {
                                uint32_t l1_toks[64];
                                for (uint32_t s = 0u; s < 64u; ++s) l1_toks[s] = (s * 19u + 7u) % 128u;
                                std::vector<float> lc1(128u), lm1(128u), lc2(128u), lm2(128u), lm_pre(128u);
                                ScarQw4StepMetrics mc1 = {}, mm1 = {}, mc2 = {}, mm2 = {}, mmp = {};
                                bool id_ok = true, par_ok = true, edge_ok = true;
                                for (uint32_t s = 0u; s < 64u; ++s) {
                                    if (scar_qw4_cpu_step_token(cl1, l1_toks[s], lc1.data(), &mc1) != 0 ||
                                        scar_qw4_metal_step_token(ml1, l1_toks[s], lm1.data(), &mm1) != 0 ||
                                        scar_qw4_cpu_step_token(cl1z, l1_toks[s], lc2.data(), &mc2) != 0 ||
                                        scar_qw4_metal_step_token(ml1z, l1_toks[s], lm2.data(), &mm2) != 0 ||
                                        mc1.delta_bytes != 0 || mm1.delta_bytes != 0 ||
                                        mc2.delta_bytes != 0 || mm2.delta_bytes != 0) {
                                        par_ok = false; edge_ok = false; id_ok = false; break;
                                    }
                                    if (s < cfg_l1.ring_len) {
                                        if (memcmp(lc1.data(), lc2.data(), 128u * sizeof(float)) != 0 ||
                                            memcmp(lm1.data(), lm2.data(), 128u * sizeof(float)) != 0) {
                                            id_ok = false;
                                        }
                                    }
                                    if (mc1.chosen_token != mm1.chosen_token ||
                                        !(scar_test_cos_strict_f64(lc1.data(), lm1.data(), 128u) > 0.9999)) {
                                        par_ok = false;
                                    }
                                    if (mc2.chosen_token != mm2.chosen_token ||
                                        !(scar_test_cos_strict_f64(lc2.data(), lm2.data(), 128u) > 0.9999)) {
                                        edge_ok = false;
                                    }
                                }
                                if (par_ok && scar_qw4_metal_reset_state(ml1) == 0 &&
                                    scar_qw4_metal_prefill_tokens(ml1, l1_toks, 64u, 0u, lm_pre.data(), &mmp) == 0 &&
                                    mmp.delta_bytes == 0 && mmp.chosen_token == mm1.chosen_token &&
                                    scar_test_cos_strict_f64(lm1.data(), lm_pre.data(), 128u) > 0.99999) {
                                    g27_l1_2 = true;
                                }
                                g27_l1_1 = id_ok;
                                g27_l1_3 = edge_ok;
                            }
                            if (ml1)  scar_qw4_metal_close(ml1);
                            if (ml1z) scar_qw4_metal_close(ml1z);
                            if (cl1)  scar_qw4_cpu_close(cl1);
                            if (cl1z) scar_qw4_cpu_close(cl1z);
                            wavel1_ok = (g27_l1_1 && g27_l1_2 && g27_l1_3);
                        }

                        /* Wave A1 Gate 27l: Metal SCARQW4S O(1) State Snapshot 0.0-ULP + Cross-Backend (C99 <-> Metal) Portability
                         * (proves dn_state_s [nv,kd,vd] <-> [nv,vd,kd] transpose & sc_meta_buf parity) + Transactional NaN Reject */
                        bool wavea1_ok = false;
                        {
                            ScarQw4EngineConfig cfg_a1;
                            scar_qw4_default_engine_config(&cfg_a1);
                            cfg_a1.ring_len     = 16u;
                            cfg_a1.biorth_slots = 8u;
                            cfg_a1.sink_len     = 4u;

                            ScarQw4MetalEngine* ma1 = nullptr;
                            ScarQw4CpuEngine*   ca1 = nullptr;
                            if (scar_qw4_metal_open(f_mod.path, f_eng.path, f_bpe.path, f_usc.path, &cfg_a1, &ma1) == 0 &&
                                scar_qw4_cpu_open  (f_mod.path, f_eng.path, f_bpe.path, f_usc.path, &cfg_a1, &ca1) == 0) {
                                const size_t m_sz = scar_qw4_metal_state_snapshot_bytes(ma1);
                                const size_t c_sz = scar_qw4_cpu_state_snapshot_bytes(ca1);
                                bool sz_ok = (m_sz > 0u && m_sz == c_sz && (m_sz & 63u) == 0u);
                                std::vector<uint8_t> m_snap(m_sz), c_snap(c_sz);
                                uint32_t a1_toks[40];
                                for (uint32_t i = 0u; i < 40u; ++i) a1_toks[i] = (i * 13u + 5u) % 128u;

                                size_t mw = 0u, cw = 0u;
                                ScarQw4StepMetrics m_pf = {}, c_pf = {};
                                bool pre_ok = sz_ok &&
                                    scar_qw4_metal_prefill_tokens(ma1, a1_toks, 36u, SCAR_QW4_STEP_SKIP_READOUT, nullptr, &m_pf) == 0 &&
                                    scar_qw4_cpu_prefill_tokens  (ca1, a1_toks, 36u, SCAR_QW4_STEP_SKIP_READOUT, nullptr, &c_pf) == 0 &&
                                    m_pf.delta_bytes == 0 && c_pf.delta_bytes == 0 &&
                                    scar_qw4_metal_save_state_mem(ma1, m_snap.data(), m_sz, &mw) == 0 && mw == m_sz &&
                                    scar_qw4_cpu_save_state_mem  (ca1, c_snap.data(), c_sz, &cw) == 0 && cw == c_sz;

                                std::vector<float> lm_ref(128u), lc_ref(128u), lm_got(128u), lc_got(128u);
                                ScarQw4StepMetrics mm_r = {}, mc_r = {}, mm_g = {}, mc_g = {};
                                bool ref_ok = pre_ok;
                                for (uint32_t i = 36u; i < 40u && ref_ok; ++i) {
                                    if (scar_qw4_metal_step_token(ma1, a1_toks[i], lm_ref.data(), &mm_r) != 0 ||
                                        scar_qw4_cpu_step_token  (ca1, a1_toks[i], lc_ref.data(), &mc_r) != 0 ||
                                        mm_r.delta_bytes != 0 || mc_r.delta_bytes != 0) {
                                        ref_ok = false;
                                    }
                                }

                                /* 1. Metal same-backend 0.0-ULP bit-identical restore */
                                bool m_exact_ok = ref_ok &&
                                    scar_qw4_metal_reset_state(ma1) == 0 &&
                                    scar_qw4_metal_load_state_mem(ma1, m_snap.data(), m_sz, 1) == 0;
                                for (uint32_t i = 36u; i < 40u && m_exact_ok; ++i) {
                                    if (scar_qw4_metal_step_token(ma1, a1_toks[i], lm_got.data(), &mm_g) != 0) m_exact_ok = false;
                                }
                                if (m_exact_ok) {
                                    m_exact_ok = (memcmp(lm_ref.data(), lm_got.data(), 128u * sizeof(float)) == 0 &&
                                                  mm_r.chosen_token == mm_g.chosen_token && mm_r.step_idx == mm_g.step_idx);
                                }

                                /* 2. Cross-backend C99 -> Metal & Metal -> C99 portability! */
                                bool x_c2m_ok = ref_ok &&
                                    scar_qw4_metal_reset_state(ma1) == 0 &&
                                    scar_qw4_metal_load_state_mem(ma1, c_snap.data(), c_sz, 1) == 0;
                                for (uint32_t i = 36u; i < 40u && x_c2m_ok; ++i) {
                                    if (scar_qw4_metal_step_token(ma1, a1_toks[i], lm_got.data(), &mm_g) != 0) x_c2m_ok = false;
                                }
                                if (x_c2m_ok) {
                                    x_c2m_ok = (mm_g.chosen_token == mm_r.chosen_token &&
                                                scar_test_cos_strict_f64(lm_ref.data(), lm_got.data(), 128u) > 0.9999);
                                }

                                bool x_m2c_ok = ref_ok &&
                                    scar_qw4_cpu_reset_state(ca1) == 0 &&
                                    scar_qw4_cpu_load_state_mem(ca1, m_snap.data(), m_sz, 1) == 0;
                                for (uint32_t i = 36u; i < 40u && x_m2c_ok; ++i) {
                                    if (scar_qw4_cpu_step_token(ca1, a1_toks[i], lc_got.data(), &mc_g) != 0) x_m2c_ok = false;
                                }
                                if (x_m2c_ok) {
                                    x_m2c_ok = (mc_g.chosen_token == mc_r.chosen_token &&
                                                scar_test_cos_strict_f64(lc_ref.data(), lc_got.data(), 128u) > 0.9999);
                                }

                                /* 3. Transactional NaN rejection on Metal (live Metal state stays untouched!) */
                                bool tx_ok = ref_ok &&
                                    scar_qw4_metal_load_state_mem(ma1, m_snap.data(), m_sz, 1) == 0;
                                if (tx_ok) {
                                    std::vector<uint8_t> bad_m = m_snap;
                                    ScarQw4StateHeaderV1 sh_m;
                                    memcpy(&sh_m, bad_m.data(), sizeof(sh_m));
                                    ScarQw4StateLayerDescV1 ld0;
                                    memcpy(&ld0, bad_m.data() + (size_t)sh_m.layer_descs_offset, sizeof(ld0));
                                    uint32_t qnan = 0x7FC00000u;
                                    memcpy(bad_m.data() + (size_t)ld0.payload_offset, &qnan, sizeof(qnan));
                                    scar_test_qw4_reseal_state_crcs(bad_m.data(), bad_m.size());
                                    if (scar_qw4_metal_load_state_mem(ma1, bad_m.data(), bad_m.size(), 1) == 0) {
                                        tx_ok = false;
                                    } else {
                                        for (uint32_t i = 36u; i < 40u && tx_ok; ++i) {
                                            if (scar_qw4_metal_step_token(ma1, a1_toks[i], lm_got.data(), &mm_g) != 0) tx_ok = false;
                                        }
                                        if (tx_ok && memcmp(lm_ref.data(), lm_got.data(), 128u * sizeof(float)) != 0) tx_ok = false;
                                    }
                                }

                                /* 4. Metal backend vtable + ScarQw4PrefixCache hit + Wave A2 cross-backend geom/uscar_fp parity */
                                bool pc_ok = ref_ok;
                                if (pc_ok) {
                                    uint64_t m_gh = scar_qw4_metal_state_geom_hash(ma1);
                                    uint64_t c_gh = scar_qw4_cpu_state_geom_hash(ca1);
                                    uint64_t m_fp = scar_qw4_metal_uscar_fingerprint(ma1);
                                    uint64_t c_fp = scar_qw4_cpu_uscar_fingerprint(ca1);
                                    ScarQw4BackendOps mops;
                                    ScarQw4PrefixCache* mpc = scar_qw4_prefix_cache_create(2u, (uint64_t)m_sz * 2ULL);
                                    ScarQw4PrefillResult pf_a = {}, pf_b = {};
                                    if (m_gh == 0ULL || m_gh != c_gh || m_fp == 0ULL || m_fp != c_fp ||
                                        mpc == nullptr || scar_qw4_backend_init_metal(ma1, &mops) != 0 ||
                                        mops.state_geom_hash(mops.ctx) != m_gh ||
                                        mops.uscar_fingerprint(mops.ctx) != m_fp ||
                                        scar_qw4_cached_prefill(&mops, mpc, a1_toks, 28u, 16u, &pf_a) != 0 ||
                                        pf_a.cached_prefix_tokens != 0u ||
                                        scar_qw4_cached_prefill(&mops, mpc, a1_toks, 32u, 16u, &pf_b) != 0 ||
                                        pf_b.cached_prefix_tokens != 27u || pf_b.last_metrics.delta_bytes != 0) {
                                        pc_ok = false;
                                    }
                                    scar_qw4_prefix_cache_destroy(mpc);
                                }
                                wavea1_ok = (m_exact_ok && x_c2m_ok && x_m2c_ok && tx_ok && pc_ok);
                            }
                            if (ma1) scar_qw4_metal_close(ma1);
                            if (ca1) scar_qw4_cpu_close(ca1);
                        }
                        /* 27m (Wave B1): Zero-SRAM prep_tiles_blk64 0-ULP parity, hybrid 2^E fast+Law-7 fallback (subnormal FP16 scale & FP32 scale),
                         * and Budgeted MoE LRU Hit-Wave / Miss-Wave 1 GPU/CPU overlap (pool_slots=3 & pool_slots=4)! */
                        bool waveb1_ok = false;
                        {
                            /* 27m-1 & 27m-2: Direct Metal kernel tests (prep_tiles_blk64 0-ULP + hybrid 2^E block_gemm/gemv) */
                            bool b1_prep_ok = false;
                            bool b1_hyb_ok  = false;
                            id<MTLDevice> dev_b1 = MTLCreateSystemDefaultDevice();
                            id<MTLCommandQueue> q_b1 = (dev_b1 != nil) ? [dev_b1 newCommandQueue] : nil;
                            NSArray<NSString*>* req_b1 = @[
                                @"k_qw4_gemv_prep_tiles",
                                @"k_qw4_gemv_prep_tiles_blk64",
                                @"k_qw4_block_gemv",
                                @"k_qw4_block_gemm"
                            ];
                            id<MTLLibrary> lib_b1 = (dev_b1 != nil)
                                ? scar_metal_load_library_common(dev_b1, (const void*)&scar_metal_engine_load_zero_copy, "Gate27m", req_b1)
                                : nil;
                            id<MTLComputePipelineState> p_pt  = (lib_b1 != nil) ? scar_metal_make_pso_common(dev_b1, lib_b1, "k_qw4_gemv_prep_tiles", "Gate27m") : nil;
                            id<MTLComputePipelineState> p_pt64= (lib_b1 != nil) ? scar_metal_make_pso_common(dev_b1, lib_b1, "k_qw4_gemv_prep_tiles_blk64", "Gate27m") : nil;
                            id<MTLComputePipelineState> p_bgv = (lib_b1 != nil) ? scar_metal_make_pso_common(dev_b1, lib_b1, "k_qw4_block_gemv", "Gate27m") : nil;
                            id<MTLComputePipelineState> p_bgm = (lib_b1 != nil) ? scar_metal_make_pso_common(dev_b1, lib_b1, "k_qw4_block_gemm", "Gate27m") : nil;

                            if (q_b1 != nil && p_pt != nil && p_pt64 != nil && p_bgv != nil && p_bgm != nil) {
                                MTLResourceOptions shr = MTLResourceStorageModeShared;
                                /* 27m-1: Odd cols=135 (3 tiles, padded tail 135..191), empty middle tile, scar_rank=2 */
                                const uint32_t R1 = 16u, C1 = 135u, PC1 = 192u, NT1 = 3u;
                                size_t blen1 = 0u;
                                uint8_t* blob1 = scar_test_qw4_encode_mat(
                                    R1, C1, SCAR_SCI2D_CODEC_INT4_BLK64, 1, 0, 2u, 0, 0, 0u, 9101u, 0.35f, &blen1);
                                ScarBlockViewV6 bv1 = {};
                                ScarGpuBlockGemvParams gp1 = {};
                                if (blob1 != nullptr &&
                                    scar_block_view_v6_bind(blob1, blen1, 1, &bv1) == 0 &&
                                    scar_sci2d_build_block_gemv_params(&bv1, &gp1) == 0) {
                                    std::vector<float> x1(C1, 0.0f);
                                    for (uint32_t c = 0u; c < 64u; ++c) x1[c] = ((c & 1u) ? -1.0f : 1.0f) * (float)(c + 1u) * 0.125f;
                                    x1[5] = static_cast<float>(NAN);
                                    x1[7] = -static_cast<float>(INFINITY);
                                    /* Tile 1 (64..127) stays strictly all-zero -> empty sentinel -1000000! */
                                    for (uint32_t c = 128u; c < C1; ++c) x1[c] = (c == 130u) ? 1.0e-42f : 1.0e30f;

                                    id<MTLBuffer> b_blob = [dev_b1 newBufferWithBytes:blob1 length:(NSUInteger)blen1 options:shr];
                                    id<MTLBuffer> b_x    = [dev_b1 newBufferWithBytes:x1.data() length:(NSUInteger)(C1 * sizeof(float)) options:shr];
                                    id<MTLBuffer> b_dum  = [dev_b1 newBufferWithLength:64u options:shr];
                                    id<MTLBuffer> b_s64  = [dev_b1 newBufferWithBytes:scar_sci_get_default_signs64() length:64u * sizeof(float) options:shr];
                                    id<MTLBuffer> cm_a   = [dev_b1 newBufferWithLength:PC1 * sizeof(float) options:shr];
                                    id<MTLBuffer> ce_a   = [dev_b1 newBufferWithLength:PC1 * sizeof(int32_t) options:shr];
                                    id<MTLBuffer> xr_a   = [dev_b1 newBufferWithLength:PC1 * sizeof(float) options:shr];
                                    id<MTLBuffer> te_a   = [dev_b1 newBufferWithLength:NT1 * sizeof(int32_t) options:shr];
                                    id<MTLBuffer> cm_b   = [dev_b1 newBufferWithLength:PC1 * sizeof(float) options:shr];
                                    id<MTLBuffer> ce_b   = [dev_b1 newBufferWithLength:PC1 * sizeof(int32_t) options:shr];
                                    id<MTLBuffer> xr_b   = [dev_b1 newBufferWithLength:PC1 * sizeof(float) options:shr];
                                    id<MTLBuffer> te_b   = [dev_b1 newBufferWithLength:NT1 * sizeof(int32_t) options:shr];
                                    /* Pre-poison buffers to prove blk64 overwrites padded tail [135..191] with 0.0f / -1000000! */
                                    memset([xr_b contents], 0x5A, PC1 * sizeof(float));
                                    memset([cm_b contents], 0x5A, PC1 * sizeof(float));
                                    memset([ce_b contents], 0x5A, PC1 * sizeof(int32_t));
                                    memset([te_b contents], 0x5A, NT1 * sizeof(int32_t));

                                    ScarGpuQw4ElemParams ep1 = {};
                                    ep1.dim = PC1; ep1.group_dim = NT1; ep1.mode = 0u; ep1.aux1 = C1;
                                    id<MTLCommandBuffer> cb1 = [q_b1 commandBuffer];
                                    id<MTLComputeCommandEncoder> ec1 = [cb1 computeCommandEncoder];
                                    [ec1 setComputePipelineState:p_pt];
                                    [ec1 setBytes:&gp1 length:sizeof(gp1) atIndex:0];
                                    [ec1 setBuffer:b_blob offset:0 atIndex:1];
                                    [ec1 setBuffer:b_dum offset:0 atIndex:2];
                                    [ec1 setBuffer:b_dum offset:0 atIndex:3];
                                    [ec1 setBuffer:b_x offset:0 atIndex:4];
                                    [ec1 setBuffer:b_s64 offset:0 atIndex:5];
                                    [ec1 setBuffer:cm_a offset:0 atIndex:6];
                                    [ec1 setBuffer:ce_a offset:0 atIndex:7];
                                    [ec1 setBuffer:xr_a offset:0 atIndex:8];
                                    [ec1 setBuffer:te_a offset:0 atIndex:9];
                                    [ec1 setBytes:&ep1 length:sizeof(ep1) atIndex:10];
                                    [ec1 setBuffer:b_dum offset:0 atIndex:11];
                                    [ec1 setBuffer:b_dum offset:0 atIndex:12];
                                    [ec1 setBuffer:b_dum offset:0 atIndex:14];
                                    [ec1 setBuffer:b_dum offset:0 atIndex:15];
                                    [ec1 setBuffer:b_dum offset:0 atIndex:16];
                                    [ec1 dispatchThreadgroups:MTLSizeMake(NT1, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

                                    [ec1 setComputePipelineState:p_pt64];
                                    [ec1 setBuffer:cm_b offset:0 atIndex:6];
                                    [ec1 setBuffer:ce_b offset:0 atIndex:7];
                                    [ec1 setBuffer:xr_b offset:0 atIndex:8];
                                    [ec1 setBuffer:te_b offset:0 atIndex:9];
                                    [ec1 dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                                    [ec1 endEncoding];
                                    if (scar_metal_commit_and_wait_common(cb1, -1) == 0) {
                                        const int32_t* te_bp = static_cast<const int32_t*>([te_b contents]);
                                        const float*   xr_bp = static_cast<const float*>([xr_b contents]);
                                        bool tail_zero = true;
                                        for (uint32_t c = C1; c < PC1; ++c) {
                                            if (xr_bp[c] != 0.0f) { tail_zero = false; break; }
                                        }
                                        b1_prep_ok = (tail_zero &&
                                                      te_bp[1] == -1000000 &&
                                                      memcmp([xr_a contents], [xr_b contents], PC1 * sizeof(float)) == 0 &&
                                                      memcmp([te_a contents], [te_b contents], NT1 * sizeof(int32_t)) == 0 &&
                                                      memcmp([cm_a contents], [cm_b contents], PC1 * sizeof(float)) == 0 &&
                                                      memcmp([ce_a contents], [ce_b contents], PC1 * sizeof(int32_t)) == 0);
                                    }
                                }
                                free(blob1);

                                /* 27m-2: Hybrid fast_2e vs Law-7 extremes on BOTH FP16 scales (incl. injected 0x0001 subnormal!) & FP32 scales */
                                b1_hyb_ok = true;
                                for (uint32_t smode = 0u; b1_hyb_ok && smode < 2u; ++smode) {
                                    const uint32_t R2 = 16u, C2 = 192u, NT2 = 3u, B8 = SCAR_QW4_GEMM_TM;
                                    size_t blen2 = 0u;
                                    uint8_t* blob2 = scar_test_qw4_encode_mat(
                                        R2, C2, SCAR_SCI2D_CODEC_INT4_BLK64, (smode == 0u) ? 1 : 0, 0,
                                        0u, 0, 0, 0u, 9201u + smode, 0.35f, &blen2);
                                    ScarBlockViewV6 bv2 = {};
                                    ScarGpuBlockGemvParams gp2 = {};
                                    if (blob2 == nullptr) {
                                        b1_hyb_ok = false; break;
                                    }
                                    if (smode == 0u) {
                                        /* Inject FP16 subnormal scale 0x0001 into row 0 block 1, AND set row 1 block 1 to 2^-14 (0x0400)
                                         * with blocks 0/2 zeroed, cols {0,64,65,80} Ruiz cm=1.0/ce2=0, and only cols 65 (sub4=0) & 80 (sub4=1)
                                         * active (+1) so tok 5 drives exact span=64 & unguarded residual 2^-134 < 2^-126 (AGX FTZ cancel test)! */
                                        ScarBlockViewV6 tmp_bv = {};
                                        ScarGpuBlockGemvParams tmp_gp = {};
                                        if (scar_block_view_v6_bind(blob2, blen2, 0, &tmp_bv) == 0 &&
                                            scar_sci2d_build_block_gemv_params(&tmp_bv, &tmp_gp) == 0) {
                                            const uint16_t sub_sc  = 0x0001u;
                                            const uint16_t zero_sc = 0x0000u;
                                            const uint16_t min_sc  = 0x0400u; /* 2^-14 normal FP16 floor */
                                            const uint16_t one_h   = SCAR_FP16_ONE_BITS;
                                            const int16_t  zero_e  = 0;
                                            const size_t sc_off  = (size_t)tmp_gp.scales_offset;
                                            const size_t cm_base = (size_t)tmp_gp.deq_offset + (size_t)R2 * 4u;
                                            const size_t ce_base = cm_base + (size_t)C2 * 2u;
                                            const uint32_t norm_cols[4] = { 0u, 64u, 65u, 80u };
                                            for (uint32_t ci = 0u; ci < 4u; ++ci) {
                                                const uint32_t nc = norm_cols[ci];
                                                memcpy(blob2 + cm_base + (size_t)nc * 2u, &one_h,  sizeof(one_h));
                                                memcpy(blob2 + ce_base + (size_t)nc * 2u, &zero_e, sizeof(zero_e));
                                            }
                                            memcpy(blob2 + sc_off + 1u * sizeof(uint16_t), &sub_sc, sizeof(sub_sc));
                                            memcpy(blob2 + sc_off + (1u * NT2 + 0u) * sizeof(uint16_t), &zero_sc, sizeof(zero_sc));
                                            memcpy(blob2 + sc_off + (1u * NT2 + 1u) * sizeof(uint16_t), &min_sc,  sizeof(min_sc));
                                            memcpy(blob2 + sc_off + (1u * NT2 + 2u) * sizeof(uint16_t), &zero_sc, sizeof(zero_sc));
                                            uint8_t* r1b1 = blob2 + (size_t)tmp_gp.codes_offset + (size_t)(1u * NT2 + 1u) * 32u;
                                            memset(r1b1, 0, 32u);
                                            r1b1[0] = 0x10u; /* col 65 (sub4=0): +1 */
                                            r1b1[8] = 0x01u; /* col 80 (sub4=1): +1 */
                                        }
                                    }
                                    if (scar_block_view_v6_bind(blob2, blen2, 0, &bv2) != 0 ||
                                        scar_sci2d_build_block_gemv_params(&bv2, &gp2) != 0) {
                                        free(blob2); b1_hyb_ok = false; break;
                                    }
                                    std::vector<float> X8(B8 * C2, 0.0f);
                                    for (uint32_t c = 0u; c < C2; ++c) {
                                        X8[0u * C2 + c] = ((c & 1u) ? -1.0f : 1.0f) * (0.25f + (float)(c % 17u) * 0.1f); /* tok 0: normal fast */
                                        X8[2u * C2 + c] = ((c & 1u) ? 1.0f : -1.0f) * 1.0e-42f; /* tok 2: subnormal */
                                        X8[3u * C2 + c] = 1.0e35f; /* tok 3: huge + NaN */
                                        X8[6u * C2 + c] = -((float)(c % 13u) + 1.0f) * 0.5f; /* tok 6: negative normal */
                                        X8[7u * C2 + c] = ((c & 1u) ? 1.0f : -1.0f) * 1.0e30f; /* tok 7: huge alternating */
                                    }
                                    X8[1u * C2 + 0u]   = 1.0e35f;
                                    X8[1u * C2 + 128u] = 1.0e-25f; /* tok 1: 60-decade cross-tile contrast -> slow fallback */
                                    X8[3u * C2 + 3u]   = static_cast<float>(NAN);
                                    X8[3u * C2 + 9u]   = static_cast<float>(INFINITY);
                                    /* tok 4: all-zero */
                                    /* tok 5: exact span=64 (fast_ok=true) + 20-bit cross-lane cancellation -> unguarded residual 2^-134 < 2^-126! */
                                    X8[5u * C2 + 0u]  = ldexpf(1.0f, 64);
                                    X8[5u * C2 + 64u] = 1.0f;
                                    X8[5u * C2 + 65u] = ldexpf(1.0f, -35);
                                    X8[5u * C2 + 80u] = -ldexpf(1.0f - ldexpf(1.0f, -20), -35);

                                    id<MTLBuffer> b_blob = [dev_b1 newBufferWithBytes:blob2 length:(NSUInteger)blen2 options:shr];
                                    id<MTLBuffer> b_x8   = [dev_b1 newBufferWithBytes:X8.data() length:(NSUInteger)(X8.size() * sizeof(float)) options:shr];
                                    id<MTLBuffer> b_y8   = [dev_b1 newBufferWithLength:(NSUInteger)(B8 * R2 * sizeof(float)) options:shr];
                                    id<MTLBuffer> b_y0   = [dev_b1 newBufferWithLength:(NSUInteger)(R2 * sizeof(float)) options:shr];
                                    id<MTLBuffer> b_dum  = [dev_b1 newBufferWithLength:64u options:shr];
                                    id<MTLBuffer> b_s64  = [dev_b1 newBufferWithBytes:scar_sci_get_default_signs64() length:64u * sizeof(float) options:shr];
                                    id<MTLBuffer> b_e8   = [dev_b1 newBufferWithBytes:scar_get_canonical_e8_lut() length:256u * 8u * sizeof(float) options:shr];
                                    id<MTLBuffer> b_d4   = [dev_b1 newBufferWithBytes:scar_sci_get_default_d4_lut() length:256u * 4u * sizeof(float) options:shr];
                                    id<MTLBuffer> b_cm   = [dev_b1 newBufferWithLength:B8 * C2 * sizeof(float) options:shr];
                                    id<MTLBuffer> b_ce   = [dev_b1 newBufferWithLength:B8 * C2 * sizeof(int32_t) options:shr];
                                    id<MTLBuffer> b_xr   = [dev_b1 newBufferWithLength:B8 * C2 * sizeof(float) options:shr];
                                    id<MTLBuffer> b_te   = [dev_b1 newBufferWithLength:B8 * NT2 * sizeof(int32_t) options:shr];
                                    id<MTLBuffer> b_zs   = [dev_b1 newBufferWithLength:B8 * 64u * sizeof(float) options:shr];
                                    id<MTLBuffer> b_ze   = [dev_b1 newBufferWithLength:B8 * 64u * sizeof(int32_t) options:shr];

                                    ScarGpuQw4ElemParams ep2 = {};
                                    ep2.dim = C2; ep2.group_dim = NT2; ep2.mode = 0u; ep2.aux0 = B8; ep2.aux1 = C2;
                                    id<MTLCommandBuffer> cb2 = [q_b1 commandBuffer];
                                    id<MTLComputeCommandEncoder> ec2 = [cb2 computeCommandEncoder];
                                    [ec2 setComputePipelineState:p_pt64];
                                    [ec2 setBytes:&gp2 length:sizeof(gp2) atIndex:0];
                                    [ec2 setBuffer:b_blob offset:0 atIndex:1];
                                    [ec2 setBuffer:b_dum offset:0 atIndex:2];
                                    [ec2 setBuffer:b_dum offset:0 atIndex:3];
                                    [ec2 setBuffer:b_x8 offset:0 atIndex:4];
                                    [ec2 setBuffer:b_s64 offset:0 atIndex:5];
                                    [ec2 setBuffer:b_cm offset:0 atIndex:6];
                                    [ec2 setBuffer:b_ce offset:0 atIndex:7];
                                    [ec2 setBuffer:b_xr offset:0 atIndex:8];
                                    [ec2 setBuffer:b_te offset:0 atIndex:9];
                                    [ec2 setBytes:&ep2 length:sizeof(ep2) atIndex:10];
                                    [ec2 setBuffer:b_dum offset:0 atIndex:11];
                                    [ec2 setBuffer:b_dum offset:0 atIndex:12];
                                    [ec2 setBuffer:b_dum offset:0 atIndex:14];
                                    [ec2 setBuffer:b_dum offset:0 atIndex:15];
                                    [ec2 setBuffer:b_dum offset:0 atIndex:16];
                                    [ec2 dispatchThreadgroups:MTLSizeMake(1, B8, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                                    ep2.aux1 = R2;
                                    [ec2 setComputePipelineState:p_bgm];
                                    [ec2 setBytes:&gp2 length:sizeof(gp2) atIndex:0];
                                    [ec2 setBuffer:b_blob offset:0 atIndex:1];
                                    [ec2 setBuffer:b_dum offset:0 atIndex:2];
                                    [ec2 setBuffer:b_dum offset:0 atIndex:3];
                                    [ec2 setBuffer:b_cm offset:0 atIndex:4];
                                    [ec2 setBuffer:b_ce offset:0 atIndex:5];
                                    [ec2 setBuffer:b_xr offset:0 atIndex:6];
                                    [ec2 setBuffer:b_te offset:0 atIndex:7];
                                    [ec2 setBuffer:b_zs offset:0 atIndex:8];
                                    [ec2 setBuffer:b_ze offset:0 atIndex:9];
                                    [ec2 setBuffer:b_e8 offset:0 atIndex:10];
                                    [ec2 setBuffer:b_d4 offset:0 atIndex:11];
                                    [ec2 setBuffer:b_y8 offset:0 atIndex:12];
                                    [ec2 setBytes:&ep2 length:sizeof(ep2) atIndex:13];
                                    [ec2 setBuffer:b_dum offset:0 atIndex:14];
                                    [ec2 setBuffer:b_dum offset:0 atIndex:15];
                                    [ec2 setBuffer:b_dum offset:0 atIndex:16];
                                    [ec2 setBuffer:b_dum offset:0 atIndex:17];
                                    [ec2 setBuffer:b_dum offset:0 atIndex:18];
                                    [ec2 dispatchThreadgroups:MTLSizeMake((R2 + SCAR_QW4_GEMM_ROWS_PER_TG - 1u) / SCAR_QW4_GEMM_ROWS_PER_TG, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                                    /* Also verify k_qw4_block_gemv on tok 0 (8 rows/TG)! */
                                    [ec2 setComputePipelineState:p_bgv];
                                    [ec2 setBuffer:b_y0 offset:0 atIndex:12];
                                    [ec2 dispatchThreadgroups:MTLSizeMake((R2 + SCAR_QW4_GEMV_ROWS_PER_TG - 1u) / SCAR_QW4_GEMV_ROWS_PER_TG, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                                    [ec2 endEncoding];

                                    if (scar_metal_commit_and_wait_common(cb2, -1) != 0) {
                                        b1_hyb_ok = false;
                                    } else {
                                        const float* ym8 = static_cast<const float*>([b_y8 contents]);
                                        const float* ym0 = static_cast<const float*>([b_y0 contents]);
                                        std::vector<float> yc(R2);
                                        for (uint32_t t = 0u; b1_hyb_ok && t < B8; ++t) {
                                            if (scar_qw4_cpu_block_gemv_f32(&bv2, X8.data() + t * C2, yc.data()) != 0) {
                                                b1_hyb_ok = false; break;
                                            }
                                            double e2 = 0.0, r2 = 0.0;
                                            for (uint32_t r = 0u; r < R2; ++r) {
                                                float mv = ym8[t * R2 + r];
                                                if (!scar_isfinite_f32(mv)) { b1_hyb_ok = false; break; }
                                                double d = (double)mv - (double)yc[r];
                                                e2 += d * d; r2 += (double)yc[r] * (double)yc[r];
                                            }
                                            if (t == 4u) {
                                                if (e2 != 0.0) b1_hyb_ok = false;
                                            } else {
                                                double rel = (r2 > 0.0) ? sqrt(e2 / r2) : sqrt(e2);
                                                if (!(r2 > 0.0) || !(rel < 1.0e-4)) b1_hyb_ok = false;
                                                /* Explicit non-zero FTZ-immunity check on row 1 of tok 5 (64-bit span + 20-bit cancel -> unguarded 2^-134 < 2^-126!) */
                                                if (smode == 0u && t == 5u) {
                                                    const float r1_got = ym8[t * R2 + 1u];
                                                    const float r1_ref = yc[1];
                                                    if (r1_ref == 0.0f || r1_got == 0.0f ||
                                                        !(fabs((double)r1_got - (double)r1_ref) <= 1.0e-4 * fabs((double)r1_ref))) {
                                                        b1_hyb_ok = false;
                                                    }
                                                }
                                            }
                                        }
                                        if (b1_hyb_ok && memcmp(ym0, ym8, R2 * sizeof(float)) != 0) {
                                            b1_hyb_ok = false;
                                        }
                                    }
                                    free(blob2);
                                }
                            }

                            /* 27m-3: Budgeted MoE LRU Hit-Wave / Miss-Wave 1 GPU/CPU Overlap (pool_slots=3 & pool_slots=4, E=4, K=2) */
                            bool b1_ovl_ok = true;
                            {
                                ScopedTempFile f_ovl("g27m_ovl", ".qw4.scar");
                                if (scar_test_qw4_build_full_fixture_custom(
                                        f_ovl.path, nullptr, nullptr, nullptr, nullptr, 0, 64u, 2u, 2) == 0) {
                                    const char* slot_cfgs[2] = { "3", "4" };
                                    for (uint32_t si = 0u; b1_ovl_ok && si < 2u; ++si) {
                                        ScarQw4EngineConfig cfg_ov = cfg27;
                                        cfg_ov.ring_len    = 6u;
                                        cfg_ov.surp_thresh = 0.0f;
                                        setenv("SCAR_METAL_MOE_LRU_BUDGET_MB", "1", 1);
                                        setenv("SCAR_METAL_MOE_LRU_MAX_SLOTS", slot_cfgs[si], 1);
                                        setenv("SCAR_METAL_MOE_SLAB_STREAM", "0", 1); /* Wave 2H-1: isolate LRU Hit/Miss overlap at p_cnt=133 >= 128 */
                                        ScarQw4CpuEngine*   co = nullptr;
                                        ScarQw4MetalEngine* mo = nullptr;
                                        int rc_co = scar_qw4_cpu_open(f_ovl.path, nullptr, nullptr, nullptr, &cfg_ov, &co);
                                        int rc_mo = scar_qw4_metal_open(f_ovl.path, nullptr, nullptr, nullptr, &cfg_ov, &mo);
                                        unsetenv("SCAR_METAL_MOE_LRU_BUDGET_MB");
                                        unsetenv("SCAR_METAL_MOE_LRU_MAX_SLOTS");
                                        unsetenv("SCAR_METAL_MOE_SLAB_STREAM");
                                        if (rc_co == 0 && rc_mo == 0 && co != nullptr && mo != nullptr) {
                                            /* Warm 2 experts first, then run a 69-token multi-chunk prefill triggering Hit-Wave + Overlapped Miss-Wave 1 (+ Wave 2 for slots=3)! */
                                            const uint32_t warm_toks[2] = { 3u, 17u };
                                            const uint32_t p_cnt = SCAR_QW4_PREFILL_MAX_BATCH + 5u;
                                            std::vector<uint32_t> ptoks(p_cnt);
                                            for (uint32_t k = 0u; k < p_cnt; ++k) ptoks[k] = (uint32_t)((k * 19u + 7u) % 128u);
                                            std::vector<float> lc_o(128u), lm_o(128u);
                                            ScarQw4StepMetrics mco = {}, mmo = {};
                                            for (uint32_t k = 0u; b1_ovl_ok && k < 2u; ++k) {
                                                if (scar_qw4_cpu_step_token_ex(co, warm_toks[k], SCAR_QW4_STEP_SKIP_READOUT, nullptr, &mco) != 0 ||
                                                    scar_qw4_metal_step_token_ex(mo, warm_toks[k], SCAR_QW4_STEP_SKIP_READOUT, nullptr, &mmo) != 0) {
                                                    b1_ovl_ok = false;
                                                }
                                            }
                                            ScarQw4MetalLruStats st_pre = {};
                                            if (b1_ovl_ok && scar_qw4_metal_get_lru_stats(mo, &st_pre) != 0) b1_ovl_ok = false;
                                            for (uint32_t k = 0u; b1_ovl_ok && k < p_cnt; ++k) {
                                                const uint32_t fl = (k + 1u < p_cnt) ? SCAR_QW4_STEP_SKIP_READOUT : 0u;
                                                if (scar_qw4_cpu_step_token_ex(co, ptoks[k], fl, (fl == 0u) ? lc_o.data() : nullptr, &mco) != 0) b1_ovl_ok = false;
                                            }
                                            if (b1_ovl_ok) {
                                                ScarQw4MetalLruStats st_ov = {};
                                                const uint32_t exp_slots = (si == 0u) ? 3u : 4u;
                                                if (scar_qw4_metal_prefill_tokens(mo, ptoks.data(), p_cnt, 0u, lm_o.data(), &mmo) != 0 ||
                                                    mmo.delta_bytes != 0 || mmo.chosen_token != mco.chosen_token ||
                                                    mmo.step_idx != 2u + p_cnt - 1u ||
                                                    scar_qw4_metal_get_lru_stats(mo, &st_ov) != 0 ||
                                                    st_ov.enabled != 1u || st_ov.pool_slots != exp_slots ||
                                                    st_ov.cache_hits <= st_pre.cache_hits ||
                                                    st_ov.cache_misses <= st_pre.cache_misses ||
                                                    !(scar_test_cos_strict_f64(lc_o.data(), lm_o.data(), 128u) > 0.9999)) {
                                                    b1_ovl_ok = false;
                                                }
                                            }
                                            /* 4 post-overlap decode steps */
                                            uint32_t nt = mco.chosen_token;
                                            for (uint32_t d = 0u; b1_ovl_ok && d < 4u; ++d) {
                                                if (nt >= 128u) nt = (d + 9u) % 128u;
                                                if (scar_qw4_cpu_step_token(co, nt, lc_o.data(), &mco) != 0 ||
                                                    scar_qw4_metal_step_token(mo, nt, lm_o.data(), &mmo) != 0 ||
                                                    mmo.delta_bytes != 0 || mmo.chosen_token != mco.chosen_token ||
                                                    !(scar_test_cos_strict_f64(lc_o.data(), lm_o.data(), 128u) > 0.9999)) {
                                                    b1_ovl_ok = false;
                                                }
                                                nt = mco.chosen_token;
                                            }
                                        } else {
                                            b1_ovl_ok = false;
                                        }
                                        if (mo) scar_qw4_metal_close(mo);
                                        if (co) scar_qw4_cpu_close(co);
                                    }
                                } else {
                                    b1_ovl_ok = false;
                                }
                            }
                            waveb1_ok = (b1_prep_ok && b1_hyb_ok && b1_ovl_ok);
                            if (!waveb1_ok) {
                                fprintf(stderr, "  [Gate 27m Wave B1 detail] prep=%d hyb=%d ovl=%d\n",
                                        b1_prep_ok?1:0, b1_hyb_ok?1:0, b1_ovl_ok?1:0);
                            }
                        }

                        /* Gate 27n (Wave B2): SIMD-shuffle FWHT-64/512/1024 + 8-row/TG block_gemv (odd rows + INT4_SCAR rblk boundary + Law-7)
                         * + 8-row/TG raw_f16_gemv (vec4 normal/adversarial + odd-col scalar) + mixed-token raw_f16_gemm
                         * + Budgeted MoE LRU S3-FIFO steady-state S->M promotion + Split-Blob parallel pread + Decode Hit/Miss overlap + B=128+5! */
                        bool waveb2_ok = false;
                        {
                            bool b2_fwht_gemv_ok = true;
                            bool b2_raw_f16_ok   = true;
                            bool b2_lru_b128_ok  = true;

                            /* 27n-1: k_qw4_gemv_prep_tiles SIMD-shuffle FWHT (64/512/1024) + k_qw4_block_gemv 8 rows/TG on odd rows + INT4_SCAR + COL_SPIKE_FP16 */
                            {
                                struct B2Case { uint32_t R; uint32_t C; uint32_t codec; int fwht_wide; uint32_t rank; uint32_t spikes; };
                                const B2Case cases[3] = {
                                    { 131u, 1024u, SCAR_SCI2D_CODEC_INT4_BLK64, 1, 8u, 4u }, /* odd rows > 128 crossing rblk=0/1/2 + FWHT-1024 + INT4_SCAR + spikes */
                                    {  67u,  512u, SCAR_SCI2D_CODEC_INT4_BLK64, 1, 4u, 2u }, /* odd rows crossing rblk=0/1 + FWHT-512 + INT4_SCAR */
                                    {  67u,  128u, SCAR_SCI2D_CODEC_GOSSET_E8,  0, 0u, 0u }  /* odd rows + standard FWHT-64 E8 */
                                };
                                for (int ci = 0; ci < 3 && b2_fwht_gemv_ok; ++ci) {
                                    const uint32_t Rc = cases[ci].R;
                                    const uint32_t Cc = cases[ci].C;
                                    size_t blob_c_len = 0u;
                                    uint8_t* blob_c = scar_test_qw4_encode_mat(
                                        Rc, Cc, cases[ci].codec, 1, 0, cases[ci].rank,
                                        (cases[ci].rank > 0u) ? 1 : 0, cases[ci].fwht_wide,
                                        cases[ci].spikes, 9301u + (uint32_t)ci, 0.35f, &blob_c_len);
                                    ScarBlockViewV6 bv_c = {};
                                    if (blob_c == nullptr ||
                                        scar_block_view_v6_bind(blob_c, blob_c_len, 1, &bv_c) != 0) {
                                        b2_fwht_gemv_ok = false;
                                    } else {
                                        for (int xm = 0; xm < 2 && b2_fwht_gemv_ok; ++xm) {
                                            std::vector<float> xv(Cc, 0.0f);
                                            for (uint32_t c = 0u; c < Cc; ++c) {
                                                if (xm == 0) {
                                                    xv[c] = 0.25f * cosf(0.13f * (float)(c + 1u));
                                                } else {
                                                    /* Law-7 adversarial: 1e30, 1e-30, subnormal 1e-42, exact 0 */
                                                    if (c == 0u) xv[c] = 1.0e30f;
                                                    else if (c == 1u) xv[c] = -1.0e30f;
                                                    else if (c == 7u) xv[c] = 1.0e-30f;
                                                    else if (c == 13u) xv[c] = 1.0e-42f;
                                                    else if ((c & 3u) == 0u) xv[c] = 0.0f;
                                                    else xv[c] = 1.0e28f * sinf(0.21f * (float)c);
                                                }
                                            }
                                            std::vector<float> y_cpu(Rc, 0.0f), y_mtl(Rc, 0.0f);
                                            if (scar_qw4_cpu_block_gemv_f32(&bv_c, xv.data(), y_cpu.data()) != 0 ||
                                                scar_qw4_metal_block_gemv_f32(&bv_c, xv.data(), y_mtl.data()) != 0) {
                                                b2_fwht_gemv_ok = false;
                                            } else {
                                                double e2 = 0.0, r2 = 0.0;
                                                for (uint32_t r = 0u; r < Rc; ++r) {
                                                    if (!scar_isfinite_f32(y_mtl[r])) { b2_fwht_gemv_ok = false; break; }
                                                    double d = (double)y_mtl[r] - (double)y_cpu[r];
                                                    e2 += d * d; r2 += (double)y_cpu[r] * (double)y_cpu[r];
                                                }
                                                double rel = (r2 > 0.0) ? sqrt(e2 / r2) : sqrt(e2);
                                                if (!(rel < 1.0e-4)) b2_fwht_gemv_ok = false;
                                            }
                                        }
                                    }
                                    free(blob_c);
                                }
                            }

                            /* 27n-2: k_qw4_raw_f16_gemv (8 rows/TG: normal vec4, adversarial vec4, odd-col scalar !use_vec4)
                             *      + k_qw4_raw_f16_gemm (4 rows/TG: all-normal fast path AND mixed normal+adversarial x_norm_mask!) */
                            {
                                id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
                                NSArray<NSString*>* req_b2 = @[ @"k_qw4_raw_f16_gemv", @"k_qw4_raw_f16_gemm" ];
                                id<MTLLibrary> lib = (dev != nil)
                                    ? scar_metal_load_library_common(dev, (const void*)&scar_metal_engine_load_zero_copy, "Gate27n", req_b2)
                                    : nil;
                                id<MTLComputePipelineState> p_rgv = (lib != nil) ? scar_metal_make_pso_common(dev, lib, "k_qw4_raw_f16_gemv", "Gate27n") : nil;
                                id<MTLComputePipelineState> p_rgm = (lib != nil) ? scar_metal_make_pso_common(dev, lib, "k_qw4_raw_f16_gemm", "Gate27n") : nil;
                                id<MTLCommandQueue> q = (dev != nil) ? [dev newCommandQueue] : nil;
                                if (!dev || !lib || !p_rgv || !p_rgm || !q) {
                                    b2_raw_f16_ok = false;
                                } else {
                                    const uint32_t R_odd = 11u; /* exercises 8-row TG 0 (r=0..7) + ragged TG 1 (r=8..10, odd tail r=10!) */
                                    const uint32_t C_v4  = 256u;
                                    const uint32_t B_mix = 8u;
                                    std::vector<uint16_t> W16((size_t)R_odd * (size_t)C_v4, 0u);
                                    for (uint32_t r = 0u; r < R_odd; ++r) {
                                        for (uint32_t c = 0u; c < C_v4; ++c) {
                                            float v = (c == 3u) ? 0.0f : (0.15f * sinf(0.29f * (float)(r + 1u) + 0.07f * (float)(c + 1u)));
                                            W16[(size_t)r * (size_t)C_v4 + (size_t)c] = scar_f32_to_f16_bits(v);
                                        }
                                    }
                                    /* Pass 0: all normal tokens (exercises fast x_norm_mask == full_mask); Pass 1: mixed normal + adversarial (t=2 0*1e35, t=5 1e-35) */
                                    for (int pass = 0; pass < 2 && b2_raw_f16_ok; ++pass) {
                                        std::vector<float> Xm((size_t)B_mix * (size_t)C_v4, 0.0f);
                                        for (uint32_t t = 0u; t < B_mix; ++t) {
                                            for (uint32_t c = 0u; c < C_v4; ++c) {
                                                float x = 0.3f * cosf(0.11f * (float)(t + 1u) + 0.05f * (float)(c + 1u));
                                                if (pass == 1 && t == 2u && c == 3u) x = 1.0e35f; /* weight is exact 0.0 -> 0*1e35 immunity! */
                                                if (pass == 1 && t == 5u) x = 1.0e-35f * ((c & 1u) ? 1.0f : -0.5f);
                                                Xm[(size_t)t * (size_t)C_v4 + (size_t)c] = x;
                                            }
                                        }
                                        MTLResourceOptions shr = MTLResourceStorageModeShared;
                                        id<MTLBuffer> bw = [dev newBufferWithBytes:W16.data() length:W16.size() * sizeof(uint16_t) options:shr];
                                        id<MTLBuffer> bx = [dev newBufferWithBytes:Xm.data() length:Xm.size() * sizeof(float) options:shr];
                                        id<MTLBuffer> bym = [dev newBufferWithLength:(size_t)B_mix * (size_t)R_odd * sizeof(float) options:shr];
                                        id<MTLBuffer> byv = [dev newBufferWithLength:(size_t)R_odd * sizeof(float) options:shr];
                                        id<MTLCommandBuffer> cb = [q commandBuffer];
                                        id<MTLComputeCommandEncoder> ec = [cb computeCommandEncoder];
                                        ScarGpuQw4ElemParams epm = {};
                                        epm.dim = R_odd; epm.group_dim = C_v4; epm.num_groups = B_mix;
                                        epm.mode = 0u; epm.aux0 = 2u; epm.aux1 = R_odd; epm.alpha = 1.0f;
                                        [ec setComputePipelineState:p_rgm];
                                        [ec setBuffer:bw offset:0 atIndex:0];
                                        [ec setBuffer:bx offset:0 atIndex:1];
                                        [ec setBuffer:bym offset:0 atIndex:2];
                                        [ec setBytes:&epm length:sizeof(epm) atIndex:3];
                                        [ec dispatchThreadgroups:MTLSizeMake((R_odd + SCAR_QW4_GEMM_ROWS_PER_TG - 1u) / SCAR_QW4_GEMM_ROWS_PER_TG, 1, 1)
                                            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                                        /* Also verify k_qw4_raw_f16_gemv (8 rows/TG) on token t = (pass == 0 ? 0 : 2) */
                                        const uint32_t vt = (pass == 0) ? 0u : 2u;
                                        ScarGpuQw4ElemParams epv = {};
                                        epv.dim = R_odd; epv.group_dim = C_v4; epv.mode = 0u; epv.aux0 = 0u; epv.aux1 = 1u; epv.alpha = 1.0f;
                                        [ec setComputePipelineState:p_rgv];
                                        [ec setBuffer:bw offset:0 atIndex:0];
                                        [ec setBuffer:bx offset:(NSUInteger)((size_t)vt * (size_t)C_v4 * sizeof(float)) atIndex:1];
                                        [ec setBuffer:byv offset:0 atIndex:2];
                                        [ec setBytes:&epv length:sizeof(epv) atIndex:3];
                                        [ec dispatchThreadgroups:MTLSizeMake((R_odd + SCAR_QW4_GEMV_ROWS_PER_TG - 1u) / SCAR_QW4_GEMV_ROWS_PER_TG, 1, 1)
                                            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                                        [ec endEncoding];
                                        if (scar_metal_commit_and_wait_common(cb, -1) != 0) {
                                            b2_raw_f16_ok = false;
                                        } else {
                                            const float* ym = static_cast<const float*>([bym contents]);
                                            const float* yv = static_cast<const float*>([byv contents]);
                                            for (uint32_t t = 0u; b2_raw_f16_ok && t < B_mix; ++t) {
                                                for (uint32_t r = 0u; r < R_odd; ++r) {
                                                    double ref = 0.0;
                                                    for (uint32_t c = 0u; c < C_v4; ++c) {
                                                        double wv = (double)scar_core_f16_bits_to_f32((uint32_t)W16[(size_t)r * (size_t)C_v4 + (size_t)c]);
                                                        double xv = (double)Xm[(size_t)t * (size_t)C_v4 + (size_t)c];
                                                        if (wv != 0.0) ref += wv * xv;
                                                    }
                                                    float gm = ym[(size_t)t * (size_t)R_odd + (size_t)r];
                                                    if (!scar_isfinite_f32(gm) ||
                                                        !(fabs((double)gm - ref) <= 1.0e-4 * fmax(fabs(ref), 1.0e-34))) {
                                                        b2_raw_f16_ok = false; break;
                                                    }
                                                    if (t == vt) {
                                                        float gv = yv[r];
                                                        if (!scar_isfinite_f32(gv) ||
                                                            !(fabs((double)gv - ref) <= 1.0e-4 * fmax(fabs(ref), 1.0e-34))) {
                                                            b2_raw_f16_ok = false; break;
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                    }
                                    /* Odd cols=5 (!use_vec4 scalar path) on R_odd=11 verifying ALL odd r1 rows! */
                                    if (b2_raw_f16_ok) {
                                        const uint32_t C_odd = 5u;
                                        std::vector<uint16_t> Wo((size_t)R_odd * (size_t)C_odd);
                                        std::vector<float>    Xo(C_odd);
                                        for (uint32_t c = 0u; c < C_odd; ++c) Xo[c] = 0.4f * (float)(c + 1u) - 0.7f;
                                        for (uint32_t r = 0u; r < R_odd; ++r) {
                                            for (uint32_t c = 0u; c < C_odd; ++c) {
                                                Wo[(size_t)r * (size_t)C_odd + (size_t)c] = scar_f32_to_f16_bits(0.25f * (float)((r + 1u) * (c + 2u)) - 1.0f);
                                            }
                                        }
                                        MTLResourceOptions shr = MTLResourceStorageModeShared;
                                        id<MTLBuffer> bwo = [dev newBufferWithBytes:Wo.data() length:Wo.size() * sizeof(uint16_t) options:shr];
                                        id<MTLBuffer> bxo = [dev newBufferWithBytes:Xo.data() length:Xo.size() * sizeof(float) options:shr];
                                        id<MTLBuffer> byo = [dev newBufferWithLength:(size_t)R_odd * sizeof(float) options:shr];
                                        id<MTLCommandBuffer> cb = [q commandBuffer];
                                        id<MTLComputeCommandEncoder> ec = [cb computeCommandEncoder];
                                        ScarGpuQw4ElemParams epo = {};
                                        epo.dim = R_odd; epo.group_dim = C_odd; epo.mode = 0u; epo.aux0 = 0u; epo.aux1 = 0u; epo.alpha = 1.0f;
                                        [ec setComputePipelineState:p_rgv];
                                        [ec setBuffer:bwo offset:0 atIndex:0];
                                        [ec setBuffer:bxo offset:0 atIndex:1];
                                        [ec setBuffer:byo offset:0 atIndex:2];
                                        [ec setBytes:&epo length:sizeof(epo) atIndex:3];
                                        [ec dispatchThreadgroups:MTLSizeMake((R_odd + SCAR_QW4_GEMV_ROWS_PER_TG - 1u) / SCAR_QW4_GEMV_ROWS_PER_TG, 1, 1)
                                            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                                        [ec endEncoding];
                                        if (scar_metal_commit_and_wait_common(cb, -1) != 0) {
                                            b2_raw_f16_ok = false;
                                        } else {
                                            const float* yo = static_cast<const float*>([byo contents]);
                                            for (uint32_t r = 0u; r < R_odd; ++r) {
                                                double ref = 0.0;
                                                for (uint32_t c = 0u; c < C_odd; ++c) {
                                                    ref += (double)scar_core_f16_bits_to_f32((uint32_t)Wo[(size_t)r * (size_t)C_odd + (size_t)c]) * (double)Xo[c];
                                                }
                                                if (!scar_isfinite_f32(yo[r]) || !(fabs((double)yo[r] - ref) <= 1.0e-4 * fmax(fabs(ref), 1.0))) {
                                                    b2_raw_f16_ok = false; break;
                                                }
                                            }
                                        }
                                    }
                                }
                            }

                            /* 27n-3: S3-FIFO steady-state S->M promotion (pool_slots=4: s_cap=1, m_cap=3, g_cap=8 & pool_slots=6) +
                             * real non-contiguous Split-Blob parallel pread (contiguous==false, kind==1u/2u, single-miss & multi-miss) +
                             * Decode Hit/Miss overlap (16 steps) with 0.0-ULP memcmp==0 vs Full Zero-Copy + decode-phase hits/misses/evictions delta +
                             * B=128+5 multi-chunk prefill + adversarial OOB aux_meta perm check on k_qw4_elem_op mode==3u! */
                            {
                                ScopedTempFile f_b2("g27n_b2", ".qw4.scar");
                                const uint32_t slot_caps[2] = { 4u, 6u };
                                if (scar_test_qw4_build_full_fixture_custom(
                                        f_b2.path, nullptr, nullptr, nullptr, nullptr,
                                        SCAR_TEST_QW4_FIX_SPLIT_MOE_BLOB, 64u, 2u, 2) == 0) {
                                    /* Full Zero-Copy Metal reference on identical Split-Blob fixture (for 0.0-ULP bit-exact memcmp==0 proof!) */
                                    ScarQw4EngineConfig cfg_b2 = cfg27;
                                    cfg_b2.ring_len     = 6u;
                                    cfg_b2.biorth_slots = 128u; /* avoids synthetic 32-slot FP16 6p tie while still exercising full Biorth fill+evict */
                                    cfg_b2.surp_thresh  = 0.0f;
                                    unsetenv("SCAR_METAL_MOE_LRU_BUDGET_MB");
                                    unsetenv("SCAR_METAL_MOE_LRU_MAX_SLOTS");
                                    ScarQw4MetalEngine* m_zc = nullptr;
                                    if (scar_qw4_metal_open(f_b2.path, nullptr, nullptr, nullptr, &cfg_b2, &m_zc) != 0 || m_zc == nullptr) {
                                        b2_lru_b128_ok = false;
                                    }
                                    for (int si = 0; si < 2 && b2_lru_b128_ok; ++si) {
                                        if (si > 0 && scar_qw4_metal_reset_state(m_zc) != 0) { b2_lru_b128_ok = false; break; }
                                        char sc_str[16];
                                        snprintf(sc_str, sizeof(sc_str), "%u", slot_caps[si]);
                                        setenv("SCAR_METAL_MOE_LRU_BUDGET_MB", "1", 1);
                                        setenv("SCAR_METAL_MOE_LRU_MAX_SLOTS", sc_str, 1);
                                        ScarQw4MetalEngine* mb2 = nullptr;
                                        ScarQw4CpuEngine*   cb2 = nullptr;
                                        int om = scar_qw4_metal_open(f_b2.path, nullptr, nullptr, nullptr, &cfg_b2, &mb2);
                                        int oc = scar_qw4_cpu_open(f_b2.path, nullptr, nullptr, nullptr, &cfg_b2, &cb2);
                                        unsetenv("SCAR_METAL_MOE_LRU_BUDGET_MB");
                                        unsetenv("SCAR_METAL_MOE_LRU_MAX_SLOTS");
                                        if (om == 0 && oc == 0 && mb2 != nullptr && cb2 != nullptr) {
                                            const uint32_t p_cnt = SCAR_QW4_PREFILL_MAX_BATCH + 5u; /* 133 tokens = 128 + 5 */
                                            std::vector<uint32_t> ptoks(p_cnt);
                                            for (uint32_t i = 0u; i < p_cnt; ++i) ptoks[i] = (i * 19u + 7u) % 128u;
                                            std::vector<float> lc_b(128u), lm_b(128u), lm_zc(128u);
                                            ScarQw4StepMetrics mcb = {}, mmb = {}, mmz = {};
                                            for (uint32_t i = 0u; b2_lru_b128_ok && i < p_cnt; ++i) {
                                                uint32_t fl = (i + 1u < p_cnt) ? SCAR_QW4_STEP_SKIP_READOUT : 0u;
                                                if (scar_qw4_cpu_step_token_ex(cb2, ptoks[i], fl, (fl == 0u) ? lc_b.data() : nullptr, &mcb) != 0) {
                                                    b2_lru_b128_ok = false;
                                                }
                                            }
                                            if (b2_lru_b128_ok) {
                                                if (scar_qw4_metal_prefill_tokens(m_zc, ptoks.data(), p_cnt, 0u, lm_zc.data(), &mmz) != 0 ||
                                                    scar_qw4_metal_prefill_tokens(mb2, ptoks.data(), p_cnt, 0u, lm_b.data(), &mmb) != 0 ||
                                                    mmb.delta_bytes != 0 || mmb.chosen_token != mcb.chosen_token ||
                                                    mmb.chosen_token != mmz.chosen_token ||
                                                    memcmp(lm_zc.data(), lm_b.data(), 128u * sizeof(float)) != 0 ||
                                                    !(scar_test_cos_strict_f64(lc_b.data(), lm_b.data(), 128u) > 0.9999)) {
                                                    b2_lru_b128_ok = false;
                                                }
                                            }
                                            ScarQw4MetalLruStats ls_pre = {}, ls_post = {};
                                            if (b2_lru_b128_ok && scar_qw4_metal_get_lru_stats(mb2, &ls_pre) != 0) {
                                                b2_lru_b128_ok = false;
                                            }
                                            /* 16 sequential decode steps exercising S3-FIFO S->M steady-state promotion + Hit/Miss overlap + split pread */
                                            uint32_t nt = mcb.chosen_token;
                                            for (uint32_t d = 0u; b2_lru_b128_ok && d < 16u; ++d) {
                                                if (nt >= 128u) nt = (d * 11u + 3u) % 128u;
                                                if (scar_qw4_cpu_step_token(cb2, nt, lc_b.data(), &mcb) != 0 ||
                                                    scar_qw4_metal_step_token(m_zc, nt, lm_zc.data(), &mmz) != 0 ||
                                                    scar_qw4_metal_step_token(mb2, nt, lm_b.data(), &mmb) != 0 ||
                                                    mmb.delta_bytes != 0 || mmb.chosen_token != mcb.chosen_token ||
                                                    mmb.chosen_token != mmz.chosen_token ||
                                                    memcmp(lm_zc.data(), lm_b.data(), 128u * sizeof(float)) != 0 ||
                                                    !(scar_test_cos_strict_f64(lc_b.data(), lm_b.data(), 128u) > 0.9999)) {
                                                    b2_lru_b128_ok = false;
                                                }
                                                /* Vary token deterministically across decode to guarantee both cache hits and misses/evictions! */
                                                nt = (mcb.chosen_token + d * 13u + 5u) % 128u;
                                            }
                                            if (b2_lru_b128_ok &&
                                                (scar_qw4_metal_get_lru_stats(mb2, &ls_post) != 0 || ls_post.enabled != 1u ||
                                                 ls_post.pool_slots != slot_caps[si] ||
                                                 ls_post.cache_hits <= ls_pre.cache_hits ||
                                                 ls_post.cache_misses <= ls_pre.cache_misses ||
                                                 ls_post.cache_evictions <= ls_pre.cache_evictions)) {
                                                b2_lru_b128_ok = false;
                                            }
                                        } else {
                                            b2_lru_b128_ok = false;
                                        }
                                        if (mb2) scar_qw4_metal_close(mb2);
                                        if (cb2) scar_qw4_cpu_close(cb2);
                                    }
                                    if (m_zc) scar_qw4_metal_close(m_zc);
                                } else {
                                    b2_lru_b128_ok = false;
                                }

                                /* Adversarial direct-kernel test for k_qw4_elem_op mode==3u use_perm:
                                 * B=2, K=2, k_stride=2, D=64, ep.aux1=2u (use_perm), aux_meta={0xFFFFFFFFu, 1u}:
                                 *   - b==0: src_k=0xFFFFFFFFu OOB skipped safely, src_k=1u accumulated -> exact w[0,1]*a[0,1,c]
                                 *   - b==1: use_perm disabled for b>0 -> reads k=0,1 directly -> exact w[1,0]*a[1,0,c] + w[1,1]*a[1,1,c] */
                                if (b2_lru_b128_ok) {
                                    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
                                    NSArray<NSString*>* req_el = @[ @"k_qw4_elem_op" ];
                                    id<MTLLibrary> lib = (dev != nil)
                                        ? scar_metal_load_library_common(dev, (const void*)&scar_metal_engine_load_zero_copy, "Gate27n", req_el)
                                        : nil;
                                    id<MTLComputePipelineState> p_el = (lib != nil) ? scar_metal_make_pso_common(dev, lib, "k_qw4_elem_op", "Gate27n") : nil;
                                    id<MTLCommandQueue> q = (dev != nil) ? [dev newCommandQueue] : nil;
                                    if (!dev || !lib || !p_el || !q) {
                                        b2_lru_b128_ok = false;
                                    } else {
                                        const uint32_t Be = 2u, Ke = 2u, De = 64u;
                                        std::vector<float> ba((size_t)Be * Ke * De, 0.0f);
                                        std::vector<float> bb((size_t)Be * SCAR_MOE_MAX_TOPK, 0.0f);
                                        std::vector<float> bc((size_t)Be * De, 0.0f);
                                        std::vector<float> bd((size_t)Be, 1.0f);
                                        for (uint32_t c = 0u; c < De; ++c) {
                                            ba[(0u * Ke + 0u) * De + c] = 10.0f + (float)c;
                                            ba[(0u * Ke + 1u) * De + c] = 2.0f + 0.5f * (float)c;
                                            ba[(1u * Ke + 0u) * De + c] = 3.0f + 0.25f * (float)c;
                                            ba[(1u * Ke + 1u) * De + c] = 5.0f + 0.125f * (float)c;
                                        }
                                        bb[0u * SCAR_MOE_MAX_TOPK + 0u] = 0.75f;
                                        bb[0u * SCAR_MOE_MAX_TOPK + 1u] = 0.25f;
                                        bb[1u * SCAR_MOE_MAX_TOPK + 0u] = 0.50f;
                                        bb[1u * SCAR_MOE_MAX_TOPK + 1u] = 0.50f;
                                        const uint32_t perm_oob[2] = { 0xFFFFFFFFu, 1u };
                                        MTLResourceOptions shr = MTLResourceStorageModeShared;
                                        id<MTLBuffer> m_a = [dev newBufferWithBytes:ba.data() length:ba.size() * sizeof(float) options:shr];
                                        id<MTLBuffer> m_b = [dev newBufferWithBytes:bb.data() length:bb.size() * sizeof(float) options:shr];
                                        id<MTLBuffer> m_c = [dev newBufferWithBytes:bc.data() length:bc.size() * sizeof(float) options:shr];
                                        id<MTLBuffer> m_d = [dev newBufferWithBytes:bd.data() length:bd.size() * sizeof(float) options:shr];
                                        id<MTLBuffer> m_o = [dev newBufferWithLength:(size_t)Be * De * sizeof(float) options:shr];
                                        id<MTLBuffer> m_p = [dev newBufferWithBytes:perm_oob length:sizeof(perm_oob) options:shr];
                                        ScarGpuQw4ElemParams ep_p = {};
                                        ep_p.dim = De; ep_p.num_groups = Ke; ep_p.group_dim = Ke;
                                        ep_p.mode = 3u; ep_p.aux0 = 0u; ep_p.aux1 = 2u; ep_p.alpha = 1.0f;
                                        id<MTLCommandBuffer> cb = [q commandBuffer];
                                        id<MTLComputeCommandEncoder> ec = [cb computeCommandEncoder];
                                        [ec setComputePipelineState:p_el];
                                        [ec setBytes:&ep_p length:sizeof(ep_p) atIndex:0];
                                        [ec setBuffer:m_a offset:0 atIndex:1];
                                        [ec setBuffer:m_b offset:0 atIndex:2];
                                        [ec setBuffer:m_c offset:0 atIndex:3];
                                        [ec setBuffer:m_o offset:0 atIndex:4];
                                        [ec setBuffer:m_d offset:0 atIndex:5];
                                        [ec setBuffer:m_p offset:0 atIndex:6];
                                        [ec dispatchThreadgroups:MTLSizeMake(1u, Be, 1u) threadsPerThreadgroup:MTLSizeMake(64u, 1u, 1u)];
                                        [ec endEncoding];
                                        if (scar_metal_commit_and_wait_common(cb, -1) != 0) {
                                            b2_lru_b128_ok = false;
                                        } else {
                                            const float* yo = static_cast<const float*>([m_o contents]);
                                            for (uint32_t c = 0u; c < De; ++c) {
                                                float ref0 = 0.25f * (2.0f + 0.5f * (float)c);
                                                float ref1 = 0.50f * (3.0f + 0.25f * (float)c) + 0.50f * (5.0f + 0.125f * (float)c);
                                                if (!scar_isfinite_f32(yo[c]) || !(fabsf(yo[c] - ref0) <= 1.0e-5f) ||
                                                    !scar_isfinite_f32(yo[De + c]) || !(fabsf(yo[De + c] - ref1) <= 1.0e-5f)) {
                                                    b2_lru_b128_ok = false; break;
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                            waveb2_ok = (b2_fwht_gemv_ok && b2_raw_f16_ok && b2_lru_b128_ok);
                            if (!waveb2_ok) {
                                fprintf(stderr, "  [Gate 27n Wave B2 detail] fwht_gemv=%d raw_f16=%d lru_b128=%d\n",
                                        b2_fwht_gemv_ok?1:0, b2_raw_f16_ok?1:0, b2_lru_b128_ok?1:0);
                            }
                        }

                        /* Gate 27o (Wave B3 — Component 9 Schur-Woodbury O(M^2+M*hd) Biorth + Multi-TG Grid=(n_kv,1,1) +
                         * SIMD Admission + Fast Recall Hybrid Law-7):
                         *   (27o-1) 160 steps on ring_len=12, sink_len=2, biorth_slots=48 (> 32 multi-SIMDgroup & > hd=16 ridge jump!),
                         *           crossing R=64 periodic Cholesky refresh + multi-SIMDgroup dedup/LOO replacements vs C99 FP64 oracle,
                         *           plus mid-wheel SCARQW4S v1 save/load auto-invalidating ginv_valid & zeroing sc_biorth_ginv!
                         *   (27o-2) Woodbury health predicates (incl. Law-7 subnormal/overflow extremes) + recall hybrid Law-7 extremes. */
                        bool waveb3_ok = false;
                        {
                            bool b3_pred_ok =
                                (scar_core_qw4_biorth_woodbury_alpha_ok_f32(1.0e-3f, 1.0e-3f, 1.001f) == 1) &&
                                (scar_core_qw4_biorth_woodbury_alpha_ok_f32(0.24e-3f, 1.0e-3f, 1.001f) == 0) &&
                                (scar_core_qw4_biorth_woodbury_alpha_ok_f32(1.5f, 1.0e-3f, 1.001f) == 0) &&
                                (scar_core_qw4_biorth_woodbury_alpha_ok_f32(NAN, 1.0e-3f, 1.001f) == 0) &&
                                (scar_core_qw4_biorth_woodbury_alpha_ok_f32(0.0f, 1.0e-42f, 1.0f) == 0) &&
                                (scar_core_qw4_biorth_woodbury_alpha_ok_f32(1.0e38f, 1.0e38f, FLT_MAX) == 1) &&
                                (scar_core_qw4_biorth_woodbury_alpha_ok_f32(FLT_MAX, 1.0e-3f, 1.0e38f) == 0) &&
                                (scar_core_qw4_biorth_woodbury_diag_ok_f32(1.0f, 1.0e-3f) == 1) &&
                                (scar_core_qw4_biorth_woodbury_diag_ok_f32(1260.0f, 1.0e-3f) == 0) &&
                                (scar_core_qw4_biorth_woodbury_diag_ok_f32(0.0f, 1.0e-3f) == 0) &&
                                (scar_core_qw4_biorth_woodbury_diag_ok_f32(INFINITY, 1.0e-3f) == 0) &&
                                (scar_core_qw4_biorth_woodbury_diag_ok_f32(FLT_MAX, 1.0e-42f) == 0) &&
                                (scar_core_qw4_biorth_woodbury_offdiag_ok_f32(-1250.0f, 1.0e-3f) == 1) &&
                                (scar_core_qw4_biorth_woodbury_offdiag_ok_f32(1260.0f, 1.0e-3f) == 0) &&
                                (scar_core_qw4_biorth_woodbury_offdiag_ok_f32(-1260.0f, 1.0e-3f) == 0) &&
                                (scar_core_qw4_biorth_woodbury_offdiag_ok_f32(FLT_MAX, 1.0e-42f) == 0) &&
                                (scar_core_qw4_biorth_woodbury_offdiag_ok_f32(NAN, 1.0e-3f) == 0) &&
                                (scar_core_qw4_biorth_dd_is_normal_f32(0.0f) == 1) &&
                                (scar_core_qw4_biorth_dd_is_normal_f32(1.0f) == 1) &&
                                (scar_core_qw4_biorth_dd_is_normal_f32(1.0e-20f) == 0) &&
                                (scar_core_qw4_biorth_dd_is_normal_f32(1.0e7f) == 0) &&
                                (scar_core_qw4_biorth_dd_is_normal_f32(NAN) == 0);

                            bool b3_wb_ok = b3_pred_ok;
                            {
                                ScarQw4EngineConfig cfg_b3 = cfg27;
                                cfg_b3.ring_len     = 12u;
                                cfg_b3.sink_len     = 2u;
                                cfg_b3.biorth_slots = 48u; /* > 32 (multi-SIMDgroup replace) & > hd=16 (ridge jump & R=64 refresh)! */
                                cfg_b3.surp_thresh  = 0.0f;
                                ScarQw4MetalEngine* mb3 = nullptr;
                                ScarQw4CpuEngine*   cb3 = nullptr;
                                if (scar_qw4_metal_open(f_mod.path, f_eng.path, f_bpe.path, nullptr, &cfg_b3, &mb3) == 0 &&
                                    scar_qw4_cpu_open  (f_mod.path, f_eng.path, f_bpe.path, nullptr, &cfg_b3, &cb3) == 0 &&
                                    mb3 != nullptr && cb3 != nullptr) {
                                    std::vector<float> lm_b3(128u), lc_b3(128u), lm_rld(128u);
                                    ScarQw4StepMetrics mm3 = {}, mc3 = {}, mmr = {};
                                    const size_t snap_sz = scar_qw4_metal_state_snapshot_bytes(mb3);
                                    std::vector<uint8_t> snap_mid(snap_sz);
                                    size_t snap_w = 0u;
                                    bool have_snap = false;
                                    std::vector<uint32_t> tail_toks;
                                    std::vector<float> lm_tail_ref(128u);
                                    uint32_t tok_tail_ref = 0u;

                                    int b3_fail_stage = 0;
                                    uint32_t b3_fail_t = 0u, b3_tok_m = 0u, b3_tok_c = 0u;
                                    double b3_fail_cos = 0.0;
                                    for (uint32_t t = 0u; b3_wb_ok && t < 160u; ++t) {
                                        /* Mix distinct + repeated tokens to trigger appends, multi-SIMDgroup dedup & LOO replacements */
                                        uint32_t tk = ((t % 17u) == 0u) ? 7u : ((t * 29u + 5u) % 128u);
                                        uint32_t fl = (t == 95u || t == 120u || t == 131u || t == 159u) ? 0u : SCAR_QW4_STEP_SKIP_READOUT;
                                        if (scar_qw4_metal_step_token_ex(mb3, tk, fl, (fl == 0u) ? lm_b3.data() : nullptr, &mm3) != 0 ||
                                            scar_qw4_cpu_step_token_ex  (cb3, tk, fl, (fl == 0u) ? lc_b3.data() : nullptr, &mc3) != 0 ||
                                            mm3.delta_bytes != 0 || mc3.delta_bytes != 0) {
                                            b3_fail_stage = 1; b3_fail_t = t; b3_wb_ok = false; break;
                                        }
                                        if (fl == 0u) {
                                            double c_mc = scar_test_cos_strict_f64(lc_b3.data(), lm_b3.data(), 128u);
                                            if (mm3.chosen_token != mc3.chosen_token || !(c_mc > 0.999)) {
                                                b3_fail_stage = 2; b3_fail_t = t; b3_tok_m = mm3.chosen_token; b3_tok_c = mc3.chosen_token; b3_fail_cos = c_mc;
                                                b3_wb_ok = false; break;
                                            }
                                        }
                                        if (t == 119u) {
                                            if (scar_qw4_metal_save_state_mem(mb3, snap_mid.data(), snap_sz, &snap_w) != 0 || snap_w != snap_sz) {
                                                b3_fail_stage = 3; b3_fail_t = t; b3_wb_ok = false; break;
                                            }
                                            have_snap = true;
                                        } else if (t >= 120u && t <= 131u) {
                                            tail_toks.push_back(tk);
                                            if (t == 131u) {
                                                lm_tail_ref = lm_b3;
                                                tok_tail_ref = mm3.chosen_token;
                                            }
                                        }
                                    }
                                    /* Mid-wheel SCARQW4S v1 reload: auto-invalidates ginv_valid & zeros sc_biorth_ginv, then replays steps 120..131 */
                                    if (b3_wb_ok && have_snap && tail_toks.size() == 12u) {
                                        if (scar_qw4_metal_reset_state(mb3) != 0 ||
                                            scar_qw4_metal_load_state_mem(mb3, snap_mid.data(), snap_sz, 1) != 0) {
                                            b3_fail_stage = 4; b3_wb_ok = false;
                                        }
                                        for (size_t i = 0u; b3_wb_ok && i < tail_toks.size(); ++i) {
                                            uint32_t fl = (i + 1u == tail_toks.size()) ? 0u : SCAR_QW4_STEP_SKIP_READOUT;
                                            if (scar_qw4_metal_step_token_ex(mb3, tail_toks[i], fl, (fl == 0u) ? lm_rld.data() : nullptr, &mmr) != 0 ||
                                                mmr.delta_bytes != 0) {
                                                b3_fail_stage = 5; b3_fail_t = (uint32_t)i; b3_wb_ok = false; break;
                                            }
                                        }
                                        if (b3_wb_ok) {
                                            double c_rld = scar_test_cos_strict_f64(lm_tail_ref.data(), lm_rld.data(), 128u);
                                            if (mmr.chosen_token != tok_tail_ref || !(c_rld > 0.99999)) {
                                                b3_fail_stage = 6; b3_tok_m = mmr.chosen_token; b3_tok_c = tok_tail_ref; b3_fail_cos = c_rld;
                                                b3_wb_ok = false;
                                            }
                                        }
                                    } else if (b3_wb_ok) {
                                        b3_fail_stage = 7; b3_wb_ok = false;
                                    }
                                    if (!b3_wb_ok) {
                                        fprintf(stderr, "  [Gate 27o wb detail] stage=%d t=%u tok_m=%u tok_c=%u cos=%.7f\n",
                                                b3_fail_stage, b3_fail_t, b3_tok_m, b3_tok_c, b3_fail_cos);
                                    }
                                } else {
                                    b3_wb_ok = false;
                                }
                                if (mb3) scar_qw4_metal_close(mb3);
                                if (cb3) scar_qw4_cpu_close(cb3);
                            }

                            /* 27o-2: Direct adversarial Law-7 test on k_qw4_scache_mh_recall hybrid float4 fast-normal vs 2^E fallback */
                            bool b3_rec_ok = b3_wb_ok;
                            if (b3_rec_ok) {
                                id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
                                NSArray<NSString*>* req_r = @[ @"k_qw4_scache_mh_recall", @"k_qw4_scache_mh_biorth_update" ];
                                id<MTLLibrary> lib = (dev != nil)
                                    ? scar_metal_load_library_common(dev, (const void*)&scar_metal_engine_load_zero_copy, "Gate27o", req_r)
                                    : nil;
                                id<MTLComputePipelineState> p_rc = (lib != nil)
                                    ? scar_metal_make_pso_common(dev, lib, "k_qw4_scache_mh_recall", "Gate27o")
                                    : nil;
                                id<MTLCommandQueue> q = (dev != nil) ? [dev newCommandQueue] : nil;
                                if (!dev || !lib || !p_rc || !q) {
                                    b3_rec_ok = false;
                                } else {
                                    const uint32_t hd = 16u, rl = 4u, bm = 4u;
                                    std::vector<float> qr(hd, 0.25f);
                                    qr[0] = 1.0e35f; qr[1] = 1.0e-42f; /* extreme + subnormal triggers 2^E fallback! */
                                    std::vector<float> rk(rl * hd, 0.25f), rv(rl * hd, 1.0f);
                                    rk[0] = 1.0e-35f; rk[hd + 0] = NAN; rk[2 * hd + 0] = 0.0f;
                                    std::vector<float> wf(hd * hd, 0.0f), bv(bm * hd, 0.5f), bk(bm * hd, 0.25f);
                                    std::vector<uint32_t> bkn(bm, scar_core_qw4_knorm_pack_u32(1.0f, 0));
                                    std::vector<uint32_t> meta(scar_core_qw4_sc_meta_len(1u), 0u);
                                    meta[1] = rl; /* rval_now = 4 */
                                    std::vector<uint32_t> zero_u(rl, 0u);
                                    MTLResourceOptions shr = MTLResourceStorageModeShared;
                                    id<MTLBuffer> b_q   = [dev newBufferWithBytes:qr.data()  length:qr.size()*4u  options:shr];
                                    id<MTLBuffer> b_wf  = [dev newBufferWithBytes:wf.data()  length:wf.size()*4u  options:shr];
                                    id<MTLBuffer> b_rk  = [dev newBufferWithBytes:rk.data()  length:rk.size()*4u  options:shr];
                                    id<MTLBuffer> b_rv  = [dev newBufferWithBytes:rv.data()  length:rv.size()*4u  options:shr];
                                    id<MTLBuffer> b_bv  = [dev newBufferWithBytes:bv.data()  length:bv.size()*4u  options:shr];
                                    id<MTLBuffer> b_bk  = [dev newBufferWithBytes:bk.data()  length:bk.size()*4u  options:shr];
                                    id<MTLBuffer> b_bkn = [dev newBufferWithBytes:bkn.data() length:bkn.size()*4u options:shr];
                                    id<MTLBuffer> b_mt  = [dev newBufferWithBytes:meta.data() length:meta.size()*4u options:shr];
                                    id<MTLBuffer> b_y   = [dev newBufferWithLength:hd * 4u options:shr];
                                    id<MTLBuffer> b_sk  = [dev newBufferWithBytes:rk.data()  length:hd * 4u options:shr];
                                    id<MTLBuffer> b_ra  = [dev newBufferWithBytes:zero_u.data() length:rl * 4u options:shr];
                                    id<MTLBuffer> b_ba  = [dev newBufferWithBytes:zero_u.data() length:bm * 4u options:shr];
                                    std::vector<uint32_t> zero_h(16u, 0u);
                                    id<MTLBuffer> b_hb  = [dev newBufferWithBytes:zero_h.data() length:64u options:shr];
                                    id<MTLBuffer> b_hit = [dev newBufferWithBytes:zero_h.data() length:SCAR_QW4_HIT_BUF_WORDS * sizeof(uint32_t) options:shr];
                                    id<MTLBuffer> b_wrk = [dev newBufferWithLength:(rl + bm) * sizeof(float) options:shr];
                                    ScarGpuQw4ScacheParams sp = {};
                                    sp.d_model = hd; sp.h_kv_sub = 1u; sp.q_in_dim = hd; sp.kv_in_dim = hd;
                                    sp.ring_len = rl; sp.biorth_slots = bm; sp.sub_d = hd; sp.head_dim = hd;
                                    sp.n_q_heads = 1u; sp.n_kv_heads = 1u; sp.step_idx = 4u;
                                    sp.sal_decay = 0.995f; sp.ring_beta = 0.5f; sp.sink_len = 0u;
                                    id<MTLCommandBuffer> cb = [q commandBuffer];
                                    id<MTLComputeCommandEncoder> ec = [cb computeCommandEncoder];
                                    [ec setComputePipelineState:p_rc];
                                    [ec setBytes:&sp length:sizeof(sp) atIndex:0];
                                    [ec setBuffer:b_q   offset:0 atIndex:1];
                                    [ec setBuffer:b_wf  offset:0 atIndex:2];
                                    [ec setBuffer:b_rk  offset:0 atIndex:3];
                                    [ec setBuffer:b_rv  offset:0 atIndex:4];
                                    [ec setBuffer:b_bv  offset:0 atIndex:5];
                                    [ec setBuffer:b_bk  offset:0 atIndex:6];
                                    [ec setBuffer:b_mt  offset:0 atIndex:7];
                                    [ec setBuffer:b_y   offset:0 atIndex:8];
                                    [ec setBuffer:b_sk  offset:0 atIndex:9];
                                    [ec setBuffer:b_sk  offset:0 atIndex:10];
                                    [ec setBuffer:b_ra  offset:0 atIndex:11];
                                    [ec setBuffer:b_ba  offset:0 atIndex:12];
                                    [ec setBuffer:b_hb  offset:0 atIndex:13];
                                    [ec setBuffer:b_hit offset:0 atIndex:14];
                                    [ec setBuffer:b_wrk offset:0 atIndex:15];
                                    [ec setBuffer:b_hb  offset:0 atIndex:16];
                                    [ec setBuffer:b_bkn offset:0 atIndex:17];
                                    [ec dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                                    [ec endEncoding];
                                    if (scar_metal_commit_and_wait_common(cb, -1) != 0) {
                                        b3_rec_ok = false;
                                    } else {
                                        const float* yo = static_cast<const float*>([b_y contents]);
                                        for (uint32_t c = 0u; c < hd; ++c) {
                                            if (!scar_isfinite_f32(yo[c]) || !(fabsf(yo[c] - 1.0f) <= 1.0e-3f)) {
                                                b3_rec_ok = false; break;
                                            }
                                        }
                                    }

                                    /* 27o-3: Adversarial Law-7 overflow/poison tests on slim k_qw4_scache_mh_biorth_update (14 buffers):
                                     *   (a) Step E off-diagonal poison (ginv[0,1]=1e20f) -> MUST fail-closed into Cholesky rebuild.
                                     *   (b) Negative diagonal SPD poison (ginv[0,0]=-1.0f) + FLT_MAX evicted key -> MUST fail-closed into Cholesky rebuild & valid knorm! */
                                    if (b3_rec_ok) {
                                        id<MTLComputePipelineState> p_bu = scar_metal_make_pso_common(dev, lib, "k_qw4_scache_mh_biorth_update", "Gate27o");
                                        if (!p_bu) {
                                            b3_rec_ok = false;
                                        } else {
                                            for (int adv_case = 0; b3_rec_ok && adv_case < 3; ++adv_case) {
                                                const uint32_t bm3 = 4u, hd3 = 16u, D3 = 16u;
                                                std::vector<float> work3(D3 + 3u * hd3 + 2u + bm3 * bm3, 0.0f);
                                                std::vector<uint32_t> meta3(scar_core_qw4_sc_meta_len(1u), 0u);
                                                meta3[SCAR_QW4_SC_META_INNOV_IDX] = scar_f32_to_bits(1.0f);
                                                work3[D3 + 3u * hd3 + 1u] = 1.0f; /* surp_stash[0] */
                                                meta3[SCAR_QW4_SC_META_BIORTH_EVICT_IDX] = 1u;
                                                meta3[SCAR_QW4_SC_META_HDR_LEN + SCAR_QW4_SC_META_KV_BCNT_OFF] = 2u;
                                                meta3[SCAR_QW4_SC_META_HDR_LEN + SCAR_QW4_SC_META_KV_GINV_VALID_OFF] = 1u;
                                                meta3[SCAR_QW4_SC_META_HDR_LEN + SCAR_QW4_SC_META_KV_GINV_WRITES_OFF] = 7u;
                                                std::vector<float> bk3(bm3 * hd3, 0.0f), bv3(bm3 * hd3, 0.0f);
                                                std::vector<uint32_t> bkn3(bm3, scar_core_qw4_knorm_pack_u32(1.0f, 0));
                                                std::vector<float> ginv3(bm3 * bm3, 0.0f);
                                                std::vector<float> bsal3(bm3, 0.2f), uloo3(bm3, 0.9f);
                                                std::vector<uint32_t> bb3(bm3, 1u), ba3(bm3, 0u);
                                                if (adv_case == 0) {
                                                    /* Case (a): Step E off-diagonal overflow via poisoned ginv[0,1]=ginv[1,0]=1e20f */
                                                    work3[D3 + 0u] = 0.5f; work3[D3 + 2u] = 0.8660254f;
                                                    work3[D3 + hd3 + 0u] = 0.5f; work3[D3 + hd3 + 2u] = 0.8660254f;
                                                    work3[D3 + 2u * hd3 + 2u] = 1.0f;
                                                    work3[D3 + 3u * hd3] = 1.0f;
                                                    bk3[0u * hd3 + 0u] = 1.0f; bk3[1u * hd3 + 1u] = 1.0f;
                                                    ginv3[0u * bm3 + 0u] = 1.0f / 1.001f; ginv3[1u * bm3 + 1u] = 1.0f / 1.001f;
                                                    ginv3[0u * bm3 + 1u] = 1.0e20f;       ginv3[1u * bm3 + 0u] = 1.0e20f;
                                                } else if (adv_case == 1) {
                                                    /* Case (b): Poisoned non-SPD ginv[0,0]=-1.0f + orthogonal +-FLT_MAX key (e_2, e_3) -> SPD guard & exact Cholesky rebuild + valid knorm */
                                                    work3[D3 + hd3 + 2u] = FLT_MAX; work3[D3 + hd3 + 3u] = -FLT_MAX;
                                                    work3[D3 + 2u * hd3 + 2u] = 1.0f;
                                                    work3[D3 + 3u * hd3] = 1.0f;
                                                    bk3[0u * hd3 + 0u] = 0.8f; bk3[0u * hd3 + 1u] =  0.6f;
                                                    bk3[1u * hd3 + 0u] = 0.8f; bk3[1u * hd3 + 1u] = -0.6f;
                                                    bv3[0u * hd3 + 0u] = 1.0f;
                                                    ginv3[0u * bm3 + 0u] = -1.0f; ginv3[1u * bm3 + 1u] = 1.0f;
                                                } else {
                                                    /* Case (c): Finite non-SPD poisoned ginv=[[1, 1e6], [1e6, 1]] (GINV_VALID=1) + novel key (0.1, 0.1, 0.98995) ->
                                                     * must reject out-of-envelope ginv, clear GINV_VALID, admit slot 2, and rebuild exact Cholesky */
                                                    work3[D3 + hd3 + 0u] = 0.1f; work3[D3 + hd3 + 1u] = 0.1f; work3[D3 + hd3 + 2u] = 0.9899495f;
                                                    work3[D3 + 2u * hd3 + 2u] = 1.0f;
                                                    work3[D3 + 3u * hd3] = 1.0f;
                                                    bk3[0u * hd3 + 0u] = 1.0f; bk3[1u * hd3 + 1u] = 1.0f;
                                                    ginv3[0u * bm3 + 0u] = 1.0f;   ginv3[1u * bm3 + 1u] = 1.0f;
                                                    ginv3[0u * bm3 + 1u] = 1.0e6f; ginv3[1u * bm3 + 0u] = 1.0e6f;
                                                }

                                                ScarGpuQw4ScacheParams sp3 = {};
                                                sp3.d_model = D3; sp3.q_in_dim = hd3; sp3.kv_in_dim = hd3;
                                                sp3.n_q_heads = 1u; sp3.n_kv_heads = 1u; sp3.head_dim = hd3;
                                                sp3.ring_len = 4u; sp3.biorth_slots = bm3; sp3.step_idx = 10u;
                                                sp3.surp_thresh = 0.0f; sp3.sal_decay = 0.995f;

                                                id<MTLBuffer> mb_w   = [dev newBufferWithBytes:work3.data() length:work3.size() * sizeof(float) options:MTLResourceStorageModeShared];
                                                id<MTLBuffer> mb_m   = [dev newBufferWithBytes:meta3.data() length:meta3.size() * sizeof(uint32_t) options:MTLResourceStorageModeShared];
                                                id<MTLBuffer> mb_bk  = [dev newBufferWithBytes:bk3.data()   length:bk3.size()   * sizeof(float) options:MTLResourceStorageModeShared];
                                                id<MTLBuffer> mb_bv  = [dev newBufferWithBytes:bv3.data()   length:bv3.size()   * sizeof(float) options:MTLResourceStorageModeShared];
                                                id<MTLBuffer> mb_bkn = [dev newBufferWithBytes:bkn3.data()  length:bkn3.size()  * sizeof(uint32_t) options:MTLResourceStorageModeShared];
                                                id<MTLBuffer> mb_sal = [dev newBufferWithBytes:bsal3.data() length:bsal3.size() * sizeof(float) options:MTLResourceStorageModeShared];
                                                id<MTLBuffer> mb_bb  = [dev newBufferWithBytes:bb3.data()   length:bb3.size()   * sizeof(uint32_t) options:MTLResourceStorageModeShared];
                                                id<MTLBuffer> mb_ul  = [dev newBufferWithBytes:uloo3.data() length:uloo3.size() * sizeof(float) options:MTLResourceStorageModeShared];
                                                id<MTLBuffer> mb_ba  = [dev newBufferWithBytes:ba3.data()   length:ba3.size()   * sizeof(uint32_t) options:MTLResourceStorageModeShared];
                                                id<MTLBuffer> mb_gi  = [dev newBufferWithBytes:ginv3.data() length:ginv3.size() * sizeof(float) options:MTLResourceStorageModeShared];
                                                id<MTLBuffer> mb_dum = [dev newBufferWithLength:64 options:MTLResourceStorageModeShared];
                                                memset([mb_dum contents], 0, 64);
                                                id<MTLCommandBuffer> cb3 = [q commandBuffer];
                                                id<MTLComputeCommandEncoder> ec3 = [cb3 computeCommandEncoder];
                                                [ec3 setComputePipelineState:p_bu];
                                                [ec3 setBytes:&sp3 length:sizeof(sp3) atIndex:0];
                                                [ec3 setBuffer:mb_w   offset:0 atIndex:1];
                                                [ec3 setBuffer:mb_m   offset:0 atIndex:2];
                                                [ec3 setBuffer:mb_bk  offset:0 atIndex:3];
                                                [ec3 setBuffer:mb_bv  offset:0 atIndex:4];
                                                [ec3 setBuffer:mb_bkn offset:0 atIndex:5];
                                                [ec3 setBuffer:mb_sal offset:0 atIndex:6];
                                                [ec3 setBuffer:mb_bb  offset:0 atIndex:7];
                                                [ec3 setBuffer:mb_ul  offset:0 atIndex:8];
                                                [ec3 setBuffer:mb_ba  offset:0 atIndex:9];
                                                [ec3 setBuffer:mb_gi  offset:0 atIndex:10];
                                                [ec3 setBuffer:mb_dum offset:0 atIndex:11];
                                                [ec3 setBuffer:mb_dum offset:0 atIndex:12];
                                                [ec3 setBuffer:mb_dum offset:0 atIndex:13];
                                                [ec3 dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                                                [ec3 endEncoding];
                                                if (scar_metal_commit_and_wait_common(cb3, -1) != 0) {
                                                    b3_rec_ok = false;
                                                } else {
                                                    const uint32_t* mo  = static_cast<const uint32_t*>([mb_m contents]);
                                                    const uint32_t* kno = static_cast<const uint32_t*>([mb_bkn contents]);
                                                    const float* gio    = static_cast<const float*>([mb_gi contents]);
                                                    uint32_t bc_out = mo[SCAR_QW4_SC_META_HDR_LEN + SCAR_QW4_SC_META_KV_BCNT_OFF];
                                                    uint32_t gv_out = mo[SCAR_QW4_SC_META_HDR_LEN + SCAR_QW4_SC_META_KV_GINV_VALID_OFF];
                                                    uint32_t gw_out = mo[SCAR_QW4_SC_META_HDR_LEN + SCAR_QW4_SC_META_KV_GINV_WRITES_OFF];
                                                    if (bc_out != 3u || gv_out != 1u || gw_out != 0u || scar_core_qw4_knorm_valid_u32(kno[2]) != 1) {
                                                        b3_rec_ok = false;
                                                    } else if (adv_case == 0) {
                                                        if (!(fabsf(gio[0u * bm3 + 1u]) < 1.0e-4f)) b3_rec_ok = false;
                                                    } else if (adv_case == 2) {
                                                        /* Exact (K K^T + 0.001 I)^{-1}_{0,1} for {e_0, e_1, (0.1,0.1,0.98995)} is +0.010173 */
                                                        if (!(fabsf(gio[0u * bm3 + 1u] - 0.010173f) < 5.0e-4f)) b3_rec_ok = false;
                                                    } else {
                                                        float km = 0.0f; int ke = 0;
                                                        scar_core_qw4_knorm_unpack_f32(kno[2], &km, &ke);
                                                        if (!(gio[0u * bm3 + 0u] > 0.0f) || !scar_isfinite_f32(gio[0u * bm3 + 0u]) || ke < 128) b3_rec_ok = false;
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                            waveb3_ok = (b3_pred_ok && b3_wb_ok && b3_rec_ok);
                            if (!waveb3_ok) {
                                fprintf(stderr, "  [Gate 27o Wave B3 detail] pred=%d wb=%d rec=%d\n",
                                        b3_pred_ok?1:0, b3_wb_ok?1:0, b3_rec_ok?1:0);
                            }
                        }
                        /* Gate 27p (Wave D1 Metal): MUTE_USCAR + Online RRR remember_tokens + eng->uscar_hdr coherence + GDPR wipe + Zero-Sync Biorth drain */
                        bool waved1_ok = false;
                        {
                            ScarQw4EngineConfig d1_cfg;
                            scar_qw4_default_engine_config(&d1_cfg);
                            d1_cfg.ring_len     = 24u; /* >= SCAR_QW4_RING_ATTN_MIN_AGE (16) for realistic Q15 salience */
                            d1_cfg.biorth_slots = 16u; /* Realistic Gram competition vs hd=64 so Biorth slots churn under T=2048 */
                            d1_cfg.sink_len     = 2u;
                            d1_cfg.surp_thresh  = 0.0f;
                            ScarQw4ModelInfo info_d1;
                            memset(&info_d1, 0, sizeof(info_d1));
                            (void)scar_qw4_metal_get_info(m27, &info_d1);
                            char p_d1_u[512];
                            bool d1_init = (info_d1.d_model >= 64u &&
                                            scar_fmt_tmp_path(p_d1_u, sizeof(p_d1_u), "scar_g27p_d1_%d.uscar", (int)getpid()) == 0);
                            if (d1_init) {
                                unlink(p_d1_u);
                                d1_init = (uscar_v2_create_file_excl(p_d1_u, info_d1.d_model, info_d1.d_model, 4u, 8u, 8u, nullptr, nullptr) == 0);
                            }
                            ScarQw4MetalEngine* md1 = nullptr;
                            if (d1_init && scar_qw4_metal_open(f_mod.path, f_eng.path, f_bpe.path, p_d1_u, &d1_cfg, &md1) == 0 && md1 != nullptr) {
                                const uint64_t h_d1 = 0xD1AE7A1000000001ULL;
                                const uint32_t f_toks[12] = { 4u, 5u, 6u, 7u, 8u, 9u, 10u, 11u, 12u, 13u, 14u, 15u };
                                uint32_t nobs_d1 = 0u;
                                UScarStatsV2 ust0, ust1, ust2;
                                ScarQw4StepMetrics mm_m, mm_l, mm_w;
                                bool step_rem = (scar_qw4_metal_uscar_get_stats(md1, &ust0) == 0 && ust0.active_cartridges == 0u &&
                                                 scar_qw4_metal_uscar_remember_tokens(md1, h_d1, f_toks, 12u, 4u, 0.05f, 0.10f, &nobs_d1) == 0 &&
                                                 nobs_d1 == 12u &&
                                                 scar_qw4_metal_uscar_get_stats(md1, &ust1) == 0 && ust1.active_cartridges == 1u);
                                /* Muted prefill -> 0 hits; Unmuted prefill -> > 0 hits (proves eng->uscar_hdr live refresh!) */
                                bool step_mute = step_rem &&
                                    (scar_qw4_metal_reset_state(md1) == 0 &&
                                     scar_qw4_metal_prefill_tokens(md1, f_toks, 12u, SCAR_QW4_STEP_SKIP_READOUT | SCAR_QW4_STEP_MUTE_USCAR, nullptr, &mm_m) == 0 &&
                                     mm_m.batch_uscar_hits == 0ULL && mm_m.delta_bytes == 0);
                                bool step_hit = step_mute &&
                                    (scar_qw4_metal_reset_state(md1) == 0 &&
                                     scar_qw4_metal_prefill_tokens(md1, f_toks, 12u, SCAR_QW4_STEP_SKIP_READOUT, nullptr, &mm_l) == 0 &&
                                     mm_l.batch_uscar_hits > 0ULL && mm_l.delta_bytes == 0);
                                bool step_wipe = step_hit &&
                                    (scar_qw4_metal_gdpr_wipe_0x00(md1, h_d1) == 0 &&
                                     scar_qw4_metal_uscar_get_stats(md1, &ust2) == 0 && ust2.active_cartridges == 0u &&
                                     scar_qw4_metal_reset_state(md1) == 0 &&
                                     scar_qw4_metal_prefill_tokens(md1, f_toks, 12u, SCAR_QW4_STEP_SKIP_READOUT, nullptr, &mm_w) == 0 &&
                                     mm_w.batch_uscar_hits == 0ULL && mm_w.delta_bytes == 0);
                                /* Zero-Sync GPU Biorth -> sc_drain_buf/sc_drain_meta -> uscar_drain_biorth */
                                bool step_drain = step_wipe;
                                int d1_rc = -99, d2_rc = -99;
                                uint32_t dr_cnt = 0u, dr_cnt2 = 0u;
                                if (step_drain) {
                                    uint32_t d_seq[96];
                                    for (uint32_t i = 0u; i < 96u; ++i) d_seq[i] = 2u + ((i * 7u) % 100u);
                                    ScarQw4StepMetrics md_m;
                                    uint64_t dr_hash = 0ULL;
                                    if (scar_qw4_metal_reset_state(md1) == 0 &&
                                        scar_qw4_metal_prefill_tokens(md1, d_seq, 96u, SCAR_QW4_STEP_SKIP_READOUT, nullptr, &md_m) == 0 &&
                                        md_m.delta_bytes == 0) {
                                        d1_rc = scar_qw4_metal_uscar_drain_biorth(md1, 1u, &dr_cnt, &dr_hash);
                                    }
                                    step_drain =
                                        (d1_rc == 1 && dr_cnt >= 1u &&
                                         (dr_hash & SCAR_QW4_RRR_DRAIN_HASH_MASK) == SCAR_QW4_RRR_DRAIN_HASH_BASE &&
                                         scar_qw4_metal_uscar_get_stats(md1, &ust2) == 0 && ust2.active_cartridges >= 1u &&
                                         scar_qw4_metal_gdpr_wipe_0x00(md1, dr_hash) == 0);
                                    if (step_drain) {
                                        for (uint64_t rri = 0ULL; rri < (uint64_t)SCAR_QW4_RRR_DRAIN_RING_HASHES; ++rri) {
                                            uint64_t rh = SCAR_QW4_RRR_DRAIN_HASH_BASE + rri;
                                            if (rh != dr_hash) (void)scar_qw4_metal_gdpr_wipe_0x00(md1, rh);
                                        }
                                    }
                                    /* Step 2C/2E-2: T=2048 Metal long-horizon multi-window drain saturation + GDPR wipe */
                                    if (step_drain) {
                                        uint32_t seq2k[2048];
                                        for (uint32_t i = 0u; i < 2048u; ++i) {
                                            uint64_t h = scar_core_splitmix64((uint64_t)(i + 1u) * 0x9E3779B97F4A7C15ULL);
                                            seq2k[i] = 2u + (uint32_t)(h % 100u);
                                        }
                                        ScarQw4StepMetrics md_2k;
                                        uint64_t dr_hash2 = 0ULL;
                                        if (scar_qw4_metal_reset_state(md1) == 0 &&
                                            scar_qw4_metal_prefill_tokens(md1, seq2k, 2048u, SCAR_QW4_STEP_SKIP_READOUT, nullptr, &md_2k) == 0 &&
                                            md_2k.delta_bytes == 0) {
                                            d2_rc = scar_qw4_metal_uscar_drain_biorth(md1, SCAR_QW4_RRR_DRAIN_MIN_BATCH, &dr_cnt2, &dr_hash2);
                                        }
                                        bool wiped_all_2k = (d2_rc == 1 && dr_cnt2 >= SCAR_QW4_RRR_DRAIN_MIN_BATCH &&
                                                             (dr_hash2 & SCAR_QW4_RRR_DRAIN_HASH_MASK) == SCAR_QW4_RRR_DRAIN_HASH_BASE &&
                                                             scar_qw4_metal_gdpr_wipe_0x00(md1, dr_hash2) == 0);
                                        if (wiped_all_2k) {
                                            for (uint64_t rri = 0ULL; rri < (uint64_t)SCAR_QW4_RRR_DRAIN_RING_HASHES; ++rri) {
                                                uint64_t rh = SCAR_QW4_RRR_DRAIN_HASH_BASE + rri;
                                                if (rh != dr_hash2) (void)scar_qw4_metal_gdpr_wipe_0x00(md1, rh);
                                            }
                                        }
                                        step_drain = (wiped_all_2k &&
                                                      scar_qw4_metal_uscar_get_stats(md1, &ust2) == 0 &&
                                                      ust2.active_cartridges == 0u);
                                    }
                                }
                                waved1_ok = step_drain;
                                if (!waved1_ok) {
                                    fprintf(stderr, "  [Gate 27p Wave D1 Metal detail] rem=%d mute=%d hit=%d wipe=%d drain=%d d1=(%d,%u) d2=(%d,%u)\n",
                                            step_rem?1:0, step_mute?1:0, step_hit?1:0, step_wipe?1:0, step_drain?1:0,
                                            d1_rc, dr_cnt, d2_rc, dr_cnt2);
                                }
                                scar_qw4_metal_close(md1);
                            }
                            if (d1_init) unlink(p_d1_u);
                        }

                        /* Gate 27q (Wave 2D-0): R=2048 (<16 KiB recall SRAM + 256T parallel compaction + CAS Q15 sat)
                         * + K=3 ScarRingBank routing parity (Metal == CPU) + bank_clear_mask + cross-backend SCARQW4S v2! */
                        bool wave2d0_ok = false;
                        {
                            bool r2048_ok = false, k3_parity_ok = false, k3_clr_ok = false, k3_v2_ok = false;
                            double r2048_cos = 0.0, k3_min_cos = 1.0, k3_clr_cos = 0.0, k3_v2_cos = 0.0;
                            ScarQw4ModelInfo info2d0 = {};
                            (void)scar_qw4_metal_get_info(m27, &info2d0);
                            const size_t v2d0 = (size_t)info2d0.vocab_size;

                            /* (1) R=2048 K=1 Metal vs CPU parity (320 tokens > 256 exercises multi-window 256T parallel compaction & <16 KiB SRAM) */
                            if (v2d0 > 0u) {
                                ScarQw4EngineConfig c2k = cfg27;
                                c2k.ring_len     = SCAR_QW4_MAX_RING_LEN; /* 2048u */
                                c2k.biorth_slots = 8u;
                                c2k.sink_len     = 4u;
                                ScarQw4CpuEngine*   ce2k = nullptr;
                                ScarQw4MetalEngine* me2k = nullptr;
                                if (scar_qw4_cpu_open(f_mod.path, f_eng.path, f_bpe.path, nullptr, &c2k, &ce2k) == 0 &&
                                    scar_qw4_metal_open(f_mod.path, f_eng.path, f_bpe.path, nullptr, &c2k, &me2k) == 0) {
                                    uint32_t seq320[320];
                                    for (uint32_t i = 0u; i < 320u; ++i) seq320[i] = 4u + ((i * 7u) % 90u);
                                    std::vector<float> cl(v2d0), ml(v2d0);
                                    ScarQw4StepMetrics cm, mm;
                                    if (scar_qw4_cpu_prefill_tokens(ce2k, seq320, 320u, 0u, cl.data(), &cm) == 0 &&
                                        scar_qw4_metal_prefill_tokens(me2k, seq320, 320u, 0u, ml.data(), &mm) == 0 &&
                                        mm.delta_bytes == 0) {
                                        r2048_cos = scar_test_cos_strict_f64(cl.data(), ml.data(), v2d0);
                                        r2048_ok  = (scar_isfinite_f64(r2048_cos) && r2048_cos > 0.99999);
                                    }
                                }
                                if (me2k) scar_qw4_metal_close(me2k);
                                if (ce2k) scar_qw4_cpu_close(ce2k);
                            }

                            /* (2) K=3 ScarRingBank (Ctx[8,PROMOTE] + Tool[8,PROMOTE] + Think[8,EPHEMERAL]) parity + clear + v2 */
                            if (r2048_ok) {
                                ScarQw4EngineConfig c3 = cfg27;
                                c3.ring_len       = 24u;
                                c3.biorth_slots   = 8u;
                                c3.sink_len       = 2u;
                                c3.num_ring_banks = 3u;
                                c3.ring_banks[0]  = {  0u, 8u, SCAR_QW4_BANK_PROMOTE,   0u };
                                c3.ring_banks[1]  = {  8u, 8u, SCAR_QW4_BANK_PROMOTE,   0u };
                                c3.ring_banks[2]  = { 16u, 8u, SCAR_QW4_BANK_EPHEMERAL, 0u };
                                ScarQw4CpuEngine*   ce3 = nullptr;
                                ScarQw4MetalEngine* me3 = nullptr;
                                if (scar_qw4_cpu_open(f_mod.path, f_eng.path, f_bpe.path, nullptr, &c3, &ce3) == 0 &&
                                    scar_qw4_metal_open(f_mod.path, f_eng.path, f_bpe.path, nullptr, &c3, &me3) == 0) {
                                    bool step_all_ok = (scar_qw4_metal_bank_clear_mask(me3, 1u << 3) != 0);
                                    std::vector<float> cl(v2d0), ml(v2d0);
                                    /* Interleaved routed writes across Bank 0 (14x), Bank 1 (10x), Bank 2 (10x) */
                                    for (uint32_t i = 0u; i < 34u && step_all_ok; ++i) {
                                        uint32_t bank = (i < 10u) ? 2u : ((i < 24u) ? 0u : 1u);
                                        uint32_t flg  = (bank << SCAR_QW4_STEP_ROUTE_SHIFT);
                                        uint32_t tok  = 5u + ((i * 11u) % 95u);
                                        ScarQw4StepMetrics cm, mm;
                                        if (scar_qw4_cpu_step_token_ex(ce3, tok, flg, cl.data(), &cm) != 0 ||
                                            scar_qw4_metal_step_token_ex(me3, tok, flg, ml.data(), &mm) != 0 ||
                                            mm.delta_bytes != 0) {
                                            step_all_ok = false;
                                            break;
                                        }
                                        double cs = scar_test_cos_strict_f64(cl.data(), ml.data(), v2d0);
                                        if (!scar_isfinite_f64(cs)) { step_all_ok = false; break; }
                                        if (cs < k3_min_cos) k3_min_cos = cs;
                                    }
                                    k3_parity_ok = (step_all_ok && k3_min_cos > 0.9999);

                                    /* Bank 2 selective clear parity */
                                    if (k3_parity_ok) {
                                        ScarQw4StepMetrics cm, mm;
                                        if (scar_qw4_cpu_bank_clear_mask(ce3, 1u << 2) == 0 &&
                                            scar_qw4_metal_bank_clear_mask(me3, 1u << 2) == 0 &&
                                            scar_qw4_cpu_step_token_ex(ce3, 41u, 0u, cl.data(), &cm) == 0 &&
                                            scar_qw4_metal_step_token_ex(me3, 41u, 0u, ml.data(), &mm) == 0 &&
                                            mm.delta_bytes == 0) {
                                            k3_clr_cos = scar_test_cos_strict_f64(cl.data(), ml.data(), v2d0);
                                            k3_clr_ok  = (scar_isfinite_f64(k3_clr_cos) && k3_clr_cos > 0.9999);
                                        }
                                    }

                                    /* Cross-backend SCARQW4S v2 round-trip: save Metal -> load CPU & save CPU -> load Metal */
                                    if (k3_clr_ok) {
                                        size_t ssz = scar_qw4_metal_state_snapshot_bytes(me3);
                                        std::vector<uint8_t> sm_buf(ssz, 0u), sc_buf(ssz, 0u);
                                        size_t wr_m = 0u, wr_c = 0u;
                                        std::vector<float> lg_m_ref(v2d0), lg_m_loaded(v2d0), lg_c_loaded(v2d0);
                                        ScarQw4StepMetrics mref, mld, cld;
                                        if (ssz == scar_qw4_cpu_state_snapshot_bytes(ce3) &&
                                            scar_qw4_metal_save_state_mem(me3, sm_buf.data(), ssz, &wr_m) == 0 && wr_m == ssz &&
                                            scar_qw4_cpu_save_state_mem(ce3, sc_buf.data(), ssz, &wr_c) == 0 && wr_c == ssz &&
                                            scar_qw4_metal_step_token_ex(me3, 55u, 0u, lg_m_ref.data(), &mref) == 0 &&
                                            scar_qw4_metal_reset_state(me3) == 0 &&
                                            scar_qw4_metal_load_state_mem(me3, sc_buf.data(), wr_c, 1) == 0 &&
                                            scar_qw4_metal_step_token_ex(me3, 55u, 0u, lg_m_loaded.data(), &mld) == 0 &&
                                            scar_qw4_cpu_reset_state(ce3) == 0 &&
                                            scar_qw4_cpu_load_state_mem(ce3, sm_buf.data(), wr_m, 1) == 0 &&
                                            scar_qw4_cpu_step_token_ex(ce3, 55u, 0u, lg_c_loaded.data(), &cld) == 0) {
                                            k3_v2_cos = scar_test_cos_strict_f64(lg_m_ref.data(), lg_c_loaded.data(), v2d0);
                                            double c_ml = scar_test_cos_strict_f64(lg_m_ref.data(), lg_m_loaded.data(), v2d0);
                                            k3_v2_ok = (scar_isfinite_f64(k3_v2_cos) && k3_v2_cos > 0.9999 &&
                                                        scar_isfinite_f64(c_ml) && c_ml > 0.9999);
                                        }
                                    }

                                    /* (3) Wave 2D-1: Metal agent profile (K=3) routed cached prefill + SCARQW4P v2 disk hit parity */
                                    if (k3_v2_ok) {
                                        char p_m2d1_dir[512];
                                        bool m2d1_ok = false;
                                        if (scar_fmt_tmp_path(p_m2d1_dir, sizeof(p_m2d1_dir), "scar_g27q_2d1_%d", (int)getpid()) == 0) {
                                            (void)rmdir(p_m2d1_dir);
                                            ScarQw4BackendOps m_ops = {}, c_ops = {};
                                            if (scar_qw4_backend_init_metal(me3, &m_ops) == 0 &&
                                                scar_qw4_backend_init_cpu(ce3, &c_ops) == 0) {
                                                uint32_t rtoks[28];
                                                uint8_t  rids[28];
                                                for (uint32_t i = 0u; i < 28u; ++i) {
                                                    rtoks[i] = 6u + ((i * 9u) % 90u);
                                                    rids[i]  = (i >= 10u && i < 20u) ? 1u : 0u;
                                                }
                                                ScarQw4PrefixCache* mpc = scar_qw4_prefix_cache_create(4u, 32ULL * 1024ULL * 1024ULL);
                                                if (mpc != nullptr &&
                                                    scar_qw4_prefix_cache_attach_disk_dir(
                                                        mpc, p_m2d1_dir, 4u, 64ULL * 1024ULL * 1024ULL,
                                                        m_ops.state_geom_hash(m_ops.ctx),
                                                        m_ops.uscar_fingerprint(m_ops.ctx),
                                                        m_ops.state_snapshot_bytes(m_ops.ctx)) == 0) {
                                                    ScarQw4PrefillResult mpf1 = {}, mpf2 = {}, cpf1 = {};
                                                    if (scar_qw4_cached_prefill_routed(&m_ops, mpc, rtoks, rids, nullptr, 28u, 10u, 22u, &mpf1) == 0 &&
                                                        scar_qw4_cached_prefill_routed(&c_ops, nullptr, rtoks, rids, nullptr, 28u, 0u, 0u, &cpf1) == 0 &&
                                                        mpf1.last_metrics.delta_bytes == 0) {
                                                        /* Warm-restart Metal SCARQW4P v2 disk reload */
                                                        scar_qw4_prefix_cache_destroy(mpc);
                                                        mpc = scar_qw4_prefix_cache_create(4u, 32ULL * 1024ULL * 1024ULL);
                                                        ScarQw4PrefixCacheStats mst = {};
                                                        if (mpc != nullptr &&
                                                            scar_qw4_prefix_cache_attach_disk_dir(
                                                                mpc, p_m2d1_dir, 4u, 64ULL * 1024ULL * 1024ULL,
                                                                m_ops.state_geom_hash(m_ops.ctx),
                                                                m_ops.uscar_fingerprint(m_ops.ctx),
                                                                m_ops.state_snapshot_bytes(m_ops.ctx)) == 0 &&
                                                            scar_qw4_cached_prefill_routed(&m_ops, mpc, rtoks, rids, nullptr, 28u, 10u, 22u, &mpf2) == 0 &&
                                                            scar_qw4_prefix_cache_get_stats(mpc, &mst) == 0 &&
                                                            mst.disk_hits == 1ULL &&
                                                            mpf2.cached_prefix_tokens == 22u &&
                                                            mpf2.last_metrics.chosen_token == mpf1.last_metrics.chosen_token &&
                                                            mpf2.last_metrics.delta_bytes == 0) {
                                                            std::vector<float> lm_k3(v2d0), lc_k3(v2d0);
                                                            ScarQw4StepMetrics mm_k3 = {}, cm_k3 = {};
                                                            if (scar_qw4_metal_step_token_ex(me3, 45u, 0u, lm_k3.data(), &mm_k3) == 0 &&
                                                                scar_qw4_cpu_step_token_ex(ce3, 45u, 0u, lc_k3.data(), &cm_k3) == 0) {
                                                                double c2d1 = scar_test_cos_strict_f64(lm_k3.data(), lc_k3.data(), v2d0);
                                                                m2d1_ok = (scar_isfinite_f64(c2d1) && c2d1 > 0.9999);
                                                            }
                                                        }
                                                    }
                                                }
                                                if (mpc != nullptr) {
                                                    (void)scar_qw4_prefix_cache_purge(mpc, 0, 0, 0ULL, 0ULL);
                                                    scar_qw4_prefix_cache_destroy(mpc);
                                                }
                                            }
                                            (void)rmdir(p_m2d1_dir);
                                        }
                                        if (!m2d1_ok) k3_v2_ok = false;
                                    }
                                }
                                if (me3) scar_qw4_metal_close(me3);
                                if (ce3) scar_qw4_cpu_close(ce3);
                            }
                            wave2d0_ok = (r2048_ok && k3_parity_ok && k3_clr_ok && k3_v2_ok);
                            if (!wave2d0_ok) {
                                fprintf(stderr, "  [Gate 27q Wave 2D-0 Metal detail] r2048=%d(%.6f) k3=%d(%.6f) clr=%d(%.6f) v2=%d(%.6f)\n",
                                        r2048_ok?1:0, r2048_cos, k3_parity_ok?1:0, k3_min_cos,
                                        k3_clr_ok?1:0, k3_clr_cos, k3_v2_ok?1:0, k3_v2_cos);
                            }
                        }

                        /* Gate 27r (Wave 2D-2): Metal vs CPU parity for --ring-profile agent-pro (K=5) + --ring-fp16
                         * (GoalPin freeze+spill, ArtifactRing wrapped 3-reversal supersede, DiagRing wipe,
                         * cross-backend SCARQW4S v2 round-trip & SCARQW4P v3 warm restart, delta_bytes == 0!) */
                        bool wave2d2_ok = false;
                        {
                            double cos_ap_step = 0.0, cos_ap_v2 = 0.0, cos_ap_v3 = 0.0;
                            ScarQw4ModelInfo info2d2 = {};
                            (void)scar_qw4_metal_get_info(m27, &info2d2);
                            const size_t v2d2 = (size_t)info2d2.vocab_size;
                            ScarQw4EngineConfig c5 = cfg27;
                            c5.ring_len     = 32u;
                            c5.biorth_slots = 8u;
                            c5.sink_len     = 2u;
                            c5.ring_fp16    = 1;
                            if (v2d2 > 0u && scar_qw4_apply_ring_profile(&c5, SCAR_QW4_RING_PROFILE_AGENT_PRO) == 0) {
                                ScarQw4CpuEngine*   ce5 = nullptr;
                                ScarQw4MetalEngine* me5 = nullptr;
                                if (scar_qw4_cpu_open(f_mod.path, f_eng.path, f_bpe.path, nullptr, &c5, &ce5) == 0 &&
                                    scar_qw4_metal_open(f_mod.path, f_eng.path, f_bpe.path, nullptr, &c5, &me5) == 0) {
                                    bool ok_steps = (scar_qw4_metal_bank_set_tag(me5, 0u, 0x123u, 0) != 0);
                                    const uint32_t tagA = 0xAA11AA11u, tagB = 0xBB22BB22u;
                                    std::vector<float> cl(v2d2), ml(v2d2);
                                    ScarQw4StepMetrics cm = {}, mm = {};
                                    /* GoalPin spill + ArtifactRing wrap + DiagRing + ThinkRing + wrapped 3-reversal supersede */
                                    for (uint32_t i = 0u; i < 6u && ok_steps; ++i) {
                                        if (scar_qw4_cpu_step_token_ex(ce5, 8u + i, 3u << SCAR_QW4_STEP_ROUTE_SHIFT, nullptr, &cm) != 0 ||
                                            scar_qw4_metal_step_token_ex(me5, 8u + i, 3u << SCAR_QW4_STEP_ROUTE_SHIFT, nullptr, &mm) != 0 ||
                                            mm.delta_bytes != 0) ok_steps = false;
                                    }
                                    for (uint32_t i = 0u; i < 12u && ok_steps; ++i) {
                                        uint32_t tg = ((i % 3u) == 0u) ? tagA : tagB;
                                        if (scar_qw4_cpu_bank_set_tag(ce5, 1u, tg, 0) != 0 ||
                                            scar_qw4_metal_bank_set_tag(me5, 1u, tg, 0) != 0 ||
                                            scar_qw4_cpu_step_token_ex(ce5, 20u + i, 1u << SCAR_QW4_STEP_ROUTE_SHIFT, nullptr, &cm) != 0 ||
                                            scar_qw4_metal_step_token_ex(me5, 20u + i, 1u << SCAR_QW4_STEP_ROUTE_SHIFT, nullptr, &mm) != 0 ||
                                            mm.delta_bytes != 0) ok_steps = false;
                                    }
                                    if (ok_steps) {
                                        ok_steps = (scar_qw4_cpu_bank_set_tag(ce5, 1u, tagA, 1) == 0 &&
                                                    scar_qw4_metal_bank_set_tag(me5, 1u, tagA, 1) == 0 &&
                                                    scar_qw4_cpu_bank_set_tag(ce5, 1u, 0u, 0) == 0 &&
                                                    scar_qw4_metal_bank_set_tag(me5, 1u, 0u, 0) == 0 &&
                                                    scar_qw4_cpu_step_token_ex(ce5, 42u, 2u << SCAR_QW4_STEP_ROUTE_SHIFT, nullptr, &cm) == 0 &&
                                                    scar_qw4_metal_step_token_ex(me5, 42u, 2u << SCAR_QW4_STEP_ROUTE_SHIFT, nullptr, &mm) == 0 &&
                                                    scar_qw4_cpu_bank_clear_mask(ce5, 1u << 2) == 0 &&
                                                    scar_qw4_metal_bank_clear_mask(me5, 1u << 2) == 0 &&
                                                    scar_qw4_cpu_step_token_ex(ce5, 49u, 0u, cl.data(), &cm) == 0 &&
                                                    scar_qw4_metal_step_token_ex(me5, 49u, 0u, ml.data(), &mm) == 0 &&
                                                    mm.delta_bytes == 0);
                                        if (ok_steps) {
                                            cos_ap_step = scar_test_cos_strict_f64(cl.data(), ml.data(), v2d2);
                                            ok_steps = (scar_isfinite_f64(cos_ap_step) && cos_ap_step > 0.9999);
                                        }
                                    }
                                    /* Cross-backend SCARQW4S v2 (RING_FP16 | HAS_RING_TAG) round-trip */
                                    bool ok_v2 = false;
                                    if (ok_steps) {
                                        size_t ssz = scar_qw4_metal_state_snapshot_bytes(me5);
                                        std::vector<uint8_t> sm(ssz, 0u), sc(ssz, 0u);
                                        size_t wrm = 0u, wrc = 0u;
                                        std::vector<float> lm_r(v2d2), lm_l(v2d2), lc_l(v2d2);
                                        if (ssz == scar_qw4_cpu_state_snapshot_bytes(ce5) &&
                                            scar_qw4_metal_save_state_mem(me5, sm.data(), ssz, &wrm) == 0 && wrm == ssz &&
                                            scar_qw4_cpu_save_state_mem(ce5, sc.data(), ssz, &wrc) == 0 && wrc == ssz &&
                                            scar_qw4_metal_step_token_ex(me5, 58u, 0u, lm_r.data(), &mm) == 0 &&
                                            scar_qw4_metal_reset_state(me5) == 0 &&
                                            scar_qw4_metal_load_state_mem(me5, sc.data(), wrc, 1) == 0 &&
                                            scar_qw4_metal_step_token_ex(me5, 58u, 0u, lm_l.data(), &mm) == 0 &&
                                            scar_qw4_cpu_reset_state(ce5) == 0 &&
                                            scar_qw4_cpu_load_state_mem(ce5, sm.data(), wrm, 1) == 0 &&
                                            scar_qw4_cpu_step_token_ex(ce5, 58u, 0u, lc_l.data(), &cm) == 0) {
                                            cos_ap_v2 = scar_test_cos_strict_f64(lm_r.data(), lc_l.data(), v2d2);
                                            double c_ml = scar_test_cos_strict_f64(lm_r.data(), lm_l.data(), v2d2);
                                            ok_v2 = (scar_isfinite_f64(cos_ap_v2) && cos_ap_v2 > 0.9999 &&
                                                     scar_isfinite_f64(c_ml) && c_ml > 0.9999);
                                        }
                                    }
                                    /* Metal SCARQW4P v3 routed prefill + disk warm-restart parity */
                                    bool ok_v3 = false;
                                    if (ok_v2) {
                                        char p_m2d2_dir[512];
                                        if (scar_fmt_tmp_path(p_m2d2_dir, sizeof(p_m2d2_dir), "scar_g27r_2d2_%d", (int)getpid()) == 0) {
                                            (void)rmdir(p_m2d2_dir);
                                            ScarQw4BackendOps m_ops5 = {}, c_ops5 = {};
                                            if (scar_qw4_backend_init_metal(me5, &m_ops5) == 0 &&
                                                scar_qw4_backend_init_cpu(ce5, &c_ops5) == 0) {
                                                uint32_t rtoks[32];
                                                uint8_t  rids[32];
                                                uint32_t rtags[32];
                                                for (uint32_t i = 0u; i < 32u; ++i) {
                                                    rtoks[i] = 6u + ((i * 7u) % 90u);
                                                    rids[i]  = 0u;
                                                    rtags[i] = 0u;
                                                }
                                                /* GoalPin [4..7], Artifact tagA [8..12], Artifact tagB [13..16], Diag [17..19], Artifact tagA supersede [20..23], Diag wipe [24..25] */
                                                for (uint32_t i = 4u; i < 8u; ++i)   rids[i] = 3u;
                                                for (uint32_t i = 8u; i < 13u; ++i)  { rids[i] = (uint8_t)(1u | (i == 8u ? SCAR_QW4_ROUTE_SUPERSEDE_BEFORE : 0u)); rtags[i] = tagA; }
                                                for (uint32_t i = 13u; i < 17u; ++i) { rids[i] = (uint8_t)(1u | (i == 13u ? SCAR_QW4_ROUTE_SUPERSEDE_BEFORE : 0u)); rtags[i] = tagB; }
                                                for (uint32_t i = 17u; i < 20u; ++i) rids[i] = (uint8_t)(2u | (i == 17u ? SCAR_QW4_ROUTE_CLEAR_BEFORE : 0u));
                                                for (uint32_t i = 20u; i < 24u; ++i) { rids[i] = (uint8_t)(1u | (i == 20u ? SCAR_QW4_ROUTE_SUPERSEDE_BEFORE : 0u)); rtags[i] = tagA; }
                                                for (uint32_t i = 24u; i < 26u; ++i) rids[i] = (uint8_t)(2u | (i == 24u ? SCAR_QW4_ROUTE_CLEAR_BEFORE : 0u));

                                                ScarQw4PrefixCache* mpc5 = scar_qw4_prefix_cache_create(4u, 32ULL * 1024ULL * 1024ULL);
                                                if (mpc5 != nullptr &&
                                                    scar_qw4_prefix_cache_attach_disk_dir(
                                                        mpc5, p_m2d2_dir, 4u, 64ULL * 1024ULL * 1024ULL,
                                                        m_ops5.state_geom_hash(m_ops5.ctx),
                                                        m_ops5.uscar_fingerprint(m_ops5.ctx),
                                                        m_ops5.state_snapshot_bytes(m_ops5.ctx)) == 0) {
                                                    ScarQw4PrefillResult mp1 = {}, mp2 = {}, cp1 = {};
                                                    if (scar_qw4_cached_prefill_routed(&m_ops5, mpc5, rtoks, rids, rtags, 32u, 4u, 28u, &mp1) == 0 &&
                                                        scar_qw4_cached_prefill_routed(&c_ops5, nullptr, rtoks, rids, rtags, 32u, 0u, 0u, &cp1) == 0 &&
                                                        mp1.last_metrics.delta_bytes == 0) {
                                                        scar_qw4_prefix_cache_destroy(mpc5);
                                                        mpc5 = scar_qw4_prefix_cache_create(4u, 32ULL * 1024ULL * 1024ULL);
                                                        ScarQw4PrefixCacheStats mst5 = {};
                                                        if (mpc5 != nullptr &&
                                                            scar_qw4_prefix_cache_attach_disk_dir(
                                                                mpc5, p_m2d2_dir, 4u, 64ULL * 1024ULL * 1024ULL,
                                                                m_ops5.state_geom_hash(m_ops5.ctx),
                                                                m_ops5.uscar_fingerprint(m_ops5.ctx),
                                                                m_ops5.state_snapshot_bytes(m_ops5.ctx)) == 0 &&
                                                            scar_qw4_cached_prefill_routed(&m_ops5, mpc5, rtoks, rids, rtags, 32u, 4u, 28u, &mp2) == 0 &&
                                                            scar_qw4_prefix_cache_get_stats(mpc5, &mst5) == 0 &&
                                                            mst5.disk_hits == 1ULL &&
                                                            mp2.cached_prefix_tokens == 28u &&
                                                            mp2.last_metrics.chosen_token == mp1.last_metrics.chosen_token &&
                                                            mp2.last_metrics.delta_bytes == 0) {
                                                            std::vector<float> lm5(v2d2), lc5(v2d2);
                                                            if (scar_qw4_metal_step_token_ex(me5, 63u, 0u, lm5.data(), &mm) == 0 &&
                                                                scar_qw4_cpu_step_token_ex(ce5, 63u, 0u, lc5.data(), &cm) == 0) {
                                                                cos_ap_v3 = scar_test_cos_strict_f64(lm5.data(), lc5.data(), v2d2);
                                                                ok_v3 = (scar_isfinite_f64(cos_ap_v3) && cos_ap_v3 > 0.9999);
                                                            }
                                                        }
                                                    }
                                                }
                                                if (mpc5 != nullptr) {
                                                    (void)scar_qw4_prefix_cache_purge(mpc5, 0, 0, 0ULL, 0ULL);
                                                    scar_qw4_prefix_cache_destroy(mpc5);
                                                }
                                            }
                                            (void)rmdir(p_m2d2_dir);
                                        }
                                    }
                                    wave2d2_ok = (ok_steps && ok_v2 && ok_v3);
                                }
                                if (me5) scar_qw4_metal_close(me5);
                                if (ce5) scar_qw4_cpu_close(ce5);
                            }
                            if (!wave2d2_ok) {
                                fprintf(stderr, "  [Gate 27r Wave 2D-2 Metal detail] step=%.6f v2=%.6f v3=%.6f\n",
                                        cos_ap_step, cos_ap_v2, cos_ap_v3);
                            }
                        }

                        /* Gate 27s (Wave 2D-3): Metal vs CPU parity for 2-Zone Elastic Bank-0 + Multi-Bucket Biorth (kb=2,4)
                         * + Zero-Sync m_8 Auto-Temp + Reactive Anti-Loop + cross-backend SCARQW4S v2 round-trip! */
                        bool wave2d3_ok = false;
                        {
                            double cos_el_ap = 0.0, cos_el_v2 = 0.0, cos_el_k1 = 0.0;
                            float m8_cpu = 0.0f, m8_mtl = 0.0f;
                            ScarQw4ModelInfo info2d3 = {};
                            (void)scar_qw4_metal_get_info(m27, &info2d3);
                            const size_t v2d3 = (size_t)info2d3.vocab_size;

                            /* (a) agent-pro (K=5) + ring_fp16 + ring_elastic + biorth_buckets=2 + auto_cap_gain=1.5 + reactive */
                            bool ok_ap = false;
                            ScarQw4EngineConfig c3 = cfg27;
                            c3.ring_len           = 64u;
                            c3.biorth_slots       = 16u;
                            c3.biorth_buckets     = 2u;
                            c3.sink_len           = 2u;
                            c3.ring_fp16          = 1;
                            c3.ring_elastic       = 1;
                            c3.auto_cap_gain      = 1.5f;
                            c3.reactive_anti_loop = 1;
                            if (v2d3 > 0u && scar_qw4_apply_ring_profile(&c3, SCAR_QW4_RING_PROFILE_AGENT_PRO) == 0) {
                                ScarQw4CpuEngine*   ce3 = nullptr;
                                ScarQw4MetalEngine* me3 = nullptr;
                                if (scar_qw4_cpu_open(f_mod.path, f_eng.path, f_bpe.path, nullptr, &c3, &ce3) == 0 &&
                                    scar_qw4_metal_open(f_mod.path, f_eng.path, f_bpe.path, nullptr, &c3, &me3) == 0) {
                                    std::vector<float> cl(v2d3), ml(v2d3);
                                    ScarQw4StepMetrics cm = {}, mm = {};
                                    bool steps_ok = true;
                                    /* 42 steps triggering sinks + elastic Bank-0 evictions + multi-bucket Biorth + reactive cycle */
                                    for (uint32_t i = 0u; i < 42u && steps_ok; ++i) {
                                        uint32_t tok = (i >= 36u) ? (10u + (i & 1u)) : (6u + ((i * 7u) % 80u));
                                        uint32_t sf  = (i < 4u) ? (3u << SCAR_QW4_STEP_ROUTE_SHIFT) : 0u;
                                        if (scar_qw4_cpu_step_token_ex(ce3, tok, sf, (i == 41u) ? cl.data() : nullptr, &cm) != 0 ||
                                            scar_qw4_metal_step_token_ex(me3, tok, sf, (i == 41u) ? ml.data() : nullptr, &mm) != 0 ||
                                            mm.delta_bytes != 0 || !scar_isfinite_f32(mm.cap_margin_m8) || mm.cap_margin_m8 < 0.0f) {
                                            steps_ok = false;
                                        }
                                    }
                                    if (steps_ok) {
                                        m8_cpu = cm.cap_margin_m8;
                                        m8_mtl = mm.cap_margin_m8;
                                        cos_el_ap = scar_test_cos_strict_f64(cl.data(), ml.data(), v2d3);
                                        steps_ok = (scar_isfinite_f64(cos_el_ap) && cos_el_ap > 0.9999 &&
                                                    fabsf(m8_cpu - m8_mtl) <= 1.0e-3f);
                                    }
                                    if (steps_ok) {
                                        size_t ssz = scar_qw4_metal_state_snapshot_bytes(me3);
                                        std::vector<uint8_t> sm(ssz, 0u), sc(ssz, 0u);
                                        size_t wrm = 0u, wrc = 0u;
                                        std::vector<float> lm_r(v2d3), lm_l(v2d3), lc_l(v2d3);
                                        if (ssz == scar_qw4_cpu_state_snapshot_bytes(ce3) &&
                                            scar_qw4_metal_save_state_mem(me3, sm.data(), ssz, &wrm) == 0 && wrm == ssz &&
                                            scar_qw4_cpu_save_state_mem(ce3, sc.data(), ssz, &wrc) == 0 && wrc == ssz &&
                                            scar_qw4_metal_step_token_ex(me3, 51u, 0u, lm_r.data(), &mm) == 0 &&
                                            scar_qw4_metal_reset_state(me3) == 0 &&
                                            scar_qw4_metal_load_state_mem(me3, sc.data(), wrc, 1) == 0 &&
                                            scar_qw4_metal_step_token_ex(me3, 51u, 0u, lm_l.data(), &mm) == 0 &&
                                            scar_qw4_cpu_reset_state(ce3) == 0 &&
                                            scar_qw4_cpu_load_state_mem(ce3, sm.data(), wrm, 1) == 0 &&
                                            scar_qw4_cpu_step_token_ex(ce3, 51u, 0u, lc_l.data(), &cm) == 0) {
                                            cos_el_v2 = scar_test_cos_strict_f64(lm_r.data(), lc_l.data(), v2d3);
                                            double c_ml = scar_test_cos_strict_f64(lm_r.data(), lm_l.data(), v2d3);
                                            ok_ap = (scar_isfinite_f64(cos_el_v2) && cos_el_v2 > 0.9999 &&
                                                     scar_isfinite_f64(c_ml) && c_ml > 0.9999);
                                        }
                                    }
                                }
                                if (me3) scar_qw4_metal_close(me3);
                                if (ce3) scar_qw4_cpu_close(ce3);
                            }

                            /* (b) Single-bank (nb=1) --ring-elastic + --biorth-buckets 4 parity */
                            bool ok_k1 = false;
                            if (ok_ap) {
                                ScarQw4EngineConfig ck1 = cfg27;
                                ck1.ring_len       = 24u;
                                ck1.biorth_slots   = 16u;
                                ck1.biorth_buckets = 4u;
                                ck1.sink_len       = 2u;
                                ck1.ring_elastic   = 1;
                                ck1.auto_cap_gain  = 0.0f;
                                ScarQw4CpuEngine*   cek = nullptr;
                                ScarQw4MetalEngine* mek = nullptr;
                                if (scar_qw4_cpu_open(f_mod.path, f_eng.path, f_bpe.path, nullptr, &ck1, &cek) == 0 &&
                                    scar_qw4_metal_open(f_mod.path, f_eng.path, f_bpe.path, nullptr, &ck1, &mek) == 0) {
                                    std::vector<float> cl(v2d3), ml(v2d3);
                                    ScarQw4StepMetrics cm = {}, mm = {};
                                    bool st_ok = true;
                                    for (uint32_t i = 0u; i < 40u && st_ok; ++i) {
                                        uint32_t tok = 5u + ((i * 13u) % 85u);
                                        if (scar_qw4_cpu_step_token_ex(cek, tok, 0u, (i == 39u) ? cl.data() : nullptr, &cm) != 0 ||
                                            scar_qw4_metal_step_token_ex(mek, tok, 0u, (i == 39u) ? ml.data() : nullptr, &mm) != 0 ||
                                            mm.delta_bytes != 0 || mm.cap_margin_m8 != 0.0f) {
                                            st_ok = false;
                                        }
                                    }
                                    if (st_ok) {
                                        cos_el_k1 = scar_test_cos_strict_f64(cl.data(), ml.data(), v2d3);
                                        ok_k1 = (scar_isfinite_f64(cos_el_k1) && cos_el_k1 > 0.9999);
                                    }
                                }
                                if (mek) scar_qw4_metal_close(mek);
                                if (cek) scar_qw4_cpu_close(cek);
                            }

                            wave2d3_ok = (ok_ap && ok_k1);
                            if (!wave2d3_ok) {
                                fprintf(stderr, "  [Gate 27s Wave 2D-3 Metal detail] ap=%.6f v2=%.6f k1=%.6f m8=(%.4f vs %.4f)\n",
                                        cos_el_ap, cos_el_v2, cos_el_k1, m8_cpu, m8_mtl);
                            }
                        }

                        /* Gate 27t (Wave 2D-4): 2-Level MasterCtrlRing Cauchy-Schwarz 0.0-ULP exact pruning + lazy UMA rebuild */
                        bool wave2d4_ok = false;
                        {
                            ScarQw4ModelInfo info2d4 = {};
                            (void)scar_qw4_metal_get_info(m27, &info2d4);
                            const uint32_t v2d4 = info2d4.vocab_size;
                            uint64_t mtl_pruned = 0ULL, cpu_pruned = 0ULL;
                            double cos_mc = 0.0, cos_xload = 0.0, cos_ap4 = 0.0;
                            bool ok_single = false, ok_ap4 = false;

                            ScarQw4EngineConfig ch0 = cfg27;
                            ch0.ring_len         = 128u;
                            ch0.sink_len         = 4u;
                            ch0.biorth_slots     = 16u;
                            ch0.so2_phase_dim    = 0u;
                            ch0.scache_ring_beta = 4.0f;
                            ch0.hier_prune       = 0;
                            ScarQw4EngineConfig ch1 = ch0;
                            ch1.hier_prune       = 1;

                            ScarQw4CpuEngine   *ce0 = nullptr, *ce1 = nullptr;
                            ScarQw4MetalEngine *me0 = nullptr, *me1 = nullptr;
                            if (v2d4 > 0u &&
                                scar_qw4_cpu_open(f_mod.path, f_eng.path, f_bpe.path, nullptr, &ch0, &ce0) == 0 &&
                                scar_qw4_cpu_open(f_mod.path, f_eng.path, f_bpe.path, nullptr, &ch1, &ce1) == 0 &&
                                scar_qw4_metal_open(f_mod.path, f_eng.path, f_bpe.path, nullptr, &ch0, &me0) == 0 &&
                                scar_qw4_metal_open(f_mod.path, f_eng.path, f_bpe.path, nullptr, &ch1, &me1) == 0) {
                                std::vector<float> lc0(v2d4, 0.0f), lc1(v2d4, 0.0f), lm0(v2d4, 0.0f), lm1(v2d4, 0.0f);
                                ScarQw4StepMetrics mc0 = {}, mc1 = {}, mm0 = {}, mm1 = {};
                                bool st_ok = (scar_qw4_metal_state_geom_hash(me0) == scar_qw4_metal_state_geom_hash(me1));
                                for (uint32_t i = 0u; i < 140u && st_ok; ++i) {
                                    uint32_t blk_id = (i >> 5u) & 3u;
                                    uint32_t tok = (blk_id == 0u) ? 7u : ((blk_id == 1u) ? 29u : ((blk_id == 2u) ? 67u : 101u));
                                    bool need_lg = (i == 139u);
                                    if (scar_qw4_cpu_step_token_ex(ce0, tok, 0u, need_lg ? lc0.data() : nullptr, &mc0) != 0 ||
                                        scar_qw4_cpu_step_token_ex(ce1, tok, 0u, need_lg ? lc1.data() : nullptr, &mc1) != 0 ||
                                        scar_qw4_metal_step_token_ex(me0, tok, 0u, need_lg ? lm0.data() : nullptr, &mm0) != 0 ||
                                        scar_qw4_metal_step_token_ex(me1, tok, 0u, need_lg ? lm1.data() : nullptr, &mm1) != 0 ||
                                        mm0.delta_bytes != 0 || mm1.delta_bytes != 0 || mm0.hier_pruned_blocks != 0u) {
                                        st_ok = false;
                                    }
                                    mtl_pruned += (uint64_t)mm1.hier_pruned_blocks;
                                    cpu_pruned += (uint64_t)mc1.hier_pruned_blocks;
                                }
                                if (st_ok) {
                                    cos_mc = scar_test_cos_strict_f64(lc1.data(), lm1.data(), v2d4);
                                    bool exact_cpu = (memcmp(lc0.data(), lc1.data(), (size_t)v2d4 * sizeof(float)) == 0);
                                    bool exact_mtl = (memcmp(lm0.data(), lm1.data(), (size_t)v2d4 * sizeof(float)) == 0);
                                    st_ok = (exact_cpu && exact_mtl && mtl_pruned > 0ULL && cpu_pruned > 0ULL &&
                                             scar_isfinite_f64(cos_mc) && cos_mc > 0.9999);
                                }
                                /* Cross-load SCARQW4S v2 from CPU(hier=0) -> Metal(hier=1) triggering UMA lazy rebuild */
                                if (st_ok) {
                                    size_t ssz = scar_qw4_cpu_state_snapshot_bytes(ce0);
                                    std::vector<uint8_t> snap(ssz, 0u);
                                    size_t wr = 0u;
                                    std::vector<float> lc_n(v2d4, 0.0f), lm_n(v2d4, 0.0f);
                                    if (scar_qw4_cpu_save_state_mem(ce0, snap.data(), ssz, &wr) == 0 && wr == ssz &&
                                        scar_qw4_metal_reset_state(me1) == 0 &&
                                        scar_qw4_metal_load_state_mem(me1, snap.data(), wr, 1) == 0 &&
                                        scar_qw4_cpu_step_token_ex(ce0, 31u, 0u, lc_n.data(), &mc0) == 0 &&
                                        scar_qw4_metal_step_token_ex(me1, 31u, 0u, lm_n.data(), &mm1) == 0 &&
                                        mm1.delta_bytes == 0) {
                                        cos_xload = scar_test_cos_strict_f64(lc_n.data(), lm_n.data(), v2d4);
                                        ok_single = (scar_isfinite_f64(cos_xload) && cos_xload > 0.9999);
                                    }
                                }
                            }
                            if (ce0) scar_qw4_cpu_close(ce0);
                            if (ce1) scar_qw4_cpu_close(ce1);
                            if (me0) scar_qw4_metal_close(me0);
                            if (me1) scar_qw4_metal_close(me1);

                            /* Full stack: agent-pro + ring_fp16 + ring_elastic + kb=2 + hier_prune + SUPERSEDE + CLEAR */
                            if (ok_single) {
                                ScarQw4EngineConfig cap4 = cfg27;
                                cap4.ring_len         = 160u;
                                cap4.sink_len         = 4u;
                                cap4.biorth_slots     = 16u;
                                cap4.biorth_buckets   = 2u;
                                cap4.ring_fp16        = 1;
                                cap4.ring_elastic     = 1;
                                cap4.scache_ring_beta = 3.0f;
                                cap4.hier_prune       = 1;
                                ScarQw4CpuEngine*   cea = nullptr;
                                ScarQw4MetalEngine* mea = nullptr;
                                if (scar_qw4_apply_ring_profile(&cap4, SCAR_QW4_RING_PROFILE_AGENT_PRO) == 0 &&
                                    scar_qw4_cpu_open(f_mod.path, f_eng.path, f_bpe.path, nullptr, &cap4, &cea) == 0 &&
                                    scar_qw4_metal_open(f_mod.path, f_eng.path, f_bpe.path, nullptr, &cap4, &mea) == 0) {
                                    std::vector<float> lca(v2d4, 0.0f), lma(v2d4, 0.0f);
                                    ScarQw4StepMetrics mca = {}, mma = {};
                                    bool sa_ok = (scar_qw4_cpu_bank_set_tag(cea, 1u, 0xB2u, 0) == 0 &&
                                                  scar_qw4_metal_bank_set_tag(mea, 1u, 0xB2u, 0) == 0);
                                    for (uint32_t i = 0u; i < 96u && sa_ok; ++i) {
                                        uint32_t bank = (i < 36u) ? 1u : ((i < 52u) ? 2u : 0u);
                                        if (i == 36u) {
                                            sa_ok = (scar_qw4_cpu_bank_set_tag(cea, 1u, 0xB2u, 1) == 0 &&
                                                     scar_qw4_metal_bank_set_tag(mea, 1u, 0xB2u, 1) == 0);
                                        }
                                        if (i == 52u) {
                                            sa_ok = (scar_qw4_cpu_bank_clear_mask(cea, 1u << 2) == 0 &&
                                                     scar_qw4_metal_bank_clear_mask(mea, 1u << 2) == 0);
                                        }
                                        uint32_t tok = 7u + ((i * 13u) % (v2d4 - 10u));
                                        uint32_t sf  = bank << SCAR_QW4_STEP_ROUTE_SHIFT;
                                        if (sa_ok &&
                                            (scar_qw4_cpu_step_token_ex(cea, tok, sf, (i == 95u) ? lca.data() : nullptr, &mca) != 0 ||
                                             scar_qw4_metal_step_token_ex(mea, tok, sf, (i == 95u) ? lma.data() : nullptr, &mma) != 0 ||
                                             mma.delta_bytes != 0)) {
                                            sa_ok = false;
                                        }
                                    }
                                    if (sa_ok) {
                                        cos_ap4 = scar_test_cos_strict_f64(lca.data(), lma.data(), v2d4);
                                        ok_ap4 = (scar_isfinite_f64(cos_ap4) && cos_ap4 > 0.9999);
                                    }
                                }
                                if (mea) scar_qw4_metal_close(mea);
                                if (cea) scar_qw4_cpu_close(cea);
                            }

                            /* R1-P0 regression: non-multiple-of-32 ring_len=48 (tail slots 32..47) 0.0-ULP exact on Metal */
                            bool ok_rl48 = false;
                            if (ok_single && ok_ap4) {
                                ScarQw4EngineConfig c48_0 = cfg27;
                                c48_0.ring_len         = 48u;
                                c48_0.sink_len         = 2u;
                                c48_0.biorth_slots     = 8u;
                                c48_0.so2_phase_dim    = 0u;
                                c48_0.scache_ring_beta = 4.0f;
                                c48_0.hier_prune       = 0;
                                ScarQw4EngineConfig c48_1 = c48_0;
                                c48_1.hier_prune       = 1;
                                ScarQw4MetalEngine *m48_0 = nullptr, *m48_1 = nullptr;
                                if (scar_qw4_metal_open(f_mod.path, f_eng.path, f_bpe.path, nullptr, &c48_0, &m48_0) == 0 &&
                                    scar_qw4_metal_open(f_mod.path, f_eng.path, f_bpe.path, nullptr, &c48_1, &m48_1) == 0) {
                                    std::vector<float> l0(v2d4, 0.0f), l1(v2d4, 0.0f);
                                    ScarQw4StepMetrics s0 = {}, s1 = {};
                                    bool r48_ok = true;
                                    for (uint32_t i = 0u; i < 64u && r48_ok; ++i) {
                                        uint32_t tok = (i < 32u) ? 7u : 101u;
                                        bool nlg = (i == 47u || i == 63u);
                                        if (scar_qw4_metal_step_token_ex(m48_0, tok, 0u, nlg ? l0.data() : nullptr, &s0) != 0 ||
                                            scar_qw4_metal_step_token_ex(m48_1, tok, 0u, nlg ? l1.data() : nullptr, &s1) != 0 ||
                                            s1.delta_bytes != 0 ||
                                            (nlg && memcmp(l0.data(), l1.data(), (size_t)v2d4 * sizeof(float)) != 0)) {
                                            r48_ok = false;
                                        }
                                    }
                                    ok_rl48 = r48_ok;
                                }
                                if (m48_0) scar_qw4_metal_close(m48_0);
                                if (m48_1) scar_qw4_metal_close(m48_1);
                            }

                            wave2d4_ok = (ok_single && ok_ap4 && ok_rl48);
                            if (!wave2d4_ok) {
                                fprintf(stderr, "  [Gate 27t Wave 2D-4 Metal detail] cos_mc=%.6f xload=%.6f ap4=%.6f pruned=(mtl:%llu cpu:%llu)\n",
                                        cos_mc, cos_xload, cos_ap4,
                                        (unsigned long long)mtl_pruned, (unsigned long long)cpu_pruned);
                            }
                        }

                        /* Gate 27u (Wave 2E-2): kb=8 Walsh-Rademacher + per-KV-head surp_h + squared Behrens-Scharf energy
                         * + SCARQW4S v2 kb=8 cross-load (Metal == CPU parity >= 0.9999, delta_bytes == 0). */
                        bool wave2e2_ok = false;
                        {
                            ScarQw4ModelInfo info2e2 = {};
                            (void)scar_qw4_metal_get_info(m27, &info2e2);
                            const uint32_t v2e2 = info2e2.vocab_size;
                            ScarQw4EngineConfig c8 = cfg27;
                            c8.ring_len       = 32u;
                            c8.sink_len       = 2u;
                            c8.biorth_slots   = 64u;
                            c8.biorth_buckets = 8u;
                            c8.ring_fp16      = 1;
                            c8.ring_elastic   = 1;
                            c8.surp_thresh    = 0.01f;
                            ScarQw4CpuEngine*   c_e2 = nullptr;
                            ScarQw4MetalEngine* m_e2 = nullptr;
                            double min_cos_2e2 = 1.0, cos_xload_2e2 = 0.0;
                            if (v2e2 > 4u &&
                                scar_qw4_cpu_open(f_mod.path, f_eng.path, f_bpe.path, nullptr, &c8, &c_e2) == 0 &&
                                scar_qw4_metal_open(f_mod.path, f_eng.path, f_bpe.path, nullptr, &c8, &m_e2) == 0) {
                                bool ok_run = true;
                                std::vector<float> lc8(v2e2, 0.0f), lm8(v2e2, 0.0f);
                                uint32_t pfx8[160];
                                uint32_t mod_v = (v2e2 > 102u) ? 100u : (v2e2 - 2u);
                                for (uint32_t i = 0u; i < 160u; ++i) {
                                    uint64_t h = scar_core_splitmix64((uint64_t)(i + 17u) * 0x9E3779B97F4A7C15ULL);
                                    pfx8[i] = 2u + (uint32_t)(h % mod_v);
                                }
                                ScarQw4StepMetrics mc8 = {}, mm8 = {};
                                if (scar_qw4_cpu_prefill_tokens(c_e2, pfx8, 160u, 0u, lc8.data(), &mc8) != 0 ||
                                    scar_qw4_metal_prefill_tokens(m_e2, pfx8, 160u, 0u, lm8.data(), &mm8) != 0 ||
                                    mm8.delta_bytes != 0) {
                                    ok_run = false;
                                } else {
                                    double cs = scar_test_cos_strict_f64(lc8.data(), lm8.data(), v2e2);
                                    if (!scar_isfinite_f64(cs) || cs < min_cos_2e2) min_cos_2e2 = cs;
                                }
                                for (uint32_t s = 0u; ok_run && s < 6u; ++s) {
                                    uint32_t tok = 2u + ((s * 19u) % mod_v);
                                    if (scar_qw4_cpu_step_token(c_e2, tok, lc8.data(), &mc8) != 0 ||
                                        scar_qw4_metal_step_token(m_e2, tok, lm8.data(), &mm8) != 0 ||
                                        mm8.delta_bytes != 0) {
                                        ok_run = false;
                                    } else {
                                        double cs = scar_test_cos_strict_f64(lc8.data(), lm8.data(), v2e2);
                                        if (!scar_isfinite_f64(cs) || cs < min_cos_2e2) min_cos_2e2 = cs;
                                    }
                                }
                                /* Cross-load SCARQW4S v2 (kb=8) from Metal -> CPU and verify step parity! */
                                if (ok_run) {
                                    size_t ssz = scar_qw4_metal_state_snapshot_bytes(m_e2);
                                    std::vector<uint8_t> sbuf(ssz, 0u);
                                    size_t swr = 0u;
                                    ScarQw4StateHeaderV1 sh8;
                                    if (ssz > 0u &&
                                        scar_qw4_metal_save_state_mem(m_e2, sbuf.data(), sbuf.size(), &swr) == 0 &&
                                        scar_qw4_state_validate_buf(sbuf.data(), swr, 1, &sh8) == 0 &&
                                        scar_qw4_state_v2_biorth_buckets(sh8.reserved[0]) == 8u &&
                                        scar_qw4_cpu_load_state_mem(c_e2, sbuf.data(), swr, 1) == 0 &&
                                        scar_qw4_cpu_step_token(c_e2, 2u + (39u % mod_v), lc8.data(), &mc8) == 0 &&
                                        scar_qw4_metal_step_token(m_e2, 2u + (39u % mod_v), lm8.data(), &mm8) == 0 &&
                                        mm8.delta_bytes == 0) {
                                        cos_xload_2e2 = scar_test_cos_strict_f64(lc8.data(), lm8.data(), v2e2);
                                    }
                                }
                                wave2e2_ok = (ok_run && scar_isfinite_f64(min_cos_2e2) && min_cos_2e2 > 0.9999 &&
                                              scar_isfinite_f64(cos_xload_2e2) && cos_xload_2e2 > 0.9999);
                                if (!wave2e2_ok) {
                                    fprintf(stderr, "  [Gate 27u Wave 2E-2 Metal detail] ok_run=%d min_cos=%.6f xload=%.6f\n",
                                            ok_run ? 1 : 0, min_cos_2e2, cos_xload_2e2);
                                }
                            }
                            if (c_e2) scar_qw4_cpu_close(c_e2);
                            if (m_e2) scar_qw4_metal_close(m_e2);
                        }

                        /* Gate 27v (Wave 2E-3): Layer-First Super-Chunked Metal Prefill (B_super=128 vs 2048, 0.0-ULP memcmp==0,
                         * S3-FIFO active-layer pinned_layer_idx reducing cache_misses, pool_slots<E fallback, norm_in_off, env fail-closed). */
                        bool wave2e3_ok = false;
                        {
                            ScarQw4ModelInfo info2e3 = {};
                            (void)scar_qw4_metal_get_info(m27, &info2e3);
                            const uint32_t v2e3 = info2e3.vocab_size;
                            const uint32_t cnt257 = 257u; /* 128 + 128 + 1: exercises multi-micro-chunk offsets + B_m=1 tail */
                            std::vector<uint32_t> p257(cnt257);
                            for (uint32_t i = 0u; i < cnt257; ++i) {
                                uint64_t h = scar_core_splitmix64((uint64_t)(i + 31u) * 0x9E3779B97F4A7C15ULL);
                                p257[i] = 2u + (uint32_t)(h % ((v2e3 > 66u) ? 64u : (v2e3 - 2u)));
                            }
                            ScarQw4EngineConfig c_lf = cfg27;
                            c_lf.ring_len       = 64u;
                            c_lf.sink_len       = 2u;
                            c_lf.biorth_slots   = 32u;
                            c_lf.biorth_buckets = 4u;
                            c_lf.ring_fp16      = 1;
                            c_lf.surp_thresh    = 0.01f;

                            auto check_super_pair = [&](const char* mod_p, const char* eng_p, const char* bpe_p,
                                                        const char* usc_p, int lru_budget_mb, int lru_max_slots,
                                                        bool require_fewer_misses, uint64_t* out_m128, uint64_t* out_m2048) -> bool {
                                ScarQw4MetalEngine *m128 = nullptr, *m2048 = nullptr;
                                if (lru_budget_mb > 0) {
                                    char bbuf[16], sbuf[16];
                                    snprintf(bbuf, sizeof(bbuf), "%d", lru_budget_mb);
                                    setenv("SCAR_METAL_MOE_LRU_BUDGET_MB", bbuf, 1);
                                    setenv("SCAR_METAL_MOE_SLAB_STREAM", "0", 1); /* Wave 2H-1: isolate S3-FIFO LRU misses at S=257 >= 128 */
                                    if (lru_max_slots > 0) {
                                        snprintf(sbuf, sizeof(sbuf), "%d", lru_max_slots);
                                        setenv("SCAR_METAL_MOE_LRU_MAX_SLOTS", sbuf, 1);
                                    } else {
                                        unsetenv("SCAR_METAL_MOE_LRU_MAX_SLOTS");
                                    }
                                } else {
                                    unsetenv("SCAR_METAL_MOE_LRU_BUDGET_MB");
                                    unsetenv("SCAR_METAL_MOE_LRU_MAX_SLOTS");
                                    unsetenv("SCAR_METAL_MOE_SLAB_STREAM");
                                }
                                setenv("SCAR_METAL_PREFILL_SUPER_BATCH", "128", 1);
                                int rc1 = scar_qw4_metal_open(mod_p, eng_p, bpe_p, usc_p, &c_lf, &m128);
                                setenv("SCAR_METAL_PREFILL_SUPER_BATCH", "2048", 1);
                                int rc2 = scar_qw4_metal_open(mod_p, eng_p, bpe_p, usc_p, &c_lf, &m2048);
                                unsetenv("SCAR_METAL_PREFILL_SUPER_BATCH");
                                unsetenv("SCAR_METAL_MOE_LRU_BUDGET_MB");
                                unsetenv("SCAR_METAL_MOE_LRU_MAX_SLOTS");
                                unsetenv("SCAR_METAL_MOE_SLAB_STREAM");

                                bool ok_p = false;
                                if (rc1 == 0 && rc2 == 0 && m128 != nullptr && m2048 != nullptr) {
                                    std::vector<float> l128(v2e3, 0.0f), l2048(v2e3, 0.0f);
                                    std::vector<float> d128(v2e3, 0.0f), d2048(v2e3, 0.0f);
                                    ScarQw4StepMetrics sm1 = {}, sm2 = {}, dm1 = {}, dm2 = {};
                                    ScarQw4MetalLruStats ls1 = {}, ls2 = {};
                                    if (scar_qw4_metal_prefill_tokens(m128,  p257.data(), cnt257, 0u, l128.data(),  &sm1) == 0 &&
                                        scar_qw4_metal_prefill_tokens(m2048, p257.data(), cnt257, 0u, l2048.data(), &sm2) == 0 &&
                                        scar_qw4_metal_get_lru_stats(m128, &ls1) == 0 &&
                                        scar_qw4_metal_get_lru_stats(m2048, &ls2) == 0 &&
                                        sm1.delta_bytes == 0 && sm2.delta_bytes == 0 &&
                                        sm1.step_idx == cnt257 - 1u && sm2.step_idx == cnt257 - 1u &&
                                        sm1.chosen_token == sm2.chosen_token &&
                                        sm1.uscar_hits == sm2.uscar_hits &&
                                        sm1.batch_uscar_hits == sm2.batch_uscar_hits &&
                                        memcmp(l128.data(), l2048.data(), (size_t)v2e3 * sizeof(float)) == 0 &&
                                        scar_qw4_metal_step_token(m128,  p257[7], d128.data(),  &dm1) == 0 &&
                                        scar_qw4_metal_step_token(m2048, p257[7], d2048.data(), &dm2) == 0 &&
                                        dm1.delta_bytes == 0 && dm2.delta_bytes == 0 &&
                                        dm1.chosen_token == dm2.chosen_token &&
                                        memcmp(d128.data(), d2048.data(), (size_t)v2e3 * sizeof(float)) == 0) {
                                        if (out_m128)  *out_m128  = ls1.cache_misses;
                                        if (out_m2048) *out_m2048 = ls2.cache_misses;
                                        ok_p = !require_fewer_misses || (ls2.enabled == 1u && ls2.cache_misses < ls1.cache_misses);
                                    }
                                }
                                if (m2048) scar_qw4_metal_close(m2048);
                                if (m128)  scar_qw4_metal_close(m128);
                                return ok_p;
                            };

                            uint64_t m128_lru = 0ULL, m2048_lru = 0ULL;
                            /* 27v-1: Full Zero-Copy (with HC + PLE/Engram + .uscar v2) 0.0-ULP memcmp == 0 */
                            bool ok_zc   = (v2e3 > 4u) && check_super_pair(f_mod.path, f_eng.path, f_bpe.path, f_usc.path, 0, 0, false, nullptr, nullptr);
                            /* 27v-2: Budgeted MoE LRU (pool_slots=5 -> s_cap=1 < E=4 & < 2*E=8): 0.0-ULP AND strictly fewer misses! */
                            bool ok_lru5 = ok_zc && check_super_pair(f_mod.path, f_eng.path, f_bpe.path, f_usc.path, 1, 5, true, &m128_lru, &m2048_lru);
                            /* 27v-3: Tight Budgeted MoE LRU fallback (pool_slots=2 < E=4, s_cap=0): 0.0-ULP zero-deadlock fallback */
                            bool ok_lru2 = ok_lru5 && check_super_pair(f_mod.path, f_eng.path, f_bpe.path, f_usc.path, 1, 2, false, nullptr, nullptr);

                            /* 27v-4: Norm-less + HC-less fixture (norm_in == d_batch_h_state @ norm_in_off > 0) in Full-ZC + MoE LRU */
                            bool ok_nohcn = false;
                            if (ok_lru2) {
                                ScopedTempFile f_nh_m("g27v_nh", ".qw4.scar");
                                ScopedTempFile f_nh_e("g27v_nh", ".eng.scar");
                                ScopedTempFile f_nh_b("g27v_nh", ".bpe.scar");
                                if (scar_test_qw4_build_full_fixture_custom(
                                        f_nh_m.path, f_nh_e.path, f_nh_b.path, nullptr, nullptr,
                                        SCAR_TEST_QW4_FIX_NO_HC_NO_NORM, 64u, 2u, 2) == 0) {
                                    ok_nohcn =
                                        check_super_pair(f_nh_m.path, f_nh_e.path, f_nh_b.path, nullptr, 0, 0, false, nullptr, nullptr) &&
                                        check_super_pair(f_nh_m.path, f_nh_e.path, f_nh_b.path, nullptr, 1, 5, true, nullptr, nullptr);
                                }
                            }

                            /* 27v-5: Fail-closed invalid SCAR_METAL_PREFILL_SUPER_BATCH env values */
                            bool ok_env = ok_nohcn;
                            const char* bad_sb[5] = { "0", "64", "130", "16384", "abc" };
                            for (int bi = 0; ok_env && bi < 5; ++bi) {
                                setenv("SCAR_METAL_PREFILL_SUPER_BATCH", bad_sb[bi], 1);
                                ScarQw4MetalEngine* mbad = nullptr;
                                int rcb = scar_qw4_metal_open(f_mod.path, f_eng.path, f_bpe.path, nullptr, &c_lf, &mbad);
                                unsetenv("SCAR_METAL_PREFILL_SUPER_BATCH");
                                if (mbad) scar_qw4_metal_close(mbad);
                                if (rcb == 0) ok_env = false;
                            }
                            unsetenv("SCAR_METAL_PREFILL_SUPER_BATCH");

                            wave2e3_ok = (ok_zc && ok_lru5 && ok_lru2 && ok_nohcn && ok_env);
                            if (!wave2e3_ok) {
                                fprintf(stderr, "  [Gate 27v Wave 2E-3 Metal detail] zc=%d lru5=%d(m128=%llu m2048=%llu) lru2=%d nohcn=%d env=%d\n",
                                        ok_zc?1:0, ok_lru5?1:0, (unsigned long long)m128_lru, (unsigned long long)m2048_lru,
                                        ok_lru2?1:0, ok_nohcn?1:0, ok_env?1:0);
                            }
                        }

                        /* Gate 27w (Wave 2F-1): Default F_NOCACHE direct_io_active==1 vs SCAR_METAL_MOE_DIRECT_IO=0,
                         * offset-sorted split-blob read tasks 0.0-ULP parity, & parallel Engram decode (S=32 >= 16) 0.0-ULP! */
                        bool wave2f1_ok = false;
                        if (wave2e3_ok) {
                            ScarQw4EngineConfig c_2f1;
                            scar_qw4_default_engine_config(&c_2f1);
                            c_2f1.ring_len     = 32u;
                            c_2f1.biorth_slots = 8u;
                            c_2f1.sink_len     = 2u;
                            c_2f1.verify_crc   = 0;

                            ScopedTempFile f_sp_m("g27w_sp", ".qw4.scar");
                            ScopedTempFile f_sp_e("g27w_sp", ".eng.scar");
                            ScopedTempFile f_sp_b("g27w_sp", ".bpe.scar");
                            bool ok_sp = (scar_test_qw4_build_full_fixture_custom(
                                              f_sp_m.path, f_sp_e.path, f_sp_b.path, nullptr, nullptr,
                                              SCAR_TEST_QW4_FIX_SPLIT_MOE_BLOB, 64u, 2u, 2) == 0);
                            bool ok_dio_def = false, ok_dio_off = false, ok_par_eng = false;
                            if (ok_sp) {
                                /* 27w-1: Unset SCAR_METAL_MOE_DIRECT_IO -> direct_io_active == 1u; =0 -> direct_io_active == 0u;
                                 * S=32 (>= 16 triggers parallel Engram dispatch_apply_f) -> 0.0-ULP memcmp == 0 between both & CPU! */
                                unsetenv("SCAR_METAL_MOE_DIRECT_IO");
                                setenv("SCAR_METAL_MOE_LRU_BUDGET_MB", "1", 1);
                                setenv("SCAR_METAL_MOE_LRU_MAX_SLOTS", "5", 1);
                                ScarQw4MetalEngine* m_def = nullptr;
                                int rc_def = scar_qw4_metal_open(f_sp_m.path, f_sp_e.path, f_sp_b.path, nullptr, &c_2f1, &m_def);

                                setenv("SCAR_METAL_MOE_DIRECT_IO", "0", 1);
                                ScarQw4MetalEngine* m_off = nullptr;
                                int rc_off = scar_qw4_metal_open(f_sp_m.path, f_sp_e.path, f_sp_b.path, nullptr, &c_2f1, &m_off);
                                unsetenv("SCAR_METAL_MOE_DIRECT_IO");
                                unsetenv("SCAR_METAL_MOE_LRU_BUDGET_MB");
                                unsetenv("SCAR_METAL_MOE_LRU_MAX_SLOTS");

                                ScarQw4CpuEngine* c_ref = nullptr;
                                int rc_cpu = scar_qw4_cpu_open(f_sp_m.path, f_sp_e.path, f_sp_b.path, nullptr, &c_2f1, &c_ref);

                                if (rc_def == 0 && rc_off == 0 && rc_cpu == 0 &&
                                    m_def != nullptr && m_off != nullptr && c_ref != nullptr) {
                                    ScarQw4MetalLruStats st_def = {}, st_off = {};
                                    ScarQw4ModelInfo info_2f1 = {};
                                    (void)scar_qw4_metal_get_info(m_def, &info_2f1);
                                    uint32_t v2f1 = info_2f1.vocab_size;
                                    ok_dio_def = (scar_qw4_metal_get_lru_stats(m_def, &st_def) == 0 &&
                                                  st_def.enabled == 1u && st_def.direct_io_active == 1u);
                                    ok_dio_off = (scar_qw4_metal_get_lru_stats(m_off, &st_off) == 0 &&
                                                  st_off.enabled == 1u && st_off.direct_io_active == 0u);
                                    if (ok_dio_def && ok_dio_off && v2f1 > 4u) {
                                        uint32_t toks32[32];
                                        for (uint32_t ti = 0u; ti < 32u; ++ti) toks32[ti] = 3u + (ti * 7u) % (v2f1 - 4u);
                                        std::vector<float> l_def(v2f1, 0.0f), l_off(v2f1, 0.0f), l_cpu(v2f1, 0.0f);
                                        ScarQw4StepMetrics md = {}, mo = {}, mc = {};
                                        if (scar_qw4_metal_prefill_tokens(m_def, toks32, 32u, 0u, l_def.data(), &md) == 0 &&
                                            scar_qw4_metal_prefill_tokens(m_off, toks32, 32u, 0u, l_off.data(), &mo) == 0 &&
                                            scar_qw4_cpu_prefill_tokens(c_ref, toks32, 32u, 0u, l_cpu.data(), &mc) == 0 &&
                                            md.delta_bytes == 0 && mo.delta_bytes == 0 &&
                                            md.chosen_token == mo.chosen_token && md.chosen_token == mc.chosen_token &&
                                            memcmp(l_def.data(), l_off.data(), (size_t)v2f1 * sizeof(float)) == 0 &&
                                            scar_test_cos_strict_f64(l_def.data(), l_cpu.data(), v2f1) > 0.9999) {
                                            ok_par_eng = true;
                                        }
                                    }
                                }
                                if (c_ref) scar_qw4_cpu_close(c_ref);
                                if (m_off) scar_qw4_metal_close(m_off);
                                if (m_def) scar_qw4_metal_close(m_def);
                            }
                            wave2f1_ok = (ok_sp && ok_dio_def && ok_dio_off && ok_par_eng);
                            if (!wave2f1_ok) {
                                fprintf(stderr, "  [Gate 27w Wave 2F-1 Metal detail] sp=%d dio_def=%d dio_off=%d par_eng=%d\n",
                                        ok_sp?1:0, ok_dio_def?1:0, ok_dio_off?1:0, ok_par_eng?1:0);
                            }
                        }

                        /* Gate 27x (Wave 2F-2 / 2J-2): Apple7+ simdgroup_matrix<half,8,8> prefill GEMM fast paths
                         * (k_qw4_block_gemm_i4_sgm, k_qw4_raw_f16_gemm_sgm, k_qw4_moe_group_sort chunk_tm=0/64)
                         * covering FWHT_WIDE=512 + COL_SPIKE_FP16 + odd rows/cols/B + non-default y_stride +
                         * Law-7 extremes (+-FLT_MAX, 1e20, 1e-20, 1e-42, NaN, +-Inf, -0.0, [1.0,1e-10] Holder,
                         * subnormal/huge/G0/NaN/Inf FP16 scales, subnormal/NaN/Inf w_f16, modes 0..3 + alpha). */
                        bool wave2f2_ok = false;
                        if (wave2f1_ok) {
                            id<MTLDevice> dev_x = MTLCreateSystemDefaultDevice();
                            id<MTLCommandQueue> q_x = (dev_x != nil) ? [dev_x newCommandQueue] : nil;
                            const bool hw_sgm = (dev_x != nil && [dev_x supportsFamily:MTLGPUFamilyApple7]);
                            NSMutableArray<NSString*>* req_x = [NSMutableArray arrayWithObjects:
                                @"k_qw4_gemv_prep_tiles", @"k_qw4_block_gemm",
                                @"k_qw4_raw_f16_gemm", @"k_qw4_moe_group_sort", nil];
                            if (hw_sgm) {
                                [req_x addObject:@"k_qw4_block_gemm_i4_sgm"];
                                [req_x addObject:@"k_qw4_raw_f16_gemm_sgm"];
                            }
                            id<MTLLibrary> lib_x = (dev_x != nil) ? scar_metal_load_library_common(
                                dev_x, (const void*)&scar_metal_engine_load_zero_copy, "Gate27x", req_x) : nil;
                            id<MTLComputePipelineState> p_pt  = (lib_x != nil) ? scar_metal_make_pso_common(dev_x, lib_x, "k_qw4_gemv_prep_tiles", "Gate27x") : nil;
                            id<MTLComputePipelineState> p_bg  = (lib_x != nil) ? scar_metal_make_pso_common(dev_x, lib_x, "k_qw4_block_gemm", "Gate27x") : nil;
                            id<MTLComputePipelineState> p_rg  = (lib_x != nil) ? scar_metal_make_pso_common(dev_x, lib_x, "k_qw4_raw_f16_gemm", "Gate27x") : nil;
                            id<MTLComputePipelineState> p_ms  = (lib_x != nil) ? scar_metal_make_pso_common(dev_x, lib_x, "k_qw4_moe_group_sort", "Gate27x") : nil;
                            id<MTLComputePipelineState> p_i4s = (hw_sgm && lib_x != nil) ? scar_metal_make_pso_common(dev_x, lib_x, "k_qw4_block_gemm_i4_sgm", "Gate27x") : nil;
                            id<MTLComputePipelineState> p_f16s = (hw_sgm && lib_x != nil) ? scar_metal_make_pso_common(dev_x, lib_x, "k_qw4_raw_f16_gemm_sgm", "Gate27x") : nil;

                            bool ok_x1 = false, ok_x2 = false, ok_x3 = false, ok_x4 = false, ok_x5 = false;
                            if (q_x != nil && p_pt != nil && p_bg != nil && p_rg != nil && p_ms != nil &&
                                (!hw_sgm || (p_i4s != nil && p_f16s != nil))) {
                                MTLResourceOptions shr = MTLResourceStorageModeShared;
                                id<MTLBuffer> b_dum = [dev_x newBufferWithLength:4096u options:shr];
                                memset([b_dum contents], 0, 4096u);
                                scar_ensure_global_luts();
                                id<MTLBuffer> b_e8  = [dev_x newBufferWithBytes:scar_get_canonical_e8_lut()    length:256u * 8u * sizeof(float) options:shr];
                                id<MTLBuffer> b_d4  = [dev_x newBufferWithBytes:scar_sci_get_default_d4_lut()  length:256u * 4u * sizeof(float) options:shr];
                                id<MTLBuffer> b_s64 = [dev_x newBufferWithBytes:scar_sci_get_default_signs64() length:64u * sizeof(float)       options:shr];

                                auto run_i4_pair = [&](const std::vector<uint8_t>& blob, const ScarGpuBlockGemvParams& gp,
                                                       const std::vector<float>& x_in, uint32_t B_cur, uint32_t y_stride,
                                                       std::vector<float>& y_ref, std::vector<float>& y_sgm) -> bool {
                                    uint32_t pcols = gp.blocks_per_row << 6;
                                    uint32_t tw = scar_core_qw4_gemv_tile_w(gp.subflags2d, gp.fwht_width);
                                    uint32_t nt = pcols / tw;
                                    id<MTLBuffer> b_bl = [dev_x newBufferWithBytes:blob.data() length:blob.size() options:shr];
                                    id<MTLBuffer> b_x  = [dev_x newBufferWithBytes:x_in.data() length:x_in.size() * sizeof(float) options:shr];
                                    id<MTLBuffer> b_xm = [dev_x newBufferWithLength:(size_t)B_cur * pcols * sizeof(float) options:shr];
                                    id<MTLBuffer> b_xe = [dev_x newBufferWithLength:(size_t)B_cur * pcols * sizeof(int32_t) options:shr];
                                    id<MTLBuffer> b_xr = [dev_x newBufferWithLength:(size_t)B_cur * pcols * sizeof(float) options:shr];
                                    id<MTLBuffer> b_te = [dev_x newBufferWithLength:(size_t)B_cur * nt * sizeof(int32_t) options:shr];
                                    id<MTLBuffer> b_yr = [dev_x newBufferWithLength:(size_t)B_cur * y_stride * sizeof(float) options:shr];
                                    id<MTLBuffer> b_ys = [dev_x newBufferWithLength:(size_t)B_cur * y_stride * sizeof(float) options:shr];
                                    memset([b_yr contents], 0, (size_t)B_cur * y_stride * sizeof(float));
                                    memset([b_ys contents], 0, (size_t)B_cur * y_stride * sizeof(float));

                                    id<MTLCommandBuffer> cb = [q_x commandBuffer];
                                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                                    ScarGpuQw4ElemParams ep = {};
                                    ep.dim = pcols; ep.group_dim = nt; ep.mode = 0u; ep.aux0 = B_cur; ep.aux1 = gp.cols;
                                    [enc setComputePipelineState:p_pt];
                                    [enc setBytes:&gp length:sizeof(gp) atIndex:0];
                                    [enc setBuffer:b_bl offset:0 atIndex:1];
                                    [enc setBuffer:b_dum offset:0 atIndex:2];
                                    [enc setBuffer:b_dum offset:0 atIndex:3];
                                    [enc setBuffer:b_x offset:0 atIndex:4];
                                    [enc setBuffer:b_s64 offset:0 atIndex:5];
                                    [enc setBuffer:b_xm offset:0 atIndex:6];
                                    [enc setBuffer:b_xe offset:0 atIndex:7];
                                    [enc setBuffer:b_xr offset:0 atIndex:8];
                                    [enc setBuffer:b_te offset:0 atIndex:9];
                                    [enc setBytes:&ep length:sizeof(ep) atIndex:10];
                                    [enc setBuffer:b_dum offset:0 atIndex:11];
                                    [enc setBuffer:b_dum offset:0 atIndex:12];
                                    [enc setBuffer:b_dum offset:0 atIndex:14];
                                    [enc setBuffer:b_dum offset:0 atIndex:15];
                                    [enc setBuffer:b_dum offset:0 atIndex:16];
                                    [enc dispatchThreadgroups:MTLSizeMake(nt, B_cur, 1) threadsPerThreadgroup:MTLSizeMake(256u, 1, 1)];

                                    ep.aux1 = y_stride;
                                    auto enc_one = [&](id<MTLComputePipelineState> pso, uint32_t rpt, uint32_t tm, id<MTLBuffer> yb) {
                                        [enc setComputePipelineState:pso];
                                        [enc setBytes:&gp length:sizeof(gp) atIndex:0];
                                        [enc setBuffer:b_bl offset:0 atIndex:1];
                                        [enc setBuffer:b_dum offset:0 atIndex:2];
                                        [enc setBuffer:b_dum offset:0 atIndex:3];
                                        [enc setBuffer:b_xm offset:0 atIndex:4];
                                        [enc setBuffer:b_xe offset:0 atIndex:5];
                                        [enc setBuffer:b_xr offset:0 atIndex:6];
                                        [enc setBuffer:b_te offset:0 atIndex:7];
                                        [enc setBuffer:b_dum offset:0 atIndex:8];
                                        [enc setBuffer:b_dum offset:0 atIndex:9];
                                        [enc setBuffer:b_e8 offset:0 atIndex:10];
                                        [enc setBuffer:b_d4 offset:0 atIndex:11];
                                        [enc setBuffer:yb offset:0 atIndex:12];
                                        [enc setBytes:&ep length:sizeof(ep) atIndex:13];
                                        [enc setBuffer:b_dum offset:0 atIndex:14];
                                        [enc setBuffer:b_dum offset:0 atIndex:15];
                                        [enc setBuffer:b_dum offset:0 atIndex:16];
                                        [enc setBuffer:b_dum offset:0 atIndex:17];
                                        [enc setBuffer:b_dum offset:0 atIndex:18];
                                        uint32_t gx = (gp.rows + rpt - 1u) / rpt;
                                        uint32_t gy = (B_cur + tm - 1u) / tm;
                                        [enc dispatchThreadgroups:MTLSizeMake(gx, gy, 1) threadsPerThreadgroup:MTLSizeMake(128u, 1, 1)];
                                    };
                                    enc_one(p_bg, SCAR_QW4_GEMM_ROWS_PER_TG, SCAR_QW4_GEMM_TM, b_yr);
                                    enc_one(hw_sgm ? p_i4s : p_bg,
                                            hw_sgm ? SCAR_QW4_SGM_ROWS_PER_TG : SCAR_QW4_GEMM_ROWS_PER_TG,
                                            hw_sgm ? SCAR_QW4_SGM_TM : SCAR_QW4_GEMM_TM, b_ys);
                                    [enc endEncoding];
                                    if (scar_metal_commit_and_wait_common(cb, -1) != 0) return false;
                                    y_ref.assign((const float*)[b_yr contents], (const float*)[b_yr contents] + (size_t)B_cur * y_stride);
                                    y_sgm.assign((const float*)[b_ys contents], (const float*)[b_ys contents] + (size_t)B_cur * y_stride);
                                    return true;
                                };

                                /* 27x-1: FWHT_WIDE=512 + 4 COL_SPIKE_FP16 + odd rows=33, B=37, y_stride=40 */
                                {
                                    const uint32_t R1 = 33u, C1 = 512u, B1 = 37u, YS1 = 40u;
                                    std::vector<float> w1(R1 * C1);
                                    for (size_t i = 0u; i < w1.size(); ++i) {
                                        float v = 0.08f * sinf((float)((i * 17u) % 251u)) + 0.03f * cosf((float)((i * 31u) % 199u));
                                        if ((i % C1) == 13u || (i % C1) == 211u) v *= 10.0f;
                                        w1[i] = v;
                                    }
                                    ScarSci2DExtConfig ec1;
                                    scar_sci2d_default_ext_config(&ec1, SCAR_SCI2D_CODEC_INT4_BLK64);
                                    ec1.use_fp16_scales = 1u; ec1.use_fwht_wide = 1u; ec1.num_col_spikes = 4u;
                                    size_t need1 = scar_sci2d_encode_extended_to_buf(w1.data(), R1, C1, &ec1, nullptr, 0u);
                                    std::vector<uint8_t> bl1(need1);
                                    ScarBlockViewV6 bv1;
                                    if (need1 > 0u &&
                                        scar_sci2d_encode_extended_to_buf(w1.data(), R1, C1, &ec1, bl1.data(), need1) == need1 &&
                                        scar_block_view_v6_bind(bl1.data(), bl1.size(), 0, &bv1) == 0) {
                                        ScarGpuBlockGemvParams gp1 = {};
                                        gp1.rows = R1; gp1.cols = C1; gp1.blocks_per_row = bv1.blocks_per_row;
                                        gp1.codec_mode = bv1.hdr.codec_mode; gp1.subflags2d = bv1.subflags2d;
                                        gp1.fwht_width = bv1.fwht_width; gp1.num_col_spikes = ec1.num_col_spikes;
                                        gp1.codes_offset  = (uint32_t)(bv1.codes_u8 - bl1.data());
                                        gp1.scales_offset = (uint32_t)(bv1.block_scales - bl1.data());
                                        gp1.deq_offset    = (uint32_t)(bv1.row_m_f16 - bl1.data());
                                        gp1.spikes_offset = (uint32_t)(bv1.col_spike_ids - bl1.data());
                                        std::vector<float> x1(B1 * C1);
                                        for (size_t i = 0u; i < x1.size(); ++i) x1[i] = 0.5f * cosf((float)((i * 23u) % 307u));
                                        std::vector<float> yr1, ys1;
                                        if (run_i4_pair(bl1, gp1, x1, B1, YS1, yr1, ys1)) {
                                            bool pad_zero = true, fin = true;
                                            std::vector<float> cr, cs;
                                            for (uint32_t b = 0u; b < B1; ++b) {
                                                for (uint32_t r = 0u; r < R1; ++r) {
                                                    float a = yr1[b * YS1 + r], d = ys1[b * YS1 + r];
                                                    if (!isfinite(a) || !isfinite(d)) fin = false;
                                                    cr.push_back(a); cs.push_back(d);
                                                }
                                                for (uint32_t r = R1; r < YS1; ++r) {
                                                    if (ys1[b * YS1 + r] != 0.0f) pad_zero = false;
                                                }
                                            }
                                            ok_x1 = fin && pad_zero && (scar_test_cos_strict_f64(cr.data(), cs.data(), cr.size()) > 0.99999);
                                        }
                                    }
                                }

                                /* 27x-2 & 27x-3: Law-7 mixed adversarial chunk (B=32: +-FLT_MAX, 1e20, 1e-20, 1e-42, NaN, +-Inf, -0.0,
                                 * cross-tile 1e20/1e-20, [1.0,1e-10] Holder attack) + adversarial FP16_SCALES (subnorm, 65504, G0 -1, NaN, Inf, -0.0) */
                                {
                                    const uint32_t R2 = 33u, C2 = 128u, B2 = 32u;
                                    std::vector<float> w2(R2 * C2, 0.0f);
                                    for (uint32_t r = 0u; r < R2; ++r) {
                                        for (uint32_t c = 0u; c < C2; ++c) {
                                            w2[r * C2 + c] = 0.25f * sinf((float)((r * 13u + c * 7u + 1u) % 97u));
                                        }
                                    }
                                    /* Row 0: w[0,0]=0, w[0,1]=+1.0 (for [1.0, 1e-10] Holder attack!) */
                                    for (uint32_t c = 0u; c < C2; ++c) w2[0u * C2 + c] = (c == 1u) ? 1.0f : 0.0f;
                                    ScarSci2DExtConfig ec2;
                                    scar_sci2d_default_ext_config(&ec2, SCAR_SCI2D_CODEC_INT4_BLK64);
                                    ec2.use_fp16_scales = 1u; ec2.use_fwht_wide = 0u; ec2.num_col_spikes = 2u;
                                    size_t need2 = scar_sci2d_encode_extended_to_buf(w2.data(), R2, C2, &ec2, nullptr, 0u);
                                    std::vector<uint8_t> bl2(need2);
                                    ScarBlockViewV6 bv2;
                                    if (need2 > 0u &&
                                        scar_sci2d_encode_extended_to_buf(w2.data(), R2, C2, &ec2, bl2.data(), need2) == need2 &&
                                        scar_block_view_v6_bind(bl2.data(), bl2.size(), 0, &bv2) == 0) {
                                        ScarGpuBlockGemvParams gp2 = {};
                                        gp2.rows = R2; gp2.cols = C2; gp2.blocks_per_row = bv2.blocks_per_row;
                                        gp2.codec_mode = bv2.hdr.codec_mode; gp2.subflags2d = bv2.subflags2d;
                                        gp2.fwht_width = bv2.fwht_width; gp2.num_col_spikes = ec2.num_col_spikes;
                                        gp2.codes_offset  = (uint32_t)(bv2.codes_u8 - bl2.data());
                                        gp2.scales_offset = (uint32_t)(bv2.block_scales - bl2.data());
                                        gp2.deq_offset    = (uint32_t)(bv2.row_m_f16 - bl2.data());
                                        gp2.spikes_offset = (uint32_t)(bv2.col_spike_ids - bl2.data());

                                        std::vector<float> x2(B2 * C2, 0.0f);
                                        for (uint32_t b = 0u; b < B2; ++b) {
                                            for (uint32_t c = 0u; c < C2; ++c) x2[b * C2 + c] = 0.3f * cosf((float)(b * 11u + c * 5u));
                                        }
                                        /* Token 0: Holder attack [1.0, 1e-10, 0..] */
                                        for (uint32_t c = 0u; c < C2; ++c) x2[0u * C2 + c] = 0.0f;
                                        x2[0u * C2 + 0u] = 1.0f; x2[0u * C2 + 1u] = 1.0e-10f;
                                        /* Token 1: cross-tile 1e20 vs 1e-20 */
                                        for (uint32_t c = 0u; c < 64u; ++c) x2[1u * C2 + c] = 1.0e20f * ((c & 1u) ? -1.0f : 1.0f);
                                        for (uint32_t c = 64u; c < C2; ++c) x2[1u * C2 + c] = 1.0e-20f;
                                        /* Token 2: subnormal 1e-42 */
                                        for (uint32_t c = 0u; c < C2; ++c) x2[2u * C2 + c] = 1.0e-42f;
                                        /* Token 3: +-FLT_MAX */
                                        for (uint32_t c = 0u; c < C2; ++c) x2[3u * C2 + c] = (c & 1u) ? -FLT_MAX : FLT_MAX;
                                        /* Token 4: NaN / +-Inf / -0.0 */
                                        x2[4u * C2 + 0u] = NAN; x2[4u * C2 + 1u] = INFINITY;
                                        x2[4u * C2 + 2u] = -INFINITY; x2[4u * C2 + 3u] = -0.0f;
                                        /* Token 5: all-zero */
                                        for (uint32_t c = 0u; c < C2; ++c) x2[5u * C2 + c] = 0.0f;
                                        /* Token 6 (Blocker-3): [1.0, 2.682209e-7] = 4.5 * 2^-24 (FP16 subnormal 11.1% trap) */
                                        for (uint32_t c = 0u; c < C2; ++c) x2[6u * C2 + c] = 0.0f;
                                        x2[6u * C2 + 0u] = 1.0f; x2[6u * C2 + 1u] = 2.682209e-7f;
                                        /* Token 7 (Blocker-2): [1e30, 1e-16] FP32 post-scale underflow trap */
                                        for (uint32_t c = 0u; c < C2; ++c) x2[7u * C2 + c] = 0.0f;
                                        x2[7u * C2 + 0u] = 1.0e30f; x2[7u * C2 + 1u] = 1.0e-16f;
                                        /* Token 8 (Blocker-2): [1e20, 1e-20] AGX FTZ trap */
                                        for (uint32_t c = 0u; c < C2; ++c) x2[8u * C2 + c] = 0.0f;
                                        x2[8u * C2 + 0u] = 1.0e20f; x2[8u * C2 + 1u] = 1.0e-20f;

                                        auto check_i4_per_tok = [&](const std::vector<float>& yr, const std::vector<float>& ys) -> bool {
                                            for (uint32_t b = 0u; b < B2; ++b) {
                                                double sum_r2 = 0.0, max_d = 0.0;
                                                for (uint32_t r = 0u; r < R2; ++r) {
                                                    float a = yr[b * R2 + r], d = ys[b * R2 + r];
                                                    if (!isfinite(a) || !isfinite(d)) return false;
                                                    double da = (double)a, dd = fabs((double)a - (double)d);
                                                    sum_r2 += da * da;
                                                    if (dd > max_d) max_d = dd;
                                                }
                                                double rms = sqrt(sum_r2 / (double)R2);
                                                if (rms == 0.0) {
                                                    if (max_d != 0.0) return false;
                                                } else if (rms < 1e-6) {
                                                    /* Cold 2^E path (subnormals 1e-42 & Holder [1.0,1e-10]): exact match (<= 2 subnormal ULPs)! */
                                                    if (max_d > 1e-3 * rms + 2.0 * (double)FLT_TRUE_MIN) return false;
                                                } else {
                                                    /* Normal / +-FLT_MAX / 1e20: strict per-token cosine & RMS-normalized L_inf */
                                                    double c_tok = scar_test_cos_strict_f64(yr.data() + b * R2, ys.data() + b * R2, R2);
                                                    if (!(c_tok > 0.9999) || max_d > 1.5e-2 * rms) return false;
                                                }
                                            }
                                            return true;
                                        };
                                        std::vector<float> yr2, ys2;
                                        if (run_i4_pair(bl2, gp2, x2, B2, R2, yr2, ys2)) {
                                            bool all_ok = check_i4_per_tok(yr2, ys2);
                                            /* Verify Holder attack [1.0, 1e-10] & Blocker-3 [1.0, 2.682e-7] on row 0 are exact! */
                                            if (!(fabsf(yr2[0]) > 1e-12f && fabsf(ys2[0] - yr2[0]) <= 1e-5f * fabsf(yr2[0]))) all_ok = false;
                                            if (!(fabsf(yr2[6u * R2]) > 1e-8f && fabsf(ys2[6u * R2] - yr2[6u * R2]) <= 1e-4f * fabsf(yr2[6u * R2]))) all_ok = false;
                                            ok_x2 = all_ok;
                                        }

                                        /* 27x-3: Patch adversarial FP16 scales into bl2 copy (subnormal, 65504, G0 -1.0, NaN, +Inf, -0.0) */
                                        std::vector<uint8_t> bl3 = bl2;
                                        const uint16_t adv_sc[6] = { 0x0001u, 0x7BFFu, 0xBC00u, 0x7E00u, 0x7C00u, 0x8000u };
                                        for (uint32_t r = 0u; r < 6u; ++r) {
                                            size_t off_s = (size_t)gp2.scales_offset + (size_t)(r * gp2.blocks_per_row) * 2u;
                                            memcpy(bl3.data() + off_s, &adv_sc[r], 2u);
                                        }
                                        std::vector<float> yr3, ys3;
                                        if (run_i4_pair(bl3, gp2, x2, B2, R2, yr3, ys3)) {
                                            ok_x3 = check_i4_per_tok(yr3, ys3);
                                        }
                                    }
                                }

                                /* 27x-4: k_qw4_raw_f16_gemm_sgm across modes 0..3 + use_alpha + odd rows/cols + subnorm/NaN/Inf w_f16 + Law-7 x */
                                {
                                    bool f16_ok = true;
                                    const uint32_t test_rc[3][2] = { {1u, 4u}, {5u, 12u}, {33u, 36u} };
                                    for (int tc = 0; tc < 3 && f16_ok; ++tc) {
                                        const uint32_t Rf = test_rc[tc][0], Cf = test_rc[tc][1], Bf = 35u, YSf = Rf + 5u;
                                        std::vector<uint16_t> wf(Rf * Cf);
                                        for (size_t i = 0u; i < wf.size(); ++i) {
                                            wf[i] = scar_f32_to_f16_bits(0.15f * sinf((float)(i * 7u + 3u)));
                                        }
                                        /* Inject FP16 subnormal (0x0001), NaN (0x7E00), +Inf (0x7C00), [0, 1.0] Holder row & isolated subnorm row */
                                        if (Cf >= 4u) {
                                            wf[0] = 0x0000u; wf[1] = 0x3C00u; /* row 0: [0, 1.0, ...] */
                                            wf[2] = 0x7E00u; wf[3] = 0x7C00u; /* NaN & +Inf -> must sanitize to 0 */
                                            for (uint32_t c = 4u; c < Cf; ++c) wf[c] = 0x0000u;
                                            if (Rf > 1u) {
                                                /* Row 1: isolated all-subnormal-weight row [0x0001u, 0, ...] */
                                                for (uint32_t c = 0u; c < Cf; ++c) wf[Cf + c] = (c == 0u) ? 0x0001u : 0x0000u;
                                            }
                                        }
                                        std::vector<float> xf(Bf * Cf, 0.0f);
                                        for (size_t i = 0u; i < xf.size(); ++i) xf[i] = 0.4f * cosf((float)(i * 13u + 1u));
                                        /* Token 0: Holder attack [1.0, 1e-10, 0..] */
                                        for (uint32_t c = 0u; c < Cf; ++c) xf[0u * Cf + c] = 0.0f;
                                        xf[0u * Cf + 0u] = 1.0f; xf[0u * Cf + 1u] = 1.0e-10f;
                                        /* Token 1: 1e-42 subnormal; Token 2: +-FLT_MAX; Token 3: NaN/Inf */
                                        for (uint32_t c = 0u; c < Cf; ++c) xf[1u * Cf + c] = 1.0e-42f;
                                        for (uint32_t c = 0u; c < Cf; ++c) xf[2u * Cf + c] = (c & 1u) ? -FLT_MAX : FLT_MAX;
                                        xf[3u * Cf + 0u] = NAN; xf[3u * Cf + 1u] = INFINITY;
                                        /* Token 4 (Blocker-3): [1.0, 2.682209e-7] (4.5 * 2^-24 subnormal rounding trap) */
                                        for (uint32_t c = 0u; c < Cf; ++c) xf[4u * Cf + c] = 0.0f;
                                        xf[4u * Cf + 0u] = 1.0f; xf[4u * Cf + 1u] = 2.682209e-7f;
                                        /* Token 5 (Blocker-2): [1e30, 1e-16] FP32 underflow trap */
                                        for (uint32_t c = 0u; c < Cf; ++c) xf[5u * Cf + c] = 0.0f;
                                        xf[5u * Cf + 0u] = 1.0e30f; xf[5u * Cf + 1u] = 1.0e-16f;
                                        /* Token 6 (Blocker-2): [1e20, 1e-20] AGX FTZ trap */
                                        for (uint32_t c = 0u; c < Cf; ++c) xf[6u * Cf + c] = 0.0f;
                                        xf[6u * Cf + 0u] = 1.0e20f; xf[6u * Cf + 1u] = 1.0e-20f;

                                        id<MTLBuffer> b_wf = [dev_x newBufferWithBytes:wf.data() length:wf.size() * 2u options:shr];
                                        id<MTLBuffer> b_xf = [dev_x newBufferWithBytes:xf.data() length:xf.size() * 4u options:shr];
                                        id<MTLBuffer> b_yr = [dev_x newBufferWithLength:(size_t)Bf * YSf * 4u options:shr];
                                        id<MTLBuffer> b_ys = [dev_x newBufferWithLength:(size_t)Bf * YSf * 4u options:shr];
                                        for (uint32_t m = 0u; m < 4u && f16_ok; ++m) {
                                            memset([b_yr contents], 0, (size_t)Bf * YSf * 4u);
                                            memset([b_ys contents], 0, (size_t)Bf * YSf * 4u);
                                            ScarGpuQw4ElemParams epf = {};
                                            epf.dim = Rf; epf.group_dim = Cf; epf.num_groups = Bf;
                                            epf.mode = m; epf.aux0 = (m == 1u ? 1u : 0u) | 2u;
                                            epf.aux1 = YSf; epf.alpha = (m == 1u) ? 2.5f : 1.0f;
                                            id<MTLCommandBuffer> cb = [q_x commandBuffer];
                                            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                                            [enc setComputePipelineState:p_rg];
                                            [enc setBuffer:b_wf offset:0 atIndex:0];
                                            [enc setBuffer:b_xf offset:0 atIndex:1];
                                            [enc setBuffer:b_yr offset:0 atIndex:2];
                                            [enc setBytes:&epf length:sizeof(epf) atIndex:3];
                                            [enc dispatchThreadgroups:MTLSizeMake((Rf + SCAR_QW4_GEMM_ROWS_PER_TG - 1u) / SCAR_QW4_GEMM_ROWS_PER_TG,
                                                                                 (Bf + SCAR_QW4_RAW_GEMM_TM - 1u) / SCAR_QW4_RAW_GEMM_TM, 1)
                                                threadsPerThreadgroup:MTLSizeMake(128u, 1, 1)];

                                            [enc setComputePipelineState:(hw_sgm ? p_f16s : p_rg)];
                                            [enc setBuffer:b_wf offset:0 atIndex:0];
                                            [enc setBuffer:b_xf offset:0 atIndex:1];
                                            [enc setBuffer:b_ys offset:0 atIndex:2];
                                            [enc setBytes:&epf length:sizeof(epf) atIndex:3];
                                            uint32_t rpt_f = hw_sgm ? (uint32_t)SCAR_QW4_SGM_RAW_ROWS_PER_TG : (uint32_t)SCAR_QW4_GEMM_ROWS_PER_TG;
                                            uint32_t tm_f  = hw_sgm ? (uint32_t)SCAR_QW4_SGM_RAW_TM : (uint32_t)SCAR_QW4_RAW_GEMM_TM;
                                            uint32_t gx = (Rf + rpt_f - 1u) / rpt_f;
                                            uint32_t gy = (Bf + tm_f - 1u) / tm_f;
                                            [enc dispatchThreadgroups:MTLSizeMake(gx, gy, 1) threadsPerThreadgroup:MTLSizeMake(128u, 1, 1)];
                                            [enc endEncoding];
                                            if (scar_metal_commit_and_wait_common(cb, -1) != 0) { f16_ok = false; break; }
                                            const float* pr = (const float*)[b_yr contents];
                                            const float* ps = (const float*)[b_ys contents];
                                            for (uint32_t b = 0u; b < Bf && f16_ok; ++b) {
                                                double sum_r2 = 0.0, max_d = 0.0;
                                                for (uint32_t r = 0u; r < Rf; ++r) {
                                                    float a = pr[b * YSf + r], d = ps[b * YSf + r];
                                                    if (!isfinite(a) || !isfinite(d)) { f16_ok = false; break; }
                                                    double da = (double)a, dd = fabs((double)a - (double)d);
                                                    sum_r2 += da * da;
                                                    if (dd > max_d) max_d = dd;
                                                }
                                                if (!f16_ok) break;
                                                double rms = sqrt(sum_r2 / (double)Rf);
                                                if (rms == 0.0) {
                                                    if (max_d != 0.0) f16_ok = false;
                                                } else if (rms < 1e-6) {
                                                    if (max_d > 1e-3 * rms + 2.0 * (double)FLT_TRUE_MIN) f16_ok = false;
                                                } else {
                                                    double c_tok = scar_test_cos_strict_f64(pr + b * YSf, ps + b * YSf, Rf);
                                                    if (!(c_tok > 0.9999) || max_d > 5e-3 * rms) f16_ok = false;
                                                }
                                                for (uint32_t r = Rf; r < YSf; ++r) {
                                                    if (ps[b * YSf + r] != 0.0f) { f16_ok = false; break; }
                                                }
                                            }
                                            if (m == 0u) {
                                                /* Verify Holder [1.0,1e-10], Blocker-3 [1.0,2.682e-7], Blocker-2 [1e30,1e-16] & [1e20,1e-20], and isolated subnorm weight row! */
                                                const uint32_t check_toks[4] = { 0u, 4u, 5u, 6u };
                                                for (int ci = 0; ci < 4; ++ci) {
                                                    uint32_t tb = check_toks[ci];
                                                    float a0 = pr[tb * YSf], d0 = ps[tb * YSf];
                                                    if (!(fabsf(a0) > 1e-22f && fabsf(d0 - a0) <= 1e-4f * fabsf(a0))) f16_ok = false;
                                                }
                                                if (Rf > 1u) {
                                                    float a1 = pr[7u * YSf + 1u], d1 = ps[7u * YSf + 1u];
                                                    if (!(fabsf(a1) > 1e-10f && fabsf(d1 - a1) <= 1e-3f * fabsf(a1))) f16_ok = false;
                                                }
                                            }
                                        }
                                    }
                                    ok_x4 = f16_ok;
                                }

                                /* 27x-5: k_qw4_moe_group_sort chunk_tm==0 (legacy 8) vs chunk_tm==SCAR_QW4_SGM_TM (64) */
                                {
                                    const uint32_t Bm = SCAR_QW4_SGM_TM, Km = 2u;
                                    std::vector<uint32_t> tids(Bm * SCAR_MOE_MAX_TOPK, 0u);
                                    std::vector<float>    twts(Bm * SCAR_MOE_MAX_TOPK, 0.0f);
                                    for (uint32_t b = 0u; b < Bm; ++b) {
                                        tids[b * SCAR_MOE_MAX_TOPK + 0u] = 0u; twts[b * SCAR_MOE_MAX_TOPK + 0u] = 0.6f;
                                        tids[b * SCAR_MOE_MAX_TOPK + 1u] = 1u; twts[b * SCAR_MOE_MAX_TOPK + 1u] = 0.4f;
                                    }
                                    id<MTLBuffer> b_ti = [dev_x newBufferWithBytes:tids.data() length:tids.size() * 4u options:shr];
                                    id<MTLBuffer> b_tw = [dev_x newBufferWithBytes:twts.data() length:twts.size() * 4u options:shr];
                                    id<MTLBuffer> b_ae = [dev_x newBufferWithLength:SCAR_QW4_MOE_MAX_ASSIGN * 4u options:shr];
                                    id<MTLBuffer> b_at = [dev_x newBufferWithLength:SCAR_QW4_MOE_MAX_ASSIGN * 4u options:shr];
                                    id<MTLBuffer> b_ad = [dev_x newBufferWithLength:SCAR_QW4_MOE_MAX_ASSIGN * 4u options:shr];
                                    id<MTLBuffer> b_ch = [dev_x newBufferWithLength:SCAR_QW4_MOE_MAX_ASSIGN * sizeof(ScarGpuMoeGemmChunk) options:shr];
                                    id<MTLBuffer> b_mt = [dev_x newBufferWithLength:8u options:shr];
                                    id<MTLBuffer> b_ia = [dev_x newBufferWithLength:SCAR_QW4_MOE_IND_COUNT * sizeof(ScarGpuIndirectArgs) options:shr];

                                    auto test_sort = [&](uint32_t ctm, uint32_t exp_chunks, uint32_t exp_tcnt) -> bool {
                                        ScarGpuMoeGroupSortParams sp = {};
                                        sp.batch_size = Bm; sp.top_k = Km; sp.num_experts = 4u;
                                        sp.max_tiles_gu = 2u; sp.row_tgs_gu = 2u; sp.act_tgs = 2u;
                                        sp.max_tiles_dn = 2u; sp.row_tgs_dn = 2u; sp.chunk_tm = ctm;
                                        id<MTLCommandBuffer> cb = [q_x commandBuffer];
                                        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                                        [enc setComputePipelineState:p_ms];
                                        [enc setBytes:&sp length:sizeof(sp) atIndex:0];
                                        [enc setBuffer:b_ti offset:0 atIndex:1];
                                        [enc setBuffer:b_tw offset:0 atIndex:2];
                                        [enc setBuffer:b_ae offset:0 atIndex:3];
                                        [enc setBuffer:b_at offset:0 atIndex:4];
                                        [enc setBuffer:b_ad offset:0 atIndex:5];
                                        [enc setBuffer:b_ch offset:0 atIndex:6];
                                        [enc setBuffer:b_mt offset:0 atIndex:7];
                                        [enc setBuffer:b_ia offset:0 atIndex:8];
                                        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256u, 1, 1)];
                                        [enc endEncoding];
                                        if (scar_metal_commit_and_wait_common(cb, -1) != 0) return false;
                                        const uint32_t* mt = (const uint32_t*)[b_mt contents];
                                        const ScarGpuMoeGemmChunk* ch = (const ScarGpuMoeGemmChunk*)[b_ch contents];
                                        const ScarGpuIndirectArgs* ia = (const ScarGpuIndirectArgs*)[b_ia contents];
                                        if (mt[0] != Bm * Km || mt[1] != exp_chunks) return false;
                                        if (ia[SCAR_QW4_MOE_IND_GU].threadgroupsPerGrid[1] != exp_chunks) return false;
                                        for (uint32_t i = 0u; i < exp_chunks; ++i) {
                                            if (ch[i].t_cnt != exp_tcnt) return false;
                                        }
                                        return true;
                                    };
                                    ok_x5 = test_sort(0u, (Bm * Km) / SCAR_QW4_GEMM_TM, SCAR_QW4_GEMM_TM) &&
                                            test_sort(SCAR_QW4_SGM_TM, 2u, SCAR_QW4_SGM_TM);
                                }
                            }
                            wave2f2_ok = (ok_x1 && ok_x2 && ok_x3 && ok_x4 && ok_x5);
                            if (!wave2f2_ok) {
                                fprintf(stderr, "  [Gate 27x Wave 2F-2 Metal detail] x1=%d x2=%d x3=%d x4=%d x5=%d\n",
                                        ok_x1?1:0, ok_x2?1:0, ok_x3?1:0, ok_x4?1:0, ok_x5?1:0);
                            }
                        }

                        /* Gate 27y (Wave 2F-3): Double-Buffered Async Contiguous LayerMoESlab Streaming +
                         * Cross-Microbatch MoE (B_moe <= 512, counting sort <= 4096 & E > 1024 bitonic fallback) +
                         * B_super <= 4096 + Decode-Friendly Top-K S3-FIFO Warm-Up (0 extra SSD reads) + Law-1 lazy reject. */
                        bool wave2f3_ok = false;
                        if (wave2f2_ok) {
                            ScarQw4ModelInfo info2f3 = {};
                            (void)scar_qw4_metal_get_info(m27, &info2f3);
                            const uint32_t v2f3 = info2f3.vocab_size;
                            ScarQw4EngineConfig c2f3 = cfg27;
                            c2f3.ring_len       = 64u;
                            c2f3.sink_len       = 2u;
                            c2f3.biorth_slots   = 32u;
                            c2f3.biorth_buckets = 4u;
                            c2f3.ring_fp16      = 1;
                            c2f3.verify_crc     = 0; /* exercises Law-1 lazy parallel slab validation! */

                            const uint32_t cnt260 = SCAR_QW4_SLAB_STREAM_MIN_S + 4u;
                            const uint32_t cnt520 = 520u; /* keeps Gate 27y Wave-LRU fast under ASan+UBSan; full 2048+8 tested in Gate 27ae */
                            std::vector<uint32_t> p520(cnt520);
                            for (uint32_t i = 0u; i < cnt520; ++i) {
                                uint64_t h = scar_core_splitmix64((uint64_t)(i + 73u) * 0x9E3779B97F4A7C15ULL);
                                p520[i] = 2u + (uint32_t)(h % ((v2f3 > 66u) ? 64u : (v2f3 - 2u)));
                            }

                            bool ok_y1 = false, ok_y2 = false, ok_y3 = false, ok_y4 = false, ok_y5 = false;

                            /* 27y-1 & 27y-2: Slab-Stream=1 vs Slab-Stream=0 (LRU) vs Full-ZC at S=260, B_super=4096 (0.0-ULP + 0 misses + warm decode hits!) */
                            {
                                ScarQw4MetalEngine *m_zc = nullptr, *m_ss = nullptr, *m_lr = nullptr;
                                setenv("SCAR_METAL_PREFILL_SUPER_BATCH", "4096", 1);
                                unsetenv("SCAR_METAL_MOE_LRU_BUDGET_MB");
                                unsetenv("SCAR_METAL_MOE_SLAB_STREAM");
                                int r_zc = scar_qw4_metal_open(f_mod.path, f_eng.path, f_bpe.path, f_usc.path, &c2f3, &m_zc);
                                setenv("SCAR_METAL_MOE_LRU_BUDGET_MB", "4", 1);
                                setenv("SCAR_METAL_MOE_SLAB_STREAM", "1", 1);
                                int r_ss = scar_qw4_metal_open(f_mod.path, f_eng.path, f_bpe.path, f_usc.path, &c2f3, &m_ss);
                                setenv("SCAR_METAL_MOE_SLAB_STREAM", "0", 1);
                                int r_lr = scar_qw4_metal_open(f_mod.path, f_eng.path, f_bpe.path, f_usc.path, &c2f3, &m_lr);
                                unsetenv("SCAR_METAL_PREFILL_SUPER_BATCH");
                                unsetenv("SCAR_METAL_MOE_LRU_BUDGET_MB");
                                unsetenv("SCAR_METAL_MOE_SLAB_STREAM");

                                if (r_zc == 0 && r_ss == 0 && r_lr == 0 && m_zc && m_ss && m_lr) {
                                    std::vector<float> l_zc(v2f3), l_ss(v2f3), l_lr(v2f3);
                                    ScarQw4StepMetrics sm_zc = {}, sm_ss = {}, sm_lr = {};
                                    ScarQw4MetalLruStats st_ss = {}, st_lr = {};
                                    if (scar_qw4_metal_prefill_tokens(m_zc, p520.data(), cnt260, 0u, l_zc.data(), &sm_zc) == 0 &&
                                        scar_qw4_metal_prefill_tokens(m_ss, p520.data(), cnt260, 0u, l_ss.data(), &sm_ss) == 0 &&
                                        scar_qw4_metal_prefill_tokens(m_lr, p520.data(), cnt260, 0u, l_lr.data(), &sm_lr) == 0 &&
                                        scar_qw4_metal_get_lru_stats(m_ss, &st_ss) == 0 &&
                                        scar_qw4_metal_get_lru_stats(m_lr, &st_lr) == 0 &&
                                        sm_zc.delta_bytes == 0 && sm_ss.delta_bytes == 0 && sm_lr.delta_bytes == 0 &&
                                        scar_qw4_metal_is_zero_copy(m_ss) == 0 &&
                                        st_ss.enabled == 1u && st_ss.cache_misses == 0ULL && st_ss.cache_hits == 0ULL &&
                                        st_lr.enabled == 1u && st_lr.cache_misses > 0ULL &&
                                        sm_zc.chosen_token == sm_ss.chosen_token && sm_ss.chosen_token == sm_lr.chosen_token &&
                                        memcmp(l_zc.data(), l_ss.data(), (size_t)v2f3 * sizeof(float)) == 0 &&
                                        memcmp(l_zc.data(), l_lr.data(), (size_t)v2f3 * sizeof(float)) == 0) {
                                        /* Wave 2H-1 boundary check: S=127 (< 128) uses S3-FIFO LRU (misses > 0), S=128 (>= 128) uses Slab-Stream (misses == 0) */
                                        {
                                            ScarQw4MetalEngine *m_b127 = nullptr, *m_b128 = nullptr;
                                            setenv("SCAR_METAL_MOE_LRU_BUDGET_MB", "4", 1);
                                            setenv("SCAR_METAL_MOE_SLAB_STREAM", "1", 1);
                                            int rb127 = scar_qw4_metal_open(f_mod.path, f_eng.path, f_bpe.path, nullptr, &c2f3, &m_b127);
                                            int rb128 = scar_qw4_metal_open(f_mod.path, f_eng.path, f_bpe.path, nullptr, &c2f3, &m_b128);
                                            unsetenv("SCAR_METAL_MOE_LRU_BUDGET_MB");
                                            unsetenv("SCAR_METAL_MOE_SLAB_STREAM");
                                            bool bnd_ok = false;
                                            if (rb127 == 0 && rb128 == 0 && m_b127 && m_b128) {
                                                ScarQw4StepMetrics sm127 = {}, sm128 = {};
                                                ScarQw4MetalLruStats st127 = {}, st128 = {};
                                                if (scar_qw4_metal_prefill_tokens(m_b127, p520.data(), SCAR_QW4_SLAB_STREAM_MIN_S - 1u, SCAR_QW4_STEP_SKIP_READOUT, nullptr, &sm127) == 0 &&
                                                    scar_qw4_metal_prefill_tokens(m_b128, p520.data(), SCAR_QW4_SLAB_STREAM_MIN_S,      SCAR_QW4_STEP_SKIP_READOUT, nullptr, &sm128) == 0 &&
                                                    scar_qw4_metal_get_lru_stats(m_b127, &st127) == 0 &&
                                                    scar_qw4_metal_get_lru_stats(m_b128, &st128) == 0 &&
                                                    st127.cache_misses > 0ULL && st128.cache_misses == 0ULL) {
                                                    bnd_ok = true;
                                                }
                                            }
                                            if (m_b128) scar_qw4_metal_close(m_b128);
                                            if (m_b127) scar_qw4_metal_close(m_b127);
                                            ok_y1 = bnd_ok;
                                        }

                                        /* 27y-2: Next decode token hits S3-FIFO warmed directly from ping-pong slab (0 extra SSD!)
                                         * + SKIP_READOUT slab-stream drain & warm-up + fail-soft small-budget fallback */
                                        std::vector<float> d_zc(v2f3), d_ss(v2f3);
                                        ScarQw4StepMetrics dm_zc = {}, dm_ss = {};
                                        ScarQw4MetalLruStats st_ss2 = {};
                                        bool ok_warm = false, ok_skip_ro = false, ok_failsoft = false;
                                        if (scar_qw4_metal_step_token(m_zc, p520[11], d_zc.data(), &dm_zc) == 0 &&
                                            scar_qw4_metal_step_token(m_ss, p520[11], d_ss.data(), &dm_ss) == 0 &&
                                            scar_qw4_metal_get_lru_stats(m_ss, &st_ss2) == 0 &&
                                            dm_ss.delta_bytes == 0 &&
                                            dm_zc.chosen_token == dm_ss.chosen_token &&
                                            st_ss2.cache_hits > 0ULL &&
                                            memcmp(d_zc.data(), d_ss.data(), (size_t)v2f3 * sizeof(float)) == 0) {
                                            ok_warm = true;
                                        }
                                        if (ok_warm) {
                                            /* Exercise SCAR_QW4_STEP_SKIP_READOUT under slab-stream (slab_cb drain + warm-up!) */
                                            ScarQw4MetalEngine* m_sk = nullptr;
                                            setenv("SCAR_METAL_MOE_LRU_BUDGET_MB", "4", 1);
                                            setenv("SCAR_METAL_MOE_SLAB_STREAM", "1", 1);
                                            int r_sk = scar_qw4_metal_open(f_mod.path, f_eng.path, f_bpe.path, f_usc.path, &c2f3, &m_sk);
                                            unsetenv("SCAR_METAL_MOE_LRU_BUDGET_MB");
                                            unsetenv("SCAR_METAL_MOE_SLAB_STREAM");
                                            if (r_sk == 0 && m_sk != nullptr) {
                                                ScarQw4StepMetrics sm_sk = {}, dm_sk = {};
                                                std::vector<float> d_sk(v2f3);
                                                ScarQw4MetalLruStats st_sk1 = {}, st_sk2 = {};
                                                if (scar_qw4_metal_prefill_tokens(m_sk, p520.data(), cnt260, SCAR_QW4_STEP_SKIP_READOUT, nullptr, &sm_sk) == 0 &&
                                                    scar_qw4_metal_get_lru_stats(m_sk, &st_sk1) == 0 &&
                                                    st_sk1.cache_misses == 0ULL &&
                                                    scar_qw4_metal_step_token(m_sk, p520[11], d_sk.data(), &dm_sk) == 0 &&
                                                    scar_qw4_metal_get_lru_stats(m_sk, &st_sk2) == 0 &&
                                                    st_sk2.cache_hits > 0ULL &&
                                                    memcmp(d_zc.data(), d_sk.data(), (size_t)v2f3 * sizeof(float)) == 0) {
                                                    ok_skip_ro = true;
                                                }
                                                scar_qw4_metal_close(m_sk);
                                            }
                                            /* Fail-soft: tiny explicit budget (1 MiB, sufficient for LRU pool, tight vs 2x slabs if larger) */
                                            ScarQw4MetalEngine* m_fs = nullptr;
                                            setenv("SCAR_METAL_MOE_LRU_BUDGET_MB", "1", 1);
                                            setenv("SCAR_METAL_MOE_SLAB_STREAM", "1", 1);
                                            int r_fs = scar_qw4_metal_open(f_mod.path, f_eng.path, f_bpe.path, f_usc.path, &c2f3, &m_fs);
                                            unsetenv("SCAR_METAL_MOE_LRU_BUDGET_MB");
                                            unsetenv("SCAR_METAL_MOE_SLAB_STREAM");
                                            if (r_fs == 0 && m_fs != nullptr) {
                                                std::vector<float> l_fs(v2f3);
                                                ScarQw4StepMetrics sm_fs = {};
                                                if (scar_qw4_metal_prefill_tokens(m_fs, p520.data(), cnt260, 0u, l_fs.data(), &sm_fs) == 0 &&
                                                    sm_fs.delta_bytes == 0 &&
                                                    memcmp(l_zc.data(), l_fs.data(), (size_t)v2f3 * sizeof(float)) == 0) {
                                                    ok_failsoft = true;
                                                }
                                                scar_qw4_metal_close(m_fs);
                                            }
                                        }
                                        ok_y2 = (ok_warm && ok_skip_ro && ok_failsoft);
                                    }
                                }
                                if (m_lr) scar_qw4_metal_close(m_lr);
                                if (m_ss) scar_qw4_metal_close(m_ss);
                                if (m_zc) scar_qw4_metal_close(m_zc);
                            }

                            /* 27y-3: Cross-Microbatch S=520 (512 + 8 tail) + k_qw4_moe_group_sort counting/bitonic/E=0 + bad env */
                            if (ok_y2) {
                                bool ok_520 = false, ok_sort = false, ok_bad = true;
                                {
                                    ScarQw4MetalEngine *m_zc = nullptr, *m_ss = nullptr, *m_lr = nullptr;
                                    setenv("SCAR_METAL_PREFILL_SUPER_BATCH", "4096", 1);
                                    unsetenv("SCAR_METAL_MOE_LRU_BUDGET_MB");
                                    unsetenv("SCAR_METAL_MOE_SLAB_STREAM");
                                    int r_zc = scar_qw4_metal_open(f_mod.path, f_eng.path, f_bpe.path, nullptr, &c2f3, &m_zc);
                                    setenv("SCAR_METAL_MOE_LRU_BUDGET_MB", "4", 1);
                                    setenv("SCAR_METAL_MOE_SLAB_STREAM", "1", 1);
                                    int r_ss = scar_qw4_metal_open(f_mod.path, f_eng.path, f_bpe.path, nullptr, &c2f3, &m_ss);
                                    setenv("SCAR_METAL_MOE_SLAB_STREAM", "0", 1);
                                    int r_lr = scar_qw4_metal_open(f_mod.path, f_eng.path, f_bpe.path, nullptr, &c2f3, &m_lr);
                                    unsetenv("SCAR_METAL_PREFILL_SUPER_BATCH");
                                    unsetenv("SCAR_METAL_MOE_LRU_BUDGET_MB");
                                    unsetenv("SCAR_METAL_MOE_SLAB_STREAM");
                                    if (r_zc == 0 && r_ss == 0 && r_lr == 0 && m_zc && m_ss && m_lr) {
                                        std::vector<float> l_zc(v2f3), l_ss(v2f3), l_lr(v2f3);
                                        ScarQw4StepMetrics sm_zc = {}, sm_ss = {}, sm_lr = {};
                                        if (scar_qw4_metal_prefill_tokens(m_zc, p520.data(), cnt520, 0u, l_zc.data(), &sm_zc) == 0 &&
                                            scar_qw4_metal_prefill_tokens(m_ss, p520.data(), cnt520, 0u, l_ss.data(), &sm_ss) == 0 &&
                                            scar_qw4_metal_prefill_tokens(m_lr, p520.data(), cnt520, 0u, l_lr.data(), &sm_lr) == 0 &&
                                            sm_zc.delta_bytes == 0 && sm_ss.delta_bytes == 0 &&
                                            memcmp(l_zc.data(), l_ss.data(), (size_t)v2f3 * sizeof(float)) == 0 &&
                                            memcmp(l_zc.data(), l_lr.data(), (size_t)v2f3 * sizeof(float)) == 0) {
                                            ok_520 = true;
                                        }
                                    }
                                    if (m_lr) scar_qw4_metal_close(m_lr);
                                    if (m_ss) scar_qw4_metal_close(m_ss);
                                    if (m_zc) scar_qw4_metal_close(m_zc);
                                }
                                {
                                    id<MTLDevice> dev_y = MTLCreateSystemDefaultDevice();
                                    id<MTLCommandQueue> q_y = (dev_y != nil) ? [dev_y newCommandQueue] : nil;
                                    id<MTLLibrary> lib_y = (dev_y != nil) ? scar_metal_load_library_common(
                                        dev_y, (const void*)&scar_metal_engine_load_zero_copy, "Gate27y", @[@"k_qw4_moe_group_sort"]) : nil;
                                    id<MTLComputePipelineState> p_ms = (lib_y != nil) ? scar_metal_make_pso_common(dev_y, lib_y, "k_qw4_moe_group_sort", "Gate27y") : nil;
                                    if (q_y != nil && p_ms != nil) {
                                        MTLResourceOptions shr = MTLResourceStorageModeShared;
                                        const uint32_t B_grp = SCAR_QW4_MOE_GROUP_MAX_BATCH;
                                        const uint32_t A_grp = SCAR_QW4_MOE_GROUP_MAX_ASSIGN;
                                        std::vector<uint32_t> tids(B_grp * SCAR_MOE_MAX_TOPK, 0u);
                                        std::vector<float>    twts(B_grp * SCAR_MOE_MAX_TOPK, 0.0f);
                                        /* Adversarial: all B_grp tokens route to expert 0 (k=0..5), k=6 NaN, k=7 -Inf -> B_grp*6 valid! */
                                        for (uint32_t b = 0u; b < B_grp; ++b) {
                                            for (uint32_t k = 0u; k < 6u; ++k) {
                                                tids[b * SCAR_MOE_MAX_TOPK + k] = 0u;
                                                twts[b * SCAR_MOE_MAX_TOPK + k] = 0.1f;
                                            }
                                            tids[b * SCAR_MOE_MAX_TOPK + 6u] = 1u; twts[b * SCAR_MOE_MAX_TOPK + 6u] = NAN;
                                            tids[b * SCAR_MOE_MAX_TOPK + 7u] = 2u; twts[b * SCAR_MOE_MAX_TOPK + 7u] = -INFINITY;
                                        }
                                        id<MTLBuffer> b_ti = [dev_y newBufferWithBytes:tids.data() length:tids.size() * 4u options:shr];
                                        id<MTLBuffer> b_tw = [dev_y newBufferWithBytes:twts.data() length:twts.size() * 4u options:shr];
                                        id<MTLBuffer> b_ae = [dev_y newBufferWithLength:A_grp * 4u options:shr];
                                        id<MTLBuffer> b_at = [dev_y newBufferWithLength:A_grp * 4u options:shr];
                                        id<MTLBuffer> b_ad = [dev_y newBufferWithLength:A_grp * 4u options:shr];
                                        id<MTLBuffer> b_ch = [dev_y newBufferWithLength:A_grp * sizeof(ScarGpuMoeGemmChunk) options:shr];
                                        id<MTLBuffer> b_mt = [dev_y newBufferWithLength:8u options:shr];
                                        id<MTLBuffer> b_ia = [dev_y newBufferWithLength:SCAR_QW4_MOE_IND_COUNT * sizeof(ScarGpuIndirectArgs) options:shr];
                                        const NSUInteger ms_tg = scar_metal_clamped_tg_256(p_ms);

                                        if (b_ti && b_tw && b_ae && b_at && b_ad && b_ch && b_mt && b_ia) {
                                            auto run_ms = [&](uint32_t Bm, uint32_t Km, uint32_t Em, uint32_t ctm,
                                                              uint32_t exp_a, uint32_t exp_c, bool chk_order) -> bool {
                                                ScarGpuMoeGroupSortParams sp = {};
                                                sp.batch_size = Bm; sp.top_k = Km; sp.num_experts = Em;
                                                sp.max_tiles_gu = 2u; sp.row_tgs_gu = 2u; sp.act_tgs = 2u;
                                                sp.max_tiles_dn = 2u; sp.row_tgs_dn = 2u; sp.chunk_tm = ctm;
                                                id<MTLCommandBuffer> cb = [q_y commandBuffer];
                                                id<MTLComputeCommandEncoder> enc = (cb != nil) ? [cb computeCommandEncoder] : nil;
                                                if (cb == nil || enc == nil) return false;
                                                [enc setComputePipelineState:p_ms];
                                                [enc setBytes:&sp length:sizeof(sp) atIndex:0];
                                                [enc setBuffer:b_ti offset:0 atIndex:1];
                                                [enc setBuffer:b_tw offset:0 atIndex:2];
                                                [enc setBuffer:b_ae offset:0 atIndex:3];
                                                [enc setBuffer:b_at offset:0 atIndex:4];
                                                [enc setBuffer:b_ad offset:0 atIndex:5];
                                                [enc setBuffer:b_ch offset:0 atIndex:6];
                                                [enc setBuffer:b_mt offset:0 atIndex:7];
                                                [enc setBuffer:b_ia offset:0 atIndex:8];
                                                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(ms_tg, 1, 1)];
                                                [enc endEncoding];
                                                if (scar_metal_commit_and_wait_common(cb, -1) != 0) return false;
                                                const uint32_t* mt = (const uint32_t*)[b_mt contents];
                                                const uint32_t* at = (const uint32_t*)[b_at contents];
                                                const uint32_t* ad = (const uint32_t*)[b_ad contents];
                                                const ScarGpuIndirectArgs* ia = (const ScarGpuIndirectArgs*)[b_ia contents];
                                                if (!mt || !at || !ad || !ia) return false;
                                                if (mt[0] != exp_a || mt[1] != exp_c) return false;
                                                for (uint32_t ii = 0u; ii < SCAR_QW4_MOE_IND_COUNT; ++ii) {
                                                    if (ia[ii].threadgroupsPerGrid[0] < 1u || ia[ii].threadgroupsPerGrid[1] < 1u) return false;
                                                }
                                                if (chk_order && exp_a > 0u) {
                                                    /* Verify deterministic full 11-bit b in [0..B_grp-1] ascending order */
                                                    if (at[0] != 0u || at[exp_a - 1u] != (B_grp - 1u) ||
                                                        ad[exp_a - 1u] != (B_grp - 1u) * SCAR_MOE_MAX_TOPK + 5u) return false;
                                                }
                                                return true;
                                            };
                                            const uint32_t exp_a6 = B_grp * 6u;
                                            const uint32_t exp_c6 = (exp_a6 + SCAR_QW4_SGM_TM - 1u) / SCAR_QW4_SGM_TM;
                                            const uint32_t exp_c_e1024 = SCAR_QW4_MOE_COUNT_SORT_MAX_E *
                                                (((A_grp / SCAR_QW4_MOE_COUNT_SORT_MAX_E) + SCAR_QW4_SGM_TM - 1u) / SCAR_QW4_SGM_TM);
                                            /* Counting sort (B=B_grp, E=4, all-to-e0), B=0, K=0, E=0 clamped >=1, E=1025 bitonic fallback */
                                            ok_sort = run_ms(B_grp, SCAR_MOE_MAX_TOPK, 4u, SCAR_QW4_SGM_TM, exp_a6, exp_c6, true) &&
                                                      run_ms(0u, SCAR_MOE_MAX_TOPK, 4u, SCAR_QW4_SGM_TM, 0u, 0u, false) &&
                                                      run_ms(8u, 0u, 4u, SCAR_QW4_SGM_TM, 0u, 0u, false) &&
                                                      run_ms(8u, 2u, 0u, SCAR_QW4_SGM_TM, 0u, 0u, false) &&
                                                      run_ms(SCAR_QW4_PREFILL_MAX_BATCH, 2u, SCAR_QW4_MOE_COUNT_SORT_MAX_E + 1u, SCAR_QW4_SGM_TM, 256u, (256u + SCAR_QW4_SGM_TM - 1u) / SCAR_QW4_SGM_TM, false);
                                            /* Adversarial full-capacity E==1024 (A==A_grp, including eid=1023) & all-NaN/all-zero weights (total_a==0) */
                                            if (ok_sort) {
                                                uint32_t* ti_p = (uint32_t*)[b_ti contents];
                                                float*    tw_p = (float*)[b_tw contents];
                                                const uint32_t* ae_p = (const uint32_t*)[b_ae contents];
                                                if (!ti_p || !tw_p || !ae_p) {
                                                    ok_sort = false;
                                                } else {
                                                    for (uint32_t b = 0u; b < B_grp; ++b) {
                                                        for (uint32_t k = 0u; k < SCAR_MOE_MAX_TOPK; ++k) {
                                                            ti_p[b * SCAR_MOE_MAX_TOPK + k] = (b * SCAR_MOE_MAX_TOPK + k) % SCAR_QW4_MOE_COUNT_SORT_MAX_E;
                                                            tw_p[b * SCAR_MOE_MAX_TOPK + k] = 0.125f;
                                                        }
                                                    }
                                                    const bool ok_e1024 = run_ms(B_grp, SCAR_MOE_MAX_TOPK, SCAR_QW4_MOE_COUNT_SORT_MAX_E,
                                                                                 SCAR_QW4_SGM_TM, A_grp, exp_c_e1024, false);
                                                    const bool ok_e1024_tail = ok_e1024 && (ae_p[0] == 0u) &&
                                                        (ae_p[A_grp - 1u] == SCAR_QW4_MOE_COUNT_SORT_MAX_E - 1u);
                                                    for (uint32_t b = 0u; b < 16u; ++b) {
                                                        for (uint32_t k = 0u; k < SCAR_MOE_MAX_TOPK; ++k) {
                                                            const uint32_t idx = b * SCAR_MOE_MAX_TOPK + k;
                                                            ti_p[idx] = (b + k) & 3u;
                                                            tw_p[idx] = ((idx & 1u) == 0u) ? NAN : 0.0f;
                                                        }
                                                    }
                                                    const bool ok_all_zero = run_ms(16u, 4u, 4u, SCAR_QW4_SGM_TM, 0u, 0u, false);
                                                    ok_sort = (ok_e1024_tail && ok_all_zero);
                                                }
                                            }
                                        }
                                    }
                                }
                                const char* bad_ss[2] = { "2", "abc" };
                                for (int bi = 0; ok_bad && bi < 2; ++bi) {
                                    setenv("SCAR_METAL_MOE_SLAB_STREAM", bad_ss[bi], 1);
                                    ScarQw4MetalEngine* mb = nullptr;
                                    int rcb = scar_qw4_metal_open(f_mod.path, f_eng.path, f_bpe.path, nullptr, &c2f3, &mb);
                                    unsetenv("SCAR_METAL_MOE_SLAB_STREAM");
                                    if (mb) scar_qw4_metal_close(mb);
                                    if (rcb == 0) ok_bad = false;
                                }
                                ok_y3 = (ok_520 && ok_sort && ok_bad);
                            }

                            /* 27y-4: Split-blob non-contiguous slab + NO_HC_NO_NORM under B_moe=512 & Slab-Stream S=260 + warm-up! */
                            if (ok_y3) {
                                ScopedTempFile f_sp_m("g27y_sp", ".qw4.scar");
                                ScopedTempFile f_sp_e("g27y_sp", ".eng.scar");
                                ScopedTempFile f_sp_b("g27y_sp", ".bpe.scar");
                                if (scar_test_qw4_build_full_fixture_custom(
                                        f_sp_m.path, f_sp_e.path, f_sp_b.path, nullptr, nullptr,
                                        SCAR_TEST_QW4_FIX_SPLIT_MOE_BLOB | SCAR_TEST_QW4_FIX_NO_HC_NO_NORM, 64u, 2u, 2) == 0) {
                                    ScarQw4MetalEngine *m_zc = nullptr, *m_ss = nullptr;
                                    setenv("SCAR_METAL_PREFILL_SUPER_BATCH", "4096", 1);
                                    unsetenv("SCAR_METAL_MOE_LRU_BUDGET_MB");
                                    unsetenv("SCAR_METAL_MOE_SLAB_STREAM");
                                    int r_zc = scar_qw4_metal_open(f_sp_m.path, f_sp_e.path, f_sp_b.path, nullptr, &c2f3, &m_zc);
                                    setenv("SCAR_METAL_MOE_LRU_BUDGET_MB", "4", 1);
                                    setenv("SCAR_METAL_MOE_SLAB_STREAM", "1", 1);
                                    int r_ss = scar_qw4_metal_open(f_sp_m.path, f_sp_e.path, f_sp_b.path, nullptr, &c2f3, &m_ss);
                                    unsetenv("SCAR_METAL_PREFILL_SUPER_BATCH");
                                    unsetenv("SCAR_METAL_MOE_LRU_BUDGET_MB");
                                    unsetenv("SCAR_METAL_MOE_SLAB_STREAM");
                                    if (r_zc == 0 && r_ss == 0 && m_zc && m_ss) {
                                        ScarQw4ModelInfo isp = {};
                                        (void)scar_qw4_metal_get_info(m_zc, &isp);
                                        std::vector<float> l_zc(isp.vocab_size), l_ss(isp.vocab_size), d_zc(isp.vocab_size), d_ss(isp.vocab_size);
                                        ScarQw4StepMetrics sm_zc = {}, sm_ss = {}, dm_zc = {}, dm_ss = {};
                                        ScarQw4MetalLruStats st_ss = {};
                                        if (scar_qw4_metal_prefill_tokens(m_zc, p520.data(), cnt260, 0u, l_zc.data(), &sm_zc) == 0 &&
                                            scar_qw4_metal_prefill_tokens(m_ss, p520.data(), cnt260, 0u, l_ss.data(), &sm_ss) == 0 &&
                                            memcmp(l_zc.data(), l_ss.data(), (size_t)isp.vocab_size * sizeof(float)) == 0 &&
                                            scar_qw4_metal_step_token(m_zc, p520[5], d_zc.data(), &dm_zc) == 0 &&
                                            scar_qw4_metal_step_token(m_ss, p520[5], d_ss.data(), &dm_ss) == 0 &&
                                            scar_qw4_metal_get_lru_stats(m_ss, &st_ss) == 0 &&
                                            st_ss.cache_hits > 0ULL &&
                                            memcmp(d_zc.data(), d_ss.data(), (size_t)isp.vocab_size * sizeof(float)) == 0) {
                                            ok_y4 = true;
                                        }
                                    }
                                    if (m_ss) scar_qw4_metal_close(m_ss);
                                    if (m_zc) scar_qw4_metal_close(m_zc);
                                }
                            }

                            /* 27y-5: Adversarial corrupt expert e==1 blob inside LayerMoESlab rejected fail-closed during lazy slab-stream! */
                            if (ok_y4) {
                                ScopedTempFile f_bad("g27y_bad", ".qw4.scar");
                                ScarMmapView mm_src = {nullptr, 0u, -1, 0};
                                if (scar_mmap_open(f_mod.path, 0, &mm_src) == 0) {
                                    std::vector<uint8_t> raw(static_cast<const uint8_t*>(mm_src.base_ptr),
                                                             static_cast<const uint8_t*>(mm_src.base_ptr) + mm_src.byte_len);
                                    scar_mmap_close(&mm_src);
                                    ScarQw4View qv = {};
                                    bool patched = false;
                                    if (scar_qw4_view_bind(raw.data(), raw.size(), 0, &qv) == 0) {
                                        for (uint32_t di = 0u; di < qv.hdr.num_descriptors && !patched; ++di) {
                                            ScarQw4TensorDescV1 td;
                                            if (scar_qw4_view_get_desc(&qv, di, &td) == 0 &&
                                                td.sub_id == SCAR_QW4_SUB_MOE_SLAB && td.kind == SCAR_QW4_TKIND_LAYER_MOE_SLAB) {
                                                ScarMoeSlabHeaderV1 sh;
                                                if (scar_qw4_validate_moe_slab(raw.data() + td.byte_offset, (size_t)td.byte_len, &sh) == 0) {
                                                    const uint8_t* ep_tbl = raw.data() + td.byte_offset + sh.entries_offset;
                                                    for (uint32_t ei = 0u; ei < sh.num_entries; ++ei) {
                                                        ScarMoeExpertEntry ent;
                                                        memcpy(&ent, ep_tbl + (size_t)ei * sizeof(ent), sizeof(ent));
                                                        if (ent.expert_id == 1u && ent.proj_kind == 0u && ent.byte_len >= 8u) {
                                                            raw[(size_t)td.byte_offset + (size_t)ent.rel_offset] ^= 0xFFu; /* corrupt SC2DSCAR magic */
                                                            patched = true;
                                                            break;
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                    }
                                    if (patched && scar_write_buffer_atomic(f_bad.path, raw.data(), raw.size()) == 0) {
                                        ScarQw4MetalEngine* m_bad = nullptr;
                                        setenv("SCAR_METAL_MOE_LRU_BUDGET_MB", "4", 1);
                                        setenv("SCAR_METAL_MOE_SLAB_STREAM", "1", 1);
                                        int ro = scar_qw4_metal_open(f_bad.path, f_eng.path, f_bpe.path, nullptr, &c2f3, &m_bad);
                                        unsetenv("SCAR_METAL_MOE_LRU_BUDGET_MB");
                                        unsetenv("SCAR_METAL_MOE_SLAB_STREAM");
                                        if (ro == 0 && m_bad != nullptr) {
                                            std::vector<float> lb(v2f3);
                                            ScarQw4StepMetrics mb = {};
                                            int rp = scar_qw4_metal_prefill_tokens(m_bad, p520.data(), cnt260, 0u, lb.data(), &mb);
                                            ok_y5 = (rp != 0);
                                        }
                                        if (m_bad) scar_qw4_metal_close(m_bad);
                                    }
                                }
                            }

                            wave2f3_ok = (ok_y1 && ok_y2 && ok_y3 && ok_y4 && ok_y5);
                            if (!wave2f3_ok) {
                                fprintf(stderr, "  [Gate 27y Wave 2F-3 Metal detail] y1=%d y2=%d y3=%d y4=%d y5=%d\n",
                                        ok_y1?1:0, ok_y2?1:0, ok_y3?1:0, ok_y4?1:0, ok_y5?1:0);
                            }
                        }

                        /* Gate 27z (Wave 2G-1): Exact GPU Speedup Verification:
                         *   (27z-1) ring_len=4 multi-overwrite inside SCAR_QW4_SC_PRE_BLK + Biorth + ring_fp16=1 + ring_elastic=0
                         *           + SCARQW4S snapshot round-trip + delta_bytes==0
                         *   (27z-2) ring_len=48 multi-bank (nb=4, FREEZE_ONCE spill, parallel elastic, kb=8 Biorth, ring_fp16=1)
                         *           hier_prune=0 (precomp+dirty-bitset) vs hier_prune=1 (live) -> 0.0-ULP memcmp==0 + CPU parity
                         *   (27z-3) Direct kernel verification: DeltaNet SIMD-16 (kd=128 V_TILE=8), SIMD-32 (kd=192 V_TILE=4),
                         *           fallback (tg_size=64!=128) + beta==0/alpha->0 vs single-token k_qw4_deltanet_recur + k_qw4_elem_op
                         *           (pack_rms_aux0 skip_rms/z_gate/row_stride tail preservation + DN_PREP_QK Law-7 extremes
                         *           +-FLT_MAX/+-1e20/1e-42/-0/NaN) + k_qw4_scache_score_precomp Law-7 extremes */
                        bool wave2g1_ok = false;
                        if (wave2f3_ok) {
                            ScarQw4ModelInfo i2g1 = {};
                            (void)scar_qw4_metal_get_info(m27, &i2g1);
                            const uint32_t v2g1 = i2g1.vocab_size;
                            bool ok_z1 = false, ok_z2 = false, ok_z3 = false;

                            /* 27z-1: ring_len=4 multi-overwrite inside SCAR_QW4_SC_PRE_BLK + ring_fp16=1 + ring_elastic=0 + SCARQW4S round-trip */
                            {
                                ScarQw4EngineConfig cz1 = cfg27;
                                cz1.ring_len       = 4u;
                                cz1.sink_len       = 2u;
                                cz1.biorth_slots   = 16u;
                                cz1.biorth_buckets = 2u;
                                cz1.ring_fp16      = 1;
                                cz1.ring_elastic   = 0;
                                cz1.surp_thresh    = 0.0f;
                                cz1.hier_prune     = 0;

                                ScarQw4MetalEngine *mp = nullptr, *ms = nullptr;
                                ScarQw4CpuEngine   *cp = nullptr;
                                if (scar_qw4_metal_open(f_mod.path, f_eng.path, f_bpe.path, nullptr, &cz1, &mp) == 0 &&
                                    scar_qw4_metal_open(f_mod.path, f_eng.path, f_bpe.path, nullptr, &cz1, &ms) == 0 &&
                                    scar_qw4_cpu_open(f_mod.path, f_eng.path, f_bpe.path, nullptr, &cz1, &cp) == 0) {
                                    const uint32_t n72 = 2u * SCAR_QW4_SC_PRE_BLK + 8u;
                                    std::vector<uint32_t> t72(n72);
                                    for (uint32_t k = 0u; k < n72; ++k) {
                                        t72[k] = 2u + (uint32_t)(scar_core_splitmix64((uint64_t)(k + 71u) * 0x9E3779B97F4A7C15ULL) % (v2g1 - 2u));
                                    }
                                    std::vector<float> lp(v2g1), ls(v2g1), lc(v2g1), lp2(v2g1), lr2(v2g1);
                                    ScarQw4StepMetrics mmp = {}, mms = {}, mcp = {}, m2 = {}, mr2 = {};
                                    bool seq_ok = true;
                                    for (uint32_t k = 0u; k < n72; ++k) {
                                        const uint32_t fl = (k + 1u < n72) ? SCAR_QW4_STEP_SKIP_READOUT : 0u;
                                        if (scar_qw4_metal_step_token_ex(ms, t72[k], fl, (fl == 0u) ? ls.data() : nullptr, &mms) != 0) {
                                            seq_ok = false; break;
                                        }
                                    }
                                    if (seq_ok &&
                                        scar_qw4_metal_prefill_tokens(mp, t72.data(), n72, 0u, lp.data(), &mmp) == 0 &&
                                        scar_qw4_cpu_prefill_tokens(cp, t72.data(), n72, 0u, lc.data(), &mcp) == 0 &&
                                        mmp.delta_bytes == 0 && mmp.chosen_token == mms.chosen_token &&
                                        mmp.chosen_token == mcp.chosen_token &&
                                        scar_test_cos_strict_f64(lp.data(), ls.data(), v2g1) > 0.999 &&
                                        scar_test_cos_strict_f64(lp.data(), lc.data(), v2g1) > 0.999) {
                                        /* SCARQW4S snapshot round-trip parity */
                                        size_t snap_sz = scar_qw4_metal_state_snapshot_bytes(mp);
                                        size_t snap_wr = 0u;
                                        std::vector<uint8_t> snap(snap_sz);
                                        if (snap_sz > 0u &&
                                            scar_qw4_metal_save_state_mem(mp, snap.data(), snap_sz, &snap_wr) == 0 &&
                                            snap_wr == snap_sz &&
                                            scar_qw4_metal_step_token(mp, t72[3], lp2.data(), &m2) == 0 &&
                                            scar_qw4_metal_load_state_mem(mp, snap.data(), snap_wr, 1) == 0 &&
                                            scar_qw4_metal_step_token(mp, t72[3], lr2.data(), &mr2) == 0 &&
                                            mr2.delta_bytes == 0 &&
                                            memcmp(lp2.data(), lr2.data(), (size_t)v2g1 * sizeof(float)) == 0) {
                                            ok_z1 = true;
                                        }
                                    }
                                }
                                if (cp) scar_qw4_cpu_close(cp);
                                if (ms) scar_qw4_metal_close(ms);
                                if (mp) scar_qw4_metal_close(mp);
                            }

                            /* 27z-2: Multi-bank (nb=4, FREEZE_ONCE spill, parallel elastic, kb=8 Biorth, ring_fp16=1)
                             *        hier_prune=0 (precomp+dirty-bitset) vs hier_prune=1 (live) -> 0.0-ULP memcmp==0! */
                            if (ok_z1) {
                                ScarQw4EngineConfig cz2_pre = cfg27;
                                cz2_pre.ring_len       = 48u;
                                cz2_pre.sink_len       = 2u;
                                cz2_pre.biorth_slots   = 64u;
                                cz2_pre.biorth_buckets = 8u;
                                cz2_pre.ring_fp16      = 1;
                                cz2_pre.ring_elastic   = 1;
                                cz2_pre.surp_thresh    = 0.0f;
                                cz2_pre.num_ring_banks = 4u;
                                cz2_pre.ring_banks[0]  = { 0u,  24u, SCAR_QW4_BANK_PROMOTE | SCAR_QW4_BANK_ELASTIC, 0u };
                                cz2_pre.ring_banks[1]  = { 24u,  8u, SCAR_QW4_BANK_FREEZE_ONCE, 0u };
                                cz2_pre.ring_banks[2]  = { 32u,  8u, SCAR_QW4_BANK_SUPERSEDE | SCAR_QW4_BANK_PROMOTE, 0u };
                                cz2_pre.ring_banks[3]  = { 40u,  8u, SCAR_QW4_BANK_PROMOTE, 0u };
                                cz2_pre.hier_prune     = 0;
                                ScarQw4EngineConfig cz2_hp = cz2_pre;
                                cz2_hp.hier_prune      = 1;

                                ScarQw4MetalEngine *m_pre = nullptr, *m_hp = nullptr;
                                ScarQw4CpuEngine   *c_ref = nullptr;
                                if (scar_qw4_metal_open(f_mod.path, f_eng.path, f_bpe.path, nullptr, &cz2_pre, &m_pre) == 0 &&
                                    scar_qw4_metal_open(f_mod.path, f_eng.path, f_bpe.path, nullptr, &cz2_hp,  &m_hp)  == 0 &&
                                    scar_qw4_cpu_open(f_mod.path, f_eng.path, f_bpe.path, nullptr, &cz2_pre, &c_ref) == 0) {
                                    const uint32_t n80 = 80u;
                                    std::vector<uint32_t> t80(n80);
                                    for (uint32_t k = 0u; k < n80; ++k) {
                                        t80[k] = 2u + (uint32_t)(scar_core_splitmix64((uint64_t)(k + 131u) * 0xBF58476D1CE4E5B9ULL) % (v2g1 - 2u));
                                    }
                                    std::vector<float> l_pre(v2g1), l_hp(v2g1), l_cpu(v2g1);
                                    ScarQw4StepMetrics mp_m = {}, mh_m = {}, mc_m = {};
                                    /* Route into Bank 1 (FREEZE_ONCE cap=8 -> spills to elastic Bank 0 after 8 tokens!) */
                                    const uint32_t rflags = (1u << SCAR_QW4_STEP_ROUTE_SHIFT);
                                    if (scar_qw4_metal_prefill_tokens(m_pre, t80.data(), n80, rflags, l_pre.data(), &mp_m) == 0 &&
                                        scar_qw4_metal_prefill_tokens(m_hp,  t80.data(), n80, rflags, l_hp.data(),  &mh_m) == 0 &&
                                        scar_qw4_cpu_prefill_tokens(c_ref,   t80.data(), n80, rflags, l_cpu.data(), &mc_m) == 0 &&
                                        mp_m.delta_bytes == 0 && mh_m.delta_bytes == 0 &&
                                        mp_m.chosen_token == mh_m.chosen_token && mp_m.chosen_token == mc_m.chosen_token &&
                                        scar_test_cos_strict_f64(l_pre.data(), l_hp.data(), v2g1) > 0.9999 &&
                                        scar_test_cos_strict_f64(l_pre.data(), l_cpu.data(), v2g1) > 0.9999) {
                                        ok_z2 = true;
                                    }
                                }
                                if (c_ref) scar_qw4_cpu_close(c_ref);
                                if (m_hp)  scar_qw4_metal_close(m_hp);
                                if (m_pre) scar_qw4_metal_close(m_pre);
                            }

                            /* 27z-3: Direct kernel verification (DeltaNet kd=128 SIMD-16, kd=192 SIMD-32, tg_size=64 fallback
                             *        + pack_rms_aux0 row_stride tail preservation + DN_PREP_QK & score_precomp Law-7 extremes) */
                            if (ok_z2) {
                                @autoreleasepool {
                                id<MTLDevice> dev_z = MTLCreateSystemDefaultDevice();
                                id<MTLCommandQueue> q_z = (dev_z != nil) ? [dev_z newCommandQueue] : nil;
                                NSArray<NSString*>* req_z = @[
                                    @"k_qw4_elem_op", @"k_qw4_deltanet_recur", @"k_qw4_deltanet_recur_batch",
                                    @"k_qw4_scache_score_precomp"
                                ];
                                id<MTLLibrary> lib_z = (dev_z != nil) ? scar_metal_load_library_common(
                                    dev_z, (const void*)&scar_metal_engine_load_zero_copy, "Gate27z", req_z) : nil;
                                id<MTLComputePipelineState> p_el = (lib_z != nil) ? scar_metal_make_pso_common(dev_z, lib_z, "k_qw4_elem_op", "Gate27z") : nil;
                                id<MTLComputePipelineState> p_d1 = (lib_z != nil) ? scar_metal_make_pso_common(dev_z, lib_z, "k_qw4_deltanet_recur", "Gate27z") : nil;
                                id<MTLComputePipelineState> p_db = (lib_z != nil) ? scar_metal_make_pso_common(dev_z, lib_z, "k_qw4_deltanet_recur_batch", "Gate27z") : nil;
                                id<MTLComputePipelineState> p_sp = (lib_z != nil) ? scar_metal_make_pso_common(dev_z, lib_z, "k_qw4_scache_score_precomp", "Gate27z") : nil;

                                if (q_z != nil && p_el != nil && p_d1 != nil && p_db != nil && p_sp != nil) {
                                    MTLResourceOptions shr = MTLResourceStorageModeShared;
                                    id<MTLBuffer> b_dum = [dev_z newBufferWithLength:256 options:shr];
                                    memset([b_dum contents], 0, 256);

                                    auto test_dn_reg = [&](uint32_t kd, uint32_t vd, uint32_t B_dn, uint32_t has_n, uint32_t dn_tg) -> bool {
                                        const uint32_t nk = 2u, nv = 2u;
                                        const uint32_t q_dim = nk * kd, v_tot = nv * vd, qkv_tot = 2u * q_dim + v_tot;
                                        std::vector<float> qkv(B_dn * qkv_tot), zraw(B_dn * v_tot), araw(B_dn * nv), braw(B_dn * nv);
                                        std::vector<float> alog(nv, -1.5f), dtb(nv, 0.25f), nw(vd, 1.1f);
                                        for (size_t i = 0u; i < qkv.size(); ++i) qkv[i] = 0.25f * sinf((float)(i + 1u) * 0.37f);
                                        for (size_t i = 0u; i < zraw.size(); ++i) zraw[i] = 0.4f * cosf((float)(i + 3u) * 0.23f);
                                        for (size_t i = 0u; i < araw.size(); ++i) { araw[i] = -0.3f + 0.1f * (float)(i & 7u); braw[i] = 0.2f * (float)((int)(i & 3u) - 1); }
                                        if (B_dn >= 4u) { braw[nv] = -1000.0f; araw[2u * nv] = 1000.0f; } /* exercise beta==0 & alpha->0 */

                                        id<MTLBuffer> b_qkv1 = [dev_z newBufferWithBytes:qkv.data() length:qkv.size() * 4u options:shr];
                                        id<MTLBuffer> b_qkvb = [dev_z newBufferWithBytes:qkv.data() length:qkv.size() * 4u options:shr];
                                        id<MTLBuffer> b_z    = [dev_z newBufferWithBytes:zraw.data() length:zraw.size() * 4u options:shr];
                                        id<MTLBuffer> b_a    = [dev_z newBufferWithBytes:araw.data() length:araw.size() * 4u options:shr];
                                        id<MTLBuffer> b_b    = [dev_z newBufferWithBytes:braw.data() length:braw.size() * 4u options:shr];
                                        id<MTLBuffer> b_al   = [dev_z newBufferWithBytes:alog.data() length:alog.size() * 4u options:shr];
                                        id<MTLBuffer> b_dt   = [dev_z newBufferWithBytes:dtb.data()  length:dtb.size()  * 4u options:shr];
                                        id<MTLBuffer> b_nw   = [dev_z newBufferWithBytes:nw.data()   length:nw.size()   * 4u options:shr];
                                        id<MTLBuffer> b_s1   = [dev_z newBufferWithLength:(size_t)nv * kd * vd * 4u options:shr];
                                        id<MTLBuffer> b_sb   = [dev_z newBufferWithLength:(size_t)nv * kd * vd * 4u options:shr];
                                        id<MTLBuffer> b_y1   = [dev_z newBufferWithLength:(size_t)B_dn * v_tot * 4u options:shr];
                                        id<MTLBuffer> b_yb   = [dev_z newBufferWithLength:(size_t)B_dn * v_tot * 4u options:shr];
                                        memset([b_s1 contents], 0, (size_t)nv * kd * vd * 4u);
                                        memset([b_sb contents], 0, (size_t)nv * kd * vd * 4u);

                                        ScarGpuDeltaNetStepParams dp = {};
                                        dp.d_model = vd; dp.num_k_heads = nk; dp.num_v_heads = nv;
                                        dp.k_head_dim = kd; dp.v_head_dim = vd; dp.conv_kernel = 4u;
                                        dp.batch_size = B_dn; dp.has_norm = has_n; dp.has_z_gate = 1u;

                                        id<MTLCommandBuffer> cb = [q_z commandBuffer];
                                        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                                        /* Reference: B_dn sequential k_qw4_deltanet_recur steps */
                                        ScarGpuDeltaNetStepParams dp1 = dp; dp1.batch_size = 1u;
                                        for (uint32_t b = 0u; b < B_dn; ++b) {
                                            [enc setComputePipelineState:p_d1];
                                            [enc setBytes:&dp1 length:sizeof(dp1) atIndex:0];
                                            [enc setBuffer:b_qkv1 offset:(NSUInteger)b * qkv_tot * 4u atIndex:1];
                                            [enc setBuffer:b_z    offset:(NSUInteger)b * v_tot * 4u   atIndex:2];
                                            [enc setBuffer:b_a    offset:(NSUInteger)b * nv * 4u      atIndex:3];
                                            [enc setBuffer:b_b    offset:(NSUInteger)b * nv * 4u      atIndex:4];
                                            [enc setBuffer:b_al   offset:0 atIndex:5];
                                            [enc setBuffer:b_dt   offset:0 atIndex:6];
                                            [enc setBuffer:b_nw   offset:0 atIndex:7];
                                            [enc setBuffer:b_s1   offset:0 atIndex:8];
                                            [enc setBuffer:b_y1   offset:(NSUInteger)b * v_tot * 4u   atIndex:9];
                                            [enc dispatchThreadgroups:MTLSizeMake(nv, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                                        }
                                        /* Candidate: DN_PREP_QK -> register-resident recur_batch -> hoisted RMS_2E+z_gate */
                                        ScarGpuQw4ElemParams qkep = {};
                                        qkep.dim = kd; qkep.num_groups = nk; qkep.group_dim = qkv_tot;
                                        qkep.mode = SCAR_QW4_ELEM_MODE_DN_PREP_QK; qkep.alpha = 1.0f / sqrtf((float)kd);
                                        [enc setComputePipelineState:p_el];
                                        [enc setBytes:&qkep length:sizeof(qkep) atIndex:0];
                                        [enc setBuffer:b_dum offset:0 atIndex:1]; [enc setBuffer:b_dum offset:0 atIndex:2];
                                        [enc setBuffer:b_dum offset:0 atIndex:3]; [enc setBuffer:b_qkvb offset:0 atIndex:4];
                                        [enc setBuffer:b_dum offset:0 atIndex:5]; [enc setBuffer:b_dum offset:0 atIndex:6];
                                        [enc dispatchThreadgroups:MTLSizeMake(2u * nk, B_dn, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                                        const uint32_t vt = scar_core_qw4_dn_v_tile(kd, vd, dn_tg);
                                        [enc setComputePipelineState:p_db];
                                        [enc setBytes:&dp length:sizeof(dp) atIndex:0];
                                        [enc setBuffer:b_qkvb offset:0 atIndex:1]; [enc setBuffer:b_z offset:0 atIndex:2];
                                        [enc setBuffer:b_a offset:0 atIndex:3];    [enc setBuffer:b_b offset:0 atIndex:4];
                                        [enc setBuffer:b_al offset:0 atIndex:5];   [enc setBuffer:b_dt offset:0 atIndex:6];
                                        [enc setBuffer:b_nw offset:0 atIndex:7];   [enc setBuffer:b_sb offset:0 atIndex:8];
                                        [enc setBuffer:b_yb offset:0 atIndex:9];
                                        [enc dispatchThreadgroups:MTLSizeMake(nv, (vd + vt - 1u) / vt, 1) threadsPerThreadgroup:MTLSizeMake(dn_tg, 1, 1)];

                                        ScarGpuQw4ElemParams rep = {};
                                        rep.dim = vd; rep.num_groups = nv; rep.group_dim = 0u;
                                        rep.mode = SCAR_QW4_ELEM_MODE_RMS_2E;
                                        rep.aux0 = scar_core_qw4_pack_rms_aux0(has_n ? 1 : 0, has_n ? 0 : 1, 1, 0u);
                                        rep.aux1 = 0u;
                                        [enc setComputePipelineState:p_el];
                                        [enc setBytes:&rep length:sizeof(rep) atIndex:0];
                                        [enc setBuffer:b_yb offset:0 atIndex:1]; [enc setBuffer:b_nw offset:0 atIndex:2];
                                        [enc setBuffer:b_z  offset:0 atIndex:3]; [enc setBuffer:b_yb offset:0 atIndex:4];
                                        [enc setBuffer:b_dum offset:0 atIndex:5]; [enc setBuffer:b_dum offset:0 atIndex:6];
                                        [enc dispatchThreadgroups:MTLSizeMake(nv, B_dn, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                                        [enc endEncoding];
                                        if (scar_metal_commit_and_wait_common(cb, -1) != 0) return false;
                                        const float* y1p = (const float*)[b_y1 contents];
                                        const float* ybp = (const float*)[b_yb contents];
                                        const float* s1p = (const float*)[b_s1 contents];
                                        const float* sbp = (const float*)[b_sb contents];
                                        return (scar_test_cos_strict_f64(y1p, ybp, (size_t)B_dn * v_tot) > 0.999999 &&
                                                scar_test_cos_strict_f64(s1p, sbp, (size_t)nv * kd * vd) > 0.999999);
                                    };

                                    /* Law-7 extremes on DN_PREP_QK, row_stride tail preservation on RMS_2E, & score_precomp extremes */
                                    bool ok_l7 = false;
                                    {
                                        const uint32_t hd = 64u, nq = 2u, nkv = 1u, rl = 4u, bmax = 4u, tblk = 4u;
                                        std::vector<float> q_adv(tblk * nq * hd, 0.0f);
                                        std::vector<uint16_t> rk_adv(rl * nkv * hd, 0x3C00u);
                                        q_adv[0] = 1.0e20f; q_adv[1] = -1.0e20f; q_adv[2] = 1.0e-42f; q_adv[3] = static_cast<float>(NAN);
                                        rk_adv[0] = 0x0001u; rk_adv[1] = 0x7C00u; rk_adv[2] = 0x7E00u; rk_adv[3] = 0x3C00u;
                                        std::vector<float> dn_adv(2u * hd, 0.0f);
                                        dn_adv[0] = FLT_MAX; dn_adv[1] = -FLT_MAX; dn_adv[2] = 1.0e20f; dn_adv[3] = -1.0e20f;
                                        dn_adv[4] = 1.0e-42f; dn_adv[5] = -0.0f; dn_adv[6] = static_cast<float>(NAN); dn_adv[7] = 1.0f;
                                        dn_adv[hd + 0u] = -1.0e20f; dn_adv[hd + 1u] = 1.0e-42f; dn_adv[hd + 2u] = static_cast<float>(NAN);
                                        std::vector<float> rs_buf(2u * 2u * hd, 7.25f);
                                        for (uint32_t i = 0u; i < hd; ++i) {
                                            rs_buf[i] = 0.5f + 0.01f * (float)i;
                                            rs_buf[2u * hd + i] = -0.5f - 0.01f * (float)i;
                                        }
                                        std::vector<uint32_t> meta(scar_core_qw4_sc_meta_len_ex(nkv, 1u, 1u), 0u);
                                        meta[1] = rl;
                                        std::vector<uint32_t> raux(scar_core_qw4_ring_aux_rows(nkv, 0, 0, 1) * rl, 0u);
                                        id<MTLBuffer> b_qa = [dev_z newBufferWithBytes:q_adv.data() length:q_adv.size() * 4u options:shr];
                                        id<MTLBuffer> b_rk = [dev_z newBufferWithBytes:rk_adv.data() length:rk_adv.size() * 2u options:shr];
                                        id<MTLBuffer> b_bk = [dev_z newBufferWithLength:(size_t)nkv * bmax * hd * 4u options:shr];
                                        id<MTLBuffer> b_bkn = [dev_z newBufferWithLength:(size_t)nkv * bmax * 4u options:shr];
                                        memset([b_bkn contents], 0, (size_t)nkv * bmax * 4u);
                                        id<MTLBuffer> b_mt = [dev_z newBufferWithBytes:meta.data() length:meta.size() * 4u options:shr];
                                        id<MTLBuffer> b_ra = [dev_z newBufferWithBytes:raux.data() length:raux.size() * 4u options:shr];
                                        id<MTLBuffer> b_ps = [dev_z newBufferWithLength:(size_t)(tblk + 1u) * nq * (rl + bmax) * 4u options:shr];
                                        memset([b_ps contents], 0, (size_t)(tblk + 1u) * nq * (rl + bmax) * 4u);
                                        id<MTLBuffer> b_dl = [dev_z newBufferWithLength:64 options:shr];
                                        memset([b_dl contents], 0xFF, 64);
                                        id<MTLBuffer> b_dn = [dev_z newBufferWithBytes:dn_adv.data() length:dn_adv.size() * 4u options:shr];
                                        id<MTLBuffer> b_rs = [dev_z newBufferWithBytes:rs_buf.data() length:rs_buf.size() * 4u options:shr];

                                        ScarGpuQw4ScacheParams psp = {};
                                        psp.d_model = hd; psp.q_in_dim = nq * hd; psp.kv_in_dim = nkv * hd;
                                        psp.ring_len = rl; psp.biorth_slots = bmax; psp.head_dim = hd;
                                        psp.n_q_heads = nq; psp.n_kv_heads = nkv; psp.step_idx = 10u;
                                        psp.so2_phase_dim = 64u; psp.so2_base_freq = SCAR_QW4_SO2_BASE_FREQ_F32;
                                        psp.ring_beta = SCAR_QW4_SCACHE_RING_BETA_F32;
                                        psp.bank_cfg = scar_core_qw4_pack_bank_cfg(1u, 0u, 0xFFu, 1u);
                                        psp.bank_ctrl_flags = scar_core_qw4_pack_bank_ctrl(1, 0, 0, 0u) |
                                                              scar_core_qw4_pack_sc_pre_ctrl(1, tblk);

                                        ScarGpuQw4ElemParams qk_adv = {};
                                        qk_adv.dim = hd; qk_adv.num_groups = 1u; qk_adv.group_dim = 2u * hd;
                                        qk_adv.mode = SCAR_QW4_ELEM_MODE_DN_PREP_QK; qk_adv.alpha = 1.0f / sqrtf((float)hd);

                                        ScarGpuQw4ElemParams rs_ep = {};
                                        rs_ep.dim = hd; rs_ep.num_groups = 1u; rs_ep.group_dim = 0u;
                                        rs_ep.mode = SCAR_QW4_ELEM_MODE_RMS_2E;
                                        rs_ep.aux0 = scar_core_qw4_pack_rms_aux0(0, 0, 0, 2u * hd);
                                        rs_ep.aux1 = 0u;

                                        id<MTLCommandBuffer> cb = [q_z commandBuffer];
                                        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                                        [enc setComputePipelineState:p_sp];
                                        [enc setBytes:&psp length:sizeof(psp) atIndex:0];
                                        [enc setBuffer:b_qa offset:0 atIndex:1]; [enc setBuffer:b_rk offset:0 atIndex:2];
                                        [enc setBuffer:b_bk offset:0 atIndex:3]; [enc setBuffer:b_mt offset:0 atIndex:4];
                                        [enc setBuffer:b_ra offset:0 atIndex:5]; [enc setBuffer:b_ps offset:0 atIndex:6];
                                        [enc setBuffer:b_dl offset:0 atIndex:7]; [enc setBuffer:b_bkn offset:0 atIndex:8];
                                        [enc setBuffer:b_dum offset:0 atIndex:9];
                                        [enc dispatchThreadgroups:MTLSizeMake(nkv, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                                        [enc setComputePipelineState:p_el];
                                        [enc setBytes:&qk_adv length:sizeof(qk_adv) atIndex:0];
                                        [enc setBuffer:b_dum offset:0 atIndex:1]; [enc setBuffer:b_dum offset:0 atIndex:2];
                                        [enc setBuffer:b_dum offset:0 atIndex:3]; [enc setBuffer:b_dn  offset:0 atIndex:4];
                                        [enc setBuffer:b_dum offset:0 atIndex:5]; [enc setBuffer:b_dum offset:0 atIndex:6];
                                        [enc dispatchThreadgroups:MTLSizeMake(2u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                                        [enc setComputePipelineState:p_el];
                                        [enc setBytes:&rs_ep length:sizeof(rs_ep) atIndex:0];
                                        [enc setBuffer:b_rs  offset:0 atIndex:1]; [enc setBuffer:b_dum offset:0 atIndex:2];
                                        [enc setBuffer:b_dum offset:0 atIndex:3]; [enc setBuffer:b_rs  offset:0 atIndex:4];
                                        [enc setBuffer:b_dum offset:0 atIndex:5]; [enc setBuffer:b_dum offset:0 atIndex:6];
                                        [enc dispatchThreadgroups:MTLSizeMake(1u, 2u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                                        [enc endEncoding];
                                        if (scar_metal_commit_and_wait_common(cb, -1) == 0) {
                                            const float* psp_out = (const float*)[b_ps contents];
                                            const uint32_t* dlp  = (const uint32_t*)[b_dl contents];
                                            const float* dn_out  = (const float*)[b_dn contents];
                                            const float* rs_out  = (const float*)[b_rs contents];
                                            bool fin = (dlp[0] == 0u);
                                            for (uint32_t i = 0u; i < tblk * nq * (rl + bmax); ++i) {
                                                if (!scar_isfinite_f32(psp_out[i])) { fin = false; break; }
                                            }
                                            for (uint32_t i = 0u; i < 2u * hd && fin; ++i) {
                                                if (!scar_isfinite_f32(dn_out[i])) { fin = false; break; }
                                            }
                                            for (uint32_t b = 0u; b < 2u && fin; ++b) {
                                                for (uint32_t i = 0u; i < hd; ++i) {
                                                    if (!scar_isfinite_f32(rs_out[b * 2u * hd + i]) ||
                                                        rs_out[b * 2u * hd + hd + i] != 7.25f) {
                                                        fin = false; break;
                                                    }
                                                }
                                            }
                                            ok_l7 = fin;
                                        }
                                    }

                                    ok_z3 = (test_dn_reg(128u, 16u, 16u, 1u, 128u) &&
                                             test_dn_reg(128u, 16u, 12u, 0u, 128u) &&
                                             test_dn_reg(192u,  8u,  8u, 1u, 128u) &&
                                             test_dn_reg( 64u,  8u,  4u, 1u,  64u) &&
                                             ok_l7);
                                }
                                }
                            }

                            /* 27z-4 (Wave 2G-2): kb=32 / biorth=128 (b_sub=4 -> guaranteed drain) / unit(k_old_rot) /
                             *        per-hkv SEMA / value-guarded dedup + inverse-SO(2) .uscar v2 RRR drain +
                             *        post-drain CPU==Metal parity + SCARQW4S v2 round-trip (delta_bytes == 0!) */
                            bool ok_z4 = false;
                            if (ok_z3) {
                                ScarQw4EngineConfig cz4 = cfg27;
                                cz4.ring_len       = 24u;
                                cz4.sink_len       = 2u;
                                cz4.biorth_slots   = 128u;
                                cz4.biorth_buckets = 32u;
                                cz4.ring_fp16      = 1;
                                cz4.ring_elastic   = 1;
                                cz4.surp_thresh    = 0.0f;
                                cz4.so2_phase_dim  = 64u;
                                cz4.hier_prune     = 0;

                                ScopedTempFile f_u2g2_m("g27z4_m", ".uscar");
                                ScopedTempFile f_u2g2_c("g27z4_c", ".uscar");
                                unlink(f_u2g2_m.path);
                                unlink(f_u2g2_c.path);
                                if (uscar_v2_create_file_excl(f_u2g2_m.path, i2g1.d_model, i2g1.d_model, 4u, 8u, 8u, nullptr, nullptr) == 0 &&
                                    uscar_v2_create_file_excl(f_u2g2_c.path, i2g1.d_model, i2g1.d_model, 4u, 8u, 8u, nullptr, nullptr) == 0) {
                                    ScarQw4MetalEngine *mz4 = nullptr;
                                    ScarQw4CpuEngine   *cz4e = nullptr;
                                    if (scar_qw4_metal_open(f_mod.path, f_eng.path, f_bpe.path, f_u2g2_m.path, &cz4, &mz4) == 0 &&
                                        scar_qw4_cpu_open  (f_mod.path, f_eng.path, f_bpe.path, f_u2g2_c.path, &cz4, &cz4e) == 0) {
                                        const uint32_t n220 = 220u;
                                        std::vector<uint32_t> t220(n220);
                                        for (uint32_t k = 0u; k < n220; ++k) {
                                            /* Include repeated adjacent tokens to exercise SO(2) unit(k_old_rot) & value-guarded dedup */
                                            if (k >= 10u && k <= 14u) t220[k] = 3u;
                                            else t220[k] = 2u + (uint32_t)(scar_core_splitmix64((uint64_t)(k + 211u) * 0x9E3779B97F4A7C15ULL) % (v2g1 - 2u));
                                        }
                                        std::vector<float> lm4(v2g1), lc4(v2g1), lm4_a(v2g1), lc4_a(v2g1), lm4_b(v2g1);
                                        ScarQw4StepMetrics mm4 = {}, mc4 = {}, ma4 = {}, mca4 = {}, mb4 = {};
                                        if (scar_qw4_metal_prefill_tokens(mz4,  t220.data(), n220, 0u, lm4.data(), &mm4) == 0 &&
                                            scar_qw4_cpu_prefill_tokens  (cz4e, t220.data(), n220, 0u, lc4.data(), &mc4) == 0 &&
                                            mm4.delta_bytes == 0 && mm4.chosen_token == mc4.chosen_token &&
                                            scar_test_cos_strict_f64(lm4.data(), lc4.data(), v2g1) > 0.9999) {
                                            size_t s4_sz = scar_qw4_metal_state_snapshot_bytes(mz4);
                                            size_t s4_wr = 0u;
                                            std::vector<uint8_t> s4_buf(s4_sz);
                                            uint32_t dr_m = 0u, dr_c = 0u;
                                            uint64_t dh_m = 0ULL, dh_c = 0ULL;
                                            int drc_m = scar_qw4_metal_uscar_drain_biorth(mz4,  1u, &dr_m, &dh_m);
                                            int drc_c = scar_qw4_cpu_uscar_drain_biorth  (cz4e, 1u, &dr_c, &dh_c);
                                            if (drc_m == 1 && drc_c == 1 && dr_m >= 1u && dr_c >= 1u && s4_sz > 0u &&
                                                scar_qw4_metal_save_state_mem(mz4, s4_buf.data(), s4_sz, &s4_wr) == 0 &&
                                                s4_wr == s4_sz &&
                                                scar_qw4_metal_step_token(mz4,  t220[5], lm4_a.data(), &ma4) == 0 &&
                                                scar_qw4_cpu_step_token  (cz4e, t220[5], lc4_a.data(), &mca4) == 0 &&
                                                scar_test_cos_strict_f64(lm4_a.data(), lc4_a.data(), v2g1) > 0.999 &&
                                                scar_qw4_metal_load_state_mem(mz4, s4_buf.data(), s4_wr, 1) == 0 &&
                                                scar_qw4_metal_step_token(mz4, t220[5], lm4_b.data(), &mb4) == 0 &&
                                                mb4.delta_bytes == 0 &&
                                                memcmp(lm4_a.data(), lm4_b.data(), (size_t)v2g1 * sizeof(float)) == 0) {
                                                ok_z4 = true;
                                            }
                                        }
                                    }
                                    if (cz4e) scar_qw4_cpu_close(cz4e);
                                    if (mz4)  scar_qw4_metal_close(mz4);
                                }
                            }

                            wave2g1_ok = (ok_z1 && ok_z2 && ok_z3 && ok_z4);
                            if (!wave2g1_ok) {
                                fprintf(stderr, "  [Gate 27z Wave 2G Metal detail] z1=%d z2=%d z3=%d z4=%d\n",
                                        ok_z1?1:0, ok_z2?1:0, ok_z3?1:0, ok_z4?1:0);
                            }
                        }

                        /* Gate 27aa (Wave 2H-1):
                         *   (27aa-1) 6c < 9.5 KiB streaming SRAM dense d_work fallback (cand_cnt=128 > 64 + Law-7 extreme V mask)
                         *   (27aa-2) 6p GQA-8 SGM two-sided Holder sub-half guard ([1.0, 2.682e-7], [1.0, 1e-10], [1e20, 1e-20]) + n_pre==0 dirty zero
                         *   (27aa-3) Batched k_qw4_engram_fuse (B=32 > ple_rlen, BOTH pr==hc*D AND pr==D,hc==4) -> 0.0-ULP memcmp==0 vs B sequential dispatches! */
                        bool wave2h1_ok = false;
                        if (wave2g1_ok) {
                            @autoreleasepool {
                            id<MTLDevice> dev_h = MTLCreateSystemDefaultDevice();
                            id<MTLCommandQueue> q_h = (dev_h != nil) ? [dev_h newCommandQueue] : nil;
                            NSArray<NSString*>* req_h = @[
                                @"k_qw4_scache_mh_recall", @"k_qw4_scache_score_precomp", @"k_qw4_engram_fuse"
                            ];
                            id<MTLLibrary> lib_h = (dev_h != nil) ? scar_metal_load_library_common(
                                dev_h, (const void*)&scar_metal_engine_load_zero_copy, "Gate27aa", req_h) : nil;
                            id<MTLComputePipelineState> p_rc = (lib_h != nil) ? scar_metal_make_pso_common(dev_h, lib_h, "k_qw4_scache_mh_recall", "Gate27aa") : nil;
                            id<MTLComputePipelineState> p_sp = (lib_h != nil) ? scar_metal_make_pso_common(dev_h, lib_h, "k_qw4_scache_score_precomp", "Gate27aa") : nil;
                            id<MTLComputePipelineState> p_ef = (lib_h != nil) ? scar_metal_make_pso_common(dev_h, lib_h, "k_qw4_engram_fuse", "Gate27aa") : nil;
                            bool ok_aa1 = false, ok_aa2 = false, ok_aa3 = false;
                            if (q_h != nil && p_rc != nil && p_sp != nil && p_ef != nil) {
                                MTLResourceOptions shr = MTLResourceStorageModeShared;

                                /* 27aa-1: Streaming 6c dense d_work fallback (n_tot=192: empty tile [0..63] t_nz==0 before active tiles [64..191]
                                 * cand_cnt=128 > 64, verifying Law-3 uniform barrier + zero WAR race on s_ured[0] + Law-7 V mask) */
                                {
                                    const uint32_t hd = 32u, rl = 192u, bm = 4u;
                                    std::vector<float> qr(hd, 0.25f), rk(rl * hd, 0.25f), rv(rl * hd, 2.0f);
                                    for (uint32_t j = 0u; j < 64u; ++j) {
                                        for (uint32_t c = 0u; c < hd; ++c) {
                                            rk[j * hd + c] = -10.0f; /* negative score -> Tsallis prob == 0.0 -> empty tile 0! */
                                            rv[j * hd + c] = -999.0f;
                                        }
                                    }
                                    /* Channel 0 uses extreme 1e35f / 1e-42f in active tile 1 to exercise s_v_slow_mask 2^E fallback! */
                                    rv[64u * hd] = 1.0e35f; rv[65u * hd] = 1.0e-42f;
                                    std::vector<float> wf(hd * hd, 0.0f), bk(bm * hd, 0.0f), bv(bm * hd, 0.0f);
                                    std::vector<uint32_t> bkn(bm, 0u), zero_u(rl, 0u), meta(scar_core_qw4_sc_meta_len(1u), 0u);
                                    meta[1] = rl;
                                    id<MTLBuffer> b_q = [dev_h newBufferWithBytes:qr.data() length:qr.size()*4u options:shr];
                                    id<MTLBuffer> b_wf = [dev_h newBufferWithBytes:wf.data() length:wf.size()*4u options:shr];
                                    id<MTLBuffer> b_rk = [dev_h newBufferWithBytes:rk.data() length:rk.size()*4u options:shr];
                                    id<MTLBuffer> b_rv = [dev_h newBufferWithBytes:rv.data() length:rv.size()*4u options:shr];
                                    id<MTLBuffer> b_bv = [dev_h newBufferWithBytes:bv.data() length:bv.size()*4u options:shr];
                                    id<MTLBuffer> b_bk = [dev_h newBufferWithBytes:bk.data() length:bk.size()*4u options:shr];
                                    id<MTLBuffer> b_bkn = [dev_h newBufferWithBytes:bkn.data() length:bkn.size()*4u options:shr];
                                    id<MTLBuffer> b_mt = [dev_h newBufferWithBytes:meta.data() length:meta.size()*4u options:shr];
                                    id<MTLBuffer> b_y  = [dev_h newBufferWithLength:hd * 4u options:shr];
                                    id<MTLBuffer> b_ra = [dev_h newBufferWithBytes:zero_u.data() length:rl*4u options:shr];
                                    id<MTLBuffer> b_ba = [dev_h newBufferWithBytes:zero_u.data() length:bm*4u options:shr];
                                    id<MTLBuffer> b_du = [dev_h newBufferWithLength:256 options:shr];
                                    memset([b_du contents], 0, 256);
                                    id<MTLBuffer> b_wk = [dev_h newBufferWithLength:(rl + bm) * 4u options:shr];
                                    ScarGpuQw4ScacheParams sp = {};
                                    sp.d_model = hd; sp.h_kv_sub = 1u; sp.q_in_dim = hd; sp.kv_in_dim = hd;
                                    sp.ring_len = rl; sp.biorth_slots = bm; sp.sub_d = hd; sp.head_dim = hd;
                                    sp.n_q_heads = 1u; sp.n_kv_heads = 1u; sp.step_idx = rl;
                                    sp.sal_decay = 0.995f; sp.ring_beta = 0.5f;
                                    ok_aa1 = true;
                                    const NSUInteger tg_modes[2] = { 256u, 128u }; /* 256: register-resident r_sc[17]; 128: dense d_work fallback */
                                    for (int ti = 0; ti < 2 && ok_aa1; ++ti) {
                                        memset([b_y contents], 0, hd * 4u);
                                        id<MTLCommandBuffer> cb = [q_h commandBuffer];
                                        id<MTLComputeCommandEncoder> ec = [cb computeCommandEncoder];
                                        [ec setComputePipelineState:p_rc];
                                        [ec setBytes:&sp length:sizeof(sp) atIndex:0];
                                        [ec setBuffer:b_q offset:0 atIndex:1]; [ec setBuffer:b_wf offset:0 atIndex:2];
                                        [ec setBuffer:b_rk offset:0 atIndex:3]; [ec setBuffer:b_rv offset:0 atIndex:4];
                                        [ec setBuffer:b_bv offset:0 atIndex:5]; [ec setBuffer:b_bk offset:0 atIndex:6];
                                        [ec setBuffer:b_mt offset:0 atIndex:7]; [ec setBuffer:b_y  offset:0 atIndex:8];
                                        [ec setBuffer:b_du offset:0 atIndex:9]; [ec setBuffer:b_du offset:0 atIndex:10];
                                        [ec setBuffer:b_ra offset:0 atIndex:11]; [ec setBuffer:b_ba offset:0 atIndex:12];
                                        [ec setBuffer:b_du offset:0 atIndex:13]; [ec setBuffer:b_du offset:0 atIndex:14];
                                        [ec setBuffer:b_wk offset:0 atIndex:15]; [ec setBuffer:b_du offset:0 atIndex:16];
                                        [ec setBuffer:b_bkn offset:0 atIndex:17];
                                        [ec dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg_modes[ti], 1, 1)];
                                        [ec endEncoding];
                                        if (scar_metal_commit_and_wait_common(cb, -1) != 0) {
                                            ok_aa1 = false;
                                        } else {
                                            const float* yo = (const float*)[b_y contents];
                                            if (!scar_isfinite_f32(yo[0]) || !(yo[0] > 1.0e32f)) ok_aa1 = false;
                                            for (uint32_t c = 1u; c < hd && ok_aa1; ++c) {
                                                if (!(fabsf(yo[c] - 2.0f) < 1.0e-3f)) ok_aa1 = false;
                                            }
                                        }
                                    }
                                    /* Stage A-1 Round-3 regression: odd n_u==3 (rl=768) where window 0 flushes >64 active slots
                                     * with any_slow==1 leaving buf_cnt==0 and trailing windows [256..767] have win_tot==0 (bank=0 exit)! */
                                    if (ok_aa1) {
                                        const uint32_t rl3 = 768u;
                                        std::vector<float> rk3(rl3 * hd, -10.0f), rv3(rl3 * hd, -999.0f);
                                        for (uint32_t j = 0u; j < 128u; ++j) {
                                            for (uint32_t c = 0u; c < hd; ++c) { rk3[j * hd + c] = 0.25f; rv3[j * hd + c] = 2.0f; }
                                        }
                                        rv3[0] = 1.0e35f; rv3[hd] = 1.0e-42f;
                                        std::vector<uint32_t> z3(rl3, 0u), mt3(scar_core_qw4_sc_meta_len(1u), 0u);
                                        mt3[1] = rl3;
                                        id<MTLBuffer> b_rk3 = [dev_h newBufferWithBytes:rk3.data() length:rk3.size()*4u options:shr];
                                        id<MTLBuffer> b_rv3 = [dev_h newBufferWithBytes:rv3.data() length:rv3.size()*4u options:shr];
                                        id<MTLBuffer> b_ra3 = [dev_h newBufferWithBytes:z3.data()  length:rl3*4u options:shr];
                                        id<MTLBuffer> b_mt3 = [dev_h newBufferWithBytes:mt3.data() length:mt3.size()*4u options:shr];
                                        id<MTLBuffer> b_wk3 = [dev_h newBufferWithLength:(rl3 + bm) * 4u options:shr];
                                        ScarGpuQw4ScacheParams sp3 = sp;
                                        sp3.ring_len = rl3; sp3.step_idx = rl3;
                                        memset([b_y contents], 0, hd * 4u);
                                        id<MTLCommandBuffer> cb = [q_h commandBuffer];
                                        id<MTLComputeCommandEncoder> ec = [cb computeCommandEncoder];
                                        [ec setComputePipelineState:p_rc];
                                        [ec setBytes:&sp3 length:sizeof(sp3) atIndex:0];
                                        [ec setBuffer:b_q offset:0 atIndex:1]; [ec setBuffer:b_wf offset:0 atIndex:2];
                                        [ec setBuffer:b_rk3 offset:0 atIndex:3]; [ec setBuffer:b_rv3 offset:0 atIndex:4];
                                        [ec setBuffer:b_bv offset:0 atIndex:5]; [ec setBuffer:b_bk offset:0 atIndex:6];
                                        [ec setBuffer:b_mt3 offset:0 atIndex:7]; [ec setBuffer:b_y  offset:0 atIndex:8];
                                        [ec setBuffer:b_du offset:0 atIndex:9]; [ec setBuffer:b_du offset:0 atIndex:10];
                                        [ec setBuffer:b_ra3 offset:0 atIndex:11]; [ec setBuffer:b_ba offset:0 atIndex:12];
                                        [ec setBuffer:b_du offset:0 atIndex:13]; [ec setBuffer:b_du offset:0 atIndex:14];
                                        [ec setBuffer:b_wk3 offset:0 atIndex:15]; [ec setBuffer:b_du offset:0 atIndex:16];
                                        [ec setBuffer:b_bkn offset:0 atIndex:17];
                                        [ec dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                                        [ec endEncoding];
                                        if (scar_metal_commit_and_wait_common(cb, -1) != 0) {
                                            ok_aa1 = false;
                                        } else {
                                            const float* yo = (const float*)[b_y contents];
                                            if (!scar_isfinite_f32(yo[0]) || !(yo[0] > 1.0e32f)) ok_aa1 = false;
                                            for (uint32_t c = 1u; c < hd && ok_aa1; ++c) {
                                                if (!(fabsf(yo[c] - 2.0f) < 1.0e-3f)) ok_aa1 = false;
                                            }
                                        }
                                    }
                                }

                                /* 27aa-2: 6p GQA-8 SGM two-sided Holder sub-half guard + exact 2^E fallback + n_pre==0 dirty zero */
                                if (ok_aa1) {
                                    const uint32_t hd = 64u, nkv = 1u, nq = 8u, rl = 4u, bm = 4u, tblk = 4u;
                                    std::vector<float> q_rot(tblk * nq * hd, 0.0f);
                                    std::vector<float> rk(rl * nkv * hd, 0.0f);
                                    std::vector<float> bk(nkv * bm * hd, 0.0f);
                                    std::vector<uint32_t> bkn(nkv * bm, 0u);
                                    /* Query 0: [1.0, 2.682e-7]; Key 0: [0.0, 1.0] -> exact dot = 2.682e-7 */
                                    q_rot[0] = 1.0f; q_rot[1] = 2.682e-7f;
                                    rk[1] = 1.0f;
                                    /* Query 1: [1.0, 1e-10]; Key 1: [0.0, 1.0] -> exact dot = 1e-10 (0 in FP16!) */
                                    q_rot[hd + 0u] = 1.0f; q_rot[hd + 1u] = 1.0e-10f;
                                    rk[hd + 1u] = 1.0f;
                                    /* Query 2: [1e20, 1e-20]; Key 2: [0.0, 1e20] -> exact dot = 1.0 (0 in FP16!) */
                                    q_rot[2u * hd + 0u] = 1.0e20f; q_rot[2u * hd + 1u] = 1.0e-20f;
                                    rk[2u * hd + 1u] = 1.0e20f;
                                    /* Query 3: normal unit vector against Biorth key with packed knorm=16.0 */
                                    q_rot[3u * hd + 0u] = 1.0f;
                                    bk[0] = 1.0f;
                                    bkn[0] = scar_core_qw4_knorm_pack_u32(0.5f, 5); /* 0.5 * 32 = 16.0 */
                                    std::vector<uint32_t> meta(scar_core_qw4_sc_meta_len_ex(nkv, 1u, 1u), 0u);
                                    meta[1] = rl;
                                    meta[SCAR_QW4_SC_META_HDR_LEN + SCAR_QW4_SC_META_KV_BCNT_OFF] = 1u;
                                    std::vector<uint32_t> meta0(scar_core_qw4_sc_meta_len_ex(nkv, 1u, 1u), 0u); /* n_pre == 0 */
                                    id<MTLBuffer> b_q = [dev_h newBufferWithBytes:q_rot.data() length:q_rot.size()*4u options:shr];
                                    id<MTLBuffer> b_rk = [dev_h newBufferWithBytes:rk.data() length:rk.size()*4u options:shr];
                                    id<MTLBuffer> b_bk = [dev_h newBufferWithBytes:bk.data() length:bk.size()*4u options:shr];
                                    id<MTLBuffer> b_bkn = [dev_h newBufferWithBytes:bkn.data() length:bkn.size()*4u options:shr];
                                    id<MTLBuffer> b_mt = [dev_h newBufferWithBytes:meta.data() length:meta.size()*4u options:shr];
                                    id<MTLBuffer> b_m0 = [dev_h newBufferWithBytes:meta0.data() length:meta0.size()*4u options:shr];
                                    id<MTLBuffer> b_du = [dev_h newBufferWithLength:256 options:shr];
                                    id<MTLBuffer> b_ps = [dev_h newBufferWithLength:(size_t)(tblk + 1u) * nq * (rl + bm) * 4u options:shr];
                                    id<MTLBuffer> b_dl = [dev_h newBufferWithLength:64 options:shr];
                                    memset([b_dl contents], 0xFF, 64);
                                    memset([b_ps contents], 0, (size_t)(tblk + 1u) * nq * (rl + bm) * 4u);
                                    ScarGpuQw4ScacheParams psp = {};
                                    psp.d_model = hd; psp.q_in_dim = nq * hd; psp.kv_in_dim = nkv * hd;
                                    psp.ring_len = rl; psp.biorth_slots = bm; psp.head_dim = hd;
                                    psp.n_q_heads = nq; psp.n_kv_heads = nkv; psp.step_idx = 10u;
                                    psp.ring_beta = 0.5f;
                                    psp.bank_cfg = scar_core_qw4_pack_bank_cfg(1u, 0u, 0xFFu, 1u);
                                    psp.bank_ctrl_flags = scar_core_qw4_pack_sc_pre_ctrl(1, tblk);
                                    id<MTLCommandBuffer> cb = [q_h commandBuffer];
                                    id<MTLComputeCommandEncoder> ec = [cb computeCommandEncoder];
                                    /* First dispatch with n_pre == 0 to verify d_sc_dirty_log is STILL zeroed! */
                                    [ec setComputePipelineState:p_sp];
                                    [ec setBytes:&psp length:sizeof(psp) atIndex:0];
                                    [ec setBuffer:b_q offset:0 atIndex:1]; [ec setBuffer:b_rk offset:0 atIndex:2];
                                    [ec setBuffer:b_bk offset:0 atIndex:3]; [ec setBuffer:b_m0 offset:0 atIndex:4];
                                    [ec setBuffer:b_du offset:0 atIndex:5]; [ec setBuffer:b_ps offset:0 atIndex:6];
                                    [ec setBuffer:b_dl offset:0 atIndex:7]; [ec setBuffer:b_bkn offset:0 atIndex:8];
                                    [ec setBuffer:b_du offset:0 atIndex:9];
                                    [ec dispatchThreadgroups:MTLSizeMake(nkv, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                                    /* Second dispatch with full adversarial keys */
                                    [ec setBuffer:b_mt offset:0 atIndex:4];
                                    [ec dispatchThreadgroups:MTLSizeMake(nkv, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                                    [ec endEncoding];
                                    if (scar_metal_commit_and_wait_common(cb, -1) == 0) {
                                        const uint32_t* dlp = (const uint32_t*)[b_dl contents];
                                        const float* ps     = (const float*)[b_ps contents];
                                        const float sc      = 0.5f / sqrtf((float)hd); /* 0.0625f */
                                        const size_t stride = (size_t)(rl + bm);
                                        float s0 = ps[0u * stride + 0u];
                                        float s1 = ps[1u * stride + 1u];
                                        float s2 = ps[2u * stride + 2u];
                                        float s3 = ps[3u * stride + rl];
                                        ok_aa2 = (dlp[0] == 0u) &&
                                                 (fabsf(s0 - 2.682e-7f * sc) < 1.0e-11f) &&
                                                 (fabsf(s1 - 1.0e-10f  * sc) < 1.0e-15f) &&
                                                 (fabsf(s2 - 1.0f      * sc) < 1.0e-5f) &&
                                                 (fabsf(s3 - 16.0f     * sc) < 1.0e-5f);
                                    }
                                }

                                /* 27aa-3: Batched k_qw4_engram_fuse (B=32 > ple_rlen=10, BOTH pr==hc*D AND pr==D,hc==4) -> 0.0-ULP memcmp==0 */
                                if (ok_aa2) {
                                    auto check_engram_batch = [&](uint32_t hc_t, uint32_t pr_t) -> bool {
                                        const uint32_t D_t = 32u, B_t = 32u, ck_t = 4u, dil_t = 3u;
                                        const uint32_t rlen_t = scar_core_ple_conv_ring_len(ck_t, dil_t); /* 10 < B_t=32! */
                                        std::vector<float> k_in(B_t * pr_t), v_in(B_t * D_t), h_in(B_t * hc_t * D_t);
                                        std::vector<float> nk(pr_t), nq(pr_t), nc(pr_t), cr_in(rlen_t * pr_t);
                                        std::vector<uint16_t> cw(pr_t * ck_t);
                                        for (size_t i = 0u; i < k_in.size(); ++i)  k_in[i] = 0.3f * sinf((float)(i + 1u) * 0.29f);
                                        for (size_t i = 0u; i < v_in.size(); ++i)  v_in[i] = 0.4f * cosf((float)(i + 3u) * 0.19f);
                                        for (size_t i = 0u; i < h_in.size(); ++i)  h_in[i] = 0.2f * sinf((float)(i + 7u) * 0.13f);
                                        for (size_t i = 0u; i < nk.size(); ++i)    { nk[i] = 0.1f; nq[i] = -0.05f; nc[i] = 0.15f; }
                                        for (size_t i = 0u; i < cr_in.size(); ++i) cr_in[i] = 0.17f * cosf((float)(i + 5u) * 0.31f);
                                        for (size_t i = 0u; i < cw.size(); ++i)    cw[i] = 0x3800u; /* 0.5 in FP16 */

                                        id<MTLBuffer> bk1 = [dev_h newBufferWithBytes:k_in.data() length:k_in.size()*4u options:shr];
                                        id<MTLBuffer> bk2 = [dev_h newBufferWithBytes:k_in.data() length:k_in.size()*4u options:shr];
                                        id<MTLBuffer> bv  = [dev_h newBufferWithBytes:v_in.data() length:v_in.size()*4u options:shr];
                                        id<MTLBuffer> bh1 = [dev_h newBufferWithBytes:h_in.data() length:h_in.size()*4u options:shr];
                                        id<MTLBuffer> bh2 = [dev_h newBufferWithBytes:h_in.data() length:h_in.size()*4u options:shr];
                                        id<MTLBuffer> bnk = [dev_h newBufferWithBytes:nk.data() length:nk.size()*4u options:shr];
                                        id<MTLBuffer> bnq = [dev_h newBufferWithBytes:nq.data() length:nq.size()*4u options:shr];
                                        id<MTLBuffer> bnc = [dev_h newBufferWithBytes:nc.data() length:nc.size()*4u options:shr];
                                        id<MTLBuffer> bcw = [dev_h newBufferWithBytes:cw.data() length:cw.size()*2u options:shr];
                                        id<MTLBuffer> br1 = [dev_h newBufferWithBytes:cr_in.data() length:cr_in.size()*4u options:shr];
                                        id<MTLBuffer> br2 = [dev_h newBufferWithBytes:cr_in.data() length:cr_in.size()*4u options:shr];
                                        id<MTLBuffer> bg1 = [dev_h newBufferWithLength:B_t * pr_t * 4u options:shr];
                                        id<MTLBuffer> bg2 = [dev_h newBufferWithLength:B_t * pr_t * 4u options:shr];

                                        const uint32_t base_pos = 7u;
                                        const uint32_t base_flags = SCAR_QW4_ENGRAM_FLAG_HAS_CONV | SCAR_QW4_ENGRAM_FLAG_HAS_NORM_KEY |
                                                                    SCAR_QW4_ENGRAM_FLAG_HAS_NORM_QUERY | SCAR_QW4_ENGRAM_FLAG_HAS_NORM_CONV;
                                        const NSUInteger ef_tg = scar_metal_clamped_tg_256(p_ef);
                                        id<MTLCommandBuffer> cb = [q_h commandBuffer];
                                        id<MTLComputeCommandEncoder> ec = [cb computeCommandEncoder];
                                        [ec setComputePipelineState:p_ef];
                                        [ec setBuffer:bnk offset:0 atIndex:3]; [ec setBuffer:bcw offset:0 atIndex:4];
                                        [ec setBuffer:bnq offset:0 atIndex:7]; [ec setBuffer:bnc offset:0 atIndex:8];
                                        /* Reference: B_t sequential B==1 dispatches */
                                        [ec setBuffer:br1 offset:0 atIndex:5]; [ec setBuffer:bg1 offset:0 atIndex:9];
                                        for (uint32_t b = 0u; b < B_t; ++b) {
                                            ScarGpuEngramFuseParams fp1 = {};
                                            fp1.d_model = D_t; fp1.hc_count = hc_t; fp1.conv_kernel = ck_t;
                                            fp1.e_dim = pr_t; fp1.batch_size = 1u; fp1.flags = base_flags;
                                            fp1.conv_dilation = dil_t; fp1.conv_pos = (base_pos + b) % rlen_t;
                                            [ec setBytes:&fp1 length:sizeof(fp1) atIndex:0];
                                            [ec setBuffer:bk1 offset:(NSUInteger)b * pr_t * 4u atIndex:1];
                                            [ec setBuffer:bv  offset:(NSUInteger)b * D_t * 4u  atIndex:2];
                                            [ec setBuffer:bh1 offset:(NSUInteger)b * hc_t * D_t * 4u atIndex:6];
                                            [ec dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(ef_tg, 1, 1)];
                                        }
                                        /* Candidate: 2-dispatch batched Engram fuse */
                                        const uint32_t ns = (pr_t == hc_t * D_t) ? hc_t : 1u;
                                        ScarGpuEngramFuseParams fpb = {};
                                        fpb.d_model = D_t; fpb.hc_count = hc_t; fpb.conv_kernel = ck_t;
                                        fpb.e_dim = pr_t; fpb.batch_size = B_t; fpb.flags = base_flags;
                                        fpb.conv_dilation = dil_t; fpb.conv_pos = base_pos % rlen_t;
                                        [ec setBytes:&fpb length:sizeof(fpb) atIndex:0];
                                        [ec setBuffer:bk2 offset:0 atIndex:1]; [ec setBuffer:bv  offset:0 atIndex:2];
                                        [ec setBuffer:br2 offset:0 atIndex:5]; [ec setBuffer:bh2 offset:0 atIndex:6];
                                        [ec setBuffer:bg2 offset:0 atIndex:9];
                                        [ec dispatchThreadgroups:MTLSizeMake(ns, B_t, 1) threadsPerThreadgroup:MTLSizeMake(ef_tg, 1, 1)];
                                        fpb.flags |= SCAR_QW4_ENGRAM_FLAG_BATCH_CONV_ONLY;
                                        [ec setBytes:&fpb length:sizeof(fpb) atIndex:0];
                                        [ec dispatchThreadgroups:MTLSizeMake((pr_t + ef_tg - 1u) / ef_tg, 1, 1) threadsPerThreadgroup:MTLSizeMake(ef_tg, 1, 1)];
                                        [ec endEncoding];
                                        if (scar_metal_commit_and_wait_common(cb, -1) != 0) return false;
                                        return (memcmp([bh1 contents], [bh2 contents], h_in.size() * 4u) == 0 &&
                                                memcmp([br1 contents], [br2 contents], cr_in.size() * 4u) == 0);
                                    };
                                    ok_aa3 = check_engram_batch(4u, 128u) && check_engram_batch(4u, 32u);
                                }
                            }
                            wave2h1_ok = (ok_aa1 && ok_aa2 && ok_aa3);
                            if (!wave2h1_ok) {
                                fprintf(stderr, "  [Gate 27aa Wave 2H-1 Metal detail] aa1=%d aa2=%d aa3=%d\n",
                                        ok_aa1?1:0, ok_aa2?1:0, ok_aa3?1:0);
                            }
                            }
                        }

                        /* Gate 27ab (Wave 2H-2 / Stage A-2):
                         *   (27ab-1) Chunked Parallel SCache T_chunk=64 + BIORTH_FP16 + kb=128 (pre-evict parity, post-evict vs C99, SCARQW4S v2 round-trip)
                         *   (27ab-2) Direct k_qw4_scache_mh_recall_chunk at n_tot=6148 > 4352 (2-pass active-set filter + zero-write cold Law-7 2^E + tie overflow)
                         *   (27ab-3) Direct bucket-parallel k_qw4_scache_mh_biorth_update Grid=(n_kv,16,1) concurrent atomic CAS d_drain_meta + BIORTH_FP16 */
                        bool wave2h2_ok = false;
                        {
                            bool ok_ab1 = false, ok_ab2 = false, ok_ab3 = false;
                            /* 27ab-1: End-to-end Chunked T_chunk=64 + BIORTH_FP16 + kb=128 + SCARQW4S v2 round-trip */
                            {
                                ScarQw4EngineConfig cab;
                                scar_qw4_default_engine_config(&cab);
                                cab.ring_len       = 256u;
                                cab.sink_len       = 4u;
                                cab.biorth_slots   = 512u;
                                cab.biorth_buckets = 128u;
                                cab.ring_fp16      = 1;
                                cab.biorth_fp16    = 1;
                                cab.ring_elastic   = 1;
                                cab.surp_thresh    = 0.0f;
                                ScarQw4MetalEngine *m_seq = nullptr, *m_chk = nullptr, *m_ld = nullptr;
                                ScarQw4CpuEngine   *c_ref = nullptr;
                                if (scar_qw4_metal_open(f_mod.path, f_eng.path, f_bpe.path, nullptr, &cab, &m_seq) == 0 &&
                                    scar_qw4_metal_open(f_mod.path, f_eng.path, f_bpe.path, nullptr, &cab, &m_chk) == 0 &&
                                    scar_qw4_metal_open(f_mod.path, f_eng.path, f_bpe.path, nullptr, &cab, &m_ld)  == 0 &&
                                    scar_qw4_cpu_open  (f_mod.path, f_eng.path, f_bpe.path, nullptr, &cab, &c_ref) == 0) {
                                    ScarQw4ModelInfo info_ab = {};
                                    bool pre_ok = (scar_qw4_metal_get_info(m_chk, &info_ab) == 0 && info_ab.biorth_fp16 == 1u && info_ab.vocab_size > 0u);
                                    const uint32_t Vab = pre_ok ? info_ab.vocab_size : 1u;
                                    std::vector<uint32_t> toks_pre(64u), toks_post(320u);
                                    for (uint32_t i = 0u; i < 64u; ++i)  toks_pre[i]  = (i * 11u + 3u) % Vab;
                                    for (uint32_t i = 0u; i < 320u; ++i) toks_post[i] = (i * 17u + 5u) % Vab;
                                    std::vector<float> lg_s(Vab, 0.0f), lg_c(Vab, 0.0f), lg_cpu(Vab, 0.0f), lg_r1(Vab, 0.0f), lg_r2(Vab, 0.0f);
                                    ScarQw4StepMetrics ms = {}, mc = {}, mr1 = {}, mr2 = {};
                                    for (uint32_t i = 0u; i < 64u && pre_ok; ++i) {
                                        if (scar_qw4_metal_step_token(m_seq, toks_pre[i], (i + 1u == 64u) ? lg_s.data() : nullptr, &ms) != 0) pre_ok = false;
                                        if (scar_qw4_cpu_step_token(c_ref, toks_pre[i], nullptr, &ms) != 0) pre_ok = false;
                                    }
                                    if (pre_ok && scar_qw4_metal_prefill_tokens(m_chk, toks_pre.data(), 64u, 0u, lg_c.data(), &mc) == 0 && mc.delta_bytes == 0) {
                                        float max_d = 0.0f;
                                        for (uint32_t v = 0u; v < Vab; ++v) {
                                            float d = fabsf(lg_s[v] - lg_c[v]);
                                            if (!scar_isfinite_f32(lg_c[v]) || d > max_d) max_d = (!scar_isfinite_f32(lg_c[v])) ? 1e30f : d;
                                        }
                                        if (max_d > 5.0e-3f) pre_ok = false;
                                    } else {
                                        pre_ok = false;
                                    }
                                    bool post_ok = pre_ok;
                                    for (uint32_t i = 0u; i < 320u && post_ok; ++i) {
                                        if (scar_qw4_cpu_step_token(c_ref, toks_post[i], (i + 1u == 320u) ? lg_cpu.data() : nullptr, &ms) != 0) post_ok = false;
                                    }
                                    if (post_ok && scar_qw4_metal_prefill_tokens(m_chk, toks_post.data(), 320u, 0u, lg_c.data(), &mc) == 0 && mc.delta_bytes == 0) {
                                        double dot_v = 0.0, na = 0.0, nb2 = 0.0;
                                        for (uint32_t v = 0u; v < Vab; ++v) {
                                            if (!scar_isfinite_f32(lg_c[v])) { post_ok = false; break; }
                                            dot_v += (double)lg_c[v] * (double)lg_cpu[v];
                                            na    += (double)lg_c[v] * (double)lg_c[v];
                                            nb2   += (double)lg_cpu[v] * (double)lg_cpu[v];
                                        }
                                        double cs = (na > 0.0 && nb2 > 0.0) ? (dot_v / (sqrt(na) * sqrt(nb2))) : 0.0;
                                        if (cs < 0.98) post_ok = false;
                                    } else {
                                        post_ok = false;
                                    }
                                    bool rt_ok = false;
                                    if (post_ok) {
                                        size_t ssz = scar_qw4_metal_state_snapshot_bytes(m_chk);
                                        std::vector<uint8_t> sbuf(ssz, 0u);
                                        size_t swr = 0u;
                                        if (ssz > 0u &&
                                            scar_qw4_metal_save_state_mem(m_chk, sbuf.data(), sbuf.size(), &swr) == 0 && swr == ssz &&
                                            scar_qw4_metal_load_state_mem(m_ld, sbuf.data(), swr, 1) == 0 &&
                                            scar_qw4_metal_step_token(m_chk, 9u % Vab, lg_r1.data(), &mr1) == 0 &&
                                            scar_qw4_metal_step_token(m_ld,  9u % Vab, lg_r2.data(), &mr2) == 0) {
                                            rt_ok = (memcmp(lg_r1.data(), lg_r2.data(), (size_t)Vab * sizeof(float)) == 0);
                                        }
                                    }
                                    ok_ab1 = (pre_ok && post_ok && rt_ok);
                                }
                                if (m_seq) scar_qw4_metal_close(m_seq);
                                if (m_chk) scar_qw4_metal_close(m_chk);
                                if (m_ld)  scar_qw4_metal_close(m_ld);
                                if (c_ref) scar_qw4_cpu_close(c_ref);
                            }

                            /* 27ab-2 & 27ab-3: Direct Metal kernel verification for 6c_chunk (n_tot=6148 > 4352, zero-write, Law-7 2^E, tie overflow)
                             * and bucket-parallel 6b (Grid=(2,16,1), concurrent atomic CAS drain + BIORTH_FP16) */
                            @autoreleasepool {
                                id<MTLDevice> dev_ab = MTLCreateSystemDefaultDevice();
                                id<MTLCommandQueue> q_ab = (dev_ab != nil) ? [dev_ab newCommandQueue] : nil;
                                NSArray<NSString*>* req_ab = @[@"k_qw4_scache_mh_recall_chunk", @"k_qw4_scache_mh_biorth_update"];
                                id<MTLLibrary> lib_ab = (dev_ab != nil) ? scar_metal_load_library_common(
                                    dev_ab, (const void*)&scar_metal_engine_load_zero_copy, "Gate27ab", req_ab) : nil;
                                id<MTLComputePipelineState> p_rc_chk = (lib_ab != nil) ? scar_metal_make_pso_common(dev_ab, lib_ab, "k_qw4_scache_mh_recall_chunk", "Gate27ab") : nil;
                                id<MTLComputePipelineState> p_bio_ab = (lib_ab != nil) ? scar_metal_make_pso_common(dev_ab, lib_ab, "k_qw4_scache_mh_biorth_update", "Gate27ab") : nil;

                                if (q_ab != nil && p_rc_chk != nil) {
                                    const uint32_t n_q = 1u, n_kv = 1u, hd = 32u, rl = 2048u, bmax = 4096u, kb = 64u, b_sub = 64u, sink_len = 0u, t_cnt = 4u;
                                    const uint32_t slot_stride = rl + bmax + sink_len; /* 6144; n_tot = 6144 + (sb+1) = 6148 > 4352! */
                                    const uint32_t meta_u32 = scar_core_qw4_sc_meta_len_ex(n_kv, 1u, kb);
                                    const uint32_t bkn_u32  = scar_core_qw4_biorth_knorm_words(n_kv, bmax, 1);
                                    MTLResourceOptions shr = MTLResourceStorageModeShared;
                                    id<MTLBuffer> b_qraw  = [dev_ab newBufferWithLength:t_cnt * hd * 4u options:shr];
                                    id<MTLBuffer> b_qkrot = [dev_ab newBufferWithLength:t_cnt * (n_q + n_kv) * hd * 4u options:shr];
                                    id<MTLBuffer> b_vchk  = [dev_ab newBufferWithLength:t_cnt * hd * 4u options:shr];
                                    id<MTLBuffer> b_wf    = [dev_ab newBufferWithLength:hd * hd * 4u options:shr];
                                    id<MTLBuffer> b_rv    = [dev_ab newBufferWithLength:rl * hd * 4u options:shr];
                                    id<MTLBuffer> b_bv    = [dev_ab newBufferWithLength:bmax * hd * 2u options:shr];
                                    id<MTLBuffer> b_meta  = [dev_ab newBufferWithLength:meta_u32 * 4u options:shr];
                                    id<MTLBuffer> b_ysc   = [dev_ab newBufferWithLength:t_cnt * hd * 4u options:shr];
                                    id<MTLBuffer> b_dum   = [dev_ab newBufferWithLength:256u options:shr];
                                    id<MTLBuffer> b_ra    = [dev_ab newBufferWithLength:rl * 4u options:shr];
                                    id<MTLBuffer> b_ba    = [dev_ab newBufferWithLength:bmax * 4u options:shr];
                                    id<MTLBuffer> b_pre   = [dev_ab newBufferWithLength:t_cnt * slot_stride * 4u options:shr];
                                    id<MTLBuffer> b_bkn   = [dev_ab newBufferWithLength:bkn_u32 * 4u options:shr];
                                    if (b_qraw && b_qkrot && b_vchk && b_wf && b_rv && b_bv && b_meta && b_ysc && b_dum && b_ra && b_ba && b_pre && b_bkn) {
                                        memset([b_qraw contents], 0, [b_qraw length]);
                                        memset([b_qkrot contents], 0, [b_qkrot length]);
                                        memset([b_vchk contents], 0, [b_vchk length]);
                                        memset([b_wf contents], 0, [b_wf length]);
                                        memset([b_rv contents], 0, [b_rv length]);
                                        memset([b_bv contents], 0, [b_bv length]);
                                        memset([b_meta contents], 0, [b_meta length]);
                                        memset([b_ra contents], 0, [b_ra length]);
                                        memset([b_ba contents], 0, [b_ba length]);
                                        memset([b_bkn contents], 0, [b_bkn length]);
                                        uint32_t* mp = static_cast<uint32_t*>([b_meta contents]);
                                        mp[0] = 0u; mp[1] = rl; mp[2] = 0u; mp[4] = 0u;
                                        for (uint32_t k = 0u; k < kb; ++k) mp[scar_core_qw4_sc_meta_kv_off(0u, k, kb) + SCAR_QW4_SC_META_KV_BCNT_OFF] = b_sub;
                                        /* Put distinct BIORTH_FP16 value at Biorth slot 3000 + Law-7 1e38f at ch 0 */
                                        uint16_t* bvh = static_cast<uint16_t*>([b_bv contents]);
                                        uint32_t* bke = static_cast<uint32_t*>([b_bkn contents]) + scar_core_qw4_biorth_bkvexp_off(n_kv, bmax);
                                        int ve_b = scar_core_qw4_ring_fp16_exp_from_amax_u32(scar_f32_to_bits(1.0e38f));
                                        bke[3000u] = scar_core_qw4_ring_fp16_pack_exp_u32(0, ve_b);
                                        bvh[3000u * hd + 0u] = (uint16_t)scar_core_qw4_ring_fp16_encode_elem_u16(1.0e38f, ve_b);
                                        bvh[3000u * hd + 1u] = (uint16_t)scar_core_qw4_ring_fp16_encode_elem_u16(0.5e38f, ve_b);
                                        /* Case A: Peaked score at Biorth slot 3000 (hits 2-pass active-set filter + zero-write cold Law-7 2^E!) */
                                        float* pre_p = static_cast<float*>([b_pre contents]);
                                        for (uint32_t i = 0u; i < t_cnt * slot_stride; ++i) pre_p[i] = -10.0f;
                                        for (uint32_t sb = 0u; sb < t_cnt; ++sb) pre_p[sb * slot_stride + rl + 3000u] = 20.0f;
                                        std::vector<float> pre_snap(t_cnt * slot_stride);
                                        memcpy(pre_snap.data(), pre_p, pre_snap.size() * sizeof(float));

                                        ScarGpuQw4ScacheParams sp_ab = {};
                                        sp_ab.d_model = hd; sp_ab.h_kv_sub = 1u; sp_ab.q_in_dim = hd; sp_ab.kv_in_dim = hd;
                                        sp_ab.ring_len = rl; sp_ab.biorth_slots = bmax; sp_ab.sub_d = hd; sp_ab.head_dim = hd;
                                        sp_ab.n_q_heads = n_q; sp_ab.n_kv_heads = n_kv; sp_ab.step_idx = 5000u;
                                        sp_ab.ring_beta = 1.0f;
                                        sp_ab.bank_cfg = scar_core_qw4_pack_bank_cfg(1u, 0u, 0xFFu, kb);
                                        sp_ab.bank_ctrl_flags = SCAR_QW4_SC_CTRL_BIORTH_FP16 | SCAR_QW4_SC_CTRL_CHUNK_BIT |
                                                                scar_core_qw4_pack_sc_pre_ctrl(1, t_cnt);

                                        auto run_chk = [&]() -> bool {
                                            id<MTLCommandBuffer> cb = [q_ab commandBuffer];
                                            id<MTLComputeCommandEncoder> ec = (cb != nil) ? [cb computeCommandEncoder] : nil;
                                            if (cb == nil || ec == nil) return false;
                                            [ec setComputePipelineState:p_rc_chk];
                                            [ec setBytes:&sp_ab length:sizeof(sp_ab) atIndex:0];
                                            [ec setBuffer:b_qraw  offset:0 atIndex:1];
                                            [ec setBuffer:b_qkrot offset:0 atIndex:2];
                                            [ec setBuffer:b_vchk  offset:0 atIndex:3];
                                            [ec setBuffer:b_wf    offset:0 atIndex:4];
                                            [ec setBuffer:b_rv    offset:0 atIndex:5];
                                            [ec setBuffer:b_bv    offset:0 atIndex:6];
                                            [ec setBuffer:b_meta  offset:0 atIndex:7];
                                            [ec setBuffer:b_ysc   offset:0 atIndex:8];
                                            [ec setBuffer:b_dum   offset:0 atIndex:9];
                                            [ec setBuffer:b_dum   offset:0 atIndex:10];
                                            [ec setBuffer:b_ra    offset:0 atIndex:11];
                                            [ec setBuffer:b_ba    offset:0 atIndex:12];
                                            [ec setBuffer:b_pre   offset:0 atIndex:13];
                                            [ec setBuffer:b_bkn   offset:0 atIndex:14];
                                            [ec dispatchThreadgroups:MTLSizeMake(n_q, t_cnt, 1) threadsPerThreadgroup:MTLSizeMake(256u, 1, 1)];
                                            [ec endEncoding];
                                            return scar_metal_commit_and_wait_common(cb, -1) == 0;
                                        };
                                        bool ok_peak = false, ok_ovf = false;
                                        if (run_chk() && memcmp(pre_p, pre_snap.data(), pre_snap.size() * sizeof(float)) == 0) {
                                            const float* yp = static_cast<const float*>([b_ysc contents]);
                                            ok_peak = true;
                                            for (uint32_t sb = 0u; sb < t_cnt; ++sb) {
                                                float y0 = yp[sb * hd + 0u];
                                                float y1 = yp[sb * hd + 1u];
                                                if (!scar_isfinite_f32(y0) || fabsf(y0 - 1.0e38f) > 5.0e35f ||
                                                    !scar_isfinite_f32(y1) || fabsf(y1 - 0.5e38f) > 5.0e35f) {
                                                    ok_peak = false;
                                                }
                                            }
                                        }
                                        /* Case B: All-equal scores (0.0f across 6148 slots -> forces active-set overflow into 100% zero-write streaming!) */
                                        for (uint32_t i = 0u; i < t_cnt * slot_stride; ++i) pre_p[i] = 0.0f;
                                        memcpy(pre_snap.data(), pre_p, pre_snap.size() * sizeof(float));
                                        float* rvp = static_cast<float*>([b_rv contents]);
                                        for (uint32_t i = 0u; i < rl * hd; ++i) rvp[i] = 2.0f;
                                        bke[3000u] = scar_core_qw4_ring_fp16_pack_exp_u32(0, 0);
                                        bvh[3000u * hd + 0u] = (uint16_t)scar_core_qw4_ring_fp16_encode_elem_u16(0.0f, 0);
                                        bvh[3000u * hd + 1u] = (uint16_t)scar_core_qw4_ring_fp16_encode_elem_u16(0.0f, 0);
                                        if (run_chk() && memcmp(pre_p, pre_snap.data(), pre_snap.size() * sizeof(float)) == 0) {
                                            const float* yp = static_cast<const float*>([b_ysc contents]);
                                            ok_ovf = true;
                                            for (uint32_t sb = 0u; sb < t_cnt; ++sb) {
                                                float expect = (2.0f * (float)rl) / (float)(rl + bmax + sb + 1u);
                                                if (!scar_isfinite_f32(yp[sb * hd + 0u]) || fabsf(yp[sb * hd + 0u] - expect) > 1.0e-3f) {
                                                    ok_ovf = false;
                                                }
                                            }
                                        }
                                        ok_ab2 = (ok_peak && ok_ovf);
                                    }
                                }

                                /* 27ab-3: Bucket-parallel 6b Grid=(2,16,1) concurrent atomic CAS d_drain_meta + BIORTH_FP16 */
                                if (q_ab != nil && p_bio_ab != nil) {
                                    const uint32_t n_kv = 2u, hd = 16u, kv_dim = n_kv * hd, D = 32u, kb = 16u, b_sub = 4u, b_tot = kb * b_sub, t_cnt = 16u;
                                    const uint32_t meta_u32 = scar_core_qw4_sc_meta_len_ex(n_kv, 1u, kb);
                                    const uint32_t bkn_u32  = scar_core_qw4_biorth_knorm_words(n_kv, b_tot, 1);
                                    const size_t ws_bytes   = (size_t)(scar_core_qw4_work_sc_chunk_off(D, kv_dim, n_kv, kb, b_sub) +
                                                                       SCAR_QW4_SC_PRE_BLK * scar_core_qw4_work_sc_chunk_rec_floats(kv_dim, n_kv)) * sizeof(float);
                                    const size_t dr_sz      = (size_t)n_kv * (size_t)SCAR_QW4_RRR_DRAIN_RING_CAP *
                                                              (size_t)scar_core_qw4_rrr_drain_rec_floats(hd) * sizeof(float);
                                    const size_t dm_sz      = (size_t)n_kv * sizeof(uint32_t);
                                    if (ws_bytes > 0u && dr_sz > 0u && dm_sz > 0u) {
                                        MTLResourceOptions shr = MTLResourceStorageModeShared;
                                        id<MTLBuffer> b_ws   = [dev_ab newBufferWithLength:ws_bytes options:shr];
                                        id<MTLBuffer> b_meta = [dev_ab newBufferWithLength:meta_u32 * 4u options:shr];
                                        id<MTLBuffer> b_bk   = [dev_ab newBufferWithLength:n_kv * b_tot * hd * 2u options:shr];
                                        id<MTLBuffer> b_bv   = [dev_ab newBufferWithLength:n_kv * b_tot * hd * 2u options:shr];
                                        id<MTLBuffer> b_bkn  = [dev_ab newBufferWithLength:bkn_u32 * 4u options:shr];
                                        id<MTLBuffer> b_sal  = [dev_ab newBufferWithLength:n_kv * b_tot * 4u options:shr];
                                        id<MTLBuffer> b_bir  = [dev_ab newBufferWithLength:n_kv * b_tot * 4u options:shr];
                                        id<MTLBuffer> b_uloo = [dev_ab newBufferWithLength:n_kv * b_tot * 4u options:shr];
                                        id<MTLBuffer> b_ba   = [dev_ab newBufferWithLength:n_kv * b_tot * 4u options:shr];
                                        id<MTLBuffer> b_ginv = [dev_ab newBufferWithLength:n_kv * kb * b_sub * b_sub * 4u options:shr];
                                        id<MTLBuffer> b_dbuf = [dev_ab newBufferWithLength:dr_sz options:shr];
                                        id<MTLBuffer> b_dmet = [dev_ab newBufferWithLength:dm_sz options:shr];
                                        id<MTLBuffer> b_dum  = [dev_ab newBufferWithLength:64u options:shr];
                                        if (b_ws && b_meta && b_bk && b_bv && b_bkn && b_sal && b_bir && b_uloo && b_ba && b_ginv && b_dbuf && b_dmet && b_dum) {
                                            memset([b_ws contents],   0, [b_ws length]);
                                            memset([b_meta contents], 0, [b_meta length]);
                                            memset([b_bk contents],   0, [b_bk length]);
                                            memset([b_bv contents],   0, [b_bv length]);
                                            memset([b_bkn contents],  0, [b_bkn length]);
                                            memset([b_sal contents],  0, [b_sal length]);
                                            memset([b_bir contents],  0, [b_bir length]);
                                            memset([b_uloo contents], 0, [b_uloo length]);
                                            memset([b_ba contents],   0, [b_ba length]);
                                            memset([b_ginv contents], 0, [b_ginv length]);
                                            memset([b_dbuf contents], 0, [b_dbuf length]);
                                            memset([b_dmet contents], 0, [b_dmet length]);
                                            uint32_t* mp  = static_cast<uint32_t*>([b_meta contents]);
                                            uint16_t* bkh = static_cast<uint16_t*>([b_bk contents]);
                                            uint16_t* bvh = static_cast<uint16_t*>([b_bv contents]);
                                            uint32_t* bkn = static_cast<uint32_t*>([b_bkn contents]);
                                            uint32_t* bke = bkn + scar_core_qw4_biorth_bkvexp_off(n_kv, b_tot);
                                            float*    sal = static_cast<float*>([b_sal contents]);
                                            float*    ul  = static_cast<float*>([b_uloo contents]);
                                            mp[SCAR_QW4_SC_META_BIORTH_EVICT_IDX] = 1u;
                                            int ke1 = scar_core_qw4_ring_fp16_exp_from_amax_u32(scar_f32_to_bits(1.0f));
                                            uint32_t pk1 = scar_core_qw4_ring_fp16_pack_exp_u32(ke1, ke1);
                                            uint16_t h1  = (uint16_t)scar_core_qw4_ring_fp16_encode_elem_u16(1.0f, ke1);
                                            /* Pre-fill ALL 16 buckets to b_sub=4 with low-salience orthogonal basis e_0..e_3 */
                                            for (uint32_t hkv = 0u; hkv < n_kv; ++hkv) {
                                                for (uint32_t bk = 0u; bk < kb; ++bk) {
                                                    mp[scar_core_qw4_sc_meta_kv_off(hkv, bk, kb) + SCAR_QW4_SC_META_KV_BCNT_OFF] = b_sub;
                                                    for (uint32_t m = 0u; m < b_sub; ++m) {
                                                        uint32_t sl = hkv * b_tot + bk * b_sub + m;
                                                        bkh[sl * hd + m] = h1;
                                                        bvh[sl * hd + m] = h1;
                                                        bkn[sl] = scar_core_qw4_knorm_pack_u32(1.0f, 0);
                                                        bke[sl] = pk1;
                                                        sal[sl] = 0.05f;
                                                        ul[sl]  = 0.5f;
                                                    }
                                                }
                                            }
                                            /* Populate 16 chunk records: sb == bk routes an orthogonal vector e_8 with high salience -> guaranteed drain in ALL 16 buckets concurrently! */
                                            float* ws = static_cast<float*>([b_ws contents]);
                                            uint32_t c_off = scar_core_qw4_work_sc_chunk_off(D, kv_dim, n_kv, kb, b_sub);
                                            uint32_t r_str = scar_core_qw4_work_sc_chunk_rec_floats(kv_dim, n_kv);
                                            for (uint32_t sb = 0u; sb < t_cnt; ++sb) {
                                                float*    rec = ws + c_off + sb * r_str;
                                                float*    rku = rec;
                                                float*    rv  = rku + kv_dim;
                                                uint32_t* rkn = reinterpret_cast<uint32_t*>(rv + kv_dim);
                                                float*    rse = reinterpret_cast<float*>(rkn + n_kv);
                                                uint32_t* rmt = reinterpret_cast<uint32_t*>(rse + n_kv);
                                                uint32_t* res = rmt + n_kv;
                                                /* Law-7 regression: ||k||_2 = 0.30f yields kn_u32 in [0x7F800001, 0x7FBFFFFF] (sNaN bit pattern) */
                                                uint32_t kn_snan = scar_core_qw4_knorm_pack_u32(0.30f, 0);
                                                for (uint32_t hkv = 0u; hkv < n_kv; ++hkv) {
                                                    rku[hkv * hd + 8u] = 1.0f;
                                                    rv[hkv * hd + 8u]  = 2.0f;
                                                    rkn[hkv] = (sb == 0u) ? kn_snan : scar_core_qw4_knorm_pack_u32(1.0f, 0);
                                                    rse[hkv] = 1.5f;
                                                    rmt[hkv] = scar_core_qw4_chunk_meta_pack_u32(sb);
                                                }
                                                res[0] = 100u + sb;
                                            }
                                            ScarGpuQw4ScacheParams sp_b = {};
                                            sp_b.d_model = D; sp_b.h_kv_sub = n_kv; sp_b.q_in_dim = kv_dim; sp_b.kv_in_dim = kv_dim;
                                            sp_b.ring_len = 64u; sp_b.biorth_slots = b_tot; sp_b.sub_d = hd; sp_b.head_dim = hd;
                                            sp_b.n_q_heads = n_kv; sp_b.n_kv_heads = n_kv; sp_b.step_idx = 200u;
                                            sp_b.sal_decay = 0.9995f; sp_b.surp_thresh = 0.0f;
                                            sp_b.has_uscar = SCAR_QW4_SC_USCAR_BIT_DRAIN;
                                            sp_b.bank_cfg = scar_core_qw4_pack_bank_cfg(1u, 0u, 0xFFu, kb);
                                            sp_b.bank_ctrl_flags = SCAR_QW4_SC_CTRL_BIORTH_FP16 | SCAR_QW4_SC_CTRL_CHUNK_BIT |
                                                                   scar_core_qw4_pack_sc_pre_ctrl(1, t_cnt);

                                            id<MTLCommandBuffer> cb = [q_ab commandBuffer];
                                            id<MTLComputeCommandEncoder> ec = (cb != nil) ? [cb computeCommandEncoder] : nil;
                                            if (cb != nil && ec != nil) {
                                                [ec setComputePipelineState:p_bio_ab];
                                                [ec setBytes:&sp_b length:sizeof(sp_b) atIndex:0];
                                                [ec setBuffer:b_ws   offset:0 atIndex:1];
                                                [ec setBuffer:b_meta offset:0 atIndex:2];
                                                [ec setBuffer:b_bk   offset:0 atIndex:3];
                                                [ec setBuffer:b_bv   offset:0 atIndex:4];
                                                [ec setBuffer:b_bkn  offset:0 atIndex:5];
                                                [ec setBuffer:b_sal  offset:0 atIndex:6];
                                                [ec setBuffer:b_bir  offset:0 atIndex:7];
                                                [ec setBuffer:b_uloo offset:0 atIndex:8];
                                                [ec setBuffer:b_ba   offset:0 atIndex:9];
                                                [ec setBuffer:b_ginv offset:0 atIndex:10];
                                                [ec setBuffer:b_dbuf offset:0 atIndex:11];
                                                [ec setBuffer:b_dmet offset:0 atIndex:12];
                                                [ec setBuffer:b_dum  offset:0 atIndex:13];
                                                [ec dispatchThreadgroups:MTLSizeMake(n_kv, kb, 1) threadsPerThreadgroup:MTLSizeMake(64u, 1, 1)];
                                                [ec endEncoding];
                                                if (scar_metal_commit_and_wait_common(cb, -1) == 0) {
                                                    const uint32_t* dm   = static_cast<const uint32_t*>([b_dmet contents]);
                                                    const float*    ginv = static_cast<const float*>([b_ginv contents]);
                                                    const float     lam_ab = scar_core_qw4_biorth_ridge_f32(b_sub, hd);
                                                    const float     diag_exp = 1.0f / (1.0f + lam_ab);
                                                    uint32_t expect_d = std::min(t_cnt, (uint32_t)SCAR_QW4_RRR_DRAIN_RING_CAP);
                                                    ok_ab3 = (dm[0] == expect_d && dm[1] == expect_d);
                                                    uint32_t kn_snan_exp = scar_core_qw4_knorm_pack_u32(0.30f, 0);
                                                    for (uint32_t hkv = 0u; hkv < n_kv && ok_ab3; ++hkv) {
                                                        bool found_snan = false;
                                                        for (uint32_t m = 0u; m < b_sub; ++m) {
                                                            if (bkn[hkv * b_tot + m] == kn_snan_exp) found_snan = true;
                                                        }
                                                        if (!found_snan) ok_ab3 = false;
                                                        for (uint32_t bk = 0u; bk < kb && ok_ab3; ++bk) {
                                                            if (mp[scar_core_qw4_sc_meta_kv_off(hkv, bk, kb) + SCAR_QW4_SC_META_KV_GINV_VALID_OFF] != 1u) {
                                                                ok_ab3 = false;
                                                            }
                                                            /* Regression guard: verify exact Cholesky G^{-1} on ALL (hkv, bk) under BIORTH_FP16
                                                             * (prevents 2x float*->ushort* byte-offset OOB read that yielded 1/lam=1000 on hkv>0/bk>0!) */
                                                            const float* g_hb = ginv + (size_t)(hkv * kb + bk) * (size_t)b_sub * (size_t)b_sub;
                                                            for (uint32_t i = 0u; i < b_sub && ok_ab3; ++i) {
                                                                for (uint32_t j = 0u; j < b_sub && ok_ab3; ++j) {
                                                                    float exp_g = (i == j) ? diag_exp : 0.0f;
                                                                    if (!scar_isfinite_f32(g_hb[i * b_sub + j]) ||
                                                                        fabsf(g_hb[i * b_sub + j] - exp_g) > 1.0e-2f) {
                                                                        ok_ab3 = false;
                                                                    }
                                                                }
                                                            }
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                            wave2h2_ok = (ok_ab1 && ok_ab2 && ok_ab3);
                            if (!wave2h2_ok) {
                                fprintf(stderr, "  [Gate 27ab Wave 2H-2 Metal detail] ab1=%d ab2=%d ab3=%d\n",
                                        ok_ab1?1:0, ok_ab2?1:0, ok_ab3?1:0);
                            }
                        }

                        /* Gate 27ac (Wave 2I-1):
                         *   - bank_ctrl_flags 7-bit t_cnt=64 + CHUNK_BIT roundtrip
                         *   - Direct k_qw4_scache_score_precomp (6p):
                         *     (ac1) hd=48 non-mult-32 cached (k_cnt < 32), mixed Ring-FP16 + Biorth-FP32 boundary tile
                         *     (ac2) hd=288 > 256 streaming (Q_M=64 -> q0=0 & q0=32, both FP16 & FP32 K)
                         *     (ac3) Law-7 adversarial FP16 K subnormals (0x0001, [0x6C00, 0x0001]),
                         *           AGX-FTZ sentinel underflow (Q=[1e20,1e-20] vs K=[0,0x0001] @ k_exp=+90),
                         *           subnormal Q (Q=[2^-101, 2^-127] vs K=[2^-12, 8192]), and NaN/Inf/-0.0h FP16 K */
                        bool wave2i1_ok = false;
                        @autoreleasepool {
                            uint32_t cf64 = scar_core_qw4_pack_bank_ctrl(1, 0, 1, 0x5Au) |
                                            SCAR_QW4_SC_CTRL_BIORTH_FP16 | SCAR_QW4_SC_CTRL_CHUNK_BIT |
                                            scar_core_qw4_pack_sc_pre_ctrl(1, SCAR_QW4_SC_PRE_BLK);
                            bool ok_cf = (scar_core_qw4_sc_pre_ctrl_en(cf64) == 1 &&
                                          scar_core_qw4_sc_pre_ctrl_sub_b(cf64) == SCAR_QW4_SC_PRE_BLK &&
                                          scar_core_qw4_sc_pre_ctrl_chunk(cf64) == 1 &&
                                          scar_core_qw4_bank_ctrl_clear_mask(cf64) == 0x5Au &&
                                          scar_core_qw4_bank_ctrl_biorth_fp16(cf64) == 1);
                            bool ok_ac1 = false, ok_ac2 = false, ok_ac3 = false;
                            id<MTLDevice> dev_ac = MTLCreateSystemDefaultDevice();
                            id<MTLCommandQueue> q_ac = (dev_ac != nil) ? [dev_ac newCommandQueue] : nil;
                            NSArray<NSString*>* req_ac = @[@"k_qw4_scache_score_precomp"];
                            id<MTLLibrary> lib_ac = (dev_ac != nil) ? scar_metal_load_library_common(
                                dev_ac, (const void*)&scar_metal_engine_load_zero_copy, "Gate27ac", req_ac) : nil;
                            id<MTLComputePipelineState> p_6p = (lib_ac != nil)
                                ? scar_metal_make_pso_common(dev_ac, lib_ac, "k_qw4_scache_score_precomp", "Gate27ac") : nil;

                            auto run_6p_case = [&](uint32_t hd, uint32_t rl, uint32_t bmax, uint32_t t_blk, uint32_t n_q,
                                                   int r_fp16, int b_fp16,
                                                   const std::vector<float>& q_in,
                                                   const std::vector<uint16_t>& rk16, const std::vector<float>& rk32, const std::vector<int>& r_kexp,
                                                   const std::vector<uint16_t>& bk16, const std::vector<float>& bk32, const std::vector<int>& b_kexp,
                                                   const std::vector<uint32_t>& b_knorm,
                                                   std::vector<float>& out_scores) -> bool {
                                if (q_ac == nil || p_6p == nil) return false;
                                const uint32_t n_kv = 1u, kb = 1u, sink_len = 0u;
                                const uint32_t slot_stride = rl + bmax + sink_len;
                                const uint32_t meta_u32 = scar_core_qw4_sc_meta_len_ex(n_kv, 1u, kb);
                                const uint32_t aux_rows = scar_core_qw4_ring_aux_rows(n_kv, 0, 0, r_fp16);
                                const uint32_t kvexp_off = scar_core_qw4_ring_aux_kvexp_off(n_kv, rl, 0, 0);
                                const uint32_t bkn_u32 = scar_core_qw4_biorth_knorm_words(n_kv, bmax, b_fp16);
                                const uint32_t dwords  = scar_core_qw4_sc_dirty_log_words(rl, n_kv, bmax);
                                MTLResourceOptions shr = MTLResourceStorageModeShared;
                                id<MTLBuffer> b_q    = [dev_ac newBufferWithLength:q_in.size() * 4u options:shr];
                                id<MTLBuffer> b_rk   = [dev_ac newBufferWithLength:std::max<size_t>(64u, (size_t)rl * hd * (r_fp16 ? 2u : 4u)) options:shr];
                                id<MTLBuffer> b_bk   = [dev_ac newBufferWithLength:std::max<size_t>(64u, (size_t)bmax * hd * (b_fp16 ? 2u : 4u)) options:shr];
                                id<MTLBuffer> b_meta = [dev_ac newBufferWithLength:meta_u32 * 4u options:shr];
                                id<MTLBuffer> b_ra   = [dev_ac newBufferWithLength:std::max<size_t>(64u, (size_t)aux_rows * rl * 4u) options:shr];
                                id<MTLBuffer> b_pre  = [dev_ac newBufferWithLength:(size_t)(t_blk + 1u) * n_q * slot_stride * 4u options:shr];
                                id<MTLBuffer> b_dl   = [dev_ac newBufferWithLength:std::max<size_t>(64u, (size_t)dwords * 4u) options:shr];
                                id<MTLBuffer> b_bkn  = [dev_ac newBufferWithLength:std::max<size_t>(64u, (size_t)bkn_u32 * 4u) options:shr];
                                if (!b_q || !b_rk || !b_bk || !b_meta || !b_ra || !b_pre || !b_dl || !b_bkn) return false;
                                memcpy([b_q contents], q_in.data(), q_in.size() * 4u);
                                memset([b_rk contents], 0, [b_rk length]);
                                memset([b_bk contents], 0, [b_bk length]);
                                memset([b_meta contents], 0, [b_meta length]);
                                memset([b_ra contents], 0, [b_ra length]);
                                memset([b_pre contents], 0, [b_pre length]);
                                memset([b_dl contents], 0xFF, [b_dl length]);
                                memset([b_bkn contents], 0, [b_bkn length]);
                                if (r_fp16 && !rk16.empty()) memcpy([b_rk contents], rk16.data(), rk16.size() * 2u);
                                if (!r_fp16 && !rk32.empty()) memcpy([b_rk contents], rk32.data(), rk32.size() * 4u);
                                if (b_fp16 && !bk16.empty()) memcpy([b_bk contents], bk16.data(), bk16.size() * 2u);
                                if (!b_fp16 && !bk32.empty()) memcpy([b_bk contents], bk32.data(), bk32.size() * 4u);
                                uint32_t* mp = static_cast<uint32_t*>([b_meta contents]);
                                mp[0] = 0u; mp[1] = rl; mp[2] = 0u;
                                mp[scar_core_qw4_sc_meta_kv_off(0u, 0u, kb) + SCAR_QW4_SC_META_KV_BCNT_OFF] = bmax;
                                if (r_fp16) {
                                    uint32_t* rap = static_cast<uint32_t*>([b_ra contents]);
                                    for (uint32_t s = 0u; s < rl; ++s) {
                                        rap[kvexp_off + s] = scar_core_qw4_ring_fp16_pack_exp_u32(r_kexp[s], 0);
                                    }
                                }
                                uint32_t* bknp = static_cast<uint32_t*>([b_bkn contents]);
                                for (uint32_t m = 0u; m < bmax; ++m) bknp[m] = b_knorm[m];
                                if (b_fp16) {
                                    uint32_t* bkep = bknp + scar_core_qw4_biorth_bkvexp_off(n_kv, bmax);
                                    for (uint32_t m = 0u; m < bmax; ++m) bkep[m] = scar_core_qw4_ring_fp16_pack_exp_u32(b_kexp[m], 0);
                                }
                                ScarGpuQw4ScacheParams sp = {};
                                sp.d_model = hd; sp.h_kv_sub = 1u; sp.q_in_dim = n_q * hd; sp.kv_in_dim = hd;
                                sp.ring_len = rl; sp.biorth_slots = bmax; sp.sub_d = hd; sp.head_dim = hd;
                                sp.n_q_heads = n_q; sp.n_kv_heads = n_kv; sp.ring_beta = 1.0f;
                                sp.bank_cfg = scar_core_qw4_pack_bank_cfg(1u, 0u, 0xFFu, kb);
                                sp.bank_ctrl_flags = scar_core_qw4_pack_bank_ctrl(r_fp16, 0, 0, 0u) |
                                                     (b_fp16 ? (uint32_t)SCAR_QW4_SC_CTRL_BIORTH_FP16 : 0u) |
                                                     scar_core_qw4_pack_sc_pre_ctrl(1, t_blk);
                                NSUInteger k_tiles = ((NSUInteger)rl + (NSUInteger)bmax + (NSUInteger)SCAR_QW4_SC_PRE_SGM_K_TILE - 1u) /
                                                     (NSUInteger)SCAR_QW4_SC_PRE_SGM_K_TILE;
                                id<MTLCommandBuffer> cb = [q_ac commandBuffer];
                                id<MTLComputeCommandEncoder> ec = (cb != nil) ? [cb computeCommandEncoder] : nil;
                                if (cb == nil || ec == nil) return false;
                                [ec setComputePipelineState:p_6p];
                                [ec setBytes:&sp length:sizeof(sp) atIndex:0];
                                [ec setBuffer:b_q    offset:0 atIndex:1];
                                [ec setBuffer:b_rk   offset:0 atIndex:2];
                                [ec setBuffer:b_bk   offset:0 atIndex:3];
                                [ec setBuffer:b_meta offset:0 atIndex:4];
                                [ec setBuffer:b_ra   offset:0 atIndex:5];
                                [ec setBuffer:b_pre  offset:0 atIndex:6];
                                [ec setBuffer:b_dl   offset:0 atIndex:7];
                                [ec setBuffer:b_bkn  offset:0 atIndex:8];
                                [ec setBuffer:b_dl   offset:0 atIndex:9];
                                [ec dispatchThreadgroups:MTLSizeMake(n_kv, k_tiles, 1) threadsPerThreadgroup:MTLSizeMake(128u, 1, 1)];
                                [ec endEncoding];
                                if (scar_metal_commit_and_wait_common(cb, -1) != 0) return false;
                                out_scores.resize((size_t)t_blk * n_q * slot_stride);
                                memcpy(out_scores.data(), [b_pre contents], out_scores.size() * 4u);
                                return true;
                            };

                            /* ac1: hd=48 (non-mult-32 tail) cached + mixed Ring-FP16 (17) + Biorth-FP32 (9) -> k_cnt=26 < 32 */
                            if (ok_cf && p_6p != nil) {
                                const uint32_t hd = 48u, rl = 17u, bmax = 9u, t_blk = 64u, n_q = 2u;
                                std::vector<float> q_in((size_t)t_blk * n_q * hd);
                                for (size_t i = 0u; i < q_in.size(); ++i) q_in[i] = 0.25f * sinf((float)(i + 1u) * 0.37f);
                                std::vector<uint16_t> rk16((size_t)rl * hd), bk16;
                                std::vector<float> rk32, bk32((size_t)bmax * hd);
                                std::vector<int> r_kexp(rl, 0), b_kexp(bmax, 0);
                                std::vector<uint32_t> b_knorm(bmax, scar_core_qw4_knorm_pack_u32(1.5f, 0));
                                for (uint32_t s = 0u; s < rl; ++s) {
                                    float am = 0.0f;
                                    for (uint32_t c = 0u; c < hd; ++c) {
                                        float v = 0.5f * cosf((float)(s * hd + c + 3u) * 0.29f);
                                        if (fabsf(v) > am) am = fabsf(v);
                                    }
                                    int ke = scar_core_qw4_ring_fp16_exp_from_amax_u32(scar_f32_to_bits(am));
                                    r_kexp[s] = ke;
                                    for (uint32_t c = 0u; c < hd; ++c) {
                                        float v = 0.5f * cosf((float)(s * hd + c + 3u) * 0.29f);
                                        rk16[s * hd + c] = (uint16_t)scar_core_qw4_ring_fp16_encode_elem_u16(v, ke);
                                    }
                                }
                                for (uint32_t m = 0u; m < bmax; ++m) {
                                    for (uint32_t c = 0u; c < hd; ++c) bk32[m * hd + c] = 0.3f * sinf((float)(m * hd + c + 7u) * 0.41f);
                                }
                                std::vector<float> sc;
                                if (run_6p_case(hd, rl, bmax, t_blk, n_q, 1, 0, q_in, rk16, rk32, r_kexp, bk16, bk32, b_kexp, b_knorm, sc)) {
                                    const double isd = 1.0 / sqrt((double)hd);
                                    ok_ac1 = true;
                                    for (uint32_t sb = 0u; sb < t_blk && ok_ac1; ++sb) {
                                        for (uint32_t hq = 0u; hq < n_q && ok_ac1; ++hq) {
                                            const float* qp = &q_in[(sb * n_q + hq) * hd];
                                            const float* sp_row = &sc[(sb * n_q + hq) * (rl + bmax)];
                                            for (uint32_t s = 0u; s < rl; ++s) {
                                                double dot = 0.0;
                                                for (uint32_t c = 0u; c < hd; ++c) {
                                                    dot += (double)qp[c] * (double)scar_core_qw4_ring_fp16_decode_elem_f32(rk16[s * hd + c], r_kexp[s]);
                                                }
                                                float ref = (float)(dot * isd);
                                                if (!scar_isfinite_f32(sp_row[s]) || fabsf(sp_row[s] - ref) > 5.0e-3f) { ok_ac1 = false; break; }
                                            }
                                            for (uint32_t m = 0u; m < bmax && ok_ac1; ++m) {
                                                double dot = 0.0;
                                                for (uint32_t c = 0u; c < hd; ++c) dot += (double)qp[c] * (double)bk32[m * hd + c];
                                                float ref = (float)(dot * 1.5 * isd);
                                                if (!scar_isfinite_f32(sp_row[rl + m]) || fabsf(sp_row[rl + m] - ref) > 5.0e-3f) { ok_ac1 = false; break; }
                                            }
                                        }
                                    }
                                }
                            }

                            /* ac2: hd=288 > 256 streaming path across q0=0 & q0=32 (Q_M=64) with mixed Ring-FP16 + Biorth-FP32 */
                            if (ok_ac1) {
                                const uint32_t hd = 288u, rl = 8u, bmax = 8u, t_blk = 32u, n_q = 2u;
                                std::vector<float> q_in((size_t)t_blk * n_q * hd);
                                for (size_t i = 0u; i < q_in.size(); ++i) q_in[i] = 0.2f * cosf((float)(i + 5u) * 0.19f);
                                std::vector<uint16_t> rk16((size_t)rl * hd), bk16;
                                std::vector<float> rk32, bk32((size_t)bmax * hd);
                                std::vector<int> r_kexp(rl, -13), b_kexp(bmax, 0);
                                std::vector<uint32_t> b_knorm(bmax, scar_core_qw4_knorm_pack_u32(1.0f, 0));
                                for (uint32_t s = 0u; s < rl; ++s) {
                                    for (uint32_t c = 0u; c < hd; ++c) {
                                        rk16[s * hd + c] = (uint16_t)scar_core_qw4_ring_fp16_encode_elem_u16(0.4f * sinf((float)(s * hd + c + 1u) * 0.17f), -13);
                                    }
                                }
                                for (uint32_t m = 0u; m < bmax; ++m) {
                                    for (uint32_t c = 0u; c < hd; ++c) bk32[m * hd + c] = 0.25f * cosf((float)(m * hd + c + 11u) * 0.23f);
                                }
                                std::vector<float> sc;
                                if (run_6p_case(hd, rl, bmax, t_blk, n_q, 1, 0, q_in, rk16, rk32, r_kexp, bk16, bk32, b_kexp, b_knorm, sc)) {
                                    const double isd = 1.0 / sqrt((double)hd);
                                    ok_ac2 = true;
                                    for (uint32_t sb : {0u, 15u, 16u, 31u}) {
                                        for (uint32_t hq = 0u; hq < n_q && ok_ac2; ++hq) {
                                            const float* qp = &q_in[(sb * n_q + hq) * hd];
                                            const float* sp_row = &sc[(sb * n_q + hq) * (rl + bmax)];
                                            for (uint32_t s = 0u; s < rl; ++s) {
                                                double dot = 0.0;
                                                for (uint32_t c = 0u; c < hd; ++c) {
                                                    dot += (double)qp[c] * (double)scar_core_qw4_ring_fp16_decode_elem_f32(rk16[s * hd + c], -13);
                                                }
                                                float ref = (float)(dot * isd);
                                                if (!scar_isfinite_f32(sp_row[s]) || fabsf(sp_row[s] - ref) > 1.0e-2f) { ok_ac2 = false; break; }
                                            }
                                            for (uint32_t m = 0u; m < bmax && ok_ac2; ++m) {
                                                double dot = 0.0;
                                                for (uint32_t c = 0u; c < hd; ++c) dot += (double)qp[c] * (double)bk32[m * hd + c];
                                                float ref = (float)(dot * isd);
                                                if (!scar_isfinite_f32(sp_row[rl + m]) || fabsf(sp_row[rl + m] - ref) > 1.0e-2f) { ok_ac2 = false; break; }
                                            }
                                        }
                                    }
                                }
                            }

                            /* ac3: Law-7 adversarial FP16 K subnormals + AGX-FTZ sentinel (2^-120 * 2^-24) + subnormal Q + NaN/Inf/-0.0h */
                            if (ok_ac2) {
                                const uint32_t hd = 32u, rl = 5u, bmax = 1u, t_blk = 4u, n_q = 1u;
                                std::vector<float> q_in((size_t)t_blk * hd, 0.0f);
                                /* sb=0: q = [1, 0] (tests pure subnormal K=0x0001 & NaN/Inf/-0.0h K) */
                                q_in[0 * hd + 0] = 1.0f;
                                /* sb=1: q = [0, 1] (tests [0x6C00, 0x0001] subnormal-only active lane) */
                                q_in[1 * hd + 1] = 1.0f;
                                /* sb=2: q = [1e20, 1e-20] (triggers s_q_sub=2^-120 vs K=[0, 0x0001] @ k_exp=+90) */
                                q_in[2 * hd + 0] = 1.0e20f;
                                q_in[2 * hd + 1] = 1.0e-20f;
                                /* sb=3: q = [2^-101, 2^-127] (subnormal Q lane vs K=[2^-12, 8192]) */
                                q_in[3 * hd + 0] = ldexpf(1.0f, -101);
                                q_in[3 * hd + 1] = ldexpf(1.0f, -127);

                                std::vector<uint16_t> rk16((size_t)rl * hd, 0u), bk16((size_t)bmax * hd, 0u);
                                std::vector<float> rk32, bk32;
                                std::vector<int> r_kexp = {24, 24, 90, 0, 0}, b_kexp = {0};
                                std::vector<uint32_t> b_knorm = {scar_core_qw4_knorm_pack_u32(1.0f, 0)};
                                /* slot 0: pure subnormal [0x0001 (2^-24), 0] with k_exp=+24 -> effective 1.0 */
                                rk16[0 * hd + 0] = 0x0001u;
                                /* slot 1: mixed [0x6C00 (4096), 0x0001 (2^-24)] with k_exp=+24 */
                                rk16[1 * hd + 0] = 0x6C00u;
                                rk16[1 * hd + 1] = 0x0001u;
                                /* slot 2: [0, 0x0001 (2^-24)] with k_exp=+90 -> q[2]*k = 1e-20 * 2^66 = 0.73786976 */
                                rk16[2 * hd + 1] = 0x0001u;
                                /* slot 3: [0x0C00 (2^-12), 0x7000 (8192)] with k_exp=0 -> q[3]*k = 2^-113 + 2^-114 = 1.5*2^-114 */
                                rk16[3 * hd + 0] = 0x0C00u;
                                rk16[3 * hd + 1] = 0x7000u;
                                /* slot 4: [0x7C00 (+Inf), 0x7E00 (NaN), 0x8000 (-0.0h), 0xFC00 (-Inf)] -> exact 0.0f */
                                rk16[4 * hd + 0] = 0x7C00u;
                                rk16[4 * hd + 1] = 0x7E00u;
                                rk16[4 * hd + 2] = 0x8000u;
                                rk16[4 * hd + 3] = 0xFC00u;

                                std::vector<float> sc;
                                if (run_6p_case(hd, rl, bmax, t_blk, n_q, 1, 1, q_in, rk16, rk32, r_kexp, bk16, bk32, b_kexp, b_knorm, sc)) {
                                    const uint32_t stride = rl + bmax;
                                    const float isd = 1.0f / sqrtf((float)hd);
                                    const float exp0 = 1.0f * isd;
                                    const float exp1 = 1.0f * isd;
                                    const float exp2 = (float)(1.0e-20 * ldexp(1.0, 66) * (double)isd);
                                    const float exp3 = (float)((ldexp(1.0, -113) + ldexp(1.0, -114)) * (double)isd);
                                    float g0 = sc[0 * stride + 0];
                                    float g1 = sc[1 * stride + 1];
                                    float g2 = sc[2 * stride + 2];
                                    float g3 = sc[3 * stride + 3];
                                    float g4 = sc[0 * stride + 4];
                                    ok_ac3 = (scar_isfinite_f32(g0) && fabsf(g0 - exp0) <= 1.0e-4f * exp0 &&
                                              scar_isfinite_f32(g1) && fabsf(g1 - exp1) <= 1.0e-4f * exp1 &&
                                              scar_isfinite_f32(g2) && fabsf(g2 - exp2) <= 1.0e-3f * exp2 &&
                                              scar_isfinite_f32(g3) && fabsf(g3 - exp3) <= 1.0e-3f * exp3 &&
                                              g4 == 0.0f);
                                }
                            }
                            wave2i1_ok = (ok_cf && ok_ac1 && ok_ac2 && ok_ac3);
                            if (!wave2i1_ok) {
                                fprintf(stderr, "  [Gate 27ac Wave 2I-1 Metal detail] cf=%d ac1=%d ac2=%d ac3=%d\n",
                                        ok_cf?1:0, ok_ac1?1:0, ok_ac2?1:0, ok_ac3?1:0);
                            }
                        }

                        /* Gate 27ad (Wave 2I-2): Pre-Quantized Q_rot FP16 in SCACHE_PREP_Q_SO2 -> dead d_work_e + o0_off,
                         * 6p fast_q128 (d0+=128 half4) + scalar/streaming paths (0.0-ULP memcmp==0 vs Q_PRE_F16=0!),
                         * Law-7 adversarial (0xFF-poisoned d_work_e, all-zero Q, OOB, mixed subnormals, NaN/Inf, hd=3 fail-soft),
                         * K-rot non-corruption under bit-31 flag, and adaptive eff_pre_blk=32 live parity (ring_len=128, delta_bytes=0). */
                        bool wave2i2_ok = false;
                        @autoreleasepool {
                            const uint32_t fl_qpre = scar_core_qw4_pack_bank_ctrl(1, 0, 1, 0x3Cu) |
                                                     SCAR_QW4_SC_CTRL_BIORTH_FP16 | SCAR_QW4_SC_CTRL_CHUNK_BIT |
                                                     SCAR_QW4_SC_CTRL_Q_PRE_F16 |
                                                     scar_core_qw4_pack_sc_pre_ctrl(1, SCAR_QW4_SC_PRE_BLK);
                            const uint32_t aux_qpre = 64u | SCAR_QW4_SO2_PREP_QPRE_F16_BIT;
                            bool ok_ad0 = (scar_core_qw4_bank_ctrl_q_pre_f16(fl_qpre) == 1 &&
                                           scar_core_qw4_bank_ctrl_q_pre_f16(fl_qpre & ~SCAR_QW4_SC_CTRL_Q_PRE_F16) == 0 &&
                                           scar_core_qw4_sc_pre_ctrl_sub_b(fl_qpre) == SCAR_QW4_SC_PRE_BLK &&
                                           scar_core_qw4_sc_pre_ctrl_chunk(fl_qpre) == 1 &&
                                           scar_core_qw4_so2_prep_rot_dim(aux_qpre) == 64u &&
                                           scar_core_qw4_so2_prep_qpre_f16(aux_qpre) == 1 &&
                                           scar_core_qw4_so2_prep_rot_dim(64u) == 64u &&
                                           scar_core_qw4_so2_prep_qpre_f16(64u) == 0 &&
                                           scar_core_qw4_sc_eff_pre_blk(64u, 1) == SCAR_QW4_SC_PRE_BLK &&
                                           scar_core_qw4_sc_eff_pre_blk(128u, 1) == 32u &&
                                           scar_core_qw4_sc_eff_pre_blk(255u, 1) == 32u &&
                                           scar_core_qw4_sc_eff_pre_blk(256u, 1) == SCAR_QW4_SC_PRE_BLK &&
                                           scar_core_qw4_sc_eff_pre_blk(128u, 0) == SCAR_QW4_SC_PRE_BLK &&
                                           scar_core_qw4_q_pre_f16_bytes(64u, 16u, SCAR_QW4_Q_PRE_F16_MIN_HD) == 16384ULL &&
                                           scar_core_qw4_q_pre_f16_bytes(64u, 16u, 256u) == 532480ULL);
                            bool ok_ad1 = false, ok_ad2 = false, ok_ad3 = false;

                            id<MTLDevice> dev_ad = MTLCreateSystemDefaultDevice();
                            id<MTLCommandQueue> q_ad = (dev_ad != nil) ? [dev_ad newCommandQueue] : nil;
                            NSArray<NSString*>* req_ad = @[@"k_qw4_elem_op", @"k_qw4_scache_score_precomp"];
                            id<MTLLibrary> lib_ad = (dev_ad != nil) ? scar_metal_load_library_common(
                                dev_ad, (const void*)&scar_metal_engine_load_zero_copy, "Gate27ad", req_ad) : nil;
                            id<MTLComputePipelineState> p_el_ad = (lib_ad != nil)
                                ? scar_metal_make_pso_common(dev_ad, lib_ad, "k_qw4_elem_op", "Gate27ad") : nil;
                            id<MTLComputePipelineState> p_6p_ad = (lib_ad != nil)
                                ? scar_metal_make_pso_common(dev_ad, lib_ad, "k_qw4_scache_score_precomp", "Gate27ad") : nil;

                            /* Helper: runs SCACHE_PREP_Q_SO2 -> 6p twice (Q_PRE_F16=0 vs Q_PRE_F16=1) with 0xFF-poisoned d_work_e
                             * and optional K-rotation (prep_k), checking 0.0-ULP memcmp==0 on BOTH scores and K_rot! */
                            auto check_qpre_parity = [&](uint32_t hd, uint32_t n_q, uint32_t n_kv, uint32_t t_blk,
                                                         uint32_t rot_dim, bool prep_k,
                                                         const std::vector<float>& q_raw,
                                                         const std::vector<float>& k_raw,
                                                         const std::vector<uint16_t>& rk16,
                                                         const std::vector<int>& r_kexp,
                                                         uint32_t rl, uint32_t bmax) -> bool {
                                if (q_ad == nil || p_el_ad == nil || p_6p_ad == nil) return false;
                                const uint32_t kb = 1u;
                                const uint32_t slot_stride = rl + bmax;
                                const uint32_t kv_dim = n_kv * hd;
                                const uint32_t meta_u32 = scar_core_qw4_sc_meta_len_ex(n_kv, 1u, kb);
                                const uint32_t aux_rows = scar_core_qw4_ring_aux_rows(n_kv, 0, 0, 1);
                                const uint32_t kvexp_off = scar_core_qw4_ring_aux_kvexp_off(n_kv, rl, 0, 0);
                                const uint32_t bkn_u32 = scar_core_qw4_biorth_knorm_words(n_kv, bmax, 1);
                                const uint32_t dwords  = scar_core_qw4_sc_dirty_log_words(rl, n_kv, bmax);
                                const size_t   q_elems = (size_t)t_blk * n_q * hd;
                                const size_t   k_elems = prep_k ? ((size_t)t_blk * n_kv * hd) : 0u;
                                const size_t   we_bytes = std::max<size_t>(64u, std::max<size_t>(q_elems * 4u, (size_t)scar_core_qw4_q_pre_f16_bytes(t_blk, n_q, hd)));
                                MTLResourceOptions shr = MTLResourceStorageModeShared;
                                id<MTLBuffer> b_qa   = [dev_ad newBufferWithLength:std::max<size_t>(64u, q_elems * 4u) options:shr];
                                id<MTLBuffer> b_kb   = [dev_ad newBufferWithLength:std::max<size_t>(64u, k_elems * 4u) options:shr];
                                id<MTLBuffer> b_wd0  = [dev_ad newBufferWithLength:std::max<size_t>(64u, (q_elems + k_elems) * 4u) options:shr];
                                id<MTLBuffer> b_wd1  = [dev_ad newBufferWithLength:std::max<size_t>(64u, (q_elems + k_elems) * 4u) options:shr];
                                id<MTLBuffer> b_we   = [dev_ad newBufferWithLength:we_bytes options:shr];
                                id<MTLBuffer> b_dum  = [dev_ad newBufferWithLength:256u options:shr];
                                id<MTLBuffer> b_rk   = [dev_ad newBufferWithLength:std::max<size_t>(64u, (size_t)rl * kv_dim * 2u) options:shr];
                                id<MTLBuffer> b_bk   = [dev_ad newBufferWithLength:std::max<size_t>(64u, (size_t)n_kv * bmax * hd * 2u) options:shr];
                                id<MTLBuffer> b_meta = [dev_ad newBufferWithLength:meta_u32 * 4u options:shr];
                                id<MTLBuffer> b_ra   = [dev_ad newBufferWithLength:std::max<size_t>(64u, (size_t)aux_rows * rl * 4u) options:shr];
                                id<MTLBuffer> b_pre0 = [dev_ad newBufferWithLength:(size_t)(t_blk + 1u) * n_q * slot_stride * 4u options:shr];
                                id<MTLBuffer> b_pre1 = [dev_ad newBufferWithLength:(size_t)(t_blk + 1u) * n_q * slot_stride * 4u options:shr];
                                id<MTLBuffer> b_dl   = [dev_ad newBufferWithLength:std::max<size_t>(64u, (size_t)dwords * 4u) options:shr];
                                id<MTLBuffer> b_bkn  = [dev_ad newBufferWithLength:std::max<size_t>(64u, (size_t)bkn_u32 * 4u) options:shr];
                                if (!b_qa || !b_kb || !b_wd0 || !b_wd1 || !b_we || !b_dum || !b_rk || !b_bk || !b_meta || !b_ra || !b_pre0 || !b_pre1 || !b_dl || !b_bkn) return false;
                                memcpy([b_qa contents], q_raw.data(), q_elems * 4u);
                                if (prep_k && !k_raw.empty()) memcpy([b_kb contents], k_raw.data(), k_elems * 4u);
                                memset([b_wd0 contents], 0xAA, [b_wd0 length]);
                                memset([b_wd1 contents], 0xAA, [b_wd1 length]);
                                memset([b_we  contents], 0xFF, [b_we  length]); /* poison dead d_work_e to catch stale reads! */
                                memset([b_dum contents], 0, [b_dum length]);
                                memcpy([b_rk  contents], rk16.data(), rk16.size() * 2u);
                                memset([b_bk  contents], 0, [b_bk length]);
                                memset([b_meta contents], 0, [b_meta length]);
                                memset([b_ra  contents], 0, [b_ra length]);
                                memset([b_pre0 contents], 0, [b_pre0 length]);
                                memset([b_pre1 contents], 0, [b_pre1 length]);
                                memset([b_dl  contents], 0, [b_dl length]);
                                memset([b_bkn contents], 0, [b_bkn length]);
                                uint32_t* mp = static_cast<uint32_t*>([b_meta contents]);
                                mp[0] = 0u; mp[1] = rl; mp[2] = 0u;
                                for (uint32_t hkv = 0u; hkv < n_kv; ++hkv) {
                                    mp[scar_core_qw4_sc_meta_kv_off(hkv, 0u, kb) + SCAR_QW4_SC_META_KV_BCNT_OFF] = bmax;
                                }
                                uint32_t* rap = static_cast<uint32_t*>([b_ra contents]);
                                for (uint32_t hkv = 0u; hkv < n_kv; ++hkv) {
                                    for (uint32_t s = 0u; s < rl; ++s) {
                                        rap[kvexp_off + hkv * rl + s] = scar_core_qw4_ring_fp16_pack_exp_u32(r_kexp[s], 0);
                                    }
                                }
                                uint32_t* bknp = static_cast<uint32_t*>([b_bkn contents]);
                                for (uint32_t i = 0u; i < n_kv * bmax; ++i) bknp[i] = scar_core_qw4_knorm_pack_u32(1.0f, 0);

                                const NSUInteger qprep_tg = scar_metal_clamped_tg_256(p_el_ad);
                                const NSUInteger prep_gx  = (NSUInteger)n_q + (prep_k ? (NSUInteger)n_kv : 0u);
                                const NSUInteger k_tiles  = ((NSUInteger)rl + (NSUInteger)bmax + (NSUInteger)SCAR_QW4_SC_PRE_SGM_K_TILE - 1u) /
                                                            (NSUInteger)SCAR_QW4_SC_PRE_SGM_K_TILE;
                                id<MTLCommandBuffer> cb = [q_ad commandBuffer];
                                id<MTLComputeCommandEncoder> ec = (cb != nil) ? [cb computeCommandEncoder] : nil;
                                if (cb == nil || ec == nil) return false;
                                for (int mode = 0; mode < 2; ++mode) {
                                    ScarGpuQw4ElemParams qep = {};
                                    qep.dim = hd; qep.num_groups = n_q; qep.group_dim = n_q * hd;
                                    qep.mode = SCAR_QW4_ELEM_MODE_SCACHE_PREP_Q_SO2;
                                    qep.aux0 = 37u;
                                    qep.aux1 = rot_dim | (mode ? (uint32_t)SCAR_QW4_SO2_PREP_QPRE_F16_BIT : 0u);
                                    qep.alpha = SCAR_QW4_SO2_BASE_FREQ_F32;
                                    [ec setComputePipelineState:p_el_ad];
                                    [ec setBytes:&qep length:sizeof(qep) atIndex:0];
                                    [ec setBuffer:b_qa offset:0 atIndex:1];
                                    [ec setBuffer:(prep_k ? b_kb : b_dum) offset:0 atIndex:2];
                                    [ec setBuffer:b_dum offset:0 atIndex:3];
                                    [ec setBuffer:(mode ? b_wd1 : b_wd0) offset:0 atIndex:4];
                                    [ec setBuffer:(mode ? b_we : b_dum) offset:0 atIndex:5];
                                    [ec setBuffer:b_dum offset:0 atIndex:6];
                                    [ec dispatchThreadgroups:MTLSizeMake(prep_gx, t_blk, 1) threadsPerThreadgroup:MTLSizeMake(qprep_tg, 1, 1)];

                                    ScarGpuQw4ScacheParams sp = {};
                                    sp.d_model = n_q * hd; sp.h_kv_sub = 1u; sp.q_in_dim = n_q * hd; sp.kv_in_dim = kv_dim;
                                    sp.ring_len = rl; sp.biorth_slots = bmax; sp.sub_d = hd; sp.head_dim = hd;
                                    sp.n_q_heads = n_q; sp.n_kv_heads = n_kv; sp.ring_beta = 1.0f;
                                    sp.bank_cfg = scar_core_qw4_pack_bank_cfg(1u, 0u, 0xFFu, kb);
                                    sp.bank_ctrl_flags = scar_core_qw4_pack_bank_ctrl(1, 0, 0, 0u) |
                                                         (uint32_t)SCAR_QW4_SC_CTRL_BIORTH_FP16 |
                                                         (mode ? (uint32_t)SCAR_QW4_SC_CTRL_Q_PRE_F16 : 0u) |
                                                         scar_core_qw4_pack_sc_pre_ctrl(1, t_blk);
                                    [ec setComputePipelineState:p_6p_ad];
                                    [ec setBytes:&sp length:sizeof(sp) atIndex:0];
                                    [ec setBuffer:(mode ? b_wd1 : b_wd0) offset:0 atIndex:1];
                                    [ec setBuffer:b_rk   offset:0 atIndex:2];
                                    [ec setBuffer:b_bk   offset:0 atIndex:3];
                                    [ec setBuffer:b_meta offset:0 atIndex:4];
                                    [ec setBuffer:b_ra   offset:0 atIndex:5];
                                    [ec setBuffer:(mode ? b_pre1 : b_pre0) offset:0 atIndex:6];
                                    [ec setBuffer:b_dl   offset:0 atIndex:7];
                                    [ec setBuffer:b_bkn  offset:0 atIndex:8];
                                    [ec setBuffer:(mode ? b_we : b_dum) offset:0 atIndex:9];
                                    [ec dispatchThreadgroups:MTLSizeMake(n_kv, k_tiles, 1) threadsPerThreadgroup:MTLSizeMake(128u, 1, 1)];
                                }
                                [ec endEncoding];
                                if (scar_metal_commit_and_wait_common(cb, -1) != 0) return false;
                                /* 1. Verify Q_rot and K_rot are 0.0-ULP identical (bit-31 flag never corrupts K-rot!) */
                                if (memcmp([b_wd0 contents], [b_wd1 contents], (q_elems + k_elems) * 4u) != 0) return false;
                                /* 2. Verify all t_blk * n_q * slot_stride scores are finite & 0.0-ULP bit-identical! */
                                const size_t sc_cnt = (size_t)t_blk * n_q * slot_stride;
                                const float* p0 = static_cast<const float*>([b_pre0 contents]);
                                const float* p1 = static_cast<const float*>([b_pre1 contents]);
                                for (size_t i = 0u; i < sc_cnt; ++i) {
                                    if (!scar_isfinite_f32(p0[i]) || !scar_isfinite_f32(p1[i])) return false;
                                }
                                return (memcmp(p0, p1, sc_cnt * 4u) == 0);
                            };

                            if (ok_ad0 && p_el_ad != nil && p_6p_ad != nil) {
                                /* ad1: 0.0-ULP parity across fast_q128 (hd=256 GQA-8 + K-rot, hd=12 tail), scalar q_pre (hd=50), streaming (hd=288) */
                                auto make_syn = [&](uint32_t hd, uint32_t n_q, uint32_t n_kv, uint32_t t_blk, uint32_t rot_dim, bool prep_k) -> bool {
                                    const uint32_t rl = 37u, bmax = 5u;
                                    std::vector<float> q_raw((size_t)t_blk * n_q * hd);
                                    for (size_t i = 0u; i < q_raw.size(); ++i) q_raw[i] = 0.4f * sinf((float)(i + 1u) * 0.31f);
                                    std::vector<float> k_raw(prep_k ? ((size_t)t_blk * n_kv * hd) : 0u);
                                    for (size_t i = 0u; i < k_raw.size(); ++i) k_raw[i] = 0.3f * cosf((float)(i + 3u) * 0.23f);
                                    std::vector<uint16_t> rk16((size_t)rl * n_kv * hd);
                                    std::vector<int> r_kexp(rl, 0);
                                    for (uint32_t s = 0u; s < rl; ++s) {
                                        for (uint32_t hkv = 0u; hkv < n_kv; ++hkv) {
                                            for (uint32_t c = 0u; c < hd; ++c) {
                                                float v = 0.5f * cosf((float)(s * 29u + hkv * 13u + c + 1u) * 0.19f);
                                                rk16[(size_t)s * n_kv * hd + hkv * hd + c] = (uint16_t)scar_core_qw4_ring_fp16_encode_elem_u16(v, 0);
                                            }
                                        }
                                    }
                                    return check_qpre_parity(hd, n_q, n_kv, t_blk, rot_dim, prep_k, q_raw, k_raw, rk16, r_kexp, rl, bmax);
                                };
                                ok_ad1 = make_syn(256u, 16u, 2u, 64u, 64u, true)  && /* 35B exact geometry + fast_q128 + K-rot! */
                                         make_syn(12u,  4u,  2u, 8u,  8u,  true)  && /* fast_q128 non-mult-8 tail (hd%8==4) */
                                         make_syn(50u,  2u,  1u, 16u, 0u,  false) && /* !fast_q128 scalar q_pre (hd%4!=0, rot_dim=0) */
                                         make_syn(288u, 2u,  1u, 32u, 64u, false);   /* !cache_k streaming hd>256 (q0=0 & q0=32) */

                                /* ad2: Law-7 adversarial Q (all-zero over 0xFF-poisoned d_work_e, OOB +-FLT_MAX/2^-120,
                                 * mixed subnormals [2^-100,2^-127] & [1e20,1e-20], NaN/-Inf/-0.0f) + hd=3 fail-soft! */
                                if (ok_ad1) {
                                    const uint32_t hd = 32u, n_q = 1u, n_kv = 1u, t_blk = 8u, rl = 4u, bmax = 1u;
                                    std::vector<float> q_adv((size_t)t_blk * hd, 0.0f), k_empty;
                                    /* sb=0: all-zero Q (must zero-fill q_f16 over 0xFF-poisoned d_work_e!) */
                                    /* sb=1: OOB huge +FLT_MAX & -FLT_MAX */
                                    q_adv[1 * hd + 0] = FLT_MAX; q_adv[1 * hd + 1] = -FLT_MAX;
                                    /* sb=2: OOB tiny 2^-120 */
                                    q_adv[2 * hd + 0] = ldexpf(1.0f, -120);
                                    /* sb=3: mixed in-range + subnormal [2^-100, 2^-127] */
                                    q_adv[3 * hd + 0] = ldexpf(1.0f, -100); q_adv[3 * hd + 1] = ldexpf(1.0f, -127);
                                    /* sb=4: AGX-FTZ sentinel [1e20, 1e-20] */
                                    q_adv[4 * hd + 0] = 1.0e20f; q_adv[4 * hd + 1] = 1.0e-20f;
                                    /* sb=5: NaN, -Inf, -0.0f, 1.0f */
                                    q_adv[5 * hd + 0] = NAN; q_adv[5 * hd + 1] = -INFINITY; q_adv[5 * hd + 2] = -0.0f; q_adv[5 * hd + 3] = 1.0f;
                                    /* sb=6: normal finite */
                                    q_adv[6 * hd + 0] = 0.75f; q_adv[6 * hd + 1] = -0.25f;
                                    /* sb=7: -0.0f everywhere */
                                    for (uint32_t c = 0u; c < hd; ++c) q_adv[7 * hd + c] = -0.0f;
                                    std::vector<uint16_t> rk16((size_t)rl * hd, 0u);
                                    std::vector<int> r_kexp = {0, 0, 90, 0};
                                    rk16[0 * hd + 0] = (uint16_t)scar_core_qw4_ring_fp16_encode_elem_u16(1.0f, 0);
                                    rk16[1 * hd + 0] = 0x0C00u; rk16[1 * hd + 1] = 0x7000u;
                                    rk16[2 * hd + 1] = 0x0001u;
                                    rk16[3 * hd + 3] = (uint16_t)scar_core_qw4_ring_fp16_encode_elem_u16(0.5f, 0);
                                    bool ok_adv32 = check_qpre_parity(hd, n_q, n_kv, t_blk, 0u, false, q_adv, k_empty, rk16, r_kexp, rl, bmax);
                                    /* hd=3 < SCAR_QW4_Q_PRE_F16_MIN_HD fail-soft (both PREP & 6p must ignore Q_PRE_F16 and match!) */
                                    std::vector<float> q3(4u * 3u, 0.5f);
                                    std::vector<uint16_t> rk3(4u * 3u, (uint16_t)scar_core_qw4_ring_fp16_encode_elem_u16(0.25f, 0));
                                    std::vector<int> re3(4u, 0);
                                    bool ok_hd3 = check_qpre_parity(3u, 1u, 1u, 4u, 0u, false, q3, k_empty, rk3, re3, 4u, 1u);
                                    ok_ad2 = (ok_adv32 && ok_hd3);
                                }

                                /* ad3: Adaptive eff_pre_blk=32 live engine parity (ring_len=128, B=64 prefill vs B=1 seq, delta_bytes==0) */
                                if (ok_ad2) {
                                    ScarQw4EngineConfig c128;
                                    scar_qw4_default_engine_config(&c128);
                                    c128.ring_len       = 128u;
                                    c128.sink_len       = 4u;
                                    c128.biorth_slots   = 64u;
                                    c128.biorth_buckets = 16u;
                                    c128.ring_fp16      = 1;
                                    c128.biorth_fp16    = 1;
                                    c128.ring_elastic   = 1;
                                    ScarQw4MetalEngine *m_s = nullptr, *m_p = nullptr;
                                    if (scar_qw4_metal_open(f_mod.path, f_eng.path, f_bpe.path, nullptr, &c128, &m_s) == 0 &&
                                        scar_qw4_metal_open(f_mod.path, f_eng.path, f_bpe.path, nullptr, &c128, &m_p) == 0) {
                                        ScarQw4ModelInfo inf128 = {};
                                        if (scar_qw4_metal_get_info(m_p, &inf128) == 0 && inf128.vocab_size > 0u) {
                                            const uint32_t V128 = inf128.vocab_size;
                                            std::vector<uint32_t> tk(64u);
                                            for (uint32_t i = 0u; i < 64u; ++i) tk[i] = (i * 13u + 7u) % V128;
                                            std::vector<float> ls(V128, 0.0f), lp(V128, 0.0f);
                                            ScarQw4StepMetrics ms = {}, mp2 = {};
                                            bool s_ok = true;
                                            for (uint32_t i = 0u; i < 64u && s_ok; ++i) {
                                                if (scar_qw4_metal_step_token(m_s, tk[i], (i + 1u == 64u) ? ls.data() : nullptr, &ms) != 0) s_ok = false;
                                            }
                                            if (s_ok && scar_qw4_metal_prefill_tokens(m_p, tk.data(), 64u, 0u, lp.data(), &mp2) == 0 && mp2.delta_bytes == 0) {
                                                float max_d = 0.0f;
                                                for (uint32_t v = 0u; v < V128; ++v) {
                                                    float d = fabsf(ls[v] - lp[v]);
                                                    if (!scar_isfinite_f32(lp[v]) || d > max_d) max_d = (!scar_isfinite_f32(lp[v])) ? 1e30f : d;
                                                }
                                                ok_ad3 = (max_d <= 5.0e-3f);
                                            }
                                        }
                                    }
                                    if (m_s) scar_qw4_metal_close(m_s);
                                    if (m_p) scar_qw4_metal_close(m_p);
                                }
                            }
                            wave2i2_ok = (ok_ad0 && ok_ad1 && ok_ad2 && ok_ad3);
                            if (!wave2i2_ok) {
                                fprintf(stderr, "  [Gate 27ad Wave 2I-2 Metal detail] ad0=%d ad1=%d ad2=%d ad3=%d\n",
                                        ok_ad0?1:0, ok_ad1?1:0, ok_ad2?1:0, ok_ad3?1:0);
                            }
                        }

                        /* Gate 27ae (Wave 2I-3): Super-Charged MoE B_w <= 2048 (A <= 16384) + B_super <= 8192 Tiered Fail-Soft:
                         *   (ae1) Direct k_qw4_moe_group_sort @ B=2048, K=8, A=16384: all-to-e0 (256 chunks@64, 2048 chunks@8,
                         *         full monotonic ascending (b,k) order + exact ind_args[0..6]), E=256 (256 chunks@64), E=1025 clamp to B=128
                         *   (ae2) E2E 0.0-ULP memcmp==0 across all 4 tiers (B_super=128/512/1024/2048/8192) & Slab-Stream=1 @ S=2055 (2048+7)
                         *         & S=2056 (2048+8) + follow-up warm decode hits + NO_HC_NO_NORM + PLE/Engram consistency, delta_bytes==0
                         *   (ae3) Fail-closed env validation ("8192" OK, "8320"/"16384" rejected) + tight-budget fail-soft parity */
                        bool wave2i3_ok = false;
                        @autoreleasepool {
                            bool ok_ae1 = false, ok_ae2 = false, ok_ae3 = false;
                            /* ae1: Direct k_qw4_moe_group_sort at full 2048 x 8 = 16384 capacity */
                            {
                                id<MTLDevice> dev_ae = MTLCreateSystemDefaultDevice();
                                id<MTLCommandQueue> q_ae = (dev_ae != nil) ? [dev_ae newCommandQueue] : nil;
                                NSArray<NSString*>* req_ae = @[@"k_qw4_moe_group_sort"];
                                id<MTLLibrary> lib_ae = (dev_ae != nil) ? scar_metal_load_library_common(
                                    dev_ae, (const void*)&scar_metal_engine_load_zero_copy, "Gate27ae", req_ae) : nil;
                                id<MTLComputePipelineState> p_ms = (lib_ae != nil)
                                    ? scar_metal_make_pso_common(dev_ae, lib_ae, "k_qw4_moe_group_sort", "Gate27ae") : nil;
                                if (q_ae != nil && p_ms != nil) {
                                    const uint32_t B_max_g = SCAR_QW4_MOE_GROUP_MAX_BATCH;
                                    const uint32_t A_max_g = SCAR_QW4_MOE_GROUP_MAX_ASSIGN;
                                    MTLResourceOptions shr = MTLResourceStorageModeShared;
                                    id<MTLBuffer> b_ti = [dev_ae newBufferWithLength:(size_t)A_max_g * 4u options:shr];
                                    id<MTLBuffer> b_tw = [dev_ae newBufferWithLength:(size_t)A_max_g * 4u options:shr];
                                    id<MTLBuffer> b_ae = [dev_ae newBufferWithLength:(size_t)A_max_g * 4u options:shr];
                                    id<MTLBuffer> b_at = [dev_ae newBufferWithLength:(size_t)A_max_g * 4u options:shr];
                                    id<MTLBuffer> b_ad = [dev_ae newBufferWithLength:(size_t)A_max_g * 4u options:shr];
                                    id<MTLBuffer> b_ch = [dev_ae newBufferWithLength:(size_t)A_max_g * sizeof(ScarGpuMoeGemmChunk) options:shr];
                                    id<MTLBuffer> b_mt = [dev_ae newBufferWithLength:8u options:shr];
                                    id<MTLBuffer> b_ia = [dev_ae newBufferWithLength:SCAR_QW4_MOE_IND_COUNT * sizeof(ScarGpuIndirectArgs) options:shr];
                                    if (b_ti && b_tw && b_ae && b_at && b_ad && b_ch && b_mt && b_ia &&
                                        B_max_g == 2048u && A_max_g == 16384u) {
                                        const NSUInteger ms_tg = scar_metal_clamped_tg_256(p_ms);
                                        uint32_t* ti = static_cast<uint32_t*>([b_ti contents]);
                                        float*    tw = static_cast<float*>([b_tw contents]);
                                        auto dispatch_sort = [&](uint32_t Bm, uint32_t Km, uint32_t Em, uint32_t ctm,
                                                                 uint32_t exp_a, uint32_t exp_c) -> bool {
                                            ScarGpuMoeGroupSortParams sp = {};
                                            sp.batch_size = Bm; sp.top_k = Km; sp.num_experts = Em;
                                            sp.max_tiles_gu = 4u; sp.max_scar_gu = 2u; sp.row_tgs_gu = 3u;
                                            sp.act_tgs = 5u; sp.max_tiles_dn = 6u; sp.max_scar_dn = 2u;
                                            sp.row_tgs_dn = 7u; sp.chunk_tm = ctm;
                                            id<MTLCommandBuffer> cb = [q_ae commandBuffer];
                                            id<MTLComputeCommandEncoder> ec = (cb != nil) ? [cb computeCommandEncoder] : nil;
                                            if (cb == nil || ec == nil) return false;
                                            [ec setComputePipelineState:p_ms];
                                            [ec setBytes:&sp length:sizeof(sp) atIndex:0];
                                            [ec setBuffer:b_ti offset:0 atIndex:1]; [ec setBuffer:b_tw offset:0 atIndex:2];
                                            [ec setBuffer:b_ae offset:0 atIndex:3]; [ec setBuffer:b_at offset:0 atIndex:4];
                                            [ec setBuffer:b_ad offset:0 atIndex:5]; [ec setBuffer:b_ch offset:0 atIndex:6];
                                            [ec setBuffer:b_mt offset:0 atIndex:7]; [ec setBuffer:b_ia offset:0 atIndex:8];
                                            [ec dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(ms_tg, 1, 1)];
                                            [ec endEncoding];
                                            if (scar_metal_commit_and_wait_common(cb, -1) != 0) return false;
                                            const uint32_t* mt = static_cast<const uint32_t*>([b_mt contents]);
                                            const ScarGpuIndirectArgs* ia = static_cast<const ScarGpuIndirectArgs*>([b_ia contents]);
                                            if (mt[0] != exp_a || mt[1] != exp_c) return false;
                                            uint32_t ya = (exp_a > 0u) ? exp_a : 1u;
                                            uint32_t yc = (exp_c > 0u) ? exp_c : 1u;
                                            return (ia[SCAR_QW4_MOE_IND_PREP_GU].threadgroupsPerGrid[1] == ya &&
                                                    ia[SCAR_QW4_MOE_IND_GU].threadgroupsPerGrid[1]      == yc &&
                                                    ia[SCAR_QW4_MOE_IND_ACT].threadgroupsPerGrid[1]     == ya &&
                                                    ia[SCAR_QW4_MOE_IND_DN].threadgroupsPerGrid[1]      == yc);
                                        };
                                        /* Case 1: All 2048 x 8 -> expert 0 (16384 valid -> 256 chunks@64 & 2048 chunks@8, strict ascending order!) */
                                        const uint32_t exp_c1_sgm = (A_max_g + SCAR_QW4_SGM_TM - 1u) / SCAR_QW4_SGM_TM;
                                        for (uint32_t i = 0u; i < A_max_g; ++i) { ti[i] = 0u; tw[i] = 0.125f; }
                                        bool c1 = dispatch_sort(B_max_g, SCAR_MOE_MAX_TOPK, 256u, SCAR_QW4_SGM_TM, A_max_g, exp_c1_sgm);
                                        if (c1) {
                                            const uint32_t* at = static_cast<const uint32_t*>([b_at contents]);
                                            const uint32_t* ad = static_cast<const uint32_t*>([b_ad contents]);
                                            for (uint32_t i = 0u; i < A_max_g; ++i) {
                                                if (at[i] != (i / SCAR_MOE_MAX_TOPK) || ad[i] != i) { c1 = false; break; }
                                            }
                                        }
                                        bool c2 = c1 && dispatch_sort(B_max_g, SCAR_MOE_MAX_TOPK, 256u, SCAR_QW4_GEMM_TM, A_max_g, 2048u);
                                        /* Case 2: Balanced E=256 (64 tok/expert -> ceil(64/SGM_TM) chunks/expert = 256 chunks@64) */
                                        const uint32_t exp_c3_sgm = 256u * ((64u + SCAR_QW4_SGM_TM - 1u) / SCAR_QW4_SGM_TM);
                                        for (uint32_t i = 0u; i < A_max_g; ++i) { ti[i] = i & 255u; tw[i] = 0.125f; }
                                        bool c3 = c2 && dispatch_sort(B_max_g, SCAR_MOE_MAX_TOPK, 256u, SCAR_QW4_SGM_TM, A_max_g, exp_c3_sgm);
                                        /* Case 3: E=1025 bitonic fallback with batch_size=2048 safely clamps to B=128 (A=1024) */
                                        for (uint32_t i = 0u; i < A_max_g; ++i) { ti[i] = i % 1025u; tw[i] = 0.25f; }
                                        bool c4 = c3 && dispatch_sort(B_max_g, SCAR_MOE_MAX_TOPK, SCAR_QW4_MOE_COUNT_SORT_MAX_E + 1u,
                                                                      SCAR_QW4_SGM_TM, SCAR_QW4_MOE_MAX_ASSIGN, SCAR_QW4_MOE_MAX_ASSIGN);
                                        ok_ae1 = c4;
                                    }
                                }
                            }

                            /* ae2: E2E 0.0-ULP memcmp==0 across all 4 tiers (128/512/1024/2048/8192) + Slab-Stream=1 @ S=2055 & S=2056 */
                            if (ok_ae1) {
                                ScarQw4ModelInfo i2i3 = {};
                                (void)scar_qw4_metal_get_info(m27, &i2i3);
                                const uint32_t v27 = (i2i3.vocab_size > 2u) ? i2i3.vocab_size : 64u;
                                ScarQw4EngineConfig cae;
                                scar_qw4_default_engine_config(&cae);
                                cae.ring_len       = 256u;
                                cae.sink_len       = 4u;
                                cae.biorth_slots   = 64u;
                                cae.biorth_buckets = 8u;
                                cae.ring_fp16      = 1;
                                cae.biorth_fp16    = 1;
                                cae.ring_elastic   = 1;
                                cae.verify_crc     = 0;

                                const uint32_t cnt_2055 = SCAR_QW4_MOE_GROUP_MAX_BATCH + 7u; /* 2048 + 7 ragged tail (< 8!) */
                                const uint32_t cnt_2056 = SCAR_QW4_MOE_GROUP_MAX_BATCH + 8u; /* 2048 + 8 SGM tail */
                                std::vector<uint32_t> p2056(cnt_2056);
                                for (uint32_t i = 0u; i < cnt_2056; ++i) {
                                    uint64_t h = scar_core_splitmix64((uint64_t)(i + 193u) * 0x9E3779B97F4A7C15ULL);
                                    p2056[i] = 2u + (uint32_t)(h % ((v27 > 66u) ? 64u : (v27 - 2u)));
                                }
                                auto run_tier_zc = [&](const char* sb_str, uint32_t n_tok,
                                                       std::vector<float>& out_l, std::vector<float>& out_d) -> bool {
                                    ScarQw4MetalEngine* me = nullptr;
                                    setenv("SCAR_METAL_PREFILL_SUPER_BATCH", sb_str, 1);
                                    unsetenv("SCAR_METAL_MOE_LRU_BUDGET_MB");
                                    unsetenv("SCAR_METAL_MOE_SLAB_STREAM");
                                    int r = scar_qw4_metal_open(f_mod.path, f_eng.path, f_bpe.path, nullptr, &cae, &me);
                                    unsetenv("SCAR_METAL_PREFILL_SUPER_BATCH");
                                    bool ok = false;
                                    if (r == 0 && me != nullptr) {
                                        out_l.assign(v27, 0.0f); out_d.assign(v27, 0.0f);
                                        ScarQw4StepMetrics sm = {}, dm = {};
                                        if (scar_qw4_metal_prefill_tokens(me, p2056.data(), n_tok, 0u, out_l.data(), &sm) == 0 &&
                                            sm.delta_bytes == 0 &&
                                            scar_qw4_metal_step_token(me, p2056[17], out_d.data(), &dm) == 0 &&
                                            dm.delta_bytes == 0) {
                                            ok = true;
                                        }
                                    }
                                    if (me) scar_qw4_metal_close(me);
                                    return ok;
                                };
                                std::vector<float> l128, d128, l512, d512, l1024, d1024, l2048, d2048, l8192, d8192;
                                bool zc_ok = run_tier_zc("128",  cnt_2055, l128,  d128)  &&
                                             run_tier_zc("512",  cnt_2055, l512,  d512)  &&
                                             run_tier_zc("1024", cnt_2055, l1024, d1024) &&
                                             run_tier_zc("2048", cnt_2055, l2048, d2048) &&
                                             run_tier_zc("8192", cnt_2055, l8192, d8192) &&
                                             memcmp(l128.data(), l512.data(),  (size_t)v27 * 4u) == 0 &&
                                             memcmp(l128.data(), l1024.data(), (size_t)v27 * 4u) == 0 &&
                                             memcmp(l128.data(), l2048.data(), (size_t)v27 * 4u) == 0 &&
                                             memcmp(l128.data(), l8192.data(), (size_t)v27 * 4u) == 0 &&
                                             memcmp(d128.data(), d8192.data(), (size_t)v27 * 4u) == 0;
                                /* Slab-Stream=1 @ B_super=8192 on S=2055 & S=2056 + warm decode hits */
                                bool ss_ok = false;
                                if (zc_ok) {
                                    ScarQw4MetalEngine* m_ss = nullptr;
                                    setenv("SCAR_METAL_PREFILL_SUPER_BATCH", "8192", 1);
                                    setenv("SCAR_METAL_MOE_LRU_BUDGET_MB", "4", 1);
                                    setenv("SCAR_METAL_MOE_SLAB_STREAM", "1", 1);
                                    int r_ss = scar_qw4_metal_open(f_mod.path, f_eng.path, f_bpe.path, nullptr, &cae, &m_ss);
                                    unsetenv("SCAR_METAL_PREFILL_SUPER_BATCH");
                                    unsetenv("SCAR_METAL_MOE_LRU_BUDGET_MB");
                                    unsetenv("SCAR_METAL_MOE_SLAB_STREAM");
                                    if (r_ss == 0 && m_ss != nullptr) {
                                        std::vector<float> l_ss(v27, 0.0f), d_ss(v27, 0.0f);
                                        ScarQw4StepMetrics sm_ss = {}, dm_ss = {};
                                        ScarQw4MetalLruStats st1 = {}, st2 = {};
                                        if (scar_qw4_metal_prefill_tokens(m_ss, p2056.data(), cnt_2055, 0u, l_ss.data(), &sm_ss) == 0 &&
                                            scar_qw4_metal_get_lru_stats(m_ss, &st1) == 0 &&
                                            sm_ss.delta_bytes == 0 && st1.enabled == 1u && st1.cache_misses == 0ULL &&
                                            memcmp(l128.data(), l_ss.data(), (size_t)v27 * 4u) == 0 &&
                                            scar_qw4_metal_step_token(m_ss, p2056[17], d_ss.data(), &dm_ss) == 0 &&
                                            scar_qw4_metal_get_lru_stats(m_ss, &st2) == 0 &&
                                            dm_ss.delta_bytes == 0 && st2.cache_hits > 0ULL &&
                                            memcmp(d128.data(), d_ss.data(), (size_t)v27 * 4u) == 0) {
                                            /* Also verify S=2056 (2048+8) after reset */
                                            std::vector<float> l128_b, d128_b, lss_b(v27, 0.0f);
                                            ScarQw4StepMetrics sm_b = {};
                                            if (scar_qw4_metal_reset_state(m_ss) == 0 &&
                                                run_tier_zc("128", cnt_2056, l128_b, d128_b) &&
                                                scar_qw4_metal_prefill_tokens(m_ss, p2056.data(), cnt_2056, 0u, lss_b.data(), &sm_b) == 0 &&
                                                sm_b.delta_bytes == 0 &&
                                                memcmp(l128_b.data(), lss_b.data(), (size_t)v27 * 4u) == 0) {
                                                ss_ok = true;
                                            }
                                        }
                                        scar_qw4_metal_close(m_ss);
                                    }
                                }
                                /* NO_HC_NO_NORM @ B_super=8192 parity vs B_super=128 */
                                bool nh_ok = false;
                                if (ss_ok) {
                                    ScopedTempFile f_nh_m("g27ae_nh", ".qw4.scar");
                                    ScopedTempFile f_nh_e("g27ae_nh", ".eng.scar");
                                    ScopedTempFile f_nh_b("g27ae_nh", ".bpe.scar");
                                    if (scar_test_qw4_build_full_fixture_custom(
                                            f_nh_m.path, f_nh_e.path, f_nh_b.path, nullptr, nullptr,
                                            SCAR_TEST_QW4_FIX_NO_HC_NO_NORM, 64u, 2u, 2) == 0) {
                                        ScarQw4MetalEngine *m1 = nullptr, *m8 = nullptr;
                                        setenv("SCAR_METAL_PREFILL_SUPER_BATCH", "128", 1);
                                        int r1 = scar_qw4_metal_open(f_nh_m.path, f_nh_e.path, f_nh_b.path, nullptr, &cae, &m1);
                                        setenv("SCAR_METAL_PREFILL_SUPER_BATCH", "8192", 1);
                                        int r8 = scar_qw4_metal_open(f_nh_m.path, f_nh_e.path, f_nh_b.path, nullptr, &cae, &m8);
                                        unsetenv("SCAR_METAL_PREFILL_SUPER_BATCH");
                                        if (r1 == 0 && r8 == 0 && m1 && m8) {
                                            ScarQw4ModelInfo inf_nh = {};
                                            if (scar_qw4_metal_get_info(m1, &inf_nh) == 0 && inf_nh.vocab_size > 0u) {
                                                const uint32_t Vnh = inf_nh.vocab_size;
                                                std::vector<uint32_t> pnh(cnt_2055);
                                                for (uint32_t i = 0u; i < cnt_2055; ++i) pnh[i] = p2056[i] % Vnh;
                                                std::vector<float> ln1(Vnh, 0.0f), ln8(Vnh, 0.0f);
                                                ScarQw4StepMetrics s1 = {}, s8 = {};
                                                if (scar_qw4_metal_prefill_tokens(m1, pnh.data(), cnt_2055, 0u, ln1.data(), &s1) == 0 &&
                                                    scar_qw4_metal_prefill_tokens(m8, pnh.data(), cnt_2055, 0u, ln8.data(), &s8) == 0 &&
                                                    s8.delta_bytes == 0 &&
                                                    memcmp(ln1.data(), ln8.data(), (size_t)Vnh * 4u) == 0) {
                                                    nh_ok = true;
                                                }
                                            }
                                        }
                                        if (m8) scar_qw4_metal_close(m8);
                                        if (m1) scar_qw4_metal_close(m1);
                                    }
                                }
                                ok_ae2 = (zc_ok && ss_ok && nh_ok);

                                /* ae3: Fail-closed env boundary ("8320"/"16384" rejected) + tight-budget fail-soft ("1" MiB) */
                                if (ok_ae2) {
                                    bool env_ok = true;
                                    const char* bad_ae[2] = { "8320", "16384" };
                                    for (int bi = 0; env_ok && bi < 2; ++bi) {
                                        setenv("SCAR_METAL_PREFILL_SUPER_BATCH", bad_ae[bi], 1);
                                        ScarQw4MetalEngine* mb = nullptr;
                                        int rb = scar_qw4_metal_open(f_mod.path, f_eng.path, f_bpe.path, nullptr, &cae, &mb);
                                        unsetenv("SCAR_METAL_PREFILL_SUPER_BATCH");
                                        if (mb) scar_qw4_metal_close(mb);
                                        if (rb == 0) env_ok = false;
                                    }
                                    bool fs_ok = false;
                                    if (env_ok) {
                                        ScarQw4MetalEngine* m_fs = nullptr;
                                        setenv("SCAR_METAL_PREFILL_SUPER_BATCH", "8192", 1);
                                        setenv("SCAR_METAL_MOE_LRU_BUDGET_MB", "1", 1);
                                        setenv("SCAR_METAL_MOE_SLAB_STREAM", "1", 1);
                                        int r_fs = scar_qw4_metal_open(f_mod.path, f_eng.path, f_bpe.path, nullptr, &cae, &m_fs);
                                        unsetenv("SCAR_METAL_PREFILL_SUPER_BATCH");
                                        unsetenv("SCAR_METAL_MOE_LRU_BUDGET_MB");
                                        unsetenv("SCAR_METAL_MOE_SLAB_STREAM");
                                        if (r_fs == 0 && m_fs != nullptr) {
                                            std::vector<float> l_fs(v27, 0.0f);
                                            ScarQw4StepMetrics sm_fs = {};
                                            if (scar_qw4_metal_prefill_tokens(m_fs, p2056.data(), cnt_2055, 0u, l_fs.data(), &sm_fs) == 0 &&
                                                sm_fs.delta_bytes == 0 &&
                                                memcmp(l128.data(), l_fs.data(), (size_t)v27 * 4u) == 0) {
                                                fs_ok = true;
                                            }
                                            scar_qw4_metal_close(m_fs);
                                        }
                                    }
                                    ok_ae3 = (env_ok && fs_ok);
                                }
                            }
                            wave2i3_ok = (ok_ae1 && ok_ae2 && ok_ae3);
                            if (!wave2i3_ok) {
                                fprintf(stderr, "  [Gate 27ae Wave 2I-3 Metal detail] ae1=%d ae2=%d ae3=%d\n",
                                        ok_ae1?1:0, ok_ae2?1:0, ok_ae3?1:0);
                            }
                        }

                        /* Gate 27af (Wave 2J-1a): Linear-packed 6p->6c_chunk under multi-bank nb=2 & partial multi-bucket kb=8
                         * (physical != logical), 6a hoisted s_alpha_h + SIMD32 unit_row + SIMD32 Walsh (6a & 6b parity),
                         * 6b cached s_w = G^-1 g (append + replace Woodbury), coalesced 16-lane half-warp W_fast gist,
                         * and ~252 MiB d_x_col reclamation (both zero-scar & scar-bearing lazy_routed fixtures, delta_bytes==0). */
                        bool wave2j1a_ok = false;
                        @autoreleasepool {
                            bool ok_af1 = false, ok_af2 = false;
                            ScarQw4EngineConfig caf = {};
                            scar_qw4_default_engine_config(&caf);
                            caf.verify_crc       = 0;
                            caf.ring_len         = 160u;
                            caf.biorth_slots     = 32u;
                            caf.biorth_buckets   = 8u; /* b_sub=4, sparse partial buckets -> !bio_all_full! */
                            caf.sink_len         = 2u;
                            caf.ring_fp16        = 1;
                            caf.biorth_fp16      = 1;
                            caf.ring_elastic     = 1;
                            caf.num_ring_banks   = 2u;
                            caf.ring_banks[0]    = {   0u, 128u, SCAR_QW4_BANK_PROMOTE | SCAR_QW4_BANK_ELASTIC, 0u };
                            caf.ring_banks[1]    = { 128u,  32u, SCAR_QW4_BANK_PROMOTE, 0u };
                            caf.inv_temp         = 1.0f;
                            caf.anti_loop_pen    = 0.0f;
                            caf.surp_thresh      = 0.0f; /* force dense Biorth admissions + replacements! */

                            /* af1: 220-tok prefill across bank switches (forces use_chunk=1, physical!=logical in Ring & Biorth + W_fast gist + 6b append & replace!) */
                            {
                                ScarQw4MetalEngine* m_chk = nullptr;
                                ScarQw4MetalEngine* m_seq = nullptr;
                                ScarQw4CpuEngine*   c_ref = nullptr;
                                if (scar_qw4_metal_open(f_mod.path, f_eng.path, f_bpe.path, nullptr, &caf, &m_chk) == 0 &&
                                    scar_qw4_metal_open(f_mod.path, f_eng.path, f_bpe.path, nullptr, &caf, &m_seq) == 0 &&
                                    scar_qw4_cpu_open(f_mod.path, f_eng.path, f_bpe.path, nullptr, &caf, &c_ref) == 0 &&
                                    m_chk && m_seq && c_ref) {
                                    ScarQw4ModelInfo iaf = {};
                                    scar_qw4_metal_get_info(m_chk, &iaf);
                                    const uint32_t Vaf = iaf.vocab_size;
                                    const uint32_t N_af = 220u;
                                    std::vector<uint32_t> tok_af(N_af);
                                    for (uint32_t i = 0u; i < N_af; ++i) tok_af[i] = (i * 11u + 3u) % Vaf;
                                    std::vector<float> lc_chk(Vaf, 0.0f), lc_seq(Vaf, 0.0f), lc_cpu(Vaf, 0.0f);
                                    ScarQw4StepMetrics m1 = {}, m2 = {}, m3 = {};
                                    bool run_ok = true;
                                    /* Seg 0 (bank 0): 48 tok -> Seg 1 (bank 1): 24 tok -> Seg 2 (bank 0): 148 tok (evicts into Biorth + W_fast!) */
                                    const uint32_t seg_len[3]  = { 48u, 24u, 148u };
                                    const uint32_t seg_bank[3] = { 0u,  1u,  0u   };
                                    uint32_t off = 0u;
                                    for (int s = 0; s < 3 && run_ok; ++s) {
                                        const uint32_t rfl = (seg_bank[s] << SCAR_QW4_STEP_ROUTE_SHIFT);
                                        const uint32_t fl  = rfl | ((s == 2) ? 0u : SCAR_QW4_STEP_SKIP_READOUT);
                                        if (scar_qw4_metal_prefill_tokens(m_chk, tok_af.data() + off, seg_len[s], fl,
                                                                          (s == 2) ? lc_chk.data() : nullptr, &m1) != 0) {
                                            run_ok = false; break;
                                        }
                                        for (uint32_t t = 0u; t < seg_len[s]; ++t) {
                                            const bool is_last = (s == 2 && t + 1u == seg_len[s]);
                                            const uint32_t sfl = rfl | (is_last ? 0u : SCAR_QW4_STEP_SKIP_READOUT);
                                            if (scar_qw4_metal_step_token_ex(m_seq, tok_af[off + t], sfl,
                                                                             is_last ? lc_seq.data() : nullptr, &m2) != 0 ||
                                                scar_qw4_cpu_step_token_ex(c_ref, tok_af[off + t], sfl,
                                                                           is_last ? lc_cpu.data() : nullptr, &m3) != 0) {
                                                run_ok = false; break;
                                            }
                                        }
                                        off += seg_len[s];
                                    }
                                    if (run_ok && m1.delta_bytes == 0 && m2.delta_bytes == 0 && m3.delta_bytes == 0) {
                                        double d_cs = 0.0, d_cc = 0.0, n_chk = 0.0, n_seq = 0.0, n_cpu = 0.0;
                                        bool fin_ok = true;
                                        for (uint32_t i = 0u; i < Vaf; ++i) {
                                            if (!scar_isfinite_f32(lc_chk[i]) || !scar_isfinite_f32(lc_seq[i]) || !scar_isfinite_f32(lc_cpu[i])) {
                                                fin_ok = false; break;
                                            }
                                            d_cs  += (double)lc_chk[i] * (double)lc_seq[i];
                                            d_cc  += (double)lc_chk[i] * (double)lc_cpu[i];
                                            n_chk += (double)lc_chk[i] * (double)lc_chk[i];
                                            n_seq += (double)lc_seq[i] * (double)lc_seq[i];
                                            n_cpu += (double)lc_cpu[i] * (double)lc_cpu[i];
                                        }
                                        double cos_seq = (n_chk > 0.0 && n_seq > 0.0) ? (d_cs / sqrt(n_chk * n_seq)) : 0.0;
                                        double cos_cpu = (n_chk > 0.0 && n_cpu > 0.0) ? (d_cc / sqrt(n_chk * n_cpu)) : 0.0;
                                        ok_af1 = (fin_ok && cos_seq > 0.999 && cos_cpu > 0.995);
                                        if (!ok_af1) {
                                            fprintf(stderr, "  [Gate 27af af1 detail] fin=%d cos_seq=%.6f cos_cpu=%.6f\n",
                                                    fin_ok?1:0, cos_seq, cos_cpu);
                                        }
                                    }
                                }
                                if (m_chk) scar_qw4_metal_close(m_chk);
                                if (m_seq) scar_qw4_metal_close(m_seq);
                                if (c_ref) scar_qw4_cpu_close(c_ref);
                            }

                            /* af2: d_x_col reclamation under lazy_routed Slab-Stream (vc=0 vs vc=1) & Full-ZC across 160-tok prefill + decode */
                            if (ok_af1) {
                                ScarQw4EngineConfig caf_vc0 = {};
                                scar_qw4_default_engine_config(&caf_vc0);
                                caf_vc0.verify_crc     = 0;
                                caf_vc0.ring_len       = 64u;
                                caf_vc0.biorth_slots   = 16u;
                                caf_vc0.biorth_buckets = 1u;
                                caf_vc0.sink_len       = 2u;
                                caf_vc0.ring_fp16      = 1;
                                caf_vc0.biorth_fp16    = 1;
                                caf_vc0.ring_elastic   = 1;
                                caf_vc0.inv_temp       = 1.0f;
                                caf_vc0.anti_loop_pen  = 0.0f;
                                ScarQw4EngineConfig caf_vc1 = caf_vc0;
                                caf_vc1.verify_crc = 1;

                                ScarQw4MetalEngine *m_zc = nullptr, *m_lz = nullptr;
                                int rz = scar_qw4_metal_open(f_mod.path, f_eng.path, f_bpe.path, nullptr, &caf_vc1, &m_zc);
                                setenv("SCAR_METAL_MOE_LRU_BUDGET_MB", "1", 1);
                                setenv("SCAR_METAL_MOE_SLAB_STREAM", "1", 1);
                                int rl2 = scar_qw4_metal_open(f_mod.path, f_eng.path, f_bpe.path, nullptr, &caf_vc0, &m_lz);
                                unsetenv("SCAR_METAL_MOE_LRU_BUDGET_MB");
                                unsetenv("SCAR_METAL_MOE_SLAB_STREAM");
                                if (rz == 0 && rl2 == 0 && m_zc && m_lz) {
                                    ScarQw4ModelInfo i2 = {};
                                    scar_qw4_metal_get_info(m_zc, &i2);
                                    const uint32_t V2 = i2.vocab_size;
                                    const uint32_t N2 = 160u;
                                    std::vector<uint32_t> t2(N2);
                                    for (uint32_t i = 0u; i < N2; ++i) t2[i] = (i * 7u + 1u) % V2;
                                    std::vector<float> l_zc(V2, 0.0f), l_lz(V2, 0.0f), l_dc(V2, 0.0f);
                                    ScarQw4StepMetrics sz = {}, sl = {}, sd = {};
                                    if (scar_qw4_metal_prefill_tokens(m_zc, t2.data(), N2, 0u, l_zc.data(), &sz) == 0 &&
                                        scar_qw4_metal_prefill_tokens(m_lz, t2.data(), N2, 0u, l_lz.data(), &sl) == 0 &&
                                        scar_qw4_metal_step_token_ex(m_lz, t2[0], 0u, l_dc.data(), &sd) == 0 &&
                                        sz.delta_bytes == 0 && sl.delta_bytes == 0 && sd.delta_bytes == 0 &&
                                        memcmp(l_zc.data(), l_lz.data(), (size_t)V2 * 4u) == 0) {
                                        bool fin_dc = true;
                                        for (uint32_t i = 0u; i < V2; ++i) {
                                            if (!scar_isfinite_f32(l_dc[i])) { fin_dc = false; break; }
                                        }
                                        ok_af2 = fin_dc;
                                    }
                                }
                                if (m_zc)  scar_qw4_metal_close(m_zc);
                                if (m_lz)  scar_qw4_metal_close(m_lz);
                            }

                            wave2j1a_ok = (ok_af1 && ok_af2);
                            if (!wave2j1a_ok) {
                                fprintf(stderr, "  [Gate 27af Wave 2J-1a Metal detail] af1=%d af2=%d\n",
                                        ok_af1?1:0, ok_af2?1:0);
                            }
                        }

                        /* Gate 27ag (Wave 2J-1b — Cognitive Quick-Wins Beyond NIAH):
                         *   (ag1) Pre-cap_gain exact 1-pass Tsallis-1.5 epistemic vacuum abstention (C99 == Metal E2E
                         *         under auto_cap_gain=2.0 + vacuum_kappa=0.45 on flat vs sharp regimes, PLUS direct
                         *         k_qw4_tsallis15_stage3 SRAM fast-path & full-vocab fallback verification).
                         *   (ag2) Sink-excluded Tsallis-1.5 dispersion W_fast gate + per-subblock h_kv_sub timescales
                         *         (C99 == Metal chunked & sequential parity post-eviction, delta_bytes == 0).
                         *   (ag3) Phase-0 NoPE temporal override superseding on k_qw4_scache_mh_biorth_update (hd=64,
                         *         rot_dim=32 -> nope_dim=32): append attenuation 0.25x, full-bucket eviction of
                         *         superseded victim with ZERO .uscar v2 zombie drain, and non-erosion on rejected filler
                         *         or older/same-value candidates! */
                        bool wave2j1b_ok = false;
                        @autoreleasepool {
                            bool ok_ag1 = false, ok_ag2 = false, ok_ag3 = false;
                            id<MTLDevice> ag_dev = MTLCreateSystemDefaultDevice();
                            NSArray<NSString*>* req_ag = @[ @"k_qw4_tsallis15_stage3", @"k_qw4_scache_mh_biorth_update" ];
                            id<MTLLibrary> ag_lib = (ag_dev != nil)
                                ? scar_metal_load_library_common(ag_dev, (const void*)&scar_metal_engine_load_zero_copy, "Gate27ag", req_ag)
                                : nil;
                            id<MTLCommandQueue> ag_q = (ag_dev != nil) ? [ag_dev newCommandQueue] : nil;

                            /* ag1: Pre-cap_gain epistemic vacuum abstention (E2E C99==Metal + direct Stage3 SRAM & full-vocab!) */
                            {
                                ScarQw4EngineConfig cag_flat = {};
                                scar_qw4_default_engine_config(&cag_flat);
                                cag_flat.verify_crc    = 0;
                                cag_flat.inv_temp      = 0.05f; /* flat raw logits -> raw p_max < 0.45 -> MUST abstain even with auto_cap_gain=2.0! */
                                cag_flat.auto_cap_gain = 2.0f;
                                cag_flat.vacuum_kappa  = 0.45f;
                                cag_flat.anti_loop_pen = 0.0f;

                                ScarQw4EngineConfig cag_sharp = cag_flat;
                                cag_sharp.inv_temp      = 4.0f; /* sharp raw logits -> raw p_max >= 0.45 -> auto_cap_gain sharpens, non-vacuum! */
                                cag_sharp.vacuum_kappa  = 0.05f;

                                ScarQw4MetalEngine *mf = nullptr, *ms = nullptr;
                                ScarQw4CpuEngine   *cf = nullptr, *cs = nullptr;
                                bool ag1_e2e = false;
                                if (scar_qw4_metal_open(f_mod.path, f_eng.path, f_bpe.path, nullptr, &cag_flat,  &mf) == 0 &&
                                    scar_qw4_cpu_open  (f_mod.path, f_eng.path, f_bpe.path, nullptr, &cag_flat,  &cf) == 0 &&
                                    scar_qw4_metal_open(f_mod.path, f_eng.path, f_bpe.path, nullptr, &cag_sharp, &ms) == 0 &&
                                    scar_qw4_cpu_open  (f_mod.path, f_eng.path, f_bpe.path, nullptr, &cag_sharp, &cs) == 0 &&
                                    mf && cf && ms && cs) {
                                    ScarQw4ModelInfo iag = {};
                                    scar_qw4_metal_get_info(mf, &iag);
                                    ScarQw4StepMetrics mmf = {}, mcf = {}, mms = {}, mcs = {};
                                    if (scar_qw4_metal_step_token_ex(mf, 7u, 0u, nullptr, &mmf) == 0 &&
                                        scar_qw4_cpu_step_token_ex  (cf, 7u, 0u, nullptr, &mcf) == 0 &&
                                        scar_qw4_metal_step_token_ex(ms, 7u, 0u, nullptr, &mms) == 0 &&
                                        scar_qw4_cpu_step_token_ex  (cs, 7u, 0u, nullptr, &mcs) == 0 &&
                                        mmf.delta_bytes == 0 && mcf.delta_bytes == 0 &&
                                        mms.delta_bytes == 0 && mcs.delta_bytes == 0 &&
                                        mmf.is_vacuum == 1 && mcf.is_vacuum == 1 &&
                                        mmf.chosen_token == SCAR_QW4_VACUUM_TOKEN_SENTINEL &&
                                        mcf.chosen_token == SCAR_QW4_VACUUM_TOKEN_SENTINEL &&
                                        mmf.max_prob < 0.45f && mcf.max_prob < 0.45f &&
                                        mms.is_vacuum == 0 && mcs.is_vacuum == 0 &&
                                        mms.chosen_token == mcs.chosen_token && mms.chosen_token < iag.vocab_size) {
                                        ag1_e2e = true;
                                    }
                                }
                                if (mf) scar_qw4_metal_close(mf);
                                if (cf) scar_qw4_cpu_close(cf);
                                if (ms) scar_qw4_metal_close(ms);
                                if (cs) scar_qw4_cpu_close(cs);

                                /* Direct k_qw4_tsallis15_stage3 test on BOTH SRAM fast-path (ccnt=64) & full-vocab fallback (ccnt>1024, V=2048) */
                                bool ag1_s3 = ag1_e2e;
                                if (ag1_s3) {
                                    id<MTLComputePipelineState> p_s3 = (ag_lib != nil)
                                        ? scar_metal_make_pso_common(ag_dev, ag_lib, "k_qw4_tsallis15_stage3", "Gate27ag")
                                        : nil;
                                    if (!ag_dev || !ag_lib || !p_s3 || !ag_q) {
                                        ag1_s3 = false;
                                    } else {
                                        const uint32_t V_s3 = 2048u;
                                        for (int path_mode = 0; ag1_s3 && path_mode < 2; ++path_mode) {
                                            for (int sharp_mode = 0; ag1_s3 && sharp_mode < 2; ++sharp_mode) {
                                                std::vector<float> z(V_s3, 0.0f);
                                                if (sharp_mode == 0) {
                                                    /* 16 nearly-tied top logits: raw p_max ~ 0.14 < 0.45, yet gain=3.0 WOULD have pushed p_max > 0.45! */
                                                    for (uint32_t i = 0u; i < 16u; ++i) z[i] = 1.0f - 0.02f * (float)i;
                                                } else {
                                                    /* Clear winner: raw p_max > 0.70 >= 0.45 -> gain=3.0 MUST sharpen & NOT abstain! */
                                                    z[5] = 4.0f;
                                                    z[6] = 1.5f;
                                                }
                                                uint32_t cand_ids[64];
                                                float    cand_vals[64];
                                                for (uint32_t i = 0u; i < 64u; ++i) {
                                                    cand_ids[i] = i;
                                                    cand_vals[i] = z[i];
                                                }
                                                std::vector<uint32_t> tg_fin(SCAR_QW4_SAMP_NUM_TGS, 1u);
                                                std::vector<float>    tg_zm(SCAR_QW4_SAMP_NUM_TGS, (sharp_mode == 0) ? 1.0f : 4.0f);
                                                uint32_t ccnt_buf[1] = { (path_mode == 0) ? 64u : (SCAR_QW4_SAMP_MAX_CANDS + 1u) };
                                                ScarGpuQw4SampleParams rp = {};
                                                rp.vocab_size    = V_s3;
                                                rp.inv_temp      = 1.0f;
                                                rp.cap_gain      = 3.0f;
                                                rp.vacuum_kappa  = 0.45f;
                                                rp.u_qmc         = 0.25f;
                                                rp.loop_next_tok = SCAR_QW4_VACUUM_TOKEN_SENTINEL;
                                                MTLResourceOptions shr = MTLResourceStorageModeShared;
                                                id<MTLBuffer> b_z   = [ag_dev newBufferWithBytes:z.data()      length:V_s3 * 4u options:shr];
                                                id<MTLBuffer> b_pr  = [ag_dev newBufferWithLength:V_s3 * 4u    options:shr];
                                                id<MTLBuffer> b_fin = [ag_dev newBufferWithBytes:tg_fin.data() length:tg_fin.size() * 4u options:shr];
                                                id<MTLBuffer> b_zm  = [ag_dev newBufferWithBytes:tg_zm.data()  length:tg_zm.size() * 4u options:shr];
                                                id<MTLBuffer> b_cc  = [ag_dev newBufferWithBytes:ccnt_buf      length:sizeof(ccnt_buf) options:shr];
                                                id<MTLBuffer> b_ci  = [ag_dev newBufferWithBytes:cand_ids      length:sizeof(cand_ids) options:shr];
                                                id<MTLBuffer> b_cv  = [ag_dev newBufferWithBytes:cand_vals     length:sizeof(cand_vals) options:shr];
                                                id<MTLBuffer> b_out = [ag_dev newBufferWithLength:8u * 4u      options:shr];
                                                id<MTLCommandBuffer> cb = [ag_q commandBuffer];
                                                id<MTLComputeCommandEncoder> ec = [cb computeCommandEncoder];
                                                [ec setComputePipelineState:p_s3];
                                                [ec setBytes:&rp length:sizeof(rp) atIndex:0];
                                                [ec setBuffer:b_z   offset:0 atIndex:1];
                                                [ec setBuffer:b_pr  offset:0 atIndex:2];
                                                [ec setBuffer:b_fin offset:0 atIndex:3];
                                                [ec setBuffer:b_zm  offset:0 atIndex:4];
                                                [ec setBuffer:b_cc  offset:0 atIndex:5];
                                                [ec setBuffer:b_ci  offset:0 atIndex:6];
                                                [ec setBuffer:b_cv  offset:0 atIndex:7];
                                                [ec setBuffer:b_out offset:0 atIndex:8];
                                                [ec dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                                                [ec endEncoding];
                                                if (scar_metal_commit_and_wait_common(cb, -1) != 0) {
                                                    ag1_s3 = false;
                                                } else {
                                                    const uint32_t* ro = static_cast<const uint32_t*>([b_out contents]);
                                                    float pmax_o = scar_bits_to_f32(ro[3]);
                                                    if (sharp_mode == 0) {
                                                        if (ro[1] != 1u || ro[0] != SCAR_QW4_VACUUM_TOKEN_SENTINEL || !(pmax_o < 0.45f)) ag1_s3 = false;
                                                    } else {
                                                        if (ro[1] != 0u || ro[0] != 5u || !(pmax_o >= 0.45f)) ag1_s3 = false;
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                                ok_ag1 = ag1_s3;
                            }

                            /* ag2: Sink-excluded Tsallis-1.5 dispersion W_fast gate + per-subblock h_kv_sub timescales (C99 == Metal chunked & seq) */
                            if (ok_ag1) {
                                ScarQw4EngineConfig cag2 = {};
                                scar_qw4_default_engine_config(&cag2);
                                cag2.verify_crc     = 0;
                                cag2.ring_len       = 24u;
                                cag2.sink_len       = 4u;
                                cag2.biorth_slots   = 16u;
                                cag2.biorth_buckets = 2u;
                                cag2.ring_fp16      = 1;
                                cag2.biorth_fp16    = 1;
                                cag2.inv_temp       = 1.0f;
                                cag2.anti_loop_pen  = 0.0f;
                                cag2.surp_thresh    = 0.0f;
                                ScarQw4MetalEngine *m_c2 = nullptr, *m_s2 = nullptr;
                                ScarQw4CpuEngine   *c_r2 = nullptr;
                                if (scar_qw4_metal_open(f_mod.path, f_eng.path, f_bpe.path, nullptr, &cag2, &m_c2) == 0 &&
                                    scar_qw4_metal_open(f_mod.path, f_eng.path, f_bpe.path, nullptr, &cag2, &m_s2) == 0 &&
                                    scar_qw4_cpu_open  (f_mod.path, f_eng.path, f_bpe.path, nullptr, &cag2, &c_r2) == 0 &&
                                    m_c2 && m_s2 && c_r2) {
                                    ScarQw4ModelInfo ia2 = {};
                                    scar_qw4_metal_get_info(m_c2, &ia2);
                                    const uint32_t V2 = ia2.vocab_size;
                                    const uint32_t N2 = 110u;
                                    std::vector<uint32_t> t2(N2);
                                    for (uint32_t i = 0u; i < N2; ++i) t2[i] = (i * 19u + 7u) % V2;
                                    std::vector<float> lc(V2, 0.0f), ls(V2, 0.0f), lu(V2, 0.0f);
                                    ScarQw4StepMetrics mc = {}, ms = {}, mu = {};
                                    bool r2_ok = (scar_qw4_metal_prefill_tokens(m_c2, t2.data(), N2, 0u, lc.data(), &mc) == 0);
                                    for (uint32_t i = 0u; r2_ok && i < N2; ++i) {
                                        uint32_t fl = (i + 1u == N2) ? 0u : SCAR_QW4_STEP_SKIP_READOUT;
                                        if (scar_qw4_metal_step_token_ex(m_s2, t2[i], fl, (fl == 0u) ? ls.data() : nullptr, &ms) != 0 ||
                                            scar_qw4_cpu_step_token_ex  (c_r2, t2[i], fl, (fl == 0u) ? lu.data() : nullptr, &mu) != 0) {
                                            r2_ok = false; break;
                                        }
                                    }
                                    if (r2_ok && mc.delta_bytes == 0 && ms.delta_bytes == 0 && mu.delta_bytes == 0) {
                                        double cs = scar_test_cos_strict_f64(lc.data(), ls.data(), V2);
                                        double cu = scar_test_cos_strict_f64(lc.data(), lu.data(), V2);
                                        ok_ag2 = (cs > 0.999 && cu > 0.995 && mc.chosen_token == mu.chosen_token);
                                        if (!ok_ag2) {
                                            fprintf(stderr, "  [Gate 27ag ag2 detail] cos_seq=%.6f cos_cpu=%.6f tok=(%u,%u)\n",
                                                    cs, cu, mc.chosen_token, mu.chosen_token);
                                        }
                                    }
                                }
                                if (m_c2) scar_qw4_metal_close(m_c2);
                                if (m_s2) scar_qw4_metal_close(m_s2);
                                if (c_r2) scar_qw4_cpu_close(c_r2);
                            }

                            /* ag3: Phase-0 NoPE temporal override superseding on k_qw4_scache_mh_biorth_update (hd=64, rot_dim=32 -> nope_dim=32) */
                            if (ok_ag2) {
                                id<MTLComputePipelineState> p_bu = (ag_lib != nil)
                                    ? scar_metal_make_pso_common(ag_dev, ag_lib, "k_qw4_scache_mh_biorth_update", "Gate27ag3")
                                    : nil;
                                if (ag_dev && ag_lib && p_bu && ag_q) {
                                    bool cases_ok = true;
                                    /* Case 0: append (bc=2 < b_sub=4) -> slot 0 superseded (1.20 -> 0.30), slot 1 untouched (0.60).
                                     * Case 1: full bucket (bc=2 == b_sub=2, has_uscar=DRAIN) -> superseding flips victim from slot 1 (0.60)
                                     *         to slot 0 (1.20 -> 0.30), replaces slot 0 (birth=20u) & drain_meta==0 (no zombie!).
                                     * Case 2: rejected filler (surp_thresh=2.0) -> slot 0 NOT eroded (stays 1.20!).
                                     * Case 3: same value (cos_v=1.0 >= 0.80) -> NOT a mutation -> slot 0 stays 1.20!
                                     * Case 4: older/equal birth (evict_step=5u <= bb[0]=5u) -> NOT newer -> slot 0 stays 1.20! */
                                    for (int tc = 0; cases_ok && tc < 5; ++tc) {
                                        const uint32_t hd3 = 64u, D3 = 64u, rot3 = 32u;
                                        const uint32_t b_sub3 = (tc == 1) ? 2u : 4u;
                                        const uint32_t bm3 = b_sub3;
                                        const uint32_t ev_step3 = (tc == 4) ? 5u : 20u;
                                        std::vector<float> work3(D3 + 3u * hd3 + 2u + bm3 * bm3, 0.0f);
                                        std::vector<uint32_t> meta3(scar_core_qw4_sc_meta_len(1u), 0u);
                                        meta3[SCAR_QW4_SC_META_INNOV_IDX]        = scar_f32_to_bits(1.0f);
                                        meta3[SCAR_QW4_SC_META_BIORTH_EVICT_IDX] = 1u;
                                        meta3[SCAR_QW4_SC_META_EVICT_STEP_IDX]   = ev_step3;
                                        meta3[SCAR_QW4_SC_META_HDR_LEN + SCAR_QW4_SC_META_KV_BCNT_OFF]       = 2u;
                                        meta3[SCAR_QW4_SC_META_HDR_LEN + SCAR_QW4_SC_META_KV_GINV_VALID_OFF] = 0u;
                                        meta3[SCAR_QW4_SC_META_HDR_LEN + SCAR_QW4_SC_META_KV_SEMA_OFF]       = scar_f32_to_bits(1.0f);
                                        work3[D3 + 3u * hd3]      = 1.0f; /* s_attn_ev[0] */
                                        work3[D3 + 3u * hd3 + 1u] = 1.0f; /* surp_stash[0] */
                                        /* Candidate key: SO(2) phase-rotated half [0..31] along e_2 (orthogonal to slots 0,1!), NoPE half [32..63] along e_32 (matches slot 0!) */
                                        work3[D3 + hd3 + 2u]  = 0.6f;
                                        work3[D3 + hd3 + 32u] = 0.8f;
                                        /* Candidate value: e_0 for tc==3 (cos_v=1.0 -> non-mutation), else e_2 (cos_v=0.0 < 0.80 -> mutation!) */
                                        work3[D3 + 2u * hd3 + ((tc == 3) ? 0u : 2u)] = 1.0f;

                                        std::vector<float> bk3(bm3 * hd3, 0.0f), bv3(bm3 * hd3, 0.0f);
                                        /* Slot 0: SO(2) along e_0, NoPE along e_32 (cos_nope = 1.0 >= 0.94, n2 = 0.64 >= 0.05!), value along e_0 */
                                        bk3[0u * hd3 + 0u]  = 0.6f; bk3[0u * hd3 + 32u] = 0.8f;
                                        bv3[0u * hd3 + 0u]  = 1.0f;
                                        /* Slot 1: SO(2) along e_1, NoPE along e_33 (orthogonal NoPE!) */
                                        bk3[1u * hd3 + 1u]  = 0.6f; bk3[1u * hd3 + 33u] = 0.8f;
                                        bv3[1u * hd3 + 1u]  = 1.0f;

                                        std::vector<uint32_t> bkn3(bm3, scar_core_qw4_knorm_pack_u32(1.0f, 0));
                                        std::vector<float> ginv3(bm3 * bm3, 0.0f);
                                        std::vector<float> bsal3(bm3, 0.0f);
                                        bsal3[0] = 1.20f; bsal3[1] = 0.60f;
                                        std::vector<float> uloo3(bm3, 0.9f);
                                        std::vector<uint32_t> bb3(bm3, 0u);
                                        bb3[0] = 5u; bb3[1] = 6u;
                                        std::vector<uint32_t> ba3(bm3, 0u);
                                        std::vector<float> drain_buf(SCAR_QW4_RRR_DRAIN_RING_CAP * scar_core_qw4_rrr_drain_rec_floats(hd3), 0.0f);
                                        std::vector<uint32_t> drain_meta(4u, 0u);
                                        std::vector<uint32_t> dirty_log(16u, 0u);

                                        MTLResourceOptions shr = MTLResourceStorageModeShared;
                                        id<MTLBuffer> b_wrk  = [ag_dev newBufferWithBytes:work3.data()      length:work3.size()*4u      options:shr];
                                        id<MTLBuffer> b_mt   = [ag_dev newBufferWithBytes:meta3.data()      length:meta3.size()*4u      options:shr];
                                        id<MTLBuffer> b_bk   = [ag_dev newBufferWithBytes:bk3.data()        length:bk3.size()*4u        options:shr];
                                        id<MTLBuffer> b_bv   = [ag_dev newBufferWithBytes:bv3.data()        length:bv3.size()*4u        options:shr];
                                        id<MTLBuffer> b_bkn  = [ag_dev newBufferWithBytes:bkn3.data()       length:bkn3.size()*4u       options:shr];
                                        id<MTLBuffer> b_bsal = [ag_dev newBufferWithBytes:bsal3.data()      length:bsal3.size()*4u      options:shr];
                                        id<MTLBuffer> b_bb   = [ag_dev newBufferWithBytes:bb3.data()        length:bb3.size()*4u        options:shr];
                                        id<MTLBuffer> b_uloo = [ag_dev newBufferWithBytes:uloo3.data()      length:uloo3.size()*4u      options:shr];
                                        id<MTLBuffer> b_ba   = [ag_dev newBufferWithBytes:ba3.data()        length:ba3.size()*4u        options:shr];
                                        id<MTLBuffer> b_ginv = [ag_dev newBufferWithBytes:ginv3.data()      length:ginv3.size()*4u      options:shr];
                                        id<MTLBuffer> b_dbuf = [ag_dev newBufferWithBytes:drain_buf.data()  length:drain_buf.size()*4u  options:shr];
                                        id<MTLBuffer> b_dmt  = [ag_dev newBufferWithBytes:drain_meta.data() length:drain_meta.size()*4u options:shr];
                                        id<MTLBuffer> b_dlog = [ag_dev newBufferWithBytes:dirty_log.data()  length:dirty_log.size()*4u  options:shr];

                                        ScarGpuQw4ScacheParams sp3 = {};
                                        sp3.d_model = D3; sp3.h_kv_sub = 1u; sp3.q_in_dim = hd3; sp3.kv_in_dim = hd3;
                                        sp3.ring_len = 16u; sp3.biorth_slots = bm3;
                                        sp3.bank_cfg = scar_core_qw4_pack_bank_cfg(1u, 0u, 1u, 1u);
                                        sp3.sub_d = hd3; sp3.head_dim = hd3; sp3.n_q_heads = 1u; sp3.n_kv_heads = 1u;
                                        sp3.step_idx = 36u; sp3.sal_decay = 0.995f; sp3.so2_phase_dim = rot3; sp3.so2_base_freq = 1.0e7f;
                                        sp3.bank_ctrl_flags = scar_core_qw4_pack_bank_ctrl(0, 0, 1, 0); /* ring_elastic=1 -> has_birth=1! */
                                        sp3.has_uscar = (tc == 1) ? SCAR_QW4_SC_USCAR_BIT_DRAIN : 0u;
                                        sp3.surp_thresh = (tc == 2) ? 2.0f : 0.0f;

                                        id<MTLCommandBuffer> cb = [ag_q commandBuffer];
                                        id<MTLComputeCommandEncoder> ec = [cb computeCommandEncoder];
                                        [ec setComputePipelineState:p_bu];
                                        [ec setBytes:&sp3 length:sizeof(sp3) atIndex:0];
                                        [ec setBuffer:b_wrk  offset:0 atIndex:1];
                                        [ec setBuffer:b_mt   offset:0 atIndex:2];
                                        [ec setBuffer:b_bk   offset:0 atIndex:3];
                                        [ec setBuffer:b_bv   offset:0 atIndex:4];
                                        [ec setBuffer:b_bkn  offset:0 atIndex:5];
                                        [ec setBuffer:b_bsal offset:0 atIndex:6];
                                        [ec setBuffer:b_bb   offset:0 atIndex:7];
                                        [ec setBuffer:b_uloo offset:0 atIndex:8];
                                        [ec setBuffer:b_ba   offset:0 atIndex:9];
                                        [ec setBuffer:b_ginv offset:0 atIndex:10];
                                        [ec setBuffer:b_dbuf offset:0 atIndex:11];
                                        [ec setBuffer:b_dmt  offset:0 atIndex:12];
                                        [ec setBuffer:b_dlog offset:0 atIndex:13];
                                        [ec dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                                        [ec endEncoding];
                                        if (scar_metal_commit_and_wait_common(cb, -1) != 0) {
                                            cases_ok = false;
                                        } else {
                                            const float*    os = static_cast<const float*>([b_bsal contents]);
                                            const uint32_t* ob = static_cast<const uint32_t*>([b_bb contents]);
                                            const uint32_t* om = static_cast<const uint32_t*>([b_mt contents]);
                                            const uint32_t* od = static_cast<const uint32_t*>([b_dmt contents]);
                                            uint32_t bc_out = om[SCAR_QW4_SC_META_HDR_LEN + SCAR_QW4_SC_META_KV_BCNT_OFF];
                                            if (tc == 0) {
                                                /* Appended to slot 2; slot 0 superseded 1.20 -> 0.30; slot 1 unchanged 0.60 */
                                                if (bc_out != 3u || !(fabsf(os[0] - 0.30f) < 1.0e-5f) ||
                                                    !(fabsf(os[1] - 0.60f) < 1.0e-5f) || ob[2] != 20u) cases_ok = false;
                                            } else if (tc == 1) {
                                                /* Full bucket: slot 0 displaced (birth becomes 20u!) AND drain_meta[0] == 0u (no zombie drain!) */
                                                if (bc_out != 2u || ob[0] != 20u || ob[1] != 6u || od[0] != 0u) cases_ok = false;
                                            } else if (tc == 2) {
                                                /* Rejected filler: slot 0 NOT eroded, bc stays 2u */
                                                if (bc_out != 2u || !(fabsf(os[0] - 1.20f) < 1.0e-5f) || ob[0] != 5u) cases_ok = false;
                                            } else {
                                                /* Same value (tc==3) or older/equal birth (tc==4): appended to slot 2, slot 0 NOT eroded (stays 1.20)! */
                                                if (bc_out != 3u || !(fabsf(os[0] - 1.20f) < 1.0e-5f) || ob[2] != ev_step3) cases_ok = false;
                                            }
                                        }
                                    }
                                    ok_ag3 = cases_ok;
                                }
                            }

                            wave2j1b_ok = (ok_ag1 && ok_ag2 && ok_ag3);
                            if (!wave2j1b_ok) {
                                fprintf(stderr, "  [Gate 27ag Wave 2J-1b Metal detail] ag1=%d ag2=%d ag3=%d\n",
                                        ok_ag1?1:0, ok_ag2?1:0, ok_ag3?1:0);
                            }
                        }

                        /* Gate 27ah (Wave 2J-2): 64x64 i4_sgm (has_hi_t 4x1 half-skip vs 2x2 full, wr1 row>=32 adversarial scales,
                         * 64-bit lo/hi per-cell Holder isolation, COL_SPIKE_FP16) + 32x32 K_STEP=64 raw_f16_sgm (vec4 & scalar,
                         * cols>64 & odd cols, branchless Step A NaN/Inf/subnorm, Challenger [2^-10, 260.5*2^-33] counterexample). */
                        bool wave2j2_ok = false;
                        if (wave2j1b_ok) {
                            bool ok_ah1 = false, ok_ah2 = false;
                            id<MTLDevice> dev_ah = MTLCreateSystemDefaultDevice();
                            id<MTLCommandQueue> q_ah = (dev_ah != nil) ? [dev_ah newCommandQueue] : nil;
                            const bool hw_sgm_ah = (dev_ah != nil && [dev_ah supportsFamily:MTLGPUFamilyApple7]);
                            NSMutableArray<NSString*>* req_ah = [NSMutableArray arrayWithObjects:
                                @"k_qw4_gemv_prep_tiles", @"k_qw4_block_gemm", @"k_qw4_raw_f16_gemm", nil];
                            if (hw_sgm_ah) {
                                [req_ah addObject:@"k_qw4_block_gemm_i4_sgm"];
                                [req_ah addObject:@"k_qw4_raw_f16_gemm_sgm"];
                            }
                            id<MTLLibrary> lib_ah = (dev_ah != nil) ? scar_metal_load_library_common(
                                dev_ah, (const void*)&scar_metal_engine_load_zero_copy, "Gate27ah", req_ah) : nil;
                            id<MTLComputePipelineState> p_pt  = (lib_ah != nil) ? scar_metal_make_pso_common(dev_ah, lib_ah, "k_qw4_gemv_prep_tiles", "Gate27ah") : nil;
                            id<MTLComputePipelineState> p_bg  = (lib_ah != nil) ? scar_metal_make_pso_common(dev_ah, lib_ah, "k_qw4_block_gemm", "Gate27ah") : nil;
                            id<MTLComputePipelineState> p_rg  = (lib_ah != nil) ? scar_metal_make_pso_common(dev_ah, lib_ah, "k_qw4_raw_f16_gemm", "Gate27ah") : nil;
                            id<MTLComputePipelineState> p_i4s = (hw_sgm_ah && lib_ah != nil) ? scar_metal_make_pso_common(dev_ah, lib_ah, "k_qw4_block_gemm_i4_sgm", "Gate27ah") : nil;
                            id<MTLComputePipelineState> p_f16s = (hw_sgm_ah && lib_ah != nil) ? scar_metal_make_pso_common(dev_ah, lib_ah, "k_qw4_raw_f16_gemm_sgm", "Gate27ah") : nil;

                            if (q_ah != nil && p_pt != nil && p_bg != nil && p_rg != nil &&
                                (!hw_sgm_ah || (p_i4s != nil && p_f16s != nil))) {
                                MTLResourceOptions shr = MTLResourceStorageModeShared;
                                id<MTLBuffer> b_dum = [dev_ah newBufferWithLength:4096u options:shr];
                                memset([b_dum contents], 0, 4096u);
                                scar_ensure_global_luts();
                                id<MTLBuffer> b_e8  = [dev_ah newBufferWithBytes:scar_get_canonical_e8_lut()    length:256u * 8u * sizeof(float) options:shr];
                                id<MTLBuffer> b_d4  = [dev_ah newBufferWithBytes:scar_sci_get_default_d4_lut()  length:256u * 4u * sizeof(float) options:shr];
                                id<MTLBuffer> b_s64 = [dev_ah newBufferWithBytes:scar_sci_get_default_signs64() length:64u * sizeof(float)       options:shr];

                                auto verify_sgm_out = [](const float* pr, const float* ps,
                                                         uint32_t B_cur, uint32_t R_cur, uint32_t YS_cur,
                                                         bool check_row1_zero) -> bool {
                                    for (uint32_t b = 0u; b < B_cur; ++b) {
                                        double sum_r2 = 0.0, max_d = 0.0;
                                        for (uint32_t r = 0u; r < R_cur; ++r) {
                                            float a = pr[(size_t)b * YS_cur + r], d = ps[(size_t)b * YS_cur + r];
                                            if (!isfinite(a) || !isfinite(d)) return false;
                                            double da = (double)a, dd = fabs((double)a - (double)d);
                                            sum_r2 += da * da;
                                            if (dd > max_d) max_d = dd;
                                        }
                                        double rms = sqrt(sum_r2 / (double)R_cur);
                                        if (rms == 0.0) {
                                            if (max_d != 0.0) return false;
                                        } else if (rms < 1e-6) {
                                            if (max_d > 1e-3 * rms + 2.0 * (double)FLT_TRUE_MIN) return false;
                                        } else {
                                            double c_tok = scar_test_cos_strict_f64(pr + (size_t)b * YS_cur, ps + (size_t)b * YS_cur, R_cur);
                                            if (!(c_tok > 0.9999) || max_d > 1.5e-2 * rms) return false;
                                        }
                                        if (check_row1_zero && ps[(size_t)b * YS_cur + 1u] != 0.0f) return false;
                                        for (uint32_t r = R_cur; r < YS_cur; ++r) {
                                            if (ps[(size_t)b * YS_cur + r] != 0.0f) return false;
                                        }
                                    }
                                    return true;
                                };

                                /* ah1: 64x64 i4_sgm across B={17, 32, 33, 65}, rows=130 (wr1 & 3rd tile tail + gx=1 grid-stride),
                                 * COL_SPIKE_FP16 (incl. all-zero INT4 row 49 + nonzero spike), lo+hi per-cell Holder traps,
                                 * cross-tile span>8 (row 48 c=65), AND isolated wr1 row>=32 0x0001u / 0x7800u / 0x7E00u scales! */
                                int ah1_fail = 0, ah2_fail = 0;
                                {
                                    const uint32_t Rah = 130u, Cah = 128u, YSah = 136u;
                                    std::vector<float> wah(Rah * Cah, 0.0f);
                                    for (uint32_t r = 0u; r < Rah; ++r) {
                                        for (uint32_t c = 0u; c < Cah; ++c) {
                                            float v = 0.09f * sinf((float)(((size_t)r * 131u + c * 17u) % 257u)) +
                                                      0.04f * cosf((float)(((size_t)r * 53u + c * 29u) % 193u));
                                            if (c == 7u || c == 71u) v *= 8.0f;
                                            wah[(size_t)r * Cah + c] = v;
                                        }
                                    }
                                    /* Row 0 (wr0) & Row 47 (wr1): sparse [0, 1.0, 0..] for same-tile per-cell Holder traps;
                                     * Row 48 (wr1): sparse w[65]=1.0 (Block 1) for cross-tile span>8 base_cold_{lo,hi} traps;
                                     * Row 49 (wr1): all-zero INT4 + active COL_SPIKE_FP16 at c=7 (tests s_row_max_w==0 + spike!). */
                                    for (uint32_t c = 0u; c < Cah; ++c) {
                                        wah[0u * Cah + c]  = (c == 1u) ? 1.0f : 0.0f;
                                        wah[47u * Cah + c] = (c == 1u) ? 1.0f : 0.0f;
                                        wah[48u * Cah + c] = (c == 65u) ? 1.0f : 0.0f;
                                        wah[49u * Cah + c] = (c == 7u) ? 12.0f : 0.0f;
                                    }
                                    ScarSci2DExtConfig ec_ah;
                                    scar_sci2d_default_ext_config(&ec_ah, SCAR_SCI2D_CODEC_INT4_BLK64);
                                    ec_ah.use_fp16_scales = 1u; ec_ah.num_col_spikes = 2u;
                                    size_t need_ah = scar_sci2d_encode_extended_to_buf(wah.data(), Rah, Cah, &ec_ah, nullptr, 0u);
                                    std::vector<uint8_t> bl_ah(need_ah);
                                    bool ah1_ok = (need_ah > 0u &&
                                        scar_sci2d_encode_extended_to_buf(wah.data(), Rah, Cah, &ec_ah, bl_ah.data(), bl_ah.size()) == need_ah);
                                    ScarBlockViewV6 bv_ah;
                                    if (ah1_ok) ah1_ok = (scar_block_view_v6_bind(bl_ah.data(), bl_ah.size(), 0, &bv_ah) == 0);

                                    if (ah1_ok) {
                                        ScarGpuBlockGemvParams gp_ah = {};
                                        gp_ah.rows = Rah; gp_ah.cols = Cah;
                                        gp_ah.blocks_per_row = bv_ah.blocks_per_row;
                                        gp_ah.codec_mode = bv_ah.hdr.codec_mode; gp_ah.subflags2d = bv_ah.subflags2d;
                                        gp_ah.fwht_width = bv_ah.fwht_width; gp_ah.num_col_spikes = ec_ah.num_col_spikes;
                                        gp_ah.scar_rank = 0u;
                                        gp_ah.deq_offset    = (uint32_t)(bv_ah.row_m_f16 - bl_ah.data());
                                        gp_ah.scales_offset = (uint32_t)(bv_ah.block_scales - bl_ah.data());
                                        gp_ah.codes_offset  = (uint32_t)(bv_ah.codes_u8 - bl_ah.data());
                                        gp_ah.spikes_offset = (uint32_t)(bv_ah.col_spike_ids - bl_ah.data());
                                        uint32_t pcols = gp_ah.blocks_per_row << 6;
                                        uint32_t tw = scar_core_qw4_gemv_tile_w(gp_ah.subflags2d, gp_ah.fwht_width);
                                        uint32_t nt = pcols / tw;

                                        auto run_ah1 = [&](const std::vector<uint8_t>& blob, uint32_t B_cur,
                                                           bool force_gx1, bool check_row47, int iso_sub_row) -> bool {
                                            std::vector<float> x_in((size_t)B_cur * Cah, 0.0f);
                                            for (size_t i = 0u; i < x_in.size(); ++i) {
                                                x_in[i] = 0.35f * cosf((float)((i * 19u + 7u) % 241u));
                                            }
                                            auto set_pair = [&](uint32_t tb, uint32_t c1, float v0, float v1) {
                                                if (tb >= B_cur) return;
                                                for (uint32_t c = 0u; c < Cah; ++c) x_in[(size_t)tb * Cah + c] = 0.0f;
                                                x_in[(size_t)tb * Cah + 0u] = v0;
                                                x_in[(size_t)tb * Cah + c1] = v1;
                                                /* Keep c=7 active on trap tokens so Row 49 (s_row_max_w==0 + COL_SPIKE) is nonzero! */
                                                if (c1 == 1u) x_in[(size_t)tb * Cah + 7u] = v0 * 0.25f;
                                            };
                                            /* Same-tile Holder traps (c=1, Rows 0 & 47) + cross-tile span>8 traps (c=65, Row 48) in lo & hi! */
                                            set_pair(0u,  1u,  1.0f, 1.0e-10f);
                                            set_pair(1u,  1u,  1.0f, 2.682209e-7f);
                                            set_pair(2u,  65u, 1.0e30f, 1.0e-16f); /* cross-tile span>8 lo */
                                            set_pair(3u,  1u,  ldexpf(1.0f, -10), 260.5f * ldexpf(1.0f, -33));
                                            set_pair(32u, 65u, 1.0e20f, 1.0e-20f); /* cross-tile span>8 hi */
                                            set_pair(33u, 1u,  ldexpf(1.0f, -10), 260.5f * ldexpf(1.0f, -33));
                                            set_pair(63u, 1u,  1.0f, 2.682209e-7f);
                                            set_pair(64u, 1u,  1.0f, 1.0e-10f);

                                            id<MTLBuffer> b_bl = [dev_ah newBufferWithBytes:blob.data() length:blob.size() options:shr];
                                            id<MTLBuffer> b_x  = [dev_ah newBufferWithBytes:x_in.data() length:x_in.size() * 4u options:shr];
                                            id<MTLBuffer> b_xm = [dev_ah newBufferWithLength:(size_t)B_cur * pcols * 4u options:shr];
                                            id<MTLBuffer> b_xe = [dev_ah newBufferWithLength:(size_t)B_cur * pcols * 4u options:shr];
                                            id<MTLBuffer> b_xr = [dev_ah newBufferWithLength:(size_t)B_cur * pcols * 4u options:shr];
                                            id<MTLBuffer> b_te = [dev_ah newBufferWithLength:(size_t)B_cur * nt * 4u options:shr];
                                            id<MTLBuffer> b_yr = [dev_ah newBufferWithLength:(size_t)B_cur * YSah * 4u options:shr];
                                            id<MTLBuffer> b_ys = [dev_ah newBufferWithLength:(size_t)B_cur * YSah * 4u options:shr];
                                            memset([b_yr contents], 0, (size_t)B_cur * YSah * 4u);
                                            memset([b_ys contents], 0, (size_t)B_cur * YSah * 4u);

                                            id<MTLCommandBuffer> cb = [q_ah commandBuffer];
                                            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                                            ScarGpuQw4ElemParams ep = {};
                                            ep.dim = pcols; ep.group_dim = nt; ep.mode = 0u; ep.aux0 = B_cur; ep.aux1 = Cah;
                                            [enc setComputePipelineState:p_pt];
                                            [enc setBytes:&gp_ah length:sizeof(gp_ah) atIndex:0];
                                            [enc setBuffer:b_bl offset:0 atIndex:1];
                                            [enc setBuffer:b_dum offset:0 atIndex:2];
                                            [enc setBuffer:b_dum offset:0 atIndex:3];
                                            [enc setBuffer:b_x offset:0 atIndex:4];
                                            [enc setBuffer:b_s64 offset:0 atIndex:5];
                                            [enc setBuffer:b_xm offset:0 atIndex:6];
                                            [enc setBuffer:b_xe offset:0 atIndex:7];
                                            [enc setBuffer:b_xr offset:0 atIndex:8];
                                            [enc setBuffer:b_te offset:0 atIndex:9];
                                            [enc setBytes:&ep length:sizeof(ep) atIndex:10];
                                            [enc setBuffer:b_dum offset:0 atIndex:11];
                                            [enc setBuffer:b_dum offset:0 atIndex:12];
                                            [enc setBuffer:b_dum offset:0 atIndex:14];
                                            [enc setBuffer:b_dum offset:0 atIndex:15];
                                            [enc setBuffer:b_dum offset:0 atIndex:16];
                                            [enc dispatchThreadgroups:MTLSizeMake(nt, B_cur, 1) threadsPerThreadgroup:MTLSizeMake(256u, 1, 1)];

                                            ep.aux1 = YSah;
                                            auto enc_i4 = [&](id<MTLComputePipelineState> pso, uint32_t rpt, uint32_t tm,
                                                              bool one_gx, id<MTLBuffer> yb) {
                                                [enc setComputePipelineState:pso];
                                                [enc setBytes:&gp_ah length:sizeof(gp_ah) atIndex:0];
                                                [enc setBuffer:b_bl offset:0 atIndex:1];
                                                [enc setBuffer:b_dum offset:0 atIndex:2];
                                                [enc setBuffer:b_dum offset:0 atIndex:3];
                                                [enc setBuffer:b_xm offset:0 atIndex:4];
                                                [enc setBuffer:b_xe offset:0 atIndex:5];
                                                [enc setBuffer:b_xr offset:0 atIndex:6];
                                                [enc setBuffer:b_te offset:0 atIndex:7];
                                                [enc setBuffer:b_dum offset:0 atIndex:8];
                                                [enc setBuffer:b_dum offset:0 atIndex:9];
                                                [enc setBuffer:b_e8 offset:0 atIndex:10];
                                                [enc setBuffer:b_d4 offset:0 atIndex:11];
                                                [enc setBuffer:yb offset:0 atIndex:12];
                                                [enc setBytes:&ep length:sizeof(ep) atIndex:13];
                                                [enc setBuffer:b_dum offset:0 atIndex:14];
                                                [enc setBuffer:b_dum offset:0 atIndex:15];
                                                [enc setBuffer:b_dum offset:0 atIndex:16];
                                                [enc setBuffer:b_dum offset:0 atIndex:17];
                                                [enc setBuffer:b_dum offset:0 atIndex:18];
                                                uint32_t gx = one_gx ? 1u : ((Rah + rpt - 1u) / rpt);
                                                [enc dispatchThreadgroups:MTLSizeMake(gx, (B_cur + tm - 1u) / tm, 1)
                                                    threadsPerThreadgroup:MTLSizeMake(128u, 1, 1)];
                                            };
                                            enc_i4(p_bg, SCAR_QW4_GEMM_ROWS_PER_TG, SCAR_QW4_GEMM_TM, false, b_yr);
                                            enc_i4(hw_sgm_ah ? p_i4s : p_bg,
                                                   hw_sgm_ah ? SCAR_QW4_SGM_ROWS_PER_TG : SCAR_QW4_GEMM_ROWS_PER_TG,
                                                   hw_sgm_ah ? SCAR_QW4_SGM_TM : SCAR_QW4_GEMM_TM, force_gx1, b_ys);
                                            [enc endEncoding];
                                            if (scar_metal_commit_and_wait_common(cb, -1) != 0) return false;

                                            const float* pr = (const float*)[b_yr contents];
                                            const float* ps = (const float*)[b_ys contents];
                                            if (!verify_sgm_out(pr, ps, B_cur, Rah, YSah, false)) { ah1_fail = 100 + (int)B_cur; return false; }

                                            /* Direct per-cell assertions (never swamped by dense-row rms!):
                                             * - Same-tile Holder traps on Row 0 (wr0) & Row 47 (wr1) across lo & hi tokens
                                             * - Cross-tile span>8 traps on Row 48 (c=65) at tb=2 (lo) & tb=32 (hi)
                                             * - All-zero INT4 + active COL_SPIKE on Row 49 at same-tile trap tokens
                                             * - Isolated wr1 subnormal scale row when iso_sub_row >= 0 */
                                            auto chk_cell = [&](uint32_t tb, uint32_t r, float rel_tol) -> bool {
                                                if (tb >= B_cur) return true;
                                                float a = pr[(size_t)tb * YSah + r], d = ps[(size_t)tb * YSah + r];
                                                bool ok = (isfinite(a) && isfinite(d) && fabsf(a) > 1e-22f && fabsf(d - a) <= rel_tol * fabsf(a));
                                                if (!ok) fprintf(stderr, "    [ah1 cell fail] B=%u tb=%u r=%u ref=%.6e sgm=%.6e\n", B_cur, tb, r, a, d);
                                                return ok;
                                            };
                                            const uint32_t same_toks[6] = { 0u, 1u, 3u, 33u, 63u, 64u };
                                            for (int ti = 0; ti < 6; ++ti) {
                                                /* tb=3,33 have Ruiz col_scale shifting 260.5 so FP16 error can be ~2.4e-4 < 5e-4 Holder tol */
                                                float tol_t = (same_toks[ti] == 3u || same_toks[ti] == 33u) ? 1e-3f : 1e-4f;
                                                if (!chk_cell(same_toks[ti], 0u, tol_t)) { ah1_fail = 200 + ti; return false; }
                                                if (check_row47 && !chk_cell(same_toks[ti], 47u, tol_t)) { ah1_fail = 300 + ti; return false; }
                                                if (!chk_cell(same_toks[ti], 49u, 1e-4f)) { ah1_fail = 400 + ti; return false; }
                                            }
                                            if (!chk_cell(2u, 48u, 1e-4f) || !chk_cell(32u, 48u, 1e-4f)) { ah1_fail = 500; return false; }
                                            if (iso_sub_row >= 0 && B_cur > 10u) {
                                                if (!chk_cell(10u, (uint32_t)iso_sub_row, 1e-4f)) { ah1_fail = 600; return false; }
                                            }
                                            return true;
                                        };

                                        const uint32_t b_cases[4] = { 17u, 32u, 33u, 65u };
                                        for (int bi = 0; bi < 4 && ah1_ok; ++bi) {
                                            ah1_ok = run_ah1(bl_ah, b_cases[bi], false, true, -1);
                                        }
                                        /* Forced gx=1 grid-stride row0 loop across 3 x 64-row tiles (rows=130, B=65) */
                                        if (ah1_ok) ah1_ok = run_ah1(bl_ah, 65u, true, true, -1);
                                        /* Isolated 0x0001u subnormal FP16 scale ALONE in wr1 half (Row 45 >= 32) */
                                        if (ah1_ok) {
                                            std::vector<uint8_t> bl_sub = bl_ah;
                                            uint16_t sc_sub = 0x0001u;
                                            size_t off_s = (size_t)gp_ah.scales_offset + (size_t)(45u * gp_ah.blocks_per_row) * 2u;
                                            memcpy(bl_sub.data() + off_s, &sc_sub, 2u);
                                            ah1_ok = run_ah1(bl_sub, 65u, false, true, 45);
                                        }
                                        /* Huge 0x7800u & NaN 0x7E00u FP16 scales in wr1 half (Rows 46, 47 >= 32) */
                                        if (ah1_ok) {
                                            std::vector<uint8_t> bl_adv = bl_ah;
                                            const uint16_t adv_s[2] = { 0x7800u, 0x7E00u };
                                            for (uint32_t k = 0u; k < 2u; ++k) {
                                                size_t off_s = (size_t)gp_ah.scales_offset + (size_t)((46u + k) * gp_ah.blocks_per_row) * 2u;
                                                memcpy(bl_adv.data() + off_s, &adv_s[k], 2u);
                                            }
                                            ah1_ok = run_ah1(bl_adv, 65u, false, false, -1);
                                        }
                                    }
                                    ok_ah1 = ah1_ok;
                                }

                                /* ah2: 32x32 K_STEP=64 raw_f16_sgm across vec4 (cols=132, 256x128 HC-shaped + gx=1 grid-stride)
                                 * & scalar (odd cols=5, 67 and ep.aux0&2==0) + all-zero row + isolated subnorm row +
                                 * Challenger [2^-10, 260.5*2^-33] + AGX-DAZ [2^-101, 2^-127] traps with direct per-cell checks! */
                                {
                                    bool ah2_ok = true;
                                    struct Ah2Case { uint32_t R, C, B, vec4, force_gx1; };
                                    const Ah2Case cases[6] = {
                                        { 66u,  132u, 37u, 1u, 0u }, /* vec4, cols>64 non-mult-64, multi-tile rows & B */
                                        { 66u,  132u, 37u, 1u, 1u }, /* vec4, forced gx=1 grid-stride across 3 x 32-row tiles */
                                        { 256u, 128u, 32u, 1u, 0u }, /* vec4, HC-shaped [256x128], mode=2 */
                                        { 35u,  67u,  33u, 0u, 0u }, /* scalar odd cols>64 + use_alpha */
                                        { 9u,   5u,   17u, 0u, 0u }, /* scalar tiny odd cols */
                                        { 35u,  128u, 33u, 0u, 0u }  /* scalar forced via aux0&2==0 despite cols%4==0 */
                                    };
                                    for (int ci = 0; ci < 6 && ah2_ok; ++ci) {
                                        const uint32_t Rf = cases[ci].R, Cf = cases[ci].C, Bf = cases[ci].B, YSf = Rf + 4u;
                                        std::vector<uint16_t> wf((size_t)Rf * Cf, 0u);
                                        for (size_t i = 0u; i < wf.size(); ++i) {
                                            wf[i] = scar_f32_to_f16_bits(0.14f * sinf((float)((i * 11u + 5u) % 251u)));
                                        }
                                        /* Row 0: sparse [0, 1.0, 0..]; Row 1: all-zero; Row 2: isolated subnorm 0x0001;
                                         * Row 3: AGX-DAZ trap [2^-12 (0x0C00), 8192.0 (0x7000), 0..] */
                                        for (uint32_t c = 0u; c < Cf; ++c) {
                                            wf[0u * Cf + c] = (c == 1u) ? 0x3C00u : 0x0000u;
                                            wf[1u * Cf + c] = 0x0000u;
                                            wf[2u * Cf + c] = (c == 0u) ? 0x0001u : 0x0000u;
                                            wf[3u * Cf + c] = (c == 0u) ? 0x0C00u : ((c == 1u) ? 0x7000u : 0x0000u);
                                        }
                                        std::vector<float> xf((size_t)Bf * Cf, 0.0f);
                                        for (size_t i = 0u; i < xf.size(); ++i) xf[i] = 0.3f * cosf((float)((i * 17u + 3u) % 223u));
                                        auto set_x2 = [&](uint32_t tb, float v0, float v1) {
                                            if (tb >= Bf) return;
                                            for (uint32_t c = 0u; c < Cf; ++c) xf[(size_t)tb * Cf + c] = 0.0f;
                                            xf[(size_t)tb * Cf + 0u] = v0;
                                            if (Cf > 1u) xf[(size_t)tb * Cf + 1u] = v1;
                                        };
                                        /* Token 0: Challenger [2^-10, 260.5*2^-33]; Token 1..4: Holder/underflow/subnorm;
                                         * Token 5: NaN/Inf; Token 6: +-0.0; Token 7: AGX-DAZ [2^-101, 2^-127] (tmax=-100 + subnorm!) */
                                        set_x2(0u, ldexpf(1.0f, -10), 260.5f * ldexpf(1.0f, -33));
                                        set_x2(1u, 1.0f, 1.0e-10f);
                                        set_x2(2u, 1.0e30f, 1.0e-16f);
                                        set_x2(3u, 1.0e20f, 1.0e-20f);
                                        set_x2(4u, 1.0e-42f, 1.0e-42f);
                                        set_x2(5u, NAN, INFINITY);
                                        set_x2(6u, 0.0f, -0.0f);
                                        set_x2(7u, ldexpf(1.0f, -101), ldexpf(1.0f, -127));

                                        id<MTLBuffer> b_wf = [dev_ah newBufferWithBytes:wf.data() length:wf.size() * 2u options:shr];
                                        id<MTLBuffer> b_xf = [dev_ah newBufferWithBytes:xf.data() length:xf.size() * 4u options:shr];
                                        id<MTLBuffer> b_yr = [dev_ah newBufferWithLength:(size_t)Bf * YSf * 4u options:shr];
                                        id<MTLBuffer> b_ys = [dev_ah newBufferWithLength:(size_t)Bf * YSf * 4u options:shr];
                                        memset([b_yr contents], 0, (size_t)Bf * YSf * 4u);
                                        memset([b_ys contents], 0, (size_t)Bf * YSf * 4u);

                                        ScarGpuQw4ElemParams epf = {};
                                        epf.dim = Rf; epf.group_dim = Cf; epf.num_groups = Bf;
                                        epf.mode = (ci == 2) ? 2u : 0u;
                                        epf.aux0 = ((ci == 3) ? 1u : 0u) | (cases[ci].vec4 ? 2u : 0u);
                                        epf.aux1 = YSf; epf.alpha = (ci == 3) ? 1.75f : 1.0f;

                                        id<MTLCommandBuffer> cb = [q_ah commandBuffer];
                                        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                                        [enc setComputePipelineState:p_rg];
                                        [enc setBuffer:b_wf offset:0 atIndex:0];
                                        [enc setBuffer:b_xf offset:0 atIndex:1];
                                        [enc setBuffer:b_yr offset:0 atIndex:2];
                                        [enc setBytes:&epf length:sizeof(epf) atIndex:3];
                                        [enc dispatchThreadgroups:MTLSizeMake((Rf + SCAR_QW4_GEMM_ROWS_PER_TG - 1u) / SCAR_QW4_GEMM_ROWS_PER_TG,
                                                                              (Bf + SCAR_QW4_RAW_GEMM_TM - 1u) / SCAR_QW4_RAW_GEMM_TM, 1)
                                            threadsPerThreadgroup:MTLSizeMake(128u, 1, 1)];

                                        [enc setComputePipelineState:(hw_sgm_ah ? p_f16s : p_rg)];
                                        [enc setBuffer:b_wf offset:0 atIndex:0];
                                        [enc setBuffer:b_xf offset:0 atIndex:1];
                                        [enc setBuffer:b_ys offset:0 atIndex:2];
                                        [enc setBytes:&epf length:sizeof(epf) atIndex:3];
                                        uint32_t rpt_f = hw_sgm_ah ? (uint32_t)SCAR_QW4_SGM_RAW_ROWS_PER_TG : (uint32_t)SCAR_QW4_GEMM_ROWS_PER_TG;
                                        uint32_t tm_f  = hw_sgm_ah ? (uint32_t)SCAR_QW4_SGM_RAW_TM : (uint32_t)SCAR_QW4_RAW_GEMM_TM;
                                        uint32_t gx_f  = cases[ci].force_gx1 ? 1u : ((Rf + rpt_f - 1u) / rpt_f);
                                        [enc dispatchThreadgroups:MTLSizeMake(gx_f, (Bf + tm_f - 1u) / tm_f, 1)
                                            threadsPerThreadgroup:MTLSizeMake(128u, 1, 1)];
                                        [enc endEncoding];
                                        if (scar_metal_commit_and_wait_common(cb, -1) != 0) { ah2_ok = false; break; }

                                        const float* pr = (const float*)[b_yr contents];
                                        const float* ps = (const float*)[b_ys contents];
                                        if (!verify_sgm_out(pr, ps, Bf, Rf, YSf, (epf.mode == 0u))) { ah2_fail = 100 + ci; ah2_ok = false; break; }

                                        /* Direct per-cell assertions (never swamped by dense-row rms!):
                                         * - Row 0 on Tokens 0..3 (Challenger, [1,1e-10], [1e30,1e-16], [1e20,1e-20]) & Token 4 (1e-42)
                                         * - Row 2 (isolated FP16 subnorm 0x0001u) on normal Token 8
                                         * - Row 3 on Token 7 (AGX-DAZ [2^-101, 2^-127] vs [2^-12, 8192]: exact 1.5*2^-113!) */
                                        if (epf.mode == 0u) {
                                            for (uint32_t tb = 0u; tb <= 3u && ah2_ok; ++tb) {
                                                float a = pr[(size_t)tb * YSf + 0u], d = ps[(size_t)tb * YSf + 0u];
                                                if (!(fabsf(a) > 1e-22f && fabsf(d - a) <= 1e-4f * fabsf(a))) {
                                                    fprintf(stderr, "    [ah2 cell fail] ci=%d tb=%u r=0 ref=%.6e sgm=%.6e\n", ci, tb, a, d);
                                                    ah2_fail = 200 + ci * 10 + (int)tb; ah2_ok = false;
                                                }
                                            }
                                            if (ah2_ok) {
                                                float a4 = pr[4u * YSf + 0u], d4 = ps[4u * YSf + 0u];
                                                if (!(a4 > 0.0f && fabsf(d4 - a4) <= 1e-4f * fabsf(a4) + 2.0f * FLT_TRUE_MIN)) {
                                                    fprintf(stderr, "    [ah2 cell fail] ci=%d tb=4 r=0 ref=%.6e sgm=%.6e\n", ci, a4, d4);
                                                    ah2_fail = 300 + ci; ah2_ok = false;
                                                }
                                                float a2 = pr[8u * YSf + 2u], d2 = ps[8u * YSf + 2u];
                                                if (!(fabsf(a2) > 1e-12f && fabsf(d2 - a2) <= 1e-3f * fabsf(a2))) {
                                                    fprintf(stderr, "    [ah2 cell fail] ci=%d tb=8 r=2 ref=%.6e sgm=%.6e\n", ci, a2, d2);
                                                    ah2_fail = 400 + ci; ah2_ok = false;
                                                }
                                                float a7 = pr[7u * YSf + 3u], d7 = ps[7u * YSf + 3u];
                                                if (!(fabsf(a7) > 1e-36f && fabsf(d7 - a7) <= 1e-4f * fabsf(a7))) {
                                                    fprintf(stderr, "    [ah2 cell fail] ci=%d tb=7 r=3 ref=%.6e sgm=%.6e\n", ci, a7, d7);
                                                    ah2_fail = 500 + ci; ah2_ok = false;
                                                }
                                            }
                                        }
                                    }
                                    ok_ah2 = ah2_ok;
                                }
                                if (!(ok_ah1 && ok_ah2)) {
                                    fprintf(stderr, "  [Gate 27ah fail codes] ah1_fail=%d ah2_fail=%d\n", ah1_fail, ah2_fail);
                                }
                            }
                            wave2j2_ok = (ok_ah1 && ok_ah2);
                            if (!wave2j2_ok) {
                                fprintf(stderr, "  [Gate 27ah Wave 2J-2 Metal detail] ah1=%d ah2=%d\n",
                                        ok_ah1?1:0, ok_ah2?1:0);
                            }
                        }

                        /* Gate 27ai (Wave 2J-3): Small-Batch SGM (B=4..7) + Zero-SCache-Clone GPU-Shadow Speculative Verify
                         * (full accept, partial accept rollback, zero-draft accept, evicting steady-state, ineligible fallbacks, E2E drafter) */
                        bool wave2j3_ok = false;
                        {
                            bool ok_ai1 = true, ok_ai2 = false, ok_ai3 = false, ok_ai4 = false;

                            /* ai1: Prefill B=4..7 (SCAR_QW4_SGM_MIN_BATCH=4u) vs sequential step_token_ex parity */
                            {
                                ScarQw4EngineConfig cai1 = {};
                                scar_qw4_default_engine_config(&cai1);
                                cai1.verify_crc = 0; cai1.ring_len = 32u; cai1.biorth_slots = 16u; cai1.sink_len = 2u;
                                ScarQw4MetalEngine *ms1 = nullptr, *mp1 = nullptr;
                                if (scar_qw4_metal_open(f_mod.path, f_eng.path, f_bpe.path, nullptr, &cai1, &ms1) == 0 &&
                                    scar_qw4_metal_open(f_mod.path, f_eng.path, f_bpe.path, nullptr, &cai1, &mp1) == 0 &&
                                    ms1 && mp1) {
                                    ScarQw4ModelInfo ii1 = {};
                                    scar_qw4_metal_get_info(ms1, &ii1);
                                    const uint32_t Vi = ii1.vocab_size;
                                    for (uint32_t B_t = 4u; B_t <= 7u && ok_ai1; ++B_t) {
                                        scar_qw4_metal_reset_state(ms1);
                                        scar_qw4_metal_reset_state(mp1);
                                        uint32_t bt[7];
                                        for (uint32_t j = 0u; j < B_t; ++j) bt[j] = (j * 11u + B_t) % Vi;
                                        std::vector<float> ls(Vi, 0.0f), lp(Vi, 0.0f);
                                        ScarQw4StepMetrics m_s = {}, m_p = {};
                                        if (scar_qw4_metal_prefill_tokens(mp1, bt, B_t, 0u, lp.data(), &m_p) != 0 || m_p.delta_bytes != 0) {
                                            ok_ai1 = false; break;
                                        }
                                        for (uint32_t j = 0u; j < B_t; ++j) {
                                            uint32_t fl = (j + 1u == B_t) ? 0u : SCAR_QW4_STEP_SKIP_READOUT;
                                            if (scar_qw4_metal_step_token_ex(ms1, bt[j], fl, (fl == 0u) ? ls.data() : nullptr, &m_s) != 0) {
                                                ok_ai1 = false; break;
                                            }
                                        }
                                        if (ok_ai1) {
                                            double cs = scar_test_cos_strict_f64(ls.data(), lp.data(), Vi);
                                            if (!(cs > 0.9999)) ok_ai1 = false;
                                        }
                                    }
                                } else {
                                    ok_ai1 = false;
                                }
                                if (ms1) scar_qw4_metal_close(ms1);
                                if (mp1) scar_qw4_metal_close(mp1);
                            }

                            /* ai2: Pre-eviction (rval + B <= b_cap) full-accept (9/9), partial-accept (4/9), zero-draft (1/5)
                             * with anti_loop_pen + reactive_anti_loop + auto_cap_gain + PLE + DeltaNet + SCache */
                            if (ok_ai1) {
                                ScarQw4EngineConfig cai2 = {};
                                scar_qw4_default_engine_config(&cai2);
                                cai2.verify_crc = 0; cai2.ring_len = 32u; cai2.biorth_slots = 16u; cai2.sink_len = 2u;
                                cai2.anti_loop_pen = 0.25f; cai2.reactive_anti_loop = 1; cai2.auto_cap_gain = 1.0f;
                                ScarQw4MetalEngine *m_seq = nullptr, *m_sp = nullptr;
                                if (scar_qw4_metal_open(f_mod.path, f_eng.path, f_bpe.path, nullptr, &cai2, &m_seq) == 0 &&
                                    scar_qw4_metal_open(f_mod.path, f_eng.path, f_bpe.path, nullptr, &cai2, &m_sp) == 0 &&
                                    m_seq && m_sp) {
                                    ScarQw4ModelInfo ii2 = {};
                                    scar_qw4_metal_get_info(m_seq, &ii2);
                                    const uint32_t Vi = ii2.vocab_size;
                                    uint32_t gt_t[SCAR_QW4_SPEC_MAX_BATCH];
                                    ScarQw4StepMetrics gt_m[SCAR_QW4_SPEC_MAX_BATCH];
                                    gt_t[0] = 5u % Vi;
                                    bool a2 = true;
                                    for (uint32_t i = 0u; i < SCAR_QW4_SPEC_MAX_BATCH && a2; ++i) {
                                        if (scar_qw4_metal_step_token_ex(m_seq, gt_t[i], 0u, nullptr, &gt_m[i]) != 0) a2 = false;
                                        else if (i + 1u < SCAR_QW4_SPEC_MAX_BATCH) gt_t[i + 1u] = gt_m[i].chosen_token;
                                    }
                                    /* Case A: Full accept (n_acc == 9) + post-state follow-up logit cosine > 0.9999 */
                                    ScarQw4StepMetrics sp_m[SCAR_QW4_SPEC_MAX_BATCH];
                                    uint32_t n_acc = 0u;
                                    if (a2) {
                                        if (scar_qw4_metal_spec_verify_tokens(m_sp, gt_t, SCAR_QW4_SPEC_MAX_BATCH, 0u, sp_m, &n_acc) != 0 ||
                                            n_acc != SCAR_QW4_SPEC_MAX_BATCH) {
                                            a2 = false;
                                        }
                                        for (uint32_t i = 0u; a2 && i < n_acc; ++i) {
                                            if (sp_m[i].chosen_token != gt_m[i].chosen_token || sp_m[i].delta_bytes != 0 ||
                                                sp_m[i].step_idx != (uint64_t)i) a2 = false;
                                        }
                                        if (a2) {
                                            std::vector<float> l1(Vi, 0.0f), l2(Vi, 0.0f);
                                            ScarQw4StepMetrics f1 = {}, f2 = {};
                                            uint32_t next_t = gt_m[SCAR_QW4_SPEC_MAX_BATCH - 1u].chosen_token;
                                            if (scar_qw4_metal_step_token_ex(m_seq, next_t, 0u, l1.data(), &f1) != 0 ||
                                                scar_qw4_metal_step_token_ex(m_sp,  next_t, 0u, l2.data(), &f2) != 0 ||
                                                f2.delta_bytes != 0 || !(scar_test_cos_strict_f64(l1.data(), l2.data(), Vi) > 0.9999)) {
                                                a2 = false;
                                            }
                                        }
                                    }
                                    /* Case B: Partial accept (tamper index 4 -> n_acc == 4) + DeltaNet/PLE/SCache rollback parity */
                                    if (a2) {
                                        scar_qw4_metal_reset_state(m_seq);
                                        scar_qw4_metal_reset_state(m_sp);
                                        for (uint32_t i = 0u; i < 4u && a2; ++i) {
                                            ScarQw4StepMetrics tmp = {};
                                            if (scar_qw4_metal_step_token_ex(m_seq, gt_t[i], 0u, nullptr, &tmp) != 0) a2 = false;
                                        }
                                        uint32_t bad4[SCAR_QW4_SPEC_MAX_BATCH];
                                        memcpy(bad4, gt_t, sizeof(bad4));
                                        bad4[4] = (bad4[4] + 1u) % Vi;
                                        if (a2 && (scar_qw4_metal_spec_verify_tokens(m_sp, bad4, SCAR_QW4_SPEC_MAX_BATCH, 0u, sp_m, &n_acc) != 0 ||
                                                   n_acc != 4u || sp_m[3].delta_bytes != 0)) {
                                            a2 = false;
                                        }
                                        if (a2) {
                                            std::vector<float> l1(Vi, 0.0f), l2(Vi, 0.0f);
                                            ScarQw4StepMetrics f1 = {}, f2 = {};
                                            uint32_t next_t = gt_m[3].chosen_token;
                                            if (scar_qw4_metal_step_token_ex(m_seq, next_t, 0u, l1.data(), &f1) != 0 ||
                                                scar_qw4_metal_step_token_ex(m_sp,  next_t, 0u, l2.data(), &f2) != 0 ||
                                                f2.delta_bytes != 0 || !(scar_test_cos_strict_f64(l1.data(), l2.data(), Vi) > 0.9999)) {
                                                a2 = false;
                                            }
                                        }
                                    }
                                    /* Case C: Zero-draft accept (tamper index 1 -> n_acc == 1) + full rollback parity */
                                    if (a2) {
                                        scar_qw4_metal_reset_state(m_seq);
                                        scar_qw4_metal_reset_state(m_sp);
                                        ScarQw4StepMetrics tmp = {};
                                        if (scar_qw4_metal_step_token_ex(m_seq, gt_t[0], 0u, nullptr, &tmp) != 0) a2 = false;
                                        uint32_t bad1[5];
                                        memcpy(bad1, gt_t, sizeof(bad1));
                                        bad1[1] = (bad1[1] + 1u) % Vi;
                                        if (a2 && (scar_qw4_metal_spec_verify_tokens(m_sp, bad1, 5u, 0u, sp_m, &n_acc) != 0 ||
                                                   n_acc != 1u || sp_m[0].delta_bytes != 0)) {
                                            a2 = false;
                                        }
                                        if (a2) {
                                            std::vector<float> l1(Vi, 0.0f), l2(Vi, 0.0f);
                                            ScarQw4StepMetrics f1 = {}, f2 = {};
                                            uint32_t next_t = gt_m[0].chosen_token;
                                            if (scar_qw4_metal_step_token_ex(m_seq, next_t, 0u, l1.data(), &f1) != 0 ||
                                                scar_qw4_metal_step_token_ex(m_sp,  next_t, 0u, l2.data(), &f2) != 0 ||
                                                f2.delta_bytes != 0 || !(scar_test_cos_strict_f64(l1.data(), l2.data(), Vi) > 0.9999)) {
                                                a2 = false;
                                            }
                                        }
                                    }
                                    ok_ai2 = a2;
                                }
                                if (m_seq) scar_qw4_metal_close(m_seq);
                                if (m_sp)  scar_qw4_metal_close(m_sp);
                            }

                            /* ai3: Evicting steady-state regime (rval == ring_len, ring_fp16+biorth_fp16+elastic) +
                             * ineligible graceful fallbacks (has_uscar, hier_prune, vacuum) + SKIP_READOUT fail-closed */
                            if (ok_ai2) {
                                ScarQw4EngineConfig cai3 = {};
                                scar_qw4_default_engine_config(&cai3);
                                cai3.verify_crc = 0; cai3.ring_len = 24u; cai3.biorth_slots = 16u; cai3.sink_len = 2u;
                                cai3.ring_fp16 = 1; cai3.biorth_fp16 = 1; cai3.ring_elastic = 1;
                                ScarQw4MetalEngine* m_ev = nullptr;
                                bool a3 = (scar_qw4_metal_open(f_mod.path, f_eng.path, f_bpe.path, nullptr, &cai3, &m_ev) == 0 && m_ev != nullptr);
                                if (a3) {
                                    ScarQw4ModelInfo ii3 = {};
                                    scar_qw4_metal_get_info(m_ev, &ii3);
                                    const uint32_t Vi = ii3.vocab_size;
                                    uint32_t pf[36];
                                    for (uint32_t i = 0u; i < 36u; ++i) pf[i] = (i * 13u + 1u) % Vi;
                                    ScarQw4StepMetrics pm = {};
                                    if (scar_qw4_metal_prefill_tokens(m_ev, pf, 36u, 0u, nullptr, &pm) != 0) a3 = false;
                                    uint32_t ev_in[5] = { pm.chosen_token, (pm.chosen_token + 3u) % Vi, 1u, 2u, 3u };
                                    ScarQw4StepMetrics sm[SCAR_QW4_SPEC_MAX_BATCH];
                                    uint32_t na = 0u;
                                    /* Fail-closed SKIP_READOUT rejection */
                                    if (a3 && scar_qw4_metal_spec_verify_tokens(m_ev, ev_in, 5u, SCAR_QW4_STEP_SKIP_READOUT, sm, &na) == 0) a3 = false;
                                    /* Live evicting speculative verify + SCARQW4S snapshot round-trip */
                                    if (a3 && (scar_qw4_metal_spec_verify_tokens(m_ev, ev_in, 5u, 0u, sm, &na) != 0 ||
                                               na < 1u || na > 5u || sm[na - 1u].delta_bytes != 0 ||
                                               sm[na - 1u].step_idx != (uint64_t)(36u + na - 1u))) {
                                        a3 = false;
                                    }
                                    if (a3) {
                                        size_t ssz = scar_qw4_metal_state_snapshot_bytes(m_ev);
                                        std::vector<uint8_t> sbuf(ssz);
                                        size_t swr = 0u;
                                        if (scar_qw4_metal_save_state_mem(m_ev, sbuf.data(), ssz, &swr) != 0 ||
                                            scar_qw4_metal_load_state_mem(m_ev, sbuf.data(), swr, 1) != 0) a3 = false;
                                    }
                                    /* Vacuum abstention (vacuum_kappa == 1.0f -> n_acc == 1 && is_vacuum == 1) */
                                    if (a3) {
                                        if (scar_qw4_metal_set_readout_params(m_ev, 1.0f, 1.0f, 0.0f) != 0 ||
                                            scar_qw4_metal_spec_verify_tokens(m_ev, ev_in, 4u, 0u, sm, &na) != 0 ||
                                            na != 1u || sm[0].is_vacuum != 1u || sm[0].chosen_token != SCAR_QW4_VACUUM_TOKEN_SENTINEL) {
                                            a3 = false;
                                        }
                                    }
                                }
                                if (m_ev) scar_qw4_metal_close(m_ev);
                                /* Ineligible fallback with has_uscar + hier_prune */
                                if (a3) {
                                    ScarQw4EngineConfig cai_fb = {};
                                    scar_qw4_default_engine_config(&cai_fb);
                                    cai_fb.verify_crc = 0; cai_fb.ring_len = 32u; cai_fb.biorth_slots = 16u; cai_fb.hier_prune = 1;
                                    ScarQw4MetalEngine* m_fb = nullptr;
                                    if (scar_qw4_metal_open(f_mod.path, f_eng.path, f_bpe.path, f_usc.path, &cai_fb, &m_fb) == 0 && m_fb) {
                                        uint32_t fb_in[3] = { 1u, 2u, 3u };
                                        ScarQw4StepMetrics fm[SCAR_QW4_SPEC_MAX_BATCH];
                                        uint32_t fna = 0u;
                                        if (scar_qw4_metal_spec_verify_tokens(m_fb, fb_in, 3u, 0u, fm, &fna) != 0 ||
                                            fna < 1u || fna > 3u || fm[fna - 1u].delta_bytes != 0) a3 = false;
                                        scar_qw4_metal_close(m_fb);
                                    } else {
                                        a3 = false;
                                    }
                                }
                                ok_ai3 = a3;
                            }

                            /* ai4: End-to-End ScarQw4TokenDrafter + scar_qw4_live_think_router_step_spec over Metal BackendOps */
                            if (ok_ai3) {
                                ScarQw4EngineConfig cai4 = {};
                                scar_qw4_default_engine_config(&cai4);
                                cai4.verify_crc = 0; cai4.ring_len = 32u; cai4.biorth_slots = 16u; cai4.sink_len = 2u;
                                ScarQw4MetalEngine *m_d1 = nullptr, *m_d2 = nullptr;
                                if (scar_qw4_metal_open(f_mod.path, f_eng.path, f_bpe.path, nullptr, &cai4, &m_d1) == 0 &&
                                    scar_qw4_metal_open(f_mod.path, f_eng.path, f_bpe.path, nullptr, &cai4, &m_d2) == 0 &&
                                    m_d1 && m_d2) {
                                    ScarQw4BackendOps ops1 = {}, ops2 = {};
                                    scar_qw4_backend_init_metal(m_d1, &ops1);
                                    scar_qw4_backend_init_metal(m_d2, &ops2);
                                    ScarQw4ModelInfo ii4 = {};
                                    scar_qw4_metal_get_info(m_d1, &ii4);
                                    ScarQw4RingBankRoles r4 = {};
                                    scar_qw4_ring_bank_roles(ii4.num_ring_banks, ii4.ring_banks, &r4);
                                    ScarQw4LiveThinkRouter rt1 = {}, rt2 = {};
                                    scar_qw4_live_think_router_init(&rt1, &r4, 0);
                                    scar_qw4_live_think_router_init(&rt2, &r4, 0);
                                    /* Generate 10 tokens sequentially on m_d1, seed drafter with exact 2-gram prefix + trajectory */
                                    uint32_t seq_out[10];
                                    ScarQw4StepMetrics m1 = {};
                                    uint32_t cur = 2u % ii4.vocab_size;
                                    bool a4 = true;
                                    for (uint32_t t = 0u; t < 10u && a4; ++t) {
                                        seq_out[t] = cur;
                                        if (t + 1u < 10u) {
                                            if (scar_qw4_live_think_router_step_token(&rt1, &ops1, cur, nullptr, 0u, &m1) != 0) a4 = false;
                                            else cur = m1.chosen_token;
                                        }
                                    }
                                    ScarQw4TokenDrafter* dr4 = scar_qw4_token_drafter_create();
                                    if (a4 && dr4 != nullptr) {
                                        uint32_t seed4[12];
                                        seed4[0] = 0u;
                                        memcpy(seed4 + 1, seq_out, 10u * sizeof(uint32_t));
                                        seed4[11] = 0u;
                                        scar_qw4_token_drafter_push_batch(dr4, seed4, 12u);
                                        uint32_t gen_out[10];
                                        uint32_t gcnt = 0u;
                                        uint32_t ctok = seq_out[0];
                                        ScarQw4SpecStats ss4 = {};
                                        ScarQw4StepMetrics lm2 = {};
                                        while (gcnt < 10u && a4) {
                                            gen_out[gcnt++] = ctok;
                                            scar_qw4_token_drafter_push(dr4, ctok);
                                            if (gcnt < 10u) {
                                                uint32_t st_t[SCAR_QW4_SPEC_MAX_BATCH];
                                                ScarQw4StepMetrics st_m[SCAR_QW4_SPEC_MAX_BATCH];
                                                uint32_t nst = 0u;
                                                if (scar_qw4_live_think_router_step_spec(
                                                        &rt2, &ops2, nullptr, dr4, 6u, 10u - gcnt,
                                                        ctok, nullptr, 0u, (gcnt > 1u) ? &lm2 : nullptr,
                                                        st_t, st_m, &nst, &ss4) != 0 || nst == 0u) {
                                                    a4 = false; break;
                                                }
                                                for (uint32_t si = 1u; si < nst && gcnt < 10u; ++si) {
                                                    gen_out[gcnt++] = st_t[si];
                                                    scar_qw4_token_drafter_push(dr4, st_t[si]);
                                                }
                                                lm2 = st_m[nst - 1u];
                                                ctok = lm2.chosen_token;
                                            }
                                        }
                                        if (a4 && ss4.spec_rounds >= 1ULL && ss4.accepted_drafts >= 2ULL &&
                                            memcmp(seq_out, gen_out, sizeof(seq_out)) == 0 && lm2.delta_bytes == 0) {
                                            ok_ai4 = true;
                                        }
                                    }
                                    scar_qw4_token_drafter_destroy(dr4);
                                }
                                if (m_d1) scar_qw4_metal_close(m_d1);
                                if (m_d2) scar_qw4_metal_close(m_d2);
                            }

                            wave2j3_ok = (ok_ai1 && ok_ai2 && ok_ai3 && ok_ai4);
                            if (!wave2j3_ok) {
                                fprintf(stderr, "  [Gate 27ai Wave 2J-3 Metal detail] ai1=%d ai2=%d ai3=%d ai4=%d\n",
                                        ok_ai1?1:0, ok_ai2?1:0, ok_ai3?1:0, ok_ai4?1:0);
                            }
                        }

                        ok_27c = (wipe_ok && vac_ok && al_ok && fhc_ok && r512_clr_ok && lru_ok && waveb_ok && wavec_ok && waveq_ok && wavet2_ok && wavel1_ok && wavea1_ok && waveb1_ok && waveb2_ok && waveb3_ok && waved1_ok && wave2d0_ok && wave2d2_ok && wave2d3_ok && wave2d4_ok && wave2e2_ok && wave2e3_ok && wave2f1_ok && wave2f2_ok && wave2f3_ok && wave2g1_ok && wave2h1_ok && wave2h2_ok && wave2i1_ok && wave2i2_ok && wave2i3_ok && wave2j1a_ok && wave2j1b_ok && wave2j2_ok && wave2j3_ok);
                        if (!ok_27c) {
                            fprintf(stderr, "  [Gate 27c detail] wipe=%d vac=%d al=%d fhc=%d r512=%d lru=%d waveb=%d wavec=%d waveq=%d wavet2=%d wavel1=%d wavea1=%d waveb1=%d waveb2=%d waveb3=%d waved1=%d wave2d0=%d wave2d2=%d wave2d3=%d wave2d4=%d wave2e2=%d wave2e3=%d wave2f1=%d wave2f2=%d wave2f3=%d wave2g1=%d wave2h1=%d wave2h2=%d wave2i1=%d wave2i2=%d wave2i3=%d wave2j1a=%d wave2j1b=%d wave2j2=%d wave2j3=%d\n",
                                    wipe_ok?1:0, vac_ok?1:0, al_ok?1:0, fhc_ok?1:0, r512_clr_ok?1:0,
                                    lru_ok?1:0, waveb_ok?1:0, wavec_ok?1:0, waveq_ok?1:0, wavet2_ok?1:0, wavel1_ok?1:0, wavea1_ok?1:0, waveb1_ok?1:0, waveb2_ok?1:0, waveb3_ok?1:0, waved1_ok?1:0, wave2d0_ok?1:0, wave2d2_ok?1:0, wave2d3_ok?1:0, wave2d4_ok?1:0, wave2e2_ok?1:0, wave2e3_ok?1:0, wave2f1_ok?1:0, wave2f2_ok?1:0, wave2f3_ok?1:0, wave2g1_ok?1:0, wave2h1_ok?1:0, wave2h2_ok?1:0, wave2i1_ok?1:0, wave2i2_ok?1:0, wave2i3_ok?1:0, wave2j1a_ok?1:0, wave2j1b_ok?1:0, wave2j2_ok?1:0, wave2j3_ok?1:0);
                        }
                    }
                    if (m27) scar_qw4_metal_close(m27);
                    if (c27) scar_qw4_cpu_close(c27);
                }
            }

            printf("[Gate 27] Marco 3 Qwen4-SCache Metal Zero-Copy (GEMV max_rel=%.2e | E2E min_cos=%.6f wins=%zu | GDPR+Vac): ok=(%d,%d,%d)\n",
                   max_rel_27a, min_cos_27b, win_cnt_27b, ok_27a ? 1 : 0, ok_27b ? 1 : 0, ok_27c ? 1 : 0);
            if (!(ok_27a && ok_27b && ok_27c)) {
                fprintf(stderr, "FAIL: Gate 27 Marco 3 Qwen4-SCache Metal Zero-Copy verification failed!\n");
                scar_metal_engine_free(m_eng); scar_cpu_engine_free(c_eng);
                unlink(sfield_path); unlink(uscar_path);
                return 66;
            }
        }

        scar_metal_engine_free(m_eng);
        scar_cpu_engine_free(c_eng);
        unlink(sfield_path);
        unlink(uscar_path);

        printf("=== ALL PHASE 1 METAL GATES PASSED ===\n");
        return 0;
    }
}
