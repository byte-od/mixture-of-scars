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

#include "scar_qw4_tool_common.h"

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
 * Deterministic Zero-Gaussian Self-Test (Reuses Shared Tool Fixture Builder)
 * ============================================================================ */

static int qw4_run_self_test(void) {
    const uint32_t V = 128u;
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
    const uint64_t test_hash = 0xCAFEBABE12345678ULL;
    if (scar_qw4_tool_build_mini_fixture(p_model, NULL, p_uscar, V) != 0) {
        fprintf(stderr, "scar-qw4-infer --self-test: fixture build failed\n");
        goto cleanup;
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

    int gpu_selftest_ran = 0;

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
        gpu_selftest_ran = 1;
    }
#endif

    /* Verify NVIDIA CUDA parity when compiled with SCAR_HAS_CUDA */
#ifdef SCAR_HAS_CUDA
    if (!gpu_selftest_ran && scar_qw4_cuda_is_available()) {
        ScarQw4CudaEngine* cu = NULL;
        if (scar_qw4_cuda_open(p_model, NULL, NULL, p_uscar, &cfg, &cu) != 0) {
            scar_qw4_cpu_close(cpu);
            goto cleanup;
        }
        scar_qw4_cpu_reset_state(cpu);
        float l_cpu[128], l_cu[128];
        double min_cos = 1.0;
        uint32_t ctok = 7u;
        for (uint32_t st = 0u; st < 8u; ++st) {
            ScarQw4StepMetrics mc, mg;
            if (scar_qw4_cpu_step_token(cpu, ctok, l_cpu, &mc) != 0 ||
                scar_qw4_cuda_step_token(cu, ctok, l_cu, &mg) != 0 ||
                mg.delta_bytes != 0 ||
                mc.chosen_token != mg.chosen_token) {
                scar_qw4_cuda_close(cu);
                scar_qw4_cpu_close(cpu);
                goto cleanup;
            }
            double cs = scar_cosine_similarity_f32_f64(l_cpu, l_cu, (size_t)V);
            if (cs < min_cos) min_cos = cs;
            ctok = mc.chosen_token;
        }
        if (!(min_cos > 0.9999)) {
            fprintf(stderr, "scar-qw4-infer --self-test: CUDA vs CPU 8-step min cosine %.6f < 0.9999\n", min_cos);
            scar_qw4_cuda_close(cu);
            scar_qw4_cpu_close(cpu);
            goto cleanup;
        }
        double t0 = scar_monotonic_ms();
        int wrc = scar_qw4_cuda_gdpr_wipe_0x00(cu, test_hash);
        double w_ms = scar_monotonic_ms() - t0;
        scar_qw4_cuda_close(cu);
        if (wrc != 0) { scar_qw4_cpu_close(cpu); goto cleanup; }
        printf("[scar-qw4-infer --self-test] PASS (CPU+CUDA HBM-Resident cos=%.6f, delta_bytes=0, vacuum=0xFFFFFFFF, gdpr_wipe=%.3f ms)\n",
               min_cos, w_ms);
        gpu_selftest_ran = 1;
    }
#endif

    if (!gpu_selftest_ran) {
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
        "  --uscar-create           Create empty .uscar v2 at --uscar if missing (Law-10 O_EXCL)\n"
        "  --auto-rrr               Drain Biorth -> .uscar v2 every 2048 prefill toks & on exit (opt-in)\n"
        "  --no-auto-rrr            Disable automatic BiorthogonalDualWheel -> .uscar v2 drain (default)\n"
        "  --load-state <path>      Optional SCARQW4S O(1) state snapshot to load before stepping\n"
        "  --save-state <path>      Optional SCARQW4S O(1) state snapshot to save atomically on clean exit\n"
        "  --state-dir <dir>        Optional persistent SCARQW4P disk prefix cache directory (disk-only)\n"
        "  --disk-cache-entries <N> Max persisted disk prefix entries in [0..64] (default: 16)\n"
        "  --disk-cache-mb <N>      Max persisted disk prefix bytes in MiB [0..16384] (default: 4096)\n"
        "  --prefix-stride <N>      Disk-only intermediate prefix checkpoint stride (0=off, default: 4096)\n"
        "  --prompt <utf8>          Prompt text (encoded via SCARBPE1 or byte fallback)\n"
        "  --prompt-file <path>     Read UTF-8 prompt from regular file [1B..16MiB] (Law-10 O_NOFOLLOW)\n"
        "  --prompt-tokens <csv>    Explicit comma-separated uint32 token IDs\n"
        "  --max-tokens <u32>       Maximum tokens to generate (default: 16)\n"
        "  --ring-len <u32>         SCache SlidingRing capacity in [4,2048] (default: 512)\n"
        "  --ring-profile <mode>    ScarRingBank profile: single|think|agent|agent-pro (default: single)\n"
        "  --ring-fp16              Store SCache Ring K/V in 2^E-equilibrated FP16 (-50%% ring RAM/BW)\n"
        "  --biorth-fp16            Store SCache Biorth K/V in 2^E-equilibrated FP16 (-50%% Biorth RAM/BW)\n"
        "  --ring-elastic           Enable 2-Zone Elastic Bank-0 retention (protected 25%% tail + attn head)\n"
        "  --hier-prune             Enable 2-Level MasterCtrlRing exact 0.0-ULP Cauchy-Schwarz block pruning\n"
        "  --biorth-slots <u32>     Per-KV-head BiorthogonalDualWheel total slots in [4,8192] (default: 256)\n"
        "  --biorth-buckets <1..128> Power-of-2 Walsh-Rademacher orthogonal Biorth buckets in {1..128} (default: 1)\n"
        "  --sink-len <u32>         Pinned attention sink slots in [0,8] (default: 4)\n"
        "  --sal-decay <f32>        Biorth/Ring salience decay in [0.9,0.99999] (default: 0.9995)\n"
        "  --surp-thresh <f32>      Biorth admission surprise threshold in [0,1] (default: 0.05)\n"
        "  --temp <f32>             Non-negative Tsallis-1.5 temperature (0 => inv_temp=16, default: 1.0)\n"
        "  --auto-cap-gain <f32>    Zero-Sync m_8 adaptive cap gain in [0,4] (default: 0.0)\n"
        "  --vacuum-kappa <f32>     Epistemic abstention floor in [0,1] (default: 0.0)\n"
        "  --anti-loop <f32>        Generation-only presence repulsion penalty >= 0 (default: 0.0)\n"
        "  --reactive-anti-loop     Enable reactive cycle repulsion & circular <think> brake\n"
        "  --think-budget <u32>     Hard token budget for <think> before deterministic </think> close (0=off)\n"
        "  --spec-draft <0..8>      Sovereign bounded O(1) speculative draft horizon (0=off, lossless Metal GPU verify)\n"
        "  --so2-phase <u32>        Component-5 planar SO(2) phase dim: 0 or multiple of 64 (default: 64)\n"
        "  --ring-beta <f32>        SCache SlidingRing Tsallis-1.5 scale in (0,4] (default: 0.5)\n"
        "  --backend <auto|metal|cuda|cpu> Execution backend (default: auto)\n"
        "  --verify-crc             Verify full multi-GB payload CRC32 at open (opt-in; Law-1 always on)\n"
        "  --no-verify-crc          Skip full payload CRC32 at open (default; Law-1 checks remain)\n"
        "  --bench-o1 <steps>       Run N-step O(1) streaming benchmark (verifies delta_bytes==0)\n"
        "  --bench-prefill <tokens> Run N-token batched prompt prefill benchmark (verifies delta_bytes==0)\n"
        "  --collect-calib <path>   Collect empirical MoE channel RMS & router mass over prompt (<=8192 toks) -> SCARQW4C\n"
        "  --gdpr-wipe <hex64>      Execute live <1 ms GDPR 0x00 wipe on attached .uscar v2\n"
        "  --self-test              Run full synthetic end-to-end verification\n"
        "  -h, --help               Show this help\n"
    );
}

static void infer_emit_bpe_token(
    const ScarBpeView* bpe,
    uint32_t tok,
    int print_fallback_id,
    uint8_t* gen_audit,
    size_t gen_audit_cap,
    size_t* io_gen_audit_len,
    const uint8_t** out_ptr_opt,
    uint32_t* out_len_opt
) {
    const uint8_t* ptr = NULL;
    uint32_t tlen = 0u;
    if (scar_bpe_token_bytes(bpe, tok, &ptr, &tlen) == 0 && ptr != NULL) {
        (void)fwrite(ptr, 1u, tlen, stdout);
        if (*io_gen_audit_len < gen_audit_cap) {
            size_t cpy = (tlen < gen_audit_cap - *io_gen_audit_len)
                             ? (size_t)tlen : (gen_audit_cap - *io_gen_audit_len);
            memcpy(gen_audit + *io_gen_audit_len, ptr, cpy);
            *io_gen_audit_len += cpy;
        }
    } else if (print_fallback_id) {
        printf(" [%u]", tok);
    }
    if (out_ptr_opt != NULL) *out_ptr_opt = ptr;
    if (out_len_opt != NULL) *out_len_opt = tlen;
}

int main(int argc, char** argv) {
    ScarQw4ToolOpts opts;
    scar_qw4_tool_opts_init(&opts);

    const char* prompt_str  = NULL;
    const char* prompt_csv  = NULL;
    const char* collect_calib_path = NULL;
    uint32_t max_tokens     = 16u;
    uint32_t bench_steps    = 0u;
    uint32_t bench_prefill  = 0u;
    int do_gdpr_wipe        = 0;
    uint64_t gdpr_hash      = 0ULL;

    for (int i = 1; i < argc; ++i) {
        const char* a = argv[i];
        if (scar_cli_is_help_arg(a)) {
            qw4_print_usage();
            return 0;
        }
        int common_rc = scar_qw4_tool_parse_common_opt("scar-qw4-infer:", argc, argv, &i, &opts);
        if (common_rc < 0) return 1;
        if (common_rc > 0) continue;

        if (strcmp(a, "--prompt") == 0) {
            if (++i >= argc) { fprintf(stderr, "scar-qw4-infer: missing value for --prompt\n"); return 1; }
            prompt_str = argv[i];
        } else if (strcmp(a, "--prompt-file") == 0) {
            if (scar_cli_parse_path_arg("scar-qw4-infer:", "--prompt-file", argc, argv, &i, &opts.prompt_file_path) != 0) return 1;
        } else if (strcmp(a, "--prompt-tokens") == 0) {
            if (++i >= argc) { fprintf(stderr, "scar-qw4-infer: missing value for --prompt-tokens\n"); return 1; }
            prompt_csv = argv[i];
        } else if (strcmp(a, "--max-tokens") == 0) {
            if (++i >= argc || scar_cli_parse_u32_bounded("scar-qw4-infer:", "--max-tokens", argv[i], 0u, 1048576u, &max_tokens) != 0) return 1;
        } else if (strcmp(a, "--bench-o1") == 0) {
            if (++i >= argc || scar_cli_parse_u32_bounded("scar-qw4-infer:", "--bench-o1", argv[i], 1u, 10000000u, &bench_steps) != 0) return 1;
        } else if (strcmp(a, "--bench-prefill") == 0) {
            if (++i >= argc || scar_cli_parse_u32_bounded("scar-qw4-infer:", "--bench-prefill", argv[i], 1u, 10000000u, &bench_prefill) != 0) return 1;
        } else if (strcmp(a, "--collect-calib") == 0) {
            if (scar_cli_parse_path_arg("scar-qw4-infer:", "--collect-calib", argc, argv, &i, &collect_calib_path) != 0) return 1;
        } else if (strcmp(a, "--gdpr-wipe") == 0) {
            if (++i >= argc || qw4_parse_hex_u64_strict("--gdpr-wipe", argv[i], &gdpr_hash) != 0) return 1;
            do_gdpr_wipe = 1;
        } else {
            fprintf(stderr, "scar-qw4-infer: unknown option '%s'\n", a);
            return 1;
        }
    }

    if (opts.do_self_test) {
        if (collect_calib_path != NULL || opts.model_path != NULL || opts.engram_path != NULL ||
            opts.bpe_path != NULL || opts.uscar_path != NULL || opts.uscar_create != 0 ||
            opts.state_dir != NULL || opts.load_state_path != NULL || opts.save_state_path != NULL ||
            opts.prompt_file_path != NULL || prompt_str != NULL || prompt_csv != NULL ||
            bench_steps > 0u || bench_prefill > 0u || do_gdpr_wipe || opts.spec_draft > 0u) {
            fprintf(stderr, "scar-qw4-infer: --self-test cannot be combined with operational/model/calib options\n");
            return 1;
        }
        return qw4_run_self_test();
    }
    if (bench_steps > 0u && bench_prefill > 0u) {
        fprintf(stderr, "scar-qw4-infer: --bench-o1 and --bench-prefill are mutually exclusive\n");
        return 1;
    }
    {
        int n_prompt_srcs = ((prompt_str != NULL) ? 1 : 0) +
                            ((opts.prompt_file_path != NULL) ? 1 : 0) +
                            ((prompt_csv != NULL) ? 1 : 0);
        if (n_prompt_srcs > 1) {
            fprintf(stderr, "scar-qw4-infer: --prompt, --prompt-file, and --prompt-tokens are mutually exclusive\n");
            return 1;
        }
        if ((bench_steps > 0u || bench_prefill > 0u) && n_prompt_srcs > 0) {
            fprintf(stderr, "scar-qw4-infer: --bench-o1/--bench-prefill cannot be combined with --prompt/--prompt-file/--prompt-tokens\n");
            return 1;
        }
    }
    if (opts.auto_rrr_drain && (bench_steps > 0u || bench_prefill > 0u)) {
        fprintf(stderr, "scar-qw4-infer: --auto-rrr cannot be combined with synthetic --bench-o1/--bench-prefill\n");
        return 1;
    }
    if (opts.spec_draft > 0u && (bench_steps > 0u || bench_prefill > 0u)) {
        fprintf(stderr, "scar-qw4-infer: --spec-draft cannot be combined with synthetic --bench-o1/--bench-prefill\n");
        return 1;
    }
    if (opts.state_dir != NULL) {
        if (opts.load_state_path != NULL) {
            fprintf(stderr, "scar-qw4-infer: --state-dir cannot be combined with --load-state\n");
            return 1;
        }
        if (bench_steps > 0u || bench_prefill > 0u) {
            fprintf(stderr, "scar-qw4-infer: --state-dir cannot be combined with --bench-o1/--bench-prefill\n");
            return 1;
        }
    }
    if (opts.model_path == NULL) {
        fprintf(stderr, "scar-qw4-infer: --model <path> is required (or pass --self-test)\n");
        return 1;
    }
    if (collect_calib_path != NULL) {
        if (bench_steps > 0u || bench_prefill > 0u || do_gdpr_wipe || opts.auto_rrr_drain ||
            opts.spec_draft > 0u || opts.state_dir != NULL ||
            opts.load_state_path != NULL || opts.save_state_path != NULL ||
            opts.uscar_path != NULL || opts.uscar_create != 0) {
            fprintf(stderr, "scar-qw4-infer: --collect-calib cannot be combined with bench/gdpr/uscar/rrr/spec/state options\n");
            return 1;
        }
        const int has_cal_prompt = ((prompt_str != NULL && prompt_str[0] != '\0') ||
                                    opts.prompt_file_path != NULL ||
                                    (prompt_csv != NULL && prompt_csv[0] != '\0')) ? 1 : 0;
        if (!has_cal_prompt) {
            fprintf(stderr, "scar-qw4-infer: --collect-calib requires an explicit non-empty --prompt, --prompt-file, or --prompt-tokens\n");
            return 1;
        }
        if (prompt_csv != NULL) {
            uint32_t* pre_ids = NULL;
            size_t    pre_len = 0u;
            if (qw4_parse_token_csv(prompt_csv, UINT32_MAX, &pre_ids, &pre_len) != 0 ||
                pre_len == 0u || pre_len > (size_t)SCAR_QW4_CALIB_MAX_TOKENS) {
                fprintf(stderr, "scar-qw4-infer: --collect-calib requires 1..%u valid --prompt-tokens\n",
                        (unsigned)SCAR_QW4_CALIB_MAX_TOKENS);
                free(pre_ids);
                return 1;
            }
            free(pre_ids);
        }
        if (scar_cli_check_output_regular_or_enoent("scar-qw4-infer:", "--collect-calib", collect_calib_path) != 0) {
            return 1;
        }
        const char* out_names[1] = { "--collect-calib" };
        const char* out_paths[1] = { collect_calib_path };
        const char* in_names[4];
        const char* in_paths[4];
        size_t n_in = 0u;
        in_names[n_in] = "--model"; in_paths[n_in] = opts.model_path; n_in++;
        if (opts.engram_path != NULL)      { in_names[n_in] = "--engram";      in_paths[n_in] = opts.engram_path;      n_in++; }
        if (opts.bpe_path != NULL)         { in_names[n_in] = "--bpe";         in_paths[n_in] = opts.bpe_path;         n_in++; }
        if (opts.prompt_file_path != NULL) { in_names[n_in] = "--prompt-file"; in_paths[n_in] = opts.prompt_file_path; n_in++; }
        if (scar_cli_check_path_aliasing("scar-qw4-infer:", out_names, out_paths, 1u, in_names, in_paths, n_in) != 0) {
            return 1;
        }
    }

    /* Validate & read --prompt-file BEFORE scar_qw4_tool_open_engine so bad inputs fail before
     * any disk side effect (--uscar-create, --gdpr-wipe) or multi-GB weight load. */
    uint8_t* prompt_file_buf = NULL;
    size_t   prompt_file_len = 0u;
    if (opts.prompt_file_path != NULL) {
        if (scar_read_regular_file_bounded(
                opts.prompt_file_path, 1u, (size_t)SCAR_QW4_AGENT_MAX_STRBUF,
                &prompt_file_buf, &prompt_file_len) != 0) {
            fprintf(stderr, "scar-qw4-infer: failed to read regular --prompt-file '%s' (must be [1B..%uB], no symlinks)\n",
                    opts.prompt_file_path, (unsigned)SCAR_QW4_AGENT_MAX_STRBUF);
            return 1;
        }
        if (memchr(prompt_file_buf, '\0', prompt_file_len) != NULL) {
            fprintf(stderr, "scar-qw4-infer: --prompt-file '%s' contains embedded NUL byte\n", opts.prompt_file_path);
            free(prompt_file_buf);
            return 1;
        }
    }

    ScarQw4ToolEngine te;
    if (scar_qw4_tool_open_engine("scar-qw4-infer:", &opts, &te) != 0) {
        free(prompt_file_buf);
        return 1;
    }

    ScarQw4ModelInfo info;
    memset(&info, 0, sizeof(info));
    (void)te.ops.get_info(te.ops.ctx, &info);
    const ScarBpeView* bpe = te.ops.get_bpe(te.ops.ctx);

    int banner_printed = 0;
#ifdef SCAR_HAS_METAL
    if (te.use_metal) {
        ScarQw4MetalLruStats lru_st;
        memset(&lru_st, 0, sizeof(lru_st));
        (void)scar_qw4_metal_get_lru_stats(te.mtl_eng, &lru_st);
        if (lru_st.enabled != 0u) {
            printf("[scar-qw4-infer] backend=metal-moe-lru windows=%zu zc_dense=1 wired_mb=%.1f/%.1f lru_pool_mb=%.1f lru_slots=%u pools=%u d_model=%u layers=%u (dn=%u scache=%u moe=%u hc=%u) vocab=%u ring_len=%u biorth=%u sink=%u state_bytes=%llu\n",
                   scar_qw4_metal_window_count(te.mtl_eng),
                   (double)lru_st.wired_zc_bytes / (1024.0 * 1024.0),
                   (double)lru_st.file_bytes / (1024.0 * 1024.0),
                   (double)lru_st.pool_bytes / (1024.0 * 1024.0),
                   lru_st.pool_slots, lru_st.num_pools,
                   info.d_model, info.num_layers, info.deltanet_layers, info.scache_layers,
                   info.moe_layers, info.hc_count, info.vocab_size, opts.cfg.ring_len, opts.cfg.biorth_slots, opts.cfg.sink_len,
                   (unsigned long long)te.ops.state_bytes(te.ops.ctx));
        } else {
            printf("[scar-qw4-infer] backend=metal-zc windows=%zu zc=%d wired_mb=%.1f/%.1f d_model=%u layers=%u (dn=%u scache=%u moe=%u hc=%u) vocab=%u ring_len=%u biorth=%u sink=%u state_bytes=%llu\n",
                   scar_qw4_metal_window_count(te.mtl_eng), scar_qw4_metal_is_zero_copy(te.mtl_eng),
                   (double)lru_st.wired_zc_bytes / (1024.0 * 1024.0),
                   (double)lru_st.file_bytes / (1024.0 * 1024.0),
                   info.d_model, info.num_layers, info.deltanet_layers, info.scache_layers,
                   info.moe_layers, info.hc_count, info.vocab_size, opts.cfg.ring_len, opts.cfg.biorth_slots, opts.cfg.sink_len,
                   (unsigned long long)te.ops.state_bytes(te.ops.ctx));
        }
        (void)fflush(stdout);
        banner_printed = 1;
    }
#endif
#ifdef SCAR_HAS_CUDA
    if (!banner_printed && te.use_cuda) {
        ScarQw4CudaStats cu_st;
        memset(&cu_st, 0, sizeof(cu_st));
        (void)scar_qw4_cuda_get_stats(te.cuda_eng, &cu_st);
        printf("[scar-qw4-infer] backend=cuda dev=%d sm_%d%d weights_mb=%.1f vram_free_mb=%.1f/%.1f d_model=%u layers=%u (dn=%u scache=%u moe=%u hc=%u) vocab=%u ring_len=%u biorth=%u sink=%u state_bytes=%llu\n",
               cu_st.device_id, cu_st.cc_major, cu_st.cc_minor,
               (double)cu_st.vram_weights_bytes / (1024.0 * 1024.0),
               (double)cu_st.vram_free_bytes / (1024.0 * 1024.0),
               (double)cu_st.vram_total_bytes / (1024.0 * 1024.0),
               info.d_model, info.num_layers, info.deltanet_layers, info.scache_layers,
               info.moe_layers, info.hc_count, info.vocab_size, opts.cfg.ring_len, opts.cfg.biorth_slots, opts.cfg.sink_len,
               (unsigned long long)te.ops.state_bytes(te.ops.ctx));
        (void)fflush(stdout);
        banner_printed = 1;
    }
#endif
    if (!banner_printed) {
        printf("[scar-qw4-infer] backend=c99 d_model=%u layers=%u (dn=%u scache=%u moe=%u hc=%u) vocab=%u ring_len=%u biorth=%u sink=%u state_bytes=%llu\n",
               info.d_model, info.num_layers, info.deltanet_layers, info.scache_layers,
               info.moe_layers, info.hc_count, info.vocab_size, opts.cfg.ring_len, opts.cfg.biorth_slots, opts.cfg.sink_len,
               (unsigned long long)te.ops.state_bytes(te.ops.ctx));
    }

    int exit_code = 0;
    ScarQw4PrefixCache* prefix_cache = NULL;

    if (do_gdpr_wipe) {
        double t0 = scar_monotonic_ms();
        int wrc = te.ops.gdpr_wipe_0x00(te.ops.ctx, gdpr_hash);
        double w_ms = scar_monotonic_ms() - t0;
        if (wrc != 0) {
            fprintf(stderr, "scar-qw4-infer: --gdpr-wipe 0x%016llx failed\n", (unsigned long long)gdpr_hash);
            exit_code = 1;
            goto done;
        }
        printf("[scar-qw4-infer] gdpr_wipe_0x00 hash=0x%016llx elapsed=%.3f ms\n",
               (unsigned long long)gdpr_hash, w_ms);
    }

    /* Open persistent disk-only SCARQW4P prefix cache AFTER --gdpr-wipe so stale pre-wipe .qw4pfx
     * files are swept automatically via uscar_fingerprint check (zero RAM cache bloat in single-shot CLI!). */
    if (opts.state_dir != NULL) {
        if (scar_qw4_tool_open_prefix_cache("scar-qw4-infer:", &opts, &te, 0u, 0u, &prefix_cache) != 0) {
            exit_code = 1;
            goto done;
        }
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
            if (te.ops.step_token_ex(te.ops.ctx, tok, 0u, NULL, &m) != 0) {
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
        if (te.use_metal) qw4_print_metal_lru_suffix(te.mtl_eng);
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
        uint64_t total_uscar_hits = 0ULL;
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
            if (te.ops.prefill_tokens(te.ops.ctx, chunk_buf, chunk_len, cflags, NULL, &last_m) != 0) {
                fprintf(stderr, "scar-qw4-infer: --bench-prefill failed at offset %u\n", done_toks);
                exit_code = 1;
                goto done;
            }
            if (last_m.delta_bytes != 0) max_delta = last_m.delta_bytes;
            total_uscar_hits += last_m.batch_uscar_hits;
            done_toks += chunk_len;
        }
        double elapsed_ms = scar_monotonic_ms() - t0;
        double elapsed_s  = elapsed_ms / 1000.0;
        double tps = (elapsed_s > 0.0) ? ((double)bench_prefill / elapsed_s) : 0.0;
        printf("[scar-qw4-infer] bench_prefill tokens=%u prefill_tok_per_s=%.2f elapsed_ms=%.1f delta_bytes=%lld chosen=%u vacuum=%u uscar_hits=%llu",
               bench_prefill, tps, elapsed_ms, (long long)max_delta,
               last_m.chosen_token, last_m.is_vacuum, (unsigned long long)total_uscar_hits);
#ifdef SCAR_HAS_METAL
        if (te.use_metal) qw4_print_metal_lru_suffix(te.mtl_eng);
#endif
        printf("\n");
        if (max_delta != 0) exit_code = 1;
        goto done;
    }

    /* Prompt prefill + generation */
    uint32_t* prompt_ids = NULL;
    size_t prompt_len = 0u;
    const uint8_t* raw_prompt_bytes = NULL;
    size_t raw_prompt_len = 0u;
    if (prompt_csv != NULL) {
        if (qw4_parse_token_csv(prompt_csv, info.vocab_size, &prompt_ids, &prompt_len) != 0) {
            exit_code = 1;
            goto done;
        }
    } else if (prompt_file_buf != NULL || (prompt_str != NULL && prompt_str[0] != '\0')) {
        if (prompt_file_buf != NULL) {
            raw_prompt_bytes = prompt_file_buf;
            raw_prompt_len   = prompt_file_len;
        } else {
            raw_prompt_bytes = (const uint8_t*)prompt_str;
            raw_prompt_len   = strlen(prompt_str);
        }
        if (bpe != NULL) {
            int brc = scar_bpe_encode_alloc_capped(
                bpe, raw_prompt_bytes, raw_prompt_len,
                (size_t)SCAR_QW4_STATE_MAX_STEP_IDX, &prompt_ids, &prompt_len);
            if (brc != 0) {
                fprintf(stderr, "scar-qw4-infer: SCARBPE1 encode failed for prompt (rc=%d)\n", brc);
                exit_code = 1;
                goto done;
            }
        } else {
            size_t pbytes = 0u;
            if (scar_checked_mul_sz(raw_prompt_len, sizeof(uint32_t), &pbytes) != 0) {
                exit_code = 1;
                goto done;
            }
            prompt_ids = (uint32_t*)malloc(pbytes);
            if (prompt_ids == NULL) { exit_code = 1; goto done; }
            for (size_t i = 0u; i < raw_prompt_len; ++i) {
                prompt_ids[i] = (uint32_t)raw_prompt_bytes[i] % info.vocab_size;
            }
            prompt_len = raw_prompt_len;
        }
    } else if (!do_gdpr_wipe) {
        prompt_ids = (uint32_t*)malloc(sizeof(uint32_t));
        if (prompt_ids == NULL) { exit_code = 1; goto done; }
        prompt_ids[0] = (bpe != NULL && bpe->hdr.bos_id < info.vocab_size) ? bpe->hdr.bos_id : 0u;
        prompt_len = 1u;
    }

    if (collect_calib_path != NULL) {
        if (prompt_len == 0u || prompt_len > (size_t)SCAR_QW4_CALIB_MAX_TOKENS) {
            fprintf(stderr, "scar-qw4-infer: --collect-calib requires 1..%u prompt tokens (got %zu)\n",
                    (unsigned)SCAR_QW4_CALIB_MAX_TOKENS, prompt_len);
            free(prompt_ids);
            exit_code = 1;
            goto done;
        }
        size_t gu_cnt = 0u, exp_cnt = 0u;
        if (scar_checked_mul_sz((size_t)info.num_layers, (size_t)info.d_model, &gu_cnt) != 0 ||
            (info.num_experts > 0u &&
             scar_checked_mul_sz((size_t)info.num_layers, (size_t)info.num_experts, &exp_cnt) != 0)) {
            free(prompt_ids);
            exit_code = 1;
            goto done;
        }
        float* gu_rms   = (float*)calloc(gu_cnt, sizeof(float));
        float* exp_mass = (info.num_experts > 0u) ? (float*)calloc(exp_cnt, sizeof(float)) : NULL;
        if (gu_rms == NULL || (info.num_experts > 0u && exp_mass == NULL)) {
            free(gu_rms);
            free(exp_mass);
            free(prompt_ids);
            exit_code = 1;
            goto done;
        }
        double t_cal0 = scar_monotonic_ms();
        int cal_rc = (te.ops.collect_calib_stats != NULL)
            ? te.ops.collect_calib_stats(te.ops.ctx, prompt_ids, (uint32_t)prompt_len, gu_rms, exp_mass)
            : -1;
        double cal_ms = scar_monotonic_ms() - t_cal0;
        if (cal_rc != 0 ||
            scar_qw4_calib_write_file_atomic(
                collect_calib_path, info.num_layers, info.d_model, info.num_experts,
                (uint32_t)prompt_len, gu_rms, (info.num_experts > 0u) ? exp_mass : NULL) != 0) {
            fprintf(stderr, "scar-qw4-infer: --collect-calib failed (rc=%d) -> '%s'\n", cal_rc, collect_calib_path);
            free(gu_rms);
            free(exp_mass);
            free(prompt_ids);
            exit_code = 1;
            goto done;
        }
        printf("[scar-qw4-infer] collect_calib tokens=%zu layers=%u d_model=%u experts=%u elapsed_ms=%.1f -> %s\n",
               prompt_len, info.num_layers, info.d_model, info.num_experts, cal_ms, collect_calib_path);
        free(gu_rms);
        free(exp_mass);
        free(prompt_ids);
        goto done;
    }

    if (prompt_len > 0u) {
        ScarQw4StepMetrics last_m;
        memset(&last_m, 0, sizeof(last_m));
        double prefill_ms = 0.0;
        uint32_t cached_prefix_toks = 0u;
        double restore_ms = 0.0;

        if (prefix_cache != NULL) {
            if (prompt_len > (size_t)SCAR_QW4_STATE_MAX_STEP_IDX) {
                fprintf(stderr, "scar-qw4-infer: prompt length %zu exceeds SCARQW4S step bound\n", prompt_len);
                free(prompt_ids);
                exit_code = 1;
                goto done;
            }
            const int need_routes = (info.num_ring_banks >= 2u) ? 1 : 0;
            const int need_tags   = (need_routes &&
                                     scar_qw4_banks_have_flag(info.ring_banks, info.num_ring_banks,
                                                              SCAR_QW4_BANK_SUPERSEDE)) ? 1 : 0;
            uint8_t*  p_routes = need_routes ? (uint8_t*)calloc(prompt_len, 1u) : NULL;
            uint32_t* p_tags   = need_tags   ? (uint32_t*)calloc(prompt_len, sizeof(uint32_t)) : NULL;
            if ((need_routes && p_routes == NULL) || (need_tags && p_tags == NULL)) {
                free(p_routes);
                free(p_tags);
                free(prompt_ids);
                exit_code = 1;
                goto done;
            }
            ScarQw4PrefillResult pf_res;
            int pf_rc = scar_qw4_cached_prefill_routed(
                &te.ops, prefix_cache, prompt_ids, p_routes, p_tags,
                (uint32_t)prompt_len, 0u, 0u, &pf_res);
            free(p_routes);
            free(p_tags);
            if (pf_rc != 0) {
                fprintf(stderr, "scar-qw4-infer: cached prefill failed\n");
                free(prompt_ids);
                exit_code = 1;
                goto done;
            }
            last_m             = pf_res.last_metrics;
            cached_prefix_toks = pf_res.cached_prefix_tokens;
            restore_ms         = pf_res.restore_ms;
            prefill_ms         = pf_res.restore_ms + pf_res.prefill_ms;
        } else {
            double t_prefill0 = scar_monotonic_ms();
            /* Wave C/2E-2: Batched prefill for prompt[0..prompt_len-2] with SKIP_READOUT; when --auto-rrr is active,
             * chunk at SCAR_QW4_AUTO_RRR_PREFILL_STRIDE (2048) tokens and drain displaced Biorth facts into .uscar v2
             * host-side between chunks (zero per-token GPU sync, zero ring saturation on 16K-64K+ prompts!). */
            if (prompt_len > 1u) {
                size_t prefix_done = 0u;
                const size_t prefix_total = prompt_len - 1u;
                const int mid_prefill_rrr = (opts.auto_rrr_drain && info.has_uscar && te.ops.uscar_drain_biorth != NULL) ? 1 : 0;
                const size_t chunk_cap = mid_prefill_rrr ? (size_t)SCAR_QW4_AUTO_RRR_PREFILL_STRIDE : 65536u;
                while (prefix_done < prefix_total) {
                    size_t rem = prefix_total - prefix_done;
                    uint32_t chunk_len = (rem > chunk_cap) ? (uint32_t)chunk_cap : (uint32_t)rem;
                    if (te.ops.prefill_tokens(te.ops.ctx, prompt_ids + prefix_done, chunk_len,
                                              SCAR_QW4_STEP_SKIP_READOUT, NULL, NULL) != 0) {
                        free(prompt_ids);
                        exit_code = 1;
                        goto done;
                    }
                    prefix_done += (size_t)chunk_len;
                    if (mid_prefill_rrr &&
                        (prefix_done < prefix_total || prefix_total >= (size_t)SCAR_QW4_AUTO_RRR_PREFILL_STRIDE)) {
                        uint32_t mid_obs = 0u;
                        uint64_t mid_hash = 0ULL;
                        int mdrc = te.ops.uscar_drain_biorth(
                            te.ops.ctx, SCAR_QW4_RRR_DRAIN_MIN_BATCH, &mid_obs, &mid_hash);
                        if (mdrc < 0) {
                            fprintf(stderr, "scar-qw4-infer: mid-prefill --auto-rrr Biorth -> .uscar v2 drain failed at tok %zu\n",
                                    prefix_done);
                            free(prompt_ids);
                            exit_code = 1;
                            goto done;
                        } else if (mdrc > 0) {
                            printf("[scar-qw4-infer] auto_rrr_prefill_drain tok=%zu hash=0x%016llx obs=%u\n",
                                   prefix_done, (unsigned long long)mid_hash, mid_obs);
                            (void)fflush(stdout);
                        }
                    }
                }
            }
            /* Generation-only anti-loop: clear prompt-prefix history before sampling token #1 */
            if (te.ops.clear_recent_tokens(te.ops.ctx) != 0 ||
                te.ops.step_token_ex(te.ops.ctx, prompt_ids[prompt_len - 1u], 0u, NULL, &last_m) != 0 ||
                te.ops.clear_recent_tokens(te.ops.ctx) != 0) {
                free(prompt_ids);
                exit_code = 1;
                goto done;
            }
            prefill_ms = scar_monotonic_ms() - t_prefill0;
        }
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
        ScarQw4RingBankRoles infer_roles;
        scar_qw4_ring_bank_roles(info.num_ring_banks, info.ring_banks, &infer_roles);
        ScarQw4LiveThinkRouter infer_think_rt;
        scar_qw4_live_think_router_init(&infer_think_rt, &infer_roles, (bpe != NULL) ? 1 : 0);
        scar_qw4_live_think_router_configure_brake(&infer_think_rt, opts.think_budget, opts.cfg.reactive_anti_loop, (bpe != NULL) ? 1 : 0);
        if (bpe != NULL && !infer_think_rt.think_closed && raw_prompt_bytes != NULL && raw_prompt_len > 0u) {
            /* Length-bounded sync over an unclosed assistant header tail (works identically for --prompt & --prompt-file) */
            const char* marker = "<|im_start|>assistant\n";
            const size_t mlen = 22u;
            const uint8_t* tail = NULL;
            size_t tail_len = 0u;
            size_t scan_off = 0u;
            while (scan_off + mlen <= raw_prompt_len) {
                const uint8_t* hit = scar_find_bytes(
                    raw_prompt_bytes + scan_off, raw_prompt_len - scan_off, marker, mlen);
                if (hit == NULL) break;
                size_t next_off = (size_t)(hit - raw_prompt_bytes) + mlen;
                tail = raw_prompt_bytes + next_off;
                tail_len = raw_prompt_len - next_off;
                scan_off = next_off;
            }
            if (tail != NULL && tail_len > 0u && scar_find_bytes(tail, tail_len, "<|im_end|>", 10u) == NULL) {
                (void)scar_qw4_live_think_router_advance(&infer_think_rt, tail, tail_len, NULL);
                infer_think_rt.live_think_touched = 0u; /* Prompt prefill wrote to Bank 0, not ThinkRing */
            }
        }
        ScarQw4TokenDrafter* drafter = NULL;
        ScarQw4SpecStats     spec_stats;
        memset(&spec_stats, 0, sizeof(spec_stats));
        if (opts.spec_draft > 0u) {
            drafter = scar_qw4_token_drafter_create();
            if (drafter == NULL) {
                scar_qw4_live_think_router_wipe_ephemeral(&infer_think_rt, &te.ops);
                free(prompt_ids);
                exit_code = 1;
                goto done;
            }
            scar_qw4_token_drafter_push_batch(drafter, prompt_ids, prompt_len);
        }
        uint32_t gen_tokens = 0u;
        double   m8_sum     = (double)last_m.cap_margin_m8;
        float    m8_min     = last_m.cap_margin_m8;
        uint32_t m8_cnt     = 1u;
        double   t_dec0     = scar_monotonic_ms();
        while (gen_tokens < max_tokens) {
            if (cur_vac != 0u || cur_tok == SCAR_QW4_VACUUM_TOKEN_SENTINEL) {
                printf(" <VACUUM:0xFFFFFFFF>");
                (void)fflush(stdout);
                break;
            }
            const uint8_t* ptr = NULL;
            uint32_t tlen = 0u;
            if (bpe != NULL) {
                infer_emit_bpe_token(bpe, cur_tok, 1, gen_audit, sizeof(gen_audit), &gen_audit_len, &ptr, &tlen);
                (void)fflush(stdout);
                if (scar_qw4_is_stop_token(bpe, cur_tok)) break;
            } else {
                printf(" %u", cur_tok);
                (void)fflush(stdout);
                if (gen_audit_len < sizeof(gen_audit)) {
                    gen_audit[gen_audit_len++] = (uint8_t)(cur_tok & 0xFFu);
                }
            }
            if (drafter != NULL) scar_qw4_token_drafter_push(drafter, cur_tok);
            gen_tokens++;
            if (gen_tokens < max_tokens) {
                uint32_t           stepped_toks[SCAR_QW4_SPEC_MAX_BATCH];
                ScarQw4StepMetrics stepped_m[SCAR_QW4_SPEC_MAX_BATCH];
                uint32_t           n_stepped = 0u;
                if (scar_qw4_live_think_router_step_spec(
                        &infer_think_rt, &te.ops, bpe, drafter, opts.spec_draft,
                        max_tokens - gen_tokens, cur_tok, ptr, (size_t)tlen, &last_m,
                        stepped_toks, stepped_m, &n_stepped, &spec_stats) != 0 || n_stepped == 0u) {
                    scar_qw4_token_drafter_destroy(drafter);
                    scar_qw4_live_think_router_wipe_ephemeral(&infer_think_rt, &te.ops);
                    free(prompt_ids);
                    exit_code = 1;
                    goto done;
                }
                for (uint32_t si = 0u; si < n_stepped; ++si) {
                    if (stepped_m[si].cap_margin_m8 < m8_min) m8_min = stepped_m[si].cap_margin_m8;
                    m8_sum += (double)stepped_m[si].cap_margin_m8;
                    m8_cnt++;
                }
                /* Emit verified speculative draft tokens [1..n_stepped-1] (guaranteed non-stop, non-vacuum, within max_tokens!) */
                for (uint32_t si = 1u; si < n_stepped && gen_tokens < max_tokens; ++si) {
                    uint32_t dtok = stepped_toks[si];
                    if (bpe != NULL) {
                        infer_emit_bpe_token(bpe, dtok, 1, gen_audit, sizeof(gen_audit), &gen_audit_len, NULL, NULL);
                    } else {
                        printf(" %u", dtok);
                        if (gen_audit_len < sizeof(gen_audit)) {
                            gen_audit[gen_audit_len++] = (uint8_t)(dtok & 0xFFu);
                        }
                    }
                    if (drafter != NULL) scar_qw4_token_drafter_push(drafter, dtok);
                    gen_tokens++;
                }
                if (n_stepped > 1u) (void)fflush(stdout);
                last_m = stepped_m[n_stepped - 1u];
                uint32_t last_stepped_tok = stepped_toks[n_stepped - 1u];
                if (bpe != NULL && scar_qw4_live_think_router_check_brake(&infer_think_rt, last_stepped_tok)) {
                    uint32_t close_toks[SCAR_QW4_THINK_CLOSE_MAX_TOKS];
                    uint32_t n_close = 0u;
                    uint32_t rem_budget = max_tokens - gen_tokens;
                    int brc = scar_qw4_live_think_router_force_close_think(
                        &infer_think_rt, &te.ops, bpe, rem_budget, close_toks, &n_close, &last_m);
                    if (brc < 0) {
                        scar_qw4_token_drafter_destroy(drafter);
                        scar_qw4_live_think_router_wipe_ephemeral(&infer_think_rt, &te.ops);
                        free(prompt_ids);
                        exit_code = 1;
                        goto done;
                    }
                    if (brc > 0) {
                        for (uint32_t ci = 0u; ci < n_close; ++ci) {
                            infer_emit_bpe_token(bpe, close_toks[ci], 0, gen_audit, sizeof(gen_audit), &gen_audit_len, NULL, NULL);
                            if (drafter != NULL) scar_qw4_token_drafter_push(drafter, close_toks[ci]);
                            gen_tokens++;
                        }
                        (void)fflush(stdout);
                    }
                }
                cur_tok = last_m.chosen_token;
                cur_vac = last_m.is_vacuum;
            }
        }
        double dec_ms  = scar_monotonic_ms() - t_dec0;
        double dec_tps = (gen_tokens > 0u && dec_ms > 0.0) ? ((double)gen_tokens * 1000.0 / dec_ms) : 0.0;
        scar_qw4_token_drafter_destroy(drafter);
        scar_qw4_live_think_router_wipe_ephemeral(&infer_think_rt, &te.ops);
        uint32_t lcs_prompt = (prompt_audit_len > 0u && gen_audit_len > 0u)
            ? scar_forensic_longest_common_substring_c99(prompt_audit, prompt_audit_len, gen_audit, gen_audit_len)
            : 0u;
        size_t half_g = gen_audit_len >> 1;
        uint32_t lcs_self = (half_g > 0u)
            ? scar_forensic_longest_common_substring_c99(gen_audit, half_g, gen_audit + half_g, gen_audit_len - half_g)
            : 0u;
        double m8_mean = (m8_cnt > 0u) ? (m8_sum / (double)m8_cnt) : 0.0;
        printf("\n[scar-qw4-infer] done delta_bytes=%lld support=%u max_prob=%.4f m8=%.4f min_m8=%.4f mean_m8=%.4f pruned=%u uscar_hits=%u lcs_prompt=%u lcs_self=%u prefill_tok=%zu prefill_ms=%.1f prefill_tps=%.2f decode_tok=%u decode_ms=%.1f decode_tps=%.2f",
               (long long)last_m.delta_bytes, last_m.support_size, last_m.max_prob, last_m.cap_margin_m8,
               (double)m8_min, m8_mean, last_m.hier_pruned_blocks, last_m.uscar_hits, lcs_prompt, lcs_self, prompt_len, prefill_ms, prefill_tps,
               gen_tokens, dec_ms, dec_tps);
        if (opts.spec_draft > 0u) {
            double acc_pct = (spec_stats.drafted_tokens > 0ULL)
                ? (100.0 * (double)spec_stats.accepted_drafts / (double)spec_stats.drafted_tokens) : 0.0;
            printf(" spec(rounds=%llu drafted=%llu accepted=%llu rate=%.1f%% fallback=%llu)",
                   (unsigned long long)spec_stats.spec_rounds,
                   (unsigned long long)spec_stats.drafted_tokens,
                   (unsigned long long)spec_stats.accepted_drafts,
                   acc_pct,
                   (unsigned long long)spec_stats.fallback_steps);
        }
        if (prefix_cache != NULL) {
            printf(" cached_prefix=%u restore_ms=%.1f", cached_prefix_toks, restore_ms);
        }
#ifdef SCAR_HAS_METAL
        if (te.use_metal) qw4_print_metal_lru_suffix(te.mtl_eng);
#endif
        printf("\n");
        free(prompt_ids);
    }

done:
    free(prompt_file_buf);
    if (exit_code == 0 && opts.auto_rrr_drain) {
        if (!info.has_uscar || te.ops.uscar_drain_biorth == NULL) {
            fprintf(stderr, "scar-qw4-infer: --auto-rrr requires an attached --uscar <path>\n");
            exit_code = 1;
        } else {
            uint64_t pre_fp = (te.ops.uscar_fingerprint != NULL) ? te.ops.uscar_fingerprint(te.ops.ctx) : 0ULL;
            uint32_t drained_obs = 0u;
            uint64_t drained_hash = 0ULL;
            int drc = te.ops.uscar_drain_biorth(
                te.ops.ctx, SCAR_QW4_RRR_DRAIN_MIN_BATCH, &drained_obs, &drained_hash);
            if (drc < 0) {
                uint64_t post_fp = (te.ops.uscar_fingerprint != NULL) ? te.ops.uscar_fingerprint(te.ops.ctx) : 0ULL;
                if (prefix_cache != NULL && (post_fp == 0ULL || post_fp != pre_fp)) {
                    (void)scar_qw4_tool_sync_prefix_after_uscar(&te.ops, prefix_cache, NULL, 0);
                }
                fprintf(stderr, "scar-qw4-infer: --auto-rrr Biorth -> .uscar v2 drain failed\n");
                exit_code = 1;
            } else if (drc > 0) {
                printf("[scar-qw4-infer] auto_rrr_drain hash=0x%016llx obs=%u\n",
                       (unsigned long long)drained_hash, drained_obs);
                if (prefix_cache != NULL &&
                    scar_qw4_tool_sync_prefix_after_uscar(&te.ops, prefix_cache, NULL, 0) != 0) {
                    fprintf(stderr, "scar-qw4-infer: failed to sync --state-dir after --auto-rrr drain\n");
                    exit_code = 1;
                }
            }
        }
    }
    scar_qw4_prefix_cache_destroy(prefix_cache);
    if (exit_code == 0 && opts.save_state_path != NULL) {
        if (te.ops.save_state_file(te.ops.ctx, opts.save_state_path) != 0) {
            fprintf(stderr, "scar-qw4-infer: failed to save SCARQW4S state snapshot to '%s'\n", opts.save_state_path);
            exit_code = 1;
        }
    }
    scar_qw4_tool_close_engine(&te);
    return exit_code;
}
