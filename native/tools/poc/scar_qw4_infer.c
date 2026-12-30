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
        ScarQw4SelfTestEnvGuard env_guard;
        scar_qw4_tool_selftest_env_clear(&env_guard);

        ScarQw4MetalEngine* mtl = NULL;
        int m_open_rc = scar_qw4_metal_open(p_model, NULL, NULL, p_uscar, &cfg, &mtl);
        scar_qw4_tool_selftest_env_restore(&env_guard);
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

    /* Wave S2 (B6) + Wave L3: Single-source CLI sane-defaults (1024 slots / 0.99995 decay), opt-out flags & auto-elastic */
    {
        ScarQw4ToolOpts o_def;
        scar_qw4_tool_opts_init(&o_def);
        if (o_def.cfg.ring_fp16 != 1 || o_def.cfg.biorth_fp16 != 1 ||
            o_def.cfg.ring_elastic != 1 || o_def.think_cycle_brake != 1 ||
            o_def.cfg.reactive_anti_loop != 0 || o_def.ring_elastic_set != 0 ||
            o_def.cfg.biorth_slots != SCAR_QW4_DEFAULT_CLI_BIORTH_SLOTS ||
            fabsf(o_def.cfg.sal_decay - SCAR_QW4_DEFAULT_CLI_SAL_DECAY_F32) > 1.0e-7f) {
            fprintf(stderr, "scar-qw4-infer --self-test: Wave S2/L3 sane CLI defaults mismatch\n");
            goto cleanup;
        }
        const char* neg_flags[7] = {
            "--no-ring-fp16", "--no-biorth-fp16", "--no-ring-elastic",
            "--no-think-cycle-brake", "--think-cycle-brake",
            "--reactive-anti-loop", "--no-reactive-anti-loop"
        };
        for (size_t fi = 0u; fi < 7u; ++fi) {
            ScarQw4ToolOpts o_f;
            scar_qw4_tool_opts_init(&o_f);
            /* Pre-invert target fields that already match defaults so toggle assertions are non-vacuous */
            if (fi == 4u) o_f.think_cycle_brake = 0;
            if (fi == 6u) o_f.cfg.reactive_anti_loop = 1;
            char* fargv[2] = { (char*)"scar-qw4-infer", (char*)neg_flags[fi] };
            int idx = 1;
            int prc = scar_qw4_tool_parse_common_opt("scar-qw4-infer:", 2, fargv, &idx, &o_f);
            if (prc != 1 || o_f.non_selftest_opt_set != 1) {
                fprintf(stderr, "scar-qw4-infer --self-test: parse failed for %s\n", neg_flags[fi]);
                goto cleanup;
            }
            if ((fi == 0u && o_f.cfg.ring_fp16 != 0) ||
                (fi == 1u && o_f.cfg.biorth_fp16 != 0) ||
                (fi == 2u && (o_f.cfg.ring_elastic != 0 || o_f.ring_elastic_set != 1)) ||
                (fi == 3u && o_f.think_cycle_brake != 0) ||
                (fi == 4u && o_f.think_cycle_brake != 1) ||
                (fi == 5u && o_f.cfg.reactive_anti_loop != 1) ||
                (fi == 6u && o_f.cfg.reactive_anti_loop != 0)) {
                fprintf(stderr, "scar-qw4-infer --self-test: flag state mismatch for %s\n", neg_flags[fi]);
                goto cleanup;
            }
        }
        /* Small-ring default auto-elastic fallback (ring_len=8 < 16) vs explicit --ring-elastic fail-closed */
        ScarQw4ToolOpts o_small;
        scar_qw4_tool_opts_init(&o_small);
        o_small.model_path       = p_model;
        o_small.backend_str      = "cpu";
        o_small.cfg.ring_len     = 8u;
        o_small.cfg.biorth_slots = 4u;
        o_small.cfg.sink_len     = 2u;
        ScarQw4ToolEngine te_small;
        memset(&te_small, 0, sizeof(te_small));
        if (scar_qw4_tool_open_engine("scar-qw4-infer:", &o_small, &te_small) != 0) {
            fprintf(stderr, "scar-qw4-infer --self-test: auto-elastic small-ring fallback failed\n");
            goto cleanup;
        }
        ScarQw4ModelInfo info_small;
        memset(&info_small, 0, sizeof(info_small));
        (void)te_small.ops.get_info(te_small.ops.ctx, &info_small);
        scar_qw4_tool_close_engine(&te_small);
        if (info_small.ring_elastic != 0u || info_small.ring_fp16 != 1u || info_small.biorth_fp16 != 1u) {
            fprintf(stderr, "scar-qw4-infer --self-test: auto-elastic small-ring info mismatch\n");
            goto cleanup;
        }
        o_small.ring_elastic_set = 1;
        if (scar_qw4_tool_open_engine("scar-qw4-infer:", &o_small, &te_small) == 0) {
            scar_qw4_tool_close_engine(&te_small);
            fprintf(stderr, "scar-qw4-infer --self-test: explicit --ring-elastic on ring_len=8 MUST fail closed\n");
            goto cleanup;
        }
    }

    if (scar_qw4_agent_gates_selftest() != 0) goto cleanup;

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
        "  --model <path>            SCARQW41 model manifest (required unless --self-test)\n"
        "  --bpe <path>              Optional SCARBPE1 binary tokenizer (zero JSON)\n"
        "  --prompt <utf8>           Prompt text (encoded via SCARBPE1 or byte fallback)\n"
        "  --prompt-file <path>      Read UTF-8 prompt from regular file [1B..16MiB] (Law-10 O_NOFOLLOW)\n"
        "  --prompt-tokens <csv>     Explicit comma-separated uint32 token IDs\n"
        "  --max-tokens <u32>        Maximum tokens to generate (default: 16)\n"
        "  --bench-o1 <steps>        Run N-step O(1) streaming benchmark (verifies delta_bytes==0)\n"
        "  --bench-prefill <tokens>  Run N-token batched prompt prefill benchmark (verifies delta_bytes==0)\n"
        "  --agent-gates <sel>       Run sovereign Daily Agentic Intelligence Gates (core|long|all|G01..G10)\n"
        "  --long-tokens <256..65536> Horizon token target for G09/G10 under --agent-gates (default: 16384)\n"
        "  --agent-seed <u32>        Deterministic permutation seed for --agent-gates (default: 0)\n"
        "  --verbose                 Print full visible output even for PASS gates under --agent-gates\n"
        "  --collect-calib <path>    Collect empirical MoE channel RMS & router mass over prompt (<=8192 toks) -> SCARQW4C\n"
        "  --gdpr-wipe <hex64>       Execute live <1 ms GDPR 0x00 wipe on attached .uscar v2\n"
    );
    scar_qw4_tool_print_common_opts(stdout);
    printf("  -h, --help                Show this help\n");
}

typedef struct {
    const ScarBpeView* bpe;
    uint8_t*           gen_audit;
    size_t             gen_audit_cap;
    size_t*            gen_audit_len;
} InferEmitCtx;

static int infer_on_gen_token(
    uint32_t tok,
    const uint8_t* bytes_opt,
    uint32_t len,
    int is_brake_close,
    const ScarQw4StepMetrics* pred_m,
    void* user_ctx
) {
    (void)pred_m;
    InferEmitCtx* ctx = (InferEmitCtx*)user_ctx;
    if (ctx == NULL) return -1;
    if (ctx->bpe != NULL) {
        if (bytes_opt != NULL) {
            if (len > 0u) {
                (void)fwrite(bytes_opt, 1u, len, stdout);
                if (*ctx->gen_audit_len < ctx->gen_audit_cap) {
                    const size_t avail = ctx->gen_audit_cap - *ctx->gen_audit_len;
                    const size_t cpy   = ((size_t)len < avail) ? (size_t)len : avail;
                    memcpy(ctx->gen_audit + *ctx->gen_audit_len, bytes_opt, cpy);
                    *ctx->gen_audit_len += cpy;
                }
            }
        } else if (!is_brake_close) {
            printf(" [%u]", tok);
        }
    } else {
        printf(" %u", tok);
        if (*ctx->gen_audit_len < ctx->gen_audit_cap) {
            ctx->gen_audit[(*ctx->gen_audit_len)++] = (uint8_t)(tok & 0xFFu);
        }
    }
    (void)fflush(stdout);
    return 0;
}

int main(int argc, char** argv) {
    ScarQw4ToolOpts opts;
    scar_qw4_tool_opts_init(&opts);

    const char* prompt_str  = NULL;
    const char* prompt_csv  = NULL;
    const char* collect_calib_path = NULL;
    const char* agent_gates_sel    = NULL;
    uint32_t max_tokens     = 16u;
    int      max_tokens_set = 0;
    uint32_t long_tokens    = 0u;
    uint32_t agent_seed     = 0u;
    int      agent_seed_set = 0;
    int      verbose_flag   = 0;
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
            max_tokens_set = 1;
        } else if (strcmp(a, "--bench-o1") == 0) {
            if (++i >= argc || scar_cli_parse_u32_bounded("scar-qw4-infer:", "--bench-o1", argv[i], 1u, 10000000u, &bench_steps) != 0) return 1;
        } else if (strcmp(a, "--bench-prefill") == 0) {
            if (++i >= argc || scar_cli_parse_u32_bounded("scar-qw4-infer:", "--bench-prefill", argv[i], 1u, 10000000u, &bench_prefill) != 0) return 1;
        } else if (strcmp(a, "--agent-gates") == 0) {
            if (++i >= argc || argv[i][0] == '\0') { fprintf(stderr, "scar-qw4-infer: missing value for --agent-gates\n"); return 1; }
            agent_gates_sel = argv[i];
        } else if (strcmp(a, "--long-tokens") == 0) {
            if (++i >= argc || scar_cli_parse_u32_bounded("scar-qw4-infer:", "--long-tokens", argv[i], 256u, 65536u, &long_tokens) != 0) return 1;
        } else if (strcmp(a, "--agent-seed") == 0) {
            if (++i >= argc || scar_cli_parse_u32_bounded("scar-qw4-infer:", "--agent-seed", argv[i], 0u, UINT32_MAX, &agent_seed) != 0) return 1;
            agent_seed_set = 1;
        } else if (strcmp(a, "--verbose") == 0) {
            verbose_flag = 1;
        } else if (strcmp(a, "--collect-calib") == 0) {
            if (scar_cli_parse_path_arg("scar-qw4-infer:", "--collect-calib", argc, argv, &i, &collect_calib_path) != 0) return 1;
        } else if (strcmp(a, "--gdpr-wipe") == 0) {
            if (++i >= argc || qw4_parse_hex_u64_strict("--gdpr-wipe", argv[i], &gdpr_hash) != 0) return 1;
            do_gdpr_wipe = 1;
        } else {
            fprintf(stderr, "scar-qw4-infer: unknown option '%s'\n", a);
            return 1;
        }
        opts.non_selftest_opt_set = 1;
    }

    if (opts.do_self_test) {
        if (opts.non_selftest_opt_set) {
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
    if ((long_tokens > 0u || agent_seed_set || verbose_flag) && agent_gates_sel == NULL) {
        fprintf(stderr, "scar-qw4-infer: --long-tokens/--agent-seed/--verbose require --agent-gates <sel>\n");
        return 1;
    }
    if (agent_gates_sel != NULL) {
        if (!scar_qw4_agent_gates_selector_valid(agent_gates_sel)) {
            fprintf(stderr, "scar-qw4-infer: invalid --agent-gates selector '%s' (expected core|long|all|G01..G10)\n",
                    agent_gates_sel);
            return 1;
        }
        if (prompt_str != NULL || opts.prompt_file_path != NULL || prompt_csv != NULL ||
            bench_steps > 0u || bench_prefill > 0u || collect_calib_path != NULL ||
            do_gdpr_wipe || opts.load_state_path != NULL || opts.save_state_path != NULL ||
            opts.state_dir != NULL || opts.uscar_create != 0) {
            fprintf(stderr, "scar-qw4-infer: --agent-gates cannot be combined with prompt/bench/calib/gdpr/state/uscar-create options\n");
            return 1;
        }
        if (opts.auto_rrr_drain != 0 && opts.uscar_path != NULL) {
            fprintf(stderr, "scar-qw4-infer: --agent-gates --auto-rrr uses an isolated ephemeral .uscar v2 and cannot be combined with --uscar <path>\n");
            return 1;
        }
        if (opts.bpe_path == NULL || opts.bpe_path[0] == '\0') {
            fprintf(stderr, "scar-qw4-infer: --agent-gates requires --bpe <path>\n");
            return 1;
        }
        if (max_tokens_set && (max_tokens == 0u || max_tokens > SCAR_QW4_AGENT_HARD_MAX_TOKENS)) {
            fprintf(stderr, "scar-qw4-infer: --max-tokens under --agent-gates must be in [1..%u]\n",
                    (unsigned)SCAR_QW4_AGENT_HARD_MAX_TOKENS);
            return 1;
        }
        if (!opts.temp_set)         opts.temp         = 0.0f;
        if (!opts.ring_profile_set) opts.ring_profile = SCAR_QW4_RING_PROFILE_AGENT_PRO;
        if (!opts.think_budget_set) {
            uint32_t def_tb = 384u;
            if (max_tokens_set) {
                def_tb = (max_tokens < 64u) ? 0u : scar_qw4_effective_think_budget(def_tb, max_tokens);
            }
            opts.think_budget = def_tb;
        } else if (max_tokens_set && opts.think_budget > 0u && max_tokens < opts.think_budget + 64u) {
            fprintf(stderr, "scar-qw4-infer: --max-tokens (%u) must be >= --think-budget (%u) + 64 under --agent-gates\n",
                    max_tokens, opts.think_budget);
            return 1;
        }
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

    char ephemeral_uscar_path[512];
    ephemeral_uscar_path[0] = '\0';
    int ephemeral_uscar_active = 0;
    if (agent_gates_sel != NULL && opts.auto_rrr_drain != 0) {
        if (scar_qw4_tool_create_ephemeral_uscar_for_model(
                "scar-qw4-infer:", opts.model_path, "scar_qw4_ag_rrr", agent_seed,
                ephemeral_uscar_path, sizeof(ephemeral_uscar_path)) != 0) {
            free(prompt_file_buf);
            return 1;
        }
        opts.uscar_path = ephemeral_uscar_path;
        ephemeral_uscar_active = 1;
    }

    ScarQw4ToolEngine te;
    if (scar_qw4_tool_open_engine("scar-qw4-infer:", &opts, &te) != 0) {
        free(prompt_file_buf);
        if (ephemeral_uscar_active) (void)unlink(ephemeral_uscar_path);
        return 1;
    }

    ScarQw4ModelInfo info;
    memset(&info, 0, sizeof(info));
    (void)te.ops.get_info(te.ops.ctx, &info);
    const ScarBpeView* bpe = te.ops.get_bpe(te.ops.ctx);
    const uint32_t eff_ring_len = scar_qw4_tool_effective_ring_len(&opts);

    int banner_printed = 0;
#ifdef SCAR_HAS_METAL
    if (te.use_metal) {
        ScarQw4MetalLruStats lru_st;
        memset(&lru_st, 0, sizeof(lru_st));
        (void)scar_qw4_metal_get_lru_stats(te.mtl_eng, &lru_st);
        if (lru_st.enabled != 0u) {
            printf("[scar-qw4-infer] backend=metal-moe-lru windows=%zu zc_dense=1 wired_mb=%.1f/%.1f lru_pool_mb=%.1f lru_slots=%u pools=%u d_model=%u layers=%u (dn=%u scache=%u moe=%u hc=%u) vocab=%u ring_len=%u biorth=%u kb=%u sink=%u rf16=%u bf16=%u el=%u state_bytes=%llu\n",
                   scar_qw4_metal_window_count(te.mtl_eng),
                   (double)lru_st.wired_zc_bytes / (1024.0 * 1024.0),
                   (double)lru_st.file_bytes / (1024.0 * 1024.0),
                   (double)lru_st.pool_bytes / (1024.0 * 1024.0),
                   lru_st.pool_slots, lru_st.num_pools,
                   info.d_model, info.num_layers, info.deltanet_layers, info.scache_layers,
                   info.moe_layers, info.hc_count, info.vocab_size, eff_ring_len, opts.cfg.biorth_slots, info.biorth_buckets, opts.cfg.sink_len,
                   info.ring_fp16, info.biorth_fp16, info.ring_elastic,
                   (unsigned long long)te.ops.state_bytes(te.ops.ctx));
        } else {
            printf("[scar-qw4-infer] backend=metal-zc windows=%zu zc=%d wired_mb=%.1f/%.1f d_model=%u layers=%u (dn=%u scache=%u moe=%u hc=%u) vocab=%u ring_len=%u biorth=%u kb=%u sink=%u rf16=%u bf16=%u el=%u state_bytes=%llu\n",
                   scar_qw4_metal_window_count(te.mtl_eng), scar_qw4_metal_is_zero_copy(te.mtl_eng),
                   (double)lru_st.wired_zc_bytes / (1024.0 * 1024.0),
                   (double)lru_st.file_bytes / (1024.0 * 1024.0),
                   info.d_model, info.num_layers, info.deltanet_layers, info.scache_layers,
                   info.moe_layers, info.hc_count, info.vocab_size, eff_ring_len, opts.cfg.biorth_slots, info.biorth_buckets, opts.cfg.sink_len,
                   info.ring_fp16, info.biorth_fp16, info.ring_elastic,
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
        printf("[scar-qw4-infer] backend=cuda dev=%d sm_%d%d weights_mb=%.1f vram_free_mb=%.1f/%.1f d_model=%u layers=%u (dn=%u scache=%u moe=%u hc=%u) vocab=%u ring_len=%u biorth=%u kb=%u sink=%u rf16=%u bf16=%u el=%u state_bytes=%llu\n",
               cu_st.device_id, cu_st.cc_major, cu_st.cc_minor,
               (double)cu_st.vram_weights_bytes / (1024.0 * 1024.0),
               (double)cu_st.vram_free_bytes / (1024.0 * 1024.0),
               (double)cu_st.vram_total_bytes / (1024.0 * 1024.0),
               info.d_model, info.num_layers, info.deltanet_layers, info.scache_layers,
               info.moe_layers, info.hc_count, info.vocab_size, eff_ring_len, opts.cfg.biorth_slots, info.biorth_buckets, opts.cfg.sink_len,
               info.ring_fp16, info.biorth_fp16, info.ring_elastic,
               (unsigned long long)te.ops.state_bytes(te.ops.ctx));
        (void)fflush(stdout);
        banner_printed = 1;
    }
#endif
    if (!banner_printed) {
        printf("[scar-qw4-infer] backend=c99 d_model=%u layers=%u (dn=%u scache=%u moe=%u hc=%u) vocab=%u ring_len=%u biorth=%u kb=%u sink=%u rf16=%u bf16=%u el=%u state_bytes=%llu\n",
               info.d_model, info.num_layers, info.deltanet_layers, info.scache_layers,
               info.moe_layers, info.hc_count, info.vocab_size, eff_ring_len, opts.cfg.biorth_slots, info.biorth_buckets, opts.cfg.sink_len,
               info.ring_fp16, info.biorth_fp16, info.ring_elastic,
               (unsigned long long)te.ops.state_bytes(te.ops.ctx));
    }
    if (agent_gates_sel == NULL &&
        (opts.ring_profile == SCAR_QW4_RING_PROFILE_AGENT || opts.ring_profile == SCAR_QW4_RING_PROFILE_AGENT_PRO)) {
        fprintf(stderr,
                "scar-qw4-infer: advisory: --ring-profile %s reserves multi-role banks (tool/diag/goal) that unstructured CLI prompts do not populate (routing all prompt tokens to Bank 0); prefer --ring-profile think for CLI or scar-qw4-serve for structured messages[] routing.\n",
                (opts.ring_profile == SCAR_QW4_RING_PROFILE_AGENT_PRO) ? "agent-pro" : "agent");
    }

    int exit_code = 0;
    ScarQw4PrefixCache* prefix_cache = NULL;

    if (agent_gates_sel != NULL) {
        ScarQw4AgentGatesOpts aopts;
        memset(&aopts, 0, sizeof(aopts));
        aopts.selector          = agent_gates_sel;
        aopts.long_tokens       = long_tokens;
        aopts.max_tokens_ovr    = max_tokens_set ? max_tokens : 0u;
        aopts.think_budget      = opts.think_budget;
        aopts.spec_draft        = opts.spec_draft;
        aopts.seed              = agent_seed;
        aopts.think_cycle_brake = opts.think_cycle_brake;
        aopts.verbose           = verbose_flag;
        aopts.auto_rrr_drain    = opts.auto_rrr_drain;
        aopts.base_inv_temp     = scar_qw4_map_temp_to_tsallis_inv_temp(opts.temp);
        aopts.base_vacuum_kappa = opts.cfg.vacuum_kappa;
        aopts.base_anti_loop    = opts.cfg.anti_loop_pen;
        exit_code = scar_qw4_run_agent_gates(&te.ops, &info, &aopts);
        goto done;
    }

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
        uint64_t total_uscar_hits = 0ULL;

        if (prefix_cache != NULL) {
            if (prompt_len > (size_t)SCAR_QW4_STATE_MAX_STEP_IDX) {
                fprintf(stderr, "scar-qw4-infer: prompt length %zu exceeds SCARQW4S step bound\n", prompt_len);
                free(prompt_ids);
                exit_code = 1;
                goto done;
            }
            const int need_routes = (info.num_ring_banks >= 2u) ? 1 : 0;
            const int need_tags   = scar_qw4_banks_have_supersede(info.ring_banks, info.num_ring_banks);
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
            ScarQw4ToolPrefillRrrCtx rrr_ctx;
            memset(&rrr_ctx, 0, sizeof(rrr_ctx));
            rrr_ctx.cache_opt   = prefix_cache;
            rrr_ctx.log_tag_opt = "[scar-qw4-infer]";
            const int mid_cached_rrr = (opts.auto_rrr_drain && info.has_uscar && te.ops.uscar_drain_biorth != NULL) ? 1 : 0;
            int pf_rc = scar_qw4_cached_prefill_routed_ex(
                &te.ops, prefix_cache, prompt_ids, p_routes, p_tags,
                (uint32_t)prompt_len, 0u, 0u,
                mid_cached_rrr ? SCAR_QW4_AUTO_RRR_PREFILL_STRIDE : 0u,
                mid_cached_rrr ? scar_qw4_tool_prefill_rrr_hook : NULL,
                mid_cached_rrr ? &rrr_ctx : NULL,
                &pf_res);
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
            total_uscar_hits   = pf_res.total_uscar_hits;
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
                    ScarQw4StepMetrics chunk_m;
                    memset(&chunk_m, 0, sizeof(chunk_m));
                    if (te.ops.prefill_tokens(te.ops.ctx, prompt_ids + prefix_done, chunk_len,
                                              SCAR_QW4_STEP_SKIP_READOUT, NULL, &chunk_m) != 0) {
                        free(prompt_ids);
                        exit_code = 1;
                        goto done;
                    }
                    total_uscar_hits += chunk_m.batch_uscar_hits;
                    prefix_done += (size_t)chunk_len;
                    if (mid_prefill_rrr &&
                        (prefix_done < prefix_total || prefix_total >= (size_t)SCAR_QW4_AUTO_RRR_PREFILL_STRIDE)) {
                        ScarQw4ToolPrefillRrrCtx uncached_rrr;
                        memset(&uncached_rrr, 0, sizeof(uncached_rrr));
                        uncached_rrr.log_tag_opt = "[scar-qw4-infer]";
                        if (scar_qw4_tool_prefill_rrr_hook(&te.ops, (uint32_t)prefix_done, &uncached_rrr) != 0) {
                            fprintf(stderr, "scar-qw4-infer: mid-prefill --auto-rrr Biorth -> .uscar v2 drain failed at tok %zu\n",
                                    prefix_done);
                            free(prompt_ids);
                            exit_code = 1;
                            goto done;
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
            total_uscar_hits += (uint64_t)last_m.uscar_hits;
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

        ScarQw4RingBankRoles infer_roles;
        scar_qw4_ring_bank_roles(info.num_ring_banks, info.ring_banks, &infer_roles);
        ScarQw4LiveThinkRouter infer_think_rt;
        scar_qw4_live_think_router_init(&infer_think_rt, &infer_roles, (bpe != NULL) ? 1 : 0);
        const uint32_t eff_infer_tb = scar_qw4_effective_think_budget(opts.think_budget, max_tokens);
        scar_qw4_live_think_router_configure_brake(&infer_think_rt, eff_infer_tb, opts.think_cycle_brake, (bpe != NULL) ? 1 : 0);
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
        if (opts.spec_draft > 0u) {
            drafter = scar_qw4_token_drafter_create();
            if (drafter == NULL) {
                scar_qw4_live_think_router_wipe_ephemeral(&infer_think_rt, &te.ops);
                free(prompt_ids);
                exit_code = 1;
                goto done;
            }
            scar_qw4_token_drafter_set_ssd_mode(drafter, (info.moe_lru_active != 0u) ? 1 : 0);
            scar_qw4_token_drafter_push_batch(drafter, prompt_ids, prompt_len);
        }
        InferEmitCtx emit_ctx;
        emit_ctx.bpe           = bpe;
        emit_ctx.gen_audit     = gen_audit;
        emit_ctx.gen_audit_cap = sizeof(gen_audit);
        emit_ctx.gen_audit_len = &gen_audit_len;

        ScarQw4ToolGenParams gp;
        memset(&gp, 0, sizeof(gp));
        gp.ops          = &te.ops;
        gp.bpe_opt      = bpe;
        gp.think_rt     = &infer_think_rt;
        gp.drafter_opt  = drafter;
        gp.max_tokens   = max_tokens;
        gp.spec_draft   = opts.spec_draft;
        gp.init_metrics = last_m;
        gp.on_token     = infer_on_gen_token;
        gp.user_ctx     = &emit_ctx;

        ScarQw4ToolGenStats gst;
        int gen_rc = scar_qw4_tool_generate_loop(&gp, &gst);
        scar_qw4_token_drafter_destroy(drafter);
        if (gen_rc != 0) {
            free(prompt_ids);
            exit_code = 1;
            goto done;
        }
        if (gst.vacuum_hit != 0u) {
            printf(" <VACUUM:0xFFFFFFFF>");
            (void)fflush(stdout);
        }
        last_m            = gst.last_metrics;
        total_uscar_hits += gst.total_uscar_hits;
        uint32_t gen_tokens = gst.gen_tokens;
        double   dec_ms     = gst.decode_ms;
        double   dec_tps    = (gen_tokens > 0u && dec_ms > 0.0) ? ((double)gen_tokens * 1000.0 / dec_ms) : 0.0;
        double   m8_sum     = gst.m8_sum;
        float    m8_min     = gst.m8_min;
        uint32_t m8_cnt     = gst.m8_cnt;
        ScarQw4SpecStats spec_stats = gst.spec_stats;
        uint32_t lcs_prompt = (prompt_audit_len > 0u && gen_audit_len > 0u)
            ? scar_forensic_longest_common_substring_c99(prompt_audit, prompt_audit_len, gen_audit, gen_audit_len)
            : 0u;
        size_t half_g = gen_audit_len >> 1;
        uint32_t lcs_self = (half_g > 0u)
            ? scar_forensic_longest_common_substring_c99(gen_audit, half_g, gen_audit + half_g, gen_audit_len - half_g)
            : 0u;
        double m8_mean = (m8_cnt > 0u) ? (m8_sum / (double)m8_cnt) : 0.0;
        printf("\n[scar-qw4-infer] done delta_bytes=%lld support=%u max_prob=%.4f m8=%.4f min_m8=%.4f mean_m8=%.4f uscar_hits=%llu lcs_prompt=%u lcs_self=%u prefill_tok=%zu prefill_ms=%.1f prefill_tps=%.2f decode_tok=%u decode_ms=%.1f decode_tps=%.2f",
               (long long)last_m.delta_bytes, last_m.support_size, last_m.max_prob, last_m.cap_margin_m8,
               (double)m8_min, m8_mean, (unsigned long long)total_uscar_hits, lcs_prompt, lcs_self, prompt_len, prefill_ms, prefill_tps,
               gen_tokens, dec_ms, dec_tps);
        if (opts.spec_draft > 0u) {
            double acc_pct = (spec_stats.drafted_tokens > 0ULL)
                ? (100.0 * (double)spec_stats.accepted_drafts / (double)spec_stats.drafted_tokens) : 0.0;
            printf(" spec(rounds=%llu seq_fallback=%llu drafted=%llu accepted=%llu rate=%.1f%% fallback=%llu)",
                   (unsigned long long)spec_stats.spec_rounds,
                   (unsigned long long)spec_stats.seq_fallback_rounds,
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
    if (exit_code == 0 && opts.auto_rrr_drain && agent_gates_sel == NULL) {
        if (!info.has_uscar || te.ops.uscar_drain_biorth == NULL) {
            fprintf(stderr, "scar-qw4-infer: --auto-rrr requires an attached --uscar <path>\n");
            exit_code = 1;
        } else {
            uint32_t drained_obs = 0u;
            uint64_t drained_hash = 0ULL;
            int drc = scar_qw4_tool_run_auto_rrr_drain(
                &te.ops, prefix_cache, NULL, 0,
                &drained_obs, &drained_hash, NULL);
            if (drc > 0 || drc == -2) {
                printf("[scar-qw4-infer] auto_rrr_drain hash=0x%016llx obs=%u\n",
                       (unsigned long long)drained_hash, drained_obs);
            }
            if (drc < 0) {
                fprintf(stderr, "scar-qw4-infer: %s\n",
                        (drc == -2) ? "failed to sync --state-dir after --auto-rrr drain"
                                    : "--auto-rrr Biorth -> .uscar v2 drain failed");
                exit_code = 1;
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
    if (ephemeral_uscar_active && ephemeral_uscar_path[0] != '\0') {
        (void)unlink(ephemeral_uscar_path);
    }
    return exit_code;
}
