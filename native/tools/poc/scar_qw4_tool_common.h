/*
 * native/tools/scar_qw4_tool_common.h
 *
 * Single-Source Internal Helper Shared by scar-qw4-infer & scar-qw4-serve:
 *   - Common QW4 CLI options parser (Law-10 fail-closed via scar_cli_args.h)
 *   - Backend-agnostic engine opener/closer populating ScarQw4BackendOps
 *   - Deterministic Zero-Gaussian synthetic mini SCARQW41 + SCARBPE1 + .uscar v2
 *     self-test fixture builder (atomic writers only, zero truncating overwrite)
 */

#ifndef SCAR_QW4_TOOL_COMMON_H
#define SCAR_QW4_TOOL_COMMON_H

/* Ensure POSIX.1-2008 setenv()/unsetenv() declarations under strict Linux glibc -std=c11. */
#if !defined(_POSIX_C_SOURCE) || _POSIX_C_SOURCE < 200809L
#undef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif

#include "scar_qw4_agent.h"
#include "scar_qw4_internal.h"
#include "scar_cli_args.h"
#include "scar_codec_internal.h"

#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

/* Wave S2 (B6.1) / Wave U1: Single-source default <think> token budget for scar-qw4-serve (512-tok visible reserve
 * under default max_tokens=2048; overridable via --think-budget 0|<N>). */
#define SCAR_QW4_DEFAULT_SERVE_THINK_BUDGET 1536u

typedef struct {
    const char*         model_path;
    const char*         engram_path;
    const char*         bpe_path;
    const char*         uscar_path;
    const char*         backend_str;
    const char*         load_state_path;
    const char*         save_state_path;
    const char*         prompt_file_path;
    const char*         state_dir;
    ScarQw4EngineConfig cfg;
    ScarQw4RingProfile  ring_profile;
    uint32_t            think_budget;
    uint32_t            spec_draft;
    uint32_t            disk_cache_entries;
    uint32_t            disk_cache_mb;
    uint32_t            prefix_stride;
    float               temp;
    int                 do_self_test;
    int                 non_selftest_opt_set;
    int                 uscar_create;
    int                 auto_rrr_drain;
    int                 biorth_buckets_set;
    int                 ring_len_set;
    int                 think_cycle_brake;
    int                 ring_elastic_set;
    int                 temp_set;
    int                 ring_profile_set;
    int                 think_budget_set;
    int                 spec_draft_set;
    int                 auto_state_dir_uscar; /* Wave 1B-A: opt-in co-located <state-dir>/memory.uscar when --uscar omitted (default 1 in serve, 0 in infer) */
} ScarQw4ToolOpts;

/* Wave 2M-2 DRY: Single-source effective CLI ring_len. Preserves exact 512 default for single-bank & explicit
 * programmatic overrides (e.g. scar-qw4-serve --self-test ring_len=64), while scaling multi-bank CLI profiles
 * (think/agent/agent-pro) to 1280 so Bank 0 never shrinks below single-bank context when --ring-len is omitted. */
static inline uint32_t scar_qw4_tool_effective_ring_len(const ScarQw4ToolOpts* o) {
    if (o == NULL) return SCAR_QW4_DEFAULT_CLI_RING_LEN;
    if (!o->ring_len_set &&
        o->cfg.ring_len == SCAR_QW4_DEFAULT_CLI_RING_LEN &&
        o->ring_profile != SCAR_QW4_RING_PROFILE_SINGLE) {
        return SCAR_QW4_DEFAULT_CLI_MULTI_BANK_RING_LEN;
    }
    return o->cfg.ring_len;
}

static inline void scar_qw4_tool_opts_init(ScarQw4ToolOpts* o) {
    memset(o, 0, sizeof(*o));
    scar_qw4_default_engine_config(&o->cfg);
    /* Single-source CLI defaults (Wave S2 B6.1 + Wave L3): fast header/Law-1 open (full multi-GB payload CRC opt-in
     * via --verify-crc), high-horizon 2^E FP16 + Elastic SCache + 1024-slot (kb=2x512) / 0.99995 decay (proven 4/4
     * 100% PASS on 8K/16K/32K+ at 115 MiB O(1) state, 0 swaps) and decoupled <think> MDL cycle brake ON by default
     * (library scar_qw4_default_engine_config remains untouched!). */
    o->cfg.verify_crc         = 0;
    o->cfg.ring_len           = SCAR_QW4_DEFAULT_CLI_RING_LEN;
    o->cfg.biorth_slots       = SCAR_QW4_DEFAULT_CLI_BIORTH_SLOTS;
    o->cfg.sal_decay          = SCAR_QW4_DEFAULT_CLI_SAL_DECAY_F32;
    o->cfg.ring_fp16          = 1;
    o->cfg.biorth_fp16        = 1;
    o->cfg.ring_elastic       = 1;
    o->cfg.reactive_anti_loop = 0;
    o->think_cycle_brake      = 1;
    o->backend_str            = "auto";
    o->disk_cache_entries     = 16u;
    o->disk_cache_mb          = 4096u;
    o->prefix_stride          = SCAR_QW4_DEFAULT_PREFIX_STRIDE;
    o->temp                   = 1.0f;
}

/* Returns 1 if flag matched & parsed, 0 if not a common flag, -1 on parse error. */
static inline int scar_qw4_tool_parse_common_opt(
    const char* prog_tag,
    int argc,
    char** argv,
    int* io_idx,
    ScarQw4ToolOpts* o
) {
    const char* a = argv[*io_idx];
    if (strcmp(a, "--self-test") == 0) {
        o->do_self_test = 1;
        return 1;
    } else if (strcmp(a, "--verify-crc") == 0) {
        o->cfg.verify_crc = 1;
    } else if (strcmp(a, "--no-verify-crc") == 0) {
        o->cfg.verify_crc = 0;
    } else if (strcmp(a, "--state-dir") == 0) {
        if (scar_cli_parse_path_arg(prog_tag, "--state-dir", argc, argv, io_idx, &o->state_dir) != 0) return -1;
    } else if (strcmp(a, "--disk-cache-entries") == 0) {
        if (++(*io_idx) >= argc ||
            scar_cli_parse_u32_bounded(prog_tag, "--disk-cache-entries", argv[*io_idx], 0u,
                                       SCAR_QW4_DISK_PREFIX_CACHE_MAX_ENTRIES, &o->disk_cache_entries) != 0) {
            return -1;
        }
    } else if (strcmp(a, "--disk-cache-mb") == 0) {
        if (++(*io_idx) >= argc ||
            scar_cli_parse_u32_bounded(prog_tag, "--disk-cache-mb", argv[*io_idx], 0u,
                                       SCAR_QW4_DISK_PREFIX_CACHE_MAX_MB, &o->disk_cache_mb) != 0) {
            return -1;
        }
    } else if (strcmp(a, "--prefix-stride") == 0) {
        if (++(*io_idx) >= argc ||
            scar_cli_parse_u32_bounded(prog_tag, "--prefix-stride", argv[*io_idx], 0u,
                                       SCAR_QW4_PREFIX_CACHE_MAX_TOKENS, &o->prefix_stride) != 0) {
            return -1;
        }
        if (o->prefix_stride != 0u && o->prefix_stride < SCAR_QW4_MIN_PREFIX_STRIDE) {
            fprintf(stderr, "%s --prefix-stride must be 0 or in [%u..%u] (got %u)\n",
                    prog_tag, (unsigned)SCAR_QW4_MIN_PREFIX_STRIDE,
                    (unsigned)SCAR_QW4_PREFIX_CACHE_MAX_TOKENS, o->prefix_stride);
            return -1;
        }
    } else if (strcmp(a, "--model") == 0) {
        if (scar_cli_parse_path_arg(prog_tag, "--model", argc, argv, io_idx, &o->model_path) != 0) return -1;
    } else if (strcmp(a, "--engram") == 0) {
        if (scar_cli_parse_path_arg(prog_tag, "--engram", argc, argv, io_idx, &o->engram_path) != 0) return -1;
    } else if (strcmp(a, "--bpe") == 0) {
        if (scar_cli_parse_path_arg(prog_tag, "--bpe", argc, argv, io_idx, &o->bpe_path) != 0) return -1;
    } else if (strcmp(a, "--uscar") == 0) {
        if (scar_cli_parse_path_arg(prog_tag, "--uscar", argc, argv, io_idx, &o->uscar_path) != 0) return -1;
    } else if (strcmp(a, "--uscar-create") == 0) {
        o->uscar_create = 1;
    } else if (strcmp(a, "--auto-rrr") == 0) {
        o->auto_rrr_drain = 1;
    } else if (strcmp(a, "--no-auto-rrr") == 0) {
        o->auto_rrr_drain = 0;
    } else if (strcmp(a, "--load-state") == 0) {
        if (scar_cli_parse_path_arg(prog_tag, "--load-state", argc, argv, io_idx, &o->load_state_path) != 0) return -1;
    } else if (strcmp(a, "--save-state") == 0) {
        if (scar_cli_parse_path_arg(prog_tag, "--save-state", argc, argv, io_idx, &o->save_state_path) != 0) return -1;
    } else if (strcmp(a, "--backend") == 0) {
        if (++(*io_idx) >= argc) {
            fprintf(stderr, "%s missing value for --backend\n", prog_tag);
            return -1;
        }
        o->backend_str = argv[*io_idx];
        if (strcmp(o->backend_str, "auto") != 0 &&
            strcmp(o->backend_str, "metal") != 0 &&
            strcmp(o->backend_str, "cuda") != 0 &&
            strcmp(o->backend_str, "cpu") != 0) {
            fprintf(stderr, "%s --backend must be auto|metal|cuda|cpu (got '%s')\n", prog_tag, o->backend_str);
            return -1;
        }
    } else if (strcmp(a, "--ring-len") == 0) {
        if (++(*io_idx) >= argc ||
            scar_cli_parse_u32_bounded(prog_tag, "--ring-len", argv[*io_idx],
                                       SCAR_QW4_MIN_RING_LEN, SCAR_QW4_MAX_RING_LEN, &o->cfg.ring_len) != 0) {
            return -1;
        }
        o->ring_len_set = 1;
    } else if (strcmp(a, "--biorth-slots") == 0) {
        if (++(*io_idx) >= argc ||
            scar_cli_parse_u32_bounded(prog_tag, "--biorth-slots", argv[*io_idx],
                                       SCAR_QW4_MIN_BIORTH_SLOTS, SCAR_QW4_MAX_BIORTH_TOTAL_SLOTS, &o->cfg.biorth_slots) != 0) {
            return -1;
        }
    } else if (strcmp(a, "--biorth-buckets") == 0) {
        if (++(*io_idx) >= argc ||
            scar_cli_parse_u32_bounded(prog_tag, "--biorth-buckets", argv[*io_idx],
                                       1u, SCAR_QW4_MAX_BIORTH_BUCKETS, &o->cfg.biorth_buckets) != 0) {
            return -1;
        }
        if (!scar_core_qw4_biorth_buckets_valid(o->cfg.biorth_buckets)) {
            fprintf(stderr, "%s --biorth-buckets must be a power of 2 in [1, %u] (got %u)\n",
                    prog_tag, (unsigned)SCAR_QW4_MAX_BIORTH_BUCKETS, o->cfg.biorth_buckets);
            return -1;
        }
        o->biorth_buckets_set = 1;
    } else if (strcmp(a, "--sink-len") == 0) {
        if (++(*io_idx) >= argc ||
            scar_cli_parse_u32_bounded(prog_tag, "--sink-len", argv[*io_idx],
                                       0u, SCAR_QW4_MAX_SINK_LEN, &o->cfg.sink_len) != 0) {
            return -1;
        }
    } else if (strcmp(a, "--sal-decay") == 0) {
        if (++(*io_idx) >= argc ||
            scar_cli_parse_f32_bounded(prog_tag, "--sal-decay", argv[*io_idx],
                                       SCAR_QW4_SAL_DECAY_MIN_F32, SCAR_QW4_SAL_DECAY_MAX_F32,
                                       &o->cfg.sal_decay) != 0) {
            return -1;
        }
    } else if (strcmp(a, "--surp-thresh") == 0) {
        if (++(*io_idx) >= argc ||
            scar_cli_parse_f32_bounded(prog_tag, "--surp-thresh", argv[*io_idx],
                                       0.0f, 1.0f, &o->cfg.surp_thresh) != 0) {
            return -1;
        }
    } else if (strcmp(a, "--temp") == 0) {
        if (++(*io_idx) >= argc ||
            scar_cli_parse_f32_bounded(prog_tag, "--temp", argv[*io_idx], 0.0f, 1000.0f, &o->temp) != 0) {
            return -1;
        }
        o->temp_set = 1;
    } else if (strcmp(a, "--vacuum-kappa") == 0) {
        if (++(*io_idx) >= argc ||
            scar_cli_parse_f32_bounded(prog_tag, "--vacuum-kappa", argv[*io_idx], 0.0f, 1.0f, &o->cfg.vacuum_kappa) != 0) {
            return -1;
        }
    } else if (strcmp(a, "--anti-loop") == 0) {
        if (++(*io_idx) >= argc ||
            scar_cli_parse_f32_nonneg(prog_tag, "--anti-loop", argv[*io_idx], &o->cfg.anti_loop_pen) != 0) {
            return -1;
        }
    } else if (strcmp(a, "--so2-phase") == 0) {
        if (++(*io_idx) >= argc ||
            scar_cli_parse_u32_bounded(prog_tag, "--so2-phase", argv[*io_idx], 0u, SCAR_QW4_MAX_HEAD_DIM, &o->cfg.so2_phase_dim) != 0) {
            return -1;
        }
        if (o->cfg.so2_phase_dim != 0u && (o->cfg.so2_phase_dim & (SCAR_PROPER_TIME_BLOCK_DIM - 1u)) != 0u) {
            fprintf(stderr, "%s --so2-phase must be 0 or a multiple of 64 (got %u)\n", prog_tag, o->cfg.so2_phase_dim);
            return -1;
        }
    } else if (strcmp(a, "--ring-beta") == 0) {
        if (++(*io_idx) >= argc ||
            scar_cli_parse_f32_bounded(prog_tag, "--ring-beta", argv[*io_idx], 1.0e-4f,
                                       SCAR_QW4_SCACHE_RING_BETA_MAX_F32, &o->cfg.scache_ring_beta) != 0) {
            return -1;
        }
    } else if (strcmp(a, "--ring-profile") == 0) {
        if (++(*io_idx) >= argc ||
            scar_qw4_parse_ring_profile_str(argv[*io_idx], &o->ring_profile) != 0) {
            fprintf(stderr, "%s --ring-profile must be single|think|agent|agent-pro (got '%s')\n",
                    prog_tag, (*io_idx < argc) ? argv[*io_idx] : "(missing)");
            return -1;
        }
        o->ring_profile_set = 1;
    } else if (strcmp(a, "--ring-fp16") == 0) {
        o->cfg.ring_fp16 = 1;
    } else if (strcmp(a, "--no-ring-fp16") == 0) {
        o->cfg.ring_fp16 = 0;
    } else if (strcmp(a, "--biorth-fp16") == 0) {
        o->cfg.biorth_fp16 = 1;
    } else if (strcmp(a, "--no-biorth-fp16") == 0) {
        o->cfg.biorth_fp16 = 0;
    } else if (strcmp(a, "--ring-elastic") == 0) {
        o->cfg.ring_elastic = 1;
        o->ring_elastic_set = 1;
    } else if (strcmp(a, "--no-ring-elastic") == 0) {
        o->cfg.ring_elastic = 0;
        o->ring_elastic_set = 1;
    } else if (strcmp(a, "--hier-prune") == 0) {
        fprintf(stderr, "%s --hier-prune was retired in v3 (Exp 6: -7.5%% decode regression)\n", prog_tag);
        return -1;
    } else if (strcmp(a, "--auto-cap-gain") == 0) {
        if (++(*io_idx) >= argc ||
            scar_cli_parse_f32_bounded(prog_tag, "--auto-cap-gain", argv[*io_idx],
                                       0.0f, SCAR_CAP_GAIN_MAX_F32, &o->cfg.auto_cap_gain) != 0) {
            return -1;
        }
    } else if (strcmp(a, "--reactive-anti-loop") == 0) {
        o->cfg.reactive_anti_loop = 1;
    } else if (strcmp(a, "--no-reactive-anti-loop") == 0) {
        o->cfg.reactive_anti_loop = 0;
    } else if (strcmp(a, "--think-cycle-brake") == 0) {
        o->think_cycle_brake = 1;
    } else if (strcmp(a, "--no-think-cycle-brake") == 0) {
        o->think_cycle_brake = 0;
    } else if (strcmp(a, "--think-budget") == 0) {
        if (++(*io_idx) >= argc ||
            scar_cli_parse_u32_bounded(prog_tag, "--think-budget", argv[*io_idx],
                                       0u, SCAR_QW4_AGENT_HARD_MAX_TOKENS, &o->think_budget) != 0) {
            return -1;
        }
        o->think_budget_set = 1;
    } else if (strcmp(a, "--spec-draft") == 0) {
        if (++(*io_idx) >= argc ||
            scar_cli_parse_u32_bounded(prog_tag, "--spec-draft", argv[*io_idx],
                                       0u, SCAR_QW4_SPEC_MAX_DRAFT, &o->spec_draft) != 0) {
            return -1;
        }
        o->spec_draft_set = 1;
    } else if (strcmp(a, "--moe-lru-mb") == 0) {
        if (++(*io_idx) >= argc) {
            fprintf(stderr, "%s missing value for --moe-lru-mb\n", prog_tag);
            return -1;
        }
        const char* mv = argv[*io_idx];
        if (strcmp(mv, "auto") == 0) {
            o->cfg.moe_lru_budget_mb = 0;
        } else if (strcmp(mv, "off") == 0 || strcmp(mv, "0") == 0) {
            o->cfg.moe_lru_budget_mb = SCAR_QW4_MOE_LRU_FORCE_OFF;
        } else {
            uint32_t mb_u = 0u;
            if (scar_cli_parse_u32_bounded(prog_tag, "--moe-lru-mb", mv,
                                           1u, (uint32_t)SCAR_QW4_MOE_LRU_MAX_BUDGET_MB, &mb_u) != 0) {
                return -1;
            }
            if (scar_core_v1_enabled() != scar_runtime_v1_enabled()) {
                fprintf(stderr, "%s SCAR_ENABLE_V1 mismatch between binary (%d) and libscar_core (%d)\n",
                        prog_tag, scar_core_v1_enabled(), scar_runtime_v1_enabled());
                return -1;
            }
            if (!scar_runtime_v1_enabled()) {
                fprintf(stderr, "%s --moe-lru-mb %u requires SCAR_ENABLE_V1=1 (rebuild with `make -C native SCAR_ENABLE_V1=1 poc`)\n",
                        prog_tag, mb_u);
                return -1;
            }
            o->cfg.moe_lru_budget_mb = (int32_t)mb_u;
        }
    } else {
        return 0;
    }
    o->non_selftest_opt_set = 1;
    return 1;
}

typedef struct {
    int                 use_metal;
    int                 use_cuda;
    int                 has_sdir_pin;
    int                 sdir_pin_fd;
    ScarQw4CpuEngine*   cpu_eng;
    ScarQw4MetalEngine* mtl_eng;
    ScarQw4CudaEngine*  cuda_eng;
    ScarQw4BackendOps   ops;
} ScarQw4ToolEngine;

static inline void scar_qw4_tool_close_engine(ScarQw4ToolEngine* te) {
    if (te == NULL) return;
    if (te->has_sdir_pin && te->sdir_pin_fd >= 0) {
        close(te->sdir_pin_fd);
        te->sdir_pin_fd  = -1;
        te->has_sdir_pin = 0;
    }
#ifdef SCAR_HAS_METAL
    if (te->mtl_eng != NULL) {
        scar_qw4_metal_close(te->mtl_eng);
        te->mtl_eng = NULL;
    }
#endif
#ifdef SCAR_HAS_CUDA
    if (te->cuda_eng != NULL) {
        scar_qw4_cuda_close(te->cuda_eng);
        te->cuda_eng = NULL;
    }
#endif
    if (te->cpu_eng != NULL) {
        scar_qw4_cpu_close(te->cpu_eng);
        te->cpu_eng = NULL;
    }
    memset(te, 0, sizeof(*te));
}

/* Wave L2 (R2) DRY: Single-source SCARQW41 regular-file header verifier returning d_model (shared by --uscar-create & ephemeral .uscar). */
static inline int scar_qw4_tool_read_model_d_model(
    const char* prog_tag,
    const char* model_path,
    uint32_t* out_d_model
) {
    const char* tag = (prog_tag != NULL) ? prog_tag : "scar-qw4";
    if (out_d_model != NULL) *out_d_model = 0u;
    if (model_path == NULL || model_path[0] == '\0' || out_d_model == NULL) return -1;
    uint64_t msz64 = 0ULL;
    int mfd = scar_open_regular_fd(model_path, 0, &msz64);
    if (mfd < 0 || msz64 < (uint64_t)sizeof(ScarQw4HeaderV1)) {
        if (mfd >= 0) close(mfd);
        fprintf(stderr, "%s failed to read SCARQW41 header from '%s'\n", tag, model_path);
        return -1;
    }
    ScarQw4HeaderV1 mhdr;
    int hrc = scar_read_exact_fd(mfd, &mhdr, sizeof(mhdr));
    close(mfd);
    if (hrc != 0 || memcmp(mhdr.magic, SCAR_QW4_MAGIC, 8u) != 0 || mhdr.version != SCAR_QW4_VERSION ||
        mhdr.d_model < 64u || (mhdr.d_model & 63u) != 0u || mhdr.d_model > SCAR_QW4_MAX_DIM ||
        scar_crc32_compute(&mhdr, offsetof(ScarQw4HeaderV1, hdr_crc32), 0u) != mhdr.hdr_crc32) {
        fprintf(stderr, "%s invalid SCARQW41 header in '%s'\n", tag, model_path);
        return -1;
    }
    *out_d_model = mhdr.d_model;
    return 0;
}

static inline int scar_qw4_tool_open_engine(
    const char* prog_tag,
    const ScarQw4ToolOpts* o,
    ScarQw4ToolEngine* out_te
) {
    memset(out_te, 0, sizeof(*out_te));
    ScarQw4EngineConfig cfg = o->cfg;
    cfg.ring_len = scar_qw4_tool_effective_ring_len(o);
    if (!o->biorth_buckets_set && cfg.biorth_buckets <= 1u) {
        cfg.biorth_buckets = scar_core_qw4_auto_biorth_buckets(cfg.biorth_slots);
    }
    cfg.inv_temp = scar_qw4_map_temp_to_tsallis_inv_temp(o->temp);
    if (scar_qw4_apply_ring_profile(&cfg, o->ring_profile) != 0) {
        /* Wave S2 (B6.1): If default --ring-elastic fails only because of a small explicit --ring-len,
         * probe a non-elastic copy atomically (including full validate_engine_config) before auto-disabling;
         * explicit --ring-elastic remains strictly Law-10 fail-closed! */
        int auto_disabled_elastic = 0;
        if (!o->ring_elastic_set && cfg.ring_elastic != 0 && cfg.ring_len >= SCAR_QW4_MIN_RING_LEN) {
            ScarQw4EngineConfig probe = cfg;
            probe.ring_elastic = 0;
            if (scar_qw4_apply_ring_profile(&probe, o->ring_profile) == 0 &&
                scar_qw4_validate_engine_config(&probe, &probe) == 0) {
                cfg = probe;
                auto_disabled_elastic = 1;
                fprintf(stderr, "%s note: auto-disabling default --ring-elastic for small --ring-len=%u\n",
                        prog_tag, cfg.ring_len);
            }
        }
        if (!auto_disabled_elastic) {
            fprintf(stderr, "%s --ring-profile incompatible with --ring-len=%u / --sink-len=%u / --ring-elastic=%d\n",
                    prog_tag, cfg.ring_len, cfg.sink_len, cfg.ring_elastic);
            return -1;
        }
    }
    if (scar_qw4_validate_engine_config(&cfg, &cfg) != 0) {
        fprintf(stderr, "%s invalid engine configuration (check --ring-len/--sink-len/--biorth-slots/--biorth-buckets/--sal-decay/--surp-thresh/--ring-elastic/--auto-cap-gain/--temp)\n", prog_tag);
        return -1;
    }

    /* Centralized Law-10 pre-work output regular/ENOENT check & pairwise anti-aliasing */
    if (o->save_state_path != NULL &&
        scar_cli_check_output_regular_or_enoent(prog_tag, "--save-state", o->save_state_path) != 0) {
        return -1;
    }
    {
        const char* out_names[2] = { "--uscar", "--save-state" };
        const char* out_paths[2] = { o->uscar_path, o->save_state_path };
        const char* in_names[5]  = { "--model", "--engram", "--bpe", "--load-state", "--prompt-file" };
        const char* in_paths[5]  = { o->model_path, o->engram_path, o->bpe_path, o->load_state_path, o->prompt_file_path };
        if (scar_cli_check_path_aliasing(prog_tag, out_names, out_paths, 2u, in_names, in_paths, 5u) != 0) {
            return -1;
        }
    }
    /* Centralized NULL-safe Law-10 --state-dir validation & anti-aliasing across ALL 7 model/IO paths
     * BEFORE --uscar-create, engine open, or --gdpr-wipe (zero disk side effects on invalid CLI pair!). */
    size_t sdir_trimmed_len = 0u;
    if (o->state_dir != NULL) {
        if (o->disk_cache_entries == 0u || o->disk_cache_mb == 0u) {
            fprintf(stderr, "%s --state-dir requires --disk-cache-entries >= 1 and --disk-cache-mb >= 1\n", prog_tag);
            return -1;
        }
        if (!scar_qw4_state_dir_syntax_valid(o->state_dir, &sdir_trimmed_len)) {
            fprintf(stderr, "%s invalid --state-dir '%s' (empty, '/', too long, or contains '.'/'..' segments)\n",
                    prog_tag, o->state_dir);
            return -1;
        }
        const char* all_paths[7] = {
            o->model_path, o->bpe_path, o->engram_path, o->uscar_path,
            o->load_state_path, o->save_state_path, o->prompt_file_path
        };
        for (size_t pi = 0u; pi < 7u; ++pi) {
            if (all_paths[pi] != NULL && scar_path_in_dir_may_alias(all_paths[pi], o->state_dir)) {
                fprintf(stderr, "%s --state-dir must not alias model/bpe/eng/uscar/state/prompt paths\n", prog_tag);
                return -1;
            }
        }
    }

    /* Wave 1B-A: Optional co-located <state-dir>/memory.uscar when --uscar is omitted (enabled by default in
     * scar-qw4-serve or when --state-dir is combined with --auto-rrr/--uscar-create; explicit --uscar always
     * remains subject to strict 7-path anti-aliasing above, and infer plain --state-dir stays prefix-only). */
    const int want_auto_sdir_uscar =
        ((o->uscar_path == NULL || o->uscar_path[0] == '\0') &&
         o->state_dir != NULL && o->state_dir[0] != '\0' &&
         (o->auto_state_dir_uscar != 0 || o->auto_rrr_drain != 0 || o->uscar_create != 0)) ? 1 : 0;

    /* Centralized Law-10 fail-closed --auto-rrr validation (symmetrical across infer & serve) */
    if (o->auto_rrr_drain && !want_auto_sdir_uscar && (o->uscar_path == NULL || o->uscar_path[0] == '\0')) {
        fprintf(stderr, "%s --auto-rrr requires --uscar <path> (or --state-dir <dir>)\n", prog_tag);
        return -1;
    }

    char auto_uscar_buf[4096];
    auto_uscar_buf[0] = '\0';
    const char* eff_uscar_path = o->uscar_path;
    int sdir_pin_fd = -1;
    char sdir_norm[4096];
    sdir_norm[0] = '\0';

    if (want_auto_sdir_uscar) {
        if (sdir_trimmed_len == 0u || sdir_trimmed_len >= sizeof(sdir_norm)) {
            fprintf(stderr, "%s --state-dir path too long\n", prog_tag);
            return -1;
        }
        memcpy(sdir_norm, o->state_dir, sdir_trimmed_len);
        sdir_norm[sdir_trimmed_len] = '\0';
        int an = snprintf(auto_uscar_buf, sizeof(auto_uscar_buf), "%s/%s",
                          sdir_norm, SCAR_QW4_STATE_DIR_USCAR_FILENAME);
        if (an <= 0 || (size_t)an >= sizeof(auto_uscar_buf)) {
            fprintf(stderr, "%s --state-dir path too long for co-located %s\n",
                    prog_tag, SCAR_QW4_STATE_DIR_USCAR_FILENAME);
            return -1;
        }
        /* Law-10 hard-link anti-aliasing on derived <state-dir>/memory.uscar BEFORE creating or opening! */
        const char* out_names2[2] = { "--state-dir/memory.uscar", "--save-state" };
        const char* out_paths2[2] = { auto_uscar_buf, o->save_state_path };
        const char* in_names2[5]  = { "--model", "--engram", "--bpe", "--load-state", "--prompt-file" };
        const char* in_paths2[5]  = { o->model_path, o->engram_path, o->bpe_path, o->load_state_path, o->prompt_file_path };
        if (scar_cli_check_path_aliasing(prog_tag, out_names2, out_paths2, 2u, in_names2, in_paths2, 5u) != 0) {
            return -1;
        }
        eff_uscar_path = auto_uscar_buf;
    }

    if (want_auto_sdir_uscar || o->uscar_create) {
        /* Law-10 fail-closed verify/create (reads model d_model FIRST, pins state-dir FD via zero-symlink walk, O_EXCL on ENOENT). */
        if (eff_uscar_path == NULL || eff_uscar_path[0] == '\0') {
            fprintf(stderr, "%s --uscar-create requires --uscar <path> (or --state-dir <dir>)\n", prog_tag);
            return -1;
        }
        if (o->model_path == NULL || o->model_path[0] == '\0') {
            fprintf(stderr, "%s %s requires --model <path>\n", prog_tag,
                    want_auto_sdir_uscar ? "--state-dir co-located .uscar" : "--uscar-create");
            return -1;
        }
        uint32_t model_d = 0u;
        if (scar_qw4_tool_read_model_d_model(prog_tag, o->model_path, &model_d) != 0) {
            return -1;
        }
        if (want_auto_sdir_uscar) {
            if (scar_qw4_ensure_secure_state_dir(sdir_norm, &sdir_pin_fd) != 0 || sdir_pin_fd < 0) {
                fprintf(stderr, "%s invalid or symlinked --state-dir '%s'\n", prog_tag, o->state_dir);
                return -1;
            }
        }
        int vrc = uscar_v2_verify_or_create_for_dim(
            eff_uscar_path, model_d, model_d,
            16u, 16u, SCAR_QW4_USCAR_DEFAULT_RANK, 1, 1);
        if (vrc == -4) {
            if (sdir_pin_fd >= 0) close(sdir_pin_fd);
            fprintf(stderr, "%s existing '%s' has mismatched d_world/d_bus (expected %u)\n",
                    prog_tag, eff_uscar_path, model_d);
            return -1;
        }
        if (vrc != 0) {
            if (sdir_pin_fd >= 0) close(sdir_pin_fd);
            fprintf(stderr, "%s failed to verify/create regular .uscar v2 '%s' (d=%u)\n",
                    prog_tag, eff_uscar_path, model_d);
            return -1;
        }
        if (sdir_pin_fd >= 0 &&
            scar_qw4_ensure_secure_state_dir_pinned(sdir_norm, sdir_pin_fd, NULL) != 0) {
            close(sdir_pin_fd);
            fprintf(stderr, "%s --state-dir '%s' changed during co-located .uscar setup\n", prog_tag, o->state_dir);
            return -1;
        }
    }

    int use_metal = 0;
    int use_cuda  = 0;
#ifdef SCAR_HAS_METAL
    if (strcmp(o->backend_str, "metal") == 0) {
        if (!scar_qw4_metal_is_available()) {
            if (sdir_pin_fd >= 0) close(sdir_pin_fd);
            fprintf(stderr, "%s Metal backend requested but no Apple GPU available\n", prog_tag);
            return -1;
        }
        use_metal = 1;
    } else if (strcmp(o->backend_str, "auto") == 0) {
        use_metal = scar_qw4_metal_is_available() ? 1 : 0;
    }
#else
    if (strcmp(o->backend_str, "metal") == 0) {
        if (sdir_pin_fd >= 0) close(sdir_pin_fd);
        fprintf(stderr, "%s Metal backend not compiled into this binary\n", prog_tag);
        return -1;
    }
#endif

#ifdef SCAR_HAS_CUDA
    if (strcmp(o->backend_str, "cuda") == 0) {
        if (!scar_qw4_cuda_is_available()) {
            if (sdir_pin_fd >= 0) close(sdir_pin_fd);
            fprintf(stderr, "%s CUDA backend requested but no NVIDIA GPU available\n", prog_tag);
            return -1;
        }
        use_cuda  = 1;
        use_metal = 0;
    } else if (strcmp(o->backend_str, "auto") == 0 && !use_metal) {
        use_cuda = scar_qw4_cuda_is_available() ? 1 : 0;
    }
#else
    if (strcmp(o->backend_str, "cuda") == 0) {
        if (sdir_pin_fd >= 0) close(sdir_pin_fd);
        fprintf(stderr, "%s CUDA backend not compiled into this binary\n", prog_tag);
        return -1;
    }
#endif

    out_te->use_metal = use_metal;
    out_te->use_cuda  = use_cuda;
    if (use_metal) {
#ifdef SCAR_HAS_METAL
        if (scar_qw4_metal_open(o->model_path, o->engram_path, o->bpe_path, eff_uscar_path,
                                &cfg, &out_te->mtl_eng) != 0 ||
            scar_qw4_backend_init_metal(out_te->mtl_eng, &out_te->ops) != 0) {
            if (sdir_pin_fd >= 0) close(sdir_pin_fd);
            fprintf(stderr, "%s failed to open Metal engine on '%s'\n", prog_tag, o->model_path);
            scar_qw4_tool_close_engine(out_te);
            return -1;
        }
#endif
    } else if (use_cuda) {
#ifdef SCAR_HAS_CUDA
        if (scar_qw4_cuda_open(o->model_path, o->engram_path, o->bpe_path, eff_uscar_path,
                               &cfg, &out_te->cuda_eng) != 0 ||
            scar_qw4_backend_init_cuda(out_te->cuda_eng, &out_te->ops) != 0) {
            if (sdir_pin_fd >= 0) close(sdir_pin_fd);
            fprintf(stderr, "%s failed to open CUDA engine on '%s'\n", prog_tag, o->model_path);
            scar_qw4_tool_close_engine(out_te);
            return -1;
        }
#endif
    } else {
        if (scar_qw4_cpu_open(o->model_path, o->engram_path, o->bpe_path, eff_uscar_path,
                              &cfg, &out_te->cpu_eng) != 0 ||
            scar_qw4_backend_init_cpu(out_te->cpu_eng, &out_te->ops) != 0) {
            if (sdir_pin_fd >= 0) close(sdir_pin_fd);
            fprintf(stderr, "%s failed to open C99 engine on '%s'\n", prog_tag, o->model_path);
            scar_qw4_tool_close_engine(out_te);
            return -1;
        }
    }

    if (sdir_pin_fd >= 0) {
        /* Re-walk --state-dir via single-source pinned verifier and retain sdir_pin_fd in out_te so
         * scar_qw4_tool_open_prefix_cache verifies exact (st_dev, st_ino) continuity! */
        if (scar_qw4_ensure_secure_state_dir_pinned(sdir_norm, sdir_pin_fd, NULL) != 0) {
            close(sdir_pin_fd);
            sdir_pin_fd = -1;
            fprintf(stderr, "%s --state-dir '%s' swapped during engine open\n", prog_tag, o->state_dir);
            scar_qw4_tool_close_engine(out_te);
            return -1;
        }
        out_te->has_sdir_pin = 1;
        out_te->sdir_pin_fd  = sdir_pin_fd;
        sdir_pin_fd          = -1;
    }

    if (o->load_state_path != NULL) {
        /* Law-1: ALWAYS verify full payload_crc32 on mutable SCARQW4S snapshots regardless of weight --verify-crc flag */
        if (out_te->ops.load_state_file(out_te->ops.ctx, o->load_state_path, 1) != 0) {
            fprintf(stderr, "%s failed to load SCARQW4S state snapshot '%s'\n", prog_tag, o->load_state_path);
            scar_qw4_tool_close_engine(out_te);
            return -1;
        }
    }

    /* Wave S2 (B6.2 & B6.4): Single-source fail-loud missing-Engram warning & honest --spec-draft advisory. */
    {
        ScarQw4ModelInfo open_info;
        memset(&open_info, 0, sizeof(open_info));
        if (out_te->ops.get_info != NULL && out_te->ops.get_info(out_te->ops.ctx, &open_info) == 0) {
            if (open_info.expects_engram != 0u && open_info.has_engram == 0u) {
                fprintf(stderr,
                        "%s WARNING: model '%s' carries Layer-1 PLE/Engram weights (SCAR_QW4_FLAG_HAS_ENGRAM_EXT), "
                        "but --engram <file.eng.scar> was NOT provided — Layer-1 PLE is bypassed and output quality "
                        "(JSON/math/reasoning) will be degraded. Pass --engram <path> for full fidelity.\n",
                        prog_tag, o->model_path);
            }
            if (o->spec_draft > 0u) {
                if (!out_te->use_metal) {
                    fprintf(stderr,
                            "%s advisory: --spec-draft %u requested on non-Metal backend '%s' — batched GPU speculative verify is Metal-only; running sequential verification.\n",
                            prog_tag, o->spec_draft, out_te->ops.backend_name ? out_te->ops.backend_name : "unknown");
                } else if (open_info.has_uscar != 0u) {
                    UScarStatsV2 us;
                    memset(&us, 0, sizeof(us));
                    if (out_te->ops.uscar_get_stats != NULL &&
                        out_te->ops.uscar_get_stats(out_te->ops.ctx, &us) == 0 &&
                        us.active_cartridges > 0u) {
                        fprintf(stderr,
                                "%s advisory: --spec-draft %u with active --uscar cartridges (%u) disables batched GPU speculative verify; running sequential verification.\n",
                                prog_tag, o->spec_draft, us.active_cartridges);
                    } else {
                        fprintf(stderr,
                                "%s advisory: --spec-draft %u with empty --uscar runs batched GPU verify until .uscar cartridges are minted.\n",
                                prog_tag, o->spec_draft);
                    }
                }
            }
        }
    }
    return 0;
}

/* Single-source RAM + persistent disk SCARQW4P prefix cache opener shared by scar-qw4-serve & scar-qw4-infer.
 * Pass ram_entries=0, ram_mb=0 for disk-only single-shot CLI mode (scar-qw4-infer --state-dir). */
static inline int scar_qw4_tool_open_prefix_cache(
    const char* prog_tag,
    const ScarQw4ToolOpts* o,
    const ScarQw4ToolEngine* te,
    uint32_t ram_entries,
    uint32_t ram_mb,
    ScarQw4PrefixCache** out_cache
) {
    if (out_cache == NULL) return -1;
    *out_cache = NULL;
    if (o == NULL || te == NULL) return -1;

    if (o->state_dir != NULL && (o->disk_cache_entries == 0u || o->disk_cache_mb == 0u)) {
        fprintf(stderr, "%s --state-dir requires --disk-cache-entries >= 1 and --disk-cache-mb >= 1\n", prog_tag);
        return -1;
    }

    const int want_ram  = (ram_entries > 0u && ram_mb > 0u) ? 1 : 0;
    const int want_disk = (o->state_dir != NULL && o->disk_cache_entries > 0u && o->disk_cache_mb > 0u) ? 1 : 0;
    if (!want_ram && !want_disk) return 0;

    ScarQw4PrefixCache* cache = scar_qw4_prefix_cache_create(
        want_ram ? ram_entries : 0u,
        want_ram ? ((uint64_t)ram_mb * 1024ULL * 1024ULL) : 0ULL);
    if (cache == NULL) {
        fprintf(stderr, "%s failed to allocate prefix snapshot cache\n", prog_tag);
        return -1;
    }
    if (scar_qw4_prefix_cache_set_stride(cache, o->prefix_stride) != 0) {
        fprintf(stderr, "%s invalid --prefix-stride %u\n", prog_tag, o->prefix_stride);
        scar_qw4_prefix_cache_destroy(cache);
        return -1;
    }
    if (want_disk) {
        if (scar_qw4_prefix_cache_attach_disk_dir_pinned(
                cache, o->state_dir,
                (te->has_sdir_pin && te->sdir_pin_fd >= 0) ? te->sdir_pin_fd : -1,
                o->disk_cache_entries,
                (uint64_t)o->disk_cache_mb * 1024ULL * 1024ULL,
                te->ops.state_geom_hash(te->ops.ctx),
                te->ops.uscar_fingerprint(te->ops.ctx),
                te->ops.state_snapshot_bytes(te->ops.ctx)) != 0) {
            fprintf(stderr, "%s failed to attach persistent --state-dir '%s'\n", prog_tag, o->state_dir);
            scar_qw4_prefix_cache_destroy(cache);
            return -1;
        }
    }
    *out_cache = cache;
    return 0;
}

/* Wave 2G-2/S1 DRY: Single-source post-.uscar-mutation prefix-cache purge + epoch bump shared by serve & infer.
 * Pass reset_engine_state=1 on destructive/out-of-band cartridge edits (e.g. remember/wipe endpoints) and 0 for
 * single-shot CLI (--save-state) or live post-turn auto-RRR drains so Regime A prefix capture preserves engine state. */
static inline int scar_qw4_tool_sync_prefix_after_uscar(
    const ScarQw4BackendOps* ops,
    ScarQw4PrefixCache* cache_opt,
    uint64_t* io_uscar_epoch_opt,
    int reset_engine_state
) {
    if (ops == NULL || ops->ctx == NULL) return -1;
    uint64_t new_geom = (ops->state_geom_hash != NULL) ? ops->state_geom_hash(ops->ctx) : 0ULL;
    uint64_t new_fp   = (ops->uscar_fingerprint != NULL) ? ops->uscar_fingerprint(ops->ctx) : 0ULL;
    if (io_uscar_epoch_opt != NULL) (*io_uscar_epoch_opt)++;
    if (new_geom == 0ULL || new_fp == 0ULL) {
        if (cache_opt != NULL) (void)scar_qw4_prefix_cache_purge(cache_opt, 1, 0, 0ULL, 0ULL);
        if (reset_engine_state && ops->reset_state != NULL) (void)ops->reset_state(ops->ctx);
        return -1;
    }
    int prc = (cache_opt != NULL) ? scar_qw4_prefix_cache_purge(cache_opt, 1, 1, new_geom, new_fp) : 0;
    int rrc = 0;
    if (reset_engine_state) {
        rrc = (ops->reset_state != NULL) ? ops->reset_state(ops->ctx) : -1;
    }
    return (prc == 0 && rrc == 0) ? 0 : -1;
}

/* Wave 2M-3 DRY: Single-source fail-closed Biorth -> .uscar v2 auto-RRR drain + prefix-cache sync helper
 * shared across scar-qw4-infer (mid-prefill & post-decode) and scar-qw4-serve (post-turn).
 * Return values:
 *   >0 : drained & minted cleanly (sync succeeded or skipped when cache_opt==NULL && io_uscar_epoch_opt==NULL && !reset_engine_state)
 *    0 : no-op (insufficient observations to mint)
 *   -1 : uscar_drain_biorth failed (if .uscar fingerprint mutated/unreadable, *out_mutated_opt=1 and fail-closed sync ran)
 *   -2 : uscar_drain_biorth minted (*out_mutated_opt=1), but post-drain prefix-cache/state sync failed */
static inline int scar_qw4_tool_run_auto_rrr_drain(
    const ScarQw4BackendOps* ops,
    ScarQw4PrefixCache* cache_opt,
    uint64_t* io_uscar_epoch_opt,
    int reset_engine_state,
    uint32_t* out_obs_opt,
    uint64_t* out_hash_opt,
    int* out_mutated_opt
) {
    if (out_obs_opt != NULL)     *out_obs_opt     = 0u;
    if (out_hash_opt != NULL)    *out_hash_opt    = 0ULL;
    if (out_mutated_opt != NULL) *out_mutated_opt = 0;
    if (ops == NULL || ops->ctx == NULL || ops->uscar_drain_biorth == NULL) return -1;

    const int want_sync = (cache_opt != NULL || io_uscar_epoch_opt != NULL || reset_engine_state != 0) ? 1 : 0;
    const int track_mut = (want_sync || out_mutated_opt != NULL) ? 1 : 0;
    const uint64_t pre_fp = (track_mut && ops->uscar_fingerprint != NULL) ? ops->uscar_fingerprint(ops->ctx) : 0ULL;
    uint32_t obs = 0u;
    uint64_t h   = 0ULL;
    const int drc = ops->uscar_drain_biorth(ops->ctx, SCAR_QW4_RRR_DRAIN_MIN_BATCH, &obs, &h);
    if (drc > 0) {
        if (out_obs_opt != NULL)     *out_obs_opt     = obs;
        if (out_hash_opt != NULL)    *out_hash_opt    = h;
        if (out_mutated_opt != NULL) *out_mutated_opt = 1;
        if (want_sync &&
            scar_qw4_tool_sync_prefix_after_uscar(ops, cache_opt, io_uscar_epoch_opt, reset_engine_state) != 0) {
            if (!reset_engine_state && ops->reset_state != NULL) (void)ops->reset_state(ops->ctx);
            return -2;
        }
        return drc;
    }
    if (drc < 0) {
        if (track_mut) {
            const uint64_t post_fp = (ops->uscar_fingerprint != NULL) ? ops->uscar_fingerprint(ops->ctx) : 0ULL;
            if (post_fp == 0ULL || post_fp != pre_fp) {
                if (out_mutated_opt != NULL) *out_mutated_opt = 1;
                if (want_sync) {
                    (void)scar_qw4_tool_sync_prefix_after_uscar(ops, cache_opt, io_uscar_epoch_opt, 1);
                }
            }
        }
        return -1;
    }
    return 0;
}

/* ============================================================================
 * Deterministic Zero-Gaussian Mini Fixture Builder (Shared by infer & serve)
 * ============================================================================ */

static inline void scar_qw4_tool_fill_harmonic(float* dst, uint32_t rows, uint32_t cols, uint32_t seed, float scale) {
    for (uint32_t r = 0u; r < rows; ++r) {
        for (uint32_t c = 0u; c < cols; ++c) {
            uint64_t h = scar_core_splitmix64(((uint64_t)seed << 32) ^ ((uint64_t)r * 1315423911ULL) ^ (uint64_t)c);
            double ang = (double)(h & 0xFFFFULL) * ((2.0 * SCAR_PI_F64) / 65536.0);
            dst[(size_t)r * (size_t)cols + c] = (float)(sin(ang) * (double)scale);
        }
    }
}

static inline uint8_t* scar_qw4_tool_encode_mat(
    uint32_t rows, uint32_t cols, uint32_t codec_mode,
    uint32_t scar_rank, int use_e8_ms, uint32_t seed, float scale, size_t* out_len
) {
    float* w = (float*)malloc((size_t)rows * (size_t)cols * sizeof(float));
    if (w == NULL) return NULL;
    scar_qw4_tool_fill_harmonic(w, rows, cols, seed, scale);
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

static inline int scar_qw4_tool_append_mat(
    ScarQw4StreamWriter* wr, uint32_t layer_idx, uint32_t sub_id,
    uint32_t rows, uint32_t cols, uint32_t codec_mode,
    uint32_t scar_rank, int use_e8_ms, uint32_t seed, float scale
) {
    size_t blen = 0u;
    uint8_t* blob = scar_qw4_tool_encode_mat(rows, cols, codec_mode, scar_rank, use_e8_ms, seed, scale, &blen);
    if (blob == NULL) return -1;
    int rc = scar_qw4_writer_append_tensor(
        wr, scar_qw4_make_tensor_id(layer_idx, sub_id), layer_idx,
        SCAR_QW4_TKIND_SC2D_BLOB, sub_id, rows, cols, 0u, blob, (uint64_t)blen);
    free(blob);
    return rc;
}

static inline int scar_qw4_tool_append_f32(ScarQw4StreamWriter* wr, uint32_t layer_idx, uint32_t sub_id, uint32_t n, float val) {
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

static inline int scar_qw4_tool_append_f16(
    ScarQw4StreamWriter* wr, uint32_t layer_idx, uint32_t sub_id,
    uint32_t rows, uint32_t cols, uint32_t seed, float scale
) {
    size_t n = (size_t)rows * (size_t)cols;
    float* tmp = (float*)malloc(n * sizeof(float));
    uint16_t* hbuf = (uint16_t*)malloc(n * sizeof(uint16_t));
    if (!tmp || !hbuf) { free(tmp); free(hbuf); return -1; }
    scar_qw4_tool_fill_harmonic(tmp, rows, cols, seed, scale);
    for (size_t i = 0u; i < n; ++i) hbuf[i] = (uint16_t)scar_core_f32_to_f16_bits(tmp[i]);
    free(tmp);
    int rc = scar_qw4_writer_append_tensor(
        wr, scar_qw4_make_tensor_id(layer_idx, sub_id), layer_idx,
        SCAR_QW4_TKIND_RAW_FP16, sub_id, rows, cols, 0u,
        (const uint8_t*)hbuf, (uint64_t)n * 2ULL);
    free(hbuf);
    return rc;
}

/* Builds a complete 2-layer mini SCARQW41 (D=64, V=264 byte-level + ChatML specials, E=4, K=2),
 * plus optional SCARBPE1 (vocab_size = 264) and optional .uscar v2 file using atomic writers. */
static inline int scar_qw4_tool_build_mini_fixture(
    const char* p_model,
    const char* p_bpe_opt,
    const char* p_uscar_opt,
    uint32_t vocab_size_in
) {
    const uint32_t D = 64u;
    const uint32_t V = (vocab_size_in >= 128u) ? vocab_size_in : 128u;
    const uint32_t E = 4u;
    const uint32_t K = 2u;
    const uint32_t INTER = 64u;
    const uint32_t NUM_LAYERS = 2u;

    ScarQw4StreamWriter wr;
    memset(&wr, 0, sizeof(wr));
    if (scar_qw4_writer_begin(&wr, p_model, SCAR_QW4_FLAG_HAS_SCACHE_10,
                              D, NUM_LAYERS, V, E, K, 128u) != 0) {
        return -1;
    }

    if (scar_qw4_tool_append_mat(&wr, 0xFFFFFFFFu, SCAR_QW4_SUB_EMBED_TOKENS, V, D, SCAR_SCI2D_CODEC_GOSSET_E8, 0u, 1, 101u, 0.35f) != 0 ||
        scar_qw4_tool_append_f32(&wr, 0xFFFFFFFFu, SCAR_QW4_SUB_FINAL_NORM, D, 1.0f) != 0 ||
        scar_qw4_tool_append_mat(&wr, 0xFFFFFFFFu, SCAR_QW4_SUB_LM_HEAD, V, D, SCAR_SCI2D_CODEC_INT4_BLK64, 4u, 0, 102u, 0.25f) != 0) {
        scar_qw4_writer_abort(&wr);
        return -1;
    }

    /* L0: DeltaNet + MoE */
    if (scar_qw4_tool_append_f32(&wr, 0u, SCAR_QW4_SUB_INPUT_NORM, D, 1.0f) != 0 ||
        scar_qw4_tool_append_f32(&wr, 0u, SCAR_QW4_SUB_POST_ATTN_NORM, D, 1.0f) != 0 ||
        scar_qw4_tool_append_mat(&wr, 0u, SCAR_QW4_SUB_DN_IN_QKV, 3u * D, D, SCAR_SCI2D_CODEC_GOSSET_E8, 0u, 1, 201u, 0.2f) != 0 ||
        scar_qw4_tool_append_mat(&wr, 0u, SCAR_QW4_SUB_DN_IN_Z, D, D, SCAR_SCI2D_CODEC_GOSSET_E8, 0u, 0, 202u, 0.2f) != 0 ||
        scar_qw4_tool_append_mat(&wr, 0u, SCAR_QW4_SUB_DN_IN_A, 2u, D, SCAR_SCI2D_CODEC_GOSSET_E8, 0u, 0, 203u, 0.1f) != 0 ||
        scar_qw4_tool_append_mat(&wr, 0u, SCAR_QW4_SUB_DN_IN_B, 2u, D, SCAR_SCI2D_CODEC_GOSSET_E8, 0u, 0, 204u, 0.1f) != 0 ||
        scar_qw4_tool_append_mat(&wr, 0u, SCAR_QW4_SUB_DN_OUT_PROJ, D, D, SCAR_SCI2D_CODEC_GOSSET_E8, 0u, 1, 205u, 0.2f) != 0 ||
        scar_qw4_tool_append_f16(&wr, 0u, SCAR_QW4_SUB_DN_CONV1D, 3u * D, 4u, 206u, 0.25f) != 0 ||
        scar_qw4_tool_append_f32(&wr, 0u, SCAR_QW4_SUB_DN_A_LOG, 2u, -0.5f) != 0 ||
        scar_qw4_tool_append_f32(&wr, 0u, SCAR_QW4_SUB_DN_DT_BIAS, 2u, 0.1f) != 0 ||
        scar_qw4_tool_append_f32(&wr, 0u, SCAR_QW4_SUB_DN_NORM, 32u, 1.0f) != 0) {
        scar_qw4_writer_abort(&wr);
        return -1;
    }

    /* L1: Transplanted SCache MH O(1) */
    if (scar_qw4_tool_append_f32(&wr, 1u, SCAR_QW4_SUB_INPUT_NORM, D, 1.0f) != 0 ||
        scar_qw4_tool_append_f32(&wr, 1u, SCAR_QW4_SUB_POST_ATTN_NORM, D, 1.0f) != 0 ||
        scar_qw4_tool_append_mat(&wr, 1u, SCAR_QW4_SUB_QSA_Q_PROJ, 2u * D, D, SCAR_SCI2D_CODEC_GOSSET_E8, 0u, 1, 301u, 0.2f) != 0 ||
        scar_qw4_tool_append_mat(&wr, 1u, SCAR_QW4_SUB_QSA_K_PROJ, D, D, SCAR_SCI2D_CODEC_GOSSET_E8, 0u, 1, 302u, 0.2f) != 0 ||
        scar_qw4_tool_append_mat(&wr, 1u, SCAR_QW4_SUB_QSA_V_PROJ, D, D, SCAR_SCI2D_CODEC_GOSSET_E8, 0u, 1, 303u, 0.2f) != 0 ||
        scar_qw4_tool_append_mat(&wr, 1u, SCAR_QW4_SUB_QSA_O_PROJ, D, D, SCAR_SCI2D_CODEC_GOSSET_E8, 0u, 1, 304u, 0.2f) != 0) {
        scar_qw4_writer_abort(&wr);
        return -1;
    }

    for (uint32_t l = 0u; l < NUM_LAYERS; ++l) {
        if (scar_qw4_tool_append_f16(&wr, l, SCAR_QW4_SUB_MOE_GATE, E, D, 400u + l * 10u, 0.2f) != 0 ||
            scar_qw4_tool_append_f16(&wr, l, SCAR_QW4_SUB_MOE_SHARED_GATE, 1u, D, 401u + l * 10u, 0.2f) != 0) {
            scar_qw4_writer_abort(&wr);
            return -1;
        }
        uint8_t* eblobs[11];
        size_t elens[11];
        ScarMoeSlabEntryInput ents[11];
        memset(eblobs, 0, sizeof(eblobs));
        uint32_t idx = 0u;
        int e_ok = 1;
        for (uint32_t e = 0u; e < E; ++e) {
            eblobs[idx] = scar_qw4_tool_encode_mat(2u * INTER, D, SCAR_SCI2D_CODEC_GOSSET_E8, 0u, 1, 500u + l * 100u + e * 2u, 0.15f, &elens[idx]);
            if (!eblobs[idx]) { e_ok = 0; break; }
            ents[idx].expert_id = e; ents[idx].proj_kind = 0u; ents[idx].blob = eblobs[idx]; ents[idx].byte_len = (uint32_t)elens[idx];
            idx++;
            eblobs[idx] = scar_qw4_tool_encode_mat(D, INTER, SCAR_SCI2D_CODEC_GOSSET_E8, 0u, 1, 501u + l * 100u + e * 2u, 0.15f, &elens[idx]);
            if (!eblobs[idx]) { e_ok = 0; break; }
            ents[idx].expert_id = e; ents[idx].proj_kind = 1u; ents[idx].blob = eblobs[idx]; ents[idx].byte_len = (uint32_t)elens[idx];
            idx++;
        }
        if (e_ok) {
            eblobs[idx] = scar_qw4_tool_encode_mat(INTER, D, SCAR_SCI2D_CODEC_GOSSET_E8, 0u, 0, 700u + l, 0.15f, &elens[idx]);
            ents[idx].expert_id = E; ents[idx].proj_kind = 2u; ents[idx].blob = eblobs[idx]; ents[idx].byte_len = (uint32_t)elens[idx]; idx++;
            eblobs[idx] = scar_qw4_tool_encode_mat(INTER, D, SCAR_SCI2D_CODEC_GOSSET_E8, 0u, 0, 701u + l, 0.15f, &elens[idx]);
            ents[idx].expert_id = E; ents[idx].proj_kind = 3u; ents[idx].blob = eblobs[idx]; ents[idx].byte_len = (uint32_t)elens[idx]; idx++;
            eblobs[idx] = scar_qw4_tool_encode_mat(D, INTER, SCAR_SCI2D_CODEC_GOSSET_E8, 0u, 0, 702u + l, 0.15f, &elens[idx]);
            ents[idx].expert_id = E; ents[idx].proj_kind = 4u; ents[idx].blob = eblobs[idx]; ents[idx].byte_len = (uint32_t)elens[idx]; idx++;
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
        if (sl_rc != 0) { scar_qw4_writer_abort(&wr); return -1; }
    }
    if (scar_qw4_writer_commit(&wr) != 0) {
        scar_qw4_writer_abort(&wr);
        return -1;
    }

    if (p_bpe_opt != NULL) {
        if (V < 264u) return -1;
        static const char* kSpecials[8] = {
            "<|im_start|>", "<|im_end|>", "<|endoftext|>", SCAR_QW4_THINK_OPEN_TAG,
            SCAR_QW4_THINK_CLOSE_TAG, "<tool_call>", "</tool_call>", "<tool_response>"
        };
        uint32_t* offs = (uint32_t*)calloc((size_t)V + 1u, sizeof(uint32_t));
        uint8_t*  strs = (uint8_t*)malloc((size_t)V * 16u + 256u);
        if (offs == NULL || strs == NULL) { free(offs); free(strs); return -1; }
        uint32_t cur = 0u;
        for (uint32_t i = 0u; i < V; ++i) {
            offs[i] = cur;
            if (i < 256u) {
                strs[cur++] = (uint8_t)i;
            } else if (i < 264u) {
                const char* sp = kSpecials[i - 256u];
                uint32_t sl = (uint32_t)strlen(sp);
                memcpy(strs + cur, sp, sl);
                cur += sl;
            }
        }
        offs[V] = cur;
        size_t need = scar_bpe_pack_to_buf(V, 0u, 256u, 257u, offs, strs, cur, NULL, NULL, 0u);
        uint8_t* bbuf = (need > 0u) ? (uint8_t*)malloc(need) : NULL;
        int brc = -1;
        if (bbuf != NULL &&
            scar_bpe_pack_to_buf(V, 0u, 256u, 257u, offs, strs, cur, NULL, bbuf, need) == need &&
            scar_write_buffer_atomic(p_bpe_opt, bbuf, need) == 0) {
            brc = 0;
        }
        free(bbuf);
        free(offs);
        free(strs);
        if (brc != 0) return -1;
    }

    if (p_uscar_opt != NULL) {
        const uint64_t test_hash = 0xCAFEBABE12345678ULL;
        if (uscar_v2_create_file(p_uscar_opt, D, D, 4u, 8u, 4u) != 0) return -1;
        ScarMmapView um;
        if (scar_mmap_open(p_uscar_opt, 1, &um) != 0) return -1;
        float q_obs[64], y_obs[64];
        for (uint32_t i = 0u; i < D; ++i) { q_obs[i] = (i == 0u) ? 1.0f : 0.0f; y_obs[i] = 0.5f; }
        int mrc = uscar_v2_mint_rrr_cartridge(&um, test_hash, q_obs, y_obs, 1, 2u, 1.0e-2f, 0.0f);
        scar_mmap_close(&um);
        if (mrc != 0) return -1;
    }
    return 0;
}

/* Wave 2K-1 DRY: Single-source common CLI help printer shared by scar-qw4-infer & scar-qw4-serve. */
static inline void scar_qw4_tool_print_common_opts(FILE* fp) {
    if (fp == NULL) return;
    fprintf(fp,
        "  --engram <path>           Optional SCARENG1 PLE/Engram O(1) reader table\n"
        "  --uscar <path>            Optional .uscar v2 associative cartridge store\n"
        "  --uscar-create            Create empty .uscar v2 at --uscar if missing (Law-10 O_EXCL)\n"
        "  --auto-rrr                Enable automatic BiorthogonalDualWheel -> .uscar v2 RRR drain (opt-in)\n"
        "  --no-auto-rrr             Disable automatic BiorthogonalDualWheel -> .uscar v2 RRR drain (default)\n"
        "  --load-state <path>       Optional initial SCARQW4S O(1) state snapshot to load\n"
        "  --save-state <path>       Optional SCARQW4S O(1) state snapshot to save atomically on clean exit\n"
        "  --state-dir <dir>         Optional persistent SCARQW4P v1/v2/v3 disk prefix cache directory\n"
        "  --disk-cache-entries <N>  Max persisted disk prefix entries in [0..64] (default: 16)\n"
        "  --disk-cache-mb <N>       Max persisted disk prefix bytes in MiB [0..16384] (default: 4096)\n"
        "  --prefix-stride <N>       Disk-only intermediate prefix checkpoint stride (0=off, default: 4096)\n"
        "  --ring-len <4..2048>      SCache SlidingRing capacity (default: %u single, %u multi-bank)\n"
        "  --ring-profile <mode>     ScarRingBank profile: single|think|agent|agent-pro (default: single in infer, think in serve)\n"
        "  --ring-fp16               Store SCache Ring K/V in 2^E-equilibrated FP16 (-50%% ring RAM/BW, default)\n"
        "  --no-ring-fp16            Store SCache Ring K/V in FP32\n"
        "  --biorth-fp16             Store SCache Biorth K/V in 2^E-equilibrated FP16 (-50%% Biorth RAM/BW, default)\n"
        "  --no-biorth-fp16          Store SCache Biorth K/V in FP32\n"
        "  --ring-elastic            Enable 2-Zone Elastic Bank-0 + EPHEMERAL ThinkRing (cap>=16) retention (default)\n"
        "  --no-ring-elastic         Use strict FIFO SlidingRing eviction\n"
        "  --biorth-slots <4..8192>  Per-KV-head BiorthogonalDualWheel total slots (default: %u)\n"
        "  --biorth-buckets <1..128> Power-of-2 Walsh-Rademacher Biorth buckets (auto-derived when >%u slots)\n"
        "  --sink-len <0..8>         Pinned attention sink slots (default: 4)\n"
        "  --sal-decay <f32>         Biorth/Ring salience decay in [0.9,0.99999] (default: %.5g)\n"
        "  --surp-thresh <f32>       Biorth admission surprise threshold in [0,1] (default: 0.05)\n"
        "  --temp <f32>              Non-negative Tsallis-1.5 temperature (0 => inv_temp=16, default: 1.0)\n"
        "  --auto-cap-gain <0..4>    Zero-Sync m_8 adaptive cap gain (default: 0.0)\n"
        "  --vacuum-kappa <0..1>     Epistemic abstention floor (default: 0.0)\n"
        "  --anti-loop <f32>         Generation-only presence repulsion penalty >= 0 (default: 0.0)\n"
        "  --reactive-anti-loop      Enable reactive exact suffix-cycle logit repulsion (opt-in)\n"
        "  --no-reactive-anti-loop   Disable reactive suffix-cycle logit repulsion (default)\n"
        "  --think-cycle-brake       Enable decoupled MDL circular <think> brake (default)\n"
        "  --no-think-cycle-brake    Disable decoupled MDL circular <think> brake\n"
        "  --think-budget <u32>      Hard token budget for <think> before deterministic </think> close (default: 0=off in infer, auto 50%% in --agent-gates, %u in serve)\n"
        "  --spec-draft <0..8>       Sovereign bounded O(1) speculative draft horizon (0=off in infer, default 7 in Metal Full-ZC serve w/o .uscar)\n"
        "  --so2-phase <0|mult64>    Component-5 planar SO(2) phase dim (default: 64)\n"
        "  --ring-beta <f32>         SCache SlidingRing Tsallis-1.5 scale in (0,4] (default: 0.5)\n"
        "  --backend <auto|metal|cuda|cpu> Execution backend (default: auto)\n"
        "  --moe-lru-mb <auto|0|MB>  Metal MoE S3-FIFO budget (auto=87.5%% RWSS, 0|off=force Full-ZC, >0=MiB [SCAR_ENABLE_V1=1])\n"
        "  --verify-crc              Verify full multi-GB payload CRC32 at open (opt-in; Law-1 always on)\n"
        "  --no-verify-crc           Skip full payload CRC32 at open (default; Law-1 checks remain)\n"
        "  --self-test               Run deterministic synthetic end-to-end verification\n",
        (unsigned)SCAR_QW4_DEFAULT_CLI_RING_LEN,
        (unsigned)SCAR_QW4_DEFAULT_CLI_MULTI_BANK_RING_LEN,
        (unsigned)SCAR_QW4_DEFAULT_CLI_BIORTH_SLOTS,
        (unsigned)SCAR_QW4_MAX_BIORTH_BUCKET_SLOTS,
        (double)SCAR_QW4_DEFAULT_CLI_SAL_DECAY_F32,
        (unsigned)SCAR_QW4_DEFAULT_SERVE_THINK_BUDGET
    );
}

/* Wave 2C DRY: Single-source Metal LRU / prefill env isolation guard shared by scar-qw4-infer & scar-qw4-serve --self-test. */
typedef struct {
    int   had[SCAR_QW4_METAL_OVERRIDE_ENV_COUNT];
    char* val[SCAR_QW4_METAL_OVERRIDE_ENV_COUNT];
} ScarQw4SelfTestEnvGuard;

static inline void scar_qw4_tool_selftest_env_clear(ScarQw4SelfTestEnvGuard* g) {
    if (g == NULL) return;
    memset(g, 0, sizeof(*g));
    for (int i = 0; i < SCAR_QW4_METAL_OVERRIDE_ENV_COUNT; ++i) {
        const char* name = scar_qw4_metal_override_env_name(i);
        const char* prev = (name != NULL) ? getenv(name) : NULL;
        if (prev != NULL) {
            const size_t len = strlen(prev);
            char* copy = (char*)malloc(len + 1u);
            if (copy != NULL) {
                memcpy(copy, prev, len + 1u);
                g->val[i] = copy;
                g->had[i] = 1;
            }
        }
        if (name != NULL) (void)unsetenv(name);
    }
}

static inline void scar_qw4_tool_selftest_env_restore(ScarQw4SelfTestEnvGuard* g) {
    if (g == NULL) return;
    for (int i = 0; i < SCAR_QW4_METAL_OVERRIDE_ENV_COUNT; ++i) {
        const char* name = scar_qw4_metal_override_env_name(i);
        if (name != NULL) {
            if (g->had[i] && g->val[i] != NULL) (void)setenv(name, g->val[i], 1);
            else                                (void)unsetenv(name);
        }
        free(g->val[i]);
        g->val[i] = NULL;
        g->had[i] = 0;
    }
}

/* ============================================================================
 * DRY-First ChatML -> BPE -> ScarRingBank Preparation & Decode Loop Helpers
 * Shared by scar-qw4-serve, scar-qw4-infer, and scar_qw4_agent_gates.c
 * ============================================================================ */

typedef struct {
    char*                prompt;
    size_t               prompt_len;
    uint32_t*            ptoks;
    size_t               n_toks;
    uint8_t*             route_ids;
    uint32_t*            route_tags;
    uint32_t             sys_prefix_toks;
    uint32_t             turn_prefix_toks;
    uint32_t             n_supersede_bounds;
    uint32_t             n_diag_bounds;
    uint32_t             n_goal_toks;
    ScarQw4RingBankRoles roles;
} ScarQw4PreparedChatPrompt;

static inline void scar_qw4_tool_prepared_chat_prompt_free(ScarQw4PreparedChatPrompt* p) {
    if (p == NULL) return;
    free(p->prompt);
    free(p->ptoks);
    free(p->route_ids);
    free(p->route_tags);
    memset(p, 0, sizeof(*p));
}

/* Single-source ChatML + BPE + ScarRingBank structural span-to-route preparation.
 * Returns: 0 on success, -1 on invalid args / ChatML format failure, -2 on BPE empty/cap failure, -3 on OOM/route failure. */
static inline int scar_qw4_tool_prepare_chat_prompt(
    const ScarQw4ModelInfo* info,
    const ScarBpeView* bpe,
    const ScarQw4ChatRequest* req,
    size_t max_tokens_cap,
    int resolve_prefix_toks,
    int keep_prompt_text,
    ScarQw4PreparedChatPrompt* out_prep
) {
    if (info == NULL || bpe == NULL || req == NULL || out_prep == NULL ||
        max_tokens_cap == 0u || max_tokens_cap > (size_t)UINT32_MAX) return -1;
    memset(out_prep, 0, sizeof(*out_prep));

    scar_qw4_ring_bank_roles(info->num_ring_banks, info->ring_banks, &out_prep->roles);
    const int use_routed = (info->num_ring_banks >= 2u) ? 1 : 0;
    const int want_spans = (use_routed &&
                            (out_prep->roles.tool_bank != (uint8_t)SCAR_QW4_BANK_NONE ||
                             out_prep->roles.diag_bank != (uint8_t)SCAR_QW4_BANK_NONE ||
                             out_prep->roles.goal_bank != (uint8_t)SCAR_QW4_BANK_NONE)) ? 1 : 0;
    uint32_t span_flags = 0u;
    if (out_prep->roles.has_supersede || out_prep->roles.diag_bank != (uint8_t)SCAR_QW4_BANK_NONE) {
        span_flags |= SCAR_QW4_SPAN_OPT_SPECIALIZE;
    }
    if (out_prep->roles.goal_bank != (uint8_t)SCAR_QW4_BANK_NONE) {
        span_flags |= SCAR_QW4_SPAN_OPT_GOAL;
    }

    char* prompt_buf = NULL;
    size_t prompt_len = 0u;
    size_t sys_prefix_bytes = 0u;
    size_t turn_prefix_bytes = 0u;
    ScarQw4PromptSpan* spans = NULL;
    uint32_t num_spans = 0u;
    if (scar_qw4_format_chat_prompt_spans_ex(
            req, span_flags, &prompt_buf, &prompt_len, &sys_prefix_bytes, &turn_prefix_bytes,
            want_spans ? &spans : NULL, want_spans ? &num_spans : NULL) != 0) {
        return -1;
    }

    uint32_t* ptoks = NULL;
    size_t n_tok_sz = 0u;
    const int bpe_rc = scar_bpe_encode_alloc_capped(
        bpe, (const uint8_t*)prompt_buf, prompt_len, max_tokens_cap, &ptoks, &n_tok_sz);
    if (bpe_rc != 0) {
        free(spans);
        free(prompt_buf);
        return (bpe_rc == -2 || bpe_rc == -3) ? -2 : -3;
    }

    uint8_t*  route_ids  = NULL;
    uint32_t* route_tags = NULL;
    uint32_t  n_sup = 0u, n_diag = 0u, n_goal = 0u;
    if (use_routed) {
        route_ids = (uint8_t*)malloc(n_tok_sz);
        if (out_prep->roles.has_supersede) {
            size_t tag_bytes = 0u;
            if (scar_checked_mul_sz(n_tok_sz, sizeof(uint32_t), &tag_bytes) == 0) {
                route_tags = (uint32_t*)malloc(tag_bytes);
            }
        }
        if (route_ids == NULL || (out_prep->roles.has_supersede && route_tags == NULL) ||
            scar_qw4_map_spans_to_token_routes(
                bpe, prompt_buf, prompt_len, ptoks, (uint32_t)n_tok_sz,
                spans, num_spans, &out_prep->roles, route_ids, route_tags) != 0) {
            free(route_tags);
            free(route_ids);
            free(spans);
            free(prompt_buf);
            free(ptoks);
            return -3;
        }
        for (size_t ti = 0u; ti < n_tok_sz; ++ti) {
            const uint8_t r = route_ids[ti];
            if ((r & (uint8_t)SCAR_QW4_ROUTE_SUPERSEDE_BEFORE) != 0u) n_sup++;
            if ((r & (uint8_t)SCAR_QW4_ROUTE_CLEAR_BEFORE) != 0u)     n_diag++;
            if (out_prep->roles.goal_bank != (uint8_t)SCAR_QW4_BANK_NONE &&
                (uint8_t)(r & (uint8_t)SCAR_QW4_ROUTE_BANK_MASK) == out_prep->roles.goal_bank) {
                n_goal++;
            }
        }
    }
    free(spans);

    uint32_t sys_toks = 0u;
    uint32_t turn_toks = 0u;
    if (resolve_prefix_toks != 0) {
        sys_toks  = scar_qw4_resolve_prefix_token_len(bpe, prompt_buf, prompt_len, ptoks, (uint32_t)n_tok_sz, sys_prefix_bytes);
        turn_toks = scar_qw4_resolve_prefix_token_len(bpe, prompt_buf, prompt_len, ptoks, (uint32_t)n_tok_sz, turn_prefix_bytes);
    }

    if (keep_prompt_text != 0) {
        out_prep->prompt     = prompt_buf;
        out_prep->prompt_len = prompt_len;
    } else {
        free(prompt_buf);
    }
    out_prep->ptoks              = ptoks;
    out_prep->n_toks             = n_tok_sz;
    out_prep->route_ids          = route_ids;
    out_prep->route_tags         = route_tags;
    out_prep->sys_prefix_toks    = sys_toks;
    out_prep->turn_prefix_toks   = turn_toks;
    out_prep->n_supersede_bounds = n_sup;
    out_prep->n_diag_bounds      = n_diag;
    out_prep->n_goal_toks        = n_goal;
    return 0;
}

typedef int (*ScarQw4ToolEmitTokFn)(
    uint32_t tok,
    const uint8_t* bytes_opt,
    uint32_t len,
    int is_brake_close,
    const ScarQw4StepMetrics* pred_m,
    void* user_ctx
);

typedef struct {
    const ScarQw4BackendOps*     ops;
    const ScarBpeView*           bpe_opt;
    ScarQw4LiveThinkRouter*      think_rt;
    ScarQw4TokenDrafter*         drafter_opt;
    ScarQw4GrammarSampler*       grammar_opt;    /* Wave 1B-B: optional sovereign Tsallis-1.5 Grammar PDA */
    float*                       logits_buf_opt; /* Reusable [vocab_size] raw logits scratch (filled by prefill for token #0) */
    uint32_t                     vocab_size;
    int                          has_last_prompt_tok;
    uint32_t                     last_prompt_tok; /* Last stepped prompt token (for exact Token #0 recent-ring mirror) */
    uint32_t                     max_tokens;
    uint32_t                     spec_draft;
    ScarQw4StepMetrics           init_metrics;
    const volatile sig_atomic_t* stop_flag_opt;
    ScarQw4ToolEmitTokFn         on_token;
    void*                        user_ctx;
} ScarQw4ToolGenParams;

typedef struct {
    uint32_t           gen_tokens;
    uint32_t           stepped_gen;
    uint32_t           vacuum_hit;
    uint32_t           stop_token_hit;
    uint32_t           think_brake_fired;
    int64_t            max_delta_bytes;
    uint64_t           total_uscar_hits;
    double             m8_sum;
    float              m8_min;
    uint32_t           m8_cnt;
    double             decode_ms;
    ScarQw4StepMetrics last_metrics;
    ScarQw4SpecStats   spec_stats;
} ScarQw4ToolGenStats;

/* Single-source Law-9 vacuum-first + ThinkRing + speculative verify + MDL/budget brake decode loop.
 * Always calls scar_qw4_live_think_router_wipe_ephemeral() before returning.
 * Return codes: 0 = clean end (stop token / vacuum / stop string / max_tokens),
 *              -1 = engine step error, -2 = on_token callback error (< 0), -3 = stop_flag_opt abort. */
static inline int scar_qw4_tool_generate_loop(
    const ScarQw4ToolGenParams* p,
    ScarQw4ToolGenStats* out_st
) {
    if (p == NULL || out_st == NULL || p->ops == NULL || p->think_rt == NULL) return -1;
    memset(out_st, 0, sizeof(*out_st));

    ScarQw4StepMetrics last_m     = p->init_metrics;
    const int use_grammar = (p->grammar_opt != NULL && p->logits_buf_opt != NULL &&
                             p->bpe_opt != NULL && p->vocab_size > 0u) ? 1 : 0;
    if (use_grammar) {
        /* Mirror engine prefill readout semantics: clear -> push(last_prompt_tok) -> select -> clear */
        scar_qw4_grammar_clear_recent(p->grammar_opt);
        if (p->has_last_prompt_tok) {
            scar_qw4_grammar_push_recent(p->grammar_opt, p->last_prompt_tok);
        }
        if (scar_qw4_grammar_select_token_tsallis15(
                p->grammar_opt, p->bpe_opt, p->logits_buf_opt, p->vocab_size, &last_m) != 0) {
            return -1;
        }
        scar_qw4_grammar_clear_recent(p->grammar_opt);
    }
    ScarQw4StepMetrics cur_pred_m = last_m;
    uint32_t           cur_tok    = last_m.chosen_token;
    uint32_t           cur_vac    = last_m.is_vacuum;
    out_st->m8_sum                = (double)last_m.cap_margin_m8;
    out_st->m8_min                = last_m.cap_margin_m8;
    out_st->m8_cnt                = 1u;
    if (last_m.delta_bytes != 0) out_st->max_delta_bytes = last_m.delta_bytes;

    const double t_dec0 = scar_monotonic_ms();
    int rc = 0;
    while (out_st->gen_tokens < p->max_tokens) {
        if (p->stop_flag_opt != NULL && *p->stop_flag_opt != 0) {
            rc = -3;
            break;
        }
        /* Law-9 strict precedence: check 0xFFFFFFFFu epistemic vacuum BEFORE stop-token or BPE lookup. */
        if (cur_vac != 0u || cur_tok == SCAR_QW4_VACUUM_TOKEN_SENTINEL) {
            out_st->vacuum_hit = 1u;
            break;
        }
        const uint8_t* ptr = NULL;
        uint32_t       tlen = 0u;
        if (p->bpe_opt != NULL) {
            if (scar_qw4_is_stop_token(p->bpe_opt, cur_tok)) {
                out_st->stop_token_hit = 1u;
                break;
            }
            (void)scar_bpe_token_bytes(p->bpe_opt, cur_tok, &ptr, &tlen);
        }
        int cb_stop = 0;
        if (p->on_token != NULL) {
            int cb_rc = p->on_token(cur_tok, ptr, tlen, 0, &cur_pred_m, p->user_ctx);
            if (cb_rc < 0) { rc = -2; break; }
            if (cb_rc > 0) cb_stop = 1;
        }
        if (use_grammar) {
            if (scar_qw4_grammar_accept_committed_token(p->grammar_opt, p->bpe_opt, cur_tok) != 0) {
                rc = -1;
                break;
            }
        }
        if (p->drafter_opt != NULL && !use_grammar) scar_qw4_token_drafter_push(p->drafter_opt, cur_tok);
        out_st->gen_tokens++;
        if (cb_stop != 0) break;

        if (out_st->gen_tokens < p->max_tokens) {
            if (p->stop_flag_opt != NULL && *p->stop_flag_opt != 0) {
                rc = -3;
                break;
            }
            uint32_t           stepped_toks[SCAR_QW4_SPEC_MAX_BATCH];
            ScarQw4StepMetrics stepped_m[SCAR_QW4_SPEC_MAX_BATCH];
            uint32_t           n_stepped = 0u;
            if (use_grammar) {
                int cleared_rec = 0;
                if (scar_qw4_live_think_router_step_token_ex(
                        p->think_rt, p->ops, cur_tok, ptr, (size_t)tlen,
                        p->logits_buf_opt, &cleared_rec, &stepped_m[0]) != 0) {
                    rc = -1;
                    break;
                }
                if (cleared_rec) {
                    /* Engine ran clear -> step(cur_tok) [samples with cur_tok in recent_tokens] -> clear */
                    scar_qw4_grammar_clear_recent(p->grammar_opt);
                    scar_qw4_grammar_push_recent(p->grammar_opt, cur_tok);
                } else {
                    scar_qw4_grammar_push_recent(p->grammar_opt, cur_tok);
                }
                if (scar_qw4_grammar_select_token_tsallis15(
                        p->grammar_opt, p->bpe_opt, p->logits_buf_opt, p->vocab_size, &stepped_m[0]) != 0) {
                    rc = -1;
                    break;
                }
                if (cleared_rec) scar_qw4_grammar_clear_recent(p->grammar_opt);
                stepped_toks[0] = cur_tok;
                n_stepped       = 1u;
                out_st->spec_stats.fallback_steps++;
            } else if (scar_qw4_live_think_router_step_spec(
                    p->think_rt, p->ops, p->bpe_opt, p->drafter_opt, p->spec_draft,
                    p->max_tokens - out_st->gen_tokens, cur_tok, ptr, (size_t)tlen, &last_m,
                    stepped_toks, stepped_m, &n_stepped, &out_st->spec_stats) != 0 || n_stepped == 0u) {
                rc = -1;
                break;
            }
            out_st->stepped_gen += n_stepped;
            for (uint32_t si = 0u; si < n_stepped; ++si) {
                if (stepped_m[si].delta_bytes != 0) out_st->max_delta_bytes = stepped_m[si].delta_bytes;
                if (stepped_m[si].cap_margin_m8 < out_st->m8_min) out_st->m8_min = stepped_m[si].cap_margin_m8;
                out_st->m8_sum += (double)stepped_m[si].cap_margin_m8;
                out_st->m8_cnt++;
                out_st->total_uscar_hits += (uint64_t)stepped_m[si].uscar_hits;
            }
            int early_stop = 0;
            for (uint32_t si = 1u; si < n_stepped && out_st->gen_tokens < p->max_tokens; ++si) {
                const uint32_t dtok = stepped_toks[si];
                const uint8_t* dptr = NULL;
                uint32_t       dtlen = 0u;
                if (p->bpe_opt != NULL) (void)scar_bpe_token_bytes(p->bpe_opt, dtok, &dptr, &dtlen);
                int d_cb_stop = 0;
                if (p->on_token != NULL) {
                    int cb_rc = p->on_token(dtok, dptr, dtlen, 0, &stepped_m[si - 1u], p->user_ctx);
                    if (cb_rc < 0) { rc = -2; early_stop = 1; break; }
                    if (cb_rc > 0) d_cb_stop = 1;
                }
                if (p->drafter_opt != NULL) scar_qw4_token_drafter_push(p->drafter_opt, dtok);
                out_st->gen_tokens++;
                if (d_cb_stop != 0) { early_stop = 1; break; }
            }
            if (early_stop != 0) {
                last_m = stepped_m[n_stepped - 1u];
                break;
            }
            last_m = stepped_m[n_stepped - 1u];
            const uint32_t last_stepped_tok = stepped_toks[n_stepped - 1u];
            /* Law-9 strict precedence: NEVER mask a 0xFFFFFFFFu epistemic vacuum or stop token via think-brake injection. */
            if (p->bpe_opt != NULL && out_st->gen_tokens < p->max_tokens &&
                last_m.is_vacuum == 0u && last_m.chosen_token != SCAR_QW4_VACUUM_TOKEN_SENTINEL &&
                !scar_qw4_is_stop_token(p->bpe_opt, last_m.chosen_token) &&
                scar_qw4_live_think_router_check_brake(p->think_rt, last_stepped_tok)) {
                if (p->stop_flag_opt != NULL && *p->stop_flag_opt != 0) {
                    rc = -3;
                    break;
                }
                uint32_t close_toks[SCAR_QW4_THINK_CLOSE_MAX_TOKS];
                uint32_t n_close = 0u;
                const uint32_t rem_budget = p->max_tokens - out_st->gen_tokens;
                const int brc = scar_qw4_live_think_router_force_close_think_ex(
                    p->think_rt, p->ops, p->bpe_opt, rem_budget, close_toks, &n_close,
                    use_grammar ? p->logits_buf_opt : NULL, &last_m);
                if (brc < 0) { rc = -1; break; }
                if (brc > 0) {
                    out_st->think_brake_fired = 1u;
                    out_st->stepped_gen += n_close;
                    if (use_grammar) {
                        for (uint32_t ci = 0u; ci < n_close; ++ci) {
                            if (scar_qw4_grammar_accept_committed_token(p->grammar_opt, p->bpe_opt, close_toks[ci]) != 0) {
                                rc = -1;
                                break;
                            }
                        }
                        if (rc != 0) break;
                        scar_qw4_grammar_clear_recent(p->grammar_opt);
                        /* All 3 engine backends push token_id into recent_tokens even when SCAR_QW4_STEP_SKIP_READOUT
                         * is set, so at close_toks[n_close - 1] readout recent_tokens holds close_toks[0..n_close - 1]. */
                        for (uint32_t ci = 0u; ci < n_close; ++ci) {
                            scar_qw4_grammar_push_recent(p->grammar_opt, close_toks[ci]);
                        }
                        if (scar_qw4_grammar_select_token_tsallis15(
                                p->grammar_opt, p->bpe_opt, p->logits_buf_opt, p->vocab_size, &last_m) != 0) {
                            rc = -1;
                            break;
                        }
                        scar_qw4_grammar_clear_recent(p->grammar_opt);
                    }
                    if (last_m.delta_bytes != 0) out_st->max_delta_bytes = last_m.delta_bytes;
                    if (last_m.cap_margin_m8 < out_st->m8_min) out_st->m8_min = last_m.cap_margin_m8;
                    out_st->m8_sum += (double)last_m.cap_margin_m8;
                    out_st->m8_cnt++;
                    out_st->total_uscar_hits += last_m.batch_uscar_hits;
                    for (uint32_t ci = 0u; ci < n_close; ++ci) {
                        const uint8_t* cptr = NULL;
                        uint32_t       ctlen = 0u;
                        (void)scar_bpe_token_bytes(p->bpe_opt, close_toks[ci], &cptr, &ctlen);
                        int c_cb_stop = 0;
                        if (p->on_token != NULL) {
                            int cb_rc = p->on_token(close_toks[ci], cptr, ctlen, 1, &last_m, p->user_ctx);
                            if (cb_rc < 0) { rc = -2; early_stop = 1; break; }
                            if (cb_rc > 0) c_cb_stop = 1;
                        }
                        if (p->drafter_opt != NULL && !use_grammar) scar_qw4_token_drafter_push(p->drafter_opt, close_toks[ci]);
                        out_st->gen_tokens++;
                        if (c_cb_stop != 0) { early_stop = 1; break; }
                    }
                    if (rc != 0 || early_stop != 0) break;
                }
            }
            cur_tok    = last_m.chosen_token;
            cur_vac    = last_m.is_vacuum;
            cur_pred_m = last_m;
        }
    }
    out_st->decode_ms    = scar_monotonic_ms() - t_dec0;
    out_st->last_metrics = last_m;
    scar_qw4_live_think_router_wipe_ephemeral(p->think_rt, p->ops);
    return rc;
}

/* Wave L2 (L-A/R2) / Wave U1 DRY: Shared mid-prefill & pre-capture Biorth -> .uscar v2 stride hook context & callback
 * used by scar_qw4_infer.c, scar_qw4_serve.c, and scar_qw4_agent_gates.c (--auto-rrr). */
typedef struct {
    ScarQw4PrefixCache* cache_opt;
    const char*         log_tag_opt;
    uint64_t*           io_uscar_epoch_opt;
    uint64_t*           io_drain_mints_opt;
    uint64_t*           out_last_hash_opt;
    uint32_t*           out_last_obs_opt;
    int                 ran;
    int                 minted;
} ScarQw4ToolPrefillRrrCtx;

static inline int scar_qw4_tool_prefill_rrr_hook(
    const ScarQw4BackendOps* ops,
    uint32_t tokens_prefilled,
    void* user_ctx
) {
    ScarQw4ToolPrefillRrrCtx* rctx = (ScarQw4ToolPrefillRrrCtx*)user_ctx;
    if (rctx != NULL) rctx->ran = 1;
    uint32_t obs = 0u;
    uint64_t h   = 0ULL;
    int mutated  = 0;
    int drc = scar_qw4_tool_run_auto_rrr_drain(
        ops,
        (rctx != NULL) ? rctx->cache_opt : NULL,
        (rctx != NULL) ? rctx->io_uscar_epoch_opt : NULL,
        0, &obs, &h, &mutated);
    if (mutated && rctx != NULL) rctx->minted = 1;
    if ((drc > 0 || drc == -2) && rctx != NULL) {
        if (rctx->io_drain_mints_opt != NULL) (*rctx->io_drain_mints_opt)++;
        if (rctx->out_last_hash_opt != NULL)  *rctx->out_last_hash_opt = h;
        if (rctx->out_last_obs_opt != NULL)   *rctx->out_last_obs_opt = obs;
        if (rctx->log_tag_opt != NULL) {
            printf("%s auto_rrr_prefill_drain tok=%u hash=0x%016llx obs=%u\n",
                   rctx->log_tag_opt, tokens_prefilled, (unsigned long long)h, obs);
            (void)fflush(stdout);
        }
    }
    return (drc < 0) ? -1 : 0;
}

/* Wave L2 (L-A/R2) DRY: Creates an isolated O_EXCL ephemeral 32x8 .uscar v2 store matching model_path's d_model.
 * Law-10 anti-clobber: NEVER unlinks a pre-existing path; retries unique suffixes with ENOENT + O_EXCL.
 * (top_m_buckets is upgraded to SCAR_USCAR_TOP_M_MAX=6 on the first drain mint inside scar_qw4_drain_biorth_ring_to_uscar.) */
static inline int scar_qw4_tool_create_ephemeral_uscar_for_model(
    const char* prog_tag,
    const char* model_path,
    const char* tag_prefix,
    uint32_t nonce,
    char* out_path,
    size_t out_cap
) {
    const char* tag = (prog_tag != NULL) ? prog_tag : "scar-qw4";
    if (model_path == NULL || tag_prefix == NULL || out_path == NULL || out_cap < 32u) return -1;
    out_path[0] = '\0';
    uint32_t model_d = 0u;
    if (scar_qw4_tool_read_model_d_model(tag, model_path, &model_d) != 0) {
        return -1;
    }
    for (uint32_t attempt = 0u; attempt < 32u; ++attempt) {
        if (scar_fmt_tmp_path(out_path, out_cap, "%s_%lu_%u_%u.uscar",
                              tag_prefix, (unsigned long)getpid(), nonce, attempt) != 0) {
            out_path[0] = '\0';
            return -1;
        }
        if (!scar_file_is_absent_enoent(out_path)) continue;
        if (uscar_v2_create_file_excl(out_path, model_d, model_d,
                                      32u, 8u, (uint16_t)SCAR_QW4_USCAR_DEFAULT_RANK, NULL, NULL) == 0) {
            return 0;
        }
    }
    fprintf(stderr, "%s failed creating ephemeral O_EXCL .uscar v2 for '%s'\n", tag, model_path);
    out_path[0] = '\0';
    return -1;
}

/* Backend-agnostic Daily Agentic Intelligence Gate Suite (implemented in tools/poc/scar_qw4_agent_gates.c). */
typedef struct {
    const char* selector;       /* "core", "long", "all", or "G01".."G10" / full gate ID */
    uint32_t    long_tokens;    /* Horizon target for G09/G10 [256..65536] (0 => default 16384) */
    uint32_t    max_tokens_ovr; /* 0 => per-gate default; >0 => explicit CLI override */
    uint32_t    think_budget;   /* Effective <think> token cap (0 = off when think_budget_set != 0) */
    int         think_budget_set; /* 0 => proportional per-gate default (50% of gate_max_toks); 1 => explicit think_budget */
    uint32_t    spec_draft;     /* Sovereign O(1) speculative draft horizon [0..8] */
    uint32_t    seed;           /* 0 = deterministic regression baseline; >0 = permutation seed */
    int         think_cycle_brake;
    int         verbose;
    int         auto_rrr_drain; /* Wave L2 (L-A): mid-prefill RRR drain + per-gate GDPR wipe isolation */
    float       base_inv_temp;
    float       base_vacuum_kappa;
    float       base_anti_loop;
} ScarQw4AgentGatesOpts;

#ifdef __cplusplus
extern "C" {
#endif

int scar_qw4_agent_gates_selector_valid(const char* selector);

int scar_qw4_run_agent_gates(
    const ScarQw4BackendOps* ops,
    const ScarQw4ModelInfo* info,
    const ScarQw4AgentGatesOpts* opts
);

int scar_qw4_agent_gates_selftest(void);

#ifdef __cplusplus
}
#endif

#endif /* SCAR_QW4_TOOL_COMMON_H */
