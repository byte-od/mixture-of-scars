/*
 * native/src/cli/scar_lean_main.c
 *
 * Sovereign 100% Python-Free Executable (`build/scar_lean`) for Scar Lean (8-Stage L1..L8):
 *   - Compiles cleanly as C11 (`cc -std=c11`) AND CUDA C++20 (`nvcc -x cu -std=c++20` with SCAR_HAS_CUDA=1)
 *     AND links Zero-Copy Apple Metal (`ScarMetalEngine` when SCAR_HAS_METAL=1).
 *   - Subcommands:
 *       1. `scar_lean train` — @no_grad T=0 pure crystal training -> 0.0-drift .sfield.scar v9 export
 *       2. `scar_lean infer` — O(1) SCache causal byte-by-byte UTF-8 generation (auto|cuda|metal|cpu)
 *       3. `scar_lean bench` — Native benchmark: Lean (ProperTime OFF) vs ProperTime ON (D1) vs Full Multi-Organ,
 *                              SCache O(1) delta_bytes == 0 across T=32..2048, and 0.0-drift export (+ Metal/CUDA parity)
 */

#if !defined(_POSIX_C_SOURCE) || _POSIX_C_SOURCE < 200809L
#define _POSIX_C_SOURCE 200809L
#endif

#include "scar_cli_args.h"
#include "scar_codec_internal.h"
#include "scar_model_layout.h"

#include <ctype.h>
#include <errno.h>
#include <float.h>
#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

static const char* kSyntheticLeanCorpus =
    "Scar Lean L1..L8 Sovereign Native Architecture: Gosset E8 1.000 bpw lattice + "
    "Rational C1 2-bit ternary scars + SCache O(1) Chunkwise WY associative memory + "
    "Symplectic Cayley-Woodbury Schur-Strang flow + Tsallis-1.5 spherical cap simplex.\n"
    "Zero-PyTorch, Zero-Python, Zero-Autograd, Zero-Gaussian harmonic initialization from T=0.\n";

static int scar_lean_reserve_unique_tmp_path(const char* dst_path, char** out_tmp) {
    *out_tmp = NULL;
    if (dst_path == NULL || dst_path[0] == '\0') return -1;
    size_t dlen = strlen(dst_path);
    size_t cap = 0u;
    if (scar_checked_add_sz(dlen, 64u, &cap) != 0) return -1;
    char* buf = (char*)malloc(cap);
    if (buf == NULL) return -1;
    int fd = scar_open_unique_tmp_fd(dst_path, buf, cap);
    if (fd < 0) {
        free(buf);
        return -1;
    }
    close(fd);
    *out_tmp = buf;
    return 0;
}

static int scar_lean_ensure_uscar_dim(const char* uscar_path, uint32_t target_d) {
    if (uscar_path == NULL || uscar_path[0] == '\0') return 0;
    int rc_u = uscar_v2_verify_or_create_for_dim(uscar_path, target_d, target_d, 16u, 16u, 8u, 0, 1);
    if (rc_u == -4) {
        fprintf(stderr, "Error: existing --uscar '%s' does not match target model dimension d=%u\n",
                uscar_path, target_d);
        return -1;
    }
    if (rc_u != 0) {
        fprintf(stderr, "Error: failed verifying or creating --uscar '%s' at d=%u\n", uscar_path, target_d);
        return -1;
    }
    return 0;
}

static void fill_synthetic_batch(
    uint8_t* dst,
    uint32_t B,
    uint32_t T,
    uint64_t step
) {
    const uint8_t* corp = (const uint8_t*)kSyntheticLeanCorpus;
    size_t clen = strlen(kSyntheticLeanCorpus);
    for (uint32_t b = 0u; b < B; ++b) {
        size_t off = (size_t)((step * 17ULL + (uint64_t)b * 53ULL) % (uint64_t)clen);
        uint8_t* row = dst + (size_t)b * (size_t)T;
        for (uint32_t t = 0u; t < T; ++t) {
            row[t] = corp[(off + (size_t)t) % clen];
        }
    }
}

static void print_usage(const char* prog) {
    printf("Usage:\n");
    printf("  %s train [--auto-grow|--promote-titan] [--d-model 64] [--steps 24] [--batch 4] [--seq-len 128]\n", prog);
    printf("           [--experts 4] [--topk 1] [--grow-d-world 0] [--grow-cycles 0] [--grow-experts 0] [--grow-topk 0]\n");
    printf("           [--min-lean-steps 0] [--max-lean-steps 0] [--voronoi-thresh 0.0025] [--plateau-tol 0.010]\n");
    printf("           [--base-rank 4] [--scar-rank 4] [--mos-rank 4] [--proper-time 0|1] [--enable-3d 0|1] [--shard <path>]\n");
    printf("           [--lr-e8 0.08] [--lr-pole 0.08] [--cosine-lr] [--lr-min-scale 0.10] [--warmup-steps 0]\n");
    printf("           [--uscar <path>] [--stel <path>] --out <out.sfield.scar>\n");
    printf("  %s infer --model <path.sfield.scar> [--uscar <path>] [--backend auto|cuda|metal|cpu]\n", prog);
    printf("           [--prompt <utf8>] [--gen-bytes 64] [--ghost-branches 4] [--ghost-horizon 6] [--anti-loop 0.35]\n");
    printf("           [--3d] [--3d-points 192] [--3d-steps 8] [--3d-out <out.ply>]\n");
    printf("  %s eval  --model <path.sfield.scar> --val-shard <val.scarshard> [--ref-shard <train.scarshard>]\n", prog);
    printf("           [--uscar <path>] [--backend auto|cuda|metal|cpu] [--batch 4] [--seq-len 512] [--windows 4]\n");
    printf("           [--seed 70001] [--ghost-branches 4] [--ghost-horizon 8] [--anti-loop 0.35]\n");
    printf("  %s bench [--d-model 64] [--batch 4] [--seq-len 128] [--steps 16]\n", prog);
}

/* ============================================================================
 * 1. Subcommand: `scar_lean train`
 * ============================================================================ */

static int parse_f32_nonneg_arg(const char* flag, const char* s, float* out_v) {
    return scar_cli_parse_f32_nonneg("Error:", flag, s, out_v);
}

static int parse_u32_bounded(
    const char* flag,
    const char* s,
    uint32_t min_v,
    uint32_t max_v,
    uint32_t* out_v
) {
    return scar_cli_parse_u32_bounded("Error:", flag, s, min_v, max_v, out_v);
}

static int cmd_train(int argc, char** argv) {
    int      auto_grow      = 0;
    uint32_t d_model        = 64u;
    uint32_t steps          = 24u;
    uint32_t batch          = 4u;
    uint32_t seq_len        = 128u;
    uint32_t experts        = 4u;
    uint32_t topk           = 1u;
    uint32_t grow_d_world   = 0u;
    uint32_t grow_cycles    = 0u;
    uint32_t grow_experts   = 0u;
    uint32_t grow_topk      = 0u;
    uint32_t min_lean_steps = 0u;
    uint32_t max_lean_steps = 0u;
    float    voronoi_thresh = 0.0025f;
    float    plateau_tol    = 0.010f;
    uint32_t base_rank      = 4u;
    int      has_base_rank  = 0;
    uint32_t scar_rank_ovr  = 0u;
    int      has_scar_rank  = 0;
    uint32_t mos_rank       = 4u;
    uint32_t prop_time      = 0u;
    int      has_3d_ovr     = 0;
    uint32_t enable_3d      = 0u;
    float    lr_e8          = 0.08f;
    float    lr_pole        = 0.08f;
    int      cosine_lr      = 0;
    float    lr_min_scale   = 0.10f;
    uint32_t warmup_steps   = 0u;
    const char* shard_path = NULL;
    const char* uscar_path = NULL;
    const char* stel_path  = NULL;
    const char* out_path   = NULL;

    for (int i = 2; i < argc; ++i) {
        if (scar_cli_is_help_arg(argv[i])) { print_usage(argv[0]); return 0; }
        else if (strcmp(argv[i], "--auto-grow") == 0 || strcmp(argv[i], "--promote-titan") == 0) auto_grow = 1;
        else if (strcmp(argv[i], "--d-model") == 0) {
            if (i + 1 >= argc) { fprintf(stderr, "Error: missing value for '%s'\n", argv[i]); return 1; }
            if (scar_cli_parse_u32_mult64("Error:", "--d-model", argv[++i], 0, &d_model) != 0) return 1;
        }
        else if (strcmp(argv[i], "--steps") == 0) { if (i + 1 >= argc) { fprintf(stderr, "Error: missing value for '%s'\n", argv[i]); return 1; } if (parse_u32_bounded("--steps", argv[++i], 1u, 1000000000u, &steps) != 0) return 1; }
        else if (strcmp(argv[i], "--batch") == 0) { if (i + 1 >= argc) { fprintf(stderr, "Error: missing value for '%s'\n", argv[i]); return 1; } if (parse_u32_bounded("--batch", argv[++i], 1u, 65535u, &batch) != 0) return 1; }
        else if (strcmp(argv[i], "--seq-len") == 0) { if (i + 1 >= argc) { fprintf(stderr, "Error: missing value for '%s'\n", argv[i]); return 1; } if (parse_u32_bounded("--seq-len", argv[++i], 2u, 1073741824u, &seq_len) != 0) return 1; }
        else if (strcmp(argv[i], "--experts") == 0) { if (i + 1 >= argc) { fprintf(stderr, "Error: missing value for '%s'\n", argv[i]); return 1; } if (parse_u32_bounded("--experts", argv[++i], 0u, SCAR_MAX_MOS_EXPERTS, &experts) != 0) return 1; }
        else if (strcmp(argv[i], "--topk") == 0) { if (i + 1 >= argc) { fprintf(stderr, "Error: missing value for '%s'\n", argv[i]); return 1; } if (parse_u32_bounded("--topk", argv[++i], 0u, SCAR_MOS_MAX_TOPK, &topk) != 0) return 1; }
        else if (strcmp(argv[i], "--grow-d-world") == 0) { if (i + 1 >= argc) { fprintf(stderr, "Error: missing value for '%s'\n", argv[i]); return 1; } if (scar_cli_parse_u32_mult64("Error:", "--grow-d-world", argv[++i], 1, &grow_d_world) != 0) return 1; }
        else if (strcmp(argv[i], "--grow-cycles") == 0) { if (i + 1 >= argc) { fprintf(stderr, "Error: missing value for '%s'\n", argv[i]); return 1; } if (parse_u32_bounded("--grow-cycles", argv[++i], 0u, SCAR_MAX_MACRO_CYCLES, &grow_cycles) != 0) return 1; }
        else if (strcmp(argv[i], "--grow-experts") == 0) { if (i + 1 >= argc) { fprintf(stderr, "Error: missing value for '%s'\n", argv[i]); return 1; } if (parse_u32_bounded("--grow-experts", argv[++i], 0u, SCAR_MAX_MOS_EXPERTS, &grow_experts) != 0) return 1; }
        else if (strcmp(argv[i], "--grow-topk") == 0) { if (i + 1 >= argc) { fprintf(stderr, "Error: missing value for '%s'\n", argv[i]); return 1; } if (parse_u32_bounded("--grow-topk", argv[++i], 0u, SCAR_MOS_MAX_TOPK, &grow_topk) != 0) return 1; }
        else if (strcmp(argv[i], "--min-lean-steps") == 0) { if (i + 1 >= argc) { fprintf(stderr, "Error: missing value for '%s'\n", argv[i]); return 1; } if (parse_u32_bounded("--min-lean-steps", argv[++i], 0u, 1000000000u, &min_lean_steps) != 0) return 1; }
        else if (strcmp(argv[i], "--max-lean-steps") == 0) { if (i + 1 >= argc) { fprintf(stderr, "Error: missing value for '%s'\n", argv[i]); return 1; } if (parse_u32_bounded("--max-lean-steps", argv[++i], 0u, 1000000000u, &max_lean_steps) != 0) return 1; }
        else if (strcmp(argv[i], "--voronoi-thresh") == 0) { if (i + 1 >= argc) { fprintf(stderr, "Error: missing value for '%s'\n", argv[i]); return 1; } if (parse_f32_nonneg_arg("--voronoi-thresh", argv[++i], &voronoi_thresh) != 0) return 1; }
        else if (strcmp(argv[i], "--plateau-tol") == 0) { if (i + 1 >= argc) { fprintf(stderr, "Error: missing value for '%s'\n", argv[i]); return 1; } if (parse_f32_nonneg_arg("--plateau-tol", argv[++i], &plateau_tol) != 0) return 1; }
        else if (strcmp(argv[i], "--base-rank") == 0) { if (i + 1 >= argc) { fprintf(stderr, "Error: missing value for '%s'\n", argv[i]); return 1; } if (parse_u32_bounded("--base-rank", argv[++i], 1u, 65535u, &base_rank) != 0) return 1; has_base_rank = 1; }
        else if (strcmp(argv[i], "--scar-rank") == 0) { if (i + 1 >= argc) { fprintf(stderr, "Error: missing value for '%s'\n", argv[i]); return 1; } if (parse_u32_bounded("--scar-rank", argv[++i], 1u, 65535u, &scar_rank_ovr) != 0) return 1; has_scar_rank = 1; }
        else if (strcmp(argv[i], "--mos-rank") == 0) { if (i + 1 >= argc) { fprintf(stderr, "Error: missing value for '%s'\n", argv[i]); return 1; } if (parse_u32_bounded("--mos-rank", argv[++i], 0u, 65535u, &mos_rank) != 0) return 1; }
        else if (strcmp(argv[i], "--proper-time") == 0) { if (i + 1 >= argc) { fprintf(stderr, "Error: missing value for '%s'\n", argv[i]); return 1; } if (parse_u32_bounded("--proper-time", argv[++i], 0u, 1u, &prop_time) != 0) return 1; }
        else if (strcmp(argv[i], "--enable-3d") == 0) { if (i + 1 >= argc) { fprintf(stderr, "Error: missing value for '%s'\n", argv[i]); return 1; } if (parse_u32_bounded("--enable-3d", argv[++i], 0u, 1u, &enable_3d) != 0) return 1; has_3d_ovr = 1; }
        else if (strcmp(argv[i], "--3d") == 0) { enable_3d = 1u; has_3d_ovr = 1; }
        else if (strcmp(argv[i], "--lr-e8") == 0) { if (i + 1 >= argc) { fprintf(stderr, "Error: missing value for '%s'\n", argv[i]); return 1; } if (parse_f32_nonneg_arg("--lr-e8", argv[++i], &lr_e8) != 0) return 1; }
        else if (strcmp(argv[i], "--lr-pole") == 0) { if (i + 1 >= argc) { fprintf(stderr, "Error: missing value for '%s'\n", argv[i]); return 1; } if (parse_f32_nonneg_arg("--lr-pole", argv[++i], &lr_pole) != 0) return 1; }
        else if (strcmp(argv[i], "--cosine-lr") == 0) { cosine_lr = 1; }
        else if (strcmp(argv[i], "--lr-min-scale") == 0) {
            if (i + 1 >= argc) { fprintf(stderr, "Error: missing value for '%s'\n", argv[i]); return 1; }
            if (scar_cli_parse_f32_bounded("Error:", "--lr-min-scale", argv[++i], 0.0f, 1.0f, &lr_min_scale) != 0) {
                return 1;
            }
            cosine_lr = 1;
        }
        else if (strcmp(argv[i], "--warmup-steps") == 0) {
            if (i + 1 >= argc) { fprintf(stderr, "Error: missing value for '%s'\n", argv[i]); return 1; }
            if (parse_u32_bounded("--warmup-steps", argv[++i], 0u, 1000000000u, &warmup_steps) != 0) return 1;
        }
        else if (strcmp(argv[i], "--shard") == 0) { if (scar_cli_parse_path_arg("Error:", "--shard", argc, argv, &i, &shard_path) != 0) return 1; }
        else if (strcmp(argv[i], "--uscar") == 0) { if (scar_cli_parse_path_arg("Error:", "--uscar", argc, argv, &i, &uscar_path) != 0) return 1; }
        else if (strcmp(argv[i], "--stel") == 0) { if (scar_cli_parse_path_arg("Error:", "--stel", argc, argv, &i, &stel_path) != 0) return 1; }
        else if (strcmp(argv[i], "--out") == 0) { if (scar_cli_parse_path_arg("Error:", "--out", argc, argv, &i, &out_path) != 0) return 1; }
        else {
            fprintf(stderr, "Error: unknown argument '%s'\n", argv[i]);
            return 1;
        }
    }

    if (out_path == NULL || batch == 0u || seq_len < 2u || steps == 0u ||
        (grow_d_world != 0u && (grow_d_world < 64u || grow_d_world > SCAR_MAX_DIM_ALIGN64 || (grow_d_world & 63u) != 0u)) ||
        (uint64_t)batch * (uint64_t)seq_len > (uint64_t)INT32_MAX ||
        (size_t)batch > SIZE_MAX / (size_t)seq_len) {
        fprintf(stderr, "Error: `scar_lean train` requires `--out <out.sfield.scar>` (batch>=1, seq-len>=2, steps>=1, B*T<=INT32_MAX, grow-d-world=64*k)\n");
        return 1;
    }
    if (auto_grow && steps < 2u) {
        fprintf(stderr, "Error: `scar_lean train --auto-grow` requires `--steps >= 2` (got %u)\n", steps);
        return 1;
    }
#ifdef SCAR_HAS_CUDA
    if (auto_grow && warmup_steps > 0u) {
        fprintf(stderr, "Error: `scar_lean train --auto-grow` on CUDA does not accept `--warmup-steps`.\n");
        return 1;
    }
#endif

    const int has_uscar = (uscar_path != NULL && uscar_path[0] != '\0') ? 1 : 0;
    const int has_shard_arg = (shard_path != NULL && shard_path[0] != '\0') ? 1 : 0;
    const int has_stel_arg  = (stel_path != NULL && stel_path[0] != '\0') ? 1 : 0;
    char best_path[4096];
    char best_uscar_path[4096];
    best_path[0] = '\0';
    best_uscar_path[0] = '\0';
    if (scar_cli_derive_best_sfield_path(out_path, best_path, sizeof(best_path)) != 0 ||
        scar_paths_may_alias(out_path, best_path)) {
        fprintf(stderr, "Error: failed deriving distinct best crystal path from '%s'\n", out_path);
        return 1;
    }
    if (has_uscar) {
        if (scar_cli_derive_best_uscar_path(uscar_path, best_uscar_path, sizeof(best_uscar_path)) != 0 ||
            scar_paths_may_alias(uscar_path, best_uscar_path)) {
            fprintf(stderr, "Error: failed deriving distinct best .uscar path from '%s'\n", uscar_path);
            return 1;
        }
    }
    {
        const char* out_names[4] = { "--out", "best crystal", "best .uscar", "--stel" };
        const char* out_paths[4] = {
            out_path,
            best_path,
            has_uscar ? best_uscar_path : NULL,
            has_stel_arg ? stel_path : NULL
        };
        const char* in_names[2]  = { "--shard", "--uscar" };
        const char* in_paths[2]  = {
            has_shard_arg ? shard_path : NULL,
            has_uscar ? uscar_path : NULL
        };
        if (scar_cli_check_path_aliasing("Error:", out_names, out_paths, 4u, in_names, in_paths, 2u) != 0) {
            return 1;
        }
        if (has_shard_arg && has_uscar && scar_paths_may_alias(shard_path, uscar_path)) {
            fprintf(stderr, "Error: --shard and --uscar must not alias ('%s')\n", shard_path);
            return 1;
        }
    }

    ScarEngineConfig cfg;
    scar_lean_default_config(&cfg, d_model);
    cfg.num_mos_experts          = experts;
    cfg.mos_top_k                = topk;
    if (has_base_rank && base_rank > 0u) {
        cfg.base_rank            = base_rank;
    }
    if (has_scar_rank) {
        cfg.scar_rank = scar_rank_ovr;
    }
    cfg.mos_rank                 = mos_rank;
    cfg.enable_proper_time_phase = prop_time ? 1u : 0u;
    cfg.enable_point_3d          = enable_3d ? 1u : 0u;

    ScarMmapView shard_mv;
    memset(&shard_mv, 0, sizeof(shard_mv));
    shard_mv.fd = -1;
    int has_shard = 0;
    if (shard_path != NULL && shard_path[0] != '\0') {
        if (scar_mmap_open(shard_path, 0, &shard_mv) != 0 || scar_shard_verify_mmap(&shard_mv) != 0) {
            fprintf(stderr, "Error: invalid .scarshard file '%s'\n", shard_path);
            scar_mmap_close(&shard_mv);
            return 1;
        }
        has_shard = 1;
    }

    ScarMmapView stel_mv;
    memset(&stel_mv, 0, sizeof(stel_mv));
    stel_mv.fd = -1;
    int has_stel = 0;
    if (stel_path != NULL && stel_path[0] != '\0') {
        uint32_t stel_cap = (steps > 64u) ? steps : 64u;
        if (stel_cap > 4096u) stel_cap = 4096u;
        if (scar_stel_create_file(stel_path, stel_cap, 8u, cfg.num_mos_experts) != 0 ||
            scar_mmap_open(stel_path, 1, &stel_mv) != 0) {
            fprintf(stderr, "Error: failed creating telemetry ring '%s'\n", stel_path);
            scar_mmap_close(&shard_mv);
            return 1;
        }
        has_stel = 1;
    }

    size_t bt = (size_t)batch * (size_t)seq_len;
    uint8_t* batch_buf = (uint8_t*)calloc(bt, sizeof(uint8_t));
    uint8_t* ooc_buf   = (uint8_t*)calloc(bt, sizeof(uint8_t));
    if (!batch_buf || !ooc_buf) {
        free(batch_buf); free(ooc_buf);
        if (has_stel) scar_mmap_close(&stel_mv);
        if (has_shard) scar_mmap_close(&shard_mv);
        return 1;
    }

    const uint8_t* seed_ptr = has_shard
        ? ((const uint8_t*)shard_mv.base_ptr + ((const ScarShardHeaderV1*)shard_mv.base_ptr)->bytes_off)
        : (const uint8_t*)kSyntheticLeanCorpus;
    size_t seed_len = has_shard
        ? (size_t)(((const ScarShardHeaderV1*)shard_mv.base_ptr)->total_bytes < 65536ULL
            ? ((const ScarShardHeaderV1*)shard_mv.base_ptr)->total_bytes : 65536ULL)
        : strlen(kSyntheticLeanCorpus);

    int rc = 0;

#ifdef SCAR_HAS_CUDA
    if (auto_grow) {
        ScarAutoGrowConfig ag;
        scar_auto_grow_default_config(&ag, d_model, steps);
        ag.batch_size         = batch;
        ag.seq_len            = seq_len;
        ag.lean_experts       = experts;
        ag.lean_topk          = topk;
        if (has_base_rank && base_rank > 0u) {
            ag.base_rank      = base_rank;
        }
        if (has_scar_rank) {
            ag.scar_rank = scar_rank_ovr;
        }
        ag.mos_rank           = mos_rank;
        ag.enable_proper_time = prop_time ? 1u : 0u;
        if (has_3d_ovr) {
            ag.enable_point_3d      = enable_3d ? 1 : 0;
            ag.keep_3d_off_in_titan = enable_3d ? 0 : 1;
        }
        if (grow_d_world > 0u)   ag.target_d_world       = grow_d_world;
        if (grow_cycles > 0u)    ag.target_cycles        = grow_cycles;
        if (grow_experts > 0u)   ag.target_mos_experts   = grow_experts;
        if (grow_topk > 0u)      ag.target_mos_topk      = grow_topk;
        if (min_lean_steps > 0u) ag.min_lean_steps       = min_lean_steps;
        if (max_lean_steps > 0u) ag.max_lean_steps       = max_lean_steps;
        ag.voronoi_stall_thresh = voronoi_thresh;
        ag.plateau_rel_tol      = plateau_tol;
        ag.lr_e8_phase1         = lr_e8;
        ag.lr_pole_phase1       = lr_pole;
        ag.lr_e8_phase2         = 0.5f * lr_e8;
        ag.lr_pole_phase2       = 0.5f * lr_pole;
        ag.cosine_lr            = (uint32_t)cosine_lr;
        ag.lr_min_scale         = lr_min_scale;

        ScarAutoGrowReport rep;
        int ag_rc = scar_titan_cuda_auto_grow_train(
            &ag, has_shard ? &shard_mv : NULL, uscar_path, has_stel ? &stel_mv : NULL, out_path, &rep
        );
        if (ag_rc == 0) {
            printf("[scar_lean auto-grow | CUDA 80GB] trigger=%s@%u | d=%u->%u M->%u E->%u | loss %.4f->%.4f->%.4f | handoff_cos=%.7f export_cos=%.7f | SCache_delta=%zu B | best='%s' final='%s'\n",
                   scar_grow_trigger_str(rep.trigger_reason, 0), rep.promote_step,
                   rep.phase1_d_world, rep.phase2_d_world, rep.phase2_cycles, rep.phase2_experts,
                   rep.loss_t0, rep.loss_at_promote, rep.loss_final,
                   rep.handoff_logit_cos, rep.export_logit_cos, rep.scache_delta_bytes,
                   rep.best_sfield_path[0] ? rep.best_sfield_path : "(none)", out_path);
        }
        free(batch_buf); free(ooc_buf);
        if (has_stel) scar_mmap_close(&stel_mv);
        if (has_shard) scar_mmap_close(&shard_mv);
        return (ag_rc == 0) ? 0 : 1;
    }

    ScarTitanCudaEngine* c_eng = NULL;
    ScarBusStateO1 c_st;
    memset(&c_st, 0, sizeof(c_st));
    if (scar_titan_cuda_init_from_t0(&cfg, seed_ptr, seed_len, uscar_path, &c_eng) == 0 &&
        c_eng != NULL &&
        scar_titan_cuda_bus_state_init(c_eng, batch, &c_st) == 0) {

        uint8_t* h_batch_pin[2] = {NULL, NULL};
        uint8_t* h_ooc_pin[2]   = {NULL, NULL};
        if (scar_titan_cuda_alloc_pinned(bt, (void**)&h_batch_pin[0]) != 0 ||
            scar_titan_cuda_alloc_pinned(bt, (void**)&h_batch_pin[1]) != 0 ||
            scar_titan_cuda_alloc_pinned(bt, (void**)&h_ooc_pin[0])   != 0 ||
            scar_titan_cuda_alloc_pinned(bt, (void**)&h_ooc_pin[1])   != 0) {
            scar_titan_cuda_free_pinned(h_batch_pin[0]);
            scar_titan_cuda_free_pinned(h_batch_pin[1]);
            scar_titan_cuda_free_pinned(h_ooc_pin[0]);
            scar_titan_cuda_free_pinned(h_ooc_pin[1]);
            scar_titan_cuda_bus_state_free(&c_st);
            scar_titan_cuda_free(c_eng);
            free(batch_buf); free(ooc_buf);
            if (has_stel) scar_mmap_close(&stel_mv);
            if (has_shard) scar_mmap_close(&shard_mv);
            return 1;
        }

        size_t base_scache = c_st.total_allocated_bytes;
        double t0 = scar_monotonic_ms();
        float first_loss = 0.0f, last_loss = 0.0f, best_loss = FLT_MAX;
        int best_saved = 0;
        const uint32_t ckpt_every = scar_cli_default_ckpt_every(steps);

        for (uint32_t s = 0u; rc == 0 && s < steps; ++s) {
            uint32_t slot = s & 1u;
            if (s >= 2u) {
                if (scar_titan_cuda_wait_h2d_copy(c_eng) != 0) {
                    rc = 1;
                    break;
                }
            }
            if (has_shard) {
                if (scar_shard_sample_batch(&shard_mv, (uint64_t)s, batch, seq_len, h_batch_pin[slot], h_ooc_pin[slot]) != 0) {
                    rc = 1;
                    break;
                }
            } else {
                fill_synthetic_batch(h_batch_pin[slot], batch, seq_len, (uint64_t)s);
                memset(h_ooc_pin[slot], 0, bt);
            }
            float lr_scale = scar_cli_warmup_cosine_lr_scale(s, steps, warmup_steps, cosine_lr, lr_min_scale);
            int sync_now = (s == 0u || s + 1u == steps || ((s + 1u) % ckpt_every == 0u)) ? 1 : 0;
            /* Always keep hot step 100% Zero-Sync on GPU; flush telemetry only at explicit boundaries */
            if (scar_titan_cuda_train_step_no_grad(
                    c_eng, &c_st, h_batch_pin[slot], h_ooc_pin[slot], batch, seq_len,
                    lr_e8 * lr_scale, lr_pole * lr_scale, 0, 0) != 0) {
                rc = 1;
                break;
            }
            if (sync_now) {
                ScarTitanStepMetrics tm;
                memset(&tm, 0, sizeof(tm));
                if (scar_titan_cuda_flush_metrics(c_eng, &tm) != 0) {
                    rc = 1;
                    break;
                }
                if (s == 0u) first_loss = tm.loss_total;
                last_loss = tm.loss_total;
                if (scar_cli_should_update_best_cap(tm.loss_tsallis_cap, best_saved, best_loss)) {
                    if (scar_titan_cuda_anneal_and_export_v9(c_eng, best_path) != 0 ||
                        (has_uscar && scar_copy_file_atomic(uscar_path, best_uscar_path) != 0)) {
                        rc = 1;
                        break;
                    }
                    best_loss = tm.loss_tsallis_cap;
                    best_saved = 1;
                }
                if (has_stel) {
                    ScarStelTrainFrame sf;
                    memset(&sf, 0, sizeof(sf));
                    sf.loss_total          = tm.loss_total;
                    sf.loss_tsallis_cap    = tm.loss_tsallis_cap;
                    sf.loss_reflex         = tm.loss_reflex;
                    sf.loss_vacuum_0x00    = tm.loss_vacuum_0x00;
                    sf.grad_norm           = tm.grad_norm;
                    sf.loss_p1_or_norm_err = tm.loss_p1_contrastive;
                    sf.e8_cell_transitions = (float)tm.e8_cell_transitions;
                    sf.num_experts         = (float)cfg.num_mos_experts;
                    sf.num_cycles          = (float)cfg.num_cycles;
                    sf.rrr_online_drains   = (float)tm.rrr_online_drains;
                    sf.scache_state_bytes  = (float)tm.scache_state_bytes;
                    sf.scache_delta_bytes  = (float)((ptrdiff_t)tm.scache_state_bytes - (ptrdiff_t)base_scache);
                    sf.vram_mib            = (float)((double)tm.vram_allocated_bytes / (1024.0 * 1024.0));
                    float sc16[16];
                    scar_stel_pack_train_scalars16(&sf, sc16);
                    if (scar_stel_append_frame(&stel_mv, (uint64_t)(s + 1u), sc16, NULL, NULL) != 0) {
                        fprintf(stderr, "Error: failed appending telemetry frame to '%s'\n", stel_path);
                        rc = 1;
                        break;
                    }
                }
            }
        }
        if (scar_titan_cuda_wait_h2d_copy(c_eng) != 0) {
            rc = 1;
        }
        double dt_ms = scar_monotonic_ms() - t0;
        if (rc == 0) {
            if (scar_titan_cuda_anneal_and_export_v9(c_eng, out_path) != 0) {
                rc = 1;
            }
            if (rc == 0 && !best_saved) {
                if (scar_copy_file_atomic(out_path, best_path) != 0 ||
                    (has_uscar && scar_copy_file_atomic(uscar_path, best_uscar_path) != 0)) {
                    rc = 1;
                } else {
                    best_saved = 1;
                    best_loss = last_loss;
                }
            }
        }
        printf("[scar_lean train | CUDA] steps=%u | d=%u | B=%u T=%u | loss %.4f -> %.4f (best=%.4f) | %.2f ms/step | SCache=%zu B (delta=%zu B) | best='%s' final='%s'\n",
               steps, cfg.d_world, batch, seq_len, first_loss, last_loss, best_saved ? best_loss : last_loss,
               dt_ms / (double)steps, c_st.total_allocated_bytes,
               c_st.total_allocated_bytes - base_scache,
               best_saved ? best_path : "(none)", out_path);

        scar_titan_cuda_free_pinned(h_batch_pin[0]);
        scar_titan_cuda_free_pinned(h_batch_pin[1]);
        scar_titan_cuda_free_pinned(h_ooc_pin[0]);
        scar_titan_cuda_free_pinned(h_ooc_pin[1]);
        scar_titan_cuda_bus_state_free(&c_st);
        scar_titan_cuda_free(c_eng);
        free(batch_buf); free(ooc_buf);
        if (has_stel) scar_mmap_close(&stel_mv);
        if (has_shard) scar_mmap_close(&shard_mv);
        return rc;
    }
    if (c_eng != NULL) scar_titan_cuda_free(c_eng);
#endif

    /* R2-SOV-02 + P0-10: Compute final target geometry via single-source scar_auto_grow_resolve_plan */
    uint32_t td  = cfg.d_world;
    uint32_t tdk = cfg.d_key;
    uint32_t tm  = cfg.num_cycles;
    uint32_t te  = cfg.num_mos_experts;
    uint32_t tk  = cfg.mos_top_k;
    int e3d_ovr  = has_3d_ovr ? (enable_3d ? 1 : 0) : 1;
    ScarAutoGrowConfig ag_cfg;
    scar_auto_grow_default_config(&ag_cfg, d_model, steps);
    ag_cfg.lean_cycles        = cfg.num_cycles;
    ag_cfg.lean_experts       = cfg.num_mos_experts;
    ag_cfg.lean_topk          = cfg.mos_top_k;
    ag_cfg.base_rank          = cfg.base_rank;
    ag_cfg.scar_rank          = cfg.scar_rank;
    ag_cfg.mos_rank           = cfg.mos_rank;
    ag_cfg.target_d_world     = grow_d_world;
    ag_cfg.target_cycles      = grow_cycles;
    ag_cfg.target_mos_experts = grow_experts;
    ag_cfg.target_mos_topk    = grow_topk;
    ag_cfg.batch_size         = batch;
    ag_cfg.seq_len            = seq_len;
    ag_cfg.min_lean_steps     = min_lean_steps;
    ag_cfg.max_lean_steps     = max_lean_steps;
    ag_cfg.voronoi_stall_thresh = voronoi_thresh;
    ag_cfg.plateau_rel_tol    = plateau_tol;
    ScarAutoGrowPlan ag_plan;
    if (auto_grow) {
        if (scar_auto_grow_resolve_plan(&ag_cfg, &ag_plan) != 0) {
            fprintf(stderr, "Error: invalid --auto-grow geometry/schedule\n");
            free(batch_buf); free(ooc_buf);
            if (has_stel) scar_mmap_close(&stel_mv);
            if (has_shard) scar_mmap_close(&shard_mv);
            return 1;
        }
        td  = ag_plan.d1;
        tdk = (ag_plan.dk1 < cfg.d_key) ? cfg.d_key : ag_plan.dk1;
        tm  = ag_plan.M1;
        te  = ag_plan.E1;
        tk  = ag_plan.K1;
    } else {
        memset(&ag_plan, 0, sizeof(ag_plan));
    }

    if (has_uscar && scar_lean_ensure_uscar_dim(uscar_path, td) != 0) {
        free(batch_buf); free(ooc_buf);
        if (has_stel) scar_mmap_close(&stel_mv);
        if (has_shard) scar_mmap_close(&shard_mv);
        return 1;
    }
    const char* p1_uscar = (!auto_grow || td == cfg.d_world) ? uscar_path : NULL;

    ScarLeanCpuTrainer* tr = NULL;
    if (scar_lean_cpu_init_from_t0(&cfg, seed_ptr, seed_len, p1_uscar, &tr) != 0 || tr == NULL) {
        fprintf(stderr, "Error: failed initializing ScarLeanCpuTrainer\n");
        free(batch_buf); free(ooc_buf);
        if (has_stel) scar_mmap_close(&stel_mv);
        if (has_shard) scar_mmap_close(&shard_mv);
        return 1;
    }

    ScarBusStateO1 st;
    if (scar_lean_cpu_bus_state_init(tr, batch, &st) != 0) {
        scar_lean_cpu_free(tr);
        free(batch_buf); free(ooc_buf);
        if (has_stel) scar_mmap_close(&stel_mv);
        if (has_shard) scar_mmap_close(&shard_mv);
        return 1;
    }

    char* p1_best_lean_tmp = NULL;
    char* p1_best_uscar_tmp = NULL;
    int has_p1_best_uscar = 0;
    if (auto_grow &&
        (scar_lean_reserve_unique_tmp_path(best_path, &p1_best_lean_tmp) != 0 ||
         (has_uscar && p1_uscar != NULL &&
          scar_lean_reserve_unique_tmp_path(best_uscar_path, &p1_best_uscar_tmp) != 0))) {
        if (p1_best_lean_tmp != NULL) { unlink(p1_best_lean_tmp); free(p1_best_lean_tmp); }
        if (p1_best_uscar_tmp != NULL) { unlink(p1_best_uscar_tmp); free(p1_best_uscar_tmp); }
        scar_cpu_bus_state_free(&st);
        scar_lean_cpu_free(tr);
        free(batch_buf); free(ooc_buf);
        if (has_stel) scar_mmap_close(&stel_mv);
        if (has_shard) scar_mmap_close(&shard_mv);
        return 1;
    }

    size_t base_scache = st.total_allocated_bytes;
    float first_loss = 0.0f, last_loss = 0.0f, best_loss = FLT_MAX;
    int best_saved = 0;
    uint32_t tot_e8 = 0u, tot_tern = 0u;
    uint32_t steps_executed = 0u;
    uint32_t trigger_reason = SCAR_GROW_TRIGGER_NONE;
    const uint32_t min_p1 = auto_grow ? ag_plan.min_p1 : ag_cfg.min_lean_steps;
    const uint32_t max_p1 = auto_grow ? ag_plan.max_p1 : ag_cfg.max_lean_steps;
    const uint32_t ckpt_every = scar_cli_default_ckpt_every(steps);
    const uint64_t total_e8_blocks = scar_model_count_e8_blocks(
        &cfg,
        (cfg.lean_mode == 0u) ? 1 : 0,
        (cfg.enable_point_3d != 0u) ? 1 : 0
    );
    ScarAutoGrowTracker ag_trk;
    memset(&ag_trk, 0, sizeof(ag_trk));
    double t0 = scar_monotonic_ms();

    for (uint32_t s = 0u; rc == 0 && s < steps; ++s) {
        if (has_shard) {
            if (scar_shard_sample_batch(&shard_mv, (uint64_t)s, batch, seq_len, batch_buf, ooc_buf) != 0) {
                rc = 1;
                break;
            }
        } else {
            fill_synthetic_batch(batch_buf, batch, seq_len, (uint64_t)s);
            memset(ooc_buf, 0, bt);
        }
        uint32_t cos_steps = auto_grow ? max_p1 : steps;
        float lr_scale = scar_cli_warmup_cosine_lr_scale(s, cos_steps, warmup_steps, cosine_lr, lr_min_scale);
        ScarLeanStepMetrics m;
        if (scar_lean_cpu_train_step_no_grad(
                tr, &st, batch_buf, ooc_buf, batch, seq_len, lr_e8 * lr_scale, lr_pole * lr_scale, &m) != 0) {
            rc = 1;
            break;
        }
        if (s == 0u) {
            first_loss = m.loss_total;
        }
        last_loss = m.loss_total;
        tot_e8   += m.e8_cell_transitions;
        tot_tern += m.ternary_flips;
        steps_executed = s + 1u;

        int will_trigger_grow = 0;
        if (auto_grow) {
            uint32_t trig = scar_auto_grow_tracker_update(
                &ag_trk, steps_executed, m.loss_tsallis_cap, m.grad_norm, m.e8_cell_transitions,
                total_e8_blocks, min_p1, max_p1,
                voronoi_thresh, plateau_tol, ag_cfg.min_live_grad_norm,
                ((steps_executed % 4u) == 0u) ? 1 : 0
            );
            if (trig != SCAR_GROW_TRIGGER_NONE) {
                trigger_reason = trig;
                will_trigger_grow = 1;
            }
        }

        if (has_stel) {
            ScarStelTrainFrame sf;
            memset(&sf, 0, sizeof(sf));
            sf.loss_total          = m.loss_total;
            sf.loss_tsallis_cap    = m.loss_tsallis_cap;
            sf.loss_reflex         = m.loss_reflex;
            sf.loss_vacuum_0x00    = m.loss_vacuum_0x00;
            sf.grad_norm           = m.grad_norm;
            sf.loss_p1_or_norm_err = m.max_norm_err;
            sf.e8_cell_transitions = (float)m.e8_cell_transitions;
            sf.ternary_flips       = (float)m.ternary_flips;
            sf.grow_phase          = auto_grow ? 1.0f : 0.0f;
            sf.voronoi_rate        = auto_grow ? ag_trk.ema_jump_rate : 0.0f;
            sf.num_experts         = (float)cfg.num_mos_experts;
            sf.num_cycles          = (float)cfg.num_cycles;
            sf.scache_state_bytes  = (float)m.scache_state_bytes;
            sf.scache_delta_bytes  = (float)((ptrdiff_t)m.scache_state_bytes - (ptrdiff_t)base_scache);
            float sc16[16];
            scar_stel_pack_train_scalars16(&sf, sc16);
            if (scar_stel_append_frame(&stel_mv, (uint64_t)steps_executed, sc16, NULL, NULL) != 0) {
                fprintf(stderr, "Error: failed appending telemetry frame to '%s'\n", stel_path);
                rc = 1;
                break;
            }
        }

        /* R2-SOV-02: Enforce ckpt_every >= 10 cadence on best checkpoint export */
        const int ckpt_now = (s == 0u || (s + 1u) == steps || (((s + 1u) % ckpt_every) == 0u) || will_trigger_grow) ? 1 : 0;
        if (ckpt_now && scar_cli_should_update_best_cap(m.loss_tsallis_cap, best_saved, best_loss)) {
            if (auto_grow) {
                if (scar_lean_cpu_export_v9(tr, p1_best_lean_tmp) != 0 ||
                    (p1_best_uscar_tmp != NULL && scar_copy_file_atomic(uscar_path, p1_best_uscar_tmp) != 0)) {
                    rc = 1;
                    break;
                }
                best_loss = m.loss_tsallis_cap;
                best_saved = 1;
                if (p1_best_uscar_tmp != NULL) {
                    has_p1_best_uscar = 1;
                }
            } else {
                if (scar_lean_cpu_export_v9(tr, best_path) != 0 ||
                    (has_uscar && scar_copy_file_atomic(uscar_path, best_uscar_path) != 0)) {
                    rc = 1;
                    break;
                }
                best_loss = m.loss_tsallis_cap;
                best_saved = 1;
            }
        }

        if (will_trigger_grow) {
            break;
        }
    }
    double dt_ms = scar_monotonic_ms() - t0;

    if (rc == 0 && auto_grow) {
        if (trigger_reason == SCAR_GROW_TRIGGER_NONE) {
            trigger_reason = SCAR_GROW_TRIGGER_MAX_LEAN_BUDGET;
        }
        char* tmp_lean_v9 = NULL;
        if (scar_lean_reserve_unique_tmp_path(out_path, &tmp_lean_v9) != 0) {
            rc = 1;
        } else {
            if (scar_lean_cpu_consolidate_v1_domain(tr, 0.50f) != 0 ||
                scar_lean_cpu_export_v9(tr, tmp_lean_v9) != 0 ||
                scar_promote_and_grow_v9(tmp_lean_v9, out_path, td, td, td, tdk,
                                         tm, te, tk, 1, e3d_ovr) != 0) {
                rc = 1;
            } else {
                int copied_best_from_final = 0;
                if (best_saved) {
                    /* R2-SOV-02: Promote Phase-1 best Lean snapshot to exact target Titan dim td */
                    if (scar_promote_and_grow_v9(p1_best_lean_tmp, best_path, td, td, td, tdk,
                                                 tm, te, tk, 1, e3d_ovr) != 0) {
                        rc = 1;
                    }
                } else {
                    if (scar_copy_file_atomic(out_path, best_path) != 0) {
                        rc = 1;
                    } else {
                        best_saved = 1;
                        copied_best_from_final = 1;
                        best_loss = last_loss;
                    }
                }
                if (rc == 0 && has_uscar) {
                    const char* best_uscar_src = (has_p1_best_uscar && !copied_best_from_final)
                        ? p1_best_uscar_tmp : uscar_path;
                    if (scar_copy_file_atomic(best_uscar_src, best_uscar_path) != 0) {
                        rc = 1;
                    }
                }
                if (rc == 0) {
                    printf("[scar_lean auto-grow | Phase-1 Handoff] trigger=%s@%u | V1 consolidated + 7-axis Zero-Shock promoted d=%u->%u M=%u->%u E=%u->%u K=%u->%u -> '%s'\n",
                           scar_grow_trigger_str(trigger_reason, 0), steps_executed,
                           cfg.d_world, td, cfg.num_cycles, tm, cfg.num_mos_experts, te, cfg.mos_top_k, tk, out_path);
                    printf("  [Zero-Facade Notice] Stage-2 Titan UVV(8,16) deep training runs 100%% on CUDA 80GB (`scar_train --auto-grow`); '%s' is ready for Zero-Copy Apple Metal/MPS inference (`scar_lean infer --backend metal`).\n",
                           out_path);
                }
            }
            unlink(tmp_lean_v9);
            free(tmp_lean_v9);
        }
    } else if (rc == 0) {
        if (scar_lean_cpu_export_v9(tr, out_path) != 0) {
            rc = 1;
        }
        if (rc == 0 && !best_saved) {
            if (scar_copy_file_atomic(out_path, best_path) != 0 ||
                (has_uscar && scar_copy_file_atomic(uscar_path, best_uscar_path) != 0)) {
                rc = 1;
            } else {
                best_saved = 1;
                best_loss = last_loss;
            }
        }
    }
    if (p1_best_lean_tmp != NULL) {
        unlink(p1_best_lean_tmp);
        free(p1_best_lean_tmp);
    }
    if (p1_best_uscar_tmp != NULL) {
        unlink(p1_best_uscar_tmp);
        free(p1_best_uscar_tmp);
    }

    double bytes_sec = ((double)steps_executed * (double)bt * 1000.0) / fmax(dt_ms, 1e-6);
    printf("[scar_lean train] steps=%u | d=%u | r=(%u+%ux%u) | 3d=%u | prop_so2=%u | loss %.4f -> %.4f (best=%.4f) | e8_jumps=%u tern_flips=%u | %.2f ms/step (%.0f B/s) | SCache=%zu B (delta=%zu B) | best='%s' final='%s'\n",
           steps_executed, cfg.d_world, cfg.base_rank, cfg.mos_top_k, cfg.mos_rank, cfg.enable_point_3d, cfg.enable_proper_time_phase,
           first_loss, last_loss, best_saved ? best_loss : last_loss, tot_e8, tot_tern,
           dt_ms / (double)((steps_executed > 0u) ? steps_executed : 1u), bytes_sec,
           st.total_allocated_bytes, st.total_allocated_bytes - base_scache,
           best_saved ? best_path : "(none)", out_path);

    scar_cpu_bus_state_free(&st);
    scar_lean_cpu_free(tr);
    free(batch_buf); free(ooc_buf);
    if (has_stel) scar_mmap_close(&stel_mv);
    if (has_shard) scar_mmap_close(&shard_mv);
    return rc;
}

/* ============================================================================
 * 2. Subcommand: `scar_lean infer` (100% Post-Transformer: VirtualGhostJumpDelta
 *    + Tsallis-1.5 + Noble-8 QMC 128-bit + Genuine 0x00 Epistemic Vacuum Abstention)
 * ============================================================================ */

static size_t lean_utf8_valid_seq_len(const uint8_t* buf, size_t len) {
    if (buf == NULL || len == 0u) return 0u;
    uint8_t b0 = buf[0];
    if (b0 >= 0xC2u && b0 <= 0xDFu) {
        return (len >= 2u && (buf[1] & 0xC0u) == 0x80u) ? 2u : 0u;
    }
    if (b0 >= 0xE0u && b0 <= 0xEFu) {
        if (len < 3u || (buf[1] & 0xC0u) != 0x80u || (buf[2] & 0xC0u) != 0x80u) return 0u;
        if (b0 == 0xE0u && buf[1] < 0xA0u) return 0u;
        if (b0 == 0xEDu && buf[1] >= 0xA0u) return 0u;
        return 3u;
    }
    if (b0 >= 0xF0u && b0 <= 0xF4u) {
        if (len < 4u || (buf[1] & 0xC0u) != 0x80u || (buf[2] & 0xC0u) != 0x80u || (buf[3] & 0xC0u) != 0x80u) return 0u;
        if (b0 == 0xF0u && buf[1] < 0x90u) return 0u;
        if (b0 == 0xF4u && buf[1] >= 0x90u) return 0u;
        return 4u;
    }
    return 0u;
}

static int render_and_save_optional_3d(
    const float* xyz,
    uint32_t n_pts,
    uint32_t n_steps,
    double dt_3d_ms,
    const char* active_backend,
    const char* ply_path
) {
    enum { W = 44, H = 18 };
    char canvas[H][W + 1];
    float depth[H][W];
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            canvas[y][x] = ' ';
            depth[y][x]  = -1e9f;
        }
        canvas[y][W] = '\0';
    }
    float r_min = 1e9f, r_max = 0.0f;
    uint32_t finite_cnt = 0u;
    for (uint32_t i = 0u; i < n_pts; ++i) {
        float px = xyz[i * 3u + 0u];
        float py = xyz[i * 3u + 1u];
        float pz = xyz[i * 3u + 2u];
        if (!scar_isfinite_f32(px) || !scar_isfinite_f32(py) || !scar_isfinite_f32(pz)) {
            continue;
        }
        ++finite_cnt;
        double r2 = (double)px * (double)px + (double)py * (double)py + (double)pz * (double)pz;
        float rad = scar_clamp_f64_to_f32(sqrt(r2));
        if (rad < r_min) r_min = rad;
        if (rad > r_max) r_max = rad;
        float fx = fmaxf(-1024.0f, fminf(1024.0f, (px * 0.42f + 0.50f) * (float)(W - 1)));
        float fy = fmaxf(-1024.0f, fminf(1024.0f, (0.50f - py * 0.42f) * (float)(H - 1)));
        int cx = (int)floorf(fx + 0.5f);
        int cy = (int)floorf(fy + 0.5f);
        if (cx >= 0 && cx < W && cy >= 0 && cy < H && pz >= depth[cy][cx]) {
            depth[cy][cx]  = pz;
            canvas[cy][cx] = (pz > 0.35f) ? '@' : ((pz > -0.15f) ? '*' : '.');
        }
    }
    if (finite_cnt == 0u) r_min = 0.0f;
    printf("[PointScarFlow 3D | backend=%s] points=%u | steps=%u | %.2f ms | r in [%.3f, %.3f]\n",
           active_backend, n_pts, n_steps, dt_3d_ms, r_min, r_max);
    for (int y = 0; y < H; ++y) {
        printf("  |%s|\n", canvas[y]);
    }
    if (ply_path != NULL && ply_path[0] != '\0') {
        ScarAtomicFile af;
        if (scar_atomic_file_open(&af, ply_path, "wb") != 0) {
            fprintf(stderr, "Error: failed opening atomic PLY output '%s'\n", ply_path);
            return -1;
        }
        int prc = (fprintf(af.fp, "ply\nformat ascii 1.0\nelement vertex %u\nproperty float x\nproperty float y\nproperty float z\nend_header\n", n_pts) < 0) ? -1 : 0;
        for (uint32_t i = 0u; prc == 0 && i < n_pts; ++i) {
            if (fprintf(af.fp, "%.6f %.6f %.6f\n", xyz[i * 3u + 0u], xyz[i * 3u + 1u], xyz[i * 3u + 2u]) < 0) {
                prc = -1;
            }
        }
        if (prc == 0 && scar_atomic_file_commit(&af) == 0) {
            printf("[PointScarFlow 3D] Exported PLY point cloud -> '%s'\n", ply_path);
        } else {
            scar_atomic_file_abort(&af);
            fprintf(stderr, "Error: failed writing or committing PLY output '%s'\n", ply_path);
            return -1;
        }
    }
    return 0;
}

typedef struct {
    void* eng;
    ScarBusStateO1* st;
    int is_gpu;
    int (*fwd_seq)(void* eng, ScarBusStateO1* st, const uint8_t* seq, uint32_t B, uint32_t T,
                   float* logits, float* probs, uint8_t* acts, uint32_t* out_np);
    int (*ghost_jump)(void* eng, const ScarBusStateO1* st, VirtualGhostJumpDelta* gj,
                      const uint8_t* prefix_bytes, uint32_t prefix_len, float anti_loop_penalty,
                      uint8_t* out_best_branch_bytes, float* out_branch_scores);
    int (*point3d)(void* eng, const float* zw, uint32_t n_pts, uint32_t steps, float* out_xyz);
} ScarLeanInferBackend;

#ifdef SCAR_HAS_CUDA
static int lean_wrap_cuda_fwd(void* eng, ScarBusStateO1* st, const uint8_t* seq, uint32_t B, uint32_t T,
                              float* logits, float* probs, uint8_t* acts, uint32_t* out_np) {
    return scar_titan_cuda_forward_sequence((ScarTitanCudaEngine*)eng, st, seq, B, T, logits, probs, acts, out_np);
}
static int lean_wrap_cuda_ghost(void* eng, const ScarBusStateO1* st, VirtualGhostJumpDelta* gj,
                                const uint8_t* prefix_bytes, uint32_t prefix_len, float anti_loop_penalty,
                                uint8_t* out_best_branch_bytes, float* out_branch_scores) {
    return scar_titan_cuda_speculative_ghost_jump(
        (ScarTitanCudaEngine*)eng, st, gj, prefix_bytes, prefix_len, anti_loop_penalty,
        out_best_branch_bytes, out_branch_scores
    );
}
static int lean_wrap_cuda_3d(void* eng, const float* zw, uint32_t n_pts, uint32_t steps, float* out_xyz) {
    return scar_titan_cuda_point_flow_3d_infer((ScarTitanCudaEngine*)eng, zw, n_pts, steps, out_xyz);
}
#endif

#ifdef SCAR_HAS_METAL
static int lean_wrap_metal_fwd(void* eng, ScarBusStateO1* st, const uint8_t* seq, uint32_t B, uint32_t T,
                               float* logits, float* probs, uint8_t* acts, uint32_t* out_np) {
    return scar_metal_forward_sequence((ScarMetalEngine*)eng, st, seq, B, T, logits, probs, acts, out_np);
}
static int lean_wrap_metal_ghost(void* eng, const ScarBusStateO1* st, VirtualGhostJumpDelta* gj,
                                 const uint8_t* prefix_bytes, uint32_t prefix_len, float anti_loop_penalty,
                                 uint8_t* out_best_branch_bytes, float* out_branch_scores) {
    return scar_metal_speculative_ghost_jump(
        (ScarMetalEngine*)eng, st, gj, prefix_bytes, prefix_len, anti_loop_penalty,
        out_best_branch_bytes, out_branch_scores
    );
}
static int lean_wrap_metal_3d(void* eng, const float* zw, uint32_t n_pts, uint32_t steps, float* out_xyz) {
    return scar_metal_point_flow_3d_infer((ScarMetalEngine*)eng, zw, n_pts, steps, out_xyz);
}
#endif

static int lean_wrap_cpu_fwd(void* eng, ScarBusStateO1* st, const uint8_t* seq, uint32_t B, uint32_t T,
                             float* logits, float* probs, uint8_t* acts, uint32_t* out_np) {
    return scar_cpu_forward_sequence((ScarCpuEngine*)eng, st, seq, B, T, logits, probs, acts, out_np);
}
static int lean_wrap_cpu_ghost(void* eng, const ScarBusStateO1* st, VirtualGhostJumpDelta* gj,
                               const uint8_t* prefix_bytes, uint32_t prefix_len, float anti_loop_penalty,
                               uint8_t* out_best_branch_bytes, float* out_branch_scores) {
    return scar_cpu_speculative_ghost_jump(
        (const ScarCpuEngine*)eng, st, gj, prefix_bytes, prefix_len, anti_loop_penalty,
        out_best_branch_bytes, out_branch_scores
    );
}
static int lean_wrap_cpu_3d(void* eng, const float* zw, uint32_t n_pts, uint32_t steps, float* out_xyz) {
    return scar_cpu_point_flow_3d_infer((ScarCpuEngine*)eng, zw, n_pts, steps, out_xyz);
}

static int lean_run_autoregressive_infer(
    const ScarLeanInferBackend* bk,
    const uint8_t* prompt,
    uint32_t plen,
    uint32_t gen_bytes,
    uint32_t model_dw,
    uint32_t ghost_branches,
    uint32_t ghost_horizon,
    float anti_loop_penalty,
    float* p_logits,
    float* p_probs,
    uint8_t* p_acts,
    float* l1,
    float* pr1,
    uint8_t* gen_out,
    uint32_t* gen_emitted_out,
    int want_3d,
    const float* zw_3d,
    uint32_t pts_3d,
    uint32_t steps_3d,
    float* xyz_3d,
    uint32_t* vac_cnt_io,
    size_t* scache_b0_out,
    size_t* scache_b1_out,
    double* dt_3d_ms_out
) {
    *scache_b0_out = bk->st->total_allocated_bytes;
    *gen_emitted_out = 0u;
    uint32_t np = 0u;
    int rc = bk->fwd_seq(bk->eng, bk->st, prompt, 1u, plen, p_logits, p_probs, p_acts, &np);

    VirtualGhostJumpDelta gj;
    memset(&gj, 0, sizeof(gj));
    int owns_gj_arena = 0;
    uint8_t best_branch[16];
    float   br_scores[16];
    memset(best_branch, 0, sizeof(best_branch));
    memset(br_scores,   0, sizeof(br_scores));

    if (rc == 0 && gen_bytes > 0u) {
        if (bk->is_gpu) {
            gj.delta_arena    = NULL;
            gj.byte_footprint = 0u;
            gj.max_branches   = ghost_branches;
            gj.horizon_steps  = ghost_horizon;
            gj.d_world        = model_dw;
        } else {
            if (scar_ghost_jump_init(&gj, ghost_branches, ghost_horizon, model_dw) != 0) {
                rc = -1;
            } else {
                owns_gj_arena = 1;
            }
        }
    }

    uint8_t last_act = (rc == 0 && plen > 0u) ? p_acts[plen - 1u] : 0u;
    for (uint32_t g = 0u; g < gen_bytes && rc == 0; ++g) {
        if (last_act == 0u) {
            /* Genuine epistemic 0x00 vacuum abstention: never mask with greedy argmax or space */
            *vac_cnt_io += 1u;
            gen_out[g] = 0u;
            *gen_emitted_out = g + 1u;
            break;
        }
        /* Pass (NULL, 0u): bk->st->recent_bytes[0] ALREADY holds prompt + all emitted bytes via bk->fwd_seq! */
        rc = bk->ghost_jump(
            bk->eng, bk->st, &gj, NULL, 0u, anti_loop_penalty, best_branch, br_scores
        );
        if (rc != 0) break;
        uint8_t cur = best_branch[0];
        if (cur == 0u) {
            *vac_cnt_io += 1u;
            gen_out[g] = 0u;
            *gen_emitted_out = g + 1u;
            break;
        }
        gen_out[g] = cur;
        *gen_emitted_out = g + 1u;
        if (g + 1u < gen_bytes) {
            rc = bk->fwd_seq(bk->eng, bk->st, &cur, 1u, 1u, l1, pr1, &last_act, &np);
        }
    }

    if (owns_gj_arena) {
        scar_ghost_jump_free(&gj);
    }
    *scache_b1_out = bk->st->total_allocated_bytes;
    if (rc == 0 && want_3d) {
        double t3 = scar_monotonic_ms();
        rc = bk->point3d(bk->eng, zw_3d, pts_3d, steps_3d, xyz_3d);
        *dt_3d_ms_out = scar_monotonic_ms() - t3;
    }
    return rc;
}

static int cmd_infer(int argc, char** argv) {
    const char* model_path = NULL;
    const char* uscar_path = NULL;
    const char* backend    = "auto";
    const char* prompt     = "Scar Lean ";
    const char* ply_out    = NULL;
    uint32_t gen_bytes      = 64u;
    uint32_t ghost_branches = 4u;
    uint32_t ghost_horizon  = 6u;
    float    anti_loop_pen  = 0.35f;
    int      want_3d        = 0;
    uint32_t pts_3d         = 192u;
    uint32_t steps_3d       = 8u;

    for (int i = 2; i < argc; ++i) {
        if (scar_cli_is_help_arg(argv[i])) { print_usage(argv[0]); return 0; }
        else if (strcmp(argv[i], "--model") == 0) { if (scar_cli_parse_path_arg("Error:", "--model", argc, argv, &i, &model_path) != 0) return 1; }
        else if (strcmp(argv[i], "--uscar") == 0) { if (scar_cli_parse_path_arg("Error:", "--uscar", argc, argv, &i, &uscar_path) != 0) return 1; }
        else if (strcmp(argv[i], "--backend") == 0) { if (i + 1 >= argc) { fprintf(stderr, "Error: missing value for '%s'\n", argv[i]); return 1; } backend = argv[++i]; }
        else if (strcmp(argv[i], "--prompt") == 0) { if (i + 1 >= argc) { fprintf(stderr, "Error: missing value for '%s'\n", argv[i]); return 1; } prompt = argv[++i]; }
        else if (strcmp(argv[i], "--gen-bytes") == 0) { if (i + 1 >= argc) { fprintf(stderr, "Error: missing value for '%s'\n", argv[i]); return 1; } if (parse_u32_bounded("--gen-bytes", argv[++i], 0u, 16777216u, &gen_bytes) != 0) return 1; }
        else if (strcmp(argv[i], "--ghost-branches") == 0) { if (i + 1 >= argc) { fprintf(stderr, "Error: missing value for '%s'\n", argv[i]); return 1; } if (parse_u32_bounded("--ghost-branches", argv[++i], 1u, 16u, &ghost_branches) != 0) return 1; }
        else if (strcmp(argv[i], "--ghost-horizon") == 0) { if (i + 1 >= argc) { fprintf(stderr, "Error: missing value for '%s'\n", argv[i]); return 1; } if (parse_u32_bounded("--ghost-horizon", argv[++i], 1u, 16u, &ghost_horizon) != 0) return 1; }
        else if (strcmp(argv[i], "--anti-loop") == 0) { if (i + 1 >= argc) { fprintf(stderr, "Error: missing value for '%s'\n", argv[i]); return 1; } if (scar_cli_parse_f32_bounded("Error:", "--anti-loop", argv[++i], 0.0f, 4.0f, &anti_loop_pen) != 0) return 1; }
        else if (strcmp(argv[i], "--3d") == 0) want_3d = 1;
        else if (strcmp(argv[i], "--3d-points") == 0) { if (i + 1 >= argc) { fprintf(stderr, "Error: missing value for '%s'\n", argv[i]); return 1; } if (parse_u32_bounded("--3d-points", argv[++i], 1u, 16777216u, &pts_3d) != 0) return 1; want_3d = 1; }
        else if (strcmp(argv[i], "--3d-steps") == 0) { if (i + 1 >= argc) { fprintf(stderr, "Error: missing value for '%s'\n", argv[i]); return 1; } if (parse_u32_bounded("--3d-steps", argv[++i], 1u, 4096u, &steps_3d) != 0) return 1; want_3d = 1; }
        else if (strcmp(argv[i], "--3d-out") == 0) { if (scar_cli_parse_path_arg("Error:", "--3d-out", argc, argv, &i, &ply_out) != 0) return 1; want_3d = 1; }
        else {
            fprintf(stderr, "Error: unknown argument '%s'\n", argv[i]);
            return 1;
        }
    }

    if (model_path == NULL) {
        fprintf(stderr, "Error: `scar_lean infer` requires `--model <path.sfield.scar>`\n");
        return 1;
    }
    if (ply_out != NULL && ply_out[0] != '\0' &&
        (scar_paths_may_alias(model_path, ply_out) ||
         (uscar_path != NULL && uscar_path[0] != '\0' && scar_paths_may_alias(uscar_path, ply_out)))) {
        fprintf(stderr, "Error: `--3d-out` must not alias `--model` or `--uscar`\n");
        return 1;
    }

    int use_mode = 0; /* 0 = cpu, 1 = metal, 2 = cuda */
    if (strcmp(backend, "cuda") == 0) {
#ifdef SCAR_HAS_CUDA
        use_mode = 2;
#else
        fprintf(stderr, "Error: CUDA backend requested, but binary built without SCAR_HAS_CUDA=1\n");
        return 1;
#endif
    } else if (strcmp(backend, "metal") == 0) {
#ifdef SCAR_HAS_METAL
        use_mode = 1;
#else
        fprintf(stderr, "Error: Metal backend requested, but binary built without SCAR_HAS_METAL=1\n");
        return 1;
#endif
    } else if (strcmp(backend, "auto") == 0) {
#if defined(SCAR_HAS_CUDA)
        use_mode = 2;
#elif defined(SCAR_HAS_METAL)
        use_mode = 1;
#else
        use_mode = 0;
#endif
    } else if (strcmp(backend, "cpu") == 0) {
        use_mode = 0;
    } else {
        fprintf(stderr, "Error: invalid --backend '%s' (expected auto|cuda|metal|cpu)\n", backend);
        return 1;
    }

    uint32_t plen = (uint32_t)strlen(prompt);
    if (plen == 0u) {
        prompt = " ";
        plen = 1u;
    }
    if (pts_3d == 0u) pts_3d = 192u;
    if (steps_3d == 0u) steps_3d = 8u;
#if SIZE_MAX <= UINT32_MAX * 16ULL
    if (want_3d && (size_t)pts_3d > (SIZE_MAX / 3u) / sizeof(float)) {
        return 1;
    }
#endif

    /* Single-open engine load FIRST (zero peek-then-load TOCTOU race!) */
    ScarEngineConfig eng_cfg;
    memset(&eng_cfg, 0, sizeof(eng_cfg));
    ScarLeanInferBackend bk;
    memset(&bk, 0, sizeof(bk));
    const char* active_backend = "cpu";
    int loaded_mode = -1;
#ifdef SCAR_HAS_CUDA
    ScarTitanCudaEngine* c_eng = NULL;
    ScarBusStateO1 c_st;
    memset(&c_st, 0, sizeof(c_st));
#endif
#ifdef SCAR_HAS_METAL
    ScarMetalEngine* m_eng = NULL;
    ScarBusStateO1 m_st;
    memset(&m_st, 0, sizeof(m_st));
#endif
    ScarCpuEngine* cpu_eng = NULL;
    ScarBusStateO1 cpu_st;
    memset(&cpu_st, 0, sizeof(cpu_st));

#ifdef SCAR_HAS_CUDA
    if (use_mode == 2) {
        if (scar_titan_cuda_load_crystal_mmap(model_path, uscar_path, &c_eng) == 0 &&
            scar_titan_cuda_engine_get_config(c_eng, &eng_cfg) == 0 &&
            scar_titan_cuda_bus_state_init(c_eng, 1u, &c_st) == 0) {
            active_backend = "cuda";
            loaded_mode = 2;
            bk.eng = c_eng; bk.st = &c_st; bk.is_gpu = 1; bk.fwd_seq = lean_wrap_cuda_fwd; bk.ghost_jump = lean_wrap_cuda_ghost; bk.point3d = lean_wrap_cuda_3d;
        } else if (strcmp(backend, "auto") == 0) {
            if (c_eng) { scar_titan_cuda_free(c_eng); c_eng = NULL; }
            use_mode = 0;
        } else {
            if (c_eng) { scar_titan_cuda_free(c_eng); c_eng = NULL; }
            fprintf(stderr, "Error: failed loading CUDA engine '%s'\n", model_path);
            return 1;
        }
    }
#endif

#ifdef SCAR_HAS_METAL
    if (use_mode == 1) {
        if (scar_metal_engine_load_zero_copy(model_path, uscar_path, &m_eng) == 0 &&
            scar_metal_engine_get_config(m_eng, &eng_cfg) == 0 &&
            scar_metal_bus_state_init(m_eng, 1u, &m_st) == 0) {
            active_backend = "metal";
            loaded_mode = 1;
            bk.eng = m_eng; bk.st = &m_st; bk.is_gpu = 1; bk.fwd_seq = lean_wrap_metal_fwd; bk.ghost_jump = lean_wrap_metal_ghost; bk.point3d = lean_wrap_metal_3d;
        } else if (strcmp(backend, "auto") == 0) {
            if (m_eng) { scar_metal_engine_free(m_eng); m_eng = NULL; }
            use_mode = 0;
        } else {
            if (m_eng) { scar_metal_engine_free(m_eng); m_eng = NULL; }
            fprintf(stderr, "Error: failed loading Metal engine '%s'\n", model_path);
            return 1;
        }
    }
#endif

    if (use_mode == 0) {
        if (scar_cpu_engine_load_mmap(model_path, uscar_path, &cpu_eng) != 0 ||
            scar_cpu_engine_get_config(cpu_eng, &eng_cfg) != 0 ||
            scar_cpu_bus_state_init(cpu_eng, 1u, &cpu_st) != 0) {
            if (cpu_eng) scar_cpu_engine_free(cpu_eng);
            fprintf(stderr, "Error: failed loading CPU engine '%s'\n", model_path);
            return 1;
        }
        active_backend = "cpu";
        loaded_mode = 0;
        bk.eng = cpu_eng; bk.st = &cpu_st; bk.is_gpu = 0; bk.fwd_seq = lean_wrap_cpu_fwd; bk.ghost_jump = lean_wrap_cpu_ghost; bk.point3d = lean_wrap_cpu_3d;
    }

    uint32_t model_dw    = eng_cfg.d_world;
    uint32_t model_vocab = eng_cfg.vocab_size;
    int model_has_3d     = (eng_cfg.enable_point_3d != 0u) ? 1 : 0;

    uint8_t* gen_out = NULL;
    float* p_logits  = NULL;
    float* p_probs   = NULL;
    uint8_t* p_acts  = NULL;
    float* l1        = NULL;
    float* pr1       = NULL;
    float* zw_3d     = NULL;
    float* xyz_3d    = NULL;
    int rc = 0;

    if (model_vocab == 0u || model_dw == 0u ||
        (size_t)plen > (SIZE_MAX / (size_t)model_vocab) / sizeof(float)) {
        rc = 1;
    } else if (want_3d && !model_has_3d) {
        fprintf(stderr, "Error: `--3d` requested, but model '%s' has no 3D organ (train with `--enable-3d 1` or promote via `scar_expand_isometric --promote-titan`).\n", model_path);
        rc = 1;
    }

    if (rc == 0) {
        gen_out  = (uint8_t*)calloc((size_t)gen_bytes + 1u, sizeof(uint8_t));
        p_logits = (float*)malloc((size_t)plen * (size_t)model_vocab * sizeof(float));
        p_probs  = (float*)malloc((size_t)plen * (size_t)model_vocab * sizeof(float));
        p_acts   = (uint8_t*)malloc((size_t)plen);
        l1       = (float*)malloc((size_t)model_vocab * sizeof(float));
        pr1      = (float*)malloc((size_t)model_vocab * sizeof(float));
        zw_3d    = want_3d ? (float*)calloc((size_t)model_dw, sizeof(float)) : NULL;
        xyz_3d   = want_3d ? (float*)calloc((size_t)pts_3d * 3u, sizeof(float)) : NULL;
        if (!gen_out || !p_logits || !p_probs || !p_acts || !l1 || !pr1 || (want_3d && (!zw_3d || !xyz_3d))) {
            rc = 1;
        }
    }

    if (rc == 0 && want_3d) {
        int z_rc = -1;
        if (loaded_mode == 0 && cpu_eng != NULL) {
            /* Single-open reuse of loaded CPU engine */
            z_rc = scar_cpu_encode_world_prompt(cpu_eng, (const uint8_t*)prompt, plen, zw_3d);
        } else {
            ScarCpuEngine* z_eng = NULL;
            ScarEngineConfig z_cfg;
            memset(&z_cfg, 0, sizeof(z_cfg));
            if (scar_cpu_engine_load_mmap(model_path, NULL, &z_eng) == 0 && z_eng != NULL &&
                scar_cpu_engine_get_config(z_eng, &z_cfg) == 0 &&
                z_cfg.d_world == eng_cfg.d_world && z_cfg.d_form == eng_cfg.d_form &&
                z_cfg.vocab_size == eng_cfg.vocab_size) {
                z_rc = scar_cpu_encode_world_prompt(z_eng, (const uint8_t*)prompt, plen, zw_3d);
            }
            if (z_eng != NULL) scar_cpu_engine_free(z_eng);
        }
        if (z_rc != 0) {
            fprintf(stderr, "Error: failed encoding world prompt for 3D inference on '%s'\n", model_path);
            rc = 1;
        }
    }

    uint32_t vac_cnt = 0u;
    uint32_t gen_emitted = 0u;
    size_t scache_b0 = 0u, scache_b1 = 0u;
    double t0 = scar_monotonic_ms();
    double dt_3d_ms = 0.0;
    if (rc == 0) {
        rc = lean_run_autoregressive_infer(
            &bk, (const uint8_t*)prompt, plen, gen_bytes, model_dw,
            ghost_branches, ghost_horizon, anti_loop_pen,
            p_logits, p_probs, p_acts, l1, pr1, gen_out, &gen_emitted,
            want_3d, zw_3d, pts_3d, steps_3d, xyz_3d,
            &vac_cnt, &scache_b0, &scache_b1, &dt_3d_ms
        );
    }

    double dt_ms = scar_monotonic_ms() - t0 - dt_3d_ms;
    if (rc == 0) {
        printf("[scar_lean infer | backend=%s | GhostJump K=%u H=%u pen=%.2f] prompt_len=%u | gen_bytes=%u/%u | vac_0x00=%u | %.2f ms | SCache=%zu B (delta=%zu B)\n",
               active_backend, ghost_branches, ghost_horizon, anti_loop_pen,
               plen, gen_emitted, gen_bytes, vac_cnt, dt_ms, scache_b1, scache_b1 - scache_b0);
        printf("Output: %s", prompt);
        for (uint32_t g = 0u; g < gen_emitted; ) {
            uint8_t ch = gen_out[g];
            if (ch == 0u) {
                fputs("[0x00]", stdout);
                ++g;
            } else if ((ch >= 0x20u && ch <= 0x7Eu) || ch == '\n' || ch == '\t') {
                putchar((int)ch);
                ++g;
            } else {
                size_t ulen = lean_utf8_valid_seq_len(gen_out + g, (size_t)(gen_emitted - g));
                if (ulen > 0u) {
                    fwrite(gen_out + g, 1u, ulen, stdout);
                    g += (uint32_t)ulen;
                } else {
                    putchar('.');
                    ++g;
                }
            }
        }
        putchar('\n');
        if (want_3d && render_and_save_optional_3d(xyz_3d, pts_3d, steps_3d, dt_3d_ms, active_backend, ply_out) != 0) {
            rc = 1;
        }
    }

#ifdef SCAR_HAS_CUDA
    if (loaded_mode == 2) {
        scar_titan_cuda_bus_state_free(&c_st);
        scar_titan_cuda_free(c_eng);
    }
#endif
#ifdef SCAR_HAS_METAL
    if (loaded_mode == 1) {
        scar_metal_bus_state_free(&m_st);
        scar_metal_engine_free(m_eng);
    }
#endif
    if (loaded_mode == 0) {
        scar_cpu_bus_state_free(&cpu_st);
        scar_cpu_engine_free(cpu_eng);
    }

    free(gen_out); free(p_logits); free(p_probs); free(p_acts); free(l1); free(pr1); free(zw_3d); free(xyz_3d);
    return (rc == 0) ? 0 : 1;
}

/* ============================================================================
 * 3. Subcommand: `scar_lean bench`
 * ============================================================================ */

static size_t file_size_via_mmap(const char* path) {
    ScarMmapView mv;
    if (scar_mmap_open(path, 0, &mv) != 0) return 0u;
    size_t n = mv.byte_len;
    scar_mmap_close(&mv);
    return n;
}

static int cmd_bench(int argc, char** argv) {
    uint32_t d_model = 64u;
    uint32_t batch   = 4u;
    uint32_t seq_len = 128u;
    uint32_t steps   = 16u;

    for (int i = 2; i < argc; ++i) {
        if (scar_cli_is_help_arg(argv[i])) { print_usage(argv[0]); return 0; }
        else if (strcmp(argv[i], "--d-model") == 0) {
            if (i + 1 >= argc) { fprintf(stderr, "Error: missing value for '%s'\n", argv[i]); return 1; }
            if (scar_cli_parse_u32_mult64("Error:", "--d-model", argv[++i], 0, &d_model) != 0) return 1;
        }
        else if (strcmp(argv[i], "--batch") == 0) { if (i + 1 >= argc) { fprintf(stderr, "Error: missing value for '%s'\n", argv[i]); return 1; } if (parse_u32_bounded("--batch", argv[++i], 1u, 65535u, &batch) != 0) return 1; }
        else if (strcmp(argv[i], "--seq-len") == 0) { if (i + 1 >= argc) { fprintf(stderr, "Error: missing value for '%s'\n", argv[i]); return 1; } if (parse_u32_bounded("--seq-len", argv[++i], 2u, 1048576u, &seq_len) != 0) return 1; }
        else if (strcmp(argv[i], "--steps") == 0) { if (i + 1 >= argc) { fprintf(stderr, "Error: missing value for '%s'\n", argv[i]); return 1; } if (parse_u32_bounded("--steps", argv[++i], 1u, 1000000u, &steps) != 0) return 1; }
        else {
            fprintf(stderr, "Error: unknown argument '%s'\n", argv[i]);
            return 1;
        }
    }
    if (batch == 0u) batch = 1u;
    if (seq_len < 2u) seq_len = 32u;
    if (steps == 0u) steps = 4u;
    if ((uint64_t)batch * (uint64_t)seq_len > (uint64_t)UINT32_MAX - 8ULL ||
        (size_t)batch > SIZE_MAX / (size_t)seq_len) {
        fprintf(stderr, "Error: bench batch*seq_len exceeds bounds\n");
        return 1;
    }

    char path_lean0[512], path_lean1[512], path_full[512];
    int pid = (int)getpid();
    if (scar_fmt_tmp_path(path_lean0, sizeof(path_lean0), "scar_lean_bench_off_%d.sfield.scar", pid) != 0 ||
        scar_fmt_tmp_path(path_lean1, sizeof(path_lean1), "scar_lean_bench_on_%d.sfield.scar",  pid) != 0 ||
        scar_fmt_tmp_path(path_full,  sizeof(path_full),  "scar_full_bench_%d.sfield.scar",      pid) != 0) {
        return 1;
    }

    const uint8_t* seed_ptr = (const uint8_t*)kSyntheticLeanCorpus;
    size_t seed_len = strlen(kSyntheticLeanCorpus);
    size_t bt = (size_t)batch * (size_t)seq_len;
    uint8_t* batch_buf = (uint8_t*)calloc(bt, sizeof(uint8_t));
    if (!batch_buf) return 1;

    /* (a) & (b): Train Scar Lean (ProperTime OFF vs ProperTime ON D1) */
    ScarEngineConfig cfg_off, cfg_on, cfg_full;
    scar_lean_default_config(&cfg_off, d_model);
    cfg_off.enable_proper_time_phase = 0u;

    scar_lean_default_config(&cfg_on, d_model);
    cfg_on.enable_proper_time_phase = 1u;

    scar_default_config(&cfg_full, d_model);

    ScarLeanCpuTrainer *tr_off = NULL, *tr_on = NULL;
    if (scar_lean_cpu_init_from_t0(&cfg_off, seed_ptr, seed_len, NULL, &tr_off) != 0 ||
        scar_lean_cpu_init_from_t0(&cfg_on,  seed_ptr, seed_len, NULL, &tr_on) != 0 ||
        scar_build_crystal_model_v9(path_full, &cfg_full, seed_ptr, seed_len) != 0) {
        free(batch_buf);
        scar_lean_cpu_free(tr_off);
        scar_lean_cpu_free(tr_on);
        return 1;
    }

    ScarBusStateO1 st_off, st_on;
    memset(&st_off, 0, sizeof(st_off));
    memset(&st_on, 0, sizeof(st_on));
    ScarBusStateO1 st_pre, st_post, st_fw_on, st_fw_full, st_o1;
    memset(&st_pre, 0, sizeof(st_pre));
    memset(&st_post, 0, sizeof(st_post));
    memset(&st_fw_on, 0, sizeof(st_fw_on));
    memset(&st_fw_full, 0, sizeof(st_fw_full));
    memset(&st_o1, 0, sizeof(st_o1));
    ScarCpuEngine *eng_off = NULL, *eng_on = NULL, *eng_full = NULL;
    float *log_pre = NULL, *log_post = NULL;
    int bench_err = 0;

    if (scar_lean_cpu_bus_state_init(tr_off, batch, &st_off) != 0 ||
        scar_lean_cpu_bus_state_init(tr_on,  batch, &st_on)  != 0) {
        bench_err = 1;
    }

    float l0_init = 0.0f, l0_end = 0.0f;
    double t0 = scar_monotonic_ms();
    for (uint32_t s = 0u; !bench_err && s < steps; ++s) {
        fill_synthetic_batch(batch_buf, batch, seq_len, (uint64_t)s);
        ScarLeanStepMetrics m;
        if (scar_lean_cpu_train_step_no_grad(tr_off, &st_off, batch_buf, NULL, batch, seq_len, 0.08f, 0.08f, &m) != 0) {
            bench_err = 1;
            break;
        }
        if (s == 0u) l0_init = m.loss_total;
        l0_end = m.loss_total;
    }
    double ms_train_off = (scar_monotonic_ms() - t0) / (double)steps;

    float l1_init = 0.0f, l1_end = 0.0f;
    t0 = scar_monotonic_ms();
    for (uint32_t s = 0u; !bench_err && s < steps; ++s) {
        fill_synthetic_batch(batch_buf, batch, seq_len, (uint64_t)s);
        ScarLeanStepMetrics m;
        if (scar_lean_cpu_train_step_no_grad(tr_on, &st_on, batch_buf, NULL, batch, seq_len, 0.08f, 0.08f, &m) != 0) {
            bench_err = 1;
            break;
        }
        if (s == 0u) l1_init = m.loss_total;
        l1_end = m.loss_total;
    }
    double ms_train_on = (scar_monotonic_ms() - t0) / (double)steps;

    if (!bench_err &&
        (scar_lean_cpu_export_v9(tr_off, path_lean0) != 0 ||
         scar_lean_cpu_export_v9(tr_on,  path_lean1) != 0)) {
        bench_err = 1;
    }

    /* (d): 0.0-Drift Export Check (pre-export live trainer vs reloaded ScarCpuEngine) */
    if (!bench_err &&
        (scar_cpu_engine_load_mmap(path_lean0, NULL, &eng_off) != 0 ||
         scar_cpu_engine_load_mmap(path_lean1, NULL, &eng_on)  != 0 ||
         scar_cpu_engine_load_mmap(path_full,  NULL, &eng_full) != 0)) {
        bench_err = 1;
    }

    fill_synthetic_batch(batch_buf, batch, seq_len, 0ULL);
    if (!bench_err && bt <= (SIZE_MAX / 256u) / sizeof(float)) {
        log_pre  = (float*)malloc(bt * 256u * sizeof(float));
        log_post = (float*)malloc(bt * 256u * sizeof(float));
    }
    if (!bench_err && (!log_pre || !log_post ||
        scar_lean_cpu_bus_state_init(tr_off, batch, &st_pre) != 0 ||
        scar_cpu_bus_state_init(eng_off, batch, &st_post)    != 0 ||
        scar_lean_cpu_forward_sequence(tr_off, &st_pre, batch_buf, batch, seq_len, log_pre, NULL, NULL, NULL) != 0 ||
        scar_cpu_forward_sequence(eng_off, &st_post, batch_buf, batch, seq_len, log_post, NULL, NULL, NULL)   != 0)) {
        bench_err = 1;
    }
    double export_cos = (!bench_err && log_pre && log_post) ? scar_cosine_similarity_f32_f64(log_pre, log_post, bt * 256u) : 0.0;

    /* Forward throughput: Scar Lean (OFF) vs Scar Lean (ON) vs Full Multi-Organ */
    if (!bench_err &&
        (scar_cpu_bus_state_init(eng_on,   batch, &st_fw_on)   != 0 ||
         scar_cpu_bus_state_init(eng_full, batch, &st_fw_full) != 0)) {
        bench_err = 1;
    }

    t0 = scar_monotonic_ms();
    for (uint32_t s = 0u; !bench_err && s < steps; ++s) {
        if (scar_cpu_forward_sequence(eng_off, &st_post, batch_buf, batch, seq_len, log_post, NULL, NULL, NULL) != 0) {
            bench_err = 1;
            break;
        }
    }
    double ms_infer_off = (scar_monotonic_ms() - t0) / (double)steps;

    t0 = scar_monotonic_ms();
    for (uint32_t s = 0u; !bench_err && s < steps; ++s) {
        if (scar_cpu_forward_sequence(eng_on, &st_fw_on, batch_buf, batch, seq_len, log_post, NULL, NULL, NULL) != 0) {
            bench_err = 1;
            break;
        }
    }
    double ms_infer_on = (scar_monotonic_ms() - t0) / (double)steps;

    t0 = scar_monotonic_ms();
    for (uint32_t s = 0u; !bench_err && s < steps; ++s) {
        if (scar_cpu_forward_sequence(eng_full, &st_fw_full, batch_buf, batch, seq_len, log_post, NULL, NULL, NULL) != 0) {
            bench_err = 1;
            break;
        }
    }
    double ms_infer_full = (scar_monotonic_ms() - t0) / (double)steps;

    /* (c): SCache O(1) delta_bytes == 0 across T in {32, 128, 512, 2048} (B = 1) */
    if (!bench_err && scar_cpu_bus_state_init(eng_off, 1u, &st_o1) != 0) {
        bench_err = 1;
    }
    const size_t o1_base = st_o1.total_allocated_bytes;
    size_t max_delta_bytes = 0u;
    const uint32_t t_horizons[4] = {32u, 128u, 512u, 2048u};
    uint8_t* seq2k = (!bench_err) ? (uint8_t*)calloc(2048u, sizeof(uint8_t)) : NULL;
    if (!bench_err && seq2k == NULL) bench_err = 1;
    if (seq2k != NULL) {
        fill_synthetic_batch(seq2k, 1u, 2048u, 7ULL);
        for (int h = 0; !bench_err && h < 4; ++h) {
            if (scar_cpu_forward_sequence(eng_off, &st_o1, seq2k, 1u, t_horizons[h], NULL, NULL, NULL, NULL) != 0) {
                bench_err = 1;
                break;
            }
            size_t diff = (st_o1.total_allocated_bytes >= o1_base)
                ? (st_o1.total_allocated_bytes - o1_base)
                : (o1_base - st_o1.total_allocated_bytes);
            if (diff > max_delta_bytes) max_delta_bytes = diff;
        }
        free(seq2k);
    }
    if (bench_err) {
        fprintf(stderr, "Error: scar_lean bench failed\n");
        goto bench_cleanup;
    }

    size_t sz_lean = file_size_via_mmap(path_lean0);
    size_t sz_full = file_size_via_mmap(path_full);

    printf("================================================================================\n");
    printf(" SOVEREIGN SCAR LEAN (L1..L8) NATIVE BENCHMARK (Zero-Python / Zero-Autograd)\n");
    printf("================================================================================\n");
    printf(" [1] Training (@no_grad, d=%u, B=%u, T=%u, steps=%u):\n", d_model, batch, seq_len, steps);
    printf("     - Scar Lean (ProperTime OFF) : %7.2f ms/step (%9.0f B/s) | loss %.4f -> %.4f\n",
           ms_train_off, ((double)bt * 1000.0) / fmax(ms_train_off, 1e-6), l0_init, l0_end);
    printf("     - Scar Lean (ProperTime ON)  : %7.2f ms/step (%9.0f B/s) | loss %.4f -> %.4f\n",
           ms_train_on,  ((double)bt * 1000.0) / fmax(ms_train_on,  1e-6), l1_init, l1_end);
    printf(" [2] Crystal Inference & Container Footprint (d=%u, B=%u, T=%u):\n", d_model, batch, seq_len);
    printf("     - Scar Lean (ProperTime OFF) : %7.2f ms/call (%9.0f B/s) | model=%6.1f KiB | SCache(B=1)=%zu B\n",
           ms_infer_off,  ((double)bt * 1000.0) / fmax(ms_infer_off,  1e-6), (double)sz_lean / 1024.0, o1_base);
    printf("     - Scar Lean (ProperTime ON)  : %7.2f ms/call (%9.0f B/s) | model=%6.1f KiB | SCache(B=1)=%zu B\n",
           ms_infer_on,   ((double)bt * 1000.0) / fmax(ms_infer_on,   1e-6), (double)sz_lean / 1024.0, o1_base);
    printf("     - Full Multi-Organ Reference : %7.2f ms/call (%9.0f B/s) | model=%6.1f KiB | SCache(B=%u)=%zu B\n",
           ms_infer_full, ((double)bt * 1000.0) / fmax(ms_infer_full, 1e-6), (double)sz_full / 1024.0, batch, st_fw_full.total_allocated_bytes);
    printf(" [3] Strict SCache O(1) Invariance (T = 32..2048, B = 1): %zu B | delta_bytes = %zu\n",
           o1_base, max_delta_bytes);
    printf(" [4] Zero-Shock SCARFDv9 Export Parity (Trainer -> Reloaded CPU): logit_cos = %.7f\n",
           export_cos);

#ifdef SCAR_HAS_METAL
    {
        if (!scar_metal_is_available()) {
            if (getenv("GITHUB_ACTIONS") != NULL && getenv("SCAR_REQUIRE_METAL") == NULL) {
                printf(" [5] Apple Metal Zero-Copy Parity: [SKIP] virtualized CI runner without Metal device\n");
            } else {
                fprintf(stderr, "Error: Apple Metal GPU device unavailable in bench.\n");
                bench_err = 1;
            }
        } else {
            ScarMetalEngine* m_eng = NULL;
            ScarBusStateO1 m_st, c_st1;
            memset(&m_st, 0, sizeof(m_st));
            memset(&c_st1, 0, sizeof(c_st1));
            if (scar_metal_engine_load_zero_copy(path_lean0, NULL, &m_eng) == 0) {
                if (scar_metal_bus_state_init(m_eng, batch, &m_st) == 0 &&
                    scar_cpu_bus_state_init(eng_off, batch, &c_st1) == 0 &&
                    scar_cpu_forward_sequence(eng_off, &c_st1, batch_buf, batch, seq_len, log_pre, NULL, NULL, NULL) == 0 &&
                    scar_metal_forward_sequence(m_eng, &m_st, batch_buf, batch, seq_len, log_post, NULL, NULL, NULL) == 0) {
                    double m_cos = scar_cosine_similarity_f32_f64(log_pre, log_post, bt * 256u);
                    printf(" [5] Apple Metal Zero-Copy Parity: zero_copy=%d | logit_cos = %.7f\n",
                           scar_metal_is_zero_copy_verified(m_eng), m_cos);
                } else {
                    bench_err = 1;
                }
            } else {
                bench_err = 1;
            }
            scar_cpu_bus_state_free(&c_st1);
            scar_metal_bus_state_free(&m_st);
            scar_metal_engine_free(m_eng);
        }
    }
#endif

#ifdef SCAR_HAS_CUDA
    {
        ScarTitanCudaEngine* c_eng = NULL;
        ScarBusStateO1 cu_st, cp_st;
        memset(&cu_st, 0, sizeof(cu_st));
        memset(&cp_st, 0, sizeof(cp_st));
        if (scar_titan_cuda_load_crystal_mmap(path_lean0, NULL, &c_eng) == 0) {
            if (scar_titan_cuda_bus_state_init(c_eng, batch, &cu_st) == 0 &&
                scar_cpu_bus_state_init(eng_off, batch, &cp_st) == 0 &&
                scar_cpu_forward_sequence(eng_off, &cp_st, batch_buf, batch, seq_len, log_pre, NULL, NULL, NULL) == 0 &&
                scar_titan_cuda_forward_sequence(c_eng, &cu_st, batch_buf, batch, seq_len, log_post, NULL, NULL, NULL) == 0) {
                double cu_cos = scar_cosine_similarity_f32_f64(log_pre, log_post, bt * 256u);
                printf(" [5] NVIDIA CUDA Crystal Parity: logit_cos = %.7f\n", cu_cos);
            } else {
                bench_err = 1;
            }
        } else {
            bench_err = 1;
        }
        scar_cpu_bus_state_free(&cp_st);
        scar_titan_cuda_bus_state_free(&cu_st);
        scar_titan_cuda_free(c_eng);

        /* Measure Zero-Sync CUDA @no_grad Training: Scar Lean (L1..L8) vs Full Multi-Organ */
        ScarTitanCudaEngine *cu_lean = NULL, *cu_full = NULL;
        ScarBusStateO1 st_cu_l, st_cu_f;
        memset(&st_cu_l, 0, sizeof(st_cu_l));
        memset(&st_cu_f, 0, sizeof(st_cu_f));
        uint8_t* h_bench_pin = NULL;
        if (scar_titan_cuda_alloc_pinned(bt, (void**)&h_bench_pin) == 0 &&
            scar_titan_cuda_init_from_t0(&cfg_off, seed_ptr, seed_len, NULL, &cu_lean) == 0 &&
            scar_titan_cuda_init_from_t0(&cfg_full, seed_ptr, seed_len, NULL, &cu_full) == 0 &&
            scar_titan_cuda_bus_state_init(cu_lean, batch, &st_cu_l) == 0 &&
            scar_titan_cuda_bus_state_init(cu_full, batch, &st_cu_f) == 0) {
            /* 1 warm-up step outside timed Zero-Sync loop using pinned DMA buffer */
            fill_synthetic_batch(h_bench_pin, batch, seq_len, 0ULL);
            if (scar_titan_cuda_train_step_no_grad(cu_lean, &st_cu_l, h_bench_pin, NULL, batch, seq_len, 0.08f, 0.08f, 0, 1) != 0 ||
                scar_titan_cuda_train_step_no_grad(cu_full, &st_cu_f, h_bench_pin, NULL, batch, seq_len, 0.08f, 0.08f, 0, 1) != 0) {
                bench_err = 1;
            }

            ScarTitanStepMetrics m_l0, m_l1, m_f1;
            memset(&m_l0, 0, sizeof(m_l0));
            memset(&m_l1, 0, sizeof(m_l1));
            memset(&m_f1, 0, sizeof(m_f1));
            if (!bench_err && scar_titan_cuda_flush_metrics(cu_lean, &m_l0) != 0) {
                bench_err = 1;
            }

            double t_cul = scar_monotonic_ms();
            for (uint32_t s = 0u; !bench_err && s < steps; ++s) {
                if (scar_titan_cuda_wait_h2d_copy(cu_lean) != 0 ||
                    scar_titan_cuda_train_step_no_grad(cu_lean, &st_cu_l, h_bench_pin, NULL, batch, seq_len, 0.08f, 0.08f, 0, 0) != 0) {
                    bench_err = 1;
                    break;
                }
            }
            if (!bench_err && scar_titan_cuda_flush_metrics(cu_lean, &m_l1) != 0) {
                bench_err = 1;
            }
            double ms_cu_lean = (scar_monotonic_ms() - t_cul) / (double)steps;

            double t_cuf = scar_monotonic_ms();
            for (uint32_t s = 0u; !bench_err && s < steps; ++s) {
                if (scar_titan_cuda_wait_h2d_copy(cu_full) != 0 ||
                    scar_titan_cuda_train_step_no_grad(cu_full, &st_cu_f, h_bench_pin, NULL, batch, seq_len, 0.08f, 0.08f, 0, 0) != 0) {
                    bench_err = 1;
                    break;
                }
            }
            if (!bench_err && scar_titan_cuda_flush_metrics(cu_full, &m_f1) != 0) {
                bench_err = 1;
            }
            double ms_cu_full = (scar_monotonic_ms() - t_cuf) / (double)steps;

            if (!bench_err) {
                printf(" [6] NVIDIA CUDA Zero-Sync @no_grad Training (d=%u, B=%u, T=%u, steps=%u):\n", d_model, batch, seq_len, steps);
                printf("     - CUDA Scar Lean (L1..L8)  : %7.2f ms/step (%9.0f B/s) | loss %.4f -> %.4f | SCache=%zu B | VRAM=%.2f MiB\n",
                       ms_cu_lean, ((double)bt * 1000.0) / fmax(ms_cu_lean, 1e-6),
                       m_l0.loss_total, m_l1.loss_total, m_l1.scache_state_bytes,
                       (double)m_l1.vram_allocated_bytes / (1024.0 * 1024.0));
                printf("     - CUDA Full Multi-Organ    : %7.2f ms/step (%9.0f B/s) | speedup=%.2fx | SCache=%zu B | VRAM=%.2f MiB\n",
                       ms_cu_full, ((double)bt * 1000.0) / fmax(ms_cu_full, 1e-6),
                       ms_cu_full / fmax(ms_cu_lean, 1e-6), m_f1.scache_state_bytes,
                       (double)m_f1.vram_allocated_bytes / (1024.0 * 1024.0));
            }
        } else {
            bench_err = 1;
        }
        scar_titan_cuda_bus_state_free(&st_cu_l);
        scar_titan_cuda_bus_state_free(&st_cu_f);
        scar_titan_cuda_free(cu_lean);
        scar_titan_cuda_free(cu_full);
        scar_titan_cuda_free_pinned(h_bench_pin);
    }
#endif
    printf("================================================================================\n");

bench_cleanup:
    unlink(path_lean0);
    unlink(path_lean1);
    unlink(path_full);

    free(log_pre);
    free(log_post);
    free(batch_buf);
    scar_cpu_bus_state_free(&st_o1);
    scar_cpu_bus_state_free(&st_fw_on);
    scar_cpu_bus_state_free(&st_fw_full);
    scar_cpu_bus_state_free(&st_pre);
    scar_cpu_bus_state_free(&st_post);
    scar_cpu_bus_state_free(&st_off);
    scar_cpu_bus_state_free(&st_on);
    scar_cpu_engine_free(eng_off);
    scar_cpu_engine_free(eng_on);
    scar_cpu_engine_free(eng_full);
    scar_lean_cpu_free(tr_off);
    scar_lean_cpu_free(tr_on);

    return (!bench_err && max_delta_bytes == 0u && export_cos > 0.999999) ? 0 : 1;
}

/* ============================================================================
 * 4. Subcommand: `scar_lean eval` (Sovereign Canonical Evaluation, AGENTS.md §4.3)
 * ============================================================================ */

static int parse_u64_arg(const char* flag, const char* s, uint64_t* out_v) {
    return scar_cli_parse_u64_bounded("Error:", flag, s, 0ULL, UINT64_MAX, out_v);
}

static const char* scar_eval_backend_name(uint32_t bid) {
    switch (bid) {
        case SCAR_EVAL_BACKEND_CUDA:  return "CUDA";
        case SCAR_EVAL_BACKEND_METAL: return "Apple Metal Zero-Copy";
        case SCAR_EVAL_BACKEND_CPU:   return "C99 SIMD";
        default:                      return "AUTO";
    }
}

static int cmd_eval(int argc, char** argv) {
    const char* model_path = NULL;
    const char* val_path   = NULL;
    const char* ref_path   = NULL;
    const char* uscar_path = NULL;
    const char* backend_s  = "auto";

    ScarCanonicalEvalConfig ecfg;
    scar_canonical_eval_default_config(&ecfg);

    for (int i = 2; i < argc; ++i) {
        if (scar_cli_is_help_arg(argv[i])) {
            print_usage(argv[0]);
            return 0;
        } else if (strcmp(argv[i], "--model") == 0) {
            if (scar_cli_parse_path_arg("Error:", "--model", argc, argv, &i, &model_path) != 0) return 1;
        } else if (strcmp(argv[i], "--val-shard") == 0) {
            if (scar_cli_parse_path_arg("Error:", "--val-shard", argc, argv, &i, &val_path) != 0) return 1;
        } else if (strcmp(argv[i], "--ref-shard") == 0) {
            if (scar_cli_parse_path_arg("Error:", "--ref-shard", argc, argv, &i, &ref_path) != 0) return 1;
        } else if (strcmp(argv[i], "--uscar") == 0) {
            if (scar_cli_parse_path_arg("Error:", "--uscar", argc, argv, &i, &uscar_path) != 0) return 1;
        } else if (strcmp(argv[i], "--backend") == 0) {
            if (i + 1 >= argc) { fprintf(stderr, "Error: missing value for '%s'\n", argv[i]); return 1; }
            backend_s = argv[++i];
        } else if (strcmp(argv[i], "--batch") == 0) {
            if (i + 1 >= argc) { fprintf(stderr, "Error: missing value for '%s'\n", argv[i]); return 1; }
            if (parse_u32_bounded("--batch", argv[++i], 1u, 65535u, &ecfg.batch_size) != 0) return 1;
        } else if (strcmp(argv[i], "--seq-len") == 0) {
            if (i + 1 >= argc) { fprintf(stderr, "Error: missing value for '%s'\n", argv[i]); return 1; }
            if (parse_u32_bounded("--seq-len", argv[++i], 2u, 1048576u, &ecfg.seq_len) != 0) return 1;
        } else if (strcmp(argv[i], "--windows") == 0) {
            if (i + 1 >= argc) { fprintf(stderr, "Error: missing value for '%s'\n", argv[i]); return 1; }
            if (parse_u32_bounded("--windows", argv[++i], 1u, 4096u, &ecfg.num_windows) != 0) return 1;
        } else if (strcmp(argv[i], "--seed") == 0) {
            if (i + 1 >= argc) { fprintf(stderr, "Error: missing value for '%s'\n", argv[i]); return 1; }
            if (parse_u64_arg("--seed", argv[++i], &ecfg.seed_base) != 0) return 1;
        } else if (strcmp(argv[i], "--ghost-branches") == 0) {
            if (i + 1 >= argc) { fprintf(stderr, "Error: missing value for '%s'\n", argv[i]); return 1; }
            if (parse_u32_bounded("--ghost-branches", argv[++i], 0u, 16u, &ecfg.ghost_branches) != 0) return 1;
        } else if (strcmp(argv[i], "--ghost-horizon") == 0) {
            if (i + 1 >= argc) { fprintf(stderr, "Error: missing value for '%s'\n", argv[i]); return 1; }
            if (parse_u32_bounded("--ghost-horizon", argv[++i], 0u, 16u, &ecfg.ghost_horizon) != 0) return 1;
        } else if (strcmp(argv[i], "--anti-loop") == 0) {
            if (i + 1 >= argc) { fprintf(stderr, "Error: missing value for '%s'\n", argv[i]); return 1; }
            if (parse_f32_nonneg_arg("--anti-loop", argv[++i], &ecfg.anti_loop_penalty) != 0) return 1;
        } else {
            fprintf(stderr, "Error: unknown argument '%s'\n", argv[i]);
            return 1;
        }
    }

    if (model_path == NULL || model_path[0] == '\0' || val_path == NULL || val_path[0] == '\0') {
        fprintf(stderr, "Error: `scar_lean eval` requires `--model <path.sfield.scar>` and `--val-shard <val.scarshard>`\n");
        return 1;
    }
    if (ecfg.ghost_branches > 0u && ecfg.ghost_horizon == 0u) {
        fprintf(stderr, "Error: `--ghost-horizon` must be in [1, 16] when `--ghost-branches > 0`\n");
        return 1;
    }

    if (strcmp(backend_s, "auto") == 0) {
        ecfg.backend = SCAR_EVAL_BACKEND_AUTO;
    } else if (strcmp(backend_s, "cpu") == 0) {
        ecfg.backend = SCAR_EVAL_BACKEND_CPU;
    } else if (strcmp(backend_s, "metal") == 0) {
        ecfg.backend = SCAR_EVAL_BACKEND_METAL;
    } else if (strcmp(backend_s, "cuda") == 0) {
        ecfg.backend = SCAR_EVAL_BACKEND_CUDA;
    } else {
        fprintf(stderr, "Error: invalid --backend '%s' (expected auto|cuda|metal|cpu)\n", backend_s);
        return 1;
    }

    ScarMmapView val_mv;
    memset(&val_mv, 0, sizeof(val_mv));
    val_mv.fd = -1;
    if (scar_mmap_open(val_path, 0, &val_mv) != 0 || scar_shard_verify_mmap(&val_mv) != 0) {
        fprintf(stderr, "Error: invalid validation .scarshard '%s'\n", val_path);
        scar_mmap_close(&val_mv);
        return 1;
    }

    ScarMmapView ref_mv;
    memset(&ref_mv, 0, sizeof(ref_mv));
    ref_mv.fd = -1;
    int has_ref = 0;
    if (ref_path != NULL && ref_path[0] != '\0') {
        if (scar_mmap_open(ref_path, 0, &ref_mv) != 0 || scar_shard_verify_mmap(&ref_mv) != 0) {
            fprintf(stderr, "Error: invalid reference .scarshard '%s'\n", ref_path);
            scar_mmap_close(&ref_mv);
            scar_mmap_close(&val_mv);
            return 1;
        }
        has_ref = 1;
    }

    ScarCanonicalEvalReport rep;
    memset(&rep, 0, sizeof(rep));
    double t0 = scar_monotonic_ms();
    int rc = -1;

    if (ecfg.backend == SCAR_EVAL_BACKEND_CUDA) {
#ifdef SCAR_HAS_CUDA
        rc = scar_titan_cuda_evaluate_canonical(model_path, uscar_path, &val_mv, has_ref ? &ref_mv : NULL, &ecfg, &rep);
#else
        fprintf(stderr, "Error: --backend cuda requested, but binary was built without SCAR_HAS_CUDA\n");
        rc = -1;
#endif
    } else if (ecfg.backend == SCAR_EVAL_BACKEND_METAL) {
#ifdef SCAR_HAS_METAL
        rc = scar_metal_evaluate_canonical(model_path, uscar_path, &val_mv, has_ref ? &ref_mv : NULL, &ecfg, &rep);
#else
        fprintf(stderr, "Error: --backend metal requested, but binary was built without SCAR_HAS_METAL\n");
        rc = -1;
#endif
    } else if (ecfg.backend == SCAR_EVAL_BACKEND_CPU) {
        rc = scar_cpu_evaluate_canonical(model_path, uscar_path, &val_mv, has_ref ? &ref_mv : NULL, &ecfg, &rep);
    } else {
#if defined(SCAR_HAS_CUDA)
        rc = scar_titan_cuda_evaluate_canonical(model_path, uscar_path, &val_mv, has_ref ? &ref_mv : NULL, &ecfg, &rep);
#elif defined(SCAR_HAS_METAL)
        rc = scar_metal_evaluate_canonical(model_path, uscar_path, &val_mv, has_ref ? &ref_mv : NULL, &ecfg, &rep);
#else
        rc = scar_cpu_evaluate_canonical(model_path, uscar_path, &val_mv, has_ref ? &ref_mv : NULL, &ecfg, &rep);
#endif
    }
    double dt_ms = scar_monotonic_ms() - t0;

    if (has_ref) scar_mmap_close(&ref_mv);
    scar_mmap_close(&val_mv);

    if (rc != 0) {
        fprintf(stderr, "Error: canonical evaluation failed (rc=%d)\n", rc);
        return 1;
    }

    char preview[65];
    uint32_t p_n = (rep.ghost_gen_bytes <= 64u) ? rep.ghost_gen_bytes : 64u;
    for (uint32_t k = 0u; k < p_n; ++k) {
        uint8_t ch = rep.ghost_sample_utf8[k];
        preview[k] = (ch >= 32u && ch <= 126u) ? (char)ch : '.';
    }
    preview[p_n] = '\0';

    printf("================================================================================\n");
    printf(" SOVEREIGN CANONICAL EVALUATION (AGENTS.md §4.3 | Tsallis-1.5 Fenchel-Young)\n");
    printf("================================================================================\n");
    printf(" Backend   : %s | zero_copy=%d | elapsed=%.1f ms\n",
           scar_eval_backend_name(rep.backend_used), rep.zero_copy_verified, dt_ms);
    printf(" Model     : '%s' (d=%u M=%u E=%u V=%u mode=%s)\n",
           model_path, rep.d_world, rep.num_cycles, rep.num_mos_experts,
           rep.vocab_size, rep.lean_mode ? "ScarLean" : "Titan");
    printf(" Windows   : B=%u x W=%u x T=%u = %llu B (in_cone=%llu, ooc=%llu)\n",
           ecfg.batch_size, ecfg.num_windows, ecfg.seq_len,
           (unsigned long long)rep.total_eval_bytes,
           (unsigned long long)rep.total_in_cone_targets,
           (unsigned long long)rep.total_ooc_targets);
    printf(" L_FY      : stream=%.6f | reset=%.6f | SCache_gain=%+.6f\n",
           rep.loss_fy_stream, rep.loss_fy_reset, rep.context_gain_fy);
    printf(" Accuracy  : top1_stream=%.2f%% | top1_reset=%.2f%% | cap_recall=%.2f%% | mean_|S|=%.2f\n",
           100.0 * rep.top1_acc_stream, 100.0 * rep.top1_acc_reset,
           100.0 * rep.cap_support_recall_stream, rep.mean_support_size);
    printf(" Vacuum0x00: loss_vac_fy=%.6f | ooc_abstain=%.2f%% | in_cone_false_vac=%.2f%%\n",
           rep.loss_vac_fy, 100.0 * rep.ooc_abstain_recall, 100.0 * rep.in_cone_false_vac_rate);
    printf(" Organs    : F2_ratio=%.3fx (%llu pulses | G0=%llu S1=%llu S2=%llu) | USCARv2_active=%u (hits=%llu) | SCache=%zu B (delta=%zu B)\n",
           rep.f2_compression_ratio, (unsigned long long)rep.total_compacted_pulses,
           (unsigned long long)rep.total_g0_pulses,
           (unsigned long long)rep.total_s1_pulses,
           (unsigned long long)rep.total_s2_pulses,
           rep.uscar_active_cartridges, (unsigned long long)rep.uscar_query_hits,
           rep.scache_bytes_wN, rep.scache_delta_bytes);
    printf(" GhostJump : gen=%u B | SuffixAutomaton_LCS=%u B | sample=\"%s\"\n",
           rep.ghost_gen_bytes, rep.ghost_max_lcs_bytes, preview);
    printf("================================================================================\n");

    return (rep.scache_delta_bytes == 0u) ? 0 : 1;
}

int main(int argc, char** argv) {
    setvbuf(stdout, NULL, _IOLBF, 0);
    setvbuf(stderr, NULL, _IONBF, 0);
    if (argc < 2 || scar_cli_is_help_arg(argv[1])) {
        print_usage(argv[0]);
        return (argc < 2) ? 1 : 0;
    }
    if (strcmp(argv[1], "train") == 0) return cmd_train(argc, argv);
    if (strcmp(argv[1], "infer") == 0) return cmd_infer(argc, argv);
    if (strcmp(argv[1], "eval") == 0)  return cmd_eval(argc, argv);
    if (strcmp(argv[1], "bench") == 0) return cmd_bench(argc, argv);

    print_usage(argv[0]);
    return 1;
}
