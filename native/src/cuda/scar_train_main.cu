/*
 * native/src/cuda/scar_train_main.cu
 *
 * Sovereign Zero-PyTorch / Zero-Python Unpruned Titan CUDA Training CLI (scar_train):
 *   - Double-buffered pinned DMA (cudaHostAlloc) over mmap .scarshard UTF-8 byte streams
 *   - 100% Zero-Sync hot training loop (sync_metrics_to_host == 0 inside loop!)
 *   - Elastic mid-flight UVV(4, 0) -> UVV(8, 16) gear switch + V1 nullspace consolidation
 *   - 0.0-drift ATLS crystal annealing & SCARFDv9 export (scar_titan_cuda_anneal_and_export_v9)
 */

#if !defined(_POSIX_C_SOURCE) || _POSIX_C_SOURCE < 200809L
#define _POSIX_C_SOURCE 200809L
#endif

#include <cuda_runtime.h>
#include <ctype.h>
#include <errno.h>
#include <inttypes.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#include "scar_api.h"

static double scar_wall_seconds(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}

static uint8_t* scar_build_synthetic_corpus(size_t* out_len) {
    static const char* kBlocks[] = {
        "\x02System One Sovereign Architecture: Gosset E8 1.000 bpw lattice + Cayley-Woodbury symplectic flow.\x03"
        " Strict O(1) SCache associative memory maintains delta_bytes == 0 across infinite sequence horizons.\n\x04",
        "\x02Tsallis-1.5 spherical cap entmax eliminates exponential softmax tails and enables exact 0x00 vacuum abstention.\x03"
        " Online Ridge Reduced-Rank Regression drains W_fast overload into USCARv2 cartridges with Cholesky-QR2 deflation.\n\x04",
        "\x02Unpruned Titan UVV plasticity combines 4-bit/8-bit sub-Voronoi Vernier, 5-step Riemannian Muon, and Rational C^1 2-bit MoS.\x03"
        " Physical F2 CSR causal pulse compaction and Gate G0 indirect dispatch skip predictable UTF-8 chains with zero GEMMs.\n\x04",
        "\x02Arquitetura soberana em C99, Metal Zero-Copy e CUDA C++20 sem PyTorch, sem autograd e sem distribuicoes Gaussianas.\x03"
        " Invariancia dinamica Sterbenz-Dekker 2^E garante estabilidade numerica de +-FLT_MAX ate subnormais IEEE-754.\n\x04"
    };
    const size_t n_blocks = sizeof(kBlocks) / sizeof(kBlocks[0]);
    const size_t target_bytes = 262144u; /* 256 KiB structured UTF-8 corpus */
    uint8_t* buf = (uint8_t*)malloc(target_bytes);
    if (!buf) {
        *out_len = 0u;
        return nullptr;
    }
    size_t pos = 0u;
    uint64_t idx = 0ULL;
    while (pos < target_bytes) {
        const char* blk = kBlocks[idx % n_blocks];
        size_t blen = strlen(blk);
        size_t copy_n = (pos + blen <= target_bytes) ? blen : (target_bytes - pos);
        memcpy(buf + pos, blk, copy_n);
        pos += copy_n;
        ++idx;
    }
    *out_len = target_bytes;
    return buf;
}

static const char* scar_grow_trigger_name(uint32_t reason) {
    switch (reason) {
        case SCAR_GROW_TRIGGER_VORONOI_STALL:   return "VORONOI_STALL (coarse Gosset E8 saturated under live tangent pressure)";
        case SCAR_GROW_TRIGGER_CAP_PLATEAU:     return "CAP_PLATEAU (Tsallis-1.5 spherical cap EMA plateau)";
        case SCAR_GROW_TRIGGER_MAX_LEAN_BUDGET: return "MAX_LEAN_BUDGET (deterministic Stage-1 ceiling reached)";
        default:                                return "NONE";
    }
}

static void scar_print_usage(const char* prog) {
    printf("Usage: %s [options]\n", prog);
    printf("  --auto-grow|--promote-titan  Linked Phase 1 (Scar Lean L8) -> Phase 2 (Titan UVV(8,16) + 7-Axis Growth + ATLS)\n");
    printf("  --lean                    Use 8-Stage Sovereign Scar Lean (L1..L8, vernier_bits=0, 0.0-drift export)\n");
    printf("  --proper-time <0|1>       Optional planar SO(2) proper-time phase (default: 0 per D1 ablation)\n");
    printf("  --enable-3d <0|1> | --3d  Optional PointScarFlow 3D head (0 = omit 3D, 1 = enable 3D)\n");
    printf("  --d-model <uint>          Model dimension (multiple of 64, default: 128; 256 in --auto-grow)\n");
    printf("  --cycles <uint>           Symplectic macro-cycles M (default: config default)\n");
    printf("  --base-rank <uint>        Unrestricted Cayley generator rank r_b (default: config default)\n");
    printf("  --scar-rank <uint>        2-bit ternary scar rank r_s ([0..65535], default: config default)\n");
    printf("  --mos-rank <uint>         2-bit MoS specialist rank r_m ([1..65535], default: config default)\n");
    printf("  --mos-experts <uint>      MoS 2-bit specialist count E (default: config default)\n");
    printf("  --mos-topk <uint>         Active top-k specialists per pulse (default: config default)\n");
    printf("  --grow-d-world <uint>     Phase-2 target d_world in --auto-grow (default: 2x d-model)\n");
    printf("  --grow-cycles <uint>      Phase-2 target macro-cycles in --auto-grow (default: 4)\n");
    printf("  --grow-experts <uint>     Phase-2 target MoS experts in --auto-grow (default: 4x Lean experts)\n");
    printf("  --grow-topk <uint>        Phase-2 target MoS top-k in --auto-grow (default: 2)\n");
    printf("  --min-lean-steps <uint>   Minimum Phase-1 warmup steps before checking Voronoi stall\n");
    printf("  --max-lean-steps <uint>   Maximum Phase-1 steps before mandatory Phase-2 handoff\n");
    printf("  --voronoi-thresh <float>  Voronoi jump-rate stall threshold (default: 0.0025)\n");
    printf("  --plateau-tol <float>     Relative Tsallis-1.5 EMA plateau tolerance (default: 0.010)\n");
    printf("  --vernier-bits <0|4|8>    Sub-Voronoi Vernier bits (0 = L8 pure crystal, 4 or 8 = UVV)\n");
    printf("  --steps <uint>            Number of @no_grad steps (default: 50; 200 in --auto-grow)\n");
    printf("  --seq-len <uint>          UTF-8 sequence horizon T (default: 512; 2048 in --auto-grow)\n");
    printf("  --batch-size|--batch <u>  Batch size B (default: 4; 32 in --auto-grow on CUDA 80GB)\n");
    printf("  --lr-e8 <float>           Gosset E8 + 2-bit ternary learning rate (default: 0.025)\n");
    printf("  --lr-pole <float>         Riemannian Muon unit-sphere pole learning rate (default: 0.020)\n");
    printf("  --cosine-lr               Smooth deterministic cosine cooling of lr-e8, lr-pole & Noble-8 QMC dither\n");
    printf("  --lr-min-scale <float>    Minimum cosine lr ratio in [0.0, 1.0] (default: 0.10)\n");
    printf("  --log-every <uint>        Explicit telemetry flush interval (default: 10)\n");
    printf("  --gear-switch-step <int>  Step to shift UVV(4,0) -> UVV(8,16) + V1 (default: 25, -1 in --lean)\n");
    printf("  --shard <path>            Input .scarshard path (default: auto-synthesized UTF-8 shard)\n");
    printf("  --uscar <path>            Optional .uscar v2 mmap path for online RRR cartridges\n");
    printf("  --stel <path>             Optional .stel (SCARTEL1) binary ring telemetry mmap path\n");
    printf("  --out <path>              Output .sfield.scar v9 path (default: <tmpdir>/scar_titan_trained.sfield.scar, tmpdir = $SCAR_TEST_TMPDIR | /tmp | $TMPDIR)\n");
}

int main(int argc, char** argv) {
    int      auto_grow       = 0;
    int      use_lean        = 0;
    int      has_pt_ovr      = 0;
    uint32_t proper_time_ovr = 0u;
    int      has_3d_ovr      = 0;
    uint32_t enable_3d_ovr   = 0u;
    int      has_d_ovr       = 0;
    uint32_t d_model         = 128u;
    int      has_cycles_ovr  = 0;
    uint32_t cycles_ovr      = 0u;
    int      has_brank_ovr   = 0;
    uint32_t base_rank_ovr   = 0u;
    int      has_srank_ovr   = 0;
    uint32_t scar_rank_ovr   = 0u;
    int      has_mrank_ovr   = 0;
    uint32_t mos_rank_ovr    = 0u;
    int      has_mos_exp_ovr = 0;
    uint32_t mos_exp_ovr     = 0u;
    int      has_mos_tk_ovr  = 0;
    uint32_t mos_topk_ovr    = 0u;
    uint32_t grow_d_world    = 0u;
    uint32_t grow_cycles     = 0u;
    uint32_t grow_experts    = 0u;
    uint32_t grow_topk       = 0u;
    uint32_t min_lean_steps  = 0u;
    uint32_t max_lean_steps  = 0u;
    int      has_vor_ovr     = 0;
    float    voronoi_thresh  = 0.0025f;
    int      has_plat_ovr    = 0;
    float    plateau_tol     = 0.010f;
    int      has_vb_ovr      = 0;
    uint32_t vernier_ovr     = 4u;
    int      has_steps_ovr   = 0;
    uint32_t steps           = 50u;
    int      has_seq_ovr     = 0;
    uint32_t seq_len         = 512u;
    int      has_batch_ovr   = 0;
    uint32_t batch_size      = 4u;
    int      has_lre8_ovr    = 0;
    float    lr_e8           = 0.025f;
    int      has_lrpole_ovr  = 0;
    float    lr_pole         = 0.020f;
    int      cosine_lr       = 0;
    float    lr_min_scale    = 0.10f;
    int      has_log_ovr     = 0;
    uint32_t log_every       = 10u;
    int      has_gear_ovr    = 0;
    int      gear_step       = 25;
    const char* shard_arg    = nullptr;
    const char* uscar_arg    = nullptr;
    const char* stel_arg     = nullptr;
    char        default_out_path[512];
    if (scar_make_tmp_path(default_out_path, sizeof(default_out_path), "scar_titan_trained.sfield.scar") != 0) {
        snprintf(default_out_path, sizeof(default_out_path), "scar_titan_trained.sfield.scar");
    }
    const char* out_path     = default_out_path;

    auto parse_f32_nonneg = [](const char* flag, const char* s, float* out_v) -> bool {
        if (!s || s[0] == '\0' || isspace((unsigned char)s[0])) {
            fprintf(stderr, "[scar_train] Invalid numeric value for '%s'.\n", flag);
            return false;
        }
        errno = 0;
        char* endp = nullptr;
        float v = strtof(s, &endp);
        if ((errno == ERANGE && !scar_isfinite_f32(v)) || endp == s || *endp != '\0' || !scar_isfinite_f32(v) || v < 0.0f) {
            fprintf(stderr, "[scar_train] '%s' requires a finite non-negative float (got '%s').\n", flag, s);
            return false;
        }
        if (v == 0.0f) v = 0.0f;
        *out_v = v;
        return true;
    };

    auto parse_u32_bounded = [](const char* flag, const char* s, uint32_t min_v, uint32_t max_v, uint32_t* out_v) -> bool {
        if (!s || s[0] == '\0' || isspace((unsigned char)s[0]) || s[0] == '-' || s[0] == '+') {
            fprintf(stderr, "[scar_train] '%s' requires an unsigned integer in [%u, %u] (got '%s').\n",
                    flag, min_v, max_v, s ? s : "(null)");
            return false;
        }
        errno = 0;
        char* endp = nullptr;
        unsigned long v = strtoul(s, &endp, 10);
        if (errno == ERANGE || endp == s || *endp != '\0' || v < (unsigned long)min_v || v > (unsigned long)max_v) {
            fprintf(stderr, "[scar_train] '%s' requires an unsigned integer in [%u, %u] (got '%s').\n",
                    flag, min_v, max_v, s);
            return false;
        }
        *out_v = (uint32_t)v;
        return true;
    };
    auto parse_i32_bounded = [](const char* flag, const char* s, int min_v, int max_v, int* out_v) -> bool {
        if (!s || s[0] == '\0' || isspace((unsigned char)s[0])) {
            fprintf(stderr, "[scar_train] '%s' requires an integer in [%d, %d] (got '%s').\n",
                    flag, min_v, max_v, s ? s : "(null)");
            return false;
        }
        errno = 0;
        char* endp = nullptr;
        long v = strtol(s, &endp, 10);
        if (errno == ERANGE || endp == s || *endp != '\0' || v < (long)min_v || v > (long)max_v) {
            fprintf(stderr, "[scar_train] '%s' requires an integer in [%d, %d] (got '%s').\n",
                    flag, min_v, max_v, s);
            return false;
        }
        *out_v = (int)v;
        return true;
    };

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--help") == 0 || strcmp(argv[i], "-h") == 0) {
            scar_print_usage(argv[0]);
            return 0;
        } else if (strcmp(argv[i], "--auto-grow") == 0 || strcmp(argv[i], "--promote-titan") == 0) {
            auto_grow = 1;
        } else if (strcmp(argv[i], "--lean") == 0) {
            use_lean = 1;
        } else if (strcmp(argv[i], "--proper-time") == 0 && i + 1 < argc) {
            uint32_t pv = 0u;
            if (!parse_u32_bounded("--proper-time", argv[++i], 0u, 1u, &pv)) return 1;
            proper_time_ovr = pv;
            has_pt_ovr = 1;
        } else if (strcmp(argv[i], "--enable-3d") == 0 && i + 1 < argc) {
            uint32_t ev = 0u;
            if (!parse_u32_bounded("--enable-3d", argv[++i], 0u, 1u, &ev)) return 1;
            enable_3d_ovr = ev;
            has_3d_ovr = 1;
        } else if (strcmp(argv[i], "--3d") == 0) {
            enable_3d_ovr = 1u;
            has_3d_ovr = 1;
        } else if (strcmp(argv[i], "--d-model") == 0 && i + 1 < argc) {
            if (!parse_u32_bounded("--d-model", argv[++i], 64u, 65472u, &d_model)) return 1;
            has_d_ovr = 1;
        } else if (strcmp(argv[i], "--cycles") == 0 && i + 1 < argc) {
            if (!parse_u32_bounded("--cycles", argv[++i], 1u, SCAR_MAX_MACRO_CYCLES, &cycles_ovr)) return 1;
            has_cycles_ovr = 1;
        } else if (strcmp(argv[i], "--base-rank") == 0 && i + 1 < argc) {
            if (!parse_u32_bounded("--base-rank", argv[++i], 1u, 65535u, &base_rank_ovr)) return 1;
            has_brank_ovr = 1;
        } else if (strcmp(argv[i], "--scar-rank") == 0 && i + 1 < argc) {
            if (!parse_u32_bounded("--scar-rank", argv[++i], 0u, 65535u, &scar_rank_ovr)) return 1;
            has_srank_ovr = 1;
        } else if (strcmp(argv[i], "--mos-rank") == 0 && i + 1 < argc) {
            if (!parse_u32_bounded("--mos-rank", argv[++i], 0u, 65535u, &mos_rank_ovr)) return 1;
            has_mrank_ovr = 1;
        } else if (strcmp(argv[i], "--mos-experts") == 0 && i + 1 < argc) {
            if (!parse_u32_bounded("--mos-experts", argv[++i], 0u, 65535u, &mos_exp_ovr)) return 1;
            has_mos_exp_ovr = 1;
        } else if (strcmp(argv[i], "--mos-topk") == 0 && i + 1 < argc) {
            if (!parse_u32_bounded("--mos-topk", argv[++i], 0u, 4u, &mos_topk_ovr)) return 1;
            has_mos_tk_ovr = 1;
        } else if (strcmp(argv[i], "--grow-d-world") == 0 && i + 1 < argc) {
            if (!parse_u32_bounded("--grow-d-world", argv[++i], 64u, 65472u, &grow_d_world)) return 1;
        } else if (strcmp(argv[i], "--grow-cycles") == 0 && i + 1 < argc) {
            if (!parse_u32_bounded("--grow-cycles", argv[++i], 1u, SCAR_MAX_MACRO_CYCLES, &grow_cycles)) return 1;
        } else if (strcmp(argv[i], "--grow-experts") == 0 && i + 1 < argc) {
            if (!parse_u32_bounded("--grow-experts", argv[++i], 0u, 65535u, &grow_experts)) return 1;
        } else if (strcmp(argv[i], "--grow-topk") == 0 && i + 1 < argc) {
            if (!parse_u32_bounded("--grow-topk", argv[++i], 1u, 4u, &grow_topk)) return 1;
        } else if (strcmp(argv[i], "--min-lean-steps") == 0 && i + 1 < argc) {
            if (!parse_u32_bounded("--min-lean-steps", argv[++i], 1u, (uint32_t)INT32_MAX, &min_lean_steps)) return 1;
        } else if (strcmp(argv[i], "--max-lean-steps") == 0 && i + 1 < argc) {
            if (!parse_u32_bounded("--max-lean-steps", argv[++i], 1u, (uint32_t)INT32_MAX, &max_lean_steps)) return 1;
        } else if (strcmp(argv[i], "--voronoi-thresh") == 0 && i + 1 < argc) {
            if (!parse_f32_nonneg("--voronoi-thresh", argv[++i], &voronoi_thresh)) return 1;
            has_vor_ovr = 1;
        } else if (strcmp(argv[i], "--plateau-tol") == 0 && i + 1 < argc) {
            if (!parse_f32_nonneg("--plateau-tol", argv[++i], &plateau_tol)) return 1;
            has_plat_ovr = 1;
        } else if (strcmp(argv[i], "--vernier-bits") == 0 && i + 1 < argc) {
            if (!parse_u32_bounded("--vernier-bits", argv[++i], 0u, 8u, &vernier_ovr)) return 1;
            has_vb_ovr = 1;
        } else if (strcmp(argv[i], "--steps") == 0 && i + 1 < argc) {
            if (!parse_u32_bounded("--steps", argv[++i], 1u, (uint32_t)INT32_MAX, &steps)) return 1;
            has_steps_ovr = 1;
        } else if (strcmp(argv[i], "--seq-len") == 0 && i + 1 < argc) {
            if (!parse_u32_bounded("--seq-len", argv[++i], 16u, 1073741820u, &seq_len)) return 1;
            has_seq_ovr = 1;
        } else if ((strcmp(argv[i], "--batch-size") == 0 || strcmp(argv[i], "--batch") == 0) && i + 1 < argc) {
            if (!parse_u32_bounded(argv[i], argv[i + 1], 1u, (uint32_t)INT32_MAX, &batch_size)) return 1;
            ++i;
            has_batch_ovr = 1;
        } else if (strcmp(argv[i], "--lr-e8") == 0 && i + 1 < argc) {
            if (!parse_f32_nonneg("--lr-e8", argv[++i], &lr_e8)) return 1;
            has_lre8_ovr = 1;
        } else if (strcmp(argv[i], "--lr-pole") == 0 && i + 1 < argc) {
            if (!parse_f32_nonneg("--lr-pole", argv[++i], &lr_pole)) return 1;
            has_lrpole_ovr = 1;
        } else if (strcmp(argv[i], "--cosine-lr") == 0) {
            cosine_lr = 1;
        } else if (strcmp(argv[i], "--lr-min-scale") == 0 && i + 1 < argc) {
            if (!parse_f32_nonneg("--lr-min-scale", argv[++i], &lr_min_scale) || lr_min_scale > 1.0f) {
                fprintf(stderr, "[scar_train] '--lr-min-scale' must be in [0.0, 1.0].\n");
                return 1;
            }
            cosine_lr = 1;
        } else if (strcmp(argv[i], "--log-every") == 0 && i + 1 < argc) {
            if (!parse_u32_bounded("--log-every", argv[++i], 1u, UINT32_MAX, &log_every)) return 1;
            has_log_ovr = 1;
        } else if (strcmp(argv[i], "--gear-switch-step") == 0 && i + 1 < argc) {
            if (!parse_i32_bounded("--gear-switch-step", argv[++i], -1, INT_MAX, &gear_step)) return 1;
            has_gear_ovr = 1;
        } else if (strcmp(argv[i], "--shard") == 0 && i + 1 < argc) {
            shard_arg = argv[++i];
        } else if (strcmp(argv[i], "--uscar") == 0 && i + 1 < argc) {
            uscar_arg = argv[++i];
        } else if (strcmp(argv[i], "--stel") == 0 && i + 1 < argc) {
            stel_arg = argv[++i];
        } else if (strcmp(argv[i], "--out") == 0 && i + 1 < argc) {
            out_path = argv[++i];
        } else {
            fprintf(stderr, "[scar_train] Unknown or incomplete argument: %s\n", argv[i]);
            scar_print_usage(argv[0]);
            return 1;
        }
    }

    if (auto_grow) {
        if (!has_d_ovr)     d_model    = 256u;
        if (!has_steps_ovr) steps      = 200u;
        if (!has_batch_ovr) batch_size = 32u;
        if (!has_seq_ovr)   seq_len    = 2048u;
    }

    if (has_vb_ovr && vernier_ovr != 0u && vernier_ovr != 4u && vernier_ovr != 8u) {
        fprintf(stderr, "[scar_train] Invalid --vernier-bits=%u (must be 0, 4, or 8).\n", vernier_ovr);
        return 1;
    }
    if (use_lean && !has_gear_ovr) {
        gear_step = -1; /* Keep L8 pure crystal vernier_bits=0 throughout training for 0.0-drift export! */
    }

    if (d_model < 64u || d_model > 65472u || (d_model & 63u) != 0u ||
        (grow_d_world != 0u && (grow_d_world < 64u || grow_d_world > 65472u || (grow_d_world & 63u) != 0u)) ||
        batch_size == 0u || seq_len < 16u || seq_len > 1073741820u || steps == 0u ||
        (uint64_t)batch_size * (uint64_t)seq_len > (uint64_t)INT32_MAX) {
        fprintf(stderr, "[scar_train] Invalid dimensions: d_model=%u (must be 64*k <= 65472), B=%u, T=%u, steps=%u\n",
                d_model, batch_size, seq_len, steps);
        return 1;
    }
    if (log_every == 0u) log_every = 10u;

    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count <= 0) {
        fprintf(stderr, "[scar_train] No CUDA GPU detected.\n");
        return 1;
    }
    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, 0);
    printf("[scar_train] Sovereign Titan CUDA Trainer | GPU: %s (SM %d.%d, %.1f GiB VRAM)\n",
           prop.name, prop.major, prop.minor, (double)prop.totalGlobalMem / (1024.0 * 1024.0 * 1024.0));

    char auto_shard_path[512];
    auto_shard_path[0] = '\0';
    uint8_t* synth_corpus = nullptr;
    size_t synth_len = 0u;
    const char* use_shard_path = shard_arg;

    if (use_shard_path == nullptr) {
        synth_corpus = scar_build_synthetic_corpus(&synth_len);
        if (!synth_corpus) {
            fprintf(stderr, "[scar_train] Failed to allocate synthetic UTF-8 corpus.\n");
            return 1;
        }
        char shard_name[96];
        snprintf(shard_name, sizeof(shard_name), "scar_train_auto_%d.scarshard", (int)getpid());
        if (scar_make_tmp_path(auto_shard_path, sizeof(auto_shard_path), shard_name) != 0 ||
            scar_shard_pack_utf8(auto_shard_path, synth_corpus, synth_len, seq_len * 2u) != 0) {
            fprintf(stderr, "[scar_train] Failed to pack temporary .scarshard.\n");
            free(synth_corpus);
            return 1;
        }
        use_shard_path = auto_shard_path;
    }

    ScarMmapView shard_mmap;
    if (scar_mmap_open(use_shard_path, 0, &shard_mmap) != 0) {
        fprintf(stderr, "[scar_train] Failed to mmap shard: %s\n", use_shard_path);
        if (auto_shard_path[0]) unlink(auto_shard_path);
        free(synth_corpus);
        return 1;
    }
    if (scar_shard_verify_mmap(&shard_mmap) != 0) {
        fprintf(stderr, "[scar_train] Invalid or corrupted .scarshard (CRC32/header check failed): %s\n", use_shard_path);
        scar_mmap_close(&shard_mmap);
        if (auto_shard_path[0]) unlink(auto_shard_path);
        free(synth_corpus);
        return 1;
    }

    const uint8_t* seed_ptr = synth_corpus;
    size_t seed_len = synth_len;
    if (seed_ptr == nullptr && shard_mmap.byte_len >= sizeof(ScarShardHeaderV1)) {
        ScarShardHeaderV1 sh;
        memcpy(&sh, shard_mmap.base_ptr, sizeof(sh));
        if (sh.bytes_off < shard_mmap.byte_len) {
            seed_ptr = (const uint8_t*)shard_mmap.base_ptr + sh.bytes_off;
            seed_len = shard_mmap.byte_len - (size_t)sh.bytes_off;
            if (seed_len > 65536u) seed_len = 65536u;
        }
    }

    if (auto_grow) {
        ScarAutoGrowConfig ag;
        scar_auto_grow_default_config(&ag, d_model, steps);
        ag.batch_size = batch_size;
        ag.seq_len    = seq_len;
        if (has_cycles_ovr  && cycles_ovr > 0u)   ag.lean_cycles        = cycles_ovr;
        if (has_mos_exp_ovr && mos_exp_ovr > 0u)  ag.lean_experts       = mos_exp_ovr;
        if (has_mos_tk_ovr  && mos_topk_ovr > 0u) ag.lean_topk          = mos_topk_ovr;
        if (has_brank_ovr   && base_rank_ovr > 0u) ag.base_rank         = base_rank_ovr;
        if (has_srank_ovr)                        ag.scar_rank          = scar_rank_ovr;
        if (has_mrank_ovr)                        ag.mos_rank           = mos_rank_ovr;
        if (has_pt_ovr)                           ag.enable_proper_time = proper_time_ovr;
        if (has_3d_ovr) {
            ag.enable_point_3d      = (int)enable_3d_ovr;
            ag.keep_3d_off_in_titan = (enable_3d_ovr == 0u) ? 1 : 0;
        }
        if (grow_d_world > 0u)   ag.target_d_world     = grow_d_world;
        if (grow_cycles > 0u)    ag.target_cycles      = grow_cycles;
        if (grow_experts > 0u)   ag.target_mos_experts = grow_experts;
        if (grow_topk > 0u)      ag.target_mos_topk    = grow_topk;
        if (has_vb_ovr && vernier_ovr != 0u) ag.titan_vernier_bits = vernier_ovr;
        if (min_lean_steps > 0u) ag.min_lean_steps     = min_lean_steps;
        if (max_lean_steps > 0u) ag.max_lean_steps     = max_lean_steps;
        if (has_vor_ovr)         ag.voronoi_stall_thresh = voronoi_thresh;
        if (has_plat_ovr)        ag.plateau_rel_tol      = plateau_tol;
        if (has_log_ovr)         ag.check_every          = log_every;
        if (has_lre8_ovr) {
            ag.lr_e8_phase1 = lr_e8;
            ag.lr_e8_phase2 = 0.5f * lr_e8;
        }
        if (has_lrpole_ovr) {
            ag.lr_pole_phase1 = lr_pole;
            ag.lr_pole_phase2 = 0.5f * lr_pole;
        }
        ag.cosine_lr    = (uint32_t)cosine_lr;
        ag.lr_min_scale = lr_min_scale;

        const uint32_t max_cyc_stel = (ag.target_cycles > 0u) ? ag.target_cycles : ((ag.lean_cycles >= 3u) ? (ag.lean_cycles + 2u) : 4u);
        const uint32_t max_exp_stel = (ag.target_mos_experts > 0u) ? ag.target_mos_experts : (ag.lean_experts * 4u);
        ScarMmapView ag_stel;
        memset(&ag_stel, 0, sizeof(ag_stel));
        int ag_has_stel = 0;
        if (stel_arg != nullptr) {
            if (scar_stel_create_file(stel_arg, 512u, 3u + 4u * max_cyc_stel, max_exp_stel) != 0 ||
                scar_mmap_open(stel_arg, 1, &ag_stel) != 0) {
                fprintf(stderr, "[scar_train] Failed to create/mmap .stel file: %s\n", stel_arg);
                scar_mmap_close(&shard_mmap);
                if (auto_shard_path[0]) unlink(auto_shard_path);
                free(synth_corpus);
                return 1;
            }
            ag_has_stel = 1;
        }
        free(synth_corpus);
        synth_corpus = nullptr;

        printf("[scar_train | AUTO-GROW CUDA 80GB] Phase 1 Lean(d=%u, M=%u, E=%u, K=%u) -> Phase 2 Titan UVV(%u,%u) | B=%u T=%u total_steps=%u\n",
               ag.d_model_init, ag.lean_cycles, ag.lean_experts, ag.lean_topk,
               ag.titan_vernier_bits, ag.titan_fast_rank, ag.batch_size, ag.seq_len, ag.total_steps);

        double t_ag0 = scar_wall_seconds();
        ScarAutoGrowReport rep;
        int ag_rc = scar_titan_cuda_auto_grow_train(
            &ag, &shard_mmap, uscar_arg, ag_has_stel ? &ag_stel : nullptr, out_path, &rep
        );
        double ag_sec = scar_wall_seconds() - t_ag0;
        if (ag_rc != 0) {
            fprintf(stderr, "[scar_train] scar_titan_cuda_auto_grow_train failed (rc=%d).\n", ag_rc);
        } else {
            double mb_s = (ag_sec > 1e-9) ? ((double)rep.total_bytes_seen / (ag_sec * 1024.0 * 1024.0)) : 0.0;
            printf("[scar_train | AUTO-GROW COMPLETE] %.3f s (%.2f MiB/s)\n", ag_sec, mb_s);
            printf("  Trigger       : %s at step %u (P1=%u steps / %" PRIu64 " B, P2=%u steps, total=%" PRIu64 " B)\n",
                   scar_grow_trigger_name(rep.trigger_reason), rep.promote_step,
                   rep.phase1_steps_run, rep.phase1_bytes_seen, rep.phase2_steps_run, rep.total_bytes_seen);
            printf("  Morphogenesis : d=%u -> %u | cycles -> %u | MoS experts -> %u | RRR drains=%u\n",
                   rep.phase1_d_world, rep.phase2_d_world, rep.phase2_cycles, rep.phase2_experts, rep.rrr_online_drains);
            printf("  Losses & Cos  : T=0 %.4f -> promote %.4f -> final %.4f | handoff_cos=%.7f | export_cos=%.7f\n",
                   rep.loss_t0, rep.loss_at_promote, rep.loss_final, rep.handoff_logit_cos, rep.export_logit_cos);
            printf("  Memory O(1)   : SCache P1=%zu B, P2=%zu B (delta=%zu B) | Peak VRAM=%.2f MiB | Crystal='%s'\n",
                   rep.phase1_scache_bytes, rep.phase2_scache_bytes, rep.scache_delta_bytes,
                   (double)rep.phase2_vram_bytes / (1024.0 * 1024.0), out_path);
        }

        if (ag_has_stel) scar_mmap_close(&ag_stel);
        scar_mmap_close(&shard_mmap);
        if (auto_shard_path[0]) unlink(auto_shard_path);
        return (ag_rc == 0) ? 0 : 1;
    }

    ScarEngineConfig cfg;
    if (use_lean) {
        scar_lean_default_config(&cfg, d_model);
    } else {
        scar_default_config(&cfg, d_model);
        cfg.vernier_bits   = 4u;
        cfg.fast_scar_rank = 0u;
    }
    if (has_cycles_ovr && cycles_ovr > 0u) cfg.num_cycles               = cycles_ovr;
    if (has_brank_ovr  && base_rank_ovr > 0u) cfg.base_rank             = base_rank_ovr;
    if (has_srank_ovr)                        cfg.scar_rank             = scar_rank_ovr;
    if (has_mrank_ovr)                        cfg.mos_rank              = mos_rank_ovr;
    if (has_mos_exp_ovr)                      cfg.num_mos_experts       = mos_exp_ovr;
    if (has_mos_tk_ovr)                       cfg.mos_top_k             = mos_topk_ovr;
    if (has_vb_ovr)                           cfg.vernier_bits             = vernier_ovr;
    if (has_pt_ovr)                           cfg.enable_proper_time_phase = proper_time_ovr;
    if (has_3d_ovr)                           cfg.enable_point_3d          = enable_3d_ovr;

    const uint32_t stel_num_layers = cfg.lean_mode ? (1u + 2u * cfg.num_cycles) : (3u + 4u * cfg.num_cycles);
    const uint32_t stel_num_mos    = cfg.num_mos_experts;
    ScarMmapView stel_mmap;
    memset(&stel_mmap, 0, sizeof(stel_mmap));
    int has_stel = 0;
    if (stel_arg != nullptr) {
        if (scar_stel_create_file(stel_arg, 256u, stel_num_layers, stel_num_mos) != 0 ||
            scar_mmap_open(stel_arg, 1, &stel_mmap) != 0) {
            fprintf(stderr, "[scar_train] Failed to create/mmap .stel telemetry file: %s\n", stel_arg);
            scar_mmap_close(&shard_mmap);
            if (auto_shard_path[0]) unlink(auto_shard_path);
            free(synth_corpus);
            return 1;
        }
        has_stel = 1;
    }

    ScarTitanCudaEngine* eng = nullptr;
    if (scar_titan_cuda_init_from_t0(&cfg, seed_ptr, seed_len, uscar_arg, &eng) != 0 || !eng) {
        fprintf(stderr, "[scar_train] scar_titan_cuda_init_from_t0 failed.\n");
        if (has_stel) scar_mmap_close(&stel_mmap);
        scar_mmap_close(&shard_mmap);
        if (auto_shard_path[0]) unlink(auto_shard_path);
        free(synth_corpus);
        return 1;
    }
    free(synth_corpus);
    synth_corpus = nullptr;

    ScarBusStateO1 bus_state;
    if (scar_titan_cuda_bus_state_init(eng, batch_size, &bus_state) != 0) {
        fprintf(stderr, "[scar_train] scar_titan_cuda_bus_state_init failed.\n");
        scar_titan_cuda_free(eng);
        if (has_stel) scar_mmap_close(&stel_mmap);
        scar_mmap_close(&shard_mmap);
        if (auto_shard_path[0]) unlink(auto_shard_path);
        return 1;
    }
    const size_t init_scache_bytes = bus_state.total_allocated_bytes;

    /* Allocate double-buffered page-locked host DMA buffers (cudaHostAlloc) */
    const size_t bt_bytes = (size_t)batch_size * (size_t)seq_len;
    uint8_t* h_batch[2] = {nullptr, nullptr};
    uint8_t* h_ooc[2]   = {nullptr, nullptr};
    for (int buf_i = 0; buf_i < 2; ++buf_i) {
        if (cudaHostAlloc((void**)&h_batch[buf_i], bt_bytes, cudaHostAllocDefault) != cudaSuccess ||
            cudaHostAlloc((void**)&h_ooc[buf_i],   bt_bytes, cudaHostAllocDefault) != cudaSuccess) {
            fprintf(stderr, "[scar_train] cudaHostAlloc failed.\n");
            for (int k = 0; k < 2; ++k) {
                if (h_batch[k]) cudaFreeHost(h_batch[k]);
                if (h_ooc[k])   cudaFreeHost(h_ooc[k]);
            }
            scar_titan_cuda_bus_state_free(&bus_state);
            scar_titan_cuda_free(eng);
            if (has_stel) scar_mmap_close(&stel_mmap);
            scar_mmap_close(&shard_mmap);
            if (auto_shard_path[0]) unlink(auto_shard_path);
            return 1;
        }
    }

    /* Prefetch batch 0 before entering the Zero-Sync GPU loop */
    if (scar_shard_sample_batch(&shard_mmap, 1ULL, batch_size, seq_len, h_batch[0], h_ooc[0]) != 0) {
        fprintf(stderr, "[scar_train] Initial scar_shard_sample_batch failed.\n");
        for (int k = 0; k < 2; ++k) {
            cudaFreeHost(h_batch[k]);
            cudaFreeHost(h_ooc[k]);
        }
        scar_titan_cuda_bus_state_free(&bus_state);
        scar_titan_cuda_free(eng);
        if (has_stel) scar_mmap_close(&stel_mmap);
        scar_mmap_close(&shard_mmap);
        if (auto_shard_path[0]) unlink(auto_shard_path);
        return 1;
    }

    printf("[scar_train] Config (%s): d=%u M=%u r=%u rs=%u E=%u K=%u vb=%u pt=%u B=%u T=%u steps=%u | SCache O(1)=%zu B\n",
           cfg.lean_mode ? "ScarLean L1..L8" : "Titan Full",
           d_model, cfg.num_cycles, cfg.base_rank, cfg.scar_rank,
           cfg.num_mos_experts, cfg.mos_top_k, cfg.vernier_bits, cfg.enable_proper_time_phase,
           batch_size, seq_len, steps, init_scache_bytes);

    double t_start = scar_wall_seconds();
    float loss_step0 = 0.0f;
    float loss_final = 0.0f;
    int train_rc = 0;

    for (uint32_t step = 0u; step < steps; ++step) {
        if (gear_step >= 0 && step == (uint32_t)gear_step) {
            if (scar_titan_cuda_consolidate_v1_domain(eng, 0.50f) != 0 ||
                scar_titan_cuda_set_plasticity_gear(eng, 8u, 16u) != 0) {
                fprintf(stderr, "[scar_train] Mid-flight V1/gear shift failed at step %u.\n", step);
                train_rc = 1;
                break;
            }
            printf("[scar_train] Step %u: Consolidated V1 Nullspace + Shifted UVV(4,0) -> UVV(8,16)\n", step);
        }

        int cur = (int)(step & 1u);
        int nxt = cur ^ 1;
        uint64_t step1 = (uint64_t)step + 1ULL;
        int do_heal = ((step1 % 16ULL) == 0ULL) ? 1 : 0;

        /* Ensure prior step's async H2D DMA from h_batch[nxt]/h_ooc[nxt] completed BEFORE we overwrite nxt below!
         * Note: waits ONLY on step-1's H2D copy event, preserving 100% overlap with step's H2D + compute kernels! */
        if (step > 0u) {
            int wrc = scar_titan_cuda_wait_h2d_copy(eng);
            if (wrc != 0) {
                fprintf(stderr, "[scar_train] scar_titan_cuda_wait_h2d_copy failed at step %u (rc=%d).\n", step, wrc);
                train_rc = 1;
                break;
            }
        }

        /* Enqueue step asynchronously on GPU with sync_metrics_to_host = 0 (100% Zero-Sync!) */
        float lr_scale = 1.0f;
        if (cosine_lr && steps > 1u) {
            float prog = (float)((double)step / (double)(steps - 1u));
            lr_scale = lr_min_scale + (1.0f - lr_min_scale) * 0.5f * (1.0f + cosf(3.14159265358979323846f * prog));
            lr_scale = fmaxf(0.0f, fminf(1.0f, lr_scale));
        }
        int rc = scar_titan_cuda_train_step_no_grad(
            eng, &bus_state, h_batch[cur], h_ooc[cur],
            batch_size, seq_len, lr_e8 * lr_scale, lr_pole * lr_scale, do_heal, 0
        );
        if (rc != 0) {
            fprintf(stderr, "[scar_train] Train step %u failed (rc=%d).\n", step, rc);
            train_rc = 1;
            break;
        }

        /* Overlap CPU mmap batch prefetch for step + 1 while GPU executes step (h_batch[nxt] DMA is 100% retired)! */
        if (step < steps - 1u) {
            if (scar_shard_sample_batch(&shard_mmap, step1 + 1ULL, batch_size, seq_len, h_batch[nxt], h_ooc[nxt]) != 0) {
                fprintf(stderr, "[scar_train] scar_shard_sample_batch failed at step %llu.\n", (unsigned long long)step1);
                train_rc = 1;
                break;
            }
        }

        /* Materialize telemetry ONLY at explicit CLI log boundaries */
        if (step == 0u || (step1 % (uint64_t)log_every) == 0ULL || step == steps - 1u) {
            ScarTitanStepMetrics m;
            if (scar_titan_cuda_flush_metrics(eng, &m) != 0) {
                fprintf(stderr, "[scar_train] scar_titan_cuda_flush_metrics failed at step %llu.\n", (unsigned long long)step1);
                train_rc = 1;
                break;
            }
            if (step == 0u) loss_step0 = m.loss_total;
            loss_final = m.loss_total;
            ptrdiff_t delta_b = (ptrdiff_t)m.scache_state_bytes - (ptrdiff_t)init_scache_bytes;
            printf("[step %4llu/%u] loss=%.4f (cap=%.4f ref=%.4f p1=%.4f 3d=%.4f) | pulses=%u/%u (S2=%u G0=%u) | E8_flips=%u RRR=%u | SCache_dB=%td VRAM=%.2f MiB\n",
                   (unsigned long long)step1, steps,
                   m.loss_total, m.loss_tsallis_cap, m.loss_reflex, m.loss_p1_contrastive, m.loss_point_flow_3d,
                   m.compacted_pulses, m.total_bytes_in, m.s2_active_pulses, m.g0_bypassed_pulses,
                   m.e8_cell_transitions, m.rrr_online_drains, delta_b,
                   (double)m.vram_allocated_bytes / (1024.0 * 1024.0));
            if (has_stel) {
                float scalars16[16];
                scalars16[0]  = m.loss_total;
                scalars16[1]  = m.loss_tsallis_cap;
                scalars16[2]  = m.loss_reflex;
                scalars16[3]  = m.loss_vacuum_0x00;
                scalars16[4]  = m.loss_in_cone;
                scalars16[5]  = m.loss_p1_contrastive;
                scalars16[6]  = m.loss_point_flow_3d;
                scalars16[7]  = (float)m.total_bytes_in;
                scalars16[8]  = (float)m.compacted_pulses;
                scalars16[9]  = (float)m.s2_active_pulses;
                scalars16[10] = (float)m.g0_bypassed_pulses;
                scalars16[11] = (float)m.e8_cell_transitions;
                scalars16[12] = (float)m.rrr_online_drains;
                scalars16[13] = (float)m.scache_state_bytes;
                scalars16[14] = (float)delta_b;
                scalars16[15] = (float)((double)m.vram_allocated_bytes / (1024.0 * 1024.0));
                if (scar_stel_append_frame(&stel_mmap, step1, scalars16, nullptr, nullptr) != 0) {
                    fprintf(stderr, "[scar_train] Warning: scar_stel_append_frame failed at step %llu.\n", (unsigned long long)step1);
                }
            }
        }
    }

    /* Retire final in-flight H2D DMA before export / cudaFreeHost */
    if (scar_titan_cuda_wait_h2d_copy(eng) != 0) {
        fprintf(stderr, "[scar_train] Final scar_titan_cuda_wait_h2d_copy failed.\n");
        train_rc = 1;
    }

    double elapsed = scar_wall_seconds() - t_start;
    double bytes_per_sec = (elapsed > 1e-9) ? ((double)steps * (double)bt_bytes / elapsed) : 0.0;

    if (train_rc == 0) {
        if (scar_titan_cuda_anneal_and_export_v9(eng, out_path) != 0) {
            fprintf(stderr, "[scar_train] Failed to anneal and export crystal to %s\n", out_path);
            train_rc = 1;
        } else {
            printf("[scar_train] Done in %.3f s (%.1f KB/s) | loss %.4f -> %.4f | Exported 0.0-drift SCARFDv9: %s\n",
                   elapsed, bytes_per_sec / 1024.0, loss_step0, loss_final, out_path);
        }
    } else {
        fprintf(stderr, "[scar_train] Skipping crystal export to %s due to training error.\n", out_path);
    }

    for (int k = 0; k < 2; ++k) {
        cudaFreeHost(h_batch[k]);
        cudaFreeHost(h_ooc[k]);
    }
    scar_titan_cuda_bus_state_free(&bus_state);
    scar_titan_cuda_free(eng);
    if (has_stel) scar_mmap_close(&stel_mmap);
    scar_mmap_close(&shard_mmap);
    if (auto_shard_path[0]) unlink(auto_shard_path);
    return train_rc;
}
