/*
 * native/src/cuda/scar_train_main.cu
 *
 * Sovereign Zero-PyTorch / Zero-Python Unpruned Titan CUDA Training CLI (scar_train):
 *   - Double-buffered pinned DMA (cudaHostAlloc) over mmap .scarshard UTF-8 byte streams
 *   - 100% Zero-Sync hot training loop (sync_metrics_to_host == 0 inside loop!)
 *   - Elastic mid-flight UVV(4, 0) -> UVV(8, 16) gear switch + V1 nullspace consolidation
 *   - 0.0-drift ATLS crystal annealing & SCARFDv9 export (scar_titan_cuda_anneal_and_export_v9)
 */

#if !defined(_XOPEN_SOURCE) || _XOPEN_SOURCE < 700
#undef _XOPEN_SOURCE
#define _XOPEN_SOURCE 700
#endif

#include <cuda_runtime.h>
#include <ctype.h>
#include <errno.h>
#include <float.h>
#include <inttypes.h>
#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#include "scar_api.h"
#include "scar_cli_args.h"
#include "scar_codec_internal.h"
#include "scar_model_layout.h"
#include "scar_operator_core.h"

#ifndef PATH_MAX
#define PATH_MAX 4096
#endif

static int run_val_shard_eval(
    const char* out_path,
    const char* uscar_arg,
    const ScarMmapView* val_mv,
    const ScarMmapView* shard_mmap,
    uint32_t batch_size,
    uint32_t seq_len,
    uint32_t eval_windows,
    const char* prefix
) {
    ScarCanonicalEvalConfig ecfg;
    scar_canonical_eval_default_config(&ecfg);
    ecfg.backend     = SCAR_EVAL_BACKEND_CUDA;
    ecfg.batch_size  = (batch_size < 4u) ? batch_size : 4u;
    ecfg.seq_len     = (seq_len < 512u) ? seq_len : 512u;
    ecfg.num_windows = eval_windows;
    ScarCanonicalEvalReport erep;
    if (scar_titan_cuda_evaluate_canonical(out_path, uscar_arg, val_mv, shard_mmap, &ecfg, &erep) != 0 ||
        erep.scache_delta_bytes != 0u) {
        fprintf(stderr, "[scar_train] Canonical CUDA evaluation failed on '%s'\n", out_path);
        return -1;
    }
    scar_canonical_eval_print_summary(prefix, &erep);
    return 0;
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

static void scar_print_usage(const char* prog) {
    printf("Usage: %s [options]\n", prog);
    printf("  --auto-grow|--promote-titan  Linked Phase 1 (Scar Lean L8) -> Phase 2 (Titan UVV(8,16) + 7-Axis Growth + ATLS)\n");
    printf("  --lean                    Use 8-Stage Sovereign Scar Lean (L1..L8, vernier_bits=0, 0.0-drift export)\n");
    printf("  --proper-time <0|1>       Optional planar SO(2) proper-time phase (default: 0 per D1 ablation)\n");
    printf("  --enable-3d <0|1> | --3d  Optional PointScarFlow 3D head (0 = omit 3D, 1 = enable 3D)\n");
    printf("  --enable-p1 <0|1>         Optional P1 contrastive pull-push regularization (0 = off, 1 = on; default: 1 Titan / 0 Lean)\n");
    printf("  --d-model <uint>          Model dimension (multiple of 64, default: 128; 256 in --auto-grow)\n");
    printf("  --d-key <uint>            SCache associative key width (multiple of 64, default: model default)\n");
    printf("  --scache-mh               Enable Multi-Head Block-Diagonal SCache WY (H=d_bus/64 x 64, log-spaced tau in [4..8192])\n");
    printf("  --num-mem-stages <uint>   Total interleaved SCache stages L_mem in [1..M] (requires --scache-mh for > 1, default: 1)\n");
    printf("  --ring-len <uint>         SCache SlidingRing slot count ([0..32767], default: 16)\n");
    printf("  --biorth-slots <uint>     SCache BiorthogonalDualWheel slot count ([0..65535], default: 16)\n");
    printf("  --biorth-buckets <uint>   SCache BiorthogonalDualWheel bucket count ([1..64], slots/buckets<=64, default: 4)\n");
    printf("  --uscar-buckets <uint>    Initial .uscar v2 bucket count when auto-creating ([1..256], default: 16)\n");
    printf("  --uscar-leaf-cap <uint>   Initial .uscar v2 cartridges per bucket ([1..64], default: 16)\n");
    printf("  --cycles <uint>           Symplectic macro-cycles M (default: config default)\n");
    printf("  --base-rank <uint>        Unrestricted Cayley generator rank r_b (default: config default)\n");
    printf("  --scar-rank <uint>        2-bit ternary scar rank r_s ([1..65535], default: config default)\n");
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
    printf("  --warmup-steps <uint>     Linear deterministic LR warmup steps (from lr-min-scale to 1.0, default: 0)\n");
    printf("  --f2-theta <float>        Override F2 reflex pulse coalescing threshold in [0.0, 1.0] (T=0 default: 0.0 = strict causal byte pulses)\n");
    printf("  --f2-max-patch <uint>     Override F2 max UTF-8 bytes per compacted pulse in [1..64] (T=0 default: 1 = strict causal)\n");
    printf("  --s1-g0-theta <float>     Override Gate G0 bypass surprise threshold in [0.0, 2.0] (must be <= s2-theta)\n");
    printf("  --s2-theta <float>        Override Gate S2 full-depth surprise threshold in [0.0, 2.0]\n");
    printf("  --gate-warmup-steps <u>   Keep G0/S2 gates at (0.0, 0.0) for the first N steps before engaging target thresholds (default: 0)\n");
    printf("  --log-every <uint>        Explicit telemetry flush interval (default: 10)\n");
    printf("  --gear-switch-step <int>  Step to shift UVV(4,0) -> UVV(8,16) + V1 (default: 25, -1 in --lean)\n");
    printf("  --atls-every <uint>       Periodic ATLS + projector calibration interval in steps (0 = off, default: 64)\n");
    printf("  --export-best-every <u>   Minimum step cadence between best-crystal exports (default: 1)\n");
    printf("  --contiguous-stream       Stream contiguous per-lane slices from .scarshard (default: ON)\n");
    printf("  --random-frontier         Use legacy random frontier batch sampling instead of contiguous streaming\n");
    printf("  --wake-mos                Lower stale high-kappa MoS gates to dimension-scaled kappa on --resume\n");
    printf("  --mos-dual-cone           Enable opt-in Wave 6A Dual-Cone Antithetic FWHT MoS routing (SCAR_SFIELD_FLAG_MOS_DUAL_CONE)\n");
    printf("  --rebasin-every <uint>    Periodic Sinkhorn-Knopp MoS re-basin interval in steps (0 = off, default: 0)\n");
    printf("  --resume <path>           Resume plastic training from an existing .sfield.scar v9 crystal\n");
    printf("  --shard <path>            Input .scarshard path (default: auto-synthesized UTF-8 shard)\n");
    printf("  --frontier-scouts <uint>  Algebraic Tsallis-1.5 Frontier Scout candidates K in [1..16] (default: 2)\n");
    printf("  --val-shard <path>        Optional validation .scarshard for post-export canonical evaluation (AGENTS.md §4.3)\n");
    printf("  --eval-windows <uint>     Multi-window O(1) SCache streaming windows for --val-shard eval (default: 4)\n");
    printf("  --fast-1slice <0|1>       Opt-in 1-slice FP16+2^E Tensor Core training (auto-fallback to 2-slice Dekker; default: 0)\n");
    printf("  --grad-accum <uint>       Opt-in Zero-Shadow Block-64 FP16+2^E micro-batch gradient accumulation K in [1..%u] (default: 1)\n", SCAR_CUDA_GRAD_ACCUM_MAX);
    printf("  --chunk-pulses <uint>     Pulse-chunk cap for Stages 4 & 7 (0 = VRAM-adaptive 1K..16K, default: 0)\n");
    printf("  --cuda-graphs <0|1>       Opt-in CUDA Graph capture/replay with ScarStepControlBlock (default: 0)\n");
    printf("  --uscar <path>            Optional .uscar v2 mmap path for online RRR cartridges\n");
    printf("  --stel <path>             Optional .stel (SCARTEL1) binary ring telemetry mmap path\n");
    printf("  --out <path>              Output final .sfield.scar v9 path (default: <tmpdir>/scar_titan_trained.sfield.scar, tmpdir = $SCAR_TEST_TMPDIR | /tmp | $TMPDIR)\n");
    printf("  --out-best <path>         Output best-loss .sfield.scar v9 path (default: auto-derived <out_stem>.best.sfield.scar)\n");
}

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IOLBF, 0);
    setvbuf(stderr, nullptr, _IONBF, 0);
    int      auto_grow       = 0;
    int      use_lean        = 0;
    int      has_pt_ovr      = 0;
    uint32_t proper_time_ovr = 0u;
    int      has_3d_ovr      = 0;
    uint32_t enable_3d_ovr   = 0u;
    int      has_p1_ovr      = 0;
    uint32_t enable_p1_ovr   = 0u;
    int      has_d_ovr       = 0;
    uint32_t d_model         = 128u;
    int      has_dk_ovr      = 0;
    uint32_t d_key_ovr       = 0u;
    int      has_scache_mh_ovr = 0;
    uint32_t scache_mh_ovr   = 0u;
    int      has_mem_stages_ovr = 0;
    uint32_t num_mem_stages_ovr = 1u;
    uint32_t gate_warmup_steps = 0u;
    int      has_rl_ovr      = 0;
    uint32_t ring_len_ovr    = 0u;
    int      has_bs_ovr      = 0;
    uint32_t biorth_slots_ovr = 0u;
    int      has_bb_ovr      = 0;
    uint32_t biorth_bkts_ovr = 4u;
    int      has_ubkt_ovr    = 0;
    uint32_t uscar_bkts_ovr  = 16u;
    int      has_ucap_ovr    = 0;
    uint32_t uscar_cap_ovr   = 16u;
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
    int      has_mos_dc_ovr  = 0;
    uint32_t mos_dc_ovr      = 0u;
    int      has_grow_ovr    = 0;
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
    uint32_t warmup_steps    = 0u;
    int      has_f2_th_ovr   = 0;
    float    f2_th_ovr       = 0.0f;
    int      has_f2_mp_ovr   = 0;
    uint32_t f2_mp_ovr       = 1u;
    int      has_s1_th_ovr   = 0;
    float    s1_th_ovr       = 0.0f;
    int      has_s2_th_ovr   = 0;
    float    s2_th_ovr       = 0.0f;
    int      has_log_ovr     = 0;
    uint32_t log_every       = 10u;
    int      has_gear_ovr    = 0;
    int      gear_step       = 25;
    int      has_atls_ovr    = 0;
    uint32_t atls_every      = 64u;
    int      has_exp_best_ovr = 0;
    uint32_t export_best_every = 1u;
    int      has_stream_ovr  = 0;
    int      contiguous_stream = 1;
    int      wake_mos        = 0;
    uint32_t rebasin_every   = 0u;
    int      has_fast_1slice_ovr = 0;
    uint32_t fast_1slice_ovr = 0u;
    int      has_grad_accum_ovr = 0;
    uint32_t grad_accum      = 1u;
    int      has_chunk_pulses_ovr = 0;
    uint32_t chunk_pulses_ovr = 0u;
    int      has_cuda_graphs_ovr = 0;
    uint32_t cuda_graphs_ovr = 0u;
    const char* resume_arg   = nullptr;
    const char* shard_arg    = nullptr;
    int         has_fs_ovr   = 0;
    uint32_t    frontier_scouts = 2u;
    const char* val_shard_arg = nullptr;
    uint32_t    eval_windows  = 4u;
    const char* uscar_arg    = nullptr;
    const char* stel_arg     = nullptr;
    const char* out_best_arg = nullptr;
    char        default_out_path[512];
    if (scar_make_tmp_path(default_out_path, sizeof(default_out_path), "scar_titan_trained.sfield.scar") != 0) {
        snprintf(default_out_path, sizeof(default_out_path), "scar_titan_trained.sfield.scar");
    }
    const char* out_path     = default_out_path;

    auto parse_f32_nonneg = [](const char* flag, const char* s, float* out_v) -> bool {
        return scar_cli_parse_f32_nonneg("[scar_train]", flag, s, out_v) == 0;
    };
    auto parse_u32_bounded = [](const char* flag, const char* s, uint32_t min_v, uint32_t max_v, uint32_t* out_v) -> bool {
        return scar_cli_parse_u32_bounded("[scar_train]", flag, s, min_v, max_v, out_v) == 0;
    };
    auto parse_i32_bounded = [](const char* flag, const char* s, int min_v, int max_v, int* out_v) -> bool {
        return scar_cli_parse_i32_bounded("[scar_train]", flag, s, min_v, max_v, out_v) == 0;
    };

    for (int i = 1; i < argc; ++i) {
        if (scar_cli_is_help_arg(argv[i])) {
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
        } else if (strcmp(argv[i], "--enable-p1") == 0 && i + 1 < argc) {
            uint32_t p1v = 0u;
            if (!parse_u32_bounded("--enable-p1", argv[++i], 0u, 1u, &p1v)) return 1;
            enable_p1_ovr = p1v;
            has_p1_ovr = 1;
        } else if (strcmp(argv[i], "--d-model") == 0 && i + 1 < argc) {
            if (scar_cli_parse_u32_mult64("[scar_train]", "--d-model", argv[++i], 0, &d_model) != 0) return 1;
            has_d_ovr = 1;
        } else if (strcmp(argv[i], "--d-key") == 0 && i + 1 < argc) {
            if (scar_cli_parse_u32_mult64("[scar_train]", "--d-key", argv[++i], 0, &d_key_ovr) != 0) return 1;
            has_dk_ovr = 1;
        } else if (strcmp(argv[i], "--scache-mh") == 0) {
            scache_mh_ovr = 1u;
            has_scache_mh_ovr = 1;
        } else if (strcmp(argv[i], "--num-mem-stages") == 0 && i + 1 < argc) {
            if (!parse_u32_bounded("--num-mem-stages", argv[++i], 1u, SCAR_MAX_MACRO_CYCLES, &num_mem_stages_ovr)) return 1;
            has_mem_stages_ovr = 1;
        } else if (strcmp(argv[i], "--ring-len") == 0 && i + 1 < argc) {
            if (!parse_u32_bounded("--ring-len", argv[++i], 0u, SCAR_SFIELD_MAX_RING_LEN, &ring_len_ovr)) return 1;
            has_rl_ovr = 1;
        } else if (strcmp(argv[i], "--biorth-slots") == 0 && i + 1 < argc) {
            if (!parse_u32_bounded("--biorth-slots", argv[++i], 0u, SCAR_SFIELD_MAX_BIORTH_SLOTS, &biorth_slots_ovr)) return 1;
            has_bs_ovr = 1;
        } else if (strcmp(argv[i], "--biorth-buckets") == 0 && i + 1 < argc) {
            if (!parse_u32_bounded("--biorth-buckets", argv[++i], 1u, SCAR_BIORTH_MAX_BUCKETS, &biorth_bkts_ovr)) return 1;
            has_bb_ovr = 1;
        } else if (strcmp(argv[i], "--uscar-buckets") == 0 && i + 1 < argc) {
            if (!parse_u32_bounded("--uscar-buckets", argv[++i], 1u, 256u, &uscar_bkts_ovr)) return 1;
            has_ubkt_ovr = 1;
        } else if (strcmp(argv[i], "--uscar-leaf-cap") == 0 && i + 1 < argc) {
            if (!parse_u32_bounded("--uscar-leaf-cap", argv[++i], 1u, 64u, &uscar_cap_ovr)) return 1;
            has_ucap_ovr = 1;
        } else if (strcmp(argv[i], "--cycles") == 0 && i + 1 < argc) {
            if (!parse_u32_bounded("--cycles", argv[++i], 1u, SCAR_MAX_MACRO_CYCLES, &cycles_ovr)) return 1;
            has_cycles_ovr = 1;
        } else if (strcmp(argv[i], "--base-rank") == 0 && i + 1 < argc) {
            if (!parse_u32_bounded("--base-rank", argv[++i], 1u, 65535u, &base_rank_ovr)) return 1;
            has_brank_ovr = 1;
        } else if (strcmp(argv[i], "--scar-rank") == 0 && i + 1 < argc) {
            if (!parse_u32_bounded("--scar-rank", argv[++i], 1u, 65535u, &scar_rank_ovr)) return 1;
            has_srank_ovr = 1;
        } else if (strcmp(argv[i], "--mos-rank") == 0 && i + 1 < argc) {
            if (!parse_u32_bounded("--mos-rank", argv[++i], 0u, 65535u, &mos_rank_ovr)) return 1;
            has_mrank_ovr = 1;
        } else if (strcmp(argv[i], "--mos-experts") == 0 && i + 1 < argc) {
            if (!parse_u32_bounded("--mos-experts", argv[++i], 0u, SCAR_MAX_MOS_EXPERTS, &mos_exp_ovr)) return 1;
            has_mos_exp_ovr = 1;
        } else if (strcmp(argv[i], "--mos-topk") == 0 && i + 1 < argc) {
            if (!parse_u32_bounded("--mos-topk", argv[++i], 0u, SCAR_MOS_MAX_TOPK, &mos_topk_ovr)) return 1;
            has_mos_tk_ovr = 1;
        } else if (strcmp(argv[i], "--mos-dual-cone") == 0) {
            mos_dc_ovr = 1u;
            has_mos_dc_ovr = 1;
        } else if (strcmp(argv[i], "--grow-d-world") == 0 && i + 1 < argc) {
            if (scar_cli_parse_u32_mult64("[scar_train]", "--grow-d-world", argv[++i], 0, &grow_d_world) != 0) return 1;
            has_grow_ovr = 1;
        } else if (strcmp(argv[i], "--grow-cycles") == 0 && i + 1 < argc) {
            if (!parse_u32_bounded("--grow-cycles", argv[++i], 1u, SCAR_MAX_MACRO_CYCLES, &grow_cycles)) return 1;
            has_grow_ovr = 1;
        } else if (strcmp(argv[i], "--grow-experts") == 0 && i + 1 < argc) {
            if (!parse_u32_bounded("--grow-experts", argv[++i], 0u, SCAR_MAX_MOS_EXPERTS, &grow_experts)) return 1;
            has_grow_ovr = 1;
        } else if (strcmp(argv[i], "--grow-topk") == 0 && i + 1 < argc) {
            if (!parse_u32_bounded("--grow-topk", argv[++i], 1u, SCAR_MOS_MAX_TOPK, &grow_topk)) return 1;
            has_grow_ovr = 1;
        } else if (strcmp(argv[i], "--min-lean-steps") == 0 && i + 1 < argc) {
            if (!parse_u32_bounded("--min-lean-steps", argv[++i], 1u, (uint32_t)INT32_MAX, &min_lean_steps)) return 1;
            has_grow_ovr = 1;
        } else if (strcmp(argv[i], "--max-lean-steps") == 0 && i + 1 < argc) {
            if (!parse_u32_bounded("--max-lean-steps", argv[++i], 1u, (uint32_t)INT32_MAX, &max_lean_steps)) return 1;
            has_grow_ovr = 1;
        } else if (strcmp(argv[i], "--voronoi-thresh") == 0 && i + 1 < argc) {
            if (!parse_f32_nonneg("--voronoi-thresh", argv[++i], &voronoi_thresh)) return 1;
            has_vor_ovr = 1;
            has_grow_ovr = 1;
        } else if (strcmp(argv[i], "--plateau-tol") == 0 && i + 1 < argc) {
            if (!parse_f32_nonneg("--plateau-tol", argv[++i], &plateau_tol)) return 1;
            has_plat_ovr = 1;
            has_grow_ovr = 1;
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
            if (scar_cli_parse_f32_bounded("[scar_train]", "--lr-min-scale", argv[++i], 0.0f, 1.0f, &lr_min_scale) != 0) {
                return 1;
            }
            cosine_lr = 1;
        } else if (strcmp(argv[i], "--warmup-steps") == 0 && i + 1 < argc) {
            if (!parse_u32_bounded("--warmup-steps", argv[++i], 0u, (uint32_t)INT32_MAX, &warmup_steps)) return 1;
        } else if (strcmp(argv[i], "--f2-theta") == 0 && i + 1 < argc) {
            if (scar_cli_parse_f32_bounded("[scar_train]", "--f2-theta", argv[++i], 0.0f, SCAR_EXEC_F2_THETA_MAX_F32, &f2_th_ovr) != 0) {
                return 1;
            }
            has_f2_th_ovr = 1;
        } else if (strcmp(argv[i], "--f2-max-patch") == 0 && i + 1 < argc) {
            if (!parse_u32_bounded("--f2-max-patch", argv[++i], SCAR_EXEC_F2_PATCH_BYTES_MIN, SCAR_EXEC_F2_PATCH_BYTES_MAX, &f2_mp_ovr)) return 1;
            has_f2_mp_ovr = 1;
        } else if (strcmp(argv[i], "--s1-g0-theta") == 0 && i + 1 < argc) {
            if (scar_cli_parse_f32_bounded("[scar_train]", "--s1-g0-theta", argv[++i], 0.0f, SCAR_EXEC_GATE_THETA_MAX_F32, &s1_th_ovr) != 0) {
                return 1;
            }
            has_s1_th_ovr = 1;
        } else if (strcmp(argv[i], "--s2-theta") == 0 && i + 1 < argc) {
            if (scar_cli_parse_f32_bounded("[scar_train]", "--s2-theta", argv[++i], 0.0f, SCAR_EXEC_GATE_THETA_MAX_F32, &s2_th_ovr) != 0) {
                return 1;
            }
            has_s2_th_ovr = 1;
        } else if (strcmp(argv[i], "--gate-warmup-steps") == 0 && i + 1 < argc) {
            if (!parse_u32_bounded("--gate-warmup-steps", argv[++i], 0u, (uint32_t)INT32_MAX, &gate_warmup_steps)) return 1;
        } else if (strcmp(argv[i], "--log-every") == 0 && i + 1 < argc) {
            if (!parse_u32_bounded("--log-every", argv[++i], 1u, UINT32_MAX, &log_every)) return 1;
            has_log_ovr = 1;
        } else if (strcmp(argv[i], "--gear-switch-step") == 0 && i + 1 < argc) {
            if (!parse_i32_bounded("--gear-switch-step", argv[++i], -1, INT_MAX, &gear_step)) return 1;
            has_gear_ovr = 1;
        } else if (strcmp(argv[i], "--atls-every") == 0 && i + 1 < argc) {
            if (!parse_u32_bounded("--atls-every", argv[++i], 0u, (uint32_t)INT32_MAX, &atls_every)) return 1;
            has_atls_ovr = 1;
        } else if (strcmp(argv[i], "--export-best-every") == 0 && i + 1 < argc) {
            if (!parse_u32_bounded("--export-best-every", argv[++i], 1u, (uint32_t)INT32_MAX, &export_best_every)) return 1;
            has_exp_best_ovr = 1;
        } else if (strcmp(argv[i], "--contiguous-stream") == 0) {
            contiguous_stream = 1;
            has_stream_ovr = 1;
        } else if (strcmp(argv[i], "--random-frontier") == 0) {
            contiguous_stream = 0;
            has_stream_ovr = 1;
        } else if (strcmp(argv[i], "--wake-mos") == 0) {
            wake_mos = 1;
        } else if (strcmp(argv[i], "--rebasin-every") == 0 && i + 1 < argc) {
            if (!parse_u32_bounded("--rebasin-every", argv[++i], 0u, (uint32_t)INT32_MAX, &rebasin_every)) return 1;
        } else if (strcmp(argv[i], "--fast-1slice") == 0 && i + 1 < argc) {
            if (!parse_u32_bounded("--fast-1slice", argv[++i], 0u, 1u, &fast_1slice_ovr)) return 1;
            has_fast_1slice_ovr = 1;
        } else if (strcmp(argv[i], "--grad-accum") == 0 && i + 1 < argc) {
            if (!parse_u32_bounded("--grad-accum", argv[++i], 1u, SCAR_CUDA_GRAD_ACCUM_MAX, &grad_accum)) return 1;
            has_grad_accum_ovr = 1;
        } else if (strcmp(argv[i], "--chunk-pulses") == 0 && i + 1 < argc) {
            if (!parse_u32_bounded("--chunk-pulses", argv[++i], 0u, (uint32_t)INT32_MAX, &chunk_pulses_ovr)) return 1;
            has_chunk_pulses_ovr = 1;
        } else if (strcmp(argv[i], "--cuda-graphs") == 0 && i + 1 < argc) {
            if (!parse_u32_bounded("--cuda-graphs", argv[++i], 0u, 1u, &cuda_graphs_ovr)) return 1;
            has_cuda_graphs_ovr = 1;
        } else if (strcmp(argv[i], "--resume") == 0) {
            if (scar_cli_parse_path_arg("[scar_train]", "--resume", argc, argv, &i, &resume_arg) != 0) return 1;
        } else if (strcmp(argv[i], "--shard") == 0) {
            if (scar_cli_parse_path_arg("[scar_train]", "--shard", argc, argv, &i, &shard_arg) != 0) return 1;
        } else if (strcmp(argv[i], "--frontier-scouts") == 0 && i + 1 < argc) {
            if (!parse_u32_bounded("--frontier-scouts", argv[++i], 1u, 16u, &frontier_scouts)) return 1;
            has_fs_ovr = 1;
        } else if (strcmp(argv[i], "--val-shard") == 0) {
            if (scar_cli_parse_path_arg("[scar_train]", "--val-shard", argc, argv, &i, &val_shard_arg) != 0) return 1;
        } else if (strcmp(argv[i], "--eval-windows") == 0 && i + 1 < argc) {
            if (!parse_u32_bounded("--eval-windows", argv[++i], 1u, 1024u, &eval_windows)) return 1;
        } else if (strcmp(argv[i], "--uscar") == 0) {
            if (scar_cli_parse_path_arg("[scar_train]", "--uscar", argc, argv, &i, &uscar_arg) != 0) return 1;
        } else if (strcmp(argv[i], "--stel") == 0) {
            if (scar_cli_parse_path_arg("[scar_train]", "--stel", argc, argv, &i, &stel_arg) != 0) return 1;
        } else if (strcmp(argv[i], "--out") == 0) {
            if (scar_cli_parse_path_arg("[scar_train]", "--out", argc, argv, &i, &out_path) != 0) return 1;
        } else if (strcmp(argv[i], "--out-best") == 0) {
            if (scar_cli_parse_path_arg("[scar_train]", "--out-best", argc, argv, &i, &out_best_arg) != 0) return 1;
        } else {
            fprintf(stderr, "[scar_train] Unknown or incomplete argument: %s\n", argv[i]);
            scar_print_usage(argv[0]);
            return 1;
        }
    }

    if ((auto_grow || has_grow_ovr) && resume_arg != nullptr) {
        fprintf(stderr, "[scar_train] '--resume' cannot be combined with '--auto-grow' or auto-grow flags.\n");
        return 1;
    }
    if ((auto_grow || has_grow_ovr) &&
        (warmup_steps > 0u || gate_warmup_steps > 0u || has_scache_mh_ovr || has_mem_stages_ovr ||
         has_f2_th_ovr || has_f2_mp_ovr || has_s1_th_ovr || has_s2_th_ovr ||
         has_atls_ovr || has_exp_best_ovr || has_stream_ovr || wake_mos || has_fast_1slice_ovr || has_grad_accum_ovr ||
         has_chunk_pulses_ovr || has_cuda_graphs_ovr ||
         has_dk_ovr || has_rl_ovr || has_bs_ovr || has_bb_ovr || has_ubkt_ovr || has_ucap_ovr)) {
        fprintf(stderr, "[scar_train] '--warmup-steps', '--gate-warmup-steps', '--scache-mh'/'--num-mem-stages', '--f2-*'/'--s1-g0-theta'/'--s2-theta', '--d-key'/'--ring-len'/'--biorth-*'/'--uscar-*', '--atls-every', '--export-best-every', '--contiguous-stream'/'--random-frontier', '--wake-mos', '--fast-1slice', '--grad-accum', '--chunk-pulses', and '--cuda-graphs' are supported in direct/resume training (not '--auto-grow').\n");
        return 1;
    }
    if (use_lean && (has_scache_mh_ovr || (has_mem_stages_ovr && num_mem_stages_ovr > 1u))) {
        fprintf(stderr, "[scar_train] '--scache-mh' / '--num-mem-stages > 1' cannot be combined with '--lean'.\n");
        return 1;
    }
    if (resume_arg == nullptr && has_mem_stages_ovr && num_mem_stages_ovr > 1u && !has_scache_mh_ovr) {
        fprintf(stderr, "[scar_train] '--num-mem-stages > 1' requires '--scache-mh'.\n");
        return 1;
    }
    if ((has_ubkt_ovr || has_ucap_ovr) && uscar_arg == nullptr) {
        fprintf(stderr, "[scar_train] '--uscar-buckets' / '--uscar-leaf-cap' require '--uscar <path>'.\n");
        return 1;
    }
    if (auto_grow) {
        if (!has_d_ovr)     d_model    = 256u;
        if (!has_steps_ovr) steps      = 200u;
        if (!has_batch_ovr) batch_size = 32u;
        if (!has_seq_ovr)   seq_len    = 2048u;
    }

    if (strlen(out_path) >= 512u) {
        fprintf(stderr, "[scar_train] '--out' path exceeds 511-byte limit.\n");
        return 1;
    }
    char derived_best_path[512];
    derived_best_path[0] = '\0';
    const char* best_path = out_best_arg;
    if (best_path == nullptr) {
        if (scar_cli_derive_best_sfield_path(out_path, derived_best_path, sizeof(derived_best_path)) != 0) {
            fprintf(stderr, "[scar_train] Failed to derive --out-best path from '%s'.\n", out_path);
            return 1;
        }
        best_path = derived_best_path;
    } else if (strlen(best_path) >= 512u) {
        fprintf(stderr, "[scar_train] '--out-best' path exceeds 511-byte limit.\n");
        return 1;
    }
    if (scar_paths_may_alias(out_path, best_path)) {
        fprintf(stderr, "[scar_train] '--out' and '--out-best' must be distinct paths (got '%s' and '%s').\n", out_path, best_path);
        return 1;
    }
    char ag_derived_best_path[512];
    ag_derived_best_path[0] = '\0';
    if (auto_grow && out_best_arg != nullptr) {
        if (scar_cli_derive_best_sfield_path(out_path, ag_derived_best_path, sizeof(ag_derived_best_path)) != 0 ||
            scar_paths_may_alias(out_path, ag_derived_best_path)) {
            fprintf(stderr, "[scar_train] Failed to derive distinct auto-grow best path from '%s'.\n", out_path);
            return 1;
        }
    }
    char best_uscar_path[512];
    best_uscar_path[0] = '\0';
    if (uscar_arg != nullptr) {
        if (strlen(uscar_arg) >= 512u ||
            scar_cli_derive_best_uscar_path(uscar_arg, best_uscar_path, sizeof(best_uscar_path)) != 0 ||
            scar_paths_may_alias(uscar_arg, best_uscar_path)) {
            fprintf(stderr, "[scar_train] Failed to derive distinct .best.uscar path from '%s'.\n", uscar_arg);
            return 1;
        }
    }

    /* Fail-closed anti-aliasing across ALL outputs and ALL inputs (incl. symlinks, relative paths & hardlinks) */
    {
        const char* out_names[4] = {"--out", "--out-best", ".best.uscar", "--stel"};
        const char* out_paths[4] = {
            out_path,
            best_path,
            best_uscar_path[0] ? best_uscar_path : nullptr,
            stel_arg
        };
        const char* in_names[4]  = {"--shard", "--val-shard", "--resume", "--uscar"};
        const char* in_paths[4]  = {shard_arg, val_shard_arg, resume_arg, uscar_arg};
        if (scar_cli_check_path_aliasing("[scar_train]", out_names, out_paths, 4u, in_names, in_paths, 4u) != 0) {
            return 1;
        }
        /* --uscar is an in-place RW store and must not alias any read-only input either */
        if (uscar_arg != nullptr) {
            for (int j = 0; j < 3; ++j) {
                if (!in_paths[j]) continue;
                if (scar_paths_may_alias(uscar_arg, in_paths[j])) {
                    fprintf(stderr, "[scar_train] In-place RW '--uscar' ('%s') must not alias %s ('%s').\n",
                            uscar_arg, in_names[j], in_paths[j]);
                    return 1;
                }
            }
        }
        /* In --auto-grow with explicit --out-best, auto_grow also writes ag_derived_best_path */
        if (ag_derived_best_path[0] != '\0') {
            for (int i = 0; i < 4; ++i) {
                if (i == 1 || !out_paths[i]) continue; /* May match --out-best (self-copy skipped below) */
                if (scar_paths_may_alias(ag_derived_best_path, out_paths[i])) {
                    fprintf(stderr, "[scar_train] Auto-grow derived best path ('%s') aliases %s ('%s').\n",
                            ag_derived_best_path, out_names[i], out_paths[i]);
                    return 1;
                }
            }
            for (int j = 0; j < 4; ++j) {
                if (!in_paths[j]) continue;
                if (scar_paths_may_alias(ag_derived_best_path, in_paths[j])) {
                    fprintf(stderr, "[scar_train] Auto-grow derived best path ('%s') aliases %s ('%s').\n",
                            ag_derived_best_path, in_names[j], in_paths[j]);
                    return 1;
                }
            }
        }
    }

    if (has_vb_ovr && vernier_ovr != 0u && vernier_ovr != 4u && vernier_ovr != 8u) {
        fprintf(stderr, "[scar_train] Invalid --vernier-bits=%u (must be 0, 4, or 8).\n", vernier_ovr);
        return 1;
    }
    if (use_lean && !has_gear_ovr) {
        gear_step = -1; /* Keep L8 pure crystal vernier_bits=0 throughout training for 0.0-drift export! */
    }

    if (d_model < 64u || d_model > SCAR_MAX_DIM_ALIGN64 || (d_model & 63u) != 0u ||
        (grow_d_world != 0u && (grow_d_world < 64u || grow_d_world > SCAR_MAX_DIM_ALIGN64 || (grow_d_world & 63u) != 0u)) ||
        batch_size == 0u || seq_len < 16u || seq_len > 1073741820u || steps == 0u ||
        (uint64_t)batch_size * (uint64_t)seq_len > (uint64_t)INT32_MAX) {
        fprintf(stderr, "[scar_train] Invalid dimensions: d_model=%u (must be 64*k <= %u), B=%u, T=%u, steps=%u\n",
                d_model, SCAR_MAX_DIM_ALIGN64, batch_size, seq_len, steps);
        return 1;
    }
    if (auto_grow && steps < 2u) {
        fprintf(stderr, "[scar_train] Error: --auto-grow requires --steps >= 2 (got %u)\n", steps);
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
        if (scar_fmt_tmp_path(auto_shard_path, sizeof(auto_shard_path),
                              "scar_train_auto_%d.scarshard", (int)getpid()) != 0 ||
            scar_shard_pack_utf8(auto_shard_path, synth_corpus, synth_len, seq_len * 2u) != 0) {
            fprintf(stderr, "[scar_train] Failed to pack temporary .scarshard.\n");
            free(synth_corpus);
            return 1;
        }
        use_shard_path = auto_shard_path;
    }

    ScarMmapView shard_mmap;
    memset(&shard_mmap, 0, sizeof(shard_mmap));
    shard_mmap.fd = -1;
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

    /* Fail-fast upfront validation of optional --val-shard BEFORE GPU training begins */
    ScarMmapView val_mv;
    memset(&val_mv, 0, sizeof(val_mv));
    val_mv.fd = -1;
    int has_val_shard = 0;
    if (val_shard_arg != nullptr) {
        if (scar_mmap_open(val_shard_arg, 0, &val_mv) != 0 || scar_shard_verify_mmap(&val_mv) != 0) {
            fprintf(stderr, "[scar_train] Invalid or corrupted --val-shard '%s'\n", val_shard_arg);
            scar_mmap_close(&val_mv);
            scar_mmap_close(&shard_mmap);
            if (auto_shard_path[0]) unlink(auto_shard_path);
            free(synth_corpus);
            return 1;
        }
        has_val_shard = 1;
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
        if (has_mos_dc_ovr)                       ag.enable_mos_dual_cone = mos_dc_ovr;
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
        if (has_log_ovr) {
            ag.check_every = log_every;
        } else if (ag.check_every < log_every) {
            ag.check_every = log_every;
        }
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
        if (has_fs_ovr) ag.frontier_scouts = frontier_scouts;
        if (has_p1_ovr) ag.enable_p1_mode  = enable_p1_ovr ? 2u : 1u;

        const uint32_t max_cyc_stel = (ag.target_cycles > 0u) ? ag.target_cycles : ((ag.lean_cycles >= 3u) ? (ag.lean_cycles + 2u) : 4u);
        const uint32_t max_exp_stel = (ag.target_mos_experts > 0u) ? ag.target_mos_experts : (ag.lean_experts * 4u);
        ScarMmapView ag_stel;
        memset(&ag_stel, 0, sizeof(ag_stel));
        ag_stel.fd = -1;
        int ag_has_stel = 0;
        if (stel_arg != nullptr) {
            if (scar_stel_create_file(stel_arg, 512u, 3u + 4u * max_cyc_stel, max_exp_stel) != 0 ||
                scar_mmap_open(stel_arg, 1, &ag_stel) != 0) {
                fprintf(stderr, "[scar_train] Failed to create/mmap .stel file: %s\n", stel_arg);
                if (has_val_shard) scar_mmap_close(&val_mv);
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

        double t_ag0 = scar_monotonic_seconds();
        ScarAutoGrowReport rep;
        int ag_rc = scar_titan_cuda_auto_grow_train(
            &ag, &shard_mmap, uscar_arg, ag_has_stel ? &ag_stel : nullptr, out_path, &rep
        );
        double ag_sec = scar_monotonic_seconds() - t_ag0;
        if (ag_rc != 0) {
            fprintf(stderr, "[scar_train] scar_titan_cuda_auto_grow_train failed (rc=%d).\n", ag_rc);
        } else {
            const char* printed_best_path = rep.best_sfield_path;
            if (out_best_arg != nullptr && !scar_paths_may_alias(out_best_arg, rep.best_sfield_path)) {
                if (scar_copy_file_atomic(rep.best_sfield_path, out_best_arg) != 0) {
                    fprintf(stderr, "[scar_train] Failed to copy best crystal to --out-best '%s'.\n", out_best_arg);
                    ag_rc = -1;
                } else {
                    printed_best_path = out_best_arg;
                }
            }
            double mb_s = (ag_sec > 1e-9) ? ((double)rep.total_bytes_seen / (ag_sec * 1024.0 * 1024.0)) : 0.0;
            printf("[scar_train | AUTO-GROW COMPLETE] %.3f s (%.2f MiB/s)\n", ag_sec, mb_s);
            printf("  Trigger       : %s at step %u (P1=%u steps / %" PRIu64 " B, P2=%u steps, total=%" PRIu64 " B)\n",
                   scar_grow_trigger_str(rep.trigger_reason, 1), rep.promote_step,
                   rep.phase1_steps_run, rep.phase1_bytes_seen, rep.phase2_steps_run, rep.total_bytes_seen);
            printf("  Morphogenesis : d=%u -> %u | cycles -> %u | MoS experts -> %u | RRR drains=%u\n",
                   rep.phase1_d_world, rep.phase2_d_world, rep.phase2_cycles, rep.phase2_experts, rep.rrr_online_drains);
            printf("  Losses & Cos  : T=0 %.4f -> promote %.4f -> best_cap %.4f -> final %.4f | handoff_cos=%.7f | export_cos=%.7f\n",
                   rep.loss_t0, rep.loss_at_promote, rep.loss_best, rep.loss_final, rep.handoff_logit_cos, rep.export_logit_cos);
            printf("  Memory O(1)   : SCache P1=%zu B, P2=%zu B (delta=%zu B) | Peak VRAM=%.2f MiB | Best='%s' | Final='%s'\n",
                   rep.phase1_scache_bytes, rep.phase2_scache_bytes, rep.scache_delta_bytes,
                   (double)rep.phase2_vram_bytes / (1024.0 * 1024.0), printed_best_path, out_path);
            if (ag_rc == 0 && has_val_shard) {
                if (run_val_shard_eval(out_path, uscar_arg, &val_mv, &shard_mmap,
                                       batch_size, seq_len, eval_windows, "  CanonicalEval : ") != 0) {
                    ag_rc = -1;
                }
            }
        }

        if (ag_has_stel) scar_mmap_close(&ag_stel);
        if (has_val_shard) scar_mmap_close(&val_mv);
        scar_mmap_close(&shard_mmap);
        if (auto_shard_path[0]) unlink(auto_shard_path);
        return (ag_rc == 0) ? 0 : 1;
    }

    ScarMmapView stel_mmap;
    memset(&stel_mmap, 0, sizeof(stel_mmap));
    stel_mmap.fd = -1;
    int has_stel = 0;
    ScarTitanCudaEngine* eng = nullptr;
    ScarBusStateO1 bus_state;
    memset(&bus_state, 0, sizeof(bus_state));
    int has_bus_state = 0;
    int created_uscar_fresh = 0;
    uint64_t uscar_fresh_dev = 0ULL;
    uint64_t uscar_fresh_ino = 0ULL;
    uint8_t* h_batch[2] = {nullptr, nullptr};
    uint8_t* h_ooc[2]   = {nullptr, nullptr};

    auto cleanup_and_fail = [&]() -> int {
        for (int k = 0; k < 2; ++k) {
            if (h_batch[k]) cudaFreeHost(h_batch[k]);
            if (h_ooc[k])   cudaFreeHost(h_ooc[k]);
        }
        if (has_bus_state) scar_titan_cuda_bus_state_free(&bus_state);
        if (eng)           scar_titan_cuda_free(eng);
        if (has_stel)      scar_mmap_close(&stel_mmap);
        if (has_val_shard) scar_mmap_close(&val_mv);
        scar_mmap_close(&shard_mmap);
        if (created_uscar_fresh && uscar_arg != nullptr) {
            struct stat st_cur;
            if (lstat(uscar_arg, &st_cur) == 0 && !S_ISLNK(st_cur.st_mode) &&
                (uint64_t)st_cur.st_dev == uscar_fresh_dev && (uint64_t)st_cur.st_ino == uscar_fresh_ino) {
                unlink(uscar_arg);
            }
        }
        if (auto_shard_path[0]) unlink(auto_shard_path);
        free(synth_corpus);
        return 1;
    };

    ScarEngineConfig cfg;
    uint32_t resume_vb = 4u;
    uint32_t resume_rf = 0u;
    if (resume_arg != nullptr) {
        ScarMmapView resume_mv;
        memset(&resume_mv, 0, sizeof(resume_mv));
        resume_mv.fd = -1;
        if (scar_mmap_open(resume_arg, 0, &resume_mv) != 0 || resume_mv.byte_len < sizeof(ScarFieldHeaderV9) ||
            scar_sfield_v9_verify_layout_bytes_ex((const uint8_t*)resume_mv.base_ptr, resume_mv.byte_len, 1) != 0) {
            fprintf(stderr, "[scar_train] Failed to open or verify SCARFDv9 --resume crystal '%s'.\n", resume_arg);
            scar_mmap_close(&resume_mv);
            return cleanup_and_fail();
        }
        ScarFieldHeaderV9 rh;
        memcpy(&rh, resume_mv.base_ptr, sizeof(rh));
        const uint8_t* rbase = (const uint8_t*)resume_mv.base_ptr;
        const ScarTensorDescV9* descs =
            (const ScarTensorDescV9*)(const void*)(rbase + rh.desc_offset);
        if (scar_sfield_v9_extract_config_and_core_f32(
                rbase, resume_mv.byte_len, &rh, descs, rh.num_descriptors, nullptr,
                2u, SCAR_MAX_DIM_ALIGN64, SCAR_MAX_DIM_ALIGN64, &cfg, nullptr) != 0) {
            fprintf(stderr, "[scar_train] Failed extracting canonical SCARFDv9 config from --resume '%s'.\n", resume_arg);
            scar_mmap_close(&resume_mv);
            return cleanup_and_fail();
        }
        scar_mmap_close(&resume_mv);

        if ((has_d_ovr && d_model != cfg.d_world) ||
            (has_dk_ovr && d_key_ovr != cfg.d_key) ||
            (has_rl_ovr && ring_len_ovr != cfg.ring_len) ||
            (has_bs_ovr && biorth_slots_ovr != cfg.biorth_slots) ||
            (has_bb_ovr && biorth_bkts_ovr != cfg.biorth_buckets) ||
            (use_lean && !cfg.lean_mode) ||
            (has_cycles_ovr && cycles_ovr != cfg.num_cycles) ||
            (has_brank_ovr && base_rank_ovr != cfg.base_rank) ||
            (has_srank_ovr && scar_rank_ovr != cfg.scar_rank) ||
            (has_mrank_ovr && mos_rank_ovr != cfg.mos_rank) ||
            (has_mos_exp_ovr && mos_exp_ovr != cfg.num_mos_experts) ||
            (has_mos_tk_ovr && mos_topk_ovr != cfg.mos_top_k) ||
            (has_pt_ovr && proper_time_ovr != cfg.enable_proper_time_phase) ||
            (has_3d_ovr && enable_3d_ovr != cfg.enable_point_3d) ||
            (has_mos_dc_ovr && mos_dc_ovr != cfg.enable_mos_dual_cone) ||
            (has_scache_mh_ovr && scache_mh_ovr != cfg.enable_scache_mh) ||
            (has_mem_stages_ovr && num_mem_stages_ovr != cfg.num_mem_stages)) {
            fprintf(stderr, "[scar_train] Explicit CLI architecture flag conflicts with --resume crystal '%s' (d_world=%u dk=%u ring=%u biorth=%u/%u lean=%u mh=%u Lmem=%u cycles=%u rb=%u rs=%u rm=%u E=%u K=%u dc=%u pt=%u 3d=%u).\n",
                    resume_arg, cfg.d_world, cfg.d_key, cfg.ring_len, cfg.biorth_slots, cfg.biorth_buckets,
                    cfg.lean_mode, cfg.enable_scache_mh, cfg.num_mem_stages, cfg.num_cycles, cfg.base_rank, cfg.scar_rank,
                    cfg.mos_rank, cfg.num_mos_experts, cfg.mos_top_k, cfg.enable_mos_dual_cone, cfg.enable_proper_time_phase, cfg.enable_point_3d);
            return cleanup_and_fail();
        }
        d_model = cfg.d_world;
        if (cfg.lean_mode) {
            if (!has_gear_ovr) gear_step = -1;
            resume_vb = has_vb_ovr ? vernier_ovr : 0u;
            resume_rf = 0u;
        } else {
            resume_vb = has_vb_ovr ? vernier_ovr : 4u;
            resume_rf = (resume_vb == 8u) ? 16u : 0u;
        }
        cfg.vernier_bits   = resume_vb;
        cfg.fast_scar_rank = resume_rf;
    } else {
        if (use_lean) {
            scar_lean_default_config(&cfg, d_model);
        } else {
            scar_default_config(&cfg, d_model);
            cfg.vernier_bits   = 4u;
            cfg.fast_scar_rank = 0u;
        }
        /* Strict causal T=0 default: disable F2 multi-byte coalescing lookahead unless explicitly requested. */
        cfg.f2_coalesce_theta  = 0.0f;
        cfg.f2_max_patch_bytes = 1u;
        if (has_dk_ovr) {
            uint32_t max_dk = (cfg.d_world > 2048u) ? cfg.d_world : 2048u;
            if (d_key_ovr > max_dk) {
                fprintf(stderr, "[scar_train] Invalid --d-key=%u (must be <= max(d_world, 2048) = %u).\n",
                        d_key_ovr, max_dk);
                return cleanup_and_fail();
            }
            cfg.d_key = d_key_ovr;
        }
        if (has_rl_ovr)                           cfg.ring_len              = ring_len_ovr;
        if (has_bs_ovr)                           cfg.biorth_slots          = biorth_slots_ovr;
        if (has_bb_ovr)                           cfg.biorth_buckets        = biorth_bkts_ovr;
        if (cfg.biorth_slots == 0u && !has_bb_ovr) {
            cfg.biorth_buckets = 1u;
        }
        uint32_t eff_bb = 1u;
        if (scar_validate_sfield_bus_caps(cfg.ring_len, cfg.biorth_slots, cfg.biorth_buckets, &eff_bb) != 0 ||
            (cfg.biorth_slots > 0u && (cfg.biorth_slots / eff_bb) > 64u)) {
            fprintf(stderr, "[scar_train] Invalid --biorth-slots=%u / --biorth-buckets=%u (require slots divisible by buckets and slots/buckets in [1..64], or buckets=1 when slots==0).\n",
                    cfg.biorth_slots, cfg.biorth_buckets);
            return cleanup_and_fail();
        }
        cfg.biorth_buckets = eff_bb;
        if (has_cycles_ovr && cycles_ovr > 0u) cfg.num_cycles               = cycles_ovr;
        if (has_brank_ovr  && base_rank_ovr > 0u) cfg.base_rank             = base_rank_ovr;
        if (has_srank_ovr)                        cfg.scar_rank             = scar_rank_ovr;
        if (has_mrank_ovr)                        cfg.mos_rank              = mos_rank_ovr;
        if (has_mos_exp_ovr)                      cfg.num_mos_experts       = mos_exp_ovr;
        if (has_mos_tk_ovr)                       cfg.mos_top_k             = mos_topk_ovr;
        if (has_vb_ovr)                           cfg.vernier_bits          = vernier_ovr;
        if (has_pt_ovr)                           cfg.enable_proper_time_phase = proper_time_ovr;
        if (has_3d_ovr)                           cfg.enable_point_3d       = enable_3d_ovr;
        if (has_mos_dc_ovr)                       cfg.enable_mos_dual_cone  = mos_dc_ovr;
        if (has_scache_mh_ovr && scache_mh_ovr != 0u) {
            if (has_dk_ovr && d_key_ovr != cfg.d_bus) {
                fprintf(stderr, "[scar_train] '--scache-mh' requires '--d-key' == d_bus (%u), got %u.\n",
                        cfg.d_bus, d_key_ovr);
                return cleanup_and_fail();
            }
            cfg.enable_scache_mh = 1u;
            cfg.d_key            = cfg.d_bus;
            cfg.num_subspaces    = cfg.d_bus / SCAR_MH_HEAD_DIM;
            cfg.num_mem_stages   = has_mem_stages_ovr ? num_mem_stages_ovr : 1u;
            if (!scar_core_mh_geometry_valid(cfg.d_bus, cfg.d_key, cfg.num_subspaces) ||
                cfg.num_mem_stages == 0u || cfg.num_mem_stages > cfg.num_cycles) {
                fprintf(stderr, "[scar_train] Invalid MH4 geometry: d_bus=%u d_key=%u H=%u L_mem=%u M=%u (require d_bus==d_key==64*H and 1<=L_mem<=M).\n",
                        cfg.d_bus, cfg.d_key, cfg.num_subspaces, cfg.num_mem_stages, cfg.num_cycles);
                return cleanup_and_fail();
            }
        }
    }

    if (uscar_arg != nullptr && (has_ubkt_ovr || has_ucap_ovr)) {
        /* Atomic exclusive creation via link(tmp, dst): never clobbers an existing file and records
         * pre-publish (st_dev, st_ino) strictly for files minted by this process (-2 == EEXIST). */
        int excl_rc = uscar_v2_create_file_excl(
            uscar_arg, cfg.d_world, cfg.d_bus, uscar_bkts_ovr, uscar_cap_ovr, 8u,
            &uscar_fresh_dev, &uscar_fresh_ino
        );
        if (excl_rc == 0) {
            created_uscar_fresh = 1;
        } else if (excl_rc == -2) {
            /* Existing .uscar: verify geometry fail-closed upfront before allocating GPU engine */
            ScarMmapView umv;
            memset(&umv, 0, sizeof(umv));
            umv.fd = -1;
            if (scar_mmap_open(uscar_arg, 1, &umv) != 0 ||
                umv.byte_len < sizeof(UScarHeaderV2) ||
                uscar_v2_verify_full_bytes((const uint8_t*)umv.base_ptr, umv.byte_len) != 0) {
                scar_mmap_close(&umv);
                fprintf(stderr, "[scar_train] Existing --uscar '%s' failed Law-1/RW verification.\n", uscar_arg);
                return cleanup_and_fail();
            }
            UScarHeaderV2 uhdr;
            memcpy(&uhdr, umv.base_ptr, sizeof(uhdr));
            scar_mmap_close(&umv);
            if ((uint32_t)uhdr.d_world != cfg.d_world || (uint32_t)uhdr.d_bus != cfg.d_bus ||
                (has_ubkt_ovr && uhdr.num_buckets != uscar_bkts_ovr) ||
                (has_ucap_ovr && uhdr.max_leaf_cap != uscar_cap_ovr)) {
                fprintf(stderr, "[scar_train] Existing --uscar '%s' has d=(%u,%u) buckets=%u leaf_cap=%u, conflicting with model/CLI.\n",
                        uscar_arg, (uint32_t)uhdr.d_world, (uint32_t)uhdr.d_bus, uhdr.num_buckets, uhdr.max_leaf_cap);
                return cleanup_and_fail();
            }
        } else {
            fprintf(stderr, "[scar_train] Failed creating --uscar '%s' (d=%u, buckets=%u, leaf_cap=%u, rc=%d).\n",
                    uscar_arg, cfg.d_world, uscar_bkts_ovr, uscar_cap_ovr, excl_rc);
            return cleanup_and_fail();
        }
    }

    int eng_init_rc = (resume_arg != nullptr)
        ? scar_titan_cuda_load_plastic_v9(resume_arg, uscar_arg, resume_vb, resume_rf, &eng)
        : scar_titan_cuda_init_from_t0(&cfg, seed_ptr, seed_len, uscar_arg, &eng);
    if (eng_init_rc != 0 || !eng) {
        fprintf(stderr, "[scar_train] %s failed (rc=%d).\n",
                resume_arg ? "scar_titan_cuda_load_plastic_v9" : "scar_titan_cuda_init_from_t0",
                eng_init_rc);
        return cleanup_and_fail();
    }
    if (uscar_arg != nullptr && (has_ubkt_ovr || has_ucap_ovr)) {
        uint32_t loaded_ubkt = 0u, loaded_ucap = 0u;
        if (scar_titan_cuda_engine_get_uscar_caps(eng, &loaded_ubkt, &loaded_ucap) != 0 ||
            (has_ubkt_ovr && loaded_ubkt != uscar_bkts_ovr) ||
            (has_ucap_ovr && loaded_ucap != uscar_cap_ovr)) {
            fprintf(stderr, "[scar_train] Loaded --uscar '%s' has buckets=%u, leaf_cap=%u, conflicting with explicit CLI flags (buckets=%u, leaf_cap=%u).\n",
                    uscar_arg, loaded_ubkt, loaded_ucap, uscar_bkts_ovr, uscar_cap_ovr);
            return cleanup_and_fail();
        }
    }
    if (resume_arg != nullptr) {
        ScarEngineConfig loaded_cfg;
        if (scar_titan_cuda_engine_get_config(eng, &loaded_cfg) != 0 ||
            loaded_cfg.d_form != cfg.d_form || loaded_cfg.d_world != cfg.d_world ||
            loaded_cfg.d_bus != cfg.d_bus || loaded_cfg.d_key != cfg.d_key ||
            loaded_cfg.ring_len != cfg.ring_len || loaded_cfg.biorth_slots != cfg.biorth_slots ||
            loaded_cfg.biorth_buckets != cfg.biorth_buckets ||
            loaded_cfg.vocab_size != cfg.vocab_size || loaded_cfg.num_cycles != cfg.num_cycles ||
            loaded_cfg.base_rank != cfg.base_rank || loaded_cfg.scar_rank != cfg.scar_rank ||
            loaded_cfg.num_mos_experts != cfg.num_mos_experts || loaded_cfg.mos_rank != cfg.mos_rank ||
            loaded_cfg.mos_top_k != cfg.mos_top_k ||
            loaded_cfg.enable_proper_time_phase != cfg.enable_proper_time_phase ||
            loaded_cfg.enable_point_3d != cfg.enable_point_3d ||
            loaded_cfg.enable_mos_dual_cone != cfg.enable_mos_dual_cone ||
            loaded_cfg.enable_scache_mh != cfg.enable_scache_mh ||
            loaded_cfg.num_mem_stages != cfg.num_mem_stages ||
            loaded_cfg.lean_mode != cfg.lean_mode) {
            fprintf(stderr, "[scar_train] --resume crystal '%s' changed between validation and load (TOCTOU mismatch).\n", resume_arg);
            return cleanup_and_fail();
        }
        cfg = loaded_cfg;
        if (wake_mos) {
            if (scar_titan_cuda_wake_high_kappa_mos(eng) != 0) {
                fprintf(stderr, "[scar_train] scar_titan_cuda_wake_high_kappa_mos failed.\n");
                return cleanup_and_fail();
            }
        }
    }
    if (has_f2_th_ovr || has_f2_mp_ovr || has_s1_th_ovr || has_s2_th_ovr) {
        ScarEngineConfig cur_cfg;
        if (scar_titan_cuda_engine_get_config(eng, &cur_cfg) != 0) {
            fprintf(stderr, "[scar_train] scar_titan_cuda_engine_get_config failed.\n");
            return cleanup_and_fail();
        }
        float    eff_f2_th = has_f2_th_ovr ? f2_th_ovr : cur_cfg.f2_coalesce_theta;
        uint32_t eff_f2_mp = has_f2_mp_ovr ? f2_mp_ovr : cur_cfg.f2_max_patch_bytes;
        float    eff_s1_th = has_s1_th_ovr ? s1_th_ovr : cur_cfg.s1_g0_theta;
        float    eff_s2_th = has_s2_th_ovr ? s2_th_ovr : cur_cfg.s2_surprise_theta;
        if (scar_titan_cuda_set_exec_thresholds(eng, eff_f2_th, eff_f2_mp, eff_s1_th, eff_s2_th) != 0 ||
            scar_titan_cuda_engine_get_config(eng, &cfg) != 0) {
            fprintf(stderr, "[scar_train] Invalid execution thresholds: f2_theta=%.4f f2_max_patch=%u s1_g0_theta=%.4f s2_theta=%.4f (require 0<=f2<=1, 1<=patch<=64, 0<=s1<=s2<=2).\n",
                    eff_f2_th, eff_f2_mp, eff_s1_th, eff_s2_th);
            return cleanup_and_fail();
        }
    }
    if (has_p1_ovr) {
        if (scar_titan_cuda_set_enable_p1(eng, enable_p1_ovr) != 0 ||
            scar_titan_cuda_engine_get_config(eng, &cfg) != 0) {
            fprintf(stderr, "[scar_train] Invalid --enable-p1 value: %u (expected 0 or 1).\n", enable_p1_ovr);
            return cleanup_and_fail();
        }
    }
    if (has_fast_1slice_ovr) {
        if (scar_titan_cuda_set_fast_1slice(eng, fast_1slice_ovr) != 0) {
            fprintf(stderr, "[scar_train] Invalid --fast-1slice value: %u (expected 0 or 1 in plastic mode).\n", fast_1slice_ovr);
            return cleanup_and_fail();
        }
    }
    if (has_grad_accum_ovr) {
        if (scar_titan_cuda_set_grad_accum_steps(eng, grad_accum) != 0) {
            fprintf(stderr, "[scar_train] Invalid --grad-accum value: %u (expected 1..%u in plastic mode).\n",
                    grad_accum, SCAR_CUDA_GRAD_ACCUM_MAX);
            return cleanup_and_fail();
        }
    }
    if (has_chunk_pulses_ovr) {
        if (scar_titan_cuda_set_cycle_chunk_pulses(eng, chunk_pulses_ovr) != 0) {
            fprintf(stderr, "[scar_train] Invalid --chunk-pulses value: %u (expected 0..%u).\n",
                    chunk_pulses_ovr, (uint32_t)INT32_MAX);
            return cleanup_and_fail();
        }
    }
    if (has_cuda_graphs_ovr) {
        if (scar_titan_cuda_set_cuda_graphs(eng, cuda_graphs_ovr) != 0) {
            fprintf(stderr, "[scar_train] Invalid --cuda-graphs value: %u (expected 0 or 1 in plastic mode).\n",
                    cuda_graphs_ovr);
            return cleanup_and_fail();
        }
    }
    if (cfg.f2_coalesce_theta > 0.0f && cfg.f2_max_patch_bytes > 1u) {
        fprintf(stderr,
                "[scar_train] WARNING: F2 multi-byte coalescing is active (f2_theta=%.4f, f2_max_patch=%u > 1). "
                "Patch compaction introduces non-causal lookahead within the training window; pass --f2-theta 0.0 --f2-max-patch 1 for strict causal LM training.\n",
                cfg.f2_coalesce_theta, cfg.f2_max_patch_bytes);
    }

    const uint32_t inner_mem_layers = (cfg.num_mem_stages > 1u) ? (cfg.num_mem_stages - 1u) : 0u;
    const uint32_t stel_num_layers = (cfg.lean_mode ? (1u + 2u * cfg.num_cycles) : (3u + 4u * cfg.num_cycles)) + inner_mem_layers;
    const uint32_t stel_num_mos    = cfg.num_mos_experts;
    if (stel_arg != nullptr) {
        if (scar_stel_create_file(stel_arg, 256u, stel_num_layers, stel_num_mos) != 0 ||
            scar_mmap_open(stel_arg, 1, &stel_mmap) != 0) {
            fprintf(stderr, "[scar_train] Failed to create/mmap .stel telemetry file: %s\n", stel_arg);
            return cleanup_and_fail();
        }
        has_stel = 1;
    }
    free(synth_corpus);
    synth_corpus = nullptr;

    if (scar_titan_cuda_bus_state_init(eng, batch_size, &bus_state) != 0) {
        fprintf(stderr, "[scar_train] scar_titan_cuda_bus_state_init failed.\n");
        return cleanup_and_fail();
    }
    has_bus_state = 1;
    const size_t init_scache_bytes = bus_state.total_allocated_bytes;

    /* Allocate double-buffered page-locked host DMA buffers (cudaHostAlloc) */
    const size_t bt_bytes = (size_t)batch_size * (size_t)seq_len;
    for (int buf_i = 0; buf_i < 2; ++buf_i) {
        if (cudaHostAlloc((void**)&h_batch[buf_i], bt_bytes, cudaHostAllocDefault) != cudaSuccess ||
            cudaHostAlloc((void**)&h_ooc[buf_i],   bt_bytes, cudaHostAllocDefault) != cudaSuccess) {
            fprintf(stderr, "[scar_train] cudaHostAlloc failed.\n");
            return cleanup_and_fail();
        }
    }

    /* Per-lane contiguous streaming cursors (avoids cross-story SCache state poisoning!) */
    uint64_t* lane_cursors = (uint64_t*)malloc((size_t)batch_size * sizeof(uint64_t));
    uint8_t*  lane_reset[2] = {
        (uint8_t*)calloc((size_t)batch_size, sizeof(uint8_t)),
        (uint8_t*)calloc((size_t)batch_size, sizeof(uint8_t))
    };
    if (!lane_cursors || !lane_reset[0] || !lane_reset[1]) {
        free(lane_cursors); free(lane_reset[0]); free(lane_reset[1]);
        fprintf(stderr, "[scar_train] OOM allocating contiguous lane cursors.\n");
        return cleanup_and_fail();
    }
    for (uint32_t b = 0u; b < batch_size; ++b) lane_cursors[b] = UINT64_MAX;

    /* Prefetch batch 0 before entering the Zero-Sync GPU loop */
    int pref0_rc = contiguous_stream
        ? scar_shard_sample_contiguous_batch(&shard_mmap, lane_cursors, batch_size, seq_len, h_batch[0], h_ooc[0], lane_reset[0])
        : scar_shard_sample_frontier_batch(&shard_mmap, 1ULL, batch_size, seq_len, frontier_scouts, h_batch[0], h_ooc[0], nullptr);
    if (pref0_rc != 0) {
        free(lane_cursors); free(lane_reset[0]); free(lane_reset[1]);
        fprintf(stderr, "[scar_train] Initial shard batch sampling failed.\n");
        return cleanup_and_fail();
    }

    /* All startup, TOCTOU, threshold, bus-state, and prefetch checks passed: commit fresh .uscar */
    created_uscar_fresh = 0;

    const float    target_f2_th = cfg.f2_coalesce_theta;
    const uint32_t target_f2_mp = cfg.f2_max_patch_bytes;
    const float    target_s1_th = cfg.s1_g0_theta;
    const float    target_s2_th = cfg.s2_surprise_theta;
    int gate_warmup_active = (gate_warmup_steps > 0u && (target_s1_th > 0.0f || target_s2_th > 0.0f)) ? 1 : 0;
    if (gate_warmup_active) {
        if (scar_titan_cuda_set_exec_thresholds(eng, target_f2_th, target_f2_mp, 0.0f, 0.0f) != 0) {
            free(lane_cursors); free(lane_reset[0]); free(lane_reset[1]);
            fprintf(stderr, "[scar_train] Failed to engage --gate-warmup-steps thresholds.\n");
            return cleanup_and_fail();
        }
    }

    printf("[scar_train] Config (%s%s): d=%u dk=%u mh=%u(H=%u,Lmem=%u) ring=%u bio=%u/%u M=%u r=%u rs=%u E=%u K=%u dc=%u vb=%u pt=%u p1=%u 3d=%u fast_1slice=%u grad_accum=%u chunk_P=%u graphs=%u B=%u T=%u steps=%u warmup=%u gwarm=%u scouts=%u rebasin=%u | F2=(%.2f,%u) G0/S2=(%.2f,%.2f) | SCache O(1)=%zu B\n",
           cfg.lean_mode ? "ScarLean L1..L8" : "Titan Full",
           resume_arg ? " RESUME" : "",
           d_model, cfg.d_key, cfg.enable_scache_mh, cfg.num_subspaces, cfg.num_mem_stages,
           cfg.ring_len, cfg.biorth_slots, cfg.biorth_buckets,
           cfg.num_cycles, cfg.base_rank, cfg.scar_rank,
           cfg.num_mos_experts, cfg.mos_top_k, cfg.enable_mos_dual_cone, cfg.vernier_bits,
           cfg.enable_proper_time_phase, cfg.enable_p1_contrastive, cfg.enable_point_3d, fast_1slice_ovr, grad_accum,
           chunk_pulses_ovr, cuda_graphs_ovr,
           batch_size, seq_len, steps, warmup_steps, gate_warmup_steps, frontier_scouts, rebasin_every,
           target_f2_th, target_f2_mp, target_s1_th, target_s2_th,
           init_scache_bytes);

    double t_start = scar_monotonic_seconds();
    float loss_step0 = 0.0f;
    float loss_final = 0.0f;
    float best_loss  = FLT_MAX;
    uint64_t best_step = 0ULL;
    uint64_t last_best_export_step = 0ULL;
    int   has_best   = 0;
    int   best_exported = 0;
    int train_rc = 0;

    for (uint32_t step = 0u; step < steps; ++step) {
        if (gate_warmup_active && step == gate_warmup_steps) {
            if (scar_titan_cuda_set_exec_thresholds(eng, target_f2_th, target_f2_mp, target_s1_th, target_s2_th) != 0) {
                fprintf(stderr, "[scar_train] Failed to engage target G0/S2 gates at step %u.\n", step);
                train_rc = 1;
                break;
            }
            gate_warmup_active    = 0;
            has_best              = 0;
            best_loss             = FLT_MAX;
            best_step             = 0ULL;
            last_best_export_step = 0ULL;
            printf("[scar_train] Step %u: Gate warmup complete -> engaged target G0/S2=(%.2f,%.2f) (resetting .best baseline)\n",
                   step, target_s1_th, target_s2_th);
        }
        if (gear_step >= 0 && step == (uint32_t)gear_step) {
            if (scar_titan_cuda_consolidate_v1_domain(eng, 0.50f) != 0 ||
                scar_titan_cuda_set_plasticity_gear(eng, 8u, 16u) != 0) {
                fprintf(stderr, "[scar_train] Mid-flight V1/gear shift failed at step %u.\n", step);
                train_rc = 1;
                break;
            }
            printf("[scar_train] Step %u: Consolidated V1 Nullspace + Shifted UVV(4,0) -> UVV(8,16)\n", step);
        }

        uint64_t step1 = (uint64_t)step + 1ULL;
        int do_heal = (atls_every > 0u && (step1 % (uint64_t)atls_every) == 0ULL) ? 1 : 0;
        float lr_scale = scar_cli_warmup_cosine_lr_scale(step, steps, warmup_steps, cosine_lr, lr_min_scale);
        const uint64_t total_mbs = (uint64_t)steps * (uint64_t)grad_accum;

        for (uint32_t mb = 0u; mb < grad_accum; ++mb) {
            uint64_t mb_global = (uint64_t)step * (uint64_t)grad_accum + (uint64_t)mb;
            int cur = (int)(mb_global & 1ULL);
            int nxt = cur ^ 1;

            /* Ensure prior micro-batch's async H2D DMA from h_batch[nxt]/h_ooc[nxt] completed BEFORE overwriting nxt! */
            if (mb_global > 0ULL) {
                int wrc = scar_titan_cuda_wait_h2d_copy(eng);
                if (wrc != 0) {
                    fprintf(stderr, "[scar_train] scar_titan_cuda_wait_h2d_copy failed at step %u mb %u (rc=%d).\n", step, mb, wrc);
                    train_rc = 1;
                    break;
                }
                if (contiguous_stream) {
                    int any_rst = 0;
                    for (uint32_t b = 0u; b < batch_size; ++b) {
                        if (lane_reset[cur][b]) { any_rst = 1; break; }
                    }
                    if (any_rst && scar_titan_cuda_bus_state_reset_lanes_async(eng, &bus_state, lane_reset[cur], batch_size) != 0) {
                        fprintf(stderr, "[scar_train] scar_titan_cuda_bus_state_reset_lanes_async failed at step %u mb %u.\n", step, mb);
                        train_rc = 1;
                        break;
                    }
                }
            }

            /* Enqueue micro-batch asynchronously on GPU with sync_metrics_to_host = 0 (100% Zero-Sync!) */
            int do_heal_mb = (mb + 1u == grad_accum) ? do_heal : 0;
            int rc = scar_titan_cuda_train_step_no_grad(
                eng, &bus_state, h_batch[cur], h_ooc[cur],
                batch_size, seq_len, lr_e8 * lr_scale, lr_pole * lr_scale, do_heal_mb, 0
            );
            if (rc != 0) {
                fprintf(stderr, "[scar_train] Train step %u mb %u failed (rc=%d).\n", step, mb, rc);
                train_rc = 1;
                break;
            }

            /* Overlap CPU mmap batch prefetch for mb_global + 1 while GPU executes cur! */
            if (mb_global + 1ULL < total_mbs) {
                int p_rc = contiguous_stream
                    ? scar_shard_sample_contiguous_batch(&shard_mmap, lane_cursors, batch_size, seq_len, h_batch[nxt], h_ooc[nxt], lane_reset[nxt])
                    : scar_shard_sample_frontier_batch(&shard_mmap, mb_global + 2ULL, batch_size, seq_len, frontier_scouts, h_batch[nxt], h_ooc[nxt], nullptr);
                if (p_rc != 0) {
                    fprintf(stderr, "[scar_train] Shard batch sampling failed at mb %llu.\n", (unsigned long long)(mb_global + 1ULL));
                    train_rc = 1;
                    break;
                }
            }
        }
        if (train_rc != 0) break;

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
            const bool can_export_best = (export_best_every <= 1u || !has_best || step == steps - 1u ||
                                          (step1 - last_best_export_step) >= (uint64_t)export_best_every);
            if (can_export_best && scar_cli_should_update_best_cap(m.loss_tsallis_cap, has_best, best_loss)) {
                if (gate_warmup_active) {
                    if (scar_titan_cuda_set_exec_thresholds(eng, target_f2_th, target_f2_mp, target_s1_th, target_s2_th) != 0) {
                        fprintf(stderr, "[scar_train] Failed restoring target gates for best export at step %llu.\n",
                                (unsigned long long)step1);
                        train_rc = 1;
                        break;
                    }
                }
                int exp_best_rc = scar_titan_cuda_anneal_and_export_v9(eng, best_path);
                if (gate_warmup_active) {
                    if (scar_titan_cuda_set_exec_thresholds(eng, target_f2_th, target_f2_mp, 0.0f, 0.0f) != 0 && exp_best_rc == 0) {
                        exp_best_rc = -1;
                    }
                }
                if (exp_best_rc != 0) {
                    fprintf(stderr, "[scar_train] Failed to export best crystal to %s at step %llu.\n",
                            best_path, (unsigned long long)step1);
                    train_rc = 1;
                    break;
                }
                if (uscar_arg != nullptr && best_uscar_path[0] != '\0') {
                    if (scar_copy_file_atomic(uscar_arg, best_uscar_path) != 0) {
                        fprintf(stderr, "[scar_train] Failed to snapshot best .uscar v2 to %s.\n", best_uscar_path);
                        train_rc = 1;
                        break;
                    }
                }
                best_loss             = m.loss_tsallis_cap;
                best_step             = step1;
                last_best_export_step = step1;
                has_best              = 1;
                best_exported         = 1;
            }
            ptrdiff_t delta_b = (ptrdiff_t)m.scache_state_bytes - (ptrdiff_t)init_scache_bytes;
            printf("[step %4llu/%u] loss=%.4f (cap=%.4f best=%.4f ref=%.4f p1=%.4f 3d=%.4f) | pulses=%u/%u (S2=%u G0=%u) | E8_flips=%u RRR=%u | SCache_dB=%td VRAM=%.1f+%.1f MiB\n",
                   (unsigned long long)step1, steps,
                   m.loss_total, m.loss_tsallis_cap, has_best ? best_loss : m.loss_tsallis_cap,
                   m.loss_reflex, m.loss_p1_contrastive, m.loss_point_flow_3d,
                   m.compacted_pulses, m.total_bytes_in, m.s2_active_pulses, m.g0_bypassed_pulses,
                   m.e8_cell_transitions, m.rrr_online_drains, delta_b,
                   (double)m.vram_allocated_bytes / (1024.0 * 1024.0),
                   (double)scar_titan_cuda_seq_arena_bytes(eng) / (1024.0 * 1024.0));
            if (has_stel) {
                ScarStelTrainFrame sf;
                memset(&sf, 0, sizeof(sf));
                sf.loss_total          = m.loss_total;
                sf.loss_tsallis_cap    = m.loss_tsallis_cap;
                sf.loss_reflex         = m.loss_reflex;
                sf.loss_vacuum_0x00    = m.loss_vacuum_0x00;
                sf.grad_norm           = m.grad_norm;
                sf.loss_p1_or_norm_err = m.loss_p1_contrastive;
                sf.e8_cell_transitions = (float)m.e8_cell_transitions;
                sf.num_experts         = (float)cfg.num_mos_experts;
                sf.num_cycles          = (float)cfg.num_cycles;
                sf.rrr_online_drains   = (float)m.rrr_online_drains;
                sf.scache_state_bytes  = (float)m.scache_state_bytes;
                sf.scache_delta_bytes  = (float)delta_b;
                sf.vram_mib            = (float)((double)m.vram_allocated_bytes / (1024.0 * 1024.0));
                float scalars16[16];
                scar_stel_pack_train_scalars16(&sf, scalars16);
                if (scar_stel_append_frame(&stel_mmap, step1, scalars16, nullptr, nullptr) != 0) {
                    fprintf(stderr, "[scar_train] Warning: scar_stel_append_frame failed at step %llu.\n", (unsigned long long)step1);
                }
            }
        }

        /* Optional periodic Sinkhorn-Knopp MoS Re-Basin (Titan mode only) */
        if (rebasin_every > 0u && cfg.lean_mode == 0u && cfg.num_mos_experts > 0u &&
            (step1 % (uint64_t)rebasin_every) == 0ULL) {
            if (scar_titan_cuda_sinkhorn_rebasin_mos(eng, 12u, 0.10f) != 0) {
                fprintf(stderr, "[scar_train] scar_titan_cuda_sinkhorn_rebasin_mos failed at step %llu.\n",
                        (unsigned long long)step1);
                train_rc = 1;
                break;
            }
        }
    }

    /* Retire final in-flight H2D DMA before export / cudaFreeHost */
    if (scar_titan_cuda_wait_h2d_copy(eng) != 0) {
        fprintf(stderr, "[scar_train] Final scar_titan_cuda_wait_h2d_copy failed.\n");
        train_rc = 1;
    }

    double elapsed = scar_monotonic_seconds() - t_start;
    double bytes_per_sec = (elapsed > 1e-9) ? ((double)steps * (double)grad_accum * (double)bt_bytes / elapsed) : 0.0;

    if (train_rc == 0) {
        if (gate_warmup_active &&
            scar_titan_cuda_set_exec_thresholds(eng, target_f2_th, target_f2_mp, target_s1_th, target_s2_th) != 0) {
            fprintf(stderr, "[scar_train] Failed restoring target gates before final export.\n");
            train_rc = 1;
        } else if (scar_titan_cuda_anneal_and_export_v9(eng, out_path) != 0) {
            fprintf(stderr, "[scar_train] Failed to anneal and export crystal to %s\n", out_path);
            train_rc = 1;
        } else {
            if (!best_exported) {
                if (scar_copy_file_atomic(out_path, best_path) != 0) {
                    fprintf(stderr, "[scar_train] Failed to write fallback best crystal to %s\n", best_path);
                    train_rc = 1;
                } else if (uscar_arg != nullptr && best_uscar_path[0] != '\0') {
                    if (scar_copy_file_atomic(uscar_arg, best_uscar_path) != 0) {
                        fprintf(stderr, "[scar_train] Failed to snapshot fallback best .uscar v2 to %s\n", best_uscar_path);
                        train_rc = 1;
                    }
                }
            }
            if (train_rc == 0) {
                printf("[scar_train] Done in %.3f s (%.1f KB/s) | loss %.4f -> %.4f (best_cap=%.4f @step %llu) | Best: %s | Final: %s\n",
                       elapsed, bytes_per_sec / 1024.0, loss_step0, loss_final,
                       has_best ? best_loss : loss_final, (unsigned long long)best_step,
                       best_path, out_path);
            }
        }
    } else {
        fprintf(stderr, "[scar_train] Skipping crystal export to %s due to training error.\n", out_path);
    }

    /* Release training engine, bus_state & writable .uscar mapping BEFORE loading crystal for canonical eval */
    free(lane_cursors);
    free(lane_reset[0]);
    free(lane_reset[1]);
    for (int k = 0; k < 2; ++k) {
        cudaFreeHost(h_batch[k]);
        cudaFreeHost(h_ooc[k]);
        h_batch[k] = nullptr;
        h_ooc[k]   = nullptr;
    }
    scar_titan_cuda_bus_state_free(&bus_state);
    scar_titan_cuda_free(eng);
    eng = nullptr;

    if (train_rc == 0 && has_val_shard) {
        if (run_val_shard_eval(out_path, uscar_arg, &val_mv, &shard_mmap,
                               batch_size, seq_len, eval_windows, "[scar_train | CanonicalEval] ") != 0) {
            train_rc = 1;
        }
    }

    if (has_stel) scar_mmap_close(&stel_mmap);
    if (has_val_shard) scar_mmap_close(&val_mv);
    scar_mmap_close(&shard_mmap);
    if (auto_shard_path[0]) unlink(auto_shard_path);
    return train_rc;
}
