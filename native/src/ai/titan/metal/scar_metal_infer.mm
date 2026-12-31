/*
 * native/src/metal/scar_metal_infer.mm
 *
 * Phase 1 Sovereign Apple Silicon Metal Crystal-Only Inference Runtime:
 *   - True Zero-Copy Unified Memory via page-aligned mmap + MTLBuffer newBufferWithBytesNoCopy:
 *     for both .sfield.scar v9 (1.000 bpw Gosset E8 + 2-bit Ternary Scars) and .uscar v2
 *   - Single-Source-of-Truth Shader Loader: precompiled AOT scar_titan.metallib + disk JIT of
 *     scar_titan_shaders.metal with MTLMathModeSafe (zero duplicated strings)
 *   - Physical F2 CSR Compaction (T -> T_pulsos) + Hardware GPU Indirect Dispatch (Gate G0 / S1 / S2)
 *   - Strictly O(1) SCache Bus (delta_bytes == 0 across all T -> inf) + Hard 1.5 GiB Memory Gate
 *   - Unrestricted-Rank Symplectic Cayley-Woodbury (2x2 Schur Complement + Strang) + 2-bit MoS
 *   - Tsallis-1.5 SphericalCapSimplexHead + 0x00 Epistemic Vacuum Abstention
 *   - PointScarFlow 3D Deterministic Fibonacci S^2 -> Crystal Flow (<= 4 MiB workspace)
 *
 * 100% Cross-Backend Mathematical Parity (cos > 0.99999) with C99 Reference (scar_engine_cpu.c).
 * Strictly Zero-PyTorch, Zero-Python, Zero-MLX, Zero-MPSGraph/BNNS, Zero-Autograd, Zero-Gaussian.
 */

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <dispatch/dispatch.h>
#include <dlfcn.h>
#include <fcntl.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <new>
#include <unordered_map>
#include <vector>

#include "scar_metal_loader.h"

#include "scar_api.h"
#include "scar_codec_internal.h"
#include "scar_containers.h"
#include "scar_math_2e.h"
#include "scar_model_layout.h"
#include "scar_operator_core.h"

namespace {

constexpr size_t   kMetalHardCapBytes     = 1536ULL * 1024ULL * 1024ULL; /* Hard 1.5 GiB active runtime Unified Memory cap */
constexpr size_t   kPointFlow3DMaxWsBytes = SCAR_P3D_MAX_WS_BYTES;       /* Hard 4.0 MiB PointScarFlow 3D cap */
constexpr uint64_t kMetalBusArenaMagic    = 0x534341524D544C31ULL;       /* "SCARMTL1" */

/* ============================================================================
 * 1. Host <-> MSL Constant Structs (Single-Source via scar_metal_loader.h -> scar_gpu_abi_structs.inc)
 * ============================================================================ */

using HostIndirectArgs     = ScarGpuIndirectArgs;
using HostFrontendParams   = ScarGpuFrontendParams;
using HostGemmParams       = ScarGpuGemmParams;
using HostGemmPreMeta      = ScarGpuGemmPreMeta;
using HostBusParams        = ScarGpuBusParams;
using HostFlowPrepParams   = ScarGpuFlowPrepParams;
using HostCayleyMosParams  = ScarGpuCayleyMosParams;
using HostMixerParams      = ScarGpuMixerParams;
using HostHeadParams       = ScarGpuHeadParams;
using HostPoint3DParams    = ScarGpuPoint3DParams;
using HostUscarQueryParams = ScarGpuUscarQueryParams;
using HostGjCayleyParams   = ScarGpuGjCayleyParams;
using HostGhostJumpParams  = ScarGpuGhostJumpParams;

/* Uses canonical ScarGhostArenaHeader & scar_ghost_arena_verify_header from scar_operator_core.h (ADV-04) */

struct MetalBusArenaPrefix {
    uint64_t  magic;
    CFTypeRef retained_buffer;
    size_t    total_bytes;
    uint64_t  reserved[5];
};
static_assert(sizeof(MetalBusArenaPrefix) == 64, "MetalBusArenaPrefix must be 64 bytes");

static bool verify_uscar_v2_header_and_bounds(const uint8_t* base, size_t byte_len, UScarHeaderV2* out_hdr) {
    if (!base || byte_len < sizeof(UScarHeaderV2)) return false;
    if (uscar_v2_verify_full_bytes(base, byte_len) != 0) return false;
    UScarHeaderV2 hdr;
    memcpy(&hdr, base, sizeof(hdr));
    const uint64_t max_carts = (uint64_t)hdr.num_buckets * (uint64_t)hdr.max_leaf_cap;
    if (max_carts > 16777216ULL) return false;
    if (out_hdr) *out_hdr = hdr;
    return true;
}

/* Single-source Metal AOT/JIT loader shared via scar_metal_loader.h (PAIR-03 / Wave 6B required_fns) */
static id<MTLLibrary> load_scar_metal_library(id<MTLDevice> device) {
    NSArray<NSString*>* req_fns = @[
        @"k_e8_fwht64_gemm_prestage",
        @"k_e8_fwht64_ternary_gemm_pre"
    ];
    return scar_metal_load_library_domain(
        device,
        (const void*)&load_scar_metal_library,
        "ScarMetalEngine",
        "scar_titan",
        req_fns
    );
}

} /* anonymous namespace */

extern "C" int scar_titan_metal_is_available(void) {
    return scar_metal_probe_device_available();
}

/* ============================================================================
 * 2. ScarMetalEngine Definition & Pipeline State Table
 * ============================================================================ */

struct TitanMetalPsos {
    /* 26 Compute Pipeline States (incl. Wave 6B 1-TG GEMM Pre-Stage & Pre-Staged Consumer) */
    id<MTLComputePipelineState> pso_frontend_waves       = nil;
    id<MTLComputePipelineState> pso_frontend_reflex      = nil;
    id<MTLComputePipelineState> pso_f2_scan_batch        = nil;
    id<MTLComputePipelineState> pso_f2_csr_partition     = nil;
    id<MTLComputePipelineState> pso_f2_pool_pulses       = nil;
    id<MTLComputePipelineState> pso_e8_ternary_gemm      = nil;
    id<MTLComputePipelineState> pso_e8_gemm_prestage     = nil;
    id<MTLComputePipelineState> pso_e8_gemm_pre          = nil;
    id<MTLComputePipelineState> pso_pack_qkv_in          = nil;
    id<MTLComputePipelineState> pso_bus_prep_qkv_tri     = nil;
    id<MTLComputePipelineState> pso_scache_bus_scan      = nil;
    id<MTLComputePipelineState> pso_scache_mh_inner_scan = nil;
    id<MTLComputePipelineState> pso_uscar_query          = nil;
    id<MTLComputePipelineState> pso_prep_flow_cond       = nil;
    id<MTLComputePipelineState> pso_cayley_mos_step      = nil;
    id<MTLComputePipelineState> pso_harmonic_mixer       = nil;
    id<MTLComputePipelineState> pso_update_recent        = nil;
    id<MTLComputePipelineState> pso_head_tsallis15       = nil;
    id<MTLComputePipelineState> pso_p3d_init             = nil;
    id<MTLComputePipelineState> pso_p3d_prep             = nil;
    id<MTLComputePipelineState> pso_p3d_step             = nil;
    id<MTLComputePipelineState> pso_gj_wave_goldenslice  = nil;
    id<MTLComputePipelineState> pso_gj_scache_ro_dkey    = nil;
    id<MTLComputePipelineState> pso_gj_cayley_step       = nil;
    id<MTLComputePipelineState> pso_gj_readout_step      = nil;
    id<MTLComputePipelineState> pso_gj_seed_broadcast    = nil;
};

struct ScarMetalEngine : TitanMetalPsos {
    id<MTLDevice>       device = nil;
    id<MTLCommandQueue> queue  = nil;
    id<MTLLibrary>      lib    = nil;

    ScarMetalZeroCopyFile sfield_zc;
    ScarMetalZeroCopyFile uscar_zc;
    int                 has_uscar          = 0;
    int                 zero_copy_verified = 0;

    ScarEngineConfig    cfg;
    ScarFieldHeaderV9   hdr;
    UScarHeaderV2       uscar_hdr;
    UScarHeaderV2       uscar_verified_hdr;
    int                 uscar_verified_valid      = 0;
    uint32_t            uscar_verified_meta_crc32 = 0u;
    uint64_t            uscar_verified_ino        = 0;
    size_t              uscar_verified_size       = 0;
    int64_t             uscar_verified_mtime_sec  = 0;
    int64_t             uscar_verified_mtime_nsec = 0;
    int64_t             uscar_verified_ctime_sec  = 0;
    int64_t             uscar_verified_ctime_nsec = 0;
    std::unordered_map<uint16_t, ScarTensorDescV9> desc_by_lid;

    /* Static Shared Buffers (LUT 8 KiB + 64-Periodic Rademacher Signs + Zero Fallback Pad) */
    id<MTLBuffer>       lut_e8_buf   = nil;
    id<MTLBuffer>       signs64_buf  = nil;
    id<MTLBuffer>       zero_pad_buf = nil;

    /* Reusable Sequence Workspace Slab (strictly bounded < 1.5 GiB) */
    id<MTLBuffer>       ws_buf         = nil;
    uint32_t            ws_cap_bt      = 0;
    uint32_t            ws_cap_b       = 0;
    uint32_t            ws_cap_bio_spb = 0;

    size_t off_byte_ids       = 0;
    size_t off_hf_raw         = 0;
    size_t off_hw_raw         = 0;
    size_t off_surprise       = 0;
    size_t off_is_break       = 0;
    size_t off_batch_pcnts    = 0;
    size_t off_pulse_offsets  = 0;
    size_t off_byte_to_pulse  = 0;
    size_t off_pulse_start_bt = 0;
    size_t off_pulse_len      = 0;
    size_t off_pulse_surprise = 0;
    size_t off_pulse_ctrl     = 0;
    size_t off_idx_s12        = 0;
    size_t off_idx_s2         = 0;
    size_t off_tier_counts    = 0;
    size_t off_indirect_args  = 0;
    size_t off_pulse_hf       = 0;
    size_t off_pulse_hw       = 0;
    size_t off_pulse_bus      = 0;
    size_t off_qkv_in         = 0;
    size_t off_qkv_proj       = 0;
    size_t off_q_all          = 0;
    size_t off_k_all          = 0;
    size_t off_v_all          = 0;
    size_t off_bet_all        = 0;
    size_t off_tri_in         = 0;
    size_t off_tri_proj       = 0;
    size_t off_flow_cond      = 0;
    size_t off_flow_uv        = 0;
    size_t off_logits         = 0;
    size_t off_probs          = 0;
    size_t off_actions        = 0;
    size_t off_bio_chol       = 0;

    /* Grow-only multi-window Zero-Sync staging buffers (allocated only when T > eff_win_t) */
    id<MTLBuffer>       seq_in_buf     = nil;
    size_t              seq_in_cap     = 0;
    id<MTLBuffer>       seq_out_buf    = nil;
    size_t              seq_out_cap    = 0;
    id<MTLBuffer>       seq_pulses_buf = nil;
    size_t              seq_pulses_cap = 0;

    /* Pre-allocated / grow-only reusable PointScarFlow 3D buffers */
    id<MTLBuffer>       p3d_ws_buf     = nil;
    size_t              p3d_ws_cap     = 0;
    id<MTLBuffer>       p3d_out_buf    = nil;
    size_t              p3d_out_cap    = 0;

    /* Pre-allocated / grow-only reusable Frontier Scout Ghost-Jump buffer */
    id<MTLBuffer>       gj_ws_buf      = nil;
    size_t              gj_ws_cap      = 0;

    /* Wave 6B: Load-time pre-allocated 1-TG GEMM Pre-Stage scratch (O(1) in T, <= ~1 MiB) */
    id<MTLBuffer>       gemm_pre_buf        = nil;
    size_t              gemm_pre_off_meta   = 0;
    size_t              gemm_pre_off_xrot   = 0;
    size_t              gemm_pre_off_blk_sc = 0;
    size_t              gemm_pre_off_ztern  = 0;
    uint32_t            gemm_pre_max_n      = 0;
    uint32_t            gemm_pre_max_i      = 0;
    uint32_t            gemm_pre_max_rs     = 0;

    /* Dynamic organ telemetry accumulated from the last scar_metal_forward_sequence call (0 extra GPU syncs) */
    uint64_t            last_g0_pulses  = 0;
    uint64_t            last_s1_pulses  = 0;
    uint64_t            last_s2_pulses  = 0;
    uint64_t            last_uscar_hits = 0;
};

struct Point3DWsLayout {
    size_t o_zw_in;
    size_t o_zw_u;
    size_t o_wcap;
    size_t o_cent;
    size_t o_vel_in;
    size_t o_vel_out;
    size_t o_xyz;
    size_t total_bytes;
};

static Point3DWsLayout compute_p3d_ws_layout(uint32_t dw, uint32_t max_chunk_pts) {
    const uint32_t in_vel = dw + 64u;
    const uint32_t tile_pts = 128u;
    Point3DWsLayout l = {};
    size_t cur = 0;
    auto alloc_off = [&](size_t nbytes) -> size_t {
        size_t o = cur;
        cur += SCAR_ALIGN64(nbytes > 0 ? nbytes : 64ULL);
        return o;
    };
    l.o_zw_in     = alloc_off((size_t)dw * sizeof(float));
    l.o_zw_u      = alloc_off((size_t)dw * sizeof(float));
    l.o_wcap      = alloc_off((size_t)SCAR_P3D_NUM_ANCHORS * sizeof(float));
    l.o_cent      = alloc_off(4ULL * sizeof(float));
    l.o_vel_in    = alloc_off((size_t)tile_pts * in_vel * sizeof(float));
    l.o_vel_out   = alloc_off((size_t)tile_pts * 64ULL * sizeof(float));
    l.o_xyz       = alloc_off((size_t)max_chunk_pts * 3ULL * sizeof(float));
    l.total_bytes = cur;
    return l;
}

/* Single-source active runtime GPU bytes (saturating subtraction of demand-paged Zero-Copy mmap windows!) */
static size_t scar_metal_runtime_allocated_bytes(const ScarMetalEngine* eng) {
    if (!eng || eng->device == nil) return 0ULL;
    const size_t cur = (size_t)[eng->device currentAllocatedSize];
    const size_t sf_zc = eng->sfield_zc.total_window_bytes();
    const size_t us_zc = eng->uscar_zc.total_window_bytes();
    const size_t zc = (sf_zc > SIZE_MAX - us_zc) ? SIZE_MAX : (sf_zc + us_zc);
    return (cur > zc) ? (cur - zc) : 0ULL;
}

static int ensure_grow_buffer(
    const ScarMetalEngine* eng,
    __strong id<MTLBuffer>& buf,
    size_t& cap,
    size_t need_bytes
) {
    if (!eng || eng->device == nil) return -1;
    size_t req = SCAR_ALIGN64(need_bytes > 0 ? need_bytes : 64ULL);
    if (buf != nil && req <= cap) return 0;
    size_t prev_len = (buf != nil) ? (size_t)[buf length] : 0ULL;
    size_t cur_rt   = scar_metal_runtime_allocated_bytes(eng);
    size_t base_rt  = (cur_rt > prev_len) ? (cur_rt - prev_len) : 0ULL;
    if (req > kMetalHardCapBytes || base_rt > (kMetalHardCapBytes - req)) {
        return -1;
    }
    buf = nil;
    cap = 0;
    id<MTLBuffer> nb = [eng->device newBufferWithLength:(NSUInteger)req options:MTLResourceStorageModeShared];
    if (nb == nil) return -1;
    buf = nb;
    cap = req;
    return 0;
}

static uint32_t effective_biorth_slots_per_bkt(const ScarEngineConfig& c, const ScarBusStateO1* state) {
    uint32_t bslots = (state != nullptr) ? state->biorth_slots : c.biorth_slots;
    uint32_t raw_bb = (state != nullptr) ? state->biorth_buckets : c.biorth_buckets;
    uint32_t bbuckets = (raw_bb > 0u && bslots >= raw_bb) ? raw_bb : 1u;
    return (bslots > 0u) ? (bslots / bbuckets) : 0u;
}

struct ScarMetalWorkspaceLayout {
    size_t off_byte_ids;
    size_t off_hf_raw;
    size_t off_hw_raw;
    size_t off_surprise;
    size_t off_is_break;
    size_t off_batch_pcnts;
    size_t off_pulse_offsets;
    size_t off_byte_to_pulse;
    size_t off_pulse_start_bt;
    size_t off_pulse_len;
    size_t off_pulse_surprise;
    size_t off_pulse_ctrl;
    size_t off_idx_s12;
    size_t off_idx_s2;
    size_t off_tier_counts;
    size_t off_indirect_args;
    size_t off_pulse_hf;
    size_t off_pulse_hw;
    size_t off_pulse_bus;
    size_t off_qkv_in;
    size_t off_qkv_proj;
    size_t off_q_all;
    size_t off_k_all;
    size_t off_v_all;
    size_t off_bet_all;
    size_t off_tri_in;
    size_t off_tri_proj;
    size_t off_flow_cond;
    size_t off_flow_uv;
    size_t off_logits;
    size_t off_probs;
    size_t off_actions;
    size_t off_bio_chol;
    size_t total_bytes;
};

static int scar_metal_compute_ws_layout(
    const ScarEngineConfig& c,
    uint32_t cap_b,
    uint32_t cap_bt,
    uint32_t cap_spb,
    ScarMetalWorkspaceLayout* out_lay
) {
    if (out_lay == nullptr) return -1;
    ScarMetalWorkspaceLayout lay = {};

    uint32_t max_d_fw = (c.d_form > c.d_world) ? c.d_form : c.d_world;
    uint32_t out_qkv  = scar_model_qkv_rows(c.d_key, c.d_bus, c.num_subspaces);
    uint32_t max_cond = scar_model_flow_cond_cols(max_d_fw, c.d_bus);
    size_t max_uv_sz  = 0u;
    if (scar_checked_mul3_sz(2u, (size_t)max_d_fw, (size_t)(c.base_rank > 0u ? c.base_rank : 1u), &max_uv_sz) != 0) {
        return -1;
    }
    if (max_uv_sz < (size_t)max_d_fw) max_uv_sz = (size_t)max_d_fw;

    size_t cur = 0u;
    auto push_bytes = [&](size_t nb, size_t* dst_off) -> bool {
        return scar_checked_add_align64(&cur, nb, dst_off) == 0;
    };
    auto push_mul2 = [&](size_t a, size_t b, size_t* dst_off) -> bool {
        size_t nb = 0u;
        return scar_checked_mul_sz(a, b, &nb) == 0 && push_bytes(nb, dst_off);
    };
    auto push_mul3 = [&](size_t a, size_t b, size_t cc, size_t* dst_off) -> bool {
        size_t nb = 0u;
        return scar_checked_mul3_sz(a, b, cc, &nb) == 0 && push_bytes(nb, dst_off);
    };

    if (!push_mul2((size_t)cap_bt, sizeof(uint8_t),                                    &lay.off_byte_ids) ||
        !push_mul3((size_t)cap_bt, (size_t)c.d_form, sizeof(float),                    &lay.off_hf_raw) ||
        !push_mul3((size_t)cap_bt, (size_t)c.d_world, sizeof(float),                   &lay.off_hw_raw) ||
        !push_mul2((size_t)cap_bt, sizeof(float),                                      &lay.off_surprise) ||
        !push_mul2((size_t)cap_bt, sizeof(uint8_t),                                    &lay.off_is_break) ||
        !push_mul2((size_t)cap_b, sizeof(uint32_t),                                    &lay.off_batch_pcnts) ||
        !push_mul2((size_t)cap_b + 1u, sizeof(uint32_t),                               &lay.off_pulse_offsets) ||
        !push_mul2((size_t)cap_bt, sizeof(uint32_t),                                   &lay.off_byte_to_pulse) ||
        !push_mul2((size_t)cap_bt, sizeof(uint32_t),                                   &lay.off_pulse_start_bt) ||
        !push_mul2((size_t)cap_bt, sizeof(uint32_t),                                   &lay.off_pulse_len) ||
        !push_mul2((size_t)cap_bt, sizeof(float),                                      &lay.off_pulse_surprise) ||
        !push_mul2((size_t)cap_bt, sizeof(uint8_t),                                    &lay.off_pulse_ctrl) ||
        !push_mul2((size_t)cap_bt, sizeof(uint32_t),                                   &lay.off_idx_s12) ||
        !push_mul2((size_t)cap_bt, sizeof(uint32_t),                                   &lay.off_idx_s2) ||
        !push_bytes(16ULL * sizeof(uint32_t),                                          &lay.off_tier_counts) ||
        !push_bytes(8ULL * sizeof(HostIndirectArgs),                                   &lay.off_indirect_args) ||
        !push_mul3((size_t)cap_bt, (size_t)c.d_form, sizeof(float),                    &lay.off_pulse_hf) ||
        !push_mul3((size_t)cap_bt, (size_t)c.d_world, sizeof(float),                   &lay.off_pulse_hw) ||
        !push_mul3((size_t)cap_bt, (size_t)c.d_bus, sizeof(float),                     &lay.off_pulse_bus) ||
        !push_mul3((size_t)cap_bt, (size_t)c.d_form + (size_t)c.d_world, sizeof(float), &lay.off_qkv_in) ||
        !push_mul3((size_t)cap_bt, (size_t)out_qkv, sizeof(float),                     &lay.off_qkv_proj) ||
        !push_mul3((size_t)cap_bt, (size_t)c.d_key, sizeof(float),                     &lay.off_q_all) ||
        !push_mul3((size_t)cap_bt, (size_t)c.d_key, sizeof(float),                     &lay.off_k_all) ||
        !push_mul3((size_t)cap_bt, (size_t)c.d_bus, sizeof(float),                     &lay.off_v_all) ||
        !push_mul3((size_t)cap_bt, (size_t)c.num_subspaces, sizeof(float),             &lay.off_bet_all)) {
        return -1;
    }

    if (c.lean_mode) {
        if (!push_bytes(64ULL, &lay.off_tri_in) || !push_bytes(64ULL, &lay.off_tri_proj)) return -1;
    } else {
        if (!push_mul3((size_t)cap_bt, 3u * (size_t)c.d_world, sizeof(float), &lay.off_tri_in) ||
            !push_mul3((size_t)cap_bt, (size_t)c.d_bus, sizeof(float),        &lay.off_tri_proj)) {
            return -1;
        }
    }

    if (!push_mul3((size_t)cap_bt, (size_t)max_cond, sizeof(float),                    &lay.off_flow_cond) ||
        !push_mul3((size_t)cap_bt, max_uv_sz, sizeof(float),                           &lay.off_flow_uv) ||
        !push_mul3((size_t)cap_bt, (size_t)c.vocab_size, sizeof(float),                &lay.off_logits) ||
        !push_mul3((size_t)cap_bt, (size_t)c.vocab_size, sizeof(float),                &lay.off_probs) ||
        !push_mul2((size_t)cap_bt, sizeof(uint8_t),                                    &lay.off_actions)) {
        return -1;
    }

    size_t bio_chol_bytes = 64ULL;
    if (cap_spb > 64u) {
        uint64_t spb2 = (uint64_t)cap_spb * (uint64_t)cap_spb;
        if (spb2 > (kMetalHardCapBytes / sizeof(float)) ||
            (uint64_t)cap_b > (kMetalHardCapBytes / (spb2 * sizeof(float)))) {
            return -1;
        }
        bio_chol_bytes = (size_t)cap_b * (size_t)spb2 * sizeof(float);
    }
    if (!push_bytes(bio_chol_bytes, &lay.off_bio_chol)) return -1;

    lay.total_bytes = cur;
    *out_lay = lay;
    return 0;
}

static void scar_metal_commit_ws_layout(ScarMetalEngine* eng, const ScarMetalWorkspaceLayout& lay) {
    eng->off_byte_ids       = lay.off_byte_ids;
    eng->off_hf_raw         = lay.off_hf_raw;
    eng->off_hw_raw         = lay.off_hw_raw;
    eng->off_surprise       = lay.off_surprise;
    eng->off_is_break       = lay.off_is_break;
    eng->off_batch_pcnts    = lay.off_batch_pcnts;
    eng->off_pulse_offsets  = lay.off_pulse_offsets;
    eng->off_byte_to_pulse  = lay.off_byte_to_pulse;
    eng->off_pulse_start_bt = lay.off_pulse_start_bt;
    eng->off_pulse_len      = lay.off_pulse_len;
    eng->off_pulse_surprise = lay.off_pulse_surprise;
    eng->off_pulse_ctrl     = lay.off_pulse_ctrl;
    eng->off_idx_s12        = lay.off_idx_s12;
    eng->off_idx_s2         = lay.off_idx_s2;
    eng->off_tier_counts    = lay.off_tier_counts;
    eng->off_indirect_args  = lay.off_indirect_args;
    eng->off_pulse_hf       = lay.off_pulse_hf;
    eng->off_pulse_hw       = lay.off_pulse_hw;
    eng->off_pulse_bus      = lay.off_pulse_bus;
    eng->off_qkv_in         = lay.off_qkv_in;
    eng->off_qkv_proj       = lay.off_qkv_proj;
    eng->off_q_all          = lay.off_q_all;
    eng->off_k_all          = lay.off_k_all;
    eng->off_v_all          = lay.off_v_all;
    eng->off_bet_all        = lay.off_bet_all;
    eng->off_tri_in         = lay.off_tri_in;
    eng->off_tri_proj       = lay.off_tri_proj;
    eng->off_flow_cond      = lay.off_flow_cond;
    eng->off_flow_uv        = lay.off_flow_uv;
    eng->off_logits         = lay.off_logits;
    eng->off_probs          = lay.off_probs;
    eng->off_actions        = lay.off_actions;
    eng->off_bio_chol       = lay.off_bio_chol;
}

static size_t estimate_workspace_bytes(const ScarEngineConfig& c, uint32_t slots_per_bkt, uint32_t cap_b, uint32_t cap_bt) {
    ScarMetalWorkspaceLayout lay = {};
    if (scar_metal_compute_ws_layout(c, cap_b, cap_bt, slots_per_bkt, &lay) != 0) {
        return kMetalHardCapBytes + 1ULL;
    }
    return lay.total_bytes;
}

static int ensure_workspace_capacity(ScarMetalEngine* eng, uint32_t B, uint32_t T_win, uint32_t slots_per_bkt) {
    uint64_t bt64 = (uint64_t)B * (uint64_t)T_win;
    if (bt64 > 0x7FFFFFFFULL) return -1;
    uint32_t bt = (uint32_t)bt64;
    uint32_t need_spb = (slots_per_bkt > 64u) ? slots_per_bkt : 64u;
    if (eng->ws_buf != nil && bt <= eng->ws_cap_bt && B <= eng->ws_cap_b &&
        need_spb <= eng->ws_cap_bio_spb) {
        return 0;
    }
    uint32_t cap_b   = (B > eng->ws_cap_b) ? B : eng->ws_cap_b;
    uint32_t cap_bt  = (bt > eng->ws_cap_bt) ? bt : eng->ws_cap_bt;
    uint32_t cap_spb = (need_spb > eng->ws_cap_bio_spb) ? need_spb : eng->ws_cap_bio_spb;
    if (cap_b == 0) cap_b = 1;
    if (cap_bt < 64) cap_bt = 64;

    /* Transactional layout computation: NEVER mutate live eng->off_* before ceiling + alloc succeed! */
    ScarMetalWorkspaceLayout lay = {};
    if (scar_metal_compute_ws_layout(eng->cfg, cap_b, cap_bt, cap_spb, &lay) != 0) {
        return -1;
    }

    /* Enforce strict 1.5 GiB Mac Unified Memory anti-OOM ceiling on active runtime buffers */
    size_t prev_ws_bytes = (eng->ws_buf != nil) ? (size_t)[eng->ws_buf length] : 0ULL;
    size_t cur_rt_bytes  = scar_metal_runtime_allocated_bytes(eng);
    size_t base_rt_bytes = (cur_rt_bytes > prev_ws_bytes) ? (cur_rt_bytes - prev_ws_bytes) : 0ULL;
    if (lay.total_bytes > kMetalHardCapBytes || base_rt_bytes > (kMetalHardCapBytes - lay.total_bytes)) {
        return -1;
    }

    eng->ws_buf = nil;
    id<MTLBuffer> new_ws = [eng->device newBufferWithLength:(NSUInteger)lay.total_bytes
                                                    options:MTLResourceStorageModeShared];
    if (new_ws == nil) {
        eng->ws_cap_bt      = 0u;
        eng->ws_cap_b       = 0u;
        eng->ws_cap_bio_spb = 0u;
        return -1;
    }
    eng->ws_buf         = new_ws;
    eng->ws_cap_bt      = cap_bt;
    eng->ws_cap_b       = cap_b;
    eng->ws_cap_bio_spb = cap_spb;
    scar_metal_commit_ws_layout(eng, lay);
    return 0;
}

static void bind_sfield_or_zero(
    id<MTLComputeCommandEncoder> enc,
    ScarMetalEngine* eng,
    uint16_t lid,
    NSUInteger buf_idx
) {
    auto it = eng->desc_by_lid.find(lid);
    if (it != eng->desc_by_lid.end() && it->second.byte_len > 0ULL) {
        id<MTLBuffer> wbuf = nil;
        NSUInteger woff = 0u;
        if (scar_metal_zc_resolve(&eng->sfield_zc,
                                  (size_t)it->second.byte_offset,
                                  (size_t)it->second.byte_len,
                                  &wbuf, &woff) == 0 && wbuf != nil) {
            [enc setBuffer:wbuf offset:woff atIndex:buf_idx];
            return;
        }
    }
    [enc setBuffer:eng->zero_pad_buf offset:0 atIndex:buf_idx];
}

static bool encode_e8_ternary_gemm_slice(
    id<MTLComputeCommandEncoder> enc,
    ScarMetalEngine* eng,
    uint16_t lid_e8,
    uint16_t lid_ta,
    uint16_t lid_tb,
    uint32_t row0,
    uint32_t num_rows_o,
    id<MTLBuffer> x_buf,
    size_t x_off,
    id<MTLBuffer> y_buf,
    size_t y_off,
    uint32_t N_max,
    uint32_t use_indirect,
    uint32_t tier_slot,
    bool reuse_prestage = false
) {
    if (tier_slot > 3u) return false;
    auto it_e8 = eng->desc_by_lid.find(lid_e8);
    if (it_e8 == eng->desc_by_lid.end()) return false;
    const ScarTensorDescV9& d_e8 = it_e8->second;
    if (num_rows_o == 0u || row0 > d_e8.rows || num_rows_o > (d_e8.rows - row0) ||
        d_e8.cols == 0u || (d_e8.cols & 63u) != 0u) {
        return false;
    }

    uint32_t r_s = 0u;
    auto it_ta = eng->desc_by_lid.find(lid_ta);
    auto it_tb = eng->desc_by_lid.find(lid_tb);
    if (d_e8.rank > 0u && lid_ta != 0u && lid_tb != 0u &&
        it_ta != eng->desc_by_lid.end() && it_tb != eng->desc_by_lid.end()) {
        r_s = d_e8.rank;
    }

    const size_t e8_row_bytes = (size_t)(d_e8.cols >> 3u);
    const size_t sh_row_bytes = (size_t)(d_e8.cols >> 6u) * sizeof(uint16_t);
    const uint64_t sh_base_rel = scar_op_e8_shells_offset(d_e8.rows, d_e8.cols);
    size_t e8_slice_off_delta = 0u, e8_slice_len = 0u;
    size_t sh_slice_off_delta = 0u, sh_slice_len = 0u;
    if (scar_checked_mul_sz((size_t)row0, e8_row_bytes, &e8_slice_off_delta) != 0 ||
        scar_checked_mul_sz((size_t)num_rows_o, e8_row_bytes, &e8_slice_len) != 0 ||
        scar_checked_mul_sz((size_t)row0, sh_row_bytes, &sh_slice_off_delta) != 0 ||
        scar_checked_mul_sz((size_t)num_rows_o, sh_row_bytes, &sh_slice_len) != 0 ||
        e8_slice_len == 0u || sh_slice_len == 0u ||
        sh_base_rel > d_e8.byte_len ||
        (uint64_t)sh_slice_off_delta > (d_e8.byte_len - sh_base_rel) ||
        (uint64_t)sh_slice_len > (d_e8.byte_len - sh_base_rel - (uint64_t)sh_slice_off_delta)) {
        return false;
    }
    const size_t e8_off = (size_t)d_e8.byte_offset + e8_slice_off_delta;
    const size_t sh_off = (size_t)(d_e8.byte_offset + sh_base_rel) + sh_slice_off_delta;

    id<MTLBuffer> e8_buf = nil;
    NSUInteger    e8_rel = 0u;
    id<MTLBuffer> sh_buf = nil;
    NSUInteger    sh_rel = 0u;
    if (scar_metal_zc_resolve(&eng->sfield_zc, e8_off, e8_slice_len, &e8_buf, &e8_rel) != 0 || e8_buf == nil ||
        scar_metal_zc_resolve(&eng->sfield_zc, sh_off, sh_slice_len, &sh_buf, &sh_rel) != 0 || sh_buf == nil) {
        return false;
    }

    id<MTLBuffer> ta_buf = eng->zero_pad_buf;
    NSUInteger    ta_rel = 0u;
    id<MTLBuffer> tb_buf = eng->zero_pad_buf;
    NSUInteger    tb_rel = 0u;
    if (r_s > 0u) {
        const size_t tb_row_bytes = (size_t)scar_ternary_row_bytes(r_s);
        size_t tb_slice_off_delta = 0u, tb_slice_len = 0u;
        if (scar_checked_mul_sz((size_t)row0, tb_row_bytes, &tb_slice_off_delta) != 0 ||
            scar_checked_mul_sz((size_t)num_rows_o, tb_row_bytes, &tb_slice_len) != 0 ||
            tb_slice_len == 0u ||
            scar_metal_zc_resolve(&eng->sfield_zc, (size_t)it_ta->second.byte_offset, (size_t)it_ta->second.byte_len, &ta_buf, &ta_rel) != 0 ||
            scar_metal_zc_resolve(&eng->sfield_zc, (size_t)it_tb->second.byte_offset + tb_slice_off_delta, tb_slice_len, &tb_buf, &tb_rel) != 0 ||
            ta_buf == nil || tb_buf == nil) {
            return false;
        }
    }

    HostGemmParams gp = {};
    gp.N_max        = N_max;
    gp.O            = num_rows_o;
    gp.I            = d_e8.cols;
    gp.r_s          = r_s;
    gp.tau_base     = d_e8.tau_base;
    gp.gamma_scar   = d_e8.gamma_scar;
    gp.use_indirect = use_indirect;
    gp.tier_slot    = tier_slot;

    const uint32_t n_grid_x = (N_max > 0u) ? N_max : 1u;
    const uint32_t max_o_tiles = (num_rows_o + (SCAR_METAL_GEMM_O_TILE_ROWS - 1u)) / SCAR_METAL_GEMM_O_TILE_ROWS;
    /* Wave 6B: Remove obsolete 256-TG cap so s_yacc[256] stays active across unlimited output tiles (<= 65535)! */
    uint32_t o_tiles = 1u;
    if ((tier_slot == 0u || n_grid_x <= SCAR_METAL_GEMM_DIRECT_N_MAX) && max_o_tiles > 1u) {
        o_tiles = (max_o_tiles <= SCAR_METAL_GEMM_MAX_O_TILES) ? max_o_tiles : SCAR_METAL_GEMM_MAX_O_TILES;
    }

    id<MTLBuffer> idx_buf = (tier_slot == 0u) ? eng->zero_pad_buf : eng->ws_buf;
    NSUInteger    idx_off = (tier_slot == 0u) ? 0u : (NSUInteger)((tier_slot == 2u) ? eng->off_idx_s2 : eng->off_idx_s12);
    id<MTLBuffer> tc_buf  = (tier_slot == 0u) ? eng->zero_pad_buf : eng->ws_buf;
    NSUInteger    tc_off  = (tier_slot == 0u) ? 0u : (NSUInteger)eng->off_tier_counts;

    const bool can_prestage = (o_tiles > 1u) &&
                              (max_o_tiles <= SCAR_METAL_GEMM_MAX_O_TILES) &&
                              (eng->gemm_pre_buf != nil) &&
                              (eng->pso_e8_gemm_prestage != nil) &&
                              (eng->pso_e8_gemm_pre != nil) &&
                              (n_grid_x <= eng->gemm_pre_max_n) &&
                              (d_e8.cols <= eng->gemm_pre_max_i) &&
                              (r_s <= eng->gemm_pre_max_rs);

    if (can_prestage) {
        if (!reuse_prestage) {
            const NSUInteger pre_tg = scar_metal_clamped_tg_256(eng->pso_e8_gemm_prestage);
            [enc setComputePipelineState:eng->pso_e8_gemm_prestage];
            [enc setBytes:&gp length:sizeof(gp) atIndex:0];
            [enc setBuffer:x_buf offset:(NSUInteger)x_off atIndex:1];
            [enc setBuffer:ta_buf offset:ta_rel atIndex:2];
            [enc setBuffer:eng->signs64_buf offset:0 atIndex:3];
            [enc setBuffer:idx_buf offset:idx_off atIndex:4];
            [enc setBuffer:tc_buf offset:tc_off atIndex:5];
            [enc setBuffer:eng->gemm_pre_buf offset:(NSUInteger)eng->gemm_pre_off_meta atIndex:6];
            [enc setBuffer:eng->gemm_pre_buf offset:(NSUInteger)eng->gemm_pre_off_xrot atIndex:7];
            [enc setBuffer:eng->gemm_pre_buf offset:(NSUInteger)eng->gemm_pre_off_blk_sc atIndex:8];
            [enc setBuffer:eng->gemm_pre_buf offset:(NSUInteger)eng->gemm_pre_off_ztern atIndex:9];
            if (tier_slot == 0u) {
                [enc dispatchThreadgroups:MTLSizeMake(n_grid_x, 1u, 1u)
                    threadsPerThreadgroup:MTLSizeMake(pre_tg, 1u, 1u)];
            } else {
                const uint32_t ind_slot = (tier_slot == 3u) ? 0u : tier_slot;
                const size_t ind_off = eng->off_indirect_args + (size_t)ind_slot * sizeof(HostIndirectArgs);
                [enc dispatchThreadgroupsWithIndirectBuffer:eng->ws_buf
                                       indirectBufferOffset:(NSUInteger)ind_off
                                      threadsPerThreadgroup:MTLSizeMake(pre_tg, 1u, 1u)];
            }
        }

        const NSUInteger cons_tg = scar_metal_clamped_tg_256(eng->pso_e8_gemm_pre);
        [enc setComputePipelineState:eng->pso_e8_gemm_pre];
        [enc setBytes:&gp length:sizeof(gp) atIndex:0];
        [enc setBuffer:eng->gemm_pre_buf offset:(NSUInteger)eng->gemm_pre_off_meta atIndex:1];
        [enc setBuffer:eng->gemm_pre_buf offset:(NSUInteger)eng->gemm_pre_off_xrot atIndex:2];
        [enc setBuffer:eng->gemm_pre_buf offset:(NSUInteger)eng->gemm_pre_off_blk_sc atIndex:3];
        [enc setBuffer:eng->gemm_pre_buf offset:(NSUInteger)eng->gemm_pre_off_ztern atIndex:4];
        [enc setBuffer:e8_buf offset:e8_rel atIndex:5];
        [enc setBuffer:tb_buf offset:tb_rel atIndex:6];
        [enc setBuffer:eng->lut_e8_buf offset:0 atIndex:7];
        [enc setBuffer:idx_buf offset:idx_off atIndex:8];
        [enc setBuffer:tc_buf offset:tc_off atIndex:9];
        [enc setBuffer:y_buf offset:(NSUInteger)y_off atIndex:10];
        [enc setBuffer:sh_buf offset:sh_rel atIndex:11];
        [enc dispatchThreadgroups:MTLSizeMake(n_grid_x, o_tiles, 1u)
            threadsPerThreadgroup:MTLSizeMake(cons_tg, 1u, 1u)];
        return true;
    }

    const NSUInteger gemm_tg = scar_metal_clamped_tg_256(eng->pso_e8_ternary_gemm);
    [enc setComputePipelineState:eng->pso_e8_ternary_gemm];
    [enc setBytes:&gp length:sizeof(gp) atIndex:0];
    [enc setBuffer:x_buf offset:(NSUInteger)x_off atIndex:1];
    [enc setBuffer:e8_buf offset:e8_rel atIndex:2];
    [enc setBuffer:ta_buf offset:ta_rel atIndex:3];
    [enc setBuffer:tb_buf offset:tb_rel atIndex:4];
    [enc setBuffer:eng->signs64_buf offset:0 atIndex:5];
    [enc setBuffer:eng->lut_e8_buf offset:0 atIndex:6];
    [enc setBuffer:idx_buf offset:idx_off atIndex:7];
    [enc setBuffer:tc_buf offset:tc_off atIndex:8];
    [enc setBuffer:y_buf offset:(NSUInteger)y_off atIndex:9];
    [enc setBuffer:sh_buf offset:sh_rel atIndex:10];

    if (tier_slot == 0u || o_tiles > 1u) {
        [enc dispatchThreadgroups:MTLSizeMake(n_grid_x, o_tiles, 1u)
            threadsPerThreadgroup:MTLSizeMake(gemm_tg, 1u, 1u)];
    } else {
        const uint32_t ind_slot = (tier_slot == 3u) ? 0u : tier_slot;
        const size_t ind_off = eng->off_indirect_args + (size_t)ind_slot * sizeof(HostIndirectArgs);
        [enc dispatchThreadgroupsWithIndirectBuffer:eng->ws_buf
                               indirectBufferOffset:(NSUInteger)ind_off
                              threadsPerThreadgroup:MTLSizeMake(gemm_tg, 1u, 1u)];
    }
    return false;
}

static void encode_e8_ternary_gemm(
    id<MTLComputeCommandEncoder> enc,
    ScarMetalEngine* eng,
    uint16_t lid_e8,
    uint16_t lid_ta,
    uint16_t lid_tb,
    id<MTLBuffer> x_buf,
    size_t x_off,
    id<MTLBuffer> y_buf,
    size_t y_off,
    uint32_t N_max,
    uint32_t use_indirect,
    uint32_t tier_slot
) {
    auto it_e8 = eng->desc_by_lid.find(lid_e8);
    if (it_e8 == eng->desc_by_lid.end()) return;
    encode_e8_ternary_gemm_slice(
        enc, eng, lid_e8, lid_ta, lid_tb, 0u, it_e8->second.rows,
        x_buf, x_off, y_buf, y_off, N_max, use_indirect, tier_slot
    );
}

static inline void capture_uscar_verified_state(
    ScarMetalEngine* eng,
    const UScarHeaderV2& hdr,
    bool have_stat,
    const struct stat* ust
) {
    eng->uscar_hdr = hdr;
    eng->uscar_verified_hdr = hdr;
    const uint8_t* ubase = static_cast<const uint8_t*>(eng->uscar_zc.mmap_ptr);
    uint32_t mcrc = 0u;
    if (have_stat && ust != nullptr && ust->st_size >= 0 && ubase != nullptr &&
        uscar_v2_compute_struct_meta_crc(ubase, eng->uscar_zc.file_len, &hdr, &mcrc) == 0) {
        eng->uscar_verified_valid      = 1;
        eng->uscar_verified_meta_crc32 = mcrc;
        eng->uscar_verified_ino        = (uint64_t)ust->st_ino;
        eng->uscar_verified_size       = (size_t)ust->st_size;
        eng->uscar_verified_mtime_sec  = (int64_t)ust->st_mtimespec.tv_sec;
        eng->uscar_verified_mtime_nsec = (int64_t)ust->st_mtimespec.tv_nsec;
        eng->uscar_verified_ctime_sec  = (int64_t)ust->st_ctimespec.tv_sec;
        eng->uscar_verified_ctime_nsec = (int64_t)ust->st_ctimespec.tv_nsec;
    } else {
        eng->uscar_verified_valid      = 0;
        eng->uscar_verified_meta_crc32 = 0u;
    }
}

static bool refresh_live_uscar_header(ScarMetalEngine* eng) {
    if (!eng || !eng->has_uscar || eng->uscar_zc.mmap_ptr == nullptr ||
        eng->uscar_zc.file_len < sizeof(UScarHeaderV2)) {
        return false;
    }
    struct stat ust;
    bool have_stat = false;
    if (eng->uscar_zc.fd >= 0) {
        if (::fstat(eng->uscar_zc.fd, &ust) != 0 ||
            ust.st_size < 0 ||
            (size_t)ust.st_size < eng->uscar_zc.file_len) {
            eng->uscar_verified_valid = 0;
            return false;
        }
        have_stat = true;
    }
    const uint8_t* ubase = static_cast<const uint8_t*>(eng->uscar_zc.mmap_ptr);
    UScarHeaderV2 live_hdr;
    /* Law-1 zero-trust verification (unified O(active) meta+active-slot CRC32 with PoC Metal):
     * 1. Always verify 64B header magic/version/hdr_crc32 & dims (< 0.5 us).
     * 2. If num_cartridges == 0u, Metal never binds/reads payload bytes.
     * 3. If num_cartridges > 0u and fstat (ino, size, mtime, ctime) + 64B header match our last
     *    full-bytes verification, verify O(active) uscar_v2_compute_struct_meta_crc (covering
     *    dir[], metas[], centroid_e8, self_gain/slot_meta_ids, active poles/duals & active slot_crc32)
     *    so live un-msynced MAP_SHARED tampering is caught fail-closed without scanning idle payload bytes.
     * 4. On ANY live RRR mint, GDPR 0x00 wipe, or header/stat change, run full uscar_v2_verify_full_bytes. */
    if (uscar_v2_verify_header_crc_bytes(ubase, eng->uscar_zc.file_len, &live_hdr) != 0 ||
        live_hdr.d_world != eng->cfg.d_world ||
        live_hdr.d_bus != eng->cfg.d_bus) {
        eng->uscar_verified_valid = 0;
        return false;
    }
    if (live_hdr.num_cartridges == 0u) {
        eng->uscar_hdr = live_hdr;
        eng->uscar_verified_valid = 0;
        return true;
    }
    if (have_stat && eng->uscar_verified_valid != 0 &&
        memcmp(&live_hdr, &eng->uscar_verified_hdr, sizeof(UScarHeaderV2)) == 0 &&
        (uint64_t)ust.st_ino == eng->uscar_verified_ino &&
        (size_t)ust.st_size == eng->uscar_verified_size &&
        (int64_t)ust.st_mtimespec.tv_sec == eng->uscar_verified_mtime_sec &&
        (int64_t)ust.st_mtimespec.tv_nsec == eng->uscar_verified_mtime_nsec &&
        (int64_t)ust.st_ctimespec.tv_sec == eng->uscar_verified_ctime_sec &&
        (int64_t)ust.st_ctimespec.tv_nsec == eng->uscar_verified_ctime_nsec) {
        uint32_t live_mcrc = 0u;
        if (uscar_v2_compute_struct_meta_crc(ubase, eng->uscar_zc.file_len, &live_hdr, &live_mcrc) == 0 &&
            live_mcrc == eng->uscar_verified_meta_crc32) {
            eng->uscar_hdr = live_hdr;
            return true;
        }
        eng->uscar_verified_valid = 0;
        return false;
    }
    if (verify_uscar_v2_header_and_bounds(ubase, eng->uscar_zc.file_len, &live_hdr) &&
        live_hdr.d_world == eng->cfg.d_world &&
        live_hdr.d_bus == eng->cfg.d_bus) {
        capture_uscar_verified_state(eng, live_hdr, have_stat, &ust);
        return true;
    }
    eng->uscar_verified_valid = 0;
    return false;
}

namespace {

static bool titan_build_psos(id<MTLDevice> dev, id<MTLLibrary> lib, TitanMetalPsos* out) {
    if (dev == nil || lib == nil || out == nullptr) return false;
    out->pso_frontend_waves       = scar_metal_make_pso_common(dev, lib, "k_frontend_waves", "ScarMetalEngine");
    out->pso_frontend_reflex      = scar_metal_make_pso_common(dev, lib, "k_frontend_reflex_surprise", "ScarMetalEngine");
    out->pso_f2_scan_batch        = scar_metal_make_pso_common(dev, lib, "k_f2_scan_boundaries_per_batch", "ScarMetalEngine");
    out->pso_f2_csr_partition     = scar_metal_make_pso_common(dev, lib, "k_f2_csr_offsets_and_map", "ScarMetalEngine");
    out->pso_f2_pool_pulses       = scar_metal_make_pso_common(dev, lib, "k_f2_pool_compacted_pulses", "ScarMetalEngine");
    out->pso_e8_ternary_gemm      = scar_metal_make_pso_common(dev, lib, "k_e8_fwht64_ternary_gemm", "ScarMetalEngine");
    out->pso_e8_gemm_prestage     = scar_metal_make_pso_common(dev, lib, "k_e8_fwht64_gemm_prestage", "ScarMetalEngine");
    out->pso_e8_gemm_pre          = scar_metal_make_pso_common(dev, lib, "k_e8_fwht64_ternary_gemm_pre", "ScarMetalEngine");
    out->pso_pack_qkv_in          = scar_metal_make_pso_common(dev, lib, "k_pack_qkv_in_indirect", "ScarMetalEngine");
    out->pso_bus_prep_qkv_tri     = scar_metal_make_pso_common(dev, lib, "k_bus_prep_qkv_and_tricompass", "ScarMetalEngine");
    out->pso_scache_bus_scan      = scar_metal_make_pso_common(dev, lib, "k_scache_bus_o1_scan", "ScarMetalEngine");
    out->pso_scache_mh_inner_scan = scar_metal_make_pso_common(dev, lib, "k_scache_mh_inner_wy_scan", "ScarMetalEngine");
    out->pso_uscar_query          = scar_metal_make_pso_common(dev, lib, "k_uscar_v2_query_o1", "ScarMetalEngine");
    out->pso_prep_flow_cond       = scar_metal_make_pso_common(dev, lib, "k_prep_flow_cond_indirect", "ScarMetalEngine");
    out->pso_cayley_mos_step      = scar_metal_make_pso_common(dev, lib, "k_cayley_mos_schur_strang_indirect", "ScarMetalEngine");
    out->pso_harmonic_mixer       = scar_metal_make_pso_common(dev, lib, "k_fwht64_block_cayley_mixer_indirect", "ScarMetalEngine");
    out->pso_update_recent        = scar_metal_make_pso_common(dev, lib, "k_update_recent_bytes", "ScarMetalEngine");
    out->pso_head_tsallis15       = scar_metal_make_pso_common(dev, lib, "k_head_tsallis15_readout", "ScarMetalEngine");
    out->pso_p3d_init             = scar_metal_make_pso_common(dev, lib, "k_point_flow_3d_init", "ScarMetalEngine");
    out->pso_p3d_prep             = scar_metal_make_pso_common(dev, lib, "k_point_flow_3d_prep", "ScarMetalEngine");
    out->pso_p3d_step             = scar_metal_make_pso_common(dev, lib, "k_point_flow_3d_step", "ScarMetalEngine");
    out->pso_gj_wave_goldenslice  = scar_metal_make_pso_common(dev, lib, "k_gj_wave_goldenslice", "ScarMetalEngine");
    out->pso_gj_scache_ro_dkey    = scar_metal_make_pso_common(dev, lib, "k_gj_scache_ro_dkey", "ScarMetalEngine");
    out->pso_gj_cayley_step       = scar_metal_make_pso_common(dev, lib, "k_gj_cayley_step", "ScarMetalEngine");
    out->pso_gj_readout_step      = scar_metal_make_pso_common(dev, lib, "k_gj_readout_step", "ScarMetalEngine");
    out->pso_gj_seed_broadcast    = scar_metal_make_pso_common(dev, lib, "k_gj_seed_broadcast", "ScarMetalEngine");
    return (out->pso_frontend_waves && out->pso_frontend_reflex && out->pso_f2_scan_batch &&
            out->pso_f2_csr_partition && out->pso_f2_pool_pulses && out->pso_e8_ternary_gemm &&
            out->pso_e8_gemm_prestage && out->pso_e8_gemm_pre &&
            out->pso_pack_qkv_in && out->pso_bus_prep_qkv_tri && out->pso_scache_bus_scan && out->pso_scache_mh_inner_scan &&
            out->pso_uscar_query && out->pso_prep_flow_cond && out->pso_cayley_mos_step &&
            out->pso_harmonic_mixer && out->pso_update_recent && out->pso_head_tsallis15 &&
            out->pso_p3d_init && out->pso_p3d_prep && out->pso_p3d_step &&
            out->pso_gj_wave_goldenslice && out->pso_gj_scache_ro_dkey &&
            out->pso_gj_cayley_step && out->pso_gj_readout_step && out->pso_gj_seed_broadcast);
}

struct TitanMetalSharedCtx {
    id<MTLDevice>       device  = nil;
    id<MTLCommandQueue> queue   = nil;
    id<MTLLibrary>      lib     = nil;
    TitanMetalPsos      psos;
    int                 init_rc = 0; /* 0 = OK, -2 = no device, -3 = queue/lib fail, -12 = PSO fail */
};

/* Immortal process-wide shared Metal device/queue/AOT library/26 PSOs (Wave D1; mirrors Qw4MetalSharedCtx).
 * Bypassed automatically whenever scar_metal_has_loader_env_override() != 0 so runtime JIT/path overrides work. */
static const TitanMetalSharedCtx* titan_get_shared_metal_ctx(void) {
    static TitanMetalSharedCtx* g_ctx = nullptr;
    static dispatch_once_t g_once;
    dispatch_once(&g_once, ^{
        @autoreleasepool {
            TitanMetalSharedCtx* c = new (std::nothrow) TitanMetalSharedCtx();
            if (!c) return;
            c->device = MTLCreateSystemDefaultDevice();
            if (c->device == nil) {
                c->init_rc = -2;
                g_ctx = c;
                return;
            }
            c->queue = [c->device newCommandQueue];
            c->lib   = (c->queue != nil) ? load_scar_metal_library(c->device) : nil;
            if (c->queue == nil || c->lib == nil) {
                c->init_rc = -3;
                g_ctx = c;
                return;
            }
            if (!titan_build_psos(c->device, c->lib, &c->psos)) {
                c->init_rc = -12;
                g_ctx = c;
                return;
            }
            c->init_rc = 0;
            g_ctx = c;
        }
    });
    return g_ctx;
}

} /* anonymous namespace */

/* ============================================================================
 * 3. Exported C ABI Entrypoints (scar_api.h § 3)
 * ============================================================================ */

extern "C" {

int scar_metal_engine_load_zero_copy(
    const char* sfield_path,
    const char* uscar_path,
    ScarMetalEngine** out_eng
) {
    if (!sfield_path || !out_eng) return -1;
    *out_eng = nullptr;

    @autoreleasepool {
        const bool bypass_shared = (scar_metal_has_loader_env_override() != 0);
        const TitanMetalSharedCtx* sctx = nullptr;
        id<MTLDevice> dev = nil;
        id<MTLCommandQueue> queue = nil;
        id<MTLLibrary> lib = nil;
        if (!bypass_shared) {
            sctx = titan_get_shared_metal_ctx();
            if (!sctx || sctx->init_rc == -2) return -2;
            if (sctx->init_rc == -3) return -3;
            dev   = sctx->device;
            queue = sctx->queue;
            lib   = sctx->lib;
        } else {
            dev = MTLCreateSystemDefaultDevice();
            if (dev == nil) return -2;
            queue = [dev newCommandQueue];
            lib   = (queue != nil) ? load_scar_metal_library(dev) : nil;
            if (queue == nil || lib == nil) return -3;
        }

        ScarMetalEngine* eng = new ScarMetalEngine();
        eng->device = dev;
        eng->queue  = queue;
        eng->lib    = lib;

        if (scar_metal_zc_mmap_open(sfield_path, /*prefer_shared_map=*/false, &eng->sfield_zc) != 0) {
            delete eng;
            return -4;
        }
        const uint8_t* base = static_cast<const uint8_t*>(eng->sfield_zc.mmap_ptr);
        const int rc_v9 = scar_sfield_v9_verify_layout_bytes_ex(base, eng->sfield_zc.file_len, 1);
        if (rc_v9 == -5 || rc_v9 == -6 || rc_v9 == -7 || rc_v9 == -8) {
            scar_metal_engine_free(eng);
            return rc_v9;
        }

        memcpy(&eng->hdr, base, sizeof(ScarFieldHeaderV9));
        const ScarTensorDescV9* descs = reinterpret_cast<const ScarTensorDescV9*>(base + eng->hdr.desc_offset);
        const int rc_ext = scar_sfield_v9_extract_config_and_core_f32(
            base, eng->sfield_zc.file_len, &eng->hdr, descs, eng->hdr.num_descriptors,
            nullptr, 1u, SCAR_METAL_MAX_MODEL_DIM, SCAR_METAL_MAX_MODEL_DIM, &eng->cfg, nullptr
        );
        if (rc_ext != 0) {
            scar_metal_engine_free(eng);
            return rc_ext;
        }
        if (rc_v9 != 0) {
            scar_metal_engine_free(eng);
            return rc_v9;
        }

        for (uint32_t i = 0; i < eng->hdr.num_descriptors; ++i) {
            ScarTensorDescV9 td;
            memcpy(&td, descs + i, sizeof(td));
            eng->desc_by_lid[td.layer_id] = td;
        }

        const uint32_t is_lean_hdr = (eng->hdr.flags & SCAR_SFIELD_FLAG_LEAN_CORE) ? 1u : 0u;
        const uint32_t df = eng->cfg.d_form;
        const uint32_t dw = eng->cfg.d_world;
        const uint32_t db = eng->cfg.d_bus;
        const uint32_t dk = eng->cfg.d_key;
        const uint32_t M  = eng->cfg.num_cycles;
        const uint32_t G  = eng->cfg.num_subspaces;

        auto check_e8_and_tern = [&](uint16_t lid_e8, uint16_t lid_ta, uint16_t lid_tb,
                                     uint32_t min_rows, uint32_t min_cols, bool required) -> bool {
            return scar_sfield_v9_validate_e8_scar_op(
                base, eng->sfield_zc.file_len, descs, eng->hdr.num_descriptors,
                lid_e8, lid_ta, lid_tb,
                min_rows, 0u, min_cols, 0u,
                eng->cfg.scar_rank, required ? 1 : 0, 1,
                nullptr, nullptr, nullptr
            ) == 0;
        };

        /* Core E8+ternary operators & optional auxiliary/3D E8 validation */
        const uint32_t max_qkv_rows = scar_model_qkv_rows(dk, db, G);
        if (!check_e8_and_tern((uint16_t)SCAR_LID_BUS_QKV_E8, (uint16_t)SCAR_LID_BUS_QKV_TERN_A, (uint16_t)SCAR_LID_BUS_QKV_TERN_B,
                               2u * dk + db + G, df + dw, true)) {
            scar_metal_engine_free(eng);
            return -9;
        }
        {
            const ScarTensorDescV9& d_qkv = eng->desc_by_lid.at((uint16_t)SCAR_LID_BUS_QKV_E8);
            if (d_qkv.rows > max_qkv_rows || d_qkv.cols > (df + dw) ||
                d_qkv.rank != eng->cfg.scar_rank) { /* V5-02: hdr.scar_rank must match descriptor rank */
                scar_metal_engine_free(eng);
                return -9;
            }
        }

        const bool req_aux = (is_lean_hdr == 0u);
        if (!check_e8_and_tern((uint16_t)SCAR_LID_TRI_COMPASS_E8, (uint16_t)SCAR_LID_TRI_COMPASS_TERN_A, (uint16_t)SCAR_LID_TRI_COMPASS_TERN_B,
                               db, 3u * dw, req_aux)) {
            scar_metal_engine_free(eng);
            return -9;
        }
        {
            auto it_tri = eng->desc_by_lid.find((uint16_t)SCAR_LID_TRI_COMPASS_E8);
            if (it_tri != eng->desc_by_lid.end() &&
                (it_tri->second.rows > db || it_tri->second.cols > (3u * dw))) {
                scar_metal_engine_free(eng);
                return -9;
            }
        }

        if (eng->cfg.enable_point_3d != 0u) {
            if (!check_e8_and_tern((uint16_t)SCAR_LID_POINT3D_VEL_E8, (uint16_t)SCAR_LID_POINT3D_VEL_TA, (uint16_t)SCAR_LID_POINT3D_VEL_TB, 64u, dw + 64u, true)) {
                scar_metal_engine_free(eng);
                return -9;
            }
            const ScarTensorDescV9& d_p3v = eng->desc_by_lid.at((uint16_t)SCAR_LID_POINT3D_VEL_E8);
            if (d_p3v.rows != 64u || d_p3v.cols != (dw + 64u) ||
                (d_p3v.rank != 0u && d_p3v.rank != eng->cfg.scar_rank)) {
                scar_metal_engine_free(eng);
                return -9;
            }
        }

        /* Validate all cycles m = 0..M-1 FLOW_F / FLOW_W / MIX_* / optional CYCLE_MEM_QKV descriptors */
        const uint32_t max_ff_cols = scar_model_flow_cond_cols(dw, db);
        const uint32_t max_fw_cols = scar_model_flow_cond_cols(df, db);
        uint32_t inner_mem_seen = 0u;
        for (uint32_t m = 0u; m < M; ++m) {
            if (!check_e8_and_tern((uint16_t)SCAR_LID_FLOW_F_E8(m), (uint16_t)SCAR_LID_FLOW_F_TA(m), (uint16_t)SCAR_LID_FLOW_F_TB(m),
                                   2u * df, dw + db + 4u, true) ||
                !check_e8_and_tern((uint16_t)SCAR_LID_FLOW_W_E8(m), (uint16_t)SCAR_LID_FLOW_W_TA(m), (uint16_t)SCAR_LID_FLOW_W_TB(m),
                                   2u * dw, df + db + 4u, true)) {
                scar_metal_engine_free(eng);
                return -9;
            }
            if (req_aux) {
                if (!check_e8_and_tern((uint16_t)SCAR_LID_MIX_W_E8(m), (uint16_t)SCAR_LID_MIX_W_TA(m), (uint16_t)SCAR_LID_MIX_W_TB(m), dw, df + db, true) ||
                    !check_e8_and_tern((uint16_t)SCAR_LID_MIX_F_E8(m), (uint16_t)SCAR_LID_MIX_F_TA(m), (uint16_t)SCAR_LID_MIX_F_TB(m), df, dw + db, true)) {
                    scar_metal_engine_free(eng);
                    return -9;
                }
            } else if (eng->desc_by_lid.count((uint16_t)SCAR_LID_MIX_W_E8(m)) > 0u ||
                       eng->desc_by_lid.count((uint16_t)SCAR_LID_MIX_W_TA(m)) > 0u ||
                       eng->desc_by_lid.count((uint16_t)SCAR_LID_MIX_W_TB(m)) > 0u ||
                       eng->desc_by_lid.count((uint16_t)SCAR_LID_MIX_F_E8(m)) > 0u ||
                       eng->desc_by_lid.count((uint16_t)SCAR_LID_MIX_F_TA(m)) > 0u ||
                       eng->desc_by_lid.count((uint16_t)SCAR_LID_MIX_F_TB(m)) > 0u) {
                scar_metal_engine_free(eng);
                return -9;
            }
            const ScarTensorDescV9& d_ff = eng->desc_by_lid.at((uint16_t)SCAR_LID_FLOW_F_E8(m));
            const ScarTensorDescV9& d_fw = eng->desc_by_lid.at((uint16_t)SCAR_LID_FLOW_W_E8(m));
            if (d_ff.cols > max_ff_cols || d_fw.cols > max_fw_cols ||
                (d_ff.rows % (2u * df)) != 0u || (d_fw.rows % (2u * dw)) != 0u ||
                d_ff.rank != eng->cfg.scar_rank || d_fw.rank != eng->cfg.scar_rank) { /* V5-02 */
                scar_metal_engine_free(eng);
                return -9;
            }
            auto it_mw = eng->desc_by_lid.find((uint16_t)SCAR_LID_MIX_W_E8(m));
            if (it_mw != eng->desc_by_lid.end() &&
                (it_mw->second.rows > dw || it_mw->second.cols > (df + db) ||
                 (it_mw->second.rank != 0u && it_mw->second.rank != eng->cfg.scar_rank))) {
                scar_metal_engine_free(eng);
                return -9;
            }
            auto it_mf = eng->desc_by_lid.find((uint16_t)SCAR_LID_MIX_F_E8(m));
            if (it_mf != eng->desc_by_lid.end() &&
                (it_mf->second.rows > df || it_mf->second.cols > (dw + db) ||
                 (it_mf->second.rank != 0u && it_mf->second.rank != eng->cfg.scar_rank))) {
                scar_metal_engine_free(eng);
                return -9;
            }
            uint32_t rb_f = d_ff.rows / (2u * df);
            uint32_t rb_w = d_fw.rows / (2u * dw);
            if (rb_f == 0u || rb_f != rb_w) {
                scar_metal_engine_free(eng);
                return -9;
            }
            if (m == 0u) eng->cfg.base_rank = rb_f;
            else if (rb_f != eng->cfg.base_rank) {
                scar_metal_engine_free(eng);
                return -9;
            }
            if (m > 0u && eng->desc_by_lid.count((uint16_t)SCAR_LID_CYCLE_MEM_QKV_E8(m)) > 0u) {
                if (eng->cfg.enable_scache_mh == 0u ||
                    !check_e8_and_tern(
                        (uint16_t)SCAR_LID_CYCLE_MEM_QKV_E8(m),
                        (uint16_t)SCAR_LID_CYCLE_MEM_QKV_TA(m),
                        (uint16_t)SCAR_LID_CYCLE_MEM_QKV_TB(m),
                        2u * dk + db + eng->cfg.num_subspaces, df + dw, true)) {
                    scar_metal_engine_free(eng);
                    return -9;
                }
                const ScarTensorDescV9& d_mq = eng->desc_by_lid.at((uint16_t)SCAR_LID_CYCLE_MEM_QKV_E8(m));
                if (d_mq.cols != df + dw ||
                    d_mq.rows > scar_model_qkv_rows(dk, db, eng->cfg.num_subspaces) ||
                    d_mq.rank != eng->cfg.scar_rank) {
                    scar_metal_engine_free(eng);
                    return -9;
                }
                ++inner_mem_seen;
            }
        }
        if (1u + inner_mem_seen != eng->cfg.num_mem_stages) {
            scar_metal_engine_free(eng);
            return -9;
        }

        /* Complete 5-descriptor MoS validation across all cycles m = 0..M-1 (BUG-30) */
        if (scar_sfield_v9_reconcile_mos_presence(
                descs, eng->hdr.num_descriptors, M, eng->hdr.flags,
                &eng->cfg.num_mos_experts, &eng->cfg.mos_rank) != 0) {
            scar_metal_engine_free(eng);
            return -9;
        }
        if (eng->cfg.num_mos_experts > 0u) {
            const uint32_t E = eng->cfg.num_mos_experts;
            uint32_t expected_rm = 0u;
            for (uint32_t m = 0u; m < M; ++m) {
                uint32_t rm_f = 0u, rm_w = 0u;
                if (scar_sfield_v9_validate_mos_bank(
                        base, eng->sfield_zc.file_len, descs, eng->hdr.num_descriptors,
                        (uint16_t)SCAR_LID_FLOW_F_MOS_P(m), (uint16_t)SCAR_LID_FLOW_F_MOS_KG(m),
                        (uint16_t)SCAR_LID_FLOW_F_MOS_U(m), (uint16_t)SCAR_LID_FLOW_F_MOS_A(m),
                        (uint16_t)SCAR_LID_FLOW_F_MOS_B(m),
                        E, dw, dw + db, df, &rm_f, nullptr, nullptr, nullptr, nullptr, nullptr) != 0 ||
                    scar_sfield_v9_validate_mos_bank(
                        base, eng->sfield_zc.file_len, descs, eng->hdr.num_descriptors,
                        (uint16_t)SCAR_LID_FLOW_W_MOS_P(m), (uint16_t)SCAR_LID_FLOW_W_MOS_KG(m),
                        (uint16_t)SCAR_LID_FLOW_W_MOS_U(m), (uint16_t)SCAR_LID_FLOW_W_MOS_A(m),
                        (uint16_t)SCAR_LID_FLOW_W_MOS_B(m),
                        E, df, df + db, dw, &rm_w, nullptr, nullptr, nullptr, nullptr, nullptr) != 0 ||
                    rm_f != rm_w) {
                    scar_metal_engine_free(eng);
                    return -9;
                }
                if (m == 0u) expected_rm = rm_f;
                else if (rm_f != expected_rm) {
                    scar_metal_engine_free(eng);
                    return -9;
                }
            }
            eng->cfg.mos_rank = expected_rm;
        }

        uint32_t eff_mos_k = 0u;
        if (eng->cfg.num_mos_experts > 0u && eng->cfg.mos_rank > 0u) {
            if (eng->cfg.mos_top_k > SCAR_MOS_MAX_TOPK) eng->cfg.mos_top_k = SCAR_MOS_MAX_TOPK;
            if (eng->cfg.mos_top_k == 0u) {
                scar_metal_engine_free(eng);
                return -9;
            }
            eff_mos_k = (eng->cfg.mos_top_k < eng->cfg.num_mos_experts)
                ? eng->cfg.mos_top_k
                : eng->cfg.num_mos_experts;
            eng->cfg.mos_top_k = eff_mos_k;
        }
        const uint64_t max_r_tot = (uint64_t)eng->cfg.base_rank + (uint64_t)eff_mos_k * (uint64_t)eng->cfg.mos_rank;
        if (eng->cfg.base_rank > 48u || max_r_tot > 64ULL) {
            scar_metal_engine_free(eng);
            return -9;
        }

        /* Wave 6B: Attach 16 KiB-aligned Multi-Window Zero-Copy MTLBuffers <= min(maxBufferLength/2, 2 GiB)
         * after Law-1 descriptor validation so NO tensor is ever split across window boundaries! */
        std::vector<ScarMetalZcSpan> sf_spans;
        sf_spans.reserve(eng->desc_by_lid.size());
        uint32_t max_e8_i  = 0u;
        uint32_t max_e8_rs = 0u;
        for (const auto& kv : eng->desc_by_lid) {
            const ScarTensorDescV9& td = kv.second;
            if (td.byte_len > 0ULL) {
                sf_spans.push_back({(size_t)td.byte_offset, (size_t)td.byte_len});
            }
            if (td.kind == SCAR_TKIND_E8_CODES) {
                if (td.cols > max_e8_i)  max_e8_i  = td.cols;
                if (td.rank > max_e8_rs) max_e8_rs = td.rank;
            }
        }
        const size_t def_win_cap = scar_metal_zc_default_window_cap(dev, eng->sfield_zc.page_sz);
        const size_t env_win_ov  = scar_metal_zc_parse_env_window_bytes(eng->sfield_zc.page_sz, def_win_cap);
        if (scar_metal_zc_attach_windows(dev, &eng->sfield_zc, sf_spans.data(), sf_spans.size(), env_win_ov) != 0) {
            scar_metal_engine_free(eng);
            return -4;
        }
        for (const ScarMetalZcSpan& sp : sf_spans) {
            id<MTLBuffer> chk_buf = nil;
            NSUInteger chk_off = 0u;
            if (scar_metal_zc_resolve(&eng->sfield_zc, sp.off, sp.len, &chk_buf, &chk_off) != 0 || chk_buf == nil) {
                scar_metal_engine_free(eng);
                return -4;
            }
        }

        bool zc_ok = eng->sfield_zc.verify_zero_copy();
        if (uscar_path != nullptr && uscar_path[0] != '\0') {
            if (scar_metal_zc_mmap_open(uscar_path, /*prefer_shared_map=*/true, &eng->uscar_zc) != 0 ||
                eng->uscar_zc.file_len < sizeof(UScarHeaderV2)) {
                scar_metal_engine_free(eng);
                return -10;
            }
            const uint8_t* ubase = static_cast<const uint8_t*>(eng->uscar_zc.mmap_ptr);
            /* verify_uscar_v2_header_and_bounds delegates to uscar_v2_verify_full_bytes (already checks payload_crc32) */
            if (!verify_uscar_v2_header_and_bounds(ubase, eng->uscar_zc.file_len, &eng->uscar_hdr) ||
                eng->uscar_hdr.d_world != eng->cfg.d_world || eng->uscar_hdr.d_bus != eng->cfg.d_bus) {
                scar_metal_engine_free(eng);
                return -11;
            }
            if (scar_metal_zc_attach_single_window(dev, &eng->uscar_zc) != 0 ||
                !eng->uscar_zc.has_single_buffer()) {
                scar_metal_engine_free(eng);
                return -10;
            }
            eng->has_uscar = 1;
            struct stat ust;
            bool have_stat = (eng->uscar_zc.fd >= 0 && ::fstat(eng->uscar_zc.fd, &ust) == 0 && ust.st_size >= 0);
            capture_uscar_verified_state(eng, eng->uscar_hdr, have_stat, &ust);
            zc_ok = zc_ok && eng->uscar_zc.verify_zero_copy();
        }
        eng->zero_copy_verified = zc_ok ? 1 : 0;

        /* Single 8 KiB Gosset E8 LUT + 64-periodic Rademacher signs from canonical singletons */
        eng->lut_e8_buf = [dev newBufferWithBytes:scar_get_canonical_e8_lut()
                                           length:256u * 8u * sizeof(float)
                                          options:MTLResourceStorageModeShared];

        eng->signs64_buf = [dev newBufferWithBytes:scar_get_canonical_signs64()
                                            length:64u * sizeof(float)
                                           options:MTLResourceStorageModeShared];

        eng->zero_pad_buf = [dev newBufferWithLength:65536 options:MTLResourceStorageModeShared];
        if (eng->zero_pad_buf != nil) {
            memset([eng->zero_pad_buf contents], 0, 65536);
        }

        /* Wave 6B: Pre-allocate 1-TG GEMM Pre-Stage scratch once at load time (O(1) in T, < 1 MiB for Titan) */
        if (max_e8_i >= 64u && (max_e8_i & 63u) == 0u) {
            const uint32_t pre_n  = SCAR_METAL_GEMM_DIRECT_N_MAX;
            const uint32_t pre_rs = (max_e8_rs > 0u) ? max_e8_rs : 1u;
            size_t cur_pre = 0u, nb_meta = 0u, nb_xrot = 0u, nb_blk = 0u, nb_zt = 0u;
            size_t o_meta = 0u, o_xrot = 0u, o_blk = 0u, o_zt = 0u;
            if (scar_checked_mul_sz((size_t)pre_n, sizeof(HostGemmPreMeta), &nb_meta) == 0 &&
                scar_checked_mul3_sz((size_t)pre_n, (size_t)max_e8_i, sizeof(uint16_t), &nb_xrot) == 0 &&
                scar_checked_mul3_sz((size_t)pre_n, (size_t)(max_e8_i >> 6u), sizeof(float), &nb_blk) == 0 &&
                scar_checked_mul3_sz((size_t)pre_n, (size_t)pre_rs, sizeof(float), &nb_zt) == 0 &&
                scar_checked_add_align64(&cur_pre, nb_meta, &o_meta) == 0 &&
                scar_checked_add_align64(&cur_pre, nb_xrot, &o_xrot) == 0 &&
                scar_checked_add_align64(&cur_pre, nb_blk, &o_blk) == 0 &&
                scar_checked_add_align64(&cur_pre, nb_zt, &o_zt) == 0 &&
                cur_pre <= kMetalHardCapBytes &&
                scar_metal_runtime_allocated_bytes(eng) <= (kMetalHardCapBytes - cur_pre)) {
                id<MTLBuffer> pb = [dev newBufferWithLength:(NSUInteger)cur_pre options:MTLResourceStorageModeShared];
                if (pb != nil) {
                    eng->gemm_pre_buf        = pb;
                    eng->gemm_pre_off_meta   = o_meta;
                    eng->gemm_pre_off_xrot   = o_xrot;
                    eng->gemm_pre_off_blk_sc = o_blk;
                    eng->gemm_pre_off_ztern  = o_zt;
                    eng->gemm_pre_max_n      = pre_n;
                    eng->gemm_pre_max_i      = max_e8_i;
                    eng->gemm_pre_max_rs     = max_e8_rs;
                }
            }
        }

        bool pso_ok = false;
        if (!bypass_shared) {
            pso_ok = (sctx != nullptr && sctx->init_rc == 0);
            if (pso_ok) static_cast<TitanMetalPsos&>(*eng) = sctx->psos;
        } else {
            pso_ok = titan_build_psos(dev, eng->lib, eng);
        }

        if (!pso_ok || !eng->lut_e8_buf || !eng->signs64_buf || !eng->zero_pad_buf) {
            scar_metal_engine_free(eng);
            return -12;
        }

        if (eng->cfg.enable_point_3d != 0u) {
            Point3DWsLayout p3d_l = compute_p3d_ws_layout(eng->cfg.d_world, 32768u);
            if (p3d_l.total_bytes <= kPointFlow3DMaxWsBytes) {
                if (ensure_grow_buffer(eng, eng->p3d_ws_buf, eng->p3d_ws_cap, p3d_l.total_bytes) != 0) {
                    scar_metal_engine_free(eng);
                    return -13;
                }
            }
        }

        if (scar_metal_runtime_allocated_bytes(eng) > kMetalHardCapBytes) {
            scar_metal_engine_free(eng);
            return -13;
        }

        *out_eng = eng;
        return 0;
    }
}

int scar_metal_engine_get_config(const ScarMetalEngine* eng, ScarEngineConfig* out_cfg) {
    if (!eng || !out_cfg) return -1;
    *out_cfg = eng->cfg;
    return 0;
}

void scar_metal_engine_free(ScarMetalEngine* eng) {
    if (!eng) return;
    @autoreleasepool {
        eng->gemm_pre_buf   = nil;
        eng->gemm_pre_max_n = 0; eng->gemm_pre_max_i = 0; eng->gemm_pre_max_rs = 0;
        eng->gj_ws_buf      = nil; eng->gj_ws_cap      = 0;
        eng->p3d_out_buf    = nil; eng->p3d_out_cap    = 0;
        eng->p3d_ws_buf     = nil; eng->p3d_ws_cap     = 0;
        eng->seq_pulses_buf = nil; eng->seq_pulses_cap = 0;
        eng->seq_out_buf    = nil; eng->seq_out_cap    = 0;
        eng->seq_in_buf     = nil; eng->seq_in_cap     = 0;
        eng->ws_buf         = nil;
        eng->ws_cap_bt      = 0;
        eng->ws_cap_b       = 0;
        eng->ws_cap_bio_spb = 0;
        eng->zero_pad_buf   = nil;
        eng->signs64_buf    = nil;
        eng->lut_e8_buf     = nil;
        eng->sfield_zc.release_all();
        eng->uscar_zc.release_all();
        delete eng;
    }
}

size_t scar_metal_allocated_bytes(const ScarMetalEngine* eng) {
    if (!eng || eng->device == nil) return 0;
    return (size_t)[eng->device currentAllocatedSize];
}

int scar_metal_is_zero_copy_verified(const ScarMetalEngine* eng) {
    if (!eng) return 0;
    return eng->zero_copy_verified ? 1 : 0;
}

int scar_metal_bus_state_init(
    const ScarMetalEngine* eng,
    uint32_t batch_size,
    ScarBusStateO1* out_st
) {
    if (!eng || !out_st || batch_size == 0) return -1;
    memset(out_st, 0, sizeof(ScarBusStateO1));

    const int has_tri = (eng->desc_by_lid.count((uint16_t)SCAR_LID_TRI_COMPASS_E8) > 0u) ? 1 : 0;
    ScarBusArenaLayout lay;
    if (scar_bus_state_compute_layout(
            &eng->cfg,
            batch_size,
            sizeof(MetalBusArenaPrefix),
            has_tri,
            &lay) != 0) {
        return -2;
    }

    const size_t cur = lay.total_bytes;
    if (cur > kMetalHardCapBytes || scar_metal_runtime_allocated_bytes(eng) > (kMetalHardCapBytes - cur)) {
        return -2;
    }

    @autoreleasepool {
        id<MTLBuffer> buf = [eng->device newBufferWithLength:(NSUInteger)cur
                                                     options:MTLResourceStorageModeShared];
        if (buf == nil) return -2;

        uint8_t* raw = static_cast<uint8_t*>([buf contents]);
        memset(raw, 0, cur);

        MetalBusArenaPrefix* pfx = reinterpret_cast<MetalBusArenaPrefix*>(raw);
        pfx->magic           = kMetalBusArenaMagic;
        pfx->retained_buffer = CFBridgingRetain(buf);
        pfx->total_bytes     = cur;

        scar_bus_state_bind_arena(out_st, raw, 1, &lay);
    }
    return 0;
}

static int validate_metal_bus_state(
    const ScarMetalEngine* eng,
    const ScarBusStateO1* state,
    uint32_t req_B,
    __strong id<MTLBuffer>* out_st_buf
) {
    if (!eng || !state || !state->arena_ptr) return -1;
    const int has_tri = (eng->desc_by_lid.count((uint16_t)SCAR_LID_TRI_COMPASS_E8) > 0u) ? 1 : 0;
    const int rc = scar_bus_state_validate(
        &eng->cfg, state, req_B, 1, sizeof(MetalBusArenaPrefix), has_tri, nullptr
    );
    if (rc != 0) return rc;

    const MetalBusArenaPrefix* pfx = static_cast<const MetalBusArenaPrefix*>(state->arena_ptr);
    if (pfx->magic != kMetalBusArenaMagic || pfx->retained_buffer == nullptr) return -3;
    id<MTLBuffer> st_buf = (__bridge id<MTLBuffer>)pfx->retained_buffer;
    const size_t buf_len = (size_t)[st_buf length];
    const void* buf_contents = nullptr;
    @autoreleasepool {
        buf_contents = static_cast<const void*>([st_buf contents]);
    }
    if (buf_len < state->total_allocated_bytes || buf_contents != state->arena_ptr) {
        return -3;
    }

    if (out_st_buf) *out_st_buf = st_buf;
    return 0;
}

void scar_metal_bus_state_free(ScarBusStateO1* st) {
    if (!st || !st->arena_ptr) return;
    @autoreleasepool {
        MetalBusArenaPrefix* pfx = static_cast<MetalBusArenaPrefix*>(st->arena_ptr);
        if (pfx->magic == kMetalBusArenaMagic && pfx->retained_buffer != nullptr) {
            pfx->magic = 0ULL;
            id<MTLBuffer> released = (__bridge_transfer id<MTLBuffer>)pfx->retained_buffer;
            (void)released;
        }
        memset(st, 0, sizeof(ScarBusStateO1));
    }
}

static void encode_sequence_window(
    id<MTLComputeCommandEncoder> enc,
    ScarMetalEngine* eng,
    ScarBusStateO1* state,
    id<MTLBuffer> st_buf,
    bool live_uscar_valid,
    uint32_t B,
    uint32_t t_len
) {
    const uint8_t* st_raw = static_cast<const uint8_t*>(state->arena_ptr);
    auto st_off = [&](const void* sub_ptr) -> NSUInteger {
        return (NSUInteger)(static_cast<const uint8_t*>(sub_ptr) - st_raw);
    };

    const ScarEngineConfig& c = eng->cfg;
    const uint32_t bt = B * t_len;

    HostFrontendParams fp = {};
    fp.B                  = B;
    fp.T                  = t_len;
    fp.vocab_size         = c.vocab_size;
    fp.d_form             = c.d_form;
    fp.d_world            = c.d_world;
    fp.f2_max_patch_bytes = c.f2_max_patch_bytes > 0 ? c.f2_max_patch_bytes : 8u;
    fp.f2_coalesce_theta  = c.f2_coalesce_theta;
    fp.s1_g0_theta        = c.s1_g0_theta;
    fp.s2_surprise_theta  = c.s2_surprise_theta;

    /* 1a. Causal Multi-Scale Spherical Wave + Repeat + Morpheme Span */
    [enc setComputePipelineState:eng->pso_frontend_waves];
    [enc setBytes:&fp length:sizeof(fp) atIndex:0];
    [enc setBuffer:eng->ws_buf offset:(NSUInteger)eng->off_byte_ids atIndex:1];
    [enc setBuffer:st_buf offset:st_off(state->recent_bytes) atIndex:2];
    [enc setBuffer:st_buf offset:st_off(state->recent_len) atIndex:3];
    bind_sfield_or_zero(enc, eng, SCAR_LID_BYTE_FORM_POLES, 4);
    bind_sfield_or_zero(enc, eng, SCAR_LID_BYTE_WORLD_POLES, 5);
    bind_sfield_or_zero(enc, eng, SCAR_LID_HEAD_SCALARS, 6);
    [enc setBuffer:eng->ws_buf offset:(NSUInteger)eng->off_hf_raw atIndex:7];
    [enc setBuffer:eng->ws_buf offset:(NSUInteger)eng->off_hw_raw atIndex:8];
    [enc dispatchThreadgroups:MTLSizeMake(bt, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

    /* 1b. Causal Reflex Tsallis-1.5 Raw Surprise (with off_logits workspace fallback for V > 2048) */
    [enc setComputePipelineState:eng->pso_frontend_reflex];
    [enc setBytes:&fp length:sizeof(fp) atIndex:0];
    [enc setBuffer:eng->ws_buf offset:(NSUInteger)eng->off_byte_ids atIndex:1];
    [enc setBuffer:st_buf offset:st_off(state->recent_bytes) atIndex:2];
    [enc setBuffer:st_buf offset:st_off(state->recent_len) atIndex:3];
    bind_sfield_or_zero(enc, eng, SCAR_LID_BYTE_FORM_POLES, 4);
    [enc setBuffer:eng->ws_buf offset:(NSUInteger)eng->off_hf_raw atIndex:5];
    bind_sfield_or_zero(enc, eng, SCAR_LID_REFLEX_POLES, 6);
    bind_sfield_or_zero(enc, eng, SCAR_LID_HEAD_SCALARS, 7);
    [enc setBuffer:eng->ws_buf offset:(NSUInteger)eng->off_surprise atIndex:8];
    [enc setBuffer:eng->ws_buf offset:(NSUInteger)eng->off_logits atIndex:9];
    [enc dispatchThreadgroups:MTLSizeMake(bt, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

    /* 2a. 0.80 FIR Closure + Physical F2 Break Scan (carrying f2_prev_s_raw & f2_patch_len!) */
    [enc setComputePipelineState:eng->pso_f2_scan_batch];
    [enc setBytes:&fp length:sizeof(fp) atIndex:0];
    [enc setBuffer:eng->ws_buf offset:(NSUInteger)eng->off_byte_ids atIndex:1];
    [enc setBuffer:eng->ws_buf offset:(NSUInteger)eng->off_surprise atIndex:2];
    [enc setBuffer:eng->ws_buf offset:(NSUInteger)eng->off_is_break atIndex:3];
    [enc setBuffer:eng->ws_buf offset:(NSUInteger)eng->off_batch_pcnts atIndex:4];
    [enc setBuffer:st_buf offset:st_off(state->f2_prev_s_raw) atIndex:5];
    [enc setBuffer:st_buf offset:st_off(state->f2_patch_len) atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake((B + 31u) / 32u, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

    /* 2b. CSR Offsets + Hardware Indirect Dispatch Grid Partition (Gate G0 / S1 / S2) */
    [enc setComputePipelineState:eng->pso_f2_csr_partition];
    [enc setBytes:&fp length:sizeof(fp) atIndex:0];
    [enc setBuffer:eng->ws_buf offset:(NSUInteger)eng->off_byte_ids atIndex:1];
    [enc setBuffer:eng->ws_buf offset:(NSUInteger)eng->off_is_break atIndex:2];
    [enc setBuffer:eng->ws_buf offset:(NSUInteger)eng->off_surprise atIndex:3];
    [enc setBuffer:eng->ws_buf offset:(NSUInteger)eng->off_batch_pcnts atIndex:4];
    [enc setBuffer:eng->ws_buf offset:(NSUInteger)eng->off_pulse_offsets atIndex:5];
    [enc setBuffer:eng->ws_buf offset:(NSUInteger)eng->off_byte_to_pulse atIndex:6];
    [enc setBuffer:eng->ws_buf offset:(NSUInteger)eng->off_pulse_start_bt atIndex:7];
    [enc setBuffer:eng->ws_buf offset:(NSUInteger)eng->off_pulse_len atIndex:8];
    [enc setBuffer:eng->ws_buf offset:(NSUInteger)eng->off_pulse_surprise atIndex:9];
    [enc setBuffer:eng->ws_buf offset:(NSUInteger)eng->off_pulse_ctrl atIndex:10];
    [enc setBuffer:eng->ws_buf offset:(NSUInteger)eng->off_idx_s12 atIndex:11];
    [enc setBuffer:eng->ws_buf offset:(NSUInteger)eng->off_idx_s2 atIndex:12];
    [enc setBuffer:eng->ws_buf offset:(NSUInteger)eng->off_tier_counts atIndex:13];
    [enc setBuffer:eng->ws_buf offset:(NSUInteger)eng->off_indirect_args atIndex:14];
    {
        NSUInteger sg_w = [eng->pso_f2_csr_partition threadExecutionWidth];
        if (sg_w == 0u) sg_w = 32u;
        NSUInteger max_tg = [eng->pso_f2_csr_partition maxTotalThreadsPerThreadgroup];
        NSUInteger max_sg_cap = sg_w * ((sg_w < 32u) ? sg_w : 32u);
        NSUInteger csr_tg = (max_tg >= 256u) ? 256u : ((max_tg / sg_w) * sg_w);
        if (csr_tg > max_sg_cap) csr_tg = max_sg_cap;
        if (csr_tg < sg_w) csr_tg = (max_tg >= 1u) ? max_tg : 1u;
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(csr_tg, 1, 1)];
    }

    /* 2c. Materialize Compacted Concept Pulses [T_pulsos, D] + Mandatory GoldenSlice via Indirect Dispatch! */
    [enc setComputePipelineState:eng->pso_f2_pool_pulses];
    [enc setBytes:&fp length:sizeof(fp) atIndex:0];
    [enc setBuffer:eng->ws_buf offset:(NSUInteger)eng->off_hf_raw atIndex:1];
    [enc setBuffer:eng->ws_buf offset:(NSUInteger)eng->off_hw_raw atIndex:2];
    [enc setBuffer:eng->ws_buf offset:(NSUInteger)eng->off_pulse_start_bt atIndex:3];
    [enc setBuffer:eng->ws_buf offset:(NSUInteger)eng->off_pulse_len atIndex:4];
    [enc setBuffer:eng->ws_buf offset:(NSUInteger)eng->off_tier_counts atIndex:5];
    [enc setBuffer:eng->ws_buf offset:(NSUInteger)eng->off_pulse_hf atIndex:6];
    [enc setBuffer:eng->ws_buf offset:(NSUInteger)eng->off_pulse_hw atIndex:7];
    bind_sfield_or_zero(enc, eng, SCAR_LID_GOLDEN_U_LANG, 8);
    [enc dispatchThreadgroupsWithIndirectBuffer:eng->ws_buf
                           indirectBufferOffset:(NSUInteger)eng->off_indirect_args
                          threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

    /* 3a. Pack [hf_p, hw_p] & Run BUS_QKV_E8 Indirect GEMM on T_pulsos */
    const bool has_bs_desc = (c.lean_mode == 0u) &&
        (eng->desc_by_lid.count((uint16_t)SCAR_LID_BEHRENS_SCHARF) > 0);
    const bool has_tri_desc = (c.lean_mode == 0u) &&
        (eng->desc_by_lid.count((uint16_t)SCAR_LID_TRI_COMPASS_E8) > 0) &&
        (eng->desc_by_lid.count((uint16_t)SCAR_LID_GOLDEN_U_LANG) > 0);

    HostBusParams bp = {};
    bp.B                        = B;
    bp.d_form                   = c.d_form;
    bp.d_world                  = c.d_world;
    bp.d_bus                    = c.d_bus;
    bp.d_key                    = c.d_key;
    bp.num_subspaces            = c.num_subspaces;
    bp.wy_chunk_size            = c.wy_chunk_size > 0 ? c.wy_chunk_size : 64u;
    bp.ring_len                 = state->ring_len;
    uint32_t raw_bb = state->biorth_buckets;
    bp.biorth_slots             = state->biorth_slots;
    bp.biorth_buckets           = (raw_bb > 0u && state->biorth_slots >= raw_bb) ? raw_bb : 1u;
    const NSUInteger bus_tg = scar_metal_clamped_tg_256_prefer_simd32(eng->pso_scache_bus_scan);
    const bool uscar_active = live_uscar_valid && (eng->uscar_hdr.num_cartridges > 0u) && (bus_tg >= 32u);
    bp.has_uscar                = uscar_active ? 1u : 0u;
    bp.uscar_num_buckets        = uscar_active ? eng->uscar_hdr.num_buckets : 0u;
    bp.uscar_max_leaf_cap       = uscar_active ? eng->uscar_hdr.max_leaf_cap : 0u;
    bp.uscar_num_cartridges     = uscar_active ? eng->uscar_hdr.num_cartridges : 0u;
    bp.uscar_top_m              = uscar_active ? eng->uscar_hdr.top_m_buckets : 0u;
    bp.uscar_byte_len           = uscar_active ? (uint64_t)eng->uscar_zc.file_len : 0ULL;
    bp.s1_g0_theta              = c.s1_g0_theta;
    bp.s2_surprise_theta        = c.s2_surprise_theta;
    bp.lean_mode                = c.lean_mode ? 1u : 0u;
    bp.enable_proper_time_phase = c.enable_proper_time_phase ? 1u : 0u;
    bp.has_behrens_scharf       = has_bs_desc ? 1u : 0u;
    bp.has_tri_compass          = has_tri_desc ? 1u : 0u;
    bp.qkv_rows                 = eng->desc_by_lid.at((uint16_t)SCAR_LID_BUS_QKV_E8).rows;
    bp.enable_scache_mh         = (c.enable_scache_mh != 0u) ? 1u : 0u;

    [enc setComputePipelineState:eng->pso_pack_qkv_in];
    [enc setBytes:&bp length:sizeof(bp) atIndex:0];
    [enc setBuffer:eng->ws_buf offset:(NSUInteger)eng->off_pulse_hf atIndex:1];
    [enc setBuffer:eng->ws_buf offset:(NSUInteger)eng->off_pulse_hw atIndex:2];
    [enc setBuffer:eng->ws_buf offset:(NSUInteger)eng->off_tier_counts atIndex:3];
    [enc setBuffer:eng->ws_buf offset:(NSUInteger)eng->off_qkv_in atIndex:4];
    [enc dispatchThreadgroupsWithIndirectBuffer:eng->ws_buf
                           indirectBufferOffset:(NSUInteger)eng->off_indirect_args
                          threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

    encode_e8_ternary_gemm(
        enc, eng, SCAR_LID_BUS_QKV_E8, SCAR_LID_BUS_QKV_TERN_A, SCAR_LID_BUS_QKV_TERN_B,
        eng->ws_buf, eng->off_qkv_in, eng->ws_buf, eng->off_qkv_proj, bt, 0u, 3u
    );

    /* 3b. Clean Q/K (optional Behrens-Scharf + 1-Hop Causal Binding), V, beta, optional SO(2), and Tri-Compass */
    [enc setComputePipelineState:eng->pso_bus_prep_qkv_tri];
    [enc setBytes:&bp length:sizeof(bp) atIndex:0];
    [enc setBuffer:eng->ws_buf offset:(NSUInteger)eng->off_qkv_proj atIndex:1];
    [enc setBuffer:eng->ws_buf offset:(NSUInteger)eng->off_pulse_hw atIndex:2];
    [enc setBuffer:eng->ws_buf offset:(NSUInteger)eng->off_pulse_surprise atIndex:3];
    [enc setBuffer:eng->ws_buf offset:(NSUInteger)eng->off_pulse_ctrl atIndex:4];
    [enc setBuffer:eng->ws_buf offset:(NSUInteger)eng->off_pulse_offsets atIndex:5];
    bind_sfield_or_zero(enc, eng, SCAR_LID_BEHRENS_SCHARF, 6);
    bind_sfield_or_zero(enc, eng, SCAR_LID_GOLDEN_U_LANG, 7);
    [enc setBuffer:st_buf offset:st_off(state->k_prev) atIndex:8];
    [enc setBuffer:st_buf offset:st_off(state->has_prev_key) atIndex:9];
    [enc setBuffer:st_buf offset:st_off(state->proper_time) atIndex:10];
    if (!c.lean_mode && state->h_origin && state->h_prev) {
        [enc setBuffer:st_buf offset:st_off(state->h_origin) atIndex:11];
        [enc setBuffer:st_buf offset:st_off(state->h_prev) atIndex:12];
    } else {
        [enc setBuffer:eng->zero_pad_buf offset:0 atIndex:11];
        [enc setBuffer:eng->zero_pad_buf offset:0 atIndex:12];
    }
    [enc setBuffer:eng->ws_buf offset:(NSUInteger)eng->off_q_all atIndex:13];
    [enc setBuffer:eng->ws_buf offset:(NSUInteger)eng->off_k_all atIndex:14];
    [enc setBuffer:eng->ws_buf offset:(NSUInteger)eng->off_v_all atIndex:15];
    [enc setBuffer:eng->ws_buf offset:(NSUInteger)eng->off_bet_all atIndex:16];
    [enc setBuffer:eng->ws_buf offset:(NSUInteger)eng->off_tri_in atIndex:17];
    [enc setBuffer:eng->ws_buf offset:(NSUInteger)eng->off_pulse_hf atIndex:18];
    [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

    /* 3c. TRI_COMPASS_E8 Indirect GEMM on T_pulsos (completely skipped in Scar Lean mode!) */
    if (!c.lean_mode && has_tri_desc) {
        encode_e8_ternary_gemm(
            enc, eng, SCAR_LID_TRI_COMPASS_E8, SCAR_LID_TRI_COMPASS_TERN_A, SCAR_LID_TRI_COMPASS_TERN_B,
            eng->ws_buf, eng->off_tri_in, eng->ws_buf, eng->off_tri_proj, bt, 0u, 3u
        );
    }

    /* 3d. Strictly O(1) SCache Bus Scan (Chunkwise WY + SlidingRing + Cached Biorth + USCARv2) */
    [enc setComputePipelineState:eng->pso_scache_bus_scan];
    [enc setBytes:&bp length:sizeof(bp) atIndex:0];
    [enc setBuffer:eng->ws_buf offset:(NSUInteger)eng->off_q_all atIndex:1];
    [enc setBuffer:eng->ws_buf offset:(NSUInteger)eng->off_k_all atIndex:2];
    [enc setBuffer:eng->ws_buf offset:(NSUInteger)eng->off_v_all atIndex:3];
    [enc setBuffer:eng->ws_buf offset:(NSUInteger)eng->off_bet_all atIndex:4];
    [enc setBuffer:eng->ws_buf offset:(NSUInteger)eng->off_tri_proj atIndex:5];
    [enc setBuffer:eng->ws_buf offset:(NSUInteger)eng->off_pulse_hw atIndex:6];
    [enc setBuffer:eng->ws_buf offset:(NSUInteger)eng->off_pulse_surprise atIndex:7];
    [enc setBuffer:eng->ws_buf offset:(NSUInteger)eng->off_pulse_offsets atIndex:8];
    bind_sfield_or_zero(enc, eng, SCAR_LID_HEAD_SCALARS, 9);
    [enc setBuffer:eng->lut_e8_buf offset:0 atIndex:10];
    id<MTLBuffer> uscar_single = nil;
    if (uscar_active && eng->uscar_zc.get_single_buffer(&uscar_single) && uscar_single != nil) {
        [enc setBuffer:uscar_single offset:0 atIndex:11];
    } else {
        [enc setBuffer:eng->zero_pad_buf offset:0 atIndex:11];
    }
    [enc setBuffer:st_buf offset:st_off(state->w_fast) atIndex:12];
    if (state->ring_len > 0u) {
        [enc setBuffer:st_buf offset:st_off(state->ring_keys)  atIndex:13];
        [enc setBuffer:st_buf offset:st_off(state->ring_vals)  atIndex:14];
        [enc setBuffer:st_buf offset:st_off(state->ring_valid) atIndex:15];
        [enc setBuffer:st_buf offset:st_off(state->ring_head)  atIndex:16];
    } else {
        [enc setBuffer:eng->zero_pad_buf offset:0 atIndex:13];
        [enc setBuffer:eng->zero_pad_buf offset:0 atIndex:14];
        [enc setBuffer:eng->zero_pad_buf offset:0 atIndex:15];
        [enc setBuffer:eng->zero_pad_buf offset:0 atIndex:16];
    }
    if (state->biorth_slots > 0u) {
        [enc setBuffer:st_buf offset:st_off(state->biorth_keys)          atIndex:17];
        [enc setBuffer:st_buf offset:st_off(state->biorth_dual_keys)     atIndex:18];
        [enc setBuffer:st_buf offset:st_off(state->biorth_vals)          atIndex:19];
        [enc setBuffer:st_buf offset:st_off(state->biorth_world_anchors) atIndex:20];
        [enc setBuffer:st_buf offset:st_off(state->biorth_salience)      atIndex:21];
        [enc setBuffer:st_buf offset:st_off(state->biorth_valid)         atIndex:22];
    } else {
        [enc setBuffer:eng->zero_pad_buf offset:0 atIndex:17];
        [enc setBuffer:eng->zero_pad_buf offset:0 atIndex:18];
        [enc setBuffer:eng->zero_pad_buf offset:0 atIndex:19];
        [enc setBuffer:eng->zero_pad_buf offset:0 atIndex:20];
        [enc setBuffer:eng->zero_pad_buf offset:0 atIndex:21];
        [enc setBuffer:eng->zero_pad_buf offset:0 atIndex:22];
    }
    [enc setBuffer:eng->ws_buf offset:(NSUInteger)eng->off_pulse_bus atIndex:23];
    [enc setBuffer:eng->ws_buf offset:(NSUInteger)eng->off_bio_chol atIndex:24];
    [enc setBuffer:eng->ws_buf offset:(NSUInteger)(eng->off_tier_counts + 4ULL * sizeof(uint32_t)) atIndex:25];
    [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(bus_tg, 1, 1)];

    /* 4. Symplectic Macro-Cycles via Hardware GPU Indirect Dispatch */
    auto encode_flow_halfstep = [&](
        uint16_t lid_e8, uint16_t lid_ta, uint16_t lid_tb,
        uint16_t lid_mp, uint16_t lid_mkg, uint16_t lid_mu, uint16_t lid_ma, uint16_t lid_mb,
        uint32_t d_target, uint32_t d_partner,
        size_t off_target, size_t off_partner,
        float tau_m, uint32_t tier, size_t idx_off, size_t ind_off
    ) {
        auto it_fl = eng->desc_by_lid.find(lid_e8);
        if (it_fl == eng->desc_by_lid.end()) return;
        uint32_t in_cols = it_fl->second.cols;
        HostFlowPrepParams fp_in = {d_partner, c.d_bus, in_cols, tau_m, tier, 1u, 0, 0};
        [enc setComputePipelineState:eng->pso_prep_flow_cond];
        [enc setBytes:&fp_in length:sizeof(fp_in) atIndex:0];
        [enc setBuffer:eng->ws_buf offset:(NSUInteger)off_partner atIndex:1];
        [enc setBuffer:eng->ws_buf offset:(NSUInteger)eng->off_pulse_bus atIndex:2];
        [enc setBuffer:eng->ws_buf offset:(NSUInteger)idx_off atIndex:3];
        [enc setBuffer:eng->ws_buf offset:(NSUInteger)eng->off_tier_counts atIndex:4];
        [enc setBuffer:eng->ws_buf offset:(NSUInteger)eng->off_flow_cond atIndex:5];
        [enc dispatchThreadgroupsWithIndirectBuffer:eng->ws_buf
                               indirectBufferOffset:(NSUInteger)ind_off
                              threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

        encode_e8_ternary_gemm(
            enc, eng, lid_e8, lid_ta, lid_tb,
            eng->ws_buf, eng->off_flow_cond,
            eng->ws_buf, eng->off_flow_uv,
            bt, 1u, tier
        );

        uint32_t base_act = scar_op_is_active(it_fl->second.tau_base, it_fl->second.rank, it_fl->second.gamma_scar) ? 1u : 0u;
        uint32_t has_mos  = (c.num_mos_experts > 0u && c.mos_rank > 0u &&
                             eng->desc_by_lid.count(lid_mp) &&
                             eng->desc_by_lid.count(lid_mkg) &&
                             eng->desc_by_lid.count(lid_mu) &&
                             eng->desc_by_lid.count(lid_ma) &&
                             eng->desc_by_lid.count(lid_mb))
                                ? (SCAR_MOS_EXEC_FLAG_ENABLED |
                                   (c.enable_mos_dual_cone != 0u ? SCAR_MOS_EXEC_FLAG_DUAL_CONE : 0u))
                                : 0u;
        HostCayleyMosParams cp = {};
        cp.D               = d_target;
        cp.d_pole          = d_partner;
        cp.d_partner       = d_partner;
        cp.d_bus           = c.d_bus;
        cp.base_rank       = c.base_rank;
        cp.base_active     = base_act;
        cp.num_mos_experts = c.num_mos_experts;
        cp.mos_top_k       = c.mos_top_k;
        cp.mos_rank        = c.mos_rank;
        cp.dt              = SCAR_CAYLEY_FLOW_DT;
        cp.tier_slot       = tier;
        cp.has_mos         = has_mos;

        [enc setComputePipelineState:eng->pso_cayley_mos_step];
        [enc setBytes:&cp length:sizeof(cp) atIndex:0];
        [enc setBuffer:eng->ws_buf offset:(NSUInteger)off_target atIndex:1];
        [enc setBuffer:eng->ws_buf offset:(NSUInteger)eng->off_flow_uv atIndex:2];
        [enc setBuffer:eng->ws_buf offset:(NSUInteger)off_partner atIndex:3];
        [enc setBuffer:eng->ws_buf offset:(NSUInteger)eng->off_pulse_bus atIndex:4];
        bind_sfield_or_zero(enc, eng, lid_mp, 5);
        bind_sfield_or_zero(enc, eng, lid_mkg, 6);
        bind_sfield_or_zero(enc, eng, lid_mu, 7);
        bind_sfield_or_zero(enc, eng, lid_ma, 8);
        bind_sfield_or_zero(enc, eng, lid_mb, 9);
        [enc setBuffer:eng->ws_buf offset:(NSUInteger)idx_off atIndex:10];
        [enc setBuffer:eng->ws_buf offset:(NSUInteger)eng->off_tier_counts atIndex:11];
        [enc dispatchThreadgroupsWithIndirectBuffer:eng->ws_buf
                               indirectBufferOffset:(NSUInteger)ind_off
                              threadsPerThreadgroup:MTLSizeMake(scar_metal_clamped_tg_256(eng->pso_cayley_mos_step), 1, 1)];
    };

    auto encode_harmonic_mixer = [&](
        uint16_t lid_e8, uint16_t lid_ta, uint16_t lid_tb,
        uint32_t d_target, uint32_t d_partner,
        size_t off_target, size_t off_partner,
        uint32_t tier, size_t idx_off, size_t ind_off
    ) {
        auto it_mx = eng->desc_by_lid.find(lid_e8);
        if (it_mx == eng->desc_by_lid.end() ||
            !scar_op_is_active(it_mx->second.tau_base, it_mx->second.rank, it_mx->second.gamma_scar)) {
            return;
        }
        HostFlowPrepParams mx_in = {d_partner, c.d_bus, d_partner + c.d_bus, 0.0f, tier, 0u, 0, 0};
        [enc setComputePipelineState:eng->pso_prep_flow_cond];
        [enc setBytes:&mx_in length:sizeof(mx_in) atIndex:0];
        [enc setBuffer:eng->ws_buf offset:(NSUInteger)off_partner atIndex:1];
        [enc setBuffer:eng->ws_buf offset:(NSUInteger)eng->off_pulse_bus atIndex:2];
        [enc setBuffer:eng->ws_buf offset:(NSUInteger)idx_off atIndex:3];
        [enc setBuffer:eng->ws_buf offset:(NSUInteger)eng->off_tier_counts atIndex:4];
        [enc setBuffer:eng->ws_buf offset:(NSUInteger)eng->off_flow_cond atIndex:5];
        [enc dispatchThreadgroupsWithIndirectBuffer:eng->ws_buf
                               indirectBufferOffset:(NSUInteger)ind_off
                              threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

        encode_e8_ternary_gemm(
            enc, eng, lid_e8, lid_ta, lid_tb,
            eng->ws_buf, eng->off_flow_cond, eng->ws_buf, eng->off_flow_uv, bt, 1u, tier
        );

        HostMixerParams mp = {d_target, tier, SCAR_BLOCK_CAYLEY_DT_MIX, 0};
        [enc setComputePipelineState:eng->pso_harmonic_mixer];
        [enc setBytes:&mp length:sizeof(mp) atIndex:0];
        [enc setBuffer:eng->ws_buf offset:(NSUInteger)off_target atIndex:1];
        [enc setBuffer:eng->ws_buf offset:(NSUInteger)eng->off_flow_uv atIndex:2];
        [enc setBuffer:eng->ws_buf offset:(NSUInteger)idx_off atIndex:3];
        [enc setBuffer:eng->ws_buf offset:(NSUInteger)eng->off_tier_counts atIndex:4];
        [enc dispatchThreadgroupsWithIndirectBuffer:eng->ws_buf
                               indirectBufferOffset:(NSUInteger)ind_off
                              threadsPerThreadgroup:MTLSizeMake(scar_metal_clamped_tg_256(eng->pso_harmonic_mixer), 1, 1)];
    };

    uint32_t inner_mem_idx = 0u;
    for (uint32_t m = 0; m < c.num_cycles; ++m) {
        /* Optional Interleaved Multi-Head Pure-WY SCache Stage BEFORE cycle m (all T_pulsos, BEFORE indirect G0/S1/S2!) */
        if (m > 0u && c.enable_scache_mh != 0u && state->w_fast_inner != nullptr &&
            eng->desc_by_lid.count((uint16_t)SCAR_LID_CYCLE_MEM_QKV_E8(m)) > 0u) {
            HostBusParams bp_im = bp;
            bp_im.qkv_rows = eng->desc_by_lid.at((uint16_t)SCAR_LID_CYCLE_MEM_QKV_E8(m)).rows;

            [enc setComputePipelineState:eng->pso_pack_qkv_in];
            [enc setBytes:&bp_im length:sizeof(bp_im) atIndex:0];
            [enc setBuffer:eng->ws_buf offset:(NSUInteger)eng->off_pulse_hf atIndex:1];
            [enc setBuffer:eng->ws_buf offset:(NSUInteger)eng->off_pulse_hw atIndex:2];
            [enc setBuffer:eng->ws_buf offset:(NSUInteger)eng->off_tier_counts atIndex:3];
            [enc setBuffer:eng->ws_buf offset:(NSUInteger)eng->off_qkv_in atIndex:4];
            [enc dispatchThreadgroupsWithIndirectBuffer:eng->ws_buf
                                   indirectBufferOffset:(NSUInteger)eng->off_indirect_args
                                  threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

            encode_e8_ternary_gemm(
                enc, eng,
                (uint16_t)SCAR_LID_CYCLE_MEM_QKV_E8(m),
                (uint16_t)SCAR_LID_CYCLE_MEM_QKV_TA(m),
                (uint16_t)SCAR_LID_CYCLE_MEM_QKV_TB(m),
                eng->ws_buf, eng->off_qkv_in, eng->ws_buf, eng->off_qkv_proj, bt, 0u, 3u
            );

            size_t stage_floats = (size_t)B * (size_t)c.d_bus * (size_t)SCAR_MH_HEAD_DIM;
            const float* wf_stage_ptr = state->w_fast_inner + (size_t)inner_mem_idx * stage_floats;
            [enc setComputePipelineState:eng->pso_scache_mh_inner_scan];
            [enc setBytes:&bp_im length:sizeof(bp_im) atIndex:0];
            [enc setBuffer:eng->ws_buf offset:(NSUInteger)eng->off_qkv_proj atIndex:1];
            [enc setBuffer:eng->ws_buf offset:(NSUInteger)eng->off_pulse_surprise atIndex:2];
            [enc setBuffer:eng->ws_buf offset:(NSUInteger)eng->off_pulse_offsets atIndex:3];
            [enc setBuffer:st_buf offset:st_off(wf_stage_ptr) atIndex:4];
            [enc setBuffer:eng->ws_buf offset:(NSUInteger)eng->off_pulse_bus atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(scar_metal_clamped_tg_256(eng->pso_scache_mh_inner_scan), 1, 1)];
            ++inner_mem_idx;
        }

        uint32_t tier  = (m == 0u) ? 1u : 2u;
        size_t idx_off = (tier == 2u) ? eng->off_idx_s2 : eng->off_idx_s12;
        size_t ind_off = eng->off_indirect_args + (size_t)tier * sizeof(HostIndirectArgs);
        float tau_m    = (float)(m + 1u) * SCAR_CAYLEY_CYCLE_TAU_STRIDE;

        /* 4a/4b. FLOW_F & FLOW_W + In-Generator 2-bit MoS -> Symplectic Cayley-Woodbury */
        encode_flow_halfstep(
            (uint16_t)SCAR_LID_FLOW_F_E8(m), (uint16_t)SCAR_LID_FLOW_F_TA(m), (uint16_t)SCAR_LID_FLOW_F_TB(m),
            (uint16_t)SCAR_LID_FLOW_F_MOS_P(m), (uint16_t)SCAR_LID_FLOW_F_MOS_KG(m),
            (uint16_t)SCAR_LID_FLOW_F_MOS_U(m), (uint16_t)SCAR_LID_FLOW_F_MOS_A(m), (uint16_t)SCAR_LID_FLOW_F_MOS_B(m),
            c.d_form, c.d_world, eng->off_pulse_hf, eng->off_pulse_hw, tau_m, tier, idx_off, ind_off
        );
        encode_flow_halfstep(
            (uint16_t)SCAR_LID_FLOW_W_E8(m), (uint16_t)SCAR_LID_FLOW_W_TA(m), (uint16_t)SCAR_LID_FLOW_W_TB(m),
            (uint16_t)SCAR_LID_FLOW_W_MOS_P(m), (uint16_t)SCAR_LID_FLOW_W_MOS_KG(m),
            (uint16_t)SCAR_LID_FLOW_W_MOS_U(m), (uint16_t)SCAR_LID_FLOW_W_MOS_A(m), (uint16_t)SCAR_LID_FLOW_W_MOS_B(m),
            c.d_world, c.d_form, eng->off_pulse_hw, eng->off_pulse_hf, tau_m, tier, idx_off, ind_off
        );

        /* 4c. Reversible FWHT-64 + Block-64 Rank-1 Cayley Harmonic Mixer (skipped in Scar Lean!) */
        if (!c.lean_mode) {
            encode_harmonic_mixer(
                (uint16_t)SCAR_LID_MIX_W_E8(m), (uint16_t)SCAR_LID_MIX_W_TA(m), (uint16_t)SCAR_LID_MIX_W_TB(m),
                c.d_world, c.d_form, eng->off_pulse_hw, eng->off_pulse_hf, tier, idx_off, ind_off
            );
            encode_harmonic_mixer(
                (uint16_t)SCAR_LID_MIX_F_E8(m), (uint16_t)SCAR_LID_MIX_F_TA(m), (uint16_t)SCAR_LID_MIX_F_TB(m),
                c.d_form, c.d_world, eng->off_pulse_hf, eng->off_pulse_hw, tier, idx_off, ind_off
            );
        }
    }

    /* 5. Update O(1) Causal Byte Boundary Ring recent_bytes[B, 64] */
    [enc setComputePipelineState:eng->pso_update_recent];
    [enc setBytes:&fp length:sizeof(fp) atIndex:0];
    [enc setBuffer:eng->ws_buf offset:(NSUInteger)eng->off_byte_ids atIndex:1];
    [enc setBuffer:st_buf offset:st_off(state->recent_bytes) atIndex:2];
    [enc setBuffer:st_buf offset:st_off(state->recent_len) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake((B + 31u) / 32u, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

    /* 6. Tsallis-1.5 SphericalCapSimplexHead + 0x00 Epistemic Vacuum Abstention */
    HostHeadParams hp = {};
    hp.B            = B;
    hp.T            = t_len;
    hp.vocab_size   = c.vocab_size;
    hp.d_form       = c.d_form;
    hp.d_world      = c.d_world;
    hp.d_bus        = c.d_bus;
    hp.vacuum_kappa = c.vacuum_kappa;

    [enc setComputePipelineState:eng->pso_head_tsallis15];
    [enc setBytes:&hp length:sizeof(hp) atIndex:0];
    [enc setBuffer:eng->ws_buf offset:(NSUInteger)eng->off_byte_to_pulse atIndex:1];
    [enc setBuffer:eng->ws_buf offset:(NSUInteger)eng->off_hf_raw atIndex:2];
    [enc setBuffer:eng->ws_buf offset:(NSUInteger)eng->off_pulse_hf atIndex:3];
    [enc setBuffer:eng->ws_buf offset:(NSUInteger)eng->off_pulse_hw atIndex:4];
    [enc setBuffer:eng->ws_buf offset:(NSUInteger)eng->off_pulse_bus atIndex:5];
    bind_sfield_or_zero(enc, eng, SCAR_LID_OUT_FORM_ANCHORS, 6);
    bind_sfield_or_zero(enc, eng, SCAR_LID_OUT_WORLD_ANCHORS, 7);
    bind_sfield_or_zero(enc, eng, SCAR_LID_OUT_BUS_ANCHORS, 8);
    bind_sfield_or_zero(enc, eng, SCAR_LID_HEAD_SCALARS, 9);
    [enc setBuffer:eng->ws_buf offset:(NSUInteger)eng->off_logits atIndex:10];
    [enc setBuffer:eng->ws_buf offset:(NSUInteger)eng->off_probs atIndex:11];
    [enc setBuffer:eng->ws_buf offset:(NSUInteger)eng->off_actions atIndex:12];
    [enc dispatchThreadgroups:MTLSizeMake(bt, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(scar_metal_clamped_tg_256(eng->pso_head_tsallis15), 1, 1)];
}

int scar_metal_forward_sequence(
    ScarMetalEngine* eng,
    ScarBusStateO1* state,
    const uint8_t* byte_ids,
    uint32_t B,
    uint32_t T,
    float* out_logits,
    float* out_probs,
    uint8_t* out_actions,
    uint32_t* out_num_pulses
) {
    if (!eng || !state || !state->arena_ptr || !byte_ids || B == 0 || T == 0 ||
        (uint64_t)B * (uint64_t)T > (uint64_t)INT32_MAX) return -1;
    id<MTLBuffer> st_buf = nil;
    int val_rc = validate_metal_bus_state(eng, state, B, &st_buf);
    if (val_rc != 0) return val_rc;

    eng->last_g0_pulses  = 0ULL;
    eng->last_s1_pulses  = 0ULL;
    eng->last_s2_pulses  = 0ULL;
    eng->last_uscar_hits = 0ULL;

    /* Refresh USCARv2 live header if mapped via MAP_SHARED (reflects <1ms GDPR 0x00 wipes & online RRR!) */
    const bool live_uscar_valid = refresh_live_uscar_header(eng);

    /* Canonical causal 2048-byte macro-window matching scar_cpu_forward_sequence */
    uint32_t max_win_t = 2048u;
    const ScarEngineConfig& c = eng->cfg;
    const uint32_t slots_per_bkt = effective_biorth_slots_per_bkt(c, state);
    while (max_win_t > 64u &&
           (((uint64_t)B * (uint64_t)max_win_t > 0x7FFFFFFFULL) ||
            estimate_workspace_bytes(c, slots_per_bkt, B, B * max_win_t) > (1024ULL * 1024ULL * 1024ULL))) {
        max_win_t >>= 1u;
    }
    const uint32_t eff_win_t = (T <= max_win_t) ? T : max_win_t;

    @autoreleasepool {
        if (out_logits == nullptr && out_probs == nullptr && out_actions == nullptr && eng->seq_out_buf != nil) {
            eng->seq_out_buf = nil;
            eng->seq_out_cap = 0;
        }
        if (ensure_workspace_capacity(eng, B, eff_win_t, slots_per_bkt) != 0) return -4;

        uint32_t total_pulses_accum = 0u;
        auto accum_tier_counts = [&](const uint32_t* tc) {
            const uint32_t n_tot    = tc[0];
            const uint32_t n_s12    = tc[1];
            const uint32_t n_s2_raw = tc[2];
            const uint32_t n_g0     = tc[3];
            const uint32_t n_uscar  = tc[4];
            const uint32_t n_s2     = (n_s2_raw <= n_s12) ? n_s2_raw : n_s12;
            const uint32_t n_s1     = n_s12 - n_s2;
            total_pulses_accum   += n_tot;
            eng->last_g0_pulses  += (uint64_t)n_g0;
            eng->last_s1_pulses  += (uint64_t)n_s1;
            eng->last_s2_pulses  += (uint64_t)n_s2;
            eng->last_uscar_hits += (uint64_t)n_uscar;
        };

        if (T <= eff_win_t) {
            /* Single-window fast path: zero staging overhead, single boundary waitUntilCompleted */
            uint32_t bt = B * T;
            uint8_t* ws_bytes = static_cast<uint8_t*>([eng->ws_buf contents]) + eng->off_byte_ids;
            memcpy(ws_bytes, byte_ids, (size_t)bt);

            id<MTLCommandBuffer> cmd = [eng->queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
            encode_sequence_window(enc, eng, state, st_buf, live_uscar_valid, B, T);
            [enc endEncoding];
            if (scar_metal_commit_and_wait_common(cmd, -5) != 0) {
                return -5;
            }

            const uint8_t* ws_base = static_cast<const uint8_t*>([eng->ws_buf contents]);
            const uint32_t* tier_cnts = reinterpret_cast<const uint32_t*>(ws_base + eng->off_tier_counts);
            accum_tier_counts(tier_cnts);

            if (out_logits) {
                memcpy(out_logits, ws_base + eng->off_logits, (size_t)bt * c.vocab_size * sizeof(float));
            }
            if (out_probs) {
                memcpy(out_probs, ws_base + eng->off_probs, (size_t)bt * c.vocab_size * sizeof(float));
            }
            if (out_actions) {
                memcpy(out_actions, ws_base + eng->off_actions, (size_t)bt * sizeof(uint8_t));
            }
        } else {
            /* Zero-Sync multi-window batch encoding: continuous MTLBlitCommandEncoder + compute
             * inside a single MTLCommandBuffer, syncing ONLY at the host-readout boundary. */
            if ((uint64_t)B * (uint64_t)eff_win_t > 0x7FFFFFFFULL) {
                return -4;
            }
            const uint32_t n_wins = (uint32_t)(((uint64_t)T + (uint64_t)eff_win_t - 1ULL) / (uint64_t)eff_win_t);
            const size_t per_win_in_bytes  = SCAR_ALIGN64((size_t)B * eff_win_t);
            const size_t per_win_log_bytes = out_logits  ? SCAR_ALIGN64((size_t)B * eff_win_t * c.vocab_size * sizeof(float)) : 0ULL;
            const size_t per_win_prb_bytes = out_probs   ? SCAR_ALIGN64((size_t)B * eff_win_t * c.vocab_size * sizeof(float)) : 0ULL;
            const size_t per_win_act_bytes = out_actions ? SCAR_ALIGN64((size_t)B * eff_win_t * sizeof(uint8_t)) : 0ULL;
            const size_t per_win_tot = per_win_in_bytes + per_win_log_bytes + per_win_prb_bytes + per_win_act_bytes + 64ULL;

            uint32_t batch_wins = n_wins;
            {
                size_t cur_rt   = scar_metal_runtime_allocated_bytes(eng);
                size_t reusable = eng->seq_in_cap + eng->seq_out_cap + eng->seq_pulses_cap;
                size_t base_rt  = (cur_rt > reusable) ? (cur_rt - reusable) : 0ULL;
                size_t headroom = 64ULL * 1024ULL * 1024ULL;
                size_t avail    = (kMetalHardCapBytes > headroom && base_rt < (kMetalHardCapBytes - headroom))
                    ? ((kMetalHardCapBytes - headroom) - base_rt)
                    : 0ULL;
                size_t fit = avail / per_win_tot;
                if (fit < 1ULL) fit = 1ULL;
                if (fit < (size_t)batch_wins) batch_wins = (uint32_t)fit;
            }

            std::vector<uint32_t> win_t0(batch_wins);
            std::vector<uint32_t> win_tlen(batch_wins);
            std::vector<size_t>   win_in_off(batch_wins);
            std::vector<size_t>   win_log_off(batch_wins);
            std::vector<size_t>   win_prb_off(batch_wins);
            std::vector<size_t>   win_act_off(batch_wins);

            for (uint64_t w0_64 = 0ULL; w0_64 < (uint64_t)n_wins; w0_64 += (uint64_t)batch_wins) {
                uint32_t w0    = (uint32_t)w0_64;
                uint32_t w_cnt = (n_wins - w0 > batch_wins) ? batch_wins : (n_wins - w0);
                size_t in_total  = 0ULL;
                size_t out_total = 0ULL;

                for (uint32_t k = 0u; k < w_cnt; ++k) {
                    uint32_t t0    = (w0 + k) * eff_win_t;
                    uint32_t t_len = (T - t0 > eff_win_t) ? eff_win_t : (T - t0);
                    uint32_t bt    = B * t_len;
                    win_t0[k]     = t0;
                    win_tlen[k]   = t_len;
                    win_in_off[k] = in_total;
                    in_total     += SCAR_ALIGN64((size_t)bt);

                    if (out_logits) {
                        win_log_off[k] = out_total;
                        out_total     += SCAR_ALIGN64((size_t)bt * c.vocab_size * sizeof(float));
                    }
                    if (out_probs) {
                        win_prb_off[k] = out_total;
                        out_total     += SCAR_ALIGN64((size_t)bt * c.vocab_size * sizeof(float));
                    }
                    if (out_actions) {
                        win_act_off[k] = out_total;
                        out_total     += SCAR_ALIGN64((size_t)bt * sizeof(uint8_t));
                    }
                }

                size_t pulses_need = (size_t)w_cnt * 8ULL * sizeof(uint32_t);
                size_t in_req  = SCAR_ALIGN64(in_total > 0ULL ? in_total : 64ULL);
                size_t pls_req = SCAR_ALIGN64(pulses_need > 0ULL ? pulses_need : 64ULL);
                size_t out_req = (out_total > 0ULL) ? SCAR_ALIGN64(out_total) : 0ULL;
                if (in_req > eng->seq_in_cap)       { eng->seq_in_buf = nil;     eng->seq_in_cap = 0; }
                if (pls_req > eng->seq_pulses_cap)  { eng->seq_pulses_buf = nil; eng->seq_pulses_cap = 0; }
                if (out_req == 0ULL || out_req > eng->seq_out_cap) { eng->seq_out_buf = nil; eng->seq_out_cap = 0; }
                const size_t cur_rt_now = scar_metal_runtime_allocated_bytes(eng);
                const size_t add_in  = (eng->seq_in_buf == nil) ? in_req : 0ULL;
                const size_t add_pls = (eng->seq_pulses_buf == nil) ? pls_req : 0ULL;
                const size_t add_out = (out_req > 0ULL && eng->seq_out_buf == nil) ? out_req : 0ULL;
                if (add_in > kMetalHardCapBytes ||
                    add_pls > (kMetalHardCapBytes - add_in) ||
                    add_out > (kMetalHardCapBytes - add_in - add_pls) ||
                    cur_rt_now > (kMetalHardCapBytes - add_in - add_pls - add_out)) {
                    if (eng->seq_in_cap > in_req)      { eng->seq_in_buf = nil;     eng->seq_in_cap = 0; }
                    if (eng->seq_pulses_cap > pls_req) { eng->seq_pulses_buf = nil; eng->seq_pulses_cap = 0; }
                    if (eng->seq_out_cap > out_req)    { eng->seq_out_buf = nil;    eng->seq_out_cap = 0; }
                }
                if (ensure_grow_buffer(eng, eng->seq_in_buf, eng->seq_in_cap, in_total) != 0 ||
                    ensure_grow_buffer(eng, eng->seq_pulses_buf, eng->seq_pulses_cap, pulses_need) != 0 ||
                    (out_total > 0ULL && ensure_grow_buffer(eng, eng->seq_out_buf, eng->seq_out_cap, out_total) != 0)) {
                    return -4;
                }

                uint8_t* seq_in_ptr = static_cast<uint8_t*>([eng->seq_in_buf contents]);
                for (uint32_t k = 0u; k < w_cnt; ++k) {
                    uint32_t t0    = win_t0[k];
                    uint32_t t_len = win_tlen[k];
                    uint8_t* dst   = seq_in_ptr + win_in_off[k];
                    for (uint32_t b = 0u; b < B; ++b) {
                        memcpy(dst + (size_t)b * t_len, byte_ids + (size_t)b * T + t0, t_len);
                    }
                }

                id<MTLCommandBuffer> cmd = [eng->queue commandBuffer];
                for (uint32_t k = 0u; k < w_cnt; ++k) {
                    uint32_t t_len = win_tlen[k];
                    uint32_t bt    = B * t_len;

                    id<MTLBlitCommandEncoder> blit_in = [cmd blitCommandEncoder];
                    [blit_in copyFromBuffer:eng->seq_in_buf
                               sourceOffset:(NSUInteger)win_in_off[k]
                                   toBuffer:eng->ws_buf
                          destinationOffset:(NSUInteger)eng->off_byte_ids
                                       size:(NSUInteger)SCAR_ALIGN64((size_t)bt)];
                    [blit_in endEncoding];

                    id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
                    encode_sequence_window(enc, eng, state, st_buf, live_uscar_valid, B, t_len);
                    [enc endEncoding];

                    id<MTLBlitCommandEncoder> blit_out = [cmd blitCommandEncoder];
                    [blit_out copyFromBuffer:eng->ws_buf
                                sourceOffset:(NSUInteger)eng->off_tier_counts
                                    toBuffer:eng->seq_pulses_buf
                           destinationOffset:(NSUInteger)((size_t)k * 8ULL * sizeof(uint32_t))
                                        size:(NSUInteger)(8ULL * sizeof(uint32_t))];
                    if (out_logits) {
                        [blit_out copyFromBuffer:eng->ws_buf
                                    sourceOffset:(NSUInteger)eng->off_logits
                                        toBuffer:eng->seq_out_buf
                               destinationOffset:(NSUInteger)win_log_off[k]
                                            size:(NSUInteger)((size_t)bt * c.vocab_size * sizeof(float))];
                    }
                    if (out_probs) {
                        [blit_out copyFromBuffer:eng->ws_buf
                                    sourceOffset:(NSUInteger)eng->off_probs
                                        toBuffer:eng->seq_out_buf
                               destinationOffset:(NSUInteger)win_prb_off[k]
                                            size:(NSUInteger)((size_t)bt * c.vocab_size * sizeof(float))];
                    }
                    if (out_actions) {
                        [blit_out copyFromBuffer:eng->ws_buf
                                    sourceOffset:(NSUInteger)eng->off_actions
                                        toBuffer:eng->seq_out_buf
                               destinationOffset:(NSUInteger)win_act_off[k]
                                            size:(NSUInteger)SCAR_ALIGN64((size_t)bt * sizeof(uint8_t))];
                    }
                    [blit_out endEncoding];
                }

                if (scar_metal_commit_and_wait_common(cmd, -5) != 0) {
                    return -5;
                }

                const uint32_t* pulses_ptr = static_cast<const uint32_t*>([eng->seq_pulses_buf contents]);
                const uint8_t*  seq_out_ptr = (out_total > 0ULL) ? static_cast<const uint8_t*>([eng->seq_out_buf contents]) : nullptr;

                for (uint32_t k = 0u; k < w_cnt; ++k) {
                    accum_tier_counts(pulses_ptr + (size_t)k * 8ULL);
                    if (seq_out_ptr == nullptr) continue;

                    uint32_t t0    = win_t0[k];
                    uint32_t t_len = win_tlen[k];
                    const float*   src_logits  = out_logits  ? reinterpret_cast<const float*>(seq_out_ptr + win_log_off[k]) : nullptr;
                    const float*   src_probs   = out_probs   ? reinterpret_cast<const float*>(seq_out_ptr + win_prb_off[k]) : nullptr;
                    const uint8_t* src_actions = out_actions ? (seq_out_ptr + win_act_off[k]) : nullptr;

                    for (uint32_t b = 0u; b < B; ++b) {
                        if (out_logits) {
                            memcpy(out_logits + ((size_t)b * T + t0) * c.vocab_size,
                                   src_logits + ((size_t)b * t_len) * c.vocab_size,
                                   (size_t)t_len * c.vocab_size * sizeof(float));
                        }
                        if (out_probs) {
                            memcpy(out_probs + ((size_t)b * T + t0) * c.vocab_size,
                                   src_probs + ((size_t)b * t_len) * c.vocab_size,
                                   (size_t)t_len * c.vocab_size * sizeof(float));
                        }
                        if (out_actions) {
                            memcpy(out_actions + (size_t)b * T + t0,
                                   src_actions + (size_t)b * t_len,
                                   (size_t)t_len * sizeof(uint8_t));
                        }
                    }
                }
            }
        }

        if (out_num_pulses) {
            *out_num_pulses = total_pulses_accum;
        }
        return 0;
    }
}

int scar_metal_point_flow_3d_infer(
    ScarMetalEngine* eng,
    const float* z_world,
    uint32_t num_points,
    uint32_t num_steps,
    float* out_xyz
) {
    if (!eng || !z_world || num_points == 0u || num_steps == 0u || !out_xyz ||
        (size_t)num_points > SIZE_MAX / (3ULL * sizeof(float))) {
        return -1;
    }
    if (eng->cfg.enable_point_3d == 0u ||
        !eng->desc_by_lid.count((uint16_t)SCAR_LID_POINT3D_POLES) ||
        !eng->desc_by_lid.count((uint16_t)SCAR_LID_POINT3D_VEL_E8)) {
        return -2;
    }

    const uint32_t dw = eng->cfg.d_world;
    const uint32_t tile_pts = 128u;
    const uint32_t max_chunk_pts = (num_points <= 32768u) ? num_points : 32768u;
    const Point3DWsLayout p3d_l = compute_p3d_ws_layout(dw, max_chunk_pts);

    /* Enforce strict <= 4 MiB workspace envelope (actual ~1.15 MiB even at d_world = 2048!) */
    if (p3d_l.total_bytes > kPointFlow3DMaxWsBytes) {
        return -3;
    }

    @autoreleasepool {
        if (ensure_grow_buffer(eng, eng->p3d_ws_buf, eng->p3d_ws_cap, p3d_l.total_bytes) != 0) {
            return -4;
        }
        id<MTLBuffer> p3d_buf = eng->p3d_ws_buf;
        uint8_t* raw = static_cast<uint8_t*>([p3d_buf contents]);
        memcpy(raw + p3d_l.o_zw_in, z_world, (size_t)dw * sizeof(float));

        const float dt = 1.0f / (float)num_steps;
        const bool multi_chunk = (num_points > max_chunk_pts);
        if (multi_chunk) {
            if (ensure_grow_buffer(eng, eng->p3d_out_buf, eng->p3d_out_cap,
                                   (size_t)num_points * 3ULL * sizeof(float)) != 0) {
                return -4;
            }
        }

        id<MTLCommandBuffer> cmd = [eng->queue commandBuffer];
        for (uint64_t chunk_p0_64 = 0ULL; chunk_p0_64 < (uint64_t)num_points; chunk_p0_64 += (uint64_t)max_chunk_pts) {
            uint32_t chunk_p0  = (uint32_t)chunk_p0_64;
            uint32_t chunk_cnt = (num_points - chunk_p0 > max_chunk_pts)
                ? max_chunk_pts
                : (num_points - chunk_p0);

            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];

            HostPoint3DParams p_init = {dw, num_points, chunk_p0, chunk_cnt, 0.0f, dt, 0, 0};
            [enc setComputePipelineState:eng->pso_p3d_init];
            [enc setBytes:&p_init length:sizeof(p_init) atIndex:0];
            [enc setBuffer:p3d_buf offset:(NSUInteger)p3d_l.o_zw_in atIndex:1];
            bind_sfield_or_zero(enc, eng, SCAR_LID_POINT3D_POLES, 2);
            [enc setBuffer:p3d_buf offset:(NSUInteger)p3d_l.o_zw_u atIndex:3];
            [enc setBuffer:p3d_buf offset:(NSUInteger)p3d_l.o_wcap atIndex:4];
            [enc setBuffer:p3d_buf offset:(NSUInteger)p3d_l.o_cent atIndex:5];
            [enc setBuffer:p3d_buf offset:(NSUInteger)p3d_l.o_xyz atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

            for (uint32_t step = 0u; step < num_steps; ++step) {
                float tau = (float)step * dt;
                for (uint32_t tile_off = 0u; tile_off < chunk_cnt; tile_off += tile_pts) {
                    uint32_t t_cnt = (tile_off + tile_pts <= chunk_cnt) ? tile_pts : (chunk_cnt - tile_off);
                    HostPoint3DParams pp = {dw, num_points, tile_off, t_cnt, tau, dt, 0, 0};

                    [enc setComputePipelineState:eng->pso_p3d_prep];
                    [enc setBytes:&pp length:sizeof(pp) atIndex:0];
                    [enc setBuffer:p3d_buf offset:(NSUInteger)p3d_l.o_zw_u atIndex:1];
                    [enc setBuffer:p3d_buf offset:(NSUInteger)p3d_l.o_xyz atIndex:2];
                    [enc setBuffer:p3d_buf offset:(NSUInteger)p3d_l.o_vel_in atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(t_cnt, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

                    encode_e8_ternary_gemm(
                        enc, eng, SCAR_LID_POINT3D_VEL_E8, SCAR_LID_POINT3D_VEL_TA, SCAR_LID_POINT3D_VEL_TB,
                        p3d_buf, p3d_l.o_vel_in, p3d_buf, p3d_l.o_vel_out, t_cnt, 0u, 0u
                    );

                    [enc setComputePipelineState:eng->pso_p3d_step];
                    [enc setBytes:&pp length:sizeof(pp) atIndex:0];
                    bind_sfield_or_zero(enc, eng, SCAR_LID_POINT3D_POLES, 1);
                    [enc setBuffer:p3d_buf offset:(NSUInteger)p3d_l.o_wcap atIndex:2];
                    [enc setBuffer:p3d_buf offset:(NSUInteger)p3d_l.o_cent atIndex:3];
                    [enc setBuffer:p3d_buf offset:(NSUInteger)p3d_l.o_vel_out atIndex:4];
                    [enc setBuffer:p3d_buf offset:(NSUInteger)p3d_l.o_xyz atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake((t_cnt + 63u) / 64u, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                }
            }
            [enc endEncoding];

            if (multi_chunk) {
                id<MTLBlitCommandEncoder> blit = [cmd blitCommandEncoder];
                [blit copyFromBuffer:p3d_buf
                        sourceOffset:(NSUInteger)p3d_l.o_xyz
                            toBuffer:eng->p3d_out_buf
                   destinationOffset:(NSUInteger)((size_t)chunk_p0 * 3ULL * sizeof(float))
                                size:(NSUInteger)((size_t)chunk_cnt * 3ULL * sizeof(float))];
                [blit endEncoding];
            }
        }

        if (scar_metal_commit_and_wait_common(cmd, -5) != 0) {
            return -5;
        }

        if (multi_chunk) {
            memcpy(out_xyz, [eng->p3d_out_buf contents], (size_t)num_points * 3ULL * sizeof(float));
        } else {
            memcpy(out_xyz, raw + p3d_l.o_xyz, (size_t)num_points * 3ULL * sizeof(float));
        }
    }
    return 0;
}

int scar_metal_encode_world_prompt(
    const ScarMetalEngine* eng,
    const uint8_t* utf8_bytes,
    uint32_t len,
    float* out_z_world
) {
    if (!eng || !eng->sfield_zc.mmap_ptr || !out_z_world) return -1;
    auto it_bw = eng->desc_by_lid.find((uint16_t)SCAR_LID_BYTE_WORLD_POLES);
    if (it_bw == eng->desc_by_lid.end()) return -2;

    const uint8_t* base = static_cast<const uint8_t*>(eng->sfield_zc.mmap_ptr);
    const float* byte_world_poles = reinterpret_cast<const float*>(base + it_bw->second.byte_offset);
    const uint32_t V  = eng->cfg.vocab_size;
    const uint32_t dw = eng->cfg.d_world;
    if (V == 0u || dw == 0u) return -1;

    scar_encode_world_prompt_f32(byte_world_poles, V, dw, utf8_bytes, (size_t)len, out_z_world);

    auto it_gu = eng->desc_by_lid.find((uint16_t)SCAR_LID_GOLDEN_U_LANG);
    if (it_gu != eng->desc_by_lid.end()) {
        const float* golden_u_lang = reinterpret_cast<const float*>(base + it_gu->second.byte_offset);
        scar_goldenslice_project_f32(out_z_world, golden_u_lang, dw, 1, out_z_world);
    }
    return 0;
}

int scar_metal_speculative_ghost_jump(
    ScarMetalEngine* eng,
    const ScarBusStateO1* state,
    VirtualGhostJumpDelta* gj,
    const uint8_t* prefix_bytes,
    uint32_t prefix_len,
    float anti_loop_penalty,
    uint8_t* out_best_branch_bytes,
    float* out_branch_scores
) {
    if (!eng || !state || !state->arena_ptr || !gj ||
        state->batch_size == 0u || gj->max_branches == 0u || gj->horizon_steps == 0u ||
        !out_best_branch_bytes || (prefix_len > 0u && !prefix_bytes)) {
        return -1;
    }
    id<MTLBuffer> st_buf = nil;
    int val_rc = validate_metal_bus_state(eng, state, 0u, &st_buf);
    if (val_rc != 0) return val_rc;

    const uint32_t K_br = (gj->max_branches <= SCAR_GHOST_MAX_BRANCHES) ? gj->max_branches : SCAR_GHOST_MAX_BRANCHES;
    const uint32_t H_st = (gj->horizon_steps <= SCAR_GHOST_MAX_HORIZON) ? gj->horizon_steps : SCAR_GHOST_MAX_HORIZON;
    const uint32_t H1   = H_st + 1u;
    const ScarEngineConfig& c = eng->cfg;
    const uint32_t V  = c.vocab_size;
    const uint32_t df = c.d_form;
    const uint32_t dw = c.d_world;
    const uint32_t db = c.d_bus;
    const uint32_t dk = c.d_key;
    const uint32_t G  = (c.num_subspaces > 0u) ? c.num_subspaces : 4u;
    const uint32_t rl = state->ring_len;
    const uint32_t bs = state->biorth_slots;
    if (V == 0u || V > 65535u || df == 0u || dw == 0u || db == 0u || dk == 0u || gj->d_world != dw ||
        df > 4096u || dw > 4096u || db > 4096u || dk > 4096u || (db % G) != 0u) {
        return -1;
    }

    auto it_qkv = eng->desc_by_lid.find((uint16_t)SCAR_LID_BUS_QKV_E8);
    if (it_qkv == eng->desc_by_lid.end() || it_qkv->second.rows < (2u * dk + db + G)) {
        return -1;
    }
    const uint32_t out_qkv = it_qkv->second.rows;

    /* Single-source Law-1 validation of optional host VirtualGhostJumpDelta arena (10 spans, incl. off_work_f32) */
    bool populate_gj_arena = false;
    ScarGhostArenaHeader gj_hdr = {};
    if (gj->delta_arena != nullptr) {
        uint32_t min_d_cap = 64u;
        if (df > min_d_cap) min_d_cap = df;
        if (dw > min_d_cap) min_d_cap = dw;
        if (db > min_d_cap) min_d_cap = db;
        if (dk > min_d_cap) min_d_cap = dk;
        if (G  > min_d_cap) min_d_cap = G;
        if (scar_ghost_arena_verify_header(gj->delta_arena, gj->byte_footprint, K_br, H_st, min_d_cap, &gj_hdr) != 0) {
            return -1;
        }
        populate_gj_arena = true;
    }

    const bool live_uscar_valid = refresh_live_uscar_header(eng);
    const NSUInteger uscar_uq_tg = scar_metal_clamped_tg_256_simd32(eng->pso_uscar_query);
    const bool has_uscar_live   = live_uscar_valid &&
                                  (eng->uscar_hdr.num_cartridges > 0u) &&
                                  (eng->uscar_hdr.num_buckets > 0u) &&
                                  (eng->uscar_hdr.d_world == dw) &&
                                  (eng->uscar_hdr.d_bus == db) &&
                                  eng->uscar_zc.has_single_buffer() &&
                                  (uscar_uq_tg >= 32u);

    const bool has_golden_u = (eng->desc_by_lid.count((uint16_t)SCAR_LID_GOLDEN_U_LANG) > 0u);
    const bool has_bs       = (c.lean_mode == 0u) && (eng->desc_by_lid.count((uint16_t)SCAR_LID_BEHRENS_SCHARF) > 0u);
    const bool has_tri      = (c.lean_mode == 0u) &&
                              (eng->desc_by_lid.count((uint16_t)SCAR_LID_TRI_COMPASS_E8) > 0u) &&
                              has_golden_u && (state->h_origin != nullptr) && (state->h_prev != nullptr);
    const bool has_val_pole = (c.lean_mode == 0u) && (eng->desc_by_lid.count((uint16_t)SCAR_LID_VALUE_POLE) > 0u);
    const bool has_h_prev   = (state->h_prev != nullptr);
    const bool has_h_origin = (state->h_origin != nullptr);

    /* Optional Cycle-0 geodesic lookahead (exact match to scar_engine_cpu.c:2737-2806) */
    uint32_t full_rb_f = 0u, rb_f = 0u, in_ff_padded = 0u;
    uint32_t full_rb_w = 0u, rb_w = 0u, in_fw_padded = 0u;
    bool flow_f_active = false, flow_w_active = false;
    if (c.num_cycles > 0u) {
        auto it_ff = eng->desc_by_lid.find((uint16_t)SCAR_LID_FLOW_F_E8(0));
        if (it_ff != eng->desc_by_lid.end()) {
            full_rb_f = it_ff->second.rows / (2u * df);
            rb_f = (c.base_rank <= SCAR_GHOST_FLOW_RANK_CAP) ? c.base_rank : SCAR_GHOST_FLOW_RANK_CAP;
            if (rb_f > full_rb_f) rb_f = full_rb_f;
            in_ff_padded = it_ff->second.cols;
            flow_f_active = (rb_f > 0u) &&
                (scar_op_is_active(it_ff->second.tau_base, it_ff->second.rank, it_ff->second.gamma_scar) != 0);
        }
        auto it_fw = eng->desc_by_lid.find((uint16_t)SCAR_LID_FLOW_W_E8(0));
        if (it_fw != eng->desc_by_lid.end()) {
            full_rb_w = it_fw->second.rows / (2u * dw);
            rb_w = (c.base_rank <= SCAR_GHOST_FLOW_RANK_CAP) ? c.base_rank : SCAR_GHOST_FLOW_RANK_CAP;
            if (rb_w > full_rb_w) rb_w = full_rb_w;
            in_fw_padded = it_fw->second.cols;
            flow_w_active = (rb_w > 0u) &&
                (scar_op_is_active(it_fw->second.tau_base, it_fw->second.rank, it_fw->second.gamma_scar) != 0);
        }
    }
    const uint32_t max_in_flow   = (in_ff_padded > in_fw_padded) ? in_ff_padded : in_fw_padded;
    const uint32_t max_gen_elems = ((rb_f * df) > (rb_w * dw)) ? (rb_f * df) : (rb_w * dw);

    const uint32_t pref_tail = (prefix_len <= SCAR_RECENT_BYTES_CAP) ? prefix_len : SCAR_RECENT_BYTES_CAP;
    const uint32_t rep_tail_byte = (prefix_len >= 2u && prefix_bytes[prefix_len - 1u] == prefix_bytes[prefix_len - 2u])
        ? (uint32_t)prefix_bytes[prefix_len - 1u]
        : 0u;
    const float pen = scar_core_ghost_clamp_penalty_f32(anti_loop_penalty);

    /* Device workspace inside eng->gj_ws_buf (zero 2048 threadgroup SRAM limits!) */
    size_t off = 0ULL;
    auto push_b = [&](size_t nb) -> size_t {
        size_t o = off;
        off += SCAR_ALIGN64(nb > 0ULL ? nb : 64ULL);
        return o;
    };
    const size_t o_pref        = push_b((size_t)SCAR_RECENT_BYTES_CAP);
    const size_t o_ctx         = push_b((size_t)K_br * (size_t)SCAR_RECENT_BYTES_CAP);
    const size_t o_clen        = push_b((size_t)K_br * sizeof(uint32_t));
    const size_t o_cur_byte    = push_b((size_t)K_br * sizeof(uint32_t));
    const size_t o_cum_score   = push_b((size_t)K_br * sizeof(float));
    const size_t o_seed_bytes  = push_b((size_t)K_br * sizeof(uint8_t));
    const size_t o_hf_raw      = push_b((size_t)K_br * df * sizeof(float));
    const size_t o_hw_raw      = push_b((size_t)K_br * dw * sizeof(float));
    const size_t o_hf_flow     = push_b((size_t)K_br * df * sizeof(float));
    const size_t o_hw_flow     = push_b((size_t)K_br * dw * sizeof(float));
    const size_t o_x_qkv       = push_b((size_t)K_br * (df + dw) * sizeof(float));
    const size_t o_y_qkv       = push_b((size_t)K_br * out_qkv * sizeof(float));
    const size_t o_tri_in      = push_b(has_tri ? ((size_t)K_br * 3u * dw * sizeof(float)) : 64ULL);
    const size_t o_tri_out     = push_b(has_tri ? ((size_t)K_br * db * sizeof(float)) : 64ULL);
    const size_t o_uscar_y     = push_b(has_uscar_live ? ((size_t)K_br * db * sizeof(float)) : 64ULL);
    const size_t o_bus_p       = push_b((size_t)K_br * db * sizeof(float));
    const size_t o_virt_kprev  = push_b((size_t)K_br * dk * sizeof(float));
    const size_t o_virt_has_kp = push_b((size_t)K_br * sizeof(uint32_t));
    const size_t o_virt_horig  = push_b((size_t)dw * sizeof(float));
    const size_t o_virt_hprev  = push_b((size_t)K_br * dw * sizeof(float));
    const size_t o_virt_dk     = push_b((size_t)K_br * H1 * dk * sizeof(float));
    const size_t o_virt_du     = push_b((size_t)K_br * H1 * db * sizeof(float));
    const size_t o_virt_gm     = push_b((size_t)K_br * H1 * G * sizeof(float));
    const size_t o_q_tmp       = push_b((size_t)K_br * dk * sizeof(float));
    const size_t o_k_tmp       = push_b((size_t)K_br * dk * sizeof(float));
    const size_t o_v_tmp       = push_b((size_t)K_br * db * sizeof(float));
    const size_t o_cond        = push_b((c.num_cycles > 0u && max_in_flow > 0u) ? ((size_t)K_br * max_in_flow * sizeof(float)) : 64ULL);
    const size_t o_u_gen       = push_b((c.num_cycles > 0u && max_gen_elems > 0u) ? ((size_t)K_br * max_gen_elems * sizeof(float)) : 64ULL);
    const size_t o_v_gen       = push_b((c.num_cycles > 0u && max_gen_elems > 0u) ? ((size_t)K_br * max_gen_elems * sizeof(float)) : 64ULL);
    const size_t o_logits      = push_b((size_t)K_br * V * sizeof(float));
    const size_t o_probs       = push_b((size_t)K_br * V * sizeof(float));
    const size_t o_root_logits = push_b((size_t)V * sizeof(float));
    const size_t o_root_probs  = push_b((size_t)V * sizeof(float));
    const size_t o_root_hw_raw = push_b((size_t)dw * sizeof(float));
    const size_t o_vhw_flow    = push_b((size_t)K_br * H_st * dw * sizeof(float));
    const size_t o_vhw_raw     = push_b((size_t)K_br * H_st * dw * sizeof(float));
    const size_t o_bbytes      = push_b((size_t)K_br * H_st * sizeof(uint8_t));
    const size_t o_bscores     = push_b((size_t)K_br * sizeof(float));

    @autoreleasepool {
        if (ensure_grow_buffer(eng, eng->gj_ws_buf, eng->gj_ws_cap, off) != 0) {
            return -4;
        }
        id<MTLBuffer> uscar_gj_buf = nil;
        if (has_uscar_live) {
            (void)eng->uscar_zc.get_single_buffer(&uscar_gj_buf);
        }
        id<MTLBuffer> gj_buf = eng->gj_ws_buf;
        uint8_t* gj_raw = static_cast<uint8_t*>([gj_buf contents]);
        if (pref_tail > 0u) {
            memcpy(gj_raw + o_pref, prefix_bytes + (prefix_len - pref_tail), pref_tail);
        }

        const uint8_t* st_raw = static_cast<const uint8_t*>(state->arena_ptr);
        auto st_off = [&](const void* sub_ptr) -> NSUInteger {
            return (NSUInteger)(static_cast<const uint8_t*>(sub_ptr) - st_raw);
        };

        HostGhostJumpParams gp_base = {};
        gp_base.V                        = V;
        gp_base.df                       = df;
        gp_base.dw                       = dw;
        gp_base.db                       = db;
        gp_base.dk                       = dk;
        gp_base.num_subspaces            = G;
        gp_base.ring_len                 = rl;
        gp_base.biorth_slots             = bs;
        gp_base.prefix_len               = pref_tail;
        gp_base.K_br                     = K_br;
        gp_base.H_st                     = H_st;
        gp_base.out_qkv                  = out_qkv;
        gp_base.in_ff_padded             = flow_f_active ? in_ff_padded : 0u;
        gp_base.in_fw_padded             = flow_w_active ? in_fw_padded : 0u;
        gp_base.anti_loop_penalty        = pen;
        gp_base.lean_mode                = c.lean_mode ? 1u : 0u;
        gp_base.has_golden_u             = has_golden_u ? 1u : 0u;
        gp_base.has_behrens_scharf       = has_bs ? 1u : 0u;
        gp_base.has_tri_compass          = has_tri ? 1u : 0u;
        gp_base.has_uscar                = has_uscar_live ? 1u : 0u;
        gp_base.has_value_pole           = has_val_pole ? 1u : 0u;
        gp_base.has_h_prev               = has_h_prev ? 1u : 0u;
        gp_base.has_h_origin             = has_h_origin ? 1u : 0u;
        gp_base.enable_proper_time_phase = c.enable_proper_time_phase ? 1u : 0u;
        gp_base.num_cycles               = c.num_cycles;
        gp_base.rep_tail_byte            = rep_tail_byte;
        gp_base.enable_scache_mh         = (c.enable_scache_mh != 0u) ? 1u : 0u;

        /* Single MTLCommandBuffer + single MTLComputeCommandEncoder for entire root + H_st rollout (ZERO mid-rollout syncs!) */
        id<MTLCommandBuffer> cmd = [eng->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];

        auto encode_ghost_step = [&](uint32_t step_idx, uint32_t n_rows) {
            HostGhostJumpParams gp = gp_base;
            gp.step_idx = step_idx;
            gp.n_rows   = n_rows;

            /* Stage 1: Canonical 7-Tap Fibonacci Wave + Rep + Morpheme Span + GoldenSlice + x_qkv + Tri-Compass Input */
            [enc setComputePipelineState:eng->pso_gj_wave_goldenslice];
            [enc setBytes:&gp length:sizeof(gp) atIndex:0];
            [enc setBuffer:st_buf offset:st_off(state->recent_bytes) atIndex:1];
            [enc setBuffer:st_buf offset:st_off(state->recent_len)   atIndex:2];
            [enc setBuffer:gj_buf offset:(NSUInteger)o_pref          atIndex:3];
            if (has_h_origin) {
                [enc setBuffer:st_buf offset:st_off(state->h_origin) atIndex:4];
            } else {
                [enc setBuffer:eng->zero_pad_buf offset:0 atIndex:4];
            }
            if (has_h_prev) {
                [enc setBuffer:st_buf offset:st_off(state->h_prev) atIndex:5];
            } else {
                [enc setBuffer:eng->zero_pad_buf offset:0 atIndex:5];
            }
            [enc setBuffer:st_buf offset:st_off(state->k_prev)       atIndex:6];
            [enc setBuffer:st_buf offset:st_off(state->has_prev_key) atIndex:7];
            bind_sfield_or_zero(enc, eng, SCAR_LID_BYTE_FORM_POLES, 8);
            bind_sfield_or_zero(enc, eng, SCAR_LID_BYTE_WORLD_POLES, 9);
            bind_sfield_or_zero(enc, eng, SCAR_LID_GOLDEN_U_LANG, 10);
            bind_sfield_or_zero(enc, eng, SCAR_LID_HEAD_SCALARS, 11);
            [enc setBuffer:gj_buf offset:(NSUInteger)o_ctx         atIndex:12];
            [enc setBuffer:gj_buf offset:(NSUInteger)o_clen        atIndex:13];
            [enc setBuffer:gj_buf offset:(NSUInteger)o_cur_byte    atIndex:14];
            [enc setBuffer:gj_buf offset:(NSUInteger)o_virt_kprev  atIndex:15];
            [enc setBuffer:gj_buf offset:(NSUInteger)o_virt_has_kp atIndex:16];
            [enc setBuffer:gj_buf offset:(NSUInteger)o_virt_horig  atIndex:17];
            [enc setBuffer:gj_buf offset:(NSUInteger)o_virt_hprev  atIndex:18];
            [enc setBuffer:gj_buf offset:(NSUInteger)o_hf_raw      atIndex:19];
            [enc setBuffer:gj_buf offset:(NSUInteger)o_hw_raw      atIndex:20];
            [enc setBuffer:gj_buf offset:(NSUInteger)o_hf_flow     atIndex:21];
            [enc setBuffer:gj_buf offset:(NSUInteger)o_hw_flow     atIndex:22];
            [enc setBuffer:gj_buf offset:(NSUInteger)o_x_qkv       atIndex:23];
            [enc setBuffer:gj_buf offset:(NSUInteger)o_tri_in      atIndex:24];
            [enc setBuffer:gj_buf offset:(NSUInteger)o_root_hw_raw atIndex:25];
            [enc setBuffer:gj_buf offset:(NSUInteger)o_vhw_raw     atIndex:26];
            [enc dispatchThreadgroups:MTLSizeMake(n_rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(scar_metal_clamped_tg_256(eng->pso_gj_wave_goldenslice), 1, 1)];

            /* Stage 2a: Existing BUS_QKV_E8 (+ 2-bit Ternary Scar) GEMM -> True d_key Projection */
            encode_e8_ternary_gemm(
                enc, eng,
                (uint16_t)SCAR_LID_BUS_QKV_E8,
                (uint16_t)SCAR_LID_BUS_QKV_TERN_A,
                (uint16_t)SCAR_LID_BUS_QKV_TERN_B,
                gj_buf, o_x_qkv, gj_buf, o_y_qkv,
                n_rows, 0u, 0u
            );

            /* Stage 2b: Optional TRI_COMPASS_E8 (+ 2-bit Ternary Scar) GEMM */
            if (has_tri) {
                encode_e8_ternary_gemm(
                    enc, eng,
                    (uint16_t)SCAR_LID_TRI_COMPASS_E8,
                    (uint16_t)SCAR_LID_TRI_COMPASS_TERN_A,
                    (uint16_t)SCAR_LID_TRI_COMPASS_TERN_B,
                    gj_buf, o_tri_in, gj_buf, o_tri_out,
                    n_rows, 0u, 0u
                );
            }

            /* Stage 2c: Optional Zero-Copy .uscar v2 O(1) Cartridge Lookup (count_hits = 0 for speculative probe) */
            if (has_uscar_live) {
                HostUscarQueryParams up;
                scar_uscar_init_query_params(
                    &eng->uscar_hdr, n_rows, 0u, (uint64_t)eng->uscar_zc.file_len, &up);
                [enc setComputePipelineState:eng->pso_uscar_query];
                [enc setBytes:&up length:sizeof(up) atIndex:0];
                [enc setBuffer:gj_buf offset:(NSUInteger)o_hw_flow atIndex:1];
                [enc setBuffer:eng->lut_e8_buf offset:0            atIndex:2];
                [enc setBuffer:uscar_gj_buf offset:0               atIndex:3];
                [enc setBuffer:gj_buf offset:(NSUInteger)o_uscar_y atIndex:4];
                [enc setBuffer:eng->zero_pad_buf offset:0          atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(n_rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(uscar_uq_tg, 1, 1)];
            }

            /* Stage 3: True d_key Read-Only SCache (Behrens-Scharf + 1-Hop + W_fast/WY + Ring + Biorth + Sat + SO2) */
            [enc setComputePipelineState:eng->pso_gj_scache_ro_dkey];
            [enc setBytes:&gp length:sizeof(gp) atIndex:0];
            [enc setBuffer:gj_buf offset:(NSUInteger)o_y_qkv atIndex:1];
            bind_sfield_or_zero(enc, eng, SCAR_LID_BEHRENS_SCHARF, 2);
            bind_sfield_or_zero(enc, eng, SCAR_LID_HEAD_SCALARS, 3);
            [enc setBuffer:gj_buf offset:(NSUInteger)o_tri_out atIndex:4];
            [enc setBuffer:gj_buf offset:(NSUInteger)o_uscar_y atIndex:5];
            [enc setBuffer:st_buf offset:st_off(state->w_fast) atIndex:6];
            if (rl > 0u && state->ring_keys && state->ring_vals && state->ring_valid) {
                [enc setBuffer:st_buf offset:st_off(state->ring_keys)  atIndex:7];
                [enc setBuffer:st_buf offset:st_off(state->ring_vals)  atIndex:8];
                [enc setBuffer:st_buf offset:st_off(state->ring_valid) atIndex:9];
            } else {
                [enc setBuffer:eng->zero_pad_buf offset:0 atIndex:7];
                [enc setBuffer:eng->zero_pad_buf offset:0 atIndex:8];
                [enc setBuffer:eng->zero_pad_buf offset:0 atIndex:9];
            }
            if (bs > 0u && state->biorth_keys && state->biorth_dual_keys && state->biorth_vals && state->biorth_valid) {
                [enc setBuffer:st_buf offset:st_off(state->biorth_keys)      atIndex:10];
                [enc setBuffer:st_buf offset:st_off(state->biorth_dual_keys) atIndex:11];
                [enc setBuffer:st_buf offset:st_off(state->biorth_vals)      atIndex:12];
                [enc setBuffer:st_buf offset:st_off(state->biorth_valid)     atIndex:13];
            } else {
                [enc setBuffer:eng->zero_pad_buf offset:0 atIndex:10];
                [enc setBuffer:eng->zero_pad_buf offset:0 atIndex:11];
                [enc setBuffer:eng->zero_pad_buf offset:0 atIndex:12];
                [enc setBuffer:eng->zero_pad_buf offset:0 atIndex:13];
            }
            if (state->proper_time != nullptr) {
                [enc setBuffer:st_buf offset:st_off(state->proper_time) atIndex:14];
            } else {
                [enc setBuffer:eng->zero_pad_buf offset:0 atIndex:14];
            }
            [enc setBuffer:gj_buf offset:(NSUInteger)o_virt_kprev  atIndex:15];
            [enc setBuffer:gj_buf offset:(NSUInteger)o_virt_has_kp atIndex:16];
            [enc setBuffer:gj_buf offset:(NSUInteger)o_virt_dk     atIndex:17];
            [enc setBuffer:gj_buf offset:(NSUInteger)o_virt_du     atIndex:18];
            [enc setBuffer:gj_buf offset:(NSUInteger)o_virt_gm     atIndex:19];
            [enc setBuffer:gj_buf offset:(NSUInteger)o_q_tmp       atIndex:20];
            [enc setBuffer:gj_buf offset:(NSUInteger)o_k_tmp       atIndex:21];
            [enc setBuffer:gj_buf offset:(NSUInteger)o_v_tmp       atIndex:22];
            [enc setBuffer:gj_buf offset:(NSUInteger)o_hf_flow     atIndex:23];
            [enc setBuffer:gj_buf offset:(NSUInteger)o_hw_flow     atIndex:24];
            [enc setBuffer:gj_buf offset:(NSUInteger)o_bus_p       atIndex:25];
            [enc setBuffer:gj_buf offset:(NSUInteger)o_cond        atIndex:26];
            [enc dispatchThreadgroups:MTLSizeMake(n_rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(scar_metal_clamped_tg_256(eng->pso_gj_scache_ro_dkey), 1, 1)];

            /* Stage 4: Optional Cycle-0 Symplectic Geodesic Step (rb <= SCAR_GHOST_FLOW_RANK_CAP, honoring v_row0 = full_rb * d!) */
            if (c.num_cycles > 0u) {
                auto encode_gj_cycle0_flow = [&](
                    bool active, uint16_t lid_e8, uint16_t lid_ta, uint16_t lid_tb,
                    uint32_t dim, uint32_t rb, uint32_t full_rb, size_t state_off,
                    bool dispatch_step, uint32_t pack_next, uint32_t next_pad
                ) {
                    if (active) {
                        const uint32_t slice_rows = rb * dim;
                        const uint32_t vrow0      = full_rb * dim;
                        const bool u_prestaged = encode_e8_ternary_gemm_slice(
                            enc, eng, lid_e8, lid_ta, lid_tb,
                            0u, slice_rows, gj_buf, o_cond, gj_buf, o_u_gen, n_rows, 0u, 0u,
                            /*reuse_prestage=*/false
                        );
                        (void)encode_e8_ternary_gemm_slice(
                            enc, eng, lid_e8, lid_ta, lid_tb,
                            vrow0, slice_rows, gj_buf, o_cond, gj_buf, o_v_gen, n_rows, 0u, 0u,
                            /*reuse_prestage=*/u_prestaged
                        );
                    }
                    if (dispatch_step) {
                        HostGjCayleyParams cp = {};
                        cp.n_rows           = n_rows;
                        cp.D                = dim;
                        cp.rb               = rb;
                        cp.do_cayley        = active ? 1u : 0u;
                        cp.dt               = SCAR_CAYLEY_FLOW_DT;
                        cp.pack_next_cond   = pack_next;
                        cp.d_bus            = db;
                        cp.next_cond_padded = next_pad;
                        [enc setComputePipelineState:eng->pso_gj_cayley_step];
                        [enc setBytes:&cp length:sizeof(cp) atIndex:0];
                        [enc setBuffer:gj_buf offset:(NSUInteger)state_off atIndex:1];
                        [enc setBuffer:gj_buf offset:(NSUInteger)o_u_gen   atIndex:2];
                        [enc setBuffer:gj_buf offset:(NSUInteger)o_v_gen   atIndex:3];
                        [enc setBuffer:gj_buf offset:(NSUInteger)o_bus_p   atIndex:4];
                        [enc setBuffer:gj_buf offset:(NSUInteger)o_cond    atIndex:5];
                        [enc dispatchThreadgroups:MTLSizeMake(n_rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(scar_metal_clamped_tg_256(eng->pso_gj_cayley_step), 1, 1)];
                    }
                };
                encode_gj_cycle0_flow(
                    flow_f_active,
                    (uint16_t)SCAR_LID_FLOW_F_E8(0), (uint16_t)SCAR_LID_FLOW_F_TA(0), (uint16_t)SCAR_LID_FLOW_F_TB(0),
                    df, rb_f, full_rb_f, o_hf_flow,
                    flow_f_active || flow_w_active,
                    flow_w_active ? 1u : 0u, flow_w_active ? in_fw_padded : 0u
                );
                encode_gj_cycle0_flow(
                    flow_w_active,
                    (uint16_t)SCAR_LID_FLOW_W_E8(0), (uint16_t)SCAR_LID_FLOW_W_TA(0), (uint16_t)SCAR_LID_FLOW_W_TB(0),
                    dw, rb_w, full_rb_w, o_hw_flow,
                    flow_w_active,
                    0u, 0u
                );
            }

            /* Stage 5: SphericalCapSimplexHead + cap_gain (m_8) + Tsallis-1.5 + Value Align + Anti-Loop */
            [enc setComputePipelineState:eng->pso_gj_readout_step];
            [enc setBytes:&gp length:sizeof(gp) atIndex:0];
            [enc setBuffer:gj_buf offset:(NSUInteger)o_hf_raw  atIndex:1];
            [enc setBuffer:gj_buf offset:(NSUInteger)o_hf_flow atIndex:2];
            [enc setBuffer:gj_buf offset:(NSUInteger)o_hw_flow atIndex:3];
            [enc setBuffer:gj_buf offset:(NSUInteger)o_bus_p   atIndex:4];
            bind_sfield_or_zero(enc, eng, SCAR_LID_OUT_FORM_ANCHORS, 5);
            bind_sfield_or_zero(enc, eng, SCAR_LID_OUT_WORLD_ANCHORS, 6);
            bind_sfield_or_zero(enc, eng, SCAR_LID_OUT_BUS_ANCHORS, 7);
            bind_sfield_or_zero(enc, eng, SCAR_LID_HEAD_SCALARS, 8);
            bind_sfield_or_zero(enc, eng, SCAR_LID_VALUE_POLE, 9);
            bind_sfield_or_zero(enc, eng, SCAR_LID_BYTE_WORLD_POLES, 10);
            if (has_h_prev) {
                [enc setBuffer:st_buf offset:st_off(state->h_prev) atIndex:11];
            } else {
                [enc setBuffer:eng->zero_pad_buf offset:0 atIndex:11];
            }
            if (bs > 0u && state->biorth_world_anchors && state->biorth_valid) {
                [enc setBuffer:st_buf offset:st_off(state->biorth_world_anchors) atIndex:12];
                [enc setBuffer:st_buf offset:st_off(state->biorth_valid)         atIndex:13];
            } else {
                [enc setBuffer:eng->zero_pad_buf offset:0 atIndex:12];
                [enc setBuffer:eng->zero_pad_buf offset:0 atIndex:13];
            }
            [enc setBuffer:gj_buf offset:(NSUInteger)o_root_hw_raw atIndex:14];
            [enc setBuffer:gj_buf offset:(NSUInteger)o_vhw_flow    atIndex:15];
            [enc setBuffer:gj_buf offset:(NSUInteger)o_vhw_raw     atIndex:16];
            [enc setBuffer:gj_buf offset:(NSUInteger)o_logits      atIndex:17];
            [enc setBuffer:gj_buf offset:(NSUInteger)o_probs       atIndex:18];
            [enc setBuffer:gj_buf offset:(NSUInteger)o_root_logits atIndex:19];
            [enc setBuffer:gj_buf offset:(NSUInteger)o_root_probs  atIndex:20];
            [enc setBuffer:gj_buf offset:(NSUInteger)o_ctx         atIndex:21];
            [enc setBuffer:gj_buf offset:(NSUInteger)o_clen        atIndex:22];
            [enc setBuffer:gj_buf offset:(NSUInteger)o_cur_byte    atIndex:23];
            [enc setBuffer:gj_buf offset:(NSUInteger)o_cum_score   atIndex:24];
            [enc setBuffer:gj_buf offset:(NSUInteger)o_seed_bytes  atIndex:25];
            [enc setBuffer:gj_buf offset:(NSUInteger)o_bbytes      atIndex:26];
            [enc setBuffer:gj_buf offset:(NSUInteger)o_bscores     atIndex:27];
            [enc dispatchThreadgroups:MTLSizeMake(n_rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(scar_metal_clamped_tg_256(eng->pso_gj_readout_step), 1, 1)];
        };

        /* Root seed evaluation (n_rows = 1) */
        encode_ghost_step(0xFFFFFFFFu, 1u);

        /* Broadcast root seed state to all K_br parallel branches */
        {
            HostGhostJumpParams gp_bc = gp_base;
            gp_bc.step_idx = 0xFFFFFFFFu;
            gp_bc.n_rows   = K_br;
            [enc setComputePipelineState:eng->pso_gj_seed_broadcast];
            [enc setBytes:&gp_bc length:sizeof(gp_bc) atIndex:0];
            [enc setBuffer:gj_buf offset:(NSUInteger)o_seed_bytes  atIndex:1];
            [enc setBuffer:gj_buf offset:(NSUInteger)o_ctx         atIndex:2];
            [enc setBuffer:gj_buf offset:(NSUInteger)o_clen        atIndex:3];
            [enc setBuffer:gj_buf offset:(NSUInteger)o_cur_byte    atIndex:4];
            [enc setBuffer:gj_buf offset:(NSUInteger)o_cum_score   atIndex:5];
            [enc setBuffer:gj_buf offset:(NSUInteger)o_virt_kprev  atIndex:6];
            [enc setBuffer:gj_buf offset:(NSUInteger)o_virt_has_kp atIndex:7];
            [enc setBuffer:gj_buf offset:(NSUInteger)o_virt_hprev  atIndex:8];
            [enc setBuffer:gj_buf offset:(NSUInteger)o_virt_dk     atIndex:9];
            [enc setBuffer:gj_buf offset:(NSUInteger)o_virt_du     atIndex:10];
            [enc setBuffer:gj_buf offset:(NSUInteger)o_virt_gm     atIndex:11];
            [enc dispatchThreadgroups:MTLSizeMake(K_br, 1, 1) threadsPerThreadgroup:MTLSizeMake(scar_metal_clamped_tg_256(eng->pso_gj_seed_broadcast), 1, 1)];
        }

        /* Horizon rollout steps s = 0 .. H_st - 1 across all K_br branches in parallel */
        for (uint32_t s = 0u; s < H_st; ++s) {
            encode_ghost_step(s, K_br);
        }

        [enc endEncoding];
        if (scar_metal_commit_and_wait_common(cmd, -5) != 0) {
            return -5;
        }

        const uint8_t* d_bbytes  = gj_raw + o_bbytes;
        const float*   d_bscores = reinterpret_cast<const float*>(gj_raw + o_bscores);
        uint32_t best_br = 0u;
        for (uint32_t br = 1u; br < K_br; ++br) {
            if (d_bscores[br] > d_bscores[best_br]) best_br = br;
        }
        for (uint32_t s = 0u; s < gj->horizon_steps; ++s) {
            out_best_branch_bytes[s] = (s < H_st)
                ? d_bbytes[(size_t)best_br * H_st + s]
                : d_bbytes[(size_t)best_br * H_st + (H_st - 1u)];
        }
        if (out_branch_scores) {
            for (uint32_t br = 0u; br < gj->max_branches; ++br) {
                out_branch_scores[br] = (br < K_br) ? d_bscores[br] : d_bscores[K_br - 1u];
            }
        }

        /* Populate VirtualGhostJumpDelta host arena slabs when caller provided scar_ghost_jump_init arena */
        if (populate_gj_arena) {
            uint8_t* abase = static_cast<uint8_t*>(gj->delta_arena);
            const size_t d_cap_bytes = (size_t)gj_hdr.d_cap * sizeof(float);

            memcpy(abase + gj_hdr.off_cand_bytes, gj_raw + o_seed_bytes, (size_t)K_br);
            for (uint32_t br = 0u; br < K_br; ++br) {
                memcpy(abase + gj_hdr.off_branch_seq + (size_t)br * gj_hdr.horizon_steps,
                       d_bbytes + (size_t)br * H_st,
                       (size_t)H_st);
            }
            memcpy(abase + gj_hdr.off_pref_hw_raw, gj_raw + o_root_hw_raw, (size_t)dw * sizeof(float));

            const uint8_t* src_vhw_flow = gj_raw + o_vhw_flow;
            const uint8_t* src_vhw_raw  = gj_raw + o_vhw_raw;
            for (uint32_t br = 0u; br < K_br; ++br) {
                for (uint32_t s = 0u; s < H_st; ++s) {
                    const size_t dst_slot = ((size_t)br * gj_hdr.horizon_steps + s) * d_cap_bytes;
                    const size_t src_slot = ((size_t)br * H_st + s) * (size_t)dw * sizeof(float);
                    memcpy(abase + gj_hdr.off_branch_hw_flow + dst_slot, src_vhw_flow + src_slot, (size_t)dw * sizeof(float));
                    memcpy(abase + gj_hdr.off_branch_hw_raw  + dst_slot, src_vhw_raw  + src_slot, (size_t)dw * sizeof(float));
                }
            }

            const uint8_t* src_vdk = gj_raw + o_virt_dk;
            const uint8_t* src_vdu = gj_raw + o_virt_du;
            const uint8_t* src_vgm = gj_raw + o_virt_gm;
            for (uint32_t st = 0u; st <= H_st; ++st) {
                const size_t dst_off = (size_t)st * d_cap_bytes;
                const size_t br_st   = (size_t)best_br * H1 + st;
                memcpy(abase + gj_hdr.off_virt_dk + dst_off, src_vdk + br_st * (size_t)dk * sizeof(float), (size_t)dk * sizeof(float));
                memcpy(abase + gj_hdr.off_virt_du + dst_off, src_vdu + br_st * (size_t)db * sizeof(float), (size_t)db * sizeof(float));
                memcpy(abase + gj_hdr.off_virt_gm + dst_off, src_vgm + br_st * (size_t)G  * sizeof(float), (size_t)G  * sizeof(float));
            }
        }
    }
    return 0;
}

static int scar_metal_eval_state_init_cb(void* ctx, uint32_t batch_size, ScarBusStateO1* out_st) {
    return scar_metal_bus_state_init(static_cast<const ScarMetalEngine*>(ctx), batch_size, out_st);
}

static int scar_metal_eval_forward_cb(
    void* ctx,
    ScarBusStateO1* state,
    const uint8_t* byte_ids,
    uint32_t B,
    uint32_t T,
    float* out_logits,
    float* out_probs,
    uint8_t* out_actions,
    uint32_t* out_num_pulses
) {
    return scar_metal_forward_sequence(
        static_cast<ScarMetalEngine*>(ctx), state, byte_ids, B, T,
        out_logits, out_probs, out_actions, out_num_pulses
    );
}

static int scar_metal_eval_ghost_cb(
    void* ctx,
    const ScarBusStateO1* state,
    VirtualGhostJumpDelta* gj,
    const uint8_t* prefix_bytes,
    uint32_t prefix_len,
    float anti_loop_penalty,
    uint8_t* out_best_branch_bytes,
    float* out_branch_scores
) {
    return scar_metal_speculative_ghost_jump(
        static_cast<ScarMetalEngine*>(ctx), state, gj, prefix_bytes, prefix_len,
        anti_loop_penalty, out_best_branch_bytes, out_branch_scores
    );
}

static void scar_metal_get_last_organ_counts(
    void* ctx,
    uint64_t* out_g0_pulses,
    uint64_t* out_s1_pulses,
    uint64_t* out_s2_pulses,
    uint64_t* out_uscar_hits
) {
    const ScarMetalEngine* eng = static_cast<const ScarMetalEngine*>(ctx);
    if (out_g0_pulses)  *out_g0_pulses  = eng ? eng->last_g0_pulses  : 0ULL;
    if (out_s1_pulses)  *out_s1_pulses  = eng ? eng->last_s1_pulses  : 0ULL;
    if (out_s2_pulses)  *out_s2_pulses  = eng ? eng->last_s2_pulses  : 0ULL;
    if (out_uscar_hits) *out_uscar_hits = eng ? eng->last_uscar_hits : 0ULL;
}

int scar_metal_evaluate_canonical(
    const char* sfield_path,
    const char* uscar_path,
    const ScarMmapView* val_shard,
    const ScarMmapView* ref_corpus_shard,
    const ScarCanonicalEvalConfig* cfg,
    ScarCanonicalEvalReport* out_rep
) {
    if (!sfield_path || !val_shard || !out_rep) return -1;
    int rc = -1;
    @autoreleasepool {
        ScarMetalEngine* eng = nullptr;
        if (scar_metal_engine_load_zero_copy(sfield_path, uscar_path, &eng) != 0 || !eng) {
            return -1;
        }
        ScarCanonicalEvalBackendOps ops;
        memset(&ops, 0, sizeof(ops));
        ops.backend_id             = SCAR_EVAL_BACKEND_METAL;
        ops.vocab_size             = eng->cfg.vocab_size;
        ops.d_form                 = eng->cfg.d_form;
        ops.d_world                = eng->cfg.d_world;
        ops.d_bus                  = eng->cfg.d_bus;
        ops.d_key                  = eng->cfg.d_key;
        ops.num_cycles             = eng->cfg.num_cycles;
        ops.num_mos_experts        = eng->cfg.num_mos_experts;
        ops.lean_mode              = eng->cfg.lean_mode;
        ops.zero_copy_verified     = scar_metal_is_zero_copy_verified(eng);
        ops.ctx                    = eng;
        ops.bus_state_init         = scar_metal_eval_state_init_cb;
        ops.bus_state_free         = scar_metal_bus_state_free;
        ops.forward_sequence       = scar_metal_eval_forward_cb;
        ops.speculative_ghost_jump = scar_metal_eval_ghost_cb;
        ops.get_last_organ_counts  = scar_metal_get_last_organ_counts;

        rc = scar_canonical_eval_run_backend(&ops, uscar_path, val_shard, ref_corpus_shard, cfg, out_rep);
        scar_metal_engine_free(eng);
    }
    return rc;
}

} /* extern "C" */
