/*
 * native/src/metal/scar_metal_infer.mm
 *
 * Phase 1 Sovereign Apple Silicon Metal Crystal-Only Inference Runtime:
 *   - True Zero-Copy Unified Memory via page-aligned mmap + MTLBuffer newBufferWithBytesNoCopy:
 *     for both .sfield.scar v9 (1.000 bpw Gosset E8 + 2-bit Ternary Scars) and .uscar v2
 *   - Single-Source-of-Truth Shader Loader: precompiled AOT scar.metallib + disk JIT of
 *     scar_infer_shaders.metal with MTLCompileOptions.fastMathEnabled = NO (zero duplicated strings)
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

#include <unordered_map>
#include <vector>

#include "scar_api.h"
#include "scar_codec_internal.h"
#include "scar_containers.h"
#include "scar_math_2e.h"
#include "scar_model_layout.h"
#include "scar_operator_core.h"

namespace {

constexpr size_t kMetalHardCapBytes     = 1536ULL * 1024ULL * 1024ULL; /* Hard 1.5 GiB Unified Memory cap */
constexpr size_t kPointFlow3DMaxWsBytes = 4ULL * 1024ULL * 1024ULL;    /* Hard 4.0 MiB PointScarFlow 3D cap */

/* ============================================================================
 * 1. Host <-> MSL Constant Struct Mirrors (Exact Binary Match with scar_infer_shaders.metal)
 * ============================================================================ */

struct HostIndirectArgs {
    uint32_t threadgroupsPerGrid[3];
};

struct HostFrontendParams {
    uint32_t B;
    uint32_t T;
    uint32_t vocab_size;
    uint32_t d_form;
    uint32_t d_world;
    uint32_t f2_max_patch_bytes;
    float    f2_coalesce_theta;
    float    s1_g0_theta;
    float    s2_surprise_theta;
    uint32_t pad0;
    uint32_t pad1;
    uint32_t pad2;
};

struct HostGemmParams {
    uint32_t N_max;
    uint32_t O;
    uint32_t I;
    uint32_t r_s;
    float    tau_base;
    float    gamma_scar;
    uint32_t use_indirect;
    uint32_t tier_slot;
};

struct HostBusParams {
    uint32_t B;
    uint32_t d_form;
    uint32_t d_world;
    uint32_t d_bus;
    uint32_t d_key;
    uint32_t num_subspaces;
    uint32_t wy_chunk_size;
    uint32_t ring_len;
    uint32_t biorth_slots;
    uint32_t biorth_buckets;
    uint32_t has_uscar;
    uint32_t uscar_num_buckets;
    uint32_t uscar_max_leaf_cap;
    uint32_t uscar_num_cartridges;
    uint32_t uscar_top_m;
    float    s1_g0_theta;
    float    s2_surprise_theta;
    uint32_t lean_mode;
    uint32_t enable_proper_time_phase;
    uint32_t has_behrens_scharf;
    uint32_t has_tri_compass;
    uint32_t qkv_rows;
    uint32_t pad1;
    uint32_t pad2;
};
static_assert(sizeof(HostBusParams) == 96, "HostBusParams must be 96 bytes");

struct HostFlowPrepParams {
    uint32_t d_cond;
    uint32_t d_bus;
    uint32_t out_dim_padded;
    float    tau_val;
    uint32_t tier_slot;
    uint32_t has_tau4;
    uint32_t pad0;
    uint32_t pad1;
};

struct HostCayleyMosParams {
    uint32_t D;
    uint32_t d_pole;
    uint32_t d_partner;
    uint32_t d_bus;
    uint32_t base_rank;
    uint32_t base_active;
    uint32_t num_mos_experts;
    uint32_t mos_top_k;
    uint32_t mos_rank;
    float    dt;
    uint32_t tier_slot;
    uint32_t has_mos;
};

struct HostMixerParams {
    uint32_t d_target;
    uint32_t tier_slot;
    float    dt_mix;
    uint32_t pad0;
};

struct HostHeadParams {
    uint32_t B;
    uint32_t T;
    uint32_t vocab_size;
    uint32_t d_form;
    uint32_t d_world;
    uint32_t d_bus;
    float    vacuum_kappa;
    uint32_t pad0;
};

struct HostPoint3DParams {
    uint32_t d_world;
    uint32_t num_points;
    uint32_t p0;
    uint32_t cnt;
    float    tau;
    float    dt;
    uint32_t pad0;
    uint32_t pad1;
};

struct HostUscarQueryParams {
    uint32_t n_rows;
    uint32_t d_world;
    uint32_t d_bus;
    uint32_t uscar_num_buckets;
    uint32_t uscar_max_leaf_cap;
    uint32_t uscar_num_cartridges;
    uint32_t uscar_top_m;
    uint32_t count_hits;
};
static_assert(sizeof(HostUscarQueryParams) == 32, "HostUscarQueryParams must be 32 bytes");

struct HostGjCayleyParams {
    uint32_t n_rows;
    uint32_t D;
    uint32_t rb;
    uint32_t do_cayley;
    float    dt;
    uint32_t pack_next_cond;
    uint32_t d_bus;
    uint32_t next_cond_padded;
};
static_assert(sizeof(HostGjCayleyParams) == 32, "HostGjCayleyParams must be 32 bytes");

struct HostGhostJumpParams {
    uint32_t V;
    uint32_t df;
    uint32_t dw;
    uint32_t db;
    uint32_t dk;
    uint32_t num_subspaces;
    uint32_t ring_len;
    uint32_t biorth_slots;
    uint32_t prefix_len;
    uint32_t K_br;
    uint32_t H_st;
    uint32_t out_qkv;
    uint32_t step_idx;
    uint32_t n_rows;
    uint32_t in_ff_padded;
    uint32_t in_fw_padded;
    float    anti_loop_penalty;
    uint32_t lean_mode;
    uint32_t has_golden_u;
    uint32_t has_behrens_scharf;
    uint32_t has_tri_compass;
    uint32_t has_uscar;
    uint32_t has_value_pole;
    uint32_t has_h_prev;
    uint32_t has_h_origin;
    uint32_t enable_proper_time_phase;
    uint32_t num_cycles;
    uint32_t rep_tail_byte;
};
static_assert(sizeof(HostGhostJumpParams) == 112, "HostGhostJumpParams must be 112 bytes");

/* Exact binary mirror of ScarGhostArenaHeader in scar_engine_cpu.c (magic 0x53434152474A4D50ULL) */
struct MetalGhostArenaHeader {
    uint64_t magic;
    uint32_t d_cap;
    uint32_t max_branches;
    uint32_t horizon_steps;
    uint32_t pad0;
    size_t   off_cand_bytes;
    size_t   off_branch_seq;
    size_t   off_pref_hw_raw;
    size_t   off_branch_hw_flow;
    size_t   off_branch_hw_raw;
    size_t   off_virt_dk;
    size_t   off_virt_du;
    size_t   off_virt_gm;
    size_t   off_work_f32;
};

struct MetalBusArenaPrefix {
    uint64_t  magic;
    CFTypeRef retained_buffer;
    size_t    total_bytes;
    uint64_t  reserved[5];
};
static_assert(sizeof(MetalBusArenaPrefix) == 64, "MetalBusArenaPrefix must be 64 bytes");

struct ZeroCopyMappedFile {
    void*         mmap_ptr       = nullptr;
    size_t        file_len       = 0;
    size_t        aligned_len    = 0;
    int           fd             = -1;
    int           used_scar_mmap = 0;
    ScarMmapView  scar_view      = {nullptr, 0, -1, 0};
    id<MTLBuffer> mtl_buf        = nil;

    void release_all() {
        mtl_buf = nil;
        if (used_scar_mmap) {
            scar_mmap_close(&scar_view);
            used_scar_mmap = 0;
            mmap_ptr = nullptr;
            file_len = 0;
            aligned_len = 0;
            fd = -1;
        } else {
            if (mmap_ptr != nullptr && mmap_ptr != MAP_FAILED && aligned_len > 0) {
                ::munmap(mmap_ptr, aligned_len);
            }
            if (fd >= 0) {
                ::close(fd);
            }
            mmap_ptr = nullptr;
            file_len = 0;
            aligned_len = 0;
            fd = -1;
        }
    }
};

static int map_file_zero_copy_metal(
    id<MTLDevice> device,
    const char* path,
    bool prefer_shared_map,
    ZeroCopyMappedFile* out_zc
) {
    if (!device || !path || !out_zc) return -1;
    out_zc->release_all();

    const size_t page_sz = (size_t)getpagesize(); /* 16384 on arm64 Apple Silicon */

    ScarMmapView v = {nullptr, 0, -1, 0};
    if (scar_mmap_open(path, 0, &v) != 0 || v.base_ptr == nullptr || v.byte_len == 0) {
        return -2;
    }
    const size_t raw_len = v.byte_len;
    const size_t aligned_len = (raw_len + page_sz - 1ULL) & ~(page_sz - 1ULL);

    if (!prefer_shared_map &&
        v.byte_len == aligned_len &&
        (((uintptr_t)v.base_ptr & (page_sz - 1ULL)) == 0ULL)) {
        id<MTLBuffer> buf = [device newBufferWithBytesNoCopy:v.base_ptr
                                                      length:(NSUInteger)aligned_len
                                                     options:MTLResourceStorageModeShared
                                                 deallocator:nil];
        if (buf != nil && [buf contents] == v.base_ptr) {
            out_zc->mmap_ptr       = v.base_ptr;
            out_zc->file_len       = raw_len;
            out_zc->aligned_len    = aligned_len;
            out_zc->fd             = v.fd;
            out_zc->used_scar_mmap = 1;
            out_zc->scar_view      = v;
            out_zc->mtl_buf        = buf;
            return 0;
        }
    }
    scar_mmap_close(&v);

    int fd = ::open(path, O_RDONLY);
    if (fd < 0) return -3;

    void* ptr = MAP_FAILED;
    if (prefer_shared_map) {
        ptr = ::mmap(nullptr, aligned_len, PROT_READ, MAP_SHARED, fd, 0);
    }
    if (ptr == MAP_FAILED) {
        ptr = ::mmap(nullptr, aligned_len, PROT_READ, MAP_PRIVATE, fd, 0);
    }
    if (ptr == MAP_FAILED || ptr == nullptr) {
        ::close(fd);
        return -4;
    }

    if (((uintptr_t)ptr & (page_sz - 1ULL)) != 0ULL) {
        ::munmap(ptr, aligned_len);
        ::close(fd);
        return -5;
    }

    id<MTLBuffer> buf = [device newBufferWithBytesNoCopy:ptr
                                                  length:(NSUInteger)aligned_len
                                                 options:MTLResourceStorageModeShared
                                             deallocator:nil];
    if (buf == nil || [buf contents] != ptr) {
        ::munmap(ptr, aligned_len);
        ::close(fd);
        return -6;
    }

    out_zc->mmap_ptr       = ptr;
    out_zc->file_len       = raw_len;
    out_zc->aligned_len    = aligned_len;
    out_zc->fd             = fd;
    out_zc->used_scar_mmap = 0;
    out_zc->mtl_buf        = buf;
    return 0;
}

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

/* Single-source-of-truth Metal library loader:
 *   1. Precompiled AOT scar.metallib (unless SCAR_METAL_FORCE_JIT / SCAR_METAL_FORCE_EMBEDDED is set)
 *   2. Direct disk read of scar_infer_shaders.metal compiled with fastMathEnabled = NO */
static id<MTLLibrary> load_scar_metal_library(id<MTLDevice> device) {
    NSError* err = nil;
    NSFileManager* fm = [NSFileManager defaultManager];

    Dl_info dl_info;
    NSString* dylib_dir = nil;
    if (dladdr((const void*)&load_scar_metal_library, &dl_info) != 0 && dl_info.dli_fname != nullptr) {
        NSString* dylib_path = [NSString stringWithUTF8String:dl_info.dli_fname];
        dylib_dir = [dylib_path stringByDeletingLastPathComponent];
    }

    const char* force_jit_env = getenv("SCAR_METAL_FORCE_JIT");
    const char* force_emb_env = getenv("SCAR_METAL_FORCE_EMBEDDED");
    const char* log_load_env  = getenv("SCAR_METAL_LOG_LOAD");
    const bool log_load = (log_load_env != nullptr && log_load_env[0] == '1');
    const bool force_source_jit =
        (force_jit_env != nullptr && force_jit_env[0] == '1') ||
        (force_emb_env != nullptr && force_emb_env[0] == '1');

    if (!force_source_jit) {
        NSMutableArray<NSString*>* candidate_metallibs = [NSMutableArray array];
        const char* env_lib = getenv("SCAR_METALLIB_PATH");
        if (env_lib && env_lib[0] != '\0') {
            [candidate_metallibs addObject:[NSString stringWithUTF8String:env_lib]];
        }
        if (dylib_dir != nil) {
            [candidate_metallibs addObject:[dylib_dir stringByAppendingPathComponent:@"scar.metallib"]];
        }
        [candidate_metallibs addObject:@"build/scar.metallib"];
        [candidate_metallibs addObject:@"scar.metallib"];

        for (NSString* p in candidate_metallibs) {
            if ([fm fileExistsAtPath:p]) {
                err = nil;
                id<MTLLibrary> lib = [device newLibraryWithURL:[NSURL fileURLWithPath:p] error:&err];
                if (lib != nil) {
                    if (log_load) {
                        fprintf(stderr, "[ScarMetalEngine] Loaded AOT metallib: %s\n", [p UTF8String]);
                    }
                    return lib;
                }
                if (env_lib != nullptr && env_lib[0] != '\0' &&
                    [p isEqualToString:[NSString stringWithUTF8String:env_lib]]) {
                    fprintf(stderr, "[ScarMetalEngine] Warning: failed to load SCAR_METALLIB_PATH '%s': %s\n",
                            env_lib, err ? [[err localizedDescription] UTF8String] : "unknown");
                }
            }
        }
    }

    NSMutableArray<NSString*>* shader_paths = [NSMutableArray array];
    const char* env_src = getenv("SCAR_METAL_SHADER_PATH");
    if (env_src && env_src[0] != '\0') {
        [shader_paths addObject:[NSString stringWithUTF8String:env_src]];
    }
    if (dylib_dir != nil) {
        [shader_paths addObject:[dylib_dir stringByAppendingPathComponent:@"../src/metal/scar_infer_shaders.metal"]];
        [shader_paths addObject:[dylib_dir stringByAppendingPathComponent:@"scar_infer_shaders.metal"]];
    }
    {
        NSString* file_macro = [NSString stringWithUTF8String:__FILE__];
        NSString* src_dir = [file_macro stringByDeletingLastPathComponent];
        if (src_dir != nil && [src_dir length] > 0) {
            [shader_paths addObject:[src_dir stringByAppendingPathComponent:@"scar_infer_shaders.metal"]];
        }
    }
    [shader_paths addObject:@"src/metal/scar_infer_shaders.metal"];
    [shader_paths addObject:@"native/src/metal/scar_infer_shaders.metal"];

    NSString* msl_source = nil;
    NSString* loaded_shader_path = nil;
    for (NSString* sp in shader_paths) {
        if ([fm fileExistsAtPath:sp]) {
            msl_source = [NSString stringWithContentsOfFile:sp encoding:NSUTF8StringEncoding error:nil];
            if (msl_source != nil && [msl_source length] > 0) {
                loaded_shader_path = sp;
                break;
            }
        }
    }
    if (msl_source == nil || [msl_source length] == 0) {
        fprintf(stderr, "[ScarMetalEngine] Could not locate scar.metallib or scar_infer_shaders.metal\n");
        return nil;
    }

    /* Resolve #include "scar_math_2e_core.inc" in-memory for runtime MSL JIT (newLibraryWithSource) */
    NSRange inc_range = [msl_source rangeOfString:@"#include \"scar_math_2e_core.inc\""];
    if (inc_range.location != NSNotFound) {
        NSMutableArray<NSString*>* inc_paths = [NSMutableArray array];
        if (loaded_shader_path != nil) {
            NSString* sh_dir = [loaded_shader_path stringByDeletingLastPathComponent];
            if (sh_dir != nil && [sh_dir length] > 0) {
                [inc_paths addObject:[sh_dir stringByAppendingPathComponent:@"../../include/scar_math_2e_core.inc"]];
                [inc_paths addObject:[sh_dir stringByAppendingPathComponent:@"scar_math_2e_core.inc"]];
            }
        }
        if (dylib_dir != nil) {
            [inc_paths addObject:[dylib_dir stringByAppendingPathComponent:@"../include/scar_math_2e_core.inc"]];
            [inc_paths addObject:[dylib_dir stringByAppendingPathComponent:@"scar_math_2e_core.inc"]];
        }
        {
            NSString* file_macro = [NSString stringWithUTF8String:__FILE__];
            NSString* src_dir = [file_macro stringByDeletingLastPathComponent];
            if (src_dir != nil && [src_dir length] > 0) {
                [inc_paths addObject:[src_dir stringByAppendingPathComponent:@"../../include/scar_math_2e_core.inc"]];
            }
        }
        [inc_paths addObject:@"include/scar_math_2e_core.inc"];
        [inc_paths addObject:@"native/include/scar_math_2e_core.inc"];

        NSString* inc_source = nil;
        for (NSString* ip in inc_paths) {
            if ([fm fileExistsAtPath:ip]) {
                inc_source = [NSString stringWithContentsOfFile:ip encoding:NSUTF8StringEncoding error:nil];
                if (inc_source != nil && [inc_source length] > 0) {
                    break;
                }
            }
        }
        if (inc_source == nil || [inc_source length] == 0) {
            fprintf(stderr, "[ScarMetalEngine] Could not locate include/scar_math_2e_core.inc for runtime MSL JIT\n");
            return nil;
        }
        msl_source = [msl_source stringByReplacingCharactersInRange:inc_range withString:inc_source];
    }

    MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
#if defined(__MAC_15_0) && __MAC_OS_X_VERSION_MAX_ALLOWED >= __MAC_15_0
    if (@available(macOS 15.0, *)) {
        opts.mathMode = MTLMathModeSafe; /* Mandatory FTZ-immune IEEE-754 subnormal / FLT_MAX / NaN parity! */
    } else
#endif
    {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
        opts.fastMathEnabled = NO;
#pragma clang diagnostic pop
    }

    err = nil;
    id<MTLLibrary> jit_lib = [device newLibraryWithSource:msl_source options:opts error:&err];
    if (jit_lib == nil) {
        fprintf(stderr, "[ScarMetalEngine] MSL compilation failed: %s\n",
                err ? [[err localizedDescription] UTF8String] : "unknown error");
    } else if (log_load) {
        fprintf(stderr, "[ScarMetalEngine] Loaded runtime MSL JIT (fastMathEnabled=NO): %s\n",
                loaded_shader_path ? [loaded_shader_path UTF8String] : "<unknown>");
    }
    return jit_lib;
}

} /* anonymous namespace */

/* ============================================================================
 * 2. ScarMetalEngine Definition & Pipeline State Table
 * ============================================================================ */

struct ScarMetalEngine {
    id<MTLDevice>       device = nil;
    id<MTLCommandQueue> queue  = nil;
    id<MTLLibrary>      lib    = nil;

    /* 23 Compute Pipeline States */
    id<MTLComputePipelineState> pso_frontend_waves       = nil;
    id<MTLComputePipelineState> pso_frontend_reflex      = nil;
    id<MTLComputePipelineState> pso_f2_scan_batch        = nil;
    id<MTLComputePipelineState> pso_f2_csr_partition     = nil;
    id<MTLComputePipelineState> pso_f2_pool_pulses       = nil;
    id<MTLComputePipelineState> pso_e8_ternary_gemm      = nil;
    id<MTLComputePipelineState> pso_pack_qkv_in          = nil;
    id<MTLComputePipelineState> pso_bus_prep_qkv_tri     = nil;
    id<MTLComputePipelineState> pso_scache_bus_scan      = nil;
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

    ZeroCopyMappedFile  sfield_zc;
    ZeroCopyMappedFile  uscar_zc;
    int                 has_uscar          = 0;
    int                 zero_copy_verified = 0;

    ScarEngineConfig    cfg;
    ScarFieldHeaderV9   hdr;
    UScarHeaderV2       uscar_hdr;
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
    l.o_wcap      = alloc_off(16ULL * sizeof(float));
    l.o_cent      = alloc_off(4ULL * sizeof(float));
    l.o_vel_in    = alloc_off((size_t)tile_pts * in_vel * sizeof(float));
    l.o_vel_out   = alloc_off((size_t)tile_pts * 64ULL * sizeof(float));
    l.o_xyz       = alloc_off((size_t)max_chunk_pts * 3ULL * sizeof(float));
    l.total_bytes = cur;
    return l;
}

static int ensure_grow_buffer(
    id<MTLDevice> dev,
    __strong id<MTLBuffer>& buf,
    size_t& cap,
    size_t need_bytes
) {
    size_t req = SCAR_ALIGN64(need_bytes > 0 ? need_bytes : 64ULL);
    if (buf != nil && req <= cap) return 0;
    size_t prev_len = (buf != nil) ? (size_t)[buf length] : 0ULL;
    size_t cur_dev  = (size_t)[dev currentAllocatedSize];
    size_t base_dev = (cur_dev > prev_len) ? (cur_dev - prev_len) : 0ULL;
    if (req > kMetalHardCapBytes || (base_dev + req) > kMetalHardCapBytes) {
        return -1;
    }
    buf = nil;
    cap = 0;
    id<MTLBuffer> nb = [dev newBufferWithLength:(NSUInteger)req options:MTLResourceStorageModeShared];
    if (nb == nil) return -1;
    buf = nb;
    cap = req;
    return 0;
}

static id<MTLComputePipelineState> make_pso(id<MTLDevice> dev, id<MTLLibrary> lib, const char* fn_name) {
    NSString* ns_name = [NSString stringWithUTF8String:fn_name];
    id<MTLFunction> fn = [lib newFunctionWithName:ns_name];
    if (fn == nil) {
        fprintf(stderr, "[ScarMetalEngine] Missing MSL kernel function: %s\n", fn_name);
        return nil;
    }
    NSError* err = nil;
    id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
    if (pso == nil) {
        fprintf(stderr, "[ScarMetalEngine] Pipeline state failed for %s: %s\n",
                fn_name, err ? [[err localizedDescription] UTF8String] : "unknown");
    }
    return pso;
}

static uint32_t effective_biorth_slots_per_bkt(const ScarEngineConfig& c, const ScarBusStateO1* state) {
    uint32_t bslots = (state != nullptr) ? state->biorth_slots : c.biorth_slots;
    uint32_t raw_bb = (state != nullptr) ? state->biorth_buckets : c.biorth_buckets;
    uint32_t bbuckets = (raw_bb > 0u && bslots >= raw_bb) ? raw_bb : 1u;
    return (bslots > 0u) ? (bslots / bbuckets) : 0u;
}

static size_t estimate_workspace_bytes(const ScarEngineConfig& c, uint32_t slots_per_bkt, uint32_t cap_b, uint32_t cap_bt) {
    uint32_t max_d_fw = (c.d_form > c.d_world) ? c.d_form : c.d_world;
    uint32_t out_qkv  = ((2u * c.d_key + c.d_bus + c.num_subspaces + 63u) & ~63u);
    uint32_t max_cond = ((max_d_fw + c.d_bus + 4u + 63u) & ~63u);
    uint32_t max_uv   = 2u * max_d_fw * (c.base_rank > 0 ? c.base_rank : 1u);
    if (max_uv < max_d_fw) max_uv = max_d_fw;

    size_t cur = 0;
    auto add_off = [&](size_t nbytes) {
        cur += SCAR_ALIGN64(nbytes > 0 ? nbytes : 64ULL);
    };
    add_off((size_t)cap_bt * sizeof(uint8_t));
    add_off((size_t)cap_bt * c.d_form * sizeof(float));
    add_off((size_t)cap_bt * c.d_world * sizeof(float));
    add_off((size_t)cap_bt * sizeof(float));
    add_off((size_t)cap_bt * sizeof(uint8_t));
    add_off((size_t)cap_b * sizeof(uint32_t));
    add_off((size_t)(cap_b + 1u) * sizeof(uint32_t));
    add_off((size_t)cap_bt * sizeof(uint32_t));
    add_off((size_t)cap_bt * sizeof(uint32_t));
    add_off((size_t)cap_bt * sizeof(uint32_t));
    add_off((size_t)cap_bt * sizeof(float));
    add_off((size_t)cap_bt * sizeof(uint8_t));
    add_off((size_t)cap_bt * sizeof(uint32_t));
    add_off((size_t)cap_bt * sizeof(uint32_t));
    add_off(16ULL * sizeof(uint32_t));
    add_off(8ULL * sizeof(HostIndirectArgs));
    add_off((size_t)cap_bt * c.d_form * sizeof(float));
    add_off((size_t)cap_bt * c.d_world * sizeof(float));
    add_off((size_t)cap_bt * c.d_bus * sizeof(float));
    add_off((size_t)cap_bt * (c.d_form + c.d_world) * sizeof(float));
    add_off((size_t)cap_bt * out_qkv * sizeof(float));
    add_off((size_t)cap_bt * c.d_key * sizeof(float));
    add_off((size_t)cap_bt * c.d_key * sizeof(float));
    add_off((size_t)cap_bt * c.d_bus * sizeof(float));
    add_off((size_t)cap_bt * c.num_subspaces * sizeof(float));
    add_off(c.lean_mode ? 64ULL : ((size_t)cap_bt * (3u * c.d_world) * sizeof(float)));
    add_off(c.lean_mode ? 64ULL : ((size_t)cap_bt * c.d_bus * sizeof(float)));
    add_off((size_t)cap_bt * max_cond * sizeof(float));
    add_off((size_t)cap_bt * max_uv * sizeof(float));
    add_off((size_t)cap_bt * c.vocab_size * sizeof(float));
    add_off((size_t)cap_bt * c.vocab_size * sizeof(float));
    add_off((size_t)cap_bt * sizeof(uint8_t));

    size_t bio_chol_bytes = 64ULL;
    if (slots_per_bkt > 64u) {
        uint64_t spb2 = (uint64_t)slots_per_bkt * (uint64_t)slots_per_bkt;
        if (spb2 > (kMetalHardCapBytes / sizeof(float)) ||
            (uint64_t)cap_b > (kMetalHardCapBytes / (spb2 * sizeof(float)))) {
            return kMetalHardCapBytes + 1ULL;
        }
        bio_chol_bytes = (size_t)cap_b * (size_t)spb2 * sizeof(float);
    }
    add_off(bio_chol_bytes);
    return cur;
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

    const ScarEngineConfig& c = eng->cfg;
    uint32_t max_d_fw = (c.d_form > c.d_world) ? c.d_form : c.d_world;
    uint32_t out_qkv  = ((2u * c.d_key + c.d_bus + c.num_subspaces + 63u) & ~63u);
    uint32_t max_cond = ((max_d_fw + c.d_bus + 4u + 63u) & ~63u);
    uint32_t max_uv   = 2u * max_d_fw * (c.base_rank > 0 ? c.base_rank : 1u);
    if (max_uv < max_d_fw) max_uv = max_d_fw;

    size_t cur = 0;
    auto alloc_off = [&](size_t nbytes) -> size_t {
        size_t o = cur;
        cur += SCAR_ALIGN64(nbytes > 0 ? nbytes : 64ULL);
        return o;
    };

    eng->off_byte_ids       = alloc_off((size_t)cap_bt * sizeof(uint8_t));
    eng->off_hf_raw         = alloc_off((size_t)cap_bt * c.d_form * sizeof(float));
    eng->off_hw_raw         = alloc_off((size_t)cap_bt * c.d_world * sizeof(float));
    eng->off_surprise       = alloc_off((size_t)cap_bt * sizeof(float));
    eng->off_is_break       = alloc_off((size_t)cap_bt * sizeof(uint8_t));
    eng->off_batch_pcnts    = alloc_off((size_t)cap_b * sizeof(uint32_t));
    eng->off_pulse_offsets  = alloc_off((size_t)(cap_b + 1u) * sizeof(uint32_t));
    eng->off_byte_to_pulse  = alloc_off((size_t)cap_bt * sizeof(uint32_t));
    eng->off_pulse_start_bt = alloc_off((size_t)cap_bt * sizeof(uint32_t));
    eng->off_pulse_len      = alloc_off((size_t)cap_bt * sizeof(uint32_t));
    eng->off_pulse_surprise = alloc_off((size_t)cap_bt * sizeof(float));
    eng->off_pulse_ctrl     = alloc_off((size_t)cap_bt * sizeof(uint8_t));
    eng->off_idx_s12        = alloc_off((size_t)cap_bt * sizeof(uint32_t));
    eng->off_idx_s2         = alloc_off((size_t)cap_bt * sizeof(uint32_t));
    eng->off_tier_counts    = alloc_off(16ULL * sizeof(uint32_t));
    eng->off_indirect_args  = alloc_off(8ULL * sizeof(HostIndirectArgs));
    eng->off_pulse_hf       = alloc_off((size_t)cap_bt * c.d_form * sizeof(float));
    eng->off_pulse_hw       = alloc_off((size_t)cap_bt * c.d_world * sizeof(float));
    eng->off_pulse_bus      = alloc_off((size_t)cap_bt * c.d_bus * sizeof(float));
    eng->off_qkv_in         = alloc_off((size_t)cap_bt * (c.d_form + c.d_world) * sizeof(float));
    eng->off_qkv_proj       = alloc_off((size_t)cap_bt * out_qkv * sizeof(float));
    eng->off_q_all          = alloc_off((size_t)cap_bt * c.d_key * sizeof(float));
    eng->off_k_all          = alloc_off((size_t)cap_bt * c.d_key * sizeof(float));
    eng->off_v_all          = alloc_off((size_t)cap_bt * c.d_bus * sizeof(float));
    eng->off_bet_all        = alloc_off((size_t)cap_bt * c.num_subspaces * sizeof(float));
    eng->off_tri_in         = alloc_off(c.lean_mode ? 64ULL : ((size_t)cap_bt * (3u * c.d_world) * sizeof(float)));
    eng->off_tri_proj       = alloc_off(c.lean_mode ? 64ULL : ((size_t)cap_bt * c.d_bus * sizeof(float)));
    eng->off_flow_cond      = alloc_off((size_t)cap_bt * max_cond * sizeof(float));
    eng->off_flow_uv        = alloc_off((size_t)cap_bt * max_uv * sizeof(float));
    eng->off_logits         = alloc_off((size_t)cap_bt * c.vocab_size * sizeof(float));
    eng->off_probs          = alloc_off((size_t)cap_bt * c.vocab_size * sizeof(float));
    eng->off_actions        = alloc_off((size_t)cap_bt * sizeof(uint8_t));

    size_t bio_chol_bytes = 64ULL;
    if (cap_spb > 64u) {
        uint64_t spb2 = (uint64_t)cap_spb * (uint64_t)cap_spb;
        if (spb2 > (kMetalHardCapBytes / sizeof(float)) ||
            (uint64_t)cap_b > (kMetalHardCapBytes / (spb2 * sizeof(float)))) {
            return -1;
        }
        bio_chol_bytes = (size_t)cap_b * (size_t)spb2 * sizeof(float);
    }
    eng->off_bio_chol       = alloc_off(bio_chol_bytes);

    /* Enforce strict 1.5 GiB Mac Unified Memory anti-OOM ceiling */
    size_t prev_ws_bytes = (eng->ws_buf != nil) ? (size_t)[eng->ws_buf length] : 0ULL;
    size_t cur_dev_bytes = (size_t)[eng->device currentAllocatedSize];
    size_t base_dev_bytes = (cur_dev_bytes > prev_ws_bytes) ? (cur_dev_bytes - prev_ws_bytes) : 0ULL;
    if (cur > kMetalHardCapBytes || (base_dev_bytes + cur) > kMetalHardCapBytes) {
        return -1;
    }

    eng->ws_buf = nil;
    id<MTLBuffer> new_ws = [eng->device newBufferWithLength:(NSUInteger)cur
                                                    options:MTLResourceStorageModeShared];
    if (new_ws == nil) return -1;
    eng->ws_buf         = new_ws;
    eng->ws_cap_bt      = cap_bt;
    eng->ws_cap_b       = cap_b;
    eng->ws_cap_bio_spb = cap_spb;
    return 0;
}

static void bind_sfield_or_zero(
    id<MTLComputeCommandEncoder> enc,
    ScarMetalEngine* eng,
    uint16_t lid,
    NSUInteger buf_idx
) {
    auto it = eng->desc_by_lid.find(lid);
    if (it != eng->desc_by_lid.end()) {
        [enc setBuffer:eng->sfield_zc.mtl_buf offset:(NSUInteger)it->second.byte_offset atIndex:buf_idx];
    } else {
        [enc setBuffer:eng->zero_pad_buf offset:0 atIndex:buf_idx];
    }
}

static void encode_e8_ternary_gemm_slice(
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
    uint32_t tier_slot
) {
    auto it_e8 = eng->desc_by_lid.find(lid_e8);
    if (it_e8 == eng->desc_by_lid.end()) return;
    const ScarTensorDescV9& d_e8 = it_e8->second;
    if (num_rows_o == 0u || row0 > d_e8.rows || num_rows_o > (d_e8.rows - row0)) return;

    uint32_t r_s = 0;
    auto it_ta = eng->desc_by_lid.find(lid_ta);
    auto it_tb = eng->desc_by_lid.find(lid_tb);
    if (d_e8.rank > 0u && lid_ta != 0 && lid_tb != 0 &&
        it_ta != eng->desc_by_lid.end() && it_tb != eng->desc_by_lid.end()) {
        r_s = d_e8.rank;
    }

    const size_t e8_off = (size_t)d_e8.byte_offset + (size_t)row0 * (size_t)(d_e8.cols >> 3);
    const size_t tb_off = (r_s > 0u)
        ? ((size_t)it_tb->second.byte_offset + (size_t)row0 * (size_t)((r_s + 3u) >> 2))
        : 0ULL;

    HostGemmParams gp = {};
    gp.N_max        = N_max;
    gp.O            = num_rows_o;
    gp.I            = d_e8.cols;
    gp.r_s          = r_s;
    gp.tau_base     = d_e8.tau_base;
    gp.gamma_scar   = d_e8.gamma_scar;
    gp.use_indirect = use_indirect;
    gp.tier_slot    = tier_slot;

    [enc setComputePipelineState:eng->pso_e8_ternary_gemm];
    [enc setBytes:&gp length:sizeof(gp) atIndex:0];
    [enc setBuffer:x_buf offset:(NSUInteger)x_off atIndex:1];
    [enc setBuffer:eng->sfield_zc.mtl_buf offset:(NSUInteger)e8_off atIndex:2];
    if (r_s > 0) {
        [enc setBuffer:eng->sfield_zc.mtl_buf offset:(NSUInteger)it_ta->second.byte_offset atIndex:3];
        [enc setBuffer:eng->sfield_zc.mtl_buf offset:(NSUInteger)tb_off atIndex:4];
    } else {
        [enc setBuffer:eng->zero_pad_buf offset:0 atIndex:3];
        [enc setBuffer:eng->zero_pad_buf offset:0 atIndex:4];
    }
    [enc setBuffer:eng->signs64_buf offset:0 atIndex:5];
    [enc setBuffer:eng->lut_e8_buf offset:0 atIndex:6];

    if (tier_slot == 0u) {
        [enc setBuffer:eng->zero_pad_buf offset:0 atIndex:7];
        [enc setBuffer:eng->zero_pad_buf offset:0 atIndex:8];
        [enc setBuffer:y_buf offset:(NSUInteger)y_off atIndex:9];
        [enc dispatchThreadgroups:MTLSizeMake(N_max > 0 ? N_max : 1, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    } else {
        size_t idx_off = (tier_slot == 2u) ? eng->off_idx_s2 : eng->off_idx_s12;
        [enc setBuffer:eng->ws_buf offset:(NSUInteger)idx_off atIndex:7];
        [enc setBuffer:eng->ws_buf offset:(NSUInteger)eng->off_tier_counts atIndex:8];
        [enc setBuffer:y_buf offset:(NSUInteger)y_off atIndex:9];
        uint32_t ind_slot = (tier_slot == 3u) ? 0u : tier_slot;
        size_t ind_off = eng->off_indirect_args + (size_t)ind_slot * sizeof(HostIndirectArgs);
        [enc dispatchThreadgroupsWithIndirectBuffer:eng->ws_buf
                               indirectBufferOffset:(NSUInteger)ind_off
                              threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    }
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

static bool refresh_live_uscar_header(ScarMetalEngine* eng) {
    if (!eng || !eng->has_uscar || eng->uscar_zc.mmap_ptr == nullptr) {
        return false;
    }
    bool size_ok = true;
    if (eng->uscar_zc.fd >= 0) {
        struct stat ust;
        if (::fstat(eng->uscar_zc.fd, &ust) != 0 ||
            ust.st_size < 0 ||
            (size_t)ust.st_size < eng->uscar_zc.file_len) {
            size_ok = false;
        }
    }
    const uint8_t* ubase = static_cast<const uint8_t*>(eng->uscar_zc.mmap_ptr);
    UScarHeaderV2 live_hdr;
    if (size_ok &&
        verify_uscar_v2_header_and_bounds(ubase, eng->uscar_zc.file_len, &live_hdr) &&
        live_hdr.d_world == eng->cfg.d_world &&
        live_hdr.d_bus == eng->cfg.d_bus) {
        eng->uscar_hdr = live_hdr;
        return true;
    }
    return false;
}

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
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (dev == nil) return -2;

        ScarMetalEngine* eng = new ScarMetalEngine();
        eng->device = dev;
        eng->queue  = [dev newCommandQueue];
        eng->lib    = load_scar_metal_library(dev);
        if (eng->queue == nil || eng->lib == nil) {
            delete eng;
            return -3;
        }

        if (map_file_zero_copy_metal(dev, sfield_path, /*prefer_shared_map=*/false, &eng->sfield_zc) != 0) {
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
        if (eng->hdr.vocab_size == 0u ||
            eng->hdr.d_form == 0u || eng->hdr.d_world == 0u ||
            eng->hdr.d_bus == 0u || eng->hdr.d_key == 0u ||
            eng->hdr.num_cycles == 0u || eng->hdr.num_cycles > SCAR_MAX_MACRO_CYCLES || eng->hdr.num_subspaces == 0u ||
            (eng->hdr.d_form & 63u) != 0u || (eng->hdr.d_world & 63u) != 0u ||
            (eng->hdr.d_bus & 63u) != 0u || (eng->hdr.d_key & 63u) != 0u ||
            (eng->hdr.d_bus % eng->hdr.num_subspaces) != 0u ||
            eng->hdr.d_form > 2048u || eng->hdr.d_world > 2048u ||
            eng->hdr.d_bus > 2048u || eng->hdr.d_key > 1024u) {
            scar_metal_engine_free(eng);
            return -8;
        }
        if (rc_v9 != 0) {
            scar_metal_engine_free(eng);
            return rc_v9;
        }

        const uint32_t init_d = eng->hdr.d_world;
        const uint32_t is_lean_hdr = (eng->hdr.flags & SCAR_SFIELD_FLAG_LEAN_CORE) ? 1u : 0u;
        if (is_lean_hdr != 0u) {
            scar_lean_default_config(&eng->cfg, init_d);
            eng->cfg.ring_len           = 0u;
            eng->cfg.biorth_slots       = 0u;
            eng->cfg.f2_max_patch_bytes = 1u;
            eng->cfg.f2_coalesce_theta  = 0.0f;
            eng->cfg.s1_g0_theta        = 0.0f;
        } else {
            scar_default_config(&eng->cfg, init_d);
        }
        eng->cfg.lean_mode                = is_lean_hdr;
        eng->cfg.enable_proper_time_phase = (eng->hdr.flags & SCAR_SFIELD_FLAG_PROPER_TIME_SO2) ? 1u : 0u;
        eng->cfg.vocab_size               = eng->hdr.vocab_size;
        eng->cfg.d_form                   = eng->hdr.d_form;
        eng->cfg.d_world                  = eng->hdr.d_world;
        eng->cfg.d_bus                    = eng->hdr.d_bus;
        eng->cfg.d_key                    = eng->hdr.d_key;
        eng->cfg.num_cycles               = eng->hdr.num_cycles;
        eng->cfg.num_subspaces            = eng->hdr.num_subspaces;
        eng->cfg.scar_rank                = eng->hdr.scar_rank;
        eng->cfg.num_mos_experts          = eng->hdr.num_mos_experts;

        const ScarTensorDescV9* descs = reinterpret_cast<const ScarTensorDescV9*>(base + eng->hdr.desc_offset);
        for (uint32_t i = 0; i < eng->hdr.num_descriptors; ++i) {
            ScarTensorDescV9 td;
            memcpy(&td, descs + i, sizeof(td));
            eng->desc_by_lid[td.layer_id] = td;
        }

        const uint32_t V  = eng->cfg.vocab_size;
        const uint32_t df = eng->cfg.d_form;
        const uint32_t dw = eng->cfg.d_world;
        const uint32_t db = eng->cfg.d_bus;
        const uint32_t dk = eng->cfg.d_key;
        const uint32_t M  = eng->cfg.num_cycles;
        const uint32_t G  = eng->cfg.num_subspaces;

        auto check_desc_min = [&](uint16_t lid, uint16_t exp_kind, uint32_t min_rows, uint32_t min_cols, uint64_t min_bytes, bool required) -> bool {
            return scar_sfield_v9_validate_f32_desc(
                base, eng->sfield_zc.file_len, descs, eng->hdr.num_descriptors,
                lid, exp_kind, min_rows, min_cols, min_bytes, required ? 1 : 0,
                nullptr, nullptr
            ) == 0;
        };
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

        /* Mandatory core descriptors & exact dimension/byte_len bounds */
        const uint32_t max_qkv_rows = ((2u * dk + db + G + 63u) & ~63u);
        if (!check_desc_min((uint16_t)SCAR_LID_BYTE_FORM_POLES,   SCAR_TKIND_POLE_F32, V,   df, (uint64_t)V * df * 4ULL, true) ||
            !check_desc_min((uint16_t)SCAR_LID_BYTE_WORLD_POLES,  SCAR_TKIND_POLE_F32, V,   dw, (uint64_t)V * dw * 4ULL, true) ||
            !check_desc_min((uint16_t)SCAR_LID_REFLEX_POLES,      SCAR_TKIND_POLE_F32, V,   df, (uint64_t)V * df * 4ULL, true) ||
            !check_desc_min((uint16_t)SCAR_LID_OUT_FORM_ANCHORS,  SCAR_TKIND_POLE_F32, V,   df, (uint64_t)V * df * 4ULL, true) ||
            !check_desc_min((uint16_t)SCAR_LID_OUT_WORLD_ANCHORS, SCAR_TKIND_POLE_F32, V,   dw, (uint64_t)V * dw * 4ULL, true) ||
            !check_desc_min((uint16_t)SCAR_LID_OUT_BUS_ANCHORS,   SCAR_TKIND_POLE_F32, V,   db, (uint64_t)V * db * 4ULL, true) ||
            !check_desc_min((uint16_t)SCAR_LID_GOLDEN_U_LANG,     SCAR_TKIND_BUF_F32,  8u,  dw, 8ULL * dw * 4ULL, true) ||
            !check_desc_min((uint16_t)SCAR_LID_HEAD_SCALARS,      SCAR_TKIND_BUF_F32,  16u, 1u, 16ULL * 4ULL, true) ||
            !check_e8_and_tern((uint16_t)SCAR_LID_BUS_QKV_E8, (uint16_t)SCAR_LID_BUS_QKV_TERN_A, (uint16_t)SCAR_LID_BUS_QKV_TERN_B,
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
        if (!check_desc_min((uint16_t)SCAR_LID_VALUE_POLE,     SCAR_TKIND_POLE_F32, 1u,  dw, (uint64_t)dw * 4ULL, req_aux) ||
            !check_desc_min((uint16_t)SCAR_LID_BEHRENS_SCHARF, SCAR_TKIND_BUF_F32,  16u, dk, 16ULL * dk * 4ULL, req_aux) ||
            !check_e8_and_tern((uint16_t)SCAR_LID_TRI_COMPASS_E8, (uint16_t)SCAR_LID_TRI_COMPASS_TERN_A, (uint16_t)SCAR_LID_TRI_COMPASS_TERN_B,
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

        const bool any_3d_desc = (eng->desc_by_lid.count((uint16_t)SCAR_LID_POINT3D_POLES) > 0u) ||
                                 (eng->desc_by_lid.count((uint16_t)SCAR_LID_POINT3D_VEL_E8) > 0u) ||
                                 (eng->desc_by_lid.count((uint16_t)SCAR_LID_POINT3D_VEL_TA) > 0u) ||
                                 (eng->desc_by_lid.count((uint16_t)SCAR_LID_POINT3D_VEL_TB) > 0u);
        eng->cfg.enable_point_3d = (((eng->hdr.flags & SCAR_SFIELD_FLAG_HAS_3D) != 0u) || any_3d_desc) ? 1u : 0u;
        if (eng->cfg.enable_point_3d != 0u) {
            if (!check_desc_min((uint16_t)SCAR_LID_POINT3D_POLES, SCAR_TKIND_POLE_F32, 16u, dw + 3u, 16ULL * (dw + 3u) * 4ULL, true) ||
                !check_e8_and_tern((uint16_t)SCAR_LID_POINT3D_VEL_E8, (uint16_t)SCAR_LID_POINT3D_VEL_TA, (uint16_t)SCAR_LID_POINT3D_VEL_TB, 64u, dw + 64u, true)) {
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

        /* Extract HEAD_SCALARS, VALUE_POLE, and mandatory GOLDEN_U_LANG execution caps (BUG-19) */
        auto it_hs = eng->desc_by_lid.find((uint16_t)SCAR_LID_HEAD_SCALARS);
        if (it_hs != eng->desc_by_lid.end()) {
            const ScarTensorDescV9& d_hs_meta = it_hs->second;
            const float* hs_vals = reinterpret_cast<const float*>(base + d_hs_meta.byte_offset);
            for (int i = 0; i < 16; ++i) {
                if (!scar_isfinite_f32(hs_vals[i])) {
                    scar_metal_engine_free(eng);
                    return -9;
                }
            }
            if (scar_isfinite_f32(d_hs_meta.tau_base) && d_hs_meta.tau_base >= -2.0f && d_hs_meta.tau_base <= 2.0f) {
                eng->cfg.vacuum_kappa = d_hs_meta.tau_base;
            }
            if (scar_isfinite_f32(d_hs_meta.gamma_scar) && d_hs_meta.gamma_scar >= 0.0f && d_hs_meta.gamma_scar <= 1.0f) {
                eng->cfg.f2_coalesce_theta = d_hs_meta.gamma_scar;
                if (d_hs_meta.gamma_scar > 0.0f && eng->cfg.f2_max_patch_bytes <= 1u) {
                    eng->cfg.f2_max_patch_bytes = 8u;
                } else if (d_hs_meta.gamma_scar == 0.0f) {
                    eng->cfg.f2_max_patch_bytes = 1u;
                }
            }
            scar_unpack_sfield_bus_caps(
                d_hs_meta.rank,
                eng->hdr.flags,
                &eng->cfg.ring_len,
                &eng->cfg.biorth_slots
            );
        }
        auto it_vp = eng->desc_by_lid.find((uint16_t)SCAR_LID_VALUE_POLE);
        if (it_vp != eng->desc_by_lid.end() &&
            scar_isfinite_f32(it_vp->second.tau_base) &&
            it_vp->second.tau_base >= 0.0f && it_vp->second.tau_base <= 2.0f &&
            scar_isfinite_f32(it_vp->second.gamma_scar) &&
            it_vp->second.gamma_scar > 0.0f && it_vp->second.gamma_scar <= 2.0f) {
            eng->cfg.s1_g0_theta       = it_vp->second.tau_base;
            eng->cfg.s2_surprise_theta = it_vp->second.gamma_scar;
        }
        auto it_gu = eng->desc_by_lid.find((uint16_t)SCAR_LID_GOLDEN_U_LANG);
        if (it_gu != eng->desc_by_lid.end()) {
            scar_unpack_golden_exec_caps(
                it_gu->second.rank,
                it_gu->second.tau_base,
                it_gu->second.gamma_scar,
                &eng->cfg.f2_max_patch_bytes,
                &eng->cfg.wy_chunk_size,
                &eng->cfg.s1_g0_theta,
                &eng->cfg.s2_surprise_theta
            );
        }

        /* Validate all cycles m = 0..M-1 FLOW_F / FLOW_W / MIX_* descriptors */
        const uint32_t max_ff_cols = ((dw + db + 4u + 63u) & ~63u);
        const uint32_t max_fw_cols = ((df + db + 4u + 63u) & ~63u);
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
        }

        /* Complete 5-descriptor MoS validation across all cycles m = 0..M-1 (BUG-30) */
        const bool flag_has_mos = (eng->hdr.flags & SCAR_SFIELD_FLAG_HAS_MOS) != 0u;
        bool any_mos_desc = false;
        for (uint32_t m = 0u; m < M; ++m) {
            const uint16_t mos_lids[10] = {
                (uint16_t)SCAR_LID_FLOW_F_MOS_P(m), (uint16_t)SCAR_LID_FLOW_F_MOS_KG(m),
                (uint16_t)SCAR_LID_FLOW_F_MOS_U(m), (uint16_t)SCAR_LID_FLOW_F_MOS_A(m),
                (uint16_t)SCAR_LID_FLOW_F_MOS_B(m),
                (uint16_t)SCAR_LID_FLOW_W_MOS_P(m), (uint16_t)SCAR_LID_FLOW_W_MOS_KG(m),
                (uint16_t)SCAR_LID_FLOW_W_MOS_U(m), (uint16_t)SCAR_LID_FLOW_W_MOS_A(m),
                (uint16_t)SCAR_LID_FLOW_W_MOS_B(m)
            };
            for (int li = 0; li < 10; ++li) {
                if (eng->desc_by_lid.count(mos_lids[li]) > 0u) {
                    any_mos_desc = true;
                    break;
                }
            }
            if (any_mos_desc) break;
        }
        if (!flag_has_mos && !any_mos_desc) {
            eng->cfg.num_mos_experts = 0u;
            eng->cfg.mos_rank        = 0u;
        } else {
            const uint32_t E = eng->cfg.num_mos_experts;
            if (E == 0u) {
                scar_metal_engine_free(eng);
                return -9;
            }
            uint32_t expected_rm = 0u;
            for (uint32_t m = 0u; m < M; ++m) {
                uint32_t rm_f = 0u, rm_w = 0u;
                const ScarTensorDescV9* d_fkg = nullptr;
                if (scar_sfield_v9_validate_mos_bank(
                        base, eng->sfield_zc.file_len, descs, eng->hdr.num_descriptors,
                        (uint16_t)SCAR_LID_FLOW_F_MOS_P(m), (uint16_t)SCAR_LID_FLOW_F_MOS_KG(m),
                        (uint16_t)SCAR_LID_FLOW_F_MOS_U(m), (uint16_t)SCAR_LID_FLOW_F_MOS_A(m),
                        (uint16_t)SCAR_LID_FLOW_F_MOS_B(m),
                        E, dw, dw + db, df, &rm_f, nullptr, &d_fkg, nullptr, nullptr, nullptr) != 0 ||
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
                if (m == 0u && d_fkg->gamma_scar >= 1.0f) {
                    uint32_t tk_m0 = (uint32_t)(d_fkg->gamma_scar + 0.5f);
                    eng->cfg.mos_top_k = (tk_m0 > 4u) ? 4u : tk_m0;
                }
            }
            eng->cfg.mos_rank = expected_rm;
        }

        uint32_t eff_mos_k = 0u;
        if (eng->cfg.num_mos_experts > 0u && eng->cfg.mos_rank > 0u) {
            if (eng->cfg.mos_top_k > 4u) eng->cfg.mos_top_k = 4u;
            if (eng->cfg.mos_top_k == 0u) {
                scar_metal_engine_free(eng);
                return -9;
            }
            eff_mos_k = (eng->cfg.mos_top_k < eng->cfg.num_mos_experts)
                ? eng->cfg.mos_top_k
                : eng->cfg.num_mos_experts;
        }
        const uint64_t max_r_tot = (uint64_t)eng->cfg.base_rank + (uint64_t)eff_mos_k * (uint64_t)eng->cfg.mos_rank;
        if (eng->cfg.base_rank > 48u || max_r_tot > 64ULL) {
            scar_metal_engine_free(eng);
            return -9;
        }

        bool zc_ok = (eng->sfield_zc.mtl_buf != nil &&
                      [eng->sfield_zc.mtl_buf contents] == eng->sfield_zc.mmap_ptr);
        if (uscar_path != nullptr && uscar_path[0] != '\0') {
            if (map_file_zero_copy_metal(dev, uscar_path, /*prefer_shared_map=*/true, &eng->uscar_zc) != 0 ||
                eng->uscar_zc.file_len < sizeof(UScarHeaderV2)) {
                scar_metal_engine_free(eng);
                return -10;
            }
            const uint8_t* ubase = static_cast<const uint8_t*>(eng->uscar_zc.mmap_ptr);
            if (!verify_uscar_v2_header_and_bounds(ubase, eng->uscar_zc.file_len, &eng->uscar_hdr) ||
                eng->uscar_hdr.d_world != eng->cfg.d_world || eng->uscar_hdr.d_bus != eng->cfg.d_bus ||
                scar_crc32_compute(ubase + 64u, eng->uscar_zc.file_len - 64ULL, 0u) != eng->uscar_hdr.payload_crc32) {
                scar_metal_engine_free(eng);
                return -11;
            }
            eng->has_uscar = 1;
            zc_ok = zc_ok && (eng->uscar_zc.mtl_buf != nil &&
                              [eng->uscar_zc.mtl_buf contents] == eng->uscar_zc.mmap_ptr);
        }
        eng->zero_copy_verified = zc_ok ? 1 : 0;

        /* Single 8 KiB Gosset E8 LUT + 64-periodic Rademacher signs (scar_engine_cpu.c:374) */
        float lut_host[256][8];
        scar_build_canonical_e8_lut256(lut_host);
        eng->lut_e8_buf = [dev newBufferWithBytes:lut_host
                                           length:sizeof(lut_host)
                                          options:MTLResourceStorageModeShared];

        float signs64_host[64];
        for (int c = 0; c < 64; ++c) {
            signs64_host[c] = scar_rademacher_sign(0ULL, c & 63);
        }
        eng->signs64_buf = [dev newBufferWithBytes:signs64_host
                                            length:sizeof(signs64_host)
                                           options:MTLResourceStorageModeShared];

        eng->zero_pad_buf = [dev newBufferWithLength:65536 options:MTLResourceStorageModeShared];
        if (eng->zero_pad_buf != nil) {
            memset([eng->zero_pad_buf contents], 0, 65536);
        }

        eng->pso_frontend_waves      = make_pso(dev, eng->lib, "k_frontend_waves");
        eng->pso_frontend_reflex     = make_pso(dev, eng->lib, "k_frontend_reflex_surprise");
        eng->pso_f2_scan_batch       = make_pso(dev, eng->lib, "k_f2_scan_boundaries_per_batch");
        eng->pso_f2_csr_partition    = make_pso(dev, eng->lib, "k_f2_csr_offsets_and_map");
        eng->pso_f2_pool_pulses      = make_pso(dev, eng->lib, "k_f2_pool_compacted_pulses");
        eng->pso_e8_ternary_gemm     = make_pso(dev, eng->lib, "k_e8_fwht64_ternary_gemm");
        eng->pso_pack_qkv_in         = make_pso(dev, eng->lib, "k_pack_qkv_in_indirect");
        eng->pso_bus_prep_qkv_tri    = make_pso(dev, eng->lib, "k_bus_prep_qkv_and_tricompass");
        eng->pso_scache_bus_scan     = make_pso(dev, eng->lib, "k_scache_bus_o1_scan");
        eng->pso_uscar_query         = make_pso(dev, eng->lib, "k_uscar_v2_query_o1");
        eng->pso_prep_flow_cond      = make_pso(dev, eng->lib, "k_prep_flow_cond_indirect");
        eng->pso_cayley_mos_step     = make_pso(dev, eng->lib, "k_cayley_mos_schur_strang_indirect");
        eng->pso_harmonic_mixer      = make_pso(dev, eng->lib, "k_fwht64_block_cayley_mixer_indirect");
        eng->pso_update_recent       = make_pso(dev, eng->lib, "k_update_recent_bytes");
        eng->pso_head_tsallis15      = make_pso(dev, eng->lib, "k_head_tsallis15_readout");
        eng->pso_p3d_init            = make_pso(dev, eng->lib, "k_point_flow_3d_init");
        eng->pso_p3d_prep            = make_pso(dev, eng->lib, "k_point_flow_3d_prep");
        eng->pso_p3d_step            = make_pso(dev, eng->lib, "k_point_flow_3d_step");
        eng->pso_gj_wave_goldenslice = make_pso(dev, eng->lib, "k_gj_wave_goldenslice");
        eng->pso_gj_scache_ro_dkey   = make_pso(dev, eng->lib, "k_gj_scache_ro_dkey");
        eng->pso_gj_cayley_step      = make_pso(dev, eng->lib, "k_gj_cayley_step");
        eng->pso_gj_readout_step     = make_pso(dev, eng->lib, "k_gj_readout_step");
        eng->pso_gj_seed_broadcast   = make_pso(dev, eng->lib, "k_gj_seed_broadcast");

        if (!eng->pso_frontend_waves || !eng->pso_frontend_reflex || !eng->pso_f2_scan_batch ||
            !eng->pso_f2_csr_partition || !eng->pso_f2_pool_pulses || !eng->pso_e8_ternary_gemm ||
            !eng->pso_pack_qkv_in || !eng->pso_bus_prep_qkv_tri || !eng->pso_scache_bus_scan ||
            !eng->pso_uscar_query || !eng->pso_prep_flow_cond || !eng->pso_cayley_mos_step ||
            !eng->pso_harmonic_mixer || !eng->pso_update_recent || !eng->pso_head_tsallis15 ||
            !eng->pso_p3d_init || !eng->pso_p3d_prep || !eng->pso_p3d_step ||
            !eng->pso_gj_wave_goldenslice || !eng->pso_gj_scache_ro_dkey ||
            !eng->pso_gj_cayley_step || !eng->pso_gj_readout_step || !eng->pso_gj_seed_broadcast ||
            !eng->lut_e8_buf || !eng->signs64_buf || !eng->zero_pad_buf) {
            scar_metal_engine_free(eng);
            return -12;
        }

        if (eng->cfg.enable_point_3d != 0u) {
            Point3DWsLayout p3d_l = compute_p3d_ws_layout(eng->cfg.d_world, 32768u);
            if (p3d_l.total_bytes <= kPointFlow3DMaxWsBytes) {
                if (ensure_grow_buffer(dev, eng->p3d_ws_buf, eng->p3d_ws_cap, p3d_l.total_bytes) != 0) {
                    scar_metal_engine_free(eng);
                    return -13;
                }
            }
        }

        if (scar_metal_allocated_bytes(eng) > kMetalHardCapBytes) {
            scar_metal_engine_free(eng);
            return -13;
        }

        *out_eng = eng;
        return 0;
    }
}

void scar_metal_engine_free(ScarMetalEngine* eng) {
    if (!eng) return;
    @autoreleasepool {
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
    if (cur > kMetalHardCapBytes || (scar_metal_allocated_bytes(eng) + cur) > kMetalHardCapBytes) {
        return -2;
    }

    @autoreleasepool {
        id<MTLBuffer> buf = [eng->device newBufferWithLength:(NSUInteger)cur
                                                     options:MTLResourceStorageModeShared];
        if (buf == nil) return -2;

        uint8_t* raw = static_cast<uint8_t*>([buf contents]);
        memset(raw, 0, cur);

        MetalBusArenaPrefix* pfx = reinterpret_cast<MetalBusArenaPrefix*>(raw);
        pfx->magic           = 0x534341524D544C31ULL;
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
    if (req_B > 0u && state->batch_size != req_B) return -2;
    const uint32_t B  = state->batch_size;
    const uint32_t db = state->d_bus;
    const uint32_t dk = state->d_key;
    const uint32_t dw = state->d_world;
    const uint32_t rl = state->ring_len;
    const uint32_t bs = state->biorth_slots;
    const int has_tri = (eng->desc_by_lid.count((uint16_t)SCAR_LID_TRI_COMPASS_E8) > 0u) ? 1 : 0;
    ScarBusArenaLayout lay;
    if (B == 0u || state->on_device != 1 ||
        scar_bus_state_compute_layout(&eng->cfg, B, sizeof(MetalBusArenaPrefix), has_tri, &lay) != 0 ||
        db != lay.d_bus || dk != lay.d_key ||
        dw != lay.d_world || state->num_subspaces != lay.num_subspaces ||
        rl != lay.ring_len || bs != lay.biorth_slots ||
        state->biorth_buckets != lay.biorth_buckets) {
        return -2;
    }

    if (((uintptr_t)state->arena_ptr & 7u) != 0u || state->total_allocated_bytes < 64ULL) {
        return -3;
    }
    const MetalBusArenaPrefix* pfx = static_cast<const MetalBusArenaPrefix*>(state->arena_ptr);
    if (pfx->magic != 0x534341524D544C31ULL || pfx->retained_buffer == nullptr) return -3;
    id<MTLBuffer> st_buf = (__bridge id<MTLBuffer>)pfx->retained_buffer;
    const size_t buf_len = (size_t)[st_buf length];
    const void* buf_contents = nullptr;
    @autoreleasepool {
        buf_contents = static_cast<const void*>([st_buf contents]);
    }
    if (buf_len < state->total_allocated_bytes || buf_contents != state->arena_ptr) {
        return -3;
    }

    const bool need_tri_hist = (eng->cfg.lean_mode == 0u) &&
        (eng->desc_by_lid.count((uint16_t)SCAR_LID_TRI_COMPASS_E8) > 0u);
    if (!state->w_fast || !state->k_prev || !state->has_prev_key || !state->proper_time ||
        !state->recent_bytes || !state->recent_len || !state->rrr_drain_count ||
        !state->f2_prev_s_raw || !state->f2_patch_len) {
        return -2;
    }
    if (need_tri_hist && (!state->h_origin || !state->h_prev)) {
        return -2;
    }
    if (rl > 0u && (!state->ring_keys || !state->ring_vals || !state->ring_valid || !state->ring_head)) {
        return -2;
    }
    if (bs > 0u &&
        (!state->biorth_keys || !state->biorth_dual_keys || !state->biorth_vals ||
         !state->biorth_world_anchors || !state->biorth_salience || !state->biorth_valid)) {
        return -2;
    }

    const uintptr_t base = (uintptr_t)state->arena_ptr + 64u;
    const uintptr_t base_raw = (uintptr_t)state->arena_ptr;
    const size_t tot = state->total_allocated_bytes;
    auto in_arena_mul = [&](const void* ptr, size_t cnt, size_t elem_b, size_t align_b) -> bool {
        if (!ptr) return false;
        if (cnt != 0ULL && elem_b > SIZE_MAX / cnt) return false;
        size_t req_b = cnt * elem_b;
        if (req_b > tot) return false;
        uintptr_t u = (uintptr_t)ptr;
        if ((u & (align_b - 1u)) != 0u || u < base) return false;
        return (size_t)(u - base_raw) <= tot - req_b;
    };

    if (!in_arena_mul(state->w_fast,          (size_t)B, (size_t)db * dk * sizeof(float), 4u) ||
        !in_arena_mul(state->k_prev,          (size_t)B, (size_t)dk * sizeof(float),      4u) ||
        !in_arena_mul(state->has_prev_key,    (size_t)B, sizeof(uint8_t),                 1u) ||
        !in_arena_mul(state->proper_time,     (size_t)B, sizeof(float),                   4u) ||
        !in_arena_mul(state->recent_bytes,    (size_t)B, 64ULL * sizeof(uint8_t),         1u) ||
        !in_arena_mul(state->recent_len,      (size_t)B, sizeof(uint32_t),                4u) ||
        !in_arena_mul(state->rrr_drain_count, (size_t)B, sizeof(uint32_t),                4u) ||
        !in_arena_mul(state->f2_prev_s_raw,   (size_t)B, sizeof(float),                   4u) ||
        !in_arena_mul(state->f2_patch_len,    (size_t)B, sizeof(uint32_t),                4u)) {
        return -3;
    }
    if (rl > 0u) {
        if (!in_arena_mul(state->ring_keys,  (size_t)B, (size_t)rl * dk * sizeof(float), 4u) ||
            !in_arena_mul(state->ring_vals,  (size_t)B, (size_t)rl * db * sizeof(float), 4u) ||
            !in_arena_mul(state->ring_valid, (size_t)B, (size_t)rl * sizeof(uint8_t),    1u) ||
            !in_arena_mul(state->ring_head,  (size_t)B, sizeof(uint32_t),                4u)) {
            return -3;
        }
    }
    if (bs > 0u) {
        if (!in_arena_mul(state->biorth_keys,          (size_t)B, (size_t)bs * dk * sizeof(float), 4u) ||
            !in_arena_mul(state->biorth_dual_keys,     (size_t)B, (size_t)bs * dk * sizeof(float), 4u) ||
            !in_arena_mul(state->biorth_vals,          (size_t)B, (size_t)bs * db * sizeof(float), 4u) ||
            !in_arena_mul(state->biorth_world_anchors, (size_t)B, (size_t)bs * dw * sizeof(float), 4u) ||
            !in_arena_mul(state->biorth_salience,      (size_t)B, (size_t)bs * sizeof(float),      4u) ||
            !in_arena_mul(state->biorth_valid,         (size_t)B, (size_t)bs * sizeof(uint8_t),    1u)) {
            return -3;
        }
    }
    if (state->h_origin && !in_arena_mul(state->h_origin, (size_t)B, (size_t)dw * sizeof(float), 4u)) return -3;
    if (state->h_prev   && !in_arena_mul(state->h_prev,   (size_t)B, (size_t)dw * sizeof(float), 4u)) return -3;

    if (out_st_buf) *out_st_buf = st_buf;
    return 0;
}

void scar_metal_bus_state_free(ScarBusStateO1* st) {
    if (!st || !st->arena_ptr) return;
    @autoreleasepool {
        MetalBusArenaPrefix* pfx = static_cast<MetalBusArenaPrefix*>(st->arena_ptr);
        if (pfx->magic == 0x534341524D544C31ULL && pfx->retained_buffer != nullptr) {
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
    bp.has_uscar                = live_uscar_valid ? 1u : 0u;
    bp.uscar_num_buckets        = live_uscar_valid ? eng->uscar_hdr.num_buckets : 0u;
    bp.uscar_max_leaf_cap       = live_uscar_valid ? eng->uscar_hdr.max_leaf_cap : 0u;
    bp.uscar_num_cartridges     = live_uscar_valid ? eng->uscar_hdr.num_cartridges : 0u;
    bp.uscar_top_m              = live_uscar_valid ? eng->uscar_hdr.top_m_buckets : 0u;
    bp.s1_g0_theta              = c.s1_g0_theta;
    bp.s2_surprise_theta        = c.s2_surprise_theta;
    bp.lean_mode                = c.lean_mode ? 1u : 0u;
    bp.enable_proper_time_phase = c.enable_proper_time_phase ? 1u : 0u;
    bp.has_behrens_scharf       = has_bs_desc ? 1u : 0u;
    bp.has_tri_compass          = has_tri_desc ? 1u : 0u;
    bp.qkv_rows                 = eng->desc_by_lid.at((uint16_t)SCAR_LID_BUS_QKV_E8).rows;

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
    if (live_uscar_valid && eng->uscar_zc.mtl_buf != nil) {
        [enc setBuffer:eng->uscar_zc.mtl_buf offset:0 atIndex:11];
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
    [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

    /* 4. Symplectic Macro-Cycles via Hardware GPU Indirect Dispatch */
    for (uint32_t m = 0; m < c.num_cycles; ++m) {
        uint32_t tier  = (m == 0u) ? 1u : 2u;
        size_t idx_off = (tier == 2u) ? eng->off_idx_s2 : eng->off_idx_s12;
        size_t ind_off = eng->off_indirect_args + (size_t)tier * sizeof(HostIndirectArgs);
        float tau_m    = (float)(m + 1u) * 0.25f;

        /* 4a. FLOW_F + In-Generator 2-bit MoS -> Symplectic Cayley-Woodbury (dt = 0.35f) */
        auto it_ff = eng->desc_by_lid.find((uint16_t)SCAR_LID_FLOW_F_E8(m));
        if (it_ff != eng->desc_by_lid.end()) {
            uint32_t in_ff = it_ff->second.cols;
            HostFlowPrepParams fpf = {c.d_world, c.d_bus, in_ff, tau_m, tier, 1u, 0, 0};
            [enc setComputePipelineState:eng->pso_prep_flow_cond];
            [enc setBytes:&fpf length:sizeof(fpf) atIndex:0];
            [enc setBuffer:eng->ws_buf offset:(NSUInteger)eng->off_pulse_hw atIndex:1];
            [enc setBuffer:eng->ws_buf offset:(NSUInteger)eng->off_pulse_bus atIndex:2];
            [enc setBuffer:eng->ws_buf offset:(NSUInteger)idx_off atIndex:3];
            [enc setBuffer:eng->ws_buf offset:(NSUInteger)eng->off_tier_counts atIndex:4];
            [enc setBuffer:eng->ws_buf offset:(NSUInteger)eng->off_flow_cond atIndex:5];
            [enc dispatchThreadgroupsWithIndirectBuffer:eng->ws_buf
                                   indirectBufferOffset:(NSUInteger)ind_off
                                  threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

            encode_e8_ternary_gemm(
                enc, eng,
                (uint16_t)SCAR_LID_FLOW_F_E8(m),
                (uint16_t)SCAR_LID_FLOW_F_TA(m),
                (uint16_t)SCAR_LID_FLOW_F_TB(m),
                eng->ws_buf, eng->off_flow_cond,
                eng->ws_buf, eng->off_flow_uv,
                bt, 1u, tier
            );

            uint32_t base_act_f = scar_op_is_active(it_ff->second.tau_base, it_ff->second.rank, it_ff->second.gamma_scar) ? 1u : 0u;
            uint32_t has_mos_f  = (c.num_mos_experts > 0u && c.mos_rank > 0u &&
                                   eng->desc_by_lid.count((uint16_t)SCAR_LID_FLOW_F_MOS_P(m)) &&
                                   eng->desc_by_lid.count((uint16_t)SCAR_LID_FLOW_F_MOS_KG(m)) &&
                                   eng->desc_by_lid.count((uint16_t)SCAR_LID_FLOW_F_MOS_U(m)) &&
                                   eng->desc_by_lid.count((uint16_t)SCAR_LID_FLOW_F_MOS_A(m)) &&
                                   eng->desc_by_lid.count((uint16_t)SCAR_LID_FLOW_F_MOS_B(m))) ? 1u : 0u;
            HostCayleyMosParams cpf = {};
            cpf.D               = c.d_form;
            cpf.d_pole          = c.d_world;
            cpf.d_partner       = c.d_world;
            cpf.d_bus           = c.d_bus;
            cpf.base_rank       = c.base_rank;
            cpf.base_active     = base_act_f;
            cpf.num_mos_experts = c.num_mos_experts;
            cpf.mos_top_k       = c.mos_top_k;
            cpf.mos_rank        = c.mos_rank;
            cpf.dt              = 0.35f;
            cpf.tier_slot       = tier;
            cpf.has_mos         = has_mos_f;

            [enc setComputePipelineState:eng->pso_cayley_mos_step];
            [enc setBytes:&cpf length:sizeof(cpf) atIndex:0];
            [enc setBuffer:eng->ws_buf offset:(NSUInteger)eng->off_pulse_hf atIndex:1];
            [enc setBuffer:eng->ws_buf offset:(NSUInteger)eng->off_flow_uv atIndex:2];
            [enc setBuffer:eng->ws_buf offset:(NSUInteger)eng->off_pulse_hw atIndex:3];
            [enc setBuffer:eng->ws_buf offset:(NSUInteger)eng->off_pulse_bus atIndex:4];
            bind_sfield_or_zero(enc, eng, (uint16_t)SCAR_LID_FLOW_F_MOS_P(m), 5);
            bind_sfield_or_zero(enc, eng, (uint16_t)SCAR_LID_FLOW_F_MOS_KG(m), 6);
            bind_sfield_or_zero(enc, eng, (uint16_t)SCAR_LID_FLOW_F_MOS_U(m), 7);
            bind_sfield_or_zero(enc, eng, (uint16_t)SCAR_LID_FLOW_F_MOS_A(m), 8);
            bind_sfield_or_zero(enc, eng, (uint16_t)SCAR_LID_FLOW_F_MOS_B(m), 9);
            [enc setBuffer:eng->ws_buf offset:(NSUInteger)idx_off atIndex:10];
            [enc setBuffer:eng->ws_buf offset:(NSUInteger)eng->off_tier_counts atIndex:11];
            [enc dispatchThreadgroupsWithIndirectBuffer:eng->ws_buf
                                   indirectBufferOffset:(NSUInteger)ind_off
                                  threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        }

        /* 4b. FLOW_W + In-Generator 2-bit MoS -> Symplectic Cayley-Woodbury (dt = 0.35f) */
        auto it_fw = eng->desc_by_lid.find((uint16_t)SCAR_LID_FLOW_W_E8(m));
        if (it_fw != eng->desc_by_lid.end()) {
            uint32_t in_fw = it_fw->second.cols;
            HostFlowPrepParams fpw = {c.d_form, c.d_bus, in_fw, tau_m, tier, 1u, 0, 0};
            [enc setComputePipelineState:eng->pso_prep_flow_cond];
            [enc setBytes:&fpw length:sizeof(fpw) atIndex:0];
            [enc setBuffer:eng->ws_buf offset:(NSUInteger)eng->off_pulse_hf atIndex:1];
            [enc setBuffer:eng->ws_buf offset:(NSUInteger)eng->off_pulse_bus atIndex:2];
            [enc setBuffer:eng->ws_buf offset:(NSUInteger)idx_off atIndex:3];
            [enc setBuffer:eng->ws_buf offset:(NSUInteger)eng->off_tier_counts atIndex:4];
            [enc setBuffer:eng->ws_buf offset:(NSUInteger)eng->off_flow_cond atIndex:5];
            [enc dispatchThreadgroupsWithIndirectBuffer:eng->ws_buf
                                   indirectBufferOffset:(NSUInteger)ind_off
                                  threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

            encode_e8_ternary_gemm(
                enc, eng,
                (uint16_t)SCAR_LID_FLOW_W_E8(m),
                (uint16_t)SCAR_LID_FLOW_W_TA(m),
                (uint16_t)SCAR_LID_FLOW_W_TB(m),
                eng->ws_buf, eng->off_flow_cond,
                eng->ws_buf, eng->off_flow_uv,
                bt, 1u, tier
            );

            uint32_t base_act_w = scar_op_is_active(it_fw->second.tau_base, it_fw->second.rank, it_fw->second.gamma_scar) ? 1u : 0u;
            uint32_t has_mos_w  = (c.num_mos_experts > 0u && c.mos_rank > 0u &&
                                   eng->desc_by_lid.count((uint16_t)SCAR_LID_FLOW_W_MOS_P(m)) &&
                                   eng->desc_by_lid.count((uint16_t)SCAR_LID_FLOW_W_MOS_KG(m)) &&
                                   eng->desc_by_lid.count((uint16_t)SCAR_LID_FLOW_W_MOS_U(m)) &&
                                   eng->desc_by_lid.count((uint16_t)SCAR_LID_FLOW_W_MOS_A(m)) &&
                                   eng->desc_by_lid.count((uint16_t)SCAR_LID_FLOW_W_MOS_B(m))) ? 1u : 0u;
            HostCayleyMosParams cpw = {};
            cpw.D               = c.d_world;
            cpw.d_pole          = c.d_form;
            cpw.d_partner       = c.d_form;
            cpw.d_bus           = c.d_bus;
            cpw.base_rank       = c.base_rank;
            cpw.base_active     = base_act_w;
            cpw.num_mos_experts = c.num_mos_experts;
            cpw.mos_top_k       = c.mos_top_k;
            cpw.mos_rank        = c.mos_rank;
            cpw.dt              = 0.35f;
            cpw.tier_slot       = tier;
            cpw.has_mos         = has_mos_w;

            [enc setComputePipelineState:eng->pso_cayley_mos_step];
            [enc setBytes:&cpw length:sizeof(cpw) atIndex:0];
            [enc setBuffer:eng->ws_buf offset:(NSUInteger)eng->off_pulse_hw atIndex:1];
            [enc setBuffer:eng->ws_buf offset:(NSUInteger)eng->off_flow_uv atIndex:2];
            [enc setBuffer:eng->ws_buf offset:(NSUInteger)eng->off_pulse_hf atIndex:3];
            [enc setBuffer:eng->ws_buf offset:(NSUInteger)eng->off_pulse_bus atIndex:4];
            bind_sfield_or_zero(enc, eng, (uint16_t)SCAR_LID_FLOW_W_MOS_P(m), 5);
            bind_sfield_or_zero(enc, eng, (uint16_t)SCAR_LID_FLOW_W_MOS_KG(m), 6);
            bind_sfield_or_zero(enc, eng, (uint16_t)SCAR_LID_FLOW_W_MOS_U(m), 7);
            bind_sfield_or_zero(enc, eng, (uint16_t)SCAR_LID_FLOW_W_MOS_A(m), 8);
            bind_sfield_or_zero(enc, eng, (uint16_t)SCAR_LID_FLOW_W_MOS_B(m), 9);
            [enc setBuffer:eng->ws_buf offset:(NSUInteger)idx_off atIndex:10];
            [enc setBuffer:eng->ws_buf offset:(NSUInteger)eng->off_tier_counts atIndex:11];
            [enc dispatchThreadgroupsWithIndirectBuffer:eng->ws_buf
                                   indirectBufferOffset:(NSUInteger)ind_off
                                  threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        }

        /* 4c. Reversible FWHT-64 + Block-64 Rank-1 Cayley Harmonic Mixer (dt_mix = 0.20f, skipped in Scar Lean!) */
        if (!c.lean_mode) {
            auto it_mw = eng->desc_by_lid.find((uint16_t)SCAR_LID_MIX_W_E8(m));
            if (it_mw != eng->desc_by_lid.end() &&
                scar_op_is_active(it_mw->second.tau_base, it_mw->second.rank, it_mw->second.gamma_scar)) {
                HostFlowPrepParams mpw_in = {c.d_form, c.d_bus, c.d_form + c.d_bus, 0.0f, tier, 0u, 0, 0};
                [enc setComputePipelineState:eng->pso_prep_flow_cond];
                [enc setBytes:&mpw_in length:sizeof(mpw_in) atIndex:0];
                [enc setBuffer:eng->ws_buf offset:(NSUInteger)eng->off_pulse_hf atIndex:1];
                [enc setBuffer:eng->ws_buf offset:(NSUInteger)eng->off_pulse_bus atIndex:2];
                [enc setBuffer:eng->ws_buf offset:(NSUInteger)idx_off atIndex:3];
                [enc setBuffer:eng->ws_buf offset:(NSUInteger)eng->off_tier_counts atIndex:4];
                [enc setBuffer:eng->ws_buf offset:(NSUInteger)eng->off_flow_cond atIndex:5];
                [enc dispatchThreadgroupsWithIndirectBuffer:eng->ws_buf
                                       indirectBufferOffset:(NSUInteger)ind_off
                                      threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

                encode_e8_ternary_gemm(
                    enc, eng, (uint16_t)SCAR_LID_MIX_W_E8(m), (uint16_t)SCAR_LID_MIX_W_TA(m), (uint16_t)SCAR_LID_MIX_W_TB(m),
                    eng->ws_buf, eng->off_flow_cond, eng->ws_buf, eng->off_flow_uv, bt, 1u, tier
                );

                HostMixerParams mpw = {c.d_world, tier, 0.20f, 0};
                [enc setComputePipelineState:eng->pso_harmonic_mixer];
                [enc setBytes:&mpw length:sizeof(mpw) atIndex:0];
                [enc setBuffer:eng->ws_buf offset:(NSUInteger)eng->off_pulse_hw atIndex:1];
                [enc setBuffer:eng->ws_buf offset:(NSUInteger)eng->off_flow_uv atIndex:2];
                [enc setBuffer:eng->ws_buf offset:(NSUInteger)idx_off atIndex:3];
                [enc setBuffer:eng->ws_buf offset:(NSUInteger)eng->off_tier_counts atIndex:4];
                [enc dispatchThreadgroupsWithIndirectBuffer:eng->ws_buf
                                       indirectBufferOffset:(NSUInteger)ind_off
                                      threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            }

            auto it_mf = eng->desc_by_lid.find((uint16_t)SCAR_LID_MIX_F_E8(m));
            if (it_mf != eng->desc_by_lid.end() &&
                scar_op_is_active(it_mf->second.tau_base, it_mf->second.rank, it_mf->second.gamma_scar)) {
                HostFlowPrepParams mpf_in = {c.d_world, c.d_bus, c.d_world + c.d_bus, 0.0f, tier, 0u, 0, 0};
                [enc setComputePipelineState:eng->pso_prep_flow_cond];
                [enc setBytes:&mpf_in length:sizeof(mpf_in) atIndex:0];
                [enc setBuffer:eng->ws_buf offset:(NSUInteger)eng->off_pulse_hw atIndex:1];
                [enc setBuffer:eng->ws_buf offset:(NSUInteger)eng->off_pulse_bus atIndex:2];
                [enc setBuffer:eng->ws_buf offset:(NSUInteger)idx_off atIndex:3];
                [enc setBuffer:eng->ws_buf offset:(NSUInteger)eng->off_tier_counts atIndex:4];
                [enc setBuffer:eng->ws_buf offset:(NSUInteger)eng->off_flow_cond atIndex:5];
                [enc dispatchThreadgroupsWithIndirectBuffer:eng->ws_buf
                                       indirectBufferOffset:(NSUInteger)ind_off
                                      threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

                encode_e8_ternary_gemm(
                    enc, eng, (uint16_t)SCAR_LID_MIX_F_E8(m), (uint16_t)SCAR_LID_MIX_F_TA(m), (uint16_t)SCAR_LID_MIX_F_TB(m),
                    eng->ws_buf, eng->off_flow_cond, eng->ws_buf, eng->off_flow_uv, bt, 1u, tier
                );

                HostMixerParams mpf = {c.d_form, tier, 0.20f, 0};
                [enc setComputePipelineState:eng->pso_harmonic_mixer];
                [enc setBytes:&mpf length:sizeof(mpf) atIndex:0];
                [enc setBuffer:eng->ws_buf offset:(NSUInteger)eng->off_pulse_hf atIndex:1];
                [enc setBuffer:eng->ws_buf offset:(NSUInteger)eng->off_flow_uv atIndex:2];
                [enc setBuffer:eng->ws_buf offset:(NSUInteger)idx_off atIndex:3];
                [enc setBuffer:eng->ws_buf offset:(NSUInteger)eng->off_tier_counts atIndex:4];
                [enc dispatchThreadgroupsWithIndirectBuffer:eng->ws_buf
                                       indirectBufferOffset:(NSUInteger)ind_off
                                      threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            }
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
    [enc dispatchThreadgroups:MTLSizeMake(bt, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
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

        if (T <= eff_win_t) {
            /* Single-window fast path: zero staging overhead, single boundary waitUntilCompleted */
            uint32_t bt = B * T;
            uint8_t* ws_bytes = static_cast<uint8_t*>([eng->ws_buf contents]) + eng->off_byte_ids;
            memcpy(ws_bytes, byte_ids, (size_t)bt);

            id<MTLCommandBuffer> cmd = [eng->queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
            encode_sequence_window(enc, eng, state, st_buf, live_uscar_valid, B, T);
            [enc endEncoding];
            [cmd commit];
            [cmd waitUntilCompleted];
            if ([cmd status] == MTLCommandBufferStatusError) {
                return -5;
            }

            const uint8_t* ws_base = static_cast<const uint8_t*>([eng->ws_buf contents]);
            const uint32_t* tier_cnts = reinterpret_cast<const uint32_t*>(ws_base + eng->off_tier_counts);
            const uint32_t n_tot    = tier_cnts[0];
            const uint32_t n_s12    = tier_cnts[1];
            const uint32_t n_s2_raw = tier_cnts[2];
            const uint32_t n_g0     = tier_cnts[3];
            const uint32_t n_uscar  = tier_cnts[4];
            const uint32_t n_s2     = (n_s2_raw <= n_s12) ? n_s2_raw : n_s12;
            const uint32_t n_s1     = n_s12 - n_s2;
            total_pulses_accum   = n_tot;
            eng->last_g0_pulses  = (uint64_t)n_g0;
            eng->last_s1_pulses  = (uint64_t)n_s1;
            eng->last_s2_pulses  = (uint64_t)n_s2;
            eng->last_uscar_hits = (uint64_t)n_uscar;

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
                size_t cur_dev  = scar_metal_allocated_bytes(eng);
                size_t reusable = eng->seq_in_cap + eng->seq_out_cap + eng->seq_pulses_cap;
                size_t base_dev = (cur_dev > reusable) ? (cur_dev - reusable) : 0ULL;
                size_t headroom = 64ULL * 1024ULL * 1024ULL;
                size_t avail    = (kMetalHardCapBytes > base_dev + headroom)
                    ? (kMetalHardCapBytes - base_dev - headroom)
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
                if ((scar_metal_allocated_bytes(eng) +
                     ((eng->seq_in_buf == nil) ? in_req : 0ULL) +
                     ((eng->seq_pulses_buf == nil) ? pls_req : 0ULL) +
                     ((out_req > 0ULL && eng->seq_out_buf == nil) ? out_req : 0ULL)) > kMetalHardCapBytes) {
                    if (eng->seq_in_cap > in_req)      { eng->seq_in_buf = nil;     eng->seq_in_cap = 0; }
                    if (eng->seq_pulses_cap > pls_req) { eng->seq_pulses_buf = nil; eng->seq_pulses_cap = 0; }
                    if (eng->seq_out_cap > out_req)    { eng->seq_out_buf = nil;    eng->seq_out_cap = 0; }
                }
                if (ensure_grow_buffer(eng->device, eng->seq_in_buf, eng->seq_in_cap, in_total) != 0 ||
                    ensure_grow_buffer(eng->device, eng->seq_pulses_buf, eng->seq_pulses_cap, pulses_need) != 0 ||
                    (out_total > 0ULL && ensure_grow_buffer(eng->device, eng->seq_out_buf, eng->seq_out_cap, out_total) != 0)) {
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

                [cmd commit];
                [cmd waitUntilCompleted];
                if ([cmd status] == MTLCommandBufferStatusError) {
                    return -5;
                }

                const uint32_t* pulses_ptr = static_cast<const uint32_t*>([eng->seq_pulses_buf contents]);
                const uint8_t*  seq_out_ptr = (out_total > 0ULL) ? static_cast<const uint8_t*>([eng->seq_out_buf contents]) : nullptr;

                for (uint32_t k = 0u; k < w_cnt; ++k) {
                    const uint32_t* tc = pulses_ptr + (size_t)k * 8ULL;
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
        if (ensure_grow_buffer(eng->device, eng->p3d_ws_buf, eng->p3d_ws_cap, p3d_l.total_bytes) != 0) {
            return -4;
        }
        id<MTLBuffer> p3d_buf = eng->p3d_ws_buf;
        uint8_t* raw = static_cast<uint8_t*>([p3d_buf contents]);
        memcpy(raw + p3d_l.o_zw_in, z_world, (size_t)dw * sizeof(float));

        const float dt = 1.0f / (float)num_steps;
        const bool multi_chunk = (num_points > max_chunk_pts);
        if (multi_chunk) {
            if (ensure_grow_buffer(eng->device, eng->p3d_out_buf, eng->p3d_out_cap,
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

        [cmd commit];
        [cmd waitUntilCompleted];
        if ([cmd status] == MTLCommandBufferStatusError) {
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
        float proj8[8];
        for (int l = 0; l < 8; ++l) {
            proj8[l] = scar_simd_dot_f32(out_z_world, golden_u_lang + (size_t)l * dw, (int)dw);
        }
        for (int l = 0; l < 8; ++l) {
            scar_simd_axpy_f32(-proj8[l], golden_u_lang + (size_t)l * dw, out_z_world, (int)dw);
        }
        scar_unit_row_2e_f32(out_z_world, out_z_world, (int)dw, 1e-12f);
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

    const uint32_t K_br = (gj->max_branches <= 64u) ? gj->max_branches : 64u;
    const uint32_t H_st = (gj->horizon_steps <= 32u) ? gj->horizon_steps : 32u;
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

    /* Fail-closed validation of optional host VirtualGhostJumpDelta arena (magic "SCARGJMP") */
    bool populate_gj_arena = false;
    MetalGhostArenaHeader gj_hdr = {};
    if (gj->delta_arena != nullptr) {
        if (((uintptr_t)gj->delta_arena & 7u) != 0u ||
            gj->byte_footprint < sizeof(MetalGhostArenaHeader)) {
            return -1;
        }
        memcpy(&gj_hdr, gj->delta_arena, sizeof(gj_hdr));
        if (gj_hdr.magic != 0x53434152474A4D50ULL ||
            gj_hdr.max_branches == 0u || gj_hdr.max_branches > 64u ||
            gj_hdr.horizon_steps == 0u || gj_hdr.horizon_steps > 32u ||
            gj_hdr.max_branches < K_br || gj_hdr.horizon_steps < H_st ||
            gj_hdr.d_cap < df || gj_hdr.d_cap < dw || gj_hdr.d_cap < db ||
            gj_hdr.d_cap < dk || gj_hdr.d_cap < G) {
            return -1;
        }
        ScarSpan64 spans[9];
        spans[0].lo = 0ULL;
        spans[0].hi = (uint64_t)sizeof(MetalGhostArenaHeader);
        auto check_slab = [&](size_t slab_off, size_t n1, size_t n2, size_t n3, size_t esz, size_t align_mask, ScarSpan64& out_sp) -> bool {
            if (slab_off < sizeof(MetalGhostArenaHeader) || (slab_off & align_mask) != 0u) {
                return false;
            }
            size_t cnt = n1;
            if (n2 > 0u && cnt > SIZE_MAX / n2) return false;
            cnt *= n2;
            if (n3 > 0u && cnt > SIZE_MAX / n3) return false;
            cnt *= n3;
            if (cnt > 0u && esz > SIZE_MAX / cnt) return false;
            size_t nb = cnt * esz;
            if (slab_off > gj->byte_footprint || nb > gj->byte_footprint - slab_off) {
                return false;
            }
            out_sp.lo = (uint64_t)slab_off;
            out_sp.hi = (uint64_t)slab_off + (uint64_t)nb;
            return true;
        };
        if (!check_slab(gj_hdr.off_cand_bytes,     gj_hdr.max_branches, 1u, 1u, sizeof(uint8_t), 0u, spans[1]) ||
            !check_slab(gj_hdr.off_branch_seq,     gj_hdr.max_branches, gj_hdr.horizon_steps, 1u, sizeof(uint8_t), 0u, spans[2]) ||
            !check_slab(gj_hdr.off_pref_hw_raw,    1u, gj_hdr.d_cap, 1u, sizeof(float), 3u, spans[3]) ||
            !check_slab(gj_hdr.off_branch_hw_flow, gj_hdr.max_branches, gj_hdr.horizon_steps, gj_hdr.d_cap, sizeof(float), 3u, spans[4]) ||
            !check_slab(gj_hdr.off_branch_hw_raw,  gj_hdr.max_branches, gj_hdr.horizon_steps, gj_hdr.d_cap, sizeof(float), 3u, spans[5]) ||
            !check_slab(gj_hdr.off_virt_dk,        (size_t)gj_hdr.horizon_steps + 2u, gj_hdr.d_cap, 1u, sizeof(float), 3u, spans[6]) ||
            !check_slab(gj_hdr.off_virt_du,        (size_t)gj_hdr.horizon_steps + 2u, gj_hdr.d_cap, 1u, sizeof(float), 3u, spans[7]) ||
            !check_slab(gj_hdr.off_virt_gm,        (size_t)gj_hdr.horizon_steps + 2u, gj_hdr.d_cap, 1u, sizeof(float), 3u, spans[8]) ||
            !scar_spans64_verify_disjoint(spans, 9u)) {
            return -1;
        }
        populate_gj_arena = true;
    }

    const bool live_uscar_valid = refresh_live_uscar_header(eng);
    const bool has_uscar_live   = live_uscar_valid &&
                                  (eng->uscar_hdr.num_cartridges > 0u) &&
                                  (eng->uscar_hdr.num_buckets > 0u) &&
                                  (eng->uscar_hdr.d_world == dw) &&
                                  (eng->uscar_hdr.d_bus == db) &&
                                  (eng->uscar_zc.mtl_buf != nil);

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
            rb_f = (c.base_rank <= 8u) ? c.base_rank : 8u;
            if (rb_f > full_rb_f) rb_f = full_rb_f;
            in_ff_padded = it_ff->second.cols;
            flow_f_active = (rb_f > 0u) &&
                (scar_op_is_active(it_ff->second.tau_base, it_ff->second.rank, it_ff->second.gamma_scar) != 0);
        }
        auto it_fw = eng->desc_by_lid.find((uint16_t)SCAR_LID_FLOW_W_E8(0));
        if (it_fw != eng->desc_by_lid.end()) {
            full_rb_w = it_fw->second.rows / (2u * dw);
            rb_w = (c.base_rank <= 8u) ? c.base_rank : 8u;
            if (rb_w > full_rb_w) rb_w = full_rb_w;
            in_fw_padded = it_fw->second.cols;
            flow_w_active = (rb_w > 0u) &&
                (scar_op_is_active(it_fw->second.tau_base, it_fw->second.rank, it_fw->second.gamma_scar) != 0);
        }
    }
    const uint32_t max_in_flow   = (in_ff_padded > in_fw_padded) ? in_ff_padded : in_fw_padded;
    const uint32_t max_gen_elems = ((rb_f * df) > (rb_w * dw)) ? (rb_f * df) : (rb_w * dw);

    const uint32_t pref_tail = (prefix_len <= 64u) ? prefix_len : 64u;
    const uint32_t rep_tail_byte = (prefix_len >= 2u && prefix_bytes[prefix_len - 1u] == prefix_bytes[prefix_len - 2u])
        ? (uint32_t)prefix_bytes[prefix_len - 1u]
        : 0u;
    const float pen = scar_isfinite_f32(anti_loop_penalty) ? fminf(fmaxf(0.0f, anti_loop_penalty), 1e6f) : 0.0f;

    /* Device workspace inside eng->gj_ws_buf (zero 2048 threadgroup SRAM limits!) */
    size_t off = 0ULL;
    auto push_b = [&](size_t nb) -> size_t {
        size_t o = off;
        off += SCAR_ALIGN64(nb > 0ULL ? nb : 64ULL);
        return o;
    };
    const size_t o_pref        = push_b(64ULL);
    const size_t o_ctx         = push_b((size_t)K_br * 64ULL);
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
        if (ensure_grow_buffer(eng->device, eng->gj_ws_buf, eng->gj_ws_cap, off) != 0) {
            return -4;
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
            [enc dispatchThreadgroups:MTLSizeMake(n_rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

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
                HostUscarQueryParams up = {};
                up.n_rows               = n_rows;
                up.d_world              = dw;
                up.d_bus                = db;
                up.uscar_num_buckets    = eng->uscar_hdr.num_buckets;
                up.uscar_max_leaf_cap   = eng->uscar_hdr.max_leaf_cap;
                up.uscar_num_cartridges = eng->uscar_hdr.num_cartridges;
                up.uscar_top_m          = eng->uscar_hdr.top_m_buckets;
                up.count_hits           = 0u;
                [enc setComputePipelineState:eng->pso_uscar_query];
                [enc setBytes:&up length:sizeof(up) atIndex:0];
                [enc setBuffer:gj_buf offset:(NSUInteger)o_hw_flow atIndex:1];
                [enc setBuffer:eng->lut_e8_buf offset:0            atIndex:2];
                [enc setBuffer:eng->uscar_zc.mtl_buf offset:0      atIndex:3];
                [enc setBuffer:gj_buf offset:(NSUInteger)o_uscar_y atIndex:4];
                [enc setBuffer:eng->zero_pad_buf offset:0          atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(n_rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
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
            [enc dispatchThreadgroups:MTLSizeMake(n_rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

            /* Stage 4: Optional Cycle-0 Symplectic Geodesic Step (rb <= 8, honoring v_row0 = full_rb * d!) */
            if (c.num_cycles > 0u) {
                if (flow_f_active) {
                    const uint32_t slice_f = rb_f * df;
                    const uint32_t vrow0_f = full_rb_f * df;
                    encode_e8_ternary_gemm_slice(
                        enc, eng,
                        (uint16_t)SCAR_LID_FLOW_F_E8(0), (uint16_t)SCAR_LID_FLOW_F_TA(0), (uint16_t)SCAR_LID_FLOW_F_TB(0),
                        0u, slice_f, gj_buf, o_cond, gj_buf, o_u_gen, n_rows, 0u, 0u
                    );
                    encode_e8_ternary_gemm_slice(
                        enc, eng,
                        (uint16_t)SCAR_LID_FLOW_F_E8(0), (uint16_t)SCAR_LID_FLOW_F_TA(0), (uint16_t)SCAR_LID_FLOW_F_TB(0),
                        vrow0_f, slice_f, gj_buf, o_cond, gj_buf, o_v_gen, n_rows, 0u, 0u
                    );
                }
                if (flow_f_active || flow_w_active) {
                    HostGjCayleyParams cpf = {};
                    cpf.n_rows           = n_rows;
                    cpf.D                = df;
                    cpf.rb               = rb_f;
                    cpf.do_cayley        = flow_f_active ? 1u : 0u;
                    cpf.dt               = 0.35f;
                    cpf.pack_next_cond   = flow_w_active ? 1u : 0u;
                    cpf.d_bus            = db;
                    cpf.next_cond_padded = flow_w_active ? in_fw_padded : 0u;
                    [enc setComputePipelineState:eng->pso_gj_cayley_step];
                    [enc setBytes:&cpf length:sizeof(cpf) atIndex:0];
                    [enc setBuffer:gj_buf offset:(NSUInteger)o_hf_flow atIndex:1];
                    [enc setBuffer:gj_buf offset:(NSUInteger)o_u_gen   atIndex:2];
                    [enc setBuffer:gj_buf offset:(NSUInteger)o_v_gen   atIndex:3];
                    [enc setBuffer:gj_buf offset:(NSUInteger)o_bus_p   atIndex:4];
                    [enc setBuffer:gj_buf offset:(NSUInteger)o_cond    atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(n_rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                }
                if (flow_w_active) {
                    const uint32_t slice_w = rb_w * dw;
                    const uint32_t vrow0_w = full_rb_w * dw;
                    encode_e8_ternary_gemm_slice(
                        enc, eng,
                        (uint16_t)SCAR_LID_FLOW_W_E8(0), (uint16_t)SCAR_LID_FLOW_W_TA(0), (uint16_t)SCAR_LID_FLOW_W_TB(0),
                        0u, slice_w, gj_buf, o_cond, gj_buf, o_u_gen, n_rows, 0u, 0u
                    );
                    encode_e8_ternary_gemm_slice(
                        enc, eng,
                        (uint16_t)SCAR_LID_FLOW_W_E8(0), (uint16_t)SCAR_LID_FLOW_W_TA(0), (uint16_t)SCAR_LID_FLOW_W_TB(0),
                        vrow0_w, slice_w, gj_buf, o_cond, gj_buf, o_v_gen, n_rows, 0u, 0u
                    );
                    HostGjCayleyParams cpw = {};
                    cpw.n_rows           = n_rows;
                    cpw.D                = dw;
                    cpw.rb               = rb_w;
                    cpw.do_cayley        = 1u;
                    cpw.dt               = 0.35f;
                    cpw.pack_next_cond   = 0u;
                    cpw.d_bus            = db;
                    cpw.next_cond_padded = 0u;
                    [enc setComputePipelineState:eng->pso_gj_cayley_step];
                    [enc setBytes:&cpw length:sizeof(cpw) atIndex:0];
                    [enc setBuffer:gj_buf offset:(NSUInteger)o_hw_flow atIndex:1];
                    [enc setBuffer:gj_buf offset:(NSUInteger)o_u_gen   atIndex:2];
                    [enc setBuffer:gj_buf offset:(NSUInteger)o_v_gen   atIndex:3];
                    [enc setBuffer:gj_buf offset:(NSUInteger)o_bus_p   atIndex:4];
                    [enc setBuffer:gj_buf offset:(NSUInteger)o_cond    atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(n_rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                }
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
            [enc dispatchThreadgroups:MTLSizeMake(n_rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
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
            [enc dispatchThreadgroups:MTLSizeMake(K_br, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        }

        /* Horizon rollout steps s = 0 .. H_st - 1 across all K_br branches in parallel */
        for (uint32_t s = 0u; s < H_st; ++s) {
            encode_ghost_step(s, K_br);
        }

        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        if ([cmd status] == MTLCommandBufferStatusError) {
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
