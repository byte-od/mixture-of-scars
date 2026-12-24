/*
 * native/src/metal/scar_metal_loader.h
 *
 * Single-Source AOT scar.metallib + Runtime MSL JIT Loader (MTLMathModeSafe / fastMathEnabled=NO)
 * Shared across scar_metal_infer.mm, scar_scientific_metal.mm, and scar_qw4_metal.mm (PAIR-03 / AGENTS.md §4.1).
 */

#ifndef SCAR_METAL_LOADER_H
#define SCAR_METAL_LOADER_H

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <dlfcn.h>
#include <errno.h>
#include <limits.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <vector>

#include "scar_containers.h"
#include "scar_codec_internal.h"

#define SCAR_METAL_GEMM_DIRECT_N_MAX     64u
#define SCAR_METAL_ZC_HARD_WIN_CAP_BYTES (2ULL * 1024ULL * 1024ULL * 1024ULL) /* 2 GiB per mmap MTLBuffer window */
#define SCAR_METAL_ZC_MAX_WINDOWS        4096u
#define SCAR_METAL_MOE_MAX_POOLS         4u

static inline id<MTLLibrary> scar_metal_load_library_common(
    id<MTLDevice> device,
    const void* anchor_sym,
    const char* log_tag,
    NSArray<NSString*>* required_fns
) {
    if (device == nil) {
        return nil;
    }
    const char* tag = (log_tag != nullptr) ? log_tag : "ScarMetal";
    NSError* err = nil;
    NSFileManager* fm = [NSFileManager defaultManager];

    Dl_info dl_info;
    NSString* dylib_dir = nil;
    if (anchor_sym != nullptr && dladdr(anchor_sym, &dl_info) != 0 && dl_info.dli_fname != nullptr) {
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
        if (env_lib != nullptr && env_lib[0] != '\0') {
            [candidate_metallibs addObject:[NSString stringWithUTF8String:env_lib]];
        }
        if (dylib_dir != nil) {
            [candidate_metallibs addObject:[dylib_dir stringByAppendingPathComponent:@"scar.metallib"]];
        }
        [candidate_metallibs addObject:@"build/scar.metallib"];
        [candidate_metallibs addObject:@"native/build/scar.metallib"];
        [candidate_metallibs addObject:@"scar.metallib"];

        for (NSString* p in candidate_metallibs) {
            if ([fm fileExistsAtPath:p]) {
                err = nil;
                id<MTLLibrary> lib = [device newLibraryWithURL:[NSURL fileURLWithPath:p] error:&err];
                if (lib != nil) {
                    bool fns_ok = true;
                    if (required_fns != nil) {
                        for (NSString* fn_name in required_fns) {
                            if ([lib newFunctionWithName:fn_name] == nil) {
                                fns_ok = false;
                                break;
                            }
                        }
                    }
                    if (fns_ok) {
                        if (log_load) {
                            fprintf(stderr, "[%s] Loaded AOT metallib: %s\n", tag, [p UTF8String]);
                        }
                        return lib;
                    }
                } else if (env_lib != nullptr && env_lib[0] != '\0' &&
                           [p isEqualToString:[NSString stringWithUTF8String:env_lib]]) {
                    fprintf(stderr, "[%s] Warning: failed to load SCAR_METALLIB_PATH '%s': %s\n",
                            tag, env_lib, err ? [[err localizedDescription] UTF8String] : "unknown");
                }
            }
        }
    }

    NSMutableArray<NSString*>* shader_paths = [NSMutableArray array];
    const char* env_src = getenv("SCAR_METAL_SHADER_PATH");
    if (env_src != nullptr && env_src[0] != '\0') {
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
        fprintf(stderr, "[%s] Could not locate scar.metallib or scar_infer_shaders.metal\n", tag);
        return nil;
    }

    /* Resolve #include "*.inc" in-memory for runtime MSL JIT (newLibraryWithSource) */
    NSArray<NSString*>* inc_files = @[ @"scar_gpu_abi_structs.inc", @"scar_math_2e_core.inc" ];
    for (NSString* inc_name in inc_files) {
        NSString* directive = [NSString stringWithFormat:@"#include \"%@\"", inc_name];
        NSRange inc_range = [msl_source rangeOfString:directive];
        if (inc_range.location == NSNotFound) continue;

        NSMutableArray<NSString*>* inc_paths = [NSMutableArray array];
        if (loaded_shader_path != nil) {
            NSString* sh_dir = [loaded_shader_path stringByDeletingLastPathComponent];
            if (sh_dir != nil && [sh_dir length] > 0) {
                [inc_paths addObject:[sh_dir stringByAppendingPathComponent:
                    [NSString stringWithFormat:@"../../include/%@", inc_name]]];
                [inc_paths addObject:[sh_dir stringByAppendingPathComponent:inc_name]];
            }
        }
        if (dylib_dir != nil) {
            [inc_paths addObject:[dylib_dir stringByAppendingPathComponent:
                [NSString stringWithFormat:@"../include/%@", inc_name]]];
            [inc_paths addObject:[dylib_dir stringByAppendingPathComponent:inc_name]];
        }
        {
            NSString* file_macro = [NSString stringWithUTF8String:__FILE__];
            NSString* src_dir = [file_macro stringByDeletingLastPathComponent];
            if (src_dir != nil && [src_dir length] > 0) {
                [inc_paths addObject:[src_dir stringByAppendingPathComponent:
                    [NSString stringWithFormat:@"../../include/%@", inc_name]]];
            }
        }
        [inc_paths addObject:[NSString stringWithFormat:@"include/%@", inc_name]];
        [inc_paths addObject:[NSString stringWithFormat:@"native/include/%@", inc_name]];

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
            fprintf(stderr, "[%s] Could not locate include/%s for runtime MSL JIT\n",
                    tag, [inc_name UTF8String]);
            return nil;
        }
        msl_source = [msl_source stringByReplacingCharactersInRange:inc_range withString:inc_source];
    }

    MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
    opts.preprocessorMacros = @{
        @"SCAR_MSL_ENABLE_SGM": ([device supportsFamily:MTLGPUFamilyApple7] ? @1 : @0)
    };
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
        fprintf(stderr, "[%s] MSL compilation failed: %s\n",
                tag, err ? [[err localizedDescription] UTF8String] : "unknown error");
    } else if (log_load) {
        fprintf(stderr, "[%s] Loaded runtime MSL JIT (MTLMathModeSafe): %s\n",
                tag, loaded_shader_path ? [loaded_shader_path UTF8String] : "<unknown>");
    }
    return jit_lib;
}

/* Single-source Metal compute pipeline state builder shared across scar_metal_infer.mm, scar_scientific_metal.mm & scar_qw4_metal.mm. */
static inline id<MTLComputePipelineState> scar_metal_make_pso_common(
    id<MTLDevice> device,
    id<MTLLibrary> lib,
    const char* fn_name,
    const char* log_tag
) {
    if (device == nil || lib == nil || fn_name == nullptr) {
        return nil;
    }
    const char* tag = (log_tag != nullptr) ? log_tag : "ScarMetal";
    NSString* ns_name = [NSString stringWithUTF8String:fn_name];
    if (ns_name == nil) {
        return nil;
    }
    id<MTLFunction> fn = [lib newFunctionWithName:ns_name];
    if (fn == nil) {
        fprintf(stderr, "[%s] Missing MSL kernel function: %s\n", tag, fn_name);
        return nil;
    }
    NSError* err = nil;
    id<MTLComputePipelineState> pso = [device newComputePipelineStateWithFunction:fn error:&err];
    if (pso == nil) {
        fprintf(stderr, "[%s] Pipeline state failed for %s: %s\n",
                tag, fn_name, err ? [[err localizedDescription] UTF8String] : "unknown");
    }
    return pso;
}

/* Single-source Metal command buffer commit/wait/status check (shared by scar_metal_infer.mm, scar_scientific_metal.mm & scar_qw4_metal.mm). */
static inline int scar_metal_commit_and_wait_common(
    id<MTLCommandBuffer> cmd,
    int err_code
) {
    if (cmd == nil) return err_code;
    [cmd commit];
    [cmd waitUntilCompleted];
    if ([cmd status] != MTLCommandBufferStatusCompleted) return err_code;
    return 0;
}

/* Single-source portable threadgroup clamp to <= 256 aligned to threadExecutionWidth (shared across Metal TUs). */
static inline NSUInteger scar_metal_clamped_tg(id<MTLComputePipelineState> pso, NSUInteger want) {
    NSUInteger max_tg = pso ? [pso maxTotalThreadsPerThreadgroup] : want;
    NSUInteger tg = (max_tg < want) ? max_tg : want;
    NSUInteger sg_w = (pso && [pso threadExecutionWidth] > 0u) ? [pso threadExecutionWidth] : 32u;
    if (tg >= sg_w) tg = (tg / sg_w) * sg_w;
    return (tg > 0u) ? tg : 1u;
}

static inline NSUInteger scar_metal_clamped_tg_256(id<MTLComputePipelineState> pso) {
    return scar_metal_clamped_tg(pso, (NSUInteger)SCAR_GPU_1D_BLOCK_256);
}

/* Single-source Metal compute stage encoder supporting explicit per-buffer offsets (Zero-Sync composable). */
static inline void scar_metal_encode_stage_common(
    id<MTLComputeCommandEncoder> enc,
    id<MTLComputePipelineState> pso,
    id<MTLBuffer> __strong const* bufs,
    const NSUInteger* offsets_opt,
    NSUInteger n_bufs,
    const void* params,
    NSUInteger params_len,
    MTLSize grid_tgs,
    NSUInteger tg_size
) {
    [enc setComputePipelineState:pso];
    for (NSUInteger i = 0u; i < n_bufs; ++i) {
        [enc setBuffer:bufs[i] offset:(offsets_opt != nullptr ? offsets_opt[i] : 0u) atIndex:i];
    }
    [enc setBytes:params length:params_len atIndex:n_bufs];
    [enc dispatchThreadgroups:grid_tgs threadsPerThreadgroup:MTLSizeMake(tg_size, 1u, 1u)];
}

/* Wave 6B: Single-source Zero-Sync Behrens-Scharf / GoldenSlice oblique projector stage encoder
 * composable inside an existing MTLComputeCommandEncoder (zero intermediate waitUntilCompleted!). */
static inline int scar_metal_encode_oblique_proj_into(
    id<MTLComputeCommandEncoder> enc,
    id<MTLComputePipelineState> pso_fallback,
    id<MTLComputePipelineState> pso_tiled_r16,
    id<MTLComputePipelineState> pso_tiled_r64,
    id<MTLBuffer> uj_buf,
    NSUInteger uj_off,
    id<MTLBuffer> ut_buf,
    NSUInteger ut_off,
    id<MTLBuffer> in_buf,
    NSUInteger in_off,
    id<MTLBuffer> out_buf,
    NSUInteger out_off,
    uint32_t dim,
    uint32_t num_frames,
    uint32_t eff_rank
) {
    if (enc == nil || uj_buf == nil || ut_buf == nil || in_buf == nil || out_buf == nil ||
        dim == 0u || num_frames == 0u || eff_rank == 0u || eff_rank > SCAR_OBLIQUE_PROJ_MAX_RANK) {
        return -1;
    }
    /* Law-8: 4-byte float alignment + overflow-safe buffer bounds + no cross-TG partial overlap races */
    if (((uj_off | ut_off | in_off | out_off) & (NSUInteger)3u) != 0u) {
        return -1;
    }
    size_t u_bytes = 0u, io_bytes = 0u;
    if (scar_checked_mul3_sz((size_t)dim, (size_t)eff_rank, sizeof(float), &u_bytes) != 0 ||
        scar_checked_mul3_sz((size_t)dim, (size_t)num_frames, sizeof(float), &io_bytes) != 0) {
        return -1;
    }
    auto buf_fits = [](id<MTLBuffer> b, NSUInteger off, size_t need) -> bool {
        const size_t blen = (size_t)[b length];
        const size_t o = (size_t)off;
        return (o <= blen) && (need <= blen - o);
    };
    if (!buf_fits(uj_buf, uj_off, u_bytes) ||
        !buf_fits(ut_buf, ut_off, u_bytes) ||
        !buf_fits(in_buf, in_off, io_bytes) ||
        !buf_fits(out_buf, out_off, io_bytes)) {
        return -1;
    }
    auto ranges_overlap = [](NSUInteger a_off, size_t a_len, NSUInteger b_off, size_t b_len) -> bool {
        const size_t a0 = (size_t)a_off, b0 = (size_t)b_off;
        return (a0 <= b0) ? ((b0 - a0) < a_len) : ((a0 - b0) < b_len);
    };
    if ((out_buf == uj_buf && ranges_overlap(out_off, io_bytes, uj_off, u_bytes)) ||
        (out_buf == ut_buf && ranges_overlap(out_off, io_bytes, ut_off, u_bytes)) ||
        (out_buf == in_buf && out_off != in_off && ranges_overlap(out_off, io_bytes, in_off, io_bytes))) {
        return -1;
    }
    ScarGpuObliqueProjParams params;
    params.dim        = dim;
    params.num_frames = num_frames;
    params.eff_rank   = eff_rank;
    params.pad0       = 0u;

    id<MTLComputePipelineState> pso_tiled = (eff_rank <= 16u) ? pso_tiled_r16 : pso_tiled_r64;
    const bool use_tiled32 = (pso_tiled != nil && eff_rank <= 64u && num_frames >= 32u &&
                              [pso_tiled maxTotalThreadsPerThreadgroup] >= 128u);
    id<MTLComputePipelineState> pso_use = use_tiled32 ? pso_tiled : pso_fallback;
    if (pso_use == nil) return -1;

    NSUInteger grid_x = 0u;
    NSUInteger tg_x   = 0u;
    if (use_tiled32) {
        grid_x = ((NSUInteger)num_frames + 31u) >> 5u;
        tg_x   = 128u;
    } else {
        NSUInteger max_tg = [pso_use maxTotalThreadsPerThreadgroup];
        tg_x = (dim <= 64u) ? 64u : 128u;
        if (tg_x > max_tg) tg_x = (max_tg >= 64u) ? 64u : 32u;
        if (tg_x > max_tg) tg_x = (max_tg > 0u) ? max_tg : 1u;
        grid_x = (NSUInteger)num_frames;
    }
    id<MTLBuffer> bufs[4] = { uj_buf, ut_buf, in_buf, out_buf };
    const NSUInteger offs[4] = { uj_off, ut_off, in_off, out_off };
    scar_metal_encode_stage_common(
        enc, pso_use, bufs, offs, 4u, &params, sizeof(params), MTLSizeMake(grid_x, 1u, 1u), tg_x
    );
    return 0;
}

/* ============================================================================
 * Wave 6B: Multi-Window Zero-Copy mmap <= min(maxBufferLength/2, 2 GiB)
 *          (16 KiB Page-Aligned, ARC-Safe RAII, Never Splits a Tensor Span!)
 * ============================================================================ */

struct ScarMetalZcSpan {
    size_t off;
    size_t len;
};

struct ScarMetalZcWindow {
    size_t        start_off = 0u;
    size_t        end_off   = 0u;
    id<MTLBuffer> buf       = nil;
};

struct ScarMetalZeroCopyFile {
    void*                          mmap_ptr       = nullptr;
    size_t                         file_len       = 0u;
    size_t                         aligned_len    = 0u;
    size_t                         page_sz        = 0u;
    int                            fd             = -1;
    int                            used_scar_mmap = 0;
    ScarMmapView                   scar_view      = {nullptr, 0u, -1, 0};
    std::vector<ScarMetalZcWindow> windows;

    ScarMetalZeroCopyFile() = default;
    ScarMetalZeroCopyFile(const ScarMetalZeroCopyFile&) = delete;
    ScarMetalZeroCopyFile& operator=(const ScarMetalZeroCopyFile&) = delete;
    ~ScarMetalZeroCopyFile() { release_all(); }

    void release_all() {
        /* Law-10 ARC safety: destroy ALL bytesNoCopy MTLBuffers BEFORE unmapping virtual pages! */
        @autoreleasepool {
            windows.clear();
        }
        if (used_scar_mmap) {
            scar_mmap_close(&scar_view);
            used_scar_mmap = 0;
        } else {
            if (mmap_ptr != nullptr && mmap_ptr != MAP_FAILED && aligned_len > 0u) {
                ::munmap(mmap_ptr, aligned_len);
            }
            if (fd >= 0) {
                ::close(fd);
            }
        }
        mmap_ptr    = nullptr;
        file_len    = 0u;
        aligned_len = 0u;
        page_sz     = 0u;
        fd          = -1;
    }

    size_t window_count() const {
        return windows.size();
    }

    size_t total_window_bytes() const {
        size_t tot = 0u;
        for (const ScarMetalZcWindow& w : windows) {
            if (w.end_off > w.start_off) {
                const size_t wlen = w.end_off - w.start_off;
                if (tot > SIZE_MAX - wlen) return SIZE_MAX;
                tot += wlen;
            }
        }
        return tot;
    }

    /* Law-10 ARC safety: zero autorelease return — pure bool predicate + __strong out-parameter! */
    bool has_single_buffer() const {
        return (windows.size() == 1u &&
                windows[0].buf != nil &&
                windows[0].start_off == 0u &&
                windows[0].end_off >= file_len);
    }

    bool get_single_buffer(id<MTLBuffer> __strong * out_buf) const {
        if (out_buf == nullptr) return false;
        if (has_single_buffer()) {
            *out_buf = windows[0].buf;
            return true;
        }
        *out_buf = nil;
        return false;
    }

    bool verify_zero_copy() const {
        if (mmap_ptr == nullptr || windows.empty()) return false;
        const uint8_t* base = static_cast<const uint8_t*>(mmap_ptr);
        @autoreleasepool {
            for (const ScarMetalZcWindow& w : windows) {
                if (w.buf == nil || w.end_off <= w.start_off) return false;
                const size_t wlen = w.end_off - w.start_off;
                if ((size_t)[w.buf length] != wlen) return false;
                if ([w.buf contents] != static_cast<const void*>(base + w.start_off)) return false;
            }
        }
        return true;
    }
};

/* Single-source default Zero-Copy window ceiling: min(maxBufferLength/2, 2 GiB) rounded down to page_sz. */
static inline size_t scar_metal_zc_default_window_cap(id<MTLDevice> device, size_t page_sz) {
    if (device == nil || page_sz == 0u) return 0u;
    const size_t dev_max = (size_t)[device maxBufferLength];
    if (dev_max < page_sz) return 0u;
    size_t half_dev = dev_max / 2u;
    if (half_dev < page_sz) half_dev = dev_max;
    size_t cap = (half_dev < (size_t)SCAR_METAL_ZC_HARD_WIN_CAP_BYTES)
        ? half_dev
        : (size_t)SCAR_METAL_ZC_HARD_WIN_CAP_BYTES;
    cap = (cap / page_sz) * page_sz;
    return (cap >= page_sz) ? cap : 0u;
}

/* Strict digits-only uint64 env parser.
 * Returns:
 *   1  if env_name is set and parses as a valid decimal uint64 (including "0"),
 *   0  if env_name is unset or empty,
 *  -1  if env_name is set to a malformed, negative, non-digit, or overflowing value. */
static inline int scar_metal_parse_env_u64_strict(const char* env_name, uint64_t* out_val) {
    if (out_val != nullptr) *out_val = 0ULL;
    if (env_name == nullptr || env_name[0] == '\0') return 0;
    const char* env = getenv(env_name);
    if (env == nullptr || env[0] == '\0') return 0;
    for (const char* p = env; *p != '\0'; ++p) {
        if (*p < '0' || *p > '9') return -1;
    }
    errno = 0;
    char* endp = nullptr;
    unsigned long long parsed = strtoull(env, &endp, 10);
    if (errno != 0 || endp == env || endp == nullptr || *endp != '\0') return -1;
#if ULLONG_MAX > UINT64_MAX
    if (parsed > (unsigned long long)UINT64_MAX) return -1;
#endif
    if (out_val != nullptr) *out_val = (uint64_t)parsed;
    return 1;
}

/* Strict parser for optional SCAR_METAL_ZC_WINDOW_BYTES override (digits-only, clamped to [page_sz, default_win_cap]). */
static inline size_t scar_metal_zc_parse_env_window_bytes(size_t page_sz, size_t default_win_cap) {
    if (page_sz == 0u || default_win_cap < page_sz) return 0u;
    uint64_t parsed = 0ULL;
    if (scar_metal_parse_env_u64_strict("SCAR_METAL_ZC_WINDOW_BYTES", &parsed) != 1 || parsed == 0ULL) {
        return 0u;
    }
    size_t val = default_win_cap;
#if SIZE_MAX < UINT64_MAX
    if (parsed < (uint64_t)SIZE_MAX) {
        val = (size_t)parsed;
    }
#else
    if (parsed < (uint64_t)default_win_cap) {
        val = (size_t)parsed;
    }
#endif
    if (val > default_win_cap) val = default_win_cap;
    val = (val / page_sz) * page_sz;
    if (val < page_sz) val = page_sz;
    return val;
}

static inline int scar_metal_zc_mmap_open(
    const char* path,
    bool prefer_shared_map,
    ScarMetalZeroCopyFile* out_zc
) {
    if (path == nullptr || out_zc == nullptr) return -1;
    out_zc->release_all();

    const int raw_pg = getpagesize();
    if (raw_pg <= 0) return -1;
    const size_t page_sz = (size_t)raw_pg;
    if ((page_sz & (page_sz - 1u)) != 0u) return -1;

    if (!prefer_shared_map) {
        ScarMmapView v = {nullptr, 0u, -1, 0};
        if (scar_mmap_open(path, 0, &v) != 0 || v.base_ptr == nullptr || v.byte_len == 0u) {
            return -2;
        }
        if (v.byte_len > SIZE_MAX - (page_sz - 1u)) {
            scar_mmap_close(&v);
            return -2;
        }
        const size_t aligned_len = (v.byte_len + (page_sz - 1u)) & ~(page_sz - 1u);
        if (v.byte_len == aligned_len && (((uintptr_t)v.base_ptr & (page_sz - 1u)) == 0u)) {
            out_zc->mmap_ptr       = v.base_ptr;
            out_zc->file_len       = v.byte_len;
            out_zc->aligned_len    = aligned_len;
            out_zc->page_sz        = page_sz;
            out_zc->fd             = v.fd;
            out_zc->used_scar_mmap = 1;
            out_zc->scar_view      = v;
            return 0;
        }
        scar_mmap_close(&v);
    }

    uint64_t chk_sz64 = 0ULL;
    int fd = scar_open_regular_fd(path, 0, &chk_sz64);
    if (fd < 0) return -3;
    if (chk_sz64 == 0ULL) {
        ::close(fd);
        return -3;
    }
#if SIZE_MAX < UINT64_MAX
    if (chk_sz64 > (uint64_t)SIZE_MAX) {
        ::close(fd);
        return -3;
    }
#endif
    const size_t raw_len = (size_t)chk_sz64;
    if (raw_len > SIZE_MAX - (page_sz - 1u)) {
        ::close(fd);
        return -3;
    }
    const size_t aligned_len = (raw_len + (page_sz - 1u)) & ~(page_sz - 1u);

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
    if (((uintptr_t)ptr & (page_sz - 1u)) != 0u) {
        ::munmap(ptr, aligned_len);
        ::close(fd);
        return -5;
    }

    out_zc->mmap_ptr       = ptr;
    out_zc->file_len       = raw_len;
    out_zc->aligned_len    = aligned_len;
    out_zc->page_sz        = page_sz;
    out_zc->fd             = fd;
    out_zc->used_scar_mmap = 0;
    return 0;
}

static inline int scar_metal_zc_attach_single_window(
    id<MTLDevice> device,
    ScarMetalZeroCopyFile* zc
) {
    if (device == nil || zc == nullptr || zc->mmap_ptr == nullptr || zc->aligned_len == 0u) return -1;
    const size_t dev_max = (size_t)[device maxBufferLength];
    if (zc->aligned_len > dev_max) return -6;

    @autoreleasepool {
        zc->windows.clear();
        id<MTLBuffer> buf = [device newBufferWithBytesNoCopy:zc->mmap_ptr
                                                      length:(NSUInteger)zc->aligned_len
                                                     options:MTLResourceStorageModeShared
                                                 deallocator:nil];
        if (buf == nil || [buf contents] != zc->mmap_ptr) {
            return -6;
        }
        ScarMetalZcWindow w;
        w.start_off = 0u;
        w.end_off   = zc->aligned_len;
        w.buf       = buf;
        zc->windows.push_back(w);
    }
    return 0;
}

/* Gap-aware multi-window Zero-Copy attachment:
 *   - max_gap_bytes == SIZE_MAX: legacy Full Zero-Copy mode (allows whole-file single-window shortcut
 *     when aligned_len <= win_cap and merges sorted spans up to win_cap regardless of gap).
 *   - max_gap_bytes < SIZE_MAX: selective sparse-window mode (NEVER wires excluded gaps larger than
 *     max_gap_bytes and bypasses the whole-file single-window shortcut so unrequested slabs stay unwired). */
static inline int scar_metal_zc_attach_windows_ex(
    id<MTLDevice> device,
    ScarMetalZeroCopyFile* zc,
    const ScarMetalZcSpan* spans,
    size_t num_spans,
    size_t max_window_bytes_override,
    size_t max_gap_bytes
) {
    if (device == nil || zc == nullptr || zc->mmap_ptr == nullptr ||
        zc->aligned_len == 0u || zc->page_sz == 0u) {
        return -1;
    }
    const size_t page_sz = zc->page_sz;
    const size_t dev_max = (size_t)[device maxBufferLength];
    const size_t default_win_cap = scar_metal_zc_default_window_cap(device, page_sz);
    if (default_win_cap < page_sz) return -6;

    size_t win_cap = default_win_cap;
    if (max_window_bytes_override > 0u) {
        size_t ov = (max_window_bytes_override < default_win_cap) ? max_window_bytes_override : default_win_cap;
        ov = (ov / page_sz) * page_sz;
        if (ov < page_sz) ov = page_sz;
        win_cap = ov;
    }

    if (max_gap_bytes == SIZE_MAX && zc->aligned_len <= win_cap) {
        return scar_metal_zc_attach_single_window(device, zc);
    }

    if (spans == nullptr || num_spans == 0u) return -6;

    std::vector<ScarMetalZcSpan> sorted;
    sorted.reserve(num_spans);
    for (size_t i = 0u; i < num_spans; ++i) {
        const ScarMetalZcSpan& s = spans[i];
        if (s.len == 0u || s.off > zc->file_len || s.len > zc->file_len - s.off) {
            return -6;
        }
        sorted.push_back(s);
    }
    std::sort(sorted.begin(), sorted.end(), [](const ScarMetalZcSpan& a, const ScarMetalZcSpan& b) {
        if (a.off != b.off) return a.off < b.off;
        return a.len > b.len;
    });

    struct PlannedWin {
        size_t start_off;
        size_t end_off;
    };
    std::vector<PlannedWin> planned;
    bool have_cur = false;
    size_t cur_base = 0u;
    size_t cur_end  = 0u;

    for (const ScarMetalZcSpan& s : sorted) {
        const size_t raw_end = s.off + s.len;
        if (raw_end > SIZE_MAX - (page_sz - 1u)) return -6;
        const size_t s_start = (s.off / page_sz) * page_sz;
        size_t s_end = ((raw_end + (page_sz - 1u)) / page_sz) * page_sz;
        if (s_end > zc->aligned_len) s_end = zc->aligned_len;
        if (s_end <= s_start || (s_end - s_start) > dev_max) return -6;

        if (!have_cur) {
            have_cur = true;
            cur_base = s_start;
            cur_end  = s_end;
            continue;
        }
        /* Already covered inside current window -> skip so planned[].end_off stays strictly increasing! */
        if (s_end <= cur_end) {
            continue;
        }
        const size_t gap = (s_start > cur_end) ? (s_start - cur_end) : 0u;
        const size_t merged_len = s_end - cur_base;
        if (gap <= max_gap_bytes && merged_len <= win_cap && merged_len <= dev_max) {
            cur_end = s_end;
        } else {
            if (planned.size() >= (size_t)SCAR_METAL_ZC_MAX_WINDOWS) return -6;
            planned.push_back({cur_base, cur_end});
            cur_base = s_start;
            cur_end  = s_end;
        }
    }
    if (have_cur) {
        if (planned.size() >= (size_t)SCAR_METAL_ZC_MAX_WINDOWS) return -6;
        planned.push_back({cur_base, cur_end});
    }
    if (planned.empty()) return -6;

    uint8_t* base_u8 = static_cast<uint8_t*>(zc->mmap_ptr);
    @autoreleasepool {
        zc->windows.clear();
        zc->windows.reserve(planned.size());
        for (const PlannedWin& pw : planned) {
            const size_t wlen = pw.end_off - pw.start_off;
            void* wptr = static_cast<void*>(base_u8 + pw.start_off);
            id<MTLBuffer> buf = [device newBufferWithBytesNoCopy:wptr
                                                          length:(NSUInteger)wlen
                                                         options:MTLResourceStorageModeShared
                                                     deallocator:nil];
            if (buf == nil || [buf contents] != wptr) {
                zc->windows.clear();
                return -6;
            }
            ScarMetalZcWindow w;
            w.start_off = pw.start_off;
            w.end_off   = pw.end_off;
            w.buf       = buf;
            zc->windows.push_back(w);
        }
    }
    return 0;
}

static inline int scar_metal_zc_attach_windows(
    id<MTLDevice> device,
    ScarMetalZeroCopyFile* zc,
    const ScarMetalZcSpan* spans,
    size_t num_spans,
    size_t max_window_bytes_override
) {
    return scar_metal_zc_attach_windows_ex(device, zc, spans, num_spans, max_window_bytes_override, SIZE_MAX);
}

static inline int scar_metal_zc_resolve(
    const ScarMetalZeroCopyFile* zc,
    size_t byte_off,
    size_t byte_len,
    id<MTLBuffer> __strong * out_buf,
    NSUInteger* out_rel_off
) {
    if (zc == nullptr || out_buf == nullptr || out_rel_off == nullptr ||
        zc->windows.empty() || byte_len == 0u ||
        byte_off > zc->file_len || byte_len > zc->file_len - byte_off) {
        return -1;
    }
    const size_t req_end = byte_off + byte_len;
    const auto it = std::lower_bound(
        zc->windows.begin(), zc->windows.end(), req_end,
        [](const ScarMetalZcWindow& w, size_t target_end) {
            return w.end_off < target_end;
        }
    );
    if (it == zc->windows.end() || it->buf == nil ||
        it->start_off > byte_off || req_end > it->end_off) {
        return -1;
    }
    *out_buf     = it->buf;
    *out_rel_off = (NSUInteger)(byte_off - it->start_off);
    return 0;
}

#endif /* SCAR_METAL_LOADER_H */
