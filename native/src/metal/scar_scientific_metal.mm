/*
 * native/src/metal/scar_scientific_metal.mm
 *
 * Apple Metal Zero-Copy Scientific ScarCodec Accelerator (MIG-02 / MIG-06 / CHG-05):
 *   - Single-Source-of-Truth AOT/JIT loader probing scar.metallib first, then
 *     scar_infer_shaders.metal with inlined scar_math_2e_core.inc under MTLMathModeSafe
 *     (ZERO duplicated MSL source strings!)
 *   - Thread-safe dispatch_once context initialization with strict nil checks
 *   - True Zero-Copy binding via newBufferWithBytesNoCopy: ONLY when page-aligned
 *     AND either mmap-page-backed (scar_block_view_v6_bind_mmap) or exact page multiple
 *   - Single-dispatch threadgroup-64 SC2DSCAR v2 gather kernel (CHG-05 unit codeword
 *     FWHT-64 before post-butterfly bscale, bilateral Ruiz 2^E + FP16, per-rank 2-bit
 *     ternary scar, Gate G0 sentinel -1.0f, 64-bit POPCNT masks, and CSR spikes)
 *   - 2-pass in-place-safe O(dim * eff_rank) Behrens-Scharf / GoldenSlice oblique
 *     projector (scar_metal_oblique_proj_apply_zerocopy, eff_rank <= 256)
 */

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <dispatch/dispatch.h>
#include <dlfcn.h>

#include "scar_scientific_codec.h"
#include "scar_codec_internal.h"

#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

typedef struct {
    uint32_t rows;
    uint32_t cols;
    uint32_t blocks_per_row;
    uint32_t codec_mode;
    uint32_t scar_rank;
    uint32_t subflags2d;
    uint32_t num_blocks;
    uint32_t num_queries;
    uint32_t deq_offset;
    uint32_t gamma_offset;
    uint32_t ta_offset;
    uint32_t tb_offset;
    uint32_t codes_offset;
    uint32_t scales_offset;
    uint32_t zmask_offset;
    uint32_t nzero_offset;
    uint32_t spikes_offset;
    uint32_t num_spikes;
    uint32_t zmask_active_cnt;
    uint32_t nzero_active_cnt;
    uint32_t dir_words;
    uint32_t pad0;
} MetalSci2DGatherParams;

typedef struct {
    uint32_t dim;
    uint32_t num_frames;
    uint32_t eff_rank;
    uint32_t pad0;
} MetalObliqueProjParams;

static_assert(sizeof(MetalSci2DGatherParams) == 88, "MetalSci2DGatherParams ABI mismatch");
static_assert(sizeof(MetalObliqueProjParams) == 16, "MetalObliqueProjParams ABI mismatch");

static inline int checked_mul_sz(size_t a, size_t b, size_t* out) {
    if (a != 0u && b > SIZE_MAX / a) return -1;
    *out = a * b;
    return 0;
}

static inline uint32_t bv6_u8_offset_or(
    const ScarBlockViewV6* view,
    const uint8_t* ptr,
    uint32_t fallback_off
) {
    if (view != NULL && view->base_ptr != NULL && ptr != NULL &&
        ptr >= view->base_ptr && (size_t)(ptr - view->base_ptr) <= view->byte_len &&
        (size_t)(ptr - view->base_ptr) <= (size_t)UINT32_MAX) {
        return (uint32_t)(ptr - view->base_ptr);
    }
    return fallback_off;
}

/* Single-source-of-truth Metal library loader (mirrors scar_metal_infer.mm):
 *   1. Precompiled AOT scar.metallib exporting both scientific kernels
 *   2. Disk read of scar_infer_shaders.metal with inlined scar_math_2e_core.inc
 *      compiled under MTLMathModeSafe / fastMathEnabled = NO */
static id<MTLLibrary> scar_metal_load_shared_library(id<MTLDevice> device) {
    if (!device) return nil;
    NSError* err = nil;
    NSFileManager* fm = [NSFileManager defaultManager];

    Dl_info dl_info;
    NSString* dylib_dir = nil;
    if (dladdr((const void*)&scar_metal_load_shared_library, &dl_info) != 0 && dl_info.dli_fname != nullptr) {
        NSString* dylib_path = [NSString stringWithUTF8String:dl_info.dli_fname];
        dylib_dir = [dylib_path stringByDeletingLastPathComponent];
    }

    const char* force_jit_env = getenv("SCAR_METAL_FORCE_JIT");
    const char* force_emb_env = getenv("SCAR_METAL_FORCE_EMBEDDED");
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
        [candidate_metallibs addObject:@"scar.metallib"];
        [candidate_metallibs addObject:@"build/scar.metallib"];
        [candidate_metallibs addObject:@"native/build/scar.metallib"];

        for (NSString* p in candidate_metallibs) {
            if ([fm fileExistsAtPath:p]) {
                err = nil;
                id<MTLLibrary> lib = [device newLibraryWithURL:[NSURL fileURLWithPath:p] error:&err];
                if (lib != nil) {
                    id<MTLFunction> fn_g = [lib newFunctionWithName:@"scar_metal_sci2d_gather_kernel"];
                    id<MTLFunction> fn_p = [lib newFunctionWithName:@"scar_metal_oblique_proj_apply_kernel"];
                    if (fn_g != nil && fn_p != nil) {
                        return lib;
                    }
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
        return nil;
    }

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
            return nil;
        }
        msl_source = [msl_source stringByReplacingCharactersInRange:inc_range withString:inc_source];
    }

    MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
#if defined(__MAC_15_0) && __MAC_OS_X_VERSION_MAX_ALLOWED >= __MAC_15_0
    if (@available(macOS 15.0, *)) {
        opts.mathMode = MTLMathModeSafe;
    } else
#endif
    {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
        opts.fastMathEnabled = NO;
#pragma clang diagnostic pop
    }

    err = nil;
    return [device newLibraryWithSource:msl_source options:opts error:&err];
}

struct MetalSciContext {
    id<MTLDevice>               dev;
    id<MTLCommandQueue>         queue;
    id<MTLComputePipelineState> pso_gather;
    id<MTLComputePipelineState> pso_oblique_proj;
    id<MTLBuffer>               buf_e8_lut;
    id<MTLBuffer>               buf_d4_lut;
    id<MTLBuffer>               buf_signs64;
    int                         ready;
};

static MetalSciContext g_metal_sci = {nil, nil, nil, nil, nil, nil, nil, 0};

static int ensure_metal_sci_context(void) {
    static dispatch_once_t once_tok;
    dispatch_once(&once_tok, ^{
        @autoreleasepool {
            id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
            if (!dev) { g_metal_sci.ready = -1; return; }
            id<MTLCommandQueue> q = [dev newCommandQueue];
            if (!q) { g_metal_sci.ready = -1; return; }
            NSError* err = nil;
            id<MTLLibrary> lib = scar_metal_load_shared_library(dev);
            if (!lib) { g_metal_sci.ready = -1; return; }
            id<MTLFunction> fn_gather = [lib newFunctionWithName:@"scar_metal_sci2d_gather_kernel"];
            id<MTLFunction> fn_proj   = [lib newFunctionWithName:@"scar_metal_oblique_proj_apply_kernel"];
            if (!fn_gather || !fn_proj) { g_metal_sci.ready = -1; return; }
            id<MTLComputePipelineState> pso_g = [dev newComputePipelineStateWithFunction:fn_gather error:&err];
            if (!pso_g) { g_metal_sci.ready = -1; return; }
            err = nil;
            id<MTLComputePipelineState> pso_p = [dev newComputePipelineStateWithFunction:fn_proj error:&err];
            if (!pso_p) { g_metal_sci.ready = -1; return; }

            scar_ensure_global_luts();
            const float (*e8_lut)[8] = scar_get_canonical_e8_lut();
            float d4_lut[256][4];
            scar_sci_build_default_d4_lut(d4_lut);
            float signs64[64];
            scar_sci_build_default_signs64(signs64);

            id<MTLBuffer> b_e8 = [dev newBufferWithBytes:e8_lut length:256u * 8u * sizeof(float) options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_d4 = [dev newBufferWithBytes:d4_lut length:256u * 4u * sizeof(float) options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_sg = [dev newBufferWithBytes:signs64 length:64u * sizeof(float) options:MTLResourceStorageModeShared];
            if (!b_e8 || !b_d4 || !b_sg) { g_metal_sci.ready = -1; return; }

            g_metal_sci.dev              = dev;
            g_metal_sci.queue            = q;
            g_metal_sci.pso_gather       = pso_g;
            g_metal_sci.pso_oblique_proj = pso_p;
            g_metal_sci.buf_e8_lut       = b_e8;
            g_metal_sci.buf_d4_lut       = b_d4;
            g_metal_sci.buf_signs64      = b_sg;
            g_metal_sci.ready            = 1;
        }
    });
    return (g_metal_sci.ready == 1) ? 0 : -1;
}

extern "C" int scar_metal_sci2d_gather_blocks_zerocopy(
    const ScarBlockViewV6* view,
    const uint32_t* row_indices,
    const uint32_t* col_block_indices,
    size_t num_queries,
    float* out_blocks64
) {
    if (view == NULL || view->base_ptr == NULL || view->byte_len < 128u ||
        row_indices == NULL || col_block_indices == NULL || out_blocks64 == NULL || !view->is_2d) {
        return -1;
    }
    if (num_queries == 0u) return 0;
    if (num_queries > (size_t)UINT32_MAX || num_queries > SIZE_MAX / (64u * sizeof(float))) {
        return -1;
    }
    /* Fail-closed query bounds check matching C99 contract (M4) */
    for (size_t q = 0u; q < num_queries; ++q) {
        if (row_indices[q] >= view->rows || col_block_indices[q] >= view->blocks_per_row) {
            return -1;
        }
    }
    if (ensure_metal_sci_context() != 0) {
        return -1;
    }

    @autoreleasepool {
        size_t max_buf_len = (size_t)[g_metal_sci.dev maxBufferLength];
        size_t q_bytes = num_queries * sizeof(uint32_t);
        size_t out_bytes = num_queries * 64u * sizeof(float);
        if (q_bytes > max_buf_len || out_bytes > max_buf_len || view->byte_len > max_buf_len) {
            return -1;
        }

        size_t page_sz = (size_t)getpagesize();
        uintptr_t ptr_val = (uintptr_t)view->base_ptr;
        id<MTLBuffer> blob_buf = nil;
        /* Safe Zero-Copy: ONLY map with bytesNoCopy when page-aligned AND either
         * OS mmap-backed (where kernel zero-fills the trailing page) or an exact page multiple! */
        if (page_sz > 0u && (ptr_val % page_sz) == 0u && view->byte_len > 0u &&
            view->byte_len <= SIZE_MAX - page_sz + 1u &&
            (view->is_mmap_page_backed || (view->byte_len % page_sz) == 0u)) {
            size_t rounded_len = ((view->byte_len + page_sz - 1u) / page_sz) * page_sz;
            if (rounded_len <= max_buf_len) {
                blob_buf = [g_metal_sci.dev newBufferWithBytesNoCopy:(void*)view->base_ptr
                                                              length:rounded_len
                                                             options:MTLResourceStorageModeShared
                                                         deallocator:nil];
            }
        }
        if (!blob_buf) {
            blob_buf = [g_metal_sci.dev newBufferWithBytes:view->base_ptr
                                                    length:view->byte_len
                                                   options:MTLResourceStorageModeShared];
        }
        if (!blob_buf) return -1;

        id<MTLBuffer> row_buf = [g_metal_sci.dev newBufferWithBytes:row_indices length:q_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> col_buf = [g_metal_sci.dev newBufferWithBytes:col_block_indices length:q_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> out_buf = [g_metal_sci.dev newBufferWithLength:out_bytes options:MTLResourceStorageModeShared];
        if (!row_buf || !col_buf || !out_buf) return -1;

        /* CHG-03: ScarBlockViewV6 container pointers are alignment-safe const uint8_t* directly */
        MetalSci2DGatherParams params;
        memset(&params, 0, sizeof(params));
        params.rows             = view->rows;
        params.cols             = view->cols;
        params.blocks_per_row   = view->blocks_per_row;
        params.codec_mode       = view->hdr.codec_mode;
        params.scar_rank        = view->hdr2d.scar_rank;
        params.subflags2d       = view->subflags2d;
        params.num_blocks       = view->hdr.num_blocks;
        params.num_queries      = (uint32_t)num_queries;
        params.deq_offset       = bv6_u8_offset_or(view, view->row_m_f16, view->hdr2d.deq_offset);
        params.gamma_offset     = bv6_u8_offset_or(view, view->gamma_ranks, view->hdr2d.reserved[2]);
        params.ta_offset        = bv6_u8_offset_or(view, view->ta_2bit, view->hdr2d.ta_offset);
        params.tb_offset        = bv6_u8_offset_or(view, view->tb_2bit, view->hdr2d.tb_offset);
        params.codes_offset     = bv6_u8_offset_or(
            view,
            (view->raw_bypass_f32 != NULL) ? view->raw_bypass_f32 : view->codes_u8,
            view->hdr.codes_offset
        );
        params.scales_offset    = bv6_u8_offset_or(view, view->block_scales, view->hdr.scales_offset);
        params.zmask_offset     = view->hdr2d.reserved[3];
        params.nzero_offset     = view->hdr2d.reserved[4];
        params.spikes_offset    = bv6_u8_offset_or(view, view->row_spike_offsets, view->hdr2d.reserved[5]);
        params.num_spikes       = view->hdr.num_spikes;
        params.zmask_active_cnt = view->zmask_active_cnt;
        params.nzero_active_cnt = view->nzero_active_cnt;
        params.dir_words        = (uint32_t)(((uint64_t)view->hdr.num_blocks + 63ULL) >> 6);

        id<MTLCommandBuffer> cmd = [g_metal_sci.queue commandBuffer];
        if (!cmd) return -1;
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        if (!enc) return -1;

        [enc setComputePipelineState:g_metal_sci.pso_gather];
        [enc setBuffer:blob_buf offset:0 atIndex:0];
        [enc setBuffer:g_metal_sci.buf_e8_lut offset:0 atIndex:1];
        [enc setBuffer:g_metal_sci.buf_d4_lut offset:0 atIndex:2];
        [enc setBuffer:g_metal_sci.buf_signs64 offset:0 atIndex:3];
        [enc setBuffer:row_buf offset:0 atIndex:4];
        [enc setBuffer:col_buf offset:0 atIndex:5];
        [enc setBuffer:out_buf offset:0 atIndex:6];
        [enc setBytes:&params length:sizeof(params) atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(num_queries, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        if (cmd.status != MTLCommandBufferStatusCompleted) {
            return -1;
        }
        memcpy(out_blocks64, [out_buf contents], out_bytes);
    }
    return 0;
}

static id<MTLBuffer> bind_or_copy_ro_buffer(
    id<MTLDevice> dev,
    const void* ptr,
    size_t byte_len,
    size_t page_sz,
    size_t max_buf_len
) {
    if (byte_len > max_buf_len) return nil;
    if (page_sz > 0u && ((uintptr_t)ptr % page_sz) == 0u && (byte_len % page_sz) == 0u) {
        id<MTLBuffer> zc = [dev newBufferWithBytesNoCopy:(void*)ptr
                                                  length:byte_len
                                                 options:MTLResourceStorageModeShared
                                             deallocator:nil];
        if (zc != nil) return zc;
    }
    return [dev newBufferWithBytes:ptr length:byte_len options:MTLResourceStorageModeShared];
}

extern "C" int scar_metal_oblique_proj_apply_zerocopy(
    const float* u_j,
    const float* u_tilde_j,
    const float* in_d_by_t,
    float* out_d_by_t,
    uint32_t dim,
    uint32_t num_frames,
    uint32_t eff_rank
) {
    if (in_d_by_t == NULL || out_d_by_t == NULL || dim == 0u || num_frames == 0u) {
        return -1;
    }
    if (eff_rank > 256u) {
        return -1;
    }
    if (eff_rank > 0u && (u_j == NULL || u_tilde_j == NULL)) {
        return -1;
    }

    size_t io_numel = 0u, io_bytes = 0u;
    if (checked_mul_sz((size_t)dim, (size_t)num_frames, &io_numel) != 0 ||
        checked_mul_sz(io_numel, sizeof(float), &io_bytes) != 0) {
        return -1;
    }
    if (eff_rank == 0u) {
        if (out_d_by_t != in_d_by_t) {
            memmove(out_d_by_t, in_d_by_t, io_bytes);
        }
        for (size_t i = 0u; i < io_numel; ++i) {
            out_d_by_t[i] = scar_sanitize_f32(out_d_by_t[i]);
        }
        return 0;
    }

    size_t u_numel = 0u, u_bytes = 0u;
    if (checked_mul_sz((size_t)dim, (size_t)eff_rank, &u_numel) != 0 ||
        checked_mul_sz(u_numel, sizeof(float), &u_bytes) != 0) {
        return -1;
    }
    if (ensure_metal_sci_context() != 0) {
        return -1;
    }

    @autoreleasepool {
        size_t max_buf_len = (size_t)[g_metal_sci.dev maxBufferLength];
        if (io_bytes > max_buf_len || u_bytes > max_buf_len) {
            return -1;
        }
        size_t page_sz = (size_t)getpagesize();

        id<MTLBuffer> uj_buf = bind_or_copy_ro_buffer(g_metal_sci.dev, u_j, u_bytes, page_sz, max_buf_len);
        id<MTLBuffer> ut_buf = bind_or_copy_ro_buffer(g_metal_sci.dev, u_tilde_j, u_bytes, page_sz, max_buf_len);
        if (!uj_buf || !ut_buf) return -1;

        const bool in_place = (in_d_by_t == out_d_by_t);
        uintptr_t in_lo  = (uintptr_t)in_d_by_t;
        uintptr_t out_lo = (uintptr_t)out_d_by_t;
        bool disjoint = false;
        if (!in_place && io_bytes <= UINTPTR_MAX - in_lo && io_bytes <= UINTPTR_MAX - out_lo) {
            disjoint = (out_lo >= in_lo + io_bytes) || (in_lo >= out_lo + io_bytes);
        }

        id<MTLBuffer> in_buf = nil;
        id<MTLBuffer> out_buf = nil;
        bool out_is_zerocopy = false;

        if (in_place) {
            if (page_sz > 0u && (out_lo % page_sz) == 0u && (io_bytes % page_sz) == 0u) {
                in_buf = [g_metal_sci.dev newBufferWithBytesNoCopy:(void*)out_d_by_t
                                                            length:io_bytes
                                                           options:MTLResourceStorageModeShared
                                                       deallocator:nil];
                if (in_buf != nil) out_is_zerocopy = true;
            }
            if (!in_buf) {
                in_buf = [g_metal_sci.dev newBufferWithBytes:in_d_by_t
                                                      length:io_bytes
                                                     options:MTLResourceStorageModeShared];
            }
            out_buf = in_buf;
        } else {
            in_buf = bind_or_copy_ro_buffer(g_metal_sci.dev, in_d_by_t, io_bytes, page_sz, max_buf_len);
            if (disjoint && page_sz > 0u && (out_lo % page_sz) == 0u && (io_bytes % page_sz) == 0u) {
                out_buf = [g_metal_sci.dev newBufferWithBytesNoCopy:(void*)out_d_by_t
                                                             length:io_bytes
                                                            options:MTLResourceStorageModeShared
                                                        deallocator:nil];
                if (out_buf != nil) out_is_zerocopy = true;
            }
            if (!out_buf) {
                out_buf = [g_metal_sci.dev newBufferWithLength:io_bytes
                                                       options:MTLResourceStorageModeShared];
            }
        }
        if (!in_buf || !out_buf) return -1;

        MetalObliqueProjParams params;
        params.dim        = dim;
        params.num_frames = num_frames;
        params.eff_rank   = eff_rank;
        params.pad0       = 0u;

        NSUInteger max_tg = [g_metal_sci.pso_oblique_proj maxTotalThreadsPerThreadgroup];
        NSUInteger tg_size = (dim <= 64u) ? 64u : 128u;
        if (tg_size > max_tg) tg_size = (max_tg >= 64u) ? 64u : 32u;

        id<MTLCommandBuffer> cmd = [g_metal_sci.queue commandBuffer];
        if (!cmd) return -1;
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        if (!enc) return -1;

        [enc setComputePipelineState:g_metal_sci.pso_oblique_proj];
        [enc setBuffer:uj_buf offset:0 atIndex:0];
        [enc setBuffer:ut_buf offset:0 atIndex:1];
        [enc setBuffer:in_buf offset:0 atIndex:2];
        [enc setBuffer:out_buf offset:0 atIndex:3];
        [enc setBytes:&params length:sizeof(params) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)num_frames, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(tg_size, 1, 1)];
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        if (cmd.status != MTLCommandBufferStatusCompleted) {
            return -1;
        }
        if (!out_is_zerocopy) {
            memcpy(out_d_by_t, [out_buf contents], io_bytes);
        }
    }
    return 0;
}
