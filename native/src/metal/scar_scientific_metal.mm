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
#include "scar_metal_loader.h"

#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

using MetalSci2DGatherParams = ScarGpuSci2DGatherParams;
using MetalSci2DQuantParams  = ScarGpuSci2DQuantParams;
using MetalObliqueProjParams = ScarGpuObliqueProjParams;
using MetalNdSynthParams     = ScarGpuNdSynthParams;
using MetalNdProjParams      = ScarGpuNdProjParams;
using MetalSzr6UnpackParams  = ScarGpuSzr6UnpackParams;

static const char* const kSciMetalKernelNames[] = {
    "scar_metal_sci2d_gather_kernel",
    "scar_metal_sci2d_decode_kernel",
    "scar_metal_sci2d_quantize_blocks_kernel",
    "scar_metal_oblique_proj_apply_kernel",
    "scar_metal_oblique_proj_apply_tiled32_r16_kernel",
    "scar_metal_oblique_proj_apply_tiled32_kernel",
    "scar_metal_nd_synth_3d_kernel",
    "scar_metal_nd_apply_spikes3d_kernel",
    "scar_metal_nd_project_3d_kernel",
    "scar_metal_szr6_v2_unpack_kernel",
    "scar_metal_szr6_v2_apply_patches_kernel"
};
static constexpr size_t kSciMetalKernelCount = sizeof(kSciMetalKernelNames) / sizeof(kSciMetalKernelNames[0]);

/* Single-source Metal AOT/JIT loader shared via scar_metal_loader.h (PAIR-03) */
static id<MTLLibrary> scar_metal_load_shared_library(id<MTLDevice> device) {
    NSMutableArray<NSString*>* req = [NSMutableArray arrayWithCapacity:kSciMetalKernelCount];
    for (size_t i = 0u; i < kSciMetalKernelCount; ++i) {
        [req addObject:[NSString stringWithUTF8String:kSciMetalKernelNames[i]]];
    }
    return scar_metal_load_library_common(
        device,
        (const void*)&scar_metal_load_shared_library,
        "ScarSciMetal",
        req
    );
}

struct MetalSciContext {
    id<MTLDevice>               dev;
    id<MTLCommandQueue>         queue;
    id<MTLComputePipelineState> pso_gather;
    id<MTLComputePipelineState> pso_decode;
    id<MTLComputePipelineState> pso_quant;
    id<MTLComputePipelineState> pso_oblique_proj;
    id<MTLComputePipelineState> pso_oblique_proj_tiled32_r16;
    id<MTLComputePipelineState> pso_oblique_proj_tiled32;
    id<MTLComputePipelineState> pso_nd_synth_3d;
    id<MTLComputePipelineState> pso_nd_spikes_3d;
    id<MTLComputePipelineState> pso_nd_proj_3d;
    id<MTLComputePipelineState> pso_szr6_unpack;
    id<MTLComputePipelineState> pso_szr6_patches;
    id<MTLBuffer>               buf_e8_lut;
    id<MTLBuffer>               buf_d4_lut;
    id<MTLBuffer>               buf_signs64;
    id<MTLBuffer>               buf_dummy64;
    int                         ready;
};

static MetalSciContext g_metal_sci = {
    nil, nil, nil, nil, nil, nil, nil, nil, nil, nil, nil, nil, nil, nil, nil, nil, nil, 0
};

static int ensure_metal_sci_context(void) {
    static dispatch_once_t once_tok;
    dispatch_once(&once_tok, ^{
        @autoreleasepool {
            id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
            if (!dev) { g_metal_sci.ready = -1; return; }
            id<MTLCommandQueue> q = [dev newCommandQueue];
            if (!q) { g_metal_sci.ready = -1; return; }
            id<MTLLibrary> lib = scar_metal_load_shared_library(dev);
            if (!lib) { g_metal_sci.ready = -1; return; }
            id<MTLComputePipelineState> psos[kSciMetalKernelCount];
            for (size_t i = 0u; i < kSciMetalKernelCount; ++i) {
                psos[i] = scar_metal_make_pso_common(dev, lib, kSciMetalKernelNames[i], "ScarSciMetal");
                if (!psos[i]) { g_metal_sci.ready = -1; return; }
            }

            scar_ensure_global_luts();
            const float (*e8_lut)[8] = scar_get_canonical_e8_lut();
            const float (*d4_lut)[4] = scar_sci_get_default_d4_lut();
            const float* signs64     = scar_sci_get_default_signs64();

            id<MTLBuffer> b_e8  = [dev newBufferWithBytes:e8_lut length:256u * 8u * sizeof(float) options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_d4  = [dev newBufferWithBytes:d4_lut length:256u * 4u * sizeof(float) options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_sg  = [dev newBufferWithBytes:signs64 length:64u * sizeof(float) options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_dum = [dev newBufferWithLength:256u options:MTLResourceStorageModeShared];
            if (!b_e8 || !b_d4 || !b_sg || !b_dum) { g_metal_sci.ready = -1; return; }

            g_metal_sci.dev                          = dev;
            g_metal_sci.queue                        = q;
            g_metal_sci.pso_gather                   = psos[0];
            g_metal_sci.pso_decode                   = psos[1];
            g_metal_sci.pso_quant                    = psos[2];
            g_metal_sci.pso_oblique_proj             = psos[3];
            g_metal_sci.pso_oblique_proj_tiled32_r16 = psos[4];
            g_metal_sci.pso_oblique_proj_tiled32     = psos[5];
            g_metal_sci.pso_nd_synth_3d              = psos[6];
            g_metal_sci.pso_nd_spikes_3d             = psos[7];
            g_metal_sci.pso_nd_proj_3d               = psos[8];
            g_metal_sci.pso_szr6_unpack              = psos[9];
            g_metal_sci.pso_szr6_patches             = psos[10];
            g_metal_sci.buf_e8_lut                   = b_e8;
            g_metal_sci.buf_d4_lut                   = b_d4;
            g_metal_sci.buf_signs64                  = b_sg;
            g_metal_sci.buf_dummy64                  = b_dum;
            g_metal_sci.ready                        = 1;
        }
    });
    return (g_metal_sci.ready == 1) ? 0 : -1;
}

static void encode_metal_sci_stage(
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
        [enc setBuffer:bufs[i] offset:(offsets_opt != NULL ? offsets_opt[i] : 0u) atIndex:i];
    }
    [enc setBytes:params length:params_len atIndex:n_bufs];
    [enc dispatchThreadgroups:grid_tgs threadsPerThreadgroup:MTLSizeMake(tg_size, 1, 1)];
}

static int commit_metal_sci_cmd(
    id<MTLCommandBuffer> cmd,
    id<MTLComputeCommandEncoder> enc,
    void* out_host_opt,
    id<MTLBuffer> out_buf_opt,
    size_t out_bytes,
    bool out_is_zc
) {
    [enc endEncoding];
    [cmd commit];
    [cmd waitUntilCompleted];
    if (cmd.status != MTLCommandBufferStatusCompleted) return -1;
    if (out_host_opt != NULL && out_buf_opt != nil && !out_is_zc) {
        memcpy(out_host_opt, [out_buf_opt contents], out_bytes);
    }
    return 0;
}

static int dispatch_metal_sci_grid(
    id<MTLComputePipelineState> pso,
    id<MTLBuffer> __strong const* bufs,
    NSUInteger n_bufs,
    const void* params,
    NSUInteger params_len,
    MTLSize grid_tgs,
    NSUInteger tg_size
) {
    id<MTLCommandBuffer> cmd = [g_metal_sci.queue commandBuffer];
    if (!cmd) return -1;
    id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
    if (!enc) return -1;
    encode_metal_sci_stage(enc, pso, bufs, NULL, n_bufs, params, params_len, grid_tgs, tg_size);
    return commit_metal_sci_cmd(cmd, enc, NULL, nil, 0u, true);
}

static int dispatch_metal_sci_1d(
    id<MTLComputePipelineState> pso,
    id<MTLBuffer> __strong const* bufs,
    NSUInteger n_bufs,
    const void* params,
    NSUInteger params_len,
    NSUInteger grid_tgs,
    NSUInteger tg_size
) {
    return dispatch_metal_sci_grid(pso, bufs, n_bufs, params, params_len, MTLSizeMake(grid_tgs, 1, 1), tg_size);
}

static id<MTLBuffer> bind_or_stage_mtl_buffer(
    id<MTLDevice> dev,
    const void* ptr,
    size_t byte_len,
    size_t page_sz,
    size_t max_buf_len,
    bool allow_zerocopy,
    bool copy_in_on_stage,
    bool* out_is_zerocopy_opt
) {
    if (out_is_zerocopy_opt != NULL) *out_is_zerocopy_opt = false;
    if (byte_len > max_buf_len) return nil;
    if (allow_zerocopy && page_sz > 0u && ((uintptr_t)ptr % page_sz) == 0u && (byte_len % page_sz) == 0u) {
        id<MTLBuffer> zc = [dev newBufferWithBytesNoCopy:(void*)ptr
                                                  length:byte_len
                                                 options:MTLResourceStorageModeShared
                                             deallocator:nil];
        if (zc != nil) {
            if (out_is_zerocopy_opt != NULL) *out_is_zerocopy_opt = true;
            return zc;
        }
    }
    if (copy_in_on_stage) {
        return [dev newBufferWithBytes:ptr length:byte_len options:MTLResourceStorageModeShared];
    }
    return [dev newBufferWithLength:byte_len options:MTLResourceStorageModeShared];
}

static id<MTLBuffer> bind_or_copy_blob_view_buf(
    id<MTLDevice> dev,
    const ScarBlockViewV6* view,
    size_t page_sz,
    size_t max_buf_len
) {
    if (view->byte_len > max_buf_len) return nil;
    uintptr_t ptr_val = (uintptr_t)view->base_ptr;
    /* Safe Zero-Copy: ONLY map with bytesNoCopy when page-aligned AND either
     * OS mmap-backed (where kernel zero-fills the trailing page) or an exact page multiple! */
    if (page_sz > 0u && (ptr_val % page_sz) == 0u && view->byte_len > 0u &&
        view->byte_len <= SIZE_MAX - page_sz + 1u &&
        (view->is_mmap_page_backed || (view->byte_len % page_sz) == 0u)) {
        size_t rounded_len = ((view->byte_len + page_sz - 1u) / page_sz) * page_sz;
        if (rounded_len <= max_buf_len) {
            id<MTLBuffer> zc = [dev newBufferWithBytesNoCopy:(void*)view->base_ptr
                                                      length:rounded_len
                                                     options:MTLResourceStorageModeShared
                                                 deallocator:nil];
            if (zc != nil) return zc;
        }
    }
    return [dev newBufferWithBytes:view->base_ptr length:view->byte_len options:MTLResourceStorageModeShared];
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
        id<MTLBuffer> blob_buf = bind_or_copy_blob_view_buf(g_metal_sci.dev, view, page_sz, max_buf_len);
        if (!blob_buf) return -1;

        id<MTLBuffer> row_buf = bind_or_stage_mtl_buffer(g_metal_sci.dev, row_indices, q_bytes, page_sz, max_buf_len, true, true, NULL);
        id<MTLBuffer> col_buf = bind_or_stage_mtl_buffer(g_metal_sci.dev, col_block_indices, q_bytes, page_sz, max_buf_len, true, true, NULL);
        bool out_zc = false;
        bool out_disjoint = !scar_byte_ranges_overlap(out_blocks64, out_bytes, view->base_ptr, view->byte_len) &&
                            !scar_byte_ranges_overlap(out_blocks64, out_bytes, row_indices, q_bytes) &&
                            !scar_byte_ranges_overlap(out_blocks64, out_bytes, col_block_indices, q_bytes);
        id<MTLBuffer> out_buf = bind_or_stage_mtl_buffer(
            g_metal_sci.dev, out_blocks64, out_bytes, page_sz, max_buf_len, out_disjoint, false, &out_zc
        );
        if (!row_buf || !col_buf || !out_buf) return -1;

        /* Single-source SC2DSCAR v2 gather params via scar_sci2d_build_gather_params() */
        MetalSci2DGatherParams params;
        scar_sci2d_build_gather_params(view, (uint32_t)num_queries, &params);

        id<MTLBuffer> bufs[7] = {
            blob_buf, g_metal_sci.buf_e8_lut, g_metal_sci.buf_d4_lut, g_metal_sci.buf_signs64,
            row_buf, col_buf, out_buf
        };
        if (dispatch_metal_sci_1d(g_metal_sci.pso_gather, bufs, 7u, &params, sizeof(params), num_queries, 64u) != 0) {
            return -1;
        }
        if (!out_zc) {
            memcpy(out_blocks64, [out_buf contents], out_bytes);
        }
    }
    return 0;
}

/* Single-source Metal encoder helper: appends SC2DSCAR v2 decode into an open compute encoder */
static void encode_metal_sci2d_decode_into(
    id<MTLComputeCommandEncoder> enc,
    id<MTLBuffer> blob_buf,
    NSUInteger blob_off,
    id<MTLBuffer> out_buf,
    const ScarBlockViewV6* view
) {
    MetalSci2DGatherParams p2d;
    scar_sci2d_build_gather_params(view, view->hdr.num_blocks, &p2d);
    id<MTLBuffer> bufs[5] = {
        blob_buf, g_metal_sci.buf_e8_lut, g_metal_sci.buf_d4_lut, g_metal_sci.buf_signs64, out_buf
    };
    const NSUInteger offs[5] = { blob_off, 0u, 0u, 0u, 0u };
    encode_metal_sci_stage(
        enc, g_metal_sci.pso_decode, bufs, offs, 5u, &p2d, sizeof(p2d),
        MTLSizeMake((NSUInteger)view->hdr.num_blocks, 1, 1), 64u
    );
}

extern "C" int scar_metal_sci2d_decode_zerocopy(
    const ScarBlockViewV6* view,
    float* out_mat,
    size_t out_numel_cap
) {
    size_t out_bytes = 0u;
    if (scar_sci2d_validate_decode_args(view, out_mat, out_numel_cap, NULL, &out_bytes) != 0) {
        return -1;
    }
    if (ensure_metal_sci_context() != 0) {
        return -1;
    }

    @autoreleasepool {
        size_t max_buf_len = (size_t)[g_metal_sci.dev maxBufferLength];
        if (out_bytes > max_buf_len || view->byte_len > max_buf_len) {
            return -1;
        }
        size_t page_sz = (size_t)getpagesize();
        id<MTLBuffer> blob_buf = bind_or_copy_blob_view_buf(g_metal_sci.dev, view, page_sz, max_buf_len);
        if (!blob_buf) return -1;

        bool out_zc = false;
        bool disjoint = !scar_byte_ranges_overlap(out_mat, out_bytes, view->base_ptr, view->byte_len);
        id<MTLBuffer> out_buf = bind_or_stage_mtl_buffer(
            g_metal_sci.dev, out_mat, out_bytes, page_sz, max_buf_len, disjoint, false, &out_zc
        );
        if (!out_buf) return -1;

        id<MTLCommandBuffer> cmd = [g_metal_sci.queue commandBuffer];
        if (!cmd) return -1;
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        if (!enc) return -1;
        encode_metal_sci2d_decode_into(enc, blob_buf, 0u, out_buf, view);
        if (commit_metal_sci_cmd(cmd, enc, out_mat, out_buf, out_bytes, out_zc) != 0) {
            return -1;
        }
    }
    return 0;
}

extern "C" int scar_metal_sci2d_quantize_blocks_zerocopy(
    const float* blocks64_in,
    size_t num_blocks,
    uint32_t codec_mode,
    int biorthogonal,
    int init_by_rms,
    int emit_g0_mask,
    const float (*d4_lut_opt)[4],
    const float* signs64_opt,
    uint8_t* out_codes,
    float* out_scales,
    float* out_rec_opt
) {
    size_t in_bytes = 0u, codes_bytes = 0u, scale_bytes = 0u;
    if (scar_sci2d_validate_quant_blocks_args(
            blocks64_in, num_blocks, codec_mode, out_codes, out_scales,
            &in_bytes, &codes_bytes, &scale_bytes) != 0) {
        return -1;
    }
    if (ensure_metal_sci_context() != 0) {
        return -1;
    }

    @autoreleasepool {
        size_t max_buf_len = (size_t)[g_metal_sci.dev maxBufferLength];
        if (in_bytes > max_buf_len || codes_bytes > max_buf_len || scale_bytes > max_buf_len) {
            return -1;
        }
        size_t page_sz = (size_t)getpagesize();

        id<MTLBuffer> in_buf = bind_or_stage_mtl_buffer(g_metal_sci.dev, blocks64_in, in_bytes, page_sz, max_buf_len, true, true, NULL);
        id<MTLBuffer> d4_buf = (d4_lut_opt != NULL && d4_lut_opt != scar_sci_get_default_d4_lut())
            ? [g_metal_sci.dev newBufferWithBytes:d4_lut_opt length:256u * 4u * sizeof(float) options:MTLResourceStorageModeShared]
            : g_metal_sci.buf_d4_lut;
        id<MTLBuffer> sg_buf = (signs64_opt != NULL && signs64_opt != scar_sci_get_default_signs64())
            ? [g_metal_sci.dev newBufferWithBytes:signs64_opt length:64u * sizeof(float) options:MTLResourceStorageModeShared]
            : g_metal_sci.buf_signs64;
        if (!in_buf || !d4_buf || !sg_buf) return -1;

        bool codes_zc = false, scales_zc = false, rec_zc = false;
        bool codes_disj = !scar_byte_ranges_overlap(out_codes, codes_bytes, blocks64_in, in_bytes) &&
                          !scar_byte_ranges_overlap(out_codes, codes_bytes, out_scales, scale_bytes) &&
                          (out_rec_opt == NULL || !scar_byte_ranges_overlap(out_codes, codes_bytes, out_rec_opt, in_bytes));
        bool scales_disj = !scar_byte_ranges_overlap(out_scales, scale_bytes, blocks64_in, in_bytes) &&
                           !scar_byte_ranges_overlap(out_scales, scale_bytes, out_codes, codes_bytes) &&
                           (out_rec_opt == NULL || !scar_byte_ranges_overlap(out_scales, scale_bytes, out_rec_opt, in_bytes));
        id<MTLBuffer> codes_buf = bind_or_stage_mtl_buffer(
            g_metal_sci.dev, out_codes, codes_bytes, page_sz, max_buf_len, codes_disj, false, &codes_zc
        );
        id<MTLBuffer> scales_buf = bind_or_stage_mtl_buffer(
            g_metal_sci.dev, out_scales, scale_bytes, page_sz, max_buf_len, scales_disj, false, &scales_zc
        );
        id<MTLBuffer> rec_buf = g_metal_sci.buf_dummy64;
        if (out_rec_opt != NULL) {
            bool rec_disj = !scar_byte_ranges_overlap(out_rec_opt, in_bytes, blocks64_in, in_bytes) &&
                            !scar_byte_ranges_overlap(out_rec_opt, in_bytes, out_codes, codes_bytes) &&
                            !scar_byte_ranges_overlap(out_rec_opt, in_bytes, out_scales, scale_bytes);
            rec_buf = bind_or_stage_mtl_buffer(
                g_metal_sci.dev, out_rec_opt, in_bytes, page_sz, max_buf_len, rec_disj, false, &rec_zc
            );
        }
        if (!codes_buf || !scales_buf || !rec_buf) return -1;

        MetalSci2DQuantParams params;
        scar_sci2d_build_quant_params(
            (uint32_t)num_blocks, codec_mode, biorthogonal,
            (signs64_opt != NULL) ? 1 : 0, (out_rec_opt != NULL) ? 1 : 0,
            emit_g0_mask, init_by_rms, &params
        );

        id<MTLBuffer> bufs[7] = {
            in_buf, g_metal_sci.buf_e8_lut, d4_buf, sg_buf, codes_buf, scales_buf, rec_buf
        };
        if (dispatch_metal_sci_1d(
                g_metal_sci.pso_quant, bufs, 7u, &params, sizeof(params), (NSUInteger)num_blocks, 64u) != 0) {
            return -1;
        }
        if (!codes_zc)  memcpy(out_codes, [codes_buf contents], codes_bytes);
        if (!scales_zc) memcpy(out_scales, [scales_buf contents], scale_bytes);
        if (out_rec_opt != NULL && !rec_zc) memcpy(out_rec_opt, [rec_buf contents], in_bytes);
    }
    return 0;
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
    if (scar_oblique_proj_validate_apply_args(
            u_j, u_tilde_j, in_d_by_t, out_d_by_t, dim, num_frames, eff_rank) != 0) {
        return -1;
    }

    size_t io_numel = 0u, io_bytes = 0u;
    if (scar_checked_mul_sz((size_t)dim, (size_t)num_frames, &io_numel) != 0 ||
        scar_checked_mul_sz(io_numel, sizeof(float), &io_bytes) != 0) {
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
    if (scar_checked_mul_sz((size_t)dim, (size_t)eff_rank, &u_numel) != 0 ||
        scar_checked_mul_sz(u_numel, sizeof(float), &u_bytes) != 0) {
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

        id<MTLBuffer> uj_buf = bind_or_stage_mtl_buffer(g_metal_sci.dev, u_j, u_bytes, page_sz, max_buf_len, true, true, NULL);
        id<MTLBuffer> ut_buf = bind_or_stage_mtl_buffer(g_metal_sci.dev, u_tilde_j, u_bytes, page_sz, max_buf_len, true, true, NULL);
        if (!uj_buf || !ut_buf) return -1;

        const bool in_place = (in_d_by_t == out_d_by_t);
        const bool u_disjoint = !scar_byte_ranges_overlap(out_d_by_t, io_bytes, u_j, u_bytes) &&
                                !scar_byte_ranges_overlap(out_d_by_t, io_bytes, u_tilde_j, u_bytes);
        const bool disjoint = !in_place && u_disjoint &&
                              !scar_byte_ranges_overlap(in_d_by_t, io_bytes, out_d_by_t, io_bytes);

        id<MTLBuffer> in_buf = nil;
        id<MTLBuffer> out_buf = nil;
        bool out_is_zerocopy = false;

        if (in_place) {
            in_buf = bind_or_stage_mtl_buffer(
                g_metal_sci.dev, out_d_by_t, io_bytes, page_sz, max_buf_len, u_disjoint, true, &out_is_zerocopy
            );
            out_buf = in_buf;
        } else {
            in_buf = bind_or_stage_mtl_buffer(g_metal_sci.dev, in_d_by_t, io_bytes, page_sz, max_buf_len, true, true, NULL);
            out_buf = bind_or_stage_mtl_buffer(
                g_metal_sci.dev, out_d_by_t, io_bytes, page_sz, max_buf_len, disjoint, false, &out_is_zerocopy
            );
        }
        if (!in_buf || !out_buf) return -1;

        MetalObliqueProjParams params;
        params.dim        = dim;
        params.num_frames = num_frames;
        params.eff_rank   = eff_rank;
        params.pad0       = 0u;

        id<MTLComputePipelineState> pso_tiled = (eff_rank <= 16u)
            ? g_metal_sci.pso_oblique_proj_tiled32_r16
            : g_metal_sci.pso_oblique_proj_tiled32;
        const bool use_tiled32 = (eff_rank <= 64u && num_frames >= 32u &&
                                  [pso_tiled maxTotalThreadsPerThreadgroup] >= 128u);
        id<MTLComputePipelineState> pso_use = use_tiled32 ? pso_tiled : g_metal_sci.pso_oblique_proj;
        NSUInteger grid_x = 0u;
        NSUInteger tg_x   = 0u;
        if (use_tiled32) {
            grid_x = ((NSUInteger)num_frames + 31u) >> 5;
            tg_x   = 128u;
        } else {
            NSUInteger max_tg = [g_metal_sci.pso_oblique_proj maxTotalThreadsPerThreadgroup];
            tg_x = (dim <= 64u) ? 64u : 128u;
            if (tg_x > max_tg) tg_x = (max_tg >= 64u) ? 64u : 32u;
            grid_x = (NSUInteger)num_frames;
        }
        id<MTLBuffer> bufs[4] = { uj_buf, ut_buf, in_buf, out_buf };
        if (dispatch_metal_sci_1d(pso_use, bufs, 4u, &params, sizeof(params), grid_x, tg_x) != 0) {
            return -1;
        }
        if (!out_is_zerocopy) {
            memcpy(out_d_by_t, [out_buf contents], io_bytes);
        }
    }
    return 0;
}

extern "C" int scar_metal_is_available(void) {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (dev == nil) return 0;
        id<MTLCommandQueue> q = [dev newCommandQueue];
        return (q != nil) ? 1 : 0;
    }
}

/* Single-source Metal encoder helper: appends SCARNDv1 (2D decode -> 3D synth -> spikes3d) in 1 cmd buffer */
static void encode_metal_nd_decode_into(
    id<MTLComputeCommandEncoder> enc,
    id<MTLBuffer> blob_buf,
    NSUInteger nd_off,
    id<MTLBuffer> emap_buf,
    id<MTLBuffer> out_3d_buf,
    const ScarNDMmapView* view
) {
    encode_metal_sci2d_decode_into(enc, blob_buf, nd_off + (NSUInteger)view->hdr.sc2d_offset, emap_buf, &view->spatial_view);

    MetalNdSynthParams ps;
    scar_nd_build_synth_params(view, &ps);
    NSUInteger gx = ((NSUInteger)ps.m_spatial + (SCAR_ND_TILE_M - 1u)) >> SCAR_ND_TILE_M_SHIFT;
    NSUInteger gy = ((NSUInteger)ps.d0 + (SCAR_ND_TILE_T - 1u)) >> SCAR_ND_TILE_T_SHIFT;
    id<MTLBuffer> sbufs[3] = { blob_buf, emap_buf, out_3d_buf };
    const NSUInteger soffs[3] = { nd_off, 0u, 0u };
    encode_metal_sci_stage(
        enc, g_metal_sci.pso_nd_synth_3d, sbufs, soffs, 3u, &ps, sizeof(ps),
        MTLSizeMake(gx, gy, 1), SCAR_ND_TILE_M
    );

    if (ps.num_3d_spikes > 0u) {
        NSUInteger sg = (NSUInteger)scar_core_ceil_div_256_u64((uint64_t)ps.num_3d_spikes);
        id<MTLBuffer> spbufs[2] = { blob_buf, out_3d_buf };
        const NSUInteger spoffs[2] = { nd_off, 0u };
        encode_metal_sci_stage(
            enc, g_metal_sci.pso_nd_spikes_3d, spbufs, spoffs, 2u, &ps, sizeof(ps),
            MTLSizeMake(sg, 1, 1), SCAR_GPU_1D_BLOCK_256
        );
    }
}

extern "C" int scar_metal_nd_decode_zerocopy(
    const ScarNDMmapView* view,
    float* out_3d,
    size_t out_numel_cap
) {
    size_t m_sp = 0u, total = 0u, out_bytes = 0u;
    if (scar_nd_validate_decode_args(view, out_3d, out_numel_cap, &m_sp, &total, &out_bytes) != 0) {
        return -1;
    }
    if (scar_byte_ranges_overlap(out_3d, out_bytes, view->base_ptr, view->byte_len)) {
        return -1;
    }
    if ((view->hdr.flags & SCAR_ND_FLAG_RAW_BYPASS) != 0u) {
        memcpy(out_3d, view->base_ptr + view->hdr.sc2d_offset, out_bytes);
        return 0;
    }
    size_t emap_bytes = 0u;
    if (scar_checked_mul3_sz((size_t)view->hdr.k_spec, m_sp, sizeof(float), &emap_bytes) != 0) {
        return -1;
    }
    if (ensure_metal_sci_context() != 0) {
        return -1;
    }

    @autoreleasepool {
        size_t max_buf_len = (size_t)[g_metal_sci.dev maxBufferLength];
        if (view->byte_len > max_buf_len || out_bytes > max_buf_len || emap_bytes > max_buf_len) {
            return -1;
        }
        size_t page_sz = (size_t)getpagesize();
        id<MTLBuffer> blob_buf = bind_or_stage_mtl_buffer(
            g_metal_sci.dev, view->base_ptr, view->byte_len, page_sz, max_buf_len, true, true, NULL
        );
        id<MTLBuffer> emap_buf = [g_metal_sci.dev newBufferWithLength:emap_bytes options:MTLResourceStorageModePrivate];
        bool out_zc = false;
        id<MTLBuffer> out_buf = bind_or_stage_mtl_buffer(
            g_metal_sci.dev, out_3d, out_bytes, page_sz, max_buf_len, true, false, &out_zc
        );
        if (!blob_buf || !emap_buf || !out_buf) return -1;

        id<MTLCommandBuffer> cmd = [g_metal_sci.queue commandBuffer];
        if (!cmd) return -1;
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        if (!enc) return -1;
        encode_metal_nd_decode_into(enc, blob_buf, 0u, emap_buf, out_buf, view);
        if (commit_metal_sci_cmd(cmd, enc, out_3d, out_buf, out_bytes, out_zc) != 0) return -1;
    }
    return 0;
}

extern "C" int scar_metal_nd_project_3d_zerocopy(
    const float* work_3d,
    const float* u_spec,
    uint32_t d0,
    uint32_t m_spatial,
    uint32_t k_spec,
    float* out_emap
) {
    size_t work_bytes = 0u, uspec_bytes = 0u, emap_bytes = 0u;
    if (scar_nd_validate_project_args(
            work_3d, u_spec, out_emap, d0, m_spatial, k_spec,
            &work_bytes, &uspec_bytes, &emap_bytes) != 0) {
        return -1;
    }
    if (scar_byte_ranges_overlap(out_emap, emap_bytes, work_3d, work_bytes) ||
        scar_byte_ranges_overlap(out_emap, emap_bytes, u_spec, uspec_bytes)) {
        return -1;
    }
    if (ensure_metal_sci_context() != 0) {
        return -1;
    }

    @autoreleasepool {
        size_t max_buf_len = (size_t)[g_metal_sci.dev maxBufferLength];
        if (work_bytes > max_buf_len || uspec_bytes > max_buf_len || emap_bytes > max_buf_len) {
            return -1;
        }
        size_t page_sz = (size_t)getpagesize();
        id<MTLBuffer> w_buf = bind_or_stage_mtl_buffer(g_metal_sci.dev, work_3d, work_bytes, page_sz, max_buf_len, true, true, NULL);
        id<MTLBuffer> u_buf = bind_or_stage_mtl_buffer(g_metal_sci.dev, u_spec, uspec_bytes, page_sz, max_buf_len, true, true, NULL);
        bool out_zc = false;
        id<MTLBuffer> e_buf = bind_or_stage_mtl_buffer(g_metal_sci.dev, out_emap, emap_bytes, page_sz, max_buf_len, true, false, &out_zc);
        if (!w_buf || !u_buf || !e_buf) return -1;

        MetalNdProjParams pp;
        pp.d0        = d0;
        pp.m_spatial = m_spatial;
        pp.k_spec    = k_spec;
        pp.pad0      = 0u;

        id<MTLBuffer> bufs[3] = { w_buf, u_buf, e_buf };
        MTLSize grid = MTLSizeMake(
            ((NSUInteger)m_spatial + (SCAR_ND_TILE_M - 1u)) >> SCAR_ND_TILE_M_SHIFT,
            ((NSUInteger)k_spec + (SCAR_ND_TILE_T - 1u)) >> SCAR_ND_TILE_T_SHIFT,
            1
        );
        if (dispatch_metal_sci_grid(g_metal_sci.pso_nd_proj_3d, bufs, 3u, &pp, sizeof(pp), grid, SCAR_ND_TILE_M) != 0) {
            return -1;
        }
        if (!out_zc) {
            memcpy(out_emap, [e_buf contents], emap_bytes);
        }
    }
    return 0;
}

extern "C" int scar_metal_zarr3_nd_decode_contig_zerocopy(
    const uint8_t* src,
    size_t src_len,
    void* dst_buf,
    size_t dst_byte_cap,
    ScarZarrDtype expected_dtype,
    int dst_big_endian
) {
    ScarZarr3GpuDecodePlan plan;
    if (scar_zarr3_nd_prepare_gpu_plan(src, src_len, dst_buf, dst_byte_cap, expected_dtype, &plan) != 0) {
        return -1;
    }
    size_t out_bytes = (size_t)plan.hdr.raw_bytes;
    if (scar_byte_ranges_overlap(dst_buf, out_bytes, src, src_len)) {
        return -1;
    }
    if (ensure_metal_sci_context() != 0) {
        return -1;
    }

    @autoreleasepool {
        size_t max_buf_len = (size_t)[g_metal_sci.dev maxBufferLength];
        if (src_len > max_buf_len || out_bytes > max_buf_len ||
            plan.f32_bytes > max_buf_len || plan.emap_bytes > max_buf_len) {
            return -1;
        }
        size_t page_sz = (size_t)getpagesize();
        id<MTLBuffer> blob_buf = bind_or_stage_mtl_buffer(
            g_metal_sci.dev, src, src_len, page_sz, max_buf_len, true, true, NULL
        );
        bool out_zc = false;
        id<MTLBuffer> out_buf = bind_or_stage_mtl_buffer(
            g_metal_sci.dev, dst_buf, out_bytes, page_sz, max_buf_len, true, false, &out_zc
        );
        if (!blob_buf || !out_buf) return -1;

        id<MTLBuffer> f32_buf  = g_metal_sci.buf_dummy64;
        NSUInteger    f32_off  = 0u;
        id<MTLBuffer> emap_buf = nil;
        if (!plan.is_raw) {
            if (plan.is_tucker && plan.nd_raw_bypass) {
                f32_buf = blob_buf;
                f32_off = (NSUInteger)(plan.pay_off + (size_t)plan.nd_view.hdr.sc2d_offset);
            } else {
                f32_buf = [g_metal_sci.dev newBufferWithLength:plan.f32_bytes options:MTLResourceStorageModePrivate];
                if (!f32_buf) return -1;
                if (plan.is_tucker) {
                    emap_buf = [g_metal_sci.dev newBufferWithLength:plan.emap_bytes options:MTLResourceStorageModePrivate];
                    if (!emap_buf) return -1;
                }
            }
        }

        id<MTLCommandBuffer> cmd = [g_metal_sci.queue commandBuffer];
        if (!cmd) return -1;
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        if (!enc) return -1;

        if (!plan.is_raw) {
            if (plan.is_tucker) {
                if (!plan.nd_raw_bypass) {
                    encode_metal_nd_decode_into(enc, blob_buf, (NSUInteger)plan.pay_off, emap_buf, f32_buf, &plan.nd_view);
                }
            } else {
                encode_metal_sci2d_decode_into(enc, blob_buf, (NSUInteger)plan.pay_off, f32_buf, &plan.b2d_view);
            }
        }

        MetalSzr6UnpackParams up;
        scar_zarr3_nd_build_unpack_params(&plan.hdr, plan.pay_off, plan.patch_off, dst_big_endian, &up);
        NSUInteger ug = (NSUInteger)scar_core_ceil_div_256_u64((uint64_t)up.numel);
        id<MTLBuffer> ubufs[3] = { blob_buf, f32_buf, out_buf };
        const NSUInteger uoffs[3] = { 0u, f32_off, 0u };
        encode_metal_sci_stage(
            enc, g_metal_sci.pso_szr6_unpack, ubufs, uoffs, 3u, &up, sizeof(up),
            MTLSizeMake(ug, 1, 1), SCAR_GPU_1D_BLOCK_256
        );

        if (!plan.is_raw && up.num_patches > 0u) {
            NSUInteger pg = (NSUInteger)scar_core_ceil_div_256_u64((uint64_t)up.num_patches);
            id<MTLBuffer> pbufs[2] = { blob_buf, out_buf };
            encode_metal_sci_stage(
                enc, g_metal_sci.pso_szr6_patches, pbufs, NULL, 2u, &up, sizeof(up),
                MTLSizeMake(pg, 1, 1), SCAR_GPU_1D_BLOCK_256
            );
        }

        if (commit_metal_sci_cmd(cmd, enc, dst_buf, out_buf, out_bytes, out_zc) != 0) return -1;
    }
    return 0;
}
