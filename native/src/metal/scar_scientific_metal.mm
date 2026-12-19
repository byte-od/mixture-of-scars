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

using MetalSci2DGatherParams  = ScarGpuSci2DGatherParams;
using MetalSci2DQuantParams   = ScarGpuSci2DQuantParams;
using MetalObliqueProjParams  = ScarGpuObliqueProjParams;
using MetalNdSynthParams      = ScarGpuNdSynthParams;
using MetalNdProjParams       = ScarGpuNdProjParams;
using MetalSzr6UnpackParams   = ScarGpuSzr6UnpackParams;
using MetalSci2DEncPrepParams = ScarGpuSci2DEncPrepParams;
using MetalSci2DEncRecParams  = ScarGpuSci2DEncRecParams;
using MetalNdGramParams       = ScarGpuNdGramParams;

static const char* const kSciMetalKernelNames[] = {
    "scar_metal_sci2d_gather_kernel",
    "scar_metal_sci2d_decode_kernel",
    "scar_metal_sci2d_quantize_blocks_kernel",
    "scar_metal_sci2d_quantize_blocks_e8_kernel",
    "scar_metal_oblique_proj_apply_kernel",
    "scar_metal_oblique_proj_apply_tiled32_r16_kernel",
    "scar_metal_oblique_proj_apply_tiled32_kernel",
    "scar_metal_nd_synth_3d_kernel",
    "scar_metal_nd_apply_spikes3d_kernel",
    "scar_metal_nd_project_3d_kernel",
    "scar_metal_szr6_v2_unpack_kernel",
    "scar_metal_szr6_v2_apply_patches_kernel",
    "scar_metal_sci2d_enc_classify_infill_amax_kernel",
    "scar_metal_sci2d_enc_ruiz_pass1_kernel",
    "scar_metal_sci2d_enc_ruiz_pass2_amax_kernel",
    "scar_metal_sci2d_enc_ruiz_pass2_finalize_kernel",
    "scar_metal_sci2d_enc_ruiz_apply_pad64_kernel",
    "scar_metal_sci2d_enc_center_blk64_kernel",
    "scar_metal_sci2d_enc_rec_bits_kernel",
    "scar_metal_nd_gram_kernel"
};
static constexpr size_t kSciMetalKernelCount = sizeof(kSciMetalKernelNames) / sizeof(kSciMetalKernelNames[0]);
static constexpr size_t kMetalSciGridStrideCap = 512u;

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
    id<MTLComputePipelineState> pso_quant_e8;
    id<MTLComputePipelineState> pso_oblique_proj;
    id<MTLComputePipelineState> pso_oblique_proj_tiled32_r16;
    id<MTLComputePipelineState> pso_oblique_proj_tiled32;
    id<MTLComputePipelineState> pso_nd_synth_3d;
    id<MTLComputePipelineState> pso_nd_spikes_3d;
    id<MTLComputePipelineState> pso_nd_proj_3d;
    id<MTLComputePipelineState> pso_szr6_unpack;
    id<MTLComputePipelineState> pso_szr6_patches;
    id<MTLComputePipelineState> pso_enc_classify;
    id<MTLComputePipelineState> pso_enc_ruiz_p1;
    id<MTLComputePipelineState> pso_enc_ruiz_p2;
    id<MTLComputePipelineState> pso_enc_ruiz_p2_fin;
    id<MTLComputePipelineState> pso_enc_ruiz_apply;
    id<MTLComputePipelineState> pso_enc_center_blk64;
    id<MTLComputePipelineState> pso_enc_rec_bits;
    id<MTLComputePipelineState> pso_nd_gram;
    id<MTLBuffer>               buf_e8_lut;
    id<MTLBuffer>               buf_d4_lut;
    id<MTLBuffer>               buf_signs64;
    id<MTLBuffer>               buf_dummy64;
    int                         ready;
};

static MetalSciContext g_metal_sci = {
    nil, nil, nil, nil, nil, nil, nil, nil, nil, nil, nil, nil, nil, nil, nil, nil, nil, nil, nil, nil, nil, nil, nil, nil, nil, nil, 0
};

static inline NSUInteger metal_sci_grid1d_cap(size_t n) {
    return (n < kMetalSciGridStrideCap) ? (NSUInteger)n : (NSUInteger)kMetalSciGridStrideCap;
}

static inline id<MTLComputePipelineState> metal_sci_quant_pso(uint32_t codec_mode) {
    return (codec_mode == SCAR_SCI2D_CODEC_GOSSET_E8) ? g_metal_sci.pso_quant_e8 : g_metal_sci.pso_quant;
}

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
            g_metal_sci.pso_quant_e8                 = psos[3];
            g_metal_sci.pso_oblique_proj             = psos[4];
            g_metal_sci.pso_oblique_proj_tiled32_r16 = psos[5];
            g_metal_sci.pso_oblique_proj_tiled32     = psos[6];
            g_metal_sci.pso_nd_synth_3d              = psos[7];
            g_metal_sci.pso_nd_spikes_3d             = psos[8];
            g_metal_sci.pso_nd_proj_3d               = psos[9];
            g_metal_sci.pso_szr6_unpack              = psos[10];
            g_metal_sci.pso_szr6_patches             = psos[11];
            g_metal_sci.pso_enc_classify             = psos[12];
            g_metal_sci.pso_enc_ruiz_p1              = psos[13];
            g_metal_sci.pso_enc_ruiz_p2              = psos[14];
            g_metal_sci.pso_enc_ruiz_p2_fin          = psos[15];
            g_metal_sci.pso_enc_ruiz_apply           = psos[16];
            g_metal_sci.pso_enc_center_blk64         = psos[17];
            g_metal_sci.pso_enc_rec_bits             = psos[18];
            g_metal_sci.pso_nd_gram                  = psos[19];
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
    if (scar_metal_commit_and_wait_common(cmd, -1) != 0) return -1;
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
    if (scar_sci2d_validate_gather_args(view, row_indices, col_block_indices, num_queries, out_blocks64) != 0) {
        return -1;
    }
    if (num_queries == 0u) return 0;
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
        if (dispatch_metal_sci_1d(metal_sci_quant_pso(codec_mode), bufs, 7u, &params, sizeof(params),
                                  metal_sci_grid1d_cap(num_blocks), 64u) != 0) {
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

/* ============================================================================
 * Round P5: Full End-to-End Apple Metal Zero-Copy SC2DSCAR v2 & SCARNDv1 Encode
 *           (100% Single-Command-Buffer Zero-Sync r=0 + r>0 & 3D)
 * ============================================================================ */

static int metal_sci2d_encode_r0_fast(
    void* user_ctx,
    const float* src,
    uint32_t rows,
    uint32_t cols,
    uint32_t bpr,
    uint32_t codec_mode,
    int biorthogonal,
    int preserve_exact_zeros,
    int need_rec_bits,
    int allow_block_mean,
    uint8_t* out_block_is_g0,
    uint64_t* out_block_zmask,
    uint64_t* out_block_nzero,
    uint64_t* out_block_nan,
    uint16_t* out_row_m_f16,
    int16_t* out_row_exp2,
    float* out_row_m_q,
    double* out_row_amax_raw,
    uint16_t* out_col_m_f16,
    int16_t* out_col_exp2,
    float* out_col_m_q,
    double* out_col_amax_raw,
    uint8_t* out_codes,
    float* out_scales,
    uint16_t* out_block_means_f16,
    uint8_t* out_rec_bits_bytes_opt,
    uint32_t* out_partial_z_blocks,
    uint32_t* out_neg_zero_blocks,
    uint32_t* out_nan_blocks,
    int* out_use_block_mean
) {
    (void)user_ctx;
    if (ensure_metal_sci_context() != 0) return -1;

    const size_t numel       = (size_t)rows * (size_t)cols;
    const size_t num_blocks  = (size_t)rows * (size_t)bpr;
    if (num_blocks == 0u || num_blocks > SIZE_MAX / (64u * sizeof(float))) return -1;
    const size_t src_bytes   = numel * sizeof(float);
    const size_t blk64_bytes = num_blocks * 64u * sizeof(float);
    const size_t code_stride = (codec_mode == SCAR_SCI2D_CODEC_GOSSET_E8) ? 8u : 16u;
    const size_t codes_bytes = num_blocks * code_stride;
    const size_t scale_bytes = num_blocks * sizeof(float);
    const size_t bmean_bytes = num_blocks * sizeof(uint16_t);
    const size_t mask_bytes  = num_blocks * sizeof(uint64_t);
    const size_t a2_len      = (size_t)((rows > cols) ? rows : cols);

    @autoreleasepool {
        size_t max_buf_len = (size_t)[g_metal_sci.dev maxBufferLength];
        if (src_bytes > max_buf_len || blk64_bytes > max_buf_len ||
            codes_bytes > max_buf_len || scale_bytes > max_buf_len || mask_bytes > max_buf_len) {
            return -1;
        }
        size_t page_sz = (size_t)getpagesize();
        id<MTLBuffer> src_buf    = bind_or_stage_mtl_buffer(g_metal_sci.dev, src, src_bytes, page_sz, max_buf_len, true, true, NULL);
        id<MTLBuffer> xwork_buf  = [g_metal_sci.dev newBufferWithLength:src_bytes options:MTLResourceStorageModePrivate];
        id<MTLBuffer> blk64_buf  = [g_metal_sci.dev newBufferWithLength:blk64_bytes options:MTLResourceStorageModePrivate];
        id<MTLBuffer> g0_buf     = [g_metal_sci.dev newBufferWithLength:num_blocks options:MTLResourceStorageModeShared];
        id<MTLBuffer> zm_buf     = [g_metal_sci.dev newBufferWithLength:mask_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> nzm_buf    = [g_metal_sci.dev newBufferWithLength:mask_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> nm_buf     = [g_metal_sci.dev newBufferWithLength:mask_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> ramax_buf  = [g_metal_sci.dev newBufferWithLength:(size_t)rows * sizeof(uint32_t) options:MTLResourceStorageModeShared];
        id<MTLBuffer> camax_buf  = [g_metal_sci.dev newBufferWithLength:(size_t)cols * sizeof(uint32_t) options:MTLResourceStorageModeShared];
        id<MTLBuffer> meta_buf   = [g_metal_sci.dev newBufferWithLength:8u * sizeof(uint32_t) options:MTLResourceStorageModeShared];
        id<MTLBuffer> rm_f16_buf = [g_metal_sci.dev newBufferWithLength:(size_t)rows * sizeof(uint16_t) options:MTLResourceStorageModeShared];
        id<MTLBuffer> re_buf     = [g_metal_sci.dev newBufferWithLength:(size_t)rows * sizeof(int16_t) options:MTLResourceStorageModeShared];
        id<MTLBuffer> rmq_buf    = [g_metal_sci.dev newBufferWithLength:(size_t)rows * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> cm_f16_buf = [g_metal_sci.dev newBufferWithLength:(size_t)cols * sizeof(uint16_t) options:MTLResourceStorageModeShared];
        id<MTLBuffer> ce_buf     = [g_metal_sci.dev newBufferWithLength:(size_t)cols * sizeof(int16_t) options:MTLResourceStorageModeShared];
        id<MTLBuffer> cmq_buf    = [g_metal_sci.dev newBufferWithLength:(size_t)cols * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> a2_enc_buf = [g_metal_sci.dev newBufferWithLength:a2_len * sizeof(uint32_t) options:MTLResourceStorageModeShared];
        id<MTLBuffer> codes_buf  = [g_metal_sci.dev newBufferWithLength:codes_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> scales_buf = [g_metal_sci.dev newBufferWithLength:scale_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> bmean_buf  = [g_metal_sci.dev newBufferWithLength:bmean_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> rec_u_buf  = need_rec_bits
            ? [g_metal_sci.dev newBufferWithLength:src_bytes options:MTLResourceStorageModeShared]
            : g_metal_sci.buf_dummy64;
        if (!src_buf || !xwork_buf || !blk64_buf || !g0_buf || !zm_buf || !nzm_buf || !nm_buf ||
            !ramax_buf || !camax_buf || !meta_buf || !rm_f16_buf || !re_buf || !rmq_buf ||
            !cm_f16_buf || !ce_buf || !cmq_buf || !a2_enc_buf || !codes_buf || !scales_buf || !bmean_buf || !rec_u_buf) {
            return -1;
        }
        memset([ramax_buf contents],  0, (size_t)rows * sizeof(uint32_t));
        memset([camax_buf contents],  0, (size_t)cols * sizeof(uint32_t));
        memset([meta_buf contents],   0, 8u * sizeof(uint32_t));
        memset([a2_enc_buf contents], 0, a2_len * sizeof(uint32_t));
        memset([bmean_buf contents],  0, bmean_bytes);

        MetalSci2DEncPrepParams pp;
        scar_sci2d_build_enc_prep_params(rows, cols, bpr, preserve_exact_zeros, (uint32_t)num_blocks, 0u, allow_block_mean, &pp);
        const NSUInteger blk_grid  = metal_sci_grid1d_cap(num_blocks);
        const NSUInteger elem_grid = metal_sci_grid1d_cap((size_t)scar_core_ceil_div_256_u64((uint64_t)numel));

        /* 100% Zero-Sync Single Command Buffer: Classify -> Ruiz P1/P2/Fin -> Apply -> Center -> Quant -> RecBits */
        id<MTLCommandBuffer> cmd = [g_metal_sci.queue commandBuffer];
        if (!cmd) return -1;
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        if (!enc) return -1;

        id<MTLBuffer> cbufs[9] = {
            src_buf, xwork_buf, g0_buf, zm_buf, nzm_buf, nm_buf, ramax_buf, camax_buf, meta_buf
        };
        encode_metal_sci_stage(enc, g_metal_sci.pso_enc_classify, cbufs, NULL, 9u, &pp, sizeof(pp), MTLSizeMake(blk_grid, 1, 1), 64u);

        id<MTLBuffer> p1bufs[9] = {
            ramax_buf, camax_buf, meta_buf, rm_f16_buf, re_buf, rmq_buf, cm_f16_buf, ce_buf, cmq_buf
        };
        encode_metal_sci_stage(enc, g_metal_sci.pso_enc_ruiz_p1, p1bufs, NULL, 9u, &pp, sizeof(pp), MTLSizeMake(1, 1, 1), SCAR_GPU_1D_BLOCK_256);

        id<MTLBuffer> p2bufs[9] = {
            xwork_buf, rmq_buf, re_buf, ramax_buf, cmq_buf, ce_buf, camax_buf, meta_buf, a2_enc_buf
        };
        encode_metal_sci_stage(enc, g_metal_sci.pso_enc_ruiz_p2, p2bufs, NULL, 9u, &pp, sizeof(pp), MTLSizeMake(elem_grid, 1, 1), SCAR_GPU_1D_BLOCK_256);

        id<MTLBuffer> f2bufs[8] = {
            a2_enc_buf, meta_buf, rm_f16_buf, re_buf, rmq_buf, cm_f16_buf, ce_buf, cmq_buf
        };
        encode_metal_sci_stage(enc, g_metal_sci.pso_enc_ruiz_p2_fin, f2bufs, NULL, 8u, &pp, sizeof(pp), MTLSizeMake(1, 1, 1), SCAR_GPU_1D_BLOCK_256);

        id<MTLBuffer> abufs[13] = {
            xwork_buf, g0_buf, zm_buf, nm_buf, rmq_buf, re_buf, ramax_buf, cmq_buf, ce_buf, camax_buf,
            blk64_buf, bmean_buf, meta_buf
        };
        encode_metal_sci_stage(enc, g_metal_sci.pso_enc_ruiz_apply, abufs, NULL, 13u, &pp, sizeof(pp), MTLSizeMake(blk_grid, 1, 1), 64u);

        id<MTLBuffer> ctbufs[6] = {
            g0_buf, zm_buf, nm_buf, blk64_buf, bmean_buf, meta_buf
        };
        encode_metal_sci_stage(enc, g_metal_sci.pso_enc_center_blk64, ctbufs, NULL, 6u, &pp, sizeof(pp), MTLSizeMake(blk_grid, 1, 1), 64u);

        MetalSci2DQuantParams qp;
        /* emit_g0_mask = 0: never stamp -1.0f on constant non-G0 blocks whose AC residual is 0! */
        scar_sci2d_build_quant_params((uint32_t)num_blocks, codec_mode, biorthogonal, 1, 0, 0, 1, &qp);
        id<MTLBuffer> qbufs[7] = {
            blk64_buf, g_metal_sci.buf_e8_lut, g_metal_sci.buf_d4_lut, g_metal_sci.buf_signs64,
            codes_buf, scales_buf, g_metal_sci.buf_dummy64
        };
        encode_metal_sci_stage(enc, metal_sci_quant_pso(codec_mode), qbufs, NULL, 7u, &qp, sizeof(qp), MTLSizeMake(blk_grid, 1, 1), 64u);

        if (need_rec_bits) {
            MetalSci2DEncRecParams rp;
            scar_sci2d_build_enc_rec_params(rows, cols, bpr, 0u, (uint32_t)num_blocks, codec_mode, &rp);
            id<MTLBuffer> rbufs[16] = {
                codes_buf, scales_buf, bmean_buf, meta_buf,
                g_metal_sci.buf_e8_lut, g_metal_sci.buf_d4_lut, g_metal_sci.buf_signs64,
                g0_buf, zm_buf, nzm_buf, nm_buf,
                rm_f16_buf, re_buf, cm_f16_buf, ce_buf, rec_u_buf
            };
            encode_metal_sci_stage(enc, g_metal_sci.pso_enc_rec_bits, rbufs, NULL, 16u, &rp, sizeof(rp), MTLSizeMake(blk_grid, 1, 1), 64u);
        }

        if (commit_metal_sci_cmd(cmd, enc, NULL, nil, 0u, true) != 0) return -1;

        const uint32_t* h_meta  = (const uint32_t*)[meta_buf contents];
        const uint32_t* h_ramax = (const uint32_t*)[ramax_buf contents];
        const uint32_t* h_camax = (const uint32_t*)[camax_buf contents];
        *out_partial_z_blocks = h_meta[0];
        *out_neg_zero_blocks  = h_meta[1];
        *out_nan_blocks       = h_meta[2];
        *out_use_block_mean   = (h_meta[7] != 0u) ? 1 : 0;
        for (uint32_t r = 0u; r < rows; ++r) out_row_amax_raw[r] = scar_f32_abs_bits_to_f64(h_ramax[r] & 0x7FFFFFFFu);
        for (uint32_t c = 0u; c < cols; ++c) out_col_amax_raw[c] = scar_f32_abs_bits_to_f64(h_camax[c] & 0x7FFFFFFFu);

        memcpy(out_block_is_g0,     [g0_buf contents],     num_blocks);
        memcpy(out_block_zmask,     [zm_buf contents],     mask_bytes);
        memcpy(out_block_nzero,     [nzm_buf contents],    mask_bytes);
        memcpy(out_block_nan,       [nm_buf contents],     mask_bytes);
        memcpy(out_row_m_f16,       [rm_f16_buf contents], (size_t)rows * sizeof(uint16_t));
        memcpy(out_row_exp2,        [re_buf contents],     (size_t)rows * sizeof(int16_t));
        memcpy(out_row_m_q,         [rmq_buf contents],    (size_t)rows * sizeof(float));
        memcpy(out_col_m_f16,       [cm_f16_buf contents], (size_t)cols * sizeof(uint16_t));
        memcpy(out_col_exp2,        [ce_buf contents],     (size_t)cols * sizeof(int16_t));
        memcpy(out_col_m_q,         [cmq_buf contents],    (size_t)cols * sizeof(float));
        memcpy(out_codes,           [codes_buf contents],  codes_bytes);
        memcpy(out_scales,          [scales_buf contents], scale_bytes);
        memcpy(out_block_means_f16, [bmean_buf contents],  bmean_bytes);
        for (size_t b = 0u; b < num_blocks; ++b) {
            if (out_block_is_g0[b] != 0u) {
                out_scales[b] = SCAR_SCI2D_G0_SCALE_SENTINEL;
                out_block_means_f16[b] = 0u;
                memset(out_codes + b * code_stride, 0, code_stride);
            }
        }
        if (need_rec_bits && out_rec_bits_bytes_opt != NULL) {
            memcpy(out_rec_bits_bytes_opt, [rec_u_buf contents], src_bytes);
        }
    }
    return 0;
}

static int metal_sci2d_quantize_padded_2d(
    void* user_ctx,
    const float* x_res_eq,
    uint32_t rows,
    uint32_t cols,
    uint32_t bpr,
    uint32_t codec_mode,
    int biorthogonal,
    const float (*d4_lut_opt)[4],
    const uint8_t* block_is_g0,
    const uint64_t* block_zmask,
    const uint64_t* block_nan,
    int use_block_mean,
    uint8_t* out_codes,
    float* out_scales,
    uint16_t* out_block_means_f16_opt,
    float* out_rec_res_eq
) {
    (void)user_ctx;
    const size_t num_blocks = (size_t)rows * (size_t)bpr;
    if (num_blocks == 0u || num_blocks > SIZE_MAX / (64u * sizeof(float))) return -1;
    const size_t blk64_numel = num_blocks * 64u;

    float* pad_in  = (float*)malloc(blk64_numel * sizeof(float));
    float* pad_rec = (float*)malloc(blk64_numel * sizeof(float));
    if (!pad_in || !pad_rec) {
        free(pad_in);
        free(pad_rec);
        return -1;
    }
    scar_sci2d_pack_padded64_from_2d(
        x_res_eq, block_is_g0, block_zmask, block_nan, rows, cols, bpr,
        use_block_mean, out_block_means_f16_opt, pad_in
    );
    int rc = scar_metal_sci2d_quantize_blocks_zerocopy(
        pad_in, num_blocks, codec_mode, biorthogonal, 1, 0,
        d4_lut_opt, scar_sci_get_default_signs64(), out_codes, out_scales, pad_rec
    );
    if (rc == 0) {
        scar_sci2d_unpack_padded64_to_2d(
            pad_rec, block_is_g0, rows, cols, bpr, codec_mode, out_codes, out_scales, out_rec_res_eq
        );
    }
    free(pad_in);
    free(pad_rec);
    return rc;
}

extern "C" size_t scar_metal_sci2d_encode_zerocopy(
    const float* src,
    uint32_t rows,
    uint32_t cols,
    const ScarSci2DConfig* cfg,
    uint8_t* dst,
    size_t dst_cap
) {
    if (ensure_metal_sci_context() != 0) return 0u;
    ScarSci2DEncBackendOps ops;
    ops.user_ctx           = NULL;
    ops.encode_r0_fast     = metal_sci2d_encode_r0_fast;
    ops.quantize_padded_2d = metal_sci2d_quantize_padded_2d;
    return scar_sci2d_encode_with_backend(src, rows, cols, cfg, NULL, dst, dst_cap, &ops);
}

static int metal_nd_gram_3d_hook(
    void* user_ctx,
    const float* work_3d,
    const uint64_t* zfiber_opt,
    uint32_t d0,
    uint32_t m_spatial,
    uint32_t step_m,
    float gs1,
    float gs2,
    double* out_gram_d0xd0
) {
    (void)user_ctx;
    if (ensure_metal_sci_context() != 0) return -1;
    if (d0 == 0u || m_spatial == 0u || work_3d == NULL || out_gram_d0xd0 == NULL) return -1;

    size_t work_bytes = (size_t)d0 * (size_t)m_spatial * sizeof(float);
    size_t gram_bytes = (size_t)d0 * (size_t)d0 * 4u * sizeof(float);
    size_t zf_bytes   = (((size_t)m_spatial + 63u) >> 6) * sizeof(uint64_t);

    @autoreleasepool {
        size_t max_buf_len = (size_t)[g_metal_sci.dev maxBufferLength];
        if (work_bytes > max_buf_len || gram_bytes > max_buf_len || (zfiber_opt != NULL && zf_bytes > max_buf_len)) {
            return -1;
        }
        size_t page_sz = (size_t)getpagesize();
        id<MTLBuffer> w_buf  = bind_or_stage_mtl_buffer(g_metal_sci.dev, work_3d, work_bytes, page_sz, max_buf_len, true, true, NULL);
        id<MTLBuffer> zf_buf = (zfiber_opt != NULL)
            ? bind_or_stage_mtl_buffer(g_metal_sci.dev, zfiber_opt, zf_bytes, page_sz, max_buf_len, true, true, NULL)
            : g_metal_sci.buf_dummy64;
        id<MTLBuffer> g_buf  = [g_metal_sci.dev newBufferWithLength:gram_bytes options:MTLResourceStorageModeShared];
        if (!w_buf || !zf_buf || !g_buf) return -1;

        MetalNdGramParams gp;
        scar_nd_build_gram_params(d0, m_spatial, step_m, (zfiber_opt != NULL) ? 1 : 0, gs1, gs2, &gp);

        id<MTLBuffer> bufs[3] = { w_buf, zf_buf, g_buf };
        if (dispatch_metal_sci_grid(
                g_metal_sci.pso_nd_gram, bufs, 3u, &gp, sizeof(gp),
                MTLSizeMake((NSUInteger)d0, (NSUInteger)d0, 1), SCAR_GPU_1D_BLOCK_256) != 0) {
            return -1;
        }
        const float* gd = (const float*)[g_buf contents];
        for (size_t idx = 0u; idx < (size_t)d0 * (size_t)d0; ++idx) {
            float vx = gd[idx * 4u + 0u];
            float vy = gd[idx * 4u + 1u];
            int32_t e = 0;
            memcpy(&e, &gd[idx * 4u + 2u], sizeof(int32_t));
            out_gram_d0xd0[idx] = ldexp((double)vx + (double)vy, (int)e);
        }
    }
    return 0;
}

static int metal_nd_project_3d_hook(
    void* user_ctx, const float* work_3d, const float* u_spec,
    uint32_t d0, uint32_t m_spatial, uint32_t k_spec, float* out_emap
) {
    (void)user_ctx;
    return scar_metal_nd_project_3d_zerocopy(work_3d, u_spec, d0, m_spatial, k_spec, out_emap);
}

static size_t metal_nd_encode_2d_hook(
    void* user_ctx, const float* emap, uint32_t rows, uint32_t cols,
    const void* cfg_sci2d, uint8_t* dst, size_t dst_cap
) {
    (void)user_ctx;
    return scar_metal_sci2d_encode_zerocopy(emap, rows, cols, (const ScarSci2DConfig*)cfg_sci2d, dst, dst_cap);
}

static int metal_nd_decode_2d_hook(
    void* user_ctx, const uint8_t* sc2d_blob, size_t sc2d_len, float* out_emap_rec, size_t emap_numel
) {
    (void)user_ctx;
    ScarBlockViewV6 bv;
    if (scar_block_view_v6_bind(sc2d_blob, sc2d_len, 0, &bv) != 0) return -1;
    return scar_metal_sci2d_decode_zerocopy(&bv, out_emap_rec, emap_numel);
}

extern "C" size_t scar_metal_nd_encode_zerocopy(
    const float* src,
    const uint64_t* shape,
    uint32_t ndim,
    const ScarNDConfig* cfg,
    uint8_t* dst,
    size_t dst_cap
) {
    if (ensure_metal_sci_context() != 0) return 0u;
    ScarNdEncBackendOps ops;
    ops.user_ctx   = NULL;
    ops.gram_3d    = metal_nd_gram_3d_hook;
    ops.project_3d = metal_nd_project_3d_hook;
    ops.encode_2d  = metal_nd_encode_2d_hook;
    ops.decode_2d  = metal_nd_decode_2d_hook;
    return scar_nd_encode_with_backend(src, shape, ndim, cfg, NULL, dst, dst_cap, &ops);
}
