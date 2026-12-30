/*
 * native/src/metal/scar_qw4_metal.mm
 *
 * Route 1 PoC (Qwen4-35B-SCache, Paper 2b) Sovereign Apple Metal Zero-Copy Engine:
 *   - Multi-window Zero-Copy mmap <= min(maxBufferLength/2, 2 GiB) via ScarMetalZeroCopyFile
 *   - 100% Zero-Sync: single MTLCommandBuffer & single MTLComputeCommandEncoder per token
 *   - GPU-only MoE Top-K (K <= 8, Tsallis-1.5 sparse routing) via pre-indexed ScarGpuMoeExpertSlot[]
 *   - Exact Orthogonal-Adjoint Extended SC2DSCAR v2 Block-GEMV (E8 / E8-MS / D4 / INT4-B64,
 *     FWHT-64/512/1024, COL_SPIKE_FP16, 2-bit & INT4_SCAR)
 *   - Strictly O(1) persistent GPU state (DeltaNet + Transplanted SCache MH + .uscar v2)
 *   - CPU O(1) SCARENG1 lookup (posix_madvise RANDOM) -> 8 KiB shared upload before command buffer
 *   - .uscar v2 opened via single-fd MAP_SHARED mmap + bytesNoCopy for coherent < 1 ms GDPR 0x00 wipe
 *   - 100% Post-Transformer Readout: Tsallis-1.5 + 0xFFFFFFFFu vacuum + Noble-8 QMC
 *   - Law-10 ARC teardown: release all cached MTLBuffer refs BEFORE zc.release_all() / munmap.
 */

#include "scar_qw4_metal_priv.h"
#include <dispatch/dispatch.h>
#include <fcntl.h>
#include <math.h>
#include <stdlib.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <new>

static void scar_qw4_metal_anchor_symbol(void) {}

static constexpr uint32_t kQw4PrefillSuperBatchMax          = 8192u;
static constexpr uint64_t kQw4CompactMacRwssMaxBytes        = 12ULL << 30;
static constexpr uint64_t kQw4FullZcCompactWiredThreshBytes = 15ULL << 29; /* 7.5 GiB wired -> compact Full-ZC */
static constexpr uint64_t kQw4PrefillHStateCapBytes         = 256ULL << 20;
static constexpr uint64_t kQw4PrefillHStateFloorBytes       = 64ULL << 20;
static constexpr uint64_t kQw4PrefillEngramCapBytes         = 64ULL << 20;
static constexpr uint64_t kQw4MoeScratchCapBytes            = 1024ULL << 20;
static constexpr uint32_t kQw4MoeGroupTiers[]               = {
    (uint32_t)SCAR_QW4_MOE_GROUP_MAX_BATCH, 1024u, 512u
};
static_assert(SCAR_QW4_MOE_GROUP_MAX_BATCH >= 1024u &&
              (SCAR_QW4_MOE_GROUP_MAX_BATCH % SCAR_QW4_PREFILL_MAX_BATCH) == 0u,
              "SCAR_QW4_MOE_GROUP_MAX_BATCH must be a multiple of PREFILL_MAX_BATCH >= 1024");

static int qw4_bind_mtl_mat(
    const ScarMetalZeroCopyFile* zc,
    size_t file_off,
    size_t blen,
    uint32_t desc_rows,
    uint32_t desc_cols,
    uint32_t exp_rows,
    uint32_t exp_cols,
    int verify_crc,
    Qw4MtlMatSlot* out_slot
) {
    if (zc == nullptr || zc->mmap_ptr == nullptr || out_slot == nullptr) return -1;
    if (out_slot->present) return -1; /* duplicate descriptor */
    if (desc_rows == 0u || desc_cols == 0u) return -1;
    const uint8_t* ptr = static_cast<const uint8_t*>(zc->mmap_ptr) + file_off;
    ScarBlockViewV6 bv;
    if (scar_block_view_v6_bind(ptr, blen, verify_crc, &bv) != 0) return -1;
    if (bv.rows != desc_rows || bv.cols != desc_cols) return -1;
    if ((exp_rows != 0u && bv.rows != exp_rows) || (exp_cols != 0u && bv.cols != exp_cols)) return -1;
    ScarGpuBlockGemvParams gp;
    if (scar_qw4_build_block_gemv_params(&bv, &gp) != 0) return -1;
    id<MTLBuffer> mb = nil;
    NSUInteger roff = 0u;
    if (scar_metal_zc_resolve(zc, file_off, blen, &mb, &roff) != 0) return -1;
    out_slot->present    = true;
    out_slot->is_raw_f16 = false;
    out_slot->buf        = mb;
    out_slot->rel_off    = roff;
    out_slot->gp         = gp;
    out_slot->rows       = bv.rows;
    out_slot->cols       = bv.cols;
    return 0;
}

static int qw4_bind_mtl_raw(
    const ScarMetalZeroCopyFile* zc,
    size_t file_off,
    size_t blen,
    uint32_t rows,
    uint32_t cols,
    size_t elem_sz,
    Qw4MtlRawSlot* out_slot
) {
    if (zc == nullptr || zc->mmap_ptr == nullptr || out_slot == nullptr) return -1;
    if (out_slot->present) return -1; /* duplicate descriptor */
    const uint32_t raw_kind = (elem_sz == sizeof(float)) ? (uint32_t)SCAR_QW4_TKIND_RAW_FP32
                            : ((elem_sz == 2u) ? (uint32_t)SCAR_QW4_TKIND_RAW_FP16 : (uint32_t)SCAR_QW4_TKIND_RAW_I64);
    const uint8_t* ptr = static_cast<const uint8_t*>(zc->mmap_ptr) + file_off;
    if (scar_qw4_validate_raw_tensor_bytes(ptr, blen, rows, cols, raw_kind) != 0) {
        return -1;
    }
    id<MTLBuffer> mb = nil;
    NSUInteger roff = 0u;
    if (scar_metal_zc_resolve(zc, file_off, blen, &mb, &roff) != 0) return -1;
    out_slot->present = true;
    out_slot->buf     = mb;
    out_slot->rel_off = roff;
    out_slot->rows    = rows;
    out_slot->cols    = cols;
    return 0;
}

/* Single-source dual SC2D_BLOB | RAW_FP16 Metal matrix slot binder (RAW_FP16 restricted strictly to scar_qw4_sub_allows_raw_f16_mat). */
static int qw4_bind_mtl_mat_or_raw_f16(
    const ScarMetalZeroCopyFile* zc,
    const ScarQw4TensorDescV1& td,
    uint32_t exp_rows,
    uint32_t exp_cols,
    int verify_crc,
    Qw4MtlMatSlot* out_slot
) {
    if (zc == nullptr || out_slot == nullptr || out_slot->present) return -1;
    if (td.rows == 0u || td.cols == 0u) return -1;
    if ((exp_rows != 0u && td.rows != exp_rows) || (exp_cols != 0u && td.cols != exp_cols)) return -1;
    const size_t off  = (size_t)td.byte_offset;
    const size_t blen = (size_t)td.byte_len;
    if (td.kind == SCAR_QW4_TKIND_SC2D_BLOB) {
        return qw4_bind_mtl_mat(zc, off, blen, td.rows, td.cols, exp_rows, exp_cols, verify_crc, out_slot);
    }
    if (td.kind == SCAR_QW4_TKIND_RAW_FP16 && scar_qw4_sub_allows_raw_f16_mat(td.sub_id)) {
        Qw4MtlRawSlot tmp;
        if (qw4_bind_mtl_raw(zc, off, blen, td.rows, td.cols, 2u, &tmp) != 0) return -1;
        out_slot->present    = true;
        out_slot->is_raw_f16 = true;
        out_slot->buf        = tmp.buf;
        out_slot->rel_off    = tmp.rel_off;
        memset(&out_slot->gp, 0, sizeof(out_slot->gp));
        out_slot->rows       = tmp.rows;
        out_slot->cols       = tmp.cols;
        return 0;
    }
    return -1;
}

static void qw4_encode_raw_f16_gemv(
    ScarQw4MetalEngine* eng,
    id<MTLComputeCommandEncoder> enc,
    const Qw4MtlRawSlot& w,
    id<MTLBuffer> x_buf,
    id<MTLBuffer> y_buf,
    NSUInteger y_off,
    uint32_t mode,
    uint32_t use_alpha,
    float alpha,
    NSUInteger x_off = 0u,
    id<MTLBuffer> h_norm_opt = nil,
    NSUInteger h_norm_off = 0u
);
static void qw4_encode_raw_f16_gemm(
    ScarQw4MetalEngine* eng,
    id<MTLComputeCommandEncoder> enc,
    const Qw4MtlRawSlot& w,
    id<MTLBuffer> x_buf,
    id<MTLBuffer> y_buf,
    NSUInteger y_off,
    uint32_t batch_size,
    uint32_t y_stride,
    uint32_t mode,
    uint32_t use_alpha,
    float alpha,
    NSUInteger x_off = 0u
);

static_assert((1u << SCAR_QW4_MOE_SORT_EID_SHIFT) == SCAR_QW4_MOE_MAX_ASSIGN,
              "SCAR_QW4_MOE_SORT_EID_SHIFT must equal log2(SCAR_QW4_MOE_MAX_ASSIGN)");
static_assert(2u * SCAR_QW4_SC_PRE_BLK <= SCAR_QW4_PREFILL_MAX_BATCH,
              "d_work_d must hold both Q_rot and K_rot for chunked SCache (2 * SCAR_QW4_SC_PRE_BLK <= PREFILL_MAX_BATCH)");
static_assert(SCAR_TWISTED_E8_XROT_TOTAL_PLANES * (SCAR_MOE_MAX_TOPK + 2u) <= SCAR_QW4_PREFILL_MAX_BATCH,
              "d_x_rot (B_max * max_padded_cols) unconditionally fits Routed (5*K) + Shared (2*5) Twisted-E8 planes");
static_assert(SCAR_MOE_MAX_TOPK + 2u <= SCAR_QW4_REPAIR_IND_SLOTS,
              "d_gemv_repair_ind must hold disjoint slots for Routed + Shared concurrent waves");

static inline void qw4_enc_barrier(id<MTLComputeCommandEncoder> enc) {
    if ([enc dispatchType] == MTLDispatchTypeConcurrent) {
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
    }
}

struct Qw4GemvScratchOffs {
    NSUInteger x_col_off;
    NSUInteger x_rot_off;
    NSUInteger tile_e_off;
    NSUInteger z_off;
    NSUInteger rep_off;
};

static inline Qw4GemvScratchOffs qw4_scratch_offs_zero(void) {
    return { 0u, 0u, 0u, 0u, 0u };
}

static inline bool qw4_scratch_offs_for_slot(
    const ScarQw4MetalEngine* eng,
    uint32_t slot,
    Qw4GemvScratchOffs* out
) {
    if (out == nullptr || eng == nullptr) return false;
    if (slot == 0u) {
        *out = qw4_scratch_offs_zero();
        return true;
    }
    const size_t x_rot_slice  = (size_t)SCAR_TWISTED_E8_XROT_TOTAL_PLANES * (size_t)eng->gemv_scratch_stride * sizeof(float);
    const size_t x_col_slice  = (size_t)eng->gemv_scratch_stride * sizeof(float);
    const size_t tile_e_slice = (size_t)eng->gemv_tile_stride * sizeof(int32_t);
    const size_t z_slice      = 64u * sizeof(float);
    const size_t rep_slice    = (size_t)SCAR_QW4_REPAIR_IND_STRIDE;
    const size_t rot_off      = (size_t)slot * x_rot_slice;
    const size_t col_off      = (size_t)slot * x_col_slice;
    const size_t te_off       = (size_t)slot * tile_e_slice;
    const size_t z_off        = (size_t)slot * z_slice;
    const size_t rep_off      = (size_t)slot * rep_slice;
    if (eng->d_x_rot == nil || eng->d_tile_e == nil ||
        eng->d_x_col_m == nil || eng->d_x_col_e == nil ||
        eng->d_z_scar == nil || eng->d_z_e == nil ||
        eng->d_gemv_repair_ind == nil) {
        return false;
    }
    if (rot_off + x_rot_slice   > (size_t)[eng->d_x_rot length]   ||
        col_off + x_col_slice   > (size_t)[eng->d_x_col_m length] ||
        col_off + x_col_slice   > (size_t)[eng->d_x_col_e length] ||
        te_off  + tile_e_slice  > (size_t)[eng->d_tile_e length]  ||
        z_off   + z_slice       > (size_t)[eng->d_z_scar length]  ||
        z_off   + z_slice       > (size_t)[eng->d_z_e length]     ||
        rep_off + rep_slice     > (size_t)[eng->d_gemv_repair_ind length]) {
        return false;
    }
    out->x_col_off  = (NSUInteger)col_off;
    out->x_rot_off  = (NSUInteger)rot_off;
    out->tile_e_off = (NSUInteger)te_off;
    out->z_off      = (NSUInteger)z_off;
    out->rep_off    = (NSUInteger)rep_off;
    return true;
}

static inline bool qw4_metal_alloc_sci_luts(ScarQw4MetalEngine* eng) {
    if (eng == nullptr || eng->device == nil) return false;
    scar_ensure_global_luts();
    const MTLResourceOptions ro_shr = SCAR_METAL_RO_SHARED_OPTS;
    const MTLResourceOptions shr    = MTLResourceStorageModeShared;
    eng->d_e8_lut    = [eng->device newBufferWithBytes:scar_get_canonical_e8_lut()
                                                length:256u * 8u * sizeof(float) options:ro_shr];
    eng->d_d4_lut    = [eng->device newBufferWithBytes:scar_sci_get_default_d4_lut()
                                                length:256u * 4u * sizeof(float) options:ro_shr];
    /* Pack E8H-10b uint16 orbits (2,048 B = [0..1023]) followed by pre-decoded int8[8] (uint2) 2*E8H octads
     * ([0..1023]=10b, [1024..1279]=8b = 10,240 B) in one 12,288 B buffer (8 KiB active L1D device LUT in k_qw4_block_gemv_e8h;
     * 0 new MTLBuffers, backward-compatible on [0..2047]). */
    uint8_t e8h_packed[SCAR_E8H_PACKED_METAL_LUT_BYTES];
    scar_fill_e8h_packed_metal_lut(e8h_packed);
    eng->d_e8h10_lut = [eng->device newBufferWithBytes:e8h_packed
                                                length:sizeof(e8h_packed) options:ro_shr];
    eng->d_signs64   = [eng->device newBufferWithBytes:scar_sci_get_default_signs64()
                                                length:64u * sizeof(float) options:ro_shr];
    const size_t rep_bytes = (size_t)SCAR_QW4_REPAIR_IND_SLOTS * (size_t)SCAR_QW4_REPAIR_IND_STRIDE;
    eng->d_dummy           = [eng->device newBufferWithLength:64u options:shr];
    eng->d_gemv_repair_ind = [eng->device newBufferWithLength:rep_bytes options:shr];
    if (!eng->d_e8_lut || !eng->d_d4_lut || !eng->d_e8h10_lut || !eng->d_signs64 || !eng->d_dummy || !eng->d_gemv_repair_ind) return false;
    memset([eng->d_dummy contents], 0, 64u);
    memset([eng->d_gemv_repair_ind contents], 0, rep_bytes);
    return true;
}

static inline bool qw4_can_use_raw_f16_sgm(
    const ScarQw4MetalEngine* eng,
    const Qw4MtlRawSlot& w,
    uint32_t batch_size
) {
    return (eng != nullptr) && eng->supports_sgm && (eng->pso_raw_f16_gemm_sgm != nil) &&
           (batch_size >= SCAR_QW4_SGM_RAW_MIN_BATCH) && (w.rows >= SCAR_QW4_SGM_RAW_MIN_ROWS) && (w.cols > 0u);
}

static inline bool qw4_prep_blk64_params(
    const ScarQw4MetalEngine* eng,
    uint32_t n_tiles,
    NSUInteger* out_tg,
    uint32_t* out_grid_x
) {
    if (eng == nullptr || eng->pso_prep_tiles_blk64 == nil ||
        eng->pso_prep_tiles_blk64.threadExecutionWidth != 32u) {
        return false;
    }
    const NSUInteger tg = scar_metal_clamped_tg_simd32(eng->pso_prep_tiles_blk64, 128u);
    if (tg < 32u) return false;
    const uint32_t tiles_per_tg = (uint32_t)(tg >> 5);
    const uint32_t gx = (n_tiles + tiles_per_tg - 1u) / tiles_per_tg;
    if (out_tg != nullptr) *out_tg = tg;
    if (out_grid_x != nullptr) *out_grid_x = std::max(gx, 1u);
    return true;
}

/* Single-source prep-tiles dispatch shared across block GEMV, block GEMM, MoE slot GEMV & MoE grouped GEMM.
 * Automatically selects zero-SRAM 1-SIMDgroup/tile k_qw4_gemv_prep_tiles_blk64 for INT4_BLK64, GOSSET_E8, D4_VQ4 & E8H_12B non-FWHT-wide matrices. */
static void qw4_encode_prep_tiles_dispatch(
    ScarQw4MetalEngine* eng,
    id<MTLComputeCommandEncoder> enc,
    const ScarGpuBlockGemvParams& gp_b0,
    id<MTLBuffer> blob_buf0,
    NSUInteger blob_off0,
    id<MTLBuffer> slots_buf,
    id<MTLBuffer> topk_ids_buf,
    id<MTLBuffer> x_buf,
    NSUInteger x_off,
    const ScarGpuQw4ElemParams& ep,
    id<MTLBuffer> assign_tok_buf,
    id<MTLBuffer> moe_meta_buf,
    id<MTLBuffer> blob_buf1,
    id<MTLBuffer> blob_buf2,
    id<MTLBuffer> blob_buf3,
    uint32_t n_tiles,
    uint32_t n_slots,
    uint32_t fallback_tile_w,
    bool use_blk64,
    bool use_indirect,
    NSUInteger indirect_off,
    const Qw4GemvScratchOffs& scr = qw4_scratch_offs_zero(),
    NSUInteger topk_ids_off = 0u
) {
    NSUInteger prep_tg = 0u;
    uint32_t grid_x = n_tiles;
    const bool blk64_active = use_blk64 && qw4_prep_blk64_params(eng, n_tiles, &prep_tg, &grid_x);
    if (blk64_active) {
        [enc setComputePipelineState:eng->pso_prep_tiles_blk64];
    } else {
        prep_tg = (fallback_tile_w <= 64u)
            ? scar_metal_clamped_tg(eng->pso_prep_tiles, 64u)
            : scar_metal_clamped_tg_256(eng->pso_prep_tiles);
        [enc setComputePipelineState:eng->pso_prep_tiles];
    }
    [enc setBytes:&gp_b0 length:sizeof(gp_b0) atIndex:0];
    [enc setBuffer:blob_buf0 offset:blob_off0 atIndex:1];
    [enc setBuffer:slots_buf offset:0 atIndex:2];
    [enc setBuffer:topk_ids_buf offset:topk_ids_off atIndex:3];
    [enc setBuffer:x_buf offset:x_off atIndex:4];
    [enc setBuffer:eng->d_signs64 offset:0 atIndex:5];
    [enc setBuffer:eng->d_x_col_m offset:scr.x_col_off atIndex:6];
    [enc setBuffer:eng->d_x_col_e offset:scr.x_col_off atIndex:7];
    [enc setBuffer:eng->d_x_rot offset:scr.x_rot_off atIndex:8];
    [enc setBuffer:eng->d_tile_e offset:scr.tile_e_off atIndex:9];
    [enc setBytes:&ep length:sizeof(ep) atIndex:10];
    [enc setBuffer:assign_tok_buf offset:0 atIndex:11];
    [enc setBuffer:moe_meta_buf offset:0 atIndex:12];
    [enc setBuffer:blob_buf1 offset:0 atIndex:14];
    [enc setBuffer:blob_buf2 offset:0 atIndex:15];
    [enc setBuffer:blob_buf3 offset:0 atIndex:16];
    [enc setBuffer:eng->d_gemv_repair_ind offset:scr.rep_off atIndex:17];
    if (use_indirect) {
        [enc dispatchThreadgroupsWithIndirectBuffer:eng->d_moe_indirect
                               indirectBufferOffset:indirect_off
                              threadsPerThreadgroup:MTLSizeMake(prep_tg, 1, 1)];
    } else {
        [enc dispatchThreadgroups:MTLSizeMake(grid_x, n_slots, 1)
            threadsPerThreadgroup:MTLSizeMake(prep_tg, 1, 1)];
    }
}

/* Wave M3 DRY: Single-source prep-scar dispatch replacing 5 duplicate 16-line call sites across GEMV, GEMM & MoE. */
static void qw4_encode_prep_scar_dispatch(
    ScarQw4MetalEngine* eng,
    id<MTLComputeCommandEncoder> enc,
    const ScarGpuBlockGemvParams& gp_b0,
    id<MTLBuffer> blob_buf0,
    NSUInteger blob_off0,
    id<MTLBuffer> slots_buf,
    id<MTLBuffer> topk_ids_buf,
    const ScarGpuQw4ElemParams& ep,
    id<MTLBuffer> moe_meta_buf,
    id<MTLBuffer> blob_buf1,
    id<MTLBuffer> blob_buf2,
    id<MTLBuffer> blob_buf3,
    uint32_t max_scar,
    uint32_t n_slots,
    bool use_indirect,
    NSUInteger indirect_off,
    const Qw4GemvScratchOffs& scr = qw4_scratch_offs_zero(),
    NSUInteger topk_ids_off = 0u
) {
    if (max_scar == 0u) return;
    const NSUInteger scar_tg = scar_metal_clamped_tg(eng->pso_prep_scar, 128u);
    [enc setComputePipelineState:eng->pso_prep_scar];
    [enc setBytes:&gp_b0 length:sizeof(gp_b0) atIndex:0];
    [enc setBuffer:blob_buf0 offset:blob_off0 atIndex:1];
    [enc setBuffer:slots_buf offset:0 atIndex:2];
    [enc setBuffer:topk_ids_buf offset:topk_ids_off atIndex:3];
    [enc setBuffer:eng->d_x_col_m offset:scr.x_col_off atIndex:4];
    [enc setBuffer:eng->d_x_col_e offset:scr.x_col_off atIndex:5];
    [enc setBuffer:eng->d_tile_e offset:scr.tile_e_off atIndex:6];
    [enc setBuffer:eng->d_z_scar offset:scr.z_off atIndex:7];
    [enc setBuffer:eng->d_z_e offset:scr.z_off atIndex:8];
    [enc setBytes:&ep length:sizeof(ep) atIndex:9];
    [enc setBuffer:moe_meta_buf offset:0 atIndex:11];
    [enc setBuffer:blob_buf1 offset:0 atIndex:14];
    [enc setBuffer:blob_buf2 offset:0 atIndex:15];
    [enc setBuffer:blob_buf3 offset:0 atIndex:16];
    if (use_indirect) {
        [enc dispatchThreadgroupsWithIndirectBuffer:eng->d_moe_indirect
                               indirectBufferOffset:indirect_off
                              threadsPerThreadgroup:MTLSizeMake(scar_tg, 1, 1)];
    } else {
        [enc dispatchThreadgroups:MTLSizeMake(max_scar, n_slots, 1)
            threadsPerThreadgroup:MTLSizeMake(scar_tg, 1, 1)];
    }
}

/* Wave M3 DRY: Single-source zero-TG indirect Law-7 exact 2^E repair encoder (used inline or deferred in concurrent waves). */
static void qw4_encode_block_gemv_repair_indirect(
    ScarQw4MetalEngine* eng,
    id<MTLComputeCommandEncoder> enc,
    const ScarGpuBlockGemvParams& gp_b0,
    id<MTLBuffer> blob_buf0,
    NSUInteger blob_off0,
    id<MTLBuffer> slots_buf,
    id<MTLBuffer> topk_ids_buf,
    id<MTLBuffer> y_buf,
    NSUInteger y_off,
    const ScarGpuQw4ElemParams& ep,
    id<MTLBuffer> blob_buf1,
    id<MTLBuffer> blob_buf2,
    id<MTLBuffer> blob_buf3,
    const Qw4GemvScratchOffs& scr = qw4_scratch_offs_zero(),
    NSUInteger topk_ids_off = 0u
) {
    [enc setBytes:&gp_b0 length:sizeof(gp_b0) atIndex:0];
    [enc setBuffer:blob_buf0 offset:blob_off0 atIndex:1];
    [enc setBuffer:slots_buf offset:0 atIndex:2];
    [enc setBuffer:topk_ids_buf offset:topk_ids_off atIndex:3];
    [enc setBuffer:eng->d_x_col_m offset:scr.x_col_off atIndex:4];
    [enc setBuffer:eng->d_x_col_e offset:scr.x_col_off atIndex:5];
    [enc setBuffer:eng->d_x_rot offset:scr.x_rot_off atIndex:6];
    [enc setBuffer:eng->d_tile_e offset:scr.tile_e_off atIndex:7];
    [enc setBuffer:eng->d_z_scar offset:scr.z_off atIndex:8];
    [enc setBuffer:eng->d_z_e offset:scr.z_off atIndex:9];
    [enc setBuffer:eng->d_e8_lut offset:0 atIndex:10];
    [enc setBuffer:eng->d_d4_lut offset:0 atIndex:11];
    [enc setBuffer:y_buf offset:y_off atIndex:12];
    [enc setBytes:&ep length:sizeof(ep) atIndex:13];
    [enc setBuffer:blob_buf1 offset:0 atIndex:14];
    [enc setBuffer:blob_buf2 offset:0 atIndex:15];
    [enc setBuffer:blob_buf3 offset:0 atIndex:16];
    [enc setBuffer:eng->d_e8h10_lut offset:0 atIndex:19];
    [enc setComputePipelineState:eng->pso_block_gemv];
    [enc dispatchThreadgroupsWithIndirectBuffer:eng->d_gemv_repair_ind
                           indirectBufferOffset:scr.rep_off
                          threadsPerThreadgroup:MTLSizeMake(128u, 1, 1)];
}

/* Single-source B=1 Block-GEMV buffer binding & zero-cold-bloat fast-PSO dispatch shared by standalone & MoE slot GEMV.
 * Returns true iff a fast PSO ran and armed d_gemv_repair_ind (caller emits deferred repair iff defer_repair == true). */
static bool qw4_encode_block_gemv_dispatch(
    ScarQw4MetalEngine* eng,
    id<MTLComputeCommandEncoder> enc,
    const ScarGpuBlockGemvParams& gp_b0,
    id<MTLBuffer> blob_buf0,
    NSUInteger blob_off0,
    id<MTLBuffer> slots_buf,
    id<MTLBuffer> topk_ids_buf,
    id<MTLBuffer> y_buf,
    NSUInteger y_off,
    const ScarGpuQw4ElemParams& ep,
    id<MTLBuffer> blob_buf1,
    id<MTLBuffer> blob_buf2,
    id<MTLBuffer> blob_buf3,
    uint32_t out_rows,
    uint32_t n_slots,
    uint8_t fast_mask,
    const Qw4GemvScratchOffs& scr = qw4_scratch_offs_zero(),
    bool defer_repair = false,
    NSUInteger topk_ids_off = 0u
) {
    const uint32_t row_tgs_hw16 = scar_core_qw4_row_tgs_u32(
        out_rows, scar_core_qw4_block_gemv_hw16_rows_per_tg(out_rows, n_slots));
    const uint32_t row_tgs_sg32 = scar_core_qw4_row_tgs_u32(
        out_rows, scar_core_qw4_block_gemv_rows_per_tg(out_rows, n_slots));

    const bool use_i4_wide = (ep.mode == 0u) && (n_slots == 1u) &&
        (fast_mask == SCAR_QW4_FAST_GEMV_I4) &&
        (scar_core_qw4_use_i4_wide_gemv(out_rows, gp_b0.blocks_per_row, gp_b0.codec_mode, gp_b0.subflags2d,
                                        gp_b0.scar_rank, gp_b0.num_col_spikes) != 0) &&
        (eng->pso_block_gemv_i4_wide != nil);
    const bool use_i4s_b4 = !use_i4_wide && (ep.mode == 0u) && (n_slots == 1u) &&
        (fast_mask == SCAR_QW4_FAST_GEMV_I4_SCAR || fast_mask == SCAR_QW4_FAST_GEMV_I4) &&
        (gp_b0.blocks_per_row >= 1u) &&
        (eng->pso_block_gemv_i4_scar_b4 != nil);

    [enc setBytes:&gp_b0 length:sizeof(gp_b0) atIndex:0];
    [enc setBuffer:blob_buf0 offset:blob_off0 atIndex:1];
    [enc setBuffer:eng->d_x_rot offset:scr.x_rot_off atIndex:6];
    [enc setBuffer:eng->d_tile_e offset:scr.tile_e_off atIndex:7];
    [enc setBuffer:y_buf offset:y_off atIndex:12];
    [enc setBytes:&ep length:sizeof(ep) atIndex:13];
    [enc setBuffer:eng->d_gemv_repair_ind offset:scr.rep_off atIndex:17];

    if (use_i4_wide) {
        const uint32_t row_tgs_wide = scar_core_qw4_row_tgs_u32(out_rows, SCAR_QW4_GEMV_I4_WIDE_ROWS_PER_TG);
        [enc setComputePipelineState:eng->pso_block_gemv_i4_wide];
        [enc dispatchThreadgroups:MTLSizeMake(row_tgs_wide, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(128u, 1, 1)];
        if (!defer_repair) {
            qw4_enc_barrier(enc);
            qw4_encode_block_gemv_repair_indirect(
                eng, enc, gp_b0, blob_buf0, blob_off0, slots_buf, topk_ids_buf,
                y_buf, y_off, ep, blob_buf1, blob_buf2, blob_buf3, scr, topk_ids_off);
        }
        return true;
    }

    if (use_i4s_b4) {
        [enc setBuffer:eng->d_x_col_m offset:scr.x_col_off atIndex:4];
        [enc setBuffer:eng->d_x_col_e offset:scr.x_col_off atIndex:5];
        [enc setBuffer:eng->d_z_scar offset:scr.z_off atIndex:8];
        [enc setBuffer:eng->d_z_e offset:scr.z_off atIndex:9];
        [enc setComputePipelineState:eng->pso_block_gemv_i4_scar_b4];
        [enc dispatchThreadgroups:MTLSizeMake(row_tgs_hw16, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(128u, 1, 1)];
        if (!defer_repair) {
            qw4_enc_barrier(enc);
            qw4_encode_block_gemv_repair_indirect(
                eng, enc, gp_b0, blob_buf0, blob_off0, slots_buf, topk_ids_buf,
                y_buf, y_off, ep, blob_buf1, blob_buf2, blob_buf3, scr, topk_ids_off);
        }
        return true;
    }

    [enc setBuffer:slots_buf offset:0 atIndex:2];
    [enc setBuffer:topk_ids_buf offset:topk_ids_off atIndex:3];
    [enc setBuffer:blob_buf1 offset:0 atIndex:14];
    [enc setBuffer:blob_buf2 offset:0 atIndex:15];
    [enc setBuffer:blob_buf3 offset:0 atIndex:16];

    if (qw4_fast_gemv_mask_eligible(fast_mask)) {
        const bool need_i4  = (fast_mask & SCAR_QW4_FAST_GEMV_I4) != 0u;
        const bool need_i4s = (fast_mask & SCAR_QW4_FAST_GEMV_I4_SCAR) != 0u;
        const bool need_e8h = (fast_mask & SCAR_QW4_FAST_GEMV_E8H) != 0u;
        const bool need_jr4 = (fast_mask & SCAR_QW4_FAST_GEMV_JRACE4) != 0u;
        const bool psos_ok = (!need_i4 || eng->pso_block_gemv_i4 != nil) &&
                             (!need_i4s || eng->pso_block_gemv_i4_scar != nil) &&
                             (!need_e8h || eng->pso_block_gemv_e8h != nil) &&
                             (!need_jr4 || eng->pso_block_gemv_jrace4 != nil);
        if (psos_ok) {
            if (need_i4s) {
                [enc setBuffer:eng->d_x_col_m offset:scr.x_col_off atIndex:4];
                [enc setBuffer:eng->d_x_col_e offset:scr.x_col_off atIndex:5];
                [enc setBuffer:eng->d_z_scar offset:scr.z_off atIndex:8];
                [enc setBuffer:eng->d_z_e offset:scr.z_off atIndex:9];
            }
            if (need_jr4) {
                [enc setBuffer:eng->d_e8_lut offset:0 atIndex:10];
            }
            if (need_e8h) {
                [enc setBuffer:eng->d_e8h10_lut offset:0 atIndex:19];
            }
            if (need_i4) {
                [enc setComputePipelineState:eng->pso_block_gemv_i4];
                [enc dispatchThreadgroups:MTLSizeMake(row_tgs_hw16, n_slots, 1)
                    threadsPerThreadgroup:MTLSizeMake(128u, 1, 1)];
            }
            if (need_i4s) {
                [enc setComputePipelineState:eng->pso_block_gemv_i4_scar];
                [enc dispatchThreadgroups:MTLSizeMake(row_tgs_hw16, n_slots, 1)
                    threadsPerThreadgroup:MTLSizeMake(128u, 1, 1)];
            }
            if (need_e8h) {
                [enc setComputePipelineState:eng->pso_block_gemv_e8h];
                [enc dispatchThreadgroups:MTLSizeMake(row_tgs_hw16, n_slots, 1)
                    threadsPerThreadgroup:MTLSizeMake(128u, 1, 1)];
            }
            if (need_jr4) {
                [enc setComputePipelineState:eng->pso_block_gemv_jrace4];
                [enc dispatchThreadgroups:MTLSizeMake(row_tgs_sg32, n_slots, 1)
                    threadsPerThreadgroup:MTLSizeMake(128u, 1, 1)];
            }
            if (!defer_repair) {
                qw4_enc_barrier(enc);
                qw4_encode_block_gemv_repair_indirect(
                    eng, enc, gp_b0, blob_buf0, blob_off0, slots_buf, topk_ids_buf,
                    y_buf, y_off, ep, blob_buf1, blob_buf2, blob_buf3, scr, topk_ids_off);
            }
            return true;
        }
    }
    [enc setBuffer:eng->d_x_col_m offset:scr.x_col_off atIndex:4];
    [enc setBuffer:eng->d_x_col_e offset:scr.x_col_off atIndex:5];
    [enc setBuffer:eng->d_z_scar offset:scr.z_off atIndex:8];
    [enc setBuffer:eng->d_z_e offset:scr.z_off atIndex:9];
    [enc setBuffer:eng->d_e8_lut offset:0 atIndex:10];
    [enc setBuffer:eng->d_d4_lut offset:0 atIndex:11];
    [enc setBuffer:eng->d_e8h10_lut offset:0 atIndex:19];
    [enc setComputePipelineState:eng->pso_block_gemv];
    [enc dispatchThreadgroups:MTLSizeMake(row_tgs_sg32, n_slots, 1)
        threadsPerThreadgroup:MTLSizeMake(128u, 1, 1)];
    return false;
}

static inline ScarGpuQw4ElemParams qw4_make_standalone_gemv_ep(
    const ScarQw4MetalEngine* eng,
    const Qw4MtlMatSlot& mat,
    uint32_t* out_n_tiles
) {
    uint32_t n_tiles = qw4_gemv_num_tiles(mat.gp);
    if (out_n_tiles != nullptr) *out_n_tiles = n_tiles;
    const uint32_t padded_cols = std::max(mat.gp.blocks_per_row << 6, 64u);
    ScarGpuQw4ElemParams ep = {};
    ep.dim       = std::min<uint32_t>(eng->gemv_scratch_stride, padded_cols);
    ep.group_dim = std::min<uint32_t>(eng->gemv_tile_stride, std::max(n_tiles, 1u));
    ep.mode      = 0u;
    ep.beta      = 1.0f;
    return ep;
}

/* Wave M3 DRY: Standalone SC2D GEMV wrappers eliminating repeated eng->d_dummy boilerplate across 19 call sites. */
static inline void qw4_encode_standalone_prep_tiles(
    ScarQw4MetalEngine* eng, id<MTLComputeCommandEncoder> enc, const Qw4MtlMatSlot& mat,
    id<MTLBuffer> x_buf, NSUInteger x_off, const ScarGpuQw4ElemParams& ep, uint32_t n_tiles,
    const Qw4GemvScratchOffs& scr = qw4_scratch_offs_zero()
) {
    uint32_t tw = scar_core_qw4_gemv_tile_w(mat.gp.subflags2d, mat.gp.fwht_width);
    qw4_encode_prep_tiles_dispatch(
        eng, enc, mat.gp, mat.buf, mat.rel_off, eng->d_dummy, eng->d_dummy, x_buf, x_off, ep,
        eng->d_dummy, eng->d_dummy, eng->d_dummy, eng->d_dummy, eng->d_dummy,
        n_tiles, 1u, tw, qw4_gp_can_use_prep_blk64(mat.gp), false, 0u, scr);
}

static inline void qw4_encode_standalone_prep_scar(
    ScarQw4MetalEngine* eng, id<MTLComputeCommandEncoder> enc, const Qw4MtlMatSlot& mat,
    const ScarGpuQw4ElemParams& ep, const Qw4GemvScratchOffs& scr = qw4_scratch_offs_zero()
) {
    if (mat.gp.scar_rank == 0u) return;
    qw4_encode_prep_scar_dispatch(
        eng, enc, mat.gp, mat.buf, mat.rel_off, eng->d_dummy, eng->d_dummy, ep, eng->d_dummy,
        eng->d_dummy, eng->d_dummy, eng->d_dummy, mat.gp.scar_rank, 1u, false, 0u, scr);
}

static inline bool qw4_encode_standalone_block_gemv(
    ScarQw4MetalEngine* eng, id<MTLComputeCommandEncoder> enc, const Qw4MtlMatSlot& mat,
    id<MTLBuffer> y_buf, NSUInteger y_off, const ScarGpuQw4ElemParams& ep,
    const Qw4GemvScratchOffs& scr = qw4_scratch_offs_zero(), bool defer_repair = false
) {
    return qw4_encode_block_gemv_dispatch(
        eng, enc, mat.gp, mat.buf, mat.rel_off, eng->d_dummy, eng->d_dummy, y_buf, y_off, ep,
        eng->d_dummy, eng->d_dummy, eng->d_dummy, mat.rows, 1u, qw4_gp_fast_gemv_mask(mat.gp), scr, defer_repair);
}

static inline void qw4_encode_standalone_repair_indirect(
    ScarQw4MetalEngine* eng, id<MTLComputeCommandEncoder> enc, const Qw4MtlMatSlot& mat,
    id<MTLBuffer> y_buf, NSUInteger y_off, const ScarGpuQw4ElemParams& ep,
    const Qw4GemvScratchOffs& scr = qw4_scratch_offs_zero()
) {
    qw4_encode_block_gemv_repair_indirect(
        eng, enc, mat.gp, mat.buf, mat.rel_off, eng->d_dummy, eng->d_dummy, y_buf, y_off, ep,
        eng->d_dummy, eng->d_dummy, eng->d_dummy, scr);
}

static void qw4_encode_c1_gate_mul(
    ScarQw4MetalEngine* eng,
    id<MTLComputeCommandEncoder> enc,
    id<MTLBuffer> in_buf,
    id<MTLBuffer> out_buf,
    uint32_t dim,
    uint32_t grid_y,
    NSUInteger in_off = 0u
);

static void qw4_encode_block_gemv(
    ScarQw4MetalEngine* eng,
    id<MTLComputeCommandEncoder> enc,
    const Qw4MtlMatSlot& mat,
    id<MTLBuffer> x_buf,
    NSUInteger x_off,
    id<MTLBuffer> y_buf,
    NSUInteger y_off,
    bool fuse_c1_gate_mul = false
) {
    if (mat.is_raw_f16) {
        if (fuse_c1_gate_mul) {
            qw4_encode_c1_gate_mul(eng, enc, x_buf, eng->d_x_rot, mat.cols, 1u, x_off);
            qw4_enc_barrier(enc);
            qw4_encode_raw_f16_gemv(eng, enc, mat.as_raw_slot(), eng->d_x_rot, y_buf, y_off, SCAR_QW4_RAW_ACT_NONE, 0u, 1.0f, 0u);
            return;
        }
        qw4_encode_raw_f16_gemv(eng, enc, mat.as_raw_slot(), x_buf, y_buf, y_off, SCAR_QW4_RAW_ACT_NONE, 0u, 1.0f, x_off);
        return;
    }
    uint32_t n_tiles = 1u;
    ScarGpuQw4ElemParams ep = qw4_make_standalone_gemv_ep(eng, mat, &n_tiles);
    if (fuse_c1_gate_mul) {
        ep.aux0 |= SCAR_QW4_PREP_AUX0_C1_GATE_MUL_BIT;
        ep.aux1  = 2u * mat.cols;
    }
    qw4_encode_standalone_prep_tiles(eng, enc, mat, x_buf, x_off, ep, n_tiles);
    if (fuse_c1_gate_mul) {
        ep.aux0 = scar_core_qw4_prep_aux0_slot(ep.aux0);
        ep.aux1 = 0u;
    }
    qw4_enc_barrier(enc);
    if (mat.gp.scar_rank > 0u) {
        qw4_encode_standalone_prep_scar(eng, enc, mat, ep);
        qw4_enc_barrier(enc);
    }
    (void)qw4_encode_standalone_block_gemv(eng, enc, mat, y_buf, y_off, ep);
}

/* Wave M3 DRY: Single-source concurrent multi-projection B=1 GEMV encoder (2-way PLE, 3-way SCache Q/K/V, 4-way DeltaNet QKV/Z/A/B).
 * Handles arbitrary mixes of RAW_FP16 + SC2D_BLOB + optional scar_rank>0 over disjoint 5-plane scratch slots (0 B extra VRAM!). */
struct Qw4GemvGroupItem {
    const Qw4MtlMatSlot* mat;
    id<MTLBuffer>        y_buf;
    NSUInteger           y_off;
};

static void qw4_encode_block_gemv_group_concurrent(
    ScarQw4MetalEngine* eng,
    id<MTLComputeCommandEncoder> enc,
    id<MTLBuffer> x_buf,
    NSUInteger x_off,
    const Qw4GemvGroupItem* items,
    uint32_t n_items
) {
    if (n_items == 0u) return;
    const bool is_conc = ([enc dispatchType] == MTLDispatchTypeConcurrent);
    Qw4GemvScratchOffs offs[4];
    ScarGpuQw4ElemParams eps[4];
    uint32_t ntiles[4] = {0u, 0u, 0u, 0u};
    bool can_conc = is_conc && (n_items > 1u) && (n_items <= 4u);
    uint32_t sc_slot = 0u;
    bool any_sc = false;
    bool any_scar = false;
    if (can_conc) {
        for (uint32_t i = 0u; i < n_items; ++i) {
            if (!items[i].mat->is_raw_f16) {
                if (!qw4_scratch_offs_for_slot(eng, sc_slot++, &offs[i])) {
                    can_conc = false;
                    break;
                }
                eps[i] = qw4_make_standalone_gemv_ep(eng, *items[i].mat, &ntiles[i]);
                any_sc = true;
                if (items[i].mat->gp.scar_rank > 0u) any_scar = true;
            }
        }
    }
    if (!can_conc) {
        for (uint32_t i = 0u; i < n_items; ++i) {
            qw4_encode_block_gemv(eng, enc, *items[i].mat, x_buf, x_off, items[i].y_buf, items[i].y_off);
            if (i + 1u < n_items) qw4_enc_barrier(enc);
        }
        return;
    }
    /* Wave 1: all RAW_FP16 projections + all SC2D prep_tiles concurrently */
    for (uint32_t i = 0u; i < n_items; ++i) {
        const Qw4MtlMatSlot& m = *items[i].mat;
        if (m.is_raw_f16) {
            qw4_encode_raw_f16_gemv(eng, enc, m.as_raw_slot(), x_buf, items[i].y_buf, items[i].y_off,
                                    SCAR_QW4_RAW_ACT_NONE, 0u, 1.0f, x_off);
        } else {
            qw4_encode_standalone_prep_tiles(eng, enc, m, x_buf, x_off, eps[i], ntiles[i], offs[i]);
        }
    }
    if (!any_sc) return;
    qw4_enc_barrier(enc);
    /* Wave 2: optional concurrent prep_scar for all SC2D items with scar_rank > 0 */
    if (any_scar) {
        for (uint32_t i = 0u; i < n_items; ++i) {
            const Qw4MtlMatSlot& m = *items[i].mat;
            if (!m.is_raw_f16 && m.gp.scar_rank > 0u) {
                qw4_encode_standalone_prep_scar(eng, enc, m, eps[i], offs[i]);
            }
        }
        qw4_enc_barrier(enc);
    }
    /* Wave 3: all SC2D fast block_gemv concurrently (deferred repair -> single batched Wave 4!). */
    bool need_rep[4] = {false, false, false, false};
    bool any_rep = false;
    for (uint32_t i = 0u; i < n_items; ++i) {
        const Qw4MtlMatSlot& m = *items[i].mat;
        if (!m.is_raw_f16) {
            need_rep[i] = qw4_encode_standalone_block_gemv(
                eng, enc, m, items[i].y_buf, items[i].y_off, eps[i], offs[i], true);
            if (need_rep[i]) any_rep = true;
        }
    }
    if (any_rep) {
        qw4_enc_barrier(enc);
        for (uint32_t i = 0u; i < n_items; ++i) {
            if (need_rep[i]) {
                qw4_encode_standalone_repair_indirect(
                    eng, enc, *items[i].mat, items[i].y_buf, items[i].y_off, eps[i], offs[i]);
            }
        }
    }
}

/* Wave M3/M5-C1 DRY: Single-source C^1 gated-mul encoder (used by RAW_FP16 shared fallback & concurrent decode). */
static void qw4_encode_c1_gate_mul(
    ScarQw4MetalEngine* eng,
    id<MTLComputeCommandEncoder> enc,
    id<MTLBuffer> in_buf,
    id<MTLBuffer> out_buf,
    uint32_t dim,
    uint32_t grid_y,
    NSUInteger in_off
) {
    ScarGpuQw4ElemParams ep = {};
    ep.dim  = dim;
    ep.mode = SCAR_QW4_ELEM_MODE_C1_GATE_MUL;
    const NSUInteger act_tg = scar_metal_clamped_tg_256(eng->pso_elem_op);
    [enc setComputePipelineState:eng->pso_elem_op];
    [enc setBytes:&ep length:sizeof(ep) atIndex:0];
    [enc setBuffer:in_buf offset:in_off atIndex:1];
    [enc setBuffer:eng->d_dummy offset:0 atIndex:2];
    [enc setBuffer:eng->d_dummy offset:0 atIndex:3];
    [enc setBuffer:out_buf offset:0 atIndex:4];
    [enc setBuffer:eng->d_dummy offset:0 atIndex:5];
    [enc setBuffer:eng->d_dummy offset:0 atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)dim + act_tg - 1u) / act_tg, grid_y, 1)
        threadsPerThreadgroup:MTLSizeMake(act_tg, 1, 1)];
}

/* Wave U2 DRY: Single-source buffer binding [0..19] for k_qw4_block_gemm, i4_sgm, and small-B GEMM kernels. */
static void qw4_encode_block_gemm_bind_common(
    ScarQw4MetalEngine* eng,
    id<MTLComputeCommandEncoder> enc,
    const ScarGpuBlockGemvParams& gp,
    id<MTLBuffer> blob_buf0,
    NSUInteger blob_off0,
    id<MTLBuffer> slots_buf,
    id<MTLBuffer> chunks_buf,
    id<MTLBuffer> y_buf,
    NSUInteger y_off,
    const ScarGpuQw4ElemParams& ep,
    id<MTLBuffer> blob_buf1,
    id<MTLBuffer> blob_buf2,
    id<MTLBuffer> blob_buf3,
    id<MTLBuffer> dst_buf,
    id<MTLBuffer> meta_buf
) {
    [enc setBytes:&gp length:sizeof(gp) atIndex:0];
    [enc setBuffer:blob_buf0 offset:blob_off0 atIndex:1];
    [enc setBuffer:slots_buf offset:0 atIndex:2];
    [enc setBuffer:chunks_buf offset:0 atIndex:3];
    [enc setBuffer:eng->d_x_col_m offset:0 atIndex:4];
    [enc setBuffer:eng->d_x_col_e offset:0 atIndex:5];
    [enc setBuffer:eng->d_x_rot offset:0 atIndex:6];
    [enc setBuffer:eng->d_tile_e offset:0 atIndex:7];
    [enc setBuffer:eng->d_z_scar offset:0 atIndex:8];
    [enc setBuffer:eng->d_z_e offset:0 atIndex:9];
    [enc setBuffer:eng->d_e8_lut offset:0 atIndex:10];
    [enc setBuffer:eng->d_d4_lut offset:0 atIndex:11];
    [enc setBuffer:y_buf offset:y_off atIndex:12];
    [enc setBytes:&ep length:sizeof(ep) atIndex:13];
    [enc setBuffer:blob_buf1 offset:0 atIndex:14];
    [enc setBuffer:blob_buf2 offset:0 atIndex:15];
    [enc setBuffer:blob_buf3 offset:0 atIndex:16];
    [enc setBuffer:dst_buf offset:0 atIndex:17];
    [enc setBuffer:meta_buf offset:0 atIndex:18];
    [enc setBuffer:eng->d_e8h10_lut offset:0 atIndex:19];
}

/* Wave U2 DRY: Zero-TG indirect Law-7 2^E repair dispatch via universal k_qw4_block_gemm (buffers 0..19 already bound). */
static void qw4_encode_block_gemm_repair_indirect(
    ScarQw4MetalEngine* eng,
    id<MTLComputeCommandEncoder> enc
) {
    qw4_enc_barrier(enc);
    [enc setComputePipelineState:eng->pso_block_gemm];
    [enc dispatchThreadgroupsWithIndirectBuffer:eng->d_gemv_repair_ind
                           indirectBufferOffset:0u
                          threadsPerThreadgroup:MTLSizeMake(128u, 1, 1)];
}

/* Wave C/B1/M5-C1/U2: Batched weight-reusing Block-GEMM for dense & shared projections (optional fused C^1 gate_mul). */
static void qw4_encode_block_gemm(
    ScarQw4MetalEngine* eng,
    id<MTLComputeCommandEncoder> enc,
    const Qw4MtlMatSlot& mat,
    id<MTLBuffer> x_buf,
    NSUInteger x_off,
    id<MTLBuffer> y_buf,
    NSUInteger y_off,
    uint32_t batch_size,
    uint32_t y_stride,
    bool fuse_c1_gate_mul = false
) {
    if (batch_size <= 1u) {
        qw4_encode_block_gemv(eng, enc, mat, x_buf, x_off, y_buf, y_off, fuse_c1_gate_mul);
        return;
    }
    if (mat.is_raw_f16) {
        if (fuse_c1_gate_mul) {
            qw4_encode_c1_gate_mul(eng, enc, x_buf, eng->d_x_rot, mat.cols, batch_size, x_off);
            qw4_enc_barrier(enc);
            qw4_encode_raw_f16_gemm(eng, enc, mat.as_raw_slot(), eng->d_x_rot, y_buf, y_off, batch_size, y_stride, SCAR_QW4_RAW_ACT_NONE, 0u, 1.0f, 0u);
            return;
        }
        qw4_encode_raw_f16_gemm(eng, enc, mat.as_raw_slot(), x_buf, y_buf, y_off, batch_size, y_stride, SCAR_QW4_RAW_ACT_NONE, 0u, 1.0f, x_off);
        return;
    }
    const uint32_t padded_cols = mat.gp.blocks_per_row << 6;
    const uint32_t n_tiles     = qw4_gemv_num_tiles(mat.gp);
    const uint32_t tile_w      = scar_core_qw4_gemv_tile_w(mat.gp.subflags2d, mat.gp.fwht_width);

    ScarGpuQw4ElemParams ep = {};
    ep.dim        = padded_cols;
    ep.group_dim  = n_tiles;
    ep.mode       = 0u;
    ep.aux0       = batch_size | (fuse_c1_gate_mul ? (uint32_t)SCAR_QW4_PREP_AUX0_C1_GATE_MUL_BIT : 0u);
    ep.aux1       = fuse_c1_gate_mul ? (2u * mat.cols) : mat.cols;
    ep.num_groups = 0u;

    qw4_encode_prep_tiles_dispatch(
        eng, enc, mat.gp, mat.buf, mat.rel_off,
        eng->d_dummy, eng->d_dummy, x_buf, x_off, ep,
        eng->d_dummy, eng->d_dummy, eng->d_dummy, eng->d_dummy, eng->d_dummy,
        n_tiles, batch_size, tile_w, qw4_gp_can_use_prep_blk64(mat.gp), false, 0u);
    /* Clear prep-only bit 31 immediately so msl_qw4_resolve_gemm_chunk sees exact batch_size (zero OOB!). */
    ep.aux0 = batch_size;
    qw4_enc_barrier(enc);

    if (mat.gp.scar_rank > 0u) {
        qw4_encode_prep_scar_dispatch(
            eng, enc, mat.gp, mat.buf, mat.rel_off,
            eng->d_dummy, eng->d_dummy, ep, eng->d_dummy,
            eng->d_dummy, eng->d_dummy, eng->d_dummy,
            mat.gp.scar_rank, batch_size, false, 0u);
        qw4_enc_barrier(enc);
    }

    ep.aux1 = (y_stride > 0u) ? y_stride : mat.rows;
    qw4_encode_block_gemm_bind_common(
        eng, enc, mat.gp, mat.buf, mat.rel_off, eng->d_dummy, eng->d_dummy, y_buf, y_off, ep,
        eng->d_dummy, eng->d_dummy, eng->d_dummy, eng->d_dummy, eng->d_dummy);

    /* Wave U2-A: Small-B (2 <= B <= 9) cooperative 32-row/TG 2 KiB s_x-broadcast INT4/INT4_SCAR GEMM. */
    const bool has_scar_or_sp = (mat.gp.scar_rank > 0u || mat.gp.num_col_spikes > 0u);
    const bool use_i4_small_b =
        (scar_core_qw4_use_i4_small_b_gemm(batch_size, mat.gp.codec_mode, mat.gp.subflags2d, mat.gp.scar_rank) != 0) &&
        (has_scar_or_sp ? (eng->pso_block_gemm_i4_scar_small_b != nil) : (eng->pso_block_gemm_i4_small_b != nil));
    if (use_i4_small_b) {
        const uint32_t row_tgs_sb = scar_core_qw4_row_tgs_u32(mat.rows, SCAR_QW4_SMALL_B_I4_ROWS_PER_TG);
        const uint32_t num_chunks = (batch_size + SCAR_QW4_GEMM_TM - 1u) / SCAR_QW4_GEMM_TM;
        [enc setComputePipelineState:(has_scar_or_sp ? eng->pso_block_gemm_i4_scar_small_b : eng->pso_block_gemm_i4_small_b)];
        [enc setBuffer:eng->d_gemv_repair_ind offset:0u atIndex:20];
        [enc dispatchThreadgroups:MTLSizeMake(row_tgs_sb, num_chunks, 1)
            threadsPerThreadgroup:MTLSizeMake(128u, 1, 1)];
        qw4_encode_block_gemm_repair_indirect(eng, enc);
        return;
    }

    const bool use_sgm = qw4_can_use_i4_sgm_batch(eng, batch_size, qw4_gp_can_use_i4_sgm(mat.gp));
    const uint32_t row_tgs    = scar_core_qw4_row_tgs_u32(mat.rows, use_sgm ? SCAR_QW4_SGM_ROWS_PER_TG : SCAR_QW4_GEMM_ROWS_PER_TG);
    const uint32_t chunk_tm   = use_sgm ? (uint32_t)SCAR_QW4_SGM_TM : (uint32_t)SCAR_QW4_GEMM_TM;
    const uint32_t num_chunks = (batch_size + chunk_tm - 1u) / chunk_tm;
    id<MTLComputePipelineState> gemm_pso = use_sgm
        ? qw4_select_i4_sgm_pso(eng, has_scar_or_sp)
        : eng->pso_block_gemm;
    [enc setComputePipelineState:gemm_pso];
    [enc dispatchThreadgroups:MTLSizeMake(row_tgs, num_chunks, 1)
        threadsPerThreadgroup:MTLSizeMake(128u, 1, 1)];
}

static void qw4_encode_moe_slot_gemv(
    ScarQw4MetalEngine* eng,
    id<MTLComputeCommandEncoder> enc,
    id<MTLBuffer> blob_buf0,
    NSUInteger blob_off0,
    id<MTLBuffer> blob_buf1,
    id<MTLBuffer> blob_buf2,
    id<MTLBuffer> blob_buf3,
    id<MTLBuffer> slots_buf,
    id<MTLBuffer> topk_ids_buf,
    uint32_t mode,      /* 1=moe_gate_up, 2=moe_down */
    uint32_t aux0,
    uint32_t n_slots,
    uint32_t max_tiles,
    uint32_t max_scar,
    uint32_t in_cols,
    uint32_t out_rows,
    uint32_t x_stride,
    uint32_t y_stride,
    id<MTLBuffer> x_buf,
    id<MTLBuffer> y_buf,
    NSUInteger y_off,
    bool use_blk64,
    uint8_t fast_mask,
    NSUInteger x_off = 0u,
    NSUInteger topk_ids_off = 0u
) {
    if (n_slots == 0u || max_tiles == 0u || in_cols == 0u || out_rows == 0u) return;
    id<MTLBuffer> b1 = (blob_buf1 != nil) ? blob_buf1 : eng->d_dummy;
    id<MTLBuffer> b2 = (blob_buf2 != nil) ? blob_buf2 : eng->d_dummy;
    id<MTLBuffer> b3 = (blob_buf3 != nil) ? blob_buf3 : eng->d_dummy;

    ScarGpuBlockGemvParams dummy_gp = {};
    const uint32_t slot_padded = std::max<uint32_t>(64u, (uint32_t)SCAR_ALIGN64_U64((uint64_t)in_cols));
    ScarGpuQw4ElemParams ep = {};
    ep.dim       = std::min<uint32_t>(eng->gemv_scratch_stride, slot_padded);
    ep.group_dim = std::min<uint32_t>(eng->gemv_tile_stride, std::max(max_tiles, 1u));
    ep.mode      = mode;
    ep.aux0      = aux0;
    ep.aux1      = x_stride;
    ep.beta      = 1.0f;

    qw4_encode_prep_tiles_dispatch(
        eng, enc, dummy_gp, blob_buf0, blob_off0,
        slots_buf, topk_ids_buf, x_buf, x_off, ep,
        eng->d_dummy, eng->d_dummy, b1, b2, b3,
        max_tiles, n_slots, 256u, use_blk64, false, 0u,
        qw4_scratch_offs_zero(), topk_ids_off);
    qw4_enc_barrier(enc);

    /* Clear prep-only FUSE_C1_GATE_MUL bit before downstream prep_scar/block_gemv/repair_indirect */
    ep.aux0 = scar_core_qw4_prep_aux0_slot(aux0);
    if (max_scar > 0u) {
        qw4_encode_prep_scar_dispatch(
            eng, enc, dummy_gp, blob_buf0, blob_off0,
            slots_buf, topk_ids_buf, ep, eng->d_dummy,
            b1, b2, b3, max_scar, n_slots, false, 0u,
            qw4_scratch_offs_zero(), topk_ids_off);
        qw4_enc_barrier(enc);
    }

    ep.aux1 = y_stride;
    qw4_encode_block_gemv_dispatch(
        eng, enc, dummy_gp, blob_buf0, blob_off0,
        slots_buf, topk_ids_buf, y_buf, y_off, ep,
        b1, b2, b3, out_rows, n_slots, fast_mask,
        qw4_scratch_offs_zero(), false, topk_ids_off);
}

/* Wave C/B1/U2-C: Grouped MoE batched dispatch (shared by Full ZC indirect, deduplicated small-B fast MoE & V1 LRU). */
SCAR_MTL_INTERNAL void qw4_encode_moe_grouped_gemm(
    ScarQw4MetalEngine* eng,
    id<MTLComputeCommandEncoder> enc,
    id<MTLBuffer> blob_buf0,
    NSUInteger blob_off0,
    id<MTLBuffer> blob_buf1,
    id<MTLBuffer> blob_buf2,
    id<MTLBuffer> blob_buf3,
    id<MTLBuffer> slots_buf,
    uint32_t d_model,
    uint32_t moe_inter,
    uint32_t max_tiles_gu,
    uint32_t max_tiles_dn,
    uint32_t max_scar_gu,
    uint32_t max_scar_dn,
    bool use_blk64_gu,
    bool use_blk64_dn,
    bool use_sgm_moe,
    bool use_indirect,
    uint32_t stage_idx,
    uint32_t direct_total_assign,
    uint32_t direct_num_chunks,
    id<MTLBuffer> norm_in,
    NSUInteger norm_in_off,
    bool any_spikes_gu,
    bool any_spikes_dn,
    bool use_small_b_grouped,
    uint8_t fast_mask_gu,
    uint8_t fast_mask_dn,
    uint32_t norm_in_stride
) {
    if ((!use_indirect && (direct_total_assign == 0u || direct_num_chunks == 0u)) || stage_idx >= 2u) return;
    id<MTLBuffer> b1 = (blob_buf1 != nil) ? blob_buf1 : eng->d_dummy;
    id<MTLBuffer> b2 = (blob_buf2 != nil) ? blob_buf2 : eng->d_dummy;
    id<MTLBuffer> b3 = (blob_buf3 != nil) ? blob_buf3 : eng->d_dummy;
    id<MTLBuffer> chunks_buf = eng->d_moe_chunks[stage_idx];
    id<MTLBuffer> eid_buf    = eng->d_moe_assign_eid[stage_idx];
    id<MTLBuffer> tok_buf    = eng->d_moe_assign_tok[stage_idx];
    id<MTLBuffer> dst_buf    = eng->d_moe_assign_dst[stage_idx];
    id<MTLBuffer> meta_buf   = eng->d_moe_meta[stage_idx];
    const uint32_t ind_guard = use_indirect ? 1u : 0u;
    const bool fast_sb = use_small_b_grouped && use_indirect && !use_sgm_moe;

    auto dispatch_moe_gemm_stage = [&](id<MTLComputePipelineState> gemm_pso, uint32_t row_tgs,
                                       uint32_t ind_slot, bool has_e8h, bool has_jrace4) {
        const NSUInteger ind_off = (NSUInteger)(ind_slot * sizeof(ScarGpuIndirectArgs));
        if (fast_sb) {
            [enc setBuffer:eng->d_gemv_repair_ind offset:0u atIndex:20];
            if (has_e8h) {
                [enc setComputePipelineState:eng->pso_block_gemm_e8h_small_b];
                [enc dispatchThreadgroupsWithIndirectBuffer:eng->d_moe_indirect
                                       indirectBufferOffset:ind_off
                                      threadsPerThreadgroup:MTLSizeMake(128u, 1, 1)];
            }
            if (has_jrace4) {
                [enc setComputePipelineState:eng->pso_block_gemm_jrace4_small_b];
                [enc dispatchThreadgroupsWithIndirectBuffer:eng->d_moe_indirect
                                       indirectBufferOffset:ind_off
                                      threadsPerThreadgroup:MTLSizeMake(128u, 1, 1)];
            }
            qw4_encode_block_gemm_repair_indirect(eng, enc);
        } else {
            [enc setComputePipelineState:gemm_pso];
            if (use_indirect) {
                [enc dispatchThreadgroupsWithIndirectBuffer:eng->d_moe_indirect
                                       indirectBufferOffset:ind_off
                                      threadsPerThreadgroup:MTLSizeMake(128u, 1, 1)];
            } else {
                [enc dispatchThreadgroups:MTLSizeMake(row_tgs, direct_num_chunks, 1)
                    threadsPerThreadgroup:MTLSizeMake(128u, 1, 1)];
            }
        }
    };

    ScarGpuBlockGemvParams dummy_gp = {};
    /* Wave U2-C: Use tight ALIGN64(cols) scratch stride on fast_sb (4x smaller down 5-plane d_x_rot -> M2 SLC hit!). */
    const uint32_t gu_scr  = fast_sb ? (uint32_t)SCAR_ALIGN64_U64((uint64_t)d_model)
                                     : std::max((uint32_t)SCAR_ALIGN64_U64((uint64_t)d_model), eng->moe_gemm_scratch_stride);
    const uint32_t gu_tstr = std::max(max_tiles_gu, 1u);
    const uint32_t dn_scr  = fast_sb ? (uint32_t)SCAR_ALIGN64_U64((uint64_t)moe_inter)
                                     : std::max((uint32_t)SCAR_ALIGN64_U64((uint64_t)moe_inter), eng->moe_gemm_scratch_stride);
    const uint32_t dn_tstr = std::max(max_tiles_dn, 1u);
    const uint32_t rpt        = use_sgm_moe ? (uint32_t)SCAR_QW4_SGM_ROWS_PER_TG : (uint32_t)SCAR_QW4_GEMM_ROWS_PER_TG;
    const uint32_t row_tgs_gu = scar_core_qw4_row_tgs_u32(2u * moe_inter, rpt);
    const uint32_t row_tgs_dn = scar_core_qw4_row_tgs_u32(d_model, rpt);
    id<MTLComputePipelineState> gemm_pso_gu = use_sgm_moe
        ? qw4_select_i4_sgm_pso(eng, (max_scar_gu > 0u || any_spikes_gu))
        : eng->pso_block_gemm;
    id<MTLComputePipelineState> gemm_pso_dn = use_sgm_moe
        ? qw4_select_i4_sgm_pso(eng, (max_scar_dn > 0u || any_spikes_dn))
        : eng->pso_block_gemm;
    const bool has_e8h_gu    = fast_sb && ((fast_mask_gu & (uint8_t)SCAR_QW4_FAST_GEMV_E8H) != 0u);
    const bool has_jrace4_gu = fast_sb && ((fast_mask_gu & (uint8_t)SCAR_QW4_FAST_GEMV_JRACE4) != 0u);
    const bool has_e8h_dn    = fast_sb && ((fast_mask_dn & (uint8_t)SCAR_QW4_FAST_GEMV_E8H) != 0u);
    const bool has_jrace4_dn = fast_sb && ((fast_mask_dn & (uint8_t)SCAR_QW4_FAST_GEMV_JRACE4) != 0u);

    /* 1. Grouped MoE gate_up */
    {
        ScarGpuQw4ElemParams ep = {};
        ep.dim        = gu_scr;
        ep.group_dim  = gu_tstr; /* un-divided tile_e stride! */
        ep.mode       = 5u;
        ep.aux1       = (norm_in_stride > 0u) ? norm_in_stride : d_model;
        ep.num_groups = ind_guard;
        ep.beta       = has_jrace4_gu ? 1.0f : 0.0f;

        qw4_encode_prep_tiles_dispatch(
            eng, enc, dummy_gp, blob_buf0, blob_off0,
            slots_buf, eid_buf, norm_in, norm_in_off, ep,
            tok_buf, meta_buf, b1, b2, b3,
            gu_tstr, direct_total_assign, 256u, use_blk64_gu,
            use_indirect, (NSUInteger)(SCAR_QW4_MOE_IND_PREP_GU * sizeof(ScarGpuIndirectArgs)));
        qw4_enc_barrier(enc);

        if (max_scar_gu > 0u) {
            qw4_encode_prep_scar_dispatch(
                eng, enc, dummy_gp, blob_buf0, blob_off0,
                slots_buf, eid_buf, ep, meta_buf, b1, b2, b3,
                max_scar_gu, direct_total_assign, use_indirect,
                (NSUInteger)(SCAR_QW4_MOE_IND_SCAR_GU * sizeof(ScarGpuIndirectArgs)));
            qw4_enc_barrier(enc);
        }

        ep.mode = 1u;
        ep.aux1 = 2u * moe_inter;
        qw4_encode_block_gemm_bind_common(
            eng, enc, dummy_gp, blob_buf0, blob_off0, slots_buf, chunks_buf, eng->d_moe_gu, 0u, ep,
            b1, b2, b3, dst_buf, meta_buf);
        dispatch_moe_gemm_stage(gemm_pso_gu, row_tgs_gu, SCAR_QW4_MOE_IND_GU, has_e8h_gu, has_jrace4_gu);
    }

    /* 2. Wave M5-C1/U2-C: Grouped MoE down with fused C^1 gated mul in prep_tiles (0 d_moe_act DRAM traffic!) */
    qw4_enc_barrier(enc);
    {
        ScarGpuQw4ElemParams ep = {};
        ep.dim        = dn_scr;
        ep.group_dim  = dn_tstr; /* un-divided tile_e stride! */
        ep.mode       = 2u;
        ep.aux0       = SCAR_QW4_PREP_AUX0_C1_GATE_MUL_BIT;
        ep.aux1       = 2u * moe_inter;
        ep.num_groups = ind_guard;
        ep.beta       = has_jrace4_dn ? 1.0f : 0.0f;

        qw4_encode_prep_tiles_dispatch(
            eng, enc, dummy_gp, blob_buf0, blob_off0,
            slots_buf, eid_buf, eng->d_moe_gu, 0u, ep,
            eng->d_dummy, meta_buf, b1, b2, b3,
            dn_tstr, direct_total_assign, 256u, use_blk64_dn,
            use_indirect, (NSUInteger)(SCAR_QW4_MOE_IND_PREP_DN * sizeof(ScarGpuIndirectArgs)));
        ep.aux0 = 0u;
        qw4_enc_barrier(enc);

        if (max_scar_dn > 0u) {
            qw4_encode_prep_scar_dispatch(
                eng, enc, dummy_gp, blob_buf0, blob_off0,
                slots_buf, eid_buf, ep, meta_buf, b1, b2, b3,
                max_scar_dn, direct_total_assign, use_indirect,
                (NSUInteger)(SCAR_QW4_MOE_IND_SCAR_DN * sizeof(ScarGpuIndirectArgs)));
            qw4_enc_barrier(enc);
        }

        ep.aux1 = d_model;
        qw4_encode_block_gemm_bind_common(
            eng, enc, dummy_gp, blob_buf0, blob_off0, slots_buf, chunks_buf, eng->d_moe_exp_out, 0u, ep,
            b1, b2, b3, dst_buf, meta_buf);
        dispatch_moe_gemm_stage(gemm_pso_dn, row_tgs_dn, SCAR_QW4_MOE_IND_DN, has_e8h_dn, has_jrace4_dn);
    }
}

/* Wave B2: Single-source single-token MoE wave encoder (gate_up -> C^1 gated mul -> down @ exp_out_off).
 * Shared by Full Zero-Copy, single-wave LRU, Hit-Wave (stage 0, off=0), and Miss-Wave 1 (stage 1, off=h_cnt*D*4). */
SCAR_MTL_INTERNAL void qw4_encode_moe_decode_wave(
    ScarQw4MetalEngine* eng,
    id<MTLComputeCommandEncoder> enc,
    id<MTLBuffer> blob_buf0,
    NSUInteger blob_off0,
    id<MTLBuffer> blob_buf1,
    id<MTLBuffer> blob_buf2,
    id<MTLBuffer> blob_buf3,
    id<MTLBuffer> slots_buf,
    id<MTLBuffer> ids_buf,
    uint32_t d_model,
    uint32_t moe_inter,
    uint32_t n_slots,
    const Qw4RoutedSlotCaps& caps,
    id<MTLBuffer> norm_in,
    NSUInteger exp_out_off,
    NSUInteger norm_in_off,
    NSUInteger topk_ids_off
) {
    if (n_slots == 0u) return;
    qw4_encode_moe_slot_gemv(eng, enc, blob_buf0, blob_off0,
                             blob_buf1, blob_buf2, blob_buf3,
                             slots_buf, ids_buf,
                             1u, 0u, n_slots, caps.max_tiles_gu, caps.max_scar_gu, d_model, 2u * moe_inter,
                             0u, 2u * moe_inter, norm_in, eng->d_moe_gu, 0u, caps.all_blk64_gu, caps.fast_mask_gu,
                             norm_in_off, topk_ids_off);
    qw4_enc_barrier(enc);
    /* Wave M4: Fuse C^1 gated mul directly inside routed_dn prep_tiles (0 d_moe_act DRAM traffic, 1 fewer dispatch+barrier!) */
    qw4_encode_moe_slot_gemv(eng, enc, blob_buf0, blob_off0,
                             blob_buf1, blob_buf2, blob_buf3,
                             slots_buf, ids_buf,
                             2u, SCAR_QW4_PREP_AUX0_C1_GATE_MUL_BIT, n_slots, caps.max_tiles_dn, caps.max_scar_dn, moe_inter, d_model,
                             2u * moe_inter, d_model, eng->d_moe_gu, eng->d_moe_exp_out, exp_out_off, caps.all_blk64_dn, caps.fast_mask_dn,
                             0u, topk_ids_off);
}

/* Single-source Law-8 alignment check for ushort4/float4 vectorized raw FP16 GEMV/GEMM. */
static inline uint32_t qw4_raw_f16_use_vec4(NSUInteger rel_off, NSUInteger x_off, uint32_t cols) {
    return ((((uint64_t)rel_off & 7ULL) == 0ULL) &&
            (((uint64_t)x_off & 15ULL) == 0ULL) &&
            ((cols & 3u) == 0u)) ? 1u : 0u;
}

/* Wave U2-B DRY: Single-source L2-resident wide-col short-row 1-TG/(row, token) eligibility (hc_inject, moe_shared_gate). */
static inline bool qw4_raw_f16_use_1tg_row(
    const ScarQw4MetalEngine* eng,
    const Qw4MtlRawSlot& w,
    uint32_t use_vec4,
    bool fuse_hc4
) {
    return (!fuse_hc4 && w.rows > 0u && w.rows <= 8u && w.cols >= 2048u &&
            use_vec4 != 0u && eng->pso_raw_f16_gemv_1tg_row != nil);
}

/* Wave U2-B DRY: Single-source L2-resident wide-col short-row 1-TG/(row, token) encoder (B=1 & B<=9). */
static inline void qw4_encode_raw_f16_1tg_row_dispatch(
    ScarQw4MetalEngine* eng,
    id<MTLComputeCommandEncoder> enc,
    const Qw4MtlRawSlot& w,
    id<MTLBuffer> x_buf,
    NSUInteger x_off,
    id<MTLBuffer> y_buf,
    NSUInteger y_off,
    const ScarGpuQw4ElemParams& ep,
    uint32_t grid_y
) {
    [enc setComputePipelineState:eng->pso_raw_f16_gemv_1tg_row];
    [enc setBuffer:w.buf offset:w.rel_off atIndex:0];
    [enc setBuffer:x_buf offset:x_off atIndex:1];
    [enc setBuffer:y_buf offset:y_off atIndex:2];
    [enc setBytes:&ep length:sizeof(ep) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(w.rows, grid_y, 1)
        threadsPerThreadgroup:MTLSizeMake(scar_metal_clamped_tg_256(eng->pso_raw_f16_gemv_1tg_row), 1, 1)];
}

static void qw4_encode_raw_f16_gemv(
    ScarQw4MetalEngine* eng,
    id<MTLComputeCommandEncoder> enc,
    const Qw4MtlRawSlot& w,
    id<MTLBuffer> x_buf,
    id<MTLBuffer> y_buf,
    NSUInteger y_off,
    uint32_t mode,      /* 0=raw, 1=c1_logistic, 2=c1_x_logistic, 3=2*c1_logistic, 4=hc4_contract */
    uint32_t use_alpha, /* 1 to apply 2^E pre-activation scaling by alpha */
    float alpha,
    NSUInteger x_off,
    id<MTLBuffer> h_norm_opt,
    NSUInteger h_norm_off
) {
    const bool fuse_hc4 = (mode == SCAR_QW4_RAW_ACT_HC4_CONTRACT);
    ScarGpuQw4ElemParams ep = {};
    ep.dim       = w.rows;
    ep.group_dim = w.cols;
    ep.mode      = mode;
    ep.aux0      = use_alpha;
    ep.aux1      = qw4_raw_f16_use_vec4(w.rel_off, x_off, w.cols);
    ep.alpha     = alpha;
    /* Wide-col short-row (e.g. 80x HC_INJECT [4x8192], 40x moe_shared_gate [1x2048]): 1-TG/row x 8 SGs saturates M2 GPU! */
    if (qw4_raw_f16_use_1tg_row(eng, w, ep.aux1, fuse_hc4)) {
        qw4_encode_raw_f16_1tg_row_dispatch(eng, enc, w, x_buf, x_off, y_buf, y_off, ep, 1u);
        return;
    }
    uint32_t row_tgs = fuse_hc4
        ? scar_core_qw4_row_tgs_u32(w.rows >> 2, SCAR_QW4_HC_UP_CHANNELS_PER_TG)
        : scar_core_qw4_row_tgs_u32(w.rows, scar_core_qw4_raw_gemv_rows_per_tg(w.rows));
    id<MTLBuffer> h_buf = (h_norm_opt != nil) ? h_norm_opt : eng->d_dummy;
    NSUInteger    h_off = (h_norm_opt != nil) ? h_norm_off : 0u;
    [enc setComputePipelineState:eng->pso_raw_f16_gemv];
    [enc setBuffer:w.buf offset:w.rel_off atIndex:0];
    [enc setBuffer:x_buf offset:x_off atIndex:1];
    [enc setBuffer:y_buf offset:y_off atIndex:2];
    [enc setBytes:&ep length:sizeof(ep) atIndex:3];
    [enc setBuffer:h_buf offset:h_off atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(row_tgs, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(128u, 1, 1)];
}

static void qw4_encode_raw_f16_gemm(
    ScarQw4MetalEngine* eng,
    id<MTLComputeCommandEncoder> enc,
    const Qw4MtlRawSlot& w,
    id<MTLBuffer> x_buf,
    id<MTLBuffer> y_buf,
    NSUInteger y_off,
    uint32_t batch_size,
    uint32_t y_stride,
    uint32_t mode,      /* 0=raw, 1=c1_logistic, 2=c1_x_logistic, 3=2*c1_logistic */
    uint32_t use_alpha, /* 1 to apply 2^E pre-activation scaling by alpha */
    float alpha,
    NSUInteger x_off
) {
    if (batch_size <= 1u) {
        qw4_encode_raw_f16_gemv(eng, enc, w, x_buf, y_buf, y_off, mode, use_alpha, alpha, x_off);
        return;
    }
    const uint32_t use_vec4 = qw4_raw_f16_use_vec4(w.rel_off, x_off, w.cols);
    ScarGpuQw4ElemParams ep = {};
    ep.dim        = w.rows;
    ep.group_dim  = w.cols;
    ep.num_groups = batch_size;
    ep.mode       = mode;
    ep.aux0       = (use_alpha ? 1u : 0u) | (use_vec4 ? 2u : 0u);
    ep.aux1       = (y_stride > 0u) ? y_stride : w.rows;
    ep.alpha      = alpha;
    /* Wave U2-B: L2-resident wide-col short-row (hc_inject [4x8192], moe_shared_gate [1x2048]) at B <= 9 -> grid=(rows, B, 1)! */
    const bool fuse_hc4 = (mode == SCAR_QW4_RAW_ACT_HC4_CONTRACT);
    if (batch_size <= SCAR_QW4_SPEC_MAX_BATCH && qw4_raw_f16_use_1tg_row(eng, w, use_vec4, fuse_hc4)) {
        qw4_encode_raw_f16_1tg_row_dispatch(eng, enc, w, x_buf, x_off, y_buf, y_off, ep, batch_size);
        return;
    }
    const bool use_sgm = qw4_can_use_raw_f16_sgm(eng, w, batch_size);
    const uint32_t row_tgs    = scar_core_qw4_row_tgs_u32(w.rows, use_sgm ? SCAR_QW4_SGM_RAW_ROWS_PER_TG : SCAR_QW4_GEMM_ROWS_PER_TG);
    const uint32_t chunk_tm   = use_sgm ? (uint32_t)SCAR_QW4_SGM_RAW_TM : (uint32_t)SCAR_QW4_RAW_GEMM_TM;
    const uint32_t num_chunks = (batch_size + chunk_tm - 1u) / chunk_tm;
    [enc setComputePipelineState:(use_sgm ? eng->pso_raw_f16_gemm_sgm : eng->pso_raw_f16_gemm)];
    [enc setBuffer:w.buf offset:w.rel_off atIndex:0];
    [enc setBuffer:x_buf offset:x_off atIndex:1];
    [enc setBuffer:y_buf offset:y_off atIndex:2];
    [enc setBytes:&ep length:sizeof(ep) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(row_tgs, num_chunks, 1)
        threadsPerThreadgroup:MTLSizeMake(128u, 1, 1)];
}

SCAR_MTL_INTERNAL void qw4_encode_moe_shared_gate(
    ScarQw4MetalEngine* eng,
    id<MTLComputeCommandEncoder> enc,
    const Qw4MtlLayer& ly,
    id<MTLBuffer> norm_in,
    uint32_t batch_size,
    NSUInteger norm_in_off,
    NSUInteger sh_gate_off
) {
    if (ly.moe_has_shared != 0u && ly.moe_shared_gate.present) {
        qw4_encode_raw_f16_gemm(eng, enc, ly.moe_shared_gate, norm_in,
                                eng->d_moe_sh_gate, sh_gate_off, batch_size, 1u, SCAR_QW4_RAW_ACT_C1_LOGISTIC, 0u, 1.0f, norm_in_off);
    }
}

/* Encodes shared expert body ONLY (zero touch of d_moe_topk_w/ids/active_slots/pool_bufs -> 100% safe to overlap with CPU pread!). */
SCAR_MTL_INTERNAL void qw4_encode_moe_shared_body(
    ScarQw4MetalEngine* eng,
    id<MTLComputeCommandEncoder> enc,
    const Qw4MtlLayer& ly,
    id<MTLBuffer> norm_in,
    uint32_t batch_size,
    NSUInteger norm_in_off,
    NSUInteger sh_out_off
) {
    if (ly.moe_has_shared == 0u) return;
    const uint32_t gu_stride = 2u * ly.moe_sh_inter;
    qw4_encode_block_gemm(eng, enc, ly.moe_sh_mats[0], norm_in, norm_in_off, eng->d_moe_gu, 0u, batch_size, gu_stride);
    qw4_enc_barrier(enc);
    qw4_encode_block_gemm(eng, enc, ly.moe_sh_mats[1], norm_in, norm_in_off, eng->d_moe_gu,
                          (NSUInteger)((size_t)ly.moe_sh_inter * sizeof(float)), batch_size, gu_stride);
    qw4_enc_barrier(enc);
    /* Wave M5-C1: Fuse C^1 gated mul directly inside sh_down prep_tiles (0 d_moe_act DRAM traffic, -1 dispatch!) */
    qw4_encode_block_gemm(eng, enc, ly.moe_sh_mats[2], eng->d_moe_gu, 0u, eng->d_moe_sh_out, sh_out_off, batch_size, eng->info.d_model, true);
}

/* Wave M3 DRY: Single-source MoE calibration accumulation & Tsallis-1.5 Top-K router helpers shared by qw4_encode_moe_route & concurrent MoE. */
static void qw4_encode_moe_route_topk(
    ScarQw4MetalEngine* eng,
    id<MTLComputeCommandEncoder> enc,
    const Qw4MtlLayer& ly,
    uint32_t batch_size,
    NSUInteger topk_off,
    uint32_t K
) {
    ScarGpuMoeRouteParams mp = {};
    mp.d_model        = eng->info.d_model;
    mp.moe_inter      = ly.moe_inter;
    mp.num_experts    = ly.moe_num_experts;
    mp.top_k          = K;
    mp.has_shared     = ly.moe_has_shared;
    mp.norm_topk_prob = 1u;
    [enc setComputePipelineState:eng->pso_moe_route];
    [enc setBytes:&mp length:sizeof(mp) atIndex:0];
    [enc setBuffer:eng->d_moe_scores offset:0 atIndex:1];
    [enc setBuffer:eng->d_moe_topk_ids offset:topk_off atIndex:2];
    [enc setBuffer:eng->d_moe_topk_w offset:topk_off atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(batch_size, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(scar_metal_clamped_tg(eng->pso_moe_route, 32u), 1, 1)];
}

static void qw4_encode_moe_calib_accum(
    ScarQw4MetalEngine* eng,
    id<MTLComputeCommandEncoder> enc,
    const Qw4MtlLayer& ly,
    id<MTLBuffer> norm_in,
    NSUInteger norm_in_off,
    uint32_t batch_size,
    NSUInteger topk_off,
    uint32_t K
) {
    if (eng->d_cal_gu_me != nil && eng->d_cal_exp_me != nil && batch_size > 0u &&
        &ly >= eng->layers.data() && &ly < eng->layers.data() + eng->layers.size()) {
        const uint32_t l_idx   = (uint32_t)(&ly - eng->layers.data());
        const uint32_t D       = eng->info.d_model;
        const uint32_t E       = ly.moe_num_experts;
        const uint32_t max_de  = std::max(D, E);
        const NSUInteger c_tg  = scar_metal_clamped_tg_256(eng->pso_elem_op);
        const NSUInteger gu_off  = (NSUInteger)((size_t)l_idx * 2u * (size_t)D * sizeof(float));
        const NSUInteger exp_off = (NSUInteger)((size_t)l_idx * 2u * (size_t)std::max(E, 1u) * sizeof(float));
        ScarGpuQw4ElemParams cep = {};
        cep.dim        = D;
        cep.num_groups = E;
        cep.group_dim  = (norm_in == eng->d_batch_h_state) ? (eng->info.hc_count * D) : D;
        cep.mode       = SCAR_QW4_ELEM_MODE_CALIB_ACCUM;
        cep.aux0       = batch_size;
        cep.aux1       = K;
        [enc setComputePipelineState:eng->pso_elem_op];
        [enc setBytes:&cep length:sizeof(cep) atIndex:0];
        [enc setBuffer:norm_in offset:norm_in_off atIndex:1];
        [enc setBuffer:eng->d_moe_topk_w offset:topk_off atIndex:2];
        [enc setBuffer:eng->d_dummy offset:0 atIndex:3];
        [enc setBuffer:eng->d_cal_gu_me offset:gu_off atIndex:4];
        [enc setBuffer:eng->d_cal_exp_me offset:exp_off atIndex:5];
        [enc setBuffer:eng->d_moe_topk_ids offset:topk_off atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)max_de + c_tg - 1u) / c_tg, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(c_tg, 1, 1)];
    }
}

/* DRY single-source MoE router scores + Tsallis-1.5 Top-K encoder (shared by decode, indirect window & wave-LRU). */
SCAR_MTL_INTERNAL void qw4_encode_moe_route(
    ScarQw4MetalEngine* eng,
    id<MTLComputeCommandEncoder> enc,
    const Qw4MtlLayer& ly,
    id<MTLBuffer> norm_in,
    NSUInteger norm_in_off,
    uint32_t batch_size,
    NSUInteger topk_off,
    uint32_t K
) {
    qw4_encode_raw_f16_gemm(eng, enc, ly.moe_gate, norm_in, eng->d_moe_scores, 0u,
                            batch_size, ly.moe_num_experts, SCAR_QW4_RAW_ACT_NONE, 0u, 1.0f, norm_in_off);
    qw4_enc_barrier(enc);
    qw4_encode_moe_route_topk(eng, enc, ly, batch_size, topk_off, K);
    if (eng->d_cal_gu_me != nil && eng->d_cal_exp_me != nil) {
        qw4_enc_barrier(enc);
        qw4_encode_moe_calib_accum(eng, enc, ly, norm_in, norm_in_off, batch_size, topk_off, K);
    }
}

/* Wave M3/M4: 7-wave Full-ZC B=1 concurrent MoE Shared || Routed encoder (fused C^1 gate_mul; hides shared expert inside routed waves, 0 B extra VRAM!).
 * Shared intermediates use idle d_work_a/d_work_b and disjoint scratch slots [K, K+1] (guarded fail-closed against buffer lengths). */
static void qw4_encode_moe_decode_concurrent_layer(
    ScarQw4MetalEngine* eng,
    id<MTLComputeCommandEncoder> enc,
    const Qw4MtlLayer& ly,
    id<MTLBuffer> norm_in,
    uint32_t K
) {
    const uint32_t D = eng->info.d_model;
    const Qw4RoutedSlotCaps caps = qw4_layer_read_routed_caps(ly);
    Qw4GemvScratchOffs sh_o0 = {}, sh_o1 = {};
    const bool can_overlap =
        ([enc dispatchType] == MTLDispatchTypeConcurrent) &&
        (ly.moe_has_shared != 0u) &&
        (ly.moe_sh_inter > 0u) &&
        ((size_t)2u * (size_t)ly.moe_sh_inter * sizeof(float) <= (size_t)[eng->d_work_a length]) &&
        ((size_t)ly.moe_sh_inter * sizeof(float) <= (size_t)[eng->d_work_b length]) &&
        qw4_scratch_offs_for_slot(eng, K, &sh_o0) &&
        qw4_scratch_offs_for_slot(eng, K + 1u, &sh_o1);

    if (!can_overlap) {
        qw4_encode_moe_route(eng, enc, ly, norm_in, 0u, 1u, 0u, K);
        qw4_encode_moe_shared_gate(eng, enc, ly, norm_in);
        qw4_enc_barrier(enc);
        if (ly.moe_has_shared != 0u) {
            qw4_encode_moe_shared_body(eng, enc, ly, norm_in);
            qw4_enc_barrier(enc);
        }
        qw4_encode_moe_decode_wave(
            eng, enc, ly.moe_slab_buf, ly.moe_slab_rel_off,
            eng->d_dummy, eng->d_dummy, eng->d_dummy,
            ly.moe_slots_buf, eng->d_moe_topk_ids,
            D, ly.moe_inter, K, caps, norm_in, 0u);
        qw4_enc_barrier(enc);
        return;
    }

    const Qw4MtlMatSlot& sh_g = ly.moe_sh_mats[0];
    const Qw4MtlMatSlot& sh_u = ly.moe_sh_mats[1];
    const Qw4MtlMatSlot& sh_d = ly.moe_sh_mats[2];
    const NSUInteger sh_up_yoff = (NSUInteger)((size_t)ly.moe_sh_inter * sizeof(float));
    uint32_t nt_g = 1u, nt_u = 1u, nt_d = 1u;
    ScarGpuQw4ElemParams ep_g = sh_g.is_raw_f16 ? ScarGpuQw4ElemParams{} : qw4_make_standalone_gemv_ep(eng, sh_g, &nt_g);
    ScarGpuQw4ElemParams ep_u = sh_u.is_raw_f16 ? ScarGpuQw4ElemParams{} : qw4_make_standalone_gemv_ep(eng, sh_u, &nt_u);
    ScarGpuQw4ElemParams ep_d = sh_d.is_raw_f16 ? ScarGpuQw4ElemParams{} : qw4_make_standalone_gemv_ep(eng, sh_d, &nt_d);

    /* Wave 1: moe_gate || moe_shared_gate || sh_gate(raw or prep) || sh_up(raw or prep) */
    qw4_encode_raw_f16_gemv(eng, enc, ly.moe_gate, norm_in, eng->d_moe_scores, 0u, SCAR_QW4_RAW_ACT_NONE, 0u, 1.0f, 0u);
    qw4_encode_moe_shared_gate(eng, enc, ly, norm_in);
    if (sh_g.is_raw_f16) {
        qw4_encode_raw_f16_gemv(eng, enc, sh_g.as_raw_slot(), norm_in, eng->d_work_a, 0u, SCAR_QW4_RAW_ACT_NONE, 0u, 1.0f, 0u);
    } else {
        qw4_encode_standalone_prep_tiles(eng, enc, sh_g, norm_in, 0u, ep_g, nt_g, sh_o0);
    }
    if (sh_u.is_raw_f16) {
        qw4_encode_raw_f16_gemv(eng, enc, sh_u.as_raw_slot(), norm_in, eng->d_work_a, sh_up_yoff, SCAR_QW4_RAW_ACT_NONE, 0u, 1.0f, 0u);
    } else {
        qw4_encode_standalone_prep_tiles(eng, enc, sh_u, norm_in, 0u, ep_u, nt_u, sh_o1);
    }
    qw4_enc_barrier(enc);

    /* Wave 2: pso_moe_route || sh_gate.prep_scar || sh_up.prep_scar */
    qw4_encode_moe_route_topk(eng, enc, ly, 1u, 0u, K);
    if (!sh_g.is_raw_f16) qw4_encode_standalone_prep_scar(eng, enc, sh_g, ep_g, sh_o0);
    if (!sh_u.is_raw_f16) qw4_encode_standalone_prep_scar(eng, enc, sh_u, ep_u, sh_o1);
    qw4_enc_barrier(enc);

    /* Wave 3: routed_gu.prep_tiles || calib_accum || sh_gate.gemv || sh_up.gemv */
    ScarGpuBlockGemvParams dummy_gp = {};
    ScarGpuQw4ElemParams ep_rgu = {};
    ep_rgu.dim       = std::min<uint32_t>(eng->gemv_scratch_stride, std::max<uint32_t>(64u, (uint32_t)SCAR_ALIGN64_U64((uint64_t)D)));
    ep_rgu.group_dim = std::min<uint32_t>(eng->gemv_tile_stride, std::max(caps.max_tiles_gu, 1u));
    ep_rgu.mode      = 1u;
    ep_rgu.aux1      = 0u;
    ep_rgu.beta      = 1.0f;
    qw4_encode_prep_tiles_dispatch(
        eng, enc, dummy_gp, ly.moe_slab_buf, ly.moe_slab_rel_off, ly.moe_slots_buf, eng->d_moe_topk_ids,
        norm_in, 0u, ep_rgu, eng->d_dummy, eng->d_dummy, eng->d_dummy, eng->d_dummy, eng->d_dummy,
        caps.max_tiles_gu, K, 256u, caps.all_blk64_gu, false, 0u);
    qw4_encode_moe_calib_accum(eng, enc, ly, norm_in, 0u, 1u, 0u, K);
    bool sh_g_rep = false, sh_u_rep = false, rgu_rep = false, rdn_rep = false, sh_d_rep = false;
    if (!sh_g.is_raw_f16) sh_g_rep = qw4_encode_standalone_block_gemv(eng, enc, sh_g, eng->d_work_a, 0u, ep_g, sh_o0, true);
    if (!sh_u.is_raw_f16) sh_u_rep = qw4_encode_standalone_block_gemv(eng, enc, sh_u, eng->d_work_a, sh_up_yoff, ep_u, sh_o1, true);
    qw4_enc_barrier(enc);
    if (caps.max_scar_gu > 0u) {
        qw4_encode_prep_scar_dispatch(eng, enc, dummy_gp, ly.moe_slab_buf, ly.moe_slab_rel_off,
                                      ly.moe_slots_buf, eng->d_moe_topk_ids, ep_rgu, eng->d_dummy,
                                      eng->d_dummy, eng->d_dummy, eng->d_dummy, caps.max_scar_gu, K, false, 0u);
        qw4_enc_barrier(enc);
    }

    /* Wave 4: routed_gu.gemv || sh_gate.ind_repair || sh_up.ind_repair (0 extra barriers for sh_gate/sh_up repair!) */
    ep_rgu.aux1 = 2u * ly.moe_inter;
    rgu_rep = qw4_encode_block_gemv_dispatch(eng, enc, dummy_gp, ly.moe_slab_buf, ly.moe_slab_rel_off,
                                             ly.moe_slots_buf, eng->d_moe_topk_ids, eng->d_moe_gu, 0u, ep_rgu,
                                             eng->d_dummy, eng->d_dummy, eng->d_dummy,
                                             2u * ly.moe_inter, K, caps.fast_mask_gu, qw4_scratch_offs_zero(), true);
    if (sh_g_rep) qw4_encode_standalone_repair_indirect(eng, enc, sh_g, eng->d_work_a, 0u, ep_g, sh_o0);
    if (sh_u_rep) qw4_encode_standalone_repair_indirect(eng, enc, sh_u, eng->d_work_a, sh_up_yoff, ep_u, sh_o1);
    qw4_enc_barrier(enc);

    /* Wave 5 (Wave M4 compacted): routed_gu.ind_repair || sh_down(fused C^1 prep_tiles on d_work_a OR sh_act if raw_f16).
     * Never overlaps routed_dn.prep_tiles with routed_gu.ind_repair (avoids dual race on d_moe_gu & repair_ind[0]). */
    if (rgu_rep) {
        qw4_encode_block_gemv_repair_indirect(eng, enc, dummy_gp, ly.moe_slab_buf, ly.moe_slab_rel_off,
                                              ly.moe_slots_buf, eng->d_moe_topk_ids, eng->d_moe_gu, 0u, ep_rgu,
                                              eng->d_dummy, eng->d_dummy, eng->d_dummy);
    }
    if (sh_d.is_raw_f16) {
        qw4_encode_c1_gate_mul(eng, enc, eng->d_work_a, eng->d_work_b, ly.moe_sh_inter, 1u);
    } else {
        ep_d.aux0 |= SCAR_QW4_PREP_AUX0_C1_GATE_MUL_BIT;
        qw4_encode_standalone_prep_tiles(eng, enc, sh_d, eng->d_work_a, 0u, ep_d, nt_d, sh_o0);
        ep_d.aux0 = scar_core_qw4_prep_aux0_slot(ep_d.aux0);
    }
    qw4_enc_barrier(enc);

    /* Wave 6 (Wave M4 compacted): routed_dn.prep_tiles(fused C^1 on d_moe_gu!) || sh_down(prep_scar OR raw_f16_gemv) */
    ScarGpuQw4ElemParams ep_rdn = {};
    ep_rdn.dim       = std::min<uint32_t>(eng->gemv_scratch_stride, std::max<uint32_t>(64u, (uint32_t)SCAR_ALIGN64_U64((uint64_t)ly.moe_inter)));
    ep_rdn.group_dim = std::min<uint32_t>(eng->gemv_tile_stride, std::max(caps.max_tiles_dn, 1u));
    ep_rdn.mode      = 2u;
    ep_rdn.aux0      = SCAR_QW4_PREP_AUX0_C1_GATE_MUL_BIT;
    ep_rdn.aux1      = 2u * ly.moe_inter;
    ep_rdn.beta      = 1.0f;
    qw4_encode_prep_tiles_dispatch(
        eng, enc, dummy_gp, ly.moe_slab_buf, ly.moe_slab_rel_off, ly.moe_slots_buf, eng->d_moe_topk_ids,
        eng->d_moe_gu, 0u, ep_rdn, eng->d_dummy, eng->d_dummy, eng->d_dummy, eng->d_dummy, eng->d_dummy,
        caps.max_tiles_dn, K, 256u, caps.all_blk64_dn, false, 0u);
    ep_rdn.aux0 = 0u;
    if (sh_d.is_raw_f16) {
        qw4_encode_raw_f16_gemv(eng, enc, sh_d.as_raw_slot(), eng->d_work_b, eng->d_moe_sh_out, 0u, SCAR_QW4_RAW_ACT_NONE, 0u, 1.0f, 0u);
    } else {
        qw4_encode_standalone_prep_scar(eng, enc, sh_d, ep_d, sh_o0);
    }
    qw4_enc_barrier(enc);
    if (caps.max_scar_dn > 0u) {
        qw4_encode_prep_scar_dispatch(eng, enc, dummy_gp, ly.moe_slab_buf, ly.moe_slab_rel_off,
                                      ly.moe_slots_buf, eng->d_moe_topk_ids, ep_rdn, eng->d_dummy,
                                      eng->d_dummy, eng->d_dummy, eng->d_dummy, caps.max_scar_dn, K, false, 0u);
        qw4_enc_barrier(enc);
    }

    /* Wave 7 (was Wave 8): routed_dn.gemv || sh_down.gemv (+ trailing indirect repair wave if needed) */
    ep_rdn.aux1 = D;
    rdn_rep = qw4_encode_block_gemv_dispatch(eng, enc, dummy_gp, ly.moe_slab_buf, ly.moe_slab_rel_off,
                                             ly.moe_slots_buf, eng->d_moe_topk_ids, eng->d_moe_exp_out, 0u, ep_rdn,
                                             eng->d_dummy, eng->d_dummy, eng->d_dummy,
                                             D, K, caps.fast_mask_dn, qw4_scratch_offs_zero(), true);
    if (!sh_d.is_raw_f16) sh_d_rep = qw4_encode_standalone_block_gemv(eng, enc, sh_d, eng->d_moe_sh_out, 0u, ep_d, sh_o0, true);
    qw4_enc_barrier(enc);
    if (rdn_rep || sh_d_rep) {
        if (rdn_rep) {
            qw4_encode_block_gemv_repair_indirect(eng, enc, dummy_gp, ly.moe_slab_buf, ly.moe_slab_rel_off,
                                                  ly.moe_slots_buf, eng->d_moe_topk_ids, eng->d_moe_exp_out, 0u, ep_rdn,
                                                  eng->d_dummy, eng->d_dummy, eng->d_dummy);
        }
        if (sh_d_rep) qw4_encode_standalone_repair_indirect(eng, enc, sh_d, eng->d_moe_sh_out, 0u, ep_d, sh_o0);
        qw4_enc_barrier(enc);
    }
}

/* DRY single-source MoE weighted accumulate encoder (shared by decode, indirect window & wave-LRU). */
SCAR_MTL_INTERNAL void qw4_encode_moe_accum(
    ScarQw4MetalEngine* eng,
    id<MTLComputeCommandEncoder> enc,
    const Qw4MtlLayer& ly,
    uint32_t K_eff,
    uint32_t batch_size,
    bool use_decode_perm
) {
    const uint32_t D = eng->info.d_model;
    ScarGpuQw4ElemParams ep = {};
    ep.dim        = D;
    ep.num_groups = K_eff;
    ep.group_dim  = K_eff;
    ep.mode       = SCAR_QW4_ELEM_MODE_MOE_ACCUM;
    ep.aux0       = ly.moe_has_shared;
    ep.aux1       = (ly.moe_shared_gate.present ? 1u : 0u) | (use_decode_perm ? 2u : 0u);
    NSUInteger e_tg = scar_metal_clamped_tg_256(eng->pso_elem_op);
    [enc setComputePipelineState:eng->pso_elem_op];
    [enc setBytes:&ep length:sizeof(ep) atIndex:0];
    [enc setBuffer:eng->d_moe_exp_out offset:0 atIndex:1];
    [enc setBuffer:eng->d_moe_topk_w offset:0 atIndex:2];
    [enc setBuffer:eng->d_moe_sh_out offset:0 atIndex:3];
    [enc setBuffer:eng->d_sub_out offset:0 atIndex:4];
    [enc setBuffer:eng->d_moe_sh_gate offset:0 atIndex:5];
    [enc setBuffer:(use_decode_perm ? eng->d_moe_assign_dst[0] : eng->d_dummy) offset:0 atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)D + e_tg - 1u) / e_tg, batch_size, 1)
        threadsPerThreadgroup:MTLSizeMake(e_tg, 1, 1)];
}

/* DRY single-source residual add into h_state / d_batch_h_state (shared by all 5 attn/MoE decode & prefill sites). */
SCAR_MTL_INTERNAL void qw4_encode_res_add(
    ScarQw4MetalEngine* eng,
    id<MTLComputeCommandEncoder> enc,
    const Qw4MtlLayer& ly,
    id<MTLBuffer> out_h_buf,
    NSUInteger out_h_off,
    uint32_t batch_size
) {
    const uint32_t D = eng->info.d_model;
    ScarGpuQw4ElemParams ep = {};
    ep.dim        = D;
    ep.num_groups = eng->info.hc_count;
    ep.mode       = SCAR_QW4_ELEM_MODE_RES_ADD;
    ep.aux0       = ly.has_hc ? 1u : 0u;
    NSUInteger e_tg = scar_metal_clamped_tg_256(eng->pso_elem_op);
    [enc setComputePipelineState:eng->pso_elem_op];
    [enc setBytes:&ep length:sizeof(ep) atIndex:0];
    [enc setBuffer:eng->d_sub_out offset:0 atIndex:1];
    [enc setBuffer:(ly.has_hc ? eng->d_hc_inj : eng->d_dummy) offset:0 atIndex:2];
    [enc setBuffer:eng->d_dummy offset:0 atIndex:3];
    [enc setBuffer:out_h_buf offset:out_h_off atIndex:4];
    [enc setBuffer:eng->d_dummy offset:0 atIndex:5];
    [enc setBuffer:eng->d_dummy offset:0 atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)D + e_tg - 1u) / e_tg, batch_size, 1)
        threadsPerThreadgroup:MTLSizeMake(e_tg, 1, 1)];
}

/* Wave M4: Fused residual add into h_state + next HC 2^E RMSNorm directly into out_h_tmp (0 extra h_state read!). */
static void qw4_encode_res_add_hc_rms_2e(
    ScarQw4MetalEngine* eng,
    id<MTLComputeCommandEncoder> enc,
    const Qw4MtlLayer& ly,
    id<MTLBuffer> out_h_buf,
    NSUInteger out_h_off,
    const Qw4MtlRawSlot& next_hc_norm,
    id<MTLBuffer> out_h_tmp,
    uint32_t batch_size = 1u
) {
    const uint32_t D  = eng->info.d_model;
    const uint32_t hc = std::max(eng->info.hc_count, 1u);
    const int has_inj = ly.has_hc ? 1 : 0;
    const int has_w   = next_hc_norm.present ? 1 : 0;
    ScarGpuQw4ElemParams ep = {};
    ep.dim        = D;
    ep.num_groups = hc;
    ep.mode       = SCAR_QW4_ELEM_MODE_RES_ADD_HC_RMS_2E;
    ep.aux0       = scar_core_qw4_pack_res_hc_rms_aux0(has_inj, has_w);
    ep.aux1       = 1u; /* add_one_w = 1 matches hc_norm */
    [enc setComputePipelineState:eng->pso_elem_op];
    [enc setBytes:&ep length:sizeof(ep) atIndex:0];
    [enc setBuffer:eng->d_sub_out offset:0 atIndex:1];
    [enc setBuffer:(has_inj ? eng->d_hc_inj : eng->d_dummy) offset:0 atIndex:2];
    if (has_w) [enc setBuffer:next_hc_norm.buf offset:next_hc_norm.rel_off atIndex:3];
    else       [enc setBuffer:eng->d_dummy offset:0 atIndex:3];
    [enc setBuffer:out_h_buf offset:out_h_off atIndex:4];
    [enc setBuffer:out_h_tmp offset:0 atIndex:5];
    [enc setBuffer:eng->d_dummy offset:0 atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake(hc, batch_size, 1)
        threadsPerThreadgroup:MTLSizeMake(scar_metal_clamped_tg_256(eng->pso_elem_op), 1, 1)];
}

/* Advise POSIX_MADV_RANDOM strictly on page-aligned interior byte ranges of routed MoE slabs
 * that do NOT overlap any attached Zero-Copy bytesNoCopy window (never MADV_DONTNEED/MADV_FREE). */
static void qw4_madvise_routed_slabs_random(
    const ScarMetalZeroCopyFile* zc,
    const ScarMetalZcSpan* slab_ranges,
    size_t num_ranges
) {
    if (zc == nullptr || zc->mmap_ptr == nullptr || zc->page_sz == 0u || slab_ranges == nullptr || num_ranges == 0u) return;
    const size_t page_sz = zc->page_sz;
    uint8_t* base_u8 = static_cast<uint8_t*>(zc->mmap_ptr);
    for (size_t ri = 0u; ri < num_ranges; ++ri) {
        const ScarMetalZcSpan& r = slab_ranges[ri];
        if (r.len == 0u || r.off > zc->file_len || r.len > zc->file_len - r.off) continue;
        const size_t raw_end = r.off + r.len;
        if (r.off > SIZE_MAX - (page_sz - 1u)) continue;
        size_t s_start = ((r.off + page_sz - 1u) / page_sz) * page_sz;
        size_t s_end   = (raw_end / page_sz) * page_sz;
        if (s_end <= s_start) continue;

        /* Subtract all attached bytesNoCopy windows (sorted by increasing end_off) */
        size_t cur = s_start;
        for (const ScarMetalZcWindow& w : zc->windows) {
            if (w.end_off <= cur) continue;
            if (w.start_off >= s_end) break;
            if (w.start_off > cur) {
                const size_t adv_end = (w.start_off < s_end) ? w.start_off : s_end;
                if (adv_end > cur) {
                    (void)posix_madvise(static_cast<void*>(base_u8 + cur), adv_end - cur, POSIX_MADV_RANDOM);
                }
            }
            if (w.end_off >= s_end) {
                cur = s_end;
                break;
            }
            if (w.end_off > cur) cur = w.end_off;
        }
        if (cur < s_end) {
            (void)posix_madvise(static_cast<void*>(base_u8 + cur), s_end - cur, POSIX_MADV_RANDOM);
        }
    }
}

SCAR_MTL_INTERNAL void qw4_encode_rms_2e(
    ScarQw4MetalEngine* eng,
    id<MTLComputeCommandEncoder> enc,
    id<MTLBuffer> x_buf,
    const Qw4MtlRawSlot* w_opt,
    uint32_t num_groups,
    uint32_t group_dim,
    uint32_t per_group_w,
    uint32_t add_one_w,
    id<MTLBuffer> out_buf,
    NSUInteger x_off,
    uint32_t batch_size,
    NSUInteger out_off,
    uint32_t row_stride,
    uint32_t skip_rms,
    id<MTLBuffer> z_gate_opt
) {
    const int has_w = (w_opt != nullptr && w_opt->present) ? 1 : 0;
    ScarGpuQw4ElemParams ep = {};
    ep.dim        = group_dim;
    ep.num_groups = num_groups;
    ep.group_dim  = per_group_w;
    ep.mode       = SCAR_QW4_ELEM_MODE_RMS_2E;
    ep.aux0       = scar_core_qw4_pack_rms_aux0(has_w, skip_rms != 0u ? 1 : 0, z_gate_opt != nil ? 1 : 0, row_stride);
    ep.aux1       = add_one_w;
    [enc setComputePipelineState:eng->pso_elem_op];
    [enc setBytes:&ep length:sizeof(ep) atIndex:0];
    [enc setBuffer:x_buf offset:x_off atIndex:1];
    if (has_w != 0) [enc setBuffer:w_opt->buf offset:w_opt->rel_off atIndex:2];
    else            [enc setBuffer:eng->d_dummy offset:0 atIndex:2];
    [enc setBuffer:(z_gate_opt != nil ? z_gate_opt : eng->d_dummy) offset:0 atIndex:3];
    [enc setBuffer:out_buf offset:out_off atIndex:4];
    [enc setBuffer:eng->d_dummy offset:0 atIndex:5];
    [enc setBuffer:eng->d_dummy offset:0 atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake(num_groups, batch_size, 1)
        threadsPerThreadgroup:MTLSizeMake(scar_metal_clamped_tg_256(eng->pso_elem_op), 1, 1)];
}

/* Unified Qwen4MoeTextGatedResidual encoder for ALL 81 HC blocks (attn_hc, mlp_hc, and root FINAL_HC).
 * Supports both RAW_FP16 and SC2D_BLOB (HC-INT4) on hc_down / hc_up.
 * Wave M4: Optionally consumes pre-normed d_h_tmp (skip_hc_norm), fuses RAW_ACT+prep_tiles+prep_scar on SC2D hc_up,
 * and fuses HC4_CONTRACT + post_norm_opt (input_norm/post_attn_norm/final_norm) directly into out_mixed @ out_mixed_off. */
SCAR_MTL_INTERNAL void qw4_encode_hc_mix_input(
    ScarQw4MetalEngine* eng,
    id<MTLComputeCommandEncoder> enc,
    id<MTLBuffer> h_buf,
    NSUInteger h_off,
    const Qw4MtlRawSlot& hc_norm,
    const Qw4MtlMatSlot& hc_down,
    const Qw4MtlMatSlot& hc_up,
    const Qw4MtlRawSlot* hc_inject_opt,
    id<MTLBuffer> out_mixed,
    id<MTLBuffer> out_inj_opt,
    uint32_t batch_size,
    NSUInteger out_mixed_off,
    NSUInteger out_inj_off,
    const Qw4MtlRawSlot* post_norm_opt,
    bool skip_hc_norm
) {
    const uint32_t D = eng->info.d_model;
    const bool has_post_norm = (post_norm_opt != nullptr && post_norm_opt->present);
    const bool fuse_b1_hc4   = (batch_size == 1u) && hc_up.is_raw_f16 && (hc_up.rows == 4u * D);
    const bool fuse_up_act_prep =
        (batch_size == 1u) && !hc_down.is_raw_f16 && !hc_up.is_raw_f16 &&
        (hc_down.rows == hc_up.cols) &&
        (scar_core_qw4_can_fuse_hc_raw_act_prep(hc_up.cols, hc_up.gp.blocks_per_row,
                                                hc_up.gp.codec_mode, hc_up.gp.subflags2d) != 0) &&
        (eng->pso_hc_raw_act_prep != nil);

    if (!skip_hc_norm) {
        qw4_encode_rms_2e(eng, enc, h_buf, &hc_norm, 4u, D, 1u, 1u, eng->d_h_tmp, h_off, batch_size);
        qw4_enc_barrier(enc);
    }
    /* Wave M3: Dispatch hc_inject right after hc_norm so it executes concurrently with hc_down! */
    if (hc_inject_opt != nullptr && hc_inject_opt->present && out_inj_opt != nil) {
        qw4_encode_raw_f16_gemm(eng, enc, *hc_inject_opt, eng->d_h_tmp, out_inj_opt, out_inj_off, batch_size, 4u,
                                SCAR_QW4_RAW_ACT_TWO_C1_LOGISTIC, 1u, SCAR_QW4_HC4_MEAN_SCALE_F32);
    }
    if (hc_down.is_raw_f16) {
        qw4_encode_raw_f16_gemm(eng, enc, hc_down.as_raw_slot(), eng->d_h_tmp, eng->d_work_a, 0u, batch_size, hc_down.rows,
                                SCAR_QW4_RAW_ACT_C1_X_LOGISTIC, 1u, SCAR_QW4_HC4_MEAN_SCALE_F32);
    } else {
        qw4_encode_block_gemm(eng, enc, hc_down, eng->d_h_tmp, 0u, eng->d_work_a, 0u, batch_size, hc_down.rows);
        if (!fuse_up_act_prep) {
            qw4_enc_barrier(enc);
            ScarGpuQw4ElemParams ep_act = {};
            ep_act.dim   = hc_down.rows;
            ep_act.mode  = SCAR_QW4_ELEM_MODE_RAW_ACT;
            ep_act.aux0  = 1u;
            ep_act.aux1  = SCAR_QW4_RAW_ACT_C1_X_LOGISTIC;
            ep_act.alpha = SCAR_QW4_HC4_MEAN_SCALE_F32;
            NSUInteger a_tg = scar_metal_clamped_tg_256(eng->pso_elem_op);
            [enc setComputePipelineState:eng->pso_elem_op];
            [enc setBytes:&ep_act length:sizeof(ep_act) atIndex:0];
            [enc setBuffer:eng->d_work_a offset:0 atIndex:1];
            [enc setBuffer:eng->d_dummy  offset:0 atIndex:2];
            [enc setBuffer:eng->d_dummy  offset:0 atIndex:3];
            [enc setBuffer:eng->d_work_a offset:0 atIndex:4];
            [enc setBuffer:eng->d_dummy  offset:0 atIndex:5];
            [enc setBuffer:eng->d_dummy  offset:0 atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)hc_down.rows + a_tg - 1u) / a_tg, batch_size, 1)
                threadsPerThreadgroup:MTLSizeMake(a_tg, 1, 1)];
        }
    }
    qw4_enc_barrier(enc);
    if (fuse_b1_hc4) {
        if (has_post_norm) {
            qw4_encode_raw_f16_gemv(eng, enc, hc_up.as_raw_slot(), eng->d_work_a, eng->d_x_in, 0u,
                                    SCAR_QW4_RAW_ACT_HC4_CONTRACT, 0u, 1.0f, 0u, eng->d_h_tmp, 0u);
            qw4_enc_barrier(enc);
            qw4_encode_rms_2e(eng, enc, eng->d_x_in, post_norm_opt, 1u, D, 0u, 1u, out_mixed, 0u, 1u, out_mixed_off);
        } else {
            qw4_encode_raw_f16_gemv(eng, enc, hc_up.as_raw_slot(), eng->d_work_a, out_mixed, out_mixed_off,
                                    SCAR_QW4_RAW_ACT_HC4_CONTRACT, 0u, 1.0f, 0u, eng->d_h_tmp, 0u);
        }
    } else {
        if (fuse_up_act_prep) {
            ScarGpuQw4ElemParams ep_f = {};
            ep_f.aux0  = 1u;
            ep_f.aux1  = SCAR_QW4_RAW_ACT_C1_X_LOGISTIC;
            ep_f.alpha = SCAR_QW4_HC4_MEAN_SCALE_F32;
            [enc setComputePipelineState:eng->pso_hc_raw_act_prep];
            [enc setBytes:&hc_up.gp length:sizeof(hc_up.gp) atIndex:0];
            [enc setBuffer:hc_up.buf offset:hc_up.rel_off atIndex:1];
            [enc setBuffer:eng->d_work_a offset:0 atIndex:4];
            [enc setBuffer:eng->d_x_col_m offset:0 atIndex:6];
            [enc setBuffer:eng->d_x_col_e offset:0 atIndex:7];
            [enc setBuffer:eng->d_x_rot offset:0 atIndex:8];
            [enc setBuffer:eng->d_tile_e offset:0 atIndex:9];
            [enc setBytes:&ep_f length:sizeof(ep_f) atIndex:10];
            [enc setBuffer:eng->d_z_scar offset:0 atIndex:11];
            [enc setBuffer:eng->d_z_e offset:0 atIndex:12];
            [enc setBuffer:eng->d_gemv_repair_ind offset:0 atIndex:17];
            [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
            qw4_enc_barrier(enc);
            ScarGpuQw4ElemParams ep_up = qw4_make_standalone_gemv_ep(eng, hc_up, nullptr);
            (void)qw4_encode_standalone_block_gemv(eng, enc, hc_up, eng->d_work_c, 0u, ep_up);
        } else {
            qw4_encode_block_gemm(eng, enc, hc_up, eng->d_work_a, 0u, eng->d_work_c, 0u, batch_size, hc_up.rows);
        }
        qw4_enc_barrier(enc);
        if (has_post_norm) {
            ScarGpuQw4ElemParams ep = {};
            ep.dim  = D;
            ep.mode = SCAR_QW4_ELEM_MODE_HC4_CONTRACT_RMS_2E;
            ep.aux0 = 1u; /* has_w = 1 */
            ep.aux1 = 1u; /* add_one_w = 1 */
            [enc setComputePipelineState:eng->pso_elem_op];
            [enc setBytes:&ep length:sizeof(ep) atIndex:0];
            [enc setBuffer:eng->d_h_tmp offset:0 atIndex:1];
            [enc setBuffer:eng->d_work_c offset:0 atIndex:2];
            [enc setBuffer:post_norm_opt->buf offset:post_norm_opt->rel_off atIndex:3];
            [enc setBuffer:out_mixed offset:out_mixed_off atIndex:4];
            [enc setBuffer:eng->d_dummy offset:0 atIndex:5];
            [enc setBuffer:eng->d_dummy offset:0 atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(1u, batch_size, 1u)
                threadsPerThreadgroup:MTLSizeMake(scar_metal_clamped_tg_256(eng->pso_elem_op), 1, 1)];
        } else {
            ScarGpuQw4ElemParams ep = {};
            ep.dim        = D;
            ep.num_groups = 4u;
            ep.mode       = SCAR_QW4_ELEM_MODE_HC_CONTRACT;
            NSUInteger e_tg = scar_metal_clamped_tg_256(eng->pso_elem_op);
            [enc setComputePipelineState:eng->pso_elem_op];
            [enc setBytes:&ep length:sizeof(ep) atIndex:0];
            [enc setBuffer:eng->d_h_tmp offset:0 atIndex:1];
            [enc setBuffer:eng->d_work_c offset:0 atIndex:2];
            [enc setBuffer:eng->d_dummy offset:0 atIndex:3];
            [enc setBuffer:out_mixed offset:out_mixed_off atIndex:4];
            [enc setBuffer:eng->d_dummy offset:0 atIndex:5];
            [enc setBuffer:eng->d_dummy offset:0 atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)D + e_tg - 1u) / e_tg, batch_size, 1)
                threadsPerThreadgroup:MTLSizeMake(e_tg, 1, 1)];
        }
    }
    qw4_enc_barrier(enc);
}

struct Qw4MetalSharedCtx {
    id<MTLDevice>               device             = nil;
    id<MTLCommandQueue>         queue              = nil;
    id<MTLLibrary>              lib                  = nil;
    id<MTLComputePipelineState> pso_embed            = nil;
    id<MTLComputePipelineState> pso_raw_f16_embed    = nil;
    id<MTLComputePipelineState> pso_prep_tiles       = nil;
    id<MTLComputePipelineState> pso_prep_tiles_blk64 = nil;
    id<MTLComputePipelineState> pso_prep_scar           = nil;
    id<MTLComputePipelineState> pso_hc_raw_act_prep     = nil;
    id<MTLComputePipelineState> pso_block_gemv          = nil;
    id<MTLComputePipelineState> pso_block_gemv_i4        = nil;
    id<MTLComputePipelineState> pso_block_gemv_i4_scar   = nil;
    id<MTLComputePipelineState> pso_block_gemv_i4_scar_b4 = nil;
    id<MTLComputePipelineState> pso_block_gemv_i4_wide   = nil;
    id<MTLComputePipelineState> pso_block_gemv_e8h       = nil;
    id<MTLComputePipelineState> pso_block_gemv_jrace4   = nil;
    id<MTLComputePipelineState> pso_block_gemm                 = nil;
    id<MTLComputePipelineState> pso_block_gemm_i4_small_b      = nil;
    id<MTLComputePipelineState> pso_block_gemm_i4_scar_small_b = nil;
    id<MTLComputePipelineState> pso_block_gemm_e8h_small_b     = nil;
    id<MTLComputePipelineState> pso_block_gemm_jrace4_small_b  = nil;
    id<MTLComputePipelineState> pso_block_gemm_i4_sgm          = nil;
    id<MTLComputePipelineState> pso_block_gemm_i4_sgm_base     = nil;
    id<MTLComputePipelineState> pso_raw_f16_gemv         = nil;
    id<MTLComputePipelineState> pso_raw_f16_gemv_1tg_row = nil;
    id<MTLComputePipelineState> pso_raw_f16_gemm         = nil;
    id<MTLComputePipelineState> pso_raw_f16_gemm_sgm = nil;
    bool                        supports_sgm         = false;
    id<MTLComputePipelineState> pso_moe_route      = nil;
    id<MTLComputePipelineState> pso_moe_group_sort = nil;
    id<MTLComputePipelineState> pso_dn_conv        = nil;
    id<MTLComputePipelineState> pso_dn_conv_recur  = nil;
    id<MTLComputePipelineState> pso_dn_recur_batch = nil;
    id<MTLComputePipelineState> pso_scache_update        = nil;
    id<MTLComputePipelineState> pso_scache_biorth        = nil;
    id<MTLComputePipelineState> pso_scache_score_precomp = nil;
    id<MTLComputePipelineState> pso_scache_recall           = nil;
    id<MTLComputePipelineState> pso_scache_recall_chunk     = nil;
    id<MTLComputePipelineState> pso_scache_spec_q15_commit  = nil;
    id<MTLComputePipelineState> pso_engram_fuse    = nil;
    id<MTLComputePipelineState> pso_elem_op        = nil;
    id<MTLComputePipelineState> pso_sample_s1      = nil;
    id<MTLComputePipelineState> pso_sample_s2      = nil;
    id<MTLComputePipelineState> pso_sample_s3      = nil;
    id<MTLComputePipelineState> pso_uscar_query    = nil;
    bool                        ready              = false;
};

static const Qw4MetalSharedCtx* qw4_get_shared_metal_ctx(void) {
    static Qw4MetalSharedCtx* g_ctx = nullptr;
    static dispatch_once_t g_once;
    dispatch_once(&g_once, ^{
        @autoreleasepool {
            Qw4MetalSharedCtx* c = new (std::nothrow) Qw4MetalSharedCtx();
            if (c == nullptr) return;
            c->device = MTLCreateSystemDefaultDevice();
            if (c->device == nil) { delete c; return; }
            c->queue = [c->device newCommandQueue];
            if (c->queue == nil) { delete c; return; }
            const bool want_sgm = ([c->device supportsFamily:MTLGPUFamilyApple7] ? true : false);
            NSMutableArray<NSString*>* req = [NSMutableArray arrayWithObjects:
                @"k_qw4_embed_lookup",
                @"k_qw4_embed_lookup_raw_f16",
                @"k_qw4_gemv_prep_tiles",
                @"k_qw4_gemv_prep_tiles_blk64",
                @"k_qw4_gemv_prep_scar",
                @"k_qw4_hc_raw_act_prep_fused",
                @"k_qw4_block_gemv",
                @"k_qw4_block_gemv_i4",
                @"k_qw4_block_gemv_i4_scar",
                @"k_qw4_block_gemv_i4_scar_b4",
                @"k_qw4_block_gemv_i4_wide",
                @"k_qw4_block_gemv_e8h",
                @"k_qw4_block_gemv_jrace4",
                @"k_qw4_block_gemm",
                @"k_qw4_block_gemm_i4_small_b",
                @"k_qw4_block_gemm_i4_scar_small_b",
                @"k_qw4_block_gemm_e8h_small_b",
                @"k_qw4_block_gemm_jrace4_small_b",
                @"k_qw4_raw_f16_gemv",
                @"k_qw4_raw_f16_gemv_1tg_row",
                @"k_qw4_raw_f16_gemm",
                @"k_qw4_moe_route_tsallis15",
                @"k_qw4_moe_group_sort",
                @"k_qw4_deltanet_conv",
                @"k_qw4_deltanet_conv_recur_fused",
                @"k_qw4_deltanet_recur_batch",
                @"k_qw4_scache_mh_update",
                @"k_qw4_scache_mh_biorth_update",
                @"k_qw4_scache_score_precomp",
                @"k_qw4_scache_mh_recall",
                @"k_qw4_scache_mh_recall_chunk",
                @"k_qw4_scache_spec_q15_commit",
                @"k_qw4_engram_fuse",
                @"k_qw4_elem_op",
                @"k_qw4_tsallis15_stage1",
                @"k_qw4_tsallis15_stage2",
                @"k_qw4_tsallis15_stage3",
                @"k_uscar_v2_query_o1",
                nil];
            if (want_sgm) {
                [req addObject:@"k_qw4_block_gemm_i4_sgm"];
                [req addObject:@"k_qw4_block_gemm_i4_sgm_base"];
                [req addObject:@"k_qw4_raw_f16_gemm_sgm"];
            }
            c->lib = scar_metal_load_library_domain(
                c->device, (const void*)&scar_qw4_metal_anchor_symbol, "ScarQw4Metal", "scar_qw4", req);
            if (c->lib == nil) { delete c; return; }

            c->pso_embed            = scar_metal_make_pso_common(c->device, c->lib, "k_qw4_embed_lookup", "ScarQw4Metal");
            c->pso_raw_f16_embed    = scar_metal_make_pso_common(c->device, c->lib, "k_qw4_embed_lookup_raw_f16", "ScarQw4Metal");
            c->pso_prep_tiles       = scar_metal_make_pso_common(c->device, c->lib, "k_qw4_gemv_prep_tiles", "ScarQw4Metal");
            c->pso_prep_tiles_blk64 = scar_metal_make_pso_common(c->device, c->lib, "k_qw4_gemv_prep_tiles_blk64", "ScarQw4Metal");
            c->pso_prep_scar          = scar_metal_make_pso_common(c->device, c->lib, "k_qw4_gemv_prep_scar", "ScarQw4Metal");
            c->pso_hc_raw_act_prep    = scar_metal_make_pso_common(c->device, c->lib, "k_qw4_hc_raw_act_prep_fused", "ScarQw4Metal");
            c->pso_block_gemv         = scar_metal_make_pso_common(c->device, c->lib, "k_qw4_block_gemv", "ScarQw4Metal");
            c->pso_block_gemv_i4         = scar_metal_make_pso_common(c->device, c->lib, "k_qw4_block_gemv_i4", "ScarQw4Metal");
            c->pso_block_gemv_i4_scar    = scar_metal_make_pso_common(c->device, c->lib, "k_qw4_block_gemv_i4_scar", "ScarQw4Metal");
            c->pso_block_gemv_i4_scar_b4 = scar_metal_make_pso_common(c->device, c->lib, "k_qw4_block_gemv_i4_scar_b4", "ScarQw4Metal");
            c->pso_block_gemv_i4_wide    = scar_metal_make_pso_common(c->device, c->lib, "k_qw4_block_gemv_i4_wide", "ScarQw4Metal");
            c->pso_block_gemv_e8h        = scar_metal_make_pso_common(c->device, c->lib, "k_qw4_block_gemv_e8h", "ScarQw4Metal");
            c->pso_block_gemv_jrace4  = scar_metal_make_pso_common(c->device, c->lib, "k_qw4_block_gemv_jrace4", "ScarQw4Metal");
            c->pso_block_gemm                = scar_metal_make_pso_common(c->device, c->lib, "k_qw4_block_gemm", "ScarQw4Metal");
            c->pso_block_gemm_i4_small_b      = scar_metal_make_pso_common(c->device, c->lib, "k_qw4_block_gemm_i4_small_b", "ScarQw4Metal");
            c->pso_block_gemm_i4_scar_small_b = scar_metal_make_pso_common(c->device, c->lib, "k_qw4_block_gemm_i4_scar_small_b", "ScarQw4Metal");
            c->pso_block_gemm_e8h_small_b     = scar_metal_make_pso_common(c->device, c->lib, "k_qw4_block_gemm_e8h_small_b", "ScarQw4Metal");
            c->pso_block_gemm_jrace4_small_b  = scar_metal_make_pso_common(c->device, c->lib, "k_qw4_block_gemm_jrace4_small_b", "ScarQw4Metal");
            c->pso_raw_f16_gemv         = scar_metal_make_pso_common(c->device, c->lib, "k_qw4_raw_f16_gemv", "ScarQw4Metal");
            c->pso_raw_f16_gemv_1tg_row = scar_metal_make_pso_common(c->device, c->lib, "k_qw4_raw_f16_gemv_1tg_row", "ScarQw4Metal");
            c->pso_raw_f16_gemm         = scar_metal_make_pso_common(c->device, c->lib, "k_qw4_raw_f16_gemm", "ScarQw4Metal");
            if (want_sgm) {
                id<MTLComputePipelineState> p_i4  = scar_metal_make_pso_common(c->device, c->lib, "k_qw4_block_gemm_i4_sgm", "ScarQw4Metal");
                id<MTLComputePipelineState> p_i4b = scar_metal_make_pso_common(c->device, c->lib, "k_qw4_block_gemm_i4_sgm_base", "ScarQw4Metal");
                id<MTLComputePipelineState> p_f16 = scar_metal_make_pso_common(c->device, c->lib, "k_qw4_raw_f16_gemm_sgm", "ScarQw4Metal");
                if (p_i4 != nil && p_i4b != nil && p_f16 != nil &&
                    p_i4.threadExecutionWidth == 32u && p_i4.maxTotalThreadsPerThreadgroup >= 128u &&
                    p_i4b.threadExecutionWidth == 32u && p_i4b.maxTotalThreadsPerThreadgroup >= 128u &&
                    p_f16.threadExecutionWidth == 32u && p_f16.maxTotalThreadsPerThreadgroup >= 128u) {
                    c->pso_block_gemm_i4_sgm      = p_i4;
                    c->pso_block_gemm_i4_sgm_base = p_i4b;
                    c->pso_raw_f16_gemm_sgm       = p_f16;
                    c->supports_sgm               = true;
                }
            }
            c->pso_moe_route      = scar_metal_make_pso_common(c->device, c->lib, "k_qw4_moe_route_tsallis15", "ScarQw4Metal");
            c->pso_moe_group_sort = scar_metal_make_pso_common(c->device, c->lib, "k_qw4_moe_group_sort", "ScarQw4Metal");
            c->pso_dn_conv        = scar_metal_make_pso_common(c->device, c->lib, "k_qw4_deltanet_conv", "ScarQw4Metal");
            c->pso_dn_conv_recur  = scar_metal_make_pso_common(c->device, c->lib, "k_qw4_deltanet_conv_recur_fused", "ScarQw4Metal");
            c->pso_dn_recur_batch = scar_metal_make_pso_common(c->device, c->lib, "k_qw4_deltanet_recur_batch", "ScarQw4Metal");
            c->pso_scache_update        = scar_metal_make_pso_common(c->device, c->lib, "k_qw4_scache_mh_update", "ScarQw4Metal");
            c->pso_scache_biorth        = scar_metal_make_pso_common(c->device, c->lib, "k_qw4_scache_mh_biorth_update", "ScarQw4Metal");
            c->pso_scache_score_precomp = scar_metal_make_pso_common(c->device, c->lib, "k_qw4_scache_score_precomp", "ScarQw4Metal");
            c->pso_scache_recall           = scar_metal_make_pso_common(c->device, c->lib, "k_qw4_scache_mh_recall", "ScarQw4Metal");
            c->pso_scache_recall_chunk     = scar_metal_make_pso_common(c->device, c->lib, "k_qw4_scache_mh_recall_chunk", "ScarQw4Metal");
            c->pso_scache_spec_q15_commit  = scar_metal_make_pso_common(c->device, c->lib, "k_qw4_scache_spec_q15_commit", "ScarQw4Metal");
            c->pso_engram_fuse    = scar_metal_make_pso_common(c->device, c->lib, "k_qw4_engram_fuse", "ScarQw4Metal");
            c->pso_elem_op        = scar_metal_make_pso_common(c->device, c->lib, "k_qw4_elem_op", "ScarQw4Metal");
            c->pso_sample_s1      = scar_metal_make_pso_common(c->device, c->lib, "k_qw4_tsallis15_stage1", "ScarQw4Metal");
            c->pso_sample_s2      = scar_metal_make_pso_common(c->device, c->lib, "k_qw4_tsallis15_stage2", "ScarQw4Metal");
            c->pso_sample_s3      = scar_metal_make_pso_common(c->device, c->lib, "k_qw4_tsallis15_stage3", "ScarQw4Metal");
            c->pso_uscar_query    = scar_metal_make_pso_common(c->device, c->lib, "k_uscar_v2_query_o1", "ScarQw4Metal");

            if (!c->pso_embed || !c->pso_raw_f16_embed || !c->pso_prep_tiles || !c->pso_prep_tiles_blk64 || !c->pso_prep_scar || !c->pso_hc_raw_act_prep ||
                c->pso_hc_raw_act_prep.maxTotalThreadsPerThreadgroup < 128u ||
                c->pso_hc_raw_act_prep.threadExecutionWidth != 32u || !c->pso_block_gemv ||
                !c->pso_block_gemv_i4 || !c->pso_block_gemv_i4_scar || !c->pso_block_gemv_i4_scar_b4 || !c->pso_block_gemv_i4_wide || !c->pso_block_gemv_e8h || !c->pso_block_gemv_jrace4 ||
                c->pso_block_gemv_i4.maxTotalThreadsPerThreadgroup < 128u ||
                c->pso_block_gemv_i4.threadExecutionWidth != 32u ||
                c->pso_block_gemv_i4_scar.maxTotalThreadsPerThreadgroup < 128u ||
                c->pso_block_gemv_i4_scar.threadExecutionWidth != 32u ||
                c->pso_block_gemv_i4_scar_b4.maxTotalThreadsPerThreadgroup < 128u ||
                c->pso_block_gemv_i4_scar_b4.threadExecutionWidth != 32u ||
                c->pso_block_gemv_i4_wide.maxTotalThreadsPerThreadgroup < 128u ||
                c->pso_block_gemv_i4_wide.threadExecutionWidth != 32u ||
                c->pso_block_gemv_e8h.maxTotalThreadsPerThreadgroup < 128u ||
                c->pso_block_gemv_e8h.threadExecutionWidth != 32u ||
                c->pso_block_gemv_jrace4.maxTotalThreadsPerThreadgroup < 128u ||
                c->pso_block_gemv_jrace4.threadExecutionWidth != 32u ||
                !c->pso_block_gemm ||
                !c->pso_block_gemm_i4_small_b || !c->pso_block_gemm_i4_scar_small_b ||
                !c->pso_block_gemm_e8h_small_b || !c->pso_block_gemm_jrace4_small_b ||
                c->pso_block_gemm_i4_small_b.maxTotalThreadsPerThreadgroup < 128u ||
                c->pso_block_gemm_i4_small_b.threadExecutionWidth != 32u ||
                c->pso_block_gemm_i4_scar_small_b.maxTotalThreadsPerThreadgroup < 128u ||
                c->pso_block_gemm_i4_scar_small_b.threadExecutionWidth != 32u ||
                c->pso_block_gemm_e8h_small_b.maxTotalThreadsPerThreadgroup < 128u ||
                c->pso_block_gemm_e8h_small_b.threadExecutionWidth != 32u ||
                c->pso_block_gemm_jrace4_small_b.maxTotalThreadsPerThreadgroup < 128u ||
                c->pso_block_gemm_jrace4_small_b.threadExecutionWidth != 32u ||
                !c->pso_raw_f16_gemv || !c->pso_raw_f16_gemv_1tg_row ||
                c->pso_raw_f16_gemv_1tg_row.maxTotalThreadsPerThreadgroup < 256u ||
                c->pso_raw_f16_gemv_1tg_row.threadExecutionWidth != 32u || !c->pso_raw_f16_gemm ||
                !c->pso_moe_route || c->pso_moe_route.maxTotalThreadsPerThreadgroup < 32u ||
                c->pso_moe_route.threadExecutionWidth != 32u ||
                !c->pso_moe_group_sort || !c->pso_dn_conv || !c->pso_dn_conv_recur ||
                c->pso_dn_conv_recur.maxTotalThreadsPerThreadgroup < 128u ||
                c->pso_dn_conv_recur.threadExecutionWidth != 32u ||
                !c->pso_dn_recur_batch || !c->pso_scache_update || !c->pso_scache_biorth || !c->pso_scache_score_precomp || !c->pso_scache_recall || !c->pso_scache_recall_chunk ||
                !c->pso_scache_spec_q15_commit ||
                !c->pso_engram_fuse || !c->pso_elem_op ||
                c->pso_elem_op.maxTotalThreadsPerThreadgroup < 256u ||
                !c->pso_sample_s1 || !c->pso_sample_s2 ||
                !c->pso_sample_s3 || !c->pso_uscar_query) {
                delete c;
                return;
            }
            c->ready = true;
            g_ctx = c;
        }
    });
    return (g_ctx != nullptr && g_ctx->ready) ? g_ctx : nullptr;
}

static int qw4_load_psos(ScarQw4MetalEngine* eng) {
    const Qw4MetalSharedCtx* c = qw4_get_shared_metal_ctx();
    if (c == nullptr) return -1;
    eng->device             = c->device;
    eng->queue              = c->queue;
    eng->lib                = c->lib;
    eng->pso_embed            = c->pso_embed;
    eng->pso_raw_f16_embed    = c->pso_raw_f16_embed;
    eng->pso_prep_tiles       = c->pso_prep_tiles;
    eng->pso_prep_tiles_blk64 = c->pso_prep_tiles_blk64;
    eng->pso_prep_scar           = c->pso_prep_scar;
    eng->pso_hc_raw_act_prep     = c->pso_hc_raw_act_prep;
    eng->pso_block_gemv          = c->pso_block_gemv;
    eng->pso_block_gemv_i4         = c->pso_block_gemv_i4;
    eng->pso_block_gemv_i4_scar    = c->pso_block_gemv_i4_scar;
    eng->pso_block_gemv_i4_scar_b4 = c->pso_block_gemv_i4_scar_b4;
    eng->pso_block_gemv_i4_wide    = c->pso_block_gemv_i4_wide;
    eng->pso_block_gemv_e8h        = c->pso_block_gemv_e8h;
    eng->pso_block_gemv_jrace4   = c->pso_block_gemv_jrace4;
    eng->pso_block_gemm                 = c->pso_block_gemm;
    eng->pso_block_gemm_i4_small_b      = c->pso_block_gemm_i4_small_b;
    eng->pso_block_gemm_i4_scar_small_b = c->pso_block_gemm_i4_scar_small_b;
    eng->pso_block_gemm_e8h_small_b     = c->pso_block_gemm_e8h_small_b;
    eng->pso_block_gemm_jrace4_small_b  = c->pso_block_gemm_jrace4_small_b;
    eng->pso_block_gemm_i4_sgm          = c->pso_block_gemm_i4_sgm;
    eng->pso_block_gemm_i4_sgm_base     = c->pso_block_gemm_i4_sgm_base;
    eng->pso_raw_f16_gemv         = c->pso_raw_f16_gemv;
    eng->pso_raw_f16_gemv_1tg_row = c->pso_raw_f16_gemv_1tg_row;
    eng->pso_raw_f16_gemm         = c->pso_raw_f16_gemm;
    eng->pso_raw_f16_gemm_sgm = c->pso_raw_f16_gemm_sgm;
    eng->supports_sgm         = c->supports_sgm;
    eng->pso_moe_route      = c->pso_moe_route;
    eng->pso_moe_group_sort = c->pso_moe_group_sort;
    eng->pso_dn_conv        = c->pso_dn_conv;
    eng->pso_dn_conv_recur  = c->pso_dn_conv_recur;
    eng->pso_dn_recur_batch = c->pso_dn_recur_batch;
    eng->pso_scache_update        = c->pso_scache_update;
    eng->pso_scache_biorth        = c->pso_scache_biorth;
    eng->pso_scache_score_precomp = c->pso_scache_score_precomp;
    eng->pso_scache_recall           = c->pso_scache_recall;
    eng->pso_scache_recall_chunk     = c->pso_scache_recall_chunk;
    eng->pso_scache_spec_q15_commit  = c->pso_scache_spec_q15_commit;
    eng->pso_engram_fuse    = c->pso_engram_fuse;
    eng->pso_elem_op        = c->pso_elem_op;
    eng->pso_sample_s1      = c->pso_sample_s1;
    eng->pso_sample_s2      = c->pso_sample_s2;
    eng->pso_sample_s3      = c->pso_sample_s3;
    eng->pso_uscar_query    = c->pso_uscar_query;
    return 0;
}

extern "C" {

int scar_qw4_metal_is_available(void) {
    return scar_metal_probe_device_available();
}

int scar_qw4_metal_block_gemv_f32(
    const ScarBlockViewV6* view,
    const float* in_x,
    float* out_y
) {
    if (view == nullptr || in_x == nullptr || out_y == nullptr || view->base_ptr == nullptr) return -1;
    ScarGpuBlockGemvParams gp;
    if (scar_qw4_build_block_gemv_params(view, &gp) != 0) return -1;
    if (scar_byte_ranges_overlap(in_x, (size_t)gp.cols * sizeof(float), out_y, (size_t)gp.rows * sizeof(float))) {
        return -1;
    }

    int rc = -1;
    @autoreleasepool {
        ScarQw4MetalEngine tmp;
        if (qw4_load_psos(&tmp) != 0) return -1;
        id<MTLDevice> dev = tmp.device;
        id<MTLCommandQueue> q = tmp.queue;

        uint32_t padded_cols = gp.blocks_per_row << 6;
        uint32_t n_tiles = qw4_gemv_num_tiles(gp);
        tmp.gemv_scratch_stride = padded_cols;
        tmp.gemv_tile_stride    = n_tiles;

        MTLResourceOptions shr = MTLResourceStorageModeShared;
        id<MTLBuffer> b_blob = [dev newBufferWithBytes:view->base_ptr length:(NSUInteger)view->byte_len options:shr];
        id<MTLBuffer> b_x    = [dev newBufferWithBytes:in_x length:(NSUInteger)((size_t)gp.cols * sizeof(float)) options:shr];
        id<MTLBuffer> b_y    = [dev newBufferWithLength:(NSUInteger)((size_t)gp.rows * sizeof(float)) options:shr];
        if (!qw4_metal_alloc_sci_luts(&tmp)) {
            return -1;
        }
        size_t x_rot_bytes = 0u;
        const size_t x_rot_planes = (size_t)(1u + scar_core_sci2d_twisted_extra_planes(gp.codec_mode));
        if (scar_checked_mul3_sz(x_rot_planes, (size_t)padded_cols, sizeof(float), &x_rot_bytes) != 0) return -1;
        tmp.d_x_col_m = [dev newBufferWithLength:(NSUInteger)((size_t)padded_cols * sizeof(float)) options:shr];
        tmp.d_x_col_e = [dev newBufferWithLength:(NSUInteger)((size_t)padded_cols * sizeof(int32_t)) options:shr];
        tmp.d_x_rot   = [dev newBufferWithLength:(NSUInteger)x_rot_bytes options:shr];
        tmp.d_tile_e  = [dev newBufferWithLength:(NSUInteger)((size_t)n_tiles * sizeof(int32_t)) options:shr];
        tmp.d_z_scar  = [dev newBufferWithLength:64u * sizeof(float) options:shr];
        tmp.d_z_e     = [dev newBufferWithLength:64u * sizeof(int32_t) options:shr];

        if (!b_blob || !b_x || !b_y ||
            !tmp.d_x_col_m || !tmp.d_x_col_e || !tmp.d_x_rot || !tmp.d_tile_e ||
            !tmp.d_z_scar || !tmp.d_z_e) {
            return -1;
        }

        Qw4MtlMatSlot mat;
        mat.present = true;
        mat.buf     = b_blob;
        mat.rel_off = 0u;
        mat.gp      = gp;
        mat.rows    = gp.rows;
        mat.cols    = gp.cols;

        id<MTLCommandBuffer> cmd = [q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        qw4_encode_block_gemv(&tmp, enc, mat, b_x, 0u, b_y, 0u);
        [enc endEncoding];
        if (scar_metal_commit_and_wait_common(cmd, -1) == 0) {
            memcpy(out_y, [b_y contents], (size_t)gp.rows * sizeof(float));
            rc = 0;
        }
    }
    return rc;
}

static bool qw4_metal_refresh_uscar_state(ScarQw4MetalEngine* eng);

/* Single-source 16 KiB-aligned F_NOCACHE pread window helper shared by open-time FP16 validation & embed_host_pread. */
static int qw4_metal_pread_aligned_window(
    int fd,
    uint64_t file_len,
    uint64_t byte_off,
    size_t req_len,
    uint8_t* stage_buf,
    size_t stage_cap,
    size_t* out_lead,
    size_t* out_avail
) {
    if (fd < 0 || stage_buf == nullptr || stage_cap == 0u || req_len == 0u ||
        out_lead == nullptr || out_avail == nullptr || byte_off >= file_len) {
        return -1;
    }
    const uint64_t k_io_align = (uint64_t)SCAR_QW4_ENGRAM_IO_PAGE_BYTES;
    const uint64_t k_io_mask  = k_io_align - 1ULL;
    const uint64_t off_al     = byte_off & ~k_io_mask;
    const size_t   lead       = (size_t)(byte_off - off_al);
    if (lead >= stage_cap) return -1;
    const size_t   want_step  = std::min(req_len, stage_cap - lead);
    uint64_t want_al = 0ULL;
    if (scar_checked_align_pow2_u64((uint64_t)lead + (uint64_t)want_step, k_io_align, &want_al) != 0) return -1;
    const uint64_t file_avail = file_len - off_al;
    const size_t   rlen       = (size_t)std::min(want_al, std::min(file_avail, (uint64_t)stage_cap));
    if (rlen <= lead) return -1;
    if (scar_pread_exact_fd(fd, stage_buf, rlen, off_al, file_len) != 0) return -1;
    *out_lead  = lead;
    *out_avail = std::min(req_len, rlen - lead);
    return 0;
}

int scar_qw4_metal_open(
    const char* qw4_path,
    const char* engram_path_opt,
    const char* bpe_path_opt,
    const char* uscar_path_opt,
    const ScarQw4EngineConfig* cfg_opt,
    ScarQw4MetalEngine** out_eng
) {
    if (out_eng == nullptr) return -1;
    *out_eng = nullptr;
    if (qw4_path == nullptr || qw4_path[0] == '\0') return -1;
    if (scar_core_v1_enabled() != scar_runtime_v1_enabled()) return -1;
    ScarQw4EngineConfig cfg;
    if (scar_qw4_validate_engine_config(cfg_opt, &cfg) != 0) return -1;

    ScarQw4MetalEngine* eng = new (std::nothrow) ScarQw4MetalEngine();
    if (eng == nullptr) return -1;
    eng->cfg = cfg;

    @autoreleasepool {
        if (qw4_load_psos(eng) != 0) goto fail;

        /* 1. Multi-window Zero-Copy mmap of SCARQW41 (Full ZC vs Auto/Forced Budgeted MoE Expert LRU Mode) */
        if (scar_metal_zc_mmap_open(qw4_path, false, &eng->qw4_zc) != 0) goto fail;
        if (scar_qw4_view_bind(static_cast<const uint8_t*>(eng->qw4_zc.mmap_ptr),
                               eng->qw4_zc.file_len, cfg.verify_crc ? 1 : 0, &eng->qw4_view) != 0) {
            goto fail;
        }
        const ScarQw4HeaderV1* h = &eng->qw4_view.hdr;
        if (h->num_layers == 0u || h->d_model == 0u || (h->d_model & 63u) != 0u || h->vocab_size == 0u) {
            goto fail;
        }

        /* Pass 1 (header-only scan, zero double scar_block_view_v6_bind & zero double scar_qw4_validate_moe_slab):
         * Collect all_spans (Full ZC), non_routed_spans (dense + shared experts only for LRU Mode),
         * cached validated LayerMoESlab headers, and uniform 64B-aligned routed expert-pair slot_stride. */
        const uint8_t* base_u8 = static_cast<const uint8_t*>(eng->qw4_zc.mmap_ptr);
        std::vector<ScarMetalZcSpan> all_spans;
        std::vector<ScarMetalZcSpan> non_routed_spans;
        std::vector<ScarMetalZcSpan> routed_slab_spans;
        std::vector<ScarMoeSlabHeaderV1> pass1_slab_hdrs(h->num_layers);
        std::vector<uint8_t> pass1_slab_valid(h->num_layers, 0u);
        all_spans.reserve(h->num_descriptors);
        non_routed_spans.reserve(h->num_descriptors);
        uint32_t moe_slab_count  = 0u;
        uint64_t max_slot_stride = 0ULL;
        uint64_t max_slab_bytes  = 0ULL;
        bool     pass1_has_embed            = false;
        bool     pass1_embed_is_raw_f16     = false;
        bool     pass1_has_separate_lm_head = false;
        size_t   pass1_embed_off            = 0u;
        size_t   pass1_embed_len            = 0u;

        for (uint32_t i = 0u; i < h->num_descriptors; ++i) {
            ScarQw4TensorDescV1 td;
            if (scar_qw4_view_get_desc(&eng->qw4_view, i, &td) != 0) goto fail;
            if (td.tensor_id != scar_qw4_make_tensor_id(td.layer_idx, td.sub_id)) goto fail;
            if (td.byte_len == 0u) continue;
            const size_t off  = (size_t)td.byte_offset;
            const size_t blen = (size_t)td.byte_len;

            if (td.layer_idx == 0xFFFFFFFFu && td.sub_id == SCAR_QW4_SUB_EMBED_TOKENS) {
                if (pass1_has_embed) goto fail; /* duplicate EMBED_TOKENS descriptor */
                pass1_has_embed        = true;
                pass1_embed_is_raw_f16 = (td.kind == SCAR_QW4_TKIND_RAW_FP16);
                pass1_embed_off        = off;
                pass1_embed_len        = blen;
                continue; /* Defer adding embed_tokens span until use_embed_host_pread is resolved! */
            }
            all_spans.push_back({off, blen});
            if (td.layer_idx == 0xFFFFFFFFu && td.sub_id == SCAR_QW4_SUB_LM_HEAD) {
                pass1_has_separate_lm_head = true;
            }

            if (td.layer_idx < h->num_layers &&
                td.sub_id == SCAR_QW4_SUB_MOE_SLAB &&
                td.kind == SCAR_QW4_TKIND_LAYER_MOE_SLAB) {
                if (pass1_slab_valid[td.layer_idx] != 0u) goto fail; /* duplicate slab descriptor */
                ScarMoeSlabHeaderV1 sh_hdr;
                if (scar_qw4_validate_moe_slab(base_u8 + off, blen, &sh_hdr) != 0) goto fail;
                if (sh_hdr.num_experts == 0u || sh_hdr.num_experts != h->num_experts) goto fail;
                pass1_slab_hdrs[td.layer_idx]  = sh_hdr;
                pass1_slab_valid[td.layer_idx] = 1u;
                moe_slab_count++;
                if ((uint64_t)blen > max_slab_bytes) max_slab_bytes = (uint64_t)blen;
                routed_slab_spans.push_back({off, blen});

                std::vector<uint32_t> gu_lens(sh_hdr.num_experts, 0u);
                std::vector<uint32_t> dn_lens(sh_hdr.num_experts, 0u);
                const uint8_t* ep_tbl = base_u8 + off + sh_hdr.entries_offset;
                for (uint32_t ei = 0u; ei < sh_hdr.num_entries; ++ei) {
                    ScarMoeExpertEntry ent;
                    memcpy(&ent, ep_tbl + (size_t)ei * sizeof(ent), sizeof(ent));
                    if (ent.proj_kind == 0u && ent.expert_id < sh_hdr.num_experts) {
                        gu_lens[ent.expert_id] = ent.byte_len;
                    } else if (ent.proj_kind == 1u && ent.expert_id < sh_hdr.num_experts) {
                        dn_lens[ent.expert_id] = ent.byte_len;
                    } else if (sh_hdr.has_shared && ent.proj_kind >= 2u && ent.proj_kind <= 4u) {
                        if (ent.byte_len == 0u || (size_t)ent.rel_offset > blen ||
                            (size_t)ent.byte_len > blen - (size_t)ent.rel_offset ||
                            off > eng->qw4_zc.file_len - (size_t)ent.rel_offset) {
                            goto fail;
                        }
                        non_routed_spans.push_back({off + (size_t)ent.rel_offset, (size_t)ent.byte_len});
                    }
                }
                for (uint32_t e = 0u; e < sh_hdr.num_experts; ++e) {
                    if (gu_lens[e] == 0u || dn_lens[e] == 0u) goto fail;
                    uint64_t a_gu = 0ULL, a_dn = 0ULL, pair_sz = 0ULL;
                    if (scar_checked_align_pow2_u64((uint64_t)gu_lens[e], 64ULL, &a_gu) != 0 ||
                        scar_checked_align_pow2_u64((uint64_t)dn_lens[e], 64ULL, &a_dn) != 0) {
                        goto fail;
                    }
                    pair_sz = a_gu;
                    if (scar_checked_add_u64(&pair_sz, a_dn) != 0) {
                        goto fail;
                    }
                    if (pair_sz > max_slot_stride) max_slot_stride = pair_sz;
                }
            } else {
                non_routed_spans.push_back({off, blen});
            }
        }

        /* Strict fail-closed parsing of direct-I/O & super-batch env overrides (LRU/Slab-Stream env delegated to TU boundary) */
        uint64_t direct_io_ov = 0ULL;
        uint64_t super_batch_ov = 0ULL;
        const int direct_io_rc   = scar_metal_parse_env_u64_strict("SCAR_METAL_MOE_DIRECT_IO", &direct_io_ov);
        const int super_batch_rc = scar_metal_parse_env_u64_strict("SCAR_METAL_PREFILL_SUPER_BATCH", &super_batch_ov);
        if (direct_io_rc < 0 || super_batch_rc < 0) goto fail;
        if (direct_io_rc == 1 && direct_io_ov > 1ULL) goto fail;
        if (super_batch_rc == 1 &&
            (super_batch_ov < (uint64_t)SCAR_QW4_PREFILL_MAX_BATCH ||
             super_batch_ov > (uint64_t)kQw4PrefillSuperBatchMax ||
             (super_batch_ov % (uint64_t)SCAR_QW4_PREFILL_MAX_BATCH) != 0ULL)) {
            goto fail;
        }

        /* Wave U2A.1: Decouple Apex RAW_FP16 embed_host_pread from use_moe_lru (saves ~980 MiB wired RAM in Full-ZC too!). */
        const bool use_embed_host_pread =
            pass1_has_separate_lm_head && pass1_has_embed && pass1_embed_is_raw_f16;
        const uint64_t eff_wired_file_bytes =
            (use_embed_host_pread && (uint64_t)pass1_embed_len <= (uint64_t)eng->qw4_zc.file_len)
            ? ((uint64_t)eng->qw4_zc.file_len - (uint64_t)pass1_embed_len)
            : (uint64_t)eng->qw4_zc.file_len;

        const bool has_any_moe = (moe_slab_count > 0u && h->num_experts > 0u && h->moe_top_k > 0u);
        const uint64_t rwss_bytes  = (uint64_t)[eng->device recommendedMaxWorkingSetSize];
        const uint64_t rwss_thresh = scar_qw4_calc_full_zc_rwss_thresh_bytes(rwss_bytes); /* overflow-safe 87.5% RWSS */
        const uint64_t zc_reserve  = scar_qw4_calc_os_headroom_bytes(rwss_bytes);
        uint64_t auto_need_bytes   = eff_wired_file_bytes;
        const bool auto_overflow   = (scar_checked_add_u64(&auto_need_bytes, zc_reserve) != 0);
        Qw4MtlLruOpenPolicy lru_pol = {};
        bool use_moe_lru = false;
        if (qw4_metal_lru_resolve_open_policy(
                cfg, has_any_moe, rwss_bytes, rwss_thresh, auto_need_bytes, auto_overflow,
                &lru_pol, &use_moe_lru) != 0) {
            goto fail;
        }

        if (pass1_has_embed) {
            if (!use_embed_host_pread) {
                all_spans.push_back({pass1_embed_off, pass1_embed_len});
                non_routed_spans.push_back({pass1_embed_off, pass1_embed_len});
            } else if (use_moe_lru) {
                routed_slab_spans.push_back({pass1_embed_off, pass1_embed_len});
            }
        }

        const size_t def_cap = scar_metal_zc_default_window_cap(eng->device, eng->qw4_zc.page_sz);
        const size_t env_win = scar_metal_zc_parse_env_window_bytes(eng->qw4_zc.page_sz, def_cap);
        const std::vector<ScarMetalZcSpan>& attach_spans = use_moe_lru ? non_routed_spans : all_spans;
        if (attach_spans.empty()) goto fail;
        /* SCARQW41 packs tensors contiguously (<=63B pad), so page-rounded adjacent spans have gap==0 while
         * excluded routed slabs / streamed embed_tokens stay strictly unwired under max_gap==0u. */
        const size_t attach_max_gap = (use_moe_lru || use_embed_host_pread) ? 0u : SIZE_MAX;
        if (scar_metal_zc_attach_windows_ex(eng->device, &eng->qw4_zc,
                                            attach_spans.data(), attach_spans.size(),
                                            env_win, attach_max_gap) != 0 ||
            !eng->qw4_zc.verify_zero_copy()) {
            goto fail;
        }
        if (use_moe_lru) {
            eng->moe_lru_enabled = true;
            /* Advise MADV_RANDOM on interior non-window routed pages BEFORE e=0 probe in Pass 2 */
            qw4_madvise_routed_slabs_random(&eng->qw4_zc, routed_slab_spans.data(), routed_slab_spans.size());
        } else if (use_embed_host_pread) {
            /* Full-ZC + streamed embed_tokens: advise ONLY embed_tokens (never wired MoE slabs!) */
            const ScarMetalZcSpan embed_unwired_span = {pass1_embed_off, pass1_embed_len};
            qw4_madvise_routed_slabs_random(&eng->qw4_zc, &embed_unwired_span, 1u);
        }
        if (use_moe_lru || use_embed_host_pread) {
            /* Dedicated anti-TOCTOU F_NOCACHE=1 fd keeps qw4_zc.fd read-ahead intact and avoids UBC pollution
             * for both MoE LRU reads and Full-ZC 4 KiB/row embed_host_pread! */
            if (eng->qw4_zc.fd < 0) goto fail;
            const bool use_direct_io = (direct_io_rc == 1) ? (direct_io_ov != 0ULL) : true;
            if (use_direct_io) {
                uint64_t io_sz64 = 0ULL;
                int io_fd = scar_open_regular_fd(qw4_path, 0, &io_sz64);
                if (io_fd < 0) goto fail;
                struct stat st_zc, st_io;
                if (::fstat(eng->qw4_zc.fd, &st_zc) != 0 || ::fstat(io_fd, &st_io) != 0 ||
                    st_zc.st_dev != st_io.st_dev || st_zc.st_ino != st_io.st_ino ||
                    st_zc.st_size != st_io.st_size || (uint64_t)st_io.st_size != (uint64_t)eng->qw4_zc.file_len) {
                    ::close(io_fd);
                    goto fail;
                }
                const bool direct_ok = (scar_fd_enable_direct_nocache(io_fd) == 0);
                if (use_moe_lru) eng->moe_direct_io_active = direct_ok;
                eng->moe_io_fd = io_fd;
            } else if (use_moe_lru) {
#ifdef F_RDAHEAD
                (void)fcntl(eng->qw4_zc.fd, F_RDAHEAD, 0);
#endif
            }
            if (use_moe_lru && max_slot_stride > 0ULL &&
                scar_qw4_align_4k_dma_slot_stride(max_slot_stride, eng->moe_direct_io_active ? 1 : 0, &max_slot_stride) != 0) {
                goto fail;
            }
        }

        scar_qw4_init_model_info_base(&eng->info, h, &cfg);
        eng->info.moe_lru_active = eng->moe_lru_enabled ? 1u : 0u;

        /* 2. Optional CPU-only SCARENG1 (Wave 2K-2 two-stage single-FD anti-TOCTOU open:
         * stage Law-1 hdr+meta now, finalize mmap vs 32 MiB F_NOCACHE row cache after Step 9c GPU RWSS sizing!). */
        scar_engram_reader_init(&eng->eng_reader);
        if (engram_path_opt != nullptr && engram_path_opt[0] != '\0') {
            if (scar_engram_reader_stage_hdr(engram_path_opt, &eng->eng_reader) != 0) {
                goto fail;
            }
            eng->has_engram = true;
            eng->info.has_engram = 1u;
        }

        /* 3. Optional SCARBPE1 */
        if (bpe_path_opt != nullptr && bpe_path_opt[0] != '\0') {
            if (scar_mmap_open(bpe_path_opt, 0, &eng->bpe_mm) != 0) goto fail;
            if (scar_bpe_view_bind(static_cast<const uint8_t*>(eng->bpe_mm.base_ptr),
                                   eng->bpe_mm.byte_len, cfg.verify_crc ? 1 : 0, &eng->bpe_view) != 0) {
                goto fail;
            }
            if (eng->bpe_view.hdr.vocab_size != h->vocab_size) goto fail;
            if (scar_bpe_view_build_cache(&eng->bpe_view) != 0) goto fail;
            eng->has_bpe = true;
        }

        /* 4. Optional .uscar v2: single-fd MAP_SHARED mmap + bytesNoCopy (zero TOCTOU, coherent < 1 ms GDPR 0x00 wipe!) */
        if (uscar_path_opt != nullptr && uscar_path_opt[0] != '\0') {
            uint64_t usz64 = 0ULL;
            int ufd = scar_open_regular_fd(uscar_path_opt, 1, &usz64);
            if (ufd < 0) goto fail;
            if (usz64 < (uint64_t)sizeof(UScarHeaderV2)) {
                ::close(ufd);
                goto fail;
            }
#if SIZE_MAX < UINT64_MAX
            if (usz64 > (uint64_t)SIZE_MAX) {
                ::close(ufd);
                goto fail;
            }
#endif
            size_t u_raw_len = (size_t)usz64;
            size_t page_sz   = eng->qw4_zc.page_sz;
            if (page_sz == 0u || u_raw_len > SIZE_MAX - (page_sz - 1u)) {
                ::close(ufd);
                goto fail;
            }
            size_t u_aligned = (u_raw_len + (page_sz - 1u)) & ~(page_sz - 1u);
            if (u_aligned > (size_t)[eng->device maxBufferLength]) {
                ::close(ufd);
                goto fail;
            }
            void* uptr = ::mmap(nullptr, u_aligned, PROT_READ | PROT_WRITE, MAP_SHARED, ufd, 0);
            if (uptr == MAP_FAILED) {
                ::close(ufd);
                goto fail;
            }
            eng->uscar_rw_mm.base_ptr = uptr;
            eng->uscar_rw_mm.byte_len = u_raw_len;
            eng->uscar_rw_mm.fd       = ufd;
            eng->uscar_rw_mm.writable = 1;
            eng->uscar_aligned_len    = u_aligned;

            eng->has_uscar = true;
            if (!qw4_metal_refresh_uscar_state(eng)) goto fail;
            eng->uscar_buf = [eng->device newBufferWithBytesNoCopy:uptr
                                                            length:(NSUInteger)u_aligned
                                                           options:MTLResourceStorageModeShared
                                                       deallocator:nil];
            if (eng->uscar_buf == nil || [eng->uscar_buf contents] != uptr) goto fail;
            eng->info.has_uscar = 1u;
        }

        /* 5. Upload canonical LUTs once */
        MTLResourceOptions shr = MTLResourceStorageModeShared;
        if (!qw4_metal_alloc_sci_luts(eng)) {
            goto fail;
        }

        /* 6. Bind all model descriptors & build per-layer ScarGpuMoeExpertSlot[] / LRU metadata tables */
        eng->layers.resize(h->num_layers);
        eng->prep_tg_64  = (uint32_t)scar_metal_clamped_tg(eng->pso_prep_tiles, 64u);
        eng->prep_tg_256 = (uint32_t)scar_metal_clamped_tg_256(eng->pso_prep_tiles);
        const int vc = cfg.verify_crc ? 1 : 0;
        uint32_t max_padded_cols     = (uint32_t)SCAR_ALIGN64_U64(h->d_model);
        uint32_t max_tiles_any       = max_padded_cols >> 6;
        uint32_t max_moe_padded_cols = max_padded_cols;
        uint32_t max_moe_tiles_any   = max_tiles_any;
        uint32_t max_sh_padded_cols  = 0u;
        uint32_t max_sh_tiles        = 0u;
        bool     any_moe_needs_x_col = false;
        bool     any_sh_needs_x_col  = false;
        bool     any_lazy_routed     = false;
        uint32_t max_work_dim        = h->d_model * 4u;
        uint32_t max_moe_inter       = 64u;
        uint32_t max_e_dim           = 64u;
        if (eng->has_engram) {
            uint64_t ed64 = (uint64_t)eng->eng_reader.view.hdr.num_heads * (uint64_t)eng->eng_reader.view.hdr.row_dim;
            if (ed64 == 0ULL || ed64 > (uint64_t)UINT32_MAX) goto fail;
            if ((uint32_t)ed64 > max_e_dim) max_e_dim = (uint32_t)ed64;
        }

        auto track_gemv_only = [&](const Qw4MtlMatSlot& m) {
            if (m.is_raw_f16) return;
            uint32_t pc = m.gp.blocks_per_row << 6;
            if (pc > max_padded_cols) max_padded_cols = pc;
            uint32_t nt = qw4_gemv_num_tiles(m.gp);
            if (nt > max_tiles_any) max_tiles_any = nt;
        };

        auto track_mat = [&](const Qw4MtlMatSlot& m) {
            track_gemv_only(m);
            if (m.rows > max_work_dim) max_work_dim = m.rows;
            if (m.cols > max_work_dim) max_work_dim = m.cols;
        };

        for (uint32_t i = 0u; i < h->num_descriptors; ++i) {
            ScarQw4TensorDescV1 td;
            if (scar_qw4_view_get_desc(&eng->qw4_view, i, &td) != 0) goto fail;
            if (td.tensor_id != scar_qw4_make_tensor_id(td.layer_idx, td.sub_id)) goto fail;
            size_t off = (size_t)td.byte_offset;
            size_t blen = (size_t)td.byte_len;

            if (td.layer_idx == 0xFFFFFFFFu) {
                if (td.sub_id == SCAR_QW4_SUB_EMBED_TOKENS) {
                    if (use_embed_host_pread) {
                        size_t exp_ebytes = 0u;
                        if (eng->embed_tokens.present || td.kind != SCAR_QW4_TKIND_RAW_FP16 ||
                            td.rows != h->vocab_size || td.cols != h->d_model ||
                            scar_checked_mul3_sz((size_t)td.rows, (size_t)td.cols, 2u, &exp_ebytes) != 0 ||
                            blen != exp_ebytes ||
                            off > eng->qw4_zc.file_len || blen > eng->qw4_zc.file_len - off) {
                            goto fail;
                        }
                        /* 1 MiB streaming 16 KiB-aligned FP16 finiteness validation via pread (0 mmap page faults, 0 UBC bloat!) */
                        const int e_fd = (eng->moe_io_fd >= 0) ? eng->moe_io_fd : eng->qw4_zc.fd;
                        if (e_fd < 0) goto fail;
                        const size_t   k_chk_cap  = 1024u * 1024u;
                        const uint64_t k_io_align = (uint64_t)SCAR_QW4_ENGRAM_IO_PAGE_BYTES;
                        const uint64_t k_io_mask  = k_io_align - 1ULL;
                        uint8_t* chk_buf = static_cast<uint8_t*>(scar_aligned_alloc_page(k_chk_cap));
                        if (chk_buf == nullptr) goto fail;
                        size_t done = 0u;
                        bool f16_ok = true;
                        while (done < blen) {
                            size_t lead = 0u, step = 0u;
                            if (qw4_metal_pread_aligned_window(
                                    e_fd, (uint64_t)eng->qw4_zc.file_len, (uint64_t)off + (uint64_t)done,
                                    blen - done, chk_buf, k_chk_cap, &lead, &step) != 0 ||
                                (step & 1u) != 0u ||
                                scar_qw4_validate_raw_tensor_bytes(chk_buf + lead, step, 1u, (uint32_t)(step >> 1),
                                                                   SCAR_QW4_TKIND_RAW_FP16) != 0) {
                                f16_ok = false;
                                break;
                            }
                            done += step;
                        }
                        free(chk_buf);
                        if (!f16_ok) goto fail;

                        uint64_t stage_cap64 = 0ULL;
                        if (scar_checked_align_pow2_u64(k_io_mask + (uint64_t)h->d_model * 2ULL, k_io_align, &stage_cap64) != 0 ||
                            !scar_u64_fits_size_t(stage_cap64)) {
                            goto fail;
                        }
                        eng->embed_pread_stage = static_cast<uint8_t*>(scar_aligned_alloc_page((size_t)stage_cap64));
                        if (eng->embed_pread_stage == nullptr) goto fail;
                        eng->embed_pread_cap        = (size_t)stage_cap64;
                        eng->embed_host_pread       = true;
                        eng->embed_file_off         = off;
                        eng->embed_tokens.present    = true;
                        eng->embed_tokens.is_raw_f16 = true;
                        eng->embed_tokens.buf        = nil;
                        eng->embed_tokens.rel_off    = 0u;
                        memset(&eng->embed_tokens.gp, 0, sizeof(eng->embed_tokens.gp));
                        eng->embed_tokens.rows       = td.rows;
                        eng->embed_tokens.cols       = td.cols;
                    } else {
                        if (qw4_bind_mtl_mat_or_raw_f16(&eng->qw4_zc, td, h->vocab_size, h->d_model, vc, &eng->embed_tokens) != 0) goto fail;
                        track_gemv_only(eng->embed_tokens);
                    }
                } else if (td.sub_id == SCAR_QW4_SUB_FINAL_NORM) {
                    if (td.kind != SCAR_QW4_TKIND_RAW_FP32 || td.rows != h->d_model || td.cols != 1u ||
                        qw4_bind_mtl_raw(&eng->qw4_zc, off, blen, td.rows, td.cols, sizeof(float), &eng->final_norm) != 0) goto fail;
                } else if (td.sub_id == SCAR_QW4_SUB_FINAL_HC_NORM) {
                    if (td.kind != SCAR_QW4_TKIND_RAW_FP32 || td.cols != 1u ||
                        qw4_bind_mtl_raw(&eng->qw4_zc, off, blen, td.rows, td.cols, sizeof(float), &eng->final_hc_norm) != 0) goto fail;
                } else if (td.sub_id == SCAR_QW4_SUB_FINAL_HC_DOWN) {
                    if (qw4_bind_mtl_mat_or_raw_f16(&eng->qw4_zc, td, 0u, 0u, vc, &eng->final_hc_down) != 0) goto fail;
                    track_mat(eng->final_hc_down);
                } else if (td.sub_id == SCAR_QW4_SUB_FINAL_HC_UP) {
                    if (qw4_bind_mtl_mat_or_raw_f16(&eng->qw4_zc, td, 0u, 0u, vc, &eng->final_hc_up) != 0) goto fail;
                    track_mat(eng->final_hc_up);
                } else if (td.sub_id == SCAR_QW4_SUB_LM_HEAD) {
                    if (qw4_bind_mtl_mat_or_raw_f16(&eng->qw4_zc, td, h->vocab_size, h->d_model, vc, &eng->lm_head) != 0) goto fail;
                    track_gemv_only(eng->lm_head);
                } else {
                    goto fail;
                }
                continue;
            }
            if (td.layer_idx >= h->num_layers) goto fail;
            Qw4MtlLayer& ly = eng->layers[td.layer_idx];

            switch (td.sub_id) {
                case SCAR_QW4_SUB_INPUT_NORM:
                    if (td.kind != SCAR_QW4_TKIND_RAW_FP32 || td.rows != h->d_model || td.cols != 1u ||
                        qw4_bind_mtl_raw(&eng->qw4_zc, off, blen, td.rows, 1u, sizeof(float), &ly.input_norm) != 0) goto fail;
                    break;
                case SCAR_QW4_SUB_POST_ATTN_NORM:
                    if (td.kind != SCAR_QW4_TKIND_RAW_FP32 || td.rows != h->d_model || td.cols != 1u ||
                        qw4_bind_mtl_raw(&eng->qw4_zc, off, blen, td.rows, 1u, sizeof(float), &ly.post_attn_norm) != 0) goto fail;
                    break;
                case SCAR_QW4_SUB_DN_IN_QKV:
                    if (td.kind != SCAR_QW4_TKIND_SC2D_BLOB ||
                        qw4_bind_mtl_mat(&eng->qw4_zc, off, blen, td.rows, td.cols, 0u, h->d_model, vc, &ly.dn_in_qkv) != 0) goto fail;
                    track_mat(ly.dn_in_qkv); break;
                case SCAR_QW4_SUB_DN_IN_Z:
                    if (td.kind != SCAR_QW4_TKIND_SC2D_BLOB ||
                        qw4_bind_mtl_mat(&eng->qw4_zc, off, blen, td.rows, td.cols, 0u, h->d_model, vc, &ly.dn_in_z) != 0) goto fail;
                    track_mat(ly.dn_in_z); break;
                case SCAR_QW4_SUB_DN_IN_A:
                    if (qw4_bind_mtl_mat_or_raw_f16(&eng->qw4_zc, td, 0u, h->d_model, vc, &ly.dn_in_a) != 0) goto fail;
                    track_mat(ly.dn_in_a); break;
                case SCAR_QW4_SUB_DN_IN_B:
                    if (qw4_bind_mtl_mat_or_raw_f16(&eng->qw4_zc, td, 0u, h->d_model, vc, &ly.dn_in_b) != 0) goto fail;
                    track_mat(ly.dn_in_b); break;
                case SCAR_QW4_SUB_DN_OUT_PROJ:
                    if (td.kind != SCAR_QW4_TKIND_SC2D_BLOB ||
                        qw4_bind_mtl_mat(&eng->qw4_zc, off, blen, td.rows, td.cols, h->d_model, 0u, vc, &ly.dn_out_proj) != 0) goto fail;
                    track_mat(ly.dn_out_proj); break;
                case SCAR_QW4_SUB_DN_CONV1D:
                    if (td.kind != SCAR_QW4_TKIND_RAW_FP16 ||
                        qw4_bind_mtl_raw(&eng->qw4_zc, off, blen, td.rows, td.cols, 2u, &ly.dn_conv1d) != 0) goto fail;
                    break;
                case SCAR_QW4_SUB_DN_A_LOG:
                    if (td.kind != SCAR_QW4_TKIND_RAW_FP32 || td.cols != 1u ||
                        qw4_bind_mtl_raw(&eng->qw4_zc, off, blen, td.rows, 1u, sizeof(float), &ly.dn_a_log) != 0) goto fail;
                    break;
                case SCAR_QW4_SUB_DN_DT_BIAS:
                    if (td.kind != SCAR_QW4_TKIND_RAW_FP32 || td.cols != 1u ||
                        qw4_bind_mtl_raw(&eng->qw4_zc, off, blen, td.rows, 1u, sizeof(float), &ly.dn_dt_bias) != 0) goto fail;
                    break;
                case SCAR_QW4_SUB_DN_NORM:
                    if (td.kind != SCAR_QW4_TKIND_RAW_FP32 || td.cols != 1u ||
                        qw4_bind_mtl_raw(&eng->qw4_zc, off, blen, td.rows, 1u, sizeof(float), &ly.dn_norm) != 0) goto fail;
                    break;
                case SCAR_QW4_SUB_QSA_Q_PROJ:
                    if (td.kind != SCAR_QW4_TKIND_SC2D_BLOB ||
                        qw4_bind_mtl_mat(&eng->qw4_zc, off, blen, td.rows, td.cols, 0u, h->d_model, vc, &ly.qsa_q) != 0) goto fail;
                    track_mat(ly.qsa_q); break;
                case SCAR_QW4_SUB_QSA_K_PROJ:
                    if (qw4_bind_mtl_mat_or_raw_f16(&eng->qw4_zc, td, 0u, h->d_model, vc, &ly.qsa_k) != 0) goto fail;
                    track_mat(ly.qsa_k); break;
                case SCAR_QW4_SUB_QSA_V_PROJ:
                    if (qw4_bind_mtl_mat_or_raw_f16(&eng->qw4_zc, td, 0u, h->d_model, vc, &ly.qsa_v) != 0) goto fail;
                    track_mat(ly.qsa_v); break;
                case SCAR_QW4_SUB_QSA_O_PROJ:
                    if (td.kind != SCAR_QW4_TKIND_SC2D_BLOB ||
                        qw4_bind_mtl_mat(&eng->qw4_zc, off, blen, td.rows, td.cols, h->d_model, 0u, vc, &ly.qsa_o) != 0) goto fail;
                    track_mat(ly.qsa_o); break;
                case SCAR_QW4_SUB_QSA_Q_NORM:
                    if (td.kind != SCAR_QW4_TKIND_RAW_FP32 || td.cols != 1u ||
                        qw4_bind_mtl_raw(&eng->qw4_zc, off, blen, td.rows, 1u, sizeof(float), &ly.qsa_q_norm) != 0) goto fail;
                    break;
                case SCAR_QW4_SUB_QSA_K_NORM:
                    if (td.kind != SCAR_QW4_TKIND_RAW_FP32 || td.cols != 1u ||
                        qw4_bind_mtl_raw(&eng->qw4_zc, off, blen, td.rows, 1u, sizeof(float), &ly.qsa_k_norm) != 0) goto fail;
                    break;
                case SCAR_QW4_SUB_MOE_GATE:
                    if (td.kind != SCAR_QW4_TKIND_RAW_FP16 || td.cols != h->d_model ||
                        qw4_bind_mtl_raw(&eng->qw4_zc, off, blen, td.rows, td.cols, 2u, &ly.moe_gate) != 0) goto fail;
                    break;
                case SCAR_QW4_SUB_MOE_SHARED_GATE:
                    if (td.kind != SCAR_QW4_TKIND_RAW_FP16 ||
                        !((td.rows == 1u && td.cols == h->d_model) || (td.rows == h->d_model && td.cols == 1u)) ||
                        qw4_bind_mtl_raw(&eng->qw4_zc, off, blen, 1u, h->d_model, 2u, &ly.moe_shared_gate) != 0) goto fail;
                    break;
                case SCAR_QW4_SUB_MOE_SLAB: {
                    if (td.kind != SCAR_QW4_TKIND_LAYER_MOE_SLAB || ly.moe_slab_present) goto fail;
                    if (pass1_slab_valid[td.layer_idx] == 0u ||
                        blen != (size_t)pass1_slab_hdrs[td.layer_idx].slab_bytes) {
                        goto fail;
                    }
                    const ScarMoeSlabHeaderV1& sh_hdr = pass1_slab_hdrs[td.layer_idx];
                    uint32_t E = sh_hdr.num_experts;
                    uint32_t sh = sh_hdr.has_shared ? 1u : 0u;
                    if (E == 0u || E != h->num_experts) goto fail;
                    if (!eng->moe_lru_enabled) {
                        if (scar_metal_zc_resolve(&eng->qw4_zc, off, blen, &ly.moe_slab_buf, &ly.moe_slab_rel_off) != 0) goto fail;
                    }
                    std::vector<ScarGpuMoeExpertSlot> slots;
                    if (!eng->moe_lru_enabled) {
                        slots.resize((size_t)E * 2u);
                    } else {
                        ly.moe_lru_experts.assign((size_t)E, Qw4MtlLayer::Qw4MoeLruExpertMeta{});
                    }
                    ly.moe_slab_present  = true;
                    ly.moe_slab_file_off = off;
                    ly.moe_slab_byte_len = (uint32_t)blen;
                    ly.moe_num_experts   = E;
                    ly.moe_has_shared    = sh;
                    Qw4RoutedSlotCaps ly_caps;
                    qw4_layer_apply_routed_caps(ly, ly_caps);

                    /* Law-1 Lazy Routed Open: strictly when LRU Mode AND --no-verify-crc (vc == 0).
                     * Shared experts (proj_kind 2..4) and expert_id == 0 are ALWAYS validated eagerly;
                     * e >= 1 are validated via scar_block_view_v6_bind in L2-hot pool/slab slots on first touch! */
                    const bool lazy_routed = (eng->moe_lru_enabled && vc == 0);
                    if (lazy_routed) any_lazy_routed = true;
                    ly.moe_all_validated = !lazy_routed;
                    const uint8_t* slab_ptr = base_u8 + off;
                    const uint8_t* ep_tbl   = slab_ptr + sh_hdr.entries_offset;
                    for (uint32_t ei = 0u; ei < sh_hdr.num_entries; ++ei) {
                        ScarMoeExpertEntry ent;
                        memcpy(&ent, ep_tbl + (size_t)ei * sizeof(ent), sizeof(ent));
                        if (ent.byte_len == 0u || (size_t)ent.rel_offset > blen ||
                            (size_t)ent.byte_len > blen - (size_t)ent.rel_offset ||
                            off > eng->qw4_zc.file_len - (size_t)ent.rel_offset) {
                            goto fail;
                        }

                        if (ent.proj_kind == 0u || ent.proj_kind == 1u) {
                            if (ent.expert_id >= E) goto fail;
                            size_t slot_idx = (size_t)ent.expert_id * 2u + (size_t)ent.proj_kind;
                            if (!eng->moe_lru_enabled) {
                                if (slots[slot_idx].gemv.rows != 0u) goto fail;
                            } else {
                                const Qw4MtlLayer::Qw4MoeLruExpertMeta& mchk = ly.moe_lru_experts[ent.expert_id];
                                if ((ent.proj_kind == 0u ? mchk.gu_byte_len : mchk.dn_byte_len) != 0u) goto fail;
                            }

                            const bool eager_this = (!lazy_routed || ent.expert_id == 0u);
                            ScarGpuMoeExpertSlot sl = {};
                            if (eager_this) {
                                if (qw4_validate_and_build_routed_slot(
                                        slab_ptr + (size_t)ent.rel_offset, (size_t)ent.byte_len,
                                        ent.expert_id, ent.proj_kind, h->d_model, 0u, 0u, vc,
                                        &ly.moe_inter, &sl) != 0) {
                                    goto fail;
                                }
                                sl.blob_rel_offset = ent.rel_offset;
                                uint32_t pc = sl.gemv.blocks_per_row << 6;
                                if (pc > max_padded_cols) max_padded_cols = pc;
                                if (pc > max_moe_padded_cols) max_moe_padded_cols = pc;
                                uint32_t nt = qw4_gemv_num_tiles(sl.gemv);
                                if (nt > max_tiles_any) max_tiles_any = nt;
                                if (nt > max_moe_tiles_any) max_moe_tiles_any = nt;
                                qw4_merge_routed_slot_caps(sl.gemv, ent.proj_kind, eng->prep_tg_64, eng->prep_tg_256, &ly_caps);
                                qw4_layer_apply_routed_caps(ly, ly_caps);
                                if (ly_caps.any_needs_x_col) any_moe_needs_x_col = true;
                            }
                            if (!eng->moe_lru_enabled) {
                                slots[slot_idx] = sl;
                            } else {
                                Qw4MtlLayer::Qw4MoeLruExpertMeta& meta = ly.moe_lru_experts[ent.expert_id];
                                if (ent.proj_kind == 0u) {
                                    meta.gu_file_off = off + (size_t)ent.rel_offset;
                                    meta.gu_byte_len = ent.byte_len;
                                    if (eager_this) meta.gu_slot = sl;
                                } else {
                                    meta.dn_file_off = off + (size_t)ent.rel_offset;
                                    meta.dn_byte_len = ent.byte_len;
                                    if (eager_this) meta.dn_slot = sl;
                                }
                                if (eager_this && meta.gu_byte_len > 0u && meta.dn_byte_len > 0u) {
                                    meta.validated = true;
                                }
                            }
                        } else if (sh && ent.proj_kind >= 2u && ent.proj_kind <= 4u) {
                            if (ent.expert_id != E) goto fail;
                            uint32_t sk = ent.proj_kind - 2u;
                            if (ly.moe_sh_mats[sk].present) goto fail;

                            ScarBlockViewV6 bv;
                            ScarGpuBlockGemvParams gp;
                            if (scar_qw4_validate_shared_expert_blob(
                                    slab_ptr + (size_t)ent.rel_offset, (size_t)ent.byte_len,
                                    ent.proj_kind, h->d_model, vc, &ly.moe_sh_inter, &bv, &gp) != 0) {
                                goto fail;
                            }
                            uint32_t pc = gp.blocks_per_row << 6;
                            if (pc > max_padded_cols) max_padded_cols = pc;
                            if (pc > max_sh_padded_cols) max_sh_padded_cols = pc;
                            uint32_t nt = qw4_gemv_num_tiles(gp);
                            if (nt == 0u) goto fail;
                            if (nt > max_tiles_any) max_tiles_any = nt;
                            if (nt > max_sh_tiles) max_sh_tiles = nt;
                            if (qw4_gp_needs_x_col(gp, eng->prep_tg_64, eng->prep_tg_256)) any_sh_needs_x_col = true;
                            id<MTLBuffer> sh_buf = nil;
                            NSUInteger sh_roff = 0u;
                            if (scar_metal_zc_resolve(&eng->qw4_zc, off + (size_t)ent.rel_offset,
                                                      (size_t)ent.byte_len, &sh_buf, &sh_roff) != 0) {
                                goto fail;
                            }
                            ly.moe_sh_mats[sk].present = true;
                            ly.moe_sh_mats[sk].buf     = sh_buf;
                            ly.moe_sh_mats[sk].rel_off = sh_roff;
                            ly.moe_sh_mats[sk].gp      = gp;
                            ly.moe_sh_mats[sk].rows    = bv.rows;
                            ly.moe_sh_mats[sk].cols    = bv.cols;
                        } else {
                            goto fail;
                        }
                    }
                    if (!eng->moe_lru_enabled) {
                        for (const ScarGpuMoeExpertSlot& sl_chk : slots) {
                            if (sl_chk.gemv.rows == 0u) goto fail;
                        }
                    } else {
                        for (const Qw4MtlLayer::Qw4MoeLruExpertMeta& mchk : ly.moe_lru_experts) {
                            if (mchk.gu_byte_len == 0u || mchk.dn_byte_len == 0u) goto fail;
                        }
                    }
                    if (ly.moe_inter == 0u) goto fail;
                    if (sh && (!ly.moe_sh_mats[0].present || !ly.moe_sh_mats[1].present || !ly.moe_sh_mats[2].present)) {
                        goto fail;
                    }
                    /* Conservative worst-case scratch sizing for lazy experts e >= 1 (covers FWHT-512/1024 padding) */
                    {
                        const uint32_t d_al = lazy_routed
                            ? (uint32_t)(((uint64_t)h->d_model + 1023ULL) & ~1023ULL)
                            : (uint32_t)SCAR_ALIGN64_U64((uint64_t)h->d_model);
                        const uint32_t i_al = lazy_routed
                            ? (uint32_t)(((uint64_t)ly.moe_inter + 1023ULL) & ~1023ULL)
                            : (uint32_t)SCAR_ALIGN64_U64((uint64_t)ly.moe_inter);
                        if (d_al > max_padded_cols) max_padded_cols = d_al;
                        if (i_al > max_padded_cols) max_padded_cols = i_al;
                        if ((d_al >> 6) > max_tiles_any) max_tiles_any = (d_al >> 6);
                        if ((i_al >> 6) > max_tiles_any) max_tiles_any = (i_al >> 6);
                        if (d_al > max_moe_padded_cols) max_moe_padded_cols = d_al;
                        if (i_al > max_moe_padded_cols) max_moe_padded_cols = i_al;
                        if ((d_al >> 6) > max_moe_tiles_any) max_moe_tiles_any = (d_al >> 6);
                        if ((i_al >> 6) > max_moe_tiles_any) max_moe_tiles_any = (i_al >> 6);
                    }
                    if (ly.moe_inter > max_moe_inter) max_moe_inter = ly.moe_inter;
                    if (ly.moe_sh_inter > max_moe_inter) max_moe_inter = ly.moe_sh_inter;
                    if (!eng->moe_lru_enabled) {
                        ly.moe_slots_buf = [eng->device newBufferWithBytes:slots.data()
                                                                    length:(NSUInteger)(slots.size() * sizeof(ScarGpuMoeExpertSlot))
                                                                   options:SCAR_METAL_RO_SHARED_OPTS];
                        if (ly.moe_slots_buf == nil) goto fail;
                    }
                    break;
                }
                case SCAR_QW4_SUB_PLE_KEY_PROJ:
                    if (td.kind != SCAR_QW4_TKIND_SC2D_BLOB ||
                        qw4_bind_mtl_mat(&eng->qw4_zc, off, blen, td.rows, td.cols, 0u, 0u, vc, &ly.ple_key_proj) != 0) goto fail;
                    track_mat(ly.ple_key_proj);
                    if (ly.ple_key_proj.cols > max_e_dim) max_e_dim = ly.ple_key_proj.cols;
                    break;
                case SCAR_QW4_SUB_PLE_VALUE_PROJ:
                    if (td.kind != SCAR_QW4_TKIND_SC2D_BLOB ||
                        qw4_bind_mtl_mat(&eng->qw4_zc, off, blen, td.rows, td.cols, h->d_model, 0u, vc, &ly.ple_value_proj) != 0) goto fail;
                    track_mat(ly.ple_value_proj); break;
                case SCAR_QW4_SUB_PLE_CONV1D:
                    if (td.kind != SCAR_QW4_TKIND_RAW_FP16 ||
                        qw4_bind_mtl_raw(&eng->qw4_zc, off, blen, td.rows, td.cols, 2u, &ly.ple_conv1d) != 0) goto fail;
                    break;
                case SCAR_QW4_SUB_PLE_NORM_KEY:
                    if (td.kind != SCAR_QW4_TKIND_RAW_FP32 || td.cols != 1u ||
                        qw4_bind_mtl_raw(&eng->qw4_zc, off, blen, td.rows, 1u, sizeof(float), &ly.ple_norm_key) != 0) goto fail;
                    break;
                case SCAR_QW4_SUB_PLE_NORM_QUERY:
                    if (td.kind != SCAR_QW4_TKIND_RAW_FP32 || td.cols != 1u ||
                        qw4_bind_mtl_raw(&eng->qw4_zc, off, blen, td.rows, 1u, sizeof(float), &ly.ple_norm_query) != 0) goto fail;
                    break;
                case SCAR_QW4_SUB_PLE_NORM_CONV:
                    if (td.kind != SCAR_QW4_TKIND_RAW_FP32 || td.cols != 1u ||
                        qw4_bind_mtl_raw(&eng->qw4_zc, off, blen, td.rows, 1u, sizeof(float), &ly.ple_norm_conv) != 0) goto fail;
                    break;
                case SCAR_QW4_SUB_PLE_MULTIPLIERS:
                case SCAR_QW4_SUB_PLE_HEAD_OFFSETS:
                case SCAR_QW4_SUB_PLE_HEAD_VOCABS:
                    if (td.kind != SCAR_QW4_TKIND_RAW_I64 || td.rows == 0u || td.cols != 1u ||
                        td.byte_len != (uint64_t)td.rows * 8ULL) goto fail;
                    break;
                case SCAR_QW4_SUB_HC_ATTN_NORM:
                    if (td.kind != SCAR_QW4_TKIND_RAW_FP32 || td.cols != 1u ||
                        qw4_bind_mtl_raw(&eng->qw4_zc, off, blen, td.rows, 1u, sizeof(float), &ly.hc_attn_norm) != 0) goto fail;
                    break;
                case SCAR_QW4_SUB_HC_ATTN_DOWN:
                    if (qw4_bind_mtl_mat_or_raw_f16(&eng->qw4_zc, td, 0u, 0u, vc, &ly.hc_attn_down) != 0) goto fail;
                    track_mat(ly.hc_attn_down); break;
                case SCAR_QW4_SUB_HC_ATTN_UP:
                    if (qw4_bind_mtl_mat_or_raw_f16(&eng->qw4_zc, td, 0u, 0u, vc, &ly.hc_attn_up) != 0) goto fail;
                    track_mat(ly.hc_attn_up); break;
                case SCAR_QW4_SUB_HC_ATTN_INJECT:
                    if (td.kind != SCAR_QW4_TKIND_RAW_FP16 ||
                        qw4_bind_mtl_raw(&eng->qw4_zc, off, blen, td.rows, td.cols, 2u, &ly.hc_attn_inject) != 0) goto fail;
                    break;
                case SCAR_QW4_SUB_HC_MLP_NORM:
                    if (td.kind != SCAR_QW4_TKIND_RAW_FP32 || td.cols != 1u ||
                        qw4_bind_mtl_raw(&eng->qw4_zc, off, blen, td.rows, 1u, sizeof(float), &ly.hc_mlp_norm) != 0) goto fail;
                    break;
                case SCAR_QW4_SUB_HC_MLP_DOWN:
                    if (qw4_bind_mtl_mat_or_raw_f16(&eng->qw4_zc, td, 0u, 0u, vc, &ly.hc_mlp_down) != 0) goto fail;
                    track_mat(ly.hc_mlp_down); break;
                case SCAR_QW4_SUB_HC_MLP_UP:
                    if (qw4_bind_mtl_mat_or_raw_f16(&eng->qw4_zc, td, 0u, 0u, vc, &ly.hc_mlp_up) != 0) goto fail;
                    track_mat(ly.hc_mlp_up); break;
                case SCAR_QW4_SUB_HC_MLP_INJECT:
                    if (td.kind != SCAR_QW4_TKIND_RAW_FP16 ||
                        qw4_bind_mtl_raw(&eng->qw4_zc, off, blen, td.rows, td.cols, 2u, &ly.hc_mlp_inject) != 0) goto fail;
                    break;
                default:
                    goto fail;
            }
        }

        if (!eng->embed_tokens.present) goto fail;
        if (!eng->lm_head.present) eng->lm_head = eng->embed_tokens; /* tied embeddings */

        /* 7. Validate per-layer topology (exact C99 fail-closed parity) & allocate strictly O(1) GPU state */
        uint64_t state_bytes = 0ULL;
        const uint32_t D = h->d_model;
        uint32_t max_sc_kv_out = D;
        uint32_t max_sc_n_kv   = 1u;
        uint32_t max_sc_n_q    = 1u;
        for (uint32_t l = 0u; l < h->num_layers; ++l) {
            Qw4MtlLayer& ly = eng->layers[l];

            /* Hyper-Connections: strict all-or-nothing & uniform hc_count across layers (Wave 2M-3 DRY) */
            {
                int has_hc_i = 0;
                uint32_t r_hc = 0u;
                if (scar_qw4_validate_hc_layer_geom(
                        D, l,
                        ly.hc_attn_norm.present ? 1 : 0,   ly.hc_attn_norm.rows,
                        ly.hc_attn_down.present ? 1 : 0,   ly.hc_attn_down.rows,   ly.hc_attn_down.cols,
                        ly.hc_attn_up.present ? 1 : 0,     ly.hc_attn_up.rows,     ly.hc_attn_up.cols,
                        ly.hc_attn_inject.present ? 1 : 0, ly.hc_attn_inject.rows, ly.hc_attn_inject.cols,
                        ly.hc_mlp_norm.present ? 1 : 0,    ly.hc_mlp_norm.rows,
                        ly.hc_mlp_down.present ? 1 : 0,    ly.hc_mlp_down.rows,    ly.hc_mlp_down.cols,
                        ly.hc_mlp_up.present ? 1 : 0,      ly.hc_mlp_up.rows,      ly.hc_mlp_up.cols,
                        ly.hc_mlp_inject.present ? 1 : 0,  ly.hc_mlp_inject.rows,  ly.hc_mlp_inject.cols,
                        &eng->info.hc_count, &has_hc_i, &r_hc) != 0) {
                    goto fail;
                }
                if (has_hc_i != 0) {
                    ly.has_hc = true;
                    if (r_hc > max_work_dim) max_work_dim = r_hc;
                }
            }

            /* Attention / Recurrence: strictly DeltaNet XOR QSA->SCache MH (Wave 2M-3 DRY) */
            bool any_qsa = ly.qsa_q.present || ly.qsa_k.present || ly.qsa_v.present ||
                           ly.qsa_o.present || ly.qsa_q_norm.present || ly.qsa_k_norm.present;
            int has_dn_i = 0;
            uint32_t nk = 0u, kd = 0u, vd = 0u;
            if (scar_qw4_validate_dn_layer_geom(
                    any_qsa ? 1 : 0,
                    ly.dn_in_qkv.present ? 1 : 0,  ly.dn_in_qkv.rows,
                    ly.dn_in_z.present ? 1 : 0,    ly.dn_in_z.rows,
                    ly.dn_in_a.present ? 1 : 0,    ly.dn_in_a.rows,
                    ly.dn_in_b.present ? 1 : 0,    ly.dn_in_b.rows,
                    ly.dn_out_proj.present ? 1 : 0,ly.dn_out_proj.cols,
                    ly.dn_conv1d.present ? 1 : 0,  ly.dn_conv1d.rows, ly.dn_conv1d.cols,
                    ly.dn_a_log.present ? 1 : 0,   ly.dn_a_log.rows,
                    ly.dn_dt_bias.present ? 1 : 0, ly.dn_dt_bias.rows,
                    ly.dn_norm.present ? 1 : 0,    ly.dn_norm.rows,
                    &has_dn_i, &nk, &kd, &vd) != 0) {
                goto fail;
            }
            if (has_dn_i != 0) {
                const uint32_t nv      = ly.dn_a_log.rows;
                const uint32_t qkv_tot = ly.dn_in_qkv.rows;
                if (scar_core_qw4_can_fuse_dn_conv_recur(nk, nv, kd, vd, ly.dn_conv1d.cols) == 0) {
                    goto fail;
                }
                ly.has_deltanet   = true;
                ly.dn_num_k_heads = nk;
                ly.dn_num_v_heads = nv;
                ly.dn_k_dim       = kd;
                ly.dn_v_dim       = vd;
                ly.dn_conv_k      = ly.dn_conv1d.cols;
                ly.dn_qkv_total   = qkv_tot;

                size_t conv_sz = (size_t)ly.dn_conv_k * (size_t)qkv_tot * sizeof(float);
                size_t s_sz    = (size_t)nv * (size_t)kd * (size_t)vd * sizeof(float);
                ly.dn_conv_ring = [eng->device newBufferWithLength:(NSUInteger)conv_sz options:shr];
                ly.dn_state_s   = [eng->device newBufferWithLength:(NSUInteger)s_sz options:shr];
                if (!ly.dn_conv_ring || !ly.dn_state_s) goto fail;
                memset([ly.dn_conv_ring contents], 0, conv_sz);
                memset([ly.dn_state_s contents], 0, s_sz);
                state_bytes += (uint64_t)conv_sz + (uint64_t)s_sz;
                eng->info.deltanet_layers++;
            } else if (any_qsa) {
                if (!ly.qsa_q.present || !ly.qsa_k.present || !ly.qsa_v.present || !ly.qsa_o.present) goto fail;
                uint32_t o_in = ly.qsa_o.cols;
                uint32_t q_out = ly.qsa_q.rows;
                uint32_t kv_out = ly.qsa_k.rows;
                uint32_t qnd = ly.qsa_q_norm.present ? ly.qsa_q_norm.rows : 0u;
                uint32_t knd = ly.qsa_k_norm.present ? ly.qsa_k_norm.rows : 0u;
                uint32_t has_gate = 0u, hd = 0u, n_q = 0u, n_kv = 0u, sub_d = 0u, h_kv_sub = 0u;
                if (scar_qw4_validate_qsa_gqa_geom(
                        D, q_out, kv_out, ly.qsa_v.rows, o_in, qnd, knd,
                        &has_gate, &hd, &n_q, &n_kv, &sub_d, &h_kv_sub) != 0) {
                    goto fail;
                }

                ly.has_scache   = true;
                ly.qsa_o_in     = o_in;
                ly.qsa_kv_out   = kv_out;
                ly.qsa_has_gate = has_gate;
                ly.qsa_hd       = hd;
                ly.qsa_n_q      = n_q;
                ly.qsa_n_kv     = n_kv;
                ly.qsa_sub_d    = sub_d;
                ly.qsa_h_kv_sub = h_kv_sub;

                const size_t max_sc_buf = (size_t)[eng->device maxBufferLength];
                ScarQw4ScacheLayerSizes sc_sz;
                if (scar_qw4_calc_scache_layer_sizes(kv_out, n_kv, sub_d, &cfg, max_sc_buf, &sc_sz) != 0) {
                    goto fail;
                }
                const size_t wf_sz = sc_sz.w_fast_bytes;
                const size_t rk_sz = sc_sz.ring_kv_bytes;
                const size_t ra_sz = sc_sz.ring_aux_bytes;
                const size_t sk_sz = sc_sz.sink_kv_bytes;
                const size_t bk_sz  = sc_sz.biorth_kv_bytes;
                const size_t bkn_sz = sc_sz.biorth_knorm_bytes;
                const size_t bs_sz  = sc_sz.biorth_scalar_bytes;
                const size_t mt_sz  = sc_sz.meta_bytes;
                ly.sc_w_fast          = [eng->device newBufferWithLength:(NSUInteger)wf_sz options:shr];
                ly.sc_ring_k          = [eng->device newBufferWithLength:(NSUInteger)rk_sz options:shr];
                ly.sc_ring_v          = [eng->device newBufferWithLength:(NSUInteger)rk_sz options:shr];
                ly.sc_ring_attn_q15   = [eng->device newBufferWithLength:(NSUInteger)ra_sz options:shr];
                if (sk_sz > 0u) {
                    ly.sc_sink_k      = [eng->device newBufferWithLength:(NSUInteger)sk_sz options:shr];
                    ly.sc_sink_v      = [eng->device newBufferWithLength:(NSUInteger)sk_sz options:shr];
                }
                ly.sc_biorth_k        = [eng->device newBufferWithLength:(NSUInteger)bk_sz options:shr];
                ly.sc_biorth_v        = [eng->device newBufferWithLength:(NSUInteger)bk_sz options:shr];
                ly.sc_biorth_knorm    = [eng->device newBufferWithLength:(NSUInteger)bkn_sz options:shr];
                ly.sc_biorth_sal      = [eng->device newBufferWithLength:(NSUInteger)bs_sz options:shr];
                ly.sc_biorth_birth    = [eng->device newBufferWithLength:(NSUInteger)bs_sz options:shr];
                ly.sc_biorth_u_loo    = [eng->device newBufferWithLength:(NSUInteger)bs_sz options:shr];
                ly.sc_biorth_attn_q15 = [eng->device newBufferWithLength:(NSUInteger)bs_sz options:shr];
                ly.sc_meta_buf        = [eng->device newBufferWithLength:(NSUInteger)mt_sz options:shr];
                if (!ly.sc_w_fast || !ly.sc_ring_k || !ly.sc_ring_v || !ly.sc_ring_attn_q15 ||
                    (sk_sz > 0u && (!ly.sc_sink_k || !ly.sc_sink_v)) ||
                    !ly.sc_biorth_k || !ly.sc_biorth_v || !ly.sc_biorth_knorm ||
                    !ly.sc_biorth_sal || !ly.sc_biorth_birth || !ly.sc_biorth_u_loo ||
                    !ly.sc_biorth_attn_q15 || !ly.sc_meta_buf) {
                    goto fail;
                }
                memset([ly.sc_w_fast contents], 0, wf_sz);
                memset([ly.sc_ring_k contents], 0, rk_sz);
                memset([ly.sc_ring_v contents], 0, rk_sz);
                memset([ly.sc_ring_attn_q15 contents], 0, ra_sz);
                if (ly.sc_sink_k) memset([ly.sc_sink_k contents], 0, sk_sz);
                if (ly.sc_sink_v) memset([ly.sc_sink_v contents], 0, sk_sz);
                memset([ly.sc_biorth_k contents], 0, bk_sz);
                memset([ly.sc_biorth_v contents], 0, bk_sz);
                memset([ly.sc_biorth_knorm contents], 0, bkn_sz);
                memset([ly.sc_biorth_sal contents], 0, bs_sz);
                memset([ly.sc_biorth_birth contents], 0, bs_sz);
                memset([ly.sc_biorth_u_loo contents], 0, bs_sz);
                memset([ly.sc_biorth_attn_q15 contents], 0, bs_sz);
                memset([ly.sc_meta_buf contents], 0, mt_sz);
                scar_qw4_write_bank_specs_to_meta(
                    static_cast<uint32_t*>([ly.sc_meta_buf contents]), n_kv,
                    (cfg.biorth_buckets > 0u) ? cfg.biorth_buckets : 1u,
                    cfg.ring_banks, cfg.num_ring_banks);
                state_bytes += (uint64_t)sc_sz.total_layer_bytes;
                if (q_out > max_work_dim) max_work_dim = q_out;
                if (o_in > max_work_dim) max_work_dim = o_in;
                if (kv_out > max_work_dim) max_work_dim = kv_out;
                if (kv_out > max_sc_kv_out) max_sc_kv_out = kv_out;
                if (n_kv > max_sc_n_kv) max_sc_n_kv = n_kv;
                if (n_q  > max_sc_n_q)  max_sc_n_q  = n_q;
                eng->info.scache_layers++;
            }

            /* MoE: reject partial MoE or orphaned moe_shared_gate (Wave 2M-3 DRY) */
            {
                int has_moe_i = 0;
                const int sh_ready = (ly.moe_sh_mats[0].present &&
                                      ly.moe_sh_mats[1].present &&
                                      ly.moe_sh_mats[2].present) ? 1 : 0;
                if (scar_qw4_validate_moe_layer_geom(
                        ly.moe_gate.present ? 1 : 0, ly.moe_gate.rows,
                        ly.moe_slab_present ? 1 : 0, ly.moe_num_experts, h->moe_top_k,
                        ly.moe_shared_gate.present ? 1 : 0, ly.moe_has_shared != 0u ? 1 : 0, sh_ready,
                        &has_moe_i) != 0) {
                    goto fail;
                }
                if (has_moe_i != 0) {
                    if (!eng->moe_lru_enabled && (ly.moe_slab_buf == nil || ly.moe_slots_buf == nil)) goto fail;
                    if (eng->moe_lru_enabled && ly.moe_lru_experts.size() != (size_t)ly.moe_num_experts) goto fail;
                    ly.has_moe = true;
                    eng->info.moe_layers++;
                }
            }

            /* PLE / Engram: reject orphaned PLE descriptors & mismatched norm dims */
            {
                int has_ple_i = 0;
                uint32_t p_rows = 0u;
                if (scar_qw4_validate_ple_layer_geom(
                        D, eng->info.hc_count,
                        ly.ple_key_proj.present ? 1 : 0,   ly.ple_key_proj.rows,   ly.ple_key_proj.cols,
                        ly.ple_value_proj.present ? 1 : 0, ly.ple_value_proj.rows, ly.ple_value_proj.cols,
                        ly.ple_conv1d.present ? 1 : 0,     ly.ple_conv1d.rows,     ly.ple_conv1d.cols,
                        ly.ple_norm_key.present ? 1 : 0,   ly.ple_norm_key.rows,
                        ly.ple_norm_query.present ? 1 : 0, ly.ple_norm_query.rows,
                        ly.ple_norm_conv.present ? 1 : 0,  ly.ple_norm_conv.rows,
                        eng->has_engram ? 1 : 0,
                        eng->has_engram ? &eng->eng_reader.view.hdr : nullptr,
                        &has_ple_i, &p_rows, &ly.ple_conv_k, &ly.ple_conv_dil, &ly.ple_conv_ring_len) != 0) {
                    goto fail;
                }
                if (p_rows > 0u) eng->info.expects_engram = 1u;
                if (has_ple_i != 0) {
                    ly.has_ple   = true;
                    eng->any_ple = true;
                    if (ly.ple_conv_ring_len > 0u) {
                        size_t pc_sz = 0u;
                        if (scar_checked_mul3_sz((size_t)ly.ple_conv_ring_len, (size_t)p_rows, sizeof(float), &pc_sz) != 0) goto fail;
                        ly.ple_conv_ring = [eng->device newBufferWithLength:(NSUInteger)pc_sz options:shr];
                        if (ly.ple_conv_ring == nil) goto fail;
                        memset([ly.ple_conv_ring contents], 0, pc_sz);
                        state_bytes += (uint64_t)pc_sz;
                    }
                }
            }
        }

        /* Wave D1: Identify canonical 3/4-depth anchor SCache layer & pre-allocate fixed O(1) GPU Biorth drain ring */
        eng->uscar_anchor_layer = UINT32_MAX;
        if (eng->info.scache_layers > 0u) {
            const uint32_t anchor_ord = scar_core_qw4_uscar_anchor_sc_ord(eng->info.scache_layers);
            uint32_t cur_ord = 0u;
            const size_t max_sc_buf = (size_t)[eng->device maxBufferLength];
            for (uint32_t l = 0u; l < h->num_layers; ++l) {
                Qw4MtlLayer& ly = eng->layers[(size_t)l];
                if (!ly.has_scache) continue;
                if (cur_ord == anchor_ord) {
                    eng->uscar_anchor_layer = l;
                    if (eng->has_uscar) {
                        size_t dr_sz = 0u, dm_sz = 0u;
                        if (scar_qw4_calc_drain_ring_sizes(ly.qsa_n_kv, ly.qsa_hd, max_sc_buf, &dr_sz, &dm_sz) != 0) {
                            goto fail;
                        }
                        ly.sc_drain_buf  = [eng->device newBufferWithLength:(NSUInteger)dr_sz options:shr];
                        ly.sc_drain_meta = [eng->device newBufferWithLength:(NSUInteger)dm_sz options:shr];
                        if (ly.sc_drain_buf == nil || ly.sc_drain_meta == nil) goto fail;
                        memset([ly.sc_drain_buf contents], 0, dr_sz);
                        memset([ly.sc_drain_meta contents], 0, dm_sz);
                        state_bytes += (uint64_t)(dr_sz + dm_sz);
                    }
                    break;
                }
                cur_ord++;
            }
        }

        /* Validate root hyper_connection_mixer (FINAL_HC) vs final_norm AFTER hc_count is finalized! */
        {
            int has_fhc = 0;
            uint32_t r_fhc = 0u;
            if (scar_qw4_validate_final_hc(
                    D, eng->info.hc_count, eng->final_norm.present ? 1 : 0,
                    eng->final_hc_norm.present ? 1 : 0, eng->final_hc_norm.rows, eng->final_hc_norm.cols,
                    eng->final_hc_down.present ? 1 : 0, eng->final_hc_down.rows, eng->final_hc_down.cols,
                    eng->final_hc_up.present   ? 1 : 0, eng->final_hc_up.rows,   eng->final_hc_up.cols,
                    &has_fhc, &r_fhc) != 0) {
                goto fail;
            }
            eng->has_final_hc = (has_fhc != 0);
            if (eng->has_final_hc) {
                if (r_fhc > max_work_dim) max_work_dim = r_fhc;
                if (4u * D > max_work_dim) max_work_dim = 4u * D;
            }
        }

        /* 8. Allocate fixed GPU global state & B_moe-independent base scratch ONCE (delta_bytes == 0!) */
        const size_t max_buf_len = (size_t)[eng->device maxBufferLength];
        const MTLResourceOptions priv = MTLResourceStorageModePrivate; /* Tracked GPU-only scratch (zero CPU alias!) */
        uint64_t total_scratch_bytes = 0ULL;
        auto alloc_scratch_opt = [&](size_t n_bytes, MTLResourceOptions opts) -> id<MTLBuffer> {
            if (n_bytes == 0u || n_bytes > max_buf_len) return nil;
            id<MTLBuffer> b = [eng->device newBufferWithLength:(NSUInteger)n_bytes options:opts];
            if (b != nil) total_scratch_bytes += (uint64_t)n_bytes;
            return b;
        };
        auto alloc_scratch      = [&](size_t n_bytes) -> id<MTLBuffer> { return alloc_scratch_opt(n_bytes, shr); };
        auto alloc_priv_scratch = [&](size_t n_bytes) -> id<MTLBuffer> { return alloc_scratch_opt(n_bytes, priv); };

        uint32_t hc_tot = eng->info.hc_count * D;
        eng->d_h_state       = [eng->device newBufferWithLength:(NSUInteger)((size_t)hc_tot * sizeof(float)) options:shr];
        eng->d_recent_tokens = [eng->device newBufferWithLength:SCAR_QW4_RECENT_RING_CAP * sizeof(uint32_t) options:shr];
        if (!eng->d_h_state || !eng->d_recent_tokens) goto fail;
        memset([eng->d_h_state contents], 0, (size_t)hc_tot * sizeof(float));
        memset([eng->d_recent_tokens contents], 0, SCAR_QW4_RECENT_RING_CAP * sizeof(uint32_t));
        state_bytes += (uint64_t)hc_tot * sizeof(float) + (uint64_t)SCAR_QW4_RECENT_RING_CAP * sizeof(uint32_t);
        eng->state_bytes      = state_bytes;
        eng->init_state_bytes = state_bytes;

        eng->gemv_scratch_stride     = max_padded_cols;
        eng->gemv_tile_stride        = max_tiles_any;
        eng->moe_gemm_scratch_stride = max_moe_padded_cols;
        eng->moe_gemm_tile_stride    = max_moe_tiles_any;
        const uint32_t B_max = SCAR_QW4_PREFILL_MAX_BATCH;
        const bool compact_mac = (rwss_bytes > 0ULL && rwss_bytes <= kQw4CompactMacRwssMaxBytes);
        const bool compact_auto_lru = compact_mac && eng->moe_lru_enabled && !lru_pol.has_explicit_budget;
        const bool compact_full_zc  = compact_mac && !eng->moe_lru_enabled &&
            ((uint64_t)eng->qw4_zc.total_window_bytes() > kQw4FullZcCompactWiredThreshBytes);
        uint32_t B_super = B_max;
        if (super_batch_rc == 1) {
            B_super = (uint32_t)super_batch_ov;
        } else if (eng->moe_lru_enabled || eng->info.moe_layers > 0u) {
            /* Auto Layer-First super-batch for MoE models (LRU & Full-ZC): bound d_batch_h_state & d_engram_cat safely. */
            const uint64_t tok_h_bytes = (uint64_t)hc_tot * (uint64_t)sizeof(float);
            const uint64_t tok_e_bytes = (uint64_t)max_e_dim * (uint64_t)sizeof(float);
            const uint64_t h_cap = (rwss_bytes > 0ULL)
                ? std::min<uint64_t>(kQw4PrefillHStateCapBytes, std::max<uint64_t>(kQw4PrefillHStateFloorBytes, rwss_bytes >> 5))
                : kQw4PrefillHStateCapBytes;
            uint64_t cap = (uint64_t)kQw4PrefillSuperBatchMax;
            /* Wave 2L-1 / U2A.1: On 16 GB Macs (rwss <= 12 GiB), cap B_super <= 2048 in auto MoE-LRU
             * (reclaiming ~240 MiB into S3-FIFO) and <= 1024 in dense Full-ZC (> 7.5 GiB wired, auto or forced)! */
            if (compact_auto_lru && cap > 2048ULL) {
                cap = 2048ULL;
            } else if (compact_full_zc && cap > 1024ULL) {
                cap = 1024ULL;
            }
            if (tok_h_bytes > 0ULL) cap = std::min<uint64_t>(cap, h_cap / tok_h_bytes);
            if (eng->any_ple && tok_e_bytes > 0ULL) cap = std::min<uint64_t>(cap, kQw4PrefillEngramCapBytes / tok_e_bytes);
            cap = (cap / (uint64_t)B_max) * (uint64_t)B_max;
            if (cap < (uint64_t)B_max) cap = (uint64_t)B_max;
            B_super = (uint32_t)cap;
        }

        uint32_t k_max = std::max(h->moe_top_k, 1u);
        if (k_max > SCAR_MOE_MAX_TOPK) k_max = SCAR_MOE_MAX_TOPK;
        const uint32_t E_cap = std::max(h->num_experts, 1u);

        size_t sz_d = 0u, sz_4d = 0u, sz_wk = 0u;
        if (scar_checked_mul3_sz((size_t)B_max,   (size_t)D,            sizeof(float), &sz_d)   != 0 ||
            scar_checked_mul3_sz((size_t)B_max,   (size_t)(4u * D),     sizeof(float), &sz_4d)  != 0 ||
            scar_checked_mul3_sz((size_t)B_max,   (size_t)max_work_dim, sizeof(float), &sz_wk)  != 0) {
            goto fail;
        }
        size_t sc_work_bytes = 0u, sc_iq15_bytes = 0u, uscar_buf_bytes = 0u;
        if (scar_qw4_calc_work_sc_bytes(D, max_sc_kv_out, max_sc_n_kv, 1, &sc_work_bytes) != 0 ||
            scar_checked_mul3_sz((size_t)std::max(max_sc_n_kv, 1u), (size_t)SCAR_QW4_SC_PRE_BLK, sizeof(uint32_t), &sc_iq15_bytes) != 0 ||
            scar_qw4_calc_uscar_scratch_bytes(D, max_sc_n_q, eng->has_uscar ? 1 : 0, &uscar_buf_bytes) != 0) {
            goto fail;
        }

        /* 8a. Allocate non-negotiable B_max base scratch & SCache streaming buffers FIRST
         * (Wave M4: StorageModePrivate Tracked for 100% GPU-only intermediates; Shared strictly for host-touched buffers!) */
        eng->d_x_in            = alloc_priv_scratch(sz_d);
        eng->d_h_tmp           = alloc_priv_scratch(sz_4d);
        eng->d_work_a          = alloc_priv_scratch(sz_wk);
        eng->d_work_b          = alloc_priv_scratch(sz_wk);
        eng->d_work_c          = alloc_priv_scratch(sz_wk);
        eng->d_work_d          = alloc_priv_scratch(sz_wk);
        eng->d_work_e          = alloc_priv_scratch(sz_wk);
        eng->d_work_sc         = alloc_priv_scratch(sc_work_bytes);
        eng->d_sc_intra_q15    = alloc_scratch(sc_iq15_bytes);
        if (eng->d_sc_intra_q15 != nil) {
            memset([eng->d_sc_intra_q15 contents], 0, [eng->d_sc_intra_q15 length]);
        }
        eng->d_uscar_q         = alloc_priv_scratch(uscar_buf_bytes);
        eng->d_uscar_tmp       = alloc_priv_scratch(uscar_buf_bytes);
        eng->d_uscar_hits      = alloc_scratch(SCAR_QW4_HIT_BUF_WORDS * sizeof(uint32_t));
        eng->d_logits          = alloc_scratch((size_t)h->vocab_size * sizeof(float));
        eng->d_logits_work     = alloc_priv_scratch((size_t)h->vocab_size * sizeof(float));
        eng->d_probs_work      = alloc_priv_scratch((size_t)h->vocab_size * sizeof(float));
        eng->d_sample_meta     = alloc_scratch((size_t)SCAR_QW4_SAMP_META_WORDS * sizeof(uint32_t));
        eng->d_samp_tg_fin     = alloc_priv_scratch((size_t)SCAR_QW4_SAMP_NUM_TGS * sizeof(uint32_t));
        eng->d_samp_tg_zmax    = alloc_priv_scratch((size_t)SCAR_QW4_SAMP_NUM_TGS * sizeof(float));
        eng->d_samp_tg_top8    = alloc_priv_scratch((size_t)SCAR_QW4_SAMP_NUM_TGS * (size_t)SCAR_CAP_MARGIN_TOP_K * sizeof(float));
        eng->d_samp_tg_t8cnt   = alloc_priv_scratch((size_t)SCAR_QW4_SAMP_NUM_TGS * sizeof(uint32_t));
        eng->d_samp_cand_cnt   = alloc_priv_scratch(sizeof(uint32_t));
        eng->d_samp_cand_idx   = alloc_priv_scratch((size_t)SCAR_QW4_SAMP_MAX_CANDS * sizeof(uint32_t));
        eng->d_samp_cand_val   = alloc_priv_scratch((size_t)SCAR_QW4_SAMP_MAX_CANDS * sizeof(float));

        /* Wave 2H-1 / 2M-1: Strictly O(1) SCache streaming score-work + precomp scratch (BEFORE base_scratch_bytes!).
         * Always allocates >= 1 dense work slice [max_sc_n_q * (rl + bmax + sink_len)] for < 9.5 KiB streaming 6c,
         * and tries (SCAR_QW4_SC_PRE_BLK + 1) slices + dirty bitset (powering chunked 6p+6c_chunk),
         * fail-softing to 1 slice on OOM. */
        if (eng->info.scache_layers > 0u) {
            const uint32_t sc_rl   = std::min(std::max(cfg.ring_len, 1u), (uint32_t)SCAR_QW4_MAX_RING_LEN);
            const uint32_t sc_bmax = std::min(std::max(cfg.biorth_slots, 1u), (uint32_t)SCAR_QW4_MAX_BIORTH_TOTAL_SLOTS);
            const uint32_t sc_sink = std::min(cfg.sink_len, std::min((uint32_t)SCAR_QW4_MAX_SINK_LEN, sc_rl));
            const size_t sc_slot_stride = (size_t)sc_rl + (size_t)sc_bmax + (size_t)sc_sink;
            size_t sz_work_1 = 0u;
            if (scar_checked_mul3_sz((size_t)max_sc_n_q, sc_slot_stride, sizeof(float), &sz_work_1) != 0) {
                goto fail;
            }
            size_t sz_dirty = 0u, sz_pre_full = 0u;
            const uint32_t d_words = scar_core_qw4_sc_dirty_log_words(sc_rl, max_sc_n_kv, sc_bmax);
            if (scar_checked_mul_sz((size_t)d_words, sizeof(uint32_t), &sz_dirty) == 0 &&
                scar_checked_mul_sz((size_t)(SCAR_QW4_SC_PRE_BLK + 1u), sz_work_1, &sz_pre_full) == 0) {
                const size_t dl_bytes = std::max<size_t>(sz_dirty, 64u);
                id<MTLBuffer> dl = alloc_priv_scratch(dl_bytes);
                id<MTLBuffer> ps = (dl != nil) ? alloc_priv_scratch(sz_pre_full) : nil;
                if (dl != nil && ps != nil) {
                    eng->d_sc_dirty_log  = dl;
                    eng->d_sc_pre_scores = ps;
                } else if (dl != nil) {
                    total_scratch_bytes -= (uint64_t)dl_bytes;
                    dl = nil;
                }
            }
            if (eng->d_sc_pre_scores == nil) {
                eng->d_sc_pre_scores = alloc_priv_scratch(sz_work_1);
            }
            if (eng->d_sc_pre_scores == nil) {
                goto fail;
            }
        }

        if (!eng->d_x_in || !eng->d_h_tmp ||
            !eng->d_work_a || !eng->d_work_b || !eng->d_work_c || !eng->d_work_d || !eng->d_work_e || !eng->d_work_sc || !eng->d_sc_intra_q15 ||
            !eng->d_uscar_q || !eng->d_uscar_tmp || !eng->d_uscar_hits ||
            !eng->d_logits || !eng->d_logits_work || !eng->d_probs_work || !eng->d_sample_meta ||
            !eng->d_samp_tg_fin || !eng->d_samp_tg_zmax || !eng->d_samp_tg_top8 || !eng->d_samp_tg_t8cnt ||
            !eng->d_samp_cand_cnt || !eng->d_samp_cand_idx || !eng->d_samp_cand_val) {
            goto fail;
        }

        /* 8b. Wave 2I-3: Allocate B_super-dependent prefill buffers with auto-mode fail-soft halving (aligned to B_max=128)
         * and clean total_scratch_bytes rollback; explicit SCAR_METAL_PREFILL_SUPER_BATCH remains strict fail-closed! */
        {
            const uint64_t pre_super_scratch = total_scratch_bytes;
            uint32_t b_cand = B_super;
            bool super_ok = false;
            for (;;) {
                const uint32_t B_eng = eng->any_ple ? b_cand : B_max;
                size_t sz_bh = 0u, sz_btok = 0u, sz_eng = 0u;
                bool sz_ok = (scar_checked_mul3_sz((size_t)b_cand, (size_t)hc_tot,    sizeof(float),    &sz_bh)   == 0 &&
                              scar_checked_mul_sz ((size_t)b_cand,                    sizeof(uint32_t), &sz_btok) == 0 &&
                              scar_checked_mul3_sz((size_t)B_eng,  (size_t)max_e_dim, sizeof(float),    &sz_eng)  == 0 &&
                              sz_bh <= max_buf_len && sz_btok <= max_buf_len && sz_eng <= max_buf_len);
                if (sz_ok) {
                    eng->d_batch_h_state   = alloc_scratch_opt(sz_bh, eng->embed_host_pread ? shr : priv);
                    eng->d_batch_token_ids = eng->embed_host_pread ? nil : alloc_scratch(sz_btok);
                    eng->d_engram_cat      = alloc_scratch(sz_eng);
                    if (eng->d_batch_h_state != nil &&
                        (eng->embed_host_pread || eng->d_batch_token_ids != nil) &&
                        eng->d_engram_cat != nil) {
                        super_ok = true;
                        break;
                    }
                    eng->d_batch_h_state   = nil;
                    eng->d_batch_token_ids = nil;
                    eng->d_engram_cat      = nil;
                    total_scratch_bytes    = pre_super_scratch;
                }
                if (super_batch_rc == 1 || b_cand <= B_max) break;
                uint32_t next_b = ((b_cand >> 1) / B_max) * B_max;
                b_cand = (next_b >= B_max) ? next_b : B_max;
            }
            if (!super_ok) goto fail;
            eng->prefill_super_batch = b_cand;
            if (eng->embed_host_pread) {
                eng->embed_dedup_order.assign((size_t)b_cand, 0u);
            }
            if (eng->has_engram && eng->any_ple) {
                size_t ple_hist_elems = 0u;
                if (scar_checked_mul_sz((size_t)b_cand, 3u, &ple_hist_elems) != 0) goto fail;
                eng->ple_step_hist_buf.assign(ple_hist_elems, 0u);
            }
        }
        const uint64_t base_scratch_bytes = total_scratch_bytes;

        /* Precompute overflow-safe B_moe-dependent scratch plans (tiered 2048 -> 1024 -> 512 -> 128) BEFORE sizing slab-stream / S3-FIFO! */
        static_assert(SCAR_MOE_MAX_TOPK <= SCAR_QW4_PREFILL_MAX_BATCH,
                      "Single-token decode MoE slots (<=K) must fit within B_max dense d_x_col capacity");
        struct MoeScratchPlan {
            uint32_t b_moe;
            uint32_t sort_cap;
            size_t sz_x_rot_buf, sz_x_col_buf, sz_t_buf, sz_z, sz_d_moe, sz_hc_inj, sz_msc, sz_topk, sz_sh_gate;
            size_t sz_mgu, sz_mout, sz_chunks, sz_assign_u32, sz_meta, sz_ind;
            bool   x_col_full_moe;
            uint64_t total_bytes;
        };
        auto compute_moe_scratch_plan = [&](uint32_t b_moe_cand, uint32_t sort_cap_cand, MoeScratchPlan* out) -> bool {
            memset(out, 0, sizeof(*out));
            out->b_moe    = b_moe_cand;
            out->sort_cap = sort_cap_cand;
            const uint32_t assign_c = b_moe_cand * k_max;
            size_t sz_x_dense = 0u, sz_x_moe = 0u, sz_x_sh = 0u, sz_x_lru_worst = 0u;
            size_t sz_t_dense = 0u, sz_t_moe = 0u, sz_t_sh = 0u;
            if (scar_checked_mul3_sz((size_t)B_max,         (size_t)max_padded_cols,     sizeof(float), &sz_x_dense) != 0 ||
                scar_checked_mul3_sz((size_t)assign_c,      (size_t)max_moe_padded_cols, sizeof(float), &sz_x_moe)   != 0 ||
                (any_lazy_routed &&
                 scar_checked_mul3_sz((size_t)B_max * (size_t)k_max, (size_t)max_moe_padded_cols, sizeof(float), &sz_x_lru_worst) != 0) ||
                (max_sh_padded_cols > 0u &&
                 scar_checked_mul3_sz((size_t)b_moe_cand,   (size_t)max_sh_padded_cols,  sizeof(float), &sz_x_sh)    != 0) ||
                scar_checked_mul3_sz((size_t)B_max,         (size_t)max_tiles_any,       sizeof(int32_t), &sz_t_dense) != 0 ||
                scar_checked_mul3_sz((size_t)assign_c,      (size_t)max_moe_tiles_any,   sizeof(int32_t), &sz_t_moe)   != 0 ||
                (max_sh_tiles > 0u &&
                 scar_checked_mul3_sz((size_t)b_moe_cand,   (size_t)max_sh_tiles,        sizeof(int32_t), &sz_t_sh)    != 0) ||
                scar_checked_mul3_sz((size_t)assign_c,      64u,                         sizeof(float), &out->sz_z)    != 0 ||
                scar_checked_mul3_sz((size_t)b_moe_cand,    (size_t)D,                   sizeof(float), &out->sz_d_moe) != 0 ||
                scar_checked_mul3_sz((size_t)b_moe_cand,    4u,                          sizeof(float), &out->sz_hc_inj) != 0 ||
                scar_checked_mul3_sz((size_t)b_moe_cand,    (size_t)E_cap,               sizeof(float), &out->sz_msc)   != 0 ||
                scar_checked_mul3_sz((size_t)b_moe_cand,    (size_t)SCAR_MOE_MAX_TOPK,   sizeof(uint32_t), &out->sz_topk) != 0 ||
                scar_checked_mul_sz((size_t)b_moe_cand,     sizeof(float),               &out->sz_sh_gate) != 0 ||
                scar_checked_mul3_sz((size_t)assign_c,      (size_t)(2u * max_moe_inter), sizeof(float), &out->sz_mgu) != 0 ||
                scar_checked_mul3_sz((size_t)assign_c,      (size_t)D,                   sizeof(float), &out->sz_mout) != 0 ||
                scar_checked_mul_sz((size_t)sort_cap_cand,  sizeof(ScarGpuMoeGemmChunk), &out->sz_chunks) != 0 ||
                scar_checked_mul_sz((size_t)sort_cap_cand,  sizeof(uint32_t),            &out->sz_assign_u32) != 0) {
                return false;
            }
            out->sz_x_rot_buf = std::max(std::max(sz_x_dense, sz_x_moe), sz_x_sh);
            /* Wave 2J-1a: Reclaim ~252 MiB dead d_x_col_{m,e} VRAM when routed experts have scar_rank==0 && spikes==0 && reg_fits.
             * Under lazy_routed, reserve sz_x_lru_worst (B_max*K*max_moe_padded_cols, ~8 MiB/buf, 0 pages faulted unless written)
             * so S3-FIFO wave-LRU (B_m <= B_max) is unconditionally safe and Slab-Stream caps moe_win_max <= B_max if discovered! */
            out->sz_x_col_buf = sz_x_dense;
            if (any_sh_needs_x_col && sz_x_sh > out->sz_x_col_buf) out->sz_x_col_buf = sz_x_sh;
            if (any_moe_needs_x_col) {
                if (sz_x_moe > out->sz_x_col_buf) out->sz_x_col_buf = sz_x_moe;
            } else if (any_lazy_routed) {
                if (sz_x_lru_worst > out->sz_x_col_buf) out->sz_x_col_buf = sz_x_lru_worst;
            }
            out->x_col_full_moe = (out->sz_x_col_buf >= sz_x_moe);
            out->sz_t_buf = std::max(std::max(sz_t_dense, sz_t_moe), sz_t_sh);
            out->sz_meta  = 2u * sizeof(uint32_t);
            out->sz_ind   = (size_t)SCAR_ALIGN64_U64((uint64_t)SCAR_QW4_MOE_IND_COUNT * sizeof(ScarGpuIndirectArgs));
            const size_t bufs[] = {
                out->sz_x_col_buf, out->sz_x_col_buf, out->sz_x_rot_buf, out->sz_t_buf, out->sz_z, out->sz_z,
                out->sz_d_moe, out->sz_d_moe, out->sz_hc_inj, out->sz_msc, out->sz_topk, out->sz_topk, out->sz_sh_gate,
                out->sz_mgu, out->sz_mout, out->sz_d_moe,
                out->sz_chunks, out->sz_chunks,
                out->sz_assign_u32, out->sz_assign_u32, out->sz_assign_u32, out->sz_assign_u32,
                out->sz_assign_u32, out->sz_assign_u32,
                out->sz_meta, out->sz_meta, out->sz_ind
            };
            uint64_t tot = 0ULL;
            for (size_t bs : bufs) {
                if (bs == 0u || bs > max_buf_len) return false;
                if (scar_checked_add_u64(&tot, (uint64_t)bs) != 0) return false;
            }
            out->total_bytes = tot;
            return true;
        };

        auto release_moe_scratch = [&]() {
            eng->d_x_col_m = nil; eng->d_x_col_e = nil; eng->d_x_rot = nil;
            eng->x_col_buf_bytes = 0u; eng->x_col_full_moe = false;
            eng->d_tile_e  = nil; eng->d_z_scar  = nil; eng->d_z_e   = nil;
            eng->d_x_norm  = nil; eng->d_sub_out = nil; eng->d_hc_inj = nil;
            eng->d_moe_scores = nil; eng->d_moe_topk_ids = nil; eng->d_moe_topk_w = nil; eng->d_moe_sh_gate = nil;
            eng->d_moe_gu = nil; eng->d_moe_exp_out = nil; eng->d_moe_sh_out = nil;
            for (uint32_t st = 0u; st < 2u; ++st) {
                eng->d_moe_chunks[st]     = nil;
                eng->d_moe_assign_eid[st] = nil;
                eng->d_moe_assign_tok[st] = nil;
                eng->d_moe_assign_dst[st] = nil;
                eng->d_moe_meta[st]       = nil;
            }
            eng->d_moe_indirect = nil;
            total_scratch_bytes = base_scratch_bytes;
        };

        auto alloc_moe_scratch_from_plan = [&](const MoeScratchPlan& mp) -> bool {
            release_moe_scratch();
            /* Wave M4: Runtime-switched Shared vs Private for the 6 buffers dereferenced by v1/scar_qw4_metal_lru_v1.mm. */
            const MTLResourceOptions lru_cpu_opts = eng->moe_lru_enabled ? shr : priv;
            eng->d_x_col_m       = alloc_priv_scratch(mp.sz_x_col_buf);
            eng->d_x_col_e       = alloc_priv_scratch(mp.sz_x_col_buf);
            eng->x_col_buf_bytes = mp.sz_x_col_buf;
            eng->x_col_full_moe  = mp.x_col_full_moe;
            eng->d_x_rot         = alloc_priv_scratch(mp.sz_x_rot_buf);
            eng->d_tile_e       = alloc_priv_scratch(mp.sz_t_buf);
            eng->d_z_scar       = alloc_priv_scratch(mp.sz_z);
            eng->d_z_e          = alloc_priv_scratch(mp.sz_z);
            eng->d_x_norm       = alloc_priv_scratch(mp.sz_d_moe);
            eng->d_sub_out      = alloc_priv_scratch(mp.sz_d_moe);
            eng->d_hc_inj       = alloc_priv_scratch(mp.sz_hc_inj);
            eng->d_moe_scores   = alloc_priv_scratch(mp.sz_msc);
            eng->d_moe_topk_ids = alloc_scratch_opt(mp.sz_topk, lru_cpu_opts);
            eng->d_moe_topk_w   = alloc_scratch_opt(mp.sz_topk, lru_cpu_opts);
            eng->d_moe_sh_gate  = alloc_priv_scratch(mp.sz_sh_gate);
            eng->d_moe_gu       = alloc_priv_scratch(mp.sz_mgu);
            eng->d_moe_exp_out  = alloc_priv_scratch(mp.sz_mout);
            eng->d_moe_sh_out   = alloc_priv_scratch(mp.sz_d_moe);
            for (uint32_t st = 0u; st < 2u; ++st) {
                eng->d_moe_chunks[st]     = alloc_scratch_opt(mp.sz_chunks,     lru_cpu_opts);
                eng->d_moe_assign_eid[st] = alloc_scratch_opt(mp.sz_assign_u32, lru_cpu_opts);
                eng->d_moe_assign_tok[st] = alloc_scratch_opt(mp.sz_assign_u32, lru_cpu_opts);
                eng->d_moe_assign_dst[st] = alloc_scratch_opt(mp.sz_assign_u32, lru_cpu_opts);
                eng->d_moe_meta[st]       = alloc_priv_scratch(mp.sz_meta);
            }
            eng->d_moe_indirect = alloc_priv_scratch(mp.sz_ind);
            if (!eng->d_x_col_m || !eng->d_x_col_e || !eng->d_x_rot || !eng->d_tile_e || !eng->d_z_scar || !eng->d_z_e ||
                !eng->d_x_norm || !eng->d_sub_out || !eng->d_hc_inj ||
                !eng->d_moe_scores || !eng->d_moe_topk_ids || !eng->d_moe_topk_w || !eng->d_moe_sh_gate ||
                !eng->d_moe_gu || !eng->d_moe_exp_out || !eng->d_moe_sh_out ||
                !eng->d_moe_chunks[0] || !eng->d_moe_chunks[1] ||
                !eng->d_moe_assign_eid[0] || !eng->d_moe_assign_eid[1] ||
                !eng->d_moe_assign_tok[0] || !eng->d_moe_assign_tok[1] ||
                !eng->d_moe_assign_dst[0] || !eng->d_moe_assign_dst[1] ||
                !eng->d_moe_meta[0] || !eng->d_moe_meta[1] || !eng->d_moe_indirect) {
                release_moe_scratch();
                return false;
            }
            eng->moe_group_max_batch  = mp.b_moe;
            eng->moe_group_max_assign = mp.sort_cap;
            return true;
        };

        MoeScratchPlan plan_128 = {};
        if (!compute_moe_scratch_plan(B_max, (uint32_t)SCAR_QW4_MOE_MAX_ASSIGN, &plan_128)) goto fail;
        const bool can_group_moe = (eng->info.moe_layers > 0u) &&
                                   (h->num_experts <= SCAR_QW4_MOE_COUNT_SORT_MAX_E);

        /* 9a. Legacy v1 LRU pre-scratch validation & slab-stream planning (no-op under SCAR_ENABLE_V1=0 Full-ZC) */
        if (qw4_metal_lru_open_pre_scratch(
                eng, &lru_pol, h, rwss_bytes, state_bytes, base_scratch_bytes,
                plan_128.total_bytes, max_slot_stride, max_slab_bytes, def_cap, max_buf_len) != 0) {
            goto fail;
        }

        /* 9b. Wave 2I-3: Tiered fail-soft B_moe scratch allocation ({2048, 1024, 512, 128}, capped by prefill_super_batch) */
        {
            bool allocated_moe = false;
            if (can_group_moe && (!eng->moe_lru_enabled || eng->moe_slab_stream_enabled || lru_pol.want_alias_slab)) {
                const uint64_t scr_cap = (rwss_bytes > 0ULL)
                    ? std::min<uint64_t>(kQw4MoeScratchCapBytes, rwss_bytes >> 3)
                    : kQw4MoeScratchCapBytes;
                for (uint32_t tier : kQw4MoeGroupTiers) {
                    if (tier > eng->prefill_super_batch) continue;
                    if ((compact_auto_lru || compact_full_zc) && tier > 1024u) {
                        continue;
                    }
                    MoeScratchPlan plan_t = {};
                    if (!compute_moe_scratch_plan(tier, tier * (uint32_t)SCAR_MOE_MAX_TOPK, &plan_t)) continue;
                    if (plan_t.total_bytes > scr_cap) continue;
                    if (!eng->moe_lru_enabled && rwss_bytes > 0ULL) {
                        uint64_t scr_t = base_scratch_bytes;
                        if (scar_checked_add_u64(&scr_t, plan_t.total_bytes) != 0 ||
                            scar_qw4_calc_moe_lru_auto_cap_bytes(
                                rwss_bytes, 0, 0, (uint64_t)eng->qw4_zc.total_window_bytes(), state_bytes, scr_t) == 0ULL) {
                            continue;
                        }
                    } else if (eng->moe_lru_enabled &&
                               !qw4_metal_lru_can_fit_moe_tier(
                                   eng, lru_pol, rwss_bytes, state_bytes, base_scratch_bytes, plan_t.total_bytes)) {
                        continue;
                    }
                    if (alloc_moe_scratch_from_plan(plan_t)) {
                        allocated_moe = true;
                        break;
                    }
                }
            }
            if (!allocated_moe && !alloc_moe_scratch_from_plan(plan_128)) {
                if (eng->moe_lru_enabled && eng->moe_slab_stream_enabled) {
                    qw4_metal_lru_release_slab_stream(eng, &lru_pol);
                    if (!alloc_moe_scratch_from_plan(plan_128)) goto fail;
                } else {
                    goto fail;
                }
            }
        }

        /* 9c. Legacy v1 Multi-Pool MoE Expert S3-FIFO allocation (no-op under SCAR_ENABLE_V1=0 Full-ZC) */
        if (qw4_metal_lru_open_alloc_pools(eng, &lru_pol, h, rwss_bytes, state_bytes, total_scratch_bytes) != 0) {
            goto fail;
        }

        /* 9d. Wave 2K-2: Finalize single-FD ScarEngramReader against exact post-9c GPU resident working set vs rwss_bytes.
         * Selects zero-lock mmap on non-MoE-LRU models whenever rwss_bytes has room after wired + state + scratch + 256 MiB,
         * while keeping 8.4+ GiB Full-ZC and SSD-streamed MoE-LRU models on 16 GB Macs on the fixed 32 MiB F_NOCACHE
         * QD=8 page-coalesced row cache (zero 3.58 GiB UBC thrash / zero swap). */
        if (eng->has_engram) {
            uint64_t eng_mmap_cap = SCAR_ENGRAM_READER_DEFAULT_MMAP_MAX_BYTES;
            if (!eng->moe_lru_enabled) {
                uint64_t total_metal_res = (uint64_t)eng->qw4_zc.total_window_bytes();
                if (scar_checked_add_u64(&total_metal_res, state_bytes) == 0 &&
                    scar_checked_add_u64(&total_metal_res, total_scratch_bytes) == 0 &&
                    scar_checked_add_u64(&total_metal_res, 256ULL * 1024ULL * 1024ULL) == 0 &&
                    rwss_bytes > total_metal_res) {
                    eng_mmap_cap = std::max<uint64_t>(eng_mmap_cap, rwss_bytes - total_metal_res);
                }
            }
            if (scar_engram_reader_finalize_open(
                    &eng->eng_reader, cfg.verify_crc ? 1 : 0,
                    eng_mmap_cap, (size_t)SCAR_ENGRAM_READER_DEFAULT_CACHE_BYTES) != 0) {
                goto fail;
            }
        }

        uint32_t ple_pad_id = scar_qw4_ple_pad_token_id(
            eng->has_bpe ? 1 : 0, eng->has_bpe ? eng->bpe_view.hdr.eos_id : 0u, h->vocab_size);
        eng->ple_tok_hist[0] = ple_pad_id;
        eng->ple_tok_hist[1] = ple_pad_id;
        eng->ple_tok_hist[2] = ple_pad_id;
    }
    *out_eng = eng;
    return 0;

fail:
    scar_qw4_metal_close(eng);
    return -1;
}

void scar_qw4_metal_close(ScarQw4MetalEngine* eng) {
    if (eng == nullptr) return;
    /* Law-10 async & ARC safety: drain & release legacy v1 LRU/prefetch resources BEFORE releasing layers or fds! */
    qw4_metal_lru_close(eng);
    @autoreleasepool {
        for (Qw4MtlLayer& ly : eng->layers) {
            ly.clear_buffers();
        }
        eng->layers.clear();
        eng->embed_tokens.clear();
        eng->final_norm.clear();
        eng->final_hc_norm.clear();
        eng->final_hc_down.clear();
        eng->final_hc_up.clear();
        eng->lm_head.clear();
        eng->uscar_buf = nil;
        eng->d_cap_qy = nil;
        eng->d_e8_lut = nil; eng->d_d4_lut = nil; eng->d_e8h10_lut = nil; eng->d_signs64 = nil; eng->d_dummy = nil; eng->d_gemv_repair_ind = nil;
        eng->d_h_state = nil; eng->d_recent_tokens = nil;
        eng->d_batch_h_state = nil; eng->d_batch_token_ids = nil;
        eng->d_x_col_m = nil; eng->d_x_col_e = nil; eng->d_x_rot = nil;
        eng->d_tile_e = nil; eng->d_z_scar = nil; eng->d_z_e = nil;
        eng->d_x_in = nil; eng->d_x_norm = nil; eng->d_sub_out = nil; eng->d_h_tmp = nil; eng->d_hc_inj = nil;
        eng->d_work_a = nil; eng->d_work_b = nil; eng->d_work_c = nil;
        eng->d_work_d = nil; eng->d_work_e = nil; eng->d_work_sc = nil; eng->d_sc_intra_q15 = nil;
        eng->d_sc_pre_scores = nil; eng->d_sc_dirty_log = nil;
        eng->d_uscar_q = nil; eng->d_uscar_tmp = nil; eng->d_uscar_hits = nil; eng->d_engram_cat = nil;
        eng->d_cal_gu_me = nil; eng->d_cal_exp_me = nil;
        eng->d_moe_scores = nil; eng->d_moe_topk_ids = nil; eng->d_moe_topk_w = nil; eng->d_moe_sh_gate = nil;
        eng->d_moe_gu = nil; eng->d_moe_exp_out = nil; eng->d_moe_sh_out = nil;
        for (uint32_t st = 0u; st < 2u; ++st) {
            eng->d_moe_chunks[st]       = nil;
            eng->d_moe_assign_eid[st]   = nil;
            eng->d_moe_assign_tok[st]   = nil;
            eng->d_moe_assign_dst[st]   = nil;
            eng->d_moe_meta[st]         = nil;
        }
        eng->d_moe_indirect = nil;
        eng->spec_arena.clear();
        eng->d_logits = nil; eng->d_logits_work = nil; eng->d_probs_work = nil; eng->d_sample_meta = nil;
        eng->d_samp_tg_fin = nil; eng->d_samp_tg_zmax = nil; eng->d_samp_tg_top8 = nil; eng->d_samp_tg_t8cnt = nil;
        eng->d_samp_cand_cnt = nil; eng->d_samp_cand_idx = nil; eng->d_samp_cand_val = nil;
        eng->pso_embed = nil; eng->pso_raw_f16_embed = nil; eng->pso_prep_tiles = nil; eng->pso_prep_tiles_blk64 = nil; eng->pso_prep_scar = nil; eng->pso_hc_raw_act_prep = nil;
        eng->pso_block_gemv = nil; eng->pso_block_gemv_i4 = nil; eng->pso_block_gemv_i4_scar = nil; eng->pso_block_gemv_i4_scar_b4 = nil; eng->pso_block_gemv_i4_wide = nil; eng->pso_block_gemv_e8h = nil; eng->pso_block_gemv_jrace4 = nil;
        eng->pso_block_gemm = nil; eng->pso_block_gemm_i4_small_b = nil; eng->pso_block_gemm_i4_scar_small_b = nil;
        eng->pso_block_gemm_e8h_small_b = nil; eng->pso_block_gemm_jrace4_small_b = nil;
        eng->pso_block_gemm_i4_sgm = nil; eng->pso_block_gemm_i4_sgm_base = nil;
        eng->pso_raw_f16_gemv = nil; eng->pso_raw_f16_gemv_1tg_row = nil; eng->pso_raw_f16_gemm = nil; eng->pso_raw_f16_gemm_sgm = nil;
        eng->supports_sgm = false;
        eng->pso_moe_route = nil; eng->pso_moe_group_sort = nil;
        eng->pso_dn_conv = nil; eng->pso_dn_conv_recur = nil; eng->pso_dn_recur_batch = nil;
        eng->pso_scache_update = nil; eng->pso_scache_biorth = nil; eng->pso_scache_score_precomp = nil; eng->pso_scache_recall = nil; eng->pso_scache_recall_chunk = nil; eng->pso_scache_spec_q15_commit = nil;
        eng->pso_engram_fuse = nil; eng->pso_elem_op = nil;
        eng->pso_sample_s1 = nil; eng->pso_sample_s2 = nil; eng->pso_sample_s3 = nil;
        eng->pso_uscar_query = nil;
        eng->lib = nil; eng->queue = nil; eng->device = nil;
    }
    if (eng->uscar_rw_mm.base_ptr != nullptr && eng->uscar_aligned_len > 0u) {
        if (eng->uscar_rw_mm.writable && eng->uscar_rw_mm.byte_len > 0u) {
            (void)::msync(eng->uscar_rw_mm.base_ptr, eng->uscar_rw_mm.byte_len, MS_SYNC);
        }
        ::munmap(eng->uscar_rw_mm.base_ptr, eng->uscar_aligned_len);
        eng->uscar_aligned_len = 0u;
    }
    if (eng->uscar_rw_mm.fd >= 0) {
        ::close(eng->uscar_rw_mm.fd);
    }
    scar_mmap_view_init(&eng->uscar_rw_mm);
    if (eng->moe_io_fd >= 0) {
        ::close(eng->moe_io_fd);
        eng->moe_io_fd = -1;
    }
    eng->moe_direct_io_active = false;
    free(eng->embed_pread_stage);
    eng->embed_pread_stage = nullptr;
    eng->embed_pread_cap   = 0u;
    eng->embed_host_pread  = false;
    eng->embed_dedup_order.clear();
    eng->ple_step_hist_buf.clear();
    eng->qw4_zc.release_all();
    scar_bpe_view_free_cache(&eng->bpe_view);
    scar_mmap_close(&eng->bpe_mm);
    scar_engram_reader_close(&eng->eng_reader);
    delete eng;
}

int scar_qw4_metal_reset_state(ScarQw4MetalEngine* eng) {
    if (eng == nullptr) return -1;
    @autoreleasepool {
        if (eng->d_sc_intra_q15) memset([eng->d_sc_intra_q15 contents], 0, [eng->d_sc_intra_q15 length]);
        for (Qw4MtlLayer& ly : eng->layers) {
            if (ly.dn_conv_ring) memset([ly.dn_conv_ring contents], 0, [ly.dn_conv_ring length]);
            if (ly.dn_state_s)   memset([ly.dn_state_s contents], 0, [ly.dn_state_s length]);
            ly.dn_conv_pos = 0u;
            if (ly.sc_w_fast)          memset([ly.sc_w_fast contents], 0, [ly.sc_w_fast length]);
            if (ly.sc_ring_k)          memset([ly.sc_ring_k contents], 0, [ly.sc_ring_k length]);
            if (ly.sc_ring_v)          memset([ly.sc_ring_v contents], 0, [ly.sc_ring_v length]);
            if (ly.sc_ring_attn_q15)   memset([ly.sc_ring_attn_q15 contents], 0, [ly.sc_ring_attn_q15 length]);
            if (ly.sc_sink_k)          memset([ly.sc_sink_k contents], 0, [ly.sc_sink_k length]);
            if (ly.sc_sink_v)          memset([ly.sc_sink_v contents], 0, [ly.sc_sink_v length]);
            if (ly.sc_biorth_k)        memset([ly.sc_biorth_k contents], 0, [ly.sc_biorth_k length]);
            if (ly.sc_biorth_v)        memset([ly.sc_biorth_v contents], 0, [ly.sc_biorth_v length]);
            if (ly.sc_biorth_knorm)    memset([ly.sc_biorth_knorm contents], 0, [ly.sc_biorth_knorm length]);
            if (ly.sc_biorth_sal)      memset([ly.sc_biorth_sal contents], 0, [ly.sc_biorth_sal length]);
            if (ly.sc_biorth_birth)    memset([ly.sc_biorth_birth contents], 0, [ly.sc_biorth_birth length]);
            if (ly.sc_biorth_u_loo)    memset([ly.sc_biorth_u_loo contents], 0, [ly.sc_biorth_u_loo length]);
            if (ly.sc_biorth_attn_q15) memset([ly.sc_biorth_attn_q15 contents], 0, [ly.sc_biorth_attn_q15 length]);
            if (ly.sc_meta_buf) {
                memset([ly.sc_meta_buf contents], 0, [ly.sc_meta_buf length]);
                scar_qw4_write_bank_specs_to_meta(
                    static_cast<uint32_t*>([ly.sc_meta_buf contents]), ly.qsa_n_kv,
                    (eng->cfg.biorth_buckets > 0u) ? eng->cfg.biorth_buckets : 1u,
                    eng->cfg.ring_banks, eng->cfg.num_ring_banks);
            }
            if (ly.sc_drain_buf)       memset([ly.sc_drain_buf contents], 0, [ly.sc_drain_buf length]);
            if (ly.sc_drain_meta)      memset([ly.sc_drain_meta contents], 0, [ly.sc_drain_meta length]);
            if (ly.ple_conv_ring) memset([ly.ple_conv_ring contents], 0, [ly.ple_conv_ring length]);
            ly.ple_conv_pos = 0u;
        }
        memset([eng->d_h_state contents], 0, [eng->d_h_state length]);
    }
    (void)scar_qw4_metal_clear_recent_tokens(eng);
    uint32_t ple_pad_id = scar_qw4_ple_pad_token_id(
        eng->has_bpe ? 1 : 0, eng->has_bpe ? eng->bpe_view.hdr.eos_id : 0u, eng->info.vocab_size);
    eng->ple_tok_hist[0] = ple_pad_id;
    eng->ple_tok_hist[1] = ple_pad_id;
    eng->ple_tok_hist[2] = ple_pad_id;
    memset(eng->bank_write_tags, 0, sizeof(eng->bank_write_tags));
    eng->step_idx = 0ULL;
    eng->state_poisoned = false;
    qw4_metal_lru_reset_pins(eng);
    return 0;
}

int scar_qw4_metal_clear_recent_tokens(ScarQw4MetalEngine* eng) {
    if (eng == nullptr) return -1;
    @autoreleasepool {
        if (eng->d_recent_tokens != nil) {
            memset([eng->d_recent_tokens contents], 0, [eng->d_recent_tokens length]);
        }
    }
    eng->recent_pos = 0u;
    eng->recent_len = 0u;
    return 0;
}

int scar_qw4_metal_bank_clear_mask(ScarQw4MetalEngine* eng, uint32_t bank_mask) {
    if (eng == nullptr || eng->state_poisoned) return -1;
    const uint32_t nb = (eng->cfg.num_ring_banks > 0u) ? eng->cfg.num_ring_banks : 1u;
    if (scar_qw4_validate_bank_clear_mask(bank_mask, nb) != 0) return -1;
    if (bank_mask == 0u) return 0;
    for (uint32_t b = 0u; b < nb; ++b) {
        if ((bank_mask & (1u << b)) != 0u) eng->bank_write_tags[b] = 0u;
    }
    const uint32_t kb = (eng->cfg.biorth_buckets > 0u) ? eng->cfg.biorth_buckets : 1u;
    const int has_tag = scar_qw4_banks_have_supersede(eng->cfg.ring_banks, nb);
    const int is_fp16 = (eng->cfg.ring_fp16 != 0) ? 1 : 0;
    const int has_birth = scar_core_qw4_ring_aux_has_birth(nb, eng->cfg.ring_elastic ? 1 : 0);
    @autoreleasepool {
        const uint32_t rl = eng->cfg.ring_len;
        for (const Qw4MtlLayer& ly : eng->layers) {
            if (!ly.has_scache || ly.sc_ring_k == nil || ly.sc_ring_v == nil ||
                ly.sc_ring_attn_q15 == nil || ly.sc_meta_buf == nil) {
                continue;
            }
            uint32_t* ra   = static_cast<uint32_t*>([ly.sc_ring_attn_q15 contents]);
            uint32_t* meta = static_cast<uint32_t*>([ly.sc_meta_buf contents]);
            uint32_t* rbirth = (has_birth != 0) ? (ra + scar_core_qw4_ring_aux_birth_off(ly.qsa_n_kv, rl)) : nullptr;
            uint32_t* rtag   = has_tag    ? (ra + scar_core_qw4_ring_aux_tag_off(ly.qsa_n_kv, rl, has_birth)) : nullptr;
            uint32_t* rkvexp = is_fp16    ? (ra + scar_core_qw4_ring_aux_kvexp_off(ly.qsa_n_kv, rl, has_birth, has_tag)) : nullptr;
            scar_qw4_scache_clear_banks_host(
                eng->cfg.ring_banks, nb, bank_mask, rl, ly.qsa_kv_out, ly.qsa_n_kv,
                is_fp16, [ly.sc_ring_k contents], [ly.sc_ring_v contents],
                ra, rbirth, rtag, rkvexp,
                meta + scar_core_qw4_sc_meta_bank_state_off(ly.qsa_n_kv, kb, 0u),
                &meta[0], &meta[1]);
        }
    }
    return 0;
}

int scar_qw4_metal_bank_set_tag(ScarQw4MetalEngine* eng, uint32_t bank, uint32_t tag, int supersede_before) {
    if (eng == nullptr || eng->state_poisoned) return -1;
    const uint32_t nb = (eng->cfg.num_ring_banks > 0u) ? eng->cfg.num_ring_banks : 1u;
    if (scar_qw4_validate_bank_set_tag(bank, tag, supersede_before, nb, eng->cfg.ring_banks) != 0) return -1;
    if (supersede_before != 0) {
        const uint32_t kb = (eng->cfg.biorth_buckets > 0u) ? eng->cfg.biorth_buckets : 1u;
        const int is_fp16 = (eng->cfg.ring_fp16 != 0) ? 1 : 0;
        const int has_birth = scar_core_qw4_ring_aux_has_birth(nb, eng->cfg.ring_elastic ? 1 : 0);
        @autoreleasepool {
            const uint32_t rl = eng->cfg.ring_len;
            for (const Qw4MtlLayer& ly : eng->layers) {
                if (!ly.has_scache || ly.sc_ring_k == nil || ly.sc_ring_v == nil ||
                    ly.sc_ring_attn_q15 == nil || ly.sc_meta_buf == nil) {
                    continue;
                }
                uint32_t* ra     = static_cast<uint32_t*>([ly.sc_ring_attn_q15 contents]);
                uint32_t* meta   = static_cast<uint32_t*>([ly.sc_meta_buf contents]);
                uint32_t* rbirth = ra + scar_core_qw4_ring_aux_birth_off(ly.qsa_n_kv, rl);
                uint32_t* rtag   = ra + scar_core_qw4_ring_aux_tag_off(ly.qsa_n_kv, rl, has_birth);
                uint32_t* rkvexp = is_fp16 ? (ra + scar_core_qw4_ring_aux_kvexp_off(ly.qsa_n_kv, rl, has_birth, 1)) : nullptr;
                scar_qw4_scache_compact_remove_tag_host(
                    eng->cfg.ring_banks, nb, bank, tag, rl, ly.qsa_kv_out, ly.qsa_n_kv,
                    is_fp16, [ly.sc_ring_k contents], [ly.sc_ring_v contents],
                    ra, rbirth, rtag, rkvexp,
                    meta + scar_core_qw4_sc_meta_bank_state_off(ly.qsa_n_kv, kb, 0u));
            }
        }
    }
    eng->bank_write_tags[bank] = tag;
    return 0;
}

int scar_qw4_metal_get_info(const ScarQw4MetalEngine* eng, ScarQw4ModelInfo* out_info) {
    if (eng == nullptr || out_info == nullptr) return -1;
    *out_info = eng->info;
    return 0;
}

uint64_t scar_qw4_metal_state_bytes(const ScarQw4MetalEngine* eng) {
    return (eng != nullptr) ? eng->state_bytes : 0ULL;
}

size_t scar_qw4_metal_window_count(const ScarQw4MetalEngine* eng) {
    return (eng != nullptr) ? eng->qw4_zc.window_count() : 0u;
}

int scar_qw4_metal_is_zero_copy(const ScarQw4MetalEngine* eng) {
    /* Sovereign transparency: returns 1 iff FULL-model Zero-Copy Mode is active (dense + all routed MoE slabs ZC;
     * untied RAW_FP16 embed_tokens still streams via 4 KiB/row F_NOCACHE pread when separate lm_head exists).
     * In Budgeted MoE LRU Mode, returns 0; inspect wired_zc_bytes and LRU counters via scar_qw4_metal_get_lru_stats(). */
    return (eng != nullptr && !eng->moe_lru_enabled && eng->qw4_zc.verify_zero_copy()) ? 1 : 0;
}

int scar_qw4_metal_get_lru_stats(const ScarQw4MetalEngine* eng, ScarQw4MetalLruStats* out_stats) {
    if (eng == nullptr || out_stats == nullptr) return -1;
    memset(out_stats, 0, sizeof(*out_stats));
    out_stats->enabled        = eng->moe_lru_enabled ? 1u : 0u;
    out_stats->wired_zc_bytes = (uint64_t)eng->qw4_zc.total_window_bytes();
    out_stats->file_bytes     = (uint64_t)eng->qw4_zc.file_len;
    if (eng->moe_lru_enabled) {
        qw4_metal_lru_fill_stats(eng, out_stats);
    }
    return 0;
}

const ScarBpeView* scar_qw4_metal_get_bpe(const ScarQw4MetalEngine* eng) {
    return (eng != nullptr && eng->has_bpe) ? &eng->bpe_view : nullptr;
}

static void qw4_metal_clear_drain_ring(ScarQw4MetalEngine* eng) {
    if (eng == nullptr || eng->uscar_anchor_layer >= eng->layers.size()) return;
    Qw4MtlLayer& ly = eng->layers[(size_t)eng->uscar_anchor_layer];
    if (ly.sc_drain_buf != nil)  memset([ly.sc_drain_buf contents],  0, [ly.sc_drain_buf length]);
    if (ly.sc_drain_meta != nil) memset([ly.sc_drain_meta contents], 0, [ly.sc_drain_meta length]);
}

static bool qw4_metal_refresh_uscar_state(ScarQw4MetalEngine* eng) {
    if (eng == nullptr || !eng->has_uscar) return false;
    const uint8_t* ubase = static_cast<const uint8_t*>(eng->uscar_rw_mm.base_ptr);
    const size_t   ulen  = eng->uscar_rw_mm.byte_len;
    UScarHeaderV2 cand = {};
    if (ubase != nullptr && ulen >= sizeof(UScarHeaderV2)) {
        memcpy(&cand, ubase, sizeof(cand));
        const uint32_t d = eng->qw4_view.hdr.d_model;
        if (cand.d_world == d && cand.d_bus == d &&
            uscar_v2_verify_full_bytes(ubase, ulen) == 0 &&
            cand.meta_offset <= (uint64_t)ulen &&
            (uint64_t)cand.num_cartridges * (uint64_t)sizeof(UScarCartridgeMeta) <= (uint64_t)ulen - cand.meta_offset) {
            uint32_t active = 0u;
            const uint8_t* mbase = ubase + (size_t)cand.meta_offset;
            for (uint32_t c = 0u; c < cand.num_cartridges; ++c) {
                UScarCartridgeMeta mc;
                memcpy(&mc, mbase + (size_t)c * sizeof(mc), sizeof(mc));
                if ((mc.flags & USCAR_FLAG_WIPED_0X00) == 0u) ++active;
            }
            uint32_t meta_crc = 0u;
            UScarHeaderV2 post = {};
            memcpy(&post, ubase, sizeof(post));
            if (memcmp(&post, &cand, sizeof(post)) == 0 &&
                uscar_v2_compute_struct_meta_crc(ubase, ulen, &cand, &meta_crc) == 0) {
                eng->uscar_hdr               = cand;
                eng->uscar_active_cartridges = active;
                eng->uscar_meta_crc32        = meta_crc;
                return true;
            }
        }
    }
    /* Fail-closed: zero cached header (valid magic is non-zero) so recovery immediately re-validates on next sync! */
    memset(&eng->uscar_hdr, 0, sizeof(eng->uscar_hdr));
    eng->uscar_active_cartridges = 0u;
    eng->uscar_meta_crc32        = 0u;
    return false;
}

static inline void qw4_metal_sync_uscar_if_changed(ScarQw4MetalEngine* eng) {
    if (eng == nullptr || !eng->has_uscar || eng->uscar_rw_mm.base_ptr == nullptr ||
        eng->uscar_rw_mm.byte_len < sizeof(UScarHeaderV2)) {
        return;
    }
    const uint8_t* ubase = static_cast<const uint8_t*>(eng->uscar_rw_mm.base_ptr);
    const size_t   ulen  = eng->uscar_rw_mm.byte_len;
    UScarHeaderV2 live;
    memcpy(&live, ubase, sizeof(live));
    if (memcmp(&live, &eng->uscar_hdr, sizeof(live)) != 0) {
        (void)qw4_metal_refresh_uscar_state(eng);
        return;
    }
    /* Wave L2 (L-A/R2): Fast O(active) Law-1 structural + payload meta-CRC32 covering header invariants, dir[], metas[],
     * centroids, self_gain/slot_meta_ids, active poles_block/dual_poles & active slot_crc32 (paired with GPU uscar_byte_len
     * bounds guard): catches raw MAP_SHARED structural or float tampering without scanning 54 MB/token on CPU! */
    if (eng->uscar_active_cartridges > 0u) {
        uint32_t live_mcrc = 0u;
        if (uscar_v2_compute_struct_meta_crc(ubase, ulen, &eng->uscar_hdr, &live_mcrc) != 0 ||
            live_mcrc != eng->uscar_meta_crc32) {
            memset(&eng->uscar_hdr, 0, sizeof(eng->uscar_hdr));
            eng->uscar_active_cartridges = 0u;
            eng->uscar_meta_crc32        = 0u;
        }
    }
}

static inline bool qw4_metal_has_active_uscar(const ScarQw4MetalEngine* eng, bool mute_uscar) {
    return (eng != nullptr) && eng->has_uscar && !mute_uscar && (eng->uscar_active_cartridges > 0u) &&
           (scar_metal_clamped_tg_256_simd32(eng->pso_uscar_query) >= 32u);
}

static inline bool qw4_metal_want_uscar_drain(
    const ScarQw4MetalEngine* eng,
    const Qw4MtlLayer& ly,
    bool is_anchor_layer,
    bool mute_uscar
) {
    return (eng != nullptr) && eng->has_uscar && !mute_uscar && is_anchor_layer &&
           (ly.sc_drain_buf != nil) && (ly.sc_drain_meta != nil);
}

int scar_qw4_metal_gdpr_wipe_0x00(ScarQw4MetalEngine* eng, uint64_t cartridge_hash) {
    if (eng == nullptr || !eng->has_uscar) return -1;
    /* Because uscar_zc is MAP_SHARED on the same inode, in-place 0x00 wipe is coherent with GPU immediately! */
    int rc = uscar_v2_wipe_gdpr_0x00(&eng->uscar_rw_mm, cartridge_hash);
    qw4_metal_refresh_uscar_state(eng);
    if (rc == 0) {
        @autoreleasepool { qw4_metal_clear_drain_ring(eng); }
    }
    return rc;
}

int scar_qw4_metal_uscar_get_stats(const ScarQw4MetalEngine* eng, UScarStatsV2* out_stats) {
    if (out_stats != nullptr) memset(out_stats, 0, sizeof(*out_stats));
    if (eng == nullptr || !eng->has_uscar || out_stats == nullptr) return -1;
    return uscar_v2_get_stats(&eng->uscar_rw_mm, out_stats);
}

int scar_qw4_metal_uscar_remember_tokens(
    ScarQw4MetalEngine* eng,
    uint64_t cartridge_hash,
    const uint32_t* token_ids,
    uint32_t count,
    uint16_t r_eff,
    float ridge_lambda,
    float horizon_kappa,
    uint32_t* out_n_obs_opt
) {
    if (out_n_obs_opt != nullptr) *out_n_obs_opt = 0u;
    if (eng == nullptr || !eng->has_uscar || eng->uscar_anchor_layer >= eng->layers.size() ||
        scar_qw4_validate_uscar_remember_args(
            cartridge_hash, token_ids, count, eng->info.vocab_size, ridge_lambda, horizon_kappa) != 0) {
        return -1;
    }

    const uint32_t D = eng->info.d_model;
    uint16_t r_use = 0u;
    uint32_t max_obs = 0u, stride = 1u;
    scar_qw4_uscar_plan_capture(count, r_eff, &r_use, &max_obs, &stride);
    const size_t   row_f   = (size_t)scar_core_qw4_uscar_cap_row_floats(D);
    size_t         cap_sz  = 0u;
    if (scar_checked_mul3_sz((size_t)max_obs, row_f, sizeof(float), &cap_sz) != 0) return -1;

    int rc = -1;
    uint32_t n_obs = 0u;
    @autoreleasepool {
        id<MTLBuffer> cap_buf = [eng->device newBufferWithLength:(NSUInteger)cap_sz options:MTLResourceStorageModeShared];
        if (cap_buf != nil && scar_qw4_metal_reset_state(eng) == 0) {
            memset([cap_buf contents], 0, cap_sz);
            eng->d_cap_qy          = cap_buf;
            eng->cap_max_obs       = max_obs;
            eng->cap_cur_obs       = 0u;
            eng->cap_stride_tokens = stride;
            eng->cap_step_counter  = 0u;

            int prc = scar_qw4_metal_prefill_tokens(
                eng, token_ids, count,
                SCAR_QW4_STEP_SKIP_READOUT | SCAR_QW4_STEP_MUTE_USCAR,
                nullptr, nullptr);
            n_obs = eng->cap_cur_obs;

            eng->d_cap_qy          = nil;
            eng->cap_max_obs       = 0u;
            eng->cap_cur_obs       = 0u;
            eng->cap_stride_tokens = 1u;
            eng->cap_step_counter  = 0u;
            (void)scar_qw4_metal_reset_state(eng);

            if (prc == 0 && n_obs > 0u) {
                rc = scar_qw4_uscar_mint_from_cap_rows(
                    &eng->uscar_rw_mm, &eng->uscar_hdr,
                    static_cast<const float*>([cap_buf contents]), n_obs, D,
                    cartridge_hash, r_use, ridge_lambda, horizon_kappa, nullptr);
                qw4_metal_refresh_uscar_state(eng);
            }
            scar_secure_zero_mem([cap_buf contents], cap_sz);
        } else {
            (void)scar_qw4_metal_reset_state(eng);
        }
        cap_buf = nil;
    }
    if (rc == 0 && out_n_obs_opt != nullptr) *out_n_obs_opt = n_obs;
    return rc;
}

int scar_qw4_metal_uscar_drain_biorth(
    ScarQw4MetalEngine* eng,
    uint32_t min_batch,
    uint32_t* out_drained_opt,
    uint64_t* out_hash_opt
) {
    if (out_drained_opt != nullptr) *out_drained_opt = 0u;
    if (out_hash_opt != nullptr) *out_hash_opt = 0ULL;
    if (eng == nullptr || eng->state_poisoned || !eng->has_uscar || eng->uscar_anchor_layer >= eng->layers.size()) {
        return -1;
    }
    Qw4MtlLayer& ly = eng->layers[(size_t)eng->uscar_anchor_layer];
    if (ly.sc_drain_buf == nil || ly.sc_drain_meta == nil) return -1;

    int rc = 0;
    @autoreleasepool {
        const uint32_t* dmeta = static_cast<const uint32_t*>([ly.sc_drain_meta contents]);
        const float*    dbuf  = static_cast<const float*>([ly.sc_drain_buf contents]);
        int should_clear = 0;
        rc = scar_qw4_drain_biorth_ring_to_uscar(
            &eng->uscar_rw_mm, dbuf, dmeta,
            ly.qsa_n_kv, ly.qsa_n_q, ly.qsa_hd, eng->info.d_model,
            min_batch, &eng->uscar_drain_rr_idx, &should_clear,
            out_drained_opt, out_hash_opt);
        qw4_metal_refresh_uscar_state(eng);
        if (should_clear) qw4_metal_clear_drain_ring(eng);
    }
    return rc;
}

int scar_qw4_metal_set_readout_params(
    ScarQw4MetalEngine* eng,
    float inv_temp,
    float vacuum_kappa,
    float anti_loop_pen
) {
    if (eng == nullptr) return -1;
    if (scar_qw4_validate_readout_params(inv_temp, vacuum_kappa, anti_loop_pen) != 0) return -1;
    eng->cfg.inv_temp      = inv_temp;
    eng->cfg.vacuum_kappa  = vacuum_kappa;
    eng->cfg.anti_loop_pen = anti_loop_pen;
    return 0;
}

/* Must be invoked inside an active @autoreleasepool (Law 10). */
static int qw4_metal_build_state_bind(
    ScarQw4MetalEngine* eng,
    ScarQw4StateEngineBind* out_eb,
    std::vector<ScarQw4StateLayerBind>* out_layers
) {
    if (eng == nullptr || out_eb == nullptr || out_layers == nullptr ||
        eng->info.num_layers == 0u || eng->layers.size() != (size_t)eng->info.num_layers ||
        eng->d_recent_tokens == nil) {
        return -1;
    }
    out_layers->assign((size_t)eng->info.num_layers, ScarQw4StateLayerBind{});
    scar_qw4_state_bind_init_common(
        out_eb, &eng->info, &eng->cfg,
        eng->has_final_hc ? 1 : 0, eng->has_engram ? 1 : 0, eng->has_bpe ? 1 : 0,
        eng->has_bpe ? eng->bpe_view.hdr.eos_id : 0u,
        &eng->qw4_view.hdr,
        eng->has_engram ? &eng->eng_reader.view.hdr : nullptr,
        scar_qw4_metal_uscar_fingerprint(eng),
        0, /* Metal stores canonical [nv, kd, vd] directly! */
        &eng->step_idx, &eng->recent_len, &eng->recent_pos,
        static_cast<uint32_t*>([eng->d_recent_tokens contents]),
        eng->ple_tok_hist, out_layers->data());

    for (uint32_t l = 0u; l < eng->info.num_layers; ++l) {
        Qw4MtlLayer& ly = eng->layers[(size_t)l];
        ScarQw4StateLayerBind& lb = (*out_layers)[(size_t)l];
        if (ly.has_deltanet) {
            lb.has_deltanet    = 1u;
            lb.dn_num_v_heads  = ly.dn_num_v_heads;
            lb.dn_k_dim        = ly.dn_k_dim;
            lb.dn_v_dim        = ly.dn_v_dim;
            lb.dn_conv_k       = ly.dn_conv_k;
            lb.dn_qkv_total    = ly.dn_qkv_total;
            lb.dn_conv_pos_ptr = &ly.dn_conv_pos;
            lb.dn_conv_ring    = (ly.dn_conv_ring != nil) ? static_cast<float*>([ly.dn_conv_ring contents]) : nullptr;
            lb.dn_state_s      = (ly.dn_state_s   != nil) ? static_cast<float*>([ly.dn_state_s contents])   : nullptr;
        }
        if (ly.has_scache) {
            const uint32_t nb = (eng->cfg.num_ring_banks > 0u) ? eng->cfg.num_ring_banks : 1u;
            const int has_tag = scar_qw4_banks_have_supersede(eng->cfg.ring_banks, nb);
            const int is_fp16  = (eng->cfg.ring_fp16 != 0) ? 1 : 0;
            const int is_bfp16 = (eng->cfg.biorth_fp16 != 0) ? 1 : 0;
            const int has_birth = scar_core_qw4_ring_aux_has_birth(nb, eng->cfg.ring_elastic ? 1 : 0);
            uint32_t* ra      = (ly.sc_ring_attn_q15 != nil) ? static_cast<uint32_t*>([ly.sc_ring_attn_q15 contents]) : nullptr;
            uint32_t* bkn     = (ly.sc_biorth_knorm  != nil) ? static_cast<uint32_t*>([ly.sc_biorth_knorm contents])  : nullptr;
            lb.has_scache         = 1u;
            lb.qsa_kv_out         = ly.qsa_kv_out;
            lb.qsa_n_kv           = ly.qsa_n_kv;
            lb.qsa_hd             = ly.qsa_hd;
            lb.qsa_sub_d          = ly.qsa_sub_d;
            lb.sc_w_fast          = (ly.sc_w_fast          != nil) ? static_cast<float*>   ([ly.sc_w_fast contents])          : nullptr;
            if (is_fp16) {
                lb.sc_ring_k_f16  = (ly.sc_ring_k          != nil) ? static_cast<uint16_t*>([ly.sc_ring_k contents])          : nullptr;
                lb.sc_ring_v_f16  = (ly.sc_ring_v          != nil) ? static_cast<uint16_t*>([ly.sc_ring_v contents])          : nullptr;
            } else {
                lb.sc_ring_k      = (ly.sc_ring_k          != nil) ? static_cast<float*>   ([ly.sc_ring_k contents])          : nullptr;
                lb.sc_ring_v      = (ly.sc_ring_v          != nil) ? static_cast<float*>   ([ly.sc_ring_v contents])          : nullptr;
            }
            lb.sc_ring_attn_q15   = ra;
            lb.sc_ring_birth      = (has_birth != 0 && ra != nullptr) ? (ra + scar_core_qw4_ring_aux_birth_off(ly.qsa_n_kv, eng->cfg.ring_len)) : nullptr;
            lb.sc_ring_tag        = (has_tag        && ra != nullptr) ? (ra + scar_core_qw4_ring_aux_tag_off(ly.qsa_n_kv, eng->cfg.ring_len, has_birth)) : nullptr;
            lb.sc_ring_kv_exp     = (is_fp16        && ra != nullptr) ? (ra + scar_core_qw4_ring_aux_kvexp_off(ly.qsa_n_kv, eng->cfg.ring_len, has_birth, has_tag)) : nullptr;
            lb.sc_sink_k          = (ly.sc_sink_k          != nil) ? static_cast<float*>   ([ly.sc_sink_k contents])          : nullptr;
            lb.sc_sink_v          = (ly.sc_sink_v          != nil) ? static_cast<float*>   ([ly.sc_sink_v contents])          : nullptr;
            if (is_bfp16) {
                lb.sc_biorth_k_f16 = (ly.sc_biorth_k       != nil) ? static_cast<uint16_t*>([ly.sc_biorth_k contents])        : nullptr;
                lb.sc_biorth_v_f16 = (ly.sc_biorth_v       != nil) ? static_cast<uint16_t*>([ly.sc_biorth_v contents])        : nullptr;
                lb.sc_biorth_kv_exp = (bkn != nullptr && eng->cfg.biorth_slots > 0u)
                    ? (bkn + scar_core_qw4_biorth_bkvexp_off(ly.qsa_n_kv, eng->cfg.biorth_slots)) : nullptr;
            } else {
                lb.sc_biorth_k     = (ly.sc_biorth_k       != nil) ? static_cast<float*>   ([ly.sc_biorth_k contents])        : nullptr;
                lb.sc_biorth_v     = (ly.sc_biorth_v       != nil) ? static_cast<float*>   ([ly.sc_biorth_v contents])        : nullptr;
            }
            lb.sc_biorth_knorm    = bkn;
            lb.sc_biorth_sal      = (ly.sc_biorth_sal      != nil) ? static_cast<float*>   ([ly.sc_biorth_sal contents])      : nullptr;
            lb.sc_biorth_birth    = (ly.sc_biorth_birth    != nil) ? static_cast<uint32_t*>([ly.sc_biorth_birth contents])    : nullptr;
            lb.sc_biorth_u_loo    = (ly.sc_biorth_u_loo    != nil) ? static_cast<float*>   ([ly.sc_biorth_u_loo contents])    : nullptr;
            lb.sc_biorth_attn_q15 = (ly.sc_biorth_attn_q15 != nil) ? static_cast<uint32_t*>([ly.sc_biorth_attn_q15 contents]) : nullptr;
            lb.sc_meta_buf        = (ly.sc_meta_buf        != nil) ? static_cast<uint32_t*>([ly.sc_meta_buf contents])        : nullptr;
            lb.sc_meta_u32_len    = (ly.sc_meta_buf        != nil) ? (uint32_t)([ly.sc_meta_buf length] / sizeof(uint32_t))   : 0u;
        }
        if (eng->has_engram && ly.ple_conv_ring != nil && ly.ple_conv_ring_len > 0u) {
            lb.has_ple_conv      = 1u;
            lb.ple_conv_ring_len = ly.ple_conv_ring_len;
            lb.ple_proj_rows     = ly.ple_key_proj.rows;
            lb.ple_conv_pos_ptr  = &ly.ple_conv_pos;
            lb.ple_conv_ring     = static_cast<float*>([ly.ple_conv_ring contents]);
        }
    }
    return 0;
}

uint64_t scar_qw4_metal_uscar_fingerprint(const ScarQw4MetalEngine* eng) {
    if (eng == nullptr || !eng->has_uscar || eng->uscar_rw_mm.base_ptr == nullptr) return 0ULL;
    uint64_t fp = 0ULL;
    if (uscar_v2_compute_state_fingerprint(
            static_cast<const uint8_t*>(eng->uscar_rw_mm.base_ptr), eng->uscar_rw_mm.byte_len, &fp) != 0) {
        return 0ULL;
    }
    return fp;
}

uint64_t scar_qw4_metal_state_geom_hash(const ScarQw4MetalEngine* eng) {
    if (eng == nullptr) return 0ULL;
    uint64_t h = 0ULL;
    @autoreleasepool {
        ScarQw4StateEngineBind eb;
        std::vector<ScarQw4StateLayerBind> lbs;
        if (qw4_metal_build_state_bind(const_cast<ScarQw4MetalEngine*>(eng), &eb, &lbs) == 0) {
            h = scar_qw4_state_compute_geom_hash(&eb);
        }
    }
    return h;
}

size_t scar_qw4_metal_state_snapshot_bytes(const ScarQw4MetalEngine* eng) {
    if (eng == nullptr) return 0u;
    size_t n = 0u;
    @autoreleasepool {
        ScarQw4StateEngineBind eb;
        std::vector<ScarQw4StateLayerBind> lbs;
        if (qw4_metal_build_state_bind(const_cast<ScarQw4MetalEngine*>(eng), &eb, &lbs) == 0) {
            n = scar_qw4_state_calc_total_bytes(&eb);
        }
    }
    return n;
}

int scar_qw4_metal_save_state_mem(
    const ScarQw4MetalEngine* eng,
    uint8_t* dst,
    size_t dst_cap,
    size_t* out_written
) {
    if (out_written != nullptr) *out_written = 0u;
    if (eng == nullptr || eng->state_poisoned) return -1;
    int rc = -1;
    @autoreleasepool {
        ScarQw4StateEngineBind eb;
        std::vector<ScarQw4StateLayerBind> lbs;
        if (qw4_metal_build_state_bind(const_cast<ScarQw4MetalEngine*>(eng), &eb, &lbs) == 0) {
            rc = scar_qw4_state_pack_mem(&eb, dst, dst_cap, out_written);
        }
    }
    return rc;
}

static void qw4_metal_post_load_state_cleanup(ScarQw4MetalEngine* eng) {
    if (eng->d_h_state != nil) {
        memset([eng->d_h_state contents], 0, [eng->d_h_state length]);
    }
    if (eng->d_sc_intra_q15 != nil) {
        memset([eng->d_sc_intra_q15 contents], 0, [eng->d_sc_intra_q15 length]);
    }
    memset(eng->bank_write_tags, 0, sizeof(eng->bank_write_tags));
    qw4_metal_clear_drain_ring(eng);
    eng->state_poisoned = false;
}

int scar_qw4_metal_load_state_mem(
    ScarQw4MetalEngine* eng,
    const uint8_t* src,
    size_t src_len,
    int verify_crc
) {
    if (eng == nullptr) return -1;
    int rc = -1;
    @autoreleasepool {
        ScarQw4StateEngineBind eb;
        std::vector<ScarQw4StateLayerBind> lbs;
        if (qw4_metal_build_state_bind(eng, &eb, &lbs) == 0) {
            rc = scar_qw4_state_unpack_mem(&eb, src, src_len, verify_crc);
            if (rc == 0) qw4_metal_post_load_state_cleanup(eng);
        }
    }
    return rc;
}

int scar_qw4_metal_save_state_file(const ScarQw4MetalEngine* eng, const char* path) {
    if (eng == nullptr || eng->state_poisoned) return -1;
    int rc = -1;
    @autoreleasepool {
        ScarQw4StateEngineBind eb;
        std::vector<ScarQw4StateLayerBind> lbs;
        if (qw4_metal_build_state_bind(const_cast<ScarQw4MetalEngine*>(eng), &eb, &lbs) == 0) {
            rc = scar_qw4_state_save_file_bind(&eb, path);
        }
    }
    return rc;
}

int scar_qw4_metal_load_state_file(ScarQw4MetalEngine* eng, const char* path, int verify_crc) {
    if (eng == nullptr) return -1;
    int rc = -1;
    @autoreleasepool {
        ScarQw4StateEngineBind eb;
        std::vector<ScarQw4StateLayerBind> lbs;
        if (qw4_metal_build_state_bind(eng, &eb, &lbs) == 0) {
            rc = scar_qw4_state_load_file_bind(&eb, path, verify_crc);
            if (rc == 0) qw4_metal_post_load_state_cleanup(eng);
        }
    }
    return rc;
}

/* Wave 2J-3/2L-1/2M-1 DRY: Single-source ScarGpuQw4ScacheParams initializer for chunked precomp/recall/commit. */
static ScarGpuQw4ScacheParams qw4_init_scache_chunk_params(
    const ScarQw4MetalEngine* eng,
    const Qw4MtlLayer& ly,
    uint64_t step0,
    uint32_t wb,
    uint32_t has_uscar_bits,
    uint32_t extra_ctrl,
    uint32_t t_cnt
) {
    ScarGpuQw4ScacheParams psp;
    scar_qw4_init_gpu_scache_params(
        &psp,
        eng->info.d_model, ly.qsa_h_kv_sub, ly.qsa_o_in, ly.qsa_kv_out,
        ly.qsa_sub_d, ly.qsa_hd, ly.qsa_n_q, ly.qsa_n_kv,
        0u, 0u, has_uscar_bits, &eng->cfg, step0, wb, eng->bank_write_tags,
        extra_ctrl | scar_core_qw4_pack_sc_pre_ctrl(1, t_cnt));
    return psp;
}

/* Wave 2L-1 DRY: Single-source clamped threadgroup width for k_qw4_scache_score_precomp (6p). */
static inline NSUInteger qw4_scache_precomp_tg(const ScarQw4MetalEngine* eng) {
    if (eng == nullptr || eng->pso_scache_score_precomp == nil) return 0u;
    return scar_metal_clamped_tg_prefer_simd32(eng->pso_scache_score_precomp, 128u);
}

/* Wave 2L-1 DRY: Single-source SCACHE_PREP_Q_SO2 + k_qw4_scache_score_precomp (6p) pair encoder shared by
 * qw4_metal_encode_layer_attn_batch (prefill/spec) and qw4_encode_scache_mh_step (B=1 decode biorth >= 2048). */
static ScarGpuQw4ScacheParams qw4_encode_scache_score_precomp_pair(
    const ScarQw4MetalEngine* eng,
    id<MTLComputeCommandEncoder> enc,
    const Qw4MtlLayer& ly,
    uint64_t step0,
    uint32_t wb,
    uint32_t has_uscar_bits,
    uint32_t t_cnt,
    NSUInteger q0_off,
    id<MTLBuffer> sc_k_buf,
    NSUInteger sc_k_off,
    NSUInteger o0_off,
    bool use_chunk,
    bool spec_mode
) {
    const NSUInteger pre_tg     = qw4_scache_precomp_tg(eng);
    const uint32_t q_stride     = (ly.qsa_has_gate != 0u) ? (2u * ly.qsa_o_in) : ly.qsa_o_in;
    const uint32_t sc_rl_p      = std::min(std::max(eng->cfg.ring_len, 1u), (uint32_t)SCAR_QW4_MAX_RING_LEN);
    const uint32_t sc_bmax_p    = std::min(std::max(eng->cfg.biorth_slots, 1u), (uint32_t)SCAR_QW4_MAX_BIORTH_TOTAL_SLOTS);
    const NSUInteger k_tiles    = std::max<NSUInteger>(
        1u, ((NSUInteger)sc_rl_p + (NSUInteger)sc_bmax_p + (NSUInteger)SCAR_QW4_SC_PRE_SGM_K_TILE - 1u) /
            (NSUInteger)SCAR_QW4_SC_PRE_SGM_K_TILE);
    const NSUInteger qprep_tg   = scar_metal_clamped_tg_256(eng->pso_elem_op);
    const NSUInteger we_len     = [eng->d_work_e length];
    const uint64_t qpre_bytes   = scar_core_qw4_q_pre_f16_bytes(t_cnt, ly.qsa_n_q, ly.qsa_hd);
    const bool use_q_pre_f16    = eng->supports_sgm && (pre_tg == 128u) &&
                                  (t_cnt >= 2u) && (ly.qsa_hd >= SCAR_QW4_Q_PRE_F16_MIN_HD) &&
                                  (t_cnt <= (uint32_t)SCAR_QW4_SC_PRE_BLK) &&
                                  (o0_off <= we_len) && (qpre_bytes <= (uint64_t)(we_len - o0_off));

    ScarGpuQw4ElemParams qep = {};
    qep.dim        = ly.qsa_hd;
    qep.num_groups = ly.qsa_n_q;
    qep.group_dim  = q_stride;
    qep.mode       = SCAR_QW4_ELEM_MODE_SCACHE_PREP_Q_SO2;
    qep.aux0       = (uint32_t)step0;
    qep.aux1       = scar_core_so2_eff_dim(eng->cfg.so2_phase_dim, ly.qsa_hd) |
                     (use_q_pre_f16 ? (uint32_t)SCAR_QW4_SO2_PREP_QPRE_F16_BIT : 0u);
    qep.alpha      = eng->cfg.so2_base_freq;
    [enc setComputePipelineState:eng->pso_elem_op];
    [enc setBytes:&qep length:sizeof(qep) atIndex:0];
    [enc setBuffer:eng->d_work_a offset:q0_off atIndex:1];
    [enc setBuffer:(use_chunk ? sc_k_buf : eng->d_dummy) offset:(use_chunk ? sc_k_off : 0u) atIndex:2];
    [enc setBuffer:eng->d_dummy offset:0 atIndex:3];
    [enc setBuffer:eng->d_work_d offset:0 atIndex:4];
    [enc setBuffer:(use_q_pre_f16 ? eng->d_work_e : eng->d_dummy) offset:(use_q_pre_f16 ? o0_off : 0u) atIndex:5];
    [enc setBuffer:eng->d_dummy offset:0 atIndex:6];
    const NSUInteger prep_gx = (NSUInteger)std::max(ly.qsa_n_q, 1u) +
                               (use_chunk ? (NSUInteger)std::max(ly.qsa_n_kv, 1u) : 0u);
    [enc dispatchThreadgroups:MTLSizeMake(prep_gx, (NSUInteger)t_cnt, 1)
        threadsPerThreadgroup:MTLSizeMake(qprep_tg, 1, 1)];
    qw4_enc_barrier(enc);

    const uint32_t pre_extra_ctrl =
        (ly.qsa_has_gate ? (uint32_t)SCAR_QW4_SC_CTRL_HAS_Q_GATE : 0u) |
        (use_q_pre_f16 ? (uint32_t)SCAR_QW4_SC_CTRL_Q_PRE_F16 : 0u) |
        (spec_mode ? (uint32_t)SCAR_QW4_SC_CTRL_SPEC_Q15_STASH : 0u) |
        (use_chunk ? (uint32_t)SCAR_QW4_SC_CTRL_CHUNK_BIT : 0u);
    ScarGpuQw4ScacheParams psp = qw4_init_scache_chunk_params(
        eng, ly, step0, wb, has_uscar_bits, pre_extra_ctrl, t_cnt);
    [enc setComputePipelineState:eng->pso_scache_score_precomp];
    [enc setBytes:&psp length:sizeof(psp) atIndex:0];
    [enc setBuffer:eng->d_work_d offset:0 atIndex:1];
    [enc setBuffer:ly.sc_ring_k offset:0 atIndex:2];
    [enc setBuffer:ly.sc_biorth_k offset:0 atIndex:3];
    [enc setBuffer:ly.sc_meta_buf offset:0 atIndex:4];
    [enc setBuffer:ly.sc_ring_attn_q15 offset:0 atIndex:5];
    [enc setBuffer:eng->d_sc_pre_scores offset:0 atIndex:6];
    [enc setBuffer:eng->d_sc_dirty_log offset:0 atIndex:7];
    [enc setBuffer:ly.sc_biorth_knorm offset:0 atIndex:8];
    [enc setBuffer:(use_q_pre_f16 ? eng->d_work_e : eng->d_dummy) offset:(use_q_pre_f16 ? o0_off : 0u) atIndex:9];
    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)std::max(ly.qsa_n_kv, 1u), k_tiles, 1)
        threadsPerThreadgroup:MTLSizeMake(pre_tg, 1, 1)];
    return psp;
}

/* DRY single-source encoder for 1 SCache MH token step (6a prep/ring + conditional multi-TG 6b Local-16 Biorth + optional B=1 exact FP32 6p + 6c recall + optional .uscar v2). */
static void qw4_encode_scache_mh_step(
    ScarQw4MetalEngine* eng,
    id<MTLComputeCommandEncoder> enc,
    const Qw4MtlLayer& ly,
    uint64_t step_idx,
    uint32_t step_flags,
    bool is_anchor_layer,
    bool mute_uscar,
    NSUInteger q_off,
    NSUInteger kv_off,
    NSUInteger o_off,
    uint32_t uscar_count_hits,
    NSUInteger uscar_hit_off,
    bool q_norm_hoisted = false,
    bool pre_en = false,
    uint32_t pre_sub_b = 0u,
    bool decode_pre_en = false
) {
    const bool want_capture = is_anchor_layer && (eng->d_cap_qy != nil);
    const bool want_uscar_q = is_anchor_layer && qw4_metal_has_active_uscar(eng, mute_uscar);
    const bool want_qu      = want_uscar_q || (eng->has_uscar && want_capture);
    const bool want_drain   = qw4_metal_want_uscar_drain(eng, ly, is_anchor_layer, mute_uscar);
    const uint32_t nb       = (eng->cfg.num_ring_banks > 0u) ? eng->cfg.num_ring_banks : 1u;
    const uint32_t wb       = (nb >= 2u) ? scar_qw4_step_flags_route_bank(step_flags) : 0u;
    const bool use_pre      = pre_en && (eng->d_sc_pre_scores != nil) && (eng->d_sc_dirty_log != nil);
    /* Wave 2L-1: For B=1 decode once Biorth is active (step_idx >= ring_len + sink_len) with biorth >= 2048,
     * run exact 0.0-ULP FP32 6p (t_blk=1) between 6b and 6c so biorth_k is read 1x per KV head (not 8x),
     * while short contexts (bcnt == 0) pay 0 extra GPU dispatches! */
    const bool use_decode_pre = decode_pre_en && !use_pre && (o_off == 0u) && (eng->cfg.biorth_slots >= 2048u) &&
                                (step_idx >= (uint64_t)eng->cfg.ring_len + (uint64_t)eng->cfg.sink_len) &&
                                (eng->d_sc_pre_scores != nil) &&
                                (eng->d_sc_dirty_log != nil) && (ly.qsa_hd <= SCAR_QW4_MAX_HEAD_DIM) &&
                                (ly.qsa_n_kv > 0u) && ((ly.qsa_n_q % ly.qsa_n_kv) == 0u) &&
                                (qw4_scache_precomp_tg(eng) >= 32u);
    const uint32_t has_u = (want_qu ? SCAR_QW4_SC_USCAR_BIT_QUERY : 0u) |
                           (want_drain ? SCAR_QW4_SC_USCAR_BIT_DRAIN : 0u);

    ScarGpuQw4ScacheParams sp;
    scar_qw4_init_gpu_scache_params(
        &sp,
        eng->info.d_model, ly.qsa_h_kv_sub, ly.qsa_o_in, ly.qsa_kv_out,
        ly.qsa_sub_d, ly.qsa_hd, ly.qsa_n_q, ly.qsa_n_kv,
        (!q_norm_hoisted && ly.qsa_q_norm.present) ? ly.qsa_hd : 0u,
        (!q_norm_hoisted && ly.qsa_k_norm.present) ? ly.qsa_hd : 0u,
        has_u, &eng->cfg, step_idx, wb, eng->bank_write_tags,
        scar_core_qw4_pack_sc_pre_ctrl(use_pre ? 1 : 0, pre_sub_b));

    id<MTLBuffer> sink_k_buf = (ly.sc_sink_k != nil) ? ly.sc_sink_k : eng->d_dummy;
    id<MTLBuffer> sink_v_buf = (ly.sc_sink_v != nil) ? ly.sc_sink_v : eng->d_dummy;
    id<MTLBuffer> dirty_buf  = use_pre ? eng->d_sc_dirty_log : eng->d_dummy;
    id<MTLBuffer> pre_buf    = (eng->d_sc_pre_scores != nil) ? eng->d_sc_pre_scores : eng->d_dummy;

    [enc setComputePipelineState:eng->pso_scache_update];
    [enc setBytes:&sp length:sizeof(sp) atIndex:0];
    [enc setBuffer:eng->d_work_a offset:q_off atIndex:1];
    [enc setBuffer:eng->d_work_b offset:kv_off atIndex:2];
    [enc setBuffer:eng->d_work_c offset:kv_off atIndex:3];
    if (sp.q_norm_dim > 0u) [enc setBuffer:ly.qsa_q_norm.buf offset:ly.qsa_q_norm.rel_off atIndex:4];
    else                    [enc setBuffer:eng->d_dummy offset:0 atIndex:4];
    if (sp.k_norm_dim > 0u) [enc setBuffer:ly.qsa_k_norm.buf offset:ly.qsa_k_norm.rel_off atIndex:5];
    else                    [enc setBuffer:eng->d_dummy offset:0 atIndex:5];
    [enc setBuffer:ly.sc_w_fast offset:0 atIndex:6];
    [enc setBuffer:ly.sc_ring_k offset:0 atIndex:7];
    [enc setBuffer:ly.sc_ring_v offset:0 atIndex:8];
    [enc setBuffer:ly.sc_ring_attn_q15 offset:0 atIndex:9];
    [enc setBuffer:eng->d_work_sc offset:0 atIndex:10];
    [enc setBuffer:ly.sc_meta_buf offset:0 atIndex:11];
    [enc setBuffer:sink_k_buf offset:0 atIndex:12];
    [enc setBuffer:sink_v_buf offset:0 atIndex:13];
    [enc setBuffer:dirty_buf offset:0 atIndex:14];
    [enc setBuffer:eng->d_dummy offset:0 atIndex:15];
    [enc setBuffer:(eng->has_uscar ? eng->d_uscar_q : eng->d_dummy) offset:0 atIndex:16];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(scar_metal_clamped_tg_256_prefer_simd32(eng->pso_scache_update), 1, 1)];
    qw4_enc_barrier(enc);

    /* Wave L1 (L-C): Multi-TG parallel Sparse Active-Set Local Biorth (k <= 16, 13 buffers, 0 persistent G^{-1}, <= 7.0 KiB SRAM) */
    if (scar_qw4_should_dispatch_biorth(eng->cfg.ring_banks, nb, wb, eng->cfg.ring_len, eng->cfg.sink_len, eng->cfg.biorth_slots, step_idx)) {
        const NSUInteger bio_tg = scar_metal_clamped_tg_256_prefer_simd32(eng->pso_scache_biorth);
        [enc setComputePipelineState:eng->pso_scache_biorth];
        [enc setBytes:&sp length:sizeof(sp) atIndex:0];
        [enc setBuffer:eng->d_work_sc offset:0 atIndex:1];
        [enc setBuffer:ly.sc_meta_buf offset:0 atIndex:2];
        [enc setBuffer:ly.sc_biorth_k offset:0 atIndex:3];
        [enc setBuffer:ly.sc_biorth_v offset:0 atIndex:4];
        [enc setBuffer:ly.sc_biorth_knorm offset:0 atIndex:5];
        [enc setBuffer:ly.sc_biorth_sal offset:0 atIndex:6];
        [enc setBuffer:ly.sc_biorth_birth offset:0 atIndex:7];
        [enc setBuffer:ly.sc_biorth_u_loo offset:0 atIndex:8];
        [enc setBuffer:ly.sc_biorth_attn_q15 offset:0 atIndex:9];
        [enc setBuffer:(want_drain ? ly.sc_drain_buf  : eng->d_dummy) offset:0 atIndex:10];
        [enc setBuffer:(want_drain ? ly.sc_drain_meta : eng->d_dummy) offset:0 atIndex:11];
        [enc setBuffer:dirty_buf offset:0 atIndex:12];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)std::max(ly.qsa_n_kv, 1u), 1, 1)
            threadsPerThreadgroup:MTLSizeMake(bio_tg, 1, 1)];
        qw4_enc_barrier(enc);
    }

    /* Wave 2L-1: Exact 0.0-ULP FP32 6p (t_blk=1) between 6b and 6c (6a/6b ran with pre_en=0 + d_dummy; 6p zeroes d_sc_dirty_log!). */
    ScarGpuQw4ScacheParams sp_rec = sp;
    id<MTLBuffer> rec_dirty_buf   = dirty_buf;
    if (use_decode_pre) {
        (void)qw4_encode_scache_score_precomp_pair(
            eng, enc, ly, step_idx, wb, 0u,
            1u, q_off, eng->d_dummy, 0u, o_off, false, false);
        qw4_enc_barrier(enc);
        sp_rec.bank_ctrl_flags = (sp.bank_ctrl_flags & ~(uint32_t)(SCAR_QW4_SC_CTRL_PRE_EN_BIT |
                                  (SCAR_QW4_SC_CTRL_PRE_SUB_MASK << SCAR_QW4_SC_CTRL_PRE_SUB_SHIFT))) |
                                 scar_core_qw4_pack_sc_pre_ctrl(1, 0u);
        rec_dirty_buf = eng->d_sc_dirty_log;
    }

    const bool use_per_kv_u = want_uscar_q &&
        (scar_core_qw4_uscar_per_kv_enabled(ly.qsa_n_kv, ly.qsa_hd, eng->info.d_model) != 0);
    const uint32_t q_rows_u = want_uscar_q
        ? scar_core_qw4_uscar_query_rows(ly.qsa_n_q, ly.qsa_n_kv, ly.qsa_hd, eng->info.d_model) : 0u;
    if (use_per_kv_u) {
        sp_rec.has_uscar |= SCAR_QW4_SC_USCAR_BIT_DISP_GATE;
    }

    [enc setComputePipelineState:eng->pso_scache_recall];
    [enc setBytes:&sp_rec length:sizeof(sp_rec) atIndex:0];
    [enc setBuffer:eng->d_work_a offset:q_off atIndex:1];
    [enc setBuffer:ly.sc_w_fast offset:0 atIndex:2];
    [enc setBuffer:ly.sc_ring_k offset:0 atIndex:3];
    [enc setBuffer:ly.sc_ring_v offset:0 atIndex:4];
    [enc setBuffer:ly.sc_biorth_v offset:0 atIndex:5];
    [enc setBuffer:ly.sc_biorth_k offset:0 atIndex:6];
    [enc setBuffer:ly.sc_meta_buf offset:0 atIndex:7];
    [enc setBuffer:eng->d_work_e offset:o_off atIndex:8];
    [enc setBuffer:sink_k_buf offset:0 atIndex:9];
    [enc setBuffer:sink_v_buf offset:0 atIndex:10];
    [enc setBuffer:ly.sc_ring_attn_q15 offset:0 atIndex:11];
    [enc setBuffer:ly.sc_biorth_attn_q15 offset:0 atIndex:12];
    [enc setBuffer:pre_buf offset:0 atIndex:13];
    [enc setBuffer:rec_dirty_buf offset:0 atIndex:14];
    [enc setBuffer:ly.sc_biorth_knorm offset:0 atIndex:15];
    [enc setBuffer:(use_per_kv_u ? eng->d_uscar_tmp : eng->d_dummy)
            offset:(use_per_kv_u ? (NSUInteger)((size_t)q_rows_u * (size_t)eng->info.d_model * sizeof(float)) : 0u)
           atIndex:16];
    const NSUInteger rec_tg = scar_metal_clamped_tg_256_prefer_simd32(eng->pso_scache_recall);
    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)std::max(ly.qsa_n_q, 1u), 1, 1)
        threadsPerThreadgroup:MTLSizeMake(rec_tg, 1, 1)];

    /* .uscar v2 query only reads d_uscar_q / d_work_sc (written by 6a before barrier) -> overlaps cleanly with 6c recall! */
    if (want_uscar_q) {
        const NSUInteger uq_tg = scar_metal_clamped_tg_256_simd32(eng->pso_uscar_query);
        ScarGpuUscarQueryParams up;
        scar_uscar_init_query_params(
            &eng->uscar_hdr, q_rows_u, uscar_count_hits, (uint64_t)eng->uscar_rw_mm.byte_len, &up);
        [enc setComputePipelineState:eng->pso_uscar_query];
        [enc setBytes:&up length:sizeof(up) atIndex:0];
        [enc setBuffer:(use_per_kv_u ? eng->d_uscar_q : eng->d_work_sc) offset:0 atIndex:1];
        [enc setBuffer:eng->d_e8_lut offset:0 atIndex:2];
        [enc setBuffer:eng->uscar_buf offset:0 atIndex:3];
        [enc setBuffer:eng->d_uscar_tmp offset:0 atIndex:4];
        [enc setBuffer:eng->d_uscar_hits offset:uscar_hit_off atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)q_rows_u, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(uq_tg, 1, 1)];
    }

    if (want_capture) {
        if ((eng->cap_step_counter % eng->cap_stride_tokens) == 0u && eng->cap_cur_obs < eng->cap_max_obs) {
            qw4_enc_barrier(enc);
            ScarGpuQw4ElemParams cep;
            scar_qw4_init_uscar_cap_obs_params(eng->info.d_model, ly.qsa_o_in, ly.qsa_n_kv, ly.qsa_hd, eng->cap_cur_obs, &cep);
            NSUInteger c_tg = scar_metal_clamped_tg_256(eng->pso_elem_op);
            [enc setComputePipelineState:eng->pso_elem_op];
            [enc setBytes:&cep length:sizeof(cep) atIndex:0];
            [enc setBuffer:eng->d_work_sc offset:0 atIndex:1];     /* qu_D[0..D-1] */
            [enc setBuffer:eng->d_work_e offset:o_off atIndex:2];  /* y_sc[0..o_in-1] */
            [enc setBuffer:eng->d_dummy offset:0 atIndex:3];
            [enc setBuffer:eng->d_cap_qy offset:0 atIndex:4];      /* [max_obs, 2*D + 4] */
            [enc setBuffer:eng->d_dummy offset:0 atIndex:5];
            [enc setBuffer:ly.sc_meta_buf offset:0 atIndex:6];     /* innov @ SCAR_QW4_SC_META_INNOV_IDX */
            [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)eng->info.d_model + c_tg - 1u) / c_tg, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(c_tg, 1, 1)];
            eng->cap_cur_obs++;
        }
        eng->cap_step_counter++;
    }
}

/* Wave 2J-3 DRY: Batched final output contraction (FINAL_HC or HC collapse) + optional final_norm + lm_head.
 * B == 1 uses block_gemv (0.0-ULP identical to step_token_ex); B > 1 uses block_gemm (unlocking i4_sgm at B >= 4). */
static void qw4_encode_final_logits_batch(
    ScarQw4MetalEngine* eng,
    id<MTLComputeCommandEncoder> enc,
    id<MTLBuffer> h_buf,
    NSUInteger h_off,
    uint32_t B,
    id<MTLBuffer> out_logits_buf,
    bool h_tmp_pre_normed = false
) {
    const uint32_t D = eng->info.d_model;
    const uint32_t V = eng->info.vocab_size;
    id<MTLBuffer> lm_in = h_buf;
    NSUInteger lm_off   = h_off;
    if (eng->has_final_hc) {
        const Qw4MtlRawSlot* fn_opt = eng->final_norm.present ? &eng->final_norm : nullptr;
        qw4_encode_hc_mix_input(eng, enc, h_buf, h_off, eng->final_hc_norm, eng->final_hc_down,
                                eng->final_hc_up, nullptr, eng->d_x_norm, nil, B, 0u, 0u,
                                fn_opt, (B == 1u && h_tmp_pre_normed));
        lm_in  = eng->d_x_norm;
        lm_off = 0u;
    } else {
        id<MTLBuffer> final_in = h_buf;
        NSUInteger final_off   = h_off;
        if (eng->info.hc_count > 1u) {
            ScarGpuQw4ElemParams ep = {};
            ep.dim        = D;
            ep.num_groups = eng->info.hc_count;
            ep.mode       = SCAR_QW4_ELEM_MODE_HC_COLLAPSE;
            NSUInteger e_tg = scar_metal_clamped_tg_256(eng->pso_elem_op);
            [enc setComputePipelineState:eng->pso_elem_op];
            [enc setBytes:&ep length:sizeof(ep) atIndex:0];
            [enc setBuffer:h_buf offset:h_off atIndex:1];
            [enc setBuffer:eng->d_dummy offset:0 atIndex:2];
            [enc setBuffer:eng->d_dummy offset:0 atIndex:3];
            [enc setBuffer:eng->d_x_in offset:0 atIndex:4];
            [enc setBuffer:eng->d_dummy offset:0 atIndex:5];
            [enc setBuffer:eng->d_dummy offset:0 atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)D + e_tg - 1u) / e_tg, (NSUInteger)B, 1)
                threadsPerThreadgroup:MTLSizeMake(e_tg, 1, 1)];
            qw4_enc_barrier(enc);
            final_in  = eng->d_x_in;
            final_off = 0u;
        }
        lm_in  = final_in;
        lm_off = final_off;
        if (eng->final_norm.present) {
            qw4_encode_rms_2e(eng, enc, final_in, &eng->final_norm, 1u, D, 0u, 1u, eng->d_x_norm, final_off, B);
            qw4_enc_barrier(enc);
            lm_in  = eng->d_x_norm;
            lm_off = 0u;
        }
    }
    if (B <= 1u) {
        qw4_encode_block_gemv(eng, enc, eng->lm_head, lm_in, lm_off, out_logits_buf, 0u);
    } else {
        qw4_encode_block_gemm(eng, enc, eng->lm_head, lm_in, lm_off, out_logits_buf, 0u, B, V);
    }
}

/* Wave 2J-3 DRY: Single-position 3-Stage Parallel Sovereign Post-Transformer Readout
 * (Exact Tsallis-1.5 + Zero-Sync m_8 Auto-Temp + 0xFFFFFFFFu Vacuum + Noble-8 QMC). */
static void qw4_encode_sample_one(
    ScarQw4MetalEngine* eng,
    id<MTLComputeCommandEncoder> enc,
    id<MTLBuffer> logits_buf,
    NSUInteger logits_off,
    id<MTLBuffer> recent_buf,
    NSUInteger recent_off,
    id<MTLBuffer> meta_buf,
    NSUInteger meta_off,
    const ScarGpuQw4SampleParams& sp
) {
    [enc setComputePipelineState:eng->pso_sample_s1];
    [enc setBytes:&sp length:sizeof(sp) atIndex:0];
    [enc setBuffer:logits_buf offset:logits_off atIndex:1];
    [enc setBuffer:eng->d_logits_work offset:0 atIndex:2];
    [enc setBuffer:recent_buf offset:recent_off atIndex:3];
    [enc setBuffer:eng->d_samp_tg_fin offset:0 atIndex:4];
    [enc setBuffer:eng->d_samp_tg_zmax offset:0 atIndex:5];
    [enc setBuffer:eng->d_samp_cand_cnt offset:0 atIndex:6];
    [enc setBuffer:eng->d_samp_tg_top8 offset:0 atIndex:7];
    [enc setBuffer:eng->d_samp_tg_t8cnt offset:0 atIndex:8];
    [enc dispatchThreadgroups:MTLSizeMake(SCAR_QW4_SAMP_NUM_TGS, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(scar_metal_clamped_tg_256(eng->pso_sample_s1), 1, 1)];
    qw4_enc_barrier(enc);

    [enc setComputePipelineState:eng->pso_sample_s2];
    [enc setBytes:&sp length:sizeof(sp) atIndex:0];
    [enc setBuffer:eng->d_logits_work offset:0 atIndex:1];
    [enc setBuffer:eng->d_samp_tg_fin offset:0 atIndex:2];
    [enc setBuffer:eng->d_samp_tg_zmax offset:0 atIndex:3];
    [enc setBuffer:eng->d_samp_cand_cnt offset:0 atIndex:4];
    [enc setBuffer:eng->d_samp_cand_idx offset:0 atIndex:5];
    [enc setBuffer:eng->d_samp_cand_val offset:0 atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake(SCAR_QW4_SAMP_NUM_TGS, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(scar_metal_clamped_tg_256(eng->pso_sample_s2), 1, 1)];
    qw4_enc_barrier(enc);

    [enc setComputePipelineState:eng->pso_sample_s3];
    [enc setBytes:&sp length:sizeof(sp) atIndex:0];
    [enc setBuffer:eng->d_logits_work offset:0 atIndex:1];
    [enc setBuffer:eng->d_probs_work offset:0 atIndex:2];
    [enc setBuffer:eng->d_samp_tg_fin offset:0 atIndex:3];
    [enc setBuffer:eng->d_samp_tg_zmax offset:0 atIndex:4];
    [enc setBuffer:eng->d_samp_cand_cnt offset:0 atIndex:5];
    [enc setBuffer:eng->d_samp_cand_idx offset:0 atIndex:6];
    [enc setBuffer:eng->d_samp_cand_val offset:0 atIndex:7];
    [enc setBuffer:meta_buf offset:meta_off atIndex:8];
    [enc setBuffer:eng->d_samp_tg_top8 offset:0 atIndex:9];
    [enc setBuffer:eng->d_samp_tg_t8cnt offset:0 atIndex:10];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(scar_metal_clamped_tg_256(eng->pso_sample_s3), 1, 1)];
}

/* DRY helper: Root output contraction + lm_head + 3-stage Tsallis-1.5 sampler for B=1.
 * Shared identically by scar_qw4_metal_step_token_ex (h_buf=d_h_state, h_off=0) & scar_qw4_metal_prefill_tokens (last token slice). */
extern "C++" SCAR_MTL_INTERNAL void qw4_encode_final_readout(
    ScarQw4MetalEngine* eng,
    id<MTLComputeCommandEncoder> enc,
    id<MTLBuffer> h_buf,
    NSUInteger h_off,
    uint64_t readout_step_idx,
    bool h_tmp_pre_normed
) {
    qw4_encode_final_logits_batch(eng, enc, h_buf, h_off, 1u, eng->d_logits, h_tmp_pre_normed);
    qw4_enc_barrier(enc);
    ScarGpuQw4SampleParams sp;
    const uint32_t* rec_p = (eng->d_recent_tokens != nil)
        ? static_cast<const uint32_t*>([eng->d_recent_tokens contents])
        : nullptr;
    scar_qw4_init_gpu_sample_params(&sp, eng->info.vocab_size, &eng->cfg, eng->recent_len, eng->recent_pos, rec_p, readout_step_idx);
    qw4_encode_sample_one(eng, enc, eng->d_logits, 0u, eng->d_recent_tokens, 0u, eng->d_sample_meta, 0u, sp);
}

/* Wave 2J-3 DRY: Single-source SCache innovation collector (shared by qw4_populate_step_metrics & spec_verify_tokens). */
static void qw4_collect_scache_innov(
    const ScarQw4MetalEngine* eng,
    double* out_sum,
    uint32_t* out_cnt
) {
    double sum = 0.0;
    uint32_t cnt = 0u;
    for (const Qw4MtlLayer& ly : eng->layers) {
        if (ly.has_scache && ly.sc_meta_buf != nil) {
            const uint32_t* lm = static_cast<const uint32_t*>([ly.sc_meta_buf contents]);
            sum += (double)scar_bits_to_f32(lm[SCAR_QW4_SC_META_INNOV_IDX]);
            cnt++;
        }
    }
    *out_sum = sum;
    *out_cnt = cnt;
}

/* Apex Backbone: pre-CB host pread for streamed RAW_FP16 embed_tokens (0 B wired RAM; LBA-sorted dedup for B > 1). */
static int qw4_metal_fill_host_embed(
    ScarQw4MetalEngine* eng,
    const uint32_t* tok_ids,
    uint32_t B,
    id<MTLBuffer> dst_h_buf
) {
    if (eng == nullptr || !eng->embed_host_pread) return 0;
    if (tok_ids == nullptr || B == 0u || dst_h_buf == nil || eng->embed_pread_stage == nullptr) return -1;
    const int io_fd = (eng->moe_io_fd >= 0) ? eng->moe_io_fd : eng->qw4_zc.fd;
    if (io_fd < 0) return -1;
    const uint32_t D  = eng->info.d_model;
    const uint32_t hc = std::max(eng->info.hc_count, 1u);
    const uint32_t V  = eng->info.vocab_size;
    const size_t row_bytes = (size_t)D * 2u;
    float* h_dst = static_cast<float*>([dst_h_buf contents]);
    if (h_dst == nullptr) return -1;

    auto read_row_into = [&](uint32_t tok, float* out_d) -> int {
        if (tok >= V) return -1;
        size_t lead = 0u, got = 0u;
        const uint64_t row_off = (uint64_t)eng->embed_file_off + (uint64_t)tok * (uint64_t)row_bytes;
        if (qw4_metal_pread_aligned_window(
                io_fd, (uint64_t)eng->qw4_zc.file_len, row_off, row_bytes,
                eng->embed_pread_stage, eng->embed_pread_cap, &lead, &got) != 0 ||
            got < row_bytes) {
            return -1;
        }
        scar_unpack_le16_to_f32_sanitized(eng->embed_pread_stage + lead, D, out_d);
        return 0;
    };

    if (B == 1u) {
        if (read_row_into(tok_ids[0], h_dst) != 0) return -1;
        for (uint32_t s = 1u; s < hc; ++s) {
            memcpy(h_dst + (size_t)s * (size_t)D, h_dst, (size_t)D * sizeof(float));
        }
        return 0;
    }

    if (B > eng->embed_dedup_order.size()) return -1;
    for (uint32_t b = 0u; b < B; ++b) eng->embed_dedup_order[b] = b;
    std::sort(eng->embed_dedup_order.begin(), eng->embed_dedup_order.begin() + (ptrdiff_t)B,
              [&](uint32_t a, uint32_t b) { return tok_ids[a] < tok_ids[b]; });
    const size_t hc_stride = (size_t)hc * (size_t)D;
    for (uint32_t i = 0u; i < B; ) {
        const uint32_t b0  = eng->embed_dedup_order[i];
        const uint32_t tok = tok_ids[b0];
        float* dst0 = h_dst + (size_t)b0 * hc_stride;
        if (read_row_into(tok, dst0) != 0) return -1;
        for (uint32_t s = 1u; s < hc; ++s) {
            memcpy(dst0 + (size_t)s * (size_t)D, dst0, (size_t)D * sizeof(float));
        }
        uint32_t j = i + 1u;
        while (j < B && tok_ids[eng->embed_dedup_order[j]] == tok) {
            const uint32_t bd = eng->embed_dedup_order[j];
            memcpy(h_dst + (size_t)bd * hc_stride, dst0, hc_stride * sizeof(float));
            ++j;
        }
        i = j;
    }
    return 0;
}

/* Wave 2J-3 / Apex DRY: Single-source O(1) embed_tokens encoder (host_pread no-op | RAW_FP16 GPU | SC2D_BLOB GPU). */
static void qw4_encode_embed_lookup(
    const ScarQw4MetalEngine* eng,
    id<MTLComputeCommandEncoder> enc,
    uint32_t mode,
    uint32_t single_token_id,
    uint32_t batch_size,
    id<MTLBuffer> dst_h_buf
) {
    if (eng->embed_host_pread) return; /* Pre-CB host pread already filled dst_h_buf in unified memory! */
    ScarGpuQw4ElemParams ep = {};
    ep.mode       = mode;
    ep.aux0       = single_token_id;
    ep.aux1       = eng->info.hc_count;
    ep.dim        = eng->info.d_model;
    ep.num_groups = eng->info.vocab_size;
    id<MTLBuffer> tok_buf = (mode == 1u) ? eng->d_batch_token_ids : eng->d_dummy;
    if (eng->embed_tokens.is_raw_f16) {
        const NSUInteger tg = scar_metal_clamped_tg_256(eng->pso_raw_f16_embed);
        const NSUInteger gx = ((NSUInteger)eng->info.d_model + tg - 1u) / tg;
        [enc setComputePipelineState:eng->pso_raw_f16_embed];
        [enc setBuffer:eng->embed_tokens.buf offset:eng->embed_tokens.rel_off atIndex:0];
        [enc setBuffer:dst_h_buf offset:0 atIndex:1];
        [enc setBytes:&ep length:sizeof(ep) atIndex:2];
        [enc setBuffer:tok_buf offset:0 atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(gx, (NSUInteger)batch_size, 1)
            threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
        return;
    }
    const uint32_t n_tiles = qw4_gemv_num_tiles(eng->embed_tokens.gp);
    [enc setComputePipelineState:eng->pso_embed];
    [enc setBytes:&eng->embed_tokens.gp length:sizeof(eng->embed_tokens.gp) atIndex:0];
    [enc setBuffer:eng->embed_tokens.buf offset:eng->embed_tokens.rel_off atIndex:1];
    [enc setBuffer:eng->d_e8_lut offset:0 atIndex:2];
    [enc setBuffer:eng->d_d4_lut offset:0 atIndex:3];
    [enc setBuffer:eng->d_signs64 offset:0 atIndex:4];
    [enc setBuffer:dst_h_buf offset:0 atIndex:5];
    [enc setBytes:&ep length:sizeof(ep) atIndex:6];
    [enc setBuffer:tok_buf offset:0 atIndex:7];
    [enc setBuffer:eng->d_e8h10_lut offset:0 atIndex:8];
    [enc dispatchThreadgroups:MTLSizeMake(n_tiles, (NSUInteger)batch_size, 1)
        threadsPerThreadgroup:MTLSizeMake(scar_metal_clamped_tg_256(eng->pso_embed), 1, 1)];
}

static void qw4_encode_embed_batch(
    const ScarQw4MetalEngine* eng,
    id<MTLComputeCommandEncoder> enc,
    uint32_t batch_size
) {
    qw4_encode_embed_lookup(eng, enc, 1u, 0u, batch_size, eng->d_batch_h_state);
}

/* Wave 2J-3 DRY: Single-source 3-kernel DeltaNet batched recurrence encoder (conv1d -> DN_PREP_QK -> recur_batch).
 * Shared by qw4_metal_encode_layer_attn_batch (forward) and scar_qw4_metal_spec_verify_tokens (Phase 4a partial replay). */
static void qw4_encode_deltanet_recur_batch(
    const ScarQw4MetalEngine* eng,
    id<MTLComputeCommandEncoder> enc,
    const Qw4MtlLayer& ly,
    id<MTLBuffer> qkv_buf,
    NSUInteger qkv_off,
    id<MTLBuffer> z_buf,
    id<MTLBuffer> a_buf,
    NSUInteger a_off,
    id<MTLBuffer> b_buf,
    NSUInteger b_off,
    uint32_t conv_pos,
    uint32_t batch_size
) {
    ScarGpuDeltaNetStepParams dp = {};
    dp.d_model     = eng->info.d_model;
    dp.num_k_heads = ly.dn_num_k_heads;
    dp.num_v_heads = ly.dn_num_v_heads;
    dp.k_head_dim  = ly.dn_k_dim;
    dp.v_head_dim  = ly.dn_v_dim;
    dp.conv_kernel = ly.dn_conv_k;
    dp.conv_pos    = conv_pos;
    dp.batch_size  = batch_size;
    dp.has_norm    = ly.dn_norm.present ? 1u : 0u;
    dp.has_z_gate  = ly.dn_in_z.present ? 1u : 0u;

    [enc setComputePipelineState:eng->pso_dn_conv];
    [enc setBytes:&dp length:sizeof(dp) atIndex:0];
    [enc setBuffer:qkv_buf offset:qkv_off atIndex:1];
    [enc setBuffer:ly.dn_conv1d.buf offset:ly.dn_conv1d.rel_off atIndex:2];
    [enc setBuffer:ly.dn_conv_ring offset:0 atIndex:3];
    [enc setBuffer:eng->d_work_e offset:0 atIndex:4];
    const NSUInteger c_tg = scar_metal_clamped_tg(eng->pso_dn_conv, 64u);
    [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)ly.dn_qkv_total + c_tg - 1u) / c_tg, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(c_tg, 1, 1)];

    /* Wave 2G-1: Hoisted SatL2=true Q/K 2^E unit norm + Q rsqrt(kd) inside d_work_e (qkv_conv) */
    {
        ScarGpuQw4ElemParams qkep = {};
        qkep.dim        = ly.dn_k_dim;
        qkep.num_groups = ly.dn_num_k_heads;
        qkep.group_dim  = ly.dn_qkv_total;
        qkep.mode       = SCAR_QW4_ELEM_MODE_DN_PREP_QK;
        qkep.alpha      = 1.0f / sqrtf((float)ly.dn_k_dim);
        [enc setComputePipelineState:eng->pso_elem_op];
        [enc setBytes:&qkep length:sizeof(qkep) atIndex:0];
        [enc setBuffer:eng->d_dummy offset:0 atIndex:1];
        [enc setBuffer:eng->d_dummy offset:0 atIndex:2];
        [enc setBuffer:eng->d_dummy offset:0 atIndex:3];
        [enc setBuffer:eng->d_work_e offset:0 atIndex:4];
        [enc setBuffer:eng->d_dummy offset:0 atIndex:5];
        [enc setBuffer:eng->d_dummy offset:0 atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)(2u * ly.dn_num_k_heads), (NSUInteger)batch_size, 1)
            threadsPerThreadgroup:MTLSizeMake(scar_metal_clamped_tg_256(eng->pso_elem_op), 1, 1)];
    }

    /* Wave 2G-1: Register-resident SIMD-16 DeltaNet recurrence (1 KiB SRAM, 0 barriers in b-loop!) */
    {
        const NSUInteger dn_tg  = scar_metal_clamped_tg(eng->pso_dn_recur_batch, 128u);
        const uint32_t   v_tile = scar_core_qw4_dn_v_tile(ly.dn_k_dim, ly.dn_v_dim, (uint32_t)dn_tg);
        const NSUInteger v_tgs  = ((NSUInteger)ly.dn_v_dim + (NSUInteger)v_tile - 1u) / (NSUInteger)v_tile;
        [enc setComputePipelineState:eng->pso_dn_recur_batch];
        [enc setBytes:&dp length:sizeof(dp) atIndex:0];
        [enc setBuffer:eng->d_work_e offset:0 atIndex:1];
        [enc setBuffer:(z_buf != nil ? z_buf : eng->d_dummy) offset:0 atIndex:2];
        [enc setBuffer:a_buf offset:a_off atIndex:3];
        [enc setBuffer:b_buf offset:b_off atIndex:4];
        [enc setBuffer:ly.dn_a_log.buf offset:ly.dn_a_log.rel_off atIndex:5];
        [enc setBuffer:ly.dn_dt_bias.buf offset:ly.dn_dt_bias.rel_off atIndex:6];
        if (ly.dn_norm.present) [enc setBuffer:ly.dn_norm.buf offset:ly.dn_norm.rel_off atIndex:7];
        else                    [enc setBuffer:eng->d_dummy offset:0 atIndex:7];
        [enc setBuffer:ly.dn_state_s offset:0 atIndex:8];
        [enc setBuffer:eng->d_work_a offset:0 atIndex:9];
        [enc dispatchThreadgroups:MTLSizeMake(ly.dn_num_v_heads, v_tgs, 1)
            threadsPerThreadgroup:MTLSizeMake(dn_tg, 1, 1)];
    }
}

/* Wave 2J-3 DRY: Single-source SCache chunked 6a (Ring/W_fast update) + conditional 6b (Biorth update) encoder.
 * Shared by qw4_metal_encode_layer_attn_batch (prefill) and scar_qw4_metal_spec_verify_tokens (Phase 4b commit). */
static void qw4_encode_scache_chunk_commit(
    const ScarQw4MetalEngine* eng,
    id<MTLComputeCommandEncoder> enc,
    const Qw4MtlLayer& ly,
    const ScarGpuQw4ScacheParams& psp,
    id<MTLBuffer> q_buf,
    NSUInteger q_off,
    id<MTLBuffer> k_buf,
    NSUInteger k_off,
    id<MTLBuffer> v_buf,
    NSUInteger v_off,
    uint32_t nb,
    uint32_t wb,
    uint32_t kb,
    uint64_t last_step_idx
) {
    id<MTLBuffer> sink_k_buf = (ly.sc_sink_k != nil) ? ly.sc_sink_k : eng->d_dummy;
    id<MTLBuffer> sink_v_buf = (ly.sc_sink_v != nil) ? ly.sc_sink_v : eng->d_dummy;
    const bool want_drain    = ((psp.has_uscar & SCAR_QW4_SC_USCAR_BIT_DRAIN) != 0u) &&
                               (ly.sc_drain_buf != nil) && (ly.sc_drain_meta != nil);

    [enc setComputePipelineState:eng->pso_scache_update];
    [enc setBytes:&psp length:sizeof(psp) atIndex:0];
    [enc setBuffer:q_buf offset:q_off atIndex:1];
    [enc setBuffer:k_buf offset:k_off atIndex:2];
    [enc setBuffer:v_buf offset:v_off atIndex:3];
    [enc setBuffer:eng->d_dummy offset:0 atIndex:4];
    [enc setBuffer:eng->d_dummy offset:0 atIndex:5];
    [enc setBuffer:ly.sc_w_fast offset:0 atIndex:6];
    [enc setBuffer:ly.sc_ring_k offset:0 atIndex:7];
    [enc setBuffer:ly.sc_ring_v offset:0 atIndex:8];
    [enc setBuffer:ly.sc_ring_attn_q15 offset:0 atIndex:9];
    [enc setBuffer:eng->d_work_sc offset:0 atIndex:10];
    [enc setBuffer:ly.sc_meta_buf offset:0 atIndex:11];
    [enc setBuffer:sink_k_buf offset:0 atIndex:12];
    [enc setBuffer:sink_v_buf offset:0 atIndex:13];
    [enc setBuffer:eng->d_dummy offset:0 atIndex:14];
    [enc setBuffer:eng->d_sc_intra_q15 offset:0 atIndex:15];
    [enc setBuffer:eng->d_dummy offset:0 atIndex:16];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(scar_metal_clamped_tg_256_prefer_simd32(eng->pso_scache_update), 1, 1)];

    if (scar_qw4_should_dispatch_biorth(eng->cfg.ring_banks, nb, wb, eng->cfg.ring_len,
                                        eng->cfg.sink_len, eng->cfg.biorth_slots, last_step_idx)) {
        const uint32_t b_sub = (eng->cfg.biorth_slots > 0u) ? std::max(eng->cfg.biorth_slots / kb, 1u) : 1u;
        const NSUInteger want_tg = (b_sub <= 64u) ? 64u : ((b_sub <= 128u) ? 128u : 256u);
        const NSUInteger bio_tg  = scar_metal_clamped_tg_prefer_simd32(eng->pso_scache_biorth, want_tg);
        [enc setComputePipelineState:eng->pso_scache_biorth];
        [enc setBytes:&psp length:sizeof(psp) atIndex:0];
        [enc setBuffer:eng->d_work_sc offset:0 atIndex:1];
        [enc setBuffer:ly.sc_meta_buf offset:0 atIndex:2];
        [enc setBuffer:ly.sc_biorth_k offset:0 atIndex:3];
        [enc setBuffer:ly.sc_biorth_v offset:0 atIndex:4];
        [enc setBuffer:ly.sc_biorth_knorm offset:0 atIndex:5];
        [enc setBuffer:ly.sc_biorth_sal offset:0 atIndex:6];
        [enc setBuffer:ly.sc_biorth_birth offset:0 atIndex:7];
        [enc setBuffer:ly.sc_biorth_u_loo offset:0 atIndex:8];
        [enc setBuffer:ly.sc_biorth_attn_q15 offset:0 atIndex:9];
        [enc setBuffer:(want_drain ? ly.sc_drain_buf  : eng->d_dummy) offset:0 atIndex:10];
        [enc setBuffer:(want_drain ? ly.sc_drain_meta : eng->d_dummy) offset:0 atIndex:11];
        [enc setBuffer:eng->d_dummy offset:0 atIndex:12];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)std::max(ly.qsa_n_kv, 1u), (NSUInteger)kb, 1)
            threadsPerThreadgroup:MTLSizeMake(bio_tg, 1, 1)];
    }
}

/* DRY helper: Populate ScarQw4StepMetrics after GPU completion (shared by step_token_ex & prefill_tokens). */
static void qw4_populate_step_metrics(
    const ScarQw4MetalEngine* eng,
    bool skip_readout,
    uint64_t reported_step_idx,
    ScarQw4StepMetrics* out_metrics
) {
    if (eng == nullptr || out_metrics == nullptr) return;
    double innov_sum = 0.0;
    uint32_t innov_cnt = 0u;
    qw4_collect_scache_innov(eng, &innov_sum, &innov_cnt);
    const uint32_t* sm = (!skip_readout && eng->d_sample_meta != nil)
        ? static_cast<const uint32_t*>([eng->d_sample_meta contents]) : nullptr;
    const uint32_t* uh = (eng->d_uscar_hits != nil)
        ? static_cast<const uint32_t*>([eng->d_uscar_hits contents]) : nullptr;
    scar_qw4_populate_gpu_step_metrics(
        skip_readout ? 1 : 0, sm, uh, innov_sum, innov_cnt,
        eng->state_bytes, eng->init_state_bytes, reported_step_idx, out_metrics);
}

/* Wave M4 DRY: Single-source B=1 residual-add + next-HC 2^E RMSNorm lookahead (never fuses across PLE!). */
static void qw4_encode_decode_res_add_maybe_hc(
    ScarQw4MetalEngine* eng,
    id<MTLComputeCommandEncoder> enc,
    uint32_t l,
    bool after_attn,
    bool skip_readout,
    bool* io_h_tmp_ready
) {
    const Qw4MtlLayer& ly = eng->layers[l];
    const Qw4MtlRawSlot* next_hc = nullptr;
    if (eng->info.hc_count == 4u) {
        if (after_attn && ly.has_moe) {
            if (ly.has_hc) next_hc = &ly.hc_mlp_norm;
        } else if (l + 1u < eng->info.num_layers) {
            const Qw4MtlLayer& nly = eng->layers[l + 1u];
            if (!nly.has_ple && nly.has_hc) {
                if (nly.has_deltanet || nly.has_scache) next_hc = &nly.hc_attn_norm;
                else if (nly.has_moe)                   next_hc = &nly.hc_mlp_norm;
            }
        } else if (!skip_readout && eng->has_final_hc && eng->final_hc_norm.present) {
            next_hc = &eng->final_hc_norm;
        }
    }
    if (next_hc != nullptr) {
        qw4_encode_res_add_hc_rms_2e(eng, enc, ly, eng->d_h_state, 0u, *next_hc, eng->d_h_tmp, 1u);
        *io_h_tmp_ready = true;
    } else {
        qw4_encode_res_add(eng, enc, ly, eng->d_h_state, 0u, 1u);
        *io_h_tmp_ready = false;
    }
    qw4_enc_barrier(enc);
}

int scar_qw4_metal_step_token_ex(
    ScarQw4MetalEngine* eng,
    uint32_t token_id,
    uint32_t step_flags,
    float* out_logits_opt,
    ScarQw4StepMetrics* out_metrics
) {
    if (eng == nullptr || eng->state_poisoned || token_id >= eng->info.vocab_size ||
        eng->step_idx >= SCAR_QW4_STATE_MAX_STEP_IDX) {
        return -1;
    }
    if (scar_qw4_validate_step_flags_ex(step_flags, eng->cfg.num_ring_banks, out_logits_opt) != 0) return -1;
    qw4_metal_sync_uscar_if_changed(eng);
    const bool skip_readout = ((step_flags & SCAR_QW4_STEP_SKIP_READOUT) != 0u);
    const uint32_t D = eng->info.d_model;
    const uint32_t V = eng->info.vocab_size;

    /* Prepare EOS-safe 3-token PLE history (committed ONLY after GPU command buffer succeeds!) */
    uint32_t step_ple_hist[3];
    uint32_t commit_ple_hist[3];
    scar_qw4_ple_step_hist(
        eng->ple_tok_hist, token_id,
        eng->has_bpe ? 1 : 0, eng->has_bpe ? eng->bpe_view.hdr.eos_id : 0u, V,
        step_ple_hist, commit_ple_hist);

    int rc = -1;
    uint32_t old_recent_pos = eng->recent_pos;
    uint32_t old_recent_len = eng->recent_len;
    uint32_t old_recent_val = 0u;
    bool committed_any_cb = false;

    @autoreleasepool {
        if (eng->embed_host_pread) {
            if (qw4_metal_fill_host_embed(eng, &token_id, 1u, eng->d_h_state) != 0) {
                return -1;
            }
        }
        if (eng->has_engram && eng->any_ple) {
            float* dst_cat = static_cast<float*>([eng->d_engram_cat contents]);
            if (scar_qw4_decode_engram_reader_step_f32(&eng->eng_reader, step_ple_hist, dst_cat) != 0) {
                return -1;
            }
        }

        /* Record current input token_id BEFORE readout sampling so 1-token self-loops are repulsed immediately */
        uint32_t* rec_p = static_cast<uint32_t*>([eng->d_recent_tokens contents]);
        old_recent_val = rec_p[eng->recent_pos];
        rec_p[eng->recent_pos] = token_id;
        eng->recent_pos = (eng->recent_pos + 1u) % SCAR_QW4_RECENT_RING_CAP;
        if (eng->recent_len < SCAR_QW4_RECENT_RING_CAP) eng->recent_len++;

        uint32_t* uh = static_cast<uint32_t*>([eng->d_uscar_hits contents]);
        memset(uh, 0, SCAR_QW4_HIT_BUF_WORDS * sizeof(uint32_t));

        /* Full Zero-Copy: Pure 1-CB MTLDispatchTypeConcurrent Zero-Sync decode (empirically faster than 4-CB on M2!).
         * Legacy v1 Budgeted MoE LRU keeps serial encoder untouched (re-opens serial encoders per wave in lru_v1.mm). */
        bool h_tmp_ready = false;

        id<MTLCommandBuffer> prev_done = nil;
        id<MTLCommandBuffer> in_flight_cmd = nil;
        id<MTLCommandBuffer> hit_cmd = nil;
        id<MTLCommandBuffer> cmd = [eng->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = (cmd != nil)
            ? (!eng->moe_lru_enabled
                   ? [cmd computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent]
                   : [cmd computeCommandEncoder])
            : nil;
        if (cmd == nil || enc == nil) {
            goto step_fail;
        }

        /* 1. O(1) embed_tokens single-row decode into h_state[hc_count * D] */
        if (!eng->embed_host_pread) {
            qw4_encode_embed_lookup(eng, enc, 0u, token_id, 1u, eng->d_h_state);
            qw4_enc_barrier(enc);
        }

        /* 2. All layers (Pure 1-CB Zero-Sync in Full-ZC) */
        for (uint32_t l = 0u; l < eng->info.num_layers; ++l) {
            Qw4MtlLayer& ly = eng->layers[l];

            /* Optional Layer-1 PLE/Engram fuse (Qwen4MoeTextPLELayer exact equation; 2-way concurrent key || value) */
            if (ly.has_ple) {
                h_tmp_ready = false; /* PLE mutates d_h_state in-place BEFORE hc_attn_norm! */
                const Qw4GemvGroupItem ple_items[2] = {
                    { &ly.ple_key_proj,   eng->d_work_b, 0u },
                    { &ly.ple_value_proj, eng->d_work_c, 0u }
                };
                qw4_encode_block_gemv_group_concurrent(eng, enc, eng->d_engram_cat, 0u, ple_items, 2u);
                qw4_enc_barrier(enc);

                ScarGpuEngramFuseParams fp = {};
                fp.d_model       = D;
                fp.hc_count      = eng->info.hc_count;
                fp.conv_kernel   = ly.ple_conv_k;
                fp.conv_pos      = ly.ple_conv_pos;
                fp.e_dim         = ly.ple_key_proj.rows;
                fp.batch_size    = 1u;
                fp.flags         = (ly.ple_conv_k > 0u ? SCAR_QW4_ENGRAM_FLAG_HAS_CONV : 0u) |
                                   (ly.ple_norm_key.present ? SCAR_QW4_ENGRAM_FLAG_HAS_NORM_KEY : 0u) |
                                   (ly.ple_norm_query.present ? SCAR_QW4_ENGRAM_FLAG_HAS_NORM_QUERY : 0u) |
                                   (ly.ple_norm_conv.present ? SCAR_QW4_ENGRAM_FLAG_HAS_NORM_CONV : 0u);
                fp.conv_dilation = (ly.ple_conv_k > 0u && ly.ple_conv_dil > 0u) ? ly.ple_conv_dil : 1u;
                [enc setComputePipelineState:eng->pso_engram_fuse];
                [enc setBytes:&fp length:sizeof(fp) atIndex:0];
                [enc setBuffer:eng->d_work_b offset:0 atIndex:1];
                [enc setBuffer:eng->d_work_c offset:0 atIndex:2];
                if ((fp.flags & SCAR_QW4_ENGRAM_FLAG_HAS_NORM_KEY) != 0u) [enc setBuffer:ly.ple_norm_key.buf offset:ly.ple_norm_key.rel_off atIndex:3];
                else                                                      [enc setBuffer:eng->d_dummy offset:0 atIndex:3];
                if (ly.ple_conv_k > 0u) {
                    [enc setBuffer:ly.ple_conv1d.buf offset:ly.ple_conv1d.rel_off atIndex:4];
                    [enc setBuffer:ly.ple_conv_ring offset:0 atIndex:5];
                } else {
                    [enc setBuffer:eng->d_dummy offset:0 atIndex:4];
                    [enc setBuffer:eng->d_dummy offset:0 atIndex:5];
                }
                [enc setBuffer:eng->d_h_state offset:0 atIndex:6];
                if ((fp.flags & SCAR_QW4_ENGRAM_FLAG_HAS_NORM_QUERY) != 0u) [enc setBuffer:ly.ple_norm_query.buf offset:ly.ple_norm_query.rel_off atIndex:7];
                else                                                        [enc setBuffer:eng->d_dummy offset:0 atIndex:7];
                if ((fp.flags & SCAR_QW4_ENGRAM_FLAG_HAS_NORM_CONV) != 0u)  [enc setBuffer:ly.ple_norm_conv.buf offset:ly.ple_norm_conv.rel_off atIndex:8];
                else                                                        [enc setBuffer:eng->d_dummy offset:0 atIndex:8];
                [enc setBuffer:eng->d_work_a offset:0 atIndex:9];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(scar_metal_clamped_tg_256(eng->pso_engram_fuse), 1, 1)];
                qw4_enc_barrier(enc);
            }

            /* Attention / Recurrence sublayer */
            if (ly.has_deltanet || ly.has_scache) {
                id<MTLBuffer> norm_in = eng->d_h_state;
                if (ly.has_hc) {
                    const Qw4MtlRawSlot* in_norm = ly.input_norm.present ? &ly.input_norm : nullptr;
                    id<MTLBuffer> hc_out = (in_norm != nullptr) ? eng->d_x_norm : eng->d_x_in;
                    qw4_encode_hc_mix_input(eng, enc, eng->d_h_state, 0u, ly.hc_attn_norm, ly.hc_attn_down,
                                            ly.hc_attn_up, &ly.hc_attn_inject, hc_out, eng->d_hc_inj, 1u, 0u, 0u,
                                            in_norm, h_tmp_ready);
                    h_tmp_ready = false;
                    norm_in = hc_out;
                } else {
                    h_tmp_ready = false;
                    if (ly.input_norm.present) {
                        qw4_encode_rms_2e(eng, enc, eng->d_h_state, &ly.input_norm, 1u, D, 0u, 1u, eng->d_x_norm);
                        qw4_enc_barrier(enc);
                        norm_in = eng->d_x_norm;
                    }
                }

                if (ly.has_deltanet) {
                    /* Wave M3: 4-way concurrent DeltaNet input projections (qkv || z || a || b) */
                    Qw4GemvGroupItem dn_items[4];
                    uint32_t n_dn = 0u;
                    dn_items[n_dn++] = { &ly.dn_in_qkv, eng->d_work_a, 0u };
                    if (ly.dn_in_z.present) dn_items[n_dn++] = { &ly.dn_in_z, eng->d_work_b, 0u };
                    dn_items[n_dn++] = { &ly.dn_in_a, eng->d_work_c, 0u };
                    dn_items[n_dn++] = { &ly.dn_in_b, eng->d_work_d, 0u };
                    qw4_encode_block_gemv_group_concurrent(eng, enc, norm_in, 0u, dn_items, n_dn);
                    qw4_enc_barrier(enc);

                    ScarGpuDeltaNetStepParams dp = {};
                    dp.d_model     = D;
                    dp.num_k_heads = ly.dn_num_k_heads;
                    dp.num_v_heads = ly.dn_num_v_heads;
                    dp.k_head_dim  = ly.dn_k_dim;
                    dp.v_head_dim  = ly.dn_v_dim;
                    dp.conv_kernel = ly.dn_conv_k;
                    dp.conv_pos    = ly.dn_conv_pos;
                    dp.batch_size  = 1u;
                    dp.has_norm    = ly.dn_norm.present ? 1u : 0u;
                    dp.has_z_gate  = ly.dn_in_z.present ? 1u : 0u;

                    /* Wave M4: Fused race-free B=1 DeltaNet Conv1d + Matrix Recurrence (qkv_in=d_work_a, out_y=d_work_e;
                     * geometry guaranteed by scar_core_qw4_can_fuse_dn_conv_recur fail-closed at open!). */
                    [enc setComputePipelineState:eng->pso_dn_conv_recur];
                    [enc setBytes:&dp length:sizeof(dp) atIndex:0];
                    [enc setBuffer:eng->d_work_a offset:0 atIndex:1];
                    [enc setBuffer:(ly.dn_in_z.present ? eng->d_work_b : eng->d_dummy) offset:0 atIndex:2];
                    [enc setBuffer:eng->d_work_c offset:0 atIndex:3];
                    [enc setBuffer:eng->d_work_d offset:0 atIndex:4];
                    [enc setBuffer:ly.dn_a_log.buf offset:ly.dn_a_log.rel_off atIndex:5];
                    [enc setBuffer:ly.dn_dt_bias.buf offset:ly.dn_dt_bias.rel_off atIndex:6];
                    if (ly.dn_norm.present) [enc setBuffer:ly.dn_norm.buf offset:ly.dn_norm.rel_off atIndex:7];
                    else                    [enc setBuffer:eng->d_dummy offset:0 atIndex:7];
                    [enc setBuffer:ly.dn_state_s offset:0 atIndex:8];
                    [enc setBuffer:eng->d_work_e offset:0 atIndex:9];
                    [enc setBuffer:ly.dn_conv1d.buf offset:ly.dn_conv1d.rel_off atIndex:10];
                    [enc setBuffer:ly.dn_conv_ring offset:0 atIndex:11];
                    [enc dispatchThreadgroups:MTLSizeMake(ly.dn_num_v_heads, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(scar_metal_clamped_tg(eng->pso_dn_conv_recur, 128u), 1, 1)];
                    qw4_enc_barrier(enc);

                    qw4_encode_block_gemv(eng, enc, ly.dn_out_proj, eng->d_work_e, 0u, eng->d_sub_out, 0u);
                    qw4_enc_barrier(enc);
                } else {
                    /* Transplanted Sovereign Native GQA SCache MH O(1): 3-way concurrent Q || K || V */
                    const Qw4GemvGroupItem sc_items[3] = {
                        { &ly.qsa_q, (ly.qsa_has_gate != 0u) ? eng->d_work_e : eng->d_work_a, 0u },
                        { &ly.qsa_k, eng->d_work_b, 0u },
                        { &ly.qsa_v, eng->d_work_c, 0u }
                    };
                    qw4_encode_block_gemv_group_concurrent(eng, enc, norm_in, 0u, sc_items, 3u);
                    qw4_enc_barrier(enc);
                    if (ly.qsa_has_gate != 0u) {
                        ScarGpuQw4ElemParams dep = {};
                        dep.dim       = ly.qsa_o_in;
                        dep.group_dim = ly.qsa_hd;
                        dep.mode      = SCAR_QW4_ELEM_MODE_QSA_DEINTERLEAVE;
                        NSUInteger d_tg = scar_metal_clamped_tg_256(eng->pso_elem_op);
                        [enc setComputePipelineState:eng->pso_elem_op];
                        [enc setBytes:&dep length:sizeof(dep) atIndex:0];
                        [enc setBuffer:eng->d_work_e offset:0 atIndex:1];
                        [enc setBuffer:eng->d_dummy offset:0 atIndex:2];
                        [enc setBuffer:eng->d_dummy offset:0 atIndex:3];
                        [enc setBuffer:eng->d_work_a offset:0 atIndex:4];
                        [enc setBuffer:eng->d_dummy offset:0 atIndex:5];
                        [enc setBuffer:eng->d_dummy offset:0 atIndex:6];
                        [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)ly.qsa_o_in + d_tg - 1u) / d_tg, 1, 1)
                            threadsPerThreadgroup:MTLSizeMake(d_tg, 1, 1)];
                        qw4_enc_barrier(enc);
                    }

                    const bool mute_uscar = ((step_flags & SCAR_QW4_STEP_MUTE_USCAR) != 0u);
                    const bool is_anc     = (l == eng->uscar_anchor_layer);
                    qw4_encode_scache_mh_step(eng, enc, ly, eng->step_idx, step_flags, is_anc, mute_uscar,
                                              0u, 0u, 0u, 1u, 0u, false, false, 0u, true);
                    qw4_enc_barrier(enc);

                    /* SCache finish: y_sc[o_in] + optional uscar_tmp (g_u(hq) on Slice(hkv), 0.5 on V_rem/LEGACY) + optional C^1 Q-gate -> d_work_d[o_in] */
                    {
                        const bool use_u = (is_anc && qw4_metal_has_active_uscar(eng, mute_uscar));
                        ScarGpuQw4ElemParams ep;
                        scar_qw4_init_scache_finish_params(
                            ly.qsa_o_in, D, ly.qsa_n_q, ly.qsa_n_kv, ly.qsa_hd, ly.qsa_has_gate, use_u ? 1 : 0, &ep);
                        NSUInteger e_tg = scar_metal_clamped_tg_256(eng->pso_elem_op);
                        [enc setComputePipelineState:eng->pso_elem_op];
                        [enc setBytes:&ep length:sizeof(ep) atIndex:0];
                        [enc setBuffer:eng->d_work_e offset:0 atIndex:1];     /* y_sc[o_in] */
                        [enc setBuffer:eng->d_uscar_tmp offset:0 atIndex:2];  /* uscar_tmp[q_rows*D + n_q] */
                        [enc setBuffer:eng->d_work_a offset:0 atIndex:3];     /* q_raw[2*o_in] */
                        [enc setBuffer:eng->d_work_d offset:0 atIndex:4];     /* y_o_in[o_in] */
                        [enc setBuffer:eng->d_dummy offset:0 atIndex:5];
                        [enc setBuffer:eng->d_dummy offset:0 atIndex:6];
                        [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)ly.qsa_o_in + e_tg - 1u) / e_tg, 1, 1)
                            threadsPerThreadgroup:MTLSizeMake(e_tg, 1, 1)];
                    }
                    qw4_enc_barrier(enc);
                    qw4_encode_block_gemv(eng, enc, ly.qsa_o, eng->d_work_d, 0u, eng->d_sub_out, 0u);
                    qw4_enc_barrier(enc);
                }

                /* Wave M4: Residual add fused with next HC 2^E RMSNorm whenever next consumer is HC (never across PLE!) */
                qw4_encode_decode_res_add_maybe_hc(eng, enc, l, true, skip_readout, &h_tmp_ready);
            }

            /* GPU-Only Zero-Sync MoE Top-K Sublayer */
            if (ly.has_moe) {
                id<MTLBuffer> norm_in = eng->d_h_state;
                if (ly.has_hc) {
                    const Qw4MtlRawSlot* pa_norm = ly.post_attn_norm.present ? &ly.post_attn_norm : nullptr;
                    id<MTLBuffer> hc_out = (pa_norm != nullptr) ? eng->d_x_norm : eng->d_x_in;
                    qw4_encode_hc_mix_input(eng, enc, eng->d_h_state, 0u, ly.hc_mlp_norm, ly.hc_mlp_down,
                                            ly.hc_mlp_up, &ly.hc_mlp_inject, hc_out, eng->d_hc_inj, 1u, 0u, 0u,
                                            pa_norm, h_tmp_ready);
                    h_tmp_ready = false;
                    norm_in = hc_out;
                } else {
                    h_tmp_ready = false;
                    if (ly.post_attn_norm.present) {
                        qw4_encode_rms_2e(eng, enc, eng->d_h_state, &ly.post_attn_norm, 1u, D, 0u, 1u, eng->d_x_norm);
                        qw4_enc_barrier(enc);
                        norm_in = eng->d_x_norm;
                    }
                }

                uint32_t K = std::min(eng->info.moe_top_k, std::min(ly.moe_num_experts, (uint32_t)SCAR_MOE_MAX_TOPK));
                if (K == 0u) K = 1u;
                uint32_t k_eff = K;
                bool use_decode_perm = false;
                if (!eng->moe_lru_enabled) {
                    /* Wave M3/M4 Full Zero-Copy: 7-wave concurrent MoE Shared || Routed (fused C^1 gate_mul!) */
                    qw4_encode_moe_decode_concurrent_layer(eng, enc, ly, norm_in, K);
                } else {
                    qw4_encode_moe_route(eng, enc, ly, norm_in, 0u, 1u, 0u, K);
                    qw4_encode_moe_shared_gate(eng, enc, ly, norm_in);
                    if (qw4_metal_lru_decode_layer(
                            eng, l, ly, K, norm_in,
                            cmd, enc, prev_done, in_flight_cmd, hit_cmd,
                            &committed_any_cb, &k_eff, &use_decode_perm) != 0) {
                        goto step_fail;
                    }
                }

                /* Weighted accumulate (k_eff active routed + shared expert) + residual add (fused with next HC norm!) */
                qw4_encode_moe_accum(eng, enc, ly, k_eff, 1u, use_decode_perm);
                qw4_enc_barrier(enc);
                qw4_encode_decode_res_add_maybe_hc(eng, enc, l, false, skip_readout, &h_tmp_ready);
            }

        }

        /* 3 & 4. Root contraction + lm_head + Tsallis-1.5 readout (skipped on non-final prefill tokens!) */
        if (!skip_readout) {
            qw4_encode_final_readout(eng, enc, eng->d_h_state, 0u, eng->step_idx, h_tmp_ready);
        }

        [enc endEncoding];
        enc = nil;
        committed_any_cb = true;
        rc = scar_metal_commit_and_wait_common(cmd, -1);
        cmd = nil;
        if (!qw4_drain_cb(hit_cmd)) rc = -1;
        if (!qw4_drain_cb(in_flight_cmd)) rc = -1;
        if (rc != 0) {
            goto step_fail;
        }

        /* Commit PLE token history & circular conv positions ONLY after GPU command buffer succeeds */
        memcpy(eng->ple_tok_hist, commit_ple_hist, sizeof(eng->ple_tok_hist));
        for (Qw4MtlLayer& ly : eng->layers) {
            if (ly.has_ple && ly.ple_conv_ring_len > 0u) {
                ly.ple_conv_pos = (ly.ple_conv_pos + 1u) % ly.ple_conv_ring_len;
            }
            if (ly.has_deltanet && ly.dn_conv_k > 0u) {
                ly.dn_conv_pos = (ly.dn_conv_pos + 1u) % ly.dn_conv_k;
            }
        }

        if (!skip_readout && out_logits_opt != nullptr) {
            memcpy(out_logits_opt, [eng->d_logits contents], (size_t)V * sizeof(float));
        }

        if (out_metrics != nullptr) {
            qw4_populate_step_metrics(eng, skip_readout, eng->step_idx, out_metrics);
        }
        eng->step_idx++;
        return 0;

    step_fail:
        if (enc != nil) {
            [enc endEncoding];
            enc = nil;
        }
        (void)qw4_drain_cb(cmd);
        (void)qw4_drain_cb(prev_done);
        (void)qw4_drain_cb(hit_cmd);
        (void)qw4_drain_cb(in_flight_cmd);
        qw4_metal_lru_sync_event_on_fail(eng);
        rec_p[old_recent_pos] = old_recent_val;
        eng->recent_pos = old_recent_pos;
        eng->recent_len = old_recent_len;
        if (committed_any_cb) {
            eng->state_poisoned = true;
        }
        return -1;
    }
}

int scar_qw4_metal_step_token(
    ScarQw4MetalEngine* eng,
    uint32_t token_id,
    float* out_logits_opt,
    ScarQw4StepMetrics* out_metrics
) {
    return scar_qw4_metal_step_token_ex(eng, token_id, 0u, out_logits_opt, out_metrics);
}

/* Stage 2F-3 / Wave 2J-3 / S2 DRY: Single-source per-layer Attention/Recurrence/PLE batched prefill & spec-verify encoder (1 <= B_m <= 128).
 * Operates on slice [m_tok_off .. m_tok_off + B_m - 1] inside d_batch_h_state & d_engram_cat; pure enc (0 CB splits!).
 * When spec_opt != nullptr (Wave 2J-3/S2): binds stash buffers directly as projection outputs (0 mid-layer Blit switches!),
 * forces read-only single-chunk 6p->6c_chunk with SCAR_QW4_SC_CTRL_SPEC_Q15_STASH (sb>=1 stashed to d_spec_q15_stash), and defers SCache commit to Commit CB. */
extern "C++" SCAR_MTL_INTERNAL void qw4_metal_encode_layer_attn_batch(
    ScarQw4MetalEngine* eng,
    uint32_t l,
    uint32_t m_tok_off,
    uint32_t B_m,
    uint64_t micro_base_step,
    bool is_last_global_micro,
    uint32_t step_flags,
    id<MTLComputeCommandEncoder> enc,
    const ScarQw4MetalEngine::Qw4MtlSpecArena* spec_opt
) {
    Qw4MtlLayer& ly   = eng->layers[l];
    const uint32_t D  = eng->info.d_model;
    const uint32_t hc = eng->info.hc_count;
    const NSUInteger h_off = (NSUInteger)((size_t)m_tok_off * (size_t)hc * (size_t)D * sizeof(float));

    /* Optional Layer-1 PLE/Engram: batched Block-GEMM projections + causal dilated conv1d per token b */
    if (ly.has_ple) {
        const uint32_t pr    = ly.ple_key_proj.rows;
        const uint32_t e_dim = ly.ple_key_proj.cols;
        const NSUInteger eng_off = (NSUInteger)((size_t)m_tok_off * (size_t)e_dim * sizeof(float));
        const bool stash_ple_k = (spec_opt != nullptr && spec_opt->d_ple_k_stash != nil &&
                                  ly.ple_conv_k > 0u && ly.ple_conv_ring != nil);
        id<MTLBuffer> ple_k_buf = stash_ple_k ? spec_opt->d_ple_k_stash : eng->d_work_b;
        NSUInteger    ple_k_off = stash_ple_k ? spec_opt->ple_k_off[l] : 0u;
        qw4_encode_block_gemm(eng, enc, ly.ple_key_proj,   eng->d_engram_cat, eng_off, ple_k_buf, ple_k_off, B_m, pr);
        qw4_encode_block_gemm(eng, enc, ly.ple_value_proj, eng->d_engram_cat, eng_off, eng->d_work_c, 0u, B_m, D);

        ScarGpuEngramFuseParams fp = {};
        fp.d_model       = D;
        fp.hc_count      = hc;
        fp.conv_kernel   = ly.ple_conv_k;
        fp.e_dim         = pr;
        fp.batch_size    = 1u;
        fp.flags         = (ly.ple_conv_k > 0u ? SCAR_QW4_ENGRAM_FLAG_HAS_CONV : 0u) |
                           (ly.ple_norm_key.present ? SCAR_QW4_ENGRAM_FLAG_HAS_NORM_KEY : 0u) |
                           (ly.ple_norm_query.present ? SCAR_QW4_ENGRAM_FLAG_HAS_NORM_QUERY : 0u) |
                           (ly.ple_norm_conv.present ? SCAR_QW4_ENGRAM_FLAG_HAS_NORM_CONV : 0u);
        fp.conv_dilation = (ly.ple_conv_k > 0u && ly.ple_conv_dil > 0u) ? ly.ple_conv_dil : 1u;
        const NSUInteger ef_tg = scar_metal_clamped_tg_256(eng->pso_engram_fuse);

        [enc setComputePipelineState:eng->pso_engram_fuse];
        if ((fp.flags & SCAR_QW4_ENGRAM_FLAG_HAS_NORM_KEY) != 0u) [enc setBuffer:ly.ple_norm_key.buf offset:ly.ple_norm_key.rel_off atIndex:3];
        else                                                      [enc setBuffer:eng->d_dummy offset:0 atIndex:3];
        if (ly.ple_conv_k > 0u) {
            [enc setBuffer:ly.ple_conv1d.buf offset:ly.ple_conv1d.rel_off atIndex:4];
            [enc setBuffer:ly.ple_conv_ring offset:0 atIndex:5];
        } else {
            [enc setBuffer:eng->d_dummy offset:0 atIndex:4];
            [enc setBuffer:eng->d_dummy offset:0 atIndex:5];
        }
        if ((fp.flags & SCAR_QW4_ENGRAM_FLAG_HAS_NORM_QUERY) != 0u) [enc setBuffer:ly.ple_norm_query.buf offset:ly.ple_norm_query.rel_off atIndex:7];
        else                                                        [enc setBuffer:eng->d_dummy offset:0 atIndex:7];
        if ((fp.flags & SCAR_QW4_ENGRAM_FLAG_HAS_NORM_CONV) != 0u)  [enc setBuffer:ly.ple_norm_conv.buf offset:ly.ple_norm_conv.rel_off atIndex:8];
        else                                                        [enc setBuffer:eng->d_dummy offset:0 atIndex:8];
        [enc setBuffer:eng->d_work_a offset:0 atIndex:9];
        [enc setBuffer:ple_k_buf offset:ple_k_off atIndex:1];
        [enc setBuffer:eng->d_work_c offset:0 atIndex:2];
        [enc setBuffer:eng->d_batch_h_state offset:h_off atIndex:6];
        fp.conv_pos = (ly.ple_conv_k > 0u && ly.ple_conv_ring_len > 0u)
            ? ((ly.ple_conv_pos + m_tok_off) % ly.ple_conv_ring_len) : 0u;

        if (B_m <= 1u) {
            fp.batch_size = 1u;
            [enc setBytes:&fp length:sizeof(fp) atIndex:0];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(ef_tg, 1, 1)];
        } else {
            const uint32_t n_streams = (hc > 0u && (uint64_t)pr == (uint64_t)hc * (uint64_t)D) ? hc : 1u;
            fp.batch_size = B_m;
            [enc setBytes:&fp length:sizeof(fp) atIndex:0];
            [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)n_streams, (NSUInteger)B_m, 1)
                threadsPerThreadgroup:MTLSizeMake(ef_tg, 1, 1)];
            if (ly.ple_conv_k > 0u) {
                fp.flags |= SCAR_QW4_ENGRAM_FLAG_BATCH_CONV_ONLY;
                [enc setBytes:&fp length:sizeof(fp) atIndex:0];
                [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)pr + ef_tg - 1u) / ef_tg, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(ef_tg, 1, 1)];
            }
        }
    }

    /* Attention / Recurrence sublayer */
    if (ly.has_deltanet || ly.has_scache) {
        id<MTLBuffer> sub_in_buf = eng->d_batch_h_state;
        NSUInteger    sub_in_off = h_off;
        if (ly.has_hc) {
            const Qw4MtlRawSlot* in_norm = ly.input_norm.present ? &ly.input_norm : nullptr;
            id<MTLBuffer> hc_out = (in_norm != nullptr) ? eng->d_x_norm : eng->d_x_in;
            qw4_encode_hc_mix_input(eng, enc, eng->d_batch_h_state, h_off, ly.hc_attn_norm, ly.hc_attn_down,
                                    ly.hc_attn_up, &ly.hc_attn_inject, hc_out, eng->d_hc_inj, B_m, 0u, 0u,
                                    in_norm, false);
            sub_in_buf = hc_out;
            sub_in_off = 0u;
        } else if (ly.input_norm.present) {
            qw4_encode_rms_2e(eng, enc, sub_in_buf, &ly.input_norm, 1u, D, 0u, 1u, eng->d_x_norm, sub_in_off, B_m);
        }
        id<MTLBuffer> norm_in     = ly.input_norm.present ? eng->d_x_norm : sub_in_buf;
        NSUInteger    norm_in_off = ly.input_norm.present ? 0u : sub_in_off;

        if (ly.has_deltanet) {
            id<MTLBuffer> dn_qkv_buf = (spec_opt != nullptr && spec_opt->d_dn_qkv_stash != nil) ? spec_opt->d_dn_qkv_stash : eng->d_work_a;
            NSUInteger    dn_qkv_off = (spec_opt != nullptr && spec_opt->d_dn_qkv_stash != nil) ? spec_opt->dn_qkv_off[l] : 0u;
            id<MTLBuffer> dn_a_buf   = (spec_opt != nullptr && spec_opt->d_dn_a_stash != nil) ? spec_opt->d_dn_a_stash : eng->d_work_c;
            NSUInteger    dn_a_off   = (spec_opt != nullptr && spec_opt->d_dn_a_stash != nil) ? spec_opt->dn_a_off[l] : 0u;
            id<MTLBuffer> dn_b_buf   = (spec_opt != nullptr && spec_opt->d_dn_b_stash != nil) ? spec_opt->d_dn_b_stash : eng->d_work_d;
            NSUInteger    dn_b_off   = (spec_opt != nullptr && spec_opt->d_dn_b_stash != nil) ? spec_opt->dn_b_off[l] : 0u;

            qw4_encode_block_gemm(eng, enc, ly.dn_in_qkv, norm_in, norm_in_off, dn_qkv_buf, dn_qkv_off, B_m, ly.dn_qkv_total);
            if (ly.dn_in_z.present) {
                qw4_encode_block_gemm(eng, enc, ly.dn_in_z, norm_in, norm_in_off, eng->d_work_b, 0u, B_m, ly.dn_in_z.rows);
            }
            qw4_encode_block_gemm(eng, enc, ly.dn_in_a, norm_in, norm_in_off, dn_a_buf, dn_a_off, B_m, ly.dn_num_v_heads);
            qw4_encode_block_gemm(eng, enc, ly.dn_in_b, norm_in, norm_in_off, dn_b_buf, dn_b_off, B_m, ly.dn_num_v_heads);

            const uint32_t dn_cpos = (ly.dn_conv_k > 0u) ? ((ly.dn_conv_pos + m_tok_off) % ly.dn_conv_k) : 0u;
            qw4_encode_deltanet_recur_batch(
                eng, enc, ly,
                dn_qkv_buf, dn_qkv_off,
                ly.dn_in_z.present ? eng->d_work_b : nil,
                dn_a_buf, dn_a_off, dn_b_buf, dn_b_off,
                dn_cpos, B_m);

            /* Wave 2G-1: Hoisted post-norm (add_one_w=0) + C^1 z-gate via k_qw4_elem_op (RMS_2E) */
            if (ly.dn_norm.present || ly.dn_in_z.present) {
                qw4_encode_rms_2e(eng, enc, eng->d_work_a,
                                  ly.dn_norm.present ? &ly.dn_norm : nullptr,
                                  ly.dn_num_v_heads, ly.dn_v_dim, 0u, 0u,
                                  eng->d_work_a, 0u, B_m, 0u, 0u,
                                  ly.dn_norm.present ? 0u : 1u,
                                  ly.dn_in_z.present ? eng->d_work_b : nil);
            }

            qw4_encode_block_gemm(eng, enc, ly.dn_out_proj, eng->d_work_a, 0u, eng->d_sub_out, 0u, B_m, D);
        } else {
            /* Transplanted Sovereign Native GQA SCache MH O(1): batched Q/K/V/O GEMMs + hoisted Q/K norm + T_blk<=64 exact score precomp */
            const uint32_t q_stride = (ly.qsa_has_gate != 0u) ? (2u * ly.qsa_o_in) : ly.qsa_o_in;
            if (ly.qsa_has_gate != 0u) {
                qw4_encode_block_gemm(eng, enc, ly.qsa_q, norm_in, norm_in_off, eng->d_work_e, 0u, B_m, q_stride);
                ScarGpuQw4ElemParams dep = {};
                dep.dim       = ly.qsa_o_in;
                dep.group_dim = ly.qsa_hd;
                dep.mode      = SCAR_QW4_ELEM_MODE_QSA_DEINTERLEAVE;
                NSUInteger d_tg = scar_metal_clamped_tg_256(eng->pso_elem_op);
                [enc setComputePipelineState:eng->pso_elem_op];
                [enc setBytes:&dep length:sizeof(dep) atIndex:0];
                [enc setBuffer:eng->d_work_e offset:0 atIndex:1];
                [enc setBuffer:eng->d_dummy offset:0 atIndex:2];
                [enc setBuffer:eng->d_dummy offset:0 atIndex:3];
                [enc setBuffer:eng->d_work_a offset:0 atIndex:4];
                [enc setBuffer:eng->d_dummy offset:0 atIndex:5];
                [enc setBuffer:eng->d_dummy offset:0 atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)ly.qsa_o_in + d_tg - 1u) / d_tg, B_m, 1)
                    threadsPerThreadgroup:MTLSizeMake(d_tg, 1, 1)];
            } else {
                qw4_encode_block_gemm(eng, enc, ly.qsa_q, norm_in, norm_in_off, eng->d_work_a, 0u, B_m, q_stride);
            }
            id<MTLBuffer> sc_k_buf = (spec_opt != nullptr && spec_opt->d_sc_k_stash != nil) ? spec_opt->d_sc_k_stash : eng->d_work_b;
            NSUInteger    sc_k_off = (spec_opt != nullptr && spec_opt->d_sc_k_stash != nil) ? spec_opt->sc_k_off[l] : 0u;
            id<MTLBuffer> sc_v_buf = (spec_opt != nullptr && spec_opt->d_sc_v_stash != nil) ? spec_opt->d_sc_v_stash : eng->d_work_c;
            NSUInteger    sc_v_off = (spec_opt != nullptr && spec_opt->d_sc_v_stash != nil) ? spec_opt->sc_v_off[l] : 0u;
            qw4_encode_block_gemm(eng, enc, ly.qsa_k, norm_in, norm_in_off, sc_k_buf, sc_k_off, B_m, ly.qsa_kv_out);
            qw4_encode_block_gemm(eng, enc, ly.qsa_v, norm_in, norm_in_off, sc_v_buf, sc_v_off, B_m, ly.qsa_kv_out);

            /* Wave 2G-1: Hoist per-head Q & K 2^E RMS norms across all B_m tokens in parallel (0.0-ULP identical!) */
            if (ly.qsa_q_norm.present) {
                qw4_encode_rms_2e(eng, enc, eng->d_work_a, &ly.qsa_q_norm,
                                  ly.qsa_n_q, ly.qsa_hd, 0u, 1u,
                                  eng->d_work_a, 0u, B_m, 0u, q_stride);
            }
            if (ly.qsa_k_norm.present) {
                qw4_encode_rms_2e(eng, enc, sc_k_buf, &ly.qsa_k_norm,
                                  ly.qsa_n_kv, ly.qsa_hd, 0u, 1u,
                                  sc_k_buf, sc_k_off, B_m, sc_k_off, 0u);
            }

            const bool mute_uscar       = ((step_flags & SCAR_QW4_STEP_MUTE_USCAR) != 0u);
            const bool is_anc           = (l == eng->uscar_anchor_layer);
            const bool want_cap         = is_anc && (eng->d_cap_qy != nil);
            const bool want_uscar_query = is_anc && qw4_metal_has_active_uscar(eng, mute_uscar);
            const bool want_drain       = qw4_metal_want_uscar_drain(eng, ly, is_anc, mute_uscar);
            const uint32_t nb     = (eng->cfg.num_ring_banks > 0u) ? eng->cfg.num_ring_banks : 1u;
            const uint32_t wb     = (nb >= 2u) ? scar_qw4_step_flags_route_bank(step_flags) : 0u;
            const uint32_t kb     = (eng->cfg.biorth_buckets > 0u) ? eng->cfg.biorth_buckets : 1u;
            const NSUInteger pre_tg = qw4_scache_precomp_tg(eng);
            uint32_t b_cap_eff = eng->cfg.ring_len;
            bool wb_non_freeze = (wb != 0u);
            if (nb >= 2u && wb < nb) {
                b_cap_eff = eng->cfg.ring_banks[wb].cap;
                if ((eng->cfg.ring_banks[wb].policy_flags & SCAR_QW4_BANK_FREEZE_ONCE) != 0u) {
                    b_cap_eff = std::min(b_cap_eff, eng->cfg.ring_banks[0].cap);
                    wb_non_freeze = false;
                }
            }

            const bool can_chunk_cfg = (eng->pso_scache_recall_chunk != nil) && !want_cap && !want_uscar_query;
            const uint32_t eff_pre_blk = scar_core_qw4_sc_eff_pre_blk(b_cap_eff, can_chunk_cfg ? 1 : 0);
            ScarGpuQw4ElemParams ep_sc_fin;
            scar_qw4_init_scache_finish_params(
                ly.qsa_o_in, D, ly.qsa_n_q, ly.qsa_n_kv, ly.qsa_hd, ly.qsa_has_gate, want_uscar_query ? 1 : 0, &ep_sc_fin);

            for (uint32_t b0 = 0u; b0 < B_m; b0 += eff_pre_blk) {
                const uint32_t t_cnt = std::min(eff_pre_blk, B_m - b0);
                const uint64_t step0 = micro_base_step + (uint64_t)b0;
                const bool spec_mode = (spec_opt != nullptr);
                const bool base_pre_ok = (spec_mode || (t_cnt >= 4u)) &&
                                         (eng->d_sc_pre_scores != nil) && (eng->d_sc_dirty_log != nil) &&
                                         (ly.qsa_hd <= SCAR_QW4_MAX_HEAD_DIM) && (pre_tg >= 32u) &&
                                         (ly.qsa_n_kv > 0u) && ((ly.qsa_n_q % ly.qsa_n_kv) == 0u);
                const bool chunk_win_safe = wb_non_freeze ||
                                            (step0 + (uint64_t)t_cnt <= (uint64_t)b_cap_eff) ||
                                            (step0 >= (uint64_t)eng->cfg.ring_len + (uint64_t)eng->cfg.sink_len);
                const bool use_chunk = base_pre_ok && can_chunk_cfg &&
                                       (spec_mode ? true : ((b_cap_eff >= 4u * eff_pre_blk) && chunk_win_safe));
                const bool use_pre = base_pre_ok;
                if (use_pre) {
                    const NSUInteger q0_off  = (NSUInteger)((size_t)b0 * (size_t)q_stride * sizeof(float));
                    const NSUInteger kv0_off = (NSUInteger)((size_t)b0 * (size_t)ly.qsa_kv_out * sizeof(float));
                    const NSUInteger o0_off  = (NSUInteger)((size_t)b0 * (size_t)ly.qsa_o_in * sizeof(float));
                    const bool use_spec_q15 = spec_mode && (spec_opt->d_spec_q15_stash != nil) &&
                                              ((size_t)l < spec_opt->sc_q15_off.size());
                    ScarGpuQw4ScacheParams psp = qw4_encode_scache_score_precomp_pair(
                        eng, enc, ly, step0, wb,
                        (use_chunk && !spec_mode && want_drain) ? (uint32_t)SCAR_QW4_SC_USCAR_BIT_DRAIN : 0u,
                        t_cnt, q0_off, sc_k_buf, sc_k_off + kv0_off, o0_off,
                        use_chunk, spec_mode);

                    if (use_chunk) {
                        /* Wave 2H-2/2J-1a/2J-3/S2: Chunked Parallel SCache (6p -> 6c_chunk; spec Q15 fold + 6a+6b deferred in spec_mode!) */
                        id<MTLBuffer> sink_k_buf = (ly.sc_sink_k != nil) ? ly.sc_sink_k : eng->d_dummy;
                        id<MTLBuffer> sink_v_buf = (ly.sc_sink_v != nil) ? ly.sc_sink_v : eng->d_dummy;

                        /* 1. 100% Zero-Write Chunked Parallel Recall: Grid = (n_q, t_cnt, 1), 16 bindings */
                        const NSUInteger chk_tg = scar_metal_clamped_tg_256_prefer_simd32(eng->pso_scache_recall_chunk);
                        [enc setComputePipelineState:eng->pso_scache_recall_chunk];
                        [enc setBytes:&psp length:sizeof(psp) atIndex:0];
                        [enc setBuffer:eng->d_work_a offset:q0_off atIndex:1];
                        [enc setBuffer:eng->d_work_d offset:0 atIndex:2];
                        [enc setBuffer:sc_v_buf offset:(sc_v_off + kv0_off) atIndex:3];
                        [enc setBuffer:ly.sc_w_fast offset:0 atIndex:4];
                        [enc setBuffer:ly.sc_ring_v offset:0 atIndex:5];
                        [enc setBuffer:ly.sc_biorth_v offset:0 atIndex:6];
                        [enc setBuffer:ly.sc_meta_buf offset:0 atIndex:7];
                        [enc setBuffer:eng->d_work_e offset:o0_off atIndex:8];
                        [enc setBuffer:sink_k_buf offset:0 atIndex:9];
                        [enc setBuffer:sink_v_buf offset:0 atIndex:10];
                        [enc setBuffer:ly.sc_ring_attn_q15 offset:0 atIndex:11];
                        [enc setBuffer:ly.sc_biorth_attn_q15 offset:0 atIndex:12];
                        [enc setBuffer:eng->d_sc_pre_scores offset:0 atIndex:13];
                        [enc setBuffer:ly.sc_biorth_knorm offset:0 atIndex:14];
                        [enc setBuffer:(spec_mode ? (use_spec_q15 ? spec_opt->d_spec_q15_stash : nil) : eng->d_sc_intra_q15)
                                offset:(use_spec_q15 ? spec_opt->sc_q15_off[l] : 0u) atIndex:15];
                        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)std::max(ly.qsa_n_q, 1u), (NSUInteger)t_cnt, 1)
                            threadsPerThreadgroup:MTLSizeMake(chk_tg, 1, 1)];

                        if (spec_mode) {
                            continue;
                        }

                        /* 2+3. Chunked Ring/W_fast Update + Bucket-Parallel Biorth Update */
                        qw4_encode_scache_chunk_commit(
                            eng, enc, ly, psp,
                            eng->d_work_a, q0_off,
                            sc_k_buf, sc_k_off + kv0_off,
                            sc_v_buf, sc_v_off + kv0_off,
                            nb, wb, kb, step0 + (uint64_t)(t_cnt - 1u));
                        continue;
                    }
                }

                for (uint32_t sb = 0u; sb < t_cnt; ++sb) {
                    const uint32_t b = b0 + sb;
                    const NSUInteger q_off  = (NSUInteger)((size_t)b * (size_t)q_stride * sizeof(float));
                    const NSUInteger kv_off = (NSUInteger)((size_t)b * (size_t)ly.qsa_kv_out * sizeof(float));
                    const NSUInteger o_off  = (NSUInteger)((size_t)b * (size_t)ly.qsa_o_in * sizeof(float));
                    qw4_encode_scache_mh_step(eng, enc, ly, micro_base_step + (uint64_t)b,
                                              step_flags, is_anc, mute_uscar,
                                              q_off, kv_off, o_off,
                                              1u, (is_last_global_micro && b + 1u == B_m) ? 0u : (NSUInteger)(SCAR_QW4_HIT_BUF_STRIDE * sizeof(uint32_t)),
                                              true, use_pre, sb);
                    if (want_uscar_query) {
                        /* Wave S1 (R2-C3): Per-token in-place SCACHE_FINISH for ALL aux0 modes on single-token d_uscar_tmp! */
                        NSUInteger e_tg = scar_metal_clamped_tg_256(eng->pso_elem_op);
                        [enc setComputePipelineState:eng->pso_elem_op];
                        [enc setBytes:&ep_sc_fin length:sizeof(ep_sc_fin) atIndex:0];
                        [enc setBuffer:eng->d_work_e offset:o_off atIndex:1];
                        [enc setBuffer:eng->d_uscar_tmp offset:0 atIndex:2];
                        [enc setBuffer:eng->d_work_a offset:q_off atIndex:3];
                        [enc setBuffer:eng->d_work_e offset:o_off atIndex:4];
                        [enc setBuffer:eng->d_dummy offset:0 atIndex:5];
                        [enc setBuffer:eng->d_dummy offset:0 atIndex:6];
                        [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)ly.qsa_o_in + e_tg - 1u) / e_tg, 1, 1)
                            threadsPerThreadgroup:MTLSizeMake(e_tg, 1, 1)];
                    }
                }
            }

            if (!want_uscar_query) {
                NSUInteger e_tg = scar_metal_clamped_tg_256(eng->pso_elem_op);
                [enc setComputePipelineState:eng->pso_elem_op];
                [enc setBytes:&ep_sc_fin length:sizeof(ep_sc_fin) atIndex:0];
                [enc setBuffer:eng->d_work_e offset:0 atIndex:1];
                [enc setBuffer:eng->d_uscar_tmp offset:0 atIndex:2];
                [enc setBuffer:eng->d_work_a offset:0 atIndex:3];
                [enc setBuffer:eng->d_work_d offset:0 atIndex:4];
                [enc setBuffer:eng->d_dummy offset:0 atIndex:5];
                [enc setBuffer:eng->d_dummy offset:0 atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)ly.qsa_o_in + e_tg - 1u) / e_tg, B_m, 1)
                    threadsPerThreadgroup:MTLSizeMake(e_tg, 1, 1)];
                qw4_encode_block_gemm(eng, enc, ly.qsa_o, eng->d_work_d, 0u, eng->d_sub_out, 0u, B_m, D);
            } else {
                qw4_encode_block_gemm(eng, enc, ly.qsa_o, eng->d_work_e, 0u, eng->d_sub_out, 0u, B_m, D);
            }
        }

        /* Residual add into d_batch_h_state[m_tok_off .. m_tok_off + B_m - 1] */
        qw4_encode_res_add(eng, enc, ly, eng->d_batch_h_state, h_off, B_m);
    }
}

/* Stage 2F-3 / 2G-1 / 2I-3 DRY: Unified 100% GPU-only cross-microbatch MoE window encoder (1 <= B_w <= 2048)
 * shared verbatim by Full Zero-Copy and Double-Buffered Slab-Stream (zero mode branches!).
 * Runs hc_mix/rms in 128-token sub-chunks (keeping d_h_tmp/d_work_* at B=128), router/shared in B_full+B_tail
 * dispatches (1x at B_w=2048!), then 1x GPU counting-sort + indirect grouped Block-GEMM + MOE_ACCUM + RES_ADD. */
extern "C++" SCAR_MTL_INTERNAL void qw4_metal_encode_layer_moe_indirect_window(
    ScarQw4MetalEngine* eng,
    const Qw4MtlLayer& ly,
    uint32_t w_tok_off,
    uint32_t B_w,
    id<MTLBuffer> slab_buf,
    NSUInteger slab_off,
    id<MTLBuffer> slots_buf,
    uint32_t stage_idx,
    id<MTLComputeCommandEncoder> enc
) {
    if (!ly.has_moe || B_w == 0u || stage_idx >= 2u) return;
    const uint32_t D     = eng->info.d_model;
    const uint32_t hc    = eng->info.hc_count;
    const uint32_t B_max = SCAR_QW4_PREFILL_MAX_BATCH;
    const NSUInteger win_h_off = (NSUInteger)((size_t)w_tok_off * (size_t)hc * (size_t)D * sizeof(float));
    uint32_t K = std::min(eng->info.moe_top_k, std::min(ly.moe_num_experts, (uint32_t)SCAR_MOE_MAX_TOPK));
    if (K == 0u) K = 1u;

    /* Determine contiguous [B_w * D] input buffer for grouped MoE GEMM across all 4 (has_hc, post_attn_norm) combos */
    const bool use_direct_h_norm = (!ly.has_hc && !ly.post_attn_norm.present);
    id<MTLBuffer> win_norm_in     = use_direct_h_norm ? eng->d_batch_h_state : eng->d_x_norm;
    NSUInteger    win_norm_in_off = use_direct_h_norm ? win_h_off : 0u;

    /* 1. Sub-chunked (<= 128) HC mix & post-attn norm (d_h_tmp/d_work_* stay at B=128) */
    for (uint32_t m = 0u; m < B_w; m += B_max) {
        const uint32_t B_m = std::min(B_max, B_w - m);
        const NSUInteger m_h_off   = (NSUInteger)((size_t)(w_tok_off + m) * (size_t)hc * (size_t)D * sizeof(float));
        const NSUInteger m_d_off   = (NSUInteger)((size_t)m * (size_t)D * sizeof(float));
        const NSUInteger m_inj_off = (NSUInteger)((size_t)m * 4u * sizeof(float));

        if (ly.has_hc) {
            const Qw4MtlRawSlot* pa_norm = ly.post_attn_norm.present ? &ly.post_attn_norm : nullptr;
            qw4_encode_hc_mix_input(eng, enc, eng->d_batch_h_state, m_h_off, ly.hc_mlp_norm, ly.hc_mlp_down,
                                    ly.hc_mlp_up, &ly.hc_mlp_inject, eng->d_x_norm, eng->d_hc_inj, B_m, m_d_off, m_inj_off,
                                    pa_norm, false);
        } else if (ly.post_attn_norm.present) {
            qw4_encode_rms_2e(eng, enc, eng->d_batch_h_state, &ly.post_attn_norm, 1u, D, 0u, 1u,
                              eng->d_x_norm, m_h_off, B_m, m_d_off);
        }
    }

    /* 1b. Wave 2G-1/2I-3: Full-128-multiple B_full-wide router + shared gate/body (1 dispatch at B_w=2048!)
     *     plus exact ragged tail B_tail < 128 (preserves 0.0-ULP memcmp==0 parity with B_super=128 & Wave-LRU!). */
    const uint32_t B_full = (B_w / B_max) * B_max;
    const uint32_t B_tail = B_w - B_full;
    if (B_full > 0u) {
        qw4_encode_moe_route(eng, enc, ly, win_norm_in, win_norm_in_off, B_full, 0u, K);
        qw4_encode_moe_shared_gate(eng, enc, ly, win_norm_in, B_full, win_norm_in_off, 0u);
        qw4_encode_moe_shared_body(eng, enc, ly, win_norm_in, B_full, win_norm_in_off, 0u);
    }
    if (B_tail > 0u) {
        const NSUInteger t_d_off  = (NSUInteger)((size_t)B_full * (size_t)D * sizeof(float));
        const NSUInteger t_tk_off = (NSUInteger)((size_t)B_full * (size_t)SCAR_MOE_MAX_TOPK * sizeof(uint32_t));
        const NSUInteger t_sg_off = (NSUInteger)((size_t)B_full * sizeof(float));
        qw4_encode_moe_route(eng, enc, ly, win_norm_in, win_norm_in_off + t_d_off, B_tail, t_tk_off, K);
        qw4_encode_moe_shared_gate(eng, enc, ly, win_norm_in, B_tail, win_norm_in_off + t_d_off, t_sg_off);
        qw4_encode_moe_shared_body(eng, enc, ly, win_norm_in, B_tail, win_norm_in_off + t_d_off, t_d_off);
    }

    /* 2. Wave M5-D / Wave U2-C:
     *    - Full-ZC E8H/JOINT_RACE4_E8 (2 <= B_w <= 32, E>=64 for B>=16): deduplicated GPU-sorted grouped small-B MoE
     *      (unlocks 40%-80% real-code expert DRAM reduction with 0 host sync, 0 B extra RAM, strict 5-plane d_x_rot check!).
     *    - Otherwise, small MoE windows with fast B=1 GEMV slots use fast decode wave loop; large windows use SGM/GEMM. */
    const Qw4RoutedSlotCaps caps = qw4_layer_read_routed_caps(ly);
    const bool fast_decode_ok =
        qw4_fast_gemv_mask_eligible(caps.fast_mask_gu) &&
        qw4_fast_gemv_mask_eligible(caps.fast_mask_dn);
    const bool sgm_eligible = qw4_can_use_i4_sgm_moe_batch(eng, B_w, ly.moe_all_i4_sgm);
    bool use_small_b_grouped =
        (scar_core_qw4_use_moe_small_b_grouped(
             B_w, ly.moe_num_experts, caps.fast_mask_gu, caps.fast_mask_dn,
             caps.max_scar_gu, caps.max_scar_dn,
             caps.any_spikes_gu ? 1 : 0, caps.any_spikes_dn ? 1 : 0,
             eng->moe_lru_enabled ? 1 : 0) != 0) &&
        (eng->pso_block_gemm_e8h_small_b != nil) &&
        (eng->pso_block_gemm_jrace4_small_b != nil);
    if (use_small_b_grouped) {
        const size_t xrot_cap = (size_t)[eng->d_x_rot length];
        const size_t gu_scr_sz = (size_t)SCAR_ALIGN64_U64((uint64_t)D);
        const size_t dn_scr_sz = (size_t)SCAR_ALIGN64_U64((uint64_t)ly.moe_inter);
        const size_t n_asg = (size_t)B_w * (size_t)K;
        size_t need_gu = 0u, need_dn = 0u;
        const size_t pl_gu = ((caps.fast_mask_gu & (uint8_t)SCAR_QW4_FAST_GEMV_JRACE4) != 0u)
            ? (size_t)SCAR_TWISTED_E8_XROT_TOTAL_PLANES : 1u;
        const size_t pl_dn = ((caps.fast_mask_dn & (uint8_t)SCAR_QW4_FAST_GEMV_JRACE4) != 0u)
            ? (size_t)SCAR_TWISTED_E8_XROT_TOTAL_PLANES : 1u;
        if (scar_checked_mul3_sz(pl_gu * n_asg, gu_scr_sz, sizeof(float), &need_gu) != 0 || need_gu > xrot_cap ||
            scar_checked_mul3_sz(pl_dn * n_asg, dn_scr_sz, sizeof(float), &need_dn) != 0 || need_dn > xrot_cap) {
            use_small_b_grouped = false;
        }
    }
    const bool use_fast_decode_loop = !use_small_b_grouped &&
        (scar_core_qw4_moe_prefer_fast_decode(B_w, ly.moe_num_experts, fast_decode_ok ? 1 : 0, sgm_eligible ? 1 : 0) != 0);
    const bool use_sgm_moe = !use_small_b_grouped && !use_fast_decode_loop && sgm_eligible;

    uint32_t prep_gx_gu = ly.moe_max_tiles_gu;
    uint32_t prep_gx_dn = ly.moe_max_tiles_dn;
    const bool use_blk64_gu = ly.moe_all_blk64_gu &&
        qw4_prep_blk64_params(eng, ly.moe_max_tiles_gu, nullptr, &prep_gx_gu);
    const bool use_blk64_dn = ly.moe_all_blk64_dn &&
        qw4_prep_blk64_params(eng, ly.moe_max_tiles_dn, nullptr, &prep_gx_dn);
    const uint32_t rpt_moe = use_sgm_moe
        ? (uint32_t)SCAR_QW4_SGM_ROWS_PER_TG
        : (use_small_b_grouped ? (uint32_t)SCAR_QW4_SMALL_B_MOE_ROWS_PER_TG : (uint32_t)SCAR_QW4_GEMM_ROWS_PER_TG);

    if (!use_fast_decode_loop || eng->moe_lru_enabled) {
        ScarGpuMoeGroupSortParams sp = {};
        sp.batch_size   = B_w;
        sp.top_k        = K;
        sp.num_experts  = ly.moe_num_experts;
        sp.max_tiles_gu = prep_gx_gu; /* divided grid_x when blk64; ep.group_dim stays un-divided! */
        sp.max_scar_gu  = ly.moe_max_scar_gu;
        sp.row_tgs_gu   = scar_core_qw4_row_tgs_u32(2u * ly.moe_inter, rpt_moe);
        sp.pad0         = 0u;
        sp.max_tiles_dn = prep_gx_dn; /* divided grid_x when blk64; ep.group_dim stays un-divided! */
        sp.max_scar_dn  = ly.moe_max_scar_dn;
        sp.row_tgs_dn   = scar_core_qw4_row_tgs_u32(D, rpt_moe);
        sp.chunk_tm     = use_sgm_moe ? (uint32_t)SCAR_QW4_SGM_TM : (uint32_t)SCAR_QW4_GEMM_TM;

        [enc setComputePipelineState:eng->pso_moe_group_sort];
        [enc setBytes:&sp length:sizeof(sp) atIndex:0];
        [enc setBuffer:eng->d_moe_topk_ids offset:0 atIndex:1];
        [enc setBuffer:eng->d_moe_topk_w offset:0 atIndex:2];
        [enc setBuffer:eng->d_moe_assign_eid[stage_idx] offset:0 atIndex:3];
        [enc setBuffer:eng->d_moe_assign_tok[stage_idx] offset:0 atIndex:4];
        [enc setBuffer:eng->d_moe_assign_dst[stage_idx] offset:0 atIndex:5];
        [enc setBuffer:eng->d_moe_chunks[stage_idx] offset:0 atIndex:6];
        [enc setBuffer:eng->d_moe_meta[stage_idx] offset:0 atIndex:7];
        [enc setBuffer:eng->d_moe_indirect offset:0 atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(scar_metal_clamped_tg_256(eng->pso_moe_group_sort), 1, 1)];
    }

    const uint32_t win_norm_stride = use_direct_h_norm ? (hc * D) : D;
    if (use_fast_decode_loop) {
        for (uint32_t b = 0u; b < B_w; ++b) {
            const NSUInteger b_norm_off = win_norm_in_off + (NSUInteger)((size_t)b * (size_t)win_norm_stride * sizeof(float));
            const NSUInteger b_topk_off = (NSUInteger)((size_t)b * (size_t)SCAR_MOE_MAX_TOPK * sizeof(uint32_t));
            const NSUInteger b_exp_off  = (NSUInteger)((size_t)b * (size_t)K * (size_t)D * sizeof(float));
            qw4_encode_moe_decode_wave(
                eng, enc, slab_buf, slab_off,
                eng->d_dummy, eng->d_dummy, eng->d_dummy,
                slots_buf, eng->d_moe_topk_ids,
                D, ly.moe_inter, K, caps, win_norm_in, b_exp_off, b_norm_off, b_topk_off);
            if (b + 1u < B_w) qw4_enc_barrier(enc);
        }
    } else {
        qw4_encode_moe_grouped_gemm(
            eng, enc, slab_buf, slab_off,
            eng->d_dummy, eng->d_dummy, eng->d_dummy, slots_buf,
            D, ly.moe_inter, ly.moe_max_tiles_gu, ly.moe_max_tiles_dn,
            ly.moe_max_scar_gu, ly.moe_max_scar_dn, use_blk64_gu, use_blk64_dn,
            use_sgm_moe, true, stage_idx, 0u, 0u, win_norm_in, win_norm_in_off,
            ly.moe_any_spikes_gu, ly.moe_any_spikes_dn,
            use_small_b_grouped, caps.fast_mask_gu, caps.fast_mask_dn, win_norm_stride);
    }

    /* 3. Batched MoE weighted accumulate + residual add across all B_w tokens */
    qw4_encode_moe_accum(eng, enc, ly, K, B_w, false);
    qw4_encode_res_add(eng, enc, ly, eng->d_batch_h_state, win_h_off, B_w);
}

/* Wave C/B2/2E-3/2F-3/2I-3: Layer-First Super-Chunked Batched Prompt Prefill (S <= prefill_super_batch <= 8192):
 *   - Full Zero-Copy: 1 MTLCommandBuffer per super-chunk (100% Zero-Sync, GPU-only counting-sort B_moe <= 2048)
 *   - Budgeted MoE LRU (S >= SCAR_QW4_SLAB_STREAM_MIN_S): double-buffered async F_NOCACHE LayerMoESlab streaming + GPU-only B_moe <= 2048
 *     (0 host router syncs, 0 LRU misses during prefill, 0-bubble overlap + Top-K S3-FIFO warm-up on is_last_super!)
 *   - Budgeted MoE LRU (S < SCAR_QW4_SLAB_STREAM_MIN_S or slab-stream disabled): Layer-First S3-FIFO with active-layer soft-pin
 *   - Strictly O(1) persistent state (delta_bytes == 0), zero per-prefill buffer allocations! */
static int qw4_metal_prefill_super_chunk(
    ScarQw4MetalEngine* eng,
    const uint32_t* chunk_tokens,
    uint32_t S,
    bool is_last_super,
    bool do_slab_warmup,
    uint32_t step_flags,
    float* out_last_logits_opt,
    ScarQw4StepMetrics* out_last_metrics
) {
    if (S == 0u || S > eng->prefill_super_batch) return -1;

    const bool skip_readout = (!is_last_super || (step_flags & SCAR_QW4_STEP_SKIP_READOUT) != 0u);
    const uint32_t D  = eng->info.d_model;
    const uint32_t V  = eng->info.vocab_size;
    const uint32_t hc = eng->info.hc_count;
    const uint32_t B_max = SCAR_QW4_PREFILL_MAX_BATCH;
    const uint64_t base_step = eng->step_idx;
    const int has_bpe_i = eng->has_bpe ? 1 : 0;
    const uint32_t eos_id = eng->has_bpe ? eng->bpe_view.hdr.eos_id : 0u;


    /* Prepare EOS-safe sequential PLE token history for all S tokens (committed ONLY after GPU succeeds!) */
    uint32_t cur_ple_hist[3];
    memcpy(cur_ple_hist, eng->ple_tok_hist, sizeof(cur_ple_hist));

    uint32_t saved_recent[SCAR_QW4_RECENT_RING_CAP];
    const uint32_t old_recent_pos   = eng->recent_pos;
    const uint32_t old_recent_len   = eng->recent_len;
    const uint32_t old_cap_cur_obs  = eng->cap_cur_obs;
    const uint32_t old_cap_step_cnt = eng->cap_step_counter;
    int rc = -1;

    @autoreleasepool {
        if (eng->has_engram && eng->any_ple) {
            if (eng->ple_step_hist_buf.size() < 3u * (size_t)S) return -1;
            float* dst_cat = static_cast<float*>([eng->d_engram_cat contents]);
            if (dst_cat == nullptr) return -1;
            uint32_t* hbuf = eng->ple_step_hist_buf.data();
            for (uint32_t b = 0u; b < S; ++b) {
                uint32_t next_h[3];
                scar_qw4_ple_step_hist(cur_ple_hist, chunk_tokens[b], has_bpe_i, eos_id, V,
                                       hbuf + (size_t)b * 3u, next_h);
                memcpy(cur_ple_hist, next_h, sizeof(cur_ple_hist));
            }
            if (scar_qw4_decode_engram_reader_batch_f32(&eng->eng_reader, hbuf, S, dst_cat) != 0) {
                return -1;
            }
        } else {
            for (uint32_t b = 0u; b < S; ++b) {
                uint32_t step_h[3], next_h[3];
                scar_qw4_ple_step_hist(cur_ple_hist, chunk_tokens[b], has_bpe_i, eos_id, V, step_h, next_h);
                memcpy(cur_ple_hist, next_h, sizeof(cur_ple_hist));
            }
        }

        /* Snapshot & update recent_tokens ring for all S tokens (exact sequential parity + rollback on failure!) */
        uint32_t* rec_p = static_cast<uint32_t*>([eng->d_recent_tokens contents]);
        memcpy(saved_recent, rec_p, sizeof(saved_recent));
        for (uint32_t b = 0u; b < S; ++b) {
            rec_p[eng->recent_pos] = chunk_tokens[b];
            eng->recent_pos = (eng->recent_pos + 1u) % SCAR_QW4_RECENT_RING_CAP;
            if (eng->recent_len < SCAR_QW4_RECENT_RING_CAP) eng->recent_len++;
        }

        if (!eng->embed_host_pread) {
            memcpy([eng->d_batch_token_ids contents], chunk_tokens, (size_t)S * sizeof(uint32_t));
        }

        Qw4PrefillCbState cbs;
        enum { kQw4MaxZcPrefillCbs = 16u };
        id<MTLCommandBuffer> zc_cbs[kQw4MaxZcPrefillCbs] = {};
        uint32_t num_zc_cbs             = 0u;
        const uint32_t zc_cb_layers     = std::max<uint32_t>(
            4u, (eng->info.num_layers + ((uint32_t)kQw4MaxZcPrefillCbs - 1u)) / (uint32_t)kQw4MaxZcPrefillCbs);

        if (eng->embed_host_pread && qw4_metal_fill_host_embed(eng, chunk_tokens, S, eng->d_batch_h_state) != 0) {
            goto chunk_fail;
        }

        cbs.cmd = [eng->queue commandBuffer];
        cbs.enc = (cbs.cmd != nil) ? [cbs.cmd computeCommandEncoder] : nil;
        if (cbs.cmd == nil || cbs.enc == nil) goto chunk_fail;

        /* 1. Single batched O(1) embed_tokens decode into d_batch_h_state[S * hc * D] */
        qw4_encode_embed_batch(eng, cbs.enc, S);

        if (eng->moe_lru_enabled) {
            /* Legacy v1 LRU / Slab-Stream path (compiled out when SCAR_ENABLE_V1 == 0) */
            rc = qw4_metal_lru_prefill_super_chunk_layers(
                eng, S, base_step, is_last_super, do_slab_warmup, skip_readout, step_flags, cbs);
            if (rc != 0) goto chunk_fail;
        } else {
            /* 2. Full Zero-Copy Layer-First loop: Attention micro-chunks (<= 128) + Cross-Microbatch GPU-only MoE (<= 2048) */
            for (uint32_t l = 0u; l < eng->info.num_layers; ++l) {
                Qw4MtlLayer& ly = eng->layers[l];
                for (uint32_t m_tok_off = 0u; m_tok_off < S; m_tok_off += B_max) {
                    const uint32_t B_m = std::min(B_max, S - m_tok_off);
                    const bool is_last_global_micro = (is_last_super && (m_tok_off + B_m >= S));
                    qw4_metal_encode_layer_attn_batch(
                        eng, l, m_tok_off, B_m, base_step + (uint64_t)m_tok_off,
                        is_last_global_micro, step_flags, cbs.enc);
                }
                if (ly.has_moe) {
                    const uint32_t raw_moe_win = (ly.moe_num_experts <= SCAR_QW4_MOE_COUNT_SORT_MAX_E) ? eng->moe_group_max_batch : B_max;
                    const uint32_t moe_win_max = qw4_cap_moe_win_for_x_col(eng, ly, raw_moe_win);
                    if (moe_win_max == 0u) goto chunk_fail;
                    for (uint32_t w_off = 0u; w_off < S; ) {
                        const uint32_t B_w = qw4_next_moe_indirect_win(S, w_off, moe_win_max, B_max);
                        qw4_metal_encode_layer_moe_indirect_window(
                            eng, ly, w_off, B_w,
                            ly.moe_slab_buf, ly.moe_slab_rel_off, ly.moe_slots_buf, 0u, cbs.enc);
                        w_off += B_w;
                    }
                }
                if (S >= 16u &&
                    ((l + 1u) % zc_cb_layers) == 0u &&
                    (l + 1u) < eng->info.num_layers &&
                    num_zc_cbs < (uint32_t)kQw4MaxZcPrefillCbs) {
                    /* Wave 2K-1: 4-layer Zero-Sync pipelined Full-ZC CB commit for S >= 16 (keeps S < 16 spans on 1 CB). */
                    [cbs.enc endEncoding];
                    cbs.enc = nil;
                    cbs.committed_any_cb = true;
                    [cbs.cmd commit];
                    zc_cbs[num_zc_cbs++] = cbs.cmd;
                    cbs.cmd = nil;

                    cbs.cmd = [eng->queue commandBuffer];
                    cbs.enc = (cbs.cmd != nil) ? [cbs.cmd computeCommandEncoder] : nil;
                    if (cbs.cmd == nil || cbs.enc == nil) goto chunk_fail;
                }
            }

            /* 3 & 4. Optional final-token readout ONLY on final super-chunk & !skip_readout */
            if (!skip_readout) {
                const NSUInteger last_h_off = (NSUInteger)((size_t)(S - 1u) * (size_t)hc * (size_t)D * sizeof(float));
                qw4_encode_final_readout(eng, cbs.enc, eng->d_batch_h_state, last_h_off, base_step + (uint64_t)(S - 1u));
            }

            [cbs.enc endEncoding];
            cbs.enc = nil;
            cbs.committed_any_cb = true;
            rc = scar_metal_commit_and_wait_common(cbs.cmd, -1);
            cbs.cmd = nil;
            for (uint32_t zi = 0u; zi < num_zc_cbs; ++zi) {
                if (!qw4_drain_cb(zc_cbs[zi])) rc = -1;
            }
            if (rc != 0) goto chunk_fail;
        }

        /* Commit PLE token history & circular conv positions ONLY after GPU CB succeeds */
        memcpy(eng->ple_tok_hist, cur_ple_hist, sizeof(eng->ple_tok_hist));
        for (Qw4MtlLayer& ly : eng->layers) {
            if (ly.has_ple && ly.ple_conv_ring_len > 0u) {
                ly.ple_conv_pos = (ly.ple_conv_pos + S) % ly.ple_conv_ring_len;
            }
            if (ly.has_deltanet && ly.dn_conv_k > 0u) {
                ly.dn_conv_pos = (ly.dn_conv_pos + S) % ly.dn_conv_k;
            }
        }

        if (is_last_super) {
            if (!skip_readout && out_last_logits_opt != nullptr) {
                memcpy(out_last_logits_opt, [eng->d_logits contents], (size_t)V * sizeof(float));
            }
            if (out_last_metrics != nullptr) {
                qw4_populate_step_metrics(eng, skip_readout, base_step + (uint64_t)(S - 1u), out_last_metrics);
            }
        }
        eng->step_idx += (uint64_t)S;
        return 0;

    chunk_fail:
        if (cbs.enc != nil) {
            [cbs.enc endEncoding];
            cbs.enc = nil;
        }
        (void)qw4_drain_cb(cbs.cmd);
        for (uint32_t zi = 0u; zi < num_zc_cbs; ++zi) {
            (void)qw4_drain_cb(zc_cbs[zi]);
        }
        (void)qw4_drain_cb(cbs.prev_done);
        (void)qw4_drain_cb(cbs.hit_cmd);
        (void)qw4_drain_cb(cbs.in_flight_cmd);
        qw4_metal_lru_sync_event_on_fail(eng);
        memcpy(rec_p, saved_recent, sizeof(saved_recent));
        eng->recent_pos       = old_recent_pos;
        eng->recent_len       = old_recent_len;
        eng->cap_cur_obs      = old_cap_cur_obs;
        eng->cap_step_counter = old_cap_step_cnt;
        if (cbs.committed_any_cb) {
            eng->state_poisoned = true;
        }
        return -1;
    }
}

int scar_qw4_metal_prefill_tokens(
    ScarQw4MetalEngine* eng,
    const uint32_t* token_ids,
    uint32_t count,
    uint32_t step_flags,
    float* out_last_logits_opt,
    ScarQw4StepMetrics* out_last_metrics
) {
    if (eng == nullptr || eng->state_poisoned || eng->step_idx > SCAR_QW4_STATE_MAX_STEP_IDX ||
        (uint64_t)count > (SCAR_QW4_STATE_MAX_STEP_IDX - eng->step_idx)) {
        return -1;
    }
    if (scar_qw4_validate_prefill_args_ex(token_ids, count, eng->info.vocab_size, step_flags, eng->cfg.num_ring_banks, out_last_logits_opt) != 0) {
        return -1;
    }
    qw4_metal_sync_uscar_if_changed(eng);
    if (count == 1u) {
        return scar_qw4_metal_step_token_ex(eng, token_ids[0], step_flags, out_last_logits_opt, out_last_metrics);
    }
    uint64_t batch_nonlast_hits = 0ULL;
    uint32_t pos = 0u;
    while (pos < count) {
        const uint32_t S = std::min(eng->prefill_super_batch, count - pos);
        const bool is_last_super = (pos + S >= count);
        /* Wave 2L-1: Trigger slab warm-up on the LAST slab-streamed super-chunk (handles count = 2048 + 52 ragged tail!). */
        const bool do_slab_warmup = is_last_super || ((count - (pos + S)) < SCAR_QW4_SLAB_STREAM_MIN_S);
        @autoreleasepool {
            uint32_t* uh = static_cast<uint32_t*>([eng->d_uscar_hits contents]);
            memset(uh, 0, SCAR_QW4_HIT_BUF_WORDS * sizeof(uint32_t));
        }
        if (qw4_metal_prefill_super_chunk(
                eng, token_ids + pos, S, is_last_super, do_slab_warmup, step_flags,
                is_last_super ? out_last_logits_opt : nullptr,
                is_last_super ? out_last_metrics : nullptr) != 0) {
            if (pos > 0u) eng->state_poisoned = true;
            return -1;
        }
        if (!is_last_super) {
            @autoreleasepool {
                const uint32_t* uh = static_cast<const uint32_t*>([eng->d_uscar_hits contents]);
                batch_nonlast_hits += (uint64_t)uh[SCAR_QW4_HIT_BUF_STRIDE + SCAR_QW4_HIT_BUF_USCAR_OFF];
            }
        } else if (out_last_metrics != nullptr) {
            out_last_metrics->batch_uscar_hits += batch_nonlast_hits;
        }
        pos += S;
    }
    return 0;
}

static int qw4_mtl_spec_step_cb(
    void* ctx,
    uint32_t token_id,
    uint32_t step_flags,
    float* out_logits_opt,
    ScarQw4StepMetrics* out_metrics
) {
    return scar_qw4_metal_step_token_ex((ScarQw4MetalEngine*)ctx, token_id, step_flags, out_logits_opt, out_metrics);
}

/* Wave 2J-3: Single-source lazy O(1) Speculative Shadow/Stash Arena allocator (NEVER added to eng->state_bytes!).
 * Fail-soft on OOM: rolls back partial allocations without poisoning engine state so caller falls back to step_token_ex. */
static bool qw4_metal_ensure_spec_arena(ScarQw4MetalEngine* eng) {
    auto& a = eng->spec_arena;
    if (a.initialized) return true;
    const size_t L = eng->layers.size();
    const uint32_t V = eng->info.vocab_size;
    a.dn_state_off.assign(L, 0u);
    a.dn_conv_off.assign(L, 0u);
    a.dn_qkv_off.assign(L, 0u);
    a.dn_a_off.assign(L, 0u);
    a.dn_b_off.assign(L, 0u);
    a.sc_k_off.assign(L, 0u);
    a.sc_v_off.assign(L, 0u);
    a.sc_q15_off.assign(L, 0u);
    a.ple_conv_off.assign(L, 0u);
    a.ple_k_off.assign(L, 0u);

    auto bump64 = [](size_t& total, size_t add, NSUInteger& out_off) -> bool {
        size_t aligned = 0u;
        if (scar_checked_add_sz(add, 63u, &aligned) != 0) return false;
        aligned &= ~(size_t)63u;
        size_t next = 0u;
        if (scar_checked_add_sz(total, aligned, &next) != 0) return false;
        out_off = (NSUInteger)total;
        total   = next;
        return true;
    };

    const uint32_t rl_q15   = std::min(std::max(eng->cfg.ring_len, 1u), (uint32_t)SCAR_QW4_MAX_RING_LEN);
    const uint32_t bmax_q15 = std::min(std::max(eng->cfg.biorth_slots, 1u), (uint32_t)SCAR_QW4_MAX_BIORTH_TOTAL_SLOTS);
    const uint32_t h_str_q15 = scar_core_qw4_spec_q15_head_stride(rl_q15, bmax_q15);
    size_t row_q15_b = 0u;
    if (h_str_q15 == 0u || scar_checked_mul_sz((size_t)h_str_q15, sizeof(uint32_t), &row_q15_b) != 0) {
        a.clear(); return false;
    }

    size_t dn_state_tot = 0u, dn_conv_tot = 0u, dn_qkv_tot = 0u, dn_a_tot = 0u, dn_b_tot = 0u;
    size_t sc_k_tot = 0u, sc_v_tot = 0u, sc_q15_tot = 0u, ple_conv_tot = 0u, ple_k_tot = 0u;
    for (size_t l = 0u; l < L; ++l) {
        const Qw4MtlLayer& ly = eng->layers[l];
        if (ly.has_deltanet) {
            size_t qkv_b = 0u, ab_b = 0u;
            if (scar_checked_mul3_sz((size_t)SCAR_QW4_SPEC_MAX_BATCH, (size_t)ly.dn_qkv_total, sizeof(float), &qkv_b) != 0 ||
                scar_checked_mul3_sz((size_t)SCAR_QW4_SPEC_MAX_BATCH, (size_t)ly.dn_num_v_heads, sizeof(float), &ab_b) != 0) {
                a.clear(); return false;
            }
            if ((ly.dn_state_s != nil && !bump64(dn_state_tot, (size_t)[ly.dn_state_s length], a.dn_state_off[l])) ||
                (ly.dn_conv_ring != nil && !bump64(dn_conv_tot, (size_t)[ly.dn_conv_ring length], a.dn_conv_off[l])) ||
                !bump64(dn_qkv_tot, qkv_b, a.dn_qkv_off[l]) ||
                !bump64(dn_a_tot,   ab_b,  a.dn_a_off[l]) ||
                !bump64(dn_b_tot,   ab_b,  a.dn_b_off[l])) {
                a.clear(); return false;
            }
        }
        if (ly.has_scache) {
            size_t kv_b = 0u, q15_b = 0u;
            if (scar_checked_mul3_sz((size_t)SCAR_QW4_SPEC_MAX_BATCH, (size_t)ly.qsa_kv_out, sizeof(float), &kv_b) != 0 ||
                scar_checked_mul3_sz((size_t)SCAR_QW4_SPEC_MAX_DRAFT, (size_t)std::max(ly.qsa_n_kv, 1u), row_q15_b, &q15_b) != 0 ||
                !bump64(sc_k_tot, kv_b, a.sc_k_off[l]) ||
                !bump64(sc_v_tot, kv_b, a.sc_v_off[l]) ||
                !bump64(sc_q15_tot, q15_b, a.sc_q15_off[l])) {
                a.clear(); return false;
            }
        }
        if (ly.has_ple && ly.ple_conv_k > 0u && ly.ple_conv_ring != nil) {
            size_t pk_b = 0u;
            if (scar_checked_mul3_sz((size_t)SCAR_QW4_SPEC_MAX_BATCH, (size_t)ly.ple_key_proj.rows, sizeof(float), &pk_b) != 0 ||
                !bump64(ple_k_tot, pk_b, a.ple_k_off[l]) ||
                !bump64(ple_conv_tot, (size_t)[ly.ple_conv_ring length], a.ple_conv_off[l])) {
                a.clear(); return false;
            }
        }
    }

    size_t logits_b = 0u, rec_b = 0u, meta_b = 0u;
    if (scar_checked_mul3_sz((size_t)SCAR_QW4_SPEC_MAX_BATCH, (size_t)V, sizeof(float), &logits_b) != 0 ||
        scar_checked_mul3_sz((size_t)SCAR_QW4_SPEC_MAX_BATCH, (size_t)SCAR_QW4_RECENT_RING_CAP, sizeof(uint32_t), &rec_b) != 0 ||
        scar_checked_mul3_sz((size_t)SCAR_QW4_SPEC_MAX_BATCH, (size_t)SCAR_QW4_SAMP_META_WORDS, sizeof(uint32_t), &meta_b) != 0) {
        a.clear(); return false;
    }

    bool ok = true;
    @autoreleasepool {
        const MTLResourceOptions priv = MTLResourceStorageModePrivate;
        const MTLResourceOptions shr  = MTLResourceStorageModeShared;
        auto alloc_opt = [&](size_t bytes, __strong id<MTLBuffer>& dst, MTLResourceOptions opts) -> bool {
            if (bytes == 0u) { dst = nil; return true; }
            dst = [eng->device newBufferWithLength:bytes options:opts];
            return (dst != nil);
        };
        ok = ok && alloc_opt(dn_state_tot, a.d_dn_state_shadow,    priv);
        ok = ok && alloc_opt(dn_conv_tot,  a.d_dn_conv_shadow,     priv);
        ok = ok && alloc_opt(dn_qkv_tot,   a.d_dn_qkv_stash,       priv);
        ok = ok && alloc_opt(dn_a_tot,     a.d_dn_a_stash,         priv);
        ok = ok && alloc_opt(dn_b_tot,     a.d_dn_b_stash,         priv);
        ok = ok && alloc_opt(sc_k_tot,     a.d_sc_k_stash,         priv);
        ok = ok && alloc_opt(sc_v_tot,     a.d_sc_v_stash,         priv);
        ok = ok && alloc_opt(sc_q15_tot,   a.d_spec_q15_stash,     priv);
        ok = ok && alloc_opt(ple_conv_tot, a.d_ple_conv_shadow,    priv);
        ok = ok && alloc_opt(ple_k_tot,    a.d_ple_k_stash,        priv);
        ok = ok && alloc_opt(logits_b,     a.d_spec_logits,        priv);
        ok = ok && alloc_opt(rec_b,        a.d_spec_recent_tokens, shr);
        ok = ok && alloc_opt(meta_b,       a.d_spec_sample_meta,   shr);
        if (!ok) a.clear();
    }
    if (!ok) return false;
    a.initialized = true;
    return true;
}

/* Wave 2J-3: Central fail-closed eligibility gate for Zero-SCache-Clone GPU-Shadow speculative verify.
 * Checks ALL live SCache / bank / sink-fill / OOM / MoE x_col invariants up front so Phase 2 never mutates SCache in-place. */
static bool qw4_metal_spec_verify_eligible(
    const ScarQw4MetalEngine* eng,
    uint32_t count,
    uint32_t step_flags
) {
    if (eng == nullptr || count < 2u || count > SCAR_QW4_SPEC_MAX_BATCH || count > eng->prefill_super_batch) return false;
    const bool mute_uscar = ((step_flags & SCAR_QW4_STEP_MUTE_USCAR) != 0u);
    if (qw4_metal_has_active_uscar(eng, mute_uscar) || eng->d_cap_qy != nil) return false;
    if (eng->pso_scache_recall_chunk == nil || eng->pso_scache_score_precomp == nil ||
        eng->pso_scache_spec_q15_commit == nil ||
        eng->d_sc_pre_scores == nil || eng->d_sc_dirty_log == nil) {
        return false;
    }
    if (qw4_scache_precomp_tg(eng) < 32u) return false;

    /* Wave S2 (B6.4): Exact monoid-preserving SPEC_Q15_STASH (sb >= 1 stashed, folded in Phase 4 before 6a+6b)
     * unlocks batched GPU spec-verify on --ring-elastic (0-ULP equivalent to chunked prefill_tokens(n_acc) for
     * chunked SGM regimes, causal pre-eviction parity vs B=1, and bounded n_acc <= 9 steady-state lookahead).
     * On elastic write banks, require tail_len = scar_core_qw4_elastic_tail_len(b_cap_eff) >= count (b_cap_eff >= 4*count)
     * matching prefill_tokens so newly written intra-chunk tokens can never self-evict inside the same commit chunk. */
    const uint32_t nb = (eng->cfg.num_ring_banks > 0u) ? eng->cfg.num_ring_banks : 1u;
    const uint32_t wb = (nb >= 2u) ? scar_qw4_step_flags_route_bank(step_flags) : 0u;
    if (wb >= nb) return false;
    const uint32_t kb = (eng->cfg.biorth_buckets > 0u) ? eng->cfg.biorth_buckets : 1u;
    uint32_t b_cap_eff = eng->cfg.ring_len;
    bool wb_freeze = false;
    if (nb >= 2u) {
        b_cap_eff = eng->cfg.ring_banks[wb].cap;
        if ((eng->cfg.ring_banks[wb].policy_flags & SCAR_QW4_BANK_FREEZE_ONCE) != 0u) {
            wb_freeze = true;
            b_cap_eff = std::min(b_cap_eff, eng->cfg.ring_banks[0].cap);
        }
    }
    const bool wb_elastic = (nb >= 2u)
        ? (((eng->cfg.ring_banks[wb].policy_flags & SCAR_QW4_BANK_ELASTIC) != 0u) ||
           (wb_freeze && (eng->cfg.ring_banks[0].policy_flags & SCAR_QW4_BANK_ELASTIC) != 0u))
        : (eng->cfg.ring_elastic != 0);
    if (b_cap_eff < std::max<uint32_t>(16u, 2u * count)) return false;
    if (wb_elastic && scar_core_qw4_elastic_tail_len(b_cap_eff) < count) return false;

    for (const Qw4MtlLayer& ly : eng->layers) {
        if (ly.has_scache) {
            if (ly.qsa_hd > SCAR_QW4_MAX_HEAD_DIM || ly.qsa_n_kv == 0u || (ly.qsa_n_q % ly.qsa_n_kv) != 0u ||
                ly.sc_meta_buf == nil) {
                return false;
            }
            /* Inspect exact live sc_meta_buf so sink-fill & FREEZE_ONCE transitions fall back safely even after bank_clear/load_state! */
            const uint32_t* meta = static_cast<const uint32_t*>([ly.sc_meta_buf contents]);
            uint32_t rval = meta[1];
            uint32_t sink_cnt = meta[2];
            uint32_t bank_cap = eng->cfg.ring_len;
            if (nb >= 2u) {
                uint32_t bst_off = scar_core_qw4_sc_meta_bank_state_off(ly.qsa_n_kv, kb, wb);
                rval     = meta[bst_off + SCAR_QW4_SC_META_BANK_RVAL_OFF];
                bank_cap = eng->cfg.ring_banks[wb].cap;
            }
            if (wb_freeze && rval < bank_cap && (uint64_t)rval + (uint64_t)count > (uint64_t)bank_cap) {
                return false;
            }
            if ((wb == 0u || wb_freeze) && eng->cfg.sink_len > 0u && sink_cnt < eng->cfg.sink_len) {
                uint32_t b0_rval = (nb >= 2u)
                    ? meta[scar_core_qw4_sc_meta_bank_state_off(ly.qsa_n_kv, kb, 0u) + SCAR_QW4_SC_META_BANK_RVAL_OFF]
                    : meta[1];
                uint32_t b0_cap = (nb >= 2u) ? eng->cfg.ring_banks[0].cap : eng->cfg.ring_len;
                if ((uint64_t)b0_rval + (uint64_t)count > (uint64_t)b0_cap) {
                    return false;
                }
            }
        }
        if (ly.has_moe && !eng->moe_lru_enabled && qw4_cap_moe_win_for_x_col(eng, ly, count) < count) {
            return false;
        }
    }
    return true;
}

int scar_qw4_metal_spec_verify_tokens(
    ScarQw4MetalEngine* eng,
    const uint32_t* token_ids,
    uint32_t count,
    uint32_t step_flags,
    ScarQw4StepMetrics* out_metrics,
    uint32_t* out_n_accepted
) {
    if (out_n_accepted != nullptr) *out_n_accepted = 0u;
    if (eng == nullptr || eng->state_poisoned || eng->step_idx > SCAR_QW4_STATE_MAX_STEP_IDX ||
        (uint64_t)count > (SCAR_QW4_STATE_MAX_STEP_IDX - eng->step_idx)) {
        return -1;
    }
    if (scar_qw4_validate_spec_verify_args(
            token_ids, count, eng->info.vocab_size, step_flags,
            eng->cfg.num_ring_banks, out_metrics, out_n_accepted) != 0) {
        return -1;
    }
    qw4_metal_sync_uscar_if_changed(eng);

    bool eligible = false;
    @autoreleasepool {
        eligible = qw4_metal_spec_verify_eligible(eng, count, step_flags);
    }
    if (!eligible || !qw4_metal_ensure_spec_arena(eng)) {
        return scar_qw4_spec_verify_seq_cb(
            eng, qw4_mtl_spec_step_cb, token_ids, count, step_flags, out_metrics, out_n_accepted);
    }

    const uint32_t B         = count;
    const uint32_t V         = eng->info.vocab_size;
    const uint64_t base_step = eng->step_idx;
    const int      has_bpe_i = eng->has_bpe ? 1 : 0;
    const uint32_t eos_id    = eng->has_bpe ? eng->bpe_view.hdr.eos_id : 0u;
    const uint32_t nb        = (eng->cfg.num_ring_banks > 0u) ? eng->cfg.num_ring_banks : 1u;
    const uint32_t wb        = (nb >= 2u) ? scar_qw4_step_flags_route_bank(step_flags) : 0u;
    const uint32_t kb        = (eng->cfg.biorth_buckets > 0u) ? eng->cfg.biorth_buckets : 1u;
    const bool mute_uscar    = ((step_flags & SCAR_QW4_STEP_MUTE_USCAR) != 0u);
    auto& sa = eng->spec_arena;

    uint32_t ple_commit_hist_at[SCAR_QW4_SPEC_MAX_BATCH][3];
    uint32_t rec_pos_at[SCAR_QW4_SPEC_MAX_BATCH];
    uint32_t rec_len_at[SCAR_QW4_SPEC_MAX_BATCH];

    @autoreleasepool {
        /* 0. Prepare per-position EOS-safe PLE history & Engram decodes (host-side, zero persistent mutation!) */
        {
            uint32_t cur_h[3];
            memcpy(cur_h, eng->ple_tok_hist, sizeof(cur_h));
            uint32_t step_h_all[SCAR_QW4_SPEC_MAX_BATCH][3];
            for (uint32_t b = 0u; b < B; ++b) {
                scar_qw4_ple_step_hist(cur_h, token_ids[b], has_bpe_i, eos_id, V, step_h_all[b], ple_commit_hist_at[b]);
                memcpy(cur_h, ple_commit_hist_at[b], sizeof(cur_h));
            }
            if (eng->has_engram && eng->any_ple) {
                float* dst_cat = static_cast<float*>([eng->d_engram_cat contents]);
                if (dst_cat == nullptr) return -1;
                if (scar_qw4_decode_engram_reader_batch_f32(&eng->eng_reader, &step_h_all[0][0], B, dst_cat) != 0) {
                    return -1;
                }
            }
        }

        /* Build exact causal per-position recent_tokens snapshots [0..B-1] (0.0-ULP anti-loop & reactive cycle parity!) */
        uint32_t* spec_rec_all = static_cast<uint32_t*>([sa.d_spec_recent_tokens contents]);
        const uint32_t* base_rec = static_cast<const uint32_t*>([eng->d_recent_tokens contents]);
        {
            uint32_t work_rec[SCAR_QW4_RECENT_RING_CAP];
            memcpy(work_rec, base_rec, sizeof(work_rec));
            uint32_t rpos = eng->recent_pos;
            uint32_t rlen = eng->recent_len;
            for (uint32_t b = 0u; b < B; ++b) {
                work_rec[rpos] = token_ids[b];
                rpos = (rpos + 1u) % SCAR_QW4_RECENT_RING_CAP;
                if (rlen < SCAR_QW4_RECENT_RING_CAP) rlen++;
                memcpy(spec_rec_all + (size_t)b * (size_t)SCAR_QW4_RECENT_RING_CAP, work_rec, sizeof(work_rec));
                rec_pos_at[b] = rpos;
                rec_len_at[b] = rlen;
            }
        }

        uint32_t* uh = static_cast<uint32_t*>([eng->d_uscar_hits contents]);
        memset(uh, 0, SCAR_QW4_HIT_BUF_WORDS * sizeof(uint32_t));
        if (!eng->embed_host_pread) {
            memcpy([eng->d_batch_token_ids contents], token_ids, (size_t)B * sizeof(uint32_t));
        }
        if (eng->embed_host_pread && qw4_metal_fill_host_embed(eng, token_ids, B, eng->d_batch_h_state) != 0) {
            return -1;
        }

        /* Phase 1 & 2 & 3: Shadow Blit (DeltaNet + PLE ONLY; zero SCache Ring/Biorth/W_fast/Q15 clone!) -> Batched Forward -> Batched lm_head + B Causal Readouts */
        Qw4PrefillCbState cbs;
        auto fail_verify = [&]() -> int {
            if (cbs.enc != nil) {
                [cbs.enc endEncoding];
                cbs.enc = nil;
            }
            (void)qw4_drain_cb(cbs.cmd);
            (void)qw4_drain_cb(cbs.prev_done);
            (void)qw4_drain_cb(cbs.hit_cmd);
            (void)qw4_drain_cb(cbs.in_flight_cmd);
            qw4_metal_lru_sync_event_on_fail(eng);
            if (cbs.committed_any_cb) eng->state_poisoned = true;
            return -1;
        };
        cbs.cmd = [eng->queue commandBuffer];
        if (cbs.cmd == nil) return -1;

        /* Phase 1: Blit DeltaNet & PLE persistent state into lazy shadows BEFORE any compute encoder! */
        {
            id<MTLBlitCommandEncoder> blit = [cbs.cmd blitCommandEncoder];
            if (blit == nil) return -1;
            for (size_t l = 0u; l < eng->layers.size(); ++l) {
                const Qw4MtlLayer& ly = eng->layers[l];
                if (ly.has_deltanet) {
                    if (ly.dn_state_s != nil && sa.d_dn_state_shadow != nil) {
                        [blit copyFromBuffer:ly.dn_state_s sourceOffset:0 toBuffer:sa.d_dn_state_shadow
                            destinationOffset:sa.dn_state_off[l] size:[ly.dn_state_s length]];
                    }
                    if (ly.dn_conv_ring != nil && sa.d_dn_conv_shadow != nil) {
                        [blit copyFromBuffer:ly.dn_conv_ring sourceOffset:0 toBuffer:sa.d_dn_conv_shadow
                            destinationOffset:sa.dn_conv_off[l] size:[ly.dn_conv_ring length]];
                    }
                }
                if (ly.has_ple && ly.ple_conv_k > 0u && ly.ple_conv_ring != nil && sa.d_ple_conv_shadow != nil) {
                    [blit copyFromBuffer:ly.ple_conv_ring sourceOffset:0 toBuffer:sa.d_ple_conv_shadow
                        destinationOffset:sa.ple_conv_off[l] size:[ly.ple_conv_ring length]];
                }
            }
            if (sa.d_spec_q15_stash != nil) {
                [blit fillBuffer:sa.d_spec_q15_stash range:NSMakeRange(0, [sa.d_spec_q15_stash length]) value:0];
            }
            [blit endEncoding];
        }

        cbs.enc = [cbs.cmd computeCommandEncoder];
        if (cbs.enc == nil) return -1;

        /* 2a. Batched embed_tokens into d_batch_h_state[B * hc * D] */
        qw4_encode_embed_batch(eng, cbs.enc, B);

        /* 2b. All layers: direct-to-stash Attention/PLE (read-only SCache 6p+6c_chunk, SPEC_Q15_STASH) + unmodified MoE */
        for (uint32_t l = 0u; l < eng->info.num_layers; ++l) {
            Qw4MtlLayer& ly = eng->layers[l];
            qw4_metal_encode_layer_attn_batch(eng, l, 0u, B, base_step, true, step_flags, cbs.enc, &sa);
            if (ly.has_moe) {
                if (!eng->moe_lru_enabled) {
                    qw4_metal_encode_layer_moe_indirect_window(
                        eng, ly, 0u, B, ly.moe_slab_buf, ly.moe_slab_rel_off, ly.moe_slots_buf, 0u, cbs.enc);
                } else {
                    if (qw4_metal_lru_encode_layer_batch(eng, l, 0u, B, cbs) != 0) {
                        return fail_verify();
                    }
                }
            }
        }

        /* Phase 3: Batched lm_head (1x 254 MB weight read, SGM at B >= 4!) + B sequential causal Tsallis-1.5 + Noble-8 QMC readouts */
        qw4_encode_final_logits_batch(eng, cbs.enc, eng->d_batch_h_state, 0u, B, sa.d_spec_logits);
        for (uint32_t b = 0u; b < B; ++b) {
            ScarGpuQw4SampleParams sp;
            const uint32_t* rec_b = spec_rec_all + (size_t)b * (size_t)SCAR_QW4_RECENT_RING_CAP;
            scar_qw4_init_gpu_sample_params(&sp, V, &eng->cfg, rec_len_at[b], rec_pos_at[b], rec_b, base_step + (uint64_t)b);
            qw4_encode_sample_one(
                eng, cbs.enc,
                sa.d_spec_logits,        (NSUInteger)((size_t)b * (size_t)V * sizeof(float)),
                sa.d_spec_recent_tokens, (NSUInteger)((size_t)b * (size_t)SCAR_QW4_RECENT_RING_CAP * sizeof(uint32_t)),
                sa.d_spec_sample_meta,   (NSUInteger)((size_t)b * (size_t)SCAR_QW4_SAMP_META_WORDS * sizeof(uint32_t)),
                sp);
        }

        [cbs.enc endEncoding];
        cbs.enc = nil;
        cbs.committed_any_cb = true;
        {
            int vrc = scar_metal_commit_and_wait_common(cbs.cmd, -1);
            cbs.cmd = nil;
            if (!qw4_drain_cb(cbs.hit_cmd))       vrc = -1;
            if (!qw4_drain_cb(cbs.in_flight_cmd)) vrc = -1;
            if (!qw4_drain_cb(cbs.prev_done))     vrc = -1;
            if (vrc != 0) return fail_verify();
        }

        /* Host acceptance scan over exact Tsallis-1.5 + Noble-8 QMC outputs (n_acc in [1..B]) */
        const uint32_t* sm_all = static_cast<const uint32_t*>([sa.d_spec_sample_meta contents]);
        uint32_t n_acc = 1u;
        for (uint32_t b = 0u; b + 1u < B; ++b) {
            const uint32_t* smb = sm_all + (size_t)b * (size_t)SCAR_QW4_SAMP_META_WORDS;
            if (!scar_core_qw4_spec_accept_match(smb[1], smb[0], token_ids[b + 1u])) break;
            n_acc = b + 2u;
        }

        /* Phase 4: Commit / Rollback CB (~0.3 ms on full accept, ~1.1 ms on partial accept; 0 GEMMs, 0 SSD!) */
        id<MTLCommandBuffer> commit_cb = [eng->queue commandBuffer];
        if (commit_cb == nil) {
            eng->state_poisoned = true;
            return -1;
        }
        /* Wave 2M-1: Skip MTLBlitCommandEncoder entirely on full accept (n_acc == B). */
        if (n_acc < B) {
            id<MTLBlitCommandEncoder> blit = [commit_cb blitCommandEncoder];
            if (blit == nil) {
                eng->state_poisoned = true;
                return -1;
            }
            for (size_t l = 0u; l < eng->layers.size(); ++l) {
                const Qw4MtlLayer& ly = eng->layers[l];
                if (ly.has_deltanet) {
                    if (ly.dn_state_s != nil && sa.d_dn_state_shadow != nil) {
                        [blit copyFromBuffer:sa.d_dn_state_shadow sourceOffset:sa.dn_state_off[l]
                                    toBuffer:ly.dn_state_s destinationOffset:0 size:[ly.dn_state_s length]];
                    }
                    if (ly.dn_conv_ring != nil && sa.d_dn_conv_shadow != nil) {
                        [blit copyFromBuffer:sa.d_dn_conv_shadow sourceOffset:sa.dn_conv_off[l]
                                    toBuffer:ly.dn_conv_ring destinationOffset:0 size:[ly.dn_conv_ring length]];
                    }
                }
                if (ly.has_ple && ly.ple_conv_k > 0u && ly.ple_conv_ring_len > 0u &&
                    ly.ple_conv_ring != nil && sa.d_ple_conv_shadow != nil && sa.d_ple_k_stash != nil) {
                    [blit copyFromBuffer:sa.d_ple_conv_shadow sourceOffset:sa.ple_conv_off[l]
                                toBuffer:ly.ple_conv_ring destinationOffset:0 size:[ly.ple_conv_ring length]];
                    const uint32_t rlen = ly.ple_conv_ring_len;
                    const uint32_t pr   = ly.ple_key_proj.rows;
                    const NSUInteger row_b = (NSUInteger)((size_t)pr * sizeof(float));
                    const uint32_t b_start = (n_acc > rlen) ? (n_acc - rlen) : 0u;
                    for (uint32_t b = b_start; b < n_acc; ++b) {
                        const uint32_t slot = (ly.ple_conv_pos + b) % rlen;
                        [blit copyFromBuffer:sa.d_ple_k_stash
                                sourceOffset:(sa.ple_k_off[l] + (NSUInteger)((size_t)b * (size_t)pr * sizeof(float)))
                                    toBuffer:ly.ple_conv_ring
                           destinationOffset:(NSUInteger)((size_t)slot * (size_t)pr * sizeof(float))
                                        size:row_b];
                    }
                }
            }
            [blit endEncoding];
        }

        id<MTLComputeCommandEncoder> cenc = [commit_cb computeCommandEncoder];
        if (cenc == nil) {
            eng->state_poisoned = true;
            return -1;
        }
        /* 4a. If partial accept (n_acc < B), replay DeltaNet recurrence strictly for n_acc tokens (0 GEMMs!) */
        if (n_acc < B) {
            for (size_t l = 0u; l < eng->layers.size(); ++l) {
                const Qw4MtlLayer& ly = eng->layers[l];
                if (!ly.has_deltanet) continue;
                const uint32_t dn_cpos = (ly.dn_conv_k > 0u) ? (ly.dn_conv_pos % ly.dn_conv_k) : 0u;
                qw4_encode_deltanet_recur_batch(
                    eng, cenc, ly,
                    sa.d_dn_qkv_stash, sa.dn_qkv_off[l],
                    nil,
                    sa.d_dn_a_stash, sa.dn_a_off[l],
                    sa.d_dn_b_stash, sa.dn_b_off[l],
                    dn_cpos, n_acc);
            }
        }

        /* 4b. Commit accepted draft Q15 deltas (n_acc > 1 only) + SCache 6a + conditional 6b strictly for t_cnt = n_acc tokens */
        const uint32_t q15_rl    = std::min(std::max(eng->cfg.ring_len, 1u), (uint32_t)SCAR_QW4_MAX_RING_LEN);
        const uint32_t q15_bmax  = std::min(std::max(eng->cfg.biorth_slots, 1u), (uint32_t)SCAR_QW4_MAX_BIORTH_TOTAL_SLOTS);
        const uint32_t q15_h_str = scar_core_qw4_spec_q15_head_stride(q15_rl, q15_bmax);
        const NSUInteger q15_tg  = scar_metal_clamped_tg_256(eng->pso_scache_spec_q15_commit);
        for (size_t l = 0u; l < eng->layers.size(); ++l) {
            const Qw4MtlLayer& ly = eng->layers[l];
            if (!ly.has_scache) continue;
            const bool is_anc     = ((uint32_t)l == eng->uscar_anchor_layer);
            const bool want_drain = qw4_metal_want_uscar_drain(eng, ly, is_anc, mute_uscar);
            ScarGpuQw4ScacheParams psp = qw4_init_scache_chunk_params(
                eng, ly, base_step, wb,
                want_drain ? (uint32_t)SCAR_QW4_SC_USCAR_BIT_DRAIN : 0u,
                (uint32_t)SCAR_QW4_SC_CTRL_CHUNK_BIT, n_acc);
            if (n_acc > 1u && q15_h_str > 0u && sa.d_spec_q15_stash != nil && l < sa.sc_q15_off.size()) {
                [cenc setComputePipelineState:eng->pso_scache_spec_q15_commit];
                [cenc setBytes:&psp length:sizeof(psp) atIndex:0];
                [cenc setBuffer:sa.d_spec_q15_stash offset:sa.sc_q15_off[l] atIndex:1];
                [cenc setBuffer:ly.sc_ring_attn_q15 offset:0 atIndex:2];
                [cenc setBuffer:ly.sc_biorth_attn_q15 offset:0 atIndex:3];
                [cenc setBuffer:eng->d_sc_intra_q15 offset:0 atIndex:4];
                [cenc dispatchThreadgroups:MTLSizeMake(((NSUInteger)q15_h_str + q15_tg - 1u) / q15_tg,
                                                       (NSUInteger)std::max(ly.qsa_n_kv, 1u), 1)
                     threadsPerThreadgroup:MTLSizeMake(q15_tg, 1, 1)];
            }
            qw4_encode_scache_chunk_commit(
                eng, cenc, ly, psp,
                eng->d_dummy, 0u,
                sa.d_sc_k_stash, sa.sc_k_off[l],
                sa.d_sc_v_stash, sa.sc_v_off[l],
                nb, wb, kb, base_step + (uint64_t)(n_acc - 1u));
        }
        [cenc endEncoding];
        cenc = nil;

        if (scar_metal_commit_and_wait_common(commit_cb, -1) != 0) {
            eng->state_poisoned = true;
            return -1;
        }

        /* Commit host recurrent state strictly for n_acc tokens! */
        memcpy(eng->ple_tok_hist, ple_commit_hist_at[n_acc - 1u], sizeof(eng->ple_tok_hist));
        for (Qw4MtlLayer& ly : eng->layers) {
            if (ly.has_ple && ly.ple_conv_ring_len > 0u) {
                ly.ple_conv_pos = (ly.ple_conv_pos + n_acc) % ly.ple_conv_ring_len;
            }
            if (ly.has_deltanet && ly.dn_conv_k > 0u) {
                ly.dn_conv_pos = (ly.dn_conv_pos + n_acc) % ly.dn_conv_k;
            }
        }
        memcpy([eng->d_recent_tokens contents],
               spec_rec_all + (size_t)(n_acc - 1u) * (size_t)SCAR_QW4_RECENT_RING_CAP,
               (size_t)SCAR_QW4_RECENT_RING_CAP * sizeof(uint32_t));
        eng->recent_pos = rec_pos_at[n_acc - 1u];
        eng->recent_len = rec_len_at[n_acc - 1u];
        eng->step_idx  += (uint64_t)n_acc;

        /* Populate ScarQw4StepMetrics[0..n_acc-1] via single-source scar_qw4_populate_gpu_step_metrics */
        double innov_sum = 0.0;
        uint32_t innov_cnt = 0u;
        qw4_collect_scache_innov(eng, &innov_sum, &innov_cnt);
        for (uint32_t b = 0u; b < n_acc; ++b) {
            const uint32_t* smb = sm_all + (size_t)b * (size_t)SCAR_QW4_SAMP_META_WORDS;
            scar_qw4_populate_gpu_step_metrics(
                0, smb, uh, innov_sum, innov_cnt,
                eng->state_bytes, eng->init_state_bytes, base_step + (uint64_t)b, &out_metrics[b]);
            out_metrics[b].spec_batched = 1u;
        }
        *out_n_accepted = n_acc;
        return 0;
    }
}

int scar_qw4_metal_collect_calib_stats(
    ScarQw4MetalEngine* eng,
    const uint32_t* token_ids,
    uint32_t count,
    float* out_gu_col_rms,
    float* out_exp_mass
) {
    if (eng == nullptr || eng->state_poisoned) return -1;
    const uint32_t L = eng->info.num_layers;
    const uint32_t D = eng->info.d_model;
    const uint32_t E = eng->info.num_experts;
    if (scar_qw4_validate_collect_calib_args(
            token_ids, count, eng->info.vocab_size, L, D, E, out_gu_col_rms, out_exp_mass) != 0) {
        return -1;
    }

    size_t gu_me_bytes = 0u, exp_me_bytes = 0u;
    const uint32_t E_alloc = std::max(E, 1u);
    if (scar_checked_mul3_sz((size_t)L, (size_t)(2u * D), sizeof(float), &gu_me_bytes) != 0 ||
        scar_checked_mul3_sz((size_t)L, (size_t)(2u * E_alloc), sizeof(float), &exp_me_bytes) != 0) {
        return -1;
    }
    if (scar_qw4_metal_reset_state(eng) != 0) return -1;

    int rc = -1;
    @autoreleasepool {
        __strong id<MTLBuffer> cal_gu  = [eng->device newBufferWithLength:(NSUInteger)gu_me_bytes options:MTLResourceStorageModeShared];
        __strong id<MTLBuffer> cal_exp = [eng->device newBufferWithLength:(NSUInteger)exp_me_bytes options:MTLResourceStorageModeShared];
        if (cal_gu == nil || cal_exp == nil || [cal_gu contents] == nullptr || [cal_exp contents] == nullptr) {
            return -1;
        }
        memset([cal_gu contents], 0, gu_me_bytes);
        memset([cal_exp contents], 0, exp_me_bytes);
        eng->d_cal_gu_me  = cal_gu;
        eng->d_cal_exp_me = cal_exp;

        rc = scar_qw4_metal_prefill_tokens(
            eng, token_ids, count,
            SCAR_QW4_STEP_SKIP_READOUT | SCAR_QW4_STEP_MUTE_USCAR,
            nullptr, nullptr);

        eng->d_cal_gu_me  = nil;
        eng->d_cal_exp_me = nil;

        if (rc == 0) {
            scar_qw4_finalize_calib_2e_host(
                static_cast<const uint8_t*>([cal_gu contents]),
                static_cast<const uint8_t*>([cal_exp contents]),
                L, D, E, count, out_gu_col_rms, out_exp_mass);
        }
        cal_gu  = nil;
        cal_exp = nil;
    }
    if (!eng->state_poisoned && scar_qw4_metal_reset_state(eng) != 0) return -1;
    return rc;
}

} /* extern "C" */
