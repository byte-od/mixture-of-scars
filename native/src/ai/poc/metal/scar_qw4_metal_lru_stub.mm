/*
 * native/src/ai/poc/metal/scar_qw4_metal_lru_stub.mm
 *
 * Wave 2C Fail-Closed Stub for legacy v1 Wave-LRU S3-FIFO + Slab-Stream (compiled when SCAR_ENABLE_V1 == 0).
 * Full-ZC (including Apex RAW_FP16 embed_host_pread over F_NOCACHE) stays 100% live in scar_qw4_metal.mm.
 * Any explicit LRU/Slab-Stream request OR AUTO RWSS overflow fails closed with an actionable rebuild hint.
 */

#include "scar_qw4_metal_priv.h"
#include <stdio.h>

SCAR_MTL_INTERNAL int qw4_metal_lru_resolve_open_policy(
    const ScarQw4EngineConfig& cfg,
    bool has_any_moe,
    uint64_t rwss_bytes,
    uint64_t rwss_thresh,
    uint64_t auto_need_bytes,
    bool auto_overflow,
    Qw4MtlLruOpenPolicy* out_pol,
    bool* out_use_moe_lru
) {
    if (out_pol == nullptr || out_use_moe_lru == nullptr) return -1;
    *out_use_moe_lru = false;
    if (scar_core_v1_enabled() != 0 || scar_runtime_v1_enabled() != 0) return -1;
    if (qw4_metal_lru_parse_open_env(cfg, out_pol) != 0) return -1;

    const bool explicit_lru_req =
        (out_pol->eff_budget_mb > 0ULL) ||
        (out_pol->max_slots_rc == 1) ||
        (out_pol->pool_cap_rc == 1) ||
        (out_pol->slab_stream_rc == 1 && out_pol->slab_stream_ov != 0ULL);
    if (explicit_lru_req) {
        fprintf(stderr,
                "ScarQw4Metal: legacy v1 Budgeted MoE S3-FIFO LRU / Slab-Stream is disabled in default SCAR_ENABLE_V1=0 build "
                "(rebuild with `make -C native SCAR_ENABLE_V1=1 poc`).\n");
        return -1;
    }

    const bool explicit_off = (out_pol->has_explicit_budget && out_pol->eff_budget_mb == 0ULL);
    if (has_any_moe && !explicit_off && rwss_bytes > 0ULL &&
        (auto_overflow || auto_need_bytes > rwss_thresh)) {
        fprintf(stderr,
                "ScarQw4Metal: model working set (%.2f GiB) exceeds Full Zero-Copy RWSS threshold (%.2f GiB) under SCAR_ENABLE_V1=0; "
                "rebuild with `make -C native SCAR_ENABLE_V1=1 poc` for legacy Wave-LRU/Slab-Stream, "
                "or pass `--moe-lru-mb off` to force Full Zero-Copy.\n",
                (double)auto_need_bytes / (1024.0 * 1024.0 * 1024.0),
                (double)rwss_thresh / (1024.0 * 1024.0 * 1024.0));
        return -1;
    }

    return 0;
}

SCAR_MTL_INTERNAL int qw4_metal_lru_open_pre_scratch(
    ScarQw4MetalEngine* eng,
    Qw4MtlLruOpenPolicy* pol,
    const ScarQw4HeaderV1* h,
    uint64_t rwss_bytes,
    uint64_t state_bytes,
    uint64_t base_scratch_bytes,
    uint64_t plan128_total_bytes,
    uint64_t max_slot_stride,
    uint64_t max_slab_bytes,
    size_t def_cap,
    size_t max_buf_len
) {
    (void)pol; (void)h; (void)rwss_bytes; (void)state_bytes; (void)base_scratch_bytes;
    (void)plan128_total_bytes; (void)max_slot_stride; (void)max_slab_bytes; (void)def_cap; (void)max_buf_len;
    return (eng != nullptr && !eng->moe_lru_enabled) ? 0 : -1;
}

SCAR_MTL_INTERNAL bool qw4_metal_lru_can_fit_moe_tier(
    const ScarQw4MetalEngine* eng,
    const Qw4MtlLruOpenPolicy& pol,
    uint64_t rwss_bytes,
    uint64_t state_bytes,
    uint64_t base_scratch_bytes,
    uint64_t plan_total_bytes
) {
    (void)eng; (void)pol; (void)rwss_bytes; (void)state_bytes; (void)base_scratch_bytes; (void)plan_total_bytes;
    return false;
}

SCAR_MTL_INTERNAL void qw4_metal_lru_release_slab_stream(
    ScarQw4MetalEngine* eng,
    Qw4MtlLruOpenPolicy* pol_opt
) {
    (void)eng; (void)pol_opt;
}

SCAR_MTL_INTERNAL int qw4_metal_lru_open_alloc_pools(
    ScarQw4MetalEngine* eng,
    Qw4MtlLruOpenPolicy* pol,
    const ScarQw4HeaderV1* h,
    uint64_t rwss_bytes,
    uint64_t state_bytes,
    uint64_t total_scratch_bytes
) {
    (void)pol; (void)h; (void)rwss_bytes; (void)state_bytes; (void)total_scratch_bytes;
    return (eng != nullptr && !eng->moe_lru_enabled) ? 0 : -1;
}

SCAR_MTL_INTERNAL void qw4_metal_lru_close(ScarQw4MetalEngine* eng) {
    if (eng == nullptr) return;
    eng->moe_lru_enabled = false;
    eng->moe_slab_stream_enabled = false;
    eng->lru = nullptr;
}

SCAR_MTL_INTERNAL void qw4_metal_lru_reset_pins(ScarQw4MetalEngine* eng) {
    (void)eng;
}

SCAR_MTL_INTERNAL void qw4_metal_lru_fill_stats(const ScarQw4MetalEngine* eng, ScarQw4MetalLruStats* out_stats) {
    (void)eng; (void)out_stats;
}

SCAR_MTL_INTERNAL int qw4_metal_lru_decode_layer(
    ScarQw4MetalEngine* eng,
    uint32_t layer_idx,
    Qw4MtlLayer& ly,
    uint32_t K,
    id<MTLBuffer> norm_in,
    __strong id<MTLCommandBuffer>& cmd,
    __strong id<MTLComputeCommandEncoder>& enc,
    __strong id<MTLCommandBuffer>& prev_done,
    __strong id<MTLCommandBuffer>& in_flight_cmd,
    __strong id<MTLCommandBuffer>& hit_cmd,
    bool* io_committed_any_cb,
    uint32_t* out_k_eff,
    bool* out_use_decode_perm
) {
    (void)eng; (void)layer_idx; (void)ly; (void)K; (void)norm_in;
    (void)cmd; (void)enc; (void)prev_done; (void)in_flight_cmd; (void)hit_cmd;
    (void)io_committed_any_cb; (void)out_k_eff; (void)out_use_decode_perm;
    return -1;
}

SCAR_MTL_INTERNAL void qw4_metal_lru_sync_event_on_fail(ScarQw4MetalEngine* eng) {
    (void)eng;
}

SCAR_MTL_INTERNAL int qw4_metal_lru_encode_layer_batch(
    ScarQw4MetalEngine* eng,
    uint32_t layer_idx,
    uint32_t m_tok_off,
    uint32_t B_m,
    Qw4PrefillCbState& cbs
) {
    (void)eng; (void)layer_idx; (void)m_tok_off; (void)B_m; (void)cbs;
    return -1;
}

SCAR_MTL_INTERNAL int qw4_metal_lru_prefill_super_chunk_layers(
    ScarQw4MetalEngine* eng,
    uint32_t S,
    uint64_t base_step,
    bool is_last_super,
    bool do_slab_warmup,
    bool skip_readout,
    uint32_t step_flags,
    Qw4PrefillCbState& cbs
) {
    (void)eng; (void)S; (void)base_step; (void)is_last_super;
    (void)do_slab_warmup; (void)skip_readout; (void)step_flags; (void)cbs;
    return -1;
}
