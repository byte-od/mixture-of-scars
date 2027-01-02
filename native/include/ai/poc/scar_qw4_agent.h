/*
 * native/include/scar_qw4_agent.h
 *
 * Route 1 PoC (Qwen4-35B-SCache, Paper 2b) Sovereign Native Agentic Layer:
 *   - Backend-agnostic ScarQw4BackendOps vtable (C99 & Apple Metal Zero-Copy)
 *   - Bounded In-RAM O(1) SCARQW4S Prefix Snapshot Cache (ScarQw4PrefixCache,
 *     exact token-prefix memcmp, dual entry+byte caps, GDPR uscar_epoch invalidation)
 *   - Qwen4 ChatML + <tools> Prompt Formatter & <think>/<tool_call> Structured Parser
 *   - Incremental 4-byte UTF-8 + Delimiter Holdback Stream Decoder (SSE safe)
 *   - External OpenAI HTTP/1.1 Wire JSON Request/Response Adapter (zero third-party deps;
 *     100% Tsallis-1.5 + Noble-8 QMC + 0xFFFFFFFFu epistemic vacuum — zero argmax/Softmax)
 *
 * Architectural Transparency (AGENTS.md §1):
 *   Strictly isolated external-checkpoint Route 1 PoC adapter. Core sovereign
 *   MoS + SCache engines (SCARFD10, Titan-1024-MH4, Makefile.physics) do not
 *   depend on this header.
 */

#ifndef SCAR_QW4_AGENT_H
#define SCAR_QW4_AGENT_H

#include "scar_qw4_engine.h"

#include <stddef.h>
#include <stdint.h>
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

#define SCAR_QW4_PREFIX_CACHE_MAX_ENTRIES      16u
#define SCAR_QW4_PREFIX_CACHE_MAX_MB           4096u
#define SCAR_QW4_DISK_PREFIX_CACHE_MAX_ENTRIES 64u
#define SCAR_QW4_DISK_PREFIX_CACHE_MAX_MB      16384u
#define SCAR_QW4_MIN_PREFIX_STRIDE             16u
#define SCAR_QW4_DEFAULT_PREFIX_STRIDE         4096u
#define SCAR_QW4_AGENT_MAX_MESSAGES            512u
#define SCAR_QW4_AGENT_MAX_TOOL_CALLS          32u
#define SCAR_QW4_AGENT_MAX_STOP_STRINGS        8u
#define SCAR_QW4_AGENT_DEFAULT_MAX_TOKENS      2048u
#define SCAR_QW4_AGENT_HARD_MAX_TOKENS         16384u
#define SCAR_QW4_AGENT_MAX_STRBUF              (16u * 1024u * 1024u)
#define SCAR_QW4_USCAR_REMEMBER_MAX_BODY_BYTES 65536u
#define SCAR_QW4_ADMIN_SMALL_MAX_BODY_BYTES    4096u
#define SCAR_QW4_USER_ID_MAX_BYTES             256u
#define SCAR_QW4_STATE_DIR_USCAR_FILENAME      "memory.uscar"
#define SCAR_QW4_ZERO_TEMP_INV_TEMP_F32        16.0f /* High finite Tsallis-1.5 inv_temp (zero argmax!) */

/* ============================================================================
 * 1. Backend-Agnostic Vtable (Zero #ifdef SCAR_HAS_METAL Sprawl in Consumers)
 * ============================================================================ */

typedef struct {
    void*       ctx;
    const char* backend_name;
    int      (*reset_state)(void* ctx);
    int      (*clear_recent_tokens)(void* ctx);
    int      (*bank_clear_mask)(void* ctx, uint32_t bank_mask);
    int      (*bank_set_tag)(void* ctx, uint32_t bank, uint32_t tag, int supersede_before);
    int      (*get_info)(const void* ctx, ScarQw4ModelInfo* out_info);
    uint64_t (*state_bytes)(const void* ctx);
    const ScarBpeView* (*get_bpe)(const void* ctx);
    int      (*step_token_ex)(void* ctx, uint32_t token_id, uint32_t step_flags,
                              float* out_logits_opt, ScarQw4StepMetrics* out_metrics);
    int      (*prefill_tokens)(void* ctx, const uint32_t* token_ids, uint32_t count,
                               uint32_t step_flags, float* out_last_logits_opt,
                               ScarQw4StepMetrics* out_last_metrics);
    int      (*spec_verify_tokens)(void* ctx, const uint32_t* token_ids, uint32_t count,
                                   uint32_t step_flags, ScarQw4StepMetrics* out_metrics,
                                   uint32_t* out_n_accepted);
    int      (*set_readout_params)(void* ctx, float inv_temp, float vacuum_kappa, float anti_loop_pen);
    int      (*gdpr_wipe_0x00)(void* ctx, uint64_t cartridge_hash);
    int      (*uscar_remember_tokens)(void* ctx, uint64_t cartridge_hash, const uint32_t* token_ids,
                                      uint32_t count, uint16_t r_eff, float ridge_lambda,
                                      float horizon_kappa, uint32_t* out_n_obs_opt);
    int      (*uscar_drain_biorth)(void* ctx, uint32_t min_batch, uint32_t* out_drained_opt, uint64_t* out_hash_opt);
    int      (*uscar_get_stats)(const void* ctx, UScarStatsV2* out_stats);
    size_t   (*state_snapshot_bytes)(const void* ctx);
    int      (*save_state_mem)(const void* ctx, uint8_t* dst, size_t dst_cap, size_t* out_written);
    int      (*load_state_mem)(void* ctx, const uint8_t* src, size_t src_len, int verify_crc);
    int      (*save_state_file)(const void* ctx, const char* path);
    int      (*load_state_file)(void* ctx, const char* path, int verify_crc);
    uint64_t (*state_geom_hash)(const void* ctx);
    uint64_t (*uscar_fingerprint)(const void* ctx);
    int      (*collect_calib_stats)(void* ctx, const uint32_t* token_ids, uint32_t count,
                                    float* out_gu_col_rms, float* out_exp_mass);
} ScarQw4BackendOps;

int scar_qw4_backend_init_cpu(ScarQw4CpuEngine* eng, ScarQw4BackendOps* out_ops);

/* Header-only Metal vtable wrappers so libscar_codec stays 100% free of Metal framework deps. */
static inline int scar_qw4_mtl_wrap_reset(void* c) { return scar_qw4_metal_reset_state((ScarQw4MetalEngine*)c); }
static inline int scar_qw4_mtl_wrap_clear_rec(void* c) { return scar_qw4_metal_clear_recent_tokens((ScarQw4MetalEngine*)c); }
static inline int scar_qw4_mtl_wrap_bank_clr(void* c, uint32_t m) { return scar_qw4_metal_bank_clear_mask((ScarQw4MetalEngine*)c, m); }
static inline int scar_qw4_mtl_wrap_bank_tag(void* c, uint32_t b, uint32_t t, int s) {
    return scar_qw4_metal_bank_set_tag((ScarQw4MetalEngine*)c, b, t, s);
}
static inline int scar_qw4_mtl_wrap_info(const void* c, ScarQw4ModelInfo* i) { return scar_qw4_metal_get_info((const ScarQw4MetalEngine*)c, i); }
static inline uint64_t scar_qw4_mtl_wrap_sbytes(const void* c) { return scar_qw4_metal_state_bytes((const ScarQw4MetalEngine*)c); }
static inline const ScarBpeView* scar_qw4_mtl_wrap_bpe(const void* c) { return scar_qw4_metal_get_bpe((const ScarQw4MetalEngine*)c); }
static inline int scar_qw4_mtl_wrap_step(void* c, uint32_t t, uint32_t f, float* l, ScarQw4StepMetrics* m) {
    return scar_qw4_metal_step_token_ex((ScarQw4MetalEngine*)c, t, f, l, m);
}
static inline int scar_qw4_mtl_wrap_prefill(void* c, const uint32_t* ids, uint32_t n, uint32_t f, float* l, ScarQw4StepMetrics* m) {
    return scar_qw4_metal_prefill_tokens((ScarQw4MetalEngine*)c, ids, n, f, l, m);
}
static inline int scar_qw4_mtl_wrap_spec_verify(void* c, const uint32_t* ids, uint32_t n, uint32_t f, ScarQw4StepMetrics* m, uint32_t* out_acc) {
    return scar_qw4_metal_spec_verify_tokens((ScarQw4MetalEngine*)c, ids, n, f, m, out_acc);
}
static inline int scar_qw4_mtl_wrap_readout(void* c, float it, float vk, float al) {
    return scar_qw4_metal_set_readout_params((ScarQw4MetalEngine*)c, it, vk, al);
}
static inline int scar_qw4_mtl_wrap_wipe(void* c, uint64_t h) { return scar_qw4_metal_gdpr_wipe_0x00((ScarQw4MetalEngine*)c, h); }
static inline int scar_qw4_mtl_wrap_remember(void* c, uint64_t h, const uint32_t* ids, uint32_t n,
                                             uint16_t r, float lam, float kap, uint32_t* out_n) {
    return scar_qw4_metal_uscar_remember_tokens((ScarQw4MetalEngine*)c, h, ids, n, r, lam, kap, out_n);
}
static inline int scar_qw4_mtl_wrap_drain(void* c, uint32_t mb, uint32_t* out_d, uint64_t* out_h) {
    return scar_qw4_metal_uscar_drain_biorth((ScarQw4MetalEngine*)c, mb, out_d, out_h);
}
static inline int scar_qw4_mtl_wrap_uscar_stats(const void* c, UScarStatsV2* st) {
    return scar_qw4_metal_uscar_get_stats((const ScarQw4MetalEngine*)c, st);
}
static inline size_t scar_qw4_mtl_wrap_snap_sz(const void* c) { return scar_qw4_metal_state_snapshot_bytes((const ScarQw4MetalEngine*)c); }
static inline int scar_qw4_mtl_wrap_save_m(const void* c, uint8_t* d, size_t cap, size_t* w) {
    return scar_qw4_metal_save_state_mem((const ScarQw4MetalEngine*)c, d, cap, w);
}
static inline int scar_qw4_mtl_wrap_load_m(void* c, const uint8_t* s, size_t len, int vc) {
    return scar_qw4_metal_load_state_mem((ScarQw4MetalEngine*)c, s, len, vc);
}
static inline int scar_qw4_mtl_wrap_save_f(const void* c, const char* p) { return scar_qw4_metal_save_state_file((const ScarQw4MetalEngine*)c, p); }
static inline int scar_qw4_mtl_wrap_load_f(void* c, const char* p, int vc) { return scar_qw4_metal_load_state_file((ScarQw4MetalEngine*)c, p, vc); }
static inline uint64_t scar_qw4_mtl_wrap_geom_hash(const void* c) { return scar_qw4_metal_state_geom_hash((const ScarQw4MetalEngine*)c); }
static inline uint64_t scar_qw4_mtl_wrap_uscar_fp(const void* c) { return scar_qw4_metal_uscar_fingerprint((const ScarQw4MetalEngine*)c); }
static inline int scar_qw4_mtl_wrap_calib(void* c, const uint32_t* ids, uint32_t n, float* gu, float* em) {
    return scar_qw4_metal_collect_calib_stats((ScarQw4MetalEngine*)c, ids, n, gu, em);
}

static inline int scar_qw4_backend_init_metal(ScarQw4MetalEngine* eng, ScarQw4BackendOps* out_ops) {
    if (eng == NULL || out_ops == NULL) return -1;
    memset(out_ops, 0, sizeof(*out_ops));
    out_ops->ctx                  = eng;
    out_ops->backend_name         = "metal";
    out_ops->reset_state          = scar_qw4_mtl_wrap_reset;
    out_ops->clear_recent_tokens  = scar_qw4_mtl_wrap_clear_rec;
    out_ops->bank_clear_mask      = scar_qw4_mtl_wrap_bank_clr;
    out_ops->bank_set_tag         = scar_qw4_mtl_wrap_bank_tag;
    out_ops->get_info             = scar_qw4_mtl_wrap_info;
    out_ops->state_bytes          = scar_qw4_mtl_wrap_sbytes;
    out_ops->get_bpe              = scar_qw4_mtl_wrap_bpe;
    out_ops->step_token_ex        = scar_qw4_mtl_wrap_step;
    out_ops->prefill_tokens       = scar_qw4_mtl_wrap_prefill;
    out_ops->spec_verify_tokens   = scar_qw4_mtl_wrap_spec_verify;
    out_ops->set_readout_params   = scar_qw4_mtl_wrap_readout;
    out_ops->gdpr_wipe_0x00       = scar_qw4_mtl_wrap_wipe;
    out_ops->uscar_remember_tokens= scar_qw4_mtl_wrap_remember;
    out_ops->uscar_drain_biorth   = scar_qw4_mtl_wrap_drain;
    out_ops->uscar_get_stats      = scar_qw4_mtl_wrap_uscar_stats;
    out_ops->state_snapshot_bytes = scar_qw4_mtl_wrap_snap_sz;
    out_ops->save_state_mem       = scar_qw4_mtl_wrap_save_m;
    out_ops->load_state_mem       = scar_qw4_mtl_wrap_load_m;
    out_ops->save_state_file      = scar_qw4_mtl_wrap_save_f;
    out_ops->load_state_file      = scar_qw4_mtl_wrap_load_f;
    out_ops->state_geom_hash      = scar_qw4_mtl_wrap_geom_hash;
    out_ops->uscar_fingerprint    = scar_qw4_mtl_wrap_uscar_fp;
    out_ops->collect_calib_stats  = scar_qw4_mtl_wrap_calib;
    return 0;
}

/* Header-only CUDA vtable wrappers so libscar_codec stays 100% free of CUDA runtime deps. */
static inline int scar_qw4_cuda_wrap_reset(void* c) { return scar_qw4_cuda_reset_state((ScarQw4CudaEngine*)c); }
static inline int scar_qw4_cuda_wrap_clear_rec(void* c) { return scar_qw4_cuda_clear_recent_tokens((ScarQw4CudaEngine*)c); }
static inline int scar_qw4_cuda_wrap_bank_clr(void* c, uint32_t m) { return scar_qw4_cuda_bank_clear_mask((ScarQw4CudaEngine*)c, m); }
static inline int scar_qw4_cuda_wrap_bank_tag(void* c, uint32_t b, uint32_t t, int s) {
    return scar_qw4_cuda_bank_set_tag((ScarQw4CudaEngine*)c, b, t, s);
}
static inline int scar_qw4_cuda_wrap_info(const void* c, ScarQw4ModelInfo* i) { return scar_qw4_cuda_get_info((const ScarQw4CudaEngine*)c, i); }
static inline uint64_t scar_qw4_cuda_wrap_sbytes(const void* c) { return scar_qw4_cuda_state_bytes((const ScarQw4CudaEngine*)c); }
static inline const ScarBpeView* scar_qw4_cuda_wrap_bpe(const void* c) { return scar_qw4_cuda_get_bpe((const ScarQw4CudaEngine*)c); }
static inline int scar_qw4_cuda_wrap_step(void* c, uint32_t t, uint32_t f, float* l, ScarQw4StepMetrics* m) {
    return scar_qw4_cuda_step_token_ex((ScarQw4CudaEngine*)c, t, f, l, m);
}
static inline int scar_qw4_cuda_wrap_prefill(void* c, const uint32_t* ids, uint32_t n, uint32_t f, float* l, ScarQw4StepMetrics* m) {
    return scar_qw4_cuda_prefill_tokens((ScarQw4CudaEngine*)c, ids, n, f, l, m);
}
static inline int scar_qw4_cuda_wrap_spec_verify(void* c, const uint32_t* ids, uint32_t n, uint32_t f, ScarQw4StepMetrics* m, uint32_t* out_acc) {
    return scar_qw4_cuda_spec_verify_tokens((ScarQw4CudaEngine*)c, ids, n, f, m, out_acc);
}
static inline int scar_qw4_cuda_wrap_readout(void* c, float it, float vk, float al) {
    return scar_qw4_cuda_set_readout_params((ScarQw4CudaEngine*)c, it, vk, al);
}
static inline int scar_qw4_cuda_wrap_wipe(void* c, uint64_t h) { return scar_qw4_cuda_gdpr_wipe_0x00((ScarQw4CudaEngine*)c, h); }
static inline int scar_qw4_cuda_wrap_remember(void* c, uint64_t h, const uint32_t* ids, uint32_t n,
                                              uint16_t r, float lam, float kap, uint32_t* out_n) {
    return scar_qw4_cuda_uscar_remember_tokens((ScarQw4CudaEngine*)c, h, ids, n, r, lam, kap, out_n);
}
static inline int scar_qw4_cuda_wrap_drain(void* c, uint32_t mb, uint32_t* out_d, uint64_t* out_h) {
    return scar_qw4_cuda_uscar_drain_biorth((ScarQw4CudaEngine*)c, mb, out_d, out_h);
}
static inline int scar_qw4_cuda_wrap_uscar_stats(const void* c, UScarStatsV2* st) {
    return scar_qw4_cuda_uscar_get_stats((const ScarQw4CudaEngine*)c, st);
}
static inline size_t scar_qw4_cuda_wrap_snap_sz(const void* c) { return scar_qw4_cuda_state_snapshot_bytes((const ScarQw4CudaEngine*)c); }
static inline int scar_qw4_cuda_wrap_save_m(const void* c, uint8_t* d, size_t cap, size_t* w) {
    return scar_qw4_cuda_save_state_mem((const ScarQw4CudaEngine*)c, d, cap, w);
}
static inline int scar_qw4_cuda_wrap_load_m(void* c, const uint8_t* s, size_t len, int vc) {
    return scar_qw4_cuda_load_state_mem((ScarQw4CudaEngine*)c, s, len, vc);
}
static inline int scar_qw4_cuda_wrap_save_f(const void* c, const char* p) { return scar_qw4_cuda_save_state_file((const ScarQw4CudaEngine*)c, p); }
static inline int scar_qw4_cuda_wrap_load_f(void* c, const char* p, int vc) { return scar_qw4_cuda_load_state_file((ScarQw4CudaEngine*)c, p, vc); }
static inline uint64_t scar_qw4_cuda_wrap_geom_hash(const void* c) { return scar_qw4_cuda_state_geom_hash((const ScarQw4CudaEngine*)c); }
static inline uint64_t scar_qw4_cuda_wrap_uscar_fp(const void* c) { return scar_qw4_cuda_uscar_fingerprint((const ScarQw4CudaEngine*)c); }
static inline int scar_qw4_cuda_wrap_calib(void* c, const uint32_t* ids, uint32_t n, float* gu, float* em) {
    return scar_qw4_cuda_collect_calib_stats((ScarQw4CudaEngine*)c, ids, n, gu, em);
}

static inline int scar_qw4_backend_init_cuda(ScarQw4CudaEngine* eng, ScarQw4BackendOps* out_ops) {
    if (eng == NULL || out_ops == NULL) return -1;
    memset(out_ops, 0, sizeof(*out_ops));
    out_ops->ctx                  = eng;
    out_ops->backend_name         = "cuda";
    out_ops->reset_state          = scar_qw4_cuda_wrap_reset;
    out_ops->clear_recent_tokens  = scar_qw4_cuda_wrap_clear_rec;
    out_ops->bank_clear_mask      = scar_qw4_cuda_wrap_bank_clr;
    out_ops->bank_set_tag         = scar_qw4_cuda_wrap_bank_tag;
    out_ops->get_info             = scar_qw4_cuda_wrap_info;
    out_ops->state_bytes          = scar_qw4_cuda_wrap_sbytes;
    out_ops->get_bpe              = scar_qw4_cuda_wrap_bpe;
    out_ops->step_token_ex        = scar_qw4_cuda_wrap_step;
    out_ops->prefill_tokens       = scar_qw4_cuda_wrap_prefill;
    out_ops->spec_verify_tokens   = scar_qw4_cuda_wrap_spec_verify;
    out_ops->set_readout_params   = scar_qw4_cuda_wrap_readout;
    out_ops->gdpr_wipe_0x00       = scar_qw4_cuda_wrap_wipe;
    out_ops->uscar_remember_tokens= scar_qw4_cuda_wrap_remember;
    out_ops->uscar_drain_biorth   = scar_qw4_cuda_wrap_drain;
    out_ops->uscar_get_stats      = scar_qw4_cuda_wrap_uscar_stats;
    out_ops->state_snapshot_bytes = scar_qw4_cuda_wrap_snap_sz;
    out_ops->save_state_mem       = scar_qw4_cuda_wrap_save_m;
    out_ops->load_state_mem       = scar_qw4_cuda_wrap_load_m;
    out_ops->save_state_file      = scar_qw4_cuda_wrap_save_f;
    out_ops->load_state_file      = scar_qw4_cuda_wrap_load_f;
    out_ops->state_geom_hash      = scar_qw4_cuda_wrap_geom_hash;
    out_ops->uscar_fingerprint    = scar_qw4_cuda_wrap_uscar_fp;
    out_ops->collect_calib_stats  = scar_qw4_cuda_wrap_calib;
    return 0;
}

/* ============================================================================
 * 2. Bounded In-RAM O(1) SCARQW4S Prefix Snapshot Cache (LRU)
 * ============================================================================ */

typedef struct ScarQw4PrefixCache ScarQw4PrefixCache;

typedef struct {
    uint32_t max_entries;
    uint32_t active_entries;
    uint64_t max_total_bytes;
    uint64_t cur_total_bytes;
    uint64_t hits;
    uint64_t misses;
    uint64_t evictions;
    uint64_t uscar_epoch;
    uint32_t disk_max_entries;
    uint32_t disk_active_entries;
    uint64_t disk_max_bytes;
    uint64_t disk_cur_bytes;
    uint64_t disk_hits;
    uint64_t disk_evictions;
} ScarQw4PrefixCacheStats;

typedef struct {
    uint32_t prompt_tokens;
    uint32_t cached_prefix_tokens;
    double   restore_ms;
    double   prefill_ms;
    ScarQw4StepMetrics last_metrics;
    uint64_t total_uscar_hits;
} ScarQw4PrefillResult;

ScarQw4PrefixCache* scar_qw4_prefix_cache_create(uint32_t max_entries, uint64_t max_total_bytes);
void scar_qw4_prefix_cache_destroy(ScarQw4PrefixCache* cache);
/* Configures intermediate disk-only stride checkpoint interval inside scar_qw4_cached_prefill_routed().
 * Accepts 0 (disabled, default on create) or [SCAR_QW4_MIN_PREFIX_STRIDE, SCAR_QW4_PREFIX_CACHE_MAX_TOKENS]. */
int  scar_qw4_prefix_cache_set_stride(ScarQw4PrefixCache* cache, uint32_t stride_tokens);
/* Wave 1B-A DRY: Stateless path-syntax predicate for --state-dir (rejects NULL, empty, root "/", >= 4000 trimmed
 * bytes, > 255-byte segments, and any '.' or '..' segment; optionally outputs trailing-slash-trimmed byte length). */
static inline int scar_qw4_state_dir_syntax_valid(
    const char* dir_path,
    size_t* out_trimmed_len_opt
) {
    if (out_trimmed_len_opt != NULL) *out_trimmed_len_opt = 0u;
    if (dir_path == NULL || dir_path[0] == '\0') return 0;
    size_t dlen = strlen(dir_path);
    while (dlen > 1u && dir_path[dlen - 1u] == '/') dlen--;
    if (dlen >= 4000u || (dlen == 1u && dir_path[0] == '/')) return 0;
    size_t pi = 0u;
    while (pi < dlen) {
        while (pi < dlen && dir_path[pi] == '/') pi++;
        if (pi >= dlen) break;
        size_t ps = pi;
        while (pi < dlen && dir_path[pi] != '/') pi++;
        size_t clen = pi - ps;
        if (clen > 255u ||
            (clen == 1u && dir_path[ps] == '.') ||
            (clen == 2u && dir_path[ps] == '.' && dir_path[ps + 1u] == '.')) {
            return 0;
        }
    }
    if (out_trimmed_len_opt != NULL) *out_trimmed_len_opt = dlen;
    return 1;
}

/* Wave 1B-A DRY: Single-source Law-10 state-directory verifier/creator with optional pinned-FD (st_dev, st_ino)
 * continuity check (rejects '.'/'..' segments & symlinked ancestors via component-wise O_DIRECTORY|O_NOFOLLOW walk ->
 * mkdirat(0700) on ENOENT -> fstat dev/ino match, plus fstat match against pinned_dir_fd_opt when >= 0).
 * When out_dir_fd_opt != NULL, transfers open directory fd ownership to caller; otherwise closes fd before returning 0. */
int  scar_qw4_ensure_secure_state_dir_pinned(
    const char* dir_path,
    int pinned_dir_fd_opt,
    int* out_dir_fd_opt
);

int  scar_qw4_ensure_secure_state_dir(const char* dir_path, int* out_dir_fd_opt);

/* Wave 1B-A DRY: Deterministic domain-separated GDPR user-id -> non-zero .uscar v2 cartridge_hash.
 * Guaranteed non-zero and strictly disjoint from reserved auto-RRR range [SCAR_QW4_RRR_DRAIN_HASH_BASE..+63].
 * Note: .uscar v2 is a shared associative store (single active cartridge per cartridge_hash); this hash provides
 * deterministic attribution & surgical <1 ms GDPR 0x00 erasure, NOT pre-wipe multi-tenant read isolation.
 * Returns 0ULL on invalid input (NULL, len == 0, len > SCAR_QW4_USER_ID_MAX_BYTES, embedded NUL, or invalid UTF-8). */
uint64_t scar_qw4_user_id_to_cartridge_hash(const char* user_id, size_t user_len);

int  scar_qw4_prefix_cache_attach_disk_dir_pinned(
    ScarQw4PrefixCache* cache,
    const char* dir_path,
    int pinned_dir_fd_opt,
    uint32_t max_disk_entries,
    uint64_t max_disk_bytes,
    uint64_t expected_model_geom_hash,
    uint64_t expected_uscar_fingerprint,
    size_t expected_snap_len
);

int  scar_qw4_prefix_cache_attach_disk_dir(
    ScarQw4PrefixCache* cache,
    const char* dir_path,
    uint32_t max_disk_entries,
    uint64_t max_disk_bytes,
    uint64_t expected_model_geom_hash,
    uint64_t expected_uscar_fingerprint,
    size_t expected_snap_len
);
/* Zeroizes & frees RAM snapshots + unlinks all persisted .qw4pfx & orphan .qw4tmp files in attached disk dir.
 * Optionally bumps uscar_epoch and atomically updates expected_model_geom_hash & expected_uscar_fingerprint (post GDPR 0x00 wipe).
 * Returns 0 on full erasure, -1 if any disk unlink failed or update_identity passed 0 geom_hash with disk attached. */
int  scar_qw4_prefix_cache_purge(
    ScarQw4PrefixCache* cache,
    int bump_epoch,
    int update_identity,
    uint64_t new_model_geom_hash,
    uint64_t new_uscar_fp
);
int  scar_qw4_prefix_cache_get_stats(const ScarQw4PrefixCache* cache, ScarQw4PrefixCacheStats* out_stats);

/* Wave 2D-1/2D-2: Injection-proof structural prompt spans emitted directly from ScarQw4ChatRequest.messages[]. */
#define SCAR_QW4_SPAN_ROLE_TOOL     1u
#define SCAR_QW4_SPAN_ROLE_ARTIFACT 2u
#define SCAR_QW4_SPAN_ROLE_DIAG     3u
#define SCAR_QW4_SPAN_ROLE_GOAL     4u

#define SCAR_QW4_SPAN_OPT_SPECIALIZE 0x01u /* Classify role=="tool" into ARTIFACT (with tag) / DIAG / TOOL */
#define SCAR_QW4_SPAN_OPT_GOAL       0x02u /* Emit GOAL span for user[0] content strictly post-sys_root */

typedef struct {
    size_t   byte_lo;
    size_t   byte_hi;
    uint8_t  span_role;
    uint8_t  pad0[3];
    uint32_t tag; /* Non-zero FNV1a-32 artifact path tag when ARTIFACT with path, else 0 */
} ScarQw4PromptSpan;

/* Inserts or refreshes a verified SCARQW4S v1/v2 snapshot for exact (tokens, route_ids_opt, route_tags_opt) key.
 *   v1 (K==1): route_ids_opt == NULL && route_tags_opt == NULL
 *   v2 (K>=2, !SUPERSEDE): route_ids_opt != NULL && route_tags_opt == NULL
 *   v3 (K>=2, SUPERSEDE):  route_ids_opt != NULL && route_tags_opt != NULL */
int  scar_qw4_prefix_cache_put_routed(
    ScarQw4PrefixCache* cache,
    const uint32_t* tokens,
    const uint8_t* route_ids_opt,
    const uint32_t* route_tags_opt,
    uint32_t n_tokens,
    const uint8_t* snap_buf,
    size_t snap_len
);

/* Legacy K=1 wrapper delegating to scar_qw4_prefix_cache_put_routed(..., NULL, NULL, ...). */
int  scar_qw4_prefix_cache_put(
    ScarQw4PrefixCache* cache,
    const uint32_t* tokens,
    uint32_t n_tokens,
    const uint8_t* snap_buf,
    size_t snap_len
);

/* Finds longest strict prefix (m < query_len) with exact memcmp equality on tokens, route_ids_opt, and route_tags_opt.
 * Returns matched prefix length m (0 on miss) and borrows internal read-only snapshot pointer until next mutation. */
uint32_t scar_qw4_prefix_cache_find_longest_routed(
    ScarQw4PrefixCache* cache,
    const uint32_t* query_tokens,
    const uint8_t* query_route_ids_opt,
    const uint32_t* query_route_tags_opt,
    uint32_t query_len,
    const uint8_t** out_snap_ptr,
    size_t* out_snap_len
);

/* Legacy K=1 wrapper delegating to scar_qw4_prefix_cache_find_longest_routed(..., NULL, NULL, ...). */
uint32_t scar_qw4_prefix_cache_find_longest(
    ScarQw4PrefixCache* cache,
    const uint32_t* query_tokens,
    uint32_t query_len,
    const uint8_t** out_snap_ptr,
    size_t* out_snap_len
);

/* Wave L2 (L-A): Optional chunked mid-prefill hook invoked every hook_stride tokens (and at pre_end when
 * pre_end >= hook_stride) BEFORE PrefixCache snapshot capture (e.g., Biorth -> .uscar v2 RRR drain). */
typedef int (*ScarQw4PrefillStrideHookFn)(
    const ScarQw4BackendOps* ops,
    uint32_t tokens_prefilled,
    void* user_ctx
);

/* Wave 1B-B: Prefill variant returning raw pre-penalty, pre-temperature logits[vocab_size] from the final
 * prompt token (required to constrain generation Token #0 under Tsallis-1.5 Grammar PDA; 0 overhead when NULL). */
int scar_qw4_cached_prefill_routed_logits_ex(
    const ScarQw4BackendOps* ops,
    ScarQw4PrefixCache* cache_opt,
    const uint32_t* tokens,
    const uint8_t* route_ids_opt,
    const uint32_t* route_tags_opt,
    uint32_t n_tokens,
    uint32_t sys_prefix_len_opt,
    uint32_t save_prefix_len_opt,
    uint32_t hook_stride_opt,
    ScarQw4PrefillStrideHookFn hook_fn_opt,
    void* hook_ctx_opt,
    float* out_last_logits_opt,
    ScarQw4PrefillResult* out_res
);

int scar_qw4_cached_prefill_routed_ex(
    const ScarQw4BackendOps* ops,
    ScarQw4PrefixCache* cache_opt,
    const uint32_t* tokens,
    const uint8_t* route_ids_opt,
    const uint32_t* route_tags_opt,
    uint32_t n_tokens,
    uint32_t sys_prefix_len_opt,
    uint32_t save_prefix_len_opt,
    uint32_t hook_stride_opt,
    ScarQw4PrefillStrideHookFn hook_fn_opt,
    void* hook_ctx_opt,
    ScarQw4PrefillResult* out_res
);

/* Wave 2D-1/2D-2: Single-source cached prefill pipeline with optional per-token ScarRingBank routing & artifact tags.
 * Delegates to scar_qw4_cached_prefill_routed_ex(..., 0u, NULL, NULL, out_res). */
int scar_qw4_cached_prefill_routed(
    const ScarQw4BackendOps* ops,
    ScarQw4PrefixCache* cache_opt,
    const uint32_t* tokens,
    const uint8_t* route_ids_opt,
    const uint32_t* route_tags_opt,
    uint32_t n_tokens,
    uint32_t sys_prefix_len_opt,
    uint32_t save_prefix_len_opt,
    ScarQw4PrefillResult* out_res
);

/* Wave B3 wrapper delegating to scar_qw4_cached_prefill_routed(..., NULL, ...). */
int scar_qw4_cached_prefill_ex(
    const ScarQw4BackendOps* ops,
    ScarQw4PrefixCache* cache_opt,
    const uint32_t* tokens,
    uint32_t n_tokens,
    uint32_t sys_prefix_len_opt,
    uint32_t save_prefix_len_opt,
    ScarQw4PrefillResult* out_res
);

/* Single-source cached prefill pipeline (delegates to scar_qw4_cached_prefill_ex with save_prefix_len_opt=0). */
int scar_qw4_cached_prefill(
    const ScarQw4BackendOps* ops,
    ScarQw4PrefixCache* cache_opt,
    const uint32_t* tokens,
    uint32_t n_tokens,
    uint32_t sys_prefix_len_opt,
    ScarQw4PrefillResult* out_res
);

/* Wave B3: O(n) exact prefix token-length resolver for a byte boundary in a formatted prompt.
 * Walks ptoks via scar_bpe_token_bytes; takes O(k) fast-path ONLY when byte_acc == boundary_bytes,
 * every prefix token matches prompt bytes, 0 < k < n_toks, AND ptoks[k] is an atomic special-token barrier
 * (<|im_start|> / <|im_end|>). Otherwise falls back to exact scar_bpe_encode_bytes + memcmp (returns 0 on mismatch). */
uint32_t scar_qw4_resolve_prefix_token_len(
    const ScarBpeView* bpe,
    const char* prompt,
    size_t prompt_len,
    const uint32_t* ptoks,
    uint32_t n_toks,
    size_t boundary_bytes
);

/* Single-source stop-token predicate (ALWAYS check metrics.is_vacuum != 0u BEFORE calling!).
 * Matches eos_id, <|im_end|>, and <|endoftext|> if present in BPE. */
int scar_qw4_is_stop_token(const ScarBpeView* bpe, uint32_t token_id);

/* ============================================================================
 * 3. Qwen4 ChatML Formatter, Structured Output Parser & Wire JSON Adapter
 * ============================================================================ */

typedef struct {
    char* role;           /* "system", "user", "assistant", "tool" */
    char* content;        /* UTF-8 text (may be empty) */
    char* tool_calls_raw; /* Optional raw JSON array of assistant tool_calls */
    char* tool_call_id;   /* Optional OpenAI tool_call_id for structural tool correlation */
    char* name;           /* Optional OpenAI tool name fallback */
} ScarQw4ChatMessage;

typedef enum {
    SCAR_QW4_TOOL_CHOICE_AUTO     = 0,
    SCAR_QW4_TOOL_CHOICE_NONE     = 1,
    SCAR_QW4_TOOL_CHOICE_REQUIRED = 2,
    SCAR_QW4_TOOL_CHOICE_NAMED    = 3
} ScarQw4ToolChoiceMode;

typedef enum {
    SCAR_QW4_RESP_FMT_TEXT        = 0,
    SCAR_QW4_RESP_FMT_JSON_OBJECT = 1,
    SCAR_QW4_RESP_FMT_JSON_SCHEMA = 2
} ScarQw4ResponseFormatMode;

typedef struct {
    ScarQw4ChatMessage*       messages;
    uint32_t                  num_messages;
    char*                     tools_raw_json;   /* Optional raw JSON array from request "tools" */
    ScarQw4ToolChoiceMode     tool_choice_mode;
    char*                     tool_choice_name; /* Non-NULL iff tool_choice_mode == SCAR_QW4_TOOL_CHOICE_NAMED */
    ScarQw4ResponseFormatMode response_format_mode;
    char*                     response_format_schema_json; /* Non-NULL iff response_format_mode == JSON_SCHEMA */
    int                       response_format_strict;      /* 1 iff json_schema.strict == true */
    char*                     stop_strings[SCAR_QW4_AGENT_MAX_STOP_STRINGS];
    uint32_t                  num_stop_strings;
    uint32_t                  max_tokens;
    int                       stream;
    int                       stream_include_usage;
    int                       enable_thinking;
    int                       has_temperature;
    float                     temperature;
    int                       has_vacuum_kappa;
    float                     vacuum_kappa;
    int                       has_anti_loop;
    float                     anti_loop_pen;
    /* Note: OpenAI "user" on /v1/chat/completions is validated in-place (<= 256 B, NUL-free, zero heap retention);
     * GDPR .uscar v2 user attribution/wipe applies via /v1/scar/uscar/{remember,wipe}. */
} ScarQw4ChatRequest;

typedef struct {
    char* id;
    char* name;
    char* arguments_json; /* Validated JSON object string (never NULL when parsed) */
} ScarQw4ToolCall;

typedef struct {
    char*            reasoning_content;     /* Extracted <think>...</think> (NULL if absent) */
    size_t           reasoning_content_len; /* Exact byte length of reasoning_content (NUL-safe) */
    char*            content;               /* Visible assistant response (empty string if tool-only) */
    size_t           content_len;           /* Exact byte length of content (NUL-safe) */
    ScarQw4ToolCall* tool_calls;
    uint32_t         num_tool_calls;
} ScarQw4ParsedOutput;

void scar_qw4_chat_request_free(ScarQw4ChatRequest* req);
void scar_qw4_parsed_output_free(ScarQw4ParsedOutput* out);

/* Wave 1A: Max single-turn canonical reconciliation tokens in Regime B post-turn PrefixCache capture. */
#define SCAR_QW4_POST_TURN_RECONCILE_MAX_TOKENS 2560u

/* Wave 1A: Exact 0.0-ULP post-turn PrefixCache capture matching Turn k+1 ChatML wire history verbatim.
 *   - Regime A (Live-State Fast Path): if canonical turn tokens share the entire stepped prefix, steps only the
 *     exact canonical suffix (typically "<|im_end|>\n") without resetting state.
 *   - Regime B (Bounded 1-Turn Reconcile): when qw4_trim_span, non-canonical BPE merges, tool_calls, stop strings,
 *     or enable_thinking=true diverge from the raw live stream, restores the longest cached prefix >= turn_prefix_toks
 *     (without polluting /health hit/miss counters), batch-prefills the canonical turn (<= 2048 tok), and captures.
 * Returns 1 if cached, 0 if skipped (ineligible/empty/over cap), -1 on engine error (state reset for poison safety). */
/* Wave 2D-1 / Wave U1: Routed post-turn PrefixCache capture (exact 0.0-ULP across K>=2 ScarRingBank + 30x DeltaNet).
 * When live_think_touched != 0 (ephemeral ThinkRing was written during live decode), Regime A is strictly
 * bypassed and Regime B reconciles canonical turn tokens into Bank 0 (CtxRing) from turn_prefix_toks.
 * Optional pre_capture_hook_opt runs right BEFORE qw4_cache_capture_snapshot (both Regime A & Regime B) so
 * auto-RRR drains execute before snapshot capture without wiping turn_prefix_toks prior to Regime B restore. */
int scar_qw4_cache_capture_post_turn_routed(
    const ScarQw4BackendOps* ops,
    ScarQw4PrefixCache* cache,
    const ScarBpeView* bpe,
    const uint32_t* prompt_toks,
    const uint8_t* prompt_route_ids_opt,
    const uint32_t* prompt_route_tags_opt,
    uint32_t n_prompt,
    uint32_t turn_prefix_toks,
    const uint32_t* gen_toks,
    uint32_t n_gen,
    uint32_t stepped_gen,
    int live_think_touched,
    int enable_thinking,
    const char* wire_content_opt,
    size_t wire_content_len,
    const ScarQw4ToolCall* tool_calls_opt,
    uint32_t num_tool_calls,
    ScarQw4PrefillStrideHookFn pre_capture_hook_opt,
    void* hook_ctx_opt
);

/* Wave 1A wrapper delegating to scar_qw4_cache_capture_post_turn_routed(..., NULL, ..., 0, ...). */
int scar_qw4_cache_capture_post_turn_ex(
    const ScarQw4BackendOps* ops,
    ScarQw4PrefixCache* cache,
    const ScarBpeView* bpe,
    const uint32_t* prompt_toks,
    uint32_t n_prompt,
    uint32_t turn_prefix_toks,
    const uint32_t* gen_toks,
    uint32_t n_gen,
    uint32_t stepped_gen,
    int enable_thinking,
    const char* wire_content_opt,
    size_t wire_content_len,
    const ScarQw4ToolCall* tool_calls_opt,
    uint32_t num_tool_calls
);

/* Parses an OpenAI-compatible POST /v1/chat/completions JSON body using ScarJsonCursor.
 * Rejects unsupported Transformer options (n != 1, logprobs: true, negative/NaN temperature, empty messages).
 * Returns 0 on success, -1 on malformed/unsupported request. */
int scar_qw4_parse_chat_request_json(
    const uint8_t* body,
    size_t body_len,
    uint32_t default_max_tokens,
    ScarQw4ChatRequest* out_req,
    char* err_msg_opt,
    size_t err_cap
);

typedef enum {
    SCAR_QW4_WIPE_TARGET_HASH     = 0,
    SCAR_QW4_WIPE_TARGET_AUTO_RRR = 1
} ScarQw4WipeTargetKind;

typedef struct {
    ScarQw4WipeTargetKind kind;
    uint64_t              cartridge_hash; /* Non-zero when kind == SCAR_QW4_WIPE_TARGET_HASH, else 0ULL */
} ScarQw4UscarWipeRequest;

/* Wave 1B-A: Strictly parses POST /v1/scar/uscar/wipe JSON body accepting strictly XOR:
 *   {"cartridge_hash": "0x..." | u64 (> 0)}
 *   {"user": "<1..256B NUL-free UTF-8>"}        (mapped via scar_qw4_user_id_to_cartridge_hash)
 *   {"scope": "auto_rrr"}                       (sweeps reserved auto-RRR range [BASE..+63])
 * Rejects unknown/duplicate/combined keys, 0, floats/exponents, overflow, and trailing bytes fail-closed. */
int scar_qw4_parse_uscar_wipe_request_json_ex(
    const uint8_t* body,
    size_t body_len,
    ScarQw4UscarWipeRequest* out_req,
    char* err_msg_opt,
    size_t err_cap
);

/* Legacy single-hash wrapper accepting {"cartridge_hash": ...} or {"user": ...} (rejects scope:"auto_rrr"). */
int scar_qw4_parse_uscar_wipe_request_json(
    const uint8_t* body,
    size_t body_len,
    uint64_t* out_cartridge_hash,
    char* err_msg_opt,
    size_t err_cap
);

/* Wave D1 / Wave 1B-A: Strictly parses POST /v1/scar/uscar/remember JSON body:
 * strictly XOR ("cartridge_hash":"0x..."|u64 | "user":"<1..256B>"), plus "text":"...", "rank"?:1..16,
 * "kappa"?:-0.5..0.99, "ridge_lambda"?:1e-5..10.0. Rejects 0ULL and reserved auto-RRR drain hash range. */
typedef struct {
    uint64_t cartridge_hash;
    char*    text;
    size_t   text_len;
    uint16_t rank;
    float    kappa;
    float    ridge_lambda;
} ScarQw4UscarRememberRequest;

void scar_qw4_uscar_remember_request_free(ScarQw4UscarRememberRequest* req);

int scar_qw4_parse_uscar_remember_request_json(
    const uint8_t* body,
    size_t body_len,
    ScarQw4UscarRememberRequest* out_req,
    char* err_msg_opt,
    size_t err_cap
);

/* Wave 2D-2: Full-control Qwen4 ChatML formatter emitting injection-proof structural byte spans
 * controlled by span_flags (SCAR_QW4_SPAN_OPT_SPECIALIZE | SCAR_QW4_SPAN_OPT_GOAL).
 * Caller free()s *out_prompt and (if requested) *out_spans_opt. */
int scar_qw4_format_chat_prompt_spans_ex(
    const ScarQw4ChatRequest* req,
    uint32_t span_flags,
    char** out_prompt,
    size_t* out_prompt_len,
    size_t* out_sys_prefix_bytes_opt,
    size_t* out_turn_prefix_bytes_opt,
    ScarQw4PromptSpan** out_spans_opt,
    uint32_t* out_num_spans_opt
);

/* Maps structural byte spans -> per-token ScarRingBank IDs (& optional ArtifactRing tags) in O(n_toks).
 * Stamps CLEAR_BEFORE on first overlapping token of each DIAG span and SUPERSEDE_BEFORE on first
 * overlapping token of each tagged ARTIFACT span; caps GOAL tokens at roles->goal_cap. */
int scar_qw4_map_spans_to_token_routes(
    const ScarBpeView* bpe,
    const char* prompt,
    size_t prompt_len,
    const uint32_t* ptoks,
    uint32_t n_toks,
    const ScarQw4PromptSpan* spans,
    uint32_t num_spans,
    const ScarQw4RingBankRoles* roles,
    uint8_t* out_route_ids,
    uint32_t* out_route_tags_opt
);

/* Wave B3 wrapper delegating to scar_qw4_format_chat_prompt_spans_ex(..., 0u, ..., NULL, NULL). */
int scar_qw4_format_chat_prompt_ex(
    const ScarQw4ChatRequest* req,
    char** out_prompt,
    size_t* out_prompt_len,
    size_t* out_sys_prefix_bytes_opt,
    size_t* out_turn_prefix_bytes_opt
);

/* Formats a ScarQw4ChatRequest into canonical Qwen4 ChatML UTF-8 prompt bytes (delegates to _ex). */
int scar_qw4_format_chat_prompt(
    const ScarQw4ChatRequest* req,
    char** out_prompt,
    size_t* out_prompt_len,
    size_t* out_sys_prefix_bytes_opt
);

/* Full-control parser: extracts reasoning_content (<think>), structured tool_calls (<tool_call>,
 * supporting both Hermes JSON and Qwen4 native XML <function=...><parameter=...>...</parameter></function>),
 * and visible content. When tools_raw_json_opt != NULL, XML parameters declared as "type":"string" stay strings;
 * callers with tool_choice == "none" pass allow_tool_calls == 0 to disable <tool_call> extraction. */
int scar_qw4_parse_assistant_output_opts(
    const char* raw_text,
    size_t raw_len,
    const char* tools_raw_json_opt,
    int allow_tool_calls,
    ScarQw4ParsedOutput* out_parsed
);

/* Convenience wrapper calling scar_qw4_parse_assistant_output_opts(..., NULL, 1, out_parsed). */
int scar_qw4_parse_assistant_output(
    const char* raw_text,
    size_t raw_len,
    ScarQw4ParsedOutput* out_parsed
);

/* Incremental UTF-8 + <think>/<tool_call> tag-split streamer for token-by-token SSE delivery.
 * Never emits broken partial UTF-8 bytes or split delimiter tags across SSE chunks. */
typedef enum {
    SCAR_QW4_STREAM_CONTENT   = 0,
    SCAR_QW4_STREAM_REASONING = 1
} ScarQw4StreamChannel;

typedef int (*ScarQw4StreamEmitFn)(
    ScarQw4StreamChannel channel,
    const char* utf8_chunk,
    size_t chunk_len,
    void* user_ctx
);

typedef struct {
    int     in_think;
    int     in_tool_call;
    int     ignore_tool_calls;
    uint8_t utf8_hold[4];
    size_t  utf8_hold_len;
    char    tag_hold[32];
    size_t  tag_hold_len;
    uint8_t pending_ws[64];
    uint8_t pending_ws_len;
    uint8_t saw_content;
} ScarQw4StreamDecoder;

void scar_qw4_stream_decoder_init(ScarQw4StreamDecoder* dec, int starts_in_think);
void scar_qw4_stream_decoder_init_ex(ScarQw4StreamDecoder* dec, int starts_in_think, int ignore_tool_calls);
int  scar_qw4_stream_decoder_feed(
    ScarQw4StreamDecoder* dec,
    const uint8_t* raw_bytes,
    size_t raw_len,
    ScarQw4StreamEmitFn emit_fn,
    void* user_ctx
);
int  scar_qw4_stream_decoder_finish(
    ScarQw4StreamDecoder* dec,
    ScarQw4StreamEmitFn emit_fn,
    void* user_ctx
);

/* Wave 2D-1 DRY: Zero-lag one-shot 2-phase ThinkRing live-decode router shared by scar-qw4-serve & scar-qw4-infer.
 *   Phase 1: <think> ... </think> -> routes to roles.think_bank (EPHEMERAL), sets live_think_touched = 1.
 *   Phase 2: post-</think> (or direct visible prose without leading <think>) -> locks think_closed = 1 permanently
 *            for the rest of the turn so quoted "<think>" in markdown/code/tool_calls never re-opens Phase 1.
 *   Handles multi-tag single tokens ("<think></think>", "</think><think>", "<think>x</think>Hi") cleanly by
 *   byte-stepping whenever a multi-byte token contains '<' or an active partial tag is held.
 *   On the exact closing </think> token, clears recent_tokens BEFORE and AFTER step_token_ex. */
typedef struct {
    ScarQw4StreamDecoder sdec;
    uint8_t  ctx_bank;
    uint8_t  think_bank;
    uint8_t  think_closed;
    uint8_t  live_think_touched;
    uint8_t  enable_think_cycle_brake;
    uint8_t  think_brake_fired;
    uint8_t  think_rlen;
    uint8_t  think_rpos;
    uint8_t  last_was_clause_end;
    uint32_t think_budget; /* Stage 2D-3 / Wave 2L-2: 0 = unlimited; > 0 = hard max <think> tokens (with pre-budget clause-boundary soft close when >= 64) */
    uint32_t think_toks;
    uint32_t think_recent[SCAR_QW4_RECENT_RING_CAP];
} ScarQw4LiveThinkRouter;

static inline int scar_qw4_think_route_probe_cb(
    ScarQw4StreamChannel channel,
    const char* utf8_chunk,
    size_t chunk_len,
    void* user_ctx
) {
    (void)utf8_chunk;
    if (channel == SCAR_QW4_STREAM_CONTENT && chunk_len > 0u && user_ctx != NULL) {
        *((uint8_t*)user_ctx) = 1u;
    }
    return 0;
}

static inline void scar_qw4_live_think_router_init(
    ScarQw4LiveThinkRouter* rt,
    const ScarQw4RingBankRoles* roles,
    int enable_thinking
) {
    if (rt == NULL) return;
    memset(rt, 0, sizeof(*rt));
    rt->ctx_bank   = (roles != NULL) ? roles->ctx_bank : 0u;
    rt->think_bank = (roles != NULL) ? roles->think_bank : (uint8_t)SCAR_QW4_BANK_NONE;
    if (enable_thinking != 0 && rt->think_bank != (uint8_t)SCAR_QW4_BANK_NONE) {
        /* ignore_tool_calls = 1 so direct <tool_call> counts as visible prose and locks Phase 2 one-shot */
        scar_qw4_stream_decoder_init_ex(&rt->sdec, 0, 1);
        rt->think_closed = 0u;
    } else {
        rt->think_closed = 1u;
    }
}

/* Wave U1 DRY: Effective <think> token budget guaranteeing at least 25% visible output reserve whenever
 * configured_budget > 0 (overflow-safe uint64 arithmetic; never collapses a positive budget to 0=unlimited). */
static inline uint32_t scar_qw4_effective_think_budget(
    uint32_t configured_budget,
    uint32_t max_tokens
) {
    if (configured_budget == 0u || max_tokens == 0u) return 0u;
    uint32_t cap = (uint32_t)(((uint64_t)max_tokens * 3ULL) / 4ULL);
    if (cap == 0u) cap = 1u;
    return (configured_budget < cap) ? configured_budget : cap;
}

/* Wave U1 DRY: Byte floor for visible non-think stop-string scanning.
 * When enable_thinking != 0:
 *   - While raw is a prefix of [ASCII ws]* "<think>" or inside an unclosed "<think>...", returns raw_len (defers stop);
 *   - Once "</think>" closes, returns the offset past the first "</think>" + immediate ASCII whitespace (monotonic);
 *   - When raw rules out leading "<think>" (or enable_thinking == 0), returns 0u (callers re-scan from 0 on drop). */
size_t scar_qw4_visible_stop_scan_floor(
    const char* raw,
    size_t raw_len,
    int enable_thinking
);

/* Stage 2D-3: Enables <think> budget & circular-loop brake on ALL profiles (including single where think_bank == NONE). */
static inline void scar_qw4_live_think_router_configure_brake(
    ScarQw4LiveThinkRouter* rt,
    uint32_t think_budget,
    int enable_cycle_brake,
    int enable_thinking
) {
    if (rt == NULL) return;
    rt->think_budget             = think_budget;
    rt->enable_think_cycle_brake = (enable_cycle_brake != 0) ? 1u : 0u;
    if (enable_thinking != 0 && rt->think_closed != 0u &&
        (think_budget > 0u || enable_cycle_brake != 0)) {
        scar_qw4_stream_decoder_init_ex(&rt->sdec, 0, 1);
        rt->think_closed = 0u;
    }
}

#define SCAR_QW4_THINK_OPEN_TAG         "<think>"
#define SCAR_QW4_THINK_OPEN_TAG_LEN     7u
#define SCAR_QW4_THINK_CLOSE_TAG        "</think>"
#define SCAR_QW4_THINK_CLOSE_TAG_LEN    8u
#define SCAR_QW4_THINK_CLOSE_MAX_TOKS   16u
#define SCAR_QW4_THINK_GRACE_MIN_BUDGET 64u
#define SCAR_QW4_THINK_GRACE_MAX_TOKS   48u
typedef char scar_assert_qw4_think_open_len[(sizeof(SCAR_QW4_THINK_OPEN_TAG) - 1u == SCAR_QW4_THINK_OPEN_TAG_LEN) ? 1 : -1];
typedef char scar_assert_qw4_think_close_len[(sizeof(SCAR_QW4_THINK_CLOSE_TAG) - 1u == SCAR_QW4_THINK_CLOSE_TAG_LEN) ? 1 : -1];

/* Wave 2L-2 DRY: Clause-boundary detector for pre-budget soft <think> closing (handles '\n', '.', '?', '!' followed
 * by end-of-token, whitespace, or closing quote/bracket so decimals like "3.14" or identifiers "a.b" never misfire). */
static inline uint8_t scar_qw4_tok_ends_clause(const uint8_t* tok_bytes, size_t tok_len) {
    if (tok_bytes == NULL || tok_len == 0u) return 0u;
    for (size_t i = 0u; i < tok_len; ++i) {
        uint8_t c = tok_bytes[i];
        if (c == (uint8_t)'\n') return 1u;
        if (c == (uint8_t)'.' || c == (uint8_t)'?' || c == (uint8_t)'!') {
            if (i + 1u == tok_len) return 1u;
            uint8_t nx = tok_bytes[i + 1u];
            if (nx == (uint8_t)' '  || nx == (uint8_t)'\t' || nx == (uint8_t)'\r' || nx == (uint8_t)'\n' ||
                nx == (uint8_t)'"'  || nx == (uint8_t)'\'' || nx == (uint8_t)')'  || nx == (uint8_t)']'  ||
                nx == (uint8_t)'}'  || nx == (uint8_t)'*') {
                return 1u;
            }
        }
    }
    return 0u;
}

static inline uint8_t scar_qw4_live_think_router_advance(
    ScarQw4LiveThinkRouter* rt,
    const uint8_t* tok_bytes,
    size_t tok_len,
    int* out_clear_recent_around_step
) {
    if (out_clear_recent_around_step != NULL) *out_clear_recent_around_step = 0;
    if (rt == NULL || rt->think_closed) {
        if (rt != NULL) rt->last_was_clause_end = 0u;
        return (rt != NULL) ? rt->ctx_bank : 0u;
    }
    rt->last_was_clause_end = scar_qw4_tok_ends_clause(tok_bytes, tok_len);
    const int has_think_bank = (rt->think_bank != (uint8_t)SCAR_QW4_BANK_NONE) ? 1 : 0;
    int route_think = (rt->sdec.in_think != 0) ? 1 : 0;

    if (tok_bytes != NULL && tok_len > 0u) {
        const size_t step = (tok_len > 1u &&
                             (rt->sdec.tag_hold_len > 0u || memchr(tok_bytes, '<', tok_len) != NULL))
                                ? 1u : tok_len;
        for (size_t i = 0u; i < tok_len; i += step) {
            int prev_in_think = rt->sdec.in_think;
            uint8_t emitted_prose = 0u;
            (void)scar_qw4_stream_decoder_feed(
                &rt->sdec, tok_bytes + i, step, scar_qw4_think_route_probe_cb, &emitted_prose);
            if (emitted_prose != 0u && !prev_in_think) {
                rt->think_closed = 1u;
                rt->last_was_clause_end = 0u;
                return rt->ctx_bank;
            }
            if (prev_in_think && rt->sdec.in_think == 0) {
                rt->think_closed = 1u;
                rt->last_was_clause_end = 0u;
                if (out_clear_recent_around_step != NULL) *out_clear_recent_around_step = 1;
                route_think = 1;
                break;
            }
        }
        if (!rt->think_closed) {
            route_think = (rt->sdec.in_think != 0) ? 1 : 0;
        }
    }
    if (route_think && has_think_bank) {
        rt->live_think_touched = 1u;
        return rt->think_bank;
    }
    return rt->ctx_bank;
}

static inline int scar_qw4_live_think_router_step_token_ex(
    ScarQw4LiveThinkRouter* rt,
    const ScarQw4BackendOps* ops,
    uint32_t token_id,
    const uint8_t* tok_bytes,
    size_t tok_len,
    float* out_logits_opt,
    int* out_cleared_recent_opt,
    ScarQw4StepMetrics* out_metrics
) {
    if (out_cleared_recent_opt != NULL) *out_cleared_recent_opt = 0;
    if (ops == NULL || ops->ctx == NULL || ops->step_token_ex == NULL) return -1;
    int clear_rec_around = 0;
    uint8_t wbank = scar_qw4_live_think_router_advance(rt, tok_bytes, tok_len, &clear_rec_around);
    uint32_t sflags = scar_qw4_step_flags_pack_route_bank((uint32_t)wbank);
    if (clear_rec_around && ops->clear_recent_tokens != NULL) {
        (void)ops->clear_recent_tokens(ops->ctx);
    }
    if (ops->step_token_ex(ops->ctx, token_id, sflags, out_logits_opt, out_metrics) != 0) return -1;
    if (clear_rec_around && ops->clear_recent_tokens != NULL) {
        (void)ops->clear_recent_tokens(ops->ctx);
    }
    if (out_cleared_recent_opt != NULL) *out_cleared_recent_opt = clear_rec_around;
    return 0;
}

static inline int scar_qw4_live_think_router_step_token(
    ScarQw4LiveThinkRouter* rt,
    const ScarQw4BackendOps* ops,
    uint32_t token_id,
    const uint8_t* tok_bytes,
    size_t tok_len,
    ScarQw4StepMetrics* out_metrics
) {
    return scar_qw4_live_think_router_step_token_ex(rt, ops, token_id, tok_bytes, tok_len, NULL, NULL, out_metrics);
}

/* Stage 2D-3 / Wave 2L-2: Call AFTER step_token while more generation tokens remain. Returns 1 iff <think> budget
 * (hard cap at think_budget, or clean clause boundary inside [think_budget - min(48, budget/4), think_budget) when
 * think_budget >= 64) or sustained MDL <think> loop fired and caller should invoke scar_qw4_live_think_router_force_close_think. */
static inline int scar_qw4_live_think_router_check_brake(
    ScarQw4LiveThinkRouter* rt,
    uint32_t token_id
) {
    if (rt == NULL || rt->think_closed != 0u || rt->sdec.in_think == 0 || rt->think_brake_fired != 0u) return 0;
    if (rt->think_budget == 0u && rt->enable_think_cycle_brake == 0u) return 0;
    if (rt->think_toks < UINT32_MAX) rt->think_toks++;
    if (rt->think_budget > 0u) {
        if (rt->think_toks >= rt->think_budget) return 1;
        if (rt->think_budget >= SCAR_QW4_THINK_GRACE_MIN_BUDGET && rt->last_was_clause_end != 0u) {
            uint32_t grace = rt->think_budget >> 2;
            if (grace > SCAR_QW4_THINK_GRACE_MAX_TOKS) grace = SCAR_QW4_THINK_GRACE_MAX_TOKS;
            if (rt->think_toks >= rt->think_budget - grace) return 1;
        }
    }
    if (rt->enable_think_cycle_brake != 0u) {
        rt->think_recent[rt->think_rpos] = token_id;
        rt->think_rpos = (uint8_t)((rt->think_rpos + 1u) & (SCAR_QW4_RECENT_RING_CAP - 1u));
        if (rt->think_rlen < SCAR_QW4_RECENT_RING_CAP) rt->think_rlen++;
        if (scar_qw4_detect_think_loop_mdl(rt->think_recent, (uint32_t)rt->think_rlen, (uint32_t)rt->think_rpos) > 0u) {
            return 1;
        }
    }
    return 0;
}

static inline void scar_qw4_live_think_router_lock_closed(ScarQw4LiveThinkRouter* rt) {
    if (rt == NULL) return;
    scar_qw4_stream_decoder_init_ex(&rt->sdec, 0, 1);
    rt->think_closed        = 1u;
    rt->think_brake_fired   = 1u;
    rt->last_was_clause_end = 0u;
}

/* Stage 2D-3 / Wave 2K-1: Deterministically steps "</think>\n\n" (fallback "</think>") bounded strictly by
 * max_emit_toks (0 => immediate clean lock with 0 steps; never exceeds remaining generation budget!), routes
 * "</think>" tokens (byte_off < 8) to active think_bank (or ctx_bank on single) and trailing "\n\n" (byte_off >= 8)
 * to ctx_bank, clears recent_tokens before & after, accumulates all step uscar_hits into out_metrics->batch_uscar_hits,
 * resets rt->sdec, and locks think_closed = think_brake_fired = 1.
 * Returns 1 if injected (*out_n_close in [1..max_emit_toks]), 0 if max_emit_toks == 0 or BPE cannot round-trip, -1 on error. */
static inline int scar_qw4_live_think_router_force_close_think_ex(
    ScarQw4LiveThinkRouter* rt,
    const ScarQw4BackendOps* ops,
    const ScarBpeView* bpe,
    uint32_t max_emit_toks,
    uint32_t out_close_toks[SCAR_QW4_THINK_CLOSE_MAX_TOKS],
    uint32_t* out_n_close,
    float* out_last_logits_opt,
    ScarQw4StepMetrics* out_metrics
) {
    if (out_n_close != NULL) *out_n_close = 0u;
    if (rt == NULL || ops == NULL || ops->ctx == NULL || ops->step_token_ex == NULL ||
        bpe == NULL || out_close_toks == NULL || out_n_close == NULL) {
        return -1;
    }
    if (rt->think_closed != 0u || rt->think_brake_fired != 0u) return 0;
    if (max_emit_toks == 0u) {
        scar_qw4_live_think_router_lock_closed(rt);
        return 0;
    }

    const uint32_t emit_lim = (max_emit_toks > SCAR_QW4_THINK_CLOSE_MAX_TOKS)
        ? SCAR_QW4_THINK_CLOSE_MAX_TOKS : max_emit_toks;
    static const char* const k_cands[2] = { SCAR_QW4_THINK_CLOSE_TAG "\n\n", SCAR_QW4_THINK_CLOSE_TAG };
    uint32_t n_close = 0u;
    for (int ci = 0; ci < 2; ++ci) {
        const size_t clen = strlen(k_cands[ci]);
        uint32_t tmp_ids[SCAR_QW4_THINK_CLOSE_MAX_TOKS];
        size_t n = scar_bpe_encode_bytes(bpe, (const uint8_t*)k_cands[ci], clen, tmp_ids, SCAR_QW4_THINK_CLOSE_MAX_TOKS);
        if (n == 0u || n > (size_t)emit_lim) continue;
        uint8_t dec_buf[64];
        size_t dn = scar_bpe_decode_tokens(bpe, tmp_ids, n, dec_buf, sizeof(dec_buf) - 1u);
        if (dn == clen && memcmp(dec_buf, k_cands[ci], clen) == 0) {
            memcpy(out_close_toks, tmp_ids, n * sizeof(uint32_t));
            n_close = (uint32_t)n;
            break;
        }
    }
    if (n_close == 0u) {
        /* Fixture BPE lacks "</think>" or budget too tight: mark fired cleanly without corrupting stream. */
        scar_qw4_live_think_router_lock_closed(rt);
        return 0;
    }

    const int has_think_bank = (rt->think_bank != (uint8_t)SCAR_QW4_BANK_NONE) ? 1 : 0;
    const uint8_t think_wb   = has_think_bank ? rt->think_bank : rt->ctx_bank;

    if (ops->clear_recent_tokens != NULL) (void)ops->clear_recent_tokens(ops->ctx);
    uint64_t sum_hits = 0ULL;
    size_t   byte_off = 0u;
    for (uint32_t i = 0u; i < n_close; ++i) {
        const uint8_t* t_ptr = NULL;
        uint32_t       t_len = 0u;
        (void)scar_bpe_token_bytes(bpe, out_close_toks[i], &t_ptr, &t_len);
        const uint8_t step_wb = (byte_off < (size_t)SCAR_QW4_THINK_CLOSE_TAG_LEN) ? think_wb : rt->ctx_bank;
        if (has_think_bank && step_wb == rt->think_bank) rt->live_think_touched = 1u;
        byte_off += (size_t)t_len;
        const uint32_t base_fl = scar_qw4_step_flags_pack_route_bank((uint32_t)step_wb);
        const int is_last      = (i + 1u == n_close) ? 1 : 0;
        const uint32_t sf      = base_fl | (is_last ? 0u : SCAR_QW4_STEP_SKIP_READOUT);
        ScarQw4StepMetrics sm;
        ScarQw4StepMetrics* mp = (is_last && out_metrics != NULL) ? out_metrics : &sm;
        if (ops->step_token_ex(ops->ctx, out_close_toks[i], sf, is_last ? out_last_logits_opt : NULL, mp) != 0) {
            return -1;
        }
        sum_hits += (uint64_t)mp->uscar_hits;
    }
    if (out_metrics != NULL) out_metrics->batch_uscar_hits = sum_hits;
    if (ops->clear_recent_tokens != NULL) (void)ops->clear_recent_tokens(ops->ctx);

    scar_qw4_live_think_router_lock_closed(rt);
    *out_n_close = n_close;
    return 1;
}

static inline int scar_qw4_live_think_router_force_close_think(
    ScarQw4LiveThinkRouter* rt,
    const ScarQw4BackendOps* ops,
    const ScarBpeView* bpe,
    uint32_t max_emit_toks,
    uint32_t out_close_toks[SCAR_QW4_THINK_CLOSE_MAX_TOKS],
    uint32_t* out_n_close,
    ScarQw4StepMetrics* out_metrics
) {
    return scar_qw4_live_think_router_force_close_think_ex(
        rt, ops, bpe, max_emit_toks, out_close_toks, out_n_close, NULL, out_metrics);
}

static inline void scar_qw4_live_think_router_wipe_ephemeral(
    const ScarQw4LiveThinkRouter* rt,
    const ScarQw4BackendOps* ops
) {
    if (rt != NULL && ops != NULL && ops->ctx != NULL &&
        rt->live_think_touched != 0u && rt->think_bank < SCAR_QW4_MAX_RING_BANKS &&
        ops->bank_clear_mask != NULL) {
        (void)ops->bank_clear_mask(ops->ctx, 1u << rt->think_bank);
    }
}

/* ============================================================================
 * 6b. Wave 2J-3/2M-2: Sovereign Bounded O(1) Dual-Hash Token Drafter & Speculative
 *     Decode Helper (896 KiB fixed arena, zero rebuilds, zero external draft model)
 * ============================================================================ */

typedef struct ScarQw4TokenDrafter ScarQw4TokenDrafter;

typedef struct {
    uint64_t spec_rounds;         /* Number of batched GPU speculative rounds (K >= 1, spec_batched == 1) executed */
    uint64_t fallback_steps;      /* Number of 1-token or sequential-fallback steps executed */
    uint64_t drafted_tokens;      /* Total draft tokens proposed across batched GPU spec rounds */
    uint64_t accepted_drafts;     /* Total draft tokens verified & accepted across batched GPU spec rounds */
    uint64_t seq_fallback_rounds; /* Wave S2 (B6.4): Rounds where spec_verify_tokens ran sequential 1-by-1 fallback */
} ScarQw4SpecStats;

ScarQw4TokenDrafter* scar_qw4_token_drafter_create(void);
void scar_qw4_token_drafter_destroy(ScarQw4TokenDrafter* d);
void scar_qw4_token_drafter_reset(ScarQw4TokenDrafter* d);
void scar_qw4_token_drafter_set_ssd_mode(ScarQw4TokenDrafter* d, int ssd_stream_mode);
void scar_qw4_token_drafter_push(ScarQw4TokenDrafter* d, uint32_t tok);
void scar_qw4_token_drafter_push_batch(ScarQw4TokenDrafter* d, const uint32_t* toks, size_t count);
/* Proposes up to min(max_draft, SCAR_QW4_SPEC_MAX_DRAFT) continuation tokens matching the most recent
 * strictly earlier suffix (<= 4-hop 4-gram chain + bounded 16-hop 2-gram chain extended up to 16 tokens).
 * Returns count of drafted tokens written to out_drafts, and optionally writes *out_match_len_opt. */
uint32_t scar_qw4_token_drafter_propose(
    const ScarQw4TokenDrafter* d,
    uint32_t max_draft,
    const ScarQw4StepMetrics* last_metrics_opt,
    uint32_t* out_drafts,
    uint32_t* out_match_len_opt
);

/* Single-source router-safe speculative decode step shared by scar-qw4-infer and scar-qw4-serve.
 * Dry-runs a stack copy of *rt across [cur_tok, drafts...] to truncate before any bank switch,
 * </think> clear_recent, partial '<' tag, stop token, think_budget, cycle brake, or rem_budget;
 * invokes ops->spec_verify_tokens when K_safe >= 1 (else scar_qw4_live_think_router_step_token),
 * advances *rt strictly for the verified accepted tokens (1..count), updates *io_stats_opt,
 * and returns the accepted input batch [cur_tok, verified_drafts...] in out_stepped_toks[0..*out_n_stepped-1]
 * plus their corresponding target predictions in out_step_metrics[0..*out_n_stepped-1]. */
int scar_qw4_live_think_router_step_spec(
    ScarQw4LiveThinkRouter* rt,
    const ScarQw4BackendOps* ops,
    const ScarBpeView* bpe_opt,
    ScarQw4TokenDrafter* drafter_opt,
    uint32_t max_draft,
    uint32_t rem_gen_budget,
    uint32_t cur_tok,
    const uint8_t* cur_tok_bytes_opt,
    size_t cur_tok_len,
    const ScarQw4StepMetrics* prev_metrics_opt,
    uint32_t out_stepped_toks[SCAR_QW4_SPEC_MAX_BATCH],
    ScarQw4StepMetrics out_step_metrics[SCAR_QW4_SPEC_MAX_BATCH],
    uint32_t* out_n_stepped,
    ScarQw4SpecStats* io_stats_opt
);

/* ============================================================================
 * 6c. Wave 1B-B: Sovereign Constrained Grammar PDA (response_format json_object /
 *     json_schema + tool_choice required / named Qwen4 XML <tool_call>) over
 *     Exact Compact-Subspace Tsallis-1.5 + Noble-8 QMC + 0xFFFFFFFFu Vacuum
 *     (Zero argmax, zero Softmax, zero -FLT_MAX full-V masking, O(1) in T)
 * ============================================================================ */

typedef struct ScarQw4GrammarSampler ScarQw4GrammarSampler;

/* Returns 1 iff req activates grammar constraining (json_object, json_schema, or tool_choice required|named). */
static inline int scar_qw4_chat_request_needs_grammar(const ScarQw4ChatRequest* req) {
    if (req == NULL) return 0;
    return (req->response_format_mode != SCAR_QW4_RESP_FMT_TEXT ||
            req->tool_choice_mode == SCAR_QW4_TOOL_CHOICE_REQUIRED ||
            req->tool_choice_mode == SCAR_QW4_TOOL_CHOICE_NAMED) ? 1 : 0;
}

/* Compiles a bounded static-arena byte-stepping PDA for req. Returns NULL on invalid/unsupported schema. */
ScarQw4GrammarSampler* scar_qw4_grammar_create_for_request(
    const ScarQw4ChatRequest* req,
    uint32_t vocab_size,
    float inv_temp,
    float auto_cap_gain,
    float vacuum_kappa,
    float anti_loop_pen,
    int reactive_anti_loop,
    char* err_msg_opt,
    size_t err_cap
);

void scar_qw4_grammar_destroy(ScarQw4GrammarSampler* gs);
void scar_qw4_grammar_clear_recent(ScarQw4GrammarSampler* gs);
void scar_qw4_grammar_push_recent(ScarQw4GrammarSampler* gs, uint32_t token_id);
int  scar_qw4_grammar_accept_committed_token(
    ScarQw4GrammarSampler* gs,
    const ScarBpeView* bpe,
    uint32_t token_id
);
int  scar_qw4_grammar_select_token_tsallis15(
    ScarQw4GrammarSampler* gs,
    const ScarBpeView* bpe,
    const float* raw_logits,
    uint32_t vocab_size,
    ScarQw4StepMetrics* io_metrics
);

/* Maps an OpenAI temperature >= 0 onto a strictly finite positive Tsallis-1.5 inv_temp (zero argmax!). */
float scar_qw4_map_temp_to_tsallis_inv_temp(float temperature);

typedef struct {
    uint32_t prompt_tokens;
    uint32_t cached_prefix_tokens;
    uint32_t completion_tokens;
    double   restore_ms;
    double   prefill_ms;
    double   decode_tps;
    uint64_t scache_state_bytes;
    int64_t  delta_bytes;
    uint64_t uscar_hits;
} ScarQw4UsageMetrics;

/* Builds complete OpenAI-compatible JSON response body with full sovereign telemetry (caller free()s *out_json). */
int scar_qw4_build_chat_response_json_ex(
    const char* req_id,
    const char* model_name,
    uint64_t created_ts,
    const ScarQw4ParsedOutput* parsed,
    const char* finish_reason,
    const ScarQw4UsageMetrics* usage,
    char** out_json,
    size_t* out_len
);

/* Builds one OpenAI-compatible SSE chunk JSON line payload (without "data: " / "\n\n", caller free()s).
 * Set finish_reason_opt != NULL for the terminal choice chunk. */
int scar_qw4_build_sse_chunk_json(
    const char* req_id,
    const char* model_name,
    uint64_t created_ts,
    int is_first_role_chunk,
    ScarQw4StreamChannel channel,
    const char* delta_text_opt,
    size_t delta_len,
    const ScarQw4ToolCall* tool_calls_opt,
    uint32_t num_tool_calls,
    const char* finish_reason_opt,
    char** out_json,
    size_t* out_len
);

/* Builds final OpenAI-compatible SSE usage chunk ("choices":[], "usage":{...}) for stream_options.include_usage. */
int scar_qw4_build_sse_usage_chunk_json(
    const char* req_id,
    const char* model_name,
    uint64_t created_ts,
    const ScarQw4UsageMetrics* usage,
    char** out_json,
    size_t* out_len
);

#ifdef __cplusplus
}
#endif

#endif /* SCAR_QW4_AGENT_H */
