/*
 * native/src/c99/scar_qw4_agent.c
 *
 * Route 1 PoC (Qwen4-35B-SCache, Paper 2b) Sovereign Native Agentic Layer:
 *   - Backend-agnostic C99 vtable initializer (Metal wrapper lives inline in scar_qw4_agent.h)
 *   - Bounded In-RAM O(1) SCARQW4S Prefix Snapshot Cache (exact memcmp, dual entry+byte caps)
 *   - Cached prefill pipeline with generation-only anti-loop clearing & Tsallis-1.5 readout
 *   - Qwen4 ChatML + <tools> formatter, <think>/<tool_call> parser, 4-byte UTF-8 SSE stream decoder
 *   - External OpenAI HTTP wire JSON parser/builder built 100% on ScarJsonCursor (zero third-party deps)
 */

#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif

#include "scar_qw4_agent.h"
#include "scar_qw4_internal.h"
#include "scar_codec_internal.h"

#include <ctype.h>
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

/* ============================================================================
 * 1. Growable Bounded String Builder & Timing Helper
 * ============================================================================ */

/* SCAR_QW4_AGENT_MAX_STRBUF is single-source in scar_qw4_agent.h */

/* Single-source Qwen4 ChatML & non-thinking delimiter literals (0.0-ULP multi-turn PrefixCache parity) */
#define QW4_CHATML_IM_START        "<|im_start|>"
#define QW4_CHATML_IM_END          "<|im_end|>"
#define QW4_CHATML_TURN_CLOSE      "<|im_end|>\n"
#define QW4_CHATML_THINK_OPEN      SCAR_QW4_THINK_OPEN_TAG
#define QW4_CHATML_NO_THINK_PRIMER SCAR_QW4_THINK_OPEN_TAG "\n\n" SCAR_QW4_THINK_CLOSE_TAG "\n\n"

typedef struct {
    char*  data;
    size_t len;
    size_t cap;
    int    err;
} Qw4StrBuf;

static void sb_init(Qw4StrBuf* sb) {
    sb->data = NULL;
    sb->len  = 0u;
    sb->cap  = 0u;
    sb->err  = 0;
}

static void sb_free(Qw4StrBuf* sb) {
    free(sb->data);
    sb->data = NULL;
    sb->len  = 0u;
    sb->cap  = 0u;
}

static int sb_reserve(Qw4StrBuf* sb, size_t extra) {
    if (sb->err) return -1;
    if (extra > SCAR_QW4_AGENT_MAX_STRBUF || sb->len > SCAR_QW4_AGENT_MAX_STRBUF - extra) {
        sb->err = 1;
        return -1;
    }
    size_t need = sb->len + extra + 1u;
    if (need <= sb->cap) return 0;
    size_t ncap = (sb->cap == 0u) ? 256u : sb->cap;
    while (ncap < need) {
        if (ncap > (SCAR_QW4_AGENT_MAX_STRBUF + 1u) / 2u) {
            ncap = SCAR_QW4_AGENT_MAX_STRBUF + 1u;
            break;
        }
        ncap *= 2u;
    }
    if (ncap < need) {
        sb->err = 1;
        return -1;
    }
    char* p = (char*)realloc(sb->data, ncap);
    if (p == NULL) {
        sb->err = 1;
        return -1;
    }
    sb->data = p;
    sb->cap  = ncap;
    sb->data[sb->len] = '\0';
    return 0;
}

static void sb_append_mem(Qw4StrBuf* sb, const char* s, size_t n) {
    if (sb->err || n == 0u) return;
    if (s == NULL) { sb->err = 1; return; }
    if (sb_reserve(sb, n) != 0) return;
    memcpy(sb->data + sb->len, s, n);
    sb->len += n;
    sb->data[sb->len] = '\0';
}

static void sb_append_str(Qw4StrBuf* sb, const char* s) {
    if (s != NULL) sb_append_mem(sb, s, strlen(s));
}

static void sb_append_json_escaped_mem(Qw4StrBuf* sb, const char* s, size_t n) {
    if (!sb->err && n > 0u) {
        if (s == NULL) { sb->err = 1; return; }
        size_t esc_len = scar_json_escape_bytes((const uint8_t*)s, n, NULL, 0u);
        if (esc_len == SIZE_MAX || sb_reserve(sb, esc_len) != 0) {
            sb->err = 1;
            return;
        }
        size_t got = scar_json_escape_bytes((const uint8_t*)s, n, sb->data + sb->len, sb->cap - sb->len);
        if (got != esc_len) {
            sb->err = 1;
            return;
        }
        sb->len += got;
        sb->data[sb->len] = '\0';
    }
}

static void sb_append_json_str(Qw4StrBuf* sb, const char* s, size_t n) {
    sb_append_mem(sb, "\"", 1u);
    sb_append_json_escaped_mem(sb, s, n);
    sb_append_mem(sb, "\"", 1u);
}

static void sb_append_u64(Qw4StrBuf* sb, uint64_t v) {
    char tmp[32];
    int n = snprintf(tmp, sizeof(tmp), "%llu", (unsigned long long)v);
    if (n > 0 && (size_t)n < sizeof(tmp)) sb_append_mem(sb, tmp, (size_t)n);
    else sb->err = 1;
}

static void sb_append_i64(Qw4StrBuf* sb, int64_t v) {
    char tmp[32];
    int n = snprintf(tmp, sizeof(tmp), "%lld", (long long)v);
    if (n > 0 && (size_t)n < sizeof(tmp)) sb_append_mem(sb, tmp, (size_t)n);
    else sb->err = 1;
}

static void sb_append_f64_2(Qw4StrBuf* sb, double v) {
    if (!scar_isfinite_f64(v)) v = 0.0;
    char tmp[64];
    int n = snprintf(tmp, sizeof(tmp), "%.2f", v);
    if (n > 0 && (size_t)n < sizeof(tmp)) sb_append_mem(sb, tmp, (size_t)n);
    else sb->err = 1;
}

static char* qw4_dup_mem(const char* s, size_t n) {
    char* p = (char*)malloc(n + 1u);
    if (p == NULL) return NULL;
    if (n > 0u && s != NULL) memcpy(p, s, n);
    p[n] = '\0';
    return p;
}

/* ============================================================================
 * 2. C99 Backend Vtable Initializer
 * ============================================================================ */

static int qw4_cpu_wrap_reset(void* c) { return scar_qw4_cpu_reset_state((ScarQw4CpuEngine*)c); }
static int qw4_cpu_wrap_clear_rec(void* c) { return scar_qw4_cpu_clear_recent_tokens((ScarQw4CpuEngine*)c); }
static int qw4_cpu_wrap_bank_clr(void* c, uint32_t m) { return scar_qw4_cpu_bank_clear_mask((ScarQw4CpuEngine*)c, m); }
static int qw4_cpu_wrap_bank_tag(void* c, uint32_t b, uint32_t t, int s) {
    return scar_qw4_cpu_bank_set_tag((ScarQw4CpuEngine*)c, b, t, s);
}
static int qw4_cpu_wrap_info(const void* c, ScarQw4ModelInfo* i) { return scar_qw4_cpu_get_info((const ScarQw4CpuEngine*)c, i); }
static uint64_t qw4_cpu_wrap_sbytes(const void* c) { return scar_qw4_cpu_state_bytes((const ScarQw4CpuEngine*)c); }
static const ScarBpeView* qw4_cpu_wrap_bpe(const void* c) { return scar_qw4_cpu_get_bpe((const ScarQw4CpuEngine*)c); }
static int qw4_cpu_wrap_step(void* c, uint32_t t, uint32_t f, float* l, ScarQw4StepMetrics* m) {
    return scar_qw4_cpu_step_token_ex((ScarQw4CpuEngine*)c, t, f, l, m);
}
static int qw4_cpu_wrap_prefill(void* c, const uint32_t* ids, uint32_t n, uint32_t f, float* l, ScarQw4StepMetrics* m) {
    return scar_qw4_cpu_prefill_tokens((ScarQw4CpuEngine*)c, ids, n, f, l, m);
}
static int qw4_cpu_wrap_spec_verify(void* c, const uint32_t* ids, uint32_t n, uint32_t f, ScarQw4StepMetrics* m, uint32_t* out_acc) {
    return scar_qw4_cpu_spec_verify_tokens((ScarQw4CpuEngine*)c, ids, n, f, m, out_acc);
}
static int qw4_cpu_wrap_readout(void* c, float it, float vk, float al) {
    return scar_qw4_cpu_set_readout_params((ScarQw4CpuEngine*)c, it, vk, al);
}
static int qw4_cpu_wrap_wipe(void* c, uint64_t h) { return scar_qw4_cpu_gdpr_wipe_0x00((ScarQw4CpuEngine*)c, h); }
static int qw4_cpu_wrap_remember(void* c, uint64_t h, const uint32_t* ids, uint32_t n,
                                 uint16_t r, float lam, float kap, uint32_t* out_n) {
    return scar_qw4_cpu_uscar_remember_tokens((ScarQw4CpuEngine*)c, h, ids, n, r, lam, kap, out_n);
}
static int qw4_cpu_wrap_drain(void* c, uint32_t mb, uint32_t* out_d, uint64_t* out_h) {
    return scar_qw4_cpu_uscar_drain_biorth((ScarQw4CpuEngine*)c, mb, out_d, out_h);
}
static int qw4_cpu_wrap_uscar_stats(const void* c, UScarStatsV2* st) {
    return scar_qw4_cpu_uscar_get_stats((const ScarQw4CpuEngine*)c, st);
}
static size_t qw4_cpu_wrap_snap_sz(const void* c) { return scar_qw4_cpu_state_snapshot_bytes((const ScarQw4CpuEngine*)c); }
static int qw4_cpu_wrap_save_m(const void* c, uint8_t* d, size_t cap, size_t* w) {
    return scar_qw4_cpu_save_state_mem((const ScarQw4CpuEngine*)c, d, cap, w);
}
static int qw4_cpu_wrap_load_m(void* c, const uint8_t* s, size_t len, int vc) {
    return scar_qw4_cpu_load_state_mem((ScarQw4CpuEngine*)c, s, len, vc);
}
static int qw4_cpu_wrap_save_f(const void* c, const char* p) { return scar_qw4_cpu_save_state_file((const ScarQw4CpuEngine*)c, p); }
static int qw4_cpu_wrap_load_f(void* c, const char* p, int vc) { return scar_qw4_cpu_load_state_file((ScarQw4CpuEngine*)c, p, vc); }
static uint64_t qw4_cpu_wrap_geom_hash(const void* c) { return scar_qw4_cpu_state_geom_hash((const ScarQw4CpuEngine*)c); }
static uint64_t qw4_cpu_wrap_uscar_fp(const void* c) { return scar_qw4_cpu_uscar_fingerprint((const ScarQw4CpuEngine*)c); }
static int qw4_cpu_wrap_calib(void* c, const uint32_t* ids, uint32_t n, float* gu, float* em) {
    return scar_qw4_cpu_collect_calib_stats((ScarQw4CpuEngine*)c, ids, n, gu, em);
}

int scar_qw4_backend_init_cpu(ScarQw4CpuEngine* eng, ScarQw4BackendOps* out_ops) {
    if (eng == NULL || out_ops == NULL) return -1;
    memset(out_ops, 0, sizeof(*out_ops));
    out_ops->ctx                  = eng;
    out_ops->backend_name         = "cpu";
    out_ops->reset_state          = qw4_cpu_wrap_reset;
    out_ops->clear_recent_tokens  = qw4_cpu_wrap_clear_rec;
    out_ops->bank_clear_mask      = qw4_cpu_wrap_bank_clr;
    out_ops->bank_set_tag         = qw4_cpu_wrap_bank_tag;
    out_ops->get_info             = qw4_cpu_wrap_info;
    out_ops->state_bytes          = qw4_cpu_wrap_sbytes;
    out_ops->get_bpe              = qw4_cpu_wrap_bpe;
    out_ops->step_token_ex        = qw4_cpu_wrap_step;
    out_ops->prefill_tokens       = qw4_cpu_wrap_prefill;
    out_ops->spec_verify_tokens   = qw4_cpu_wrap_spec_verify;
    out_ops->set_readout_params   = qw4_cpu_wrap_readout;
    out_ops->gdpr_wipe_0x00       = qw4_cpu_wrap_wipe;
    out_ops->uscar_remember_tokens= qw4_cpu_wrap_remember;
    out_ops->uscar_drain_biorth   = qw4_cpu_wrap_drain;
    out_ops->uscar_get_stats      = qw4_cpu_wrap_uscar_stats;
    out_ops->state_snapshot_bytes = qw4_cpu_wrap_snap_sz;
    out_ops->save_state_mem       = qw4_cpu_wrap_save_m;
    out_ops->load_state_mem       = qw4_cpu_wrap_load_m;
    out_ops->save_state_file      = qw4_cpu_wrap_save_f;
    out_ops->load_state_file      = qw4_cpu_wrap_load_f;
    out_ops->state_geom_hash      = qw4_cpu_wrap_geom_hash;
    out_ops->uscar_fingerprint    = qw4_cpu_wrap_uscar_fp;
    out_ops->collect_calib_stats  = qw4_cpu_wrap_calib;
    return 0;
}

/* ============================================================================
 * 3. Bounded Hybrid RAM + Disk O(1) SCARQW4S/SCARQW4P Prefix Snapshot Cache (LRU)
 * ============================================================================ */

typedef struct {
    int       occupied;
    int       is_root;
    uint32_t* tokens;
    uint8_t*  route_ids;  /* NULL iff K==1 (v1); [n_tokens] iff K>=2 (v2/v3) */
    uint32_t* route_tags; /* NULL unless K>=2 with SUPERSEDE (v3) */
    uint32_t  n_tokens;
    uint64_t  tok_hash;
    uint64_t  uscar_epoch;
    uint64_t  lru_tick;
} Qw4PrefixSlotMeta;

static uint64_t qw4_prefix_hash_key(
    const uint32_t* tokens,
    const uint8_t* route_ids_opt,
    const uint32_t* route_tags_opt,
    uint32_t n_tokens
) {
    /* Exact zero-copy delegation to single-source scar_hash_bytes_fnv1a64_triple (matches SCARQW4P v1/v2/v3) */
    return scar_hash_bytes_fnv1a64_triple(
        (const uint8_t*)tokens, (size_t)n_tokens * sizeof(uint32_t),
        route_ids_opt, (route_ids_opt != NULL) ? (size_t)n_tokens : 0u,
        (const uint8_t*)route_tags_opt, (route_tags_opt != NULL) ? (size_t)n_tokens * sizeof(uint32_t) : 0u);
}

/* Single-source (tokens, route_ids, route_tags) prefix comparator across all PrefixCache sites */
static int qw4_prefix_meta_matches_prefix(
    const Qw4PrefixSlotMeta* m,
    const uint32_t* tokens,
    const uint8_t* route_ids_opt,
    const uint32_t* route_tags_opt,
    uint32_t cmp_len
) {
    if (m == NULL || !m->occupied || tokens == NULL || cmp_len == 0u || m->n_tokens < cmp_len) return 0;
    if ((m->route_ids != NULL) != (route_ids_opt != NULL)) return 0;
    if ((m->route_tags != NULL) != (route_tags_opt != NULL)) return 0;
    if (memcmp(m->tokens, tokens, (size_t)cmp_len * sizeof(uint32_t)) != 0) return 0;
    if (route_ids_opt != NULL && memcmp(m->route_ids, route_ids_opt, (size_t)cmp_len) != 0) return 0;
    if (route_tags_opt != NULL &&
        memcmp(m->route_tags, route_tags_opt, (size_t)cmp_len * sizeof(uint32_t)) != 0) return 0;
    return 1;
}

typedef struct {
    Qw4PrefixSlotMeta meta;
    uint8_t*          snap_buf;
    size_t            snap_len;
} Qw4PrefixSlot;

typedef struct {
    Qw4PrefixSlotMeta meta;
    size_t            snap_len;
    size_t            file_bytes;
    char              fname[80];
} Qw4DiskPrefixSlot;

struct ScarQw4PrefixCache {
    uint32_t           max_entries;
    uint64_t           max_total_bytes;
    uint64_t           cur_total_bytes;
    uint64_t           tick;
    uint64_t           hits;
    uint64_t           misses;
    uint64_t           evictions;
    uint64_t           uscar_epoch;
    uint32_t           checkpoint_stride;
    Qw4PrefixSlot*     slots;
    /* Optional pinned-fd disk persistence tier (SCARQW4P v1, mode 0600, O_NOFOLLOW) */
    int                disk_dir_fd;
    uint32_t           disk_max_entries;
    uint64_t           disk_max_bytes;
    uint64_t           disk_cur_bytes;
    uint64_t           disk_hits;
    uint64_t           disk_evictions;
    uint64_t           disk_expected_geom_hash;
    uint64_t           disk_expected_uscar_fp;
    size_t             disk_expected_snap_len;
    uint64_t           disk_file_seq;
    Qw4DiskPrefixSlot* disk_slots;
    uint8_t*           disk_borrow_buf;
    size_t             disk_borrow_len;
};

static const uint64_t qw4_disk_file_seq_max = UINT64_MAX - 2ULL;
static const uint32_t qw4_disk_scan_cap     = 4096u;

static int qw4_disk_fname_valid(const char* name, uint64_t* out_seq_opt) {
    if (name == NULL || strncmp(name, "pfx_", 4u) != 0) return 0;
    const char* p = name + 4u;
    /* 16 lowercase hex chars (tok_hash) */
    for (int i = 0; i < 16; ++i) {
        char c = p[i];
        if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) return 0;
    }
    p += 16;
    if (*p != '_') return 0;
    p++;
    /* n_tokens: 1..6 decimal digits, no leading zero */
    if (*p < '1' || *p > '9') return 0;
    int nd = 0;
    while (*p >= '0' && *p <= '9') { p++; nd++; if (nd > 6) return 0; }
    if (*p != '_') return 0;
    p++;
    /* monotonic sequence number: 1..20 decimal digits, no leading zero */
    if (*p < '1' || *p > '9') return 0;
    uint64_t seq = 0ULL;
    int sd = 0;
    while (*p >= '0' && *p <= '9') {
        uint64_t d = (uint64_t)(*p - '0');
        if (seq > (UINT64_MAX - d) / 10ULL) return 0;
        seq = seq * 10ULL + d;
        p++;
        sd++;
        if (sd > 20) return 0;
    }
    if (strcmp(p, ".qw4pfx") != 0) return 0;
    if (seq > qw4_disk_file_seq_max) return 0; /* Reserve headroom so ++disk_file_seq can never wrap or fail */
    if (out_seq_opt != NULL) *out_seq_opt = seq;
    return 1;
}

static int qw4_disk_is_tmp_fname(const char* name) {
    if (name == NULL || strncmp(name, ".tmp_", 5u) != 0) return 0;
    const char* p = name + 5u;
    for (int i = 0; i < 16; ++i) {
        char c = p[i];
        if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) return 0;
    }
    return (strcmp(p + 16, ".qw4tmp") == 0) ? 1 : 0;
}

static int qw4_disk_unlink_file(int dir_fd, const char* fname) {
    if (dir_fd < 0 || (!qw4_disk_fname_valid(fname, NULL) && !qw4_disk_is_tmp_fname(fname))) return -1;
    struct stat st;
    if (fstatat(dir_fd, fname, &st, AT_SYMLINK_NOFOLLOW) != 0) {
        return (errno == ENOENT) ? 0 : -1;
    }
    if (!S_ISREG(st.st_mode)) return -1;
    if (unlinkat(dir_fd, fname, 0) != 0 && errno != ENOENT) return -1;
    return 0;
}

static int qw4_disk_write_file_atomic_parts(
    int dir_fd,
    const char* final_name,
    uint64_t seq_tag,
    const uint8_t* p0,
    size_t len0,
    const uint8_t* p1,
    size_t len1
) {
    if (dir_fd < 0 || !qw4_disk_fname_valid(final_name, NULL) ||
        p0 == NULL || len0 == 0u || p1 == NULL || len1 == 0u) {
        return -1;
    }
    char tmp_name[80];
    uint64_t mix = scar_core_splitmix64(seq_tag ^ ((uint64_t)getpid() << 32));
    int tn = snprintf(tmp_name, sizeof(tmp_name), ".tmp_%016llx.qw4tmp", (unsigned long long)mix);
    if (tn <= 0 || (size_t)tn >= sizeof(tmp_name)) return -1;

    int flags = O_CREAT | O_EXCL | O_WRONLY;
#ifdef O_NOFOLLOW
    flags |= O_NOFOLLOW;
#endif
#ifdef O_CLOEXEC
    flags |= O_CLOEXEC;
#endif
    int fd = openat(dir_fd, tmp_name, flags, 0600);
    if (fd < 0) return -1;
    if (scar_write_all_fd(fd, p0, len0) != 0 ||
        scar_write_all_fd(fd, p1, len1) != 0 ||
        fsync(fd) != 0) {
        (void)close(fd);
        (void)unlinkat(dir_fd, tmp_name, 0);
        return -1;
    }
    if (close(fd) != 0) {
        (void)unlinkat(dir_fd, tmp_name, 0);
        return -1;
    }
    if (renameat(dir_fd, tmp_name, dir_fd, final_name) != 0) {
        (void)unlinkat(dir_fd, tmp_name, 0);
        return -1;
    }
    (void)fsync(dir_fd);
    return 0;
}

static void qw4_prefix_slot_free(ScarQw4PrefixCache* c, Qw4PrefixSlot* s) {
    if (!s->meta.occupied) return;
    if (c->cur_total_bytes >= (uint64_t)s->snap_len) {
        c->cur_total_bytes -= (uint64_t)s->snap_len;
    } else {
        c->cur_total_bytes = 0ULL;
    }
    scar_secure_zero_mem(s->snap_buf, s->snap_len);
    if (s->meta.route_ids != NULL) scar_secure_zero_mem(s->meta.route_ids, (size_t)s->meta.n_tokens);
    if (s->meta.route_tags != NULL) scar_secure_zero_mem(s->meta.route_tags, (size_t)s->meta.n_tokens * sizeof(uint32_t));
    free(s->meta.tokens);
    free(s->meta.route_ids);
    free(s->meta.route_tags);
    free(s->snap_buf);
    memset(s, 0, sizeof(*s));
}

static void qw4_disk_slot_free_meta(ScarQw4PrefixCache* c, Qw4DiskPrefixSlot* ds) {
    if (!ds->meta.occupied) return;
    if (c->disk_cur_bytes >= (uint64_t)ds->file_bytes) {
        c->disk_cur_bytes -= (uint64_t)ds->file_bytes;
    } else {
        c->disk_cur_bytes = 0ULL;
    }
    if (ds->meta.route_ids != NULL) scar_secure_zero_mem(ds->meta.route_ids, (size_t)ds->meta.n_tokens);
    if (ds->meta.route_tags != NULL) scar_secure_zero_mem(ds->meta.route_tags, (size_t)ds->meta.n_tokens * sizeof(uint32_t));
    free(ds->meta.tokens);
    free(ds->meta.route_ids);
    free(ds->meta.route_tags);
    memset(ds, 0, sizeof(*ds));
}

static void qw4_prefix_clear_borrow(ScarQw4PrefixCache* c) {
    if (c == NULL || c->disk_borrow_buf == NULL) return;
    scar_secure_zero_mem(c->disk_borrow_buf, c->disk_borrow_len);
    free(c->disk_borrow_buf);
    c->disk_borrow_buf = NULL;
    c->disk_borrow_len = 0u;
}

static void qw4_prefix_clear_ram_only(ScarQw4PrefixCache* cache) {
    if (cache == NULL) return;
    for (uint32_t i = 0u; i < cache->max_entries; ++i) {
        qw4_prefix_slot_free(cache, &cache->slots[i]);
    }
    cache->cur_total_bytes = 0ULL;
    qw4_prefix_clear_borrow(cache);
}

static int qw4_prefix_unlink_all_disk(ScarQw4PrefixCache* cache) {
    if (cache == NULL || cache->disk_dir_fd < 0) return 0;
    int err = 0;
    for (uint32_t i = 0u; i < cache->disk_max_entries; ++i) {
        if (cache->disk_slots[i].meta.occupied) {
            if (qw4_disk_unlink_file(cache->disk_dir_fd, cache->disk_slots[i].fname) != 0) err = -1;
            qw4_disk_slot_free_meta(cache, &cache->disk_slots[i]);
        }
    }
    cache->disk_cur_bytes = 0ULL;

    /* Also sweep any untracked regular pfx_*.qw4pfx & orphan .tmp_*.qw4tmp files (full GDPR erasure!) */
    int dfd = dup(cache->disk_dir_fd);
    if (dfd >= 0) {
        DIR* dp = fdopendir(dfd);
        if (dp != NULL) {
            rewinddir(dp);
            struct dirent* ent;
            uint32_t scanned = 0u;
            while (scanned < qw4_disk_scan_cap && (ent = readdir(dp)) != NULL) {
                scanned++;
                if (qw4_disk_fname_valid(ent->d_name, NULL) || qw4_disk_is_tmp_fname(ent->d_name)) {
                    if (qw4_disk_unlink_file(cache->disk_dir_fd, ent->d_name) != 0) err = -1;
                }
            }
            if (scanned == qw4_disk_scan_cap && readdir(dp) != NULL) {
                err = -1; /* Directory exceeded bounded sweep cap: fail closed! */
            }
            closedir(dp);
        } else {
            close(dfd);
            err = -1;
        }
    } else {
        err = -1;
    }
    (void)fsync(cache->disk_dir_fd);
    return err;
}

ScarQw4PrefixCache* scar_qw4_prefix_cache_create(uint32_t max_entries, uint64_t max_total_bytes) {
    if (max_entries > SCAR_QW4_PREFIX_CACHE_MAX_ENTRIES) return NULL;
    ScarQw4PrefixCache* c = (ScarQw4PrefixCache*)calloc(1u, sizeof(ScarQw4PrefixCache));
    if (c == NULL) return NULL;
    c->max_entries     = max_entries;
    c->max_total_bytes = max_total_bytes;
    c->disk_dir_fd     = -1;
    if (max_entries > 0u) {
        c->slots = (Qw4PrefixSlot*)calloc(max_entries, sizeof(Qw4PrefixSlot));
        if (c->slots == NULL) {
            free(c);
            return NULL;
        }
    }
    return c;
}

int scar_qw4_prefix_cache_purge(
    ScarQw4PrefixCache* cache,
    int bump_epoch,
    int update_identity,
    uint64_t new_model_geom_hash,
    uint64_t new_uscar_fp
) {
    if (cache == NULL) return 0;
    qw4_prefix_clear_ram_only(cache);
    if (bump_epoch) cache->uscar_epoch++;
    int unlink_rc = qw4_prefix_unlink_all_disk(cache);
    if (update_identity) {
        if (cache->disk_dir_fd >= 0 && new_model_geom_hash == 0ULL) {
            return -1;
        }
        cache->disk_expected_geom_hash = new_model_geom_hash;
        cache->disk_expected_uscar_fp  = new_uscar_fp;
    }
    return unlink_rc;
}

void scar_qw4_prefix_cache_destroy(ScarQw4PrefixCache* cache) {
    if (cache == NULL) return;
    /* NEVER unlink persisted .qw4pfx files on clean shutdown! Free RAM & metadata index only. */
    qw4_prefix_clear_ram_only(cache);
    if (cache->disk_slots != NULL) {
        for (uint32_t i = 0u; i < cache->disk_max_entries; ++i) {
            qw4_disk_slot_free_meta(cache, &cache->disk_slots[i]);
        }
        free(cache->disk_slots);
    }
    if (cache->disk_dir_fd >= 0) {
        close(cache->disk_dir_fd);
        cache->disk_dir_fd = -1;
    }
    free(cache->slots);
    free(cache);
}

/* Wave B3 / 2A: Single-source strict-prefix ancestor-supersession victim picker (shared by RAM & Disk tiers).
 * Priority 1: SHORTEST occupied non-root strict prefix of new_tokens matching uscar_epoch (tie-break oldest lru_tick).
 *             Keeping the newest pre-assistant checkpoint T_k alongside A_k and sys_root gives 100% hit on exact
 *             match AND ~95% fallback hit on any single-turn divergence (never pinning obsolete Turn-1 U1).
 * Priority 2: global LRU across ALL occupied slots (including is_root, preventing attacker root-pinning). */
static int qw4_prefix_pick_evict_victim(
    const void* slots,
    size_t stride,
    uint32_t count,
    uint64_t uscar_epoch,
    const uint32_t* new_tokens_opt,
    const uint8_t* new_routes_opt,
    const uint32_t* new_tags_opt,
    uint32_t new_n_tokens
) {
    if (slots == NULL || count == 0u) return -1;
    const uint8_t* base = (const uint8_t*)slots;
    int victim = -1;
    if (new_tokens_opt != NULL && new_n_tokens > 0u) {
        uint32_t best_len = UINT32_MAX;
        uint64_t best_t   = UINT64_MAX;
        for (uint32_t i = 0u; i < count; ++i) {
            const Qw4PrefixSlotMeta* m = (const Qw4PrefixSlotMeta*)(base + (size_t)i * stride);
            if (!m->occupied || m->is_root || m->uscar_epoch != uscar_epoch ||
                m->n_tokens == 0u || m->n_tokens >= new_n_tokens) {
                continue;
            }
            if (qw4_prefix_meta_matches_prefix(m, new_tokens_opt, new_routes_opt, new_tags_opt, m->n_tokens)) {
                if (m->n_tokens < best_len || (m->n_tokens == best_len && m->lru_tick < best_t)) {
                    best_len = m->n_tokens;
                    best_t   = m->lru_tick;
                    victim   = (int)i;
                }
            }
        }
    }
    if (victim < 0) {
        uint64_t min_t = UINT64_MAX;
        for (uint32_t i = 0u; i < count; ++i) {
            const Qw4PrefixSlotMeta* m = (const Qw4PrefixSlotMeta*)(base + (size_t)i * stride);
            if (m->occupied && m->lru_tick < min_t) {
                min_t  = m->lru_tick;
                victim = (int)i;
            }
        }
    }
    return victim;
}

static int qw4_disk_evict_lru_one(
    ScarQw4PrefixCache* cache,
    const uint32_t* new_tokens_opt,
    const uint8_t* new_routes_opt,
    const uint32_t* new_tags_opt,
    uint32_t new_n_tokens
) {
    int victim = qw4_prefix_pick_evict_victim(
        cache->disk_slots, sizeof(Qw4DiskPrefixSlot), cache->disk_max_entries,
        cache->uscar_epoch, new_tokens_opt, new_routes_opt, new_tags_opt, new_n_tokens);
    if (victim < 0) return -1;
    (void)qw4_disk_unlink_file(cache->disk_dir_fd, cache->disk_slots[victim].fname);
    qw4_disk_slot_free_meta(cache, &cache->disk_slots[victim]);
    cache->disk_evictions++;
    return 0;
}

static size_t qw4_utf8_expected_len(uint8_t b0) {
    if (b0 < 0x80u) return 1u;
    if (b0 >= 0xC2u && b0 <= 0xDFu) return 2u;
    if (b0 >= 0xE0u && b0 <= 0xEFu) return 3u;
    if (b0 >= 0xF0u && b0 <= 0xF4u) return 4u;
    return 0u; /* invalid lead byte */
}

static int qw4_utf8_valid_seq(const uint8_t* b, size_t n) {
    if (n == 1u) return (b[0] < 0x80u) ? 1 : 0;
    if (n == 2u) return (b[0] >= 0xC2u && b[0] <= 0xDFu && (b[1] & 0xC0u) == 0x80u) ? 1 : 0;
    if (n == 3u) {
        if ((b[1] & 0xC0u) != 0x80u || (b[2] & 0xC0u) != 0x80u) return 0;
        if (b[0] == 0xE0u && b[1] < 0xA0u) return 0; /* overlong */
        if (b[0] == 0xEDu && b[1] >= 0xA0u) return 0; /* UTF-16 surrogate */
        return 1;
    }
    if (n == 4u) {
        if ((b[1] & 0xC0u) != 0x80u || (b[2] & 0xC0u) != 0x80u || (b[3] & 0xC0u) != 0x80u) return 0;
        if (b[0] == 0xF0u && b[1] < 0x90u) return 0; /* overlong */
        if (b[0] == 0xF4u && b[1] > 0x8Fu) return 0; /* > U+10FFFF */
        return 1;
    }
    return 0;
}

static int qw4_utf8_is_valid_span(const uint8_t* raw, size_t raw_len) {
    if (raw == NULL && raw_len > 0u) return 0;
    size_t i = 0u;
    while (i < raw_len) {
        size_t elen = qw4_utf8_expected_len(raw[i]);
        if (elen == 0u || elen > raw_len - i || !qw4_utf8_valid_seq(raw + i, elen)) {
            return 0;
        }
        i += elen;
    }
    return 1;
}

int scar_qw4_ensure_secure_state_dir_pinned(
    const char* dir_path,
    int pinned_dir_fd_opt,
    int* out_dir_fd_opt
) {
    if (out_dir_fd_opt != NULL) *out_dir_fd_opt = -1;
    size_t dlen = 0u;
    if (!scar_qw4_state_dir_syntax_valid(dir_path, &dlen)) return -1;

    char walk_buf[4096];
    size_t wlen = 0u;
#ifdef __APPLE__
    /* Darwin root volume maps /tmp -> private/tmp and /var -> private/var (root-owned signed APFS symlinks). */
    struct stat rst;
    if (dlen > 5u && memcmp(dir_path, "/tmp/", 5u) == 0 &&
        lstat("/tmp", &rst) == 0 && S_ISLNK(rst.st_mode) && rst.st_uid == 0u) {
        memcpy(walk_buf, "/private", 8u);
        memcpy(walk_buf + 8u, dir_path, dlen);
        wlen = dlen + 8u;
    } else if (dlen > 5u && memcmp(dir_path, "/var/", 5u) == 0 &&
               lstat("/var", &rst) == 0 && S_ISLNK(rst.st_mode) && rst.st_uid == 0u) {
        memcpy(walk_buf, "/private", 8u);
        memcpy(walk_buf + 8u, dir_path, dlen);
        wlen = dlen + 8u;
    } else
#endif
    {
        memcpy(walk_buf, dir_path, dlen);
        wlen = dlen;
    }
    walk_buf[wlen] = '\0';

    int root_flags = O_RDONLY;
#ifdef O_DIRECTORY
    root_flags |= O_DIRECTORY;
#endif
#ifdef O_CLOEXEC
    root_flags |= O_CLOEXEC;
#endif
    int dflags = root_flags;
#ifdef O_NOFOLLOW
    dflags |= O_NOFOLLOW;
#endif

    int cur_fd = open((walk_buf[0] == '/') ? "/" : ".", root_flags);
    if (cur_fd < 0) return -1;

    size_t wi = 0u;
    while (wi < wlen && walk_buf[wi] == '/') wi++;
    if (wi >= wlen) {
        close(cur_fd);
        return -1;
    }

    while (wi < wlen) {
        size_t ws = wi;
        while (wi < wlen && walk_buf[wi] != '/') wi++;
        size_t clen = wi - ws;
        while (wi < wlen && walk_buf[wi] == '/') wi++;
        const int is_last = (wi >= wlen) ? 1 : 0;

        char seg[256];
        if (clen == 0u || clen >= sizeof(seg)) {
            close(cur_fd);
            return -1;
        }
        memcpy(seg, walk_buf + ws, clen);
        seg[clen] = '\0';

        if (!is_last) {
            struct stat ist, ost;
            if (fstatat(cur_fd, seg, &ist, AT_SYMLINK_NOFOLLOW) != 0 || !S_ISDIR(ist.st_mode)) {
                close(cur_fd);
                return -1;
            }
            int next_fd = openat(cur_fd, seg, dflags);
            close(cur_fd);
            if (next_fd < 0) return -1;
            if (fstat(next_fd, &ost) != 0 || !S_ISDIR(ost.st_mode) ||
                ost.st_dev != ist.st_dev || ost.st_ino != ist.st_ino) {
                close(next_fd);
                return -1;
            }
            cur_fd = next_fd;
        } else {
            struct stat lst, dst;
            if (fstatat(cur_fd, seg, &lst, AT_SYMLINK_NOFOLLOW) != 0) {
                if (errno != ENOENT ||
                    mkdirat(cur_fd, seg, 0700) != 0 ||
                    fstatat(cur_fd, seg, &lst, AT_SYMLINK_NOFOLLOW) != 0) {
                    close(cur_fd);
                    return -1;
                }
            }
            if (!S_ISDIR(lst.st_mode)) {
                close(cur_fd);
                return -1;
            }
            int dir_fd = openat(cur_fd, seg, dflags);
            close(cur_fd);
            if (dir_fd < 0) return -1;
            if (fstat(dir_fd, &dst) != 0 || !S_ISDIR(dst.st_mode) ||
                dst.st_dev != lst.st_dev || dst.st_ino != lst.st_ino) {
                close(dir_fd);
                return -1;
            }
            if (pinned_dir_fd_opt >= 0) {
                struct stat pst;
                if (fstat(pinned_dir_fd_opt, &pst) != 0 || !S_ISDIR(pst.st_mode) ||
                    dst.st_dev != pst.st_dev || dst.st_ino != pst.st_ino) {
                    close(dir_fd);
                    return -1;
                }
            }
            if (out_dir_fd_opt != NULL) {
                *out_dir_fd_opt = dir_fd;
            } else {
                close(dir_fd);
            }
            return 0;
        }
    }
    close(cur_fd);
    return -1;
}

int scar_qw4_ensure_secure_state_dir(const char* dir_path, int* out_dir_fd_opt) {
    return scar_qw4_ensure_secure_state_dir_pinned(dir_path, -1, out_dir_fd_opt);
}

uint64_t scar_qw4_user_id_to_cartridge_hash(const char* user_id, size_t user_len) {
    if (user_id == NULL || user_len == 0u || user_len > (size_t)SCAR_QW4_USER_ID_MAX_BYTES) {
        return 0ULL;
    }
    if (memchr(user_id, '\0', user_len) != NULL ||
        !qw4_utf8_is_valid_span((const uint8_t*)user_id, user_len)) {
        return 0ULL;
    }
    static const char k_dom[] = "scar:uscar:user:v1:";
    uint64_t h = scar_hash_bytes_fnv1a64_triple(
        (const uint8_t*)k_dom, sizeof(k_dom) - 1u,
        (const uint8_t*)user_id, user_len,
        NULL, 0u);
    while (h == 0ULL || (h & SCAR_QW4_RRR_DRAIN_HASH_MASK) == SCAR_QW4_RRR_DRAIN_HASH_BASE) {
        h = scar_core_splitmix64(h ^ 0x9E3779B97F4A7C15ULL);
    }
    return h;
}

int scar_qw4_prefix_cache_attach_disk_dir_pinned(
    ScarQw4PrefixCache* cache,
    const char* dir_path,
    int pinned_dir_fd_opt,
    uint32_t max_disk_entries,
    uint64_t max_disk_bytes,
    uint64_t expected_model_geom_hash,
    uint64_t expected_uscar_fingerprint,
    size_t expected_snap_len
) {
    if (cache == NULL || dir_path == NULL || dir_path[0] == '\0') return -1;
    if (cache->disk_dir_fd >= 0) return -1; /* Already attached */
    if (max_disk_entries == 0u || max_disk_entries > SCAR_QW4_DISK_PREFIX_CACHE_MAX_ENTRIES ||
        max_disk_bytes == 0ULL || expected_model_geom_hash == 0ULL ||
        expected_snap_len < (size_t)SCAR_QW4_STATE_DESCS_OFFSET || (expected_snap_len & 63u) != 0u) {
        return -1;
    }

    int dir_fd = -1;
    if (scar_qw4_ensure_secure_state_dir_pinned(dir_path, pinned_dir_fd_opt, &dir_fd) != 0 || dir_fd < 0) {
        return -1;
    }

    Qw4DiskPrefixSlot* dslots = (Qw4DiskPrefixSlot*)calloc(max_disk_entries, sizeof(Qw4DiskPrefixSlot));
    if (dslots == NULL) {
        close(dir_fd);
        return -1;
    }

    cache->disk_dir_fd             = dir_fd;
    cache->disk_max_entries        = max_disk_entries;
    cache->disk_max_bytes          = max_disk_bytes;
    cache->disk_cur_bytes          = 0ULL;
    cache->disk_expected_geom_hash = expected_model_geom_hash;
    cache->disk_expected_uscar_fp  = expected_uscar_fingerprint;
    cache->disk_expected_snap_len  = expected_snap_len;
    cache->disk_file_seq           = 0ULL;
    cache->disk_slots              = dslots;

    /* Fast startup scan: read ONLY 64B header + tokens[] (never load 105 MiB snapshots at boot!) */
    int dup_fd = dup(dir_fd);
    DIR* dp = (dup_fd >= 0) ? fdopendir(dup_fd) : NULL;
    if (dp == NULL) {
        if (dup_fd >= 0) close(dup_fd);
        cache->disk_dir_fd             = -1;
        cache->disk_max_entries        = 0u;
        cache->disk_max_bytes          = 0ULL;
        cache->disk_cur_bytes          = 0ULL;
        cache->disk_expected_geom_hash = 0ULL;
        cache->disk_expected_uscar_fp  = 0ULL;
        cache->disk_expected_snap_len  = 0u;
        cache->disk_file_seq           = 0ULL;
        cache->disk_slots              = NULL;
        free(dslots);
        close(dir_fd);
        return -1;
    }
    rewinddir(dp);

    struct dirent* ent;
    uint32_t scanned = 0u;
    int any_unlinked = 0;
    while (scanned < qw4_disk_scan_cap && (ent = readdir(dp)) != NULL) {
        scanned++;
        if (qw4_disk_is_tmp_fname(ent->d_name)) {
            /* Clean orphan atomic write temp files from prior crash (GDPR & disk hygiene) */
            if (qw4_disk_unlink_file(dir_fd, ent->d_name) == 0) any_unlinked = 1;
            continue;
        }
        uint64_t fseq = 0ULL;
        if (!qw4_disk_fname_valid(ent->d_name, &fseq)) continue;

        uint64_t fsz64 = 0ULL;
        int fd = scar_open_regular_nofollow_at_fd(dir_fd, ent->d_name, 1, &fsz64);
        if (fd < 0) continue;
        if (fsz64 < (uint64_t)sizeof(ScarQw4DiskPrefixHeaderV1) || !scar_u64_fits_size_t(fsz64)) {
            close(fd);
            if (qw4_disk_unlink_file(dir_fd, ent->d_name) == 0) any_unlinked = 1;
            continue;
        }

        uint8_t hdr64[sizeof(ScarQw4DiskPrefixHeaderV1)];
        ScarQw4DiskPrefixHeaderV1 dh;
        if (scar_read_exact_fd(fd, hdr64, sizeof(hdr64)) != 0 ||
            scar_qw4_disk_prefix_validate_header(hdr64, sizeof(hdr64), fsz64, &dh) != 0) {
            close(fd);
            if (qw4_disk_unlink_file(dir_fd, ent->d_name) == 0) any_unlinked = 1;
            continue;
        }
        /* Offline GDPR wipe / .uscar swap detection: physically unlink stale files! */
        if (dh.uscar_fingerprint != expected_uscar_fingerprint) {
            close(fd);
            if (dh.model_geom_hash == expected_model_geom_hash || dh.uscar_fingerprint != 0ULL) {
                if (qw4_disk_unlink_file(dir_fd, ent->d_name) == 0) any_unlinked = 1;
            }
            continue;
        }
        if (dh.model_geom_hash != expected_model_geom_hash ||
            dh.snap_len != (uint64_t)expected_snap_len ||
            fsz64 > max_disk_bytes) {
            close(fd);
            continue;
        }

        const int is_pfx_v2 = (dh.version >= SCAR_QW4_DISK_PREFIX_VERSION_V2) ? 1 : 0;
        const int is_pfx_v3 = (dh.version == SCAR_QW4_DISK_PREFIX_VERSION_V3) ? 1 : 0;
        uint64_t key_bytes_u64 = scar_qw4_disk_prefix_key_bytes_u64(dh.version, dh.n_tokens);
        if (key_bytes_u64 == 0ULL || !scar_u64_fits_size_t(key_bytes_u64)) {
            close(fd);
            if (qw4_disk_unlink_file(dir_fd, ent->d_name) == 0) any_unlinked = 1;
            continue;
        }
        size_t tok_bytes = (size_t)dh.n_tokens * 4u;
        size_t key_bytes = (size_t)key_bytes_u64;
        uint8_t*  raw_key = (uint8_t*)malloc(key_bytes);
        uint32_t* toks    = (uint32_t*)malloc((size_t)dh.n_tokens * sizeof(uint32_t));
        uint8_t*  routes  = is_pfx_v2 ? (uint8_t*)malloc((size_t)dh.n_tokens) : NULL;
        uint32_t* tags    = is_pfx_v3 ? (uint32_t*)malloc((size_t)dh.n_tokens * sizeof(uint32_t)) : NULL;
        if (raw_key == NULL || toks == NULL || (is_pfx_v2 && routes == NULL) || (is_pfx_v3 && tags == NULL)) {
            /* Transient OOM: never delete a valid persisted file! */
            free(raw_key);
            free(toks);
            free(routes);
            free(tags);
            close(fd);
            continue;
        }
        if (scar_read_exact_fd(fd, raw_key, key_bytes) != 0 ||
            scar_crc32_compute(raw_key, key_bytes, 0u) != dh.tokens_crc32 ||
            scar_hash_bytes_fnv1a64(raw_key, key_bytes) != dh.tok_hash) {
            free(raw_key);
            free(toks);
            free(routes);
            free(tags);
            close(fd);
            if (qw4_disk_unlink_file(dir_fd, ent->d_name) == 0) any_unlinked = 1;
            continue;
        }
        close(fd);
        for (uint32_t ti = 0u; ti < dh.n_tokens; ++ti) {
            toks[ti] = scar_ld_le32(raw_key + (size_t)ti * 4u);
        }
        if (is_pfx_v2) {
            memcpy(routes, raw_key + tok_bytes, (size_t)dh.n_tokens);
        }
        if (is_pfx_v3) {
            const uint8_t* tag_src = raw_key + tok_bytes + (size_t)dh.n_tokens;
            for (uint32_t ti = 0u; ti < dh.n_tokens; ++ti) {
                tags[ti] = scar_ld_le32(tag_src + (size_t)ti * 4u);
            }
        }
        free(raw_key);

        /* Advance monotonic disk_file_seq ONLY after file is authenticated! */
        if (fseq > cache->disk_file_seq) cache->disk_file_seq = fseq;

        /* Deduplicate identical (tokens, route_ids, route_tags) prefix already indexed; keep newer sequence */
        int dup_slot = -1;
        for (uint32_t i = 0u; i < max_disk_entries; ++i) {
            Qw4DiskPrefixSlot* ds = &cache->disk_slots[i];
            if (ds->meta.occupied && ds->meta.n_tokens == dh.n_tokens && ds->meta.tok_hash == dh.tok_hash &&
                qw4_prefix_meta_matches_prefix(&ds->meta, toks, routes, tags, dh.n_tokens)) {
                dup_slot = (int)i;
                break;
            }
        }
        if (dup_slot >= 0) {
            uint64_t prev_seq = 0ULL;
            (void)qw4_disk_fname_valid(cache->disk_slots[dup_slot].fname, &prev_seq);
            if (fseq <= prev_seq) {
                free(toks);
                free(routes);
                free(tags);
                if (qw4_disk_unlink_file(dir_fd, ent->d_name) == 0) any_unlinked = 1;
                continue;
            }
            if (qw4_disk_unlink_file(dir_fd, cache->disk_slots[dup_slot].fname) == 0) any_unlinked = 1;
            qw4_disk_slot_free_meta(cache, &cache->disk_slots[dup_slot]);
        }

        size_t fsz = (size_t)fsz64;
        while (cache->disk_cur_bytes > cache->disk_max_bytes ||
               (uint64_t)fsz > cache->disk_max_bytes - cache->disk_cur_bytes) {
            if (qw4_disk_evict_lru_one(cache, NULL, NULL, NULL, 0u) != 0) break;
            any_unlinked = 1;
        }
        int target = -1;
        for (uint32_t i = 0u; i < max_disk_entries; ++i) {
            if (!cache->disk_slots[i].meta.occupied) { target = (int)i; break; }
        }
        if (target < 0) {
            if (qw4_disk_evict_lru_one(cache, NULL, NULL, NULL, 0u) == 0) {
                any_unlinked = 1;
                for (uint32_t i = 0u; i < max_disk_entries; ++i) {
                    if (!cache->disk_slots[i].meta.occupied) { target = (int)i; break; }
                }
            }
        }
        if (target < 0 || strlen(ent->d_name) >= sizeof(cache->disk_slots[target].fname)) {
            free(toks);
            free(routes);
            free(tags);
            continue;
        }

        Qw4DiskPrefixSlot* ds = &cache->disk_slots[target];
        ds->meta.occupied    = 1;
        ds->meta.is_root     = 0;
        ds->meta.tokens      = toks;
        ds->meta.route_ids   = routes;
        ds->meta.route_tags  = tags;
        ds->meta.n_tokens    = dh.n_tokens;
        ds->meta.tok_hash    = dh.tok_hash;
        ds->meta.uscar_epoch = cache->uscar_epoch;
        ds->meta.lru_tick    = ++cache->tick;
        ds->snap_len         = (size_t)dh.snap_len;
        ds->file_bytes       = fsz;
        memcpy(ds->fname, ent->d_name, strlen(ent->d_name) + 1u);
        cache->disk_cur_bytes += (uint64_t)fsz;
    }
    int scan_overflow = (scanned == qw4_disk_scan_cap && readdir(dp) != NULL) ? 1 : 0;
    closedir(dp);
    if (any_unlinked) (void)fsync(dir_fd);
    if (scan_overflow) {
        for (uint32_t i = 0u; i < max_disk_entries; ++i) {
            qw4_disk_slot_free_meta(cache, &cache->disk_slots[i]);
        }
        free(dslots);
        close(dir_fd);
        cache->disk_dir_fd             = -1;
        cache->disk_max_entries        = 0u;
        cache->disk_max_bytes          = 0ULL;
        cache->disk_cur_bytes          = 0ULL;
        cache->disk_expected_geom_hash = 0ULL;
        cache->disk_expected_uscar_fp  = 0ULL;
        cache->disk_expected_snap_len  = 0u;
        cache->disk_file_seq           = 0ULL;
        cache->disk_slots              = NULL;
        return -1;
    }
    return 0;
}

int scar_qw4_prefix_cache_attach_disk_dir(
    ScarQw4PrefixCache* cache,
    const char* dir_path,
    uint32_t max_disk_entries,
    uint64_t max_disk_bytes,
    uint64_t expected_model_geom_hash,
    uint64_t expected_uscar_fingerprint,
    size_t expected_snap_len
) {
    return scar_qw4_prefix_cache_attach_disk_dir_pinned(
        cache, dir_path, -1, max_disk_entries, max_disk_bytes,
        expected_model_geom_hash, expected_uscar_fingerprint, expected_snap_len);
}

int scar_qw4_prefix_cache_set_stride(ScarQw4PrefixCache* cache, uint32_t stride_tokens) {
    if (cache == NULL) return -1;
    if (stride_tokens != 0u &&
        (stride_tokens < SCAR_QW4_MIN_PREFIX_STRIDE || stride_tokens > SCAR_QW4_PREFIX_CACHE_MAX_TOKENS)) {
        return -1;
    }
    cache->checkpoint_stride = stride_tokens;
    return 0;
}

int scar_qw4_prefix_cache_get_stats(const ScarQw4PrefixCache* cache, ScarQw4PrefixCacheStats* out_stats) {
    if (cache == NULL || out_stats == NULL) return -1;
    memset(out_stats, 0, sizeof(*out_stats));
    uint32_t act = 0u;
    for (uint32_t i = 0u; i < cache->max_entries; ++i) {
        if (cache->slots[i].meta.occupied) act++;
    }
    uint32_t dact = 0u;
    for (uint32_t i = 0u; i < cache->disk_max_entries; ++i) {
        if (cache->disk_slots[i].meta.occupied) dact++;
    }
    out_stats->max_entries         = cache->max_entries;
    out_stats->active_entries      = act;
    out_stats->max_total_bytes     = cache->max_total_bytes;
    out_stats->cur_total_bytes     = cache->cur_total_bytes;
    out_stats->hits                = cache->hits;
    out_stats->misses              = cache->misses;
    out_stats->evictions           = cache->evictions;
    out_stats->uscar_epoch         = cache->uscar_epoch;
    out_stats->disk_max_entries    = cache->disk_max_entries;
    out_stats->disk_active_entries = dact;
    out_stats->disk_max_bytes      = cache->disk_max_bytes;
    out_stats->disk_cur_bytes      = cache->disk_cur_bytes;
    out_stats->disk_hits           = cache->disk_hits;
    out_stats->disk_evictions      = cache->disk_evictions;
    return 0;
}

/* Single-source exact-slot lookup over Qw4PrefixSlot / Qw4DiskPrefixSlot arrays (shared by RAM put, Disk put & mark_root). */
static int qw4_prefix_find_exact_slot(
    const void* slots,
    size_t stride,
    uint32_t count,
    uint64_t uscar_epoch,
    const uint32_t* tokens,
    const uint8_t* route_ids_opt,
    const uint32_t* route_tags_opt,
    uint32_t n_tokens,
    uint64_t th
) {
    if (slots == NULL || count == 0u || tokens == NULL || n_tokens == 0u) return -1;
    const uint8_t* base = (const uint8_t*)slots;
    for (uint32_t i = 0u; i < count; ++i) {
        const Qw4PrefixSlotMeta* m = (const Qw4PrefixSlotMeta*)(base + (size_t)i * stride);
        if (m->occupied && m->uscar_epoch == uscar_epoch &&
            m->n_tokens == n_tokens && m->tok_hash == th &&
            qw4_prefix_meta_matches_prefix(m, tokens, route_ids_opt, route_tags_opt, n_tokens)) {
            return (int)i;
        }
    }
    return -1;
}

static int qw4_prefix_cache_put_ram(
    ScarQw4PrefixCache* cache,
    const uint32_t* tokens,
    const uint8_t* route_ids_opt,
    const uint32_t* route_tags_opt,
    uint32_t n_tokens,
    uint64_t th,
    const uint8_t* snap_buf,
    size_t snap_len,
    int is_root,
    int* out_slot_opt
) {
    if (out_slot_opt != NULL) *out_slot_opt = -1;
    if (tokens == NULL || n_tokens == 0u || n_tokens > SCAR_QW4_PREFIX_CACHE_MAX_TOKENS) return -1;
    if (cache->max_entries == 0u || (uint64_t)snap_len > cache->max_total_bytes) return 0;

    int target = qw4_prefix_find_exact_slot(
        cache->slots, sizeof(Qw4PrefixSlot), cache->max_entries, cache->uscar_epoch,
        tokens, route_ids_opt, route_tags_opt, n_tokens, th);
    int prev_root = (target >= 0) ? cache->slots[target].meta.is_root : 0;
    if (target >= 0) {
        qw4_prefix_slot_free(cache, &cache->slots[target]);
    }

    while (cache->cur_total_bytes > cache->max_total_bytes ||
           (uint64_t)snap_len > cache->max_total_bytes - cache->cur_total_bytes) {
        int vic = qw4_prefix_pick_evict_victim(
            cache->slots, sizeof(Qw4PrefixSlot), cache->max_entries,
            cache->uscar_epoch, tokens, route_ids_opt, route_tags_opt, n_tokens);
        if (vic < 0) break;
        qw4_prefix_slot_free(cache, &cache->slots[vic]);
        cache->evictions++;
    }

    if (target < 0) {
        for (uint32_t i = 0u; i < cache->max_entries; ++i) {
            if (!cache->slots[i].meta.occupied) { target = (int)i; break; }
        }
    }
    if (target < 0) {
        target = qw4_prefix_pick_evict_victim(
            cache->slots, sizeof(Qw4PrefixSlot), cache->max_entries,
            cache->uscar_epoch, tokens, route_ids_opt, route_tags_opt, n_tokens);
        if (target >= 0 && cache->slots[target].meta.occupied) {
            qw4_prefix_slot_free(cache, &cache->slots[target]);
            cache->evictions++;
        }
    }
    if (target < 0) return -1;

    uint32_t* tcopy = (uint32_t*)malloc((size_t)n_tokens * sizeof(uint32_t));
    uint8_t*  rcopy = (route_ids_opt != NULL) ? (uint8_t*)malloc((size_t)n_tokens) : NULL;
    uint32_t* gcopy = (route_tags_opt != NULL) ? (uint32_t*)malloc((size_t)n_tokens * sizeof(uint32_t)) : NULL;
    uint8_t*  scopy = (uint8_t*)malloc(snap_len);
    if (tcopy == NULL || (route_ids_opt != NULL && rcopy == NULL) ||
        (route_tags_opt != NULL && gcopy == NULL) || scopy == NULL) {
        free(tcopy);
        free(rcopy);
        free(gcopy);
        free(scopy);
        return -1;
    }
    memcpy(tcopy, tokens, (size_t)n_tokens * sizeof(uint32_t));
    if (rcopy != NULL) memcpy(rcopy, route_ids_opt, (size_t)n_tokens);
    if (gcopy != NULL) memcpy(gcopy, route_tags_opt, (size_t)n_tokens * sizeof(uint32_t));
    memcpy(scopy, snap_buf, snap_len);

    Qw4PrefixSlot* dst = &cache->slots[target];
    dst->meta.occupied    = 1;
    dst->meta.is_root     = (is_root || prev_root) ? 1 : 0;
    dst->meta.tokens      = tcopy;
    dst->meta.route_ids   = rcopy;
    dst->meta.route_tags  = gcopy;
    dst->meta.n_tokens    = n_tokens;
    dst->meta.tok_hash    = th;
    dst->meta.uscar_epoch = cache->uscar_epoch;
    dst->meta.lru_tick    = ++cache->tick;
    dst->snap_buf         = scopy;
    dst->snap_len         = snap_len;
    cache->cur_total_bytes += (uint64_t)snap_len;
    if (out_slot_opt != NULL) *out_slot_opt = target;
    return 0;
}

static int qw4_prefix_cache_put_disk(
    ScarQw4PrefixCache* cache,
    const uint32_t* tokens,
    const uint8_t* route_ids_opt,
    const uint32_t* route_tags_opt,
    uint32_t n_tokens,
    uint64_t th,
    const uint8_t* snap_buf,
    size_t snap_len,
    int is_root
) {
    if (cache->disk_dir_fd < 0 || cache->disk_max_entries == 0u || cache->disk_max_bytes == 0ULL) return 0;
    if (cache->disk_file_seq >= qw4_disk_file_seq_max) return 0;
    if (snap_len != cache->disk_expected_snap_len) return 0;
    size_t total_disk = scar_qw4_disk_prefix_calc_total_bytes_ex(
        n_tokens, route_ids_opt != NULL ? 1 : 0, route_tags_opt != NULL ? 1 : 0, snap_len);
    if (total_disk == 0u || total_disk <= snap_len || (uint64_t)total_disk > cache->disk_max_bytes) return 0;

    int existing_idx = qw4_prefix_find_exact_slot(
        cache->disk_slots, sizeof(Qw4DiskPrefixSlot), cache->disk_max_entries, cache->uscar_epoch,
        tokens, route_ids_opt, route_tags_opt, n_tokens, th);

    /* Wave 2H-1 zero-copy streaming SCARQW4P: allocate ONLY the tiny preamble (<~1 MiB), never duplicate snap_buf! */
    const size_t preamble_len = total_disk - snap_len;
    uint8_t* preamble = (uint8_t*)malloc(preamble_len);
    if (preamble == NULL) return 0;
    size_t got_pre = 0u;
    ScarQw4DiskPrefixHeaderV1 dh;
    if (scar_qw4_disk_prefix_prepare_preamble_ex(
            tokens, route_ids_opt, route_tags_opt, n_tokens, snap_buf, snap_len,
            cache->disk_expected_uscar_fp, preamble, preamble_len, &got_pre, &dh) != 0 ||
        got_pre != preamble_len ||
        dh.model_geom_hash != cache->disk_expected_geom_hash) {
        scar_secure_zero_mem(preamble, preamble_len);
        free(preamble);
        return 0;
    }

    /* In-place atomic replacement when exact same (tokens, route_ids, route_tags, uscar_epoch) already exists on disk! */
    if (existing_idx >= 0) {
        int ok = 0;
        Qw4DiskPrefixSlot* ds = &cache->disk_slots[existing_idx];
        uint64_t seq = ++cache->disk_file_seq;
        char fname[80];
        int fn = snprintf(fname, sizeof(fname), "pfx_%016llx_%u_%llu.qw4pfx",
                          (unsigned long long)th, n_tokens, (unsigned long long)seq);
        if (fn > 0 && (size_t)fn < sizeof(fname) &&
            qw4_disk_write_file_atomic_parts(cache->disk_dir_fd, fname, seq, preamble, preamble_len, snap_buf, snap_len) == 0) {
            char old_fname[80];
            memcpy(old_fname, ds->fname, sizeof(old_fname));
            if (cache->disk_cur_bytes >= (uint64_t)ds->file_bytes) {
                cache->disk_cur_bytes -= (uint64_t)ds->file_bytes;
            } else {
                cache->disk_cur_bytes = 0ULL;
            }
            if (is_root) ds->meta.is_root = 1;
            ds->snap_len      = snap_len;
            ds->file_bytes    = total_disk;
            ds->meta.lru_tick = ++cache->tick;
            memcpy(ds->fname, fname, (size_t)fn + 1u);
            cache->disk_cur_bytes += (uint64_t)total_disk;
            if (strcmp(old_fname, fname) != 0) {
                (void)qw4_disk_unlink_file(cache->disk_dir_fd, old_fname);
            }
            ok = 1;
        }
        scar_secure_zero_mem(preamble, preamble_len);
        free(preamble);
        return ok;
    }

    while (cache->disk_cur_bytes > cache->disk_max_bytes ||
           (uint64_t)total_disk > cache->disk_max_bytes - cache->disk_cur_bytes) {
        if (qw4_disk_evict_lru_one(cache, tokens, route_ids_opt, route_tags_opt, n_tokens) != 0) break;
    }
    int target = -1;
    for (uint32_t i = 0u; i < cache->disk_max_entries; ++i) {
        if (!cache->disk_slots[i].meta.occupied) { target = (int)i; break; }
    }
    if (target < 0) {
        if (qw4_disk_evict_lru_one(cache, tokens, route_ids_opt, route_tags_opt, n_tokens) == 0) {
            for (uint32_t i = 0u; i < cache->disk_max_entries; ++i) {
                if (!cache->disk_slots[i].meta.occupied) { target = (int)i; break; }
            }
        }
    }
    if (target < 0) {
        scar_secure_zero_mem(preamble, preamble_len);
        free(preamble);
        return 0;
    }

    uint64_t seq = ++cache->disk_file_seq;
    char fname[80];
    int fn = snprintf(fname, sizeof(fname), "pfx_%016llx_%u_%llu.qw4pfx",
                      (unsigned long long)th, n_tokens, (unsigned long long)seq);
    if (fn <= 0 || (size_t)fn >= sizeof(fname)) {
        scar_secure_zero_mem(preamble, preamble_len);
        free(preamble);
        return 0;
    }
    uint32_t* tcopy = (uint32_t*)malloc((size_t)n_tokens * sizeof(uint32_t));
    uint8_t*  rcopy = (route_ids_opt != NULL) ? (uint8_t*)malloc((size_t)n_tokens) : NULL;
    uint32_t* gcopy = (route_tags_opt != NULL) ? (uint32_t*)malloc((size_t)n_tokens * sizeof(uint32_t)) : NULL;
    if (tcopy == NULL || (route_ids_opt != NULL && rcopy == NULL) ||
        (route_tags_opt != NULL && gcopy == NULL)) {
        free(tcopy);
        free(rcopy);
        free(gcopy);
        scar_secure_zero_mem(preamble, preamble_len);
        free(preamble);
        return 0;
    }
    memcpy(tcopy, tokens, (size_t)n_tokens * sizeof(uint32_t));
    if (rcopy != NULL) memcpy(rcopy, route_ids_opt, (size_t)n_tokens);
    if (gcopy != NULL) memcpy(gcopy, route_tags_opt, (size_t)n_tokens * sizeof(uint32_t));

    if (qw4_disk_write_file_atomic_parts(cache->disk_dir_fd, fname, seq, preamble, preamble_len, snap_buf, snap_len) != 0) {
        free(tcopy);
        free(rcopy);
        free(gcopy);
        scar_secure_zero_mem(preamble, preamble_len);
        free(preamble);
        return 0;
    }
    scar_secure_zero_mem(preamble, preamble_len);
    free(preamble);

    Qw4DiskPrefixSlot* ds = &cache->disk_slots[target];
    ds->meta.occupied    = 1;
    ds->meta.is_root     = is_root ? 1 : 0;
    ds->meta.tokens      = tcopy;
    ds->meta.route_ids   = rcopy;
    ds->meta.route_tags  = gcopy;
    ds->meta.n_tokens    = n_tokens;
    ds->meta.tok_hash    = th;
    ds->meta.uscar_epoch = cache->uscar_epoch;
    ds->meta.lru_tick    = ++cache->tick;
    ds->snap_len         = snap_len;
    ds->file_bytes       = total_disk;
    memcpy(ds->fname, fname, (size_t)fn + 1u);
    cache->disk_cur_bytes += (uint64_t)total_disk;
    return 1;
}

static int qw4_validate_snap_route_pairing(
    const uint8_t* snap_buf,
    size_t snap_len,
    const uint8_t* route_ids_opt,
    const uint32_t* route_tags_opt,
    uint32_t n_tokens
) {
    if (snap_buf == NULL || snap_len < (size_t)SCAR_QW4_STATE_DESCS_OFFSET) return -1;
    ScarQw4StateHeaderV1 sh;
    memcpy(&sh, snap_buf, sizeof(sh));
    if (memcmp(sh.magic, SCAR_QW4_STATE_MAGIC, 8u) != 0) return -1;
    if (sh.version != SCAR_QW4_STATE_VERSION_V2) return -1;
    if ((sh.flags & ~SCAR_QW4_STATE_FLAG_V2_ACTIVE_MASK) != 0u ||
        (sh.flags & SCAR_QW4_STATE_FLAG_BIORTH_SLIM) == 0u ||
        (uint64_t)sh.reserved[1] != SCAR_QW4_STATE_DESCS_OFFSET) {
        return -1;
    }
    uint32_t nb   = scar_qw4_state_v2_num_banks(sh.reserved[0]);
    uint32_t pers = scar_qw4_state_v2_persisted_slots(sh.reserved[0]);
    uint32_t kb   = scar_qw4_state_v2_biorth_buckets(sh.reserved[0]);
    if (nb == 0u || nb > SCAR_QW4_MAX_RING_BANKS ||
        !scar_core_qw4_biorth_geom_valid(sh.biorth_slots, kb, SCAR_QW4_MAX_BIORTH_TOTAL_SLOTS)) {
        return -1;
    }
    if (snap_len < (size_t)SCAR_QW4_STATE_DESCS_OFFSET + (size_t)nb * sizeof(ScarQw4RingBankSpec)) return -1;
    ScarQw4RingBankSpec banks[SCAR_QW4_MAX_RING_BANKS];
    memcpy(banks, snap_buf + (size_t)SCAR_QW4_STATE_DESCS_OFFSET, (size_t)nb * sizeof(ScarQw4RingBankSpec));
    uint32_t calc_pers = 0u;
    if (scar_qw4_validate_ring_banks(banks, nb, sh.ring_len, sh.sink_len,
                                     SCAR_QW4_BANK_ACTIVE_MASK, &calc_pers, NULL, NULL) != 0 ||
        calc_pers != pers) {
        return -1;
    }
    const int hdr_el      = ((sh.flags & SCAR_QW4_STATE_FLAG_RING_ELASTIC) != 0u) ? 1 : 0;
    const int any_el      = scar_qw4_banks_have_flag(banks, nb, SCAR_QW4_BANK_ELASTIC);
    const int hdr_has_tag = ((sh.flags & SCAR_QW4_STATE_FLAG_HAS_RING_TAG) != 0u) ? 1 : 0;
    const int has_sup     = scar_qw4_banks_have_supersede(banks, nb);
    if (hdr_el != any_el || hdr_has_tag != has_sup) return -1;
    if ((route_tags_opt != NULL ? 1 : 0) != hdr_has_tag) return -1;
    return scar_qw4_validate_route_ids_ex(route_ids_opt, route_tags_opt, n_tokens, nb, (nb >= 2u) ? banks : NULL);
}

int scar_qw4_prefix_cache_put_routed(
    ScarQw4PrefixCache* cache,
    const uint32_t* tokens,
    const uint8_t* route_ids_opt,
    const uint32_t* route_tags_opt,
    uint32_t n_tokens,
    const uint8_t* snap_buf,
    size_t snap_len
) {
    if (cache == NULL || tokens == NULL || snap_buf == NULL) return -1;
    if (cache->max_entries == 0u && cache->disk_dir_fd < 0) return -1;
    if (n_tokens == 0u || n_tokens > SCAR_QW4_PREFIX_CACHE_MAX_TOKENS || snap_len == 0u) return -1;
    if (qw4_validate_snap_route_pairing(snap_buf, snap_len, route_ids_opt, route_tags_opt, n_tokens) != 0) return -1;

    uint64_t th = qw4_prefix_hash_key(tokens, route_ids_opt, route_tags_opt, n_tokens);
    int rc = qw4_prefix_cache_put_ram(
        cache, tokens, route_ids_opt, route_tags_opt, n_tokens, th, snap_buf, snap_len, 0, NULL);
    (void)qw4_prefix_cache_put_disk(
        cache, tokens, route_ids_opt, route_tags_opt, n_tokens, th, snap_buf, snap_len, 0);
    return rc;
}

int scar_qw4_prefix_cache_put(
    ScarQw4PrefixCache* cache,
    const uint32_t* tokens,
    uint32_t n_tokens,
    const uint8_t* snap_buf,
    size_t snap_len
) {
    return scar_qw4_prefix_cache_put_routed(cache, tokens, NULL, NULL, n_tokens, snap_buf, snap_len);
}

/* Returns 0 on verified load, -1 on on-disk corruption/mismatch, -2 on transient malloc OOM. */
static int qw4_disk_load_validated_slot(
    ScarQw4PrefixCache* cache,
    const Qw4DiskPrefixSlot* ds,
    const uint32_t* query_tokens,
    const uint8_t* query_route_ids_opt,
    const uint32_t* query_route_tags_opt,
    uint8_t** out_snap_copy,
    size_t* out_snap_len
) {
    *out_snap_copy = NULL;
    *out_snap_len  = 0u;
    if (cache->disk_dir_fd < 0 || !ds->meta.occupied) return -1;
    if (query_route_tags_opt != NULL && query_route_ids_opt == NULL) return -1;
    const uint32_t want_pver = (query_route_tags_opt != NULL) ? SCAR_QW4_DISK_PREFIX_VERSION_V3
                             : ((query_route_ids_opt != NULL) ? SCAR_QW4_DISK_PREFIX_VERSION_V2
                                                              : SCAR_QW4_DISK_PREFIX_VERSION);
    uint64_t fsz64 = 0ULL;
    int fd = scar_open_regular_nofollow_at_fd(cache->disk_dir_fd, ds->fname, 1, &fsz64);
    if (fd < 0) return -1;
    if (fsz64 != (uint64_t)ds->file_bytes) {
        close(fd);
        return -1;
    }
    uint8_t* raw = (uint8_t*)malloc(ds->file_bytes);
    if (raw == NULL) {
        close(fd);
        return -2;
    }
    if (scar_read_exact_fd(fd, raw, ds->file_bytes) != 0) {
        scar_secure_zero_mem(raw, ds->file_bytes);
        free(raw);
        close(fd);
        return -1;
    }
    int eof_ok = scar_verify_eof_fd(fd);
    close(fd);
    if (eof_ok != 0) {
        scar_secure_zero_mem(raw, ds->file_bytes);
        free(raw);
        return -1;
    }

    ScarQw4DiskPrefixHeaderV1 dh;
    ScarQw4StateHeaderV1 sh;
    if (scar_qw4_disk_prefix_validate_buf(raw, ds->file_bytes, 1, &dh, &sh) != 0 ||
        dh.version != want_pver ||
        scar_qw4_disk_prefix_expected_version(&sh) != want_pver ||
        dh.n_tokens != ds->meta.n_tokens ||
        dh.snap_len != (uint64_t)ds->snap_len ||
        dh.model_geom_hash != cache->disk_expected_geom_hash ||
        dh.uscar_fingerprint != cache->disk_expected_uscar_fp) {
        scar_secure_zero_mem(raw, ds->file_bytes);
        free(raw);
        return -1;
    }
    /* Exact element-by-element token + route_ids + route_tags equality (Law 8 alignment-safe & collision-proof!) */
    const uint8_t* tok_ptr = raw + sizeof(ScarQw4DiskPrefixHeaderV1);
    for (uint32_t i = 0u; i < dh.n_tokens; ++i) {
        if (scar_ld_le32(tok_ptr + (size_t)i * 4u) != query_tokens[i]) {
            scar_secure_zero_mem(raw, ds->file_bytes);
            free(raw);
            return -1;
        }
    }
    if (query_route_ids_opt != NULL &&
        memcmp(tok_ptr + (size_t)dh.n_tokens * 4u, query_route_ids_opt, (size_t)dh.n_tokens) != 0) {
        scar_secure_zero_mem(raw, ds->file_bytes);
        free(raw);
        return -1;
    }
    if (query_route_tags_opt != NULL) {
        const uint8_t* tag_ptr = tok_ptr + (size_t)dh.n_tokens * 5u;
        for (uint32_t i = 0u; i < dh.n_tokens; ++i) {
            if (scar_ld_le32(tag_ptr + (size_t)i * 4u) != query_route_tags_opt[i]) {
                scar_secure_zero_mem(raw, ds->file_bytes);
                free(raw);
                return -1;
            }
        }
    }

    uint8_t* snap = (uint8_t*)malloc((size_t)dh.snap_len);
    if (snap == NULL) {
        scar_secure_zero_mem(raw, ds->file_bytes);
        free(raw);
        return -2;
    }
    memcpy(snap, raw + (size_t)dh.snap_offset, (size_t)dh.snap_len);
    scar_secure_zero_mem(raw, ds->file_bytes);
    free(raw);
    *out_snap_copy = snap;
    *out_snap_len  = (size_t)dh.snap_len;
    return 0;
}

static uint32_t qw4_prefix_cache_find_longest_internal(
    ScarQw4PrefixCache* cache,
    const uint32_t* query_tokens,
    const uint8_t* query_route_ids_opt,
    const uint32_t* query_route_tags_opt,
    uint32_t query_len,
    int count_stats,
    const uint8_t** out_snap_ptr,
    size_t* out_snap_len
) {
    if (out_snap_ptr != NULL) *out_snap_ptr = NULL;
    if (out_snap_len != NULL) *out_snap_len = 0u;
    if (cache != NULL) qw4_prefix_clear_borrow(cache);
    if (cache == NULL || query_tokens == NULL || query_len <= 1u) {
        if (cache != NULL && count_stats) cache->misses++;
        return 0u;
    }

    for (;;) {
        int best_ram_idx = -1;
        uint32_t best_ram_len = 0u;
        for (uint32_t i = 0u; i < cache->max_entries; ++i) {
            const Qw4PrefixSlot* s = &cache->slots[i];
            if (!s->meta.occupied || s->meta.uscar_epoch != cache->uscar_epoch ||
                s->meta.n_tokens == 0u || s->meta.n_tokens >= query_len || s->meta.n_tokens <= best_ram_len) {
                continue;
            }
            if (qw4_prefix_meta_matches_prefix(
                    &s->meta, query_tokens, query_route_ids_opt, query_route_tags_opt, s->meta.n_tokens)) {
                best_ram_len = s->meta.n_tokens;
                best_ram_idx = (int)i;
            }
        }

        int best_disk_idx = -1;
        uint32_t best_disk_len = 0u;
        if (cache->disk_dir_fd >= 0 && cache->disk_slots != NULL) {
            for (uint32_t i = 0u; i < cache->disk_max_entries; ++i) {
                const Qw4DiskPrefixSlot* ds = &cache->disk_slots[i];
                if (!ds->meta.occupied || ds->meta.uscar_epoch != cache->uscar_epoch ||
                    ds->meta.n_tokens == 0u || ds->meta.n_tokens >= query_len || ds->meta.n_tokens <= best_disk_len) {
                    continue;
                }
                if (qw4_prefix_meta_matches_prefix(
                        &ds->meta, query_tokens, query_route_ids_opt, query_route_tags_opt, ds->meta.n_tokens)) {
                    best_disk_len = ds->meta.n_tokens;
                    best_disk_idx = (int)i;
                }
            }
        }

        if (best_disk_idx >= 0 && best_disk_len > best_ram_len) {
            Qw4DiskPrefixSlot* ds = &cache->disk_slots[best_disk_idx];
            uint8_t* snap = NULL;
            size_t snap_len = 0u;
            int lrc = qw4_disk_load_validated_slot(
                cache, ds, query_tokens, query_route_ids_opt, query_route_tags_opt, &snap, &snap_len);
            if (lrc == 0 && snap != NULL) {
                if (count_stats) {
                    cache->hits++;
                    cache->disk_hits++;
                }
                ds->meta.lru_tick = ++cache->tick;
                /* Promote cleanly into RAM slot if RAM budget permits (no duplicate buffers!) */
                int ram_slot = -1;
                if (cache->max_entries > 0u && (uint64_t)snap_len <= cache->max_total_bytes &&
                    qw4_prefix_cache_put_ram(cache, query_tokens, query_route_ids_opt, query_route_tags_opt,
                                             best_disk_len, ds->meta.tok_hash, snap, snap_len,
                                             ds->meta.is_root, &ram_slot) == 0 &&
                    ram_slot >= 0) {
                    scar_secure_zero_mem(snap, snap_len);
                    free(snap);
                    if (out_snap_ptr != NULL) *out_snap_ptr = cache->slots[ram_slot].snap_buf;
                    if (out_snap_len != NULL) *out_snap_len = cache->slots[ram_slot].snap_len;
                    return best_disk_len;
                }
                /* Disk-only mode (max_entries == 0 or snap > max_total_bytes): borrow until next cache call */
                cache->disk_borrow_buf = snap;
                cache->disk_borrow_len = snap_len;
                if (out_snap_ptr != NULL) *out_snap_ptr = snap;
                if (out_snap_len != NULL) *out_snap_len = snap_len;
                return best_disk_len;
            }
            if (lrc == -1) {
                /* Corrupt/tampered/removed on disk: unlink bad file & retry next-longest valid prefix! */
                (void)qw4_disk_unlink_file(cache->disk_dir_fd, ds->fname);
                qw4_disk_slot_free_meta(cache, ds);
                continue;
            }
            /* lrc == -2 (transient OOM): preserve valid persisted file and fall back to RAM/miss */
        }

        if (best_ram_idx >= 0) {
            if (count_stats) cache->hits++;
            cache->slots[best_ram_idx].meta.lru_tick = ++cache->tick;
            if (out_snap_ptr != NULL) *out_snap_ptr = cache->slots[best_ram_idx].snap_buf;
            if (out_snap_len != NULL) *out_snap_len = cache->slots[best_ram_idx].snap_len;
            return best_ram_len;
        }

        if (count_stats) cache->misses++;
        return 0u;
    }
}

uint32_t scar_qw4_prefix_cache_find_longest_routed(
    ScarQw4PrefixCache* cache,
    const uint32_t* query_tokens,
    const uint8_t* query_route_ids_opt,
    const uint32_t* query_route_tags_opt,
    uint32_t query_len,
    const uint8_t** out_snap_ptr,
    size_t* out_snap_len
) {
    return qw4_prefix_cache_find_longest_internal(
        cache, query_tokens, query_route_ids_opt, query_route_tags_opt, query_len, 1, out_snap_ptr, out_snap_len);
}

uint32_t scar_qw4_prefix_cache_find_longest(
    ScarQw4PrefixCache* cache,
    const uint32_t* query_tokens,
    uint32_t query_len,
    const uint8_t** out_snap_ptr,
    size_t* out_snap_len
) {
    return qw4_prefix_cache_find_longest_internal(
        cache, query_tokens, NULL, NULL, query_len, 1, out_snap_ptr, out_snap_len);
}

static int qw4_cache_snapshot_fits(
    const ScarQw4BackendOps* ops,
    const ScarQw4PrefixCache* cache,
    uint32_t prefix_len,
    int has_routes,
    int has_tags,
    int disk_only,
    size_t* out_sz
) {
    if (out_sz != NULL) *out_sz = 0u;
    if (ops == NULL || cache == NULL || prefix_len == 0u ||
        prefix_len > SCAR_QW4_PREFIX_CACHE_MAX_TOKENS) {
        return 0;
    }
    if ((disk_only || cache->max_entries == 0u) && cache->disk_dir_fd < 0) return 0;
    size_t sz = ops->state_snapshot_bytes(ops->ctx);
    if (sz == 0u) return 0;
    int fits_ram = (!disk_only && cache->max_entries > 0u && (uint64_t)sz <= cache->max_total_bytes) ? 1 : 0;
    size_t d_sz  = (cache->disk_dir_fd >= 0 && sz == cache->disk_expected_snap_len)
                 ? scar_qw4_disk_prefix_calc_total_bytes_ex(prefix_len, has_routes, has_tags, sz) : 0u;
    int fits_disk = (cache->disk_dir_fd >= 0 && cache->disk_max_entries > 0u &&
                     d_sz > 0u && (uint64_t)d_sz <= cache->disk_max_bytes) ? 1 : 0;
    if (!fits_ram && !fits_disk) return 0;
    if (out_sz != NULL) *out_sz = sz;
    return 1;
}

static int qw4_cache_capture_snapshot(
    const ScarQw4BackendOps* ops,
    ScarQw4PrefixCache* cache,
    const uint32_t* tokens,
    const uint8_t* route_ids_opt,
    const uint32_t* route_tags_opt,
    uint32_t prefix_len,
    int is_root,
    int disk_only
) {
    size_t sz = 0u;
    if (!qw4_cache_snapshot_fits(ops, cache, prefix_len,
                                 route_ids_opt != NULL ? 1 : 0,
                                 route_tags_opt != NULL ? 1 : 0, disk_only, &sz)) return 0;
    uint8_t* tmp = (uint8_t*)malloc(sz);
    if (tmp == NULL) return 0;
    int stored = 0;
    size_t written = 0u;
    if (ops->save_state_mem(ops->ctx, tmp, sz, &written) == 0 && written == sz &&
        written >= (size_t)SCAR_QW4_STATE_DESCS_OFFSET &&
        qw4_validate_snap_route_pairing(tmp, written, route_ids_opt, route_tags_opt, prefix_len) == 0) {
        ScarQw4StateHeaderV1 sh;
        memcpy(&sh, tmp, sizeof(sh));
        if (sh.step_idx == (uint64_t)prefix_len) {
            uint64_t th = qw4_prefix_hash_key(tokens, route_ids_opt, route_tags_opt, prefix_len);
            int ram_ok = 0;
            if (!disk_only) {
                int ram_slot = -1;
                ram_ok = (qw4_prefix_cache_put_ram(cache, tokens, route_ids_opt, route_tags_opt,
                                                   prefix_len, th, tmp, written, is_root, &ram_slot) == 0 &&
                          ram_slot >= 0) ? 1 : 0;
            }
            int disk_ok = qw4_prefix_cache_put_disk(cache, tokens, route_ids_opt, route_tags_opt,
                                                    prefix_len, th, tmp, written, is_root);
            stored = (ram_ok || disk_ok) ? 1 : 0;
        }
    }
    scar_secure_zero_mem(tmp, sz);
    free(tmp);
    return stored;
}

/* Single-source atomic ChatML special-token barrier check (<|im_start|> or <|im_end|>). */
static int qw4_bpe_is_barrier_token(
    const ScarBpeView* bpe,
    uint32_t tok_id,
    int* out_is_im_start_opt,
    const uint8_t** out_ptr_opt,
    uint32_t* out_len_opt
) {
    if (out_is_im_start_opt != NULL) *out_is_im_start_opt = 0;
    if (out_ptr_opt != NULL) *out_ptr_opt = NULL;
    if (out_len_opt != NULL) *out_len_opt = 0u;
    if (bpe == NULL) return 0;
    const uint8_t* np = NULL;
    uint32_t nlen = 0u;
    if (scar_bpe_token_bytes(bpe, tok_id, &np, &nlen) != 0 || np == NULL) return 0;
    const size_t ims_len = sizeof(QW4_CHATML_IM_START) - 1u;
    const size_t ime_len = sizeof(QW4_CHATML_IM_END) - 1u;
    if ((size_t)nlen == ims_len && memcmp(np, QW4_CHATML_IM_START, ims_len) == 0) {
        if (out_is_im_start_opt != NULL) *out_is_im_start_opt = 1;
        if (out_ptr_opt != NULL) *out_ptr_opt = np;
        if (out_len_opt != NULL) *out_len_opt = nlen;
        return 1;
    }
    if ((size_t)nlen == ime_len && memcmp(np, QW4_CHATML_IM_END, ime_len) == 0) {
        if (out_ptr_opt != NULL) *out_ptr_opt = np;
        if (out_len_opt != NULL) *out_len_opt = nlen;
        return 1;
    }
    return 0;
}

uint32_t scar_qw4_resolve_prefix_token_len(
    const ScarBpeView* bpe,
    const char* prompt,
    size_t prompt_len,
    const uint32_t* ptoks,
    uint32_t n_toks,
    size_t boundary_bytes
) {
    if (bpe == NULL || prompt == NULL || ptoks == NULL || n_toks <= 1u ||
        boundary_bytes == 0u || boundary_bytes >= prompt_len) {
        return 0u;
    }
    /* Fast O(k) barrier path: valid ONLY if prefix bytes match verbatim AND ptoks[k] is an atomic special-token barrier
     * (<|im_start|> or <|im_end|>) that also matches prompt[boundary_bytes..], guaranteeing zero cross-boundary BPE merges! */
    size_t acc = 0u;
    int fast_ok = 1;
    uint32_t k = 0u;
    while (k < n_toks && acc < boundary_bytes) {
        const uint8_t* tp = NULL;
        uint32_t tlen = 0u;
        if (scar_bpe_token_bytes(bpe, ptoks[k], &tp, &tlen) != 0 || tp == NULL || tlen == 0u ||
            (size_t)tlen > boundary_bytes - acc || memcmp(prompt + acc, tp, (size_t)tlen) != 0) {
            fast_ok = 0;
            break;
        }
        acc += (size_t)tlen;
        k++;
    }
    if (fast_ok && acc == boundary_bytes && k > 0u && k < n_toks) {
        const uint8_t* np = NULL;
        uint32_t nlen = 0u;
        if (qw4_bpe_is_barrier_token(bpe, ptoks[k], NULL, &np, &nlen) &&
            (size_t)nlen <= prompt_len - acc &&
            memcmp(prompt + acc, np, (size_t)nlen) == 0) {
            return k;
        }
    }
    /* Exact fallback: single-pass bounded re-encode of prompt[0..boundary_bytes) and memcmp against ptoks */
    if (n_toks <= 1u) return 0u;
    uint32_t* sp_ids = NULL;
    size_t sp_sz = 0u;
    if (scar_bpe_encode_alloc_capped(
            bpe, (const uint8_t*)prompt, boundary_bytes, (size_t)(n_toks - 1u), &sp_ids, &sp_sz) != 0) {
        return 0u;
    }
    uint32_t res = 0u;
    if (sp_sz > 0u && sp_sz < (size_t)n_toks &&
        memcmp(sp_ids, ptoks, sp_sz * sizeof(uint32_t)) == 0) {
        res = (uint32_t)sp_sz;
    }
    free(sp_ids);
    return res;
}

static void qw4_prefix_cache_mark_root_in_array(
    void* slots,
    size_t stride,
    uint32_t count,
    uint64_t uscar_epoch,
    const uint32_t* tokens,
    const uint8_t* route_ids_opt,
    const uint32_t* route_tags_opt,
    uint32_t n_tokens,
    uint64_t th,
    uint64_t* io_tick
) {
    int idx = qw4_prefix_find_exact_slot(
        slots, stride, count, uscar_epoch, tokens, route_ids_opt, route_tags_opt, n_tokens, th);
    if (idx >= 0) {
        Qw4PrefixSlotMeta* m = (Qw4PrefixSlotMeta*)((uint8_t*)slots + (size_t)idx * stride);
        m->is_root = 1;
        if (io_tick != NULL) m->lru_tick = ++(*io_tick);
    }
}

static void qw4_prefix_cache_mark_root(
    ScarQw4PrefixCache* cache,
    const uint32_t* tokens,
    const uint8_t* route_ids_opt,
    const uint32_t* route_tags_opt,
    uint32_t n_tokens
) {
    if (cache == NULL || tokens == NULL || n_tokens == 0u || n_tokens > SCAR_QW4_PREFIX_CACHE_MAX_TOKENS) return;
    uint64_t th = qw4_prefix_hash_key(tokens, route_ids_opt, route_tags_opt, n_tokens);
    qw4_prefix_cache_mark_root_in_array(cache->slots, sizeof(Qw4PrefixSlot), cache->max_entries,
                                        cache->uscar_epoch, tokens, route_ids_opt, route_tags_opt,
                                        n_tokens, th, &cache->tick);
    if (cache->disk_dir_fd >= 0 && cache->disk_slots != NULL) {
        qw4_prefix_cache_mark_root_in_array(cache->disk_slots, sizeof(Qw4DiskPrefixSlot), cache->disk_max_entries,
                                            cache->uscar_epoch, tokens, route_ids_opt, route_tags_opt,
                                            n_tokens, th, &cache->tick);
    }
}

/* Wave 2D-2 DRY: Single-source route boundary executor shared by intermediate runs AND final token n_tokens - 1. */
static int qw4_apply_route_boundary(
    const ScarQw4BackendOps* ops,
    const ScarQw4ModelInfo* info,
    uint8_t route_byte,
    uint32_t tag,
    uint32_t* io_dirty_tag_mask,
    uint8_t* out_bank
) {
    uint8_t bank = (uint8_t)(route_byte & SCAR_QW4_ROUTE_BANK_MASK);
    *out_bank = bank;
    if ((route_byte & SCAR_QW4_ROUTE_CLEAR_BEFORE) != 0u) {
        if (ops->bank_clear_mask == NULL || ops->bank_clear_mask(ops->ctx, 1u << bank) != 0) return -1;
        if (io_dirty_tag_mask != NULL) *io_dirty_tag_mask &= ~(1u << bank);
    }
    int is_sup = (info != NULL && (uint32_t)bank < info->num_ring_banks &&
                  (info->ring_banks[bank].policy_flags & SCAR_QW4_BANK_SUPERSEDE) != 0u) ? 1 : 0;
    int sup_before = ((route_byte & SCAR_QW4_ROUTE_SUPERSEDE_BEFORE) != 0u) ? 1 : 0;
    if (is_sup) {
        int was_dirty = (io_dirty_tag_mask != NULL && ((*io_dirty_tag_mask & (1u << bank)) != 0u)) ? 1 : 0;
        if (sup_before != 0 || tag != 0u || was_dirty != 0) {
            if (ops->bank_set_tag == NULL || ops->bank_set_tag(ops->ctx, (uint32_t)bank, tag, sup_before) != 0) {
                return -1;
            }
            if (io_dirty_tag_mask != NULL) {
                if (tag != 0u) *io_dirty_tag_mask |= (1u << bank);
                else           *io_dirty_tag_mask &= ~(1u << bank);
            }
        }
    }
    return 0;
}

static void qw4_clear_dirty_bank_tags(const ScarQw4BackendOps* ops, uint32_t* io_dirty_tag_mask) {
    if (ops == NULL || ops->bank_set_tag == NULL || io_dirty_tag_mask == NULL || *io_dirty_tag_mask == 0u) return;
    for (uint32_t b = 0u; b < SCAR_QW4_MAX_RING_BANKS; ++b) {
        if ((*io_dirty_tag_mask & (1u << b)) != 0u) {
            (void)ops->bank_set_tag(ops->ctx, b, 0u, 0);
        }
    }
    *io_dirty_tag_mask = 0u;
}

/* Wave 2D-1/2D-2 DRY: Contiguous-run routed prefill splitting maximal identical-(bank, tag) spans into
 * ops->prefill_tokens (preserves B<=128 batched GEMM saturation, applies CLEAR_BEFORE & SUPERSEDE_BEFORE). */
static int qw4_prefill_routed_span(
    const ScarQw4BackendOps* ops,
    const ScarQw4ModelInfo* info,
    const uint32_t* tokens,
    const uint8_t* route_ids_opt,
    const uint32_t* route_tags_opt,
    uint32_t count,
    uint32_t base_flags,
    uint32_t* io_dirty_tag_mask,
    ScarQw4StepMetrics* out_last_m,
    uint64_t* io_uscar_hits
) {
    if (count == 0u) return 0;
    if (route_ids_opt == NULL) {
        if (ops->prefill_tokens(ops->ctx, tokens, count, base_flags, NULL, out_last_m) != 0) return -1;
        if (io_uscar_hits != NULL) *io_uscar_hits += out_last_m->batch_uscar_hits;
        return 0;
    }
    uint32_t pos = 0u;
    while (pos < count) {
        uint8_t  rbyte = route_ids_opt[pos];
        uint32_t tag   = (route_tags_opt != NULL) ? route_tags_opt[pos] : 0u;
        uint8_t  bank  = 0u;
        if (qw4_apply_route_boundary(ops, info, rbyte, tag, io_dirty_tag_mask, &bank) != 0) return -1;
        uint32_t end = pos + 1u;
        while (end < count && route_ids_opt[end] == bank &&
               (route_tags_opt == NULL || route_tags_opt[end] == tag)) {
            end++;
        }
        uint32_t flags = base_flags | scar_qw4_step_flags_pack_route_bank((uint32_t)bank);
        if (ops->prefill_tokens(ops->ctx, tokens + pos, end - pos, flags, NULL, out_last_m) != 0) return -1;
        if (io_uscar_hits != NULL) *io_uscar_hits += out_last_m->batch_uscar_hits;
        pos = end;
    }
    return 0;
}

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
) {
    if (ops == NULL || ops->ctx == NULL || tokens == NULL || n_tokens == 0u || out_res == NULL) return -1;
    memset(out_res, 0, sizeof(*out_res));

    /* Pre-validate (route_ids_opt, route_tags_opt) against live engine banks BEFORE mutating engine state! */
    ScarQw4ModelInfo info;
    memset(&info, 0, sizeof(info));
    if (ops->get_info(ops->ctx, &info) != 0) return -1;
    const uint32_t nb = (info.num_ring_banks > 0u) ? info.num_ring_banks : 1u;
    if (scar_qw4_validate_route_ids_ex(route_ids_opt, route_tags_opt, n_tokens, nb, info.ring_banks) != 0) return -1;

    ScarQw4PrefillResult res;
    memset(&res, 0, sizeof(res));
    res.prompt_tokens = n_tokens;

    uint32_t start_pos = 0u;
    const uint8_t* snap_ptr = NULL;
    size_t snap_len = 0u;
    if (cache_opt != NULL && n_tokens > 1u) {
        uint32_t hit_len = scar_qw4_prefix_cache_find_longest_routed(
            cache_opt, tokens, route_ids_opt, route_tags_opt, n_tokens, &snap_ptr, &snap_len);
        if (hit_len > 0u && snap_ptr != NULL && snap_len > 0u) {
            double t0 = scar_monotonic_ms();
            if (ops->load_state_mem(ops->ctx, snap_ptr, snap_len, 1) == 0) {
                res.restore_ms           = scar_monotonic_ms() - t0;
                res.cached_prefix_tokens = hit_len;
                start_pos                = hit_len;
            }
        }
        qw4_prefix_clear_borrow(cache_opt);
    }
    if (start_pos == 0u) {
        if (ops->reset_state(ops->ctx) != 0) return -1;
    }

    double tp0 = scar_monotonic_ms();
    uint32_t pre_end = n_tokens - 1u;
    uint32_t save_at = (save_prefix_len_opt > 0u && save_prefix_len_opt < pre_end) ? save_prefix_len_opt : pre_end;
    uint32_t dirty_tag_mask = 0u;

    /* Optional intermediate system+tools root prefix marker (reusable across unrelated user prompts!) */
    if (cache_opt != NULL && sys_prefix_len_opt > 0u && start_pos >= sys_prefix_len_opt) {
        qw4_prefix_cache_mark_root(cache_opt, tokens, route_ids_opt, route_tags_opt, sys_prefix_len_opt);
    }

    /* Unified stop-loop covering sys_root, optional disk-only stride checkpoints (Wave 2F-1),
     * optional mid-prefill stride hook (Wave L2 L-A auto-RRR drain), BPE-invariant turn_prefix (save_at),
     * and ephemeral generation header tail [save_at .. pre_end). */
    const uint32_t stride = (cache_opt != NULL && cache_opt->disk_dir_fd >= 0 &&
                             cache_opt->disk_max_entries > 0u) ? cache_opt->checkpoint_stride : 0u;
    const uint32_t h_stride = (hook_fn_opt != NULL && hook_stride_opt > 0u) ? hook_stride_opt : 0u;
    /* Wave U1: Never fire prefill hooks after save_at when cache_opt saves turn_prefix_toks < pre_end
     * (prevents purging turn_prefix_toks before Regime B), and flush once at save_at BEFORE snapshot capture! */
    const uint32_t hook_end = (cache_opt != NULL && save_at < pre_end) ? save_at : pre_end;
    while (start_pos < pre_end) {
        uint32_t next_stop = pre_end;
        if (save_at > start_pos && save_at < next_stop) next_stop = save_at;
        if (cache_opt != NULL && sys_prefix_len_opt > start_pos &&
            sys_prefix_len_opt < save_at && sys_prefix_len_opt < next_stop) {
            next_stop = sys_prefix_len_opt;
        }
        if (stride > 0u && start_pos < save_at) {
            uint64_t next_s64 = ((uint64_t)(start_pos / stride) + 1ULL) * (uint64_t)stride;
            if (next_s64 < (uint64_t)next_stop &&
                next_s64 <= (uint64_t)SCAR_QW4_PREFIX_CACHE_MAX_TOKENS &&
                ((uint64_t)next_stop - next_s64) >= (uint64_t)(stride >> 1) &&
                qw4_cache_snapshot_fits(ops, cache_opt, (uint32_t)next_s64,
                                        route_ids_opt != NULL ? 1 : 0,
                                        route_tags_opt != NULL ? 1 : 0, 1, NULL)) {
                next_stop = (uint32_t)next_s64;
            }
        }
        if (h_stride > 0u && start_pos < hook_end) {
            uint64_t next_h64 = ((uint64_t)(start_pos / h_stride) + 1ULL) * (uint64_t)h_stride;
            if (next_h64 < (uint64_t)next_stop && next_h64 <= (uint64_t)hook_end) {
                next_stop = (uint32_t)next_h64;
            }
        }
        if (qw4_prefill_routed_span(ops, &info, tokens + start_pos,
                                    route_ids_opt != NULL ? (route_ids_opt + start_pos) : NULL,
                                    route_tags_opt != NULL ? (route_tags_opt + start_pos) : NULL,
                                    next_stop - start_pos, SCAR_QW4_STEP_SKIP_READOUT,
                                    &dirty_tag_mask, &res.last_metrics, &res.total_uscar_hits) != 0) {
            qw4_clear_dirty_bank_tags(ops, &dirty_tag_mask);
            return -1;
        }
        start_pos = next_stop;
        /* Invoke stride hook BEFORE snapshot capture so PrefixCache tracks any .uscar fingerprint update cleanly. */
        if (h_stride > 0u && start_pos <= hook_end) {
            const int fire_hook = (cache_opt != NULL && save_at < pre_end)
                ? ((start_pos % h_stride) == 0u || start_pos == save_at)
                : ((start_pos % h_stride) == 0u || (start_pos == pre_end && pre_end >= h_stride));
            if (fire_hook) {
                if (hook_fn_opt(ops, start_pos, hook_ctx_opt) != 0) {
                    qw4_clear_dirty_bank_tags(ops, &dirty_tag_mask);
                    return -1;
                }
            }
        }
        if (cache_opt != NULL && start_pos <= save_at && start_pos > res.cached_prefix_tokens) {
            int is_sys_root = (sys_prefix_len_opt > 0u && start_pos == sys_prefix_len_opt) ? 1 : 0;
            int is_stride   = (!is_sys_root && start_pos != save_at) ? 1 : 0;
            if (is_sys_root || start_pos == save_at ||
                (stride > 0u && (start_pos % stride) == 0u)) {
                (void)qw4_cache_capture_snapshot(ops, cache_opt, tokens, route_ids_opt, route_tags_opt,
                                                 start_pos, is_sys_root, is_stride);
            }
        }
    }

    /* Generation-only anti-loop ring discipline + honor FULL route boundary on final token n_tokens - 1! */
    uint32_t last_flags = 0u;
    if (route_ids_opt != NULL) {
        uint8_t last_bank = 0u;
        uint32_t last_tag = (route_tags_opt != NULL) ? route_tags_opt[n_tokens - 1u] : 0u;
        if (qw4_apply_route_boundary(ops, &info, route_ids_opt[n_tokens - 1u], last_tag,
                                     &dirty_tag_mask, &last_bank) != 0) {
            qw4_clear_dirty_bank_tags(ops, &dirty_tag_mask);
            return -1;
        }
        last_flags = scar_qw4_step_flags_pack_route_bank((uint32_t)last_bank);
    }
    if (ops->clear_recent_tokens(ops->ctx) != 0) {
        qw4_clear_dirty_bank_tags(ops, &dirty_tag_mask);
        return -1;
    }
    if (ops->step_token_ex(ops->ctx, tokens[n_tokens - 1u], last_flags, out_last_logits_opt, &res.last_metrics) != 0) {
        qw4_clear_dirty_bank_tags(ops, &dirty_tag_mask);
        return -1;
    }
    qw4_clear_dirty_bank_tags(ops, &dirty_tag_mask);
    res.total_uscar_hits += (uint64_t)res.last_metrics.uscar_hits;
    if (ops->clear_recent_tokens(ops->ctx) != 0) return -1;

    res.prefill_ms = scar_monotonic_ms() - tp0;
    *out_res = res;
    return 0;
}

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
) {
    return scar_qw4_cached_prefill_routed_logits_ex(
        ops, cache_opt, tokens, route_ids_opt, route_tags_opt, n_tokens,
        sys_prefix_len_opt, save_prefix_len_opt, hook_stride_opt, hook_fn_opt, hook_ctx_opt,
        NULL, out_res);
}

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
) {
    return scar_qw4_cached_prefill_routed_ex(
        ops, cache_opt, tokens, route_ids_opt, route_tags_opt, n_tokens,
        sys_prefix_len_opt, save_prefix_len_opt, 0u, NULL, NULL, out_res);
}

int scar_qw4_cached_prefill_ex(
    const ScarQw4BackendOps* ops,
    ScarQw4PrefixCache* cache_opt,
    const uint32_t* tokens,
    uint32_t n_tokens,
    uint32_t sys_prefix_len_opt,
    uint32_t save_prefix_len_opt,
    ScarQw4PrefillResult* out_res
) {
    return scar_qw4_cached_prefill_routed(
        ops, cache_opt, tokens, NULL, NULL, n_tokens, sys_prefix_len_opt, save_prefix_len_opt, out_res);
}

int scar_qw4_cached_prefill(
    const ScarQw4BackendOps* ops,
    ScarQw4PrefixCache* cache_opt,
    const uint32_t* tokens,
    uint32_t n_tokens,
    uint32_t sys_prefix_len_opt,
    ScarQw4PrefillResult* out_res
) {
    return scar_qw4_cached_prefill_ex(ops, cache_opt, tokens, n_tokens, sys_prefix_len_opt, 0u, out_res);
}

int scar_qw4_is_stop_token(const ScarBpeView* bpe, uint32_t token_id) {
    if (bpe == NULL) return 0;
    if (token_id == SCAR_QW4_VACUUM_TOKEN_SENTINEL) return 0; /* Caller MUST handle is_vacuum separately! */
    if (bpe->hdr.eos_id != SCAR_QW4_VACUUM_TOKEN_SENTINEL && token_id == bpe->hdr.eos_id) return 1;
    const uint8_t* ptr = NULL;
    uint32_t len = 0u;
    if (scar_bpe_token_bytes(bpe, token_id, &ptr, &len) == 0 && ptr != NULL) {
        const size_t ime_len = sizeof(QW4_CHATML_IM_END) - 1u;
        if (((size_t)len == ime_len && memcmp(ptr, QW4_CHATML_IM_END, ime_len) == 0) ||
            (len == 13u && memcmp(ptr, "<|endoftext|>", 13u) == 0)) {
            return 1;
        }
    }
    return 0;
}

/* ============================================================================
 * 4. Qwen4 ChatML + <tools> Prompt Formatter
 * ============================================================================ */

void scar_qw4_chat_request_free(ScarQw4ChatRequest* req) {
    if (req == NULL) return;
    if (req->messages != NULL) {
        for (uint32_t i = 0u; i < req->num_messages; ++i) {
            free(req->messages[i].role);
            free(req->messages[i].content);
            free(req->messages[i].tool_calls_raw);
            free(req->messages[i].tool_call_id);
            free(req->messages[i].name);
        }
        free(req->messages);
    }
    free(req->tools_raw_json);
    free(req->tool_choice_name);
    free(req->response_format_schema_json);
    for (uint32_t i = 0u; i < req->num_stop_strings; ++i) {
        free(req->stop_strings[i]);
    }
    memset(req, 0, sizeof(*req));
}

void scar_qw4_parsed_output_free(ScarQw4ParsedOutput* out) {
    if (out == NULL) return;
    free(out->reasoning_content);
    free(out->content);
    if (out->tool_calls != NULL) {
        for (uint32_t i = 0u; i < out->num_tool_calls; ++i) {
            free(out->tool_calls[i].id);
            free(out->tool_calls[i].name);
            free(out->tool_calls[i].arguments_json);
        }
        free(out->tool_calls);
    }
    memset(out, 0, sizeof(*out));
}

static int qw4_json_read_alloc_string_bounded(
    ScarJsonCursor* j,
    size_t max_len,
    char** out_str,
    size_t* out_len_opt
) {
    if (out_str == NULL) return -1;
    *out_str = NULL;
    if (out_len_opt != NULL) *out_len_opt = 0u;
    ScarJsonCursor probe = *j;
    size_t slen = 0u;
    if (scar_json_parse_string(&probe, NULL, 0u, &slen, 0) != 0) return -1;
    if (slen > max_len) return -1;
    char* buf = (char*)malloc(slen + 1u);
    if (buf == NULL) return -1;
    if (scar_json_parse_string(j, buf, slen + 1u, NULL, 0) != 0) {
        free(buf);
        return -1;
    }
    *out_str = buf;
    if (out_len_opt != NULL) *out_len_opt = slen;
    return 0;
}

static int qw4_json_read_alloc_string(ScarJsonCursor* j, char** out_str) {
    return qw4_json_read_alloc_string_bounded(j, SCAR_QW4_AGENT_MAX_STRBUF, out_str, NULL);
}

static int qw4_parse_single_message(ScarJsonCursor* j, ScarQw4ChatMessage* out_m) {
    memset(out_m, 0, sizeof(*out_m));
    scar_json_skip_ws(j);
    if (j->pos >= j->len || j->ptr[j->pos] != '{') return -1;
    j->pos++;
    scar_json_skip_ws(j);
    if (j->pos < j->len && j->ptr[j->pos] == '}') { j->pos++; return -1; } /* empty message object */

    for (;;) {
        char key[64];
        if (scar_json_parse_string(j, key, sizeof(key), NULL, 0) != 0) goto fail;
        scar_json_skip_ws(j);
        if (j->pos >= j->len || j->ptr[j->pos] != ':') goto fail;
        j->pos++;
        scar_json_skip_ws(j);

        if (strcmp(key, "role") == 0) {
            free(out_m->role);
            if (qw4_json_read_alloc_string(j, &out_m->role) != 0) goto fail;
        } else if (strcmp(key, "content") == 0) {
            free(out_m->content);
            out_m->content = NULL;
            if (scar_json_parse_null(j) == 0) {
                out_m->content = qw4_dup_mem("", 0u);
                if (out_m->content == NULL) goto fail;
            } else if (j->pos < j->len && j->ptr[j->pos] == '"') {
                if (qw4_json_read_alloc_string(j, &out_m->content) != 0) goto fail;
            } else if (j->pos < j->len && j->ptr[j->pos] == '[') {
                /* OpenAI content-part array: concatenate all {"type":"text","text":"..."} parts */
                Qw4StrBuf parts;
                sb_init(&parts);
                j->pos++;
                scar_json_skip_ws(j);
                if (j->pos < j->len && j->ptr[j->pos] == ']') {
                    j->pos++;
                } else {
                    for (;;) {
                        scar_json_skip_ws(j);
                        if (j->pos >= j->len || j->ptr[j->pos] != '{') { sb_free(&parts); goto fail; }
                        j->pos++;
                        scar_json_skip_ws(j);
                        if (j->pos < j->len && j->ptr[j->pos] == '}') {
                            j->pos++;
                        } else {
                            for (;;) {
                                char pk[64];
                                if (scar_json_parse_string(j, pk, sizeof(pk), NULL, 0) != 0) { sb_free(&parts); goto fail; }
                                scar_json_skip_ws(j);
                                if (j->pos >= j->len || j->ptr[j->pos] != ':') { sb_free(&parts); goto fail; }
                                j->pos++;
                                if (strcmp(pk, "text") == 0) {
                                    char* t = NULL;
                                    if (qw4_json_read_alloc_string(j, &t) != 0) { sb_free(&parts); goto fail; }
                                    sb_append_str(&parts, t);
                                    free(t);
                                } else {
                                    if (scar_json_skip_value(j, 2) != 0) { sb_free(&parts); goto fail; }
                                }
                                scar_json_skip_ws(j);
                                if (j->pos < j->len && j->ptr[j->pos] == ',') { j->pos++; continue; }
                                if (j->pos < j->len && j->ptr[j->pos] == '}') { j->pos++; break; }
                                sb_free(&parts); goto fail;
                            }
                        }
                        scar_json_skip_ws(j);
                        if (j->pos < j->len && j->ptr[j->pos] == ',') { j->pos++; continue; }
                        if (j->pos < j->len && j->ptr[j->pos] == ']') { j->pos++; break; }
                        sb_free(&parts); goto fail;
                    }
                }
                if (parts.err) { sb_free(&parts); goto fail; }
                out_m->content = (parts.data != NULL) ? parts.data : qw4_dup_mem("", 0u);
                if (out_m->content == NULL) goto fail;
            } else {
                goto fail;
            }
        } else if (strcmp(key, "tool_calls") == 0) {
            free(out_m->tool_calls_raw);
            out_m->tool_calls_raw = NULL;
            if (scar_json_parse_null(j) != 0) {
                size_t start = j->pos;
                if (j->pos >= j->len || j->ptr[j->pos] != '[') goto fail;
                if (scar_json_skip_value(j, 1) != 0) goto fail;
                out_m->tool_calls_raw = qw4_dup_mem((const char*)(j->ptr + start), j->pos - start);
                if (out_m->tool_calls_raw == NULL) goto fail;
            }
        } else if (strcmp(key, "tool_call_id") == 0) {
            free(out_m->tool_call_id);
            out_m->tool_call_id = NULL;
            if (scar_json_parse_null(j) != 0) {
                if (qw4_json_read_alloc_string_bounded(j, 1024u, &out_m->tool_call_id, NULL) != 0) goto fail;
            }
        } else if (strcmp(key, "name") == 0) {
            free(out_m->name);
            out_m->name = NULL;
            if (scar_json_parse_null(j) != 0) {
                if (qw4_json_read_alloc_string_bounded(j, 1024u, &out_m->name, NULL) != 0) goto fail;
            }
        } else {
            if (scar_json_skip_value(j, 1) != 0) goto fail;
        }

        scar_json_skip_ws(j);
        if (j->pos >= j->len) goto fail;
        if (j->ptr[j->pos] == ',') { j->pos++; continue; }
        if (j->ptr[j->pos] == '}') { j->pos++; break; }
        goto fail;
    }

    if (out_m->role == NULL ||
        (strcmp(out_m->role, "system") != 0 &&
         strcmp(out_m->role, "developer") != 0 &&
         strcmp(out_m->role, "user") != 0 &&
         strcmp(out_m->role, "assistant") != 0 &&
         strcmp(out_m->role, "tool") != 0)) {
        goto fail;
    }
    if (out_m->content == NULL) {
        out_m->content = qw4_dup_mem("", 0u);
        if (out_m->content == NULL) goto fail;
    }
    return 0;

fail:
    free(out_m->role);
    free(out_m->content);
    free(out_m->tool_calls_raw);
    free(out_m->tool_call_id);
    free(out_m->name);
    memset(out_m, 0, sizeof(*out_m));
    return -1;
}

static int qw4_xml_ident_valid(const char* p, size_t n);
static int qw4_json_obj_find_field(
    const uint8_t* obj_ptr,
    size_t obj_len,
    const char* want_key,
    size_t want_len,
    int depth,
    const uint8_t** out_val_ptr,
    size_t* out_val_len
);

/* Returns 1 iff tools_raw_json is a JSON array with >= 1 element (treats "[]" as 0). */
static int qw4_tools_json_has_entries(const char* tools_raw_json) {
    if (tools_raw_json == NULL || tools_raw_json[0] == '\0') return 0;
    ScarJsonCursor j = { (const uint8_t*)tools_raw_json, strlen(tools_raw_json), 0u };
    scar_json_skip_ws(&j);
    if (j.pos >= j.len || j.ptr[j.pos] != '[') return 0;
    j.pos++;
    scar_json_skip_ws(&j);
    if (j.pos >= j.len || j.ptr[j.pos] == ']') return 0;
    return (scar_json_skip_value(&j, 0) == 0) ? 1 : 0;
}

/* Finds a declared tool object whose function.name == fn_name[0..fn_name_len).
 * Optionally outputs the raw tool JSON object slice [out_obj_ptr, out_obj_len). */
static int qw4_tools_json_find_fn(
    const char* tools_raw_json,
    const char* fn_name,
    size_t fn_name_len,
    const char** out_obj_ptr_opt,
    size_t* out_obj_len_opt
) {
    if (out_obj_ptr_opt != NULL) *out_obj_ptr_opt = NULL;
    if (out_obj_len_opt != NULL) *out_obj_len_opt = 0u;
    if (tools_raw_json == NULL || tools_raw_json[0] == '\0' || fn_name == NULL || fn_name_len == 0u) return 0;
    ScarJsonCursor j = { (const uint8_t*)tools_raw_json, strlen(tools_raw_json), 0u };
    scar_json_skip_ws(&j);
    if (j.pos >= j.len || j.ptr[j.pos] != '[') return 0;
    j.pos++;
    scar_json_skip_ws(&j);
    while (j.pos < j.len && j.ptr[j.pos] != ']') {
        size_t o0 = j.pos;
        if (scar_json_skip_value(&j, 0) != 0) return 0;
        const uint8_t* fn_ptr = NULL; size_t fn_len = 0u;
        const uint8_t* nm_ptr = NULL; size_t nm_len = 0u;
        if (qw4_json_obj_find_field(j.ptr + o0, j.pos - o0, "function", 8u, 1, &fn_ptr, &fn_len) &&
            qw4_json_obj_find_field(fn_ptr, fn_len, "name", 4u, 2, &nm_ptr, &nm_len)) {
            ScarJsonCursor nj = { nm_ptr, nm_len, 0u };
            char nm[129];
            size_t nml = 0u;
            if (scar_json_parse_string(&nj, nm, sizeof(nm), &nml, 0) == 0 &&
                nml == fn_name_len && memcmp(nm, fn_name, fn_name_len) == 0) {
                if (out_obj_ptr_opt != NULL) *out_obj_ptr_opt = (const char*)(j.ptr + o0);
                if (out_obj_len_opt != NULL) *out_obj_len_opt = j.pos - o0;
                return 1;
            }
        }
        scar_json_skip_ws(&j);
        if (j.pos < j.len && j.ptr[j.pos] == ',') { j.pos++; scar_json_skip_ws(&j); continue; }
        break;
    }
    return 0;
}

static void qw4_set_err(char* err_msg_opt, size_t err_cap, const char* msg) {
    if (err_msg_opt != NULL && err_cap > 0u) {
        (void)snprintf(err_msg_opt, err_cap, "%s", msg);
    }
}

static int qw4_parse_tool_choice_value(
    ScarJsonCursor* j,
    ScarQw4ToolChoiceMode* out_mode,
    char** out_name,
    char* err_msg_opt,
    size_t err_cap
) {
    *out_mode = SCAR_QW4_TOOL_CHOICE_AUTO;
    *out_name = NULL;
    if (scar_json_parse_null(j) == 0) return 0;
    if (j->pos < j->len && j->ptr[j->pos] == '"') {
        char sval[32];
        if (scar_json_parse_string(j, sval, sizeof(sval), NULL, 0) != 0) {
            qw4_set_err(err_msg_opt, err_cap, "invalid 'tool_choice' string");
            return -1;
        }
        if (strcmp(sval, "auto") == 0) {
            *out_mode = SCAR_QW4_TOOL_CHOICE_AUTO;
            return 0;
        }
        if (strcmp(sval, "none") == 0) {
            *out_mode = SCAR_QW4_TOOL_CHOICE_NONE;
            return 0;
        }
        if (strcmp(sval, "required") == 0) {
            *out_mode = SCAR_QW4_TOOL_CHOICE_REQUIRED;
            return 0;
        }
        qw4_set_err(err_msg_opt, err_cap, "'tool_choice' string must be auto|none|required");
        return -1;
    }
    if (j->pos < j->len && j->ptr[j->pos] == '{') {
        j->pos++;
        scar_json_skip_ws(j);
        int seen_type = 0, seen_fn = 0;
        char* fn_name = NULL;
        if (j->pos >= j->len || j->ptr[j->pos] == '}') {
            qw4_set_err(err_msg_opt, err_cap, "empty 'tool_choice' object");
            return -1;
        }
        for (;;) {
            char k[32];
            if (scar_json_parse_string(j, k, sizeof(k), NULL, 0) != 0) { free(fn_name); return -1; }
            scar_json_skip_ws(j);
            if (j->pos >= j->len || j->ptr[j->pos] != ':') { free(fn_name); return -1; }
            j->pos++;
            scar_json_skip_ws(j);
            if (strcmp(k, "type") == 0) {
                if (seen_type) { free(fn_name); qw4_set_err(err_msg_opt, err_cap, "duplicate 'tool_choice.type'"); return -1; }
                char tv[32];
                if (scar_json_parse_string(j, tv, sizeof(tv), NULL, 0) != 0 || strcmp(tv, "function") != 0) {
                    free(fn_name);
                    qw4_set_err(err_msg_opt, err_cap, "'tool_choice.type' must be 'function'");
                    return -1;
                }
                seen_type = 1;
            } else if (strcmp(k, "function") == 0) {
                if (seen_fn || j->pos >= j->len || j->ptr[j->pos] != '{') {
                    free(fn_name);
                    qw4_set_err(err_msg_opt, err_cap, "invalid 'tool_choice.function' object");
                    return -1;
                }
                j->pos++;
                scar_json_skip_ws(j);
                if (j->pos >= j->len || j->ptr[j->pos] == '}') { free(fn_name); return -1; }
                int seen_name = 0;
                for (;;) {
                    char fk[32];
                    if (scar_json_parse_string(j, fk, sizeof(fk), NULL, 0) != 0) { free(fn_name); return -1; }
                    scar_json_skip_ws(j);
                    if (j->pos >= j->len || j->ptr[j->pos] != ':') { free(fn_name); return -1; }
                    j->pos++;
                    scar_json_skip_ws(j);
                    if (strcmp(fk, "name") == 0) {
                        if (seen_name) { free(fn_name); return -1; }
                        if (qw4_json_read_alloc_string(j, &fn_name) != 0) { free(fn_name); return -1; }
                        seen_name = 1;
                    } else {
                        free(fn_name);
                        qw4_set_err(err_msg_opt, err_cap, "unexpected key in 'tool_choice.function'");
                        return -1;
                    }
                    scar_json_skip_ws(j);
                    if (j->pos < j->len && j->ptr[j->pos] == ',') { j->pos++; scar_json_skip_ws(j); continue; }
                    if (j->pos < j->len && j->ptr[j->pos] == '}') { j->pos++; break; }
                    free(fn_name);
                    return -1;
                }
                if (!seen_name || fn_name == NULL || !qw4_xml_ident_valid(fn_name, strlen(fn_name))) {
                    free(fn_name);
                    qw4_set_err(err_msg_opt, err_cap, "invalid 'tool_choice.function.name'");
                    return -1;
                }
                seen_fn = 1;
            } else {
                free(fn_name);
                qw4_set_err(err_msg_opt, err_cap, "unexpected key in 'tool_choice'");
                return -1;
            }
            scar_json_skip_ws(j);
            if (j->pos < j->len && j->ptr[j->pos] == ',') { j->pos++; scar_json_skip_ws(j); continue; }
            if (j->pos < j->len && j->ptr[j->pos] == '}') { j->pos++; break; }
            free(fn_name);
            return -1;
        }
        if (!seen_type || !seen_fn || fn_name == NULL) {
            free(fn_name);
            qw4_set_err(err_msg_opt, err_cap, "'tool_choice' object requires 'type' and 'function.name'");
            return -1;
        }
        *out_mode = SCAR_QW4_TOOL_CHOICE_NAMED;
        *out_name = fn_name;
        return 0;
    }
    qw4_set_err(err_msg_opt, err_cap, "'tool_choice' must be string, object, or null");
    return -1;
}

/* Helper: reads a JSON string token up to (buf_cap - 1) bytes without allocating, or skips if longer.
 * Returns 1 if parsed into buf (length in *out_len), 0 if skipped cleanly, -1 on syntax error or non-string. */
static int qw4_json_read_short_or_skip(ScarJsonCursor* j, char* buf, size_t buf_cap, size_t* out_len) {
    if (j == NULL || buf == NULL || buf_cap < 2u || j->pos >= j->len || j->ptr[j->pos] != '"') return -1;
    ScarJsonCursor probe = *j;
    size_t slen = 0u;
    if (scar_json_parse_string(&probe, buf, buf_cap, &slen, 0) == 0) {
        *j = probe;
        if (out_len != NULL) *out_len = slen;
        return 1;
    }
    if (scar_json_skip_value(j, 1) != 0) return -1;
    return 0;
}

/* Parses an optional JSON object `{...}` or `null` containing an optional boolean/null field `want_key`.
 * Skips unknown keys of arbitrary length safely; rejects non-object or non-boolean `want_key` fail-closed. */
static int qw4_json_parse_obj_opt_bool_field(
    ScarJsonCursor* j,
    const char* want_key,
    int* out_has_val,
    int* out_val
) {
    if (out_has_val != NULL) *out_has_val = 0;
    if (out_val != NULL) *out_val = 0;
    if (j == NULL || want_key == NULL) return -1;
    if (scar_json_parse_null(j) == 0) return 0;
    if (j->pos >= j->len || j->ptr[j->pos] != '{') return -1;
    j->pos++;
    scar_json_skip_ws(j);
    if (j->pos < j->len && j->ptr[j->pos] == '}') {
        j->pos++;
        return 0;
    }
    const size_t want_len = strlen(want_key);
    for (;;) {
        char kbuf[64];
        size_t klen = 0u;
        int krc = qw4_json_read_short_or_skip(j, kbuf, sizeof(kbuf), &klen);
        if (krc < 0) return -1;
        scar_json_skip_ws(j);
        if (j->pos >= j->len || j->ptr[j->pos] != ':') return -1;
        j->pos++;
        scar_json_skip_ws(j);
        if (krc == 1 && klen == want_len && memcmp(kbuf, want_key, want_len) == 0) {
            if (scar_json_parse_null(j) != 0) {
                int bv = 0;
                if (scar_json_parse_bool(j, &bv) != 0) return -1;
                if (out_has_val != NULL) *out_has_val = 1;
                if (out_val != NULL) *out_val = bv;
            }
        } else {
            if (scar_json_skip_value(j, 1) != 0) return -1;
        }
        scar_json_skip_ws(j);
        if (j->pos < j->len && j->ptr[j->pos] == ',') {
            j->pos++;
            scar_json_skip_ws(j);
            continue;
        }
        if (j->pos < j->len && j->ptr[j->pos] == '}') {
            j->pos++;
            return 0;
        }
        return -1;
    }
}

static int qw4_json_parse_user_id_hash_u64(
    ScarJsonCursor* j,
    uint64_t* out_hash,
    char* err_msg_opt,
    size_t err_cap
);

static int qw4_parse_response_format_value(
    ScarJsonCursor* j,
    ScarQw4ResponseFormatMode* out_mode,
    char** out_schema_json,
    int* out_strict,
    char* err_msg_opt,
    size_t err_cap
) {
    if (scar_json_parse_null(j) == 0) return 0;
    if (j->pos >= j->len || j->ptr[j->pos] != '{') {
        qw4_set_err(err_msg_opt, err_cap, "'response_format' must be a JSON object or null");
        return -1;
    }
    j->pos++;
    scar_json_skip_ws(j);
    if (j->pos >= j->len || j->ptr[j->pos] == '}') {
        qw4_set_err(err_msg_opt, err_cap, "'response_format' requires 'type'");
        return -1;
    }
    int seen_rf_type = 0, seen_rf_js = 0;
    char rf_type[32];
    rf_type[0] = '\0';
    char* rf_schema = NULL;
    int rf_strict = 0;

    for (;;) {
        char rfk[32];
        if (scar_json_parse_string(j, rfk, sizeof(rfk), NULL, 0) != 0) {
            qw4_set_err(err_msg_opt, err_cap, "malformed key in 'response_format'");
            goto fail;
        }
        scar_json_skip_ws(j);
        if (j->pos >= j->len || j->ptr[j->pos] != ':') {
            qw4_set_err(err_msg_opt, err_cap, "expected ':' in 'response_format'");
            goto fail;
        }
        j->pos++;
        scar_json_skip_ws(j);
        if (strcmp(rfk, "type") == 0) {
            if (seen_rf_type || scar_json_parse_string(j, rf_type, sizeof(rf_type), NULL, 0) != 0) {
                qw4_set_err(err_msg_opt, err_cap, "invalid or duplicate 'response_format.type'");
                goto fail;
            }
            seen_rf_type = 1;
        } else if (strcmp(rfk, "json_schema") == 0) {
            if (seen_rf_js || j->pos >= j->len || j->ptr[j->pos] != '{') {
                qw4_set_err(err_msg_opt, err_cap, "'response_format.json_schema' must be a JSON object");
                goto fail;
            }
            seen_rf_js = 1;
            j->pos++;
            scar_json_skip_ws(j);
            int seen_js_name = 0, seen_js_schema = 0, seen_js_strict = 0;
            if (j->pos < j->len && j->ptr[j->pos] == '}') {
                qw4_set_err(err_msg_opt, err_cap, "'json_schema' requires 'name' and 'schema'");
                goto fail;
            }
            for (;;) {
                char jsk[32];
                if (scar_json_parse_string(j, jsk, sizeof(jsk), NULL, 0) != 0) {
                    qw4_set_err(err_msg_opt, err_cap, "malformed key in 'json_schema'");
                    goto fail;
                }
                scar_json_skip_ws(j);
                if (j->pos >= j->len || j->ptr[j->pos] != ':') {
                    qw4_set_err(err_msg_opt, err_cap, "expected ':' in 'json_schema'");
                    goto fail;
                }
                j->pos++;
                scar_json_skip_ws(j);
                if (strcmp(jsk, "name") == 0) {
                    char nm_tmp[129];
                    size_t nml = 0u;
                    if (seen_js_name || scar_json_parse_string(j, nm_tmp, sizeof(nm_tmp), &nml, 0) != 0 || nml == 0u) {
                        qw4_set_err(err_msg_opt, err_cap, "invalid 'json_schema.name'");
                        goto fail;
                    }
                    seen_js_name = 1;
                } else if (strcmp(jsk, "strict") == 0) {
                    if (seen_js_strict) {
                        qw4_set_err(err_msg_opt, err_cap, "duplicate 'json_schema.strict'");
                        goto fail;
                    }
                    if (scar_json_parse_null(j) != 0 && scar_json_parse_bool(j, &rf_strict) != 0) {
                        qw4_set_err(err_msg_opt, err_cap, "'json_schema.strict' must be boolean or null");
                        goto fail;
                    }
                    seen_js_strict = 1;
                } else if (strcmp(jsk, "description") == 0) {
                    if (scar_json_parse_null(j) != 0 &&
                        (j->pos >= j->len || j->ptr[j->pos] != '"' || scar_json_skip_value(j, 2) != 0)) {
                        qw4_set_err(err_msg_opt, err_cap, "'json_schema.description' must be string or null");
                        goto fail;
                    }
                } else if (strcmp(jsk, "schema") == 0) {
                    if (seen_js_schema || j->pos >= j->len || j->ptr[j->pos] != '{') {
                        qw4_set_err(err_msg_opt, err_cap, "'json_schema.schema' must be a JSON object");
                        goto fail;
                    }
                    size_t s0 = j->pos;
                    if (scar_json_skip_value(j, 2) != 0) {
                        qw4_set_err(err_msg_opt, err_cap, "malformed 'json_schema.schema' object");
                        goto fail;
                    }
                    size_t slen = j->pos - s0;
                    if (slen == 0u || slen > 65536u) {
                        qw4_set_err(err_msg_opt, err_cap, "'json_schema.schema' exceeds 64 KiB cap");
                        goto fail;
                    }
                    rf_schema = qw4_dup_mem((const char*)(j->ptr + s0), slen);
                    if (rf_schema == NULL) goto fail;
                    seen_js_schema = 1;
                } else {
                    qw4_set_err(err_msg_opt, err_cap, "unexpected key in 'response_format.json_schema'");
                    goto fail;
                }
                scar_json_skip_ws(j);
                if (j->pos < j->len && j->ptr[j->pos] == ',') { j->pos++; scar_json_skip_ws(j); continue; }
                if (j->pos < j->len && j->ptr[j->pos] == '}') { j->pos++; break; }
                qw4_set_err(err_msg_opt, err_cap, "malformed 'response_format.json_schema'");
                goto fail;
            }
            if (!seen_js_name || !seen_js_schema || rf_schema == NULL) {
                qw4_set_err(err_msg_opt, err_cap, "'json_schema' requires both 'name' and 'schema'");
                goto fail;
            }
        } else {
            qw4_set_err(err_msg_opt, err_cap, "unexpected key in 'response_format'");
            goto fail;
        }
        scar_json_skip_ws(j);
        if (j->pos < j->len && j->ptr[j->pos] == ',') { j->pos++; scar_json_skip_ws(j); continue; }
        if (j->pos < j->len && j->ptr[j->pos] == '}') { j->pos++; break; }
        qw4_set_err(err_msg_opt, err_cap, "malformed 'response_format' object");
        goto fail;
    }
    if (!seen_rf_type) {
        qw4_set_err(err_msg_opt, err_cap, "'response_format' requires 'type'");
        goto fail;
    }
    if (strcmp(rf_type, "text") == 0) {
        if (seen_rf_js) { qw4_set_err(err_msg_opt, err_cap, "'json_schema' is only allowed with type='json_schema'"); goto fail; }
        *out_mode = SCAR_QW4_RESP_FMT_TEXT;
    } else if (strcmp(rf_type, "json_object") == 0) {
        if (seen_rf_js) { qw4_set_err(err_msg_opt, err_cap, "'json_schema' is only allowed with type='json_schema'"); goto fail; }
        *out_mode = SCAR_QW4_RESP_FMT_JSON_OBJECT;
    } else if (strcmp(rf_type, "json_schema") == 0) {
        if (!seen_rf_js || rf_schema == NULL) {
            qw4_set_err(err_msg_opt, err_cap, "response_format type='json_schema' requires 'json_schema' object");
            goto fail;
        }
        *out_mode        = SCAR_QW4_RESP_FMT_JSON_SCHEMA;
        *out_schema_json = rf_schema;
        *out_strict      = rf_strict;
        return 0;
    } else {
        qw4_set_err(err_msg_opt, err_cap, "unsupported 'response_format.type' (expected text|json_object|json_schema)");
        goto fail;
    }
    free(rf_schema);
    return 0;
fail:
    free(rf_schema);
    return -1;
}

int scar_qw4_parse_chat_request_json(
    const uint8_t* body,
    size_t body_len,
    uint32_t default_max_tokens,
    ScarQw4ChatRequest* out_req,
    char* err_msg_opt,
    size_t err_cap
) {
    if (out_req == NULL) return -1;
    memset(out_req, 0, sizeof(*out_req));
    out_req->max_tokens      = (default_max_tokens > 0u && default_max_tokens <= SCAR_QW4_AGENT_HARD_MAX_TOKENS)
                                   ? default_max_tokens : SCAR_QW4_AGENT_DEFAULT_MAX_TOKENS;
    out_req->enable_thinking = 1;

    if (body == NULL || body_len == 0u) {
        qw4_set_err(err_msg_opt, err_cap, "empty request body");
        return -1;
    }

    ScarJsonCursor j;
    j.ptr = body;
    j.len = body_len;
    j.pos = 0u;
    scar_json_skip_ws(&j);
    if (j.pos >= j.len || j.ptr[j.pos] != '{') {
        qw4_set_err(err_msg_opt, err_cap, "request body must be a JSON object");
        return -1;
    }
    j.pos++;
    scar_json_skip_ws(&j);
    if (j.pos < j.len && j.ptr[j.pos] == '}') {
        qw4_set_err(err_msg_opt, err_cap, "missing required 'messages' array");
        return -1;
    }

    int seen_tool_choice = 0;
    int seen_response_format = 0;
    int seen_top_enable_thinking = 0;
    int seen_user = 0;
    for (;;) {
        char key[64];
        if (scar_json_parse_string(&j, key, sizeof(key), NULL, 0) != 0) {
            qw4_set_err(err_msg_opt, err_cap, "malformed JSON key");
            goto fail;
        }
        scar_json_skip_ws(&j);
        if (j.pos >= j.len || j.ptr[j.pos] != ':') {
            qw4_set_err(err_msg_opt, err_cap, "expected ':' after key");
            goto fail;
        }
        j.pos++;
        scar_json_skip_ws(&j);

        if (strcmp(key, "messages") == 0) {
            if (out_req->messages != NULL) {
                qw4_set_err(err_msg_opt, err_cap, "duplicate 'messages' field");
                goto fail;
            }
            if (j.pos >= j.len || j.ptr[j.pos] != '[') {
                qw4_set_err(err_msg_opt, err_cap, "'messages' must be an array");
                goto fail;
            }
            j.pos++;
            scar_json_skip_ws(&j);
            if (j.pos < j.len && j.ptr[j.pos] == ']') {
                qw4_set_err(err_msg_opt, err_cap, "'messages' array must not be empty");
                goto fail;
            }
            uint32_t cap = 8u;
            out_req->messages = (ScarQw4ChatMessage*)calloc(cap, sizeof(ScarQw4ChatMessage));
            if (out_req->messages == NULL) goto fail;
            for (;;) {
                if (out_req->num_messages >= SCAR_QW4_AGENT_MAX_MESSAGES) {
                    qw4_set_err(err_msg_opt, err_cap, "too many messages");
                    goto fail;
                }
                if (out_req->num_messages == cap) {
                    cap *= 2u;
                    ScarQw4ChatMessage* next = (ScarQw4ChatMessage*)realloc(
                        out_req->messages, (size_t)cap * sizeof(ScarQw4ChatMessage));
                    if (next == NULL) goto fail;
                    out_req->messages = next;
                }
                if (qw4_parse_single_message(&j, &out_req->messages[out_req->num_messages]) != 0) {
                    qw4_set_err(err_msg_opt, err_cap, "invalid message object");
                    goto fail;
                }
                out_req->num_messages++;
                scar_json_skip_ws(&j);
                if (j.pos < j.len && j.ptr[j.pos] == ',') { j.pos++; continue; }
                if (j.pos < j.len && j.ptr[j.pos] == ']') { j.pos++; break; }
                qw4_set_err(err_msg_opt, err_cap, "malformed 'messages' array");
                goto fail;
            }
        } else if (strcmp(key, "tools") == 0) {
            free(out_req->tools_raw_json);
            out_req->tools_raw_json = NULL;
            if (scar_json_parse_null(&j) != 0) {
                size_t start = j.pos;
                if (j.pos >= j.len || j.ptr[j.pos] != '[') {
                    qw4_set_err(err_msg_opt, err_cap, "'tools' must be a JSON array or null");
                    goto fail;
                }
                if (scar_json_skip_value(&j, 0) != 0) {
                    qw4_set_err(err_msg_opt, err_cap, "malformed 'tools' array");
                    goto fail;
                }
                out_req->tools_raw_json = qw4_dup_mem((const char*)(j.ptr + start), j.pos - start);
                if (out_req->tools_raw_json == NULL) goto fail;
            }
        } else if (strcmp(key, "response_format") == 0) {
            if (seen_response_format) {
                qw4_set_err(err_msg_opt, err_cap, "duplicate 'response_format' field");
                goto fail;
            }
            seen_response_format = 1;
            if (qw4_parse_response_format_value(
                    &j, &out_req->response_format_mode, &out_req->response_format_schema_json,
                    &out_req->response_format_strict, err_msg_opt, err_cap) != 0) {
                goto fail;
            }
        } else if (strcmp(key, "tool_choice") == 0) {
            if (seen_tool_choice) {
                qw4_set_err(err_msg_opt, err_cap, "duplicate 'tool_choice' field");
                goto fail;
            }
            seen_tool_choice = 1;
            if (qw4_parse_tool_choice_value(&j, &out_req->tool_choice_mode, &out_req->tool_choice_name,
                                            err_msg_opt, err_cap) != 0) {
                goto fail;
            }
        } else if (strcmp(key, "logit_bias") == 0) {
            if (scar_json_parse_null(&j) != 0) {
                /* Allow empty {} only; reject any non-empty Transformer logit_bias fail-closed! */
                if (j.pos >= j.len || j.ptr[j.pos] != '{') {
                    qw4_set_err(err_msg_opt, err_cap, "logit_bias is forbidden in sovereign Tsallis-1.5 mode");
                    goto fail;
                }
                j.pos++;
                scar_json_skip_ws(&j);
                if (j.pos >= j.len || j.ptr[j.pos] != '}') {
                    qw4_set_err(err_msg_opt, err_cap, "logit_bias is forbidden in sovereign Tsallis-1.5 mode");
                    goto fail;
                }
                j.pos++;
            }
        } else if (strcmp(key, "max_tokens") == 0 || strcmp(key, "max_completion_tokens") == 0) {
            if (scar_json_parse_null(&j) != 0) {
                uint64_t mt = 0ULL;
                if (scar_json_parse_u64(&j, &mt) != 0 || mt > (uint64_t)SCAR_QW4_AGENT_HARD_MAX_TOKENS) {
                    qw4_set_err(err_msg_opt, err_cap, "invalid 'max_tokens' (must be integer in [0, 16384])");
                    goto fail;
                }
                out_req->max_tokens = (uint32_t)mt;
            }
        } else if (strcmp(key, "stream") == 0) {
            if (scar_json_parse_null(&j) != 0) {
                if (scar_json_parse_bool(&j, &out_req->stream) != 0) {
                    qw4_set_err(err_msg_opt, err_cap, "'stream' must be boolean");
                    goto fail;
                }
            }
        } else if (strcmp(key, "stream_options") == 0) {
            int has_iu = 0, iu = 0;
            if (qw4_json_parse_obj_opt_bool_field(&j, "include_usage", &has_iu, &iu) != 0) {
                qw4_set_err(err_msg_opt, err_cap, "'stream_options' must be object/null with boolean 'include_usage'");
                goto fail;
            }
            if (has_iu) out_req->stream_include_usage = iu;
        } else if (strcmp(key, "enable_thinking") == 0) {
            if (scar_json_parse_null(&j) != 0) {
                if (scar_json_parse_bool(&j, &out_req->enable_thinking) != 0) {
                    qw4_set_err(err_msg_opt, err_cap, "'enable_thinking' must be boolean");
                    goto fail;
                }
                seen_top_enable_thinking = 1;
            }
        } else if (strcmp(key, "chat_template_kwargs") == 0) {
            int has_et = 0, et = 0;
            if (qw4_json_parse_obj_opt_bool_field(&j, "enable_thinking", &has_et, &et) != 0) {
                qw4_set_err(err_msg_opt, err_cap, "'chat_template_kwargs' must be object/null with boolean 'enable_thinking'");
                goto fail;
            }
            if (has_et && !seen_top_enable_thinking) out_req->enable_thinking = et;
        } else if (strcmp(key, "temperature") == 0) {
            if (scar_json_parse_null(&j) != 0) {
                double tv = 0.0;
                if (scar_json_parse_f64(&j, &tv) != 0 || !scar_isfinite_f64(tv) || tv < 0.0 || tv > 100.0) {
                    qw4_set_err(err_msg_opt, err_cap, "'temperature' must be finite in [0, 100]");
                    goto fail;
                }
                out_req->has_temperature = 1;
                out_req->temperature     = (float)tv;
            }
        } else if (strcmp(key, "vacuum_kappa") == 0) {
            if (scar_json_parse_null(&j) != 0) {
                double vk = 0.0;
                if (scar_json_parse_f64(&j, &vk) != 0 || !scar_isfinite_f64(vk) || vk < 0.0 || vk > 1.0) {
                    qw4_set_err(err_msg_opt, err_cap, "'vacuum_kappa' must be finite in [0, 1]");
                    goto fail;
                }
                out_req->has_vacuum_kappa = 1;
                out_req->vacuum_kappa     = (float)vk;
            }
        } else if (strcmp(key, "anti_loop_pen") == 0) {
            if (scar_json_parse_null(&j) != 0) {
                double al = 0.0;
                if (scar_json_parse_f64(&j, &al) != 0 || !scar_isfinite_f64(al) || al < 0.0 || al > 100.0) {
                    qw4_set_err(err_msg_opt, err_cap, "'anti_loop_pen' must be finite in [0, 100]");
                    goto fail;
                }
                out_req->has_anti_loop = 1;
                out_req->anti_loop_pen = (float)al;
            }
        } else if (strcmp(key, "n") == 0) {
            if (scar_json_parse_null(&j) != 0) {
                uint64_t nv = 0ULL;
                if (scar_json_parse_u64(&j, &nv) != 0 || nv != 1ULL) {
                    qw4_set_err(err_msg_opt, err_cap, "only n=1 is supported in sovereign O(1) mode");
                    goto fail;
                }
            }
        } else if (strcmp(key, "logprobs") == 0) {
            if (scar_json_parse_null(&j) != 0) {
                int lp = 0;
                if (scar_json_parse_bool(&j, &lp) != 0 || lp != 0) {
                    qw4_set_err(err_msg_opt, err_cap, "Softmax logprobs are forbidden in sovereign Tsallis-1.5 mode");
                    goto fail;
                }
            }
        } else if (strcmp(key, "user") == 0) {
            if (seen_user) {
                qw4_set_err(err_msg_opt, err_cap, "duplicate 'user' field");
                goto fail;
            }
            seen_user = 1;
            if (scar_json_parse_null(&j) != 0) {
                uint64_t uhash_unused = 0ULL;
                if (qw4_json_parse_user_id_hash_u64(&j, &uhash_unused, err_msg_opt, err_cap) != 0) goto fail;
            }
        } else if (strcmp(key, "stop") == 0) {
            if (scar_json_parse_null(&j) != 0) {
                if (j.pos < j.len && j.ptr[j.pos] == '"') {
                    if (out_req->num_stop_strings < SCAR_QW4_AGENT_MAX_STOP_STRINGS) {
                        char* s = NULL;
                        if (qw4_json_read_alloc_string(&j, &s) != 0) goto fail;
                        if (s[0] != '\0') out_req->stop_strings[out_req->num_stop_strings++] = s;
                        else free(s);
                    } else {
                        if (scar_json_skip_value(&j, 0) != 0) goto fail;
                    }
                } else if (j.pos < j.len && j.ptr[j.pos] == '[') {
                    j.pos++;
                    scar_json_skip_ws(&j);
                    if (j.pos < j.len && j.ptr[j.pos] == ']') {
                        j.pos++;
                    } else {
                        for (;;) {
                            char* s = NULL;
                            if (qw4_json_read_alloc_string(&j, &s) != 0) {
                                qw4_set_err(err_msg_opt, err_cap, "'stop' array entries must be strings");
                                goto fail;
                            }
                            if (s[0] != '\0' && out_req->num_stop_strings < SCAR_QW4_AGENT_MAX_STOP_STRINGS) {
                                out_req->stop_strings[out_req->num_stop_strings++] = s;
                            } else {
                                free(s);
                            }
                            scar_json_skip_ws(&j);
                            if (j.pos < j.len && j.ptr[j.pos] == ',') { j.pos++; continue; }
                            if (j.pos < j.len && j.ptr[j.pos] == ']') { j.pos++; break; }
                            goto fail;
                        }
                    }
                } else {
                    qw4_set_err(err_msg_opt, err_cap, "'stop' must be string, array of strings, or null");
                    goto fail;
                }
            }
        } else {
            if (scar_json_skip_value(&j, 0) != 0) {
                qw4_set_err(err_msg_opt, err_cap, "malformed JSON value");
                goto fail;
            }
        }

        scar_json_skip_ws(&j);
        if (j.pos >= j.len) {
            qw4_set_err(err_msg_opt, err_cap, "unterminated JSON object");
            goto fail;
        }
        if (j.ptr[j.pos] == ',') { j.pos++; continue; }
        if (j.ptr[j.pos] == '}') { j.pos++; break; }
        qw4_set_err(err_msg_opt, err_cap, "expected ',' or '}' in JSON object");
        goto fail;
    }

    scar_json_skip_ws(&j);
    if (j.pos != j.len) {
        qw4_set_err(err_msg_opt, err_cap, "trailing garbage after JSON object");
        goto fail;
    }
    if (out_req->num_messages == 0u) {
        qw4_set_err(err_msg_opt, err_cap, "missing required 'messages' array");
        goto fail;
    }
    /* Cross-validate tool_choice against declared tools array (treats "[]" as empty!) */
    {
        int has_tools = qw4_tools_json_has_entries(out_req->tools_raw_json);
        if (out_req->tool_choice_mode == SCAR_QW4_TOOL_CHOICE_REQUIRED && !has_tools) {
            qw4_set_err(err_msg_opt, err_cap, "'tool_choice':'required' requires non-empty 'tools'");
            goto fail;
        }
        if (out_req->tool_choice_mode == SCAR_QW4_TOOL_CHOICE_NAMED) {
            if (!has_tools || out_req->tool_choice_name == NULL ||
                !qw4_tools_json_find_fn(out_req->tools_raw_json,
                                        out_req->tool_choice_name,
                                        strlen(out_req->tool_choice_name),
                                        NULL, NULL)) {
                qw4_set_err(err_msg_opt, err_cap, "'tool_choice' function not declared in 'tools'");
                goto fail;
            }
        }
        if (out_req->response_format_mode != SCAR_QW4_RESP_FMT_TEXT &&
            (out_req->tool_choice_mode == SCAR_QW4_TOOL_CHOICE_REQUIRED ||
             out_req->tool_choice_mode == SCAR_QW4_TOOL_CHOICE_NAMED)) {
            qw4_set_err(err_msg_opt, err_cap,
                        "'response_format' json mode cannot be combined with 'tool_choice' required/named");
            goto fail;
        }
    }
    return 0;

fail:
    scar_qw4_chat_request_free(out_req);
    return -1;
}

static int qw4_parse_u64_strict_str(const char* s, size_t n, uint64_t* out_v) {
    if (s == NULL || n == 0u || out_v == NULL) return -1;
    uint64_t acc = 0ULL;
    if (n >= 2u && s[0] == '0' && (s[1] == 'x' || s[1] == 'X')) {
        size_t hex_len = n - 2u;
        if (hex_len == 0u || hex_len > 16u) return -1;
        for (size_t i = 2u; i < n; ++i) {
            unsigned char c = (unsigned char)s[i];
            uint64_t d = 0ULL;
            if (c >= '0' && c <= '9') d = (uint64_t)(c - '0');
            else if (c >= 'a' && c <= 'f') d = 10ULL + (uint64_t)(c - 'a');
            else if (c >= 'A' && c <= 'F') d = 10ULL + (uint64_t)(c - 'A');
            else return -1;
            acc = (acc << 4) | d;
        }
    } else {
        if (s[0] < '1' || s[0] > '9' || n > 20u) return -1; /* Reject "0", leading zeros, signs, ws */
        for (size_t i = 0u; i < n; ++i) {
            unsigned char c = (unsigned char)s[i];
            if (c < '0' || c > '9') return -1;
            uint64_t d = (uint64_t)(c - '0');
            if (acc > (UINT64_MAX - d) / 10ULL) return -1;
            acc = acc * 10ULL + d;
        }
    }
    if (acc == 0ULL) return -1;
    *out_v = acc;
    return 0;
}

static int qw4_json_parse_nonzero_hash_u64(
    ScarJsonCursor* j,
    uint64_t* out_hash,
    char* err_msg_opt,
    size_t err_cap
) {
    uint64_t parsed_hash = 0ULL;
    if (j->pos < j->len && j->ptr[j->pos] == '"') {
        char hs[32];
        size_t hslen = 0u;
        if (scar_json_parse_string(j, hs, sizeof(hs), &hslen, 0) != 0 ||
            qw4_parse_u64_strict_str(hs, hslen, &parsed_hash) != 0) {
            qw4_set_err(err_msg_opt, err_cap, "invalid 'cartridge_hash' string (expect non-zero 0xHEX or u64)");
            return -1;
        }
    } else if (j->pos < j->len && j->ptr[j->pos] >= '0' && j->ptr[j->pos] <= '9') {
        if (scar_json_parse_u64(j, &parsed_hash) != 0 || parsed_hash == 0ULL) {
            qw4_set_err(err_msg_opt, err_cap, "invalid 'cartridge_hash' integer (must be non-zero u64)");
            return -1;
        }
        /* Strictly reject floats/exponents like 123.45 or 1e5 right after scar_json_parse_u64 */
        if (j->pos < j->len && (j->ptr[j->pos] == '.' || j->ptr[j->pos] == 'e' || j->ptr[j->pos] == 'E')) {
            qw4_set_err(err_msg_opt, err_cap, "'cartridge_hash' must be an exact integer or hex string");
            return -1;
        }
    } else {
        qw4_set_err(err_msg_opt, err_cap, "'cartridge_hash' must be a non-zero integer or 0xHEX string");
        return -1;
    }
    *out_hash = parsed_hash;
    return 0;
}

static int qw4_json_parse_user_id_hash_u64(
    ScarJsonCursor* j,
    uint64_t* out_hash,
    char* err_msg_opt,
    size_t err_cap
) {
    if (out_hash != NULL) *out_hash = 0ULL;
    if (j == NULL || out_hash == NULL || j->pos >= j->len || j->ptr[j->pos] != '"') {
        qw4_set_err(err_msg_opt, err_cap, "'user' must be a non-empty UTF-8 string <= 256 bytes");
        return -1;
    }
    char ubuf[SCAR_QW4_USER_ID_MAX_BYTES + 1u];
    size_t ulen = 0u;
    if (scar_json_parse_string(j, ubuf, sizeof(ubuf), &ulen, 0) != 0 ||
        ulen == 0u || ulen > (size_t)SCAR_QW4_USER_ID_MAX_BYTES ||
        memchr(ubuf, '\0', ulen) != NULL) {
        scar_secure_zero_mem(ubuf, sizeof(ubuf));
        qw4_set_err(err_msg_opt, err_cap, "'user' must be a non-empty UTF-8 string <= 256 bytes");
        return -1;
    }
    uint64_t h = scar_qw4_user_id_to_cartridge_hash(ubuf, ulen);
    scar_secure_zero_mem(ubuf, sizeof(ubuf));
    if (h == 0ULL) {
        qw4_set_err(err_msg_opt, err_cap, "invalid 'user' identifier");
        return -1;
    }
    *out_hash = h;
    return 0;
}

int scar_qw4_parse_uscar_wipe_request_json_ex(
    const uint8_t* body,
    size_t body_len,
    ScarQw4UscarWipeRequest* out_req,
    char* err_msg_opt,
    size_t err_cap
) {
    if (out_req != NULL) memset(out_req, 0, sizeof(*out_req));
    if (body == NULL || body_len == 0u || body_len > SCAR_QW4_ADMIN_SMALL_MAX_BODY_BYTES || out_req == NULL) {
        qw4_set_err(err_msg_opt, err_cap, "empty or oversized wipe request body");
        return -1;
    }
    ScarJsonCursor j = { body, body_len, 0u };
    scar_json_skip_ws(&j);
    if (j.pos >= j.len || j.ptr[j.pos] != '{') {
        qw4_set_err(err_msg_opt, err_cap, "wipe request body must be a JSON object");
        return -1;
    }
    j.pos++;
    scar_json_skip_ws(&j);
    if (j.pos >= j.len || j.ptr[j.pos] == '}') {
        qw4_set_err(err_msg_opt, err_cap, "missing required 'cartridge_hash', 'user', or 'scope'");
        return -1;
    }

    int seen_hash = 0, seen_user = 0, seen_scope = 0;
    ScarQw4UscarWipeRequest parsed;
    memset(&parsed, 0, sizeof(parsed));
    for (;;) {
        char k[32];
        if (scar_json_parse_string(&j, k, sizeof(k), NULL, 0) != 0) {
            qw4_set_err(err_msg_opt, err_cap, "malformed JSON key");
            return -1;
        }
        scar_json_skip_ws(&j);
        if (j.pos >= j.len || j.ptr[j.pos] != ':') {
            qw4_set_err(err_msg_opt, err_cap, "expected ':'");
            return -1;
        }
        j.pos++;
        scar_json_skip_ws(&j);
        if (strcmp(k, "cartridge_hash") == 0) {
            if (seen_hash || seen_user || seen_scope) {
                qw4_set_err(err_msg_opt, err_cap, "specify exactly one of 'cartridge_hash', 'user', or 'scope'");
                return -1;
            }
            if (qw4_json_parse_nonzero_hash_u64(&j, &parsed.cartridge_hash, err_msg_opt, err_cap) != 0) {
                return -1;
            }
            parsed.kind = SCAR_QW4_WIPE_TARGET_HASH;
            seen_hash = 1;
        } else if (strcmp(k, "user") == 0) {
            if (seen_hash || seen_user || seen_scope) {
                qw4_set_err(err_msg_opt, err_cap, "specify exactly one of 'cartridge_hash', 'user', or 'scope'");
                return -1;
            }
            if (qw4_json_parse_user_id_hash_u64(&j, &parsed.cartridge_hash, err_msg_opt, err_cap) != 0) {
                return -1;
            }
            parsed.kind = SCAR_QW4_WIPE_TARGET_HASH;
            seen_user = 1;
        } else if (strcmp(k, "scope") == 0) {
            if (seen_hash || seen_user || seen_scope) {
                qw4_set_err(err_msg_opt, err_cap, "specify exactly one of 'cartridge_hash', 'user', or 'scope'");
                return -1;
            }
            char sbuf[32];
            size_t slen = 0u;
            if (scar_json_parse_string(&j, sbuf, sizeof(sbuf), &slen, 0) != 0 ||
                slen != 8u || memcmp(sbuf, "auto_rrr", 8u) != 0) {
                qw4_set_err(err_msg_opt, err_cap, "'scope' must be \"auto_rrr\"");
                return -1;
            }
            parsed.kind           = SCAR_QW4_WIPE_TARGET_AUTO_RRR;
            parsed.cartridge_hash = 0ULL;
            seen_scope = 1;
        } else {
            qw4_set_err(err_msg_opt, err_cap, "unknown field (only 'cartridge_hash', 'user', or 'scope' allowed)");
            return -1;
        }
        scar_json_skip_ws(&j);
        if (j.pos < j.len && j.ptr[j.pos] == ',') { j.pos++; scar_json_skip_ws(&j); continue; }
        if (j.pos < j.len && j.ptr[j.pos] == '}') { j.pos++; break; }
        qw4_set_err(err_msg_opt, err_cap, "malformed wipe request JSON");
        return -1;
    }
    scar_json_skip_ws(&j);
    const int n_targets = seen_hash + seen_user + seen_scope;
    if (j.pos != j.len || n_targets != 1 ||
        (parsed.kind == SCAR_QW4_WIPE_TARGET_HASH && parsed.cartridge_hash == 0ULL)) {
        qw4_set_err(err_msg_opt, err_cap, "trailing data or missing wipe target");
        return -1;
    }
    *out_req = parsed;
    return 0;
}

int scar_qw4_parse_uscar_wipe_request_json(
    const uint8_t* body,
    size_t body_len,
    uint64_t* out_cartridge_hash,
    char* err_msg_opt,
    size_t err_cap
) {
    if (out_cartridge_hash != NULL) *out_cartridge_hash = 0ULL;
    if (out_cartridge_hash == NULL) return -1;
    ScarQw4UscarWipeRequest wreq;
    if (scar_qw4_parse_uscar_wipe_request_json_ex(body, body_len, &wreq, err_msg_opt, err_cap) != 0) {
        return -1;
    }
    if (wreq.kind != SCAR_QW4_WIPE_TARGET_HASH || wreq.cartridge_hash == 0ULL) {
        qw4_set_err(err_msg_opt, err_cap, "single-hash wipe parser requires 'cartridge_hash' or 'user'");
        return -1;
    }
    *out_cartridge_hash = wreq.cartridge_hash;
    return 0;
}

void scar_qw4_uscar_remember_request_free(ScarQw4UscarRememberRequest* req) {
    if (req == NULL) return;
    if (req->text != NULL) {
        scar_secure_zero_mem(req->text, req->text_len);
        free(req->text);
    }
    memset(req, 0, sizeof(*req));
}

int scar_qw4_parse_uscar_remember_request_json(
    const uint8_t* body,
    size_t body_len,
    ScarQw4UscarRememberRequest* out_req,
    char* err_msg_opt,
    size_t err_cap
) {
    if (out_req != NULL) memset(out_req, 0, sizeof(*out_req));
    if (body == NULL || body_len == 0u || body_len > SCAR_QW4_USCAR_REMEMBER_MAX_BODY_BYTES || out_req == NULL) {
        qw4_set_err(err_msg_opt, err_cap, "empty or oversized remember request body");
        return -1;
    }
    out_req->rank         = (uint16_t)SCAR_QW4_USCAR_DEFAULT_RANK;
    out_req->kappa        = SCAR_QW4_USCAR_REMEMBER_KAPPA_F32;
    out_req->ridge_lambda = SCAR_QW4_USCAR_RIDGE_LAMBDA_F32;

    ScarJsonCursor j = { body, body_len, 0u };
    scar_json_skip_ws(&j);
    if (j.pos >= j.len || j.ptr[j.pos] != '{') {
        qw4_set_err(err_msg_opt, err_cap, "remember request body must be a JSON object");
        return -1;
    }
    j.pos++;
    scar_json_skip_ws(&j);
    if (j.pos >= j.len || j.ptr[j.pos] == '}') {
        qw4_set_err(err_msg_opt, err_cap, "missing required 'cartridge_hash' and 'text'");
        return -1;
    }

    int seen_hash = 0, seen_user = 0, seen_text = 0, seen_rank = 0, seen_kappa = 0, seen_lam = 0;
    for (;;) {
        char k[32];
        if (scar_json_parse_string(&j, k, sizeof(k), NULL, 0) != 0) {
            qw4_set_err(err_msg_opt, err_cap, "malformed JSON key");
            goto fail;
        }
        scar_json_skip_ws(&j);
        if (j.pos >= j.len || j.ptr[j.pos] != ':') {
            qw4_set_err(err_msg_opt, err_cap, "expected ':'");
            goto fail;
        }
        j.pos++;
        scar_json_skip_ws(&j);

        if (strcmp(k, "cartridge_hash") == 0) {
            if (seen_hash || seen_user) {
                qw4_set_err(err_msg_opt, err_cap, "specify exactly one of 'cartridge_hash' or 'user'");
                goto fail;
            }
            if (qw4_json_parse_nonzero_hash_u64(&j, &out_req->cartridge_hash, err_msg_opt, err_cap) != 0) goto fail;
            if ((out_req->cartridge_hash & SCAR_QW4_RRR_DRAIN_HASH_MASK) == SCAR_QW4_RRR_DRAIN_HASH_BASE) {
                qw4_set_err(err_msg_opt, err_cap, "'cartridge_hash' is in reserved auto-RRR drain range");
                goto fail;
            }
            seen_hash = 1;
        } else if (strcmp(k, "user") == 0) {
            if (seen_hash || seen_user) {
                qw4_set_err(err_msg_opt, err_cap, "specify exactly one of 'cartridge_hash' or 'user'");
                goto fail;
            }
            if (qw4_json_parse_user_id_hash_u64(&j, &out_req->cartridge_hash, err_msg_opt, err_cap) != 0) goto fail;
            seen_user = 1;
        } else if (strcmp(k, "text") == 0) {
            if (seen_text) { qw4_set_err(err_msg_opt, err_cap, "duplicate 'text'"); goto fail; }
            if (j.pos >= j.len || j.ptr[j.pos] != '"' ||
                qw4_json_read_alloc_string_bounded(&j, 32768u, &out_req->text, &out_req->text_len) != 0 ||
                out_req->text_len == 0u ||
                memchr(out_req->text, '\0', out_req->text_len) != NULL ||
                !qw4_utf8_is_valid_span((const uint8_t*)out_req->text, out_req->text_len)) {
                qw4_set_err(err_msg_opt, err_cap, "'text' must be a non-empty UTF-8 string <= 32768 bytes");
                goto fail;
            }
            seen_text = 1;
        } else if (strcmp(k, "rank") == 0) {
            if (seen_rank) { qw4_set_err(err_msg_opt, err_cap, "duplicate 'rank'"); goto fail; }
            uint64_t rv = 0ULL;
            if (scar_json_parse_u64(&j, &rv) != 0 || rv < 1ULL || rv > 16ULL ||
                (j.pos < j.len && (j.ptr[j.pos] == '.' || j.ptr[j.pos] == 'e' || j.ptr[j.pos] == 'E'))) {
                qw4_set_err(err_msg_opt, err_cap, "'rank' must be an integer in [1, 16]");
                goto fail;
            }
            out_req->rank = (uint16_t)rv;
            seen_rank = 1;
        } else if (strcmp(k, "kappa") == 0) {
            if (seen_kappa) { qw4_set_err(err_msg_opt, err_cap, "duplicate 'kappa'"); goto fail; }
            double kv = 0.0;
            if (scar_json_parse_f64(&j, &kv) != 0 || !scar_isfinite_f64(kv) || kv < -0.5 || kv > 0.99) {
                qw4_set_err(err_msg_opt, err_cap, "'kappa' must be finite in [-0.5, 0.99]");
                goto fail;
            }
            out_req->kappa = (float)kv;
            seen_kappa = 1;
        } else if (strcmp(k, "ridge_lambda") == 0) {
            if (seen_lam) { qw4_set_err(err_msg_opt, err_cap, "duplicate 'ridge_lambda'"); goto fail; }
            double lv = 0.0;
            if (scar_json_parse_f64(&j, &lv) != 0 || !scar_isfinite_f64(lv) || lv < 1.0e-5 || lv > 10.0) {
                qw4_set_err(err_msg_opt, err_cap, "'ridge_lambda' must be finite in [1e-5, 10.0]");
                goto fail;
            }
            out_req->ridge_lambda = (float)lv;
            seen_lam = 1;
        } else {
            qw4_set_err(err_msg_opt, err_cap, "unknown field in remember request");
            goto fail;
        }

        scar_json_skip_ws(&j);
        if (j.pos < j.len && j.ptr[j.pos] == ',') { j.pos++; scar_json_skip_ws(&j); continue; }
        if (j.pos < j.len && j.ptr[j.pos] == '}') { j.pos++; break; }
        qw4_set_err(err_msg_opt, err_cap, "malformed remember request JSON");
        goto fail;
    }

    scar_json_skip_ws(&j);
    if (j.pos != j.len || (seen_hash + seen_user) != 1 || !seen_text) {
        qw4_set_err(err_msg_opt, err_cap, "trailing data or missing required 'cartridge_hash'/'user' and 'text'");
        goto fail;
    }
    return 0;

fail:
    scar_qw4_uscar_remember_request_free(out_req);
    return -1;
}

enum {
    QW4_XML_MAX_PARAMS    = 64u,
    QW4_XML_MAX_IDENT_LEN = 128u,
    QW4_XML_IDENT_BUF_CAP = QW4_XML_MAX_IDENT_LEN + 1u
};

static int qw4_is_ascii_ws(uint8_t c) {
    return (c == ' ' || c == '\t' || c == '\r' || c == '\n') ? 1 : 0;
}

size_t scar_qw4_visible_stop_scan_floor(
    const char* raw,
    size_t raw_len,
    int enable_thinking
) {
    if (enable_thinking == 0 || raw == NULL || raw_len == 0u) {
        return 0u;
    }
    size_t p = 0u;
    while (p < raw_len && qw4_is_ascii_ws((uint8_t)raw[p])) p++;
    const size_t rem = raw_len - p;
    if (rem == 0u) {
        /* Pure leading ASCII whitespace is still a valid prefix of ws* "<think>" -> defer non-think stops. */
        return raw_len;
    }
    if (rem < (size_t)SCAR_QW4_THINK_OPEN_TAG_LEN) {
        return (memcmp(raw + p, SCAR_QW4_THINK_OPEN_TAG, rem) == 0) ? raw_len : 0u;
    }
    if (memcmp(raw + p, SCAR_QW4_THINK_OPEN_TAG, (size_t)SCAR_QW4_THINK_OPEN_TAG_LEN) != 0) {
        return 0u;
    }
    const size_t body = p + (size_t)SCAR_QW4_THINK_OPEN_TAG_LEN;
    const uint8_t* close_ptr = scar_find_bytes(
        (const uint8_t*)(raw + body), raw_len - body,
        (const uint8_t*)SCAR_QW4_THINK_CLOSE_TAG, (size_t)SCAR_QW4_THINK_CLOSE_TAG_LEN);
    if (close_ptr == NULL) {
        return raw_len;
    }
    size_t floor_pos = (size_t)(close_ptr - (const uint8_t*)raw) + (size_t)SCAR_QW4_THINK_CLOSE_TAG_LEN;
    while (floor_pos < raw_len && qw4_is_ascii_ws((uint8_t)raw[floor_pos])) {
        floor_pos++;
    }
    return floor_pos;
}

static inline int qw4_xml_ident_byte_valid(uint8_t c) {
    return (c > 0x20u && c != 0x7Fu && c != (uint8_t)'<' && c != (uint8_t)'>') ? 1 : 0;
}

static int qw4_xml_ident_valid(const char* p, size_t n) {
    if (p == NULL || n == 0u || n > (size_t)QW4_XML_MAX_IDENT_LEN) return 0;
    for (size_t i = 0u; i < n; ++i) {
        if (!qw4_xml_ident_byte_valid((uint8_t)p[i])) return 0;
    }
    return qw4_utf8_is_valid_span((const uint8_t*)p, n);
}

/* Atomically formats historical OpenAI tool_call as Qwen4 native XML <function=...><parameter=...>...</parameter></function>.
 * Returns 0 on full success (appended to dst), or -1 on any schema/injection/parse issue (dst untouched, caller uses JSON). */
static int qw4_try_append_tool_call_xml(Qw4StrBuf* dst, const char* fn_name, const char* fn_args) {
    if (dst == NULL || fn_name == NULL || !qw4_xml_ident_valid(fn_name, strlen(fn_name))) return -1;

    Qw4StrBuf tmp;
    sb_init(&tmp);
    char* seen_keys[QW4_XML_MAX_PARAMS];
    uint32_t n_seen = 0u;
    int rc = -1;

    sb_append_str(&tmp, "<tool_call>\n<function=");
    sb_append_str(&tmp, fn_name);
    sb_append_str(&tmp, ">\n");

    if (fn_args != NULL && fn_args[0] != '\0') {
        ScarJsonCursor aj = { (const uint8_t*)fn_args, strlen(fn_args), 0u };
        scar_json_skip_ws(&aj);
        if (aj.pos >= aj.len || aj.ptr[aj.pos] != '{') goto cleanup;
        aj.pos++;
        scar_json_skip_ws(&aj);
        if (aj.pos < aj.len && aj.ptr[aj.pos] == '}') {
            aj.pos++;
        } else {
            for (;;) {
                if (n_seen >= (uint32_t)QW4_XML_MAX_PARAMS) goto cleanup;
                char* pk = NULL;
                if (qw4_json_read_alloc_string(&aj, &pk) != 0) goto cleanup;
                size_t pk_len = strlen(pk);
                if (!qw4_xml_ident_valid(pk, pk_len)) { free(pk); goto cleanup; }
                int dup = 0;
                for (uint32_t s = 0u; s < n_seen; ++s) {
                    if (strcmp(seen_keys[s], pk) == 0) { dup = 1; break; }
                }
                if (dup) { free(pk); goto cleanup; }
                seen_keys[n_seen++] = pk;

                scar_json_skip_ws(&aj);
                if (aj.pos >= aj.len || aj.ptr[aj.pos] != ':') goto cleanup;
                aj.pos++;
                scar_json_skip_ws(&aj);
                if (aj.pos >= aj.len) goto cleanup;

                char* pv_alloc = NULL;
                const char* vp = NULL;
                size_t vlen = 0u;
                if (aj.ptr[aj.pos] == '"') {
                    if (qw4_json_read_alloc_string(&aj, &pv_alloc) != 0) goto cleanup;
                    vp   = pv_alloc;
                    vlen = strlen(pv_alloc);
                } else {
                    size_t v0 = aj.pos;
                    if (scar_json_skip_value(&aj, 1) != 0) goto cleanup;
                    vp   = (const char*)(aj.ptr + v0);
                    vlen = aj.pos - v0;
                }

                /* Block all XML & ChatML special-token framing injection inside historical multi-turn tool arguments */
                static const struct { const char* tag; size_t len; } kForbiddenFraming[] = {
                    { "<function=",      10u }, { "</function>",      11u },
                    { "<parameter=",     11u }, { "</parameter>",     12u },
                    { "<tool_call>",     11u }, { "</tool_call>",     12u },
                    { "<tool_response>", 15u }, { "</tool_response>", 16u },
                    { "<tools>",          7u }, { "</tools>",          8u },
                    { QW4_CHATML_THINK_OPEN, SCAR_QW4_THINK_OPEN_TAG_LEN }, { SCAR_QW4_THINK_CLOSE_TAG, SCAR_QW4_THINK_CLOSE_TAG_LEN },
                    { QW4_CHATML_IM_START,   sizeof(QW4_CHATML_IM_START)   - 1u }, { QW4_CHATML_IM_END, sizeof(QW4_CHATML_IM_END) - 1u },
                    { "<|endoftext|>",   13u }
                };
                int has_forbidden = 0;
                for (size_t fi = 0u; fi < sizeof(kForbiddenFraming) / sizeof(kForbiddenFraming[0]); ++fi) {
                    if ((const char*)scar_find_bytes(vp, vlen, kForbiddenFraming[fi].tag, kForbiddenFraming[fi].len) != NULL) {
                        has_forbidden = 1;
                        break;
                    }
                }
                if (has_forbidden) {
                    free(pv_alloc);
                    goto cleanup;
                }

                sb_append_str(&tmp, "<parameter=");
                sb_append_mem(&tmp, pk, pk_len);
                sb_append_str(&tmp, ">\n");
                sb_append_mem(&tmp, vp, vlen);
                sb_append_str(&tmp, "\n</parameter>\n");
                free(pv_alloc);

                scar_json_skip_ws(&aj);
                if (aj.pos < aj.len && aj.ptr[aj.pos] == ',') { aj.pos++; scar_json_skip_ws(&aj); continue; }
                if (aj.pos < aj.len && aj.ptr[aj.pos] == '}') { aj.pos++; break; }
                goto cleanup;
            }
        }
        scar_json_skip_ws(&aj);
        if (aj.pos != aj.len) goto cleanup;
    }

    sb_append_str(&tmp, "</function>\n</tool_call>");
    if (tmp.err || tmp.data == NULL) goto cleanup;
    sb_append_mem(dst, tmp.data, tmp.len);
    rc = 0;

cleanup:
    for (uint32_t s = 0u; s < n_seen; ++s) free(seen_keys[s]);
    sb_free(&tmp);
    return rc;
}

/* Appends raw bytes replacing every '<' with "\u003c" so JSON string literals inside ChatML
 * cannot inject framing tags (</tool_call>, <|im_end|>, <|im_start|>) while staying 100% RFC-8259 valid. */
static void qw4_sb_append_no_lt_json(Qw4StrBuf* sb, const char* s, size_t n) {
    size_t i = 0u;
    while (i < n) {
        size_t start = i;
        while (i < n && s[i] != '<') i++;
        if (i > start) sb_append_mem(sb, s + start, i - start);
        if (i < n && s[i] == '<') {
            sb_append_mem(sb, "\\u003c", 6u);
            i++;
        }
    }
}

static void qw4_sb_append_json_str_no_lt(Qw4StrBuf* sb, const char* s, size_t n) {
    Qw4StrBuf tmp;
    sb_init(&tmp);
    sb_append_json_str(&tmp, s, n);
    if (tmp.err || tmp.data == NULL) {
        sb->err = 1;
    } else {
        qw4_sb_append_no_lt_json(sb, tmp.data, tmp.len);
    }
    sb_free(&tmp);
}

static int qw4_is_valid_json_object_str(const char* s, size_t n) {
    if (s == NULL || n < 2u || memchr(s, '\0', n) != NULL) return 0;
    ScarJsonCursor aj = { (const uint8_t*)s, n, 0u };
    scar_json_skip_ws(&aj);
    if (aj.pos >= aj.len || aj.ptr[aj.pos] != '{') return 0;
    if (scar_json_skip_value(&aj, 0) != 0) return 0;
    scar_json_skip_ws(&aj);
    return (aj.pos == aj.len) ? 1 : 0;
}

static void qw4_append_tool_call_json_fallback(Qw4StrBuf* sb, const char* fn_name, const char* fn_args) {
    sb_append_str(sb, "<tool_call>\n{\"name\": ");
    qw4_sb_append_json_str_no_lt(sb, fn_name, strlen(fn_name));
    sb_append_str(sb, ", \"arguments\": ");
    if (fn_args == NULL || fn_args[0] == '\0') {
        sb_append_str(sb, "{}");
    } else {
        size_t alen = strlen(fn_args);
        if (qw4_is_valid_json_object_str(fn_args, alen)) {
            /* Valid RFC-8259 object: '<' can only occur inside string literals, so \u003c is strictly valid */
            qw4_sb_append_no_lt_json(sb, fn_args, alen);
        } else {
            qw4_sb_append_json_str_no_lt(sb, fn_args, alen);
        }
    }
    sb_append_str(sb, "}\n</tool_call>");
}

static void qw4_append_tools_system_block(
    Qw4StrBuf* sb,
    const char* tools_raw_json,
    ScarQw4ToolChoiceMode tc_mode,
    const char* tc_name_opt
) {
    if (tools_raw_json == NULL || tools_raw_json[0] == '\0' || tc_mode == SCAR_QW4_TOOL_CHOICE_NONE) return;
    sb_append_str(sb,
        "\n\n# Tools\n\n"
        "You have access to the following functions:\n\n"
        "<tools>\n");
    if (tc_mode == SCAR_QW4_TOOL_CHOICE_NAMED && tc_name_opt != NULL && tc_name_opt[0] != '\0') {
        const char* obj_p = NULL;
        size_t obj_l = 0u;
        if (qw4_tools_json_find_fn(tools_raw_json, tc_name_opt, strlen(tc_name_opt), &obj_p, &obj_l) && obj_p != NULL) {
            sb_append_mem(sb, obj_p, obj_l);
            sb_append_mem(sb, "\n", 1u);
        }
    } else {
        /* Emit each tool element (one per line if array, or raw JSON fallback) */
        ScarJsonCursor j = { (const uint8_t*)tools_raw_json, strlen(tools_raw_json), 0u };
        scar_json_skip_ws(&j);
        if (j.pos < j.len && j.ptr[j.pos] == '[') {
            j.pos++;
            scar_json_skip_ws(&j);
            while (j.pos < j.len && j.ptr[j.pos] != ']') {
                size_t s0 = j.pos;
                if (scar_json_skip_value(&j, 0) != 0) break;
                sb_append_mem(sb, (const char*)(j.ptr + s0), j.pos - s0);
                sb_append_mem(sb, "\n", 1u);
                scar_json_skip_ws(&j);
                if (j.pos < j.len && j.ptr[j.pos] == ',') { j.pos++; scar_json_skip_ws(&j); }
            }
        } else {
            sb_append_str(sb, tools_raw_json);
            sb_append_mem(sb, "\n", 1u);
        }
    }
    sb_append_str(sb,
        "</tools>\n\n"
        "If you choose to call a function ONLY reply in the following format with NO suffix:\n\n"
        "<tool_call>\n"
        "<function=example_function_name>\n"
        "<parameter=example_parameter_1>\n"
        "value_1\n"
        "</parameter>\n"
        "</function>\n"
        "</tool_call>");
    if (tc_mode == SCAR_QW4_TOOL_CHOICE_REQUIRED) {
        sb_append_str(sb, "\n\nYou MUST call one of the provided functions in your response.");
    } else if (tc_mode == SCAR_QW4_TOOL_CHOICE_NAMED && tc_name_opt != NULL && tc_name_opt[0] != '\0') {
        sb_append_str(sb, "\n\nYou MUST call the function ");
        sb_append_str(sb, tc_name_opt);
        sb_append_str(sb, " in your response.");
    }
}

static int qw4_role_is_sys_or_dev(const char* role) {
    return (role != NULL && (strcmp(role, "system") == 0 || strcmp(role, "developer") == 0)) ? 1 : 0;
}

/* Wave 1A: Single-source canonical assistant turn header + content + tool_call renderers shared identically
 * between scar_qw4_format_chat_prompt_ex (Turn k+1 history) and scar_qw4_cache_capture_post_turn_ex (Turn k capture). */
static void qw4_append_assistant_turn_head(
    Qw4StrBuf* sb,
    int enable_thinking,
    const char* content_opt,
    size_t content_len
) {
    sb_append_str(sb, QW4_CHATML_IM_START "assistant\n");
    const size_t think_len = sizeof(QW4_CHATML_THINK_OPEN) - 1u;
    if (!enable_thinking &&
        !(content_opt != NULL && content_len >= think_len &&
          memcmp(content_opt, QW4_CHATML_THINK_OPEN, think_len) == 0)) {
        sb_append_str(sb, QW4_CHATML_NO_THINK_PRIMER);
    }
    if (content_opt != NULL && content_len > 0u) {
        sb_append_mem(sb, content_opt, content_len);
    }
}

static int qw4_append_assistant_tool_call_item(
    Qw4StrBuf* sb,
    const char* content_opt,
    size_t content_len,
    uint32_t tc_emitted,
    const char* fn_name,
    const char* fn_args
) {
    if (fn_name == NULL || fn_name[0] == '\0') return 0;
    if (tc_emitted > 0u || (content_opt != NULL && content_len > 0u && content_opt[content_len - 1u] != '\n')) {
        sb_append_mem(sb, "\n", 1u);
    }
    if (qw4_try_append_tool_call_xml(sb, fn_name, fn_args) != 0) {
        qw4_append_tool_call_json_fallback(sb, fn_name, fn_args);
    }
    return 1;
}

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
) {
    if (ops == NULL || ops->ctx == NULL || cache == NULL || bpe == NULL ||
        prompt_toks == NULL || n_prompt == 0u ||
        turn_prefix_toks == 0u || turn_prefix_toks >= n_prompt ||
        (n_gen > 0u && gen_toks == NULL)) {
        return 0;
    }
    if (wire_content_len == 0u && num_tool_calls == 0u) return 0;
    if (wire_content_len > 0u) {
        if (wire_content_opt == NULL || wire_content_len > SCAR_QW4_AGENT_MAX_STRBUF ||
            memchr(wire_content_opt, '\0', wire_content_len) != NULL) {
            return 0;
        }
    }
    if (num_tool_calls > 0u && tool_calls_opt == NULL) return 0;

    ScarQw4ModelInfo info;
    memset(&info, 0, sizeof(info));
    if (ops->get_info(ops->ctx, &info) != 0) return 0;
    const uint32_t nb = (info.num_ring_banks > 0u) ? info.num_ring_banks : 1u;
    if (scar_qw4_validate_route_ids_ex(prompt_route_ids_opt, prompt_route_tags_opt, n_prompt, nb, info.ring_banks) != 0) {
        return 0;
    }

    /* Verify exact assistant turn header ("<|im_start|>assistant\n") at turn_prefix_toks */
    const char* asst_hdr = QW4_CHATML_IM_START "assistant\n";
    const size_t asst_hdr_len = sizeof(QW4_CHATML_IM_START "assistant\n") - 1u;
    uint32_t hdr_toks[32];
    size_t hdr_n = scar_bpe_encode_bytes(bpe, (const uint8_t*)asst_hdr, asst_hdr_len, hdr_toks, 32u);
    if (hdr_n == 0u || hdr_n > 32u || hdr_n > (size_t)(n_prompt - turn_prefix_toks) ||
        memcmp(prompt_toks + turn_prefix_toks, hdr_toks, hdr_n * sizeof(uint32_t)) != 0) {
        return 0;
    }

    Qw4StrBuf sb;
    sb_init(&sb);
    qw4_append_assistant_turn_head(&sb, enable_thinking, wire_content_opt, wire_content_len);
    uint32_t tc_emitted = 0u;
    for (uint32_t i = 0u; i < num_tool_calls; ++i) {
        tc_emitted += (uint32_t)qw4_append_assistant_tool_call_item(
            &sb, wire_content_opt, wire_content_len, tc_emitted,
            tool_calls_opt[i].name, tool_calls_opt[i].arguments_json);
    }
    sb_append_str(&sb, QW4_CHATML_TURN_CLOSE);
    if (sb.err || sb.data == NULL || sb.len == 0u) {
        sb_free(&sb);
        return 0;
    }

    if (turn_prefix_toks >= SCAR_QW4_PREFIX_CACHE_MAX_TOKENS) {
        sb_free(&sb);
        return 0;
    }
    size_t max_canon = (size_t)(SCAR_QW4_PREFIX_CACHE_MAX_TOKENS - turn_prefix_toks);
    uint32_t* canon_toks = NULL;
    size_t canon_sz = 0u;
    if (scar_bpe_encode_alloc_capped(
            bpe, (const uint8_t*)sb.data, sb.len, max_canon, &canon_toks, &canon_sz) != 0) {
        sb_free(&sb);
        return 0;
    }
    sb_free(&sb);
    uint32_t canon_n = (uint32_t)canon_sz;
    uint64_t total_u64 = (uint64_t)turn_prefix_toks + (uint64_t)canon_n;
    if (total_u64 > (uint64_t)SCAR_QW4_PREFIX_CACHE_MAX_TOKENS || total_u64 > SCAR_QW4_STATE_MAX_STEP_IDX) {
        free(canon_toks);
        return 0;
    }
    uint32_t total = (uint32_t)total_u64;
    if (!qw4_cache_snapshot_fits(ops, cache, total,
                                 prompt_route_ids_opt != NULL ? 1 : 0,
                                 prompt_route_tags_opt != NULL ? 1 : 0, 0, NULL)) {
        free(canon_toks);
        return 0;
    }

    /* Guarantee zero cross-boundary BPE merge across turn_prefix_toks (full assistant header identity) */
    if (canon_sz < hdr_n || memcmp(canon_toks, hdr_toks, hdr_n * sizeof(uint32_t)) != 0) {
        free(canon_toks);
        return 0;
    }

    uint32_t prompt_tail = n_prompt - turn_prefix_toks;
    uint64_t actual_stepped64 = (uint64_t)prompt_tail + (uint64_t)stepped_gen;
    uint64_t live_toks64      = (uint64_t)prompt_tail + (uint64_t)n_gen;
    uint64_t lim64            = (actual_stepped64 < live_toks64) ? actual_stepped64 : live_toks64;
    if ((uint64_t)canon_n < lim64) lim64 = (uint64_t)canon_n;
    uint32_t cmp_lim = (uint32_t)lim64;
    uint32_t lcp = 0u;
    int prompt_tail_all_ctx = 1;
    if (prompt_route_ids_opt != NULL) {
        for (uint32_t i = 0u; i < prompt_tail; ++i) {
            if (prompt_route_ids_opt[turn_prefix_toks + i] != 0u ||
                (prompt_route_tags_opt != NULL && prompt_route_tags_opt[turn_prefix_toks + i] != 0u)) {
                prompt_tail_all_ctx = 0;
                break;
            }
        }
    }
    while (lcp < cmp_lim) {
        uint32_t live_tok = (lcp < prompt_tail) ? prompt_toks[turn_prefix_toks + lcp] : gen_toks[lcp - prompt_tail];
        if (canon_toks[lcp] != live_tok) break;
        lcp++;
    }

    const size_t think_len = sizeof(QW4_CHATML_THINK_OPEN) - 1u;
    int non_think_raw_tag = (!enable_thinking && wire_content_opt != NULL && wire_content_len >= think_len &&
                             memcmp(wire_content_opt, QW4_CHATML_THINK_OPEN, think_len) == 0) ? 1 : 0;

    uint32_t* full_canon_toks   = (uint32_t*)malloc((size_t)total * sizeof(uint32_t));
    uint8_t*  full_canon_routes = (prompt_route_ids_opt != NULL) ? (uint8_t*)calloc((size_t)total, 1u) : NULL;
    uint32_t* full_canon_tags   = (prompt_route_tags_opt != NULL) ? (uint32_t*)calloc((size_t)total, sizeof(uint32_t)) : NULL;
    if (full_canon_toks == NULL ||
        (prompt_route_ids_opt != NULL && full_canon_routes == NULL) ||
        (prompt_route_tags_opt != NULL && full_canon_tags == NULL)) {
        free(canon_toks);
        free(full_canon_toks);
        free(full_canon_routes);
        free(full_canon_tags);
        return 0;
    }
    memcpy(full_canon_toks, prompt_toks, (size_t)turn_prefix_toks * sizeof(uint32_t));
    memcpy(full_canon_toks + turn_prefix_toks, canon_toks, (size_t)canon_n * sizeof(uint32_t));
    if (full_canon_routes != NULL) {
        /* Prompt prefix retains exact structural routes; canonical assistant turn is 100% Bank 0 (CtxRing) */
        memcpy(full_canon_routes, prompt_route_ids_opt, (size_t)turn_prefix_toks);
    }
    if (full_canon_tags != NULL) {
        memcpy(full_canon_tags, prompt_route_tags_opt, (size_t)turn_prefix_toks * sizeof(uint32_t));
    }
    free(canon_toks);

    /* Regime A: Live-State Fast Path (strictly forbidden if ephemeral ThinkRing was written, speculative overstepped, or routes diverged!) */
    int live_dirty = 0;
    int ready_to_capture = 0;
    if (!live_think_touched && stepped_gen <= n_gen && prompt_tail_all_ctx && !non_think_raw_tag &&
        (uint64_t)lcp == actual_stepped64 && actual_stepped64 < (uint64_t)canon_n) {
        uint32_t rem = canon_n - lcp;
        if (rem <= SCAR_QW4_POST_TURN_RECONCILE_MAX_TOKENS) {
            ScarQw4StepMetrics tm;
            memset(&tm, 0, sizeof(tm));
            if (ops->prefill_tokens(ops->ctx, full_canon_toks + turn_prefix_toks + lcp, rem,
                                    SCAR_QW4_STEP_SKIP_READOUT, NULL, &tm) != 0 ||
                ops->clear_recent_tokens(ops->ctx) != 0) {
                (void)ops->reset_state(ops->ctx);
                free(full_canon_toks);
                free(full_canon_routes);
                free(full_canon_tags);
                return -1;
            }
            if (tm.step_idx + 1ULL == total_u64) {
                ready_to_capture = 1;
            } else {
                live_dirty = 1;
            }
        }
    }

    if (!ready_to_capture) {
        /* Regime B: Bounded 1-Turn Canonical Reconcile from cached prefix >= turn_prefix_toks (no stat pollution!) */
        const uint8_t* base_snap = NULL;
        size_t base_len = 0u;
        uint32_t base_m = qw4_prefix_cache_find_longest_internal(
            cache, full_canon_toks, full_canon_routes, full_canon_tags, total, /*count_stats=*/0, &base_snap, &base_len);
        if (base_m < turn_prefix_toks || base_m >= total || base_snap == NULL || base_len == 0u ||
            (total - base_m) > SCAR_QW4_POST_TURN_RECONCILE_MAX_TOKENS) {
            qw4_prefix_clear_borrow(cache);
            if (live_dirty) (void)ops->reset_state(ops->ctx);
            free(full_canon_toks);
            free(full_canon_routes);
            free(full_canon_tags);
            return 0;
        }

        int lrc = ops->load_state_mem(ops->ctx, base_snap, base_len, 1);
        qw4_prefix_clear_borrow(cache);
        if (lrc != 0) {
            (void)ops->reset_state(ops->ctx);
            free(full_canon_toks);
            free(full_canon_routes);
            free(full_canon_tags);
            return -1;
        }

        ScarQw4StepMetrics tm;
        memset(&tm, 0, sizeof(tm));
        uint32_t dirty_tag_mask = 0u;
        if (qw4_prefill_routed_span(ops, &info, full_canon_toks + base_m,
                                    full_canon_routes != NULL ? (full_canon_routes + base_m) : NULL,
                                    full_canon_tags != NULL ? (full_canon_tags + base_m) : NULL,
                                    total - base_m, SCAR_QW4_STEP_SKIP_READOUT, &dirty_tag_mask, &tm, NULL) != 0 ||
            ops->clear_recent_tokens(ops->ctx) != 0) {
            qw4_clear_dirty_bank_tags(ops, &dirty_tag_mask);
            (void)ops->reset_state(ops->ctx);
            free(full_canon_toks);
            free(full_canon_routes);
            free(full_canon_tags);
            return -1;
        }
        qw4_clear_dirty_bank_tags(ops, &dirty_tag_mask);
        if (tm.step_idx + 1ULL == total_u64) {
            ready_to_capture = 1;
        }
    }

    int cached = 0;
    if (ready_to_capture) {
        if (pre_capture_hook_opt != NULL && pre_capture_hook_opt(ops, total, hook_ctx_opt) != 0) {
            (void)ops->reset_state(ops->ctx);
            free(full_canon_toks);
            free(full_canon_routes);
            free(full_canon_tags);
            return -1;
        }
        cached = qw4_cache_capture_snapshot(ops, cache, full_canon_toks, full_canon_routes, full_canon_tags, total, 0, 0);
    }
    free(full_canon_toks);
    free(full_canon_routes);
    free(full_canon_tags);
    return cached;
}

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
) {
    return scar_qw4_cache_capture_post_turn_routed(
        ops, cache, bpe, prompt_toks, NULL, NULL, n_prompt, turn_prefix_toks,
        gen_toks, n_gen, stepped_gen, 0, enable_thinking,
        wire_content_opt, wire_content_len, tool_calls_opt, num_tool_calls, NULL, NULL);
}

/* Wave 2D-2: Injection-proof structural tool-call correlation & classification helpers (zero content regexes). */
typedef struct {
    char*    id;
    char*    fn_name;
    uint32_t path_tag;
    int      has_path;
    int      consumed;
} Qw4ToolCallHistEntry;

static int qw4_extract_artifact_path_tag(const char* fn_args, uint32_t* out_tag) {
    if (out_tag != NULL) *out_tag = 0u;
    if (fn_args == NULL || fn_args[0] == '\0') return 0;
    static const char* const k_path_keys[7] = {
        "path", "file_path", "filepath", "filename", "target_file", "AbsolutePath", "TargetFile"
    };
    const size_t alen = strlen(fn_args);
    for (size_t ki = 0u; ki < 7u; ++ki) {
        const uint8_t* vp = NULL;
        size_t vl = 0u;
        if (qw4_json_obj_find_field((const uint8_t*)fn_args, alen,
                                    k_path_keys[ki], strlen(k_path_keys[ki]), 0, &vp, &vl) != 0 &&
            vp != NULL && vl >= 2u && vp[0] == '"') {
            ScarJsonCursor vc = { vp, vl, 0u };
            char* pstr = NULL;
            size_t plen = 0u;
            if (qw4_json_read_alloc_string_bounded(&vc, 4096u, &pstr, &plen) == 0 && plen > 0u) {
                if (out_tag != NULL) {
                    *out_tag = scar_hash_bytes_fnv1a32_nonzero((const uint8_t*)pstr, plen);
                }
                free(pstr);
                return 1;
            }
            free(pstr);
        }
    }
    return 0;
}

static void qw4_classify_tool_span(
    const char* fn_name,
    int has_path,
    uint32_t path_tag,
    uint8_t* out_role,
    uint32_t* out_tag
) {
    *out_role = SCAR_QW4_SPAN_ROLE_TOOL;
    *out_tag  = 0u;
    if (fn_name != NULL && fn_name[0] != '\0') {
        static const char* const k_diag_tools[23] = {
            "run_command", "bash", "shell", "exec", "execute", "terminal",
            "run_tests", "run_test", "test", "pytest", "cargo_test",
            "make", "build", "compile", "lint", "check", "typecheck",
            "command_status", "grep", "grep_search", "ripgrep", "find_by_name", "search"
        };
        for (size_t i = 0u; i < 23u; ++i) {
            if (strcmp(fn_name, k_diag_tools[i]) == 0) {
                *out_role = SCAR_QW4_SPAN_ROLE_DIAG;
                *out_tag  = 0u;
                return;
            }
        }
        static const char* const k_art_tools[19] = {
            "read_file", "view_file", "view_file_outline", "view_code_item",
            "open_file", "get_file", "cat", "write_file", "write_to_file",
            "edit_file", "replace_file_content", "multi_replace_file_content",
            "patch_file", "apply_patch", "create_file", "read", "write",
            "edit", "str_replace_editor"
        };
        for (size_t i = 0u; i < 19u; ++i) {
            if (strcmp(fn_name, k_art_tools[i]) == 0) {
                *out_role = SCAR_QW4_SPAN_ROLE_ARTIFACT;
                /* Emit tag = 0 when path is missing so unrelated pathless calls never supersede each other */
                *out_tag  = has_path ? path_tag : 0u;
                return;
            }
        }
    }
    if (has_path) {
        *out_role = SCAR_QW4_SPAN_ROLE_ARTIFACT;
        *out_tag  = path_tag;
    }
}

int scar_qw4_format_chat_prompt_spans_ex(
    const ScarQw4ChatRequest* req,
    uint32_t span_flags,
    char** out_prompt,
    size_t* out_prompt_len,
    size_t* out_sys_prefix_bytes_opt,
    size_t* out_turn_prefix_bytes_opt,
    ScarQw4PromptSpan** out_spans_opt,
    uint32_t* out_num_spans_opt
) {
    if (out_prompt != NULL) *out_prompt = NULL;
    if (out_prompt_len != NULL) *out_prompt_len = 0u;
    if (out_sys_prefix_bytes_opt != NULL) *out_sys_prefix_bytes_opt = 0u;
    if (out_turn_prefix_bytes_opt != NULL) *out_turn_prefix_bytes_opt = 0u;
    if (out_spans_opt != NULL) *out_spans_opt = NULL;
    if (out_num_spans_opt != NULL) *out_num_spans_opt = 0u;
    if (req == NULL || req->messages == NULL || req->num_messages == 0u ||
        out_prompt == NULL || out_prompt_len == NULL) {
        return -1;
    }
    if ((span_flags & ~(SCAR_QW4_SPAN_OPT_SPECIALIZE | SCAR_QW4_SPAN_OPT_GOAL)) != 0u) return -1;

    uint32_t tool_msgs = 0u;
    for (uint32_t i = 0u; i < req->num_messages; ++i) {
        if (req->messages[i].role == NULL || req->messages[i].role[0] == '\0') return -1;
        if (strcmp(req->messages[i].role, "tool") == 0) tool_msgs++;
    }

    const int want_spec = ((span_flags & SCAR_QW4_SPAN_OPT_SPECIALIZE) != 0u) ? 1 : 0;
    const int want_goal = ((span_flags & SCAR_QW4_SPAN_OPT_GOAL) != 0u) ? 1 : 0;
    ScarQw4PromptSpan* spans = NULL;
    uint32_t n_spans = 0u;
    uint32_t max_spans = tool_msgs + (want_goal ? 1u : 0u);
    if (out_spans_opt != NULL && max_spans > 0u) {
        spans = (ScarQw4PromptSpan*)calloc((size_t)max_spans, sizeof(ScarQw4PromptSpan));
        if (spans == NULL) return -1;
    }

    Qw4ToolCallHistEntry* tc_hist = NULL;
    size_t tc_hist_len = 0u;
    size_t tc_hist_cap = 0u;
    size_t last_asst_tc_start = 0u;
    int    prev_was_asst_with_tc = 0;
    int    goal_emitted = 0;

    Qw4StrBuf sb;
    sb_init(&sb);

    size_t sys_prefix_b  = 0u;
    size_t turn_prefix_b = 0u;
    uint32_t start_idx = 0u;
    int has_tools = (req->tool_choice_mode != SCAR_QW4_TOOL_CHOICE_NONE &&
                     qw4_tools_json_has_entries(req->tools_raw_json)) ? 1 : 0;
    int has_lead_sys = qw4_role_is_sys_or_dev(req->messages[0].role);

    if (has_lead_sys || has_tools) {
        sb_append_str(&sb, QW4_CHATML_IM_START "system\n");
        if (has_lead_sys) {
            int emitted_any = 0;
            while (start_idx < req->num_messages && qw4_role_is_sys_or_dev(req->messages[start_idx].role)) {
                const char* c = req->messages[start_idx].content;
                if (c != NULL && c[0] != '\0') {
                    if (emitted_any) sb_append_str(&sb, "\n\n");
                    sb_append_str(&sb, c);
                    emitted_any = 1;
                }
                start_idx++;
            }
        } else {
            sb_append_str(&sb, "You are a helpful assistant.");
        }
        if (has_tools) {
            qw4_append_tools_system_block(&sb, req->tools_raw_json, req->tool_choice_mode, req->tool_choice_name);
        }
        sb_append_str(&sb, QW4_CHATML_TURN_CLOSE);
        sys_prefix_b = sb.len;
    }

    for (uint32_t i = start_idx; i < req->num_messages; ++i) {
        const ScarQw4ChatMessage* m = &req->messages[i];
        if (strcmp(m->role, "tool") == 0) {
            /* Qwen4/Qwen3 ChatML wraps consecutive tool responses inside a single user turn;
             * framing (<|im_start|>user\n, inter-tool \n, <|im_end|>\n) stays strictly in CtxRing (Bank 0). */
            int prev_is_tool = (i > start_idx && strcmp(req->messages[i - 1u].role, "tool") == 0);
            int next_is_tool = (i + 1u < req->num_messages && strcmp(req->messages[i + 1u].role, "tool") == 0);
            if (!prev_is_tool) sb_append_str(&sb, QW4_CHATML_IM_START "user\n");
            else               sb_append_mem(&sb, "\n", 1u);
            size_t span_lo = sb.len;
            sb_append_str(&sb, "<tool_response>\n");
            sb_append_str(&sb, m->content);
            sb_append_str(&sb, "\n</tool_response>");
            size_t span_hi = sb.len;
            if (spans != NULL && span_hi > span_lo && n_spans < max_spans) {
                uint8_t  s_role = SCAR_QW4_SPAN_ROLE_TOOL;
                uint32_t s_tag  = 0u;
                if (want_spec) {
                    Qw4ToolCallHistEntry* matched = NULL;
                    if (m->tool_call_id != NULL && m->tool_call_id[0] != '\0') {
                        for (size_t k = tc_hist_len; k > 0u; --k) {
                            Qw4ToolCallHistEntry* e = &tc_hist[k - 1u];
                            if (!e->consumed && e->id != NULL && strcmp(e->id, m->tool_call_id) == 0) {
                                matched = e;
                                break;
                            }
                        }
                        if (matched == NULL) {
                            for (size_t k = tc_hist_len; k > 0u; --k) {
                                Qw4ToolCallHistEntry* e = &tc_hist[k - 1u];
                                if (e->id != NULL && strcmp(e->id, m->tool_call_id) == 0) {
                                    matched = e;
                                    break;
                                }
                            }
                        }
                    } else if (prev_was_asst_with_tc) {
                        for (size_t k = last_asst_tc_start; k < tc_hist_len; ++k) {
                            Qw4ToolCallHistEntry* e = &tc_hist[k];
                            if (e->consumed) continue;
                            if (m->name != NULL && m->name[0] != '\0' &&
                                e->fn_name != NULL && strcmp(e->fn_name, m->name) != 0) {
                                continue;
                            }
                            matched = e;
                            break;
                        }
                        if (matched == NULL) {
                            for (size_t k = last_asst_tc_start; k < tc_hist_len; ++k) {
                                if (!tc_hist[k].consumed) { matched = &tc_hist[k]; break; }
                            }
                        }
                    }
                    if (matched != NULL) matched->consumed = 1;
                    const char* eff_name = (matched != NULL && matched->fn_name != NULL && matched->fn_name[0] != '\0')
                        ? matched->fn_name : m->name;
                    qw4_classify_tool_span(eff_name,
                                           matched != NULL ? matched->has_path : 0,
                                           matched != NULL ? matched->path_tag : 0u,
                                           &s_role, &s_tag);
                }
                spans[n_spans].byte_lo   = span_lo;
                spans[n_spans].byte_hi   = span_hi;
                spans[n_spans].span_role = s_role;
                spans[n_spans].tag       = s_tag;
                n_spans++;
            }
            if (!next_is_tool) sb_append_str(&sb, QW4_CHATML_TURN_CLOSE);
        } else if (strcmp(m->role, "assistant") == 0) {
            size_t content_len = (m->content != NULL) ? strlen(m->content) : 0u;
            /* Wave B3/1A: Single-source canonical assistant turn head shared with scar_qw4_cache_capture_post_turn_ex */
            qw4_append_assistant_turn_head(&sb, req->enable_thinking, m->content, content_len);
            last_asst_tc_start = tc_hist_len;
            prev_was_asst_with_tc = 0;
            if (m->tool_calls_raw != NULL && m->tool_calls_raw[0] != '\0') {
                /* Render assistant historical OpenAI tool_calls as <tool_call> blocks with exact single-LF separation */
                uint32_t tc_emitted = 0u;
                ScarJsonCursor tj = { (const uint8_t*)m->tool_calls_raw, strlen(m->tool_calls_raw), 0u };
                scar_json_skip_ws(&tj);
                if (tj.pos < tj.len && tj.ptr[tj.pos] == '[') {
                    tj.pos++;
                    scar_json_skip_ws(&tj);
                    while (tj.pos < tj.len && tj.ptr[tj.pos] != ']') {
                        size_t o0 = tj.pos;
                        if (scar_json_skip_value(&tj, 0) != 0) break;
                        ScarJsonCursor obj = { tj.ptr + o0, tj.pos - o0, 0u };
                        char* tc_id   = NULL;
                        char* fn_name = NULL;
                        char* fn_args = NULL;
                        scar_json_skip_ws(&obj);
                        if (obj.pos < obj.len && obj.ptr[obj.pos] == '{') {
                            obj.pos++;
                            for (;;) {
                                char k[64];
                                if (scar_json_parse_string(&obj, k, sizeof(k), NULL, 0) != 0) break;
                                scar_json_skip_ws(&obj);
                                if (obj.pos >= obj.len || obj.ptr[obj.pos] != ':') break;
                                obj.pos++;
                                scar_json_skip_ws(&obj);
                                if (strcmp(k, "id") == 0) {
                                    free(tc_id);
                                    tc_id = NULL;
                                    if (scar_json_parse_null(&obj) != 0 &&
                                        qw4_json_read_alloc_string_bounded(&obj, 1024u, &tc_id, NULL) != 0) {
                                        if (scar_json_skip_value(&obj, 1) != 0) break;
                                    }
                                } else if (strcmp(k, "function") == 0 && obj.pos < obj.len && obj.ptr[obj.pos] == '{') {
                                    obj.pos++;
                                    for (;;) {
                                        char fk[64];
                                        if (scar_json_parse_string(&obj, fk, sizeof(fk), NULL, 0) != 0) break;
                                        scar_json_skip_ws(&obj);
                                        if (obj.pos >= obj.len || obj.ptr[obj.pos] != ':') break;
                                        obj.pos++;
                                        scar_json_skip_ws(&obj);
                                        if (strcmp(fk, "name") == 0) {
                                            free(fn_name);
                                            fn_name = NULL;
                                            (void)qw4_json_read_alloc_string(&obj, &fn_name);
                                        } else if (strcmp(fk, "arguments") == 0) {
                                            free(fn_args);
                                            fn_args = NULL;
                                            if (obj.pos < obj.len && obj.ptr[obj.pos] == '"') {
                                                (void)qw4_json_read_alloc_string(&obj, &fn_args);
                                            } else {
                                                size_t a0 = obj.pos;
                                                if (scar_json_skip_value(&obj, 2) == 0) {
                                                    fn_args = qw4_dup_mem((const char*)(obj.ptr + a0), obj.pos - a0);
                                                }
                                            }
                                        } else {
                                            (void)scar_json_skip_value(&obj, 2);
                                        }
                                        scar_json_skip_ws(&obj);
                                        if (obj.pos < obj.len && obj.ptr[obj.pos] == ',') { obj.pos++; continue; }
                                        if (obj.pos < obj.len && obj.ptr[obj.pos] == '}') { obj.pos++; break; }
                                        break;
                                    }
                                } else {
                                    if (scar_json_skip_value(&obj, 1) != 0) break;
                                }
                                scar_json_skip_ws(&obj);
                                if (obj.pos < obj.len && obj.ptr[obj.pos] == ',') { obj.pos++; continue; }
                                break;
                            }
                        }
                        tc_emitted += (uint32_t)qw4_append_assistant_tool_call_item(
                            &sb, m->content, content_len, tc_emitted, fn_name, fn_args);
                        if (want_spec && spans != NULL && fn_name != NULL && fn_name[0] != '\0') {
                            if (tc_hist_len == tc_hist_cap) {
                                size_t ncap = (tc_hist_cap == 0u) ? 8u : (tc_hist_cap * 2u);
                                Qw4ToolCallHistEntry* grown = (Qw4ToolCallHistEntry*)realloc(
                                    tc_hist, ncap * sizeof(Qw4ToolCallHistEntry));
                                if (grown != NULL) { tc_hist = grown; tc_hist_cap = ncap; }
                            }
                            if (tc_hist_len < tc_hist_cap) {
                                Qw4ToolCallHistEntry* e = &tc_hist[tc_hist_len++];
                                memset(e, 0, sizeof(*e));
                                e->id       = tc_id;
                                e->fn_name  = fn_name;
                                e->has_path = qw4_extract_artifact_path_tag(fn_args, &e->path_tag);
                                tc_id       = NULL;
                                fn_name     = NULL;
                                prev_was_asst_with_tc = 1;
                            }
                        }
                        free(tc_id);
                        free(fn_name);
                        free(fn_args);
                        scar_json_skip_ws(&tj);
                        if (tj.pos < tj.len && tj.ptr[tj.pos] == ',') { tj.pos++; scar_json_skip_ws(&tj); }
                    }
                }
            }
            sb_append_str(&sb, QW4_CHATML_TURN_CLOSE);
        } else {
            prev_was_asst_with_tc = 0;
            const char* wire_role = qw4_role_is_sys_or_dev(m->role) ? "system" : m->role;
            sb_append_str(&sb, QW4_CHATML_IM_START);
            sb_append_str(&sb, wire_role);
            sb_append_mem(&sb, "\n", 1u);
            size_t goal_lo = sb.len;
            sb_append_str(&sb, m->content);
            size_t goal_hi = sb.len;
            if (want_goal && !goal_emitted && strcmp(m->role, "user") == 0) {
                if (spans != NULL && goal_hi > goal_lo && n_spans < max_spans) {
                    spans[n_spans].byte_lo   = goal_lo;
                    spans[n_spans].byte_hi   = goal_hi;
                    spans[n_spans].span_role = SCAR_QW4_SPAN_ROLE_GOAL;
                    spans[n_spans].tag       = 0u;
                    n_spans++;
                }
                goal_emitted = 1;
            }
            sb_append_str(&sb, QW4_CHATML_TURN_CLOSE);
        }
    }

    for (size_t k = 0u; k < tc_hist_len; ++k) {
        free(tc_hist[k].id);
        free(tc_hist[k].fn_name);
    }
    free(tc_hist);

    turn_prefix_b = sb.len;
    sb_append_str(&sb, QW4_CHATML_IM_START "assistant\n");
    if (!req->enable_thinking) {
        sb_append_str(&sb, QW4_CHATML_NO_THINK_PRIMER);
    }
    if (sb.err || sb.data == NULL) {
        free(spans);
        sb_free(&sb);
        return -1;
    }
    if (out_sys_prefix_bytes_opt  != NULL) *out_sys_prefix_bytes_opt  = sys_prefix_b;
    if (out_turn_prefix_bytes_opt != NULL) *out_turn_prefix_bytes_opt = turn_prefix_b;
    if (out_spans_opt != NULL) {
        *out_spans_opt = spans;
        if (out_num_spans_opt != NULL) *out_num_spans_opt = n_spans;
    }
    *out_prompt     = sb.data;
    *out_prompt_len = sb.len;
    return 0;
}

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
) {
    if (out_route_ids == NULL || roles == NULL) return -1;
    if (roles->ctx_bank >= SCAR_QW4_MAX_RING_BANKS ||
        (roles->tool_bank  != SCAR_QW4_BANK_NONE && roles->tool_bank  >= SCAR_QW4_MAX_RING_BANKS) ||
        (roles->diag_bank  != SCAR_QW4_BANK_NONE && roles->diag_bank  >= SCAR_QW4_MAX_RING_BANKS) ||
        (roles->goal_bank  != SCAR_QW4_BANK_NONE && roles->goal_bank  >= SCAR_QW4_MAX_RING_BANKS) ||
        (roles->think_bank != SCAR_QW4_BANK_NONE && roles->think_bank >= SCAR_QW4_MAX_RING_BANKS)) {
        return -1;
    }
    if ((roles->has_supersede != 0u) != (out_route_tags_opt != NULL)) return -1;
    if (num_spans > 0u && spans == NULL) return -1;

    /* Validate all spans BEFORE touching output buffers (non-empty, sorted, disjoint, known role) */
    for (uint32_t i = 0u; i < num_spans; ++i) {
        if (spans[i].byte_lo >= spans[i].byte_hi || spans[i].byte_hi > prompt_len) return -1;
        if (i > 0u && spans[i].byte_lo < spans[i - 1u].byte_hi) return -1;
        uint8_t sr = spans[i].span_role;
        if (sr != SCAR_QW4_SPAN_ROLE_TOOL && sr != SCAR_QW4_SPAN_ROLE_ARTIFACT &&
            sr != SCAR_QW4_SPAN_ROLE_DIAG && sr != SCAR_QW4_SPAN_ROLE_GOAL) {
            return -1;
        }
        if (spans[i].tag != 0u && sr != SCAR_QW4_SPAN_ROLE_ARTIFACT) return -1;
    }
    if (n_toks == 0u) return (prompt_len == 0u) ? 0 : -1;
    if (bpe == NULL || prompt == NULL || ptoks == NULL) return -1;

    /* Single-pass BPE verification + fail-safe overlap containment across GOAL/DIAG/ARTIFACT/TOOL spans. */
    size_t byte_pos = 0u;
    uint32_t s_idx = 0u;
    uint32_t last_started_span = UINT32_MAX;
    uint32_t goal_toks_emitted = 0u;
    for (uint32_t k = 0u; k < n_toks; ++k) {
        const uint8_t* tp = NULL;
        uint32_t tlen = 0u;
        if (scar_bpe_token_bytes(bpe, ptoks[k], &tp, &tlen) != 0 || tp == NULL ||
            (size_t)tlen > prompt_len - byte_pos ||
            (tlen > 0u && memcmp(tp, prompt + byte_pos, (size_t)tlen) != 0)) {
            memset(out_route_ids, 0, (size_t)n_toks);
            if (out_route_tags_opt != NULL) memset(out_route_tags_opt, 0, (size_t)n_toks * sizeof(uint32_t));
            return -1;
        }
        uint8_t  route = roles->ctx_bank;
        uint32_t tag   = 0u;
        if (tlen > 0u && num_spans > 0u) {
            size_t tok_end = byte_pos + (size_t)tlen;
            while (s_idx < num_spans && spans[s_idx].byte_hi <= byte_pos) s_idx++;
            if (s_idx < num_spans && spans[s_idx].byte_lo < tok_end) {
                const ScarQw4PromptSpan* sp = &spans[s_idx];
                int first_tok_of_span = (last_started_span != s_idx) ? 1 : 0;
                last_started_span = s_idx;
                if (sp->span_role == SCAR_QW4_SPAN_ROLE_GOAL) {
                    if (roles->goal_bank != SCAR_QW4_BANK_NONE && goal_toks_emitted < (uint32_t)roles->goal_cap) {
                        route = roles->goal_bank;
                        goal_toks_emitted++;
                    }
                } else if (sp->span_role == SCAR_QW4_SPAN_ROLE_DIAG) {
                    if (roles->diag_bank != SCAR_QW4_BANK_NONE) {
                        route = roles->diag_bank;
                        if (first_tok_of_span) route |= SCAR_QW4_ROUTE_CLEAR_BEFORE;
                    } else if (roles->tool_bank != SCAR_QW4_BANK_NONE) {
                        route = roles->tool_bank;
                    }
                } else if (sp->span_role == SCAR_QW4_SPAN_ROLE_ARTIFACT) {
                    if (roles->tool_bank != SCAR_QW4_BANK_NONE) {
                        route = roles->tool_bank;
                        if (roles->has_supersede && sp->tag != 0u && out_route_tags_opt != NULL) {
                            tag = sp->tag;
                            if (first_tok_of_span) route |= SCAR_QW4_ROUTE_SUPERSEDE_BEFORE;
                        }
                    }
                } else if (sp->span_role == SCAR_QW4_SPAN_ROLE_TOOL) {
                    if (roles->tool_bank != SCAR_QW4_BANK_NONE) {
                        route = roles->tool_bank;
                    }
                }
            }
        }
        out_route_ids[k] = route;
        if (out_route_tags_opt != NULL) out_route_tags_opt[k] = tag;
        byte_pos += (size_t)tlen;
    }
    if (byte_pos != prompt_len) {
        memset(out_route_ids, 0, (size_t)n_toks);
        if (out_route_tags_opt != NULL) memset(out_route_tags_opt, 0, (size_t)n_toks * sizeof(uint32_t));
        return -1;
    }
    return 0;
}

int scar_qw4_format_chat_prompt_ex(
    const ScarQw4ChatRequest* req,
    char** out_prompt,
    size_t* out_prompt_len,
    size_t* out_sys_prefix_bytes_opt,
    size_t* out_turn_prefix_bytes_opt
) {
    return scar_qw4_format_chat_prompt_spans_ex(
        req, 0u, out_prompt, out_prompt_len, out_sys_prefix_bytes_opt, out_turn_prefix_bytes_opt, NULL, NULL);
}

int scar_qw4_format_chat_prompt(
    const ScarQw4ChatRequest* req,
    char** out_prompt,
    size_t* out_prompt_len,
    size_t* out_sys_prefix_bytes_opt
) {
    return scar_qw4_format_chat_prompt_ex(req, out_prompt, out_prompt_len, out_sys_prefix_bytes_opt, NULL);
}

/* ============================================================================
 * 5. Structured <think> + <tool_call> Output Parser (Hermes JSON + Qwen4 XML)
 * ============================================================================ */

/* Unconditional ownership transfer of heap-allocated name/args into out_tc.
 * Always frees name/args on any error so neither JSON nor XML callers can leak. */
static int qw4_init_tool_call(
    uint32_t call_idx,
    char* name,
    char* args,
    ScarQw4ToolCall* out_tc
) {
    memset(out_tc, 0, sizeof(*out_tc));
    if (name == NULL || name[0] == '\0') {
        free(name);
        free(args);
        return -1;
    }
    if (args == NULL) {
        args = qw4_dup_mem("{}", 2u);
        if (args == NULL) {
            free(name);
            return -1;
        }
    }
    char id_buf[32];
    (void)snprintf(id_buf, sizeof(id_buf), "call_scar_%u", call_idx);
    char* id = qw4_dup_mem(id_buf, strlen(id_buf));
    if (id == NULL) {
        free(name);
        free(args);
        return -1;
    }
    out_tc->id             = id;
    out_tc->name           = name;
    out_tc->arguments_json = args;
    return 0;
}

static int qw4_parse_tool_call_json_block(
    const char* raw,
    size_t raw_len,
    uint32_t call_idx,
    ScarQw4ToolCall* out_tc
) {
    memset(out_tc, 0, sizeof(*out_tc));
    ScarJsonCursor j = { (const uint8_t*)raw, raw_len, 0u };
    scar_json_skip_ws(&j);
    if (j.pos >= j.len || j.ptr[j.pos] != '{') return -1;
    j.pos++;
    scar_json_skip_ws(&j);
    if (j.pos < j.len && j.ptr[j.pos] == '}') return -1;

    char* name = NULL;
    char* args = NULL;
    for (;;) {
        char key[64];
        if (scar_json_parse_string(&j, key, sizeof(key), NULL, 0) != 0) goto fail;
        scar_json_skip_ws(&j);
        if (j.pos >= j.len || j.ptr[j.pos] != ':') goto fail;
        j.pos++;
        scar_json_skip_ws(&j);

        if (strcmp(key, "name") == 0) {
            free(name);
            name = NULL;
            if (qw4_json_read_alloc_string(&j, &name) != 0) goto fail;
        } else if (strcmp(key, "arguments") == 0) {
            free(args);
            args = NULL;
            if (j.pos < j.len && j.ptr[j.pos] == '"') {
                size_t args_len = 0u;
                if (qw4_json_read_alloc_string_bounded(&j, SCAR_QW4_AGENT_MAX_STRBUF, &args, &args_len) != 0 ||
                    !qw4_is_valid_json_object_str(args, args_len)) {
                    goto fail;
                }
            } else if (j.pos < j.len && j.ptr[j.pos] == '{') {
                size_t a0 = j.pos;
                if (scar_json_skip_value(&j, 1) != 0) goto fail;
                args = qw4_dup_mem((const char*)(j.ptr + a0), j.pos - a0);
                if (args == NULL) goto fail;
            } else {
                goto fail;
            }
        } else {
            if (scar_json_skip_value(&j, 1) != 0) goto fail;
        }
        scar_json_skip_ws(&j);
        if (j.pos < j.len && j.ptr[j.pos] == ',') { j.pos++; continue; }
        if (j.pos < j.len && j.ptr[j.pos] == '}') { j.pos++; break; }
        goto fail;
    }
    scar_json_skip_ws(&j);
    if (j.pos != j.len) goto fail;
    return qw4_init_tool_call(call_idx, name, args, out_tc);

fail:
    free(name);
    free(args);
    return -1;
}

/* Advances a JSON object cursor (positioned inside '{'...'}') by one key:value member.
 * Returns: 1 = read member (*out_krc==1 => short key in kbuf[0..*out_klen), 0 => long key skipped),
 *          0 = reached closing '}', -1 = syntax error (fail-closed). */
static int qw4_json_obj_next_field(
    ScarJsonCursor* j,
    char kbuf[QW4_XML_IDENT_BUF_CAP],
    size_t* out_klen,
    int* out_krc,
    const uint8_t** out_vptr,
    size_t* out_vlen,
    int depth
) {
    scar_json_skip_ws(j);
    if (j->pos >= j->len) return -1;
    if (j->ptr[j->pos] == '}') return 0;
    int krc = qw4_json_read_short_or_skip(j, kbuf, (size_t)QW4_XML_IDENT_BUF_CAP, out_klen);
    if (krc < 0) return -1;
    scar_json_skip_ws(j);
    if (j->pos >= j->len || j->ptr[j->pos] != ':') return -1;
    j->pos++;
    scar_json_skip_ws(j);
    size_t v0 = j->pos;
    if (scar_json_skip_value(j, depth) != 0) return -1;
    *out_krc  = krc;
    *out_vptr = j->ptr + v0;
    *out_vlen = j->pos - v0;
    scar_json_skip_ws(j);
    if (j->pos < j->len && j->ptr[j->pos] == ',') {
        j->pos++;
        scar_json_skip_ws(j);
        if (j->pos >= j->len || j->ptr[j->pos] == '}') return -1; /* forbid trailing comma */
        return 1;
    }
    if (j->pos < j->len && j->ptr[j->pos] == '}') return 1;
    return -1;
}

/* Finds the last value span for `want_key` inside a JSON object slice `[obj_ptr, obj_ptr + obj_len)`.
 * Returns 1 if found (populating *out_val_ptr / *out_val_len), 0 otherwise (fail-closed on malformed JSON). */
static int qw4_json_obj_find_field(
    const uint8_t* obj_ptr,
    size_t obj_len,
    const char* want_key,
    size_t want_len,
    int depth,
    const uint8_t** out_val_ptr,
    size_t* out_val_len
) {
    if (obj_ptr == NULL || obj_len == 0u || want_key == NULL) return 0;
    ScarJsonCursor j = { obj_ptr, obj_len, 0u };
    scar_json_skip_ws(&j);
    if (j.pos >= j.len || j.ptr[j.pos] != '{') return 0;
    j.pos++;
    int found = 0;
    const uint8_t* best_ptr = NULL;
    size_t best_len = 0u;
    for (;;) {
        char kbuf[QW4_XML_IDENT_BUF_CAP];
        size_t klen = 0u;
        int krc = 0;
        const uint8_t* vptr = NULL;
        size_t vlen = 0u;
        int nrc = qw4_json_obj_next_field(&j, kbuf, &klen, &krc, &vptr, &vlen, depth);
        if (nrc < 0) return 0;
        if (nrc == 0) break;
        if (krc == 1 && klen == want_len && memcmp(kbuf, want_key, want_len) == 0) {
            found = 1;
            best_ptr = vptr;
            best_len = vlen;
        }
    }
    if (!found) return 0;
    if (out_val_ptr != NULL) *out_val_ptr = best_ptr;
    if (out_val_len != NULL) *out_val_len = best_len;
    return 1;
}

/* Resolves which of the validated XML keys `keys[0..n_keys-1]` have schema `parameters.properties[key].type == "string"`
 * for `fn_name` in ONE single linear pass over `tools_raw_json_opt` (strictly O(M) per validated tool call). */
static void qw4_schema_resolve_string_params(
    const char* tools_raw_json_opt,
    size_t tools_raw_len,
    const char* fn_name,
    size_t fn_name_len,
    const char* const* keys,
    const size_t* key_lens,
    uint32_t n_keys,
    uint8_t* out_is_string
) {
    if (n_keys == 0u || out_is_string == NULL) return;
    memset(out_is_string, 0, n_keys);
    if (tools_raw_json_opt == NULL || tools_raw_len == 0u || fn_name == NULL ||
        fn_name_len > (size_t)QW4_XML_MAX_IDENT_LEN) {
        return;
    }
    ScarJsonCursor j = { (const uint8_t*)tools_raw_json_opt, tools_raw_len, 0u };
    scar_json_skip_ws(&j);
    if (j.pos >= j.len || j.ptr[j.pos] != '[') return;
    j.pos++;
    scar_json_skip_ws(&j);
    while (j.pos < j.len && j.ptr[j.pos] != ']') {
        size_t o0 = j.pos;
        if (scar_json_skip_value(&j, 0) != 0) return;
        const uint8_t* fn_ptr = NULL; size_t fn_len = 0u;
        const uint8_t* nm_ptr = NULL; size_t nm_len = 0u;
        if (qw4_json_obj_find_field(j.ptr + o0, j.pos - o0, "function", 8u, 1, &fn_ptr, &fn_len) &&
            qw4_json_obj_find_field(fn_ptr, fn_len, "name", 4u, 2, &nm_ptr, &nm_len)) {
            ScarJsonCursor nj = { nm_ptr, nm_len, 0u };
            char nm[QW4_XML_IDENT_BUF_CAP];
            size_t nml = 0u;
            if (scar_json_parse_string(&nj, nm, (size_t)QW4_XML_IDENT_BUF_CAP, &nml, 0) == 0 &&
                nml == fn_name_len && memcmp(nm, fn_name, fn_name_len) == 0) {
                const uint8_t* params_ptr = NULL; size_t params_len = 0u;
                const uint8_t* props_ptr  = NULL; size_t props_len  = 0u;
                if (!qw4_json_obj_find_field(fn_ptr, fn_len, "parameters", 10u, 2, &params_ptr, &params_len) ||
                    !qw4_json_obj_find_field(params_ptr, params_len, "properties", 10u, 3, &props_ptr, &props_len)) {
                    return;
                }
                ScarJsonCursor pj = { props_ptr, props_len, 0u };
                scar_json_skip_ws(&pj);
                if (pj.pos >= pj.len || pj.ptr[pj.pos] != '{') return;
                pj.pos++;
                for (;;) {
                    char pk[QW4_XML_IDENT_BUF_CAP];
                    size_t pkl = 0u;
                    int pkrc = 0;
                    const uint8_t* prop_ptr = NULL;
                    size_t prop_len = 0u;
                    int nrc = qw4_json_obj_next_field(&pj, pk, &pkl, &pkrc, &prop_ptr, &prop_len, 4);
                    if (nrc < 0) { memset(out_is_string, 0, n_keys); return; }
                    if (nrc == 0) break;
                    if (pkrc == 1) {
                        for (uint32_t ki = 0u; ki < n_keys; ++ki) {
                            if (key_lens[ki] == pkl && memcmp(keys[ki], pk, pkl) == 0) {
                                const uint8_t* type_ptr = NULL;
                                size_t type_len = 0u;
                                uint8_t is_str = 0u;
                                const int has_type_kw = qw4_json_obj_find_field(prop_ptr, prop_len, "type", 4u, 5, &type_ptr, &type_len);
                                if (has_type_kw) {
                                    ScarJsonCursor tj = { type_ptr, type_len, 0u };
                                    scar_json_skip_ws(&tj);
                                    char tv[QW4_XML_IDENT_BUF_CAP];
                                    size_t tvl = 0u;
                                    if (tj.pos < tj.len && tj.ptr[tj.pos] == '"') {
                                        if (scar_json_parse_string(&tj, tv, (size_t)QW4_XML_IDENT_BUF_CAP, &tvl, 0) == 0 &&
                                            tvl == 6u && memcmp(tv, "string", 6u) == 0) {
                                            is_str = 1u;
                                        }
                                    } else if (tj.pos < tj.len && tj.ptr[tj.pos] == '[') {
                                        /* Nullable JSON schema union: ["string"] -> 1, ["string","null"] -> 2 */
                                        tj.pos++;
                                        scar_json_skip_ws(&tj);
                                        int seen_str = 0, seen_null = 0, bad_arr = 0;
                                        uint32_t elems = 0u;
                                        if (tj.pos >= tj.len || tj.ptr[tj.pos] == ']') bad_arr = 1;
                                        while (!bad_arr && tj.pos < tj.len) {
                                            if (++elems > 16u ||
                                                scar_json_parse_string(&tj, tv, (size_t)QW4_XML_IDENT_BUF_CAP, &tvl, 0) != 0) {
                                                bad_arr = 1;
                                                break;
                                            }
                                            if (tvl == 6u && memcmp(tv, "string", 6u) == 0) seen_str = 1;
                                            else if (tvl == 4u && memcmp(tv, "null", 4u) == 0) seen_null = 1;
                                            else { bad_arr = 1; break; }
                                            scar_json_skip_ws(&tj);
                                            if (tj.pos < tj.len && tj.ptr[tj.pos] == ',') {
                                                tj.pos++;
                                                scar_json_skip_ws(&tj);
                                                if (tj.pos >= tj.len || tj.ptr[tj.pos] == ']') { bad_arr = 1; break; }
                                                continue;
                                            }
                                            if (tj.pos < tj.len && tj.ptr[tj.pos] == ']') {
                                                tj.pos++;
                                                scar_json_skip_ws(&tj);
                                                if (tj.pos != tj.len) bad_arr = 1;
                                                break;
                                            }
                                            bad_arr = 1;
                                            break;
                                        }
                                        if (!bad_arr && seen_str) {
                                            is_str = seen_null ? 2u : 1u;
                                        }
                                    }
                                }
                                if (is_str == 0u) {
                                    const uint8_t* enum_ptr = NULL;
                                    size_t enum_len = 0u;
                                    if (qw4_json_obj_find_field(prop_ptr, prop_len, "enum", 4u, 5, &enum_ptr, &enum_len)) {
                                        ScarJsonCursor ej = { enum_ptr, enum_len, 0u };
                                        scar_json_skip_ws(&ej);
                                        if (ej.pos < ej.len && ej.ptr[ej.pos] == '[') {
                                            ej.pos++;
                                            scar_json_skip_ws(&ej);
                                            int seen_str = 0, seen_null = 0, bad_arr = 0;
                                            uint32_t elems = 0u;
                                            if (ej.pos >= ej.len || ej.ptr[ej.pos] == ']') bad_arr = 1;
                                            while (!bad_arr && ej.pos < ej.len) {
                                                if (++elems > 1024u) {
                                                    bad_arr = 1;
                                                    break;
                                                }
                                                if (ej.ptr[ej.pos] == '"') {
                                                    if (scar_json_parse_string(&ej, NULL, 0u, NULL, 0) != 0) {
                                                        bad_arr = 1;
                                                        break;
                                                    }
                                                    seen_str = 1;
                                                } else if (scar_json_parse_null(&ej) == 0) {
                                                    seen_null = 1;
                                                } else {
                                                    bad_arr = 1;
                                                    break;
                                                }
                                                scar_json_skip_ws(&ej);
                                                if (ej.pos < ej.len && ej.ptr[ej.pos] == ',') {
                                                    ej.pos++;
                                                    scar_json_skip_ws(&ej);
                                                    if (ej.pos >= ej.len || ej.ptr[ej.pos] == ']') { bad_arr = 1; break; }
                                                    continue;
                                                }
                                                if (ej.pos < ej.len && ej.ptr[ej.pos] == ']') {
                                                    ej.pos++;
                                                    scar_json_skip_ws(&ej);
                                                    if (ej.pos != ej.len) bad_arr = 1;
                                                    break;
                                                }
                                                bad_arr = 1;
                                                break;
                                            }
                                            if (!bad_arr && seen_str) {
                                                is_str = seen_null ? 2u : 1u;
                                            }
                                        }
                                    } else {
                                        const uint8_t* const_ptr = NULL;
                                        size_t const_len = 0u;
                                        if (qw4_json_obj_find_field(prop_ptr, prop_len, "const", 5u, 5, &const_ptr, &const_len)) {
                                            ScarJsonCursor cj = { const_ptr, const_len, 0u };
                                            scar_json_skip_ws(&cj);
                                            if (cj.pos < cj.len && cj.ptr[cj.pos] == '"' &&
                                                scar_json_parse_string(&cj, NULL, 0u, NULL, 0) == 0) {
                                                scar_json_skip_ws(&cj);
                                                if (cj.pos == cj.len) {
                                                    is_str = 1u;
                                                }
                                            }
                                        } else if (!has_type_kw &&
                                                   !qw4_json_obj_find_field(prop_ptr, prop_len, "properties", 10u, 5, NULL, NULL) &&
                                                   !qw4_json_obj_find_field(prop_ptr, prop_len, "items", 5u, 5, NULL, NULL)) {
                                            /* Declared untyped {} (QW4_GN_ANY): PDA emits JSON-quoted strings */
                                            is_str = 3u;
                                        }
                                    }
                                }
                                out_is_string[ki] = is_str; /* last-key-wins if schema duplicates property */
                                break;
                            }
                        }
                    }
                }
                return;
            }
        }
        scar_json_skip_ws(&j);
        if (j.pos < j.len && j.ptr[j.pos] == ',') { j.pos++; scar_json_skip_ws(&j); continue; }
        break;
    }
}

/* Appends an XML parameter value to args_sb as RFC-8259 JSON.
 * Never strips leading spaces/tabs (preserving code indentation!) and respects string schema declarations. */
static void qw4_append_xml_param_value_json(
    Qw4StrBuf* args_sb,
    const char* val,
    size_t vlen,
    int force_string
) {
    if (force_string == 2 && vlen == 4u && memcmp(val, "null", 4u) == 0) {
        sb_append_mem(args_sb, "null", 4u);
        return;
    }
    if ((force_string == 0 || force_string == 3) && vlen > 0u) {
        uint8_t b0 = (uint8_t)val[0];
        if (b0 == '{' || b0 == '[' || (force_string == 3 && b0 == '"')) {
            if (vlen >= 2u) {
                ScarJsonCursor vj = { (const uint8_t*)val, vlen, 0u };
                if (scar_json_skip_value(&vj, 0) == 0 && vj.pos == vlen) {
                    sb_append_mem(args_sb, val, vlen);
                    return;
                }
            }
        } else if ((vlen == 4u && memcmp(val, "true", 4u) == 0) ||
                   (vlen == 5u && memcmp(val, "false", 5u) == 0) ||
                   (vlen == 4u && memcmp(val, "null", 4u) == 0)) {
            sb_append_mem(args_sb, val, vlen);
            return;
        } else if (b0 == '-' || (b0 >= '0' && b0 <= '9')) {
            ScarJsonCursor vj = { (const uint8_t*)val, vlen, 0u };
            double num = 0.0;
            if (scar_json_parse_f64(&vj, &num) == 0 && vj.pos == vlen) {
                /* Emit validated raw numeric bytes verbatim (preserves exact 64-bit integer digits & -0) */
                sb_append_mem(args_sb, val, vlen);
                return;
            }
        }
    }
    sb_append_json_str(args_sb, val, vlen);
}

/* Strictly O(1): returns 1 if [p, end) starts with `prefix` (e.g. "<function=" or "<parameter=") followed by a valid
 * XML identifier (<= QW4_XML_MAX_IDENT_LEN bytes) and '>'. If out_after_gt_opt != NULL, stores pointer past '>'. */
static int qw4_xml_has_ident_tag_at(
    const char* p,
    const char* end,
    const char* prefix,
    size_t prefix_len,
    const char** out_after_gt_opt
) {
    if (p == NULL || end <= p || (size_t)(end - p) < prefix_len + 2u) return 0;
    if (memcmp(p, prefix, prefix_len) != 0) return 0;
    const char* id = p + prefix_len;
    size_t avail = (size_t)(end - id);
    size_t cap = (avail < (size_t)QW4_XML_IDENT_BUF_CAP) ? avail : (size_t)QW4_XML_IDENT_BUF_CAP;
    const char* gt = (const char*)memchr(id, '>', cap);
    if (gt == NULL || !qw4_xml_ident_valid(id, (size_t)(gt - id))) return 0;
    if (out_after_gt_opt != NULL) *out_after_gt_opt = gt + 1;
    return 1;
}

/* Strictly O(N) search for first `prefix` (e.g. "<function=" or "<parameter=") followed by valid ident + '>' in [lo, hi). */
static const char* qw4_xml_find_ident_tag(
    const char* lo,
    const char* hi,
    const char* prefix,
    size_t prefix_len,
    const char** out_after_gt_opt
) {
    const char* cur = lo;
    while (cur < hi) {
        const char* cand = (const char*)scar_find_bytes(cur, (size_t)(hi - cur), prefix, prefix_len);
        if (cand == NULL) return NULL;
        if (qw4_xml_has_ident_tag_at(cand, hi, prefix, prefix_len, out_after_gt_opt)) return cand;
        cur = cand + prefix_len;
    }
    return NULL;
}

/* Strictly O(N) detection of multi-<function> / <tool_call> / stray-</function> smuggling inside [val_start, close_tag),
 * while still allowing literal code strings such as `const char* s = "</parameter></function>";`. */
static int qw4_xml_val_has_function_smuggling(const char* val_start, const char* close_tag) {
    /* Pass A: on first </function>, run tail scans ONCE (strictly O(N)); on each </function>, check immediate </function>/<think>. */
    const char* first_fc = (const char*)scar_find_bytes(val_start, (size_t)(close_tag - val_start), "</function>", 11u);
    if (first_fc != NULL) {
        const char* tail = first_fc + 11u;
        if ((const char*)scar_find_bytes(tail, (size_t)(close_tag - tail), "<tool_call>", 11u) != NULL ||
            qw4_xml_find_ident_tag(tail, close_tag, "<function=",  10u, NULL) != NULL ||
            qw4_xml_find_ident_tag(tail, close_tag, "<parameter=", 11u, NULL) != NULL) {
            return 1;
        }
        const char* scan = first_fc;
        while (scan < close_tag) {
            const char* fc = (const char*)scar_find_bytes(scan, (size_t)(close_tag - scan), "</function>", 11u);
            if (fc == NULL) break;
            const char* after = fc + 11u;
            while (after < close_tag && qw4_is_ascii_ws((uint8_t)*after)) after++;
            if (((size_t)(close_tag - after) >= 11u && memcmp(after, "</function>", 11u) == 0) ||
                ((size_t)(close_tag - after) >= sizeof(QW4_CHATML_THINK_OPEN) - 1u &&
                 memcmp(after, QW4_CHATML_THINK_OPEN, sizeof(QW4_CHATML_THINK_OPEN) - 1u) == 0)) {
                return 1;
            }
            scan = after;
        }
    }

    /* Pass B: on first inner </parameter>, run tail scans ONCE for <tool_call> / <function=ID> (omitted </function>,
     * including prose between calls), and check each </parameter> for immediate <think>. */
    const char* first_pc = (const char*)scar_find_bytes(val_start, (size_t)(close_tag - val_start), "</parameter>", 12u);
    if (first_pc != NULL) {
        const char* ptail = first_pc + 12u;
        if ((const char*)scar_find_bytes(ptail, (size_t)(close_tag - ptail), "<tool_call>", 11u) != NULL ||
            qw4_xml_find_ident_tag(ptail, close_tag, "<function=", 10u, NULL) != NULL) {
            return 1;
        }
        const char* pscan = first_pc;
        while (pscan < close_tag) {
            const char* pc = (const char*)scar_find_bytes(pscan, (size_t)(close_tag - pscan), "</parameter>", 12u);
            if (pc == NULL) break;
            const char* after = pc + 12u;
            while (after < close_tag && qw4_is_ascii_ws((uint8_t)*after)) after++;
            if ((size_t)(close_tag - after) >= sizeof(QW4_CHATML_THINK_OPEN) - 1u &&
                memcmp(after, QW4_CHATML_THINK_OPEN, sizeof(QW4_CHATML_THINK_OPEN) - 1u) == 0) {
                return 1;
            }
            pscan = after;
        }
    }

    /* Pass C: any inner <tool_call> followed anywhere before close_tag by <function=ID> (omitted </parameter></function>). */
    const char* first_tc = (const char*)scar_find_bytes(val_start, (size_t)(close_tag - val_start), "<tool_call>", 11u);
    if (first_tc != NULL && qw4_xml_find_ident_tag(first_tc + 11u, close_tag, "<function=", 10u, NULL) != NULL) {
        return 1;
    }

    /* Pass D: any inner <function=ID> immediately followed (after ws) by <parameter=ID> (omitted </parameter></function><tool_call>). */
    const char* fscan = val_start;
    while (fscan < close_tag) {
        const char* after_gt = NULL;
        const char* fn = qw4_xml_find_ident_tag(fscan, close_tag, "<function=", 10u, &after_gt);
        if (fn == NULL) break;
        const char* after = after_gt;
        while (after < close_tag && qw4_is_ascii_ws((uint8_t)*after)) after++;
        if (qw4_xml_has_ident_tag_at(after, close_tag, "<parameter=", 11u, NULL)) {
            return 1;
        }
        fscan = after;
    }
    return 0;
}

/* Two-phase parser for Qwen4/Qwen3.5-Coder native XML tool call:
 *   <function=NAME>
 *   <parameter=KEY>
 *   VAL
 *   </parameter>
 *   </function>
 * Phase 1 validates ALL parameter bounds, identifiers, uniqueness, smuggling, and trailing bytes with ZERO
 * heap allocation and ZERO schema scans (preventing Theta(N*M) DoS on malformed blocks).
 * Phase 2 resolves `tools_raw_json_opt` ONCE per validated call and emits RFC-8259 JSON arguments. */
static int qw4_parse_tool_call_qwen4_xml_block(
    const char* raw,
    size_t raw_len,
    uint32_t call_idx,
    const char* tools_raw_json_opt,
    size_t tools_raw_len,
    ScarQw4ToolCall* out_tc
) {
    memset(out_tc, 0, sizeof(*out_tc));
    if (raw == NULL || raw_len == 0u) return -1;

    /* Trim outer ASCII whitespace only */
    const char* p = raw;
    size_t n = raw_len;
    while (n > 0u && qw4_is_ascii_ws((uint8_t)*p)) { p++; n--; }
    while (n > 0u && qw4_is_ascii_ws((uint8_t)p[n - 1u])) { n--; }

    /* Minimum: "<function=" (10) + 1-char name + ">" (1) + "</function>" (11) = 22 */
    if (n < 22u || memcmp(p, "<function=", 10u) != 0 || memcmp(p + n - 11u, "</function>", 11u) != 0) {
        return -1;
    }
    const char* fn_end = p + n - 11u;
    const char* fn_name_start = p + 10u;
    const char* fn_gt = (const char*)memchr(fn_name_start, '>', (size_t)(fn_end - fn_name_start));
    if (fn_gt == NULL) return -1;
    size_t fn_name_len = (size_t)(fn_gt - fn_name_start);
    if (!qw4_xml_ident_valid(fn_name_start, fn_name_len)) return -1;

    /* Phase 1: strictly O(block_len) validation with zero mallocs & zero schema scans */
    const char* seen_ptr[QW4_XML_MAX_PARAMS];
    size_t      seen_len[QW4_XML_MAX_PARAMS];
    const char* val_ptr[QW4_XML_MAX_PARAMS];
    size_t      val_len[QW4_XML_MAX_PARAMS];
    uint32_t    n_params = 0u;

    const char* cur = fn_gt + 1u;
    while (cur < fn_end) {
        while (cur < fn_end && qw4_is_ascii_ws((uint8_t)*cur)) cur++;
        if (cur == fn_end) break;
        if (n_params >= (uint32_t)QW4_XML_MAX_PARAMS) return -1;
        if ((size_t)(fn_end - cur) < 13u || memcmp(cur, "<parameter=", 11u) != 0) return -1;

        const char* k_start = cur + 11u;
        const char* k_gt = (const char*)memchr(k_start, '>', (size_t)(fn_end - k_start));
        if (k_gt == NULL) return -1;
        size_t k_len = (size_t)(k_gt - k_start);
        if (!qw4_xml_ident_valid(k_start, k_len)) return -1;

        for (uint32_t s = 0u; s < n_params; ++s) {
            if (seen_len[s] == k_len && memcmp(seen_ptr[s], k_start, k_len) == 0) return -1;
        }

        const char* val_start = k_gt + 1u;
        const char* scan = val_start;
        const char* close_tag = NULL;
        while (scan < fn_end) {
            const char* cand = (const char*)scar_find_bytes(scan, (size_t)(fn_end - scan), "</parameter>", 12u);
            if (cand == NULL) break;
            const char* after = cand + 12u;
            while (after < fn_end && qw4_is_ascii_ws((uint8_t)*after)) after++;
            if (after == fn_end || qw4_xml_has_ident_tag_at(after, fn_end, "<parameter=", 11u, NULL)) {
                close_tag = cand;
                break;
            }
            scan = after;
        }
        if (close_tag == NULL || qw4_xml_val_has_function_smuggling(val_start, close_tag)) return -1;

        /* Strip at most 1 leading \r?\n then at most 1 matching trailing newline (preserving all spaces/tabs
         * AND preserving a literal payload trailing '\r' when wrapped in plain LF '\n'!). */
        const char* vp = val_start;
        size_t vlen = (size_t)(close_tag - val_start);
        int lead_lf_only = 0;
        if (vlen >= 2u && vp[0] == '\r' && vp[1] == '\n') { vp += 2u; vlen -= 2u; }
        else if (vlen >= 1u && vp[0] == '\n')              { vp += 1u; vlen -= 1u; lead_lf_only = 1; }
        if (!lead_lf_only && vlen >= 2u && vp[vlen - 2u] == '\r' && vp[vlen - 1u] == '\n') { vlen -= 2u; }
        else if (vlen >= 1u && vp[vlen - 1u] == '\n')                                       { vlen -= 1u; }

        seen_ptr[n_params] = k_start;
        seen_len[n_params] = k_len;
        val_ptr[n_params]  = vp;
        val_len[n_params]  = vlen;
        n_params++;
        cur = close_tag + 12u;
    }

    while (cur < fn_end && qw4_is_ascii_ws((uint8_t)*cur)) cur++;
    if (cur != fn_end) return -1;

    /* Phase 2: resolve schema ONCE per validated tool call (bounded by <= SCAR_QW4_AGENT_MAX_TOOL_CALLS) */
    uint8_t is_str[QW4_XML_MAX_PARAMS];
    if (n_params > 0u) {
        qw4_schema_resolve_string_params(
            tools_raw_json_opt, tools_raw_len,
            fn_name_start, fn_name_len,
            seen_ptr, seen_len, n_params, is_str
        );
    }

    Qw4StrBuf args_sb;
    sb_init(&args_sb);
    sb_append_mem(&args_sb, "{", 1u);
    for (uint32_t pi = 0u; pi < n_params; ++pi) {
        if (pi > 0u) sb_append_mem(&args_sb, ",", 1u);
        sb_append_json_str(&args_sb, seen_ptr[pi], seen_len[pi]);
        sb_append_mem(&args_sb, ":", 1u);
        qw4_append_xml_param_value_json(&args_sb, val_ptr[pi], val_len[pi], (int)is_str[pi]);
        if (args_sb.err) goto fail;
    }
    sb_append_mem(&args_sb, "}", 1u);
    if (args_sb.err || args_sb.data == NULL) goto fail;

    char* name = qw4_dup_mem(fn_name_start, fn_name_len);
    if (name == NULL) goto fail;
    char* args = args_sb.data; /* ownership transferred to qw4_init_tool_call */
    args_sb.data = NULL;
    return qw4_init_tool_call(call_idx, name, args, out_tc);

fail:
    sb_free(&args_sb);
    return -1;
}

static int qw4_parse_tool_call_block(
    const char* raw,
    size_t raw_len,
    uint32_t call_idx,
    const char* tools_raw_json_opt,
    size_t tools_raw_len,
    ScarQw4ToolCall* out_tc
) {
    if (qw4_parse_tool_call_json_block(raw, raw_len, call_idx, out_tc) == 0) return 0;
    return qw4_parse_tool_call_qwen4_xml_block(raw, raw_len, call_idx, tools_raw_json_opt, tools_raw_len, out_tc);
}

static void qw4_trim_span(const char* s, size_t n, const char** out_p, size_t* out_n) {
    while (n > 0u && qw4_is_ascii_ws((uint8_t)*s)) { s++; n--; }
    while (n > 0u && qw4_is_ascii_ws((uint8_t)s[n - 1u])) { n--; }
    *out_p = s;
    *out_n = n;
}

static int qw4_sanitize_utf8_to_sb(const uint8_t* raw, size_t raw_len, Qw4StrBuf* sb) {
    static const char kRepl[3] = { (char)0xEF, (char)0xBF, (char)0xBD };
    size_t i = 0u;
    while (i < raw_len) {
        size_t elen = qw4_utf8_expected_len(raw[i]);
        if (elen >= 1u && elen <= raw_len - i && qw4_utf8_valid_seq(raw + i, elen)) {
            sb_append_mem(sb, (const char*)(raw + i), elen);
            i += elen;
        } else {
            sb_append_mem(sb, kRepl, 3u);
            i++;
        }
        if (sb->err) return -1;
    }
    return 0;
}

int scar_qw4_parse_assistant_output_opts(
    const char* raw_text,
    size_t raw_len,
    const char* tools_raw_json_opt,
    int allow_tool_calls,
    ScarQw4ParsedOutput* out_parsed
) {
    if (out_parsed == NULL) return -1;
    memset(out_parsed, 0, sizeof(*out_parsed));
    if (raw_text == NULL) raw_len = 0u;

    /* Sanitize UTF-8 first so non-streaming JSON responses never emit broken mid-codepoint BPE tails */
    Qw4StrBuf san_sb;
    sb_init(&san_sb);
    if (raw_len > 0u && qw4_sanitize_utf8_to_sb((const uint8_t*)raw_text, raw_len, &san_sb) != 0) {
        sb_free(&san_sb);
        return -1;
    }
    const char* base = (san_sb.data != NULL) ? san_sb.data : "";
    const size_t base_len = san_sb.len;

    Qw4StrBuf vis, reason;
    sb_init(&vis);
    sb_init(&reason);
    const char* cur = base;
    size_t rem = base_len;
    const size_t tools_raw_len = (tools_raw_json_opt != NULL) ? strlen(tools_raw_json_opt) : 0u;
    ScarQw4ToolCall tcs[SCAR_QW4_AGENT_MAX_TOOL_CALLS];
    uint32_t n_tc = 0u;

    /* Single left-to-right strictly O(N) scoped scan (exact structural parity with ScarQw4StreamDecoder):
     * whichever tag (<think> vs <tool_call>) opens first owns all inner bytes until its matching
     * closing tag, so <tool_call> inside <think> stays reasoning and <think> inside <tool_call>
     * never corrupts tool_calls JSON! When allow_tool_calls == 0 (tool_choice == "none"), tc_done=1. */
    const char* next_t  = NULL;
    const char* next_tc = NULL;
    int t_done  = 0;
    int tc_done = (allow_tool_calls == 0) ? 1 : 0;
    while (rem > 0u) {
        if (!t_done && (next_t == NULL || next_t < cur)) {
            next_t = (const char*)scar_find_bytes(cur, rem, QW4_CHATML_THINK_OPEN, sizeof(QW4_CHATML_THINK_OPEN) - 1u);
            if (next_t == NULL) t_done = 1;
        }
        if (!tc_done && (next_tc == NULL || next_tc < cur)) {
            next_tc = (const char*)scar_find_bytes(cur, rem, "<tool_call>", 11u);
            if (next_tc == NULL) tc_done = 1;
        }
        const char* t_open  = next_t;
        const char* tc_open = next_tc;
        if (t_open == NULL && tc_open == NULL) {
            sb_append_mem(&vis, cur, rem);
            break;
        }
        if (t_open != NULL && (tc_open == NULL || t_open < tc_open)) {
            if (t_open > cur) {
                sb_append_mem(&vis, cur, (size_t)(t_open - cur));
            }
            const char* after_open = t_open + SCAR_QW4_THINK_OPEN_TAG_LEN;
            size_t after_len = (size_t)((base + base_len) - after_open);
            const char* t_close = (const char*)scar_find_bytes(after_open, after_len, SCAR_QW4_THINK_CLOSE_TAG, SCAR_QW4_THINK_CLOSE_TAG_LEN);
            const char* r_seg = after_open;
            size_t r_len = (t_close != NULL) ? (size_t)(t_close - after_open) : after_len;
            if (r_len > 0u) {
                if (reason.len > 0u) sb_append_mem(&reason, "\n", 1u);
                sb_append_mem(&reason, r_seg, r_len);
            }
            if (t_close == NULL) {
                break;
            }
            cur = t_close + SCAR_QW4_THINK_CLOSE_TAG_LEN;
            rem = (size_t)((base + base_len) - cur);
        } else {
            if (tc_open > cur) {
                sb_append_mem(&vis, cur, (size_t)(tc_open - cur));
            }
            const char* body_start = tc_open + 11u;
            size_t body_rem = (size_t)((base + base_len) - body_start);
            const char* tc_close = (const char*)scar_find_bytes(body_start, body_rem, "</tool_call>", 12u);
            if (tc_close == NULL) {
                /* Unclosed <tool_call>: preserve raw text in visible content without crashing */
                sb_append_mem(&vis, tc_open, (size_t)((base + base_len) - tc_open));
                break;
            }
            ScarQw4ToolCall parsed_tc;
            if (n_tc < SCAR_QW4_AGENT_MAX_TOOL_CALLS &&
                qw4_parse_tool_call_block(body_start, (size_t)(tc_close - body_start), n_tc,
                                          tools_raw_json_opt, tools_raw_len, &parsed_tc) == 0) {
                tcs[n_tc++] = parsed_tc;
            } else {
                /* Malformed tool_call JSON/XML: keep in visible content so caller sees raw output */
                sb_append_mem(&vis, tc_open, (size_t)((tc_close + 12u) - tc_open));
            }
            cur = tc_close + 12u;
            rem = (size_t)((base + base_len) - cur);
        }
    }

    sb_free(&san_sb);
    if (vis.err || reason.err) {
        for (uint32_t i = 0u; i < n_tc; ++i) {
            free(tcs[i].id); free(tcs[i].name); free(tcs[i].arguments_json);
        }
        sb_free(&vis);
        sb_free(&reason);
        goto fail;
    }

    if (reason.len > 0u) {
        const char* rp = (reason.data != NULL) ? reason.data : "";
        size_t rn = reason.len;
        qw4_trim_span(rp, rn, &rp, &rn);
        if (rn > 0u) {
            out_parsed->reasoning_content = qw4_dup_mem(rp, rn);
            if (out_parsed->reasoning_content == NULL) {
                for (uint32_t i = 0u; i < n_tc; ++i) {
                    free(tcs[i].id); free(tcs[i].name); free(tcs[i].arguments_json);
                }
                sb_free(&vis);
                sb_free(&reason);
                goto fail;
            }
            out_parsed->reasoning_content_len = rn;
        }
    }
    sb_free(&reason);

    const char* vp = (vis.data != NULL) ? vis.data : "";
    size_t vn = vis.len;
    qw4_trim_span(vp, vn, &vp, &vn);
    out_parsed->content     = qw4_dup_mem(vp, vn);
    out_parsed->content_len = vn;
    sb_free(&vis);
    if (out_parsed->content == NULL) {
        for (uint32_t i = 0u; i < n_tc; ++i) {
            free(tcs[i].id); free(tcs[i].name); free(tcs[i].arguments_json);
        }
        goto fail;
    }

    if (n_tc > 0u) {
        out_parsed->tool_calls = (ScarQw4ToolCall*)malloc((size_t)n_tc * sizeof(ScarQw4ToolCall));
        if (out_parsed->tool_calls == NULL) {
            for (uint32_t i = 0u; i < n_tc; ++i) {
                free(tcs[i].id); free(tcs[i].name); free(tcs[i].arguments_json);
            }
            goto fail;
        }
        memcpy(out_parsed->tool_calls, tcs, (size_t)n_tc * sizeof(ScarQw4ToolCall));
        out_parsed->num_tool_calls = n_tc;
    }
    return 0;

fail:
    scar_qw4_parsed_output_free(out_parsed);
    return -1;
}

int scar_qw4_parse_assistant_output(
    const char* raw_text,
    size_t raw_len,
    ScarQw4ParsedOutput* out_parsed
) {
    return scar_qw4_parse_assistant_output_opts(raw_text, raw_len, NULL, 1, out_parsed);
}

/* ============================================================================
 * 6. Incremental 4-Byte UTF-8 + Delimiter Holdback Stream Decoder (SSE Safe)
 * ============================================================================ */

void scar_qw4_stream_decoder_init_ex(ScarQw4StreamDecoder* dec, int starts_in_think, int ignore_tool_calls) {
    if (dec == NULL) return;
    memset(dec, 0, sizeof(*dec));
    dec->in_think          = (starts_in_think != 0) ? 1 : 0;
    dec->ignore_tool_calls = (ignore_tool_calls != 0) ? 1 : 0;
}

void scar_qw4_stream_decoder_init(ScarQw4StreamDecoder* dec, int starts_in_think) {
    scar_qw4_stream_decoder_init_ex(dec, starts_in_think, 0);
}

/* Single-source SCAR_QW4_STREAM_CONTENT emitter with lossless O(1) leading/trailing ASCII WS holdback.
 * Suppresses leading WS (incl. "\n\n" after </think> and "\n" between <tool_call> blocks) before the first
 * non-WS content byte, preserves internal WS losslessly (flushing pending_ws[64] on >64 run or non-WS byte),
 * and allows scar_qw4_stream_decoder_finish() to discard trailing WS for byte-exact parity with qw4_trim_span(). */
static int qw4_stream_emit_content(
    ScarQw4StreamDecoder* dec,
    const char* s,
    size_t n,
    ScarQw4StreamEmitFn emit_fn,
    void* user_ctx
) {
    if (s == NULL || n == 0u || emit_fn == NULL) return 0;
    size_t i = 0u;
    while (i < n) {
        if (!dec->saw_content) {
            while (i < n && qw4_is_ascii_ws((uint8_t)s[i])) i++;
            if (i >= n) break;
            dec->saw_content = 1u;
        }
        if (qw4_is_ascii_ws((uint8_t)s[i])) {
            while (i < n && qw4_is_ascii_ws((uint8_t)s[i])) {
                if ((size_t)dec->pending_ws_len == sizeof(dec->pending_ws)) {
                    if (emit_fn(SCAR_QW4_STREAM_CONTENT, (const char*)dec->pending_ws,
                                (size_t)dec->pending_ws_len, user_ctx) != 0) {
                        return -1;
                    }
                    dec->pending_ws_len = 0u;
                }
                dec->pending_ws[dec->pending_ws_len++] = (uint8_t)s[i++];
            }
        } else {
            if (dec->pending_ws_len > 0u) {
                if (emit_fn(SCAR_QW4_STREAM_CONTENT, (const char*)dec->pending_ws,
                            (size_t)dec->pending_ws_len, user_ctx) != 0) {
                    return -1;
                }
                dec->pending_ws_len = 0u;
            }
            size_t run0 = i;
            while (i < n && !qw4_is_ascii_ws((uint8_t)s[i])) i++;
            if (emit_fn(SCAR_QW4_STREAM_CONTENT, s + run0, i - run0, user_ctx) != 0) return -1;
        }
    }
    return 0;
}

/* Emits validated complete UTF-8 spans without EVER splitting multi-byte codepoints!
 * All 4 XML delimiters (<think>, </think>, <tool_call>, </tool_call>) are pure ASCII (< 0x80). */
static int qw4_stream_flush_tag_hold(
    ScarQw4StreamDecoder* dec,
    ScarQw4StreamEmitFn emit_fn,
    void* user_ctx
) {
    if (dec->tag_hold_len == 0u) return 0;
    if (!dec->in_tool_call && emit_fn != NULL) {
        if (dec->in_think) {
            if (emit_fn(SCAR_QW4_STREAM_REASONING, dec->tag_hold, dec->tag_hold_len, user_ctx) != 0) return -1;
        } else {
            if (qw4_stream_emit_content(dec, dec->tag_hold, dec->tag_hold_len, emit_fn, user_ctx) != 0) return -1;
        }
    }
    dec->tag_hold_len = 0u;
    return 0;
}

static int qw4_stream_emit_tag_filtered(
    ScarQw4StreamDecoder* dec,
    const char* s,
    size_t n,
    int flush_all,
    ScarQw4StreamEmitFn emit_fn,
    void* user_ctx
) {
    static const char* kTags[4] = { QW4_CHATML_THINK_OPEN, SCAR_QW4_THINK_CLOSE_TAG, "<tool_call>", "</tool_call>" };
    static const size_t kLens[4] = { SCAR_QW4_THINK_OPEN_TAG_LEN, SCAR_QW4_THINK_CLOSE_TAG_LEN, 11u, 12u };

    size_t pos = 0u;
    while (pos < n) {
        if (dec->tag_hold_len == 0u) {
            if (s[pos] != '<') {
                /* Fast path: scan entire contiguous UTF-8 span until next '<' or end of validated buffer */
                size_t start = pos;
                while (pos < n && s[pos] != '<') pos++;
                if (!dec->in_tool_call && emit_fn != NULL) {
                    if (dec->in_think) {
                        if (emit_fn(SCAR_QW4_STREAM_REASONING, s + start, pos - start, user_ctx) != 0) return -1;
                    } else {
                        if (qw4_stream_emit_content(dec, s + start, pos - start, emit_fn, user_ctx) != 0) return -1;
                    }
                }
                continue;
            }
            /* Begin potential ASCII tag */
            dec->tag_hold[0]  = '<';
            dec->tag_hold_len = 1u;
            pos++;
            continue;
        }

        /* Active partial ASCII tag in tag_hold[0..tag_hold_len-1] */
        unsigned char c = (unsigned char)s[pos];
        if (c >= 0x80u) {
            /* Non-ASCII lead byte can never match an ASCII XML tag: flush ASCII tag_hold FIRST,
             * leaving pos at the start of the intact multi-byte UTF-8 sequence! */
            if (qw4_stream_flush_tag_hold(dec, emit_fn, user_ctx) != 0) return -1;
            continue;
        }
        if (c == '<') {
            /* New '<' starts a fresh candidate: flush prior partial tag_hold first */
            if (qw4_stream_flush_tag_hold(dec, emit_fn, user_ctx) != 0) return -1;
            dec->tag_hold[0]  = '<';
            dec->tag_hold_len = 1u;
            pos++;
            continue;
        }

        if (dec->tag_hold_len < sizeof(dec->tag_hold)) {
            dec->tag_hold[dec->tag_hold_len++] = (char)c;
        }
        pos++;

        /* Scope tag transitions strictly by active state so <tool_call> inside <think> stays
         * reasoning and <think> inside <tool_call> never latches reasoning mode!
         * When ignore_tool_calls != 0 (tool_choice == "none"), <tool_call> passes through verbatim. */
        unsigned normal_mask = dec->ignore_tool_calls ? (1u << 0) : ((1u << 0) | (1u << 2));
        unsigned allowed_mask = dec->in_think
            ? (1u << 1)
            : (dec->in_tool_call ? (1u << 3) : normal_mask);

        int exact_idx = -1;
        int has_prefix = 0;
        for (int t = 0; t < 4; ++t) {
            if ((allowed_mask & (1u << (unsigned)t)) == 0u) continue;
            if (dec->tag_hold_len == kLens[t] && memcmp(dec->tag_hold, kTags[t], kLens[t]) == 0) {
                exact_idx = t;
                break;
            }
            if (dec->tag_hold_len < kLens[t] && memcmp(dec->tag_hold, kTags[t], dec->tag_hold_len) == 0) {
                has_prefix = 1;
            }
        }
        if (exact_idx >= 0) {
            if (exact_idx == 0)      dec->in_think     = 1;
            else if (exact_idx == 1) dec->in_think     = 0;
            else if (exact_idx == 2) dec->in_tool_call = 1;
            else if (exact_idx == 3) dec->in_tool_call = 0;
            dec->tag_hold_len = 0u;
        } else if (!has_prefix) {
            /* Pure ASCII bytes in tag_hold failed to match any active XML tag -> flush intact */
            if (qw4_stream_flush_tag_hold(dec, emit_fn, user_ctx) != 0) return -1;
        }
    }

    if (flush_all && dec->tag_hold_len > 0u) {
        if (qw4_stream_flush_tag_hold(dec, emit_fn, user_ctx) != 0) return -1;
    }
    return 0;
}

int scar_qw4_stream_decoder_feed(
    ScarQw4StreamDecoder* dec,
    const uint8_t* raw_bytes,
    size_t raw_len,
    ScarQw4StreamEmitFn emit_fn,
    void* user_ctx
) {
    if (dec == NULL) return -1;
    if (raw_bytes == NULL || raw_len == 0u) return 0;

    static const char kRepl[3] = { (char)0xEF, (char)0xBF, (char)0xBD }; /* U+FFFD */
    char clean[512];
    size_t cn = 0u;

    size_t i = 0u;
    while (i < raw_len) {
        uint8_t b = raw_bytes[i];
        if (dec->utf8_hold_len == 0u) {
            size_t elen = qw4_utf8_expected_len(b);
            if (elen == 1u) {
                clean[cn++] = (char)b;
            } else if (elen >= 2u) {
                dec->utf8_hold[0]  = b;
                dec->utf8_hold_len = 1u;
            } else {
                memcpy(clean + cn, kRepl, 3u);
                cn += 3u;
            }
            i++;
        } else {
            size_t elen = qw4_utf8_expected_len(dec->utf8_hold[0]);
            if ((b & 0xC0u) == 0x80u && dec->utf8_hold_len < elen) {
                dec->utf8_hold[dec->utf8_hold_len++] = b;
                i++;
                if (dec->utf8_hold_len == elen) {
                    if (qw4_utf8_valid_seq(dec->utf8_hold, elen)) {
                        memcpy(clean + cn, dec->utf8_hold, elen);
                        cn += elen;
                    } else {
                        memcpy(clean + cn, kRepl, 3u);
                        cn += 3u;
                    }
                    dec->utf8_hold_len = 0u;
                }
            } else {
                /* Broken prior sequence: emit U+FFFD and re-process current byte b (no i++ wraparound!) */
                memcpy(clean + cn, kRepl, 3u);
                cn += 3u;
                dec->utf8_hold_len = 0u;
            }
        }
        if (cn >= sizeof(clean) - 8u) {
            if (qw4_stream_emit_tag_filtered(dec, clean, cn, 0, emit_fn, user_ctx) != 0) return -1;
            cn = 0u;
        }
    }
    if (cn > 0u) {
        if (qw4_stream_emit_tag_filtered(dec, clean, cn, 0, emit_fn, user_ctx) != 0) return -1;
    }
    return 0;
}

int scar_qw4_stream_decoder_finish(
    ScarQw4StreamDecoder* dec,
    ScarQw4StreamEmitFn emit_fn,
    void* user_ctx
) {
    if (dec == NULL) return -1;
    if (dec->utf8_hold_len > 0u) {
        static const char kRepl[3] = { (char)0xEF, (char)0xBF, (char)0xBD };
        dec->utf8_hold_len = 0u;
        if (qw4_stream_emit_tag_filtered(dec, kRepl, 3u, 0, emit_fn, user_ctx) != 0) return -1;
    }
    if (qw4_stream_emit_tag_filtered(dec, NULL, 0u, 1, emit_fn, user_ctx) != 0) return -1;
    /* Discard trailing ASCII whitespace unconditionally after final tag_hold flush (matches qw4_trim_span) */
    dec->pending_ws_len = 0u;
    return 0;
}

/* ============================================================================
 * 7. Sovereign Tsallis-1.5 Temperature Map & OpenAI Wire Response Builders
 * ============================================================================ */

float scar_qw4_map_temp_to_tsallis_inv_temp(float temperature) {
    if (!scar_isfinite_f32(temperature) || temperature <= 0.0f) {
        return SCAR_QW4_ZERO_TEMP_INV_TEMP_F32; /* Never argmax: strictly finite positive Tsallis-1.5 inv_temp */
    }
    float inv_t = 1.0f / temperature;
    if (!scar_isfinite_f32(inv_t) || inv_t > SCAR_QW4_ZERO_TEMP_INV_TEMP_F32) {
        inv_t = SCAR_QW4_ZERO_TEMP_INV_TEMP_F32;
    }
    if (inv_t < 0.01f) inv_t = 0.01f;
    return inv_t;
}

static void qw4_append_tool_calls_array(
    Qw4StrBuf* sb,
    const ScarQw4ToolCall* tcs,
    uint32_t n_tc,
    int is_sse_delta
) {
    sb_append_mem(sb, "[", 1u);
    for (uint32_t i = 0u; i < n_tc; ++i) {
        if (i > 0u) sb_append_mem(sb, ",", 1u);
        sb_append_mem(sb, "{", 1u);
        if (is_sse_delta) {
            sb_append_str(sb, "\"index\":");
            sb_append_u64(sb, i);
            sb_append_mem(sb, ",", 1u);
        }
        const char* tid  = (tcs[i].id             != NULL) ? tcs[i].id             : "";
        const char* tnm  = (tcs[i].name           != NULL) ? tcs[i].name           : "";
        const char* targ = (tcs[i].arguments_json != NULL) ? tcs[i].arguments_json : "{}";
        sb_append_str(sb, "\"id\":");
        sb_append_json_str(sb, tid, strlen(tid));
        sb_append_str(sb, ",\"type\":\"function\",\"function\":{\"name\":");
        sb_append_json_str(sb, tnm, strlen(tnm));
        sb_append_str(sb, ",\"arguments\":");
        sb_append_json_str(sb, targ, strlen(targ));
        sb_append_str(sb, "}}");
    }
    sb_append_mem(sb, "]", 1u);
}

static void qw4_append_chat_envelope(
    Qw4StrBuf* sb,
    const char* req_id,
    const char* object_type,
    uint64_t created_ts,
    const char* model_name
) {
    sb_append_str(sb, "{\"id\":");
    sb_append_json_str(sb, req_id, strlen(req_id));
    sb_append_str(sb, ",\"object\":");
    sb_append_json_str(sb, object_type, strlen(object_type));
    sb_append_str(sb, ",\"created\":");
    sb_append_u64(sb, created_ts);
    sb_append_str(sb, ",\"model\":");
    sb_append_json_str(sb, model_name, strlen(model_name));
}

static void qw4_append_usage_json(Qw4StrBuf* sb, const ScarQw4UsageMetrics* usage) {
    sb_append_str(sb, ",\"usage\":{\"prompt_tokens\":");
    sb_append_u64(sb, usage->prompt_tokens);
    sb_append_str(sb, ",\"completion_tokens\":");
    sb_append_u64(sb, usage->completion_tokens);
    sb_append_str(sb, ",\"total_tokens\":");
    sb_append_u64(sb, (uint64_t)usage->prompt_tokens + (uint64_t)usage->completion_tokens);
    sb_append_str(sb, ",\"cached_prefix_tokens\":");
    sb_append_u64(sb, usage->cached_prefix_tokens);
    sb_append_str(sb, ",\"restore_ms\":");
    sb_append_f64_2(sb, usage->restore_ms);
    sb_append_str(sb, ",\"prefill_ms\":");
    sb_append_f64_2(sb, usage->prefill_ms);
    sb_append_str(sb, ",\"decode_tps\":");
    sb_append_f64_2(sb, usage->decode_tps);
    sb_append_str(sb, ",\"scache_state_bytes\":");
    sb_append_u64(sb, usage->scache_state_bytes);
    sb_append_str(sb, ",\"delta_bytes\":");
    sb_append_i64(sb, usage->delta_bytes);
    sb_append_str(sb, ",\"uscar_hits\":");
    sb_append_u64(sb, usage->uscar_hits);
    sb_append_str(sb, "}");
}

int scar_qw4_build_chat_response_json_ex(
    const char* req_id,
    const char* model_name,
    uint64_t created_ts,
    const ScarQw4ParsedOutput* parsed,
    const char* finish_reason,
    const ScarQw4UsageMetrics* usage,
    char** out_json,
    size_t* out_len
) {
    if (req_id == NULL || model_name == NULL || parsed == NULL || finish_reason == NULL ||
        usage == NULL || out_json == NULL || out_len == NULL) {
        return -1;
    }
    *out_json = NULL;
    *out_len  = 0u;

    Qw4StrBuf sb;
    sb_init(&sb);
    qw4_append_chat_envelope(&sb, req_id, "chat.completion", created_ts, model_name);
    sb_append_str(&sb, ",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":");
    if (parsed->content != NULL && (parsed->content_len > 0u || parsed->num_tool_calls == 0u)) {
        sb_append_json_str(&sb, parsed->content, parsed->content_len);
    } else {
        sb_append_str(&sb, "null");
    }
    if (parsed->reasoning_content != NULL && parsed->reasoning_content_len > 0u) {
        sb_append_str(&sb, ",\"reasoning_content\":");
        sb_append_json_str(&sb, parsed->reasoning_content, parsed->reasoning_content_len);
    }
    if (parsed->num_tool_calls > 0u && parsed->tool_calls != NULL) {
        sb_append_str(&sb, ",\"tool_calls\":");
        qw4_append_tool_calls_array(&sb, parsed->tool_calls, parsed->num_tool_calls, 0);
    }
    sb_append_str(&sb, "},\"finish_reason\":");
    sb_append_json_str(&sb, finish_reason, strlen(finish_reason));
    sb_append_str(&sb, "}]");
    qw4_append_usage_json(&sb, usage);
    sb_append_str(&sb, "}");

    if (sb.err || sb.data == NULL) {
        sb_free(&sb);
        return -1;
    }
    *out_json = sb.data;
    *out_len  = sb.len;
    return 0;
}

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
) {
    if (req_id == NULL || model_name == NULL || out_json == NULL || out_len == NULL) return -1;
    *out_json = NULL;
    *out_len  = 0u;

    Qw4StrBuf sb;
    sb_init(&sb);
    qw4_append_chat_envelope(&sb, req_id, "chat.completion.chunk", created_ts, model_name);
    sb_append_str(&sb, ",\"choices\":[{\"index\":0,\"delta\":{");

    int need_comma = 0;
    if (is_first_role_chunk) {
        sb_append_str(&sb, "\"role\":\"assistant\"");
        need_comma = 1;
    }
    if (delta_text_opt != NULL && delta_len > 0u) {
        if (need_comma) sb_append_mem(&sb, ",", 1u);
        sb_append_str(&sb, (channel == SCAR_QW4_STREAM_REASONING) ? "\"reasoning_content\":" : "\"content\":");
        sb_append_json_str(&sb, delta_text_opt, delta_len);
        need_comma = 1;
    }
    if (tool_calls_opt != NULL && num_tool_calls > 0u) {
        if (need_comma) sb_append_mem(&sb, ",", 1u);
        sb_append_str(&sb, "\"tool_calls\":");
        qw4_append_tool_calls_array(&sb, tool_calls_opt, num_tool_calls, 1);
    }
    sb_append_str(&sb, "},\"finish_reason\":");
    if (finish_reason_opt != NULL) {
        sb_append_json_str(&sb, finish_reason_opt, strlen(finish_reason_opt));
    } else {
        sb_append_str(&sb, "null");
    }
    sb_append_str(&sb, "}]}");

    if (sb.err || sb.data == NULL) {
        sb_free(&sb);
        return -1;
    }
    *out_json = sb.data;
    *out_len  = sb.len;
    return 0;
}

int scar_qw4_build_sse_usage_chunk_json(
    const char* req_id,
    const char* model_name,
    uint64_t created_ts,
    const ScarQw4UsageMetrics* usage,
    char** out_json,
    size_t* out_len
) {
    if (req_id == NULL || model_name == NULL || usage == NULL || out_json == NULL || out_len == NULL) {
        return -1;
    }
    *out_json = NULL;
    *out_len  = 0u;

    Qw4StrBuf sb;
    sb_init(&sb);
    qw4_append_chat_envelope(&sb, req_id, "chat.completion.chunk", created_ts, model_name);
    sb_append_str(&sb, ",\"choices\":[]");
    qw4_append_usage_json(&sb, usage);
    sb_append_str(&sb, "}");

    if (sb.err || sb.data == NULL) {
        sb_free(&sb);
        return -1;
    }
    *out_json = sb.data;
    *out_len  = sb.len;
    return 0;
}

/* ============================================================================
 * 8. Wave 2J-3/2M-2: Sovereign Bounded O(1) Dual-Hash Token Drafter & Router-Safe
 *    Speculative Decode Helper (896 KiB fixed arena, zero rebuilds)
 * ============================================================================ */

struct ScarQw4TokenDrafter {
    uint32_t ring[SCAR_QW4_SPEC_RING_CAP];
    uint32_t prev2[SCAR_QW4_SPEC_RING_CAP];
    uint32_t prev4[SCAR_QW4_SPEC_RING_CAP]; /* Wave 2M-2: 4-hop 4-gram collision chain (+128 KiB, O(1) reset) */
    uint32_t head2[SCAR_QW4_SPEC_H2_SIZE];
    uint32_t head4[SCAR_QW4_SPEC_H4_SIZE];
    uint64_t total_pushed;
    uint16_t ewma_acc_q10; /* Wave 2K-2: Rolling acceptance EWMA in [0..1024] (init = SCAR_QW4_SPEC_EWMA_INIT_Q10) */
    uint8_t  ssd_stream_mode; /* 1 iff MoE S3-FIFO SSD streaming is active (preserved across reset!) */
    uint8_t  ssd_mode_probed; /* 1 iff auto-probed or explicitly set via scar_qw4_token_drafter_set_ssd_mode */
};

static inline uint32_t qw4_spec_hash2(uint32_t t0, uint32_t t1) {
    uint64_t k = ((uint64_t)t0 << 32) | (uint64_t)t1;
    return (uint32_t)(scar_core_splitmix64(k ^ 0x9E3779B97F4A7C15ULL) & (uint64_t)(SCAR_QW4_SPEC_H2_SIZE - 1u));
}

static inline uint32_t qw4_spec_hash4(uint32_t t0, uint32_t t1, uint32_t t2, uint32_t t3) {
    uint64_t h0 = scar_core_splitmix64(((uint64_t)t0 << 32) | (uint64_t)t1);
    uint64_t h1 = scar_core_splitmix64(((uint64_t)t2 << 32) | (uint64_t)t3);
    return (uint32_t)(scar_core_splitmix64(h0 ^ (h1 * 0xBF58476D1CE4E5B9ULL)) & (uint64_t)(SCAR_QW4_SPEC_H4_SIZE - 1u));
}

ScarQw4TokenDrafter* scar_qw4_token_drafter_create(void) {
    ScarQw4TokenDrafter* d = (ScarQw4TokenDrafter*)calloc(1u, sizeof(ScarQw4TokenDrafter));
    if (d != NULL) {
        d->ewma_acc_q10 = (uint16_t)SCAR_QW4_SPEC_EWMA_INIT_Q10;
    }
    return d;
}

void scar_qw4_token_drafter_destroy(ScarQw4TokenDrafter* d) {
    free(d);
}

void scar_qw4_token_drafter_reset(ScarQw4TokenDrafter* d) {
    if (d == NULL) return;
    const uint8_t saved_ssd    = d->ssd_stream_mode;
    const uint8_t saved_probed = d->ssd_mode_probed;
    memset(d, 0, sizeof(*d));
    d->ewma_acc_q10    = (uint16_t)SCAR_QW4_SPEC_EWMA_INIT_Q10;
    d->ssd_stream_mode = saved_ssd;
    d->ssd_mode_probed = saved_probed;
}

void scar_qw4_token_drafter_set_ssd_mode(ScarQw4TokenDrafter* d, int ssd_stream_mode) {
    if (d == NULL) return;
    d->ssd_stream_mode = (ssd_stream_mode != 0) ? 1u : 0u;
    d->ssd_mode_probed = 1u;
}

void scar_qw4_token_drafter_push(ScarQw4TokenDrafter* d, uint32_t tok) {
    if (d == NULL) return;
    if (d->total_pushed >= (uint64_t)(UINT32_MAX - 1u)) {
        scar_qw4_token_drafter_reset(d);
    }
    const uint32_t mask = SCAR_QW4_SPEC_RING_CAP - 1u;
    const uint32_t idx  = (uint32_t)(d->total_pushed & (uint64_t)mask);
    d->ring[idx] = tok;
    d->total_pushed++;
    const uint32_t abs_pos = (uint32_t)d->total_pushed; /* 1-based */
    if (abs_pos >= 2u) {
        const uint32_t t_prev = d->ring[(abs_pos - 2u) & mask];
        const uint32_t h2     = qw4_spec_hash2(t_prev, tok);
        d->prev2[idx] = d->head2[h2];
        d->head2[h2]  = abs_pos;
    } else {
        d->prev2[idx] = 0u;
    }
    if (abs_pos >= 4u) {
        const uint32_t t0 = d->ring[(abs_pos - 4u) & mask];
        const uint32_t t1 = d->ring[(abs_pos - 3u) & mask];
        const uint32_t t2 = d->ring[(abs_pos - 2u) & mask];
        const uint32_t h4 = qw4_spec_hash4(t0, t1, t2, tok);
        d->prev4[idx] = d->head4[h4];
        d->head4[h4]  = abs_pos;
    } else {
        d->prev4[idx] = 0u;
    }
}

void scar_qw4_token_drafter_push_batch(ScarQw4TokenDrafter* d, const uint32_t* toks, size_t count) {
    if (d == NULL || toks == NULL || count == 0u) return;
    /* Only the trailing SCAR_QW4_SPEC_RING_CAP tokens can remain live in the bounded ring. */
    size_t start = (count > (size_t)SCAR_QW4_SPEC_RING_CAP) ? (count - (size_t)SCAR_QW4_SPEC_RING_CAP) : 0u;
    for (size_t i = start; i < count; ++i) {
        scar_qw4_token_drafter_push(d, toks[i]);
    }
}

static uint32_t qw4_spec_match_backward(
    const ScarQw4TokenDrafter* d,
    uint32_t cand_abs,
    uint32_t cur_abs,
    uint32_t min_valid_abs,
    uint32_t init_len
) {
    const uint32_t mask = SCAR_QW4_SPEC_RING_CAP - 1u;
    uint32_t max_ext = SCAR_QW4_SPEC_MAX_MATCH_EXT;
    uint32_t c_avail = cand_abs - min_valid_abs + 1u;
    uint32_t t_avail = cur_abs - min_valid_abs + 1u;
    if (c_avail < max_ext) max_ext = c_avail;
    if (t_avail < max_ext) max_ext = t_avail;
    uint32_t mlen = init_len;
    while (mlen < max_ext) {
        if (d->ring[(cand_abs - 1u - mlen) & mask] != d->ring[(cur_abs - 1u - mlen) & mask]) break;
        mlen++;
    }
    return mlen;
}

uint32_t scar_qw4_token_drafter_propose(
    const ScarQw4TokenDrafter* d,
    uint32_t max_draft,
    const ScarQw4StepMetrics* last_metrics_opt,
    uint32_t* out_drafts,
    uint32_t* out_match_len_opt
) {
    if (out_match_len_opt != NULL) *out_match_len_opt = 0u;
    if (d == NULL || out_drafts == NULL || max_draft == 0u || d->total_pushed < 2ULL) {
        return 0u;
    }
    const uint32_t mask          = SCAR_QW4_SPEC_RING_CAP - 1u;
    const uint32_t cur_abs       = (uint32_t)d->total_pushed;
    const uint32_t min_valid_abs = (cur_abs > SCAR_QW4_SPEC_RING_CAP)
        ? (cur_abs - SCAR_QW4_SPEC_RING_CAP + 1u) : 1u;
    const uint32_t cur_idx       = (cur_abs - 1u) & mask;
    const uint32_t t_cur         = d->ring[cur_idx];
    const uint32_t t_prev        = d->ring[(cur_abs - 2u) & mask];

    uint32_t best_len = 0u;
    uint32_t best_pos = 0u;

    /* 1. Fast O(1) bounded <= 4-hop 4-gram collision chain (catches long matches even under 32K hash collisions) */
    if (cur_abs >= 4u) {
        const uint32_t t_m2 = d->ring[(cur_abs - 3u) & mask];
        const uint32_t t_m3 = d->ring[(cur_abs - 4u) & mask];
        uint32_t c4 = d->prev4[cur_idx];
        for (uint32_t hop = 0u; hop < SCAR_QW4_SPEC_MAX_4G_HOPS && c4 > 0u; ++hop) {
            if (c4 >= cur_abs || c4 < min_valid_abs + 3u) break;
            if (d->ring[(c4 - 1u) & mask] == t_cur &&
                d->ring[(c4 - 2u) & mask] == t_prev &&
                d->ring[(c4 - 3u) & mask] == t_m2 &&
                d->ring[(c4 - 4u) & mask] == t_m3) {
                uint32_t mlen = qw4_spec_match_backward(d, c4, cur_abs, min_valid_abs, 4u);
                if (mlen > best_len || (mlen == best_len && c4 > best_pos)) {
                    best_len = mlen;
                    best_pos = c4;
                }
            }
            uint32_t next_c4 = d->prev4[(c4 - 1u) & mask];
            if (next_c4 >= c4) break;
            c4 = next_c4;
        }
    }

    /* 2. Bounded <= 16-hop reverse-chronological 2-gram chain (strictly decreasing abs_pos) */
    uint32_t match_2g_pos[4] = { 0u, 0u, 0u, 0u };
    uint32_t n_match_2g = 0u;
    uint32_t cand = d->prev2[cur_idx];
    for (uint32_t hop = 0u; hop < SCAR_QW4_SPEC_MAX_HOPS && cand > 0u; ++hop) {
        if (cand >= cur_abs || cand < min_valid_abs + 1u) break;
        if (d->ring[(cand - 1u) & mask] == t_cur && d->ring[(cand - 2u) & mask] == t_prev) {
            if (n_match_2g < 4u) {
                match_2g_pos[n_match_2g++] = cand;
            }
            uint32_t mlen = qw4_spec_match_backward(d, cand, cur_abs, min_valid_abs, 2u);
            if (mlen > best_len || (mlen == best_len && cand > best_pos)) {
                best_len = mlen;
                best_pos = cand;
            }
        }
        uint32_t next_c = d->prev2[(cand - 1u) & mask];
        if (next_c >= cand) break;
        cand = next_c;
    }

    if (out_match_len_opt != NULL) *out_match_len_opt = best_len;
    if (best_len < 2u || best_pos == 0u || best_pos >= cur_abs) return 0u;

    /* Positive recent 2-gram continuation consensus across the <= 4 most recent verified bigram occurrences */
    uint32_t recent_same_2g = 0u;
    uint32_t recent_diff_2g = 0u;
    if (best_len == 2u) {
        const uint32_t ref_cont = d->ring[best_pos & mask];
        for (uint32_t mi = 0u; mi < n_match_2g; ++mi) {
            const uint32_t cp = match_2g_pos[mi];
            if (cp == 0u || cp == best_pos || cp >= cur_abs) continue;
            if (d->ring[cp & mask] == ref_cont) recent_same_2g++;
            else                                recent_diff_2g++;
        }
    }

    const float    l_mp   = (last_metrics_opt != NULL) ? last_metrics_opt->max_prob      : 0.0f;
    const uint32_t l_supp = (last_metrics_opt != NULL) ? last_metrics_opt->support_size  : 0u;
    const float    l_m8   = (last_metrics_opt != NULL) ? last_metrics_opt->cap_margin_m8 : 0.0f;
    const uint32_t l_vac  = (last_metrics_opt != NULL) ? last_metrics_opt->is_vacuum     : 0u;
    const uint32_t acc_pct = ((uint32_t)d->ewma_acc_q10 * 100u + 512u) >> 10;
    uint32_t h = scar_core_qw4_spec_draft_horizon_ex(
        best_len, max_draft, l_mp, l_supp, l_m8, l_vac,
        recent_same_2g, recent_diff_2g, (uint32_t)d->ssd_stream_mode, acc_pct);
    uint32_t avail = cur_abs - best_pos;
    if (h > avail) h = avail;
    for (uint32_t k = 0u; k < h; ++k) {
        out_drafts[k] = d->ring[(best_pos + k) & mask];
    }
    return h;
}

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
) {
    if (out_n_stepped != NULL) *out_n_stepped = 0u;
    if (rt == NULL || ops == NULL || ops->ctx == NULL || ops->step_token_ex == NULL ||
        out_stepped_toks == NULL || out_step_metrics == NULL || out_n_stepped == NULL) {
        return -1;
    }

    uint32_t batch_toks[SCAR_QW4_SPEC_MAX_BATCH];
    batch_toks[0] = cur_tok;
    uint32_t k_safe = 0u;
    uint8_t  base_wbank = rt->ctx_bank;

    if (drafter_opt != NULL && max_draft > 0u && rem_gen_budget > 1u && ops->spec_verify_tokens != NULL) {
        if (drafter_opt->ssd_mode_probed == 0u) {
            ScarQw4ModelInfo minfo;
            memset(&minfo, 0, sizeof(minfo));
            if (ops->get_info != NULL && ops->get_info(ops->ctx, &minfo) == 0) {
                drafter_opt->ssd_stream_mode = (minfo.moe_lru_active != 0u) ? 1u : 0u;
            }
            drafter_opt->ssd_mode_probed = 1u;
        }
        uint32_t eff_max = max_draft;
        if (eff_max > SCAR_QW4_SPEC_MAX_DRAFT) eff_max = SCAR_QW4_SPEC_MAX_DRAFT;
        if (eff_max > rem_gen_budget - 1u)     eff_max = rem_gen_budget - 1u;

        /* Dry-run stack copy of POD ScarQw4LiveThinkRouter on cur_tok first */
        ScarQw4LiveThinkRouter probe = *rt;
        int cur_clear = 0;
        base_wbank = scar_qw4_live_think_router_advance(&probe, cur_tok_bytes_opt, cur_tok_len, &cur_clear);
        int cur_brake = (bpe_opt != NULL) ? scar_qw4_live_think_router_check_brake(&probe, cur_tok) : 0;
        int cur_unsafe = (cur_clear != 0 || cur_brake != 0 ||
                          (probe.think_closed == 0u &&
                           (bpe_opt == NULL ||
                            probe.sdec.tag_hold_len > 0u ||
                            (cur_tok_bytes_opt != NULL && cur_tok_len > 0u &&
                             memchr(cur_tok_bytes_opt, '<', cur_tok_len) != NULL))));
        if (!cur_unsafe) {
            uint32_t raw_drafts[SCAR_QW4_SPEC_MAX_DRAFT];
            uint32_t n_raw = scar_qw4_token_drafter_propose(drafter_opt, eff_max, prev_metrics_opt, raw_drafts, NULL);
            for (uint32_t i = 0u; i < n_raw; ++i) {
                uint32_t dt = raw_drafts[i];
                const uint8_t* dptr = NULL;
                uint32_t dlen = 0u;
                if (bpe_opt != NULL) {
                    if (scar_qw4_is_stop_token(bpe_opt, dt)) break;
                    (void)scar_bpe_token_bytes(bpe_opt, dt, &dptr, &dlen);
                    if (probe.think_closed == 0u && dptr != NULL && dlen > 0u &&
                        memchr(dptr, '<', (size_t)dlen) != NULL) {
                        break;
                    }
                }
                ScarQw4LiveThinkRouter next_probe = probe;
                int d_clear = 0;
                uint8_t d_wb = scar_qw4_live_think_router_advance(&next_probe, dptr, (size_t)dlen, &d_clear);
                if (d_wb != base_wbank || d_clear != 0 ||
                    (next_probe.think_closed == 0u && next_probe.sdec.tag_hold_len > 0u)) {
                    break;
                }
                if (bpe_opt != NULL && scar_qw4_live_think_router_check_brake(&next_probe, dt) != 0) {
                    break;
                }
                probe = next_probe;
                batch_toks[1u + k_safe] = dt;
                k_safe++;
            }
            /* Wave U1: Avoid the non-SGM B in {2, 3} cliff on Full-ZC when dry-run truncates an SGM-capable budget. */
            if (drafter_opt->ssd_stream_mode == 0u &&
                max_draft >= (SCAR_QW4_SGM_MIN_BATCH - 1u) &&
                k_safe > 0u && k_safe < (SCAR_QW4_SGM_MIN_BATCH - 1u)) {
                k_safe = 0u;
            }
        }
    }

    if (k_safe == 0u) {
        memset(&out_step_metrics[0], 0, sizeof(out_step_metrics[0]));
        if (scar_qw4_live_think_router_step_token(
                rt, ops, cur_tok, cur_tok_bytes_opt, cur_tok_len, &out_step_metrics[0]) != 0) {
            return -1;
        }
        out_stepped_toks[0] = cur_tok;
        *out_n_stepped      = 1u;
        if (io_stats_opt != NULL) io_stats_opt->fallback_steps++;
        return 0;
    }

    uint32_t step_flags = scar_qw4_step_flags_pack_route_bank((uint32_t)base_wbank);
    uint32_t n_acc = 0u;
    memset(out_step_metrics, 0, (size_t)(1u + k_safe) * sizeof(*out_step_metrics));
    if (ops->spec_verify_tokens(ops->ctx, batch_toks, 1u + k_safe, step_flags, out_step_metrics, &n_acc) != 0 ||
        n_acc == 0u || n_acc > 1u + k_safe) {
        return -1;
    }

    /* Commit the real ScarQw4LiveThinkRouter strictly for the n_acc verified inputs.
     * Note: advance + check_brake are guaranteed non-triggering for 0..n_acc-1 by dry-run above;
     * leave check_brake on the last stepped token to the caller so brake accounting stays uniform! */
    for (uint32_t i = 0u; i < n_acc; ++i) {
        const uint8_t* ptr = (i == 0u) ? cur_tok_bytes_opt : NULL;
        size_t         len = (i == 0u) ? cur_tok_len       : 0u;
        if (i > 0u && bpe_opt != NULL) {
            uint32_t blen = 0u;
            (void)scar_bpe_token_bytes(bpe_opt, batch_toks[i], &ptr, &blen);
            len = (size_t)blen;
        }
        (void)scar_qw4_live_think_router_advance(rt, ptr, len, NULL);
        if (i + 1u < n_acc && bpe_opt != NULL) {
            (void)scar_qw4_live_think_router_check_brake(rt, batch_toks[i]);
        }
        out_stepped_toks[i] = batch_toks[i];
    }

    *out_n_stepped = n_acc;
    if (drafter_opt != NULL && k_safe > 0u && out_step_metrics[0].spec_batched != 0u) {
        /* Wave U1: Exact censored-renewal per-token acceptance estimator a / min(a + 1, K) (batched GPU rounds only). */
        const uint32_t round_acc = n_acc - 1u;
        const uint32_t denom     = (round_acc + 1u < k_safe) ? (round_acc + 1u) : k_safe;
        const uint32_t round_q10 = (round_acc * 1024u) / denom;
        const uint32_t next_q10  = (3u * (uint32_t)drafter_opt->ewma_acc_q10 + round_q10 + 2u) >> 2;
        drafter_opt->ewma_acc_q10 = (uint16_t)((next_q10 > 1024u) ? 1024u : next_q10);
    }
    if (io_stats_opt != NULL) {
        if (out_step_metrics[0].spec_batched != 0u) {
            io_stats_opt->spec_rounds++;
            io_stats_opt->drafted_tokens  += (uint64_t)k_safe;
            io_stats_opt->accepted_drafts += (uint64_t)(n_acc - 1u);
        } else {
            io_stats_opt->seq_fallback_rounds++;
            io_stats_opt->fallback_steps += (uint64_t)n_acc;
        }
    }
    return 0;
}

/* ============================================================================
 * 10. Wave 1B-B: Sovereign Constrained Grammar PDA (response_format json_object /
 *     json_schema + tool_choice required / named Qwen4 XML <tool_call>) over
 *     Exact Compact-Subspace Tsallis-1.5 + Noble-8 QMC + 0xFFFFFFFFu Vacuum
 * ============================================================================ */

enum {
    QW4_GR_MAX_NODES       = 64u,
    QW4_GR_MAX_PROPS       = 128u,
    QW4_GR_MAX_OBJ_PROPS   = 32u,
    QW4_GR_MAX_ENUM_ITEMS  = 32u,
    QW4_GR_MAX_ENUMS_TOTAL = 128u,
    QW4_GR_MAX_TOOLS       = 32u,
    QW4_GR_MAX_DEPTH       = 16u,
    QW4_GR_STR_POOL_CAP    = 8192u
};

typedef enum {
    QW4_GN_ANY     = 0,
    QW4_GN_OBJECT  = 1,
    QW4_GN_ARRAY   = 2,
    QW4_GN_STRING  = 3,
    QW4_GN_INTEGER = 4,
    QW4_GN_NUMBER  = 5,
    QW4_GN_BOOL    = 6,
    QW4_GN_NULL    = 7,
    QW4_GN_ENUM    = 8
} Qw4GrNodeKind;

typedef struct {
    uint16_t key_off;    /* JSON-escaped key bytes (without outer quotes) OR XML identifier bytes */
    uint16_t key_len;
    uint8_t  val_node;
    uint8_t  is_str_xml; /* 1 iff XML parameter should accept free UTF-8 text until </parameter> */
} Qw4GrProp;

typedef struct {
    uint16_t lit_off;    /* Canonical RFC-8259 JSON bytes in str_pool */
    uint16_t lit_len;
} Qw4GrEnumItem;

typedef struct {
    uint8_t  kind;
    uint8_t  allow_null;
    uint8_t  allow_add;  /* For OBJECT: additionalProperties */
    uint8_t  item_node;  /* For ARRAY: element schema node */
    uint16_t start_idx;  /* OBJECT: prop_start; ENUM: enum_start */
    uint8_t  count;      /* OBJECT: prop_count <= 32; ENUM: enum_count <= 32 */
    uint32_t req_mask;   /* OBJECT: required properties bitmask */
} Qw4GrNode;

typedef struct {
    uint16_t name_off;
    uint16_t name_len;
    uint8_t  params_node; /* QW4_GN_OBJECT node describing function.parameters */
} Qw4GrTool;

typedef enum {
    QW4_OUT_PRE_THINK = 0,
    QW4_OUT_IN_THINK  = 1,
    QW4_OUT_PAYLOAD   = 2,
    QW4_OUT_DONE      = 3
} Qw4GrOuterPhase;

typedef enum {
    QW4_XP_OPEN_TC      = 0, /* matching "<tool_call>" */
    QW4_XP_FUNC_OPEN    = 1, /* ws -> matching "<function=" */
    QW4_XP_FUNC_NAME    = 2, /* alive_mask over tools[] -> '>' */
    QW4_XP_PARAM_OR_END = 3, /* ws -> '<' */
    QW4_XP_AFTER_LT     = 4, /* '/' -> "function>" | 'p' -> "arameter=" */
    QW4_XP_FUNC_CLOSE   = 5, /* matching "function>" */
    QW4_XP_TC_CLOSE     = 6, /* ws -> matching "</tool_call>" */
    QW4_XP_PARAM_TAG    = 7, /* matching "arameter=" */
    QW4_XP_PARAM_NAME   = 8, /* alive_mask over params_node props -> '>' */
    QW4_XP_PARAM_STR    = 9, /* free UTF-8 text until "</parameter>" */
    QW4_XP_PARAM_JSON   = 10,/* JSON schema value on stack[] */
    QW4_XP_PARAM_CLOSE  = 11 /* ws -> matching "</parameter>" */
} Qw4GrXmlPhase;

typedef enum {
    QW4_FP_VAL_START   = 0,
    QW4_FP_OBJ_FIRST   = 1,
    QW4_FP_OBJ_KEY     = 2,
    QW4_FP_OBJ_COLON   = 3,
    QW4_FP_OBJ_NEXT    = 4,
    QW4_FP_OBJ_KEY_Q   = 5,
    QW4_FP_ARR_FIRST   = 6,
    QW4_FP_ARR_NEXT    = 7,
    QW4_FP_STR         = 8,
    QW4_FP_NUM_SIGN    = 9,
    QW4_FP_NUM_ZERO    = 10,
    QW4_FP_NUM_INT     = 11,
    QW4_FP_NUM_DOT     = 12,
    QW4_FP_NUM_FRAC    = 13,
    QW4_FP_NUM_EXP     = 14,
    QW4_FP_NUM_ESIGN   = 15,
    QW4_FP_NUM_EDIG    = 16,
    QW4_FP_LIT         = 17,
    QW4_FP_ENUM        = 18
} Qw4GrFramePhase;

typedef struct {
    uint8_t  node_idx;
    uint8_t  phase;
    uint8_t  str_esc;     /* 0=normal, 1=after '\\', 2..5/11..18=\\uXXXX (+surrogates), 6..10=canonical key \\u00[01]x */
    uint8_t  utf8_rem;    /* 0..3 continuation bytes remaining */
    uint8_t  utf8_lo;
    uint8_t  utf8_hi;
    uint8_t  lit_id;      /* 0=true, 1=false, 2=null (or exp_neg in QW4_FP_NUM_*) */
    uint8_t  active_prop; /* 0..31 declared prop, 0xFF = additional */
    uint16_t match_pos;
    uint32_t seen_mask;
    uint32_t alive_mask;
} Qw4GrFrame;

typedef struct {
    uint8_t    outer_phase;
    uint8_t    pre_tag_mask; /* bit 0: <think>, bit 1: <tool_call> */
    uint8_t    pre_tag_pos;
    uint8_t    think_close_pos;
    uint8_t    ban_tag_mask; /* anti-tag-corruption in JSON payload or XML param value */
    uint8_t    ban_tag_pos;
    uint8_t    ws_run;       /* bounded consecutive structural whitespace (prevents infinite ws loops) */
    uint8_t    xml_phase;
    uint8_t    xml_active_tool;
    uint8_t    xml_utf8_rem;
    uint8_t    xml_utf8_lo;
    uint8_t    xml_utf8_hi;
    uint16_t   xml_pos;
    uint8_t    xml_close_pos;
    uint8_t    xml_param_cnt;
    uint8_t    xml_extra_cnt;
    uint8_t    depth;
    uint32_t   xml_seen_mask;
    uint32_t   xml_alive_mask;
    uint64_t   xml_cur_hash;
    Qw4GrFrame stack[QW4_GR_MAX_DEPTH];
    uint64_t   xml_extra_h64[QW4_XML_MAX_PARAMS];
} Qw4PdaState;

struct ScarQw4GrammarSampler {
    uint32_t      vocab_size;
    float         inv_temp;
    float         auto_cap_gain;
    float         vacuum_kappa;
    float         anti_loop_pen;
    int           reactive_anti_loop;
    uint8_t       payload_is_xml;
    uint8_t       root_node;
    uint16_t      num_nodes;
    uint16_t      num_props;
    uint16_t      num_enums;
    uint16_t      num_tools;
    uint16_t      str_used;
    Qw4GrNode     nodes[QW4_GR_MAX_NODES];
    Qw4GrProp     props[QW4_GR_MAX_PROPS];
    Qw4GrEnumItem enums[QW4_GR_MAX_ENUMS_TOTAL];
    Qw4GrTool     tools[QW4_GR_MAX_TOOLS];
    char          str_pool[QW4_GR_STR_POOL_CAP];
    Qw4PdaState   pda;
    uint32_t      recent_tokens[SCAR_QW4_RECENT_RING_CAP];
    uint32_t      recent_len;
    uint32_t      recent_pos;
    uint32_t*     cand_ids;    /* Points into single compile-time calloc arena [vocab_size] (0 decode heap!) */
    float*        cand_scores; /* Points into single compile-time calloc arena [vocab_size] */
    float*        cand_probs;  /* Points into single compile-time calloc arena [vocab_size] */
};

static int qw4_gr_pool_add(ScarQw4GrammarSampler* gs, const char* s, size_t len, uint16_t* out_off, uint16_t* out_len) {
    if (len > (size_t)UINT16_MAX || (size_t)gs->str_used + len > (size_t)QW4_GR_STR_POOL_CAP) return -1;
    *out_off = gs->str_used;
    *out_len = (uint16_t)len;
    if (len > 0u) memcpy(gs->str_pool + gs->str_used, s, len);
    gs->str_used = (uint16_t)(gs->str_used + (uint16_t)len);
    return 0;
}

typedef struct {
    const char* s;
    uint8_t     len;
} Qw4GrTagSpec;

static inline uint32_t qw4_gr_bitmask_u32(uint8_t count) {
    if (count == 0u)  return 0u;
    if (count >= 32u) return 0xFFFFFFFFu;
    return (1u << count) - 1u;
}

static int qw4_gr_check_ban_tags(
    uint8_t* io_mask,
    uint8_t* io_pos,
    const Qw4GrTagSpec* tags,
    uint8_t ntags,
    uint8_t b
) {
    if (b == (uint8_t)'<') {
        *io_mask = (uint8_t)((1u << ntags) - 1u);
        *io_pos  = 1u;
        return 1;
    }
    if (*io_mask == 0u) return 1;
    uint8_t next_m = 0u;
    for (uint8_t i = 0u; i < ntags; ++i) {
        if ((*io_mask & (uint8_t)(1u << i)) == 0u) continue;
        if (*io_pos < tags[i].len && (uint8_t)tags[i].s[*io_pos] == b) {
            if ((uint8_t)(*io_pos + 1u) == tags[i].len) return 0; /* Completed forbidden tag! */
            next_m |= (uint8_t)(1u << i);
        }
    }
    *io_mask = next_m;
    *io_pos  = (next_m != 0u) ? (uint8_t)(*io_pos + 1u) : 0u;
    return 1;
}

static int qw4_gr_pool_add_json_escaped(ScarQw4GrammarSampler* gs, const char* raw, size_t raw_len,
                                        int with_quotes, uint16_t* out_off, uint16_t* out_len) {
    Qw4StrBuf sb;
    sb_init(&sb);
    if (with_quotes) sb_append_mem(&sb, "\"", 1u);
    sb_append_json_escaped_mem(&sb, raw, raw_len);
    if (with_quotes) sb_append_mem(&sb, "\"", 1u);
    if (sb.err) { sb_free(&sb); return -1; }
    int rc = qw4_gr_pool_add(gs, sb.data != NULL ? sb.data : "", sb.len, out_off, out_len);
    sb_free(&sb);
    return rc;
}

static int qw4_gr_alloc_node(ScarQw4GrammarSampler* gs, Qw4GrNodeKind kind, uint8_t* out_idx) {
    if (gs->num_nodes >= (uint16_t)QW4_GR_MAX_NODES) return -1;
    uint8_t idx = (uint8_t)gs->num_nodes++;
    memset(&gs->nodes[idx], 0, sizeof(gs->nodes[idx]));
    gs->nodes[idx].kind      = (uint8_t)kind;
    gs->nodes[idx].item_node = 0xFFu;
    *out_idx = idx;
    return 0;
}

static int qw4_gr_parse_type_str(const char* s, Qw4GrNodeKind* out_kind) {
    if (strcmp(s, "object")  == 0) { *out_kind = QW4_GN_OBJECT;  return 0; }
    if (strcmp(s, "array")   == 0) { *out_kind = QW4_GN_ARRAY;   return 0; }
    if (strcmp(s, "string")  == 0) { *out_kind = QW4_GN_STRING;  return 0; }
    if (strcmp(s, "integer") == 0) { *out_kind = QW4_GN_INTEGER; return 0; }
    if (strcmp(s, "number")  == 0) { *out_kind = QW4_GN_NUMBER;  return 0; }
    if (strcmp(s, "boolean") == 0) { *out_kind = QW4_GN_BOOL;    return 0; }
    if (strcmp(s, "null")    == 0) { *out_kind = QW4_GN_NULL;    return 0; }
    return -1;
}

typedef enum {
    QW4_EE_STRING   = 0,
    QW4_EE_STR_NULL = 1, /* JSON string literal whose unescaped text is "null" */
    QW4_EE_INT      = 2, /* RFC-8259 finite integer literal (no '.', 'e', 'E') */
    QW4_EE_NUM      = 3, /* RFC-8259 finite float/exp number literal */
    QW4_EE_BOOL     = 4,
    QW4_EE_NULL     = 5
} Qw4GrEnumElemKind;

static int qw4_gr_enum_elem_matches_type(Qw4GrEnumElemKind ek, Qw4GrNodeKind kind, int allow_null) {
    if (ek == QW4_EE_NULL) {
        return (kind == QW4_GN_NULL || allow_null != 0) ? 1 : 0;
    }
    switch (kind) {
    case QW4_GN_STRING:  return (ek == QW4_EE_STRING || ek == QW4_EE_STR_NULL) ? 1 : 0;
    case QW4_GN_INTEGER: return (ek == QW4_EE_INT) ? 1 : 0;
    case QW4_GN_NUMBER:  return (ek == QW4_EE_INT || ek == QW4_EE_NUM) ? 1 : 0;
    case QW4_GN_BOOL:    return (ek == QW4_EE_BOOL) ? 1 : 0;
    case QW4_GN_NULL:    return 0;
    default:             return 0;
    }
}

static int qw4_gr_compile_enum_elem(ScarQw4GrammarSampler* gs, ScarJsonCursor* j,
                                    int is_xml_param_val,
                                    uint16_t* out_off, uint16_t* out_len,
                                    Qw4GrEnumElemKind* out_ek_opt,
                                    char* err_msg_opt, size_t err_cap) {
    scar_json_skip_ws(j);
    if (j->pos >= j->len) return -1;
    uint8_t c = j->ptr[j->pos];
    if (c == '"') {
        char* s = NULL;
        size_t slen = 0u;
        if (qw4_json_read_alloc_string_bounded(j, 1024u, &s, &slen) != 0) {
            qw4_set_err(err_msg_opt, err_cap, "invalid enum string value");
            return -1;
        }
        if (!qw4_utf8_is_valid_span((const uint8_t*)s, slen)) {
            free(s);
            qw4_set_err(err_msg_opt, err_cap, "invalid UTF-8 in enum/const string value");
            return -1;
        }
        const int is_str_null = (slen == 4u && memcmp(s, "null", 4u) == 0) ? 1 : 0;
        int rc = -1;
        if (is_xml_param_val) {
            /* Qwen4 XML emits unquoted raw strings; forbid empty, NUL, '\r', '\n', or '<' anywhere so enum values
             * never collide with '\n</parameter>' / '</parameter>' framing delimiters or trap shorter prefixes. */
            int bad = (slen == 0u ||
                       memchr(s, '\0', slen) != NULL ||
                       memchr(s, '\n', slen) != NULL ||
                       memchr(s, '\r', slen) != NULL ||
                       memchr(s, '<',  slen) != NULL) ? 1 : 0;
            if (bad) {
                free(s);
                qw4_set_err(err_msg_opt, err_cap, "XML tool enum string contains forbidden '<', newline, or empty value");
                return -1;
            }
            rc = qw4_gr_pool_add(gs, s, slen, out_off, out_len);
        } else {
            rc = qw4_gr_pool_add_json_escaped(gs, s, slen, 1, out_off, out_len);
        }
        free(s);
        if (rc != 0) {
            qw4_set_err(err_msg_opt, err_cap, "schema string pool overflow");
            return -1;
        }
        if (out_ek_opt != NULL) *out_ek_opt = is_str_null ? QW4_EE_STR_NULL : QW4_EE_STRING;
        return 0;
    }
    if (c == '{' || c == '[') {
        qw4_set_err(err_msg_opt, err_cap, "object/array enum values are unsupported");
        return -1;
    }
    size_t p0 = j->pos;
    if (scar_json_skip_value(j, 2) != 0) {
        qw4_set_err(err_msg_opt, err_cap, "malformed enum value");
        return -1;
    }
    size_t plen = j->pos - p0;
    const uint8_t* pbytes = j->ptr + p0;
    Qw4GrEnumElemKind ek = QW4_EE_NUM;
    if (c == 'n') {
        ek = QW4_EE_NULL;
    } else if (c == 't' || c == 'f') {
        ek = QW4_EE_BOOL;
    } else {
        ScarJsonCursor nj = { pbytes, plen, 0u };
        double dtmp = 0.0;
        if (scar_json_parse_f64(&nj, &dtmp) != 0 || nj.pos != plen) {
            qw4_set_err(err_msg_opt, err_cap, "non-finite or malformed numeric enum value");
            return -1;
        }
        const int has_frac_or_exp = (memchr(pbytes, '.', plen) != NULL ||
                                     memchr(pbytes, 'e', plen) != NULL ||
                                     memchr(pbytes, 'E', plen) != NULL) ? 1 : 0;
        ek = has_frac_or_exp ? QW4_EE_NUM : QW4_EE_INT;
    }
    if (plen == 0u || plen > 128u || qw4_gr_pool_add(gs, (const char*)pbytes, plen, out_off, out_len) != 0) {
        qw4_set_err(err_msg_opt, err_cap, "enum primitive value too large or pool full");
        return -1;
    }
    if (out_ek_opt != NULL) *out_ek_opt = ek;
    return 0;
}

static int qw4_gr_compile_schema_node(
    ScarQw4GrammarSampler* gs,
    const uint8_t* ptr,
    size_t len,
    int strict_mode,
    int is_xml_root_obj,
    int is_xml_param_val,
    uint32_t depth,
    uint8_t* out_node,
    char* err_msg_opt,
    size_t err_cap
) {
    if (depth >= (uint32_t)QW4_GR_MAX_DEPTH) {
        qw4_set_err(err_msg_opt, err_cap, "schema nesting depth exceeds 16");
        return -1;
    }
    ScarJsonCursor j = { ptr, len, 0u };
    scar_json_skip_ws(&j);
    if (j.pos >= j.len || j.ptr[j.pos] != '{') {
        qw4_set_err(err_msg_opt, err_cap, "schema node must be a JSON object");
        return -1;
    }
    j.pos++;
    scar_json_skip_ws(&j);

    int has_type = 0, allow_null = 0;
    Qw4GrNodeKind kind = QW4_GN_ANY;
    int has_add = 0, allow_add = 1;
    int has_props = 0, has_req = 0, has_items = 0, has_enum = 0;
    const uint8_t* props_ptr = NULL; size_t props_len = 0u;
    const uint8_t* req_ptr   = NULL; size_t req_len   = 0u;
    const uint8_t* items_ptr = NULL; size_t items_len = 0u;
    const uint8_t* enum_ptr  = NULL; size_t enum_len  = 0u;
    int enum_is_const = 0;

    if (j.pos < j.len && j.ptr[j.pos] == '}') {
        j.pos++;
    } else {
        for (;;) {
            char k[64];
            size_t k_len = 0u;
            if (scar_json_parse_string(&j, k, sizeof(k), &k_len, 0) != 0 ||
                !qw4_utf8_is_valid_span((const uint8_t*)k, k_len)) {
                qw4_set_err(err_msg_opt, err_cap, "malformed JSON schema key");
                return -1;
            }
            scar_json_skip_ws(&j);
            if (j.pos >= j.len || j.ptr[j.pos] != ':') {
                qw4_set_err(err_msg_opt, err_cap, "expected ':' in JSON schema");
                return -1;
            }
            j.pos++;
            scar_json_skip_ws(&j);

            if (strcmp(k, "type") == 0) {
                if (has_type) { qw4_set_err(err_msg_opt, err_cap, "duplicate 'type' in schema"); return -1; }
                has_type = 1;
                if (j.pos < j.len && j.ptr[j.pos] == '"') {
                    char ts[32];
                    if (scar_json_parse_string(&j, ts, sizeof(ts), NULL, 0) != 0 ||
                        qw4_gr_parse_type_str(ts, &kind) != 0) {
                        qw4_set_err(err_msg_opt, err_cap, "unsupported schema 'type'");
                        return -1;
                    }
                } else if (j.pos < j.len && j.ptr[j.pos] == '[') {
                    /* Support nullable type: ["T", "null"] */
                    j.pos++;
                    scar_json_skip_ws(&j);
                    int got_non_null = 0, got_null = 0;
                    for (;;) {
                        char ts[32];
                        Qw4GrNodeKind tk = QW4_GN_ANY;
                        if (scar_json_parse_string(&j, ts, sizeof(ts), NULL, 0) != 0 ||
                            qw4_gr_parse_type_str(ts, &tk) != 0) {
                            qw4_set_err(err_msg_opt, err_cap, "unsupported element in schema 'type' array");
                            return -1;
                        }
                        if (tk == QW4_GN_NULL) {
                            got_null = 1;
                        } else {
                            if (got_non_null) {
                                qw4_set_err(err_msg_opt, err_cap, "multi-type unions beyond [T, null] are unsupported");
                                return -1;
                            }
                            kind = tk;
                            got_non_null = 1;
                        }
                        scar_json_skip_ws(&j);
                        if (j.pos < j.len && j.ptr[j.pos] == ',') { j.pos++; scar_json_skip_ws(&j); continue; }
                        if (j.pos < j.len && j.ptr[j.pos] == ']') { j.pos++; break; }
                        qw4_set_err(err_msg_opt, err_cap, "malformed schema 'type' array");
                        return -1;
                    }
                    if (!got_non_null && got_null) {
                        kind = QW4_GN_NULL;
                    } else if (got_non_null && got_null) {
                        allow_null = 1;
                    } else if (!got_non_null) {
                        qw4_set_err(err_msg_opt, err_cap, "empty schema 'type' array");
                        return -1;
                    }
                } else {
                    qw4_set_err(err_msg_opt, err_cap, "schema 'type' must be string or [T, null]");
                    return -1;
                }
            } else if (strcmp(k, "properties") == 0) {
                if (has_props || j.pos >= j.len || j.ptr[j.pos] != '{') {
                    qw4_set_err(err_msg_opt, err_cap, "invalid or duplicate 'properties' object");
                    return -1;
                }
                size_t p0 = j.pos;
                if (scar_json_skip_value(&j, 2) != 0) {
                    qw4_set_err(err_msg_opt, err_cap, "malformed 'properties' object");
                    return -1;
                }
                props_ptr = j.ptr + p0;
                props_len = j.pos - p0;
                has_props = 1;
            } else if (strcmp(k, "required") == 0) {
                if (has_req || j.pos >= j.len || j.ptr[j.pos] != '[') {
                    qw4_set_err(err_msg_opt, err_cap, "invalid or duplicate 'required' array");
                    return -1;
                }
                size_t p0 = j.pos;
                if (scar_json_skip_value(&j, 2) != 0) {
                    qw4_set_err(err_msg_opt, err_cap, "malformed 'required' array");
                    return -1;
                }
                req_ptr = j.ptr + p0;
                req_len = j.pos - p0;
                has_req = 1;
            } else if (strcmp(k, "additionalProperties") == 0) {
                if (has_add || scar_json_parse_bool(&j, &allow_add) != 0) {
                    qw4_set_err(err_msg_opt, err_cap, "'additionalProperties' must be boolean (schema-valued unsupported)");
                    return -1;
                }
                has_add = 1;
            } else if (strcmp(k, "items") == 0) {
                if (has_items || j.pos >= j.len || j.ptr[j.pos] != '{') {
                    qw4_set_err(err_msg_opt, err_cap, "'items' must be a single schema object");
                    return -1;
                }
                size_t p0 = j.pos;
                if (scar_json_skip_value(&j, 2) != 0) {
                    qw4_set_err(err_msg_opt, err_cap, "malformed 'items' schema");
                    return -1;
                }
                items_ptr = j.ptr + p0;
                items_len = j.pos - p0;
                has_items = 1;
            } else if (strcmp(k, "enum") == 0 || strcmp(k, "const") == 0) {
                if (has_enum) { qw4_set_err(err_msg_opt, err_cap, "duplicate 'enum'/'const' in schema"); return -1; }
                enum_is_const = (strcmp(k, "const") == 0) ? 1 : 0;
                if (!enum_is_const && (j.pos >= j.len || j.ptr[j.pos] != '[')) {
                    qw4_set_err(err_msg_opt, err_cap, "'enum' must be an array");
                    return -1;
                }
                size_t p0 = j.pos;
                if (scar_json_skip_value(&j, 2) != 0) {
                    qw4_set_err(err_msg_opt, err_cap, "malformed 'enum'/'const'");
                    return -1;
                }
                enum_ptr = j.ptr + p0;
                enum_len = j.pos - p0;
                has_enum = 1;
            } else if (strcmp(k, "$schema") == 0 || strcmp(k, "title") == 0 ||
                       strcmp(k, "description") == 0 || strcmp(k, "default") == 0 ||
                       strcmp(k, "examples") == 0) {
                if (scar_json_skip_value(&j, 2) != 0) {
                    qw4_set_err(err_msg_opt, err_cap, "malformed metadata value in schema");
                    return -1;
                }
            } else {
                qw4_set_err(err_msg_opt, err_cap, "unsupported JSON Schema keyword (fail-closed)");
                return -1;
            }

            scar_json_skip_ws(&j);
            if (j.pos < j.len && j.ptr[j.pos] == ',') { j.pos++; scar_json_skip_ws(&j); continue; }
            if (j.pos < j.len && j.ptr[j.pos] == '}') { j.pos++; break; }
            qw4_set_err(err_msg_opt, err_cap, "malformed JSON schema object");
            return -1;
        }
    }
    scar_json_skip_ws(&j);
    if (j.pos != j.len) {
        qw4_set_err(err_msg_opt, err_cap, "trailing garbage in schema node");
        return -1;
    }

    if (has_enum) {
        uint8_t nidx = 0u;
        if (qw4_gr_alloc_node(gs, QW4_GN_ENUM, &nidx) != 0) {
            qw4_set_err(err_msg_opt, err_cap, "schema exceeds 64-node cap");
            return -1;
        }
        uint16_t estart = gs->num_enums;
        uint8_t  ecnt   = 0u;
        int seen_str_item = 0, seen_str_null = 0, seen_prim_item = 0, seen_null_item = 0;
        ScarJsonCursor ej = { enum_ptr, enum_len, 0u };
        if (enum_is_const) {
            if (gs->num_enums >= (uint16_t)QW4_GR_MAX_ENUMS_TOTAL) {
                qw4_set_err(err_msg_opt, err_cap, "schema enum pool full");
                return -1;
            }
            Qw4GrEnumElemKind ek = QW4_EE_STRING;
            if (qw4_gr_compile_enum_elem(gs, &ej, is_xml_param_val, &gs->enums[gs->num_enums].lit_off,
                                         &gs->enums[gs->num_enums].lit_len, &ek, err_msg_opt, err_cap) != 0) return -1;
            if (has_type && !qw4_gr_enum_elem_matches_type(ek, kind, allow_null)) {
                qw4_set_err(err_msg_opt, err_cap, "'const' value conflicts with declared schema 'type'");
                return -1;
            }
            if (ek == QW4_EE_STR_NULL) seen_str_null = 1;
            if (is_xml_param_val && seen_str_null && allow_null) {
                qw4_set_err(err_msg_opt, err_cap, "XML tool 'const' cannot combine string \"null\" with nullable");
                return -1;
            }
            gs->num_enums++;
            ecnt = 1u;
        } else {
            ej.pos++; /* skip '[' */
            scar_json_skip_ws(&ej);
            if (ej.pos >= ej.len || ej.ptr[ej.pos] == ']') {
                qw4_set_err(err_msg_opt, err_cap, "'enum' array must not be empty");
                return -1;
            }
            for (;;) {
                if (ecnt >= (uint8_t)QW4_GR_MAX_ENUM_ITEMS || gs->num_enums >= (uint16_t)QW4_GR_MAX_ENUMS_TOTAL) {
                    qw4_set_err(err_msg_opt, err_cap, "'enum' exceeds 32-item cap");
                    return -1;
                }
                uint16_t loff = 0u, llen = 0u;
                Qw4GrEnumElemKind ek = QW4_EE_STRING;
                if (qw4_gr_compile_enum_elem(gs, &ej, is_xml_param_val, &loff, &llen, &ek, err_msg_opt, err_cap) != 0) return -1;
                if (has_type && !qw4_gr_enum_elem_matches_type(ek, kind, allow_null)) {
                    qw4_set_err(err_msg_opt, err_cap, "'enum' item conflicts with declared schema 'type'");
                    return -1;
                }
                if (ek == QW4_EE_STRING || ek == QW4_EE_STR_NULL) {
                    seen_str_item = 1;
                    if (ek == QW4_EE_STR_NULL) seen_str_null = 1;
                } else if (ek == QW4_EE_NULL) {
                    seen_null_item = 1;
                } else {
                    seen_prim_item = 1;
                }
                if (is_xml_param_val) {
                    if (seen_str_item && seen_prim_item) {
                        qw4_set_err(err_msg_opt, err_cap, "XML tool 'enum' cannot mix string and non-null primitive items");
                        return -1;
                    }
                    if (seen_str_null && (allow_null || seen_null_item)) {
                        qw4_set_err(err_msg_opt, err_cap, "XML tool 'enum' cannot combine string \"null\" with nullable");
                        return -1;
                    }
                }
                for (uint8_t dup = 0u; dup < ecnt; ++dup) {
                    const Qw4GrEnumItem* prev = &gs->enums[estart + dup];
                    if (prev->lit_len == llen && memcmp(gs->str_pool + prev->lit_off, gs->str_pool + loff, llen) == 0) {
                        qw4_set_err(err_msg_opt, err_cap, "duplicate item in 'enum'");
                        return -1;
                    }
                }
                gs->enums[gs->num_enums].lit_off = loff;
                gs->enums[gs->num_enums].lit_len = llen;
                gs->num_enums++;
                ecnt++;
                scar_json_skip_ws(&ej);
                if (ej.pos < ej.len && ej.ptr[ej.pos] == ',') { ej.pos++; scar_json_skip_ws(&ej); continue; }
                if (ej.pos < ej.len && ej.ptr[ej.pos] == ']') { ej.pos++; break; }
                qw4_set_err(err_msg_opt, err_cap, "malformed 'enum' array");
                return -1;
            }
        }
        if (allow_null) {
            int has_null_item = 0;
            for (uint8_t i = 0u; i < ecnt; ++i) {
                const Qw4GrEnumItem* prev = &gs->enums[estart + i];
                if (prev->lit_len == 4u && memcmp(gs->str_pool + prev->lit_off, "null", 4u) == 0) {
                    has_null_item = 1;
                    break;
                }
            }
            if (!has_null_item) {
                if (ecnt >= (uint8_t)QW4_GR_MAX_ENUM_ITEMS || gs->num_enums >= (uint16_t)QW4_GR_MAX_ENUMS_TOTAL) {
                    qw4_set_err(err_msg_opt, err_cap, "nullable 'enum' exceeds 32-item cap");
                    return -1;
                }
                uint16_t noff = 0u, nlen = 0u;
                if (qw4_gr_pool_add(gs, "null", 4u, &noff, &nlen) != 0) {
                    qw4_set_err(err_msg_opt, err_cap, "schema string pool overflow");
                    return -1;
                }
                gs->enums[gs->num_enums].lit_off = noff;
                gs->enums[gs->num_enums].lit_len = nlen;
                gs->num_enums++;
                ecnt++;
            }
        }
        gs->nodes[nidx].start_idx  = estart;
        gs->nodes[nidx].count      = ecnt;
        gs->nodes[nidx].allow_null = (uint8_t)allow_null;
        *out_node = nidx;
        return 0;
    }

    if (!has_type && (has_props || is_xml_root_obj)) kind = QW4_GN_OBJECT;
    if (!has_type && has_items) kind = QW4_GN_ARRAY;

    uint8_t nidx = 0u;
    if (qw4_gr_alloc_node(gs, kind, &nidx) != 0) {
        qw4_set_err(err_msg_opt, err_cap, "schema exceeds 64-node cap");
        return -1;
    }
    gs->nodes[nidx].allow_null = (uint8_t)allow_null;

    if (kind == QW4_GN_OBJECT) {
        if (strict_mode && (!has_add || allow_add != 0)) {
            qw4_set_err(err_msg_opt, err_cap, "strict json_schema requires 'additionalProperties': false on objects");
            return -1;
        }
        gs->nodes[nidx].allow_add = (uint8_t)(allow_add != 0 ? 1u : 0u);

        uint16_t pstart = gs->num_props;
        uint8_t  pcnt   = 0u;
        char*    raw_keys[QW4_GR_MAX_OBJ_PROPS];
        size_t   raw_klens[QW4_GR_MAX_OBJ_PROPS];
        const uint8_t* val_ptrs[QW4_GR_MAX_OBJ_PROPS];
        size_t         val_lens[QW4_GR_MAX_OBJ_PROPS];
        memset(raw_keys, 0, sizeof(raw_keys));
        char* cur_pk = NULL;

        if (has_props) {
            ScarJsonCursor pj = { props_ptr, props_len, 0u };
            pj.pos++; /* '{' */
            scar_json_skip_ws(&pj);
            if (pj.pos < pj.len && pj.ptr[pj.pos] == '}') {
                pj.pos++;
            } else {
                for (;;) {
                    if (pcnt >= (uint8_t)QW4_GR_MAX_OBJ_PROPS || gs->num_props >= (uint16_t)QW4_GR_MAX_PROPS) {
                        qw4_set_err(err_msg_opt, err_cap, "object exceeds 32 properties (or 128 total)");
                        goto obj_fail;
                    }
                    size_t pkl = 0u;
                    if (qw4_json_read_alloc_string_bounded(&pj, (size_t)QW4_XML_MAX_IDENT_LEN, &cur_pk, &pkl) != 0 ||
                        !qw4_utf8_is_valid_span((const uint8_t*)cur_pk, pkl)) {
                        qw4_set_err(err_msg_opt, err_cap, "invalid property name in schema");
                        goto obj_fail;
                    }
                    if (is_xml_root_obj && !qw4_xml_ident_valid(cur_pk, pkl)) {
                        qw4_set_err(err_msg_opt, err_cap, "tool parameter name must be valid XML identifier");
                        goto obj_fail;
                    }
                    for (uint8_t c = 0u; c < pcnt; ++c) {
                        if (raw_klens[c] == pkl && memcmp(raw_keys[c], cur_pk, pkl) == 0) {
                            qw4_set_err(err_msg_opt, err_cap, "duplicate property in schema");
                            goto obj_fail;
                        }
                    }
                    scar_json_skip_ws(&pj);
                    if (pj.pos >= pj.len || pj.ptr[pj.pos] != ':') {
                        qw4_set_err(err_msg_opt, err_cap, "expected ':' after property key");
                        goto obj_fail;
                    }
                    pj.pos++;
                    scar_json_skip_ws(&pj);
                    size_t v0 = pj.pos;
                    if (pj.pos >= pj.len || pj.ptr[pj.pos] != '{' || scar_json_skip_value(&pj, 2) != 0) {
                        qw4_set_err(err_msg_opt, err_cap, "property schema must be a JSON object");
                        goto obj_fail;
                    }
                    uint16_t koff = 0u, klen = 0u;
                    int pool_rc = is_xml_root_obj
                        ? qw4_gr_pool_add(gs, cur_pk, pkl, &koff, &klen)
                        : qw4_gr_pool_add_json_escaped(gs, cur_pk, pkl, 0, &koff, &klen);
                    if (pool_rc != 0) {
                        qw4_set_err(err_msg_opt, err_cap, "schema string pool overflow");
                        goto obj_fail;
                    }
                    raw_keys[pcnt]  = cur_pk;
                    cur_pk          = NULL;
                    raw_klens[pcnt] = pkl;
                    val_ptrs[pcnt]  = pj.ptr + v0;
                    val_lens[pcnt]  = pj.pos - v0;
                    gs->props[gs->num_props].key_off = koff;
                    gs->props[gs->num_props].key_len = klen;
                    gs->num_props++;
                    pcnt++;
                    scar_json_skip_ws(&pj);
                    if (pj.pos < pj.len && pj.ptr[pj.pos] == ',') { pj.pos++; scar_json_skip_ws(&pj); continue; }
                    if (pj.pos < pj.len && pj.ptr[pj.pos] == '}') { pj.pos++; break; }
                    qw4_set_err(err_msg_opt, err_cap, "malformed 'properties' object");
                    goto obj_fail;
                }
            }
        }

        /* Compile child schemas AFTER allocating this object's contiguous props[pstart..pstart+pcnt-1]! */
        for (uint8_t c = 0u; c < pcnt; ++c) {
            uint8_t child = 0u;
            if (qw4_gr_compile_schema_node(gs, val_ptrs[c], val_lens[c], strict_mode, 0, is_xml_root_obj,
                                           depth + 1u, &child, err_msg_opt, err_cap) != 0) {
                goto obj_fail;
            }
            gs->props[pstart + c].val_node   = child;
            /* Qwen4 XML emits both "string" and ["string","null"] unquoted (qw4_append_xml_param_value_json
             * handles force_string==1 and force_string==2 "null" -> null without double-quoting). */
            gs->props[pstart + c].is_str_xml = (gs->nodes[child].kind == (uint8_t)QW4_GN_STRING) ? 1u : 0u;
        }

        uint32_t rmask = 0u;
        if (has_req) {
            ScarJsonCursor rj = { req_ptr, req_len, 0u };
            rj.pos++; /* '[' */
            scar_json_skip_ws(&rj);
            if (rj.pos < rj.len && rj.ptr[rj.pos] == ']') {
                rj.pos++;
            } else {
                for (;;) {
                    char rk[QW4_XML_IDENT_BUF_CAP];
                    size_t rkl = 0u;
                    if (scar_json_parse_string(&rj, rk, sizeof(rk), &rkl, 0) != 0 ||
                        !qw4_utf8_is_valid_span((const uint8_t*)rk, rkl)) {
                        qw4_set_err(err_msg_opt, err_cap, "invalid string in 'required'");
                        goto obj_fail;
                    }
                    int found = -1;
                    for (uint8_t c = 0u; c < pcnt; ++c) {
                        if (raw_klens[c] == rkl && memcmp(raw_keys[c], rk, rkl) == 0) { found = (int)c; break; }
                    }
                    if (found < 0) {
                        qw4_set_err(err_msg_opt, err_cap, "'required' key must be declared in 'properties'");
                        goto obj_fail;
                    }
                    rmask |= (1u << (uint32_t)found);
                    scar_json_skip_ws(&rj);
                    if (rj.pos < rj.len && rj.ptr[rj.pos] == ',') { rj.pos++; scar_json_skip_ws(&rj); continue; }
                    if (rj.pos < rj.len && rj.ptr[rj.pos] == ']') { rj.pos++; break; }
                    qw4_set_err(err_msg_opt, err_cap, "malformed 'required' array");
                    goto obj_fail;
                }
            }
        }
        for (uint8_t c = 0u; c < pcnt; ++c) free(raw_keys[c]);
        gs->nodes[nidx].start_idx = pstart;
        gs->nodes[nidx].count     = pcnt;
        gs->nodes[nidx].req_mask  = rmask;
        goto obj_done;
obj_fail:
        free(cur_pk);
        for (uint8_t c = 0u; c < pcnt; ++c) free(raw_keys[c]);
        return -1;
obj_done:
        ;
    } else if (kind == QW4_GN_ARRAY) {
        if (has_items) {
            uint8_t item_n = 0u;
            if (qw4_gr_compile_schema_node(gs, items_ptr, items_len, strict_mode, 0, 0,
                                           depth + 1u, &item_n, err_msg_opt, err_cap) != 0) {
                return -1;
            }
            gs->nodes[nidx].item_node = item_n;
        } else {
            gs->nodes[nidx].item_node = 0u; /* Reuse reserved node 0 (QW4_GN_ANY) */
        }
    }

    *out_node = nidx;
    return 0;
}

static int qw4_gr_step_utf8(uint8_t* rem, uint8_t* lo, uint8_t* hi, uint8_t b) {
    if (*rem > 0u) {
        if (b < *lo || b > *hi) return 0;
        (*rem)--;
        *lo = 0x80u;
        *hi = 0xBFu;
        return 1;
    }
    if (b <= 0x7Fu) return 1;
    if (b >= 0xC2u && b <= 0xDFu) { *rem = 1u; *lo = 0x80u; *hi = 0xBFu; return 1; }
    if (b == 0xE0u)               { *rem = 2u; *lo = 0xA0u; *hi = 0xBFu; return 1; }
    if ((b >= 0xE1u && b <= 0xECu) || (b >= 0xEEu && b <= 0xEFu)) {
        *rem = 2u; *lo = 0x80u; *hi = 0xBFu; return 1;
    }
    if (b == 0xEDu)               { *rem = 2u; *lo = 0x80u; *hi = 0x9Fu; return 1; }
    if (b == 0xF0u)               { *rem = 3u; *lo = 0x90u; *hi = 0xBFu; return 1; }
    if (b >= 0xF1u && b <= 0xF3u) { *rem = 3u; *lo = 0x80u; *hi = 0xBFu; return 1; }
    if (b == 0xF4u)               { *rem = 3u; *lo = 0x80u; *hi = 0x8Fu; return 1; }
    return 0;
}

static int qw4_gr_is_hex(uint8_t b) {
    return ((b >= '0' && b <= '9') || (b >= 'a' && b <= 'f') || (b >= 'A' && b <= 'F')) ? 1 : 0;
}

static int qw4_gr_push_node(const ScarQw4GrammarSampler* gs, Qw4PdaState* st, uint8_t node_idx) {
    if (st->depth >= (uint8_t)QW4_GR_MAX_DEPTH || node_idx >= gs->num_nodes) return 0;
    Qw4GrFrame* f = &st->stack[st->depth++];
    memset(f, 0, sizeof(*f));
    f->node_idx = node_idx;
    f->phase    = (uint8_t)QW4_FP_VAL_START;
    return 1;
}

static void qw4_gr_init_pda_state(const ScarQw4GrammarSampler* gs, Qw4PdaState* st, int enable_thinking) {
    memset(st, 0, sizeof(*st));
    if (enable_thinking != 0) {
        st->outer_phase = (uint8_t)QW4_OUT_PRE_THINK;
    } else {
        st->outer_phase = (uint8_t)QW4_OUT_PAYLOAD;
        if (!gs->payload_is_xml) {
            (void)qw4_gr_push_node(gs, st, gs->root_node);
        } else {
            st->xml_phase = (uint8_t)QW4_XP_OPEN_TC;
        }
    }
}

/* Anti-tag-corruption filter: blocks raw "<think>", "</think>", "<tool_call>", "</tool_call>" inside JSON output. */
static int qw4_gr_check_json_ban_tags(Qw4PdaState* st, uint8_t b) {
    static const Qw4GrTagSpec k_ban[4] = {
        { SCAR_QW4_THINK_OPEN_TAG,  (uint8_t)SCAR_QW4_THINK_OPEN_TAG_LEN },
        { SCAR_QW4_THINK_CLOSE_TAG, (uint8_t)SCAR_QW4_THINK_CLOSE_TAG_LEN },
        { "<tool_call>",            11u },
        { "</tool_call>",           12u }
    };
    return qw4_gr_check_ban_tags(&st->ban_tag_mask, &st->ban_tag_pos, k_ban, 4u, b);
}

static int qw4_gr_step_json_str_byte(Qw4GrFrame* f, uint8_t b, int canonical_key_esc) {
    if (f->str_esc == 1u) {
        if (b == (uint8_t)'"' || b == (uint8_t)'\\' || (!canonical_key_esc && b == (uint8_t)'/') ||
            b == (uint8_t)'b' || b == (uint8_t)'f'  || b == (uint8_t)'n' ||
            b == (uint8_t)'r' || b == (uint8_t)'t') {
            f->str_esc = 0u;
            return 1;
        }
        if (b == (uint8_t)'u') {
            f->str_esc = canonical_key_esc ? 6u : 2u;
            return 1;
        }
        return 0;
    }
    if (f->str_esc == 2u) {
        if (!qw4_gr_is_hex(b)) return 0;
        f->str_esc = (b == (uint8_t)'d' || b == (uint8_t)'D') ? 11u : 3u;
        return 1;
    }
    if (f->str_esc >= 3u && f->str_esc <= 5u) {
        if (!qw4_gr_is_hex(b)) return 0;
        f->str_esc = (f->str_esc == 5u) ? 0u : (uint8_t)(f->str_esc + 1u);
        return 1;
    }
    if (f->str_esc == 11u) {
        if (!qw4_gr_is_hex(b)) return 0;
        /* Reject lone low surrogate \uDC00..\uDFFF; track high surrogate \uD800..\uDBFF -> mandatory \uDC00..\uDFFF */
        if (b == (uint8_t)'c' || b == (uint8_t)'C' || b == (uint8_t)'d' || b == (uint8_t)'D' ||
            b == (uint8_t)'e' || b == (uint8_t)'E' || b == (uint8_t)'f' || b == (uint8_t)'F') {
            return 0;
        }
        if (b == (uint8_t)'8' || b == (uint8_t)'9' ||
            b == (uint8_t)'a' || b == (uint8_t)'A' || b == (uint8_t)'b' || b == (uint8_t)'B') {
            f->str_esc = 12u;
            return 1;
        }
        f->str_esc = 4u; /* U+D000..U+D7FF non-surrogate BMP */
        return 1;
    }
    if (f->str_esc == 12u || f->str_esc == 13u) {
        if (!qw4_gr_is_hex(b)) return 0;
        f->str_esc = (uint8_t)(f->str_esc + 1u);
        return 1;
    }
    if (f->str_esc == 14u) {
        if (b != (uint8_t)'\\') return 0;
        f->str_esc = 15u;
        return 1;
    }
    if (f->str_esc == 15u) {
        if (b != (uint8_t)'u') return 0;
        f->str_esc = 16u;
        return 1;
    }
    if (f->str_esc == 16u) {
        if (b != (uint8_t)'d' && b != (uint8_t)'D') return 0;
        f->str_esc = 17u;
        return 1;
    }
    if (f->str_esc == 17u) {
        if (!(b == (uint8_t)'c' || b == (uint8_t)'C' || b == (uint8_t)'d' || b == (uint8_t)'D' ||
              b == (uint8_t)'e' || b == (uint8_t)'E' || b == (uint8_t)'f' || b == (uint8_t)'F')) {
            return 0;
        }
        f->str_esc = 18u;
        return 1;
    }
    if (f->str_esc == 18u) {
        if (!qw4_gr_is_hex(b)) return 0;
        f->str_esc = 5u; /* 4th hex digit of low surrogate finishes in state 5 -> 0 */
        return 1;
    }
    if (f->str_esc == 6u) {
        if (b != (uint8_t)'0') return 0;
        f->str_esc = 7u;
        return 1;
    }
    if (f->str_esc == 7u) {
        if (b != (uint8_t)'0') return 0;
        f->str_esc = 8u;
        return 1;
    }
    if (f->str_esc == 8u) {
        if (b == (uint8_t)'0') { f->str_esc = 9u;  return 1; }
        if (b == (uint8_t)'1') { f->str_esc = 10u; return 1; }
        return 0;
    }
    if (f->str_esc == 9u) {
        /* 0000..000f lowercase excluding 0008 (\b), 0009 (\t), 000a (\n), 000c (\f), 000d (\r) */
        if ((b >= (uint8_t)'0' && b <= (uint8_t)'7') ||
            b == (uint8_t)'b' || b == (uint8_t)'e' || b == (uint8_t)'f') {
            f->str_esc = 0u;
            return 1;
        }
        return 0;
    }
    if (f->str_esc == 10u) {
        /* 0010..001f canonical lowercase hex */
        if ((b >= (uint8_t)'0' && b <= (uint8_t)'9') ||
            (b >= (uint8_t)'a' && b <= (uint8_t)'f')) {
            f->str_esc = 0u;
            return 1;
        }
        return 0;
    }
    if (f->utf8_rem == 0u && b < 0x20u) return 0;
    if (!qw4_gr_step_utf8(&f->utf8_rem, &f->utf8_lo, &f->utf8_hi, b)) return 0;
    if (f->utf8_rem == 0u && b == (uint8_t)'\\') f->str_esc = 1u;
    return 1;
}

static void qw4_gr_init_num_frame(Qw4GrFrame* f, Qw4GrFramePhase ph, uint8_t int_sig_digits) {
    f->phase      = (uint8_t)ph;
    f->match_pos  = 1u;
    f->utf8_lo    = int_sig_digits;
    f->utf8_hi    = 0u;
    f->lit_id     = 0u;
    f->alive_mask = 0u;
}

static int qw4_gr_step_num_exp_digit(Qw4GrFrame* f, uint8_t b) {
    if (f->match_pos >= 64u || f->utf8_hi >= 4u) return 0;
    uint32_t next_exp = f->alive_mask * 10u + (uint32_t)(b - (uint8_t)'0');
    if (f->lit_id == 0u) {
        if ((uint32_t)f->utf8_lo + next_exp > 308u) return 0; /* Strictly < 10^308 < DBL_MAX */
    } else {
        if (next_exp > 400u) return 0;
    }
    f->alive_mask = next_exp;
    f->utf8_hi++;
    f->match_pos++;
    f->phase = (uint8_t)QW4_FP_NUM_EDIG;
    return 1;
}

static int qw4_gr_consume_ws(Qw4PdaState* st, uint8_t max_run) {
    if (st->ws_run >= max_run) return 0;
    st->ws_run++;
    return 1;
}

static int qw4_gr_step_json_stack(const ScarQw4GrammarSampler* gs, Qw4PdaState* st, uint8_t b) {
    static const struct { const char* s; uint8_t len; } k_lits[3] = {
        { "true", 4u }, { "false", 5u }, { "null", 4u }
    };

retry_json:
    if (st->depth == 0u) return 0;
    Qw4GrFrame* f = &st->stack[st->depth - 1u];
    const Qw4GrNode* nd = &gs->nodes[f->node_idx];

    switch ((Qw4GrFramePhase)f->phase) {
    case QW4_FP_VAL_START:
        if (st->depth == 1u && gs->payload_is_xml) {
            /* Qwen4 XML strips at most 1 leading '\n'; forbid spaces/tabs/\r/\n\n so values never coerce to string! */
            if (b == (uint8_t)'\n') return qw4_gr_consume_ws(st, 1u);
            st->ws_run = 0u;
        } else {
            if (qw4_is_ascii_ws(b)) {
                const uint8_t cap = (st->depth == 1u) ? 2u : 16u;
                return qw4_gr_consume_ws(st, cap);
            }
            st->ws_run = 0u;
        }
        if (nd->allow_null && nd->kind != (uint8_t)QW4_GN_ENUM && b == (uint8_t)'n') {
            f->phase     = (uint8_t)QW4_FP_LIT;
            f->lit_id    = 2u;
            f->match_pos = 1u;
            return 1;
        }
        switch ((Qw4GrNodeKind)nd->kind) {
        case QW4_GN_ANY:
            if (b == (uint8_t)'{') {
                f->phase      = (uint8_t)QW4_FP_OBJ_FIRST;
                f->seen_mask  = 0u;
                f->alive_mask = 0u;
                return 1;
            }
            if (b == (uint8_t)'[') { f->phase = (uint8_t)QW4_FP_ARR_FIRST; return 1; }
            if (b == (uint8_t)'"') { f->phase = (uint8_t)QW4_FP_STR; f->str_esc = 0u; f->utf8_rem = 0u; return 1; }
            if (b == (uint8_t)'-') { qw4_gr_init_num_frame(f, QW4_FP_NUM_SIGN, 0u); return 1; }
            if (b == (uint8_t)'0') { qw4_gr_init_num_frame(f, QW4_FP_NUM_ZERO, 0u); return 1; }
            if (b >= (uint8_t)'1' && b <= (uint8_t)'9') { qw4_gr_init_num_frame(f, QW4_FP_NUM_INT, 1u); return 1; }
            if (b == (uint8_t)'t') { f->phase = (uint8_t)QW4_FP_LIT; f->lit_id = 0u; f->match_pos = 1u; return 1; }
            if (b == (uint8_t)'f') { f->phase = (uint8_t)QW4_FP_LIT; f->lit_id = 1u; f->match_pos = 1u; return 1; }
            if (b == (uint8_t)'n') { f->phase = (uint8_t)QW4_FP_LIT; f->lit_id = 2u; f->match_pos = 1u; return 1; }
            return 0;
        case QW4_GN_OBJECT:
            if (b != (uint8_t)'{') return 0;
            f->phase     = (uint8_t)QW4_FP_OBJ_FIRST;
            f->seen_mask = 0u;
            return 1;
        case QW4_GN_ARRAY:
            if (b != (uint8_t)'[') return 0;
            f->phase = (uint8_t)QW4_FP_ARR_FIRST;
            return 1;
        case QW4_GN_STRING:
            if (b != (uint8_t)'"') return 0;
            f->phase = (uint8_t)QW4_FP_STR; f->str_esc = 0u; f->utf8_rem = 0u;
            return 1;
        case QW4_GN_INTEGER:
        case QW4_GN_NUMBER:
            if (b == (uint8_t)'-') { qw4_gr_init_num_frame(f, QW4_FP_NUM_SIGN, 0u); return 1; }
            if (b == (uint8_t)'0') { qw4_gr_init_num_frame(f, QW4_FP_NUM_ZERO, 0u); return 1; }
            if (b >= (uint8_t)'1' && b <= (uint8_t)'9') { qw4_gr_init_num_frame(f, QW4_FP_NUM_INT, 1u); return 1; }
            return 0;
        case QW4_GN_BOOL:
            if (b == (uint8_t)'t') { f->phase = (uint8_t)QW4_FP_LIT; f->lit_id = 0u; f->match_pos = 1u; return 1; }
            if (b == (uint8_t)'f') { f->phase = (uint8_t)QW4_FP_LIT; f->lit_id = 1u; f->match_pos = 1u; return 1; }
            return 0;
        case QW4_GN_NULL:
            if (b == (uint8_t)'n') { f->phase = (uint8_t)QW4_FP_LIT; f->lit_id = 2u; f->match_pos = 1u; return 1; }
            return 0;
        case QW4_GN_ENUM: {
            uint32_t alive = 0u;
            uint32_t done_m = 0u;
            for (uint8_t i = 0u; i < nd->count; ++i) {
                const Qw4GrEnumItem* ei = &gs->enums[nd->start_idx + i];
                if (ei->lit_len > 0u && (uint8_t)gs->str_pool[ei->lit_off] == b) {
                    alive |= (1u << i);
                    if (ei->lit_len == 1u) done_m |= (1u << i);
                }
            }
            if (alive == 0u) return 0;
            if (done_m != 0u && alive == done_m) {
                st->depth--;
                return 1;
            }
            f->phase      = (uint8_t)QW4_FP_ENUM;
            f->alive_mask = alive;
            f->match_pos  = 1u;
            return 1;
        }
        }
        return 0;

    case QW4_FP_OBJ_FIRST: {
        if (qw4_is_ascii_ws(b)) return qw4_gr_consume_ws(st, 16u);
        st->ws_run = 0u;
        const int is_any = (nd->kind == (uint8_t)QW4_GN_ANY) ? 1 : 0;
        const uint32_t req_m = is_any ? 0u : nd->req_mask;
        const uint32_t all_m = is_any ? 0u : qw4_gr_bitmask_u32(nd->count);
        const int can_add = is_any ? 1 : (int)nd->allow_add;
        if (b == (uint8_t)'}') {
            if ((f->seen_mask & req_m) != req_m) return 0;
            st->depth--;
            return 1;
        }
        if (b != (uint8_t)'"' || st->depth >= (uint8_t)QW4_GR_MAX_DEPTH) return 0;
        if (!can_add && (all_m & ~f->seen_mask) == 0u) return 0;
        f->phase      = (uint8_t)QW4_FP_OBJ_KEY;
        f->alive_mask = can_add ? all_m : (all_m & ~f->seen_mask);
        f->match_pos  = 0u;
        f->str_esc    = 0u;
        f->utf8_rem   = 0u;
        return 1;
    }

    case QW4_FP_OBJ_KEY_Q: {
        if (qw4_is_ascii_ws(b)) return qw4_gr_consume_ws(st, 16u);
        st->ws_run = 0u;
        if (b != (uint8_t)'"' || st->depth >= (uint8_t)QW4_GR_MAX_DEPTH) return 0;
        const int is_any  = (nd->kind == (uint8_t)QW4_GN_ANY) ? 1 : 0;
        const int can_add = is_any ? 1 : (int)nd->allow_add;
        const uint32_t all_m = is_any ? 0u : qw4_gr_bitmask_u32(nd->count);
        f->phase      = (uint8_t)QW4_FP_OBJ_KEY;
        f->alive_mask = can_add ? all_m : (all_m & ~f->seen_mask);
        f->match_pos  = 0u;
        f->str_esc    = 0u;
        f->utf8_rem   = 0u;
        return 1;
    }

    case QW4_FP_OBJ_KEY: {
        const int is_any  = (nd->kind == (uint8_t)QW4_GN_ANY) ? 1 : 0;
        const int can_add = is_any ? 1 : (int)nd->allow_add;
        if (f->str_esc == 0u && f->utf8_rem == 0u && b == (uint8_t)'"') {
            int matched = -1;
            if (!is_any && f->alive_mask != 0u) {
                for (uint8_t i = 0u; i < nd->count; ++i) {
                    if ((f->alive_mask & (1u << i)) != 0u &&
                        gs->props[nd->start_idx + i].key_len == f->match_pos) {
                        matched = (int)i;
                        break;
                    }
                }
            }
            if (matched >= 0) {
                if ((f->seen_mask & (1u << (uint32_t)matched)) != 0u) return 0; /* Reject duplicate declared key! */
                f->seen_mask  |= (1u << (uint32_t)matched);
                f->active_prop = (uint8_t)matched;
                f->phase       = (uint8_t)QW4_FP_OBJ_COLON;
                return 1;
            }
            if (!can_add) return 0;
            f->active_prop = 0xFFu;
            f->phase       = (uint8_t)QW4_FP_OBJ_COLON;
            return 1;
        }
        /* Enforce canonical RFC-8259 key-escape bijection matching scar_json_escape_bytes when allow_add == 1 */
        const int canonical_key_esc = (!is_any && can_add && nd->count > 0u) ? 1 : 0;
        if (!qw4_gr_step_json_str_byte(f, b, canonical_key_esc)) return 0;
        if (!is_any && f->alive_mask != 0u) {
            uint32_t nm = 0u;
            for (uint8_t i = 0u; i < nd->count; ++i) {
                if ((f->alive_mask & (1u << i)) == 0u) continue;
                const Qw4GrProp* pr = &gs->props[nd->start_idx + i];
                if (f->match_pos < pr->key_len && (uint8_t)gs->str_pool[pr->key_off + f->match_pos] == b) {
                    nm |= (1u << i);
                }
            }
            f->alive_mask = nm;
        }
        if (!can_add && f->alive_mask == 0u) return 0;
        if (f->match_pos < UINT16_MAX) f->match_pos++;
        return 1;
    }

    case QW4_FP_OBJ_COLON: {
        if (qw4_is_ascii_ws(b)) return qw4_gr_consume_ws(st, 16u);
        st->ws_run = 0u;
        if (b != (uint8_t)':') return 0;
        f->phase = (uint8_t)QW4_FP_OBJ_NEXT;
        uint8_t child_node = 0u; /* Node 0 is always reserved QW4_GN_ANY */
        if (nd->kind == (uint8_t)QW4_GN_OBJECT && f->active_prop != 0xFFu) {
            child_node = gs->props[nd->start_idx + f->active_prop].val_node;
        }
        return qw4_gr_push_node(gs, st, child_node);
    }

    case QW4_FP_OBJ_NEXT: {
        if (qw4_is_ascii_ws(b)) return qw4_gr_consume_ws(st, 16u);
        st->ws_run = 0u;
        const int is_any = (nd->kind == (uint8_t)QW4_GN_ANY) ? 1 : 0;
        const uint32_t req_m = is_any ? 0u : nd->req_mask;
        const uint32_t all_m = is_any ? 0u : qw4_gr_bitmask_u32(nd->count);
        const int can_add = is_any ? 1 : (int)nd->allow_add;
        if (b == (uint8_t)'}') {
            if ((f->seen_mask & req_m) != req_m) return 0;
            st->depth--;
            return 1;
        }
        if (b == (uint8_t)',') {
            if (st->depth >= (uint8_t)QW4_GR_MAX_DEPTH) return 0; /* Never dead-end at ':' */
            if (!can_add && (all_m & ~f->seen_mask) == 0u) return 0; /* prevent dead-end trailing comma */
            f->phase = (uint8_t)QW4_FP_OBJ_KEY_Q;
            return 1;
        }
        return 0;
    }

    case QW4_FP_ARR_FIRST:
        if (qw4_is_ascii_ws(b)) return qw4_gr_consume_ws(st, 16u);
        st->ws_run = 0u;
        if (b == (uint8_t)']') { st->depth--; return 1; }
        f->phase = (uint8_t)QW4_FP_ARR_NEXT;
        {
            uint8_t elem_n = (nd->kind == (uint8_t)QW4_GN_ARRAY) ? nd->item_node : 0u;
            if (!qw4_gr_push_node(gs, st, elem_n)) return 0;
            goto retry_json;
        }

    case QW4_FP_ARR_NEXT:
        if (qw4_is_ascii_ws(b)) return qw4_gr_consume_ws(st, 16u);
        st->ws_run = 0u;
        if (b == (uint8_t)']') { st->depth--; return 1; }
        if (b == (uint8_t)',') {
            uint8_t elem_n = (nd->kind == (uint8_t)QW4_GN_ARRAY) ? nd->item_node : 0u;
            return qw4_gr_push_node(gs, st, elem_n);
        }
        return 0;

    case QW4_FP_STR:
        if (f->str_esc == 0u && f->utf8_rem == 0u && b == (uint8_t)'"') { st->depth--; return 1; }
        return qw4_gr_step_json_str_byte(f, b, 0);

    case QW4_FP_NUM_SIGN:
        if (b == (uint8_t)'0') { f->phase = (uint8_t)QW4_FP_NUM_ZERO; f->match_pos++; return 1; }
        if (b >= (uint8_t)'1' && b <= (uint8_t)'9') {
            f->phase   = (uint8_t)QW4_FP_NUM_INT;
            f->utf8_lo = 1u;
            f->match_pos++;
            return 1;
        }
        return 0;

    case QW4_FP_NUM_ZERO: {
        const int is_int = (nd->kind == (uint8_t)QW4_GN_INTEGER) ? 1 : 0;
        if (!is_int && b == (uint8_t)'.') {
            if (f->match_pos > 58u) return 0;
            f->phase = (uint8_t)QW4_FP_NUM_DOT;
            f->match_pos++;
            return 1;
        }
        if (!is_int && (b == (uint8_t)'e' || b == (uint8_t)'E')) {
            if (f->match_pos > 60u) return 0;
            f->phase = (uint8_t)QW4_FP_NUM_EXP;
            f->match_pos++;
            return 1;
        }
        if (b >= (uint8_t)'0' && b <= (uint8_t)'9') return 0; /* RFC-8259 forbids leading zeros! */
        st->depth--;
        if (st->depth == 0u) return 2; /* Completed root value; caller re-handles b */
        goto retry_json;
    }

    case QW4_FP_NUM_INT: {
        const int is_int = (nd->kind == (uint8_t)QW4_GN_INTEGER) ? 1 : 0;
        if (b >= (uint8_t)'0' && b <= (uint8_t)'9') {
            if (f->match_pos >= 64u) return 0; /* Bound <= 64 chars (< 128 scar_json_parse_f64 cap) */
            f->match_pos++;
            f->utf8_lo++;
            return 1;
        }
        if (!is_int && b == (uint8_t)'.') {
            if (f->match_pos > 58u) return 0;
            f->phase = (uint8_t)QW4_FP_NUM_DOT;
            f->match_pos++;
            return 1;
        }
        if (!is_int && (b == (uint8_t)'e' || b == (uint8_t)'E')) {
            if (f->match_pos > 60u) return 0;
            f->phase = (uint8_t)QW4_FP_NUM_EXP;
            f->match_pos++;
            return 1;
        }
        st->depth--;
        if (st->depth == 0u) return 2;
        goto retry_json;
    }

    case QW4_FP_NUM_DOT:
        if (b >= (uint8_t)'0' && b <= (uint8_t)'9') {
            if (f->match_pos >= 64u) return 0;
            f->phase = (uint8_t)QW4_FP_NUM_FRAC;
            f->match_pos++;
            return 1;
        }
        return 0;

    case QW4_FP_NUM_FRAC:
        if (b >= (uint8_t)'0' && b <= (uint8_t)'9') {
            if (f->match_pos >= 64u) return 0;
            f->match_pos++;
            return 1;
        }
        if (b == (uint8_t)'e' || b == (uint8_t)'E') {
            if (f->match_pos > 60u) return 0;
            f->phase = (uint8_t)QW4_FP_NUM_EXP;
            f->match_pos++;
            return 1;
        }
        st->depth--;
        if (st->depth == 0u) return 2;
        goto retry_json;

    case QW4_FP_NUM_EXP:
        if (b == (uint8_t)'+' || b == (uint8_t)'-') {
            if (f->match_pos >= 63u) return 0;
            f->lit_id = (b == (uint8_t)'-') ? 1u : 0u;
            f->match_pos++;
            f->phase = (uint8_t)QW4_FP_NUM_ESIGN;
            return 1;
        }
        if (b >= (uint8_t)'0' && b <= (uint8_t)'9') return qw4_gr_step_num_exp_digit(f, b);
        return 0;

    case QW4_FP_NUM_ESIGN:
        if (b >= (uint8_t)'0' && b <= (uint8_t)'9') return qw4_gr_step_num_exp_digit(f, b);
        return 0;

    case QW4_FP_NUM_EDIG:
        if (b >= (uint8_t)'0' && b <= (uint8_t)'9') return qw4_gr_step_num_exp_digit(f, b);
        st->depth--;
        if (st->depth == 0u) return 2;
        goto retry_json;

    case QW4_FP_LIT:
        if (f->lit_id >= 3u || f->match_pos >= k_lits[f->lit_id].len) return 0;
        if ((uint8_t)k_lits[f->lit_id].s[f->match_pos] != b) return 0;
        f->match_pos++;
        if (f->match_pos == k_lits[f->lit_id].len) st->depth--;
        return 1;

    case QW4_FP_ENUM: {
        uint32_t next_alive = 0u;
        uint32_t next_done  = 0u;
        uint32_t prev_done  = 0u;
        for (uint8_t i = 0u; i < nd->count; ++i) {
            if ((f->alive_mask & (1u << i)) == 0u) continue;
            const Qw4GrEnumItem* ei = &gs->enums[nd->start_idx + i];
            if (ei->lit_len == f->match_pos) prev_done |= (1u << i);
            if (f->match_pos < ei->lit_len && (uint8_t)gs->str_pool[ei->lit_off + f->match_pos] == b) {
                next_alive |= (1u << i);
                if (f->match_pos + 1u == ei->lit_len) next_done |= (1u << i);
            }
        }
        if (next_alive == 0u) {
            if (prev_done != 0u) {
                st->depth--;
                if (st->depth == 0u) return 2;
                goto retry_json;
            }
            return 0;
        }
        f->alive_mask = next_alive;
        f->match_pos++;
        if (next_done != 0u && next_alive == next_done) {
            st->depth--;
        }
        return 1;
    }
    }
    return 0;
}

static int qw4_gr_step_xml_payload(const ScarQw4GrammarSampler* gs, Qw4PdaState* st, uint8_t b) {
    static const char k_tc_open[]   = "<tool_call>";
    static const char k_tc_close[]  = "</tool_call>";
    static const char k_fn_open[]   = "<function=";
    static const char k_fn_close[]  = "function>";
    static const char k_p_tag[]     = "arameter=";
    static const char k_p_close[]   = "</parameter>";

retry_xml:
    switch ((Qw4GrXmlPhase)st->xml_phase) {
    case QW4_XP_OPEN_TC:
        if (st->xml_pos == 0u && qw4_is_ascii_ws(b)) return qw4_gr_consume_ws(st, 4u);
        st->ws_run = 0u;
        if (st->xml_pos >= 11u || (uint8_t)k_tc_open[st->xml_pos] != b) return 0;
        st->xml_pos++;
        if (st->xml_pos == 11u) { st->xml_phase = (uint8_t)QW4_XP_FUNC_OPEN; st->xml_pos = 0u; }
        return 1;

    case QW4_XP_FUNC_OPEN:
        if (st->xml_pos == 0u && qw4_is_ascii_ws(b)) return qw4_gr_consume_ws(st, 4u);
        st->ws_run = 0u;
        if (st->xml_pos >= 10u || (uint8_t)k_fn_open[st->xml_pos] != b) return 0;
        st->xml_pos++;
        if (st->xml_pos == 10u) {
            st->xml_phase      = (uint8_t)QW4_XP_FUNC_NAME;
            st->xml_pos        = 0u;
            st->xml_alive_mask = (gs->num_tools == 32u) ? 0xFFFFFFFFu : ((1u << gs->num_tools) - 1u);
        }
        return 1;

    case QW4_XP_FUNC_NAME:
        if (b == (uint8_t)'>') {
            int matched = -1;
            for (uint16_t ti = 0u; ti < gs->num_tools; ++ti) {
                if ((st->xml_alive_mask & (1u << ti)) != 0u && gs->tools[ti].name_len == st->xml_pos) {
                    matched = (int)ti;
                    break;
                }
            }
            if (matched < 0) return 0;
            st->xml_active_tool = (uint8_t)matched;
            st->xml_seen_mask   = 0u;
            st->xml_param_cnt   = 0u;
            st->xml_extra_cnt   = 0u;
            st->xml_phase       = (uint8_t)QW4_XP_PARAM_OR_END;
            st->xml_pos         = 0u;
            return 1;
        }
        {
            uint32_t nm = 0u;
            for (uint16_t ti = 0u; ti < gs->num_tools; ++ti) {
                if ((st->xml_alive_mask & (1u << ti)) == 0u) continue;
                const Qw4GrTool* tl = &gs->tools[ti];
                if (st->xml_pos < tl->name_len && (uint8_t)gs->str_pool[tl->name_off + st->xml_pos] == b) {
                    nm |= (1u << ti);
                }
            }
            if (nm == 0u) return 0;
            st->xml_alive_mask = nm;
            st->xml_pos++;
            return 1;
        }

    case QW4_XP_PARAM_OR_END:
        if (qw4_is_ascii_ws(b)) return qw4_gr_consume_ws(st, 4u);
        st->ws_run = 0u;
        if (b != (uint8_t)'<') return 0;
        st->xml_phase = (uint8_t)QW4_XP_AFTER_LT;
        return 1;

    case QW4_XP_AFTER_LT: {
        const Qw4GrNode* pnd = &gs->nodes[gs->tools[st->xml_active_tool].params_node];
        const uint32_t all_m = qw4_gr_bitmask_u32(pnd->count);
        if (b == (uint8_t)'/') {
            if ((st->xml_seen_mask & pnd->req_mask) != pnd->req_mask) return 0;
            st->xml_phase = (uint8_t)QW4_XP_FUNC_CLOSE;
            st->xml_pos   = 0u;
            return 1;
        }
        if (b == (uint8_t)'p') {
            if (st->xml_param_cnt >= (uint8_t)QW4_XML_MAX_PARAMS) return 0;
            if (!pnd->allow_add && (all_m & ~st->xml_seen_mask) == 0u) return 0;
            st->xml_phase = (uint8_t)QW4_XP_PARAM_TAG;
            st->xml_pos   = 0u;
            return 1;
        }
        return 0;
    }

    case QW4_XP_FUNC_CLOSE:
        if (st->xml_pos >= 9u || (uint8_t)k_fn_close[st->xml_pos] != b) return 0;
        st->xml_pos++;
        if (st->xml_pos == 9u) { st->xml_phase = (uint8_t)QW4_XP_TC_CLOSE; st->xml_pos = 0u; }
        return 1;

    case QW4_XP_TC_CLOSE:
        if (st->xml_pos == 0u && qw4_is_ascii_ws(b)) return qw4_gr_consume_ws(st, 4u);
        st->ws_run = 0u;
        if (st->xml_pos >= 12u || (uint8_t)k_tc_close[st->xml_pos] != b) return 0;
        st->xml_pos++;
        if (st->xml_pos == 12u) { st->outer_phase = (uint8_t)QW4_OUT_DONE; st->xml_pos = 0u; st->ws_run = 0u; }
        return 1;

    case QW4_XP_PARAM_TAG:
        if (st->xml_pos >= 9u || (uint8_t)k_p_tag[st->xml_pos] != b) return 0;
        st->xml_pos++;
        if (st->xml_pos == 9u) {
            const Qw4GrNode* pnd = &gs->nodes[gs->tools[st->xml_active_tool].params_node];
            const uint32_t all_m   = qw4_gr_bitmask_u32(pnd->count);
            const uint32_t miss_m  = pnd->req_mask & ~st->xml_seen_mask;
            const uint32_t miss_c  = (uint32_t)scar_popcnt_u64((uint64_t)miss_m);
            const uint32_t rem_s   = (uint32_t)QW4_XML_MAX_PARAMS - (uint32_t)st->xml_param_cnt;
            st->xml_phase      = (uint8_t)QW4_XP_PARAM_NAME;
            st->xml_pos        = 0u;
            st->xml_utf8_rem   = 0u;
            st->xml_utf8_lo    = 0u;
            st->xml_utf8_hi    = 0u;
            st->xml_cur_hash   = 0ULL;
            st->xml_alive_mask = (rem_s <= miss_c) ? miss_m : (pnd->allow_add ? all_m : (all_m & ~st->xml_seen_mask));
        }
        return 1;

    case QW4_XP_PARAM_NAME: {
        const Qw4GrNode* pnd   = &gs->nodes[gs->tools[st->xml_active_tool].params_node];
        const uint32_t miss_c  = (uint32_t)scar_popcnt_u64((uint64_t)(pnd->req_mask & ~st->xml_seen_mask));
        const uint32_t rem_s   = (uint32_t)QW4_XML_MAX_PARAMS - (uint32_t)st->xml_param_cnt;
        const int allow_unreq  = (pnd->allow_add && rem_s > miss_c) ? 1 : 0;
        if (b == (uint8_t)'>') {
            if (st->xml_utf8_rem != 0u) return 0; /* Reject truncated multi-byte UTF-8 XML param name! */
            int matched = -1;
            for (uint8_t i = 0u; i < pnd->count; ++i) {
                if ((st->xml_alive_mask & (1u << i)) != 0u &&
                    gs->props[pnd->start_idx + i].key_len == st->xml_pos) {
                    matched = (int)i;
                    break;
                }
            }
            if (matched >= 0) {
                if ((st->xml_seen_mask & (1u << (uint32_t)matched)) != 0u) return 0; /* Reject duplicate XML param! */
                st->xml_seen_mask |= (1u << (uint32_t)matched);
                st->xml_param_cnt++;
                const Qw4GrProp* pr = &gs->props[pnd->start_idx + matched];
                st->ban_tag_mask = 0u;
                st->ban_tag_pos  = 0u;
                st->ws_run       = 0u;
                if (pr->is_str_xml) {
                    st->xml_phase     = (uint8_t)QW4_XP_PARAM_STR;
                    st->xml_close_pos = 0u;
                    st->xml_utf8_rem  = 0u;
                } else {
                    st->xml_phase = (uint8_t)QW4_XP_PARAM_JSON;
                    st->depth     = 0u;
                    if (!qw4_gr_push_node(gs, st, pr->val_node)) return 0;
                }
                return 1;
            }
            if (!allow_unreq || st->xml_pos == 0u || st->xml_extra_cnt >= (uint8_t)QW4_XML_MAX_PARAMS) return 0;
            const uint64_t h = scar_core_splitmix64(st->xml_cur_hash ^ (uint64_t)st->xml_pos);
            for (uint8_t ei = 0u; ei < st->xml_extra_cnt; ++ei) {
                if (st->xml_extra_h64[ei] == h) return 0; /* Reject duplicate undeclared XML param! */
            }
            st->xml_extra_h64[st->xml_extra_cnt++] = h;
            st->xml_param_cnt++;
            st->xml_phase     = (uint8_t)QW4_XP_PARAM_STR;
            st->xml_close_pos = 0u;
            st->ban_tag_mask  = 0u;
            st->ban_tag_pos   = 0u;
            st->xml_utf8_rem  = 0u;
            st->ws_run        = 0u;
            return 1;
        }
        /* Match qw4_xml_ident_valid byte predicate, RFC-3629 UTF-8, & QW4_XML_MAX_IDENT_LEN (exact parity!) */
        if (!qw4_xml_ident_byte_valid(b) || st->xml_pos >= (uint16_t)QW4_XML_MAX_IDENT_LEN ||
            !qw4_gr_step_utf8(&st->xml_utf8_rem, &st->xml_utf8_lo, &st->xml_utf8_hi, b)) {
            return 0;
        }
        st->xml_cur_hash = scar_core_splitmix64(st->xml_cur_hash ^ ((uint64_t)b + 0x100ULL));
        uint32_t nm = 0u;
        for (uint8_t i = 0u; i < pnd->count; ++i) {
            if ((st->xml_alive_mask & (1u << i)) == 0u) continue;
            const Qw4GrProp* pr = &gs->props[pnd->start_idx + i];
            if (st->xml_pos < pr->key_len && (uint8_t)gs->str_pool[pr->key_off + st->xml_pos] == b) {
                nm |= (1u << i);
            }
        }
        st->xml_alive_mask = nm;
        if (!allow_unreq && nm == 0u) return 0;
        st->xml_pos++;
        return 1;
    }

    case QW4_XP_PARAM_STR: {
        if (b == 0u) return 0;
        if (!qw4_gr_step_utf8(&st->xml_utf8_rem, &st->xml_utf8_lo, &st->xml_utf8_hi, b)) return 0;
        /* Forbid framing injection inside XML parameter string */
        static const Qw4GrTagSpec k_xban[5] = {
            { "<function=",   10u }, { "</function>",  11u },
            { "<parameter=",  11u }, { "<tool_call>",  11u }, { "</tool_call>", 12u }
        };
        if (!qw4_gr_check_ban_tags(&st->ban_tag_mask, &st->ban_tag_pos, k_xban, 5u, b)) return 0;
        if ((uint8_t)k_p_close[st->xml_close_pos] == b) {
            st->xml_close_pos++;
            if (st->xml_close_pos == 12u) {
                st->xml_phase     = (uint8_t)QW4_XP_PARAM_OR_END;
                st->xml_close_pos = 0u;
                st->ws_run        = 0u;
            }
        } else {
            st->xml_close_pos = (b == (uint8_t)'<') ? 1u : 0u;
        }
        return 1;
    }

    case QW4_XP_PARAM_JSON: {
        /* Anti-tool-call-smuggling: forbid ANY XML framing tag (incl. </parameter>) inside structured JSON param! */
        static const Qw4GrTagSpec k_xban6[6] = {
            { "<function=",   10u }, { "</function>",  11u },
            { "<parameter=",  11u }, { "</parameter>", 12u },
            { "<tool_call>",  11u }, { "</tool_call>", 12u }
        };
        if (!qw4_gr_check_ban_tags(&st->ban_tag_mask, &st->ban_tag_pos, k_xban6, 6u, b)) return 0;
        int jrc = qw4_gr_step_json_stack(gs, st, b);
        if (jrc == 0) return 0;
        if (st->depth == 0u) {
            st->xml_phase    = (uint8_t)QW4_XP_PARAM_CLOSE;
            st->xml_pos      = 0u;
            st->ban_tag_mask = 0u;
            st->ban_tag_pos  = 0u;
            st->ws_run       = 0u;
            if (jrc == 2) goto retry_xml;
        }
        return 1;
    }

    case QW4_XP_PARAM_CLOSE:
        /* Qwen4 XML strips at most 1 trailing '\n'; forbid spaces/tabs/\r/\n\n! */
        if (st->xml_pos == 0u && b == (uint8_t)'\n') return qw4_gr_consume_ws(st, 1u);
        st->ws_run = 0u;
        if (st->xml_pos >= 12u || (uint8_t)k_p_close[st->xml_pos] != b) return 0;
        st->xml_pos++;
        if (st->xml_pos == 12u) { st->xml_phase = (uint8_t)QW4_XP_PARAM_OR_END; st->xml_pos = 0u; st->ws_run = 0u; }
        return 1;
    }
    return 0;
}

static int qw4_gr_step_byte(const ScarQw4GrammarSampler* gs, Qw4PdaState* st, uint8_t b) {
    static const char k_th_open[]  = SCAR_QW4_THINK_OPEN_TAG;
    static const char k_th_close[] = SCAR_QW4_THINK_CLOSE_TAG;
    static const char k_tc_open[]  = "<tool_call>";

retry_outer:
    switch ((Qw4GrOuterPhase)st->outer_phase) {
    case QW4_OUT_PRE_THINK:
        if (st->pre_tag_pos == 0u) {
            if (qw4_is_ascii_ws(b)) return qw4_gr_consume_ws(st, 2u);
            st->ws_run = 0u;
            if (b == (uint8_t)'<') {
                st->pre_tag_mask = gs->payload_is_xml ? 0x03u : 0x01u;
                st->pre_tag_pos  = 1u;
                return 1;
            }
            if (!gs->payload_is_xml) {
                st->outer_phase = (uint8_t)QW4_OUT_PAYLOAD;
                st->depth       = 0u;
                if (!qw4_gr_push_node(gs, st, gs->root_node)) return 0;
                goto retry_outer;
            }
            return 0;
        } else {
            uint8_t nm = 0u;
            if ((st->pre_tag_mask & 0x01u) != 0u &&
                st->pre_tag_pos < (uint8_t)SCAR_QW4_THINK_OPEN_TAG_LEN &&
                (uint8_t)k_th_open[st->pre_tag_pos] == b) {
                if ((uint8_t)(st->pre_tag_pos + 1u) == (uint8_t)SCAR_QW4_THINK_OPEN_TAG_LEN) {
                    st->outer_phase     = (uint8_t)QW4_OUT_IN_THINK;
                    st->pre_tag_mask    = 0u;
                    st->pre_tag_pos     = 0u;
                    st->think_close_pos = 0u;
                    return 1;
                }
                nm |= 0x01u;
            }
            if ((st->pre_tag_mask & 0x02u) != 0u && st->pre_tag_pos < 11u && (uint8_t)k_tc_open[st->pre_tag_pos] == b) {
                if (st->pre_tag_pos + 1u == 11u) {
                    st->outer_phase  = (uint8_t)QW4_OUT_PAYLOAD;
                    st->pre_tag_mask = 0u;
                    st->pre_tag_pos  = 0u;
                    st->xml_phase    = (uint8_t)QW4_XP_FUNC_OPEN;
                    st->xml_pos      = 0u;
                    return 1;
                }
                nm |= 0x02u;
            }
            if (nm == 0u) return 0;
            st->pre_tag_mask = nm;
            st->pre_tag_pos++;
            return 1;
        }

    case QW4_OUT_IN_THINK:
        if (b == 0u) return 0;
        if ((uint8_t)k_th_close[st->think_close_pos] == b) {
            st->think_close_pos++;
            if (st->think_close_pos == (uint8_t)SCAR_QW4_THINK_CLOSE_TAG_LEN) {
                st->outer_phase     = (uint8_t)QW4_OUT_PAYLOAD;
                st->think_close_pos = 0u;
                st->ws_run          = 0u;
                if (!gs->payload_is_xml) {
                    st->depth = 0u;
                    if (!qw4_gr_push_node(gs, st, gs->root_node)) return 0;
                } else {
                    st->xml_phase = (uint8_t)QW4_XP_OPEN_TC;
                    st->xml_pos   = 0u;
                }
            }
        } else {
            st->think_close_pos = (b == (uint8_t)'<') ? 1u : 0u;
        }
        return 1;

    case QW4_OUT_PAYLOAD:
        if (gs->payload_is_xml) {
            return qw4_gr_step_xml_payload(gs, st, b);
        }
        if (!qw4_gr_check_json_ban_tags(st, b)) return 0;
        {
            int jrc = qw4_gr_step_json_stack(gs, st, b);
            if (jrc == 0) return 0;
            if (st->depth == 0u) {
                st->outer_phase = (uint8_t)QW4_OUT_DONE;
                st->ws_run      = 0u;
                if (jrc == 2) goto retry_outer;
            }
            return 1;
        }

    case QW4_OUT_DONE:
        return qw4_is_ascii_ws(b) ? qw4_gr_consume_ws(st, 2u) : 0;
    }
    return 0;
}

static int qw4_gr_can_accept_eof(const ScarQw4GrammarSampler* gs, const Qw4PdaState* st) {
    if (st->outer_phase == (uint8_t)QW4_OUT_DONE) return 1;
    if (st->outer_phase == (uint8_t)QW4_OUT_PAYLOAD && !gs->payload_is_xml && st->depth == 1u) {
        const Qw4GrFrame* f = &st->stack[0];
        if (f->phase == (uint8_t)QW4_FP_NUM_ZERO || f->phase == (uint8_t)QW4_FP_NUM_INT ||
            f->phase == (uint8_t)QW4_FP_NUM_FRAC || f->phase == (uint8_t)QW4_FP_NUM_EDIG) {
            return 1;
        }
        if (f->phase == (uint8_t)QW4_FP_ENUM) {
            const Qw4GrNode* nd = &gs->nodes[f->node_idx];
            for (uint8_t i = 0u; i < nd->count; ++i) {
                if ((f->alive_mask & (1u << i)) != 0u && gs->enums[nd->start_idx + i].lit_len == f->match_pos) {
                    return 1;
                }
            }
        }
    }
    return 0;
}

static inline void qw4_gr_copy_live_pda(const Qw4PdaState* src, Qw4PdaState* dst) {
    const size_t nbytes = offsetof(Qw4PdaState, stack) + (size_t)src->depth * sizeof(Qw4GrFrame);
    memcpy(dst, src, nbytes);
    if (src->xml_extra_cnt > 0u) {
        memcpy(dst->xml_extra_h64, src->xml_extra_h64, (size_t)src->xml_extra_cnt * sizeof(uint64_t));
    }
}

/* Single-lookup fast candidate validator: 1 scar_bpe_token_bytes call, 0-copy fast-accept on 1-byte tokens
 * via ok_first_opt, and partial-depth PDA copy (~32-72 B vs 352 B) for multi-byte tokens. */
static int qw4_gr_token_allowed_fast(
    const ScarQw4GrammarSampler* gs,
    const ScarBpeView* bpe,
    const uint64_t ok_first_opt[4],
    int allow_stop,
    uint32_t tok,
    Qw4PdaState* out_next_opt
) {
    const uint8_t* ptr = NULL;
    uint32_t       len = 0u;
    if (bpe->hdr.eos_id != SCAR_QW4_VACUUM_TOKEN_SENTINEL && tok == bpe->hdr.eos_id) {
        if (!allow_stop) return 0;
        if (out_next_opt != NULL) qw4_gr_copy_live_pda(&gs->pda, out_next_opt);
        return 1;
    }
    if (scar_bpe_token_bytes(bpe, tok, &ptr, &len) != 0 || ptr == NULL || len == 0u) return 0;
    if (ptr[0] == (uint8_t)'<') {
        if ((len == 10u && memcmp(ptr, QW4_CHATML_IM_END, 10u) == 0) ||
            (len == 13u && memcmp(ptr, "<|endoftext|>", 13u) == 0)) {
            if (!allow_stop) return 0;
            if (out_next_opt != NULL) qw4_gr_copy_live_pda(&gs->pda, out_next_opt);
            return 1;
        }
        if (len == 12u && memcmp(ptr, QW4_CHATML_IM_START, 12u) == 0) return 0;
    }
    if (ok_first_opt != NULL) {
        const uint8_t b0 = ptr[0];
        if (((ok_first_opt[b0 >> 6] >> (b0 & 63u)) & 1ULL) == 0ULL) return 0;
        if (len == 1u && out_next_opt == NULL) return 1; /* 1-byte token already proven valid in ok_first! */
    }
    Qw4PdaState st;
    qw4_gr_copy_live_pda(&gs->pda, &st);
    for (uint32_t i = 0u; i < len; ++i) {
        if (!qw4_gr_step_byte(gs, &st, ptr[i])) return 0;
    }
    if (out_next_opt != NULL) qw4_gr_copy_live_pda(&st, out_next_opt);
    return 1;
}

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
) {
    if (req == NULL || vocab_size == 0u || vocab_size > (uint32_t)SCAR_BPE_MAX_VOCAB ||
        !scar_qw4_chat_request_needs_grammar(req)) {
        qw4_set_err(err_msg_opt, err_cap, "invalid arguments for grammar sampler");
        return NULL;
    }
    const size_t base_off = (sizeof(ScarQw4GrammarSampler) + 7u) & ~(size_t)7u;
    size_t ids_bytes = 0u, scores_bytes = 0u, probs_bytes = 0u, arena_bytes = 0u;
    if (scar_checked_mul_sz((size_t)vocab_size, sizeof(uint32_t), &ids_bytes) != 0 ||
        scar_checked_mul_sz((size_t)vocab_size, sizeof(float), &scores_bytes) != 0 ||
        scar_checked_mul_sz((size_t)vocab_size, sizeof(float), &probs_bytes) != 0 ||
        scar_checked_add_sz(base_off, ids_bytes, &arena_bytes) != 0 ||
        scar_checked_add_sz(arena_bytes, scores_bytes, &arena_bytes) != 0 ||
        scar_checked_add_sz(arena_bytes, probs_bytes, &arena_bytes) != 0) {
        qw4_set_err(err_msg_opt, err_cap, "vocab_size overflow allocating grammar sampler");
        return NULL;
    }
    uint8_t* raw_arena = (uint8_t*)calloc(1u, arena_bytes);
    if (raw_arena == NULL) {
        qw4_set_err(err_msg_opt, err_cap, "OOM allocating grammar sampler");
        return NULL;
    }
    ScarQw4GrammarSampler* gs = (ScarQw4GrammarSampler*)(void*)raw_arena;
    gs->cand_ids           = (uint32_t*)(void*)(raw_arena + base_off);
    gs->cand_scores        = (float*)(void*)(raw_arena + base_off + ids_bytes);
    gs->cand_probs         = (float*)(void*)(raw_arena + base_off + ids_bytes + scores_bytes);
    gs->vocab_size         = vocab_size;
    gs->inv_temp           = scar_core_sanitize_inv_temp_f32(inv_temp);
    gs->auto_cap_gain      = (scar_isfinite_f32(auto_cap_gain) && auto_cap_gain > 0.0f) ? auto_cap_gain : 0.0f;
    gs->vacuum_kappa       = (scar_isfinite_f32(vacuum_kappa) && vacuum_kappa > 0.0f) ? vacuum_kappa : 0.0f;
    gs->anti_loop_pen      = (scar_isfinite_f32(anti_loop_pen) && anti_loop_pen > 0.0f) ? anti_loop_pen : 0.0f;
    gs->reactive_anti_loop = (reactive_anti_loop != 0) ? 1 : 0;

    /* Reserve node 0 as QW4_GN_ANY so open additionalProperties always has a canonical fallback node. */
    uint8_t any_idx = 0u;
    if (qw4_gr_alloc_node(gs, QW4_GN_ANY, &any_idx) != 0) { free(gs); return NULL; }

    if (req->response_format_mode == SCAR_QW4_RESP_FMT_JSON_OBJECT) {
        uint8_t rnode = 0u;
        if (qw4_gr_alloc_node(gs, QW4_GN_OBJECT, &rnode) != 0) { free(gs); return NULL; }
        gs->nodes[rnode].allow_add = 1u;
        gs->root_node              = rnode;
        gs->payload_is_xml         = 0u;
    } else if (req->response_format_mode == SCAR_QW4_RESP_FMT_JSON_SCHEMA) {
        if (req->response_format_schema_json == NULL) {
            qw4_set_err(err_msg_opt, err_cap, "missing json_schema.schema");
            free(gs);
            return NULL;
        }
        uint8_t rnode = 0u;
        if (qw4_gr_compile_schema_node(gs, (const uint8_t*)req->response_format_schema_json,
                                       strlen(req->response_format_schema_json),
                                       req->response_format_strict, 0, 0, 0u, &rnode, err_msg_opt, err_cap) != 0) {
            free(gs);
            return NULL;
        }
        gs->root_node      = rnode;
        gs->payload_is_xml = 0u;
    } else {
        /* tool_choice == REQUIRED or NAMED -> compile declared tools into Qwen4 native XML <tool_call> PDA */
        if (req->tools_raw_json == NULL) {
            qw4_set_err(err_msg_opt, err_cap, "missing 'tools' for required/named tool_choice");
            free(gs);
            return NULL;
        }
        ScarJsonCursor tj = { (const uint8_t*)req->tools_raw_json, strlen(req->tools_raw_json), 0u };
        scar_json_skip_ws(&tj);
        if (tj.pos >= tj.len || tj.ptr[tj.pos] != '[') {
            qw4_set_err(err_msg_opt, err_cap, "malformed 'tools' array");
            free(gs);
            return NULL;
        }
        tj.pos++;
        scar_json_skip_ws(&tj);
        while (tj.pos < tj.len && tj.ptr[tj.pos] != ']') {
            size_t o0 = tj.pos;
            if (scar_json_skip_value(&tj, 0) != 0) {
                qw4_set_err(err_msg_opt, err_cap, "malformed tool entry");
                free(gs);
                return NULL;
            }
            const uint8_t* fn_ptr = NULL; size_t fn_len = 0u;
            const uint8_t* nm_ptr = NULL; size_t nm_len = 0u;
            if (!qw4_json_obj_find_field(tj.ptr + o0, tj.pos - o0, "function", 8u, 1, &fn_ptr, &fn_len) ||
                !qw4_json_obj_find_field(fn_ptr, fn_len, "name", 4u, 2, &nm_ptr, &nm_len)) {
                qw4_set_err(err_msg_opt, err_cap, "tool entry missing function.name");
                free(gs);
                return NULL;
            }
            {
                ScarJsonCursor nj = { nm_ptr, nm_len, 0u };
                char nm[129];
                size_t nml = 0u;
                if (scar_json_parse_string(&nj, nm, sizeof(nm), &nml, 0) != 0 || !qw4_xml_ident_valid(nm, nml)) {
                    qw4_set_err(err_msg_opt, err_cap, "invalid tool function.name");
                    free(gs);
                    return NULL;
                }
                {
                    int want_this = 1;
                    if (req->tool_choice_mode == SCAR_QW4_TOOL_CHOICE_NAMED &&
                        (req->tool_choice_name == NULL || strcmp(nm, req->tool_choice_name) != 0)) {
                        want_this = 0;
                    }
                    if (want_this) {
                        if (gs->num_tools >= (uint16_t)QW4_GR_MAX_TOOLS) {
                            qw4_set_err(err_msg_opt, err_cap, "'tools' exceeds 32-tool constrained cap");
                            free(gs);
                            return NULL;
                        }
                        uint16_t noff = 0u, nlen = 0u;
                        if (qw4_gr_pool_add(gs, nm, nml, &noff, &nlen) != 0) {
                            qw4_set_err(err_msg_opt, err_cap, "tool name pool overflow");
                            free(gs);
                            return NULL;
                        }
                        uint8_t pnode = 0u;
                        const uint8_t* pp = NULL; size_t pl = 0u;
                        if (qw4_json_obj_find_field(fn_ptr, fn_len, "parameters", 10u, 2, &pp, &pl)) {
                            if (qw4_gr_compile_schema_node(gs, pp, pl, 0, 1, 0, 0u, &pnode, err_msg_opt, err_cap) != 0 ||
                                gs->nodes[pnode].kind != (uint8_t)QW4_GN_OBJECT) {
                                if (err_msg_opt != NULL && err_msg_opt[0] == '\0') {
                                    qw4_set_err(err_msg_opt, err_cap, "tool 'parameters' must be an object schema");
                                }
                                free(gs);
                                return NULL;
                            }
                        } else {
                            if (qw4_gr_alloc_node(gs, QW4_GN_OBJECT, &pnode) != 0) { free(gs); return NULL; }
                            gs->nodes[pnode].allow_add = 1u;
                        }
                        gs->tools[gs->num_tools].name_off    = noff;
                        gs->tools[gs->num_tools].name_len    = nlen;
                        gs->tools[gs->num_tools].params_node = pnode;
                        gs->num_tools++;
                    }
                }
            }
            scar_json_skip_ws(&tj);
            if (tj.pos < tj.len && tj.ptr[tj.pos] == ',') { tj.pos++; scar_json_skip_ws(&tj); continue; }
            break;
        }
        if (gs->num_tools == 0u) {
            qw4_set_err(err_msg_opt, err_cap, "no valid declared tools matched 'tool_choice'");
            free(gs);
            return NULL;
        }
        gs->payload_is_xml = 1u;
    }

    qw4_gr_init_pda_state(gs, &gs->pda, req->enable_thinking);
    return gs;
}

void scar_qw4_grammar_destroy(ScarQw4GrammarSampler* gs) {
    free(gs);
}

void scar_qw4_grammar_clear_recent(ScarQw4GrammarSampler* gs) {
    if (gs == NULL) return;
    gs->recent_len = 0u;
    gs->recent_pos = 0u;
}

void scar_qw4_grammar_push_recent(ScarQw4GrammarSampler* gs, uint32_t token_id) {
    if (gs == NULL) return;
    gs->recent_tokens[gs->recent_pos] = token_id;
    gs->recent_pos = (gs->recent_pos + 1u) % SCAR_QW4_RECENT_RING_CAP;
    if (gs->recent_len < SCAR_QW4_RECENT_RING_CAP) gs->recent_len++;
}

int scar_qw4_grammar_accept_committed_token(
    ScarQw4GrammarSampler* gs,
    const ScarBpeView* bpe,
    uint32_t token_id
) {
    if (gs == NULL || bpe == NULL) return -1;
    const int allow_stop = qw4_gr_can_accept_eof(gs, &gs->pda);
    Qw4PdaState next_pda;
    if (!qw4_gr_token_allowed_fast(gs, bpe, NULL, allow_stop, token_id, &next_pda)) return -1;
    qw4_gr_copy_live_pda(&next_pda, &gs->pda);
    return 0;
}

static float qw4_gr_apply_recent_repulsion(
    const ScarQw4GrammarSampler* gs,
    uint32_t tok,
    float raw_z,
    float r_pen,
    uint32_t cyc_p
) {
    if (gs->anti_loop_pen <= 0.0f && r_pen <= 0.0f) return raw_z;
    const uint32_t rlen = gs->recent_len;
    int in_rec = 0;
    for (uint32_t r = 0u; r < rlen; ++r) {
        if (gs->recent_tokens[r] == tok) { in_rec = 1; break; }
    }
    if (!in_rec) return raw_z;
    int in_cyc = 0;
    if (r_pen > 0.0f) {
        for (uint32_t k = 0u; k < cyc_p; ++k) {
            if (gs->recent_tokens[scar_core_qw4_recent_chron_idx(rlen, gs->recent_pos, k)] == tok) {
                in_cyc = 1;
                break;
            }
        }
    }
    float pen = scar_core_qw4_repulsion_pen_f32(1, in_cyc, gs->anti_loop_pen, r_pen);
    return scar_core_sanitize_f32(raw_z - pen);
}

static void qw4_gr_top8_insert(float top8[SCAR_CAP_MARGIN_TOP_K], uint32_t* io_cnt, float v) {
    uint32_t n = *io_cnt;
    uint32_t pos = n;
    while (pos > 0u && v > top8[pos - 1u]) {
        if (pos < SCAR_CAP_MARGIN_TOP_K) top8[pos] = top8[pos - 1u];
        pos--;
    }
    if (pos < SCAR_CAP_MARGIN_TOP_K) {
        top8[pos] = v;
        if (n < SCAR_CAP_MARGIN_TOP_K) *io_cnt = n + 1u;
    }
}

int scar_qw4_grammar_select_token_tsallis15(
    ScarQw4GrammarSampler* gs,
    const ScarBpeView* bpe,
    const float* raw_logits,
    uint32_t vocab_size,
    ScarQw4StepMetrics* io_metrics
) {
    if (gs == NULL || bpe == NULL || raw_logits == NULL || io_metrics == NULL ||
        vocab_size == 0u || vocab_size != gs->vocab_size || vocab_size > (uint32_t)SCAR_BPE_MAX_VOCAB) {
        return -1;
    }

    /* Stage 1 (Law-9 Unconstrained Vacuum Precedence): NEVER override 0xFFFFFFFFu epistemic vacuum! */
    if (io_metrics->is_vacuum != 0u || io_metrics->chosen_token == SCAR_QW4_VACUUM_TOKEN_SENTINEL) {
        io_metrics->chosen_token = SCAR_QW4_VACUUM_TOKEN_SENTINEL;
        io_metrics->is_vacuum    = 1u;
        return 0;
    }

    const float inv_t      = gs->inv_temp;
    const int   allow_stop = qw4_gr_can_accept_eof(gs, &gs->pda);

    /* Stage 2 (Quantum Observer Theorem 2 Exact Fast-Accept): valid IFF support_size == 1 && auto_cap_gain == 0,
     * raw_logits[chosen_token] is finite, vacuum_kappa <= 1.0f, AND not under Wave 1A raw T=1.0 vacuum + repulsion
     * (where demoted non-admissible raw peak could hide admissible uncertainty!). */
    const int rep_active = (gs->anti_loop_pen > 0.0f || gs->reactive_anti_loop != 0) ? 1 : 0;
    const int fast_ok = (io_metrics->support_size == 1u && gs->auto_cap_gain == 0.0f &&
                         !(1.0f < gs->vacuum_kappa) &&
                         !(inv_t > 1.0f && gs->vacuum_kappa > 0.0f && rep_active)) ? 1 : 0;
    if (fast_ok && io_metrics->chosen_token < vocab_size &&
        scar_isfinite_f32(raw_logits[io_metrics->chosen_token]) &&
        qw4_gr_token_allowed_fast(gs, bpe, NULL, allow_stop, io_metrics->chosen_token, NULL)) {
        io_metrics->max_prob = 1.0f;
        return 0;
    }

    /* Build 256-bit admissible first-byte mask on the fly (~1-3 us using partial-depth PDA copy) */
    uint64_t ok_first[4] = { 0ULL, 0ULL, 0ULL, 0ULL };
    for (uint32_t b = 0u; b < 256u; ++b) {
        Qw4PdaState probe;
        qw4_gr_copy_live_pda(&gs->pda, &probe);
        if (qw4_gr_step_byte(gs, &probe, (uint8_t)b)) {
            ok_first[b >> 6] |= (1ULL << (b & 63u));
        }
    }

    float r_pen = 0.0f;
    uint32_t cyc_p = 0u;
    if (gs->reactive_anti_loop != 0 && gs->recent_len > 0u) {
        cyc_p = scar_qw4_detect_recent_cycle(gs->recent_tokens, gs->recent_len, gs->recent_pos, NULL);
        if (cyc_p > SCAR_QW4_REACTIVE_MAX_PERIOD) cyc_p = SCAR_QW4_REACTIVE_MAX_PERIOD;
        r_pen = scar_qw4_reactive_pen_f32(gs->reactive_anti_loop, cyc_p, gs->anti_loop_pen);
    }

    /* Stage 3A: Seed exact lower bounds (zmax_T, top8_floor) from top-64 raw logits (zero BPE calls during scan). */
    enum { SEED_K = 64u };
    float    seed_val[SEED_K];
    uint32_t seed_id[SEED_K];
    uint32_t seed_cnt = 0u;
    for (uint32_t t = 0u; t < vocab_size; ++t) {
        float rz = raw_logits[t];
        if (!scar_isfinite_f32(rz)) continue;
        if (seed_cnt < SEED_K || rz > seed_val[SEED_K - 1u]) {
            uint32_t pos = seed_cnt;
            while (pos > 0u && rz > seed_val[pos - 1u]) {
                if (pos < SEED_K) { seed_val[pos] = seed_val[pos - 1u]; seed_id[pos] = seed_id[pos - 1u]; }
                pos--;
            }
            if (pos < SEED_K) {
                seed_val[pos] = rz;
                seed_id[pos]  = t;
                if (seed_cnt < SEED_K) seed_cnt++;
            }
        }
    }

    int      have_zmax = 0;
    float    cur_zmax_T = -SCAR_FLT_MAX_F32;
    float    seed_top8[SCAR_CAP_MARGIN_TOP_K];
    uint32_t seed_top8_cnt = 0u;
    for (uint32_t si = 0u; si < seed_cnt; ++si) {
        uint32_t t = seed_id[si];
        if (!qw4_gr_token_allowed_fast(gs, bpe, ok_first, allow_stop, t, NULL)) continue;
        qw4_gr_top8_insert(seed_top8, &seed_top8_cnt, seed_val[si]);
        float pz   = qw4_gr_apply_recent_repulsion(gs, t, seed_val[si], r_pen, cyc_p);
        float zi_T = scar_clamp_f64_to_f32((double)pz * (double)inv_t);
        if (!have_zmax || zi_T > cur_zmax_T) { cur_zmax_T = zi_T; have_zmax = 1; }
    }

    /* Stage 3B: Single ascending scan 0..V-1 collecting 100% EXACT compacted admissible spherical cap + top-8 raw! */
    const int need_exact_top8 = (gs->auto_cap_gain > 0.0f || (inv_t > 1.0f && gs->vacuum_kappa > 0.0f)) ? 1 : 0;
    float    top8_adm_raw[SCAR_CAP_MARGIN_TOP_K];
    uint32_t top8_cnt = 0u;
    float    top8_floor = (seed_top8_cnt >= SCAR_CAP_MARGIN_TOP_K) ? seed_top8[SCAR_CAP_MARGIN_TOP_K - 1u] : -SCAR_FLT_MAX_F32;
    int      have_top8_floor = (seed_top8_cnt >= SCAR_CAP_MARGIN_TOP_K) ? 1 : 0;

    uint32_t* const c_ids    = gs->cand_ids;
    float*    const c_scores = gs->cand_scores;
    float*    const c_probs  = gs->cand_probs;
    uint32_t        c_cnt    = 0u;

    for (uint32_t t = 0u; t < vocab_size; ++t) {
        float rz = raw_logits[t];
        if (!scar_isfinite_f32(rz)) continue;

        /* Monotone raw upper bound: repulsion >= 0 => pz <= rz => raw_zi_T >= zi_T (skips >99.9% before repulsion!). */
        const float raw_zi_T  = scar_clamp_f64_to_f32((double)rz * (double)inv_t);
        const int   raw_cap   = (!have_zmax) || (raw_zi_T == cur_zmax_T) ||
                                (((double)raw_zi_T - (double)cur_zmax_T) >= -(double)SCAR_QW4_SAMP_FILTER_MARGIN_F32);
        const int   need_top8 = (need_exact_top8 && ((!have_top8_floor) || (rz >= top8_floor))) ? 1 : 0;
        if (!raw_cap && !need_top8) continue;

        float pz   = qw4_gr_apply_recent_repulsion(gs, t, rz, r_pen, cyc_p);
        float zi_T = scar_clamp_f64_to_f32((double)pz * (double)inv_t);
        const int need_cap = (!have_zmax) || (zi_T == cur_zmax_T) ||
                             (((double)zi_T - (double)cur_zmax_T) >= -(double)SCAR_QW4_SAMP_FILTER_MARGIN_F32);
        if (!need_cap && !need_top8) continue;

        if (!qw4_gr_token_allowed_fast(gs, bpe, ok_first, allow_stop, t, NULL)) continue;

        qw4_gr_top8_insert(top8_adm_raw, &top8_cnt, rz);
        if (top8_cnt >= SCAR_CAP_MARGIN_TOP_K) {
            if (!have_top8_floor || top8_adm_raw[SCAR_CAP_MARGIN_TOP_K - 1u] > top8_floor) {
                top8_floor = top8_adm_raw[SCAR_CAP_MARGIN_TOP_K - 1u];
            }
            have_top8_floor = 1;
        }

        if (!have_zmax || zi_T > cur_zmax_T) {
            cur_zmax_T = zi_T;
            have_zmax  = 1;
            /* Re-prune surviving candidates against tighter FP64 shifted window */
            uint32_t w = 0u;
            for (uint32_t k = 0u; k < c_cnt; ++k) {
                if ((c_scores[k] == cur_zmax_T) ||
                    (((double)c_scores[k] - (double)cur_zmax_T) >= -(double)SCAR_QW4_SAMP_FILTER_MARGIN_F32)) {
                    c_ids[w]    = c_ids[k];
                    c_scores[w] = c_scores[k];
                    w++;
                }
            }
            c_cnt = w;
        }
        if (((zi_T == cur_zmax_T) ||
             (((double)zi_T - (double)cur_zmax_T) >= -(double)SCAR_QW4_SAMP_FILTER_MARGIN_F32)) &&
            c_cnt < vocab_size) {
            c_ids[c_cnt]    = t;
            c_scores[c_cnt] = zi_T;
            c_cnt++;
        }
    }

    /* Dead-end or all-NaN admissible set -> Law-9 epistemic vacuum 0xFFFFFFFFu (never fall back to invalid syntax!) */
    if (c_cnt == 0u || !have_zmax) {
        io_metrics->chosen_token  = SCAR_QW4_VACUUM_TOKEN_SENTINEL;
        io_metrics->is_vacuum     = 1u;
        io_metrics->support_size  = 0u;
        io_metrics->max_prob      = 0.0f;
        io_metrics->cap_margin_m8 = 0.0f;
        return 0;
    }

    /* Stage 4: Exact Canonical Sovereign Readout over Compacted Admissible Subspace (Zero Softmax, Zero argmax!) */
    const float m8_adm = (top8_cnt > 0u) ? scar_top8_cap_margin_f32(top8_adm_raw, top8_cnt) : 0.0f;

    /* Wave 1A temperature-invariant raw T=1.0 Top-8 vacuum gate on admissible semantic-choice states (|A_t| >= 2). */
    if (inv_t > 1.0f && gs->vacuum_kappa > 0.0f && top8_cnt >= 2u) {
        float rv_mp = 0.0f;
        uint32_t rv_sp = 0u;
        if (scar_core_tsallis15_raw_top8_vac_triggers_f32(top8_adm_raw, top8_cnt, gs->vacuum_kappa, &rv_mp, &rv_sp) != 0) {
            io_metrics->chosen_token  = SCAR_QW4_VACUUM_TOKEN_SENTINEL;
            io_metrics->is_vacuum     = 1u;
            io_metrics->support_size  = rv_sp;
            io_metrics->max_prob      = rv_mp;
            io_metrics->cap_margin_m8 = m8_adm;
            return 0;
        }
    }

    /* Shift all candidates by cur_zmax_T in FP64 FIRST (exact Tsallis-1.5 shift/gauge invariance, immune to |z|>=2^24!) */
    for (uint32_t k = 0u; k < c_cnt; ++k) {
        c_scores[k] = scar_clamp_f64_to_f32((double)c_scores[k] - (double)cur_zmax_T);
    }

    /* Wave 2J-1b pre-cap_gain 1-pass vacuum guard + adaptive inv_temp gain on FP64-shifted scores */
    if (gs->auto_cap_gain > 0.0f) {
        int allow_cg = 1;
        if (gs->vacuum_kappa > 0.0f && c_cnt >= 2u) {
            const float sqrt_k = scar_core_tsallis15_vac_sqrt_k_f32(gs->vacuum_kappa);
            double vac_sum = 0.0;
            for (uint32_t k = 0u; k < c_cnt; ++k) {
                vac_sum += (double)scar_core_tsallis15_vac_term_f32(c_scores[k], 0.0f, sqrt_k);
            }
            allow_cg = scar_core_tsallis15_vac_allows_cap_gain_f32((float)vac_sum);
        }
        if (allow_cg) {
            const float cg_mul = scar_core_adaptive_inv_temp_f32(1.0f, gs->auto_cap_gain, m8_adm);
            for (uint32_t k = 0u; k < c_cnt; ++k) {
                c_scores[k] = scar_clamp_f64_to_f32((double)c_scores[k] * (double)cg_mul);
            }
        }
    }

    float lam = 0.0f;
    int supp_i = scar_tsallis15_probs_f32(c_scores, c_probs, &lam, (int)c_cnt);
    uint32_t supp = (supp_i > 0) ? (uint32_t)supp_i : 0u;
    float max_p = 0.0f;
    for (uint32_t k = 0u; k < c_cnt; ++k) {
        if (c_probs[k] > max_p) max_p = c_probs[k];
    }

    if (supp == 0u || max_p < gs->vacuum_kappa) {
        io_metrics->chosen_token  = SCAR_QW4_VACUUM_TOKEN_SENTINEL;
        io_metrics->is_vacuum     = 1u;
        io_metrics->support_size  = supp;
        io_metrics->max_prob      = max_p;
        io_metrics->cap_margin_m8 = m8_adm;
        return 0;
    }

    const float    u_qmc  = scar_core_noble8_qmc_u01_f32(io_metrics->step_idx, 0, 0);
    const uint32_t k_sel  = scar_tsallis15_select_qmc_u32(c_probs, 0u, c_cnt, u_qmc);
    const uint32_t chosen = (k_sel < c_cnt) ? c_ids[k_sel] : c_ids[0];

    io_metrics->chosen_token  = chosen;
    io_metrics->is_vacuum     = 0u;
    io_metrics->support_size  = supp;
    io_metrics->max_prob      = max_p;
    io_metrics->cap_margin_m8 = m8_adm;
    return 0;
}
