/*
 * native/src/c99/scar_qw4_containers.c
 *
 * Route 1 PoC (Qwen4-35B-SCache, Paper 2b) Dedicated Zero-Copy Law-1 Containers:
 *   1. SCARQW41 : 64-bit model manifest + LayerMoESlab + streaming atomic writer
 *   2. SCARENG1 : 64-bit O(1) mmap PLE/Engram table (E8 1.25 / E8-MS 1.50 bpw)
 *   3. SCARBPE1 : 64B-aligned binary uint32_t BPE table (zero JSON at runtime)
 *
 * Strictly Law-1 (disjoint spans, fail-closed bounds), Law-8 (memcpy/scar_ld_*
 * alignment-safe), Law-10 (atomic O_CREAT|O_EXCL|O_NOFOLLOW + fsync + rename).
 */

#ifndef _FILE_OFFSET_BITS
#define _FILE_OFFSET_BITS 64
#endif
#if !defined(_POSIX_C_SOURCE) || _POSIX_C_SOURCE < 200809L
#define _POSIX_C_SOURCE 200809L
#endif

#include "scar_qw4_containers.h"
#include "scar_qw4_engine.h"
#include "scar_qw4_internal.h"
#include "scar_codec_internal.h"
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <math.h>
#include <pthread.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

typedef char scar_assert_qw4_off_t_64b[(sizeof(off_t) >= 8) ? 1 : -1];

static int scar_fd_write_zeros_crc32(int fd, uint64_t count, uint32_t* io_crc_opt) {
    static const uint8_t zbuf[4096] = {0};
    while (count > 0ULL) {
        size_t chunk = (count > (uint64_t)sizeof(zbuf)) ? sizeof(zbuf) : (size_t)count;
        if (scar_write_all_fd(fd, zbuf, chunk) != 0) return -1;
        if (io_crc_opt != NULL) {
            *io_crc_opt = scar_crc32_compute(zbuf, chunk, *io_crc_opt);
        }
        count -= (uint64_t)chunk;
    }
    return 0;
}

static int scar_qw4_cmp_u32_asc(const void* a, const void* b) {
    uint32_t va = *(const uint32_t*)a;
    uint32_t vb = *(const uint32_t*)b;
    return (va < vb) ? -1 : ((va > vb) ? 1 : 0);
}

static int scar_qw4_cmp_u64_asc(const void* a, const void* b) {
    uint64_t va = *(const uint64_t*)a;
    uint64_t vb = *(const uint64_t*)b;
    return (va < vb) ? -1 : ((va > vb) ? 1 : 0);
}

/* ============================================================================
 * 1. SCARQW41 — 64-Bit Model Manifest + Contiguous LayerMoESlab
 * ============================================================================ */

size_t scar_qw4_pack_moe_slab_to_buf(
    uint32_t num_experts,
    uint32_t has_shared,
    uint32_t top_k,
    const ScarMoeSlabEntryInput* entries,
    uint32_t num_entries,
    uint8_t* dst,
    size_t dst_cap
) {
    if (num_experts == 0u || num_experts > SCAR_QW4_MAX_EXPERTS || has_shared > 1u) return 0u;
    if (top_k == 0u || top_k > SCAR_MOE_MAX_TOPK || top_k > num_experts) return 0u;
    uint32_t expected_entries = num_experts * 2u + (has_shared ? 3u : 0u);
    if (entries == NULL || num_entries != expected_entries || num_entries > 16384u) return 0u;

    uint64_t off = 64ULL + (uint64_t)num_entries * (uint64_t)sizeof(ScarMoeExpertEntry);
    if (scar_checked_align_pow2_u64(off, 64ULL, &off) != 0) return 0u;
    for (uint32_t i = 0u; i < num_entries; ++i) {
        if (entries[i].byte_len < 128u || (dst != NULL && entries[i].blob == NULL)) return 0u;
        uint64_t al = 0ULL;
        if (scar_checked_align_pow2_u64((uint64_t)entries[i].byte_len, 64ULL, &al) != 0) return 0u;
        if (scar_checked_add_u64(&off, al) != 0) return 0u;
    }
    if (off > 0x7FFFFFFFULL || !scar_u64_fits_size_t(off)) return 0u;
    size_t total = (size_t)off;
    if (dst == NULL) return total;
    if (dst_cap < total) return 0u;

    memset(dst, 0, total);
    ScarMoeSlabHeaderV1 sh;
    memset(&sh, 0, sizeof(sh));
    memcpy(sh.magic, "MOESLAB1", 8u);
    sh.num_entries    = num_entries;
    sh.num_experts    = num_experts;
    sh.has_shared     = has_shared;
    sh.top_k          = top_k;
    sh.entries_offset = 64u;
    sh.slab_bytes     = (uint32_t)total;
    memcpy(dst, &sh, sizeof(sh));

    uint64_t cur = 64ULL + (uint64_t)num_entries * (uint64_t)sizeof(ScarMoeExpertEntry);
    cur = SCAR_ALIGN64_U64(cur);
    for (uint32_t i = 0u; i < num_entries; ++i) {
        ScarMoeExpertEntry e;
        e.expert_id  = entries[i].expert_id;
        e.proj_kind  = entries[i].proj_kind;
        e.rel_offset = (uint32_t)cur;
        e.byte_len   = entries[i].byte_len;
        memcpy(dst + 64u + (size_t)i * sizeof(ScarMoeExpertEntry), &e, sizeof(e));
        memcpy(dst + (size_t)cur, entries[i].blob, (size_t)entries[i].byte_len);
        cur += SCAR_ALIGN64_U64((uint64_t)entries[i].byte_len);
    }

    if (scar_qw4_validate_moe_slab(dst, total, NULL) != 0) return 0u;
    return total;
}

int scar_qw4_validate_moe_slab(const uint8_t* slab_ptr, size_t slab_len, ScarMoeSlabHeaderV1* out_hdr) {
    if (slab_ptr == NULL || slab_len < 64u || slab_len > 0x7FFFFFFFu) {
        return -1;
    }
    ScarMoeSlabHeaderV1 sh;
    memcpy(&sh, slab_ptr, sizeof(sh));
    if (memcmp(sh.magic, "MOESLAB1", 8u) != 0) return -1;
    if (sh.entries_offset != 64u) return -1;
    if ((uint64_t)sh.slab_bytes != (uint64_t)slab_len) return -1;
    if (sh.num_experts == 0u || sh.num_experts > SCAR_QW4_MAX_EXPERTS) return -1;
    if (sh.has_shared > 1u) return -1;
    if (sh.top_k == 0u || sh.top_k > SCAR_MOE_MAX_TOPK || sh.top_k > sh.num_experts) return -1;
    uint32_t expected_entries = sh.num_experts * 2u + (sh.has_shared ? 3u : 0u);
    if (sh.num_entries != expected_entries || sh.num_entries > 16384u) return -1;
    for (uint32_t r = 0u; r < 8u; ++r) {
        if (sh.reserved[r] != 0u) return -1;
    }

    uint64_t entries_bytes = (uint64_t)sh.num_entries * (uint64_t)sizeof(ScarMoeExpertEntry);
    if (!scar_range_in_bounds_u64(64ULL, entries_bytes, (uint64_t)slab_len)) {
        return -1;
    }

    size_t span_cap = (size_t)sh.num_entries + 2u;
    ScarSpan64* spans = (ScarSpan64*)malloc(span_cap * sizeof(ScarSpan64));
    uint8_t* seen = (uint8_t*)calloc((size_t)sh.num_experts + 1u, 1u);
    if (spans == NULL || seen == NULL) {
        free(spans);
        free(seen);
        return -1;
    }

    size_t n_sp = 0u;
    spans[n_sp++] = (ScarSpan64){0ULL, 64ULL};
    spans[n_sp++] = (ScarSpan64){64ULL, 64ULL + entries_bytes};

    int ok = 1;
    for (uint32_t i = 0u; i < sh.num_entries; ++i) {
        ScarMoeExpertEntry e;
        memcpy(&e, slab_ptr + 64u + (size_t)i * sizeof(ScarMoeExpertEntry), sizeof(e));
        if (e.proj_kind > 4u) { ok = 0; break; }
        if (e.proj_kind <= 1u) {
            if (e.expert_id >= sh.num_experts) { ok = 0; break; }
        } else {
            if (sh.has_shared == 0u || e.expert_id != sh.num_experts) { ok = 0; break; }
        }
        uint8_t bit = (uint8_t)(1u << e.proj_kind);
        if ((seen[e.expert_id] & bit) != 0u) { ok = 0; break; }
        seen[e.expert_id] |= bit;

        if ((e.rel_offset & 63u) != 0u || e.rel_offset < 64u || e.byte_len < 128u) {
            ok = 0;
            break;
        }
        if (!scar_range_in_bounds_u64((uint64_t)e.rel_offset, (uint64_t)e.byte_len, (uint64_t)slab_len)) {
            ok = 0;
            break;
        }
        spans[n_sp++] = (ScarSpan64){(uint64_t)e.rel_offset, (uint64_t)e.rel_offset + (uint64_t)e.byte_len};
    }

    if (ok) {
        for (uint32_t e = 0u; e < sh.num_experts; ++e) {
            if (seen[e] != 0x03u) { ok = 0; break; }
        }
        if (ok && sh.has_shared == 1u && seen[sh.num_experts] != 0x1Cu) {
            ok = 0;
        }
    }
    if (ok && !scar_spans64_verify_disjoint(spans, n_sp)) {
        ok = 0;
    }
    free(spans);
    free(seen);
    if (!ok) return -1;
    if (out_hdr != NULL) *out_hdr = sh;
    return 0;
}

int scar_qw4_view_bind(const uint8_t* base, size_t byte_len, int verify_crc, ScarQw4View* out_view) {
    if (base == NULL || out_view == NULL || byte_len < sizeof(ScarQw4HeaderV1)) {
        return -1;
    }
    memset(out_view, 0, sizeof(*out_view));

    ScarQw4HeaderV1 hdr;
    memcpy(&hdr, base, sizeof(hdr));
    if (memcmp(hdr.magic, SCAR_QW4_MAGIC, 8u) != 0) return -1;
    if (hdr.version != SCAR_QW4_VERSION) return -1;
    if ((hdr.flags & ~SCAR_QW4_FLAG_KNOWN_MASK) != 0u) return -1;
    if (hdr.d_model < 64u || (hdr.d_model & 63u) != 0u || hdr.d_model > SCAR_QW4_MAX_DIM) return -1;
    if (hdr.num_layers == 0u || hdr.num_layers > SCAR_QW4_MAX_LAYERS) return -1;
    if (hdr.vocab_size == 0u || hdr.vocab_size > 2000000u) return -1;
    if (hdr.num_experts > SCAR_QW4_MAX_EXPERTS) return -1;
    if (hdr.num_experts == 0u) {
        if (hdr.moe_top_k != 0u) return -1;
    } else {
        if (hdr.moe_top_k == 0u || hdr.moe_top_k > SCAR_MOE_MAX_TOPK || hdr.moe_top_k > hdr.num_experts) {
            return -1;
        }
    }
    if (hdr.num_descriptors > SCAR_QW4_MAX_TENSORS) return -1;
    if (hdr.total_bytes != (uint64_t)byte_len) return -1;
    if ((hdr.total_bytes & ((uint64_t)SCAR_QW4_PAGE_ALIGN - 1ULL)) != 0ULL) return -1;

    uint32_t calc_hdr_crc = scar_crc32_compute(&hdr, offsetof(ScarQw4HeaderV1, hdr_crc32), 0u);
    if (calc_hdr_crc != hdr.hdr_crc32) return -1;
    if (verify_crc != 0) {
        uint32_t calc_pay_crc = scar_crc32_compute(base + 64u, byte_len - 64u, 0u);
        if (calc_pay_crc != hdr.payload_crc32) return -1;
    }

    uint64_t desc_bytes = (uint64_t)hdr.num_descriptors * (uint64_t)sizeof(ScarQw4TensorDescV1);
    if (hdr.num_descriptors == 0u) {
        if (hdr.desc_offset != 0ULL) return -1;
    } else {
        if ((hdr.desc_offset & 63ULL) != 0ULL || hdr.desc_offset < 64ULL) return -1;
        if (!scar_range_in_bounds_u64(hdr.desc_offset, desc_bytes, hdr.total_bytes)) return -1;
    }

    size_t span_cap = (size_t)hdr.num_descriptors + 2u;
    ScarSpan64* spans = (ScarSpan64*)malloc(span_cap * sizeof(ScarSpan64));
    uint32_t* ids = (hdr.num_descriptors > 0u)
        ? (uint32_t*)malloc((size_t)hdr.num_descriptors * sizeof(uint32_t))
        : NULL;
    if (spans == NULL || (hdr.num_descriptors > 0u && ids == NULL)) {
        free(spans);
        free(ids);
        return -1;
    }

    size_t n_sp = 0u;
    spans[n_sp++] = (ScarSpan64){0ULL, 64ULL};
    if (hdr.num_descriptors > 0u) {
        spans[n_sp++] = (ScarSpan64){hdr.desc_offset, hdr.desc_offset + desc_bytes};
    }

    /* Law 1 Phase A: Bounds, alignment, unique tensor_id & global span disjointness BEFORE payload reads/CRCs */
    int ok = 1;
    const uint8_t* descs_ptr = (hdr.num_descriptors > 0u) ? (base + (size_t)hdr.desc_offset) : NULL;
    for (uint32_t i = 0u; i < hdr.num_descriptors; ++i) {
        ScarQw4TensorDescV1 td;
        memcpy(&td, descs_ptr + (size_t)i * sizeof(ScarQw4TensorDescV1), sizeof(td));
        if (td.tensor_id == 0u) { ok = 0; break; }
        if (td.layer_idx != 0xFFFFFFFFu && td.layer_idx >= hdr.num_layers) { ok = 0; break; }
        if (td.kind < SCAR_QW4_TKIND_SC2D_BLOB || td.kind > SCAR_QW4_TKIND_RAW_I64) { ok = 0; break; }
        if (td.reserved[0] != 0ULL || td.reserved[1] != 0ULL) { ok = 0; break; }
        if ((td.byte_offset & 63ULL) != 0ULL || td.byte_offset < 64ULL || td.byte_len == 0ULL) {
            ok = 0;
            break;
        }
        if (!scar_u64_fits_size_t(td.byte_offset) || !scar_u64_fits_size_t(td.byte_len) ||
            !scar_range_in_bounds_u64(td.byte_offset, td.byte_len, hdr.total_bytes)) {
            ok = 0;
            break;
        }
        ids[i] = td.tensor_id;
        spans[n_sp++] = (ScarSpan64){td.byte_offset, td.byte_offset + td.byte_len};
    }

    if (ok && hdr.num_descriptors > 1u) {
        qsort(ids, (size_t)hdr.num_descriptors, sizeof(uint32_t), scar_qw4_cmp_u32_asc);
        for (uint32_t i = 1u; i < hdr.num_descriptors; ++i) {
            if (ids[i] == ids[i - 1u]) {
                ok = 0;
                break;
            }
        }
    }
    if (ok && !scar_spans64_verify_disjoint(spans, n_sp)) {
        ok = 0;
    }

    /* Law 1 Phase B: Deep LayerMoESlab validation & per-tensor CRC32 strictly AFTER disjointness passes */
    if (ok) {
        for (uint32_t i = 0u; i < hdr.num_descriptors; ++i) {
            ScarQw4TensorDescV1 td;
            memcpy(&td, descs_ptr + (size_t)i * sizeof(ScarQw4TensorDescV1), sizeof(td));
            if (td.kind == SCAR_QW4_TKIND_LAYER_MOE_SLAB) {
                ScarMoeSlabHeaderV1 sh;
                if (scar_qw4_validate_moe_slab(base + (size_t)td.byte_offset, (size_t)td.byte_len, &sh) != 0 ||
                    sh.num_experts != hdr.num_experts || sh.top_k != hdr.moe_top_k ||
                    sh.num_experts != td.rows || sh.has_shared != td.aux0) {
                    ok = 0;
                    break;
                }
            }
            if (verify_crc != 0) {
                if (scar_crc32_compute(base + (size_t)td.byte_offset, (size_t)td.byte_len, 0u) != td.tensor_crc32) {
                    ok = 0;
                    break;
                }
            }
        }
    }

    free(spans);
    free(ids);
    if (!ok) return -1;

    out_view->base_ptr  = base;
    out_view->byte_len  = byte_len;
    out_view->hdr       = hdr;
    out_view->descs_ptr = descs_ptr;
    return 0;
}

int scar_qw4_view_get_desc(const ScarQw4View* view, uint32_t idx, ScarQw4TensorDescV1* out_desc) {
    if (view == NULL || out_desc == NULL || view->descs_ptr == NULL || idx >= view->hdr.num_descriptors) {
        return -1;
    }
    memcpy(out_desc, view->descs_ptr + (size_t)idx * sizeof(ScarQw4TensorDescV1), sizeof(*out_desc));
    return 0;
}

int scar_qw4_view_find_tensor(const ScarQw4View* view, uint32_t tensor_id, ScarQw4TensorDescV1* out_desc) {
    if (view == NULL || out_desc == NULL || tensor_id == 0u || view->descs_ptr == NULL) {
        return -1;
    }
    for (uint32_t i = 0u; i < view->hdr.num_descriptors; ++i) {
        ScarQw4TensorDescV1 td;
        memcpy(&td, view->descs_ptr + (size_t)i * sizeof(ScarQw4TensorDescV1), sizeof(td));
        if (td.tensor_id == tensor_id) {
            *out_desc = td;
            return 0;
        }
    }
    return -1;
}

static int scar_qw4_writer_write_zeros(ScarQw4StreamWriter* w, uint64_t count, int update_crc) {
    return scar_fd_write_zeros_crc32(w->fd, count, update_crc ? &w->running_payload_crc : NULL);
}

int scar_qw4_writer_begin(
    ScarQw4StreamWriter* w,
    const char* dst_path,
    uint32_t flags,
    uint32_t d_model,
    uint32_t num_layers,
    uint32_t vocab_size,
    uint32_t num_experts,
    uint32_t moe_top_k,
    uint32_t max_descriptors
) {
    if (w == NULL || dst_path == NULL || dst_path[0] == '\0') return -1;
    memset(w, 0, sizeof(*w));
    w->fd = -1;

    if ((flags & ~SCAR_QW4_FLAG_KNOWN_MASK) != 0u) return -1;
    if (d_model < 64u || (d_model & 63u) != 0u || d_model > SCAR_QW4_MAX_DIM) return -1;
    if (num_layers == 0u || num_layers > SCAR_QW4_MAX_LAYERS) return -1;
    if (vocab_size == 0u || vocab_size > 2000000u) return -1;
    if (num_experts > SCAR_QW4_MAX_EXPERTS) return -1;
    if (num_experts == 0u) {
        if (moe_top_k != 0u) return -1;
    } else {
        if (moe_top_k == 0u || moe_top_k > SCAR_MOE_MAX_TOPK || moe_top_k > num_experts) return -1;
    }
    if (max_descriptors > SCAR_QW4_MAX_TENSORS) return -1;
    if (scar_dst_path_reject_nonreg(dst_path) != 0) return -1;

    size_t dlen = strlen(dst_path);
    if (dlen >= sizeof(w->dst_path)) return -1;
    memcpy(w->dst_path, dst_path, dlen + 1u);

    int fd = scar_open_unique_tmp_fd(dst_path, w->tmp_path, sizeof(w->tmp_path));
    if (fd < 0) return -1;
    w->fd = fd;

    size_t alloc_cnt = (max_descriptors > 0u) ? (size_t)max_descriptors : 1u;
    w->descs = (ScarQw4TensorDescV1*)calloc(alloc_cnt, sizeof(ScarQw4TensorDescV1));
    if (w->descs == NULL) {
        scar_qw4_writer_abort(w);
        return -1;
    }
    w->desc_cap = max_descriptors;
    w->desc_count = 0u;

    if (scar_qw4_writer_write_zeros(w, 64ULL, 0) != 0) {
        scar_qw4_writer_abort(w);
        return -1;
    }

    memcpy(w->hdr.magic, SCAR_QW4_MAGIC, 8u);
    w->hdr.version     = SCAR_QW4_VERSION;
    w->hdr.flags       = flags;
    w->hdr.d_model     = d_model;
    w->hdr.num_layers  = num_layers;
    w->hdr.vocab_size  = vocab_size;
    w->hdr.num_experts = num_experts;
    w->hdr.moe_top_k   = moe_top_k;
    w->cur_offset      = 64ULL;
    w->running_payload_crc = 0u;
    return 0;
}

int scar_qw4_writer_append_tensor(
    ScarQw4StreamWriter* w,
    uint32_t tensor_id,
    uint32_t layer_idx,
    uint32_t kind,
    uint32_t sub_id,
    uint32_t rows,
    uint32_t cols,
    uint32_t aux0,
    const uint8_t* data,
    uint64_t byte_len
) {
    if (w == NULL || w->fd < 0 || data == NULL || byte_len == 0ULL || !scar_u64_fits_size_t(byte_len)) {
        return -1;
    }
    if (tensor_id == 0u || w->desc_count >= w->desc_cap) return -1;
    if (layer_idx != 0xFFFFFFFFu && layer_idx >= w->hdr.num_layers) return -1;
    if (kind < SCAR_QW4_TKIND_SC2D_BLOB || kind > SCAR_QW4_TKIND_RAW_I64) return -1;
    for (uint32_t i = 0u; i < w->desc_count; ++i) {
        if (w->descs[i].tensor_id == tensor_id) return -1;
    }
    if (kind == SCAR_QW4_TKIND_LAYER_MOE_SLAB) {
        ScarMoeSlabHeaderV1 sh;
        if (scar_qw4_validate_moe_slab(data, (size_t)byte_len, &sh) != 0 ||
            sh.num_experts != w->hdr.num_experts || sh.top_k != w->hdr.moe_top_k ||
            sh.num_experts != rows || sh.has_shared != aux0) {
            return -1;
        }
    }

    uint64_t pad = (64ULL - (byte_len & 63ULL)) & 63ULL;
    uint64_t next_off = w->cur_offset;
    if (scar_checked_add_u64(&next_off, byte_len) != 0 || scar_checked_add_u64(&next_off, pad) != 0) {
        return -1;
    }

    uint64_t start_off = w->cur_offset;
    if (scar_write_all_fd(w->fd, data, (size_t)byte_len) != 0) {
        scar_qw4_writer_abort(w);
        return -1;
    }
    w->running_payload_crc = scar_crc32_compute(data, (size_t)byte_len, w->running_payload_crc);
    if (pad > 0ULL && scar_qw4_writer_write_zeros(w, pad, 1) != 0) {
        scar_qw4_writer_abort(w);
        return -1;
    }

    ScarQw4TensorDescV1 td;
    memset(&td, 0, sizeof(td));
    td.tensor_id    = tensor_id;
    td.layer_idx    = layer_idx;
    td.kind         = kind;
    td.sub_id       = sub_id;
    td.rows         = rows;
    td.cols         = cols;
    td.aux0         = aux0;
    td.tensor_crc32 = scar_crc32_compute(data, (size_t)byte_len, 0u);
    td.byte_offset  = start_off;
    td.byte_len     = byte_len;

    w->descs[w->desc_count++] = td;
    w->cur_offset = next_off;
    return 0;
}

int scar_qw4_writer_commit(ScarQw4StreamWriter* w) {
    if (w == NULL || w->fd < 0) return -1;

    uint64_t desc_off = 0ULL;
    if (w->desc_count > 0u) {
        desc_off = w->cur_offset;
        uint64_t desc_bytes = (uint64_t)w->desc_count * (uint64_t)sizeof(ScarQw4TensorDescV1);
        if (!scar_u64_fits_size_t(desc_bytes) || scar_checked_add_u64(&w->cur_offset, desc_bytes) != 0) {
            scar_qw4_writer_abort(w);
            return -1;
        }
        if (scar_write_all_fd(w->fd, w->descs, (size_t)desc_bytes) != 0) {
            scar_qw4_writer_abort(w);
            return -1;
        }
        w->running_payload_crc = scar_crc32_compute(w->descs, (size_t)desc_bytes, w->running_payload_crc);
    }

    uint64_t aligned_total = 0ULL;
    if (scar_checked_align_pow2_u64(w->cur_offset, (uint64_t)SCAR_QW4_PAGE_ALIGN, &aligned_total) != 0) {
        scar_qw4_writer_abort(w);
        return -1;
    }
    uint64_t tail_pad = aligned_total - w->cur_offset;
    if (tail_pad > 0ULL && scar_qw4_writer_write_zeros(w, tail_pad, 1) != 0) {
        scar_qw4_writer_abort(w);
        return -1;
    }
    w->cur_offset = aligned_total;

    w->hdr.num_descriptors = w->desc_count;
    w->hdr.desc_offset     = desc_off;
    w->hdr.total_bytes     = w->cur_offset;
    w->hdr.payload_crc32   = w->running_payload_crc;
    w->hdr.hdr_crc32       = scar_crc32_compute(&w->hdr, offsetof(ScarQw4HeaderV1, hdr_crc32), 0u);

    if (lseek(w->fd, 0, SEEK_SET) != 0) {
        scar_qw4_writer_abort(w);
        return -1;
    }
    if (scar_write_all_fd(w->fd, &w->hdr, sizeof(w->hdr)) != 0) {
        scar_qw4_writer_abort(w);
        return -1;
    }
    if (fsync(w->fd) != 0) {
        scar_qw4_writer_abort(w);
        return -1;
    }
    if (close(w->fd) != 0) {
        w->fd = -1;
        scar_qw4_writer_abort(w);
        return -1;
    }
    w->fd = -1;

    if (rename(w->tmp_path, w->dst_path) != 0) {
        scar_qw4_writer_abort(w);
        return -1;
    }

    free(w->descs);
    memset(w, 0, sizeof(*w));
    w->fd = -1;
    return 0;
}

void scar_qw4_writer_abort(ScarQw4StreamWriter* w) {
    if (w == NULL) return;
    if (w->fd >= 0) {
        (void)close(w->fd);
        w->fd = -1;
    }
    if (w->tmp_path[0] != '\0') {
        (void)unlink(w->tmp_path);
    }
    free(w->descs);
    memset(w, 0, sizeof(*w));
    w->fd = -1;
}

/* ============================================================================
 * 2. SCARENG1 — 64-Bit O(1) mmap & F_NOCACHE Cached PLE/Engram Container
 * ============================================================================ */

static int scar_engram_geom_valid(
    uint32_t row_dim,
    uint32_t num_heads,
    uint32_t ngram_size,
    uint64_t num_entries
) {
    if (!scar_engram_row_dim_valid(row_dim)) return 0;
    if (num_heads == 0u || num_heads > SCAR_ENGRAM_MAX_HEADS) return 0;
    if (ngram_size != 2u && ngram_size != 3u) return 0;
    if (num_entries == 0ULL) return 0;
    return 1;
}

/* Strictly Law-1 header-only validator: magic/version/flags -> hdr_crc32 -> geometry -> 64B alignment ->
 * overflow-safe bounds -> scar_spans64_verify_disjoint(3u). Runs BEFORE any pread() or slice at meta_offset! */
static int scar_engram_validate_hdr(
    const ScarEngramHeaderV1* hdr_in,
    uint64_t file_len,
    uint64_t* out_meta_bytes
) {
    if (out_meta_bytes != NULL) *out_meta_bytes = 0ULL;
    if (hdr_in == NULL || file_len < sizeof(ScarEngramHeaderV1)) return -1;
    ScarEngramHeaderV1 hdr = *hdr_in;
    if (memcmp(hdr.magic, SCAR_ENGRAM_MAGIC, 8u) != 0) return -1;
    if (hdr.version != SCAR_ENGRAM_VERSION) return -1;
    if ((hdr.flags & ~SCAR_ENGRAM_FLAG_KNOWN_MASK) != 0u) return -1;

    uint32_t calc_hdr_crc = scar_crc32_compute(&hdr, offsetof(ScarEngramHeaderV1, hdr_crc32), 0u);
    if (calc_hdr_crc != hdr.hdr_crc32) return -1;

    if (!scar_engram_geom_valid(hdr.row_dim, hdr.num_heads, hdr.ngram_size, hdr.num_entries)) return -1;
    int is_ms = ((hdr.flags & SCAR_ENGRAM_FLAG_MULTISHELL) != 0u) ? 1 : 0;
    uint32_t expected_stride = scar_engram_row_stride_bytes(hdr.row_dim, is_ms);
    if (hdr.row_stride_bytes != expected_stride) return -1;

    if ((hdr.meta_offset & 63ULL) != 0ULL || hdr.meta_offset < 64ULL) return -1;
    if ((hdr.data_offset & 63ULL) != 0ULL || hdr.data_offset < 64ULL) return -1;

    uint64_t meta_bytes = scar_engram_meta_bytes(hdr.num_heads);
    uint64_t data_bytes = 0ULL;
    if (scar_checked_mul_u64(hdr.num_entries, (uint64_t)hdr.row_stride_bytes, &data_bytes) != 0) {
        return -1;
    }
    if (!scar_range_in_bounds_u64(hdr.meta_offset, meta_bytes, file_len)) return -1;
    if (!scar_range_in_bounds_u64(hdr.data_offset, data_bytes, file_len)) return -1;

    ScarSpan64 spans[3] = {
        {0ULL, 64ULL},
        {hdr.meta_offset, hdr.meta_offset + meta_bytes},
        {hdr.data_offset, hdr.data_offset + data_bytes}
    };
    if (!scar_spans64_verify_disjoint(spans, 3u)) return -1;
    if (out_meta_bytes != NULL) *out_meta_bytes = meta_bytes;
    return 0;
}

static int scar_engram_parse_meta(
    const ScarEngramHeaderV1* hdr,
    const uint8_t* meta_src,
    size_t meta_avail,
    ScarEngramView* out_view
) {
    if (hdr == NULL || meta_src == NULL || out_view == NULL) return -1;
    uint64_t meta_bytes = scar_engram_meta_bytes(hdr->num_heads);
    if ((uint64_t)meta_avail < meta_bytes) return -1;

    for (uint32_t k = 0u; k < 3u; ++k) {
        out_view->multipliers[k] = scar_ld_le_i64(meta_src + (size_t)k * 8u);
    }
    const uint8_t* off_p = meta_src + 24u;
    const uint8_t* voc_p = off_p + (size_t)hdr->num_heads * 8u;
    for (uint32_t h = 0u; h < hdr->num_heads; ++h) {
        int64_t hoff = scar_ld_le_i64(off_p + (size_t)h * 8u);
        int64_t hvoc = scar_ld_le_i64(voc_p + (size_t)h * 8u);
        if (!scar_engram_head_span_valid(hoff, hvoc, hdr->num_entries)) {
            memset(out_view, 0, sizeof(*out_view));
            return -1;
        }
        out_view->head_offsets[h]     = hoff;
        out_view->head_vocab_sizes[h] = hvoc;
    }
    out_view->hdr = *hdr;
    return 0;
}

int scar_engram_view_bind(const uint8_t* base, size_t byte_len, int verify_crc, ScarEngramView* out_view) {
    if (base == NULL || out_view == NULL || byte_len < sizeof(ScarEngramHeaderV1)) {
        return -1;
    }
    memset(out_view, 0, sizeof(*out_view));

    ScarEngramHeaderV1 hdr;
    memcpy(&hdr, base, sizeof(hdr));
    uint64_t meta_bytes = 0ULL;
    /* Strictly Law-1: validate header CRC, geometry, bounds & 3-span disjointness BEFORE touching meta_offset! */
    if (scar_engram_validate_hdr(&hdr, (uint64_t)byte_len, &meta_bytes) != 0 ||
        scar_engram_parse_meta(&hdr, base + (size_t)hdr.meta_offset,
                               byte_len - (size_t)hdr.meta_offset, out_view) != 0) {
        memset(out_view, 0, sizeof(*out_view));
        return -1;
    }
    if (verify_crc != 0) {
        uint32_t calc_pay_crc = scar_crc32_compute(base + 64u, byte_len - 64u, 0u);
        if (calc_pay_crc != hdr.payload_crc32) {
            memset(out_view, 0, sizeof(*out_view));
            return -1;
        }
    }

    out_view->base_ptr = base;
    out_view->byte_len = byte_len;
    out_view->data_ptr = base + (size_t)hdr.data_offset;
    return 0;
}

int scar_engram_encode_row_f32(const float* row_in, uint32_t row_dim, int use_multishell, uint8_t* out_packed) {
    if (row_in == NULL || out_packed == NULL) return -1;
    if (!scar_engram_row_dim_valid(row_dim)) return -1;

    scar_ensure_global_luts();
    const float* signs64 = scar_get_canonical_signs64();
    uint32_t nblk = row_dim / 64u;
    size_t blk_stride = (size_t)scar_engram_row_stride_bytes(64u, use_multishell);

    for (uint32_t b = 0u; b < nblk; ++b) {
        float blk_clean[64];
        for (uint32_t i = 0u; i < 64u; ++i) {
            blk_clean[i] = scar_core_sanitize_f32(row_in[(size_t)b * 64u + i]);
        }
        uint8_t codes[8] = {0};
        uint16_t shells16 = 0u;
        float sc = 0.0f;
        if (use_multishell) {
            scar_quantize_block64_e8_ms_f32(blk_clean, 1, 1, signs64, codes, &shells16, &sc, NULL);
        } else {
            scar_quantize_block64_custom_soa_f32(blk_clean, 1, 1, 1, 1, NULL, signs64, codes, &sc, NULL);
        }

        uint16_t sc_h = (uint16_t)scar_core_f32_to_f16_pos_scale_bits(sc);
        if (sc_h == 0u) {
            memset(codes, 0, sizeof(codes));
            shells16 = 0u;
        } else if (use_multishell) {
            for (uint32_t g = 0u; g < 8u; ++g) {
                if (codes[g] == 0u) {
                    shells16 &= (uint16_t)~(3u << (2u * g));
                }
            }
        }

        uint8_t* dst = out_packed + (size_t)b * blk_stride;
        memcpy(dst, codes, 8u);
        if (use_multishell) {
            scar_st_u16(dst + 8u, shells16);
            scar_st_u16(dst + 10u, sc_h);
        } else {
            scar_st_u16(dst + 8u, sc_h);
        }
    }
    return 0;
}

static int scar_engram_decode_packed_row_f32(
    const ScarEngramHeaderV1* hdr,
    const uint8_t* row_ptr,
    float* out_row
) {
    if (hdr == NULL || row_ptr == NULL || out_row == NULL) return -1;
    if ((hdr->flags & ~SCAR_ENGRAM_FLAG_KNOWN_MASK) != 0u || !scar_engram_row_dim_valid(hdr->row_dim)) return -1;
    int is_ms = ((hdr->flags & SCAR_ENGRAM_FLAG_MULTISHELL) != 0u) ? 1 : 0;
    if (hdr->row_stride_bytes != scar_engram_row_stride_bytes(hdr->row_dim, is_ms)) return -1;
    scar_ensure_global_luts();
    const float (*e8_lut)[8] = scar_get_canonical_e8_lut();
    const float* signs64 = scar_get_canonical_signs64();
    size_t blk_stride = (size_t)scar_engram_row_stride_bytes(64u, is_ms);
    uint32_t nblk = hdr->row_dim / 64u;

    for (uint32_t b = 0u; b < nblk; ++b) {
        const uint8_t* bp = row_ptr + (size_t)b * blk_stride;
        uint16_t shells16 = is_ms ? scar_ld_u16(bp + 8u) : 0u;
        uint16_t sc_h     = scar_ld_u16(bp + (is_ms ? 10u : 8u));
        if ((sc_h & 0x8000u) != 0u || (sc_h & 0x7C00u) == 0x7C00u) {
            return -1;
        }
        float tmp[64];
        for (uint32_t g = 0u; g < 8u; ++g) {
            uint8_t c = bp[g];
            if (is_ms && c > 240u) return -1;
            uint32_t sh = is_ms ? scar_core_e8_ms_unpack_octad((uint32_t)shells16, g) : 0u;
            if (is_ms && c == 0u && sh != 0u) return -1;
            float smul = is_ms ? scar_core_e8_ms_shell_mul_f32(sh) : 1.0f;
            for (uint32_t k = 0u; k < 8u; ++k) {
                tmp[g * 8u + k] = e8_lut[c][k] * smul;
            }
        }
        float* dst_blk = out_row + (size_t)b * 64u;
        if (sc_h == 0u) {
            memset(dst_blk, 0, 64u * sizeof(float));
            continue;
        }
        scar_simd_fwht64_batch_f32(tmp, 1u, NULL);
        float sc = scar_f16_bits_to_f32(sc_h);
        for (uint32_t i = 0u; i < 64u; ++i) {
            dst_blk[i] = (tmp[i] * signs64[i]) * sc;
        }
    }
    return 0;
}

int scar_engram_decode_row_o1_f32(const ScarEngramView* view, uint64_t row_idx, float* out_row) {
    if (view == NULL || view->data_ptr == NULL || out_row == NULL) return -1;
    if (row_idx >= view->hdr.num_entries) return -1;

    uint64_t byte_off = 0ULL;
    if (scar_checked_mul_u64(row_idx, (uint64_t)view->hdr.row_stride_bytes, &byte_off) != 0) {
        return -1;
    }
    if (!scar_u64_fits_size_t(byte_off)) return -1;
    if (view->base_ptr != NULL || view->byte_len > 0u) {
        if (view->base_ptr == NULL || view->data_ptr < view->base_ptr) return -1;
        size_t data_base_off = (size_t)(view->data_ptr - view->base_ptr);
        if (data_base_off > view->byte_len) return -1;
        uint64_t avail = (uint64_t)(view->byte_len - data_base_off);
        if (!scar_range_in_bounds_u64(byte_off, (uint64_t)view->hdr.row_stride_bytes, avail)) return -1;
    }
    return scar_engram_decode_packed_row_f32(&view->hdr, view->data_ptr + (size_t)byte_off, out_row);
}

#define SCAR_ENGRAM_CACHE_WAYS                4u
#define SCAR_ENGRAM_CACHE_LOCK_STRIPES        64u
#define SCAR_ENGRAM_CACHE_SETS_PER_LOCK_SHIFT 4u   /* 16 sets/stripe => 512B tags + 128kB data (zero 128B false sharing) */
#define SCAR_ENGRAM_CACHE_LOCK_ALIGN          128u
#define SCAR_ENGRAM_CACHE_HAND_SHIFT          62u  /* Top 2 bits of tags[base_way] hold FIFO hand; 62-bit tag > INT64_MAX/10 */
#define SCAR_ENGRAM_CACHE_TAG_MASK            ((1ULL << SCAR_ENGRAM_CACHE_HAND_SHIFT) - 1ULL)
#define SCAR_ENGRAM_CACHE_FAST_ROW_BYTES      256u /* Stack fast-path (<= 256B => zero ___chkstk_darwin stack probe) */
#define SCAR_ENGRAM_BATCH_WORKERS_MAX         8u
#define SCAR_ENGRAM_BATCH_SLOT_BITS           15u
#define SCAR_ENGRAM_BATCH_SLOT_MASK           ((1ULL << SCAR_ENGRAM_BATCH_SLOT_BITS) - 1ULL)
#define SCAR_ENGRAM_BATCH_MAX_ROW_IDX         ((1ULL << (64u - SCAR_ENGRAM_BATCH_SLOT_BITS)) - 1ULL)
typedef char scar_assert_engram_max_stride_le_16k[
    (SCAR_ENGRAM_MAX_ROW_STRIDE_BYTES <= SCAR_QW4_ENGRAM_IO_PAGE_BYTES) ? 1 : -1];
typedef char scar_assert_engram_batch_lookups_15b[
    (SCAR_QW4_ENGRAM_BATCH_MAX_LOOKUPS <= (1u << SCAR_ENGRAM_BATCH_SLOT_BITS)) ? 1 : -1];
#define SCAR_ENGRAM_LOCK_PAD_BYTES \
    (((sizeof(pthread_mutex_t) & (SCAR_ENGRAM_CACHE_LOCK_ALIGN - 1u)) != 0u) \
         ? (SCAR_ENGRAM_CACHE_LOCK_ALIGN - (sizeof(pthread_mutex_t) & (SCAR_ENGRAM_CACHE_LOCK_ALIGN - 1u))) \
         : SCAR_ENGRAM_CACHE_LOCK_ALIGN)

typedef struct {
    pthread_mutex_t mtx;
    uint8_t         pad[SCAR_ENGRAM_LOCK_PAD_BYTES];
} ScarEngramLockStripe;
typedef char scar_assert_engram_lock_stripe_128b[((sizeof(ScarEngramLockStripe) & 127u) == 0u) ? 1 : -1];

typedef struct {
    uint64_t              set_mask;
    size_t                lock_mask;
    size_t                row_stride;
    uint64_t              file_len;
    uint64_t*             tags;            /* Law-8: 128B-aligned uint64_t* (bits 0..61 = tag, bits 62..63 of way 0 = FIFO hand) */
    uint8_t*              data;            /* 128B-aligned packed row payload arena */
    ScarEngramLockStripe* locks;           /* 128B-aligned & 128B-strided stripes (zero Apple Silicon cross-core false sharing) */
    uint32_t              locks_inited;
    int                   batch_mtx_inited;
    pthread_mutex_t       batch_mtx;       /* Guards fixed O(1) LBA-sorted 16 KiB page-coalesced prefill scratch (trylock) */
    uint64_t*             batch_miss_keys; /* [SCAR_QW4_ENGRAM_BATCH_MAX_LOOKUPS] packed (row_idx << 15) | out_slot */
    uint32_t*             batch_pg_starts; /* [SCAR_QW4_ENGRAM_BATCH_MAX_LOOKUPS + 1] unique 16 KiB page-group boundaries */
    uint8_t*              batch_io_pages;  /* 16 KiB-aligned [8 * 32 KiB] direct F_NOCACHE DMA worker page slots */
} ScarEngramRowCache;

static void scar_engram_row_cache_destroy(ScarEngramRowCache* c) {
    if (c == NULL) return;
    if (c->batch_mtx_inited) {
        (void)pthread_mutex_destroy(&c->batch_mtx);
    }
    free(c->batch_io_pages);
    free(c->batch_pg_starts);
    free(c->batch_miss_keys);
    if (c->locks != NULL) {
        for (uint32_t i = 0u; i < c->locks_inited; ++i) {
            (void)pthread_mutex_destroy(&c->locks[i].mtx);
        }
        free(c->locks);
    }
    free(c->tags);
    free(c->data);
    free(c);
}

static ScarEngramRowCache* scar_engram_row_cache_create(size_t row_stride, size_t budget_bytes, uint64_t file_len) {
    if (row_stride == 0u || row_stride > (size_t)SCAR_ENGRAM_MAX_ROW_STRIDE_BYTES) return NULL;
    size_t per_set_tags = (size_t)SCAR_ENGRAM_CACHE_WAYS * sizeof(uint64_t);
    size_t per_set_data = 0u, per_set_tot = 0u;
    if (scar_checked_mul_sz((size_t)SCAR_ENGRAM_CACHE_WAYS, row_stride, &per_set_data) != 0 ||
        scar_checked_add_sz(per_set_tags, per_set_data, &per_set_tot) != 0) {
        return NULL;
    }
    if (budget_bytes < per_set_tot) return NULL;

    size_t max_sets = budget_bytes / per_set_tot;
    size_t num_sets = 1u;
    while (num_sets <= (max_sets >> 1) && num_sets < ((size_t)1u << 22)) {
        num_sets <<= 1;
    }

    size_t tags_bytes = 0u, data_bytes = 0u;
    if (scar_checked_mul_sz(num_sets, per_set_tags, &tags_bytes) != 0 ||
        scar_checked_mul_sz(num_sets, per_set_data, &data_bytes) != 0) {
        return NULL;
    }

    size_t stripe_blocks = num_sets >> SCAR_ENGRAM_CACHE_SETS_PER_LOCK_SHIFT;
    if (stripe_blocks == 0u) stripe_blocks = 1u;
    const uint32_t n_stripes = (stripe_blocks < (size_t)SCAR_ENGRAM_CACHE_LOCK_STRIPES)
        ? (uint32_t)stripe_blocks
        : SCAR_ENGRAM_CACHE_LOCK_STRIPES;

    ScarEngramRowCache* c = (ScarEngramRowCache*)calloc(1u, sizeof(ScarEngramRowCache));
    if (c == NULL) return NULL;
    void* locks_mem = NULL;
    void* tags_mem  = NULL;
    void* data_mem  = NULL;
    const size_t locks_bytes = (size_t)n_stripes * sizeof(ScarEngramLockStripe);
    if (posix_memalign(&locks_mem, SCAR_ENGRAM_CACHE_LOCK_ALIGN, locks_bytes) == 0) {
        memset(locks_mem, 0, locks_bytes);
        c->locks = (ScarEngramLockStripe*)locks_mem;
    }
    if (posix_memalign(&tags_mem, SCAR_ENGRAM_CACHE_LOCK_ALIGN, tags_bytes) == 0) {
        memset(tags_mem, 0, tags_bytes);
        c->tags = (uint64_t*)tags_mem;
    }
    if (posix_memalign(&data_mem, SCAR_ENGRAM_CACHE_LOCK_ALIGN, data_bytes) == 0) {
        memset(data_mem, 0, data_bytes);
        c->data = (uint8_t*)data_mem;
    }
    if (c->locks == NULL || c->tags == NULL || c->data == NULL) {
        scar_engram_row_cache_destroy(c);
        return NULL;
    }
    c->set_mask   = (uint64_t)(num_sets - 1u);
    c->lock_mask  = (size_t)(n_stripes - 1u);
    c->row_stride = row_stride;
    c->file_len   = file_len;
    for (uint32_t i = 0u; i < n_stripes; ++i) {
        if (pthread_mutex_init(&c->locks[i].mtx, NULL) != 0) {
            scar_engram_row_cache_destroy(c);
            return NULL;
        }
        c->locks_inited++;
    }

    /* Optional fixed O(1) LBA-sorted 16 KiB page-coalesced batch scratch (allocated outside budget_bytes; fail-soft). */
    if (file_len > 0ULL &&
        pthread_mutex_init(&c->batch_mtx, NULL) == 0) {
        c->batch_mtx_inited = 1;
        void* pages_mem = NULL;
        const size_t pages_bytes = (size_t)SCAR_ENGRAM_BATCH_WORKERS_MAX * 2u * (size_t)SCAR_QW4_ENGRAM_IO_PAGE_BYTES;
        c->batch_miss_keys = (uint64_t*)calloc((size_t)SCAR_QW4_ENGRAM_BATCH_MAX_LOOKUPS, sizeof(uint64_t));
        c->batch_pg_starts = (uint32_t*)calloc((size_t)SCAR_QW4_ENGRAM_BATCH_MAX_LOOKUPS + 1u, sizeof(uint32_t));
        if (posix_memalign(&pages_mem, (size_t)SCAR_QW4_ENGRAM_IO_PAGE_BYTES, pages_bytes) == 0) {
            memset(pages_mem, 0, pages_bytes);
            c->batch_io_pages = (uint8_t*)pages_mem;
        }
        if (c->batch_miss_keys == NULL || c->batch_pg_starts == NULL || c->batch_io_pages == NULL) {
            free(c->batch_io_pages);  c->batch_io_pages  = NULL;
            free(c->batch_pg_starts); c->batch_pg_starts = NULL;
            free(c->batch_miss_keys); c->batch_miss_keys = NULL;
        }
    }
    return c;
}

void scar_engram_reader_close(ScarEngramReader* reader) {
    if (reader == NULL) return;
    if (reader->cache_impl != NULL) {
        scar_engram_row_cache_destroy((ScarEngramRowCache*)reader->cache_impl);
        reader->cache_impl = NULL;
    }
    if (reader->fd >= 0) {
        close(reader->fd);
        reader->fd = -1;
    }
    scar_mmap_close(&reader->mm);
    scar_engram_reader_init(reader);
}

int scar_engram_reader_stage_hdr(const char* path, ScarEngramReader* out_reader) {
    if (out_reader != NULL) scar_engram_reader_init(out_reader);
    if (path == NULL || path[0] == '\0' || out_reader == NULL) return -1;

    uint64_t file_len = 0ULL;
    int fd = scar_open_regular_fd(path, 0, &file_len);
    if (fd < 0) return -1;
    if (file_len < sizeof(ScarEngramHeaderV1)) {
        close(fd);
        return -1;
    }
    out_reader->fd       = fd;
    out_reader->file_len = file_len;

    /* Strictly Law-1: read & validate 64B header + 64B-aligned head table on the single opened fd! */
    ScarEngramHeaderV1 hdr;
    uint64_t meta_bytes = 0ULL;
    if (scar_pread_exact_fd(fd, &hdr, sizeof(hdr), 0ULL, file_len) != 0 ||
        scar_engram_validate_hdr(&hdr, file_len, &meta_bytes) != 0 ||
        meta_bytes > (uint64_t)SCAR_ENGRAM_MAX_META_BYTES) {
        scar_engram_reader_close(out_reader);
        return -1;
    }
    uint8_t meta_buf[SCAR_ENGRAM_MAX_META_BYTES];
    if (scar_pread_exact_fd(fd, meta_buf, (size_t)meta_bytes, hdr.meta_offset, file_len) != 0 ||
        scar_engram_parse_meta(&hdr, meta_buf, (size_t)meta_bytes, &out_reader->view) != 0) {
        scar_engram_reader_close(out_reader);
        return -1;
    }
    return 0;
}

int scar_engram_reader_finalize_open(
    ScarEngramReader* reader,
    int verify_crc,
    uint64_t mmap_max_bytes,
    size_t cache_budget_bytes
) {
    if (reader == NULL) return -1;
    /* Reject un-staged, {0}-zeroed (protecting STDIN_FILENO fd == 0!), or already-finalized structs
     * BEFORE touching any descriptor. */
    if (reader->fd < 0 ||
        reader->mm.base_ptr != NULL ||
        reader->mm.fd >= 0 ||
        reader->cache_impl != NULL ||
        reader->use_cache != 0 ||
        reader->view.data_ptr != NULL ||
        reader->file_len < sizeof(ScarEngramHeaderV1)) {
        return -1;
    }
    struct stat st;
    const int is_reg = (fstat(reader->fd, &st) == 0 && S_ISREG(st.st_mode)) ? 1 : 0;
    if (!is_reg || st.st_size <= 0 || (uint64_t)st.st_size != reader->file_len) {
        if (reader->fd > STDERR_FILENO || is_reg) {
            close(reader->fd);
        }
        scar_engram_reader_init(reader);
        return -1;
    }
    const uint64_t file_len = reader->file_len;
    uint64_t meta_bytes = 0ULL;
    if (scar_engram_validate_hdr(&reader->view.hdr, file_len, &meta_bytes) != 0 ||
        meta_bytes > (uint64_t)SCAR_ENGRAM_MAX_META_BYTES) {
        goto fail;
    }

    if (file_len <= mmap_max_bytes && scar_u64_fits_size_t(file_len)) {
        /* Adopt the already-open validated fd directly (zero second open() pathname TOCTOU!). */
        int adopt_fd = reader->fd;
        reader->fd = -1;
        if (scar_mmap_adopt_fd(adopt_fd, file_len, 0, &reader->mm) != 0) goto fail;
#ifdef POSIX_MADV_RANDOM
        (void)posix_madvise(reader->mm.base_ptr, reader->mm.byte_len, POSIX_MADV_RANDOM);
#endif
        if (scar_engram_view_bind((const uint8_t*)reader->mm.base_ptr, reader->mm.byte_len,
                                  verify_crc ? 1 : 0, &reader->view) != 0) {
            goto fail;
        }
        scar_ensure_global_luts();
        return 0;
    }

    {
        const size_t eff_budget = (cache_budget_bytes > 0u)
            ? cache_budget_bytes
            : (size_t)SCAR_ENGRAM_READER_DEFAULT_CACHE_BYTES;
        ScarEngramRowCache* cache = scar_engram_row_cache_create(
            (size_t)reader->view.hdr.row_stride_bytes, eff_budget, file_len);
        if (cache == NULL) goto fail;
        reader->cache_impl = cache;
        reader->use_cache  = 1;

        (void)scar_fd_enable_direct_nocache(reader->fd);

        if (verify_crc != 0) {
            const size_t k_crc_chunk = (size_t)(1u << 20);
            uint8_t* crc_buf = (uint8_t*)malloc(k_crc_chunk);
            if (crc_buf == NULL) goto fail;
            uint32_t running_crc = 0u;
            uint64_t pos = 64ULL;
            while (pos < file_len) {
                uint64_t rem = file_len - pos;
                size_t chunk = (rem > (uint64_t)k_crc_chunk) ? k_crc_chunk : (size_t)rem;
                if (scar_pread_exact_fd(reader->fd, crc_buf, chunk, pos, file_len) != 0) {
                    free(crc_buf);
                    goto fail;
                }
                running_crc = scar_crc32_compute(crc_buf, chunk, running_crc);
                pos += (uint64_t)chunk;
            }
            free(crc_buf);
            if (running_crc != reader->view.hdr.payload_crc32) goto fail;
        }
    }

    scar_ensure_global_luts();
    return 0;

fail:
    scar_engram_reader_close(reader);
    return -1;
}

int scar_engram_reader_open_ex(
    const char* path,
    int verify_crc,
    uint64_t mmap_max_bytes,
    size_t cache_budget_bytes,
    ScarEngramReader* out_reader
) {
    if (scar_engram_reader_stage_hdr(path, out_reader) != 0) return -1;
    return scar_engram_reader_finalize_open(out_reader, verify_crc, mmap_max_bytes, cache_budget_bytes);
}

int scar_engram_reader_open(const char* path, int verify_crc, ScarEngramReader* out_reader) {
    return scar_engram_reader_open_ex(
        path, verify_crc,
        SCAR_ENGRAM_READER_DEFAULT_MMAP_MAX_BYTES,
        (size_t)SCAR_ENGRAM_READER_DEFAULT_CACHE_BYTES,
        out_reader);
}

static inline int scar_engram_row_cache_probe_hit(
    ScarEngramRowCache* c,
    size_t stride,
    uint64_t row_idx,
    uint8_t* out_packed
) {
    const uint64_t tag      = row_idx + 1ULL;
    const size_t   set_idx  = (size_t)(scar_core_splitmix64(tag) & c->set_mask);
    const size_t   lock_idx = (set_idx >> SCAR_ENGRAM_CACHE_SETS_PER_LOCK_SHIFT) & c->lock_mask;
    const size_t   base_way = set_idx * (size_t)SCAR_ENGRAM_CACHE_WAYS;
    int hit = 0;

    pthread_mutex_lock(&c->locks[lock_idx].mtx);
    for (size_t w = 0u; w < (size_t)SCAR_ENGRAM_CACHE_WAYS; ++w) {
        if ((c->tags[base_way + w] & SCAR_ENGRAM_CACHE_TAG_MASK) == tag) {
            memcpy(out_packed, c->data + (base_way + w) * stride, stride);
            hit = 1;
            break;
        }
    }
    pthread_mutex_unlock(&c->locks[lock_idx].mtx);
    return hit;
}

static inline void scar_engram_row_cache_insert(
    ScarEngramRowCache* c,
    size_t stride,
    uint64_t row_idx,
    const uint8_t* packed_row
) {
    const uint64_t tag      = row_idx + 1ULL;
    const size_t   set_idx  = (size_t)(scar_core_splitmix64(tag) & c->set_mask);
    const size_t   lock_idx = (set_idx >> SCAR_ENGRAM_CACHE_SETS_PER_LOCK_SHIFT) & c->lock_mask;
    const size_t   base_way = set_idx * (size_t)SCAR_ENGRAM_CACHE_WAYS;

    pthread_mutex_lock(&c->locks[lock_idx].mtx);
    int dup = 0;
    for (size_t w = 0u; w < (size_t)SCAR_ENGRAM_CACHE_WAYS; ++w) {
        if ((c->tags[base_way + w] & SCAR_ENGRAM_CACHE_TAG_MASK) == tag) {
            dup = 1;
            break;
        }
    }
    if (!dup) {
        const uint64_t slot0  = c->tags[base_way];
        const size_t   vic    = (size_t)((slot0 >> SCAR_ENGRAM_CACHE_HAND_SHIFT) & (uint64_t)(SCAR_ENGRAM_CACHE_WAYS - 1u));
        const uint64_t next_h = ((uint64_t)((vic + 1u) & (size_t)(SCAR_ENGRAM_CACHE_WAYS - 1u))) << SCAR_ENGRAM_CACHE_HAND_SHIFT;
        if (vic == 0u) {
            c->tags[base_way] = next_h | tag;
        } else {
            c->tags[base_way] = (slot0 & SCAR_ENGRAM_CACHE_TAG_MASK) | next_h;
            c->tags[base_way + vic] = tag;
        }
        memcpy(c->data + (base_way + vic) * stride, packed_row, stride);
    }
    pthread_mutex_unlock(&c->locks[lock_idx].mtx);
}

static int scar_engram_reader_decode_cached_buf_f32(
    const ScarEngramReader* reader,
    ScarEngramRowCache* c,
    size_t stride,
    uint64_t row_idx,
    uint64_t file_off,
    uint8_t* local_row,
    float* out_row
) {
    if (!scar_engram_row_cache_probe_hit(c, stride, row_idx, local_row)) {
        if (scar_pread_exact_fd(reader->fd, local_row, stride, file_off, c->file_len) != 0) {
            return -1;
        }
        scar_engram_row_cache_insert(c, stride, row_idx, local_row);
    }
    return scar_engram_decode_packed_row_f32(&reader->view.hdr, local_row, out_row);
}

SCAR_NOINLINE static int scar_engram_reader_decode_cached_wide_f32(
    const ScarEngramReader* reader,
    ScarEngramRowCache* c,
    size_t stride,
    uint64_t row_idx,
    uint64_t file_off,
    float* out_row
) {
    uint8_t wide_row[SCAR_ENGRAM_MAX_ROW_STRIDE_BYTES];
    return scar_engram_reader_decode_cached_buf_f32(reader, c, stride, row_idx, file_off, wide_row, out_row);
}

SCAR_NOINLINE static int scar_engram_row_cache_try_hit_wide_f32(
    const ScarEngramHeaderV1* hdr,
    ScarEngramRowCache* c,
    size_t stride,
    uint64_t row_idx,
    float* out_row,
    int* out_hit
) {
    uint8_t wide_row[SCAR_ENGRAM_MAX_ROW_STRIDE_BYTES];
    if (!scar_engram_row_cache_probe_hit(c, stride, row_idx, wide_row)) {
        *out_hit = 0;
        return 0;
    }
    *out_hit = 1;
    return scar_engram_decode_packed_row_f32(hdr, wide_row, out_row);
}

int scar_engram_reader_decode_row_o1_f32(const ScarEngramReader* reader, uint64_t row_idx, float* out_row) {
    if (reader == NULL || out_row == NULL) return -1;
    if (!reader->use_cache) {
        return scar_engram_decode_row_o1_f32(&reader->view, row_idx, out_row);
    }
    if (reader->fd < 0 || reader->cache_impl == NULL ||
        row_idx >= reader->view.hdr.num_entries || row_idx >= SCAR_ENGRAM_CACHE_TAG_MASK) {
        return -1;
    }
    ScarEngramRowCache* c = (ScarEngramRowCache*)reader->cache_impl;
    const size_t stride = c->row_stride;
    if (stride == 0u || stride > (size_t)SCAR_ENGRAM_MAX_ROW_STRIDE_BYTES ||
        stride != (size_t)reader->view.hdr.row_stride_bytes) {
        return -1;
    }

    uint64_t rel_off = 0ULL, file_off = reader->view.hdr.data_offset;
    if (scar_checked_mul_u64(row_idx, (uint64_t)stride, &rel_off) != 0 ||
        scar_checked_add_u64(&file_off, rel_off) != 0) {
        return -1;
    }
    if (stride <= (size_t)SCAR_ENGRAM_CACHE_FAST_ROW_BYTES) {
        uint8_t fast_row[SCAR_ENGRAM_CACHE_FAST_ROW_BYTES];
        return scar_engram_reader_decode_cached_buf_f32(reader, c, stride, row_idx, file_off, fast_row, out_row);
    }
    return scar_engram_reader_decode_cached_wide_f32(reader, c, stride, row_idx, file_off, out_row);
}

/* In-place Ciura Shellsort over packed (row_idx << 15) | out_slot keys (O(1) stack, < 0.4 ms for 32,768 keys). */
static void scar_engram_sort_u64_inplace(uint64_t* arr, uint32_t n) {
    static const uint32_t k_gaps[12] = {
        19937u, 8861u, 3938u, 1750u, 701u, 301u, 132u, 57u, 23u, 10u, 4u, 1u
    };
    for (uint32_t gi = 0u; gi < 12u; ++gi) {
        const uint32_t gap = k_gaps[gi];
        if (gap >= n) continue;
        for (uint32_t i = gap; i < n; ++i) {
            uint64_t v = arr[i];
            uint32_t j = i;
            while (j >= gap && arr[j - gap] > v) {
                arr[j] = arr[j - gap];
                j -= gap;
            }
            arr[j] = v;
        }
    }
}

typedef struct {
    const ScarEngramReader* er;
    const uint32_t*         tok_hists;
    float*                  out_cat;
    size_t                  e_dim;
    int                     err_flag;
} ScarEngramMmapBatchCtx;

static void scar_engram_mmap_batch_worker(size_t step_idx, size_t total_steps, void* raw_ctx) {
    ScarEngramMmapBatchCtx* ctx = (ScarEngramMmapBatchCtx*)raw_ctx;
    if (step_idx >= total_steps || __atomic_load_n(&ctx->err_flag, __ATOMIC_RELAXED) != 0) return;
    if (scar_qw4_decode_engram_reader_step_f32(
            ctx->er, ctx->tok_hists + step_idx * 3u, ctx->out_cat + step_idx * ctx->e_dim) != 0) {
        __atomic_store_n(&ctx->err_flag, 1, __ATOMIC_RELAXED);
    }
}

typedef struct {
    const ScarEngramReader* er;
    ScarEngramRowCache*     cache;
    float*                  win_out;
    uint32_t                row_dim;
    size_t                  stride;
    uint32_t                n_pg;
    uint32_t                n_workers;
    int                     err_flag;
} ScarEngramPageBatchCtx;

static void scar_engram_page_batch_worker(size_t wi, size_t total_workers, void* raw_ctx) {
    (void)total_workers;
    ScarEngramPageBatchCtx* ctx = (ScarEngramPageBatchCtx*)raw_ctx;
    if (wi >= (size_t)ctx->n_workers ||
        wi >= (size_t)SCAR_ENGRAM_BATCH_WORKERS_MAX ||
        __atomic_load_n(&ctx->err_flag, __ATOMIC_RELAXED) != 0) {
        return;
    }
    const ScarEngramReader* er     = ctx->er;
    ScarEngramRowCache*     c      = ctx->cache;
    const uint64_t          d_off  = er->view.hdr.data_offset;
    const size_t            stride = ctx->stride;
    const uint32_t          rd     = ctx->row_dim;
    const uint64_t          p_mask = ~((uint64_t)SCAR_QW4_ENGRAM_IO_PAGE_BYTES - 1ULL);

    const uint32_t g_beg = (uint32_t)(((uint64_t)wi * (uint64_t)ctx->n_pg) / (uint64_t)ctx->n_workers);
    const uint32_t g_end = (uint32_t)(((uint64_t)(wi + 1u) * (uint64_t)ctx->n_pg) / (uint64_t)ctx->n_workers);
    uint8_t* page_slot   = c->batch_io_pages + wi * (2u * (size_t)SCAR_QW4_ENGRAM_IO_PAGE_BYTES);

    for (uint32_t g = g_beg; g < g_end; ++g) {
        if (__atomic_load_n(&ctx->err_flag, __ATOMIC_RELAXED) != 0) return;
        const uint32_t m_beg = c->batch_pg_starts[g];
        const uint32_t m_end = c->batch_pg_starts[g + 1u];
        if (m_beg >= m_end) continue;

        const uint64_t first_row = c->batch_miss_keys[m_beg] >> SCAR_ENGRAM_BATCH_SLOT_BITS;
        const uint64_t last_row  = c->batch_miss_keys[m_end - 1u] >> SCAR_ENGRAM_BATCH_SLOT_BITS;
        const uint64_t first_off = d_off + first_row * (uint64_t)stride;
        const uint64_t last_off  = d_off + last_row * (uint64_t)stride;
        const uint64_t page_off  = first_off & p_mask;
        if (page_off >= c->file_len || last_off < page_off) {
            __atomic_store_n(&ctx->err_flag, 1, __ATOMIC_RELAXED);
            return;
        }
        const size_t max_rel_end = (size_t)(last_off - page_off) + stride;
        const size_t want_len    = (max_rel_end > (size_t)SCAR_QW4_ENGRAM_IO_PAGE_BYTES)
            ? (2u * (size_t)SCAR_QW4_ENGRAM_IO_PAGE_BYTES)
            : (size_t)SCAR_QW4_ENGRAM_IO_PAGE_BYTES;
        const uint64_t avail_u64 = c->file_len - page_off;
        const size_t   read_len  = (avail_u64 < (uint64_t)want_len) ? (size_t)avail_u64 : want_len;
        if (max_rel_end > read_len ||
            scar_pread_exact_fd(er->fd, page_slot, read_len, page_off, c->file_len) != 0) {
            __atomic_store_n(&ctx->err_flag, 1, __ATOMIC_RELAXED);
            return;
        }

        uint64_t     prev_r_idx = UINT64_MAX;
        const float* prev_dst   = NULL;
        for (uint32_t m = m_beg; m < m_end; ++m) {
            const uint64_t key    = c->batch_miss_keys[m];
            const uint64_t r_idx  = key >> SCAR_ENGRAM_BATCH_SLOT_BITS;
            const uint32_t sl_idx = (uint32_t)(key & SCAR_ENGRAM_BATCH_SLOT_MASK);
            float*         dst    = ctx->win_out + (size_t)sl_idx * (size_t)rd;
            if (prev_dst != NULL && r_idx == prev_r_idx) {
                memcpy(dst, prev_dst, (size_t)rd * sizeof(float));
                continue;
            }
            const uint64_t f_off = d_off + r_idx * (uint64_t)stride;
            const size_t   rel   = (size_t)(f_off - page_off);
            if (f_off < page_off || rel + stride > read_len) {
                __atomic_store_n(&ctx->err_flag, 1, __ATOMIC_RELAXED);
                return;
            }
            const uint8_t* raw_row = page_slot + rel;
            scar_engram_row_cache_insert(c, stride, r_idx, raw_row);
            if (scar_engram_decode_packed_row_f32(&er->view.hdr, raw_row, dst) != 0) {
                __atomic_store_n(&ctx->err_flag, 1, __ATOMIC_RELAXED);
                return;
            }
            prev_r_idx = r_idx;
            prev_dst   = dst;
        }
    }
}

int scar_qw4_decode_engram_reader_batch_f32(
    const ScarEngramReader* er,
    const uint32_t* tok_hists_3xS,
    uint32_t num_steps,
    float* out_cat_SxED
) {
    if (er == NULL) return -1;
    if (num_steps == 0u) return 0;
    if (tok_hists_3xS == NULL || out_cat_SxED == NULL) return -1;

    const ScarEngramView* ev = &er->view;
    const uint32_t nh = ev->hdr.num_heads;
    const uint32_t rd = ev->hdr.row_dim;
    if (nh == 0u || nh > SCAR_ENGRAM_MAX_HEADS || !scar_engram_row_dim_valid(rd)) return -1;
    size_t tot_floats = 0u, in_bytes = 0u, out_bytes = 0u;
    if (scar_checked_mul3_sz((size_t)num_steps, (size_t)nh, (size_t)rd, &tot_floats) != 0 ||
        scar_checked_mul_sz((size_t)num_steps, 3u * sizeof(uint32_t), &in_bytes) != 0 ||
        scar_checked_mul_sz(tot_floats, sizeof(float), &out_bytes) != 0 ||
        scar_byte_ranges_overlap(tok_hists_3xS, in_bytes, out_cat_SxED, out_bytes)) {
        return -1;
    }
    const size_t e_dim = (size_t)nh * (size_t)rd;

    /* Fast path A: zero-lock mmap reader */
    if (!er->use_cache) {
        if (ev->data_ptr == NULL) return -1;
        if (num_steps >= 16u) {
            ScarEngramMmapBatchCtx mctx = { er, tok_hists_3xS, out_cat_SxED, e_dim, 0 };
            scar_parallel_chunks_run((size_t)num_steps, 16u, scar_engram_mmap_batch_worker, &mctx);
            return (__atomic_load_n(&mctx.err_flag, __ATOMIC_RELAXED) == 0) ? 0 : -1;
        }
        for (uint32_t b = 0u; b < num_steps; ++b) {
            if (scar_qw4_decode_engram_reader_step_f32(
                    er, tok_hists_3xS + (size_t)b * 3u, out_cat_SxED + (size_t)b * e_dim) != 0) {
                return -1;
            }
        }
        return 0;
    }

    /* Fast path B: F_NOCACHE 4-way row cache with LBA-sorted 16 KiB page-coalesced batch I/O */
    if (er->fd < 0 || er->cache_impl == NULL) return -1;
    ScarEngramRowCache* c = (ScarEngramRowCache*)er->cache_impl;
    const size_t stride = c->row_stride;
    if (stride == 0u || stride > (size_t)SCAR_ENGRAM_MAX_ROW_STRIDE_BYTES ||
        stride != (size_t)ev->hdr.row_stride_bytes) {
        return -1;
    }

    if (num_steps < 2u || !c->batch_mtx_inited ||
        c->batch_miss_keys == NULL || c->batch_pg_starts == NULL || c->batch_io_pages == NULL ||
        ev->hdr.num_entries > SCAR_ENGRAM_BATCH_MAX_ROW_IDX ||
        pthread_mutex_trylock(&c->batch_mtx) != 0) {
        for (uint32_t b = 0u; b < num_steps; ++b) {
            if (scar_qw4_decode_engram_reader_step_f32(
                    er, tok_hists_3xS + (size_t)b * 3u, out_cat_SxED + (size_t)b * e_dim) != 0) {
                return -1;
            }
        }
        return 0;
    }

    int rc = 0;
    const uint32_t win_max_steps = (uint32_t)SCAR_QW4_ENGRAM_BATCH_MAX_LOOKUPS / nh;
    const uint64_t data_off      = ev->hdr.data_offset;
    const uint64_t p_mask        = ~((uint64_t)SCAR_QW4_ENGRAM_IO_PAGE_BYTES - 1ULL);

    for (uint64_t step0 = 0ULL; step0 < (uint64_t)num_steps; step0 += (uint64_t)win_max_steps) {
        const uint32_t rem_steps = (uint32_t)((uint64_t)num_steps - step0);
        const uint32_t win_steps = (rem_steps > win_max_steps) ? win_max_steps : rem_steps;
        float* win_out = out_cat_SxED + (size_t)step0 * e_dim;
        uint32_t n_miss = 0u;

        for (uint32_t s = 0u; s < win_steps; ++s) {
            uint64_t rows[SCAR_ENGRAM_MAX_HEADS];
            if (scar_engram_resolve_step_rows_u64(ev, tok_hists_3xS + ((size_t)step0 + (size_t)s) * 3u, rows) != 0) {
                rc = -1;
                goto unlock_done;
            }
            for (uint32_t h = 0u; h < nh; ++h) {
                const uint64_t row_idx  = rows[h];
                const uint32_t slot_idx = s * nh + h;
                float*         dst      = win_out + (size_t)slot_idx * (size_t)rd;
                uint64_t       rel_off  = 0ULL;
                uint64_t       file_off = data_off;
                if (row_idx >= ev->hdr.num_entries ||
                    row_idx >= SCAR_ENGRAM_CACHE_TAG_MASK ||
                    row_idx > SCAR_ENGRAM_BATCH_MAX_ROW_IDX ||
                    scar_checked_mul_u64(row_idx, (uint64_t)stride, &rel_off) != 0 ||
                    scar_checked_add_u64(&file_off, rel_off) != 0 ||
                    !scar_range_in_bounds_u64(file_off, (uint64_t)stride, c->file_len)) {
                    rc = -1;
                    goto unlock_done;
                }
                int hit = 0;
                if (stride <= (size_t)SCAR_ENGRAM_CACHE_FAST_ROW_BYTES) {
                    uint8_t fast_row[SCAR_ENGRAM_CACHE_FAST_ROW_BYTES];
                    if (scar_engram_row_cache_probe_hit(c, stride, row_idx, fast_row)) {
                        hit = 1;
                        if (scar_engram_decode_packed_row_f32(&ev->hdr, fast_row, dst) != 0) {
                            rc = -1;
                            goto unlock_done;
                        }
                    }
                } else {
                    if (scar_engram_row_cache_try_hit_wide_f32(&ev->hdr, c, stride, row_idx, dst, &hit) != 0) {
                        rc = -1;
                        goto unlock_done;
                    }
                }
                if (!hit) {
                    c->batch_miss_keys[n_miss++] = (row_idx << SCAR_ENGRAM_BATCH_SLOT_BITS) | (uint64_t)slot_idx;
                }
            }
        }

        if (n_miss == 0u) continue;
        if (n_miss > 1u) {
            scar_engram_sort_u64_inplace(c->batch_miss_keys, n_miss);
        }

        uint32_t n_pg = 0u;
        c->batch_pg_starts[0] = 0u;
        uint64_t cur_pg = (data_off + (c->batch_miss_keys[0] >> SCAR_ENGRAM_BATCH_SLOT_BITS) * (uint64_t)stride) & p_mask;
        for (uint32_t m = 1u; m < n_miss; ++m) {
            const uint64_t r_idx = c->batch_miss_keys[m] >> SCAR_ENGRAM_BATCH_SLOT_BITS;
            const uint64_t pg    = (data_off + r_idx * (uint64_t)stride) & p_mask;
            if (pg != cur_pg) {
                n_pg++;
                c->batch_pg_starts[n_pg] = m;
                cur_pg = pg;
            }
        }
        n_pg++;
        c->batch_pg_starts[n_pg] = n_miss;

        const uint32_t n_workers = (n_pg < SCAR_ENGRAM_BATCH_WORKERS_MAX)
            ? n_pg : SCAR_ENGRAM_BATCH_WORKERS_MAX;
        ScarEngramPageBatchCtx pctx = { er, c, win_out, rd, stride, n_pg, n_workers, 0 };
        if (n_workers > 1u) {
            scar_parallel_chunks_run((size_t)n_workers, 2u, scar_engram_page_batch_worker, &pctx);
        } else {
            scar_engram_page_batch_worker(0u, 1u, &pctx);
        }
        if (__atomic_load_n(&pctx.err_flag, __ATOMIC_RELAXED) != 0) {
            rc = -1;
            goto unlock_done;
        }
    }

unlock_done:
    pthread_mutex_unlock(&c->batch_mtx);
    return rc;
}

static int scar_engram_build_hdr_and_meta(
    uint32_t row_dim,
    int use_multishell,
    uint32_t num_heads,
    uint32_t ngram_size,
    uint64_t num_entries,
    const int64_t multipliers[3],
    const int64_t* head_offsets,
    const int64_t* head_vocab_sizes,
    ScarEngramHeaderV1* out_hdr,
    uint8_t* out_meta_buf,
    size_t meta_buf_cap,
    uint64_t* out_meta_aligned,
    uint64_t* out_data_bytes_opt,
    uint64_t* out_total_bytes_opt
) {
    if (out_hdr == NULL || out_meta_buf == NULL || out_meta_aligned == NULL) return -1;
    if (!scar_engram_geom_valid(row_dim, num_heads, ngram_size, num_entries)) return -1;
    if (multipliers == NULL || head_offsets == NULL || head_vocab_sizes == NULL) return -1;
    for (uint32_t h = 0u; h < num_heads; ++h) {
        if (!scar_engram_head_span_valid(head_offsets[h], head_vocab_sizes[h], num_entries)) return -1;
    }

    uint32_t stride = scar_engram_row_stride_bytes(row_dim, use_multishell);
    uint64_t meta_bytes = scar_engram_meta_bytes(num_heads);
    uint64_t meta_al = 0ULL, data_bytes = 0ULL, data_al = 0ULL;
    if (scar_checked_align_pow2_u64(meta_bytes, 64ULL, &meta_al) != 0) return -1;
    if (!scar_u64_fits_size_t(meta_al) || meta_buf_cap < (size_t)meta_al) return -1;
    if (scar_checked_mul_u64(num_entries, (uint64_t)stride, &data_bytes) != 0) return -1;
    if (scar_checked_align_pow2_u64(data_bytes, 64ULL, &data_al) != 0) return -1;

    uint64_t data_off = 64ULL;
    if (scar_checked_add_u64(&data_off, meta_al) != 0) return -1;
    uint64_t total_u64 = data_off;
    if (scar_checked_add_u64(&total_u64, data_al) != 0) return -1;

    memset(out_hdr, 0, sizeof(*out_hdr));
    memcpy(out_hdr->magic, SCAR_ENGRAM_MAGIC, 8u);
    out_hdr->version          = SCAR_ENGRAM_VERSION;
    out_hdr->flags            = use_multishell ? SCAR_ENGRAM_FLAG_MULTISHELL : 0u;
    out_hdr->row_dim          = row_dim;
    out_hdr->row_stride_bytes = stride;
    out_hdr->num_heads        = num_heads;
    out_hdr->ngram_size       = ngram_size;
    out_hdr->num_entries      = num_entries;
    out_hdr->meta_offset      = 64ULL;
    out_hdr->data_offset      = data_off;

    memset(out_meta_buf, 0, (size_t)meta_al);
    for (uint32_t k = 0u; k < 3u; ++k) {
        uint64_t u = 0ULL;
        memcpy(&u, &multipliers[k], sizeof(u));
        scar_st_le64(out_meta_buf + (size_t)k * 8u, u);
    }
    uint8_t* off_p = out_meta_buf + 24u;
    uint8_t* voc_p = off_p + (size_t)num_heads * 8u;
    for (uint32_t h = 0u; h < num_heads; ++h) {
        uint64_t uo = 0ULL, uv = 0ULL;
        memcpy(&uo, &head_offsets[h], sizeof(uo));
        memcpy(&uv, &head_vocab_sizes[h], sizeof(uv));
        scar_st_le64(off_p + (size_t)h * 8u, uo);
        scar_st_le64(voc_p + (size_t)h * 8u, uv);
    }

    *out_meta_aligned = meta_al;
    if (out_data_bytes_opt  != NULL) *out_data_bytes_opt  = data_bytes;
    if (out_total_bytes_opt != NULL) *out_total_bytes_opt = total_u64;
    return 0;
}

size_t scar_engram_pack_to_buf(
    uint32_t row_dim,
    int use_multishell,
    uint32_t num_heads,
    uint32_t ngram_size,
    uint64_t num_entries,
    const int64_t multipliers[3],
    const int64_t* head_offsets,
    const int64_t* head_vocab_sizes,
    const uint8_t* packed_rows,
    uint8_t* dst,
    size_t dst_cap
) {
    ScarEngramHeaderV1 hdr;
    uint8_t meta_buf[(size_t)SCAR_ALIGN64_U64(SCAR_ENGRAM_MAX_META_BYTES)];
    uint64_t meta_aligned = 0ULL, data_bytes = 0ULL, total_u64 = 0ULL;
    if (scar_engram_build_hdr_and_meta(
            row_dim, use_multishell, num_heads, ngram_size, num_entries,
            multipliers, head_offsets, head_vocab_sizes,
            &hdr, meta_buf, sizeof(meta_buf), &meta_aligned, &data_bytes, &total_u64) != 0 ||
        !scar_u64_fits_size_t(total_u64)) {
        return 0u;
    }

    size_t total = (size_t)total_u64;
    if (dst == NULL) return total;
    if (packed_rows == NULL || dst_cap < total) return 0u;

    memset(dst, 0, total);
    memcpy(dst + (size_t)hdr.meta_offset, meta_buf, (size_t)meta_aligned);
    memcpy(dst + (size_t)hdr.data_offset, packed_rows, (size_t)data_bytes);

    scar_seal_header64_crc32(dst, total, &hdr, &hdr.payload_crc32, &hdr.hdr_crc32);
    ScarEngramView chk;
    if (scar_engram_view_bind(dst, total, 1, &chk) != 0) return 0u;
    return total;
}

int scar_engram_writer_begin(
    ScarEngramStreamWriter* w,
    const char* dst_path,
    uint32_t row_dim,
    int use_multishell,
    uint32_t num_heads,
    uint32_t ngram_size,
    uint64_t num_entries,
    const int64_t multipliers[3],
    const int64_t* head_offsets,
    const int64_t* head_vocab_sizes
) {
    if (w == NULL || dst_path == NULL || dst_path[0] == '\0') return -1;
    memset(w, 0, sizeof(*w));
    w->fd = -1;

    uint8_t meta_buf[(size_t)SCAR_ALIGN64_U64(SCAR_ENGRAM_MAX_META_BYTES)];
    uint64_t meta_al = 0ULL;
    if (scar_engram_build_hdr_and_meta(
            row_dim, use_multishell, num_heads, ngram_size, num_entries,
            multipliers, head_offsets, head_vocab_sizes,
            &w->hdr, meta_buf, sizeof(meta_buf), &meta_al, NULL, NULL) != 0) {
        memset(w, 0, sizeof(*w));
        w->fd = -1;
        return -1;
    }
    if (scar_dst_path_reject_nonreg(dst_path) != 0) {
        memset(w, 0, sizeof(*w));
        w->fd = -1;
        return -1;
    }

    size_t dlen = strlen(dst_path);
    if (dlen >= sizeof(w->dst_path)) {
        memset(w, 0, sizeof(*w));
        w->fd = -1;
        return -1;
    }
    memcpy(w->dst_path, dst_path, dlen + 1u);

    int fd = scar_open_unique_tmp_fd(dst_path, w->tmp_path, sizeof(w->tmp_path));
    if (fd < 0) {
        memset(w, 0, sizeof(*w));
        w->fd = -1;
        return -1;
    }
    w->fd = fd;

    if (scar_fd_write_zeros_crc32(w->fd, 64ULL, NULL) != 0 ||
        scar_write_all_fd(w->fd, meta_buf, (size_t)meta_al) != 0) {
        scar_engram_writer_abort(w);
        return -1;
    }
    w->running_payload_crc = scar_crc32_compute(meta_buf, (size_t)meta_al, 0u);
    w->rows_written        = 0ULL;
    w->cur_offset          = w->hdr.data_offset;
    return 0;
}

typedef struct {
    const float* rows_f32;
    uint32_t     row_dim;
    uint32_t     stride;
    int          use_ms;
    uint8_t*     out_packed;
} ScarEngramEncChunkCtx;

static void scar_engram_enc_chunk_worker(size_t chunk_idx, size_t total_chunks, void* user_ctx) {
    (void)total_chunks;
    ScarEngramEncChunkCtx* ctx = (ScarEngramEncChunkCtx*)user_ctx;
    (void)scar_engram_encode_row_f32(
        ctx->rows_f32 + chunk_idx * (size_t)ctx->row_dim,
        ctx->row_dim,
        ctx->use_ms,
        ctx->out_packed + chunk_idx * (size_t)ctx->stride
    );
}

int scar_engram_writer_append_rows_f32(
    ScarEngramStreamWriter* w,
    const float* rows_f32,
    uint64_t num_rows
) {
    if (w == NULL || w->fd < 0) return -1;
    if (num_rows == 0ULL) return 0;
    if (rows_f32 == NULL) return -1;
    if (num_rows > w->hdr.num_entries - w->rows_written) return -1;

    uint32_t stride = w->hdr.row_stride_bytes;
    uint32_t dim    = w->hdr.row_dim;
    int      use_ms = ((w->hdr.flags & SCAR_ENGRAM_FLAG_MULTISHELL) != 0u) ? 1 : 0;
    const uint64_t kBatch = 1024ULL;
    size_t batch_bytes = 0u;
    if (scar_checked_mul_sz((size_t)kBatch, (size_t)stride, &batch_bytes) != 0) return -1;
    uint8_t* pk = (uint8_t*)malloc(batch_bytes);
    if (pk == NULL) {
        scar_engram_writer_abort(w);
        return -1;
    }

    uint64_t done = 0ULL;
    while (done < num_rows) {
        uint64_t cur = num_rows - done;
        if (cur > kBatch) cur = kBatch;
        ScarEngramEncChunkCtx ctx;
        ctx.rows_f32   = rows_f32 + (size_t)(done * (uint64_t)dim);
        ctx.row_dim    = dim;
        ctx.stride     = stride;
        ctx.use_ms     = use_ms;
        ctx.out_packed = pk;
        scar_parallel_chunks_run((size_t)cur, 64u, scar_engram_enc_chunk_worker, &ctx);

        size_t wbytes = (size_t)cur * (size_t)stride;
        if (scar_write_all_fd(w->fd, pk, wbytes) != 0) {
            free(pk);
            scar_engram_writer_abort(w);
            return -1;
        }
        w->running_payload_crc = scar_crc32_compute(pk, wbytes, w->running_payload_crc);
        w->cur_offset   += (uint64_t)wbytes;
        w->rows_written += cur;
        done            += cur;
    }
    free(pk);
    return 0;
}

int scar_engram_writer_commit(ScarEngramStreamWriter* w) {
    if (w == NULL || w->fd < 0) return -1;
    if (w->rows_written != w->hdr.num_entries) {
        scar_engram_writer_abort(w);
        return -1;
    }
    uint64_t aligned_eof = 0ULL;
    if (scar_checked_align_pow2_u64(w->cur_offset, 64ULL, &aligned_eof) != 0) {
        scar_engram_writer_abort(w);
        return -1;
    }
    uint64_t tail_pad = aligned_eof - w->cur_offset;
    if (tail_pad > 0ULL && scar_fd_write_zeros_crc32(w->fd, tail_pad, &w->running_payload_crc) != 0) {
        scar_engram_writer_abort(w);
        return -1;
    }
    w->cur_offset        = aligned_eof;
    w->hdr.payload_crc32 = w->running_payload_crc;
    w->hdr.hdr_crc32     = scar_crc32_compute(&w->hdr, offsetof(ScarEngramHeaderV1, hdr_crc32), 0u);

    if (lseek(w->fd, (off_t)0, SEEK_SET) != (off_t)0 ||
        scar_write_all_fd(w->fd, &w->hdr, sizeof(w->hdr)) != 0 ||
        fsync(w->fd) != 0) {
        scar_engram_writer_abort(w);
        return -1;
    }
    if (close(w->fd) != 0) {
        w->fd = -1;
        scar_engram_writer_abort(w);
        return -1;
    }
    w->fd = -1;
    if (rename(w->tmp_path, w->dst_path) != 0) {
        scar_engram_writer_abort(w);
        return -1;
    }
    memset(w, 0, sizeof(*w));
    w->fd = -1;
    return 0;
}

void scar_engram_writer_abort(ScarEngramStreamWriter* w) {
    if (w == NULL) return;
    if (w->fd >= 0) {
        (void)close(w->fd);
        w->fd = -1;
    }
    if (w->tmp_path[0] != '\0') {
        (void)unlink(w->tmp_path);
    }
    memset(w, 0, sizeof(*w));
    w->fd = -1;
}

/* ============================================================================
 * 3. SCARBPE1 — 64B-Aligned Binary uint32_t External BPE Container
 * ============================================================================ */

size_t scar_bpe_pack_to_buf(
    uint32_t vocab_size,
    uint32_t num_merges,
    uint32_t bos_id,
    uint32_t eos_id,
    const uint32_t* offsets,
    const uint8_t* strings,
    uint32_t strings_len,
    const ScarBpeMergeEntry* merges,
    uint8_t* dst,
    size_t dst_cap
) {
    if (vocab_size == 0u || vocab_size > SCAR_BPE_MAX_VOCAB) return 0u;
    if (num_merges > SCAR_BPE_MAX_MERGES) return 0u;
    if (bos_id >= vocab_size && bos_id != SCAR_QW4_VACUUM_TOKEN_SENTINEL) return 0u;
    if (eos_id >= vocab_size && eos_id != SCAR_QW4_VACUUM_TOKEN_SENTINEL) return 0u;
    if (strings_len == 0u) return 0u;

    uint64_t off_bytes = ((uint64_t)vocab_size + 1ULL) * 4ULL;
    uint64_t mrg_bytes = (uint64_t)num_merges * (uint64_t)sizeof(ScarBpeMergeEntry);
    uint64_t off_al = 0ULL, str_al = 0ULL, mrg_al = 0ULL;
    if (scar_checked_align_pow2_u64(off_bytes, 64ULL, &off_al) != 0) return 0u;
    if (scar_checked_align_pow2_u64((uint64_t)strings_len, 64ULL, &str_al) != 0) return 0u;
    if (scar_checked_align_pow2_u64(mrg_bytes, 64ULL, &mrg_al) != 0) return 0u;

    uint64_t offsets_off = 64ULL;
    uint64_t strings_off = offsets_off;
    uint64_t merges_off  = 0ULL;
    uint64_t total_u64   = 0ULL;
    if (scar_checked_add_u64(&strings_off, off_al) != 0) return 0u;
    total_u64 = strings_off;
    if (scar_checked_add_u64(&total_u64, str_al) != 0) return 0u;
    if (num_merges > 0u) {
        merges_off = total_u64;
        if (scar_checked_add_u64(&total_u64, mrg_al) != 0) return 0u;
    }
    if (total_u64 > (uint64_t)UINT32_MAX || !scar_u64_fits_size_t(total_u64)) return 0u;

    size_t total = (size_t)total_u64;
    if (dst == NULL) return total;
    if (offsets == NULL || strings == NULL || (num_merges > 0u && merges == NULL) || dst_cap < total) {
        return 0u;
    }

    memset(dst, 0, total);
    ScarBpeHeaderV1 hdr;
    memset(&hdr, 0, sizeof(hdr));
    memcpy(hdr.magic, SCAR_BPE_MAGIC, 8u);
    hdr.version        = SCAR_BPE_VERSION;
    hdr.flags          = 0u;
    hdr.vocab_size     = vocab_size;
    hdr.num_merges     = num_merges;
    hdr.bos_id         = bos_id;
    hdr.eos_id         = eos_id;
    hdr.offsets_offset = (uint32_t)offsets_off;
    hdr.strings_offset = (uint32_t)strings_off;
    hdr.strings_len    = strings_len;
    hdr.merges_offset  = (uint32_t)merges_off;

    memcpy(dst + (size_t)offsets_off, offsets, (size_t)off_bytes);
    memcpy(dst + (size_t)strings_off, strings, (size_t)strings_len);
    if (num_merges > 0u) {
        memcpy(dst + (size_t)merges_off, merges, (size_t)mrg_bytes);
    }

    scar_seal_header64_crc32(dst, total, &hdr, &hdr.payload_crc32, &hdr.hdr_crc32);
    ScarBpeView chk;
    if (scar_bpe_view_bind(dst, total, 1, &chk) != 0) return 0u;
    return total;
}

int scar_bpe_view_bind(const uint8_t* base, size_t byte_len, int verify_crc, ScarBpeView* out_view) {
    if (base == NULL || out_view == NULL || byte_len < sizeof(ScarBpeHeaderV1)) {
        return -1;
    }
    memset(out_view, 0, sizeof(*out_view));

    ScarBpeHeaderV1 hdr;
    memcpy(&hdr, base, sizeof(hdr));
    if (memcmp(hdr.magic, SCAR_BPE_MAGIC, 8u) != 0) return -1;
    if (hdr.version != SCAR_BPE_VERSION) return -1;
    if (hdr.flags != 0u || hdr.reserved[0] != 0u || hdr.reserved[1] != 0u) return -1;

    uint32_t calc_hdr_crc = scar_crc32_compute(&hdr, offsetof(ScarBpeHeaderV1, hdr_crc32), 0u);
    if (calc_hdr_crc != hdr.hdr_crc32) return -1;
    if (verify_crc != 0) {
        uint32_t calc_pay_crc = scar_crc32_compute(base + 64u, byte_len - 64u, 0u);
        if (calc_pay_crc != hdr.payload_crc32) return -1;
    }

    if (hdr.vocab_size == 0u || hdr.vocab_size > SCAR_BPE_MAX_VOCAB) return -1;
    if (hdr.num_merges > SCAR_BPE_MAX_MERGES) return -1;
    if (hdr.bos_id >= hdr.vocab_size && hdr.bos_id != SCAR_QW4_VACUUM_TOKEN_SENTINEL) return -1;
    if (hdr.eos_id >= hdr.vocab_size && hdr.eos_id != SCAR_QW4_VACUUM_TOKEN_SENTINEL) return -1;
    if (hdr.strings_len == 0u) return -1;

    if ((hdr.offsets_offset & 63u) != 0u || hdr.offsets_offset < 64u) return -1;
    if ((hdr.strings_offset & 63u) != 0u || hdr.strings_offset < 64u) return -1;
    if (hdr.num_merges == 0u) {
        if (hdr.merges_offset != 0u) return -1;
    } else {
        if ((hdr.merges_offset & 63u) != 0u || hdr.merges_offset < 64u) return -1;
    }

    uint64_t file_len  = (uint64_t)byte_len;
    uint64_t off_bytes = ((uint64_t)hdr.vocab_size + 1ULL) * 4ULL;
    uint64_t str_bytes = (uint64_t)hdr.strings_len;
    uint64_t mrg_bytes = (uint64_t)hdr.num_merges * (uint64_t)sizeof(ScarBpeMergeEntry);

    if (!scar_range_in_bounds_u64((uint64_t)hdr.offsets_offset, off_bytes, file_len)) return -1;
    if (!scar_range_in_bounds_u64((uint64_t)hdr.strings_offset, str_bytes, file_len)) return -1;
    if (hdr.num_merges > 0u && !scar_range_in_bounds_u64((uint64_t)hdr.merges_offset, mrg_bytes, file_len)) {
        return -1;
    }

    ScarSpan64 spans[4];
    size_t n_sp = 0u;
    spans[n_sp++] = (ScarSpan64){0ULL, 64ULL};
    spans[n_sp++] = (ScarSpan64){(uint64_t)hdr.offsets_offset, (uint64_t)hdr.offsets_offset + off_bytes};
    spans[n_sp++] = (ScarSpan64){(uint64_t)hdr.strings_offset, (uint64_t)hdr.strings_offset + str_bytes};
    if (hdr.num_merges > 0u) {
        spans[n_sp++] = (ScarSpan64){(uint64_t)hdr.merges_offset, (uint64_t)hdr.merges_offset + mrg_bytes};
    }
    if (!scar_spans64_verify_disjoint(spans, n_sp)) return -1;

    const uint8_t* off_ptr = base + (size_t)hdr.offsets_offset;
    uint32_t prev = scar_ld_u32(off_ptr);
    if (prev != 0u) return -1;
    for (uint32_t t = 0u; t < hdr.vocab_size; ++t) {
        uint32_t cur = scar_ld_u32(off_ptr + ((size_t)t + 1u) * 4u);
        if (cur < prev) return -1; /* cur == prev allowed for unassigned vocab tail holes (e.g. Qwen4 248044..248319) */
        if ((cur - prev) > SCAR_BPE_MAX_TOK_LEN) return -1;
        prev = cur;
    }
    if (prev != hdr.strings_len) return -1;

    const uint8_t* str_ptr = base + (size_t)hdr.strings_offset;
    const uint8_t* mrg_ptr = (hdr.num_merges > 0u) ? (base + (size_t)hdr.merges_offset) : NULL;
    if (hdr.num_merges > 0u) {
        uint64_t* pair_keys = (uint64_t*)malloc((size_t)hdr.num_merges * sizeof(uint64_t));
        if (pair_keys == NULL) return -1;
        int ok = 1;
        for (uint32_t m = 0u; m < hdr.num_merges; ++m) {
            ScarBpeMergeEntry me;
            memcpy(&me, mrg_ptr + (size_t)m * sizeof(ScarBpeMergeEntry), sizeof(me));
            if (me.left_id >= hdr.vocab_size || me.right_id >= hdr.vocab_size || me.merged_id >= hdr.vocab_size) {
                ok = 0;
                break;
            }
            if (me.merged_id == me.left_id || me.merged_id == me.right_id) {
                ok = 0;
                break;
            }
            uint32_t ls = scar_ld_u32(off_ptr + (size_t)me.left_id * 4u);
            uint32_t le = scar_ld_u32(off_ptr + ((size_t)me.left_id + 1u) * 4u);
            uint32_t rs = scar_ld_u32(off_ptr + (size_t)me.right_id * 4u);
            uint32_t re = scar_ld_u32(off_ptr + ((size_t)me.right_id + 1u) * 4u);
            uint32_t ms = scar_ld_u32(off_ptr + (size_t)me.merged_id * 4u);
            uint32_t me_end = scar_ld_u32(off_ptr + ((size_t)me.merged_id + 1u) * 4u);
            uint32_t llen = le - ls, rlen = re - rs, mlen = me_end - ms;
            if (llen == 0u || rlen == 0u || mlen != llen + rlen ||
                memcmp(str_ptr + ms, str_ptr + ls, (size_t)llen) != 0 ||
                memcmp(str_ptr + ms + llen, str_ptr + rs, (size_t)rlen) != 0) {
                ok = 0;
                break;
            }
            pair_keys[m] = ((uint64_t)me.left_id << 32) | (uint64_t)me.right_id;
        }
        if (ok && hdr.num_merges > 1u) {
            qsort(pair_keys, (size_t)hdr.num_merges, sizeof(uint64_t), scar_qw4_cmp_u64_asc);
            for (uint32_t m = 1u; m < hdr.num_merges; ++m) {
                if (pair_keys[m] == pair_keys[m - 1u]) {
                    ok = 0;
                    break;
                }
            }
        }
        free(pair_keys);
        if (!ok) return -1;
    }

    out_view->base_ptr    = base;
    out_view->byte_len    = byte_len;
    out_view->hdr         = hdr;
    out_view->offsets_ptr = off_ptr;
    out_view->strings_ptr = str_ptr;
    out_view->merges_ptr  = mrg_ptr;
    return 0;
}

int scar_bpe_token_bytes(const ScarBpeView* view, uint32_t token_id, const uint8_t** out_ptr, uint32_t* out_len) {
    if (view == NULL || view->offsets_ptr == NULL || view->strings_ptr == NULL) return -1;
    if (token_id >= view->hdr.vocab_size) return -1;
    uint32_t s = scar_ld_u32(view->offsets_ptr + (size_t)token_id * 4u);
    uint32_t e = scar_ld_u32(view->offsets_ptr + ((size_t)token_id + 1u) * 4u);
    if (e < s || e > view->hdr.strings_len) return -1;
    if (out_ptr != NULL) *out_ptr = view->strings_ptr + (size_t)s;
    if (out_len != NULL) *out_len = e - s;
    return 0;
}

size_t scar_bpe_decode_tokens(
    const ScarBpeView* view,
    const uint32_t* token_ids,
    size_t num_tokens,
    uint8_t* out_buf,
    size_t out_cap
) {
    if (view == NULL || view->offsets_ptr == NULL || view->strings_ptr == NULL) return 0u;
    if (num_tokens == 0u) return 0u;
    if (token_ids == NULL) return 0u;

    size_t total = 0u;
    for (size_t i = 0u; i < num_tokens; ++i) {
        const uint8_t* tp = NULL;
        uint32_t tlen = 0u;
        if (scar_bpe_token_bytes(view, token_ids[i], &tp, &tlen) != 0) return 0u;
        size_t next_tot = 0u;
        if (scar_checked_add_sz(total, (size_t)tlen, &next_tot) != 0) return 0u;
        if (out_buf != NULL) {
            if (next_tot > out_cap) return 0u;
            memcpy(out_buf + total, tp, (size_t)tlen);
        }
        total = next_tot;
    }
    return total;
}

/* Wave U1: 61-bit packed merge hash slot: (rank_plus1 << 40) | (left_id << 20) | right_id (0ULL = empty).
 * Halves merge table footprint (8 MiB -> 4 MiB on 248K Qwen4) and persists across encode calls via ScarBpeEncodeCache. */
#define SCAR_BPE_HT_ID_BITS   20u
#define SCAR_BPE_HT_ID_LIMIT  (1u << SCAR_BPE_HT_ID_BITS)
#define SCAR_BPE_HT_KEY_MASK  0xFFFFFFFFFFULL

typedef struct {
    uint32_t str_off; /* Byte offset relative to view->strings_ptr (zero dangling pointers) */
    uint32_t len;
    uint32_t id;
} ScarBpeSpecialTok;

struct ScarBpeEncodeCache {
    const uint8_t*     bound_offsets_ptr;
    const uint8_t*     bound_strings_ptr;
    const uint8_t*     bound_merges_ptr;
    ScarBpeHeaderV1    bound_hdr;
    uint32_t           byte_to_tok[256];
    ScarBpeSpecialTok* specials;
    size_t             n_specials;
    uint64_t*          ht;
    size_t             ht_mask;
};

static inline int scar_bpe_ht_lookup_rank(
    const uint64_t* ht,
    size_t ht_mask,
    uint32_t left_tok,
    uint32_t right_tok,
    uint32_t* out_rank
) {
    if (left_tok >= SCAR_BPE_HT_ID_LIMIT || right_tok >= SCAR_BPE_HT_ID_LIMIT) return 0;
    uint64_t k = ((uint64_t)left_tok << SCAR_BPE_HT_ID_BITS) | (uint64_t)right_tok;
    size_t slot = (size_t)(scar_core_splitmix64(k) & (uint64_t)ht_mask);
    uint64_t entry;
    while ((entry = ht[slot]) != 0ULL) {
        if ((entry & SCAR_BPE_HT_KEY_MASK) == k) {
            *out_rank = (uint32_t)(entry >> (SCAR_BPE_HT_ID_BITS * 2u)) - 1u;
            return 1;
        }
        slot = (slot + 1u) & ht_mask;
    }
    return 0;
}

static inline void scar_bpe_heap_push_u64(uint64_t* heap, size_t* io_sz, uint64_t key) {
    size_t i = (*io_sz)++;
    while (i > 0u) {
        size_t p = (i - 1u) >> 1;
        if (heap[p] <= key) break;
        heap[i] = heap[p];
        i = p;
    }
    heap[i] = key;
}

static inline uint64_t scar_bpe_heap_pop_u64(uint64_t* heap, size_t* io_sz) {
    uint64_t top = heap[0];
    size_t n = --(*io_sz);
    if (n > 0u) {
        uint64_t last = heap[n];
        size_t i = 0u;
        for (;;) {
            size_t l = (i << 1) + 1u;
            if (l >= n) break;
            size_t r = l + 1u;
            size_t c = (r < n && heap[r] < heap[l]) ? r : l;
            if (last <= heap[c]) break;
            heap[i] = heap[c];
            i = c;
        }
        heap[i] = last;
    }
    return top;
}

enum { SCAR_BPE_STACK_CHUNK_CAP = 64u };

/* Unified exact O(L log L) BPE merge over a single chunk in-place inside seq_buf[0..chunk_len-1].
 * Uses 1.5 KiB stack workspace for chunk_len <= 64 and a single 8B-aligned 2*L heap slab above 64.
 * Returns 0 on success (*out_n in [1..chunk_len]), -3 on missing single-byte token, -1 on OOM/overflow. */
static int scar_bpe_encode_chunk_with_ht(
    const uint32_t byte_to_tok[256],
    const uint8_t* merges_ptr,
    uint32_t num_merges,
    const uint64_t* ht,
    size_t ht_mask,
    const uint8_t* chunk,
    size_t chunk_len,
    uint32_t* seq_buf,
    size_t* out_n
) {
    for (size_t i = 0u; i < chunk_len; ++i) {
        uint32_t tid = byte_to_tok[chunk[i]];
        if (tid == SCAR_QW4_VACUUM_TOKEN_SENTINEL) return -3;
        seq_buf[i] = tid;
    }
    if (ht == NULL || merges_ptr == NULL || num_merges == 0u || chunk_len <= 1u) {
        *out_n = chunk_len;
        return 0;
    }
    if (chunk_len > (size_t)(UINT32_MAX - 2u)) return -1;

    uint32_t prev_s[SCAR_BPE_STACK_CHUNK_CAP];
    uint32_t next_s[SCAR_BPE_STACK_CHUNK_CAP];
    uint64_t heap_s[SCAR_BPE_STACK_CHUNK_CAP * 2u];

    uint32_t* prev = prev_s;
    uint32_t* next = next_s;
    uint64_t* heap = heap_s;
    size_t heap_cap = (size_t)(SCAR_BPE_STACK_CHUNK_CAP * 2u);
    uint64_t* slab = NULL;

    if (chunk_len > (size_t)SCAR_BPE_STACK_CHUNK_CAP) {
        size_t idx_bytes = 0u, hcap = 0u, heap_bytes = 0u, two_idx = 0u, slab_bytes = 0u;
        if (scar_checked_mul_sz(chunk_len, sizeof(uint32_t), &idx_bytes) != 0 ||
            scar_checked_mul_sz(idx_bytes, 2u, &two_idx) != 0 ||
            scar_checked_mul_sz(chunk_len, 2u, &hcap) != 0 ||
            scar_checked_mul_sz(hcap, sizeof(uint64_t), &heap_bytes) != 0 ||
            scar_checked_add_sz(heap_bytes, two_idx, &slab_bytes) != 0) {
            return -1;
        }
        slab = (uint64_t*)malloc(slab_bytes);
        if (slab == NULL) return -1;
        heap     = slab;
        prev     = (uint32_t*)(slab + hcap);
        next     = prev + chunk_len;
        heap_cap = hcap;
    }

    const uint32_t L = (uint32_t)chunk_len;
    const uint32_t kNone = UINT32_MAX;
    const uint32_t kDead = UINT32_MAX - 1u;
    for (uint32_t i = 0u; i < L; ++i) {
        prev[i] = (i == 0u) ? kNone : (i - 1u);
        next[i] = (i + 1u < L) ? (i + 1u) : kNone;
    }

    size_t heap_sz = 0u;
    for (uint32_t i = 0u; i + 1u < L; ++i) {
        uint32_t rk = 0u;
        if (scar_bpe_ht_lookup_rank(ht, ht_mask, seq_buf[i], seq_buf[i + 1u], &rk)) {
            scar_bpe_heap_push_u64(heap, &heap_sz, ((uint64_t)rk << 32) | (uint64_t)i);
        }
    }

    int rc = 0;
    while (heap_sz > 0u) {
        uint64_t top = scar_bpe_heap_pop_u64(heap, &heap_sz);
        uint32_t rk = (uint32_t)(top >> 32);
        uint32_t l  = (uint32_t)(top & 0xFFFFFFFFu);
        if (rk >= num_merges || l >= L) continue;
        uint32_t r = next[l];
        if (r >= L) continue; /* catches both kNone and kDead */
        ScarBpeMergeEntry me;
        memcpy(&me, merges_ptr + (size_t)rk * sizeof(ScarBpeMergeEntry), sizeof(me));
        if (seq_buf[l] != me.left_id || seq_buf[r] != me.right_id ||
            me.merged_id == me.left_id || me.merged_id == me.right_id) {
            continue;
        }
        seq_buf[l] = me.merged_id;
        uint32_t nr = next[r];
        next[l] = nr;
        if (nr != kNone) prev[nr] = l;
        prev[r] = kDead;
        next[r] = kDead;

        uint32_t pl = prev[l];
        if (pl < L) {
            uint32_t lrk = 0u;
            if (scar_bpe_ht_lookup_rank(ht, ht_mask, seq_buf[pl], seq_buf[l], &lrk)) {
                if (heap_sz >= heap_cap) { rc = -1; break; }
                scar_bpe_heap_push_u64(heap, &heap_sz, ((uint64_t)lrk << 32) | (uint64_t)pl);
            }
        }
        if (nr < L) {
            uint32_t rrk = 0u;
            if (scar_bpe_ht_lookup_rank(ht, ht_mask, seq_buf[l], seq_buf[nr], &rrk)) {
                if (heap_sz >= heap_cap) { rc = -1; break; }
                scar_bpe_heap_push_u64(heap, &heap_sz, ((uint64_t)rrk << 32) | (uint64_t)l);
            }
        }
    }

    size_t out_cnt = 0u;
    if (rc == 0) {
        /* Safe in-place compaction: next[cur] > cur strictly, so cur >= out_cnt holds by induction. */
        uint32_t cur = 0u;
        while (cur < L && out_cnt < chunk_len) {
            seq_buf[out_cnt++] = seq_buf[cur];
            cur = next[cur];
        }
    }
    free(slab);
    if (rc != 0) return rc;
    *out_n = out_cnt;
    return 0;
}

/* Emit a single chunk into out_seq[*io_total .. out_cap), encoding in-place when free tail >= chunk_len
 * and using a bounded scratch buffer only when max_tokens < text_len forces a tighter output cap. */
static int scar_bpe_emit_chunk_capped(
    const uint32_t byte_to_tok[256],
    const uint8_t* merges_ptr,
    uint32_t num_merges,
    const uint64_t* ht,
    size_t ht_mask,
    const uint8_t* chunk,
    size_t chunk_len,
    uint32_t* out_seq,
    size_t out_cap,
    size_t* io_total
) {
    if (chunk_len == 0u) return 0;
    size_t total = *io_total;
    if (total > out_cap) return -2;
    size_t rem = out_cap - total;
    size_t cn = 0u;
    if (chunk_len <= rem) {
        int rc = scar_bpe_encode_chunk_with_ht(
            byte_to_tok, merges_ptr, num_merges, ht, ht_mask, chunk, chunk_len, out_seq + total, &cn);
        if (rc != 0) return rc;
        *io_total = total + cn;
        return 0;
    }
    uint32_t tmp_s[SCAR_BPE_STACK_CHUNK_CAP];
    uint32_t* tmp = tmp_s;
    int tmp_owned = 0;
    if (chunk_len > (size_t)SCAR_BPE_STACK_CHUNK_CAP) {
        size_t tbytes = 0u;
        if (scar_checked_mul_sz(chunk_len, sizeof(uint32_t), &tbytes) != 0) return -1;
        tmp = (uint32_t*)malloc(tbytes);
        if (tmp == NULL) return -1;
        tmp_owned = 1;
    }
    int rc = scar_bpe_encode_chunk_with_ht(
        byte_to_tok, merges_ptr, num_merges, ht, ht_mask, chunk, chunk_len, tmp, &cn);
    if (rc == 0) {
        if (cn > rem) {
            rc = -2;
        } else {
            memcpy(out_seq + total, tmp, cn * sizeof(uint32_t));
            *io_total = total + cn;
        }
    }
    if (tmp_owned) free(tmp);
    return rc;
}

/* Helper: encode a non-special UTF-8 segment respecting Qwen4's \s+(?!\S) multi-space split
 * (runs of n >= 2 ASCII spaces before a non-whitespace byte split into [n-1 spaces] + [' ' + word]). */
static int scar_bpe_encode_segment_with_ht(
    const uint32_t byte_to_tok[256],
    const uint8_t* merges_ptr,
    uint32_t num_merges,
    const uint64_t* ht,
    size_t ht_mask,
    const uint8_t* seg,
    size_t seg_len,
    uint32_t* out_seq,
    size_t out_cap,
    size_t* io_total
) {
    if (seg_len == 0u) return 0;
    size_t sub_start = 0u;
    size_t i = 0u;
    while (i < seg_len) {
        if (seg[i] == (uint8_t)' ') {
            size_t run_end = i;
            while (run_end < seg_len && seg[run_end] == (uint8_t)' ') run_end++;
            size_t run_len = run_end - i;
            if (run_len >= 2u && run_end < seg_len) {
                uint8_t nxt = seg[run_end];
                if (nxt != (uint8_t)' ' && nxt != (uint8_t)'\t' && nxt != (uint8_t)'\n' && nxt != (uint8_t)'\r') {
                    size_t split_at = run_end - 1u;
                    if (split_at > sub_start) {
                        int rc = scar_bpe_emit_chunk_capped(
                            byte_to_tok, merges_ptr, num_merges, ht, ht_mask,
                            seg + sub_start, split_at - sub_start, out_seq, out_cap, io_total);
                        if (rc != 0) return rc;
                        sub_start = split_at;
                    }
                }
            }
            i = run_end;
        } else {
            i++;
        }
    }
    if (seg_len > sub_start) {
        int rc = scar_bpe_emit_chunk_capped(
            byte_to_tok, merges_ptr, num_merges, ht, ht_mask,
            seg + sub_start, seg_len - sub_start, out_seq, out_cap, io_total);
        if (rc != 0) return rc;
    }
    return 0;
}

static int scar_bpe_is_special_tag_bytes(const uint8_t* tp, uint32_t tlen, uint8_t is_merged) {
    if (tlen >= 4u && tlen <= 64u &&
        tp[0] == '<' && tp[1] == '|' && tp[tlen - 2u] == '|' && tp[tlen - 1u] == '>') {
        return 1;
    }
    if (is_merged == 0u && tlen >= 3u && tlen <= 64u && tp[0] == '<' && tp[tlen - 1u] == '>') {
        for (uint32_t k = 1u; k + 1u < tlen; ++k) {
            uint8_t ch = tp[k];
            int ok = ((ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z') ||
                      (ch >= '0' && ch <= '9') || ch == '_' || ch == '/' || ch == '-');
            if (!ok) return 0;
        }
        return 1;
    }
    return 0;
}

static void scar_bpe_destroy_encode_cache_fields(struct ScarBpeEncodeCache* c) {
    if (c == NULL) return;
    free(c->specials);
    free(c->ht);
    memset(c, 0, sizeof(*c));
}

static int scar_bpe_encode_cache_matches(const ScarBpeView* view, const struct ScarBpeEncodeCache* c) {
    if (view == NULL || c == NULL) return 0;
    return (c->bound_offsets_ptr == view->offsets_ptr &&
            c->bound_strings_ptr == view->strings_ptr &&
            c->bound_merges_ptr == view->merges_ptr &&
            memcmp(&c->bound_hdr, &view->hdr, sizeof(ScarBpeHeaderV1)) == 0) ? 1 : 0;
}

static int scar_bpe_build_encode_cache_impl(
    const ScarBpeView* view,
    int build_ht,
    struct ScarBpeEncodeCache* out_c
) {
    if (view == NULL || out_c == NULL || view->offsets_ptr == NULL || view->strings_ptr == NULL) {
        return -1;
    }
    if (view->hdr.vocab_size == 0u || view->hdr.vocab_size > SCAR_BPE_MAX_VOCAB) return -1;
    if (view->hdr.num_merges > SCAR_BPE_MAX_MERGES) return -1;
    if (view->hdr.num_merges > 0u && view->merges_ptr == NULL) return -1;

    memset(out_c, 0, sizeof(*out_c));
    out_c->bound_offsets_ptr = view->offsets_ptr;
    out_c->bound_strings_ptr = view->strings_ptr;
    out_c->bound_merges_ptr  = view->merges_ptr;
    out_c->bound_hdr         = view->hdr;

    /* Mark merged_ids so only genuinely unmerged <...> tags (e.g. <think>, </think>, <tool_call>)
     * plus <|...|> tokens are collected as atomic special tokens (never normal merged <>, <?>). */
    uint8_t* is_merged = NULL;
    if (view->hdr.num_merges > 0u) {
        is_merged = (uint8_t*)calloc((size_t)view->hdr.vocab_size, 1u);
        if (is_merged == NULL) goto fail;
        for (uint32_t m = 0u; m < view->hdr.num_merges; ++m) {
            ScarBpeMergeEntry me;
            memcpy(&me, view->merges_ptr + (size_t)m * sizeof(ScarBpeMergeEntry), sizeof(me));
            if (me.merged_id < view->hdr.vocab_size) is_merged[me.merged_id] = 1u;
        }
    }

    for (uint32_t b = 0u; b < 256u; ++b) out_c->byte_to_tok[b] = SCAR_QW4_VACUUM_TOKEN_SENTINEL;
    size_t specials_cap = 0u;

    for (uint32_t t = 0u; t < view->hdr.vocab_size; ++t) {
        const uint8_t* tp = NULL;
        uint32_t tlen = 0u;
        if (scar_bpe_token_bytes(view, t, &tp, &tlen) != 0) goto fail;
        uint8_t merged_flag = (is_merged != NULL) ? is_merged[t] : 0u;
        if (tlen == 1u && out_c->byte_to_tok[tp[0]] == SCAR_QW4_VACUUM_TOKEN_SENTINEL) {
            out_c->byte_to_tok[tp[0]] = t;
        } else if (scar_bpe_is_special_tag_bytes(tp, tlen, merged_flag)) {
            if (out_c->n_specials == specials_cap) {
                size_t new_cap = (specials_cap == 0u) ? 64u : 0u;
                size_t new_bytes = 0u;
                if (specials_cap != 0u && scar_checked_mul_sz(specials_cap, 2u, &new_cap) != 0) goto fail;
                if (scar_checked_mul_sz(new_cap, sizeof(ScarBpeSpecialTok), &new_bytes) != 0) goto fail;
                ScarBpeSpecialTok* grown = (ScarBpeSpecialTok*)realloc(out_c->specials, new_bytes);
                if (grown == NULL) goto fail;
                out_c->specials = grown;
                specials_cap = new_cap;
            }
            out_c->specials[out_c->n_specials].str_off = (uint32_t)(tp - view->strings_ptr);
            out_c->specials[out_c->n_specials].len     = tlen;
            out_c->specials[out_c->n_specials].id      = t;
            out_c->n_specials++;
        }
    }
    free(is_merged);
    is_merged = NULL;

    if (build_ht != 0 && view->hdr.num_merges > 0u) {
        size_t need = 0u;
        if (scar_checked_mul_sz((size_t)view->hdr.num_merges, 2u, &need) != 0 ||
            scar_checked_add_sz(need, 1u, &need) != 0) {
            goto fail;
        }
        size_t ht_cap = 16u;
        while (ht_cap < need && ht_cap <= (SIZE_MAX >> 1)) ht_cap <<= 1;
        if (ht_cap <= (size_t)view->hdr.num_merges) goto fail;
        out_c->ht = (uint64_t*)calloc(ht_cap, sizeof(uint64_t));
        if (out_c->ht == NULL) goto fail;
        out_c->ht_mask = ht_cap - 1u;
        for (uint32_t m = 0u; m < view->hdr.num_merges; ++m) {
            ScarBpeMergeEntry me;
            memcpy(&me, view->merges_ptr + (size_t)m * sizeof(ScarBpeMergeEntry), sizeof(me));
            if (me.left_id >= view->hdr.vocab_size || me.right_id >= view->hdr.vocab_size ||
                me.merged_id >= view->hdr.vocab_size ||
                me.merged_id == me.left_id || me.merged_id == me.right_id) {
                goto fail;
            }
            uint64_t k = ((uint64_t)me.left_id << SCAR_BPE_HT_ID_BITS) | (uint64_t)me.right_id;
            size_t slot = (size_t)(scar_core_splitmix64(k) & (uint64_t)out_c->ht_mask);
            while (out_c->ht[slot] != 0ULL) {
                if ((out_c->ht[slot] & SCAR_BPE_HT_KEY_MASK) == k) goto fail;
                slot = (slot + 1u) & out_c->ht_mask;
            }
            out_c->ht[slot] = ((uint64_t)(m + 1u) << (SCAR_BPE_HT_ID_BITS * 2u)) | k;
        }
    }
    return 0;

fail:
    free(is_merged);
    scar_bpe_destroy_encode_cache_fields(out_c);
    return -1;
}

int scar_bpe_view_build_cache(ScarBpeView* view) {
    if (view == NULL) return -1;
    struct ScarBpeEncodeCache* nc = (struct ScarBpeEncodeCache*)malloc(sizeof(struct ScarBpeEncodeCache));
    if (nc == NULL) return -1;
    if (scar_bpe_build_encode_cache_impl(view, 1, nc) != 0) {
        free(nc);
        return -1;
    }
    /* Transactional swap: only destroy any previous cache once replacement build succeeded. */
    struct ScarBpeEncodeCache* old_c = (struct ScarBpeEncodeCache*)view->encode_cache;
    view->encode_cache = nc;
    if (old_c != NULL) {
        scar_bpe_destroy_encode_cache_fields(old_c);
        free(old_c);
    }
    return 0;
}

void scar_bpe_view_free_cache(ScarBpeView* view) {
    if (view == NULL || view->encode_cache == NULL) return;
    struct ScarBpeEncodeCache* c = (struct ScarBpeEncodeCache*)view->encode_cache;
    view->encode_cache = NULL;
    scar_bpe_destroy_encode_cache_fields(c);
    free(c);
}

/* Single-source O(L log L) bounded BPE encoder returning an owned uint32_t buffer.
 * Uses persistent view->encode_cache in O(1) when bound & matching; otherwise builds a bounded local cache.
 * Returns: 0 = OK, -2 = exceeds max_tokens, -3 = empty/unencodable input, -1 = invalid view/args/OOM/overflow. */
int scar_bpe_encode_alloc_capped(
    const ScarBpeView* view,
    const uint8_t* text,
    size_t text_len,
    size_t max_tokens,
    uint32_t** out_ids,
    size_t* out_len
) {
    if (out_ids != NULL) *out_ids = NULL;
    if (out_len != NULL) *out_len = 0u;
    if (view == NULL || view->offsets_ptr == NULL || view->strings_ptr == NULL ||
        out_ids == NULL || out_len == NULL) {
        return -1;
    }
    if (view->hdr.vocab_size == 0u || view->hdr.vocab_size > SCAR_BPE_MAX_VOCAB) return -1;
    if (view->hdr.num_merges > SCAR_BPE_MAX_MERGES) return -1;
    if (view->hdr.num_merges > 0u && view->merges_ptr == NULL) return -1;
    if (text == NULL || text_len == 0u) return -3;
    if (max_tokens == 0u) return -2;

    size_t alloc_cap = (text_len < max_tokens) ? text_len : max_tokens;
    size_t seq_bytes = 0u;
    if (scar_checked_mul_sz(alloc_cap, sizeof(uint32_t), &seq_bytes) != 0) return -1;

    struct ScarBpeEncodeCache local_cache;
    int owns_local = 0;
    const struct ScarBpeEncodeCache* c = NULL;
    if (scar_bpe_encode_cache_matches(view, view->encode_cache)) {
        c = view->encode_cache;
    } else {
        if (scar_bpe_build_encode_cache_impl(view, (text_len > 1u) ? 1 : 0, &local_cache) != 0) {
            return -1;
        }
        c = &local_cache;
        owns_local = 1;
    }

    uint32_t* out_seq = (uint32_t*)malloc(seq_bytes);
    if (out_seq == NULL) {
        if (owns_local) scar_bpe_destroy_encode_cache_fields(&local_cache);
        return -1;
    }

    const uint32_t*          byte_to_tok = c->byte_to_tok;
    const ScarBpeSpecialTok* specials    = c->specials;
    const size_t             n_specials  = c->n_specials;
    const uint64_t*          ht          = c->ht;
    const size_t             ht_mask     = c->ht_mask;

    int rc = 0;
    size_t total_out = 0u;
    size_t chunk_start = 0u;
    size_t pos = 0u;
    while (pos < text_len) {
        uint32_t matched_id  = SCAR_QW4_VACUUM_TOKEN_SENTINEL;
        uint32_t matched_len = 0u;
        if (n_specials > 0u && text_len - pos >= 3u && text[pos] == '<') {
            uint8_t c1 = text[pos + 1u];
            for (size_t s = 0u; s < n_specials; ++s) {
                uint32_t sl = specials[s].len;
                const uint8_t* sp_ptr = view->strings_ptr + (size_t)specials[s].str_off;
                if (sl > matched_len && (size_t)sl <= text_len - pos &&
                    sp_ptr[1] == c1 &&
                    memcmp(text + pos, sp_ptr, sl) == 0) {
                    matched_len = sl;
                    matched_id  = specials[s].id;
                }
            }
        }
        if (matched_len > 0u) {
            if (pos > chunk_start) {
                rc = scar_bpe_encode_segment_with_ht(
                    byte_to_tok, view->merges_ptr, view->hdr.num_merges, ht, ht_mask,
                    text + chunk_start, pos - chunk_start, out_seq, alloc_cap, &total_out);
                if (rc != 0) break;
            }
            if (total_out >= alloc_cap) {
                rc = -2;
                break;
            }
            out_seq[total_out++] = matched_id;
            pos += (size_t)matched_len;
            chunk_start = pos;
        } else {
            pos++;
        }
    }
    if (rc == 0 && text_len > chunk_start) {
        rc = scar_bpe_encode_segment_with_ht(
            byte_to_tok, view->merges_ptr, view->hdr.num_merges, ht, ht_mask,
            text + chunk_start, text_len - chunk_start, out_seq, alloc_cap, &total_out);
    }

    if (owns_local) scar_bpe_destroy_encode_cache_fields(&local_cache);
    if (rc != 0 || total_out == 0u) {
        free(out_seq);
        return (rc != 0) ? rc : -3;
    }
    if (total_out < alloc_cap) {
        uint32_t* shrunk = (uint32_t*)realloc(out_seq, total_out * sizeof(uint32_t));
        if (shrunk != NULL) out_seq = shrunk;
    }
    *out_ids = out_seq;
    *out_len = total_out;
    return 0;
}

size_t scar_bpe_encode_bytes(
    const ScarBpeView* view,
    const uint8_t* text,
    size_t text_len,
    uint32_t* out_ids,
    size_t out_cap
) {
    uint32_t* seq = NULL;
    size_t total_out = 0u;
    size_t cap = (out_ids != NULL) ? out_cap : SIZE_MAX;
    if (scar_bpe_encode_alloc_capped(view, text, text_len, cap, &seq, &total_out) != 0) {
        return 0u;
    }
    if (out_ids != NULL) {
        memcpy(out_ids, seq, total_out * sizeof(uint32_t));
    }
    free(seq);
    return total_out;
}

/* ============================================================================
 * 4. Offline HuggingFace tokenizer.json -> SCARBPE1 Converter (Zero JSON Runtime)
 * ============================================================================ */

static void scar_bpe_build_gpt2_u2b(int16_t u2b[0x144]) {
    for (int i = 0; i < 0x144; ++i) u2b[i] = -1;
    uint8_t direct[256];
    memset(direct, 0, sizeof(direct));
    for (int b = 0x21; b <= 0x7E; ++b) { u2b[b] = (int16_t)b; direct[b] = 1u; }
    for (int b = 0xA1; b <= 0xAC; ++b) { u2b[b] = (int16_t)b; direct[b] = 1u; }
    for (int b = 0xAE; b <= 0xFF; ++b) { u2b[b] = (int16_t)b; direct[b] = 1u; }
    int next_cp = 256;
    for (int b = 0; b < 256; ++b) {
        if (!direct[b]) {
            u2b[next_cp++] = (int16_t)b;
        }
    }
}

static int scar_bpe_decode_gpt2_utf8(
    const uint8_t* in,
    size_t in_len,
    const int16_t u2b[0x144],
    uint8_t* out,
    size_t out_cap,
    size_t* out_len
) {
    size_t i = 0u, w = 0u;
    while (i < in_len) {
        size_t start_i = i;
        uint32_t cp = 0u;
        uint8_t c0 = in[i++];
        if (c0 < 0x80u) {
            cp = c0;
        } else if ((c0 & 0xE0u) == 0xC0u) {
            if (i >= in_len || (in[i] & 0xC0u) != 0x80u) return -1;
            cp = ((uint32_t)(c0 & 0x1Fu) << 6) | (uint32_t)(in[i++] & 0x3Fu);
            if (cp < 0x80u) return -1;
        } else if ((c0 & 0xF0u) == 0xE0u) {
            if (i + 1u >= in_len || (in[i] & 0xC0u) != 0x80u || (in[i + 1u] & 0xC0u) != 0x80u) return -1;
            cp = ((uint32_t)(c0 & 0x0Fu) << 12) | ((uint32_t)(in[i] & 0x3Fu) << 6) | (uint32_t)(in[i + 1u] & 0x3Fu);
            i += 2u;
            if (cp < 0x800u || (cp >= 0xD800u && cp <= 0xDFFFu)) return -1;
        } else if ((c0 & 0xF8u) == 0xF0u) {
            if (i + 2u >= in_len || (in[i] & 0xC0u) != 0x80u || (in[i + 1u] & 0xC0u) != 0x80u || (in[i + 2u] & 0xC0u) != 0x80u) {
                return -1;
            }
            cp = ((uint32_t)(c0 & 0x07u) << 18) | ((uint32_t)(in[i] & 0x3Fu) << 12) |
                 ((uint32_t)(in[i + 1u] & 0x3Fu) << 6) | (uint32_t)(in[i + 2u] & 0x3Fu);
            i += 3u;
            if (cp < 0x10000u || cp > 0x10FFFFu) return -1;
        } else {
            return -1;
        }
        if (cp < 0x144u && u2b[cp] >= 0) {
            if (w >= out_cap) return -1;
            out[w++] = (uint8_t)u2b[cp];
        } else {
            /* Pass valid non-GPT2 UTF-8 (e.g., CJK/emoji/space in model.vocab) through verbatim */
            size_t seq_len = i - start_i;
            if (seq_len > out_cap - w) return -1;
            memcpy(out + w, in + start_i, seq_len);
            w += seq_len;
        }
    }
    *out_len = w;
    return 0;
}

typedef struct {
    uint8_t* raw_key;
    uint32_t raw_len;
    uint8_t* dec_bytes;
    uint32_t dec_len;
    uint8_t  from_vocab;
    uint8_t  from_added;
} ScarHfTokSlot;

typedef struct {
    uint64_t hash;
    uint32_t id;
    uint8_t  used;
} ScarHfKeyMapSlot;

static int scar_hf_keymap_find(
    const ScarHfKeyMapSlot* ht,
    size_t ht_mask,
    const ScarHfTokSlot* slots,
    const uint8_t* key,
    size_t key_len,
    uint32_t* out_id
) {
    uint64_t h = scar_hash_bytes_fnv1a64(key, key_len);
    size_t pos = (size_t)(h & (uint64_t)ht_mask);
    while (ht[pos].used) {
        if (ht[pos].hash == h) {
            uint32_t tid = ht[pos].id;
            if ((size_t)slots[tid].raw_len == key_len &&
                (key_len == 0u || memcmp(slots[tid].raw_key, key, key_len) == 0)) {
                *out_id = tid;
                return 0;
            }
        }
        pos = (pos + 1u) & ht_mask;
    }
    return -1;
}

typedef struct {
    uint8_t* left;
    uint32_t left_len;
    uint8_t* right;
    uint32_t right_len;
} ScarHfRawMerge;

static int scar_hf_ensure_slot_cap(ScarHfTokSlot** slots_io, uint32_t* cap_io, uint32_t need_id) {
    if (need_id >= SCAR_BPE_MAX_VOCAB) return -1;
    if (need_id < *cap_io) return 0;
    uint32_t new_cap = (*cap_io == 0u) ? 4096u : (*cap_io);
    while (new_cap <= need_id) {
        if (new_cap >= SCAR_BPE_MAX_VOCAB / 2u) {
            new_cap = SCAR_BPE_MAX_VOCAB;
            break;
        }
        new_cap <<= 1;
    }
    ScarHfTokSlot* ns = (ScarHfTokSlot*)realloc(*slots_io, (size_t)new_cap * sizeof(ScarHfTokSlot));
    if (ns == NULL) return -1;
    memset(ns + *cap_io, 0, (size_t)(new_cap - *cap_io) * sizeof(ScarHfTokSlot));
    *slots_io = ns;
    *cap_io   = new_cap;
    return 0;
}

int scar_bpe_convert_hf_tokenizer_json(
    const uint8_t* json_bytes,
    size_t json_len,
    uint32_t bos_id,
    uint32_t eos_id,
    uint32_t min_vocab_size,
    int decode_gpt2_byte_level,
    uint8_t** out_buf,
    size_t* out_len
) {
    if (json_bytes == NULL || json_len < 2u || json_len > (128u * 1024u * 1024u)) return -1;
    if (out_buf == NULL || out_len == NULL) return -1;
    if (min_vocab_size > SCAR_BPE_MAX_VOCAB) return -1;
    *out_buf = NULL;
    *out_len = 0u;

    int16_t u2b[0x144];
    scar_bpe_build_gpt2_u2b(u2b);

    ScarHfTokSlot* slots = NULL;
    uint32_t slot_cap = 0u;
    uint32_t max_id_plus1 = 0u;
    ScarHfRawMerge* raw_merges = NULL;
    uint32_t n_raw_merges = 0u, cap_raw_merges = 0u;
    int seen_vocab = 0, seen_model = 0, seen_added = 0, seen_merges = 0;

    char* tmp_str = (char*)malloc(SCAR_BPE_MAX_TOK_LEN * 4u + 16u);
    char* tmp_str2 = (char*)malloc(SCAR_BPE_MAX_TOK_LEN * 4u + 16u);
    uint8_t* dec_tmp = (uint8_t*)malloc(SCAR_BPE_MAX_TOK_LEN + 16u);
    ScarHfKeyMapSlot* ht = NULL;
    uint32_t* offsets = NULL;
    uint8_t* strings = NULL;
    ScarBpeMergeEntry* merges = NULL;
    uint8_t* packed = NULL;
    int rc = -1;

    if (!tmp_str || !tmp_str2 || !dec_tmp) goto cleanup;

    ScarJsonCursor j = {json_bytes, json_len, 0u};
    scar_json_skip_ws(&j);
    if (j.pos >= j.len || j.ptr[j.pos] != '{') goto cleanup;
    j.pos++;
    scar_json_skip_ws(&j);
    if (j.pos < j.len && j.ptr[j.pos] == '}') goto cleanup;

    for (;;) {
        char root_key[128];
        if (scar_json_parse_string(&j, root_key, sizeof(root_key), NULL, 0) != 0) goto cleanup;
        scar_json_skip_ws(&j);
        if (j.pos >= j.len || j.ptr[j.pos] != ':') goto cleanup;
        j.pos++;

        if (strcmp(root_key, "added_tokens") == 0) {
            if (seen_added) goto cleanup;
            seen_added = 1;
            scar_json_skip_ws(&j);
            if (j.pos >= j.len || j.ptr[j.pos] != '[') goto cleanup;
            j.pos++;
            scar_json_skip_ws(&j);
            if (j.pos < j.len && j.ptr[j.pos] == ']') {
                j.pos++;
            } else {
                for (;;) {
                    scar_json_skip_ws(&j);
                    if (j.pos >= j.len || j.ptr[j.pos] != '{') goto cleanup;
                    j.pos++;
                    scar_json_skip_ws(&j);
                    int has_id = 0, has_content = 0;
                    uint64_t tid64 = 0ULL;
                    size_t clen = 0u;
                    if (j.pos < j.len && j.ptr[j.pos] == '}') {
                        j.pos++;
                    } else {
                        for (;;) {
                            char ak[64];
                            if (scar_json_parse_string(&j, ak, sizeof(ak), NULL, 0) != 0) goto cleanup;
                            scar_json_skip_ws(&j);
                            if (j.pos >= j.len || j.ptr[j.pos] != ':') goto cleanup;
                            j.pos++;
                            if (strcmp(ak, "id") == 0) {
                                if (has_id) goto cleanup;
                                if (scar_json_parse_u64(&j, &tid64) != 0) goto cleanup;
                                has_id = 1;
                            } else if (strcmp(ak, "content") == 0) {
                                if (has_content) goto cleanup;
                                if (scar_json_parse_string(&j, tmp_str, SCAR_BPE_MAX_TOK_LEN + 1u, &clen, 1) != 0) {
                                    goto cleanup;
                                }
                                has_content = 1;
                            } else {
                                if (scar_json_skip_value(&j, 1) != 0) goto cleanup;
                            }
                            scar_json_skip_ws(&j);
                            if (j.pos >= j.len) goto cleanup;
                            if (j.ptr[j.pos] == ',') { j.pos++; continue; }
                            if (j.ptr[j.pos] == '}') { j.pos++; break; }
                            goto cleanup;
                        }
                    }
                    if (has_id && tid64 >= (uint64_t)SCAR_BPE_MAX_VOCAB) goto cleanup;
                    if (has_id && has_content && clen > 0u && clen <= SCAR_BPE_MAX_TOK_LEN) {
                        uint32_t tid = (uint32_t)tid64;
                        if (scar_hf_ensure_slot_cap(&slots, &slot_cap, tid) != 0) goto cleanup;
                        if (tid + 1u > max_id_plus1) max_id_plus1 = tid + 1u;
                        if (slots[tid].from_added) goto cleanup;
                        if (!slots[tid].from_vocab) {
                            slots[tid].dec_bytes = (uint8_t*)malloc(clen);
                            if (!slots[tid].dec_bytes) goto cleanup;
                            memcpy(slots[tid].dec_bytes, tmp_str, clen);
                            slots[tid].dec_len = (uint32_t)clen;
                        } else if ((size_t)slots[tid].dec_len != clen ||
                                   memcmp(slots[tid].dec_bytes, tmp_str, clen) != 0) {
                            /* Raw UTF-8 added_token overrides non-merge vocab entry */
                            uint8_t* nb = (uint8_t*)malloc(clen);
                            if (!nb) goto cleanup;
                            memcpy(nb, tmp_str, clen);
                            free(slots[tid].dec_bytes);
                            slots[tid].dec_bytes = nb;
                            slots[tid].dec_len   = (uint32_t)clen;
                        }
                        slots[tid].from_added = 1u;
                    }
                    scar_json_skip_ws(&j);
                    if (j.pos >= j.len) goto cleanup;
                    if (j.ptr[j.pos] == ',') { j.pos++; continue; }
                    if (j.ptr[j.pos] == ']') { j.pos++; break; }
                    goto cleanup;
                }
            }
        } else if (strcmp(root_key, "model") == 0) {
            if (seen_model) goto cleanup;
            seen_model = 1;
            scar_json_skip_ws(&j);
            if (j.pos >= j.len || j.ptr[j.pos] != '{') goto cleanup;
            j.pos++;
            scar_json_skip_ws(&j);
            if (j.pos < j.len && j.ptr[j.pos] == '}') {
                j.pos++;
            } else {
                for (;;) {
                    char mk[64];
                    if (scar_json_parse_string(&j, mk, sizeof(mk), NULL, 0) != 0) goto cleanup;
                    scar_json_skip_ws(&j);
                    if (j.pos >= j.len || j.ptr[j.pos] != ':') goto cleanup;
                    j.pos++;

                    if (strcmp(mk, "vocab") == 0) {
                        if (seen_vocab) goto cleanup;
                        seen_vocab = 1;
                        scar_json_skip_ws(&j);
                        if (j.pos >= j.len || j.ptr[j.pos] != '{') goto cleanup;
                        j.pos++;
                        scar_json_skip_ws(&j);
                        if (j.pos < j.len && j.ptr[j.pos] == '}') {
                            j.pos++;
                        } else {
                            for (;;) {
                                size_t rlen = 0u;
                                if (scar_json_parse_string(&j, tmp_str, SCAR_BPE_MAX_TOK_LEN * 4u + 1u, &rlen, 1) != 0) {
                                    goto cleanup;
                                }
                                scar_json_skip_ws(&j);
                                if (j.pos >= j.len || j.ptr[j.pos] != ':') goto cleanup;
                                j.pos++;
                                uint64_t tid64 = 0ULL;
                                if (scar_json_parse_u64(&j, &tid64) != 0 || tid64 >= (uint64_t)SCAR_BPE_MAX_VOCAB) {
                                    goto cleanup;
                                }
                                uint32_t tid = (uint32_t)tid64;
                                if (rlen == 0u) goto cleanup;
                                size_t dlen = 0u;
                                if (decode_gpt2_byte_level) {
                                    if (scar_bpe_decode_gpt2_utf8((const uint8_t*)tmp_str, rlen, u2b,
                                                                  dec_tmp, SCAR_BPE_MAX_TOK_LEN, &dlen) != 0 ||
                                        dlen == 0u) {
                                        goto cleanup;
                                    }
                                } else {
                                    if (rlen > SCAR_BPE_MAX_TOK_LEN) goto cleanup;
                                    memcpy(dec_tmp, tmp_str, rlen);
                                    dlen = rlen;
                                }
                                if (scar_hf_ensure_slot_cap(&slots, &slot_cap, tid) != 0) goto cleanup;
                                if (slots[tid].from_vocab) goto cleanup;
                                if (tid + 1u > max_id_plus1) max_id_plus1 = tid + 1u;
                                slots[tid].raw_key = (uint8_t*)malloc(rlen);
                                if (!slots[tid].raw_key) goto cleanup;
                                memcpy(slots[tid].raw_key, tmp_str, rlen);
                                slots[tid].raw_len = (uint32_t)rlen;
                                if (!slots[tid].from_added) {
                                    slots[tid].dec_bytes = (uint8_t*)malloc(dlen);
                                    if (!slots[tid].dec_bytes) goto cleanup;
                                    memcpy(slots[tid].dec_bytes, dec_tmp, dlen);
                                    slots[tid].dec_len = (uint32_t)dlen;
                                }
                                slots[tid].from_vocab = 1u;

                                scar_json_skip_ws(&j);
                                if (j.pos >= j.len) goto cleanup;
                                if (j.ptr[j.pos] == ',') { j.pos++; continue; }
                                if (j.ptr[j.pos] == '}') { j.pos++; break; }
                                goto cleanup;
                            }
                        }
                    } else if (strcmp(mk, "merges") == 0) {
                        if (seen_merges) goto cleanup;
                        seen_merges = 1;
                        scar_json_skip_ws(&j);
                        if (j.pos >= j.len || j.ptr[j.pos] != '[') goto cleanup;
                        j.pos++;
                        scar_json_skip_ws(&j);
                        if (j.pos < j.len && j.ptr[j.pos] == ']') {
                            j.pos++;
                        } else {
                            for (;;) {
                                if (n_raw_merges >= SCAR_BPE_MAX_MERGES) goto cleanup;
                                scar_json_skip_ws(&j);
                                if (j.pos >= j.len) goto cleanup;
                                size_t l_len = 0u, r_len = 0u;
                                const uint8_t* l_ptr = NULL;
                                const uint8_t* r_ptr = NULL;
                                if (j.ptr[j.pos] == '[') {
                                    /* HF tokenizers >= 0.20 format: ["left", "right"] */
                                    j.pos++;
                                    if (scar_json_parse_string(&j, tmp_str, SCAR_BPE_MAX_TOK_LEN * 4u + 1u, &l_len, 1) != 0) goto cleanup;
                                    scar_json_skip_ws(&j);
                                    if (j.pos >= j.len || j.ptr[j.pos] != ',') goto cleanup;
                                    j.pos++;
                                    if (scar_json_parse_string(&j, tmp_str2, SCAR_BPE_MAX_TOK_LEN * 4u + 1u, &r_len, 1) != 0) goto cleanup;
                                    scar_json_skip_ws(&j);
                                    if (j.pos >= j.len || j.ptr[j.pos] != ']') goto cleanup;
                                    j.pos++;
                                    l_ptr = (const uint8_t*)tmp_str;
                                    r_ptr = (const uint8_t*)tmp_str2;
                                } else if (j.ptr[j.pos] == '"') {
                                    /* Legacy HF format: "left right" (single ASCII space separator) */
                                    size_t flen = 0u;
                                    if (scar_json_parse_string(&j, tmp_str, SCAR_BPE_MAX_TOK_LEN * 4u + 1u, &flen, 1) != 0) goto cleanup;
                                    size_t sp_pos = SIZE_MAX;
                                    for (size_t k = 0u; k < flen; ++k) {
                                        if (tmp_str[k] == ' ') {
                                            if (sp_pos != SIZE_MAX) goto cleanup; /* Ambiguous >=2 spaces */
                                            sp_pos = k;
                                        }
                                    }
                                    if (sp_pos == SIZE_MAX || sp_pos == 0u || sp_pos + 1u >= flen) goto cleanup;
                                    l_ptr = (const uint8_t*)tmp_str;
                                    l_len = sp_pos;
                                    r_ptr = (const uint8_t*)tmp_str + sp_pos + 1u;
                                    r_len = flen - sp_pos - 1u;
                                } else {
                                    goto cleanup;
                                }
                                if (l_len == 0u || r_len == 0u) goto cleanup;
                                if (n_raw_merges == cap_raw_merges) {
                                    uint32_t nc = (cap_raw_merges == 0u) ? 4096u : (cap_raw_merges * 2u);
                                    if (nc > SCAR_BPE_MAX_MERGES) nc = SCAR_BPE_MAX_MERGES;
                                    ScarHfRawMerge* nm = (ScarHfRawMerge*)realloc(raw_merges, (size_t)nc * sizeof(ScarHfRawMerge));
                                    if (!nm) goto cleanup;
                                    raw_merges = nm;
                                    cap_raw_merges = nc;
                                }
                                raw_merges[n_raw_merges].left  = (uint8_t*)malloc(l_len);
                                raw_merges[n_raw_merges].right = (uint8_t*)malloc(r_len);
                                if (!raw_merges[n_raw_merges].left || !raw_merges[n_raw_merges].right) {
                                    free(raw_merges[n_raw_merges].left);
                                    free(raw_merges[n_raw_merges].right);
                                    goto cleanup;
                                }
                                memcpy(raw_merges[n_raw_merges].left, l_ptr, l_len);
                                memcpy(raw_merges[n_raw_merges].right, r_ptr, r_len);
                                raw_merges[n_raw_merges].left_len  = (uint32_t)l_len;
                                raw_merges[n_raw_merges].right_len = (uint32_t)r_len;
                                n_raw_merges++;

                                scar_json_skip_ws(&j);
                                if (j.pos >= j.len) goto cleanup;
                                if (j.ptr[j.pos] == ',') { j.pos++; continue; }
                                if (j.ptr[j.pos] == ']') { j.pos++; break; }
                                goto cleanup;
                            }
                        }
                    } else {
                        if (scar_json_skip_value(&j, 1) != 0) goto cleanup;
                    }
                    scar_json_skip_ws(&j);
                    if (j.pos >= j.len) goto cleanup;
                    if (j.ptr[j.pos] == ',') { j.pos++; continue; }
                    if (j.ptr[j.pos] == '}') { j.pos++; break; }
                    goto cleanup;
                }
            }
        } else {
            if (scar_json_skip_value(&j, 1) != 0) goto cleanup;
        }

        scar_json_skip_ws(&j);
        if (j.pos >= j.len) goto cleanup;
        if (j.ptr[j.pos] == ',') { j.pos++; continue; }
        if (j.ptr[j.pos] == '}') { j.pos++; break; }
        goto cleanup;
    }
    scar_json_skip_ws(&j);
    if (j.pos != j.len || !seen_vocab || max_id_plus1 == 0u) goto cleanup;

    uint32_t vocab_size = (min_vocab_size > max_id_plus1) ? min_vocab_size : max_id_plus1;
    if (vocab_size == 0u || vocab_size > SCAR_BPE_MAX_VOCAB) goto cleanup;
    if (scar_hf_ensure_slot_cap(&slots, &slot_cap, vocab_size - 1u) != 0) goto cleanup;

    /* Build O(V) hash table of raw model.vocab keys for O(1) merge resolution */
    uint32_t n_vocab_keys = 0u;
    for (uint32_t i = 0u; i < max_id_plus1; ++i) {
        if (slots[i].from_vocab) ++n_vocab_keys;
    }
    if (n_vocab_keys == 0u) goto cleanup;

    size_t ht_cap = 16u;
    size_t ht_need = (size_t)n_vocab_keys * 2u + 1u;
    while (ht_cap < ht_need && ht_cap <= (SIZE_MAX >> 1)) ht_cap <<= 1;
    if (ht_cap <= (size_t)n_vocab_keys) goto cleanup;
    ht = (ScarHfKeyMapSlot*)calloc(ht_cap, sizeof(ScarHfKeyMapSlot));
    if (!ht) goto cleanup;
    size_t ht_mask = ht_cap - 1u;

    for (uint32_t i = 0u; i < max_id_plus1; ++i) {
        if (!slots[i].from_vocab) continue;
        uint64_t h = scar_hash_bytes_fnv1a64(slots[i].raw_key, slots[i].raw_len);
        size_t pos = (size_t)(h & (uint64_t)ht_mask);
        while (ht[pos].used) {
            if (ht[pos].hash == h && slots[ht[pos].id].raw_len == slots[i].raw_len &&
                memcmp(slots[ht[pos].id].raw_key, slots[i].raw_key, slots[i].raw_len) == 0) {
                goto cleanup; /* Duplicate raw vocab key */
            }
            pos = (pos + 1u) & ht_mask;
        }
        ht[pos].hash = h;
        ht[pos].id   = i;
        ht[pos].used = 1u;
    }

    if (n_raw_merges > 0u) {
        merges = (ScarBpeMergeEntry*)malloc((size_t)n_raw_merges * sizeof(ScarBpeMergeEntry));
        if (!merges) goto cleanup;
        for (uint32_t m = 0u; m < n_raw_merges; ++m) {
            uint32_t lid = 0u, rid = 0u, mid = 0u;
            if (scar_hf_keymap_find(ht, ht_mask, slots, raw_merges[m].left, raw_merges[m].left_len, &lid) != 0 ||
                scar_hf_keymap_find(ht, ht_mask, slots, raw_merges[m].right, raw_merges[m].right_len, &rid) != 0) {
                goto cleanup;
            }
            size_t mlen = (size_t)raw_merges[m].left_len + (size_t)raw_merges[m].right_len;
            if (mlen > SCAR_BPE_MAX_TOK_LEN * 4u) goto cleanup;
            memcpy(tmp_str, raw_merges[m].left, raw_merges[m].left_len);
            memcpy(tmp_str + raw_merges[m].left_len, raw_merges[m].right, raw_merges[m].right_len);
            if (scar_hf_keymap_find(ht, ht_mask, slots, (const uint8_t*)tmp_str, mlen, &mid) != 0) {
                goto cleanup;
            }
            /* Re-verify added_tokens never mutated a merge-referenced token's bytes */
            if (slots[lid].from_added || slots[rid].from_added || slots[mid].from_added) {
                if ((uint64_t)slots[mid].dec_len != (uint64_t)slots[lid].dec_len + (uint64_t)slots[rid].dec_len ||
                    memcmp(slots[mid].dec_bytes, slots[lid].dec_bytes, slots[lid].dec_len) != 0 ||
                    memcmp(slots[mid].dec_bytes + slots[lid].dec_len, slots[rid].dec_bytes, slots[rid].dec_len) != 0) {
                    goto cleanup;
                }
            }
            merges[m].left_id   = lid;
            merges[m].right_id  = rid;
            merges[m].merged_id = mid;
        }
    }

    uint64_t str_tot64 = 0ULL;
    for (uint32_t i = 0u; i < vocab_size; ++i) {
        if (scar_checked_add_u64(&str_tot64, (uint64_t)slots[i].dec_len) != 0) goto cleanup;
    }
    if (str_tot64 == 0ULL || str_tot64 > (uint64_t)UINT32_MAX || !scar_u64_fits_size_t(str_tot64)) goto cleanup;

    offsets = (uint32_t*)malloc(((size_t)vocab_size + 1u) * sizeof(uint32_t));
    strings = (uint8_t*)malloc((size_t)str_tot64);
    if (!offsets || !strings) goto cleanup;
    uint32_t cur_off = 0u;
    offsets[0] = 0u;
    for (uint32_t i = 0u; i < vocab_size; ++i) {
        if (slots[i].dec_len > 0u) {
            memcpy(strings + cur_off, slots[i].dec_bytes, slots[i].dec_len);
            cur_off += slots[i].dec_len;
        }
        offsets[i + 1u] = cur_off;
    }

    uint32_t eff_bos = (bos_id < vocab_size) ? bos_id : SCAR_QW4_VACUUM_TOKEN_SENTINEL;
    uint32_t eff_eos = (eos_id < vocab_size) ? eos_id : SCAR_QW4_VACUUM_TOKEN_SENTINEL;
    size_t need_bytes = scar_bpe_pack_to_buf(vocab_size, n_raw_merges, eff_bos, eff_eos,
                                             offsets, strings, cur_off, merges, NULL, 0u);
    if (need_bytes == 0u) goto cleanup;
    packed = (uint8_t*)malloc(need_bytes);
    if (!packed) goto cleanup;
    if (scar_bpe_pack_to_buf(vocab_size, n_raw_merges, eff_bos, eff_eos,
                             offsets, strings, cur_off, merges, packed, need_bytes) != need_bytes) {
        goto cleanup;
    }

    *out_buf = packed;
    *out_len = need_bytes;
    packed = NULL;
    rc = 0;

cleanup:
    free(packed);
    free(merges);
    free(strings);
    free(offsets);
    free(ht);
    for (uint32_t m = 0u; m < n_raw_merges; ++m) {
        free(raw_merges[m].left);
        free(raw_merges[m].right);
    }
    free(raw_merges);
    for (uint32_t i = 0u; i < slot_cap; ++i) {
        free(slots[i].raw_key);
        free(slots[i].dec_bytes);
    }
    free(slots);
    free(dec_tmp);
    free(tmp_str2);
    free(tmp_str);
    return rc;
}

/* ============================================================================
 * 5. SCARQW4S — 64B-Aligned Binary O(1) State Snapshot Engine (Law 1 & Law 8)
 *    Single-source serializer, validator, transactional unpacker, and atomic
 *    file I/O shared identically by C99 and Apple Metal engines.
 * ============================================================================ */

/* SCAR_QW4_STATE_MAX_ATTN_Q15 (1u << 30) is single-source in scar_math_2e_core.inc. */

static uint64_t qw4_state_v2_bank_specs_aligned_bytes(uint32_t num_banks) {
    uint64_t raw = (uint64_t)num_banks * (uint64_t)sizeof(ScarQw4RingBankSpec);
    uint64_t aligned = 0ULL;
    if (scar_checked_align_pow2_u64(raw, 64ULL, &aligned) != 0) return 0ULL;
    return aligned;
}

static int qw4_state_resolve_bind_v2(
    const ScarQw4StateEngineBind* eb,
    uint32_t* out_nb,
    uint32_t* out_kb,
    uint32_t* out_persisted,
    uint64_t* out_descs_off_opt
) {
    if (eb == NULL) return -1;
    const uint32_t nb = (eb->num_ring_banks > 0u) ? eb->num_ring_banks : 1u;
    const uint32_t kb = (eb->biorth_buckets > 0u) ? eb->biorth_buckets : 1u;
    uint32_t persisted_slots = eb->ring_len;
    uint64_t descs_off = SCAR_QW4_STATE_DESCS_OFFSET;
    if (!scar_core_qw4_biorth_geom_valid(eb->biorth_slots, kb, SCAR_QW4_MAX_BIORTH_TOTAL_SLOTS)) {
        return -1;
    }
    const uint32_t allowed_v2_only =
        SCAR_QW4_STATE_FLAG_V2_ACTIVE_MASK & ~SCAR_QW4_STATE_FLAG_HAS_ENGRAM;
    if ((eb->state_v2_flags & ~allowed_v2_only) != 0u ||
        (eb->state_v2_flags & SCAR_QW4_STATE_FLAG_BIORTH_SLIM) == 0u) {
        return -1;
    }
    if (scar_qw4_validate_ring_banks(eb->ring_banks, nb, eb->ring_len, eb->sink_len,
                                     SCAR_QW4_BANK_ACTIVE_MASK, &persisted_slots, NULL, NULL) != 0) {
        return -1;
    }
    const int is_el   = ((eb->state_v2_flags & SCAR_QW4_STATE_FLAG_RING_ELASTIC) != 0u) ? 1 : 0;
    const int any_el  = scar_qw4_banks_have_flag(eb->ring_banks, nb, SCAR_QW4_BANK_ELASTIC);
    const int has_tag = ((eb->state_v2_flags & SCAR_QW4_STATE_FLAG_HAS_RING_TAG) != 0u) ? 1 : 0;
    const int has_sup = scar_qw4_banks_have_supersede(eb->ring_banks, nb);
    if (is_el != any_el || has_tag != has_sup) return -1;
    uint64_t bspec_b = qw4_state_v2_bank_specs_aligned_bytes(nb);
    if (bspec_b == 0ULL || scar_checked_add_u64(&descs_off, bspec_b) != 0) return -1;
    *out_nb        = nb;
    *out_kb        = kb;
    *out_persisted = persisted_slots;
    if (out_descs_off_opt != NULL) *out_descs_off_opt = descs_off;
    return 0;
}

/* Single-source loader, ascending sort (reusing scar_qw4_cmp_u32_asc), range & strict-uniqueness check
 * for elastic Bank-0 ring_birth arrays across SCARQW4S v2 and SCARQW4P v2/v3 validators. */
static int qw4_state_load_sorted_unique_births(
    const uint8_t* rbi_p,
    uint32_t offset,
    uint32_t cap,
    uint64_t step_limit,
    uint32_t sorted_out[SCAR_QW4_MAX_RING_LEN]
) {
    if (rbi_p == NULL || cap == 0u || cap > SCAR_QW4_MAX_RING_LEN || sorted_out == NULL) return -1;
    for (uint32_t s = 0u; s < cap; ++s) {
        uint32_t rb = scar_ld_le32(rbi_p + (size_t)(offset + s) * 4u);
        if ((uint64_t)rb >= step_limit) return -1;
        sorted_out[s] = rb;
    }
    qsort(sorted_out, (size_t)cap, sizeof(uint32_t), scar_qw4_cmp_u32_asc);
    for (uint32_t t = 1u; t < cap; ++t) {
        if (sorted_out[t] <= sorted_out[t - 1u]) return -1;
    }
    return 0;
}

static int qw4_state_add_aligned_seg(uint64_t* io_cur, uint64_t raw_bytes, uint64_t* out_off, uint64_t* out_bytes) {
    *out_off   = *io_cur;
    *out_bytes = raw_bytes;
    if (raw_bytes == 0ULL) return 0;
    uint64_t aligned = 0ULL;
    if (scar_checked_align_pow2_u64(raw_bytes, 64ULL, &aligned) != 0) return -1;
    return scar_checked_add_u64(io_cur, aligned);
}

static int qw4_state_compute_layer_layout(
    uint32_t layer_flags,
    uint32_t dn_num_v_heads,
    uint32_t dn_k_dim,
    uint32_t dn_v_dim,
    uint32_t dn_conv_k,
    uint32_t dn_qkv_total,
    uint32_t qsa_kv_out,
    uint32_t qsa_n_kv,
    uint32_t qsa_sub_d,
    uint32_t ring_len,
    uint32_t persisted_ring_slots,
    uint32_t num_ring_banks,
    uint32_t state_flags,
    uint32_t biorth_slots,
    uint32_t biorth_buckets,
    uint32_t sink_len,
    uint32_t ple_conv_ring_len,
    uint32_t ple_proj_rows,
    ScarQw4StateLayerLayout* out_lay
) {
    if (out_lay == NULL) return -1;
    memset(out_lay, 0, sizeof(*out_lay));
    if ((layer_flags & ~SCAR_QW4_STATE_LAYER_KNOWN_MASK) != 0u) return -1;
    ScarQw4StateLayerLayout lay;
    memset(&lay, 0, sizeof(lay));
    uint64_t cur = 0ULL;

    if ((layer_flags & SCAR_QW4_STATE_LAYER_DN) != 0u) {
        if (dn_num_v_heads == 0u || dn_k_dim == 0u || dn_v_dim == 0u || dn_k_dim != dn_v_dim) return -1;
        uint64_t conv_b = 0ULL, s_b = 0ULL;
        if (dn_conv_k > 0u) {
            if (dn_qkv_total == 0u || scar_checked_mul3_u64((uint64_t)dn_conv_k, (uint64_t)dn_qkv_total, 4ULL, &conv_b) != 0) return -1;
        }
        uint64_t s_el = 0ULL;
        if (scar_checked_mul3_u64((uint64_t)dn_num_v_heads, (uint64_t)dn_k_dim, (uint64_t)dn_v_dim, &s_el) != 0 ||
            scar_checked_mul_u64(s_el, 4ULL, &s_b) != 0) {
            return -1;
        }
        if (qw4_state_add_aligned_seg(&cur, conv_b, &lay.dn_conv_off,  &lay.dn_conv_bytes)  != 0 ||
            qw4_state_add_aligned_seg(&cur, s_b,    &lay.dn_state_off, &lay.dn_state_bytes) != 0) {
            return -1;
        }
    }

    if ((layer_flags & SCAR_QW4_STATE_LAYER_SCACHE) != 0u) {
        if (qsa_kv_out == 0u || qsa_n_kv == 0u || qsa_sub_d == 0u || (qsa_kv_out % qsa_n_kv) != 0u ||
            ring_len < SCAR_QW4_MIN_RING_LEN || ring_len > SCAR_QW4_MAX_RING_LEN ||
            persisted_ring_slots < SCAR_QW4_MIN_RING_LEN || persisted_ring_slots > ring_len ||
            num_ring_banks == 0u || num_ring_banks > SCAR_QW4_MAX_RING_BANKS ||
            !scar_core_qw4_biorth_geom_valid(biorth_slots, biorth_buckets, SCAR_QW4_MAX_BIORTH_TOTAL_SLOTS) ||
            sink_len > SCAR_QW4_MAX_SINK_LEN || sink_len > ring_len) {
            return -1;
        }
        const int is_fp16   = ((state_flags & SCAR_QW4_STATE_FLAG_RING_FP16) != 0u) ? 1 : 0;
        const int is_el     = ((state_flags & SCAR_QW4_STATE_FLAG_RING_ELASTIC) != 0u) ? 1 : 0;
        const int has_tag   = ((state_flags & SCAR_QW4_STATE_FLAG_HAS_RING_TAG) != 0u) ? 1 : 0;
        const int is_bfp16  = ((state_flags & SCAR_QW4_STATE_FLAG_BIORTH_FP16) != 0u) ? 1 : 0;
        const int has_birth = scar_core_qw4_ring_aux_has_birth(num_ring_banks, is_el);
        const uint64_t rk_elem_b = is_fp16  ? 2ULL : 4ULL;
        const uint64_t bk_elem_b = is_bfp16 ? 2ULL : 4ULL;
        uint64_t wf_b = 0ULL, rg_b = 0ULL, ra_b = 0ULL, sk_b = 0ULL, bo_b = 0ULL, bs_b = 0ULL, nk_b = 0ULL;
        uint64_t rb_b = 0ULL, bst_b = 0ULL, rt_b = 0ULL, rke_b = 0ULL, bke_b = 0ULL;
        if (scar_checked_mul3_u64((uint64_t)qsa_kv_out,           (uint64_t)qsa_sub_d,    4ULL,      &wf_b) != 0 ||
            scar_checked_mul3_u64((uint64_t)persisted_ring_slots, (uint64_t)qsa_kv_out,   rk_elem_b, &rg_b) != 0 ||
            scar_checked_mul3_u64((uint64_t)qsa_n_kv,             (uint64_t)persisted_ring_slots, 4ULL, &ra_b) != 0 ||
            scar_checked_mul3_u64((uint64_t)sink_len,             (uint64_t)qsa_kv_out,   4ULL,      &sk_b) != 0 ||
            scar_checked_mul3_u64((uint64_t)biorth_slots,         (uint64_t)qsa_kv_out,   bk_elem_b, &bo_b) != 0 ||
            scar_checked_mul3_u64((uint64_t)qsa_n_kv,             (uint64_t)biorth_slots, 4ULL,      &bs_b) != 0 ||
            scar_checked_mul3_u64((uint64_t)qsa_n_kv,             (uint64_t)biorth_buckets, 4ULL,    &nk_b) != 0) {
            return -1;
        }
        if (has_birth) {
            if (scar_checked_mul_u64((uint64_t)persisted_ring_slots, 4ULL, &rb_b) != 0) return -1;
        }
        if (num_ring_banks >= 2u) {
            if (scar_checked_mul3_u64((uint64_t)num_ring_banks, (uint64_t)SCAR_QW4_SC_META_BANK_WORDS, 4ULL, &bst_b) != 0) {
                return -1;
            }
        }
        if (has_tag) {
            if (scar_checked_mul_u64((uint64_t)persisted_ring_slots, 4ULL, &rt_b) != 0) return -1;
        }
        if (is_fp16) {
            if (scar_checked_mul3_u64((uint64_t)qsa_n_kv, (uint64_t)persisted_ring_slots, 4ULL, &rke_b) != 0) return -1;
        }
        if (is_bfp16) {
            bke_b = bs_b;
        }
        if (qw4_state_add_aligned_seg(&cur, wf_b,  &lay.sc_wfast_off,  &lay.sc_wfast_bytes)  != 0 ||
            qw4_state_add_aligned_seg(&cur, rg_b,  &lay.sc_rk_off,     &lay.sc_rk_bytes)     != 0 ||
            qw4_state_add_aligned_seg(&cur, rg_b,  &lay.sc_rv_off,     &lay.sc_rv_bytes)     != 0 ||
            qw4_state_add_aligned_seg(&cur, ra_b,  &lay.sc_ra_off,     &lay.sc_ra_bytes)     != 0 ||
            qw4_state_add_aligned_seg(&cur, sk_b,  &lay.sc_sk_off,     &lay.sc_sk_bytes)     != 0 ||
            qw4_state_add_aligned_seg(&cur, sk_b,  &lay.sc_sv_off,     &lay.sc_sv_bytes)     != 0 ||
            qw4_state_add_aligned_seg(&cur, bo_b,  &lay.sc_bk_off,     &lay.sc_bk_bytes)     != 0 ||
            qw4_state_add_aligned_seg(&cur, bs_b,  &lay.sc_bknorm_off, &lay.sc_bknorm_bytes) != 0 ||
            qw4_state_add_aligned_seg(&cur, bo_b,  &lay.sc_bv_off,     &lay.sc_bv_bytes)     != 0 ||
            qw4_state_add_aligned_seg(&cur, bs_b,  &lay.sc_bsal_off,   &lay.sc_bsal_bytes)   != 0 ||
            qw4_state_add_aligned_seg(&cur, bs_b,  &lay.sc_bbirth_off, &lay.sc_bbirth_bytes) != 0 ||
            qw4_state_add_aligned_seg(&cur, bs_b,  &lay.sc_buloo_off,  &lay.sc_buloo_bytes)  != 0 ||
            qw4_state_add_aligned_seg(&cur, bs_b,  &lay.sc_battn_off,  &lay.sc_battn_bytes)  != 0 ||
            qw4_state_add_aligned_seg(&cur, nk_b,  &lay.sc_bcnt_off,   &lay.sc_bcnt_bytes)   != 0 ||
            qw4_state_add_aligned_seg(&cur, nk_b,  &lay.sc_sema_off,   &lay.sc_sema_bytes)   != 0 ||
            qw4_state_add_aligned_seg(&cur, rb_b,  &lay.sc_rbirth_off, &lay.sc_rbirth_bytes) != 0 ||
            qw4_state_add_aligned_seg(&cur, bst_b, &lay.sc_bstate_off, &lay.sc_bstate_bytes) != 0 ||
            qw4_state_add_aligned_seg(&cur, rt_b,  &lay.sc_rtag_off,   &lay.sc_rtag_bytes)   != 0 ||
            qw4_state_add_aligned_seg(&cur, rke_b, &lay.sc_rkvexp_off, &lay.sc_rkvexp_bytes) != 0 ||
            qw4_state_add_aligned_seg(&cur, bke_b, &lay.sc_bkvexp_off, &lay.sc_bkvexp_bytes) != 0) {
            return -1;
        }
    }

    if ((layer_flags & SCAR_QW4_STATE_LAYER_PLE) != 0u) {
        if (ple_conv_ring_len == 0u || ple_proj_rows == 0u) return -1;
        uint64_t ple_b = 0ULL;
        if (scar_checked_mul3_u64((uint64_t)ple_conv_ring_len, (uint64_t)ple_proj_rows, 4ULL, &ple_b) != 0 ||
            qw4_state_add_aligned_seg(&cur, ple_b, &lay.ple_conv_off, &lay.ple_conv_bytes) != 0) {
            return -1;
        }
    }

    lay.total_layer_bytes = cur;
    *out_lay = lay;
    return 0;
}

int scar_qw4_state_calc_layer_layout(
    const ScarQw4StateHeaderV1* hdr,
    const ScarQw4StateLayerDescV1* ld,
    ScarQw4StateLayerLayout* out_lay
) {
    if (out_lay != NULL) memset(out_lay, 0, sizeof(*out_lay));
    if (hdr == NULL || ld == NULL || out_lay == NULL) return -1;
    if (memcmp(hdr->magic, SCAR_QW4_STATE_MAGIC, 8u) != 0) return -1;
    if (hdr->version != SCAR_QW4_STATE_VERSION_V2 ||
        (hdr->flags & SCAR_QW4_STATE_FLAG_BIORTH_SLIM) == 0u) {
        return -1;
    }
    if (hdr->ring_len < SCAR_QW4_MIN_RING_LEN || hdr->ring_len > SCAR_QW4_MAX_RING_LEN ||
        hdr->biorth_slots < SCAR_QW4_MIN_BIORTH_SLOTS ||
        hdr->biorth_slots > SCAR_QW4_MAX_BIORTH_TOTAL_SLOTS ||
        hdr->sink_len > SCAR_QW4_MAX_SINK_LEN || hdr->sink_len > hdr->ring_len) {
        return -1;
    }
    if ((hdr->flags & ~SCAR_QW4_STATE_FLAG_V2_ACTIVE_MASK) != 0u) return -1;

    if ((uint64_t)hdr->reserved[1] != SCAR_QW4_STATE_DESCS_OFFSET) return -1;
    const uint32_t nb   = scar_qw4_state_v2_num_banks(hdr->reserved[0]);
    const uint32_t pers = scar_qw4_state_v2_persisted_slots(hdr->reserved[0]);
    const uint32_t kb   = scar_qw4_state_v2_biorth_buckets(hdr->reserved[0]);
    const int is_el   = ((hdr->flags & SCAR_QW4_STATE_FLAG_RING_ELASTIC) != 0u) ? 1 : 0;
    const int has_tag = ((hdr->flags & SCAR_QW4_STATE_FLAG_HAS_RING_TAG) != 0u) ? 1 : 0;
    if (nb == 0u || nb > SCAR_QW4_MAX_RING_BANKS) return -1;
    if (!scar_core_qw4_biorth_geom_valid(hdr->biorth_slots, kb, SCAR_QW4_MAX_BIORTH_TOTAL_SLOTS)) return -1;
    if (pers < SCAR_QW4_MIN_RING_LEN || pers > hdr->ring_len) return -1;
    if (nb == 1u) {
        if (has_tag || pers != hdr->ring_len) return -1;
        if (is_el && hdr->ring_len < SCAR_QW4_ELASTIC_MIN_CAP) return -1;
    } else {
        const uint32_t eph = hdr->ring_len - pers;
        if (eph > 0u && eph < SCAR_QW4_MIN_RING_LEN) return -1;
        const uint32_t max_eph_banks = eph / SCAR_QW4_MIN_RING_LEN;
        uint32_t min_pers_banks = (nb > max_eph_banks) ? (nb - max_eph_banks) : 1u;
        if (has_tag && min_pers_banks < 2u) min_pers_banks = 2u;
        if (eph > 0u && min_pers_banks + 1u > nb) return -1;
        uint32_t min_b0 = (hdr->sink_len > SCAR_QW4_MIN_RING_LEN) ? hdr->sink_len : SCAR_QW4_MIN_RING_LEN;
        if (is_el && eph < SCAR_QW4_ELASTIC_MIN_CAP && min_b0 < SCAR_QW4_ELASTIC_MIN_CAP) min_b0 = SCAR_QW4_ELASTIC_MIN_CAP;
        if (pers < min_b0 + (min_pers_banks - 1u) * SCAR_QW4_MIN_RING_LEN) return -1;
    }
    if (ld->reserved0 != 0u || ld->reserved[0] != 0ULL || ld->reserved[1] != 0ULL ||
        ld->reserved[2] != 0ULL || ld->reserved[3] != 0ULL ||
        (ld->payload_offset & 63ULL) != 0ULL || (ld->payload_bytes & 63ULL) != 0ULL) {
        return -1;
    }
    if ((ld->layer_flags & SCAR_QW4_STATE_LAYER_SCACHE) != 0u) {
        if (ld->qsa_n_kv == 0u || ld->qsa_hd == 0u || ld->qsa_hd > SCAR_QW4_MAX_HEAD_DIM ||
            (ld->qsa_kv_out % ld->qsa_n_kv) != 0u ||
            ld->qsa_hd != (ld->qsa_kv_out / ld->qsa_n_kv)) {
            return -1;
        }
    }
    ScarQw4StateLayerLayout lay;
    if (qw4_state_compute_layer_layout(
            ld->layer_flags, ld->dn_num_v_heads, ld->dn_k_dim, ld->dn_v_dim, ld->dn_conv_k, ld->dn_qkv_total,
            ld->qsa_kv_out, ld->qsa_n_kv, ld->qsa_sub_d,
            hdr->ring_len, pers, nb, hdr->flags, hdr->biorth_slots, kb, hdr->sink_len,
            ld->ple_conv_ring_len, ld->ple_proj_rows, &lay) != 0) {
        return -1;
    }
    if (ld->payload_bytes != 0ULL && ld->payload_bytes != lay.total_layer_bytes) return -1;
    *out_lay = lay;
    return 0;
}

static uint32_t qw4_state_layer_flags_from_bind(const ScarQw4StateLayerBind* lb) {
    uint32_t f = 0u;
    if (lb->has_deltanet != 0u) f |= SCAR_QW4_STATE_LAYER_DN;
    if (lb->has_scache   != 0u) f |= SCAR_QW4_STATE_LAYER_SCACHE;
    if (lb->has_ple_conv != 0u && lb->ple_conv_ring != NULL && lb->ple_conv_ring_len > 0u) {
        f |= SCAR_QW4_STATE_LAYER_PLE;
    }
    return f;
}

static void qw4_state_fnv_feed_u32(uint64_t* h, uint32_t v) {
    uint8_t b[4];
    scar_st_u32(b, v);
    for (size_t i = 0u; i < 4u; ++i) {
        *h ^= (uint64_t)b[i];
        *h *= 1099511628211ULL;
    }
}

static void qw4_state_fnv_feed_u64(uint64_t* h, uint64_t v) {
    qw4_state_fnv_feed_u32(h, (uint32_t)(v & 0xFFFFFFFFULL));
    qw4_state_fnv_feed_u32(h, (uint32_t)(v >> 32));
}

uint64_t scar_qw4_state_compute_geom_hash(const ScarQw4StateEngineBind* eb) {
    if (eb == NULL || eb->layers == NULL || eb->num_layers == 0u) return 0ULL;
    uint64_t h = scar_hash_bytes_fnv1a64((const uint8_t*)"SCARQW4S_GEOM_V1", 16u);
    qw4_state_fnv_feed_u32(&h, eb->qw4_hdr_crc32);
    qw4_state_fnv_feed_u32(&h, eb->qw4_payload_crc32);
    qw4_state_fnv_feed_u64(&h, eb->qw4_total_bytes);
    qw4_state_fnv_feed_u32(&h, eb->qw4_num_descriptors);
    qw4_state_fnv_feed_u32(&h, eb->d_model);
    qw4_state_fnv_feed_u32(&h, eb->num_layers);
    qw4_state_fnv_feed_u32(&h, eb->vocab_size);
    qw4_state_fnv_feed_u32(&h, eb->num_experts);
    qw4_state_fnv_feed_u32(&h, eb->moe_top_k);
    qw4_state_fnv_feed_u32(&h, eb->hc_count);
    qw4_state_fnv_feed_u32(&h, eb->has_final_hc);
    qw4_state_fnv_feed_u32(&h, eb->deltanet_layers);
    qw4_state_fnv_feed_u32(&h, eb->scache_layers);
    qw4_state_fnv_feed_u32(&h, eb->has_engram ? 1u : 0u);
    qw4_state_fnv_feed_u32(&h, eb->ple_pad_id);
    if (eb->has_engram) {
        qw4_state_fnv_feed_u32(&h, eb->eng_hdr_crc32);
        qw4_state_fnv_feed_u32(&h, eb->eng_payload_crc32);
    }
    qw4_state_fnv_feed_u64(&h, eb->uscar_fingerprint);
    qw4_state_fnv_feed_u32(&h, eb->ring_len);
    qw4_state_fnv_feed_u32(&h, eb->biorth_slots);
    qw4_state_fnv_feed_u32(&h, eb->sink_len);
    qw4_state_fnv_feed_u32(&h, eb->so2_phase_dim);
    qw4_state_fnv_feed_u32(&h, scar_f32_to_bits(eb->so2_base_freq));
    qw4_state_fnv_feed_u32(&h, scar_f32_to_bits(eb->scache_ring_beta));
    qw4_state_fnv_feed_u32(&h, scar_f32_to_bits(eb->sal_decay));
    qw4_state_fnv_feed_u32(&h, scar_f32_to_bits(eb->surp_thresh));

    for (uint32_t l = 0u; l < eb->num_layers; ++l) {
        const ScarQw4StateLayerBind* lb = &eb->layers[l];
        uint32_t lf = qw4_state_layer_flags_from_bind(lb);
        qw4_state_fnv_feed_u32(&h, l);
        qw4_state_fnv_feed_u32(&h, lf);
        if ((lf & SCAR_QW4_STATE_LAYER_DN) != 0u) {
            qw4_state_fnv_feed_u32(&h, lb->dn_num_v_heads);
            qw4_state_fnv_feed_u32(&h, lb->dn_k_dim);
            qw4_state_fnv_feed_u32(&h, lb->dn_v_dim);
            qw4_state_fnv_feed_u32(&h, lb->dn_conv_k);
            qw4_state_fnv_feed_u32(&h, lb->dn_qkv_total);
        }
        if ((lf & SCAR_QW4_STATE_LAYER_SCACHE) != 0u) {
            qw4_state_fnv_feed_u32(&h, lb->qsa_kv_out);
            qw4_state_fnv_feed_u32(&h, lb->qsa_n_kv);
            qw4_state_fnv_feed_u32(&h, lb->qsa_hd);
            qw4_state_fnv_feed_u32(&h, lb->qsa_sub_d);
        }
        if ((lf & SCAR_QW4_STATE_LAYER_PLE) != 0u) {
            qw4_state_fnv_feed_u32(&h, lb->ple_conv_ring_len);
            qw4_state_fnv_feed_u32(&h, lb->ple_proj_rows);
        }
    }
    if (eb->num_ring_banks >= 2u || eb->biorth_buckets > 1u || eb->state_v2_flags != 0u) {
        const uint32_t nb = (eb->num_ring_banks > 0u) ? eb->num_ring_banks : 1u;
        const uint32_t kb = (eb->biorth_buckets > 0u) ? eb->biorth_buckets : 1u;
        qw4_state_fnv_feed_u32(&h, 0x53435632u); /* "SCV2" */
        qw4_state_fnv_feed_u32(&h, nb);
        qw4_state_fnv_feed_u32(&h, kb);
        qw4_state_fnv_feed_u32(&h, eb->state_v2_flags);
        for (uint32_t b = 0u; b < nb && b < SCAR_QW4_MAX_RING_BANKS; ++b) {
            qw4_state_fnv_feed_u32(&h, eb->ring_banks[b].offset);
            qw4_state_fnv_feed_u32(&h, eb->ring_banks[b].cap);
            qw4_state_fnv_feed_u32(&h, eb->ring_banks[b].policy_flags);
            qw4_state_fnv_feed_u32(&h, eb->ring_banks[b].pad0);
        }
    }
    return h;
}

size_t scar_qw4_state_calc_total_bytes(const ScarQw4StateEngineBind* eb) {
    if (eb == NULL || eb->layers == NULL ||
        eb->d_model < 64u || (eb->d_model & 63u) != 0u || eb->d_model > SCAR_QW4_MAX_DIM ||
        eb->num_layers == 0u || eb->num_layers > SCAR_QW4_MAX_LAYERS ||
        eb->num_experts > SCAR_QW4_MAX_EXPERTS) {
        return 0u;
    }
    uint32_t nb = 1u, kb = 1u, persisted_slots = 0u;
    uint64_t cur = 0ULL;
    if (qw4_state_resolve_bind_v2(eb, &nb, &kb, &persisted_slots, &cur) != 0) return 0u;
    uint64_t descs_b = 0ULL;
    if (scar_checked_mul_u64((uint64_t)eb->num_layers, (uint64_t)sizeof(ScarQw4StateLayerDescV1), &descs_b) != 0) {
        return 0u;
    }
    if (scar_checked_add_u64(&cur, descs_b) != 0) return 0u;
    for (uint32_t l = 0u; l < eb->num_layers; ++l) {
        const ScarQw4StateLayerBind* lb = &eb->layers[l];
        uint32_t lf = qw4_state_layer_flags_from_bind(lb);
        ScarQw4StateLayerLayout lay;
        if (qw4_state_compute_layer_layout(
                lf, lb->dn_num_v_heads, lb->dn_k_dim, lb->dn_v_dim, lb->dn_conv_k, lb->dn_qkv_total,
                lb->qsa_kv_out, lb->qsa_n_kv, lb->qsa_sub_d,
                eb->ring_len, persisted_slots, nb, eb->state_v2_flags, eb->biorth_slots, kb, eb->sink_len,
                lb->ple_conv_ring_len, lb->ple_proj_rows, &lay) != 0) {
            return 0u;
        }
        if (scar_checked_add_u64(&cur, lay.total_layer_bytes) != 0) return 0u;
    }
    if (!scar_u64_fits_size_t(cur)) return 0u;
    return (size_t)cur;
}

static int qw4_state_validate_f32_slice(const uint8_t* p, uint64_t nbytes, int check_range, float min_v, float max_v) {
    if ((nbytes & 3ULL) != 0ULL) return -1;
    uint64_t n = nbytes >> 2;
    for (uint64_t i = 0ULL; i < n; ++i) {
        float v = scar_bits_to_f32(scar_ld_le32(p + (size_t)(i * 4ULL)));
        if (!scar_isfinite_f32(v)) return -1;
        if (check_range && (v < min_v || v > max_v)) return -1;
    }
    return 0;
}

static int qw4_state_validate_u32_max(const uint8_t* p, uint64_t nbytes, uint32_t max_v) {
    if ((nbytes & 3ULL) != 0ULL) return -1;
    uint64_t n = nbytes >> 2;
    for (uint64_t i = 0ULL; i < n; ++i) {
        uint32_t v = scar_ld_le32(p + (size_t)(i * 4ULL));
        if (v > max_v) return -1;
    }
    return 0;
}

static int qw4_state_check_causal_invariants(
    const ScarQw4StateHeaderV1* hdr,
    const ScarQw4StateLayerDescV1* ld,
    uint32_t num_ring_banks
) {
    if (hdr->step_idx > SCAR_QW4_STATE_MAX_STEP_IDX) return -1;
    if ((ld->layer_flags & SCAR_QW4_STATE_LAYER_DN) != 0u) {
        if (ld->dn_conv_k > 0u) {
            if (ld->dn_conv_pos != (uint32_t)(hdr->step_idx % (uint64_t)ld->dn_conv_k)) return -1;
        } else if (ld->dn_conv_pos != 0u) {
            return -1;
        }
    }
    if ((ld->layer_flags & SCAR_QW4_STATE_LAYER_SCACHE) != 0u && num_ring_banks <= 1u) {
        uint64_t rl = (uint64_t)hdr->ring_len;
        uint64_t sl = (uint64_t)hdr->sink_len;
        uint32_t exp_rpos  = (uint32_t)(hdr->step_idx % rl);
        uint32_t exp_rval  = (hdr->step_idx < rl) ? (uint32_t)hdr->step_idx : hdr->ring_len;
        uint32_t exp_sink  = 0u;
        if (hdr->step_idx > rl) {
            uint64_t past = hdr->step_idx - rl;
            exp_sink = (past < sl) ? (uint32_t)past : hdr->sink_len;
        }
        uint32_t exp_evict = (hdr->step_idx > rl + sl) ? 1u : 0u;
        if (ld->sc_ring_pos   != exp_rpos ||
            ld->sc_ring_valid != exp_rval ||
            ld->sc_sink_count != exp_sink ||
            ld->sc_evicted    != exp_evict) {
            return -1;
        }
    }
    if ((ld->layer_flags & SCAR_QW4_STATE_LAYER_PLE) != 0u) {
        if (ld->ple_conv_ring_len == 0u ||
            ld->ple_conv_pos != (uint32_t)(hdr->step_idx % (uint64_t)ld->ple_conv_ring_len)) {
            return -1;
        }
    }
    return 0;
}

/* Wave 2H-2 DRY: Shared Law-1 validator for one 2^E-equilibrated FP16 (K, V) slot pair (Ring & Biorth). */
static int qw4_state_validate_fp16_kv_slot_pair(
    const uint8_t* k_slot,
    const uint8_t* v_slot,
    uint32_t hd,
    uint32_t pk_exp
) {
    int ke = scar_core_qw4_ring_fp16_unpack_k_exp(pk_exp);
    int ve = scar_core_qw4_ring_fp16_unpack_v_exp(pk_exp);
    if (ke < SCAR_QW4_RING_FP16_EXP_MIN || ke > SCAR_QW4_RING_FP16_EXP_MAX ||
        ve < SCAR_QW4_RING_FP16_EXP_MIN || ve > SCAR_QW4_RING_FP16_EXP_MAX) {
        return -1;
    }
    uint32_t max_k = scar_core_qw4_ring_fp16_max_abs_u16(ke);
    uint32_t max_v = scar_core_qw4_ring_fp16_max_abs_u16(ve);
    for (uint32_t c = 0u; c < hd; ++c) {
        uint16_t hk = scar_ld_le16(k_slot + (size_t)c * 2u);
        uint16_t hv = scar_ld_le16(v_slot + (size_t)c * 2u);
        if (((uint32_t)hk & 0x7FFFu) > max_k || ((uint32_t)hv & 0x7FFFu) > max_v) {
            return -1;
        }
    }
    return 0;
}

static int qw4_state_validate_layer_payload(
    const ScarQw4StateHeaderV1* hdr,
    const ScarQw4StateLayerDescV1* ld,
    const ScarQw4StateLayerLayout* lay,
    const uint8_t* layer_base,
    uint32_t num_ring_banks,
    uint32_t biorth_buckets,
    uint32_t persisted_slots,
    uint32_t min_promote_cap,
    uint32_t min_promote_evict_step,
    const ScarQw4RingBankSpec* banks_opt
) {
    if ((ld->layer_flags & SCAR_QW4_STATE_LAYER_DN) != 0u) {
        if (lay->dn_conv_bytes > 0ULL &&
            qw4_state_validate_f32_slice(layer_base + (size_t)lay->dn_conv_off, lay->dn_conv_bytes, 0, 0.0f, 0.0f) != 0) {
            return -1;
        }
        if (qw4_state_validate_f32_slice(layer_base + (size_t)lay->dn_state_off, lay->dn_state_bytes, 0, 0.0f, 0.0f) != 0) {
            return -1;
        }
    }
    if ((ld->layer_flags & SCAR_QW4_STATE_LAYER_SCACHE) != 0u) {
        const int is_fp16  = ((hdr->flags & SCAR_QW4_STATE_FLAG_RING_FP16) != 0u) ? 1 : 0;
        const int is_bfp16 = ((hdr->flags & SCAR_QW4_STATE_FLAG_BIORTH_FP16) != 0u) ? 1 : 0;
        const int is_el    = ((hdr->flags & SCAR_QW4_STATE_FLAG_RING_ELASTIC) != 0u) ? 1 : 0;
        const int has_tag  = ((hdr->flags & SCAR_QW4_STATE_FLAG_HAS_RING_TAG) != 0u) ? 1 : 0;
        if (qw4_state_validate_f32_slice(layer_base + (size_t)lay->sc_wfast_off, lay->sc_wfast_bytes, 0, 0.0f, 0.0f) != 0 ||
            qw4_state_validate_u32_max  (layer_base + (size_t)lay->sc_ra_off,    lay->sc_ra_bytes,    SCAR_QW4_STATE_MAX_ATTN_Q15) != 0) {
            return -1;
        }
        if (!is_fp16) {
            if (qw4_state_validate_f32_slice(layer_base + (size_t)lay->sc_rk_off, lay->sc_rk_bytes, 0, 0.0f, 0.0f) != 0 ||
                qw4_state_validate_f32_slice(layer_base + (size_t)lay->sc_rv_off, lay->sc_rv_bytes, 0, 0.0f, 0.0f) != 0) {
                return -1;
            }
        } else {
            if (lay->sc_rkvexp_bytes == 0ULL) return -1;
            const uint8_t* rk_p  = layer_base + (size_t)lay->sc_rk_off;
            const uint8_t* rv_p  = layer_base + (size_t)lay->sc_rv_off;
            const uint8_t* rke_p = layer_base + (size_t)lay->sc_rkvexp_off;
            for (uint32_t s = 0u; s < persisted_slots; ++s) {
                for (uint32_t hkv = 0u; hkv < ld->qsa_n_kv; ++hkv) {
                    uint32_t pk = scar_ld_le32(rke_p + ((size_t)hkv * (size_t)persisted_slots + (size_t)s) * 4u);
                    size_t base_e = (size_t)s * (size_t)ld->qsa_kv_out + (size_t)hkv * (size_t)ld->qsa_hd;
                    if (qw4_state_validate_fp16_kv_slot_pair(
                            rk_p + base_e * 2u, rv_p + base_e * 2u, ld->qsa_hd, pk) != 0) {
                        return -1;
                    }
                }
            }
            if (num_ring_banks <= 1u) {
                for (uint32_t hkv = 0u; hkv < ld->qsa_n_kv; ++hkv) {
                    for (uint32_t s = ld->sc_ring_valid; s < persisted_slots; ++s) {
                        if (scar_ld_le32(rke_p + ((size_t)hkv * (size_t)persisted_slots + (size_t)s) * 4u) != 0u) {
                            return -1;
                        }
                    }
                }
            }
        }
        if (lay->sc_sk_bytes > 0ULL) {
            if (qw4_state_validate_f32_slice(layer_base + (size_t)lay->sc_sk_off, lay->sc_sk_bytes, 0, 0.0f, 0.0f) != 0 ||
                qw4_state_validate_f32_slice(layer_base + (size_t)lay->sc_sv_off, lay->sc_sv_bytes, 0, 0.0f, 0.0f) != 0) {
                return -1;
            }
        }
        if (!is_bfp16) {
            if (qw4_state_validate_f32_slice(layer_base + (size_t)lay->sc_bk_off, lay->sc_bk_bytes, 0, 0.0f, 0.0f) != 0 ||
                qw4_state_validate_f32_slice(layer_base + (size_t)lay->sc_bv_off, lay->sc_bv_bytes, 0, 0.0f, 0.0f) != 0) {
                return -1;
            }
        } else if (lay->sc_bkvexp_bytes == 0ULL) {
            return -1;
        }
        if (qw4_state_validate_f32_slice(layer_base + (size_t)lay->sc_bsal_off,  lay->sc_bsal_bytes,  1, 0.0f, SCAR_QW4_BIORTH_SAL_CAP_F32) != 0 ||
            qw4_state_validate_f32_slice(layer_base + (size_t)lay->sc_buloo_off, lay->sc_buloo_bytes, 1, 0.0f, 1.0f) != 0 ||
            qw4_state_validate_u32_max  (layer_base + (size_t)lay->sc_battn_off, lay->sc_battn_bytes, SCAR_QW4_STATE_MAX_ATTN_Q15) != 0 ||
            qw4_state_validate_f32_slice(layer_base + (size_t)lay->sc_sema_off,  lay->sc_sema_bytes,  1, 0.0f, SCAR_QW4_BIORTH_SAL_CAP_F32) != 0) {
            return -1;
        }
        if (num_ring_banks == 1u && is_el) {
            if (lay->sc_rbirth_bytes != (uint64_t)persisted_slots * 4ULL) return -1;
            const uint8_t* rbi_p = layer_base + (size_t)lay->sc_rbirth_off;
            const uint32_t rval  = ld->sc_ring_valid;
            if (rval < hdr->ring_len) {
                for (uint32_t s = 0u; s < rval; ++s) {
                    if (scar_ld_le32(rbi_p + (size_t)s * 4u) != s) return -1;
                }
            } else if (ld->sc_evicted == 0u) {
                /* Sinks still filling (or just filled ring_len steps): elastic eviction has never fired, so exact FIFO holds! */
                const uint32_t rpos = ld->sc_ring_pos;
                for (uint32_t t = 0u; t < hdr->ring_len; ++t) {
                    uint32_t s = rpos + t;
                    if (s >= hdr->ring_len) s -= hdr->ring_len;
                    uint32_t exp_rb = (uint32_t)(hdr->step_idx - (uint64_t)hdr->ring_len + (uint64_t)t);
                    if (scar_ld_le32(rbi_p + (size_t)s * 4u) != exp_rb) return -1;
                }
            } else {
                uint32_t sorted_rb[SCAR_QW4_MAX_RING_LEN];
                if (qw4_state_load_sorted_unique_births(rbi_p, 0u, hdr->ring_len, hdr->step_idx, sorted_rb) != 0 ||
                    sorted_rb[0] < ld->sc_sink_count) {
                    return -1;
                }
                const uint32_t tail_len = scar_core_qw4_elastic_tail_len(hdr->ring_len);
                for (uint32_t j = 0u; j < tail_len; ++j) {
                    uint32_t exp_rb = (uint32_t)(hdr->step_idx - (uint64_t)tail_len + (uint64_t)j);
                    if (sorted_rb[hdr->ring_len - tail_len + j] != exp_rb) return -1;
                }
            }
            for (uint32_t j = rval; j < hdr->ring_len; ++j) {
                if (scar_ld_le32(rbi_p + (size_t)j * 4u) != 0u) return -1;
            }
        }
        if (num_ring_banks >= 2u) {
            if (banks_opt == NULL || lay->sc_rbirth_bytes == 0ULL || lay->sc_bstate_bytes == 0ULL) return -1;
            if (has_tag && lay->sc_rtag_bytes == 0ULL) return -1;
            const uint8_t* bst_p = layer_base + (size_t)lay->sc_bstate_off;
            const uint8_t* rbi_p = layer_base + (size_t)lay->sc_rbirth_off;
            const uint8_t* rtg_p = has_tag ? (layer_base + (size_t)lay->sc_rtag_off) : NULL;
            const uint8_t* rke_p = is_fp16 ? (layer_base + (size_t)lay->sc_rkvexp_off) : NULL;
            uint64_t sum_wc = 0ULL;
            uint32_t exp_evict_min = 0u;
            uint32_t b0_rpos = 0u, b0_rval = 0u, b0_wc = 0u;
            uint32_t bank_rpos[SCAR_QW4_MAX_RING_BANKS];
            uint32_t bank_rval[SCAR_QW4_MAX_RING_BANKS];
            uint32_t bank_wc[SCAR_QW4_MAX_RING_BANKS];
            /* Pass 1: validate per-bank counters & accumulate total sum_wc across all persisted banks */
            for (uint32_t b = 0u; b < num_ring_banks; ++b) {
                const ScarQw4RingBankSpec* bs = &banks_opt[b];
                uint32_t rpos  = scar_ld_le32(bst_p + ((size_t)b * SCAR_QW4_SC_META_BANK_WORDS + SCAR_QW4_SC_META_BANK_RPOS_OFF) * 4u);
                uint32_t rval  = scar_ld_le32(bst_p + ((size_t)b * SCAR_QW4_SC_META_BANK_WORDS + SCAR_QW4_SC_META_BANK_RVAL_OFF) * 4u);
                uint32_t wc    = scar_ld_le32(bst_p + ((size_t)b * SCAR_QW4_SC_META_BANK_WORDS + SCAR_QW4_SC_META_BANK_WC_OFF)   * 4u);
                uint32_t bfl   = scar_ld_le32(bst_p + ((size_t)b * SCAR_QW4_SC_META_BANK_WORDS + SCAR_QW4_SC_META_BANK_FLAGS_OFF) * 4u);
                if (bfl != 0u) return -1;
                bank_rpos[b] = rpos;
                bank_rval[b] = rval;
                bank_wc[b]   = wc;
                if ((bs->policy_flags & SCAR_QW4_BANK_EPHEMERAL) != 0u) {
                    if (rpos != 0u || rval != 0u || wc != 0u) return -1;
                } else {
                    if ((uint64_t)wc > hdr->step_idx) return -1;
                    if ((bs->policy_flags & SCAR_QW4_BANK_FREEZE_ONCE) != 0u && wc > bs->cap) return -1;
                    uint32_t exp_rp = wc % bs->cap;
                    uint32_t exp_rv = (wc < bs->cap) ? wc : bs->cap;
                    if (rpos != exp_rp || rval != exp_rv) return -1;
                    if (scar_checked_add_u64(&sum_wc, (uint64_t)wc) != 0 || sum_wc > hdr->step_idx) return -1;
                    if (b == 0u) { b0_rpos = rpos; b0_rval = rval; b0_wc = wc; }
                    if ((bs->policy_flags & SCAR_QW4_BANK_PROMOTE) != 0u) {
                        uint64_t thr = (uint64_t)bs->cap + ((b == 0u) ? (uint64_t)hdr->sink_len : 0ULL);
                        if ((uint64_t)wc > thr) exp_evict_min = 1u;
                    }
                    if (bs->offset > persisted_slots || bs->cap > persisted_slots - bs->offset) return -1;
                }
            }
            /* Pass 2: validate per-bank ring_birth, ring_tag & ring_kv_exp using full sum_wc */
            for (uint32_t b = 0u; b < num_ring_banks; ++b) {
                const ScarQw4RingBankSpec* bs = &banks_opt[b];
                if ((bs->policy_flags & SCAR_QW4_BANK_EPHEMERAL) != 0u) continue;
                const uint32_t rpos = bank_rpos[b];
                const uint32_t rval = bank_rval[b];
                const uint32_t wc   = bank_wc[b];
                if (rval > 0u) {
                    const int elastic_active =
                        ((bs->policy_flags & SCAR_QW4_BANK_ELASTIC) != 0u &&
                         rval == bs->cap &&
                         ld->sc_sink_count >= hdr->sink_len &&
                         ld->sc_evicted != 0u &&
                         ((uint64_t)wc > (uint64_t)bs->cap + (uint64_t)hdr->sink_len ||
                          (sum_wc < hdr->step_idx && wc > bs->cap))) ? 1 : 0;
                    if (elastic_active) {
                        uint32_t sorted_rb[SCAR_QW4_MAX_RING_LEN];
                        if (qw4_state_load_sorted_unique_births(rbi_p, bs->offset, bs->cap, hdr->step_idx, sorted_rb) != 0 ||
                            sorted_rb[0] < ld->sc_sink_count) {
                            return -1;
                        }
                        if ((uint64_t)wc == hdr->step_idx) {
                            const uint32_t tail_len = scar_core_qw4_elastic_tail_len(bs->cap);
                            for (uint32_t j = 0u; j < tail_len; ++j) {
                                uint32_t exp_rb = (uint32_t)(hdr->step_idx - (uint64_t)tail_len + (uint64_t)j);
                                if (sorted_rb[bs->cap - tail_len + j] != exp_rb) return -1;
                            }
                        }
                    } else {
                        /* Chronological FIFO monotonicity guarantees rb[oldest] + rval <= step_idx (inductive Law-1 closure) */
                        const uint32_t oldest = (rval < bs->cap) ? 0u : rpos;
                        uint32_t prev_rb = 0u;
                        for (uint32_t t = 0u; t < rval; ++t) {
                            uint32_t s = oldest + t;
                            if (s >= bs->cap) s -= bs->cap;
                            uint32_t rb = scar_ld_le32(rbi_p + (size_t)(bs->offset + s) * 4u);
                            if ((uint64_t)rb >= hdr->step_idx) return -1;
                            if (b == 0u && rb < ld->sc_sink_count) return -1;
                            if (t > 0u && rb <= prev_rb) return -1;
                            prev_rb = rb;
                        }
                    }
                }
                for (uint32_t j = rval; j < bs->cap; ++j) {
                    uint32_t gs = bs->offset + j;
                    if (scar_ld_le32(rbi_p + (size_t)gs * 4u) != 0u) return -1;
                    if (rtg_p != NULL && scar_ld_le32(rtg_p + (size_t)gs * 4u) != 0u) return -1;
                    if (rke_p != NULL) {
                        for (uint32_t hkv = 0u; hkv < ld->qsa_n_kv; ++hkv) {
                            if (scar_ld_le32(rke_p + ((size_t)hkv * (size_t)persisted_slots + (size_t)gs) * 4u) != 0u) {
                                return -1;
                            }
                        }
                    }
                }
                if (rtg_p != NULL && (bs->policy_flags & SCAR_QW4_BANK_SUPERSEDE) == 0u) {
                    for (uint32_t j = 0u; j < rval; ++j) {
                        if (scar_ld_le32(rtg_p + (size_t)(bs->offset + j) * 4u) != 0u) return -1;
                    }
                }
            }
            if (ld->sc_ring_pos != b0_rpos || ld->sc_ring_valid != b0_rval) return -1;
            const uint64_t cap0 = (uint64_t)banks_opt[0].cap;
            const uint32_t min_sink = ((uint64_t)b0_wc > cap0)
                ? (uint32_t)(((uint64_t)b0_wc - cap0 < (uint64_t)hdr->sink_len) ? ((uint64_t)b0_wc - cap0) : (uint64_t)hdr->sink_len)
                : 0u;
            const uint32_t max_sink = (hdr->step_idx > cap0)
                ? (uint32_t)((hdr->step_idx - cap0 < (uint64_t)hdr->sink_len) ? (hdr->step_idx - cap0) : (uint64_t)hdr->sink_len)
                : 0u;
            if (sum_wc == hdr->step_idx) {
                /* Exact zero-clear / zero-ephemeral accounting (always true for SCARQW4P v2) */
                if (ld->sc_sink_count != min_sink || ld->sc_evicted != exp_evict_min) return -1;
            } else {
                if (ld->sc_sink_count < min_sink || ld->sc_sink_count > max_sink) return -1;
                if (ld->sc_evicted > 1u) return -1;
                if (exp_evict_min != 0u && ld->sc_evicted == 0u) return -1;
                if (ld->sc_evicted != 0u && (min_promote_evict_step == 0u || hdr->step_idx <= (uint64_t)min_promote_evict_step)) return -1;
            }
        }
        const uint8_t* bcnt_p   = layer_base + (size_t)lay->sc_bcnt_off;
        const uint8_t* bbirth_p = layer_base + (size_t)lay->sc_bbirth_off;
        const uint8_t* bknorm_p = layer_base + (size_t)lay->sc_bknorm_off;
        const uint8_t* buloo_p  = layer_base + (size_t)lay->sc_buloo_off;
        const uint8_t* bk_p     = is_bfp16 ? (layer_base + (size_t)lay->sc_bk_off) : NULL;
        const uint8_t* bv_p     = is_bfp16 ? (layer_base + (size_t)lay->sc_bv_off) : NULL;
        const uint8_t* bke_p    = is_bfp16 ? (layer_base + (size_t)lay->sc_bkvexp_off) : NULL;
        const uint32_t b_sub    = hdr->biorth_slots / biorth_buckets;
        const uint64_t min_age_for_biorth = (uint64_t)min_promote_cap;
        for (uint32_t hkv = 0u; hkv < ld->qsa_n_kv; ++hkv) {
            for (uint32_t bk = 0u; bk < biorth_buckets; ++bk) {
                uint32_t bc = scar_ld_le32(bcnt_p + ((size_t)hkv * (size_t)biorth_buckets + (size_t)bk) * 4u);
                if (bc > b_sub) return -1;
                if (ld->sc_evicted == 0u && bc != 0u) return -1;
                if (min_age_for_biorth == 0ULL && bc != 0u) return -1;
                for (uint32_t m = 0u; m < bc; ++m) {
                    size_t sidx = (size_t)hkv * (size_t)hdr->biorth_slots + (size_t)bk * (size_t)b_sub + (size_t)m;
                    uint32_t bstep = scar_ld_le32(bbirth_p + sidx * 4u);
                    if ((uint64_t)bstep + min_age_for_biorth >= hdr->step_idx) return -1;
                    uint32_t pk = scar_ld_le32(bknorm_p + sidx * 4u);
                    if (pk == 0u || !scar_core_knorm_valid_u32(pk)) return -1;
                    if (is_bfp16) {
                        uint32_t bke = scar_ld_le32(bke_p + sidx * 4u);
                        if (qw4_state_validate_fp16_kv_slot_pair(
                                bk_p + sidx * (size_t)ld->qsa_hd * 2u,
                                bv_p + sidx * (size_t)ld->qsa_hd * 2u,
                                ld->qsa_hd, bke) != 0) {
                            return -1;
                        }
                    }
                }
                for (uint32_t m = bc; m < b_sub; ++m) {
                    size_t sidx = (size_t)hkv * (size_t)hdr->biorth_slots + (size_t)bk * (size_t)b_sub + (size_t)m;
                    if (scar_ld_le32(bknorm_p + sidx * 4u) != 0u) return -1;
                    if (scar_ld_le32(buloo_p  + sidx * 4u) != 0u) return -1;
                    if (is_bfp16) {
                        if (scar_ld_le32(bke_p + sidx * 4u) != 0u) return -1;
                        if (qw4_state_validate_fp16_kv_slot_pair(
                                bk_p + sidx * (size_t)ld->qsa_hd * 2u,
                                bv_p + sidx * (size_t)ld->qsa_hd * 2u,
                                ld->qsa_hd, 0u) != 0) {
                            return -1;
                        }
                    }
                }
            }
        }
    }
    if ((ld->layer_flags & SCAR_QW4_STATE_LAYER_PLE) != 0u) {
        if (qw4_state_validate_f32_slice(layer_base + (size_t)lay->ple_conv_off, lay->ple_conv_bytes, 0, 0.0f, 0.0f) != 0) {
            return -1;
        }
    }
    return 0;
}

int scar_qw4_state_validate_buf(
    const uint8_t* buf,
    size_t byte_len,
    int verify_crc,
    ScarQw4StateHeaderV1* out_hdr_opt
) {
    if (buf == NULL || byte_len < (size_t)SCAR_QW4_STATE_DESCS_OFFSET) return -1;
    ScarQw4StateHeaderV1 hdr;
    memcpy(&hdr, buf, sizeof(hdr));
    if (memcmp(hdr.magic, SCAR_QW4_STATE_MAGIC, 8u) != 0) return -1;
    if (hdr.version != SCAR_QW4_STATE_VERSION_V2) return -1;

    /* Law 1: verify hdr_crc32 immediately after magic/version before trusting header fields */
    uint32_t exp_hcrc = scar_crc32_compute(buf, offsetof(ScarQw4StateHeaderV1, hdr_crc32), 0u);
    if (hdr.hdr_crc32 != exp_hcrc) return -1;

    if ((hdr.flags & ~SCAR_QW4_STATE_FLAG_V2_ACTIVE_MASK) != 0u ||
        (hdr.flags & SCAR_QW4_STATE_FLAG_BIORTH_SLIM) == 0u) {
        return -1;
    }

    if (hdr.d_model < 64u || (hdr.d_model & 63u) != 0u || hdr.d_model > SCAR_QW4_MAX_DIM ||
        hdr.num_layers == 0u || hdr.num_layers > SCAR_QW4_MAX_LAYERS ||
        hdr.vocab_size == 0u || (hdr.hc_count != 1u && hdr.hc_count != 4u)) {
        return -1;
    }
    if (hdr.ring_len < SCAR_QW4_MIN_RING_LEN || hdr.ring_len > SCAR_QW4_MAX_RING_LEN ||
        hdr.biorth_slots < SCAR_QW4_MIN_BIORTH_SLOTS ||
        hdr.biorth_slots > SCAR_QW4_MAX_BIORTH_TOTAL_SLOTS ||
        hdr.sink_len > SCAR_QW4_MAX_SINK_LEN || hdr.sink_len > hdr.ring_len) {
        return -1;
    }
    if (hdr.step_idx > SCAR_QW4_STATE_MAX_STEP_IDX) return -1;
    if (hdr.recent_len > SCAR_QW4_RECENT_RING_CAP || hdr.recent_pos >= SCAR_QW4_RECENT_RING_CAP) return -1;
    if (hdr.recent_len < SCAR_QW4_RECENT_RING_CAP && hdr.recent_pos != hdr.recent_len) return -1;
    for (uint32_t i = 0u; i < 3u; ++i) {
        if (hdr.ple_tok_hist[i] >= hdr.vocab_size) return -1;
    }

    const uint32_t num_ring_banks = scar_qw4_state_v2_num_banks(hdr.reserved[0]);
    const uint32_t hdr_persisted  = scar_qw4_state_v2_persisted_slots(hdr.reserved[0]);
    const uint32_t biorth_buckets = scar_qw4_state_v2_biorth_buckets(hdr.reserved[0]);
    uint32_t persisted_slots        = hdr.ring_len;
    uint32_t min_promote_cap        = hdr.ring_len;
    uint32_t min_promote_evict_step = hdr.ring_len + hdr.sink_len;
    ScarQw4RingBankSpec banks[SCAR_QW4_MAX_RING_BANKS];
    memset(banks, 0, sizeof(banks));
    uint64_t exp_descs_off = SCAR_QW4_STATE_DESCS_OFFSET;

    const int is_el   = ((hdr.flags & SCAR_QW4_STATE_FLAG_RING_ELASTIC) != 0u) ? 1 : 0;
    const int has_tag = ((hdr.flags & SCAR_QW4_STATE_FLAG_HAS_RING_TAG) != 0u) ? 1 : 0;
    if (num_ring_banks == 0u || num_ring_banks > SCAR_QW4_MAX_RING_BANKS) return -1;
    if (!scar_core_qw4_biorth_geom_valid(hdr.biorth_slots, biorth_buckets, SCAR_QW4_MAX_BIORTH_TOTAL_SLOTS)) {
        return -1;
    }
    if (num_ring_banks == 1u && has_tag) return -1;
    if ((uint64_t)hdr.reserved[1] != SCAR_QW4_STATE_DESCS_OFFSET) return -1;
    uint64_t bspec_aligned = qw4_state_v2_bank_specs_aligned_bytes(num_ring_banks);
    if (bspec_aligned == 0ULL || scar_checked_add_u64(&exp_descs_off, bspec_aligned) != 0) return -1;
    if ((uint64_t)byte_len < exp_descs_off) return -1;
    uint64_t bspec_raw = (uint64_t)num_ring_banks * (uint64_t)sizeof(ScarQw4RingBankSpec);
    memcpy(banks, buf + (size_t)SCAR_QW4_STATE_DESCS_OFFSET, (size_t)bspec_raw);
    for (uint64_t p = bspec_raw; p < bspec_aligned; ++p) {
        if (buf[(size_t)(SCAR_QW4_STATE_DESCS_OFFSET + p)] != 0u) return -1;
    }
    if (scar_qw4_validate_ring_banks(banks, num_ring_banks, hdr.ring_len, hdr.sink_len,
                                     SCAR_QW4_BANK_ACTIVE_MASK,
                                     &persisted_slots, &min_promote_cap, &min_promote_evict_step) != 0) {
        return -1;
    }
    if (persisted_slots != hdr_persisted) return -1;
    const int any_el  = scar_qw4_banks_have_flag(banks, num_ring_banks, SCAR_QW4_BANK_ELASTIC);
    const int has_sup = scar_qw4_banks_have_supersede(banks, num_ring_banks);
    if (is_el != any_el || has_tag != has_sup) return -1;

    if (hdr.layer_descs_offset != exp_descs_off) return -1;
    uint64_t descs_bytes = 0ULL;
    if (scar_checked_mul_u64((uint64_t)hdr.num_layers, (uint64_t)sizeof(ScarQw4StateLayerDescV1), &descs_bytes) != 0) {
        return -1;
    }
    uint64_t exp_payload_off = exp_descs_off;
    if (scar_checked_add_u64(&exp_payload_off, descs_bytes) != 0) return -1;
    if (hdr.payload_offset != exp_payload_off) return -1;
    if ((hdr.total_bytes & 63ULL) != 0ULL || hdr.total_bytes < hdr.payload_offset ||
        hdr.total_bytes != (uint64_t)byte_len) {
        return -1;
    }

    /* Law-1 Phase A: verify ALL header regions, layer descriptors, bounds & global span disjointness
     * BEFORE payload CRC32 or reading layer payloads! */
    const size_t fixed_spans = 3u; /* recent_tokens + bank_specs + layer_descs */
    ScarSpan64* spans = (ScarSpan64*)malloc(((size_t)hdr.num_layers + fixed_spans) * sizeof(ScarSpan64));
    if (spans == NULL) return -1;
    size_t n_spans = 0u;
    spans[n_spans].lo = SCAR_QW4_STATE_RECENT_OFFSET;
    spans[n_spans].hi = SCAR_QW4_STATE_DESCS_OFFSET;
    n_spans++;
    spans[n_spans].lo = SCAR_QW4_STATE_DESCS_OFFSET;
    spans[n_spans].hi = hdr.layer_descs_offset;
    n_spans++;
    spans[n_spans].lo = hdr.layer_descs_offset;
    spans[n_spans].hi = hdr.payload_offset;
    n_spans++;

    uint32_t dn_cnt = 0u, sc_cnt = 0u;
    int rc = -1;

    for (uint32_t l = 0u; l < hdr.num_layers; ++l) {
        ScarQw4StateLayerDescV1 ld;
        memcpy(&ld, buf + (size_t)hdr.layer_descs_offset + (size_t)l * sizeof(ld), sizeof(ld));
        if (ld.layer_idx != l || (ld.layer_flags & ~SCAR_QW4_STATE_LAYER_KNOWN_MASK) != 0u) goto done;
        if (ld.reserved0 != 0u || ld.reserved[0] != 0ULL || ld.reserved[1] != 0ULL ||
            ld.reserved[2] != 0ULL || ld.reserved[3] != 0ULL) {
            goto done;
        }
        if ((ld.layer_flags & SCAR_QW4_STATE_LAYER_DN) != 0u) dn_cnt++;
        if ((ld.layer_flags & SCAR_QW4_STATE_LAYER_SCACHE) != 0u) {
            if (ld.qsa_n_kv == 0u || ld.qsa_hd == 0u || ld.qsa_hd > SCAR_QW4_MAX_HEAD_DIM ||
                (ld.qsa_kv_out % ld.qsa_n_kv) != 0u ||
                ld.qsa_hd != (ld.qsa_kv_out / ld.qsa_n_kv)) {
                goto done;
            }
            sc_cnt++;
        }
        if (qw4_state_check_causal_invariants(&hdr, &ld, num_ring_banks) != 0) goto done;

        ScarQw4StateLayerLayout lay;
        if (qw4_state_compute_layer_layout(
                ld.layer_flags, ld.dn_num_v_heads, ld.dn_k_dim, ld.dn_v_dim, ld.dn_conv_k, ld.dn_qkv_total,
                ld.qsa_kv_out, ld.qsa_n_kv, ld.qsa_sub_d,
                hdr.ring_len, persisted_slots, num_ring_banks, hdr.flags, hdr.biorth_slots, biorth_buckets, hdr.sink_len,
                ld.ple_conv_ring_len, ld.ple_proj_rows, &lay) != 0) {
            goto done;
        }
        if (ld.payload_bytes != lay.total_layer_bytes) goto done;
        if ((ld.payload_offset & 63ULL) != 0ULL || (ld.payload_bytes & 63ULL) != 0ULL) goto done;
        if (ld.payload_offset < hdr.payload_offset ||
            !scar_range_in_bounds_u64(ld.payload_offset, ld.payload_bytes, hdr.total_bytes)) {
            goto done;
        }
        if (ld.payload_bytes > 0ULL) {
            spans[n_spans].lo = ld.payload_offset;
            spans[n_spans].hi = ld.payload_offset + ld.payload_bytes;
            n_spans++;
        }
    }
    if (dn_cnt != hdr.deltanet_layers || sc_cnt != hdr.scache_layers) goto done;
    if (!scar_spans64_verify_disjoint(spans, n_spans)) {
        goto done;
    }

    /* Law-1 Phase B: payload CRC32 after structural + span-disjoint verification */
    if (verify_crc) {
        uint32_t pcrc = scar_crc32_compute(
            buf + (size_t)SCAR_QW4_STATE_RECENT_OFFSET,
            byte_len - (size_t)SCAR_QW4_STATE_RECENT_OFFSET,
            0u);
        if (pcrc != hdr.payload_crc32) goto done;
    }

    /* Validate recent_tokens[0..63] */
    const uint8_t* rtok_p = buf + (size_t)SCAR_QW4_STATE_RECENT_OFFSET;
    for (uint32_t i = 0u; i < SCAR_QW4_RECENT_RING_CAP; ++i) {
        uint32_t tid = scar_ld_le32(rtok_p + (size_t)i * 4u);
        if (i < hdr.recent_len) {
            if (tid >= hdr.vocab_size) goto done;
        } else if (tid != 0u) {
            goto done;
        }
    }

    /* Law-1 Phase C: scan disjoint layer payloads for IEEE-754 finitude & strict domain bounds */
    for (uint32_t l = 0u; l < hdr.num_layers; ++l) {
        ScarQw4StateLayerDescV1 ld;
        memcpy(&ld, buf + (size_t)hdr.layer_descs_offset + (size_t)l * sizeof(ld), sizeof(ld));
        if (ld.payload_bytes == 0ULL) continue;
        ScarQw4StateLayerLayout lay;
        if (qw4_state_compute_layer_layout(
                ld.layer_flags, ld.dn_num_v_heads, ld.dn_k_dim, ld.dn_v_dim, ld.dn_conv_k, ld.dn_qkv_total,
                ld.qsa_kv_out, ld.qsa_n_kv, ld.qsa_sub_d,
                hdr.ring_len, persisted_slots, num_ring_banks, hdr.flags, hdr.biorth_slots, biorth_buckets, hdr.sink_len,
                ld.ple_conv_ring_len, ld.ple_proj_rows, &lay) != 0) {
            goto done;
        }
        if (qw4_state_validate_layer_payload(&hdr, &ld, &lay, buf + (size_t)ld.payload_offset,
                                             num_ring_banks, biorth_buckets, persisted_slots, min_promote_cap,
                                             min_promote_evict_step, banks) != 0) {
            goto done;
        }
    }

    if (out_hdr_opt != NULL) *out_hdr_opt = hdr;
    rc = 0;

done:
    free(spans);
    return rc;
}

static void qw4_state_copy_f32_to_le(uint8_t* dst, const float* src, uint64_t nbytes) {
    if (nbytes == 0ULL) return;
    memcpy(dst, src, (size_t)nbytes);
}

static void qw4_state_copy_le_to_f32(float* dst, const uint8_t* src, uint64_t nbytes) {
    if (nbytes == 0ULL) return;
    memcpy(dst, src, (size_t)nbytes);
}

/* Transposes [nv, rows, cols] -> [nv, cols, rows] for C99 [nv, vd, kd] <-> canonical [nv, kd, vd]. */
static void qw4_state_transpose_batched_f32(
    const float* src,
    float* dst,
    uint32_t nv,
    uint32_t src_rows,
    uint32_t src_cols
) {
    const size_t mat_n = (size_t)src_rows * (size_t)src_cols;
    for (uint32_t h = 0u; h < nv; ++h) {
        const float* s = src + (size_t)h * mat_n;
        float*       d = dst + (size_t)h * mat_n;
        for (uint32_t r = 0u; r < src_rows; ++r) {
            for (uint32_t c = 0u; c < src_cols; ++c) {
                d[(size_t)c * (size_t)src_rows + (size_t)r] = s[(size_t)r * (size_t)src_cols + (size_t)c];
            }
        }
    }
}

int scar_qw4_state_pack_mem(
    const ScarQw4StateEngineBind* eb,
    uint8_t* dst,
    size_t dst_cap,
    size_t* out_written
) {
    if (out_written != NULL) *out_written = 0u;
    if (eb == NULL || eb->layers == NULL || eb->step_idx_ptr == NULL ||
        eb->recent_len_ptr == NULL || eb->recent_pos_ptr == NULL ||
        eb->recent_tokens == NULL || eb->ple_tok_hist == NULL || dst == NULL) {
        return -1;
    }
    const size_t need = scar_qw4_state_calc_total_bytes(eb);
    if (need == 0u || dst_cap < need) return -1;
    if (*eb->step_idx_ptr > SCAR_QW4_STATE_MAX_STEP_IDX) return -1;

    uint32_t nb = 1u, kb = 1u, persisted_slots = 0u;
    uint64_t descs_off = 0ULL;
    if (qw4_state_resolve_bind_v2(eb, &nb, &kb, &persisted_slots, &descs_off) != 0) return -1;

    memset(dst, 0, need);

    const int is_fp16   = ((eb->state_v2_flags & SCAR_QW4_STATE_FLAG_RING_FP16) != 0u) ? 1 : 0;
    const int is_bfp16  = ((eb->state_v2_flags & SCAR_QW4_STATE_FLAG_BIORTH_FP16) != 0u) ? 1 : 0;
    const int is_el     = ((eb->state_v2_flags & SCAR_QW4_STATE_FLAG_RING_ELASTIC) != 0u) ? 1 : 0;
    const int has_tag   = ((eb->state_v2_flags & SCAR_QW4_STATE_FLAG_HAS_RING_TAG) != 0u) ? 1 : 0;
    const int has_birth = scar_core_qw4_ring_aux_has_birth(nb, is_el);
    ScarQw4StateHeaderV1 hdr;
    memset(&hdr, 0, sizeof(hdr));
    memcpy(hdr.magic, SCAR_QW4_STATE_MAGIC, 8u);
    hdr.version            = SCAR_QW4_STATE_VERSION_V2;
    hdr.flags              = (eb->has_engram ? SCAR_QW4_STATE_FLAG_HAS_ENGRAM : 0u) | eb->state_v2_flags;
    hdr.d_model            = eb->d_model;
    hdr.num_layers         = eb->num_layers;
    hdr.vocab_size         = eb->vocab_size;
    hdr.hc_count           = eb->hc_count;
    hdr.deltanet_layers    = eb->deltanet_layers;
    hdr.scache_layers      = eb->scache_layers;
    hdr.ring_len           = eb->ring_len;
    hdr.biorth_slots       = eb->biorth_slots;
    hdr.sink_len           = eb->sink_len;
    hdr.recent_len         = *eb->recent_len_ptr;
    hdr.recent_pos         = *eb->recent_pos_ptr;
    hdr.ple_tok_hist[0]    = eb->ple_tok_hist[0];
    hdr.ple_tok_hist[1]    = eb->ple_tok_hist[1];
    hdr.ple_tok_hist[2]    = eb->ple_tok_hist[2];
    hdr.step_idx           = *eb->step_idx_ptr;
    hdr.model_geom_hash    = scar_qw4_state_compute_geom_hash(eb);
    hdr.layer_descs_offset = descs_off;
    hdr.payload_offset     = descs_off + (uint64_t)eb->num_layers * (uint64_t)sizeof(ScarQw4StateLayerDescV1);
    hdr.total_bytes        = (uint64_t)need;
    hdr.reserved[0]        = scar_qw4_state_v2_pack_rsv0(nb, persisted_slots, kb);
    hdr.reserved[1]        = (uint32_t)SCAR_QW4_STATE_DESCS_OFFSET;
    memcpy(dst + (size_t)SCAR_QW4_STATE_DESCS_OFFSET, eb->ring_banks,
           (size_t)nb * sizeof(ScarQw4RingBankSpec));

    if (hdr.recent_len > SCAR_QW4_RECENT_RING_CAP || hdr.recent_pos >= SCAR_QW4_RECENT_RING_CAP) return -1;
    for (uint32_t i = 0u; i < hdr.recent_len; ++i) {
        scar_st_u32(dst + (size_t)SCAR_QW4_STATE_RECENT_OFFSET + (size_t)i * 4u, eb->recent_tokens[i]);
    }

    uint64_t cur_off = hdr.payload_offset;
    for (uint32_t l = 0u; l < eb->num_layers; ++l) {
        const ScarQw4StateLayerBind* lb = &eb->layers[l];
        uint32_t lf = qw4_state_layer_flags_from_bind(lb);
        ScarQw4StateLayerLayout lay;
        if (qw4_state_compute_layer_layout(
                lf, lb->dn_num_v_heads, lb->dn_k_dim, lb->dn_v_dim, lb->dn_conv_k, lb->dn_qkv_total,
                lb->qsa_kv_out, lb->qsa_n_kv, lb->qsa_sub_d,
                eb->ring_len, persisted_slots, nb, hdr.flags, eb->biorth_slots, kb, eb->sink_len,
                lb->ple_conv_ring_len, lb->ple_proj_rows, &lay) != 0) {
            return -1;
        }

        ScarQw4StateLayerDescV1 ld;
        memset(&ld, 0, sizeof(ld));
        ld.layer_idx      = l;
        ld.layer_flags    = lf;
        ld.payload_offset = cur_off;
        ld.payload_bytes  = lay.total_layer_bytes;

        uint8_t* lbase = dst + (size_t)cur_off;

        if ((lf & SCAR_QW4_STATE_LAYER_DN) != 0u) {
            if (lb->dn_conv_pos_ptr == NULL || lb->dn_state_s == NULL ||
                (lb->dn_conv_k > 0u && lb->dn_conv_ring == NULL)) {
                return -1;
            }
            ld.dn_num_v_heads = lb->dn_num_v_heads;
            ld.dn_k_dim       = lb->dn_k_dim;
            ld.dn_v_dim       = lb->dn_v_dim;
            ld.dn_conv_k      = lb->dn_conv_k;
            ld.dn_qkv_total   = lb->dn_qkv_total;
            ld.dn_conv_pos    = *lb->dn_conv_pos_ptr;
            if (lay.dn_conv_bytes > 0ULL) {
                qw4_state_copy_f32_to_le(lbase + (size_t)lay.dn_conv_off, lb->dn_conv_ring, lay.dn_conv_bytes);
            }
            if (eb->dn_state_transposed) {
                /* C99 stores [nv, vd, kd] -> canonical [nv, kd, vd] */
                float* tmp_s = (float*)malloc((size_t)lay.dn_state_bytes);
                if (tmp_s == NULL) return -1;
                qw4_state_transpose_batched_f32(lb->dn_state_s, tmp_s, lb->dn_num_v_heads, lb->dn_v_dim, lb->dn_k_dim);
                qw4_state_copy_f32_to_le(lbase + (size_t)lay.dn_state_off, tmp_s, lay.dn_state_bytes);
                free(tmp_s);
            } else {
                qw4_state_copy_f32_to_le(lbase + (size_t)lay.dn_state_off, lb->dn_state_s, lay.dn_state_bytes);
            }
        }

        if ((lf & SCAR_QW4_STATE_LAYER_SCACHE) != 0u) {
            const void* rk_src = is_fp16  ? (const void*)lb->sc_ring_k_f16   : (const void*)lb->sc_ring_k;
            const void* rv_src = is_fp16  ? (const void*)lb->sc_ring_v_f16   : (const void*)lb->sc_ring_v;
            const void* bk_src = is_bfp16 ? (const void*)lb->sc_biorth_k_f16 : (const void*)lb->sc_biorth_k;
            const void* bv_src = is_bfp16 ? (const void*)lb->sc_biorth_v_f16 : (const void*)lb->sc_biorth_v;
            if (lb->sc_w_fast == NULL || rk_src == NULL || rv_src == NULL ||
                lb->sc_ring_attn_q15 == NULL ||
                (has_birth && lb->sc_ring_birth == NULL) ||
                (has_tag && lb->sc_ring_tag == NULL) ||
                (is_fp16 && lb->sc_ring_kv_exp == NULL) ||
                (eb->sink_len > 0u && (lb->sc_sink_k == NULL || lb->sc_sink_v == NULL)) ||
                bk_src == NULL || lb->sc_biorth_knorm == NULL ||
                bv_src == NULL || (is_bfp16 && lb->sc_biorth_kv_exp == NULL) ||
                lb->sc_biorth_sal == NULL || lb->sc_biorth_birth == NULL ||
                lb->sc_biorth_u_loo == NULL || lb->sc_biorth_attn_q15 == NULL) {
                return -1;
            }
            ld.qsa_kv_out = lb->qsa_kv_out;
            ld.qsa_n_kv   = lb->qsa_n_kv;
            ld.qsa_hd     = lb->qsa_hd;
            ld.qsa_sub_d  = lb->qsa_sub_d;

            if (lb->sc_meta_buf != NULL) {
                const uint32_t need_meta = scar_core_qw4_sc_meta_len_ex(lb->qsa_n_kv, nb, kb);
                if (need_meta == 0u || lb->sc_meta_u32_len < need_meta) return -1;
                ld.sc_ring_pos   = lb->sc_meta_buf[0];
                ld.sc_ring_valid = lb->sc_meta_buf[1];
                ld.sc_sink_count = lb->sc_meta_buf[2];
                ld.sc_evicted    = lb->sc_meta_buf[4];
                for (uint32_t hkv = 0u; hkv < lb->qsa_n_kv; ++hkv) {
                    for (uint32_t bk = 0u; bk < kb; ++bk) {
                        size_t idx = (size_t)hkv * (size_t)kb + (size_t)bk;
                        uint32_t mh = scar_core_qw4_sc_meta_kv_off(hkv, bk, kb);
                        scar_st_u32(lbase + (size_t)lay.sc_bcnt_off + idx * 4u, lb->sc_meta_buf[mh + SCAR_QW4_SC_META_KV_BCNT_OFF]);
                        scar_st_u32(lbase + (size_t)lay.sc_sema_off + idx * 4u, lb->sc_meta_buf[mh + SCAR_QW4_SC_META_KV_SEMA_OFF]);
                    }
                }
            } else {
                if (lb->sc_ring_pos_ptr == NULL || lb->sc_ring_valid_ptr == NULL ||
                    lb->sc_sink_count_ptr == NULL || lb->sc_evicted_ptr == NULL ||
                    lb->sc_biorth_count == NULL || lb->sc_span_ema == NULL ||
                    (nb >= 2u && lb->sc_bank_state == NULL)) {
                    return -1;
                }
                ld.sc_ring_pos   = *lb->sc_ring_pos_ptr;
                ld.sc_ring_valid = *lb->sc_ring_valid_ptr;
                ld.sc_sink_count = *lb->sc_sink_count_ptr;
                ld.sc_evicted    = *lb->sc_evicted_ptr;
                for (uint32_t hkv = 0u; hkv < lb->qsa_n_kv; ++hkv) {
                    for (uint32_t bk = 0u; bk < kb; ++bk) {
                        size_t idx = (size_t)hkv * (size_t)kb + (size_t)bk;
                        scar_st_u32(lbase + (size_t)lay.sc_bcnt_off + idx * 4u, lb->sc_biorth_count[idx]);
                        scar_st_u32(lbase + (size_t)lay.sc_sema_off + idx * 4u, scar_f32_to_bits(lb->sc_span_ema[idx]));
                    }
                }
            }
            if (nb >= 2u) {
                const uint32_t* bst_base = (lb->sc_meta_buf != NULL)
                    ? (lb->sc_meta_buf + scar_core_qw4_sc_meta_bank_state_off(lb->qsa_n_kv, kb, 0u))
                    : lb->sc_bank_state;
                ld.sc_ring_pos   = bst_base[SCAR_QW4_SC_META_BANK_RPOS_OFF];
                ld.sc_ring_valid = bst_base[SCAR_QW4_SC_META_BANK_RVAL_OFF];
                for (uint32_t b = 0u; b < nb; ++b) {
                    if ((eb->ring_banks[b].policy_flags & SCAR_QW4_BANK_EPHEMERAL) != 0u) continue;
                    const uint32_t* bs = bst_base + (size_t)b * SCAR_QW4_SC_META_BANK_WORDS;
                    uint8_t* dp = lbase + (size_t)lay.sc_bstate_off + (size_t)b * SCAR_QW4_SC_META_BANK_WORDS * 4u;
                    scar_st_u32(dp + (size_t)SCAR_QW4_SC_META_BANK_RPOS_OFF  * 4u, bs[SCAR_QW4_SC_META_BANK_RPOS_OFF]);
                    scar_st_u32(dp + (size_t)SCAR_QW4_SC_META_BANK_RVAL_OFF  * 4u, bs[SCAR_QW4_SC_META_BANK_RVAL_OFF]);
                    scar_st_u32(dp + (size_t)SCAR_QW4_SC_META_BANK_WC_OFF    * 4u, bs[SCAR_QW4_SC_META_BANK_WC_OFF]);
                    scar_st_u32(dp + (size_t)SCAR_QW4_SC_META_BANK_FLAGS_OFF * 4u, 0u);
                }
            }

            qw4_state_copy_f32_to_le(lbase + (size_t)lay.sc_wfast_off, lb->sc_w_fast, lay.sc_wfast_bytes);
            if (lay.sc_rk_bytes > 0ULL) memcpy(lbase + (size_t)lay.sc_rk_off, rk_src, (size_t)lay.sc_rk_bytes);
            if (lay.sc_rv_bytes > 0ULL) memcpy(lbase + (size_t)lay.sc_rv_off, rv_src, (size_t)lay.sc_rv_bytes);
            if (persisted_slots == eb->ring_len) {
                memcpy(lbase + (size_t)lay.sc_ra_off, lb->sc_ring_attn_q15, (size_t)lay.sc_ra_bytes);
            } else {
                const size_t row_bytes = (size_t)persisted_slots * sizeof(uint32_t);
                for (uint32_t hkv = 0u; hkv < lb->qsa_n_kv; ++hkv) {
                    memcpy(lbase + (size_t)lay.sc_ra_off + (size_t)hkv * row_bytes,
                           lb->sc_ring_attn_q15 + (size_t)hkv * (size_t)eb->ring_len,
                           row_bytes);
                }
            }
            if (has_birth) {
                memcpy(lbase + (size_t)lay.sc_rbirth_off, lb->sc_ring_birth, (size_t)lay.sc_rbirth_bytes);
            }
            if (has_tag) {
                memcpy(lbase + (size_t)lay.sc_rtag_off, lb->sc_ring_tag, (size_t)lay.sc_rtag_bytes);
            }
            if (is_fp16) {
                if (persisted_slots == eb->ring_len) {
                    memcpy(lbase + (size_t)lay.sc_rkvexp_off, lb->sc_ring_kv_exp, (size_t)lay.sc_rkvexp_bytes);
                } else {
                    const size_t row_bytes = (size_t)persisted_slots * sizeof(uint32_t);
                    for (uint32_t hkv = 0u; hkv < lb->qsa_n_kv; ++hkv) {
                        memcpy(lbase + (size_t)lay.sc_rkvexp_off + (size_t)hkv * row_bytes,
                               lb->sc_ring_kv_exp + (size_t)hkv * (size_t)eb->ring_len,
                               row_bytes);
                    }
                }
            }
            if (lay.sc_sk_bytes > 0ULL) {
                qw4_state_copy_f32_to_le(lbase + (size_t)lay.sc_sk_off, lb->sc_sink_k, lay.sc_sk_bytes);
                qw4_state_copy_f32_to_le(lbase + (size_t)lay.sc_sv_off, lb->sc_sink_v, lay.sc_sv_bytes);
            }
            if (lay.sc_bk_bytes > 0ULL) memcpy(lbase + (size_t)lay.sc_bk_off, bk_src, (size_t)lay.sc_bk_bytes);
            memcpy(lbase + (size_t)lay.sc_bknorm_off, lb->sc_biorth_knorm, (size_t)lay.sc_bknorm_bytes);
            if (lay.sc_bv_bytes > 0ULL) memcpy(lbase + (size_t)lay.sc_bv_off, bv_src, (size_t)lay.sc_bv_bytes);
            if (is_bfp16) {
                memcpy(lbase + (size_t)lay.sc_bkvexp_off, lb->sc_biorth_kv_exp, (size_t)lay.sc_bkvexp_bytes);
            }
            qw4_state_copy_f32_to_le(lbase + (size_t)lay.sc_bsal_off,  lb->sc_biorth_sal,   lay.sc_bsal_bytes);
            memcpy(lbase + (size_t)lay.sc_bbirth_off, lb->sc_biorth_birth,    (size_t)lay.sc_bbirth_bytes);
            qw4_state_copy_f32_to_le(lbase + (size_t)lay.sc_buloo_off, lb->sc_biorth_u_loo, lay.sc_buloo_bytes);
            memcpy(lbase + (size_t)lay.sc_battn_off,  lb->sc_biorth_attn_q15, (size_t)lay.sc_battn_bytes);
        }

        if ((lf & SCAR_QW4_STATE_LAYER_PLE) != 0u) {
            if (lb->ple_conv_pos_ptr == NULL || lb->ple_conv_ring == NULL) return -1;
            ld.ple_conv_ring_len = lb->ple_conv_ring_len;
            ld.ple_proj_rows     = lb->ple_proj_rows;
            ld.ple_conv_pos      = *lb->ple_conv_pos_ptr;
            qw4_state_copy_f32_to_le(lbase + (size_t)lay.ple_conv_off, lb->ple_conv_ring, lay.ple_conv_bytes);
        }

        memcpy(dst + (size_t)hdr.layer_descs_offset + (size_t)l * sizeof(ld), &ld, sizeof(ld));
        cur_off += lay.total_layer_bytes;
    }

    if (cur_off != hdr.total_bytes) return -1;
    hdr.payload_crc32 = scar_crc32_compute(
        dst + (size_t)SCAR_QW4_STATE_RECENT_OFFSET,
        need - (size_t)SCAR_QW4_STATE_RECENT_OFFSET,
        0u);
    memcpy(dst, &hdr, sizeof(hdr));
    hdr.hdr_crc32 = scar_crc32_compute(dst, offsetof(ScarQw4StateHeaderV1, hdr_crc32), 0u);
    memcpy(dst, &hdr, sizeof(hdr));

    /* Fail-closed self-verification of produced snapshot before returning success */
    if (scar_qw4_state_validate_buf(dst, need, 0, NULL) != 0) return -1;
    if (out_written != NULL) *out_written = need;
    return 0;
}

int scar_qw4_state_unpack_mem(
    const ScarQw4StateEngineBind* eb,
    const uint8_t* src,
    size_t src_len,
    int verify_crc
) {
    if (eb == NULL || eb->layers == NULL || eb->step_idx_ptr == NULL ||
        eb->recent_len_ptr == NULL || eb->recent_pos_ptr == NULL ||
        eb->recent_tokens == NULL || eb->ple_tok_hist == NULL || src == NULL) {
        return -1;
    }

    /* Phase 1 (100% Read-Only Fail-Closed Validation — ZERO mutations on error!) */
    ScarQw4StateHeaderV1 hdr;
    if (scar_qw4_state_validate_buf(src, src_len, verify_crc, &hdr) != 0) return -1;

    uint32_t nb = 1u, kb = 1u, persisted_slots = 0u;
    if (qw4_state_resolve_bind_v2(eb, &nb, &kb, &persisted_slots, NULL) != 0) return -1;
    if (hdr.version != SCAR_QW4_STATE_VERSION_V2) return -1;

    if (scar_qw4_state_v2_num_banks(hdr.reserved[0]) != nb ||
        scar_qw4_state_v2_persisted_slots(hdr.reserved[0]) != persisted_slots ||
        scar_qw4_state_v2_biorth_buckets(hdr.reserved[0]) != kb) {
        return -1;
    }
    if (memcmp(src + (size_t)SCAR_QW4_STATE_DESCS_OFFSET, eb->ring_banks,
               (size_t)nb * sizeof(ScarQw4RingBankSpec)) != 0) {
        return -1;
    }

    const uint64_t exp_hash = scar_qw4_state_compute_geom_hash(eb);
    const size_t   exp_len  = scar_qw4_state_calc_total_bytes(eb);
    if (exp_len == 0u || src_len != exp_len) return -1;
    if (hdr.model_geom_hash != exp_hash) return -1;
    if (hdr.d_model != eb->d_model || hdr.num_layers != eb->num_layers ||
        hdr.vocab_size != eb->vocab_size || hdr.hc_count != eb->hc_count ||
        hdr.deltanet_layers != eb->deltanet_layers || hdr.scache_layers != eb->scache_layers ||
        hdr.ring_len != eb->ring_len || hdr.biorth_slots != eb->biorth_slots ||
        hdr.sink_len != eb->sink_len) {
        return -1;
    }
    const int is_fp16   = ((eb->state_v2_flags & SCAR_QW4_STATE_FLAG_RING_FP16) != 0u) ? 1 : 0;
    const int is_bfp16  = ((eb->state_v2_flags & SCAR_QW4_STATE_FLAG_BIORTH_FP16) != 0u) ? 1 : 0;
    const int is_el     = ((eb->state_v2_flags & SCAR_QW4_STATE_FLAG_RING_ELASTIC) != 0u) ? 1 : 0;
    const int has_tag   = ((eb->state_v2_flags & SCAR_QW4_STATE_FLAG_HAS_RING_TAG) != 0u) ? 1 : 0;
    const int has_birth = scar_core_qw4_ring_aux_has_birth(nb, is_el);
    uint32_t exp_flags = (eb->has_engram ? SCAR_QW4_STATE_FLAG_HAS_ENGRAM : 0u) | eb->state_v2_flags;
    if (hdr.flags != exp_flags) return -1;

    /* Verify exact per-layer geometry match + pre-check transpose buffer capacity */
    size_t max_dn_state_bytes = 0u;
    for (uint32_t l = 0u; l < eb->num_layers; ++l) {
        const ScarQw4StateLayerBind* lb = &eb->layers[l];
        uint32_t exp_lf = qw4_state_layer_flags_from_bind(lb);
        ScarQw4StateLayerDescV1 ld;
        memcpy(&ld, src + (size_t)hdr.layer_descs_offset + (size_t)l * sizeof(ld), sizeof(ld));
        if (ld.layer_flags != exp_lf) return -1;
        if ((exp_lf & SCAR_QW4_STATE_LAYER_DN) != 0u) {
            if (ld.dn_num_v_heads != lb->dn_num_v_heads || ld.dn_k_dim != lb->dn_k_dim ||
                ld.dn_v_dim != lb->dn_v_dim || ld.dn_conv_k != lb->dn_conv_k ||
                ld.dn_qkv_total != lb->dn_qkv_total ||
                lb->dn_conv_pos_ptr == NULL || lb->dn_state_s == NULL ||
                (lb->dn_conv_k > 0u && lb->dn_conv_ring == NULL)) {
                return -1;
            }
            if (eb->dn_state_transposed) {
                size_t sb = (size_t)lb->dn_num_v_heads * (size_t)lb->dn_k_dim * (size_t)lb->dn_v_dim * sizeof(float);
                if (sb > max_dn_state_bytes) max_dn_state_bytes = sb;
            }
        }
        if ((exp_lf & SCAR_QW4_STATE_LAYER_SCACHE) != 0u) {
            void* rk_dst = is_fp16  ? (void*)lb->sc_ring_k_f16   : (void*)lb->sc_ring_k;
            void* rv_dst = is_fp16  ? (void*)lb->sc_ring_v_f16   : (void*)lb->sc_ring_v;
            void* bk_dst = is_bfp16 ? (void*)lb->sc_biorth_k_f16 : (void*)lb->sc_biorth_k;
            void* bv_dst = is_bfp16 ? (void*)lb->sc_biorth_v_f16 : (void*)lb->sc_biorth_v;
            if (ld.qsa_kv_out != lb->qsa_kv_out || ld.qsa_n_kv != lb->qsa_n_kv ||
                ld.qsa_hd != lb->qsa_hd || ld.qsa_sub_d != lb->qsa_sub_d ||
                lb->sc_w_fast == NULL || rk_dst == NULL || rv_dst == NULL ||
                lb->sc_ring_attn_q15 == NULL ||
                (has_birth && lb->sc_ring_birth == NULL) ||
                (has_tag && lb->sc_ring_tag == NULL) ||
                (is_fp16 && lb->sc_ring_kv_exp == NULL) ||
                (eb->sink_len > 0u && (lb->sc_sink_k == NULL || lb->sc_sink_v == NULL)) ||
                bk_dst == NULL || lb->sc_biorth_knorm == NULL ||
                bv_dst == NULL || (is_bfp16 && lb->sc_biorth_kv_exp == NULL) ||
                lb->sc_biorth_sal == NULL || lb->sc_biorth_birth == NULL ||
                lb->sc_biorth_u_loo == NULL || lb->sc_biorth_attn_q15 == NULL) {
                return -1;
            }
            if (lb->sc_meta_buf != NULL) {
                uint32_t nm = scar_core_qw4_sc_meta_len_ex(lb->qsa_n_kv, nb, kb);
                if (nm == 0u || lb->sc_meta_u32_len < nm) return -1;
            } else if (lb->sc_ring_pos_ptr == NULL || lb->sc_ring_valid_ptr == NULL ||
                       lb->sc_sink_count_ptr == NULL || lb->sc_evicted_ptr == NULL ||
                       lb->sc_biorth_count == NULL || lb->sc_span_ema == NULL ||
                       (nb >= 2u && lb->sc_bank_state == NULL)) {
                return -1;
            }
        }
        if ((exp_lf & SCAR_QW4_STATE_LAYER_PLE) != 0u) {
            if (ld.ple_conv_ring_len != lb->ple_conv_ring_len || ld.ple_proj_rows != lb->ple_proj_rows ||
                lb->ple_conv_pos_ptr == NULL || lb->ple_conv_ring == NULL) {
                return -1;
            }
        }
    }

    float* tmp_dn = NULL;
    if (max_dn_state_bytes > 0u) {
        tmp_dn = (float*)malloc(max_dn_state_bytes);
        if (tmp_dn == NULL) return -1;
    }

    /* Phase 2 (Infallible Commit — Every byte already validated!) */
    *eb->step_idx_ptr   = hdr.step_idx;
    *eb->recent_len_ptr = hdr.recent_len;
    *eb->recent_pos_ptr = hdr.recent_pos;
    eb->ple_tok_hist[0] = hdr.ple_tok_hist[0];
    eb->ple_tok_hist[1] = hdr.ple_tok_hist[1];
    eb->ple_tok_hist[2] = hdr.ple_tok_hist[2];
    for (uint32_t i = 0u; i < SCAR_QW4_RECENT_RING_CAP; ++i) {
        eb->recent_tokens[i] = scar_ld_le32(src + (size_t)SCAR_QW4_STATE_RECENT_OFFSET + (size_t)i * 4u);
    }

    for (uint32_t l = 0u; l < eb->num_layers; ++l) {
        const ScarQw4StateLayerBind* lb = &eb->layers[l];
        ScarQw4StateLayerDescV1 ld;
        memcpy(&ld, src + (size_t)hdr.layer_descs_offset + (size_t)l * sizeof(ld), sizeof(ld));
        ScarQw4StateLayerLayout lay;
        (void)qw4_state_compute_layer_layout(
            ld.layer_flags, ld.dn_num_v_heads, ld.dn_k_dim, ld.dn_v_dim, ld.dn_conv_k, ld.dn_qkv_total,
            ld.qsa_kv_out, ld.qsa_n_kv, ld.qsa_sub_d,
            hdr.ring_len, persisted_slots, nb, hdr.flags, hdr.biorth_slots, kb, hdr.sink_len,
            ld.ple_conv_ring_len, ld.ple_proj_rows, &lay);
        const uint8_t* lbase = src + (size_t)ld.payload_offset;

        if ((ld.layer_flags & SCAR_QW4_STATE_LAYER_DN) != 0u) {
            *lb->dn_conv_pos_ptr = ld.dn_conv_pos;
            if (lay.dn_conv_bytes > 0ULL) {
                qw4_state_copy_le_to_f32(lb->dn_conv_ring, lbase + (size_t)lay.dn_conv_off, lay.dn_conv_bytes);
            }
            if (eb->dn_state_transposed) {
                /* Canonical [nv, kd, vd] -> C99 [nv, vd, kd] */
                qw4_state_copy_le_to_f32(tmp_dn, lbase + (size_t)lay.dn_state_off, lay.dn_state_bytes);
                qw4_state_transpose_batched_f32(tmp_dn, lb->dn_state_s, lb->dn_num_v_heads, lb->dn_k_dim, lb->dn_v_dim);
            } else {
                qw4_state_copy_le_to_f32(lb->dn_state_s, lbase + (size_t)lay.dn_state_off, lay.dn_state_bytes);
            }
        }

        if ((ld.layer_flags & SCAR_QW4_STATE_LAYER_SCACHE) != 0u) {
            uint8_t* rk_dst_b = is_fp16 ? (uint8_t*)lb->sc_ring_k_f16 : (uint8_t*)lb->sc_ring_k;
            uint8_t* rv_dst_b = is_fp16 ? (uint8_t*)lb->sc_ring_v_f16 : (uint8_t*)lb->sc_ring_v;
            const size_t elem_b = is_fp16 ? sizeof(uint16_t) : sizeof(float);
            qw4_state_copy_le_to_f32(lb->sc_w_fast, lbase + (size_t)lay.sc_wfast_off, lay.sc_wfast_bytes);
            if (lay.sc_rk_bytes > 0ULL) memcpy(rk_dst_b, lbase + (size_t)lay.sc_rk_off, (size_t)lay.sc_rk_bytes);
            if (lay.sc_rv_bytes > 0ULL) memcpy(rv_dst_b, lbase + (size_t)lay.sc_rv_off, (size_t)lay.sc_rv_bytes);
            if (persisted_slots < eb->ring_len) {
                const size_t ephem_slots = (size_t)(eb->ring_len - persisted_slots);
                const size_t kv_tail_off = (size_t)persisted_slots * (size_t)lb->qsa_kv_out * elem_b;
                const size_t kv_tail_b   = ephem_slots * (size_t)lb->qsa_kv_out * elem_b;
                memset(rk_dst_b + kv_tail_off, 0, kv_tail_b);
                memset(rv_dst_b + kv_tail_off, 0, kv_tail_b);
            }
            if (persisted_slots == eb->ring_len) {
                memcpy(lb->sc_ring_attn_q15, lbase + (size_t)lay.sc_ra_off, (size_t)lay.sc_ra_bytes);
            } else {
                const size_t row_bytes  = (size_t)persisted_slots * sizeof(uint32_t);
                const size_t tail_bytes = (size_t)(eb->ring_len - persisted_slots) * sizeof(uint32_t);
                for (uint32_t hkv = 0u; hkv < lb->qsa_n_kv; ++hkv) {
                    uint32_t* dst_row = lb->sc_ring_attn_q15 + (size_t)hkv * (size_t)eb->ring_len;
                    memcpy(dst_row, lbase + (size_t)lay.sc_ra_off + (size_t)hkv * row_bytes, row_bytes);
                    memset(dst_row + persisted_slots, 0, tail_bytes);
                }
            }
            if (has_birth) {
                memcpy(lb->sc_ring_birth, lbase + (size_t)lay.sc_rbirth_off, (size_t)lay.sc_rbirth_bytes);
                if (persisted_slots < eb->ring_len) {
                    memset(lb->sc_ring_birth + persisted_slots, 0,
                           (size_t)(eb->ring_len - persisted_slots) * sizeof(uint32_t));
                }
            }
            if (has_tag) {
                memcpy(lb->sc_ring_tag, lbase + (size_t)lay.sc_rtag_off, (size_t)lay.sc_rtag_bytes);
                if (persisted_slots < eb->ring_len) {
                    memset(lb->sc_ring_tag + persisted_slots, 0,
                           (size_t)(eb->ring_len - persisted_slots) * sizeof(uint32_t));
                }
            }
            if (is_fp16) {
                if (persisted_slots == eb->ring_len) {
                    memcpy(lb->sc_ring_kv_exp, lbase + (size_t)lay.sc_rkvexp_off, (size_t)lay.sc_rkvexp_bytes);
                } else {
                    const size_t row_bytes  = (size_t)persisted_slots * sizeof(uint32_t);
                    const size_t tail_bytes = (size_t)(eb->ring_len - persisted_slots) * sizeof(uint32_t);
                    for (uint32_t hkv = 0u; hkv < lb->qsa_n_kv; ++hkv) {
                        uint32_t* dst_row = lb->sc_ring_kv_exp + (size_t)hkv * (size_t)eb->ring_len;
                        memcpy(dst_row, lbase + (size_t)lay.sc_rkvexp_off + (size_t)hkv * row_bytes, row_bytes);
                        memset(dst_row + persisted_slots, 0, tail_bytes);
                    }
                }
            }
            if (lay.sc_sk_bytes > 0ULL) {
                qw4_state_copy_le_to_f32(lb->sc_sink_k, lbase + (size_t)lay.sc_sk_off, lay.sc_sk_bytes);
                qw4_state_copy_le_to_f32(lb->sc_sink_v, lbase + (size_t)lay.sc_sv_off, lay.sc_sv_bytes);
            }
            void* bk_dst_b = is_bfp16 ? (void*)lb->sc_biorth_k_f16 : (void*)lb->sc_biorth_k;
            void* bv_dst_b = is_bfp16 ? (void*)lb->sc_biorth_v_f16 : (void*)lb->sc_biorth_v;
            if (lay.sc_bk_bytes > 0ULL) memcpy(bk_dst_b, lbase + (size_t)lay.sc_bk_off, (size_t)lay.sc_bk_bytes);
            memcpy(lb->sc_biorth_knorm, lbase + (size_t)lay.sc_bknorm_off, (size_t)lay.sc_bknorm_bytes);
            if (lay.sc_bv_bytes > 0ULL) memcpy(bv_dst_b, lbase + (size_t)lay.sc_bv_off, (size_t)lay.sc_bv_bytes);
            if (is_bfp16) {
                memcpy(lb->sc_biorth_kv_exp, lbase + (size_t)lay.sc_bkvexp_off, (size_t)lay.sc_bkvexp_bytes);
            }
            qw4_state_copy_le_to_f32(lb->sc_biorth_sal,   lbase + (size_t)lay.sc_bsal_off,  lay.sc_bsal_bytes);
            memcpy(lb->sc_biorth_birth,    lbase + (size_t)lay.sc_bbirth_off, (size_t)lay.sc_bbirth_bytes);
            qw4_state_copy_le_to_f32(lb->sc_biorth_u_loo, lbase + (size_t)lay.sc_buloo_off, lay.sc_buloo_bytes);
            memcpy(lb->sc_biorth_attn_q15, lbase + (size_t)lay.sc_battn_off,  (size_t)lay.sc_battn_bytes);

            if (lb->sc_meta_buf != NULL) {
                memset(lb->sc_meta_buf, 0, (size_t)lb->sc_meta_u32_len * sizeof(uint32_t));
                lb->sc_meta_buf[0] = ld.sc_ring_pos;
                lb->sc_meta_buf[1] = ld.sc_ring_valid;
                lb->sc_meta_buf[2] = ld.sc_sink_count;
                lb->sc_meta_buf[SCAR_QW4_SC_META_INNOV_IDX] = 0u; /* deterministic clear of transient innov_bits */
                lb->sc_meta_buf[4] = ld.sc_evicted;
                for (uint32_t hkv = 0u; hkv < lb->qsa_n_kv; ++hkv) {
                    for (uint32_t bk = 0u; bk < kb; ++bk) {
                        size_t idx = (size_t)hkv * (size_t)kb + (size_t)bk;
                        uint32_t mh = scar_core_qw4_sc_meta_kv_off(hkv, bk, kb);
                        lb->sc_meta_buf[mh + SCAR_QW4_SC_META_KV_BCNT_OFF] = scar_ld_le32(lbase + (size_t)lay.sc_bcnt_off + idx * 4u);
                        lb->sc_meta_buf[mh + SCAR_QW4_SC_META_KV_SEMA_OFF] = scar_ld_le32(lbase + (size_t)lay.sc_sema_off + idx * 4u);
                    }
                }
            } else {
                *lb->sc_ring_pos_ptr   = ld.sc_ring_pos;
                *lb->sc_ring_valid_ptr = ld.sc_ring_valid;
                *lb->sc_sink_count_ptr = ld.sc_sink_count;
                *lb->sc_evicted_ptr    = ld.sc_evicted;
                for (uint32_t hkv = 0u; hkv < lb->qsa_n_kv; ++hkv) {
                    for (uint32_t bk = 0u; bk < kb; ++bk) {
                        size_t idx = (size_t)hkv * (size_t)kb + (size_t)bk;
                        lb->sc_biorth_count[idx] = scar_ld_le32(lbase + (size_t)lay.sc_bcnt_off + idx * 4u);
                        lb->sc_span_ema[idx]     = scar_bits_to_f32(scar_ld_le32(lbase + (size_t)lay.sc_sema_off + idx * 4u));
                    }
                }
            }
            if (nb >= 2u) {
                uint32_t* bst_dst = (lb->sc_meta_buf != NULL)
                    ? (lb->sc_meta_buf + scar_core_qw4_sc_meta_bank_state_off(lb->qsa_n_kv, kb, 0u))
                    : lb->sc_bank_state;
                for (uint32_t b = 0u; b < nb; ++b) {
                    uint32_t* bd = bst_dst + (size_t)b * SCAR_QW4_SC_META_BANK_WORDS;
                    const uint8_t* sp = lbase + (size_t)lay.sc_bstate_off + (size_t)b * SCAR_QW4_SC_META_BANK_WORDS * 4u;
                    bd[SCAR_QW4_SC_META_BANK_RPOS_OFF]  = scar_ld_le32(sp + (size_t)SCAR_QW4_SC_META_BANK_RPOS_OFF * 4u);
                    bd[SCAR_QW4_SC_META_BANK_RVAL_OFF]  = scar_ld_le32(sp + (size_t)SCAR_QW4_SC_META_BANK_RVAL_OFF * 4u);
                    bd[SCAR_QW4_SC_META_BANK_WC_OFF]    = scar_ld_le32(sp + (size_t)SCAR_QW4_SC_META_BANK_WC_OFF   * 4u);
                    bd[SCAR_QW4_SC_META_BANK_FLAGS_OFF] = 0u;
                }
                if (lb->sc_meta_buf != NULL) {
                    scar_qw4_write_bank_specs_to_meta(lb->sc_meta_buf, lb->qsa_n_kv, kb, eb->ring_banks, nb);
                }
            }
        }

        if ((ld.layer_flags & SCAR_QW4_STATE_LAYER_PLE) != 0u) {
            *lb->ple_conv_pos_ptr = ld.ple_conv_pos;
            qw4_state_copy_le_to_f32(lb->ple_conv_ring, lbase + (size_t)lay.ple_conv_off, lay.ple_conv_bytes);
        }
    }

    free(tmp_dn);
    return 0;
}

int scar_qw4_state_save_file_bind(const ScarQw4StateEngineBind* eb, const char* path) {
    if (eb == NULL || path == NULL || path[0] == '\0') return -1;
    if (scar_dst_path_reject_nonreg(path) != 0) return -1;
    size_t need = scar_qw4_state_calc_total_bytes(eb);
    if (need == 0u) return -1;
    uint8_t* buf = (uint8_t*)malloc(need);
    if (buf == NULL) return -1;
    size_t written = 0u;
    int rc = scar_qw4_state_pack_mem(eb, buf, need, &written);
    if (rc == 0 && written == need) {
        rc = scar_write_buffer_atomic(path, buf, written);
    } else {
        rc = -1;
    }
    free(buf);
    return rc;
}

int scar_qw4_state_load_file_bind(const ScarQw4StateEngineBind* eb, const char* path, int verify_crc) {
    if (eb == NULL || path == NULL || path[0] == '\0') return -1;
    size_t expected = scar_qw4_state_calc_total_bytes(eb);
    if (expected == 0u) return -1;

    uint8_t* buf = NULL;
    size_t got = 0u;
    if (scar_read_regular_file_bounded(path, expected, expected, &buf, &got) != 0) {
        return -1;
    }
    int rc = scar_qw4_state_unpack_mem(eb, buf, got, verify_crc);
    free(buf);
    return rc;
}

/* ============================================================================
 * 6. SCARQW4P v1/v2/v3 — 64B-Aligned Self-Contained Disk Prefix Snapshot Container
 * ============================================================================ */

size_t scar_qw4_disk_prefix_calc_total_bytes_ex(uint32_t n_tokens, int has_routes, int has_tags, size_t snap_len) {
    if (n_tokens == 0u || n_tokens > SCAR_QW4_PREFIX_CACHE_MAX_TOKENS) return 0u;
    if (has_tags && !has_routes) return 0u;
    if (snap_len < (size_t)SCAR_QW4_STATE_DESCS_OFFSET || (snap_len & 63u) != 0u) return 0u;
    uint32_t ver = has_tags ? SCAR_QW4_DISK_PREFIX_VERSION_V3
                            : (has_routes ? SCAR_QW4_DISK_PREFIX_VERSION_V2 : SCAR_QW4_DISK_PREFIX_VERSION);
    uint64_t key_bytes = scar_qw4_disk_prefix_key_bytes_u64(ver, n_tokens);
    if (key_bytes == 0ULL) return 0u;
    uint64_t hdr_plus_key = 0ULL;
    if (scar_checked_add_u64(&hdr_plus_key, (uint64_t)sizeof(ScarQw4DiskPrefixHeaderV1)) != 0 ||
        scar_checked_add_u64(&hdr_plus_key, key_bytes) != 0) {
        return 0u;
    }
    uint64_t snap_off = 0ULL;
    if (scar_checked_align_pow2_u64(hdr_plus_key, 64ULL, &snap_off) != 0 || snap_off > (uint64_t)UINT32_MAX) {
        return 0u;
    }
    uint64_t total = snap_off;
    if (scar_checked_add_u64(&total, (uint64_t)snap_len) != 0 || !scar_u64_fits_size_t(total)) {
        return 0u;
    }
    return (size_t)total;
}

int scar_qw4_disk_prefix_validate_header(
    const uint8_t* hdr_buf,
    size_t hdr_len,
    uint64_t total_file_len,
    ScarQw4DiskPrefixHeaderV1* out_hdr
) {
    if (hdr_buf == NULL || hdr_len < sizeof(ScarQw4DiskPrefixHeaderV1)) return -1;
    ScarQw4DiskPrefixHeaderV1 h;
    memcpy(&h, hdr_buf, sizeof(h));
    /* Law 1 Step 1: magic & version (v1=4*n; v2=5*n; v3=9*n) */
    if (memcmp(h.magic, SCAR_QW4_DISK_PREFIX_MAGIC, 8u) != 0 ||
        (h.version != SCAR_QW4_DISK_PREFIX_VERSION &&
         h.version != SCAR_QW4_DISK_PREFIX_VERSION_V2 &&
         h.version != SCAR_QW4_DISK_PREFIX_VERSION_V3)) {
        return -1;
    }
    /* Law 1 Step 2: header CRC32 BEFORE trusting any offset/count/length */
    uint32_t want_hcrc = scar_crc32_compute(&h, offsetof(ScarQw4DiskPrefixHeaderV1, hdr_crc32), 0u);
    if (h.hdr_crc32 != want_hcrc) return -1;
    /* Law 1 Step 3: alignment & overflow-safe bounds */
    if (h.n_tokens == 0u || h.n_tokens > SCAR_QW4_PREFIX_CACHE_MAX_TOKENS) return -1;
    if ((h.snap_offset & 63u) != 0u || h.snap_len < SCAR_QW4_STATE_DESCS_OFFSET || (h.snap_len & 63ULL) != 0ULL) {
        return -1;
    }
    uint64_t tok_bytes = (uint64_t)h.n_tokens * 4ULL;
    uint64_t key_bytes = scar_qw4_disk_prefix_key_bytes_u64(h.version, h.n_tokens);
    if (key_bytes == 0ULL) return -1;
    uint64_t expected_snap_off = 0ULL;
    if (scar_checked_align_pow2_u64((uint64_t)sizeof(ScarQw4DiskPrefixHeaderV1) + key_bytes, 64ULL, &expected_snap_off) != 0 ||
        (uint64_t)h.snap_offset != expected_snap_off) {
        return -1;
    }
    uint64_t expected_total = (uint64_t)h.snap_offset;
    if (scar_checked_add_u64(&expected_total, h.snap_len) != 0 ||
        !scar_u64_fits_size_t(expected_total) ||
        (total_file_len != 0ULL && expected_total != total_file_len)) {
        return -1;
    }
    /* Law 1 Step 4: global span disjointness (3 spans for v1, 4 for v2, 5 for v3) */
    const uint64_t hdr_end = (uint64_t)sizeof(ScarQw4DiskPrefixHeaderV1);
    if (h.version == SCAR_QW4_DISK_PREFIX_VERSION) {
        ScarSpan64 spans[3] = {
            { 0ULL, hdr_end },
            { hdr_end, hdr_end + tok_bytes },
            { (uint64_t)h.snap_offset, expected_total }
        };
        if (!scar_spans64_verify_disjoint(spans, 3u)) return -1;
    } else if (h.version == SCAR_QW4_DISK_PREFIX_VERSION_V2) {
        ScarSpan64 spans[4] = {
            { 0ULL, hdr_end },
            { hdr_end, hdr_end + tok_bytes },
            { hdr_end + tok_bytes, hdr_end + key_bytes },
            { (uint64_t)h.snap_offset, expected_total }
        };
        if (!scar_spans64_verify_disjoint(spans, 4u)) return -1;
    } else {
        uint64_t r_end = hdr_end + tok_bytes + (uint64_t)h.n_tokens;
        ScarSpan64 spans[5] = {
            { 0ULL, hdr_end },
            { hdr_end, hdr_end + tok_bytes },
            { hdr_end + tok_bytes, r_end },
            { r_end, hdr_end + key_bytes },
            { (uint64_t)h.snap_offset, expected_total }
        };
        if (!scar_spans64_verify_disjoint(spans, 5u)) return -1;
    }
    if (out_hdr != NULL) *out_hdr = h;
    return 0;
}

static void qw4_sim_rev_u32_pair(uint32_t* a, uint32_t* b, uint32_t off, uint32_t lo, uint32_t hi) {
    while (lo < hi) {
        uint32_t ta = a[off + lo]; a[off + lo] = a[off + hi]; a[off + hi] = ta;
        uint32_t tb = b[off + lo]; b[off + lo] = b[off + hi]; b[off + hi] = tb;
        lo++;
        hi--;
    }
}

/* Single-source SCARQW4P v2/v3 causal route+tag verifier shared by pack_buf_ex (pre-memcpy) and validate_buf:
 *   1. Validates route_ids[] & optional route_tags[] via scar_qw4_validate_route_ids_ex.
 *   2. Simulates exact CLEAR_BEFORE, SUPERSEDE_BEFORE (3-reversal + forward compaction), FREEZE_ONCE spill,
 *      per-bank exp_wc[b], chronological exp_rbirth[s], exp_rtag[s], exp_sink_count, and exp_evicted.
 *   3. Cross-checks sc_bstate[b].wc, sc_ring_birth[s], sc_ring_tag[s], ld.sc_sink_count, and ld.sc_evicted
 *      across every SCache layer in SCARQW4S v2 (closes route/tag/sink/evict forgery!). */
static int qw4_disk_prefix_verify_v2_routes(
    const uint8_t* snap_ptr,
    const ScarQw4StateHeaderV1* shdr,
    const uint8_t* rptr,
    const uint32_t* tags_host_opt,
    const uint8_t* tags_le_opt,
    uint32_t n_tokens
) {
    const uint32_t nb = scar_qw4_state_v2_num_banks(shdr->reserved[0]);
    const uint32_t persisted_slots = scar_qw4_state_v2_persisted_slots(shdr->reserved[0]);
    const int has_tags = (tags_host_opt != NULL || tags_le_opt != NULL) ? 1 : 0;
    if ((tags_host_opt != NULL && tags_le_opt != NULL) ||
        nb < 2u || nb > SCAR_QW4_MAX_RING_BANKS ||
        persisted_slots < SCAR_QW4_MIN_RING_LEN || persisted_slots > SCAR_QW4_MAX_RING_LEN) {
        return -1;
    }
    ScarQw4RingBankSpec banks[SCAR_QW4_MAX_RING_BANKS];
    memcpy(banks, snap_ptr + (size_t)SCAR_QW4_STATE_DESCS_OFFSET, (size_t)nb * sizeof(ScarQw4RingBankSpec));
    const int has_sup = scar_qw4_banks_have_supersede(banks, nb);
    const int b0_el   = ((banks[0].policy_flags & SCAR_QW4_BANK_ELASTIC) != 0u) ? 1 : 0;
    if (has_sup != has_tags) return -1;

    uint32_t exp_wc[SCAR_QW4_MAX_RING_BANKS];
    uint32_t exp_rbirth[SCAR_QW4_MAX_RING_LEN];
    uint32_t exp_rtag[SCAR_QW4_MAX_RING_LEN];
    memset(exp_wc, 0, sizeof(exp_wc));
    memset(exp_rbirth, 0, (size_t)persisted_slots * sizeof(uint32_t));
    memset(exp_rtag,   0, (size_t)persisted_slots * sizeof(uint32_t));
    uint32_t exp_sink_cnt = 0u;
    uint32_t exp_evicted  = 0u;
    /* Stack-only O(1)-membership tables for elastic Bank 0 (0 heap allocs, O(num_layers * b0_cap log b0_cap)):
     * Bank 0 and FREEZE_ONCE banks can never be cleared/superseded (scar_qw4_validate_route_step), so every
     * post-sink Bank-0 step is characterized exactly by b0_first_steps[exp_sink_cnt] & freeze_spill_step[]. */
    uint32_t freeze_spill_step[SCAR_QW4_MAX_RING_BANKS];
    uint32_t b0_first_steps[SCAR_QW4_MAX_SINK_LEN + 1u];
    uint32_t b0_seen = 0u;
    for (uint32_t b = 0u; b < SCAR_QW4_MAX_RING_BANKS; ++b) freeze_spill_step[b] = UINT32_MAX;
    for (uint32_t s = 0u; s <= SCAR_QW4_MAX_SINK_LEN; ++s)  b0_first_steps[s]    = UINT32_MAX;

    for (uint32_t i = 0u; i < n_tokens; ++i) {
        uint8_t raw_r = rptr[i];
        uint32_t tag  = (tags_host_opt != NULL) ? tags_host_opt[i]
                      : ((tags_le_opt != NULL) ? scar_ld_le32(tags_le_opt + (size_t)i * 4u) : 0u);
        if (scar_qw4_validate_route_step(raw_r, tag, nb, banks) != 0) return -1;
        uint32_t b    = (uint32_t)(raw_r & SCAR_QW4_ROUTE_BANK_MASK);
        int clr       = ((raw_r & SCAR_QW4_ROUTE_CLEAR_BEFORE) != 0u) ? 1 : 0;
        int sup       = ((raw_r & SCAR_QW4_ROUTE_SUPERSEDE_BEFORE) != 0u) ? 1 : 0;

        if (clr) {
            uint32_t off = banks[b].offset, cap = banks[b].cap;
            memset(exp_rbirth + off, 0, (size_t)cap * sizeof(uint32_t));
            memset(exp_rtag   + off, 0, (size_t)cap * sizeof(uint32_t));
            exp_wc[b] = 0u;
        } else if (sup) {
            uint32_t off  = banks[b].offset, cap = banks[b].cap;
            uint32_t rval = (exp_wc[b] < cap) ? exp_wc[b] : cap;
            uint32_t rpos = exp_wc[b] % cap;
            uint32_t kept = 0u;
            for (uint32_t j = 0u; j < rval; ++j) {
                if (exp_rtag[off + j] != tag) kept++;
            }
            if (kept < rval) {
                if (kept == 0u) {
                    memset(exp_rbirth + off, 0, (size_t)cap * sizeof(uint32_t));
                    memset(exp_rtag   + off, 0, (size_t)cap * sizeof(uint32_t));
                    exp_wc[b] = 0u;
                } else {
                    if (rval == cap && rpos > 0u) {
                        qw4_sim_rev_u32_pair(exp_rbirth, exp_rtag, off, 0u, rpos - 1u);
                        qw4_sim_rev_u32_pair(exp_rbirth, exp_rtag, off, rpos, cap - 1u);
                        qw4_sim_rev_u32_pair(exp_rbirth, exp_rtag, off, 0u, cap - 1u);
                    }
                    uint32_t dst = 0u;
                    for (uint32_t s = 0u; s < rval; ++s) {
                        if (exp_rtag[off + s] == tag) continue;
                        exp_rbirth[off + dst] = exp_rbirth[off + s];
                        exp_rtag[off + dst]   = exp_rtag[off + s];
                        dst++;
                    }
                    for (uint32_t s = dst; s < rval; ++s) {
                        exp_rbirth[off + s] = 0u;
                        exp_rtag[off + s]   = 0u;
                    }
                    exp_wc[b] = dst;
                }
            }
        }

        /* FREEZE_ONCE hardware spill into Bank 0 (CtxRing) */
        if ((banks[b].policy_flags & SCAR_QW4_BANK_FREEZE_ONCE) != 0u && exp_wc[b] >= banks[b].cap) {
            if (freeze_spill_step[b] == UINT32_MAX) freeze_spill_step[b] = i;
            b = 0u;
        }
        if (b == 0u) {
            if (b0_seen <= shdr->sink_len) b0_first_steps[b0_seen] = i;
            b0_seen++;
        }
        if (exp_wc[b] >= banks[b].cap) {
            if (b == 0u && exp_sink_cnt < shdr->sink_len) {
                exp_sink_cnt++;
            } else if ((banks[b].policy_flags & SCAR_QW4_BANK_PROMOTE) != 0u) {
                exp_evicted = 1u;
            }
        }
        uint32_t slot = banks[b].offset + (exp_wc[b] % banks[b].cap);
        if (slot >= persisted_slots) return -1;
        exp_rbirth[slot] = i;
        exp_rtag[slot]   = ((banks[b].policy_flags & SCAR_QW4_BANK_SUPERSEDE) != 0u) ? tag : 0u;
        exp_wc[b]++;
    }

    for (uint32_t l = 0u; l < shdr->num_layers; ++l) {
        ScarQw4StateLayerDescV1 ld;
        memcpy(&ld, snap_ptr + (size_t)shdr->layer_descs_offset + (size_t)l * sizeof(ld), sizeof(ld));
        if ((ld.layer_flags & SCAR_QW4_STATE_LAYER_SCACHE) == 0u) continue;
        if (ld.sc_sink_count != exp_sink_cnt || ld.sc_evicted != exp_evicted) return -1;
        ScarQw4StateLayerLayout lay;
        if (scar_qw4_state_calc_layer_layout(shdr, &ld, &lay) != 0) return -1;
        const uint8_t* bst_p = snap_ptr + (size_t)ld.payload_offset + (size_t)lay.sc_bstate_off;
        for (uint32_t b = 0u; b < nb; ++b) {
            if ((banks[b].policy_flags & SCAR_QW4_BANK_EPHEMERAL) != 0u) continue;
            uint32_t got_wc = scar_ld_le32(bst_p + ((size_t)b * SCAR_QW4_SC_META_BANK_WORDS + SCAR_QW4_SC_META_BANK_WC_OFF) * 4u);
            if (got_wc != exp_wc[b]) return -1;
        }
        const uint8_t* rbi_p = snap_ptr + (size_t)ld.payload_offset + (size_t)lay.sc_rbirth_off;
        const uint32_t b0_cap = banks[0].cap;
        if (!b0_el || (uint64_t)exp_wc[0] <= (uint64_t)b0_cap + (uint64_t)shdr->sink_len) {
            for (uint32_t s = 0u; s < persisted_slots; ++s) {
                if (scar_ld_le32(rbi_p + (size_t)s * 4u) != exp_rbirth[s]) return -1;
            }
        } else {
            /* Bank 0 elastic full: verify strict subset of post-sink Bank-0 steps + exact protected FIFO tail in O(b0_cap log b0_cap)! */
            uint32_t sorted_rb[SCAR_QW4_MAX_RING_LEN];
            if (qw4_state_load_sorted_unique_births(rbi_p, banks[0].offset, b0_cap, (uint64_t)n_tokens, sorted_rb) != 0) {
                return -1;
            }
            const uint32_t post_sink_floor = b0_first_steps[exp_sink_cnt];
            if (post_sink_floor == UINT32_MAX || sorted_rb[0] < post_sink_floor) return -1;
            for (uint32_t t = 0u; t < b0_cap; ++t) {
                uint32_t rb = sorted_rb[t];
                uint32_t ob = (uint32_t)(rptr[rb] & SCAR_QW4_ROUTE_BANK_MASK);
                if (ob != 0u &&
                    ((banks[ob].policy_flags & SCAR_QW4_BANK_FREEZE_ONCE) == 0u || rb < freeze_spill_step[ob])) {
                    return -1;
                }
            }
            const uint32_t tail_len = scar_core_qw4_elastic_tail_len(b0_cap);
            if (exp_wc[0] < tail_len) return -1;
            for (uint32_t j = 0u; j < tail_len; ++j) {
                uint32_t exp_tail_rb = exp_rbirth[banks[0].offset + ((exp_wc[0] - tail_len + j) % b0_cap)];
                if (sorted_rb[b0_cap - tail_len + j] != exp_tail_rb) return -1;
            }
            for (uint32_t s = b0_cap; s < persisted_slots; ++s) {
                if (scar_ld_le32(rbi_p + (size_t)s * 4u) != exp_rbirth[s]) return -1;
            }
        }
        if (has_tags) {
            const uint8_t* rtg_p = snap_ptr + (size_t)ld.payload_offset + (size_t)lay.sc_rtag_off;
            for (uint32_t s = 0u; s < persisted_slots; ++s) {
                if (scar_ld_le32(rtg_p + (size_t)s * 4u) != exp_rtag[s]) return -1;
            }
        }
    }
    return 0;
}

int scar_qw4_disk_prefix_prepare_preamble_ex(
    const uint32_t* tokens,
    const uint8_t* route_ids_opt,
    const uint32_t* route_tags_opt,
    uint32_t n_tokens,
    const uint8_t* snap_buf,
    size_t snap_len,
    uint64_t uscar_fingerprint,
    uint8_t* preamble_dst,
    size_t preamble_cap,
    size_t* out_preamble_len,
    ScarQw4DiskPrefixHeaderV1* out_hdr_opt
) {
    if (out_preamble_len != NULL) *out_preamble_len = 0u;
    if (out_hdr_opt != NULL) memset(out_hdr_opt, 0, sizeof(*out_hdr_opt));
    if (tokens == NULL || snap_buf == NULL || preamble_dst == NULL) return -1;
    const int has_routes = (route_ids_opt != NULL) ? 1 : 0;
    const int has_tags   = (route_tags_opt != NULL) ? 1 : 0;
    if (has_tags && !has_routes) return -1;
    const uint32_t ver = has_tags ? SCAR_QW4_DISK_PREFIX_VERSION_V3
                                  : (has_routes ? SCAR_QW4_DISK_PREFIX_VERSION_V2 : SCAR_QW4_DISK_PREFIX_VERSION);
    size_t total = scar_qw4_disk_prefix_calc_total_bytes_ex(n_tokens, has_routes, has_tags, snap_len);
    if (total == 0u || total < snap_len) return -1;
    size_t snap_off = total - snap_len;
    if (preamble_cap < snap_off || snap_off < sizeof(ScarQw4DiskPrefixHeaderV1)) return -1;

    /* Validate inner SCARQW4S header + strict bijective version pairing + causal step_idx & routes BEFORE touching preamble_dst */
    ScarQw4StateHeaderV1 shdr;
    if (scar_qw4_state_validate_buf(snap_buf, snap_len, 1, &shdr) != 0) return -1;
    if (scar_qw4_disk_prefix_expected_version(&shdr) != ver ||
        shdr.step_idx != (uint64_t)n_tokens || shdr.vocab_size == 0u) {
        return -1;
    }
    for (uint32_t i = 0u; i < n_tokens; ++i) {
        if (tokens[i] >= shdr.vocab_size) return -1;
    }
    if (has_routes &&
        qw4_disk_prefix_verify_v2_routes(snap_buf, &shdr, route_ids_opt, route_tags_opt, NULL, n_tokens) != 0) {
        return -1;
    }

    size_t tok_bytes = (size_t)n_tokens * 4u;
    size_t key_bytes = (size_t)scar_qw4_disk_prefix_key_bytes_u64(ver, n_tokens);
    memset(preamble_dst, 0, snap_off);
    for (uint32_t i = 0u; i < n_tokens; ++i) {
        scar_st_u32(preamble_dst + sizeof(ScarQw4DiskPrefixHeaderV1) + (size_t)i * 4u, tokens[i]);
    }
    if (has_routes) {
        memcpy(preamble_dst + sizeof(ScarQw4DiskPrefixHeaderV1) + tok_bytes, route_ids_opt, (size_t)n_tokens);
    }
    if (has_tags) {
        uint8_t* tdst = preamble_dst + sizeof(ScarQw4DiskPrefixHeaderV1) + tok_bytes + (size_t)n_tokens;
        for (uint32_t i = 0u; i < n_tokens; ++i) scar_st_u32(tdst + (size_t)i * 4u, route_tags_opt[i]);
    }

    const uint8_t* key_ptr = preamble_dst + sizeof(ScarQw4DiskPrefixHeaderV1);
    ScarQw4DiskPrefixHeaderV1 h;
    memset(&h, 0, sizeof(h));
    memcpy(h.magic, SCAR_QW4_DISK_PREFIX_MAGIC, 8u);
    h.version           = ver;
    h.tokens_crc32      = scar_crc32_compute(key_ptr, key_bytes, 0u);
    h.n_tokens          = n_tokens;
    h.snap_offset       = (uint32_t)snap_off;
    h.tok_hash          = scar_hash_bytes_fnv1a64(key_ptr, key_bytes);
    h.model_geom_hash   = shdr.model_geom_hash;
    h.uscar_fingerprint = uscar_fingerprint;
    h.snap_len          = (uint64_t)snap_len;
    /* Exact chained CRC32 over [64..snap_off) (keys + zero-pad) || snap_buf[0..snap_len) without copying snap_buf! */
    uint32_t pre_crc = scar_crc32_compute(key_ptr, snap_off - sizeof(ScarQw4DiskPrefixHeaderV1), 0u);
    h.payload_crc32  = scar_crc32_compute(snap_buf, snap_len, pre_crc);
    h.hdr_crc32      = scar_crc32_compute(&h, offsetof(ScarQw4DiskPrefixHeaderV1, hdr_crc32), 0u);
    memcpy(preamble_dst, &h, sizeof(h));

    if (out_preamble_len != NULL) *out_preamble_len = snap_off;
    if (out_hdr_opt != NULL) *out_hdr_opt = h;
    return 0;
}

int scar_qw4_disk_prefix_pack_buf_ex(
    const uint32_t* tokens,
    const uint8_t* route_ids_opt,
    const uint32_t* route_tags_opt,
    uint32_t n_tokens,
    const uint8_t* snap_buf,
    size_t snap_len,
    uint64_t uscar_fingerprint,
    uint8_t* dst,
    size_t dst_cap,
    size_t* out_written
) {
    if (out_written != NULL) *out_written = 0u;
    if (tokens == NULL || snap_buf == NULL || dst == NULL) return -1;
    const int has_routes = (route_ids_opt != NULL) ? 1 : 0;
    const int has_tags   = (route_tags_opt != NULL) ? 1 : 0;
    size_t total = scar_qw4_disk_prefix_calc_total_bytes_ex(n_tokens, has_routes, has_tags, snap_len);
    if (total == 0u || dst_cap < total) return -1;
    size_t snap_off = 0u;
    if (scar_qw4_disk_prefix_prepare_preamble_ex(
            tokens, route_ids_opt, route_tags_opt, n_tokens, snap_buf, snap_len,
            uscar_fingerprint, dst, total - snap_len, &snap_off, NULL) != 0 ||
        snap_off != total - snap_len) {
        return -1;
    }
    memcpy(dst + snap_off, snap_buf, snap_len);
    if (out_written != NULL) *out_written = total;
    return 0;
}

int scar_qw4_disk_prefix_validate_buf(
    const uint8_t* buf,
    size_t byte_len,
    int verify_crc,
    ScarQw4DiskPrefixHeaderV1* out_hdr_opt,
    ScarQw4StateHeaderV1* out_state_hdr_opt
) {
    if (buf == NULL || byte_len < sizeof(ScarQw4DiskPrefixHeaderV1)) return -1;
    ScarQw4DiskPrefixHeaderV1 h;
    if (scar_qw4_disk_prefix_validate_header(buf, byte_len, (uint64_t)byte_len, &h) != 0) return -1;

    const int has_routes = (h.version >= SCAR_QW4_DISK_PREFIX_VERSION_V2) ? 1 : 0;
    const int has_tags   = (h.version == SCAR_QW4_DISK_PREFIX_VERSION_V3) ? 1 : 0;
    const uint8_t* key_ptr = buf + sizeof(ScarQw4DiskPrefixHeaderV1);
    size_t tok_bytes = (size_t)h.n_tokens * 4u;
    size_t key_bytes = (size_t)scar_qw4_disk_prefix_key_bytes_u64(h.version, h.n_tokens);

    /* Verify alignment gap [64 + key_bytes .. snap_offset) is strictly zero */
    for (size_t p = sizeof(ScarQw4DiskPrefixHeaderV1) + key_bytes; p < (size_t)h.snap_offset; ++p) {
        if (buf[p] != 0u) return -1;
    }
    if (verify_crc) {
        uint32_t tcrc = scar_crc32_compute(key_ptr, key_bytes, 0u);
        if (tcrc != h.tokens_crc32) return -1;
        uint32_t pcrc = scar_crc32_compute(
            buf + sizeof(ScarQw4DiskPrefixHeaderV1),
            byte_len - sizeof(ScarQw4DiskPrefixHeaderV1),
            0u
        );
        if (pcrc != h.payload_crc32) return -1;
    }
    if (scar_hash_bytes_fnv1a64(key_ptr, key_bytes) != h.tok_hash) return -1;

    /* Validate inner SCARQW4S structure AND strict bijective version pairing (v1/v2/v3) */
    const uint8_t* snap_ptr = buf + (size_t)h.snap_offset;
    ScarQw4StateHeaderV1 shdr;
    if (scar_qw4_state_validate_buf(snap_ptr, (size_t)h.snap_len, verify_crc, &shdr) != 0) {
        return -1;
    }
    if (scar_qw4_disk_prefix_expected_version(&shdr) != h.version ||
        shdr.model_geom_hash != h.model_geom_hash ||
        shdr.step_idx != (uint64_t)h.n_tokens ||
        shdr.vocab_size == 0u) {
        return -1;
    }
    for (uint32_t i = 0u; i < h.n_tokens; ++i) {
        uint32_t tid = scar_ld_le32(key_ptr + (size_t)i * 4u);
        if (tid >= shdr.vocab_size) return -1;
    }
    if (has_routes) {
        const uint8_t* rptr = key_ptr + tok_bytes;
        const uint8_t* tptr = has_tags ? (rptr + (size_t)h.n_tokens) : NULL;
        if (qw4_disk_prefix_verify_v2_routes(snap_ptr, &shdr, rptr, NULL, tptr, h.n_tokens) != 0) {
            return -1;
        }
    }
    if (out_hdr_opt != NULL) *out_hdr_opt = h;
    if (out_state_hdr_opt != NULL) *out_state_hdr_opt = shdr;
    return 0;
}

/* ============================================================================
 * 6. Wave D1 Single-Source Online RRR Target Synthesis & GQA-Adjoint Lift
 *    Shared identically by C99 and Apple Metal engines (zero Softmax/exp!).
 * ============================================================================ */

int scar_qw4_build_causal_fact_targets_f32(
    const float* q_obs,
    const float* y_obs,
    const float* innov_opt,
    uint32_t n_obs,
    uint32_t d_model,
    float gain,
    float* out_y_tgt
) {
    (void)q_obs;
    if (y_obs == NULL || out_y_tgt == NULL || n_obs == 0u ||
        d_model < 64u || (d_model & 63u) != 0u || d_model > SCAR_QW4_MAX_DIM) {
        return -1;
    }
    if (!scar_isfinite_f32(gain) || !(gain > 0.0f) || gain > 1.0f) return -1;
    size_t tot_elems = 0u, tot_bytes = 0u, d_f64_bytes = 0u, innov_bytes = 0u;
    if (scar_checked_mul_sz((size_t)n_obs, (size_t)d_model, &tot_elems) != 0 ||
        scar_checked_mul_sz(tot_elems, sizeof(float), &tot_bytes) != 0 ||
        scar_checked_mul_sz((size_t)d_model, sizeof(double), &d_f64_bytes) != 0 ||
        scar_checked_mul_sz((size_t)n_obs, sizeof(float), &innov_bytes) != 0 ||
        scar_byte_ranges_overlap(y_obs, tot_bytes, out_y_tgt, tot_bytes) ||
        (innov_opt != NULL && scar_byte_ranges_overlap(innov_opt, innov_bytes, out_y_tgt, tot_bytes))) {
        return -1;
    }

    double* acc_y = (double*)calloc(1u, d_f64_bytes);
    double* raw_t = (double*)malloc(d_f64_bytes);
    if (acc_y == NULL || raw_t == NULL) {
        free(acc_y);
        free(raw_t);
        return -1;
    }

    double acc_w = 0.0;
    const double inv_d = 1.0 / (double)d_model;
    for (uint32_t rev = 0u; rev < n_obs; ++rev) {
        const uint32_t t = n_obs - 1u - rev;
        const float* yt = y_obs + (size_t)t * (size_t)d_model;
        float* dst_t    = out_y_tgt + (size_t)t * (size_t)d_model;

        double ref_sq = 0.0;
        double raw_sq = 0.0;
        const double inv_w = (acc_w > 0.0) ? (1.0 / acc_w) : 0.0;
        for (uint32_t c = 0u; c < d_model; ++c) {
            double yc = (double)scar_core_sanitize_f32(yt[c]);
            ref_sq += yc * yc;
            double tr = (rev == 0u) ? yc : (acc_y[c] * inv_w - yc);
            if (!scar_isfinite_f64(tr)) tr = 0.0;
            raw_t[c] = tr;
            raw_sq += tr * tr;
        }
        double rms_ref = sqrt(ref_sq * inv_d);
        double rms_raw = sqrt(raw_sq * inv_d);
        double scale = 0.0;
        if (scar_isfinite_f64(rms_ref) && scar_isfinite_f64(rms_raw) && rms_ref > 0.0 && rms_raw > 0.0) {
            double cap_ratio = ((double)gain * rms_ref) / rms_raw;
            scale = (cap_ratio < 1.0) ? cap_ratio : 1.0;
        }
        for (uint32_t c = 0u; c < d_model; ++c) {
            double v = raw_t[c] * scale;
            dst_t[c] = scar_isfinite_f64(v) ? scar_clamp_f64_to_f32(v) : 0.0f;
        }

        double wt = 0.5 + 0.5 * (double)scar_core_clamp_unit_f32((innov_opt != NULL) ? innov_opt[t] : 0.0f);
        for (uint32_t c = 0u; c < d_model; ++c) {
            acc_y[c] += wt * (double)scar_core_sanitize_f32(yt[c]);
        }
        acc_w += wt;
    }

    free(acc_y);
    free(raw_t);
    return 0;
}

int scar_qw4_gqa_lift_kv_to_d_f32(
    const float* k_ev,
    const float* v_ev,
    uint32_t hkv,
    uint32_t n_kv,
    uint32_t n_q,
    uint32_t hd,
    uint32_t d_model,
    float gain,
    float* out_q_d,
    float* out_y_d
) {
    if (k_ev == NULL || v_ev == NULL || out_q_d == NULL || out_y_d == NULL) return -1;
    if (n_kv == 0u || n_q < n_kv || (n_q % n_kv) != 0u || hkv >= n_kv || hd == 0u ||
        d_model < 64u || (d_model & 63u) != 0u || d_model > SCAR_QW4_MAX_DIM) {
        return -1;
    }
    if (!scar_isfinite_f32(gain) || !(gain > 0.0f) || gain > 1.0f) return -1;
    size_t d_f64_bytes = 0u, d_f32_bytes = 0u;
    if (scar_checked_mul_sz((size_t)d_model, sizeof(double), &d_f64_bytes) != 0 ||
        scar_checked_mul_sz((size_t)d_model, sizeof(float), &d_f32_bytes) != 0 ||
        scar_byte_ranges_overlap(out_q_d, d_f32_bytes, out_y_d, d_f32_bytes)) {
        return -1;
    }
    if (scar_core_qw4_uscar_per_kv_enabled(n_kv, hd, d_model)) {
        memset(out_q_d, 0, d_f32_bytes);
        memset(out_y_d, 0, d_f32_bytes);
        const size_t base = (size_t)hkv * (size_t)hd;
        for (uint32_t c = 0u; c < hd; ++c) {
            out_q_d[base + (size_t)c] = scar_core_sanitize_f32(k_ev[c]);
            out_y_d[base + (size_t)c] = scar_clamp_f64_to_f32(
                (double)scar_core_sanitize_f32(v_ev[c]) * (double)gain);
        }
        float qn = scar_unit_row_2e_f32(out_q_d + base, out_q_d + base, (int)hd, SCAR_UNIT_NORM_EPS_F32);
        if (!(qn > 0.0f)) {
            memset(out_q_d, 0, d_f32_bytes);
            memset(out_y_d, 0, d_f32_bytes);
            return -1;
        }
        return 0;
    }

    uint64_t o_in64 = (uint64_t)n_q * (uint64_t)hd;
    if (o_in64 < (uint64_t)d_model || o_in64 > (uint64_t)UINT32_MAX || (o_in64 % (uint64_t)d_model) != 0ULL) return -1;
    uint64_t q_fold64 = (uint64_t)scar_core_qw4_uscar_q_fold((uint32_t)o_in64, d_model);

    double q_stack[4096];
    double v_stack[4096];
    double* q_acc = (d_model <= 4096u) ? q_stack : (double*)malloc(d_f64_bytes);
    double* v_acc = (d_model <= 4096u) ? v_stack : (double*)malloc(d_f64_bytes);
    if (q_acc == NULL || v_acc == NULL) {
        if (q_acc && q_acc != q_stack) free(q_acc);
        if (v_acc && v_acc != v_stack) free(v_acc);
        return -1;
    }
    memset(q_acc, 0, d_f64_bytes);
    memset(v_acc, 0, d_f64_bytes);

    const uint32_t gqa_rep = n_q / n_kv;
    const uint32_t hq0 = hkv * gqa_rep;
    for (uint32_t r = 0u; r < gqa_rep; ++r) {
        const uint64_t base_idx = (uint64_t)(hq0 + r) * (uint64_t)hd;
        for (uint32_t c = 0u; c < hd; ++c) {
            const uint32_t d = (uint32_t)((base_idx + (uint64_t)c) % (uint64_t)d_model);
            q_acc[d] += (double)scar_core_sanitize_f32(k_ev[c]);
            v_acc[d] += (double)scar_core_sanitize_f32(v_ev[c]);
        }
    }

    const double inv_qf = 1.0 / (double)q_fold64;
    for (uint32_t d = 0u; d < d_model; ++d) {
        out_q_d[d] = scar_clamp_f64_to_f32(q_acc[d] * inv_qf);
        out_y_d[d] = scar_clamp_f64_to_f32(v_acc[d] * inv_qf * (double)gain);
    }
    if (q_acc != q_stack) free(q_acc);
    if (v_acc != v_stack) free(v_acc);

    float qn = scar_unit_row_2e_f32(out_q_d, out_q_d, (int)d_model, SCAR_UNIT_NORM_EPS_F32);
    if (!(qn > 0.0f)) {
        memset(out_q_d, 0, d_f32_bytes);
        memset(out_y_d, 0, d_f32_bytes);
        return -1;
    }
    return 0;
}

typedef struct {
    float    birth;
    float    sal;
    uint32_t hkv;
    uint32_t slot;
} ScarQw4DrainEntryRef;

typedef struct {
    uint32_t hkv;
    uint32_t count;
    float    sal_sum;
    uint32_t members[SCAR_QW4_USCAR_CLUSTER_MAX_OBS];
} ScarQw4DrainCluster;

static int scar_qw4_cmp_drain_entry_asc(const void* a, const void* b) {
    const ScarQw4DrainEntryRef* ea = (const ScarQw4DrainEntryRef*)a;
    const ScarQw4DrainEntryRef* eb = (const ScarQw4DrainEntryRef*)b;
    if (ea->birth < eb->birth) return -1;
    if (ea->birth > eb->birth) return  1;
    if (ea->hkv   < eb->hkv)   return -1;
    if (ea->hkv   > eb->hkv)   return  1;
    if (ea->slot  < eb->slot)  return -1;
    if (ea->slot  > eb->slot)  return  1;
    return 0;
}

static int scar_qw4_cmp_drain_entry_sal_desc(const void* a, const void* b) {
    const ScarQw4DrainEntryRef* ea = (const ScarQw4DrainEntryRef*)a;
    const ScarQw4DrainEntryRef* eb = (const ScarQw4DrainEntryRef*)b;
    if (ea->sal   > eb->sal)   return -1;
    if (ea->sal   < eb->sal)   return  1;
    if (ea->birth > eb->birth) return -1;
    if (ea->birth < eb->birth) return  1;
    if (ea->slot  < eb->slot)  return -1;
    if (ea->slot  > eb->slot)  return  1;
    return 0;
}

static int scar_qw4_cmp_drain_cluster_desc(const void* a, const void* b) {
    const ScarQw4DrainCluster* ca = (const ScarQw4DrainCluster*)a;
    const ScarQw4DrainCluster* cb = (const ScarQw4DrainCluster*)b;
    if (ca->sal_sum    > cb->sal_sum)    return -1;
    if (ca->sal_sum    < cb->sal_sum)    return  1;
    if (ca->count      > cb->count)      return -1;
    if (ca->count      < cb->count)      return  1;
    if (ca->members[0] < cb->members[0]) return -1;
    if (ca->members[0] > cb->members[0]) return  1;
    return 0;
}

/* Single-source drain window minter with store-full vs I/O-error disambiguation (shared by legacy & per-KV drain).
 * Returns: 1 = minted, 0 = clean stop on store_full (*out_should_clear_ring = 1), -1 = real I/O or validation error. */
static int qw4_drain_mint_window(
    ScarMmapView* uscar_mm,
    const float* q_mat,
    const float* y_mat,
    uint32_t valid,
    float kappa,
    int upgrade_top_m,
    uint32_t* io_rr_idx,
    int* out_should_clear_ring,
    uint32_t* io_minted_windows,
    uint32_t* io_total_drained,
    uint64_t* io_last_hash
) {
    UScarStatsV2 st_pre;
    int has_pre = (uscar_v2_get_stats(uscar_mm, &st_pre) == 0) ? 1 : 0;
    uint64_t chash = SCAR_QW4_RRR_DRAIN_HASH_BASE +
                     (uint64_t)(*io_rr_idx % SCAR_QW4_RRR_DRAIN_RING_HASHES);
    uint16_t r_use = (valid < SCAR_QW4_USCAR_DEFAULT_RANK)
        ? (uint16_t)valid : (uint16_t)SCAR_QW4_USCAR_DEFAULT_RANK;
    int mrc = uscar_v2_mint_rrr_cartridge(
        uscar_mm, chash, q_mat, y_mat, (int)valid,
        r_use, SCAR_QW4_USCAR_RIDGE_LAMBDA_F32, kappa);
    if (mrc != 0) {
        UScarStatsV2 st_post;
        if (has_pre && uscar_v2_get_stats(uscar_mm, &st_post) == 0 &&
            st_post.state_fp == st_pre.state_fp && st_post.free_slots == 0u) {
            *out_should_clear_ring = 1;
            return 0;
        }
        return -1;
    }
    if (upgrade_top_m && *io_minted_windows == 0u &&
        uscar_mm->base_ptr != NULL && uscar_mm->byte_len >= sizeof(UScarHeaderV2)) {
        UScarHeaderV2 uh_chk;
        memcpy(&uh_chk, uscar_mm->base_ptr, sizeof(uh_chk));
        uint16_t eff_m = ((uint32_t)SCAR_USCAR_TOP_M_MAX <= uh_chk.num_buckets)
            ? (uint16_t)SCAR_USCAR_TOP_M_MAX : (uint16_t)uh_chk.num_buckets;
        /* Upgrade PoC per-KV store top_m_buckets to min(SCAR_USCAR_TOP_M_MAX=6, num_buckets) once; fail closed on error. */
        if (uh_chk.top_m_buckets != eff_m &&
            uscar_v2_set_top_m_buckets(uscar_mm, (uint16_t)SCAR_USCAR_TOP_M_MAX) != 0) {
            return -1;
        }
    }
    *io_rr_idx = *io_rr_idx + 1u;
    (*io_minted_windows)++;
    (*io_total_drained) += valid;
    *io_last_hash = chash;
    return 1;
}

int scar_qw4_drain_biorth_ring_to_uscar(
    ScarMmapView* uscar_mm,
    const float* drain_buf,
    const uint32_t* drain_meta,
    uint32_t n_kv,
    uint32_t n_q,
    uint32_t hd,
    uint32_t d_model,
    uint32_t min_batch,
    uint32_t* io_rr_idx,
    int* out_should_clear_ring,
    uint32_t* out_drained_opt,
    uint64_t* out_hash_opt
) {
    if (out_should_clear_ring != NULL) *out_should_clear_ring = 0;
    if (out_drained_opt != NULL) *out_drained_opt = 0u;
    if (out_hash_opt != NULL) *out_hash_opt = 0ULL;
    if (uscar_mm == NULL || drain_buf == NULL || drain_meta == NULL || io_rr_idx == NULL ||
        out_should_clear_ring == NULL || n_kv == 0u || n_q < n_kv || (n_q % n_kv) != 0u ||
        hd == 0u || hd > SCAR_QW4_MAX_HEAD_DIM ||
        d_model < 64u || (d_model & 63u) != 0u || d_model > SCAR_QW4_MAX_DIM) {
        return -1;
    }

    uint64_t o_in64 = (uint64_t)n_q * (uint64_t)hd;
    if (o_in64 < (uint64_t)d_model || (o_in64 % (uint64_t)d_model) != 0ULL) {
        return -1;
    }

    const uint32_t eff_min = (min_batch == 0u) ? SCAR_QW4_RRR_DRAIN_MIN_BATCH : min_batch;
    const size_t rec_floats = (size_t)scar_core_qw4_rrr_drain_rec_floats(hd);
    size_t dr_buf_bytes = 0u, dr_meta_bytes = 0u;
    if (scar_qw4_calc_drain_ring_sizes(n_kv, hd, 0u, &dr_buf_bytes, &dr_meta_bytes) != 0) {
        return -1;
    }

    uint64_t total64 = 0ULL;
    uint32_t max_cnt = 0u;
    for (uint32_t hkv = 0u; hkv < n_kv; ++hkv) {
        uint32_t c = drain_meta[hkv];
        if (c > SCAR_QW4_RRR_DRAIN_RING_CAP) c = SCAR_QW4_RRR_DRAIN_RING_CAP;
        if (c > max_cnt) max_cnt = c;
        total64 += (uint64_t)c;
    }
    if (total64 < (uint64_t)eff_min) return 0;
    if (!scar_u64_fits_size_t(total64)) return -1;
    const size_t total = (size_t)total64;

    const int per_kv = scar_core_qw4_uscar_per_kv_enabled(n_kv, hd, d_model);
    const uint32_t win_obs      = SCAR_QW4_RRR_DRAIN_WINDOW_OBS;
    const uint32_t min_tail     = SCAR_QW4_RRR_DRAIN_MIN_BATCH;
    const uint32_t max_win      = win_obs + min_tail - 1u; /* 23 <= 64 */
    const uint32_t max_tot_wins = SCAR_QW4_RRR_DRAIN_MAX_WINDOWS;

    size_t mat_bytes = 0u;
    if (scar_checked_mul3_sz((size_t)max_win, (size_t)d_model, sizeof(float), &mat_bytes) != 0) {
        return -1;
    }
    float* q_mat = (float*)calloc(1u, mat_bytes);
    float* y_mat = (float*)calloc(1u, mat_bytes);
    if (!q_mat || !y_mat) {
        free(q_mat);
        free(y_mat);
        return -1;
    }

    int rc = 0;
    uint32_t minted_windows = 0u;
    uint32_t total_drained  = 0u;
    uint64_t last_hash      = 0ULL;

    if (!per_kv) {
        /* Legacy full-D fallback for tight MHA (n_kv*hd + 32 > d_model). */
        size_t refs_bytes = 0u;
        if (scar_checked_mul_sz(total, sizeof(ScarQw4DrainEntryRef), &refs_bytes) != 0) {
            free(q_mat); free(y_mat);
            return -1;
        }
        ScarQw4DrainEntryRef* refs = (ScarQw4DrainEntryRef*)malloc(refs_bytes);
        if (refs == NULL) {
            free(q_mat); free(y_mat);
            return -1;
        }
        size_t n_refs = 0u;
        for (uint32_t hkv = 0u; hkv < n_kv; ++hkv) {
            uint32_t cnt = drain_meta[hkv];
            if (cnt > SCAR_QW4_RRR_DRAIN_RING_CAP) cnt = SCAR_QW4_RRR_DRAIN_RING_CAP;
            for (uint32_t s = 0u; s < cnt; ++s) {
                const float* rec = drain_buf +
                    ((size_t)hkv * (size_t)SCAR_QW4_RRR_DRAIN_RING_CAP + (size_t)s) * rec_floats;
                float b_raw = rec[2u * (size_t)hd];
                refs[n_refs].birth = (scar_isfinite_f32(b_raw) && b_raw > 0.0f) ? b_raw : 0.0f;
                refs[n_refs].sal   = 0.0f;
                refs[n_refs].hkv   = hkv;
                refs[n_refs].slot  = s;
                n_refs++;
            }
        }
        if (n_refs > 1u) {
            qsort(refs, n_refs, sizeof(ScarQw4DrainEntryRef), scar_qw4_cmp_drain_entry_asc);
        }
        const size_t seg_max_sel = (size_t)max_tot_wins * (size_t)win_obs + (size_t)(min_tail - 1u);
        const size_t n_sel       = (n_refs <= seg_max_sel) ? n_refs : seg_max_sel;
        size_t pos = 0u;
        while (pos < n_sel) {
            size_t rem = n_sel - pos;
            size_t wlen = (rem < (size_t)(win_obs + min_tail)) ? rem : (size_t)win_obs;
            uint32_t valid = 0u;
            for (size_t j = 0u; j < wlen && valid < max_win; ++j) {
                size_t k = pos + j;
                size_t rlocal = (n_refs <= seg_max_sel)
                    ? k : (size_t)(((uint64_t)k * (uint64_t)n_refs) / (uint64_t)n_sel);
                if (rlocal >= n_refs) rlocal = n_refs - 1u;
                const ScarQw4DrainEntryRef* er = &refs[rlocal];
                const float* rec = drain_buf +
                    ((size_t)er->hkv * (size_t)SCAR_QW4_RRR_DRAIN_RING_CAP + (size_t)er->slot) * rec_floats;
                if (scar_qw4_gqa_lift_kv_to_d_f32(
                        rec, rec + (size_t)hd, er->hkv, n_kv, n_q, hd, d_model,
                        SCAR_QW4_USCAR_DRAIN_GAIN_F32,
                        q_mat + (size_t)valid * (size_t)d_model,
                        y_mat + (size_t)valid * (size_t)d_model) == 0) {
                    valid++;
                }
            }
            pos += wlen;
            if (valid == 0u) continue;
            int wrc = qw4_drain_mint_window(
                uscar_mm, q_mat, y_mat, valid, SCAR_QW4_USCAR_DRAIN_KAPPA_F32, 0,
                io_rr_idx, out_should_clear_ring, &minted_windows, &total_drained, &last_hash);
            if (wrc <= 0) {
                if (wrc < 0) rc = -1;
                break;
            }
        }
        free(refs);
    } else {
        /* Wave L2 (L-A/R3): Per-hkv salience-sorted greedy spherical clustering (cos >= 0.55, cap 16)
         * + empirical adaptive kappa_c = clamp(c_min - 0.08, 0.35, 0.65) + fair head round-robin (<= 8 mints).
         * unit_keys, sum_vecs & cent_vecs are ALL reused per head (sized to max_cnt * hd -> up to n_kv x smaller!). */
        size_t head_arr_bytes = 0u, cl_bytes = 0u, per_head_bytes = 0u;
        if (scar_checked_mul3_sz(3u, (size_t)n_kv, sizeof(uint32_t), &head_arr_bytes) != 0 ||
            scar_checked_mul_sz(total, sizeof(ScarQw4DrainCluster), &cl_bytes) != 0 ||
            scar_checked_mul3_sz((size_t)max_cnt, (size_t)hd, sizeof(float), &per_head_bytes) != 0) {
            free(q_mat); free(y_mat);
            return -1;
        }
        uint32_t*            h_cl_arr  = (uint32_t*)calloc(1u, head_arr_bytes);
        ScarQw4DrainCluster* clusters  = (ScarQw4DrainCluster*)calloc(1u, cl_bytes);
        float*               unit_keys = (float*)malloc(per_head_bytes);
        float*               sum_vecs  = (float*)malloc(per_head_bytes);
        float*               cent_vecs = (float*)malloc(per_head_bytes);
        if (!h_cl_arr || !clusters || !unit_keys || !sum_vecs || !cent_vecs) {
            free(h_cl_arr); free(clusters);
            free(unit_keys); free(sum_vecs); free(cent_vecs);
            free(q_mat); free(y_mat);
            return -1;
        }
        uint32_t* h_cl_off = h_cl_arr;
        uint32_t* h_cl_cnt = h_cl_arr + (size_t)n_kv;
        uint32_t* h_cl_cur = h_cl_arr + 2u * (size_t)n_kv;
        ScarQw4DrainEntryRef h_refs[SCAR_QW4_RRR_DRAIN_RING_CAP];

        uint32_t tot_cl = 0u;
        for (uint32_t hkv = 0u; hkv < n_kv; ++hkv) {
            h_cl_off[hkv] = tot_cl;
            uint32_t cnt = drain_meta[hkv];
            if (cnt > SCAR_QW4_RRR_DRAIN_RING_CAP) cnt = SCAR_QW4_RRR_DRAIN_RING_CAP;
            uint32_t n_valid = 0u;
            for (uint32_t s = 0u; s < cnt; ++s) {
                const float* rec = drain_buf +
                    ((size_t)hkv * (size_t)SCAR_QW4_RRR_DRAIN_RING_CAP + (size_t)s) * rec_floats;
                float* ku = unit_keys + (size_t)n_valid * (size_t)hd;
                float kn = scar_unit_row_2e_f32(rec, ku, (int)hd, SCAR_UNIT_NORM_EPS_F32);
                if (!(kn > 0.0f)) continue;
                float b_raw = rec[2u * (size_t)hd];
                float s_raw = rec[2u * (size_t)hd + 1u];
                h_refs[n_valid].birth = (scar_isfinite_f32(b_raw) && b_raw > 0.0f) ? b_raw : 0.0f;
                h_refs[n_valid].sal   = (scar_isfinite_f32(s_raw) && s_raw > 0.0f) ? s_raw : 0.0f;
                h_refs[n_valid].hkv   = n_valid; /* local index into per-head unit_keys[0..max_cnt-1] */
                h_refs[n_valid].slot  = s;
                n_valid++;
            }
            if (n_valid == 0u) continue;
            if (n_valid > 1u) {
                qsort(h_refs, (size_t)n_valid, sizeof(ScarQw4DrainEntryRef), scar_qw4_cmp_drain_entry_sal_desc);
            }
            const uint32_t c_base = tot_cl;
            for (uint32_t i = 0u; i < n_valid; ++i) {
                const float* ki = unit_keys + (size_t)h_refs[i].hkv * (size_t)hd;
                uint32_t best_c = UINT32_MAX;
                float    best_cos = SCAR_QW4_USCAR_CLUSTER_COS_F32;
                for (uint32_t ci = c_base; ci < tot_cl; ++ci) {
                    if (clusters[ci].count >= SCAR_QW4_USCAR_CLUSTER_MAX_OBS) continue;
                    const float* cc = cent_vecs + (size_t)(ci - c_base) * (size_t)hd;
                    double dot = 0.0;
                    for (uint32_t d = 0u; d < hd; ++d) dot += (double)ki[d] * (double)cc[d];
                    float cf = (float)dot;
                    if (cf >= best_cos) {
                        best_cos = cf;
                        best_c   = ci;
                    }
                }
                if (best_c != UINT32_MAX) {
                    ScarQw4DrainCluster* cl = &clusters[best_c];
                    cl->members[cl->count++] = h_refs[i].slot;
                    cl->sal_sum += h_refs[i].sal;
                    size_t loc_off = (size_t)(best_c - c_base) * (size_t)hd;
                    float* sv = sum_vecs  + loc_off;
                    float* cv = cent_vecs + loc_off;
                    for (uint32_t d = 0u; d < hd; ++d) sv[d] += ki[d];
                    (void)scar_unit_row_2e_f32(sv, cv, (int)hd, SCAR_UNIT_NORM_EPS_F32);
                } else {
                    ScarQw4DrainCluster* cl = &clusters[tot_cl];
                    cl->hkv        = hkv;
                    cl->count      = 1u;
                    cl->sal_sum    = h_refs[i].sal;
                    cl->members[0] = h_refs[i].slot;
                    size_t loc_off = (size_t)(tot_cl - c_base) * (size_t)hd;
                    memcpy(sum_vecs  + loc_off, ki, (size_t)hd * sizeof(float));
                    memcpy(cent_vecs + loc_off, ki, (size_t)hd * sizeof(float));
                    tot_cl++;
                }
            }
            h_cl_cnt[hkv] = tot_cl - c_base;
            if (h_cl_cnt[hkv] > 1u) {
                qsort(clusters + c_base, (size_t)h_cl_cnt[hkv], sizeof(ScarQw4DrainCluster), scar_qw4_cmp_drain_cluster_desc);
            }
        }

        /* Fair round-robin across active KV heads (highest-salience clusters first, <= max_tot_wins). */
        uint32_t sel_idx[SCAR_QW4_RRR_DRAIN_MAX_WINDOWS];
        uint32_t n_sel_cl = 0u;
        const uint32_t rr_h0 = (*io_rr_idx) % n_kv;
        int progressed = 1;
        while (n_sel_cl < max_tot_wins && progressed) {
            progressed = 0;
            for (uint32_t step = 0u; step < n_kv && n_sel_cl < max_tot_wins; ++step) {
                uint32_t hkv = (rr_h0 + step) % n_kv;
                if (h_cl_cur[hkv] < h_cl_cnt[hkv]) {
                    sel_idx[n_sel_cl++] = h_cl_off[hkv] + h_cl_cur[hkv];
                    h_cl_cur[hkv]++;
                    progressed = 1;
                }
            }
        }

        float* pole_h = sum_vecs; /* dead after clustering; per_head_bytes >= hd * sizeof(float) & wiped below */
        for (uint32_t si = 0u; si < n_sel_cl; ++si) {
            const ScarQw4DrainCluster* cl = &clusters[sel_idx[si]];
            uint32_t valid = 0u;
            const size_t h_off = (size_t)cl->hkv * (size_t)hd;
            memset(pole_h, 0, (size_t)hd * sizeof(float));
            for (uint32_t j = 0u; j < cl->count && valid < max_win; ++j) {
                const float* rec = drain_buf +
                    ((size_t)cl->hkv * (size_t)SCAR_QW4_RRR_DRAIN_RING_CAP + (size_t)cl->members[j]) * rec_floats;
                float* q_row = q_mat + (size_t)valid * (size_t)d_model;
                if (scar_qw4_gqa_lift_kv_to_d_f32(
                        rec, rec + (size_t)hd, cl->hkv, n_kv, n_q, hd, d_model,
                        SCAR_QW4_USCAR_DRAIN_GAIN_F32,
                        q_row,
                        y_mat + (size_t)valid * (size_t)d_model) == 0) {
                    if (cl->count > 1u) {
                        const float* ku = q_row + h_off;
                        for (uint32_t d = 0u; d < hd; ++d) pole_h[d] += ku[d];
                    }
                    valid++;
                }
            }
            if (valid == 0u) continue;
            float c_min = 1.0f;
            if (valid > 1u && scar_unit_row_2e_f32(pole_h, pole_h, (int)hd, SCAR_UNIT_NORM_EPS_F32) > 0.0f) {
                for (uint32_t i = 0u; i < valid; ++i) {
                    const float* ku = q_mat + (size_t)i * (size_t)d_model + h_off;
                    double dot = 0.0;
                    for (uint32_t d = 0u; d < hd; ++d) dot += (double)ku[d] * (double)pole_h[d];
                    if ((float)dot < c_min) c_min = (float)dot;
                }
            }
            float kappa_c = scar_core_qw4_uscar_adaptive_kappa_f32(c_min, valid);
            int wrc = qw4_drain_mint_window(
                uscar_mm, q_mat, y_mat, valid, kappa_c, 1,
                io_rr_idx, out_should_clear_ring, &minted_windows, &total_drained, &last_hash);
            if (wrc <= 0) {
                if (wrc < 0) rc = -1;
                break;
            }
        }

        scar_secure_zero_mem(unit_keys, per_head_bytes);
        scar_secure_zero_mem(sum_vecs,  per_head_bytes);
        scar_secure_zero_mem(cent_vecs, per_head_bytes);
        free(h_cl_arr); free(clusters);
        free(unit_keys); free(sum_vecs); free(cent_vecs);
    }

    if (rc == 0) {
        *out_should_clear_ring = 1;
        if (minted_windows > 0u) {
            if (out_drained_opt != NULL) *out_drained_opt = total_drained;
            if (out_hash_opt != NULL)    *out_hash_opt    = last_hash;
            rc = 1;
        }
    }

    scar_secure_zero_mem(q_mat, mat_bytes);
    scar_secure_zero_mem(y_mat, mat_bytes);
    free(q_mat);
    free(y_mat);
    return rc;
}

/* Stage B-2 / Wave 2M-3 DRY (H4c): Shared C99 + Metal + CUDA packed capture-row unpack -> causal target build -> RRR mint -> anti-DSE wipe. */
int scar_qw4_uscar_mint_from_cap_rows(
    ScarMmapView* rw_mm,
    UScarHeaderV2* io_hdr_opt,
    const float* cap_rows,
    uint32_t n_obs,
    uint32_t d_model,
    uint64_t cartridge_hash,
    uint16_t r_use,
    float ridge_lambda,
    float horizon_kappa,
    int* out_host_mutated_opt
) {
    if (out_host_mutated_opt != NULL) *out_host_mutated_opt = 0;
    if (rw_mm == NULL || cap_rows == NULL ||
        n_obs == 0u || n_obs > (uint32_t)INT_MAX ||
        d_model == 0u || d_model > (UINT32_MAX - SCAR_QW4_USCAR_CAP_ROW_PAD_FLOATS) / 2u) {
        return -1;
    }
    const size_t row_f = (size_t)scar_core_qw4_uscar_cap_row_floats(d_model);
    size_t mat_bytes = 0u, innov_bytes = 0u;
    if (scar_checked_mul3_sz((size_t)n_obs, (size_t)d_model, sizeof(float), &mat_bytes) != 0 ||
        scar_checked_mul_sz((size_t)n_obs, sizeof(float), &innov_bytes) != 0) {
        return -1;
    }
    float* q_obs = (float*)calloc(1u, mat_bytes);
    float* y_obs = (float*)calloc(1u, mat_bytes);
    float* y_tgt = (float*)calloc(1u, mat_bytes);
    float* innov = (float*)calloc(1u, innov_bytes);
    if (q_obs == NULL || y_obs == NULL || y_tgt == NULL || innov == NULL) {
        free(q_obs); free(y_obs); free(y_tgt); free(innov);
        return -1;
    }

    const size_t d_bytes = (size_t)d_model * sizeof(float);
    for (uint32_t i = 0u; i < n_obs; ++i) {
        const float* row = cap_rows + (size_t)i * row_f;
        memcpy(q_obs + (size_t)i * (size_t)d_model, row, d_bytes);
        memcpy(y_obs + (size_t)i * (size_t)d_model, row + (size_t)d_model, d_bytes);
        innov[i] = row[2u * (size_t)d_model];
    }

    int rc = -1;
    if (scar_qw4_build_causal_fact_targets_f32(
            q_obs, y_obs, innov, n_obs, d_model, SCAR_QW4_USCAR_TARGET_GAIN_F32, y_tgt) == 0) {
        uint64_t pre_fp = 0ULL;
        const uint32_t pre_crc = (io_hdr_opt != NULL) ? io_hdr_opt->payload_crc32 : 0u;
        if (out_host_mutated_opt != NULL) {
            (void)uscar_v2_compute_state_fingerprint(rw_mm->base_ptr, rw_mm->byte_len, &pre_fp);
        }
        rc = uscar_v2_mint_rrr_cartridge(
            rw_mm, cartridge_hash, q_obs, y_tgt,
            (int)n_obs, r_use, ridge_lambda, horizon_kappa);
        if (io_hdr_opt != NULL) {
            scar_qw4_uscar_refresh_hdr(rw_mm, io_hdr_opt);
        }
        if (out_host_mutated_opt != NULL) {
            uint64_t post_fp = 0ULL;
            (void)uscar_v2_compute_state_fingerprint(rw_mm->base_ptr, rw_mm->byte_len, &post_fp);
            if (post_fp != pre_fp || (io_hdr_opt != NULL && io_hdr_opt->payload_crc32 != pre_crc)) {
                *out_host_mutated_opt = 1;
            }
        }
    }

    scar_secure_zero_mem(q_obs, mat_bytes);
    scar_secure_zero_mem(y_obs, mat_bytes);
    scar_secure_zero_mem(y_tgt, mat_bytes);
    scar_secure_zero_mem(innov, innov_bytes);
    free(q_obs);
    free(y_obs);
    free(y_tgt);
    free(innov);
    return rc;
}

/* Single-source Law-1 raw tensor byte-size + IEEE-754 finiteness validator (RAW_FP32 / RAW_FP16 / RAW_I64). */
int scar_qw4_validate_raw_tensor_bytes(
    const uint8_t* ptr,
    size_t byte_len,
    uint32_t rows,
    uint32_t cols,
    uint32_t kind
) {
    if (ptr == NULL || rows == 0u || cols == 0u) return -1;
    uint64_t elem_bytes = 0ULL;
    if (kind == SCAR_QW4_TKIND_RAW_FP32)      elem_bytes = 4ULL;
    else if (kind == SCAR_QW4_TKIND_RAW_FP16) elem_bytes = 2ULL;
    else if (kind == SCAR_QW4_TKIND_RAW_I64)  elem_bytes = 8ULL;
    else return -1;

    uint64_t rc = (uint64_t)rows * (uint64_t)cols;
    uint64_t need = 0ULL;
    if (scar_checked_mul3_u64((uint64_t)rows, (uint64_t)cols, elem_bytes, &need) != 0 ||
        !scar_u64_fits_size_t(need) ||
        byte_len != (size_t)need) {
        return -1;
    }
    if (kind == SCAR_QW4_TKIND_RAW_FP32) {
        for (uint64_t i = 0ULL; i < rc; ++i) {
            float v = scar_bits_to_f32(scar_ld_le32(ptr + (size_t)(i * 4ULL)));
            if (!scar_isfinite_f32(v)) return -1;
        }
    } else if (kind == SCAR_QW4_TKIND_RAW_FP16) {
        for (uint64_t i = 0ULL; i < rc; ++i) {
            uint16_t h = scar_ld_le16(ptr + (size_t)(i * 2ULL));
            if ((h & 0x7C00u) == 0x7C00u) return -1;
        }
    }
    return 0;
}

/* ============================================================================
 * 7. SCARQW4C — Empirical MoE Channel RMS & Router Mass Container (Law 1 & Law 8)
 * ============================================================================ */

static inline int scar_qw4_calib_bits_is_nonneg_finite_u32(uint32_t u) {
    return (u == 0u || scar_core_f32_bits_is_pos_finite(u)) ? 1 : 0;
}

static int scar_qw4_calib_validate_raw_f32_nonneg(const void* src, size_t count) {
    const uint8_t* p = (const uint8_t*)src;
    for (size_t i = 0u; i < count; ++i) {
        if (!scar_qw4_calib_bits_is_nonneg_finite_u32(scar_ld_u32(p + i * 4u))) return -1;
    }
    return 0;
}

static int scar_qw4_calib_validate_le32_nonneg_padded(
    const uint8_t* ptr,
    uint64_t count64,
    uint64_t raw_bytes64,
    uint64_t aligned_bytes64
) {
    for (uint64_t i = 0ULL; i < count64; ++i) {
        if (!scar_qw4_calib_bits_is_nonneg_finite_u32(scar_ld_le32(ptr + (size_t)(i * 4ULL)))) return -1;
    }
    for (uint64_t b = raw_bytes64; b < aligned_bytes64; ++b) {
        if (ptr[(size_t)b] != 0u) return -1;
    }
    return 0;
}

size_t scar_qw4_calib_pack_to_buf(
    uint32_t num_layers,
    uint32_t d_model,
    uint32_t num_experts,
    uint32_t num_tokens,
    const float* gu_col_rms,
    const float* exp_mass_opt,
    uint8_t* dst,
    size_t dst_cap
) {
    if (!scar_qw4_calib_geom_valid(num_layers, d_model, num_experts, num_tokens) ||
        gu_col_rms == NULL || (num_experts > 0u && exp_mass_opt == NULL)) {
        return 0u;
    }
    size_t gu_cnt = 0u, gu_bytes = 0u, exp_cnt = 0u, exp_bytes = 0u;
    if (scar_checked_mul_sz((size_t)num_layers, (size_t)d_model, &gu_cnt) != 0 ||
        scar_checked_mul_sz(gu_cnt, sizeof(float), &gu_bytes) != 0 ||
        scar_checked_mul_sz((size_t)num_layers, (size_t)num_experts, &exp_cnt) != 0 ||
        scar_checked_mul_sz(exp_cnt, sizeof(float), &exp_bytes) != 0) {
        return 0u;
    }
    if (scar_qw4_calib_validate_raw_f32_nonneg(gu_col_rms, gu_cnt) != 0) return 0u;
    if (exp_cnt > 0u && scar_qw4_calib_validate_raw_f32_nonneg(exp_mass_opt, exp_cnt) != 0) return 0u;

    uint64_t gu_aligned  = SCAR_ALIGN64_U64((uint64_t)gu_bytes);
    uint64_t exp_aligned = SCAR_ALIGN64_U64((uint64_t)exp_bytes);
    uint64_t total64     = 64ULL;
    if (scar_checked_add_u64(&total64, gu_aligned) != 0 ||
        scar_checked_add_u64(&total64, exp_aligned) != 0 ||
        !scar_u64_fits_size_t(total64)) {
        return 0u;
    }
    size_t total = (size_t)total64;
    if (dst == NULL) return total;
    if (dst_cap < total || ((uintptr_t)dst & 3u) != 0u) return 0u;
    if (scar_byte_ranges_overlap(dst, total, gu_col_rms, gu_bytes)) return 0u;
    if (exp_bytes > 0u && scar_byte_ranges_overlap(dst, total, exp_mass_opt, exp_bytes)) return 0u;

    memset(dst, 0, total);
    const uint8_t* gu_src = (const uint8_t*)gu_col_rms;
    for (size_t i = 0u; i < gu_cnt; ++i) {
        scar_st_le32(dst + 64u + i * 4u, scar_ld_u32(gu_src + i * 4u));
    }
    uint64_t exp_off = 0ULL;
    if (exp_cnt > 0u) {
        exp_off = 64ULL + gu_aligned;
        const uint8_t* exp_src = (const uint8_t*)exp_mass_opt;
        for (size_t i = 0u; i < exp_cnt; ++i) {
            scar_st_le32(dst + (size_t)exp_off + i * 4u, scar_ld_u32(exp_src + i * 4u));
        }
    }

    ScarQw4CalibHeaderV1 hdr;
    memset(&hdr, 0, sizeof(hdr));
    memcpy(hdr.magic, SCAR_QW4_CALIB_MAGIC, 8u);
    hdr.version         = SCAR_QW4_CALIB_VERSION;
    hdr.flags           = 0u;
    hdr.num_layers      = num_layers;
    hdr.d_model         = d_model;
    hdr.num_experts     = num_experts;
    hdr.num_tokens      = num_tokens;
    hdr.gu_rms_offset   = 64ULL;
    hdr.exp_mass_offset = exp_off;
    hdr.total_bytes     = total64;
    scar_seal_header64_crc32(dst, total, &hdr, &hdr.payload_crc32, &hdr.hdr_crc32);

    ScarQw4CalibView vchk;
    if (scar_qw4_calib_view_bind(dst, total, 1, &vchk) != 0) return 0u;
    return total;
}

int scar_qw4_calib_write_file_atomic(
    const char* dst_path,
    uint32_t num_layers,
    uint32_t d_model,
    uint32_t num_experts,
    uint32_t num_tokens,
    const float* gu_col_rms,
    const float* exp_mass_opt
) {
    if (scar_dst_path_reject_nonreg(dst_path) != 0) return -1;
    size_t need = scar_qw4_calib_pack_to_buf(
        num_layers, d_model, num_experts, num_tokens, gu_col_rms, exp_mass_opt, NULL, 0u);
    if (need == 0u) return -1;
    uint8_t* buf = (uint8_t*)scar_aligned_alloc64(need);
    if (buf == NULL) return -1;
    size_t written = scar_qw4_calib_pack_to_buf(
        num_layers, d_model, num_experts, num_tokens, gu_col_rms, exp_mass_opt, buf, need);
    int rc = (written == need) ? scar_write_buffer_atomic(dst_path, buf, need) : -1;
    free(buf);
    return rc;
}

int scar_qw4_calib_view_bind(
    const uint8_t* base,
    size_t byte_len,
    int verify_crc,
    ScarQw4CalibView* out_view
) {
    if (out_view != NULL) memset(out_view, 0, sizeof(*out_view));
    if (base == NULL || out_view == NULL ||
        byte_len < sizeof(ScarQw4CalibHeaderV1) || ((uintptr_t)base & 3u) != 0u) {
        return -1;
    }

    /* Law 1 Step 1-2: magic/version/flags -> hdr_crc32 strictly before touching dimensions or payload */
    ScarQw4CalibHeaderV1 hdr;
    memcpy(&hdr, base, sizeof(hdr));
    if (memcmp(hdr.magic, SCAR_QW4_CALIB_MAGIC, 8u) != 0 ||
        hdr.version != SCAR_QW4_CALIB_VERSION ||
        hdr.flags != 0u) {
        return -1;
    }
    uint32_t exp_hcrc = scar_crc32_compute(&hdr, offsetof(ScarQw4CalibHeaderV1, hdr_crc32), 0u);
    if (exp_hcrc != hdr.hdr_crc32) return -1;

    /* Law 1 Step 3: alignment, dimension bounds & exact file length */
    if (!scar_qw4_calib_geom_valid(hdr.num_layers, hdr.d_model, hdr.num_experts, hdr.num_tokens) ||
        hdr.total_bytes != (uint64_t)byte_len ||
        (hdr.total_bytes & 63ULL) != 0ULL ||
        hdr.gu_rms_offset < 64ULL || (hdr.gu_rms_offset & 63ULL) != 0ULL) {
        return -1;
    }

    uint64_t gu_cnt64    = (uint64_t)hdr.num_layers * (uint64_t)hdr.d_model;
    uint64_t gu_bytes64  = gu_cnt64 * 4ULL;
    uint64_t gu_aligned  = SCAR_ALIGN64_U64(gu_bytes64);
    uint64_t exp_cnt64   = (uint64_t)hdr.num_layers * (uint64_t)hdr.num_experts;
    uint64_t exp_bytes64 = exp_cnt64 * 4ULL;
    uint64_t exp_aligned = SCAR_ALIGN64_U64(exp_bytes64);
    uint64_t exp_total   = 64ULL;
    if (scar_checked_add_u64(&exp_total, gu_aligned) != 0 ||
        scar_checked_add_u64(&exp_total, exp_aligned) != 0 ||
        hdr.total_bytes != exp_total) {
        return -1;
    }

    /* Law 1 Step 4: global span bounds & disjointness */
    uint64_t gu_end = hdr.gu_rms_offset;
    if (scar_checked_add_u64(&gu_end, gu_aligned) != 0 || gu_end > hdr.total_bytes) return -1;
    ScarSpan64 spans[3];
    size_t n_spans = 0u;
    spans[n_spans++] = (ScarSpan64){ 0ULL, 64ULL };
    spans[n_spans++] = (ScarSpan64){ hdr.gu_rms_offset, gu_end };
    if (hdr.num_experts == 0u) {
        if (hdr.exp_mass_offset != 0ULL) return -1;
    } else {
        if (hdr.exp_mass_offset < 64ULL || (hdr.exp_mass_offset & 63ULL) != 0ULL) return -1;
        uint64_t exp_end = hdr.exp_mass_offset;
        if (scar_checked_add_u64(&exp_end, exp_aligned) != 0 || exp_end > hdr.total_bytes) return -1;
        spans[n_spans++] = (ScarSpan64){ hdr.exp_mass_offset, exp_end };
    }
    if (!scar_spans64_verify_disjoint(spans, n_spans)) return -1;

    /* Law 1 Step 5: raw LE32 IEEE-754 non-negative finite check (zero sNaN float loads!) */
    if (scar_qw4_calib_validate_le32_nonneg_padded(
            base + (size_t)hdr.gu_rms_offset, gu_cnt64, gu_bytes64, gu_aligned) != 0) {
        return -1;
    }
    if (hdr.num_experts > 0u &&
        scar_qw4_calib_validate_le32_nonneg_padded(
            base + (size_t)hdr.exp_mass_offset, exp_cnt64, exp_bytes64, exp_aligned) != 0) {
        return -1;
    }

    /* Law 1 Step 6: optional payload_crc32 strictly after full layout/payload validation */
    if (verify_crc != 0) {
        uint32_t pcrc = scar_crc32_compute(base + 64u, byte_len - 64u, 0u);
        if (pcrc != hdr.payload_crc32) return -1;
    }

    out_view->base_ptr   = base;
    out_view->byte_len   = byte_len;
    out_view->hdr        = hdr;
    out_view->gu_col_rms = (const float*)(const void*)(base + (size_t)hdr.gu_rms_offset);
    out_view->exp_mass   = (hdr.num_experts > 0u)
        ? (const float*)(const void*)(base + (size_t)hdr.exp_mass_offset)
        : NULL;
    return 0;
}

/* ============================================================================
 * 8. Single-Source Metadata-Only SCARQW41 Descriptor & Topology Parser (Wave D2)
 * ============================================================================ */

enum Qw4DescKindClass {
    QW4_DK_RAW_FP32 = 0,
    QW4_DK_RAW_FP16,
    QW4_DK_RAW_I64,
    QW4_DK_SC2D,
    QW4_DK_MAT_OR_F16,
    QW4_DK_MOE_SLAB
};

enum Qw4DimRule {
    QW4_DIM_ANY = 0,        /* unconstrained (e.g. MOE_SLAB cols) */
    QW4_DIM_POS,            /* > 0 */
    QW4_DIM_ONE,            /* == 1 */
    QW4_DIM_D,              /* == d_model */
    QW4_DIM_VOCAB,          /* == vocab_size */
    QW4_DIM_EXPERTS,        /* > 0 && == num_experts */
    QW4_DIM_SHGATE          /* (1, d_model) || (d_model, 1) */
};

typedef struct {
    uint8_t sub_id;
    uint8_t slot_id;        /* ScarQw4RootSlot, ScarQw4LayerSlot, or ple_i64 bit [0..2] */
    uint8_t is_root;
    uint8_t kind_cls;
    uint8_t row_rule;
    uint8_t col_rule;
} Qw4DescSpec;

static const Qw4DescSpec k_qw4_desc_specs[] = {
    /* 6 Root descriptors */
    { SCAR_QW4_SUB_EMBED_TOKENS,     SCAR_QW4_RSLOT_EMBED_TOKENS,    1u, QW4_DK_MAT_OR_F16, QW4_DIM_VOCAB,   QW4_DIM_D      },
    { SCAR_QW4_SUB_FINAL_NORM,       SCAR_QW4_RSLOT_FINAL_NORM,      1u, QW4_DK_RAW_FP32,   QW4_DIM_D,       QW4_DIM_ONE    },
    { SCAR_QW4_SUB_FINAL_HC_NORM,    SCAR_QW4_RSLOT_FINAL_HC_NORM,   1u, QW4_DK_RAW_FP32,   QW4_DIM_POS,     QW4_DIM_ONE    },
    { SCAR_QW4_SUB_FINAL_HC_DOWN,    SCAR_QW4_RSLOT_FINAL_HC_DOWN,   1u, QW4_DK_MAT_OR_F16, QW4_DIM_POS,     QW4_DIM_POS    },
    { SCAR_QW4_SUB_FINAL_HC_UP,      SCAR_QW4_RSLOT_FINAL_HC_UP,     1u, QW4_DK_MAT_OR_F16, QW4_DIM_POS,     QW4_DIM_POS    },
    { SCAR_QW4_SUB_LM_HEAD,          SCAR_QW4_RSLOT_LM_HEAD,         1u, QW4_DK_MAT_OR_F16, QW4_DIM_VOCAB,   QW4_DIM_D      },
    /* 18 Per-layer raw descriptors */
    { SCAR_QW4_SUB_INPUT_NORM,       SCAR_QW4_LSLOT_INPUT_NORM,      0u, QW4_DK_RAW_FP32,   QW4_DIM_D,       QW4_DIM_ONE    },
    { SCAR_QW4_SUB_POST_ATTN_NORM,   SCAR_QW4_LSLOT_POST_ATTN_NORM,  0u, QW4_DK_RAW_FP32,   QW4_DIM_D,       QW4_DIM_ONE    },
    { SCAR_QW4_SUB_HC_ATTN_NORM,     SCAR_QW4_LSLOT_HC_ATTN_NORM,    0u, QW4_DK_RAW_FP32,   QW4_DIM_POS,     QW4_DIM_ONE    },
    { SCAR_QW4_SUB_HC_ATTN_INJECT,   SCAR_QW4_LSLOT_HC_ATTN_INJECT,  0u, QW4_DK_RAW_FP16,   QW4_DIM_POS,     QW4_DIM_POS    },
    { SCAR_QW4_SUB_HC_MLP_NORM,      SCAR_QW4_LSLOT_HC_MLP_NORM,     0u, QW4_DK_RAW_FP32,   QW4_DIM_POS,     QW4_DIM_ONE    },
    { SCAR_QW4_SUB_HC_MLP_INJECT,    SCAR_QW4_LSLOT_HC_MLP_INJECT,   0u, QW4_DK_RAW_FP16,   QW4_DIM_POS,     QW4_DIM_POS    },
    { SCAR_QW4_SUB_DN_CONV1D,        SCAR_QW4_LSLOT_DN_CONV1D,       0u, QW4_DK_RAW_FP16,   QW4_DIM_POS,     QW4_DIM_POS    },
    { SCAR_QW4_SUB_DN_A_LOG,         SCAR_QW4_LSLOT_DN_A_LOG,        0u, QW4_DK_RAW_FP32,   QW4_DIM_POS,     QW4_DIM_ONE    },
    { SCAR_QW4_SUB_DN_DT_BIAS,       SCAR_QW4_LSLOT_DN_DT_BIAS,      0u, QW4_DK_RAW_FP32,   QW4_DIM_POS,     QW4_DIM_ONE    },
    { SCAR_QW4_SUB_DN_NORM,          SCAR_QW4_LSLOT_DN_NORM,         0u, QW4_DK_RAW_FP32,   QW4_DIM_POS,     QW4_DIM_ONE    },
    { SCAR_QW4_SUB_QSA_Q_NORM,       SCAR_QW4_LSLOT_QSA_Q_NORM,      0u, QW4_DK_RAW_FP32,   QW4_DIM_POS,     QW4_DIM_ONE    },
    { SCAR_QW4_SUB_QSA_K_NORM,       SCAR_QW4_LSLOT_QSA_K_NORM,      0u, QW4_DK_RAW_FP32,   QW4_DIM_POS,     QW4_DIM_ONE    },
    { SCAR_QW4_SUB_MOE_GATE,         SCAR_QW4_LSLOT_MOE_GATE,        0u, QW4_DK_RAW_FP16,   QW4_DIM_EXPERTS, QW4_DIM_D      },
    { SCAR_QW4_SUB_MOE_SHARED_GATE,  SCAR_QW4_LSLOT_MOE_SHARED_GATE, 0u, QW4_DK_RAW_FP16,   QW4_DIM_SHGATE,  QW4_DIM_SHGATE },
    { SCAR_QW4_SUB_PLE_CONV1D,       SCAR_QW4_LSLOT_PLE_CONV1D,      0u, QW4_DK_RAW_FP16,   QW4_DIM_POS,     QW4_DIM_POS    },
    { SCAR_QW4_SUB_PLE_NORM_KEY,     SCAR_QW4_LSLOT_PLE_NORM_KEY,    0u, QW4_DK_RAW_FP32,   QW4_DIM_POS,     QW4_DIM_ONE    },
    { SCAR_QW4_SUB_PLE_NORM_QUERY,   SCAR_QW4_LSLOT_PLE_NORM_QUERY,  0u, QW4_DK_RAW_FP32,   QW4_DIM_POS,     QW4_DIM_ONE    },
    { SCAR_QW4_SUB_PLE_NORM_CONV,    SCAR_QW4_LSLOT_PLE_NORM_CONV,   0u, QW4_DK_RAW_FP32,   QW4_DIM_POS,     QW4_DIM_ONE    },
    /* 15 Per-layer matrix descriptors */
    { SCAR_QW4_SUB_HC_ATTN_DOWN,     SCAR_QW4_LSLOT_HC_ATTN_DOWN,    0u, QW4_DK_MAT_OR_F16, QW4_DIM_POS,     QW4_DIM_POS    },
    { SCAR_QW4_SUB_HC_ATTN_UP,       SCAR_QW4_LSLOT_HC_ATTN_UP,      0u, QW4_DK_MAT_OR_F16, QW4_DIM_POS,     QW4_DIM_POS    },
    { SCAR_QW4_SUB_HC_MLP_DOWN,      SCAR_QW4_LSLOT_HC_MLP_DOWN,     0u, QW4_DK_MAT_OR_F16, QW4_DIM_POS,     QW4_DIM_POS    },
    { SCAR_QW4_SUB_HC_MLP_UP,        SCAR_QW4_LSLOT_HC_MLP_UP,       0u, QW4_DK_MAT_OR_F16, QW4_DIM_POS,     QW4_DIM_POS    },
    { SCAR_QW4_SUB_DN_IN_QKV,        SCAR_QW4_LSLOT_DN_IN_QKV,       0u, QW4_DK_SC2D,       QW4_DIM_POS,     QW4_DIM_D      },
    { SCAR_QW4_SUB_DN_IN_Z,          SCAR_QW4_LSLOT_DN_IN_Z,         0u, QW4_DK_SC2D,       QW4_DIM_POS,     QW4_DIM_D      },
    { SCAR_QW4_SUB_DN_IN_A,          SCAR_QW4_LSLOT_DN_IN_A,         0u, QW4_DK_MAT_OR_F16, QW4_DIM_POS,     QW4_DIM_D      },
    { SCAR_QW4_SUB_DN_IN_B,          SCAR_QW4_LSLOT_DN_IN_B,         0u, QW4_DK_MAT_OR_F16, QW4_DIM_POS,     QW4_DIM_D      },
    { SCAR_QW4_SUB_DN_OUT_PROJ,      SCAR_QW4_LSLOT_DN_OUT_PROJ,     0u, QW4_DK_SC2D,       QW4_DIM_D,       QW4_DIM_POS    },
    { SCAR_QW4_SUB_QSA_Q_PROJ,       SCAR_QW4_LSLOT_QSA_Q_PROJ,      0u, QW4_DK_SC2D,       QW4_DIM_POS,     QW4_DIM_D      },
    { SCAR_QW4_SUB_QSA_K_PROJ,       SCAR_QW4_LSLOT_QSA_K_PROJ,      0u, QW4_DK_MAT_OR_F16, QW4_DIM_POS,     QW4_DIM_D      },
    { SCAR_QW4_SUB_QSA_V_PROJ,       SCAR_QW4_LSLOT_QSA_V_PROJ,      0u, QW4_DK_MAT_OR_F16, QW4_DIM_POS,     QW4_DIM_D      },
    { SCAR_QW4_SUB_QSA_O_PROJ,       SCAR_QW4_LSLOT_QSA_O_PROJ,      0u, QW4_DK_SC2D,       QW4_DIM_D,       QW4_DIM_POS    },
    { SCAR_QW4_SUB_PLE_KEY_PROJ,     SCAR_QW4_LSLOT_PLE_KEY_PROJ,    0u, QW4_DK_SC2D,       QW4_DIM_POS,     QW4_DIM_POS    },
    { SCAR_QW4_SUB_PLE_VALUE_PROJ,   SCAR_QW4_LSLOT_PLE_VALUE_PROJ,  0u, QW4_DK_SC2D,       QW4_DIM_D,       QW4_DIM_POS    },
    /* 1 LayerMoESlab descriptor */
    { SCAR_QW4_SUB_MOE_SLAB,         SCAR_QW4_LSLOT_MOE_SLAB,        0u, QW4_DK_MOE_SLAB,   QW4_DIM_EXPERTS, QW4_DIM_ANY    },
    /* 3 Per-layer PLE I64 metadata descriptors (validated in-place, not bound by backends) */
    { SCAR_QW4_SUB_PLE_MULTIPLIERS,  0u,                             0u, QW4_DK_RAW_I64,    QW4_DIM_POS,     QW4_DIM_ONE    },
    { SCAR_QW4_SUB_PLE_HEAD_OFFSETS, 1u,                             0u, QW4_DK_RAW_I64,    QW4_DIM_POS,     QW4_DIM_ONE    },
    { SCAR_QW4_SUB_PLE_HEAD_VOCABS,  2u,                             0u, QW4_DK_RAW_I64,    QW4_DIM_POS,     QW4_DIM_ONE    }
};

static const Qw4DescSpec* qw4_find_desc_spec(uint32_t sub_id, int is_root) {
    const size_t n = sizeof(k_qw4_desc_specs) / sizeof(k_qw4_desc_specs[0]);
    for (size_t i = 0u; i < n; ++i) {
        if ((uint32_t)k_qw4_desc_specs[i].sub_id == sub_id &&
            (int)k_qw4_desc_specs[i].is_root == is_root) {
            return &k_qw4_desc_specs[i];
        }
    }
    return NULL;
}

static int qw4_check_dim_rule(uint8_t rule, uint32_t val, const ScarQw4HeaderV1* h) {
    switch (rule) {
        case QW4_DIM_ANY:     return 1;
        case QW4_DIM_POS:     return val > 0u;
        case QW4_DIM_ONE:     return val == 1u;
        case QW4_DIM_D:       return val == h->d_model;
        case QW4_DIM_VOCAB:   return val == h->vocab_size;
        case QW4_DIM_EXPERTS: return h->num_experts > 0u && h->num_experts <= SCAR_QW4_MAX_EXPERTS && val == h->num_experts;
        default:              return 0;
    }
}

static int qw4_get_slot_dims(
    const ScarQw4View* view,
    uint32_t idx,
    int* out_present,
    uint32_t* out_rows,
    uint32_t* out_cols,
    uint32_t* out_aux0_opt
) {
    *out_present = 0;
    *out_rows    = 0u;
    *out_cols    = 0u;
    if (out_aux0_opt != NULL) *out_aux0_opt = 0u;
    if (idx == SCAR_QW4_DESC_NONE) return 0;
    ScarQw4TensorDescV1 td;
    if (scar_qw4_view_get_desc(view, idx, &td) != 0) return -1;
    *out_present = 1;
    *out_rows    = td.rows;
    *out_cols    = td.cols;
    if (out_aux0_opt != NULL) *out_aux0_opt = td.aux0;
    return 0;
}

void scar_qw4_parsed_topology_free(ScarQw4ParsedTopology* topo) {
    if (topo == NULL) return;
    free(topo->layers);
    memset(topo, 0, sizeof(*topo));
    for (uint32_t i = 0u; i < (uint32_t)SCAR_QW4_RSLOT_COUNT; ++i) {
        topo->root_idx[i] = SCAR_QW4_DESC_NONE;
    }
    topo->uscar_anchor_layer = UINT32_MAX;
    topo->last_ple_layer     = UINT32_MAX;
}

int scar_qw4_parse_topology(
    const ScarQw4View* view,
    const ScarEngramHeaderV1* eng_hdr_opt,
    ScarQw4ModelInfo* io_info_opt,
    ScarQw4ParsedTopology* out_topo
) {
    if (out_topo == NULL) return -1;
    memset(out_topo, 0, sizeof(*out_topo));
    for (uint32_t i = 0u; i < (uint32_t)SCAR_QW4_RSLOT_COUNT; ++i) {
        out_topo->root_idx[i] = SCAR_QW4_DESC_NONE;
    }
    out_topo->uscar_anchor_layer = UINT32_MAX;
    out_topo->last_ple_layer     = UINT32_MAX;

    if (view == NULL || view->base_ptr == NULL || view->descs_ptr == NULL || view->byte_len < 64u) {
        return -1;
    }
    const ScarQw4HeaderV1* h = &view->hdr;
    if (memcmp(h->magic, SCAR_QW4_MAGIC, 8u) != 0 ||
        h->version != SCAR_QW4_VERSION ||
        (h->flags & ~SCAR_QW4_FLAG_KNOWN_MASK) != 0u ||
        h->total_bytes != (uint64_t)view->byte_len ||
        h->num_layers == 0u || h->num_layers > SCAR_QW4_MAX_LAYERS ||
        h->d_model < 64u || (h->d_model & 63u) != 0u ||
        h->d_model > SCAR_QW4_MAX_DIM || h->d_model > (UINT32_MAX / 4u) ||
        h->vocab_size == 0u || h->vocab_size > 2000000u ||
        h->num_experts > SCAR_QW4_MAX_EXPERTS ||
        h->num_descriptors == 0u || h->num_descriptors > SCAR_QW4_MAX_TENSORS) {
        return -1;
    }
    if (h->num_experts == 0u) {
        if (h->moe_top_k != 0u) return -1;
    } else if (h->moe_top_k == 0u || h->moe_top_k > h->num_experts || h->moe_top_k > SCAR_MOE_MAX_TOPK) {
        return -1;
    }

    uint32_t max_e_dim = 64u;
    if (eng_hdr_opt != NULL) {
        uint64_t ed64 = (uint64_t)eng_hdr_opt->num_heads * (uint64_t)eng_hdr_opt->row_dim;
        if (ed64 == 0ULL || ed64 > (uint64_t)UINT32_MAX) return -1;
        if ((uint32_t)ed64 > max_e_dim) max_e_dim = (uint32_t)ed64;
    }

    ScarQw4LayerTopology* layers = (ScarQw4LayerTopology*)calloc((size_t)h->num_layers, sizeof(ScarQw4LayerTopology));
    uint8_t* ple_i64_seen = (uint8_t*)calloc((size_t)h->num_layers, sizeof(uint8_t));
    if (layers == NULL || ple_i64_seen == NULL) {
        free(layers);
        free(ple_i64_seen);
        return -1;
    }
    for (uint32_t l = 0u; l < h->num_layers; ++l) {
        memset(layers[l].desc_idx, 0xFF, sizeof(layers[l].desc_idx));
    }
    out_topo->num_layers = h->num_layers;
    out_topo->layers     = layers;

    const uint32_t D = h->d_model;
    uint32_t base_max_work = 4u * D;

    /* Pass 1 (strictly metadata-only): classify & schema-validate all descriptors via ScarQw4TensorDescV1[] */
    for (uint32_t i = 0u; i < h->num_descriptors; ++i) {
        ScarQw4TensorDescV1 td;
        if (scar_qw4_view_get_desc(view, i, &td) != 0) goto fail;
        if (td.tensor_id != scar_qw4_make_tensor_id(td.layer_idx, td.sub_id)) goto fail;
        if (td.reserved[0] != 0ULL || td.reserved[1] != 0ULL) goto fail;
        if (td.byte_len == 0ULL || td.byte_offset < 64ULL || (td.byte_offset & 63ULL) != 0ULL ||
            !scar_u64_fits_size_t(td.byte_offset) || !scar_u64_fits_size_t(td.byte_len) ||
            !scar_range_in_bounds_u64(td.byte_offset, td.byte_len, (uint64_t)view->byte_len)) {
            goto fail;
        }
        const int is_root = (td.layer_idx == 0xFFFFFFFFu) ? 1 : 0;
        if (!is_root && td.layer_idx >= h->num_layers) goto fail;

        const Qw4DescSpec* sp = qw4_find_desc_spec(td.sub_id, is_root);
        if (sp == NULL) goto fail;

        /* Dimension validation */
        if (sp->row_rule == QW4_DIM_SHGATE) {
            if (!((td.rows == 1u && td.cols == D) || (td.rows == D && td.cols == 1u))) goto fail;
        } else {
            if (!qw4_check_dim_rule(sp->row_rule, td.rows, h) ||
                !qw4_check_dim_rule(sp->col_rule, td.cols, h)) {
                goto fail;
            }
        }

        /* Kind & exact metadata byte-size validation (zero payload reads!) */
        uint64_t elem_b = 0ULL;
        if (sp->kind_cls == QW4_DK_RAW_FP32) {
            if (td.kind != SCAR_QW4_TKIND_RAW_FP32) goto fail;
            elem_b = 4ULL;
        } else if (sp->kind_cls == QW4_DK_RAW_FP16) {
            if (td.kind != SCAR_QW4_TKIND_RAW_FP16) goto fail;
            elem_b = 2ULL;
        } else if (sp->kind_cls == QW4_DK_RAW_I64) {
            if (td.kind != SCAR_QW4_TKIND_RAW_I64) goto fail;
            elem_b = 8ULL;
        } else if (sp->kind_cls == QW4_DK_SC2D) {
            if (td.kind != SCAR_QW4_TKIND_SC2D_BLOB || td.byte_len < 64ULL) goto fail;
        } else if (sp->kind_cls == QW4_DK_MAT_OR_F16) {
            if (td.kind == SCAR_QW4_TKIND_RAW_FP16) {
                if (!scar_qw4_sub_allows_raw_f16_mat(td.sub_id)) goto fail;
                elem_b = 2ULL;
            } else if (td.kind == SCAR_QW4_TKIND_SC2D_BLOB) {
                if (td.byte_len < 64ULL) goto fail;
            } else {
                goto fail;
            }
        } else { /* QW4_DK_MOE_SLAB */
            if (td.kind != SCAR_QW4_TKIND_LAYER_MOE_SLAB ||
                td.aux0 > 1u || td.byte_len < (uint64_t)sizeof(ScarMoeSlabHeaderV1) ||
                td.byte_len > 0x7FFFFFFFULL) {
                goto fail;
            }
        }
        if (elem_b != 0ULL) {
            uint64_t need_b = 0ULL;
            if (scar_checked_mul3_u64((uint64_t)td.rows, (uint64_t)td.cols, elem_b, &need_b) != 0 ||
                need_b != td.byte_len) {
                goto fail;
            }
        }

        /* Duplicate check & slot assignment */
        if (is_root) {
            if (out_topo->root_idx[sp->slot_id] != SCAR_QW4_DESC_NONE) goto fail;
            out_topo->root_idx[sp->slot_id] = i;
            if (sp->slot_id == SCAR_QW4_RSLOT_EMBED_TOKENS) {
                out_topo->embed_is_raw_f16 = (td.kind == SCAR_QW4_TKIND_RAW_FP16) ? 1 : 0;
            } else if (sp->slot_id == SCAR_QW4_RSLOT_LM_HEAD) {
                out_topo->has_separate_lm_head = 1;
            } else if (sp->slot_id == SCAR_QW4_RSLOT_FINAL_HC_DOWN ||
                       sp->slot_id == SCAR_QW4_RSLOT_FINAL_HC_UP) {
                if (td.rows > base_max_work) base_max_work = td.rows;
                if (td.cols > base_max_work) base_max_work = td.cols;
            }
        } else if (sp->kind_cls == QW4_DK_RAW_I64) {
            uint8_t bit = (uint8_t)(1u << sp->slot_id);
            if ((ple_i64_seen[td.layer_idx] & bit) != 0u) goto fail;
            ple_i64_seen[td.layer_idx] |= bit;
        } else {
            if (layers[td.layer_idx].desc_idx[sp->slot_id] != SCAR_QW4_DESC_NONE) goto fail;
            layers[td.layer_idx].desc_idx[sp->slot_id] = i;
            if (sp->slot_id >= (uint8_t)SCAR_QW4_LSLOT_HC_ATTN_DOWN &&
                sp->slot_id <= (uint8_t)SCAR_QW4_LSLOT_PLE_VALUE_PROJ) {
                if (td.rows > base_max_work) base_max_work = td.rows;
                if (td.cols > base_max_work) base_max_work = td.cols;
                if (sp->slot_id == (uint8_t)SCAR_QW4_LSLOT_PLE_KEY_PROJ && td.cols > max_e_dim) {
                    max_e_dim = td.cols;
                }
            }
        }
    }

    if (out_topo->root_idx[SCAR_QW4_RSLOT_EMBED_TOKENS] == SCAR_QW4_DESC_NONE) goto fail;

    /* Pass 2: canonical per-layer topology validation (HC4, DeltaNet XOR QSA->SCache, MoE, PLE) */
    uint32_t hc_count      = 1u;
    uint32_t expects_eng   = ((h->flags & SCAR_QW4_FLAG_HAS_ENGRAM_EXT) != 0u) ? 1u : 0u;
    uint32_t max_dn_nv2    = 0u;
    uint32_t max_dn_kd     = 0u;
    uint32_t max_sc_kv_out = D;
    uint32_t max_sc_hd     = 64u;
    uint32_t max_sc_n_q    = 1u;
    uint32_t max_sc_n_kv   = 1u;

    for (uint32_t l = 0u; l < h->num_layers; ++l) {
        ScarQw4LayerTopology* ly = &layers[l];

        /* Hyper-Connections */
        {
            int p_an, p_ad, p_au, p_ai, p_mn, p_md, p_mu, p_mi;
            uint32_t r_an, c_an, r_ad, c_ad, r_au, c_au, r_ai, c_ai;
            uint32_t r_mn, c_mn, r_md, c_md, r_mu, c_mu, r_mi, c_mi;
            if (qw4_get_slot_dims(view, ly->desc_idx[SCAR_QW4_LSLOT_HC_ATTN_NORM],   &p_an, &r_an, &c_an, NULL) != 0 ||
                qw4_get_slot_dims(view, ly->desc_idx[SCAR_QW4_LSLOT_HC_ATTN_DOWN],   &p_ad, &r_ad, &c_ad, NULL) != 0 ||
                qw4_get_slot_dims(view, ly->desc_idx[SCAR_QW4_LSLOT_HC_ATTN_UP],     &p_au, &r_au, &c_au, NULL) != 0 ||
                qw4_get_slot_dims(view, ly->desc_idx[SCAR_QW4_LSLOT_HC_ATTN_INJECT], &p_ai, &r_ai, &c_ai, NULL) != 0 ||
                qw4_get_slot_dims(view, ly->desc_idx[SCAR_QW4_LSLOT_HC_MLP_NORM],    &p_mn, &r_mn, &c_mn, NULL) != 0 ||
                qw4_get_slot_dims(view, ly->desc_idx[SCAR_QW4_LSLOT_HC_MLP_DOWN],    &p_md, &r_md, &c_md, NULL) != 0 ||
                qw4_get_slot_dims(view, ly->desc_idx[SCAR_QW4_LSLOT_HC_MLP_UP],      &p_mu, &r_mu, &c_mu, NULL) != 0 ||
                qw4_get_slot_dims(view, ly->desc_idx[SCAR_QW4_LSLOT_HC_MLP_INJECT],  &p_mi, &r_mi, &c_mi, NULL) != 0) {
                goto fail;
            }
            if (scar_qw4_validate_hc_layer_geom(
                    D, l,
                    p_an, r_an, p_ad, r_ad, c_ad, p_au, r_au, c_au, p_ai, r_ai, c_ai,
                    p_mn, r_mn, p_md, r_md, c_md, p_mu, r_mu, c_mu, p_mi, r_mi, c_mi,
                    &hc_count, &ly->has_hc, &ly->hc_lowrank) != 0) {
                goto fail;
            }
            if (ly->has_hc && ly->hc_lowrank > base_max_work) base_max_work = ly->hc_lowrank;
        }

        /* Attention / Recurrence: strictly DeltaNet XOR QSA->SCache MH */
        {
            int p_qq, p_qk, p_qv, p_qo, p_qqn, p_qkn;
            uint32_t r_qq, c_qq, r_qk, c_qk, r_qv, c_qv, r_qo, c_qo, r_qqn, c_qqn, r_qkn, c_qkn;
            int p_dqkv, p_dz, p_da, p_db, p_do, p_dc, p_dal, p_ddt, p_dn;
            uint32_t r_dqkv, c_dqkv, r_dz, c_dz, r_da, c_da, r_db, c_db, r_do, c_do;
            uint32_t r_dc, c_dc, r_dal, c_dal, r_ddt, c_ddt, r_dn, c_dn;
            if (qw4_get_slot_dims(view, ly->desc_idx[SCAR_QW4_LSLOT_QSA_Q_PROJ],  &p_qq,  &r_qq,  &c_qq,  NULL) != 0 ||
                qw4_get_slot_dims(view, ly->desc_idx[SCAR_QW4_LSLOT_QSA_K_PROJ],  &p_qk,  &r_qk,  &c_qk,  NULL) != 0 ||
                qw4_get_slot_dims(view, ly->desc_idx[SCAR_QW4_LSLOT_QSA_V_PROJ],  &p_qv,  &r_qv,  &c_qv,  NULL) != 0 ||
                qw4_get_slot_dims(view, ly->desc_idx[SCAR_QW4_LSLOT_QSA_O_PROJ],  &p_qo,  &r_qo,  &c_qo,  NULL) != 0 ||
                qw4_get_slot_dims(view, ly->desc_idx[SCAR_QW4_LSLOT_QSA_Q_NORM],  &p_qqn, &r_qqn, &c_qqn, NULL) != 0 ||
                qw4_get_slot_dims(view, ly->desc_idx[SCAR_QW4_LSLOT_QSA_K_NORM],  &p_qkn, &r_qkn, &c_qkn, NULL) != 0 ||
                qw4_get_slot_dims(view, ly->desc_idx[SCAR_QW4_LSLOT_DN_IN_QKV],   &p_dqkv,&r_dqkv,&c_dqkv,NULL) != 0 ||
                qw4_get_slot_dims(view, ly->desc_idx[SCAR_QW4_LSLOT_DN_IN_Z],     &p_dz,  &r_dz,  &c_dz,  NULL) != 0 ||
                qw4_get_slot_dims(view, ly->desc_idx[SCAR_QW4_LSLOT_DN_IN_A],     &p_da,  &r_da,  &c_da,  NULL) != 0 ||
                qw4_get_slot_dims(view, ly->desc_idx[SCAR_QW4_LSLOT_DN_IN_B],     &p_db,  &r_db,  &c_db,  NULL) != 0 ||
                qw4_get_slot_dims(view, ly->desc_idx[SCAR_QW4_LSLOT_DN_OUT_PROJ], &p_do,  &r_do,  &c_do,  NULL) != 0 ||
                qw4_get_slot_dims(view, ly->desc_idx[SCAR_QW4_LSLOT_DN_CONV1D],   &p_dc,  &r_dc,  &c_dc,  NULL) != 0 ||
                qw4_get_slot_dims(view, ly->desc_idx[SCAR_QW4_LSLOT_DN_A_LOG],    &p_dal, &r_dal, &c_dal, NULL) != 0 ||
                qw4_get_slot_dims(view, ly->desc_idx[SCAR_QW4_LSLOT_DN_DT_BIAS],  &p_ddt, &r_ddt, &c_ddt, NULL) != 0 ||
                qw4_get_slot_dims(view, ly->desc_idx[SCAR_QW4_LSLOT_DN_NORM],     &p_dn,  &r_dn,  &c_dn,  NULL) != 0) {
                goto fail;
            }
            const int any_qsa = (p_qq || p_qk || p_qv || p_qo || p_qqn || p_qkn) ? 1 : 0;
            uint32_t nk = 0u, kd = 0u, vd = 0u;
            if (scar_qw4_validate_dn_layer_geom(
                    any_qsa,
                    p_dqkv, r_dqkv, p_dz, r_dz, p_da, r_da, p_db, r_db, p_do, c_do,
                    p_dc, r_dc, c_dc, p_dal, r_dal, p_ddt, r_ddt, p_dn, r_dn,
                    &ly->has_deltanet, &nk, &kd, &vd) != 0) {
                goto fail;
            }
            if (ly->has_deltanet) {
                size_t conv_b = 0u, s_elems = 0u, s_bytes = 0u;
                if (r_dal > (UINT32_MAX / 2u) ||
                    scar_checked_mul3_sz((size_t)c_dc, (size_t)r_dqkv, sizeof(float), &conv_b) != 0 ||
                    scar_checked_mul3_sz((size_t)r_dal, (size_t)kd, (size_t)vd, &s_elems) != 0 ||
                    scar_checked_mul_sz(s_elems, sizeof(float), &s_bytes) != 0) {
                    goto fail;
                }
                ly->dn_num_k_heads = nk;
                ly->dn_num_v_heads = r_dal;
                ly->dn_k_dim       = kd;
                ly->dn_v_dim       = vd;
                ly->dn_conv_k      = c_dc;
                ly->dn_qkv_total   = r_dqkv;
                out_topo->deltanet_layers++;
                if (r_dqkv > base_max_work) base_max_work = r_dqkv;
                if (c_do > base_max_work)   base_max_work = c_do;
                if (kd > max_dn_kd)         max_dn_kd     = kd;
                if (2u * r_dal > max_dn_nv2) max_dn_nv2   = 2u * r_dal;
            } else if (any_qsa) {
                if (!p_qq || !p_qk || !p_qv || !p_qo) goto fail;
                uint32_t has_gate = 0u, hd = 0u, n_q = 0u, n_kv = 0u, sub_d = 0u, h_kv_sub = 0u;
                if (scar_qw4_validate_qsa_gqa_geom(
                        D, r_qq, r_qk, r_qv, c_qo, p_qqn ? r_qqn : 0u, p_qkn ? r_qkn : 0u,
                        &has_gate, &hd, &n_q, &n_kv, &sub_d, &h_kv_sub) != 0) {
                    goto fail;
                }
                ly->has_scache   = 1;
                ly->qsa_o_in     = c_qo;
                ly->qsa_kv_out   = r_qk;
                ly->qsa_has_gate = has_gate;
                ly->qsa_hd       = hd;
                ly->qsa_n_q      = n_q;
                ly->qsa_n_kv     = n_kv;
                ly->qsa_sub_d    = sub_d;
                ly->qsa_h_kv_sub = h_kv_sub;
                out_topo->scache_layers++;
                if (r_qq > base_max_work)  base_max_work = r_qq;
                if (c_qo > base_max_work)  base_max_work = c_qo;
                if (r_qk > base_max_work)  base_max_work = r_qk;
                if (r_qk > max_sc_kv_out)  max_sc_kv_out = r_qk;
                if (hd   > max_sc_hd)      max_sc_hd     = hd;
                if (n_q  > max_sc_n_q)     max_sc_n_q    = n_q;
                if (n_kv > max_sc_n_kv)    max_sc_n_kv   = n_kv;
            }
        }

        /* MoE structural cross-consistency (backends also verify sh_mats_ready after binding slab payloads) */
        {
            int p_mg, p_msg, p_msl;
            uint32_t r_mg, c_mg, r_msg, c_msg, r_msl, c_msl, a_msl;
            if (qw4_get_slot_dims(view, ly->desc_idx[SCAR_QW4_LSLOT_MOE_GATE],        &p_mg,  &r_mg,  &c_mg,  NULL)   != 0 ||
                qw4_get_slot_dims(view, ly->desc_idx[SCAR_QW4_LSLOT_MOE_SHARED_GATE], &p_msg, &r_msg, &c_msg, NULL)   != 0 ||
                qw4_get_slot_dims(view, ly->desc_idx[SCAR_QW4_LSLOT_MOE_SLAB],        &p_msl, &r_msl, &c_msl, &a_msl) != 0) {
                goto fail;
            }
            const int has_sh = (p_msl && a_msl != 0u) ? 1 : 0;
            if (scar_qw4_validate_moe_layer_geom(
                    p_mg, r_mg, p_msl, r_msl, h->moe_top_k, p_msg, has_sh, has_sh, &ly->has_moe) != 0) {
                goto fail;
            }
            if (ly->has_moe) out_topo->moe_layers++;
        }

        /* PLE / Engram geometry (unconditionally validates dims even when eng_hdr_opt == NULL) */
        {
            int p_pk, p_pv, p_pc, p_pnk, p_pnq, p_pnc;
            uint32_t r_pk, c_pk, r_pv, c_pv, r_pc, c_pc, r_pnk, c_pnk, r_pnq, c_pnq, r_pnc, c_pnc;
            if (qw4_get_slot_dims(view, ly->desc_idx[SCAR_QW4_LSLOT_PLE_KEY_PROJ],   &p_pk,  &r_pk,  &c_pk,  NULL) != 0 ||
                qw4_get_slot_dims(view, ly->desc_idx[SCAR_QW4_LSLOT_PLE_VALUE_PROJ], &p_pv,  &r_pv,  &c_pv,  NULL) != 0 ||
                qw4_get_slot_dims(view, ly->desc_idx[SCAR_QW4_LSLOT_PLE_CONV1D],     &p_pc,  &r_pc,  &c_pc,  NULL) != 0 ||
                qw4_get_slot_dims(view, ly->desc_idx[SCAR_QW4_LSLOT_PLE_NORM_KEY],   &p_pnk, &r_pnk, &c_pnk, NULL) != 0 ||
                qw4_get_slot_dims(view, ly->desc_idx[SCAR_QW4_LSLOT_PLE_NORM_QUERY], &p_pnq, &r_pnq, &c_pnq, NULL) != 0 ||
                qw4_get_slot_dims(view, ly->desc_idx[SCAR_QW4_LSLOT_PLE_NORM_CONV],  &p_pnc, &r_pnc, &c_pnc, NULL) != 0) {
                goto fail;
            }
            if (scar_qw4_validate_ple_layer_geom(
                    D, hc_count,
                    p_pk, r_pk, c_pk, p_pv, r_pv, c_pv, p_pc, r_pc, c_pc,
                    p_pnk, r_pnk, p_pnq, r_pnq, p_pnc, r_pnc,
                    (eng_hdr_opt != NULL) ? 1 : 0, eng_hdr_opt,
                    &ly->has_ple, &ly->ple_p_rows, &ly->ple_conv_k, &ly->ple_conv_dil, &ly->ple_conv_ring_len) != 0) {
                goto fail;
            }
            if (ly->ple_p_rows > 0u) expects_eng = 1u;
            if (ly->ple_p_rows > base_max_work) base_max_work = ly->ple_p_rows;
            if (ly->has_ple) {
                out_topo->any_ple        = 1;
                out_topo->last_ple_layer = l;
                if (c_pk > base_max_work) base_max_work = c_pk;
            }
        }
    }

    /* Canonical 3/4-depth anchor SCache layer (invariant across CPU, Metal & CUDA) */
    if (out_topo->scache_layers > 0u) {
        const uint32_t anchor_ord = scar_core_qw4_uscar_anchor_sc_ord(out_topo->scache_layers);
        uint32_t cur_ord = 0u;
        for (uint32_t l = 0u; l < h->num_layers; ++l) {
            if (!layers[l].has_scache) continue;
            if (cur_ord == anchor_ord) {
                out_topo->uscar_anchor_layer = l;
                break;
            }
            cur_ord++;
        }
    }

    /* Root FINAL_HC vs final_norm validation AFTER hc_count is finalized */
    {
        int p_fn, p_fhn, p_fhd, p_fhu;
        uint32_t r_fn, c_fn, r_fhn, c_fhn, r_fhd, c_fhd, r_fhu, c_fhu;
        if (qw4_get_slot_dims(view, out_topo->root_idx[SCAR_QW4_RSLOT_FINAL_NORM],    &p_fn,  &r_fn,  &c_fn,  NULL) != 0 ||
            qw4_get_slot_dims(view, out_topo->root_idx[SCAR_QW4_RSLOT_FINAL_HC_NORM], &p_fhn, &r_fhn, &c_fhn, NULL) != 0 ||
            qw4_get_slot_dims(view, out_topo->root_idx[SCAR_QW4_RSLOT_FINAL_HC_DOWN], &p_fhd, &r_fhd, &c_fhd, NULL) != 0 ||
            qw4_get_slot_dims(view, out_topo->root_idx[SCAR_QW4_RSLOT_FINAL_HC_UP],   &p_fhu, &r_fhu, &c_fhu, NULL) != 0) {
            goto fail;
        }
        if (scar_qw4_validate_final_hc(
                D, hc_count, p_fn,
                p_fhn, r_fhn, c_fhn, p_fhd, r_fhd, c_fhd, p_fhu, r_fhu, c_fhu,
                &out_topo->has_final_hc, &out_topo->final_hc_lowrank) != 0) {
            goto fail;
        }
        if (out_topo->has_final_hc && out_topo->final_hc_lowrank > base_max_work) {
            base_max_work = out_topo->final_hc_lowrank;
        }
    }

    out_topo->hc_count          = hc_count;
    out_topo->expects_engram    = expects_eng;
    out_topo->base_max_work_dim = base_max_work;
    out_topo->max_dn_nv2        = max_dn_nv2;
    out_topo->max_dn_kd         = max_dn_kd;
    out_topo->max_sc_kv_out     = max_sc_kv_out;
    out_topo->max_sc_hd         = max_sc_hd;
    out_topo->max_sc_n_q        = max_sc_n_q;
    out_topo->max_sc_n_kv       = max_sc_n_kv;
    out_topo->max_e_dim         = max_e_dim;

    if (io_info_opt != NULL) {
        io_info_opt->hc_count        = hc_count;
        io_info_opt->deltanet_layers = out_topo->deltanet_layers;
        io_info_opt->scache_layers   = out_topo->scache_layers;
        io_info_opt->moe_layers      = out_topo->moe_layers;
        io_info_opt->expects_engram |= expects_eng;
    }

    free(ple_i64_seen);
    return 0;

fail:
    free(ple_i64_seen);
    scar_qw4_parsed_topology_free(out_topo);
    return -1;
}
