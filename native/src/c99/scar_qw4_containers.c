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

#include "scar_qw4_containers.h"
#include "scar_codec_internal.h"
#include <errno.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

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

int scar_qw4_validate_moe_slab(const uint8_t* slab_ptr, size_t slab_len, ScarMoeSlabHeaderV1* out_hdr) {
    if (slab_ptr == NULL || slab_len < 64u || slab_len > 0x7FFFFFFFu) {
        return -1;
    }
    ScarMoeSlabHeaderV1 sh;
    memcpy(&sh, slab_ptr, sizeof(sh));
    if (memcmp(sh.magic, "MOESLAB1", 8u) != 0) return -1;
    if (sh.entries_offset != 64u) return -1;
    if ((uint64_t)sh.slab_bytes != (uint64_t)slab_len) return -1;
    if (sh.num_experts == 0u || sh.num_experts > 4096u) return -1;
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
    if (hdr.d_model < 64u || (hdr.d_model & 63u) != 0u || hdr.d_model > 65536u) return -1;
    if (hdr.num_layers == 0u || hdr.num_layers > 1024u) return -1;
    if (hdr.vocab_size == 0u || hdr.vocab_size > 2000000u) return -1;
    if (hdr.num_experts > 4096u) return -1;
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
    static const uint8_t zbuf[4096] = {0};
    while (count > 0ULL) {
        size_t chunk = (count > (uint64_t)sizeof(zbuf)) ? sizeof(zbuf) : (size_t)count;
        if (scar_write_all_fd(w->fd, zbuf, chunk) != 0) return -1;
        if (update_crc) {
            w->running_payload_crc = scar_crc32_compute(zbuf, chunk, w->running_payload_crc);
        }
        count -= (uint64_t)chunk;
    }
    return 0;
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
    if (d_model < 64u || (d_model & 63u) != 0u || d_model > 65536u) return -1;
    if (num_layers == 0u || num_layers > 1024u) return -1;
    if (vocab_size == 0u || vocab_size > 2000000u) return -1;
    if (num_experts > 4096u) return -1;
    if (num_experts == 0u) {
        if (moe_top_k != 0u) return -1;
    } else {
        if (moe_top_k == 0u || moe_top_k > SCAR_MOE_MAX_TOPK || moe_top_k > num_experts) return -1;
    }
    if (max_descriptors > SCAR_QW4_MAX_TENSORS) return -1;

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
 * 2. SCARENG1 — 64-Bit O(1) mmap PLE/Engram Container
 * ============================================================================ */

int scar_engram_view_bind(const uint8_t* base, size_t byte_len, int verify_crc, ScarEngramView* out_view) {
    if (base == NULL || out_view == NULL || byte_len < sizeof(ScarEngramHeaderV1)) {
        return -1;
    }
    memset(out_view, 0, sizeof(*out_view));

    ScarEngramHeaderV1 hdr;
    memcpy(&hdr, base, sizeof(hdr));
    if (memcmp(hdr.magic, SCAR_ENGRAM_MAGIC, 8u) != 0) return -1;
    if (hdr.version != SCAR_ENGRAM_VERSION) return -1;
    if ((hdr.flags & ~SCAR_ENGRAM_FLAG_KNOWN_MASK) != 0u) return -1;

    uint32_t calc_hdr_crc = scar_crc32_compute(&hdr, offsetof(ScarEngramHeaderV1, hdr_crc32), 0u);
    if (calc_hdr_crc != hdr.hdr_crc32) return -1;
    if (verify_crc != 0) {
        uint32_t calc_pay_crc = scar_crc32_compute(base + 64u, byte_len - 64u, 0u);
        if (calc_pay_crc != hdr.payload_crc32) return -1;
    }

    if (hdr.row_dim < 64u || hdr.row_dim > SCAR_ENGRAM_MAX_ROW_DIM || (hdr.row_dim & 63u) != 0u) return -1;
    int is_ms = ((hdr.flags & SCAR_ENGRAM_FLAG_MULTISHELL) != 0u) ? 1 : 0;
    uint32_t expected_stride = (hdr.row_dim / 64u) * (is_ms ? 12u : 10u);
    if (hdr.row_stride_bytes != expected_stride) return -1;
    if (hdr.num_heads == 0u || hdr.num_heads > SCAR_ENGRAM_MAX_HEADS) return -1;
    if (hdr.ngram_size != 2u && hdr.ngram_size != 3u) return -1;
    if (hdr.num_entries == 0ULL) return -1;

    if ((hdr.meta_offset & 63ULL) != 0ULL || hdr.meta_offset < 64ULL) return -1;
    if ((hdr.data_offset & 63ULL) != 0ULL || hdr.data_offset < 64ULL) return -1;

    uint64_t meta_bytes = (3ULL + 2ULL * (uint64_t)hdr.num_heads) * 8ULL;
    uint64_t data_bytes = 0ULL;
    if (scar_checked_mul_u64(hdr.num_entries, (uint64_t)hdr.row_stride_bytes, &data_bytes) != 0) {
        return -1;
    }
    uint64_t file_len = (uint64_t)byte_len;
    if (!scar_range_in_bounds_u64(hdr.meta_offset, meta_bytes, file_len)) return -1;
    if (!scar_range_in_bounds_u64(hdr.data_offset, data_bytes, file_len)) return -1;

    ScarSpan64 spans[3] = {
        {0ULL, 64ULL},
        {hdr.meta_offset, hdr.meta_offset + meta_bytes},
        {hdr.data_offset, hdr.data_offset + data_bytes}
    };
    if (!scar_spans64_verify_disjoint(spans, 3u)) return -1;

    const uint8_t* mp = base + (size_t)hdr.meta_offset;
    for (uint32_t k = 0u; k < 3u; ++k) {
        out_view->multipliers[k] = scar_ld_le_i64(mp + (size_t)k * 8u);
    }
    const uint8_t* off_p = mp + 24u;
    const uint8_t* voc_p = off_p + (size_t)hdr.num_heads * 8u;
    for (uint32_t h = 0u; h < hdr.num_heads; ++h) {
        int64_t hoff = scar_ld_le_i64(off_p + (size_t)h * 8u);
        int64_t hvoc = scar_ld_le_i64(voc_p + (size_t)h * 8u);
        if (hoff < 0 || hvoc <= 0) {
            memset(out_view, 0, sizeof(*out_view));
            return -1;
        }
        uint64_t uoff = (uint64_t)hoff;
        uint64_t uvoc = (uint64_t)hvoc;
        if (uoff > hdr.num_entries || uvoc > hdr.num_entries - uoff) {
            memset(out_view, 0, sizeof(*out_view));
            return -1;
        }
        out_view->head_offsets[h]     = hoff;
        out_view->head_vocab_sizes[h] = hvoc;
    }

    out_view->base_ptr = base;
    out_view->byte_len = byte_len;
    out_view->hdr      = hdr;
    out_view->data_ptr = base + (size_t)hdr.data_offset;
    return 0;
}

int scar_engram_encode_row_f32(const float* row_in, uint32_t row_dim, int use_multishell, uint8_t* out_packed) {
    if (row_in == NULL || out_packed == NULL) return -1;
    if (row_dim < 64u || row_dim > SCAR_ENGRAM_MAX_ROW_DIM || (row_dim & 63u) != 0u) return -1;

    scar_ensure_global_luts();
    const float* signs64 = scar_get_canonical_signs64();
    uint32_t nblk = row_dim / 64u;
    size_t blk_stride = use_multishell ? 12u : 10u;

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

        uint16_t sc_h = 0u;
        if (scar_isfinite_f32(sc) && sc > 0.0f) {
            if (sc > SCAR_FP16_MAX_F32) {
                sc_h = 0x7BFFu;
            } else {
                sc_h = scar_f32_to_f16_bits(sc);
                if ((sc_h & 0x8000u) != 0u || (sc_h & 0x7C00u) == 0x7C00u) {
                    sc_h = 0x7BFFu;
                }
            }
        }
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

int scar_engram_decode_row_o1_f32(const ScarEngramView* view, uint64_t row_idx, float* out_row) {
    if (view == NULL || view->data_ptr == NULL || out_row == NULL) return -1;
    if (row_idx >= view->hdr.num_entries) return -1;

    uint64_t byte_off = 0ULL;
    if (scar_checked_mul_u64(row_idx, (uint64_t)view->hdr.row_stride_bytes, &byte_off) != 0) {
        return -1;
    }
    if (!scar_u64_fits_size_t(byte_off)) return -1;

    scar_ensure_global_luts();
    const float (*e8_lut)[8] = scar_get_canonical_e8_lut();
    const float* signs64 = scar_get_canonical_signs64();
    int is_ms = ((view->hdr.flags & SCAR_ENGRAM_FLAG_MULTISHELL) != 0u) ? 1 : 0;
    size_t blk_stride = is_ms ? 12u : 10u;
    uint32_t nblk = view->hdr.row_dim / 64u;
    const uint8_t* row_ptr = view->data_ptr + (size_t)byte_off;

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
    if (row_dim < 64u || row_dim > SCAR_ENGRAM_MAX_ROW_DIM || (row_dim & 63u) != 0u) return 0u;
    if (num_heads == 0u || num_heads > SCAR_ENGRAM_MAX_HEADS) return 0u;
    if (ngram_size != 2u && ngram_size != 3u) return 0u;
    if (num_entries == 0ULL) return 0u;
    if (multipliers == NULL || head_offsets == NULL || head_vocab_sizes == NULL) return 0u;

    for (uint32_t h = 0u; h < num_heads; ++h) {
        if (head_offsets[h] < 0 || head_vocab_sizes[h] <= 0) return 0u;
        uint64_t uoff = (uint64_t)head_offsets[h];
        uint64_t uvoc = (uint64_t)head_vocab_sizes[h];
        if (uoff > num_entries || uvoc > num_entries - uoff) return 0u;
    }

    uint32_t stride = (row_dim / 64u) * (use_multishell ? 12u : 10u);
    uint64_t meta_bytes = (3ULL + 2ULL * (uint64_t)num_heads) * 8ULL;
    uint64_t meta_aligned = 0ULL;
    uint64_t data_bytes = 0ULL;
    uint64_t data_aligned = 0ULL;
    if (scar_checked_align_pow2_u64(meta_bytes, 64ULL, &meta_aligned) != 0) return 0u;
    if (scar_checked_mul_u64(num_entries, (uint64_t)stride, &data_bytes) != 0) return 0u;
    if (scar_checked_align_pow2_u64(data_bytes, 64ULL, &data_aligned) != 0) return 0u;

    uint64_t meta_off = 64ULL;
    uint64_t data_off = meta_off;
    uint64_t total_u64 = 0ULL;
    if (scar_checked_add_u64(&data_off, meta_aligned) != 0) return 0u;
    total_u64 = data_off;
    if (scar_checked_add_u64(&total_u64, data_aligned) != 0) return 0u;
    if (!scar_u64_fits_size_t(total_u64)) return 0u;

    size_t total = (size_t)total_u64;
    if (dst == NULL) return total;
    if (packed_rows == NULL || dst_cap < total) return 0u;

    memset(dst, 0, total);
    ScarEngramHeaderV1 hdr;
    memset(&hdr, 0, sizeof(hdr));
    memcpy(hdr.magic, SCAR_ENGRAM_MAGIC, 8u);
    hdr.version          = SCAR_ENGRAM_VERSION;
    hdr.flags            = use_multishell ? SCAR_ENGRAM_FLAG_MULTISHELL : 0u;
    hdr.row_dim          = row_dim;
    hdr.row_stride_bytes = stride;
    hdr.num_heads        = num_heads;
    hdr.ngram_size       = ngram_size;
    hdr.num_entries      = num_entries;
    hdr.meta_offset      = meta_off;
    hdr.data_offset      = data_off;

    uint8_t* mp = dst + (size_t)meta_off;
    for (uint32_t k = 0u; k < 3u; ++k) {
        uint64_t u = 0ULL;
        memcpy(&u, &multipliers[k], sizeof(u));
        scar_st_le64(mp + (size_t)k * 8u, u);
    }
    uint8_t* off_p = mp + 24u;
    uint8_t* voc_p = off_p + (size_t)num_heads * 8u;
    for (uint32_t h = 0u; h < num_heads; ++h) {
        uint64_t uo = 0ULL, uv = 0ULL;
        memcpy(&uo, &head_offsets[h], sizeof(uo));
        memcpy(&uv, &head_vocab_sizes[h], sizeof(uv));
        scar_st_le64(off_p + (size_t)h * 8u, uo);
        scar_st_le64(voc_p + (size_t)h * 8u, uv);
    }
    memcpy(dst + (size_t)data_off, packed_rows, (size_t)data_bytes);

    scar_seal_header64_crc32(dst, total, &hdr, &hdr.payload_crc32, &hdr.hdr_crc32);
    ScarEngramView chk;
    if (scar_engram_view_bind(dst, total, 1, &chk) != 0) return 0u;
    return total;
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
        if (cur <= prev) return -1;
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
            if (mlen != llen + rlen ||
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

typedef struct {
    uint64_t key;
    uint32_t rank;
    uint32_t merged_id;
    uint8_t  used;
} ScarBpeMergeSlot;

size_t scar_bpe_encode_bytes(
    const ScarBpeView* view,
    const uint8_t* text,
    size_t text_len,
    uint32_t* out_ids,
    size_t out_cap
) {
    if (view == NULL || view->offsets_ptr == NULL || view->strings_ptr == NULL) return 0u;
    if (text_len == 0u || text == NULL) return 0u;
    if (view->hdr.num_merges > SCAR_BPE_MAX_MERGES) return 0u;
    if (view->hdr.num_merges > 0u && view->merges_ptr == NULL) return 0u;

    size_t seq_bytes = 0u;
    if (scar_checked_mul_sz(text_len, sizeof(uint32_t), &seq_bytes) != 0) return 0u;

    uint32_t byte_to_tok[256];
    for (uint32_t b = 0u; b < 256u; ++b) byte_to_tok[b] = SCAR_QW4_VACUUM_TOKEN_SENTINEL;
    for (uint32_t t = 0u; t < view->hdr.vocab_size; ++t) {
        const uint8_t* tp = NULL;
        uint32_t tlen = 0u;
        if (scar_bpe_token_bytes(view, t, &tp, &tlen) != 0) return 0u;
        if (tlen == 1u && byte_to_tok[tp[0]] == SCAR_QW4_VACUUM_TOKEN_SENTINEL) {
            byte_to_tok[tp[0]] = t;
        }
    }

    uint32_t* seq = (uint32_t*)malloc(seq_bytes);
    if (seq == NULL) return 0u;
    for (size_t i = 0u; i < text_len; ++i) {
        uint32_t tid = byte_to_tok[text[i]];
        if (tid == SCAR_QW4_VACUUM_TOKEN_SENTINEL) {
            free(seq);
            return 0u;
        }
        seq[i] = tid;
    }

    size_t n = text_len;
    if (view->hdr.num_merges > 0u && n > 1u) {
        size_t need = 0u;
        if (scar_checked_mul_sz((size_t)view->hdr.num_merges, 2u, &need) != 0 ||
            scar_checked_add_sz(need, 1u, &need) != 0) {
            free(seq);
            return 0u;
        }
        size_t ht_cap = 16u;
        while (ht_cap < need && ht_cap <= (SIZE_MAX >> 1)) ht_cap <<= 1;
        if (ht_cap <= (size_t)view->hdr.num_merges) {
            free(seq);
            return 0u;
        }
        ScarBpeMergeSlot* ht = (ScarBpeMergeSlot*)calloc(ht_cap, sizeof(ScarBpeMergeSlot));
        if (ht == NULL) {
            free(seq);
            return 0u;
        }
        size_t ht_mask = ht_cap - 1u;
        for (uint32_t m = 0u; m < view->hdr.num_merges; ++m) {
            ScarBpeMergeEntry me;
            memcpy(&me, view->merges_ptr + (size_t)m * sizeof(ScarBpeMergeEntry), sizeof(me));
            uint64_t k = ((uint64_t)me.left_id << 32) | (uint64_t)me.right_id;
            size_t slot = (size_t)(scar_core_splitmix64(k) & (uint64_t)ht_mask);
            while (ht[slot].used) slot = (slot + 1u) & ht_mask;
            ht[slot].key       = k;
            ht[slot].rank      = m;
            ht[slot].merged_id = me.merged_id;
            ht[slot].used      = 1u;
        }

        while (n > 1u) {
            uint32_t best_rank = UINT32_MAX;
            uint32_t best_l = 0u, best_r = 0u, best_m = 0u;
            for (size_t i = 0u; i + 1u < n; ++i) {
                uint64_t k = ((uint64_t)seq[i] << 32) | (uint64_t)seq[i + 1u];
                size_t slot = (size_t)(scar_core_splitmix64(k) & (uint64_t)ht_mask);
                while (ht[slot].used) {
                    if (ht[slot].key == k) {
                        if (ht[slot].rank < best_rank) {
                            best_rank = ht[slot].rank;
                            best_l = seq[i];
                            best_r = seq[i + 1u];
                            best_m = ht[slot].merged_id;
                        }
                        break;
                    }
                    slot = (slot + 1u) & ht_mask;
                }
            }
            if (best_rank == UINT32_MAX) break;
            size_t w = 0u;
            for (size_t i = 0u; i < n; ) {
                if (i + 1u < n && seq[i] == best_l && seq[i + 1u] == best_r) {
                    seq[w++] = best_m;
                    i += 2u;
                } else {
                    seq[w++] = seq[i++];
                }
            }
            n = w;
        }
        free(ht);
    }

    if (out_ids != NULL) {
        if (n > out_cap) {
            free(seq);
            return 0u;
        }
        memcpy(out_ids, seq, n * sizeof(uint32_t));
    }
    free(seq);
    return n;
}
