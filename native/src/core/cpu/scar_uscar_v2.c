/*
 * native/src/c99/scar_uscar_v2.c
 *
 * Modular Knowledge Cartridge Store ("USCARv2\0", 64-Byte Aligned Mmap + CRC32):
 *   1. uscar_v2_create_file:
 *      Pre-allocates 64B-aligned UScarBucketDirEntry[num_buckets] (with Gosset E8 bucket centroids),
 *      UScarCartridgeMeta[num_buckets * max_leaf_cap], contiguous per-bucket DualBlock
 *      (poles_block, cached dual_poles P_tilde_b, Cholesky L_b, self_gain + meta_idx), and payload slabs.
 *   2. uscar_v2_mint_rrr_cartridge:
 *      Closed-form Ridge Reduced-Rank Regression (primal Cholesky when n_obs >= d_world, dual Woodbury
 *      when n_obs < d_world — zero n_obs <= 512 ceiling!) + One-Sided Jacobi SVD rank-r_eff (A, B),
 *      routes pole_world to nearest Gosset E8 bucket, updates ONLY that bucket's (L_b, P_tilde_b).
 *   3. uscar_v2_wipe_gdpr_0x00:
 *      Surgical < 1 ms 0x00 overwrite of (pole, A, B, poles_block[slot]) for EVERY active entry of the hash,
 *      sets USCAR_FLAG_WIPED_0X00, refreshes each affected bucket's Cholesky & dual poles exactly once, and updates CRC32.
 *   4. uscar_v2_query_o1_cpu:
 *      2-level O(1)-in-T lookup: verifies layout once per call, scores h_world against Gosset E8 bucket centroids,
 *      inspects ONLY Tsallis-1.5 active top_m_buckets (<= 6), authenticates each candidate slot (bounds + slot_crc32 + finiteness)
 *      BEFORE it may contribute resonance, reads cached dual_poles (0 Gram/Halley recomputation), and accumulates
 *      A & B ONLY when gate > 0.0f.
 */

#if !defined(_POSIX_C_SOURCE) || _POSIX_C_SOURCE < 200809L
#define _POSIX_C_SOURCE 200809L
#endif

#include "scar_codec_internal.h"
#include "scar_math_2e.h"
#include "scar_operator_core.h"

#include <errno.h>
#include <fcntl.h>
#include <float.h>
#include <limits.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

static inline int uscar_check_range(uint64_t off, size_t len, size_t file_len) {
    return scar_core_uscar_range_ok_u64(off, (uint64_t)len, (uint64_t)file_len, 0ULL);
}

/* Verify USCARv2 header magic, version, structural bounds, and hdr_crc32 (single-source) */
int uscar_v2_verify_header_crc_bytes(const uint8_t* base, size_t byte_len, UScarHeaderV2* out_hdr) {
    if (base == NULL || byte_len < sizeof(UScarHeaderV2)) {
        return -1;
    }
    UScarHeaderV2 hdr;
    memcpy(&hdr, base, sizeof(hdr));
    if (memcmp(hdr.magic, "USCARv2\0", 8u) != 0 || hdr.version != 2u) {
        return -1;
    }
    if (scar_crc32_compute(&hdr, offsetof(UScarHeaderV2, hdr_crc32), 0u) != hdr.hdr_crc32) {
        return -1;
    }
    if (hdr.d_world < 8u || (hdr.d_world & 7u) != 0u || hdr.d_bus == 0u ||
        hdr.num_buckets == 0u || hdr.max_leaf_cap == 0u || hdr.max_leaf_cap > 64u ||
        hdr.max_rank == 0u || !scar_isfinite_f32(hdr.biorth_lambda)) {
        return -1;
    }
    uint64_t max_carts = (uint64_t)hdr.num_buckets * (uint64_t)hdr.max_leaf_cap;
    if (max_carts > (uint64_t)UINT32_MAX || (uint64_t)hdr.num_cartridges > max_carts) {
        return -1;
    }
    if (!scar_core_uscar_range_ok_u64(hdr.dir_offset, (uint64_t)hdr.num_buckets * (uint64_t)sizeof(UScarBucketDirEntry), (uint64_t)byte_len, 7ULL) ||
        !scar_core_uscar_range_ok_u64(hdr.meta_offset, max_carts * (uint64_t)sizeof(UScarCartridgeMeta), (uint64_t)byte_len, 7ULL)) {
        return -1;
    }
    if (out_hdr != NULL) {
        *out_hdr = hdr;
    }
    return 0;
}

static int uscar_v2_verify_header_crc(const uint8_t* base, size_t byte_len, UScarHeaderV2* out_hdr) {
    return uscar_v2_verify_header_crc_bytes(base, byte_len, out_hdr);
}

uint32_t uscar_v2_compute_slot_crc(
    const uint8_t* base,
    const UScarCartridgeMeta* mc,
    uint32_t dw,
    uint32_t db
) {
    uint32_t scrc = scar_crc32_compute(base + mc->pole_off, (size_t)dw * sizeof(float), 0u);
    scrc = scar_crc32_compute(base + mc->a_off, (size_t)mc->r_eff * dw * sizeof(float), scrc);
    scrc = scar_crc32_compute(base + mc->b_off, (size_t)db * mc->r_eff * sizeof(float), scrc);
    return scrc;
}

static int uscar_validate_bucket_bounds(
    const UScarHeaderV2* hdr,
    const UScarBucketDirEntry* bkt,
    size_t file_len,
    size_t* out_slab_off,
    size_t* out_slab_len
);

/* Verifies pairwise disjointness of all USCARv2 slabs ([0,64), dir, meta, bucket centroids & slabs,
 * and cartridge payload slots) plus unique active (bucket_id, local_slot) <-> slot_meta_ids invariants. */
static int uscar_v2_verify_layout_disjoint(
    const uint8_t* base,
    size_t byte_len,
    const UScarHeaderV2* hdr,
    int check_all_slots
) {
    if (base == NULL || hdr == NULL) return -1;
    uint64_t max_carts64 = (uint64_t)hdr->num_buckets * (uint64_t)hdr->max_leaf_cap;
    if (max_carts64 > (uint64_t)UINT32_MAX || max_carts64 > 16777216ULL) {
        return -1;
    }
    uint32_t max_carts = (uint32_t)max_carts64;
    size_t span_cap = 3u + 2u * (size_t)hdr->num_buckets + (size_t)max_carts;
    ScarSpan64* spans = (ScarSpan64*)malloc(span_cap * sizeof(ScarSpan64));
    uint8_t* slot_used = (uint8_t*)calloc((size_t)max_carts > 0u ? (size_t)max_carts : 1u, sizeof(uint8_t));
    uint8_t* mid_seen  = (uint8_t*)calloc((size_t)max_carts > 0u ? (size_t)max_carts : 1u, sizeof(uint8_t));
    if (spans == NULL || slot_used == NULL || mid_seen == NULL) {
        free(spans);
        free(slot_used);
        free(mid_seen);
        return -1;
    }

    size_t n_spans = 0u;
    spans[n_spans++] = (ScarSpan64){0ULL, 64ULL};
    spans[n_spans++] = (ScarSpan64){hdr->dir_offset, hdr->dir_offset + (uint64_t)hdr->num_buckets * sizeof(UScarBucketDirEntry)};
    spans[n_spans++] = (ScarSpan64){hdr->meta_offset, hdr->meta_offset + (uint64_t)max_carts * sizeof(UScarCartridgeMeta)};

    uint32_t dw = (uint32_t)hdr->d_world;
    uint32_t db = (uint32_t)hdr->d_bus;
    size_t cent_len = (size_t)(dw >> 3);
    uint64_t sum_leaves = 0ULL;

    for (uint32_t b = 0u; b < hdr->num_buckets; ++b) {
        UScarBucketDirEntry bkt;
        memcpy(&bkt, base + (size_t)hdr->dir_offset + (size_t)b * sizeof(UScarBucketDirEntry), sizeof(bkt));
        size_t slab_off = 0u, slab_len = 0u;
        if (uscar_validate_bucket_bounds(hdr, &bkt, byte_len, &slab_off, &slab_len) != 0) {
            free(spans);
            free(slot_used);
            free(mid_seen);
            return -1;
        }
        spans[n_spans++] = (ScarSpan64){bkt.centroid_e8_off, bkt.centroid_e8_off + (uint64_t)cent_len};
        spans[n_spans++] = (ScarSpan64){(uint64_t)slab_off, (uint64_t)slab_off + (uint64_t)slab_len};

        sum_leaves += (uint64_t)bkt.leaf_count;
        uint32_t act_in_b = 0u;
        const uint8_t* mid_raw = base + (size_t)bkt.self_gain_off + (size_t)hdr->max_leaf_cap * sizeof(float);
        for (uint32_t s = 0u; s < bkt.leaf_count; ++s) {
            uint32_t mid = scar_ld_u32(mid_raw + (size_t)s * sizeof(uint32_t));
            if (mid >= hdr->num_cartridges || mid_seen[mid] != 0u) {
                free(spans);
                free(slot_used);
                free(mid_seen);
                return -1;
            }
            mid_seen[mid] = 1u;
            UScarCartridgeMeta smc;
            memcpy(&smc, base + (size_t)hdr->meta_offset + (size_t)mid * sizeof(UScarCartridgeMeta), sizeof(smc));
            if (smc.bucket_id != b || smc.local_slot != (uint16_t)s) {
                free(spans);
                free(slot_used);
                free(mid_seen);
                return -1;
            }
            if ((smc.flags & USCAR_FLAG_WIPED_0X00) == 0u) {
                if (smc.r_eff == 0u || smc.r_eff > hdr->max_rank) {
                    free(spans);
                    free(slot_used);
                    free(mid_seen);
                    return -1;
                }
                ++act_in_b;
            } else if (smc.r_eff != 0u || smc.slot_crc32 != 0u || smc.doc_hash != 0ULL) {
                free(spans);
                free(slot_used);
                free(mid_seen);
                return -1;
            }
        }
        if (act_in_b != bkt.active_count) {
            free(spans);
            free(slot_used);
            free(mid_seen);
            return -1;
        }
    }
    if (sum_leaves != (uint64_t)hdr->num_cartridges) {
        free(spans);
        free(slot_used);
        free(mid_seen);
        return -1;
    }

    size_t pole_len = 0u, a_len = 0u, full_slot_len = 0u;
    if (uscar_v2_calc_slot_layout(dw, db, hdr->max_rank, &pole_len, &a_len, NULL, &full_slot_len) != 0) {
        free(spans);
        free(slot_used);
        free(mid_seen);
        return -1;
    }
    uint32_t n_scan = check_all_slots ? max_carts : hdr->num_cartridges;

    for (uint32_t cid = 0u; cid < max_carts; ++cid) {
        UScarCartridgeMeta cm;
        memcpy(&cm, base + (size_t)hdr->meta_offset + (size_t)cid * sizeof(UScarCartridgeMeta), sizeof(cm));
        int must_check_geom = (cid < n_scan) || (cm.pole_off != 0ULL || cm.a_off != 0ULL || cm.b_off != 0ULL);
        if (must_check_geom) {
            if ((cm.pole_off & 3ULL) != 0ULL || (cm.a_off & 3ULL) != 0ULL || (cm.b_off & 3ULL) != 0ULL ||
                !uscar_check_range(cm.pole_off, full_slot_len, byte_len) ||
                cm.a_off != cm.pole_off + (uint64_t)pole_len ||
                cm.b_off != cm.pole_off + (uint64_t)pole_len + (uint64_t)a_len) {
                free(spans);
                free(slot_used);
                free(mid_seen);
                return -1;
            }
            spans[n_spans++] = (ScarSpan64){cm.pole_off, cm.pole_off + (uint64_t)full_slot_len};
        }
        if (cid < hdr->num_cartridges) {
            if (mid_seen[cid] == 0u) {
                free(spans);
                free(slot_used);
                free(mid_seen);
                return -1;
            }
            if ((cm.flags & USCAR_FLAG_WIPED_0X00) == 0u) {
                if (cm.bucket_id >= hdr->num_buckets || cm.local_slot >= hdr->max_leaf_cap ||
                    cm.r_eff == 0u || cm.r_eff > hdr->max_rank) {
                    free(spans);
                    free(slot_used);
                    free(mid_seen);
                    return -1;
                }
                UScarBucketDirEntry cbkt;
                memcpy(&cbkt, base + (size_t)hdr->dir_offset + (size_t)cm.bucket_id * sizeof(UScarBucketDirEntry), sizeof(cbkt));
                if (cm.local_slot >= cbkt.leaf_count) {
                    free(spans);
                    free(slot_used);
                    free(mid_seen);
                    return -1;
                }
                const uint8_t* mid_raw = base + (size_t)cbkt.self_gain_off + (size_t)hdr->max_leaf_cap * sizeof(float);
                if (scar_ld_u32(mid_raw + (size_t)cm.local_slot * sizeof(uint32_t)) != cid) {
                    free(spans);
                    free(slot_used);
                    free(mid_seen);
                    return -1;
                }
                size_t flat_idx = (size_t)cm.bucket_id * (size_t)hdr->max_leaf_cap + (size_t)cm.local_slot;
                if (slot_used[flat_idx] != 0u) {
                    free(spans);
                    free(slot_used);
                    free(mid_seen);
                    return -1;
                }
                slot_used[flat_idx] = 1u;
            } else if (cm.r_eff != 0u || cm.slot_crc32 != 0u || cm.doc_hash != 0ULL) {
                free(spans);
                free(slot_used);
                free(mid_seen);
                return -1;
            }
        }
    }

    int disj_ok = scar_spans64_verify_disjoint(spans, n_spans);
    free(spans);
    free(slot_used);
    free(mid_seen);
    return disj_ok ? 0 : -1;
}

/* Full container CRC32 + bounds + disjointness + slot_crc32 + IEEE-754 finiteness verification when opening USCARv2 stores
 * (100% alignment-safe on arbitrary byte buffers via memcpy / scar_ld_f32 / scar_ld_u32) */
int uscar_v2_verify_full_bytes(const uint8_t* base, size_t byte_len) {
    UScarHeaderV2 hdr;
    if (uscar_v2_verify_header_crc(base, byte_len, &hdr) != 0) {
        return -1;
    }
    if (scar_crc32_compute(base + 64u, byte_len - 64u, 0u) != hdr.payload_crc32) {
        return -1;
    }
    if (uscar_v2_verify_layout_disjoint(base, byte_len, &hdr, 1) != 0) {
        return -1;
    }
    uint32_t dw = (uint32_t)hdr.d_world;
    uint32_t db = (uint32_t)hdr.d_bus;
    size_t full_slot_len = 0u;
    if (uscar_v2_calc_slot_layout(dw, db, hdr.max_rank, NULL, NULL, NULL, &full_slot_len) != 0) {
        return -1;
    }
    for (uint32_t b = 0u; b < hdr.num_buckets; ++b) {
        UScarBucketDirEntry bkt;
        memcpy(&bkt, base + (size_t)hdr.dir_offset + (size_t)b * sizeof(UScarBucketDirEntry), sizeof(bkt));
        if (uscar_validate_bucket_bounds(&hdr, &bkt, byte_len, NULL, NULL) != 0) {
            return -1;
        }
        const uint8_t* b_poles_raw = base + (size_t)bkt.poles_block_off;
        const uint8_t* b_duals_raw = base + (size_t)bkt.dual_poles_off;
        const uint8_t* b_gains_raw = base + (size_t)bkt.self_gain_off;
        const uint8_t* b_mids_raw  = b_gains_raw + (size_t)hdr.max_leaf_cap * sizeof(float);
        for (uint32_t s = 0u; s < bkt.leaf_count; ++s) {
            if (!scar_isfinite_f32(scar_ld_f32(b_gains_raw + (size_t)s * sizeof(float)))) return -1;
            uint32_t mid = scar_ld_u32(b_mids_raw + (size_t)s * sizeof(uint32_t));
            UScarCartridgeMeta smc;
            memcpy(&smc, base + (size_t)hdr.meta_offset + (size_t)mid * sizeof(UScarCartridgeMeta), sizeof(smc));
            if ((smc.flags & USCAR_FLAG_WIPED_0X00) != 0u) {
                uint8_t nz = 0u;
                for (size_t bi = 0u; bi < sizeof(float); ++bi) nz |= b_gains_raw[(size_t)s * sizeof(float) + bi];
                const uint8_t* sp_bytes = b_poles_raw + (size_t)s * (size_t)dw * sizeof(float);
                const uint8_t* sd_bytes = b_duals_raw + (size_t)s * (size_t)dw * sizeof(float);
                for (size_t bi = 0u; bi < (size_t)dw * sizeof(float); ++bi) nz |= sp_bytes[bi] | sd_bytes[bi];
                if (nz != 0u) return -1;
            } else {
                for (uint32_t d = 0u; d < dw; ++d) {
                    size_t idx = (size_t)s * (size_t)dw + (size_t)d;
                    if (!scar_isfinite_f32(scar_ld_f32(b_poles_raw + idx * sizeof(float))) ||
                        !scar_isfinite_f32(scar_ld_f32(b_duals_raw + idx * sizeof(float)))) {
                        return -1;
                    }
                }
            }
        }
    }
    for (uint32_t cid = 0u; cid < hdr.num_cartridges; ++cid) {
        UScarCartridgeMeta cm;
        memcpy(&cm, base + (size_t)hdr.meta_offset + (size_t)cid * sizeof(UScarCartridgeMeta), sizeof(cm));
        if ((cm.flags & USCAR_FLAG_WIPED_0X00) != 0u) {
            if (cm.r_eff != 0u || cm.slot_crc32 != 0u || cm.doc_hash != 0ULL) return -1;
            const uint8_t* w_raw = base + (size_t)cm.pole_off;
            uint8_t nz = 0u;
            for (size_t bi = 0u; bi < full_slot_len; ++bi) nz |= w_raw[bi];
            if (nz != 0u) return -1;
            continue;
        }
        if (cm.r_eff == 0u || !scar_isfinite_f32(cm.horizon_kappa) ||
            uscar_v2_validate_cartridge_slot(base, byte_len, &hdr, &cm, 1, NULL, NULL) != 0) {
            return -1;
        }
        const uint8_t* p_raw = base + (size_t)cm.pole_off;
        const uint8_t* a_raw = base + (size_t)cm.a_off;
        const uint8_t* b_raw = base + (size_t)cm.b_off;
        for (uint32_t d = 0u; d < dw; ++d) {
            if (!scar_isfinite_f32(scar_ld_f32(p_raw + (size_t)d * sizeof(float)))) return -1;
        }
        for (size_t k = 0u; k < (size_t)cm.r_eff * (size_t)dw; ++k) {
            if (!scar_isfinite_f32(scar_ld_f32(a_raw + k * sizeof(float)))) return -1;
        }
        for (size_t k = 0u; k < (size_t)db * (size_t)cm.r_eff; ++k) {
            if (!scar_isfinite_f32(scar_ld_f32(b_raw + k * sizeof(float)))) return -1;
        }
    }
    return 0;
}

static double uscar_dot_f64_sanitized(const float* a, const float* b, uint32_t n) {
    double acc = 0.0;
    for (uint32_t d = 0u; d < n; ++d) {
        acc += (double)scar_sanitize_f32(a[d]) * (double)scar_sanitize_f32(b[d]);
    }
    return acc;
}

static float uscar_safe_cos_f64(const float* u_unit, const float* v_any, uint32_t n) {
    double ab = 0.0, aa = 0.0, bb = 0.0;
    for (uint32_t d = 0u; d < n; ++d) {
        double ua = (double)scar_sanitize_f32(u_unit[d]);
        double vb = (double)scar_sanitize_f32(v_any[d]);
        ab += ua * vb;
        aa += ua * ua;
        bb += vb * vb;
    }
    if (aa <= 0.0 || bb <= 0.0) {
        return 0.0f;
    }
    double denom = sqrt(aa) * sqrt(bb);
    if (!scar_isfinite_f64(denom) || denom <= 0.0) {
        return 0.0f;
    }
    double c = ab / denom;
    if (!scar_isfinite_f64(c)) return 0.0f;
    if (c > 1.0) c = 1.0;
    if (c < -1.0) c = -1.0;
    return (float)c;
}

/* Helper: rotate vector [d_world] into E8 routing domain */
static void uscar_rotate_world_vec(const float* src_unit, float* dst_rot, uint32_t d_world) {
    memcpy(dst_rot, src_unit, (size_t)d_world * sizeof(float));
    if ((d_world & 63u) == 0u) {
        scar_simd_fwht64_batch_f32(dst_rot, (size_t)(d_world >> 6), scar_get_canonical_signs64());
    }
}

/* Exact cosine between unit rotated query [d_world] and E8-coded centroid [d_world / 8] using exact lattice n2_int. */
static float uscar_score_e8_centroid(const float* q_rot, const uint8_t* c_e8, uint32_t d_world) {
    const float (*lut_e8)[8] = scar_get_canonical_e8_lut();
    uint32_t ng8 = d_world >> 3;
    float acc = 0.0f;
    uint32_t n2_int = 0u;
    for (uint32_t g = 0u; g < ng8; ++g) {
        uint8_t c = c_e8[g];
        if (c != 0u) {
            const float* u = lut_e8[c];
            const float* qr = q_rot + (g << 3);
            for (int d = 0; d < 8; ++d) {
                acc = fmaf(qr[d], u[d], acc);
            }
            n2_int += scar_core_uscar_e8_code_n2_u32((uint32_t)c);
        }
    }
    return scar_core_uscar_e8_cos_from_dot_f32(acc, n2_int);
}

/* Wave L2 (L-A): Subspace-aware Data-Adaptive E8 pole encoder (s_enc = sqrt(8 * G_act)).
 * Bit-identical to sqrt(d_world) for full-D Titan poles (G_act == d_world/8) while eliminating the
 * 2.83x H_8 saturation bias on orthogonal Slice(hkv) poles (G_act == hd/8 << d_world/8). */
static void uscar_encode_pole_rot_e8(const float* pole_rot, uint32_t dw, uint8_t* out_e8) {
    uint32_t ng8 = dw >> 3;
    uint32_t g_act = 0u;
    for (uint32_t g = 0u; g < ng8; ++g) {
        const float* pg = pole_rot + (g << 3);
        float n2 = 0.0f;
        for (int d = 0; d < 8; ++d) n2 += pg[d] * pg[d];
        if (n2 > 1.0e-12f) g_act++;
    }
    float s_enc = (g_act > 0u) ? sqrtf(8.0f * (float)g_act) : sqrtf((float)dw);
    for (uint32_t g = 0u; g < ng8; ++g) {
        const float* pg = pole_rot + (g << 3);
        float v8[8];
        float n2 = 0.0f;
        for (int d = 0; d < 8; ++d) {
            v8[d] = pg[d] * s_enc;
            n2 += v8[d] * v8[d];
        }
        out_e8[g] = (n2 > 1.0e-8f) ? scar_conway_sloane_encode_vec8_fast(v8) : 0u;
    }
}

/* Wave L2 (R3): Single-source memoryless Data-Adaptive centroid_e8 updater:
 * centroid_e8 = f({p_s : s in active(bkt)}) with zero residual history from wiped or overwritten poles.
 *   - active_count == 0 -> physical 0x00 overwrite (0 bits Holevo leakage);
 *   - active_count >  0 -> unit-normalized sum of surviving active poles (checking !(pnorm >= 1e-4f) because
 *     scar_unit_row_2e_f32 rescales amax -> [1, 2) before checking eps!), falling back to the first surviving
 *     active pole with norm >= 1e-4f, or 0x00 if every surviving pole is degenerate zero. */
static void uscar_refresh_bucket_centroid_e8(
    uint8_t* base,
    const UScarHeaderV2* hdr,
    const UScarBucketDirEntry* bkt,
    float* pole_sum, /* [dw] scratch */
    float* pole_rot  /* [dw] scratch */
) {
    uint32_t dw = (uint32_t)hdr->d_world;
    size_t ng8 = (size_t)(dw >> 3);
    size_t cent_off = (size_t)bkt->centroid_e8_off;
    if (bkt->active_count == 0u) {
        memset(base + cent_off, 0, ng8);
        return;
    }
    const UScarCartridgeMeta* metas = (const UScarCartridgeMeta*)(const void*)(base + hdr->meta_offset);
    const float* bkt_poles = (const float*)(const void*)(base + bkt->poles_block_off);
    const float* gains = (const float*)(const void*)(base + bkt->self_gain_off);
    const uint32_t* slot_meta_ids = (const uint32_t*)(const void*)(gains + hdr->max_leaf_cap);
    memset(pole_sum, 0, (size_t)dw * sizeof(float));
    int has_surv = 0;
    for (uint32_t s = 0u; s < bkt->leaf_count; ++s) {
        uint32_t mid = slot_meta_ids[s];
        if (mid < hdr->num_cartridges && (metas[mid].flags & USCAR_FLAG_WIPED_0X00) == 0u) {
            has_surv = 1;
            const float* ps = bkt_poles + (size_t)s * (size_t)dw;
            for (uint32_t d = 0u; d < dw; ++d) pole_sum[d] += ps[d];
        }
    }
    if (!has_surv) {
        memset(base + cent_off, 0, ng8);
        return;
    }
    float pnorm = scar_unit_row_2e_f32(pole_sum, pole_sum, (int)dw, SCAR_UNIT_NORM_EPS_F32);
    if (!(pnorm >= 1.0e-4f)) {
        int found_nz = 0;
        for (uint32_t s = 0u; s < bkt->leaf_count; ++s) {
            uint32_t mid = slot_meta_ids[s];
            if (mid < hdr->num_cartridges && (metas[mid].flags & USCAR_FLAG_WIPED_0X00) == 0u) {
                float sn = scar_unit_row_2e_f32(bkt_poles + (size_t)s * (size_t)dw, pole_sum, (int)dw, SCAR_UNIT_NORM_EPS_F32);
                if (sn >= 1.0e-4f) {
                    found_nz = 1;
                    break;
                }
            }
        }
        if (!found_nz) {
            memset(base + cent_off, 0, ng8);
            return;
        }
    }
    uscar_rotate_world_vec(pole_sum, pole_rot, dw);
    uscar_encode_pole_rot_e8(pole_rot, dw, base + cent_off);
}

int uscar_v2_compute_struct_meta_crc(
    const uint8_t* base,
    size_t byte_len,
    const UScarHeaderV2* hdr,
    uint32_t* out_meta_crc
) {
    if (out_meta_crc != NULL) *out_meta_crc = 0u;
    if (base == NULL || hdr == NULL || out_meta_crc == NULL || byte_len < sizeof(UScarHeaderV2)) {
        return -1;
    }
    if (hdr->d_world < 8u || (hdr->d_world & 7u) != 0u || hdr->d_bus == 0u ||
        hdr->num_buckets == 0u || hdr->max_leaf_cap == 0u || hdr->max_leaf_cap > 64u ||
        hdr->max_rank == 0u) {
        return -1;
    }
    uint64_t max_carts64 = (uint64_t)hdr->num_buckets * (uint64_t)hdr->max_leaf_cap;
    if (max_carts64 > 16777216ULL || (uint64_t)hdr->num_cartridges > max_carts64) {
        return -1;
    }
    size_t dir_bytes = 0u, meta_bytes = 0u, gain_ids_len = 0u;
    if (scar_checked_mul_sz((size_t)hdr->num_buckets, sizeof(UScarBucketDirEntry), &dir_bytes) != 0 ||
        scar_checked_mul_sz((size_t)max_carts64, sizeof(UScarCartridgeMeta), &meta_bytes) != 0 ||
        scar_checked_mul_sz((size_t)hdr->max_leaf_cap, sizeof(float) + sizeof(uint32_t), &gain_ids_len) != 0) {
        return -1;
    }
    if (!scar_core_uscar_range_ok_u64(hdr->dir_offset, (uint64_t)dir_bytes, (uint64_t)byte_len, 7ULL) ||
        !scar_core_uscar_range_ok_u64(hdr->meta_offset, (uint64_t)meta_bytes, (uint64_t)byte_len, 7ULL)) {
        return -1;
    }
    uint32_t crc = scar_crc32_compute(base + (size_t)hdr->dir_offset, dir_bytes, 0u);
    crc = scar_crc32_compute(base + (size_t)hdr->meta_offset, meta_bytes, crc);
    size_t cent_len = (size_t)(hdr->d_world >> 3);
    for (uint32_t b = 0u; b < hdr->num_buckets; ++b) {
        UScarBucketDirEntry bkt;
        memcpy(&bkt, base + (size_t)hdr->dir_offset + (size_t)b * sizeof(UScarBucketDirEntry), sizeof(bkt));
        if (uscar_validate_bucket_bounds(hdr, &bkt, byte_len, NULL, NULL) != 0) {
            return -1;
        }
        crc = scar_crc32_compute(base + (size_t)bkt.centroid_e8_off, cent_len, crc);
        crc = scar_crc32_compute(base + (size_t)bkt.self_gain_off, gain_ids_len, crc);
        /* Cover live MAP_SHARED poles_block & dual_poles for active buckets (O(active), catches silent float tampering). */
        if (bkt.active_count > 0u) {
            size_t active_poles_len = (size_t)bkt.leaf_count * (size_t)hdr->d_world * sizeof(float);
            crc = scar_crc32_compute(base + (size_t)bkt.poles_block_off, active_poles_len, crc);
            crc = scar_crc32_compute(base + (size_t)bkt.dual_poles_off,  active_poles_len, crc);
        }
    }
    /* Authenticate every active cartridge payload (pole, A, B) via slot_crc32 (O(active), fail-closed Law-1). */
    for (uint32_t c = 0u; c < hdr->num_cartridges; ++c) {
        UScarCartridgeMeta mc;
        memcpy(&mc, base + (size_t)hdr->meta_offset + (size_t)c * sizeof(UScarCartridgeMeta), sizeof(mc));
        if ((mc.flags & USCAR_FLAG_WIPED_0X00) != 0u) continue;
        if (uscar_v2_validate_cartridge_slot(base, byte_len, hdr, &mc, 1, NULL, NULL) != 0) {
            return -1;
        }
    }
    *out_meta_crc = crc;
    return 0;
}

int uscar_v2_set_top_m_buckets(ScarMmapView* store_mmap, uint16_t top_m) {
    if (store_mmap == NULL || store_mmap->base_ptr == NULL || !store_mmap->writable ||
        ((uintptr_t)store_mmap->base_ptr & 7u) != 0u ||
        store_mmap->byte_len < sizeof(UScarHeaderV2) || top_m == 0u ||
        top_m > (uint16_t)SCAR_USCAR_TOP_M_MAX) {
        return -1;
    }
    uint8_t* base = (uint8_t*)store_mmap->base_ptr;
    size_t file_len = store_mmap->byte_len;
    UScarHeaderV2 hdr;
    if (uscar_v2_verify_header_crc(base, file_len, &hdr) != 0 ||
        uscar_v2_verify_layout_disjoint(base, file_len, &hdr, 1) != 0) {
        return -1;
    }
    uint16_t eff_m = ((uint32_t)top_m <= hdr.num_buckets) ? top_m : (uint16_t)hdr.num_buckets;
    if (hdr.top_m_buckets == eff_m) return 0;
    hdr.top_m_buckets = eff_m;
    hdr.hdr_crc32 = scar_crc32_compute(&hdr, offsetof(UScarHeaderV2, hdr_crc32), 0u);
    memcpy(base, &hdr, sizeof(hdr));
    if (store_mmap->fd >= 0 && msync(base, sizeof(hdr), MS_SYNC) != 0) {
        return -1;
    }
    return 0;
}

static int uscar_validate_bucket_bounds(
    const UScarHeaderV2* hdr,
    const UScarBucketDirEntry* bkt,
    size_t file_len,
    size_t* out_slab_off,
    size_t* out_slab_len
) {
    if (hdr == NULL || bkt == NULL) return -1;
    if (bkt->leaf_count > hdr->max_leaf_cap || bkt->active_count > bkt->leaf_count) {
        return -1;
    }
    uint32_t dw = (uint32_t)hdr->d_world;
    uint32_t cap = hdr->max_leaf_cap;
    size_t cent_len  = (size_t)(dw >> 3);
    size_t poles_len = (size_t)cap * (size_t)dw * sizeof(float);
    size_t chol_len  = (size_t)cap * (size_t)cap * sizeof(float);
    size_t gain_len  = SCAR_ALIGN64((size_t)cap * (sizeof(float) + sizeof(uint32_t)));
    if ((bkt->poles_block_off & 3ULL) != 0ULL ||
        (bkt->dual_poles_off & 3ULL) != 0ULL ||
        (bkt->cholesky_l_off & 3ULL) != 0ULL ||
        (bkt->self_gain_off & 3ULL) != 0ULL ||
        !uscar_check_range(bkt->centroid_e8_off, cent_len, file_len) ||
        !uscar_check_range(bkt->poles_block_off, poles_len, file_len) ||
        !uscar_check_range(bkt->dual_poles_off, poles_len, file_len) ||
        !uscar_check_range(bkt->cholesky_l_off, chol_len, file_len) ||
        !uscar_check_range(bkt->self_gain_off, gain_len, file_len)) {
        return -1;
    }
    if (bkt->poles_block_off + (uint64_t)poles_len > bkt->dual_poles_off ||
        bkt->dual_poles_off + (uint64_t)poles_len > bkt->cholesky_l_off ||
        bkt->cholesky_l_off + (uint64_t)chol_len > bkt->self_gain_off) {
        return -1;
    }
    uint64_t slab_end = bkt->self_gain_off + (uint64_t)gain_len;
    if (slab_end > (uint64_t)file_len) {
        return -1;
    }
    if (out_slab_off) *out_slab_off = (size_t)bkt->poles_block_off;
    if (out_slab_len) *out_slab_len = (size_t)(slab_end - bkt->poles_block_off);
    return 0;
}

int uscar_v2_validate_cartridge_slot(
    const uint8_t* base,
    size_t file_len,
    const UScarHeaderV2* hdr,
    const UScarCartridgeMeta* mc,
    int verify_crc,
    size_t* out_slot_off,
    size_t* out_slot_len
) {
    if (base == NULL || hdr == NULL || mc == NULL) return -1;
    uint32_t dw = (uint32_t)hdr->d_world;
    uint32_t db = (uint32_t)hdr->d_bus;
    if (mc->bucket_id >= hdr->num_buckets || mc->local_slot >= hdr->max_leaf_cap ||
        mc->r_eff == 0u || mc->r_eff > hdr->max_rank) {
        return -1;
    }
    size_t pole_len = 0u, a_len = 0u, slot_len = 0u;
    if (uscar_v2_calc_slot_layout(dw, db, hdr->max_rank, &pole_len, &a_len, NULL, &slot_len) != 0) {
        return -1;
    }
    if ((mc->pole_off & 3ULL) != 0ULL ||
        (mc->a_off & 3ULL) != 0ULL ||
        (mc->b_off & 3ULL) != 0ULL ||
        !uscar_check_range(mc->pole_off, slot_len, file_len) ||
        mc->a_off != mc->pole_off + (uint64_t)pole_len ||
        mc->b_off != mc->pole_off + (uint64_t)pole_len + (uint64_t)a_len) {
        return -1;
    }
    if (verify_crc &&
        uscar_v2_compute_slot_crc(base, mc, dw, db) != mc->slot_crc32) {
        return -1;
    }
    if (out_slot_off) *out_slot_off = (size_t)mc->pole_off;
    if (out_slot_len) *out_slot_len = slot_len;
    return 0;
}

int uscar_v2_verify_or_create_for_dim(
    const char* uscar_path,
    uint32_t d_world,
    uint32_t d_bus,
    uint32_t num_buckets,
    uint32_t max_leaf_cap,
    uint32_t max_rank,
    int require_writable,
    int create_if_missing
) {
    if (uscar_path == NULL || uscar_path[0] == '\0' || d_world == 0u || d_bus == 0u) {
        return -1;
    }
    int oflags = (require_writable ? O_RDWR : O_RDONLY) | O_NONBLOCK;
#ifdef O_NOFOLLOW
    oflags |= O_NOFOLLOW;
#endif
    errno = 0;
    int fd = open(uscar_path, oflags);
    if (fd >= 0) {
        struct stat ust;
        if (fstat(fd, &ust) != 0 || !S_ISREG(ust.st_mode) || ust.st_size < (off_t)sizeof(UScarHeaderV2)) {
            close(fd);
            return -1;
        }
        size_t flen = (size_t)ust.st_size;
        if ((uint64_t)flen != (uint64_t)ust.st_size) {
            close(fd);
            return -1;
        }
        void* p = mmap(NULL, flen, PROT_READ, MAP_SHARED, fd, 0);
        close(fd);
        if (p == MAP_FAILED) {
            return -1;
        }
        int vrc = uscar_v2_verify_full_bytes((const uint8_t*)p, flen);
        UScarHeaderV2 uhdr;
        if (vrc == 0) {
            memcpy(&uhdr, p, sizeof(uhdr));
        }
        munmap(p, flen);
        if (vrc != 0) {
            return -1;
        }
        if ((uint32_t)uhdr.d_world != d_world || (uint32_t)uhdr.d_bus != d_bus) {
            return -4;
        }
        return 0;
    }
    if (errno != ENOENT) {
        return -1;
    }
    if (create_if_missing < 0) {
        return -1;
    }
    if (create_if_missing == 0) {
        return 0;
    }
    if (max_rank > (uint32_t)UINT16_MAX) {
        return -1;
    }
    return uscar_v2_create_file_excl(
        uscar_path, d_world, d_bus,
        (num_buckets > 0u) ? num_buckets : 16u,
        (max_leaf_cap > 0u) ? max_leaf_cap : 32u,
        (uint16_t)((max_rank > 0u) ? max_rank : 8u),
        NULL, NULL
    );
}

/* Recomputes ONLY bucket b's Cholesky L_b, cached dual poles P_tilde_b, and self_gain_b (M <= 64) */
void uscar_v2_refresh_bucket_duals(
    uint8_t* base,
    const UScarHeaderV2* hdr,
    UScarBucketDirEntry* bkt
) {
    if (base == NULL || hdr == NULL || bkt == NULL) {
        return;
    }
    uint32_t dw = (uint32_t)hdr->d_world;
    uint32_t cap = hdr->max_leaf_cap;
    if (dw == 0u || cap == 0u || cap > 64u) {
        return;
    }
    uint32_t m = bkt->leaf_count;
    if (m > cap) m = cap;

    float* poles = (float*)(void*)(base + bkt->poles_block_off);
    float* duals = (float*)(void*)(base + bkt->dual_poles_off);
    float* chol  = (float*)(void*)(base + bkt->cholesky_l_off);
    float* gains = (float*)(void*)(base + bkt->self_gain_off);
    uint32_t* slot_meta_ids = (uint32_t*)(void*)(gains + cap);
    UScarCartridgeMeta* metas = (UScarCartridgeMeta*)(void*)(base + hdr->meta_offset);

    memset(duals, 0, (size_t)cap * (size_t)dw * sizeof(float));
    memset(chol, 0, (size_t)cap * (size_t)cap * sizeof(float));
    for (uint32_t i = 0; i < cap; ++i) {
        gains[i] = 0.0f;
    }
    if (m == 0u) {
        return;
    }

    uint8_t is_act[64];
    for (uint32_t i = 0; i < m; ++i) {
        uint32_t mid = slot_meta_ids[i];
        int wiped = (mid >= hdr->num_cartridges) ||
                    (metas[mid].flags & USCAR_FLAG_WIPED_0X00) != 0u ||
                    metas[mid].r_eff == 0u;
        is_act[i] = wiped ? 0u : 1u;
    }

    double lam = (scar_isfinite_f32(hdr->biorth_lambda) && hdr->biorth_lambda > SCAR_BIORTH_LAMBDA_MIN_F32)
        ? (double)hdr->biorth_lambda : SCAR_BIORTH_LAMBDA_DEFAULT_F64;
    (void)scar_biorth_refresh_duals_2e_f32(
        poles, is_act, m, dw, lam, duals, chol, cap, gains, NULL
    );
}

/* In-place FP64 SPD Cholesky solver: A [n, n] * X [n, nrhs] = B [n, nrhs]
 * Delegates factorization + col 0 to canonical scar_spd_cholesky_solve_f64 and
 * solves columns 1..nrhs-1 via canonical scar_spd_cholesky_solve_from_L_f64. */
static int uscar_spd_cholesky_solve_f64(int n, int nrhs, double* a_spd, double* b_io) {
    if (n <= 0 || nrhs <= 0 || a_spd == NULL || b_io == NULL) {
        return -1;
    }
    const size_t sn = (size_t)n;
    const size_t snr = (size_t)nrhs;

    double stack_col[256];
    double* col_buf = (sn <= 256u) ? stack_col : (double*)malloc(sn * sizeof(double));
    if (col_buf == NULL) {
        return -1;
    }
    int status = 0;
    for (size_t c = 0u; c < snr; ++c) {
        for (size_t i = 0u; i < sn; ++i) {
            col_buf[i] = b_io[i * snr + c];
        }
        int rc = (c == 0u)
            ? scar_spd_cholesky_solve_f64(a_spd, col_buf, col_buf, (uint32_t)n)
            : scar_spd_cholesky_solve_from_L_f64(a_spd, col_buf, col_buf, (uint32_t)n);
        if (rc != 0) {
            status = -1;
            break;
        }
        for (size_t i = 0u; i < sn; ++i) {
            b_io[i * snr + c] = col_buf[i];
        }
    }
    if (col_buf != stack_col) free(col_buf);
    return status;
}

/* Single-source deterministic Gosset E8 bucket centroid builder [num_buckets, d_world >> 3] */
int uscar_v2_build_bucket_centroids_e8(
    uint32_t num_buckets,
    uint32_t d_world,
    uint8_t* out_ce8
) {
    if (out_ce8 == NULL || num_buckets == 0u || num_buckets > 16777216u ||
        d_world < 8u || d_world > 65535u || (d_world & 7u) != 0u) {
        return -1;
    }
    size_t row_bytes = 0u, cent_bytes = 0u;
    if (scar_checked_mul_sz((size_t)d_world, sizeof(float), &row_bytes) != 0 ||
        scar_checked_mul_sz((size_t)num_buckets, row_bytes, &cent_bytes) != 0) {
        return -1;
    }
    scar_ensure_global_luts();
    float* centroids_f32 = (float*)malloc(cent_bytes);
    float* rot_buf = (float*)malloc(row_bytes);
    if (centroids_f32 == NULL || rot_buf == NULL) {
        free(centroids_f32);
        free(rot_buf);
        return -1;
    }
    scar_build_harmonic_unit_frame_f32(centroids_f32, (int)num_buckets, (int)d_world, 0x55534341525632ULL);
    float sqrt_dw = sqrtf((float)d_world);
    size_t ng8 = (size_t)(d_world >> 3);

    for (uint32_t b = 0u; b < num_buckets; ++b) {
        uscar_rotate_world_vec(centroids_f32 + (size_t)b * (size_t)d_world, rot_buf, d_world);
        uint8_t* ce8 = out_ce8 + (size_t)b * ng8;
        for (size_t g = 0u; g < ng8; ++g) {
            float v8[8];
            for (int d = 0; d < 8; ++d) {
                v8[d] = rot_buf[(g << 3) + (size_t)d] * sqrt_dw;
            }
            ce8[g] = scar_conway_sloane_encode_vec8_fast(v8);
        }
    }
    free(centroids_f32);
    free(rot_buf);
    return 0;
}

static int uscar_v2_create_file_impl(
    const char* path,
    uint32_t d_world,
    uint32_t d_bus,
    uint32_t num_buckets,
    uint32_t max_leaf_cap,
    uint16_t max_rank,
    int exclusive,
    uint64_t* out_dev,
    uint64_t* out_ino
) {
    if (path == NULL || d_world < 8u || (d_world & 7u) != 0u || d_world > 65535u ||
        d_bus == 0u || d_bus > 65535u || num_buckets == 0u ||
        max_leaf_cap == 0u || max_leaf_cap > 64u || max_rank == 0u) {
        return -1;
    }

    scar_ensure_global_luts();
    uint64_t max_carts64 = (uint64_t)num_buckets * (uint64_t)max_leaf_cap;
    /* Same 16M-cartridge ceiling enforced by every verifier (C99, Metal, CUDA): never mint an unloadable store */
    if (max_carts64 > 16777216ULL) {
        return -1;
    }
    uint32_t max_carts = (uint32_t)max_carts64;

    uint64_t dir_off = 64ULL;
    uint64_t meta_off = SCAR_ALIGN64_U64(dir_off + (uint64_t)num_buckets * sizeof(UScarBucketDirEntry));
    uint64_t cur = SCAR_ALIGN64_U64(meta_off + (uint64_t)max_carts * sizeof(UScarCartridgeMeta));

    size_t cent_stride  = SCAR_ALIGN64(d_world >> 3);
    size_t poles_stride = SCAR_ALIGN64((size_t)max_leaf_cap * (size_t)d_world * sizeof(float));
    size_t duals_stride = SCAR_ALIGN64((size_t)max_leaf_cap * (size_t)d_world * sizeof(float));
    size_t chol_stride  = SCAR_ALIGN64((size_t)max_leaf_cap * (size_t)max_leaf_cap * sizeof(float));
    size_t gain_stride  = SCAR_ALIGN64((size_t)max_leaf_cap * (sizeof(float) + sizeof(uint32_t)));

    size_t pole_slot_stride = 0u, a_slot_stride = 0u, b_slot_stride = 0u, per_cart_bytes = 0u;
    if (uscar_v2_calc_slot_layout(d_world, d_bus, max_rank,
                                  &pole_slot_stride, &a_slot_stride, &b_slot_stride,
                                  &per_cart_bytes) != 0 ||
        per_cart_bytes == 0u) {
        return -1;
    }

    size_t per_bkt_bytes = cent_stride + poles_stride + duals_stride + chol_stride + gain_stride;
    size_t dual_slab_bytes = 0u, cart_slab_bytes = 0u, hdr_dual_bytes = 0u, raw_total = 0u, total_bytes = 0u;
    if (!scar_u64_fits_size_t(cur) || per_bkt_bytes == 0u ||
        scar_checked_mul_sz((size_t)num_buckets, per_bkt_bytes, &dual_slab_bytes) != 0 ||
        scar_checked_mul_sz((size_t)max_carts, per_cart_bytes, &cart_slab_bytes) != 0 ||
        scar_checked_add_sz((size_t)cur, dual_slab_bytes, &hdr_dual_bytes) != 0 ||
        scar_checked_add_sz(hdr_dual_bytes, cart_slab_bytes, &raw_total) != 0 ||
        scar_checked_align_pow2_sz(raw_total, 64u, &total_bytes) != 0) {
        return -1;
    }

    uint8_t* img = (uint8_t*)calloc(1u, total_bytes);
    if (img == NULL) {
        return -1;
    }

    UScarBucketDirEntry* dir = (UScarBucketDirEntry*)(void*)(img + dir_off);
    UScarCartridgeMeta* metas = (UScarCartridgeMeta*)(void*)(img + meta_off);

    size_t ng8 = (size_t)(d_world >> 3);
    uint8_t* ce8_packed = (uint8_t*)malloc((size_t)num_buckets * ng8);
    if (ce8_packed == NULL || uscar_v2_build_bucket_centroids_e8(num_buckets, d_world, ce8_packed) != 0) {
        free(ce8_packed);
        free(img);
        return -1;
    }

    for (uint32_t b = 0; b < num_buckets; ++b) {
        dir[b].bucket_id = b;
        dir[b].leaf_count = 0u;
        dir[b].active_count = 0u;
        dir[b].centroid_e8_off = cur; cur += cent_stride;
        dir[b].poles_block_off = cur; cur += poles_stride;
        dir[b].dual_poles_off  = cur; cur += duals_stride;
        dir[b].cholesky_l_off  = cur; cur += chol_stride;
        dir[b].self_gain_off   = cur; cur += gain_stride;

        memcpy(img + dir[b].centroid_e8_off, ce8_packed + (size_t)b * ng8, ng8);
    }
    free(ce8_packed);

    /* Pre-assign 64B-aligned payload offsets for every cartridge slot */
    for (uint32_t c = 0; c < max_carts; ++c) {
        metas[c].pole_off = cur; cur += pole_slot_stride;
        metas[c].a_off    = cur; cur += a_slot_stride;
        metas[c].b_off    = cur; cur += b_slot_stride;
    }

    UScarHeaderV2 hdr;
    memset(&hdr, 0, sizeof(hdr));
    memcpy(hdr.magic, "USCARv2\0", 8u);
    hdr.version = 2u;
    hdr.flags = USCAR_FLAG_E8_POLE;
    hdr.d_world = (uint16_t)d_world;
    hdr.d_bus = (uint16_t)d_bus;
    hdr.num_buckets = num_buckets;
    hdr.max_leaf_cap = max_leaf_cap;
    hdr.num_cartridges = 0u;
    hdr.max_rank = max_rank;
    hdr.top_m_buckets = (uint16_t)((num_buckets >= SCAR_USCAR_DEFAULT_TOP_M) ? SCAR_USCAR_DEFAULT_TOP_M : 1u);
    hdr.biorth_lambda = SCAR_BIORTH_LAMBDA_DEFAULT_F32;
    hdr.dir_offset = dir_off;
    hdr.meta_offset = meta_off;
    scar_seal_header64_crc32(img, total_bytes, &hdr, &hdr.payload_crc32, &hdr.hdr_crc32);

    int rc = exclusive
        ? scar_write_buffer_atomic_excl(path, img, total_bytes, out_dev, out_ino)
        : scar_write_buffer_atomic(path, img, total_bytes);
    free(img);
    return rc;
}

int uscar_v2_create_file(
    const char* path,
    uint32_t d_world,
    uint32_t d_bus,
    uint32_t num_buckets,
    uint32_t max_leaf_cap,
    uint16_t max_rank
) {
    return uscar_v2_create_file_impl(path, d_world, d_bus, num_buckets, max_leaf_cap, max_rank, 0, NULL, NULL);
}

int uscar_v2_create_file_excl(
    const char* path,
    uint32_t d_world,
    uint32_t d_bus,
    uint32_t num_buckets,
    uint32_t max_leaf_cap,
    uint16_t max_rank,
    uint64_t* out_dev,
    uint64_t* out_ino
) {
    return uscar_v2_create_file_impl(path, d_world, d_bus, num_buckets, max_leaf_cap, max_rank, 1, out_dev, out_ino);
}

typedef struct {
    uint32_t            b_id;
    size_t              slab_off;
    size_t              slab_len;
    uint32_t            h_bslab_old;
    UScarBucketDirEntry old_bkt;
} UscarDirtyBkt;

/* Atomic 3-pass wipe of all active entries with cartridge_hash (optionally excluding exclude_mid).
 * Updates io_hdr->payload_crc32 & base header via O(1) GF(2) delta CRC32.
 * Returns >= 0 (number of wiped entries), or -1 on validation/OOM error (with zero mutations). */
static int uscar_wipe_matching_except(
    uint8_t* base,
    size_t file_len,
    UScarHeaderV2* io_hdr,
    uint64_t cartridge_hash,
    uint32_t exclude_mid
) {
    UScarBucketDirEntry* dir = (UScarBucketDirEntry*)(void*)(base + io_hdr->dir_offset);
    UScarCartridgeMeta* metas = (UScarCartridgeMeta*)(void*)(base + io_hdr->meta_offset);

    UscarDirtyBkt dirty_stack[16];
    UscarDirtyBkt* dirty = dirty_stack;
    uint32_t n_dirty = 0u;
    uint32_t dirty_cap = 16u;
    uint32_t n_matches = 0u;

    /* Pass 1: Read-only validation of all matching active slots & dirty bucket collection */
    size_t slot_len = 0u;
    for (uint32_t c = 0u; c < io_hdr->num_cartridges; ++c) {
        if (c == exclude_mid) continue;
        const UScarCartridgeMeta* mc = &metas[c];
        if (mc->cartridge_hash != cartridge_hash || (mc->flags & USCAR_FLAG_WIPED_0X00) != 0u) {
            continue;
        }
        size_t slot_off = 0u;
        if (uscar_v2_validate_cartridge_slot(base, file_len, io_hdr, mc, 1, &slot_off, &slot_len) != 0) {
            if (dirty != dirty_stack) free(dirty);
            return -1;
        }
        size_t bkt_slab_off = 0u, bkt_slab_len = 0u;
        if (uscar_validate_bucket_bounds(io_hdr, &dir[mc->bucket_id], file_len, &bkt_slab_off, &bkt_slab_len) != 0) {
            if (dirty != dirty_stack) free(dirty);
            return -1;
        }
        int seen = 0;
        for (uint32_t k = 0u; k < n_dirty; ++k) {
            if (dirty[k].b_id == mc->bucket_id) {
                seen = 1;
                break;
            }
        }
        if (!seen) {
            if (n_dirty >= dirty_cap) {
                uint32_t new_cap = dirty_cap * 2u;
                UscarDirtyBkt* nd = (UscarDirtyBkt*)malloc((size_t)new_cap * sizeof(UscarDirtyBkt));
                if (nd == NULL) {
                    if (dirty != dirty_stack) free(dirty);
                    return -1;
                }
                memcpy(nd, dirty, (size_t)n_dirty * sizeof(UscarDirtyBkt));
                if (dirty != dirty_stack) free(dirty);
                dirty = nd;
                dirty_cap = new_cap;
            }
            dirty[n_dirty].b_id = mc->bucket_id;
            dirty[n_dirty].slab_off = bkt_slab_off;
            dirty[n_dirty].slab_len = bkt_slab_len;
            dirty[n_dirty].old_bkt = dir[mc->bucket_id];
            dirty[n_dirty].h_bslab_old = ~scar_crc32_compute(base + bkt_slab_off, bkt_slab_len, 0xFFFFFFFFu);
            ++n_dirty;
        }
        ++n_matches;
    }

    if (n_matches == 0u) {
        if (dirty != dirty_stack) free(dirty);
        return 0;
    }

    /* Pre-allocate Pass 3 centroid-refresh scratch BEFORE Pass 2 mutations (fail-closed on OOM). */
    uint32_t dw = (uint32_t)io_hdr->d_world;
    size_t ng8 = (size_t)(dw >> 3);
    size_t scratch_bytes = 2u * (size_t)dw * sizeof(float);
    float* cent_scratch = (float*)malloc(scratch_bytes);
    if (cent_scratch == NULL) {
        if (dirty != dirty_stack) free(dirty);
        return -1;
    }
    float* pole_sum = cent_scratch;
    float* pole_rot = cent_scratch + (size_t)dw;

    /* Pass 2: Physical 0x00 GDPR erasure across all matching slots & metas */
    uint32_t crc_diff = 0u;
    for (uint32_t c = 0u; c < io_hdr->num_cartridges; ++c) {
        if (c == exclude_mid) continue;
        UScarCartridgeMeta* mc = &metas[c];
        if (mc->cartridge_hash != cartridge_hash || (mc->flags & USCAR_FLAG_WIPED_0X00) != 0u) {
            continue;
        }
        size_t slot_off = (size_t)mc->pole_off;

        uint32_t h_slot_old = ~scar_crc32_compute(base + slot_off, slot_len, 0xFFFFFFFFu);
        crc_diff ^= scar_crc32_shift_zeros(h_slot_old, file_len - (slot_off + slot_len));

        memset(base + slot_off, 0, slot_len);

        UScarBucketDirEntry* bkt = &dir[mc->bucket_id];
        float* bkt_poles = (float*)(void*)(base + bkt->poles_block_off);
        memset(bkt_poles + (size_t)mc->local_slot * dw, 0, (size_t)dw * sizeof(float));

        size_t meta_el_off = (size_t)((const uint8_t*)mc - base);
        UScarCartridgeMeta old_mc = *mc;
        mc->flags |= USCAR_FLAG_WIPED_0X00;
        mc->r_eff = 0u;
        mc->slot_crc32 = 0u;
        mc->doc_hash = 0ULL;
        crc_diff ^= scar_crc32_delta_region(
            (const uint8_t*)&old_mc, (const uint8_t*)mc,
            sizeof(UScarCartridgeMeta), file_len - (meta_el_off + sizeof(UScarCartridgeMeta))
        );
        if (bkt->active_count > 0u) {
            bkt->active_count -= 1u;
        }
    }

    /* Pass 3: Refresh each dirty bucket once (duals + memoryless GDPR 0x00 / surviving-pole centroid_e8) and fold CRC deltas */
    for (uint32_t k = 0u; k < n_dirty; ++k) {
        UScarBucketDirEntry* bkt = &dir[dirty[k].b_id];
        uscar_v2_refresh_bucket_duals(base, io_hdr, bkt);
        uint32_t h_bslab_new = ~scar_crc32_compute(base + dirty[k].slab_off, dirty[k].slab_len, 0xFFFFFFFFu);
        crc_diff ^= scar_crc32_shift_zeros(dirty[k].h_bslab_old ^ h_bslab_new, file_len - (dirty[k].slab_off + dirty[k].slab_len));

        size_t cent_off = (size_t)bkt->centroid_e8_off;
        uint32_t h_cent_old = ~scar_crc32_compute(base + cent_off, ng8, 0xFFFFFFFFu);
        uscar_refresh_bucket_centroid_e8(base, io_hdr, bkt, pole_sum, pole_rot);
        uint32_t h_cent_new = ~scar_crc32_compute(base + cent_off, ng8, 0xFFFFFFFFu);
        crc_diff ^= scar_crc32_shift_zeros(h_cent_old ^ h_cent_new, file_len - (cent_off + ng8));

        size_t bkt_dir_off = (size_t)((const uint8_t*)bkt - base);
        crc_diff ^= scar_crc32_delta_region(
            (const uint8_t*)&dirty[k].old_bkt, (const uint8_t*)bkt,
            sizeof(UScarBucketDirEntry), file_len - (bkt_dir_off + sizeof(UScarBucketDirEntry))
        );
    }

    scar_secure_zero_mem(cent_scratch, scratch_bytes);
    free(cent_scratch);
    if (dirty != dirty_stack) free(dirty);

    io_hdr->payload_crc32 ^= crc_diff;
    io_hdr->hdr_crc32 = scar_crc32_compute(io_hdr, offsetof(UScarHeaderV2, hdr_crc32), 0u);
    memcpy(base, io_hdr, sizeof(*io_hdr));
    return (int)n_matches;
}

/* 2-pass FP64 MGS2 Thin-QR of X^T [m, n] (stored row-major X [n, m]) with overflow-free norm scaling.
 * Produces Q_cols [k_out, m] (orthonormal columns of length m) and R_mat [k_out, n] (row-major, stride n)
 * such that X^T = Q_cols^T * R_mat up to machine precision (~1e-15). Handles rank-deficient/collinear inputs. */
static int uscar_thin_qr_mgs2_f64(
    uint32_t m,
    uint32_t n,
    const double* x_rows_as_cols,   /* [n, m] */
    double* q_cols,                 /* [n, m] */
    double* r_mat,                  /* [n, n] */
    uint32_t* out_k
) {
    if (out_k != NULL) *out_k = 0u;
    if (m == 0u || n == 0u || m > (uint32_t)INT_MAX || n > (uint32_t)INT_MAX ||
        x_rows_as_cols == NULL || q_cols == NULL || r_mat == NULL || out_k == NULL) {
        return -1;
    }
    size_t col_bytes = 0u, r_bytes = 0u;
    if (scar_checked_mul_sz((size_t)m, sizeof(double), &col_bytes) != 0 ||
        scar_checked_mul3_sz((size_t)n, (size_t)n, sizeof(double), &r_bytes) != 0) {
        return -1;
    }
    double* v = (double*)malloc(col_bytes);
    if (v == NULL) return -1;
    memset(r_mat, 0, r_bytes);

    uint32_t k = 0u;
    for (uint32_t j = 0u; j < n; ++j) {
        const double* xj = x_rows_as_cols + (size_t)j * (size_t)m;
        double amax0 = 0.0;
        for (uint32_t d = 0u; d < m; ++d) {
            double val = scar_isfinite_f64(xj[d]) ? xj[d] : 0.0;
            v[d] = val;
            double av = fabs(val);
            if (av > amax0) amax0 = av;
        }
        if (!(amax0 > 0.0) || !scar_isfinite_f64(amax0)) {
            continue;
        }
        double inv0 = 1.0 / amax0;
        double ss0 = 0.0;
        for (uint32_t d = 0u; d < m; ++d) {
            double s = v[d] * inv0;
            ss0 += s * s;
        }
        double col_nrm0 = amax0 * sqrt(ss0);
        if (!(col_nrm0 > 0.0) || !scar_isfinite_f64(col_nrm0)) {
            continue;
        }

        /* 2-pass Modified Gram-Schmidt: accumulate R[i, j] across BOTH passes */
        for (int pass = 0; pass < 2; ++pass) {
            for (uint32_t i = 0u; i < k; ++i) {
                const double* qi = q_cols + (size_t)i * (size_t)m;
                double dot = 0.0;
                for (uint32_t d = 0u; d < m; ++d) {
                    dot += qi[d] * v[d];
                }
                if (!scar_isfinite_f64(dot)) dot = 0.0;
                r_mat[(size_t)i * (size_t)n + (size_t)j] += dot;
                for (uint32_t d = 0u; d < m; ++d) {
                    v[d] -= dot * qi[d];
                }
            }
        }

        double ramax = 0.0;
        for (uint32_t d = 0u; d < m; ++d) {
            double av = fabs(v[d]);
            if (av > ramax) ramax = av;
        }
        if (!(ramax > 0.0) || !scar_isfinite_f64(ramax)) {
            continue;
        }
        double rinv = 1.0 / ramax;
        double rss = 0.0;
        for (uint32_t d = 0u; d < m; ++d) {
            double s = v[d] * rinv;
            rss += s * s;
        }
        double r_nrm = ramax * sqrt(rss);
        if (scar_isfinite_f64(r_nrm) && r_nrm > 1.0e-12 * col_nrm0 && r_nrm > 1.0e-150 && k < n && k < m) {
            double inv_r = 1.0 / r_nrm;
            double* qk = q_cols + (size_t)k * (size_t)m;
            for (uint32_t d = 0u; d < m; ++d) {
                qk[d] = v[d] * inv_r;
            }
            r_mat[(size_t)k * (size_t)n + (size_t)j] = r_nrm;
            k += 1u;
        }
    }
    free(v);
    *out_k = k;
    return 0;
}

int uscar_v2_mint_rrr_cartridge(
    ScarMmapView* store_mmap,
    uint64_t cartridge_hash,
    const float* q_world,           /* [N_obs, d_world] */
    const float* y_bus_target,      /* [N_obs, d_bus] */
    int n_obs,
    uint16_t r_eff,
    float ridge_lambda,
    float horizon_kappa
) {
    if (store_mmap == NULL || store_mmap->base_ptr == NULL || !store_mmap->writable ||
        ((uintptr_t)store_mmap->base_ptr & 7u) != 0u ||
        store_mmap->byte_len < 64u || q_world == NULL || y_bus_target == NULL ||
        n_obs <= 0 || r_eff == 0u || cartridge_hash == 0ULL ||
        !scar_isfinite_f32(ridge_lambda) || ridge_lambda < 0.0f ||
        !scar_isfinite_f32(horizon_kappa) || horizon_kappa < -1.0f || horizon_kappa >= 1.0f) {
        return -1;
    }

    uint8_t* base = (uint8_t*)store_mmap->base_ptr;
    size_t file_len = store_mmap->byte_len;
    UScarHeaderV2 hdr;
    if (uscar_v2_verify_header_crc(base, file_len, &hdr) != 0 ||
        uscar_v2_verify_layout_disjoint(base, file_len, &hdr, 1) != 0) {
        return -1;
    }

    uint32_t dw = (uint32_t)hdr.d_world;
    uint32_t db = (uint32_t)hdr.d_bus;
    uint64_t max_carts64 = (uint64_t)hdr.num_buckets * (uint64_t)hdr.max_leaf_cap;
    if (max_carts64 > (uint64_t)UINT32_MAX) {
        return -1;
    }
    uint32_t max_carts = (uint32_t)max_carts64;
    uint16_t r_use = r_eff;
    if (r_use > hdr.max_rank) r_use = hdr.max_rank;
    if (r_use > dw) r_use = (uint16_t)dw;
    if (r_use > db) r_use = (uint16_t)db;

    /* Sanitize Q [n_obs, dw] and compute unit domain pole */
    float* q_clean = (float*)malloc((size_t)n_obs * dw * sizeof(float));
    float* pole_w  = (float*)calloc(dw, sizeof(float));
    float row_u[SCAR_USCAR_SROT_CAP];
    float* ru = (dw <= SCAR_USCAR_SROT_CAP) ? row_u : (float*)malloc((size_t)dw * sizeof(float));
    if (q_clean == NULL || pole_w == NULL || ru == NULL) {
        free(q_clean);
        free(pole_w);
        if (ru && ru != row_u) free(ru);
        return -1;
    }

    for (int i = 0; i < n_obs; ++i) {
        scar_unit_row_2e_f32(q_world + (size_t)i * dw, ru, (int)dw, SCAR_UNIT_NORM_EPS_F32);
        for (uint32_t d = 0; d < dw; ++d) {
            q_clean[(size_t)i * dw + d] = ru[d];
            pole_w[d] += ru[d];
        }
    }
    if (ru != row_u) free(ru);
    float pole_nrm = scar_unit_row_2e_f32(pole_w, pole_w, (int)dw, SCAR_UNIT_NORM_EPS_F32);

    /* Exact Sterbenz-Dekker 2^E global target scaling across Y [n_obs, db] */
    float amax_y = 0.0f;
    for (size_t idx = 0u; idx < (size_t)n_obs * (size_t)db; ++idx) {
        float ay = fabsf(scar_sanitize_f32(y_bus_target[idx]));
        if (ay > amax_y) amax_y = ay;
    }
    float sy1 = 1.0f, sy2 = 1.0f, invy1 = 1.0f, invy2 = 1.0f;
    int ey = 0, y_is_zero = 1;
    if (amax_y > 0.0f) {
        scar_pow2_scales_from_amax_2e(amax_y, &sy1, &sy2, &invy1, &invy2, &ey, &y_is_zero);
    }

    double lam = (scar_isfinite_f32(ridge_lambda) && ridge_lambda > 1e-6f) ? (double)ridge_lambda : 1e-2;

    float* a_mat = (float*)calloc((size_t)r_use * dw, sizeof(float));
    float* b_mat = (float*)calloc((size_t)db * r_use, sizeof(float));
    if (a_mat == NULL || b_mat == NULL) {
        free(a_mat); free(b_mat); free(q_clean); free(pole_w);
        return -1;
    }

    if ((uint32_t)n_obs < dw && (uint32_t)n_obs < db) {
        /* Wave D1 Fast Exact Path: Dual Woodbury + Dual Thin-QR Core SVD (O(N^2 (dw+db) + N^3), < 3ms at D=2048!)
         * Mathematically identical to full [dw, db] Jacobi SVD on W_ridge = Q^T (Q Q^T + lam I)^{-1} Y
         * because rank(W_ridge) <= N < min(dw, db). Zero 32 MiB [dw, db] dense allocation! */
        uint32_t n_u = (uint32_t)n_obs;
        size_t nn_bytes = 0u, ndw_bytes = 0u, ndb_bytes = 0u;
        if (scar_checked_mul3_sz((size_t)n_u, (size_t)n_u, sizeof(double), &nn_bytes) != 0 ||
            scar_checked_mul3_sz((size_t)n_u, (size_t)dw,  sizeof(double), &ndw_bytes) != 0 ||
            scar_checked_mul3_sz((size_t)n_u, (size_t)db,  sizeof(double), &ndb_bytes) != 0) {
            free(a_mat); free(b_mat); free(q_clean); free(pole_w);
            return -1;
        }
        double* g_dual = (double*)calloc(1u, nn_bytes);
        double* z_dual = (double*)calloc(1u, ndb_bytes);
        double* q_f64  = (double*)malloc(ndw_bytes);
        double* q1     = (double*)calloc(1u, ndw_bytes);
        double* r1     = (double*)calloc(1u, nn_bytes);
        double* q2     = (double*)calloc(1u, ndb_bytes);
        double* r2     = (double*)calloc(1u, nn_bytes);
        if (!(g_dual && z_dual && q_f64 && q1 && r1 && q2 && r2)) {
            free(g_dual); free(z_dual); free(q_f64); free(q1); free(r1); free(q2); free(r2);
            free(a_mat); free(b_mat); free(q_clean); free(pole_w);
            return -1;
        }
        for (uint32_t i = 0u; i < n_u; ++i) {
            const float* qi = q_clean + (size_t)i * (size_t)dw;
            const float* yi = y_bus_target + (size_t)i * (size_t)db;
            for (uint32_t d = 0u; d < dw; ++d) {
                q_f64[(size_t)i * (size_t)dw + (size_t)d] = (double)qi[d];
            }
            for (uint32_t c = 0u; c < db; ++c) {
                z_dual[(size_t)i * (size_t)db + (size_t)c] = ((double)scar_sanitize_f32(yi[c]) * (double)sy1) * (double)sy2;
            }
            for (uint32_t j = 0u; j <= i; ++j) {
                double d_ij = uscar_dot_f64_sanitized(qi, q_clean + (size_t)j * (size_t)dw, dw);
                if (i == j) d_ij += lam;
                g_dual[(size_t)i * (size_t)n_u + (size_t)j] = d_ij;
                g_dual[(size_t)j * (size_t)n_u + (size_t)i] = d_ij;
            }
        }
        free(q_clean);
        q_clean = NULL;

        int chol_rc = uscar_spd_cholesky_solve_f64(n_obs, (int)db, g_dual, z_dual);
        free(g_dual);
        if (chol_rc != 0) {
            free(z_dual); free(q_f64); free(q1); free(r1); free(q2); free(r2);
            free(a_mat); free(b_mat); free(pole_w);
            return -1;
        }

        uint32_t k1 = 0u, k2 = 0u;
        int qr1_rc = uscar_thin_qr_mgs2_f64(dw, n_u, q_f64, q1, r1, &k1);
        int qr2_rc = (qr1_rc == 0) ? uscar_thin_qr_mgs2_f64(db, n_u, z_dual, q2, r2, &k2) : -1;
        free(q_f64);
        free(z_dual);
        if (qr1_rc != 0 || qr2_rc != 0) {
            free(q1); free(r1); free(q2); free(r2);
            free(a_mat); free(b_mat); free(pole_w);
            return -1;
        }

        if (k1 > 0u && k2 > 0u && amax_y > 0.0f) {
            uint32_t k_min = (k1 < k2) ? k1 : k2;
            size_t k1k2_bytes = 0u, k1km_bytes = 0u, k2km_bytes = 0u, km_bytes = 0u;
            if (scar_checked_mul3_sz((size_t)k1, (size_t)k2, sizeof(double), &k1k2_bytes) != 0 ||
                scar_checked_mul3_sz((size_t)k1, (size_t)k_min, sizeof(double), &k1km_bytes) != 0 ||
                scar_checked_mul3_sz((size_t)k2, (size_t)k_min, sizeof(double), &k2km_bytes) != 0 ||
                scar_checked_mul_sz((size_t)k_min, sizeof(double), &km_bytes) != 0) {
                free(q1); free(r1); free(q2); free(r2);
                free(a_mat); free(b_mat); free(pole_w);
                return -1;
            }
            double* c_mat = (double*)calloc(1u, k1k2_bytes);
            double* u_c   = (double*)malloc(k1km_bytes);
            double* s_c   = (double*)malloc(km_bytes);
            double* v_c   = (double*)malloc(k2km_bytes);
            if (!(c_mat && u_c && s_c && v_c)) {
                free(c_mat); free(u_c); free(s_c); free(v_c);
                free(q1); free(r1); free(q2); free(r2);
                free(a_mat); free(b_mat); free(pole_w);
                return -1;
            }
            for (uint32_t p = 0u; p < k1; ++p) {
                for (uint32_t q = 0u; q < k2; ++q) {
                    double acc = 0.0;
                    for (uint32_t j = 0u; j < n_u; ++j) {
                        acc += r1[(size_t)p * (size_t)n_u + (size_t)j] * r2[(size_t)q * (size_t)n_u + (size_t)j];
                    }
                    c_mat[(size_t)p * (size_t)k2 + (size_t)q] = acc;
                }
            }
            if (k1 >= k2) {
                scar_jacobi_svd_tall_f64((int)k1, (int)k2, c_mat, u_c, s_c, v_c);
            } else {
                double* ct_mat = (double*)malloc(k1k2_bytes);
                if (ct_mat == NULL) {
                    free(c_mat); free(u_c); free(s_c); free(v_c);
                    free(q1); free(r1); free(q2); free(r2);
                    free(a_mat); free(b_mat); free(pole_w);
                    return -1;
                }
                for (uint32_t p = 0u; p < k1; ++p) {
                    for (uint32_t q = 0u; q < k2; ++q) {
                        ct_mat[(size_t)q * (size_t)k1 + (size_t)p] = c_mat[(size_t)p * (size_t)k2 + (size_t)q];
                    }
                }
                scar_jacobi_svd_tall_f64((int)k2, (int)k1, ct_mat, v_c, s_c, u_c);
                free(ct_mat);
            }
            uint32_t k_copy = ((uint32_t)r_use < k_min) ? (uint32_t)r_use : k_min;
            for (uint32_t k = 0u; k < k_copy; ++k) {
                double sk = ((s_c[k] * (double)invy1) * (double)invy2);
                for (uint32_t d = 0u; d < dw; ++d) {
                    double u_dk = 0.0;
                    for (uint32_t p = 0u; p < k1; ++p) {
                        u_dk += q1[(size_t)p * (size_t)dw + (size_t)d] * u_c[(size_t)p * (size_t)k_min + (size_t)k];
                    }
                    a_mat[(size_t)k * (size_t)dw + (size_t)d] = scar_sanitize_f32((float)u_dk);
                }
                for (uint32_t c = 0u; c < db; ++c) {
                    double v_ck = 0.0;
                    for (uint32_t q = 0u; q < k2; ++q) {
                        v_ck += q2[(size_t)q * (size_t)db + (size_t)c] * v_c[(size_t)q * (size_t)k_min + (size_t)k];
                    }
                    double bv = v_ck * sk;
                    b_mat[(size_t)c * (size_t)r_use + (size_t)k] = scar_isfinite_f64(bv) ? scar_clamp_f64_to_f32(bv) : 0.0f;
                }
            }
            free(c_mat); free(u_c); free(s_c); free(v_c);
        } else if (k1 > 0u) {
            /* Zero-target edge case: preserve first orthonormal query direction for antipodal pole fallback */
            for (uint32_t d = 0u; d < dw; ++d) {
                a_mat[d] = scar_sanitize_f32((float)q1[d]);
            }
        }
        free(q1); free(r1); free(q2); free(r2);
    } else {
        /* Dense Primal / Dual Ridge + Full One-Sided Jacobi SVD fallback (when n_obs >= min(dw, db)) */
        double* w_ridge = (double*)calloc((size_t)dw * db, sizeof(double)); /* [dw, db] */
        if (w_ridge == NULL) {
            free(a_mat); free(b_mat); free(q_clean); free(pole_w);
            return -1;
        }
        if ((uint32_t)n_obs >= dw) {
            /* Primal SPD Cholesky: (Q^T Q + lambda I_dw) W_ridge = Q^T Y (unbounded n_obs!) */
            double* g_prim = (double*)calloc((size_t)dw * dw, sizeof(double));
            if (g_prim == NULL) {
                free(a_mat); free(b_mat); free(q_clean); free(pole_w); free(w_ridge);
                return -1;
            }
            for (int n = 0; n < n_obs; ++n) {
                const float* qn = q_clean + (size_t)n * dw;
                const float* yn = y_bus_target + (size_t)n * db;
                for (uint32_t i = 0; i < dw; ++i) {
                    double qi = (double)qn[i];
                    for (uint32_t j = 0; j <= i; ++j) {
                        g_prim[(size_t)i * dw + j] += qi * (double)qn[j];
                    }
                    for (uint32_t c = 0; c < db; ++c) {
                        double yc = ((double)scar_sanitize_f32(yn[c]) * (double)sy1) * (double)sy2;
                        w_ridge[(size_t)i * db + c] += qi * yc;
                    }
                }
            }
            for (uint32_t i = 0; i < dw; ++i) {
                g_prim[(size_t)i * dw + i] += lam;
                for (uint32_t j = 0; j < i; ++j) {
                    g_prim[(size_t)j * dw + i] = g_prim[(size_t)i * dw + j];
                }
            }
            int chol_rc = uscar_spd_cholesky_solve_f64((int)dw, (int)db, g_prim, w_ridge);
            free(g_prim);
            if (chol_rc != 0) {
                free(a_mat); free(b_mat); free(q_clean); free(pole_w); free(w_ridge);
                return -1;
            }
        } else {
            /* Dual Woodbury SPD Cholesky: W_ridge = Q^T (Q Q^T + lambda I_n)^{-1} Y (db <= n_obs < dw) */
            double* g_dual = (double*)calloc((size_t)n_obs * (size_t)n_obs, sizeof(double));
            double* z_dual = (double*)calloc((size_t)n_obs * db, sizeof(double));
            if (g_dual == NULL || z_dual == NULL) {
                free(g_dual); free(z_dual); free(a_mat); free(b_mat); free(q_clean); free(pole_w); free(w_ridge);
                return -1;
            }
            for (int i = 0; i < n_obs; ++i) {
                const float* qi = q_clean + (size_t)i * dw;
                const float* yi = y_bus_target + (size_t)i * db;
                for (uint32_t c = 0; c < db; ++c) {
                    z_dual[(size_t)i * db + c] = ((double)scar_sanitize_f32(yi[c]) * (double)sy1) * (double)sy2;
                }
                for (int j = 0; j <= i; ++j) {
                    double d_ij = uscar_dot_f64_sanitized(qi, q_clean + (size_t)j * dw, dw);
                    if (i == j) d_ij += lam;
                    g_dual[(size_t)i * (size_t)n_obs + (size_t)j] = d_ij;
                    g_dual[(size_t)j * (size_t)n_obs + (size_t)i] = d_ij;
                }
            }
            int chol_rc = uscar_spd_cholesky_solve_f64(n_obs, (int)db, g_dual, z_dual);
            if (chol_rc != 0) {
                free(g_dual); free(z_dual); free(a_mat); free(b_mat); free(q_clean); free(pole_w); free(w_ridge);
                return -1;
            }
            for (uint32_t d = 0; d < dw; ++d) {
                for (int i = 0; i < n_obs; ++i) {
                    double q_id = (double)q_clean[(size_t)i * dw + d];
                    for (uint32_t c = 0; c < db; ++c) {
                        w_ridge[(size_t)d * db + c] += q_id * z_dual[(size_t)i * db + c];
                    }
                }
            }
            free(g_dual);
            free(z_dual);
        }
        free(q_clean);
        q_clean = NULL;

        if (dw >= db) {
            double* u_svd = (double*)malloc((size_t)dw * db * sizeof(double));
            double* s_svd = (double*)malloc((size_t)db * sizeof(double));
            double* v_svd = (double*)malloc((size_t)db * db * sizeof(double));
            if (!(u_svd && s_svd && v_svd)) {
                free(u_svd); free(s_svd); free(v_svd);
                free(a_mat); free(b_mat); free(pole_w); free(w_ridge);
                return -1;
            }
            scar_jacobi_svd_tall_f64((int)dw, (int)db, w_ridge, u_svd, s_svd, v_svd);
            for (uint16_t k = 0; k < r_use; ++k) {
                double sk = (amax_y > 0.0f) ? ((s_svd[k] * (double)invy1) * (double)invy2) : 0.0;
                for (uint32_t d = 0; d < dw; ++d) {
                    a_mat[(size_t)k * dw + d] = scar_sanitize_f32((float)u_svd[(size_t)d * db + k]);
                }
                for (uint32_t c = 0; c < db; ++c) {
                    double bv = v_svd[(size_t)c * db + k] * sk;
                    b_mat[(size_t)c * r_use + k] = scar_isfinite_f64(bv) ? scar_clamp_f64_to_f32(bv) : 0.0f;
                }
            }
            free(u_svd); free(s_svd); free(v_svd);
        } else {
            double* wt = (double*)malloc((size_t)db * dw * sizeof(double));
            double* u_svd = (double*)malloc((size_t)db * dw * sizeof(double));
            double* s_svd = (double*)malloc((size_t)dw * sizeof(double));
            double* v_svd = (double*)malloc((size_t)dw * dw * sizeof(double));
            if (!(wt && u_svd && s_svd && v_svd)) {
                free(wt); free(u_svd); free(s_svd); free(v_svd);
                free(a_mat); free(b_mat); free(pole_w); free(w_ridge);
                return -1;
            }
            for (uint32_t d = 0; d < dw; ++d) {
                for (uint32_t c = 0; c < db; ++c) {
                    wt[(size_t)c * dw + d] = w_ridge[(size_t)d * db + c];
                }
            }
            scar_jacobi_svd_tall_f64((int)db, (int)dw, wt, u_svd, s_svd, v_svd);
            for (uint16_t k = 0; k < r_use; ++k) {
                double sk = (amax_y > 0.0f) ? ((s_svd[k] * (double)invy1) * (double)invy2) : 0.0;
                for (uint32_t d = 0; d < dw; ++d) {
                    a_mat[(size_t)k * dw + d] = scar_sanitize_f32((float)v_svd[(size_t)d * dw + k]);
                }
                for (uint32_t c = 0; c < db; ++c) {
                    double bv = u_svd[(size_t)c * dw + k] * sk;
                    b_mat[(size_t)c * r_use + k] = scar_isfinite_f64(bv) ? scar_clamp_f64_to_f32(bv) : 0.0f;
                }
            }
            free(wt); free(u_svd); free(s_svd); free(v_svd);
        }
        free(w_ridge);
    }

    /* Fallback pole if antipodal queries cancelled mean */
    if (pole_nrm < 1e-4f) {
        scar_unit_row_2e_f32(a_mat, pole_w, (int)dw, SCAR_UNIT_NORM_EPS_F32);
    }

    /* Route pole_w via Data-Adaptive E8 bucket centroids (theta_split = max(horizon_kappa, 0.45f)):
     * claim an empty bucket when no active bucket aligns >= theta_split, eliminating fixed-seed collapse! */
    UScarBucketDirEntry* dir = (UScarBucketDirEntry*)(void*)(base + hdr.dir_offset);
    UScarCartridgeMeta* metas = (UScarCartridgeMeta*)(void*)(base + hdr.meta_offset);

    size_t ng8 = (size_t)(dw >> 3);
    size_t dw_bytes = (size_t)dw * sizeof(float);
    float* pole_rot = (float*)malloc(dw_bytes);
    if (pole_rot == NULL) {
        goto mint_fail;
    }
    uscar_rotate_world_vec(pole_w, pole_rot, dw);

    float theta_split = (horizon_kappa > SCAR_USCAR_THETA_SPLIT_MIN_F32)
        ? horizon_kappa : SCAR_USCAR_THETA_SPLIT_MIN_F32;
    int first_pristine    = -1;
    int first_wiped_empty = -1;
    int best_active_bkt   = -1;
    float best_active_sc  = -FLT_MAX;

    for (uint32_t b = 0u; b < hdr.num_buckets; ++b) {
        if (!uscar_check_range(dir[b].centroid_e8_off, ng8, file_len)) {
            goto mint_fail;
        }
        if (dir[b].active_count == 0u) {
            if (dir[b].leaf_count == 0u) {
                if (first_pristine < 0) first_pristine = (int)b;
            } else {
                if (first_wiped_empty < 0) first_wiped_empty = (int)b;
            }
            continue;
        }
        int has_room = (dir[b].leaf_count < hdr.max_leaf_cap) || (dir[b].active_count < dir[b].leaf_count);
        if (!has_room) {
            for (uint32_t c = 0u; c < hdr.num_cartridges; ++c) {
                if (metas[c].bucket_id == b && metas[c].cartridge_hash == cartridge_hash &&
                    (metas[c].flags & USCAR_FLAG_WIPED_0X00) == 0u) {
                    has_room = 1;
                    break;
                }
            }
        }
        if (!has_room) continue;
        float sc = uscar_score_e8_centroid(pole_rot, base + dir[b].centroid_e8_off, dw);
        if (best_active_bkt < 0 || sc > best_active_sc) {
            best_active_sc = sc;
            best_active_bkt = (int)b;
        }
    }

    int first_empty = (first_pristine >= 0) ? first_pristine : first_wiped_empty;
    int best_bkt = -1;
    if (first_empty >= 0 && (best_active_bkt < 0 || best_active_sc < theta_split)) {
        best_bkt = first_empty;
    } else if (best_active_bkt >= 0) {
        best_bkt = best_active_bkt;
    }
    if (best_bkt < 0) {
        goto mint_fail;
    }

    UScarBucketDirEntry* bkt = &dir[best_bkt];
    size_t bkt_slab_off = 0u, bkt_slab_len = 0u;
    if (uscar_validate_bucket_bounds(&hdr, bkt, file_len, &bkt_slab_off, &bkt_slab_len) != 0) {
        goto mint_fail;
    }
    float* gains = (float*)(void*)(base + bkt->self_gain_off);
    uint32_t* slot_meta_ids = (uint32_t*)(void*)(gains + hdr.max_leaf_cap);

    uint32_t local_slot = 0u;
    uint32_t meta_idx = 0u;
    int reuse_active = 0;
    int alloc_new = 0;

    /* Prefer in-place update if cartridge_hash already resides active inside best_bkt */
    for (uint32_t s = 0; s < bkt->leaf_count; ++s) {
        uint32_t mid = slot_meta_ids[s];
        if (mid < hdr.num_cartridges && metas[mid].cartridge_hash == cartridge_hash &&
            (metas[mid].flags & USCAR_FLAG_WIPED_0X00) == 0u) {
            local_slot = s;
            meta_idx = mid;
            reuse_active = 1;
            break;
        }
    }
    if (!reuse_active) {
        if (bkt->leaf_count < hdr.max_leaf_cap) {
            if (hdr.num_cartridges >= max_carts) {
                goto mint_fail;
            }
            local_slot = bkt->leaf_count;
            meta_idx = hdr.num_cartridges;
            alloc_new = 1;
        } else {
            int found_wiped = 0;
            for (uint32_t s = 0; s < bkt->leaf_count; ++s) {
                uint32_t mid = slot_meta_ids[s];
                if (mid < hdr.num_cartridges && (metas[mid].flags & USCAR_FLAG_WIPED_0X00) != 0u) {
                    local_slot = s;
                    meta_idx = mid;
                    found_wiped = 1;
                    break;
                }
            }
            if (!found_wiped) {
                goto mint_fail;
            }
        }
    }

    UScarCartridgeMeta* mc = &metas[meta_idx];
    /* Validate target slot geometry before mutating anything */
    size_t pole_len = 0u, a_len = 0u, b_len = 0u, slot_len = 0u;
    if (uscar_v2_calc_slot_layout(dw, db, hdr.max_rank, &pole_len, &a_len, &b_len, &slot_len) != 0) {
        goto mint_fail;
    }
    size_t slot_off = (size_t)mc->pole_off;
    if ((mc->pole_off & 3ULL) != 0ULL ||
        !uscar_check_range(mc->pole_off, slot_len, file_len) ||
        mc->a_off != mc->pole_off + (uint64_t)pole_len ||
        mc->b_off != mc->pole_off + (uint64_t)pole_len + (uint64_t)a_len) {
        goto mint_fail;
    }
    if (reuse_active) {
        if (mc->bucket_id != (uint32_t)best_bkt ||
            mc->local_slot != (uint16_t)local_slot ||
            mc->r_eff == 0u || mc->r_eff > hdr.max_rank) {
            goto mint_fail;
        }
        if (uscar_v2_compute_slot_crc(base, mc, dw, db) != mc->slot_crc32) {
            goto mint_fail;
        }
    }

    /* Wipe any other active duplicates of cartridge_hash atomically before updating/inserting */
    if (uscar_wipe_matching_except(base, file_len, &hdr, cartridge_hash,
                                   reuse_active ? meta_idx : UINT32_MAX) < 0) {
        goto mint_fail;
    }

    /* Snapshot old O(1) regions BEFORE mutating target slot, centroid & bucket */
    uint32_t h_slot_old  = ~scar_crc32_compute(base + slot_off, slot_len, 0xFFFFFFFFu);
    uint32_t h_bslab_old = ~scar_crc32_compute(base + bkt_slab_off, bkt_slab_len, 0xFFFFFFFFu);
    UScarBucketDirEntry old_bkt = *bkt;
    UScarCartridgeMeta  old_mc  = *mc;
    size_t bkt_dir_off = (size_t)((const uint8_t*)bkt - base);
    size_t meta_el_off = (size_t)((const uint8_t*)mc - base);
    size_t cent_off    = (size_t)bkt->centroid_e8_off;
    uint32_t h_cent_old = ~scar_crc32_compute(base + cent_off, ng8, 0xFFFFFFFFu);

    if (alloc_new) {
        bkt->leaf_count += 1u;
        hdr.num_cartridges += 1u;
        slot_meta_ids[local_slot] = meta_idx;
        bkt->active_count += 1u;
    } else if (!reuse_active) {
        bkt->active_count += 1u;
    }

    mc->cartridge_hash = cartridge_hash;
    mc->doc_hash = scar_splitmix64(cartridge_hash);
    mc->bucket_id = (uint32_t)best_bkt;
    mc->local_slot = (uint16_t)local_slot;
    mc->r_eff = r_use;
    mc->flags = USCAR_FLAG_E8_POLE;
    mc->horizon_kappa = horizon_kappa;

    float* dst_pole = (float*)(void*)(base + mc->pole_off);
    float* dst_a    = (float*)(void*)(base + mc->a_off);
    float* dst_b    = (float*)(void*)(base + mc->b_off);
    memset(dst_pole, 0, pole_len);
    memset(dst_a,    0, a_len);
    memset(dst_b,    0, b_len);

    memcpy(dst_pole, pole_w, dw_bytes);
    memcpy(dst_a,    a_mat,  (size_t)r_use * dw_bytes);
    memcpy(dst_b,    b_mat,  (size_t)db * r_use * sizeof(float));

    mc->slot_crc32 = uscar_v2_compute_slot_crc(base, mc, dw, db);

    float* bkt_poles = (float*)(void*)(base + bkt->poles_block_off);
    memcpy(bkt_poles + (size_t)local_slot * dw, pole_w, dw_bytes);

    /* Refresh ONLY best_bkt's Cholesky L_b, cached dual poles P_tilde_b & memoryless Data-Adaptive centroid_e8! */
    uscar_v2_refresh_bucket_duals(base, &hdr, bkt);
    uscar_refresh_bucket_centroid_e8(base, &hdr, bkt, pole_w, pole_rot);

    scar_secure_zero_mem(pole_rot, dw_bytes);
    scar_secure_zero_mem(pole_w,   dw_bytes);
    free(pole_rot);
    free(pole_w);
    free(a_mat);
    free(b_mat);

    /* O(1) GF(2) delta CRC32 update over the 5 modified disjoint regions */
    uint32_t h_slot_new  = ~scar_crc32_compute(base + slot_off, slot_len, 0xFFFFFFFFu);
    uint32_t h_bslab_new = ~scar_crc32_compute(base + bkt_slab_off, bkt_slab_len, 0xFFFFFFFFu);
    uint32_t h_cent_new  = ~scar_crc32_compute(base + cent_off, ng8, 0xFFFFFFFFu);
    uint32_t crc_diff = 0u;
    crc_diff ^= scar_crc32_shift_zeros(h_slot_old ^ h_slot_new, file_len - (slot_off + slot_len));
    crc_diff ^= scar_crc32_shift_zeros(h_bslab_old ^ h_bslab_new, file_len - (bkt_slab_off + bkt_slab_len));
    crc_diff ^= scar_crc32_shift_zeros(h_cent_old ^ h_cent_new, file_len - (cent_off + ng8));
    crc_diff ^= scar_crc32_delta_region((const uint8_t*)&old_bkt, (const uint8_t*)bkt, sizeof(UScarBucketDirEntry), file_len - (bkt_dir_off + sizeof(UScarBucketDirEntry)));
    crc_diff ^= scar_crc32_delta_region((const uint8_t*)&old_mc,  (const uint8_t*)mc,  sizeof(UScarCartridgeMeta),  file_len - (meta_el_off + sizeof(UScarCartridgeMeta)));

    hdr.payload_crc32 ^= crc_diff;
    hdr.hdr_crc32 = scar_crc32_compute(&hdr, offsetof(UScarHeaderV2, hdr_crc32), 0u);
    memcpy(base, &hdr, sizeof(hdr));
    /* Persist minted MAP_SHARED pages to backing storage before returning success (fail-closed RRR durability). */
    if (store_mmap->fd >= 0 && msync(base, file_len, MS_SYNC) != 0) {
        return -1;
    }
    return 0;

mint_fail:
    scar_secure_zero_mem(pole_rot, dw_bytes);
    scar_secure_zero_mem(pole_w,   dw_bytes);
    free(pole_rot);
    free(pole_w);
    free(a_mat);
    free(b_mat);
    return -1;
}

int uscar_v2_get_stats(const ScarMmapView* store_mmap, UScarStatsV2* out_stats) {
    if (out_stats != NULL) memset(out_stats, 0, sizeof(*out_stats));
    if (store_mmap == NULL || store_mmap->base_ptr == NULL || out_stats == NULL ||
        store_mmap->byte_len < sizeof(UScarHeaderV2)) {
        return -1;
    }
    const uint8_t* base = (const uint8_t*)store_mmap->base_ptr;
    size_t file_len = store_mmap->byte_len;
    UScarHeaderV2 hdr;
    if (uscar_v2_verify_header_crc(base, file_len, &hdr) != 0 ||
        uscar_v2_verify_layout_disjoint(base, file_len, &hdr, 1) != 0) {
        return -1;
    }
    uint64_t cap64 = (uint64_t)hdr.num_buckets * (uint64_t)hdr.max_leaf_cap;
    if (cap64 > (uint64_t)UINT32_MAX) return -1;
    uint32_t active = 0u, wiped = 0u;
    for (uint32_t c = 0u; c < hdr.num_cartridges; ++c) {
        UScarCartridgeMeta mc;
        memcpy(&mc, base + (size_t)hdr.meta_offset + (size_t)c * sizeof(UScarCartridgeMeta), sizeof(mc));
        if ((mc.flags & USCAR_FLAG_WIPED_0X00) != 0u) ++wiped;
        else ++active;
    }
    uint64_t fp = 0ULL;
    if (uscar_v2_compute_state_fingerprint(base, file_len, &fp) != 0) return -1;
    out_stats->d_world           = (uint32_t)hdr.d_world;
    out_stats->d_bus             = (uint32_t)hdr.d_bus;
    out_stats->num_buckets       = hdr.num_buckets;
    out_stats->max_leaf_cap      = hdr.max_leaf_cap;
    out_stats->max_rank          = (uint32_t)hdr.max_rank;
    out_stats->capacity          = (uint32_t)cap64;
    out_stats->num_cartridges    = hdr.num_cartridges;
    out_stats->active_cartridges = active;
    out_stats->wiped_cartridges  = wiped;
    out_stats->free_slots        = (out_stats->capacity >= active) ? (out_stats->capacity - active) : 0u;
    out_stats->file_bytes        = (uint64_t)file_len;
    out_stats->state_fp          = fp;
    return 0;
}

int uscar_v2_compute_state_fingerprint(const uint8_t* base, size_t byte_len, uint64_t* out_fp) {
    if (out_fp != NULL) *out_fp = 0ULL;
    if (base == NULL || out_fp == NULL || byte_len < sizeof(UScarHeaderV2)) return -1;
    UScarHeaderV2 hdr;
    if (uscar_v2_verify_header_crc(base, byte_len, &hdr) != 0 ||
        uscar_v2_verify_layout_disjoint(base, byte_len, &hdr, 1) != 0) {
        return -1;
    }
    /* 64-bit domain-separated FNV1a-64 + splitmix64 over live 64B header + bucket dirs + cartridge metas.
     * Strictly changes on every GDPR 0x00 wipe (active_count decrements & meta.flags sets WIPED_0X00),
     * every RRR mint, or cartridge store swap. Guaranteed non-zero when attached (0ULL == detached). */
    uint64_t h = scar_hash_bytes_fnv1a64((const uint8_t*)"USCARV2_STATE_FP1", 17u);
    h ^= scar_hash_bytes_fnv1a64(base, sizeof(UScarHeaderV2));
    h  = scar_core_splitmix64(h ^ (uint64_t)byte_len);
    if (hdr.num_buckets > 0u) {
        size_t bkt_bytes = (size_t)hdr.num_buckets * sizeof(UScarBucketDirEntry);
        h ^= scar_hash_bytes_fnv1a64(base + (size_t)hdr.dir_offset, bkt_bytes);
        h  = scar_core_splitmix64(h);
    }
    if (hdr.num_cartridges > 0u) {
        size_t meta_bytes = (size_t)hdr.num_cartridges * sizeof(UScarCartridgeMeta);
        h ^= scar_hash_bytes_fnv1a64(base + (size_t)hdr.meta_offset, meta_bytes);
        h  = scar_core_splitmix64(h);
    }
    *out_fp = (h != 0ULL) ? h : 1ULL;
    return 0;
}

int uscar_v2_wipe_gdpr_0x00(ScarMmapView* store_mmap, uint64_t cartridge_hash) {
    if (store_mmap == NULL || store_mmap->base_ptr == NULL || !store_mmap->writable ||
        ((uintptr_t)store_mmap->base_ptr & 7u) != 0u ||
        store_mmap->byte_len < 64u || cartridge_hash == 0ULL) {
        return -1;
    }
    uint8_t* base = (uint8_t*)store_mmap->base_ptr;
    size_t file_len = store_mmap->byte_len;
    UScarHeaderV2 hdr;
    if (uscar_v2_verify_header_crc(base, file_len, &hdr) != 0 ||
        uscar_v2_verify_layout_disjoint(base, file_len, &hdr, 1) != 0) {
        return -1;
    }

    int n_wiped = uscar_wipe_matching_except(base, file_len, &hdr, cartridge_hash, UINT32_MAX);
    if (n_wiped <= 0) return -1;
    /* Persist wiped 0x00 MAP_SHARED pages to backing storage before returning success (fail-closed GDPR durability). */
    if (store_mmap->fd >= 0 && msync(base, file_len, MS_SYNC) != 0) {
        return -1;
    }
    return 0;
}

void uscar_v2_query_o1_cpu(
    const ScarMmapView* store_mmap,
    const float* h_world,           /* [N, d_world] */
    int N,
    float* out_bus_delta,           /* [N, d_bus] */
    float* out_max_resonance        /* [N] */
) {
    if (N <= 0 || h_world == NULL || out_bus_delta == NULL) {
        return;
    }
    if (out_max_resonance != NULL) {
        for (int n = 0; n < N; ++n) out_max_resonance[n] = 0.0f;
    }
    if (store_mmap == NULL || store_mmap->base_ptr == NULL || store_mmap->byte_len < 64u) {
        return;
    }

    const uint8_t* base = (const uint8_t*)store_mmap->base_ptr;
    UScarHeaderV2 hdr;
    if (uscar_v2_verify_header_crc(base, store_mmap->byte_len, &hdr) != 0) {
        return;
    }

    uint32_t dw = (uint32_t)hdr.d_world;
    uint32_t db = (uint32_t)hdr.d_bus;
    memset(out_bus_delta, 0, (size_t)N * db * sizeof(float));
    if (uscar_v2_verify_layout_disjoint(base, store_mmap->byte_len, &hdr, 1) != 0) {
        return;
    }
    if (hdr.num_cartridges == 0u) {
        return;
    }

    uint8_t* aligned_base = NULL;
    if (((uintptr_t)base & 7u) != 0u) {
        void* bounce_raw = scar_aligned_alloc64(store_mmap->byte_len);
        if (bounce_raw == NULL) {
            return;
        }
        aligned_base = (uint8_t*)bounce_raw;
        memcpy(aligned_base, base, store_mmap->byte_len);
        base = aligned_base;
    }

    const UScarBucketDirEntry* dir = (const UScarBucketDirEntry*)(const void*)(base + hdr.dir_offset);
    const UScarCartridgeMeta* metas = (const UScarCartridgeMeta*)(const void*)(base + hdr.meta_offset);
    uint32_t top_m = hdr.top_m_buckets;
    if (top_m == 0u) top_m = 1u;
    if (top_m > SCAR_USCAR_TOP_M_MAX) top_m = SCAR_USCAR_TOP_M_MAX;
    if (top_m > hdr.num_buckets) top_m = hdr.num_buckets;

    float hw_u_stack[SCAR_USCAR_SROT_CAP];
    float hw_r_stack[SCAR_USCAR_SROT_CAP];
    float* hw_u = (dw <= SCAR_USCAR_SROT_CAP) ? hw_u_stack : (float*)malloc(dw * sizeof(float));
    float* hw_r = (dw <= SCAR_USCAR_SROT_CAP) ? hw_r_stack : (float*)malloc(dw * sizeof(float));
    if (hw_u == NULL || hw_r == NULL) {
        if (hw_u && hw_u != hw_u_stack) free(hw_u);
        if (hw_r && hw_r != hw_r_stack) free(hw_r);
        free(aligned_base);
        return;
    }

    for (int n = 0; n < N; ++n) {
        float nrm = scar_unit_row_2e_f32(h_world + (size_t)n * dw, hw_u, (int)dw, SCAR_UNIT_NORM_EPS_F32);
        if (nrm <= 0.0f) {
            continue;
        }
        uscar_rotate_world_vec(hw_u, hw_r, dw);

        /* Level 1: Gosset E8 active-bucket centroid routing -> top_m (<= SCAR_USCAR_TOP_M_MAX) + Tsallis-1.5 multi-probe */
        uint32_t top_b[SCAR_USCAR_TOP_M_MAX];
        float    top_s[SCAR_USCAR_TOP_M_MAX];
        uint32_t top_k = 0u;
        for (uint32_t i = 0u; i < SCAR_USCAR_TOP_M_MAX; ++i) {
            top_b[i] = 0xFFFFFFFFu;
            top_s[i] = -FLT_MAX;
        }
        for (uint32_t b = 0u; b < hdr.num_buckets; ++b) {
            if (dir[b].active_count == 0u || dir[b].leaf_count == 0u) continue;
            if (!uscar_check_range(dir[b].centroid_e8_off, (size_t)(dw >> 3), store_mmap->byte_len)) {
                continue;
            }
            float sc = uscar_score_e8_centroid(hw_r, base + dir[b].centroid_e8_off, dw);
            scar_core_uscar_bkt_topk_insert(top_b, top_s, &top_k, top_m, b, sc);
        }
        uint32_t probe_mask = scar_core_uscar_bkt_tsallis_mask_u32(top_s, top_k);

        float max_res = 0.0f;
        float* out_row = out_bus_delta + (size_t)n * db;

        /* Level 2: Evaluate leaf poles & CACHED dual poles ONLY inside Tsallis-1.5 selected buckets */
        for (uint32_t m_idx = 0u; m_idx < top_k; ++m_idx) {
            if ((probe_mask & (1u << m_idx)) == 0u) continue;
            uint32_t b_id = top_b[m_idx];
            if (b_id >= hdr.num_buckets) continue;
            const UScarBucketDirEntry* bkt = &dir[b_id];
            if (bkt->active_count == 0u || bkt->leaf_count == 0u ||
                uscar_validate_bucket_bounds(&hdr, bkt, store_mmap->byte_len, NULL, NULL) != 0) {
                continue;
            }

            const float* poles = (const float*)(const void*)(base + bkt->poles_block_off);
            const float* duals = (const float*)(const void*)(base + bkt->dual_poles_off);
            const float* gains = (const float*)(const void*)(base + bkt->self_gain_off);
            const uint32_t* slot_meta_ids = (const uint32_t*)(const void*)(gains + hdr.max_leaf_cap);

            for (uint32_t s = 0; s < bkt->leaf_count; ++s) {
                float sg = gains[s];
                if (!scar_isfinite_f32(sg) || sg <= 0.0f) continue;
                uint32_t mid = slot_meta_ids[s];
                if (mid >= hdr.num_cartridges) continue;
                const UScarCartridgeMeta* mc = &metas[mid];
                if ((mc->flags & USCAR_FLAG_WIPED_0X00) != 0u || mc->r_eff == 0u ||
                    mc->r_eff > hdr.max_rank || !scar_isfinite_f32(mc->horizon_kappa) ||
                    mc->bucket_id != (uint32_t)b_id || mc->local_slot != (uint16_t)s) {
                    continue;
                }
                if (uscar_v2_validate_cartridge_slot(base, store_mmap->byte_len, &hdr, mc, 1, NULL, NULL) != 0) {
                    continue;
                }

                uint16_t r_use = mc->r_eff;
                const float* p_slot = poles + (size_t)s * dw;
                const float* d_slot = duals + (size_t)s * dw;
                const float* a_mat  = (const float*)(const void*)(base + mc->a_off);
                const float* b_mat  = (const float*)(const void*)(base + mc->b_off);
                int slot_finite = 1;
                for (uint32_t d = 0u; d < dw; ++d) {
                    if (!scar_isfinite_f32(p_slot[d]) || !scar_isfinite_f32(d_slot[d])) {
                        slot_finite = 0;
                        break;
                    }
                }
                if (slot_finite) {
                    for (size_t k = 0u; k < (size_t)r_use * (size_t)dw; ++k) {
                        if (!scar_isfinite_f32(a_mat[k])) { slot_finite = 0; break; }
                    }
                }
                if (slot_finite) {
                    for (size_t k = 0u; k < (size_t)db * (size_t)r_use; ++k) {
                        if (!scar_isfinite_f32(b_mat[k])) { slot_finite = 0; break; }
                    }
                }
                if (!slot_finite) {
                    continue;
                }

                float raw_cos = uscar_safe_cos_f64(hw_u, p_slot, dw);
                float cap_res = scar_c1_cap_resonance(raw_cos, mc->horizon_kappa);
                if (cap_res > max_res) {
                    max_res = cap_res;
                }
                if (cap_res <= 0.0f) {
                    continue; /* Exact 0.0 out-of-cone leak & 0 A/B FLOPs! */
                }

                double dual_coord64 = uscar_dot_f64_sanitized(hw_u, d_slot, dw) / (double)sg;
                float clamped_dual = scar_core_biorth_clamp_dual_f32(scar_isfinite_f64(dual_coord64) ? (float)dual_coord64 : 0.0f);
                float gate = cap_res * clamped_dual;
                if (!scar_isfinite_f32(gate) || gate <= 0.0f) {
                    continue;
                }

                /* Project A [r_eff, dw] @ hw_u and accumulate gate * (B [db, r_eff] @ z) */
                float z_proj[256];
                float* zp = (r_use <= 256u) ? z_proj : (float*)malloc((size_t)r_use * sizeof(float));
                if (zp == NULL) continue;

                for (uint16_t r = 0; r < r_use; ++r) {
                    double pr64 = (double)gate * uscar_dot_f64_sanitized(a_mat + (size_t)r * dw, hw_u, dw);
                    zp[r] = scar_clamp_f64_to_f32(pr64);
                }
                for (uint32_t c = 0; c < db; ++c) {
                    double acc_c = (double)out_row[c];
                    for (uint16_t r = 0u; r < r_use; ++r) {
                        acc_c += (double)scar_sanitize_f32(b_mat[(size_t)c * r_use + r]) * (double)zp[r];
                    }
                    out_row[c] = scar_isfinite_f64(acc_c) ? scar_clamp_f64_to_f32(acc_c) : 0.0f;
                }
                if (zp != z_proj) free(zp);
            }
        }
        if (out_max_resonance != NULL) {
            out_max_resonance[n] = max_res;
        }
    }

    if (hw_u != hw_u_stack) free(hw_u);
    if (hw_r != hw_r_stack) free(hw_r);
    free(aligned_base);
}
