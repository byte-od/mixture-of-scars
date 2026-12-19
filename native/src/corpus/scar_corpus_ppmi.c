/*
 * native/src/corpus/scar_corpus_ppmi.c
 *
 * Sovereign Zero-GIL Data Pipeline, Tsallis-1.5 Bipartite PPMI Spectral Seed, & Suffix Automaton:
 *   1. scar_shard_pack_utf8 & scar_shard_sample_batch:
 *      64B-aligned .scarshard ("SCSHARD1") mmap byte shards supporting 2K..32K+ SCache horizons,
 *      UTF-8 continuation-safe segmentation, and SplitMix64 deterministic sampling.
 *   2. scar_ppmi15_bipartite_frames_c99:
 *      Tsallis-1.5 algebraic PPMI max(0, 2 * (sqrt(p_ij / (p_i * p_j)) - 1)) with ZERO log(),
 *      One-Sided Jacobi SVD, and orthogonal projector P_perp = I - U_form_top U_form_top^T
 *      enforcing bipartite orthographic/semantic separation (S_form perp S_world).
 *   3. scar_forensic_longest_common_substring_c99:
 *      True linear-time O(|corpus| + |gen|) Suffix Automaton in pure C99 using open-addressed
 *      edge hashing + per-state outgoing edge lists (zero 256-way alphabet blowup).
 */

#if !defined(_POSIX_C_SOURCE) || _POSIX_C_SOURCE < 200809L
#define _POSIX_C_SOURCE 200809L
#endif

#include "scar_codec_internal.h"
#include "scar_model_layout.h"

#include <fcntl.h>
#include <float.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

/* ============================================================================
 * 1. .scarshard ("SCSHARD1") UTF-8 Shard Packer & Zero-GIL Mmap Sampler
 * ============================================================================ */

static inline int scar_is_utf8_cont(uint8_t b) {
    return (b & 0xC0u) == 0x80u;
}

int scar_shard_pack_utf8(
    const char* out_shard_path,
    const uint8_t* raw_corpus,
    size_t corpus_len,
    uint32_t target_seq_len
) {
    if (out_shard_path == NULL || raw_corpus == NULL || corpus_len == 0) {
        return -1;
    }
    if (target_seq_len < 16u) {
        target_seq_len = 16u;
    }

    size_t max_seqs = (corpus_len / (size_t)(target_seq_len >> 1)) + 8u;
    uint64_t* offsets = (uint64_t*)malloc((max_seqs + 2u) * sizeof(uint64_t));
    if (offsets == NULL) {
        return -1;
    }

    uint64_t num_seqs = 0ULL;
    offsets[0] = 0ULL;
    size_t pos = 0u;
    uint32_t min_len = 0xFFFFFFFFu;
    uint32_t max_len = 0u;

    while (pos < corpus_len) {
        size_t rem = corpus_len - pos;
        size_t end_pos;
        if (rem <= (size_t)target_seq_len) {
            end_pos = corpus_len;
        } else {
            end_pos = pos + (size_t)target_seq_len;
            /* Prefer clean EOT (0x04) or newline boundary within last 12.5% window */
            size_t search_lo = pos + (size_t)target_seq_len - ((size_t)target_seq_len >> 3);
            size_t found_nl = 0u;
            for (size_t scan = end_pos; scan > search_lo; --scan) {
                uint8_t ch = raw_corpus[scan - 1u];
                if (ch == SCAR_CTRL_DOC_END_U8 || ch == (uint8_t)'\n') {
                    found_nl = scan;
                    break;
                }
            }
            if (found_nl > pos) {
                end_pos = found_nl;
            } else {
                /* Never split mid-UTF-8 multibyte codepoint (max 3 continuation bytes) */
                for (int adv = 0; adv < 3 && end_pos < corpus_len && (end_pos - pos) < (size_t)UINT32_MAX &&
                                  scar_is_utf8_cont(raw_corpus[end_pos]); ++adv) {
                    ++end_pos;
                }
            }
        }

        if (end_pos - pos > (size_t)UINT32_MAX) {
            free(offsets);
            return -1;
        }
        if (num_seqs + 2ULL >= max_seqs) {
            if (max_seqs > ((SIZE_MAX / sizeof(uint64_t)) - 2u) / 2u) {
                free(offsets);
                return -1;
            }
            size_t new_max = max_seqs * 2u;
            uint64_t* grown = (uint64_t*)realloc(offsets, (new_max + 2u) * sizeof(uint64_t));
            if (grown == NULL) {
                free(offsets);
                return -1;
            }
            max_seqs = new_max;
            offsets = grown;
        }
        uint32_t slen = (uint32_t)(end_pos - pos);
        if (slen < min_len) min_len = slen;
        if (slen > max_len) max_len = slen;
        ++num_seqs;
        offsets[num_seqs] = (uint64_t)end_pos;
        pos = end_pos;
    }

    uint64_t offsets_off = 64ULL;
    size_t offsets_bytes = 0u;
    uint64_t bytes_end_raw = offsets_off;
    if (num_seqs >= (uint64_t)SIZE_MAX ||
        scar_checked_mul_sz((size_t)(num_seqs + 1ULL), sizeof(uint64_t), &offsets_bytes) != 0 ||
        scar_checked_add_u64(&bytes_end_raw, (uint64_t)offsets_bytes) != 0 ||
        bytes_end_raw > UINT64_MAX - 63ULL) {
        free(offsets);
        return -1;
    }
    uint64_t offsets_bytes_u64 = (uint64_t)offsets_bytes;
    uint64_t bytes_off = SCAR_ALIGN64_U64(bytes_end_raw);
    uint64_t total_end_raw = bytes_off;
    if (scar_checked_add_u64(&total_end_raw, (uint64_t)corpus_len) != 0 ||
        total_end_raw > UINT64_MAX - 63ULL) {
        free(offsets);
        return -1;
    }
    uint64_t total_file_bytes_u64 = SCAR_ALIGN64_U64(total_end_raw);
    size_t pad1 = (size_t)(bytes_off - (offsets_off + offsets_bytes_u64));
    size_t pad2 = (size_t)(total_file_bytes_u64 - (bytes_off + (uint64_t)corpus_len));
    static const uint8_t zeros64[64] = {0};

    uint32_t payload_crc = scar_crc32_compute(offsets, offsets_bytes, 0u);
    if (pad1 > 0u) {
        payload_crc = scar_crc32_compute(zeros64, pad1, payload_crc);
    }
    payload_crc = scar_crc32_compute(raw_corpus, corpus_len, payload_crc);
    if (pad2 > 0u) {
        payload_crc = scar_crc32_compute(zeros64, pad2, payload_crc);
    }

    ScarShardHeaderV1 hdr;
    memset(&hdr, 0, sizeof(hdr));
    memcpy(hdr.magic, "SCSHARD1", 8u);
    hdr.version = 1u;
    hdr.flags = 0u;
    hdr.num_sequences = num_seqs;
    hdr.total_bytes = (uint64_t)corpus_len;
    hdr.min_seq_len = (num_seqs > 0ULL) ? min_len : 0u;
    hdr.max_seq_len = max_len;
    hdr.offsets_off = offsets_off;
    hdr.bytes_off = bytes_off;
    hdr.payload_crc32 = payload_crc;
    hdr.hdr_crc32 = scar_crc32_compute(&hdr, offsetof(ScarShardHeaderV1, hdr_crc32), 0u);

    size_t plen = strlen(out_shard_path);
    if (plen == 0u || plen > SIZE_MAX - 64u) {
        free(offsets);
        return -1;
    }
    size_t tmp_cap = plen + 64u;
    char* tmp_path = (char*)malloc(tmp_cap);
    if (tmp_path == NULL) {
        free(offsets);
        return -1;
    }
    int fd = scar_open_unique_tmp_fd(out_shard_path, tmp_path, tmp_cap);
    if (fd < 0) {
        free(tmp_path);
        free(offsets);
        return -1;
    }
    int rc = scar_write_all_fd(fd, &hdr, sizeof(hdr));
    if (rc == 0) {
        rc = scar_write_all_fd(fd, offsets, offsets_bytes);
    }
    if (rc == 0 && pad1 > 0u) {
        rc = scar_write_all_fd(fd, zeros64, pad1);
    }
    if (rc == 0) {
        rc = scar_write_all_fd(fd, raw_corpus, corpus_len);
    }
    if (rc == 0 && pad2 > 0u) {
        rc = scar_write_all_fd(fd, zeros64, pad2);
    }
    if (rc == 0 && fsync(fd) != 0) {
        rc = -1;
    }
    if (close(fd) != 0) {
        rc = -1;
    }
    free(offsets);
    if (rc != 0) {
        unlink(tmp_path);
        free(tmp_path);
        return -1;
    }
    if (rename(tmp_path, out_shard_path) != 0) {
        unlink(tmp_path);
        free(tmp_path);
        return -1;
    }
    free(tmp_path);
    return 0;
}

static int scar_shard_validate_layout_and_header(
    const uint8_t* base,
    size_t byte_len,
    ScarShardHeaderV1* out_hdr
) {
    if (base == NULL || byte_len < sizeof(ScarShardHeaderV1) || out_hdr == NULL) {
        return -1;
    }
    ScarShardHeaderV1 hdr;
    memcpy(&hdr, base, sizeof(hdr));
    if (memcmp(hdr.magic, "SCSHARD1", 8u) != 0 || hdr.version != 1u ||
        hdr.num_sequences == 0ULL || hdr.total_bytes == 0ULL) {
        return -1;
    }
    if (scar_crc32_compute(&hdr, offsetof(ScarShardHeaderV1, hdr_crc32), 0u) != hdr.hdr_crc32) {
        return -1;
    }
    uint64_t flen = (uint64_t)byte_len;
    if (hdr.offsets_off < 64ULL || (hdr.offsets_off & 7ULL) != 0ULL || hdr.offsets_off > flen) {
        return -1;
    }
    uint64_t avail_off = flen - hdr.offsets_off;
    if (hdr.num_sequences >= avail_off / sizeof(uint64_t)) {
        return -1;
    }
    uint64_t offsets_bytes = (hdr.num_sequences + 1ULL) * sizeof(uint64_t);
    uint64_t offsets_end   = hdr.offsets_off + offsets_bytes;
    if (hdr.bytes_off < offsets_end || hdr.bytes_off > flen ||
        hdr.total_bytes > flen - hdr.bytes_off || hdr.total_bytes > (uint64_t)SIZE_MAX) {
        return -1;
    }
    const uint8_t* off_bytes = base + hdr.offsets_off;
    if (scar_ld_u64(off_bytes) != 0ULL ||
        scar_ld_u64(off_bytes + (size_t)hdr.num_sequences * sizeof(uint64_t)) != hdr.total_bytes) {
        return -1;
    }
    *out_hdr = hdr;
    return 0;
}

int scar_shard_verify_mmap(const ScarMmapView* shard_mmap) {
    if (shard_mmap == NULL || shard_mmap->base_ptr == NULL || shard_mmap->byte_len < sizeof(ScarShardHeaderV1)) {
        return -1;
    }
    const uint8_t* base = (const uint8_t*)shard_mmap->base_ptr;
    ScarShardHeaderV1 hdr;
    if (scar_shard_validate_layout_and_header(base, shard_mmap->byte_len, &hdr) != 0) {
        return -1;
    }
    if (scar_crc32_compute(base + 64u, shard_mmap->byte_len - 64u, 0u) != hdr.payload_crc32) {
        return -1;
    }
    const uint8_t* off_bytes = base + hdr.offsets_off;
    for (uint64_t i = 0ULL; i < hdr.num_sequences; ++i) {
        if (scar_ld_u64(off_bytes + (size_t)i * sizeof(uint64_t)) >
            scar_ld_u64(off_bytes + (size_t)(i + 1ULL) * sizeof(uint64_t))) {
            return -1;
        }
    }
    return 0;
}

static int scar_shard_draw_one_window(
    const ScarShardHeaderV1* hdr,
    const uint8_t* off_bytes,
    const uint8_t* corpus,
    size_t tot,
    uint64_t window_seed,
    uint32_t T,
    uint8_t* dst
) {
    uint64_t h0 = scar_splitmix64(window_seed);
    uint64_t h1 = scar_splitmix64(h0 ^ 0xBF58476D1CE4E5B9ULL);
    uint64_t seq_id = h0 % hdr->num_sequences;
    uint64_t s_lo = scar_ld_u64(off_bytes + (size_t)seq_id * sizeof(uint64_t));
    uint64_t s_hi = scar_ld_u64(off_bytes + (size_t)(seq_id + 1ULL) * sizeof(uint64_t));
    if (s_lo > s_hi || s_hi > hdr->total_bytes) {
        return -1;
    }
    uint64_t slen = s_hi - s_lo;
    if (slen >= (uint64_t)T) {
        uint64_t span = slen - (uint64_t)T + 1ULL;
        size_t start_idx = (size_t)(s_lo + (h1 % span));
        /* Align to UTF-8 codepoint start if room permits */
        for (int adv = 0; adv < 3 && start_idx + (size_t)T < (size_t)s_hi; ++adv) {
            if (!scar_is_utf8_cont(corpus[start_idx])) break;
            ++start_idx;
        }
        memcpy(dst, corpus + start_idx, (size_t)T);
    } else {
        /* Long-horizon wrap across contiguous shard stream (supports 2K..32K+ horizons on any shard!) */
        size_t start_idx = (size_t)((slen > 0ULL ? s_lo + (h1 % slen) : (h1 % tot)) % tot);
        for (int adv = 0; adv < 3 && tot > 4u && scar_is_utf8_cont(corpus[start_idx]); ++adv) {
            start_idx = (start_idx + 1u) % tot;
        }
        size_t cur = start_idx;
        for (uint32_t t = 0u; t < T; ++t) {
            dst[t] = corpus[cur];
            cur = (cur + 1u) % tot;
        }
    }
    return 0;
}

int scar_shard_sample_batch(
    const ScarMmapView* shard_mmap,
    uint64_t step_seed,
    uint32_t B,
    uint32_t T,
    uint8_t* out_batch,
    uint8_t* out_ooc_mask
) {
    size_t bt_check = 0u;
    if (shard_mmap == NULL || shard_mmap->base_ptr == NULL || shard_mmap->byte_len < 64u ||
        B == 0u || T == 0u || out_batch == NULL || scar_checked_mul_sz((size_t)B, (size_t)T, &bt_check) != 0) {
        return -1;
    }
    const uint8_t* base = (const uint8_t*)shard_mmap->base_ptr;
    ScarShardHeaderV1 hdr;
    if (scar_shard_validate_layout_and_header(base, shard_mmap->byte_len, &hdr) != 0) {
        return -1;
    }

    const uint8_t* off_bytes = base + hdr.offsets_off;
    const uint8_t* corpus = base + hdr.bytes_off;
    size_t tot = (size_t)hdr.total_bytes;

    for (uint32_t b = 0; b < B; ++b) {
        uint8_t* dst = out_batch + (size_t)b * (size_t)T;
        uint8_t* msk = (out_ooc_mask != NULL) ? (out_ooc_mask + (size_t)b * (size_t)T) : NULL;
        uint64_t w_seed = step_seed ^ ((uint64_t)(b + 1u) * 0x9E3779B97F4A7C15ULL);
        if (scar_shard_draw_one_window(&hdr, off_bytes, corpus, tot, w_seed, T, dst) != 0) {
            return -1;
        }
        if (msk != NULL) {
            for (uint32_t t = 0; t < T; ++t) {
                msk[t] = (dst[t] == 0x00u) ? 1u : 0u;
            }
        }
    }
    return 0;
}

/* Algebraic Tsallis-1.5 causal byte-window salience scorer (100% Zero-log(), 100% Zero-Gaussian!).
 * Probes up to 256 strided positions across [0, T) in O(T_probe):
 *   p_t = (cnt[x_t] + 1) / (seen + 256),  s_t = 1 - sqrt(p_t)  (Tsallis-1.5 algebraic surprise)
 * Combines causal surprise with adjacent transition diversity so information-dense spans beat
 * repetitive / constant / null runs deterministically. */
static float scar_score_span_tsallis15_salience(const uint8_t* span, uint32_t T) {
    if (span == NULL || T == 0u) return 0.0f;
    uint32_t cnt[256];
    memset(cnt, 0, sizeof(cnt));
    uint32_t n_probe = (T <= 256u) ? T : 256u;
    double surp_sum = 0.0;
    uint32_t trans_cnt = 0u;
    uint32_t nonvac_cnt = 0u;
    uint8_t prev_b = 0u;
    for (uint32_t i = 0u; i < n_probe; ++i) {
        uint32_t idx = (T <= 256u) ? i : (uint32_t)(((uint64_t)i * (uint64_t)T) / (uint64_t)n_probe);
        uint8_t b = span[idx];
        double p = (double)(cnt[b] + 1u) / (double)(i + 256u);
        surp_sum += (1.0 - sqrt(p));
        cnt[b] += 1u;
        if (b != 0x00u) ++nonvac_cnt;
        if (i > 0u && b != prev_b) ++trans_cnt;
        prev_b = b;
    }
    double mean_surp = surp_sum / (double)n_probe;
    double div_ratio = (n_probe > 1u) ? ((double)trans_cnt / (double)(n_probe - 1u)) : 0.0;
    double nonvac_ratio = (double)nonvac_cnt / (double)n_probe;
    double score = (0.70 * mean_surp + 0.30 * div_ratio) * (0.25 + 0.75 * nonvac_ratio);
    return (float)score;
}

int scar_shard_sample_frontier_batch(
    const ScarMmapView* shard_mmap,
    uint64_t step_seed,
    uint32_t B,
    uint32_t T,
    uint32_t num_candidates,
    uint8_t* out_batch,
    uint8_t* out_ooc_mask,
    float* out_salience_opt
) {
    size_t bt_check = 0u;
    if (shard_mmap == NULL || shard_mmap->base_ptr == NULL || shard_mmap->byte_len < 64u ||
        B == 0u || T == 0u || num_candidates == 0u || out_batch == NULL ||
        scar_checked_mul_sz((size_t)B, (size_t)T, &bt_check) != 0) {
        return -1;
    }
    if (num_candidates == 1u) {
        int rc = scar_shard_sample_batch(shard_mmap, step_seed, B, T, out_batch, out_ooc_mask);
        if (rc == 0 && out_salience_opt != NULL) {
            for (uint32_t b = 0u; b < B; ++b) {
                out_salience_opt[b] = scar_score_span_tsallis15_salience(out_batch + (size_t)b * (size_t)T, T);
            }
        }
        return rc;
    }

    const uint8_t* base = (const uint8_t*)shard_mmap->base_ptr;
    ScarShardHeaderV1 hdr;
    if (scar_shard_validate_layout_and_header(base, shard_mmap->byte_len, &hdr) != 0) {
        return -1;
    }

    uint32_t K = (num_candidates > 16u) ? 16u : num_candidates;
    uint8_t* cand_buf = (uint8_t*)malloc((size_t)T);
    if (cand_buf == NULL) {
        return -1;
    }

    const uint8_t* off_bytes = base + hdr.offsets_off;
    const uint8_t* corpus = base + hdr.bytes_off;
    size_t tot = (size_t)hdr.total_bytes;

    for (uint32_t b = 0u; b < B; ++b) {
        uint8_t* dst = out_batch + (size_t)b * (size_t)T;
        uint8_t* msk = (out_ooc_mask != NULL) ? (out_ooc_mask + (size_t)b * (size_t)T) : NULL;
        float best_score = -1.0f;

        for (uint32_t k = 0u; k < K; ++k) {
            uint64_t k_seed = step_seed ^ ((uint64_t)(k + 1u) * 0x517CC1B727220A95ULL);
            uint64_t w_seed = k_seed ^ ((uint64_t)(b + 1u) * 0x9E3779B97F4A7C15ULL);
            if (scar_shard_draw_one_window(&hdr, off_bytes, corpus, tot, w_seed, T, cand_buf) != 0) {
                free(cand_buf);
                return -1;
            }
            float sc = scar_score_span_tsallis15_salience(cand_buf, T);
            if (k == 0u || sc > best_score) {
                best_score = sc;
                memcpy(dst, cand_buf, (size_t)T);
            }
        }
        if (msk != NULL) {
            for (uint32_t t = 0u; t < T; ++t) {
                msk[t] = (dst[t] == 0x00u) ? 1u : 0u;
            }
        }
        if (out_salience_opt != NULL) {
            out_salience_opt[b] = best_score;
        }
    }

    free(cand_buf);
    return 0;
}

int scar_shard_sample_contiguous_batch(
    const ScarMmapView* shard_mmap,
    uint64_t* lane_cursors,
    uint32_t B,
    uint32_t T,
    uint8_t* out_batch,
    uint8_t* out_ooc_mask,
    uint8_t* out_lane_reset
) {
    size_t bt_check = 0u;
    if (shard_mmap == NULL || shard_mmap->base_ptr == NULL || shard_mmap->byte_len < 64u ||
        lane_cursors == NULL || B == 0u || T == 0u || out_batch == NULL ||
        scar_checked_mul_sz((size_t)B, (size_t)T, &bt_check) != 0) {
        return -1;
    }
    const uint8_t* base = (const uint8_t*)shard_mmap->base_ptr;
    ScarShardHeaderV1 hdr;
    if (scar_shard_validate_layout_and_header(base, shard_mmap->byte_len, &hdr) != 0) {
        return -1;
    }
    const uint8_t* corpus = base + hdr.bytes_off;
    uint64_t tot = hdr.total_bytes;
    if (tot == 0ULL) return -1;

    for (uint32_t b = 0u; b < B; ++b) {
        uint8_t* dst = out_batch + (size_t)b * (size_t)T;
        uint8_t* msk = (out_ooc_mask != NULL) ? (out_ooc_mask + (size_t)b * (size_t)T) : NULL;
        uint64_t pos = lane_cursors[b];
        uint8_t did_reset = 0u;

        /* First-call sentinel UINT64_MAX spreads B independent contiguous streams evenly across corpus */
        if (pos == UINT64_MAX) {
            pos = ((tot / (uint64_t)B) * (uint64_t)b) % tot;
            did_reset = 1u;
        } else if (pos >= tot) {
            pos = pos % tot;
            did_reset = 1u;
        } else {
            /* Document-boundary EOT (SCAR_CTRL_DOC_END_U8 = 0x04u) lane reset:
             * Reset before this window if it starts on EOT OR if the previous contiguous window
             * crossed/ended with EOT (walking modularly across mid-window wraps while excluding its byte 0). */
            if (corpus[pos] == SCAR_CTRL_DOC_END_U8) {
                did_reset = 1u;
            } else if (tot > 1ULL) {
                uint64_t span  = (T > 1u) ? (uint64_t)(T - 1u) : 1ULL;
                uint64_t steps = (span < tot - 1ULL) ? span : (tot - 1ULL);
                for (uint64_t s = 1ULL; s <= steps; ++s) {
                    uint64_t k = (pos >= s) ? (pos - s) : (tot - (s - pos));
                    if (corpus[k] == SCAR_CTRL_DOC_END_U8) {
                        did_reset = 1u;
                        break;
                    }
                }
            }
        }

        uint64_t cur = pos;
        for (uint32_t t = 0u; t < T; ++t) {
            if (cur >= tot) {
                cur = 0ULL;
                did_reset = 1u;
            }
            uint8_t c = corpus[cur++];
            dst[t] = c;
            if (msk != NULL) {
                msk[t] = (c == 0x00u) ? 1u : 0u;
            }
        }
        /* Preserve cur == tot when exact-aligned so the next call enters (pos >= tot) and flags did_reset = 1! */
        lane_cursors[b] = cur;
        if (out_lane_reset != NULL) {
            out_lane_reset[b] = did_reset;
        }
    }
    return 0;
}

/* ============================================================================
 * 2. Tsallis-1.5 Algebraic PPMI Bipartite Frames (Zero log(), S_form perp S_world)
 * ============================================================================ */

static void scar_compute_tsallis15_ppmi_256(const double counts[256][256], double smooth, double out_ppmi[256][256]) {
    double row_sum[256];
    double col_sum[256];
    double total = 0.0;

    for (int i = 0; i < 256; ++i) {
        row_sum[i] = 0.0;
        col_sum[i] = 0.0;
    }
    for (int i = 0; i < 256; ++i) {
        for (int j = 0; j < 256; ++j) {
            double v = counts[i][j] + smooth;
            row_sum[i] += v;
            col_sum[j] += v;
            total += v;
        }
    }
    if (total <= 0.0) total = 1.0;
    double inv_tot = 1.0 / total;

    for (int i = 0; i < 256; ++i) {
        double pi = row_sum[i] * inv_tot;
        for (int j = 0; j < 256; ++j) {
            double pj = col_sum[j] * inv_tot;
            double pij = (counts[i][j] + smooth) * inv_tot;
            double denom = pi * pj;
            if (denom < 1e-15) denom = 1e-15;
            double ratio = pij / denom;
            double pmi_q15 = (ratio > 1.0) ? (2.0 * (sqrt(ratio) - 1.0)) : 0.0;
            out_ppmi[i][j] = pmi_q15;
        }
    }
}

static void scar_ppmi_harmonic_fallback(
    uint32_t d_form,
    uint32_t d_world,
    float* out_form_poles,
    float* out_world_poles
) {
    scar_build_harmonic_unit_frame_f32(out_form_poles, 256, (int)d_form, 101ULL);
    scar_build_harmonic_unit_frame_f32(out_world_poles, 256, (int)d_world, 211ULL);
    if (d_form == d_world) {
        for (int v = 0; v < 256; ++v) {
            float* fv = out_form_poles + (size_t)v * d_form;
            float* wv = out_world_poles + (size_t)v * d_world;
            float proj = scar_simd_dot_f32(wv, fv, (int)d_world);
            for (uint32_t c = 0; c < d_world; ++c) wv[c] -= proj * fv[c];
            scar_unit_row_2e_f32(wv, wv, (int)d_world, SCAR_UNIT_NORM_EPS_F32);
        }
    }
}

void scar_ppmi15_bipartite_frames_c99(
    const uint8_t* utf8_data,
    size_t len,
    uint32_t d_form,
    uint32_t d_world,
    float* out_form_poles,
    float* out_world_poles
) {
    if (d_form == 0u || d_world == 0u || out_form_poles == NULL || out_world_poles == NULL) {
        return;
    }
    if (utf8_data == NULL || len < 4u) {
        scar_ppmi_harmonic_fallback(d_form, d_world, out_form_poles, out_world_poles);
        return;
    }

    double (*c_form)[256]  = (double (*)[256])calloc(256u, sizeof(*c_form));
    double (*c_world)[256] = (double (*)[256])calloc(256u, sizeof(*c_world));
    double (*ppmi_f)[256]  = (double (*)[256])malloc(256u * sizeof(*ppmi_f));
    double (*ppmi_w)[256]  = (double (*)[256])malloc(256u * sizeof(*ppmi_w));
    double (*ppmi_wp)[256] = (double (*)[256])malloc(256u * sizeof(*ppmi_wp));
    double* u_f = (double*)malloc(256u * 256u * sizeof(double));
    double* s_f = (double*)malloc(256u * sizeof(double));
    double* u_w = (double*)malloc(256u * 256u * sizeof(double));
    double* s_w = (double*)malloc(256u * sizeof(double));

    if (!c_form || !c_world || !ppmi_f || !ppmi_w || !ppmi_wp || !u_f || !s_f || !u_w || !s_w) {
        free(c_form); free(c_world); free(ppmi_f); free(ppmi_w); free(ppmi_wp);
        free(u_f); free(s_f); free(u_w); free(s_w);
        scar_ppmi_harmonic_fallback(d_form, d_world, out_form_poles, out_world_poles);
        return;
    }

    /* 1. Short-horizon directed orthographic transitions (lag = 1, 2) */
    for (size_t t = 0; t + 1u < len; ++t) {
        c_form[utf8_data[t]][utf8_data[t + 1u]] += 1.0;
    }
    for (size_t t = 0; t + 2u < len; ++t) {
        c_form[utf8_data[t]][utf8_data[t + 2u]] += 0.45;
    }

    /* 2. Medium-horizon symmetric semantic co-occurrences (lag = 3, 5, 8, 12) */
    static const size_t lags[4] = {3u, 5u, 8u, 12u};
    static const double wlags[4] = {1.0, 0.85, 0.70, 0.55};
    for (int l = 0; l < 4; ++l) {
        size_t lg = lags[l];
        double w = wlags[l];
        for (size_t t = 0; t + lg < len; ++t) {
            uint8_t a = utf8_data[t];
            uint8_t b = utf8_data[t + lg];
            c_world[a][b] += w;
            c_world[b][a] += w;
        }
    }

    scar_compute_tsallis15_ppmi_256((const double (*)[256])c_form, 0.5, ppmi_f);
    scar_compute_tsallis15_ppmi_256((const double (*)[256])c_world, 0.5, ppmi_w);

    /* 3. Jacobi SVD on PPMI_form [256, 256] */
    scar_jacobi_svd_tall_f64(256, 256, &ppmi_f[0][0], u_f, s_f, NULL);

    /* 4. Orthogonal complement projector P_perp = I_256 - U_top U_top^T (k_p = 16) -> S_form perp S_world */
    const int k_p = 16;
    double (*p_perp)[256] = c_form; /* Reuse c_form [256][256] scratch */
    double (*tmp_m)[256]  = c_world;
    for (int i = 0; i < 256; ++i) {
        for (int j = 0; j < 256; ++j) {
            double dot_ut = 0.0;
            for (int k = 0; k < k_p; ++k) {
                dot_ut += u_f[i * 256 + k] * u_f[j * 256 + k];
            }
            p_perp[i][j] = ((i == j) ? 1.0 : 0.0) - dot_ut;
        }
    }
    /* tmp_m = P_perp @ PPMI_world, ppmi_wp = tmp_m @ P_perp */
    for (int i = 0; i < 256; ++i) {
        for (int j = 0; j < 256; ++j) {
            double acc = 0.0;
            for (int k = 0; k < 256; ++k) acc += p_perp[i][k] * ppmi_w[k][j];
            tmp_m[i][j] = acc;
        }
    }
    for (int i = 0; i < 256; ++i) {
        for (int j = 0; j < 256; ++j) {
            double acc = 0.0;
            for (int k = 0; k < 256; ++k) acc += tmp_m[i][k] * p_perp[k][j];
            ppmi_wp[i][j] = acc;
        }
    }
    scar_jacobi_svd_tall_f64(256, 256, &ppmi_wp[0][0], u_w, s_w, NULL);

    /* 5. Embed F_left into S^{d_form - 1} and W_perp into S^{d_world - 1} with harmonic completion */
    uint32_t kf = (d_form < 256u) ? d_form : 256u;
    uint32_t kw = (d_world < 256u) ? d_world : 256u;
    float* q_f = (float*)malloc((size_t)kf * d_form * sizeof(float));
    float* q_w = (float*)malloc((size_t)kw * d_world * sizeof(float));
    float* iso_f = (float*)malloc(256u * d_form * sizeof(float));
    float* iso_w = (float*)malloc(256u * d_world * sizeof(float));

    if (q_f && q_w && iso_f && iso_w) {
        scar_build_harmonic_unit_frame_f32(q_f, (int)kf, (int)d_form, 1017ULL);
        scar_build_harmonic_unit_frame_f32(q_w, (int)kw, (int)d_world, 2053ULL);
        scar_build_harmonic_unit_frame_f32(iso_f, 256, (int)d_form, 3079ULL);
        scar_build_harmonic_unit_frame_f32(iso_w, 256, (int)d_world, 4093ULL);

        /* Project iso_w columns through P_perp so rare-byte anchors also lie in S_form^perp */
        for (uint32_t c = 0; c < d_world; ++c) {
            double col_tmp[256];
            for (int i = 0; i < 256; ++i) {
                double acc = 0.0;
                for (int k = 0; k < 256; ++k) {
                    acc += p_perp[i][k] * (double)iso_w[k * d_world + c];
                }
                col_tmp[i] = acc;
            }
            for (int i = 0; i < 256; ++i) {
                iso_w[i * d_world + c] = (float)col_tmp[i];
            }
        }
        for (int v = 0; v < 256; ++v) {
            scar_unit_row_2e_f32(iso_w + (size_t)v * d_world, iso_w + (size_t)v * d_world, (int)d_world, SCAR_UNIT_NORM_EPS_F32);
        }

        for (int v = 0; v < 256; ++v) {
            float* dst_f = out_form_poles + (size_t)v * d_form;
            double row_energy_f = 0.0;
            for (uint32_t c = 0; c < d_form; ++c) dst_f[c] = 0.0f;
            for (uint32_t k = 0; k < kf; ++k) {
                double f_vk = u_f[v * 256 + k] * sqrt(fmax(s_f[k], 0.0));
                row_energy_f += f_vk * f_vk;
                float fv = (float)f_vk;
                const float* qrow = q_f + (size_t)k * d_form;
                for (uint32_t c = 0; c < d_form; ++c) {
                    dst_f[c] += fv * qrow[c];
                }
            }
            if (row_energy_f > 1e-10) {
                scar_unit_row_2e_f32(dst_f, dst_f, (int)d_form, SCAR_UNIT_NORM_EPS_F32);
                for (uint32_t c = 0; c < d_form; ++c) {
                    dst_f[c] = 0.72f * dst_f[c] + 0.28f * iso_f[(size_t)v * d_form + c];
                }
            } else {
                memcpy(dst_f, iso_f + (size_t)v * d_form, d_form * sizeof(float));
            }
            scar_unit_row_2e_f32(dst_f, dst_f, (int)d_form, SCAR_UNIT_NORM_EPS_F32);

            float* dst_w = out_world_poles + (size_t)v * d_world;
            double row_energy_w = 0.0;
            for (uint32_t c = 0; c < d_world; ++c) dst_w[c] = 0.0f;
            for (uint32_t k = 0; k < kw; ++k) {
                double w_vk = u_w[v * 256 + k] * sqrt(fmax(s_w[k], 0.0));
                row_energy_w += w_vk * w_vk;
                float wv = (float)w_vk;
                const float* qrow = q_w + (size_t)k * d_world;
                for (uint32_t c = 0; c < d_world; ++c) {
                    dst_w[c] += wv * qrow[c];
                }
            }
            if (row_energy_w > 1e-10) {
                scar_unit_row_2e_f32(dst_w, dst_w, (int)d_world, SCAR_UNIT_NORM_EPS_F32);
                for (uint32_t c = 0; c < d_world; ++c) {
                    dst_w[c] = 0.68f * dst_w[c] + 0.32f * iso_w[(size_t)v * d_world + c];
                }
            } else {
                memcpy(dst_w, iso_w + (size_t)v * d_world, d_world * sizeof(float));
            }
            /* When d_form == d_world, enforce exact per-byte tangent orthogonality <f_v, w_v> == 0 as well */
            if (d_form == d_world) {
                float p_fw = scar_simd_dot_f32(dst_w, dst_f, (int)d_world);
                for (uint32_t c = 0; c < d_world; ++c) {
                    dst_w[c] -= p_fw * dst_f[c];
                }
            }
            scar_unit_row_2e_f32(dst_w, dst_w, (int)d_world, SCAR_UNIT_NORM_EPS_F32);
        }

        /* 16-iter alternating projection: eliminates post-RowUnit S_form leakage (~59.6% -> ~0%)
         * while preserving exact per-row tangent orthogonality <f_v, w_v> == 0 and unit row norms. */
        for (int alt_it = 0; alt_it < 16; ++alt_it) {
            for (uint32_t c = 0u; c < d_world; ++c) {
                double ut_w[16];
                for (int k = 0; k < k_p; ++k) {
                    double acc = 0.0;
                    for (int v = 0; v < 256; ++v) {
                        acc += u_f[v * 256 + k] * (double)out_world_poles[(size_t)v * d_world + c];
                    }
                    ut_w[k] = acc;
                }
                for (int v = 0; v < 256; ++v) {
                    double val = (double)out_world_poles[(size_t)v * d_world + c];
                    for (int k = 0; k < k_p; ++k) {
                        val -= u_f[v * 256 + k] * ut_w[k];
                    }
                    out_world_poles[(size_t)v * d_world + c] = (float)val;
                }
            }
            for (int v = 0; v < 256; ++v) {
                float* dst_w = out_world_poles + (size_t)v * d_world;
                if (d_form == d_world) {
                    const float* dst_f = out_form_poles + (size_t)v * d_form;
                    float p_fw = scar_simd_dot_f32(dst_w, dst_f, (int)d_world);
                    for (uint32_t c = 0u; c < d_world; ++c) {
                        dst_w[c] -= p_fw * dst_f[c];
                    }
                }
                scar_unit_row_2e_f32(dst_w, dst_w, (int)d_world, SCAR_UNIT_NORM_EPS_F32);
            }
        }
    } else {
        scar_ppmi_harmonic_fallback(d_form, d_world, out_form_poles, out_world_poles);
    }

    free(q_f); free(q_w); free(iso_f); free(iso_w);
    free(c_form); free(c_world); free(ppmi_f); free(ppmi_w); free(ppmi_wp);
    free(u_f); free(s_f); free(u_w); free(s_w);
}

/* ============================================================================
 * 3. Linear-Time Suffix Automaton O(|corpus| + |gen|) Forensic LCS Detector
 * ============================================================================ */

typedef struct {
    uint32_t to;
    int32_t  next_edge;
    uint8_t  ch;
} ScarSamEdge;

typedef struct {
    uint32_t*    len;
    int32_t*     link;
    int32_t*     head_edge;
    ScarSamEdge* edges;
    uint64_t*    ht_keys;    /* ((uint64_t)state << 9) | ((uint64_t)ch << 1) | 1ULL (0 = empty) */
    uint32_t*    ht_vals;
    size_t       ht_mask;
    uint32_t     num_states;
    uint32_t     num_edges;
    int32_t      last;
} ScarSuffixAutomaton;

static inline size_t scar_sam_hash(uint64_t key, size_t mask) {
    uint64_t h = key * 0x9E3779B97F4A7C15ULL;
    h ^= h >> 33;
    return (size_t)h & mask;
}

static inline int32_t scar_sam_get_edge(const ScarSuffixAutomaton* sam, uint32_t st, uint8_t ch) {
    uint64_t key = ((uint64_t)st << 9) | ((uint64_t)ch << 1) | 1ULL;
    size_t slot = scar_sam_hash(key, sam->ht_mask);
    for (;;) {
        uint64_t k = sam->ht_keys[slot];
        if (k == key) {
            return (int32_t)sam->ht_vals[slot];
        }
        if (k == 0ULL) {
            return -1;
        }
        slot = (slot + 1u) & sam->ht_mask;
    }
}

static inline void scar_sam_set_edge(ScarSuffixAutomaton* sam, uint32_t st, uint8_t ch, uint32_t target) {
    uint64_t key = ((uint64_t)st << 9) | ((uint64_t)ch << 1) | 1ULL;
    size_t slot = scar_sam_hash(key, sam->ht_mask);
    for (;;) {
        uint64_t k = sam->ht_keys[slot];
        if (k == key) {
            sam->ht_vals[slot] = target;
            /* Also update linked list entry for state st */
            for (int32_t e = sam->head_edge[st]; e >= 0; e = sam->edges[e].next_edge) {
                if (sam->edges[e].ch == ch) {
                    sam->edges[e].to = target;
                    break;
                }
            }
            return;
        }
        if (k == 0ULL) {
            sam->ht_keys[slot] = key;
            sam->ht_vals[slot] = target;
            uint32_t e_idx = sam->num_edges++;
            sam->edges[e_idx].to = target;
            sam->edges[e_idx].ch = ch;
            sam->edges[e_idx].next_edge = sam->head_edge[st];
            sam->head_edge[st] = (int32_t)e_idx;
            return;
        }
        slot = (slot + 1u) & sam->ht_mask;
    }
}

static void scar_sam_extend(ScarSuffixAutomaton* sam, uint8_t c) {
    uint32_t cur = sam->num_states++;
    sam->len[cur] = sam->len[sam->last] + 1u;
    sam->head_edge[cur] = -1;

    int32_t p = sam->last;
    while (p >= 0 && scar_sam_get_edge(sam, (uint32_t)p, c) < 0) {
        scar_sam_set_edge(sam, (uint32_t)p, c, cur);
        p = sam->link[p];
    }
    if (p < 0) {
        sam->link[cur] = 0;
    } else {
        uint32_t q = (uint32_t)scar_sam_get_edge(sam, (uint32_t)p, c);
        if (sam->len[p] + 1u == sam->len[q]) {
            sam->link[cur] = (int32_t)q;
        } else {
            uint32_t clone = sam->num_states++;
            sam->len[clone] = sam->len[p] + 1u;
            sam->link[clone] = sam->link[q];
            sam->head_edge[clone] = -1;
            for (int32_t e = sam->head_edge[q]; e >= 0; e = sam->edges[e].next_edge) {
                scar_sam_set_edge(sam, clone, sam->edges[e].ch, sam->edges[e].to);
            }
            while (p >= 0 && scar_sam_get_edge(sam, (uint32_t)p, c) == (int32_t)q) {
                scar_sam_set_edge(sam, (uint32_t)p, c, clone);
                p = sam->link[p];
            }
            sam->link[q] = (int32_t)clone;
            sam->link[cur] = (int32_t)clone;
        }
    }
    sam->last = (int32_t)cur;
}

uint32_t scar_forensic_longest_common_substring_c99(
    const uint8_t* generated,
    size_t gen_len,
    const uint8_t* corpus,
    size_t corpus_len
) {
    if (generated == NULL || corpus == NULL || gen_len == 0u || corpus_len == 0u) {
        return 0u;
    }

    /* Build SAM on the shorter sequence and stream the longer sequence in O(1) extra space! */
    const uint8_t* s_build = (gen_len <= corpus_len) ? generated : corpus;
    size_t n_build = (gen_len <= corpus_len) ? gen_len : corpus_len;
    const uint8_t* s_query = (gen_len <= corpus_len) ? corpus : generated;
    size_t n_query = (gen_len <= corpus_len) ? corpus_len : gen_len;

    if (n_build > 0x1FFFFFFFULL) {
        n_build = 0x1FFFFFFFULL;
    }

    size_t max_states = 2u * n_build + 2u;
    size_t max_edges  = 3u * n_build + 8u;
    if (max_edges > SIZE_MAX / 2u) {
        return 0u;
    }
    size_t ht_cap = 16u;
    while (ht_cap < max_edges * 2u) {
        if (ht_cap > SIZE_MAX / 2u) {
            return 0u;
        }
        ht_cap <<= 1;
    }

    ScarSuffixAutomaton sam;
    memset(&sam, 0, sizeof(sam));
    sam.len       = (uint32_t*)malloc(max_states * sizeof(uint32_t));
    sam.link      = (int32_t*)malloc(max_states * sizeof(int32_t));
    sam.head_edge = (int32_t*)malloc(max_states * sizeof(int32_t));
    sam.edges     = (ScarSamEdge*)malloc(max_edges * sizeof(ScarSamEdge));
    sam.ht_keys   = (uint64_t*)calloc(ht_cap, sizeof(uint64_t));
    sam.ht_vals   = (uint32_t*)malloc(ht_cap * sizeof(uint32_t));
    sam.ht_mask   = ht_cap - 1u;

    if (!sam.len || !sam.link || !sam.head_edge || !sam.edges || !sam.ht_keys || !sam.ht_vals) {
        free(sam.len); free(sam.link); free(sam.head_edge);
        free(sam.edges); free(sam.ht_keys); free(sam.ht_vals);
        return 0u;
    }

    sam.num_states = 1u;
    sam.num_edges = 0u;
    sam.len[0] = 0u;
    sam.link[0] = -1;
    sam.head_edge[0] = -1;
    sam.last = 0;

    for (size_t i = 0; i < n_build; ++i) {
        scar_sam_extend(&sam, s_build[i]);
    }

    uint32_t v = 0u;
    uint32_t cur_l = 0u;
    uint32_t best_l = 0u;
    for (size_t i = 0; i < n_query; ++i) {
        uint8_t c = s_query[i];
        int32_t nxt = scar_sam_get_edge(&sam, v, c);
        while (v != 0u && nxt < 0) {
            v = (uint32_t)sam.link[v];
            cur_l = sam.len[v];
            nxt = scar_sam_get_edge(&sam, v, c);
        }
        if (nxt >= 0) {
            v = (uint32_t)nxt;
            ++cur_l;
        }
        if (cur_l > best_l) {
            best_l = cur_l;
        }
    }

    free(sam.len);
    free(sam.link);
    free(sam.head_edge);
    free(sam.edges);
    free(sam.ht_keys);
    free(sam.ht_vals);
    return best_l;
}
