/*
 * native/src/physics/scar_physics_io.c
 *
 * Pure C11 Zero-Dependency Scientific Format Parsers covering all 16 Legacy v2
 * + 9 Modern Era v3 (2021-2026) SHA-256 public physical archives — Hardened Fail-Closed:
 *   1. FITS (Primary HDU + Multi-Extension FITS MEF IMAGE/SCI, BITPIX -32/-64/8/16/32, BSCALE/BZERO/BLANK, Fortran 'D' exp, 1D-4D)
 *   2. NetCDF-3 Classic (CDF\x01 / CDF\x02 XDR, overflow-proof 64-bit offsets & multi-var recsize)
 *   3. EDF / EDF+C (PhysioNet 64-ch EEG, skips "EDF Annotations", n_records==-1 & heterogeneous spr safe)
 *   4. WFDB Format 212 + .hea + .atr (MIT-BIH 119 Holter, 64-bit t_cur, -2048 sentinel, strict .atr bounds)
 *   5. GeoCSV 3-axis (IRIS Tohoku), LIGO .txt.gz (GW150914), NASA Shuttle .zip
 */

#include "scar_codec_internal.h"
#include "scar_physics_lab.h"

#include <ctype.h>
#include <errno.h>
#include <float.h>
#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

void scar_physics_tensor_free(ScarPhysicsTensorF32* t) {
    if (t == NULL) return;
    free(t->data);
    memset(t, 0, sizeof(*t));
}

void scar_wfdb_record_free(ScarWfdbRecord* rec) {
    if (rec == NULL) return;
    free(rec->mlii);
    free(rec->v1);
    free(rec->beats);
    memset(rec, 0, sizeof(*rec));
}

void scar_shuttle_dataset_free(ScarShuttleDataset* ds) {
    if (ds == NULL) return;
    free(ds->feat9);
    free(ds->labels);
    memset(ds, 0, sizeof(*ds));
}

/* Checked mul, big/little-endian unaligned loads & FP64 comparator reused from scar_codec_internal.h */

static inline float rd_be_f32(const uint8_t* p) {
    return scar_bits_to_f32(scar_ld_be32(p));
}

static inline double rd_be_f64(const uint8_t* p) {
    return scar_bits_to_f64(scar_ld_be64(p));
}

/* ============================================================================
 * 1. FITS Loader (Spitzer, Bolocam, FCRAO 3D, ROSAT) — C5 / H4 / M9 / S3-BUG-07
 * ============================================================================ */

static int fits_card_match_key(const char card[80], const char* key) {
    size_t klen = strlen(key);
    if (klen > 8u) return 0;
    if (memcmp(card, key, klen) != 0) return 0;
    for (size_t i = klen; i < 8u; ++i) {
        if (card[i] != ' ') return 0;
    }
    return (card[8] == '=');
}

static int parse_trimmed_f64_str(char* s, double* out_val) {
    while (*s == ' ' || *s == '\t') ++s;
    if (*s == '\0') return -1;
    errno = 0;
    char* endp = NULL;
    double v = strtod(s, &endp);
    if (endp == s || errno == ERANGE || !scar_isfinite_f64(v)) return -1;
    while (*endp == ' ' || *endp == '\t') ++endp;
    if (*endp != '\0') return -1;
    *out_val = v;
    return 0;
}

static int parse_trimmed_i64_str(char* s, int64_t* out_val) {
    while (*s == ' ' || *s == '\t') ++s;
    if (*s == '\0') return -1;
    errno = 0;
    char* endp = NULL;
    long long v = strtoll(s, &endp, 10);
    if (endp == s || errno == ERANGE) return -1;
    while (*endp == ' ' || *endp == '\t') ++endp;
    if (*endp != '\0') return -1;
    *out_val = (int64_t)v;
    return 0;
}

static int fits_card_ascii_clean(const char card[80]) {
    for (size_t i = 0u; i < 80u; ++i) {
        unsigned char ch = (unsigned char)card[i];
        if (ch < 0x20u || ch > 0x7Eu) return 0; /* Reject embedded NUL and non-ASCII control chars */
    }
    return 1;
}

static int fits_card_is_end(const char card[80]) {
    if (memcmp(card, "END", 3u) != 0) return 0;
    for (size_t i = 3u; i < 80u; ++i) {
        if (card[i] != ' ') return 0; /* FITS 4.0 §4.4.1: END card bytes 4..80 must be spaces */
    }
    return 1;
}

static int fits_card_parse_f64(const char card[80], double* out_val) {
    if (!fits_card_ascii_clean(card)) return -1;
    char buf[72];
    memcpy(buf, card + 9, 71u);
    buf[71] = '\0';
    char* slash = strchr(buf, '/');
    if (slash) *slash = '\0';
    for (size_t i = 0u; buf[i] != '\0'; ++i) {
        if ((buf[i] == 'x' || buf[i] == 'X') || (buf[i] == 'p' || buf[i] == 'P')) {
            return -1; /* Reject C99 hex floats (forbidden by FITS 4.0) */
        }
        if (buf[i] == 'D' || buf[i] == 'd') buf[i] = 'E';
    }
    return parse_trimmed_f64_str(buf, out_val);
}

static int fits_card_parse_i64(const char card[80], int64_t* out_val) {
    if (!fits_card_ascii_clean(card)) return -1;
    char buf[72];
    memcpy(buf, card + 9, 71u);
    buf[71] = '\0';
    char* slash = strchr(buf, '/');
    if (slash) *slash = '\0';
    return parse_trimmed_i64_str(buf, out_val);
}

static int fits_card_parse_bool(const char card[80], int* out_val) {
    if (!fits_card_ascii_clean(card) || out_val == NULL) return -1;
    char buf[72];
    memcpy(buf, card + 9, 71u);
    buf[71] = '\0';
    char* slash = strchr(buf, '/');
    if (slash) *slash = '\0';
    const char* p = buf;
    while (*p == ' ' || *p == '\t') ++p;
    if (*p != 'T' && *p != 'F') return -1;
    int val = (*p == 'T') ? 1 : 0;
    ++p;
    while (*p == ' ' || *p == '\t') ++p;
    if (*p != '\0') return -1;
    *out_val = val;
    return 0;
}

static int fits_card_is_simple_true(const char card[80]) {
    if (memcmp(card, "SIMPLE  =", 9u) != 0) return 0;
    int val = 0;
    return (fits_card_parse_bool(card, &val) == 0 && val == 1) ? 1 : 0;
}

static int fits_card_parse_str(const char card[80], char* out, size_t cap) {
    if (out == NULL || cap < 2u || !fits_card_ascii_clean(card)) return -1;
    size_t i = 9u;
    while (i < 80u && card[i] == ' ') ++i;
    if (i >= 80u || card[i] != '\'') return -1;
    ++i;
    char tmp[72];
    size_t o = 0u;
    int closed = 0;
    while (i < 80u) {
        if (card[i] == '\'') {
            if (i + 1u < 80u && card[i + 1u] == '\'') {
                if (o + 1u >= sizeof(tmp)) return -1;
                tmp[o++] = '\'';
                i += 2u;
                continue;
            }
            ++i;
            closed = 1;
            break;
        }
        if (o + 1u >= sizeof(tmp)) return -1;
        tmp[o++] = card[i++];
    }
    if (!closed) return -1;
    /* FITS 4.0 §4.1.2.3: only spaces or '/ comment' may follow closing quote */
    while (i < 80u && card[i] == ' ') ++i;
    if (i < 80u && card[i] != '/') return -1;
    /* FITS 4.0 §4.2.1: strip insignificant trailing spaces BEFORE checking caller cap */
    while (o > 0u && tmp[o - 1u] == ' ') --o;
    if (o >= cap) return -1;
    memcpy(out, tmp, o);
    out[o] = '\0';
    return 0;
}

static int fits_bitpix_bytes(int64_t bitpix, int allow_i64, size_t* out_bytes) {
    switch (bitpix) {
        case 8:   *out_bytes = 1u; return 0;
        case 16:  *out_bytes = 2u; return 0;
        case 32:  *out_bytes = 4u; return 0;
        case 64:  if (!allow_i64) return -1; *out_bytes = 8u; return 0;
        case -32: *out_bytes = 4u; return 0;
        case -64: *out_bytes = 8u; return 0;
        default:  return -1;
    }
}

typedef struct {
    char    xtension[32];
    char    extname[72];
    int64_t bitpix;
    int64_t naxis;
    int64_t axes[4];
    int64_t pcount;
    int64_t gcount;
    double  bscale;
    double  bzero;
    int     has_bscale;
    int     has_bzero;
    int     has_blank;
    int64_t blank_val;
    int     has_extend;
    int     extend_val;
    size_t  data_off;
    size_t  data_bytes;
    size_t  next_hdu_off;
} FitsHduMeta;

static int fits_parse_hdu(
    const uint8_t* b,
    size_t file_len,
    size_t hdu_off,
    int is_primary,
    FitsHduMeta* out
) {
    memset(out, 0, sizeof(*out));
    out->bscale = 1.0;
    out->bzero = 0.0;
    out->pcount = 0;
    out->gcount = 1;

    if (!scar_range_in_bounds_u64((uint64_t)hdu_off, 2880ULL, (uint64_t)file_len) ||
        (hdu_off % 2880u) != 0u) {
        return -1;
    }

    const char* first_card = (const char*)(b + hdu_off);
    if (is_primary) {
        if (!fits_card_is_simple_true(first_card)) return -1;
    } else {
        if (!fits_card_match_key(first_card, "XTENSION") ||
            fits_card_parse_str(first_card, out->xtension, sizeof(out->xtension)) != 0 ||
            out->xtension[0] == '\0') {
            return -1;
        }
    }

    int has_bitpix = 0, has_naxis = 0, has_pcount = 0, has_gcount = 0;
    int has_extname = 0, has_groups = 0, groups_val = 0, found_end = 0;
    int has_axis[4] = {0, 0, 0, 0};
    size_t hdr_end = 0u;
    size_t blk_cnt = 0u;
    for (size_t blk = hdu_off; blk <= file_len - 2880u && !found_end && blk_cnt < 1024u; blk += 2880u, ++blk_cnt) {
        for (size_t c = 0u; c < 36u; ++c) {
            const char* card = (const char*)(b + blk + c * 80u);
            if (!fits_card_ascii_clean(card)) return -1;
            if (memcmp(card, "END", 3u) == 0 && (card[3] == ' ' || card[3] == '=' || card[3] == '/')) {
                if (!fits_card_is_end(card)) return -1;
                found_end = 1;
                hdr_end = blk + 2880u;
                break;
            }
            if (!(blk == hdu_off && c == 0u) &&
                (fits_card_match_key(card, "SIMPLE") || fits_card_match_key(card, "XTENSION"))) {
                return -1; /* FITS 4.0 §4.4.1: SIMPLE/XTENSION valid only as first card of HDU */
            }
            if (fits_card_match_key(card, "BITPIX")) {
                if (has_bitpix || fits_card_parse_i64(card, &out->bitpix) != 0) return -1;
                has_bitpix = 1;
            } else if (fits_card_match_key(card, "NAXIS")) {
                if (has_naxis || fits_card_parse_i64(card, &out->naxis) != 0) return -1;
                has_naxis = 1;
            } else if (fits_card_match_key(card, "NAXIS1")) {
                if (has_axis[0] || fits_card_parse_i64(card, &out->axes[0]) != 0) return -1;
                has_axis[0] = 1;
            } else if (fits_card_match_key(card, "NAXIS2")) {
                if (has_axis[1] || fits_card_parse_i64(card, &out->axes[1]) != 0) return -1;
                has_axis[1] = 1;
            } else if (fits_card_match_key(card, "NAXIS3")) {
                if (has_axis[2] || fits_card_parse_i64(card, &out->axes[2]) != 0) return -1;
                has_axis[2] = 1;
            } else if (fits_card_match_key(card, "NAXIS4")) {
                if (has_axis[3] || fits_card_parse_i64(card, &out->axes[3]) != 0) return -1;
                has_axis[3] = 1;
            } else if (memcmp(card, "NAXIS", 5u) == 0 && card[5] >= '0' && card[5] <= '9' &&
                       (card[6] == ' ' || (card[6] >= '0' && card[6] <= '9')) &&
                       (card[7] == ' ' || (card[6] != ' ' && card[7] >= '0' && card[7] <= '9')) &&
                       card[8] == '=') {
                return -1; /* NAXIS0 / NAXIS > 4 unsupported fail-closed */
            } else if (fits_card_match_key(card, "PCOUNT")) {
                if (has_pcount || fits_card_parse_i64(card, &out->pcount) != 0) return -1;
                has_pcount = 1;
            } else if (fits_card_match_key(card, "GCOUNT")) {
                if (has_gcount || fits_card_parse_i64(card, &out->gcount) != 0) return -1;
                has_gcount = 1;
            } else if (fits_card_match_key(card, "BSCALE")) {
                if (out->has_bscale || fits_card_parse_f64(card, &out->bscale) != 0) return -1;
                out->has_bscale = 1;
            } else if (fits_card_match_key(card, "BZERO")) {
                if (out->has_bzero || fits_card_parse_f64(card, &out->bzero) != 0) return -1;
                out->has_bzero = 1;
            } else if (fits_card_match_key(card, "BLANK")) {
                if (out->has_blank || fits_card_parse_i64(card, &out->blank_val) != 0) return -1;
                out->has_blank = 1;
            } else if (fits_card_match_key(card, "EXTNAME")) {
                if (has_extname || fits_card_parse_str(card, out->extname, sizeof(out->extname)) != 0) return -1;
                has_extname = 1;
            } else if (fits_card_match_key(card, "EXTEND")) {
                if (out->has_extend || fits_card_parse_bool(card, &out->extend_val) != 0) return -1;
                out->has_extend = 1;
            } else if (fits_card_match_key(card, "GROUPS")) {
                if (has_groups || fits_card_parse_bool(card, &groups_val) != 0) return -1;
                has_groups = 1;
            }
        }
    }
    if (!found_end || !has_bitpix || !has_naxis) return -1;
    if (out->naxis < 0 || out->naxis > 4) return -1;
    if (has_groups && groups_val != 0) return -1; /* Reject FITS §6 Random Groups */
    if (!is_primary && (!has_pcount || !has_gcount)) return -1; /* FITS 4.0 §4.4.1.2 */
    if (out->pcount < 0 || out->gcount < 1) return -1;
    if (is_primary && out->naxis == 0 && (out->pcount != 0 || out->gcount != 1)) return -1;
    if (!is_primary && strcmp(out->xtension, "IMAGE") == 0 && (out->pcount != 0 || out->gcount != 1)) {
        return -1; /* FITS 4.0 §7.1: IMAGE extension mandates PCOUNT=0, GCOUNT=1 */
    }
    if (out->has_blank && out->bitpix < 0) return -1; /* FITS 4.0 §5.4.2.5: BLANK invalid for float BITPIX */

    size_t elem_bytes = 0u;
    if (fits_bitpix_bytes(out->bitpix, 1, &elem_bytes) != 0) return -1;

    /* FITS Standard 4.0 §4.4.1 Eq. (2): Nbytes = (|BITPIX|/8) * GCOUNT * (PCOUNT + prod(NAXIS_i)) */
    for (int i = (int)out->naxis; i < 4; ++i) {
        if (has_axis[i]) return -1; /* Reject contradictory NAXISk beyond declared NAXIS */
    }
    uint64_t axis_prod = (out->naxis == 0) ? 0ULL : 1ULL;
    for (int i = 0; i < (int)out->naxis; ++i) {
        if (!has_axis[i] || out->axes[i] < 0) return -1;
        uint64_t dim = (uint64_t)out->axes[i];
        if (dim == 0ULL) {
            axis_prod = 0ULL;
        } else if (axis_prod > UINT64_MAX / dim) {
            return -1;
        } else {
            axis_prod *= dim;
        }
    }
    uint64_t total_atoms = axis_prod;
    if (scar_checked_add_u64(&total_atoms, (uint64_t)out->pcount) != 0) return -1;
    if ((uint64_t)out->gcount > 0ULL && total_atoms > UINT64_MAX / (uint64_t)out->gcount) return -1;
    total_atoms *= (uint64_t)out->gcount;
    if (total_atoms > UINT64_MAX / (uint64_t)elem_bytes) return -1;
    uint64_t data_bytes_u64 = total_atoms * (uint64_t)elem_bytes;
#if SIZE_MAX < UINT64_MAX
    if (data_bytes_u64 > (uint64_t)SIZE_MAX) return -1;
#endif
    if (!scar_range_in_bounds_u64((uint64_t)hdr_end, data_bytes_u64, (uint64_t)file_len)) return -1;

    size_t rem_file = file_len - hdr_end;
    size_t data_bytes = (size_t)data_bytes_u64;
    size_t pad_rem = data_bytes % 2880u;
    size_t pad = (pad_rem == 0u) ? 0u : (2880u - pad_rem);
    if (pad > rem_file - data_bytes) return -1; /* FITS 4.0 §4.4.1: reject truncated final 2880B block */
    out->data_off = hdr_end;
    out->data_bytes = data_bytes;
    out->next_hdu_off = hdr_end + data_bytes + pad;
    return 0;
}

static int fits_hdu_is_decodable_image(const FitsHduMeta* h) {
    if (h->naxis < 1 || h->naxis > 4 || h->pcount != 0 || h->gcount != 1) return 0;
    size_t eb = 0u;
    if (fits_bitpix_bytes(h->bitpix, 0, &eb) != 0) return 0;
    for (int i = 0; i < (int)h->naxis; ++i) {
        if (h->axes[i] <= 0) return 0;
    }
    return 1;
}

int scar_io_load_fits_f32(const char* path, int nan_to_zero, ScarPhysicsTensorF32* out_tensor) {
    if (path == NULL || out_tensor == NULL) return -1;
    memset(out_tensor, 0, sizeof(*out_tensor));

    ScarMmapView mv;
    if (scar_mmap_open(path, 0, &mv) != 0) return -1;
    const uint8_t* b = (const uint8_t*)mv.base_ptr;
    size_t n = mv.byte_len;
    int rc = -1;

    if (n < 2880u || (n % 2880u) != 0u) goto done;

    FitsHduMeta primary;
    memset(&primary, 0, sizeof(primary));
    if (fits_parse_hdu(b, n, 0u, 1, &primary) != 0) goto done;
    if (primary.has_extend && !primary.extend_val && primary.next_hdu_off < n) goto done;

    FitsHduMeta sel;
    memset(&sel, 0, sizeof(sel));
    int has_sel = 0;
    int has_sci = 0;
    if (primary.naxis >= 1) {
        sel = primary;
        has_sel = 1;
    }

    /* Validate all extension HDUs cleanly to EOF (catches trailing corruption & hdu_idx > 64 truncation) */
    size_t off = primary.next_hdu_off;
    for (int hdu_idx = 0; hdu_idx < 64 && off < n; ++hdu_idx) {
        FitsHduMeta ext;
        if (fits_parse_hdu(b, n, off, 0, &ext) != 0) goto done;
        if (primary.naxis == 0 && strcmp(ext.xtension, "IMAGE") == 0 && fits_hdu_is_decodable_image(&ext)) {
            if (!has_sci && strcmp(ext.extname, "SCI") == 0) {
                sel = ext;
                has_sel = 1;
                has_sci = 1;
            } else if (!has_sel) {
                sel = ext;
                has_sel = 1;
            }
        }
        if (ext.next_hdu_off <= off) goto done;
        off = ext.next_hdu_off;
    }
    if (off != n) goto done; /* Fail closed if >64 HDUs or trailing unparsed bytes */
    if (!has_sel || !fits_hdu_is_decodable_image(&sel)) goto done;
    if (!scar_isfinite_f64(sel.bscale) || sel.bscale == 0.0 || !scar_isfinite_f64(sel.bzero)) goto done;

    /* Validate image bitpix via switch (eliminates abs(INT_MIN) UB: C5/S3-BUG-07!) */
    size_t elem_bytes = 0u;
    if (fits_bitpix_bytes(sel.bitpix, 0, &elem_bytes) != 0) goto done;

    /* FITS stores NAXIS1 fastest -> C-order shape is reversed: [NAXIS_k, ..., NAXIS1] */
    uint64_t shape_tmp[4] = {0ULL, 0ULL, 0ULL, 0ULL};
    uint64_t numel = 1ULL;
    for (int i = 0; i < (int)sel.naxis; ++i) {
        int64_t dim_i = sel.axes[(int)sel.naxis - 1 - i];
        if (dim_i <= 0 || dim_i > (int64_t)UINT32_MAX) goto done;
        uint64_t dim_len = (uint64_t)dim_i;
        if (numel > (uint64_t)UINT32_MAX / dim_len) goto done;
        shape_tmp[i] = dim_len;
        numel *= dim_len;
    }
#if SIZE_MAX < UINT64_MAX
    if (numel > (uint64_t)SIZE_MAX) goto done;
#endif
    size_t numel_sz = (size_t)numel;
    size_t chk8 = 0u, alloc_bytes = 0u;
    if (scar_checked_mul_sz(numel_sz, 8u, &chk8) != 0 ||
        numel > (uint64_t)(n - sel.data_off) / (uint64_t)elem_bytes ||
        scar_checked_mul_sz(numel_sz, sizeof(float), &alloc_bytes) != 0) {
        goto done;
    }

    float* arr = (float*)malloc(alloc_bytes);
    if (!arr) goto done;

    const uint8_t* p = b + sel.data_off;
    int64_t bitpix = sel.bitpix;
    double bscale = sel.bscale;
    double bzero = sel.bzero;
    int identity_scale = (bscale == 1.0 && bzero == 0.0) ? 1 : 0;
    int has_blank = sel.has_blank;
    int64_t blank_val = sel.blank_val;
    for (size_t i = 0u; i < (size_t)numel; ++i) {
        if (bitpix == -32 && identity_scale) {
            /* Preserve exact IEEE-754 float32 bits including -0.0f when unscaled */
            float rf = rd_be_f32(p + i * 4u);
            arr[i] = scar_isfinite_f32(rf) ? rf : (nan_to_zero ? 0.0f : (float)NAN);
            continue;
        }
        double v = 0.0;
        int is_null = 0;
        if (bitpix == -32) {
            v = (double)rd_be_f32(p + i * 4u);
        } else if (bitpix == -64) {
            v = rd_be_f64(p + i * 8u);
        } else if (bitpix == 8) {
            int64_t raw_i = (int64_t)p[i];
            if (has_blank && raw_i == blank_val) is_null = 1;
            else v = (double)raw_i;
        } else if (bitpix == 16) {
            int64_t raw_i = (int64_t)scar_ld_be_i16(p + i * 2u);
            if (has_blank && raw_i == blank_val) is_null = 1;
            else v = (double)raw_i;
        } else if (bitpix == 32) {
            int64_t raw_i = (int64_t)scar_ld_be_i32(p + i * 4u);
            if (has_blank && raw_i == blank_val) is_null = 1;
            else v = (double)raw_i;
        }
        if (is_null || !scar_isfinite_f64(v)) {
            arr[i] = nan_to_zero ? 0.0f : (float)NAN;
        } else {
            double scaled = v * bscale + bzero;
            float fv = (float)scaled;
            if (!scar_isfinite_f32(fv)) {
                arr[i] = nan_to_zero ? 0.0f : (float)NAN;
            } else {
                arr[i] = fv;
            }
        }
    }

    for (int i = 0; i < (int)sel.naxis; ++i) out_tensor->shape[i] = shape_tmp[i];
    out_tensor->data = arr;
    out_tensor->ndim = (uint32_t)sel.naxis;
    out_tensor->numel = (size_t)numel;
    /* IAU/FITS 4.0 spatial display convention: row 0 is at bottom (origin='lower') */
    out_tensor->origin_lower = (sel.naxis >= 2) ? 1 : 0;
    rc = 0;

done:
    if (rc != 0) memset(out_tensor, 0, sizeof(*out_tensor));
    scar_mmap_close(&mv);
    return rc;
}

/* ============================================================================
 * 2. NetCDF-3 Classic Loader (CDF\x01 / CDF\x02 XDR) — C2 / H5 / M3 / S3-BUG-02
 * ============================================================================ */

typedef struct {
    const uint8_t* b;
    size_t         n;
    size_t         off;
    int            is_64bit;
} Nc3Reader;

static int nc3_u32(Nc3Reader* r, uint32_t* out) {
    if (r->n - r->off < 4u) return -1;
    *out = scar_ld_be32(r->b + r->off);
    r->off += 4u;
    return 0;
}

static int nc3_u64(Nc3Reader* r, uint64_t* out) {
    if (r->is_64bit) {
        if (r->n - r->off < 8u) return -1;
        *out = scar_ld_be64(r->b + r->off);
        r->off += 8u;
    } else {
        uint32_t v = 0u;
        if (nc3_u32(r, &v) != 0) return -1;
        *out = (uint64_t)v;
    }
    return 0;
}

static int nc3_str(Nc3Reader* r, char* out, size_t cap) {
    uint32_t len = 0u;
    if (nc3_u32(r, &len) != 0) return -1;
    size_t padded = 0u;
    if (scar_checked_align_pow2_sz((size_t)len, 4u, &padded) != 0) return -1;
    if (padded > r->n - r->off) return -1;
    if (out != NULL && cap > 0u) {
        size_t cp = ((size_t)len < cap - 1u) ? (size_t)len : (cap - 1u);
        memcpy(out, r->b + r->off, cp);
        out[cp] = '\0';
    }
    r->off += padded;
    return 0;
}

static size_t nc3_type_bytes(uint32_t tp) {
    switch (tp) {
        case 1u: case 2u: return 1u; /* NC_BYTE, NC_CHAR */
        case 3u:          return 2u; /* NC_SHORT */
        case 4u: case 5u: return 4u; /* NC_INT, NC_FLOAT */
        case 6u:          return 8u; /* NC_DOUBLE */
        default:          return 0u;
    }
}

static double nc3_read_elem_f64(const uint8_t* p, uint32_t tp) {
    switch (tp) {
        case 1u: return (double)(int8_t)p[0];
        case 2u: return (double)p[0];
        case 3u: return (double)scar_ld_be_i16(p);
        case 4u: return (double)scar_ld_be_i32(p);
        case 5u: return (double)rd_be_f32(p);
        case 6u: return rd_be_f64(p);
        default: return 0.0;
    }
}

typedef struct {
    char     name[128];
    uint32_t ndims;
    uint32_t dimids[8];
    uint32_t nc_type;
    uint32_t vsize;
    uint64_t begin;
    int      is_record;
    double   scale_factor;
    double   add_offset;
    int      has_missing;
    double   missing_val;
    int      cf_north_up;      /* 1 when CF attrs indicate north/upward vertical coordinate (degrees_north, axis=Y, positive=up, latitude) */
    int      cf_positive_down; /* 1 when CF attr positive="down" (e.g. ocean depth / pressure) */
} Nc3VarMeta;

static inline unsigned char nc3_ascii_lower(unsigned char c) {
    return (c >= (unsigned char)'A' && c <= (unsigned char)'Z') ? (unsigned char)(c + 32u) : c;
}

static inline size_t nc3_cstr_len(const uint8_t* raw, size_t len) {
    if (raw == NULL || len == 0u) return 0u;
    const uint8_t* nul = (const uint8_t*)memchr(raw, 0, len);
    return (nul != NULL) ? (size_t)(nul - raw) : len;
}

static int nc3_ci_eq_trimmed(const uint8_t* raw, size_t len, const char* lit) {
    len = nc3_cstr_len(raw, len);
    size_t s = 0u, e = len;
    while (s < e && (raw[s] == (uint8_t)' ' || raw[s] == (uint8_t)'\t' || raw[s] == (uint8_t)'\r' || raw[s] == (uint8_t)'\n')) ++s;
    while (e > s && (raw[e - 1u] == (uint8_t)' ' || raw[e - 1u] == (uint8_t)'\t' || raw[e - 1u] == (uint8_t)'\r' || raw[e - 1u] == (uint8_t)'\n')) --e;
    size_t n = e - s;
    size_t ln = strlen(lit);
    if (n != ln) return 0;
    for (size_t i = 0u; i < n; ++i) {
        if (nc3_ascii_lower(raw[s + i]) != nc3_ascii_lower((unsigned char)lit[i])) return 0;
    }
    return 1;
}

static int nc3_ci_contains(const uint8_t* raw, size_t len, const char* needle) {
    len = nc3_cstr_len(raw, len);
    size_t ln = strlen(needle);
    if (ln == 0u || len < ln) return 0;
    for (size_t i = 0u; i + ln <= len; ++i) {
        size_t j = 0u;
        while (j < ln && nc3_ascii_lower(raw[i + j]) == nc3_ascii_lower((unsigned char)needle[j])) ++j;
        if (j == ln) return 1;
    }
    return 0;
}

static int nc3_is_canonical_y_name(const char* name) {
    if (name == NULL || name[0] == '\0') return 0;
    const uint8_t* b = (const uint8_t*)name;
    size_t len = strlen(name);
    return nc3_ci_eq_trimmed(b, len, "lat") ||
           nc3_ci_eq_trimmed(b, len, "latitude") ||
           nc3_ci_eq_trimmed(b, len, "rlat") ||
           nc3_ci_eq_trimmed(b, len, "nav_lat") ||
           nc3_ci_eq_trimmed(b, len, "y") ||
           nc3_ci_eq_trimmed(b, len, "yc") ||
           nc3_ci_eq_trimmed(b, len, "northing");
}

static inline int nc3_is_missing_f64(const Nc3VarMeta* vm, double raw_v) {
    if (!scar_isfinite_f64(raw_v)) return 1;
    if (!vm->has_missing || !scar_isfinite_f64(vm->missing_val)) return 0;
    if (vm->nc_type <= 4u) return (raw_v == vm->missing_val) ? 1 : 0;
    double tol = 1e-6 * fabs(vm->missing_val);
    return (fabs(raw_v - vm->missing_val) <= tol) ? 1 : 0;
}

static int nc3_parse_attrs(Nc3Reader* r, Nc3VarMeta* vm_opt) {
    uint32_t tag = 0u, cnt = 0u;
    if (nc3_u32(r, &tag) != 0 || nc3_u32(r, &cnt) != 0) return -1;
    if (tag == 0u) return (cnt == 0u) ? 0 : -1; /* H5/S3-BUG-02: ABSENT requires cnt == 0 */
    if (tag != 12u) return -1; /* NC_ATTRIBUTE */
    for (uint32_t i = 0u; i < cnt; ++i) {
        char aname[128];
        uint32_t tp = 0u, ne = 0u;
        if (nc3_str(r, aname, sizeof(aname)) != 0 || nc3_u32(r, &tp) != 0 || nc3_u32(r, &ne) != 0) return -1;
        size_t esz = nc3_type_bytes(tp);
        if (esz == 0u) return -1;
        if ((size_t)ne > (r->n - r->off) / esz) return -1;
        size_t raw_sz = esz * (size_t)ne;
        size_t pad_sz = 0u;
        if (scar_checked_align_pow2_sz(raw_sz, 4u, &pad_sz) != 0) return -1;
        if (pad_sz > r->n - r->off) return -1;
        if (vm_opt != NULL && ne >= 1u && tp != 2u) { /* Numeric attributes only (reject NC_CHAR!) */
            double v0 = nc3_read_elem_f64(r->b + r->off, tp);
            if (strcmp(aname, "scale_factor") == 0) {
                if (!scar_isfinite_f64(v0)) return -1;
                vm_opt->scale_factor = v0;
            } else if (strcmp(aname, "add_offset") == 0) {
                if (!scar_isfinite_f64(v0)) return -1;
                vm_opt->add_offset = v0;
            } else if (strcmp(aname, "missing_value") == 0 || strcmp(aname, "_FillValue") == 0) {
                vm_opt->has_missing = 1;
                vm_opt->missing_val = v0;
            }
        } else if (vm_opt != NULL && ne >= 1u && tp == 2u) {
            /* CF-Conventions string hints for vertical/latitude orientation */
            const uint8_t* sp = r->b + r->off;
            if (strcmp(aname, "positive") == 0) {
                if (nc3_ci_eq_trimmed(sp, raw_sz, "down")) {
                    vm_opt->cf_positive_down = 1;
                } else if (nc3_ci_eq_trimmed(sp, raw_sz, "up")) {
                    vm_opt->cf_north_up = 1;
                }
            } else if (strcmp(aname, "axis") == 0) {
                if (nc3_ci_eq_trimmed(sp, raw_sz, "y")) {
                    vm_opt->cf_north_up = 1;
                }
            } else if (strcmp(aname, "units") == 0) {
                if (nc3_ci_contains(sp, raw_sz, "degree_north") ||
                    nc3_ci_contains(sp, raw_sz, "degrees_north")) {
                    vm_opt->cf_north_up = 1;
                }
            } else if (strcmp(aname, "standard_name") == 0) {
                if (nc3_ci_eq_trimmed(sp, raw_sz, "latitude") ||
                    nc3_ci_eq_trimmed(sp, raw_sz, "grid_latitude") ||
                    nc3_ci_eq_trimmed(sp, raw_sz, "projection_y_coordinate")) {
                    vm_opt->cf_north_up = 1;
                }
            }
        }
        r->off += pad_sz;
    }
    return 0;
}

static int nc3_load_internal(
    const char* path,
    const char* var_name_opt,
    int nan_to_zero,
    ScarPhysicsTensorF32* out_tensor,
    char* out_selected_var_opt,
    size_t out_selected_var_cap
) {
    if (path == NULL || out_tensor == NULL) return -1;
    if (var_name_opt != NULL && var_name_opt[0] == '\0') return -1;
    memset(out_tensor, 0, sizeof(*out_tensor));
    if (out_selected_var_opt != NULL && out_selected_var_cap > 0u) {
        out_selected_var_opt[0] = '\0';
    }

    ScarMmapView mv;
    if (scar_mmap_open(path, 0, &mv) != 0) return -1;
    const uint8_t* b = (const uint8_t*)mv.base_ptr;
    size_t n = mv.byte_len;
    Nc3VarMeta* vars = NULL;
    char (*dim_names)[128] = NULL;
    int rc = -1;
    if (n < 16u || memcmp(b, "CDF", 3u) != 0 || (b[3] != 1u && b[3] != 2u)) goto done;

    Nc3Reader rd;
    rd.b = b;
    rd.n = n;
    rd.off = 4u;
    rd.is_64bit = (b[3] == 2u) ? 1 : 0;

    uint32_t numrecs = 0u;
    if (nc3_u32(&rd, &numrecs) != 0) goto done;

    /* Dimension list */
    uint32_t dtag = 0u, dcnt = 0u;
    uint32_t dim_lens[128];
    if (nc3_u32(&rd, &dtag) != 0 || nc3_u32(&rd, &dcnt) != 0) goto done;
    if (dtag == 0u) {
        if (dcnt != 0u) goto done;
    } else if (dtag != 10u || dcnt > 128u) {
        goto done;
    }
    if (dcnt > 0u) {
        dim_names = (char (*)[128])calloc((size_t)dcnt, sizeof(*dim_names));
        if (!dim_names) goto done;
    }
    for (uint32_t i = 0u; i < dcnt; ++i) {
        if (nc3_str(&rd, dim_names[i], sizeof(dim_names[i])) != 0 || nc3_u32(&rd, &dim_lens[i]) != 0) goto done;
    }

    /* Global attributes */
    if (nc3_parse_attrs(&rd, NULL) != 0) goto done;

    /* Variable list (heap-allocated to avoid 53 KiB stack frame: M3) */
    uint32_t vtag = 0u, vcnt = 0u;
    if (nc3_u32(&rd, &vtag) != 0 || nc3_u32(&rd, &vcnt) != 0) goto done;
    if (vtag != 11u || vcnt == 0u || vcnt > 256u) goto done;

    vars = (Nc3VarMeta*)calloc((size_t)vcnt, sizeof(Nc3VarMeta));
    if (!vars) goto done;

    uint32_t rec_var_cnt = 0u;
    int target_idx = -1;
    int best_is_data = 0;
    uint64_t best_numel = 0ULL;
    uint32_t best_ndims = 0u;
    for (uint32_t i = 0u; i < vcnt; ++i) {
        vars[i].scale_factor = 1.0;
        vars[i].add_offset = 0.0;
        if (nc3_str(&rd, vars[i].name, sizeof(vars[i].name)) != 0) goto done;
        if (nc3_u32(&rd, &vars[i].ndims) != 0 || vars[i].ndims > 8u) goto done;
        for (uint32_t d = 0u; d < vars[i].ndims; ++d) {
            if (nc3_u32(&rd, &vars[i].dimids[d]) != 0 || vars[i].dimids[d] >= dcnt) goto done;
        }
        if (nc3_parse_attrs(&rd, &vars[i]) != 0) goto done;
        if (nc3_u32(&rd, &vars[i].nc_type) != 0 || nc3_u32(&rd, &vars[i].vsize) != 0 || nc3_u64(&rd, &vars[i].begin) != 0) {
            goto done;
        }
        if (vars[i].ndims > 0u && dim_lens[vars[i].dimids[0]] == 0u) {
            vars[i].is_record = 1;
            ++rec_var_cnt;
        }
        if (var_name_opt != NULL) {
            if (strcmp(vars[i].name, var_name_opt) == 0) target_idx = (int)i;
        } else {
            /* Auto-select best 1D-4D numeric non-NC_CHAR variable (preferring data vars over 1D CF coords) */
            if (vars[i].ndims >= 1u && vars[i].ndims <= 4u && vars[i].nc_type != 2u &&
                nc3_type_bytes(vars[i].nc_type) > 0u &&
                !(vars[i].is_record && (numrecs == 0u || numrecs == 0xFFFFFFFFu))) {
                uint64_t cand_numel = 1ULL;
                int dims_ok = 1;
                for (uint32_t d = 0u; d < vars[i].ndims; ++d) {
                    uint64_t dl = (d == 0u && vars[i].is_record)
                                      ? (uint64_t)numrecs
                                      : (uint64_t)dim_lens[vars[i].dimids[d]];
                    if (dl == 0ULL || cand_numel > 0x7FFFFFFFULL / dl) {
                        dims_ok = 0;
                        break;
                    }
                    cand_numel *= dl;
                }
                if (dims_ok) {
                    int is_coord = (vars[i].ndims == 1u && dim_names != NULL &&
                                    strcmp(vars[i].name, dim_names[vars[i].dimids[0]]) == 0) ? 1 : 0;
                    int is_data = is_coord ? 0 : 1;
                    int better = 0;
                    if (target_idx < 0) {
                        better = 1;
                    } else if (is_data != best_is_data) {
                        better = (is_data > best_is_data);
                    } else if (cand_numel != best_numel) {
                        better = (cand_numel > best_numel);
                    } else if (vars[i].ndims != best_ndims) {
                        better = (vars[i].ndims > best_ndims);
                    }
                    if (better) {
                        target_idx = (int)i;
                        best_is_data = is_data;
                        best_numel = cand_numel;
                        best_ndims = vars[i].ndims;
                    }
                }
            }
        }
    }
    if (target_idx < 0) goto done;

    /* Compute exact NetCDF-3 record stride across ALL record variables */
    uint64_t recsize = 0ULL;
    for (uint32_t i = 0u; i < vcnt; ++i) {
        if (vars[i].is_record) {
            uint64_t vs = (rec_var_cnt == 1u) ? (uint64_t)vars[i].vsize : (((uint64_t)vars[i].vsize + 3ULL) & ~3ULL);
            if (scar_checked_add_u64(&recsize, vs) != 0) goto done;
        }
    }

    const Nc3VarMeta* tv = &vars[target_idx];
    if (tv->ndims == 0u || tv->ndims > 4u) goto done;
    if (tv->is_record && (numrecs == 0u || numrecs == 0xFFFFFFFFu)) goto done; /* H5: reject NC_UNLIMITED streaming sentinel */
    size_t esz = nc3_type_bytes(tv->nc_type);
    if (esz == 0u) goto done;

    uint64_t numel = 1ULL;
    uint64_t per_rec_elems = 1ULL;
    for (uint32_t d = 0u; d < tv->ndims; ++d) {
        uint64_t dl = (d == 0u && tv->is_record) ? (uint64_t)numrecs : (uint64_t)dim_lens[tv->dimids[d]];
        if (dl == 0ULL || numel > (uint64_t)UINT32_MAX / dl) goto done;
        out_tensor->shape[d] = dl;
        numel *= dl;
        if (d > 0u || !tv->is_record) per_rec_elems *= dl;
    }

    /* C2/H5/S3-BUG-02: Validate ALL 64-bit offsets and strides BEFORE malloc! */
    if (per_rec_elems > (uint64_t)n / (uint64_t)esz) goto done;
    uint64_t per_rec_bytes = per_rec_elems * (uint64_t)esz;
    if (tv->begin > (uint64_t)n || per_rec_bytes > (uint64_t)n - tv->begin) goto done;
    uint64_t n_rec_loops = tv->is_record ? (uint64_t)numrecs : 1ULL;
    if (tv->is_record && n_rec_loops > 1ULL) {
        if (recsize < per_rec_bytes) goto done;
        uint64_t avail = (uint64_t)n - tv->begin - per_rec_bytes;
        if (n_rec_loops - 1ULL > avail / recsize) goto done;
    }
#if SIZE_MAX < UINT64_MAX
    if (numel > (uint64_t)SIZE_MAX) goto done;
#endif
    size_t alloc_bytes = 0u;
    if (scar_checked_mul_sz((size_t)numel, sizeof(float), &alloc_bytes) != 0) goto done;

    float* arr = (float*)malloc(alloc_bytes);
    if (!arr) goto done;

    for (uint64_t r = 0ULL; r < n_rec_loops; ++r) {
        uint64_t rec_off = tv->begin + (tv->is_record ? (r * recsize) : 0ULL);
        const uint8_t* p = b + (size_t)rec_off;
        float* dst_r = arr + (size_t)(r * per_rec_elems);
        for (size_t j = 0u; j < (size_t)per_rec_elems; ++j) {
            double raw_v = nc3_read_elem_f64(p + j * esz, tv->nc_type);
            if (nc3_is_missing_f64(tv, raw_v)) {
                dst_r[j] = nan_to_zero ? 0.0f : (float)NAN;
            } else {
                float fv = (float)(raw_v * tv->scale_factor + tv->add_offset);
                dst_r[j] = scar_isfinite_f32(fv) ? fv : (nan_to_zero ? 0.0f : (float)NAN);
            }
        }
    }

    /* CF-Conventions vertical orientation: check 1D coordinate variable for row axis (dim[ndims-2]) */
    int nc_origin_lower = 0;
    if (tv->ndims >= 2u && dim_names != NULL) {
        uint32_t y_dim_id = tv->dimids[tv->ndims - 2u];
        uint64_t y_len = out_tensor->shape[tv->ndims - 2u];
        if (y_len >= 2ULL && y_dim_id < dcnt) {
            for (uint32_t k = 0u; k < vcnt; ++k) {
                const Nc3VarMeta* cv = &vars[k];
                if (cv->ndims != 1u || cv->dimids[0] != y_dim_id || cv->nc_type == 2u) continue;
                if (strcmp(cv->name, dim_names[y_dim_id]) != 0) continue;
                if (cv->cf_positive_down) break;
                if (!cv->cf_north_up && !nc3_is_canonical_y_name(cv->name)) break;
                size_t esz_c = nc3_type_bytes(cv->nc_type);
                if (esz_c == 0u) break;
                uint64_t stride_c = cv->is_record ? recsize : (uint64_t)esz_c;
                if (stride_c < (uint64_t)esz_c || cv->begin > (uint64_t)n ||
                    (uint64_t)esz_c > (uint64_t)n - cv->begin) {
                    break;
                }
                uint64_t avail_c = (uint64_t)n - cv->begin - (uint64_t)esz_c;
                if ((y_len - 1ULL) > avail_c / stride_c) break;
                double raw0 = nc3_read_elem_f64(b + (size_t)cv->begin, cv->nc_type);
                double raw1 = nc3_read_elem_f64(b + (size_t)(cv->begin + (y_len - 1ULL) * stride_c), cv->nc_type);
                if (!nc3_is_missing_f64(cv, raw0) && !nc3_is_missing_f64(cv, raw1)) {
                    double c0 = raw0 * cv->scale_factor + cv->add_offset;
                    double c1 = raw1 * cv->scale_factor + cv->add_offset;
                    if (scar_isfinite_f64(c0) && scar_isfinite_f64(c1) && c0 < c1) {
                        nc_origin_lower = 1;
                    }
                }
                break;
            }
        }
    }

    out_tensor->data = arr;
    out_tensor->ndim = tv->ndims;
    out_tensor->numel = (size_t)numel;
    out_tensor->origin_lower = nc_origin_lower;
    if (out_selected_var_opt != NULL && out_selected_var_cap > 0u) {
        snprintf(out_selected_var_opt, out_selected_var_cap, "%s", tv->name);
    }
    rc = 0;

done:
    if (rc != 0) memset(out_tensor, 0, sizeof(*out_tensor));
    free(dim_names);
    free(vars);
    scar_mmap_close(&mv);
    return rc;
}

int scar_io_load_netcdf3_var_f32(
    const char* path,
    const char* var_name,
    int nan_to_zero,
    ScarPhysicsTensorF32* out_tensor
) {
    if (var_name == NULL || var_name[0] == '\0') {
        if (out_tensor != NULL) memset(out_tensor, 0, sizeof(*out_tensor));
        return -1;
    }
    return nc3_load_internal(path, var_name, nan_to_zero, out_tensor, NULL, 0u);
}

/* ============================================================================
 * 3. EDF / EDF+C Loader (PhysioNet 64-Channel EEG) — C1 / H6 / S3-BUG-01 / 08
 * ============================================================================ */

static int edf_parse_f64(const uint8_t* p, size_t len, double* out_val) {
    char buf[64];
    if (len >= sizeof(buf)) len = sizeof(buf) - 1u;
    memcpy(buf, p, len);
    buf[len] = '\0';
    return parse_trimmed_f64_str(buf, out_val);
}

static int edf_parse_i64(const uint8_t* p, size_t len, int64_t* out_val) {
    char buf[64];
    if (len >= sizeof(buf)) len = sizeof(buf) - 1u;
    memcpy(buf, p, len);
    buf[len] = '\0';
    return parse_trimmed_i64_str(buf, out_val);
}

int scar_io_load_edf_f32(const char* path, uint32_t max_channels, ScarPhysicsTensorF32* out_tensor) {
    if (path == NULL || out_tensor == NULL || max_channels == 0u) return -1;
    memset(out_tensor, 0, sizeof(*out_tensor));

    ScarMmapView mv;
    if (scar_mmap_open(path, 0, &mv) != 0) return -1;
    const uint8_t* b = (const uint8_t*)mv.base_ptr;
    size_t n = mv.byte_len;
    int rc = -1;
    if (n < 256u) goto done;

    int64_t hdr_bytes_i = 0, n_records_i = 0, ns_i = 0;
    if (edf_parse_i64(b + 184u, 8u, &hdr_bytes_i) != 0 ||
        edf_parse_i64(b + 236u, 8u, &n_records_i) != 0 ||
        edf_parse_i64(b + 252u, 4u, &ns_i) != 0) {
        goto done;
    }
    if (ns_i <= 0 || ns_i > 512 || hdr_bytes_i <= 0 || (uint64_t)hdr_bytes_i > (uint64_t)n) goto done;
    size_t ns = (size_t)ns_i;
    size_t hdr_bytes = (size_t)hdr_bytes_i;
    if (hdr_bytes < 256u + 256u * ns) goto done;

    float gain[512];
    float off_v[512];
    size_t samps[512];
    size_t ch_byte_off[512];
    uint32_t sel_ch[512];
    uint32_t use_ch = 0u;
    size_t rec_stride = 0u;
    for (size_t i = 0u; i < ns; ++i) {
        const uint8_t* lbl = b + 256u + 16u * i;
        int is_annot = (memcmp(lbl, "EDF Annotations", 15u) == 0);

        int64_t s_i = 0;
        if (edf_parse_i64(b + 256u + 216u * ns + 8u * i, 8u, &s_i) != 0 || s_i <= 0) goto done;
        size_t si_sz = (size_t)s_i;
        size_t next_stride = 0u, next_bytes = 0u, off_bytes = 0u;
        if (scar_checked_add_sz(rec_stride, si_sz, &next_stride) != 0 ||
            scar_checked_mul_sz(next_stride, 2u, &next_bytes) != 0 ||
            scar_checked_mul_sz(rec_stride, 2u, &off_bytes) != 0) goto done;
        ch_byte_off[i] = off_bytes;
        samps[i] = si_sz;
        rec_stride = next_stride;

        if (!is_annot && use_ch < max_channels) {
            double pmin = 0.0, pmax = 0.0, dmin = 0.0, dmax = 0.0;
            if (edf_parse_f64(b + 256u + 104u * ns + 8u * i, 8u, &pmin) != 0 ||
                edf_parse_f64(b + 256u + 112u * ns + 8u * i, 8u, &pmax) != 0 ||
                edf_parse_f64(b + 256u + 120u * ns + 8u * i, 8u, &dmin) != 0 ||
                edf_parse_f64(b + 256u + 128u * ns + 8u * i, 8u, &dmax) != 0) {
                goto done;
            }
            double den = dmax - dmin;
            if (!(fabs(den) > 1e-12)) goto done; /* H6: fail closed on dmin == dmax! */
            double g = (pmax - pmin) / den;
            double ov = pmin - g * dmin;
            float gf = (float)g;
            float ovf = (float)ov;
            if (!scar_isfinite_f64(g) || !scar_isfinite_f64(ov) || !scar_isfinite_f32(gf) || !scar_isfinite_f32(ovf) ||
                !scar_isfinite_f32((float)(32768.0 * fabs(g) + fabs(ov)))) goto done;
            gain[use_ch] = gf;
            off_v[use_ch] = ovf;
            sel_ch[use_ch] = (uint32_t)i;
            ++use_ch;
        }
    }
    if (use_ch == 0u || rec_stride == 0u) goto done;
    size_t spr = samps[sel_ch[0]];
    if (spr == 0u) goto done;
    for (uint32_t c = 0u; c < use_ch; ++c) {
        if (samps[sel_ch[c]] != spr) goto done;
    }

    size_t rec_bytes = rec_stride * 2u;
    size_t data_avail = n - hdr_bytes;
    size_t n_records = 0u;
    if (n_records_i == -1) {
        /* Standard EDF spec: -1 means derive exact record count from file size */
        n_records = data_avail / rec_bytes;
        if (n_records == 0u) goto done;
    } else if (n_records_i > 0) {
        n_records = (size_t)n_records_i;
        if (n_records > data_avail / rec_bytes) goto done;
    } else {
        goto done;
    }

    size_t total_t = 0u, numel = 0u, alloc_bytes = 0u;
    if (scar_checked_mul_sz(n_records, spr, &total_t) != 0 ||
        scar_checked_mul_sz((size_t)use_ch, total_t, &numel) != 0 ||
        scar_checked_mul_sz(numel, sizeof(float), &alloc_bytes) != 0) {
        goto done;
    }

    float* arr = (float*)malloc(alloc_bytes);
    if (!arr) goto done;

    const uint8_t* data_ptr = b + hdr_bytes;
    for (size_t rec = 0u; rec < n_records; ++rec) {
        const uint8_t* rp = data_ptr + rec * rec_bytes;
        for (uint32_t c = 0u; c < use_ch; ++c) {
            const uint8_t* cp = rp + ch_byte_off[sel_ch[c]];
            float* dst_row = arr + (size_t)c * total_t + rec * spr;
            float g = gain[c], ov = off_v[c];
            for (size_t s = 0u; s < spr; ++s) {
                dst_row[s] = (float)scar_ld_le_i16(cp + s * 2u) * g + ov;
            }
        }
    }

    out_tensor->data = arr;
    out_tensor->ndim = 2u;
    out_tensor->shape[0] = use_ch;
    out_tensor->shape[1] = total_t;
    out_tensor->numel = numel;
    rc = 0;

done:
    scar_mmap_close(&mv);
    return rc;
}

/* ============================================================================
 * 4. WFDB Format 212 Loader (.hea + .dat + .atr) — H7 / S3-BUG-10
 * ============================================================================ */

int scar_io_load_wfdb212(const char* hea_path, const char* dat_path, const char* atr_path, ScarWfdbRecord* out_rec) {
    if (dat_path == NULL || out_rec == NULL) return -1;
    memset(out_rec, 0, sizeof(*out_rec));

    float gain0 = 200.0f, gain1 = 200.0f;
    float zero0 = 1024.0f, zero1 = 1024.0f;
    size_t expected_samples = 0u;
    if (hea_path != NULL) {
        FILE* fh = scar_fopen_regular_ro(hea_path);
        if (!fh) return -1; /* Fail closed when caller explicitly passes hea_path! */
        char line[256];
        int sig_idx = -1;
        int parsed_sigs = 0;
        while (fgets(line, sizeof(line), fh)) {
            if (line[0] == '#' || line[0] == '\n' || line[0] == '\r') continue;
            if (sig_idx < 0) {
                /* Record header line: <rec_name> <n_sig> [<fs> [<n_samples>]] */
                char rname[64];
                int n_sig = 0;
                double fs_v = 0.0;
                long long nsamp = 0;
                int nf = sscanf(line, "%63s %d %lf %lld", rname, &n_sig, &fs_v, &nsamp);
                if (nf < 2 || n_sig != 2) { fclose(fh); return -1; }
                if (nf >= 4 && nsamp > 0) expected_samples = (size_t)nsamp;
            } else if (sig_idx < 2) {
                char fn[64], gtok[64];
                int fmt = 0, bits = 11, z = 1024;
                if (sscanf(line, "%63s %d %63s %d %d", fn, &fmt, gtok, &bits, &z) < 5 || fmt != 212) {
                    fclose(fh);
                    return -1;
                }
                char* gep = NULL;
                double gd = strtod(gtok, &gep);
                float gf = (float)gd;
                if (gep == gtok || !scar_isfinite_f64(gd) || gd <= 0.0 ||
                    !scar_isfinite_f32(gf) || !(gf > 0.0f) || !scar_isfinite_f32(1.0f / gf)) {
                    fclose(fh);
                    return -1;
                }
                /* Optional WFDB gain(baseline)/units syntax */
                if (*gep == '(') {
                    char* bep = NULL;
                    long zb = strtol(gep + 1, &bep, 10);
                    if (bep != gep + 1 && *bep == ')') z = (int)zb;
                }
                if (sig_idx == 0) { gain0 = gf; zero0 = (float)z; }
                else { gain1 = gf; zero1 = (float)z; }
                ++parsed_sigs;
            }
            ++sig_idx;
        }
        fclose(fh);
        if (parsed_sigs < 2) return -1;
    }

    ScarMmapView mv_dat;
    if (scar_mmap_open(dat_path, 0, &mv_dat) != 0) return -1;
    if (mv_dat.byte_len == 0u || (mv_dat.byte_len % 3u) != 0u) {
        scar_mmap_close(&mv_dat);
        return -1;
    }
    size_t n_triplets = mv_dat.byte_len / 3u;
    if (expected_samples > 0u && n_triplets < expected_samples) {
        scar_mmap_close(&mv_dat);
        return -1;
    }
    if (expected_samples > 0u && expected_samples < n_triplets) {
        n_triplets = expected_samples;
    }
    size_t sig_bytes = 0u;
    if (scar_checked_mul_sz(n_triplets, sizeof(float), &sig_bytes) != 0) {
        scar_mmap_close(&mv_dat);
        return -1;
    }
    float* mlii = (float*)malloc(sig_bytes);
    float* v1   = (float*)malloc(sig_bytes);
    if (!mlii || !v1) {
        free(mlii); free(v1);
        scar_mmap_close(&mv_dat);
        return -1;
    }
    const uint8_t* db = (const uint8_t*)mv_dat.base_ptr;
    float inv_g0 = 1.0f / gain0;
    float inv_g1 = 1.0f / gain1;
    for (size_t i = 0u; i < n_triplets; ++i) {
        uint8_t b0 = db[i * 3u + 0u];
        uint8_t b1 = db[i * 3u + 1u];
        uint8_t b2 = db[i * 3u + 2u];
        int32_t s0 = (int32_t)b0 | (((int32_t)(b1 & 0x0Fu)) << 8);
        int32_t s1 = (int32_t)b2 | (((int32_t)(b1 & 0xF0u)) << 4);
        if (s0 >= 2048) s0 -= 4096;
        if (s1 >= 2048) s1 -= 4096;
        /* WFDB 12-bit -2048 (0x800) invalid-sample sentinel mapped cleanly to 0.0f */
        mlii[i] = (s0 == -2048) ? 0.0f : (((float)s0 - zero0) * inv_g0);
        v1[i]   = (s1 == -2048) ? 0.0f : (((float)s1 - zero1) * inv_g1);
    }
    scar_mmap_close(&mv_dat);

    out_rec->mlii = mlii;
    out_rec->v1 = v1;
    out_rec->num_samples = n_triplets;

    if (atr_path != NULL) {
        ScarMmapView mv_atr;
        if (scar_mmap_open(atr_path, 0, &mv_atr) != 0) {
            scar_wfdb_record_free(out_rec);
            return -1;
        }
        if ((mv_atr.byte_len & 1u) != 0u) {
            scar_mmap_close(&mv_atr);
            scar_wfdb_record_free(out_rec);
            return -1;
        }
        size_t n_u16 = mv_atr.byte_len / 2u;
        size_t beats_cap = 0u, beats_bytes = 0u;
        if (scar_checked_add_sz(n_u16, 1u, &beats_cap) != 0 ||
            scar_checked_mul_sz(beats_cap, sizeof(ScarWfdbBeat), &beats_bytes) != 0) {
            scar_mmap_close(&mv_atr);
            scar_wfdb_record_free(out_rec);
            return -1;
        }
        const uint8_t* ab = (const uint8_t*)mv_atr.base_ptr;
        ScarWfdbBeat* beats = (ScarWfdbBeat*)malloc(beats_bytes);
        if (!beats) {
            scar_mmap_close(&mv_atr);
            scar_wfdb_record_free(out_rec);
            return -1;
        }
        size_t bcnt = 0u;
        int64_t t_cur = 0; /* 64-bit accumulator defeats signed 32-bit overflow UB (H7/S3-BUG-10)! */
        int atr_ok = 1;
        size_t i = 0u;
        while (i < n_u16) {
            uint16_t w = scar_ld_le16(ab + i * 2u);
            ++i;
            if (w == 0u) break;
            uint32_t code = (uint32_t)(w >> 10);
            uint32_t dt   = (uint32_t)(w & 0x3FFu);
            if (code == 59u) {
                if (dt != 0u || n_u16 - i < 2u) { atr_ok = 0; break; }
                uint16_t hi16 = scar_ld_le16(ab + i * 2u);
                uint16_t lo16 = scar_ld_le16(ab + (i + 1u) * 2u);
                i += 2u;
                int32_t skip_v = (int32_t)(((uint32_t)hi16 << 16) | (uint32_t)lo16);
                t_cur += (int64_t)skip_v;
                if (t_cur < 0 || t_cur > (int64_t)INT32_MAX) { atr_ok = 0; break; }
                continue;
            }
            if (code == 60u || code == 61u || code == 62u) continue;
            if (code == 63u) {
                size_t aux_words = (size_t)((dt + 1u) >> 1);
                if (aux_words > n_u16 - i) { atr_ok = 0; break; }
                i += aux_words;
                continue;
            }
            t_cur += (int64_t)dt;
            if (t_cur < 0 || t_cur > (int64_t)INT32_MAX || (uint64_t)t_cur >= (uint64_t)n_triplets) {
                atr_ok = 0;
                break;
            }
            if (code == 1u || code == 5u) {
                beats[bcnt].sample_idx = (int32_t)t_cur;
                beats[bcnt].beat_code = (int32_t)code;
                ++bcnt;
            }
        }
        scar_mmap_close(&mv_atr);
        if (!atr_ok) {
            free(beats);
            scar_wfdb_record_free(out_rec);
            return -1;
        }
        out_rec->beats = beats;
        out_rec->num_beats = bcnt;
    }
    return 0;
}

/* ============================================================================
 * 5. GeoCSV (IRIS Tohoku), LIGO .txt.gz & NASA Shuttle .zip — H8 / H9 / M4 / M5
 * ============================================================================ */

static int geocsv_match_axis_sid(const char* line) {
    /* Match channel token at end of SID (e.g. "# SID: IU_ANMO_00_BHZ") */
    const char* p = line + 6;
    while (*p == ' ' || *p == '\t') ++p;
    size_t len = strlen(p);
    while (len > 0u && (p[len - 1u] == '\n' || p[len - 1u] == '\r' || p[len - 1u] == ' ' || p[len - 1u] == '\t')) {
        --len;
    }
    if (len < 3u) return -1;
    const char* tail = p + len - 3u;
    if (len > 3u && tail[-1] != '_' && tail[-1] != '.' && tail[-1] != ' ' && tail[-1] != ':') return -1;
    if (memcmp(tail, "BHZ", 3u) == 0) return 0;
    if (memcmp(tail, "BH1", 3u) == 0) return 1;
    if (memcmp(tail, "BH2", 3u) == 0) return 2;
    return -1;
}

int scar_io_load_geocsv_3axis_f32(
    const char* path,
    uint32_t max_per_axis,
    uint32_t baseline_samples,
    ScarPhysicsTensorF32* out_tensor
) {
    if (path == NULL || out_tensor == NULL || max_per_axis == 0u) return -1;
    memset(out_tensor, 0, sizeof(*out_tensor));

    size_t numel = 0u, alloc_bytes = 0u;
    if (scar_checked_mul_sz(3u, (size_t)max_per_axis, &numel) != 0 ||
        scar_checked_mul_sz(numel, sizeof(float), &alloc_bytes) != 0) {
        return -1;
    }

    FILE* f = scar_fopen_regular_ro(path);
    if (!f) return -1;

    float* arr = (float*)calloc(numel, sizeof(float));
    if (!arr) {
        fclose(f);
        return -1;
    }
    size_t counts[3] = {0u, 0u, 0u}; /* 0=BHZ, 1=BH1, 2=BH2 */
    int cur_ax = -1;
    char line[512];
    while (fgets(line, sizeof(line), f)) {
        /* M4/S3-BUG-11: If line exceeded 511 bytes, drain remainder through '\n' so tails never masquerade as data! */
        size_t llen = strlen(line);
        if (llen == sizeof(line) - 1u && line[llen - 1u] != '\n') {
            int ch;
            while ((ch = fgetc(f)) != EOF && ch != '\n') {}
        }
        if (strncmp(line, "# SID:", 6u) == 0) {
            cur_ax = geocsv_match_axis_sid(line);
            continue;
        }
        if (line[0] == '#' || line[0] == '\n' || line[0] == '\r' || strncmp(line, "Time", 4u) == 0) {
            continue;
        }
        if (cur_ax >= 0 && counts[cur_ax] < (size_t)max_per_axis) {
            char* comma = strchr(line, ',');
            if (comma) {
                char* endp = NULL;
                double dval = strtod(comma + 1, &endp);
                float fval = (float)dval;
                if (endp == comma + 1 || !scar_isfinite_f64(dval) || !scar_isfinite_f32(fval)) {
                    fclose(f);
                    free(arr);
                    return -1; /* H8/R3/S3-BUG-11: reject NaN/Inf/f32-overflow/garbage (prevents qsort UB!) */
                }
                arr[(size_t)cur_ax * (size_t)max_per_axis + counts[cur_ax]++] = fval;
            }
        }
    }
    fclose(f);

    if (counts[0] < (size_t)max_per_axis || counts[1] < (size_t)max_per_axis || counts[2] < (size_t)max_per_axis) {
        free(arr);
        return -1;
    }

    if (baseline_samples > 0u) {
        size_t bs = (baseline_samples < max_per_axis) ? (size_t)baseline_samples : (size_t)max_per_axis;
        double* tmp = (double*)malloc(bs * sizeof(double));
        if (!tmp) {
            free(arr);
            return -1; /* Fail closed on baseline OOM */
        }
        for (int ax = 0; ax < 3; ++ax) {
            float* row = arr + (size_t)ax * (size_t)max_per_axis;
            for (size_t i = 0u; i < bs; ++i) tmp[i] = (double)row[i];
            qsort(tmp, bs, sizeof(double), scar_cmp_f64_asc);
            double med = (bs & 1u) ? tmp[bs >> 1] : (0.5 * tmp[(bs >> 1) - 1u] + 0.5 * tmp[bs >> 1]);
            if (!scar_isfinite_f64(med)) { free(tmp); free(arr); return -1; }
            for (size_t i = 0u; i < (size_t)max_per_axis; ++i) {
                float diff = (float)((double)row[i] - med);
                if (!scar_isfinite_f32(diff)) { free(tmp); free(arr); return -1; }
                row[i] = diff;
            }
        }
        free(tmp);
    }

    out_tensor->data = arr;
    out_tensor->ndim = 2u;
    out_tensor->shape[0] = 3u;
    out_tensor->shape[1] = max_per_axis;
    out_tensor->numel = numel;
    return 0;
}

int scar_io_load_ligo_gz_f64(const char* gz_path, double** out_samples, size_t* out_count) {
    if (gz_path == NULL || out_samples == NULL || out_count == NULL) return -1;
    uint8_t* txt = NULL;
    size_t txt_len = 0u;
    if (scar_gzip_decompress_file(gz_path, &txt, &txt_len, 64u * 1024u * 1024u) != 0) return -1;
    /* M5: reject embedded NUL truncation */
    if (memchr(txt, '\0', txt_len) != NULL) { free(txt); return -1; }

    uint8_t* txt_z = (uint8_t*)realloc(txt, txt_len + 1u);
    if (!txt_z) { free(txt); return -1; }
    txt = txt_z;
    txt[txt_len] = '\0';

    size_t cap = 131072u;
    size_t cnt = 0u;
    double* arr = (double*)malloc(cap * sizeof(double));
    if (!arr) { free(txt); return -1; }

    char* p = (char*)txt;
    while (*p != '\0') {
        while (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n') ++p;
        if (*p == '\0') break;
        if (*p == '#') {
            while (*p != '\0' && *p != '\n') ++p;
            continue;
        }
        char* endp = NULL;
        double v = strtod(p, &endp);
        if (endp == p) {
            while (*p != '\0' && *p != '\n') ++p;
            continue;
        }
        if (!scar_isfinite_f64(v)) { free(arr); free(txt); return -1; }
        if (cnt == cap) {
            size_t new_cap = 0u, new_bytes = 0u;
            if (scar_checked_mul_sz(cap, 2u, &new_cap) != 0 ||
                scar_checked_mul_sz(new_cap, sizeof(double), &new_bytes) != 0) {
                free(arr); free(txt); return -1;
            }
            cap = new_cap;
            double* na = (double*)realloc(arr, new_bytes);
            if (!na) { free(arr); free(txt); return -1; }
            arr = na;
        }
        arr[cnt++] = v;
        p = endp;
    }
    free(txt);
    if (cnt == 0u) {
        free(arr);
        return -1;
    }
    *out_samples = arr;
    *out_count = cnt;
    return 0;
}

int scar_io_load_shuttle_zip(const char* zip_path, ScarShuttleDataset* out_ds) {
    if (zip_path == NULL || out_ds == NULL) return -1;
    memset(out_ds, 0, sizeof(*out_ds));

    uint8_t* raw = NULL;
    size_t raw_len = 0u;
    if (scar_zip_extract_member_file(zip_path, "tst", &raw, &raw_len, 16u * 1024u * 1024u) != 0) {
        return -1;
    }
    if (memchr(raw, '\0', raw_len) != NULL) { free(raw); return -1; }
    uint8_t* rz = (uint8_t*)realloc(raw, raw_len + 1u);
    if (!rz) { free(raw); return -1; }
    raw = rz;
    raw[raw_len] = '\0';

    size_t cap = 16384u;
    size_t nrows = 0u;
    float* feat9 = (float*)malloc(cap * 9u * sizeof(float));
    int32_t* lbl = (int32_t*)malloc(cap * sizeof(int32_t));
    if (!feat9 || !lbl) {
        free(feat9); free(lbl); free(raw);
        return -1;
    }

    char* p = (char*)raw;
    while (*p != '\0') {
        while (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n') ++p;
        if (*p == '\0') break;
        double vals[10];
        int ok = 1;
        for (int k = 0; k < 10; ++k) {
            char* ep = NULL;
            vals[k] = strtod(p, &ep);
            if (ep == p || !scar_isfinite_f64(vals[k])) { ok = 0; break; }
            p = ep;
        }
        while (*p != '\0' && *p != '\n') ++p;
        /* H9: verify label fits int32_t before llround! */
        if (!ok || vals[9] < (double)INT32_MIN || vals[9] > (double)INT32_MAX) continue;
        if (nrows == cap) {
            size_t new_cap = 0u, feat_bytes = 0u, lbl_bytes = 0u;
            if (scar_checked_mul_sz(cap, 2u, &new_cap) != 0 ||
                scar_checked_mul3_sz(new_cap, 9u, sizeof(float), &feat_bytes) != 0 ||
                scar_checked_mul_sz(new_cap, sizeof(int32_t), &lbl_bytes) != 0) {
                free(feat9); free(lbl); free(raw); return -1;
            }
            cap = new_cap;
            float* nf = (float*)realloc(feat9, feat_bytes);
            int32_t* nl = (int32_t*)realloc(lbl, lbl_bytes);
            if (!nf || !nl) { free(nf ? nf : feat9); free(nl ? nl : lbl); free(raw); return -1; }
            feat9 = nf; lbl = nl;
        }
        for (int k = 0; k < 9; ++k) feat9[nrows * 9u + (size_t)k] = scar_clamp_f64_to_f32(vals[k]);
        lbl[nrows] = (int32_t)llround(vals[9]);
        ++nrows;
    }
    free(raw);
    if (nrows == 0u) {
        free(feat9); free(lbl);
        return -1;
    }
    out_ds->feat9 = feat9;
    out_ds->labels = lbl;
    out_ds->num_rows = nrows;
    return 0;
}

/* ============================================================================
 * 6. Fail-Closed Pure C11 NPY (v1.0/v2.0/v3.0) Loader, Magic Format Detector &
 *    Single-Source FP64 Scientific Error Metrics Evaluator
 * ============================================================================ */

static inline void npy_skip_ws(const char* s, size_t len, size_t* io_pos) {
    while (*io_pos < len) {
        char ch = s[*io_pos];
        if (ch == ' ' || ch == '\t' || ch == '\r' || ch == '\n') {
            (*io_pos)++;
        } else {
            break;
        }
    }
}

static int npy_parse_quoted_str(
    const char* s,
    size_t len,
    size_t* io_pos,
    char* out,
    size_t out_cap
) {
    if (s == NULL || io_pos == NULL || out == NULL || out_cap < 2u || *io_pos >= len) return -1;
    char q = s[*io_pos];
    if (q != '\'' && q != '"') return -1;
    (*io_pos)++;
    size_t o = 0u;
    while (*io_pos < len) {
        char ch = s[*io_pos];
        if (ch == '\\') return -1; /* Reject escapes in dtype/key literals */
        if (ch == q) {
            (*io_pos)++;
            out[o] = '\0';
            return 0;
        }
        if (o + 1u >= out_cap) return -1;
        out[o++] = ch;
        (*io_pos)++;
    }
    return -1;
}

static int npy_parse_shape_tuple(
    const char* s,
    size_t len,
    size_t* io_pos,
    uint64_t out_shape[4],
    uint32_t* out_ndim
) {
    if (*io_pos >= len || s[*io_pos] != '(') return -1;
    (*io_pos)++;
    npy_skip_ws(s, len, io_pos);
    if (*io_pos >= len || s[*io_pos] == ')') return -1; /* Reject empty 0D scalar () */

    uint32_t nd = 0u;
    int saw_comma = 0;
    for (;;) {
        npy_skip_ws(s, len, io_pos);
        if (*io_pos >= len) return -1;
        if (s[*io_pos] == ')') {
            (*io_pos)++;
            break;
        }
        if (nd >= 4u) return -1;
        if (s[*io_pos] < '0' || s[*io_pos] > '9') return -1;
        uint64_t val = 0ULL;
        while (*io_pos < len && s[*io_pos] >= '0' && s[*io_pos] <= '9') {
            uint64_t digit = (uint64_t)(s[*io_pos] - '0');
            if (val > (0x7FFFFFFFULL - digit) / 10ULL) return -1;
            val = val * 10ULL + digit;
            (*io_pos)++;
        }
        if (*io_pos < len && (s[*io_pos] == 'L' || s[*io_pos] == 'l')) {
            (*io_pos)++; /* Accept legacy Python-2 integer suffix in archived .npy headers */
        }
        if (val == 0ULL || val > 0x7FFFFFFFULL) return -1;
        out_shape[nd++] = val;
        npy_skip_ws(s, len, io_pos);
        if (*io_pos >= len) return -1;
        if (s[*io_pos] == ',') {
            saw_comma = 1;
            (*io_pos)++;
            continue;
        }
        if (s[*io_pos] == ')') {
            (*io_pos)++;
            break;
        }
        return -1;
    }
    if (nd == 0u) return -1;
    if (nd == 1u && !saw_comma) return -1; /* Require 1-tuple syntax (N,), reject scalar (N) */
    *out_ndim = nd;
    return 0;
}

typedef enum {
    NPY_DTYPE_B1 = 1,
    NPY_DTYPE_I1 = 2,
    NPY_DTYPE_U1 = 3,
    NPY_DTYPE_I2 = 4,
    NPY_DTYPE_U2 = 5,
    NPY_DTYPE_I4 = 6,
    NPY_DTYPE_U4 = 7,
    NPY_DTYPE_I8 = 8,
    NPY_DTYPE_U8 = 9,
    NPY_DTYPE_F2 = 10,
    NPY_DTYPE_F4 = 11,
    NPY_DTYPE_F8 = 12
} NpyDtypeKind;

static int npy_parse_descr(
    const char* descr,
    NpyDtypeKind* out_kind,
    size_t* out_elem_bytes,
    int* out_big_endian
) {
    if (descr == NULL || out_kind == NULL || out_elem_bytes == NULL || out_big_endian == NULL) return -1;
    size_t dlen = strlen(descr);
    if (dlen != 3u) return -1;

    char bo = descr[0];
    char tc = descr[1];
    char sz = descr[2];
    int big_endian = 0;
    if (bo == '<') {
        big_endian = 0;
    } else if (bo == '>') {
        big_endian = 1;
    } else if (bo == '=') {
        uint16_t one = 1u;
        big_endian = (((const uint8_t*)&one)[0] == 0u) ? 1 : 0;
    } else if (bo == '|') {
        big_endian = 0;
    } else {
        return -1;
    }

    NpyDtypeKind kind;
    size_t eb = 0u;
    if (tc == 'b' && sz == '1')      { kind = NPY_DTYPE_B1; eb = 1u; }
    else if (tc == 'i' && sz == '1') { kind = NPY_DTYPE_I1; eb = 1u; }
    else if (tc == 'u' && sz == '1') { kind = NPY_DTYPE_U1; eb = 1u; }
    else if (tc == 'i' && sz == '2') { kind = NPY_DTYPE_I2; eb = 2u; }
    else if (tc == 'u' && sz == '2') { kind = NPY_DTYPE_U2; eb = 2u; }
    else if (tc == 'i' && sz == '4') { kind = NPY_DTYPE_I4; eb = 4u; }
    else if (tc == 'u' && sz == '4') { kind = NPY_DTYPE_U4; eb = 4u; }
    else if (tc == 'i' && sz == '8') { kind = NPY_DTYPE_I8; eb = 8u; }
    else if (tc == 'u' && sz == '8') { kind = NPY_DTYPE_U8; eb = 8u; }
    else if (tc == 'f' && sz == '2') { kind = NPY_DTYPE_F2; eb = 2u; }
    else if (tc == 'f' && sz == '4') { kind = NPY_DTYPE_F4; eb = 4u; }
    else if (tc == 'f' && sz == '8') { kind = NPY_DTYPE_F8; eb = 8u; }
    else return -1;

    /* '|' byte-order is valid ONLY for single-byte dtypes */
    if (bo == '|' && eb != 1u) return -1;

    *out_kind = kind;
    *out_elem_bytes = eb;
    *out_big_endian = big_endian;
    return 0;
}

int scar_io_load_npy_f32(const char* path, int nan_to_zero, ScarPhysicsTensorF32* out_tensor) {
    if (path == NULL || out_tensor == NULL) return -1;
    memset(out_tensor, 0, sizeof(*out_tensor));

    ScarMmapView mv;
    if (scar_mmap_open(path, 0, &mv) != 0) return -1;
    const uint8_t* b = (const uint8_t*)mv.base_ptr;
    size_t n = mv.byte_len;
    int rc = -1;

    if (n < 10u || memcmp(b, "\x93NUMPY", 6u) != 0) goto done;
    uint8_t ver_major = b[6];
    uint8_t ver_minor = b[7];
    if (ver_minor != 0u) goto done;

    size_t hdr_off = 0u;
    size_t hdr_len = 0u;
    if (ver_major == 1u) {
        hdr_off = 10u;
        hdr_len = (size_t)scar_ld_le16(b + 8u);
    } else if (ver_major == 2u || ver_major == 3u) {
        if (n < 12u) goto done;
        hdr_off = 12u;
        hdr_len = (size_t)scar_ld_le32(b + 8u);
    } else {
        goto done;
    }

    if (hdr_len == 0u || hdr_len > 65536u ||
        !scar_range_in_bounds_u64((uint64_t)hdr_off, (uint64_t)hdr_len, (uint64_t)n)) {
        goto done;
    }

    const char* hdr = (const char*)(b + hdr_off);
    if (hdr[hdr_len - 1u] != '\n') goto done;
    for (size_t i = 0u; i < hdr_len; ++i) {
        if (hdr[i] == '\0') goto done;
    }

    size_t pos = 0u;
    npy_skip_ws(hdr, hdr_len, &pos);
    if (pos >= hdr_len || hdr[pos] != '{') goto done;
    pos++;

    unsigned seen_mask = 0u;
    char descr_buf[32];
    descr_buf[0] = '\0';
    int fortran_order = 0;
    uint64_t shape_tmp[4] = {0ULL, 0ULL, 0ULL, 0ULL};
    uint32_t ndim = 0u;

    for (;;) {
        npy_skip_ws(hdr, hdr_len, &pos);
        if (pos >= hdr_len) goto done;
        if (hdr[pos] == '}') {
            pos++;
            break;
        }
        char key[32];
        if (npy_parse_quoted_str(hdr, hdr_len, &pos, key, sizeof(key)) != 0) goto done;
        npy_skip_ws(hdr, hdr_len, &pos);
        if (pos >= hdr_len || hdr[pos] != ':') goto done;
        pos++;
        npy_skip_ws(hdr, hdr_len, &pos);

        if (strcmp(key, "descr") == 0) {
            if ((seen_mask & 1u) != 0u) goto done;
            if (npy_parse_quoted_str(hdr, hdr_len, &pos, descr_buf, sizeof(descr_buf)) != 0) goto done;
            seen_mask |= 1u;
        } else if (strcmp(key, "fortran_order") == 0) {
            if ((seen_mask & 2u) != 0u) goto done;
            if (pos + 5u <= hdr_len && memcmp(hdr + pos, "False", 5u) == 0) {
                fortran_order = 0;
                pos += 5u;
            } else if (pos + 4u <= hdr_len && memcmp(hdr + pos, "True", 4u) == 0) {
                fortran_order = 1;
                pos += 4u;
            } else {
                goto done;
            }
            /* Reject trailing identifier chars like FalseX */
            if (pos < hdr_len && (isalnum((unsigned char)hdr[pos]) || hdr[pos] == '_')) goto done;
            seen_mask |= 2u;
        } else if (strcmp(key, "shape") == 0) {
            if ((seen_mask & 4u) != 0u) goto done;
            if (npy_parse_shape_tuple(hdr, hdr_len, &pos, shape_tmp, &ndim) != 0) goto done;
            seen_mask |= 4u;
        } else {
            goto done;
        }

        npy_skip_ws(hdr, hdr_len, &pos);
        if (pos >= hdr_len) goto done;
        if (hdr[pos] == ',') {
            pos++;
            continue;
        }
        if (hdr[pos] == '}') {
            pos++;
            break;
        }
        goto done;
    }

    if (seen_mask != 7u) goto done;

    /* Reject any non-whitespace garbage between '}' and final '\n' */
    while (pos + 1u < hdr_len) {
        char ch = hdr[pos];
        if (ch == ' ' || ch == '\t') {
            pos++;
        } else if (ch == '\r' && pos + 2u == hdr_len) {
            pos++;
        } else {
            goto done;
        }
    }
    if (pos + 1u != hdr_len || hdr[pos] != '\n') goto done;

    NpyDtypeKind kind = NPY_DTYPE_F4;
    size_t elem_bytes = 0u;
    int big_endian = 0;
    if (npy_parse_descr(descr_buf, &kind, &elem_bytes, &big_endian) != 0) goto done;

    uint32_t axes_gt_1 = 0u;
    uint64_t numel64 = 1ULL;
    for (uint32_t d = 0u; d < ndim; ++d) {
        if (shape_tmp[d] > 1ULL) axes_gt_1++;
        if (shape_tmp[d] == 0ULL || numel64 > 0x7FFFFFFFULL / shape_tmp[d]) goto done;
        numel64 *= shape_tmp[d];
    }
    /* Fortran order is bit-identical to C order iff at most 1 axis has extent > 1 */
    if (fortran_order && axes_gt_1 > 1u) goto done;

    size_t data_off = hdr_off + hdr_len;
    size_t data_bytes = 0u;
    size_t alloc_bytes = 0u;
#if SIZE_MAX < UINT64_MAX
    if (numel64 > (uint64_t)SIZE_MAX) goto done;
#endif
    size_t numel = (size_t)numel64;
    if (scar_checked_mul_sz(numel, sizeof(float), &alloc_bytes) != 0) goto done;
    if (scar_checked_mul_sz(numel, elem_bytes, &data_bytes) != 0) goto done;
    if (data_off > n || (n - data_off) != data_bytes) goto done;

    float* arr = (float*)malloc(alloc_bytes);
    if (!arr) goto done;

    const uint8_t* p = b + data_off;
    for (size_t i = 0u; i < numel; ++i) {
        const uint8_t* ep = p + i * elem_bytes;
        switch (kind) {
            case NPY_DTYPE_B1:
                arr[i] = (ep[0] != 0u) ? 1.0f : 0.0f;
                break;
            case NPY_DTYPE_I1: {
                int8_t v = 0;
                memcpy(&v, ep, 1u);
                arr[i] = (float)v;
                break;
            }
            case NPY_DTYPE_U1:
                arr[i] = (float)ep[0];
                break;
            case NPY_DTYPE_I2:
                arr[i] = (float)(big_endian ? scar_ld_be_i16(ep) : scar_ld_le_i16(ep));
                break;
            case NPY_DTYPE_U2: {
                uint16_t u = big_endian ? scar_ld_be16(ep) : scar_ld_le16(ep);
                arr[i] = (float)u;
                break;
            }
            case NPY_DTYPE_I4:
                arr[i] = (float)(big_endian ? scar_ld_be_i32(ep) : scar_ld_le_i32(ep));
                break;
            case NPY_DTYPE_U4: {
                uint32_t u = big_endian ? scar_ld_be32(ep) : scar_ld_le32(ep);
                arr[i] = (float)u;
                break;
            }
            case NPY_DTYPE_I8:
                arr[i] = (float)(big_endian ? scar_ld_be_i64(ep) : scar_ld_le_i64(ep));
                break;
            case NPY_DTYPE_U8: {
                uint64_t u = big_endian ? scar_ld_be64(ep) : scar_ld_le64(ep);
                arr[i] = (float)u;
                break;
            }
            case NPY_DTYPE_F2: {
                uint16_t u = big_endian ? scar_ld_be16(ep) : scar_ld_le16(ep);
                float fv = scar_f16_bits_to_f32(u);
                if (nan_to_zero && !scar_isfinite_f32(fv)) fv = 0.0f;
                arr[i] = fv;
                break;
            }
            case NPY_DTYPE_F4: {
                /* Law 7: transport raw uint32 bits directly so -0.0f, +-Inf, qNaN & sNaN survive 0-ULP */
                uint32_t u = big_endian ? scar_ld_be32(ep) : scar_ld_le32(ep);
                if (nan_to_zero && ((u & 0x7F800000u) == 0x7F800000u)) {
                    u = 0u;
                }
                scar_st_u32(&arr[i], u);
                break;
            }
            case NPY_DTYPE_F8: {
                uint64_t u = big_endian ? scar_ld_be64(ep) : scar_ld_le64(ep);
                double dv = scar_bits_to_f64(u);
                if (!scar_isfinite_f64(dv)) {
                    if (nan_to_zero) {
                        arr[i] = 0.0f;
                    } else if (scar_isnan_f64(dv)) {
                        arr[i] = (float)NAN;
                    } else {
                        arr[i] = (dv < 0.0) ? -(float)INFINITY : (float)INFINITY;
                    }
                } else if (dv == 0.0) {
                    uint32_t zbits = ((u >> 63) != 0ULL) ? SCAR_IEEE_F32_NEG_ZERO_BITS : 0u;
                    scar_st_u32(&arr[i], zbits);
                } else {
                    arr[i] = scar_clamp_f64_to_f32(dv);
                }
                break;
            }
        }
    }

    for (uint32_t d = 0u; d < ndim; ++d) out_tensor->shape[d] = shape_tmp[d];
    out_tensor->data = arr;
    out_tensor->ndim = ndim;
    out_tensor->numel = numel;
    rc = 0;

done:
    if (rc != 0) memset(out_tensor, 0, sizeof(*out_tensor));
    scar_mmap_close(&mv);
    return rc;
}

ScarSciFileFormat scar_io_detect_scientific_format_bytes(const uint8_t* buf, size_t len) {
    if (buf == NULL || len == 0u) return SCAR_SCI_FMT_UNKNOWN;
    if (len >= 6u && memcmp(buf, "\x93NUMPY", 6u) == 0) {
        return SCAR_SCI_FMT_NPY;
    }
    if (len >= 9u && memcmp(buf, "SIMPLE  =", 9u) == 0) {
        return SCAR_SCI_FMT_FITS;
    }
    if (len >= 4u && memcmp(buf, "CDF", 3u) == 0 && (buf[3] == 1u || buf[3] == 2u)) {
        return SCAR_SCI_FMT_NETCDF3;
    }
    if ((len >= 8u && memcmp(buf, "\x89HDF\r\n\x1a\n", 8u) == 0) ||
        (len >= 4u && memcmp(buf, "CDF\x05", 4u) == 0)) {
        return SCAR_SCI_FMT_UNSUPPORTED_HDF5;
    }
    return SCAR_SCI_FMT_UNKNOWN;
}

const char* scar_io_scientific_format_name(ScarSciFileFormat fmt) {
    switch (fmt) {
        case SCAR_SCI_FMT_FITS:             return "FITS";
        case SCAR_SCI_FMT_NETCDF3:          return "NetCDF-3";
        case SCAR_SCI_FMT_NPY:              return "NPY";
        case SCAR_SCI_FMT_UNSUPPORTED_HDF5: return "HDF5/NetCDF-4 (unsupported)";
        default:                            return "RAW_F32_BIN";
    }
}

int scar_io_load_scientific_array_f32(
    const char* path,
    const char* var_name_opt,
    int nan_to_zero,
    ScarPhysicsTensorF32* out_tensor,
    ScarSciFileFormat* out_fmt_opt,
    char* out_detail_opt,
    size_t out_detail_cap
) {
    if (out_tensor != NULL) memset(out_tensor, 0, sizeof(*out_tensor));
    if (out_fmt_opt != NULL) *out_fmt_opt = SCAR_SCI_FMT_UNKNOWN;
    if (out_detail_opt != NULL && out_detail_cap > 0u) out_detail_opt[0] = '\0';
    if (path == NULL || out_tensor == NULL) return -1;

    ScarMmapView mv;
    if (scar_mmap_open(path, 0, &mv) != 0) return -1;
    ScarSciFileFormat fmt = scar_io_detect_scientific_format_bytes(
        (const uint8_t*)mv.base_ptr, mv.byte_len
    );
    scar_mmap_close(&mv);

    if (out_fmt_opt != NULL) *out_fmt_opt = fmt;
    if (fmt == SCAR_SCI_FMT_FITS) {
        if (var_name_opt != NULL) return -1;
        int rc = scar_io_load_fits_f32(path, nan_to_zero, out_tensor);
        if (rc == 0 && out_detail_opt != NULL && out_detail_cap > 0u) {
            snprintf(out_detail_opt, out_detail_cap, "FITS");
        }
        return rc;
    }
    if (fmt == SCAR_SCI_FMT_NETCDF3) {
        char sel_var[128];
        sel_var[0] = '\0';
        int rc = nc3_load_internal(path, var_name_opt, nan_to_zero, out_tensor, sel_var, sizeof(sel_var));
        if (rc == 0 && out_detail_opt != NULL && out_detail_cap > 0u) {
            snprintf(out_detail_opt, out_detail_cap, "NetCDF-3 var=%s", sel_var);
        }
        return rc;
    }
    if (fmt == SCAR_SCI_FMT_NPY) {
        if (var_name_opt != NULL) return -1;
        int rc = scar_io_load_npy_f32(path, nan_to_zero, out_tensor);
        if (rc == 0 && out_detail_opt != NULL && out_detail_cap > 0u) {
            snprintf(out_detail_opt, out_detail_cap, "NPY");
        }
        return rc;
    }
    return -1;
}

int scar_sci_eval_metrics_f32(
    const float* orig,
    const float* rec,
    size_t numel,
    ScarSciErrorMetrics* out_m
) {
    if (orig == NULL || rec == NULL || numel == 0u || out_m == NULL) return -1;
    memset(out_m, 0, sizeof(*out_m));
    out_m->numel = numel;

    double sum_sq_err = 0.0;
    double sum_sq_sig = 0.0;
    double max_abs = 0.0;
    double max_zbleed = 0.0;
    double fmin = 0.0, fmax = 0.0;
    int has_finite = 0;

    for (size_t i = 0u; i < numel; ++i) {
        /* Law 7: read raw IEEE-754 uint32 bits via memcpy BEFORE any FP register load (preserves sNaN payloads) */
        uint32_t ob = scar_ld_u32(&orig[i]);
        uint32_t rb = scar_ld_u32(&rec[i]);
        if (ob != rb) out_m->bitwise_mismatches++;

        uint32_t ob_abs = ob & 0x7FFFFFFFu;
        uint32_t rb_abs = rb & 0x7FFFFFFFu;
        if (ob_abs > 0x7F800000u) {
            out_m->orig_nan_count++;
            if (rb_abs > 0x7F800000u) out_m->nan_preserved++;
            continue;
        }
        if (ob_abs == 0x7F800000u) {
            out_m->orig_inf_count++;
            continue;
        }

        double ov = (double)scar_bits_to_f32(ob);
        out_m->finite_count++;
        if (!has_finite) {
            fmin = ov;
            fmax = ov;
            has_finite = 1;
        } else {
            if (ov < fmin) fmin = ov;
            if (ov > fmax) fmax = ov;
        }

        if (rb_abs >= 0x7F800000u) {
            out_m->spurious_nan_count++;
            max_abs = (double)NAN;
            if (ov == 0.0) {
                out_m->orig_zero_count++;
                max_zbleed = (double)NAN;
            }
            continue;
        }

        double rv = (double)scar_bits_to_f32(rb);
        double diff = ov - rv;
        double ad = fabs(diff);
        sum_sq_err += diff * diff;
        sum_sq_sig += ov * ov;
        if (!scar_isnan_f64(max_abs) && ad > max_abs) max_abs = ad;

        if (ov == 0.0) {
            out_m->orig_zero_count++;
            if (rv == 0.0) out_m->exact_zero_preserved++;
            double az = fabs(rv);
            if (!scar_isnan_f64(max_zbleed) && az > max_zbleed) max_zbleed = az;
        }
    }

    out_m->finite_min = fmin;
    out_m->finite_max = fmax;
    out_m->max_abs_err = max_abs;
    out_m->max_zero_bleed = max_zbleed;

    if (out_m->finite_count == 0u || out_m->spurious_nan_count > 0u) {
        out_m->finite_rmse = (double)NAN;
        out_m->rel_rmse = (double)NAN;
        out_m->snr_db = (double)NAN;
    } else {
        out_m->finite_rmse = sqrt(sum_sq_err / (double)out_m->finite_count);
        if (sum_sq_sig > 0.0) {
            out_m->rel_rmse = sqrt(sum_sq_err / sum_sq_sig);
            out_m->snr_db = (sum_sq_err > 0.0) ? (10.0 * log10(sum_sq_sig / sum_sq_err)) : (double)INFINITY;
        } else {
            out_m->rel_rmse = (sum_sq_err == 0.0) ? 0.0 : (double)INFINITY;
            out_m->snr_db = (sum_sq_err == 0.0) ? (double)INFINITY : -(double)INFINITY;
        }
    }
    return 0;
}

/* ============================================================================
 * 10. Zero-Dependency C11 Scientific Comparison PNG Writer (RFC 2083 / 1950 / 1951)
 *     [ Original (asinh) | Reconstructed (asinh) | Abs Error |orig - recon| ]
 * ============================================================================ */

static inline uint8_t png_f64_to_u8(double t) {
    if (!scar_isfinite_f64(t) || t <= 0.0) return 0u;
    if (t >= 1.0) return 255u;
    long v = lrint(t * 255.0);
    if (v < 0L) return 0u;
    if (v > 255L) return 255u;
    return (uint8_t)v;
}

static inline void png_error_colormap(double te, uint8_t rgb[3]) {
    if (!scar_isfinite_f64(te) || te <= 0.0) {
        rgb[0] = 0u; rgb[1] = 0u; rgb[2] = 0u;
        return;
    }
    if (te > 1.0) te = 1.0;
    /* 5-stop perceptual heat ramp (Inferno-inspired, pure black at exact 0.0 error) */
    static const double stops[5][3] = {
        {   8.0,   6.0,  36.0 },
        {  88.0,  16.0, 110.0 },
        { 188.0,  55.0,  84.0 },
        { 249.0, 142.0,   9.0 },
        { 252.0, 255.0, 164.0 }
    };
    double s = te * 4.0;
    size_t idx = (s >= 4.0) ? 3u : (size_t)s;
    double frac = s - (double)idx;
    for (int c = 0; c < 3; ++c) {
        double val = stops[idx][c] + frac * (stops[idx + 1u][c] - stops[idx][c]);
        long iv = lrint(val);
        rgb[c] = (uint8_t)((iv < 0L) ? 0L : ((iv > 255L) ? 255L : iv));
    }
}

static uint32_t png_adler32_update(uint32_t adler, const uint8_t* data, size_t len) {
    uint32_t s1 = adler & 0xFFFFu;
    uint32_t s2 = (adler >> 16) & 0xFFFFu;
    size_t off = 0u;
    while (off < len) {
        size_t chunk = len - off;
        if (chunk > 5552u) chunk = 5552u;
        for (size_t i = 0u; i < chunk; ++i) {
            s1 += (uint32_t)data[off + i];
            s2 += s1;
        }
        s1 %= 65521u;
        s2 %= 65521u;
        off += chunk;
    }
    return (s2 << 16) | s1;
}

int scar_io_write_png_u8(
    const char* out_png_path,
    const uint8_t* pixels,
    uint32_t width,
    uint32_t height,
    uint32_t channels,
    size_t row_stride_bytes
) {
    if (out_png_path == NULL || out_png_path[0] == '\0' || pixels == NULL ||
        width == 0u || height == 0u || width > SCAR_PNG_MAX_DIM || height > SCAR_PNG_MAX_DIM ||
        (channels != 3u && channels != 4u)) {
        return -1;
    }
    if (scar_dst_path_reject_nonreg(out_png_path) != 0) {
        return -1;
    }

    size_t row_bytes = 0u;
    if (scar_checked_mul_sz((size_t)width, (size_t)channels, &row_bytes) != 0 || row_bytes == 0u) {
        return -1;
    }
    size_t eff_stride = (row_stride_bytes == 0u) ? row_bytes : row_stride_bytes;
    if (eff_stride < row_bytes) return -1;

    size_t last_row_off = 0u;
    size_t src_span = 0u;
    if (scar_checked_mul_sz((size_t)(height - 1u), eff_stride, &last_row_off) != 0 ||
        scar_checked_add_sz(last_row_off, row_bytes, &src_span) != 0) {
        return -1;
    }
    if ((uintptr_t)pixels > UINTPTR_MAX - src_span) return -1;

    size_t scan_stride = 0u;
    size_t raw_len = 0u;
    if (scar_checked_add_sz(row_bytes, 1u, &scan_stride) != 0 ||
        scar_checked_mul_sz((size_t)height, scan_stride, &raw_len) != 0) {
        return -1;
    }

    size_t n_blocks = (raw_len - 1u) / 65535u + 1u;
    size_t blk_hdrs = 0u, zlib_body = 0u, zlib_len = 0u, idat_crc_len = 0u, png_len = 0u;
    if (scar_checked_mul_sz(n_blocks, 5u, &blk_hdrs) != 0 ||
        scar_checked_add_sz(raw_len, blk_hdrs, &zlib_body) != 0 ||
        scar_checked_add_sz(zlib_body, 6u, &zlib_len) != 0 ||
        zlib_len > (size_t)0x7FFFFFFFu ||
        scar_checked_add_sz(zlib_len, 4u, &idat_crc_len) != 0 ||
        scar_checked_add_sz(zlib_len, 8u + 25u + 12u + 12u, &png_len) != 0) {
        return -1;
    }

    uint8_t* png_buf = (uint8_t*)malloc(png_len);
    if (!png_buf) return -1;

    size_t pos = 0u;
    static const uint8_t png_sig[8] = { 0x89u, 'P', 'N', 'G', '\r', '\n', 0x1Au, '\n' };
    memcpy(png_buf + pos, png_sig, 8u);
    pos += 8u;

    /* IHDR chunk (13 bytes payload) */
    scar_st_be32(png_buf + pos, 13u);
    pos += 4u;
    uint8_t* ihdr_type = png_buf + pos;
    memcpy(png_buf + pos, "IHDR", 4u);
    pos += 4u;
    scar_st_be32(png_buf + pos, width);  pos += 4u;
    scar_st_be32(png_buf + pos, height); pos += 4u;
    png_buf[pos++] = 8u;                                /* bit depth */
    png_buf[pos++] = (channels == 4u) ? 6u : 2u;        /* color type: 6=RGBA, 2=RGB */
    png_buf[pos++] = 0u;                                /* compression method: deflate */
    png_buf[pos++] = 0u;                                /* filter method: adaptive */
    png_buf[pos++] = 0u;                                /* interlace: none */
    scar_st_be32(png_buf + pos, scar_crc32_compute(ihdr_type, 17u, 0u));
    pos += 4u;

    /* IDAT chunk: stream scanlines (filter 0x00 + row bytes) into 65535B stored DEFLATE blocks + Adler-32 */
    scar_st_be32(png_buf + pos, (uint32_t)zlib_len);
    pos += 4u;
    uint8_t* idat_type = png_buf + pos;
    memcpy(png_buf + pos, "IDAT", 4u);
    pos += 4u;
    png_buf[pos++] = 0x78u; /* CMF: CM=8, CINFO=7 */
    png_buf[pos++] = 0x01u; /* FLG: FCHECK=1 ((0x7801 % 31) == 0) */

    uint32_t adler = 1u;
    size_t rem_raw = raw_len;
    uint32_t cur_row = 0u;
    size_t cur_col = 0u; /* 0 = filter byte, 1..row_bytes = pixel byte index + 1 */
    while (rem_raw > 0u) {
        uint16_t blen = (rem_raw > 65535u) ? 65535u : (uint16_t)rem_raw;
        uint16_t nlen = (uint16_t)(~blen);
        png_buf[pos++] = (rem_raw <= 65535u) ? 0x01u : 0x00u; /* BFINAL | BTYPE=00 (stored) */
        scar_st_le16(png_buf + pos, blen); pos += 2u;
        scar_st_le16(png_buf + pos, nlen); pos += 2u;

        size_t blk_rem = (size_t)blen;
        uint8_t* blk_dst = png_buf + pos;
        size_t blk_off = 0u;
        while (blk_rem > 0u && cur_row < height) {
            if (cur_col == 0u) {
                blk_dst[blk_off++] = 0u; /* PNG filter type 0 (None) */
                cur_col = 1u;
                --blk_rem;
            }
            if (blk_rem == 0u) break;
            size_t row_rem = row_bytes - (cur_col - 1u);
            size_t take = (blk_rem < row_rem) ? blk_rem : row_rem;
            const uint8_t* src_row = pixels + (size_t)cur_row * eff_stride + (cur_col - 1u);
            memcpy(blk_dst + blk_off, src_row, take);
            blk_off += take;
            blk_rem -= take;
            cur_col += take;
            if (cur_col > row_bytes) {
                cur_col = 0u;
                ++cur_row;
            }
        }
        adler = png_adler32_update(adler, blk_dst, (size_t)blen);
        pos += (size_t)blen;
        rem_raw -= (size_t)blen;
    }
    scar_st_be32(png_buf + pos, adler);
    pos += 4u;
    scar_st_be32(png_buf + pos, scar_crc32_compute(idat_type, idat_crc_len, 0u));
    pos += 4u;

    /* IEND chunk */
    scar_st_be32(png_buf + pos, 0u);
    pos += 4u;
    uint8_t* iend_type = png_buf + pos;
    memcpy(png_buf + pos, "IEND", 4u);
    pos += 4u;
    scar_st_be32(png_buf + pos, scar_crc32_compute(iend_type, 4u, 0u));
    pos += 4u;

    int wrc = (pos == png_len) ? scar_write_buffer_atomic(out_png_path, png_buf, png_len) : -1;
    free(png_buf);
    return wrc;
}

static inline double png_map_asinh01(double v, double lo, double span, double soft, double denom) {
    if (span <= 0.0 || !scar_isfinite_f64(denom) || denom <= 0.0) {
        if (v == lo) return (lo == 0.0) ? 0.0 : 0.5;
        return (v > lo) ? 1.0 : 0.0;
    }
    if (v <= lo) return 0.0;
    double t = asinh((v - lo) / soft) / denom;
    if (!scar_isfinite_f64(t) || t <= 0.0) return 0.0;
    return (t >= 1.0) ? 1.0 : t;
}

int scar_io_write_comparison_png_ex_f32(
    const char* out_png_path,
    const float* orig,
    const float* recon,
    uint32_t rows,
    uint32_t cols,
    uint32_t max_panel_dim,
    int flip_y
) {
    if (out_png_path == NULL || out_png_path[0] == '\0' ||
        orig == NULL || recon == NULL || rows == 0u || cols == 0u) {
        return -1;
    }

    size_t in_bytes = 0u;
    if (scar_checked_mul3_sz((size_t)rows, (size_t)cols, sizeof(float), &in_bytes) != 0) return -1;
    size_t numel = (size_t)rows * (size_t)cols;

    uint32_t cap_dim = (max_panel_dim == 0u) ? 512u
                     : ((max_panel_dim > 2048u) ? 2048u : max_panel_dim);
    uint32_t ph = rows;
    uint32_t pw = cols;
    if (rows > cap_dim || cols > cap_dim) {
        uint32_t max_side = (rows >= cols) ? rows : cols;
        ph = (uint32_t)(((uint64_t)rows * (uint64_t)cap_dim + (uint64_t)(max_side / 2u)) / (uint64_t)max_side);
        pw = (uint32_t)(((uint64_t)cols * (uint64_t)cap_dim + (uint64_t)(max_side / 2u)) / (uint64_t)max_side);
        if (ph == 0u) ph = 1u;
        if (pw == 0u) pw = 1u;
        if (ph > cap_dim) ph = cap_dim;
        if (pw > cap_dim) pw = cap_dim;
    }

    const uint32_t sep_w = 4u;
    const uint32_t total_w = 3u * pw + 2u * sep_w;
    const uint32_t total_h = ph;

    /* 1. Deterministic subsampling for robust p1 / p99.5 asinh scaling (Law-7 sNaN-safe) */
    const size_t max_samp = 16384u;
    double* samp_v = (double*)malloc(max_samp * sizeof(double));
    double* samp_e = (double*)malloc(max_samp * sizeof(double));
    if (!samp_v || !samp_e) {
        free(samp_v);
        free(samp_e);
        return -1;
    }

    size_t n_sv = 0u;
    size_t n_se = 0u;
    double max_se = 0.0;
    size_t step = (numel > max_samp) ? ((numel - 1u) / max_samp + 1u) : 1u;
    for (size_t idx = 0u; idx < numel && n_sv < max_samp; ) {
        uint32_t ob = scar_ld_u32(&orig[idx]);
        if ((ob & 0x7FFFFFFFu) < 0x7F800000u) {
            double ov = (double)scar_bits_to_f32(ob);
            samp_v[n_sv++] = ov;

            uint32_t rb = scar_ld_u32(&recon[idx]);
            if ((rb & 0x7FFFFFFFu) < 0x7F800000u && n_se < max_samp) {
                double err = fabs(ov - (double)scar_bits_to_f32(rb));
                samp_e[n_se++] = err;
                if (err > max_se) max_se = err;
            }
        }
        if (numel - idx <= step) break;
        idx += step;
    }

    double v_lo = 0.0, v_span = 0.0, v_soft = 1.0, v_denom = 0.0;
    if (n_sv > 0u) {
        qsort(samp_v, n_sv, sizeof(double), scar_cmp_f64_asc);
        size_t i_lo = (size_t)((double)(n_sv - 1u) * 0.01);
        size_t i_hi = (size_t)((double)(n_sv - 1u) * 0.995);
        v_lo = samp_v[i_lo];
        double v_hi = samp_v[i_hi];
        v_span = v_hi - v_lo;
        /* Sparse-field fallback (e.g. >99.5% zeros in X-ray photon maps): span full finite [min, max] */
        if (v_span <= 0.0 || !scar_isfinite_f64(v_span)) {
            v_lo = samp_v[0];
            v_hi = samp_v[n_sv - 1u];
            v_span = v_hi - v_lo;
        }
        if (v_span > 0.0 && scar_isfinite_f64(v_span)) {
            v_soft = fmax(v_span * 0.05, 1e-300);
            v_denom = asinh(v_span / v_soft);
        }
    }

    double e_hi = 0.0, e_soft = 1.0, e_denom = 0.0;
    if (n_se > 0u) {
        qsort(samp_e, n_se, sizeof(double), scar_cmp_f64_asc);
        size_t i_ehi = (size_t)((double)(n_se - 1u) * 0.995);
        e_hi = fmax(samp_e[i_ehi], max_se * 0.25);
        if (e_hi > 0.0 && scar_isfinite_f64(e_hi)) {
            e_soft = fmax(e_hi * 0.05, 1e-300);
            e_denom = asinh(e_hi / e_soft);
        }
    }
    free(samp_v);
    free(samp_e);

    /* 2. Allocate tightly packed RGB8 image buffer and delegate PNG framing to scar_io_write_png_u8 */
    size_t rgb_row = 0u, rgb_len = 0u;
    if (scar_checked_mul_sz((size_t)total_w, 3u, &rgb_row) != 0 ||
        scar_checked_mul_sz((size_t)total_h, rgb_row, &rgb_len) != 0) {
        return -1;
    }

    uint8_t* rgb_buf = (uint8_t*)malloc(rgb_len);
    if (!rgb_buf) return -1;

    for (uint32_t py = 0u; py < ph; ++py) {
        uint8_t* px_base = rgb_buf + (size_t)py * rgb_row;
        uint32_t r = (uint32_t)(((uint64_t)py * (uint64_t)rows) / (uint64_t)ph);
        if (r >= rows) r = rows - 1u;
        if (flip_y != 0) r = rows - 1u - r;
        size_t row_off = (size_t)r * (size_t)cols;

        for (uint32_t px = 0u; px < pw; ++px) {
            uint32_t c = (uint32_t)(((uint64_t)px * (uint64_t)cols) / (uint64_t)pw);
            if (c >= cols) c = cols - 1u;
            size_t idx = row_off + (size_t)c;

            uint32_t ob = scar_ld_u32(&orig[idx]);
            uint32_t rb = scar_ld_u32(&recon[idx]);
            uint32_t ob_abs = ob & 0x7FFFFFFFu;
            uint32_t rb_abs = rb & 0x7FFFFFFFu;

            uint8_t c_orig[3], c_rec[3], c_err[3];

            if (ob_abs > 0x7F800000u) {
                /* Original NaN -> cyan; preserved NaN -> cyan, lost NaN -> orange-red */
                c_orig[0] = 0u; c_orig[1] = 196u; c_orig[2] = 224u;
                if (rb_abs > 0x7F800000u) {
                    c_rec[0] = 0u; c_rec[1] = 196u; c_rec[2] = 224u;
                    c_err[0] = 0u; c_err[1] = 110u; c_err[2] = 130u;
                } else {
                    c_rec[0] = 255u; c_rec[1] = 96u; c_rec[2] = 32u;
                    c_err[0] = 255u; c_err[1] = 32u; c_err[2] = 32u;
                }
            } else if (ob_abs == 0x7F800000u) {
                /* Original +-Inf -> electric blue */
                c_orig[0] = 48u; c_orig[1] = 128u; c_orig[2] = 255u;
                if (rb == ob) {
                    c_rec[0] = 48u; c_rec[1] = 128u; c_rec[2] = 255u;
                    c_err[0] = 0u; c_err[1] = 0u; c_err[2] = 0u;
                } else {
                    c_rec[0] = 255u; c_rec[1] = 32u; c_rec[2] = 32u;
                    c_err[0] = 255u; c_err[1] = 32u; c_err[2] = 32u;
                }
            } else {
                double ov = (double)scar_bits_to_f32(ob);
                uint8_t g_o = png_f64_to_u8(png_map_asinh01(ov, v_lo, v_span, v_soft, v_denom));
                c_orig[0] = g_o; c_orig[1] = g_o; c_orig[2] = g_o;

                if (rb_abs >= 0x7F800000u) {
                    /* Spurious non-finite on finite input -> bright red alert */
                    c_rec[0] = 255u; c_rec[1] = 32u; c_rec[2] = 32u;
                    c_err[0] = 255u; c_err[1] = 32u; c_err[2] = 32u;
                } else {
                    double rv = (double)scar_bits_to_f32(rb);
                    uint8_t g_r = png_f64_to_u8(png_map_asinh01(rv, v_lo, v_span, v_soft, v_denom));
                    c_rec[0] = g_r; c_rec[1] = g_r; c_rec[2] = g_r;

                    double err = fabs(ov - rv);
                    double te = 0.0;
                    if (err > 0.0) {
                        if (e_hi > 0.0 && e_denom > 0.0) {
                            te = asinh(err / e_soft) / e_denom;
                            if (!scar_isfinite_f64(te) || te > 1.0) te = 1.0;
                        } else {
                            te = 1.0;
                        }
                    }
                    png_error_colormap(te, c_err);
                }
            }

            size_t x0 = (size_t)px * 3u;
            size_t x1 = (size_t)(pw + sep_w + px) * 3u;
            size_t x2 = (size_t)(2u * pw + 2u * sep_w + px) * 3u;
            px_base[x0 + 0u] = c_orig[0]; px_base[x0 + 1u] = c_orig[1]; px_base[x0 + 2u] = c_orig[2];
            px_base[x1 + 0u] = c_rec[0];  px_base[x1 + 1u] = c_rec[1];  px_base[x1 + 2u] = c_rec[2];
            px_base[x2 + 0u] = c_err[0];  px_base[x2 + 1u] = c_err[1];  px_base[x2 + 2u] = c_err[2];
        }

        /* Vertical dark-slate dividers between panels */
        for (uint32_t s = 0u; s < sep_w; ++s) {
            size_t d1 = (size_t)(pw + s) * 3u;
            size_t d2 = (size_t)(2u * pw + sep_w + s) * 3u;
            px_base[d1 + 0u] = 48u; px_base[d1 + 1u] = 52u; px_base[d1 + 2u] = 60u;
            px_base[d2 + 0u] = 48u; px_base[d2 + 1u] = 52u; px_base[d2 + 2u] = 60u;
        }
    }

    int wrc = scar_io_write_png_u8(out_png_path, rgb_buf, total_w, total_h, 3u, rgb_row);
    free(rgb_buf);
    return wrc;
}

int scar_io_write_comparison_png_f32(
    const char* out_png_path,
    const float* orig,
    const float* recon,
    uint32_t rows,
    uint32_t cols,
    uint32_t max_panel_dim
) {
    return scar_io_write_comparison_png_ex_f32(out_png_path, orig, recon, rows, cols, max_panel_dim, 0);
}
