/*
 * native/src/physics/scar_physics_io.c
 *
 * Pure C11 Zero-Dependency Scientific Format Parsers covering all 16 SHA-256
 * public physical archives (10 datasets / 8 domains) — Hardened Fail-Closed:
 *   1. FITS (Primary HDU, BITPIX -32/-64/8/16/32, BSCALE/BZERO/BLANK, Fortran 'D' exp, 2D & 3D)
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

static inline int io_checked_mul_sz(size_t a, size_t b, size_t* out) {
    if (a != 0u && b > SIZE_MAX / a) return -1;
    *out = a * b;
    return 0;
}

static inline uint16_t rd_be16(const uint8_t* p) {
    return (uint16_t)(((uint16_t)p[0] << 8) | (uint16_t)p[1]);
}

static inline uint32_t rd_be32(const uint8_t* p) {
    return ((uint32_t)p[0] << 24) | ((uint32_t)p[1] << 16) | ((uint32_t)p[2] << 8) | (uint32_t)p[3];
}

static inline uint64_t rd_be64(const uint8_t* p) {
    return ((uint64_t)rd_be32(p) << 32) | (uint64_t)rd_be32(p + 4u);
}

static inline float rd_be_f32(const uint8_t* p) {
    uint32_t u = rd_be32(p);
    float f;
    memcpy(&f, &u, 4u);
    return f;
}

static inline double rd_be_f64(const uint8_t* p) {
    uint64_t u = rd_be64(p);
    double d;
    memcpy(&d, &u, 8u);
    return d;
}

static inline int16_t rd_le_i16(const uint8_t* p) {
    uint16_t u = (uint16_t)((uint16_t)p[0] | ((uint16_t)p[1] << 8));
    return (int16_t)u;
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

static int fits_card_parse_f64(const char card[80], double* out_val) {
    char buf[72];
    memcpy(buf, card + 9, 71u);
    buf[71] = '\0';
    char* slash = strchr(buf, '/');
    if (slash) *slash = '\0';
    for (size_t i = 0u; buf[i] != '\0'; ++i) {
        if (buf[i] == 'D' || buf[i] == 'd') buf[i] = 'E';
    }
    char* p = buf;
    while (*p == ' ' || *p == '\t') ++p;
    if (*p == '\0') return -1;
    errno = 0;
    char* endp = NULL;
    double v = strtod(p, &endp);
    if (endp == p || errno == ERANGE || !isfinite(v)) return -1;
    while (*endp == ' ' || *endp == '\t') ++endp;
    if (*endp != '\0') return -1;
    *out_val = v;
    return 0;
}

static int fits_card_parse_i64(const char card[80], int64_t* out_val) {
    char buf[72];
    memcpy(buf, card + 9, 71u);
    buf[71] = '\0';
    char* slash = strchr(buf, '/');
    if (slash) *slash = '\0';
    char* p = buf;
    while (*p == ' ' || *p == '\t') ++p;
    if (*p == '\0') return -1;
    errno = 0;
    char* endp = NULL;
    long long v = strtoll(p, &endp, 10);
    if (endp == p || errno == ERANGE) return -1;
    while (*endp == ' ' || *endp == '\t') ++endp;
    if (*endp != '\0') return -1;
    *out_val = (int64_t)v;
    return 0;
}

static int fits_card_is_simple_true(const char card[80]) {
    if (memcmp(card, "SIMPLE  =", 9u) != 0) return 0;
    char buf[72];
    memcpy(buf, card + 9, 71u);
    buf[71] = '\0';
    char* slash = strchr(buf, '/');
    if (slash) *slash = '\0';
    const char* p = buf;
    while (*p == ' ' || *p == '\t') ++p;
    if (*p != 'T') return 0;
    ++p;
    while (*p == ' ' || *p == '\t') ++p;
    return (*p == '\0') ? 1 : 0;
}

int scar_io_load_fits_f32(const char* path, int nan_to_zero, ScarPhysicsTensorF32* out_tensor) {
    if (path == NULL || out_tensor == NULL) return -1;
    memset(out_tensor, 0, sizeof(*out_tensor));

    ScarMmapView mv;
    if (scar_mmap_open(path, 0, &mv) != 0) return -1;
    const uint8_t* b = (const uint8_t*)mv.base_ptr;
    size_t n = mv.byte_len;
    int rc = -1;

    if (n < 2880u || !fits_card_is_simple_true((const char*)b)) goto done;

    int64_t bitpix = 0;
    int64_t naxis = 0;
    int64_t axes[4] = {0, 0, 0, 0};
    double bscale = 1.0;
    double bzero = 0.0;
    int has_blank = 0;
    int64_t blank_val = 0;
    size_t hdr_end = 0u;
    int found_end = 0;

    for (size_t blk = 0u; blk <= n - 2880u && !found_end; blk += 2880u) {
        for (size_t c = 0u; c < 36u; ++c) {
            const char* card = (const char*)(b + blk + c * 80u);
            if (memcmp(card, "END     ", 8u) == 0) {
                found_end = 1;
                hdr_end = blk + 2880u;
                break;
            }
            if (fits_card_match_key(card, "BITPIX")) {
                if (fits_card_parse_i64(card, &bitpix) != 0) goto done;
            } else if (fits_card_match_key(card, "NAXIS")) {
                if (fits_card_parse_i64(card, &naxis) != 0) goto done;
            } else if (fits_card_match_key(card, "NAXIS1")) {
                if (fits_card_parse_i64(card, &axes[0]) != 0) goto done;
            } else if (fits_card_match_key(card, "NAXIS2")) {
                if (fits_card_parse_i64(card, &axes[1]) != 0) goto done;
            } else if (fits_card_match_key(card, "NAXIS3")) {
                if (fits_card_parse_i64(card, &axes[2]) != 0) goto done;
            } else if (fits_card_match_key(card, "NAXIS4")) {
                if (fits_card_parse_i64(card, &axes[3]) != 0) goto done;
            } else if (fits_card_match_key(card, "BSCALE")) {
                if (fits_card_parse_f64(card, &bscale) != 0) goto done;
            } else if (fits_card_match_key(card, "BZERO")) {
                if (fits_card_parse_f64(card, &bzero) != 0) goto done;
            } else if (fits_card_match_key(card, "BLANK")) {
                if (fits_card_parse_i64(card, &blank_val) != 0) goto done;
                has_blank = 1;
            }
        }
    }
    if (!found_end || naxis < 1 || naxis > 4) goto done;
    if (!isfinite(bscale) || bscale == 0.0 || !isfinite(bzero)) goto done;

    /* Validate bitpix via switch (eliminates abs(INT_MIN) UB: C5/S3-BUG-07!) */
    size_t elem_bytes = 0u;
    switch (bitpix) {
        case 8:   elem_bytes = 1u; break;
        case 16:  elem_bytes = 2u; break;
        case 32:  elem_bytes = 4u; break;
        case -32: elem_bytes = 4u; break;
        case -64: elem_bytes = 8u; break;
        default:  goto done;
    }

    /* FITS stores NAXIS1 fastest -> C-order shape is reversed: [NAXIS_k, ..., NAXIS1] */
    uint64_t numel = 1ULL;
    for (int i = 0; i < (int)naxis; ++i) {
        int64_t dim_i = axes[(int)naxis - 1 - i];
        if (dim_i <= 0 || dim_i > (int64_t)UINT32_MAX) goto done;
        uint64_t dim_len = (uint64_t)dim_i;
        if (numel > (uint64_t)UINT32_MAX / dim_len) goto done;
        out_tensor->shape[i] = dim_len;
        numel *= dim_len;
    }
    if (numel > (uint64_t)(SIZE_MAX / 8u) ||
        numel > (uint64_t)(n - hdr_end) / (uint64_t)elem_bytes ||
        numel > (uint64_t)(SIZE_MAX / sizeof(float))) {
        goto done;
    }

    float* arr = (float*)malloc((size_t)numel * sizeof(float));
    if (!arr) goto done;

    const uint8_t* p = b + hdr_end;
    for (size_t i = 0u; i < (size_t)numel; ++i) {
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
            int64_t raw_i = (int64_t)(int16_t)rd_be16(p + i * 2u);
            if (has_blank && raw_i == blank_val) is_null = 1;
            else v = (double)raw_i;
        } else if (bitpix == 32) {
            int64_t raw_i = (int64_t)(int32_t)rd_be32(p + i * 4u);
            if (has_blank && raw_i == blank_val) is_null = 1;
            else v = (double)raw_i;
        }
        if (is_null || !isfinite(v)) {
            arr[i] = nan_to_zero ? 0.0f : (float)NAN;
        } else {
            double scaled = v * bscale + bzero;
            float fv = (float)scaled;
            if (!isfinite(fv)) {
                arr[i] = nan_to_zero ? 0.0f : (float)NAN;
            } else {
                arr[i] = fv;
            }
        }
    }

    out_tensor->data = arr;
    out_tensor->ndim = (uint32_t)naxis;
    out_tensor->numel = (size_t)numel;
    rc = 0;

done:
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
    *out = rd_be32(r->b + r->off);
    r->off += 4u;
    return 0;
}

static int nc3_u64(Nc3Reader* r, uint64_t* out) {
    if (r->is_64bit) {
        if (r->n - r->off < 8u) return -1;
        *out = rd_be64(r->b + r->off);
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
    if ((size_t)len > SIZE_MAX - 3u) return -1;
    size_t padded = ((size_t)len + 3u) & ~3u;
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
        case 3u: return (double)(int16_t)rd_be16(p);
        case 4u: return (double)(int32_t)rd_be32(p);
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
} Nc3VarMeta;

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
        if (raw_sz > SIZE_MAX - 3u) return -1;
        size_t pad_sz = (raw_sz + 3u) & ~3u;
        if (pad_sz > r->n - r->off) return -1;
        if (vm_opt != NULL && ne >= 1u && tp != 2u) { /* Numeric attributes only (reject NC_CHAR!) */
            double v0 = nc3_read_elem_f64(r->b + r->off, tp);
            if (strcmp(aname, "scale_factor") == 0) {
                if (!isfinite(v0)) return -1;
                vm_opt->scale_factor = v0;
            } else if (strcmp(aname, "add_offset") == 0) {
                if (!isfinite(v0)) return -1;
                vm_opt->add_offset = v0;
            } else if (strcmp(aname, "missing_value") == 0 || strcmp(aname, "_FillValue") == 0) {
                vm_opt->has_missing = 1;
                vm_opt->missing_val = v0;
            }
        }
        r->off += pad_sz;
    }
    return 0;
}

int scar_io_load_netcdf3_var_f32(
    const char* path,
    const char* var_name,
    int nan_to_zero,
    ScarPhysicsTensorF32* out_tensor
) {
    if (path == NULL || var_name == NULL || out_tensor == NULL) return -1;
    memset(out_tensor, 0, sizeof(*out_tensor));

    ScarMmapView mv;
    if (scar_mmap_open(path, 0, &mv) != 0) return -1;
    const uint8_t* b = (const uint8_t*)mv.base_ptr;
    size_t n = mv.byte_len;
    Nc3VarMeta* vars = NULL;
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
    for (uint32_t i = 0u; i < dcnt; ++i) {
        if (nc3_str(&rd, NULL, 0u) != 0 || nc3_u32(&rd, &dim_lens[i]) != 0) goto done;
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
        if (strcmp(vars[i].name, var_name) == 0) target_idx = (int)i;
    }
    if (target_idx < 0) goto done;

    /* Compute exact NetCDF-3 record stride across ALL record variables */
    uint64_t recsize = 0ULL;
    for (uint32_t i = 0u; i < vcnt; ++i) {
        if (vars[i].is_record) {
            uint64_t vs = (rec_var_cnt == 1u) ? (uint64_t)vars[i].vsize : (((uint64_t)vars[i].vsize + 3ULL) & ~3ULL);
            if (vs > UINT64_MAX - recsize) goto done;
            recsize += vs;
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
    if (numel > (uint64_t)(SIZE_MAX / sizeof(float))) goto done;

    float* arr = (float*)malloc((size_t)numel * sizeof(float));
    if (!arr) goto done;

    int is_int_tp = (tv->nc_type <= 4u) ? 1 : 0;
    for (uint64_t r = 0ULL; r < n_rec_loops; ++r) {
        uint64_t rec_off = tv->begin + (tv->is_record ? (r * recsize) : 0ULL);
        const uint8_t* p = b + (size_t)rec_off;
        float* dst_r = arr + (size_t)(r * per_rec_elems);
        for (size_t j = 0u; j < (size_t)per_rec_elems; ++j) {
            double raw_v = nc3_read_elem_f64(p + j * esz, tv->nc_type);
            int is_miss = !isfinite(raw_v);
            if (!is_miss && tv->has_missing) {
                if (isnan(tv->missing_val)) {
                    /* NaN already caught above */
                } else if (is_int_tp) {
                    is_miss = (raw_v == tv->missing_val);
                } else {
                    double tol = 1e-6 * fabs(tv->missing_val);
                    is_miss = (fabs(raw_v - tv->missing_val) <= tol);
                }
            }
            if (is_miss) {
                dst_r[j] = nan_to_zero ? 0.0f : (float)NAN;
            } else {
                float fv = (float)(raw_v * tv->scale_factor + tv->add_offset);
                dst_r[j] = isfinite(fv) ? fv : (nan_to_zero ? 0.0f : (float)NAN);
            }
        }
    }

    out_tensor->data = arr;
    out_tensor->ndim = tv->ndims;
    out_tensor->numel = (size_t)numel;
    rc = 0;

done:
    free(vars);
    scar_mmap_close(&mv);
    return rc;
}

/* ============================================================================
 * 3. EDF / EDF+C Loader (PhysioNet 64-Channel EEG) — C1 / H6 / S3-BUG-01 / 08
 * ============================================================================ */

static int edf_parse_f64(const uint8_t* p, size_t len, double* out_val) {
    char buf[64];
    if (len >= sizeof(buf)) len = sizeof(buf) - 1u;
    memcpy(buf, p, len);
    buf[len] = '\0';
    char* s = buf;
    while (*s == ' ' || *s == '\t') ++s;
    if (*s == '\0') return -1;
    errno = 0;
    char* endp = NULL;
    double v = strtod(s, &endp);
    if (endp == s || errno == ERANGE || !isfinite(v)) return -1;
    while (*endp == ' ' || *endp == '\t') ++endp;
    if (*endp != '\0') return -1;
    *out_val = v;
    return 0;
}

static int edf_parse_i64(const uint8_t* p, size_t len, int64_t* out_val) {
    char buf[64];
    if (len >= sizeof(buf)) len = sizeof(buf) - 1u;
    memcpy(buf, p, len);
    buf[len] = '\0';
    char* s = buf;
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
        if (si_sz > SIZE_MAX / 2u || rec_stride > SIZE_MAX / 2u - si_sz) goto done;
        ch_byte_off[i] = rec_stride * 2u;
        samps[i] = si_sz;
        rec_stride += si_sz;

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
            if (!isfinite(g) || !isfinite(ov) || !isfinite(gf) || !isfinite(ovf) ||
                !isfinite((float)(32768.0 * fabs(g) + fabs(ov)))) goto done;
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
    if (io_checked_mul_sz(n_records, spr, &total_t) != 0 ||
        io_checked_mul_sz((size_t)use_ch, total_t, &numel) != 0 ||
        io_checked_mul_sz(numel, sizeof(float), &alloc_bytes) != 0) {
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
                dst_row[s] = (float)rd_le_i16(cp + s * 2u) * g + ov;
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
                if (gep == gtok || !isfinite(gd) || gd <= 0.0 ||
                    !isfinite(gf) || !(gf > 0.0f) || !isfinite(1.0f / gf)) {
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
    if (n_triplets > SIZE_MAX / sizeof(float)) {
        scar_mmap_close(&mv_dat);
        return -1;
    }
    float* mlii = (float*)malloc(n_triplets * sizeof(float));
    float* v1   = (float*)malloc(n_triplets * sizeof(float));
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
        if (n_u16 >= SIZE_MAX / sizeof(ScarWfdbBeat)) {
            scar_mmap_close(&mv_atr);
            scar_wfdb_record_free(out_rec);
            return -1;
        }
        const uint8_t* ab = (const uint8_t*)mv_atr.base_ptr;
        ScarWfdbBeat* beats = (ScarWfdbBeat*)malloc((n_u16 + 1u) * sizeof(ScarWfdbBeat));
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
            uint16_t w = (uint16_t)((uint16_t)ab[i * 2u] | ((uint16_t)ab[i * 2u + 1u] << 8));
            ++i;
            if (w == 0u) break;
            uint32_t code = (uint32_t)(w >> 10);
            uint32_t dt   = (uint32_t)(w & 0x3FFu);
            if (code == 59u) {
                if (dt != 0u || n_u16 - i < 2u) { atr_ok = 0; break; }
                uint16_t hi16 = (uint16_t)((uint16_t)ab[i * 2u] | ((uint16_t)ab[i * 2u + 1u] << 8));
                uint16_t lo16 = (uint16_t)((uint16_t)ab[(i + 1u) * 2u] | ((uint16_t)ab[(i + 1u) * 2u + 1u] << 8));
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

static int io_cmp_f64(const void* a, const void* b) {
    double da = *(const double*)a;
    double db = *(const double*)b;
    return (da < db) ? -1 : ((da > db) ? 1 : 0);
}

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
    if (io_checked_mul_sz(3u, (size_t)max_per_axis, &numel) != 0 ||
        io_checked_mul_sz(numel, sizeof(float), &alloc_bytes) != 0) {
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
                if (endp == comma + 1 || !isfinite(dval) || !isfinite(fval)) {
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
            qsort(tmp, bs, sizeof(double), io_cmp_f64);
            double med = (bs & 1u) ? tmp[bs >> 1] : (0.5 * tmp[(bs >> 1) - 1u] + 0.5 * tmp[bs >> 1]);
            if (!isfinite(med)) { free(tmp); free(arr); return -1; }
            for (size_t i = 0u; i < (size_t)max_per_axis; ++i) {
                float diff = (float)((double)row[i] - med);
                if (!isfinite(diff)) { free(tmp); free(arr); return -1; }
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
        if (!isfinite(v)) { free(arr); free(txt); return -1; }
        if (cnt == cap) {
            if (cap > SIZE_MAX / (2u * sizeof(double))) { free(arr); free(txt); return -1; }
            cap *= 2u;
            double* na = (double*)realloc(arr, cap * sizeof(double));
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
            if (ep == p || !isfinite(vals[k])) { ok = 0; break; }
            p = ep;
        }
        while (*p != '\0' && *p != '\n') ++p;
        /* H9: verify label fits int32_t before llround! */
        if (!ok || vals[9] < (double)INT32_MIN || vals[9] > (double)INT32_MAX) continue;
        if (nrows == cap) {
            if (cap > SIZE_MAX / (18u * sizeof(float))) { free(feat9); free(lbl); free(raw); return -1; }
            cap *= 2u;
            float* nf = (float*)realloc(feat9, cap * 9u * sizeof(float));
            int32_t* nl = (int32_t*)realloc(lbl, cap * sizeof(int32_t));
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
