/*
 * native/src/c99/scar_safetensors.c
 *
 * Pure-C11 Zero-Dependency Safetensors Reader (Route 1 PoC, Paper 2b):
 *   - Bounded string-aware RFC-8259 JSON header lexer (depth <= 32, <= 64 MiB)
 *   - Law-1 strict disjointness verification on all non-empty tensor spans
 *   - Overflow-safe uint64_t shape product & duplicate name/key rejection
 *   - Law-8 alignment-safe extraction for BF16/F16/F32/F64/F8_E4M3/F8_E5M2/I64/I32/etc.
 */

#include "scar_qw4_containers.h"
#include "scar_codec_internal.h"
#include <errno.h>
#include <stdlib.h>
#include <string.h>

uint32_t scar_safetensors_dtype_bytes(uint32_t dtype) {
    switch (dtype) {
        case SCAR_ST_DT_BOOL:
        case SCAR_ST_DT_U8:
        case SCAR_ST_DT_I8:
        case SCAR_ST_DT_F8_E4M3:
        case SCAR_ST_DT_F8_E5M2:
            return 1u;
        case SCAR_ST_DT_U16:
        case SCAR_ST_DT_I16:
        case SCAR_ST_DT_F16:
        case SCAR_ST_DT_BF16:
            return 2u;
        case SCAR_ST_DT_U32:
        case SCAR_ST_DT_I32:
        case SCAR_ST_DT_F32:
            return 4u;
        case SCAR_ST_DT_U64:
        case SCAR_ST_DT_I64:
        case SCAR_ST_DT_F64:
            return 8u;
        default:
            return 0u;
    }
}

static uint32_t scar_st_parse_dtype_str(const char* s) {
    if (strcmp(s, "BOOL") == 0)    return SCAR_ST_DT_BOOL;
    if (strcmp(s, "U8") == 0)      return SCAR_ST_DT_U8;
    if (strcmp(s, "I8") == 0)      return SCAR_ST_DT_I8;
    if (strcmp(s, "U16") == 0)     return SCAR_ST_DT_U16;
    if (strcmp(s, "I16") == 0)     return SCAR_ST_DT_I16;
    if (strcmp(s, "F16") == 0)     return SCAR_ST_DT_F16;
    if (strcmp(s, "BF16") == 0)    return SCAR_ST_DT_BF16;
    if (strcmp(s, "U32") == 0)     return SCAR_ST_DT_U32;
    if (strcmp(s, "I32") == 0)     return SCAR_ST_DT_I32;
    if (strcmp(s, "F32") == 0)     return SCAR_ST_DT_F32;
    if (strcmp(s, "U64") == 0)     return SCAR_ST_DT_U64;
    if (strcmp(s, "I64") == 0)     return SCAR_ST_DT_I64;
    if (strcmp(s, "F64") == 0)     return SCAR_ST_DT_F64;
    if (strcmp(s, "F8_E4M3") == 0) return SCAR_ST_DT_F8_E4M3;
    if (strcmp(s, "F8_E5M2") == 0) return SCAR_ST_DT_F8_E5M2;
    return SCAR_ST_DT_UNKNOWN;
}

void scar_json_skip_ws(ScarJsonCursor* j) {
    if (j == NULL) return;
    while (j->pos < j->len) {
        uint8_t c = j->ptr[j->pos];
        if (c == ' ' || c == '\t' || c == '\n' || c == '\r') {
            j->pos++;
        } else {
            break;
        }
    }
}

static int st_hex_digit(uint8_t c) {
    if (c >= '0' && c <= '9') return (int)(c - '0');
    if (c >= 'a' && c <= 'f') return (int)(c - 'a' + 10);
    if (c >= 'A' && c <= 'F') return (int)(c - 'A' + 10);
    return -1;
}

static int st_parse_hex4(ScarJsonCursor* j, uint32_t* out_val) {
    if (j->pos + 4u > j->len) return -1;
    uint32_t v = 0u;
    for (int i = 0; i < 4; ++i) {
        int d = st_hex_digit(j->ptr[j->pos++]);
        if (d < 0) return -1;
        v = (v << 4) | (uint32_t)d;
    }
    *out_val = v;
    return 0;
}

static int st_emit_utf8(uint32_t cp, char* out, size_t cap, size_t* w_io, int allow_nul) {
    if (cp == 0u && !allow_nul) return -1;
    size_t add = (cp <= 0x7Fu) ? 1u : ((cp <= 0x7FFu) ? 2u : ((cp <= 0xFFFFu) ? 3u : ((cp <= 0x10FFFFu) ? 4u : 0u)));
    if (add == 0u) return -1;
    if (out != NULL) {
        if (cap == 0u || *w_io >= cap || add > (cap - 1u - *w_io)) return -1;
        if (add == 1u) {
            out[*w_io] = (char)cp;
        } else if (add == 2u) {
            out[*w_io]      = (char)(0xC0u | (cp >> 6));
            out[*w_io + 1u] = (char)(0x80u | (cp & 0x3Fu));
        } else if (add == 3u) {
            out[*w_io]      = (char)(0xE0u | (cp >> 12));
            out[*w_io + 1u] = (char)(0x80u | ((cp >> 6) & 0x3Fu));
            out[*w_io + 2u] = (char)(0x80u | (cp & 0x3Fu));
        } else {
            out[*w_io]      = (char)(0xF0u | (cp >> 18));
            out[*w_io + 1u] = (char)(0x80u | ((cp >> 12) & 0x3Fu));
            out[*w_io + 2u] = (char)(0x80u | ((cp >> 6) & 0x3Fu));
            out[*w_io + 3u] = (char)(0x80u | (cp & 0x3Fu));
        }
    }
    *w_io += add;
    return 0;
}

int scar_json_parse_string(
    ScarJsonCursor* j,
    char* out_buf,
    size_t out_cap,
    size_t* out_len_opt,
    int allow_nul
) {
    if (j == NULL) return -1;
    scar_json_skip_ws(j);
    if (j->pos >= j->len || j->ptr[j->pos] != '"') return -1;
    j->pos++;
    size_t w = 0u;
    while (j->pos < j->len) {
        uint8_t c = j->ptr[j->pos++];
        if (c == '"') {
            if (out_buf != NULL) {
                if (w >= out_cap) return -1;
                out_buf[w] = '\0';
            }
            if (out_len_opt != NULL) *out_len_opt = w;
            return 0;
        }
        if (c < 0x20u) return -1; /* RFC-8259 forbids unescaped control characters */
        if (c == '\\') {
            if (j->pos >= j->len) return -1;
            uint8_t esc = j->ptr[j->pos++];
            uint32_t cp = 0u;
            switch (esc) {
                case '"':  cp = '"';  break;
                case '\\': cp = '\\'; break;
                case '/':  cp = '/';  break;
                case 'b':  cp = '\b'; break;
                case 'f':  cp = '\f'; break;
                case 'n':  cp = '\n'; break;
                case 'r':  cp = '\r'; break;
                case 't':  cp = '\t'; break;
                case 'u': {
                    uint32_t u1 = 0u;
                    if (st_parse_hex4(j, &u1) != 0) return -1;
                    if (u1 >= 0xD800u && u1 <= 0xDBFFu) {
                        if (j->pos + 2u > j->len || j->ptr[j->pos] != '\\' || j->ptr[j->pos + 1u] != 'u') {
                            return -1;
                        }
                        j->pos += 2u;
                        uint32_t u2 = 0u;
                        if (st_parse_hex4(j, &u2) != 0 || u2 < 0xDC00u || u2 > 0xDFFFu) return -1;
                        cp = 0x10000u + (((u1 - 0xD800u) << 10) | (u2 - 0xDC00u));
                    } else if (u1 >= 0xDC00u && u1 <= 0xDFFFu) {
                        return -1; /* Lone low surrogate */
                    } else {
                        cp = u1;
                    }
                    break;
                }
                default:
                    return -1;
            }
            if (st_emit_utf8(cp, out_buf, out_cap, &w, allow_nul) != 0) return -1;
        } else {
            if (out_buf != NULL) {
                if (w + 1u >= out_cap) return -1;
                out_buf[w] = (char)c;
            }
            w++;
        }
    }
    return -1; /* Unterminated string */
}

int scar_json_parse_u64(ScarJsonCursor* j, uint64_t* out_val) {
    if (j == NULL || out_val == NULL) return -1;
    scar_json_skip_ws(j);
    if (j->pos >= j->len) return -1;
    uint8_t c0 = j->ptr[j->pos];
    if (c0 < '0' || c0 > '9') return -1;
    if (c0 == '0') {
        j->pos++;
        if (j->pos < j->len && j->ptr[j->pos] >= '0' && j->ptr[j->pos] <= '9') {
            return -1; /* RFC-8259 forbids leading zeros */
        }
        *out_val = 0ULL;
        return 0;
    }
    uint64_t val = 0ULL;
    while (j->pos < j->len) {
        uint8_t c = j->ptr[j->pos];
        if (c < '0' || c > '9') break;
        uint64_t d = (uint64_t)(c - '0');
        if (val > (UINT64_MAX - d) / 10ULL) return -1;
        val = val * 10ULL + d;
        j->pos++;
    }
    *out_val = val;
    return 0;
}

int scar_json_parse_i64(ScarJsonCursor* j, int64_t* out_val) {
    if (j == NULL || out_val == NULL) return -1;
    scar_json_skip_ws(j);
    if (j->pos >= j->len) return -1;
    int neg = 0;
    if (j->ptr[j->pos] == '-') {
        neg = 1;
        j->pos++;
        if (j->pos >= j->len || j->ptr[j->pos] < '0' || j->ptr[j->pos] > '9') return -1;
    }
    uint64_t mag = 0ULL;
    if (scar_json_parse_u64(j, &mag) != 0) return -1;
    if (!neg) {
        if (mag > (uint64_t)INT64_MAX) return -1;
        *out_val = (int64_t)mag;
    } else {
        uint64_t min_mag = (uint64_t)INT64_MAX + 1ULL;
        if (mag > min_mag) return -1;
        *out_val = (mag == min_mag) ? INT64_MIN : -(int64_t)mag;
    }
    return 0;
}

int scar_json_parse_bool(ScarJsonCursor* j, int* out_val) {
    if (j == NULL || out_val == NULL || j->pos > j->len) return -1;
    scar_json_skip_ws(j);
    if ((j->len - j->pos) >= 4u && memcmp(j->ptr + j->pos, "true", 4u) == 0) {
        j->pos += 4u;
        *out_val = 1;
        return 0;
    }
    if ((j->len - j->pos) >= 5u && memcmp(j->ptr + j->pos, "false", 5u) == 0) {
        j->pos += 5u;
        *out_val = 0;
        return 0;
    }
    return -1;
}

int scar_json_parse_null(ScarJsonCursor* j) {
    if (j == NULL || j->pos > j->len) return -1;
    scar_json_skip_ws(j);
    if ((j->len - j->pos) >= 4u && memcmp(j->ptr + j->pos, "null", 4u) == 0) {
        j->pos += 4u;
        return 0;
    }
    return -1;
}

static int st_skip_number(ScarJsonCursor* j) {
    if (j->pos < j->len && j->ptr[j->pos] == '-') j->pos++;
    if (j->pos >= j->len) return -1;
    uint8_t c0 = j->ptr[j->pos];
    if (c0 == '0') {
        j->pos++;
        if (j->pos < j->len && j->ptr[j->pos] >= '0' && j->ptr[j->pos] <= '9') return -1;
    } else if (c0 >= '1' && c0 <= '9') {
        while (j->pos < j->len && j->ptr[j->pos] >= '0' && j->ptr[j->pos] <= '9') j->pos++;
    } else {
        return -1;
    }
    if (j->pos < j->len && j->ptr[j->pos] == '.') {
        j->pos++;
        if (j->pos >= j->len || j->ptr[j->pos] < '0' || j->ptr[j->pos] > '9') return -1;
        while (j->pos < j->len && j->ptr[j->pos] >= '0' && j->ptr[j->pos] <= '9') j->pos++;
    }
    if (j->pos < j->len && (j->ptr[j->pos] == 'e' || j->ptr[j->pos] == 'E')) {
        j->pos++;
        if (j->pos < j->len && (j->ptr[j->pos] == '+' || j->ptr[j->pos] == '-')) j->pos++;
        if (j->pos >= j->len || j->ptr[j->pos] < '0' || j->ptr[j->pos] > '9') return -1;
        while (j->pos < j->len && j->ptr[j->pos] >= '0' && j->ptr[j->pos] <= '9') j->pos++;
    }
    return 0;
}

int scar_json_parse_f64(ScarJsonCursor* j, double* out_val) {
    if (j == NULL || out_val == NULL) return -1;
    scar_json_skip_ws(j);
    size_t start = j->pos;
    if (st_skip_number(j) != 0) return -1;
    size_t n = j->pos - start;
    if (n == 0u || n >= 128u) return -1;
    char tmp[128];
    memcpy(tmp, j->ptr + start, n);
    tmp[n] = '\0';
    errno = 0;
    char* endp = NULL;
    double v = strtod(tmp, &endp);
    if (endp != tmp + n || !scar_isfinite_f64(v)) return -1;
    *out_val = v;
    return 0;
}

size_t scar_json_escape_bytes(
    const uint8_t* src,
    size_t src_len,
    char* dst,
    size_t dst_cap
) {
    if (src == NULL && src_len > 0u) return SIZE_MAX;
    static const char hex[17] = "0123456789abcdef";
    size_t w = 0u;
    for (size_t i = 0u; i < src_len; ++i) {
        uint8_t c = src[i];
        size_t add = 1u;
        char esc[6];
        if (c == '"' || c == '\\') {
            esc[0] = '\\'; esc[1] = (char)c; add = 2u;
        } else if (c == '\b') {
            esc[0] = '\\'; esc[1] = 'b'; add = 2u;
        } else if (c == '\f') {
            esc[0] = '\\'; esc[1] = 'f'; add = 2u;
        } else if (c == '\n') {
            esc[0] = '\\'; esc[1] = 'n'; add = 2u;
        } else if (c == '\r') {
            esc[0] = '\\'; esc[1] = 'r'; add = 2u;
        } else if (c == '\t') {
            esc[0] = '\\'; esc[1] = 't'; add = 2u;
        } else if (c < 0x20u) {
            esc[0] = '\\'; esc[1] = 'u'; esc[2] = '0'; esc[3] = '0';
            esc[4] = hex[(c >> 4) & 0x0Fu];
            esc[5] = hex[c & 0x0Fu];
            add = 6u;
        } else {
            esc[0] = (char)c;
            add = 1u;
        }
        if (w > SIZE_MAX - add - 1u) return SIZE_MAX;
        if (dst != NULL) {
            if (w + add >= dst_cap) return SIZE_MAX;
            memcpy(dst + w, esc, add);
        }
        w += add;
    }
    if (dst != NULL) {
        if (dst_cap == 0u || w >= dst_cap) return SIZE_MAX;
        dst[w] = '\0';
    }
    return w;
}

int scar_json_skip_value(ScarJsonCursor* j, int depth) {
    if (j == NULL || depth > 32) return -1;
    scar_json_skip_ws(j);
    if (j->pos >= j->len) return -1;
    uint8_t c = j->ptr[j->pos];
    if (c == '"') {
        return scar_json_parse_string(j, NULL, 0u, NULL, 1);
    }
    if (c == '{') {
        j->pos++;
        scar_json_skip_ws(j);
        if (j->pos < j->len && j->ptr[j->pos] == '}') {
            j->pos++;
            return 0;
        }
        for (;;) {
            if (scar_json_parse_string(j, NULL, 0u, NULL, 1) != 0) return -1;
            scar_json_skip_ws(j);
            if (j->pos >= j->len || j->ptr[j->pos] != ':') return -1;
            j->pos++;
            if (scar_json_skip_value(j, depth + 1) != 0) return -1;
            scar_json_skip_ws(j);
            if (j->pos >= j->len) return -1;
            if (j->ptr[j->pos] == ',') {
                j->pos++;
                continue;
            }
            if (j->ptr[j->pos] == '}') {
                j->pos++;
                return 0;
            }
            return -1;
        }
    }
    if (c == '[') {
        j->pos++;
        scar_json_skip_ws(j);
        if (j->pos < j->len && j->ptr[j->pos] == ']') {
            j->pos++;
            return 0;
        }
        for (;;) {
            if (scar_json_skip_value(j, depth + 1) != 0) return -1;
            scar_json_skip_ws(j);
            if (j->pos >= j->len) return -1;
            if (j->ptr[j->pos] == ',') {
                j->pos++;
                continue;
            }
            if (j->ptr[j->pos] == ']') {
                j->pos++;
                return 0;
            }
            return -1;
        }
    }
    if (c == 't' && j->pos + 4u <= j->len && memcmp(j->ptr + j->pos, "true", 4u) == 0) {
        j->pos += 4u;
        return 0;
    }
    if (c == 'f' && j->pos + 5u <= j->len && memcmp(j->ptr + j->pos, "false", 5u) == 0) {
        j->pos += 5u;
        return 0;
    }
    if (c == 'n' && j->pos + 4u <= j->len && memcmp(j->ptr + j->pos, "null", 4u) == 0) {
        j->pos += 4u;
        return 0;
    }
    return st_skip_number(j);
}

static inline void st_skip_ws(ScarJsonCursor* j) { scar_json_skip_ws(j); }
static inline int  st_parse_string(ScarJsonCursor* j, char* out, size_t cap) {
    return scar_json_parse_string(j, out, cap, NULL, 0);
}
static inline int  st_parse_u64(ScarJsonCursor* j, uint64_t* out) { return scar_json_parse_u64(j, out); }
static inline int  st_skip_value(ScarJsonCursor* j, int d) { return scar_json_skip_value(j, d); }

static int st_parse_tensor_entry(
    ScarJsonCursor* j,
    const char* name,
    uint64_t payload_len,
    ScarSafetensorsTensorInfo* out_info
) {
    memset(out_info, 0, sizeof(*out_info));
    size_t nlen = strlen(name);
    if (nlen == 0u || nlen >= sizeof(out_info->name)) return -1;
    memcpy(out_info->name, name, nlen + 1u);

    st_skip_ws(j);
    if (j->pos >= j->len || j->ptr[j->pos] != '{') return -1;
    j->pos++;

    int has_dtype = 0, has_shape = 0, has_offsets = 0;
    st_skip_ws(j);
    if (j->pos < j->len && j->ptr[j->pos] == '}') return -1; /* Empty tensor object invalid */

    for (;;) {
        char key[32];
        if (st_parse_string(j, key, sizeof(key)) != 0) return -1;
        st_skip_ws(j);
        if (j->pos >= j->len || j->ptr[j->pos] != ':') return -1;
        j->pos++;

        if (strcmp(key, "dtype") == 0) {
            if (has_dtype) return -1;
            char dt_str[32];
            if (st_parse_string(j, dt_str, sizeof(dt_str)) != 0) return -1;
            out_info->dtype = scar_st_parse_dtype_str(dt_str);
            if (out_info->dtype == SCAR_ST_DT_UNKNOWN) return -1;
            has_dtype = 1;
        } else if (strcmp(key, "shape") == 0) {
            if (has_shape) return -1;
            st_skip_ws(j);
            if (j->pos >= j->len || j->ptr[j->pos] != '[') return -1;
            j->pos++;
            st_skip_ws(j);
            uint32_t nd = 0u;
            uint64_t numel = 1ULL;
            if (j->pos < j->len && j->ptr[j->pos] == ']') {
                j->pos++;
            } else {
                for (;;) {
                    if (nd >= SCAR_ND_MAX_DIMS) return -1;
                    uint64_t d = 0ULL;
                    if (st_parse_u64(j, &d) != 0) return -1;
                    out_info->shape[nd++] = d;
                    if (scar_checked_mul_u64(numel, d, &numel) != 0) return -1;
                    st_skip_ws(j);
                    if (j->pos >= j->len) return -1;
                    if (j->ptr[j->pos] == ',') {
                        j->pos++;
                        continue;
                    }
                    if (j->ptr[j->pos] == ']') {
                        j->pos++;
                        break;
                    }
                    return -1;
                }
            }
            out_info->ndim  = nd;
            out_info->numel = numel;
            has_shape = 1;
        } else if (strcmp(key, "data_offsets") == 0) {
            if (has_offsets) return -1;
            st_skip_ws(j);
            if (j->pos >= j->len || j->ptr[j->pos] != '[') return -1;
            j->pos++;
            uint64_t s0 = 0ULL, s1 = 0ULL;
            if (st_parse_u64(j, &s0) != 0) return -1;
            st_skip_ws(j);
            if (j->pos >= j->len || j->ptr[j->pos] != ',') return -1;
            j->pos++;
            if (st_parse_u64(j, &s1) != 0) return -1;
            st_skip_ws(j);
            if (j->pos >= j->len || j->ptr[j->pos] != ']') return -1;
            j->pos++;
            out_info->data_start = s0;
            out_info->data_end   = s1;
            has_offsets = 1;
        } else {
            return -1; /* Reject unknown keys inside tensor descriptor */
        }

        st_skip_ws(j);
        if (j->pos >= j->len) return -1;
        if (j->ptr[j->pos] == ',') {
            j->pos++;
            continue;
        }
        if (j->ptr[j->pos] == '}') {
            j->pos++;
            break;
        }
        return -1;
    }

    if (!has_dtype || !has_shape || !has_offsets) return -1;
    if (out_info->data_start > out_info->data_end || out_info->data_end > payload_len) return -1;

    uint32_t dt_sz = scar_safetensors_dtype_bytes(out_info->dtype);
    uint64_t exp_bytes = 0ULL;
    if (dt_sz == 0u || scar_checked_mul_u64(out_info->numel, (uint64_t)dt_sz, &exp_bytes) != 0) {
        return -1;
    }
    if ((out_info->data_end - out_info->data_start) != exp_bytes) return -1;
    return 0;
}

static int st_cmp_name_ptr(const void* a, const void* b) {
    const char* sa = *(const char* const*)a;
    const char* sb = *(const char* const*)b;
    return strcmp(sa, sb);
}

int scar_safetensors_bind(const uint8_t* base, size_t byte_len, ScarSafetensorsView* out_view) {
    if (base == NULL || out_view == NULL || byte_len < 10u) return -1;
    memset(out_view, 0, sizeof(*out_view));
    out_view->mmap_view.fd = -1;

    uint64_t hlen = scar_ld_le64(base);
    if (hlen < 2ULL || hlen > SCAR_SAFETENSORS_MAX_HEADER_BYTES) return -1;
    if (hlen > (uint64_t)(byte_len - 8u)) return -1;

    uint64_t payload_len = (uint64_t)byte_len - 8ULL - hlen;
    ScarJsonCursor j;
    j.ptr = base + 8u;
    j.len = (size_t)hlen;
    j.pos = 0u;

    st_skip_ws(&j);
    if (j.pos >= j.len || j.ptr[j.pos] != '{') return -1;
    j.pos++;
    st_skip_ws(&j);

    ScarSafetensorsTensorInfo* list = NULL;
    uint32_t count = 0u;
    uint32_t cap = 0u;
    int seen_meta = 0;

    if (j.pos < j.len && j.ptr[j.pos] == '}') {
        j.pos++;
    } else {
        for (;;) {
            char name[SCAR_SAFETENSORS_MAX_NAME_LEN];
            if (st_parse_string(&j, name, sizeof(name)) != 0) {
                free(list);
                return -1;
            }
            st_skip_ws(&j);
            if (j.pos >= j.len || j.ptr[j.pos] != ':') {
                free(list);
                return -1;
            }
            j.pos++;

            if (strcmp(name, "__metadata__") == 0) {
                if (seen_meta) {
                    free(list);
                    return -1;
                }
                seen_meta = 1;
                if (st_skip_value(&j, 0) != 0) {
                    free(list);
                    return -1;
                }
            } else {
                if (count >= SCAR_SAFETENSORS_MAX_TENSORS) {
                    free(list);
                    return -1;
                }
                if (count == cap) {
                    uint32_t new_cap = (cap == 0u) ? 64u : (cap * 2u);
                    if (new_cap > SCAR_SAFETENSORS_MAX_TENSORS) new_cap = SCAR_SAFETENSORS_MAX_TENSORS;
                    ScarSafetensorsTensorInfo* nl = (ScarSafetensorsTensorInfo*)realloc(
                        list, (size_t)new_cap * sizeof(ScarSafetensorsTensorInfo));
                    if (nl == NULL) {
                        free(list);
                        return -1;
                    }
                    list = nl;
                    cap = new_cap;
                }
                if (st_parse_tensor_entry(&j, name, payload_len, &list[count]) != 0) {
                    free(list);
                    return -1;
                }
                count++;
            }

            st_skip_ws(&j);
            if (j.pos >= j.len) {
                free(list);
                return -1;
            }
            if (j.ptr[j.pos] == ',') {
                j.pos++;
                continue;
            }
            if (j.ptr[j.pos] == '}') {
                j.pos++;
                break;
            }
            free(list);
            return -1;
        }
    }

    st_skip_ws(&j);
    if (j.pos != j.len) {
        free(list);
        return -1; /* Reject trailing garbage in JSON header */
    }

    if (count > 1u) {
        const char** name_ptrs = (const char**)malloc((size_t)count * sizeof(const char*));
        if (name_ptrs == NULL) {
            free(list);
            return -1;
        }
        for (uint32_t i = 0u; i < count; ++i) name_ptrs[i] = list[i].name;
        qsort(name_ptrs, (size_t)count, sizeof(const char*), st_cmp_name_ptr);
        int dup = 0;
        for (uint32_t i = 1u; i < count; ++i) {
            if (strcmp(name_ptrs[i], name_ptrs[i - 1u]) == 0) {
                dup = 1;
                break;
            }
        }
        free(name_ptrs);
        if (dup) {
            free(list);
            return -1;
        }
    }

    if (count > 0u) {
        ScarSpan64* spans = (ScarSpan64*)malloc((size_t)count * sizeof(ScarSpan64));
        if (spans == NULL) {
            free(list);
            return -1;
        }
        size_t n_sp = 0u;
        for (uint32_t i = 0u; i < count; ++i) {
            if (list[i].data_end > list[i].data_start) {
                spans[n_sp++] = (ScarSpan64){list[i].data_start, list[i].data_end};
            }
        }
        int disj_ok = (n_sp <= 1u) ? 1 : scar_spans64_verify_disjoint(spans, n_sp);
        free(spans);
        if (!disj_ok) {
            free(list);
            return -1;
        }
    }

    out_view->base_ptr    = base;
    out_view->byte_len    = byte_len;
    out_view->header_len  = hlen;
    out_view->payload_ptr = base + 8u + (size_t)hlen;
    out_view->payload_len = payload_len;
    out_view->tensors     = list;
    out_view->num_tensors = count;
    return 0;
}

int scar_safetensors_open_mmap(const char* path, ScarSafetensorsView* out_view) {
    if (path == NULL || out_view == NULL) return -1;
    memset(out_view, 0, sizeof(*out_view));
    out_view->mmap_view.fd = -1;

    ScarMmapView mm;
    memset(&mm, 0, sizeof(mm));
    mm.fd = -1;
    if (scar_mmap_open(path, 0, &mm) != 0) return -1;

    if (scar_safetensors_bind((const uint8_t*)mm.base_ptr, mm.byte_len, out_view) != 0) {
        scar_mmap_close(&mm);
        return -1;
    }
    out_view->mmap_view = mm;
    out_view->owns_mmap = 1;
    return 0;
}

void scar_safetensors_close(ScarSafetensorsView* view) {
    if (view == NULL) return;
    free(view->tensors);
    if (view->owns_mmap) {
        scar_mmap_close(&view->mmap_view);
    }
    memset(view, 0, sizeof(*view));
    view->mmap_view.fd = -1;
}

const ScarSafetensorsTensorInfo* scar_safetensors_find(const ScarSafetensorsView* view, const char* name) {
    if (view == NULL || name == NULL || view->tensors == NULL) return NULL;
    for (uint32_t i = 0u; i < view->num_tensors; ++i) {
        if (strcmp(view->tensors[i].name, name) == 0) {
            return &view->tensors[i];
        }
    }
    return NULL;
}

/* OCP FP8 E4M3FN (1 sign, 4 exp bias 7, 3 mant; 0x7F/0xFF = NaN, no Inf) -> float32 */
static inline float scar_st_f8_e4m3_to_f32(uint8_t b) {
    uint32_t s = ((uint32_t)(b >> 7)) << 31;
    uint32_t e = ((uint32_t)b >> 3) & 0xFu;
    uint32_t m = (uint32_t)b & 0x7u;
    uint32_t f32_bits = 0u;
    if (e == 0xFu && m == 0x7u) {
        f32_bits = s | 0x7FC00000u; /* Quiet NaN */
    } else if (e == 0u) {
        if (m == 0u) {
            f32_bits = s;
        } else {
            int exp_shift = 121; /* 127 - 6 */
            while ((m & 0x8u) == 0u) {
                m <<= 1;
                exp_shift--;
            }
            m &= 0x7u;
            f32_bits = s | ((uint32_t)exp_shift << 23) | (m << 20);
        }
    } else {
        f32_bits = s | ((e + 120u) << 23) | (m << 20);
    }
    float out = 0.0f;
    memcpy(&out, &f32_bits, sizeof(out));
    return out;
}

int scar_safetensors_read_slice_f32(
    const ScarSafetensorsView* view,
    const ScarSafetensorsTensorInfo* info,
    uint64_t elem_offset,
    size_t elem_count,
    float* out_f32
) {
    if (view == NULL || info == NULL || view->payload_ptr == NULL) return -1;
    if (elem_offset > info->numel || (uint64_t)elem_count > info->numel - elem_offset) return -1;
    if (elem_count > 0u && out_f32 == NULL) return -1;
    if (info->data_start > info->data_end || info->data_end > view->payload_len) return -1;

    uint32_t dt_sz = scar_safetensors_dtype_bytes(info->dtype);
    uint64_t total_exp_bytes = 0ULL;
    if (dt_sz == 0u || scar_checked_mul_u64(info->numel, (uint64_t)dt_sz, &total_exp_bytes) != 0) return -1;
    if ((info->data_end - info->data_start) != total_exp_bytes) return -1;

    uint64_t slice_rel_off = 0ULL;
    uint64_t slice_bytes = 0ULL;
    if (scar_checked_mul_u64(elem_offset, (uint64_t)dt_sz, &slice_rel_off) != 0 ||
        scar_checked_mul_u64((uint64_t)elem_count, (uint64_t)dt_sz, &slice_bytes) != 0) {
        return -1;
    }
    uint64_t abs_off = info->data_start;
    if (scar_checked_add_u64(&abs_off, slice_rel_off) != 0) return -1;
    if (!scar_u64_fits_size_t(abs_off) || !scar_u64_fits_size_t(slice_bytes)) return -1;

    const uint8_t* p = view->payload_ptr + (size_t)abs_off;
    size_t n = elem_count;
    size_t out_bytes = 0u;
    if (scar_checked_mul_sz(n, sizeof(float), &out_bytes) != 0) return -1;
    if (n > 0u && scar_byte_ranges_overlap(out_f32, out_bytes, p, (size_t)slice_bytes)) return -1;

    switch (info->dtype) {
        case SCAR_ST_DT_BF16:
            for (size_t i = 0u; i < n; ++i) {
                uint32_t bits = (uint32_t)scar_ld_le16(p + i * 2u) << 16;
                memcpy(&out_f32[i], &bits, sizeof(uint32_t));
            }
            return 0;
        case SCAR_ST_DT_F16:
            for (size_t i = 0u; i < n; ++i) {
                out_f32[i] = scar_f16_bits_to_f32(scar_ld_le16(p + i * 2u));
            }
            return 0;
        case SCAR_ST_DT_F32:
            for (size_t i = 0u; i < n; ++i) {
                uint32_t bits = scar_ld_le32(p + i * 4u);
                memcpy(&out_f32[i], &bits, sizeof(uint32_t));
            }
            return 0;
        case SCAR_ST_DT_F64:
            for (size_t i = 0u; i < n; ++i) {
                uint64_t bits = scar_ld_le64(p + i * 8u);
                double d = 0.0;
                memcpy(&d, &bits, sizeof(d));
                out_f32[i] = (float)d;
            }
            return 0;
        case SCAR_ST_DT_F8_E4M3:
            for (size_t i = 0u; i < n; ++i) {
                out_f32[i] = scar_st_f8_e4m3_to_f32(p[i]);
            }
            return 0;
        case SCAR_ST_DT_F8_E5M2:
            for (size_t i = 0u; i < n; ++i) {
                out_f32[i] = scar_f16_bits_to_f32((uint16_t)((uint16_t)p[i] << 8));
            }
            return 0;
        case SCAR_ST_DT_I64:
            for (size_t i = 0u; i < n; ++i) {
                out_f32[i] = (float)scar_ld_le_i64(p + i * 8u);
            }
            return 0;
        case SCAR_ST_DT_U64:
            for (size_t i = 0u; i < n; ++i) {
                out_f32[i] = (float)scar_ld_le64(p + i * 8u);
            }
            return 0;
        case SCAR_ST_DT_I32:
            for (size_t i = 0u; i < n; ++i) {
                out_f32[i] = (float)scar_ld_le_i32(p + i * 4u);
            }
            return 0;
        case SCAR_ST_DT_U32:
            for (size_t i = 0u; i < n; ++i) {
                out_f32[i] = (float)scar_ld_le32(p + i * 4u);
            }
            return 0;
        case SCAR_ST_DT_I16:
            for (size_t i = 0u; i < n; ++i) {
                out_f32[i] = (float)scar_ld_le_i16(p + i * 2u);
            }
            return 0;
        case SCAR_ST_DT_U16:
            for (size_t i = 0u; i < n; ++i) {
                out_f32[i] = (float)scar_ld_le16(p + i * 2u);
            }
            return 0;
        case SCAR_ST_DT_I8:
            for (size_t i = 0u; i < n; ++i) {
                out_f32[i] = (float)(int8_t)p[i];
            }
            return 0;
        case SCAR_ST_DT_U8:
            for (size_t i = 0u; i < n; ++i) {
                out_f32[i] = (float)p[i];
            }
            return 0;
        case SCAR_ST_DT_BOOL:
            for (size_t i = 0u; i < n; ++i) {
                out_f32[i] = (p[i] != 0u) ? 1.0f : 0.0f;
            }
            return 0;
        default:
            return -1;
    }
}

int scar_safetensors_read_f32(
    const ScarSafetensorsView* view,
    const ScarSafetensorsTensorInfo* info,
    float* out_f32,
    size_t out_numel_cap
) {
    if (info == NULL || info->numel > (uint64_t)out_numel_cap) return -1;
    return scar_safetensors_read_slice_f32(view, info, 0ULL, (size_t)info->numel, out_f32);
}

int scar_safetensors_read_i64(
    const ScarSafetensorsView* view,
    const ScarSafetensorsTensorInfo* info,
    int64_t* out_i64,
    size_t out_numel_cap
) {
    if (view == NULL || info == NULL || view->payload_ptr == NULL) return -1;
    if (info->dtype != SCAR_ST_DT_I64) return -1;
    if (info->numel > (uint64_t)out_numel_cap) return -1;
    if (info->numel > 0ULL && out_i64 == NULL) return -1;
    if (info->data_start > info->data_end || info->data_end > view->payload_len) return -1;

    uint64_t exp_bytes = 0ULL;
    if (scar_checked_mul_u64(info->numel, 8ULL, &exp_bytes) != 0) return -1;
    if ((info->data_end - info->data_start) != exp_bytes) return -1;
    if (!scar_u64_fits_size_t(info->data_start) || !scar_u64_fits_size_t(exp_bytes)) return -1;

    const uint8_t* p = view->payload_ptr + (size_t)info->data_start;
    size_t n = (size_t)info->numel;
    size_t out_bytes = 0u;
    if (scar_checked_mul_sz(n, sizeof(int64_t), &out_bytes) != 0) return -1;
    if (n > 0u && scar_byte_ranges_overlap(out_i64, out_bytes, p, (size_t)exp_bytes)) return -1;

    for (size_t i = 0u; i < n; ++i) {
        out_i64[i] = scar_ld_le_i64(p + i * 8u);
    }
    return 0;
}
