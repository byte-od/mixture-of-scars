/*
 * native/include/core/scar_cli_args.h
 *
 * Single-Source Law-10 Fail-Closed CLI Argument Parsers & Path-Guard Helpers
 * Shared across scar-cli, scar_lean, scar-physics-bench, scar-qw4-*, and scar_expand_isometric.
 */

#ifndef SCAR_CLI_ARGS_H
#define SCAR_CLI_ARGS_H

#include "scar_math_2e.h"

#include <ctype.h>
#include <errno.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

static inline int scar_cli_parse_f32_nonneg(
    const char* prog_tag,
    const char* flag,
    const char* s,
    float* out_v
) {
    const char* tag = (prog_tag != NULL) ? prog_tag : "Error:";
    if (out_v == NULL || s == NULL || s[0] == '\0' || isspace((unsigned char)s[0]) ||
        s[0] == '-' || s[0] == '+' || (s[0] == '0' && (s[1] == 'x' || s[1] == 'X'))) {
        fprintf(stderr, "%s invalid numeric value for '%s' (got '%s')\n",
                tag, flag ? flag : "", s ? s : "(null)");
        return -1;
    }
    errno = 0;
    char* endp = NULL;
    float v = strtof(s, &endp);
    if ((errno == ERANGE && (!scar_isfinite_f32(v) || v == 0.0f)) || endp == s || *endp != '\0' ||
        !scar_isfinite_f32(v) || v < 0.0f) {
        fprintf(stderr, "%s '%s' requires a finite non-negative float (got '%s')\n",
                tag, flag ? flag : "", s);
        return -1;
    }
    if (v == 0.0f) v = 0.0f;
    *out_v = v;
    return 0;
}

static inline int scar_cli_parse_f64_nonneg(
    const char* prog_tag,
    const char* flag,
    const char* s,
    double* out_v
) {
    const char* tag = (prog_tag != NULL) ? prog_tag : "Error:";
    if (out_v == NULL || s == NULL || s[0] == '\0' || isspace((unsigned char)s[0]) ||
        s[0] == '-' || s[0] == '+' || (s[0] == '0' && (s[1] == 'x' || s[1] == 'X'))) {
        fprintf(stderr, "%s invalid numeric value for '%s' (got '%s')\n",
                tag, flag ? flag : "", s ? s : "(null)");
        return -1;
    }
    errno = 0;
    char* endp = NULL;
    double v = strtod(s, &endp);
    if ((errno == ERANGE && (!scar_isfinite_f64(v) || v == 0.0)) || endp == s || *endp != '\0' ||
        !scar_isfinite_f64(v) || v < 0.0) {
        fprintf(stderr, "%s '%s' requires a finite non-negative number (got '%s')\n",
                tag, flag ? flag : "", s);
        return -1;
    }
    if (v == 0.0) v = 0.0;
    *out_v = v;
    return 0;
}

static inline int scar_cli_parse_u64_bounded(
    const char* prog_tag,
    const char* flag,
    const char* s,
    uint64_t min_v,
    uint64_t max_v,
    uint64_t* out_v
) {
    const char* tag = (prog_tag != NULL) ? prog_tag : "Error:";
    if (out_v == NULL || s == NULL || s[0] == '\0' || isspace((unsigned char)s[0]) ||
        s[0] == '-' || s[0] == '+') {
        fprintf(stderr, "%s '%s' requires an unsigned integer in [%llu, %llu] (got '%s')\n",
                tag, flag ? flag : "", (unsigned long long)min_v, (unsigned long long)max_v,
                s ? s : "(null)");
        return -1;
    }
    errno = 0;
    char* endp = NULL;
    unsigned long long v = strtoull(s, &endp, 10);
    if (errno == ERANGE || endp == s || *endp != '\0' ||
        (uint64_t)v < min_v || (uint64_t)v > max_v) {
        fprintf(stderr, "%s '%s' requires an unsigned integer in [%llu, %llu] (got '%s')\n",
                tag, flag ? flag : "", (unsigned long long)min_v, (unsigned long long)max_v, s);
        return -1;
    }
    *out_v = (uint64_t)v;
    return 0;
}

static inline int scar_cli_parse_u32_bounded(
    const char* prog_tag,
    const char* flag,
    const char* s,
    uint32_t min_v,
    uint32_t max_v,
    uint32_t* out_v
) {
    const char* tag = (prog_tag != NULL) ? prog_tag : "Error:";
    if (out_v == NULL || s == NULL || s[0] == '\0' || isspace((unsigned char)s[0]) ||
        s[0] == '-' || s[0] == '+') {
        fprintf(stderr, "%s '%s' requires an unsigned integer in [%u, %u] (got '%s')\n",
                tag, flag ? flag : "", min_v, max_v, s ? s : "(null)");
        return -1;
    }
    errno = 0;
    char* endp = NULL;
    unsigned long v = strtoul(s, &endp, 10);
    if (errno == ERANGE || endp == s || *endp != '\0' ||
        v < (unsigned long)min_v || v > (unsigned long)max_v) {
        fprintf(stderr, "%s '%s' requires an unsigned integer in [%u, %u] (got '%s')\n",
                tag, flag ? flag : "", min_v, max_v, s);
        return -1;
    }
    *out_v = (uint32_t)v;
    return 0;
}

static inline int scar_cli_parse_i32_bounded(
    const char* prog_tag,
    const char* flag,
    const char* s,
    int min_v,
    int max_v,
    int* out_v
) {
    const char* tag = (prog_tag != NULL) ? prog_tag : "Error:";
    if (out_v == NULL || s == NULL || s[0] == '\0' || isspace((unsigned char)s[0])) {
        fprintf(stderr, "%s '%s' requires an integer in [%d, %d] (got '%s')\n",
                tag, flag ? flag : "", min_v, max_v, s ? s : "(null)");
        return -1;
    }
    errno = 0;
    char* endp = NULL;
    long v = strtol(s, &endp, 10);
    if (errno == ERANGE || endp == s || *endp != '\0' ||
        v < (long)min_v || v > (long)max_v) {
        fprintf(stderr, "%s '%s' requires an integer in [%d, %d] (got '%s')\n",
                tag, flag ? flag : "", min_v, max_v, s);
        return -1;
    }
    *out_v = (int)v;
    return 0;
}

static inline int scar_cli_parse_u32_mult64(
    const char* prog_tag,
    const char* flag,
    const char* s,
    int allow_zero,
    uint32_t* out_v
) {
    const char* tag = (prog_tag != NULL) ? prog_tag : "Error:";
    if (out_v == NULL) {
        fprintf(stderr, "%s missing output pointer for '%s'\n", tag, flag ? flag : "");
        return -1;
    }
    uint32_t v = 0u;
    if (scar_cli_parse_u32_bounded(tag, flag, s, allow_zero ? 0u : 64u, SCAR_MAX_DIM_ALIGN64, &v) != 0) {
        return -1;
    }
    if ((allow_zero && v == 0u) || (v >= 64u && (v & 63u) == 0u)) {
        *out_v = v;
        return 0;
    }
    fprintf(stderr, "%s '%s' (%u) must be an exact multiple of 64 in [64, %u]\n",
            tag, flag ? flag : "", v, SCAR_MAX_DIM_ALIGN64);
    return -1;
}

static inline int scar_cli_is_help_arg(const char* arg) {
    return (arg != NULL && (strcmp(arg, "--help") == 0 || strcmp(arg, "-h") == 0)) ? 1 : 0;
}

/* Returns 1 if arg is NULL, empty, a help flag (-h/--help), or a long option (--*). */
static inline int scar_cli_is_flag_or_help_arg(const char* arg) {
    return (arg == NULL || arg[0] == '\0' || scar_cli_is_help_arg(arg) ||
            (arg[0] == '-' && arg[1] == '-')) ? 1 : 0;
}

/* Law-10 fail-closed path option parser: rejects missing/empty values, -h/--help, and --* flags. */
static inline int scar_cli_parse_path_arg(
    const char* prog_tag,
    const char* flag,
    int argc,
    char** argv,
    int* io_idx,
    const char** out_path
) {
    const char* tag = (prog_tag != NULL) ? prog_tag : "Error:";
    if (io_idx == NULL || out_path == NULL || argv == NULL || argc <= 0 ||
        *io_idx < 0 || *io_idx >= argc - 1) {
        fprintf(stderr, "%s missing value for '%s'\n", tag, flag ? flag : "");
        return -1;
    }
    const char* val = argv[*io_idx + 1];
    if (scar_cli_is_flag_or_help_arg(val)) {
        fprintf(stderr, "%s '%s' requires a file path (got '%s')\n",
                tag, flag ? flag : "", (val != NULL) ? val : "(null)");
        return -1;
    }
    (*io_idx)++;
    *out_path = val;
    return 0;
}

static inline int scar_cli_parse_f32_bounded(
    const char* prog_tag,
    const char* flag,
    const char* s,
    float min_v,
    float max_v,
    float* out_v
) {
    const char* tag = (prog_tag != NULL) ? prog_tag : "Error:";
    if (out_v == NULL || !scar_isfinite_f32(min_v) || !scar_isfinite_f32(max_v) || min_v > max_v) {
        return -1;
    }
    float v = 0.0f;
    if (min_v >= 0.0f) {
        if (scar_cli_parse_f32_nonneg(tag, flag, s, &v) != 0) {
            return -1;
        }
    } else {
        if (s == NULL || s[0] == '\0' || isspace((unsigned char)s[0]) || s[0] == '+') {
            fprintf(stderr, "%s invalid numeric value for '%s' (got '%s')\n",
                    tag, flag ? flag : "", s ? s : "(null)");
            return -1;
        }
        const char* p = (s[0] == '-') ? (s + 1) : s;
        if (p[0] == '\0' || isspace((unsigned char)p[0]) || p[0] == '-' || p[0] == '+' ||
            (p[0] == '0' && (p[1] == 'x' || p[1] == 'X'))) {
            fprintf(stderr, "%s invalid numeric value for '%s' (got '%s')\n",
                    tag, flag ? flag : "", s);
            return -1;
        }
        errno = 0;
        char* endp = NULL;
        v = strtof(s, &endp);
        if ((errno == ERANGE && (!scar_isfinite_f32(v) || v == 0.0f)) ||
            endp == s || *endp != '\0' || !scar_isfinite_f32(v)) {
            fprintf(stderr, "%s '%s' requires a finite float in [%g, %g] (got '%s')\n",
                    tag, flag ? flag : "", (double)min_v, (double)max_v, s);
            return -1;
        }
        if (v == 0.0f) v = 0.0f;
    }
    if (v < min_v || v > max_v) {
        fprintf(stderr, "%s '%s' requires a finite float in [%g, %g] (got '%s')\n",
                tag, flag ? flag : "", (double)min_v, (double)max_v, s ? s : "(null)");
        return -1;
    }
    *out_v = v;
    return 0;
}

/* Single-source FP64-accumulated cosine similarity for float32 vectors (NaN/Inf & subnormal safe) */
static inline double scar_cosine_similarity_f32_f64(const float* a, const float* b, size_t n) {
    if (a == NULL || b == NULL || n == 0u) return 0.0;
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0u; i < n; ++i) {
        double da = (double)a[i];
        double db = (double)b[i];
        if (!scar_isfinite_f64(da) || !scar_isfinite_f64(db)) return 0.0;
        dot += da * db;
        na  += da * da;
        nb  += db * db;
    }
    if (!scar_isfinite_f64(dot) || !scar_isfinite_f64(na) || !scar_isfinite_f64(nb) ||
        !(na > SCAR_UNIT_NORM_SQ_EPS_F64) || !(nb > SCAR_UNIT_NORM_SQ_EPS_F64)) {
        return 0.0;
    }
    double denom = sqrt(na) * sqrt(nb);
    if (!scar_isfinite_f64(denom) || !(denom > 0.0)) return 0.0;
    double res = dot / denom;
    return scar_isfinite_f64(res) ? res : 0.0;
}

#ifdef __cplusplus
}
#endif

#endif /* SCAR_CLI_ARGS_H */
