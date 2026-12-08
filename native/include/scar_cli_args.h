/*
 * native/include/scar_cli_args.h
 *
 * Single-Source Law-10 Fail-Closed CLI Argument Parsers & Cosine LR Schedule
 * Shared across scar-cli, scar_lean, scar_train (CUDA), and scar_expand_isometric.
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
    if ((errno == ERANGE && (!isfinite(v) || v == 0.0)) || endp == s || *endp != '\0' ||
        !isfinite(v) || v < 0.0) {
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
    if (scar_cli_parse_u32_bounded(tag, flag, s, allow_zero ? 0u : 64u, 65472u, &v) != 0) {
        return -1;
    }
    if ((allow_zero && v == 0u) || (v >= 64u && (v & 63u) == 0u)) {
        *out_v = v;
        return 0;
    }
    fprintf(stderr, "%s '%s' (%u) must be an exact multiple of 64 in [64, 65472]\n",
            tag, flag ? flag : "", v);
    return -1;
}

/* Smooth deterministic cosine LR decay multiplier in [lr_min_scale, 1.0] (Zero-Gaussian) */
static inline float scar_cli_cosine_lr_scale(
    uint32_t step,
    uint32_t total_steps,
    int enable_cosine,
    float lr_min_scale
) {
    if (!enable_cosine || total_steps <= 1u) {
        return 1.0f;
    }
    float ms = scar_sanitize_f32(lr_min_scale);
    if (ms < 0.0f) ms = 0.0f;
    if (ms > 1.0f) ms = 1.0f;
    uint32_t s = (step >= total_steps) ? (total_steps - 1u) : step;
    double progress = (double)s / (double)(total_steps - 1u);
    double cos_val = 0.5 * (1.0 + cos(3.14159265358979323846 * progress));
    return (float)((double)ms + (1.0 - (double)ms) * cos_val);
}

/* Single-source "<stem>.sfield.scar" -> "<stem>.best.sfield.scar" path derivation (AGENTS.md §4.3) */
static inline int scar_cli_derive_best_sfield_path(
    const char* out_path,
    char* out_best,
    size_t cap
) {
    if (out_best != NULL && cap > 0u) out_best[0] = '\0';
    if (out_path == NULL || out_path[0] == '\0' || out_best == NULL || cap < 32u) {
        return -1;
    }
    const size_t plen = strlen(out_path);
    if (plen >= cap) {
        return -1;
    }
    int n = 0;
    if (plen > 12u && strcmp(out_path + plen - 12u, ".sfield.scar") == 0) {
        n = snprintf(out_best, cap, "%.*s.best.sfield.scar", (int)(plen - 12u), out_path);
    } else if (plen > 5u && strcmp(out_path + plen - 5u, ".scar") == 0) {
        n = snprintf(out_best, cap, "%.*s.best.scar", (int)(plen - 5u), out_path);
    } else {
        n = snprintf(out_best, cap, "%s.best.sfield.scar", out_path);
    }
    if (n <= 0 || (size_t)n >= cap) {
        out_best[0] = '\0';
        return -1;
    }
    return 0;
}

/* Single-source "<stem>.uscar" -> "<stem>.best.uscar" path derivation (AGENTS.md §4.3) */
static inline int scar_cli_derive_best_uscar_path(
    const char* uscar_path,
    char* out_best,
    size_t cap
) {
    if (out_best != NULL && cap > 0u) out_best[0] = '\0';
    if (uscar_path == NULL || uscar_path[0] == '\0' || out_best == NULL || cap < 16u) {
        return -1;
    }
    const size_t len = strlen(uscar_path);
    if (len >= cap) {
        return -1;
    }
    int n = 0;
    if (len > 6u && strcmp(uscar_path + len - 6u, ".uscar") == 0) {
        n = snprintf(out_best, cap, "%.*s.best.uscar", (int)(len - 6u), uscar_path);
    } else {
        n = snprintf(out_best, cap, "%s.best.uscar", uscar_path);
    }
    if (n <= 0 || (size_t)n >= cap) {
        out_best[0] = '\0';
        return -1;
    }
    return 0;
}

#ifdef __cplusplus
}
#endif

#endif /* SCAR_CLI_ARGS_H */
