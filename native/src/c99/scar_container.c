/*
 * native/src/c99/scar_container.c
 *
 * 64-Byte Aligned Zero-JSON / Zero-Pickle Binary Containers + Hardware/Table CRC32 + POSIX mmap:
 *   1. scar_crc32_compute (IEEE 802.3 0xEDB88320, ARMv8 CRC32 intrinsics + 256-entry table)
 *   2. scar_mmap_open / scar_mmap_close (MAP_SHARED writable / MAP_PRIVATE read-only)
 *   3. .scar v6 ("SCARv6\0\0") Sterbenz-Dekker 2^E + Gosset E8 / D4 VQ4 + uint64 Zero/NaN masks + 0-ULP spikes
 *   4. .stel ("SCARTEL1") Parameterized telemetry ring (unbounded num_layers & num_mos_experts)
 *   5. scar_default_config & scar_build_crystal_model_v9 (64B-aligned "SCARFDv9" crystal_only builder from T=0)
 */

#ifndef _FILE_OFFSET_BITS
#define _FILE_OFFSET_BITS 64
#endif
#if !defined(_POSIX_C_SOURCE) || _POSIX_C_SOURCE < 200809L
#define _POSIX_C_SOURCE 200809L
#endif
#if !defined(_XOPEN_SOURCE) || _XOPEN_SOURCE < 700
#define _XOPEN_SOURCE 700
#endif
#ifdef __APPLE__
#ifndef _DARWIN_C_SOURCE
#define _DARWIN_C_SOURCE 1
#endif
#endif

#include "scar_math_2e.h"
#include "scar_model_layout.h"
#include "scar_scientific_codec.h"

#include <fcntl.h>
#include "scar_codec_internal.h"
#include <errno.h>
#include <float.h>
#include <limits.h>
#include <math.h>
#include <sched.h>
#include <stdarg.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#ifndef PATH_MAX
#define PATH_MAX 4096
#endif

#if defined(__ARM_FEATURE_CRC32)
#include <arm_acle.h>
#endif

/* ============================================================================
 * 1. IEEE 802.3 CRC32 (0xEDB88320) — Hardware ARMv8 CRC32 or 256-Entry Table
 * ============================================================================ */

#if !defined(__ARM_FEATURE_CRC32)
static uint32_t g_crc32_lut[8][256];
static int g_crc32_state = 0; /* 0 = uninit, 1 = building, 2 = ready */

static void scar_init_crc32_lut(void) {
    if (__atomic_load_n(&g_crc32_state, __ATOMIC_ACQUIRE) == 2) return;
    int expected = 0;
    if (__atomic_compare_exchange_n(&g_crc32_state, &expected, 1, 0, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
        for (uint32_t i = 0; i < 256u; ++i) {
            uint32_t c = i;
            for (int b = 0; b < 8; ++b) {
                c = (c & 1u) ? ((c >> 1) ^ 0xEDB88320u) : (c >> 1);
            }
            g_crc32_lut[0][i] = c;
        }
        for (uint32_t i = 0; i < 256u; ++i) {
            uint32_t c = g_crc32_lut[0][i];
            for (int k = 1; k < 8; ++k) {
                c = g_crc32_lut[0][c & 0xFFu] ^ (c >> 8);
                g_crc32_lut[k][i] = c;
            }
        }
        __atomic_store_n(&g_crc32_state, 2, __ATOMIC_RELEASE);
    } else {
        while (__atomic_load_n(&g_crc32_state, __ATOMIC_ACQUIRE) != 2) {
            sched_yield();
        }
    }
}
#endif

uint32_t scar_crc32_compute(const void* data, size_t len, uint32_t seed) {
    if (data == NULL || len == 0) {
        return seed;
    }
    uint32_t crc = ~seed;
    const uint8_t* p = (const uint8_t*)data;

#if defined(__ARM_FEATURE_CRC32)
    /* IEEE 802.3 polynomial 0xEDB88320 hardware instructions (__crc32d/w/h/b) */
    while (len >= 8u) {
        crc = __crc32d(crc, scar_ld_u64(p));
        p += 8u;
        len -= 8u;
    }
    if (len >= 4u) {
        crc = __crc32w(crc, scar_ld_u32(p));
        p += 4u;
        len -= 4u;
    }
    if (len >= 2u) {
        crc = __crc32h(crc, scar_ld_u16(p));
        p += 2u;
        len -= 2u;
    }
    if (len >= 1u) {
        crc = __crc32b(crc, *p);
    }
#else
    /* Slicing-by-8 IEEE 802.3 CRC32 (~4.5 GB/s on little-endian x86_64) */
    scar_init_crc32_lut();
    while (len >= 8u) {
        uint32_t lo = scar_ld_u32(p);
        uint32_t hi = scar_ld_u32(p + 4u);
        lo ^= crc;
        crc = g_crc32_lut[7][lo & 0xFFu] ^
              g_crc32_lut[6][(lo >> 8) & 0xFFu] ^
              g_crc32_lut[5][(lo >> 16) & 0xFFu] ^
              g_crc32_lut[4][(lo >> 24) & 0xFFu] ^
              g_crc32_lut[3][hi & 0xFFu] ^
              g_crc32_lut[2][(hi >> 8) & 0xFFu] ^
              g_crc32_lut[1][(hi >> 16) & 0xFFu] ^
              g_crc32_lut[0][(hi >> 24) & 0xFFu];
        p += 8u;
        len -= 8u;
    }
    for (size_t i = 0; i < len; ++i) {
        crc = (crc >> 8) ^ g_crc32_lut[0][(crc ^ p[i]) & 0xFFu];
    }
#endif
    return ~crc;
}

/* ============================================================================
 * 2. POSIX Zero-Copy Mmap Helper
 * ============================================================================ */

int scar_dst_path_reject_nonreg(const char* dst_path) {
    if (dst_path == NULL || dst_path[0] == '\0') {
        errno = EINVAL;
        return -1;
    }
    struct stat st;
    errno = 0;
    if (lstat(dst_path, &st) == 0) {
        if (!S_ISREG(st.st_mode)) {
            errno = EINVAL;
            return -1; /* Reject existing symlinks, directories, FIFOs before atomic writes (Law 10) */
        }
        return 0;
    }
    if (errno != ENOENT) {
        return -1; /* Fail closed on ELOOP / EACCES / ENOTDIR (preserving errno) */
    }
    return 0;
}

int scar_read_exact_fd(int fd, void* dst, size_t len) {
    if (fd < 0 || (len > 0u && dst == NULL)) return -1;
    uint8_t* p = (uint8_t*)dst;
    size_t got = 0u;
    while (got < len) {
        size_t rem = len - got;
        size_t req = (rem > SCAR_POSIX_IO_MAX_CHUNK) ? SCAR_POSIX_IO_MAX_CHUNK : rem;
        ssize_t n = read(fd, p + got, req);
        if (n < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (n == 0) return -1; /* unexpected EOF */
        got += (size_t)n;
    }
    return 0;
}

typedef char scar_assert_container_off_t_64b[(sizeof(off_t) >= 8) ? 1 : -1];

int scar_pread_exact_fd(int fd, void* dst, size_t len, uint64_t off64, uint64_t file_len) {
    if (fd < 0 || dst == NULL || len == 0u) return -1;
    if (!scar_range_in_bounds_u64(off64, (uint64_t)len, file_len)) return -1;
    const uint64_t max_off = (sizeof(off_t) >= 8u) ? (uint64_t)INT64_MAX : (uint64_t)INT32_MAX;
    if (off64 > max_off || (uint64_t)len > max_off - off64) return -1;
    uint8_t* p = (uint8_t*)dst;
    size_t done = 0u;
    while (done < len) {
        size_t rem = len - done;
        size_t req = (rem > SCAR_POSIX_IO_MAX_CHUNK) ? SCAR_POSIX_IO_MAX_CHUNK : rem;
        ssize_t got = pread(fd, p + done, req, (off_t)(off64 + (uint64_t)done));
        if (got < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (got == 0) return -1; /* unexpected EOF / concurrent truncation */
        done += (size_t)got;
    }
    return 0;
}

int scar_fd_enable_direct_nocache(int fd) {
    if (fd < 0) return -1;
#ifdef F_RDAHEAD
    (void)fcntl(fd, F_RDAHEAD, 0);
#endif
#ifdef F_NOCACHE
    return (fcntl(fd, F_NOCACHE, 1) == 0) ? 0 : -1;
#else
    return -1;
#endif
}

int scar_verify_eof_fd(int fd) {
    if (fd < 0) return -1;
    uint8_t extra = 0u;
    ssize_t eof_r = 0;
    do {
        eof_r = read(fd, &extra, 1u);
    } while (eof_r < 0 && errno == EINTR);
    return (eof_r == 0) ? 0 : -1;
}

int scar_open_regular_nofollow_at_fd(
    int dir_fd,
    const char* rel_name,
    int require_single_link,
    uint64_t* out_size
) {
    if (out_size != NULL) *out_size = 0ULL;
    if (rel_name == NULL || rel_name[0] == '\0') return -1;
    struct stat lst;
    if (fstatat(dir_fd, rel_name, &lst, AT_SYMLINK_NOFOLLOW) != 0 || !S_ISREG(lst.st_mode)) return -1;
    if (require_single_link && lst.st_nlink != 1) return -1;
    int oflags = O_RDONLY | O_NONBLOCK;
#ifdef O_NOFOLLOW
    oflags |= O_NOFOLLOW;
#endif
#ifdef O_CLOEXEC
    oflags |= O_CLOEXEC;
#endif
    int fd = openat(dir_fd, rel_name, oflags);
    if (fd < 0) return -1;
    struct stat st;
    if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) ||
        st.st_dev != lst.st_dev || st.st_ino != lst.st_ino || st.st_size < 0 ||
        (require_single_link && st.st_nlink != 1)) {
        close(fd);
        return -1;
    }
    int cur_fl = fcntl(fd, F_GETFL);
    if (cur_fl < 0 || fcntl(fd, F_SETFL, cur_fl & ~O_NONBLOCK) != 0) {
        close(fd);
        return -1;
    }
    if (out_size != NULL) *out_size = (uint64_t)st.st_size;
    return fd;
}

int scar_open_regular_nofollow_fd(const char* path, uint64_t* out_size) {
    return scar_open_regular_nofollow_at_fd(AT_FDCWD, path, 0, out_size);
}

int scar_read_regular_file_bounded_ex(
    const char* path,
    size_t min_bytes,
    size_t max_bytes,
    int nofollow,
    uint8_t** out_buf,
    size_t* out_len
) {
    if (out_buf != NULL) *out_buf = NULL;
    if (out_len != NULL) *out_len = 0u;
    if (path == NULL || out_buf == NULL || out_len == NULL || min_bytes > max_bytes) return -1;
    uint64_t sz64 = 0ULL;
    int fd = (nofollow != 0)
        ? scar_open_regular_nofollow_fd(path, &sz64)
        : scar_open_regular_fd(path, 0, &sz64);
    if (fd < 0) return -1;
    if (!scar_u64_fits_size_t(sz64) || sz64 < (uint64_t)min_bytes || sz64 > (uint64_t)max_bytes ||
        (size_t)sz64 >= SIZE_MAX) {
        close(fd);
        return -1;
    }
    size_t sz = (size_t)sz64;
    uint8_t* buf = (uint8_t*)malloc(sz + 1u);
    if (buf == NULL) {
        close(fd);
        return -1;
    }
    if (sz > 0u && scar_read_exact_fd(fd, buf, sz) != 0) {
        free(buf);
        close(fd);
        return -1;
    }
    buf[sz] = 0u;
    /* Reject concurrent file growth: verify EOF immediately after expected bytes */
    int eof_ok = scar_verify_eof_fd(fd);
    close(fd);
    if (eof_ok != 0) {
        free(buf);
        return -1;
    }
    *out_buf = buf;
    *out_len = sz;
    return 0;
}

int scar_read_regular_file_bounded(
    const char* path,
    size_t min_bytes,
    size_t max_bytes,
    uint8_t** out_buf,
    size_t* out_len
) {
    return scar_read_regular_file_bounded_ex(path, min_bytes, max_bytes, 1, out_buf, out_len);
}

int scar_open_regular_fd(const char* path, int writable, uint64_t* out_size) {
    if (out_size != NULL) {
        *out_size = 0ULL;
    }
    if (path == NULL || path[0] == '\0') {
        return -1;
    }
    int oflags = (writable ? O_RDWR : O_RDONLY) | O_NONBLOCK;
    int fd = open(path, oflags);
    if (fd < 0) {
        return -1;
    }
    struct stat st;
    if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < 0) {
        close(fd);
        return -1;
    }
    int cur_fl = fcntl(fd, F_GETFL);
    if (cur_fl < 0 || fcntl(fd, F_SETFL, cur_fl & ~O_NONBLOCK) != 0) {
        close(fd);
        return -1;
    }
    if (out_size != NULL) {
        *out_size = (uint64_t)st.st_size;
    }
    return fd;
}

FILE* scar_fopen_regular_ro(const char* path) {
    int fd = scar_open_regular_fd(path, 0, NULL);
    if (fd < 0) {
        return NULL;
    }
    FILE* f = fdopen(fd, "rb");
    if (f == NULL) {
        close(fd);
        return NULL;
    }
    return f;
}

int scar_file_is_absent_enoent(const char* path) {
    if (path == NULL || path[0] == '\0') {
        return 0; /* Fail-closed: never treat NULL/empty as cleanly absent */
    }
    struct stat st;
    errno = 0;
    return (lstat(path, &st) != 0 && errno == ENOENT) ? 1 : 0;
}

int scar_mmap_adopt_fd(int fd, uint64_t sz64, int writable, ScarMmapView* out_view) {
    scar_mmap_view_init(out_view);
    struct stat st;
    const int is_reg = (fd >= 0 && fstat(fd, &st) == 0 && S_ISREG(st.st_mode)) ? 1 : 0;
    if (!is_reg || out_view == NULL || sz64 == 0ULL || !scar_u64_fits_size_t(sz64) ||
        st.st_size <= 0 || (uint64_t)st.st_size != sz64) {
        /* Never clobber live non-regular stdio FDs (0..2) if caller accidentally passed fd=0! */
        if (fd >= 0 && (fd > STDERR_FILENO || is_reg)) close(fd);
        return -1;
    }
#ifdef O_NONBLOCK
    int cur_fl = fcntl(fd, F_GETFL);
    if (cur_fl < 0 || ((cur_fl & O_NONBLOCK) != 0 && fcntl(fd, F_SETFL, cur_fl & ~O_NONBLOCK) != 0)) {
        close(fd);
        return -1;
    }
#endif

    size_t sz = (size_t)sz64;
    int prot = writable ? (PROT_READ | PROT_WRITE) : PROT_READ;
    int mflags = writable ? MAP_SHARED : MAP_PRIVATE;
    void* ptr = mmap(NULL, sz, prot, mflags, fd, 0);
    if (ptr == MAP_FAILED) {
        close(fd);
        return -1;
    }

    out_view->base_ptr = ptr;
    out_view->byte_len = sz;
    out_view->fd = fd;
    out_view->writable = writable ? 1 : 0;
    return 0;
}

int scar_mmap_open(const char* path, int writable, ScarMmapView* out_view) {
    scar_mmap_view_init(out_view);
    if (path == NULL || out_view == NULL) {
        return -1;
    }

    uint64_t sz64 = 0ULL;
    int fd = scar_open_regular_fd(path, writable, &sz64);
    if (fd < 0) {
        return -1;
    }
    return scar_mmap_adopt_fd(fd, sz64, writable, out_view);
}

void scar_mmap_close(ScarMmapView* view) {
    if (view == NULL) {
        return;
    }
    if (view->base_ptr != NULL && view->base_ptr != MAP_FAILED && view->byte_len > 0) {
        if (view->writable) {
            msync(view->base_ptr, view->byte_len, MS_SYNC);
        }
        munmap(view->base_ptr, view->byte_len);
    }
    if (view->fd >= 0) {
        close(view->fd);
    }
    scar_mmap_view_init(view);
}

typedef struct ScarCanonPathInfo {
    char   canon[PATH_MAX];
    size_t suffix_off;
    size_t missing_depth;
    int    has_ancestor_id;
    int    case_insensitive;
    dev_t  ancestor_dev;
    ino_t  ancestor_ino;
} ScarCanonPathInfo;

static int scar_fs_ancestor_case_insensitive(const char* ancestor_path) {
#ifdef _PC_CASE_SENSITIVE
    long cs = pathconf(ancestor_path, _PC_CASE_SENSITIVE);
    if (cs == 0L) return 1;
    if (cs == 1L) return 0;
#endif
#ifdef __APPLE__
    (void)ancestor_path;
    return 1;
#else
    (void)ancestor_path;
    return 0;
#endif
}

static int scar_ascii_strcasecmp(const char* s1, const char* s2) {
    while (*s1 != '\0' && *s2 != '\0') {
        unsigned char c1 = (unsigned char)*s1++;
        unsigned char c2 = (unsigned char)*s2++;
        if (c1 >= 'A' && c1 <= 'Z') c1 = (unsigned char)(c1 + ('a' - 'A'));
        if (c2 >= 'A' && c2 <= 'Z') c2 = (unsigned char)(c2 + ('a' - 'A'));
        if (c1 != c2) return (int)c1 - (int)c2;
    }
    return (int)(unsigned char)*s1 - (int)(unsigned char)*s2;
}

static int scar_ascii_strncasecmp(const char* s1, const char* s2, size_t n) {
    for (size_t i = 0u; i < n; ++i) {
        unsigned char c1 = (unsigned char)s1[i];
        unsigned char c2 = (unsigned char)s2[i];
        if (c1 >= 'A' && c1 <= 'Z') c1 = (unsigned char)(c1 + ('a' - 'A'));
        if (c2 >= 'A' && c2 <= 'Z') c2 = (unsigned char)(c2 + ('a' - 'A'));
        if (c1 != c2) return (int)c1 - (int)c2;
        if (c1 == '\0') return 0;
    }
    return 0;
}

static int scar_canonicalize_path_ex(const char* path, ScarCanonPathInfo* out_info) {
    if (path == NULL || path[0] == '\0' || out_info == NULL) return -1;
    memset(out_info, 0, sizeof(*out_info));
    size_t plen = strlen(path);
    if (plen >= PATH_MAX) return -1;

    char res[PATH_MAX];
    char rem[PATH_MAX];
    size_t res_len = 0u;
    size_t rem_len = 0u;
    if (path[0] == '/') {
        res[0] = '/';
        res[1] = '\0';
        res_len = 1u;
        memcpy(rem, path + 1, plen); /* includes NUL */
        rem_len = plen - 1u;
    } else {
        if (realpath(".", res) == NULL) return -1;
        res_len = strlen(res);
        if (res_len == 0u || res_len >= PATH_MAX) return -1;
        memcpy(rem, path, plen + 1u);
        rem_len = plen;
    }

    int hops = 0;
    size_t missing_depth = 0u;
    int res_is_non_dir = 0;
    size_t rem_pos = 0u;

    while (rem_pos < rem_len) {
        int saw_slash = 0;
        while (rem_pos < rem_len && rem[rem_pos] == '/') {
            saw_slash = 1;
            ++rem_pos;
        }
        if (rem_pos >= rem_len) {
            if (saw_slash && res_is_non_dir) return -1;
            break;
        }
        size_t comp_start = rem_pos;
        while (rem_pos < rem_len && rem[rem_pos] != '/') {
            ++rem_pos;
        }
        size_t comp_len = rem_pos - comp_start;
        const char* comp = rem + comp_start;

        if (comp_len == 1u && comp[0] == '.') {
            if (res_is_non_dir) return -1;
            continue;
        }
        if (comp_len == 2u && comp[0] == '.' && comp[1] == '.') {
            if (res_is_non_dir) return -1;
            if (missing_depth > 0u) {
                --missing_depth;
            }
            if (res_len > 1u) {
                size_t slash_pos = res_len - 1u;
                while (slash_pos > 0u && res[slash_pos] != '/') {
                    --slash_pos;
                }
                res_len = (slash_pos == 0u) ? 1u : slash_pos;
                res[res_len] = '\0';
            }
            continue;
        }

        if (res_is_non_dir) return -1;

        size_t prev_res_len = res_len;
        size_t need_slash = (res_len > 1u) ? 1u : 0u;
        if (res_len + need_slash + comp_len >= PATH_MAX) return -1;
        if (need_slash) res[res_len++] = '/';
        memcpy(res + res_len, comp, comp_len);
        res_len += comp_len;
        res[res_len] = '\0';

        if (missing_depth > 0u) {
            ++missing_depth;
            continue;
        }

        struct stat lst;
        if (lstat(res, &lst) != 0) {
            if (errno == ENOENT) {
                missing_depth = 1u;
                continue;
            }
            return -1;
        }

        if (S_ISLNK(lst.st_mode)) {
            if (++hops > 128) return -1;
            char link_buf[PATH_MAX + 1];
            ssize_t rl = readlink(res, link_buf, sizeof(link_buf));
            if (rl <= 0 || (size_t)rl >= PATH_MAX) return -1;
            size_t l_len = (size_t)rl;
            link_buf[l_len] = '\0';

            int had_tail_slash = (rem_pos < rem_len && rem[rem_pos] == '/');
            while (rem_pos < rem_len && rem[rem_pos] == '/') {
                ++rem_pos;
            }
            size_t tail_len = rem_len - rem_pos;

            char next_rem[PATH_MAX];
            size_t next_len = 0u;
            const char* l_src = link_buf;
            if (link_buf[0] == '/') {
                res[0] = '/';
                res[1] = '\0';
                res_len = 1u;
                missing_depth = 0u;
                res_is_non_dir = 0;
                while (*l_src == '/') {
                    ++l_src;
                    --l_len;
                }
            } else {
                res_len = prev_res_len;
                res[res_len] = '\0';
            }
            if (l_len >= sizeof(next_rem)) return -1;
            if (l_len > 0u) {
                memcpy(next_rem, l_src, l_len);
                next_len = l_len;
            }
            if (tail_len > 0u) {
                if (next_len > 0u && next_rem[next_len - 1u] != '/') {
                    if (next_len + 1u >= sizeof(next_rem)) return -1;
                    next_rem[next_len++] = '/';
                }
                if (next_len + tail_len >= sizeof(next_rem)) return -1;
                memcpy(next_rem + next_len, rem + rem_pos, tail_len);
                next_len += tail_len;
            } else if (had_tail_slash && next_len > 0u && next_rem[next_len - 1u] != '/') {
                if (next_len + 1u >= sizeof(next_rem)) return -1;
                next_rem[next_len++] = '/';
            }
            next_rem[next_len] = '\0';
            memcpy(rem, next_rem, next_len + 1u);
            rem_len = next_len;
            rem_pos = 0u;
            continue;
        }

        if (!S_ISDIR(lst.st_mode)) {
            res_is_non_dir = 1;
        }
    }

    if (res_len >= sizeof(out_info->canon)) return -1;
    memcpy(out_info->canon, res, res_len + 1u);
    out_info->missing_depth = missing_depth;

    struct stat ast;
    if (missing_depth == 0u) {
        out_info->suffix_off = res_len;
        if (stat(res, &ast) != 0 && lstat(res, &ast) != 0) {
            return -1;
        }
        out_info->has_ancestor_id = 1;
        out_info->ancestor_dev = ast.st_dev;
        out_info->ancestor_ino = ast.st_ino;
        out_info->case_insensitive = scar_fs_ancestor_case_insensitive(res);
    } else {
        size_t split = res_len;
        for (size_t d = 0u; d < missing_depth; ++d) {
            while (split > 0u && res[split - 1u] != '/') {
                --split;
            }
            if (split == 0u) return -1;
            --split;
        }
        out_info->suffix_off = split + 1u;
        size_t anc_len = (split == 0u) ? 1u : split;
        char saved_ch = res[anc_len];
        res[anc_len] = '\0';
        if (stat(res, &ast) != 0) {
            res[anc_len] = saved_ch;
            return -1;
        }
        out_info->has_ancestor_id = 1;
        out_info->ancestor_dev = ast.st_dev;
        out_info->ancestor_ino = ast.st_ino;
        out_info->case_insensitive = scar_fs_ancestor_case_insensitive(res);
        res[anc_len] = saved_ch;
    }
    return 0;
}

int scar_paths_may_alias(const char* a, const char* b) {
    if (a == NULL || b == NULL || a[0] == '\0' || b[0] == '\0') return 0;
    if (strcmp(a, b) == 0) return 1;

    struct stat sa, sb;
    if (stat(a, &sa) == 0 && stat(b, &sb) == 0) {
        if (sa.st_dev == sb.st_dev && sa.st_ino == sb.st_ino) {
            return 1;
        }
    }
    struct stat la, lb;
    if (lstat(a, &la) == 0 && lstat(b, &lb) == 0) {
        if (la.st_dev == lb.st_dev && la.st_ino == lb.st_ino) {
            return 1;
        }
    }

    ScarCanonPathInfo ia, ib;
    /* Fail closed (1) if either non-empty path is unresolvable (e.g. symlink loop, ENOTDIR, or PATH_MAX overflow) */
    if (scar_canonicalize_path_ex(a, &ia) != 0 ||
        scar_canonicalize_path_ex(b, &ib) != 0) {
        return 1;
    }
    if (strcmp(ia.canon, ib.canon) == 0) {
        return 1;
    }
    if (ia.has_ancestor_id && ib.has_ancestor_id &&
        ia.missing_depth == ib.missing_depth &&
        ia.ancestor_dev == ib.ancestor_dev &&
        ia.ancestor_ino == ib.ancestor_ino) {
        if (ia.missing_depth == 0u) {
            return 1;
        }
        const char* sa_suf = ia.canon + ia.suffix_off;
        const char* sb_suf = ib.canon + ib.suffix_off;
        if (strcmp(sa_suf, sb_suf) == 0) {
            return 1;
        }
        if ((ia.case_insensitive || ib.case_insensitive) &&
            scar_ascii_strcasecmp(sa_suf, sb_suf) == 0) {
            return 1;
        }
    }
    return 0;
}

int scar_path_in_dir_may_alias(const char* out_path, const char* dir_path) {
    if (out_path == NULL || out_path[0] == '\0' || dir_path == NULL || dir_path[0] == '\0') {
        return 1; /* Fail-closed */
    }
    if (scar_paths_may_alias(out_path, dir_path)) {
        return 1;
    }
    ScarCanonPathInfo io, id;
    /* Fail closed (1) if either path cannot be canonicalized (symlink loop, ENOTDIR, PATH_MAX) */
    if (scar_canonicalize_path_ex(out_path, &io) != 0 ||
        scar_canonicalize_path_ex(dir_path, &id) != 0) {
        return 1;
    }
    size_t dlen = strlen(id.canon);
    size_t olen = strlen(io.canon);
    if (dlen == 0u) {
        return 1;
    }
    if (dlen == 1u && id.canon[0] == '/') {
        return 1; /* Root directory contains every canonical path */
    }
    int ci = (id.case_insensitive || io.case_insensitive) ? 1 : 0;
    if (olen >= dlen) {
        int eq = ci ? (scar_ascii_strncasecmp(io.canon, id.canon, dlen) == 0)
                    : (strncmp(io.canon, id.canon, dlen) == 0);
        if (eq && (io.canon[dlen] == '\0' || io.canon[dlen] == '/')) {
            return 1;
        }
    }
    return 0;
}

int scar_open_unique_tmp_fd(const char* dst_path, char* out_tmp_path, size_t tmp_cap) {
    if (dst_path == NULL || dst_path[0] == '\0' || out_tmp_path == NULL || tmp_cap < 32u) {
        return -1;
    }
    static uint64_t s_tmp_seq = 0ULL;
    uint64_t pid_u = (uint64_t)(unsigned long)getpid();
    for (uint32_t attempt = 0u; attempt < 32u; ++attempt) {
        uint64_t seq = __atomic_fetch_add(&s_tmp_seq, 1ULL, __ATOMIC_RELAXED) + 1ULL;
        uint64_t tag = scar_splitmix64(
            (pid_u << 32) ^ seq ^ ((uint64_t)attempt * 0x517CC1B727220A95ULL)
        );
        int n = snprintf(
            out_tmp_path,
            tmp_cap,
            "%s.tmp.%lu.%016llx",
            dst_path,
            (unsigned long)pid_u,
            (unsigned long long)tag
        );
        if (n <= 0 || (size_t)n >= tmp_cap) {
            return -1;
        }
        int fd = open(out_tmp_path, O_CREAT | O_EXCL | O_WRONLY | O_NOFOLLOW, 0644);
        if (fd >= 0) {
            return fd;
        }
        if (errno != EEXIST) {
            return -1;
        }
    }
    return -1;
}

static int scar_write_buffer_atomic_impl(
    const char* dst_path,
    const void* data,
    size_t byte_len,
    int exclusive,
    uint64_t* out_dev,
    uint64_t* out_ino
) {
    if (dst_path == NULL || dst_path[0] == '\0') return -1;
    if (data == NULL && byte_len > 0u) return -1;
    size_t dlen = strlen(dst_path);
    size_t tmp_cap = 0u;
    if (scar_checked_add_sz(dlen, 64u, &tmp_cap) != 0) return -1;
    char* tmp_path = (char*)malloc(tmp_cap);
    if (tmp_path == NULL) return -1;

    int fd = scar_open_unique_tmp_fd(dst_path, tmp_path, tmp_cap);
    if (fd < 0) {
        free(tmp_path);
        return -1;
    }
    int rc = 0;
    struct stat st_tmp;
    memset(&st_tmp, 0, sizeof(st_tmp));
    if (byte_len > 0u && scar_write_all_fd(fd, data, byte_len) != 0) {
        rc = -1;
    }
    if (rc == 0 && fsync(fd) != 0) {
        rc = -1;
    }
    if (rc == 0 && exclusive != 0 && fstat(fd, &st_tmp) != 0) {
        rc = -1;
    }
    if (close(fd) != 0) {
        rc = -1;
    }
    if (rc != 0) {
        unlink(tmp_path);
        free(tmp_path);
        return -1;
    }
    if (exclusive != 0) {
        int link_rc = link(tmp_path, dst_path);
        int saved_errno = errno;
        unlink(tmp_path);
        free(tmp_path);
        if (link_rc != 0) {
            return (saved_errno == EEXIST) ? -2 : -1;
        }
        if (out_dev != NULL) *out_dev = (uint64_t)st_tmp.st_dev;
        if (out_ino != NULL) *out_ino = (uint64_t)st_tmp.st_ino;
        return 0;
    }
    if (rename(tmp_path, dst_path) != 0) {
        unlink(tmp_path);
        free(tmp_path);
        return -1;
    }
    free(tmp_path);
    return 0;
}

int scar_write_buffer_atomic(const char* dst_path, const void* data, size_t byte_len) {
    return scar_write_buffer_atomic_impl(dst_path, data, byte_len, 0, NULL, NULL);
}

int scar_write_buffer_atomic_excl(
    const char* dst_path,
    const void* data,
    size_t byte_len,
    uint64_t* out_dev,
    uint64_t* out_ino
) {
    return scar_write_buffer_atomic_impl(dst_path, data, byte_len, 1, out_dev, out_ino);
}

int scar_copy_file_atomic(const char* src_path, const char* dst_path) {
    if (src_path == NULL || dst_path == NULL || src_path[0] == '\0' || dst_path[0] == '\0') return -1;
    if (scar_paths_may_alias(src_path, dst_path)) return -1;

    size_t dlen = strlen(dst_path);
    size_t tmp_cap = 0u;
    if (scar_checked_add_sz(dlen, 64u, &tmp_cap) != 0) return -1;
    char* tmp_path = (char*)malloc(tmp_cap);
    if (tmp_path == NULL) return -1;

    int fd_in = scar_open_regular_fd(src_path, 0, NULL);
    if (fd_in < 0) {
        free(tmp_path);
        return -1;
    }

    int fd_out = scar_open_unique_tmp_fd(dst_path, tmp_path, tmp_cap);
    if (fd_out < 0) {
        close(fd_in);
        free(tmp_path);
        return -1;
    }
    uint8_t* buf = (uint8_t*)malloc(65536u);
    if (buf == NULL) {
        close(fd_out);
        close(fd_in);
        unlink(tmp_path);
        free(tmp_path);
        return -1;
    }
    int rc = 0;
    for (;;) {
        ssize_t nr = read(fd_in, buf, 65536u);
        if (nr < 0) {
            if (errno == EINTR) continue;
            rc = -1;
            break;
        }
        if (nr == 0) break;
        if (scar_write_all_fd(fd_out, buf, (size_t)nr) != 0) {
            rc = -1;
            break;
        }
    }
    free(buf);
    if (rc == 0 && fsync(fd_out) != 0) rc = -1;
    if (close(fd_out) != 0) rc = -1;
    close(fd_in);
    if (rc != 0) {
        unlink(tmp_path);
        free(tmp_path);
        return -1;
    }
    if (rename(tmp_path, dst_path) != 0) {
        unlink(tmp_path);
        free(tmp_path);
        return -1;
    }
    free(tmp_path);
    return 0;
}

const char* scar_resolve_tmpdir(void) {
    const char* env_test = getenv("SCAR_TEST_TMPDIR");
    if (env_test != NULL && env_test[0] != '\0') {
        (void)mkdir(env_test, 0755);
        return env_test;
    }
    if (access("/tmp", W_OK) == 0) {
        return "/tmp";
    }
    const char* env_sys = getenv("TMPDIR");
    if (env_sys != NULL && env_sys[0] != '\0' && access(env_sys, W_OK) == 0) {
        return env_sys;
    }
    (void)mkdir("build", 0755);
    (void)mkdir("build/test_tmp", 0755);
    if (access("build/test_tmp", W_OK) == 0) {
        return "build/test_tmp";
    }
    return ".";
}

int scar_make_tmp_path(char* out_path, size_t out_cap, const char* filename) {
    if (out_path == NULL || out_cap < 4u || filename == NULL || filename[0] == '\0') {
        return -1;
    }
    while (*filename == '/') {
        ++filename;
    }
    if (filename[0] == '\0') {
        return -1;
    }
    const char* dir = scar_resolve_tmpdir();
    size_t dlen = strlen(dir);
    while (dlen > 1u && dir[dlen - 1u] == '/') {
        --dlen;
    }
    size_t flen = strlen(filename);
    if (dlen >= out_cap || flen >= out_cap - dlen - 1u) {
        out_path[0] = '\0';
        return -1;
    }
    memcpy(out_path, dir, dlen);
    out_path[dlen] = '/';
    memcpy(out_path + dlen + 1u, filename, flen + 1u);
    return 0;
}

int scar_fmt_tmp_path(char* out_path, size_t out_cap, const char* fmt, ...) {
    if (out_path == NULL || out_cap < 4u || fmt == NULL) {
        return -1;
    }
    char name[256];
    va_list ap;
    va_start(ap, fmt);
    int n = vsnprintf(name, sizeof(name), fmt, ap);
    va_end(ap);
    if (n <= 0 || (size_t)n >= sizeof(name)) {
        out_path[0] = '\0';
        return -1;
    }
    return scar_make_tmp_path(out_path, out_cap, name);
}

int scar_write_all_fd(int fd, const void* buf, size_t len) {
    const uint8_t* p = (const uint8_t*)buf;
    size_t rem = len;
    while (rem > 0) {
        size_t chunk = (rem > SCAR_POSIX_IO_MAX_CHUNK) ? SCAR_POSIX_IO_MAX_CHUNK : rem;
        ssize_t nw = write(fd, p, chunk);
        if (nw < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (nw == 0) return -1;
        p += (size_t)nw;
        rem -= (size_t)nw;
    }
    return 0;
}

/* ============================================================================
 * 3. .scar v6 Block Codec Container ("SCARv6\0\0") Serialize & Deserialize
 *    Supports 1D (bit-identical legacy) and 2D Unified Scar ("SC2DSCAR")
 *    Canonical E8 & D4/F4 LUTs and Block-64 Quantizer live in scar_codec_simd.c
 * ============================================================================ */

typedef struct {
    uint32_t idx;
    uint32_t exact_bits;
} ScarSpikeExactV6;

size_t scar_v6_max_encoded_bytes(size_t numel) {
    if (numel == 0u || numel > 0x7FFFFFFFULL) {
        return 0u;
    }
    size_t n_blocks = (numel + 63u) >> 6;
    if (n_blocks == 0u) n_blocks = 1u;
    uint64_t fixed_part64 = 64ULL
        + SCAR_ALIGN64_U64((uint64_t)n_blocks * 16ULL)
        + SCAR_ALIGN64_U64((uint64_t)n_blocks * (uint64_t)sizeof(float))
        + SCAR_ALIGN64_U64((uint64_t)n_blocks * 3ULL * (uint64_t)sizeof(uint64_t))
        + 128ULL;
    if (fixed_part64 > (uint64_t)UINT32_MAX) {
        return 0u;
    }
    size_t spikes_raw = 0u, spikes_aligned = 0u, total_b = 0u;
    if (scar_checked_mul_sz(numel, sizeof(ScarSpikeExactV6), &spikes_raw) != 0 ||
        scar_checked_align_pow2_sz(spikes_raw, 64u, &spikes_aligned) != 0 ||
        scar_checked_add_sz((size_t)fixed_part64, spikes_aligned, &total_b) != 0) {
        return 0u;
    }
    return total_b;
}

static size_t scar_v6_emit_raw_bypass_common(
    const float* src,
    size_t numel,
    int is_2d,
    uint32_t rows,
    uint32_t cols,
    int use_e8,
    float max_rel_err,
    uint8_t* dst,
    size_t dst_cap
) {
    if (numel == 0u || numel > 0x7FFFFFFFULL) {
        return 0u;
    }
    const uint64_t payload_off64 = is_2d ? 128ULL : 64ULL;
    const uint64_t raw_bytes64   = (uint64_t)numel * (uint64_t)sizeof(float);
    const uint64_t raw_aligned64 = SCAR_ALIGN64_U64(raw_bytes64);
    const uint64_t raw_total64   = payload_off64 + raw_aligned64;
    if (raw_total64 > (uint64_t)UINT32_MAX || raw_total64 > (uint64_t)dst_cap) {
        return 0u;
    }
    const size_t payload_off = (size_t)payload_off64;
    const size_t raw_bytes   = (size_t)raw_bytes64;
    const size_t raw_aligned = (size_t)raw_aligned64;
    const size_t raw_total   = (size_t)raw_total64;

    memcpy(dst + payload_off, src, raw_bytes);
    if (raw_aligned > raw_bytes) {
        memset(dst + payload_off + raw_bytes, 0, raw_aligned - raw_bytes);
    }

    if (is_2d) {
        ScarV6Scar2DHeader h2d;
        memset(&h2d, 0, sizeof(h2d));
        memcpy(h2d.magic2d, "SC2DSCAR", 8u);
        h2d.version2d = 3u;
        h2d.rows      = rows;
        h2d.cols      = cols;
        memcpy(dst + 64u, &h2d, sizeof(h2d));
    }

    ScarContainerHeaderV6 hdr;
    memset(&hdr, 0, sizeof(hdr));
    memcpy(hdr.magic, "SCARv6\0\0", 8u);
    hdr.version         = 6u;
    hdr.codec_mode      = (uint32_t)use_e8;
    hdr.num_blocks      = (uint32_t)((numel + 63u) >> 6);
    hdr.orig_numel      = (uint32_t)numel;
    hdr.num_spikes      = 0u;
    hdr.flags           = SCAR_V6_FLAG_RAW_BYPASS | (is_2d ? SCAR_V6_FLAG_2D_SCAR : 0u);
    hdr.global_scale_2e = 1.0f;
    hdr.codes_offset    = (uint32_t)payload_off;
    hdr.max_rel_err     = max_rel_err;
    hdr.scales_offset   = 0u;
    hdr.masks_offset    = 0u;
    hdr.spikes_offset   = 0u;
    scar_seal_header64_crc32(dst, raw_total, &hdr, &hdr.payload_crc32, &hdr.hdr_crc32);
    return raw_total;
}

static size_t scar_v6_emit_raw_bypass_1d(
    const float* src,
    size_t numel,
    int use_e8,
    float max_rel_err,
    uint8_t* dst,
    size_t dst_cap
) {
    return scar_v6_emit_raw_bypass_common(src, numel, 0, 0u, 0u, use_e8, max_rel_err, dst, dst_cap);
}

static size_t scar_v6_emit_raw_bypass_2d_v3(
    const float* src,
    uint32_t rows,
    uint32_t cols,
    int use_e8,
    float max_rel_err,
    uint8_t* dst,
    size_t dst_cap
) {
    uint64_t numel64 = (uint64_t)rows * (uint64_t)cols;
    if (numel64 == 0ULL || numel64 > 0x7FFFFFFFULL) {
        return 0u;
    }
    return scar_v6_emit_raw_bypass_common(src, (size_t)numel64, 1, rows, cols, use_e8, max_rel_err, dst, dst_cap);
}

/* Parallel Block-64 workers for .scar v6 1D & SC2DSCAR v3 encode/decode (0 extra arena bytes, 0-ULP 1T == MT) */
typedef struct {
    const float*     src;
    uint8_t*         dst;
    uint8_t*         codes_ptr;
    ScarSpikeExactV6* spikes_tmp;
    size_t           numel;
    size_t           num_blocks;
    size_t           code_bytes_per_blk;
    size_t           scales_off;
    size_t           masks_off;
    int              use_e8;
    int              is_all_zero;
    int              any_nan;
    int              any_neg_zero;
    float            s1;
    float            s2;
    float            inv_s1;
    float            inv_s2;
    float            amax;
    float            max_rel_err;
} ScarV6Enc1DCtx;

static void scar_v6_enc1d_blk_worker(size_t blk, size_t total, void* user_ctx) {
    (void)total;
    ScarV6Enc1DCtx* ctx = (ScarV6Enc1DCtx*)user_ctx;
    size_t base_idx = blk << 6;
    size_t valid_len = ctx->numel - base_idx;
    if (valid_len > 64u) valid_len = 64u;

    float x_scaled[64];
    uint64_t zm = 0ULL;
    uint64_t nm = 0ULL;
    uint64_t nzm = 0ULL;
    double sum_sq = 0.0;

    for (size_t i = 0u; i < 64u; ++i) {
        if (i < valid_len) {
            uint32_t bits = scar_ld_u32(&ctx->src[base_idx + i]);
            uint32_t mag = bits & 0x7FFFFFFFu;
            if (mag > 0x7F800000u) {
                nm |= (1ULL << i);
                x_scaled[i] = 0.0f;
            } else if (mag == 0x7F800000u) {
                x_scaled[i] = 0.0f;
            } else if (mag == 0u) {
                zm |= (1ULL << i);
                if (bits == SCAR_IEEE_F32_NEG_ZERO_BITS) nzm |= (1ULL << i);
                x_scaled[i] = 0.0f;
            } else {
                float raw = ctx->src[base_idx + i];
                float xs = ctx->is_all_zero ? 0.0f : ((raw * ctx->s1) * ctx->s2);
                x_scaled[i] = xs;
                sum_sq += (double)xs * (double)xs;
            }
        } else {
            zm |= (1ULL << i);
            x_scaled[i] = 0.0f;
        }
    }
    scar_st_u64(ctx->dst + ctx->masks_off + blk * sizeof(uint64_t), zm);
    if (ctx->any_nan) {
        scar_st_u64(ctx->dst + ctx->masks_off + (ctx->num_blocks + blk) * sizeof(uint64_t), nm);
    }
    if (ctx->any_neg_zero) {
        size_t nzm_plane = ctx->any_nan ? 2u : 1u;
        scar_st_u64(ctx->dst + ctx->masks_off + (nzm_plane * ctx->num_blocks + blk) * sizeof(uint64_t), nzm);
    }

    float rec_scaled[64];
    float blk_scale = 0.0f;
    if (sum_sq <= 0.0 || ctx->is_all_zero) {
        blk_scale = 0.0f;
        memset(rec_scaled, 0, sizeof(rec_scaled));
    } else {
        scar_quantize_block64_f32(
            x_scaled, ctx->use_e8, 0,
            ctx->codes_ptr + blk * ctx->code_bytes_per_blk,
            &blk_scale, rec_scaled
        );
    }
    scar_st_f32(ctx->dst + ctx->scales_off + blk * sizeof(float), blk_scale);

    for (size_t i = 0u; i < valid_len; ++i) {
        size_t flat_idx = base_idx + i;
        ctx->spikes_tmp[flat_idx].idx = UINT32_MAX;
        ctx->spikes_tmp[flat_idx].exact_bits = 0u;
        uint32_t orig_bits = scar_ld_u32(&ctx->src[flat_idx]);
        if ((nm >> i) & 1ULL) {
            if (ctx->max_rel_err < 1.0f && orig_bits != SCAR_IEEE_F32_QNAN_BITS) {
                ctx->spikes_tmp[flat_idx].idx = (uint32_t)flat_idx;
                ctx->spikes_tmp[flat_idx].exact_bits = orig_bits;
            }
            continue;
        }
        float orig = ctx->src[flat_idx];
        uint32_t mag = orig_bits & 0x7FFFFFFFu;

        float rec_val;
        if ((zm >> i) & 1ULL) {
            rec_val = ((nzm >> i) & 1ULL) ? scar_bits_to_f32(SCAR_IEEE_F32_NEG_ZERO_BITS) : 0.0f;
        } else if (ctx->is_all_zero) {
            rec_val = 0.0f;
        } else {
            double rd = ((double)rec_scaled[i] * (double)ctx->inv_s1) * (double)ctx->inv_s2;
            rec_val = scar_clamp_f64_to_f32(rd);
        }

        int need_spike = 0;
        if (mag == 0x7F800000u) {
            need_spike = 1;
        } else if (ctx->max_rel_err <= 0.0f) {
            if (scar_f32_to_bits(rec_val) != orig_bits) need_spike = 1;
        } else {
            double err = fabs((double)rec_val - (double)orig);
            double ref = (ctx->amax > 0.0f) ? (double)ctx->amax : SCAR_FLT_TRUE_MIN_F64;
            if (err > (double)ctx->max_rel_err * ref) need_spike = 1;
        }
        if (need_spike) {
            ctx->spikes_tmp[flat_idx].idx = (uint32_t)flat_idx;
            ctx->spikes_tmp[flat_idx].exact_bits = orig_bits;
        }
    }
}

typedef struct {
    const float*     src;
    const float*     residual_eq;
    const uint8_t*   ta_tmp;
    const uint8_t*   tb_tmp;
    const float*     gamma_ranks;
    const float*     row_mq;
    const int16_t*   row_exp2;
    const float*     row_amax;
    const float*     col_mq;
    const int16_t*   col_exp2;
    const float*     col_amax;
    uint8_t*         codes_ptr;
    float*           scales_ptr;
    uint64_t*        zero_masks;
    uint64_t*        nan_masks;
    uint64_t*        neg_zero_masks;
    ScarSpikeExactV6* spikes_tmp;
    size_t           numel;
    size_t           code_bytes_per_blk;
    uint32_t         cols;
    uint32_t         padded_cols;
    uint32_t         blocks_per_row;
    uint32_t         eff_rank;
    int              use_e8;
    float            max_rel_err;
} ScarV6Enc2DCtx;

static inline void scar_v6_blk_geom(
    size_t blk,
    size_t numel,
    uint32_t cols,
    uint32_t padded_cols,
    uint32_t blocks_per_row,
    uint32_t* out_row,
    uint32_t* out_col0,
    size_t* out_base,
    size_t* out_valid
) {
    if (padded_cols > 0u) {
        uint32_t blk_row = (uint32_t)(blk / (size_t)blocks_per_row);
        uint32_t blk_cb  = (uint32_t)(blk - (size_t)blk_row * (size_t)blocks_per_row);
        uint32_t col0    = blk_cb << 6;
        size_t   valid   = (size_t)(cols - col0);
        if (valid > 64u) valid = 64u;
        *out_row   = blk_row;
        *out_col0  = col0;
        *out_base  = (size_t)blk_row * (size_t)cols + (size_t)col0;
        *out_valid = valid;
    } else {
        size_t base  = blk << 6;
        size_t valid = numel - base;
        if (valid > 64u) valid = 64u;
        *out_row   = 0u;
        *out_col0  = 0u;
        *out_base  = base;
        *out_valid = valid;
    }
}

static inline void scar_v6_eval_scar_blk64(
    const uint8_t* ta_ptr,
    const uint8_t* tb_ptr,
    const float* gamma_ranks_buf,
    uint32_t cols,
    uint32_t padded_cols,
    uint32_t blk_row,
    uint32_t col0,
    size_t base_idx,
    size_t valid_len,
    uint32_t scar_rank,
    int any_hi_gamma,
    float out_scar_f32[64],
    double out_scar_f64[64]
) {
    if (any_hi_gamma) {
        memset(out_scar_f64, 0, valid_len * sizeof(double));
    } else {
        memset(out_scar_f32, 0, valid_len * sizeof(float));
    }
    if (scar_rank == 0u || ta_ptr == NULL || tb_ptr == NULL) return;
    if (!any_hi_gamma) {
        if (padded_cols > 0u) {
            scar_eval_2d_ternary_scar_slice_ranks_f32(
                ta_ptr, tb_ptr, (const uint8_t*)gamma_ranks_buf,
                blk_row, col0, (uint32_t)valid_len, cols, scar_rank, out_scar_f32
            );
        } else {
            size_t pos = 0u;
            while (pos < valid_len) {
                size_t fidx = base_idx + pos;
                uint32_t row = (uint32_t)(fidx / (size_t)cols);
                uint32_t col = (uint32_t)(fidx - (size_t)row * (size_t)cols);
                uint32_t rem_row = cols - col;
                uint32_t run = (uint32_t)(valid_len - pos);
                if (run > rem_row) run = rem_row;
                scar_eval_2d_ternary_scar_slice_ranks_f32(
                    ta_ptr, tb_ptr, (const uint8_t*)gamma_ranks_buf,
                    row, col, run, cols, scar_rank, out_scar_f32 + pos
                );
                pos += run;
            }
        }
        return;
    }
    uint32_t ta_row_b = scar_ternary_row_bytes(cols);
    uint32_t tb_row_b = scar_ternary_row_bytes(scar_rank);
    for (size_t i = 0u; i < valid_len; ++i) {
        uint32_t row = (padded_cols > 0u) ? blk_row : (uint32_t)((base_idx + i) / (size_t)cols);
        uint32_t col = (padded_cols > 0u) ? (col0 + (uint32_t)i) : (uint32_t)((base_idx + i) - (size_t)row * (size_t)cols);
        const uint8_t* tb_row = tb_ptr + (size_t)row * (size_t)tb_row_b;
        double acc = 0.0;
        for (uint32_t k = 0u; k < scar_rank; ++k) {
            double bv = (double)scar_unpack_ternary_elem(tb_row, (size_t)k);
            if (bv == 0.0) continue;
            double av = (double)scar_unpack_ternary_elem(ta_ptr + (size_t)k * (size_t)ta_row_b, (size_t)col);
            if (av != 0.0) acc += (bv * av) * (double)gamma_ranks_buf[k];
        }
        out_scar_f64[i] = acc;
    }
}

static void scar_v6_enc2d_blk_worker(size_t blk, size_t total, void* user_ctx) {
    (void)total;
    ScarV6Enc2DCtx* ctx = (ScarV6Enc2DCtx*)user_ctx;
    uint32_t blk_row = 0u, col0 = 0u;
    size_t   base_idx = 0u, valid_len = 0u;
    scar_v6_blk_geom(blk, ctx->numel, ctx->cols, ctx->padded_cols, ctx->blocks_per_row,
                     &blk_row, &col0, &base_idx, &valid_len);

    float x_scaled[64];
    memset(x_scaled, 0, sizeof(x_scaled));
    uint64_t zm = 0ULL;
    uint64_t nm = 0ULL;
    uint64_t nzm = 0ULL;
    int blk_nonzero = 0;

    for (size_t i = 0u; i < valid_len; ++i) {
        uint32_t obits = scar_ld_u32(&ctx->src[base_idx + i]);
        uint32_t mag = obits & 0x7FFFFFFFu;
        if (mag > 0x7F800000u) {
            nm |= (1ULL << i);
            x_scaled[i] = 0.0f;
        } else if (mag == 0x7F800000u) {
            x_scaled[i] = 0.0f;
        } else if (mag == 0u) {
            zm |= (1ULL << i);
            if (obits == SCAR_IEEE_F32_NEG_ZERO_BITS) nzm |= (1ULL << i);
            x_scaled[i] = 0.0f;
        } else {
            float rv = ctx->residual_eq[base_idx + i];
            x_scaled[i] = rv;
            if (rv != 0.0f) blk_nonzero = 1;
        }
    }
    for (size_t i = valid_len; i < 64u; ++i) zm |= (1ULL << i);
    ctx->zero_masks[blk] = zm;
    if (ctx->nan_masks != NULL) ctx->nan_masks[blk] = nm;
    if (ctx->neg_zero_masks != NULL) ctx->neg_zero_masks[blk] = nzm;

    float rec_scaled[64];
    if (!blk_nonzero) {
        ctx->scales_ptr[blk] = 0.0f;
        memset(ctx->codes_ptr + blk * ctx->code_bytes_per_blk, 0, ctx->code_bytes_per_blk);
        memset(rec_scaled, 0, sizeof(rec_scaled));
    } else {
        scar_quantize_block64_f32(
            x_scaled, ctx->use_e8, 1,
            ctx->codes_ptr + blk * ctx->code_bytes_per_blk,
            &ctx->scales_ptr[blk], rec_scaled
        );
    }

    float scar_blk[64];
    scar_v6_eval_scar_blk64(
        ctx->ta_tmp, ctx->tb_tmp, ctx->gamma_ranks, ctx->cols, ctx->padded_cols,
        blk_row, col0, base_idx, valid_len, ctx->eff_rank, 0, scar_blk, NULL
    );

    for (size_t i = 0u; i < valid_len; ++i) {
        size_t flat_idx = base_idx + i;
        ctx->spikes_tmp[flat_idx].idx = UINT32_MAX;
        ctx->spikes_tmp[flat_idx].exact_bits = 0u;
        uint32_t row = (ctx->padded_cols > 0u) ? blk_row : (uint32_t)(flat_idx / (size_t)ctx->cols);
        uint32_t col = (ctx->padded_cols > 0u) ? (col0 + (uint32_t)i) : (uint32_t)(flat_idx - (size_t)row * (size_t)ctx->cols);
        uint32_t orig_bits = scar_ld_u32(&ctx->src[flat_idx]);
        if ((nm >> i) & 1ULL) {
            if (ctx->max_rel_err < 1.0f && orig_bits != SCAR_IEEE_F32_QNAN_BITS) {
                ctx->spikes_tmp[flat_idx].idx = (uint32_t)flat_idx;
                ctx->spikes_tmp[flat_idx].exact_bits = orig_bits;
            }
            continue;
        }
        float orig = ctx->src[flat_idx];
        uint32_t mag = orig_bits & 0x7FFFFFFFu;

        float rec_val;
        if ((zm >> i) & 1ULL) {
            rec_val = ((nzm >> i) & 1ULL) ? scar_bits_to_f32(SCAR_IEEE_F32_NEG_ZERO_BITS) : 0.0f;
        } else {
            double eq_val = (double)rec_scaled[i] + (double)scar_blk[i];
            rec_val = scar_unscale_bilateral_2e_f64(
                eq_val, ctx->row_mq[row], ctx->row_exp2[row], ctx->col_mq[col], ctx->col_exp2[col]
            );
        }

        int need_spike = 0;
        if (mag == 0x7F800000u) {
            need_spike = 1;
        } else if (ctx->max_rel_err <= 0.0f) {
            if (scar_f32_to_bits(rec_val) != orig_bits) need_spike = 1;
        } else {
            double err = fabs((double)rec_val - (double)orig);
            double abs_orig = fabs((double)orig);
            double col_cap = (ctx->col_amax[col] > 0.0f) ? (double)ctx->col_amax[col] : 0.0;
            double row_cap = (ctx->row_amax[row] > 0.0f) ? (double)ctx->row_amax[row] : 0.0;
            double axis_cap = (row_cap > 0.0 && col_cap > 0.0)
                ? ((row_cap < col_cap) ? row_cap : col_cap)
                : ((col_cap > 0.0) ? col_cap : row_cap);
            double local_ref = scar_scale_pow2_f64(
                (double)ctx->row_mq[row] * (double)ctx->col_mq[col],
                (int)ctx->row_exp2[row] + (int)ctx->col_exp2[col]
            );
            double elem_ref = scar_bilateral_rel_elem_ref_f64(
                abs_orig, local_ref, axis_cap, (double)ctx->max_rel_err
            );
            if (err > (double)ctx->max_rel_err * elem_ref) need_spike = 1;
        }
        if (need_spike) {
            ctx->spikes_tmp[flat_idx].idx = (uint32_t)flat_idx;
            ctx->spikes_tmp[flat_idx].exact_bits = orig_bits;
        }
    }
}

typedef struct {
    const uint8_t*  codes_ptr;
    const float*    scales_ptr;
    const uint64_t* zero_masks;
    const uint64_t* nan_masks;
    const uint64_t* neg_zero_masks;
    const uint8_t*  ta_ptr;
    const uint8_t*  tb_ptr;
    const float*    gamma_ranks_buf;
    const float*    row_mq;
    const int16_t*  row_exp2;
    const float*    col_mq;
    const int16_t*  col_exp2;
    float*          dst;
    size_t          numel;
    size_t          num_blocks;
    uint32_t        cols;
    uint32_t        padded_cols;
    uint32_t        blocks_per_row;
    uint32_t        scar_rank;
    int             is_2d;
    int             is_v3;
    int             any_hi_gamma;
    int             use_e8;
    float           v1_gamma_scar;
    float           inv_s1;
    float           inv_s2;
} ScarV6DecBlkCtx;

static void scar_v6_dec_blk_worker(size_t blk, size_t total, void* user_ctx) {
    (void)total;
    ScarV6DecBlkCtx* ctx = (ScarV6DecBlkCtx*)user_ctx;
    uint32_t blk_row = 0u, col0 = 0u;
    size_t   base_idx = 0u, valid_len = 0u;
    scar_v6_blk_geom(blk, ctx->numel, ctx->cols,
                     (ctx->is_2d && ctx->is_v3) ? ctx->padded_cols : 0u,
                     ctx->blocks_per_row, &blk_row, &col0, &base_idx, &valid_len);

    float buf64[64];
    double blk_post_sc = 1.0;
    float sc = ctx->scales_ptr[blk];
    const int split_sc = (fabsf(sc) > SCAR_BSCALE_SPLIT_THRESH_F32) ? 1 : 0;
    float one_sc = 1.0f;
    int64_t gather_idx = split_sc ? 0 : (int64_t)blk;
    const uint8_t* g_codes = split_sc
        ? (ctx->codes_ptr + (blk << (ctx->use_e8 ? 3u : 4u)))
        : ctx->codes_ptr;
    const float* g_scales = split_sc ? &one_sc : ctx->scales_ptr;
    const uint64_t* g_zmasks = split_sc
        ? ((ctx->zero_masks != NULL) ? (ctx->zero_masks + blk) : NULL)
        : ctx->zero_masks;
    const size_t g_nblk = split_sc ? 1u : ctx->num_blocks;
    if (ctx->use_e8) {
        scar_e8_blocks_gather_bounded_f32(g_codes, g_scales, g_zmasks, g_nblk, &gather_idx, 1u, buf64);
    } else {
        scar_d4_blocks_gather_bounded_f32(g_codes, g_scales, g_zmasks, g_nblk, &gather_idx, 1u, buf64);
    }
    if (split_sc) {
        blk_post_sc = (double)sc;
    }

    uint64_t zm  = ctx->zero_masks[blk];
    uint64_t nm  = (ctx->nan_masks != NULL) ? ctx->nan_masks[blk] : 0ULL;
    uint64_t nzm = (ctx->neg_zero_masks != NULL) ? ctx->neg_zero_masks[blk] : 0ULL;

    if (ctx->is_2d) {
        float  scar_blk[64];
        double scar_blk_f64[64];
        const uint32_t eff_padded = ctx->is_v3 ? ctx->padded_cols : 0u;
        const int use_f64 = (ctx->is_v3 && ctx->any_hi_gamma) ? 1 : 0;
        scar_v6_eval_scar_blk64(
            ctx->ta_ptr, ctx->tb_ptr, ctx->gamma_ranks_buf, ctx->cols, eff_padded,
            blk_row, col0, base_idx, valid_len, ctx->scar_rank, use_f64,
            scar_blk, scar_blk_f64
        );
        for (size_t i = 0u; i < valid_len; ++i) {
            size_t flat_idx = base_idx + i;
            uint32_t row = (eff_padded > 0u) ? blk_row : (uint32_t)(flat_idx / (size_t)ctx->cols);
            uint32_t col = (eff_padded > 0u) ? (col0 + (uint32_t)i) : (uint32_t)(flat_idx - (size_t)row * (size_t)ctx->cols);
            if ((nm >> i) & 1ULL) {
                ctx->dst[flat_idx] = scar_bits_to_f32(SCAR_IEEE_F32_QNAN_BITS);
            } else if ((zm >> i) & 1ULL) {
                ctx->dst[flat_idx] = ((nzm >> i) & 1ULL) ? scar_bits_to_f32(SCAR_IEEE_F32_NEG_ZERO_BITS) : 0.0f;
            } else if (ctx->is_v3) {
                double sc_val = use_f64 ? scar_blk_f64[i] : (double)scar_blk[i];
                double eq_val = (double)buf64[i] * blk_post_sc + sc_val;
                ctx->dst[flat_idx] = scar_unscale_bilateral_2e_f64(
                    eq_val, ctx->row_mq[row], ctx->row_exp2[row], ctx->col_mq[col], ctx->col_exp2[col]
                );
            } else {
                double eq_val = (double)buf64[i] * blk_post_sc + (double)scar_blk[i] * (double)ctx->v1_gamma_scar;
                ctx->dst[flat_idx] = scar_unscale_bilateral_2e_f64(
                    eq_val, 1.0f, 0, ctx->col_mq[col], ctx->col_exp2[col]
                );
            }
        }
    } else {
        for (size_t i = 0u; i < valid_len; ++i) {
            if ((nm >> i) & 1ULL) {
                ctx->dst[base_idx + i] = scar_bits_to_f32(SCAR_IEEE_F32_QNAN_BITS);
            } else if ((zm >> i) & 1ULL) {
                ctx->dst[base_idx + i] = ((nzm >> i) & 1ULL) ? scar_bits_to_f32(SCAR_IEEE_F32_NEG_ZERO_BITS) : 0.0f;
            } else {
                double rd = (((double)buf64[i] * blk_post_sc) * (double)ctx->inv_s1) * (double)ctx->inv_s2;
                ctx->dst[base_idx + i] = scar_clamp_f64_to_f32(rd);
            }
        }
    }
}

static inline size_t scar_v6_compact_spikes_inplace(ScarSpikeExactV6* spikes_tmp, size_t numel) {
    size_t num_spikes = 0u;
    for (size_t i = 0u; i < numel; ++i) {
        if (spikes_tmp[i].idx != UINT32_MAX) {
            spikes_tmp[num_spikes++] = spikes_tmp[i];
        }
    }
    return num_spikes;
}

size_t scar_v6_encode_f32_with_arena(
    const float* src,
    size_t numel,
    int codec_mode,
    float max_rel_err,
    uint8_t* dst,
    size_t dst_cap,
    ScarScratchArena* arena
) {
    if (src == NULL || numel == 0 || numel > 0x7FFFFFFFULL || !scar_isfinite_f32(max_rel_err) || max_rel_err < 0.0f) {
        return 0;
    }
    if (max_rel_err == 0.0f) {
        max_rel_err = 0.0f;
    }
    size_t worst = scar_v6_max_encoded_bytes(numel);
    if (worst == 0u) {
        return 0;
    }
    if (dst == NULL) {
        return worst;
    }
    if (dst_cap < 64u) {
        return 0;
    }

    scar_ensure_global_luts();

    const int use_e8 = (codec_mode != 0) ? 1 : 0;
    const size_t num_blocks = (numel + 63u) >> 6;
    const size_t code_bytes_per_blk = use_e8 ? 8u : 16u;
    const uint64_t raw_total64 = 64ULL + SCAR_ALIGN64_U64((uint64_t)numel * (uint64_t)sizeof(float));

    /* Global Sterbenz-Dekker 2^E power-of-two scaling across finite values */
    float amax = 0.0f;
    int any_nan = 0;
    int any_neg_zero = 0;
    for (size_t i = 0; i < numel; ++i) {
        uint32_t b = scar_f32_to_bits(src[i]);
        uint32_t mag = b & 0x7FFFFFFFu;
        if (mag > 0x7F800000u) {
            any_nan = 1;
        } else if (b == SCAR_IEEE_F32_NEG_ZERO_BITS) {
            any_neg_zero = 1;
        } else if (mag < 0x7F800000u) {
            float av = fabsf(src[i]);
            if (av > amax) amax = av;
        }
    }

    float s1, s2, inv_s1, inv_s2;
    int e_exp = 0, is_all_zero = 0;
    scar_pow2_scales_from_amax_2e(amax, &s1, &s2, &inv_s1, &inv_s2, &e_exp, &is_all_zero);

    size_t codes_bytes = SCAR_ALIGN64(num_blocks * code_bytes_per_blk);
    size_t scales_bytes = SCAR_ALIGN64(num_blocks * sizeof(float));
    size_t mask_planes = 1u + (any_nan ? 1u : 0u) + (any_neg_zero ? 1u : 0u);
    size_t masks_words = num_blocks * mask_planes;
    size_t masks_bytes = SCAR_ALIGN64(masks_words * sizeof(uint64_t));

    size_t codes_off = 64u;
    size_t scales_off = codes_off + codes_bytes;
    size_t masks_off = scales_off + scales_bytes;
    size_t spikes_off = masks_off + masks_bytes;
    if ((uint64_t)spikes_off >= raw_total64) {
        return scar_v6_emit_raw_bypass_1d(src, numel, use_e8, max_rel_err, dst, dst_cap);
    }
    if (spikes_off > dst_cap || spikes_off > (size_t)UINT32_MAX) {
        return 0;
    }

    ScarScratchArena local_arena;
    memset(&local_arena, 0, sizeof(local_arena));
    ScarScratchArena* work_arena = arena;
    if (numel > SIZE_MAX / sizeof(ScarSpikeExactV6)) {
        return 0;
    }
    const size_t spikes_tmp_bytes = numel * sizeof(ScarSpikeExactV6);
    if (work_arena == NULL) {
        size_t arena_cap = 0u;
        if (scar_checked_align_pow2_sz(spikes_tmp_bytes, 64u, &arena_cap) != 0 ||
            scar_scratch_arena_init(&local_arena, arena_cap) != 0) {
            return 0;
        }
        work_arena = &local_arena;
    }
    const size_t arena_mark = scar_scratch_arena_mark(work_arena);
    ScarSpikeExactV6* spikes_tmp = (ScarSpikeExactV6*)scar_scratch_arena_alloc64(work_arena, spikes_tmp_bytes);
    if (spikes_tmp == NULL) {
        scar_scratch_arena_release(work_arena, arena_mark);
        scar_scratch_arena_free(&local_arena);
        return 0;
    }

    memset(dst, 0, spikes_off);
    uint8_t* codes_ptr = dst + codes_off;

    ScarV6Enc1DCtx e1ctx;
    e1ctx.src                = src;
    e1ctx.dst                = dst;
    e1ctx.codes_ptr          = codes_ptr;
    e1ctx.spikes_tmp         = spikes_tmp;
    e1ctx.numel              = numel;
    e1ctx.num_blocks         = num_blocks;
    e1ctx.code_bytes_per_blk = code_bytes_per_blk;
    e1ctx.scales_off         = scales_off;
    e1ctx.masks_off          = masks_off;
    e1ctx.use_e8             = use_e8;
    e1ctx.is_all_zero        = is_all_zero;
    e1ctx.any_nan            = any_nan;
    e1ctx.any_neg_zero       = any_neg_zero;
    e1ctx.s1                 = s1;
    e1ctx.s2                 = s2;
    e1ctx.inv_s1             = inv_s1;
    e1ctx.inv_s2             = inv_s2;
    e1ctx.amax               = amax;
    e1ctx.max_rel_err        = max_rel_err;
    scar_parallel_chunks_run(num_blocks, 32u, scar_v6_enc1d_blk_worker, &e1ctx);

    size_t num_spikes = scar_v6_compact_spikes_inplace(spikes_tmp, numel);

    size_t spikes_bytes = SCAR_ALIGN64(num_spikes * sizeof(ScarSpikeExactV6));
    size_t total_bytes = spikes_off + spikes_bytes;
    if ((uint64_t)total_bytes >= raw_total64) {
        scar_scratch_arena_release(work_arena, arena_mark);
        scar_scratch_arena_free(&local_arena);
        return scar_v6_emit_raw_bypass_1d(src, numel, use_e8, max_rel_err, dst, dst_cap);
    }
    if (total_bytes > dst_cap) {
        scar_scratch_arena_release(work_arena, arena_mark);
        scar_scratch_arena_free(&local_arena);
        return 0;
    }

    memset(dst + spikes_off, 0, spikes_bytes);
    if (num_spikes > 0) {
        memcpy(dst + spikes_off, spikes_tmp, num_spikes * sizeof(ScarSpikeExactV6));
    }
    scar_scratch_arena_release(work_arena, arena_mark);
    scar_scratch_arena_free(&local_arena);

    uint32_t flags = SCAR_V6_FLAG_ZERO_MASK | SCAR_V6_FLAG_F32_SPIKE | SCAR_V6_FLAG_HAS_EXP2E;
    if (any_nan) {
        flags |= SCAR_V6_FLAG_NAN_MASK;
    }
    if (any_neg_zero) {
        flags |= SCAR_V6_FLAG_NEG_ZERO_MASK;
    }
    uint16_t exp_u16 = (uint16_t)(int16_t)e_exp;
    flags |= ((uint32_t)exp_u16 << 16);

    ScarContainerHeaderV6 hdr;
    memset(&hdr, 0, sizeof(hdr));
    memcpy(hdr.magic, "SCARv6\0\0", 8u);
    hdr.version = 6u;
    hdr.codec_mode = (uint32_t)use_e8;
    hdr.num_blocks = (uint32_t)num_blocks;
    hdr.orig_numel = (uint32_t)numel;
    hdr.num_spikes = (uint32_t)num_spikes;
    hdr.flags = flags;
    hdr.global_scale_2e = is_all_zero ? 1.0f : (inv_s1 * inv_s2);
    hdr.codes_offset = (uint32_t)codes_off;
    hdr.max_rel_err = max_rel_err;
    hdr.scales_offset = (uint32_t)scales_off;
    hdr.masks_offset = (uint32_t)masks_off;
    hdr.spikes_offset = (uint32_t)spikes_off;
    scar_seal_header64_crc32(dst, total_bytes, &hdr, &hdr.payload_crc32, &hdr.hdr_crc32);
    return total_bytes;
}

size_t scar_v6_encode_f32_to_buf(
    const float* src,
    size_t numel,
    int codec_mode,
    float max_rel_err,
    uint8_t* dst,
    size_t dst_cap
) {
    return scar_v6_encode_f32_with_arena(
        src, numel, codec_mode, max_rel_err, dst, dst_cap, NULL
    );
}

static inline uint32_t scar_v6_2d_v3_padded_cols(uint32_t rows, uint32_t cols) {
    if (cols >= 16u && (cols & 63u) != 0u && cols <= 0x7FFFFFC0u) {
        uint32_t pcols = (uint32_t)SCAR_ALIGN64(cols);
        if ((uint64_t)rows * (uint64_t)pcols <= 0x7FFFFFFFULL) {
            return pcols;
        }
    }
    return 0u;
}

size_t scar_v6_max_encoded_2d_bytes(uint32_t rows, uint32_t cols, uint32_t max_scar_rank) {
    if (rows == 0u || cols == 0u || max_scar_rank > 64u) {
        return 0u;
    }
    uint64_t numel64 = (uint64_t)rows * (uint64_t)cols;
    if (numel64 == 0ULL || numel64 > 0x7FFFFFFFULL) {
        return 0u;
    }
    size_t numel = (size_t)numel64;
    uint32_t padded_cols = scar_v6_2d_v3_padded_cols(rows, cols);
    uint64_t n_blocks64 = (padded_cols > 0u)
        ? ((uint64_t)rows * (uint64_t)(padded_cols >> 6))
        : ((numel64 + 63ULL) >> 6);
    if (n_blocks64 == 0ULL) n_blocks64 = 1ULL;

    uint64_t col_deq_b = SCAR_ALIGN64_U64((uint64_t)cols * 4ULL);
    uint64_t row_deq_b = SCAR_ALIGN64_U64((uint64_t)rows * 4ULL);
    uint64_t gamma_b   = (max_scar_rank > 0u) ? SCAR_ALIGN64_U64((uint64_t)max_scar_rank * (uint64_t)sizeof(float)) : 0ULL;
    uint64_t ta_b      = (max_scar_rank > 0u) ? SCAR_ALIGN64_U64(scar_op_ta_bytes(max_scar_rank, cols)) : 0ULL;
    uint64_t tb_b      = (max_scar_rank > 0u) ? SCAR_ALIGN64_U64(scar_op_tb_bytes(rows, max_scar_rank)) : 0ULL;
    uint64_t fixed_part = 128ULL
        + col_deq_b + row_deq_b + gamma_b + ta_b + tb_b
        + SCAR_ALIGN64_U64(n_blocks64 * 16ULL)
        + SCAR_ALIGN64_U64(n_blocks64 * (uint64_t)sizeof(float))
        + SCAR_ALIGN64_U64(n_blocks64 * 3ULL * (uint64_t)sizeof(uint64_t))
        + 128ULL;
    if (fixed_part > (uint64_t)UINT32_MAX) {
        return 0u;
    }
    size_t spikes_raw = 0u, spikes_aligned = 0u, total_b = 0u;
    if (scar_checked_mul_sz(numel, sizeof(ScarSpikeExactV6), &spikes_raw) != 0 ||
        scar_checked_align_pow2_sz(spikes_raw, 64u, &spikes_aligned) != 0 ||
        scar_checked_add_sz((size_t)fixed_part, spikes_aligned, &total_b) != 0) {
        return 0u;
    }
    return total_b;
}

size_t scar_v6_2d_scratch_bytes(uint32_t rows, uint32_t cols, uint32_t max_scar_rank) {
    if (rows == 0u || cols == 0u || max_scar_rank > 64u) {
        return 0u;
    }
    uint64_t numel64 = (uint64_t)rows * (uint64_t)cols;
    if (numel64 == 0ULL || numel64 > 0x7FFFFFFFULL) {
        return 0u;
    }
    size_t numel = (size_t)numel64;
    size_t cols_f = 0u, rows_f = 0u, spikes_b = 0u;
    if (scar_checked_mul_sz((size_t)cols, sizeof(float), &cols_f) != 0 ||
        scar_checked_mul_sz((size_t)rows, sizeof(float), &rows_f) != 0 ||
        scar_checked_mul_sz(numel, sizeof(ScarSpikeExactV6), &spikes_b) != 0) {
        return 0u;
    }
    (void)spikes_b;
    size_t fit_bytes = scar_fit_2d_bilateral_scratch_bytes(rows, cols, max_scar_rank);
    if (fit_bytes == 0u) {
        return 0u;
    }
    size_t total = 0u;
    if (scar_checked_add_align64(&total, (size_t)cols * sizeof(uint16_t), NULL)  != 0 || /* col_f16 */
        scar_checked_add_align64(&total, (size_t)cols * sizeof(int16_t), NULL)   != 0 || /* col_exp2 */
        scar_checked_add_align64(&total, cols_f, NULL)                           != 0 || /* col_amax */
        scar_checked_add_align64(&total, cols_f, NULL)                           != 0 || /* col_mq */
        scar_checked_add_align64(&total, (size_t)rows * sizeof(uint16_t), NULL)  != 0 || /* row_f16 */
        scar_checked_add_align64(&total, (size_t)rows * sizeof(int16_t), NULL)   != 0 || /* row_exp2 */
        scar_checked_add_align64(&total, rows_f, NULL)                           != 0 || /* row_amax */
        scar_checked_add_align64(&total, (size_t)rows * sizeof(float), NULL)     != 0 || /* row_mq */
        scar_checked_add_align64(&total, numel * sizeof(float), NULL)            != 0 || /* residual_eq */
        scar_checked_add_align64(&total, numel * sizeof(ScarSpikeExactV6), NULL) != 0) { /* spikes_tmp */
        return 0u;
    }
    if (max_scar_rank > 0u) {
        uint64_t ta_b = scar_op_ta_bytes(max_scar_rank, cols);
        uint64_t tb_b = scar_op_tb_bytes(rows, max_scar_rank);
#if SIZE_MAX < UINT64_MAX
        if (ta_b > (uint64_t)SIZE_MAX || tb_b > (uint64_t)SIZE_MAX) {
            return 0u;
        }
#endif
        if (scar_checked_add_align64(&total, (size_t)ta_b, NULL) != 0 ||
            scar_checked_add_align64(&total, (size_t)tb_b, NULL) != 0 ||
            scar_checked_add_align64(&total, (size_t)max_scar_rank * sizeof(float), NULL) != 0) {
            return 0u;
        }
    }
    size_t out_total = 0u;
    if (scar_checked_add_sz(total, fit_bytes, &out_total) != 0) {
        return 0u;
    }
    return out_total;
}

size_t scar_v6_encode_2d_f32_with_arena(
    const float* src,
    uint32_t rows,
    uint32_t cols,
    int codec_mode,
    uint32_t max_scar_rank,
    float max_rel_err,
    uint8_t* dst,
    size_t dst_cap,
    ScarScratchArena* arena
) {
    if (src == NULL || rows == 0u || cols == 0u || max_scar_rank > 64u ||
        !scar_isfinite_f32(max_rel_err) || max_rel_err < 0.0f) {
        return 0u;
    }
    if (max_rel_err == 0.0f) {
        max_rel_err = 0.0f;
    }
    size_t worst = scar_v6_max_encoded_2d_bytes(rows, cols, max_scar_rank);
    if (worst == 0u) {
        return 0u;
    }
    if (dst == NULL) {
        return worst;
    }
    if (dst_cap < 128u) {
        return 0u;
    }

    scar_ensure_global_luts();

    const size_t   numel = (size_t)((uint64_t)rows * (uint64_t)cols);
    const int      use_e8 = (codec_mode != 0) ? 1 : 0;
    const uint32_t padded_cols = scar_v6_2d_v3_padded_cols(rows, cols);
    const uint32_t blocks_per_row = (padded_cols > 0u) ? (padded_cols >> 6) : 0u;
    const size_t   num_blocks = (padded_cols > 0u)
        ? ((size_t)rows * (size_t)blocks_per_row)
        : ((numel + 63u) >> 6);
    const size_t   code_bytes_per_blk = use_e8 ? 8u : 16u;

    ScarScratchArena local_arena;
    memset(&local_arena, 0, sizeof(local_arena));
    ScarScratchArena* work_arena = arena;
    if (work_arena == NULL) {
        size_t req = scar_v6_2d_scratch_bytes(rows, cols, max_scar_rank);
        if (req == 0u || scar_scratch_arena_init(&local_arena, req) != 0) {
            return 0u;
        }
        work_arena = &local_arena;
    }
    const size_t arena_mark = scar_scratch_arena_mark(work_arena);

    uint16_t* col_f16     = (uint16_t*)scar_scratch_arena_alloc64(work_arena, (size_t)cols * sizeof(uint16_t));
    int16_t*  col_exp2    = (int16_t*)scar_scratch_arena_alloc64(work_arena, (size_t)cols * sizeof(int16_t));
    float*    col_amax    = (float*)scar_scratch_arena_alloc64(work_arena, (size_t)cols * sizeof(float));
    float*    col_mq      = (float*)scar_scratch_arena_alloc64(work_arena, (size_t)cols * sizeof(float));
    uint16_t* row_f16     = (uint16_t*)scar_scratch_arena_alloc64(work_arena, (size_t)rows * sizeof(uint16_t));
    int16_t*  row_exp2    = (int16_t*)scar_scratch_arena_alloc64(work_arena, (size_t)rows * sizeof(int16_t));
    float*    row_amax    = (float*)scar_scratch_arena_alloc64(work_arena, (size_t)rows * sizeof(float));
    float*    row_mq      = (float*)scar_scratch_arena_alloc64(work_arena, (size_t)rows * sizeof(float));
    float*    residual_eq = (float*)scar_scratch_arena_alloc64(work_arena, numel * sizeof(float));
    uint8_t*  ta_tmp      = (max_scar_rank > 0u) ? (uint8_t*)scar_scratch_arena_alloc64(work_arena, (size_t)scar_op_ta_bytes(max_scar_rank, cols)) : NULL;
    uint8_t*  tb_tmp      = (max_scar_rank > 0u) ? (uint8_t*)scar_scratch_arena_alloc64(work_arena, (size_t)scar_op_tb_bytes(rows, max_scar_rank)) : NULL;
    float*    gamma_ranks = (max_scar_rank > 0u) ? (float*)scar_scratch_arena_alloc64(work_arena, (size_t)max_scar_rank * sizeof(float)) : NULL;
    ScarSpikeExactV6* spikes_tmp = (ScarSpikeExactV6*)scar_scratch_arena_alloc64(work_arena, numel * sizeof(ScarSpikeExactV6));

    if (!col_f16 || !col_exp2 || !col_amax || !col_mq || !row_f16 || !row_exp2 || !row_amax || !row_mq ||
        !residual_eq || !spikes_tmp ||
        (max_scar_rank > 0u && (!ta_tmp || !tb_tmp || !gamma_ranks))) {
        scar_scratch_arena_release(work_arena, arena_mark);
        scar_scratch_arena_free(&local_arena);
        return 0u;
    }

    uint32_t eff_rank = 0u;
    if (scar_fit_2d_bilateral_scar_f32_with_arena(
            src, rows, cols, max_scar_rank,
            col_f16, col_exp2, col_amax,
            row_f16, row_exp2,
            ta_tmp, tb_tmp, gamma_ranks, &eff_rank, residual_eq, work_arena) != 0) {
        scar_scratch_arena_release(work_arena, arena_mark);
        scar_scratch_arena_free(&local_arena);
        return 0u;
    }
    for (uint32_t c = 0u; c < cols; ++c) {
        if (scar_decode_bilateral_equilibration_2e_f16(col_f16[c], col_exp2[c], &col_mq[c]) != 0) {
            scar_scratch_arena_release(work_arena, arena_mark);
            scar_scratch_arena_free(&local_arena);
            return 0u;
        }
    }
    for (uint32_t r = 0u; r < rows; ++r) {
        if (scar_decode_bilateral_equilibration_2e_f16(row_f16[r], row_exp2[r], &row_mq[r]) != 0) {
            scar_scratch_arena_release(work_arena, arena_mark);
            scar_scratch_arena_free(&local_arena);
            return 0u;
        }
    }

    int any_nan = 0;
    int any_neg_zero = 0;
    for (uint32_t r = 0u; r < rows; ++r) {
        float rm = 0.0f;
        const float* srow = src + (size_t)r * (size_t)cols;
        for (uint32_t c = 0u; c < cols; ++c) {
            uint32_t sb = scar_f32_to_bits(srow[c]);
            uint32_t mag = sb & 0x7FFFFFFFu;
            if (mag > 0x7F800000u) {
                any_nan = 1;
            } else if (sb == SCAR_IEEE_F32_NEG_ZERO_BITS) {
                any_neg_zero = 1;
            } else if (mag < 0x7F800000u) {
                float av = scar_bits_to_f32(mag);
                if (av > rm) rm = av;
            }
        }
        row_amax[r] = rm;
    }

    size_t col_deq_raw   = (size_t)cols * 4u;
    size_t col_deq_bytes = SCAR_ALIGN64(col_deq_raw);
    size_t row_deq_raw   = (size_t)rows * 4u;
    size_t row_deq_bytes = SCAR_ALIGN64(row_deq_raw);
    size_t gamma_raw     = (eff_rank > 0u) ? ((size_t)eff_rank * sizeof(float)) : 0u;
    size_t gamma_bytes   = (eff_rank > 0u) ? SCAR_ALIGN64(gamma_raw) : 0u;
    size_t ta_raw        = (eff_rank > 0u) ? (size_t)scar_op_ta_bytes(eff_rank, cols) : 0u;
    size_t tb_raw        = (eff_rank > 0u) ? (size_t)scar_op_tb_bytes(rows, eff_rank) : 0u;
    size_t ta_bytes      = (eff_rank > 0u) ? SCAR_ALIGN64(ta_raw) : 0u;
    size_t tb_bytes      = (eff_rank > 0u) ? SCAR_ALIGN64(tb_raw) : 0u;
    size_t codes_bytes   = SCAR_ALIGN64(num_blocks * code_bytes_per_blk);
    size_t scales_bytes  = SCAR_ALIGN64(num_blocks * sizeof(float));
    size_t mask_planes   = 1u + (any_nan ? 1u : 0u) + (any_neg_zero ? 1u : 0u);
    size_t masks_bytes   = SCAR_ALIGN64(num_blocks * mask_planes * sizeof(uint64_t));

    size_t cursor      = 128u;
    size_t col_deq_off = cursor; cursor += col_deq_bytes;
    size_t row_deq_off = cursor; cursor += row_deq_bytes;
    size_t gamma_off   = (eff_rank > 0u) ? cursor : 0u; cursor += gamma_bytes;
    size_t ta_off      = (eff_rank > 0u) ? cursor : 0u; cursor += ta_bytes;
    size_t tb_off      = (eff_rank > 0u) ? cursor : 0u; cursor += tb_bytes;
    size_t codes_off   = cursor; cursor += codes_bytes;
    size_t scales_off  = cursor; cursor += scales_bytes;
    size_t masks_off   = cursor; cursor += masks_bytes;
    size_t spikes_off  = cursor;
    const uint64_t raw_total64 = 128ULL + SCAR_ALIGN64_U64((uint64_t)numel * (uint64_t)sizeof(float));
    if ((uint64_t)spikes_off >= raw_total64) {
        scar_scratch_arena_release(work_arena, arena_mark);
        scar_scratch_arena_free(&local_arena);
        return scar_v6_emit_raw_bypass_2d_v3(src, rows, cols, use_e8, max_rel_err, dst, dst_cap);
    }
    if (spikes_off > dst_cap || spikes_off > (size_t)UINT32_MAX) {
        scar_scratch_arena_release(work_arena, arena_mark);
        scar_scratch_arena_free(&local_arena);
        return 0u;
    }

    const int unaligned_dst = (((uintptr_t)dst & 7u) != 0u) ? 1 : 0;
    void* bounce_raw = NULL;
    uint8_t* work_dst = dst;
    size_t work_cap = dst_cap;
    if (unaligned_dst) {
        work_cap = (dst_cap < worst) ? dst_cap : worst;
        bounce_raw = scar_aligned_alloc64(work_cap);
        if (bounce_raw == NULL) {
            scar_scratch_arena_release(work_arena, arena_mark);
            scar_scratch_arena_free(&local_arena);
            return 0u;
        }
        work_dst = (uint8_t*)bounce_raw;
    }

    memset(work_dst, 0, spikes_off);
    memcpy(work_dst + col_deq_off, col_f16, (size_t)cols * sizeof(uint16_t));
    memcpy(work_dst + col_deq_off + (size_t)cols * sizeof(uint16_t), col_exp2, (size_t)cols * sizeof(int16_t));
    memcpy(work_dst + row_deq_off, row_f16, (size_t)rows * sizeof(uint16_t));
    memcpy(work_dst + row_deq_off + (size_t)rows * sizeof(uint16_t), row_exp2, (size_t)rows * sizeof(int16_t));
    if (eff_rank > 0u) {
        memcpy(work_dst + gamma_off, gamma_ranks, gamma_raw);
        memcpy(work_dst + ta_off, ta_tmp, ta_raw);
        memcpy(work_dst + tb_off, tb_tmp, tb_raw);
    }

    uint8_t*  codes_ptr      = work_dst + codes_off;
    float*    scales_ptr     = (float*)(void*)(work_dst + scales_off);
    uint64_t* zero_masks     = (uint64_t*)(void*)(work_dst + masks_off);
    uint64_t* nan_masks      = any_nan ? (zero_masks + num_blocks) : NULL;
    uint64_t* neg_zero_masks = any_neg_zero ? (zero_masks + num_blocks * (any_nan ? 2u : 1u)) : NULL;

    ScarV6Enc2DCtx e2ctx;
    e2ctx.src                = src;
    e2ctx.residual_eq        = residual_eq;
    e2ctx.ta_tmp             = ta_tmp;
    e2ctx.tb_tmp             = tb_tmp;
    e2ctx.gamma_ranks        = gamma_ranks;
    e2ctx.row_mq             = row_mq;
    e2ctx.row_exp2           = row_exp2;
    e2ctx.row_amax           = row_amax;
    e2ctx.col_mq             = col_mq;
    e2ctx.col_exp2           = col_exp2;
    e2ctx.col_amax           = col_amax;
    e2ctx.codes_ptr          = codes_ptr;
    e2ctx.scales_ptr         = scales_ptr;
    e2ctx.zero_masks         = zero_masks;
    e2ctx.nan_masks          = nan_masks;
    e2ctx.neg_zero_masks     = neg_zero_masks;
    e2ctx.spikes_tmp         = spikes_tmp;
    e2ctx.numel              = numel;
    e2ctx.code_bytes_per_blk = code_bytes_per_blk;
    e2ctx.cols               = cols;
    e2ctx.padded_cols        = padded_cols;
    e2ctx.blocks_per_row     = blocks_per_row;
    e2ctx.eff_rank           = eff_rank;
    e2ctx.use_e8             = use_e8;
    e2ctx.max_rel_err        = max_rel_err;
    scar_parallel_chunks_run(num_blocks, 32u, scar_v6_enc2d_blk_worker, &e2ctx);

    size_t num_spikes = scar_v6_compact_spikes_inplace(spikes_tmp, numel);

    size_t spikes_bytes = SCAR_ALIGN64(num_spikes * sizeof(ScarSpikeExactV6));
    size_t total_bytes  = spikes_off + spikes_bytes;
    if ((uint64_t)total_bytes >= raw_total64) {
        free(bounce_raw);
        scar_scratch_arena_release(work_arena, arena_mark);
        scar_scratch_arena_free(&local_arena);
        return scar_v6_emit_raw_bypass_2d_v3(src, rows, cols, use_e8, max_rel_err, dst, dst_cap);
    }
    if (total_bytes > work_cap) {
        free(bounce_raw);
        scar_scratch_arena_release(work_arena, arena_mark);
        scar_scratch_arena_free(&local_arena);
        return 0u;
    }

    memset(work_dst + spikes_off, 0, spikes_bytes);
    if (num_spikes > 0u) {
        memcpy(work_dst + spikes_off, spikes_tmp, num_spikes * sizeof(ScarSpikeExactV6));
    }

    ScarV6Scar2DHeader h2d;
    memset(&h2d, 0, sizeof(h2d));
    memcpy(h2d.magic2d, "SC2DSCAR", 8u);
    h2d.version2d  = 3u;
    h2d.rows       = rows;
    h2d.cols       = cols;
    h2d.scar_rank  = eff_rank;
    h2d.gamma_scar = (eff_rank > 0u) ? gamma_ranks[0] : 0.0f;
    h2d.deq_offset = (uint32_t)col_deq_off;
    h2d.ta_offset  = (uint32_t)ta_off;
    h2d.tb_offset  = (uint32_t)tb_off;
    h2d.reserved[SCAR_V6_2D_V3_ROW_DEQ_IDX]     = (uint32_t)row_deq_off;
    h2d.reserved[SCAR_V6_2D_V3_GAMMA_OFF_IDX]   = (uint32_t)gamma_off;
    h2d.reserved[SCAR_V6_2D_V3_PADDED_COLS_IDX] = padded_cols;
    memcpy(work_dst + 64u, &h2d, sizeof(h2d));

    uint32_t flags = SCAR_V6_FLAG_ZERO_MASK | SCAR_V6_FLAG_F32_SPIKE | SCAR_V6_FLAG_HAS_EXP2E | SCAR_V6_FLAG_2D_SCAR;
    if (any_nan) {
        flags |= SCAR_V6_FLAG_NAN_MASK;
    }
    if (any_neg_zero) {
        flags |= SCAR_V6_FLAG_NEG_ZERO_MASK;
    }

    ScarContainerHeaderV6 hdr;
    memset(&hdr, 0, sizeof(hdr));
    memcpy(hdr.magic, "SCARv6\0\0", 8u);
    hdr.version         = 6u;
    hdr.codec_mode      = (uint32_t)use_e8;
    hdr.num_blocks      = (uint32_t)num_blocks;
    hdr.orig_numel      = (uint32_t)numel;
    hdr.num_spikes      = (uint32_t)num_spikes;
    hdr.flags           = flags;
    hdr.global_scale_2e = 1.0f;
    hdr.codes_offset    = (uint32_t)codes_off;
    hdr.max_rel_err     = max_rel_err;
    hdr.scales_offset   = (uint32_t)scales_off;
    hdr.masks_offset    = (uint32_t)masks_off;
    hdr.spikes_offset   = (uint32_t)spikes_off;
    scar_seal_header64_crc32(work_dst, total_bytes, &hdr, &hdr.payload_crc32, &hdr.hdr_crc32);
    if (unaligned_dst) {
        memcpy(dst, work_dst, total_bytes);
        free(bounce_raw);
    }

    scar_scratch_arena_release(work_arena, arena_mark);
    scar_scratch_arena_free(&local_arena);
    return total_bytes;
}

size_t scar_v6_encode_2d_f32_to_buf(
    const float* src,
    uint32_t rows,
    uint32_t cols,
    int codec_mode,
    uint32_t max_scar_rank,
    float max_rel_err,
    uint8_t* dst,
    size_t dst_cap
) {
    return scar_v6_encode_2d_f32_with_arena(
        src, rows, cols, codec_mode, max_scar_rank, max_rel_err, dst, dst_cap, NULL
    );
}

size_t scar_v6_decode_f32_with_arena(
    const uint8_t* src,
    size_t src_len,
    float* dst,
    size_t dst_numel_cap,
    ScarScratchArena* arena
) {
    if (src == NULL || src_len < 64u) {
        return 0;
    }
    /* Law 1 Step 1: magic/version -> hdr_crc32 -> flags & codec_mode */
    ScarContainerHeaderV6 hdr;
    memcpy(&hdr, src, sizeof(hdr));
    if (memcmp(hdr.magic, "SCARv6\0\0", 8u) != 0 || hdr.version != 6u) {
        return 0;
    }
    uint32_t calc_hdr_crc = scar_crc32_compute(&hdr, offsetof(ScarContainerHeaderV6, hdr_crc32), 0u);
    if (calc_hdr_crc != hdr.hdr_crc32) {
        return 0;
    }
    if ((hdr.flags & 0xFF80u) != 0u) {
        return 0;
    }

    const int is_2d = ((hdr.flags & SCAR_V6_FLAG_2D_SCAR) != 0u) ? 1 : 0;
    const int is_raw_bypass = ((hdr.flags & SCAR_V6_FLAG_RAW_BYPASS) != 0u) ? 1 : 0;
    const size_t min_off = is_2d ? 128u : 64u;
    ScarV6Scar2DHeader h2d;
    memset(&h2d, 0, sizeof(h2d));
    size_t deq_bytes = 0u, row_deq_bytes = 0u, gamma_bytes = 0u, ta_bytes = 0u, tb_bytes = 0u;
    uint32_t row_deq_off = 0u, gamma_off = 0u, padded_cols = 0u, blocks_per_row = 0u;
    int is_v3 = 0;

    if (is_2d) {
        if (src_len < 128u || (hdr.flags >> 16) != 0u || hdr.global_scale_2e != 1.0f) {
            return 0;
        }
        memcpy(&h2d, src + 64u, sizeof(h2d));
        if (memcmp(h2d.magic2d, "SC2DSCAR", 8u) != 0) {
            return 0;
        }
        /* Universal dispatch: version2d == 2u is canonically owned by scar_scientific_2d.c (incl. INT4_BLK64) */
        if (h2d.version2d == 2u) {
            return scar_sci2d_decode_from_buf(src, src_len, arena, dst, dst_numel_cap, NULL, NULL);
        }
        if (h2d.version2d != 1u && h2d.version2d != 3u) {
            return 0;
        }
        is_v3 = (h2d.version2d == 3u) ? 1 : 0;
    }
    if (hdr.codec_mode > 1u) {
        return 0;
    }

    if (hdr.orig_numel == 0u || hdr.orig_numel > 0x7FFFFFFFu ||
        !scar_isfinite_f32(hdr.max_rel_err) || hdr.max_rel_err < 0.0f ||
        !scar_isfinite_f32(hdr.global_scale_2e)) {
        return 0;
    }
    size_t numel = (size_t)hdr.orig_numel;
    size_t num_blocks = (size_t)hdr.num_blocks;

    if (is_raw_bypass) {
        if (hdr.global_scale_2e != 1.0f || hdr.num_spikes != 0u ||
            hdr.scales_offset != 0u || hdr.masks_offset != 0u || hdr.spikes_offset != 0u ||
            (((uint64_t)numel + 63ULL) >> 6) != (uint64_t)hdr.num_blocks) {
            return 0;
        }
        if (!is_2d) {
            if (hdr.flags != SCAR_V6_FLAG_RAW_BYPASS || hdr.codes_offset != 64u) {
                return 0;
            }
        } else {
            if (!is_v3 ||
                hdr.flags != (SCAR_V6_FLAG_2D_SCAR | SCAR_V6_FLAG_RAW_BYPASS) ||
                hdr.codes_offset != 128u ||
                h2d.rows == 0u || h2d.cols == 0u ||
                (uint64_t)h2d.rows * (uint64_t)h2d.cols != (uint64_t)numel ||
                h2d.scar_rank != 0u || h2d.gamma_scar != 0.0f ||
                h2d.deq_offset != 0u || h2d.ta_offset != 0u || h2d.tb_offset != 0u) {
                return 0;
            }
            for (int ri = 0; ri < 6; ++ri) {
                if (h2d.reserved[ri] != 0u) {
                    return 0;
                }
            }
        }
        uint64_t raw_bytes64 = (uint64_t)numel * (uint64_t)sizeof(float);
        uint64_t raw_aligned64 = SCAR_ALIGN64_U64(raw_bytes64);
        if (src_len < min_off || raw_aligned64 != (uint64_t)(src_len - min_off)) {
            return 0;
        }
        uint32_t calc_pay_crc = scar_crc32_compute(src + 64u, src_len - 64u, 0u);
        if (calc_pay_crc != hdr.payload_crc32) {
            return 0;
        }
        if (dst == NULL) {
            return numel;
        }
        if (dst_numel_cap < numel) {
            return 0;
        }
        memcpy(dst, src + min_off, (size_t)raw_bytes64);
        return numel;
    }

    if (!is_2d) {
        if ((((uint64_t)hdr.orig_numel + 63ULL) >> 6) != (uint64_t)hdr.num_blocks) {
            return 0;
        }
    }

    /* Law 1 Step 2: 2D v1 / v3 header & alignment / bounds without overflow */
    if (is_2d) {
        if (h2d.rows == 0u || h2d.cols == 0u ||
            (uint64_t)h2d.rows * (uint64_t)h2d.cols != (uint64_t)numel ||
            h2d.scar_rank > 64u ||
            !scar_isfinite_f32(h2d.gamma_scar) || h2d.gamma_scar < 0.0f) {
            return 0;
        }
        if (!is_v3) {
            for (int ri = 0; ri < 6; ++ri) {
                if (h2d.reserved[ri] != 0u) {
                    return 0;
                }
            }
            if ((((uint64_t)numel + 63ULL) >> 6) != (uint64_t)hdr.num_blocks) {
                return 0;
            }
        } else {
            for (int ri = 3; ri < 6; ++ri) {
                if (h2d.reserved[ri] != 0u) {
                    return 0;
                }
            }
            row_deq_off = h2d.reserved[SCAR_V6_2D_V3_ROW_DEQ_IDX];
            gamma_off   = h2d.reserved[SCAR_V6_2D_V3_GAMMA_OFF_IDX];
            padded_cols = h2d.reserved[SCAR_V6_2D_V3_PADDED_COLS_IDX];
            if (padded_cols == 0u) {
                if ((((uint64_t)numel + 63ULL) >> 6) != (uint64_t)hdr.num_blocks) {
                    return 0;
                }
            } else {
                if (padded_cols != scar_v6_2d_v3_padded_cols(h2d.rows, h2d.cols)) {
                    return 0;
                }
                blocks_per_row = padded_cols >> 6;
                if ((uint64_t)h2d.rows * (uint64_t)blocks_per_row != (uint64_t)hdr.num_blocks) {
                    return 0;
                }
            }
            uint64_t rdeq64 = (uint64_t)h2d.rows * 4ULL;
            if (rdeq64 == 0ULL || rdeq64 > (uint64_t)src_len) {
                return 0;
            }
            row_deq_bytes = (size_t)rdeq64;
            if ((size_t)row_deq_off < 128u || (row_deq_off & 63u) != 0u ||
                !scar_range_in_bounds_u64((uint64_t)row_deq_off, (uint64_t)row_deq_bytes, (uint64_t)src_len)) {
                return 0;
            }
            if (h2d.scar_rank == 0u) {
                if (gamma_off != 0u) {
                    return 0;
                }
            } else {
                uint64_t g64 = (uint64_t)h2d.scar_rank * (uint64_t)sizeof(float);
                if (g64 == 0ULL || g64 > (uint64_t)src_len) {
                    return 0;
                }
                gamma_bytes = (size_t)g64;
                if ((size_t)gamma_off < 128u || (gamma_off & 63u) != 0u ||
                    !scar_range_in_bounds_u64((uint64_t)gamma_off, (uint64_t)gamma_bytes, (uint64_t)src_len)) {
                    return 0;
                }
            }
        }
        uint64_t deq64 = (uint64_t)h2d.cols * 4ULL;
        if (deq64 == 0ULL || deq64 > (uint64_t)src_len) {
            return 0;
        }
        deq_bytes = (size_t)deq64;
        if ((size_t)h2d.deq_offset < 128u || (h2d.deq_offset & 63u) != 0u ||
            !scar_range_in_bounds_u64((uint64_t)h2d.deq_offset, (uint64_t)deq_bytes, (uint64_t)src_len)) {
            return 0;
        }
        if (h2d.scar_rank == 0u) {
            if (h2d.ta_offset != 0u || h2d.tb_offset != 0u || h2d.gamma_scar != 0.0f) {
                return 0;
            }
        } else {
            uint64_t ta64 = scar_op_ta_bytes(h2d.scar_rank, h2d.cols);
            uint64_t tb64 = scar_op_tb_bytes(h2d.rows, h2d.scar_rank);
            if (ta64 == 0ULL || tb64 == 0ULL || ta64 > (uint64_t)src_len || tb64 > (uint64_t)src_len) {
                return 0;
            }
            ta_bytes = (size_t)ta64;
            tb_bytes = (size_t)tb64;
            if ((size_t)h2d.ta_offset < 128u || (h2d.ta_offset & 63u) != 0u ||
                !scar_range_in_bounds_u64((uint64_t)h2d.ta_offset, (uint64_t)ta_bytes, (uint64_t)src_len) ||
                (size_t)h2d.tb_offset < 128u || (h2d.tb_offset & 63u) != 0u ||
                !scar_range_in_bounds_u64((uint64_t)h2d.tb_offset, (uint64_t)tb_bytes, (uint64_t)src_len)) {
                return 0;
            }
        }
    }

    int use_e8 = (hdr.codec_mode != 0u) ? 1 : 0;
    size_t code_bytes = num_blocks * (use_e8 ? 8u : 16u);
    size_t scale_bytes = num_blocks * sizeof(float);
    int has_nan = (hdr.flags & SCAR_V6_FLAG_NAN_MASK) != 0u;
    int has_neg_zero = (hdr.flags & SCAR_V6_FLAG_NEG_ZERO_MASK) != 0u;
    size_t mask_planes = 1u + (has_nan ? 1u : 0u) + (has_neg_zero ? 1u : 0u);
    size_t mask_bytes = num_blocks * mask_planes * sizeof(uint64_t);
    size_t spike_bytes = 0u;
    if (scar_checked_mul_sz((size_t)hdr.num_spikes, sizeof(ScarSpikeExactV6), &spike_bytes) != 0) {
        return 0;
    }

    if ((size_t)hdr.codes_offset < min_off || !scar_range_in_bounds_u64((uint64_t)hdr.codes_offset, (uint64_t)code_bytes, (uint64_t)src_len) ||
        (size_t)hdr.scales_offset < min_off || !scar_range_in_bounds_u64((uint64_t)hdr.scales_offset, (uint64_t)scale_bytes, (uint64_t)src_len) ||
        (size_t)hdr.masks_offset < min_off || !scar_range_in_bounds_u64((uint64_t)hdr.masks_offset, (uint64_t)mask_bytes, (uint64_t)src_len) ||
        (size_t)hdr.spikes_offset < min_off || !scar_range_in_bounds_u64((uint64_t)hdr.spikes_offset, (uint64_t)spike_bytes, (uint64_t)src_len) ||
        (hdr.scales_offset & 3u) != 0u || (hdr.masks_offset & 7u) != 0u || (hdr.spikes_offset & 3u) != 0u) {
        return 0;
    }
    if (is_2d &&
        ((hdr.codes_offset & 63u) != 0u || (hdr.scales_offset & 63u) != 0u ||
         (hdr.masks_offset & 63u) != 0u || (hdr.spikes_offset & 63u) != 0u)) {
        return 0;
    }

    /* Law 1 Step 3: global disjointness across all header & payload spans (up to 11 spans in v3) */
    {
        ScarSpan64 v6_spans[11];
        size_t n_sp = 0u;
        v6_spans[n_sp].lo = 0ULL;                       v6_spans[n_sp].hi = 64ULL; ++n_sp;
        if (is_2d) {
            v6_spans[n_sp].lo = 64ULL;                  v6_spans[n_sp].hi = 128ULL; ++n_sp;
            v6_spans[n_sp].lo = (uint64_t)h2d.deq_offset; v6_spans[n_sp].hi = (uint64_t)h2d.deq_offset + (uint64_t)deq_bytes; ++n_sp;
            if (is_v3) {
                v6_spans[n_sp].lo = (uint64_t)row_deq_off; v6_spans[n_sp].hi = (uint64_t)row_deq_off + (uint64_t)row_deq_bytes; ++n_sp;
            }
            if (h2d.scar_rank > 0u) {
                if (is_v3) {
                    v6_spans[n_sp].lo = (uint64_t)gamma_off; v6_spans[n_sp].hi = (uint64_t)gamma_off + (uint64_t)gamma_bytes; ++n_sp;
                }
                v6_spans[n_sp].lo = (uint64_t)h2d.ta_offset; v6_spans[n_sp].hi = (uint64_t)h2d.ta_offset + (uint64_t)ta_bytes; ++n_sp;
                v6_spans[n_sp].lo = (uint64_t)h2d.tb_offset; v6_spans[n_sp].hi = (uint64_t)h2d.tb_offset + (uint64_t)tb_bytes; ++n_sp;
            }
        }
        v6_spans[n_sp].lo = (uint64_t)hdr.codes_offset;  v6_spans[n_sp].hi = (uint64_t)hdr.codes_offset + (uint64_t)code_bytes; ++n_sp;
        v6_spans[n_sp].lo = (uint64_t)hdr.scales_offset; v6_spans[n_sp].hi = (uint64_t)hdr.scales_offset + (uint64_t)scale_bytes; ++n_sp;
        v6_spans[n_sp].lo = (uint64_t)hdr.masks_offset;  v6_spans[n_sp].hi = (uint64_t)hdr.masks_offset + (uint64_t)mask_bytes; ++n_sp;
        v6_spans[n_sp].lo = (uint64_t)hdr.spikes_offset; v6_spans[n_sp].hi = (uint64_t)hdr.spikes_offset + (uint64_t)spike_bytes; ++n_sp;
        if (!scar_spans64_verify_disjoint(v6_spans, n_sp)) {
            return 0;
        }
    }

    /* Law 1 Step 4: payload_crc32 strictly after structural & disjointness checks */
    uint32_t calc_pay_crc = scar_crc32_compute(src + 64u, src_len - 64u, 0u);
    if (calc_pay_crc != hdr.payload_crc32) {
        return 0;
    }

    /* Law 1 Step 5: payload numeric & 2-bit integrity (UBSan-safe aligned loads before dst==NULL return) */
    for (size_t blk = 0u; blk < num_blocks; ++blk) {
        float sc_chk = scar_ld_f32(src + (size_t)hdr.scales_offset + blk * sizeof(float));
        if (!scar_isfinite_f32(sc_chk)) {
            return 0;
        }
        if (has_neg_zero) {
            size_t nzm_plane = has_nan ? 2u : 1u;
            uint64_t zm_chk  = scar_ld_u64(src + (size_t)hdr.masks_offset + blk * sizeof(uint64_t));
            uint64_t nzm_chk = scar_ld_u64(src + (size_t)hdr.masks_offset + (nzm_plane * num_blocks + blk) * sizeof(uint64_t));
            if ((nzm_chk & ~zm_chk) != 0ULL) {
                return 0;
            }
        }
    }
    if (is_v3 && padded_cols > 0u) {
        uint32_t valid_in_last = h2d.cols - (blocks_per_row - 1u) * 64u;
        uint64_t pad_mask = ~((1ULL << valid_in_last) - 1ULL);
        size_t nzm_plane = has_nan ? 2u : 1u;
        for (uint32_t r = 0u; r < h2d.rows; ++r) {
            size_t last_blk = (size_t)r * (size_t)blocks_per_row + (size_t)(blocks_per_row - 1u);
            uint64_t zm_chk = scar_ld_u64(src + (size_t)hdr.masks_offset + last_blk * sizeof(uint64_t));
            if ((zm_chk & pad_mask) != pad_mask) {
                return 0;
            }
            if (has_nan) {
                uint64_t nm_chk = scar_ld_u64(src + (size_t)hdr.masks_offset + (num_blocks + last_blk) * sizeof(uint64_t));
                if ((nm_chk & pad_mask) != 0ULL) {
                    return 0;
                }
            }
            if (has_neg_zero) {
                uint64_t nzm_chk = scar_ld_u64(src + (size_t)hdr.masks_offset + (nzm_plane * num_blocks + last_blk) * sizeof(uint64_t));
                if ((nzm_chk & pad_mask) != 0ULL) {
                    return 0;
                }
            }
        }
    }

    float gamma_ranks_buf[64];
    memset(gamma_ranks_buf, 0, sizeof(gamma_ranks_buf));
    int any_hi_gamma = 0;
    if (is_2d) {
        const uint8_t* deq_f16_raw  = src + (size_t)h2d.deq_offset;
        const uint8_t* col_exp2_raw = deq_f16_raw + (size_t)h2d.cols * sizeof(uint16_t);
        for (uint32_t c = 0u; c < h2d.cols; ++c) {
            uint16_t mf16 = scar_ld_u16(deq_f16_raw  + (size_t)c * sizeof(uint16_t));
            int16_t  cexp = scar_ld_i16(col_exp2_raw + (size_t)c * sizeof(int16_t));
            int ok_eq = is_v3 ? scar_decode_bilateral_equilibration_2e_f16(mf16, cexp, NULL)
                              : scar_decode_equilibration_2e_f16(mf16, cexp, NULL, NULL, NULL);
            if (ok_eq != 0) {
                return 0;
            }
        }
        if (is_v3) {
            const uint8_t* rdeq_f16_raw = src + (size_t)row_deq_off;
            const uint8_t* row_exp2_raw = rdeq_f16_raw + (size_t)h2d.rows * sizeof(uint16_t);
            for (uint32_t r = 0u; r < h2d.rows; ++r) {
                uint16_t rf16 = scar_ld_u16(rdeq_f16_raw + (size_t)r * sizeof(uint16_t));
                int16_t  rexp = scar_ld_i16(row_exp2_raw + (size_t)r * sizeof(int16_t));
                if (scar_decode_bilateral_equilibration_2e_f16(rf16, rexp, NULL) != 0) {
                    return 0;
                }
            }
            if (h2d.scar_rank > 0u) {
                for (uint32_t k = 0u; k < h2d.scar_rank; ++k) {
                    float gk = scar_ld_f32(src + (size_t)gamma_off + (size_t)k * sizeof(float));
                    if (!scar_isfinite_f32(gk) || !(gk > 0.0f)) {
                        return 0;
                    }
                    gamma_ranks_buf[k] = gk;
                    if (gk > 1.0e36f) {
                        any_hi_gamma = 1;
                    }
                }
                if (scar_f32_to_bits(h2d.gamma_scar) != scar_f32_to_bits(gamma_ranks_buf[0])) {
                    return 0;
                }
            }
        }
        if (h2d.scar_rank > 0u) {
            if (scar_ternary_matrix_validate_2bit(src + (size_t)h2d.ta_offset, h2d.scar_rank, h2d.cols) != 0 ||
                scar_ternary_matrix_validate_2bit(src + (size_t)h2d.tb_offset, h2d.rows, h2d.scar_rank) != 0) {
                return 0;
            }
        }
    }
    for (uint32_t s = 0u; s < hdr.num_spikes; ++s) {
        ScarSpikeExactV6 sp_chk;
        memcpy(&sp_chk, src + (size_t)hdr.spikes_offset + (size_t)s * sizeof(ScarSpikeExactV6), sizeof(sp_chk));
        if ((size_t)sp_chk.idx >= numel) {
            return 0;
        }
    }
    if (dst == NULL) {
        return numel;
    }
    if (dst_numel_cap < numel) {
        return 0;
    }

    uint8_t* aligned_bounce = NULL;
    const uint8_t* work_src = src;
    if (((uintptr_t)src & 7u) != 0u) {
        void* bounce_raw = scar_aligned_alloc64(src_len);
        if (bounce_raw == NULL) {
            return 0;
        }
        aligned_bounce = (uint8_t*)bounce_raw;
        memcpy(aligned_bounce, src, src_len);
        work_src = aligned_bounce;
    }

    const uint8_t* codes_ptr = work_src + hdr.codes_offset;
    const float* scales_ptr = (const float*)(const void*)(work_src + hdr.scales_offset);
    const uint64_t* zero_masks = (const uint64_t*)(const void*)(work_src + hdr.masks_offset);
    const uint64_t* nan_masks = has_nan ? (zero_masks + num_blocks) : NULL;
    const uint64_t* neg_zero_masks = has_neg_zero ? (zero_masks + num_blocks * (has_nan ? 2u : 1u)) : NULL;
    const ScarSpikeExactV6* spikes = (const ScarSpikeExactV6*)(const void*)(work_src + hdr.spikes_offset);

    float*   col_mq       = NULL;
    int16_t* col_exp2     = NULL;
    float*   row_mq       = NULL;
    int16_t* row_exp2     = NULL;
    const uint8_t* ta_ptr = NULL;
    const uint8_t* tb_ptr = NULL;

    ScarScratchArena local_arena;
    memset(&local_arena, 0, sizeof(local_arena));
    ScarScratchArena* work_arena = NULL;
    size_t arena_mark = 0u;

    if (is_2d) {
        size_t dec_req = 0u, cols_f = 0u, rows_f = 0u;
        if (scar_checked_mul_sz((size_t)h2d.cols, sizeof(float), &cols_f) != 0 ||
            scar_checked_mul_sz((size_t)h2d.rows, sizeof(float), &rows_f) != 0 ||
            scar_checked_add_align64(&dec_req, cols_f, NULL) != 0 ||
            scar_checked_add_align64(&dec_req, (size_t)h2d.cols * sizeof(int16_t), NULL) != 0 ||
            (is_v3 && (scar_checked_add_align64(&dec_req, rows_f, NULL) != 0 ||
                       scar_checked_add_align64(&dec_req, (size_t)h2d.rows * sizeof(int16_t), NULL) != 0))) {
            free(aligned_bounce);
            return 0;
        }
        work_arena = arena;
        if (work_arena == NULL) {
            if (scar_scratch_arena_init(&local_arena, dec_req) != 0) {
                free(aligned_bounce);
                return 0;
            }
            work_arena = &local_arena;
        }
        arena_mark = scar_scratch_arena_mark(work_arena);

        col_mq   = (float*)scar_scratch_arena_alloc64(work_arena, (size_t)h2d.cols * sizeof(float));
        col_exp2 = (int16_t*)scar_scratch_arena_alloc64(work_arena, (size_t)h2d.cols * sizeof(int16_t));
        if (is_v3) {
            row_mq   = (float*)scar_scratch_arena_alloc64(work_arena, (size_t)h2d.rows * sizeof(float));
            row_exp2 = (int16_t*)scar_scratch_arena_alloc64(work_arena, (size_t)h2d.rows * sizeof(int16_t));
        }
        if (!col_mq || !col_exp2 || (is_v3 && (!row_mq || !row_exp2))) {
            scar_scratch_arena_release(work_arena, arena_mark);
            scar_scratch_arena_free(&local_arena);
            free(aligned_bounce);
            return 0;
        }
        const uint8_t* deq_f16_raw  = work_src + (size_t)h2d.deq_offset;
        const uint8_t* col_exp2_raw = deq_f16_raw + (size_t)h2d.cols * sizeof(uint16_t);
        for (uint32_t c = 0u; c < h2d.cols; ++c) {
            uint16_t mf16 = scar_ld_u16(deq_f16_raw  + (size_t)c * sizeof(uint16_t));
            int16_t  cexp = scar_ld_i16(col_exp2_raw + (size_t)c * sizeof(int16_t));
            if (is_v3) {
                (void)scar_decode_bilateral_equilibration_2e_f16(mf16, cexp, &col_mq[c]);
            } else {
                (void)scar_decode_equilibration_2e_f16(mf16, cexp, &col_mq[c], NULL, NULL);
            }
            col_exp2[c] = cexp;
        }
        if (is_v3) {
            const uint8_t* rdeq_f16_raw = work_src + (size_t)row_deq_off;
            const uint8_t* row_exp2_raw = rdeq_f16_raw + (size_t)h2d.rows * sizeof(uint16_t);
            for (uint32_t r = 0u; r < h2d.rows; ++r) {
                uint16_t rf16 = scar_ld_u16(rdeq_f16_raw + (size_t)r * sizeof(uint16_t));
                int16_t  rexp = scar_ld_i16(row_exp2_raw + (size_t)r * sizeof(int16_t));
                (void)scar_decode_bilateral_equilibration_2e_f16(rf16, rexp, &row_mq[r]);
                row_exp2[r] = rexp;
            }
        }
        if (h2d.scar_rank > 0u) {
            ta_ptr = work_src + (size_t)h2d.ta_offset;
            tb_ptr = work_src + (size_t)h2d.tb_offset;
        }
    }

    float inv_s1 = hdr.global_scale_2e;
    float inv_s2 = 1.0f;
    if (!is_2d && (hdr.flags & SCAR_V6_FLAG_HAS_EXP2E)) {
        int e_exp = (int)(int16_t)(uint16_t)(hdr.flags >> 16);
        int e1 = e_exp / 2;
        int e2 = e_exp - e1;
        inv_s1 = scar_pow2_exact_f32(e1);
        inv_s2 = scar_pow2_exact_f32(e2);
    }

    if (is_2d && !is_v3 && h2d.scar_rank > 0u) {
        for (uint32_t k = 0u; k < h2d.scar_rank; ++k) {
            gamma_ranks_buf[k] = 1.0f;
        }
    }

    ScarV6DecBlkCtx dctx;
    dctx.codes_ptr       = codes_ptr;
    dctx.scales_ptr      = scales_ptr;
    dctx.zero_masks      = zero_masks;
    dctx.nan_masks       = nan_masks;
    dctx.neg_zero_masks  = neg_zero_masks;
    dctx.ta_ptr          = ta_ptr;
    dctx.tb_ptr          = tb_ptr;
    dctx.gamma_ranks_buf = gamma_ranks_buf;
    dctx.row_mq          = row_mq;
    dctx.row_exp2        = row_exp2;
    dctx.col_mq          = col_mq;
    dctx.col_exp2        = col_exp2;
    dctx.dst             = dst;
    dctx.numel           = numel;
    dctx.num_blocks      = num_blocks;
    dctx.cols            = is_2d ? h2d.cols : 0u;
    dctx.padded_cols     = is_2d ? padded_cols : 0u;
    dctx.blocks_per_row  = is_2d ? blocks_per_row : 0u;
    dctx.scar_rank       = is_2d ? h2d.scar_rank : 0u;
    dctx.is_2d           = is_2d;
    dctx.is_v3           = is_v3;
    dctx.any_hi_gamma    = any_hi_gamma;
    dctx.use_e8          = use_e8;
    dctx.v1_gamma_scar   = is_2d ? h2d.gamma_scar : 0.0f;
    dctx.inv_s1          = inv_s1;
    dctx.inv_s2          = inv_s2;
    scar_parallel_chunks_run(num_blocks, 32u, scar_v6_dec_blk_worker, &dctx);

    for (uint32_t s = 0u; s < hdr.num_spikes; ++s) {
        uint32_t idx = spikes[s].idx;
        if (idx < numel) {
            scar_st_u32(&dst[idx], spikes[s].exact_bits);
        }
    }
    if (work_arena != NULL) {
        scar_scratch_arena_release(work_arena, arena_mark);
    }
    scar_scratch_arena_free(&local_arena);
    if (aligned_bounce != NULL) {
        free(aligned_bounce);
    }
    return numel;
}

size_t scar_v6_decode_f32_from_buf(
    const uint8_t* src,
    size_t src_len,
    float* dst,
    size_t dst_numel_cap
) {
    return scar_v6_decode_f32_with_arena(src, src_len, dst, dst_numel_cap, NULL);
}

int scar_v6_write_file(const char* path, const float* src, size_t numel, int codec_mode, float max_rel_err) {
    if (path == NULL || src == NULL || numel == 0) return -1;
    size_t cap = scar_v6_max_encoded_bytes(numel);
    uint8_t* buf = (uint8_t*)malloc(cap);
    if (buf == NULL) return -1;
    size_t len = scar_v6_encode_f32_to_buf(src, numel, codec_mode, max_rel_err, buf, cap);
    if (len == 0) {
        free(buf);
        return -1;
    }
    int rc = scar_write_buffer_atomic(path, buf, len);
    free(buf);
    return rc;
}

int scar_v6_write_2d_file(
    const char* path,
    const float* src,
    uint32_t rows,
    uint32_t cols,
    int codec_mode,
    uint32_t max_scar_rank,
    float max_rel_err
) {
    if (path == NULL || src == NULL || rows == 0u || cols == 0u || max_scar_rank > 64u) return -1;
    size_t cap = scar_v6_max_encoded_2d_bytes(rows, cols, max_scar_rank);
    if (cap == 0u) return -1;
    uint8_t* buf = (uint8_t*)malloc(cap);
    if (buf == NULL) return -1;
    size_t len = scar_v6_encode_2d_f32_to_buf(src, rows, cols, codec_mode, max_scar_rank, max_rel_err, buf, cap);
    if (len == 0u) {
        free(buf);
        return -1;
    }
    int rc = scar_write_buffer_atomic(path, buf, len);
    free(buf);
    return rc;
}

int scar_v6_read_file_alloc(const char* path, float** out_data, size_t* out_numel) {
    if (path == NULL || out_data == NULL || out_numel == NULL) return -1;
    ScarMmapView mv;
    if (scar_mmap_open(path, 0, &mv) != 0) return -1;
    size_t n = scar_v6_decode_f32_from_buf((const uint8_t*)mv.base_ptr, mv.byte_len, NULL, 0);
    if (n == 0u || n > SIZE_MAX / sizeof(float)) {
        scar_mmap_close(&mv);
        return -1;
    }
    float* arr = (float*)malloc(n * sizeof(float));
    if (arr == NULL) {
        scar_mmap_close(&mv);
        return -1;
    }
    size_t dec = scar_v6_decode_f32_from_buf((const uint8_t*)mv.base_ptr, mv.byte_len, arr, n);
    scar_mmap_close(&mv);
    if (dec != n) {
        free(arr);
        return -1;
    }
    *out_data = arr;
    *out_numel = n;
    return 0;
}

/* ============================================================================
 * 5. .stel ("SCARTEL1") Parameterized Binary Telemetry Ring Helper
 * ============================================================================ */

static int scar_stel_validate_layout(const ScarTelemetryHeaderV1* hdr, size_t byte_len) {
    if (hdr == NULL || byte_len < 64u) {
        return -1;
    }
    if (memcmp(hdr->magic, "SCARTEL1", 8u) != 0 || hdr->version != 1u || hdr->ring_capacity == 0u ||
        hdr->write_head >= hdr->ring_capacity ||
        (hdr->total_steps_logged == 0ULL && hdr->write_head != 0u)) {
        return -1;
    }
    if (scar_crc32_compute(hdr, offsetof(ScarTelemetryHeaderV1, hdr_crc32), 0u) != hdr->hdr_crc32) {
        return -1;
    }
    if (hdr->frames_offset < 64ULL || hdr->frames_offset > (uint64_t)byte_len ||
        (hdr->frames_offset & 7ULL) != 0ULL || (hdr->frame_stride_bytes & 7u) != 0u) {
        return -1;
    }
#if SIZE_MAX < UINT64_MAX
    if ((uint64_t)hdr->num_layers > (uint64_t)SIZE_MAX - 16ULL ||
        (uint64_t)hdr->num_mos_experts > (uint64_t)SIZE_MAX - 16ULL - (uint64_t)hdr->num_layers) {
        return -1;
    }
#endif
    size_t n_floats = 16u + (size_t)hdr->num_layers + (size_t)hdr->num_mos_experts;
    if (n_floats > (SIZE_MAX - sizeof(uint64_t)) / sizeof(float)) {
        return -1;
    }
    size_t min_frame = sizeof(uint64_t) + n_floats * sizeof(float);
    size_t stride = (size_t)hdr->frame_stride_bytes;
    if (stride < min_frame) {
        return -1;
    }
    if ((size_t)hdr->ring_capacity > (byte_len - (size_t)hdr->frames_offset) / stride) {
        return -1;
    }
    return 0;
}

int scar_stel_verify_bytes(const uint8_t* base, size_t byte_len) {
    if (base == NULL || byte_len < 64u) {
        return -1;
    }
    ScarTelemetryHeaderV1 hdr;
    memcpy(&hdr, base, sizeof(hdr));
    if (scar_stel_validate_layout(&hdr, byte_len) != 0) {
        return -1;
    }
    if (scar_crc32_compute(base + 64u, byte_len - 64u, 0u) != hdr.payload_crc32) {
        return -1;
    }
    return 0;
}

int scar_stel_create_file(
    const char* path,
    uint32_t ring_capacity,
    uint32_t num_layers,
    uint32_t num_mos_experts
) {
    if (path == NULL || ring_capacity == 0u) {
        return -1;
    }
    if ((uint64_t)num_layers > (uint64_t)UINT32_MAX - 16ULL ||
        (uint64_t)num_mos_experts > (uint64_t)UINT32_MAX - 16ULL - (uint64_t)num_layers) {
        return -1;
    }
    size_t n_floats = 16u + (size_t)num_layers + (size_t)num_mos_experts;
    if (n_floats > (SIZE_MAX - sizeof(uint64_t) - 63u) / sizeof(float)) {
        return -1;
    }
    size_t raw_frame = sizeof(uint64_t) + n_floats * sizeof(float);
    size_t stride_sz = SCAR_ALIGN64(raw_frame);
    if (stride_sz > (size_t)UINT32_MAX) {
        return -1;
    }
    uint32_t stride = (uint32_t)stride_sz;
    uint64_t frames_off = 64ULL;
    if ((size_t)ring_capacity > (SIZE_MAX - (size_t)frames_off) / stride_sz) {
        return -1;
    }
    size_t total_bytes = (size_t)frames_off + (size_t)ring_capacity * stride_sz;

    uint8_t* img = (uint8_t*)calloc(1u, total_bytes);
    if (img == NULL) return -1;

    ScarTelemetryHeaderV1 hdr;
    memset(&hdr, 0, sizeof(hdr));
    memcpy(hdr.magic, "SCARTEL1", 8u);
    hdr.version = 1u;
    hdr.ring_capacity = ring_capacity;
    hdr.num_layers = num_layers;
    hdr.num_mos_experts = num_mos_experts;
    hdr.total_steps_logged = 0ULL;
    hdr.write_head = 0u;
    hdr.frame_stride_bytes = stride;
    hdr.frames_offset = frames_off;
    scar_seal_header64_crc32(img, total_bytes, &hdr, &hdr.payload_crc32, &hdr.hdr_crc32);

    int rc = scar_write_buffer_atomic(path, img, total_bytes);
    free(img);
    return rc;
}

int scar_stel_append_frame(
    ScarMmapView* stel_mmap,
    uint64_t step_idx,
    const float scalars16[16],
    const float* layer_vals,
    const float* mos_vals
) {
    if (stel_mmap == NULL || stel_mmap->base_ptr == NULL || !stel_mmap->writable ||
        stel_mmap->byte_len < 64u || ((uintptr_t)stel_mmap->base_ptr & 7u) != 0u) {
        return -1;
    }
    uint8_t* base = (uint8_t*)stel_mmap->base_ptr;
    ScarTelemetryHeaderV1 hdr;
    memcpy(&hdr, base, sizeof(hdr));
    if (scar_stel_validate_layout(&hdr, stel_mmap->byte_len) != 0) {
        return -1;
    }

    uint32_t slot = hdr.write_head % hdr.ring_capacity;
    size_t slot_len = (size_t)hdr.frame_stride_bytes;
    size_t slot_off = (size_t)hdr.frames_offset + (size_t)slot * slot_len;
    uint8_t* fp = base + slot_off;

    uint32_t h_old = ~scar_crc32_compute(fp, slot_len, 0xFFFFFFFFu);

    memset(fp, 0, slot_len);
    scar_st_u64(fp, step_idx);
    float* fvals = (float*)(void*)(fp + sizeof(uint64_t));
    if (scalars16 != NULL) {
        memcpy(fvals, scalars16, 16u * sizeof(float));
    }
    if (layer_vals != NULL && hdr.num_layers > 0u) {
        memcpy(fvals + 16u, layer_vals, (size_t)hdr.num_layers * sizeof(float));
    }
    if (mos_vals != NULL && hdr.num_mos_experts > 0u) {
        memcpy(fvals + 16u + hdr.num_layers, mos_vals, (size_t)hdr.num_mos_experts * sizeof(float));
    }

    uint32_t h_new = ~scar_crc32_compute(fp, slot_len, 0xFFFFFFFFu);
    size_t trailing = stel_mmap->byte_len - (slot_off + slot_len);

    hdr.write_head = (slot + 1u) % hdr.ring_capacity;
    hdr.total_steps_logged += 1ULL;
    hdr.payload_crc32 ^= scar_crc32_shift_zeros(h_old ^ h_new, trailing);
    hdr.hdr_crc32 = scar_crc32_compute(&hdr, offsetof(ScarTelemetryHeaderV1, hdr_crc32), 0u);
    memcpy(base, &hdr, sizeof(hdr));
    return 0;
}

int scar_stel_read_latest(
    const ScarMmapView* stel_mmap,
    uint64_t* out_step,
    float out_scalars16[16],
    float* out_layers,
    float* out_mos
) {
    if (stel_mmap == NULL || stel_mmap->base_ptr == NULL ||
        stel_mmap->byte_len < 64u || ((uintptr_t)stel_mmap->base_ptr & 7u) != 0u) {
        return -1;
    }
    const uint8_t* base = (const uint8_t*)stel_mmap->base_ptr;
    ScarTelemetryHeaderV1 hdr;
    memcpy(&hdr, base, sizeof(hdr));
    if (scar_stel_validate_layout(&hdr, stel_mmap->byte_len) != 0 || hdr.total_steps_logged == 0ULL) {
        return -1;
    }
    if (scar_crc32_compute(base + 64u, stel_mmap->byte_len - 64u, 0u) != hdr.payload_crc32) {
        return -1;
    }
    uint32_t wh = hdr.write_head % hdr.ring_capacity;
    uint32_t prev_slot = (wh == 0u) ? (hdr.ring_capacity - 1u) : (wh - 1u);
    const uint8_t* fp = base + hdr.frames_offset + (size_t)prev_slot * (size_t)hdr.frame_stride_bytes;
    if (out_step != NULL) *out_step = scar_ld_u64(fp);
    const float* fvals = (const float*)(const void*)(fp + sizeof(uint64_t));
    if (out_scalars16 != NULL) memcpy(out_scalars16, fvals, 16u * sizeof(float));
    if (out_layers != NULL && hdr.num_layers > 0u) {
        memcpy(out_layers, fvals + 16u, (size_t)hdr.num_layers * sizeof(float));
    }
    if (out_mos != NULL && hdr.num_mos_experts > 0u) {
        memcpy(out_mos, fvals + 16u + hdr.num_layers, (size_t)hdr.num_mos_experts * sizeof(float));
    }
    return 0;
}

/* ============================================================================
 * 6. Default Configuration & Deterministic T=0 .sfield.scar v9 Model Builder
 * ============================================================================ */

void scar_default_config(ScarEngineConfig* cfg, uint32_t d_model) {
    if (cfg == NULL) return;
    memset(cfg, 0, sizeof(*cfg));
    d_model = scar_model_align64_dim(d_model);

    cfg->vocab_size = 256u;
    cfg->d_form = d_model;
    cfg->d_world = d_model;
    cfg->d_bus = d_model;
    cfg->d_key = scar_model_default_d_key(d_model);
    cfg->num_cycles = (d_model >= 512u) ? 4u : 3u;
    cfg->num_subspaces = 4u;
    cfg->base_rank = 8u;
    cfg->scar_rank = 8u;
    cfg->num_mos_experts = 8u;
    cfg->mos_top_k = 2u;
    cfg->mos_rank = 4u;
    cfg->wy_chunk_size = 64u;
    cfg->ring_len = SCAR_SFIELD_DEFAULT_RING_LEN;
    cfg->biorth_slots = SCAR_SFIELD_DEFAULT_BIORTH_SLOTS;
    cfg->biorth_buckets = SCAR_SFIELD_DEFAULT_BIORTH_BUCKETS;
    cfg->f2_max_patch_bytes = 8u;
    cfg->f2_coalesce_theta = 0.25f;
    cfg->s1_g0_theta = 0.35f;
    cfg->s2_surprise_theta = 0.60f;
    cfg->vacuum_kappa = SCAR_USCAR_DEFAULT_KAPPA_F32;
    cfg->rrr_rho_thresh = 0.65f;
    cfg->vernier_bits = 4u;
    cfg->fast_scar_rank = 0u;
    cfg->lean_mode = 0u;
    cfg->enable_proper_time_phase = 0u;
    cfg->enable_p1_contrastive = 1u;
    cfg->enable_point_3d = 1u;
    cfg->enable_mos_dual_cone = 0u;
    cfg->enable_scache_mh = 0u;
    cfg->num_mem_stages = 1u;
}

void scar_lean_default_config(ScarEngineConfig* cfg, uint32_t d_model) {
    if (cfg == NULL) return;
    scar_default_config(cfg, d_model);
    cfg->num_cycles = 1u;
    cfg->base_rank = 4u;
    cfg->scar_rank = 4u;
    cfg->num_mos_experts = 4u;
    cfg->mos_top_k = 1u;
    cfg->mos_rank = 4u;
    cfg->wy_chunk_size = 16u;
    cfg->ring_len = 0u;
    cfg->biorth_slots = 0u;
    cfg->biorth_buckets = 1u;
    cfg->f2_max_patch_bytes = 1u;
    cfg->f2_coalesce_theta = 0.0f;
    cfg->s1_g0_theta = 0.0f;
    cfg->s2_surprise_theta = 0.32f;
    cfg->vacuum_kappa = 0.18f;
    cfg->vernier_bits = 0u;
    cfg->fast_scar_rank = 0u;
    cfg->lean_mode = 1u;
    cfg->enable_proper_time_phase = 0u;
    cfg->enable_p1_contrastive = 0u;
    cfg->enable_point_3d = 0u;
}

/* Packs a float matrix [rows, cols] into 2-bit ternary [rows, (cols+3)/4] at threshold 0.68 * rms */
static void scar_quantize_and_pack_ternary_2bit(const float* src, int rows, int cols, uint8_t* dst_packed) {
    int n_bytes_row = (int)scar_ternary_row_bytes((uint32_t)cols);
    for (int r = 0; r < rows; ++r) {
        const float* row = src + (size_t)r * (size_t)cols;
        double sum2 = 0.0;
        for (int c = 0; c < cols; ++c) {
            sum2 += (double)row[c] * (double)row[c];
        }
        float rms = (float)sqrt(sum2 / (double)(cols > 0 ? cols : 1));
        float thresh = SCAR_TERNARY_THRESH_RMS_COEFF * rms;
        uint8_t* p_out = dst_packed + (size_t)r * (size_t)n_bytes_row;
        for (int k = 0; k < n_bytes_row; ++k) {
            int base = k << 2;
            int8_t t0 = (base + 0 < cols) ? scar_quantize_ternary_elem(row[base + 0], thresh) : 0;
            int8_t t1 = (base + 1 < cols) ? scar_quantize_ternary_elem(row[base + 1], thresh) : 0;
            int8_t t2 = (base + 2 < cols) ? scar_quantize_ternary_elem(row[base + 2], thresh) : 0;
            int8_t t3 = (base + 3 < cols) ? scar_quantize_ternary_elem(row[base + 3], thresh) : 0;
            p_out[k] = scar_pack_ternary4(t0, t1, t2, t3);
        }
    }
}

/* Closed-form T=0 Harmonic -> Gosset E8-MultiShell (1.25 bpw) + SVD Residual 2-Bit Ternary Scar Healer */
static int scar_seed_e8_ternary_operator(
    int O,
    int I,
    int r_s,
    float tau_base,
    uint64_t seed,
    uint8_t* out_codes_u8,
    uint16_t* out_shells_u16,
    uint8_t* out_ta_2bit,
    uint8_t* out_tb_2bit,
    float* out_gamma_scar
) {
    if (out_codes_u8 == NULL || out_shells_u16 == NULL || O <= 0 || I <= 0 || (I & 63) != 0) {
        return -1;
    }
    scar_ensure_global_luts();
    const float (*lut_e8)[8] = scar_get_canonical_e8_lut();
    const float* signs64 = scar_get_canonical_signs64();

    float* w_unit = (float*)malloc((size_t)O * (size_t)I * sizeof(float));
    if (w_unit == NULL) {
        return -1;
    }

    scar_build_harmonic_unit_frame_f32(w_unit, O, I, seed);

    float sqrt_i = sqrtf((float)I);
    float inv_sqrt_i = 1.0f / sqrt_i;
    int n_groups8 = I >> 3;
    int n_blk64   = I >> 6;

    /* Rotate w_unit in-place to w_rot_unit = FWHT64(w_unit * signs), encode E8-MultiShell, form residual R_rot */
    for (int o = 0; o < O; ++o) {
        float* row = w_unit + (size_t)o * (size_t)I;
        scar_simd_fwht64_batch_f32(row, (size_t)n_blk64, signs64);
        uint8_t* c_row = out_codes_u8 + (size_t)o * (size_t)n_groups8;
        uint16_t* sh_row = out_shells_u16 + (size_t)o * (size_t)n_blk64;
        for (int b64 = 0; b64 < n_blk64; ++b64) {
            uint8_t sh8[8];
            for (int g8 = 0; g8 < 8; ++g8) {
                int g = (b64 << 3) + g8;
                float v8[8];
                for (int d = 0; d < 8; ++d) {
                    v8[d] = row[(g << 3) + d] * sqrt_i;
                }
                uint8_t sh2 = 0u;
                uint8_t code = scar_core_conway_sloane_encode_vec8_ms(v8, &sh2);
                c_row[g] = code;
                sh8[g8] = sh2;
                float mu = (code != 0u) ? scar_core_e8_ms_shell_mul_f32((uint32_t)sh2) : 0.0f;
                const float* lu = lut_e8[code];
                for (int d = 0; d < 8; ++d) {
                    /* Residual in rotated unit space scaled by tau_base against true MultiShell crystal */
                    row[(g << 3) + d] = tau_base * (row[(g << 3) + d] - (mu * lu[d]) * inv_sqrt_i);
                }
            }
            sh_row[b64] = (uint16_t)scar_core_e8_ms_pack_blk64(sh8);
        }
    }

    *out_gamma_scar = 0.0f;
    if (r_s > 0 && out_ta_2bit != NULL && out_tb_2bit != NULL) {
        /* 2-step deterministic subspace power iteration + One-Sided Jacobi SVD on R_rot * V_basis */
        int r_eff = r_s;
        if (r_eff > O) r_eff = O;
        if (r_eff > I) r_eff = I;

        float* v_basis = (float*)malloc((size_t)r_s * (size_t)I * sizeof(float));
        float* b_proj  = (float*)malloc((size_t)O * (size_t)r_s * sizeof(float));
        double* b_f64  = (double*)malloc((size_t)O * (size_t)r_eff * sizeof(double));
        double* u_f64  = (double*)malloc((size_t)O * (size_t)r_eff * sizeof(double));
        double* s_f64  = (double*)malloc((size_t)r_eff * sizeof(double));
        double* vf_f64 = (double*)malloc((size_t)r_eff * (size_t)r_eff * sizeof(double));

        if (!(v_basis && b_proj && b_f64 && u_f64 && s_f64 && vf_f64)) {
            free(v_basis);
            free(b_proj);
            free(b_f64);
            free(u_f64);
            free(s_f64);
            free(vf_f64);
            free(w_unit);
            return -1;
        }
        scar_build_harmonic_unit_frame_f32(v_basis, r_s, I, seed ^ 0x517CC1B727220A95ULL);
        for (int it = 0; it < 2; ++it) {
            /* b_proj [O, r_eff] = R_rot @ v_basis^T */
            for (int o = 0; o < O; ++o) {
                const float* r_row = w_unit + (size_t)o * (size_t)I;
                for (int k = 0; k < r_eff; ++k) {
                    b_proj[(size_t)o * (size_t)r_eff + (size_t)k] = scar_simd_dot_f32(r_row, v_basis + (size_t)k * (size_t)I, I);
                }
            }
            /* v_basis [r_eff, I] = b_proj^T @ R_rot + MGS2 */
            for (int k = 0; k < r_eff; ++k) {
                float* vk = v_basis + (size_t)k * (size_t)I;
                memset(vk, 0, (size_t)I * sizeof(float));
                for (int o = 0; o < O; ++o) {
                    float bo = b_proj[(size_t)o * (size_t)r_eff + (size_t)k];
                    const float* r_row = w_unit + (size_t)o * (size_t)I;
                    scar_simd_axpy_f32(bo, r_row, vk, I);
                }
                for (int j = 0; j < k; ++j) {
                    const float* vj = v_basis + (size_t)j * (size_t)I;
                    float p = scar_simd_dot_f32(vk, vj, I);
                    scar_simd_axpy_f32(-p, vj, vk, I);
                }
                scar_unit_row_2e_f32(vk, vk, I, SCAR_UNIT_NORM_EPS_F32);
            }
        }
        for (int o = 0; o < O; ++o) {
            const float* r_row = w_unit + (size_t)o * (size_t)I;
            for (int k = 0; k < r_eff; ++k) {
                b_f64[(size_t)o * (size_t)r_eff + (size_t)k] = (double)scar_simd_dot_f32(r_row, v_basis + (size_t)k * (size_t)I, I);
            }
        }
        scar_jacobi_svd_tall_f64(O, r_eff, b_f64, u_f64, s_f64, vf_f64);

        float* a_dir = (float*)calloc((size_t)r_s * (size_t)I, sizeof(float));
        float* b_dir = (float*)calloc((size_t)O * (size_t)r_s, sizeof(float));
        if (!(a_dir && b_dir)) {
            free(a_dir);
            free(b_dir);
            free(v_basis);
            free(b_proj);
            free(b_f64);
            free(u_f64);
            free(s_f64);
            free(vf_f64);
            free(w_unit);
            return -1;
        }
        for (int k = 0; k < r_eff; ++k) {
            float rt_s = (float)sqrt(fmax(s_f64[k], 1e-12));
            for (int o = 0; o < O; ++o) {
                b_dir[(size_t)o * (size_t)r_s + (size_t)k] = (float)u_f64[(size_t)o * (size_t)r_eff + (size_t)k] * rt_s;
            }
            for (int c = 0; c < I; ++c) {
                double ac = 0.0;
                for (int j = 0; j < r_eff; ++j) {
                    ac += vf_f64[(size_t)j * (size_t)r_eff + (size_t)k] * (double)v_basis[(size_t)j * (size_t)I + (size_t)c];
                }
                a_dir[(size_t)k * (size_t)I + (size_t)c] = (float)ac * rt_s;
            }
        }
        scar_quantize_and_pack_ternary_2bit(a_dir, r_s, I, out_ta_2bit);
        scar_quantize_and_pack_ternary_2bit(b_dir, O, r_s, out_tb_2bit);

        /* Closed-form LS gain gamma_scar via O((O + I) * r_s^2) Gram trace + SIMD dots:
         *   num = sc_ba * <R_rot, B_t @ A_t>_F = sc_ba * sum_{o, k} B_t[o, k] * <R_rot[o], A_t[k]>
         *   den = sc_ba^2 * ||B_t @ A_t||_F^2  = sc_ba^2 * tr((B_t^T B_t) (A_t A_t^T)) */
        int r_cap = (r_s <= 256) ? r_s : 256;
        for (int k = 0; k < r_cap; ++k) {
            const uint8_t* ta_row = out_ta_2bit + (size_t)k * (size_t)scar_ternary_row_bytes((uint32_t)I);
            float* ak = a_dir + (size_t)k * (size_t)I;
            scar_unpack_ternary_row_f32(ta_row, (uint32_t)I, ak);
        }
        for (int o = 0; o < O; ++o) {
            const uint8_t* tb_row = out_tb_2bit + (size_t)o * (size_t)scar_ternary_row_bytes((uint32_t)r_s);
            float* bo = b_dir + (size_t)o * (size_t)r_s;
            scar_unpack_ternary_row_f32(tb_row, (uint32_t)r_cap, bo);
        }
        double num = 0.0, den = 0.0;
        double sc_ba = 1.0 / sqrt((double)I * (double)r_s);
        for (int o = 0; o < O; ++o) {
            const float* r_row = w_unit + (size_t)o * (size_t)I;
            const float* bo = b_dir + (size_t)o * (size_t)r_s;
            for (int k = 0; k < r_cap; ++k) {
                if (bo[k] != 0.0f) {
                    double dot_ra = (double)scar_simd_dot_f32(r_row, a_dir + (size_t)k * (size_t)I, I);
                    num += sc_ba * (double)bo[k] * dot_ra;
                }
            }
        }
        for (int k = 0; k < r_cap; ++k) {
            const float* ak = a_dir + (size_t)k * (size_t)I;
            for (int j = 0; j <= k; ++j) {
                double ga = (double)scar_simd_dot_f32(ak, a_dir + (size_t)j * (size_t)I, I);
                double gb = 0.0;
                for (int o = 0; o < O; ++o) {
                    gb += (double)b_dir[(size_t)o * (size_t)r_s + (size_t)k] *
                          (double)b_dir[(size_t)o * (size_t)r_s + (size_t)j];
                }
                double term = (sc_ba * sc_ba) * ga * gb;
                den += (k == j) ? term : (2.0 * term);
            }
        }
        *out_gamma_scar = (den > 1e-12 && num > 0.0) ? (float)(num / den) : 0.05f;
        free(a_dir);
        free(b_dir);
        free(v_basis);
        free(b_proj);
        free(b_f64);
        free(u_f64);
        free(s_f64);
        free(vf_f64);
    }

    free(w_unit);
    return 0;
}

typedef struct {
    ScarTensorDescV9* descs;
    size_t count;
    size_t cap;
    uint64_t cur_offset;
} ScarDescBuilderV9;

static ScarTensorDescV9* scar_v9_reserve_desc(
    ScarDescBuilderV9* b,
    uint16_t kind,
    uint16_t layer_id,
    uint32_t rows,
    uint32_t cols,
    uint32_t rank,
    float tau_base,
    float gamma_scar,
    uint64_t byte_len,
    const char* name
) {
    if (b->count >= b->cap) return NULL;
    ScarTensorDescV9* d = &b->descs[b->count++];
    memset(d, 0, sizeof(*d));
    d->kind = kind;
    d->layer_id = layer_id;
    d->rows = rows;
    d->cols = cols;
    d->rank = rank;
    d->tau_base = tau_base;
    d->gamma_scar = gamma_scar;
    b->cur_offset = SCAR_ALIGN64_U64(b->cur_offset);
    d->byte_offset = b->cur_offset;
    d->byte_len = byte_len;
    b->cur_offset += SCAR_ALIGN64_U64(byte_len > 0 ? byte_len : 64ULL);
    if (name != NULL) {
        size_t nl = strlen(name);
        if (nl > 19u) nl = 19u;
        memcpy(d->name, name, nl);
    }
    return d;
}

typedef struct {
    uint32_t V, df, dw, db, dk, G, M, rb, rs, E, rm;
    int      want_vp, want_gu, want_bs, want_p3d, want_tri, want_p3v, want_mix;
    uint32_t golden_caps;
    uint32_t head_bus_caps;
    uint32_t out_bus_biorth_bkts;
    float    s1_g0_theta;
    float    s2_surprise_theta;
    float    vacuum_kappa;
    float    f2_coalesce_theta;
    float    mos_topk_f32;
    float    tau_qkv, tau_tri, tau_p3v, tau_flow, tau_mix;
    const uint8_t* cycle_has_mem; /* Optional [M] bitmap (m in 1..M-1) for CYCLE_MEM_QKV(m) */
} ScarV9ModelDescLayoutSpec;

static void scar_v9_reserve_model_descriptors(ScarDescBuilderV9* bld, const ScarV9ModelDescLayoutSpec* sp) {
    const uint32_t V   = sp->V;
    const uint32_t df  = sp->df;
    const uint32_t dw  = sp->dw;
    const uint32_t db  = sp->db;
    const uint32_t dk  = sp->dk;
    const uint32_t G   = sp->G;
    const uint32_t M   = sp->M;
    const uint32_t rb  = sp->rb;
    const uint32_t rs  = sp->rs;
    const uint32_t E   = sp->E;
    const uint32_t rm  = sp->rm;

    const uint32_t in_qkv  = df + dw;
    const uint32_t out_qkv = scar_model_qkv_rows(dk, db, G);
    const uint32_t in_ff   = scar_model_flow_cond_cols(dw, db);
    const uint32_t out_ff  = 2u * df * rb;
    const uint32_t in_fw   = scar_model_flow_cond_cols(df, db);
    const uint32_t out_fw  = 2u * dw * rb;

    scar_v9_reserve_desc(bld, SCAR_TKIND_POLE_F32, SCAR_LID_BYTE_FORM_POLES,   V,  df, 0, 1.0f, 0.0f, (uint64_t)V * df * 4ULL, "byte_form_poles");
    scar_v9_reserve_desc(bld, SCAR_TKIND_POLE_F32, SCAR_LID_BYTE_WORLD_POLES,  V,  dw, 0, 1.0f, 0.0f, (uint64_t)V * dw * 4ULL, "byte_world_poles");
    scar_v9_reserve_desc(bld, SCAR_TKIND_POLE_F32, SCAR_LID_REFLEX_POLES,      V,  df, 0, 1.0f, 0.0f, (uint64_t)V * df * 4ULL, "reflex_poles");
    scar_v9_reserve_desc(bld, SCAR_TKIND_POLE_F32, SCAR_LID_OUT_FORM_ANCHORS,  V,  df, 0, 1.0f, 0.0f, (uint64_t)V * df * 4ULL, "out_form_anchors");
    scar_v9_reserve_desc(bld, SCAR_TKIND_POLE_F32, SCAR_LID_OUT_WORLD_ANCHORS, V,  dw, 0, 1.0f, 0.0f, (uint64_t)V * dw * 4ULL, "out_world_anchors");
    scar_v9_reserve_desc(bld, SCAR_TKIND_POLE_F32, SCAR_LID_OUT_BUS_ANCHORS,   V,  db, sp->out_bus_biorth_bkts, 1.0f, 0.0f, (uint64_t)V * db * 4ULL, "out_bus_anchors");
    if (sp->want_vp) {
        scar_v9_reserve_desc(bld, SCAR_TKIND_POLE_F32, SCAR_LID_VALUE_POLE,    1,  dw, 0, sp->s1_g0_theta, sp->s2_surprise_theta, (uint64_t)dw * 4ULL, "value_pole");
    }
    if (sp->want_gu) {
        scar_v9_reserve_desc(bld, SCAR_TKIND_BUF_F32,  SCAR_LID_GOLDEN_U_LANG, SCAR_GOLDEN_SLICE_ROWS,  dw, sp->golden_caps, sp->s1_g0_theta, sp->s2_surprise_theta, (uint64_t)SCAR_GOLDEN_SLICE_ROWS * dw * 4ULL, "golden_u_lang");
    }
    if (sp->want_bs) {
        scar_v9_reserve_desc(bld, SCAR_TKIND_BUF_F32,  SCAR_LID_BEHRENS_SCHARF, SCAR_BEHRENS_TOTAL_ROWS, dk, 0, 1.0f, 0.0f, (uint64_t)SCAR_BEHRENS_TOTAL_ROWS * dk * 4ULL, "behrens_scharf");
    }
    scar_v9_reserve_desc(bld, SCAR_TKIND_BUF_F32,  SCAR_LID_HEAD_SCALARS,     SCAR_HS_COUNT,   1, sp->head_bus_caps, sp->vacuum_kappa, sp->f2_coalesce_theta, (uint64_t)SCAR_HS_COUNT * 4ULL, "head_scalars");
    if (sp->want_p3d) {
        scar_v9_reserve_desc(bld, SCAR_TKIND_POLE_F32, SCAR_LID_POINT3D_POLES, SCAR_P3D_NUM_ANCHORS, dw + 3u, 0, 1.0f, 0.0f, (uint64_t)SCAR_P3D_NUM_ANCHORS * (dw + 3u) * 4ULL, "point3d_poles");
    }

    scar_v9_reserve_desc(bld, SCAR_TKIND_E8_CODES, SCAR_LID_BUS_QKV_E8, out_qkv, in_qkv, rs, sp->tau_qkv, 0.0f, scar_op_e8_ms_slab_bytes(out_qkv, in_qkv), "bus_qkv_e8");
    if (rs > 0u) {
        scar_v9_reserve_desc(bld, SCAR_TKIND_TERN_PACKED, SCAR_LID_BUS_QKV_TERN_A, rs, in_qkv, rs, 0.0f, 0.0f, scar_op_ta_bytes(rs, in_qkv), "bus_qkv_ta");
        scar_v9_reserve_desc(bld, SCAR_TKIND_TERN_PACKED, SCAR_LID_BUS_QKV_TERN_B, out_qkv, rs, rs, 0.0f, 0.0f, scar_op_tb_bytes(out_qkv, rs), "bus_qkv_tb");
    }

    if (sp->want_tri) {
        scar_v9_reserve_desc(bld, SCAR_TKIND_E8_CODES, SCAR_LID_TRI_COMPASS_E8, db, 3u * dw, rs, sp->tau_tri, 0.0f, scar_op_e8_ms_slab_bytes(db, 3u * dw), "tri_compass_e8");
        if (rs > 0u) {
            scar_v9_reserve_desc(bld, SCAR_TKIND_TERN_PACKED, SCAR_LID_TRI_COMPASS_TERN_A, rs, 3u * dw, rs, 0.0f, 0.0f, scar_op_ta_bytes(rs, 3u * dw), "tri_compass_ta");
            scar_v9_reserve_desc(bld, SCAR_TKIND_TERN_PACKED, SCAR_LID_TRI_COMPASS_TERN_B, db, rs, rs, 0.0f, 0.0f, scar_op_tb_bytes(db, rs), "tri_compass_tb");
        }
    }
    if (sp->want_p3v) {
        scar_v9_reserve_desc(bld, SCAR_TKIND_E8_CODES, SCAR_LID_POINT3D_VEL_E8, 64u, dw + 64u, rs, sp->tau_p3v, 0.0f, scar_op_e8_ms_slab_bytes(64u, dw + 64u), "point3d_vel_e8");
        if (rs > 0u) {
            scar_v9_reserve_desc(bld, SCAR_TKIND_TERN_PACKED, SCAR_LID_POINT3D_VEL_TA, rs, dw + 64u, rs, 0.0f, 0.0f, scar_op_ta_bytes(rs, dw + 64u), "point3d_vel_ta");
            scar_v9_reserve_desc(bld, SCAR_TKIND_TERN_PACKED, SCAR_LID_POINT3D_VEL_TB, 64u, rs, rs, 0.0f, 0.0f, scar_op_tb_bytes(64u, rs), "point3d_vel_tb");
        }
    }

    for (uint32_t m = 0u; m < M; ++m) {
        char nm[32];
        snprintf(nm, sizeof(nm), "flow_f_e8_c%u", m);
        scar_v9_reserve_desc(bld, SCAR_TKIND_E8_CODES, (uint16_t)SCAR_LID_FLOW_F_E8(m), out_ff, in_ff, rs, sp->tau_flow, 0.0f, scar_op_e8_ms_slab_bytes(out_ff, in_ff), nm);
        if (rs > 0u) {
            snprintf(nm, sizeof(nm), "flow_f_ta_c%u", m);
            scar_v9_reserve_desc(bld, SCAR_TKIND_TERN_PACKED, (uint16_t)SCAR_LID_FLOW_F_TA(m), rs, in_ff, rs, 0.0f, 0.0f, scar_op_ta_bytes(rs, in_ff), nm);
            snprintf(nm, sizeof(nm), "flow_f_tb_c%u", m);
            scar_v9_reserve_desc(bld, SCAR_TKIND_TERN_PACKED, (uint16_t)SCAR_LID_FLOW_F_TB(m), out_ff, rs, rs, 0.0f, 0.0f, scar_op_tb_bytes(out_ff, rs), nm);
        }
        if (E > 0u && rm > 0u) {
            snprintf(nm, sizeof(nm), "mos_f_p_c%u", m);
            scar_v9_reserve_desc(bld, SCAR_TKIND_POLE_F32, (uint16_t)SCAR_LID_FLOW_F_MOS_P(m), E, dw, rm, 1.0f, 0.0f, (uint64_t)E * dw * 4ULL, nm);
            snprintf(nm, sizeof(nm), "mos_f_kg_c%u", m);
            scar_v9_reserve_desc(bld, SCAR_TKIND_BUF_F32,  (uint16_t)SCAR_LID_FLOW_F_MOS_KG(m), 2u, E, rm, 1.0f, sp->mos_topk_f32, 2ULL * E * 4ULL, nm);
            snprintf(nm, sizeof(nm), "mos_f_u_c%u", m);
            scar_v9_reserve_desc(bld, SCAR_TKIND_MOS_2BIT, (uint16_t)SCAR_LID_FLOW_F_MOS_U(m), E * rm, df, rm, 1.0f, 0.0f, (uint64_t)(E * rm) * scar_ternary_row_bytes(df), nm);
            snprintf(nm, sizeof(nm), "mos_f_a_c%u", m);
            scar_v9_reserve_desc(bld, SCAR_TKIND_MOS_2BIT, (uint16_t)SCAR_LID_FLOW_F_MOS_A(m), E * rm, dw + db, rm, 1.0f, 0.0f, (uint64_t)(E * rm) * scar_ternary_row_bytes(dw + db), nm);
            snprintf(nm, sizeof(nm), "mos_f_b_c%u", m);
            scar_v9_reserve_desc(bld, SCAR_TKIND_MOS_2BIT, (uint16_t)SCAR_LID_FLOW_F_MOS_B(m), E * rm, df, rm, 1.0f, 0.0f, (uint64_t)(E * rm) * scar_ternary_row_bytes(df), nm);
        }

        snprintf(nm, sizeof(nm), "flow_w_e8_c%u", m);
        scar_v9_reserve_desc(bld, SCAR_TKIND_E8_CODES, (uint16_t)SCAR_LID_FLOW_W_E8(m), out_fw, in_fw, rs, sp->tau_flow, 0.0f, scar_op_e8_ms_slab_bytes(out_fw, in_fw), nm);
        if (rs > 0u) {
            snprintf(nm, sizeof(nm), "flow_w_ta_c%u", m);
            scar_v9_reserve_desc(bld, SCAR_TKIND_TERN_PACKED, (uint16_t)SCAR_LID_FLOW_W_TA(m), rs, in_fw, rs, 0.0f, 0.0f, scar_op_ta_bytes(rs, in_fw), nm);
            snprintf(nm, sizeof(nm), "flow_w_tb_c%u", m);
            scar_v9_reserve_desc(bld, SCAR_TKIND_TERN_PACKED, (uint16_t)SCAR_LID_FLOW_W_TB(m), out_fw, rs, rs, 0.0f, 0.0f, scar_op_tb_bytes(out_fw, rs), nm);
        }
        if (E > 0u && rm > 0u) {
            snprintf(nm, sizeof(nm), "mos_w_p_c%u", m);
            scar_v9_reserve_desc(bld, SCAR_TKIND_POLE_F32, (uint16_t)SCAR_LID_FLOW_W_MOS_P(m), E, df, rm, 1.0f, 0.0f, (uint64_t)E * df * 4ULL, nm);
            snprintf(nm, sizeof(nm), "mos_w_kg_c%u", m);
            scar_v9_reserve_desc(bld, SCAR_TKIND_BUF_F32,  (uint16_t)SCAR_LID_FLOW_W_MOS_KG(m), 2u, E, rm, 1.0f, sp->mos_topk_f32, 2ULL * E * 4ULL, nm);
            snprintf(nm, sizeof(nm), "mos_w_u_c%u", m);
            scar_v9_reserve_desc(bld, SCAR_TKIND_MOS_2BIT, (uint16_t)SCAR_LID_FLOW_W_MOS_U(m), E * rm, dw, rm, 1.0f, 0.0f, (uint64_t)(E * rm) * scar_ternary_row_bytes(dw), nm);
            snprintf(nm, sizeof(nm), "mos_w_a_c%u", m);
            scar_v9_reserve_desc(bld, SCAR_TKIND_MOS_2BIT, (uint16_t)SCAR_LID_FLOW_W_MOS_A(m), E * rm, df + db, rm, 1.0f, 0.0f, (uint64_t)(E * rm) * scar_ternary_row_bytes(df + db), nm);
            snprintf(nm, sizeof(nm), "mos_w_b_c%u", m);
            scar_v9_reserve_desc(bld, SCAR_TKIND_MOS_2BIT, (uint16_t)SCAR_LID_FLOW_W_MOS_B(m), E * rm, dw, rm, 1.0f, 0.0f, (uint64_t)(E * rm) * scar_ternary_row_bytes(dw), nm);
        }

        if (sp->want_mix) {
            snprintf(nm, sizeof(nm), "mix_w_e8_c%u", m);
            scar_v9_reserve_desc(bld, SCAR_TKIND_E8_CODES, (uint16_t)SCAR_LID_MIX_W_E8(m), dw, df + db, rs, sp->tau_mix, 0.0f, scar_op_e8_ms_slab_bytes(dw, df + db), nm);
            if (rs > 0u) {
                snprintf(nm, sizeof(nm), "mix_w_ta_c%u", m);
                scar_v9_reserve_desc(bld, SCAR_TKIND_TERN_PACKED, (uint16_t)SCAR_LID_MIX_W_TA(m), rs, df + db, rs, 0.0f, 0.0f, scar_op_ta_bytes(rs, df + db), nm);
                snprintf(nm, sizeof(nm), "mix_w_tb_c%u", m);
                scar_v9_reserve_desc(bld, SCAR_TKIND_TERN_PACKED, (uint16_t)SCAR_LID_MIX_W_TB(m), dw, rs, rs, 0.0f, 0.0f, scar_op_tb_bytes(dw, rs), nm);
            }
            snprintf(nm, sizeof(nm), "mix_f_e8_c%u", m);
            scar_v9_reserve_desc(bld, SCAR_TKIND_E8_CODES, (uint16_t)SCAR_LID_MIX_F_E8(m), df, dw + db, rs, sp->tau_mix, 0.0f, scar_op_e8_ms_slab_bytes(df, dw + db), nm);
            if (rs > 0u) {
                snprintf(nm, sizeof(nm), "mix_f_ta_c%u", m);
                scar_v9_reserve_desc(bld, SCAR_TKIND_TERN_PACKED, (uint16_t)SCAR_LID_MIX_F_TA(m), rs, dw + db, rs, 0.0f, 0.0f, scar_op_ta_bytes(rs, dw + db), nm);
                snprintf(nm, sizeof(nm), "mix_f_tb_c%u", m);
                scar_v9_reserve_desc(bld, SCAR_TKIND_TERN_PACKED, (uint16_t)SCAR_LID_MIX_F_TB(m), df, rs, rs, 0.0f, 0.0f, scar_op_tb_bytes(df, rs), nm);
            }
        }
        if (sp->cycle_has_mem != NULL && m > 0u && sp->cycle_has_mem[m] != 0u) {
            snprintf(nm, sizeof(nm), "mem_qkv_e8_c%u", m);
            scar_v9_reserve_desc(bld, SCAR_TKIND_E8_CODES, (uint16_t)SCAR_LID_CYCLE_MEM_QKV_E8(m), out_qkv, in_qkv, rs, sp->tau_qkv, 0.0f, scar_op_e8_ms_slab_bytes(out_qkv, in_qkv), nm);
            if (rs > 0u) {
                snprintf(nm, sizeof(nm), "mem_qkv_ta_c%u", m);
                scar_v9_reserve_desc(bld, SCAR_TKIND_TERN_PACKED, (uint16_t)SCAR_LID_CYCLE_MEM_QKV_TA(m), rs, in_qkv, rs, 0.0f, 0.0f, scar_op_ta_bytes(rs, in_qkv), nm);
                snprintf(nm, sizeof(nm), "mem_qkv_tb_c%u", m);
                scar_v9_reserve_desc(bld, SCAR_TKIND_TERN_PACKED, (uint16_t)SCAR_LID_CYCLE_MEM_QKV_TB(m), out_qkv, rs, rs, 0.0f, 0.0f, scar_op_tb_bytes(out_qkv, rs), nm);
            }
        }
    }
}

int scar_build_crystal_model_v9_to_alloc(
    const ScarEngineConfig* cfg_in,
    const uint8_t* seed_utf8,
    size_t seed_len,
    uint8_t** out_img,
    size_t* out_total_bytes
) {
    if (out_img == NULL || out_total_bytes == NULL) return -1;
    *out_img = NULL;
    *out_total_bytes = 0u;

    ScarEngineConfig cfg;
    if (cfg_in != NULL) {
        cfg = *cfg_in;
    } else {
        scar_default_config(&cfg, 192u);
    }

    if (cfg.vocab_size > 65535u ||
        cfg.d_form > SCAR_MAX_DIM_ALIGN64 || cfg.d_world > SCAR_MAX_DIM_ALIGN64 ||
        cfg.d_bus > SCAR_MAX_DIM_ALIGN64 || cfg.d_key > SCAR_MAX_DIM_ALIGN64 ||
        cfg.num_cycles > SCAR_MAX_MACRO_CYCLES || cfg.num_subspaces > 65535u ||
        cfg.scar_rank == 0u || cfg.scar_rank > 65535u || cfg.mos_rank > 65535u || cfg.num_mos_experts > SCAR_MAX_MOS_EXPERTS ||
        !scar_isfinite_f32(cfg.rrr_rho_thresh) ||
        scar_validate_and_clamp_exec_thresholds(
            &cfg.f2_coalesce_theta, &cfg.s1_g0_theta,
            &cfg.s2_surprise_theta, &cfg.vacuum_kappa) != 0) {
        return -1;
    }
    cfg.rrr_rho_thresh = fmaxf(cfg.rrr_rho_thresh, 0.0f);

    const int is_lean = (cfg.lean_mode != 0u) ? 1 : 0;
    const int is_mh   = (cfg.enable_scache_mh != 0u) ? 1 : 0;
    const int has_3d  = (cfg.enable_point_3d != 0u) ? 1 : 0;
    uint32_t V   = (cfg.vocab_size > 0u) ? cfg.vocab_size : 256u;
    uint32_t df  = scar_model_align64_dim(cfg.d_form);
    uint32_t dw  = scar_model_align64_dim(cfg.d_world);
    uint32_t db  = scar_model_align64_dim(cfg.d_bus);
    uint32_t dk  = scar_model_align64_dim(cfg.d_key);
    uint32_t M   = (cfg.num_cycles > 0u) ? cfg.num_cycles : 1u;
    uint32_t G   = (cfg.num_subspaces > 0u) ? cfg.num_subspaces : (is_mh ? (db >> 6) : 4u);
    uint32_t l_mem = (cfg.num_mem_stages > 0u) ? cfg.num_mem_stages : 1u;
    uint32_t rb  = (cfg.base_rank > 0u) ? cfg.base_rank : (is_lean ? 4u : 8u);
    uint32_t rs  = cfg.scar_rank;
    uint32_t E   = cfg.num_mos_experts;
    uint32_t rm  = (E > 0u && cfg.mos_rank > 0u) ? cfg.mos_rank : 0u;
    uint32_t topk = (cfg.mos_top_k > 0u) ? cfg.mos_top_k : (is_lean ? 1u : 2u);
    if (topk > SCAR_MOS_MAX_TOPK) topk = SCAR_MOS_MAX_TOPK;
    if (E > 0u && topk > E) topk = E;

    if (is_mh) {
        if (is_lean || !scar_core_mh_geometry_valid(db, dk, G) || l_mem == 0u || l_mem > M) {
            return -1;
        }
    } else if (l_mem > 1u) {
        return -1;
    }

    uint32_t eff_bb = 1u;
    if (scar_validate_sfield_bus_caps(cfg.ring_len, cfg.biorth_slots, cfg.biorth_buckets, &eff_bb) != 0) {
        return -1;
    }
    uint32_t d_max_fw = (df > dw) ? df : dw;
    if (V > 65535u || df == 0u || dw == 0u || db == 0u || dk == 0u || G == 0u || (db % G) != 0u ||
        df > SCAR_MAX_DIM_ALIGN64 || dw > SCAR_MAX_DIM_ALIGN64 || db > SCAR_MAX_DIM_ALIGN64 || dk > SCAR_MAX_DIM_ALIGN64 ||
        M > SCAR_MAX_MACRO_CYCLES || G > 65535u || rs > 65535u || E > SCAR_MAX_MOS_EXPERTS ||
        (uint64_t)rb > (uint64_t)INT32_MAX / (2ULL * (uint64_t)d_max_fw) ||
        (E > 0u && rm > 0u && (uint64_t)E > (uint64_t)INT32_MAX / (uint64_t)rm)) {
        return -1;
    }

    uint32_t in_qkv  = df + dw;
    uint32_t out_qkv = scar_model_qkv_rows(dk, db, G);
    uint32_t in_ff   = scar_model_flow_cond_cols(dw, db);
    uint32_t out_ff  = 2u * df * rb;
    uint32_t in_fw   = scar_model_flow_cond_cols(df, db);
    uint32_t out_fw  = 2u * dw * rb;

    size_t max_descs = (size_t)scar_sfield_v9_max_descriptors(M);
    ScarDescBuilderV9 bld;
    bld.descs = (ScarTensorDescV9*)calloc(max_descs, sizeof(ScarTensorDescV9));
    if (bld.descs == NULL) return -1;
    bld.count = 0u;
    bld.cap = max_descs;
    bld.cur_offset = 0ULL;

    uint32_t packed_bus_caps = scar_pack_sfield_bus_caps(cfg.ring_len, cfg.biorth_slots);
    uint32_t f2_pb = (cfg.f2_max_patch_bytes > 0u) ? cfg.f2_max_patch_bytes : (is_lean ? 1u : 8u);
    uint32_t wy_csz = (cfg.wy_chunk_size > 0u) ? cfg.wy_chunk_size : (is_lean ? 16u : 64u);
    uint32_t packed_golden_caps = scar_pack_golden_exec_caps(f2_pb, wy_csz);

    /* Pass 1: Register descriptors via single-source scar_v9_reserve_model_descriptors */
    uint8_t* cyc_mem_map = NULL;
    if (is_mh && l_mem > 1u) {
        cyc_mem_map = (uint8_t*)calloc((size_t)M, 1u);
        if (cyc_mem_map == NULL) {
            free(bld.descs);
            return -1;
        }
        for (uint32_t m = 1u; m < M; ++m) {
            if (scar_core_cycle_has_interleaved_mem(m, M, l_mem)) {
                cyc_mem_map[m] = 1u;
            }
        }
    }
    ScarV9ModelDescLayoutSpec sp;
    memset(&sp, 0, sizeof(sp));
    sp.V = V; sp.df = df; sp.dw = dw; sp.db = db; sp.dk = dk;
    sp.G = G; sp.M = M; sp.rb = rb; sp.rs = rs; sp.E = E; sp.rm = rm;
    sp.want_vp = !is_lean; sp.want_gu = 1; sp.want_bs = !is_lean;
    sp.want_p3d = has_3d; sp.want_tri = !is_lean; sp.want_p3v = has_3d; sp.want_mix = !is_lean;
    sp.golden_caps = packed_golden_caps;
    sp.head_bus_caps = packed_bus_caps;
    sp.out_bus_biorth_bkts = scar_pack_sfield_biorth_buckets(eff_bb);
    sp.s1_g0_theta = cfg.s1_g0_theta;
    sp.s2_surprise_theta = cfg.s2_surprise_theta;
    sp.vacuum_kappa = cfg.vacuum_kappa;
    sp.f2_coalesce_theta = cfg.f2_coalesce_theta;
    sp.mos_topk_f32 = (float)topk;
    sp.tau_qkv = SCAR_INIT_TAU_BUS_QKV; sp.tau_tri = SCAR_INIT_TAU_TRI_COMPASS; sp.tau_p3v = SCAR_INIT_TAU_POINT3D_VEL; sp.tau_flow = SCAR_INIT_TAU_FLOW; sp.tau_mix = SCAR_INIT_TAU_MIX;
    sp.cycle_has_mem = cyc_mem_map;
    scar_v9_reserve_model_descriptors(&bld, &sp);
    free(cyc_mem_map);
    cyc_mem_map = NULL;

    uint64_t desc_offset = 64ULL;
    uint64_t payload_offset = SCAR_ALIGN64_U64(desc_offset + (uint64_t)bld.count * sizeof(ScarTensorDescV9));
    for (size_t i = 0; i < bld.count; ++i) {
        bld.descs[i].byte_offset += payload_offset;
    }
    size_t total_bytes = (size_t)SCAR_ALIGN64_U64(payload_offset + bld.cur_offset);

    void* img_raw = scar_aligned_alloc64(total_bytes);
    if (img_raw == NULL) {
        free(bld.descs);
        return -1;
    }
    memset(img_raw, 0, total_bytes);
    uint8_t* img = (uint8_t*)img_raw;

    #define FIND_DESC(lid_val) scar_sfield_v9_find_mut_desc(bld.descs, (uint32_t)bld.count, (uint16_t)(lid_val))

    /* Seed bipartite byte poles (PPMI-1.5 if seed_utf8 given and V == 256, else pure harmonic frames) */
    ScarTensorDescV9* d_bf = FIND_DESC(SCAR_LID_BYTE_FORM_POLES);
    ScarTensorDescV9* d_bw = FIND_DESC(SCAR_LID_BYTE_WORLD_POLES);
    ScarTensorDescV9* d_rf = FIND_DESC(SCAR_LID_REFLEX_POLES);
    ScarTensorDescV9* d_of = FIND_DESC(SCAR_LID_OUT_FORM_ANCHORS);
    ScarTensorDescV9* d_ow = FIND_DESC(SCAR_LID_OUT_WORLD_ANCHORS);
    ScarTensorDescV9* d_ob = FIND_DESC(SCAR_LID_OUT_BUS_ANCHORS);

    float* p_bf = (float*)(void*)(img + d_bf->byte_offset);
    float* p_bw = (float*)(void*)(img + d_bw->byte_offset);
    float* p_rf = (float*)(void*)(img + d_rf->byte_offset);
    float* p_of = (float*)(void*)(img + d_of->byte_offset);
    float* p_ow = (float*)(void*)(img + d_ow->byte_offset);
    float* p_ob = (float*)(void*)(img + d_ob->byte_offset);

    if (V == 256u && seed_utf8 != NULL && seed_len >= 8u) {
        scar_ppmi15_bipartite_frames_c99(seed_utf8, seed_len, df, dw, p_bf, p_bw);
        /* Couple reflex & output anchors with harmonic blend */
        scar_build_harmonic_unit_frame_f32(p_rf, (int)V, (int)df, 433ULL);
        for (uint32_t v = 0; v < V; ++v) {
            for (uint32_t c = 0; c < df; ++c) {
                p_rf[v * df + c] = 0.70f * p_bf[v * df + c] + 0.30f * p_rf[v * df + c];
            }
            scar_unit_row_2e_f32(p_rf + v * df, p_rf + v * df, (int)df, SCAR_UNIT_NORM_EPS_F32);
        }
        memcpy(p_of, p_rf, (size_t)V * df * sizeof(float));
        memcpy(p_ow, p_bw, (size_t)V * dw * sizeof(float));
        /* Vacuum 0x00 anchor separated on its own harmonic axis */
        scar_build_harmonic_unit_frame_f32(p_ob, (int)V, (int)db, 547ULL);
        if (db == dw) {
            for (uint32_t v = 0; v < V; ++v) {
                for (uint32_t c = 0; c < db; ++c) {
                    p_ob[v * db + c] = 0.65f * p_bw[v * dw + c] + 0.35f * p_ob[v * db + c];
                }
                scar_unit_row_2e_f32(p_ob + v * db, p_ob + v * db, (int)db, SCAR_UNIT_NORM_EPS_F32);
            }
        }
    } else {
        scar_build_harmonic_unit_frame_f32(p_bf, (int)V, (int)df, 101ULL);
        scar_build_harmonic_unit_frame_f32(p_bw, (int)V, (int)dw, 211ULL);
        scar_build_harmonic_unit_frame_f32(p_rf, (int)V, (int)df, 433ULL);
        scar_build_harmonic_unit_frame_f32(p_of, (int)V, (int)df, 503ULL);
        scar_build_harmonic_unit_frame_f32(p_ow, (int)V, (int)dw, 521ULL);
        scar_build_harmonic_unit_frame_f32(p_ob, (int)V, (int)db, 547ULL);
    }

    if (!is_lean) {
        ScarTensorDescV9* d_vp = FIND_DESC(SCAR_LID_VALUE_POLE);
        if (d_vp != NULL) {
            scar_build_harmonic_unit_frame_f32((float*)(void*)(img + d_vp->byte_offset), 1, (int)dw, 563ULL);
        }
    }

    {
        ScarTensorDescV9* d_gu = FIND_DESC(SCAR_LID_GOLDEN_U_LANG);
        if (d_gu != NULL) {
            scar_build_harmonic_unit_frame_f32((float*)(void*)(img + d_gu->byte_offset), (int)SCAR_GOLDEN_SLICE_ROWS, (int)dw, 607ULL);
        }
    }

    if (!is_lean) {
        ScarTensorDescV9* d_bs = FIND_DESC(SCAR_LID_BEHRENS_SCHARF);
        if (d_bs != NULL) {
            /* Rows 8..15 = U_J (orthonormal jammer basis), Rows 0..7 = damped oblique dual U_tilde_J = SCAR_BEHRENS_INIT_DAMP_F32 * U_J */
            float* bs_ptr = (float*)(void*)(img + d_bs->byte_offset);
            float* u_tilde = bs_ptr;
            float* u_jam = bs_ptr + (size_t)SCAR_BEHRENS_RANK * dk;
            scar_build_harmonic_unit_frame_f32(u_jam, (int)SCAR_BEHRENS_RANK, (int)dk, 641ULL);
            for (uint32_t i = 0; i < SCAR_BEHRENS_RANK * dk; ++i) {
                u_tilde[i] = SCAR_BEHRENS_INIT_DAMP_F32 * u_jam[i];
            }
        }
    }

    ScarTensorDescV9* d_hs = FIND_DESC(SCAR_LID_HEAD_SCALARS);
    if (d_hs != NULL) {
        d_hs->rank = packed_bus_caps;
        float* hs = (float*)(void*)(img + d_hs->byte_offset);
        scar_head_scalar_default_v9(is_lean, hs);
    }

    if (has_3d) {
        ScarTensorDescV9* d_p3d = FIND_DESC(SCAR_LID_POINT3D_POLES);
        if (d_p3d != NULL) {
            float* p3 = (float*)(void*)(img + d_p3d->byte_offset);
            scar_build_harmonic_unit_frame_f32(p3, (int)SCAR_P3D_NUM_ANCHORS, (int)dw, 701ULL);
            float* dirs3 = p3 + (size_t)SCAR_P3D_NUM_ANCHORS * dw;
            for (uint32_t i = 0u; i < SCAR_P3D_NUM_ANCHORS; ++i) {
                scar_core_p3d_target_crystal_dir(i, dirs3 + i * 3u);
            }
        }
    }

    /* Seed BUS_QKV (+ TRI_COMPASS when !is_lean, + POINT3D_VEL when has_3d) */
    #define E8_SHELLS_PTR(base_ptr, desc_ptr) \
        ((uint16_t*)(void*)((base_ptr) + (desc_ptr)->byte_offset + scar_op_e8_shells_offset((desc_ptr)->rows, (desc_ptr)->cols)))
    int seed_err = 0;
    {
        ScarTensorDescV9* de = FIND_DESC(SCAR_LID_BUS_QKV_E8);
        ScarTensorDescV9* da = (rs > 0u) ? FIND_DESC(SCAR_LID_BUS_QKV_TERN_A) : NULL;
        ScarTensorDescV9* dbb = (rs > 0u) ? FIND_DESC(SCAR_LID_BUS_QKV_TERN_B) : NULL;
        if (scar_seed_e8_ternary_operator(
                (int)out_qkv, (int)in_qkv, (int)rs, de->tau_base, 1201ULL,
                img + de->byte_offset, E8_SHELLS_PTR(img, de),
                da ? (img + da->byte_offset) : NULL,
                dbb ? (img + dbb->byte_offset) : NULL,
                &de->gamma_scar
            ) != 0) {
            seed_err = 1;
        }
    }
    if (!is_lean && !seed_err) {
        ScarTensorDescV9* de = FIND_DESC(SCAR_LID_TRI_COMPASS_E8);
        ScarTensorDescV9* da = (rs > 0u) ? FIND_DESC(SCAR_LID_TRI_COMPASS_TERN_A) : NULL;
        ScarTensorDescV9* dbb = (rs > 0u) ? FIND_DESC(SCAR_LID_TRI_COMPASS_TERN_B) : NULL;
        if (de != NULL) {
            if (scar_seed_e8_ternary_operator(
                    (int)db, (int)(3u * dw), (int)rs, de->tau_base, 1301ULL,
                    img + de->byte_offset, E8_SHELLS_PTR(img, de),
                    da ? (img + da->byte_offset) : NULL,
                    dbb ? (img + dbb->byte_offset) : NULL,
                    &de->gamma_scar
                ) != 0) {
                seed_err = 1;
            }
        }
    }
    if (has_3d && !seed_err) {
        ScarTensorDescV9* dp3v = FIND_DESC(SCAR_LID_POINT3D_VEL_E8);
        ScarTensorDescV9* dp3a = (rs > 0u) ? FIND_DESC(SCAR_LID_POINT3D_VEL_TA) : NULL;
        ScarTensorDescV9* dp3b = (rs > 0u) ? FIND_DESC(SCAR_LID_POINT3D_VEL_TB) : NULL;
        if (dp3v != NULL) {
            if (scar_seed_e8_ternary_operator(
                    64, (int)(dw + 64u), (int)rs, dp3v->tau_base, 1409ULL,
                    img + dp3v->byte_offset, E8_SHELLS_PTR(img, dp3v),
                    dp3a ? (img + dp3a->byte_offset) : NULL,
                    dp3b ? (img + dp3b->byte_offset) : NULL,
                    &dp3v->gamma_scar
                ) != 0) {
                seed_err = 1;
            }
        }
    }

    /* Seed Macro-Cycles 0 .. M-1 */
    for (uint32_t m = 0; m < M && !seed_err; ++m) {
        {
            ScarTensorDescV9* de = FIND_DESC(SCAR_LID_FLOW_F_E8(m));
            ScarTensorDescV9* da = (rs > 0u) ? FIND_DESC(SCAR_LID_FLOW_F_TA(m)) : NULL;
            ScarTensorDescV9* dbb = (rs > 0u) ? FIND_DESC(SCAR_LID_FLOW_F_TB(m)) : NULL;
            if (scar_seed_e8_ternary_operator(
                    (int)out_ff, (int)in_ff, (int)rs, de->tau_base, 2003ULL + m * 131ULL,
                    img + de->byte_offset, E8_SHELLS_PTR(img, de),
                    da ? (img + da->byte_offset) : NULL,
                    dbb ? (img + dbb->byte_offset) : NULL,
                    &de->gamma_scar
                ) != 0) {
                seed_err = 1;
                break;
            }
        }
        if (E > 0u && rm > 0u) {
            ScarTensorDescV9* dp  = FIND_DESC(SCAR_LID_FLOW_F_MOS_P(m));
            ScarTensorDescV9* dkg = FIND_DESC(SCAR_LID_FLOW_F_MOS_KG(m));
            ScarTensorDescV9* du  = FIND_DESC(SCAR_LID_FLOW_F_MOS_U(m));
            ScarTensorDescV9* da  = FIND_DESC(SCAR_LID_FLOW_F_MOS_A(m));
            ScarTensorDescV9* dbb = FIND_DESC(SCAR_LID_FLOW_F_MOS_B(m));
            scar_build_harmonic_unit_frame_f32((float*)(void*)(img + dp->byte_offset), (int)E, (int)dw, 3001ULL + m * 97ULL);
            float* kg = (float*)(void*)(img + dkg->byte_offset);
            float kap_f0 = scar_mos_scaled_kappa_f32(dw);
            for (uint32_t e = 0; e < E; ++e) {
                kg[e] = kap_f0;                      /* row 0: dimension-scaled horizon kappa */
                kg[E + e] = SCAR_MOS_SEED_T0_GAMMA;  /* row 1: specialist gain gamma */
            }
            uint32_t max_cols_f = (df > dw + db) ? df : (dw + db);
            size_t max_f = (size_t)E * (size_t)rm * (size_t)max_cols_f;
            float* tmp_h = (float*)malloc(max_f * sizeof(float));
            if (tmp_h == NULL) {
                seed_err = 1;
                break;
            }
            scar_build_harmonic_unit_frame_f32(tmp_h, (int)(E * rm), (int)df, 3109ULL + m * 71ULL);
            scar_quantize_and_pack_ternary_2bit(tmp_h, (int)(E * rm), (int)df, img + du->byte_offset);
            scar_build_harmonic_unit_frame_f32(tmp_h, (int)(E * rm), (int)(dw + db), 3203ULL + m * 73ULL);
            scar_quantize_and_pack_ternary_2bit(tmp_h, (int)(E * rm), (int)(dw + db), img + da->byte_offset);
            scar_build_harmonic_unit_frame_f32(tmp_h, (int)(E * rm), (int)df, 3307ULL + m * 79ULL);
            scar_quantize_and_pack_ternary_2bit(tmp_h, (int)(E * rm), (int)df, img + dbb->byte_offset);
            free(tmp_h);
        }

        {
            ScarTensorDescV9* de = FIND_DESC(SCAR_LID_FLOW_W_E8(m));
            ScarTensorDescV9* da = (rs > 0u) ? FIND_DESC(SCAR_LID_FLOW_W_TA(m)) : NULL;
            ScarTensorDescV9* dbb = (rs > 0u) ? FIND_DESC(SCAR_LID_FLOW_W_TB(m)) : NULL;
            if (scar_seed_e8_ternary_operator(
                    (int)out_fw, (int)in_fw, (int)rs, de->tau_base, 4001ULL + m * 137ULL,
                    img + de->byte_offset, E8_SHELLS_PTR(img, de),
                    da ? (img + da->byte_offset) : NULL,
                    dbb ? (img + dbb->byte_offset) : NULL,
                    &de->gamma_scar
                ) != 0) {
                seed_err = 1;
                break;
            }
        }
        if (E > 0u && rm > 0u) {
            ScarTensorDescV9* dp  = FIND_DESC(SCAR_LID_FLOW_W_MOS_P(m));
            ScarTensorDescV9* dkg = FIND_DESC(SCAR_LID_FLOW_W_MOS_KG(m));
            ScarTensorDescV9* du  = FIND_DESC(SCAR_LID_FLOW_W_MOS_U(m));
            ScarTensorDescV9* da  = FIND_DESC(SCAR_LID_FLOW_W_MOS_A(m));
            ScarTensorDescV9* dbb = FIND_DESC(SCAR_LID_FLOW_W_MOS_B(m));
            scar_build_harmonic_unit_frame_f32((float*)(void*)(img + dp->byte_offset), (int)E, (int)df, 5003ULL + m * 83ULL);
            float* kg = (float*)(void*)(img + dkg->byte_offset);
            float kap_w0 = scar_mos_scaled_kappa_f32(df);
            for (uint32_t e = 0; e < E; ++e) {
                kg[e] = kap_w0;
                kg[E + e] = SCAR_MOS_SEED_T0_GAMMA;
            }
            uint32_t max_cols_w = (dw > df + db) ? dw : (df + db);
            size_t max_f = (size_t)E * (size_t)rm * (size_t)max_cols_w;
            float* tmp_h = (float*)malloc(max_f * sizeof(float));
            if (tmp_h == NULL) {
                seed_err = 1;
                break;
            }
            scar_build_harmonic_unit_frame_f32(tmp_h, (int)(E * rm), (int)dw, 5107ULL + m * 89ULL);
            scar_quantize_and_pack_ternary_2bit(tmp_h, (int)(E * rm), (int)dw, img + du->byte_offset);
            scar_build_harmonic_unit_frame_f32(tmp_h, (int)(E * rm), (int)(df + db), 5209ULL + m * 101ULL);
            scar_quantize_and_pack_ternary_2bit(tmp_h, (int)(E * rm), (int)(df + db), img + da->byte_offset);
            scar_build_harmonic_unit_frame_f32(tmp_h, (int)(E * rm), (int)dw, 5303ULL + m * 103ULL);
            scar_quantize_and_pack_ternary_2bit(tmp_h, (int)(E * rm), (int)dw, img + dbb->byte_offset);
            free(tmp_h);
        }

        if (!is_lean) {
            ScarTensorDescV9* dmw  = FIND_DESC(SCAR_LID_MIX_W_E8(m));
            ScarTensorDescV9* dmwa = (rs > 0u) ? FIND_DESC(SCAR_LID_MIX_W_TA(m)) : NULL;
            ScarTensorDescV9* dmwb = (rs > 0u) ? FIND_DESC(SCAR_LID_MIX_W_TB(m)) : NULL;
            ScarTensorDescV9* dmf  = FIND_DESC(SCAR_LID_MIX_F_E8(m));
            ScarTensorDescV9* dmfa = (rs > 0u) ? FIND_DESC(SCAR_LID_MIX_F_TA(m)) : NULL;
            ScarTensorDescV9* dmfb = (rs > 0u) ? FIND_DESC(SCAR_LID_MIX_F_TB(m)) : NULL;
            if (dmw != NULL) {
                if (scar_seed_e8_ternary_operator(
                        (int)dw, (int)(df + db), (int)rs, dmw->tau_base, 6007ULL + m * 59ULL,
                        img + dmw->byte_offset, E8_SHELLS_PTR(img, dmw),
                        dmwa ? (img + dmwa->byte_offset) : NULL,
                        dmwb ? (img + dmwb->byte_offset) : NULL,
                        &dmw->gamma_scar
                    ) != 0) {
                    seed_err = 1;
                    break;
                }
            }
            if (dmf != NULL) {
                if (scar_seed_e8_ternary_operator(
                        (int)df, (int)(dw + db), (int)rs, dmf->tau_base, 6101ULL + m * 61ULL,
                        img + dmf->byte_offset, E8_SHELLS_PTR(img, dmf),
                        dmfa ? (img + dmfa->byte_offset) : NULL,
                        dmfb ? (img + dmfb->byte_offset) : NULL,
                        &dmf->gamma_scar
                    ) != 0) {
                    seed_err = 1;
                    break;
                }
            }
        }
        if (m > 0u) {
            ScarTensorDescV9* dmq  = FIND_DESC(SCAR_LID_CYCLE_MEM_QKV_E8(m));
            ScarTensorDescV9* dmqa = (rs > 0u) ? FIND_DESC(SCAR_LID_CYCLE_MEM_QKV_TA(m)) : NULL;
            ScarTensorDescV9* dmqb = (rs > 0u) ? FIND_DESC(SCAR_LID_CYCLE_MEM_QKV_TB(m)) : NULL;
            if (dmq != NULL) {
                if (scar_seed_e8_ternary_operator(
                        (int)out_qkv, (int)in_qkv, (int)rs, dmq->tau_base, 7411ULL + m * 79ULL,
                        img + dmq->byte_offset, E8_SHELLS_PTR(img, dmq),
                        dmqa ? (img + dmqa->byte_offset) : NULL,
                        dmqb ? (img + dmqb->byte_offset) : NULL,
                        &dmq->gamma_scar
                    ) != 0) {
                    seed_err = 1;
                    break;
                }
            }
        }
    }

    #undef E8_SHELLS_PTR
    #undef FIND_DESC

    if (seed_err) {
        free(img_raw);
        free(bld.descs);
        return -1;
    }

    /* Finalize per-tensor CRC32, copy descriptors to img + 64, and seal ScarFieldHeaderV9 */
    for (size_t i = 0; i < bld.count; ++i) {
        bld.descs[i].tensor_crc32 = scar_crc32_compute(
            img + bld.descs[i].byte_offset,
            (size_t)bld.descs[i].byte_len,
            0u
        );
    }
    memcpy(img + desc_offset, bld.descs, bld.count * sizeof(ScarTensorDescV9));

    ScarFieldHeaderV9 hdr;
    memset(&hdr, 0, sizeof(hdr));
    memcpy(hdr.magic, SCAR_SFIELD_MAGIC_V10, 8u);
    hdr.version = SCAR_SFIELD_VERSION_V10;
    hdr.flags = SCAR_SFIELD_FLAG_CRYSTAL_ONLY
              | ((E > 0u && rm > 0u) ? SCAR_SFIELD_FLAG_HAS_MOS : 0u)
              | ((E > 0u && rm > 0u && cfg.enable_mos_dual_cone != 0u) ? SCAR_SFIELD_FLAG_MOS_DUAL_CONE : 0u)
              | (has_3d ? SCAR_SFIELD_FLAG_HAS_3D : 0u)
              | (cfg.lean_mode ? SCAR_SFIELD_FLAG_LEAN_CORE : 0u)
              | (cfg.enable_proper_time_phase ? SCAR_SFIELD_FLAG_PROPER_TIME_SO2 : 0u)
              | (is_mh ? SCAR_SFIELD_FLAG_SCACHE_MH : 0u);
    hdr.d_form = (uint16_t)df;
    hdr.d_world = (uint16_t)dw;
    hdr.d_bus = (uint16_t)db;
    hdr.d_key = (uint16_t)dk;
    hdr.num_cycles = (uint16_t)M;
    hdr.num_subspaces = (uint16_t)G;
    hdr.vocab_size = (uint16_t)V;
    hdr.scar_rank = (uint16_t)rs;
    hdr.num_descriptors = (uint32_t)bld.count;
    hdr.num_mos_experts = (E > 0u && rm > 0u) ? E : 0u;
    hdr.desc_offset = desc_offset;
    hdr.payload_offset = payload_offset;
    scar_seal_header64_crc32(img, total_bytes, &hdr, &hdr.payload_crc32, &hdr.hdr_crc32);

    free(bld.descs);

    *out_img = img;
    *out_total_bytes = total_bytes;
    return 0;
}

int scar_build_crystal_model_v9(
    const char* out_path,
    const ScarEngineConfig* cfg_in,
    const uint8_t* seed_utf8,
    size_t seed_len
) {
    if (out_path == NULL) return -1;
    uint8_t* img = NULL;
    size_t total_bytes = 0u;
    if (scar_build_crystal_model_v9_to_alloc(cfg_in, seed_utf8, seed_len, &img, &total_bytes) != 0 || img == NULL) {
        return -1;
    }
    int rc = scar_write_buffer_atomic(out_path, img, total_bytes);
    free(img);
    return rc;
}

/* ============================================================================
 * 7. Sovereign Isometric Geodesic Width & Macro-Cycle Expansion (Edge -> Core)
 *    Supports both Full Multi-Organ and Scar Lean (SCAR_SFIELD_FLAG_LEAN_CORE /
 *    SCAR_SFIELD_FLAG_PROPER_TIME_SO2) containers with 0.0 w_fast_err!
 * ============================================================================ */

typedef struct {
    uint32_t src_off;
    uint32_t dst_off;
    uint32_t len;
} ScarIsoSegMap;

static void scar_copy_f32_rows_padded(
    const float* src,
    uint32_t rows,
    uint32_t cols0,
    float* dst,
    uint32_t cols1
) {
    memset(dst, 0, (size_t)rows * cols1 * sizeof(float));
    uint32_t cp = (cols0 < cols1) ? cols0 : cols1;
    for (uint32_t r = 0u; r < rows; ++r) {
        memcpy(dst + (size_t)r * cols1, src + (size_t)r * cols0, (size_t)cp * sizeof(float));
    }
}

static void scar_expand_e8_ternary_segmented(
    const uint8_t* src_base,
    const ScarTensorDescV9* s_e8,
    const ScarTensorDescV9* s_ta,
    const ScarTensorDescV9* s_tb,
    uint8_t* dst_base,
    ScarTensorDescV9* d_e8,
    ScarTensorDescV9* d_ta,
    ScarTensorDescV9* d_tb,
    const ScarIsoSegMap* row_segs,
    int n_row_segs,
    const ScarIsoSegMap* col_segs,
    int n_col_segs
) {
    if (s_e8 == NULL || d_e8 == NULL) return;
    uint32_t I0 = s_e8->cols;
    uint32_t I1 = d_e8->cols;
    float width_gain = sqrtf((float)I1 / (float)I0);

    d_e8->tau_base   = scar_sanitize_f32(s_e8->tau_base * width_gain);
    d_e8->gamma_scar = scar_sanitize_f32(s_e8->gamma_scar * width_gain);

    const uint8_t* sc_ptr = src_base + s_e8->byte_offset;
    const uint16_t* ssh_ptr = (const uint16_t*)(const void*)(sc_ptr + scar_op_e8_shells_offset(s_e8->rows, I0));
    uint8_t* dc_ptr = dst_base + d_e8->byte_offset;
    uint16_t* dsh_ptr = (uint16_t*)(void*)(dc_ptr + scar_op_e8_shells_offset(d_e8->rows, I1));
    uint32_t s_row_b  = I0 >> 3;
    uint32_t d_row_b  = I1 >> 3;
    uint32_t s_row_sh = I0 >> 6;
    uint32_t d_row_sh = I1 >> 6;

    for (int rs = 0; rs < n_row_segs; ++rs) {
        for (uint32_t r = 0u; r < row_segs[rs].len; ++r) {
            const uint8_t* s_row = sc_ptr + (size_t)(row_segs[rs].src_off + r) * s_row_b;
            uint8_t* d_row = dc_ptr + (size_t)(row_segs[rs].dst_off + r) * d_row_b;
            const uint16_t* s_sh = ssh_ptr + (size_t)(row_segs[rs].src_off + r) * s_row_sh;
            uint16_t* d_sh = dsh_ptr + (size_t)(row_segs[rs].dst_off + r) * d_row_sh;
            for (int cs = 0; cs < n_col_segs; ++cs) {
                memcpy(
                    d_row + (col_segs[cs].dst_off >> 3),
                    s_row + (col_segs[cs].src_off >> 3),
                    (size_t)(col_segs[cs].len >> 3)
                );
                if (((col_segs[cs].src_off | col_segs[cs].dst_off | col_segs[cs].len) & 63u) == 0u) {
                    memcpy(
                        d_sh + (col_segs[cs].dst_off >> 6),
                        s_sh + (col_segs[cs].src_off >> 6),
                        (size_t)(col_segs[cs].len >> 6) * sizeof(uint16_t)
                    );
                } else {
                    /* Octad-level fallback preserves shells if any segment is 8-aligned but not 64-aligned */
                    uint32_t n_oct = col_segs[cs].len >> 3;
                    for (uint32_t o8 = 0u; o8 < n_oct; ++o8) {
                        uint32_t sg = (col_segs[cs].src_off >> 3) + o8;
                        uint32_t dg = (col_segs[cs].dst_off >> 3) + o8;
                        uint32_t sv = scar_core_e8_ms_unpack_octad((uint32_t)s_sh[sg >> 3], sg & 7u);
                        uint32_t dsh_shift = (dg & 7u) * 2u;
                        d_sh[dg >> 3] = (uint16_t)((d_sh[dg >> 3] & ~(3u << dsh_shift)) | ((sv & 3u) << dsh_shift));
                    }
                }
            }
        }
    }

    if (s_ta != NULL && d_ta != NULL && s_tb != NULL && d_tb != NULL &&
        s_e8->rank > 0u && s_e8->rank <= d_ta->rows) {
        uint32_t rank = s_e8->rank;
        const uint8_t* sta = src_base + s_ta->byte_offset;
        uint8_t* dta = dst_base + d_ta->byte_offset;
        uint32_t sa_b = scar_ternary_row_bytes(I0);
        uint32_t da_b = scar_ternary_row_bytes(I1);
        for (uint32_t k = 0u; k < rank; ++k) {
            for (int cs = 0; cs < n_col_segs; ++cs) {
                memcpy(
                    dta + (size_t)k * da_b + (col_segs[cs].dst_off >> 2),
                    sta + (size_t)k * sa_b + (col_segs[cs].src_off >> 2),
                    (size_t)scar_ternary_row_bytes(col_segs[cs].len)
                );
            }
        }

        const uint8_t* stb = src_base + s_tb->byte_offset;
        uint8_t* dtb = dst_base + d_tb->byte_offset;
        uint32_t rb_bytes = scar_ternary_row_bytes(rank);
        uint32_t rem_r = rank & 3u;
        uint8_t tb_tail_mask = scar_ternary_tail_mask(rank);
        for (int rs = 0; rs < n_row_segs; ++rs) {
            for (uint32_t r = 0u; r < row_segs[rs].len; ++r) {
                uint8_t* drow = dtb + (size_t)(row_segs[rs].dst_off + r) * rb_bytes;
                memcpy(
                    drow,
                    stb + (size_t)(row_segs[rs].src_off + r) * rb_bytes,
                    rb_bytes
                );
                if (rem_r != 0u) {
                    drow[rb_bytes - 1u] &= tb_tail_mask;
                }
            }
        }
    }
}

/* Collinear Skew-Zero Cayley Flow Seed for new cycles m >= M0:
 * Seeds top half [0 .. rb*D) harmonically and mirrors identically into bottom half [rb*D .. 2*rb*D).
 * Day 0: u_r == v_r -> u_r v_r^T - v_r u_r^T == 0 -> exact R(dt) == I (cos == 1.0000000 across C99/Metal/CUDA).
 * Step 1 of Phase 2: tau_base = 0.12f > 0 -> symplectic Lie midpoint adjoint gives g_{v_r} = -g_{u_r} != 0! */
static int scar_seed_collinear_cayley_flow_e8(
    uint8_t* dst_base,
    ScarTensorDescV9* d_e8,
    ScarTensorDescV9* d_ta,
    ScarTensorDescV9* d_tb,
    uint32_t half_rows,
    uint32_t cols,
    uint32_t rs,
    uint64_t seed
) {
    if (d_e8 == NULL || half_rows == 0u || cols == 0u || d_e8->rows < 2u * half_rows) return -1;
    uint8_t* codes = dst_base + d_e8->byte_offset;
    uint16_t* shells = (uint16_t*)(void*)(codes + scar_op_e8_shells_offset(d_e8->rows, cols));
    uint8_t* ta    = (rs > 0u && d_ta != NULL) ? (dst_base + d_ta->byte_offset) : NULL;
    uint8_t* tb    = (rs > 0u && d_tb != NULL) ? (dst_base + d_tb->byte_offset) : NULL;
    float gam_top  = 0.0f;
    if (scar_seed_e8_ternary_operator((int)half_rows, (int)cols, (int)rs, SCAR_INIT_TAU_FLOW_COLLINEAR, seed, codes, shells, ta, tb, &gam_top) != 0) {
        return -1;
    }

    size_t half_code_bytes = (size_t)scar_op_e8_bytes(half_rows, cols);
    size_t half_shell_bytes = (size_t)scar_op_e8_shells_bytes(half_rows, cols);
    memcpy(codes + half_code_bytes, codes, half_code_bytes);
    memcpy((uint8_t*)shells + half_shell_bytes, shells, half_shell_bytes);
    if (tb != NULL && rs > 0u) {
        /* Anti-symmetric 2-bit ternary seed (tb_bot = -tb_top) with Day-0 gamma_scar == 0.0f:
         * - Day 0: U === V bit-for-bit -> R(dt) == I (handoff_logit_cos == 1.0000000)
         * - Phase 2: skew gradient (+dU, -dV) constructively doubles dL/d(gamma_scar) & ATLS projection! */
        size_t r_q = (size_t)scar_ternary_row_bytes(rs);
        uint8_t* tb_bot = tb + (size_t)half_rows * r_q;
        for (uint32_t o = 0u; o < half_rows; ++o) {
            const uint8_t* src_r = tb + (size_t)o * r_q;
            uint8_t* dst_r = tb_bot + (size_t)o * r_q;
            for (size_t q = 0u; q < r_q; ++q) {
                uint8_t pk = src_r[q];
                uint8_t neg_pk = 0u;
                for (uint32_t k = 0u; k < 4u; ++k) {
                    uint32_t r_idx = (uint32_t)(q << 2) + k;
                    if (r_idx < rs) {
                        uint8_t c = (uint8_t)((pk >> (k * 2u)) & 3u);
                        uint8_t nc = (c == 1u) ? 2u : ((c == 2u) ? 1u : 0u);
                        neg_pk |= (uint8_t)(nc << (k * 2u));
                    }
                }
                dst_r[q] = neg_pk;
            }
        }
    }
    (void)gam_top;
    d_e8->tau_base   = SCAR_INIT_TAU_FLOW_COLLINEAR;
    d_e8->gamma_scar = 0.0f;
    return 0;
}

/* Deterministic Zero-Gaussian harmonic 2-bit ternary scar directions (gamma_scar = 0.0f on Day 0).
 * Used when promoting Lean -> Titan or upgrading legacy rank == 0 descriptors into scarred rank = rs
 * so Day-0 handoff_logit_cos == 1.0000000 is preserved identically while Step 1 wakes gamma_scar & TA/TB! */
static int scar_seed_ternary_scar_zero_gamma(
    uint8_t* dst_ta,
    uint8_t* dst_tb,
    uint32_t rows,
    uint32_t cols,
    uint32_t rs,
    uint64_t seed
) {
    if (rs == 0u || dst_ta == NULL || dst_tb == NULL || rows == 0u || cols == 0u) return 0;
    size_t na = (size_t)rs * (size_t)cols;
    size_t nb = (size_t)rows * (size_t)rs;
    float* ta_f = (float*)malloc(na * sizeof(float));
    float* tb_f = (float*)malloc(nb * sizeof(float));
    if (ta_f == NULL || tb_f == NULL) {
        free(ta_f);
        free(tb_f);
        return -1;
    }
    scar_build_harmonic_unit_frame_f32(ta_f, (int)rs, (int)cols, seed ^ 0xA511E9B3D12C4F67ULL);
    scar_build_harmonic_unit_frame_f32(tb_f, (int)rows, (int)rs, seed ^ 0x5B2D9C41F8E7A309ULL);
    scar_quantize_and_pack_ternary_2bit(ta_f, (int)rs, (int)cols, dst_ta);
    scar_quantize_and_pack_ternary_2bit(tb_f, (int)rows, (int)rs, dst_tb);
    free(ta_f);
    free(tb_f);
    return 0;
}

/* Zero-shock Day-0 (V == 0x00 vacuum) + immediate Step-1 wakeup (Q == K harmonic, <q_h, k_h> == 1.0f)
 * seeder for newly added interleaved CYCLE_MEM_QKV(m) operators (solves trilinear dead-saddle Law 2!). */
static int scar_seed_collinear_qk_vacuum_v_mem_qkv(
    uint8_t* d_base,
    ScarTensorDescV9* de,
    ScarTensorDescV9* da,
    ScarTensorDescV9* dbb,
    uint32_t out_qkv,
    uint32_t in_qkv,
    uint32_t dk,
    uint32_t db,
    uint32_t rs,
    uint64_t seed
) {
    if (d_base == NULL || de == NULL || dk == 0u || db == 0u || in_qkv == 0u || (in_qkv & 63u) != 0u ||
        out_qkv < 2u * dk + db || de->rows < out_qkv || de->cols < in_qkv ||
        de->byte_len < scar_op_e8_ms_slab_bytes(de->rows, in_qkv)) {
        return -1;
    }
    uint8_t* codes = d_base + de->byte_offset;
    memset(codes, 0, (size_t)de->byte_len);
    uint16_t* shells = (uint16_t*)(void*)(codes + scar_op_e8_shells_offset(de->rows, in_qkv));

    size_t row_bytes  = (size_t)(in_qkv >> 3);
    size_t sh_row_u16 = (size_t)(in_qkv >> 6);
    float dummy_g = 0.0f;
    /* 1. Seed harmonic E8-MultiShell for Q rows [0..dk-1] and clone identically into K rows [dk..2*dk-1] */
    if (scar_seed_e8_ternary_operator(
            (int)dk, (int)in_qkv, 0, SCAR_INIT_TAU_BUS_QKV, seed,
            codes, shells, NULL, NULL, &dummy_g) != 0) {
        return -1;
    }
    memcpy(codes + (size_t)dk * row_bytes, codes, (size_t)dk * row_bytes);
    memcpy(shells + (size_t)dk * sh_row_u16, shells, (size_t)dk * sh_row_u16 * sizeof(uint16_t));

    /* 2. Leave V rows [2*dk..2*dk+db-1] as exact 0x00 Vacuum (Day-0 y_l == 0.0f!) */

    /* 3. Seed harmonic E8-MultiShell for beta rows [2*dk+db..out_qkv-1] */
    uint32_t beta_rows = out_qkv - (2u * dk + db);
    if (beta_rows > 0u) {
        if (scar_seed_e8_ternary_operator(
                (int)beta_rows, (int)in_qkv, 0, SCAR_INIT_TAU_BUS_QKV, seed + 17ULL,
                codes + (size_t)(2u * dk + db) * row_bytes,
                shells + (size_t)(2u * dk + db) * sh_row_u16,
                NULL, NULL, &dummy_g) != 0) {
            return -1;
        }
    }

    /* 4. Seed harmonic 2-bit TA/TB with gamma_scar = 0.0f (Day-0 zero contribution, live Step-1 wakeup!) */
    if (rs > 0u && da != NULL && dbb != NULL) {
        if (scar_seed_ternary_scar_zero_gamma(
                d_base + da->byte_offset, d_base + dbb->byte_offset,
                out_qkv, in_qkv, rs, seed + 31ULL) != 0) {
            return -1;
        }
    }
    de->tau_base   = SCAR_INIT_TAU_BUS_QKV;
    de->gamma_scar = 0.0f;
    return 0;
}

/* Seeds collinear Q_new == K_new harmonic E8 codes ONLY on newly appended heads [dk0..dk1) of an
 * already-expanded inner CYCLE_MEM_QKV(m) operator while keeping V_new [2*dk1+db0..2*dk1+db1) at 0x00 Vacuum. */
static int scar_seed_expanded_mh_inner_new_heads(
    uint8_t* codes,
    uint16_t* shells,
    uint32_t dk0,
    uint32_t dk1,
    uint32_t in_qkv1,
    uint64_t seed
) {
    if (codes == NULL || shells == NULL || dk1 <= dk0 || in_qkv1 == 0u || (in_qkv1 & 63u) != 0u) return 0;
    uint32_t dk_add = dk1 - dk0;
    size_t row_bytes  = (size_t)(in_qkv1 >> 3);
    size_t sh_row_u16 = (size_t)(in_qkv1 >> 6);
    float dummy_g = 0.0f;
    if (scar_seed_e8_ternary_operator(
            (int)dk_add, (int)in_qkv1, 0, SCAR_INIT_TAU_BUS_QKV, seed,
            codes + (size_t)dk0 * row_bytes,
            shells + (size_t)dk0 * sh_row_u16,
            NULL, NULL, &dummy_g) != 0) {
        return -1;
    }
    memcpy(codes + (size_t)(dk1 + dk0) * row_bytes,
           codes + (size_t)dk0 * row_bytes,
           (size_t)dk_add * row_bytes);
    memcpy(shells + (size_t)(dk1 + dk0) * sh_row_u16,
           shells + (size_t)dk0 * sh_row_u16,
           (size_t)dk_add * sh_row_u16 * sizeof(uint16_t));
    return 0;
}

/* Periodic-64 Block-Cayley Identity Seed for newly promoted MIX_W_E8 / MIX_F_E8:
 * Seeds 1 harmonic row per 64-row output block and replicates across [b*64 .. b*64+63],
 * plus deterministic harmonic 2-bit ternary TA/TB (when rs > 0) with Day-0 gamma_scar == 0.0f!
 * Day 0: mix_vel is constant on every 64-block -> v64 == u64 -> R_64(dt) == I_64 & H_64^2 == I_64!
 * Step 1 of Phase 2: ||mix_vel|| > 0 (tau_base = 0.40f) & non-zero TA/TB wake up all 64 rows + gamma_scar! */
static int scar_seed_periodic64_mixer_e8(
    uint8_t* dst_base,
    ScarTensorDescV9* d_mix,
    ScarTensorDescV9* d_ta,
    ScarTensorDescV9* d_tb,
    uint32_t rows,
    uint32_t cols,
    uint32_t rs,
    uint64_t seed
) {
    if (d_mix == NULL || rows < 64u || cols < 64u || (rows & 63u) != 0u || (cols & 63u) != 0u ||
        d_mix->rows < rows || d_mix->cols < cols || d_mix->byte_len < scar_op_e8_ms_slab_bytes(d_mix->rows, cols)) {
        return -1;
    }
    uint32_t n_blk64 = rows >> 6;
    size_t row_bytes  = (size_t)scar_op_e8_bytes(1u, cols);
    size_t sh_row_u16 = (size_t)(cols >> 6);
    uint8_t* blk_codes = (uint8_t*)malloc((size_t)scar_op_e8_bytes(n_blk64, cols));
    uint16_t* blk_shells = (uint16_t*)malloc((size_t)scar_op_e8_shells_bytes(n_blk64, cols));
    if (blk_codes == NULL || blk_shells == NULL) {
        free(blk_codes);
        free(blk_shells);
        return -1;
    }
    float dummy_g = 0.0f;
    if (scar_seed_e8_ternary_operator((int)n_blk64, (int)cols, 0, SCAR_INIT_TAU_MIX, seed, blk_codes, blk_shells, NULL, NULL, &dummy_g) != 0) {
        free(blk_codes);
        free(blk_shells);
        return -1;
    }
    uint8_t* dst_codes = dst_base + d_mix->byte_offset;
    uint16_t* dst_shells = (uint16_t*)(void*)(dst_codes + scar_op_e8_shells_offset(d_mix->rows, cols));
    for (uint32_t b = 0u; b < n_blk64; ++b) {
        const uint8_t* src_row = blk_codes + (size_t)b * row_bytes;
        const uint16_t* src_sh = blk_shells + (size_t)b * sh_row_u16;
        for (uint32_t r = 0u; r < 64u; ++r) {
            memcpy(dst_codes + ((size_t)b * 64ULL + r) * row_bytes, src_row, row_bytes);
            memcpy(dst_shells + ((size_t)b * 64ULL + r) * sh_row_u16, src_sh, sh_row_u16 * sizeof(uint16_t));
        }
    }
    free(blk_codes);
    free(blk_shells);
    if (rs > 0u && d_ta != NULL && d_tb != NULL) {
        if (scar_seed_ternary_scar_zero_gamma(dst_base + d_ta->byte_offset, dst_base + d_tb->byte_offset, rows, cols, rs, seed) != 0) {
            return -1;
        }
        d_mix->rank = rs;
    } else {
        d_mix->rank = 0u;
    }
    d_mix->tau_base   = SCAR_INIT_TAU_MIX;
    d_mix->gamma_scar = 0.0f;
    return 0;
}

/* Collinear Skew-Zero MoS Specialist Seed for new experts e in [e_start .. E1-1]:
 * Orthogonalizes new poles against existing [0 .. e_start-1] poles, packs harmonic 2-bit u_2bit & a_2bit,
 * and sets b_2bit == u_2bit with tiny positive gamma (1e-4f on existing cycles, 0.02f on new cycles).
 * Day 0: never displaces trained top-k0 experts, and if selected in top-k1 > top-k0 gives b == u -> U z1 - V z2 == 0!
 * Step 1 of Phase 2: opposite tangent gradients g_u = -g_b != 0 immediately break collinearity! */
static int scar_seed_collinear_mos_experts(
    float* poles_f32,           /* [E1, d_cond] */
    float* kg_f32,              /* [2, E1] */
    uint8_t* u_2bit,            /* [E1 * rm, d_tgt / 4] */
    uint8_t* a_2bit,            /* [E1 * rm, d_ab / 4] */
    uint8_t* b_2bit,            /* [E1 * rm, d_tgt / 4] */
    uint32_t e_start,
    uint32_t E1,
    uint32_t rm,
    uint32_t d_cond,
    uint32_t d_ab,
    uint32_t d_tgt,
    float init_kappa,
    float init_gamma,
    uint64_t seed
) {
    if (e_start >= E1 || rm == 0u) return 0;
    uint32_t n_new = E1 - e_start;
    uint32_t n_rows = n_new * rm;

    float* p_tmp = (float*)malloc((size_t)E1 * (size_t)d_cond * sizeof(float));
    float* u_dir = (float*)malloc((size_t)n_rows * (size_t)d_tgt * sizeof(float));
    float* a_dir = (float*)malloc((size_t)n_rows * (size_t)d_ab  * sizeof(float));
    if (p_tmp == NULL || u_dir == NULL || a_dir == NULL) {
        free(p_tmp);
        free(u_dir);
        free(a_dir);
        return -1;
    }

    scar_build_harmonic_unit_frame_f32(p_tmp, (int)E1, (int)d_cond, seed);
    for (uint32_t e = e_start; e < E1; ++e) {
        float* pe = poles_f32 + (size_t)e * d_cond;
        memcpy(pe, p_tmp + (size_t)e * d_cond, (size_t)d_cond * sizeof(float));
        if (e < d_cond) {
            for (int pass = 0; pass < 2; ++pass) {
                for (uint32_t prev = 0u; prev < e; ++prev) {
                    const float* pp = poles_f32 + (size_t)prev * d_cond;
                    float dp = scar_simd_dot_f32(pe, pp, (int)d_cond);
                    for (uint32_t d = 0u; d < d_cond; ++d) pe[d] -= dp * pp[d];
                }
            }
        }
        scar_unit_row_2e_f32(pe, pe, (int)d_cond, SCAR_UNIT_NORM_EPS_F32);
    }

    for (uint32_t e = e_start; e < E1; ++e) {
        kg_f32[e]      = init_kappa;
        kg_f32[E1 + e] = init_gamma;
    }

    scar_build_harmonic_unit_frame_f32(u_dir, (int)n_rows, (int)d_tgt, seed ^ 0x9E3779B97F4A7C15ULL);
    scar_build_harmonic_unit_frame_f32(a_dir, (int)n_rows, (int)d_ab,  seed ^ 0xBF58476D1CE4E5B9ULL);
    size_t u_off = (size_t)(e_start * rm) * (size_t)scar_ternary_row_bytes(d_tgt);
    size_t a_off = (size_t)(e_start * rm) * (size_t)scar_ternary_row_bytes(d_ab);
    size_t u_len = (size_t)n_rows * (size_t)scar_ternary_row_bytes(d_tgt);
    scar_quantize_and_pack_ternary_2bit(u_dir, (int)n_rows, (int)d_tgt, u_2bit + u_off);
    scar_quantize_and_pack_ternary_2bit(a_dir, (int)n_rows, (int)d_ab,  a_2bit + a_off);
    memcpy(b_2bit + u_off, u_2bit + u_off, u_len);

    free(p_tmp);
    free(u_dir);
    free(a_dir);
    return 0;
}

int scar_sfield_v9_verify_layout_bytes_ex(const uint8_t* base, size_t byte_len, int verify_crc) {
    if (base == NULL || byte_len < 128u) {
        return -5;
    }
    ScarFieldHeaderV9 shdr;
    memcpy(&shdr, base, sizeof(shdr));
    if (memcmp(shdr.magic, SCAR_SFIELD_MAGIC_V10, 8u) != 0 || shdr.version != SCAR_SFIELD_VERSION_V10) {
        return -6;
    }
    if (verify_crc) {
        if (scar_crc32_compute(&shdr, offsetof(ScarFieldHeaderV9, hdr_crc32), 0u) != shdr.hdr_crc32 ||
            scar_crc32_compute(base + 64u, byte_len - 64u, 0u) != shdr.payload_crc32) {
            return -7;
        }
    }
    if (shdr.scar_rank == 0u ||
        (shdr.flags & ~SCAR_SFIELD_FLAG_KNOWN_MASK) != 0u ||
        ((shdr.flags & SCAR_SFIELD_FLAG_MOS_DUAL_CONE) != 0u &&
         ((shdr.flags & SCAR_SFIELD_FLAG_HAS_MOS) == 0u || shdr.num_mos_experts == 0u)) ||
        shdr.desc_offset < 64ULL || (shdr.desc_offset & 7ULL) != 0ULL || shdr.desc_offset > (uint64_t)byte_len ||
        (uint64_t)shdr.num_descriptors > ((uint64_t)byte_len - shdr.desc_offset) / sizeof(ScarTensorDescV9)) {
        return -8;
    }
    uint32_t snd = shdr.num_descriptors;
    _Static_assert(sizeof(ScarSpan64) == 16u, "ScarSpan64 must be 16 bytes");
#if (SIZE_MAX / 16u) - 2u < UINT32_MAX
    if ((size_t)snd > (SIZE_MAX / sizeof(ScarSpan64)) - 2u) {
        return -9;
    }
#endif
    ScarSpan64* spans = (ScarSpan64*)malloc(((size_t)snd + 2u) * sizeof(ScarSpan64));
    if (spans == NULL) {
        return -9;
    }
    uint64_t lid_seen[1024];
    memset(lid_seen, 0, sizeof(lid_seen));
    spans[0].lo = 0ULL;
    spans[0].hi = 64ULL;
    spans[1].lo = shdr.desc_offset;
    spans[1].hi = shdr.desc_offset + (uint64_t)snd * sizeof(ScarTensorDescV9);

    for (uint32_t i = 0u; i < snd; ++i) {
        ScarTensorDescV9 td;
        memcpy(&td, base + (size_t)shdr.desc_offset + (size_t)i * sizeof(ScarTensorDescV9), sizeof(td));
        if (td.layer_id == 0u) {
            free(spans);
            return -9;
        }
        uint64_t bit = 1ULL << (td.layer_id & 63u);
        if ((lid_seen[td.layer_id >> 6] & bit) != 0ULL) {
            free(spans);
            return -9;
        }
        lid_seen[td.layer_id >> 6] |= bit;
        if (td.byte_offset < 64ULL ||
            (td.byte_offset & 63ULL) != 0ULL ||
            td.byte_len == 0ULL ||
            !scar_range_in_bounds_u64(td.byte_offset, td.byte_len, (uint64_t)byte_len)) {
            free(spans);
            return -9;
        }
        spans[2u + i].lo = td.byte_offset;
        spans[2u + i].hi = td.byte_offset + td.byte_len;
    }
    int disj_ok = scar_spans64_verify_disjoint(spans, (size_t)snd + 2u);
    free(spans);
    if (!disj_ok) {
        return -9;
    }
    if (verify_crc) {
        for (uint32_t i = 0u; i < snd; ++i) {
            ScarTensorDescV9 td;
            memcpy(&td, base + (size_t)shdr.desc_offset + (size_t)i * sizeof(ScarTensorDescV9), sizeof(td));
            if (scar_crc32_compute(base + (size_t)td.byte_offset, (size_t)td.byte_len, 0u) != td.tensor_crc32) {
                return -9;
            }
        }
    }
    /* ADV-03: Enforce primary E8 rank >= 1, canonical 2-bit ternary codes/zero tail bits, and valid OUT_BUS_ANCHORS.rank. */
    int has_hs_desc = 0;
    uint32_t hs_desc_rank = 0u;
    int has_ob_desc = 0;
    uint32_t ob_desc_rank = 0u;
    for (uint32_t i = 0u; i < snd; ++i) {
        ScarTensorDescV9 td;
        memcpy(&td, base + (size_t)shdr.desc_offset + (size_t)i * sizeof(ScarTensorDescV9), sizeof(td));
        if (td.layer_id == SCAR_LID_HEAD_SCALARS) {
            has_hs_desc = 1;
            hs_desc_rank = td.rank;
        } else if (td.layer_id == SCAR_LID_OUT_BUS_ANCHORS) {
            has_ob_desc = 1;
            ob_desc_rank = td.rank;
        }
        if (td.kind == SCAR_TKIND_E8_CODES) {
            if (td.rows == 0u || td.cols == 0u || (td.cols & 63u) != 0u) {
                return -9;
            }
            uint64_t req_slab  = scar_op_e8_ms_slab_bytes(td.rows, td.cols);
            uint64_t req_codes = scar_op_e8_bytes(td.rows, td.cols);
            if (td.byte_len < req_slab ||
                scar_e8_ms_validate_codes_le240(base + (size_t)td.byte_offset, req_codes) != 0) {
                return -9;
            }
            if (scar_sfield_v9_is_primary_e8_lid(td.layer_id) && td.rank == 0u) {
                return -9;
            }
        } else if (td.kind == SCAR_TKIND_TERN_PACKED || td.kind == SCAR_TKIND_MOS_2BIT) {
            uint64_t req_2b = (uint64_t)td.rows * (uint64_t)scar_ternary_row_bytes(td.cols);
            if (td.rows == 0u || td.cols == 0u || td.byte_len < req_2b ||
                scar_ternary_matrix_validate_2bit(base + (size_t)td.byte_offset, td.rows, td.cols) != 0) {
                return -9;
            }
        }
    }
    if (has_ob_desc) {
        if (scar_unpack_sfield_scache_caps(
                shdr.flags, has_hs_desc, hs_desc_rank, 1, ob_desc_rank, NULL, NULL, NULL) != 0) {
            return -9;
        }
    }
    if (scar_sfield_v9_reconcile_3d_presence(base + (size_t)shdr.desc_offset, snd, shdr.flags, NULL) != 0) {
        return -9;
    }
    if (scar_sfield_v9_reconcile_mh_presence(
            base + (size_t)shdr.desc_offset, snd, shdr.num_cycles, shdr.flags,
            shdr.d_bus, shdr.d_key, shdr.num_subspaces, NULL, NULL) != 0) {
        return -9;
    }
    return 0;
}

int scar_sfield_v9_verify_layout_bytes(const uint8_t* base, size_t byte_len, int verify_crc) {
    return (scar_sfield_v9_verify_layout_bytes_ex(base, byte_len, verify_crc) == 0) ? 0 : -1;
}

static int scar_expand_or_promote_v9_internal(
    const char* in_path,
    const char* out_path,
    uint32_t target_d_form,
    uint32_t target_d_world,
    uint32_t target_d_bus,
    uint32_t target_d_key,
    uint32_t target_cycles,
    uint32_t target_mos_experts,
    uint32_t target_mos_topk,
    int promote_to_titan,
    int enable_3d_override,
    uint32_t target_num_mem_stages
) {
    if (in_path == NULL || out_path == NULL || scar_paths_may_alias(in_path, out_path)) return -1;

    ScarMmapView mv;
    if (scar_mmap_open(in_path, 0, &mv) != 0) {
        return -1;
    }
    if (mv.byte_len < 128u) {
        scar_mmap_close(&mv);
        return -1;
    }
    const uint8_t* s_base = (const uint8_t*)mv.base_ptr;
    ScarFieldHeaderV9 shdr;
    memcpy(&shdr, s_base, sizeof(shdr));

    if (((uintptr_t)s_base & 7u) != 0u ||
        scar_sfield_v9_verify_layout_bytes(s_base, mv.byte_len, 1) != 0) {
        scar_mmap_close(&mv);
        return -1;
    }

    const ScarTensorDescV9* s_descs = (const ScarTensorDescV9*)(const void*)(s_base + shdr.desc_offset);
    uint32_t snd = shdr.num_descriptors;

    const int src_is_lean = (shdr.flags & SCAR_SFIELD_FLAG_LEAN_CORE) ? 1 : 0;
    const int out_is_lean = promote_to_titan ? 0 : src_is_lean;
    uint32_t df0 = shdr.d_form, dw0 = shdr.d_world, db0 = shdr.d_bus, dk0 = shdr.d_key, M0 = shdr.num_cycles;
    uint32_t V   = shdr.vocab_size;
    uint32_t G0  = shdr.num_subspaces;
    uint32_t rs  = shdr.scar_rank;
    uint32_t E0  = shdr.num_mos_experts;
    uint32_t E1  = (target_mos_experts >= E0 && target_mos_experts > 0u) ? target_mos_experts : E0;
    uint32_t src_is_mh = 0u, src_lmem = 1u;
    if (scar_sfield_v9_reconcile_mh_presence(
            s_descs, snd, M0, shdr.flags, db0, dk0, G0, &src_is_mh, &src_lmem) != 0) {
        scar_mmap_close(&mv);
        return -1;
    }
    if (df0 == 0u || dw0 == 0u || db0 == 0u || dk0 == 0u || M0 == 0u || V == 0u || G0 == 0u || rs == 0u ||
        (df0 & 63u) != 0u || (dw0 & 63u) != 0u || (db0 & 63u) != 0u || (dk0 & 63u) != 0u ||
        (db0 % G0) != 0u ||
        (target_d_form & 63u) != 0u || (target_d_world & 63u) != 0u ||
        (target_d_bus & 63u) != 0u || (target_d_key & 63u) != 0u ||
        target_d_form > SCAR_MAX_DIM_ALIGN64 || target_d_world > SCAR_MAX_DIM_ALIGN64 ||
        target_d_bus > SCAR_MAX_DIM_ALIGN64 || target_d_key > SCAR_MAX_DIM_ALIGN64 ||
        M0 > SCAR_MAX_MACRO_CYCLES || target_cycles > SCAR_MAX_MACRO_CYCLES || E1 > SCAR_MAX_MOS_EXPERTS) {
        scar_mmap_close(&mv);
        return -1;
    }

    ScarEngineConfig cfg_work;
    if (out_is_lean) {
        scar_lean_default_config(&cfg_work, target_d_world >= dw0 ? target_d_world : dw0);
    } else {
        scar_default_config(&cfg_work, target_d_world >= dw0 ? target_d_world : dw0);
    }
    cfg_work.vocab_size = V;
    cfg_work.d_form  = scar_model_align64_dim(target_d_form  >= df0 ? target_d_form  : df0);
    cfg_work.d_world = scar_model_align64_dim(target_d_world >= dw0 ? target_d_world : dw0);
    cfg_work.d_bus   = scar_model_align64_dim(target_d_bus   >= db0 ? target_d_bus   : db0);
    if (src_is_mh != 0u) {
        uint32_t eff_dk = (target_d_key > 0u) ? target_d_key : cfg_work.d_bus;
        if (eff_dk != cfg_work.d_bus) {
            scar_mmap_close(&mv);
            return -1;
        }
        cfg_work.d_key = cfg_work.d_bus;
    } else {
        cfg_work.d_key = scar_model_align64_dim(target_d_key >= dk0 ? target_d_key : dk0);
    }
    cfg_work.num_cycles = (target_cycles >= M0) ? target_cycles : M0;
    const uint32_t G = (src_is_mh != 0u) ? (cfg_work.d_bus >> 6) : G0;
    cfg_work.num_subspaces = G;
    cfg_work.enable_scache_mh = src_is_mh;
    uint32_t dst_lmem = src_lmem;
    if (target_num_mem_stages > 0u) {
        if (src_is_mh == 0u || target_num_mem_stages < src_lmem || target_num_mem_stages > cfg_work.num_cycles) {
            scar_mmap_close(&mv);
            return -1;
        }
        dst_lmem = target_num_mem_stages;
    }
    cfg_work.num_mem_stages = dst_lmem;
    cfg_work.scar_rank = rs;
    cfg_work.num_mos_experts = E1;
    if (cfg_work.d_form == 0u || cfg_work.d_form > SCAR_MAX_DIM_ALIGN64 ||
        cfg_work.d_world == 0u || cfg_work.d_world > SCAR_MAX_DIM_ALIGN64 ||
        cfg_work.d_bus == 0u || cfg_work.d_bus > SCAR_MAX_DIM_ALIGN64 || (cfg_work.d_bus % G) != 0u ||
        cfg_work.d_key == 0u || cfg_work.d_key > SCAR_MAX_DIM_ALIGN64 ||
        (src_is_mh != 0u && !scar_core_mh_geometry_valid(cfg_work.d_bus, cfg_work.d_key, G)) ||
        cfg_work.num_cycles > SCAR_MAX_MACRO_CYCLES || V > 65535u || G > 65535u || rs > 65535u) {
        scar_mmap_close(&mv);
        return -1;
    }

    const ScarTensorDescV9* s_ff0 = scar_sfield_v9_find_desc(s_descs, snd, (uint16_t)SCAR_LID_FLOW_F_E8(0));
    if (s_ff0 == NULL || df0 == 0u || s_ff0->rows < 2u * df0 || (s_ff0->rows % (2u * df0)) != 0u) {
        scar_mmap_close(&mv);
        return -1;
    }
    uint32_t rb = s_ff0->rows / (2u * df0);
    if (rb == 0u) {
        scar_mmap_close(&mv);
        return -1;
    }
    cfg_work.base_rank = rb;

    const int flag_has_mos   = ((shdr.flags & SCAR_SFIELD_FLAG_HAS_MOS) != 0u) ? 1 : 0;
    const int flag_dual_cone = ((shdr.flags & SCAR_SFIELD_FLAG_MOS_DUAL_CONE) != 0u) ? 1 : 0;
    const int any_src_mos    = scar_sfield_v9_has_any_mos_desc(s_descs, snd, M0);
    if (flag_dual_cone && (!flag_has_mos || !any_src_mos || E0 == 0u)) {
        scar_mmap_close(&mv);
        return -1;
    }

    uint32_t rm = 0u;
    float saved_topk = src_is_lean ? 1.0f : 2.0f;
    if (flag_has_mos || any_src_mos || E0 > 0u) {
        const ScarTensorDescV9* s_mu0 = scar_sfield_v9_find_desc(s_descs, snd, (uint16_t)SCAR_LID_FLOW_F_MOS_U(0));
        if (!flag_has_mos || E0 == 0u || s_mu0 == NULL || s_mu0->rows < E0 || (s_mu0->rows % E0) != 0u) {
            scar_mmap_close(&mv);
            return -1;
        }
        rm = s_mu0->rows / E0;
        if (rm == 0u || rm > 65535u) {
            scar_mmap_close(&mv);
            return -1;
        }
        const ScarTensorDescV9* s_mkg0 = scar_sfield_v9_find_desc(s_descs, snd, (uint16_t)SCAR_LID_FLOW_F_MOS_KG(0));
        if (s_mkg0 != NULL) {
            saved_topk = (float)scar_sfield_v9_parse_mos_top_k(s_mkg0->gamma_scar, (uint32_t)(saved_topk + 0.5f));
        }
    } else if (E1 > 0u) {
        rm = 4u;
    }
    if (target_mos_topk > 0u && E1 > 0u) {
        uint32_t tk_clamped = target_mos_topk;
        if (tk_clamped > SCAR_MOS_MAX_TOPK) tk_clamped = SCAR_MOS_MAX_TOPK;
        if (tk_clamped > E1) tk_clamped = E1;
        saved_topk = (float)tk_clamped;
    }
    cfg_work.mos_rank = rm;
    cfg_work.mos_top_k = (uint32_t)(saved_topk + 0.5f);
    if (cfg_work.mos_top_k > SCAR_MOS_MAX_TOPK) cfg_work.mos_top_k = SCAR_MOS_MAX_TOPK;
    if (E1 > 0u && cfg_work.mos_top_k > E1) cfg_work.mos_top_k = E1;

    uint32_t df1 = cfg_work.d_form;
    uint32_t dw1 = cfg_work.d_world;
    uint32_t db1 = cfg_work.d_bus;
    uint32_t dk1 = cfg_work.d_key;
    uint32_t M1  = cfg_work.num_cycles;

    uint32_t d1_max_fw = (df1 > dw1) ? df1 : dw1;
    if ((uint64_t)rb > (uint64_t)INT32_MAX / (2ULL * (uint64_t)d1_max_fw) ||
        (E1 > 0u && rm > 0u && (uint64_t)E1 > (uint64_t)INT32_MAX / (uint64_t)rm)) {
        scar_mmap_close(&mv);
        return -1;
    }

    uint32_t in_ff1   = scar_model_flow_cond_cols(dw1, db1);
    uint32_t in_fw1   = scar_model_flow_cond_cols(df1, db1);

    #define SRC_DESC(lid) scar_sfield_v9_find_desc(s_descs, snd, (uint16_t)(lid))

    const int has_vp  = (SRC_DESC(SCAR_LID_VALUE_POLE) != NULL);
    const int has_gu  = (SRC_DESC(SCAR_LID_GOLDEN_U_LANG) != NULL);
    const int has_bs  = (SRC_DESC(SCAR_LID_BEHRENS_SCHARF) != NULL);
    const int has_p3d = (SRC_DESC(SCAR_LID_POINT3D_POLES) != NULL);
    const int has_tri = (SRC_DESC(SCAR_LID_TRI_COMPASS_E8) != NULL);
    const int has_p3v = (SRC_DESC(SCAR_LID_POINT3D_VEL_E8) != NULL);
    const int has_mix = (SRC_DESC(SCAR_LID_MIX_W_E8(0)) != NULL && SRC_DESC(SCAR_LID_MIX_F_E8(0)) != NULL);
    int any_mix = 0;
    for (uint32_t m_chk = 0u; m_chk < M0; ++m_chk) {
        if (SRC_DESC(SCAR_LID_MIX_W_E8(m_chk)) != NULL || SRC_DESC(SCAR_LID_MIX_W_TA(m_chk)) != NULL || SRC_DESC(SCAR_LID_MIX_W_TB(m_chk)) != NULL ||
            SRC_DESC(SCAR_LID_MIX_F_E8(m_chk)) != NULL || SRC_DESC(SCAR_LID_MIX_F_TA(m_chk)) != NULL || SRC_DESC(SCAR_LID_MIX_F_TB(m_chk)) != NULL) {
            any_mix = 1;
            break;
        }
    }

    const int want_vp  = promote_to_titan ? 1 : has_vp;
    const int want_gu  = 1; /* Mandatory GoldenSlice in 100% of models! */
    const int want_bs  = promote_to_titan ? 1 : has_bs;
    const int want_p3d = (enable_3d_override == 0) ? 0 : ((enable_3d_override > 0) ? 1 : (promote_to_titan ? 1 : has_p3d));
    const int want_tri = promote_to_titan ? 1 : has_tri;
    const int want_p3v = (enable_3d_override == 0) ? 0 : ((enable_3d_override > 0) ? 1 : (promote_to_titan ? 1 : has_p3v));
    const int want_mix = promote_to_titan ? 1 : (has_mix && !out_is_lean);

    {
        uint32_t in_qkv0 = df0 + dw0;
        uint32_t out_qkv0_min = 2u * dk0 + db0 + G0;
        uint32_t out_qkv0_max = scar_model_qkv_rows(dk0, db0, G0);
        uint32_t in_ff0 = scar_model_flow_cond_cols(dw0, db0);
        uint32_t in_fw0 = scar_model_flow_cond_cols(df0, db0);
        const ScarTensorDescV9* sqkv = NULL;
        int bad_src =
            (scar_sfield_v9_validate_f32_desc(s_base, mv.byte_len, s_descs, snd, SCAR_LID_BYTE_FORM_POLES,   SCAR_TKIND_POLE_F32, V,  df0, (uint64_t)V * df0 * 4ULL, 1, NULL, NULL) != 0) ||
            (scar_sfield_v9_validate_f32_desc(s_base, mv.byte_len, s_descs, snd, SCAR_LID_BYTE_WORLD_POLES,  SCAR_TKIND_POLE_F32, V,  dw0, (uint64_t)V * dw0 * 4ULL, 1, NULL, NULL) != 0) ||
            (scar_sfield_v9_validate_f32_desc(s_base, mv.byte_len, s_descs, snd, SCAR_LID_REFLEX_POLES,      SCAR_TKIND_POLE_F32, V,  df0, (uint64_t)V * df0 * 4ULL, 1, NULL, NULL) != 0) ||
            (scar_sfield_v9_validate_f32_desc(s_base, mv.byte_len, s_descs, snd, SCAR_LID_OUT_FORM_ANCHORS,  SCAR_TKIND_POLE_F32, V,  df0, (uint64_t)V * df0 * 4ULL, 1, NULL, NULL) != 0) ||
            (scar_sfield_v9_validate_f32_desc(s_base, mv.byte_len, s_descs, snd, SCAR_LID_OUT_WORLD_ANCHORS, SCAR_TKIND_POLE_F32, V,  dw0, (uint64_t)V * dw0 * 4ULL, 1, NULL, NULL) != 0) ||
            (scar_sfield_v9_validate_f32_desc(s_base, mv.byte_len, s_descs, snd, SCAR_LID_OUT_BUS_ANCHORS,   SCAR_TKIND_POLE_F32, V,  db0, (uint64_t)V * db0 * 4ULL, 1, NULL, NULL) != 0) ||
            (scar_sfield_v9_validate_f32_desc(s_base, mv.byte_len, s_descs, snd, SCAR_LID_HEAD_SCALARS,      SCAR_TKIND_BUF_F32,  SCAR_HS_COUNT, 1u, (uint64_t)SCAR_HS_COUNT * 4ULL, 1, NULL, NULL) != 0) ||
            (scar_sfield_v9_validate_e8_scar_op(s_base, mv.byte_len, s_descs, snd, SCAR_LID_BUS_QKV_E8, SCAR_LID_BUS_QKV_TERN_A, SCAR_LID_BUS_QKV_TERN_B,
                                                out_qkv0_min, out_qkv0_max, in_qkv0, in_qkv0, rs, 1, 0, &sqkv, NULL, NULL) != 0) ||
            (sqkv->rank != rs);
        if (!bad_src) {
            /* Reject any NaN / +-Inf in all SCAR_TKIND_POLE_F32 & SCAR_TKIND_BUF_F32 source descriptors */
            for (uint32_t di = 0u; di < shdr.num_descriptors; ++di) {
                if (s_descs[di].kind == SCAR_TKIND_POLE_F32 || s_descs[di].kind == SCAR_TKIND_BUF_F32) {
                    if ((s_descs[di].byte_offset & 3ULL) != 0ULL || (s_descs[di].byte_len & 3ULL) != 0ULL) {
                        bad_src = 1;
                        break;
                    }
                    const float* fvals = (const float*)(const void*)(s_base + s_descs[di].byte_offset);
                    size_t nf = (size_t)(s_descs[di].byte_len >> 2);
                    for (size_t k = 0u; k < nf; ++k) {
                        if (!scar_isfinite_f32(fvals[k])) {
                            bad_src = 1;
                            break;
                        }
                    }
                    if (bad_src) break;
                }
            }
        }
        if (!bad_src && scar_sfield_v9_reconcile_3d_presence(s_descs, snd, shdr.flags, NULL) != 0) {
            bad_src = 1;
        }
        if (!bad_src && ((src_is_lean && any_mix) || (!src_is_lean && (!has_vp || !has_bs || !has_tri || !has_mix)))) {
            bad_src = 1;
        }
        if (!bad_src) {
            bad_src =
                (scar_sfield_v9_validate_f32_desc(s_base, mv.byte_len, s_descs, snd, SCAR_LID_VALUE_POLE,     SCAR_TKIND_POLE_F32, 1u,  dw0,      (uint64_t)dw0 * 4ULL,          0, NULL, NULL) != 0) ||
                (scar_sfield_v9_validate_f32_desc(s_base, mv.byte_len, s_descs, snd, SCAR_LID_GOLDEN_U_LANG,  SCAR_TKIND_BUF_F32,  SCAR_GOLDEN_SLICE_ROWS,  dw0,      (uint64_t)SCAR_GOLDEN_SLICE_ROWS * dw0 * 4ULL,             0, NULL, NULL) != 0) ||
                (scar_sfield_v9_validate_f32_desc(s_base, mv.byte_len, s_descs, snd, SCAR_LID_BEHRENS_SCHARF, SCAR_TKIND_BUF_F32,  SCAR_BEHRENS_TOTAL_ROWS, dk0,      (uint64_t)SCAR_BEHRENS_TOTAL_ROWS * dk0 * 4ULL,            0, NULL, NULL) != 0) ||
                (scar_sfield_v9_validate_f32_desc(s_base, mv.byte_len, s_descs, snd, SCAR_LID_POINT3D_POLES,  SCAR_TKIND_POLE_F32, SCAR_P3D_NUM_ANCHORS,    dw0 + 3u, ((uint64_t)SCAR_P3D_NUM_ANCHORS * (dw0 + 3u)) * 4ULL,      0, NULL, NULL) != 0);
        }
        if (!bad_src) {
            const ScarTensorDescV9* stri = NULL;
            bad_src = (scar_sfield_v9_validate_e8_scar_op(
                s_base, mv.byte_len, s_descs, snd,
                SCAR_LID_TRI_COMPASS_E8, SCAR_LID_TRI_COMPASS_TERN_A, SCAR_LID_TRI_COMPASS_TERN_B,
                db0, db0, 3u * dw0, 3u * dw0, rs, 0, 0, &stri, NULL, NULL) != 0) ||
                (stri != NULL && stri->rank != rs); /* V5-01: unconditional rank match */
        }
        if (!bad_src) {
            const ScarTensorDescV9* sp3v = NULL;
            /* Accept both legacy unscarred (rank == 0, TA/TB absent) and scarred (rank == rs > 0, TA/TB valid) */
            bad_src = (scar_sfield_v9_validate_e8_scar_op(
                s_base, mv.byte_len, s_descs, snd,
                SCAR_LID_POINT3D_VEL_E8, SCAR_LID_POINT3D_VEL_TA, SCAR_LID_POINT3D_VEL_TB,
                64u, 64u, dw0 + 64u, dw0 + 64u, rs, 0, 0, &sp3v, NULL, NULL) != 0) ||
                (sp3v != NULL && sp3v->rank != 0u && sp3v->rank != rs);
        }
        for (uint32_t m = 0u; m < M0 && !bad_src; ++m) {
            const ScarTensorDescV9 *sff = NULL, *sfw = NULL;
            bad_src =
                (scar_sfield_v9_validate_e8_scar_op(
                    s_base, mv.byte_len, s_descs, snd,
                    (uint16_t)SCAR_LID_FLOW_F_E8(m), (uint16_t)SCAR_LID_FLOW_F_TA(m), (uint16_t)SCAR_LID_FLOW_F_TB(m),
                    2u * rb * df0, 2u * rb * df0, in_ff0, in_ff0, rs, 1, 0, &sff, NULL, NULL) != 0) ||
                (scar_sfield_v9_validate_e8_scar_op(
                    s_base, mv.byte_len, s_descs, snd,
                    (uint16_t)SCAR_LID_FLOW_W_E8(m), (uint16_t)SCAR_LID_FLOW_W_TA(m), (uint16_t)SCAR_LID_FLOW_W_TB(m),
                    2u * rb * dw0, 2u * rb * dw0, in_fw0, in_fw0, rs, 1, 0, &sfw, NULL, NULL) != 0) ||
                (sff->rank != rs) || (sfw->rank != rs);
            if (!bad_src && E0 > 0u && rm > 0u) {
                uint32_t rm_f = 0u, rm_w = 0u;
                bad_src =
                    (scar_sfield_v9_validate_mos_bank(
                        s_base, mv.byte_len, s_descs, snd,
                        (uint16_t)SCAR_LID_FLOW_F_MOS_P(m), (uint16_t)SCAR_LID_FLOW_F_MOS_KG(m),
                        (uint16_t)SCAR_LID_FLOW_F_MOS_U(m), (uint16_t)SCAR_LID_FLOW_F_MOS_A(m),
                        (uint16_t)SCAR_LID_FLOW_F_MOS_B(m),
                        E0, dw0, dw0 + db0, df0, &rm_f, NULL, NULL, NULL, NULL, NULL) != 0) ||
                    (scar_sfield_v9_validate_mos_bank(
                        s_base, mv.byte_len, s_descs, snd,
                        (uint16_t)SCAR_LID_FLOW_W_MOS_P(m), (uint16_t)SCAR_LID_FLOW_W_MOS_KG(m),
                        (uint16_t)SCAR_LID_FLOW_W_MOS_U(m), (uint16_t)SCAR_LID_FLOW_W_MOS_A(m),
                        (uint16_t)SCAR_LID_FLOW_W_MOS_B(m),
                        E0, df0, df0 + db0, dw0, &rm_w, NULL, NULL, NULL, NULL, NULL) != 0) ||
                    (rm_f != rm) || (rm_w != rm);
            }
            if (!bad_src && !src_is_lean && (has_mix || SRC_DESC(SCAR_LID_MIX_W_E8(m)) != NULL || SRC_DESC(SCAR_LID_MIX_F_E8(m)) != NULL ||
                                             SRC_DESC(SCAR_LID_MIX_W_TA(m)) != NULL || SRC_DESC(SCAR_LID_MIX_W_TB(m)) != NULL ||
                                             SRC_DESC(SCAR_LID_MIX_F_TA(m)) != NULL || SRC_DESC(SCAR_LID_MIX_F_TB(m)) != NULL)) {
                const ScarTensorDescV9 *smw = NULL, *smf = NULL;
                bad_src =
                    (scar_sfield_v9_validate_e8_scar_op(
                        s_base, mv.byte_len, s_descs, snd,
                        (uint16_t)SCAR_LID_MIX_W_E8(m), (uint16_t)SCAR_LID_MIX_W_TA(m), (uint16_t)SCAR_LID_MIX_W_TB(m),
                        dw0, dw0, df0 + db0, df0 + db0, rs, 1, 0, &smw, NULL, NULL) != 0) ||
                    (scar_sfield_v9_validate_e8_scar_op(
                        s_base, mv.byte_len, s_descs, snd,
                        (uint16_t)SCAR_LID_MIX_F_E8(m), (uint16_t)SCAR_LID_MIX_F_TA(m), (uint16_t)SCAR_LID_MIX_F_TB(m),
                        df0, df0, dw0 + db0, dw0 + db0, rs, 1, 0, &smf, NULL, NULL) != 0) ||
                    (smw->rank != 0u && smw->rank != rs) || (smf->rank != 0u && smf->rank != rs);
            }
            if (!bad_src && m > 0u &&
                (SRC_DESC(SCAR_LID_CYCLE_MEM_QKV_E8(m)) != NULL ||
                 SRC_DESC(SCAR_LID_CYCLE_MEM_QKV_TA(m)) != NULL ||
                 SRC_DESC(SCAR_LID_CYCLE_MEM_QKV_TB(m)) != NULL)) {
                const ScarTensorDescV9* smq = NULL;
                bad_src = (scar_sfield_v9_validate_e8_scar_op(
                    s_base, mv.byte_len, s_descs, snd,
                    (uint16_t)SCAR_LID_CYCLE_MEM_QKV_E8(m),
                    (uint16_t)SCAR_LID_CYCLE_MEM_QKV_TA(m),
                    (uint16_t)SCAR_LID_CYCLE_MEM_QKV_TB(m),
                    out_qkv0_min, out_qkv0_max, in_qkv0, in_qkv0, rs, 1, 0, &smq, NULL, NULL) != 0) ||
                    (smq->rank != rs);
            }
        }
        if (bad_src) {
            scar_mmap_close(&mv);
            return -1;
        }
    }

    uint32_t src_f2_pb = src_is_lean ? 1u : 8u;
    uint32_t src_wy_csz = src_is_lean ? 16u : 64u;
    float src_s1_g0 = src_is_lean ? 0.0f : 0.18f;
    float src_s2_surp = src_is_lean ? 0.32f : 0.45f;
    {
        const ScarTensorDescV9* s_hs_meta = SRC_DESC(SCAR_LID_HEAD_SCALARS);
        if (s_hs_meta != NULL && scar_isfinite_f32(s_hs_meta->gamma_scar) &&
            s_hs_meta->gamma_scar > 0.0f && s_hs_meta->gamma_scar <= 1.0f) {
            src_f2_pb = 8u;
        }
        const ScarTensorDescV9* s_vp_meta = SRC_DESC(SCAR_LID_VALUE_POLE);
        if (s_vp_meta != NULL && scar_isfinite_f32(s_vp_meta->tau_base) && s_vp_meta->tau_base >= 0.0f && s_vp_meta->tau_base <= 2.0f &&
            scar_isfinite_f32(s_vp_meta->gamma_scar) && s_vp_meta->gamma_scar >= 0.0f && s_vp_meta->gamma_scar <= 2.0f) {
            src_s1_g0 = s_vp_meta->tau_base;
            src_s2_surp = s_vp_meta->gamma_scar;
        }
        const ScarTensorDescV9* s_gu_meta = SRC_DESC(SCAR_LID_GOLDEN_U_LANG);
        if (s_gu_meta != NULL) {
            scar_unpack_golden_exec_caps(
                s_gu_meta->rank, s_gu_meta->tau_base, s_gu_meta->gamma_scar,
                &src_f2_pb, &src_wy_csz, &src_s1_g0, &src_s2_surp
            );
        }
    }
    uint32_t src_bb = 1u;
    {
        const ScarTensorDescV9* s_hs_meta = SRC_DESC(SCAR_LID_HEAD_SCALARS);
        const ScarTensorDescV9* s_ob_meta = SRC_DESC(SCAR_LID_OUT_BUS_ANCHORS);
        if (s_ob_meta == NULL ||
            scar_unpack_sfield_scache_caps(
                shdr.flags,
                s_hs_meta != NULL, s_hs_meta != NULL ? s_hs_meta->rank : 0u,
                1, s_ob_meta->rank,
                NULL, NULL, &src_bb) != 0) {
            scar_mmap_close(&mv);
            return -1;
        }
    }
    uint32_t dst_golden_caps = scar_pack_golden_exec_caps(src_f2_pb, src_wy_csz);

    size_t max_descs = (size_t)scar_sfield_v9_max_descriptors(M1);
    ScarDescBuilderV9 bld;
    bld.descs = (ScarTensorDescV9*)calloc(max_descs, sizeof(ScarTensorDescV9));
    if (bld.descs == NULL) {
        scar_mmap_close(&mv);
        return -1;
    }
    bld.count = 0u;
    bld.cap = max_descs;
    bld.cur_offset = 0ULL;

    uint8_t* dst_cyc_mem = NULL;
    if (src_is_mh != 0u && dst_lmem > 1u) {
        dst_cyc_mem = (uint8_t*)calloc((size_t)M1, 1u);
        if (dst_cyc_mem == NULL) {
            free(bld.descs);
            scar_mmap_close(&mv);
            return -1;
        }
        uint32_t placed = 1u; /* Stage 0 */
        for (uint32_t m = 1u; m < M0; ++m) {
            if (SRC_DESC(SCAR_LID_CYCLE_MEM_QKV_E8(m)) != NULL) {
                dst_cyc_mem[m] = 1u; /* Preserve exact source slot m < M0 */
                ++placed;
            }
        }
        uint32_t to_add = (dst_lmem > placed) ? (dst_lmem - placed) : 0u;
        if (to_add > 0u) {
            /* Place new zero-shock stages evenly in [M0..M1-1] first, then any unoccupied [1..M0-1] */
            uint32_t new_span = M1 - M0;
            uint32_t add_in_new = (to_add <= new_span) ? to_add : new_span;
            for (uint32_t k = 0u; k < add_in_new; ++k) {
                uint32_t m_slot = M0 + (k * new_span) / add_in_new;
                if (m_slot < M1 && dst_cyc_mem[m_slot] == 0u) {
                    dst_cyc_mem[m_slot] = 2u; /* Newly seeded zero-shock Q==K, V==0x00 */
                    --to_add;
                }
            }
            for (uint32_t m = M0; m < M1 && to_add > 0u; ++m) {
                if (dst_cyc_mem[m] == 0u) {
                    dst_cyc_mem[m] = 2u;
                    --to_add;
                }
            }
            for (uint32_t m = 1u; m < M0 && to_add > 0u; ++m) {
                if (dst_cyc_mem[m] == 0u) {
                    dst_cyc_mem[m] = 2u;
                    --to_add;
                }
            }
        }
    }

    ScarV9ModelDescLayoutSpec sp;
    memset(&sp, 0, sizeof(sp));
    sp.V = V; sp.df = df1; sp.dw = dw1; sp.db = db1; sp.dk = dk1;
    sp.G = G; sp.M = M1; sp.rb = rb; sp.rs = rs; sp.E = E1; sp.rm = rm;
    sp.want_vp = want_vp; sp.want_gu = want_gu; sp.want_bs = want_bs;
    sp.want_p3d = want_p3d; sp.want_tri = want_tri; sp.want_p3v = want_p3v; sp.want_mix = want_mix;
    sp.golden_caps = dst_golden_caps;
    sp.head_bus_caps = 0u;
    sp.s1_g0_theta = src_s1_g0;
    sp.s2_surprise_theta = src_s2_surp;
    sp.vacuum_kappa = 1.0f;
    sp.f2_coalesce_theta = 0.0f;
    sp.mos_topk_f32 = saved_topk;
    sp.tau_qkv = 0.0f; sp.tau_tri = 0.0f; sp.tau_p3v = SCAR_INIT_TAU_POINT3D_VEL; sp.tau_flow = 0.0f; sp.tau_mix = 0.0f;
    sp.cycle_has_mem = dst_cyc_mem;
    scar_v9_reserve_model_descriptors(&bld, &sp);

    uint64_t desc_off = 64ULL;
    uint64_t pay_off  = SCAR_ALIGN64_U64(desc_off + (uint64_t)bld.count * sizeof(ScarTensorDescV9));
    for (size_t i = 0u; i < bld.count; ++i) {
        bld.descs[i].byte_offset += pay_off;
    }
    size_t total_bytes = (size_t)SCAR_ALIGN64_U64(pay_off + bld.cur_offset);
    void* d_raw = scar_aligned_alloc64(total_bytes);
    if (d_raw == NULL) {
        free(dst_cyc_mem);
        free(bld.descs);
        scar_mmap_close(&mv);
        return -1;
    }
    memset(d_raw, 0, total_bytes);
    uint8_t* d_base = (uint8_t*)d_raw;

    #define DST_DESC(lid) scar_sfield_v9_find_mut_desc(bld.descs, (uint32_t)bld.count, (uint16_t)(lid))

    /* 1. Expand Float32 Poles & Auxiliary Buffers (or seed Day-0 zero-shock Titan organs!) */
    scar_copy_f32_rows_padded((const float*)(const void*)(s_base + SRC_DESC(SCAR_LID_BYTE_FORM_POLES)->byte_offset),   V, df0, (float*)(void*)(d_base + DST_DESC(SCAR_LID_BYTE_FORM_POLES)->byte_offset),   df1);
    scar_copy_f32_rows_padded((const float*)(const void*)(s_base + SRC_DESC(SCAR_LID_BYTE_WORLD_POLES)->byte_offset),  V, dw0, (float*)(void*)(d_base + DST_DESC(SCAR_LID_BYTE_WORLD_POLES)->byte_offset),  cfg_work.d_world);
    scar_copy_f32_rows_padded((const float*)(const void*)(s_base + SRC_DESC(SCAR_LID_REFLEX_POLES)->byte_offset),      V, df0, (float*)(void*)(d_base + DST_DESC(SCAR_LID_REFLEX_POLES)->byte_offset),      df1);
    scar_copy_f32_rows_padded((const float*)(const void*)(s_base + SRC_DESC(SCAR_LID_OUT_FORM_ANCHORS)->byte_offset),  V, df0, (float*)(void*)(d_base + DST_DESC(SCAR_LID_OUT_FORM_ANCHORS)->byte_offset),  df1);
    scar_copy_f32_rows_padded((const float*)(const void*)(s_base + SRC_DESC(SCAR_LID_OUT_WORLD_ANCHORS)->byte_offset), V, dw0, (float*)(void*)(d_base + DST_DESC(SCAR_LID_OUT_WORLD_ANCHORS)->byte_offset), cfg_work.d_world);
    scar_copy_f32_rows_padded((const float*)(const void*)(s_base + SRC_DESC(SCAR_LID_OUT_BUS_ANCHORS)->byte_offset),   V, db0, (float*)(void*)(d_base + DST_DESC(SCAR_LID_OUT_BUS_ANCHORS)->byte_offset),   db1);
    DST_DESC(SCAR_LID_OUT_BUS_ANCHORS)->rank = (promote_to_titan && src_is_lean)
        ? scar_pack_sfield_biorth_buckets(SCAR_SFIELD_DEFAULT_BIORTH_BUCKETS)
        : scar_pack_sfield_biorth_buckets(src_bb);
    if (want_vp) {
        if (has_vp) {
            scar_copy_f32_rows_padded((const float*)(const void*)(s_base + SRC_DESC(SCAR_LID_VALUE_POLE)->byte_offset), 1, dw0, (float*)(void*)(d_base + DST_DESC(SCAR_LID_VALUE_POLE)->byte_offset), cfg_work.d_world);
            DST_DESC(SCAR_LID_VALUE_POLE)->tau_base   = SRC_DESC(SCAR_LID_VALUE_POLE)->tau_base;
            DST_DESC(SCAR_LID_VALUE_POLE)->gamma_scar = SRC_DESC(SCAR_LID_VALUE_POLE)->gamma_scar;
        } else {
            scar_build_harmonic_unit_frame_f32((float*)(void*)(d_base + DST_DESC(SCAR_LID_VALUE_POLE)->byte_offset), 1, (int)cfg_work.d_world, 563ULL);
            DST_DESC(SCAR_LID_VALUE_POLE)->tau_base   = src_s1_g0;
            DST_DESC(SCAR_LID_VALUE_POLE)->gamma_scar = src_s2_surp;
        }
    }
    if (want_gu) {
        if (has_gu) {
            scar_copy_f32_rows_padded((const float*)(const void*)(s_base + SRC_DESC(SCAR_LID_GOLDEN_U_LANG)->byte_offset), SCAR_GOLDEN_SLICE_ROWS, dw0, (float*)(void*)(d_base + DST_DESC(SCAR_LID_GOLDEN_U_LANG)->byte_offset), cfg_work.d_world);
        } else {
            scar_build_harmonic_unit_frame_f32((float*)(void*)(d_base + DST_DESC(SCAR_LID_GOLDEN_U_LANG)->byte_offset), (int)SCAR_GOLDEN_SLICE_ROWS, (int)cfg_work.d_world, 607ULL);
        }
    }
    if (want_bs) {
        if (has_bs) {
            scar_copy_f32_rows_padded((const float*)(const void*)(s_base + SRC_DESC(SCAR_LID_BEHRENS_SCHARF)->byte_offset), SCAR_BEHRENS_TOTAL_ROWS, dk0, (float*)(void*)(d_base + DST_DESC(SCAR_LID_BEHRENS_SCHARF)->byte_offset), dk1);
        } else {
            /* Day-0 Zero-Shock: rows 0..7 u_tilde == 0 (P_BS == I), rows 8..15 u_jam harmonic orthonormal! */
            float* bs_ptr = (float*)(void*)(d_base + DST_DESC(SCAR_LID_BEHRENS_SCHARF)->byte_offset);
            scar_build_harmonic_unit_frame_f32(bs_ptr + (size_t)SCAR_BEHRENS_RANK * dk1, (int)SCAR_BEHRENS_RANK, (int)dk1, 641ULL);
        }
    }
    memcpy(d_base + DST_DESC(SCAR_LID_HEAD_SCALARS)->byte_offset, s_base + SRC_DESC(SCAR_LID_HEAD_SCALARS)->byte_offset, (size_t)SCAR_HS_COUNT * sizeof(float));
    DST_DESC(SCAR_LID_HEAD_SCALARS)->rank       = (promote_to_titan && src_is_lean)
        ? scar_pack_sfield_bus_caps(SCAR_SFIELD_DEFAULT_RING_LEN, SCAR_SFIELD_DEFAULT_BIORTH_SLOTS)
        : SRC_DESC(SCAR_LID_HEAD_SCALARS)->rank;
    DST_DESC(SCAR_LID_HEAD_SCALARS)->tau_base   = SRC_DESC(SCAR_LID_HEAD_SCALARS)->tau_base;
    DST_DESC(SCAR_LID_HEAD_SCALARS)->gamma_scar = SRC_DESC(SCAR_LID_HEAD_SCALARS)->gamma_scar;

    if (want_p3d) {
        float* dp3 = (float*)(void*)(d_base + DST_DESC(SCAR_LID_POINT3D_POLES)->byte_offset);
        if (has_p3d) {
            const float* sp3 = (const float*)(const void*)(s_base + SRC_DESC(SCAR_LID_POINT3D_POLES)->byte_offset);
            scar_copy_f32_rows_padded(sp3, SCAR_P3D_NUM_ANCHORS, dw0, dp3, cfg_work.d_world);
            memcpy(dp3 + (size_t)SCAR_P3D_NUM_ANCHORS * cfg_work.d_world, sp3 + (size_t)SCAR_P3D_NUM_ANCHORS * dw0, (size_t)(SCAR_P3D_NUM_ANCHORS * 3u) * sizeof(float));
        } else {
            scar_build_harmonic_unit_frame_f32(dp3, (int)SCAR_P3D_NUM_ANCHORS, (int)cfg_work.d_world, 701ULL);
            float* dirs3 = dp3 + (size_t)SCAR_P3D_NUM_ANCHORS * cfg_work.d_world;
            for (uint32_t i = 0u; i < SCAR_P3D_NUM_ANCHORS; ++i) {
                scar_core_p3d_target_crystal_dir(i, dirs3 + i * 3u);
            }
        }
    }

    /* 2. Expand BUS_QKV_E8 (+ optional TRI_COMPASS_E8, POINT3D_VEL_E8) */
    {
        ScarIsoSegMap r_qkv[4] = {
            {0u,              0u,              dk0},
            {dk0,             dk1,             dk0},
            {2u * dk0,        2u * dk1,        db0},
            {2u * dk0 + db0,  2u * dk1 + db1,  G0}
        };
        ScarIsoSegMap c_qkv[2] = {
            {0u,  0u,  df0},
            {df0, df1, dw0}
        };
        scar_expand_e8_ternary_segmented(
            s_base, SRC_DESC(SCAR_LID_BUS_QKV_E8), rs ? SRC_DESC(SCAR_LID_BUS_QKV_TERN_A) : NULL, rs ? SRC_DESC(SCAR_LID_BUS_QKV_TERN_B) : NULL,
            d_base, DST_DESC(SCAR_LID_BUS_QKV_E8), rs ? DST_DESC(SCAR_LID_BUS_QKV_TERN_A) : NULL, rs ? DST_DESC(SCAR_LID_BUS_QKV_TERN_B) : NULL,
            r_qkv, 4, c_qkv, 2
        );
    }
    if (want_tri) {
        if (has_tri) {
            ScarIsoSegMap r_tri[1] = {{0u, 0u, db0}};
            ScarIsoSegMap c_tri[3] = {
                {0u,       0u,                    dw0},
                {dw0,      cfg_work.d_world,      dw0},
                {2u * dw0, 2u * cfg_work.d_world, dw0}
            };
            scar_expand_e8_ternary_segmented(
                s_base, SRC_DESC(SCAR_LID_TRI_COMPASS_E8), rs ? SRC_DESC(SCAR_LID_TRI_COMPASS_TERN_A) : NULL, rs ? SRC_DESC(SCAR_LID_TRI_COMPASS_TERN_B) : NULL,
                d_base, DST_DESC(SCAR_LID_TRI_COMPASS_E8), rs ? DST_DESC(SCAR_LID_TRI_COMPASS_TERN_A) : NULL, rs ? DST_DESC(SCAR_LID_TRI_COMPASS_TERN_B) : NULL,
                r_tri, 1, c_tri, 3
            );
        } else {
            /* Day-0 Zero-Shock: harmonic E8/ternary directions seeded, tau_base=0, gamma_scar=0 */
            ScarTensorDescV9* de = DST_DESC(SCAR_LID_TRI_COMPASS_E8);
            ScarTensorDescV9* da = rs ? DST_DESC(SCAR_LID_TRI_COMPASS_TERN_A) : NULL;
            ScarTensorDescV9* dbb = rs ? DST_DESC(SCAR_LID_TRI_COMPASS_TERN_B) : NULL;
            float dummy_g = 0.0f;
            if (scar_seed_e8_ternary_operator(
                    (int)db1, (int)(3u * cfg_work.d_world), (int)rs, SCAR_INIT_TAU_TRI_COMPASS, 1301ULL,
                    d_base + de->byte_offset,
                    (uint16_t*)(void*)(d_base + de->byte_offset + scar_op_e8_shells_offset(de->rows, de->cols)),
                    da ? (d_base + da->byte_offset) : NULL,
                    dbb ? (d_base + dbb->byte_offset) : NULL,
                    &dummy_g
                ) != 0) {
                free(d_base);
                free(dst_cyc_mem);
                free(bld.descs);
                scar_mmap_close(&mv);
                return -1;
            }
            de->tau_base = 0.0f;
            de->gamma_scar = 0.0f;
        }
    }
    if (want_p3v) {
        ScarTensorDescV9* dp3v = DST_DESC(SCAR_LID_POINT3D_VEL_E8);
        ScarTensorDescV9* dp3a = (rs > 0u) ? DST_DESC(SCAR_LID_POINT3D_VEL_TA) : NULL;
        ScarTensorDescV9* dp3b = (rs > 0u) ? DST_DESC(SCAR_LID_POINT3D_VEL_TB) : NULL;
        if (has_p3v) {
            const ScarTensorDescV9* sp3v = SRC_DESC(SCAR_LID_POINT3D_VEL_E8);
            ScarIsoSegMap r_p3[1] = {{0u, 0u, 64u}};
            ScarIsoSegMap c_p3[2] = {
                {0u,  0u,               dw0},
                {dw0, cfg_work.d_world, 64u}
            };
            if (sp3v->rank > 0u && rs > 0u) {
                scar_expand_e8_ternary_segmented(
                    s_base, sp3v, SRC_DESC(SCAR_LID_POINT3D_VEL_TA), SRC_DESC(SCAR_LID_POINT3D_VEL_TB),
                    d_base, dp3v, dp3a, dp3b,
                    r_p3, 1, c_p3, 2
                );
            } else {
                scar_expand_e8_ternary_segmented(
                    s_base, sp3v, NULL, NULL,
                    d_base, dp3v, NULL, NULL,
                    r_p3, 1, c_p3, 2
                );
                if (rs > 0u && dp3a != NULL && dp3b != NULL) {
                    if (scar_seed_ternary_scar_zero_gamma(d_base + dp3a->byte_offset, d_base + dp3b->byte_offset,
                                                          64u, cfg_work.d_world + 64u, rs, 1409ULL) != 0) {
                        free(d_base);
                        free(dst_cyc_mem);
                        free(bld.descs);
                        scar_mmap_close(&mv);
                        return -1;
                    }
                    dp3v->rank = rs;
                    dp3v->gamma_scar = 0.0f;
                }
            }
        } else {
            if (scar_seed_e8_ternary_operator(
                    64, (int)(cfg_work.d_world + 64u), (int)rs, SCAR_INIT_TAU_POINT3D_VEL, 1409ULL,
                    d_base + dp3v->byte_offset,
                    (uint16_t*)(void*)(d_base + dp3v->byte_offset + scar_op_e8_shells_offset(dp3v->rows, dp3v->cols)),
                    dp3a ? (d_base + dp3a->byte_offset) : NULL,
                    dp3b ? (d_base + dp3b->byte_offset) : NULL,
                    &dp3v->gamma_scar
                ) != 0) {
                free(d_base);
                free(dst_cyc_mem);
                free(bld.descs);
                scar_mmap_close(&mv);
                return -1;
            }
            dp3v->tau_base = SCAR_INIT_TAU_POINT3D_VEL;
        }
    }

    /* 3. Expand Existing Cycles (m < M0) Isometrically; Initialize New Cycles (m >= M0) as Exact Identity */
    ScarIsoSegMap* r_flow = (ScarIsoSegMap*)malloc((size_t)2u * rb * sizeof(ScarIsoSegMap));
    if (r_flow == NULL) {
        free(d_base);
        free(dst_cyc_mem);
        free(bld.descs);
        scar_mmap_close(&mv);
        return -1;
    }
    int seed_err = 0;
    double sum_abs_gam_f = 0.0, sum_abs_gam_w = 0.0;
    uint32_t cnt_gam_f = 0u, cnt_gam_w = 0u;
    for (uint32_t m = 0; m < M1 && !seed_err; ++m) {
        if (m < M0) {
            for (uint32_t j = 0; j < 2u * rb; ++j) {
                r_flow[j].src_off = j * df0;
                r_flow[j].dst_off = j * df1;
                r_flow[j].len     = df0;
            }
            ScarIsoSegMap c_ff[3] = {
                {0u,        0u,                     dw0},
                {dw0,       cfg_work.d_world,       db0},
                {dw0 + db0, cfg_work.d_world + db1, 64u}
            };
            scar_expand_e8_ternary_segmented(
                s_base, SRC_DESC(SCAR_LID_FLOW_F_E8(m)), rs ? SRC_DESC(SCAR_LID_FLOW_F_TA(m)) : NULL, rs ? SRC_DESC(SCAR_LID_FLOW_F_TB(m)) : NULL,
                d_base, DST_DESC(SCAR_LID_FLOW_F_E8(m)), rs ? DST_DESC(SCAR_LID_FLOW_F_TA(m)) : NULL, rs ? DST_DESC(SCAR_LID_FLOW_F_TB(m)) : NULL,
                r_flow, (int)(2u * rb), c_ff, 3
            );

            if (E1 > 0u && rm > 0u) {
                float* dp_f = (float*)(void*)(d_base + DST_DESC(SCAR_LID_FLOW_F_MOS_P(m))->byte_offset);
                float* dkg  = (float*)(void*)(d_base + DST_DESC(SCAR_LID_FLOW_F_MOS_KG(m))->byte_offset);
                uint8_t* du = d_base + DST_DESC(SCAR_LID_FLOW_F_MOS_U(m))->byte_offset;
                uint8_t* da = d_base + DST_DESC(SCAR_LID_FLOW_F_MOS_A(m))->byte_offset;
                uint8_t* db_p = d_base + DST_DESC(SCAR_LID_FLOW_F_MOS_B(m))->byte_offset;
                DST_DESC(SCAR_LID_FLOW_F_MOS_KG(m))->gamma_scar = saved_topk;
                uint32_t e_copied = 0u;
                double cyc_sum_gam_f = 0.0;
                uint32_t cyc_cnt_gam_f = 0u;
                if (E0 > 0u && SRC_DESC(SCAR_LID_FLOW_F_MOS_P(m)) != NULL) {
                    scar_copy_f32_rows_padded(
                        (const float*)(const void*)(s_base + SRC_DESC(SCAR_LID_FLOW_F_MOS_P(m))->byte_offset), E0, dw0,
                        dp_f, cfg_work.d_world
                    );
                    const float* skg = (const float*)(const void*)(s_base + SRC_DESC(SCAR_LID_FLOW_F_MOS_KG(m))->byte_offset);
                    float mos_scale_f = sqrtf((float)(cfg_work.d_world + db1) / (float)(dw0 + db0));
                    for (uint32_t e = 0; e < E0; ++e) {
                        dkg[e] = scar_sanitize_f32(skg[e]);
                        float g_pos = scar_sanitize_f32(skg[E0 + e] * mos_scale_f);
                        dkg[E1 + e] = g_pos;
                        double g_abs = fabs((double)g_pos);
                        if (g_abs > 0.0) {
                            cyc_sum_gam_f += g_abs;
                            ++cyc_cnt_gam_f;
                        }
                        sum_abs_gam_f += g_abs;
                        ++cnt_gam_f;
                    }
                    const uint8_t* su = s_base + SRC_DESC(SCAR_LID_FLOW_F_MOS_U(m))->byte_offset;
                    const uint8_t* sa = s_base + SRC_DESC(SCAR_LID_FLOW_F_MOS_A(m))->byte_offset;
                    const uint8_t* sb = s_base + SRC_DESC(SCAR_LID_FLOW_F_MOS_B(m))->byte_offset;
                    for (uint32_t r = 0; r < E0 * rm; ++r) {
                        const size_t df1_tb = (size_t)scar_ternary_row_bytes(df1);
                        const size_t df0_tb = (size_t)scar_ternary_row_bytes(df0);
                        const size_t wb1_tb = (size_t)scar_ternary_row_bytes(cfg_work.d_world + db1);
                        const size_t wb0_tb = (size_t)scar_ternary_row_bytes(dw0 + db0);
                        const size_t dw1_tb = (size_t)scar_ternary_row_bytes(cfg_work.d_world);
                        const size_t dw0_tb = (size_t)scar_ternary_row_bytes(dw0);
                        const size_t db0_tb = (size_t)scar_ternary_row_bytes(db0);
                        memcpy(du + (size_t)r * df1_tb, su + (size_t)r * df0_tb, df0_tb);
                        memcpy(db_p + (size_t)r * df1_tb, sb + (size_t)r * df0_tb, df0_tb);
                        memcpy(da + (size_t)r * wb1_tb, sa + (size_t)r * wb0_tb, dw0_tb);
                        memcpy(da + (size_t)r * wb1_tb + dw1_tb,
                               sa + (size_t)r * wb0_tb + dw0_tb, db0_tb);
                    }
                    e_copied = E0;
                }
                if (E1 > e_copied) {
                    float init_gam = (cyc_cnt_gam_f > 0u && cyc_sum_gam_f > 0.0)
                        ? (float)(cyc_sum_gam_f / (double)cyc_cnt_gam_f)
                        : ((cnt_gam_f > 0u && sum_abs_gam_f > 0.0) ? (float)(sum_abs_gam_f / (double)cnt_gam_f) : SCAR_MOS_EXPAND_FALLBACK_GAMMA);
                    if (!scar_isfinite_f32(init_gam) || init_gam <= 0.0f) init_gam = SCAR_MOS_EXPAND_FALLBACK_GAMMA;
                    /* Day-0 Zero-Shock: kappa = SCAR_MOS_EXPAND_DORMANT_KAPPA guarantees gate == 0.0f on existing macro-cycles m < M0 (even E0 == 0 -> E1 > 0),
                     * while storing full active_mean gamma on disk; Step 1 of training wakes kappa -> scar_mos_scaled_kappa_f32(d_cond)! */
                    float init_kap = SCAR_MOS_EXPAND_DORMANT_KAPPA;
                    if (scar_seed_collinear_mos_experts(
                            dp_f, dkg, du, da, db_p, e_copied, E1, rm,
                            cfg_work.d_world, cfg_work.d_world + db1, df1,
                            init_kap, init_gam, 8801ULL + m * 53ULL) != 0) {
                        seed_err = 1;
                    }
                }
            }

            for (uint32_t j = 0; j < 2u * rb; ++j) {
                r_flow[j].src_off = j * dw0;
                r_flow[j].dst_off = j * cfg_work.d_world;
                r_flow[j].len     = dw0;
            }
            ScarIsoSegMap c_fw[3] = {
                {0u,        0u,        df0},
                {df0,       df1,       db0},
                {df0 + db0, df1 + db1, 64u}
            };
            scar_expand_e8_ternary_segmented(
                s_base, SRC_DESC(SCAR_LID_FLOW_W_E8(m)), rs ? SRC_DESC(SCAR_LID_FLOW_W_TA(m)) : NULL, rs ? SRC_DESC(SCAR_LID_FLOW_W_TB(m)) : NULL,
                d_base, DST_DESC(SCAR_LID_FLOW_W_E8(m)), rs ? DST_DESC(SCAR_LID_FLOW_W_TA(m)) : NULL, rs ? DST_DESC(SCAR_LID_FLOW_W_TB(m)) : NULL,
                r_flow, (int)(2u * rb), c_fw, 3
            );

            if (E1 > 0u && rm > 0u) {
                float* dp_w = (float*)(void*)(d_base + DST_DESC(SCAR_LID_FLOW_W_MOS_P(m))->byte_offset);
                float* dkg  = (float*)(void*)(d_base + DST_DESC(SCAR_LID_FLOW_W_MOS_KG(m))->byte_offset);
                uint8_t* du = d_base + DST_DESC(SCAR_LID_FLOW_W_MOS_U(m))->byte_offset;
                uint8_t* da = d_base + DST_DESC(SCAR_LID_FLOW_W_MOS_A(m))->byte_offset;
                uint8_t* db_p = d_base + DST_DESC(SCAR_LID_FLOW_W_MOS_B(m))->byte_offset;
                DST_DESC(SCAR_LID_FLOW_W_MOS_KG(m))->gamma_scar = saved_topk;
                uint32_t e_copied = 0u;
                double cyc_sum_gam_w = 0.0;
                uint32_t cyc_cnt_gam_w = 0u;
                if (E0 > 0u && SRC_DESC(SCAR_LID_FLOW_W_MOS_P(m)) != NULL) {
                    scar_copy_f32_rows_padded(
                        (const float*)(const void*)(s_base + SRC_DESC(SCAR_LID_FLOW_W_MOS_P(m))->byte_offset), E0, df0,
                        dp_w, df1
                    );
                    const float* skg = (const float*)(const void*)(s_base + SRC_DESC(SCAR_LID_FLOW_W_MOS_KG(m))->byte_offset);
                    float mos_scale_w = sqrtf((float)(df1 + db1) / (float)(df0 + db0));
                    for (uint32_t e = 0; e < E0; ++e) {
                        dkg[e] = scar_sanitize_f32(skg[e]);
                        float g_pos = scar_sanitize_f32(skg[E0 + e] * mos_scale_w);
                        dkg[E1 + e] = g_pos;
                        double g_abs = fabs((double)g_pos);
                        if (g_abs > 0.0) {
                            cyc_sum_gam_w += g_abs;
                            ++cyc_cnt_gam_w;
                        }
                        sum_abs_gam_w += g_abs;
                        ++cnt_gam_w;
                    }
                    const uint8_t* su = s_base + SRC_DESC(SCAR_LID_FLOW_W_MOS_U(m))->byte_offset;
                    const uint8_t* sa = s_base + SRC_DESC(SCAR_LID_FLOW_W_MOS_A(m))->byte_offset;
                    const uint8_t* sb = s_base + SRC_DESC(SCAR_LID_FLOW_W_MOS_B(m))->byte_offset;
                    for (uint32_t r = 0; r < E0 * rm; ++r) {
                        const size_t dw1_tb = (size_t)scar_ternary_row_bytes(cfg_work.d_world);
                        const size_t dw0_tb = (size_t)scar_ternary_row_bytes(dw0);
                        const size_t fb1_tb = (size_t)scar_ternary_row_bytes(df1 + db1);
                        const size_t fb0_tb = (size_t)scar_ternary_row_bytes(df0 + db0);
                        const size_t df1_tb = (size_t)scar_ternary_row_bytes(df1);
                        const size_t df0_tb = (size_t)scar_ternary_row_bytes(df0);
                        const size_t db0_tb = (size_t)scar_ternary_row_bytes(db0);
                        memcpy(du + (size_t)r * dw1_tb, su + (size_t)r * dw0_tb, dw0_tb);
                        memcpy(db_p + (size_t)r * dw1_tb, sb + (size_t)r * dw0_tb, dw0_tb);
                        memcpy(da + (size_t)r * fb1_tb, sa + (size_t)r * fb0_tb, df0_tb);
                        memcpy(da + (size_t)r * fb1_tb + df1_tb,
                               sa + (size_t)r * fb0_tb + df0_tb, db0_tb);
                    }
                    e_copied = E0;
                }
                if (E1 > e_copied) {
                    float init_gam = (cyc_cnt_gam_w > 0u && cyc_sum_gam_w > 0.0)
                        ? (float)(cyc_sum_gam_w / (double)cyc_cnt_gam_w)
                        : ((cnt_gam_w > 0u && sum_abs_gam_w > 0.0) ? (float)(sum_abs_gam_w / (double)cnt_gam_w) : SCAR_MOS_EXPAND_FALLBACK_GAMMA);
                    if (!scar_isfinite_f32(init_gam) || init_gam <= 0.0f) init_gam = SCAR_MOS_EXPAND_FALLBACK_GAMMA;
                    float init_kap = SCAR_MOS_EXPAND_DORMANT_KAPPA;
                    if (scar_seed_collinear_mos_experts(
                            dp_w, dkg, du, da, db_p, e_copied, E1, rm,
                            df1, df1 + db1, cfg_work.d_world,
                            init_kap, init_gam, 8903ULL + m * 59ULL) != 0) {
                        seed_err = 1;
                    }
                }
            }

            if (want_mix) {
                ScarTensorDescV9* dmw  = DST_DESC(SCAR_LID_MIX_W_E8(m));
                ScarTensorDescV9* dmwa = (rs > 0u) ? DST_DESC(SCAR_LID_MIX_W_TA(m)) : NULL;
                ScarTensorDescV9* dmwb = (rs > 0u) ? DST_DESC(SCAR_LID_MIX_W_TB(m)) : NULL;
                ScarTensorDescV9* dmf  = DST_DESC(SCAR_LID_MIX_F_E8(m));
                ScarTensorDescV9* dmfa = (rs > 0u) ? DST_DESC(SCAR_LID_MIX_F_TA(m)) : NULL;
                ScarTensorDescV9* dmfb = (rs > 0u) ? DST_DESC(SCAR_LID_MIX_F_TB(m)) : NULL;
                if (has_mix && !src_is_lean && SRC_DESC(SCAR_LID_MIX_W_E8(m)) != NULL && SRC_DESC(SCAR_LID_MIX_F_E8(m)) != NULL) {
                    const ScarTensorDescV9* smw = SRC_DESC(SCAR_LID_MIX_W_E8(m));
                    const ScarTensorDescV9* smf = SRC_DESC(SCAR_LID_MIX_F_E8(m));
                    ScarIsoSegMap r_mw[1] = {{0u, 0u, dw0}};
                    ScarIsoSegMap c_mw[2] = {{0u, 0u, df0}, {df0, df1, db0}};
                    if (smw->rank > 0u && rs > 0u) {
                        scar_expand_e8_ternary_segmented(
                            s_base, smw, SRC_DESC(SCAR_LID_MIX_W_TA(m)), SRC_DESC(SCAR_LID_MIX_W_TB(m)),
                            d_base, dmw, dmwa, dmwb,
                            r_mw, 1, c_mw, 2
                        );
                    } else {
                        scar_expand_e8_ternary_segmented(
                            s_base, smw, NULL, NULL,
                            d_base, dmw, NULL, NULL,
                            r_mw, 1, c_mw, 2
                        );
                        if (rs > 0u && dmwa != NULL && dmwb != NULL) {
                            if (scar_seed_ternary_scar_zero_gamma(d_base + dmwa->byte_offset, d_base + dmwb->byte_offset,
                                                                  cfg_work.d_world, df1 + db1, rs, 6007ULL + m * 59ULL) != 0) {
                                seed_err = 1;
                            }
                            dmw->rank = rs;
                            dmw->gamma_scar = 0.0f;
                        }
                    }
                    ScarIsoSegMap r_mf[1] = {{0u, 0u, df0}};
                    ScarIsoSegMap c_mf[2] = {{0u, 0u, dw0}, {dw0, cfg_work.d_world, db0}};
                    if (smf->rank > 0u && rs > 0u) {
                        scar_expand_e8_ternary_segmented(
                            s_base, smf, SRC_DESC(SCAR_LID_MIX_F_TA(m)), SRC_DESC(SCAR_LID_MIX_F_TB(m)),
                            d_base, dmf, dmfa, dmfb,
                            r_mf, 1, c_mf, 2
                        );
                    } else if (!seed_err) {
                        scar_expand_e8_ternary_segmented(
                            s_base, smf, NULL, NULL,
                            d_base, dmf, NULL, NULL,
                            r_mf, 1, c_mf, 2
                        );
                        if (rs > 0u && dmfa != NULL && dmfb != NULL) {
                            if (scar_seed_ternary_scar_zero_gamma(d_base + dmfa->byte_offset, d_base + dmfb->byte_offset,
                                                                  df1, cfg_work.d_world + db1, rs, 6101ULL + m * 61ULL) != 0) {
                                seed_err = 1;
                            }
                            dmf->rank = rs;
                            dmf->gamma_scar = 0.0f;
                        }
                    }
                } else {
                    if (scar_seed_periodic64_mixer_e8(d_base, dmw, dmwa, dmwb, cfg_work.d_world, df1 + db1, rs, 6007ULL + m * 59ULL) != 0 ||
                        scar_seed_periodic64_mixer_e8(d_base, dmf, dmfa, dmfb, df1, cfg_work.d_world + db1, rs, 6101ULL + m * 61ULL) != 0) {
                        seed_err = 1;
                    }
                }
            }
        } else {
            /* New cycle m >= M0: Collinear Skew-Zero Cayley + Collinear MoS + Periodic-64 Mixer -> exact R == I on Day 0, live wakeup on Step 1! */
            if (scar_seed_collinear_cayley_flow_e8(
                    d_base, DST_DESC(SCAR_LID_FLOW_F_E8(m)),
                    rs ? DST_DESC(SCAR_LID_FLOW_F_TA(m)) : NULL,
                    rs ? DST_DESC(SCAR_LID_FLOW_F_TB(m)) : NULL,
                    rb * df1, in_ff1, rs, 7103ULL + m * 71ULL
                ) != 0 ||
                scar_seed_collinear_cayley_flow_e8(
                    d_base, DST_DESC(SCAR_LID_FLOW_W_E8(m)),
                    rs ? DST_DESC(SCAR_LID_FLOW_W_TA(m)) : NULL,
                    rs ? DST_DESC(SCAR_LID_FLOW_W_TB(m)) : NULL,
                    rb * cfg_work.d_world, in_fw1, rs, 7207ULL + m * 73ULL
                ) != 0) {
                seed_err = 1;
            }
            if (!seed_err && want_mix) {
                if (scar_seed_periodic64_mixer_e8(
                        d_base, DST_DESC(SCAR_LID_MIX_W_E8(m)),
                        rs ? DST_DESC(SCAR_LID_MIX_W_TA(m)) : NULL,
                        rs ? DST_DESC(SCAR_LID_MIX_W_TB(m)) : NULL,
                        cfg_work.d_world, df1 + db1, rs, 6007ULL + m * 59ULL) != 0 ||
                    scar_seed_periodic64_mixer_e8(
                        d_base, DST_DESC(SCAR_LID_MIX_F_E8(m)),
                        rs ? DST_DESC(SCAR_LID_MIX_F_TA(m)) : NULL,
                        rs ? DST_DESC(SCAR_LID_MIX_F_TB(m)) : NULL,
                        df1, cfg_work.d_world + db1, rs, 6101ULL + m * 61ULL) != 0) {
                    seed_err = 1;
                }
            }
            if (!seed_err && E1 > 0u && rm > 0u) {
                DST_DESC(SCAR_LID_FLOW_F_MOS_KG(m))->gamma_scar = saved_topk;
                DST_DESC(SCAR_LID_FLOW_W_MOS_KG(m))->gamma_scar = saved_topk;
                float init_gam_f = (cnt_gam_f > 0u && sum_abs_gam_f > 0.0)
                    ? (float)(sum_abs_gam_f / (double)cnt_gam_f) : SCAR_MOS_EXPAND_FALLBACK_GAMMA;
                if (!scar_isfinite_f32(init_gam_f) || init_gam_f <= 0.0f) init_gam_f = SCAR_MOS_EXPAND_FALLBACK_GAMMA;
                float init_gam_w = (cnt_gam_w > 0u && sum_abs_gam_w > 0.0)
                    ? (float)(sum_abs_gam_w / (double)cnt_gam_w) : SCAR_MOS_EXPAND_FALLBACK_GAMMA;
                if (!scar_isfinite_f32(init_gam_w) || init_gam_w <= 0.0f) init_gam_w = SCAR_MOS_EXPAND_FALLBACK_GAMMA;
                if (scar_seed_collinear_mos_experts(
                        (float*)(void*)(d_base + DST_DESC(SCAR_LID_FLOW_F_MOS_P(m))->byte_offset),
                        (float*)(void*)(d_base + DST_DESC(SCAR_LID_FLOW_F_MOS_KG(m))->byte_offset),
                        d_base + DST_DESC(SCAR_LID_FLOW_F_MOS_U(m))->byte_offset,
                        d_base + DST_DESC(SCAR_LID_FLOW_F_MOS_A(m))->byte_offset,
                        d_base + DST_DESC(SCAR_LID_FLOW_F_MOS_B(m))->byte_offset,
                        0u, E1, rm, cfg_work.d_world, cfg_work.d_world + db1, df1,
                        scar_mos_scaled_kappa_f32(cfg_work.d_world), init_gam_f, 9001ULL + m * 37ULL) != 0 ||
                    scar_seed_collinear_mos_experts(
                        (float*)(void*)(d_base + DST_DESC(SCAR_LID_FLOW_W_MOS_P(m))->byte_offset),
                        (float*)(void*)(d_base + DST_DESC(SCAR_LID_FLOW_W_MOS_KG(m))->byte_offset),
                        d_base + DST_DESC(SCAR_LID_FLOW_W_MOS_U(m))->byte_offset,
                        d_base + DST_DESC(SCAR_LID_FLOW_W_MOS_A(m))->byte_offset,
                        d_base + DST_DESC(SCAR_LID_FLOW_W_MOS_B(m))->byte_offset,
                        0u, E1, rm, df1, df1 + db1, cfg_work.d_world,
                        scar_mos_scaled_kappa_f32(df1), init_gam_w, 9103ULL + m * 41ULL) != 0) {
                    seed_err = 1;
                }
            }
        }
        /* Interleaved CYCLE_MEM_QKV(m) isometric expansion (tag 1 = existing m < M0; tag 2 = new zero-shock Q==K, V==0) */
        if (!seed_err && dst_cyc_mem != NULL && m > 0u && dst_cyc_mem[m] != 0u) {
            ScarTensorDescV9* dmq  = DST_DESC(SCAR_LID_CYCLE_MEM_QKV_E8(m));
            ScarTensorDescV9* dmqa = rs ? DST_DESC(SCAR_LID_CYCLE_MEM_QKV_TA(m)) : NULL;
            ScarTensorDescV9* dmqb = rs ? DST_DESC(SCAR_LID_CYCLE_MEM_QKV_TB(m)) : NULL;
            if (dst_cyc_mem[m] == 1u) {
                ScarIsoSegMap r_mq[4] = {
                    {0u,             0u,             dk0},
                    {dk0,            dk1,            dk0},
                    {2u * dk0,       2u * dk1,       db0},
                    {2u * dk0 + db0, 2u * dk1 + db1, G0}
                };
                ScarIsoSegMap c_mq[2] = {
                    {0u,  0u,  df0},
                    {df0, df1, dw0}
                };
                scar_expand_e8_ternary_segmented(
                    s_base,
                    SRC_DESC(SCAR_LID_CYCLE_MEM_QKV_E8(m)),
                    rs ? SRC_DESC(SCAR_LID_CYCLE_MEM_QKV_TA(m)) : NULL,
                    rs ? SRC_DESC(SCAR_LID_CYCLE_MEM_QKV_TB(m)) : NULL,
                    d_base, dmq, dmqa, dmqb,
                    r_mq, 4, c_mq, 2
                );
                if (dk1 > dk0 &&
                    scar_seed_expanded_mh_inner_new_heads(
                        d_base + dmq->byte_offset,
                        (uint16_t*)(void*)(d_base + dmq->byte_offset + scar_op_e8_shells_offset(dmq->rows, dmq->cols)),
                        dk0, dk1, df1 + cfg_work.d_world, 7507ULL + m * 83ULL) != 0) {
                    seed_err = 1;
                }
            } else {
                uint32_t out_qkv1 = scar_model_qkv_rows(dk1, db1, G);
                if (scar_seed_collinear_qk_vacuum_v_mem_qkv(
                        d_base, dmq, dmqa, dmqb, out_qkv1, df1 + cfg_work.d_world,
                        dk1, db1, rs, 7603ULL + m * 89ULL) != 0) {
                    seed_err = 1;
                }
            }
        }
    }
    free(r_flow);
    free(dst_cyc_mem);
    if (seed_err) {
        free(d_base);
        free(bld.descs);
        scar_mmap_close(&mv);
        return -1;
    }

    #undef DST_DESC
    #undef SRC_DESC

    for (size_t i = 0u; i < bld.count; ++i) {
        bld.descs[i].tensor_crc32 = scar_crc32_compute(
            d_base + bld.descs[i].byte_offset,
            (size_t)bld.descs[i].byte_len,
            0u
        );
    }
    memcpy(d_base + desc_off, bld.descs, bld.count * sizeof(ScarTensorDescV9));

    ScarFieldHeaderV9 dhdr;
    memset(&dhdr, 0, sizeof(dhdr));
    memcpy(dhdr.magic, SCAR_SFIELD_MAGIC_V10, 8u);
    dhdr.version = SCAR_SFIELD_VERSION_V10;
    dhdr.flags = (shdr.flags & ~((uint32_t)SCAR_SFIELD_FLAG_LEAN_CORE
                               | (uint32_t)SCAR_SFIELD_FLAG_HAS_3D
                               | (uint32_t)SCAR_SFIELD_FLAG_HAS_UVV
                               | (uint32_t)SCAR_SFIELD_FLAG_HAS_MOS
                               | (uint32_t)SCAR_SFIELD_FLAG_MOS_DUAL_CONE))
               | (uint32_t)SCAR_SFIELD_FLAG_CRYSTAL_ONLY
               | (out_is_lean ? (uint32_t)SCAR_SFIELD_FLAG_LEAN_CORE : 0u)
               | ((E1 > 0u && rm > 0u) ? (uint32_t)SCAR_SFIELD_FLAG_HAS_MOS : 0u)
               | ((E1 > 0u && rm > 0u && (shdr.flags & SCAR_SFIELD_FLAG_MOS_DUAL_CONE) != 0u) ? (uint32_t)SCAR_SFIELD_FLAG_MOS_DUAL_CONE : 0u)
               | ((want_p3d && want_p3v) ? (uint32_t)SCAR_SFIELD_FLAG_HAS_3D : 0u);
    dhdr.d_form = (uint16_t)df1;
    dhdr.d_world = (uint16_t)cfg_work.d_world;
    dhdr.d_bus = (uint16_t)db1;
    dhdr.d_key = (uint16_t)dk1;
    dhdr.num_cycles = (uint16_t)M1;
    dhdr.num_subspaces = (uint16_t)G;
    dhdr.vocab_size = (uint16_t)V;
    dhdr.scar_rank = (uint16_t)rs;
    dhdr.num_descriptors = (uint32_t)bld.count;
    dhdr.num_mos_experts = (E1 > 0u && rm > 0u) ? E1 : 0u;
    dhdr.desc_offset = desc_off;
    dhdr.payload_offset = pay_off;
    scar_seal_header64_crc32(d_base, total_bytes, &dhdr, &dhdr.payload_crc32, &dhdr.hdr_crc32);

    free(bld.descs);
    scar_mmap_close(&mv);

    int rc = scar_write_buffer_atomic(out_path, d_base, total_bytes);
    free(d_base);
    return rc;
}

int scar_promote_and_grow_v9_ex(
    const char* in_path,
    const char* out_path,
    uint32_t target_d_form,
    uint32_t target_d_world,
    uint32_t target_d_bus,
    uint32_t target_d_key,
    uint32_t target_cycles,
    uint32_t target_mos_experts,
    uint32_t target_mos_topk,
    int promote_to_titan,
    int enable_3d_override,
    uint32_t target_num_mem_stages
) {
    return scar_expand_or_promote_v9_internal(
        in_path, out_path,
        target_d_form, target_d_world, target_d_bus, target_d_key, target_cycles,
        target_mos_experts, target_mos_topk, promote_to_titan, enable_3d_override, target_num_mem_stages
    );
}

int scar_promote_and_grow_v9(
    const char* in_path,
    const char* out_path,
    uint32_t target_d_form,
    uint32_t target_d_world,
    uint32_t target_d_bus,
    uint32_t target_d_key,
    uint32_t target_cycles,
    uint32_t target_mos_experts,
    uint32_t target_mos_topk,
    int promote_to_titan,
    int enable_3d_override
) {
    return scar_expand_or_promote_v9_internal(
        in_path, out_path,
        target_d_form, target_d_world, target_d_bus, target_d_key, target_cycles,
        target_mos_experts, target_mos_topk, promote_to_titan, enable_3d_override, 0u
    );
}

int scar_expand_model_v9_isometric(
    const char* in_path,
    const char* out_path,
    uint32_t target_d_form,
    uint32_t target_d_world,
    uint32_t target_d_bus,
    uint32_t target_d_key,
    uint32_t target_cycles
) {
    return scar_expand_or_promote_v9_internal(
        in_path, out_path,
        target_d_form, target_d_world, target_d_bus, target_d_key, target_cycles,
        0u, 0u, 0, -1, 0u
    );
}

int scar_promote_lean_to_titan_v9(
    const char* in_lean_path,
    const char* out_titan_path,
    uint32_t target_d_form,
    uint32_t target_d_world,
    uint32_t target_d_bus,
    uint32_t target_d_key,
    uint32_t target_cycles
) {
    return scar_expand_or_promote_v9_internal(
        in_lean_path, out_titan_path,
        target_d_form, target_d_world, target_d_bus, target_d_key, target_cycles,
        0u, 0u, 1, -1, 0u
    );
}

void scar_auto_grow_default_config(ScarAutoGrowConfig* cfg, uint32_t d_model_init, uint32_t total_steps) {
    if (cfg == NULL) return;
    memset(cfg, 0, sizeof(*cfg));

    uint32_t d0 = (d_model_init >= 64u) ? scar_model_align64_dim(d_model_init) : 256u;
    uint32_t steps = (total_steps >= 2u) ? total_steps : 100u;
    uint32_t d1 = (d0 <= (SCAR_MAX_DIM_ALIGN64 / 2u)) ? (2u * d0) : SCAR_MAX_DIM_ALIGN64;

    cfg->d_model_init        = d0;
    cfg->lean_cycles         = 1u;
    cfg->lean_experts        = 4u;
    cfg->lean_topk           = 1u;
    cfg->base_rank           = (d0 >= 256u) ? 8u : 4u;
    cfg->scar_rank           = (d0 >= 256u) ? 8u : 4u;
    cfg->mos_rank            = 4u;
    cfg->enable_proper_time  = 0u;
    cfg->enable_point_3d     = 0;
    cfg->keep_3d_off_in_titan = 0;
    cfg->enable_mos_dual_cone = 0u;
    cfg->enable_p1_mode       = 0u;

    cfg->target_d_world      = d1;
    cfg->target_cycles       = (d1 >= 512u) ? 4u : 3u;
    cfg->target_mos_experts  = 4u * cfg->lean_experts; /* e.g., 4 -> 16 sparse specialists */
    cfg->target_mos_topk     = 2u;
    cfg->titan_vernier_bits  = 8u;
    cfg->titan_fast_rank     = 16u;

    cfg->total_steps          = steps;
    cfg->batch_size           = 32u;   /* Tuned for NVIDIA CUDA 80GB VRAM */
    cfg->seq_len              = 2048u;
    cfg->lr_e8_phase1         = 0.040f;
    cfg->lr_pole_phase1       = 0.030f;
    cfg->lr_e8_phase2         = 0.020f;
    cfg->lr_pole_phase2       = 0.015f;
    cfg->cosine_lr            = 0u;
    cfg->lr_min_scale         = 0.10f;
    uint32_t three_q_steps = (uint32_t)(((uint64_t)steps * 3ULL) / 4ULL);
    uint32_t min_s1 = (steps >= 16u) ? (steps / 4u) : ((steps >= 4u) ? 2u : 1u);
    if (min_s1 >= steps) min_s1 = (steps > 1u) ? (steps - 1u) : 1u;
    uint32_t max_s1 = (three_q_steps > min_s1) ? three_q_steps : min_s1;
    if (max_s1 >= steps) max_s1 = (steps > 1u) ? (steps - 1u) : 1u;
    if (min_s1 > max_s1) min_s1 = max_s1;
    cfg->min_lean_steps       = min_s1;
    cfg->max_lean_steps       = max_s1;
    cfg->check_every          = scar_default_ckpt_every(steps);
    cfg->voronoi_stall_thresh = 0.0025f;
    cfg->min_live_grad_norm   = 1e-3f;
    cfg->plateau_rel_tol      = 0.010f;
    cfg->frontier_scouts      = 2u;
}
