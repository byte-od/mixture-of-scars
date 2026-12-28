/*
 * native/src/c99/scar_container.c
 *
 * 64-Byte Aligned Zero-JSON / Zero-Pickle Binary Containers + Hardware/Table CRC32 + POSIX mmap:
 *   1. scar_crc32_compute (IEEE 802.3 0xEDB88320, ARMv8 CRC32 intrinsics + 256-entry table)
 *   2. scar_mmap_open / scar_mmap_close (MAP_SHARED writable / MAP_PRIVATE read-only)
 *   3. Atomic O_EXCL file writes & 128-hop anti-aliasing POSIX path checks
 *   4. .stel ("SCARTEL1") Parameterized telemetry ring (unbounded num_layers & num_mos_experts)
 *   5. scar_default_config & scar_lean_default_config (shared core engine defaults; v6 & v9 live in scar_v6_codec.c & scar_sfield_v9.c)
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

#include <fcntl.h>
#include "scar_codec_internal.h"
#include <errno.h>
#include <limits.h>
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
 * 6. Canonical Default Engine Configurations (Zero-Dep Pure Initializers)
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
