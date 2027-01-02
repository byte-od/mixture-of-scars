/*
 * native/tools/scar_qw4_serve.c
 *
 * Route 1 PoC (Qwen4-35B-SCache, Paper 2b) Sovereign Native C11 POSIX HTTP/1.1 Server:
 *   - Zero external dependencies (pure C11 POSIX sockets + libscar_{qw4,codec,core} [+ libscar_qw4_metal])
 *   - Localhost 127.0.0.1 default fail-closed binding with strict header/body caps & timeouts
 *   - OpenAI-compatible endpoints:
 *       * GET  /health
 *       * GET  /v1/models
 *       * POST /v1/chat/completions (non-streaming JSON & SSE stream:true)
 *   - Strictly O(1) SCache (delta_bytes == 0) + In-RAM SCARQW4S Prefix Snapshot LRU Cache
 *     for instant (< 30 ms) multi-turn agentic system+tools & prefix restore!
 *   - 100% Post-Transformer Readout: Tsallis-1.5 + Noble-8 QMC + 0xFFFFFFFFu epistemic vacuum
 *     ("finish_reason": "vacuum"; zero Softmax, zero greedy argmax, zero PRNG/Gaussian).
 */

#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif

#include "scar_qw4_tool_common.h"

#include <arpa/inet.h>
#include <ctype.h>
#include <errno.h>
#include <netinet/in.h>
#include <poll.h>
#include <pthread.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <time.h>
#include <unistd.h>

#define SCAR_SERVE_MAX_HEADER_BYTES (16u * 1024u)
#define SCAR_SERVE_DEFAULT_MAX_BODY (4u * 1024u * 1024u)
#define SCAR_SERVE_HARD_MAX_BODY    (64u * 1024u * 1024u)
#define SCAR_SERVE_IO_TIMEOUT_SEC   30

static volatile sig_atomic_t g_serve_stop = 0;

static void serve_sig_handler(int sig) {
    (void)sig;
    g_serve_stop = 1;
}

static void serve_print_usage(void) {
    printf(
        "Usage: scar-qw4-serve --model <model.qw4.scar> --bpe <tok.bpe.scar> [options]\n"
        "       scar-qw4-serve --self-test\n"
        "\n"
        "Options:\n"
        "  --model <path>            SCARQW41 model container (required)\n"
        "  --bpe <path>              SCARBPE1 binary tokenizer (required for HTTP text serving)\n"
        "  --host <ipv4>             Bind IPv4 address (default: 127.0.0.1)\n"
        "  --port <1..65535>         TCP listen port (default: 8080)\n"
        "  --model-name <id>         Advertised /v1/models ID (default: qwen4-35b-scache)\n"
        "  --cache-entries <0..16>   In-RAM SCARQW4S prefix snapshot LRU slots (default: 3)\n"
        "  --cache-mb <0..4096>      In-RAM prefix snapshot cache byte budget in MiB (default: 512)\n"
        "  --allow-remote-admin      Allow non-loopback clients on /v1/scar/* admin endpoints\n"
        "  --max-tokens <1..16384>   Default max_tokens if omitted by client (default: 2048)\n"
        "  --max-body-bytes <N>      Max HTTP request body bytes (default: 4194304)\n"
    );
    scar_qw4_tool_print_common_opts(stdout);
    printf("  -h, --help                Show this help\n");
}

/* ============================================================================
 * 1. Portable Non-Crashing Socket Helpers (Zero SIGPIPE, EINTR Safe)
 * ============================================================================ */

static int serve_is_http_tchar(uint8_t c) {
    if ((c >= '0' && c <= '9') || (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z')) return 1;
    switch (c) {
        case '!': case '#': case '$': case '%': case '&': case '\'': case '*':
        case '+': case '-': case '.': case '^': case '_': case '`': case '|': case '~':
            return 1;
        default:
            return 0;
    }
}

/* Returns 0 when fd is readable, -2 on cumulative deadline timeout, -1 on error/shutdown. */
static int serve_wait_readable(int fd, double deadline_ms) {
    for (;;) {
        if (g_serve_stop) return -1;
        double rem = deadline_ms - scar_monotonic_ms();
        if (rem <= 0.0) return -2;
        int timeout_ms = (rem > 60000.0) ? 60000 : (int)rem;
        if (timeout_ms < 1) timeout_ms = 1;
        struct pollfd pfd;
        pfd.fd = fd;
        pfd.events = POLLIN;
        pfd.revents = 0;
        int pr = poll(&pfd, 1, timeout_ms);
        if (pr < 0) {
            if (errno == EINTR) {
                if (g_serve_stop) return -1;
                continue;
            }
            return -1;
        }
        if (pr == 0) {
            if (scar_monotonic_ms() >= deadline_ms) return -2;
            continue;
        }
        if ((pfd.revents & POLLNVAL) != 0) return -1;
        return 0;
    }
}

static int serve_send_all(int fd, const void* buf, size_t len) {
    const uint8_t* p = (const uint8_t*)buf;
    size_t sent = 0u;
    int send_flags = 0;
#ifdef MSG_NOSIGNAL
    send_flags = MSG_NOSIGNAL;
#endif
    while (sent < len) {
        if (g_serve_stop) return -1;
        ssize_t n = send(fd, p + sent, len - sent, send_flags);
        if (n < 0) {
            if (errno == EINTR) {
                if (g_serve_stop) return -1;
                continue;
            }
            return -1;
        }
        if (n == 0) return -1;
        sent += (size_t)n;
    }
    return 0;
}

static void serve_configure_client_sock(int cfd) {
#ifdef SO_NOSIGPIPE
    int one = 1;
    (void)setsockopt(cfd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
#endif
    struct timeval tv;
    tv.tv_sec  = SCAR_SERVE_IO_TIMEOUT_SEC;
    tv.tv_usec = 0;
    (void)setsockopt(cfd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    (void)setsockopt(cfd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
}

static int serve_send_http_json(int fd, int status_code, const char* status_text, const char* body, size_t body_len) {
    char hdr[512];
    int hlen = snprintf(
        hdr, sizeof(hdr),
        "HTTP/1.1 %d %s\r\n"
        "Content-Type: application/json; charset=utf-8\r\n"
        "Content-Length: %zu\r\n"
        "Connection: close\r\n"
        "\r\n",
        status_code, status_text, body_len);
    if (hlen <= 0 || (size_t)hlen >= sizeof(hdr)) return -1;
    if (serve_send_all(fd, hdr, (size_t)hlen) != 0) return -1;
    if (body_len > 0u && body != NULL) {
        if (serve_send_all(fd, body, body_len) != 0) return -1;
    }
    return 0;
}

static int serve_send_error(int fd, int status_code, const char* status_text, const char* msg) {
    const char* m = (msg != NULL) ? msg : status_text;
    size_t mlen = strlen(m);
    size_t elen = scar_json_escape_bytes((const uint8_t*)m, mlen, NULL, 0u);
    if (elen == SIZE_MAX || elen > 2048u) {
        const char* fb = "{\"error\":{\"message\":\"request error\",\"type\":\"invalid_request_error\"}}";
        return serve_send_http_json(fd, status_code, status_text, fb, strlen(fb));
    }
    char esc[2064];
    (void)scar_json_escape_bytes((const uint8_t*)m, mlen, esc, sizeof(esc));
    char body[2304];
    int blen = snprintf(body, sizeof(body),
                        "{\"error\":{\"message\":\"%s\",\"type\":\"invalid_request_error\"}}", esc);
    if (blen <= 0 || (size_t)blen >= sizeof(body)) return -1;
    return serve_send_http_json(fd, status_code, status_text, body, (size_t)blen);
}

/* ============================================================================
 * 2. Strict Fail-Closed HTTP/1.1 Request Reader (Anti-Smuggling, Anti-NUL)
 * ============================================================================ */

typedef struct {
    char     method[16];
    char     path[256];
    int      has_origin_hdr;
    int      has_sec_fetch_site;
    int      sec_fetch_site_is_none;
    int      has_ct_hdr;
    int      ct_is_json;
    uint8_t* body;
    size_t   body_len;
} ServeHttpReq;

static void serve_http_req_free(ServeHttpReq* r) {
    if (r == NULL) return;
    if (r->body != NULL && r->body_len > 0u) {
        scar_secure_zero_mem(r->body, r->body_len);
    }
    free(r->body);
    memset(r, 0, sizeof(*r));
}

static int serve_parse_content_length_span(const uint8_t* val, size_t vlen, size_t max_body, size_t* out_cl) {
    size_t i = 0u;
    while (i < vlen && (val[i] == ' ' || val[i] == '\t')) i++;
    if (i >= vlen || val[i] < '0' || val[i] > '9') return -1;
    uint64_t acc = 0ULL;
    while (i < vlen && val[i] >= '0' && val[i] <= '9') {
        uint64_t d = (uint64_t)(val[i] - '0');
        if (acc > (UINT64_MAX - d) / 10ULL) return -1;
        acc = acc * 10ULL + d;
        i++;
    }
    while (i < vlen && (val[i] == ' ' || val[i] == '\t')) i++;
    if (i != vlen) return -1;
    if (acc > (uint64_t)max_body) return -2; /* 413 Payload Too Large */
    *out_cl = (size_t)acc;
    return 0;
}

/* Returns 0 on success, or positive HTTP status code (400/408/413/431/500/501) on rejection, or -1 on EOF/IO error.
 * Unconditionally scrubs stack buffer hbuf[0..hgot) via scar_secure_zero_mem on every success and error exit. */
static int serve_read_http_request(int fd, size_t max_body_bytes, ServeHttpReq* out_req) {
    memset(out_req, 0, sizeof(*out_req));
    uint8_t hbuf[SCAR_SERVE_MAX_HEADER_BYTES + 1u];
    size_t hgot = 0u;
    size_t hdr_end = 0u;
    int rc = -1;
    const double deadline_ms = scar_monotonic_ms() + (double)SCAR_SERVE_IO_TIMEOUT_SEC * 1000.0;

    while (hdr_end == 0u) {
        if (hgot >= SCAR_SERVE_MAX_HEADER_BYTES) { rc = 431; goto done; }
        int wrc = serve_wait_readable(fd, deadline_ms);
        if (wrc == -2) { rc = 408; goto done; }
        if (wrc != 0)  { rc = -1;  goto done; }
        ssize_t n = recv(fd, hbuf + hgot, SCAR_SERVE_MAX_HEADER_BYTES - hgot, 0);
        if (n < 0) {
            if (errno == EINTR) {
                if (g_serve_stop) { rc = -1; goto done; }
                continue;
            }
            rc = -1;
            goto done;
        }
        if (n == 0) { rc = -1; goto done; }
        size_t prev = hgot;
        hgot += (size_t)n;
        /* Scan newly arrived region for \r\n\r\n */
        size_t scan_from = (prev >= 3u) ? (prev - 3u) : 0u;
        for (size_t i = scan_from; i + 3u < hgot; ++i) {
            if (hbuf[i] == '\r' && hbuf[i + 1u] == '\n' &&
                hbuf[i + 2u] == '\r' && hbuf[i + 3u] == '\n') {
                hdr_end = i + 4u;
                break;
            }
        }
    }

    /* Reject embedded NUL bytes and bare CR / bare LF (HTTP/1.1 anti-smuggling!) */
    for (size_t i = 0u; i < hdr_end; ++i) {
        if (hbuf[i] == 0u) { rc = 400; goto done; }
        if (hbuf[i] == '\r' && (i + 1u >= hdr_end || hbuf[i + 1u] != '\n')) { rc = 400; goto done; }
        if (hbuf[i] == '\n' && (i == 0u || hbuf[i - 1u] != '\r')) { rc = 400; goto done; }
    }

    /* Parse request line: METHOD SP PATH SP HTTP/1.[01]\r\n */
    size_t line_end = 0u;
    while (line_end + 1u < hdr_end && !(hbuf[line_end] == '\r' && hbuf[line_end + 1u] == '\n')) {
        if (hbuf[line_end] < 0x20u || hbuf[line_end] == 0x7Fu) { rc = 400; goto done; }
        line_end++;
    }
    if (line_end == 0u || line_end + 1u >= hdr_end) { rc = 400; goto done; }

    size_t sp1 = 0u;
    while (sp1 < line_end && hbuf[sp1] != ' ') sp1++;
    if (sp1 == 0u || sp1 >= sizeof(out_req->method) || sp1 >= line_end) { rc = 400; goto done; }
    for (size_t k = 0u; k < sp1; ++k) {
        if (!serve_is_http_tchar(hbuf[k])) { rc = 400; goto done; }
    }
    memcpy(out_req->method, hbuf, sp1);
    out_req->method[sp1] = '\0';

    size_t p0 = sp1 + 1u;
    size_t sp2 = p0;
    while (sp2 < line_end && hbuf[sp2] != ' ') sp2++;
    if (sp2 == p0 || (sp2 - p0) >= sizeof(out_req->path) || sp2 >= line_end) { rc = 400; goto done; }
    memcpy(out_req->path, hbuf + p0, sp2 - p0);
    out_req->path[sp2 - p0] = '\0';
    /* Strip optional query string cleanly */
    char* qm = strchr(out_req->path, '?');
    if (qm != NULL) *qm = '\0';

    size_t v0 = sp2 + 1u;
    size_t vlen = line_end - v0;
    if (vlen != 8u || memcmp(hbuf + v0, "HTTP/1.", 7u) != 0 ||
        (hbuf[v0 + 7u] != '0' && hbuf[v0 + 7u] != '1')) {
        rc = 400;
        goto done;
    }

    /* Parse headers line-by-line (RFC 9110 tchar field-names, zero obs-fold, zero CTLs, zero CL truncation) */
    int seen_cl = 0;
    size_t content_len = 0u;
    int expect_100 = 0;
    size_t pos = line_end + 2u;
    while (pos + 2u <= hdr_end) {
        if (hbuf[pos] == '\r' && hbuf[pos + 1u] == '\n') break;
        size_t eol = pos;
        while (eol + 1u < hdr_end && !(hbuf[eol] == '\r' && hbuf[eol + 1u] == '\n')) eol++;
        if (eol + 1u >= hdr_end) { rc = 400; goto done; }

        size_t colon = pos;
        while (colon < eol && hbuf[colon] != ':') colon++;
        if (colon == pos || colon >= eol) { rc = 400; goto done; }

        /* Strict RFC 9110 tchar validation rejects obs-fold, whitespace before ':', and header smuggling */
        for (size_t k = pos; k < colon; ++k) {
            if (!serve_is_http_tchar(hbuf[k])) { rc = 400; goto done; }
        }
        size_t nlen = colon - pos;
        size_t vstart = colon + 1u;
        size_t v_sz = eol - vstart;
        for (size_t k = 0u; k < v_sz; ++k) {
            uint8_t b = hbuf[vstart + k];
            if ((b < 0x20u && b != '\t') || b == 0x7Fu) { rc = 400; goto done; }
        }

        if (nlen == 14u && strncasecmp((const char*)(hbuf + pos), "Content-Length", 14u) == 0) {
            if (seen_cl) { rc = 400; goto done; } /* Reject duplicate Content-Length smuggling */
            int cl_rc = serve_parse_content_length_span(hbuf + vstart, v_sz, max_body_bytes, &content_len);
            if (cl_rc == -2) { rc = 413; goto done; }
            if (cl_rc != 0)  { rc = 400; goto done; }
            seen_cl = 1;
        } else if (nlen == 17u && strncasecmp((const char*)(hbuf + pos), "Transfer-Encoding", 17u) == 0) {
            rc = 501; /* Reject chunked/TE smuggling cleanly */
            goto done;
        } else if (nlen == 6u && strncasecmp((const char*)(hbuf + pos), "Origin", 6u) == 0) {
            out_req->has_origin_hdr = 1;
        } else if (nlen == 14u && strncasecmp((const char*)(hbuf + pos), "Sec-Fetch-Site", 14u) == 0) {
            if (out_req->has_sec_fetch_site) {
                /* Duplicate Sec-Fetch-Site: treat as non-none (fail-closed 403 on admin) */
                out_req->sec_fetch_site_is_none = 0;
            } else {
                out_req->has_sec_fetch_site = 1;
                size_t vi = 0u, ve = v_sz;
                while (vi < ve && (hbuf[vstart + vi] == ' ' || hbuf[vstart + vi] == '\t')) vi++;
                while (ve > vi && (hbuf[vstart + ve - 1u] == ' ' || hbuf[vstart + ve - 1u] == '\t')) ve--;
                if (ve - vi == 4u && strncasecmp((const char*)(hbuf + vstart + vi), "none", 4u) == 0) {
                    out_req->sec_fetch_site_is_none = 1;
                }
            }
        } else if (nlen == 12u && strncasecmp((const char*)(hbuf + pos), "Content-Type", 12u) == 0) {
            if (out_req->has_ct_hdr) { rc = 400; goto done; } /* Reject duplicate Content-Type smuggling */
            out_req->has_ct_hdr = 1;
            size_t vi = 0u;
            while (vi < v_sz && (hbuf[vstart + vi] == ' ' || hbuf[vstart + vi] == '\t')) vi++;
            if (v_sz - vi >= 16u && strncasecmp((const char*)(hbuf + vstart + vi), "application/json", 16u) == 0) {
                size_t after = vi + 16u;
                while (after < v_sz && (hbuf[vstart + after] == ' ' || hbuf[vstart + after] == '\t')) after++;
                if (after == v_sz || hbuf[vstart + after] == ';') {
                    out_req->ct_is_json = 1;
                }
            }
        } else if (nlen == 6u && strncasecmp((const char*)(hbuf + pos), "Expect", 6u) == 0) {
            size_t vi = 0u;
            while (vi < v_sz && (hbuf[vstart + vi] == ' ' || hbuf[vstart + vi] == '\t')) vi++;
            if (v_sz - vi >= 12u && strncasecmp((const char*)(hbuf + vstart + vi), "100-continue", 12u) == 0) {
                expect_100 = 1;
            }
        }
        pos = eol + 2u;
    }

    if (content_len == 0u) {
        rc = 0;
        goto done;
    }

    size_t already = hgot - hdr_end;
    if (already > content_len) already = content_len;
    if (expect_100 && already < content_len) {
        const char* cont = "HTTP/1.1 100 Continue\r\n\r\n";
        if (serve_send_all(fd, cont, strlen(cont)) != 0) { rc = -1; goto done; }
    }

    out_req->body = (uint8_t*)malloc(content_len + 1u);
    if (out_req->body == NULL) { rc = 500; goto done; }
    if (already > 0u) {
        memcpy(out_req->body, hbuf + hdr_end, already);
    }
    size_t bgot = already;
    out_req->body_len = bgot;
    while (bgot < content_len) {
        int wrc = serve_wait_readable(fd, deadline_ms);
        if (wrc == -2) {
            serve_http_req_free(out_req);
            rc = 408;
            goto done;
        }
        if (wrc != 0) {
            serve_http_req_free(out_req);
            rc = -1;
            goto done;
        }
        ssize_t n = recv(fd, out_req->body + bgot, content_len - bgot, 0);
        if (n < 0) {
            if (errno == EINTR) {
                if (g_serve_stop) {
                    serve_http_req_free(out_req);
                    rc = -1;
                    goto done;
                }
                continue;
            }
            serve_http_req_free(out_req);
            rc = -1;
            goto done;
        }
        if (n == 0) {
            serve_http_req_free(out_req);
            rc = 400;
            goto done;
        }
        bgot += (size_t)n;
        out_req->body_len = bgot;
    }
    out_req->body[content_len] = 0u;
    out_req->body_len          = content_len;
    rc = 0;

done:
    if (hgot > 0u) {
        scar_secure_zero_mem(hbuf, hgot);
    }
    return rc;
}

/* ============================================================================
 * 3. Server Context & Request Handlers
 * ============================================================================ */

typedef struct {
    ScarQw4BackendOps   ops;
    ScarQw4ModelInfo    info;
    const ScarBpeView*  bpe;
    ScarQw4PrefixCache* cache;
    const char*         model_name;
    uint32_t            default_max_tokens;
    size_t              max_body_bytes;
    float               base_inv_temp;
    float               base_vacuum_kappa;
    float               base_anti_loop;
    float               auto_cap_gain;
    uint32_t            think_budget;
    uint32_t            spec_draft;
    ScarQw4TokenDrafter* drafter;
    ScarQw4SpecStats    spec_stats;
    int                 reactive_anti_loop;
    int                 think_cycle_brake;
    uint64_t            init_state_bytes;
    uint64_t            uscar_epoch;
    uint64_t            uscar_drain_mints;
    uint64_t            last_drain_hash;
    uint32_t            last_drain_obs;
    uint64_t            req_counter;
    int                 allow_remote_admin;
    int                 auto_rrr_drain;
} ServeState;

typedef struct {
    int         cfd;
    const char* req_id;
    const char* model_name;
    uint64_t    created_ts;
    int         sent_role;
    int         io_err;
    char*       wire_content;
    size_t      wire_len;
    size_t      wire_cap;
    int         wire_oom;
} ServeSseCtx;

static int serve_sse_send_chunk(int cfd, const char* json, size_t len) {
    if (serve_send_all(cfd, "data: ", 6u) != 0) return -1;
    if (serve_send_all(cfd, json, len) != 0) return -1;
    if (serve_send_all(cfd, "\n\n", 2u) != 0) return -1;
    return 0;
}

static int serve_sse_emit_cb(
    ScarQw4StreamChannel channel,
    const char* utf8_chunk,
    size_t chunk_len,
    void* user_ctx
) {
    ServeSseCtx* sc = (ServeSseCtx*)user_ctx;
    if (sc == NULL || sc->io_err) return -1;
    if (utf8_chunk == NULL || chunk_len == 0u) return 0;
    if (channel == SCAR_QW4_STREAM_CONTENT && !sc->wire_oom) {
        if (chunk_len > SCAR_QW4_AGENT_MAX_STRBUF || sc->wire_len > SCAR_QW4_AGENT_MAX_STRBUF - chunk_len) {
            sc->wire_oom = 1;
        } else {
            size_t need = sc->wire_len + chunk_len + 1u;
            if (need > sc->wire_cap) {
                size_t ncap = (sc->wire_cap == 0u) ? 4096u : (sc->wire_cap * 2u);
                while (ncap < need) ncap *= 2u;
                char* np = (char*)realloc(sc->wire_content, ncap);
                if (np == NULL) {
                    sc->wire_oom = 1;
                } else {
                    sc->wire_content = np;
                    sc->wire_cap = ncap;
                }
            }
            if (!sc->wire_oom && sc->wire_content != NULL) {
                memcpy(sc->wire_content + sc->wire_len, utf8_chunk, chunk_len);
                sc->wire_len += chunk_len;
                sc->wire_content[sc->wire_len] = '\0';
            }
        }
    }
    char* j = NULL;
    size_t jlen = 0u;
    if (scar_qw4_build_sse_chunk_json(
            sc->req_id, sc->model_name, sc->created_ts,
            sc->sent_role ? 0 : 1, channel, utf8_chunk, chunk_len,
            NULL, 0u, NULL, &j, &jlen) != 0) {
        sc->io_err = 1;
        return -1;
    }
    sc->sent_role = 1;
    int rc = serve_sse_send_chunk(sc->cfd, j, jlen);
    free(j);
    if (rc != 0) { sc->io_err = 1; return -1; }
    return 0;
}

static int serve_handle_health(int cfd, ServeState* st) {
    ScarQw4PrefixCacheStats cs;
    memset(&cs, 0, sizeof(cs));
    if (st->cache != NULL) (void)scar_qw4_prefix_cache_get_stats(st->cache, &cs);
    UScarStatsV2 us;
    memset(&us, 0, sizeof(us));
    if (st->info.has_uscar && st->ops.uscar_get_stats != NULL) {
        (void)st->ops.uscar_get_stats(st->ops.ctx, &us);
    }
    uint64_t sb = st->ops.state_bytes(st->ops.ctx);
    int64_t delta_b = (int64_t)sb - (int64_t)st->init_state_bytes;
    char esc_name[256];
    if (scar_json_escape_bytes((const uint8_t*)st->model_name, strlen(st->model_name), esc_name, sizeof(esc_name)) == SIZE_MAX) {
        return serve_send_error(cfd, 500, "Internal Server Error", "model name escape failed");
    }
    char body[2048];
    const char* rprof = scar_qw4_ring_profile_name_from_banks(st->info.num_ring_banks, st->info.ring_banks);
    uint64_t eff_epoch = (st->cache != NULL && cs.uscar_epoch > st->uscar_epoch) ? cs.uscar_epoch : st->uscar_epoch;
    int n = snprintf(
        body, sizeof(body),
        "{\"status\":\"ok\",\"backend\":\"%s\",\"model\":\"%s\","
        "\"d_model\":%u,\"num_layers\":%u,\"vocab_size\":%u,"
        "\"ring_profile\":\"%s\",\"num_ring_banks\":%u,\"ring_fp16\":%s,\"biorth_fp16\":%s,"
        "\"ring_elastic\":%s,\"hier_prune\":%s,\"biorth_buckets\":%u,\"auto_cap_gain\":%.3f,"
        "\"reactive_anti_loop\":%s,\"think_cycle_brake\":%s,\"think_budget\":%u,\"spec_draft\":%u,"
        "\"spec_rounds\":%llu,\"spec_seq_fallback_rounds\":%llu,\"spec_fallback_steps\":%llu,\"spec_drafted\":%llu,\"spec_accepted\":%llu,"
        "\"has_engram\":%s,\"expects_engram\":%s,"
        "\"has_uscar\":%s,\"uscar_epoch\":%llu,"
        "\"uscar_active_cartridges\":%u,\"uscar_capacity\":%u,\"uscar_drain_mints\":%llu,"
        "\"scache_state_bytes\":%llu,\"delta_bytes\":%lld,"
        "\"prefix_cache_entries\":%u,\"prefix_cache_max_entries\":%u,"
        "\"prefix_cache_bytes\":%llu,\"prefix_cache_hits\":%llu,\"prefix_cache_misses\":%llu,"
        "\"disk_cache_entries\":%u,\"disk_cache_max_entries\":%u,"
        "\"disk_cache_bytes\":%llu,\"disk_cache_hits\":%llu}",
        st->ops.backend_name, esc_name,
        st->info.d_model, st->info.num_layers, st->info.vocab_size,
        rprof, st->info.num_ring_banks, st->info.ring_fp16 ? "true" : "false",
        st->info.biorth_fp16 ? "true" : "false",
        st->info.ring_elastic ? "true" : "false", st->info.hier_prune ? "true" : "false",
        st->info.biorth_buckets, (double)st->auto_cap_gain,
        st->reactive_anti_loop ? "true" : "false", st->think_cycle_brake ? "true" : "false",
        st->think_budget, st->spec_draft,
        (unsigned long long)st->spec_stats.spec_rounds,
        (unsigned long long)st->spec_stats.seq_fallback_rounds,
        (unsigned long long)st->spec_stats.fallback_steps,
        (unsigned long long)st->spec_stats.drafted_tokens,
        (unsigned long long)st->spec_stats.accepted_drafts,
        st->info.has_engram ? "true" : "false", st->info.expects_engram ? "true" : "false",
        st->info.has_uscar ? "true" : "false", (unsigned long long)eff_epoch,
        us.active_cartridges, us.capacity, (unsigned long long)st->uscar_drain_mints,
        (unsigned long long)sb, (long long)delta_b,
        cs.active_entries, cs.max_entries,
        (unsigned long long)cs.cur_total_bytes,
        (unsigned long long)cs.hits, (unsigned long long)cs.misses,
        cs.disk_active_entries, cs.disk_max_entries,
        (unsigned long long)cs.disk_cur_bytes, (unsigned long long)cs.disk_hits);
    if (n <= 0 || (size_t)n >= sizeof(body)) return serve_send_error(cfd, 500, "Internal Server Error", "format error");
    return serve_send_http_json(cfd, 200, "OK", body, (size_t)n);
}

static int serve_handle_models(int cfd, ServeState* st) {
    char esc_name[256];
    size_t ml = strlen(st->model_name);
    if (scar_json_escape_bytes((const uint8_t*)st->model_name, ml, esc_name, sizeof(esc_name)) == SIZE_MAX) {
        return serve_send_error(cfd, 500, "Internal Server Error", "model name escape failed");
    }
    char body[640];
    int n = snprintf(
        body, sizeof(body),
        "{\"object\":\"list\",\"data\":[{\"id\":\"%s\",\"object\":\"model\","
        "\"created\":0,\"owned_by\":\"scar-sovereign\"}]}",
        esc_name);
    if (n <= 0 || (size_t)n >= sizeof(body)) return serve_send_error(cfd, 500, "Internal Server Error", "format error");
    return serve_send_http_json(cfd, 200, "OK", body, (size_t)n);
}

static int serve_check_admin_guard(
    int cfd,
    const ServeState* st,
    const ServeHttpReq* hreq,
    int require_json_ct,
    size_t max_admin_body
) {
    if (!st->allow_remote_admin) {
        struct sockaddr_in peer;
        socklen_t plen = sizeof(peer);
        if (getpeername(cfd, (struct sockaddr*)&peer, &plen) != 0 ||
            peer.sin_family != AF_INET ||
            ((ntohl(peer.sin_addr.s_addr) >> 24) & 0xFFu) != 127u) {
            (void)serve_send_error(cfd, 403, "Forbidden", "admin endpoints are restricted to loopback peers");
            return -1;
        }
    }
    if (hreq->has_origin_hdr || (hreq->has_sec_fetch_site && !hreq->sec_fetch_site_is_none)) {
        (void)serve_send_error(cfd, 403, "Forbidden", "cross-origin requests forbidden on admin endpoints");
        return -1;
    }
    if (hreq->body_len > max_admin_body) {
        (void)serve_send_error(cfd, 413, "Payload Too Large", "admin request body exceeds limit");
        return -1;
    }
    if ((require_json_ct || hreq->has_ct_hdr) && !hreq->ct_is_json) {
        (void)serve_send_error(cfd, 415, "Unsupported Media Type", "Content-Type must be application/json");
        return -1;
    }
    return 0;
}

/* Wave D1/2G-2 DRY: Delegate cache purge + epoch bump + state reset to shared scar_qw4_tool_sync_prefix_after_uscar. */
static int serve_sync_after_uscar_mutation(ServeState* st) {
    return scar_qw4_tool_sync_prefix_after_uscar(&st->ops, st->cache, &st->uscar_epoch, 1);
}

static int serve_handle_uscar_wipe(int cfd, ServeState* st, const ServeHttpReq* hreq) {
    if (serve_check_admin_guard(cfd, st, hreq, 1, SCAR_QW4_ADMIN_SMALL_MAX_BODY_BYTES) != 0) return 0;
    if (!st->info.has_uscar) {
        return serve_send_error(cfd, 409, "Conflict", "no .uscar v2 cartridge mounted");
    }
    ScarQw4UscarWipeRequest wreq;
    char err_msg[256];
    err_msg[0] = '\0';
    if (scar_qw4_parse_uscar_wipe_request_json_ex(hreq->body, hreq->body_len, &wreq, err_msg, sizeof(err_msg)) != 0) {
        return serve_send_error(cfd, 400, "Bad Request", err_msg[0] ? err_msg : "invalid wipe request");
    }

    uint64_t pre_fp = (st->ops.uscar_fingerprint != NULL) ? st->ops.uscar_fingerprint(st->ops.ctx) : 0ULL;
    double t0 = scar_monotonic_ms();
    uint32_t wiped_cnt = 0u;
    int persist_err = 0;

    if (wreq.kind == SCAR_QW4_WIPE_TARGET_AUTO_RRR) {
        uint64_t slot_fp = pre_fp;
        for (uint32_t ri = 0u; ri < SCAR_QW4_RRR_DRAIN_RING_HASHES; ++ri) {
            const uint64_t rh = SCAR_QW4_RRR_DRAIN_HASH_BASE + (uint64_t)ri;
            int wrc = st->ops.gdpr_wipe_0x00(st->ops.ctx, rh);
            uint64_t after_fp = (st->ops.uscar_fingerprint != NULL) ? st->ops.uscar_fingerprint(st->ops.ctx) : 0ULL;
            if (wrc == 0) {
                wiped_cnt++;
                slot_fp = after_fp;
            } else if (after_fp == 0ULL || after_fp != slot_fp) {
                /* Fail-closed: RAM pages were zeroed on this slot but msync/persistence failed! */
                persist_err = 1;
                break;
            }
        }
    } else {
        int wrc = st->ops.gdpr_wipe_0x00(st->ops.ctx, wreq.cartridge_hash);
        if (wrc == 0) {
            wiped_cnt = 1u;
        } else {
            uint64_t post_fp = (st->ops.uscar_fingerprint != NULL) ? st->ops.uscar_fingerprint(st->ops.ctx) : 0ULL;
            if (post_fp == 0ULL || post_fp != pre_fp) {
                persist_err = 1;
            }
        }
    }
    double wipe_ms = scar_monotonic_ms() - t0;

    if (persist_err) {
        (void)serve_sync_after_uscar_mutation(st);
        return serve_send_error(cfd, 500, "Internal Server Error",
                                "GDPR wipe mutated in-memory store but persistence failed");
    }
    if (wiped_cnt == 0u) {
        return serve_send_error(cfd, 404, "Not Found",
                                (wreq.kind == SCAR_QW4_WIPE_TARGET_AUTO_RRR)
                                    ? "no active auto-RRR cartridges to wipe"
                                    : "cartridge_hash not found or already wiped");
    }
    if (serve_sync_after_uscar_mutation(st) != 0) {
        return serve_send_error(cfd, 500, "Internal Server Error",
                                "cartridge wiped but cache purge or fingerprint refresh failed");
    }

    uint64_t sb = st->ops.state_bytes(st->ops.ctx);
    int64_t delta_b = (int64_t)sb - (int64_t)st->init_state_bytes;
    char body[384];
    int n = 0;
    if (wreq.kind == SCAR_QW4_WIPE_TARGET_AUTO_RRR) {
        n = snprintf(
            body, sizeof(body),
            "{\"status\":\"wiped\",\"scope\":\"auto_rrr\",\"wiped_count\":%u,"
            "\"wipe_ms\":%.3f,\"uscar_epoch\":%llu,\"delta_bytes\":%lld}",
            wiped_cnt, wipe_ms,
            (unsigned long long)st->uscar_epoch, (long long)delta_b);
    } else {
        n = snprintf(
            body, sizeof(body),
            "{\"status\":\"wiped\",\"cartridge_hash\":\"0x%016llx\","
            "\"wipe_ms\":%.3f,\"uscar_epoch\":%llu,\"delta_bytes\":%lld}",
            (unsigned long long)wreq.cartridge_hash, wipe_ms,
            (unsigned long long)st->uscar_epoch, (long long)delta_b);
    }
    if (n <= 0 || (size_t)n >= sizeof(body)) {
        return serve_send_error(cfd, 500, "Internal Server Error", "format error");
    }
    return serve_send_http_json(cfd, 200, "OK", body, (size_t)n);
}

static int serve_handle_uscar_remember(int cfd, ServeState* st, const ServeHttpReq* hreq) {
    if (serve_check_admin_guard(cfd, st, hreq, 1, SCAR_QW4_USCAR_REMEMBER_MAX_BODY_BYTES) != 0) return 0;
    if (!st->info.has_uscar || st->ops.uscar_remember_tokens == NULL) {
        return serve_send_error(cfd, 409, "Conflict", "no .uscar v2 cartridge mounted");
    }
    if (st->bpe == NULL) {
        return serve_send_error(cfd, 503, "Service Unavailable", "SCARBPE1 tokenizer not loaded (pass --bpe)");
    }

    ScarQw4UscarRememberRequest rreq;
    char err_msg[256];
    err_msg[0] = '\0';
    if (scar_qw4_parse_uscar_remember_request_json(hreq->body, hreq->body_len, &rreq, err_msg, sizeof(err_msg)) != 0) {
        return serve_send_error(cfd, 400, "Bad Request", err_msg[0] ? err_msg : "invalid remember request");
    }

    uint32_t* toks = NULL;
    size_t n_tok = 0u;
    int bpe_rc = scar_bpe_encode_alloc_capped(
        st->bpe, (const uint8_t*)rreq.text, rreq.text_len, SCAR_QW4_USCAR_REMEMBER_MAX_TOKENS, &toks, &n_tok);
    if (bpe_rc != 0) {
        scar_qw4_uscar_remember_request_free(&rreq);
        if (bpe_rc == -2 || bpe_rc == -3) {
            return serve_send_error(cfd, 400, "Bad Request", "'text' token count must be in [1, 1024]");
        }
        return serve_send_error(cfd, 500, "Internal Server Error", "OOM");
    }

    uint64_t pre_fp = (st->ops.uscar_fingerprint != NULL) ? st->ops.uscar_fingerprint(st->ops.ctx) : 0ULL;
    uint32_t n_obs = 0u;
    double t0 = scar_monotonic_ms();
    int mrc = st->ops.uscar_remember_tokens(
        st->ops.ctx, rreq.cartridge_hash, toks, (uint32_t)n_tok,
        rreq.rank, rreq.ridge_lambda, rreq.kappa, &n_obs);
    double mint_ms = scar_monotonic_ms() - t0;
    uint64_t chash = rreq.cartridge_hash;
    free(toks);
    scar_qw4_uscar_remember_request_free(&rreq);

    if (mrc != 0) {
        uint64_t post_fp = (st->ops.uscar_fingerprint != NULL) ? st->ops.uscar_fingerprint(st->ops.ctx) : 0ULL;
        if (post_fp == 0ULL || post_fp != pre_fp) {
            (void)serve_sync_after_uscar_mutation(st);
        }
        return serve_send_error(cfd, 500, "Internal Server Error", "Online RRR cartridge mint failed (store full or I/O error)");
    }
    if (serve_sync_after_uscar_mutation(st) != 0) {
        return serve_send_error(cfd, 500, "Internal Server Error",
                                "cartridge minted but cache purge or fingerprint refresh failed");
    }

    uint64_t sb = st->ops.state_bytes(st->ops.ctx);
    int64_t delta_b = (int64_t)sb - (int64_t)st->init_state_bytes;
    char body[512];
    int n = snprintf(
        body, sizeof(body),
        "{\"status\":\"remembered\",\"cartridge_hash\":\"0x%016llx\","
        "\"tokens\":%zu,\"n_obs\":%u,\"mint_ms\":%.3f,"
        "\"uscar_epoch\":%llu,\"delta_bytes\":%lld}",
        (unsigned long long)chash, n_tok, n_obs, mint_ms,
        (unsigned long long)st->uscar_epoch, (long long)delta_b);
    if (n <= 0 || (size_t)n >= sizeof(body)) {
        return serve_send_error(cfd, 500, "Internal Server Error", "format error");
    }
    return serve_send_http_json(cfd, 200, "OK", body, (size_t)n);
}

static int serve_handle_uscar_stats(int cfd, ServeState* st, const ServeHttpReq* hreq) {
    if (serve_check_admin_guard(cfd, st, hreq, 0, 0u) != 0) return 0;
    if (!st->info.has_uscar || st->ops.uscar_get_stats == NULL) {
        return serve_send_error(cfd, 409, "Conflict", "no .uscar v2 cartridge mounted");
    }
    UScarStatsV2 us;
    if (st->ops.uscar_get_stats(st->ops.ctx, &us) != 0) {
        return serve_send_error(cfd, 500, "Internal Server Error", "failed to inspect .uscar v2 store");
    }
    uint64_t sb = st->ops.state_bytes(st->ops.ctx);
    int64_t delta_b = (int64_t)sb - (int64_t)st->init_state_bytes;
    char body[1024];
    int n = snprintf(
        body, sizeof(body),
        "{\"status\":\"ok\",\"d_world\":%u,\"d_bus\":%u,\"num_buckets\":%u,\"max_leaf_cap\":%u,"
        "\"max_rank\":%u,\"capacity\":%u,\"num_cartridges\":%u,\"active_cartridges\":%u,"
        "\"wiped_cartridges\":%u,\"free_slots\":%u,\"file_bytes\":%llu,"
        "\"state_fp\":\"0x%016llx\",\"uscar_epoch\":%llu,\"uscar_drain_mints\":%llu,"
        "\"last_drain_hash\":\"0x%016llx\",\"last_drain_obs\":%u,\"delta_bytes\":%lld}",
        us.d_world, us.d_bus, us.num_buckets, us.max_leaf_cap,
        us.max_rank, us.capacity, us.num_cartridges, us.active_cartridges,
        us.wiped_cartridges, us.free_slots, (unsigned long long)us.file_bytes,
        (unsigned long long)us.state_fp, (unsigned long long)st->uscar_epoch,
        (unsigned long long)st->uscar_drain_mints,
        (unsigned long long)st->last_drain_hash, st->last_drain_obs, (long long)delta_b);
    if (n <= 0 || (size_t)n >= sizeof(body)) {
        return serve_send_error(cfd, 500, "Internal Server Error", "format error");
    }
    return serve_send_http_json(cfd, 200, "OK", body, (size_t)n);
}

static int serve_handle_cache_clear(int cfd, ServeState* st, const ServeHttpReq* hreq) {
    if (serve_check_admin_guard(cfd, st, hreq, (hreq->body_len > 0u) ? 1 : 0, SCAR_QW4_ADMIN_SMALL_MAX_BODY_BYTES) != 0) return 0;
    if (hreq->body_len > 0u) {
        /* Allow empty JSON object {} only; reject malformed JSON or unexpected fields */
        ScarJsonCursor j = { hreq->body, hreq->body_len, 0u };
        scar_json_skip_ws(&j);
        if (j.pos >= j.len || j.ptr[j.pos] != '{') {
            return serve_send_error(cfd, 400, "Bad Request", "body must be empty or {}");
        }
        j.pos++;
        scar_json_skip_ws(&j);
        if (j.pos >= j.len || j.ptr[j.pos] != '}') {
            return serve_send_error(cfd, 400, "Bad Request", "body must be empty or {}");
        }
        j.pos++;
        scar_json_skip_ws(&j);
        if (j.pos != j.len) {
            return serve_send_error(cfd, 400, "Bad Request", "trailing garbage in body");
        }
    }
    int prc = scar_qw4_prefix_cache_purge(st->cache, 0, 0, 0ULL, 0ULL);
    int rrc = st->ops.reset_state(st->ops.ctx);
    if (prc != 0 || rrc != 0) {
        return serve_send_error(cfd, 500, "Internal Server Error", "cache clear or state reset failed");
    }
    uint64_t sb = st->ops.state_bytes(st->ops.ctx);
    int64_t delta_b = (int64_t)sb - (int64_t)st->init_state_bytes;
    char body[256];
    int n = snprintf(
        body, sizeof(body),
        "{\"status\":\"cleared\",\"uscar_epoch\":%llu,\"delta_bytes\":%lld}",
        (unsigned long long)st->uscar_epoch, (long long)delta_b);
    if (n <= 0 || (size_t)n >= sizeof(body)) {
        return serve_send_error(cfd, 500, "Internal Server Error", "format error");
    }
    return serve_send_http_json(cfd, 200, "OK", body, (size_t)n);
}

static int serve_is_ambiguous_think_prefix(
    const char* raw,
    size_t raw_len,
    int enable_thinking
) {
    if (enable_thinking == 0 || raw == NULL || raw_len == 0u) return 0;
    size_t p = 0u;
    while (p < raw_len && (raw[p] == ' ' || raw[p] == '\t' || raw[p] == '\r' || raw[p] == '\n')) p++;
    const size_t rem = raw_len - p;
    if (rem == 0u) return 1;
    return (rem < (size_t)SCAR_QW4_THINK_OPEN_TAG_LEN &&
            memcmp(raw + p, SCAR_QW4_THINK_OPEN_TAG, rem) == 0) ? 1 : 0;
}

static int serve_check_stop_strings_ex(
    const ScarQw4ChatRequest* req,
    int enable_thinking_eff,
    const char* raw,
    size_t prev_raw_len,
    size_t raw_len,
    size_t* out_trim_len
) {
    if (req->num_stop_strings == 0u) return 0;
    int hit = 0;
    size_t earliest = raw_len;
    const size_t vis_floor  = scar_qw4_visible_stop_scan_floor(raw, raw_len, enable_thinking_eff);
    const size_t prev_floor = (prev_raw_len > 0u)
        ? scar_qw4_visible_stop_scan_floor(raw, prev_raw_len, enable_thinking_eff) : 0u;
    const int disambiguated_non_think = (vis_floor < prev_floor) ? 1 : 0;
    for (uint32_t i = 0u; i < req->num_stop_strings; ++i) {
        const char* s = req->stop_strings[i];
        if (s == NULL) continue;
        size_t sl = strlen(s);
        if (sl == 0u || raw_len < sl) continue;
        const int targets_think =
            (strstr(s, SCAR_QW4_THINK_OPEN_TAG) != NULL ||
             strstr(s, SCAR_QW4_THINK_CLOSE_TAG) != NULL) ? 1 : 0;
        size_t scan_start = (prev_raw_len >= (sl - 1u)) ? (prev_raw_len - (sl - 1u)) : 0u;
        if (!targets_think) {
            if (vis_floor >= raw_len) continue;
            if (disambiguated_non_think) scan_start = 0u;
            if (scan_start < vis_floor) scan_start = vis_floor;
        }
        if (scan_start > raw_len || (raw_len - scan_start) < sl) continue;
        const uint8_t* found = scar_find_bytes(raw + scan_start, raw_len - scan_start, s, sl);
        if (found != NULL) {
            size_t p = (size_t)(found - (const uint8_t*)raw);
            if (!hit || p < earliest) {
                earliest = p;
                hit = 1;
            }
        }
    }
    if (hit) *out_trim_len = earliest;
    return hit;
}

typedef struct {
    const ScarQw4ChatRequest* req;
    uint32_t*                 gen_toks;
    uint32_t                  gen_idx;
    char*                     raw_out;
    size_t                    raw_len;
    size_t                    raw_cap;
    size_t                    stop_hold;
    size_t                    stream_emitted;
    ScarQw4StreamDecoder*     sdec;
    ServeSseCtx*              sse;
    int                       hit_stop_str;
    int                       oom_err;
} ServeGenCbCtx;

/* Single-source ScarQw4ToolEmitTokFn callback for scar_qw4_tool_generate_loop:
 * records token ID, appends BPE bytes, checks stop strings (skipping unclosed <think> for non-think stops),
 * and streams safe bytes over SSE without leaking stop strings. Returns 0=continue, 1=stop string, -1=OOM/IO error. */
static int serve_gen_on_token_cb(
    uint32_t tok,
    const uint8_t* bytes_opt,
    uint32_t len,
    int is_brake_close,
    const ScarQw4StepMetrics* pred_m,
    void* user_ctx
) {
    (void)is_brake_close;
    (void)pred_m;
    ServeGenCbCtx* ctx = (ServeGenCbCtx*)user_ctx;
    if (ctx == NULL) return -1;

    if (ctx->gen_toks != NULL && ctx->gen_idx < ctx->req->max_tokens) {
        ctx->gen_toks[ctx->gen_idx] = tok;
    }
    ctx->gen_idx++;

    const size_t prev_raw_len = ctx->raw_len;
    if (bytes_opt != NULL && len > 0u) {
        if (ctx->raw_len + (size_t)len + 1u > ctx->raw_cap) {
            size_t ncap = ctx->raw_cap * 2u;
            while (ncap < ctx->raw_len + (size_t)len + 1u) ncap *= 2u;
            char* np = (char*)realloc(ctx->raw_out, ncap);
            if (np == NULL) {
                ctx->oom_err = 1;
                ctx->sse->io_err = 1;
                return -1;
            }
            ctx->raw_out = np;
            ctx->raw_cap = ncap;
        }
        memcpy(ctx->raw_out + ctx->raw_len, bytes_opt, len);
        ctx->raw_len += len;
        ctx->raw_out[ctx->raw_len] = '\0';
    }

    size_t trimmed_len = ctx->raw_len;
    if (serve_check_stop_strings_ex(ctx->req, ctx->req->enable_thinking, ctx->raw_out, prev_raw_len, ctx->raw_len, &trimmed_len)) {
        ctx->raw_len = trimmed_len;
        ctx->raw_out[ctx->raw_len] = '\0';
        ctx->hit_stop_str = 1;
        if (ctx->req->stream && ctx->raw_len > ctx->stream_emitted) {
            if (scar_qw4_stream_decoder_feed(
                    ctx->sdec, (const uint8_t*)(ctx->raw_out + ctx->stream_emitted),
                    ctx->raw_len - ctx->stream_emitted, serve_sse_emit_cb, ctx->sse) != 0) {
                ctx->sse->io_err = 1;
            }
            ctx->stream_emitted = ctx->raw_len;
        }
        return 1;
    }

    /* Hold SSE emission while raw is still an ambiguous [ws]* "<think" prefix with active stop strings
     * so retroactive disambiguation from byte 0 can never leak a deferred stop string over SSE. */
    if (ctx->req->stream && ctx->raw_len > ctx->stop_hold &&
        !(ctx->req->num_stop_strings > 0u &&
          serve_is_ambiguous_think_prefix(ctx->raw_out, ctx->raw_len, ctx->req->enable_thinking))) {
        size_t safe_end = ctx->raw_len - ctx->stop_hold;
        if (safe_end > ctx->stream_emitted) {
            if (scar_qw4_stream_decoder_feed(
                    ctx->sdec, (const uint8_t*)(ctx->raw_out + ctx->stream_emitted),
                    safe_end - ctx->stream_emitted, serve_sse_emit_cb, ctx->sse) != 0) {
                ctx->sse->io_err = 1;
                return -1;
            }
            ctx->stream_emitted = safe_end;
        }
    }
    return 0;
}

static int serve_handle_chat_completions(int cfd, ServeState* st, const ServeHttpReq* hreq) {
    if (st->bpe == NULL) {
        return serve_send_error(cfd, 503, "Service Unavailable", "SCARBPE1 tokenizer not loaded (pass --bpe)");
    }

    ScarQw4ChatRequest req;
    char err_msg[256];
    err_msg[0] = '\0';
    if (scar_qw4_parse_chat_request_json(hreq->body, hreq->body_len, st->default_max_tokens,
                                         &req, err_msg, sizeof(err_msg)) != 0) {
        return serve_send_error(cfd, 400, "Bad Request", err_msg[0] ? err_msg : "invalid chat completion request");
    }

    /* Apply optional per-request sovereign readout params (zero argmax; restored after request) */
    float eff_inv_temp = req.has_temperature ? scar_qw4_map_temp_to_tsallis_inv_temp(req.temperature) : st->base_inv_temp;
    float eff_vkappa   = req.has_vacuum_kappa ? req.vacuum_kappa : st->base_vacuum_kappa;
    float eff_aloop    = req.has_anti_loop ? req.anti_loop_pen : st->base_anti_loop;
    if (st->ops.set_readout_params(st->ops.ctx, eff_inv_temp, eff_vkappa, eff_aloop) != 0) {
        scar_qw4_chat_request_free(&req);
        return serve_send_error(cfd, 400, "Bad Request", "invalid readout parameters");
    }

    /* Wave 1B-B: Compile sovereign Tsallis-1.5 Grammar PDA upfront (fail-closed 400 BEFORE prefill!). */
    const int want_grammar = scar_qw4_chat_request_needs_grammar(&req);
    ScarQw4GrammarSampler* grammar = NULL;
    float* logits_buf = NULL;
    if (want_grammar) {
        err_msg[0] = '\0';
        grammar = scar_qw4_grammar_create_for_request(
            &req, st->info.vocab_size, eff_inv_temp, st->auto_cap_gain, eff_vkappa,
            eff_aloop, st->reactive_anti_loop, err_msg, sizeof(err_msg));
        if (grammar == NULL) {
            (void)st->ops.set_readout_params(st->ops.ctx, st->base_inv_temp, st->base_vacuum_kappa, st->base_anti_loop);
            scar_qw4_chat_request_free(&req);
            return serve_send_error(cfd, 400, "Bad Request",
                                    err_msg[0] ? err_msg : "failed to compile response_format / tool_choice grammar");
        }
        size_t lbytes = 0u;
        if (scar_checked_mul_sz((size_t)st->info.vocab_size, sizeof(float), &lbytes) == 0 && lbytes > 0u) {
            logits_buf = (float*)malloc(lbytes);
        }
        if (logits_buf == NULL) {
            scar_qw4_grammar_destroy(grammar);
            (void)st->ops.set_readout_params(st->ops.ctx, st->base_inv_temp, st->base_vacuum_kappa, st->base_anti_loop);
            scar_qw4_chat_request_free(&req);
            return serve_send_error(cfd, 500, "Internal Server Error", "OOM allocating constrained logits buffer");
        }
    }

    ScarQw4PreparedChatPrompt prep;
    const int prep_rc = scar_qw4_tool_prepare_chat_prompt(
        &st->info, st->bpe, &req, (size_t)SCAR_QW4_PREFIX_CACHE_MAX_TOKENS,
        (st->cache != NULL) ? 1 : 0, 0, &prep);
    if (prep_rc != 0) {
        free(logits_buf);
        scar_qw4_grammar_destroy(grammar);
        (void)st->ops.set_readout_params(st->ops.ctx, st->base_inv_temp, st->base_vacuum_kappa, st->base_anti_loop);
        scar_qw4_chat_request_free(&req);
        if (prep_rc == -1) return serve_send_error(cfd, 400, "Bad Request", "failed to format ChatML prompt");
        if (prep_rc == -2) return serve_send_error(cfd, 400, "Bad Request", "prompt tokenization empty or exceeds token cap");
        return serve_send_error(cfd, 500, "Internal Server Error", "failed to prepare prompt tokens/routes");
    }
    ScarQw4RingBankRoles roles            = prep.roles;
    uint32_t*            ptoks            = prep.ptoks;
    size_t               n_tok_sz         = prep.n_toks;
    uint8_t*             route_ids        = prep.route_ids;
    uint32_t*            route_tags       = prep.route_tags;
    uint32_t             sys_prefix_toks  = prep.sys_prefix_toks;
    uint32_t             turn_prefix_toks = prep.turn_prefix_toks;

    const int want_auto_rrr = (st->info.has_uscar && st->auto_rrr_drain && st->ops.uscar_drain_biorth != NULL) ? 1 : 0;
    ScarQw4ToolPrefillRrrCtx pf_rrr;
    memset(&pf_rrr, 0, sizeof(pf_rrr));
    pf_rrr.cache_opt          = st->cache;
    pf_rrr.log_tag_opt        = "[scar-qw4-serve]";
    pf_rrr.io_uscar_epoch_opt = &st->uscar_epoch;
    pf_rrr.io_drain_mints_opt = &st->uscar_drain_mints;
    pf_rrr.out_last_hash_opt  = &st->last_drain_hash;
    pf_rrr.out_last_obs_opt   = &st->last_drain_obs;

    ScarQw4PrefillResult pf;
    if (scar_qw4_cached_prefill_routed_logits_ex(
            &st->ops, st->cache, ptoks, route_ids, route_tags, (uint32_t)n_tok_sz,
            sys_prefix_toks, turn_prefix_toks,
            want_auto_rrr ? SCAR_QW4_AUTO_RRR_PREFILL_STRIDE : 0u,
            want_auto_rrr ? scar_qw4_tool_prefill_rrr_hook : NULL,
            want_auto_rrr ? &pf_rrr : NULL,
            logits_buf,
            &pf) != 0) {
        free(logits_buf);
        scar_qw4_grammar_destroy(grammar);
        scar_qw4_tool_prepared_chat_prompt_free(&prep);
        (void)st->ops.set_readout_params(st->ops.ctx, st->base_inv_temp, st->base_vacuum_kappa, st->base_anti_loop);
        scar_qw4_chat_request_free(&req);
        return serve_send_error(cfd, 500, "Internal Server Error", "engine prefill failed");
    }

    char req_id[48];
    uint64_t rnum = ++st->req_counter;
    uint64_t now_ts = (uint64_t)time(NULL);
    (void)snprintf(req_id, sizeof(req_id), "chatcmpl-scar-%llu", (unsigned long long)rnum);

    ServeSseCtx sse;
    memset(&sse, 0, sizeof(sse));
    ScarQw4StreamDecoder sdec;
    const int ignore_tc = (req.tool_choice_mode == SCAR_QW4_TOOL_CHOICE_NONE ||
                           req.response_format_mode != SCAR_QW4_RESP_FMT_TEXT) ? 1 : 0;
    scar_qw4_stream_decoder_init_ex(&sdec, 0, ignore_tc);
    ScarQw4LiveThinkRouter think_rt;
    scar_qw4_live_think_router_init(&think_rt, &roles, req.enable_thinking);
    const uint32_t eff_think_budget = scar_qw4_effective_think_budget(st->think_budget, req.max_tokens);
    scar_qw4_live_think_router_configure_brake(&think_rt, eff_think_budget, st->think_cycle_brake, req.enable_thinking);

    if (req.stream) {
        const char* sse_hdr =
            "HTTP/1.1 200 OK\r\n"
            "Content-Type: text/event-stream; charset=utf-8\r\n"
            "Cache-Control: no-cache\r\n"
            "Connection: close\r\n"
            "\r\n";
        if (serve_send_all(cfd, sse_hdr, strlen(sse_hdr)) != 0) {
            free(logits_buf);
            scar_qw4_grammar_destroy(grammar);
            scar_qw4_tool_prepared_chat_prompt_free(&prep);
            (void)st->ops.set_readout_params(st->ops.ctx, st->base_inv_temp, st->base_vacuum_kappa, st->base_anti_loop);
            scar_qw4_chat_request_free(&req);
            return -1;
        }
        sse.cfd        = cfd;
        sse.req_id     = req_id;
        sse.model_name = st->model_name;
        sse.created_ts = now_ts;
    }

    size_t raw_cap = 4096u;
    char*  raw_init = (char*)malloc(raw_cap);
    if (raw_init == NULL) {
        free(logits_buf);
        scar_qw4_grammar_destroy(grammar);
        scar_qw4_tool_prepared_chat_prompt_free(&prep);
        (void)st->ops.set_readout_params(st->ops.ctx, st->base_inv_temp, st->base_vacuum_kappa, st->base_anti_loop);
        scar_qw4_chat_request_free(&req);
        return req.stream ? -1 : serve_send_error(cfd, 500, "Internal Server Error", "OOM");
    }
    raw_init[0] = '\0';

    uint32_t* gen_toks = (st->cache != NULL && req.max_tokens > 0u)
        ? (uint32_t*)malloc((size_t)req.max_tokens * sizeof(uint32_t))
        : NULL;

    size_t max_stop_len = 0u;
    for (uint32_t si = 0u; si < req.num_stop_strings; ++si) {
        if (req.stop_strings[si] != NULL) {
            size_t sl = strlen(req.stop_strings[si]);
            if (sl > max_stop_len) max_stop_len = sl;
        }
    }
    if (st->drafter != NULL && st->spec_draft > 0u && !want_grammar) {
        scar_qw4_token_drafter_reset(st->drafter);
        scar_qw4_token_drafter_push_batch(st->drafter, ptoks, n_tok_sz);
    }

    ServeGenCbCtx cb_ctx;
    memset(&cb_ctx, 0, sizeof(cb_ctx));
    cb_ctx.req          = &req;
    cb_ctx.gen_toks     = gen_toks;
    cb_ctx.raw_out      = raw_init;
    cb_ctx.raw_cap      = raw_cap;
    cb_ctx.stop_hold    = (max_stop_len > 1u) ? (max_stop_len - 1u) : 0u;
    cb_ctx.sdec         = &sdec;
    cb_ctx.sse          = &sse;

    ScarQw4ToolGenParams gp;
    memset(&gp, 0, sizeof(gp));
    gp.ops            = &st->ops;
    gp.bpe_opt        = st->bpe;
    gp.think_rt       = &think_rt;
    gp.drafter_opt    = want_grammar ? NULL : st->drafter;
    gp.grammar_opt    = grammar;
    gp.logits_buf_opt = logits_buf;
    gp.vocab_size          = st->info.vocab_size;
    gp.has_last_prompt_tok = (prep.n_toks > 0u && prep.ptoks != NULL) ? 1 : 0;
    gp.last_prompt_tok     = (prep.n_toks > 0u && prep.ptoks != NULL) ? prep.ptoks[prep.n_toks - 1u] : 0u;
    gp.max_tokens          = req.max_tokens;
    gp.spec_draft     = want_grammar ? 0u : st->spec_draft;
    gp.init_metrics   = pf.last_metrics;
    gp.stop_flag_opt  = &g_serve_stop;
    gp.on_token       = serve_gen_on_token_cb;
    gp.user_ctx       = &cb_ctx;

    ScarQw4ToolGenStats gst;
    const int gen_rc = scar_qw4_tool_generate_loop(&gp, &gst);
    free(logits_buf);
    logits_buf = NULL;
    scar_qw4_grammar_destroy(grammar);
    grammar = NULL;

    /* Unconditionally merge per-turn speculative decode telemetry into server /health counters. */
    st->spec_stats.spec_rounds         += gst.spec_stats.spec_rounds;
    st->spec_stats.fallback_steps      += gst.spec_stats.fallback_steps;
    st->spec_stats.drafted_tokens      += gst.spec_stats.drafted_tokens;
    st->spec_stats.accepted_drafts     += gst.spec_stats.accepted_drafts;
    st->spec_stats.seq_fallback_rounds += gst.spec_stats.seq_fallback_rounds;

    const ScarQw4StepMetrics m  = gst.last_metrics;
    const uint64_t total_uscar_hits = pf.total_uscar_hits + gst.total_uscar_hits;
    const uint32_t gen_tokens   = gst.gen_tokens;
    const uint32_t stepped_gen  = gst.stepped_gen;
    char* const    raw_out      = cb_ctx.raw_out;
    size_t         raw_len      = cb_ctx.raw_len;
    const int      hit_stop_str = cb_ctx.hit_stop_str;
    const int      oom_err      = cb_ctx.oom_err;
    const int      step_err     = (gen_rc == -1) ? 1 : 0;

    const char* finish_reason = "length";
    if (gst.vacuum_hit != 0u) {
        finish_reason = "vacuum";
    } else if (gst.stop_token_hit != 0u || hit_stop_str != 0) {
        finish_reason = "stop";
    }

    const double dec_ms  = gst.decode_ms;
    const double dec_tps = (gen_tokens > 0u && dec_ms > 0.0) ? ((double)gen_tokens * 1000.0 / dec_ms) : 0.0;

    (void)st->ops.set_readout_params(st->ops.ctx, st->base_inv_temp, st->base_vacuum_kappa, st->base_anti_loop);

    if (g_serve_stop) {
        free(sse.wire_content);
        free(gen_toks);
        scar_qw4_tool_prepared_chat_prompt_free(&prep);
        free(raw_out);
        scar_qw4_chat_request_free(&req);
        return -1;
    }
    if (oom_err || step_err) {
        if (step_err && st->ops.reset_state != NULL) (void)st->ops.reset_state(st->ops.ctx);
        free(sse.wire_content);
        free(gen_toks);
        scar_qw4_tool_prepared_chat_prompt_free(&prep);
        free(raw_out);
        scar_qw4_chat_request_free(&req);
        return req.stream ? -1 : serve_send_error(
            cfd, 500, "Internal Server Error",
            oom_err ? "OOM during generation" : "engine step failed");
    }

    /* If generation ended while raw was still an ambiguous pre-<think> prefix, it parses as visible content:
     * run one final non-deferred stop-string check so truncated prefixes enforce stop strings identically. */
    if (!hit_stop_str && req.num_stop_strings > 0u &&
        serve_is_ambiguous_think_prefix(raw_out, raw_len, req.enable_thinking)) {
        size_t eof_trim = raw_len;
        if (serve_check_stop_strings_ex(&req, 0, raw_out, 0u, raw_len, &eof_trim)) {
            raw_len = eof_trim;
            raw_out[raw_len] = '\0';
            if (strcmp(finish_reason, "vacuum") != 0) finish_reason = "stop";
        }
    }

    if (req.stream && !sse.io_err && raw_len > cb_ctx.stream_emitted) {
        if (scar_qw4_stream_decoder_feed(
                &sdec, (const uint8_t*)(raw_out + cb_ctx.stream_emitted),
                raw_len - cb_ctx.stream_emitted, serve_sse_emit_cb, &sse) != 0) {
            sse.io_err = 1;
        }
    }

    ScarQw4ParsedOutput parsed;
    int allow_tc = (req.tool_choice_mode != SCAR_QW4_TOOL_CHOICE_NONE &&
                    req.response_format_mode == SCAR_QW4_RESP_FMT_TEXT) ? 1 : 0;
    if (scar_qw4_parse_assistant_output_opts(raw_out, raw_len, req.tools_raw_json, allow_tc, &parsed) != 0) {
        free(sse.wire_content);
        free(gen_toks);
        scar_qw4_tool_prepared_chat_prompt_free(&prep);
        free(raw_out);
        scar_qw4_chat_request_free(&req);
        return req.stream ? -1 : serve_send_error(cfd, 500, "Internal Server Error", "output parse failed");
    }
    free(raw_out);

    /* Stamp monotonic globally unique tool_call.id across multi-turn sessions (OOM-safe before freeing old id) */
    for (uint32_t ti = 0u; ti < parsed.num_tool_calls && parsed.tool_calls != NULL; ++ti) {
        char id_buf[64];
        int id_n = snprintf(id_buf, sizeof(id_buf), "call_scar_%llu_%u",
                            (unsigned long long)rnum, (unsigned)ti);
        if (id_n > 0 && (size_t)id_n < sizeof(id_buf)) {
            char* new_id = (char*)malloc((size_t)id_n + 1u);
            if (new_id != NULL) {
                memcpy(new_id, id_buf, (size_t)id_n + 1u);
                free(parsed.tool_calls[ti].id);
                parsed.tool_calls[ti].id = new_id;
            }
        }
    }

    if (strcmp(finish_reason, "vacuum") != 0 && allow_tc && parsed.num_tool_calls > 0u) {
        finish_reason = "tool_calls";
    }

    ScarQw4UsageMetrics um;
    memset(&um, 0, sizeof(um));
    um.prompt_tokens        = pf.prompt_tokens;
    um.cached_prefix_tokens = pf.cached_prefix_tokens;
    um.completion_tokens    = gen_tokens;
    um.restore_ms           = pf.restore_ms;
    um.prefill_ms           = pf.prefill_ms;
    um.decode_tps           = dec_tps;
    um.scache_state_bytes   = m.state_bytes;
    um.delta_bytes          = m.delta_bytes;
    um.uscar_hits           = total_uscar_hits;

    int rc = 0;
    if (req.stream) {
        if (!sse.io_err) {
            (void)scar_qw4_stream_decoder_finish(&sdec, serve_sse_emit_cb, &sse);
            /* Zero-duplication SSE fallback for truncated/malformed <tool_call> (preserving vacuum precedence) */
            if (!sse.io_err && !sse.wire_oom &&
                !(strcmp(finish_reason, "vacuum") == 0 && gen_tokens == 0u) &&
                parsed.content != NULL && parsed.content_len > sse.wire_len &&
                (sse.wire_len == 0u || memcmp(parsed.content, sse.wire_content, sse.wire_len) == 0)) {
                if (serve_sse_emit_cb(SCAR_QW4_STREAM_CONTENT,
                                      parsed.content + sse.wire_len,
                                      parsed.content_len - sse.wire_len, &sse) != 0) {
                    sse.io_err = 1;
                }
            }
            /* Standard OpenAI SSE: emit delta.tool_calls with finish_reason=null BEFORE terminal finish_reason chunk */
            if (!sse.io_err && parsed.num_tool_calls > 0u && parsed.tool_calls != NULL) {
                char* tc_j = NULL;
                size_t tc_len = 0u;
                if (scar_qw4_build_sse_chunk_json(
                        req_id, st->model_name, now_ts,
                        sse.sent_role ? 0 : 1, SCAR_QW4_STREAM_CONTENT,
                        NULL, 0u,
                        parsed.tool_calls, parsed.num_tool_calls,
                        NULL, &tc_j, &tc_len) == 0) {
                    rc = serve_sse_send_chunk(cfd, tc_j, tc_len);
                    free(tc_j);
                    if (rc == 0) sse.sent_role = 1;
                } else {
                    rc = -1;
                }
            }
            if (rc == 0 && !sse.io_err) {
                char* final_j = NULL;
                size_t final_len = 0u;
                if (scar_qw4_build_sse_chunk_json(
                        req_id, st->model_name, now_ts,
                        sse.sent_role ? 0 : 1, SCAR_QW4_STREAM_CONTENT,
                        NULL, 0u, NULL, 0u,
                        finish_reason, &final_j, &final_len) == 0) {
                    rc = serve_sse_send_chunk(cfd, final_j, final_len);
                    free(final_j);
                } else {
                    rc = -1;
                }
            } else {
                rc = -1;
            }
            if (rc == 0 && req.stream_include_usage) {
                char* usage_j = NULL;
                size_t usage_len = 0u;
                if (scar_qw4_build_sse_usage_chunk_json(
                        req_id, st->model_name, now_ts, &um, &usage_j, &usage_len) == 0) {
                    rc = serve_sse_send_chunk(cfd, usage_j, usage_len);
                    free(usage_j);
                } else {
                    rc = -1;
                }
            }
            if (rc == 0) rc = serve_send_all(cfd, "data: [DONE]\n\n", 14u);
        } else {
            rc = -1;
        }
    } else {
        char* resp_json = NULL;
        size_t resp_len = 0u;
        if (scar_qw4_build_chat_response_json_ex(
                req_id, st->model_name, now_ts, &parsed, finish_reason, &um,
                &resp_json, &resp_len) != 0) {
            rc = serve_send_error(cfd, 500, "Internal Server Error", "response serialize failed");
        } else {
            rc = serve_send_http_json(cfd, 200, "OK", resp_json, resp_len);
            free(resp_json);
        }
    }

    /* Wave 1A: Deliver immediate EOF to HTTP/SSE client BEFORE post-turn reconciliation (0.0 ms client latency!) */
    if (rc == 0) {
        (void)shutdown(cfd, SHUT_WR);
    }

    /* Wave 1A / 2D-1 / 2J-3 / 2K-1 / S1 / U1: Capture exact turn-closed post-generation snapshot,
     * reusing pf_rrr inside pre_capture_hook_opt right BEFORE qw4_cache_capture_snapshot so Regime B
     * can always restore turn_prefix_toks first (preserving PrefixCache HITs under --auto-rrr --ring-profile think!).
     * If capture is skipped/ineligible (cap_rc >= 0) before running the hook, fall back to the same single-source hook. */
    pf_rrr.ran    = 0;
    pf_rrr.minted = 0;

    int cap_rc = 0;
    if (rc == 0 && st->cache != NULL && !g_serve_stop &&
        !sse.io_err && !(req.stream && sse.wire_oom) && gen_tokens > 0u && turn_prefix_toks > 0u &&
        strcmp(finish_reason, "vacuum") != 0 && gen_toks != NULL) {
        const char* cap_content = req.stream ? sse.wire_content : parsed.content;
        size_t      cap_len     = req.stream ? sse.wire_len     : parsed.content_len;
        cap_rc = scar_qw4_cache_capture_post_turn_routed(
            &st->ops, st->cache, st->bpe, ptoks, route_ids, route_tags, (uint32_t)n_tok_sz, turn_prefix_toks,
            gen_toks, gen_tokens, stepped_gen,
            (int)(think_rt.live_think_touched != 0u || think_rt.think_brake_fired != 0u),
            req.enable_thinking,
            cap_content, cap_len, parsed.tool_calls, parsed.num_tool_calls,
            want_auto_rrr ? scar_qw4_tool_prefill_rrr_hook : NULL,
            want_auto_rrr ? &pf_rrr : NULL);
    }
    if (want_auto_rrr && !pf_rrr.ran && cap_rc >= 0 && rc == 0 && !g_serve_stop) {
        (void)scar_qw4_tool_prefill_rrr_hook(&st->ops, (uint32_t)n_tok_sz, &pf_rrr);
    }
    if (pf_rrr.minted && cap_rc <= 0 && st->ops.reset_state != NULL) {
        (void)st->ops.reset_state(st->ops.ctx);
    }

    free(sse.wire_content);
    free(gen_toks);
    scar_qw4_tool_prepared_chat_prompt_free(&prep);
    scar_qw4_parsed_output_free(&parsed);
    scar_qw4_chat_request_free(&req);
    return rc;
}

static void serve_handle_client(int cfd, ServeState* st) {
    serve_configure_client_sock(cfd);
    ServeHttpReq hreq;
    int rrc = serve_read_http_request(cfd, st->max_body_bytes, &hreq);
    if (rrc > 0) {
        if (rrc == 408)      (void)serve_send_error(cfd, 408, "Request Timeout", "request timed out");
        else if (rrc == 413) (void)serve_send_error(cfd, 413, "Payload Too Large", "request body exceeds max_body_bytes");
        else if (rrc == 431) (void)serve_send_error(cfd, 431, "Request Header Fields Too Large", "headers exceed 16 KiB");
        else if (rrc == 500) (void)serve_send_error(cfd, 500, "Internal Server Error", "out of memory");
        else if (rrc == 501) (void)serve_send_error(cfd, 501, "Not Implemented", "Transfer-Encoding not supported");
        else                 (void)serve_send_error(cfd, 400, "Bad Request", "malformed HTTP/1.1 request");
        return;
    }
    if (rrc < 0) return;

    if (strcmp(hreq.method, "GET") == 0 && strcmp(hreq.path, "/health") == 0) {
        (void)serve_handle_health(cfd, st);
    } else if (strcmp(hreq.method, "GET") == 0 && strcmp(hreq.path, "/v1/models") == 0) {
        (void)serve_handle_models(cfd, st);
    } else if (strcmp(hreq.method, "POST") == 0 && strcmp(hreq.path, "/v1/chat/completions") == 0) {
        (void)serve_handle_chat_completions(cfd, st, &hreq);
    } else if (strcmp(hreq.path, "/v1/scar/uscar/wipe") == 0) {
        if (strcmp(hreq.method, "POST") != 0) {
            (void)serve_send_error(cfd, 405, "Method Not Allowed", "use POST for /v1/scar/uscar/wipe");
        } else {
            (void)serve_handle_uscar_wipe(cfd, st, &hreq);
        }
    } else if (strcmp(hreq.path, "/v1/scar/uscar/remember") == 0) {
        if (strcmp(hreq.method, "POST") != 0) {
            (void)serve_send_error(cfd, 405, "Method Not Allowed", "use POST for /v1/scar/uscar/remember");
        } else {
            (void)serve_handle_uscar_remember(cfd, st, &hreq);
        }
    } else if (strcmp(hreq.path, "/v1/scar/uscar/stats") == 0) {
        if (strcmp(hreq.method, "GET") != 0) {
            (void)serve_send_error(cfd, 405, "Method Not Allowed", "use GET for /v1/scar/uscar/stats");
        } else {
            (void)serve_handle_uscar_stats(cfd, st, &hreq);
        }
    } else if (strcmp(hreq.path, "/v1/scar/cache/clear") == 0) {
        if (strcmp(hreq.method, "POST") != 0) {
            (void)serve_send_error(cfd, 405, "Method Not Allowed", "use POST for /v1/scar/cache/clear");
        } else {
            (void)serve_handle_cache_clear(cfd, st, &hreq);
        }
    } else if (strcmp(hreq.method, "OPTIONS") == 0) {
        const char* opt_resp =
            "HTTP/1.1 204 No Content\r\n"
            "Allow: GET, POST, OPTIONS\r\n"
            "Connection: close\r\n\r\n";
        (void)serve_send_all(cfd, opt_resp, strlen(opt_resp));
    } else {
        (void)serve_send_error(cfd, 404, "Not Found", "unknown endpoint");
    }
    serve_http_req_free(&hreq);
}

/* ============================================================================
 * 4. Loopback pthread Self-Test (Zero fork(), Zero sleep(), Ephemeral Port 0)
 * ============================================================================ */

typedef struct {
    uint16_t            port;
    int                 phase;
    int                 passed;
    volatile sig_atomic_t done;
} ServeSelfTestClientArg;

static int st_http_roundtrip(uint16_t port, const char* raw_req, char* out_resp, size_t out_cap) {
    int fd = socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) return -1;
    serve_configure_client_sock(fd);
    struct sockaddr_in sa;
    memset(&sa, 0, sizeof(sa));
    sa.sin_family = AF_INET;
    sa.sin_port   = htons(port);
    if (inet_pton(AF_INET, "127.0.0.1", &sa.sin_addr) != 1 ||
        connect(fd, (struct sockaddr*)&sa, sizeof(sa)) != 0) {
        close(fd);
        return -1;
    }
    if (serve_send_all(fd, raw_req, strlen(raw_req)) != 0) {
        close(fd);
        return -1;
    }
    size_t got = 0u;
    while (got + 1u < out_cap) {
        ssize_t n = recv(fd, out_resp + got, out_cap - 1u - got, 0);
        if (n < 0) {
            if (errno == EINTR) continue;
            break;
        }
        if (n == 0) break;
        got += (size_t)n;
    }
    out_resp[got] = '\0';
    close(fd);
    return (got > 0u) ? 0 : -1;
}

static void* serve_selftest_client_thread(void* arg) {
    ServeSelfTestClientArg* ca = (ServeSelfTestClientArg*)arg;
    char resp[16384];
    ca->passed = 0;

    if (ca->phase == 4) {
        /* Phase 4 (Wave 2D-1): --ring-profile agent (K=3 [Ctx, Tool, Think]) + routed prefill + SCARQW4P v2 */
        if (st_http_roundtrip(ca->port, "GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n", resp, sizeof(resp)) != 0 ||
            strstr(resp, "200 OK") == NULL ||
            strstr(resp, "\"ring_profile\":\"agent\"") == NULL ||
            strstr(resp, "\"num_ring_banks\":3") == NULL ||
            strstr(resp, "\"delta_bytes\":0") == NULL) {
            fprintf(stderr, "scar-qw4-serve --self-test: Phase 4 agent /health failed: %s\n", resp);
            ca->done = 1;
            return NULL;
        }
        const char* ag_b1 =
            "{\"messages\":[{\"role\":\"system\",\"content\":\"Agent K3.\"},"
            "{\"role\":\"user\",\"content\":\"Read foo.c\"},"
            "{\"role\":\"assistant\",\"content\":null,\"tool_calls\":[{\"id\":\"c1\",\"type\":\"function\","
            "\"function\":{\"name\":\"read_file\",\"arguments\":\"{\\\"path\\\":\\\"foo.c\\\"}\"}}]},"
            "{\"role\":\"tool\",\"content\":\"int alpha = 7;\"}],"
            "\"max_tokens\":4,\"stream\":false,\"enable_thinking\":true}";
        char req_a1[1536];
        (void)snprintf(req_a1, sizeof(req_a1),
                       "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n"
                       "Content-Type: application/json\r\nContent-Length: %zu\r\n\r\n%s",
                       strlen(ag_b1), ag_b1);
        if (st_http_roundtrip(ca->port, req_a1, resp, sizeof(resp)) != 0 ||
            strstr(resp, "200 OK") == NULL || strstr(resp, "\"delta_bytes\":0") == NULL) {
            fprintf(stderr, "scar-qw4-serve --self-test: Phase 4 agent turn 1 failed: %s\n", resp);
            ca->done = 1;
            return NULL;
        }
        const char* ag_b2 =
            "{\"messages\":[{\"role\":\"system\",\"content\":\"Agent K3.\"},"
            "{\"role\":\"user\",\"content\":\"Read foo.c\"},"
            "{\"role\":\"assistant\",\"content\":null,\"tool_calls\":[{\"id\":\"c1\",\"type\":\"function\","
            "\"function\":{\"name\":\"read_file\",\"arguments\":\"{\\\"path\\\":\\\"foo.c\\\"}\"}}]},"
            "{\"role\":\"tool\",\"content\":\"int alpha = 7;\"},"
            "{\"role\":\"user\",\"content\":\"Summarize.\"}],"
            "\"max_tokens\":4,\"stream\":true,\"enable_thinking\":true}";
        char req_a2[1536];
        (void)snprintf(req_a2, sizeof(req_a2),
                       "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n"
                       "Content-Type: application/json\r\nContent-Length: %zu\r\n\r\n%s",
                       strlen(ag_b2), ag_b2);
        if (st_http_roundtrip(ca->port, req_a2, resp, sizeof(resp)) != 0 ||
            strstr(resp, "text/event-stream") == NULL || strstr(resp, "data: [DONE]") == NULL) {
            fprintf(stderr, "scar-qw4-serve --self-test: Phase 4 agent turn 2 SSE failed: %s\n", resp);
            ca->done = 1;
            return NULL;
        }
        if (st_http_roundtrip(ca->port, "GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n", resp, sizeof(resp)) != 0 ||
            strstr(resp, "\"prefix_cache_hits\":1") == NULL ||
            strstr(resp, "\"disk_cache_entries\":0") != NULL) {
            fprintf(stderr, "scar-qw4-serve --self-test: Phase 4 expected RAM hit + persisted SCARQW4P v2: %s\n", resp);
            ca->done = 1;
            return NULL;
        }
        ca->passed = 1;
        ca->done = 1;
        return NULL;
    }

    if (ca->phase == 5) {
        /* Phase 5 (Wave 2D-1): Warm-restart SCARQW4P v2 disk hit on --ring-profile agent (K=3) */
        const char* ag_warm =
            "{\"messages\":[{\"role\":\"system\",\"content\":\"Agent K3.\"},"
            "{\"role\":\"user\",\"content\":\"Read foo.c\"},"
            "{\"role\":\"assistant\",\"content\":null,\"tool_calls\":[{\"id\":\"c1\",\"type\":\"function\","
            "\"function\":{\"name\":\"read_file\",\"arguments\":\"{\\\"path\\\":\\\"foo.c\\\"}\"}}]},"
            "{\"role\":\"tool\",\"content\":\"int alpha = 7;\"},"
            "{\"role\":\"user\",\"content\":\"Post-restart K3\"}],"
            "\"max_tokens\":4,\"stream\":false,\"enable_thinking\":true}";
        char req_aw[1536];
        (void)snprintf(req_aw, sizeof(req_aw),
                       "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n"
                       "Content-Type: application/json\r\nContent-Length: %zu\r\n\r\n%s",
                       strlen(ag_warm), ag_warm);
        if (st_http_roundtrip(ca->port, req_aw, resp, sizeof(resp)) != 0 ||
            strstr(resp, "200 OK") == NULL || strstr(resp, "\"cached_prefix_tokens\":0") != NULL ||
            strstr(resp, "\"delta_bytes\":0") == NULL) {
            fprintf(stderr, "scar-qw4-serve --self-test: Phase 5 agent SCARQW4P v2 warm hit failed: %s\n", resp);
            ca->done = 1;
            return NULL;
        }
        if (st_http_roundtrip(ca->port, "GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n", resp, sizeof(resp)) != 0 ||
            strstr(resp, "\"disk_cache_hits\":1") == NULL ||
            strstr(resp, "\"ring_profile\":\"agent\"") == NULL) {
            fprintf(stderr, "scar-qw4-serve --self-test: Phase 5 expected disk_cache_hits==1: %s\n", resp);
            ca->done = 1;
            return NULL;
        }
        ca->passed = 1;
        ca->done = 1;
        return NULL;
    }

    if (ca->phase == 6) {
        /* Phase 6 (Wave 2D-2): --ring-profile agent-pro (K=5) + --ring-fp16 + Artifact supersede + Diag wipe + SCARQW4P v3 */
        if (st_http_roundtrip(ca->port, "GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n", resp, sizeof(resp)) != 0 ||
            strstr(resp, "200 OK") == NULL ||
            strstr(resp, "\"ring_profile\":\"agent-pro\"") == NULL ||
            strstr(resp, "\"num_ring_banks\":5") == NULL ||
            strstr(resp, "\"ring_fp16\":true") == NULL ||
            strstr(resp, "\"delta_bytes\":0") == NULL) {
            fprintf(stderr, "scar-qw4-serve --self-test: Phase 6 agent-pro /health failed: %s\n", resp);
            ca->done = 1;
            return NULL;
        }
        const char* ap_b1 =
            "{\"messages\":[{\"role\":\"system\",\"content\":\"AgentPro K5.\"},"
            "{\"role\":\"user\",\"content\":\"Fix a.c and keep b.h.\"},"
            "{\"role\":\"assistant\",\"content\":null,\"tool_calls\":["
            "{\"id\":\"t1\",\"type\":\"function\",\"function\":{\"name\":\"read_file\",\"arguments\":\"{\\\"path\\\":\\\"a.c\\\"}\"}},"
            "{\"id\":\"t2\",\"type\":\"function\",\"function\":{\"name\":\"read_file\",\"arguments\":\"{\\\"path\\\":\\\"b.h\\\"}\"}},"
            "{\"id\":\"t3\",\"type\":\"function\",\"function\":{\"name\":\"run_command\",\"arguments\":\"{\\\"cmd\\\":\\\"make\\\"}\"}}]},"
            "{\"role\":\"tool\",\"tool_call_id\":\"t1\",\"content\":\"int a = 1;\"},"
            "{\"role\":\"tool\",\"tool_call_id\":\"t2\",\"content\":\"#define B 2\"},"
            "{\"role\":\"tool\",\"tool_call_id\":\"t3\",\"content\":\"ERR1\"},"
            "{\"role\":\"assistant\",\"content\":null,\"tool_calls\":["
            "{\"id\":\"t4\",\"type\":\"function\",\"function\":{\"name\":\"read_file\",\"arguments\":\"{\\\"path\\\":\\\"a.c\\\"}\"}},"
            "{\"id\":\"t5\",\"type\":\"function\",\"function\":{\"name\":\"run_command\",\"arguments\":\"{\\\"cmd\\\":\\\"make\\\"}\"}}]},"
            "{\"role\":\"tool\",\"tool_call_id\":\"t4\",\"content\":\"int a = 9;\"},"
            "{\"role\":\"tool\",\"tool_call_id\":\"t5\",\"content\":\"OK\"}],"
            "\"max_tokens\":4,\"stream\":false,\"enable_thinking\":true}";
        char req_ap1[2560];
        (void)snprintf(req_ap1, sizeof(req_ap1),
                       "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n"
                       "Content-Type: application/json\r\nContent-Length: %zu\r\n\r\n%s",
                       strlen(ap_b1), ap_b1);
        if (st_http_roundtrip(ca->port, req_ap1, resp, sizeof(resp)) != 0 ||
            strstr(resp, "200 OK") == NULL || strstr(resp, "\"delta_bytes\":0") == NULL) {
            fprintf(stderr, "scar-qw4-serve --self-test: Phase 6 agent-pro turn 1 failed: %s\n", resp);
            ca->done = 1;
            return NULL;
        }
        if (st_http_roundtrip(ca->port, "GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n", resp, sizeof(resp)) != 0 ||
            strstr(resp, "\"disk_cache_entries\":0") != NULL) {
            fprintf(stderr, "scar-qw4-serve --self-test: Phase 6 expected persisted SCARQW4P v3: %s\n", resp);
            ca->done = 1;
            return NULL;
        }
        ca->passed = 1;
        ca->done = 1;
        return NULL;
    }

    if (ca->phase == 7) {
        /* Phase 7 (Wave 2D-2): Warm-restart SCARQW4P v3 disk hit on --ring-profile agent-pro --ring-fp16 */
        const char* ap_warm =
            "{\"messages\":[{\"role\":\"system\",\"content\":\"AgentPro K5.\"},"
            "{\"role\":\"user\",\"content\":\"Fix a.c and keep b.h.\"},"
            "{\"role\":\"assistant\",\"content\":null,\"tool_calls\":["
            "{\"id\":\"t1\",\"type\":\"function\",\"function\":{\"name\":\"read_file\",\"arguments\":\"{\\\"path\\\":\\\"a.c\\\"}\"}},"
            "{\"id\":\"t2\",\"type\":\"function\",\"function\":{\"name\":\"read_file\",\"arguments\":\"{\\\"path\\\":\\\"b.h\\\"}\"}},"
            "{\"id\":\"t3\",\"type\":\"function\",\"function\":{\"name\":\"run_command\",\"arguments\":\"{\\\"cmd\\\":\\\"make\\\"}\"}}]},"
            "{\"role\":\"tool\",\"tool_call_id\":\"t1\",\"content\":\"int a = 1;\"},"
            "{\"role\":\"tool\",\"tool_call_id\":\"t2\",\"content\":\"#define B 2\"},"
            "{\"role\":\"tool\",\"tool_call_id\":\"t3\",\"content\":\"ERR1\"},"
            "{\"role\":\"assistant\",\"content\":null,\"tool_calls\":["
            "{\"id\":\"t4\",\"type\":\"function\",\"function\":{\"name\":\"read_file\",\"arguments\":\"{\\\"path\\\":\\\"a.c\\\"}\"}},"
            "{\"id\":\"t5\",\"type\":\"function\",\"function\":{\"name\":\"run_command\",\"arguments\":\"{\\\"cmd\\\":\\\"make\\\"}\"}}]},"
            "{\"role\":\"tool\",\"tool_call_id\":\"t4\",\"content\":\"int a = 9;\"},"
            "{\"role\":\"tool\",\"tool_call_id\":\"t5\",\"content\":\"OK\"},"
            "{\"role\":\"user\",\"content\":\"Done?\"}],"
            "\"max_tokens\":4,\"stream\":false,\"enable_thinking\":true}";
        char req_apw[2560];
        (void)snprintf(req_apw, sizeof(req_apw),
                       "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n"
                       "Content-Type: application/json\r\nContent-Length: %zu\r\n\r\n%s",
                       strlen(ap_warm), ap_warm);
        if (st_http_roundtrip(ca->port, req_apw, resp, sizeof(resp)) != 0 ||
            strstr(resp, "200 OK") == NULL || strstr(resp, "\"cached_prefix_tokens\":0") != NULL ||
            strstr(resp, "\"delta_bytes\":0") == NULL) {
            fprintf(stderr, "scar-qw4-serve --self-test: Phase 7 agent-pro SCARQW4P v3 warm hit failed: %s\n", resp);
            ca->done = 1;
            return NULL;
        }
        if (st_http_roundtrip(ca->port, "GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n", resp, sizeof(resp)) != 0 ||
            strstr(resp, "\"disk_cache_hits\":1") == NULL ||
            strstr(resp, "\"ring_profile\":\"agent-pro\"") == NULL ||
            strstr(resp, "\"ring_fp16\":true") == NULL) {
            fprintf(stderr, "scar-qw4-serve --self-test: Phase 7 expected disk_cache_hits==1: %s\n", resp);
            ca->done = 1;
            return NULL;
        }
        ca->passed = 1;
        ca->done = 1;
        return NULL;
    }

    if (ca->phase == 10) {
        /* Phase 10 (Wave 1B-A & 1B-B): Co-located <state-dir>/memory.uscar + GDPR "user" remember/wipe +
         * scope:"auto_rrr" wipe + constrained response_format:json_object + fail-closed 400 strict schema */
        char hreq[2048];
        /* 1. Reject ambiguous remember with both user and cartridge_hash */
        const char* r_both = "{\"user\":\"alice\",\"cartridge_hash\":\"0x1234\",\"text\":\"x\"}";
        (void)snprintf(hreq, sizeof(hreq),
                       "POST /v1/scar/uscar/remember HTTP/1.1\r\nHost: localhost\r\n"
                       "Content-Type: application/json\r\nContent-Length: %zu\r\n\r\n%s",
                       strlen(r_both), r_both);
        if (st_http_roundtrip(ca->port, hreq, resp, sizeof(resp)) != 0 ||
            strstr(resp, "400 Bad Request") == NULL) {
            fprintf(stderr, "scar-qw4-serve --self-test Phase 10: remember both user+hash not 400: %s\n", resp);
            ca->done = 1;
            return NULL;
        }
        /* 2. Remember via "user" */
        const char* r_usr = "{\"user\":\"alice@wave1b\",\"text\":\"Wave 1B Orion 9981\",\"rank\":2}";
        (void)snprintf(hreq, sizeof(hreq),
                       "POST /v1/scar/uscar/remember HTTP/1.1\r\nHost: localhost\r\n"
                       "Content-Type: application/json\r\nContent-Length: %zu\r\n\r\n%s",
                       strlen(r_usr), r_usr);
        if (st_http_roundtrip(ca->port, hreq, resp, sizeof(resp)) != 0 ||
            strstr(resp, "200 OK") == NULL || strstr(resp, "\"status\":\"remembered\"") == NULL ||
            strstr(resp, "\"delta_bytes\":0") == NULL) {
            fprintf(stderr, "scar-qw4-serve --self-test Phase 10: remember by user failed: %s\n", resp);
            ca->done = 1;
            return NULL;
        }
        /* 3. Wipe via "user" (<1 ms GDPR 0x00) */
        const char* w_usr = "{\"user\":\"alice@wave1b\"}";
        (void)snprintf(hreq, sizeof(hreq),
                       "POST /v1/scar/uscar/wipe HTTP/1.1\r\nHost: localhost\r\n"
                       "Content-Type: application/json\r\nContent-Length: %zu\r\n\r\n%s",
                       strlen(w_usr), w_usr);
        if (st_http_roundtrip(ca->port, hreq, resp, sizeof(resp)) != 0 ||
            strstr(resp, "200 OK") == NULL || strstr(resp, "\"status\":\"wiped\"") == NULL ||
            strstr(resp, "\"delta_bytes\":0") == NULL) {
            fprintf(stderr, "scar-qw4-serve --self-test Phase 10: wipe by user failed: %s\n", resp);
            ca->done = 1;
            return NULL;
        }
        /* 4. Wipe scope:"auto_rrr" when none active -> 404 */
        const char* w_rrr = "{\"scope\":\"auto_rrr\"}";
        (void)snprintf(hreq, sizeof(hreq),
                       "POST /v1/scar/uscar/wipe HTTP/1.1\r\nHost: localhost\r\n"
                       "Content-Type: application/json\r\nContent-Length: %zu\r\n\r\n%s",
                       strlen(w_rrr), w_rrr);
        if (st_http_roundtrip(ca->port, hreq, resp, sizeof(resp)) != 0 ||
            strstr(resp, "404 Not Found") == NULL) {
            fprintf(stderr, "scar-qw4-serve --self-test Phase 10: wipe auto_rrr empty not 404: %s\n", resp);
            ca->done = 1;
            return NULL;
        }
        /* 5. Constrained response_format: json_object (enable_thinking=false -> Token #0 MUST start with '{' or ws+'{'!) */
        const char* c_json =
            "{\"messages\":[{\"role\":\"user\",\"content\":\"Emit json\"}],"
            "\"user\":\"bob@wave1b\",\"enable_thinking\":false,\"max_tokens\":8,\"temperature\":0,"
            "\"response_format\":{\"type\":\"json_object\"}}";
        (void)snprintf(hreq, sizeof(hreq),
                       "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n"
                       "Content-Type: application/json\r\nContent-Length: %zu\r\n\r\n%s",
                       strlen(c_json), c_json);
        if (st_http_roundtrip(ca->port, hreq, resp, sizeof(resp)) != 0 ||
            strstr(resp, "200 OK") == NULL || strstr(resp, "\"delta_bytes\":0") == NULL ||
            strstr(resp, "\"content\":\"{") == NULL) {
            fprintf(stderr, "scar-qw4-serve --self-test Phase 10: constrained json_object failed: %s\n", resp);
            ca->done = 1;
            return NULL;
        }
        /* 6. Reject strict json_schema missing additionalProperties:false with 400 BEFORE prefill */
        const char* c_bad_s =
            "{\"messages\":[{\"role\":\"user\",\"content\":\"x\"}],\"response_format\":"
            "{\"type\":\"json_schema\",\"json_schema\":{\"name\":\"s\",\"strict\":true,"
            "\"schema\":{\"type\":\"object\",\"properties\":{\"a\":{\"type\":\"integer\"}}}}}}";
        (void)snprintf(hreq, sizeof(hreq),
                       "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n"
                       "Content-Type: application/json\r\nContent-Length: %zu\r\n\r\n%s",
                       strlen(c_bad_s), c_bad_s);
        if (st_http_roundtrip(ca->port, hreq, resp, sizeof(resp)) != 0 ||
            strstr(resp, "400 Bad Request") == NULL) {
            fprintf(stderr, "scar-qw4-serve --self-test Phase 10: invalid strict schema not 400: %s\n", resp);
            ca->done = 1;
            return NULL;
        }
        ca->passed = 1;
        ca->done = 1;
        return NULL;
    }

    if (ca->phase == 8) {
        /* Phase 8 (Wave 2D-3/2C/S2): Elastic Bank-0 + retired hier_prune==false + Multi-Bucket Biorth (kb=2) + m_8 Auto-Temp + Decoupled Think Brake */
        if (st_http_roundtrip(ca->port, "GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n", resp, sizeof(resp)) != 0 ||
            strstr(resp, "\"ring_elastic\":true") == NULL ||
            strstr(resp, "\"biorth_fp16\":true") == NULL ||
            strstr(resp, "\"hier_prune\":false") == NULL ||
            strstr(resp, "\"biorth_buckets\":2") == NULL ||
            strstr(resp, "\"reactive_anti_loop\":true") == NULL ||
            strstr(resp, "\"think_cycle_brake\":true") == NULL ||
            strstr(resp, "\"has_engram\":false") == NULL ||
            strstr(resp, "\"expects_engram\":false") == NULL ||
            strstr(resp, "\"spec_seq_fallback_rounds\":0") == NULL ||
            strstr(resp, "\"think_budget\":2") == NULL) {
            fprintf(stderr, "scar-qw4-serve --self-test: Phase 8 /health mismatch: %s\n", resp);
            ca->done = 1;
            return NULL;
        }
        const char* p8_body =
            "{\"messages\":[{\"role\":\"user\",\"content\":\"Check elastic biorth brake.\"}],"
            "\"max_tokens\":6,\"stream\":false,\"enable_thinking\":true}";
        char req_p8[1024];
        (void)snprintf(req_p8, sizeof(req_p8),
                       "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n"
                       "Content-Type: application/json\r\nContent-Length: %zu\r\n\r\n%s",
                       strlen(p8_body), p8_body);
        if (st_http_roundtrip(ca->port, req_p8, resp, sizeof(resp)) != 0 ||
            strstr(resp, "200 OK") == NULL || strstr(resp, "\"delta_bytes\":0") == NULL) {
            fprintf(stderr, "scar-qw4-serve --self-test: Phase 8 completion failed: %s\n", resp);
            ca->done = 1;
            return NULL;
        }
        ca->passed = 1;
        ca->done = 1;
        return NULL;
    }

    if (ca->phase == 9) {
        /* Phase 9 (Wave U1): --auto-rrr + --ring-profile think + enable_thinking:true MUST preserve Regime B
         * turn_prefix_toks across prefill/post-turn drain and score a Turn 2 PrefixCache HIT! */
        char txt9[1088];
        uint64_t seed9 = 0x3D5CA4123456789BULL;
        for (size_t k = 0u; k < 1024u; ++k) {
            seed9 = scar_core_splitmix64(seed9 + (uint64_t)k + 1ULL);
            uint32_t ch = 0x23u + (uint32_t)(seed9 % 91u);
            if (ch == '\\') ch = '_';
            txt9[k] = (char)ch;
        }
        txt9[1024] = '\0';
        char body9[1536];
        int bl9 = snprintf(body9, sizeof(body9),
                           "{\"messages\":[{\"role\":\"user\",\"content\":\"%s\"}],"
                           "\"max_tokens\":4,\"stream\":false,\"enable_thinking\":true}",
                           txt9);
        char req9[2048];
        if (bl9 <= 0 || (size_t)bl9 >= sizeof(body9)) { ca->done = 1; return NULL; }
        (void)snprintf(req9, sizeof(req9),
                       "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n"
                       "Content-Type: application/json\r\nContent-Length: %d\r\n\r\n%s",
                       bl9, body9);
        if (st_http_roundtrip(ca->port, req9, resp, sizeof(resp)) != 0 ||
            strstr(resp, "200 OK") == NULL || strstr(resp, "\"delta_bytes\":0") == NULL) {
            fprintf(stderr, "scar-qw4-serve --self-test: Phase 9 think+auto-rrr Turn 1 failed: %s\n", resp);
            ca->done = 1;
            return NULL;
        }
        char asst_lit9[256] = "\"\"";
        const char* cp9 = strstr(resp, "\"content\":");
        if (cp9 != NULL && cp9[10] == '"') {
            const char* s = cp9 + 10;
            size_t len = 1u;
            while (s[len] != '\0' && len + 2u < sizeof(asst_lit9)) {
                if (s[len] == '\\' && s[len + 1u] != '\0') { len += 2u; continue; }
                if (s[len] == '"') { len++; break; }
                len++;
            }
            if (len >= 2u && s[len - 1u] == '"') {
                memcpy(asst_lit9, s, len);
                asst_lit9[len] = '\0';
            }
        }
        if (st_http_roundtrip(ca->port, "GET /v1/scar/uscar/stats HTTP/1.1\r\nHost: localhost\r\n\r\n", resp, sizeof(resp)) != 0 ||
            strstr(resp, "200 OK") == NULL ||
            strstr(resp, "\"uscar_drain_mints\":0") != NULL ||
            strstr(resp, "\"delta_bytes\":0") == NULL) {
            fprintf(stderr, "scar-qw4-serve --self-test: Phase 9 think+auto-rrr stats failed: %s\n", resp);
            ca->done = 1;
            return NULL;
        }
        if (st_http_roundtrip(ca->port, "GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n", resp, sizeof(resp)) != 0 ||
            strstr(resp, "200 OK") == NULL ||
            strstr(resp, "\"uscar_epoch\":0") != NULL ||
            strstr(resp, "\"prefix_cache_entries\":0") != NULL) {
            fprintf(stderr, "scar-qw4-serve --self-test: Phase 9 Regime B PrefixCache capture failed: %s\n", resp);
            ca->done = 1;
            return NULL;
        }
        char body9_t2[1920];
        int bl9_t2 = snprintf(body9_t2, sizeof(body9_t2),
                              "{\"messages\":[{\"role\":\"user\",\"content\":\"%s\"},"
                              "{\"role\":\"assistant\",\"content\":%s},"
                              "{\"role\":\"user\",\"content\":\"follow-up\"}],"
                              "\"max_tokens\":2,\"stream\":false,\"enable_thinking\":true}",
                              txt9, asst_lit9);
        char req9_t2[2304];
        if (bl9_t2 <= 0 || (size_t)bl9_t2 >= sizeof(body9_t2)) { ca->done = 1; return NULL; }
        (void)snprintf(req9_t2, sizeof(req9_t2),
                       "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n"
                       "Content-Type: application/json\r\nContent-Length: %d\r\n\r\n%s",
                       bl9_t2, body9_t2);
        if (st_http_roundtrip(ca->port, req9_t2, resp, sizeof(resp)) != 0 ||
            strstr(resp, "200 OK") == NULL ||
            strstr(resp, "\"cached_prefix_tokens\":0") != NULL ||
            strstr(resp, "\"delta_bytes\":0") == NULL) {
            fprintf(stderr, "scar-qw4-serve --self-test: Phase 9 Turn 2 Regime B PrefixCache HIT failed: %s\n", resp);
            ca->done = 1;
            return NULL;
        }
        if (st_http_roundtrip(ca->port, "GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n", resp, sizeof(resp)) != 0 ||
            strstr(resp, "\"prefix_cache_hits\":1") == NULL) {
            fprintf(stderr, "scar-qw4-serve --self-test: Phase 9 expected prefix_cache_hits==1: %s\n", resp);
            ca->done = 1;
            return NULL;
        }
        ca->passed = 1;
        ca->done = 1;
        return NULL;
    }

    if (ca->phase == 3) {
        /* Phase 3 (Step 2C/2E-2): Live --auto-rrr post-turn Biorth -> .uscar v2 multi-window drain + stats + GDPR 0x00 wipe */
        char txt3[1088];
        uint64_t seed3 = 0x2C5CA4123456789BULL;
        for (size_t k = 0u; k < 1024u; ++k) {
            seed3 = scar_core_splitmix64(seed3 + (uint64_t)k + 1ULL);
            uint32_t ch = 0x23u + (uint32_t)(seed3 % 91u);
            if (ch == '\\') ch = '_';
            txt3[k] = (char)ch;
        }
        txt3[1024] = '\0';
        char body3[1536];
        int bl3 = snprintf(body3, sizeof(body3),
                           "{\"messages\":[{\"role\":\"user\",\"content\":\"%s\"}],"
                           "\"max_tokens\":1,\"stream\":false,\"enable_thinking\":false}",
                           txt3);
        char req3[2048];
        if (bl3 <= 0 || (size_t)bl3 >= sizeof(body3)) { ca->done = 1; return NULL; }
        (void)snprintf(req3, sizeof(req3),
                       "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n"
                       "Content-Type: application/json\r\nContent-Length: %d\r\n\r\n%s",
                       bl3, body3);
        if (st_http_roundtrip(ca->port, req3, resp, sizeof(resp)) != 0 ||
            strstr(resp, "200 OK") == NULL || strstr(resp, "\"delta_bytes\":0") == NULL) {
            fprintf(stderr, "scar-qw4-serve --self-test: Phase 3 auto-rrr chat failed: %s\n", resp);
            ca->done = 1;
            return NULL;
        }
        /* Extract Turn 1 assistant JSON content literal (already JSON-escaped) for exact multi-turn Regime A HIT! */
        char asst_json_lit[256] = "\"\"";
        const char* cp = strstr(resp, "\"content\":");
        if (cp != NULL && cp[10] == '"') {
            const char* s = cp + 10;
            size_t len = 1u;
            while (s[len] != '\0' && len + 2u < sizeof(asst_json_lit)) {
                if (s[len] == '\\' && s[len + 1u] != '\0') { len += 2u; continue; }
                if (s[len] == '"') { len++; break; }
                len++;
            }
            if (len >= 2u && s[len - 1u] == '"') {
                memcpy(asst_json_lit, s, len);
                asst_json_lit[len] = '\0';
            }
        }
        if (st_http_roundtrip(ca->port, "GET /v1/scar/uscar/stats HTTP/1.1\r\nHost: localhost\r\n\r\n", resp, sizeof(resp)) != 0 ||
            strstr(resp, "200 OK") == NULL ||
            strstr(resp, "\"uscar_drain_mints\":1") == NULL ||
            strstr(resp, "\"active_cartridges\":0") != NULL ||
            strstr(resp, "\"last_drain_hash\":\"0x52525244524149") == NULL ||
            strstr(resp, "\"last_drain_obs\":0") != NULL ||
            strstr(resp, "\"delta_bytes\":0") == NULL) {
            fprintf(stderr, "scar-qw4-serve --self-test: Phase 3 auto-rrr stats failed: %s\n", resp);
            ca->done = 1;
            return NULL;
        }
        /* Wave S1/U1: Post-drain capture MUST populate PrefixCache under bumped uscar_epoch==1
         * (with Wave U1 save_at prefill flush, BOTH turn_prefix_toks and post-turn snapshot survive: entries >= 1!). */
        if (st_http_roundtrip(ca->port, "GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n", resp, sizeof(resp)) != 0 ||
            strstr(resp, "200 OK") == NULL ||
            strstr(resp, "\"uscar_epoch\":1") == NULL ||
            strstr(resp, "\"prefix_cache_entries\":0") != NULL) {
            fprintf(stderr, "scar-qw4-serve --self-test: Phase 3 post-drain Regime A PrefixCache capture failed (asst=%s): %s\n", asst_json_lit, resp);
            ca->done = 1;
            return NULL;
        }
        /* Turn 2 echoing Turn 1's user + assistant content MUST hit the post-drain Regime A snapshot! */
        char body3_t2[1920];
        int bl3_t2 = snprintf(body3_t2, sizeof(body3_t2),
                              "{\"messages\":[{\"role\":\"user\",\"content\":\"%s\"},"
                              "{\"role\":\"assistant\",\"content\":%s},"
                              "{\"role\":\"user\",\"content\":\"follow-up\"}],"
                              "\"max_tokens\":2,\"stream\":false,\"enable_thinking\":false}",
                              txt3, asst_json_lit);
        char req3_t2[2304];
        if (bl3_t2 <= 0 || (size_t)bl3_t2 >= sizeof(body3_t2)) { ca->done = 1; return NULL; }
        (void)snprintf(req3_t2, sizeof(req3_t2),
                       "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n"
                       "Content-Type: application/json\r\nContent-Length: %d\r\n\r\n%s",
                       bl3_t2, body3_t2);
        if (st_http_roundtrip(ca->port, req3_t2, resp, sizeof(resp)) != 0 ||
            strstr(resp, "200 OK") == NULL ||
            strstr(resp, "\"cached_prefix_tokens\":0") != NULL ||
            strstr(resp, "\"delta_bytes\":0") == NULL) {
            fprintf(stderr, "scar-qw4-serve --self-test: Phase 3 Turn 2 post-drain PrefixCache HIT failed: %s\n", resp);
            ca->done = 1;
            return NULL;
        }
        if (st_http_roundtrip(ca->port, "GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n", resp, sizeof(resp)) != 0 ||
            strstr(resp, "\"prefix_cache_hits\":1") == NULL) {
            fprintf(stderr, "scar-qw4-serve --self-test: Phase 3 expected prefix_cache_hits==1: %s\n", resp);
            ca->done = 1;
            return NULL;
        }
        if (st_http_roundtrip(ca->port, "GET /v1/scar/uscar/stats HTTP/1.1\r\nHost: localhost\r\n\r\n", resp, sizeof(resp)) != 0 ||
            strstr(resp, "200 OK") == NULL) {
            ca->done = 1;
            return NULL;
        }
        const char* hp = strstr(resp, "\"last_drain_hash\":\"0x");
        unsigned long long last_h_ull = 0ULL;
        if (hp == NULL || sscanf(hp + 21, "%16llx", &last_h_ull) != 1) {
            fprintf(stderr, "scar-qw4-serve --self-test: Phase 3 invalid last_drain_hash: %s\n", resp);
            ca->done = 1;
            return NULL;
        }
        uint64_t last_h = (uint64_t)last_h_ull;
        if ((last_h & SCAR_QW4_RRR_DRAIN_HASH_MASK) != SCAR_QW4_RRR_DRAIN_HASH_BASE) {
            fprintf(stderr, "scar-qw4-serve --self-test: Phase 3 out-of-range last_drain_hash: %s\n", resp);
            ca->done = 1;
            return NULL;
        }
        for (uint64_t wh = SCAR_QW4_RRR_DRAIN_HASH_BASE; wh <= last_h; ++wh) {
            char w_dr[96];
            int wl = snprintf(w_dr, sizeof(w_dr), "{\"cartridge_hash\":\"0x%016llx\"}", (unsigned long long)wh);
            char req_w3[512];
            if (wl <= 0 || (size_t)wl >= sizeof(w_dr)) { ca->done = 1; return NULL; }
            (void)snprintf(req_w3, sizeof(req_w3),
                           "POST /v1/scar/uscar/wipe HTTP/1.1\r\nHost: localhost\r\n"
                           "Content-Type: application/json\r\nContent-Length: %d\r\n\r\n%s",
                           wl, w_dr);
            if (st_http_roundtrip(ca->port, req_w3, resp, sizeof(resp)) != 0 ||
                strstr(resp, "200 OK") == NULL || strstr(resp, "\"status\":\"wiped\"") == NULL ||
                strstr(resp, "\"delta_bytes\":0") == NULL) {
                fprintf(stderr, "scar-qw4-serve --self-test: Phase 3 GDPR wipe of drained hash 0x%016llx failed: %s\n",
                        (unsigned long long)wh, resp);
                ca->done = 1;
                return NULL;
            }
        }
        if (st_http_roundtrip(ca->port, "GET /v1/scar/uscar/stats HTTP/1.1\r\nHost: localhost\r\n\r\n", resp, sizeof(resp)) != 0 ||
            strstr(resp, "200 OK") == NULL || strstr(resp, "\"active_cartridges\":0") == NULL ||
            strstr(resp, "\"delta_bytes\":0") == NULL) {
            fprintf(stderr, "scar-qw4-serve --self-test: Phase 3 post-wipe stats failed: %s\n", resp);
            ca->done = 1;
            return NULL;
        }
        ca->passed = 1;
        ca->done = 1;
        return NULL;
    }

    if (ca->phase == 2) {
        /* Phase 2 (Post-Restart): fresh server attached to same --state-dir MUST get disk_cache_hits == 1! */
        const char* b_warm =
            "{\"messages\":[{\"role\":\"system\",\"content\":\"You are a coding agent.\"},"
            "{\"role\":\"user\",\"content\":\"Post-restart turn\"}],\"max_tokens\":4,\"stream\":false}";
        char req_w[1024];
        (void)snprintf(req_w, sizeof(req_w),
                       "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n"
                       "Content-Type: application/json\r\nContent-Length: %zu\r\n\r\n%s",
                       strlen(b_warm), b_warm);
        if (st_http_roundtrip(ca->port, req_w, resp, sizeof(resp)) != 0 ||
            strstr(resp, "200 OK") == NULL || strstr(resp, "\"cached_prefix_tokens\":0") != NULL) {
            fprintf(stderr, "scar-qw4-serve --self-test: post-restart disk hit failed: %s\n", resp);
            ca->done = 1;
            return NULL;
        }
        if (st_http_roundtrip(ca->port, "GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n", resp, sizeof(resp)) != 0 ||
            strstr(resp, "\"disk_cache_hits\":1") == NULL || strstr(resp, "\"has_uscar\":true") == NULL) {
            fprintf(stderr, "scar-qw4-serve --self-test: expected disk_cache_hits==1: %s\n", resp);
            ca->done = 1;
            return NULL;
        }
        /* Anti-CSRF Origin / Sec-Fetch-Site rejection (403), bad Content-Type (415/400), & wrong method (405) */
        const char* w_ok = "{\"cartridge_hash\":\"0xCAFEBABE12345678\"}";
        char req_csrf[512];
        (void)snprintf(req_csrf, sizeof(req_csrf),
                       "POST /v1/scar/uscar/wipe HTTP/1.1\r\nHost: localhost\r\n"
                       "Origin: http://evil.example\r\nContent-Type: application/json\r\n"
                       "Content-Length: %zu\r\n\r\n%s", strlen(w_ok), w_ok);
        if (st_http_roundtrip(ca->port, req_csrf, resp, sizeof(resp)) != 0 || strstr(resp, "403 Forbidden") == NULL) {
            fprintf(stderr, "scar-qw4-serve --self-test: Origin CSRF not rejected with 403: %s\n", resp);
            ca->done = 1;
            return NULL;
        }
        (void)snprintf(req_csrf, sizeof(req_csrf),
                       "POST /v1/scar/uscar/wipe HTTP/1.1\r\nHost: localhost\r\n"
                       "Sec-Fetch-Site: cross-site\r\nContent-Type: application/json\r\n"
                       "Content-Length: %zu\r\n\r\n%s", strlen(w_ok), w_ok);
        if (st_http_roundtrip(ca->port, req_csrf, resp, sizeof(resp)) != 0 || strstr(resp, "403 Forbidden") == NULL) {
            fprintf(stderr, "scar-qw4-serve --self-test: Sec-Fetch-Site CSRF not rejected with 403: %s\n", resp);
            ca->done = 1;
            return NULL;
        }
        (void)snprintf(req_csrf, sizeof(req_csrf),
                       "POST /v1/scar/uscar/wipe HTTP/1.1\r\nHost: localhost\r\n"
                       "Content-Type: application/json text/plain\r\n"
                       "Content-Length: %zu\r\n\r\n%s", strlen(w_ok), w_ok);
        if (st_http_roundtrip(ca->port, req_csrf, resp, sizeof(resp)) != 0 || strstr(resp, "415 Unsupported Media Type") == NULL) {
            fprintf(stderr, "scar-qw4-serve --self-test: trailing garbage Content-Type not rejected with 415: %s\n", resp);
            ca->done = 1;
            return NULL;
        }
        (void)snprintf(req_csrf, sizeof(req_csrf),
                       "POST /v1/scar/uscar/wipe HTTP/1.1\r\nHost: localhost\r\n"
                       "Content-Type: application/json\r\nContent-Type: text/plain\r\n"
                       "Content-Length: %zu\r\n\r\n%s", strlen(w_ok), w_ok);
        if (st_http_roundtrip(ca->port, req_csrf, resp, sizeof(resp)) != 0 || strstr(resp, "400 Bad Request") == NULL) {
            fprintf(stderr, "scar-qw4-serve --self-test: duplicate Content-Type not rejected with 400: %s\n", resp);
            ca->done = 1;
            return NULL;
        }
        if (st_http_roundtrip(ca->port,
                              "POST /v1/scar/cache/clear HTTP/1.1\r\nHost: localhost\r\n"
                              "Content-Type: text/plain\r\nContent-Length: 0\r\n\r\n",
                              resp, sizeof(resp)) != 0 ||
            strstr(resp, "415 Unsupported Media Type") == NULL) {
            fprintf(stderr, "scar-qw4-serve --self-test: empty-body text/plain cache/clear not rejected with 415: %s\n", resp);
            ca->done = 1;
            return NULL;
        }
        if (st_http_roundtrip(ca->port, "GET /v1/scar/uscar/wipe HTTP/1.1\r\nHost: localhost\r\n\r\n", resp, sizeof(resp)) != 0 ||
            strstr(resp, "405 Method Not Allowed") == NULL) {
            fprintf(stderr, "scar-qw4-serve --self-test: GET wipe not rejected with 405: %s\n", resp);
            ca->done = 1;
            return NULL;
        }
        /* Invalid wipe JSON (0, float, extra key) -> 400 */
        const char* bad_wipes[3] = {
            "{\"cartridge_hash\":0}",
            "{\"cartridge_hash\":123.45}",
            "{\"cartridge_hash\":\"0x1\",\"extra\":1}"
        };
        for (int wi = 0; wi < 3; ++wi) {
            char rw[384];
            (void)snprintf(rw, sizeof(rw),
                           "POST /v1/scar/uscar/wipe HTTP/1.1\r\nHost: localhost\r\n"
                           "Content-Type: application/json\r\nContent-Length: %zu\r\n\r\n%s",
                           strlen(bad_wipes[wi]), bad_wipes[wi]);
            if (st_http_roundtrip(ca->port, rw, resp, sizeof(resp)) != 0 || strstr(resp, "400 Bad Request") == NULL) {
                fprintf(stderr, "scar-qw4-serve --self-test: bad wipe JSON %d not 400: %s\n", wi, resp);
                ca->done = 1;
                return NULL;
            }
        }
        /* Live GDPR 0x00 wipe (< 1 ms) -> 200 OK, purges RAM+disk cache, bumps uscar_epoch */
        char req_w2[512];
        (void)snprintf(req_w2, sizeof(req_w2),
                       "POST /v1/scar/uscar/wipe HTTP/1.1\r\nHost: localhost\r\n"
                       "Content-Type: application/json\r\nContent-Length: %zu\r\n\r\n%s",
                       strlen(w_ok), w_ok);
        if (st_http_roundtrip(ca->port, req_w2, resp, sizeof(resp)) != 0 ||
            strstr(resp, "200 OK") == NULL || strstr(resp, "\"status\":\"wiped\"") == NULL ||
            strstr(resp, "\"uscar_epoch\":1") == NULL || strstr(resp, "\"delta_bytes\":0") == NULL) {
            fprintf(stderr, "scar-qw4-serve --self-test: GDPR wipe failed: %s\n", resp);
            ca->done = 1;
            return NULL;
        }
        /* Verify RAM & disk cache were purged on GDPR wipe */
        if (st_http_roundtrip(ca->port, "GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n", resp, sizeof(resp)) != 0 ||
            strstr(resp, "\"prefix_cache_entries\":0") == NULL ||
            strstr(resp, "\"disk_cache_entries\":0") == NULL ||
            strstr(resp, "\"uscar_epoch\":1") == NULL) {
            fprintf(stderr, "scar-qw4-serve --self-test: cache not purged after GDPR wipe: %s\n", resp);
            ca->done = 1;
            return NULL;
        }
        /* 2nd wipe of same hash -> 404 Not Found */
        if (st_http_roundtrip(ca->port, req_w2, resp, sizeof(resp)) != 0 || strstr(resp, "404 Not Found") == NULL) {
            fprintf(stderr, "scar-qw4-serve --self-test: second wipe did not return 404: %s\n", resp);
            ca->done = 1;
            return NULL;
        }
        /* Post-GDPR chat completion MUST persist new SCARQW4P files using updated post-wipe geom_hash & fingerprint! */
        if (st_http_roundtrip(ca->port, req_w, resp, sizeof(resp)) != 0 ||
            strstr(resp, "200 OK") == NULL || strstr(resp, "\"cached_prefix_tokens\":0") == NULL) {
            fprintf(stderr, "scar-qw4-serve --self-test: post-GDPR chat failed: %s\n", resp);
            ca->done = 1;
            return NULL;
        }
        if (st_http_roundtrip(ca->port, "GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n", resp, sizeof(resp)) != 0 ||
            strstr(resp, "\"disk_cache_entries\":0") != NULL) {
            fprintf(stderr, "scar-qw4-serve --self-test: post-GDPR disk prefix persistence dead: %s\n", resp);
            ca->done = 1;
            return NULL;
        }
        /* POST /v1/scar/cache/clear -> 200 OK */
        if (st_http_roundtrip(ca->port,
                              "POST /v1/scar/cache/clear HTTP/1.1\r\nHost: localhost\r\nContent-Length: 0\r\n\r\n",
                              resp, sizeof(resp)) != 0 ||
            strstr(resp, "200 OK") == NULL || strstr(resp, "\"status\":\"cleared\"") == NULL) {
            fprintf(stderr, "scar-qw4-serve --self-test: cache clear failed: %s\n", resp);
            ca->done = 1;
            return NULL;
        }
        /* Wave D1: GET /v1/scar/uscar/stats (200 OK, 405 POST, 403 CSRF) & POST /v1/scar/uscar/remember -> wipe */
        if (st_http_roundtrip(ca->port,
                              "POST /v1/scar/uscar/stats HTTP/1.1\r\nHost: localhost\r\nContent-Length: 0\r\n\r\n",
                              resp, sizeof(resp)) != 0 ||
            strstr(resp, "405 Method Not Allowed") == NULL) {
            fprintf(stderr, "scar-qw4-serve --self-test: POST uscar/stats not 405: %s\n", resp);
            ca->done = 1;
            return NULL;
        }
        if (st_http_roundtrip(ca->port,
                              "GET /v1/scar/uscar/stats HTTP/1.1\r\nHost: localhost\r\nOrigin: http://evil.example\r\n\r\n",
                              resp, sizeof(resp)) != 0 ||
            strstr(resp, "403 Forbidden") == NULL) {
            fprintf(stderr, "scar-qw4-serve --self-test: Origin CSRF on uscar/stats not 403: %s\n", resp);
            ca->done = 1;
            return NULL;
        }
        if (st_http_roundtrip(ca->port,
                              "GET /v1/scar/uscar/stats HTTP/1.1\r\nHost: localhost\r\n\r\n",
                              resp, sizeof(resp)) != 0 ||
            strstr(resp, "200 OK") == NULL || strstr(resp, "\"active_cartridges\":0") == NULL) {
            fprintf(stderr, "scar-qw4-serve --self-test: GET uscar/stats failed: %s\n", resp);
            ca->done = 1;
            return NULL;
        }
        if (st_http_roundtrip(ca->port,
                              "GET /v1/scar/uscar/remember HTTP/1.1\r\nHost: localhost\r\n\r\n",
                              resp, sizeof(resp)) != 0 ||
            strstr(resp, "405 Method Not Allowed") == NULL) {
            fprintf(stderr, "scar-qw4-serve --self-test: GET uscar/remember not 405: %s\n", resp);
            ca->done = 1;
            return NULL;
        }
        const char* rem_bad = "{\"cartridge_hash\":\"0x5252524452414940\",\"text\":\"reserved\"}";
        char req_rem[512];
        (void)snprintf(req_rem, sizeof(req_rem),
                       "POST /v1/scar/uscar/remember HTTP/1.1\r\nHost: localhost\r\n"
                       "Content-Type: application/json\r\nContent-Length: %zu\r\n\r\n%s",
                       strlen(rem_bad), rem_bad);
        if (st_http_roundtrip(ca->port, req_rem, resp, sizeof(resp)) != 0 ||
            strstr(resp, "400 Bad Request") == NULL) {
            fprintf(stderr, "scar-qw4-serve --self-test: reserved drain hash remember not 400: %s\n", resp);
            ca->done = 1;
            return NULL;
        }
        const char* rem_ok = "{\"cartridge_hash\":\"0xD100FACE12345678\",\"text\":\"Sovereign Project Orion code is 7749\",\"rank\":4,\"kappa\":0.1}";
        (void)snprintf(req_rem, sizeof(req_rem),
                       "POST /v1/scar/uscar/remember HTTP/1.1\r\nHost: localhost\r\n"
                       "Content-Type: application/json\r\nContent-Length: %zu\r\n\r\n%s",
                       strlen(rem_ok), rem_ok);
        if (st_http_roundtrip(ca->port, req_rem, resp, sizeof(resp)) != 0 ||
            strstr(resp, "200 OK") == NULL || strstr(resp, "\"status\":\"remembered\"") == NULL ||
            strstr(resp, "\"delta_bytes\":0") == NULL) {
            fprintf(stderr, "scar-qw4-serve --self-test: POST uscar/remember failed: %s\n", resp);
            ca->done = 1;
            return NULL;
        }
        if (st_http_roundtrip(ca->port,
                              "GET /v1/scar/uscar/stats HTTP/1.1\r\nHost: localhost\r\n\r\n",
                              resp, sizeof(resp)) != 0 ||
            strstr(resp, "200 OK") == NULL || strstr(resp, "\"active_cartridges\":1") == NULL) {
            fprintf(stderr, "scar-qw4-serve --self-test: GET uscar/stats post-remember did not show active==1: %s\n", resp);
            ca->done = 1;
            return NULL;
        }
        const char* w_rem = "{\"cartridge_hash\":\"0xD100FACE12345678\"}";
        (void)snprintf(req_rem, sizeof(req_rem),
                       "POST /v1/scar/uscar/wipe HTTP/1.1\r\nHost: localhost\r\n"
                       "Content-Type: application/json\r\nContent-Length: %zu\r\n\r\n%s",
                       strlen(w_rem), w_rem);
        if (st_http_roundtrip(ca->port, req_rem, resp, sizeof(resp)) != 0 ||
            strstr(resp, "200 OK") == NULL || strstr(resp, "\"status\":\"wiped\"") == NULL) {
            fprintf(stderr, "scar-qw4-serve --self-test: wipe of remembered cartridge failed: %s\n", resp);
            ca->done = 1;
            return NULL;
        }
        ca->passed = 1;
        ca->done = 1;
        return NULL;
    }

    /* Phase 1: 1. GET /health */
    if (st_http_roundtrip(ca->port, "GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n", resp, sizeof(resp)) != 0 ||
        strstr(resp, "200 OK") == NULL || strstr(resp, "\"delta_bytes\":0") == NULL) {
        fprintf(stderr, "scar-qw4-serve --self-test: /health failed: %s\n", resp);
        goto st_fail;
    }

    /* 2. GET /v1/models */
    if (st_http_roundtrip(ca->port, "GET /v1/models HTTP/1.1\r\nHost: localhost\r\n\r\n", resp, sizeof(resp)) != 0 ||
        strstr(resp, "200 OK") == NULL || strstr(resp, "qwen4-selftest") == NULL) {
        fprintf(stderr, "scar-qw4-serve --self-test: /v1/models failed: %s\n", resp);
        goto st_fail;
    }

    /* 3. POST /v1/chat/completions (non-streaming, populates SCARQW4S prefix cache) */
    const char* b1 =
        "{\"messages\":[{\"role\":\"system\",\"content\":\"You are a coding agent.\"},"
        "{\"role\":\"user\",\"content\":\"Hello\"}],\"max_tokens\":4,\"stream\":false,\"temperature\":0}";
    char req1[1024];
    (void)snprintf(req1, sizeof(req1),
                   "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n"
                   "Content-Type: application/json\r\nContent-Length: %zu\r\n\r\n%s",
                   strlen(b1), b1);
    if (st_http_roundtrip(ca->port, req1, resp, sizeof(resp)) != 0 ||
        strstr(resp, "200 OK") == NULL || strstr(resp, "\"chat.completion\"") == NULL ||
        strstr(resp, "\"delta_bytes\":0") == NULL) {
        fprintf(stderr, "scar-qw4-serve --self-test: non-streaming chat failed: %s\n", resp);
        goto st_fail;
    }

    /* 4. POST /v1/chat/completions (SSE stream:true sharing system prefix -> MUST hit SCARQW4S prefix cache!) */
    const char* b2 =
        "{\"messages\":[{\"role\":\"system\",\"content\":\"You are a coding agent.\"},"
        "{\"role\":\"user\",\"content\":\"Second turn\"}],\"max_tokens\":4,\"stream\":true}";
    char req2[1024];
    (void)snprintf(req2, sizeof(req2),
                   "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n"
                   "Content-Type: application/json\r\nContent-Length: %zu\r\n\r\n%s",
                   strlen(b2), b2);
    if (st_http_roundtrip(ca->port, req2, resp, sizeof(resp)) != 0 ||
        strstr(resp, "text/event-stream") == NULL || strstr(resp, "data: [DONE]") == NULL) {
        fprintf(stderr, "scar-qw4-serve --self-test: SSE stream failed: %s\n", resp);
        goto st_fail;
    }

    /* 5. Verify prefix_cache_hits >= 1 via /health */
    if (st_http_roundtrip(ca->port, "GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n", resp, sizeof(resp)) != 0 ||
        strstr(resp, "\"prefix_cache_hits\":1") == NULL) {
        fprintf(stderr, "scar-qw4-serve --self-test: expected prefix_cache_hits==1, got: %s\n", resp);
        goto st_fail;
    }

    /* 6. Adversarial malformed JSON (400), forbidden logprobs (400), unknown route (404), oversized body (413) */
    const char* bad_j = "{\"messages\":[";
    char req_bad[256];
    (void)snprintf(req_bad, sizeof(req_bad),
                   "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: %zu\r\n\r\n%s",
                   strlen(bad_j), bad_j);
    if (st_http_roundtrip(ca->port, req_bad, resp, sizeof(resp)) != 0 || strstr(resp, "400 Bad Request") == NULL) {
        fprintf(stderr, "scar-qw4-serve --self-test: malformed JSON did not return 400: %s\n", resp);
        goto st_fail;
    }

    const char* lp_j = "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"logprobs\":true}";
    char req_lp[256];
    (void)snprintf(req_lp, sizeof(req_lp),
                   "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: %zu\r\n\r\n%s",
                   strlen(lp_j), lp_j);
    if (st_http_roundtrip(ca->port, req_lp, resp, sizeof(resp)) != 0 || strstr(resp, "400 Bad Request") == NULL) {
        fprintf(stderr, "scar-qw4-serve --self-test: logprobs=true did not return 400: %s\n", resp);
        goto st_fail;
    }

    if (st_http_roundtrip(ca->port, "GET /does-not-exist HTTP/1.1\r\nHost: localhost\r\n\r\n", resp, sizeof(resp)) != 0 ||
        strstr(resp, "404 Not Found") == NULL) {
        fprintf(stderr, "scar-qw4-serve --self-test: unknown route did not return 404: %s\n", resp);
        goto st_fail;
    }

    if (st_http_roundtrip(ca->port,
                          "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: 999999999\r\n\r\n",
                          resp, sizeof(resp)) != 0 ||
        strstr(resp, "413 Payload Too Large") == NULL) {
        fprintf(stderr, "scar-qw4-serve --self-test: oversized body did not return 413: %s\n", resp);
        goto st_fail;
    }

    /* 7. Sovereign epistemic vacuum over HTTP (vacuum_kappa=0.99999 -> finish_reason="vacuum", JSON + SSE include_usage) */
    const char* vac_j = "{\"messages\":[{\"role\":\"user\",\"content\":\"abstain\"}],\"max_tokens\":4,\"vacuum_kappa\":0.99999}";
    char req_vac[384];
    (void)snprintf(req_vac, sizeof(req_vac),
                   "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: %zu\r\n\r\n%s",
                   strlen(vac_j), vac_j);
    if (st_http_roundtrip(ca->port, req_vac, resp, sizeof(resp)) != 0 ||
        strstr(resp, "200 OK") == NULL || strstr(resp, "\"finish_reason\":\"vacuum\"") == NULL) {
        fprintf(stderr, "scar-qw4-serve --self-test: epistemic vacuum over HTTP failed: %s\n", resp);
        goto st_fail;
    }
    const char* vac_sse_j =
        "{\"messages\":[{\"role\":\"user\",\"content\":\"abstain\"}],\"max_tokens\":4,"
        "\"vacuum_kappa\":0.99999,\"stream\":true,\"stream_options\":{\"include_usage\":true}}";
    char req_vac_sse[512];
    (void)snprintf(req_vac_sse, sizeof(req_vac_sse),
                   "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: %zu\r\n\r\n%s",
                   strlen(vac_sse_j), vac_sse_j);
    if (st_http_roundtrip(ca->port, req_vac_sse, resp, sizeof(resp)) != 0 ||
        strstr(resp, "text/event-stream") == NULL ||
        strstr(resp, "\"finish_reason\":\"vacuum\"") == NULL ||
        strstr(resp, "\"choices\":[]") == NULL ||
        strstr(resp, "\"delta_bytes\":0") == NULL ||
        strstr(resp, "data: [DONE]") == NULL) {
        fprintf(stderr, "scar-qw4-serve --self-test: SSE vacuum + include_usage failed: %s\n", resp);
        goto st_fail;
    }

    /* 8. Bare-LF HTTP/1.1 request smuggling rejection (400 Bad Request) */
    if (st_http_roundtrip(ca->port,
                          "POST /v1/chat/completions HTTP/1.1\nTransfer-Encoding: chunked\r\nContent-Length: 2\r\n\r\n{}",
                          resp, sizeof(resp)) != 0 ||
        strstr(resp, "400 Bad Request") == NULL) {
        fprintf(stderr, "scar-qw4-serve --self-test: bare-LF smuggling did not return 400: %s\n", resp);
        goto st_fail;
    }

    /* 9. RFC 9110 tchar header smuggling: whitespace before ':' (Transfer-Encoding : chunked) -> 400 */
    if (st_http_roundtrip(ca->port,
                          "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n"
                          "Transfer-Encoding : chunked\r\nContent-Length: 45\r\n\r\n"
                          "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}",
                          resp, sizeof(resp)) != 0 ||
        strstr(resp, "400 Bad Request") == NULL) {
        fprintf(stderr, "scar-qw4-serve --self-test: TE-space-colon smuggling did not return 400: %s\n", resp);
        goto st_fail;
    }

    /* 10. RFC 9112 obs-fold header rejection -> 400 */
    if (st_http_roundtrip(ca->port,
                          "GET /health HTTP/1.1\r\nHost: localhost\r\n X-Fold: bar\r\n\r\n",
                          resp, sizeof(resp)) != 0 ||
        strstr(resp, "400 Bad Request") == NULL) {
        fprintf(stderr, "scar-qw4-serve --self-test: obs-fold did not return 400: %s\n", resp);
        goto st_fail;
    }

    /* 11. Duplicate Content-Length with whitespace before ':' -> 400 */
    if (st_http_roundtrip(ca->port,
                          "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n"
                          "Content-Length: 45\r\nContent-Length : 999\r\n\r\n"
                          "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}",
                          resp, sizeof(resp)) != 0 ||
        strstr(resp, "400 Bad Request") == NULL) {
        fprintf(stderr, "scar-qw4-serve --self-test: CL-space-colon smuggling did not return 400: %s\n", resp);
        goto st_fail;
    }

    /* 12. Wave A2 multi-turn developer + tool_choice:"none" + role:"tool" -> 200 OK + uscar_hits */
    const char* mt_j =
        "{\"messages\":[{\"role\":\"developer\",\"content\":\"Be exact.\"},"
        "{\"role\":\"user\",\"content\":\"Read a.c\"},"
        "{\"role\":\"assistant\",\"content\":null,\"tool_calls\":[{\"id\":\"c1\",\"type\":\"function\","
        "\"function\":{\"name\":\"read_file\",\"arguments\":\"{\\\"path\\\":\\\"a.c\\\"}\"}}]},"
        "{\"role\":\"tool\",\"content\":\"int x = 42;\"}],"
        "\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"read_file\",\"parameters\":{\"type\":\"object\"}}}],"
        "\"tool_choice\":\"none\",\"max_tokens\":4}";
    char req_mt[1536];
    (void)snprintf(req_mt, sizeof(req_mt),
                   "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n"
                   "Content-Type: application/json\r\nContent-Length: %zu\r\n\r\n%s",
                   strlen(mt_j), mt_j);
    if (st_http_roundtrip(ca->port, req_mt, resp, sizeof(resp)) != 0 ||
        strstr(resp, "200 OK") == NULL || strstr(resp, "\"uscar_hits\":") == NULL ||
        strstr(resp, "\"finish_reason\":\"tool_calls\"") != NULL) {
        fprintf(stderr, "scar-qw4-serve --self-test: multi-turn tool_choice:none failed: %s\n", resp);
        goto st_fail;
    }

    ca->passed = 1;
st_fail:
    ca->done = 1;
    return NULL;
}

static int serve_selftest_run_phase(int lfd, uint16_t port, ServeState* st, int phase) {
    ServeSelfTestClientArg carg = { port, phase, 0, 0 };
    pthread_t th;
    if (pthread_create(&th, NULL, serve_selftest_client_thread, &carg) != 0) return 0;

    const double deadline = scar_monotonic_ms() + 20000.0;
    while (!carg.done && scar_monotonic_ms() < deadline) {
        struct pollfd pfd;
        pfd.fd = lfd;
        pfd.events = POLLIN;
        pfd.revents = 0;
        int pr = poll(&pfd, 1, 25);
        if (pr > 0 && (pfd.revents & POLLIN) != 0) {
            int cfd = accept(lfd, NULL, NULL);
            if (cfd >= 0) {
                serve_handle_client(cfd, st);
                close(cfd);
            }
        }
    }
    (void)pthread_join(th, NULL);
    return carg.passed;
}

/* Wave S1 (B1) fail-closed mock unit test for scar_qw4_tool_run_auto_rrr_drain:
 * verifies happy path (reset_engine_state=0 -> no reset), sync failure (-2 -> fail-closed reset),
 * partial mutation (-1 with changed fp -> fail-closed reset), and clean failure (-1 unchanged fp -> no reset). */
typedef struct {
    int      drain_rc;
    uint64_t fp_before;
    uint64_t fp_after;
    uint64_t geom_val;
    int      drained_called;
    int      reset_calls;
} ServeMockDrainCtx;

static uint64_t serve_mock_geom_hash(const void* ctx) {
    return ((const ServeMockDrainCtx*)ctx)->geom_val;
}
static uint64_t serve_mock_uscar_fp(const void* ctx) {
    const ServeMockDrainCtx* m = (const ServeMockDrainCtx*)ctx;
    return m->drained_called ? m->fp_after : m->fp_before;
}
static int serve_mock_reset_state(void* ctx) {
    ((ServeMockDrainCtx*)ctx)->reset_calls++;
    return 0;
}
static int serve_mock_drain_biorth(void* ctx, uint32_t min_batch, uint32_t* out_obs, uint64_t* out_hash) {
    (void)min_batch;
    ServeMockDrainCtx* m = (ServeMockDrainCtx*)ctx;
    m->drained_called = 1;
    if (out_obs)  *out_obs  = (m->drain_rc > 0) ? 16u : 0u;
    if (out_hash) *out_hash = (m->drain_rc > 0) ? SCAR_QW4_RRR_DRAIN_HASH_BASE : 0ULL;
    return m->drain_rc;
}

static int serve_selftest_auto_rrr_fail_closed(void) {
    ScarQw4PrefixCache* pc = scar_qw4_prefix_cache_create(2u, 1024u * 1024u);
    if (pc == NULL) return 0;
    const struct {
        int      drain_rc;
        uint64_t fp_after;
        int      exp_rc;
        uint32_t exp_obs;
        int      exp_mut;
        uint64_t exp_ep;
        int      exp_resets;
    } cases[4] = {
        {  1, 0x22ULL,  1, 16u, 1, 1ULL, 0 }, /* 1. Happy path (reset=0): mints, syncs, bumps epoch, 0 reset_state */
        {  1, 0ULL,    -2, 16u, 1, 1ULL, 1 }, /* 2. Sync failure (-2): fail-closed reset_state despite reset=0 */
        { -1, 0x33ULL, -1,  0u, 1, 1ULL, 1 }, /* 3. Partial mutation (-1 + changed fp): fail-closed reset_state */
        { -1, 0x11ULL, -1,  0u, 0, 0ULL, 0 }  /* 4. Clean failure (-1 + unchanged fp): mutated==0, 0 reset_state */
    };
    int ok = 1;
    for (size_t i = 0u; i < 4u; ++i) {
        ServeMockDrainCtx ctx = { cases[i].drain_rc, 0x11ULL, cases[i].fp_after, 0xAAULL, 0, 0 };
        ScarQw4BackendOps ops;
        memset(&ops, 0, sizeof(ops));
        ops.ctx = &ctx; ops.state_geom_hash = serve_mock_geom_hash;
        ops.uscar_fingerprint = serve_mock_uscar_fp; ops.reset_state = serve_mock_reset_state;
        ops.uscar_drain_biorth = serve_mock_drain_biorth;
        uint64_t ep = 0ULL, dh = 0ULL; uint32_t obs = 0u; int mut = 0;
        int rc = scar_qw4_tool_run_auto_rrr_drain(&ops, pc, &ep, 0, &obs, &dh, &mut);
        if (rc != cases[i].exp_rc || obs != cases[i].exp_obs || mut != cases[i].exp_mut ||
            ep != cases[i].exp_ep || ctx.reset_calls != cases[i].exp_resets) {
            ok = 0;
        }
    }
    scar_qw4_prefix_cache_destroy(pc);
    return ok;
}

static int serve_selftest_run_profile_pair(
    int lfd,
    uint16_t port,
    const char* p_model,
    const char* p_bpe,
    const char* p_sdir,
    ScarQw4RingProfile profile,
    int ring_fp16,
    uint32_t ring_len,
    int phase_cold,
    int phase_warm
) {
    int pair_ok = 0;
    ScarQw4ToolEngine te_p;
    memset(&te_p, 0, sizeof(te_p));
    ScarQw4PrefixCache* cache_p = NULL;
    ScarQw4ToolOpts opts_p;
    scar_qw4_tool_opts_init(&opts_p);
    opts_p.model_path       = p_model;
    opts_p.bpe_path         = p_bpe;
    opts_p.ring_profile     = profile;
    opts_p.cfg.ring_fp16    = ring_fp16;
    opts_p.cfg.ring_len     = ring_len;
    opts_p.cfg.biorth_slots = 8u;
    opts_p.cfg.sink_len     = 2u;
    if (scar_qw4_tool_open_engine("scar-qw4-serve:", &opts_p, &te_p) != 0) goto done;

    cache_p = scar_qw4_prefix_cache_create(4u, 64ULL * 1024ULL * 1024ULL);
    if (cache_p == NULL ||
        scar_qw4_prefix_cache_attach_disk_dir(
            cache_p, p_sdir, 8u, 128ULL * 1024ULL * 1024ULL,
            te_p.ops.state_geom_hash(te_p.ops.ctx),
            te_p.ops.uscar_fingerprint(te_p.ops.ctx),
            te_p.ops.state_snapshot_bytes(te_p.ops.ctx)) != 0) {
        goto done;
    }
    ServeState st_p;
    memset(&st_p, 0, sizeof(st_p));
    st_p.ops                = te_p.ops;
    (void)st_p.ops.get_info(st_p.ops.ctx, &st_p.info);
    st_p.bpe                = st_p.ops.get_bpe(st_p.ops.ctx);
    st_p.cache              = cache_p;
    st_p.model_name         = "qwen4-selftest";
    st_p.default_max_tokens = 16u;
    st_p.max_body_bytes     = 65536u;
    st_p.base_inv_temp      = 1.0f;
    st_p.base_vacuum_kappa  = 0.0f;
    st_p.base_anti_loop     = 0.0f;
    st_p.think_cycle_brake  = opts_p.think_cycle_brake;
    st_p.init_state_bytes   = st_p.ops.state_bytes(st_p.ops.ctx);
    if (!serve_selftest_run_phase(lfd, port, &st_p, phase_cold)) goto done;

    scar_qw4_prefix_cache_destroy(cache_p);
    cache_p = scar_qw4_prefix_cache_create(4u, 64ULL * 1024ULL * 1024ULL);
    if (cache_p == NULL ||
        scar_qw4_prefix_cache_attach_disk_dir(
            cache_p, p_sdir, 8u, 128ULL * 1024ULL * 1024ULL,
            te_p.ops.state_geom_hash(te_p.ops.ctx),
            te_p.ops.uscar_fingerprint(te_p.ops.ctx),
            te_p.ops.state_snapshot_bytes(te_p.ops.ctx)) != 0) {
        goto done;
    }
    st_p.cache = cache_p;
    pair_ok = serve_selftest_run_phase(lfd, port, &st_p, phase_warm);
done:
    if (cache_p != NULL) {
        (void)scar_qw4_prefix_cache_purge(cache_p, 0, 0, 0ULL, 0ULL);
        scar_qw4_prefix_cache_destroy(cache_p);
    }
    scar_qw4_tool_close_engine(&te_p);
    return pair_ok;
}

typedef struct {
    uint32_t recent[16];
    uint32_t n_rec;
    uint32_t vocab_size;
    float    anti_loop_pen;
    uint32_t post_close_tok;
    int      saw_close_readout;
} ServeR2MockCtx;

static int serve_r2_mock_clear_recent(void* ctx) {
    ServeR2MockCtx* m = (ServeR2MockCtx*)ctx;
    m->n_rec = 0u;
    return 0;
}

static int serve_r2_mock_step_ex(
    void* ctx,
    uint32_t token_id,
    uint32_t flags,
    float* out_logits_opt,
    ScarQw4StepMetrics* out_m
) {
    ServeR2MockCtx* m = (ServeR2MockCtx*)ctx;
    if (m->n_rec < 16u) m->recent[m->n_rec++] = token_id;
    if (out_m != NULL) memset(out_m, 0, sizeof(*out_m));
    if ((flags & SCAR_QW4_STEP_SKIP_READOUT) != 0u) return 0;
    if (out_logits_opt != NULL) {
        for (uint32_t t = 0u; t < m->vocab_size; ++t) out_logits_opt[t] = -100.0f;
        if (token_id == 259u) {
            out_logits_opt[(uint32_t)'x'] = 10.0f;
            if (out_m != NULL) { out_m->chosen_token = (uint32_t)'x'; out_m->support_size = 1u; out_m->max_prob = 1.0f; }
        } else {
            m->saw_close_readout = 1;
            out_logits_opt[(uint32_t)'<'] = 5.0f;
            out_logits_opt[(uint32_t)' '] = 4.0f;
            int lt_in_rec = 0;
            for (uint32_t i = 0u; i < m->n_rec; ++i) {
                if (m->recent[i] == (uint32_t)'<') { lt_in_rec = 1; break; }
            }
            const float lt_s = 5.0f - (lt_in_rec ? m->anti_loop_pen : 0.0f);
            if (out_m != NULL) {
                out_m->chosen_token = (lt_s >= 4.0f) ? (uint32_t)'<' : (uint32_t)' ';
                out_m->support_size = 1u;
                out_m->max_prob     = 1.0f;
            }
        }
    }
    return 0;
}

static int serve_r2_mock_on_tok(
    uint32_t token_id,
    const uint8_t* bytes,
    uint32_t n_bytes,
    int is_forced,
    const ScarQw4StepMetrics* m,
    void* user_ctx
) {
    (void)bytes; (void)n_bytes; (void)m;
    ServeR2MockCtx* ctx = (ServeR2MockCtx*)user_ctx;
    if (!is_forced && token_id != 259u) ctx->post_close_tok = token_id;
    return 0;
}

static int serve_selftest_r2_hardening(void) {
    /* 1. R2-2: Partial HTTP body (header tail + recv chunk) followed by premature EOF -> 400 + scrubbed free */
    int sv[2] = { -1, -1 };
    if (socketpair(AF_UNIX, SOCK_STREAM, 0, sv) != 0) return 0;
    const char* p1 =
        "POST /v1/scar/uscar/remember HTTP/1.1\r\nHost: localhost\r\n"
        "Content-Type: application/json\r\nContent-Length: 64\r\n\r\n{\"secret\":";
    const char* p2 = "\"ORION7749\"";
    if (serve_send_all(sv[0], p1, strlen(p1)) != 0 || serve_send_all(sv[0], p2, strlen(p2)) != 0) {
        close(sv[0]); close(sv[1]); return 0;
    }
    close(sv[0]);
    ServeHttpReq preq;
    int prc = serve_read_http_request(sv[1], 4096u, &preq);
    close(sv[1]);
    if (prc != 400 || preq.body != NULL || preq.body_len != 0u) {
        serve_http_req_free(&preq);
        fprintf(stderr, "scar-qw4-serve --self-test: R2-2 partial HTTP body EOF test failed (rc=%d)\n", prc);
        return 0;
    }

    /* 1b. R3-3: Oversized Content-Length (413) with inline GDPR secret in header packet scrubs hbuf & fails closed */
    if (socketpair(AF_UNIX, SOCK_STREAM, 0, sv) != 0) return 0;
    const char* p413 =
        "POST /v1/scar/uscar/remember HTTP/1.1\r\nHost: localhost\r\n"
        "Content-Type: application/json\r\nContent-Length: 999999\r\n\r\n"
        "{\"user\":\"alice@gdpr\",\"text\":\"ORION_SECRET_413\"}";
    if (serve_send_all(sv[0], p413, strlen(p413)) != 0) {
        close(sv[0]); close(sv[1]); return 0;
    }
    close(sv[0]);
    ServeHttpReq req413;
    int rc413 = serve_read_http_request(sv[1], 4096u, &req413);
    close(sv[1]);
    if (rc413 != 413 || req413.body != NULL || req413.body_len != 0u) {
        serve_http_req_free(&req413);
        fprintf(stderr, "scar-qw4-serve --self-test: R3-3 413 inline-body scrub test failed (rc=%d)\n", rc413);
        return 0;
    }

    /* 2. R2-1: force_close_think_ex with use_grammar pushes ALL close_toks[0..n_close-1] (incl. close_toks[0]=='<') */
    const uint32_t V = 260u;
    static const char* const kSp[4] = { "<|im_start|>", "<|im_end|>", "<|endoftext|>", "<think>" };
    uint32_t offs[261];
    uint8_t  strs[512];
    uint32_t cur = 0u;
    for (uint32_t i = 0u; i < V; ++i) {
        offs[i] = cur;
        if (i < 256u) {
            strs[cur++] = (uint8_t)i;
        } else {
            const char* sp = kSp[i - 256u];
            uint32_t sl = (uint32_t)strlen(sp);
            memcpy(strs + cur, sp, sl);
            cur += sl;
        }
    }
    offs[V] = cur;
    size_t bsz = scar_bpe_pack_to_buf(V, 0u, 256u, 257u, offs, strs, cur, NULL, NULL, 0u);
    uint8_t* bbuf = (uint8_t*)malloc(bsz);
    if (bbuf == NULL) return 0;
    ScarBpeView bpe;
    if (scar_bpe_pack_to_buf(V, 0u, 256u, 257u, offs, strs, cur, NULL, bbuf, bsz) != bsz ||
        scar_bpe_view_bind(bbuf, bsz, 1, &bpe) != 0) {
        free(bbuf);
        return 0;
    }
    const char* req_j =
        "{\"messages\":[{\"role\":\"user\",\"content\":\"call\"}],\"enable_thinking\":true,"
        "\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"ping\",\"parameters\":{}}}],"
        "\"tool_choice\":\"required\"}";
    ScarQw4ChatRequest creq;
    if (scar_qw4_parse_chat_request_json((const uint8_t*)req_j, strlen(req_j), 16u, &creq, NULL, 0u) != 0) {
        free(bbuf);
        return 0;
    }
    ScarQw4GrammarSampler* gs = scar_qw4_grammar_create_for_request(&creq, V, 16.0f, 0.0f, 0.0f, 3.0f, 0, NULL, 0u);
    if (gs == NULL) {
        scar_qw4_chat_request_free(&creq);
        free(bbuf);
        return 0;
    }
    ServeR2MockCtx mctx;
    memset(&mctx, 0, sizeof(mctx));
    mctx.vocab_size    = V;
    mctx.anti_loop_pen = 3.0f;
    ScarQw4BackendOps mops;
    memset(&mops, 0, sizeof(mops));
    mops.ctx                 = &mctx;
    mops.step_token_ex       = serve_r2_mock_step_ex;
    mops.clear_recent_tokens = serve_r2_mock_clear_recent;

    ScarQw4LiveThinkRouter trt;
    scar_qw4_live_think_router_init(&trt, NULL, 1);
    scar_qw4_live_think_router_configure_brake(&trt, 1u, 0, 1);

    float lbuf[260];
    for (uint32_t t = 0u; t < V; ++t) lbuf[t] = -100.0f;
    lbuf[259u] = 10.0f; /* Token #0: <think> */
    ScarQw4ToolGenParams gp;
    memset(&gp, 0, sizeof(gp));
    gp.ops                        = &mops;
    gp.bpe_opt                    = &bpe;
    gp.think_rt                   = &trt;
    gp.max_tokens                 = 12u; /* 1 (<think>) + 10 (</think>\n\n) + 1 (post-close) */
    gp.init_metrics.chosen_token  = 259u;
    gp.init_metrics.support_size  = 1u;
    gp.init_metrics.max_prob      = 1.0f;
    gp.grammar_opt                = gs;
    gp.logits_buf_opt             = lbuf;
    gp.vocab_size                 = V;
    gp.on_token                   = serve_r2_mock_on_tok;
    gp.user_ctx                   = &mctx;

    ScarQw4ToolGenStats gst;
    int grc = scar_qw4_tool_generate_loop(&gp, &gst);
    scar_qw4_grammar_destroy(gs);
    scar_qw4_chat_request_free(&creq);
    free(bbuf);
    if (grc != 0 || gst.think_brake_fired != 1u || !mctx.saw_close_readout || mctx.post_close_tok != (uint32_t)' ') {
        fprintf(stderr, "scar-qw4-serve --self-test: R2-1 force_close_think_ex grammar recent_tokens sync failed "
                "(rc=%d brake=%u post=%u)\n", grc, gst.think_brake_fired, mctx.post_close_tok);
        return 0;
    }
    return 1;
}

static int serve_run_self_test(void) {
    if (!serve_selftest_r2_hardening()) return 1;
    const unsigned long pid = (unsigned long)getpid();
    char p_model[512], p_bpe[512], p_uscar[512], p_uscar3[512], p_uscar9[512], p_sdir[512], p_sdir4[512], p_sdir6[512];
    if (scar_fmt_tmp_path(p_model,  sizeof(p_model),  "scar_qw4_serve_st_%lu.qw4.scar", pid) != 0 ||
        scar_fmt_tmp_path(p_bpe,    sizeof(p_bpe),    "scar_qw4_serve_st_%lu.bpe.scar", pid) != 0 ||
        scar_fmt_tmp_path(p_uscar,  sizeof(p_uscar),  "scar_qw4_serve_st_%lu.uscar",    pid) != 0 ||
        scar_fmt_tmp_path(p_uscar3, sizeof(p_uscar3), "scar_qw4_serve_st3_%lu.uscar",   pid) != 0 ||
        scar_fmt_tmp_path(p_uscar9, sizeof(p_uscar9), "scar_qw4_serve_st9_%lu.uscar",   pid) != 0 ||
        scar_fmt_tmp_path(p_sdir,   sizeof(p_sdir),   "scar_qw4_serve_st_dir_%lu",      pid) != 0 ||
        scar_fmt_tmp_path(p_sdir4,  sizeof(p_sdir4),  "scar_qw4_serve_st_dir4_%lu",     pid) != 0 ||
        scar_fmt_tmp_path(p_sdir6,  sizeof(p_sdir6),  "scar_qw4_serve_st_dir6_%lu",     pid) != 0) {
        return 1;
    }
    (void)unlink(p_model);
    (void)unlink(p_bpe);
    (void)unlink(p_uscar);
    (void)unlink(p_uscar3);
    (void)unlink(p_uscar9);
    (void)rmdir(p_sdir);
    (void)rmdir(p_sdir4);
    (void)rmdir(p_sdir6);

    int ok = 0;
    int lfd = -1;
    ScarQw4SelfTestEnvGuard env_guard;
    scar_qw4_tool_selftest_env_clear(&env_guard);
    ScarQw4ToolEngine te;
    memset(&te, 0, sizeof(te));
    ScarQw4ToolEngine te3;
    memset(&te3, 0, sizeof(te3));
    ScarQw4PrefixCache* cache = NULL;

    if (scar_qw4_tool_build_mini_fixture(p_model, p_bpe, p_uscar, 264u) != 0) {
        fprintf(stderr, "scar-qw4-serve --self-test: fixture build failed\n");
        goto cleanup;
    }

    ScarQw4ToolOpts opts;
    scar_qw4_tool_opts_init(&opts);
    opts.model_path = p_model;
    opts.bpe_path   = p_bpe;
    opts.uscar_path = p_uscar;
    opts.cfg.ring_len     = 16u;
    opts.cfg.biorth_slots = 8u;
    opts.cfg.sink_len     = 2u;

    if (scar_qw4_tool_open_engine("scar-qw4-serve:", &opts, &te) != 0) {
        goto cleanup;
    }
    cache = scar_qw4_prefix_cache_create(4u, 64ULL * 1024ULL * 1024ULL);
    if (cache == NULL ||
        scar_qw4_prefix_cache_attach_disk_dir(
            cache, p_sdir, 8u, 128ULL * 1024ULL * 1024ULL,
            te.ops.state_geom_hash(te.ops.ctx),
            te.ops.uscar_fingerprint(te.ops.ctx),
            te.ops.state_snapshot_bytes(te.ops.ctx)) != 0) {
        goto cleanup;
    }

    ServeState st;
    memset(&st, 0, sizeof(st));
    st.ops                = te.ops;
    (void)st.ops.get_info(st.ops.ctx, &st.info);
    st.bpe                = st.ops.get_bpe(st.ops.ctx);
    st.cache              = cache;
    st.model_name         = "qwen4-selftest";
    st.default_max_tokens = 16u;
    st.max_body_bytes     = 65536u;
    st.base_inv_temp      = 1.0f;
    st.base_vacuum_kappa  = 0.0f;
    st.base_anti_loop     = 0.0f;
    st.think_cycle_brake  = opts.think_cycle_brake;
    st.init_state_bytes   = st.ops.state_bytes(st.ops.ctx);

    lfd = socket(AF_INET, SOCK_STREAM, 0);
    if (lfd < 0) goto cleanup;
    int reuse = 1;
    (void)setsockopt(lfd, SOL_SOCKET, SO_REUSEADDR, &reuse, sizeof(reuse));
    struct sockaddr_in sa;
    memset(&sa, 0, sizeof(sa));
    sa.sin_family = AF_INET;
    sa.sin_port   = 0; /* OS-assigned ephemeral port */
    if (inet_pton(AF_INET, "127.0.0.1", &sa.sin_addr) != 1 ||
        bind(lfd, (struct sockaddr*)&sa, sizeof(sa)) != 0 || listen(lfd, 8) != 0) goto cleanup;
    socklen_t slen = sizeof(sa);
    if (getsockname(lfd, (struct sockaddr*)&sa, &slen) != 0) goto cleanup;
    uint16_t port = ntohs(sa.sin_port);

    /* Phase 1: populates RAM + persisted SCARQW4P v1 files in p_sdir */
    if (!serve_selftest_run_phase(lfd, port, &st, 1)) goto cleanup;

    /* Simulate clean server restart: destroy RAM cache (disk files MUST survive!), attach fresh cache! */
    scar_qw4_prefix_cache_destroy(cache);
    cache = scar_qw4_prefix_cache_create(4u, 64ULL * 1024ULL * 1024ULL);
    if (cache == NULL ||
        scar_qw4_prefix_cache_attach_disk_dir(
            cache, p_sdir, 8u, 128ULL * 1024ULL * 1024ULL,
            te.ops.state_geom_hash(te.ops.ctx),
            te.ops.uscar_fingerprint(te.ops.ctx),
            te.ops.state_snapshot_bytes(te.ops.ctx)) != 0) {
        goto cleanup;
    }
    st.cache = cache;

    /* Phase 2: verifies warm disk_cache_hits==1 post-restart + CSRF/405/400 + live GDPR wipe + cache clear */
    if (!serve_selftest_run_phase(lfd, port, &st, 2)) goto cleanup;

    /* Phase 3 (Step 2C / Wave S1 B1): --auto-rrr post-turn Biorth -> .uscar v2 drain + Regime A PrefixCache HIT + GDPR wipe */
    {
        ScarQw4ToolOpts opts3;
        scar_qw4_tool_opts_init(&opts3);
        opts3.model_path       = p_model;
        opts3.bpe_path         = p_bpe;
        opts3.uscar_path       = p_uscar3;
        opts3.uscar_create     = 1;
        opts3.cfg.ring_len     = 24u; /* >= SCAR_QW4_RING_ATTN_MIN_AGE (16) so ring tokens accumulate non-local Q15 salience */
        opts3.cfg.biorth_slots = 16u; /* Realistic Gram competition vs hd=16 (matching Gate 27p) under Wave 2G-2 non-rotting age_factor */
        opts3.cfg.sink_len     = 2u;
        opts3.cfg.surp_thresh  = 0.0f;
        if (scar_qw4_tool_open_engine("scar-qw4-serve:", &opts3, &te3) != 0) goto cleanup;

        ScarQw4PrefixCache* cache3 = scar_qw4_prefix_cache_create(4u, 64ULL * 1024ULL * 1024ULL);
        if (cache3 == NULL) goto cleanup;

        ServeState st3;
        memset(&st3, 0, sizeof(st3));
        st3.ops                = te3.ops;
        (void)st3.ops.get_info(st3.ops.ctx, &st3.info);
        st3.bpe                = st3.ops.get_bpe(st3.ops.ctx);
        st3.cache              = cache3;
        st3.model_name         = "qwen4-selftest";
        st3.default_max_tokens = 16u;
        st3.max_body_bytes     = 65536u;
        st3.base_inv_temp      = 1.0f;
        st3.base_vacuum_kappa  = 0.0f;
        st3.base_anti_loop     = 0.0f;
        st3.think_cycle_brake  = opts3.think_cycle_brake;
        st3.init_state_bytes   = st3.ops.state_bytes(st3.ops.ctx);
        st3.auto_rrr_drain     = 1;

        int p3_ok = serve_selftest_run_phase(lfd, port, &st3, 3);
        scar_qw4_prefix_cache_destroy(cache3);
        if (!p3_ok) goto cleanup;
    }

    /* Phase 3b (Wave S1 B1): Direct mock unit checks for scar_qw4_tool_run_auto_rrr_drain fail-closed paths */
    if (!serve_selftest_auto_rrr_fail_closed()) {
        fprintf(stderr, "scar-qw4-serve --self-test: auto-rrr fail-closed mock checks failed\n");
        goto cleanup;
    }

    /* Phase 9 (Wave U1): --auto-rrr + --ring-profile think + enable_thinking:true Turn-2 Regime B PrefixCache HIT */
    {
        ScarQw4ToolEngine te9;
        memset(&te9, 0, sizeof(te9));
        ScarQw4ToolOpts opts9;
        scar_qw4_tool_opts_init(&opts9);
        opts9.model_path       = p_model;
        opts9.bpe_path         = p_bpe;
        opts9.uscar_path       = p_uscar9;
        opts9.uscar_create     = 1;
        opts9.ring_profile     = SCAR_QW4_RING_PROFILE_THINK;
        opts9.cfg.ring_len     = 48u;
        opts9.cfg.biorth_slots = 16u;
        opts9.cfg.sink_len     = 2u;
        opts9.cfg.surp_thresh  = 0.0f;
        if (scar_qw4_tool_open_engine("scar-qw4-serve:", &opts9, &te9) != 0) goto cleanup;

        ScarQw4PrefixCache* cache9 = scar_qw4_prefix_cache_create(4u, 64ULL * 1024ULL * 1024ULL);
        if (cache9 == NULL) {
            scar_qw4_tool_close_engine(&te9);
            goto cleanup;
        }
        ServeState st9;
        memset(&st9, 0, sizeof(st9));
        st9.ops                = te9.ops;
        (void)st9.ops.get_info(st9.ops.ctx, &st9.info);
        st9.bpe                = st9.ops.get_bpe(st9.ops.ctx);
        st9.cache              = cache9;
        st9.model_name         = "qwen4-selftest";
        st9.default_max_tokens = 16u;
        st9.max_body_bytes     = 65536u;
        st9.base_inv_temp      = 1.0f;
        st9.think_cycle_brake  = opts9.think_cycle_brake;
        st9.think_budget       = 2u;
        st9.init_state_bytes   = st9.ops.state_bytes(st9.ops.ctx);
        st9.auto_rrr_drain     = 1;

        int p9_ok = serve_selftest_run_phase(lfd, port, &st9, 9);
        scar_qw4_prefix_cache_destroy(cache9);
        scar_qw4_tool_close_engine(&te9);
        if (!p9_ok) goto cleanup;
    }

    /* Phase 4 & 5 (Wave 2D-1): --ring-profile agent (K=3 [Ctx, Tool, Think]) + SCARQW4P v2 warm restart */
    if (!serve_selftest_run_profile_pair(lfd, port, p_model, p_bpe, p_sdir4,
                                         SCAR_QW4_RING_PROFILE_AGENT, 0, 24u, 4, 5)) {
        goto cleanup;
    }
    /* Phase 6 & 7 (Wave 2D-2): --ring-profile agent-pro (K=5) + --ring-fp16 + SCARQW4P v3 warm restart */
    if (!serve_selftest_run_profile_pair(lfd, port, p_model, p_bpe, p_sdir6,
                                         SCAR_QW4_RING_PROFILE_AGENT_PRO, 1, 32u, 6, 7)) {
        goto cleanup;
    }
    /* Phase 8 (Wave 2D-3): Elastic Bank-0 + Multi-Bucket Biorth (kb=2) + m_8 Auto-Temp + Reactive Brake */
    {
        ScarQw4ToolEngine te8;
        memset(&te8, 0, sizeof(te8));
        ScarQw4ToolOpts opts8;
        scar_qw4_tool_opts_init(&opts8);
        opts8.model_path             = p_model;
        opts8.bpe_path               = p_bpe;
        opts8.ring_profile           = SCAR_QW4_RING_PROFILE_AGENT_PRO;
        opts8.cfg.ring_fp16          = 1;
        opts8.cfg.ring_elastic       = 1;
        opts8.cfg.hier_prune         = 1;
        opts8.cfg.ring_len           = 64u;
        opts8.cfg.biorth_slots       = 16u;
        opts8.cfg.biorth_buckets     = 2u;
        opts8.biorth_buckets_set     = 1;
        opts8.cfg.sink_len           = 2u;
        opts8.cfg.auto_cap_gain      = 1.5f;
        opts8.cfg.reactive_anti_loop = 1;
        opts8.think_budget           = 2u;
        /* Wave 2C fail-closed check: retired Exp-6 hier_prune=1 MUST be rejected by engine validator */
        if (scar_qw4_tool_open_engine("scar-qw4-serve:", &opts8, &te8) == 0) {
            scar_qw4_tool_close_engine(&te8);
            goto cleanup;
        }
        opts8.cfg.hier_prune         = 0;
        if (scar_qw4_tool_open_engine("scar-qw4-serve:", &opts8, &te8) == 0) {
            ServeState st8;
            memset(&st8, 0, sizeof(st8));
            st8.ops                = te8.ops;
            (void)st8.ops.get_info(st8.ops.ctx, &st8.info);
            st8.bpe                = st8.ops.get_bpe(st8.ops.ctx);
            st8.model_name         = "qwen4-selftest";
            st8.default_max_tokens = 16u;
            st8.max_body_bytes     = 65536u;
            st8.base_inv_temp      = 1.0f;
            st8.auto_cap_gain      = opts8.cfg.auto_cap_gain;
            st8.reactive_anti_loop = opts8.cfg.reactive_anti_loop;
            st8.think_cycle_brake  = opts8.think_cycle_brake;
            st8.think_budget       = opts8.think_budget;
            st8.init_state_bytes   = st8.ops.state_bytes(st8.ops.ctx);
            ok = serve_selftest_run_phase(lfd, port, &st8, 8);
            scar_qw4_tool_close_engine(&te8);
        }
    }

    /* Phase 10 (Wave 1B-A & 1B-B): Auto co-located <state-dir>/memory.uscar + GDPR "user" + Grammar PDA HTTP E2E */
    if (ok) {
        ok = 0;
        char p_sdir10[256], p_mem10[320];
        if (scar_fmt_tmp_path(p_sdir10, sizeof(p_sdir10), "scar_qw4_srv_sdir10_%lu", (unsigned long)getpid()) == 0 &&
            snprintf(p_mem10, sizeof(p_mem10), "%s/%s", p_sdir10, SCAR_QW4_STATE_DIR_USCAR_FILENAME) < (int)sizeof(p_mem10)) {
            (void)unlink(p_mem10);
            (void)rmdir(p_sdir10);
            ScarQw4ToolEngine te10;
            memset(&te10, 0, sizeof(te10));
            ScarQw4ToolOpts opts10;
            scar_qw4_tool_opts_init(&opts10);
            opts10.model_path           = p_model;
            opts10.bpe_path             = p_bpe;
            opts10.state_dir            = p_sdir10;
            opts10.auto_state_dir_uscar = 1;
            opts10.cfg.ring_len         = 32u;
            opts10.cfg.biorth_slots     = 8u;
            opts10.cfg.sink_len         = 2u;
            if (scar_qw4_tool_open_engine("scar-qw4-serve:", &opts10, &te10) == 0) {
                ScarQw4PrefixCache* cache10 = NULL;
                if (scar_qw4_tool_open_prefix_cache("scar-qw4-serve:", &opts10, &te10, 4u, 64u, &cache10) == 0) {
                    ServeState st10;
                    memset(&st10, 0, sizeof(st10));
                    st10.ops                = te10.ops;
                    (void)st10.ops.get_info(st10.ops.ctx, &st10.info);
                    st10.bpe                = st10.ops.get_bpe(st10.ops.ctx);
                    st10.cache              = cache10;
                    st10.model_name         = "qwen4-selftest";
                    st10.default_max_tokens = 16u;
                    st10.max_body_bytes     = 65536u;
                    st10.base_inv_temp      = 1.0f;
                    st10.think_cycle_brake  = opts10.think_cycle_brake;
                    st10.init_state_bytes   = st10.ops.state_bytes(st10.ops.ctx);
                    if (st10.info.has_uscar != 0u) {
                        ok = serve_selftest_run_phase(lfd, port, &st10, 10);
                    }
                    (void)scar_qw4_prefix_cache_purge(cache10, 0, 0, 0ULL, 0ULL);
                    scar_qw4_prefix_cache_destroy(cache10);
                }
                scar_qw4_tool_close_engine(&te10);
            }
            (void)unlink(p_mem10);
            (void)rmdir(p_sdir10);
        }
    }

cleanup:
    if (lfd >= 0) close(lfd);
    if (cache != NULL) {
        (void)scar_qw4_prefix_cache_purge(cache, 0, 0, 0ULL, 0ULL);
        scar_qw4_prefix_cache_destroy(cache);
    }
    scar_qw4_tool_close_engine(&te3);
    scar_qw4_tool_close_engine(&te);
    scar_qw4_tool_selftest_env_restore(&env_guard);
    (void)rmdir(p_sdir6);
    (void)rmdir(p_sdir4);
    (void)rmdir(p_sdir);
    (void)unlink(p_model);
    (void)unlink(p_bpe);
    (void)unlink(p_uscar);
    (void)unlink(p_uscar3);
    (void)unlink(p_uscar9);
    if (!ok) return 1;
    printf("[scar-qw4-serve] --self-test PASS (HTTP/1.1 + SSE + SCARQW4P v1/v2/v3 warm-restart + K=3/K=5 agent-pro + ring-fp16 + elastic/biorth-kb2/m8/brake + auto-RRR + GDPR <1ms wipe)\n");
    return 0;
}

/* ============================================================================
 * 5. Main Entry Point
 * ============================================================================ */

int main(int argc, char** argv) {
    (void)signal(SIGPIPE, SIG_IGN);

    ScarQw4ToolOpts opts;
    scar_qw4_tool_opts_init(&opts);
    /* Wave S2 (B6.1) + Wave 1B-A: Server defaults to THINK multi-bank profile, 1536 think budget, and
     * co-located <state-dir>/memory.uscar when --state-dir is provided without explicit --uscar. */
    opts.ring_profile         = SCAR_QW4_RING_PROFILE_THINK;
    opts.think_budget         = SCAR_QW4_DEFAULT_SERVE_THINK_BUDGET;
    opts.auto_state_dir_uscar = 1;
    const char* host_str      = "127.0.0.1";
    uint32_t port_u32         = 8080u;
    const char* model_name    = "qwen4-35b-scache";
    uint32_t cache_entries    = 3u;
    uint32_t cache_mb         = 512u;
    int      allow_remote_adm = 0;
    uint32_t max_tokens       = SCAR_QW4_AGENT_DEFAULT_MAX_TOKENS;
    uint32_t max_body         = SCAR_SERVE_DEFAULT_MAX_BODY;

    for (int i = 1; i < argc; ++i) {
        const char* a = argv[i];
        if (scar_cli_is_help_arg(a)) {
            serve_print_usage();
            return 0;
        }
        int crc = scar_qw4_tool_parse_common_opt("scar-qw4-serve:", argc, argv, &i, &opts);
        if (crc < 0) return 1;
        if (crc > 0) continue;

        if (strcmp(a, "--host") == 0) {
            if (++i >= argc || argv[i][0] == '\0') {
                fprintf(stderr, "scar-qw4-serve: missing value for --host\n");
                return 1;
            }
            host_str = argv[i];
        } else if (strcmp(a, "--port") == 0) {
            if (++i >= argc || scar_cli_parse_u32_bounded("scar-qw4-serve:", "--port", argv[i], 1u, 65535u, &port_u32) != 0) {
                return 1;
            }
        } else if (strcmp(a, "--model-name") == 0) {
            if (++i >= argc || argv[i][0] == '\0') {
                fprintf(stderr, "scar-qw4-serve: missing value for --model-name\n");
                return 1;
            }
            model_name = argv[i];
        } else if (strcmp(a, "--cache-entries") == 0) {
            if (++i >= argc ||
                scar_cli_parse_u32_bounded("scar-qw4-serve:", "--cache-entries", argv[i], 0u,
                                           SCAR_QW4_PREFIX_CACHE_MAX_ENTRIES, &cache_entries) != 0) {
                return 1;
            }
        } else if (strcmp(a, "--cache-mb") == 0) {
            if (++i >= argc ||
                scar_cli_parse_u32_bounded("scar-qw4-serve:", "--cache-mb", argv[i], 0u,
                                           SCAR_QW4_PREFIX_CACHE_MAX_MB, &cache_mb) != 0) {
                return 1;
            }
        } else if (strcmp(a, "--allow-remote-admin") == 0) {
            allow_remote_adm = 1;
        } else if (strcmp(a, "--max-tokens") == 0) {
            if (++i >= argc ||
                scar_cli_parse_u32_bounded("scar-qw4-serve:", "--max-tokens", argv[i], 1u,
                                           SCAR_QW4_AGENT_HARD_MAX_TOKENS, &max_tokens) != 0) {
                return 1;
            }
        } else if (strcmp(a, "--max-body-bytes") == 0) {
            if (++i >= argc ||
                scar_cli_parse_u32_bounded("scar-qw4-serve:", "--max-body-bytes", argv[i], 1024u,
                                           SCAR_SERVE_HARD_MAX_BODY, &max_body) != 0) {
                return 1;
            }
        } else {
            fprintf(stderr, "scar-qw4-serve: unknown option '%s'\n", a);
            return 1;
        }
        opts.non_selftest_opt_set = 1;
    }

    if (opts.do_self_test) {
        if (opts.non_selftest_opt_set) {
            fprintf(stderr, "scar-qw4-serve: --self-test cannot be combined with operational/model options\n");
            return 1;
        }
        return serve_run_self_test();
    }
    if (opts.model_path == NULL) {
        fprintf(stderr, "scar-qw4-serve: --model <path> is required (or pass --self-test)\n");
        return 1;
    }
    if (opts.bpe_path == NULL) {
        fprintf(stderr, "scar-qw4-serve: --bpe <path> is required for HTTP serving\n");
        return 1;
    }

    struct in_addr bind_addr;
    if (inet_pton(AF_INET, host_str, &bind_addr) != 1) {
        fprintf(stderr, "scar-qw4-serve: invalid IPv4 address for --host: '%s'\n", host_str);
        return 1;
    }
    if (((ntohl(bind_addr.s_addr) >> 24) & 0xFFu) != 127u) {
        fprintf(stderr, "scar-qw4-serve: warning: binding non-loopback host '%s' "
                        "(/v1/scar/* admin endpoints %s)\n",
                host_str, allow_remote_adm ? "ENABLED remotely" : "restricted to loopback");
    }

    ScarQw4ToolEngine te;
    if (scar_qw4_tool_open_engine("scar-qw4-serve:", &opts, &te) != 0) {
        return 1;
    }

    int want_ram_cache  = (cache_entries > 0u && cache_mb > 0u) ? 1 : 0;
    int want_disk_cache = (opts.state_dir != NULL && opts.disk_cache_entries > 0u && opts.disk_cache_mb > 0u) ? 1 : 0;
    ScarQw4PrefixCache* cache = NULL;
    if (scar_qw4_tool_open_prefix_cache("scar-qw4-serve:", &opts, &te, cache_entries, cache_mb, &cache) != 0) {
        scar_qw4_tool_close_engine(&te);
        return 1;
    }

    ServeState st;
    memset(&st, 0, sizeof(st));
    st.ops                = te.ops;
    (void)st.ops.get_info(st.ops.ctx, &st.info);
    st.bpe                = st.ops.get_bpe(st.ops.ctx);
    st.cache              = cache;
    st.model_name         = model_name;
    st.default_max_tokens = max_tokens;
    st.max_body_bytes     = (size_t)max_body;
    st.base_inv_temp      = scar_qw4_map_temp_to_tsallis_inv_temp(opts.temp);
    st.base_vacuum_kappa  = opts.cfg.vacuum_kappa;
    st.base_anti_loop     = opts.cfg.anti_loop_pen;
    st.auto_cap_gain      = opts.cfg.auto_cap_gain;
    st.think_budget       = opts.think_budget;
    /* Wave 1A + Wave 1B-A: Auto-enable lossless FP32 speculative verification (--spec-draft 7, B=8, 1.70x code-edit
     * speedup, 0.0% novel-prose overhead, 100% byte-identical) on Metal Full-ZC when --spec-draft is not explicitly
     * set and no active .uscar v2 cartridges exist (empty co-located <state-dir>/memory.uscar stays batched GPU!). */
    int has_active_uscar = 0;
    if (st.info.has_uscar != 0u && st.ops.uscar_get_stats != NULL) {
        UScarStatsV2 us_boot;
        memset(&us_boot, 0, sizeof(us_boot));
        if (st.ops.uscar_get_stats(st.ops.ctx, &us_boot) != 0 || us_boot.active_cartridges > 0u) {
            has_active_uscar = 1;
        }
    }
    if (!opts.spec_draft_set && te.use_metal && st.info.moe_lru_active == 0u && !has_active_uscar &&
        st.ops.spec_verify_tokens != NULL) {
        opts.spec_draft = 7u;
    }
    st.spec_draft         = opts.spec_draft;
    st.drafter            = (opts.spec_draft > 0u) ? scar_qw4_token_drafter_create() : NULL;
    if (opts.spec_draft > 0u && st.drafter == NULL) {
        fprintf(stderr, "scar-qw4-serve: OOM allocating speculative drafter\n");
        scar_qw4_prefix_cache_destroy(cache);
        scar_qw4_tool_close_engine(&te);
        return 1;
    }
    if (st.drafter != NULL) {
        scar_qw4_token_drafter_set_ssd_mode(st.drafter, (st.info.moe_lru_active != 0u) ? 1 : 0);
    }
    st.reactive_anti_loop = opts.cfg.reactive_anti_loop;
    st.think_cycle_brake  = opts.think_cycle_brake;
    st.init_state_bytes   = st.ops.state_bytes(st.ops.ctx);
    st.allow_remote_admin = allow_remote_adm;
    st.auto_rrr_drain     = opts.auto_rrr_drain;

    int lfd = socket(AF_INET, SOCK_STREAM, 0);
    if (lfd < 0) {
        perror("scar-qw4-serve: socket");
        scar_qw4_token_drafter_destroy(st.drafter);
        scar_qw4_prefix_cache_destroy(cache);
        scar_qw4_tool_close_engine(&te);
        return 1;
    }
    int reuse = 1;
    (void)setsockopt(lfd, SOL_SOCKET, SO_REUSEADDR, &reuse, sizeof(reuse));
    struct sockaddr_in sa;
    memset(&sa, 0, sizeof(sa));
    sa.sin_family = AF_INET;
    sa.sin_addr   = bind_addr;
    sa.sin_port   = htons((uint16_t)port_u32);
    if (bind(lfd, (struct sockaddr*)&sa, sizeof(sa)) != 0 || listen(lfd, 16) != 0) {
        perror("scar-qw4-serve: bind/listen");
        close(lfd);
        scar_qw4_token_drafter_destroy(st.drafter);
        scar_qw4_prefix_cache_destroy(cache);
        scar_qw4_tool_close_engine(&te);
        return 1;
    }

    struct sigaction sigact;
    memset(&sigact, 0, sizeof(sigact));
    sigact.sa_handler = serve_sig_handler;
    (void)sigaction(SIGINT, &sigact, NULL);
    (void)sigaction(SIGTERM, &sigact, NULL);

    printf("[scar-qw4-serve] listening on http://%s:%u | backend=%s | model=%s | d=%u L=%u V=%u | "
           "profile=%s (K=%u, ring_fp16=%u, biorth_fp16=%u, elastic=%u, kb=%u, cap_gain=%.2f, react=%u, tbrake=%u, tbud=%u) | SCache=%.2f MiB (O(1) delta_bytes=0) | snap=%.2f MiB | ram_cache=%u (%u MiB) | "
           "disk_cache=%u (%u MiB, dir=%s) | uscar=%s\n",
           host_str, port_u32, st.ops.backend_name, model_name,
           st.info.d_model, st.info.num_layers, st.info.vocab_size,
           scar_qw4_ring_profile_name_from_banks(st.info.num_ring_banks, st.info.ring_banks),
           st.info.num_ring_banks, st.info.ring_fp16, st.info.biorth_fp16, st.info.ring_elastic, st.info.biorth_buckets,
           (double)st.auto_cap_gain, st.reactive_anti_loop ? 1u : 0u, st.think_cycle_brake ? 1u : 0u, st.think_budget,
           (double)st.ops.state_bytes(st.ops.ctx) / (1024.0 * 1024.0),
           (double)st.ops.state_snapshot_bytes(st.ops.ctx) / (1024.0 * 1024.0),
           want_ram_cache ? cache_entries : 0u, want_ram_cache ? cache_mb : 0u,
           want_disk_cache ? opts.disk_cache_entries : 0u, want_disk_cache ? opts.disk_cache_mb : 0u,
           want_disk_cache ? opts.state_dir : "off",
           st.info.has_uscar ? "attached" : "none");
    fflush(stdout);

    while (!g_serve_stop) {
        int cfd = accept(lfd, NULL, NULL);
        if (cfd < 0) {
            if (errno == EINTR || errno == ECONNABORTED || errno == ECONNRESET ||
                errno == EAGAIN || errno == EWOULDBLOCK
#ifdef EPROTO
                || errno == EPROTO
#endif
            ) {
                continue;
            }
            break;
        }
        serve_handle_client(cfd, &st);
        close(cfd);
    }

    close(lfd);
    int exit_rc = 0;
    if (opts.save_state_path != NULL) {
        if (st.ops.save_state_file(st.ops.ctx, opts.save_state_path) != 0) {
            fprintf(stderr, "scar-qw4-serve: error: failed to save state snapshot to '%s'\n", opts.save_state_path);
            exit_rc = 1;
        }
    }
    scar_qw4_token_drafter_destroy(st.drafter);
    scar_qw4_prefix_cache_destroy(cache);
    scar_qw4_tool_close_engine(&te);
    return exit_rc;
}
