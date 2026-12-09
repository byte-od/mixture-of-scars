/*
 * native/src/physics/scar_deflate_sha256.c
 *
 * Pure C11 Zero-Dependency Cryptographic Provenance & Compression I/O:
 *   1. FIPS 180-4 SHA-256 + strict fail-closed RFC 8259 manifest verifier (anti-path-traversal)
 *   2. RFC 1951 DEFLATE inflater (strict complete/1-sym Huffman trees, 0-byte stored-block safe)
 *   3. RFC 1952 GZIP (.gz) reader with FHCRC, multi-member concatenation, CRC32 & ISIZE checks
 *   4. PKZIP (.zip) Central Directory extractor with strict EOCD, LFH, ZIP64/encryption & CRC32 checks
 */

#include "scar_codec_internal.h"
#include "scar_physics_lab.h"

#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ============================================================================
 * 1. FIPS 180-4 SHA-256
 * ============================================================================ */

static const uint32_t kSha256K[64] = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
    0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
    0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
    0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
    0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
};

static inline uint32_t sha_rotr(uint32_t x, uint32_t n) {
    return (x >> n) | (x << (32u - n));
}

typedef struct {
    uint32_t state[8];
    uint64_t total_len;
    uint8_t  buf[64];
    size_t   buf_len;
} ScarSha256Ctx;

static void sha256_init(ScarSha256Ctx* ctx) {
    ctx->state[0] = 0x6a09e667u;
    ctx->state[1] = 0xbb67ae85u;
    ctx->state[2] = 0x3c6ef372u;
    ctx->state[3] = 0xa54ff53au;
    ctx->state[4] = 0x510e527fu;
    ctx->state[5] = 0x9b05688cu;
    ctx->state[6] = 0x1f83d9abu;
    ctx->state[7] = 0x5be0cd19u;
    ctx->total_len = 0ULL;
    ctx->buf_len = 0u;
}

static void sha256_transform(ScarSha256Ctx* ctx, const uint8_t block[64]) {
    uint32_t w[64];
    for (int i = 0; i < 16; ++i) {
        w[i] = ((uint32_t)block[i * 4 + 0] << 24) |
               ((uint32_t)block[i * 4 + 1] << 16) |
               ((uint32_t)block[i * 4 + 2] << 8)  |
               ((uint32_t)block[i * 4 + 3]);
    }
    for (int i = 16; i < 64; ++i) {
        uint32_t s0 = sha_rotr(w[i - 15], 7u) ^ sha_rotr(w[i - 15], 18u) ^ (w[i - 15] >> 3);
        uint32_t s1 = sha_rotr(w[i - 2], 17u) ^ sha_rotr(w[i - 2], 19u) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    uint32_t a = ctx->state[0], b = ctx->state[1], c = ctx->state[2], d = ctx->state[3];
    uint32_t e = ctx->state[4], f = ctx->state[5], g = ctx->state[6], h = ctx->state[7];
    for (int i = 0; i < 64; ++i) {
        uint32_t S1 = sha_rotr(e, 6u) ^ sha_rotr(e, 11u) ^ sha_rotr(e, 25u);
        uint32_t ch = (e & f) ^ ((~e) & g);
        uint32_t t1 = h + S1 + ch + kSha256K[i] + w[i];
        uint32_t S0 = sha_rotr(a, 2u) ^ sha_rotr(a, 13u) ^ sha_rotr(a, 22u);
        uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        uint32_t t2 = S0 + maj;
        h = g; g = f; f = e; e = d + t1;
        d = c; c = b; b = a; a = t1 + t2;
    }
    ctx->state[0] += a; ctx->state[1] += b; ctx->state[2] += c; ctx->state[3] += d;
    ctx->state[4] += e; ctx->state[5] += f; ctx->state[6] += g; ctx->state[7] += h;
}

static void sha256_update(ScarSha256Ctx* ctx, const uint8_t* data, size_t len) {
    ctx->total_len += (uint64_t)len;
    size_t i = 0u;
    if (ctx->buf_len > 0u) {
        while (i < len && ctx->buf_len < 64u) {
            ctx->buf[ctx->buf_len++] = data[i++];
        }
        if (ctx->buf_len == 64u) {
            sha256_transform(ctx, ctx->buf);
            ctx->buf_len = 0u;
        }
    }
    while (i + 64u <= len) {
        sha256_transform(ctx, data + i);
        i += 64u;
    }
    while (i < len) {
        ctx->buf[ctx->buf_len++] = data[i++];
    }
}

static void sha256_final(ScarSha256Ctx* ctx, uint8_t out[32]) {
    uint64_t bit_len = ctx->total_len * 8ULL;
    ctx->buf[ctx->buf_len++] = 0x80u;
    if (ctx->buf_len > 56u) {
        while (ctx->buf_len < 64u) ctx->buf[ctx->buf_len++] = 0u;
        sha256_transform(ctx, ctx->buf);
        ctx->buf_len = 0u;
    }
    while (ctx->buf_len < 56u) ctx->buf[ctx->buf_len++] = 0u;
    for (int i = 0; i < 8; ++i) {
        ctx->buf[56 + i] = (uint8_t)((bit_len >> (56 - i * 8)) & 0xFFu);
    }
    sha256_transform(ctx, ctx->buf);
    for (int i = 0; i < 8; ++i) {
        out[i * 4 + 0] = (uint8_t)((ctx->state[i] >> 24) & 0xFFu);
        out[i * 4 + 1] = (uint8_t)((ctx->state[i] >> 16) & 0xFFu);
        out[i * 4 + 2] = (uint8_t)((ctx->state[i] >> 8)  & 0xFFu);
        out[i * 4 + 3] = (uint8_t)(ctx->state[i] & 0xFFu);
    }
}

void scar_sha256_compute(const uint8_t* data, size_t byte_len, uint8_t out_digest[32]) {
    if (out_digest == NULL) return;
    ScarSha256Ctx ctx;
    sha256_init(&ctx);
    if (data != NULL && byte_len > 0u) {
        sha256_update(&ctx, data, byte_len);
    }
    sha256_final(&ctx, out_digest);
}

void scar_sha256_to_hex(const uint8_t digest[32], char out_hex[65]) {
    if (digest == NULL || out_hex == NULL) return;
    static const char hex[] = "0123456789abcdef";
    for (int i = 0; i < 32; ++i) {
        out_hex[i * 2 + 0] = hex[(digest[i] >> 4) & 0xFu];
        out_hex[i * 2 + 1] = hex[digest[i] & 0xFu];
    }
    out_hex[64] = '\0';
}

int scar_sha256_file_hex(const char* path, char out_hex[65], uint64_t* out_bytes_opt) {
    if (path == NULL || out_hex == NULL) return -1;
    FILE* f = scar_fopen_regular_ro(path);
    if (!f) return -1;
    ScarSha256Ctx ctx;
    sha256_init(&ctx);
    uint8_t chunk[32768];
    uint64_t total = 0ULL;
    size_t n = 0u;
    while ((n = fread(chunk, 1u, sizeof(chunk), f)) > 0u) {
        sha256_update(&ctx, chunk, n);
        total += (uint64_t)n;
    }
    int io_err = ferror(f);
    fclose(f);
    if (io_err) return -1;
    uint8_t dig[32];
    sha256_final(&ctx, dig);
    scar_sha256_to_hex(dig, out_hex);
    if (out_bytes_opt) *out_bytes_opt = total;
    return 0;
}

/* ============================================================================
 * 1b. Strict Fail-Closed RFC 8259 Manifest Scanner + Path Traversal Guard (C4/S3-BUG-06)
 * ============================================================================ */

typedef struct {
    const char* s;
    size_t      len;
    size_t      pos;
} JsonScan;

static void js_skip_ws(JsonScan* js) {
    while (js->pos < js->len) {
        unsigned char c = (unsigned char)js->s[js->pos];
        if (c == ' ' || c == '\t' || c == '\r' || c == '\n') ++js->pos;
        else break;
    }
}

/* Parse a JSON string into out (if out != NULL); rejects control chars & truncation! */
static int js_parse_string(JsonScan* js, char* out, size_t cap) {
    js_skip_ws(js);
    if (js->pos >= js->len || js->s[js->pos] != '"') return -1;
    ++js->pos;
    size_t o = 0u;
    while (js->pos < js->len) {
        unsigned char c = (unsigned char)js->s[js->pos++];
        if (c == '"') {
            if (out != NULL && cap > 0u) out[o] = '\0';
            return 0;
        }
        if (c < 0x20u) return -1; /* Unescaped control character forbidden by RFC 8259 */
        char decoded = (char)c;
        if (c == '\\') {
            if (js->pos >= js->len) return -1;
            char esc = js->s[js->pos++];
            switch (esc) {
                case '"':  decoded = '"';  break;
                case '\\': decoded = '\\'; break;
                case '/':  decoded = '/';  break;
                case 'b':  decoded = '\b'; break;
                case 'f':  decoded = '\f'; break;
                case 'n':  decoded = '\n'; break;
                case 'r':  decoded = '\r'; break;
                case 't':  decoded = '\t'; break;
                case 'u':
                    if (js->len - js->pos < 4u) return -1;
                    for (int k = 0; k < 4; ++k) {
                        if (!isxdigit((unsigned char)js->s[js->pos + (size_t)k])) return -1;
                    }
                    js->pos += 4u;
                    decoded = '?';
                    break;
                default:
                    return -1;
            }
        }
        if (out != NULL) {
            if (o + 1u >= cap) return -1; /* Fail closed on oversized required strings! */
            out[o++] = decoded;
        }
    }
    return -1; /* Unterminated string */
}

static int js_skip_value(JsonScan* js, int depth) {
    if (depth > 32) return -1;
    js_skip_ws(js);
    if (js->pos >= js->len) return -1;
    char c = js->s[js->pos];
    if (c == '"') {
        return js_parse_string(js, NULL, 0u);
    }
    if (c == '{') {
        ++js->pos;
        js_skip_ws(js);
        if (js->pos < js->len && js->s[js->pos] == '}') { ++js->pos; return 0; }
        for (;;) {
            if (js_parse_string(js, NULL, 0u) != 0) return -1;
            js_skip_ws(js);
            if (js->pos >= js->len || js->s[js->pos] != ':') return -1;
            ++js->pos;
            if (js_skip_value(js, depth + 1) != 0) return -1;
            js_skip_ws(js);
            if (js->pos >= js->len) return -1;
            if (js->s[js->pos] == '}') { ++js->pos; return 0; }
            if (js->s[js->pos] != ',') return -1;
            ++js->pos;
        }
    }
    if (c == '[') {
        ++js->pos;
        js_skip_ws(js);
        if (js->pos < js->len && js->s[js->pos] == ']') { ++js->pos; return 0; }
        for (;;) {
            if (js_skip_value(js, depth + 1) != 0) return -1;
            js_skip_ws(js);
            if (js->pos >= js->len) return -1;
            if (js->s[js->pos] == ']') { ++js->pos; return 0; }
            if (js->s[js->pos] != ',') return -1;
            ++js->pos;
        }
    }
    if (c == 't' && js->len - js->pos >= 4u && memcmp(js->s + js->pos, "true", 4u) == 0) {
        js->pos += 4u; return 0;
    }
    if (c == 'f' && js->len - js->pos >= 5u && memcmp(js->s + js->pos, "false", 5u) == 0) {
        js->pos += 5u; return 0;
    }
    if (c == 'n' && js->len - js->pos >= 4u && memcmp(js->s + js->pos, "null", 4u) == 0) {
        js->pos += 4u; return 0;
    }
    if (c == '-' || isdigit((unsigned char)c)) {
        if (c == '-') ++js->pos;
        if (js->pos >= js->len || !isdigit((unsigned char)js->s[js->pos])) return -1;
        while (js->pos < js->len && isdigit((unsigned char)js->s[js->pos])) ++js->pos;
        if (js->pos < js->len && js->s[js->pos] == '.') {
            ++js->pos;
            if (js->pos >= js->len || !isdigit((unsigned char)js->s[js->pos])) return -1;
            while (js->pos < js->len && isdigit((unsigned char)js->s[js->pos])) ++js->pos;
        }
        if (js->pos < js->len && (js->s[js->pos] == 'e' || js->s[js->pos] == 'E')) {
            ++js->pos;
            if (js->pos < js->len && (js->s[js->pos] == '+' || js->s[js->pos] == '-')) ++js->pos;
            if (js->pos >= js->len || !isdigit((unsigned char)js->s[js->pos])) return -1;
            while (js->pos < js->len && isdigit((unsigned char)js->s[js->pos])) ++js->pos;
        }
        return 0;
    }
    return -1;
}

static int manifest_filename_is_safe(const char* fname) {
    if (fname == NULL || fname[0] == '\0' || fname[0] == '.' || fname[0] == '/') return 0;
    for (size_t i = 0u; fname[i] != '\0'; ++i) {
        unsigned char c = (unsigned char)fname[i];
        if (c < 0x20u || c == 0x7Fu || c == '/' || c == '\\') return 0;
    }
    if (strstr(fname, "..") != NULL) return 0;
    return 1;
}

int scar_physics_verify_manifest_sha256(
    const char* data_dir,
    const char* manifest_json_path,
    ScarManifestAuditResult* out_res
) {
    if (data_dir == NULL || manifest_json_path == NULL || out_res == NULL) return -1;
    memset(out_res, 0, sizeof(*out_res));
    FILE* f = scar_fopen_regular_ro(manifest_json_path);
    if (!f) return -1;
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return -1; }
    long sz = ftell(f);
    if (sz <= 0 || sz > 4 * 1024 * 1024 || fseek(f, 0, SEEK_SET) != 0) {
        fclose(f);
        return -1;
    }
    char* text = (char*)malloc((size_t)sz + 1u);
    if (!text) {
        fclose(f);
        return -1;
    }
    size_t rd = fread(text, 1u, (size_t)sz, f);
    int io_err = ferror(f);
    fclose(f);
    if (io_err || rd != (size_t)sz || memchr(text, '\0', rd) != NULL) {
        free(text);
        return -1;
    }
    text[rd] = '\0';

    JsonScan js = {text, rd, 0u};
    js_skip_ws(&js);
    if (js.pos >= js.len || js.s[js.pos] != '[') {
        free(text);
        return -1;
    }
    ++js.pos;
    js_skip_ws(&js);
    if (js.pos >= js.len || js.s[js.pos] == ']') {
        free(text);
        return -1; /* Empty manifest rejected */
    }

    int all_ok = 1;
    int syntax_ok = 1;
    for (;;) {
        js_skip_ws(&js);
        if (js.pos >= js.len || js.s[js.pos] != '{') { syntax_ok = 0; break; }
        ++js.pos;

        char fname[256];
        char expect_hex[80];
        int has_fname = 0, has_sha = 0;
        fname[0] = '\0';
        expect_hex[0] = '\0';

        js_skip_ws(&js);
        if (js.pos >= js.len || js.s[js.pos] == '}') { syntax_ok = 0; break; }
        for (;;) {
            char key[128];
            if (js_parse_string(&js, key, sizeof(key)) != 0) { syntax_ok = 0; break; }
            js_skip_ws(&js);
            if (js.pos >= js.len || js.s[js.pos] != ':') { syntax_ok = 0; break; }
            ++js.pos;
            if (strcmp(key, "filename") == 0) {
                if (has_fname || js_parse_string(&js, fname, sizeof(fname)) != 0) { syntax_ok = 0; break; }
                has_fname = 1;
            } else if (strcmp(key, "sha256") == 0) {
                if (has_sha || js_parse_string(&js, expect_hex, sizeof(expect_hex)) != 0) { syntax_ok = 0; break; }
                has_sha = 1;
            } else {
                if (js_skip_value(&js, 0) != 0) { syntax_ok = 0; break; }
            }
            js_skip_ws(&js);
            if (js.pos >= js.len) { syntax_ok = 0; break; }
            if (js.s[js.pos] == '}') { ++js.pos; break; }
            if (js.s[js.pos] != ',') { syntax_ok = 0; break; }
            ++js.pos;
        }
        if (!syntax_ok || !has_fname || !has_sha) { syntax_ok = 0; break; }

        out_res->files_expected++;
        if (!manifest_filename_is_safe(fname) || strlen(expect_hex) != 64u) {
            all_ok = 0;
        } else {
            char full_path[1024];
            int nw = snprintf(full_path, sizeof(full_path), "%s/%s", data_dir, fname);
            if (nw <= 0 || (size_t)nw >= sizeof(full_path)) {
                all_ok = 0;
            } else {
                char actual_hex[65];
                uint64_t fbytes = 0ULL;
                if (scar_sha256_file_hex(full_path, actual_hex, &fbytes) != 0) {
                    all_ok = 0;
                } else {
                    int match = 1;
                    for (int i = 0; i < 64; ++i) {
                        if (tolower((unsigned char)expect_hex[i]) != actual_hex[i]) {
                            match = 0;
                            break;
                        }
                    }
                    if (match) {
                        out_res->files_verified++;
                        out_res->total_verified_bytes += fbytes;
                    } else {
                        all_ok = 0;
                    }
                }
            }
        }

        js_skip_ws(&js);
        if (js.pos >= js.len) { syntax_ok = 0; break; }
        if (js.s[js.pos] == ']') { ++js.pos; break; }
        if (js.s[js.pos] != ',') { syntax_ok = 0; break; }
        ++js.pos;
    }
    js_skip_ws(&js);
    if (js.pos != js.len) syntax_ok = 0;

    free(text);
    out_res->all_matched = (syntax_ok && all_ok && out_res->files_expected > 0u &&
                            out_res->files_verified == out_res->files_expected) ? 1 : 0;
    return out_res->all_matched ? 0 : -1;
}

/* ============================================================================
 * 2. Pure C11 RFC 1951 DEFLATE Inflater (Strict Fail-Closed Bounds Checking)
 * ============================================================================ */

#define SCAR_HUFF_MAX_BITS 15
#define SCAR_HUFF_MAX_SYMS 320

enum {
    SCAR_HUFF_KIND_CL     = 0, /* Code-length tree: MUST be non-empty and complete (left == 0) */
    SCAR_HUFF_KIND_LITLEN = 1, /* Lit/len tree: non-empty; complete OR 1 symbol of length 1 */
    SCAR_HUFF_KIND_DIST   = 2  /* Dist tree: empty OR 1 symbol of length 1 OR complete */
};

typedef struct {
    int count[SCAR_HUFF_MAX_BITS + 1];
    uint16_t syms[SCAR_HUFF_MAX_SYMS];
} ScarHuffTree;

typedef struct {
    const uint8_t* src;
    size_t         src_len;
    size_t         pos;
    uint64_t       bitbuf;
    int            bitcnt;
} ScarBitReader;

static inline int br_ensure(ScarBitReader* br, int need) {
    while (br->bitcnt < need) {
        if (br->pos >= br->src_len) return -1;
        br->bitbuf |= ((uint64_t)br->src[br->pos++]) << br->bitcnt;
        br->bitcnt += 8;
    }
    return 0;
}

static inline int br_read_bits(ScarBitReader* br, int n, uint32_t* out) {
    if (n == 0) {
        *out = 0u;
        return 0;
    }
    if (br_ensure(br, n) != 0) return -1;
    *out = (uint32_t)(br->bitbuf & ((1ULL << n) - 1ULL));
    br->bitbuf >>= n;
    br->bitcnt -= n;
    return 0;
}

static inline void br_align_byte(ScarBitReader* br) {
    int drop = br->bitcnt & 7;
    br->bitbuf >>= drop;
    br->bitcnt -= drop;
}

/* H1/S3-BUG-09 fix: enforce RFC 1951 tree completeness & 1-symbol exceptions */
static int huff_build(ScarHuffTree* tree, const uint8_t* lengths, int num_syms, int tree_kind) {
    if (num_syms <= 0 || num_syms > SCAR_HUFF_MAX_SYMS) return -1;
    memset(tree->count, 0, sizeof(tree->count));
    int used_syms = 0;
    for (int i = 0; i < num_syms; ++i) {
        if (lengths[i] > SCAR_HUFF_MAX_BITS) return -1;
        tree->count[lengths[i]]++;
        if (lengths[i] != 0u) ++used_syms;
    }
    if (used_syms == 0) {
        return (tree_kind == SCAR_HUFF_KIND_DIST) ? 0 : -1;
    }
    int left = 1;
    for (int len = 1; len <= SCAR_HUFF_MAX_BITS; ++len) {
        left <<= 1;
        left -= tree->count[len];
        if (left < 0) return -1; /* Oversubscribed */
    }
    if (left > 0) {
        /* RFC 1951 / zlib inftrees.c: only litlen/dist with 1 symbol of length 1 may be incomplete */
        int single_len1 = (used_syms == 1 && tree->count[1] == 1);
        if (tree_kind == SCAR_HUFF_KIND_CL || !single_len1) {
            return -1;
        }
    }
    int offs[SCAR_HUFF_MAX_BITS + 1];
    offs[1] = 0;
    for (int len = 1; len < SCAR_HUFF_MAX_BITS; ++len) {
        offs[len + 1] = offs[len] + tree->count[len];
    }
    for (int sym = 0; sym < num_syms; ++sym) {
        uint8_t l = lengths[sym];
        if (l != 0u) {
            tree->syms[offs[l]++] = (uint16_t)sym;
        }
    }
    return 0;
}

static int huff_decode(ScarBitReader* br, const ScarHuffTree* tree, uint32_t* out_sym) {
    int code = 0;
    int first = 0;
    int idx = 0;
    for (int len = 1; len <= SCAR_HUFF_MAX_BITS; ++len) {
        uint32_t bit = 0u;
        if (br_read_bits(br, 1, &bit) != 0) return -1;
        code |= (int)bit;
        int cnt = tree->count[len];
        if (code - cnt < first) {
            *out_sym = tree->syms[idx + (code - first)];
            return 0;
        }
        idx += cnt;
        first = (first + cnt) << 1;
        code <<= 1;
    }
    return -1;
}

typedef struct {
    uint8_t* data;
    size_t   len;
    size_t   cap;
    size_t   max_cap;
} ScarDynOut;

static int dyn_ensure(ScarDynOut* out, size_t add) {
    if (add == 0u) return 0;
    if (add > out->max_cap || out->len > out->max_cap - add) return -1;
    size_t need = out->len + add;
    if (need <= out->cap) return 0;
    size_t new_cap = (out->cap == 0u) ? 65536u : out->cap;
    if (new_cap > out->max_cap) new_cap = out->max_cap;
    while (new_cap < need) {
        if (new_cap > out->max_cap / 2u) {
            new_cap = out->max_cap;
            break;
        }
        new_cap *= 2u;
    }
    if (new_cap < need) new_cap = need;
    uint8_t* np = (uint8_t*)realloc(out->data, new_cap);
    if (!np) return -1;
    out->data = np;
    out->cap = new_cap;
    return 0;
}

static int inflate_huff_block(ScarBitReader* br, const ScarHuffTree* litlen, const ScarHuffTree* dist_tree, ScarDynOut* out) {
    static const uint16_t len_base[29] = {
        3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31,
        35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258
    };
    static const uint8_t len_extra[29] = {
        0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2,
        3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0
    };
    static const uint16_t dist_base[30] = {
        1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193,
        257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577
    };
    static const uint8_t dist_extra[30] = {
        0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6,
        7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13
    };

    for (;;) {
        uint32_t sym = 0u;
        if (huff_decode(br, litlen, &sym) != 0) return -1;
        if (sym < 256u) {
            if (dyn_ensure(out, 1u) != 0) return -1;
            out->data[out->len++] = (uint8_t)sym;
        } else if (sym == 256u) {
            return 0;
        } else if (sym <= 285u) {
            uint32_t li = sym - 257u;
            uint32_t ex = 0u;
            if (br_read_bits(br, (int)len_extra[li], &ex) != 0) return -1;
            size_t match_len = (size_t)len_base[li] + (size_t)ex;

            uint32_t dsym = 0u;
            if (huff_decode(br, dist_tree, &dsym) != 0 || dsym >= 30u) return -1;
            uint32_t dex = 0u;
            if (br_read_bits(br, (int)dist_extra[dsym], &dex) != 0) return -1;
            size_t dist = (size_t)dist_base[dsym] + (size_t)dex;
            if (dist == 0u || dist > out->len) return -1;

            if (dyn_ensure(out, match_len) != 0) return -1;
            for (size_t k = 0u; k < match_len; ++k) {
                out->data[out->len] = out->data[out->len - dist];
                out->len++;
            }
        } else {
            return -1;
        }
    }
}

static int scar_deflate_inflate_internal(
    const uint8_t* src,
    size_t src_len,
    size_t* out_consumed_bytes,
    uint8_t** out_buf,
    size_t* out_len,
    size_t max_output_cap,
    int allow_zero_cap
) {
    if (src == NULL || out_buf == NULL || out_len == NULL) return -1;
    if (!allow_zero_cap && max_output_cap == 0u) max_output_cap = 256u * 1024u * 1024u;

    ScarBitReader br;
    br.src = src;
    br.src_len = src_len;
    br.pos = 0u;
    br.bitbuf = 0ULL;
    br.bitcnt = 0;

    ScarDynOut out;
    memset(&out, 0, sizeof(out));
    out.max_cap = max_output_cap;

    int rc = 0;
    uint32_t bfinal = 0u;
    do {
        uint32_t btype = 0u;
        if (br_read_bits(&br, 1, &bfinal) != 0 || br_read_bits(&br, 2, &btype) != 0) {
            rc = -1;
            break;
        }
        if (btype == 0u) {
            /* Stored uncompressed block */
            br_align_byte(&br);
            uint32_t lo_len = 0u, nlen = 0u;
            if (br_read_bits(&br, 16, &lo_len) != 0 || br_read_bits(&br, 16, &nlen) != 0) {
                rc = -1;
                break;
            }
            if (((lo_len ^ 0xFFFFu) & 0xFFFFu) != nlen) {
                rc = -1;
                break;
            }
            size_t extra_bytes = (size_t)(br.bitcnt / 8);
            br.pos -= extra_bytes;
            br.bitbuf = 0ULL;
            br.bitcnt = 0;
            if ((size_t)lo_len > br.src_len - br.pos) {
                rc = -1;
                break;
            }
            /* C3/S3-BUG-03 fix: NEVER call memcpy(NULL, ..., 0) on valid 0-byte stored block! */
            if (lo_len > 0u) {
                if (dyn_ensure(&out, (size_t)lo_len) != 0) {
                    rc = -1;
                    break;
                }
                memcpy(out.data + out.len, br.src + br.pos, (size_t)lo_len);
                out.len += (size_t)lo_len;
                br.pos += (size_t)lo_len;
            }
        } else if (btype == 1u) {
            /* Fixed Huffman */
            uint8_t lit_lens[288];
            uint8_t dist_lens[32];
            for (int i = 0; i <= 143; ++i) lit_lens[i] = 8u;
            for (int i = 144; i <= 255; ++i) lit_lens[i] = 9u;
            for (int i = 256; i <= 279; ++i) lit_lens[i] = 7u;
            for (int i = 280; i <= 287; ++i) lit_lens[i] = 8u;
            for (int i = 0; i < 32; ++i) dist_lens[i] = 5u;
            ScarHuffTree lt, dt;
            if (huff_build(&lt, lit_lens, 288, SCAR_HUFF_KIND_LITLEN) != 0 ||
                huff_build(&dt, dist_lens, 32, SCAR_HUFF_KIND_DIST) != 0 ||
                inflate_huff_block(&br, &lt, &dt, &out) != 0) {
                rc = -1;
                break;
            }
        } else if (btype == 2u) {
            /* Dynamic Huffman */
            static const uint8_t cl_order[19] = {
                16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15
            };
            uint32_t hlit_r = 0u, hdist_r = 0u, hclen_r = 0u;
            if (br_read_bits(&br, 5, &hlit_r) != 0 ||
                br_read_bits(&br, 5, &hdist_r) != 0 ||
                br_read_bits(&br, 4, &hclen_r) != 0) {
                rc = -1;
                break;
            }
            int hlit = (int)hlit_r + 257;
            int hdist = (int)hdist_r + 1;
            int hclen = (int)hclen_r + 4;
            if (hlit > 286 || hdist > 30) {
                rc = -1;
                break;
            }
            uint8_t cl_lens[19];
            memset(cl_lens, 0, sizeof(cl_lens));
            for (int i = 0; i < hclen; ++i) {
                uint32_t v = 0u;
                if (br_read_bits(&br, 3, &v) != 0) { rc = -1; break; }
                cl_lens[cl_order[i]] = (uint8_t)v;
            }
            if (rc != 0) break;
            ScarHuffTree cl_tree;
            if (huff_build(&cl_tree, cl_lens, 19, SCAR_HUFF_KIND_CL) != 0) { rc = -1; break; }

            uint8_t all_lens[320];
            int total_syms = hlit + hdist;
            int cur = 0;
            while (cur < total_syms) {
                uint32_t sym = 0u;
                if (huff_decode(&br, &cl_tree, &sym) != 0) { rc = -1; break; }
                if (sym < 16u) {
                    all_lens[cur++] = (uint8_t)sym;
                } else if (sym == 16u) {
                    if (cur == 0) { rc = -1; break; }
                    uint32_t rep = 0u;
                    if (br_read_bits(&br, 2, &rep) != 0) { rc = -1; break; }
                    int cnt = (int)rep + 3;
                    uint8_t prev = all_lens[cur - 1];
                    if (cur + cnt > total_syms) { rc = -1; break; }
                    for (int k = 0; k < cnt; ++k) all_lens[cur++] = prev;
                } else if (sym == 17u) {
                    uint32_t rep = 0u;
                    if (br_read_bits(&br, 3, &rep) != 0) { rc = -1; break; }
                    int cnt = (int)rep + 3;
                    if (cur + cnt > total_syms) { rc = -1; break; }
                    for (int k = 0; k < cnt; ++k) all_lens[cur++] = 0u;
                } else if (sym == 18u) {
                    uint32_t rep = 0u;
                    if (br_read_bits(&br, 7, &rep) != 0) { rc = -1; break; }
                    int cnt = (int)rep + 11;
                    if (cur + cnt > total_syms) { rc = -1; break; }
                    for (int k = 0; k < cnt; ++k) all_lens[cur++] = 0u;
                } else {
                    rc = -1;
                    break;
                }
            }
            if (rc != 0) break;
            if (all_lens[256] == 0u) { rc = -1; break; } /* EOB symbol must have code */
            ScarHuffTree lt, dt;
            if (huff_build(&lt, all_lens, hlit, SCAR_HUFF_KIND_LITLEN) != 0 ||
                huff_build(&dt, all_lens + hlit, hdist, SCAR_HUFF_KIND_DIST) != 0 ||
                inflate_huff_block(&br, &lt, &dt, &out) != 0) {
                rc = -1;
                break;
            }
        } else {
            rc = -1;
            break;
        }
    } while (!bfinal);

    if (rc != 0) {
        free(out.data);
        return -1;
    }
    br_align_byte(&br);
    size_t consumed = br.pos - (size_t)(br.bitcnt / 8);
    if (out_consumed_bytes) *out_consumed_bytes = consumed;
    if (out.data == NULL) {
        out.data = (uint8_t*)calloc(1u, 1u);
        if (out.data == NULL) return -1; /* M1/S3-BUG-03 OOM check */
    }
    *out_buf = out.data;
    *out_len = out.len;
    return 0;
}

int scar_deflate_inflate_raw(
    const uint8_t* src,
    size_t src_len,
    uint8_t** out_buf,
    size_t* out_len,
    size_t max_output_cap
) {
    return scar_deflate_inflate_internal(src, src_len, NULL, out_buf, out_len, max_output_cap, 0);
}

/* ============================================================================
 * 3. RFC 1952 GZIP Reader (FHCRC + Concatenated Members) & PKZIP Extractor
 * ============================================================================ */

static inline uint16_t rd_le16(const uint8_t* p) {
    return (uint16_t)((uint16_t)p[0] | ((uint16_t)p[1] << 8));
}

static inline uint32_t rd_le32(const uint8_t* p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

int scar_gzip_decompress_buf(
    const uint8_t* gz_buf,
    size_t gz_len,
    uint8_t** out_buf,
    size_t* out_len,
    size_t max_output_cap
) {
    if (gz_buf == NULL || out_buf == NULL || out_len == NULL || gz_len < 18u) return -1;
    size_t total_cap = (max_output_cap == 0u) ? (256u * 1024u * 1024u) : max_output_cap;

    uint8_t* acc = NULL;
    size_t acc_len = 0u;
    size_t off = 0u;

    /* H2/S3-BUG-09: Support RFC 1952 §2.2 concatenated multi-member gzip + verify FHCRC + reject trailing garbage */
    while (off < gz_len) {
        size_t member_start = off;
        if (gz_len - off < 18u) { free(acc); return -1; }
        if (gz_buf[off] != 0x1Fu || gz_buf[off + 1u] != 0x8Bu || gz_buf[off + 2u] != 0x08u) {
            free(acc);
            return -1;
        }
        uint8_t flg = gz_buf[off + 3u];
        if ((flg & 0xE0u) != 0u) { free(acc); return -1; }
        off += 10u;

        if ((flg & 0x04u) != 0u) { /* FEXTRA */
            if (gz_len - off < 2u) { free(acc); return -1; }
            uint16_t xlen = rd_le16(gz_buf + off);
            off += 2u;
            if (gz_len - off < (size_t)xlen) { free(acc); return -1; }
            off += (size_t)xlen;
        }
        if ((flg & 0x08u) != 0u) { /* FNAME */
            while (off < gz_len && gz_buf[off] != 0u) ++off;
            if (off >= gz_len) { free(acc); return -1; }
            ++off;
        }
        if ((flg & 0x10u) != 0u) { /* FCOMMENT */
            while (off < gz_len && gz_buf[off] != 0u) ++off;
            if (off >= gz_len) { free(acc); return -1; }
            ++off;
        }
        if ((flg & 0x02u) != 0u) { /* FHCRC verified! */
            if (gz_len - off < 2u) { free(acc); return -1; }
            uint16_t expect_hcrc = rd_le16(gz_buf + off);
            uint16_t actual_hcrc = (uint16_t)(scar_crc32_compute(gz_buf + member_start, off - member_start, 0u) & 0xFFFFu);
            if (actual_hcrc != expect_hcrc) { free(acc); return -1; }
            off += 2u;
        }
        if (gz_len - off < 8u) { free(acc); return -1; }

        size_t rem_cap = total_cap - acc_len;
        size_t consumed = 0u;
        uint8_t* dec = NULL;
        size_t dec_len = 0u;
        if (scar_deflate_inflate_internal(gz_buf + off, gz_len - off - 8u, &consumed, &dec, &dec_len, rem_cap, 1) != 0) {
            free(acc);
            return -1;
        }
        if (consumed > gz_len - off - 8u) { free(dec); free(acc); return -1; }
        size_t trailer_off = off + consumed;
        uint32_t expect_crc = rd_le32(gz_buf + trailer_off);
        uint32_t expect_isize = rd_le32(gz_buf + trailer_off + 4u);
        uint32_t actual_crc = scar_crc32_compute(dec, dec_len, 0u);
        if (actual_crc != expect_crc || (uint32_t)(dec_len & 0xFFFFFFFFULL) != expect_isize) {
            free(dec);
            free(acc);
            return -1;
        }
        off = trailer_off + 8u;

        if (acc == NULL && off == gz_len) {
            acc = dec;
            acc_len = dec_len;
            break;
        }
        if (dec_len > 0u) {
            uint8_t* na = (uint8_t*)realloc(acc, acc_len + dec_len);
            if (!na) { free(dec); free(acc); return -1; }
            acc = na;
            memcpy(acc + acc_len, dec, dec_len);
            acc_len += dec_len;
        }
        free(dec);
    }

    if (acc == NULL) {
        acc = (uint8_t*)calloc(1u, 1u);
        if (!acc) return -1;
    }
    *out_buf = acc;
    *out_len = acc_len;
    return 0;
}

int scar_gzip_decompress_file(
    const char* path,
    uint8_t** out_buf,
    size_t* out_len,
    size_t max_output_cap
) {
    if (path == NULL) return -1;
    ScarMmapView mv;
    if (scar_mmap_open(path, 0, &mv) != 0) return -1;
    int rc = scar_gzip_decompress_buf((const uint8_t*)mv.base_ptr, mv.byte_len, out_buf, out_len, max_output_cap);
    scar_mmap_close(&mv);
    return rc;
}

static int zip_mem_contains(const uint8_t* hay, size_t hay_len, const char* needle) {
    size_t nlen = strlen(needle);
    if (nlen == 0u || nlen > hay_len) return 0;
    for (size_t i = 0u; i + nlen <= hay_len; ++i) {
        if (memcmp(hay + i, needle, nlen) == 0) return 1;
    }
    return 0;
}

int scar_zip_extract_member_file(
    const char* zip_path,
    const char* member_name_substr,
    uint8_t** out_buf,
    size_t* out_len,
    size_t max_output_cap
) {
    if (zip_path == NULL || member_name_substr == NULL || member_name_substr[0] == '\0' ||
        out_buf == NULL || out_len == NULL) return -1;
    if (max_output_cap == 0u) max_output_cap = 256u * 1024u * 1024u;

    ScarMmapView mv;
    if (scar_mmap_open(zip_path, 0, &mv) != 0) return -1;
    const uint8_t* b = (const uint8_t*)mv.base_ptr;
    size_t n = mv.byte_len;
    int rc = -1;
    if (n < 22u) goto done;

    /* H3/S3-BUG-09: Locate EOCD (0x06054b50) verifying exact comment length to defeat comment spoofing */
    size_t scan_min = (n > 65557u) ? (n - 65557u) : 0u;
    size_t eocd = n;
    for (size_t p = n - 22u;; --p) {
        if (rd_le32(b + p) == 0x06054b50u) {
            uint16_t eocd_cmt = rd_le16(b + p + 20u);
            if ((size_t)eocd_cmt == (n - 22u - p)) {
                eocd = p;
                break;
            }
        }
        if (p == scan_min) break;
    }
    if (eocd == n) goto done;

    uint16_t disk_no = rd_le16(b + eocd + 4u);
    uint16_t cd_disk = rd_le16(b + eocd + 6u);
    uint16_t cd_entries = rd_le16(b + eocd + 10u);
    uint32_t cd_size = rd_le32(b + eocd + 12u);
    uint32_t cd_off = rd_le32(b + eocd + 16u);
    /* Reject multi-disk archives and ZIP64 sentinels */
    if (disk_no != 0u || cd_disk != 0u ||
        cd_entries == 0xFFFFu || cd_size == 0xFFFFFFFFu || cd_off == 0xFFFFFFFFu) {
        goto done;
    }
    if ((size_t)cd_off > n || (size_t)cd_size > n - (size_t)cd_off) goto done;
    size_t cd_end = (size_t)cd_off + (size_t)cd_size;

    size_t cur = (size_t)cd_off;
    for (uint16_t e = 0u; e < cd_entries; ++e) {
        if (cd_end - cur < 46u || rd_le32(b + cur) != 0x02014b50u) goto done;
        uint16_t gp_flag = rd_le16(b + cur + 8u);
        uint16_t method = rd_le16(b + cur + 10u);
        uint32_t expect_crc = rd_le32(b + cur + 16u);
        uint32_t comp_sz = rd_le32(b + cur + 20u);
        uint32_t uncomp_sz = rd_le32(b + cur + 24u);
        uint16_t name_len = rd_le16(b + cur + 28u);
        uint16_t extra_len = rd_le16(b + cur + 30u);
        uint16_t cmt_len = rd_le16(b + cur + 32u);
        uint32_t loc_off = rd_le32(b + cur + 42u);
        size_t entry_tail = (size_t)name_len + (size_t)extra_len + (size_t)cmt_len;
        if (entry_tail > cd_end - cur - 46u) goto done;

        const uint8_t* raw_name = b + cur + 46u;
        int has_nul = (memchr(raw_name, '\0', (size_t)name_len) != NULL);
        if (!has_nul && zip_mem_contains(raw_name, (size_t)name_len, member_name_substr)) {
            /* Reject encrypted entries & ZIP64 sentinels */
            if ((gp_flag & 0x0001u) != 0u ||
                comp_sz == 0xFFFFFFFFu || uncomp_sz == 0xFFFFFFFFu || loc_off == 0xFFFFFFFFu) {
                goto done;
            }
            if ((size_t)loc_off > n || n - (size_t)loc_off < 30u || rd_le32(b + loc_off) != 0x04034b50u) goto done;
            uint16_t lf_flags  = rd_le16(b + loc_off + 6u);
            uint16_t lf_method = rd_le16(b + loc_off + 8u);
            uint32_t lf_comp   = rd_le32(b + loc_off + 18u);
            uint32_t lf_uncomp = rd_le32(b + loc_off + 22u);
            uint16_t lf_nlen   = rd_le16(b + loc_off + 26u);
            uint16_t lf_xlen   = rd_le16(b + loc_off + 28u);
            if ((lf_flags & 0x0001u) != 0u || lf_method != method) goto done;
            if ((lf_flags & 0x0008u) == 0u && (lf_comp != comp_sz || lf_uncomp != uncomp_sz)) goto done;

            size_t lf_hdr_extra = (size_t)lf_nlen + (size_t)lf_xlen;
            if (lf_hdr_extra > n - (size_t)loc_off - 30u) goto done;
            size_t data_off = (size_t)loc_off + 30u + lf_hdr_extra;
            if ((size_t)comp_sz > n - data_off || (size_t)uncomp_sz > max_output_cap) goto done;

            uint8_t* dec = NULL;
            size_t dec_len = 0u;
            if (method == 0u) {
                if (comp_sz != uncomp_sz) goto done;
                dec = (uint8_t*)malloc(uncomp_sz > 0u ? (size_t)uncomp_sz : 1u);
                if (!dec) goto done;
                if (uncomp_sz > 0u) memcpy(dec, b + data_off, (size_t)uncomp_sz);
                dec_len = (size_t)uncomp_sz;
            } else if (method == 8u) {
                size_t consumed = 0u;
                /* Cap inflation directly at uncomp_sz (defeats zip-bomb amplification!) and check exact consumed */
                if (scar_deflate_inflate_internal(b + data_off, (size_t)comp_sz, &consumed,
                                                  &dec, &dec_len, (size_t)uncomp_sz, 1) != 0 ||
                    consumed != (size_t)comp_sz) {
                    free(dec);
                    goto done;
                }
            } else {
                goto done;
            }
            if (dec_len != (size_t)uncomp_sz || scar_crc32_compute(dec, dec_len, 0u) != expect_crc) {
                free(dec);
                goto done;
            }
            *out_buf = dec;
            *out_len = dec_len;
            rc = 0;
            goto done;
        }
        cur += 46u + entry_tail;
    }

done:
    scar_mmap_close(&mv);
    return rc;
}
