/*
 * native/tools/scar_qw4_convert.c
 *
 * Route 1 PoC (Qwen4-35B-SCache, Paper 2b) Offline Streaming Converter CLI:
 *   Reads HuggingFace sharded BF16/FP16/FP32 safetensors + config.json + tokenizer.json
 *   and atomically emits zero-copy Law-1 sovereign containers:
 *     1. SCARQW41 (.qw4.scar) : 16 KiB-aligned model manifest + SC2DSCAR v2 + LayerMoESlab
 *     2. SCARENG1 (.eng.scar) : 64-bit O(1) mmap PLE/Engram E8 / E8-MS table (3.20-3.84 GB)
 *     3. SCARBPE1 (.bpe.scar) : 64B-aligned uint32_t BPE table (zero JSON at runtime)
 *
 * Memory Budget:
 *   - 2-slot LRU ScarSafetensorsView mmap cache (zero full-checkpoint buffering)
 *   - 3D MoE experts sliced 1 expert at a time via scar_safetensors_read_slice_f32
 *   - PLE/Engram shards streamed in strict numeric order (0..N-1) in 4096-row chunks
 *   - Strictly atomic persistence: every output written via O_EXCL + fsync + rename
 */

#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif

#include "scar_cli_args.h"
#include "scar_codec_internal.h"
#include "scar_operator_core.h"
#include "scar_qw4_containers.h"
#include "scar_scientific_codec.h"

#include <ctype.h>
#include <errno.h>
#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

/* ============================================================================
 * 1. Small Bounded Helpers & Profile Definitions
 * ============================================================================ */

#define QW4_MAX_CONFIG_BYTES   (16u * 1024u * 1024u)
#define QW4_MAX_INDEX_BYTES    (64u * 1024u * 1024u)
#define QW4_MAX_TOKENIZER_BYTES (128u * 1024u * 1024u)
#define QW4_MAX_SHARD_NAME     256u
#define QW4_MAX_PATH_LEN       2048u
#define QW4_PLE_CHUNK_ROWS     4096u
#define QW4_MAX_LAYERS         256u
#define QW4_MAX_PLE_SHARDS     4096u

typedef enum {
    QW4_PROF_BALANCED = 0,
    QW4_PROF_COMPACT  = 1,
    QW4_PROF_HQ       = 2,
    QW4_PROF_INT4     = 3
} Qw4Profile;

static uint8_t* qw4_read_regular_file(const char* path, size_t max_bytes, size_t* out_len) {
    if (out_len != NULL) *out_len = 0u;
    if (path == NULL || path[0] == '\0') return NULL;
    FILE* fp = scar_fopen_regular_ro(path);
    if (fp == NULL) return NULL;
    if (fseek(fp, 0, SEEK_END) != 0) {
        fclose(fp);
        return NULL;
    }
    long sz = ftell(fp);
    if (sz <= 0 || (uint64_t)sz > (uint64_t)max_bytes) {
        fclose(fp);
        return NULL;
    }
    if (fseek(fp, 0, SEEK_SET) != 0) {
        fclose(fp);
        return NULL;
    }
    size_t len = (size_t)sz;
    uint8_t* buf = (uint8_t*)malloc(len + 1u);
    if (buf == NULL) {
        fclose(fp);
        return NULL;
    }
    size_t rd = fread(buf, 1u, len, fp);
    fclose(fp);
    if (rd != len) {
        free(buf);
        return NULL;
    }
    buf[len] = '\0';
    if (out_len != NULL) *out_len = len;
    return buf;
}

static int qw4_join_path(const char* dir, const char* name, char* out, size_t cap) {
    if (dir == NULL || name == NULL || out == NULL || cap < 4u) return -1;
    if (dir[0] == '\0' || name[0] == '\0') return -1;
    size_t dlen = strlen(dir);
    while (dlen > 1u && dir[dlen - 1u] == '/') --dlen;
    if (dlen > (size_t)INT_MAX) return -1;
    int n = snprintf(out, cap, "%.*s/%s", (int)dlen, dir, name);
    if (n <= 0 || (size_t)n >= cap) return -1;
    return 0;
}

/* Strict flat basename validation for safetensors shards from index.json (anti-traversal). */
static int qw4_is_valid_shard_basename(const char* s) {
    if (s == NULL || s[0] == '\0' || s[0] == '.') return 0;
    size_t len = strlen(s);
    if (len >= QW4_MAX_SHARD_NAME) return 0;
    for (size_t i = 0u; i < len; ++i) {
        unsigned char c = (unsigned char)s[i];
        if (c == '/' || c == '\\' || c < 0x20u || c == 0x7Fu) return 0;
    }
    if (strstr(s, "..") != NULL) return 0;
    return 1;
}

/* ============================================================================
 * 2. HuggingFace config.json Parser (Supports VLM nested text_config!)
 * ============================================================================ */

typedef struct {
    uint32_t d_model;
    uint32_t num_layers;
    uint32_t vocab_size;
    uint32_t num_experts;
    uint32_t moe_top_k;
    uint32_t bos_id;
    uint32_t eos_id;
    uint32_t ple_ngram_size;
    int      tie_word_embeddings;
} Qw4ModelConfig;

static int qw4_parse_config_object(ScarJsonCursor* j, Qw4ModelConfig* cfg, int depth) {
    if (depth > 8) return -1;
    scar_json_skip_ws(j);
    if (j->pos >= j->len || j->ptr[j->pos] != '{') return -1;
    j->pos++;

    int first = 1;
    for (;;) {
        scar_json_skip_ws(j);
        if (j->pos >= j->len) return -1;
        if (j->ptr[j->pos] == '}') {
            j->pos++;
            return 0;
        }
        if (!first) {
            if (j->ptr[j->pos] != ',') return -1;
            j->pos++;
            scar_json_skip_ws(j);
        }
        first = 0;

        char key[128];
        if (scar_json_parse_string(j, key, sizeof(key), NULL, 0) != 0) return -1;
        scar_json_skip_ws(j);
        if (j->pos >= j->len || j->ptr[j->pos] != ':') return -1;
        j->pos++;
        scar_json_skip_ws(j);

        if (strcmp(key, "text_config") == 0 && j->pos < j->len && j->ptr[j->pos] == '{') {
            if (qw4_parse_config_object(j, cfg, depth + 1) != 0) return -1;
        } else if (strcmp(key, "hidden_size") == 0) {
            uint64_t v = 0ULL;
            if (scar_json_parse_u64(j, &v) != 0 || v > UINT32_MAX) return -1;
            cfg->d_model = (uint32_t)v;
        } else if (strcmp(key, "num_hidden_layers") == 0) {
            uint64_t v = 0ULL;
            if (scar_json_parse_u64(j, &v) != 0 || v > UINT32_MAX) return -1;
            cfg->num_layers = (uint32_t)v;
        } else if (strcmp(key, "vocab_size") == 0) {
            uint64_t v = 0ULL;
            if (scar_json_parse_u64(j, &v) != 0 || v > UINT32_MAX) return -1;
            cfg->vocab_size = (uint32_t)v;
        } else if (strcmp(key, "num_experts") == 0 || strcmp(key, "num_local_experts") == 0) {
            uint64_t v = 0ULL;
            if (scar_json_parse_u64(j, &v) != 0 || v > UINT32_MAX) return -1;
            cfg->num_experts = (uint32_t)v;
        } else if (strcmp(key, "num_experts_per_tok") == 0) {
            uint64_t v = 0ULL;
            if (scar_json_parse_u64(j, &v) != 0 || v > UINT32_MAX) return -1;
            cfg->moe_top_k = (uint32_t)v;
        } else if (strcmp(key, "ple_ngram_size") == 0 || strcmp(key, "ngram_size") == 0) {
            uint64_t v = 0ULL;
            if (scar_json_parse_u64(j, &v) != 0 || v < 2ULL || v > 3ULL) return -1;
            cfg->ple_ngram_size = (uint32_t)v;
        } else if (strcmp(key, "tie_word_embeddings") == 0) {
            int b = 0;
            if (scar_json_parse_bool(j, &b) != 0) return -1;
            cfg->tie_word_embeddings = b;
        } else if (strcmp(key, "bos_token_id") == 0) {
            if (j->pos + 4u <= j->len && memcmp(j->ptr + j->pos, "null", 4u) == 0) {
                j->pos += 4u;
                cfg->bos_id = SCAR_QW4_VACUUM_TOKEN_SENTINEL;
            } else {
                uint64_t v = 0ULL;
                if (scar_json_parse_u64(j, &v) != 0 || v > UINT32_MAX) return -1;
                cfg->bos_id = (uint32_t)v;
            }
        } else if (strcmp(key, "eos_token_id") == 0) {
            if (j->pos + 4u <= j->len && memcmp(j->ptr + j->pos, "null", 4u) == 0) {
                j->pos += 4u;
                cfg->eos_id = SCAR_QW4_VACUUM_TOKEN_SENTINEL;
            } else if (j->pos < j->len && j->ptr[j->pos] == '[') {
                /* Qwen/HF models may provide eos_token_id: [151645, 151643] */
                j->pos++;
                scar_json_skip_ws(j);
                int got = 0;
                int afirst = 1;
                while (j->pos < j->len && j->ptr[j->pos] != ']') {
                    if (!afirst) {
                        if (j->ptr[j->pos] != ',') return -1;
                        j->pos++;
                        scar_json_skip_ws(j);
                    }
                    afirst = 0;
                    uint64_t v = 0ULL;
                    if (scar_json_parse_u64(j, &v) != 0 || v > UINT32_MAX) return -1;
                    if (!got) { cfg->eos_id = (uint32_t)v; got = 1; }
                    scar_json_skip_ws(j);
                }
                if (j->pos >= j->len || j->ptr[j->pos] != ']' || !got) return -1;
                j->pos++;
            } else {
                uint64_t v = 0ULL;
                if (scar_json_parse_u64(j, &v) != 0 || v > UINT32_MAX) return -1;
                cfg->eos_id = (uint32_t)v;
            }
        } else {
            if (scar_json_skip_value(j, 0) != 0) return -1;
        }
    }
}

static int qw4_load_config(const char* model_dir, Qw4ModelConfig* out_cfg) {
    memset(out_cfg, 0, sizeof(*out_cfg));
    out_cfg->bos_id = SCAR_QW4_VACUUM_TOKEN_SENTINEL;
    out_cfg->eos_id = SCAR_QW4_VACUUM_TOKEN_SENTINEL;
    out_cfg->ple_ngram_size = 3u;
    out_cfg->moe_top_k = 1u;

    char cfg_path[QW4_MAX_PATH_LEN];
    if (qw4_join_path(model_dir, "config.json", cfg_path, sizeof(cfg_path)) != 0) return -1;
    size_t len = 0u;
    uint8_t* raw = qw4_read_regular_file(cfg_path, QW4_MAX_CONFIG_BYTES, &len);
    if (raw == NULL) {
        fprintf(stderr, "scar-qw4-convert: failed to read regular config.json at '%s'\n", cfg_path);
        return -1;
    }
    ScarJsonCursor j = { raw, len, 0u };
    int rc = qw4_parse_config_object(&j, out_cfg, 0);
    if (rc == 0) {
        scar_json_skip_ws(&j);
        if (j.pos != j.len) rc = -1;
    }
    free(raw);
    if (rc != 0) {
        fprintf(stderr, "scar-qw4-convert: malformed config.json\n");
        return -1;
    }
    if (out_cfg->d_model < 64u || out_cfg->d_model > 65536u || (out_cfg->d_model & 63u) != 0u ||
        out_cfg->num_layers == 0u || out_cfg->num_layers > QW4_MAX_LAYERS ||
        out_cfg->vocab_size == 0u || out_cfg->vocab_size > SCAR_BPE_MAX_VOCAB ||
        out_cfg->num_experts > 4096u) {
        fprintf(stderr, "scar-qw4-convert: invalid config dimensions (d_model=%u, layers=%u, vocab=%u, experts=%u)\n",
                out_cfg->d_model, out_cfg->num_layers, out_cfg->vocab_size, out_cfg->num_experts);
        return -1;
    }
    if (out_cfg->num_experts > 0u &&
        (out_cfg->moe_top_k == 0u || out_cfg->moe_top_k > SCAR_MOE_MAX_TOPK ||
         out_cfg->moe_top_k > out_cfg->num_experts)) {
        fprintf(stderr, "scar-qw4-convert: invalid MoE config (num_experts=%u, top_k=%u, max_k=%u)\n",
                out_cfg->num_experts, out_cfg->moe_top_k, (unsigned)SCAR_MOE_MAX_TOPK);
        return -1;
    }
    return 0;
}

/* ============================================================================
 * 3. Weight Index (index.json OR single model.safetensors) + 2-Slot LRU Cache
 * ============================================================================ */

typedef struct {
    char name[SCAR_SAFETENSORS_MAX_NAME_LEN];
    char shard[QW4_MAX_SHARD_NAME];
} Qw4WeightMapEntry;

typedef struct {
    Qw4WeightMapEntry* entries;
    uint32_t           count;
    uint32_t           cap;
    /* Open-addressing hash table for O(1) duplicate detection & lookup */
    uint32_t*          ht_slots; /* 0 = empty, idx+1 = occupied */
    uint32_t           ht_mask;
} Qw4WeightIndex;

static uint64_t qw4_hash_cstr(const char* s) {
    return scar_hash_bytes_fnv1a64((const uint8_t*)s, strlen(s));
}

static void qw4_index_free(Qw4WeightIndex* idx) {
    if (idx == NULL) return;
    free(idx->entries);
    free(idx->ht_slots);
    memset(idx, 0, sizeof(*idx));
}

static int qw4_index_rehash(Qw4WeightIndex* idx, uint32_t new_ht_cap) {
    uint32_t* slots = (uint32_t*)calloc(new_ht_cap, sizeof(uint32_t));
    if (slots == NULL) return -1;
    uint32_t mask = new_ht_cap - 1u;
    for (uint32_t i = 0u; i < idx->count; ++i) {
        uint32_t pos = (uint32_t)qw4_hash_cstr(idx->entries[i].name) & mask;
        while (slots[pos] != 0u) pos = (pos + 1u) & mask;
        slots[pos] = i + 1u;
    }
    free(idx->ht_slots);
    idx->ht_slots = slots;
    idx->ht_mask = mask;
    return 0;
}

static int qw4_index_add(Qw4WeightIndex* idx, const char* name, const char* shard) {
    if (name == NULL || name[0] == '\0' || strlen(name) >= SCAR_SAFETENSORS_MAX_NAME_LEN) return -1;
    if (!qw4_is_valid_shard_basename(shard)) return -1;
    if (idx->count >= SCAR_SAFETENSORS_MAX_TENSORS) return -1;

    if (idx->ht_slots == NULL || (idx->count + 1u) * 2u > (idx->ht_mask + 1u)) {
        uint32_t next_ht = (idx->ht_slots == NULL) ? 1024u : ((idx->ht_mask + 1u) * 2u);
        if (qw4_index_rehash(idx, next_ht) != 0) return -1;
    }
    uint32_t pos = (uint32_t)qw4_hash_cstr(name) & idx->ht_mask;
    while (idx->ht_slots[pos] != 0u) {
        uint32_t existing = idx->ht_slots[pos] - 1u;
        if (strcmp(idx->entries[existing].name, name) == 0) {
            fprintf(stderr, "scar-qw4-convert: duplicate weight_map key '%s'\n", name);
            return -1;
        }
        pos = (pos + 1u) & idx->ht_mask;
    }

    if (idx->count == idx->cap) {
        uint32_t ncap = (idx->cap == 0u) ? 512u : (idx->cap * 2u);
        if (ncap > SCAR_SAFETENSORS_MAX_TENSORS) ncap = SCAR_SAFETENSORS_MAX_TENSORS;
        Qw4WeightMapEntry* ne = (Qw4WeightMapEntry*)realloc(idx->entries, (size_t)ncap * sizeof(Qw4WeightMapEntry));
        if (ne == NULL) return -1;
        idx->entries = ne;
        idx->cap = ncap;
    }

    Qw4WeightMapEntry* e = &idx->entries[idx->count];
    memset(e, 0, sizeof(*e));
    memcpy(e->name, name, strlen(name));
    memcpy(e->shard, shard, strlen(shard));
    idx->ht_slots[pos] = idx->count + 1u;
    idx->count++;
    return 0;
}

static int qw4_load_weight_index(const char* model_dir, Qw4WeightIndex* out_idx) {
    memset(out_idx, 0, sizeof(*out_idx));
    char idx_path[QW4_MAX_PATH_LEN];
    if (qw4_join_path(model_dir, "model.safetensors.index.json", idx_path, sizeof(idx_path)) != 0) return -1;

    struct stat st;
    if (lstat(idx_path, &st) == 0) {
        size_t len = 0u;
        uint8_t* raw = qw4_read_regular_file(idx_path, QW4_MAX_INDEX_BYTES, &len);
        if (raw == NULL) {
            fprintf(stderr, "scar-qw4-convert: failed to read index.json at '%s'\n", idx_path);
            return -1;
        }
        ScarJsonCursor j = { raw, len, 0u };
        scar_json_skip_ws(&j);
        if (j.pos >= j.len || j.ptr[j.pos] != '{') { free(raw); return -1; }
        j.pos++;
        int found_wm = 0;
        int first = 1;
        for (;;) {
            scar_json_skip_ws(&j);
            if (j.pos >= j.len) { free(raw); qw4_index_free(out_idx); return -1; }
            if (j.ptr[j.pos] == '}') { j.pos++; break; }
            if (!first) {
                if (j.ptr[j.pos] != ',') { free(raw); qw4_index_free(out_idx); return -1; }
                j.pos++;
                scar_json_skip_ws(&j);
            }
            first = 0;
            char top_key[64];
            if (scar_json_parse_string(&j, top_key, sizeof(top_key), NULL, 0) != 0) {
                free(raw); qw4_index_free(out_idx); return -1;
            }
            scar_json_skip_ws(&j);
            if (j.pos >= j.len || j.ptr[j.pos] != ':') {
                free(raw); qw4_index_free(out_idx); return -1;
            }
            j.pos++;
            scar_json_skip_ws(&j);
            if (strcmp(top_key, "weight_map") == 0) {
                if (found_wm || j.pos >= j.len || j.ptr[j.pos] != '{') {
                    free(raw); qw4_index_free(out_idx); return -1;
                }
                found_wm = 1;
                j.pos++;
                int wf = 1;
                for (;;) {
                    scar_json_skip_ws(&j);
                    if (j.pos >= j.len) { free(raw); qw4_index_free(out_idx); return -1; }
                    if (j.ptr[j.pos] == '}') { j.pos++; break; }
                    if (!wf) {
                        if (j.ptr[j.pos] != ',') { free(raw); qw4_index_free(out_idx); return -1; }
                        j.pos++;
                        scar_json_skip_ws(&j);
                    }
                    wf = 0;
                    char tname[SCAR_SAFETENSORS_MAX_NAME_LEN];
                    char sname[QW4_MAX_SHARD_NAME];
                    if (scar_json_parse_string(&j, tname, sizeof(tname), NULL, 0) != 0) {
                        free(raw); qw4_index_free(out_idx); return -1;
                    }
                    scar_json_skip_ws(&j);
                    if (j.pos >= j.len || j.ptr[j.pos] != ':') {
                        free(raw); qw4_index_free(out_idx); return -1;
                    }
                    j.pos++;
                    scar_json_skip_ws(&j);
                    if (scar_json_parse_string(&j, sname, sizeof(sname), NULL, 0) != 0) {
                        free(raw); qw4_index_free(out_idx); return -1;
                    }
                    if (qw4_index_add(out_idx, tname, sname) != 0) {
                        fprintf(stderr, "scar-qw4-convert: invalid weight_map entry ('%s' -> '%s')\n", tname, sname);
                        free(raw); qw4_index_free(out_idx); return -1;
                    }
                }
            } else {
                if (scar_json_skip_value(&j, 0) != 0) {
                    free(raw); qw4_index_free(out_idx); return -1;
                }
            }
        }
        scar_json_skip_ws(&j);
        int trailing = (j.pos != j.len);
        free(raw);
        if (!found_wm || trailing || out_idx->count == 0u) {
            fprintf(stderr, "scar-qw4-convert: invalid/empty weight_map in index.json\n");
            qw4_index_free(out_idx);
            return -1;
        }
        return 0;
    }
    if (errno != ENOENT) {
        fprintf(stderr, "scar-qw4-convert: cannot stat '%s' (errno=%d)\n", idx_path, errno);
        return -1;
    }

    /* Single-file fallback: model.safetensors */
    char single_path[QW4_MAX_PATH_LEN];
    if (qw4_join_path(model_dir, "model.safetensors", single_path, sizeof(single_path)) != 0) return -1;
    ScarSafetensorsView stv;
    if (scar_safetensors_open_mmap(single_path, &stv) != 0) {
        fprintf(stderr, "scar-qw4-convert: neither model.safetensors.index.json nor valid model.safetensors found in '%s'\n",
                model_dir);
        return -1;
    }
    for (uint32_t i = 0u; i < stv.num_tensors; ++i) {
        if (qw4_index_add(out_idx, stv.tensors[i].name, "model.safetensors") != 0) {
            scar_safetensors_close(&stv);
            qw4_index_free(out_idx);
            return -1;
        }
    }
    scar_safetensors_close(&stv);
    return (out_idx->count > 0u) ? 0 : -1;
}

typedef struct {
    const char*         model_dir;
    char                shard_name[2][QW4_MAX_SHARD_NAME];
    ScarSafetensorsView view[2];
    int                 valid[2];
    uint64_t            last_use[2];
    uint64_t            clock;
} Qw4ShardCache;

static void qw4_cache_init(Qw4ShardCache* c, const char* model_dir) {
    memset(c, 0, sizeof(*c));
    c->model_dir = model_dir;
}

static void qw4_cache_close(Qw4ShardCache* c) {
    for (int i = 0; i < 2; ++i) {
        if (c->valid[i]) {
            scar_safetensors_close(&c->view[i]);
            c->valid[i] = 0;
        }
    }
}

static const ScarSafetensorsView* qw4_cache_get(Qw4ShardCache* c, const char* shard_name) {
    c->clock++;
    for (int i = 0; i < 2; ++i) {
        if (c->valid[i] && strcmp(c->shard_name[i], shard_name) == 0) {
            c->last_use[i] = c->clock;
            return &c->view[i];
        }
    }
    int slot = (!c->valid[0]) ? 0 : (!c->valid[1]) ? 1 : (c->last_use[0] <= c->last_use[1] ? 0 : 1);
    if (c->valid[slot]) {
        scar_safetensors_close(&c->view[slot]);
        c->valid[slot] = 0;
    }
    char full_path[QW4_MAX_PATH_LEN];
    if (qw4_join_path(c->model_dir, shard_name, full_path, sizeof(full_path)) != 0) return NULL;
    if (scar_safetensors_open_mmap(full_path, &c->view[slot]) != 0) {
        fprintf(stderr, "scar-qw4-convert: failed to mmap safetensors shard '%s'\n", full_path);
        return NULL;
    }
    memset(c->shard_name[slot], 0, sizeof(c->shard_name[slot]));
    memcpy(c->shard_name[slot], shard_name, strlen(shard_name));
    c->valid[slot] = 1;
    c->last_use[slot] = c->clock;
    return &c->view[slot];
}

static int qw4_cache_resolve(
    Qw4ShardCache* c,
    const Qw4WeightMapEntry* entry,
    const ScarSafetensorsView** out_view,
    const ScarSafetensorsTensorInfo** out_info
) {
    const ScarSafetensorsView* v = qw4_cache_get(c, entry->shard);
    if (v == NULL) return -1;
    const ScarSafetensorsTensorInfo* info = scar_safetensors_find(v, entry->name);
    if (info == NULL) {
        fprintf(stderr, "scar-qw4-convert: tensor '%s' missing from shard '%s'\n", entry->name, entry->shard);
        return -1;
    }
    if (info->dtype == SCAR_ST_DT_F8_E4M3 || info->dtype == SCAR_ST_DT_F8_E5M2) {
        fprintf(stderr, "scar-qw4-convert: unsupported FP8 dtype on '%s' (fail-closed)\n", entry->name);
        return -1;
    }
    *out_view = v;
    *out_info = info;
    return 0;
}

/* ============================================================================
 * 4. Strict Tensor Classifier & Quantization Config Selector
 * ============================================================================ */

typedef enum {
    QW4_ACT_UNKNOWN = 0,
    QW4_ACT_DROP    = 1,
    QW4_ACT_SC2D    = 2,
    QW4_ACT_RAW_F16 = 3,
    QW4_ACT_RAW_F32 = 4,
    QW4_ACT_RAW_I64 = 5,
    QW4_ACT_MOE_3D_GATE_UP = 6,
    QW4_ACT_MOE_3D_DOWN    = 7,
    QW4_ACT_MOE_2D_EXP     = 8,
    QW4_ACT_MOE_SHARED     = 9,
    QW4_ACT_PLE_SHARD      = 10
} Qw4Action;

typedef enum {
    QW4_SC2D_ROLE_HEAD   = 0, /* embed_tokens / lm_head */
    QW4_SC2D_ROLE_DENSE  = 1, /* QSA / DeltaNet / PLE / shared_expert projections */
    QW4_SC2D_ROLE_EXPERT = 2  /* routed MoE experts */
} Qw4Sc2dRole;

typedef struct {
    Qw4Action   action;
    uint32_t    layer_idx; /* 0..num_layers-1 or 0xFFFFFFFFu for root */
    uint32_t    sub_id;    /* ScarQw4SubId */
    uint32_t    aux_idx;   /* PLE shard index OR MoE expert_id / proj_kind */
    uint32_t    aux_kind;  /* MoE proj_kind (0=gate_up,1=down,2=sh_gate,3=sh_up,4=sh_down) */
    Qw4Sc2dRole sc2d_role;
} Qw4Classified;

static int qw4_parse_u32_prefix(const char* s, uint32_t* out_val, const char** out_rest) {
    if (s == NULL || !isdigit((unsigned char)s[0])) return -1;
    uint64_t v = 0ULL;
    const char* p = s;
    while (isdigit((unsigned char)*p)) {
        v = v * 10ULL + (uint64_t)(*p - '0');
        if (v > UINT32_MAX) return -1;
        ++p;
    }
    *out_val = (uint32_t)v;
    *out_rest = p;
    return 0;
}

static int qw4_classify_tensor(const char* raw_name, uint32_t num_layers, Qw4Classified* out) {
    memset(out, 0, sizeof(*out));
    out->layer_idx = 0xFFFFFFFFu;

    /* Fail closed immediately on FP8 scale metadata */
    size_t rlen = strlen(raw_name);
    if (rlen > 17u && strcmp(raw_name + rlen - 17u, ".weight_scale_inv") == 0) {
        fprintf(stderr, "scar-qw4-convert: FP8 block scale tensor '%s' unsupported (fail-closed)\n", raw_name);
        return -1;
    }

    /* Explicit drops: vision tower, MTP draft head, QSA Lightning Indexer */
    if (strncmp(raw_name, "visual.", 7u) == 0 ||
        strncmp(raw_name, "model.visual.", 13u) == 0 ||
        strncmp(raw_name, "mtp.", 4u) == 0 ||
        strstr(raw_name, ".indexer.") != NULL) {
        out->action = QW4_ACT_DROP;
        return 0;
    }

    /* Strip canonical language_model / model prefix */
    const char* p = raw_name;
    if (strncmp(p, "model.language_model.", 21u) == 0) p += 21u;
    else if (strncmp(p, "model.", 6u) == 0) p += 6u;

    /* Root tensors */
    if (strcmp(p, "embed_tokens.weight") == 0) {
        out->action = QW4_ACT_SC2D;
        out->sub_id = SCAR_QW4_SUB_EMBED_TOKENS;
        out->sc2d_role = QW4_SC2D_ROLE_HEAD;
        return 0;
    }
    if (strcmp(p, "norm.weight") == 0) {
        out->action = QW4_ACT_RAW_F32;
        out->sub_id = SCAR_QW4_SUB_FINAL_NORM;
        return 0;
    }
    if (strcmp(p, "lm_head.weight") == 0) {
        out->action = QW4_ACT_SC2D;
        out->sub_id = SCAR_QW4_SUB_LM_HEAD;
        out->sc2d_role = QW4_SC2D_ROLE_HEAD;
        return 0;
    }
    if (strcmp(p, "hyper_connection_mixer.hc_norm.weight") == 0) {
        out->action = QW4_ACT_RAW_F32;
        out->sub_id = SCAR_QW4_SUB_FINAL_HC_NORM;
        return 0;
    }
    if (strcmp(p, "hyper_connection_mixer.input_mix_weight_down.weight") == 0) {
        out->action = QW4_ACT_RAW_F16;
        out->sub_id = SCAR_QW4_SUB_FINAL_HC_DOWN;
        return 0;
    }
    if (strcmp(p, "hyper_connection_mixer.input_mix_weight_up.weight") == 0) {
        out->action = QW4_ACT_RAW_F16;
        out->sub_id = SCAR_QW4_SUB_FINAL_HC_UP;
        return 0;
    }

    /* Layer tensors: layers.<L>.<rest> */
    if (strncmp(p, "layers.", 7u) != 0) {
        out->action = QW4_ACT_UNKNOWN;
        return 0;
    }
    uint32_t layer = 0u;
    const char* rest = NULL;
    if (qw4_parse_u32_prefix(p + 7u, &layer, &rest) != 0 || rest[0] != '.' || layer >= num_layers) {
        out->action = QW4_ACT_UNKNOWN;
        return 0;
    }
    rest++; /* skip '.' */
    out->layer_idx = layer;

    /* Norms & Hyper-Connections */
    if (strcmp(rest, "input_layernorm.weight") == 0) {
        out->action = QW4_ACT_RAW_F32; out->sub_id = SCAR_QW4_SUB_INPUT_NORM; return 0;
    }
    if (strcmp(rest, "post_attention_layernorm.weight") == 0) {
        out->action = QW4_ACT_RAW_F32; out->sub_id = SCAR_QW4_SUB_POST_ATTN_NORM; return 0;
    }
    if (strcmp(rest, "hc_attn.norm.weight") == 0 || strcmp(rest, "attn_hc.norm.weight") == 0 ||
        strcmp(rest, "attn_hyper_connection.hc_norm.weight") == 0) {
        out->action = QW4_ACT_RAW_F32; out->sub_id = SCAR_QW4_SUB_HC_ATTN_NORM; return 0;
    }
    if (strcmp(rest, "hc_attn.down.weight") == 0 || strcmp(rest, "attn_hc.down.weight") == 0 ||
        strcmp(rest, "attn_hyper_connection.input_mix_weight_down.weight") == 0) {
        out->action = QW4_ACT_RAW_F16; out->sub_id = SCAR_QW4_SUB_HC_ATTN_DOWN; return 0;
    }
    if (strcmp(rest, "hc_attn.up.weight") == 0 || strcmp(rest, "attn_hc.up.weight") == 0 ||
        strcmp(rest, "attn_hyper_connection.input_mix_weight_up.weight") == 0) {
        out->action = QW4_ACT_RAW_F16; out->sub_id = SCAR_QW4_SUB_HC_ATTN_UP; return 0;
    }
    if (strcmp(rest, "hc_attn.inject.weight") == 0 || strcmp(rest, "attn_hc.inject.weight") == 0 ||
        strcmp(rest, "attn_hyper_connection.block_inject_weight.weight") == 0) {
        out->action = QW4_ACT_RAW_F16; out->sub_id = SCAR_QW4_SUB_HC_ATTN_INJECT; return 0;
    }
    if (strcmp(rest, "hc_mlp.norm.weight") == 0 || strcmp(rest, "mlp_hc.norm.weight") == 0 ||
        strcmp(rest, "mlp_hyper_connection.hc_norm.weight") == 0) {
        out->action = QW4_ACT_RAW_F32; out->sub_id = SCAR_QW4_SUB_HC_MLP_NORM; return 0;
    }
    if (strcmp(rest, "hc_mlp.down.weight") == 0 || strcmp(rest, "mlp_hc.down.weight") == 0 ||
        strcmp(rest, "mlp_hyper_connection.input_mix_weight_down.weight") == 0) {
        out->action = QW4_ACT_RAW_F16; out->sub_id = SCAR_QW4_SUB_HC_MLP_DOWN; return 0;
    }
    if (strcmp(rest, "hc_mlp.up.weight") == 0 || strcmp(rest, "mlp_hc.up.weight") == 0 ||
        strcmp(rest, "mlp_hyper_connection.input_mix_weight_up.weight") == 0) {
        out->action = QW4_ACT_RAW_F16; out->sub_id = SCAR_QW4_SUB_HC_MLP_UP; return 0;
    }
    if (strcmp(rest, "hc_mlp.inject.weight") == 0 || strcmp(rest, "mlp_hc.inject.weight") == 0 ||
        strcmp(rest, "mlp_hyper_connection.block_inject_weight.weight") == 0) {
        out->action = QW4_ACT_RAW_F16; out->sub_id = SCAR_QW4_SUB_HC_MLP_INJECT; return 0;
    }

    /* Gated DeltaNet (30x linear_attention) */
    if (strcmp(rest, "linear_attn.in_proj_qkv.weight") == 0) {
        out->action = QW4_ACT_SC2D; out->sub_id = SCAR_QW4_SUB_DN_IN_QKV; out->sc2d_role = QW4_SC2D_ROLE_DENSE; return 0;
    }
    if (strcmp(rest, "linear_attn.in_proj_z.weight") == 0) {
        out->action = QW4_ACT_SC2D; out->sub_id = SCAR_QW4_SUB_DN_IN_Z; out->sc2d_role = QW4_SC2D_ROLE_DENSE; return 0;
    }
    if (strcmp(rest, "linear_attn.in_proj_a.weight") == 0) {
        out->action = QW4_ACT_SC2D; out->sub_id = SCAR_QW4_SUB_DN_IN_A; out->sc2d_role = QW4_SC2D_ROLE_DENSE; return 0;
    }
    if (strcmp(rest, "linear_attn.in_proj_b.weight") == 0) {
        out->action = QW4_ACT_SC2D; out->sub_id = SCAR_QW4_SUB_DN_IN_B; out->sc2d_role = QW4_SC2D_ROLE_DENSE; return 0;
    }
    if (strcmp(rest, "linear_attn.conv1d.weight") == 0) {
        out->action = QW4_ACT_RAW_F16; out->sub_id = SCAR_QW4_SUB_DN_CONV1D; return 0;
    }
    if (strcmp(rest, "linear_attn.A_log") == 0) {
        out->action = QW4_ACT_RAW_F32; out->sub_id = SCAR_QW4_SUB_DN_A_LOG; return 0;
    }
    if (strcmp(rest, "linear_attn.dt_bias") == 0) {
        out->action = QW4_ACT_RAW_F32; out->sub_id = SCAR_QW4_SUB_DN_DT_BIAS; return 0;
    }
    if (strcmp(rest, "linear_attn.norm.weight") == 0) {
        out->action = QW4_ACT_RAW_F32; out->sub_id = SCAR_QW4_SUB_DN_NORM; return 0;
    }
    if (strcmp(rest, "linear_attn.out_proj.weight") == 0) {
        out->action = QW4_ACT_SC2D; out->sub_id = SCAR_QW4_SUB_DN_OUT_PROJ; out->sc2d_role = QW4_SC2D_ROLE_DENSE; return 0;
    }

    /* QSA (10x full_attention -> SCache O(1) transplant; indexer.* already dropped above) */
    if (strcmp(rest, "self_attn.q_proj.weight") == 0) {
        out->action = QW4_ACT_SC2D; out->sub_id = SCAR_QW4_SUB_QSA_Q_PROJ; out->sc2d_role = QW4_SC2D_ROLE_DENSE; return 0;
    }
    if (strcmp(rest, "self_attn.k_proj.weight") == 0) {
        out->action = QW4_ACT_SC2D; out->sub_id = SCAR_QW4_SUB_QSA_K_PROJ; out->sc2d_role = QW4_SC2D_ROLE_DENSE; return 0;
    }
    if (strcmp(rest, "self_attn.v_proj.weight") == 0) {
        out->action = QW4_ACT_SC2D; out->sub_id = SCAR_QW4_SUB_QSA_V_PROJ; out->sc2d_role = QW4_SC2D_ROLE_DENSE; return 0;
    }
    if (strcmp(rest, "self_attn.o_proj.weight") == 0) {
        out->action = QW4_ACT_SC2D; out->sub_id = SCAR_QW4_SUB_QSA_O_PROJ; out->sc2d_role = QW4_SC2D_ROLE_DENSE; return 0;
    }
    if (strcmp(rest, "self_attn.q_norm.weight") == 0) {
        out->action = QW4_ACT_RAW_F32; out->sub_id = SCAR_QW4_SUB_QSA_Q_NORM; return 0;
    }
    if (strcmp(rest, "self_attn.k_norm.weight") == 0) {
        out->action = QW4_ACT_RAW_F32; out->sub_id = SCAR_QW4_SUB_QSA_K_NORM; return 0;
    }

    /* MoE routers & experts */
    if (strcmp(rest, "mlp.gate.weight") == 0) {
        out->action = QW4_ACT_RAW_F16; out->sub_id = SCAR_QW4_SUB_MOE_GATE; return 0;
    }
    if (strcmp(rest, "mlp.shared_expert_gate.weight") == 0) {
        out->action = QW4_ACT_RAW_F16; out->sub_id = SCAR_QW4_SUB_MOE_SHARED_GATE; return 0;
    }
    if (strcmp(rest, "mlp.experts.gate_up_proj") == 0 || strcmp(rest, "mlp.experts.gate_up_proj.weight") == 0) {
        out->action = QW4_ACT_MOE_3D_GATE_UP; out->sub_id = SCAR_QW4_SUB_MOE_SLAB; return 0;
    }
    if (strcmp(rest, "mlp.experts.down_proj") == 0 || strcmp(rest, "mlp.experts.down_proj.weight") == 0) {
        out->action = QW4_ACT_MOE_3D_DOWN; out->sub_id = SCAR_QW4_SUB_MOE_SLAB; return 0;
    }
    if (strncmp(rest, "mlp.experts.", 12u) == 0) {
        uint32_t eid = 0u;
        const char* erest = NULL;
        if (qw4_parse_u32_prefix(rest + 12u, &eid, &erest) == 0 && erest[0] == '.') {
            erest++;
            if (strcmp(erest, "gate_up_proj.weight") == 0) {
                out->action = QW4_ACT_MOE_2D_EXP; out->aux_idx = eid; out->aux_kind = 0u; return 0;
            }
            if (strcmp(erest, "down_proj.weight") == 0) {
                out->action = QW4_ACT_MOE_2D_EXP; out->aux_idx = eid; out->aux_kind = 1u; return 0;
            }
        }
    }
    if (strcmp(rest, "mlp.shared_expert.gate_proj.weight") == 0) {
        out->action = QW4_ACT_MOE_SHARED; out->aux_kind = 2u; return 0;
    }
    if (strcmp(rest, "mlp.shared_expert.up_proj.weight") == 0) {
        out->action = QW4_ACT_MOE_SHARED; out->aux_kind = 3u; return 0;
    }
    if (strcmp(rest, "mlp.shared_expert.down_proj.weight") == 0) {
        out->action = QW4_ACT_MOE_SHARED; out->aux_kind = 4u; return 0;
    }

    /* PLE / Engram (Layer 1) */
    if (strncmp(rest, "ple.", 4u) == 0 || strncmp(rest, "engram.", 7u) == 0) {
        const char* pr = (rest[0] == 'p') ? (rest + 4u) : (rest + 7u);
        if (strcmp(pr, "key_proj.weight") == 0) {
            out->action = QW4_ACT_SC2D; out->sub_id = SCAR_QW4_SUB_PLE_KEY_PROJ; out->sc2d_role = QW4_SC2D_ROLE_DENSE; return 0;
        }
        if (strcmp(pr, "value_proj.weight") == 0) {
            out->action = QW4_ACT_SC2D; out->sub_id = SCAR_QW4_SUB_PLE_VALUE_PROJ; out->sc2d_role = QW4_SC2D_ROLE_DENSE; return 0;
        }
        if (strcmp(pr, "conv1d.weight") == 0 || strcmp(pr, "short_conv.weight") == 0) {
            out->action = QW4_ACT_RAW_F16; out->sub_id = SCAR_QW4_SUB_PLE_CONV1D; return 0;
        }
        if (strcmp(pr, "norm_key.weight") == 0) {
            out->action = QW4_ACT_RAW_F32; out->sub_id = SCAR_QW4_SUB_PLE_NORM_KEY; return 0;
        }
        if (strcmp(pr, "norm_query.weight") == 0) {
            out->action = QW4_ACT_RAW_F32; out->sub_id = SCAR_QW4_SUB_PLE_NORM_QUERY; return 0;
        }
        if (strcmp(pr, "norm_conv.weight") == 0) {
            out->action = QW4_ACT_RAW_F32; out->sub_id = SCAR_QW4_SUB_PLE_NORM_CONV; return 0;
        }
        /* Official Qwen4 nests embedding shards + I64 metadata under ple.ple_embedding.* (scoped strictly here!) */
        const char* pe = (strncmp(pr, "ple_embedding.", 14u) == 0) ? (pr + 14u) : pr;
        if (strncmp(pe, "ngram_embedding.shard_", 22u) == 0) {
            uint32_t sid = 0u;
            const char* srest = NULL;
            if (qw4_parse_u32_prefix(pe + 22u, &sid, &srest) == 0 &&
                strcmp(srest, ".weight") == 0 && sid < QW4_MAX_PLE_SHARDS) {
                out->action = QW4_ACT_PLE_SHARD;
                out->aux_idx = sid;
                return 0;
            }
        }
        if (strcmp(pe, "ngram_embedding.weight") == 0) {
            out->action = QW4_ACT_PLE_SHARD; out->aux_idx = 0u; return 0;
        }
        if (strcmp(pe, "layer_multipliers") == 0 || strcmp(pe, "multipliers") == 0) {
            out->action = QW4_ACT_RAW_I64; out->sub_id = SCAR_QW4_SUB_PLE_MULTIPLIERS; return 0;
        }
        if (strcmp(pe, "ngram_heads_offsets") == 0 || strcmp(pe, "head_offsets") == 0) {
            out->action = QW4_ACT_RAW_I64; out->sub_id = SCAR_QW4_SUB_PLE_HEAD_OFFSETS; return 0;
        }
        if (strcmp(pe, "ngram_heads_vocab_sizes") == 0 || strcmp(pe, "head_vocab_sizes") == 0) {
            out->action = QW4_ACT_RAW_I64; out->sub_id = SCAR_QW4_SUB_PLE_HEAD_VOCABS; return 0;
        }
    }

    out->action = QW4_ACT_UNKNOWN;
    return 0;
}

static int qw4_should_promote_raw_f16(Qw4Profile prof, uint32_t sub_id) {
    return (prof == QW4_PROF_INT4 && scar_qw4_sub_allows_raw_f16_mat(sub_id)) ? 1 : 0;
}

static ScarSci2DExtConfig qw4_make_sc2d_cfg(Qw4Profile prof, Qw4Sc2dRole role, uint32_t rows, uint32_t cols) {
    ScarSci2DExtConfig c;
    scar_sci2d_default_ext_config(&c, SCAR_SCI2D_CODEC_INT4_BLK64);
    c.use_fp16_scales = 1u;
    c.use_fwht_wide = (scar_core_sci2d_fwht_wide_width(cols) != 0u) ? 1u : 0u;

    if (role == QW4_SC2D_ROLE_EXPERT) {
        if (prof == QW4_PROF_COMPACT) {
            c.codec_mode = SCAR_SCI2D_CODEC_GOSSET_E8;
            c.use_e8_multishell = 0u;
        } else if (prof == QW4_PROF_HQ) {
            c.codec_mode = SCAR_SCI2D_CODEC_D4_VQ4;
            c.use_e8_multishell = 0u;
        } else if (prof == QW4_PROF_INT4) {
            c.codec_mode = SCAR_SCI2D_CODEC_INT4_BLK64;
            c.use_e8_multishell = 0u;
        } else {
            c.codec_mode = SCAR_SCI2D_CODEC_GOSSET_E8;
            c.use_e8_multishell = 1u;
        }
    } else if (role == QW4_SC2D_ROLE_DENSE) {
        if (prof == QW4_PROF_COMPACT) {
            c.codec_mode = SCAR_SCI2D_CODEC_D4_VQ4;
        } else {
            c.codec_mode = SCAR_SCI2D_CODEC_INT4_BLK64;
            if ((prof == QW4_PROF_HQ || prof == QW4_PROF_INT4) && cols >= 64u && rows >= 32u) {
                c.num_col_spikes = 4u;
            }
        }
    } else {
        /* HEAD (embed_tokens / lm_head): Tier-2 uses INT4_SCAR rank=16 under QW4_PROF_INT4 (rank=8 under HQ) */
        c.codec_mode = SCAR_SCI2D_CODEC_INT4_BLK64;
        if ((prof == QW4_PROF_HQ || prof == QW4_PROF_INT4) && rows >= 32u && cols >= 64u) {
            c.use_int4_scar = 1u;
            c.scar_rank = (prof == QW4_PROF_INT4) ? 16u : 8u;
        }
    }
    return c;
}

/* ============================================================================
 * 5. Tensor Encoding & Streaming LayerMoESlab + SCARENG1 + SCARBPE1 Pipeline
 * ============================================================================ */

static int qw4_encode_f32_to_sc2d_alloc(
    const float* mat,
    uint32_t rows,
    uint32_t cols,
    const ScarSci2DExtConfig* cfg,
    uint8_t** out_blob,
    size_t* out_len
) {
    *out_blob = NULL;
    *out_len = 0u;
    size_t need = scar_sci2d_encode_extended_to_buf(mat, rows, cols, cfg, NULL, 0u);
    if (need == 0u) return -1;
    uint8_t* buf = (uint8_t*)malloc(need);
    if (buf == NULL) return -1;
    size_t written = scar_sci2d_encode_extended_to_buf(mat, rows, cols, cfg, buf, need);
    if (written == 0u || written > need) {
        free(buf);
        return -1;
    }
    *out_blob = buf;
    *out_len = written;
    return 0;
}

static int qw4_append_raw_or_sc2d_entry(
    ScarQw4StreamWriter* writer,
    Qw4ShardCache* cache,
    const Qw4WeightMapEntry* entry,
    const Qw4Classified* cls,
    Qw4Profile prof,
    int64_t out_ple_mult[3],
    int* has_ple_mult,
    int64_t out_ple_offs[SCAR_ENGRAM_MAX_HEADS],
    uint32_t* out_ple_nheads,
    int64_t out_ple_vocabs[SCAR_ENGRAM_MAX_HEADS],
    uint32_t* out_ple_nvocabs
) {
    const ScarSafetensorsView* stv = NULL;
    const ScarSafetensorsTensorInfo* info = NULL;
    if (qw4_cache_resolve(cache, entry, &stv, &info) != 0) return -1;

    uint32_t tid = scar_qw4_make_tensor_id(cls->layer_idx, cls->sub_id);
    if (tid == 0u) return -1;

    if (cls->action == QW4_ACT_RAW_I64) {
        if (info->dtype != SCAR_ST_DT_I64 || info->numel == 0ULL || info->numel > 65536ULL) {
            fprintf(stderr, "scar-qw4-convert: invalid I64 tensor '%s'\n", entry->name);
            return -1;
        }
        size_t n = (size_t)info->numel;
        int64_t* vals = (int64_t*)malloc(n * sizeof(int64_t));
        uint8_t* le_bytes = (uint8_t*)malloc(n * 8u);
        if (vals == NULL || le_bytes == NULL) {
            free(vals); free(le_bytes); return -1;
        }
        if (scar_safetensors_read_i64(stv, info, vals, n) != 0) {
            free(vals); free(le_bytes); return -1;
        }
        for (size_t i = 0u; i < n; ++i) {
            uint64_t u = 0ULL;
            memcpy(&u, &vals[i], 8u);
            scar_st_le64(le_bytes + i * 8u, u);
        }
        /* Capture PLE metadata for SCARENG1 emission (fail-closed on duplicates) */
        if (cls->sub_id == SCAR_QW4_SUB_PLE_MULTIPLIERS) {
            if (*has_ple_mult || n < 2u || n > 3u) { free(vals); free(le_bytes); return -1; }
            out_ple_mult[0] = vals[0];
            out_ple_mult[1] = vals[1];
            out_ple_mult[2] = (n == 3u) ? vals[2] : 1LL;
            *has_ple_mult = 1;
        } else if (cls->sub_id == SCAR_QW4_SUB_PLE_HEAD_OFFSETS) {
            if (*out_ple_nheads > 0u || n == 0u || n > SCAR_ENGRAM_MAX_HEADS) { free(vals); free(le_bytes); return -1; }
            memcpy(out_ple_offs, vals, n * sizeof(int64_t));
            *out_ple_nheads = (uint32_t)n;
        } else if (cls->sub_id == SCAR_QW4_SUB_PLE_HEAD_VOCABS) {
            if (*out_ple_nvocabs > 0u || n == 0u || n > SCAR_ENGRAM_MAX_HEADS) { free(vals); free(le_bytes); return -1; }
            memcpy(out_ple_vocabs, vals, n * sizeof(int64_t));
            *out_ple_nvocabs = (uint32_t)n;
        }
        int rc = scar_qw4_writer_append_tensor(
            writer, tid, cls->layer_idx, SCAR_QW4_TKIND_RAW_I64, cls->sub_id,
            (uint32_t)n, 1u, 0u, le_bytes, (uint64_t)n * 8ULL);
        free(vals);
        free(le_bytes);
        return rc;
    }

    uint64_t f32_bytes64 = 0ULL;
    if (info->numel == 0ULL ||
        scar_checked_mul_u64(info->numel, 4ULL, &f32_bytes64) != 0 ||
        !scar_u64_fits_size_t(f32_bytes64)) {
        return -1;
    }
    uint32_t rows = 1u, cols = 1u;
    if (info->ndim == 1u) {
        if (info->shape[0] == 0ULL || info->shape[0] > UINT32_MAX) return -1;
        rows = (uint32_t)info->shape[0];
        cols = 1u;
    } else if (info->ndim == 2u) {
        if (info->shape[0] == 0ULL || info->shape[0] > UINT32_MAX ||
            info->shape[1] == 0ULL || info->shape[1] > UINT32_MAX) return -1;
        rows = (uint32_t)info->shape[0];
        cols = (uint32_t)info->shape[1];
    } else if (info->ndim == 3u && cls->action == QW4_ACT_RAW_F16) {
        /* conv1d weights [C, 1, K] */
        uint64_t c_flat = 0ULL;
        if (info->shape[0] == 0ULL || info->shape[0] > UINT32_MAX ||
            scar_checked_mul_u64(info->shape[1], info->shape[2], &c_flat) != 0 ||
            c_flat == 0ULL || c_flat > UINT32_MAX) return -1;
        rows = (uint32_t)info->shape[0];
        cols = (uint32_t)c_flat;
    } else {
        fprintf(stderr, "scar-qw4-convert: unexpected ndim=%u on '%s'\n", info->ndim, entry->name);
        return -1;
    }

    size_t numel = (size_t)info->numel;
    float* f32 = (float*)malloc((size_t)f32_bytes64);
    if (f32 == NULL) return -1;
    if (scar_safetensors_read_f32(stv, info, f32, numel) != 0) {
        free(f32);
        return -1;
    }

    int rc = -1;
    const int promote_f16 = (cls->action == QW4_ACT_SC2D && qw4_should_promote_raw_f16(prof, cls->sub_id)) ? 1 : 0;
    if (cls->action == QW4_ACT_SC2D && info->ndim != 2u) {
        fprintf(stderr, "scar-qw4-convert: SC2D target '%s' must be 2D\n", entry->name);
        free(f32);
        return -1;
    }
    if (cls->action == QW4_ACT_RAW_F32) {
        uint8_t* bytes = (uint8_t*)malloc((size_t)f32_bytes64);
        if (bytes != NULL) {
            for (size_t i = 0u; i < numel; ++i) {
                float v = scar_core_sanitize_f32(f32[i]);
                scar_st_u32(bytes + i * 4u, scar_f32_to_bits(v));
            }
            rc = scar_qw4_writer_append_tensor(
                writer, tid, cls->layer_idx, SCAR_QW4_TKIND_RAW_FP32, cls->sub_id,
                rows, cols, 0u, bytes, f32_bytes64);
            free(bytes);
        }
    } else if (cls->action == QW4_ACT_RAW_F16 || promote_f16) {
        /* Explicit BF16/FP32 -> finite FP16 conversion (never raw BF16 byte copy!) */
        uint8_t* bytes = (uint8_t*)malloc(numel * 2u);
        if (bytes != NULL) {
            for (size_t i = 0u; i < numel; ++i) {
                uint16_t h = (uint16_t)scar_core_f32_to_f16_finite_bits(f32[i]);
                scar_st_le16(bytes + i * 2u, h);
            }
            rc = scar_qw4_writer_append_tensor(
                writer, tid, cls->layer_idx, SCAR_QW4_TKIND_RAW_FP16, cls->sub_id,
                rows, cols, 0u, bytes, (uint64_t)numel * 2ULL);
            free(bytes);
        }
    } else if (cls->action == QW4_ACT_SC2D) {
        ScarSci2DExtConfig scfg = qw4_make_sc2d_cfg(prof, cls->sc2d_role, rows, cols);
        uint8_t* blob = NULL;
        size_t blob_len = 0u;
        if (qw4_encode_f32_to_sc2d_alloc(f32, rows, cols, &scfg, &blob, &blob_len) == 0) {
            rc = scar_qw4_writer_append_tensor(
                writer, tid, cls->layer_idx, SCAR_QW4_TKIND_SC2D_BLOB, cls->sub_id,
                rows, cols, 0u, blob, (uint64_t)blob_len);
            free(blob);
        }
    }
    free(f32);
    return rc;
}

typedef struct {
    int  idx_3d_gate_up;
    int  idx_3d_down;
    int  idx_shared[3]; /* 0=gate, 1=up, 2=down */
    int* idx_2d_gate_up; /* [num_experts] */
    int* idx_2d_down;    /* [num_experts] */
    int  has_any;
} Qw4LayerMoeRefs;

static int qw4_build_and_append_layer_moe_slab(
    ScarQw4StreamWriter* writer,
    Qw4ShardCache* cache,
    const Qw4WeightIndex* widx,
    uint32_t layer_idx,
    const Qw4ModelConfig* cfg,
    const Qw4LayerMoeRefs* refs,
    Qw4Profile prof
) {
    if (!refs->has_any) return 0;
    const uint32_t E = cfg->num_experts;
    if (E == 0u || E > 4096u) {
        fprintf(stderr, "scar-qw4-convert: layer %u invalid num_experts=%u for MoE slab\n", layer_idx, E);
        return -1;
    }
    int has_shared = (refs->idx_shared[0] >= 0 && refs->idx_shared[1] >= 0 && refs->idx_shared[2] >= 0) ? 1 : 0;
    if ((refs->idx_shared[0] >= 0 || refs->idx_shared[1] >= 0 || refs->idx_shared[2] >= 0) && !has_shared) {
        fprintf(stderr, "scar-qw4-convert: layer %u has incomplete shared_expert projections\n", layer_idx);
        return -1;
    }

    uint32_t total_entries = E * 2u + (has_shared ? 3u : 0u);
    ScarMoeSlabEntryInput* entries = (ScarMoeSlabEntryInput*)calloc(total_entries, sizeof(ScarMoeSlabEntryInput));
    uint8_t** owned_blobs = (uint8_t**)calloc(total_entries, sizeof(uint8_t*));
    if (entries == NULL || owned_blobs == NULL) {
        free(entries); free(owned_blobs); return -1;
    }

    int rc = -1;
    uint32_t out_k = 0u;
    float* exp_buf = NULL;
    size_t exp_buf_cap = 0u;

    /* 1. Routed experts: 3D fused OR per-expert 2D, sliced 1 expert at a time */
    if (refs->idx_3d_gate_up >= 0 || refs->idx_3d_down >= 0) {
        if (refs->idx_3d_gate_up < 0 || refs->idx_3d_down < 0) {
            fprintf(stderr, "scar-qw4-convert: layer %u has incomplete 3D MoE pair\n", layer_idx);
            goto cleanup;
        }
        const ScarSafetensorsView* v_gu = NULL;
        const ScarSafetensorsTensorInfo* i_gu = NULL;
        const ScarSafetensorsView* v_dn = NULL;
        const ScarSafetensorsTensorInfo* i_dn = NULL;
        if (qw4_cache_resolve(cache, &widx->entries[refs->idx_3d_gate_up], &v_gu, &i_gu) != 0 ||
            qw4_cache_resolve(cache, &widx->entries[refs->idx_3d_down], &v_dn, &i_dn) != 0) {
            goto cleanup;
        }
        if (i_gu->ndim != 3u || i_dn->ndim != 3u || i_gu->shape[0] != (uint64_t)E || i_dn->shape[0] != (uint64_t)E ||
            i_gu->shape[1] == 0ULL || i_gu->shape[1] > UINT32_MAX ||
            i_gu->shape[2] == 0ULL || i_gu->shape[2] > UINT32_MAX ||
            i_dn->shape[1] == 0ULL || i_dn->shape[1] > UINT32_MAX ||
            i_dn->shape[2] == 0ULL || i_dn->shape[2] > UINT32_MAX) {
            fprintf(stderr, "scar-qw4-convert: layer %u 3D MoE shape mismatch\n", layer_idx);
            goto cleanup;
        }
        uint32_t gu_r = (uint32_t)i_gu->shape[1], gu_c = (uint32_t)i_gu->shape[2];
        uint32_t dn_r = (uint32_t)i_dn->shape[1], dn_c = (uint32_t)i_dn->shape[2];
        size_t gu_n = 0u, dn_n = 0u, need_bytes = 0u;
        if (scar_checked_mul_sz((size_t)gu_r, (size_t)gu_c, &gu_n) != 0 ||
            scar_checked_mul_sz((size_t)dn_r, (size_t)dn_c, &dn_n) != 0) {
            goto cleanup;
        }
        size_t need_n = (gu_n > dn_n) ? gu_n : dn_n;
        if (need_n == 0u || scar_checked_mul_sz(need_n, sizeof(float), &need_bytes) != 0) goto cleanup;
        exp_buf = (float*)malloc(need_bytes);
        if (exp_buf == NULL) goto cleanup;
        exp_buf_cap = need_n;

        ScarSci2DExtConfig gu_cfg = qw4_make_sc2d_cfg(prof, QW4_SC2D_ROLE_EXPERT, gu_r, gu_c);
        ScarSci2DExtConfig dn_cfg = qw4_make_sc2d_cfg(prof, QW4_SC2D_ROLE_EXPERT, dn_r, dn_c);

        /* Encode all gate_up slices first (keeps shard A hot in LRU), then all down slices (keeps shard B hot) */
        for (uint32_t e = 0u; e < E; ++e) {
            if (qw4_cache_resolve(cache, &widx->entries[refs->idx_3d_gate_up], &v_gu, &i_gu) != 0) goto cleanup;
            if (scar_safetensors_read_slice_f32(v_gu, i_gu, (uint64_t)e * (uint64_t)gu_n, gu_n, exp_buf) != 0) goto cleanup;
            uint8_t* blob = NULL; size_t blen = 0u;
            if (qw4_encode_f32_to_sc2d_alloc(exp_buf, gu_r, gu_c, &gu_cfg, &blob, &blen) != 0 || blen > UINT32_MAX) {
                free(blob); goto cleanup;
            }
            owned_blobs[out_k] = blob;
            entries[out_k++] = (ScarMoeSlabEntryInput){ e, 0u, blob, (uint32_t)blen };
        }
        for (uint32_t e = 0u; e < E; ++e) {
            if (qw4_cache_resolve(cache, &widx->entries[refs->idx_3d_down], &v_dn, &i_dn) != 0) goto cleanup;
            if (scar_safetensors_read_slice_f32(v_dn, i_dn, (uint64_t)e * (uint64_t)dn_n, dn_n, exp_buf) != 0) goto cleanup;
            uint8_t* blob = NULL; size_t blen = 0u;
            if (qw4_encode_f32_to_sc2d_alloc(exp_buf, dn_r, dn_c, &dn_cfg, &blob, &blen) != 0 || blen > UINT32_MAX) {
                free(blob); goto cleanup;
            }
            owned_blobs[out_k] = blob;
            entries[out_k++] = (ScarMoeSlabEntryInput){ e, 1u, blob, (uint32_t)blen };
        }
    } else {
        for (uint32_t e = 0u; e < E; ++e) {
            int pair[2] = { refs->idx_2d_gate_up[e], refs->idx_2d_down[e] };
            for (uint32_t pk = 0u; pk < 2u; ++pk) {
                if (pair[pk] < 0) {
                    fprintf(stderr, "scar-qw4-convert: layer %u missing expert %u proj %u\n", layer_idx, e, pk);
                    goto cleanup;
                }
                const ScarSafetensorsView* v = NULL;
                const ScarSafetensorsTensorInfo* info = NULL;
                if (qw4_cache_resolve(cache, &widx->entries[pair[pk]], &v, &info) != 0) goto cleanup;
                if (info->ndim != 2u || info->numel == 0ULL ||
                    info->shape[0] == 0ULL || info->shape[0] > UINT32_MAX ||
                    info->shape[1] == 0ULL || info->shape[1] > UINT32_MAX ||
                    !scar_u64_fits_size_t(info->numel)) goto cleanup;
                size_t n = (size_t)info->numel;
                if (n > exp_buf_cap) {
                    size_t nbytes = 0u;
                    if (scar_checked_mul_sz(n, sizeof(float), &nbytes) != 0) goto cleanup;
                    float* nb = (float*)realloc(exp_buf, nbytes);
                    if (nb == NULL) goto cleanup;
                    exp_buf = nb; exp_buf_cap = n;
                }
                if (scar_safetensors_read_f32(v, info, exp_buf, n) != 0) goto cleanup;
                uint32_t er = (uint32_t)info->shape[0], ec = (uint32_t)info->shape[1];
                ScarSci2DExtConfig ecfg = qw4_make_sc2d_cfg(prof, QW4_SC2D_ROLE_EXPERT, er, ec);
                uint8_t* blob = NULL; size_t blen = 0u;
                if (qw4_encode_f32_to_sc2d_alloc(exp_buf, er, ec, &ecfg, &blob, &blen) != 0 || blen > UINT32_MAX) {
                    free(blob); goto cleanup;
                }
                owned_blobs[out_k] = blob;
                entries[out_k++] = (ScarMoeSlabEntryInput){ e, pk, blob, (uint32_t)blen };
            }
        }
    }

    /* 2. Optional shared expert (proj_kind = 2, 3, 4; expert_id = E) */
    if (has_shared) {
        for (uint32_t s = 0u; s < 3u; ++s) {
            const ScarSafetensorsView* v = NULL;
            const ScarSafetensorsTensorInfo* info = NULL;
            if (qw4_cache_resolve(cache, &widx->entries[refs->idx_shared[s]], &v, &info) != 0) goto cleanup;
            if (info->ndim != 2u || info->numel == 0ULL ||
                info->shape[0] == 0ULL || info->shape[0] > UINT32_MAX ||
                info->shape[1] == 0ULL || info->shape[1] > UINT32_MAX ||
                !scar_u64_fits_size_t(info->numel)) goto cleanup;
            size_t n = (size_t)info->numel;
            if (n > exp_buf_cap) {
                size_t nbytes = 0u;
                if (scar_checked_mul_sz(n, sizeof(float), &nbytes) != 0) goto cleanup;
                float* nb = (float*)realloc(exp_buf, nbytes);
                if (nb == NULL) goto cleanup;
                exp_buf = nb; exp_buf_cap = n;
            }
            if (scar_safetensors_read_f32(v, info, exp_buf, n) != 0) goto cleanup;
            uint32_t sr = (uint32_t)info->shape[0], sc = (uint32_t)info->shape[1];
            ScarSci2DExtConfig scfg = qw4_make_sc2d_cfg(prof, QW4_SC2D_ROLE_DENSE, sr, sc);
            uint8_t* blob = NULL; size_t blen = 0u;
            if (qw4_encode_f32_to_sc2d_alloc(exp_buf, sr, sc, &scfg, &blob, &blen) != 0 || blen > UINT32_MAX) {
                free(blob); goto cleanup;
            }
            owned_blobs[out_k] = blob;
            entries[out_k++] = (ScarMoeSlabEntryInput){ E, 2u + s, blob, (uint32_t)blen };
        }
    }

    size_t slab_need = scar_qw4_pack_moe_slab_to_buf(E, (uint32_t)has_shared, cfg->moe_top_k,
                                                     entries, out_k, NULL, 0u);
    if (slab_need == 0u) {
        fprintf(stderr, "scar-qw4-convert: layer %u LayerMoESlab pack failed (exceeds 2 GiB slab cap?)\n", layer_idx);
        goto cleanup;
    }
    uint8_t* slab_buf = (uint8_t*)malloc(slab_need);
    if (slab_buf == NULL) goto cleanup;
    size_t slab_written = scar_qw4_pack_moe_slab_to_buf(E, (uint32_t)has_shared, cfg->moe_top_k,
                                                        entries, out_k, slab_buf, slab_need);
    if (slab_written == 0u) {
        free(slab_buf);
        goto cleanup;
    }
    uint32_t tid = scar_qw4_make_tensor_id(layer_idx, SCAR_QW4_SUB_MOE_SLAB);
    rc = scar_qw4_writer_append_tensor(
        writer, tid, layer_idx, SCAR_QW4_TKIND_LAYER_MOE_SLAB, SCAR_QW4_SUB_MOE_SLAB,
        E, out_k, (uint32_t)has_shared, slab_buf, (uint64_t)slab_written);
    free(slab_buf);

cleanup:
    free(exp_buf);
    for (uint32_t i = 0u; i < total_entries; ++i) free(owned_blobs[i]);
    free(owned_blobs);
    free(entries);
    return rc;
}

typedef struct {
    const char* model_dir;
    const char* out_model;
    const char* out_engram;
    const char* out_bpe;
    Qw4Profile  profile;
    uint32_t    max_layers; /* 0 = all */
} Qw4ConvertOpts;

static int qw4_convert_model(const Qw4ConvertOpts* opts) {
    /* 1. Strict path aliasing validation (output vs output, output vs model_dir) */
    const char* out_names[3];
    const char* out_paths[3];
    size_t n_out = 0u;
    out_names[n_out] = "--out-model"; out_paths[n_out] = opts->out_model; n_out++;
    if (opts->out_engram != NULL) {
        out_names[n_out] = "--out-engram"; out_paths[n_out] = opts->out_engram; n_out++;
    }
    if (opts->out_bpe != NULL) {
        out_names[n_out] = "--out-bpe"; out_paths[n_out] = opts->out_bpe; n_out++;
    }
    const char* in_names[1] = { "--model-dir" };
    const char* in_paths[1] = { opts->model_dir };
    if (scar_cli_check_path_aliasing("scar-qw4-convert:", out_names, out_paths, n_out, in_names, in_paths, 1u) != 0) {
        return -1;
    }
    for (size_t i = 0u; i < n_out; ++i) {
        if (scar_path_in_dir_may_alias(out_paths[i], opts->model_dir)) {
            fprintf(stderr, "scar-qw4-convert: output '%s' (%s) aliases inside --model-dir '%s'\n",
                    out_names[i], out_paths[i], opts->model_dir);
            return -1;
        }
    }

    /* 2. Load config.json & weight index */
    Qw4ModelConfig mcfg;
    if (qw4_load_config(opts->model_dir, &mcfg) != 0) return -1;
    uint32_t eff_layers = (opts->max_layers > 0u && opts->max_layers < mcfg.num_layers)
        ? opts->max_layers : mcfg.num_layers;

    Qw4WeightIndex widx;
    if (qw4_load_weight_index(opts->model_dir, &widx) != 0) return -1;

    /* 3. Classify every tensor in index (fail closed on unknown/FP8!) */
    Qw4Classified* cls_arr = (Qw4Classified*)calloc(widx.count, sizeof(Qw4Classified));
    Qw4LayerMoeRefs* moe_refs = (Qw4LayerMoeRefs*)calloc(eff_layers, sizeof(Qw4LayerMoeRefs));
    int* ple_shard_idx = (int*)malloc(QW4_MAX_PLE_SHARDS * sizeof(int));
    if (cls_arr == NULL || moe_refs == NULL || ple_shard_idx == NULL) {
        free(cls_arr); free(moe_refs); free(ple_shard_idx); qw4_index_free(&widx); return -1;
    }
    for (uint32_t i = 0u; i < QW4_MAX_PLE_SHARDS; ++i) ple_shard_idx[i] = -1;
    for (uint32_t l = 0u; l < eff_layers; ++l) {
        moe_refs[l].idx_3d_gate_up = -1;
        moe_refs[l].idx_3d_down = -1;
        moe_refs[l].idx_shared[0] = moe_refs[l].idx_shared[1] = moe_refs[l].idx_shared[2] = -1;
        if (mcfg.num_experts > 0u) {
            moe_refs[l].idx_2d_gate_up = (int*)malloc(mcfg.num_experts * sizeof(int));
            moe_refs[l].idx_2d_down    = (int*)malloc(mcfg.num_experts * sizeof(int));
            if (moe_refs[l].idx_2d_gate_up == NULL || moe_refs[l].idx_2d_down == NULL) {
                for (uint32_t j = 0u; j <= l; ++j) {
                    free(moe_refs[j].idx_2d_gate_up);
                    free(moe_refs[j].idx_2d_down);
                }
                free(moe_refs); free(cls_arr); free(ple_shard_idx); qw4_index_free(&widx); return -1;
            }
            for (uint32_t e = 0u; e < mcfg.num_experts; ++e) {
                moe_refs[l].idx_2d_gate_up[e] = -1;
                moe_refs[l].idx_2d_down[e] = -1;
            }
        }
    }

    int rc = -1;
    uint32_t dropped_cnt = 0u;
    uint32_t max_ple_shard_seen = 0u;
    uint32_t ple_shard_count = 0u;
    int has_qsa = 0;

    for (uint32_t i = 0u; i < widx.count; ++i) {
        if (qw4_classify_tensor(widx.entries[i].name, mcfg.num_layers, &cls_arr[i]) != 0) goto cleanup;
        Qw4Classified* c = &cls_arr[i];
        if (c->action == QW4_ACT_UNKNOWN) {
            fprintf(stderr, "scar-qw4-convert: unrecognized tensor '%s' (fail-closed)\n", widx.entries[i].name);
            goto cleanup;
        }
        if (c->action == QW4_ACT_DROP) {
            dropped_cnt++;
            continue;
        }
        if (c->layer_idx != 0xFFFFFFFFu && c->layer_idx >= eff_layers) {
            /* Skipped by --max-layers */
            c->action = QW4_ACT_DROP;
            continue;
        }
        if (c->sub_id == SCAR_QW4_SUB_QSA_Q_PROJ) has_qsa = 1;
        if (c->action == QW4_ACT_PLE_SHARD) {
            if (ple_shard_idx[c->aux_idx] >= 0) {
                fprintf(stderr, "scar-qw4-convert: duplicate PLE shard %u\n", c->aux_idx);
                goto cleanup;
            }
            ple_shard_idx[c->aux_idx] = (int)i;
            ple_shard_count++;
            if (c->aux_idx + 1u > max_ple_shard_seen) max_ple_shard_seen = c->aux_idx + 1u;
        } else if (c->action == QW4_ACT_MOE_3D_GATE_UP) {
            if (mcfg.num_experts == 0u || moe_refs[c->layer_idx].idx_3d_gate_up >= 0) {
                fprintf(stderr, "scar-qw4-convert: invalid/duplicate 3D gate_up in layer %u\n", c->layer_idx);
                goto cleanup;
            }
            moe_refs[c->layer_idx].idx_3d_gate_up = (int)i;
            moe_refs[c->layer_idx].has_any = 1;
        } else if (c->action == QW4_ACT_MOE_3D_DOWN) {
            if (mcfg.num_experts == 0u || moe_refs[c->layer_idx].idx_3d_down >= 0) {
                fprintf(stderr, "scar-qw4-convert: invalid/duplicate 3D down in layer %u\n", c->layer_idx);
                goto cleanup;
            }
            moe_refs[c->layer_idx].idx_3d_down = (int)i;
            moe_refs[c->layer_idx].has_any = 1;
        } else if (c->action == QW4_ACT_MOE_2D_EXP) {
            if (mcfg.num_experts == 0u || c->aux_idx >= mcfg.num_experts) {
                fprintf(stderr, "scar-qw4-convert: expert_id %u >= num_experts %u\n", c->aux_idx, mcfg.num_experts);
                goto cleanup;
            }
            int* slot = (c->aux_kind == 0u) ? &moe_refs[c->layer_idx].idx_2d_gate_up[c->aux_idx]
                                            : &moe_refs[c->layer_idx].idx_2d_down[c->aux_idx];
            if (*slot >= 0) {
                fprintf(stderr, "scar-qw4-convert: duplicate 2D MoE expert %u proj %u in layer %u\n",
                        c->aux_idx, c->aux_kind, c->layer_idx);
                goto cleanup;
            }
            *slot = (int)i;
            moe_refs[c->layer_idx].has_any = 1;
        } else if (c->action == QW4_ACT_MOE_SHARED) {
            if (mcfg.num_experts == 0u || moe_refs[c->layer_idx].idx_shared[c->aux_kind - 2u] >= 0) {
                fprintf(stderr, "scar-qw4-convert: invalid/duplicate shared_expert in layer %u\n", c->layer_idx);
                goto cleanup;
            }
            moe_refs[c->layer_idx].idx_shared[c->aux_kind - 2u] = (int)i;
            moe_refs[c->layer_idx].has_any = 1;
        }
    }

    /* Fail closed on mixed 3D + 2D MoE tensors in the same layer */
    for (uint32_t l = 0u; l < eff_layers; ++l) {
        int has_3d = (moe_refs[l].idx_3d_gate_up >= 0 || moe_refs[l].idx_3d_down >= 0) ? 1 : 0;
        int has_2d = 0;
        if (mcfg.num_experts > 0u) {
            for (uint32_t e = 0u; e < mcfg.num_experts; ++e) {
                if (moe_refs[l].idx_2d_gate_up[e] >= 0 || moe_refs[l].idx_2d_down[e] >= 0) { has_2d = 1; break; }
            }
        }
        if (has_3d && has_2d) {
            fprintf(stderr, "scar-qw4-convert: layer %u mixes 3D and 2D MoE expert layouts\n", l);
            goto cleanup;
        }
    }

    if (ple_shard_count > 0u) {
        if (ple_shard_count != max_ple_shard_seen) {
            fprintf(stderr, "scar-qw4-convert: non-contiguous PLE shards (count=%u, max=%u)\n",
                    ple_shard_count, max_ple_shard_seen);
            goto cleanup;
        }
    } else if (opts->out_engram != NULL) {
        fprintf(stderr, "scar-qw4-convert: --out-engram specified but checkpoint has no PLE shards\n");
        goto cleanup;
    }

    /* Pre-validate & convert optional tokenizer.json -> SCARBPE1 in memory BEFORE committing any disk outputs */
    uint8_t* bpe_buf = NULL;
    size_t   bpe_len = 0u;
    if (opts->out_bpe != NULL) {
        struct stat bst;
        errno = 0;
        if (lstat(opts->out_bpe, &bst) == 0) {
            if (!S_ISREG(bst.st_mode)) {
                fprintf(stderr, "scar-qw4-convert: --out-bpe '%s' exists and is not a regular file\n", opts->out_bpe);
                goto cleanup;
            }
        } else if (errno != ENOENT) {
            fprintf(stderr, "scar-qw4-convert: cannot stat --out-bpe '%s' (errno=%d)\n", opts->out_bpe, errno);
            goto cleanup;
        }
        char tok_path[QW4_MAX_PATH_LEN];
        if (qw4_join_path(opts->model_dir, "tokenizer.json", tok_path, sizeof(tok_path)) != 0) goto cleanup;
        struct stat tst;
        errno = 0;
        if (lstat(tok_path, &tst) != 0) {
            if (errno != ENOENT) {
                fprintf(stderr, "scar-qw4-convert: cannot stat '%s' (errno=%d)\n", tok_path, errno);
                goto cleanup;
            }
            /* Official Qwen4-35B-A3B layout: tokenizer-compat/tokenizer.json (reject symlinked compat dir!) */
            char compat_dir[QW4_MAX_PATH_LEN];
            struct stat dst;
            if (qw4_join_path(opts->model_dir, "tokenizer-compat", compat_dir, sizeof(compat_dir)) != 0) goto cleanup;
            errno = 0;
            if (lstat(compat_dir, &dst) != 0 || !S_ISDIR(dst.st_mode)) {
                fprintf(stderr, "scar-qw4-convert: tokenizer.json not found and '%s' is not a regular directory\n", compat_dir);
                goto cleanup;
            }
            if (qw4_join_path(compat_dir, "tokenizer.json", tok_path, sizeof(tok_path)) != 0) goto cleanup;
        }
        for (size_t i = 0u; i < n_out; ++i) {
            if (scar_paths_may_alias(out_paths[i], tok_path)) {
                fprintf(stderr, "scar-qw4-convert: output '%s' (%s) aliases tokenizer input '%s'\n",
                        out_names[i], out_paths[i], tok_path);
                goto cleanup;
            }
        }
        size_t jlen = 0u;
        uint8_t* jraw = qw4_read_regular_file(tok_path, QW4_MAX_TOKENIZER_BYTES, &jlen);
        if (jraw == NULL) {
            fprintf(stderr, "scar-qw4-convert: failed to read regular tokenizer.json at '%s'\n", tok_path);
            goto cleanup;
        }
        int brc = scar_bpe_convert_hf_tokenizer_json(
            jraw, jlen, mcfg.bos_id, mcfg.eos_id, mcfg.vocab_size, 1, &bpe_buf, &bpe_len);
        free(jraw);
        if (brc != 0 || bpe_buf == NULL || bpe_len == 0u) {
            fprintf(stderr, "scar-qw4-convert: tokenizer.json -> SCARBPE1 conversion failed\n");
            free(bpe_buf); bpe_buf = NULL;
            goto cleanup;
        }
    }

    /* 4. Open 2-slot LRU shard cache & begin SCARQW41 atomic stream writer (staged tmp until all outputs ready!) */
    Qw4ShardCache cache;
    qw4_cache_init(&cache, opts->model_dir);

    uint32_t qw4_flags = (has_qsa ? SCAR_QW4_FLAG_HAS_SCACHE_10 : 0u) |
                         ((ple_shard_count > 0u && opts->out_engram != NULL) ? SCAR_QW4_FLAG_HAS_ENGRAM_EXT : 0u);
    uint32_t max_descs = widx.count + eff_layers + 16u;
    if (max_descs > SCAR_QW4_MAX_TENSORS) max_descs = SCAR_QW4_MAX_TENSORS;

    ScarQw4StreamWriter qw4_w;
    memset(&qw4_w, 0, sizeof(qw4_w));
    qw4_w.fd = -1;
    ScarEngramStreamWriter eng_w;
    memset(&eng_w, 0, sizeof(eng_w));
    eng_w.fd = -1;
    int has_staged_eng = 0;

    if (scar_qw4_writer_begin(&qw4_w, opts->out_model, qw4_flags, mcfg.d_model, eff_layers,
                              mcfg.vocab_size, mcfg.num_experts,
                              (mcfg.num_experts > 0u) ? mcfg.moe_top_k : 0u, max_descs) != 0) {
        fprintf(stderr, "scar-qw4-convert: failed to begin SCARQW41 writer at '%s'\n", opts->out_model);
        qw4_cache_close(&cache);
        free(bpe_buf);
        goto cleanup;
    }

    int64_t  ple_mult[3] = { 1LL, 1LL, 1LL };
    int      has_ple_mult = 0;
    int64_t  ple_offs[SCAR_ENGRAM_MAX_HEADS];
    int64_t  ple_vocabs[SCAR_ENGRAM_MAX_HEADS];
    uint32_t ple_nheads = 0u, ple_nvocabs = 0u;
    memset(ple_offs, 0, sizeof(ple_offs));
    memset(ple_vocabs, 0, sizeof(ple_vocabs));

    /* 4a. Emit root tensors */
    for (uint32_t i = 0u; i < widx.count; ++i) {
        Qw4Classified* c = &cls_arr[i];
        if (c->layer_idx == 0xFFFFFFFFu &&
            (c->action == QW4_ACT_SC2D || c->action == QW4_ACT_RAW_F16 ||
             c->action == QW4_ACT_RAW_F32 || c->action == QW4_ACT_RAW_I64)) {
            if (qw4_append_raw_or_sc2d_entry(&qw4_w, &cache, &widx.entries[i], c, opts->profile,
                                             ple_mult, &has_ple_mult, ple_offs, &ple_nheads,
                                             ple_vocabs, &ple_nvocabs) != 0) {
                scar_qw4_writer_abort(&qw4_w);
                qw4_cache_close(&cache);
                free(bpe_buf);
                goto cleanup;
            }
        }
    }

    /* 4b. Emit per-layer tensors & contiguous LayerMoESlab in logical layer order 0..eff_layers-1 */
    for (uint32_t l = 0u; l < eff_layers; ++l) {
        for (uint32_t i = 0u; i < widx.count; ++i) {
            Qw4Classified* c = &cls_arr[i];
            if (c->layer_idx == l &&
                (c->action == QW4_ACT_SC2D || c->action == QW4_ACT_RAW_F16 ||
                 c->action == QW4_ACT_RAW_F32 || c->action == QW4_ACT_RAW_I64)) {
                if (qw4_append_raw_or_sc2d_entry(&qw4_w, &cache, &widx.entries[i], c, opts->profile,
                                                 ple_mult, &has_ple_mult, ple_offs, &ple_nheads,
                                                 ple_vocabs, &ple_nvocabs) != 0) {
                    scar_qw4_writer_abort(&qw4_w);
                    qw4_cache_close(&cache);
                    free(bpe_buf);
                    goto cleanup;
                }
            }
        }
        if (qw4_build_and_append_layer_moe_slab(&qw4_w, &cache, &widx, l, &mcfg, &moe_refs[l], opts->profile) != 0) {
            scar_qw4_writer_abort(&qw4_w);
            qw4_cache_close(&cache);
            free(bpe_buf);
            goto cleanup;
        }
    }

    /* 5. Stream PLE/Engram shards in STRICT numeric order 0..ple_shard_count-1 into staged SCARENG1 tmp */
    if (ple_shard_count > 0u && opts->out_engram != NULL) {
        uint64_t total_ple_rows = 0ULL;
        uint32_t ple_row_dim = 0u;
        for (uint32_t s = 0u; s < ple_shard_count; ++s) {
            const ScarSafetensorsView* v = NULL;
            const ScarSafetensorsTensorInfo* info = NULL;
            if (qw4_cache_resolve(&cache, &widx.entries[ple_shard_idx[s]], &v, &info) != 0 ||
                info->ndim != 2u || info->shape[0] == 0ULL || info->shape[1] == 0ULL ||
                info->shape[1] > SCAR_ENGRAM_MAX_ROW_DIM || (info->shape[1] & 63ULL) != 0ULL) {
                fprintf(stderr, "scar-qw4-convert: invalid PLE shard %u shape\n", s);
                scar_qw4_writer_abort(&qw4_w); qw4_cache_close(&cache); free(bpe_buf);
                goto cleanup;
            }
            if (s == 0u) ple_row_dim = (uint32_t)info->shape[1];
            else if ((uint32_t)info->shape[1] != ple_row_dim) {
                fprintf(stderr, "scar-qw4-convert: mismatched PLE shard %u dim\n", s);
                scar_qw4_writer_abort(&qw4_w); qw4_cache_close(&cache); free(bpe_buf);
                goto cleanup;
            }
            if (scar_checked_add_u64(&total_ple_rows, info->shape[0]) != 0 ||
                total_ple_rows > (uint64_t)INT64_MAX) {
                fprintf(stderr, "scar-qw4-convert: PLE total_rows overflow\n");
                scar_qw4_writer_abort(&qw4_w); qw4_cache_close(&cache); free(bpe_buf);
                goto cleanup;
            }
        }

        if (ple_nheads == 0u) {
            ple_nheads = 1u;
            ple_offs[0] = 0LL;
            ple_vocabs[0] = (int64_t)total_ple_rows;
        } else if (ple_nvocabs == 0u) {
            /* Derive per-head vocab sizes from strictly monotonic non-negative head_offsets + total_ple_rows */
            for (uint32_t h = 0u; h < ple_nheads; ++h) {
                int64_t next_off = (h + 1u < ple_nheads) ? ple_offs[h + 1u] : (int64_t)total_ple_rows;
                if (ple_offs[h] < 0 || next_off <= ple_offs[h]) {
                    fprintf(stderr, "scar-qw4-convert: invalid PLE head_offsets ordering/sign\n");
                    scar_qw4_writer_abort(&qw4_w); qw4_cache_close(&cache); free(bpe_buf);
                    goto cleanup;
                }
                ple_vocabs[h] = next_off - ple_offs[h];
            }
        } else if (ple_nvocabs != ple_nheads) {
            fprintf(stderr, "scar-qw4-convert: PLE head_offsets/head_vocab_sizes count mismatch\n");
            scar_qw4_writer_abort(&qw4_w); qw4_cache_close(&cache); free(bpe_buf);
            goto cleanup;
        }

        int eng_ms = (opts->profile == QW4_PROF_HQ || opts->profile == QW4_PROF_INT4) ? 1 : 0;
        if (scar_engram_writer_begin(&eng_w, opts->out_engram, ple_row_dim, eng_ms,
                                     ple_nheads, mcfg.ple_ngram_size, total_ple_rows,
                                     ple_mult, ple_offs, ple_vocabs) != 0) {
            fprintf(stderr, "scar-qw4-convert: failed to begin SCARENG1 writer at '%s'\n", opts->out_engram);
            scar_qw4_writer_abort(&qw4_w); qw4_cache_close(&cache); free(bpe_buf);
            goto cleanup;
        }

        size_t chunk_elems = 0u, chunk_bytes = 0u;
        if (scar_checked_mul_sz((size_t)QW4_PLE_CHUNK_ROWS, (size_t)ple_row_dim, &chunk_elems) != 0 ||
            scar_checked_mul_sz(chunk_elems, sizeof(float), &chunk_bytes) != 0) {
            scar_engram_writer_abort(&eng_w); scar_qw4_writer_abort(&qw4_w); qw4_cache_close(&cache); free(bpe_buf);
            goto cleanup;
        }
        float* chunk_f32 = (float*)malloc(chunk_bytes);
        if (chunk_f32 == NULL) {
            scar_engram_writer_abort(&eng_w); scar_qw4_writer_abort(&qw4_w); qw4_cache_close(&cache); free(bpe_buf);
            goto cleanup;
        }
        for (uint32_t s = 0u; s < ple_shard_count; ++s) {
            const ScarSafetensorsView* v = NULL;
            const ScarSafetensorsTensorInfo* info = NULL;
            if (qw4_cache_resolve(&cache, &widx.entries[ple_shard_idx[s]], &v, &info) != 0) {
                free(chunk_f32); scar_engram_writer_abort(&eng_w); scar_qw4_writer_abort(&qw4_w); qw4_cache_close(&cache); free(bpe_buf);
                goto cleanup;
            }
            uint64_t s_rows = info->shape[0];
            for (uint64_t r0 = 0ULL; r0 < s_rows; r0 += (uint64_t)QW4_PLE_CHUNK_ROWS) {
                uint64_t nr = s_rows - r0;
                if (nr > (uint64_t)QW4_PLE_CHUNK_ROWS) nr = (uint64_t)QW4_PLE_CHUNK_ROWS;
                uint64_t slice_off = 0ULL;
                if (scar_checked_mul_u64(r0, (uint64_t)ple_row_dim, &slice_off) != 0 ||
                    scar_safetensors_read_slice_f32(v, info, slice_off, (size_t)(nr * (uint64_t)ple_row_dim), chunk_f32) != 0 ||
                    scar_engram_writer_append_rows_f32(&eng_w, chunk_f32, nr) != 0) {
                    free(chunk_f32); scar_engram_writer_abort(&eng_w); scar_qw4_writer_abort(&qw4_w); qw4_cache_close(&cache); free(bpe_buf);
                    goto cleanup;
                }
            }
        }
        free(chunk_f32);
        has_staged_eng = 1;
    }
    qw4_cache_close(&cache);

    /* 6. Commit all staged atomic outputs only after every conversion & stream succeeded */
    if (bpe_buf != NULL) {
        int wrc = scar_write_buffer_atomic(opts->out_bpe, bpe_buf, bpe_len);
        free(bpe_buf); bpe_buf = NULL;
        if (wrc != 0) {
            fprintf(stderr, "scar-qw4-convert: failed atomic write of SCARBPE1 '%s'\n", opts->out_bpe);
            if (has_staged_eng) scar_engram_writer_abort(&eng_w);
            scar_qw4_writer_abort(&qw4_w);
            goto cleanup;
        }
    }
    if (has_staged_eng) {
        if (scar_engram_writer_commit(&eng_w) != 0) {
            fprintf(stderr, "scar-qw4-convert: failed to commit SCARENG1 '%s'\n", opts->out_engram);
            scar_engram_writer_abort(&eng_w);
            scar_qw4_writer_abort(&qw4_w);
            goto cleanup;
        }
    }
    if (scar_qw4_writer_commit(&qw4_w) != 0) {
        fprintf(stderr, "scar-qw4-convert: failed to commit SCARQW41 '%s'\n", opts->out_model);
        scar_qw4_writer_abort(&qw4_w);
        goto cleanup;
    }

    printf("[scar-qw4-convert] OK: layers=%u d_model=%u vocab=%u experts=%u dropped=%u ple_shards=%u -> %s\n",
           eff_layers, mcfg.d_model, mcfg.vocab_size, mcfg.num_experts, dropped_cnt, ple_shard_count, opts->out_model);
    rc = 0;

cleanup:
    for (uint32_t l = 0u; l < eff_layers; ++l) {
        free(moe_refs[l].idx_2d_gate_up);
        free(moe_refs[l].idx_2d_down);
    }
    free(moe_refs);
    free(cls_arr);
    free(ple_shard_idx);
    qw4_index_free(&widx);
    return rc;
}

/* ============================================================================
 * 6. Built-In End-to-End Synthetic Multi-Shard Self-Test (Atomic Persistence)
 * ============================================================================ */

typedef struct {
    const char* name;
    const char* dtype_str;
    uint32_t    ndim;
    uint64_t    shape[3];
    const void* data;
    size_t      byte_len;
} SynthTensorSpec;

static int qw4_write_synth_safetensors(const char* path, const SynthTensorSpec* specs, size_t n) {
    const size_t kCap = 65536u;
    char* hdr = (char*)malloc(kCap);
    if (hdr == NULL) return -1;
    size_t hpos = 0u;
    int wn = snprintf(hdr, kCap, "{");
    if (wn <= 0 || (size_t)wn >= kCap) { free(hdr); return -1; }
    hpos += (size_t)wn;
    uint64_t off = 0ULL;
    for (size_t i = 0u; i < n; ++i) {
        uint64_t end = off + (uint64_t)specs[i].byte_len;
        wn = snprintf(hdr + hpos, kCap - hpos, "%s\"%s\":{\"dtype\":\"%s\",\"shape\":[",
                      (i == 0u) ? "" : ",", specs[i].name, specs[i].dtype_str);
        if (wn <= 0 || (size_t)wn >= kCap - hpos) { free(hdr); return -1; }
        hpos += (size_t)wn;
        for (uint32_t d = 0u; d < specs[i].ndim; ++d) {
            wn = snprintf(hdr + hpos, kCap - hpos, "%s%llu",
                          (d == 0u) ? "" : ",", (unsigned long long)specs[i].shape[d]);
            if (wn <= 0 || (size_t)wn >= kCap - hpos) { free(hdr); return -1; }
            hpos += (size_t)wn;
        }
        wn = snprintf(hdr + hpos, kCap - hpos, "],\"data_offsets\":[%llu,%llu]}",
                      (unsigned long long)off, (unsigned long long)end);
        if (wn <= 0 || (size_t)wn >= kCap - hpos) { free(hdr); return -1; }
        hpos += (size_t)wn;
        off = end;
    }
    wn = snprintf(hdr + hpos, kCap - hpos, "}");
    if (wn <= 0 || (size_t)wn >= kCap - hpos) { free(hdr); return -1; }
    hpos += (size_t)wn;
    size_t total = 8u + hpos + (size_t)off;
    uint8_t* img = (uint8_t*)malloc(total);
    if (img == NULL) { free(hdr); return -1; }
    scar_st_le64(img, (uint64_t)hpos);
    memcpy(img + 8u, hdr, hpos);
    size_t p = 8u + hpos;
    for (size_t i = 0u; i < n; ++i) {
        memcpy(img + p, specs[i].data, specs[i].byte_len);
        p += specs[i].byte_len;
    }
    int rc = scar_write_buffer_atomic(path, img, total);
    free(img);
    free(hdr);
    return rc;
}

static void qw4_fill_harmonic_bf16(uint16_t* dst, size_t n, uint64_t seed) {
    for (size_t i = 0u; i < n; ++i) {
        double x = (double)(i + 1u);
        double s = (double)seed;
        float v = (float)(0.25 * cos(0.73 * x + 0.37 * s) +
                          0.17 * sin(1.61803398875 * x - 0.53 * s));
        uint32_t bits = scar_f32_to_bits(v);
        dst[i] = (uint16_t)(bits >> 16);
    }
}

static int qw4_run_self_test(void) {
    const char* tmp_base = scar_resolve_tmpdir();
    char tmp_dir[512];
    int n_dir = snprintf(tmp_dir, sizeof(tmp_dir), "%s/scar_qw4_selftest_%ld", tmp_base, (long)getpid());
    if (n_dir <= 0 || (size_t)n_dir >= sizeof(tmp_dir)) return -1;
    if (mkdir(tmp_dir, 0700) != 0 && errno != EEXIST) {
        fprintf(stderr, "scar-qw4-convert --self-test: mkdir '%s' failed\n", tmp_dir);
        return -1;
    }

    char p_cfg[640], p_compat[640], p_tok[640], p_idx[640], p_s1[640], p_s2[640];
    char p_out_m[640], p_out_e[640], p_out_b[640];
    if (qw4_join_path(tmp_dir, "config.json", p_cfg, sizeof(p_cfg)) != 0 ||
        qw4_join_path(tmp_dir, "tokenizer-compat", p_compat, sizeof(p_compat)) != 0 ||
        qw4_join_path(p_compat, "tokenizer.json", p_tok, sizeof(p_tok)) != 0 ||
        qw4_join_path(tmp_dir, "model.safetensors.index.json", p_idx, sizeof(p_idx)) != 0 ||
        qw4_join_path(tmp_dir, "model-00001-of-00002.safetensors", p_s1, sizeof(p_s1)) != 0 ||
        qw4_join_path(tmp_dir, "model-00002-of-00002.safetensors", p_s2, sizeof(p_s2)) != 0) {
        rmdir(tmp_dir);
        return -1;
    }
    if (mkdir(p_compat, 0700) != 0 && errno != EEXIST) {
        rmdir(tmp_dir);
        return -1;
    }
    int nm = snprintf(p_out_m, sizeof(p_out_m), "%s/scar_qw4_selftest_%ld.qw4.scar", tmp_base, (long)getpid());
    int ne = snprintf(p_out_e, sizeof(p_out_e), "%s/scar_qw4_selftest_%ld.eng.scar", tmp_base, (long)getpid());
    int nb = snprintf(p_out_b, sizeof(p_out_b), "%s/scar_qw4_selftest_%ld.bpe.scar", tmp_base, (long)getpid());
    if (nm <= 0 || (size_t)nm >= sizeof(p_out_m) ||
        ne <= 0 || (size_t)ne >= sizeof(p_out_e) ||
        nb <= 0 || (size_t)nb >= sizeof(p_out_b)) {
        rmdir(tmp_dir);
        return -1;
    }

    /* VLM-style nested text_config + bos_token_id:null + eos_token_id:[5, 4] */
    const char* cfg_json =
        "{\"text_config\":{\"hidden_size\":128,\"num_hidden_layers\":2,\"vocab_size\":8,"
        "\"num_experts\":4,\"num_experts_per_tok\":2,\"bos_token_id\":null,"
        "\"eos_token_id\":[5,4],\"ple_ngram_size\":2,\"tie_word_embeddings\":false}}";
    /* tokenizer.json with U+0100->0x00, ["a","b"] merge, raw UTF-8 added_token, tail hole [6..7] */
    const char* tok_json =
        "{\"added_tokens\":[{\"id\":5,\"content\":\"<|im_end|>\",\"special\":true}],"
        "\"model\":{\"type\":\"BPE\",\"vocab\":{\"\\u0100\":0,\"a\":1,\"b\":2,\"ab\":3,\"\\u0120\":4},"
        "\"merges\":[[\"a\",\"b\"]]}}";
    /* 2-shard weight_map exercising official Qwen/Qwen4-35B-A3B tensor names:
     *   - root hyper_connection_mixer.{hc_norm,input_mix_weight_down,input_mix_weight_up}.weight (no norm.weight!)
     *   - layer attn_hyper_connection.* + MoE split across shards + QSA indexer drop
     *   - Layer-1 ple.ple_embedding.{ngram_embedding.shard_*, layer_multipliers, ngram_heads_offsets} */
    const char* idx_json =
        "{\"weight_map\":{"
        "\"model.language_model.embed_tokens.weight\":\"model-00001-of-00002.safetensors\","
        "\"model.language_model.hyper_connection_mixer.hc_norm.weight\":\"model-00001-of-00002.safetensors\","
        "\"model.language_model.hyper_connection_mixer.input_mix_weight_down.weight\":\"model-00001-of-00002.safetensors\","
        "\"model.language_model.hyper_connection_mixer.input_mix_weight_up.weight\":\"model-00002-of-00002.safetensors\","
        "\"lm_head.weight\":\"model-00002-of-00002.safetensors\","
        "\"model.language_model.layers.0.attn_hyper_connection.hc_norm.weight\":\"model-00001-of-00002.safetensors\","
        "\"model.language_model.layers.0.attn_hyper_connection.input_mix_weight_down.weight\":\"model-00001-of-00002.safetensors\","
        "\"model.language_model.layers.0.attn_hyper_connection.input_mix_weight_up.weight\":\"model-00002-of-00002.safetensors\","
        "\"model.language_model.layers.0.attn_hyper_connection.block_inject_weight.weight\":\"model-00002-of-00002.safetensors\","
        "\"model.language_model.layers.0.linear_attn.in_proj_qkv.weight\":\"model-00001-of-00002.safetensors\","
        "\"model.language_model.layers.0.linear_attn.in_proj_a.weight\":\"model-00001-of-00002.safetensors\","
        "\"model.language_model.layers.0.linear_attn.in_proj_b.weight\":\"model-00001-of-00002.safetensors\","
        "\"model.language_model.layers.0.linear_attn.A_log\":\"model-00001-of-00002.safetensors\","
        "\"model.language_model.layers.0.mlp.gate.weight\":\"model-00001-of-00002.safetensors\","
        "\"model.language_model.layers.0.mlp.experts.gate_up_proj\":\"model-00001-of-00002.safetensors\","
        "\"model.language_model.layers.0.mlp.experts.down_proj\":\"model-00002-of-00002.safetensors\","
        "\"model.language_model.layers.0.mlp.shared_expert.gate_proj.weight\":\"model-00002-of-00002.safetensors\","
        "\"model.language_model.layers.0.mlp.shared_expert.up_proj.weight\":\"model-00002-of-00002.safetensors\","
        "\"model.language_model.layers.0.mlp.shared_expert.down_proj.weight\":\"model-00002-of-00002.safetensors\","
        "\"model.language_model.layers.1.self_attn.q_proj.weight\":\"model-00002-of-00002.safetensors\","
        "\"model.language_model.layers.1.self_attn.k_proj.weight\":\"model-00002-of-00002.safetensors\","
        "\"model.language_model.layers.1.self_attn.v_proj.weight\":\"model-00002-of-00002.safetensors\","
        "\"model.language_model.layers.1.self_attn.indexer.wk.weight\":\"model-00002-of-00002.safetensors\","
        "\"model.language_model.layers.1.ple.ple_embedding.layer_multipliers\":\"model-00002-of-00002.safetensors\","
        "\"model.language_model.layers.1.ple.ple_embedding.ngram_heads_offsets\":\"model-00002-of-00002.safetensors\","
        "\"model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight\":\"model-00001-of-00002.safetensors\","
        "\"model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_1.weight\":\"model-00002-of-00002.safetensors\""
        "}}";

    int rc = -1;
    uint16_t* t_emb    = (uint16_t*)malloc(8u * 128u * sizeof(uint16_t));
    uint16_t* t_hcn    = (uint16_t*)malloc(512u * sizeof(uint16_t));
    uint16_t* t_hcd    = (uint16_t*)malloc(32u * 512u * sizeof(uint16_t));
    uint16_t* t_hcu    = (uint16_t*)malloc(512u * 32u * sizeof(uint16_t));
    uint16_t* t_hci    = (uint16_t*)malloc(4u * 512u * sizeof(uint16_t));
    uint16_t* t_qkv    = (uint16_t*)malloc(128u * 128u * sizeof(uint16_t));
    float*    t_alog   = (float*)malloc(16u * sizeof(float));
    uint16_t* t_gate   = (uint16_t*)malloc(4u * 128u * sizeof(uint16_t));
    uint16_t* t_moe_gu = (uint16_t*)malloc(4u * 128u * 128u * sizeof(uint16_t));
    uint16_t* t_moe_dn = (uint16_t*)malloc(4u * 128u * 64u * sizeof(uint16_t));
    uint16_t* t_sh_g   = (uint16_t*)malloc(64u * 128u * sizeof(uint16_t));
    uint16_t* t_sh_u   = (uint16_t*)malloc(64u * 128u * sizeof(uint16_t));
    uint16_t* t_sh_d   = (uint16_t*)malloc(128u * 64u * sizeof(uint16_t));
    uint16_t* t_qproj  = (uint16_t*)malloc(128u * 128u * sizeof(uint16_t));
    uint16_t* t_idxwk  = (uint16_t*)malloc(16u * 128u * sizeof(uint16_t));
    uint16_t* t_ple0   = (uint16_t*)malloc(64u * 128u * sizeof(uint16_t));
    uint16_t* t_ple1   = (uint16_t*)malloc(64u * 128u * sizeof(uint16_t));
    int64_t   t_mult[3] = { 1000000007LL, 2000000011LL, 1LL };
    int64_t   t_offs[2] = { 0LL, 64LL };
    if (!t_emb || !t_hcn || !t_hcd || !t_hcu || !t_hci || !t_qkv || !t_alog || !t_gate || !t_moe_gu || !t_moe_dn ||
        !t_sh_g || !t_sh_u || !t_sh_d || !t_qproj || !t_idxwk || !t_ple0 || !t_ple1) {
        goto cleanup;
    }

    qw4_fill_harmonic_bf16(t_emb,    8u * 128u, 1u);
    qw4_fill_harmonic_bf16(t_hcn,    512u, 13u);
    qw4_fill_harmonic_bf16(t_hcd,    32u * 512u, 14u);
    qw4_fill_harmonic_bf16(t_hcu,    512u * 32u, 15u);
    qw4_fill_harmonic_bf16(t_hci,    4u * 512u, 16u);
    qw4_fill_harmonic_bf16(t_qkv,    128u * 128u, 2u);
    qw4_fill_harmonic_bf16(t_gate,   4u * 128u, 3u);
    qw4_fill_harmonic_bf16(t_moe_gu, 4u * 128u * 128u, 4u);
    qw4_fill_harmonic_bf16(t_moe_dn, 4u * 128u * 64u, 5u);
    qw4_fill_harmonic_bf16(t_sh_g,   64u * 128u, 6u);
    qw4_fill_harmonic_bf16(t_sh_u,   64u * 128u, 7u);
    qw4_fill_harmonic_bf16(t_sh_d,   128u * 64u, 8u);
    qw4_fill_harmonic_bf16(t_qproj,  128u * 128u, 9u);
    qw4_fill_harmonic_bf16(t_idxwk,  16u * 128u, 10u);
    qw4_fill_harmonic_bf16(t_ple0,   64u * 128u, 11u);
    qw4_fill_harmonic_bf16(t_ple1,   64u * 128u, 12u);
    for (size_t i = 0u; i < 16u; ++i)  t_alog[i] = -2.5f - 0.1f * (float)i;

    SynthTensorSpec s1_specs[] = {
        { "model.language_model.embed_tokens.weight", "BF16", 2u, {8u, 128u, 0u}, t_emb, 8u * 128u * 2u },
        { "model.language_model.hyper_connection_mixer.hc_norm.weight", "BF16", 1u, {512u, 0u, 0u}, t_hcn, 512u * 2u },
        { "model.language_model.hyper_connection_mixer.input_mix_weight_down.weight", "BF16", 2u, {32u, 512u, 0u}, t_hcd, 32u * 512u * 2u },
        { "model.language_model.layers.0.attn_hyper_connection.hc_norm.weight", "BF16", 1u, {512u, 0u, 0u}, t_hcn, 512u * 2u },
        { "model.language_model.layers.0.attn_hyper_connection.input_mix_weight_down.weight", "BF16", 2u, {32u, 512u, 0u}, t_hcd, 32u * 512u * 2u },
        { "model.language_model.layers.0.linear_attn.in_proj_qkv.weight", "BF16", 2u, {128u, 128u, 0u}, t_qkv, 128u * 128u * 2u },
        { "model.language_model.layers.0.linear_attn.in_proj_a.weight", "BF16", 2u, {16u, 128u, 0u}, t_idxwk, 16u * 128u * 2u },
        { "model.language_model.layers.0.linear_attn.in_proj_b.weight", "BF16", 2u, {16u, 128u, 0u}, t_idxwk, 16u * 128u * 2u },
        { "model.language_model.layers.0.linear_attn.A_log", "F32", 1u, {16u, 0u, 0u}, t_alog, 16u * 4u },
        { "model.language_model.layers.0.mlp.gate.weight", "BF16", 2u, {4u, 128u, 0u}, t_gate, 4u * 128u * 2u },
        { "model.language_model.layers.0.mlp.experts.gate_up_proj", "BF16", 3u, {4u, 128u, 128u}, t_moe_gu, 4u * 128u * 128u * 2u },
        { "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight", "BF16", 2u, {64u, 128u, 0u}, t_ple0, 64u * 128u * 2u }
    };
    SynthTensorSpec s2_specs[] = {
        { "lm_head.weight", "BF16", 2u, {8u, 128u, 0u}, t_emb, 8u * 128u * 2u },
        { "model.language_model.hyper_connection_mixer.input_mix_weight_up.weight", "BF16", 2u, {512u, 32u, 0u}, t_hcu, 512u * 32u * 2u },
        { "model.language_model.layers.0.attn_hyper_connection.input_mix_weight_up.weight", "BF16", 2u, {512u, 32u, 0u}, t_hcu, 512u * 32u * 2u },
        { "model.language_model.layers.0.attn_hyper_connection.block_inject_weight.weight", "BF16", 2u, {4u, 512u, 0u}, t_hci, 4u * 512u * 2u },
        { "model.language_model.layers.0.mlp.experts.down_proj", "BF16", 3u, {4u, 128u, 64u}, t_moe_dn, 4u * 128u * 64u * 2u },
        { "model.language_model.layers.0.mlp.shared_expert.gate_proj.weight", "BF16", 2u, {64u, 128u, 0u}, t_sh_g, 64u * 128u * 2u },
        { "model.language_model.layers.0.mlp.shared_expert.up_proj.weight", "BF16", 2u, {64u, 128u, 0u}, t_sh_u, 64u * 128u * 2u },
        { "model.language_model.layers.0.mlp.shared_expert.down_proj.weight", "BF16", 2u, {128u, 64u, 0u}, t_sh_d, 128u * 64u * 2u },
        { "model.language_model.layers.1.self_attn.q_proj.weight", "BF16", 2u, {128u, 128u, 0u}, t_qproj, 128u * 128u * 2u },
        { "model.language_model.layers.1.self_attn.k_proj.weight", "BF16", 2u, {64u, 128u, 0u}, t_sh_g, 64u * 128u * 2u },
        { "model.language_model.layers.1.self_attn.v_proj.weight", "BF16", 2u, {64u, 128u, 0u}, t_sh_u, 64u * 128u * 2u },
        { "model.language_model.layers.1.self_attn.indexer.wk.weight", "BF16", 2u, {16u, 128u, 0u}, t_idxwk, 16u * 128u * 2u },
        { "model.language_model.layers.1.ple.ple_embedding.layer_multipliers", "I64", 1u, {3u, 0u, 0u}, t_mult, 3u * 8u },
        { "model.language_model.layers.1.ple.ple_embedding.ngram_heads_offsets", "I64", 1u, {2u, 0u, 0u}, t_offs, 2u * 8u },
        { "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_1.weight", "BF16", 2u, {64u, 128u, 0u}, t_ple1, 64u * 128u * 2u }
    };

    if (scar_write_buffer_atomic(p_cfg, cfg_json, strlen(cfg_json)) != 0 ||
        scar_write_buffer_atomic(p_tok, tok_json, strlen(tok_json)) != 0 ||
        scar_write_buffer_atomic(p_idx, idx_json, strlen(idx_json)) != 0 ||
        qw4_write_synth_safetensors(p_s1, s1_specs, sizeof(s1_specs) / sizeof(s1_specs[0])) != 0 ||
        qw4_write_synth_safetensors(p_s2, s2_specs, sizeof(s2_specs) / sizeof(s2_specs[0])) != 0) {
        fprintf(stderr, "scar-qw4-convert --self-test: failed writing synthetic fixtures\n");
        goto cleanup;
    }

    Qw4ConvertOpts opts = { tmp_dir, p_out_m, p_out_e, p_out_b, QW4_PROF_BALANCED, 0u };
    if (qw4_convert_model(&opts) != 0) {
        fprintf(stderr, "scar-qw4-convert --self-test: conversion failed\n");
        goto cleanup;
    }

    /* Re-open & strictly verify all 3 sealed containers with verify_crc = 1 */
    ScarMmapView mm_m = { NULL, 0u, -1, 0 };
    ScarMmapView mm_e = { NULL, 0u, -1, 0 };
    ScarMmapView mm_b = { NULL, 0u, -1, 0 };
    if (scar_mmap_open(p_out_m, 0, &mm_m) != 0 ||
        scar_mmap_open(p_out_e, 0, &mm_e) != 0 ||
        scar_mmap_open(p_out_b, 0, &mm_b) != 0) {
        fprintf(stderr, "scar-qw4-convert --self-test: mmap reopen failed\n");
        scar_mmap_close(&mm_m); scar_mmap_close(&mm_e); scar_mmap_close(&mm_b);
        goto cleanup;
    }

    ScarQw4View qv;
    ScarEngramView ev;
    ScarBpeView bv;
    int ok = 1;
    if (scar_qw4_view_bind((const uint8_t*)mm_m.base_ptr, mm_m.byte_len, 1, &qv) != 0 ||
        (qv.hdr.flags & (SCAR_QW4_FLAG_HAS_SCACHE_10 | SCAR_QW4_FLAG_HAS_ENGRAM_EXT)) !=
            (SCAR_QW4_FLAG_HAS_SCACHE_10 | SCAR_QW4_FLAG_HAS_ENGRAM_EXT)) {
        fprintf(stderr, "scar-qw4-convert --self-test: SCARQW41 bind/flags failed\n");
        ok = 0;
    }
    /* Verify root FINAL_HC + Layer 0 HC_ATTN + MoESlab + Layer 1 QSA q_proj cosine + BALANCED SC2D_BLOB on dn_a/qsa_k + PLE I64 */
    if (ok) {
        ScarQw4TensorDescV1 d_fhn, d_fhd, d_fhu, d_hca, d_moe, d_qp, d_pm, d_dna_b, d_qk_b;
        if (scar_qw4_view_find_tensor(&qv, scar_qw4_make_tensor_id(0xFFFFFFFFu, SCAR_QW4_SUB_FINAL_HC_NORM), &d_fhn) != 0 ||
            scar_qw4_view_find_tensor(&qv, scar_qw4_make_tensor_id(0xFFFFFFFFu, SCAR_QW4_SUB_FINAL_HC_DOWN), &d_fhd) != 0 ||
            scar_qw4_view_find_tensor(&qv, scar_qw4_make_tensor_id(0xFFFFFFFFu, SCAR_QW4_SUB_FINAL_HC_UP), &d_fhu) != 0 ||
            scar_qw4_view_find_tensor(&qv, scar_qw4_make_tensor_id(0u, SCAR_QW4_SUB_HC_ATTN_INJECT), &d_hca) != 0 ||
            scar_qw4_view_find_tensor(&qv, scar_qw4_make_tensor_id(0u, SCAR_QW4_SUB_MOE_SLAB), &d_moe) != 0 ||
            scar_qw4_view_find_tensor(&qv, scar_qw4_make_tensor_id(0u, SCAR_QW4_SUB_DN_IN_A), &d_dna_b) != 0 ||
            scar_qw4_view_find_tensor(&qv, scar_qw4_make_tensor_id(1u, SCAR_QW4_SUB_QSA_Q_PROJ), &d_qp) != 0 ||
            scar_qw4_view_find_tensor(&qv, scar_qw4_make_tensor_id(1u, SCAR_QW4_SUB_QSA_K_PROJ), &d_qk_b) != 0 ||
            scar_qw4_view_find_tensor(&qv, scar_qw4_make_tensor_id(1u, SCAR_QW4_SUB_PLE_MULTIPLIERS), &d_pm) != 0 ||
            d_dna_b.kind != SCAR_QW4_TKIND_SC2D_BLOB || d_qk_b.kind != SCAR_QW4_TKIND_SC2D_BLOB) {
            fprintf(stderr, "scar-qw4-convert --self-test: missing expected descriptors\n");
            ok = 0;
        } else {
            ScarMoeSlabHeaderV1 shdr;
            if (scar_qw4_validate_moe_slab(qv.base_ptr + d_moe.byte_offset, (size_t)d_moe.byte_len, &shdr) != 0 ||
                shdr.num_entries != 11u || shdr.has_shared != 1u) {
                fprintf(stderr, "scar-qw4-convert --self-test: LayerMoESlab validation failed\n");
                ok = 0;
            }
            int64_t m0 = scar_ld_le_i64(qv.base_ptr + d_pm.byte_offset);
            int64_t m1 = scar_ld_le_i64(qv.base_ptr + d_pm.byte_offset + 8u);
            if (m0 != 1000000007LL || m1 != 2000000011LL) {
                fprintf(stderr, "scar-qw4-convert --self-test: I64 multiplier mismatch\n");
                ok = 0;
            }
            ScarBlockViewV6 bview;
            if (scar_block_view_v6_bind(qv.base_ptr + d_qp.byte_offset, (size_t)d_qp.byte_len, 1, &bview) != 0) {
                fprintf(stderr, "scar-qw4-convert --self-test: q_proj SC2DSCAR v2 bind failed\n");
                ok = 0;
            } else {
                float orig[128], dec[128];
                for (uint32_t c = 0u; c < 128u; ++c) {
                    orig[c] = scar_bits_to_f32((uint32_t)t_qproj[c] << 16);
                }
                if (scar_v6_read_2d_block_o1(&bview, 0u, 0u, dec) != 0 ||
                    scar_v6_read_2d_block_o1(&bview, 0u, 1u, dec + 64u) != 0) {
                    ok = 0;
                } else {
                    double cosv = scar_cosine_similarity_f32_f64(orig, dec, 128u);
                    if (!(cosv > 0.98)) {
                        fprintf(stderr, "scar-qw4-convert --self-test: low q_proj cosine=%.6f\n", cosv);
                        ok = 0;
                    }
                }
            }
        }
    }
    if (ok && (scar_engram_view_bind((const uint8_t*)mm_e.base_ptr, mm_e.byte_len, 1, &ev) != 0 ||
               ev.hdr.num_entries != 128ULL || ev.multipliers[0] != 1000000007LL)) {
        fprintf(stderr, "scar-qw4-convert --self-test: SCARENG1 bind failed\n");
        ok = 0;
    }
    if (ok) {
        float orig_r0[128], dec_r0[128], orig_r1[128], dec_r1[128];
        for (uint32_t c = 0u; c < 128u; ++c) {
            orig_r0[c] = scar_bits_to_f32((uint32_t)t_ple0[c] << 16);
            orig_r1[c] = scar_bits_to_f32((uint32_t)t_ple1[c] << 16);
        }
        if (scar_engram_decode_row_o1_f32(&ev, 0ULL, dec_r0) != 0 ||
            scar_engram_decode_row_o1_f32(&ev, 64ULL, dec_r1) != 0) {
            ok = 0;
        } else {
            double c0 = scar_cosine_similarity_f32_f64(orig_r0, dec_r0, 128u);
            double c1 = scar_cosine_similarity_f32_f64(orig_r1, dec_r1, 128u);
            /* 1.000 bpw E8 Shannon-Lloyd-Max bound is sqrt(1 - 2^-2) = 0.8660; expect > 0.82 */
            if (!(c0 > 0.82) || !(c1 > 0.82)) {
                fprintf(stderr, "scar-qw4-convert --self-test: low SCARENG1 cosine=(%.6f, %.6f)\n", c0, c1);
                ok = 0;
            }
        }
    }
    if (ok) {
        if (scar_bpe_view_bind((const uint8_t*)mm_b.base_ptr, mm_b.byte_len, 1, &bv) != 0 ||
            bv.hdr.vocab_size != 8u || bv.hdr.num_merges != 1u ||
            bv.hdr.bos_id != SCAR_QW4_VACUUM_TOKEN_SENTINEL || bv.hdr.eos_id != 5u) {
            fprintf(stderr, "scar-qw4-convert --self-test: SCARBPE1 bind failed\n");
            ok = 0;
        } else {
            const uint8_t* ptr0 = NULL; uint32_t len0 = 0u;
            const uint8_t* ptr5 = NULL; uint32_t len5 = 0u;
            if (scar_bpe_token_bytes(&bv, 0u, &ptr0, &len0) != 0 || len0 != 1u || ptr0[0] != 0x00u ||
                scar_bpe_token_bytes(&bv, 5u, &ptr5, &len5) != 0 || len5 != 10u ||
                memcmp(ptr5, "<|im_end|>", 10u) != 0) {
                fprintf(stderr, "scar-qw4-convert --self-test: SCARBPE1 token mismatch\n");
                ok = 0;
            }
        }
    }

    scar_mmap_close(&mm_m);
    scar_mmap_close(&mm_e);
    scar_mmap_close(&mm_b);
    if (ok) {
        /* Verify QW4_PROF_INT4 (Tier-2) & QW4_PROF_HQ profile roles */
        ScarSci2DExtConfig c_exp  = qw4_make_sc2d_cfg(QW4_PROF_INT4, QW4_SC2D_ROLE_EXPERT, 128u, 128u);
        ScarSci2DExtConfig c_den  = qw4_make_sc2d_cfg(QW4_PROF_INT4, QW4_SC2D_ROLE_DENSE,  128u, 128u);
        ScarSci2DExtConfig c_head = qw4_make_sc2d_cfg(QW4_PROF_INT4, QW4_SC2D_ROLE_HEAD,   128u, 128u);
        ScarSci2DExtConfig c_hq_h = qw4_make_sc2d_cfg(QW4_PROF_HQ,   QW4_SC2D_ROLE_HEAD,   128u, 128u);
        if (c_exp.codec_mode  != SCAR_SCI2D_CODEC_INT4_BLK64 || c_exp.use_fp16_scales != 1u ||
            c_den.codec_mode  != SCAR_SCI2D_CODEC_INT4_BLK64 || c_den.num_col_spikes != 4u ||
            c_head.codec_mode != SCAR_SCI2D_CODEC_INT4_BLK64 || c_head.use_int4_scar != 1u || c_head.scar_rank != 16u ||
            c_hq_h.scar_rank  != 8u ||
            qw4_should_promote_raw_f16(QW4_PROF_INT4,     SCAR_QW4_SUB_DN_IN_A) != 1 ||
            qw4_should_promote_raw_f16(QW4_PROF_HQ,       SCAR_QW4_SUB_DN_IN_A) != 0 ||
            qw4_should_promote_raw_f16(QW4_PROF_COMPACT,  SCAR_QW4_SUB_DN_IN_A) != 0 ||
            qw4_should_promote_raw_f16(QW4_PROF_BALANCED, SCAR_QW4_SUB_DN_IN_A) != 0) {
            fprintf(stderr, "scar-qw4-convert --self-test: QW4_PROF_INT4 config mismatch\n");
            ok = 0;
        }
    }
    if (ok) {
        unlink(p_out_m);
        unlink(p_out_e);
        Qw4ConvertOpts i4_opts = { tmp_dir, p_out_m, p_out_e, NULL, QW4_PROF_INT4, 0u };
        if (qw4_convert_model(&i4_opts) != 0) {
            fprintf(stderr, "scar-qw4-convert --self-test: QW4_PROF_INT4 conversion failed\n");
            ok = 0;
        } else if (scar_mmap_open(p_out_m, 0, &mm_m) != 0 || scar_mmap_open(p_out_e, 0, &mm_e) != 0) {
            fprintf(stderr, "scar-qw4-convert --self-test: QW4_PROF_INT4 mmap reopen failed\n");
            scar_mmap_close(&mm_m);
            scar_mmap_close(&mm_e);
            ok = 0;
        } else {
            ScarQw4View qv4;
            ScarEngramView ev4;
            ScarQw4TensorDescV1 d_moe4, d_dna4, d_dnb4, d_qk4, d_qv4, d_qkv4, d_qq4, d_emb4, d_lm4;
            ScarMoeSlabHeaderV1 sh4;
            ScarMoeExpertEntry ent4;
            ScarBlockViewV6 bv4;
            ScarGpuBlockGemvParams gp4;
            if (scar_qw4_view_bind((const uint8_t*)mm_m.base_ptr, mm_m.byte_len, 1, &qv4) != 0 ||
                scar_engram_view_bind((const uint8_t*)mm_e.base_ptr, mm_e.byte_len, 1, &ev4) != 0 ||
                (ev4.hdr.flags & SCAR_ENGRAM_FLAG_MULTISHELL) == 0u ||
                scar_qw4_view_find_tensor(&qv4, scar_qw4_make_tensor_id(0u, SCAR_QW4_SUB_MOE_SLAB), &d_moe4) != 0 ||
                scar_qw4_view_find_tensor(&qv4, scar_qw4_make_tensor_id(0u, SCAR_QW4_SUB_DN_IN_A), &d_dna4) != 0 ||
                scar_qw4_view_find_tensor(&qv4, scar_qw4_make_tensor_id(0u, SCAR_QW4_SUB_DN_IN_B), &d_dnb4) != 0 ||
                scar_qw4_view_find_tensor(&qv4, scar_qw4_make_tensor_id(1u, SCAR_QW4_SUB_QSA_K_PROJ), &d_qk4) != 0 ||
                scar_qw4_view_find_tensor(&qv4, scar_qw4_make_tensor_id(1u, SCAR_QW4_SUB_QSA_V_PROJ), &d_qv4) != 0 ||
                scar_qw4_view_find_tensor(&qv4, scar_qw4_make_tensor_id(0u, SCAR_QW4_SUB_DN_IN_QKV), &d_qkv4) != 0 ||
                scar_qw4_view_find_tensor(&qv4, scar_qw4_make_tensor_id(1u, SCAR_QW4_SUB_QSA_Q_PROJ), &d_qq4) != 0 ||
                scar_qw4_view_find_tensor(&qv4, scar_qw4_make_tensor_id(0xFFFFFFFFu, SCAR_QW4_SUB_EMBED_TOKENS), &d_emb4) != 0 ||
                scar_qw4_view_find_tensor(&qv4, scar_qw4_make_tensor_id(0xFFFFFFFFu, SCAR_QW4_SUB_LM_HEAD), &d_lm4) != 0 ||
                d_dna4.kind != SCAR_QW4_TKIND_RAW_FP16 || d_dnb4.kind != SCAR_QW4_TKIND_RAW_FP16 ||
                d_qk4.kind  != SCAR_QW4_TKIND_RAW_FP16 || d_qv4.kind  != SCAR_QW4_TKIND_RAW_FP16 ||
                d_qkv4.kind != SCAR_QW4_TKIND_SC2D_BLOB || d_qq4.kind != SCAR_QW4_TKIND_SC2D_BLOB ||
                d_emb4.kind != SCAR_QW4_TKIND_SC2D_BLOB || d_lm4.kind != SCAR_QW4_TKIND_SC2D_BLOB ||
                scar_qw4_validate_moe_slab(qv4.base_ptr + d_moe4.byte_offset, (size_t)d_moe4.byte_len, &sh4) != 0 ||
                sh4.num_entries == 0u) {
                fprintf(stderr, "scar-qw4-convert --self-test: QW4_PROF_INT4 container verification failed\n");
                ok = 0;
            } else {
                const uint8_t* slab_ptr = qv4.base_ptr + d_moe4.byte_offset;
                memcpy(&ent4, slab_ptr + sh4.entries_offset, sizeof(ent4));
                if (ent4.proj_kind != 0u ||
                    scar_block_view_v6_bind(slab_ptr + ent4.rel_offset, ent4.byte_len, 1, &bv4) != 0 ||
                    scar_sci2d_build_block_gemv_params(&bv4, &gp4) != 0 ||
                    gp4.codec_mode != SCAR_SCI2D_CODEC_INT4_BLK64) {
                    fprintf(stderr, "scar-qw4-convert --self-test: QW4_PROF_INT4 expert codec mismatch\n");
                    ok = 0;
                }
            }
            scar_mmap_close(&mm_m);
            scar_mmap_close(&mm_e);
        }
    }
    if (ok) {
        printf("[scar-qw4-convert] --self-test PASS (SCARQW41 + LayerMoESlab + SCARENG1 + SCARBPE1 + int4 verified)\n");
        rc = 0;
    }

cleanup:
    free(t_emb); free(t_hcn); free(t_hcd); free(t_hcu); free(t_hci);
    free(t_qkv); free(t_alog); free(t_gate);
    free(t_moe_gu); free(t_moe_dn); free(t_sh_g); free(t_sh_u); free(t_sh_d);
    free(t_qproj); free(t_idxwk); free(t_ple0); free(t_ple1);
    unlink(p_cfg); unlink(p_tok); unlink(p_idx); unlink(p_s1); unlink(p_s2);
    unlink(p_out_m); unlink(p_out_e); unlink(p_out_b);
    rmdir(p_compat);
    rmdir(tmp_dir);
    return rc;
}

/* ============================================================================
 * 7. Main Entry Point (Fail-Closed CLI)
 * ============================================================================ */

static void qw4_print_usage(void) {
    printf(
        "Usage: scar-qw4-convert --model-dir <dir> --out-model <file.qw4.scar> [options]\n"
        "       scar-qw4-convert --self-test\n"
        "\n"
        "Options:\n"
        "  --model-dir <dir>         HuggingFace checkpoint dir (config.json + safetensors)\n"
        "  --out-model <path>        Output SCARQW41 container (.qw4.scar)\n"
        "  --out-engram <path>       Optional output SCARENG1 PLE table (.eng.scar)\n"
        "  --out-bpe <path>          Optional output SCARBPE1 binary tokenizer (.bpe.scar)\n"
        "  --profile <name>          balanced (default) | compact | hq | int4\n"
        "  --threads <1..16>         Worker thread cap\n"
        "  --max-layers <1..256>     Optional layer cap for fast smoke conversions\n"
        "  --self-test               Run built-in multi-shard synthetic round-trip test\n"
        "  -h, --help                Show this help\n"
    );
}

int main(int argc, char** argv) {
    if (argc <= 1) {
        qw4_print_usage();
        return 1;
    }

    Qw4ConvertOpts opts;
    memset(&opts, 0, sizeof(opts));
    opts.profile = QW4_PROF_BALANCED;
    int do_self_test = 0;

    for (int i = 1; i < argc; ++i) {
        if (scar_cli_is_help_arg(argv[i])) {
            qw4_print_usage();
            return 0;
        } else if (strcmp(argv[i], "--self-test") == 0) {
            do_self_test = 1;
        } else if (strcmp(argv[i], "--model-dir") == 0) {
            if (scar_cli_parse_path_arg("scar-qw4-convert:", "--model-dir", argc, argv, &i, &opts.model_dir) != 0) return 1;
        } else if (strcmp(argv[i], "--out-model") == 0) {
            if (scar_cli_parse_path_arg("scar-qw4-convert:", "--out-model", argc, argv, &i, &opts.out_model) != 0) return 1;
        } else if (strcmp(argv[i], "--out-engram") == 0) {
            if (scar_cli_parse_path_arg("scar-qw4-convert:", "--out-engram", argc, argv, &i, &opts.out_engram) != 0) return 1;
        } else if (strcmp(argv[i], "--out-bpe") == 0) {
            if (scar_cli_parse_path_arg("scar-qw4-convert:", "--out-bpe", argc, argv, &i, &opts.out_bpe) != 0) return 1;
        } else if (strcmp(argv[i], "--profile") == 0) {
            if (i + 1 >= argc) { fprintf(stderr, "scar-qw4-convert: missing value for --profile\n"); return 1; }
            const char* p = argv[++i];
            if (strcmp(p, "balanced") == 0)      opts.profile = QW4_PROF_BALANCED;
            else if (strcmp(p, "compact") == 0)  opts.profile = QW4_PROF_COMPACT;
            else if (strcmp(p, "hq") == 0)       opts.profile = QW4_PROF_HQ;
            else if (strcmp(p, "int4") == 0)     opts.profile = QW4_PROF_INT4;
            else {
                fprintf(stderr, "scar-qw4-convert: unknown --profile '%s' (expected balanced|compact|hq|int4)\n", p);
                return 1;
            }
        } else if (strcmp(argv[i], "--threads") == 0) {
            if (i + 1 >= argc) { fprintf(stderr, "scar-qw4-convert: missing value for --threads\n"); return 1; }
            uint32_t nt = 0u;
            if (scar_cli_parse_u32_bounded("scar-qw4-convert:", "--threads", argv[++i], 1u, SCAR_PARALLEL_MAX_WORKERS, &nt) != 0) return 1;
            scar_parallel_set_max_threads(nt);
        } else if (strcmp(argv[i], "--max-layers") == 0) {
            if (i + 1 >= argc) { fprintf(stderr, "scar-qw4-convert: missing value for --max-layers\n"); return 1; }
            if (scar_cli_parse_u32_bounded("scar-qw4-convert:", "--max-layers", argv[++i], 1u, QW4_MAX_LAYERS, &opts.max_layers) != 0) return 1;
        } else {
            fprintf(stderr, "scar-qw4-convert: unknown argument '%s'\n", argv[i]);
            return 1;
        }
    }

    if (do_self_test) {
        if (opts.model_dir != NULL || opts.out_model != NULL || opts.out_engram != NULL || opts.out_bpe != NULL) {
            fprintf(stderr, "scar-qw4-convert: --self-test cannot be combined with input/output paths\n");
            return 1;
        }
        return (qw4_run_self_test() == 0) ? 0 : 1;
    }

    if (opts.model_dir == NULL || opts.out_model == NULL) {
        fprintf(stderr, "scar-qw4-convert: --model-dir and --out-model are required\n");
        return 1;
    }
    return (qw4_convert_model(&opts) == 0) ? 0 : 1;
}
