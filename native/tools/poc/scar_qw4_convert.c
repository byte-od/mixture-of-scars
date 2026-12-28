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
#include "scar_qw4_internal.h"
#include "scar_scientific_codec.h"

#include <ctype.h>
#include <errno.h>
#include <limits.h>
#include <math.h>
#include <stdatomic.h>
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
#define QW4_MAX_PLE_SHARDS     4096u
#define QW4_COMPACT_DEFAULT_HOT_D4 48u
#define QW4_ROUTER_QMC_PROBES      64u

typedef enum {
    QW4_PROF_BALANCED = 0,
    QW4_PROF_COMPACT  = 1,
    QW4_PROF_HQ       = 2,
    QW4_PROF_INT4     = 3,
    QW4_PROF_APEX     = 4
} Qw4Profile;

/* Delegates to scar_read_regular_file_bounded_ex(..., nofollow=0) so symlinked HuggingFace Hub snapshots work cleanly! */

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
    uint8_t* raw = NULL;
    if (scar_read_regular_file_bounded_ex(cfg_path, 1u, QW4_MAX_CONFIG_BYTES, 0, &raw, &len) != 0 || raw == NULL) {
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
    if (out_cfg->d_model < 64u || out_cfg->d_model > SCAR_QW4_MAX_DIM || (out_cfg->d_model & 63u) != 0u ||
        out_cfg->num_layers == 0u || out_cfg->num_layers > SCAR_QW4_MAX_LAYERS ||
        out_cfg->vocab_size == 0u || out_cfg->vocab_size > SCAR_BPE_MAX_VOCAB ||
        out_cfg->num_experts > SCAR_QW4_MAX_EXPERTS) {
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
        uint8_t* raw = NULL;
        if (scar_read_regular_file_bounded_ex(idx_path, 1u, QW4_MAX_INDEX_BYTES, 0, &raw, &len) != 0 || raw == NULL) {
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
    QW4_SC2D_ROLE_HEAD          = 0, /* embed_tokens / lm_head */
    QW4_SC2D_ROLE_DENSE         = 1, /* QSA / DeltaNet / PLE projections */
    QW4_SC2D_ROLE_EXPERT        = 2, /* routed MoE experts */
    QW4_SC2D_ROLE_SHARED_EXPERT = 3, /* MoE shared_expert projections (r=0, sp=4 in APEX) */
    QW4_SC2D_ROLE_HC            = 4  /* Hyper-Connections down/up mixers (--hc-int4 opt-in; INT4_BLK64, r=0, sp=8) */
} Qw4Sc2dRole;

typedef struct {
    Qw4Action   action;
    uint32_t    layer_idx; /* 0..num_layers-1 or 0xFFFFFFFFu for root */
    uint32_t    sub_id;    /* ScarQw4SubId */
    uint32_t    aux_idx;   /* PLE shard index OR MoE expert_id / proj_kind */
    uint32_t    aux_kind;  /* MoE proj_kind (0=gate_up,1=down,2=sh_gate,3=sh_up,4=sh_down) */
    Qw4Sc2dRole sc2d_role;
} Qw4Classified;

static int qw4_sub_to_sc2d_role(uint32_t sub_id, Qw4Sc2dRole* out_role) {
    if (sub_id == SCAR_QW4_SUB_EMBED_TOKENS || sub_id == SCAR_QW4_SUB_LM_HEAD) {
        *out_role = QW4_SC2D_ROLE_HEAD;
        return 0;
    }
    if (scar_qw4_sub_is_hc_mat(sub_id)) {
        *out_role = QW4_SC2D_ROLE_HC;
        return 0;
    }
    if (sub_id == SCAR_QW4_SUB_DN_IN_QKV || sub_id == SCAR_QW4_SUB_DN_IN_Z ||
        sub_id == SCAR_QW4_SUB_DN_IN_A   || sub_id == SCAR_QW4_SUB_DN_IN_B ||
        sub_id == SCAR_QW4_SUB_DN_OUT_PROJ ||
        sub_id == SCAR_QW4_SUB_QSA_Q_PROJ || sub_id == SCAR_QW4_SUB_QSA_K_PROJ ||
        sub_id == SCAR_QW4_SUB_QSA_V_PROJ || sub_id == SCAR_QW4_SUB_QSA_O_PROJ ||
        sub_id == SCAR_QW4_SUB_PLE_KEY_PROJ || sub_id == SCAR_QW4_SUB_PLE_VALUE_PROJ) {
        *out_role = QW4_SC2D_ROLE_DENSE;
        return 0;
    }
    return -1;
}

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
        return qw4_sub_to_sc2d_role(out->sub_id, &out->sc2d_role);
    }
    if (strcmp(p, "norm.weight") == 0) {
        out->action = QW4_ACT_RAW_F32;
        out->sub_id = SCAR_QW4_SUB_FINAL_NORM;
        return 0;
    }
    if (strcmp(p, "lm_head.weight") == 0) {
        out->action = QW4_ACT_SC2D;
        out->sub_id = SCAR_QW4_SUB_LM_HEAD;
        return qw4_sub_to_sc2d_role(out->sub_id, &out->sc2d_role);
    }
    if (strcmp(p, "hyper_connection_mixer.hc_norm.weight") == 0) {
        out->action = QW4_ACT_RAW_F32;
        out->sub_id = SCAR_QW4_SUB_FINAL_HC_NORM;
        return 0;
    }
    if (strcmp(p, "hyper_connection_mixer.input_mix_weight_down.weight") == 0) {
        out->action = QW4_ACT_SC2D;
        out->sub_id = SCAR_QW4_SUB_FINAL_HC_DOWN;
        return qw4_sub_to_sc2d_role(out->sub_id, &out->sc2d_role);
    }
    if (strcmp(p, "hyper_connection_mixer.input_mix_weight_up.weight") == 0) {
        out->action = QW4_ACT_SC2D;
        out->sub_id = SCAR_QW4_SUB_FINAL_HC_UP;
        return qw4_sub_to_sc2d_role(out->sub_id, &out->sc2d_role);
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
        out->action = QW4_ACT_SC2D; out->sub_id = SCAR_QW4_SUB_HC_ATTN_DOWN; return qw4_sub_to_sc2d_role(out->sub_id, &out->sc2d_role);
    }
    if (strcmp(rest, "hc_attn.up.weight") == 0 || strcmp(rest, "attn_hc.up.weight") == 0 ||
        strcmp(rest, "attn_hyper_connection.input_mix_weight_up.weight") == 0) {
        out->action = QW4_ACT_SC2D; out->sub_id = SCAR_QW4_SUB_HC_ATTN_UP; return qw4_sub_to_sc2d_role(out->sub_id, &out->sc2d_role);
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
        out->action = QW4_ACT_SC2D; out->sub_id = SCAR_QW4_SUB_HC_MLP_DOWN; return qw4_sub_to_sc2d_role(out->sub_id, &out->sc2d_role);
    }
    if (strcmp(rest, "hc_mlp.up.weight") == 0 || strcmp(rest, "mlp_hc.up.weight") == 0 ||
        strcmp(rest, "mlp_hyper_connection.input_mix_weight_up.weight") == 0) {
        out->action = QW4_ACT_SC2D; out->sub_id = SCAR_QW4_SUB_HC_MLP_UP; return qw4_sub_to_sc2d_role(out->sub_id, &out->sc2d_role);
    }
    if (strcmp(rest, "hc_mlp.inject.weight") == 0 || strcmp(rest, "mlp_hc.inject.weight") == 0 ||
        strcmp(rest, "mlp_hyper_connection.block_inject_weight.weight") == 0) {
        out->action = QW4_ACT_RAW_F16; out->sub_id = SCAR_QW4_SUB_HC_MLP_INJECT; return 0;
    }

    /* Gated DeltaNet (30x linear_attention) */
    if (strcmp(rest, "linear_attn.in_proj_qkv.weight") == 0) {
        out->action = QW4_ACT_SC2D; out->sub_id = SCAR_QW4_SUB_DN_IN_QKV; return qw4_sub_to_sc2d_role(out->sub_id, &out->sc2d_role);
    }
    if (strcmp(rest, "linear_attn.in_proj_z.weight") == 0) {
        out->action = QW4_ACT_SC2D; out->sub_id = SCAR_QW4_SUB_DN_IN_Z; return qw4_sub_to_sc2d_role(out->sub_id, &out->sc2d_role);
    }
    if (strcmp(rest, "linear_attn.in_proj_a.weight") == 0) {
        out->action = QW4_ACT_SC2D; out->sub_id = SCAR_QW4_SUB_DN_IN_A; return qw4_sub_to_sc2d_role(out->sub_id, &out->sc2d_role);
    }
    if (strcmp(rest, "linear_attn.in_proj_b.weight") == 0) {
        out->action = QW4_ACT_SC2D; out->sub_id = SCAR_QW4_SUB_DN_IN_B; return qw4_sub_to_sc2d_role(out->sub_id, &out->sc2d_role);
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
        out->action = QW4_ACT_SC2D; out->sub_id = SCAR_QW4_SUB_DN_OUT_PROJ; return qw4_sub_to_sc2d_role(out->sub_id, &out->sc2d_role);
    }

    /* QSA (10x full_attention -> SCache O(1) transplant; indexer.* already dropped above) */
    if (strcmp(rest, "self_attn.q_proj.weight") == 0) {
        out->action = QW4_ACT_SC2D; out->sub_id = SCAR_QW4_SUB_QSA_Q_PROJ; return qw4_sub_to_sc2d_role(out->sub_id, &out->sc2d_role);
    }
    if (strcmp(rest, "self_attn.k_proj.weight") == 0) {
        out->action = QW4_ACT_SC2D; out->sub_id = SCAR_QW4_SUB_QSA_K_PROJ; return qw4_sub_to_sc2d_role(out->sub_id, &out->sc2d_role);
    }
    if (strcmp(rest, "self_attn.v_proj.weight") == 0) {
        out->action = QW4_ACT_SC2D; out->sub_id = SCAR_QW4_SUB_QSA_V_PROJ; return qw4_sub_to_sc2d_role(out->sub_id, &out->sc2d_role);
    }
    if (strcmp(rest, "self_attn.o_proj.weight") == 0) {
        out->action = QW4_ACT_SC2D; out->sub_id = SCAR_QW4_SUB_QSA_O_PROJ; return qw4_sub_to_sc2d_role(out->sub_id, &out->sc2d_role);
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
            out->action = QW4_ACT_SC2D; out->sub_id = SCAR_QW4_SUB_PLE_KEY_PROJ; return qw4_sub_to_sc2d_role(out->sub_id, &out->sc2d_role);
        }
        if (strcmp(pr, "value_proj.weight") == 0) {
            out->action = QW4_ACT_SC2D; out->sub_id = SCAR_QW4_SUB_PLE_VALUE_PROJ; return qw4_sub_to_sc2d_role(out->sub_id, &out->sc2d_role);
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

static int qw4_should_promote_raw_f16(Qw4Profile prof, uint32_t sub_id, int hc_int4) {
    if (scar_qw4_sub_is_hc_mat(sub_id)) {
        return hc_int4 ? 0 : 1; /* Default RAW_FP16 across ALL profiles; --hc-int4 opts into INT4_BLK64 SC2D_BLOB */
    }
    if (prof == QW4_PROF_APEX) {
        return scar_qw4_sub_allows_raw_f16_mat(sub_id); /* DN_IN_A/B, QSA_K/V, EMBED_TOKENS, LM_HEAD */
    }
    if (prof == QW4_PROF_INT4 || prof == QW4_PROF_COMPACT) {
        return (scar_qw4_sub_allows_raw_f16_mat(sub_id) &&
                sub_id != SCAR_QW4_SUB_EMBED_TOKENS && sub_id != SCAR_QW4_SUB_LM_HEAD) ? 1 : 0;
    }
    return 0;
}

static int qw4_prof_uses_moe_calib(Qw4Profile prof, int has_cal) {
    return (prof == QW4_PROF_COMPACT || (prof == QW4_PROF_APEX && has_cal)) ? 1 : 0;
}

static uint32_t qw4_resolve_hot_d4_count(Qw4Profile prof, uint32_t num_experts, int has_override, uint32_t override_val) {
    if (prof != QW4_PROF_COMPACT || num_experts == 0u) return 0u;
    if (has_override) return (override_val < num_experts) ? override_val : num_experts;
    if (!scar_runtime_v1_enabled() || !scar_core_v1_enabled()) return 0u;
    return (num_experts >= 64u) ? QW4_COMPACT_DEFAULT_HOT_D4 : (num_experts >> 2);
}

static uint32_t qw4_resolve_apex_expert_codec(uint32_t req_codec) {
    if (req_codec == SCAR_SCI2D_CODEC_INT4_BLK64 ||
        scar_core_sci2d_is_twisted_e8(req_codec) != 0 ||
        scar_core_sci2d_is_e8h(req_codec) != 0 ||
        scar_core_sci2d_is_e8h10(req_codec) != 0) {
        return req_codec;
    }
    return SCAR_SCI2D_CODEC_TWISTED_TRIPLE_E8;
}

/* Exact 0.0-ULP Sterbenz-Dekker SwiGLU / C^1-gated channel smoothing:
 * Scales W_up[j, :] by 2^(+k_j) and W_down[:, j] by 2^(-k_j) (k_j in [-6..+6]), leaving W_gate untouched!
 * Uses two cache-friendly row-major passes over W_down[d_model, inter] (0 heap allocs for inter <= 1024). */
static void qw4_apply_swiglu_pow2_smooth(
    float* w_gu,
    uint32_t inter,
    uint32_t d_model,
    float* w_dn
) {
    if (w_gu == NULL || w_dn == NULL || inter == 0u || d_model == 0u) return;
    float stack_ad[1024];
    float stack_sm[1024];
    float* amax_d = (inter <= 1024u) ? stack_ad : (float*)calloc((size_t)inter, sizeof(float));
    float* dn_sm  = (inter <= 1024u) ? stack_sm : (float*)malloc((size_t)inter * sizeof(float));
    if (amax_d == NULL || dn_sm == NULL) {
        if (inter > 1024u) { free(amax_d); free(dn_sm); }
        return;
    }
    if (inter <= 1024u) memset(amax_d, 0, (size_t)inter * sizeof(float));

    /* Row-major Pass 1: column max over W_down[d_model, inter] */
    for (uint32_t r = 0u; r < d_model; ++r) {
        const float* dr = w_dn + (size_t)r * (size_t)inter;
        for (uint32_t j = 0u; j < inter; ++j) {
            float a = fabsf(scar_core_sanitize_f32(dr[j]));
            if (a > amax_d[j]) amax_d[j] = a;
        }
    }

    int any_dn_scale = 0;
    for (uint32_t j = 0u; j < inter; ++j) {
        dn_sm[j] = 1.0f;
        float* wu = w_gu + (size_t)(inter + j) * (size_t)d_model;
        float amax_u_f = 0.0f;
        for (uint32_t c = 0u; c < d_model; ++c) {
            float a = fabsf(scar_core_sanitize_f32(wu[c]));
            if (a > amax_u_f) amax_u_f = a;
        }
        double amax_u = (double)amax_u_f;
        double ad     = (double)amax_d[j];
        if (!(amax_u > (double)SCAR_SCI2D_IMP_MIN_POS_F32) || !(ad > (double)SCAR_SCI2D_IMP_MIN_POS_F32) ||
            !scar_isfinite_f64(amax_u) || !scar_isfinite_f64(ad)) {
            continue;
        }
        int kj = (int)llround(0.5 * log2(ad / amax_u));
        if (kj >  6) kj =  6;
        if (kj < -6) kj = -6;
        if (kj == 0) continue;
        float sp = scar_core_pow2_exact_f32( kj);
        float sm = scar_core_pow2_exact_f32(-kj);
        if (!(amax_u * (double)sp < 1e30) || !(ad * (double)sm < 1e30)) continue;
        for (uint32_t c = 0u; c < d_model; ++c) {
            wu[c] = scar_core_sanitize_f32(wu[c]) * sp;
        }
        dn_sm[j] = sm;
        any_dn_scale = 1;
    }

    /* Row-major Pass 2: apply exact power-of-2 column scales to W_down[d_model, inter] */
    if (any_dn_scale) {
        for (uint32_t r = 0u; r < d_model; ++r) {
            float* dr = w_dn + (size_t)r * (size_t)inter;
            for (uint32_t j = 0u; j < inter; ++j) {
                float sm = dn_sm[j];
                if (sm != 1.0f) dr[j] = scar_core_sanitize_f32(dr[j]) * sm;
            }
        }
    }
    if (inter > 1024u) { free(amax_d); free(dn_sm); }
}

static ScarSci2DExtConfig qw4_make_sc2d_cfg_ex(
    Qw4Profile prof,
    Qw4Sc2dRole role,
    uint32_t rows,
    uint32_t cols,
    uint32_t apex_expert_codec
) {
    ScarSci2DExtConfig c;
    scar_sci2d_default_ext_config(&c, SCAR_SCI2D_CODEC_INT4_BLK64);
    c.use_fp16_scales = 1u;
    c.use_fwht_wide = (scar_core_sci2d_fwht_wide_width(cols) != 0u) ? 1u : 0u;

    if (role == QW4_SC2D_ROLE_EXPERT) {
        if (prof == QW4_PROF_APEX) {
            /* Apex Routed Expert: Twisted-E8 / E8H (or INT4) + FWHT_WIDE + r=0/sp=0 fast_only (0 prep_scar, d_x_col reclaimed!) */
            c.codec_mode    = qw4_resolve_apex_expert_codec(apex_expert_codec);
            c.col_imp_alpha = SCAR_SCI2D_IMP_DEFAULT_ALPHA_F32;
        } else if (prof == QW4_PROF_COMPACT) {
            /* Wave 2J-4 Calibrated Zero-SSD MoS Expert: FWHT-64 + Cold E8-MS (or Pareto Hot D4) + 2-pass coupled 2-bit r=8 + weighted Ruiz */
            c.use_fwht_wide       = 0u;
            c.codec_mode          = SCAR_SCI2D_CODEC_GOSSET_E8;
            c.use_e8_multishell   = 1u;
            c.scar_rank           = (rows >= 16u && cols >= 64u) ? 8u : 0u;
            c.coupled_scar_passes = (c.scar_rank > 0u) ? 2u : 0u;
            c.col_imp_alpha       = SCAR_SCI2D_IMP_DEFAULT_ALPHA_F32;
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
    } else if (role == QW4_SC2D_ROLE_SHARED_EXPERT) {
        c.codec_mode = SCAR_SCI2D_CODEC_INT4_BLK64;
        if ((prof == QW4_PROF_HQ || prof == QW4_PROF_INT4 || prof == QW4_PROF_COMPACT || prof == QW4_PROF_APEX) &&
            cols >= 64u && rows >= 32u) {
            c.num_col_spikes = 4u;
        }
    } else if (role == QW4_SC2D_ROLE_HC) {
        /* Wave U2A.2 Opt-In HC-INT4: INT4_BLK64 + FWHT_WIDE (when cols>=512) + r=0 (0 prep_scar) + sp=8 (-465.5 MiB on Qwen4-35B) */
        c.codec_mode = SCAR_SCI2D_CODEC_INT4_BLK64;
        if (cols >= 64u && rows >= 32u) {
            c.num_col_spikes = 8u;
        }
    } else if (role == QW4_SC2D_ROLE_DENSE) {
        c.codec_mode = SCAR_SCI2D_CODEC_INT4_BLK64;
        if (prof == QW4_PROF_APEX && cols >= 64u && rows >= 32u) {
            /* Apex Dense Backbone: INT4_BLK64 + FWHT_WIDE + coupled2 INT4_SCAR r=8 + col_spikes=8 */
            c.num_col_spikes      = 8u;
            c.use_int4_scar       = 1u;
            c.scar_rank           = 8u;
            c.coupled_scar_passes = 2u;
        } else if ((prof == QW4_PROF_HQ || prof == QW4_PROF_INT4 || prof == QW4_PROF_COMPACT) &&
                   cols >= 64u && rows >= 32u) {
            c.num_col_spikes = 4u;
        }
    } else {
        /* HEAD (embed_tokens / lm_head): RAW_FP16 in APEX; Tier-2 INT4_SCAR rank=16 under INT4 & COMPACT (rank=8 under HQ) */
        c.codec_mode = SCAR_SCI2D_CODEC_INT4_BLK64;
        if ((prof == QW4_PROF_HQ || prof == QW4_PROF_INT4 || prof == QW4_PROF_COMPACT) &&
            rows >= 32u && cols >= 64u) {
            c.use_int4_scar = 1u;
            c.scar_rank = (prof == QW4_PROF_HQ) ? 8u : 16u;
        }
    }
    return c;
}

static ScarSci2DExtConfig qw4_make_sc2d_cfg(Qw4Profile prof, Qw4Sc2dRole role, uint32_t rows, uint32_t cols) {
    return qw4_make_sc2d_cfg_ex(prof, role, rows, cols, SCAR_SCI2D_CODEC_TWISTED_TRIPLE_E8);
}

static int qw4_sc2d_blob_matches_cfg(
    const uint8_t* blob,
    size_t len,
    uint32_t exp_rows,
    uint32_t exp_cols,
    const ScarSci2DExtConfig* cfg
) {
    if (blob == NULL || cfg == NULL || cfg->col_importance_opt != NULL ||
        cfg->coupled_scar_passes >= 2u ||
        exp_rows == 0u || exp_cols == 0u) {
        return 0;
    }
    ScarBlockViewV6 bv;
    ScarGpuBlockGemvParams gp;
    if (scar_block_view_v6_bind(blob, len, 1, &bv) != 0) return 0;
    if (scar_qw4_build_block_gemv_params(&bv, &gp) != 0) return 0;
    if (gp.rows != exp_rows || gp.cols != exp_cols) return 0;
    if ((gp.subflags2d & (SCAR_SCI2D_SUBFLAG_RAW_BYPASS | SCAR_SCI2D_SUBFLAG_SCALE_TILE512 | SCAR_SCI2D_SUBFLAG_BIORTH_DUAL)) != 0u) return 0;
    if (gp.codec_mode != cfg->codec_mode) return 0;
    if ((((gp.subflags2d & SCAR_SCI2D_SUBFLAG_FP16_SCALES) != 0u) ? 1u : 0u) != (cfg->use_fp16_scales ? 1u : 0u)) return 0;
    if ((((gp.subflags2d & SCAR_SCI2D_SUBFLAG_E8_MULTISHELL) != 0u) ? 1u : 0u) != (cfg->use_e8_multishell ? 1u : 0u)) return 0;
    if ((((gp.subflags2d & SCAR_SCI2D_SUBFLAG_INT4_SCAR) != 0u) ? 1u : 0u) != (cfg->use_int4_scar ? 1u : 0u)) return 0;
    if ((((gp.subflags2d & SCAR_SCI2D_SUBFLAG_FWHT_WIDE) != 0u) ? 1u : 0u) != (cfg->use_fwht_wide ? 1u : 0u)) return 0;
    if (gp.scar_rank != cfg->scar_rank) return 0;
    uint32_t exp_sp = (cfg->num_col_spikes <= gp.cols) ? cfg->num_col_spikes : gp.cols;
    return (gp.num_col_spikes == exp_sp) ? 1 : 0;
}

static int qw4_calib_layer_has_emp_gu(const ScarQw4CalibView* cal_opt, uint32_t layer_idx, uint32_t d_model) {
    if (cal_opt == NULL || cal_opt->gu_col_rms == NULL || layer_idx >= cal_opt->hdr.num_layers) return 0;
    const float* src = cal_opt->gu_col_rms + (size_t)layer_idx * (size_t)d_model;
    for (uint32_t c = 0u; c < d_model; ++c) {
        if (scar_core_sanitize_f32(src[c]) > SCAR_SCI2D_IMP_MIN_POS_F32) return 1;
    }
    return 0;
}

/* Wave 2J-4: Exact C^1 rational down_proj channel importance for c1_x_logistic(g) * u across ALL E experts (100% cold coverage).
 * Smooth at dead/sub-threshold channels (zero 10^24x jump when gu_col_rms contains active + zero channels). */
static void qw4_compute_expert_dn_col_rms(
    const float* w_gu,
    uint32_t inter,
    uint32_t d_model,
    const float* gu_col_rms,
    float* out_dn_rms
) {
    int have_any_pos = 0;
    if (gu_col_rms != NULL) {
        for (uint32_t c = 0u; c < d_model; ++c) {
            if (scar_core_sanitize_f32(gu_col_rms[c]) > SCAR_SCI2D_IMP_MIN_POS_F32) {
                have_any_pos = 1;
                break;
            }
        }
    }
    for (uint32_t j = 0u; j < inter; ++j) {
        const float* wg = w_gu + (size_t)j * (size_t)d_model;
        const float* wu = w_gu + (size_t)(inter + j) * (size_t)d_model;
        double sg2 = 0.0, su2 = 0.0;
        for (uint32_t c = 0u; c < d_model; ++c) {
            double sc = 1.0;
            if (have_any_pos) {
                float sv = scar_core_sanitize_f32(gu_col_rms[c]);
                sc = (sv > 0.0f) ? fmin((double)sv, SCAR_SCI2D_IMP_MAX_POS_F64) : 0.0;
            }
            double gv = (double)scar_core_sanitize_f32(wg[c]) * sc;
            double uv = (double)scar_core_sanitize_f32(wu[c]) * sc;
            double g2 = gv * gv;
            double u2 = uv * uv;
            if (scar_isfinite_f64(g2)) sg2 += g2;
            if (scar_isfinite_f64(u2)) su2 += u2;
        }
        double sg = (sg2 > 0.0 && scar_isfinite_f64(sg2)) ? sqrt(sg2) : 0.0;
        double su = (su2 > 0.0 && scar_isfinite_f64(su2)) ? sqrt(su2) : 0.0;
        double ratio_term = (sg2 > 1.0e100) ? 0.25 : ((0.25 * sg2) / (1.0 + sg2));
        double prod = su * sg * sqrt(0.25 + ratio_term);
        float  rf   = (prod > 0.0 && scar_isfinite_f64(prod)) ? scar_clamp_f64_to_f32(prod) : 0.0f;
        out_dn_rms[j] = (rf > SCAR_SCI2D_IMP_MIN_POS_F32) ? rf : 0.0f;
    }
}

/* Wave 2J-4 DRY: Builds per-layer gu_col_rms[D] & Pareto hot_d4_mask[E] from empirical SCARQW4C or Zero-Gaussian
 * Noble-8 QMC + norm-weight analytical fallback (shared identically by --model-dir and --from-qw4!). */
static int qw4_prepare_layer_moe_calib(
    uint32_t layer_idx,
    uint32_t d_model,
    uint32_t num_experts,
    uint32_t top_k,
    uint32_t k_hot,
    const ScarQw4CalibView* cal_opt,
    const uint8_t* post_attn_norm_f32_le_opt, /* [D * 4] RAW_FP32 or NULL */
    const uint8_t* hc_mlp_norm_f32_le_opt,    /* [4 * D * 4] RAW_FP32 or NULL */
    const uint8_t* moe_gate_f16_le_opt,       /* [E * D * 2] RAW_FP16 or NULL */
    float* out_gu_rms,                        /* [D] */
    uint8_t* out_hot_d4_mask                  /* [E] */
) {
    memset(out_gu_rms, 0, (size_t)d_model * sizeof(float));
    if (num_experts > 0u && out_hot_d4_mask != NULL) {
        memset(out_hot_d4_mask, 0, (size_t)num_experts);
    }

    int have_emp_gu = 0;
    if (cal_opt != NULL && cal_opt->gu_col_rms != NULL && layer_idx < cal_opt->hdr.num_layers) {
        const float* src = cal_opt->gu_col_rms + (size_t)layer_idx * (size_t)d_model;
        for (uint32_t c = 0u; c < d_model; ++c) {
            float v = scar_core_sanitize_f32(src[c]);
            out_gu_rms[c] = (v > 0.0f) ? v : 0.0f;
            if (v > SCAR_SCI2D_IMP_MIN_POS_F32) have_emp_gu = 1;
        }
    }
    if (!have_emp_gu) {
        if (post_attn_norm_f32_le_opt != NULL) {
            for (uint32_t c = 0u; c < d_model; ++c) {
                float w = scar_core_sanitize_f32(scar_bits_to_f32(scar_ld_le32(post_attn_norm_f32_le_opt + (size_t)c * 4u)));
                float a = fabsf(1.0f + w);
                out_gu_rms[c] = (a > SCAR_SCI2D_IMP_MIN_POS_F32) ? a : 1.0f;
            }
        } else if (hc_mlp_norm_f32_le_opt != NULL) {
            for (uint32_t c = 0u; c < d_model; ++c) {
                double sq = 0.0;
                for (uint32_t s = 0u; s < 4u; ++s) {
                    float w = scar_core_sanitize_f32(scar_bits_to_f32(
                        scar_ld_le32(hc_mlp_norm_f32_le_opt + ((size_t)s * (size_t)d_model + (size_t)c) * 4u)));
                    double v = 1.0 + (double)w;
                    sq += 0.25 * v * v;
                }
                float r = (sq > 0.0 && scar_isfinite_f64(sq)) ? scar_clamp_f64_to_f32(sqrt(sq)) : 1.0f;
                out_gu_rms[c] = (r > SCAR_SCI2D_IMP_MIN_POS_F32) ? r : 1.0f;
            }
        } else {
            for (uint32_t c = 0u; c < d_model; ++c) out_gu_rms[c] = 1.0f;
        }
    }

    if (num_experts == 0u || out_hot_d4_mask == NULL || k_hot == 0u) return 0;
    if (k_hot >= num_experts) {
        memset(out_hot_d4_mask, 1u, (size_t)num_experts);
        return 0;
    }

    double* score = (double*)calloc((size_t)num_experts, sizeof(double));
    float*  probe = (float*)malloc((size_t)d_model * sizeof(float));
    float*  rlog  = (float*)malloc((size_t)num_experts * sizeof(float));
    if (score == NULL || probe == NULL || rlog == NULL) {
        free(score); free(probe); free(rlog);
        return -1;
    }

    int have_emp_exp = 0;
    if (cal_opt != NULL && cal_opt->exp_mass != NULL && layer_idx < cal_opt->hdr.num_layers) {
        const float* em = cal_opt->exp_mass + (size_t)layer_idx * (size_t)num_experts;
        for (uint32_t e = 0u; e < num_experts; ++e) {
            float v = scar_core_sanitize_f32(em[e]);
            if (v > 0.0f) {
                score[e] = (double)v;
                have_emp_exp = 1;
            }
        }
    }

    /* Full-rank isotropic Zero-Gaussian unit-RMS SplitMix64 midpoint probes (primary when uncalibrated; 1e-9 tie-breaker when empirical) */
    if (moe_gate_f16_le_opt != NULL && top_k > 0u) {
        const double qmc_w = have_emp_exp ? 1.0e-9 : 1.0;
        for (uint32_t p = 0u; p < QW4_ROUTER_QMC_PROBES; ++p) {
            for (uint32_t c = 0u; c < d_model; ++c) {
                float z = scar_core_qmc_iso_unit_rms_f32(p, layer_idx, c);
                probe[c] = scar_core_sanitize_f32(out_gu_rms[c] * z);
            }
            scar_qw4_raw_f16_matvec(moe_gate_f16_le_opt, num_experts, d_model, probe, rlog);
            uint32_t tids[SCAR_MOE_MAX_TOPK];
            float    tw[SCAR_MOE_MAX_TOPK];
            uint32_t keff = scar_qw4_moe_route_topk_tsallis15_f32(rlog, num_experts, top_k, tids, tw);
            for (uint32_t k = 0u; k < keff; ++k) {
                if (tids[k] < num_experts && tw[k] > 0.0f && scar_isfinite_f32(tw[k])) {
                    score[tids[k]] += qmc_w * (double)tw[k];
                }
            }
        }
    }

    for (uint32_t sel = 0u; sel < k_hot; ++sel) {
        uint32_t best_e = UINT32_MAX;
        double   best_s = -1.0;
        for (uint32_t e = 0u; e < num_experts; ++e) {
            if (out_hot_d4_mask[e] != 0u) continue;
            if (best_e == UINT32_MAX || score[e] > best_s) {
                best_s = score[e];
                best_e = e;
            }
        }
        if (best_e < num_experts) {
            out_hot_d4_mask[best_e] = 1u;
        }
    }

    free(score);
    free(probe);
    free(rlog);
    return 0;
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
    if (cfg == NULL || scar_core_v1_enabled() != scar_runtime_v1_enabled() ||
        !scar_core_qw4_codec_enabled(cfg->codec_mode)) {
        return -1;
    }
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
    int hc_int4,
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
        if (info->dtype != SCAR_ST_DT_I64 || info->numel == 0ULL || info->numel > (uint64_t)SCAR_QW4_MAX_DIM) {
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
    const int promote_f16 = (cls->action == QW4_ACT_SC2D && qw4_should_promote_raw_f16(prof, cls->sub_id, hc_int4)) ? 1 : 0;
    if (cls->action == QW4_ACT_SC2D && info->ndim != 2u) {
        fprintf(stderr, "scar-qw4-convert: SC2D target '%s' must be 2D\n", entry->name);
        free(f32);
        return -1;
    }
    if (cls->action == QW4_ACT_RAW_F32) {
        uint8_t* bytes = (uint8_t*)malloc((size_t)f32_bytes64);
        if (bytes != NULL) {
            scar_pack_f32_to_le32_sanitized_bytes(f32, numel, bytes);
            rc = scar_qw4_writer_append_tensor(
                writer, tid, cls->layer_idx, SCAR_QW4_TKIND_RAW_FP32, cls->sub_id,
                rows, cols, 0u, bytes, f32_bytes64);
            free(bytes);
        }
    } else if (cls->action == QW4_ACT_RAW_F16 || promote_f16) {
        /* Explicit BF16/FP32 -> finite FP16 conversion (never raw BF16 byte copy!) */
        uint8_t* bytes = (uint8_t*)malloc(numel * 2u);
        if (bytes != NULL) {
            scar_pack_f32_to_le16_finite_bytes(f32, numel, bytes);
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
    int  idx_post_attn_norm;
    int  idx_hc_mlp_norm;
    int  idx_moe_gate;
    int  has_any;
} Qw4LayerMoeRefs;

typedef struct {
    uint32_t                        E;
    uint32_t                        gu_r;
    uint32_t                        gu_c;
    uint32_t                        dn_r;
    uint32_t                        dn_c;
    size_t                          gu_n;
    size_t                          dn_n;
    Qw4Profile                      prof;
    uint32_t                        apex_expert_codec;
    const float*                    gu_col_rms;
    const uint8_t*                  hot_d4_mask;
    /* Source A: pre-resolved 3D safetensors (thread-safe read-only views!) */
    const ScarSafetensorsView*       v_gu_3d;
    const ScarSafetensorsTensorInfo* i_gu_3d;
    const ScarSafetensorsView*       v_dn_3d;
    const ScarSafetensorsTensorInfo* i_dn_3d;
    /* Source B: bound SCARQW41 LayerMoESlab entries */
    const uint8_t*                  src_slab_ptr;
    const ScarMoeExpertEntry*       src_gu_ents;
    const ScarMoeExpertEntry*       src_dn_ents;
    /* Outputs (disjoint per expert e: [2*e + 0] and [2*e + 1]) */
    ScarMoeSlabEntryInput*          entries;
    uint8_t**                       owned_blobs;
    atomic_int                      err_flag;
} Qw4ExpertParallelCtx;

static int qw4_encode_routed_expert_pair_f32(
    uint32_t e,
    Qw4Profile prof,
    uint32_t apex_expert_codec,
    float* w_gu,
    uint32_t gu_r,
    uint32_t gu_c,
    float* w_dn,
    uint32_t dn_r,
    uint32_t dn_c,
    const float* gu_col_rms_opt,
    const uint8_t* hot_d4_mask_opt,
    ScarMoeSlabEntryInput* out_gu_ent,
    ScarMoeSlabEntryInput* out_dn_ent,
    uint8_t** out_owned_gu,
    uint8_t** out_owned_dn
) {
    *out_owned_gu = NULL;
    *out_owned_dn = NULL;
    ScarSci2DExtConfig gu_cfg = qw4_make_sc2d_cfg_ex(prof, QW4_SC2D_ROLE_EXPERT, gu_r, gu_c, apex_expert_codec);
    ScarSci2DExtConfig dn_cfg = qw4_make_sc2d_cfg_ex(prof, QW4_SC2D_ROLE_EXPERT, dn_r, dn_c, apex_expert_codec);
    if (prof == QW4_PROF_APEX && gu_r == 2u * dn_c && gu_c == dn_r) {
        qw4_apply_swiglu_pow2_smooth(w_gu, dn_c, gu_c, w_dn);
    }
    float* dn_rms = NULL;
    if (qw4_prof_uses_moe_calib(prof, gu_col_rms_opt != NULL)) {
        dn_rms = (float*)malloc((size_t)dn_c * sizeof(float));
        if (dn_rms == NULL) return -1;
        if (prof == QW4_PROF_COMPACT && hot_d4_mask_opt != NULL && hot_d4_mask_opt[e] != 0u) {
            gu_cfg.codec_mode        = SCAR_SCI2D_CODEC_D4_VQ4;
            gu_cfg.use_e8_multishell = 0u;
            dn_cfg.codec_mode        = SCAR_SCI2D_CODEC_D4_VQ4;
            dn_cfg.use_e8_multishell = 0u;
        }
        gu_cfg.col_importance_opt = gu_col_rms_opt;
        qw4_compute_expert_dn_col_rms(w_gu, dn_c, gu_c, gu_col_rms_opt, dn_rms);
        dn_cfg.col_importance_opt = dn_rms;
    }

    uint8_t* b_gu = NULL; size_t l_gu = 0u;
    uint8_t* b_dn = NULL; size_t l_dn = 0u;
    int ok = (qw4_encode_f32_to_sc2d_alloc(w_gu, gu_r, gu_c, &gu_cfg, &b_gu, &l_gu) == 0 && l_gu <= UINT32_MAX &&
              qw4_encode_f32_to_sc2d_alloc(w_dn, dn_r, dn_c, &dn_cfg, &b_dn, &l_dn) == 0 && l_dn <= UINT32_MAX) ? 1 : 0;
    free(dn_rms);
    if (!ok) {
        free(b_gu);
        free(b_dn);
        return -1;
    }
    *out_owned_gu = b_gu;
    *out_owned_dn = b_dn;
    *out_gu_ent = (ScarMoeSlabEntryInput){ e, 0u, b_gu, (uint32_t)l_gu };
    *out_dn_ent = (ScarMoeSlabEntryInput){ e, 1u, b_dn, (uint32_t)l_dn };
    return 0;
}

static void qw4_encode_routed_expert_worker(size_t e_sz, size_t total_e, void* user_ctx) {
    (void)total_e;
    Qw4ExpertParallelCtx* ctx = (Qw4ExpertParallelCtx*)user_ctx;
    if (atomic_load_explicit(&ctx->err_flag, memory_order_relaxed) != 0) return;

    const uint32_t e = (uint32_t)e_sz;
    /* Zero-loss, zero-alloc verbatim view when transcoding --from-qw4 between uncalibrated matching profiles */
    if (ctx->src_slab_ptr != NULL && ctx->prof != QW4_PROF_COMPACT && ctx->prof != QW4_PROF_APEX) {
        ScarSci2DExtConfig gu_cfg = qw4_make_sc2d_cfg(ctx->prof, QW4_SC2D_ROLE_EXPERT, ctx->gu_r, ctx->gu_c);
        ScarSci2DExtConfig dn_cfg = qw4_make_sc2d_cfg(ctx->prof, QW4_SC2D_ROLE_EXPERT, ctx->dn_r, ctx->dn_c);
        const uint8_t* s_gu = ctx->src_slab_ptr + ctx->src_gu_ents[e].rel_offset;
        const size_t   l_gu = (size_t)ctx->src_gu_ents[e].byte_len;
        const uint8_t* s_dn = ctx->src_slab_ptr + ctx->src_dn_ents[e].rel_offset;
        const size_t   l_dn = (size_t)ctx->src_dn_ents[e].byte_len;
        if (qw4_sc2d_blob_matches_cfg(s_gu, l_gu, ctx->gu_r, ctx->gu_c, &gu_cfg) &&
            qw4_sc2d_blob_matches_cfg(s_dn, l_dn, ctx->dn_r, ctx->dn_c, &dn_cfg)) {
            ctx->owned_blobs[e * 2u + 0u] = NULL;
            ctx->owned_blobs[e * 2u + 1u] = NULL;
            ctx->entries[e * 2u + 0u] = (ScarMoeSlabEntryInput){ e, 0u, s_gu, (uint32_t)l_gu };
            ctx->entries[e * 2u + 1u] = (ScarMoeSlabEntryInput){ e, 1u, s_dn, (uint32_t)l_dn };
            return;
        }
    }

    float* w_gu = (float*)malloc(ctx->gu_n * sizeof(float));
    float* w_dn = (float*)malloc(ctx->dn_n * sizeof(float));
    if (w_gu == NULL || w_dn == NULL) {
        free(w_gu); free(w_dn);
        atomic_store_explicit(&ctx->err_flag, 1, memory_order_relaxed);
        return;
    }

    int load_ok = 0;
    if (ctx->src_slab_ptr != NULL) {
        uint32_t gr = 0u, gc = 0u, dr = 0u, dc = 0u;
        size_t n_gu = scar_sci2d_decode_from_buf(
            ctx->src_slab_ptr + ctx->src_gu_ents[e].rel_offset,
            (size_t)ctx->src_gu_ents[e].byte_len, NULL, w_gu, ctx->gu_n, &gr, &gc);
        size_t n_dn = (n_gu == ctx->gu_n && gr == ctx->gu_r && gc == ctx->gu_c)
            ? scar_sci2d_decode_from_buf(
                  ctx->src_slab_ptr + ctx->src_dn_ents[e].rel_offset,
                  (size_t)ctx->src_dn_ents[e].byte_len, NULL, w_dn, ctx->dn_n, &dr, &dc)
            : 0u;
        load_ok = (n_dn == ctx->dn_n && dr == ctx->dn_r && dc == ctx->dn_c) ? 1 : 0;
    } else {
        load_ok = (scar_safetensors_read_slice_f32(ctx->v_gu_3d, ctx->i_gu_3d, (uint64_t)e * (uint64_t)ctx->gu_n, ctx->gu_n, w_gu) == 0 &&
                   scar_safetensors_read_slice_f32(ctx->v_dn_3d, ctx->i_dn_3d, (uint64_t)e * (uint64_t)ctx->dn_n, ctx->dn_n, w_dn) == 0) ? 1 : 0;
    }

    int enc_ok = load_ok && (qw4_encode_routed_expert_pair_f32(
        e, ctx->prof, ctx->apex_expert_codec, w_gu, ctx->gu_r, ctx->gu_c, w_dn, ctx->dn_r, ctx->dn_c,
        ctx->gu_col_rms, ctx->hot_d4_mask,
        &ctx->entries[e * 2u + 0u], &ctx->entries[e * 2u + 1u],
        &ctx->owned_blobs[e * 2u + 0u], &ctx->owned_blobs[e * 2u + 1u]) == 0);
    free(w_gu);
    free(w_dn);

    if (!enc_ok) {
        atomic_store_explicit(&ctx->err_flag, 1, memory_order_relaxed);
    }
}

static uint8_t* qw4_load_safetensor_as_raw_bytes(
    Qw4ShardCache* cache,
    const Qw4WeightIndex* widx,
    int entry_idx,
    uint32_t exp_numel,
    int as_f16
) {
    if (entry_idx < 0) return NULL;
    const ScarSafetensorsView* v = NULL;
    const ScarSafetensorsTensorInfo* info = NULL;
    if (qw4_cache_resolve(cache, &widx->entries[entry_idx], &v, &info) != 0) return NULL;
    if (info->numel != (uint64_t)exp_numel) return NULL;
    float* f32 = (float*)malloc((size_t)exp_numel * sizeof(float));
    if (f32 == NULL) return NULL;
    if (scar_safetensors_read_f32(v, info, f32, (size_t)exp_numel) != 0) {
        free(f32);
        return NULL;
    }
    uint8_t* out = (uint8_t*)malloc((size_t)exp_numel * (as_f16 ? 2u : 4u));
    if (out != NULL) {
        if (as_f16) {
            scar_pack_f32_to_le16_finite_bytes(f32, (size_t)exp_numel, out);
        } else {
            scar_pack_f32_to_le32_sanitized_bytes(f32, (size_t)exp_numel, out);
        }
    }
    free(f32);
    return out;
}

static int qw4_pack_and_append_moe_slab(
    ScarQw4StreamWriter* writer,
    uint32_t layer_idx,
    uint32_t num_experts,
    uint32_t has_shared,
    uint32_t top_k,
    const ScarMoeSlabEntryInput* entries,
    uint32_t num_entries
) {
    size_t slab_need = scar_qw4_pack_moe_slab_to_buf(
        num_experts, has_shared, top_k, entries, num_entries, NULL, 0u);
    if (slab_need == 0u) {
        fprintf(stderr, "scar-qw4-convert: layer %u LayerMoESlab pack failed (exceeds 2 GiB slab cap?)\n", layer_idx);
        return -1;
    }
    uint8_t* slab_buf = (uint8_t*)malloc(slab_need);
    if (slab_buf == NULL) return -1;
    size_t slab_written = scar_qw4_pack_moe_slab_to_buf(
        num_experts, has_shared, top_k, entries, num_entries, slab_buf, slab_need);
    int rc = -1;
    if (slab_written == slab_need) {
        uint32_t tid = scar_qw4_make_tensor_id(layer_idx, SCAR_QW4_SUB_MOE_SLAB);
        rc = scar_qw4_writer_append_tensor(
            writer, tid, layer_idx, SCAR_QW4_TKIND_LAYER_MOE_SLAB, SCAR_QW4_SUB_MOE_SLAB,
            num_experts, num_entries, has_shared, slab_buf, (uint64_t)slab_written);
    }
    free(slab_buf);
    return rc;
}

static int qw4_build_and_append_layer_moe_slab(
    ScarQw4StreamWriter* writer,
    Qw4ShardCache* cache,
    const Qw4WeightIndex* widx,
    uint32_t layer_idx,
    const Qw4ModelConfig* cfg,
    const Qw4LayerMoeRefs* refs,
    Qw4Profile prof,
    uint32_t apex_expert_codec,
    const ScarQw4CalibView* cal_opt,
    int has_hot_d4_override,
    uint32_t hot_d4_override
) {
    if (!refs->has_any) return 0;
    const uint32_t E = cfg->num_experts;
    const uint32_t D = cfg->d_model;
    if (E == 0u || E > SCAR_QW4_MAX_EXPERTS) {
        fprintf(stderr, "scar-qw4-convert: layer %u invalid num_experts=%u for MoE slab\n", layer_idx, E);
        return -1;
    }
    int has_shared = (refs->idx_shared[0] >= 0 && refs->idx_shared[1] >= 0 && refs->idx_shared[2] >= 0) ? 1 : 0;
    if ((refs->idx_shared[0] >= 0 || refs->idx_shared[1] >= 0 || refs->idx_shared[2] >= 0) && !has_shared) {
        fprintf(stderr, "scar-qw4-convert: layer %u has incomplete shared_expert projections\n", layer_idx);
        return -1;
    }

    const int use_moe_cal = qw4_prof_uses_moe_calib(prof, cal_opt != NULL);
    uint32_t total_entries = E * 2u + (has_shared ? 3u : 0u);
    ScarMoeSlabEntryInput* entries = (ScarMoeSlabEntryInput*)calloc(total_entries, sizeof(ScarMoeSlabEntryInput));
    uint8_t** owned_blobs = (uint8_t**)calloc(total_entries, sizeof(uint8_t*));
    float* gu_col_rms = use_moe_cal ? (float*)calloc((size_t)D, sizeof(float)) : NULL;
    uint8_t* hot_d4_mask = (prof == QW4_PROF_COMPACT) ? (uint8_t*)calloc((size_t)E, 1u) : NULL;
    if (entries == NULL || owned_blobs == NULL ||
        (use_moe_cal && gu_col_rms == NULL) || (prof == QW4_PROF_COMPACT && hot_d4_mask == NULL)) {
        free(entries); free(owned_blobs); free(gu_col_rms); free(hot_d4_mask);
        return -1;
    }

    int rc = -1;
    uint32_t out_k = 0u;
    float* exp_buf = NULL;
    size_t exp_buf_cap = 0u;
    ScarSafetensorsView v_gu_own = {0}, v_dn_own = {0};
    int has_v_gu_own = 0, has_v_dn_own = 0;

    if (use_moe_cal) {
        const uint32_t k_hot = qw4_resolve_hot_d4_count(prof, E, has_hot_d4_override, hot_d4_override);
        const int has_emp_gu = qw4_calib_layer_has_emp_gu(cal_opt, layer_idx, D);
        uint8_t* pa_raw  = (!has_emp_gu) ? qw4_load_safetensor_as_raw_bytes(cache, widx, refs->idx_post_attn_norm, D, 0) : NULL;
        uint8_t* hcm_raw = (!has_emp_gu && pa_raw == NULL) ? qw4_load_safetensor_as_raw_bytes(cache, widx, refs->idx_hc_mlp_norm, 4u * D, 0) : NULL;
        uint8_t* mg_raw  = (k_hot > 0u && k_hot < E) ? qw4_load_safetensor_as_raw_bytes(cache, widx, refs->idx_moe_gate, E * D, 1) : NULL;
        int prc = qw4_prepare_layer_moe_calib(
            layer_idx, D, E, cfg->moe_top_k, k_hot, cal_opt,
            pa_raw, hcm_raw, mg_raw, gu_col_rms, hot_d4_mask);
        free(pa_raw); free(hcm_raw); free(mg_raw);
        if (prc != 0) goto cleanup;
    }

    /* 1. Routed experts: 3D fused (parallel across threads via dedicated read-only views!) OR per-expert 2D */
    if (refs->idx_3d_gate_up >= 0 || refs->idx_3d_down >= 0) {
        if (refs->idx_3d_gate_up < 0 || refs->idx_3d_down < 0) {
            fprintf(stderr, "scar-qw4-convert: layer %u has incomplete 3D MoE pair\n", layer_idx);
            goto cleanup;
        }
        char p_gu[QW4_MAX_PATH_LEN], p_dn[QW4_MAX_PATH_LEN];
        if (qw4_join_path(cache->model_dir, widx->entries[refs->idx_3d_gate_up].shard, p_gu, sizeof(p_gu)) != 0 ||
            qw4_join_path(cache->model_dir, widx->entries[refs->idx_3d_down].shard, p_dn, sizeof(p_dn)) != 0 ||
            scar_safetensors_open_mmap(p_gu, &v_gu_own) != 0) {
            goto cleanup;
        }
        has_v_gu_own = 1;
        const ScarSafetensorsView* v_dn_ptr = &v_gu_own;
        if (strcmp(p_gu, p_dn) != 0) {
            if (scar_safetensors_open_mmap(p_dn, &v_dn_own) != 0) goto cleanup;
            has_v_dn_own = 1;
            v_dn_ptr = &v_dn_own;
        }
        const ScarSafetensorsTensorInfo* i_gu = scar_safetensors_find(&v_gu_own, widx->entries[refs->idx_3d_gate_up].name);
        const ScarSafetensorsTensorInfo* i_dn = scar_safetensors_find(v_dn_ptr, widx->entries[refs->idx_3d_down].name);
        uint32_t moe_inter_3d = 0u;
        if (i_gu == NULL || i_dn == NULL ||
            i_gu->dtype == SCAR_ST_DT_F8_E4M3 || i_gu->dtype == SCAR_ST_DT_F8_E5M2 ||
            i_dn->dtype == SCAR_ST_DT_F8_E4M3 || i_dn->dtype == SCAR_ST_DT_F8_E5M2 ||
            i_gu->ndim != 3u || i_dn->ndim != 3u || i_gu->shape[0] != (uint64_t)E || i_dn->shape[0] != (uint64_t)E ||
            i_gu->shape[1] > UINT32_MAX || i_gu->shape[2] > UINT32_MAX ||
            i_dn->shape[1] > UINT32_MAX || i_dn->shape[2] > UINT32_MAX ||
            scar_qw4_validate_routed_expert_proj_dims(0u, (uint32_t)i_gu->shape[1], (uint32_t)i_gu->shape[2], D, &moe_inter_3d) != 0 ||
            scar_qw4_validate_routed_expert_proj_dims(1u, (uint32_t)i_dn->shape[1], (uint32_t)i_dn->shape[2], D, &moe_inter_3d) != 0) {
            fprintf(stderr, "scar-qw4-convert: layer %u 3D MoE shape mismatch\n", layer_idx);
            goto cleanup;
        }
        uint32_t gu_r = (uint32_t)i_gu->shape[1], gu_c = (uint32_t)i_gu->shape[2];
        uint32_t dn_r = (uint32_t)i_dn->shape[1], dn_c = (uint32_t)i_dn->shape[2];
        size_t gu_n = 0u, dn_n = 0u;
        if (scar_checked_mul_sz((size_t)gu_r, (size_t)gu_c, &gu_n) != 0 ||
            scar_checked_mul_sz((size_t)dn_r, (size_t)dn_c, &dn_n) != 0 ||
            gu_n == 0u || dn_n == 0u) {
            goto cleanup;
        }

        Qw4ExpertParallelCtx pctx;
        memset(&pctx, 0, sizeof(pctx));
        pctx.E           = E;
        pctx.gu_r        = gu_r;
        pctx.gu_c        = gu_c;
        pctx.dn_r        = dn_r;
        pctx.dn_c        = dn_c;
        pctx.gu_n        = gu_n;
        pctx.dn_n        = dn_n;
        pctx.prof              = prof;
        pctx.apex_expert_codec = apex_expert_codec;
        pctx.gu_col_rms        = gu_col_rms;
        pctx.hot_d4_mask       = hot_d4_mask;
        pctx.v_gu_3d     = &v_gu_own;
        pctx.i_gu_3d     = i_gu;
        pctx.v_dn_3d     = v_dn_ptr;
        pctx.i_dn_3d     = i_dn;
        pctx.entries     = entries;
        pctx.owned_blobs = owned_blobs;
        atomic_init(&pctx.err_flag, 0);

        scar_parallel_chunks_run((size_t)E, 2u, qw4_encode_routed_expert_worker, &pctx);
        if (atomic_load_explicit(&pctx.err_flag, memory_order_relaxed) != 0) goto cleanup;
        out_k = E * 2u;
    } else {
        uint32_t inter_ref = 0u;
        for (uint32_t e = 0u; e < E; ++e) {
            if (refs->idx_2d_gate_up[e] < 0 || refs->idx_2d_down[e] < 0) {
                fprintf(stderr, "scar-qw4-convert: layer %u missing 2D expert %u\n", layer_idx, e);
                goto cleanup;
            }
            const ScarSafetensorsView* v0 = NULL;
            const ScarSafetensorsTensorInfo* i0 = NULL;
            if (qw4_cache_resolve(cache, &widx->entries[refs->idx_2d_gate_up[e]], &v0, &i0) != 0 ||
                i0->ndim != 2u || i0->shape[0] > UINT32_MAX || i0->shape[1] > UINT32_MAX ||
                scar_qw4_validate_routed_expert_proj_dims(0u, (uint32_t)i0->shape[0], (uint32_t)i0->shape[1], D, &inter_ref) != 0 ||
                !scar_u64_fits_size_t(i0->numel)) goto cleanup;
            uint32_t gu_r = (uint32_t)i0->shape[0], gu_c = D, inter = inter_ref;
            size_t gu_n = (size_t)i0->numel;
            float* w_gu = (float*)malloc(gu_n * sizeof(float));
            if (w_gu == NULL || scar_safetensors_read_f32(v0, i0, w_gu, gu_n) != 0) {
                free(w_gu); goto cleanup;
            }
            const ScarSafetensorsView* v1 = NULL;
            const ScarSafetensorsTensorInfo* i1 = NULL;
            if (qw4_cache_resolve(cache, &widx->entries[refs->idx_2d_down[e]], &v1, &i1) != 0 ||
                i1->ndim != 2u || i1->shape[0] > UINT32_MAX || i1->shape[1] > UINT32_MAX ||
                scar_qw4_validate_routed_expert_proj_dims(1u, (uint32_t)i1->shape[0], (uint32_t)i1->shape[1], D, &inter_ref) != 0 ||
                !scar_u64_fits_size_t(i1->numel)) {
                free(w_gu); goto cleanup;
            }
            size_t dn_n = (size_t)i1->numel;
            float* w_dn = (float*)malloc(dn_n * sizeof(float));
            if (w_dn == NULL || scar_safetensors_read_f32(v1, i1, w_dn, dn_n) != 0) {
                free(w_gu); free(w_dn); goto cleanup;
            }
            int eok = (qw4_encode_routed_expert_pair_f32(
                e, prof, apex_expert_codec, w_gu, gu_r, gu_c, w_dn, D, inter,
                gu_col_rms, hot_d4_mask,
                &entries[out_k], &entries[out_k + 1u],
                &owned_blobs[out_k], &owned_blobs[out_k + 1u]) == 0) ? 1 : 0;
            free(w_gu); free(w_dn);
            if (!eok) goto cleanup;
            out_k += 2u;
        }
    }

    /* 2. Optional shared expert (proj_kind = 2, 3, 4; expert_id = E; strict [sh_inter, D] / [D, sh_inter] geometry) */
    if (has_shared) {
        uint32_t sh_inter = 0u;
        for (uint32_t s = 0u; s < 3u; ++s) {
            const ScarSafetensorsView* v = NULL;
            const ScarSafetensorsTensorInfo* info = NULL;
            if (qw4_cache_resolve(cache, &widx->entries[refs->idx_shared[s]], &v, &info) != 0) goto cleanup;
            if (info->ndim != 2u || info->numel == 0ULL ||
                info->shape[0] == 0ULL || info->shape[0] > UINT32_MAX ||
                info->shape[1] == 0ULL || info->shape[1] > UINT32_MAX ||
                !scar_u64_fits_size_t(info->numel)) goto cleanup;
            uint32_t sr = (uint32_t)info->shape[0], sc = (uint32_t)info->shape[1];
            if (scar_qw4_validate_shared_expert_proj_dims(2u + s, sr, sc, D, &sh_inter) != 0) goto cleanup;
            size_t n = (size_t)info->numel;
            if (n > exp_buf_cap) {
                size_t nbytes = 0u;
                if (scar_checked_mul_sz(n, sizeof(float), &nbytes) != 0) goto cleanup;
                float* nb = (float*)realloc(exp_buf, nbytes);
                if (nb == NULL) goto cleanup;
                exp_buf = nb; exp_buf_cap = n;
            }
            if (scar_safetensors_read_f32(v, info, exp_buf, n) != 0) goto cleanup;
            ScarSci2DExtConfig scfg = qw4_make_sc2d_cfg(prof, QW4_SC2D_ROLE_SHARED_EXPERT, sr, sc);
            uint8_t* blob = NULL; size_t blen = 0u;
            if (qw4_encode_f32_to_sc2d_alloc(exp_buf, sr, sc, &scfg, &blob, &blen) != 0 || blen > UINT32_MAX) {
                free(blob); goto cleanup;
            }
            owned_blobs[out_k] = blob;
            entries[out_k++] = (ScarMoeSlabEntryInput){ E, 2u + s, blob, (uint32_t)blen };
        }
    }

    rc = qw4_pack_and_append_moe_slab(writer, layer_idx, E, (uint32_t)has_shared, cfg->moe_top_k, entries, out_k);

cleanup:
    if (has_v_gu_own) scar_safetensors_close(&v_gu_own);
    if (has_v_dn_own) scar_safetensors_close(&v_dn_own);
    free(exp_buf);
    free(gu_col_rms);
    free(hot_d4_mask);
    for (uint32_t i = 0u; i < total_entries; ++i) free(owned_blobs[i]);
    free(owned_blobs);
    free(entries);
    return rc;
}

typedef struct {
    const char* model_dir;
    const char* from_qw4;
    const char* calib_stats;
    const char* out_model;
    const char* out_engram;
    const char* out_bpe;
    Qw4Profile  profile;
    uint32_t    max_layers; /* 0 = all */
    uint32_t    moe_hot_d4;
    int         has_moe_hot_d4;
    int         verify_crc;
    uint32_t    expert_codec;     /* APEX routed expert codec (default: SCAR_SCI2D_CODEC_TWISTED_TRIPLE_E8) */
    int         hc_int4;          /* Opt-in --hc-int4: quantize HC down/up mixers as INT4_BLK64 SC2D_BLOB */
} Qw4ConvertOpts;

static int qw4_open_calib_stats_checked(
    const char* calib_path,
    uint32_t eff_layers,
    uint32_t d_model,
    uint32_t num_experts,
    ScarMmapView* out_mm,
    ScarQw4CalibView* out_view
) {
    scar_mmap_view_init(out_mm);
    memset(out_view, 0, sizeof(*out_view));
    if (scar_mmap_open(calib_path, 0, out_mm) != 0) {
        fprintf(stderr, "scar-qw4-convert: failed to open regular --calib-stats '%s'\n", calib_path);
        return -1;
    }
    if (scar_qw4_calib_view_bind((const uint8_t*)out_mm->base_ptr, out_mm->byte_len, 1, out_view) != 0) {
        fprintf(stderr, "scar-qw4-convert: invalid SCARQW4C --calib-stats '%s' (Law-1/CRC32 failed)\n", calib_path);
        scar_mmap_close(out_mm);
        return -1;
    }
    if (out_view->hdr.d_model != d_model ||
        out_view->hdr.num_experts != num_experts ||
        out_view->hdr.num_layers < eff_layers) {
        fprintf(stderr, "scar-qw4-convert: --calib-stats geometry mismatch (got L=%u D=%u E=%u, need L>=%u D=%u E=%u)\n",
                out_view->hdr.num_layers, out_view->hdr.d_model, out_view->hdr.num_experts,
                eff_layers, d_model, num_experts);
        scar_mmap_close(out_mm);
        return -1;
    }
    return 0;
}

static const uint8_t* qw4_find_validated_raw_in_view(
    const ScarQw4View* qv,
    uint32_t layer_idx,
    uint32_t sub_id,
    uint32_t exp_kind,
    uint32_t exp_rows,
    uint32_t exp_cols
) {
    ScarQw4TensorDescV1 td;
    if (scar_qw4_view_find_tensor(qv, scar_qw4_make_tensor_id(layer_idx, sub_id), &td) != 0) return NULL;
    if (td.kind != exp_kind || td.rows != exp_rows || td.cols != exp_cols ||
        !scar_u64_fits_size_t(td.byte_len) || td.byte_offset > (uint64_t)qv->byte_len ||
        td.byte_len > (uint64_t)qv->byte_len - td.byte_offset) {
        return NULL;
    }
    const uint8_t* ptr = qv->base_ptr + (size_t)td.byte_offset;
    if (scar_crc32_compute(ptr, (size_t)td.byte_len, 0u) != td.tensor_crc32) return NULL;
    if (scar_qw4_validate_raw_tensor_bytes(ptr, (size_t)td.byte_len, td.rows, td.cols, td.kind) != 0) return NULL;
    return ptr;
}

/* Law-1 strict descriptor contract validator for --from-qw4 transcoding:
 * rejects forged tensor_id, unknown sub_id, root-vs-layer scope violations,
 * non-zero aux0 on non-MoE tensors, wrong ScarQw4TensorKind, or mismatched (D, V, E) shapes. */
static int qw4_validate_transcode_tensor_desc(
    const ScarQw4HeaderV1* hdr,
    uint32_t eff_layers,
    const ScarQw4TensorDescV1* td
) {
    if (hdr == NULL || td == NULL || td->rows == 0u || td->cols == 0u) return -1;
    uint32_t exp_tid = scar_qw4_make_tensor_id(td->layer_idx, td->sub_id);
    if (exp_tid == 0u || td->tensor_id != exp_tid) return -1;
    const uint32_t D = hdr->d_model;
    const uint32_t V = hdr->vocab_size;
    const uint32_t E = hdr->num_experts;

    if (td->layer_idx == 0xFFFFFFFFu) {
        if (td->aux0 != 0u) return -1;
        switch (td->sub_id) {
            case SCAR_QW4_SUB_EMBED_TOKENS:
            case SCAR_QW4_SUB_LM_HEAD:
                return ((td->kind == SCAR_QW4_TKIND_SC2D_BLOB ||
                         (td->kind == SCAR_QW4_TKIND_RAW_FP16 && scar_qw4_sub_allows_raw_f16_mat(td->sub_id))) &&
                        td->rows == V && td->cols == D) ? 0 : -1;
            case SCAR_QW4_SUB_FINAL_NORM:
                return (td->kind == SCAR_QW4_TKIND_RAW_FP32 && td->rows == D && td->cols == 1u) ? 0 : -1;
            case SCAR_QW4_SUB_FINAL_HC_NORM:
                return (td->kind == SCAR_QW4_TKIND_RAW_FP32 && td->rows == 4u * D && td->cols == 1u) ? 0 : -1;
            case SCAR_QW4_SUB_FINAL_HC_DOWN:
                return ((td->kind == SCAR_QW4_TKIND_SC2D_BLOB || td->kind == SCAR_QW4_TKIND_RAW_FP16) &&
                        td->cols == 4u * D) ? 0 : -1;
            case SCAR_QW4_SUB_FINAL_HC_UP:
                return ((td->kind == SCAR_QW4_TKIND_SC2D_BLOB || td->kind == SCAR_QW4_TKIND_RAW_FP16) &&
                        td->rows == 4u * D) ? 0 : -1;
            default:
                return -1;
        }
    }

    if (td->layer_idx >= eff_layers) return -1;
    if (td->sub_id == SCAR_QW4_SUB_MOE_SLAB) {
        return (td->kind == SCAR_QW4_TKIND_LAYER_MOE_SLAB &&
                E > 0u && E <= SCAR_QW4_MAX_EXPERTS &&
                td->rows == E && td->aux0 <= 1u) ? 0 : -1;
    }
    if (td->aux0 != 0u) return -1;
    switch (td->sub_id) {
        case SCAR_QW4_SUB_INPUT_NORM:
        case SCAR_QW4_SUB_POST_ATTN_NORM:
            return (td->kind == SCAR_QW4_TKIND_RAW_FP32 && td->rows == D && td->cols == 1u) ? 0 : -1;
        case SCAR_QW4_SUB_HC_ATTN_NORM:
        case SCAR_QW4_SUB_HC_MLP_NORM:
            return (td->kind == SCAR_QW4_TKIND_RAW_FP32 && td->rows == 4u * D && td->cols == 1u) ? 0 : -1;
        case SCAR_QW4_SUB_HC_ATTN_DOWN:
        case SCAR_QW4_SUB_HC_MLP_DOWN:
            return ((td->kind == SCAR_QW4_TKIND_SC2D_BLOB || td->kind == SCAR_QW4_TKIND_RAW_FP16) &&
                    td->cols == 4u * D) ? 0 : -1;
        case SCAR_QW4_SUB_HC_ATTN_UP:
        case SCAR_QW4_SUB_HC_MLP_UP:
            return ((td->kind == SCAR_QW4_TKIND_SC2D_BLOB || td->kind == SCAR_QW4_TKIND_RAW_FP16) &&
                    td->rows == 4u * D) ? 0 : -1;
        case SCAR_QW4_SUB_HC_ATTN_INJECT:
        case SCAR_QW4_SUB_HC_MLP_INJECT:
            return (td->kind == SCAR_QW4_TKIND_RAW_FP16 && td->rows == 4u && td->cols == 4u * D) ? 0 : -1;
        case SCAR_QW4_SUB_DN_IN_QKV:
        case SCAR_QW4_SUB_DN_IN_Z:
        case SCAR_QW4_SUB_QSA_Q_PROJ:
        case SCAR_QW4_SUB_DN_IN_A:
        case SCAR_QW4_SUB_DN_IN_B:
        case SCAR_QW4_SUB_QSA_K_PROJ:
        case SCAR_QW4_SUB_QSA_V_PROJ:
            return ((td->kind == SCAR_QW4_TKIND_SC2D_BLOB ||
                     (td->kind == SCAR_QW4_TKIND_RAW_FP16 && scar_qw4_sub_allows_raw_f16_mat(td->sub_id))) &&
                    td->cols == D) ? 0 : -1;
        case SCAR_QW4_SUB_DN_OUT_PROJ:
        case SCAR_QW4_SUB_QSA_O_PROJ:
        case SCAR_QW4_SUB_PLE_VALUE_PROJ:
            return (td->kind == SCAR_QW4_TKIND_SC2D_BLOB && td->rows == D) ? 0 : -1;
        case SCAR_QW4_SUB_PLE_KEY_PROJ:
            return (td->kind == SCAR_QW4_TKIND_SC2D_BLOB) ? 0 : -1;
        case SCAR_QW4_SUB_DN_CONV1D:
        case SCAR_QW4_SUB_PLE_CONV1D:
            return (td->kind == SCAR_QW4_TKIND_RAW_FP16) ? 0 : -1;
        case SCAR_QW4_SUB_DN_A_LOG:
        case SCAR_QW4_SUB_DN_DT_BIAS:
        case SCAR_QW4_SUB_DN_NORM:
        case SCAR_QW4_SUB_QSA_Q_NORM:
        case SCAR_QW4_SUB_QSA_K_NORM:
        case SCAR_QW4_SUB_PLE_NORM_KEY:
        case SCAR_QW4_SUB_PLE_NORM_QUERY:
        case SCAR_QW4_SUB_PLE_NORM_CONV:
            return (td->kind == SCAR_QW4_TKIND_RAW_FP32 && td->cols == 1u) ? 0 : -1;
        case SCAR_QW4_SUB_MOE_GATE:
            return (td->kind == SCAR_QW4_TKIND_RAW_FP16 && E > 0u && td->rows == E && td->cols == D) ? 0 : -1;
        case SCAR_QW4_SUB_MOE_SHARED_GATE:
            return (td->kind == SCAR_QW4_TKIND_RAW_FP16 &&
                    ((td->rows == 1u && td->cols == D) || (td->rows == D && td->cols == 1u))) ? 0 : -1;
        case SCAR_QW4_SUB_PLE_MULTIPLIERS:
        case SCAR_QW4_SUB_PLE_HEAD_OFFSETS:
        case SCAR_QW4_SUB_PLE_HEAD_VOCABS:
            return (td->kind == SCAR_QW4_TKIND_RAW_I64 && td->cols == 1u && td->rows <= SCAR_QW4_MAX_DIM) ? 0 : -1;
        default:
            return -1;
    }
}

static int qw4_validate_v1_convert_policy(const Qw4ConvertOpts* opts, int has_expert_codec) {
    if (opts == NULL) return -1;
    if (scar_core_v1_enabled() != scar_runtime_v1_enabled()) {
        fprintf(stderr, "scar-qw4-convert: SCAR_ENABLE_V1 mismatch between binary (%d) and libscar_core (%d).\n",
                scar_core_v1_enabled(), scar_runtime_v1_enabled());
        return -1;
    }
    if (!scar_runtime_v1_enabled()) {
        if (opts->profile == QW4_PROF_HQ) {
            fprintf(stderr, "scar-qw4-convert: --profile hq (legacy v1 D4_VQ4) is disabled in SCAR_ENABLE_V1=0 build "
                            "(rebuild with `make -C native SCAR_ENABLE_V1=1 poc`).\n");
            return -1;
        }
        if (opts->profile == QW4_PROF_COMPACT && opts->has_moe_hot_d4 && opts->moe_hot_d4 > 0u) {
            fprintf(stderr, "scar-qw4-convert: --moe-hot-d4 > 0 (legacy v1 D4_VQ4) is disabled in SCAR_ENABLE_V1=0 build "
                            "(use --moe-hot-d4 0 or rebuild with `make -C native SCAR_ENABLE_V1=1 poc`).\n");
            return -1;
        }
        if (opts->profile == QW4_PROF_APEX && (has_expert_codec || opts->expert_codec != 0u)) {
            const uint32_t eff_cm = qw4_resolve_apex_expert_codec(opts->expert_codec);
            if (!scar_core_qw4_codec_enabled(eff_cm)) {
                fprintf(stderr, "scar-qw4-convert: legacy v1 --expert-codec (codec_mode=%u) is disabled in SCAR_ENABLE_V1=0 build "
                                "(use triple-e8|joint-race4-e8|e8h-12b|e8h-14b-pure|int4, or rebuild with `make -C native SCAR_ENABLE_V1=1 poc`).\n",
                        eff_cm);
                return -1;
            }
        }
    }
    return 0;
}

static int qw4_transcode_from_qw4(const Qw4ConvertOpts* opts) {
    if (opts == NULL || opts->from_qw4 == NULL || opts->out_model == NULL) return -1;
    if (qw4_validate_v1_convert_policy(opts, opts->expert_codec != 0u) != 0) return -1;
    if (opts->out_engram != NULL || opts->out_bpe != NULL) {
        fprintf(stderr, "scar-qw4-convert: --from-qw4 transcodes SCARQW41 only (omit --out-engram / --out-bpe)\n");
        return -1;
    }
    if (scar_cli_check_output_regular_or_enoent("scar-qw4-convert:", "--out-model", opts->out_model) != 0) {
        return -1;
    }
    const char* out_names[1] = { "--out-model" };
    const char* out_paths[1] = { opts->out_model };
    const char* in_names[2];
    const char* in_paths[2];
    size_t n_in = 0u;
    in_names[n_in] = "--from-qw4"; in_paths[n_in] = opts->from_qw4; n_in++;
    if (opts->calib_stats != NULL) {
        in_names[n_in] = "--calib-stats"; in_paths[n_in] = opts->calib_stats; n_in++;
    }
    if (scar_cli_check_path_aliasing("scar-qw4-convert:", out_names, out_paths, 1u, in_names, in_paths, n_in) != 0) {
        return -1;
    }

    ScarMmapView src_mm = SCAR_MMAP_VIEW_INIT;
    ScarMmapView cal_mm = SCAR_MMAP_VIEW_INIT;
    ScarQw4View src_qv;
    ScarQw4CalibView cal_view;
    int has_cal = 0;
    if (scar_mmap_open(opts->from_qw4, 0, &src_mm) != 0) {
        fprintf(stderr, "scar-qw4-convert: failed to mmap --from-qw4 '%s'\n", opts->from_qw4);
        return -1;
    }
    if (scar_qw4_view_bind((const uint8_t*)src_mm.base_ptr, src_mm.byte_len, opts->verify_crc, &src_qv) != 0) {
        fprintf(stderr, "scar-qw4-convert: Law-1 bind failed on --from-qw4 '%s'\n", opts->from_qw4);
        scar_mmap_close(&src_mm);
        return -1;
    }
    const uint32_t D = src_qv.hdr.d_model;
    const uint32_t E = src_qv.hdr.num_experts;
    const uint32_t eff_layers = (opts->max_layers > 0u && opts->max_layers < src_qv.hdr.num_layers)
        ? opts->max_layers : src_qv.hdr.num_layers;
    if (opts->calib_stats != NULL) {
        if (qw4_open_calib_stats_checked(opts->calib_stats, eff_layers, D, E, &cal_mm, &cal_view) != 0) {
            scar_mmap_close(&src_mm);
            return -1;
        }
        has_cal = 1;
    }

    uint32_t out_flags = src_qv.hdr.flags;
    if (eff_layers < src_qv.hdr.num_layers) {
        int kept_qsa = 0, kept_ple = 0;
        for (uint32_t di = 0u; di < src_qv.hdr.num_descriptors; ++di) {
            ScarQw4TensorDescV1 td;
            if (scar_qw4_view_get_desc(&src_qv, di, &td) != 0) {
                if (has_cal) scar_mmap_close(&cal_mm);
                scar_mmap_close(&src_mm);
                return -1;
            }
            if (td.layer_idx != 0xFFFFFFFFu && td.layer_idx >= eff_layers) continue;
            if (td.sub_id == SCAR_QW4_SUB_QSA_Q_PROJ) kept_qsa = 1;
            if (td.sub_id >= SCAR_QW4_SUB_PLE_KEY_PROJ && td.sub_id <= SCAR_QW4_SUB_PLE_HEAD_VOCABS) kept_ple = 1;
        }
        if (!kept_qsa) out_flags &= ~SCAR_QW4_FLAG_HAS_SCACHE_10;
        if (!kept_ple) out_flags &= ~SCAR_QW4_FLAG_HAS_ENGRAM_EXT;
    }

    ScarQw4StreamWriter qw4_w;
    memset(&qw4_w, 0, sizeof(qw4_w));
    qw4_w.fd = -1;
    if (scar_qw4_writer_begin(&qw4_w, opts->out_model, out_flags, D, eff_layers,
                              src_qv.hdr.vocab_size, E, src_qv.hdr.moe_top_k,
                              src_qv.hdr.num_descriptors) != 0) {
        fprintf(stderr, "scar-qw4-convert: failed to begin SCARQW41 writer at '%s'\n", opts->out_model);
        if (has_cal) scar_mmap_close(&cal_mm);
        scar_mmap_close(&src_mm);
        return -1;
    }

    int rc = -1;
    uint32_t copied_cnt = 0u, reencoded_cnt = 0u, slab_cnt = 0u;

    for (uint32_t di = 0u; di < src_qv.hdr.num_descriptors; ++di) {
        ScarQw4TensorDescV1 td;
        if (scar_qw4_view_get_desc(&src_qv, di, &td) != 0) goto fail;
        if (td.layer_idx != 0xFFFFFFFFu && td.layer_idx >= eff_layers) continue;
        if (qw4_validate_transcode_tensor_desc(&src_qv.hdr, eff_layers, &td) != 0) {
            fprintf(stderr, "scar-qw4-convert: invalid descriptor %u (tid=0x%08x layer=%u sub=%u kind=%u rows=%u cols=%u aux0=%u)\n",
                    di, td.tensor_id, td.layer_idx, td.sub_id, td.kind, td.rows, td.cols, td.aux0);
            goto fail;
        }
        if (!scar_u64_fits_size_t(td.byte_len) ||
            td.byte_offset > (uint64_t)src_qv.byte_len ||
            td.byte_len > (uint64_t)src_qv.byte_len - td.byte_offset) {
            goto fail;
        }
        const uint8_t* t_ptr = src_qv.base_ptr + (size_t)td.byte_offset;
        const size_t   t_len = (size_t)td.byte_len;
        /* Always verify per-tensor CRC32 & Law-1 invariants on stream (zero CRC laundering under --no-verify-crc!) */
        if (scar_crc32_compute(t_ptr, t_len, 0u) != td.tensor_crc32) {
            fprintf(stderr, "scar-qw4-convert: tensor CRC32 mismatch on descriptor %u (layer=%u sub=%u)\n",
                    di, td.layer_idx, td.sub_id);
            goto fail;
        }

        if (td.kind == SCAR_QW4_TKIND_LAYER_MOE_SLAB) {
            if (td.sub_id != SCAR_QW4_SUB_MOE_SLAB || td.layer_idx >= eff_layers || E == 0u || E > SCAR_QW4_MAX_EXPERTS) goto fail;
            ScarMoeSlabHeaderV1 shdr;
            if (scar_qw4_validate_moe_slab(t_ptr, t_len, &shdr) != 0 ||
                shdr.num_experts != E || shdr.has_shared != td.aux0) {
                goto fail;
            }
            const int has_sh = (shdr.has_shared != 0u) ? 1 : 0;
            const uint32_t exp_entries = E * 2u + (has_sh ? 3u : 0u);
            if (shdr.num_entries != exp_entries) goto fail;

            ScarMoeExpertEntry* gu_ents = (ScarMoeExpertEntry*)calloc((size_t)E, sizeof(ScarMoeExpertEntry));
            ScarMoeExpertEntry* dn_ents = (ScarMoeExpertEntry*)calloc((size_t)E, sizeof(ScarMoeExpertEntry));
            uint8_t* seen_gu = (uint8_t*)calloc((size_t)E, 1u);
            uint8_t* seen_dn = (uint8_t*)calloc((size_t)E, 1u);
            ScarMoeExpertEntry sh_ents[3];
            uint8_t seen_sh[3] = {0u, 0u, 0u};
            memset(sh_ents, 0, sizeof(sh_ents));
            if (!gu_ents || !dn_ents || !seen_gu || !seen_dn) {
                free(gu_ents); free(dn_ents); free(seen_gu); free(seen_dn);
                goto fail;
            }
            int ent_ok = 1;
            const uint8_t* etbl = t_ptr + shdr.entries_offset;
            for (uint32_t ei = 0u; ei < shdr.num_entries; ++ei) {
                ScarMoeExpertEntry ent;
                memcpy(&ent, etbl + (size_t)ei * sizeof(ent), sizeof(ent));
                if (ent.proj_kind == 0u && ent.expert_id < E && !seen_gu[ent.expert_id]) {
                    seen_gu[ent.expert_id] = 1u; gu_ents[ent.expert_id] = ent;
                } else if (ent.proj_kind == 1u && ent.expert_id < E && !seen_dn[ent.expert_id]) {
                    seen_dn[ent.expert_id] = 1u; dn_ents[ent.expert_id] = ent;
                } else if (has_sh && ent.proj_kind >= 2u && ent.proj_kind <= 4u &&
                           ent.expert_id == E && !seen_sh[ent.proj_kind - 2u]) {
                    seen_sh[ent.proj_kind - 2u] = 1u; sh_ents[ent.proj_kind - 2u] = ent;
                } else {
                    ent_ok = 0; break;
                }
            }
            for (uint32_t e = 0u; e < E && ent_ok; ++e) {
                if (!seen_gu[e] || !seen_dn[e]) ent_ok = 0;
            }
            if (has_sh && (!seen_sh[0] || !seen_sh[1] || !seen_sh[2])) ent_ok = 0;
            free(seen_gu); free(seen_dn);
            if (!ent_ok) { free(gu_ents); free(dn_ents); goto fail; }

            ScarBlockViewV6 bv0_gu, bv0_dn;
            uint32_t moe_inter_tr = 0u;
            if (scar_block_view_v6_bind(t_ptr + gu_ents[0].rel_offset, gu_ents[0].byte_len, 1, &bv0_gu) != 0 ||
                scar_block_view_v6_bind(t_ptr + dn_ents[0].rel_offset, dn_ents[0].byte_len, 1, &bv0_dn) != 0 ||
                scar_qw4_validate_routed_expert_proj_dims(0u, bv0_gu.rows, bv0_gu.cols, D, &moe_inter_tr) != 0 ||
                scar_qw4_validate_routed_expert_proj_dims(1u, bv0_dn.rows, bv0_dn.cols, D, &moe_inter_tr) != 0) {
                free(gu_ents); free(dn_ents); goto fail;
            }
            const uint32_t gu_r = bv0_gu.rows, gu_c = D, dn_r = D, dn_c = bv0_dn.cols;
            size_t gu_n = 0u, dn_n = 0u;
            if (scar_checked_mul_sz((size_t)gu_r, (size_t)gu_c, &gu_n) != 0 ||
                scar_checked_mul_sz((size_t)dn_r, (size_t)dn_c, &dn_n) != 0) {
                free(gu_ents); free(dn_ents); goto fail;
            }

            const int use_moe_cal = qw4_prof_uses_moe_calib(opts->profile, has_cal);
            ScarMoeSlabEntryInput* out_ents = (ScarMoeSlabEntryInput*)calloc(exp_entries, sizeof(ScarMoeSlabEntryInput));
            uint8_t** owned_blobs = (uint8_t**)calloc(exp_entries, sizeof(uint8_t*));
            float* gu_col_rms = use_moe_cal ? (float*)calloc((size_t)D, sizeof(float)) : NULL;
            uint8_t* hot_d4_mask = (opts->profile == QW4_PROF_COMPACT) ? (uint8_t*)calloc((size_t)E, 1u) : NULL;
            if (!out_ents || !owned_blobs ||
                (use_moe_cal && !gu_col_rms) || (opts->profile == QW4_PROF_COMPACT && !hot_d4_mask)) {
                free(gu_ents); free(dn_ents); free(out_ents); free(owned_blobs); free(gu_col_rms); free(hot_d4_mask);
                goto fail;
            }

            if (use_moe_cal) {
                const uint32_t k_hot = qw4_resolve_hot_d4_count(opts->profile, E, opts->has_moe_hot_d4, opts->moe_hot_d4);
                const int has_emp_gu = has_cal ? qw4_calib_layer_has_emp_gu(&cal_view, td.layer_idx, D) : 0;
                const uint8_t* pa_ptr  = (!has_emp_gu) ? qw4_find_validated_raw_in_view(&src_qv, td.layer_idx, SCAR_QW4_SUB_POST_ATTN_NORM, SCAR_QW4_TKIND_RAW_FP32, D, 1u) : NULL;
                const uint8_t* hcm_ptr = (!has_emp_gu && pa_ptr == NULL) ? qw4_find_validated_raw_in_view(&src_qv, td.layer_idx, SCAR_QW4_SUB_HC_MLP_NORM, SCAR_QW4_TKIND_RAW_FP32, 4u * D, 1u) : NULL;
                const uint8_t* mg_ptr  = (k_hot > 0u && k_hot < E) ? qw4_find_validated_raw_in_view(&src_qv, td.layer_idx, SCAR_QW4_SUB_MOE_GATE, SCAR_QW4_TKIND_RAW_FP16, E, D) : NULL;
                if (qw4_prepare_layer_moe_calib(
                        td.layer_idx, D, E, shdr.top_k, k_hot, has_cal ? &cal_view : NULL,
                        pa_ptr, hcm_ptr, mg_ptr, gu_col_rms, hot_d4_mask) != 0) {
                    free(gu_ents); free(dn_ents); free(out_ents); free(owned_blobs); free(gu_col_rms); free(hot_d4_mask);
                    goto fail;
                }
            }

            Qw4ExpertParallelCtx pctx;
            memset(&pctx, 0, sizeof(pctx));
            pctx.E                 = E;
            pctx.gu_r              = gu_r;
            pctx.gu_c              = gu_c;
            pctx.dn_r              = dn_r;
            pctx.dn_c              = dn_c;
            pctx.gu_n              = gu_n;
            pctx.dn_n              = dn_n;
            pctx.prof              = opts->profile;
            pctx.apex_expert_codec = opts->expert_codec;
            pctx.gu_col_rms        = gu_col_rms;
            pctx.hot_d4_mask       = hot_d4_mask;
            pctx.src_slab_ptr = t_ptr;
            pctx.src_gu_ents  = gu_ents;
            pctx.src_dn_ents  = dn_ents;
            pctx.entries      = out_ents;
            pctx.owned_blobs  = owned_blobs;
            atomic_init(&pctx.err_flag, 0);

            scar_parallel_chunks_run((size_t)E, 2u, qw4_encode_routed_expert_worker, &pctx);
            free(gu_ents);
            free(dn_ents);
            free(gu_col_rms);
            free(hot_d4_mask);

            int slab_ok = (atomic_load_explicit(&pctx.err_flag, memory_order_relaxed) == 0) ? 1 : 0;
            uint32_t out_k = E * 2u;
            if (slab_ok && has_sh) {
                uint32_t sh_inter = 0u;
                for (uint32_t s = 0u; s < 3u; ++s) {
                    const uint8_t* s_ptr = t_ptr + sh_ents[s].rel_offset;
                    const size_t   s_len = (size_t)sh_ents[s].byte_len;
                    ScarBlockViewV6 sbv;
                    /* Uniform offline v1->v2/v3 source validation via libscar_codec (matches routed/dense/head slots);
                     * output copy-through & re-encoding remain strictly gated by scar_core_qw4_codec_enabled(). */
                    if (scar_qw4_validate_shared_expert_blob_ex(s_ptr, s_len, 2u + s, D, 1, 1, &sh_inter, &sbv, NULL) != 0) {
                        slab_ok = 0; break;
                    }
                    uint32_t exp_sr = (s < 2u) ? sh_inter : D;
                    uint32_t exp_sc = (s < 2u) ? D : sh_inter;
                    ScarSci2DExtConfig scfg = qw4_make_sc2d_cfg(opts->profile, QW4_SC2D_ROLE_SHARED_EXPERT, exp_sr, exp_sc);
                    if (qw4_sc2d_blob_matches_cfg(s_ptr, s_len, exp_sr, exp_sc, &scfg)) {
                        out_ents[out_k++] = (ScarMoeSlabEntryInput){ E, 2u + s, s_ptr, sh_ents[s].byte_len };
                    } else {
                        size_t sn = 0u;
                        if (scar_checked_mul_sz((size_t)exp_sr, (size_t)exp_sc, &sn) != 0) { slab_ok = 0; break; }
                        float* sf32 = (float*)malloc(sn * sizeof(float));
                        uint8_t* sblob = NULL; size_t sblen = 0u;
                        if (sf32 == NULL ||
                            scar_sci2d_decode_from_buf(s_ptr, s_len, NULL, sf32, sn, NULL, NULL) != sn ||
                            qw4_encode_f32_to_sc2d_alloc(sf32, exp_sr, exp_sc, &scfg, &sblob, &sblen) != 0 ||
                            sblen > UINT32_MAX) {
                            free(sf32); free(sblob); slab_ok = 0; break;
                        }
                        free(sf32);
                        owned_blobs[out_k] = sblob;
                        out_ents[out_k++] = (ScarMoeSlabEntryInput){ E, 2u + s, sblob, (uint32_t)sblen };
                    }
                }
            }

            if (slab_ok && qw4_pack_and_append_moe_slab(&qw4_w, td.layer_idx, E, (uint32_t)has_sh, shdr.top_k, out_ents, out_k) != 0) {
                slab_ok = 0;
            }
            for (uint32_t i = 0u; i < exp_entries; ++i) free(owned_blobs[i]);
            free(owned_blobs);
            free(out_ents);
            if (!slab_ok) goto fail;
            slab_cnt++;
            continue;
        }

        Qw4Sc2dRole role = QW4_SC2D_ROLE_DENSE;
        const int is_sc2d_sub = (qw4_sub_to_sc2d_role(td.sub_id, &role) == 0) ? 1 : 0;
        if (!is_sc2d_sub) {
            if (scar_qw4_validate_raw_tensor_bytes(t_ptr, t_len, td.rows, td.cols, td.kind) != 0 ||
                scar_qw4_writer_append_tensor(&qw4_w, td.tensor_id, td.layer_idx, td.kind, td.sub_id,
                                              td.rows, td.cols, 0u, t_ptr, td.byte_len) != 0) {
                goto fail;
            }
            copied_cnt++;
            continue;
        }

        /* SC2D-role tensor (including dual RAW_FP16-eligible DN_IN_A/B, QSA_K/V, EMBED_TOKENS, LM_HEAD & HC down/up) */
        const int want_raw_f16 = qw4_should_promote_raw_f16(opts->profile, td.sub_id, opts->hc_int4);
        if (want_raw_f16) {
            if (td.kind == SCAR_QW4_TKIND_RAW_FP16) {
                if (scar_qw4_validate_raw_tensor_bytes(t_ptr, t_len, td.rows, td.cols, td.kind) != 0 ||
                    scar_qw4_writer_append_tensor(&qw4_w, td.tensor_id, td.layer_idx, SCAR_QW4_TKIND_RAW_FP16,
                                                  td.sub_id, td.rows, td.cols, 0u, t_ptr, td.byte_len) != 0) {
                    goto fail;
                }
                copied_cnt++;
            } else if (td.kind == SCAR_QW4_TKIND_SC2D_BLOB) {
                size_t numel = 0u, f32_b = 0u, f16_b = 0u;
                if (scar_checked_mul_sz((size_t)td.rows, (size_t)td.cols, &numel) != 0 ||
                    scar_checked_mul_sz(numel, sizeof(float), &f32_b) != 0 ||
                    scar_checked_mul_sz(numel, 2u, &f16_b) != 0) goto fail;
                float* f32 = (float*)malloc(f32_b);
                uint8_t* f16 = (uint8_t*)malloc(f16_b);
                uint32_t dr = 0u, dc = 0u;
                int ok_c = (f32 != NULL && f16 != NULL &&
                            scar_sci2d_decode_from_buf(t_ptr, t_len, NULL, f32, numel, &dr, &dc) == numel &&
                            dr == td.rows && dc == td.cols) ? 1 : 0;
                if (ok_c) {
                    scar_pack_f32_to_le16_finite_bytes(f32, numel, f16);
                    if (scar_qw4_writer_append_tensor(&qw4_w, td.tensor_id, td.layer_idx, SCAR_QW4_TKIND_RAW_FP16,
                                                      td.sub_id, td.rows, td.cols, 0u, f16, (uint64_t)f16_b) != 0) {
                        ok_c = 0;
                    }
                }
                free(f32); free(f16);
                if (!ok_c) goto fail;
                reencoded_cnt++;
            } else {
                goto fail;
            }
        } else {
            ScarSci2DExtConfig scfg = qw4_make_sc2d_cfg(opts->profile, role, td.rows, td.cols);
            if (td.kind == SCAR_QW4_TKIND_SC2D_BLOB &&
                qw4_sc2d_blob_matches_cfg(t_ptr, t_len, td.rows, td.cols, &scfg)) {
                if (scar_qw4_writer_append_tensor(&qw4_w, td.tensor_id, td.layer_idx, SCAR_QW4_TKIND_SC2D_BLOB,
                                                  td.sub_id, td.rows, td.cols, 0u, t_ptr, td.byte_len) != 0) {
                    goto fail;
                }
                copied_cnt++;
            } else {
                size_t numel = 0u, f32_b = 0u;
                if (scar_checked_mul_sz((size_t)td.rows, (size_t)td.cols, &numel) != 0 ||
                    scar_checked_mul_sz(numel, sizeof(float), &f32_b) != 0) goto fail;
                float* f32 = (float*)malloc(f32_b);
                if (f32 == NULL) goto fail;
                int dec_ok = 0;
                if (td.kind == SCAR_QW4_TKIND_SC2D_BLOB) {
                    uint32_t dr = 0u, dc = 0u;
                    dec_ok = (scar_sci2d_decode_from_buf(t_ptr, t_len, NULL, f32, numel, &dr, &dc) == numel &&
                              dr == td.rows && dc == td.cols) ? 1 : 0;
                } else if (td.kind == SCAR_QW4_TKIND_RAW_FP16 && scar_qw4_sub_allows_raw_f16_mat(td.sub_id)) {
                    if (scar_qw4_validate_raw_tensor_bytes(t_ptr, t_len, td.rows, td.cols, td.kind) == 0) {
                        scar_unpack_le16_to_f32(t_ptr, numel, f32);
                        dec_ok = 1;
                    }
                }
                uint8_t* blob = NULL; size_t blen = 0u;
                if (!dec_ok || qw4_encode_f32_to_sc2d_alloc(f32, td.rows, td.cols, &scfg, &blob, &blen) != 0 ||
                    scar_qw4_writer_append_tensor(&qw4_w, td.tensor_id, td.layer_idx, SCAR_QW4_TKIND_SC2D_BLOB,
                                                  td.sub_id, td.rows, td.cols, 0u, blob, (uint64_t)blen) != 0) {
                    free(f32); free(blob);
                    goto fail;
                }
                free(f32); free(blob);
                reencoded_cnt++;
            }
        }
    }

    if (scar_qw4_writer_commit(&qw4_w) != 0) goto fail;
    printf("[scar-qw4-convert] OK (from-qw4): layers=%u d_model=%u vocab=%u experts=%u copied=%u reencoded=%u slabs=%u calib=%s -> %s\n",
           eff_layers, D, src_qv.hdr.vocab_size, E, copied_cnt, reencoded_cnt, slab_cnt,
           !qw4_prof_uses_moe_calib(opts->profile, has_cal)
               ? "none" : (has_cal ? "empirical" : "analytical"),
           opts->out_model);
    rc = 0;
    goto done;

fail:
    scar_qw4_writer_abort(&qw4_w);
done:
    if (has_cal) scar_mmap_close(&cal_mm);
    scar_mmap_close(&src_mm);
    return rc;
}

static int qw4_convert_model(const Qw4ConvertOpts* opts) {
    if (opts == NULL || opts->model_dir == NULL || opts->out_model == NULL) return -1;
    if (qw4_validate_v1_convert_policy(opts, opts->expert_codec != 0u) != 0) return -1;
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
    const char* in_names[2];
    const char* in_paths[2];
    size_t n_in = 0u;
    in_names[n_in] = "--model-dir"; in_paths[n_in] = opts->model_dir; n_in++;
    if (opts->calib_stats != NULL) {
        in_names[n_in] = "--calib-stats"; in_paths[n_in] = opts->calib_stats; n_in++;
    }
    if (scar_cli_check_output_regular_or_enoent("scar-qw4-convert:", "--out-model", opts->out_model) != 0) return -1;
    if (opts->out_engram != NULL &&
        scar_cli_check_output_regular_or_enoent("scar-qw4-convert:", "--out-engram", opts->out_engram) != 0) return -1;
    if (opts->out_bpe != NULL &&
        scar_cli_check_output_regular_or_enoent("scar-qw4-convert:", "--out-bpe", opts->out_bpe) != 0) return -1;
    if (scar_cli_check_path_aliasing("scar-qw4-convert:", out_names, out_paths, n_out, in_names, in_paths, n_in) != 0) {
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

    ScarMmapView cal_mm = SCAR_MMAP_VIEW_INIT;
    ScarQw4CalibView cal_view;
    int has_cal = 0;
    if (opts->calib_stats != NULL) {
        if (qw4_open_calib_stats_checked(opts->calib_stats, eff_layers, mcfg.d_model, mcfg.num_experts, &cal_mm, &cal_view) != 0) {
            return -1;
        }
        has_cal = 1;
    }

    Qw4WeightIndex widx;
    if (qw4_load_weight_index(opts->model_dir, &widx) != 0) {
        if (has_cal) scar_mmap_close(&cal_mm);
        return -1;
    }

    /* 3. Classify every tensor in index (fail closed on unknown/FP8!) */
    Qw4Classified* cls_arr = (Qw4Classified*)calloc(widx.count, sizeof(Qw4Classified));
    Qw4LayerMoeRefs* moe_refs = (Qw4LayerMoeRefs*)calloc(eff_layers, sizeof(Qw4LayerMoeRefs));
    int* ple_shard_idx = (int*)malloc(QW4_MAX_PLE_SHARDS * sizeof(int));
    if (cls_arr == NULL || moe_refs == NULL || ple_shard_idx == NULL) {
        free(cls_arr); free(moe_refs); free(ple_shard_idx); qw4_index_free(&widx);
        if (has_cal) scar_mmap_close(&cal_mm);
        return -1;
    }
    for (uint32_t i = 0u; i < QW4_MAX_PLE_SHARDS; ++i) ple_shard_idx[i] = -1;
    for (uint32_t l = 0u; l < eff_layers; ++l) {
        moe_refs[l].idx_3d_gate_up = -1;
        moe_refs[l].idx_3d_down = -1;
        moe_refs[l].idx_shared[0] = moe_refs[l].idx_shared[1] = moe_refs[l].idx_shared[2] = -1;
        moe_refs[l].idx_post_attn_norm = -1;
        moe_refs[l].idx_hc_mlp_norm = -1;
        moe_refs[l].idx_moe_gate = -1;
        if (mcfg.num_experts > 0u) {
            moe_refs[l].idx_2d_gate_up = (int*)malloc(mcfg.num_experts * sizeof(int));
            moe_refs[l].idx_2d_down    = (int*)malloc(mcfg.num_experts * sizeof(int));
            if (moe_refs[l].idx_2d_gate_up == NULL || moe_refs[l].idx_2d_down == NULL) {
                for (uint32_t j = 0u; j <= l; ++j) {
                    free(moe_refs[j].idx_2d_gate_up);
                    free(moe_refs[j].idx_2d_down);
                }
                free(moe_refs); free(cls_arr); free(ple_shard_idx); qw4_index_free(&widx);
                if (has_cal) scar_mmap_close(&cal_mm);
                return -1;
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
        if (c->layer_idx < eff_layers) {
            if (c->sub_id == SCAR_QW4_SUB_POST_ATTN_NORM) moe_refs[c->layer_idx].idx_post_attn_norm = (int)i;
            else if (c->sub_id == SCAR_QW4_SUB_HC_MLP_NORM) moe_refs[c->layer_idx].idx_hc_mlp_norm = (int)i;
            else if (c->sub_id == SCAR_QW4_SUB_MOE_GATE) moe_refs[c->layer_idx].idx_moe_gate = (int)i;
        }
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
        uint8_t* jraw = NULL;
        if (scar_read_regular_file_bounded_ex(tok_path, 1u, QW4_MAX_TOKENIZER_BYTES, 0, &jraw, &jlen) != 0 || jraw == NULL) {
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
            if (qw4_append_raw_or_sc2d_entry(&qw4_w, &cache, &widx.entries[i], c, opts->profile, opts->hc_int4,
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
                if (qw4_append_raw_or_sc2d_entry(&qw4_w, &cache, &widx.entries[i], c, opts->profile, opts->hc_int4,
                                                 ple_mult, &has_ple_mult, ple_offs, &ple_nheads,
                                                 ple_vocabs, &ple_nvocabs) != 0) {
                    scar_qw4_writer_abort(&qw4_w);
                    qw4_cache_close(&cache);
                    free(bpe_buf);
                    goto cleanup;
                }
            }
        }
        if (qw4_build_and_append_layer_moe_slab(
                &qw4_w, &cache, &widx, l, &mcfg, &moe_refs[l], opts->profile, opts->expert_codec,
                has_cal ? &cal_view : NULL, opts->has_moe_hot_d4, opts->moe_hot_d4) != 0) {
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
                info->ndim != 2u || info->shape[0] == 0ULL || !scar_engram_row_dim_valid(info->shape[1])) {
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

        int eng_ms = (opts->profile == QW4_PROF_HQ || opts->profile == QW4_PROF_INT4 ||
                      opts->profile == QW4_PROF_COMPACT || opts->profile == QW4_PROF_APEX) ? 1 : 0;
        if (scar_engram_writer_begin(&eng_w, opts->out_engram, ple_row_dim, eng_ms,
                                     ple_nheads, mcfg.ple_ngram_size, total_ple_rows,
                                     ple_mult, ple_offs, ple_vocabs) != 0) {
            fprintf(stderr, "scar-qw4-convert: failed to begin SCARENG1 writer at '%s'\n", opts->out_engram);
            scar_qw4_writer_abort(&qw4_w); qw4_cache_close(&cache); free(bpe_buf);
            goto cleanup;
        }

        size_t chunk_bytes = 0u;
        if (scar_checked_mul3_sz((size_t)QW4_PLE_CHUNK_ROWS, (size_t)ple_row_dim, sizeof(float), &chunk_bytes) != 0) {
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
    if (has_cal) scar_mmap_close(&cal_mm);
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

    Qw4ConvertOpts opts = { tmp_dir, NULL, NULL, p_out_m, p_out_e, p_out_b, QW4_PROF_BALANCED, 0u, 0u, 0, 1, 0u, 0 };
    if (qw4_convert_model(&opts) != 0) {
        fprintf(stderr, "scar-qw4-convert --self-test: conversion failed\n");
        goto cleanup;
    }

    /* Re-open & strictly verify all 3 sealed containers with verify_crc = 1 */
    ScarMmapView mm_m = SCAR_MMAP_VIEW_INIT;
    ScarMmapView mm_e = SCAR_MMAP_VIEW_INIT;
    ScarMmapView mm_b = SCAR_MMAP_VIEW_INIT;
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
            qw4_should_promote_raw_f16(QW4_PROF_INT4,     SCAR_QW4_SUB_DN_IN_A, 0) != 1 ||
            qw4_should_promote_raw_f16(QW4_PROF_HQ,       SCAR_QW4_SUB_DN_IN_A, 0) != 0 ||
            qw4_should_promote_raw_f16(QW4_PROF_COMPACT,  SCAR_QW4_SUB_DN_IN_A, 0) != 1 ||
            qw4_should_promote_raw_f16(QW4_PROF_BALANCED, SCAR_QW4_SUB_DN_IN_A, 0) != 0 ||
            qw4_should_promote_raw_f16(QW4_PROF_BALANCED, SCAR_QW4_SUB_HC_ATTN_DOWN, 0) != 1 ||
            qw4_should_promote_raw_f16(QW4_PROF_BALANCED, SCAR_QW4_SUB_HC_ATTN_DOWN, 1) != 0 ||
            qw4_should_promote_raw_f16(QW4_PROF_APEX,     SCAR_QW4_SUB_FINAL_HC_UP,  0) != 1 ||
            qw4_should_promote_raw_f16(QW4_PROF_APEX,     SCAR_QW4_SUB_FINAL_HC_UP,  1) != 0) {
            fprintf(stderr, "scar-qw4-convert --self-test: QW4_PROF_INT4 config mismatch\n");
            ok = 0;
        }
    }
    if (ok) {
        unlink(p_out_m);
        unlink(p_out_e);
        Qw4ConvertOpts i4_opts = { tmp_dir, NULL, NULL, p_out_m, p_out_e, NULL, QW4_PROF_INT4, 0u, 0u, 0, 1, 0u, 0 };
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
                    scar_qw4_build_block_gemv_params(&bv4, &gp4) != 0 ||
                    gp4.codec_mode != SCAR_SCI2D_CODEC_INT4_BLK64) {
                    fprintf(stderr, "scar-qw4-convert --self-test: QW4_PROF_INT4 expert codec mismatch\n");
                    ok = 0;
                }
            }
            scar_mmap_close(&mm_m);
            scar_mmap_close(&mm_e);
        }
    }
    /* Wave 2J-4: Verify SCARQW4C calibration + --from-qw4 (INT4 -> COMPACT mixed Hot-D4 / Cold-E8-MS + 2-bit r=8) */
    char p_cal[640];
    p_cal[0] = '\0';
    if (ok) {
        char p_cmp[640];
        int ncal = snprintf(p_cal, sizeof(p_cal), "%s/scar_qw4_selftest_%ld.qw4cal", tmp_base, (long)getpid());
        int ncmp = snprintf(p_cmp, sizeof(p_cmp), "%s/scar_qw4_selftest_%ld.compact.qw4.scar", tmp_base, (long)getpid());
        if (ncal <= 0 || (size_t)ncal >= sizeof(p_cal) || ncmp <= 0 || (size_t)ncmp >= sizeof(p_cmp)) {
            p_cal[0] = '\0';
            ok = 0;
        } else {
            float cal_gu[2u * 128u];
            float cal_exp[2u * 4u] = { 0.10f, 3.50f, 0.20f, 1.80f,  0.0f, 0.0f, 0.0f, 0.0f };
            for (uint32_t i = 0u; i < 2u * 128u; ++i) {
                cal_gu[i] = 0.25f + 0.05f * (float)(i & 15u);
            }
            unlink(p_cal);
            unlink(p_cmp);
            if (scar_qw4_calib_write_file_atomic(p_cal, 2u, 128u, 4u, 32u, cal_gu, cal_exp) != 0) {
                fprintf(stderr, "scar-qw4-convert --self-test: SCARQW4C atomic write failed\n");
                ok = 0;
            } else {
#if SCAR_ENABLE_V1
                Qw4ConvertOpts tr_opts = { NULL, p_out_m, p_cal, p_cmp, NULL, NULL, QW4_PROF_COMPACT, 0u, 2u, 1, 1, 0u, 0 };
#else
                /* Under SCAR_ENABLE_V1=0, Hot-D4 (>0) must fail closed without creating output; pure calibrated E8-MS (hot=0) passes. */
                Qw4ConvertOpts bad_d4_opts = { NULL, p_out_m, p_cal, p_cmp, NULL, NULL, QW4_PROF_COMPACT, 0u, 2u, 1, 1, 0u, 0 };
                if (qw4_transcode_from_qw4(&bad_d4_opts) == 0 || !scar_file_is_absent_enoent(p_cmp)) {
                    fprintf(stderr, "scar-qw4-convert --self-test: V1=0 failed to reject --moe-hot-d4 2\n");
                    ok = 0;
                }
                Qw4ConvertOpts tr_opts = { NULL, p_out_m, p_cal, p_cmp, NULL, NULL, QW4_PROF_COMPACT, 0u, 0u, 1, 1, 0u, 0 };
#endif
                if (ok && (qw4_transcode_from_qw4(&tr_opts) != 0 || scar_mmap_open(p_cmp, 0, &mm_m) != 0)) {
                    fprintf(stderr, "scar-qw4-convert --self-test: --from-qw4 compact transcode failed\n");
                    ok = 0;
                } else if (ok) {
                    ScarQw4View qvc;
                    ScarQw4TensorDescV1 d_moec, d_lmc, d_dnac;
                    ScarMoeSlabHeaderV1 shc;
                    if (scar_qw4_view_bind((const uint8_t*)mm_m.base_ptr, mm_m.byte_len, 1, &qvc) != 0 ||
                        scar_qw4_view_find_tensor(&qvc, scar_qw4_make_tensor_id(0u, SCAR_QW4_SUB_MOE_SLAB), &d_moec) != 0 ||
                        scar_qw4_view_find_tensor(&qvc, scar_qw4_make_tensor_id(0xFFFFFFFFu, SCAR_QW4_SUB_LM_HEAD), &d_lmc) != 0 ||
                        scar_qw4_view_find_tensor(&qvc, scar_qw4_make_tensor_id(0u, SCAR_QW4_SUB_DN_IN_A), &d_dnac) != 0 ||
                        d_dnac.kind != SCAR_QW4_TKIND_RAW_FP16 ||
                        scar_qw4_validate_moe_slab(qvc.base_ptr + d_moec.byte_offset, (size_t)d_moec.byte_len, &shc) != 0) {
                        fprintf(stderr, "scar-qw4-convert --self-test: compact SCARQW41 validation failed\n");
                        ok = 0;
                    } else {
                        const uint8_t* sp = qvc.base_ptr + d_moec.byte_offset;
                        uint32_t d4_cnt = 0u, e8_cnt = 0u;
                        for (uint32_t ei = 0u; ei < shc.num_entries; ++ei) {
                            ScarMoeExpertEntry ent;
                            memcpy(&ent, sp + shc.entries_offset + (size_t)ei * sizeof(ent), sizeof(ent));
                            if (ent.proj_kind <= 1u) {
                                ScarBlockViewV6 ebv;
                                if (scar_block_view_v6_bind(sp + ent.rel_offset, ent.byte_len, 1, &ebv) != 0) { ok = 0; break; }
#if SCAR_ENABLE_V1
                                if (ent.expert_id == 1u || ent.expert_id == 3u) {
                                    if (ebv.hdr.codec_mode != SCAR_SCI2D_CODEC_D4_VQ4) ok = 0;
                                    d4_cnt++;
                                } else {
                                    if (ebv.hdr.codec_mode != SCAR_SCI2D_CODEC_GOSSET_E8 ||
                                        (ebv.subflags2d & SCAR_SCI2D_SUBFLAG_E8_MULTISHELL) == 0u) ok = 0;
                                    e8_cnt++;
                                }
#else
                                if (ebv.hdr.codec_mode != SCAR_SCI2D_CODEC_GOSSET_E8 ||
                                    (ebv.subflags2d & SCAR_SCI2D_SUBFLAG_E8_MULTISHELL) == 0u) ok = 0;
                                e8_cnt++;
#endif
                            }
                        }
#if SCAR_ENABLE_V1
                        if (d4_cnt != 4u || e8_cnt != 4u) {
                            fprintf(stderr, "scar-qw4-convert --self-test: Pareto Hot-D4/Cold-E8-MS split mismatch (%u/%u)\n",
                                    d4_cnt, e8_cnt);
                            ok = 0;
                        }
#else
                        if (d4_cnt != 0u || e8_cnt != 8u) {
                            fprintf(stderr, "scar-qw4-convert --self-test: V1=0 pure E8-MS compact split mismatch (%u/%u)\n",
                                    d4_cnt, e8_cnt);
                            ok = 0;
                        }
#endif
                    }
                    scar_mmap_close(&mm_m);

                    /* Adversarial fail-closed --from-qw4 Law-1 checks (zero output file left on failure!) */
                    if (ok) {
                        char p_bad_cal[640], p_forged[640], p_bad_out[640];
                        int nb1 = snprintf(p_bad_cal, sizeof(p_bad_cal), "%s/scar_qw4_selftest_badcal_%ld.qw4cal", tmp_base, (long)getpid());
                        int nb2 = snprintf(p_forged,  sizeof(p_forged),  "%s/scar_qw4_selftest_forged_%ld.qw4.scar", tmp_base, (long)getpid());
                        int nb3 = snprintf(p_bad_out, sizeof(p_bad_out), "%s/scar_qw4_selftest_badout_%ld.qw4.scar", tmp_base, (long)getpid());
                        if (nb1 <= 0 || (size_t)nb1 >= sizeof(p_bad_cal) ||
                            nb2 <= 0 || (size_t)nb2 >= sizeof(p_forged)  ||
                            nb3 <= 0 || (size_t)nb3 >= sizeof(p_bad_out)) {
                            ok = 0;
                        } else {
                            unlink(p_bad_cal); unlink(p_bad_out);
                            if (scar_qw4_calib_write_file_atomic(p_bad_cal, 2u, 64u, 4u, 16u, cal_gu, cal_exp) != 0) {
                                ok = 0;
                            } else {
                                Qw4ConvertOpts bad_cal_opts = { NULL, p_out_m, p_bad_cal, p_bad_out, NULL, NULL, QW4_PROF_COMPACT, 0u, 0u, 1, 1, 0u, 0 };
                                if (qw4_transcode_from_qw4(&bad_cal_opts) == 0 ||
                                    !scar_file_is_absent_enoent(p_bad_out)) {
                                    fprintf(stderr, "scar-qw4-convert --self-test: mismatched --calib-stats was not rejected\n");
                                    ok = 0;
                                }
                            }
                            unlink(p_bad_cal); unlink(p_bad_out);

                            if (ok && scar_mmap_open(p_out_m, 0, &mm_m) == 0) {
                                const size_t src_sz = mm_m.byte_len;
                                uint8_t* fbuf = (uint8_t*)malloc(src_sz);
                                if (fbuf == NULL) {
                                    ok = 0;
                                } else {
                                    float tiny64[64u * 64u];
                                    for (uint32_t ti = 0u; ti < 64u * 64u; ++ti) tiny64[ti] = 0.05f * sinf((float)(ti + 1u));
                                    ScarSci2DExtConfig d_cfg = qw4_make_sc2d_cfg(QW4_PROF_INT4, QW4_SC2D_ROLE_DENSE, 64u, 64u);
                                    ScarSci2DExtConfig e_cfg = qw4_make_sc2d_cfg(QW4_PROF_INT4, QW4_SC2D_ROLE_EXPERT, 64u, 64u);
                                    uint8_t *tiny_d = NULL, *tiny_e = NULL;
                                    size_t   tiny_dl = 0u, tiny_el = 0u;
                                    if (qw4_encode_f32_to_sc2d_alloc(tiny64, 64u, 64u, &d_cfg, &tiny_d, &tiny_dl) != 0 ||
                                        qw4_encode_f32_to_sc2d_alloc(tiny64, 64u, 64u, &e_cfg, &tiny_e, &tiny_el) != 0) {
                                        ok = 0;
                                    }
                                    for (int fi = 0; ok && fi < 3; ++fi) {
                                        memcpy(fbuf, mm_m.base_ptr, src_sz);
                                        ScarQw4HeaderV1 fhdr;
                                        memcpy(&fhdr, fbuf, sizeof(fhdr));
                                        int mutated = 0;
                                        for (uint32_t di = 0u; di < fhdr.num_descriptors; ++di) {
                                            uint8_t* dp = fbuf + (size_t)fhdr.desc_offset + (size_t)di * sizeof(ScarQw4TensorDescV1);
                                            ScarQw4TensorDescV1 td;
                                            memcpy(&td, dp, sizeof(td));
                                            if (fi == 0 && (td.sub_id == SCAR_QW4_SUB_FINAL_NORM ||
                                                            td.sub_id == SCAR_QW4_SUB_FINAL_HC_NORM)) {
                                                td.sub_id = 0x0DADu;
                                                td.tensor_id = scar_qw4_make_tensor_id(td.layer_idx, td.sub_id);
                                                memcpy(dp, &td, sizeof(td));
                                                mutated = 1;
                                                break;
                                            }
                                            if (fi == 1 && td.sub_id == SCAR_QW4_SUB_QSA_Q_PROJ && tiny_dl <= (size_t)td.byte_len) {
                                                memset(fbuf + (size_t)td.byte_offset, 0, (size_t)td.byte_len);
                                                memcpy(fbuf + (size_t)td.byte_offset, tiny_d, tiny_dl);
                                                td.byte_len = (uint64_t)tiny_dl;
                                                td.tensor_crc32 = scar_crc32_compute(fbuf + (size_t)td.byte_offset, tiny_dl, 0u);
                                                memcpy(dp, &td, sizeof(td));
                                                mutated = 1;
                                                break;
                                            }
                                            if (fi == 2 && td.kind == SCAR_QW4_TKIND_LAYER_MOE_SLAB) {
                                                const uint8_t* orig_sp = (const uint8_t*)mm_m.base_ptr + (size_t)td.byte_offset;
                                                ScarMoeSlabHeaderV1 sh0;
                                                if (scar_qw4_validate_moe_slab(orig_sp, (size_t)td.byte_len, &sh0) == 0) {
                                                    ScarMoeSlabEntryInput fents[16];
                                                    for (uint32_t ei = 0u; ei < sh0.num_entries && ei < 16u; ++ei) {
                                                        ScarMoeExpertEntry me;
                                                        memcpy(&me, orig_sp + sh0.entries_offset + (size_t)ei * sizeof(me), sizeof(me));
                                                        if (me.expert_id == 1u && me.proj_kind == 0u) {
                                                            fents[ei] = (ScarMoeSlabEntryInput){ me.expert_id, me.proj_kind, tiny_e, (uint32_t)tiny_el };
                                                        } else {
                                                            fents[ei] = (ScarMoeSlabEntryInput){ me.expert_id, me.proj_kind, orig_sp + me.rel_offset, me.byte_len };
                                                        }
                                                    }
                                                    size_t fsn = scar_qw4_pack_moe_slab_to_buf(sh0.num_experts, sh0.has_shared, sh0.top_k, fents, sh0.num_entries, NULL, 0u);
                                                    if (fsn > 0u && fsn <= (size_t)td.byte_len) {
                                                        memset(fbuf + (size_t)td.byte_offset, 0, (size_t)td.byte_len);
                                                        (void)scar_qw4_pack_moe_slab_to_buf(sh0.num_experts, sh0.has_shared, sh0.top_k, fents, sh0.num_entries, fbuf + (size_t)td.byte_offset, fsn);
                                                        td.byte_len = (uint64_t)fsn;
                                                        td.tensor_crc32 = scar_crc32_compute(fbuf + (size_t)td.byte_offset, fsn, 0u);
                                                        memcpy(dp, &td, sizeof(td));
                                                        mutated = 1;
                                                    }
                                                }
                                                break;
                                            }
                                        }
                                        if (!mutated) { ok = 0; break; }
                                        scar_seal_header64_crc32(fbuf, src_sz, &fhdr, &fhdr.payload_crc32, &fhdr.hdr_crc32);
                                        unlink(p_forged); unlink(p_bad_out);
                                        if (scar_write_buffer_atomic(p_forged, fbuf, src_sz) != 0) { ok = 0; break; }
                                        Qw4ConvertOpts f_opts = { NULL, p_forged, NULL, p_bad_out, NULL, NULL, QW4_PROF_INT4, 0u, 0u, 0, 1, 0u, 0 };
                                        if (qw4_transcode_from_qw4(&f_opts) == 0 ||
                                            !scar_file_is_absent_enoent(p_bad_out)) {
                                            fprintf(stderr, "scar-qw4-convert --self-test: forged --from-qw4 case %d was not rejected\n", fi);
                                            ok = 0;
                                        }
                                        unlink(p_forged); unlink(p_bad_out);
                                    }
                                    /* Positive check: 1D safetensors [D, 1] MOE_SHARED_GATE (as well as [1, D]) MUST transcode cleanly! */
                                    if (ok) {
                                        ScarQw4HeaderV1 h1d;
                                        memset(&h1d, 0, sizeof(h1d));
                                        h1d.d_model = 128u; h1d.vocab_size = 8u; h1d.num_experts = 4u;
                                        ScarQw4TensorDescV1 td_1d, td_2d, td_bad;
                                        memset(&td_1d, 0, sizeof(td_1d));
                                        td_1d.layer_idx = 0u;
                                        td_1d.sub_id    = SCAR_QW4_SUB_MOE_SHARED_GATE;
                                        td_1d.tensor_id = scar_qw4_make_tensor_id(0u, SCAR_QW4_SUB_MOE_SHARED_GATE);
                                        td_1d.kind      = SCAR_QW4_TKIND_RAW_FP16;
                                        td_1d.rows      = 128u;
                                        td_1d.cols      = 1u;
                                        td_2d = td_1d; td_2d.rows = 1u; td_2d.cols = 128u;
                                        td_bad = td_1d; td_bad.rows = 64u; td_bad.cols = 2u;
                                        if (qw4_validate_transcode_tensor_desc(&h1d, 2u, &td_1d) != 0 ||
                                            qw4_validate_transcode_tensor_desc(&h1d, 2u, &td_2d) != 0 ||
                                            qw4_validate_transcode_tensor_desc(&h1d, 2u, &td_bad) == 0) {
                                            fprintf(stderr, "scar-qw4-convert --self-test: MOE_SHARED_GATE [D,1]/[1,D] shape contract failed\n");
                                            ok = 0;
                                        }
                                    }
                                    free(tiny_d);
                                    free(tiny_e);
                                    free(fbuf);
                                }
                                scar_mmap_close(&mm_m);
                            } else if (ok) {
                                ok = 0;
                            }
                        }
                    }
                }
            }
            unlink(p_cmp);
        }
    }
    /* Apex Backbone + Twisted-E8 (Triple-E8 / Race4-E8) + SwiGLU 0.0-ULP pow2 smoothing + from-qw4 round-trip */
    if (ok) {
        /* 1. Config & promotion zero-regression checks */
        ScarSci2DExtConfig ca_den = qw4_make_sc2d_cfg_ex(QW4_PROF_APEX, QW4_SC2D_ROLE_DENSE,         128u, 128u, 0u);
        ScarSci2DExtConfig ca_sh  = qw4_make_sc2d_cfg_ex(QW4_PROF_APEX, QW4_SC2D_ROLE_SHARED_EXPERT, 128u, 128u, 0u);
        ScarSci2DExtConfig ca_ex2 = qw4_make_sc2d_cfg_ex(QW4_PROF_APEX, QW4_SC2D_ROLE_EXPERT,        128u, 128u, SCAR_SCI2D_CODEC_TWISTED_DUAL_E8);
        ScarSci2DExtConfig ca_ex3 = qw4_make_sc2d_cfg_ex(QW4_PROF_APEX, QW4_SC2D_ROLE_EXPERT,        128u, 128u, SCAR_SCI2D_CODEC_TWISTED_TRIPLE_E8);
        ScarSci2DExtConfig ca_ex4 = qw4_make_sc2d_cfg_ex(QW4_PROF_APEX, QW4_SC2D_ROLE_EXPERT,        128u, 128u, SCAR_SCI2D_CODEC_RACE4_TWISTED_E8);
        ScarSci2DExtConfig ca_ex6 = qw4_make_sc2d_cfg_ex(QW4_PROF_APEX, QW4_SC2D_ROLE_EXPERT,        128u, 128u, SCAR_SCI2D_CODEC_JOINT_RACE4_E8);
        ScarSci2DExtConfig ca_ex7 = qw4_make_sc2d_cfg_ex(QW4_PROF_APEX, QW4_SC2D_ROLE_EXPERT,        128u, 128u, SCAR_SCI2D_CODEC_E8H_12B);
        ScarSci2DExtConfig ca_ex8 = qw4_make_sc2d_cfg_ex(QW4_PROF_APEX, QW4_SC2D_ROLE_EXPERT,        128u, 128u, SCAR_SCI2D_CODEC_HOLO4_E8H_14B);
        ScarSci2DExtConfig ca_ex9_ok  = qw4_make_sc2d_cfg_ex(QW4_PROF_APEX, QW4_SC2D_ROLE_EXPERT,    128u, 512u, SCAR_SCI2D_CODEC_E8H_14B_PURE);
        ScarSci2DExtConfig ca_ex9_bad = qw4_make_sc2d_cfg_ex(QW4_PROF_APEX, QW4_SC2D_ROLE_EXPERT,    128u, 128u, SCAR_SCI2D_CODEC_E8H_14B_PURE);
        ScarSci2DExtConfig ca_hc  = qw4_make_sc2d_cfg_ex(QW4_PROF_APEX, QW4_SC2D_ROLE_HC,            128u, 128u, 0u);
        ScarSci2DExtConfig ca_hc_sm = qw4_make_sc2d_cfg_ex(QW4_PROF_APEX, QW4_SC2D_ROLE_HC,          16u,  256u, 0u);
        if (ca_den.codec_mode != SCAR_SCI2D_CODEC_INT4_BLK64 || ca_den.use_int4_scar != 1u ||
            ca_den.scar_rank != 8u || ca_den.coupled_scar_passes != 2u || ca_den.num_col_spikes != 8u ||
            ca_sh.codec_mode != SCAR_SCI2D_CODEC_INT4_BLK64 || ca_sh.scar_rank != 0u || ca_sh.num_col_spikes != 4u ||
            ca_hc.codec_mode != SCAR_SCI2D_CODEC_INT4_BLK64 || ca_hc.scar_rank != 0u || ca_hc.num_col_spikes != 8u ||
            ca_hc_sm.codec_mode != SCAR_SCI2D_CODEC_INT4_BLK64 || ca_hc_sm.scar_rank != 0u || ca_hc_sm.num_col_spikes != 0u ||
            ca_ex2.codec_mode != SCAR_SCI2D_CODEC_TWISTED_DUAL_E8 || ca_ex2.scar_rank != 0u || ca_ex2.num_col_spikes != 0u ||
            ca_ex3.codec_mode != SCAR_SCI2D_CODEC_TWISTED_TRIPLE_E8 || ca_ex3.scar_rank != 0u || ca_ex3.num_col_spikes != 0u ||
            ca_ex4.codec_mode != SCAR_SCI2D_CODEC_RACE4_TWISTED_E8 || ca_ex4.scar_rank != 0u || ca_ex4.num_col_spikes != 0u ||
            ca_ex6.codec_mode != SCAR_SCI2D_CODEC_JOINT_RACE4_E8 || ca_ex6.scar_rank != 0u || ca_ex6.num_col_spikes != 0u ||
            ca_ex7.codec_mode != SCAR_SCI2D_CODEC_E8H_12B || ca_ex7.scar_rank != 0u || ca_ex7.num_col_spikes != 0u ||
            ca_ex8.codec_mode != SCAR_SCI2D_CODEC_HOLO4_E8H_14B || ca_ex8.scar_rank != 0u || ca_ex8.num_col_spikes != 0u ||
            ca_ex9_ok.codec_mode != SCAR_SCI2D_CODEC_E8H_14B_PURE || ca_ex9_ok.use_fwht_wide != 1u ||
            ca_ex9_ok.scar_rank != 0u || ca_ex9_ok.num_col_spikes != 0u ||
            ca_ex9_bad.codec_mode != SCAR_SCI2D_CODEC_E8H_14B_PURE || ca_ex9_bad.use_fwht_wide != 0u ||
            scar_sci2d_encode_extended_to_buf(NULL, 128u, 512u, &ca_ex9_ok, NULL, 0u) == 0u ||
            scar_sci2d_encode_extended_to_buf(NULL, 128u, 128u, &ca_ex9_bad, NULL, 0u) != 0u ||
            qw4_should_promote_raw_f16(QW4_PROF_APEX, SCAR_QW4_SUB_EMBED_TOKENS, 0) != 1 ||
            qw4_should_promote_raw_f16(QW4_PROF_APEX, SCAR_QW4_SUB_LM_HEAD, 0) != 1 ||
            qw4_should_promote_raw_f16(QW4_PROF_APEX, SCAR_QW4_SUB_DN_IN_A, 0) != 1 ||
            qw4_should_promote_raw_f16(QW4_PROF_APEX, SCAR_QW4_SUB_DN_IN_QKV, 0) != 0 ||
            qw4_should_promote_raw_f16(QW4_PROF_INT4, SCAR_QW4_SUB_EMBED_TOKENS, 0) != 0 ||
            qw4_should_promote_raw_f16(QW4_PROF_INT4, SCAR_QW4_SUB_LM_HEAD, 0) != 0 ||
            qw4_should_promote_raw_f16(QW4_PROF_COMPACT, SCAR_QW4_SUB_LM_HEAD, 0) != 0) {
            fprintf(stderr, "scar-qw4-convert --self-test: QW4_PROF_APEX config/promotion check failed\n");
            ok = 0;
        }
    }
    if (ok) {
        /* 2. Exact 0.0-ULP SwiGLU power-of-2 smoothing invariance check */
        const uint32_t sd = 64u, si = 32u;
        float gu_orig[64u * 64u], dn_orig[64u * 32u];
        float gu_sm[64u * 64u],   dn_sm[64u * 32u];
        float x_in[64u];
        for (uint32_t i = 0u; i < sd; ++i) x_in[i] = 0.25f * sinf(0.31f * (float)(i + 1u));
        for (uint32_t j = 0u; j < si; ++j) {
            float sc_u = (j & 1u) ? 0.0625f : 16.0f;
            float sc_d = (j & 1u) ? 16.0f   : 0.0625f;
            for (uint32_t c = 0u; c < sd; ++c) {
                gu_orig[(size_t)j * sd + c]        = 0.25f * cosf(0.17f * (float)(j * sd + c + 1u));
                gu_orig[(size_t)(si + j) * sd + c] = sc_u * 0.25f * sinf(0.23f * (float)(j * sd + c + 1u));
                dn_orig[(size_t)c * si + j]        = sc_d * 0.25f * cosf(0.13f * (float)(c * si + j + 1u));
            }
        }
        memcpy(gu_sm, gu_orig, sizeof(gu_orig));
        memcpy(dn_sm, dn_orig, sizeof(dn_orig));
        qw4_apply_swiglu_pow2_smooth(gu_sm, si, sd, dn_sm);
        if (memcmp(gu_sm, gu_orig, (size_t)si * sd * sizeof(float)) != 0 ||
            memcmp(gu_sm + (size_t)si * sd, gu_orig + (size_t)si * sd, (size_t)si * sd * sizeof(float)) == 0) {
            fprintf(stderr, "scar-qw4-convert --self-test: SwiGLU pow2 smooth gate-untouched / up-scaled check failed\n");
            ok = 0;
        }
        for (uint32_t r = 0u; ok && r < sd; ++r) {
            double y0 = 0.0, y1 = 0.0;
            for (uint32_t j = 0u; j < si; ++j) {
                double g0 = 0.0, u0 = 0.0, g1 = 0.0, u1 = 0.0;
                for (uint32_t c = 0u; c < sd; ++c) {
                    g0 += (double)gu_orig[(size_t)j * sd + c] * (double)x_in[c];
                    u0 += (double)gu_orig[(size_t)(si + j) * sd + c] * (double)x_in[c];
                    g1 += (double)gu_sm[(size_t)j * sd + c] * (double)x_in[c];
                    u1 += (double)gu_sm[(size_t)(si + j) * sd + c] * (double)x_in[c];
                }
                double h0 = (double)scar_core_c1_x_logistic_f32((float)g0) * u0;
                double h1 = (double)scar_core_c1_x_logistic_f32((float)g1) * u1;
                y0 += (double)dn_orig[(size_t)r * si + j] * h0;
                y1 += (double)dn_sm[(size_t)r * si + j] * h1;
            }
            if (scar_f32_to_bits((float)y0) != scar_f32_to_bits((float)y1)) {
                fprintf(stderr, "scar-qw4-convert --self-test: SwiGLU pow2 smooth 0.0-ULP mismatch at row %u\n", r);
                ok = 0;
            }
        }
    }
    if (ok) {
        /* 3. Full APEX (--model-dir triple-e8 -> --from-qw4 joint-race4-e8/race4-e8 -> --from-qw4 int4 round-trip) */
        char p_apx3[640], p_apx4[640], p_rt_i4[640];
        int na3 = snprintf(p_apx3,  sizeof(p_apx3),  "%s/scar_qw4_selftest_%ld.apex3.qw4.scar", tmp_base, (long)getpid());
        int na4 = snprintf(p_apx4,  sizeof(p_apx4),  "%s/scar_qw4_selftest_%ld.apex4.qw4.scar", tmp_base, (long)getpid());
        int nri = snprintf(p_rt_i4, sizeof(p_rt_i4), "%s/scar_qw4_selftest_%ld.rti4.qw4.scar",  tmp_base, (long)getpid());
        if (na3 <= 0 || (size_t)na3 >= sizeof(p_apx3) ||
            na4 <= 0 || (size_t)na4 >= sizeof(p_apx4) ||
            nri <= 0 || (size_t)nri >= sizeof(p_rt_i4)) {
            ok = 0;
        } else {
            unlink(p_apx3); unlink(p_apx4); unlink(p_rt_i4);
            const uint32_t a4_cm = scar_core_v1_enabled()
                ? (uint32_t)SCAR_SCI2D_CODEC_RACE4_TWISTED_E8
                : (uint32_t)SCAR_SCI2D_CODEC_JOINT_RACE4_E8;
            const uint32_t hc_cm = scar_core_v1_enabled()
                ? (uint32_t)SCAR_SCI2D_CODEC_HOLO4_E8H_14B
                : (uint32_t)SCAR_SCI2D_CODEC_E8H_12B;
#if !SCAR_ENABLE_V1
            /* Under SCAR_ENABLE_V1=0, legacy v1 profiles/codecs must fail closed with zero output file created. */
            {
                const Qw4ConvertOpts rej_cases[4] = {
                    { .model_dir = tmp_dir, .out_model = p_apx4, .profile = QW4_PROF_HQ,   .verify_crc = 1 },
                    { .model_dir = tmp_dir, .out_model = p_apx4, .profile = QW4_PROF_APEX, .verify_crc = 1, .expert_codec = SCAR_SCI2D_CODEC_TWISTED_DUAL_E8 },
                    { .model_dir = tmp_dir, .out_model = p_apx4, .profile = QW4_PROF_APEX, .verify_crc = 1, .expert_codec = SCAR_SCI2D_CODEC_RACE4_TWISTED_E8 },
                    { .model_dir = tmp_dir, .out_model = p_apx4, .profile = QW4_PROF_APEX, .verify_crc = 1, .expert_codec = SCAR_SCI2D_CODEC_HOLO4_E8H_14B }
                };
                for (int ri = 0; ri < 4; ++ri) {
                    unlink(p_apx4);
                    if (qw4_convert_model(&rej_cases[ri]) == 0 || !scar_file_is_absent_enoent(p_apx4)) {
                        fprintf(stderr, "scar-qw4-convert --self-test: V1=0 failed to reject legacy case %d\n", ri);
                        ok = 0;
                        break;
                    }
                }
            }
#endif
            Qw4ConvertOpts a3_opts = {
                .model_dir = tmp_dir, .out_model = p_apx3,
                .profile = QW4_PROF_APEX, .verify_crc = 1,
                .expert_codec = SCAR_SCI2D_CODEC_TWISTED_TRIPLE_E8, .hc_int4 = 0
            };
            Qw4ConvertOpts a4_opts = {
                .from_qw4 = p_out_m, .calib_stats = (p_cal[0] != '\0') ? p_cal : NULL,
                .out_model = p_apx4, .profile = QW4_PROF_APEX, .verify_crc = 1,
                .expert_codec = a4_cm, .hc_int4 = 1
            };
            Qw4ConvertOpts rt_opts = {
                .from_qw4 = p_apx4, .out_model = p_rt_i4,
                .profile = QW4_PROF_INT4, .verify_crc = 1, .hc_int4 = 0
            };
            Qw4ConvertOpts hc_dir_opts = {
                .model_dir = tmp_dir, .out_model = p_rt_i4,
                .profile = QW4_PROF_APEX, .verify_crc = 1,
                .expert_codec = SCAR_SCI2D_CODEC_TWISTED_TRIPLE_E8, .hc_int4 = 1
            };
            if (ok && (qw4_convert_model(&a3_opts) != 0 ||
                qw4_transcode_from_qw4(&a4_opts) != 0 ||
                qw4_transcode_from_qw4(&rt_opts) != 0)) {
                fprintf(stderr, "scar-qw4-convert --self-test: APEX triple-e8 / expert-codec / round-trip failed\n");
                ok = 0;
            }
            if (ok && scar_mmap_open(p_apx3, 0, &mm_m) == 0) {
                ScarQw4View qva;
                ScarQw4TensorDescV1 d_emb, d_lm, d_qq, d_moe;
                ScarMoeSlabHeaderV1 sha;
                ScarBlockViewV6 bq;
                ScarGpuBlockGemvParams gq;
                if (scar_qw4_view_bind((const uint8_t*)mm_m.base_ptr, mm_m.byte_len, 1, &qva) != 0 ||
                    scar_qw4_view_find_tensor(&qva, scar_qw4_make_tensor_id(0xFFFFFFFFu, SCAR_QW4_SUB_EMBED_TOKENS), &d_emb) != 0 ||
                    scar_qw4_view_find_tensor(&qva, scar_qw4_make_tensor_id(0xFFFFFFFFu, SCAR_QW4_SUB_LM_HEAD), &d_lm) != 0 ||
                    scar_qw4_view_find_tensor(&qva, scar_qw4_make_tensor_id(1u, SCAR_QW4_SUB_QSA_Q_PROJ), &d_qq) != 0 ||
                    scar_qw4_view_find_tensor(&qva, scar_qw4_make_tensor_id(0u, SCAR_QW4_SUB_MOE_SLAB), &d_moe) != 0 ||
                    d_emb.kind != SCAR_QW4_TKIND_RAW_FP16 || d_lm.kind != SCAR_QW4_TKIND_RAW_FP16 ||
                    scar_block_view_v6_bind(qva.base_ptr + d_qq.byte_offset, (size_t)d_qq.byte_len, 1, &bq) != 0 ||
                    scar_qw4_build_block_gemv_params(&bq, &gq) != 0 ||
                    gq.codec_mode != SCAR_SCI2D_CODEC_INT4_BLK64 ||
                    (gq.subflags2d & SCAR_SCI2D_SUBFLAG_INT4_SCAR) == 0u ||
                    gq.scar_rank != 8u || gq.num_col_spikes != 8u ||
                    scar_qw4_validate_moe_slab(qva.base_ptr + d_moe.byte_offset, (size_t)d_moe.byte_len, &sha) != 0) {
                    fprintf(stderr, "scar-qw4-convert --self-test: APEX triple-e8 container check failed\n");
                    ok = 0;
                } else {
                    const uint8_t* sp = qva.base_ptr + d_moe.byte_offset;
                    for (uint32_t ei = 0u; ei < sha.num_entries; ++ei) {
                        ScarMoeExpertEntry ent;
                        memcpy(&ent, sp + sha.entries_offset + (size_t)ei * sizeof(ent), sizeof(ent));
                        ScarBlockViewV6 ebv; ScarGpuBlockGemvParams egp;
                        if (scar_block_view_v6_bind(sp + ent.rel_offset, ent.byte_len, 1, &ebv) != 0 ||
                            scar_qw4_build_block_gemv_params(&ebv, &egp) != 0) { ok = 0; break; }
                        if (ent.proj_kind <= 1u) {
                            if (egp.codec_mode != SCAR_SCI2D_CODEC_TWISTED_TRIPLE_E8 ||
                                egp.scar_rank != 0u || egp.num_col_spikes != 0u) { ok = 0; break; }
                        } else {
                            if (egp.codec_mode != SCAR_SCI2D_CODEC_INT4_BLK64 ||
                                egp.scar_rank != 0u || egp.num_col_spikes != 4u) { ok = 0; break; }
                        }
                    }
                }
                scar_mmap_close(&mm_m);
            } else if (ok) {
                ok = 0;
            }
            if (ok && scar_mmap_open(p_apx4, 0, &mm_m) == 0) {
                ScarQw4View qva4;
                ScarQw4TensorDescV1 d_emb4, d_moe4, d_fhd4, d_hcad4, d_hcau4, d_hcai4;
                ScarMoeSlabHeaderV1 sha4;
                ScarMoeExpertEntry ent4;
                ScarBlockViewV6 ebv4, hcbv;
                if (scar_qw4_view_bind((const uint8_t*)mm_m.base_ptr, mm_m.byte_len, 1, &qva4) != 0 ||
                    scar_qw4_view_find_tensor(&qva4, scar_qw4_make_tensor_id(0xFFFFFFFFu, SCAR_QW4_SUB_EMBED_TOKENS), &d_emb4) != 0 ||
                    d_emb4.kind != SCAR_QW4_TKIND_RAW_FP16 ||
                    scar_qw4_view_find_tensor(&qva4, scar_qw4_make_tensor_id(0xFFFFFFFFu, SCAR_QW4_SUB_FINAL_HC_DOWN), &d_fhd4) != 0 ||
                    scar_qw4_view_find_tensor(&qva4, scar_qw4_make_tensor_id(0u, SCAR_QW4_SUB_HC_ATTN_DOWN), &d_hcad4) != 0 ||
                    scar_qw4_view_find_tensor(&qva4, scar_qw4_make_tensor_id(0u, SCAR_QW4_SUB_HC_ATTN_UP), &d_hcau4) != 0 ||
                    scar_qw4_view_find_tensor(&qva4, scar_qw4_make_tensor_id(0u, SCAR_QW4_SUB_HC_ATTN_INJECT), &d_hcai4) != 0 ||
                    d_fhd4.kind != SCAR_QW4_TKIND_SC2D_BLOB || d_hcad4.kind != SCAR_QW4_TKIND_SC2D_BLOB ||
                    d_hcau4.kind != SCAR_QW4_TKIND_SC2D_BLOB || d_hcai4.kind != SCAR_QW4_TKIND_RAW_FP16 ||
                    scar_block_view_v6_bind(qva4.base_ptr + d_hcad4.byte_offset, (size_t)d_hcad4.byte_len, 1, &hcbv) != 0 ||
                    hcbv.hdr.codec_mode != SCAR_SCI2D_CODEC_INT4_BLK64 ||
                    scar_qw4_view_find_tensor(&qva4, scar_qw4_make_tensor_id(0u, SCAR_QW4_SUB_MOE_SLAB), &d_moe4) != 0 ||
                    scar_qw4_validate_moe_slab(qva4.base_ptr + d_moe4.byte_offset, (size_t)d_moe4.byte_len, &sha4) != 0) {
                    ok = 0;
                } else {
                    const uint8_t* sp = qva4.base_ptr + d_moe4.byte_offset;
                    memcpy(&ent4, sp + sha4.entries_offset, sizeof(ent4));
                    if (scar_block_view_v6_bind(sp + ent4.rel_offset, ent4.byte_len, 1, &ebv4) != 0 ||
                        ebv4.hdr.codec_mode != a4_cm) {
                        ok = 0;
                    }
                }
                scar_mmap_close(&mm_m);
            } else if (ok) {
                ok = 0;
            }
            if (ok && scar_mmap_open(p_rt_i4, 0, &mm_m) == 0) {
                ScarQw4View qvrt;
                ScarQw4TensorDescV1 d_embi, d_lmi, d_hcad_rt;
                if (scar_qw4_view_bind((const uint8_t*)mm_m.base_ptr, mm_m.byte_len, 1, &qvrt) != 0 ||
                    scar_qw4_view_find_tensor(&qvrt, scar_qw4_make_tensor_id(0xFFFFFFFFu, SCAR_QW4_SUB_EMBED_TOKENS), &d_embi) != 0 ||
                    scar_qw4_view_find_tensor(&qvrt, scar_qw4_make_tensor_id(0xFFFFFFFFu, SCAR_QW4_SUB_LM_HEAD), &d_lmi) != 0 ||
                    scar_qw4_view_find_tensor(&qvrt, scar_qw4_make_tensor_id(0u, SCAR_QW4_SUB_HC_ATTN_DOWN), &d_hcad_rt) != 0 ||
                    d_embi.kind != SCAR_QW4_TKIND_SC2D_BLOB || d_lmi.kind != SCAR_QW4_TKIND_SC2D_BLOB ||
                    d_hcad_rt.kind != SCAR_QW4_TKIND_RAW_FP16) {
                    fprintf(stderr, "scar-qw4-convert --self-test: APEX(--hc-int4) -> INT4(RAW_FP16 HC) round-trip failed\n");
                    ok = 0;
                }
                scar_mmap_close(&mm_m);
            } else if (ok) {
                ok = 0;
            }
            /* Also exercise --model-dir with --hc-int4 directly + E8H routed experts (HOLO4_E8H under V1=1, E8H_12B under V1=0) */
            if (ok) {
                hc_dir_opts.expert_codec = hc_cm;
                if (qw4_convert_model(&hc_dir_opts) != 0 || scar_mmap_open(p_rt_i4, 0, &mm_m) != 0) {
                    fprintf(stderr, "scar-qw4-convert --self-test: --model-dir --hc-int4 + e8h failed\n");
                    ok = 0;
                } else {
                    ScarQw4View qvhd;
                    ScarQw4TensorDescV1 d_fhd, d_hcd, d_hci, d_mhd;
                    ScarMoeSlabHeaderV1 shhd;
                    ScarMoeExpertEntry enthd;
                    ScarBlockViewV6 ebvhd;
                    ScarGpuBlockGemvParams gphd;
                    if (scar_qw4_view_bind((const uint8_t*)mm_m.base_ptr, mm_m.byte_len, 1, &qvhd) != 0 ||
                        scar_qw4_view_find_tensor(&qvhd, scar_qw4_make_tensor_id(0xFFFFFFFFu, SCAR_QW4_SUB_FINAL_HC_DOWN), &d_fhd) != 0 ||
                        scar_qw4_view_find_tensor(&qvhd, scar_qw4_make_tensor_id(0u, SCAR_QW4_SUB_HC_ATTN_DOWN), &d_hcd) != 0 ||
                        scar_qw4_view_find_tensor(&qvhd, scar_qw4_make_tensor_id(0u, SCAR_QW4_SUB_HC_ATTN_INJECT), &d_hci) != 0 ||
                        scar_qw4_view_find_tensor(&qvhd, scar_qw4_make_tensor_id(0u, SCAR_QW4_SUB_MOE_SLAB), &d_mhd) != 0 ||
                        d_fhd.kind != SCAR_QW4_TKIND_SC2D_BLOB || d_hcd.kind != SCAR_QW4_TKIND_SC2D_BLOB ||
                        d_hci.kind != SCAR_QW4_TKIND_RAW_FP16 ||
                        scar_qw4_validate_moe_slab(qvhd.base_ptr + d_mhd.byte_offset, (size_t)d_mhd.byte_len, &shhd) != 0) {
                        fprintf(stderr, "scar-qw4-convert --self-test: --model-dir --hc-int4 + e8h container check failed\n");
                        ok = 0;
                    } else {
                        const uint8_t* sp = qvhd.base_ptr + d_mhd.byte_offset;
                        memcpy(&enthd, sp + shhd.entries_offset, sizeof(enthd));
                        if (scar_block_view_v6_bind(sp + enthd.rel_offset, enthd.byte_len, 1, &ebvhd) != 0 ||
                            scar_qw4_build_block_gemv_params(&ebvhd, &gphd) != 0 ||
                            gphd.codec_mode != hc_cm ||
                            gphd.scar_rank != 0u || gphd.num_col_spikes != 0u) {
                            fprintf(stderr, "scar-qw4-convert --self-test: e8h routed expert check failed\n");
                            ok = 0;
                        }
                    }
                    scar_mmap_close(&mm_m);
                }
            }
            unlink(p_apx3); unlink(p_apx4); unlink(p_rt_i4);
        }
    }
    if (p_cal[0] != '\0') unlink(p_cal);
    if (ok) {
        printf("[scar-qw4-convert] --self-test PASS (SCARQW41 + LayerMoESlab + SCARENG1 + SCARBPE1 + int4 + SCARQW4C + from-qw4 compact + apex twisted-e8 verified)\n");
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
    const int v1_on = (scar_core_v1_enabled() && scar_runtime_v1_enabled()) ? 1 : 0;
    printf(
        "Usage: scar-qw4-convert --model-dir <dir> --out-model <file.qw4.scar> [options]\n"
        "       scar-qw4-convert --from-qw4 <src.qw4.scar> --out-model <file.qw4.scar> [options]\n"
        "       scar-qw4-convert --self-test\n"
        "\n"
        "Options:\n"
        "  --model-dir <dir>         HuggingFace checkpoint dir (config.json + safetensors)\n"
        "  --from-qw4 <path>         Transcode directly from an existing SCARQW41 (.qw4.scar)\n"
        "  --calib-stats <path>      Optional empirical SCARQW4C table from scar-qw4-infer --collect-calib\n"
        "  --moe-hot-d4 <0..4096>    Top-K Pareto Hot-D4 experts/layer in compact profile (default: %u; >0 requires SCAR_ENABLE_V1=1)\n"
        "  --no-verify-crc           Skip upfront full-file CRC32 on --from-qw4 (per-tensor CRC32 remains on)\n"
        "  --out-model <path>        Output SCARQW41 container (.qw4.scar)\n"
        "  --out-engram <path>       Optional output SCARENG1 PLE table (.eng.scar)\n"
        "  --out-bpe <path>          Optional output SCARBPE1 binary tokenizer (.bpe.scar)\n"
        "  --profile <name>          balanced (default) | compact | hq [SCAR_ENABLE_V1=1] | int4 | apex\n"
        "  --expert-codec <name>     APEX routed expert codec: triple-e8 (default) | joint-race4-e8 | e8h-12b | e8h-14b-pure | int4 | race4-e8|dual-e8|holo4-e8h [SCAR_ENABLE_V1=1]\n"
        "  --hc-int4                 Quantize Hyper-Connections down/up mixers to INT4_BLK64 SC2D_BLOB (default: RAW_FP16)\n"
        "  --threads <1..16>         Worker thread cap\n"
        "  --max-layers <1..1024>    Optional layer cap for fast smoke conversions\n"
        "  --self-test               Run built-in multi-shard synthetic round-trip test\n"
        "  -h, --help                Show this help\n",
        v1_on ? (unsigned)QW4_COMPACT_DEFAULT_HOT_D4 : 0u
    );
}

int main(int argc, char** argv) {
    if (argc <= 1) {
        qw4_print_usage();
        return 1;
    }

    Qw4ConvertOpts opts;
    memset(&opts, 0, sizeof(opts));
    opts.profile    = QW4_PROF_BALANCED;
    opts.verify_crc = 1;
    int do_self_test     = 0;
    int has_profile      = 0;
    int has_expert_codec = 0;

    for (int i = 1; i < argc; ++i) {
        if (scar_cli_is_help_arg(argv[i])) {
            qw4_print_usage();
            return 0;
        } else if (strcmp(argv[i], "--self-test") == 0) {
            do_self_test = 1;
        } else if (strcmp(argv[i], "--model-dir") == 0) {
            if (scar_cli_parse_path_arg("scar-qw4-convert:", "--model-dir", argc, argv, &i, &opts.model_dir) != 0) return 1;
        } else if (strcmp(argv[i], "--from-qw4") == 0) {
            if (scar_cli_parse_path_arg("scar-qw4-convert:", "--from-qw4", argc, argv, &i, &opts.from_qw4) != 0) return 1;
        } else if (strcmp(argv[i], "--calib-stats") == 0) {
            if (scar_cli_parse_path_arg("scar-qw4-convert:", "--calib-stats", argc, argv, &i, &opts.calib_stats) != 0) return 1;
        } else if (strcmp(argv[i], "--moe-hot-d4") == 0) {
            if (i + 1 >= argc) { fprintf(stderr, "scar-qw4-convert: missing value for --moe-hot-d4\n"); return 1; }
            if (scar_cli_parse_u32_bounded("scar-qw4-convert:", "--moe-hot-d4", argv[++i], 0u, SCAR_QW4_MAX_EXPERTS, &opts.moe_hot_d4) != 0) return 1;
            opts.has_moe_hot_d4 = 1;
        } else if (strcmp(argv[i], "--verify-crc") == 0) {
            opts.verify_crc = 1;
        } else if (strcmp(argv[i], "--no-verify-crc") == 0) {
            opts.verify_crc = 0;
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
            else if (strcmp(p, "apex") == 0)     opts.profile = QW4_PROF_APEX;
            else {
                fprintf(stderr, "scar-qw4-convert: unknown --profile '%s' (expected balanced|compact|hq[SCAR_ENABLE_V1=1]|int4|apex)\n", p);
                return 1;
            }
            has_profile = 1;
        } else if (strcmp(argv[i], "--expert-codec") == 0) {
            if (i + 1 >= argc) { fprintf(stderr, "scar-qw4-convert: missing value for --expert-codec\n"); return 1; }
            const char* ec = argv[++i];
            if (strcmp(ec, "triple-e8") == 0)           opts.expert_codec = SCAR_SCI2D_CODEC_TWISTED_TRIPLE_E8;
            else if (strcmp(ec, "race4-e8") == 0)       opts.expert_codec = SCAR_SCI2D_CODEC_RACE4_TWISTED_E8;
            else if (strcmp(ec, "joint-race4-e8") == 0) opts.expert_codec = SCAR_SCI2D_CODEC_JOINT_RACE4_E8;
            else if (strcmp(ec, "dual-e8") == 0)        opts.expert_codec = SCAR_SCI2D_CODEC_TWISTED_DUAL_E8;
            else if (strcmp(ec, "e8h-12b") == 0)        opts.expert_codec = SCAR_SCI2D_CODEC_E8H_12B;
            else if (strcmp(ec, "holo4-e8h") == 0)      opts.expert_codec = SCAR_SCI2D_CODEC_HOLO4_E8H_14B;
            else if (strcmp(ec, "e8h-14b-pure") == 0)   opts.expert_codec = SCAR_SCI2D_CODEC_E8H_14B_PURE;
            else if (strcmp(ec, "int4") == 0)           opts.expert_codec = SCAR_SCI2D_CODEC_INT4_BLK64;
            else {
                fprintf(stderr, "scar-qw4-convert: unknown --expert-codec '%s' (expected triple-e8|joint-race4-e8|e8h-12b|e8h-14b-pure|int4|race4-e8|dual-e8|holo4-e8h[SCAR_ENABLE_V1=1])\n", ec);
                return 1;
            }
            has_expert_codec = 1;
        } else if (strcmp(argv[i], "--hc-int4") == 0) {
            opts.hc_int4 = 1;
        } else if (strcmp(argv[i], "--threads") == 0) {
            if (i + 1 >= argc) { fprintf(stderr, "scar-qw4-convert: missing value for --threads\n"); return 1; }
            uint32_t nt = 0u;
            if (scar_cli_parse_u32_bounded("scar-qw4-convert:", "--threads", argv[++i], 1u, SCAR_PARALLEL_MAX_WORKERS, &nt) != 0) return 1;
            scar_parallel_set_max_threads(nt);
        } else if (strcmp(argv[i], "--max-layers") == 0) {
            if (i + 1 >= argc) { fprintf(stderr, "scar-qw4-convert: missing value for --max-layers\n"); return 1; }
            if (scar_cli_parse_u32_bounded("scar-qw4-convert:", "--max-layers", argv[++i], 1u, SCAR_QW4_MAX_LAYERS, &opts.max_layers) != 0) return 1;
        } else {
            fprintf(stderr, "scar-qw4-convert: unknown argument '%s'\n", argv[i]);
            return 1;
        }
    }

    if (do_self_test) {
        if (opts.model_dir != NULL || opts.from_qw4 != NULL || opts.calib_stats != NULL ||
            opts.out_model != NULL || opts.out_engram != NULL || opts.out_bpe != NULL ||
            has_profile || opts.has_moe_hot_d4 || has_expert_codec || opts.hc_int4 || opts.max_layers > 0u) {
            fprintf(stderr, "scar-qw4-convert: --self-test cannot be combined with conversion options\n");
            return 1;
        }
        return (qw4_run_self_test() == 0) ? 0 : 1;
    }

    if ((opts.model_dir != NULL && opts.from_qw4 != NULL) ||
        (opts.model_dir == NULL && opts.from_qw4 == NULL) ||
        opts.out_model == NULL) {
        fprintf(stderr, "scar-qw4-convert: specify exactly one of --model-dir or --from-qw4, plus --out-model\n");
        return 1;
    }
    if (opts.has_moe_hot_d4 && opts.profile != QW4_PROF_COMPACT) {
        fprintf(stderr, "scar-qw4-convert: --moe-hot-d4 requires --profile compact\n");
        return 1;
    }
    if (has_expert_codec && opts.profile != QW4_PROF_APEX) {
        fprintf(stderr, "scar-qw4-convert: --expert-codec requires --profile apex\n");
        return 1;
    }
    if (opts.calib_stats != NULL && !qw4_prof_uses_moe_calib(opts.profile, 1)) {
        fprintf(stderr, "scar-qw4-convert: --calib-stats requires --profile compact or apex\n");
        return 1;
    }
    if (qw4_validate_v1_convert_policy(&opts, has_expert_codec) != 0) {
        return 1;
    }
    if (opts.from_qw4 != NULL) {
        return (qw4_transcode_from_qw4(&opts) == 0) ? 0 : 1;
    }
    return (qw4_convert_model(&opts) == 0) ? 0 : 1;
}
