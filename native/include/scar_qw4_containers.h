/*
 * native/include/scar_qw4_containers.h
 *
 * Route 1 PoC (Qwen4-35B-SCache, Paper 2b) Dedicated Zero-Copy Law-1 Containers
 * & Pure-C11 Safetensors Reader:
 *   - SCARQW41 : 64-bit model manifest wrapping SC2DSCAR v2 & LayerMoESlab blobs
 *   - SCARENG1 : 64-bit O(1) mmap PLE/Engram table (20.48B params -> 3.20 GB E8)
 *   - SCARBPE1 : 64B-aligned uint32_t external-checkpoint BPE table (zero JSON at runtime)
 *   - Safetensors C11 Reader : Bounded zero-dep binary header extractor (Law 1 & Law 8)
 *
 * Architectural Transparency (AGENTS.md §1):
 *   These containers are strictly isolated external-checkpoint PoC adapters for
 *   Qwen4-35B-SCache (10x QSA -> SCache O(1) surgical transplant). Core sovereign
 *   MoS + SCache engines (SCARFD10, ByteShockFrontEnd, Titan-1024-MH4) do not
 *   depend on this header.
 */

#ifndef SCAR_QW4_CONTAINERS_H
#define SCAR_QW4_CONTAINERS_H

#include "scar_api.h"
#include "scar_containers.h"

#ifdef __cplusplus
extern "C" {
#endif

/* ============================================================================
 * 1. SCARQW41 — 64-Bit Model Manifest + Contiguous LayerMoESlab (16 KiB Aligned)
 * ============================================================================ */

#define SCAR_QW4_MAGIC               "SCARQW41"
#define SCAR_QW4_VERSION             1u
#define SCAR_QW4_FLAG_HAS_SCACHE_10  0x0001u /* 10x QSA replaced by SCache O(1) */
#define SCAR_QW4_FLAG_HAS_ENGRAM_EXT 0x0002u /* External SCARENG1 file paired */
#define SCAR_QW4_FLAG_TOP64_PRUNED   0x0004u /* Pruned expert subset (< 256) */
#define SCAR_QW4_FLAG_KNOWN_MASK     0x0007u
#define SCAR_QW4_MAX_TENSORS         65536u
#define SCAR_QW4_PAGE_ALIGN          16384u  /* Apple Silicon 16 KiB Zero-Copy page alignment */

enum ScarQw4TensorKind {
    SCAR_QW4_TKIND_SC2D_BLOB      = 1u, /* Canonical SC2DSCAR v2 blob (bound via scar_block_view_v6_bind) */
    SCAR_QW4_TKIND_LAYER_MOE_SLAB = 2u, /* Contiguous LayerMoESlab: header + ScarMoeExpertEntry[E] + SC2D blobs */
    SCAR_QW4_TKIND_RAW_FP16       = 3u, /* Unquantized FP16 (routers, gates, norms, conv1d) */
    SCAR_QW4_TKIND_RAW_FP32       = 4u, /* Unquantized FP32 (RMSNorm, A_log, dt_bias, head scalars) */
    SCAR_QW4_TKIND_RAW_I64        = 5u  /* Exact int64 metadata (PLE multipliers / offsets) */
};

typedef struct {
    char     magic[8];          /* "SCARQW41" */
    uint32_t version;           /* 1 */
    uint32_t flags;             /* SCAR_QW4_FLAG_* */
    uint32_t d_model;           /* 2048 */
    uint32_t num_layers;        /* 40 */
    uint32_t vocab_size;        /* 248320 (strict uint32_t!) */
    uint32_t num_experts;       /* 256 (or 64/128 pruned) */
    uint32_t moe_top_k;         /* 8 (<= SCAR_MOE_MAX_TOPK) */
    uint32_t num_descriptors;   /* <= SCAR_QW4_MAX_TENSORS */
    uint64_t desc_offset;       /* 64B-aligned offset to ScarQw4TensorDescV1[num_descriptors] */
    uint64_t total_bytes;       /* 16 KiB-aligned total file size */
    uint32_t payload_crc32;     /* CRC32 over bytes [64 .. total_bytes) */
    uint32_t hdr_crc32;         /* CRC32 over bytes [0 .. 59] */
} ScarQw4HeaderV1;
typedef char scar_assert_qw4_hdr_64b[(sizeof(ScarQw4HeaderV1) == 64) ? 1 : -1];

typedef struct {
    uint32_t tensor_id;         /* Unique non-zero tensor identifier */
    uint32_t layer_idx;         /* Layer index (0..num_layers-1, or 0xFFFFFFFFu for root) */
    uint32_t kind;              /* ScarQw4TensorKind */
    uint32_t sub_id;            /* Component sub-ID within layer */
    uint32_t rows;              /* Logical rows (or num_experts for LAYER_MOE_SLAB) */
    uint32_t cols;              /* Logical cols */
    uint32_t aux0;              /* Optional metadata (e.g., has_shared for LAYER_MOE_SLAB) */
    uint32_t tensor_crc32;      /* CRC32 over [byte_offset .. byte_offset + byte_len) */
    uint64_t byte_offset;       /* 64B-aligned file offset */
    uint64_t byte_len;          /* Exact payload length in bytes */
    uint64_t reserved[2];       /* Must be 0 */
} ScarQw4TensorDescV1;
typedef char scar_assert_qw4_desc_64b[(sizeof(ScarQw4TensorDescV1) == 64) ? 1 : -1];

/* Contiguous LayerMoESlab header (64B) followed by ScarMoeExpertEntry[num_entries] (each 16B)
 * and 64B-aligned SC2DSCAR v2 expert payloads. Guarantees all 256+1 experts of a layer reside in
 * 1 single ScarMetalZcWindow (<= 2 GiB) for 100% GPU-only Zero-Sync MoE Top-8 dispatch! */
typedef struct {
    char     magic[8];          /* "MOESLAB1" */
    uint32_t num_entries;       /* routed + shared expert blob entries (e.g. 256*2 + 3 = 515) */
    uint32_t num_experts;       /* routed experts count (e.g. 256) */
    uint32_t has_shared;        /* 1 iff shared expert entries appended */
    uint32_t top_k;             /* <= SCAR_MOE_MAX_TOPK */
    uint32_t entries_offset;    /* 64 (right after this header) */
    uint32_t slab_bytes;        /* Total bytes of this LayerMoESlab (< 2 GiB) */
    uint32_t reserved[8];       /* Must be 0 */
} ScarMoeSlabHeaderV1;
typedef char scar_assert_moe_slab_hdr_64b[(sizeof(ScarMoeSlabHeaderV1) == 64) ? 1 : -1];

typedef struct {
    uint32_t expert_id;         /* 0..num_experts-1, or num_experts for shared */
    uint32_t proj_kind;         /* 0=gate_up, 1=down, 2=shared_gate, 3=shared_up, 4=shared_down */
    uint32_t rel_offset;        /* 64B-aligned offset relative to start of LayerMoESlab */
    uint32_t byte_len;          /* Exact byte length of this expert's SC2DSCAR v2 blob */
} ScarMoeExpertEntry;
typedef char scar_assert_moe_entry_16b[(sizeof(ScarMoeExpertEntry) == 16) ? 1 : -1];

typedef struct {
    const uint8_t*   base_ptr;
    size_t           byte_len;
    ScarQw4HeaderV1  hdr;
    const uint8_t*   descs_ptr; /* Alignment-safe const uint8_t* to ScarQw4TensorDescV1[num_descriptors] */
} ScarQw4View;

int scar_qw4_validate_moe_slab(const uint8_t* slab_ptr, size_t slab_len, ScarMoeSlabHeaderV1* out_hdr);
int scar_qw4_view_bind(const uint8_t* base, size_t byte_len, int verify_crc, ScarQw4View* out_view);
int scar_qw4_view_get_desc(const ScarQw4View* view, uint32_t idx, ScarQw4TensorDescV1* out_desc);
int scar_qw4_view_find_tensor(const ScarQw4View* view, uint32_t tensor_id, ScarQw4TensorDescV1* out_desc);

/* Streaming atomic SCARQW41 file writer (O_CREAT|O_EXCL|O_NOFOLLOW + fsync + rename, atomic tmp file). */
typedef struct {
    int                  fd;
    char                 tmp_path[1024];
    char                 dst_path[1024];
    ScarQw4HeaderV1      hdr;
    ScarQw4TensorDescV1* descs;
    uint32_t             desc_cap;
    uint32_t             desc_count;
    uint64_t             cur_offset;
    uint32_t             running_payload_crc;
} ScarQw4StreamWriter;

int scar_qw4_writer_begin(
    ScarQw4StreamWriter* w,
    const char* dst_path,
    uint32_t flags,
    uint32_t d_model,
    uint32_t num_layers,
    uint32_t vocab_size,
    uint32_t num_experts,
    uint32_t moe_top_k,
    uint32_t max_descriptors
);
int scar_qw4_writer_append_tensor(
    ScarQw4StreamWriter* w,
    uint32_t tensor_id,
    uint32_t layer_idx,
    uint32_t kind,
    uint32_t sub_id,
    uint32_t rows,
    uint32_t cols,
    uint32_t aux0,
    const uint8_t* data,
    uint64_t byte_len
);
int  scar_qw4_writer_commit(ScarQw4StreamWriter* w);
void scar_qw4_writer_abort(ScarQw4StreamWriter* w);

/* ============================================================================
 * 2. SCARENG1 — 64-Bit O(1) mmap PLE/Engram Container (E8 1.25 / E8-MS 1.50 bpw)
 * ============================================================================ */

#define SCAR_ENGRAM_MAGIC            "SCARENG1"
#define SCAR_ENGRAM_VERSION          1u
#define SCAR_ENGRAM_FLAG_MULTISHELL  0x0001u /* 12 B/blk64 (8B E8 + 2B shell_u16 + 2B scale_f16); else 10 B/blk64 */
#define SCAR_ENGRAM_FLAG_KNOWN_MASK  0x0001u
#define SCAR_ENGRAM_MAX_HEADS        32u
#define SCAR_ENGRAM_MAX_ROW_DIM      65536u

typedef struct {
    char     magic[8];          /* "SCARENG1" */
    uint32_t version;           /* 1 */
    uint32_t flags;             /* SCAR_ENGRAM_FLAG_* */
    uint32_t row_dim;           /* Multiple of 64 (128 for Qwen4-35B PLE) */
    uint32_t row_stride_bytes;  /* (row_dim/64) * (MULTISHELL ? 12 : 10) -> 20 or 24 for dim=128 */
    uint32_t num_heads;         /* 1..SCAR_ENGRAM_MAX_HEADS (16 for Qwen4-35B) */
    uint32_t ngram_size;        /* 2 or 3 */
    uint64_t num_entries;       /* Exact total rows (160,003,584 for Qwen4-35B) */
    uint64_t meta_offset;       /* 64B-aligned offset to multipliers[3] + head_offsets[H] + head_vocab_sizes[H] */
    uint64_t data_offset;       /* 64B-aligned offset to packed row data [num_entries * row_stride_bytes] */
    uint32_t payload_crc32;     /* CRC32 over [64 .. EOF) */
    uint32_t hdr_crc32;         /* CRC32 over [0 .. 59] */
} ScarEngramHeaderV1;
typedef char scar_assert_engram_hdr_64b[(sizeof(ScarEngramHeaderV1) == 64) ? 1 : -1];

typedef struct {
    const uint8_t*     base_ptr;
    size_t             byte_len;
    ScarEngramHeaderV1 hdr;
    int64_t            multipliers[3];
    int64_t            head_offsets[SCAR_ENGRAM_MAX_HEADS];
    int64_t            head_vocab_sizes[SCAR_ENGRAM_MAX_HEADS];
    const uint8_t*     data_ptr;
} ScarEngramView;

int scar_engram_view_bind(const uint8_t* base, size_t byte_len, int verify_crc, ScarEngramView* out_view);
int scar_engram_decode_row_o1_f32(const ScarEngramView* view, uint64_t row_idx, float* out_row);
int scar_engram_encode_row_f32(const float* row_in, uint32_t row_dim, int use_multishell, uint8_t* out_packed);
size_t scar_engram_pack_to_buf(
    uint32_t row_dim,
    int use_multishell,
    uint32_t num_heads,
    uint32_t ngram_size,
    uint64_t num_entries,
    const int64_t multipliers[3],
    const int64_t* head_offsets,
    const int64_t* head_vocab_sizes,
    const uint8_t* packed_rows,
    uint8_t* dst,
    size_t dst_cap
);

/* ============================================================================
 * 3. SCARBPE1 — 64B-Aligned Binary uint32_t External BPE Container (Zero JSON)
 * ============================================================================ */

#define SCAR_BPE_MAGIC               "SCARBPE1"
#define SCAR_BPE_VERSION             1u
#define SCAR_BPE_MAX_VOCAB           1000000u
#define SCAR_BPE_MAX_MERGES          2000000u
#define SCAR_BPE_MAX_TOK_LEN         4096u

typedef struct {
    char     magic[8];          /* "SCARBPE1" */
    uint32_t version;           /* 1 */
    uint32_t flags;             /* Must be 0 */
    uint32_t vocab_size;        /* 1..SCAR_BPE_MAX_VOCAB (248320 for Qwen4) */
    uint32_t num_merges;        /* 0..SCAR_BPE_MAX_MERGES */
    uint32_t bos_id;            /* < vocab_size or SCAR_QW4_VACUUM_TOKEN_SENTINEL */
    uint32_t eos_id;            /* < vocab_size or SCAR_QW4_VACUUM_TOKEN_SENTINEL */
    uint32_t offsets_offset;    /* 64B-aligned offset to uint32_t[vocab_size + 1] */
    uint32_t strings_offset;    /* 64B-aligned offset to concatenated token bytes */
    uint32_t strings_len;       /* Exact byte length of concatenated token strings */
    uint32_t merges_offset;     /* 64B-aligned offset to ScarBpeMergeEntry[num_merges] (0 if 0 merges) */
    uint32_t reserved[2];       /* Must be 0 */
    uint32_t payload_crc32;     /* CRC32 over [64 .. EOF) */
    uint32_t hdr_crc32;         /* CRC32 over [0 .. 59] */
} ScarBpeHeaderV1;
typedef char scar_assert_bpe_hdr_64b[(sizeof(ScarBpeHeaderV1) == 64) ? 1 : -1];

typedef struct {
    uint32_t left_id;
    uint32_t right_id;
    uint32_t merged_id;
} ScarBpeMergeEntry;
typedef char scar_assert_bpe_merge_12b[(sizeof(ScarBpeMergeEntry) == 12) ? 1 : -1];

typedef struct {
    const uint8_t*  base_ptr;
    size_t          byte_len;
    ScarBpeHeaderV1 hdr;
    const uint8_t*  offsets_ptr; /* uint32_t[vocab_size + 1] */
    const uint8_t*  strings_ptr; /* uint8_t[strings_len] */
    const uint8_t*  merges_ptr;  /* ScarBpeMergeEntry[num_merges] */
} ScarBpeView;

size_t scar_bpe_pack_to_buf(
    uint32_t vocab_size,
    uint32_t num_merges,
    uint32_t bos_id,
    uint32_t eos_id,
    const uint32_t* offsets,
    const uint8_t* strings,
    uint32_t strings_len,
    const ScarBpeMergeEntry* merges,
    uint8_t* dst,
    size_t dst_cap
);
int scar_bpe_view_bind(const uint8_t* base, size_t byte_len, int verify_crc, ScarBpeView* out_view);
int scar_bpe_token_bytes(const ScarBpeView* view, uint32_t token_id, const uint8_t** out_ptr, uint32_t* out_len);
size_t scar_bpe_decode_tokens(
    const ScarBpeView* view,
    const uint32_t* token_ids,
    size_t num_tokens,
    uint8_t* out_buf,
    size_t out_cap
);
size_t scar_bpe_encode_bytes(
    const ScarBpeView* view,
    const uint8_t* text,
    size_t text_len,
    uint32_t* out_ids,
    size_t out_cap
);

/* ============================================================================
 * 4. Pure-C11 Zero-Dep Safetensors Reader (Law 1 Disjointness & Law 8 Safe)
 * ============================================================================ */

#define SCAR_SAFETENSORS_MAX_HEADER_BYTES (64ULL * 1024ULL * 1024ULL)
#define SCAR_SAFETENSORS_MAX_NAME_LEN     192u
#define SCAR_SAFETENSORS_MAX_TENSORS      131072u

enum ScarSafetensorsDtype {
    SCAR_ST_DT_UNKNOWN = 0u,
    SCAR_ST_DT_BOOL    = 1u,
    SCAR_ST_DT_U8      = 2u,
    SCAR_ST_DT_I8      = 3u,
    SCAR_ST_DT_U16     = 4u,
    SCAR_ST_DT_I16     = 5u,
    SCAR_ST_DT_F16     = 6u,
    SCAR_ST_DT_BF16    = 7u,
    SCAR_ST_DT_U32     = 8u,
    SCAR_ST_DT_I32     = 9u,
    SCAR_ST_DT_F32     = 10u,
    SCAR_ST_DT_U64     = 11u,
    SCAR_ST_DT_I64     = 12u,
    SCAR_ST_DT_F64     = 13u,
    SCAR_ST_DT_F8_E4M3 = 14u,
    SCAR_ST_DT_F8_E5M2 = 15u
};

typedef struct {
    char     name[SCAR_SAFETENSORS_MAX_NAME_LEN];
    uint32_t dtype;                 /* ScarSafetensorsDtype */
    uint32_t ndim;                  /* 0..SCAR_ND_MAX_DIMS */
    uint64_t shape[SCAR_ND_MAX_DIMS];
    uint64_t numel;
    uint64_t data_start;            /* Relative to payload_ptr */
    uint64_t data_end;              /* Relative to payload_ptr */
} ScarSafetensorsTensorInfo;

typedef struct {
    ScarMmapView               mmap_view;
    int                        owns_mmap;
    const uint8_t*             base_ptr;
    size_t                     byte_len;
    uint64_t                   header_len;
    const uint8_t*             payload_ptr;
    uint64_t                   payload_len;
    ScarSafetensorsTensorInfo* tensors;
    uint32_t                   num_tensors;
} ScarSafetensorsView;

uint32_t scar_safetensors_dtype_bytes(uint32_t dtype);
int  scar_safetensors_bind(const uint8_t* base, size_t byte_len, ScarSafetensorsView* out_view);
int  scar_safetensors_open_mmap(const char* path, ScarSafetensorsView* out_view);
void scar_safetensors_close(ScarSafetensorsView* view);
const ScarSafetensorsTensorInfo* scar_safetensors_find(const ScarSafetensorsView* view, const char* name);
int  scar_safetensors_read_f32(
    const ScarSafetensorsView* view,
    const ScarSafetensorsTensorInfo* info,
    float* out_f32,
    size_t out_numel_cap
);

#ifdef __cplusplus
}
#endif

#endif /* SCAR_QW4_CONTAINERS_H */
