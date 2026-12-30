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
#include "scar_qw4_gpu_abi.inc"
#include "scar_qw4_math.inc"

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
#define SCAR_QW4_FLAG_KNOWN_MASK     0x0003u
#define SCAR_QW4_MAX_LAYERS          1024u
#define SCAR_QW4_MAX_DIM             65536u
#define SCAR_QW4_MAX_EXPERTS         4096u
#define SCAR_QW4_MAX_TENSORS         65536u
#define SCAR_QW4_PAGE_ALIGN          16384u  /* Apple Silicon 16 KiB Zero-Copy page alignment */

enum ScarQw4TensorKind {
    SCAR_QW4_TKIND_SC2D_BLOB      = 1u, /* Canonical SC2DSCAR v2 blob (bound via scar_block_view_v6_bind) */
    SCAR_QW4_TKIND_LAYER_MOE_SLAB = 2u, /* Contiguous LayerMoESlab: header + ScarMoeExpertEntry[E] + SC2D blobs */
    SCAR_QW4_TKIND_RAW_FP16       = 3u, /* Unquantized FP16 (routers, gates, norms, conv1d) */
    SCAR_QW4_TKIND_RAW_FP32       = 4u, /* Unquantized FP32 (RMSNorm, A_log, dt_bias, head scalars) */
    SCAR_QW4_TKIND_RAW_I64        = 5u  /* Exact int64 metadata (PLE multipliers / offsets) */
};

/* Deterministic component sub-IDs within root (layer_idx = 0xFFFFFFFFu) or layer L (0..num_layers-1).
 * Bijective mapping scar_qw4_make_tensor_id guarantees non-zero collision-free uint32_t tensor IDs. */
enum ScarQw4SubId {
    /* Root tensors (layer_idx == 0xFFFFFFFFu) */
    SCAR_QW4_SUB_EMBED_TOKENS      = 1u,
    SCAR_QW4_SUB_FINAL_NORM        = 2u,
    SCAR_QW4_SUB_LM_HEAD           = 3u,
    SCAR_QW4_SUB_FINAL_HC_NORM     = 4u, /* root hyper_connection_mixer.hc_norm.weight [4*D] RAW_FP32 */
    SCAR_QW4_SUB_FINAL_HC_DOWN     = 5u, /* root hyper_connection_mixer.input_mix_weight_down.weight [r, 4*D] RAW_FP16 | SC2D_BLOB (--hc-int4) */
    SCAR_QW4_SUB_FINAL_HC_UP       = 6u, /* root hyper_connection_mixer.input_mix_weight_up.weight [4*D, r] RAW_FP16 | SC2D_BLOB (--hc-int4) */
    /* Layer norms & Hyper-Connections (hc_count = 4) */
    SCAR_QW4_SUB_INPUT_NORM        = 10u,
    SCAR_QW4_SUB_POST_ATTN_NORM    = 11u,
    SCAR_QW4_SUB_HC_ATTN_NORM      = 12u,
    SCAR_QW4_SUB_HC_ATTN_DOWN      = 13u,
    SCAR_QW4_SUB_HC_ATTN_UP        = 14u,
    SCAR_QW4_SUB_HC_ATTN_INJECT    = 15u,
    SCAR_QW4_SUB_HC_MLP_NORM       = 16u,
    SCAR_QW4_SUB_HC_MLP_DOWN       = 17u,
    SCAR_QW4_SUB_HC_MLP_UP         = 18u,
    SCAR_QW4_SUB_HC_MLP_INJECT     = 19u,
    /* Gated DeltaNet (30x linear_attention layers) */
    SCAR_QW4_SUB_DN_IN_QKV         = 20u,
    SCAR_QW4_SUB_DN_IN_Z           = 21u,
    SCAR_QW4_SUB_DN_IN_A           = 22u,
    SCAR_QW4_SUB_DN_IN_B           = 23u,
    SCAR_QW4_SUB_DN_CONV1D         = 24u,
    SCAR_QW4_SUB_DN_A_LOG          = 25u,
    SCAR_QW4_SUB_DN_DT_BIAS        = 26u,
    SCAR_QW4_SUB_DN_NORM           = 27u,
    SCAR_QW4_SUB_DN_OUT_PROJ       = 28u,
    /* QSA projections (10x full_attention layers; indexer.* 100% dropped for SCache O(1) transplant) */
    SCAR_QW4_SUB_QSA_Q_PROJ        = 30u,
    SCAR_QW4_SUB_QSA_K_PROJ        = 31u,
    SCAR_QW4_SUB_QSA_V_PROJ        = 32u,
    SCAR_QW4_SUB_QSA_O_PROJ        = 33u,
    SCAR_QW4_SUB_QSA_Q_NORM        = 34u,
    SCAR_QW4_SUB_QSA_K_NORM        = 35u,
    /* MoE (40x layers: router + shared gate + contiguous LayerMoESlab) */
    SCAR_QW4_SUB_MOE_GATE          = 40u,
    SCAR_QW4_SUB_MOE_SHARED_GATE   = 41u,
    SCAR_QW4_SUB_MOE_SLAB          = 42u,
    /* PLE / Engram projections & metadata (Layer 1) */
    SCAR_QW4_SUB_PLE_KEY_PROJ      = 50u,
    SCAR_QW4_SUB_PLE_VALUE_PROJ    = 51u,
    SCAR_QW4_SUB_PLE_CONV1D        = 52u,
    SCAR_QW4_SUB_PLE_NORM_KEY      = 53u,
    SCAR_QW4_SUB_PLE_NORM_QUERY    = 54u,
    SCAR_QW4_SUB_PLE_NORM_CONV     = 55u,
    SCAR_QW4_SUB_PLE_MULTIPLIERS   = 56u,
    SCAR_QW4_SUB_PLE_HEAD_OFFSETS  = 57u,
    SCAR_QW4_SUB_PLE_HEAD_VOCABS   = 58u
};

static inline uint32_t scar_qw4_make_tensor_id(uint32_t layer_idx, uint32_t sub_id) {
    if (sub_id == 0u || sub_id > 0xFFFFu) return 0u;
    if (layer_idx == 0xFFFFFFFFu) return (0xFFFFu << 16) | sub_id;
    if (layer_idx >= 0xFFFEu) return 0u;
    return ((layer_idx + 1u) << 16) | sub_id;
}

/* Single-source predicate for the 6 Hyper-Connections projection matrices eligible for HC-INT4 (SC2D_BLOB)
 * or lossless RAW_FP16 (excludes tiny [4, 4*D] HC_*_INJECT gates, which remain strictly RAW_FP16). */
static inline int scar_qw4_sub_is_hc_mat(uint32_t sub_id) {
    return (sub_id == SCAR_QW4_SUB_FINAL_HC_DOWN ||
            sub_id == SCAR_QW4_SUB_FINAL_HC_UP ||
            sub_id == SCAR_QW4_SUB_HC_ATTN_DOWN ||
            sub_id == SCAR_QW4_SUB_HC_ATTN_UP ||
            sub_id == SCAR_QW4_SUB_HC_MLP_DOWN ||
            sub_id == SCAR_QW4_SUB_HC_MLP_UP) ? 1 : 0;
}

/* Single-source Tier-2 / Apex / HC allowlist of the 12 dense, head & HC matrix sub-IDs supporting dual
 * SC2D_BLOB | RAW_FP16 encoding (shared fail-closed by scar-qw4-convert, C99, Apple Metal, and CUDA). */
static inline int scar_qw4_sub_allows_raw_f16_mat(uint32_t sub_id) {
    return (sub_id == SCAR_QW4_SUB_EMBED_TOKENS ||
            sub_id == SCAR_QW4_SUB_LM_HEAD ||
            sub_id == SCAR_QW4_SUB_DN_IN_A ||
            sub_id == SCAR_QW4_SUB_DN_IN_B ||
            sub_id == SCAR_QW4_SUB_QSA_K_PROJ ||
            sub_id == SCAR_QW4_SUB_QSA_V_PROJ ||
            scar_qw4_sub_is_hc_mat(sub_id)) ? 1 : 0;
}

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

typedef struct {
    uint32_t       expert_id;
    uint32_t       proj_kind;   /* 0=gate_up, 1=down, 2=shared_gate, 3=shared_up, 4=shared_down */
    const uint8_t* blob;
    uint32_t       byte_len;
} ScarMoeSlabEntryInput;

/* Packs contiguous LayerMoESlab (< 2 GiB, 64B-aligned payloads) & self-validates via scar_qw4_validate_moe_slab.
 * Pass dst == NULL for exact required byte size. Returns written/required bytes or 0 on error. */
size_t scar_qw4_pack_moe_slab_to_buf(
    uint32_t num_experts,
    uint32_t has_shared,
    uint32_t top_k,
    const ScarMoeSlabEntryInput* entries,
    uint32_t num_entries,
    uint8_t* dst,
    size_t dst_cap
);

int scar_qw4_validate_moe_slab(const uint8_t* slab_ptr, size_t slab_len, ScarMoeSlabHeaderV1* out_hdr);
int scar_qw4_validate_raw_tensor_bytes(const uint8_t* ptr, size_t byte_len, uint32_t rows, uint32_t cols, uint32_t kind);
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

#define SCAR_ENGRAM_MAGIC                "SCARENG1"
#define SCAR_ENGRAM_VERSION              1u
#define SCAR_ENGRAM_FLAG_MULTISHELL      0x0001u /* 12 B/blk64 (8B E8 + 2B shell_u16 + 2B scale_f16); else 10 B/blk64 */
#define SCAR_ENGRAM_FLAG_KNOWN_MASK      0x0001u
#define SCAR_ENGRAM_MAX_HEADS            32u
#define SCAR_ENGRAM_MAX_ROW_DIM          65536u
#define SCAR_ENGRAM_MAX_META_BYTES       ((3u + 2u * SCAR_ENGRAM_MAX_HEADS) * 8u)
#define SCAR_ENGRAM_MAX_ROW_STRIDE_BYTES ((SCAR_ENGRAM_MAX_ROW_DIM / 64u) * 12u)

static inline int scar_engram_row_dim_valid(uint64_t row_dim) {
    return (row_dim >= 64ULL && row_dim <= (uint64_t)SCAR_ENGRAM_MAX_ROW_DIM && (row_dim & 63ULL) == 0ULL) ? 1 : 0;
}

static inline uint32_t scar_engram_row_stride_bytes(uint32_t row_dim, int is_multishell) {
    return (row_dim / 64u) * (is_multishell ? 12u : 10u);
}

static inline uint64_t scar_engram_meta_bytes(uint32_t num_heads) {
    return (3ULL + 2ULL * (uint64_t)num_heads) * 8ULL;
}

static inline int scar_engram_head_span_valid(int64_t hoff, int64_t hvoc, uint64_t num_entries) {
    if (hoff < 0 || hvoc <= 0) return 0;
    uint64_t uoff = (uint64_t)hoff;
    uint64_t uvoc = (uint64_t)hvoc;
    return (uoff <= num_entries && uvoc <= num_entries - uoff) ? 1 : 0;
}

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

/* Wave 2K-1: Unified O(1) SCARENG1 File Reader (delta_bytes == 0, multi-thread safe under Metal dispatch_apply_f):
 *   - Files <= mmap_max_bytes (64 MiB default): zero-allocation ScarMmapView + ScarEngramView fast path.
 *   - Files >  mmap_max_bytes (e.g. 3.58 GiB Qwen4 Engram): F_NOCACHE=1 + F_RDAHEAD=0 pread() backed by a fixed
 *     pre-allocated 4-way set-associative packed-row cache (32 MiB default, 64 striped locks), eliminating 16 KiB
 *     VM page UBC amplification on 16 GB Apple Silicon Macs while preserving 0.0-ULP decode & streaming CRC32. */
#define SCAR_ENGRAM_READER_DEFAULT_MMAP_MAX_BYTES  (64ULL * 1024ULL * 1024ULL)
#define SCAR_ENGRAM_READER_DEFAULT_CACHE_BYTES     (32ULL * 1024ULL * 1024ULL)

typedef struct {
    ScarEngramView view;        /* Validated hdr + multipliers + head_offsets + head_vocab_sizes (data_ptr != NULL iff mmap) */
    ScarMmapView   mm;          /* Active when file_len <= mmap_max_bytes (or fallback); mm.fd = -1 otherwise */
    int            fd;          /* Dedicated regular-file fd >= 0 when staged or cached pread mode is active; -1 otherwise */
    int            use_cache;   /* 1 = fixed O(1) 4-way F_NOCACHE packed-row cache active; 0 = view mmap mode */
    void*          cache_impl;  /* Opaque ScarEngramRowCache* allocated once at open() (zero dynamic growth!) */
    uint64_t       file_len;    /* Validated regular-file byte length captured once at fd open (anti-TOCTOU) */
} ScarEngramReader;

#ifdef __cplusplus
#define SCAR_ENGRAM_READER_INIT { {}, SCAR_MMAP_VIEW_INIT, -1, 0, nullptr, 0ULL }
#else
#define SCAR_ENGRAM_READER_INIT \
    { { NULL, 0u, { {0}, 0u, 0u, 0u, 0u, 0u, 0u, 0ULL, 0ULL, 0ULL, 0u, 0u }, {0}, {0}, {0}, NULL }, \
      SCAR_MMAP_VIEW_INIT, -1, 0, NULL, 0ULL }
#endif

static inline void scar_engram_reader_init(ScarEngramReader* r) {
    if (r == NULL) return;
    memset(r, 0, sizeof(*r));
    scar_mmap_view_init(&r->mm);
    r->fd = -1;
}

/* Single-source O(1) N-gram head row index resolver shared by step & LBA-coalesced batch decoders. */
static inline int scar_engram_resolve_step_rows_u64(
    const ScarEngramView* ev,
    const uint32_t tok_hist[3],
    uint64_t out_rows[SCAR_ENGRAM_MAX_HEADS]
) {
    if (ev == NULL || tok_hist == NULL || out_rows == NULL) return -1;
    const uint32_t nh = ev->hdr.num_heads;
    const uint32_t rd = ev->hdr.row_dim;
    if (nh == 0u || nh > SCAR_ENGRAM_MAX_HEADS || !scar_engram_row_dim_valid(rd) ||
        (ev->hdr.ngram_size != 2u && ev->hdr.ngram_size != 3u) ||
        ev->hdr.num_entries == 0ULL) {
        return -1;
    }
    const uint32_t n_orders = (ev->hdr.ngram_size > 1u) ? (ev->hdr.ngram_size - 1u) : 1u;
    const uint32_t heads_per_ngram = (nh >= n_orders) ? (nh / n_orders) : 1u;
    for (uint32_t h = 0u; h < nh; ++h) {
        if (!scar_engram_head_span_valid(ev->head_offsets[h], ev->head_vocab_sizes[h], ev->hdr.num_entries)) {
            return -1;
        }
        const uint64_t base_off = (uint64_t)ev->head_offsets[h];
        const uint64_t hvoc_u64 = (uint64_t)ev->head_vocab_sizes[h];
        uint32_t ngram_n = 2u + (h / heads_per_ngram);
        if (ngram_n > ev->hdr.ngram_size) ngram_n = ev->hdr.ngram_size;
        const uint64_t rel_idx = scar_core_engram_ngram_hash_u64(
            tok_hist[0], tok_hist[1], tok_hist[2],
            ngram_n,
            (uint64_t)ev->multipliers[0], (uint64_t)ev->multipliers[1], (uint64_t)ev->multipliers[2],
            0ULL, hvoc_u64);
        out_rows[h] = base_off + rel_idx;
    }
    return 0;
}

/* Wave 2K-2 two-stage single-FD anti-TOCTOU open (stage_hdr validates Law-1 hdr+meta on 1 opened fd;
 * finalize_open selects mmap vs 32 MiB F_NOCACHE row cache once exact GPU RWSS headroom is known). */
int scar_engram_reader_stage_hdr(const char* path, ScarEngramReader* out_reader);
int scar_engram_reader_finalize_open(
    ScarEngramReader* reader,
    int verify_crc,
    uint64_t mmap_max_bytes,
    size_t cache_budget_bytes
);
int scar_engram_reader_open_ex(
    const char* path,
    int verify_crc,
    uint64_t mmap_max_bytes,
    size_t cache_budget_bytes,
    ScarEngramReader* out_reader
);
int scar_engram_reader_open(const char* path, int verify_crc, ScarEngramReader* out_reader);
int scar_engram_reader_decode_row_o1_f32(const ScarEngramReader* reader, uint64_t row_idx, float* out_row);
int scar_qw4_decode_engram_reader_batch_f32(
    const ScarEngramReader* er,
    const uint32_t* tok_hists_3xS,
    uint32_t num_steps,
    float* out_cat_SxED
);
void scar_engram_reader_close(ScarEngramReader* reader);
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

/* Streaming 64-bit atomic SCARENG1 writer for 3.20–3.84 GB (160M rows) tables in < 16 MB RAM. */
typedef struct {
    int                fd;
    char               tmp_path[1024];
    char               dst_path[1024];
    ScarEngramHeaderV1 hdr;
    uint64_t           rows_written;
    uint64_t           cur_offset;
    uint32_t           running_payload_crc;
} ScarEngramStreamWriter;

int scar_engram_writer_begin(
    ScarEngramStreamWriter* w,
    const char* dst_path,
    uint32_t row_dim,
    int use_multishell,
    uint32_t num_heads,
    uint32_t ngram_size,
    uint64_t num_entries,
    const int64_t multipliers[3],
    const int64_t* head_offsets,
    const int64_t* head_vocab_sizes
);
int scar_engram_writer_append_rows_f32(
    ScarEngramStreamWriter* w,
    const float* rows_f32,
    uint64_t num_rows
);
int  scar_engram_writer_commit(ScarEngramStreamWriter* w);
void scar_engram_writer_abort(ScarEngramStreamWriter* w);

/* ============================================================================
 * 3. SCARBPE1 — 64B-Aligned Binary uint32_t External BPE Container (Zero JSON)
 * ============================================================================ */

#define SCAR_BPE_MAGIC               "SCARBPE1"
#define SCAR_BPE_VERSION             1u
#define SCAR_BPE_MAX_VOCAB           1000000u
#define SCAR_BPE_MAX_MERGES          2000000u
#define SCAR_BPE_MAX_TOK_LEN         4096u
typedef char scar_assert_bpe_vocab_20b[(SCAR_BPE_MAX_VOCAB <= (1u << 20)) ? 1 : -1];
typedef char scar_assert_bpe_merges_21b[(SCAR_BPE_MAX_MERGES < (1u << 21)) ? 1 : -1];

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

struct ScarBpeEncodeCache;

typedef struct {
    const uint8_t*                   base_ptr;
    size_t                           byte_len;
    ScarBpeHeaderV1                  hdr;
    const uint8_t*                   offsets_ptr; /* uint32_t[vocab_size + 1] */
    const uint8_t*                   strings_ptr; /* uint8_t[strings_len] */
    const uint8_t*                   merges_ptr;  /* ScarBpeMergeEntry[num_merges] */
    const struct ScarBpeEncodeCache* encode_cache; /* Optional persistent immutable encode cache (build_cache/free_cache) */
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
/* Wave U1: Builds/frees an immutable 61-bit packed merge hash + byte_to_tok + special-token encode cache on
 * an already-bound ScarBpeView (eliminates per-call ~15 ms / 8 MiB rebuild in scar_bpe_encode_*; 4 MiB RAM).
 * Call scar_bpe_view_free_cache() BEFORE closing the backing mmap! Safe to call free_cache on NULL/uncached views. */
int  scar_bpe_view_build_cache(ScarBpeView* view);
void scar_bpe_view_free_cache(ScarBpeView* view);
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
/* Single-pass bounded BPE encode returning an owned uint32_t token buffer (caller free()s *out_ids).
 * Returns:
 *    0 : success (*out_ids allocated with 1 <= *out_len <= max_tokens)
 *   -2 : encoded token count exceeds max_tokens
 *   -3 : empty or unencodable input (text_len == 0 or missing single-byte token in SCARBPE1)
 *   -1 : invalid view/output args, OOM, or overflow */
int scar_bpe_encode_alloc_capped(
    const ScarBpeView* view,
    const uint8_t* text,
    size_t text_len,
    size_t max_tokens,
    uint32_t** out_ids,
    size_t* out_len
);

/* Offline HuggingFace tokenizer.json -> SCARBPE1 binary converter (zero JSON at runtime).
 * Supports both legacy "a b" and HF v0.20+ ["a","b"] merges, GPT-2 byte_to_unicode inverse on
 * model.vocab/merges (never on raw UTF-8 added_tokens), and optional vocab_size tail holes.
 * Allocates exact sealed SCARBPE1 buffer into *out_buf / *out_len (caller free()s *out_buf). */
int scar_bpe_convert_hf_tokenizer_json(
    const uint8_t* json_bytes,
    size_t json_len,
    uint32_t bos_id,
    uint32_t eos_id,
    uint32_t min_vocab_size,
    int decode_gpt2_byte_level,
    uint8_t** out_buf,
    size_t* out_len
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
int  scar_safetensors_read_slice_f32(
    const ScarSafetensorsView* view,
    const ScarSafetensorsTensorInfo* info,
    uint64_t elem_offset,
    size_t elem_count,
    float* out_f32
);
int  scar_safetensors_read_f32(
    const ScarSafetensorsView* view,
    const ScarSafetensorsTensorInfo* info,
    float* out_f32,
    size_t out_numel_cap
);
int  scar_safetensors_read_i64(
    const ScarSafetensorsView* view,
    const ScarSafetensorsTensorInfo* info,
    int64_t* out_i64,
    size_t out_numel_cap
);

/* ============================================================================
 * 5. SCARQW4S — 64B-Aligned Binary O(1) State Snapshot Container (Law 1)
 *    Cross-backend portable (C99 <-> Apple Metal) with strict model/config
 *    geometry hash binding, causal step_idx invariants, CRC32 integrity,
 *    and explicit exclusion of external .uscar v2 (preserves GDPR 0x00 wipe).
 * ============================================================================ */

#define SCAR_QW4_STATE_MAGIC               "SCARQW4S"
#define SCAR_QW4_STATE_VERSION             1u
#define SCAR_QW4_STATE_VERSION_V2          2u
#define SCAR_QW4_STATE_FLAG_HAS_ENGRAM     0x0001u
#define SCAR_QW4_STATE_FLAG_RING_FP16      0x0002u /* v2 only (Stage 2D-2): 2^E-equilibrated FP16 Ring K/V */
#define SCAR_QW4_STATE_FLAG_RING_ELASTIC   0x0004u /* v2 only (Stage 2D-3/2M-2): 2-Zone elastic Bank-0 / EPHEMERAL ThinkRing eviction (order via ring_birth) */
#define SCAR_QW4_STATE_FLAG_HAS_RING_TAG   0x0008u /* v2 only (Stage 2D-2): ArtifactRing ring_tag[persisted] */
#define SCAR_QW4_STATE_FLAG_BIORTH_SLIM    0x0010u /* v2 only (Wave 2H-1): packed uint32 sc_biorth_knorm, zero sc_bkr/sc_bp */
#define SCAR_QW4_STATE_FLAG_BIORTH_FP16    0x0020u /* v2 only (Wave 2H-2): 2^E-equilibrated FP16 Biorth K/V + sc_bkvexp */
#define SCAR_QW4_STATE_FLAG_V2_ACTIVE_MASK 0x003Fu
#define SCAR_QW4_STATE_LAYER_DN            0x0001u
#define SCAR_QW4_STATE_LAYER_SCACHE        0x0002u
#define SCAR_QW4_STATE_LAYER_PLE           0x0004u
#define SCAR_QW4_STATE_LAYER_KNOWN_MASK    0x0007u
#define SCAR_QW4_STATE_RECENT_OFFSET       128ULL
#define SCAR_QW4_STATE_DESCS_OFFSET        384ULL
/* Fixed v1/v2 wire upper bound on step_idx (decoupled from SCAR_QW4_PREFILL_MAX_BATCH so raising B_max never breaks SCARQW4S). */
#define SCAR_QW4_STATE_MAX_STEP_IDX        ((uint64_t)UINT32_MAX - 32ULL)

/* Wave 2D-0: SCARQW4S v2 keeps the exact 128B header layout [0..111] & [120..127] as v1 so SCARQW4P v1 & PrefixCache
 * read step_idx / model_geom_hash seamlessly. v2 packs bank metadata into reserved[0] and bank_spec_offset into reserved[1]. */
static inline uint32_t scar_qw4_state_v2_pack_rsv0(uint32_t num_banks, uint32_t persisted_slots, uint32_t biorth_buckets) {
    return (num_banks & 0xFFu) | ((persisted_slots & 0xFFFFu) << 8) | ((biorth_buckets & 0xFFu) << 24);
}
static inline uint32_t scar_qw4_state_v2_num_banks(uint32_t rsv0) { return rsv0 & 0xFFu; }
static inline uint32_t scar_qw4_state_v2_persisted_slots(uint32_t rsv0) { return (rsv0 >> 8) & 0xFFFFu; }
static inline uint32_t scar_qw4_state_v2_biorth_buckets(uint32_t rsv0) { return (rsv0 >> 24) & 0xFFu; }

typedef struct {
    char     magic[8];           /* "SCARQW4S" */
    uint32_t version;            /* 1 */
    uint32_t flags;              /* SCAR_QW4_STATE_FLAG_* */
    uint32_t d_model;
    uint32_t num_layers;
    uint32_t vocab_size;
    uint32_t hc_count;
    uint32_t deltanet_layers;
    uint32_t scache_layers;
    uint32_t ring_len;
    uint32_t biorth_slots;
    uint32_t sink_len;
    uint32_t recent_len;         /* <= SCAR_QW4_RECENT_RING_CAP (64) */
    uint32_t recent_pos;         /* <  SCAR_QW4_RECENT_RING_CAP (64) */
    uint32_t ple_tok_hist[3];    /* each < vocab_size */
    uint64_t step_idx;           /* Exact monotonic step index */
    uint64_t model_geom_hash;    /* Deterministic FNV1a-64 over weights/config/layer geometry */
    uint64_t layer_descs_offset; /* SCAR_QW4_STATE_DESCS_OFFSET (384) */
    uint64_t payload_offset;     /* 64B-aligned start of per-layer state payloads */
    uint64_t total_bytes;        /* 64B-aligned total snapshot size in bytes */
    uint32_t reserved[2];        /* Must be 0 */
    uint32_t payload_crc32;      /* CRC32 over bytes [128 .. total_bytes) */
    uint32_t hdr_crc32;          /* CRC32 over bytes [0 .. 124) */
} ScarQw4StateHeaderV1;
typedef char scar_assert_qw4_state_hdr_128b[(sizeof(ScarQw4StateHeaderV1) == 128) ? 1 : -1];

typedef struct {
    uint32_t layer_idx;
    uint32_t layer_flags;        /* SCAR_QW4_STATE_LAYER_* */
    uint32_t dn_num_v_heads;
    uint32_t dn_k_dim;
    uint32_t dn_v_dim;
    uint32_t dn_conv_k;
    uint32_t dn_qkv_total;
    uint32_t dn_conv_pos;
    uint32_t qsa_kv_out;
    uint32_t qsa_n_kv;
    uint32_t qsa_hd;
    uint32_t qsa_sub_d;
    uint32_t sc_ring_pos;
    uint32_t sc_ring_valid;
    uint32_t sc_sink_count;
    uint32_t sc_evicted;
    uint32_t ple_conv_ring_len;
    uint32_t ple_proj_rows;
    uint32_t ple_conv_pos;
    uint32_t reserved0;          /* Must be 0 */
    uint64_t payload_offset;     /* 64B-aligned offset relative to start of snapshot */
    uint64_t payload_bytes;      /* 64B-aligned byte length of this layer's payload */
    uint64_t reserved[4];        /* Must be 0 */
} ScarQw4StateLayerDescV1;
typedef char scar_assert_qw4_state_ldesc_128b[(sizeof(ScarQw4StateLayerDescV1) == 128) ? 1 : -1];

/* Wave 2D-2 DRY: Single-source 64B-aligned per-layer segment layout inside a SCARQW4S v1/v2 payload
 * (shared by pack, validate, load, SCARQW4P v2/v3 verification, and Law-1 adversarial tests). */
typedef struct {
    uint64_t dn_conv_off,     dn_conv_bytes;
    uint64_t dn_state_off,    dn_state_bytes;
    uint64_t sc_wfast_off,    sc_wfast_bytes;
    uint64_t sc_rk_off,       sc_rk_bytes;
    uint64_t sc_rv_off,       sc_rv_bytes;
    uint64_t sc_ra_off,       sc_ra_bytes;
    uint64_t sc_sk_off,       sc_sk_bytes;
    uint64_t sc_sv_off,       sc_sv_bytes;
    uint64_t sc_bk_off,       sc_bk_bytes;
    uint64_t sc_bknorm_off,   sc_bknorm_bytes;  /* Wave 2H-1 BIORTH_SLIM: [n_kv * biorth_slots] packed uint32 2^E norm */
    uint64_t sc_bv_off,       sc_bv_bytes;
    uint64_t sc_bsal_off,     sc_bsal_bytes;
    uint64_t sc_bbirth_off,   sc_bbirth_bytes;
    uint64_t sc_buloo_off,    sc_buloo_bytes;
    uint64_t sc_battn_off,    sc_battn_bytes;
    uint64_t sc_bcnt_off,     sc_bcnt_bytes;
    uint64_t sc_sema_off,     sc_sema_bytes;
    uint64_t sc_rbirth_off,   sc_rbirth_bytes;  /* v2 only when num_ring_banks >= 2 || RING_ELASTIC: [persisted_slots] u32 */
    uint64_t sc_bstate_off,   sc_bstate_bytes;  /* v2 only when num_ring_banks >= 2: [num_ring_banks * 4] u32 */
    uint64_t sc_rtag_off,     sc_rtag_bytes;    /* v2 only when HAS_RING_TAG: [persisted_slots] u32 */
    uint64_t sc_rkvexp_off,   sc_rkvexp_bytes;  /* v2 only when RING_FP16: [n_kv * persisted_slots] u32 */
    uint64_t sc_bkvexp_off,   sc_bkvexp_bytes;  /* v2 only when BIORTH_FP16: [n_kv * biorth_slots] u32 */
    uint64_t ple_conv_off,    ple_conv_bytes;
    uint64_t total_layer_bytes;
} ScarQw4StateLayerLayout;

int scar_qw4_state_calc_layer_layout(
    const ScarQw4StateHeaderV1* hdr,
    const ScarQw4StateLayerDescV1* ld,
    ScarQw4StateLayerLayout* out_lay
);

/* Standalone Law-1 fail-closed validator for a SCARQW4S v1 snapshot buffer.
 * Verifies magic, version, flags, reserved==0, hdr_crc32, total_bytes, 64B alignment,
 * disjoint layer payload spans, optional payload_crc32, and global/layer index bounds. */
int scar_qw4_state_validate_buf(
    const uint8_t* buf,
    size_t byte_len,
    int verify_crc,
    ScarQw4StateHeaderV1* out_hdr_opt
);

/* ============================================================================
 * 6. SCARQW4P — 64B-Aligned Self-Contained Disk Prefix Snapshot Container (Law 1)
 *    Atomically pairs exact uint32_t token prefix + embedded SCARQW4S v1 state +
 *    live .uscar v2 state fingerprint for instant (< 50 ms) warm restarts and
 *    offline/online GDPR 0x00 invalidation.
 * ============================================================================ */

#define SCAR_QW4_PREFIX_CACHE_MAX_TOKENS 262144u
#define SCAR_QW4_DISK_PREFIX_MAGIC       "SCARQW4P"
#define SCAR_QW4_DISK_PREFIX_VERSION     1u
#define SCAR_QW4_DISK_PREFIX_VERSION_V2  2u /* Wave 2D-1: pairs (tokens_le[4*n] || route_ids[n]) with SCARQW4S v2 */
#define SCAR_QW4_DISK_PREFIX_VERSION_V3  3u /* Wave 2D-2: pairs (tokens_le[4*n] || route_ids[n] || route_tags_le[4*n]) with SCARQW4S v2 HAS_RING_TAG */

/* Wave 2D-2/2H-1 DRY: Single-source bijective SCARQW4S v2 (BIORTH_SLIM) -> SCARQW4P version resolver & key-bytes calculator.
 *   v1 (4*n): SCARQW4S v2 | BIORTH_SLIM with num_banks == 1 && !HAS_RING_TAG
 *   v2 (5*n): SCARQW4S v2 | BIORTH_SLIM with num_banks >= 2 && !HAS_RING_TAG
 *   v3 (9*n): SCARQW4S v2 | BIORTH_SLIM with num_banks >= 2 && HAS_RING_TAG */
static inline uint32_t scar_qw4_disk_prefix_expected_version(const ScarQw4StateHeaderV1* shdr) {
    if (shdr == NULL) return 0u;
    if (shdr->version != SCAR_QW4_STATE_VERSION_V2 ||
        (shdr->flags & SCAR_QW4_STATE_FLAG_BIORTH_SLIM) == 0u) {
        return 0u;
    }
    uint32_t nb = scar_qw4_state_v2_num_banks(shdr->reserved[0]);
    int has_tag = ((shdr->flags & SCAR_QW4_STATE_FLAG_HAS_RING_TAG) != 0u) ? 1 : 0;
    if (nb == 1u) return has_tag ? 0u : SCAR_QW4_DISK_PREFIX_VERSION;
    if (nb >= 2u && nb <= SCAR_QW4_MAX_RING_BANKS) {
        return has_tag ? SCAR_QW4_DISK_PREFIX_VERSION_V3 : SCAR_QW4_DISK_PREFIX_VERSION_V2;
    }
    return 0u;
}

static inline uint64_t scar_qw4_disk_prefix_key_bytes_u64(uint32_t version, uint32_t n_tokens) {
    if (version == SCAR_QW4_DISK_PREFIX_VERSION)    return (uint64_t)n_tokens * 4ULL;
    if (version == SCAR_QW4_DISK_PREFIX_VERSION_V2) return (uint64_t)n_tokens * 5ULL;
    if (version == SCAR_QW4_DISK_PREFIX_VERSION_V3) return (uint64_t)n_tokens * 9ULL;
    return 0ULL;
}

typedef struct {
    char     magic[8];          /* "SCARQW4P" (off 0) */
    uint32_t version;           /* 1 (4*n), 2 (5*n: tokens||routes), or 3 (9*n: tokens||routes||tags) (off 8) */
    uint32_t tokens_crc32;      /* CRC32 over raw key bytes [64..64+key_bytes) (off 12) */
    uint32_t n_tokens;          /* 1..SCAR_QW4_PREFIX_CACHE_MAX_TOKENS (off 16) */
    uint32_t snap_offset;       /* Exact 64B-aligned offset of embedded SCARQW4S v1/v2 payload (off 20) */
    uint64_t tok_hash;          /* scar_hash_bytes_fnv1a64 over key bytes [64..64+key_bytes) (off 24) */
    uint64_t model_geom_hash;   /* Matches inner SCARQW4S model_geom_hash (off 32) */
    uint64_t uscar_fingerprint; /* 0 if detached; live uscar_v2_compute_state_fingerprint (off 40) */
    uint64_t snap_len;          /* Exact inner SCARQW4S total_bytes (64B-aligned) (off 48) */
    uint32_t payload_crc32;     /* CRC32 over bytes [64 .. total_bytes) (off 56) */
    uint32_t hdr_crc32;         /* CRC32 over bytes [0 .. 60) (off 60) */
} ScarQw4DiskPrefixHeaderV1;
typedef char scar_assert_qw4_disk_pfx_hdr_64b[(sizeof(ScarQw4DiskPrefixHeaderV1) == 64) ? 1 : -1];

size_t scar_qw4_disk_prefix_calc_total_bytes_ex(uint32_t n_tokens, int has_routes, int has_tags, size_t snap_len);
/* Wave 2H-1 DRY: Zero-copy SCARQW4P preamble builder (64B header + key + zero-pad, incremental CRC32 over snap_buf). */
int    scar_qw4_disk_prefix_prepare_preamble_ex(
    const uint32_t* tokens,
    const uint8_t* route_ids_opt,
    const uint32_t* route_tags_opt,
    uint32_t n_tokens,
    const uint8_t* snap_buf,
    size_t snap_len,
    uint64_t uscar_fingerprint,
    uint8_t* preamble_dst,
    size_t preamble_cap,
    size_t* out_preamble_len,
    ScarQw4DiskPrefixHeaderV1* out_hdr_opt
);
int    scar_qw4_disk_prefix_pack_buf_ex(
    const uint32_t* tokens,
    const uint8_t* route_ids_opt,
    const uint32_t* route_tags_opt,
    uint32_t n_tokens,
    const uint8_t* snap_buf,
    size_t snap_len,
    uint64_t uscar_fingerprint,
    uint8_t* dst,
    size_t dst_cap,
    size_t* out_written
);
int    scar_qw4_disk_prefix_validate_header(
    const uint8_t* hdr_buf,
    size_t hdr_len,
    uint64_t total_file_len,
    ScarQw4DiskPrefixHeaderV1* out_hdr
);
int    scar_qw4_disk_prefix_validate_buf(
    const uint8_t* buf,
    size_t byte_len,
    int verify_crc,
    ScarQw4DiskPrefixHeaderV1* out_hdr_opt,
    ScarQw4StateHeaderV1* out_state_hdr_opt
);

/* ============================================================================
 * 7. SCARQW4C — 64B-Aligned Empirical MoE Channel RMS & Router Mass Container (Law 1)
 *    Stores per-layer upstream channel RMS [num_layers * d_model] and Tsallis-1.5
 *    Top-K router probability mass [num_layers * num_experts] for calibrated
 *    Zero-SSD SC2DSCAR v2 conversion & --from-qw4 transcoding.
 * ============================================================================ */

#define SCAR_QW4_CALIB_MAGIC       "SCARQW4C"
#define SCAR_QW4_CALIB_VERSION     1u
#define SCAR_QW4_CALIB_MAX_TOKENS  8192u

/* Single-source SCARQW4C geometry validator shared by collect_calib_stats, pack_to_buf, and view_bind. */
static inline int scar_qw4_calib_geom_valid(
    uint32_t num_layers,
    uint32_t d_model,
    uint32_t num_experts,
    uint32_t num_tokens
) {
    return (num_layers > 0u && num_layers <= SCAR_QW4_MAX_LAYERS &&
            d_model >= 64u && (d_model & 63u) == 0u && d_model <= SCAR_QW4_MAX_DIM &&
            num_experts <= SCAR_QW4_MAX_EXPERTS &&
            num_tokens > 0u && num_tokens <= SCAR_QW4_CALIB_MAX_TOKENS) ? 1 : 0;
}

typedef struct {
    char     magic[8];        /* "SCARQW4C" (off 0) */
    uint32_t version;         /* 1 (off 8) */
    uint32_t flags;           /* Must be 0 (off 12 — explicit zero-checked, zero implicit padding) */
    uint32_t num_layers;      /* 1..SCAR_QW4_MAX_LAYERS (off 16) */
    uint32_t d_model;         /* Multiple of 64 in 64..SCAR_QW4_MAX_DIM (off 20) */
    uint32_t num_experts;     /* 0..SCAR_QW4_MAX_EXPERTS (off 24) */
    uint32_t num_tokens;      /* 1..SCAR_QW4_CALIB_MAX_TOKENS (off 28) */
    uint64_t gu_rms_offset;   /* 64B-aligned offset to float[num_layers * d_model] (off 32) */
    uint64_t exp_mass_offset; /* 64B-aligned offset to float[num_layers * num_experts] (0 if num_experts==0) (off 40) */
    uint64_t total_bytes;     /* 64B-aligned total file size (off 48) */
    uint32_t payload_crc32;   /* CRC32 over bytes [64 .. total_bytes) (off 56) */
    uint32_t hdr_crc32;       /* CRC32 over bytes [0 .. 60) (off 60) */
} ScarQw4CalibHeaderV1;
typedef char scar_assert_qw4_calib_hdr_64b[(sizeof(ScarQw4CalibHeaderV1) == 64) ? 1 : -1];

typedef struct {
    const uint8_t*       base_ptr;
    size_t               byte_len;
    ScarQw4CalibHeaderV1 hdr;
    const float*         gu_col_rms; /* [num_layers * d_model] */
    const float*         exp_mass;   /* [num_layers * num_experts] or NULL when num_experts == 0 */
} ScarQw4CalibView;

size_t scar_qw4_calib_pack_to_buf(
    uint32_t num_layers,
    uint32_t d_model,
    uint32_t num_experts,
    uint32_t num_tokens,
    const float* gu_col_rms,
    const float* exp_mass_opt,
    uint8_t* dst,
    size_t dst_cap
);
int scar_qw4_calib_write_file_atomic(
    const char* dst_path,
    uint32_t num_layers,
    uint32_t d_model,
    uint32_t num_experts,
    uint32_t num_tokens,
    const float* gu_col_rms,
    const float* exp_mass_opt
);
int scar_qw4_calib_view_bind(
    const uint8_t* base,
    size_t byte_len,
    int verify_crc,
    ScarQw4CalibView* out_view
);

#ifdef __cplusplus
}
#endif

#endif /* SCAR_QW4_CONTAINERS_H */
