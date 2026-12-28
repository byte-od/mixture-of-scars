/*
 * native/include/scar_containers.h
 *
 * 64-Byte Aligned Zero-JSON / Zero-Pickle Binary Container Layouts + CRC32 + mmap Contracts:
 *   1. .scar v6       ("SCARv6\0\0") — Gosset E8 / D4 VQ4 + Sterbenz-Dekker 2^E + Zero-Bleed uint64 masks
 *   2. .sfield.scar   ("SCARFDv9")   — Zero-JSON 64B-descriptor model container (+ optional UVV plastic appendix)
 *   3. .uscar v2      ("USCARv2\0")  — Hierarchical Gosset E8 O(1) mmap cartridge store + <1ms GDPR 0x00 wipe
 *   4. .scarshard     ("SCSHARD1")   — Zero-GIL mmap streaming UTF-8 byte shards (2K..32K+ horizons)
 *   5. .stel          ("SCARTEL1")   — Parameterized binary device-to-disk telemetry ring
 *   6. Zarr v3 C API  ("SZR6")       — Standalone bytes-to-bytes Zarr v3 codec descriptor
 */

#ifndef SCAR_CONTAINERS_H
#define SCAR_CONTAINERS_H

#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include "scar_gpu_abi_structs.inc"

#ifdef __cplusplus
extern "C" {
#endif

#define SCAR_ALIGN64(x) (((size_t)(x) + 63ULL) & ~63ULL)
#define SCAR_ALIGN64_U64(x) (((uint64_t)(x) + 63ULL) & ~63ULL)

/* Overflow-safe 64-byte pointer/address upward alignment (shared by C99/C++20/CUDA) */
static inline int scar_align64_uptr(uintptr_t addr, uintptr_t* out_aligned) {
    if (out_aligned == NULL || addr > UINTPTR_MAX - (uintptr_t)63u) return -1;
    *out_aligned = (addr + (uintptr_t)63u) & ~(uintptr_t)63u;
    return 0;
}

/* Overflow-free byte-range overlap check for pointer aliasing guards (C99/C++20/CUDA). */
static inline int scar_byte_ranges_overlap(const void* a, size_t an, const void* b, size_t bn) {
    if (a == NULL || b == NULL || an == 0u || bn == 0u) return 0;
    uintptr_t a0 = (uintptr_t)a;
    uintptr_t b0 = (uintptr_t)b;
    return (a0 < b0) ? ((b0 - a0) < an) : ((a0 - b0) < bn);
}

/* ============================================================================
 * 1. Hardware/Table CRC32 & Mmap Handle
 * ============================================================================ */

uint32_t scar_crc32_compute(const void* data, size_t len, uint32_t seed);

typedef struct {
    void*    base_ptr;
    size_t   byte_len;
    int      fd;
    int      writable;
} ScarMmapView;

#ifdef __cplusplus
#define SCAR_MMAP_VIEW_INIT { nullptr, 0u, -1, 0 }
#else
#define SCAR_MMAP_VIEW_INIT { NULL, 0u, -1, 0 }
#endif

static inline void scar_mmap_view_init(ScarMmapView* v) {
    if (v == NULL) return;
    memset(v, 0, sizeof(*v));
    v->fd = -1;
}

int  scar_mmap_adopt_fd(int fd, uint64_t sz64, int writable, ScarMmapView* out_view);
int  scar_mmap_open(const char* path, int writable, ScarMmapView* out_view);
void scar_mmap_close(ScarMmapView* view);

/* Shared temporary directory resolver honoring SCAR_TEST_TMPDIR -> /tmp -> TMPDIR -> build/test_tmp */
#if defined(__GNUC__) || defined(__clang__)
#define SCAR_PRINTF_FMT(fmt_idx, arg_idx) __attribute__((format(printf, fmt_idx, arg_idx)))
#else
#define SCAR_PRINTF_FMT(fmt_idx, arg_idx)
#endif

const char* scar_resolve_tmpdir(void);
int         scar_make_tmp_path(char* out_path, size_t out_cap, const char* filename);
int         scar_fmt_tmp_path(char* out_path, size_t out_cap, const char* fmt, ...) SCAR_PRINTF_FMT(3, 4);

/* ============================================================================
 * 2. .scar v6 Block Codec Container ("SCARv6\0\0", 64 bytes)
 *    + Optional 2D Unified Scar Extension Header ("SC2DSCAR", 64 bytes at offset 64)
 * ============================================================================ */

#define SCAR_V6_FLAG_ZERO_MASK     0x01u
#define SCAR_V6_FLAG_NAN_MASK      0x02u
#define SCAR_V6_FLAG_F32_SPIKE     0x04u
#define SCAR_V6_FLAG_HAS_EXP2E     0x08u
#define SCAR_V6_FLAG_2D_SCAR       0x10u
#define SCAR_V6_FLAG_NEG_ZERO_MASK 0x20u
#define SCAR_V6_FLAG_RAW_BYPASS    0x40u /* Anti-bloat raw IEEE-754 float32 payload (1D .scar v6 & SC2DSCAR v3 only; v2 uses subflags2d) */

typedef struct {
    char     magic[8];          /* "SCARv6\0\0" */
    uint32_t version;           /* 6 */
    uint32_t codec_mode;        /* 0 = D4_VQ4 (2 bpw), 1 = GOSSET_E8 (1 bpw) */
    uint32_t num_blocks;        /* Number of 64-float blocks */
    uint32_t orig_numel;        /* Exact float count before 64-padding */
    uint32_t num_spikes;        /* Exact 0-ULP / bounded-error spike count */
    uint32_t flags;             /* Zero-mask / NaN-mask / F32-spike / 2D-scar flags (low 16b) + exp_u16 (high 16b) */
    float    global_scale_2e;   /* Exact 2^E global power-of-two base */
    uint32_t codes_offset;      /* 64B-aligned offset to codes_u8 / codes_u32 */
    float    max_rel_err;       /* Bounded error contract */
    uint32_t scales_offset;     /* 64B-aligned offset to block scales */
    uint32_t masks_offset;      /* 64B-aligned offset to uint64 zero/NaN bitmasks */
    uint32_t spikes_offset;     /* 64B-aligned offset to sparse spikes */
    uint32_t payload_crc32;     /* CRC32 over payload [64 .. EOF) */
    uint32_t hdr_crc32;         /* CRC32 over bytes [0 .. 59] */
} ScarContainerHeaderV6;

/* Static size check: 64 bytes */
typedef char scar_assert_hdr_v6_64b[(sizeof(ScarContainerHeaderV6) == 64) ? 1 : -1];

/* Named reserved[] slot indices for core SC2DSCAR v3 (version2d == 3u).
 * Note: version2d == 2u is canonically owned by scar_scientific_2d.c (which uses reserved[0..5]
 * for subflags/padded_cols/gamma_off/zmask_off/nzero_off/spikes_off); keep reserved[6] intact! */
#define SCAR_V6_2D_V3_ROW_DEQ_IDX     0u
#define SCAR_V6_2D_V3_GAMMA_OFF_IDX   1u
#define SCAR_V6_2D_V3_PADDED_COLS_IDX 2u

typedef struct {
    char     magic2d[8];        /* "SC2DSCAR" */
    uint32_t version2d;         /* 1 = legacy col-only, 2 = scientific scar_sci2d, 3 = core bilateral Ruiz+per-rank */
    uint32_t rows;              /* R >= 1 */
    uint32_t cols;              /* C >= 1, R * C == hdr.orig_numel */
    uint32_t scar_rank;         /* r_eff in [0 .. 64] */
    float    gamma_scar;        /* v1: joint gamma; v2/v3: gamma_ranks[0] (0.0f when scar_rank == 0) */
    uint32_t deq_offset;        /* 64B-aligned offset to col_deq (v1/v3) or row+col deq (v2) */
    uint32_t ta_offset;         /* 64B-aligned offset to 2-bit TA [scar_rank, (cols+3)>>2] (0 if scar_rank == 0) */
    uint32_t tb_offset;         /* 64B-aligned offset to 2-bit TB [rows, (scar_rank+3)>>2] (0 if scar_rank == 0) */
    uint32_t reserved[6];       /* v1: all 0; v2: sci2d ext offsets; v3: [0]=row_deq_off,[1]=gamma_off,[2]=padded_cols,[3..5]=0 */
} ScarV6Scar2DHeader;

typedef char scar_assert_v6_2d_hdr_64b[(sizeof(ScarV6Scar2DHeader) == 64) ? 1 : -1];

/* ============================================================================
 * 3. .sfield.scar v9 Model Container ("SCARFDv9", 64B header + 64B descriptors)
 * ============================================================================ */

enum ScarTensorKindV9 {
    SCAR_TKIND_E8_CODES    = 1, /* uint8 [O, I/8] (1.000 bpw) */
    SCAR_TKIND_TERN_PACKED = 2, /* uint8 2-bit packed ternary factors */
    SCAR_TKIND_POLE_F32    = 3, /* float32 unit-sphere pole matrix */
    SCAR_TKIND_BUF_F32     = 4, /* float32 auxiliary buffer (inv_freq, golden_u_lang, jammer) */
    SCAR_TKIND_MOS_2BIT    = 5, /* uint32/uint8 2-bit packed MoS expert bank */
    SCAR_TKIND_UVV_PLASTIC = 6  /* Optional CUDA training plastic state (Vernier + mom_q + cov) */
};

#define SCAR_SFIELD_MAGIC_V10            "SCARFD10"
#define SCAR_SFIELD_VERSION_V10          10u
#define SCAR_SFIELD_FLAG_CRYSTAL_ONLY    0x01u
#define SCAR_SFIELD_FLAG_HAS_MOS         0x02u
#define SCAR_SFIELD_FLAG_HAS_3D          0x04u
#define SCAR_SFIELD_FLAG_HAS_UVV         0x08u
#define SCAR_SFIELD_FLAG_LEAN_CORE       0x10u /* 8-Stage Sovereign Scar Lean topology (no redundant mixers/tiers) */
#define SCAR_SFIELD_FLAG_PROPER_TIME_SO2 0x20u /* Optional planar SO(2) proper-time phase (OFF by default per D1) */
#define SCAR_SFIELD_FLAG_MOS_DUAL_CONE   0x40u /* Optional Wave 6A (V2.4) Block-64 skew-orthogonal Dual-Cone MoS */
#define SCAR_SFIELD_FLAG_SCACHE_MH       0x80u /* Optional Wave M5.14b Multi-Head Block-Diagonal SCache (H=db/64, d_k_head=64) */
#define SCAR_SFIELD_FLAG_KNOWN_MASK      0xFFu /* Law-1 strict mask of known SCARFD10 header flags */

typedef struct {
    char     magic[8];          /* "SCARFD10" */
    uint32_t version;           /* 10 */
    uint32_t flags;             /* SCAR_SFIELD_FLAG_* bitmask */
    uint16_t d_form;
    uint16_t d_world;
    uint16_t d_bus;
    uint16_t d_key;
    uint16_t num_cycles;
    uint16_t num_subspaces;
    uint16_t vocab_size;
    uint16_t scar_rank;
    uint32_t num_descriptors;
    uint32_t num_mos_experts;
    uint64_t desc_offset;       /* 64 */
    uint64_t payload_offset;    /* 64B-aligned start of raw tensor slabs */
    uint32_t payload_crc32;     /* CRC32 over all descriptor + payload bytes */
    uint32_t hdr_crc32;         /* CRC32 over bytes [0 .. 59] */
} ScarFieldHeaderV9;

typedef char scar_assert_sfield_v9_64b[(sizeof(ScarFieldHeaderV9) == 64) ? 1 : -1];

typedef struct {
    uint16_t kind;              /* enum ScarTensorKindV9 */
    uint16_t layer_id;
    uint32_t rows;
    uint32_t cols;
    uint32_t rank;
    float    tau_base;
    float    gamma_scar;
    uint64_t byte_offset;       /* 64B-aligned offset from start of file (mmap bytesNoCopy ready!) */
    uint64_t byte_len;
    uint32_t tensor_crc32;
    char     name[20];          /* Fixed ASCII tag, zero JSON parsing */
} ScarTensorDescV9;

typedef char scar_assert_tdesc_v9_64b[(sizeof(ScarTensorDescV9) == 64) ? 1 : -1];

/* ============================================================================
 * 4. .uscar v2 Modular Knowledge Cartridge Store ("USCARv2\0", 64B-aligned)
 *    O(1) 2-level Gosset E8 bucket routing + cached Cholesky dual poles + <1ms 0x00 wipe
 * ============================================================================ */

#define USCAR_FLAG_E8_POLE    0x01u
#define USCAR_FLAG_FP16_AB    0x02u
#define USCAR_FLAG_WIPED_0X00 0x80u

typedef struct {
    char     magic[8];          /* "USCARv2\0" */
    uint32_t version;           /* 2 */
    uint32_t flags;
    uint16_t d_world;
    uint16_t d_bus;
    uint32_t num_buckets;       /* e.g., 64 or 1024 E8/Hadamard buckets */
    uint32_t max_leaf_cap;      /* Max cartridges per bucket (<= 64, single Cholesky tile!) */
    uint32_t num_cartridges;
    uint16_t max_rank;
    uint16_t top_m_buckets;
    float    biorth_lambda;
    uint64_t dir_offset;
    uint64_t meta_offset;
    uint32_t payload_crc32;
    uint32_t hdr_crc32;         /* CRC32 over bytes [0 .. 59] */
} UScarHeaderV2;

typedef char scar_assert_uscar_hdr_64b[(sizeof(UScarHeaderV2) == 64) ? 1 : -1];

/* Single-source 64B .uscar v2 ABI structs from scar_gpu_abi_structs.inc (zero mirror copies!) */
typedef ScarGpuUScarBucketDir UScarBucketDirEntry;
typedef char scar_assert_uscar_bkt_64b[(sizeof(UScarBucketDirEntry) == 64) ? 1 : -1];

typedef ScarGpuUScarMeta UScarCartridgeMeta;
typedef char scar_assert_uscar_meta_64b[(sizeof(UScarCartridgeMeta) == 64) ? 1 : -1];

/* ============================================================================
 * 5. .scarshard ("SCSHARD1") & .stel ("SCARTEL1") Binary Containers
 * ============================================================================ */

typedef struct {
    char     magic[8];          /* "SCSHARD1" */
    uint32_t version;           /* 1 */
    uint32_t flags;
    uint64_t num_sequences;
    uint64_t total_bytes;
    uint32_t min_seq_len;
    uint32_t max_seq_len;       /* Unlocks 2K..32K+ SCache training horizons! */
    uint64_t offsets_off;       /* [num_sequences + 1] uint64_t */
    uint64_t bytes_off;         /* [total_bytes] uint8_t UTF-8 */
    uint32_t payload_crc32;
    uint32_t hdr_crc32;
} ScarShardHeaderV1;

typedef char scar_assert_shard_64b[(sizeof(ScarShardHeaderV1) == 64) ? 1 : -1];

typedef struct {
    char     magic[8];          /* "SCARTEL1" */
    uint32_t version;           /* 1 */
    uint32_t ring_capacity;     /* Parameterized, zero 64-layer or 16-MoS truncation! */
    uint32_t num_layers;
    uint32_t num_mos_experts;
    uint64_t total_steps_logged;
    uint32_t write_head;
    uint32_t frame_stride_bytes;
    uint64_t frames_offset;
    uint64_t reserved;
    uint32_t payload_crc32;
    uint32_t hdr_crc32;
} ScarTelemetryHeaderV1;

typedef char scar_assert_stel_64b[(sizeof(ScarTelemetryHeaderV1) == 64) ? 1 : -1];

/* Canonical single-source .stel training telemetry scalar layout (scalars16[0..15]) */
typedef enum {
    SCAR_STEL_LOSS_TOTAL      = 0,
    SCAR_STEL_LOSS_TSALLIS    = 1,
    SCAR_STEL_LOSS_REFLEX     = 2,
    SCAR_STEL_LOSS_VACUUM     = 3,
    SCAR_STEL_GRAD_NORM       = 4,
    SCAR_STEL_LOSS_P1_OR_NERR = 5,
    SCAR_STEL_E8_TRANSITIONS  = 6,
    SCAR_STEL_TERNARY_FLIPS   = 7,
    SCAR_STEL_GROW_PHASE      = 8,  /* 0=steady, 1=Lean P1, 2=Titan P2 */
    SCAR_STEL_VORONOI_RATE    = 9,
    SCAR_STEL_NUM_EXPERTS     = 10,
    SCAR_STEL_NUM_CYCLES      = 11,
    SCAR_STEL_RRR_DRAINS      = 12,
    SCAR_STEL_SCACHE_BYTES    = 13,
    SCAR_STEL_SCACHE_DELTA    = 14,
    SCAR_STEL_VRAM_MIB        = 15
} ScarStelTrainScalarIdx;

typedef struct {
    float loss_total;
    float loss_tsallis_cap;
    float loss_reflex;
    float loss_vacuum_0x00;
    float grad_norm;
    float loss_p1_or_norm_err;
    float e8_cell_transitions;
    float ternary_flips;
    float grow_phase;
    float voronoi_rate;
    float num_experts;
    float num_cycles;
    float rrr_online_drains;
    float scache_state_bytes;
    float scache_delta_bytes;
    float vram_mib;
} ScarStelTrainFrame;

static inline void scar_stel_pack_train_scalars16(const ScarStelTrainFrame* f, float out16[16]) {
    if (out16 == NULL) return;
    if (f == NULL) {
        for (int i = 0; i < 16; ++i) out16[i] = 0.0f;
        return;
    }
    out16[SCAR_STEL_LOSS_TOTAL]      = f->loss_total;
    out16[SCAR_STEL_LOSS_TSALLIS]    = f->loss_tsallis_cap;
    out16[SCAR_STEL_LOSS_REFLEX]     = f->loss_reflex;
    out16[SCAR_STEL_LOSS_VACUUM]     = f->loss_vacuum_0x00;
    out16[SCAR_STEL_GRAD_NORM]       = f->grad_norm;
    out16[SCAR_STEL_LOSS_P1_OR_NERR] = f->loss_p1_or_norm_err;
    out16[SCAR_STEL_E8_TRANSITIONS]  = f->e8_cell_transitions;
    out16[SCAR_STEL_TERNARY_FLIPS]   = f->ternary_flips;
    out16[SCAR_STEL_GROW_PHASE]      = f->grow_phase;
    out16[SCAR_STEL_VORONOI_RATE]    = f->voronoi_rate;
    out16[SCAR_STEL_NUM_EXPERTS]     = f->num_experts;
    out16[SCAR_STEL_NUM_CYCLES]      = f->num_cycles;
    out16[SCAR_STEL_RRR_DRAINS]      = f->rrr_online_drains;
    out16[SCAR_STEL_SCACHE_BYTES]    = f->scache_state_bytes;
    out16[SCAR_STEL_SCACHE_DELTA]    = f->scache_delta_bytes;
    out16[SCAR_STEL_VRAM_MIB]        = f->vram_mib;
}

int scar_stel_create_file(const char* path, uint32_t ring_capacity, uint32_t num_layers, uint32_t num_mos_experts);
int scar_stel_append_frame(ScarMmapView* stel_mmap, uint64_t step_idx, const float scalars16[16], const float* layer_vals, const float* mos_vals);
int scar_stel_read_latest(const ScarMmapView* stel_mmap, uint64_t* out_step, float out_scalars16[16], float* out_layers, float* out_mos);

#ifdef __cplusplus
}
#endif

#endif /* SCAR_CONTAINERS_H */
