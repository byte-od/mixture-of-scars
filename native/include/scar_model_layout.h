/*
 * native/include/scar_model_layout.h
 *
 * Canonical Shared Model Layer IDs, 2-Bit Ternary Packing, Schur 2x2 Symplectic Cayley-Woodbury
 * Math, and Deterministic Harmonic Frame Spec shared identically across:
 *   - C99 SIMD Reference Engine (src/c99/scar_engine_cpu.c)
 *   - Apple Metal Zero-Copy Engine (src/metal/scar_metal_infer.mm)
 *   - NVIDIA CUDA Titan Engine & Trainer (src/cuda/<module>.cu)
 *
 * Guarantees cos > 0.9999 cross-backend parity on crystal_only .sfield.scar v9 containers.
 */

#ifndef SCAR_MODEL_LAYOUT_H
#define SCAR_MODEL_LAYOUT_H

#include "scar_api.h"
#include "scar_operator_core.h"

#ifdef __cplusplus
extern "C" {
#endif

/* ============================================================================
 * 1. Canonical Tensor Layer IDs in .sfield.scar v9 (SCARFDv9)
 * ============================================================================ */

#define SCAR_LID_BYTE_FORM_POLES    100u  /* [256, d_form] float32 */
#define SCAR_LID_BYTE_WORLD_POLES   101u  /* [256, d_world] float32 */
#define SCAR_LID_REFLEX_POLES       102u  /* [256, d_form] float32 */
#define SCAR_LID_OUT_FORM_ANCHORS   103u  /* [256, d_form] float32 */
#define SCAR_LID_OUT_WORLD_ANCHORS  104u  /* [256, d_world] float32 */
#define SCAR_LID_OUT_BUS_ANCHORS    105u  /* [256, d_bus] float32 */
#define SCAR_LID_VALUE_POLE         106u  /* [1, d_world] float32 */
#define SCAR_LID_GOLDEN_U_LANG      107u  /* [8, d_world] float32 orthonormal rows */
#define SCAR_LID_BEHRENS_SCHARF     108u  /* [16, d_key] float32: rows 0..7 U_tilde_J, 8..15 U_J */
#define SCAR_LID_HEAD_SCALARS       109u  /* [16] float32: mix_w[3], temp, cap_gain, reflex_temp, ngram_w[7], tier_mix[3] */
#define SCAR_LID_POINT3D_POLES      110u  /* [16, d_world] float32 + [16, 3] target dirs */

#define SCAR_LID_BUS_QKV_E8         200u  /* E8 [out_qkv, in_qkv], in_qkv=d_f+d_w, out_qkv=((2*d_k+d_b+G+63)&~63) */
#define SCAR_LID_BUS_QKV_TERN_A     201u  /* 2-bit [r_s, in_qkv/4] */
#define SCAR_LID_BUS_QKV_TERN_B     202u  /* 2-bit [out_qkv, r_s/4] */

#define SCAR_LID_TRI_COMPASS_E8     210u  /* E8 [d_bus, 3*d_world] */
#define SCAR_LID_TRI_COMPASS_TERN_A 211u
#define SCAR_LID_TRI_COMPASS_TERN_B 212u

#define SCAR_LID_POINT3D_VEL_E8     220u  /* E8 [64, d_world + 64] for PointScarFlow 3D */
#define SCAR_LID_POINT3D_VEL_TA     221u  /* 2-bit [r_s, (d_world + 64)/4] */
#define SCAR_LID_POINT3D_VEL_TB     222u  /* 2-bit [64, (r_s + 3)/4] */

/* Per Macro-Cycle m in [0 .. num_cycles-1], base = 300 + m * 32.
 * SCAR_MAX_MACRO_CYCLES = 2038 guarantees 300 + (m * 32) + 25 <= 65509 <= 65535 (zero uint16_t layer_id wraparound!). */
#ifndef SCAR_MAX_MACRO_CYCLES
#define SCAR_MAX_MACRO_CYCLES       2038u
#endif
#define SCAR_CYCLE_BASE(m)          (300u + (uint32_t)(m) * 32u)
#define SCAR_LID_FLOW_F_E8(m)       (SCAR_CYCLE_BASE(m) + 0u)   /* [2*d_form*r_b, pad64(d_world+d_bus+4)] */
#define SCAR_LID_FLOW_F_TA(m)       (SCAR_CYCLE_BASE(m) + 1u)
#define SCAR_LID_FLOW_F_TB(m)       (SCAR_CYCLE_BASE(m) + 2u)
#define SCAR_LID_FLOW_F_MOS_P(m)    (SCAR_CYCLE_BASE(m) + 3u)   /* [E, d_world] float32 expert poles */
#define SCAR_LID_FLOW_F_MOS_KG(m)   (SCAR_CYCLE_BASE(m) + 4u)   /* [2, E] float32: row0 kappa, row1 gamma */
#define SCAR_LID_FLOW_F_MOS_U(m)    (SCAR_CYCLE_BASE(m) + 5u)   /* 2-bit [E * r_m, d_form / 4] */
#define SCAR_LID_FLOW_F_MOS_A(m)    (SCAR_CYCLE_BASE(m) + 6u)   /* 2-bit [E * r_m, (d_world + d_bus) / 4] */
#define SCAR_LID_FLOW_F_MOS_B(m)    (SCAR_CYCLE_BASE(m) + 7u)   /* 2-bit [E * r_m, d_form / 4] */

#define SCAR_LID_FLOW_W_E8(m)       (SCAR_CYCLE_BASE(m) + 10u)  /* [2*d_world*r_b, pad64(d_form+d_bus+4)] */
#define SCAR_LID_FLOW_W_TA(m)       (SCAR_CYCLE_BASE(m) + 11u)
#define SCAR_LID_FLOW_W_TB(m)       (SCAR_CYCLE_BASE(m) + 12u)
#define SCAR_LID_FLOW_W_MOS_P(m)    (SCAR_CYCLE_BASE(m) + 13u)  /* [E, d_form] float32 */
#define SCAR_LID_FLOW_W_MOS_KG(m)   (SCAR_CYCLE_BASE(m) + 14u)  /* [2, E] float32 */
#define SCAR_LID_FLOW_W_MOS_U(m)    (SCAR_CYCLE_BASE(m) + 15u)  /* 2-bit [E * r_m, d_world / 4] */
#define SCAR_LID_FLOW_W_MOS_A(m)    (SCAR_CYCLE_BASE(m) + 16u)  /* 2-bit [E * r_m, (d_form + d_bus) / 4] */
#define SCAR_LID_FLOW_W_MOS_B(m)    (SCAR_CYCLE_BASE(m) + 17u)  /* 2-bit [E * r_m, d_world / 4] */

/* Block-Cayley Harmonic Mixer per cycle m (FWHT-64 + BlockCayley + Unified 2-Bit Ternary Scar) */
#define SCAR_LID_MIX_W_E8(m)        (SCAR_CYCLE_BASE(m) + 20u)  /* [d_world, d_form + d_bus] */
#define SCAR_LID_MIX_F_E8(m)        (SCAR_CYCLE_BASE(m) + 21u)  /* [d_form, d_world + d_bus] */
#define SCAR_LID_MIX_W_TA(m)        (SCAR_CYCLE_BASE(m) + 22u)  /* 2-bit [r_s, (d_form + d_bus)/4] */
#define SCAR_LID_MIX_W_TB(m)        (SCAR_CYCLE_BASE(m) + 23u)  /* 2-bit [d_world, (r_s + 3)/4] */
#define SCAR_LID_MIX_F_TA(m)        (SCAR_CYCLE_BASE(m) + 24u)  /* 2-bit [r_s, (d_world + d_bus)/4] */
#define SCAR_LID_MIX_F_TB(m)        (SCAR_CYCLE_BASE(m) + 25u)  /* 2-bit [d_form, (r_s + 3)/4] */

/* ADV-03 single-source predicate: returns 1 for primary required E8 operators (BUS_QKV_E8,
 * FLOW_F_E8(m), FLOW_W_E8(m)) that MUST carry scar_rank >= 1 on disk (AGENTS.md §4.1). */
SCAR_HD int scar_sfield_v9_is_primary_e8_lid(uint16_t lid) {
    return (lid == (uint16_t)SCAR_LID_BUS_QKV_E8) ||
           (lid >= 300u && (((lid - 300u) & 31u) == 0u || ((lid - 300u) & 31u) == 10u));
}

/* ============================================================================
 * 2. Exact 2-Bit Ternary Packing (4 weights per uint8_t: 00=0, 01=+1, 10=-1)
 * ============================================================================ */

SCAR_HD uint8_t scar_pack_ternary4(int8_t t0, int8_t t1, int8_t t2, int8_t t3) {
    uint8_t c0 = (t0 > 0) ? 1u : ((t0 < 0) ? 2u : 0u);
    uint8_t c1 = (t1 > 0) ? 1u : ((t1 < 0) ? 2u : 0u);
    uint8_t c2 = (t2 > 0) ? 1u : ((t2 < 0) ? 2u : 0u);
    uint8_t c3 = (t3 > 0) ? 1u : ((t3 < 0) ? 2u : 0u);
    return (uint8_t)(c0 | (c1 << 2) | (c2 << 4) | (c3 << 6));
}

SCAR_HD float scar_unpack_ternary_elem(const uint8_t* packed, size_t elem_idx) {
    return scar_core_unpack_ternary_elem(packed[elem_idx >> 2], (uint32_t)(elem_idx & 3u));
}

/* ============================================================================
 * 3. Harmonic Pseudo-Time 4-Channel Encoding (Zero-Gaussian)
 * ============================================================================ */

SCAR_HD void scar_encode_tau4(float tau_val, float out4[4]) {
    const float pi = 3.14159265358979323846f;
    const float phi = 1.61803398874989484820f;
    out4[0] = cosf(pi * tau_val);
    out4[1] = sinf(pi * tau_val);
    out4[2] = cosf(pi * phi * tau_val);
    out4[3] = sinf(pi * phi * tau_val);
}

/* Canonical 16-channel cyclic subspace-to-bus channel map (preserves lossless isometric width expansion!) */
SCAR_HD uint32_t scar_wy_bus_channel(uint32_t db, uint32_t G, uint32_t d_sub, uint32_t g, uint32_t s) {
    return (G > 0u && (db % (16u * G)) == 0u)
        ? (((s >> 4) * (16u * G)) + g * 16u + (s & 15u))
        : (g * d_sub + s);
}

/* Exact bijection inverse of scar_wy_bus_channel: maps bus channel b_ch -> physical w_fast row gs = g * d_sub + s */
SCAR_HD uint32_t scar_wy_subspace_row_from_channel(uint32_t db, uint32_t G, uint32_t d_sub, uint32_t b_ch) {
    if (G > 0u && (db % (16u * G)) == 0u) {
        uint32_t tile16g = 16u * G;
        uint32_t blk = b_ch / tile16g;
        uint32_t rem = b_ch - blk * tile16g;
        return (rem >> 4) * d_sub + ((blk << 4) | (rem & 15u));
    }
    return b_ch;
}

/* Canonical harmonic inverse frequency for optional planar SO(2) proper-time phase (D1: OFF by default) */
SCAR_HD float scar_proper_time_inv_freq(uint32_t k, uint32_t d_form) {
    float df = (d_form >= 2u) ? (float)d_form : 2.0f;
    return powf(1000.0f, (-2.0f * (float)k) / df);
}

/* Pack/unpack (ring_len, biorth_slots) in SCAR_LID_HEAD_SCALARS descriptor.rank.
 * Bit 31 (SCAR_SFIELD_BUS_CAPS_TAG) marks explicitly packed v9 descriptors so even
 * non-Lean Titan containers with ring_len == 0 or (0, 0) round-trip losslessly,
 * while untagged legacy descriptors retain 100% backward compatibility. */
#define SCAR_SFIELD_BUS_CAPS_TAG 0x80000000u

SCAR_HD uint32_t scar_pack_sfield_bus_caps(uint32_t ring_len, uint32_t biorth_slots) {
    uint32_t rl = (ring_len > 0x7FFFu) ? 0x7FFFu : ring_len;
    uint32_t bs = (biorth_slots > 0xFFFFu) ? 0xFFFFu : biorth_slots;
    return SCAR_SFIELD_BUS_CAPS_TAG | (rl << 16) | bs;
}

SCAR_HD void scar_unpack_sfield_bus_caps(uint32_t desc_rank, uint32_t hdr_flags, uint32_t* io_ring_len, uint32_t* io_biorth_slots) {
    if ((desc_rank & SCAR_SFIELD_BUS_CAPS_TAG) != 0u || (hdr_flags & SCAR_SFIELD_FLAG_LEAN_CORE) != 0u) {
        *io_ring_len     = (desc_rank >> 16) & 0x7FFFu;
        *io_biorth_slots = desc_rank & 0xFFFFu;
    } else if ((desc_rank >> 16) > 0u) {
        *io_ring_len     = (desc_rank >> 16) & 0x7FFFu;
        *io_biorth_slots = desc_rank & 0xFFFFu;
    } else if (desc_rank > 0u) {
        *io_biorth_slots = desc_rank;
    }
}

/* ============================================================================
 * 4. Deterministic Zero-Gaussian Harmonic Unit Frame Builder (Fresnel + MGS2 QR)
 * ============================================================================ */

void scar_build_harmonic_unit_frame_f32(float* out_mat, int rows, int cols, uint64_t phase_seed);

/* ============================================================================
 * 5. Unrestricted-Rank Symplectic Cayley-Woodbury via 2x2 Schur Complement + Strang
 *    Preserves ||y||_2 == ||x||_2 to < 1e-6 for arbitrary rank r (4, 8, 16, 32, 64+)!
 * ============================================================================ */

void scar_cayley_woodbury_schur_strang_step_f32(
    const float* x,         /* [D] unit input */
    const float* u_cols,    /* [r_tot, D] row-major factors U_j */
    const float* v_cols,    /* [r_tot, D] row-major factors V_j */
    int D,
    int r_tot,
    float dt,               /* +dt for forward, -dt for exact O(1) algebraic inverse! */
    int reverse_strang,     /* 0 on forward, 1 on exact inverse */
    float* y_out            /* [D] unit output */
);

/* ============================================================================
 * 6. Shared Backend-Polymorphic Canonical Evaluation Driver (libscar_codec)
 * ============================================================================ */

typedef struct {
    uint32_t backend_id;
    uint32_t vocab_size;
    uint32_t d_form;
    uint32_t d_world;
    uint32_t d_bus;
    uint32_t d_key;
    uint32_t num_cycles;
    uint32_t num_mos_experts;
    uint32_t lean_mode;
    int      zero_copy_verified;
    void*    ctx;
    int  (*bus_state_init)(void* ctx, uint32_t batch_size, ScarBusStateO1* out_st);
    void (*bus_state_free)(ScarBusStateO1* st);
    int  (*forward_sequence)(
        void* ctx,
        ScarBusStateO1* state,
        const uint8_t* byte_ids,
        uint32_t B,
        uint32_t T,
        float* out_logits,
        float* out_probs,
        uint8_t* out_actions,
        uint32_t* out_num_pulses
    );
    int  (*speculative_ghost_jump)(
        void* ctx,
        const ScarBusStateO1* state,
        VirtualGhostJumpDelta* gj,
        const uint8_t* prefix_bytes,
        uint32_t prefix_len,
        float anti_loop_penalty,
        uint8_t* out_best_branch_bytes,
        float* out_branch_scores
    );
    void (*get_last_organ_counts)(
        void* ctx,
        uint64_t* out_g0_pulses,
        uint64_t* out_s1_pulses,
        uint64_t* out_s2_pulses,
        uint64_t* out_uscar_hits
    );
} ScarCanonicalEvalBackendOps;

int scar_canonical_eval_run_backend(
    const ScarCanonicalEvalBackendOps* ops,
    const char* uscar_path,
    const ScarMmapView* val_shard,
    const ScarMmapView* ref_corpus_shard,
    const ScarCanonicalEvalConfig* cfg,
    ScarCanonicalEvalReport* out_rep
);

#ifdef __cplusplus
}
#endif

#endif /* SCAR_MODEL_LAYOUT_H */
