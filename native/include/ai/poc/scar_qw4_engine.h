/*
 * native/include/scar_qw4_engine.h
 *
 * Route 1 PoC (Qwen4-35B-SCache, Paper 2b) Public C11/C++20 Inference Engine ABI:
 *   - Strictly isolated external-checkpoint engine (zero coupling to core SCARFD10 / Makefile.physics)
 *   - 30x Gated DeltaNet + 10x Transplanted Sovereign SCache MH O(1) (zero KV-Cache, delta_bytes == 0)
 *   - 40x MoE Top-K (K <= SCAR_MOE_MAX_TOPK = 8) via contiguous LayerMoESlab + Tsallis-1.5 routing
 *   - Optional Layer-1 PLE/Engram (SCARENG1 64-bit O(1) mmap CPU decode, zero GPU pinning)
 *   - Optional .uscar v2 long-term memory with < 1 ms GDPR 0x00 surgical wipe
 *   - 100% Post-Transformer Readout: Tsallis-1.5 + 0xFFFFFFFFu epistemic vacuum + Noble-8 QMC + LCS anti-loop
 */

#ifndef SCAR_QW4_ENGINE_H
#define SCAR_QW4_ENGINE_H

#include "scar_api.h"
#include "scar_containers.h"
#include "scar_qw4_containers.h"
#include "scar_scientific_codec.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Single-source capacities SCAR_QW4_RECENT_RING_CAP (64u), SCAR_QW4_MIN_RING_LEN (4u),
 * SCAR_QW4_MAX_RING_LEN (2048u), SCAR_QW4_MIN_BIORTH_SLOTS (4u), SCAR_QW4_MAX_BIORTH_SLOTS (256u),
 * SCAR_QW4_MAX_BIORTH_TOTAL_SLOTS (8192u), SCAR_QW4_MAX_BIORTH_BUCKETS (128u),
 * SCAR_QW4_MAX_SINK_LEN (8u), SCAR_QW4_MAX_RING_BANKS (8u), SCAR_QW4_MAX_JOINT_SLOTS (10248u)
 * are defined in scar_qw4_math.inc (shared across C11 / C++20 / CUDA / Metal MSL). */

/* Wave U2A.1: Metal MoE S3-FIFO LRU budget policy in ScarQw4EngineConfig.moe_lru_budget_mb
 * (0 = AUTO [zero-init safe], -1 = force Full-ZC, 1..SCAR_QW4_MOE_LRU_MAX_BUDGET_MB = explicit MiB budget). */
#define SCAR_QW4_MOE_LRU_FORCE_OFF        (-1)
#define SCAR_QW4_MOE_LRU_MAX_BUDGET_MB    1048576

typedef struct {
    int      verify_crc;     /* 1 = full payload CRC32 at open (default fail-closed), 0 = hdr + Law-1 layout only */
    uint32_t ring_len;       /* SlidingRing capacity in [SCAR_QW4_MIN_RING_LEN..SCAR_QW4_MAX_RING_LEN], default 32 */
    uint32_t biorth_slots;   /* Per-KV-head total BiorthogonalDualWheel capacity in [4..SCAR_QW4_MAX_BIORTH_TOTAL_SLOTS] (per-bucket <= 256), default 32 */
    uint32_t sink_len;       /* Pinned attention sink capacity in [0..min(SCAR_QW4_MAX_SINK_LEN, ring_len)], default 4 */
    float    sal_decay;      /* Non-rotting C1 rational age decay in [0.9f, 0.99999f], default 0.9995f */
    float    surp_thresh;    /* Salience/novelty threshold for Biorth admission in [0.0f, 1.0f], default 0.05f */
    float    inv_temp;       /* Positive inverse temperature (> 0.0f), default 1.0f */
    float    vacuum_kappa;   /* Scale-invariant epistemic abstention floor on max Tsallis prob (>= 0.0f), default 0.0f */
    float    anti_loop_pen;  /* Presence repulsion penalty on unique recent-ring tokens (>= 0.0f), default 0.0f */
    uint32_t so2_phase_dim;  /* Component-5 planar SO(2) phase dim (0 or multiple of 64 <= 1024), default 64 */
    float    so2_base_freq;  /* Component-5 planar SO(2) base frequency in [10.0f, 1e12f], default 1e7f */
    float    scache_ring_beta;/* Joint Tsallis-1.5 curvature scale in (0.0f, 4.0f], default 0.5f */
    uint32_t num_ring_banks; /* Wave 2D-0: 0 or 1 = legacy K=1 single bank (0.0-ULP); 2..8 = ScarRingBank */
    ScarQw4RingBankSpec ring_banks[SCAR_QW4_MAX_RING_BANKS];
    int      ring_fp16;      /* Wave 2D-2: 0 = FP32 Ring K/V (default 0.0-ULP); 1 = 2^E-equilibrated FP16 Ring K/V (-50% RAM/BW) */
    uint32_t biorth_buckets; /* Wave 2D-3..2H-2: Multi-Bucket Biorth count in {1,2,4,8,16,32,64,128} (0->1; biorth_slots<=8192, b_sub<=256) */
    int      ring_elastic;   /* Wave 2D-3/2M-2: 0 = FIFO (default 0.0-ULP); 1 = 2-Zone Elastic Bank 0 + EPHEMERAL ThinkRing (cap >= 16) */
    float    auto_cap_gain;  /* Wave 2D-3: Component-7 m_8 adaptive inv_temp gain in [0.0f, 4.0f] (0 = off, 0.0-ULP) */
    int      reactive_anti_loop; /* Wave 2D-3: 0 = off; 1 = reactive exact suffix-cycle repulsion on recent_tokens */
    int      hier_prune;     /* Reserved (must be 0; retired in Wave 2C / Exp 6: -7.5% decode regression) */
    int      biorth_fp16;    /* Wave 2H-2: 0 = FP32 Biorth K/V (default 0.0-ULP); 1 = 2^E-equilibrated FP16 Biorth K/V (-50% Biorth RAM/BW) */
    int32_t  moe_lru_budget_mb; /* Wave U2A.1: 0 = AUTO, -1 (SCAR_QW4_MOE_LRU_FORCE_OFF) = force Full-ZC, >0 = explicit Metal LRU MiB budget */
} ScarQw4EngineConfig;

typedef struct {
    uint32_t d_model;
    uint32_t num_layers;
    uint32_t vocab_size;
    uint32_t num_experts;
    uint32_t moe_top_k;
    uint32_t hc_count;         /* 1 (standard residual) or 4 (Hyper-Connections) */
    uint32_t deltanet_layers;
    uint32_t scache_layers;
    uint32_t moe_layers;
    uint32_t has_engram;
    uint32_t has_uscar;
    uint32_t num_ring_banks;   /* Active bank count in [1..SCAR_QW4_MAX_RING_BANKS] */
    ScarQw4RingBankSpec ring_banks[SCAR_QW4_MAX_RING_BANKS];
    uint32_t ring_fp16;        /* 1 iff 2^E-equilibrated FP16 Ring K/V is active */
    uint32_t biorth_buckets;   /* Active Multi-Bucket Biorth count in {1,2,4,8,16,32,64,128} */
    uint32_t ring_elastic;     /* 1 iff 2-Zone Elastic Bank-0 + EPHEMERAL ThinkRing (cap >= 16) eviction is active */
    uint32_t hier_prune;       /* Reserved (0; retired in Wave 2C / Exp 6) */
    uint32_t biorth_fp16;      /* 1 iff 2^E-equilibrated FP16 Biorth K/V is active */
    uint32_t moe_lru_active;   /* Wave 2K-2: 1 iff SSD-streamed MoE S3-FIFO LRU is active (0 on Full-ZC / CPU / CUDA) */
    uint32_t expects_engram;   /* Wave S2 (B6.2): 1 iff SCAR_QW4_FLAG_HAS_ENGRAM_EXT is set or any layer carries PLE tensors */
} ScarQw4ModelInfo;

typedef struct {
    uint32_t chosen_token;     /* Token ID in [0..vocab_size-1] or SCAR_QW4_VACUUM_TOKEN_SENTINEL */
    uint32_t is_vacuum;        /* 1 iff epistemic vacuum abstention triggered */
    uint32_t support_size;     /* Non-zero support cardinality of Tsallis-1.5 readout */
    uint32_t uscar_hits;       /* Active .uscar v2 recall hits across SCache layers on this step */
    float    max_prob;         /* Peak Tsallis-1.5 probability */
    float    scache_innovation;/* Mean WY innovation residual across SCache layers */
    uint64_t state_bytes;      /* Total persistent O(1) state bytes allocated */
    int64_t  delta_bytes;      /* Change in persistent state bytes vs init (MUST == 0!) */
    uint64_t step_idx;         /* Monotonic token step index */
    uint64_t batch_uscar_hits; /* Total .uscar v2 recall hits across all tokens in prefill batch (or == uscar_hits on 1-token step) */
    float    cap_margin_m8;    /* Wave 2D-3/2M-3: Exact top-8 Tsallis cap margin m_8 (always computed across C99/Metal/CUDA; 0.0-ULP logit invariance when auto_cap_gain == 0.0f) */
    uint32_t hier_pruned_blocks; /* Reserved (0; retired in Wave 2C / Exp 6) */
    uint32_t spec_batched;     /* Wave S2 (B6.4): 1 iff produced by batched GPU speculative verify; 0 on sequential step / fallback */
} ScarQw4StepMetrics;

static inline void scar_qw4_default_engine_config(ScarQw4EngineConfig* cfg) {
    if (cfg == NULL) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->verify_crc       = 1;
    cfg->ring_len         = 32u;
    cfg->biorth_slots     = 32u;
    cfg->sink_len         = 4u;
    cfg->sal_decay        = 0.9995f;
    cfg->surp_thresh      = 0.05f;
    cfg->inv_temp         = 1.0f;
    cfg->vacuum_kappa     = 0.0f;
    cfg->anti_loop_pen    = 0.0f;
    cfg->so2_phase_dim    = SCAR_PROPER_TIME_BLOCK_DIM;
    cfg->so2_base_freq    = SCAR_QW4_SO2_BASE_FREQ_F32;
    cfg->scache_ring_beta = SCAR_QW4_SCACHE_RING_BETA_F32;
    cfg->num_ring_banks   = 0u; /* Canonicalized to 1 single bank on validate */
    cfg->biorth_buckets   = 1u;
}

/* Single-source fail-closed readout-only parameter validator (Tsallis-1.5 inv_temp > 0, vacuum_kappa in [0,1], anti_loop_pen >= 0). */
static inline int scar_qw4_validate_readout_params(
    float inv_temp,
    float vacuum_kappa,
    float anti_loop_pen
) {
    if (!scar_isfinite_f32(inv_temp) || !(inv_temp > 0.0f)) return -1;
    if (!scar_isfinite_f32(vacuum_kappa) || vacuum_kappa < 0.0f || vacuum_kappa > 1.0f) return -1;
    if (!scar_isfinite_f32(anti_loop_pen) || anti_loop_pen < 0.0f) return -1;
    return 0;
}

/* Wave 2D-0 DRY: Single-source ScarRingBank partition validator shared by scar_qw4_validate_engine_config
 * and SCARQW4S v2 (scar_qw4_containers.c). Enforces disjoint contiguous partition [0..ring_len),
 * canonical persisted-before-ephemeral order, Bank 0 persisted + sink_len <= cap_0, EPHEMERAL forbids PROMOTE,
 * and K == 1 requires exact SCAR_QW4_BANK_PROMOTE (matching SCARQW4S v1 & single-bank kernels). */
static inline int scar_qw4_validate_ring_banks(
    const ScarQw4RingBankSpec* banks,
    uint32_t num_banks,
    uint32_t ring_len,
    uint32_t sink_len,
    uint32_t allowed_policy_mask,
    uint32_t* out_persisted_slots_opt,
    uint32_t* out_min_promote_cap_opt,
    uint32_t* out_min_promote_evict_step_opt
) {
    if (banks == NULL || num_banks == 0u || num_banks > SCAR_QW4_MAX_RING_BANKS) return -1;
    if (ring_len < SCAR_QW4_MIN_RING_LEN || ring_len > SCAR_QW4_MAX_RING_LEN) return -1;
    if (sink_len > SCAR_QW4_MAX_SINK_LEN || sink_len > ring_len) return -1;
    uint32_t cur_off = 0u;
    uint32_t persisted = 0u;
    uint32_t min_prom_cap = 0u;
    uint32_t min_prom_evict = 0u;
    int seen_ephemeral = 0;
    for (uint32_t b = 0u; b < num_banks; ++b) {
        const ScarQw4RingBankSpec* bs = &banks[b];
        if (bs->pad0 != 0u || (bs->policy_flags & ~allowed_policy_mask) != 0u) return -1;
        if (bs->offset != cur_off || bs->cap < SCAR_QW4_MIN_RING_LEN || bs->cap > ring_len - cur_off) {
            return -1;
        }
        int is_eph  = ((bs->policy_flags & SCAR_QW4_BANK_EPHEMERAL) != 0u) ? 1 : 0;
        int is_prom = ((bs->policy_flags & SCAR_QW4_BANK_PROMOTE) != 0u) ? 1 : 0;
        int is_el   = ((bs->policy_flags & SCAR_QW4_BANK_ELASTIC) != 0u) ? 1 : 0;
        int is_sup  = ((bs->policy_flags & SCAR_QW4_BANK_SUPERSEDE) != 0u) ? 1 : 0;
        int is_frz  = ((bs->policy_flags & SCAR_QW4_BANK_FREEZE_ONCE) != 0u) ? 1 : 0;
        if (num_banks == 1u &&
            bs->policy_flags != SCAR_QW4_BANK_PROMOTE &&
            bs->policy_flags != (SCAR_QW4_BANK_PROMOTE | SCAR_QW4_BANK_ELASTIC)) {
            return -1;
        }
        if (b == 0u && (is_eph || is_sup || is_frz || sink_len > bs->cap)) return -1;
        if (is_el && !(((b == 0u && is_prom) || (b > 0u && is_eph)) && bs->cap >= SCAR_QW4_ELASTIC_MIN_CAP)) return -1;
        if (is_eph && (is_prom || is_sup || is_frz)) return -1;
        if (is_frz && (is_prom || is_sup)) return -1;
        if (is_eph) {
            seen_ephemeral = 1;
        } else {
            if (seen_ephemeral) return -1; /* Canonical order: all persisted banks precede all ephemeral banks */
            persisted += bs->cap;
        }
        if (is_prom) {
            uint32_t eff_age_cap = is_el ? scar_core_qw4_elastic_tail_len(bs->cap) : bs->cap;
            uint32_t ev_step     = bs->cap + ((b == 0u) ? sink_len : 0u);
            if (min_prom_cap == 0u || eff_age_cap < min_prom_cap) min_prom_cap = eff_age_cap;
            if (min_prom_evict == 0u || ev_step < min_prom_evict) min_prom_evict = ev_step;
        }
        cur_off += bs->cap;
    }
    if (cur_off != ring_len || persisted < SCAR_QW4_MIN_RING_LEN || persisted > ring_len) return -1;
    if (out_persisted_slots_opt != NULL)        *out_persisted_slots_opt        = persisted;
    if (out_min_promote_cap_opt != NULL)        *out_min_promote_cap_opt        = min_prom_cap;
    if (out_min_promote_evict_step_opt != NULL) *out_min_promote_evict_step_opt = min_prom_evict;
    return 0;
}

/* Wave 2D-2 DRY: Single-source predicate checking whether any bank carries policy_flag (e.g. SUPERSEDE / FREEZE_ONCE). */
static inline int scar_qw4_banks_have_flag(
    const ScarQw4RingBankSpec* banks,
    uint32_t num_banks,
    uint32_t policy_flag
) {
    if (banks == NULL || num_banks == 0u || num_banks > SCAR_QW4_MAX_RING_BANKS) return 0;
    for (uint32_t b = 0u; b < num_banks; ++b) {
        if ((banks[b].policy_flags & policy_flag) != 0u) return 1;
    }
    return 0;
}

/* Wave 2M-1 DRY: Single-source multi-bank SUPERSEDE tag-plane predicate (requires num_banks >= 2u, preventing
 * single-bank aux-plane size/index drift across C99 CPU, Containers, Agent, Apple Metal, and NVIDIA CUDA). */
static inline int scar_qw4_banks_have_supersede(
    const ScarQw4RingBankSpec* banks,
    uint32_t num_banks
) {
    return (num_banks >= 2u && scar_qw4_banks_have_flag(banks, num_banks, SCAR_QW4_BANK_SUPERSEDE)) ? 1 : 0;
}

/* Wave 2D-0 DRY: Fail-closed validator for selective bank_clear_mask across C99 / Metal / CUDA.
 * K == 1 rejects non-zero bank_mask so SCARQW4S v1 immutable step_idx causality is never violated (use reset_state). */
static inline int scar_qw4_validate_bank_clear_mask(uint32_t bank_mask, uint32_t num_banks) {
    if (bank_mask == 0u) return 0;
    if (num_banks < 2u || num_banks > SCAR_QW4_MAX_RING_BANKS) return -1;
    uint32_t valid_mask = (1u << num_banks) - 1u;
    return ((bank_mask & ~valid_mask) != 0u) ? -1 : 0;
}

/* Wave 2D-2 DRY: Fail-closed validator for bank_set_tag across C99 / Metal / CUDA.
 * Requires bank < num_banks; any non-zero tag or supersede_before requires SCAR_QW4_BANK_SUPERSEDE on bank,
 * and supersede_before != 0 requires tag != 0u. */
static inline int scar_qw4_validate_bank_set_tag(
    uint32_t bank,
    uint32_t tag,
    int supersede_before,
    uint32_t num_banks,
    const ScarQw4RingBankSpec* banks
) {
    if (banks == NULL || num_banks == 0u || num_banks > SCAR_QW4_MAX_RING_BANKS || bank >= num_banks) return -1;
    if (supersede_before != 0 && tag == 0u) return -1;
    if ((tag != 0u || supersede_before != 0) &&
        (banks[bank].policy_flags & SCAR_QW4_BANK_SUPERSEDE) == 0u) {
        return -1;
    }
    return 0;
}

/* Wave 2D-1/2D-2 DRY: Single-source ScarRingBank profile presets & structural bank-role resolver.
 *   SINGLE    (K=1): [0: Ctx(PROMOTE)] — verbatim SCARQW4S v1 + SCARQW4P v1 (0.0-ULP default).
 *   THINK     (K=2): [0: Ctx(PROMOTE, 75%), 1: Think(EPHEMERAL, 25%)].
 *   AGENT     (K=3): [0: Ctx(PROMOTE, 50%), 1: Tool(PROMOTE, 25%), 2: Think(EPHEMERAL, 25%)].
 *   AGENT_PRO (K=5): [0: Ctx(PROMOTE, 50%), 1: Artifact(PROMOTE|SUPERSEDE, 20%),
 *                     2: Diag(persisted 0u, 10%), 3: GoalPin(FREEZE_ONCE, 10%), 4: Think(EPHEMERAL, 10%)]. */
#define SCAR_QW4_BANK_NONE 0xFFu

typedef enum {
    SCAR_QW4_RING_PROFILE_SINGLE    = 0,
    SCAR_QW4_RING_PROFILE_THINK     = 1,
    SCAR_QW4_RING_PROFILE_AGENT     = 2,
    SCAR_QW4_RING_PROFILE_AGENT_PRO = 3
} ScarQw4RingProfile;

typedef struct {
    uint8_t  ctx_bank;
    uint8_t  tool_bank;     /* ArtifactRing (SUPERSEDE) or generic Tool bank (agent K=3), else NONE */
    uint8_t  diag_bank;     /* Persisted non-promoting DiagRing (policy == 0u, b >= 1), else NONE */
    uint8_t  goal_bank;     /* Write-once GoalPin (FREEZE_ONCE, b >= 1), else NONE */
    uint8_t  think_bank;    /* Ephemeral ThinkRing (EPHEMERAL), else NONE */
    uint8_t  has_supersede; /* 1 iff tool_bank carries SCAR_QW4_BANK_SUPERSEDE */
    uint16_t goal_cap;      /* Capacity of goal_bank (0 if NONE) */
} ScarQw4RingBankRoles;

static inline int scar_qw4_parse_ring_profile_str(const char* s, ScarQw4RingProfile* out_profile) {
    if (s == NULL || out_profile == NULL) return -1;
    if (strcmp(s, "single")    == 0) { *out_profile = SCAR_QW4_RING_PROFILE_SINGLE;    return 0; }
    if (strcmp(s, "think")     == 0) { *out_profile = SCAR_QW4_RING_PROFILE_THINK;     return 0; }
    if (strcmp(s, "agent")     == 0) { *out_profile = SCAR_QW4_RING_PROFILE_AGENT;     return 0; }
    if (strcmp(s, "agent-pro") == 0) { *out_profile = SCAR_QW4_RING_PROFILE_AGENT_PRO; return 0; }
    return -1;
}

static inline int scar_qw4_apply_ring_profile(ScarQw4EngineConfig* cfg, ScarQw4RingProfile profile) {
    if (cfg == NULL) return -1;
    if (profile == SCAR_QW4_RING_PROFILE_SINGLE) {
        if (cfg->ring_elastic != 0 &&
            (cfg->ring_len < SCAR_QW4_ELASTIC_MIN_CAP || cfg->ring_len > SCAR_QW4_MAX_RING_LEN ||
             cfg->sink_len > SCAR_QW4_MAX_SINK_LEN || cfg->sink_len > cfg->ring_len)) {
            return -1;
        }
        memset(cfg->ring_banks, 0, sizeof(cfg->ring_banks));
        cfg->num_ring_banks = 0u; /* Canonical K=1 materialized by scar_qw4_validate_engine_config */
        return 0;
    }
    uint32_t k = 0u;
    uint32_t w[SCAR_QW4_MAX_RING_BANKS];
    uint32_t pol[SCAR_QW4_MAX_RING_BANKS];
    memset(w, 0, sizeof(w));
    memset(pol, 0, sizeof(pol));
    if (profile == SCAR_QW4_RING_PROFILE_THINK) {
        k = 2u;
        w[0] = 3u; w[1] = 1u;
        pol[0] = SCAR_QW4_BANK_PROMOTE;
        pol[1] = SCAR_QW4_BANK_EPHEMERAL;
    } else if (profile == SCAR_QW4_RING_PROFILE_AGENT) {
        k = 3u;
        w[0] = 4u; w[1] = 2u; w[2] = 2u;
        pol[0] = SCAR_QW4_BANK_PROMOTE;
        pol[1] = SCAR_QW4_BANK_PROMOTE;
        pol[2] = SCAR_QW4_BANK_EPHEMERAL;
    } else if (profile == SCAR_QW4_RING_PROFILE_AGENT_PRO) {
        k = 5u;
        w[0] = 10u; w[1] = 4u; w[2] = 2u; w[3] = 2u; w[4] = 2u;
        pol[0] = SCAR_QW4_BANK_PROMOTE;
        pol[1] = SCAR_QW4_BANK_PROMOTE | SCAR_QW4_BANK_SUPERSEDE;
        pol[2] = 0u;
        pol[3] = SCAR_QW4_BANK_FREEZE_ONCE;
        pol[4] = SCAR_QW4_BANK_EPHEMERAL;
    } else {
        return -1;
    }
    if (cfg->ring_elastic != 0) pol[0] |= SCAR_QW4_BANK_ELASTIC;
    if (cfg->ring_len < SCAR_QW4_MIN_RING_LEN || cfg->ring_len > SCAR_QW4_MAX_RING_LEN ||
        cfg->sink_len > SCAR_QW4_MAX_SINK_LEN || cfg->sink_len > cfg->ring_len) {
        return -1;
    }
    uint32_t min_c[SCAR_QW4_MAX_RING_BANKS];
    min_c[0] = (cfg->sink_len > SCAR_QW4_MIN_RING_LEN) ? cfg->sink_len : SCAR_QW4_MIN_RING_LEN;
    if (cfg->ring_elastic != 0 && min_c[0] < SCAR_QW4_ELASTIC_MIN_CAP) min_c[0] = SCAR_QW4_ELASTIC_MIN_CAP;
    for (uint32_t b = 1u; b < k; ++b) min_c[b] = SCAR_QW4_MIN_RING_LEN;
    const uint32_t sum_min = min_c[0] + (k - 1u) * SCAR_QW4_MIN_RING_LEN;
    if (cfg->ring_len < sum_min) return -1;

    uint32_t sum_w = 0u;
    for (uint32_t b = 0u; b < k; ++b) sum_w += w[b];
    uint32_t cap[SCAR_QW4_MAX_RING_BANKS];
    memset(cap, 0, sizeof(cap));
    uint32_t sum_c = 0u;
    for (uint32_t b = 0u; b < k; ++b) {
        uint32_t c = (uint32_t)(((uint64_t)cfg->ring_len * (uint64_t)w[b]) / (uint64_t)sum_w);
        if (c < min_c[b]) c = min_c[b];
        cap[b] = c;
        sum_c += c;
    }
    while (sum_c > cfg->ring_len) {
        uint32_t best = 0u, best_slack = 0u;
        for (uint32_t b = 0u; b < k; ++b) {
            uint32_t sl = cap[b] - min_c[b];
            if (sl > best_slack) { best_slack = sl; best = b; }
        }
        if (best_slack == 0u) return -1;
        cap[best] -= 1u;
        sum_c     -= 1u;
    }
    if (sum_c < cfg->ring_len) cap[0] += (cfg->ring_len - sum_c);

    ScarQw4RingBankSpec tmp_banks[SCAR_QW4_MAX_RING_BANKS];
    memset(tmp_banks, 0, sizeof(tmp_banks));
    uint32_t off = 0u;
    for (uint32_t b = 0u; b < k; ++b) {
        uint32_t bpol = pol[b];
        if (cfg->ring_elastic != 0 && (bpol & SCAR_QW4_BANK_EPHEMERAL) != 0u &&
            cap[b] >= SCAR_QW4_ELASTIC_MIN_CAP) {
            bpol |= SCAR_QW4_BANK_ELASTIC;
        }
        tmp_banks[b].offset       = off;
        tmp_banks[b].cap          = cap[b];
        tmp_banks[b].policy_flags = bpol;
        tmp_banks[b].pad0         = 0u;
        off += cap[b];
    }
    if (scar_qw4_validate_ring_banks(tmp_banks, k, cfg->ring_len, cfg->sink_len,
                                     SCAR_QW4_BANK_ACTIVE_MASK, NULL, NULL, NULL) != 0) {
        return -1;
    }
    memcpy(cfg->ring_banks, tmp_banks, sizeof(tmp_banks));
    cfg->num_ring_banks = k;
    return 0;
}

/* Wave 2D-1/2D-2 DRY: Single-source per-token & array fail-closed validators for (route_ids[], route_tags[])
 * across PrefixCache, prefill, post-turn capture, and SCARQW4P v2/v3 containers. Enforces (K==1 <=> route_ids==NULL),
 * (has_supersede <=> route_tags!=NULL), known route bits, mutual exclusion of CLEAR_BEFORE|SUPERSEDE_BEFORE,
 * every bank < num_banks, zero EPHEMERAL prefill routes, CLEAR_BEFORE only on DiagRing (b>0 && policy==0),
 * SUPERSEDE_BEFORE only on SUPERSEDE bank with tag!=0, and tag!=0 only on SUPERSEDE bank. */
static inline int scar_qw4_validate_route_step(
    uint8_t raw,
    uint32_t tag,
    uint32_t num_banks,
    const ScarQw4RingBankSpec* banks
) {
    if (banks == NULL || num_banks < 2u || num_banks > SCAR_QW4_MAX_RING_BANKS) return -1;
    if ((raw & ~SCAR_QW4_ROUTE_KNOWN_MASK) != 0u) return -1;
    uint8_t b = raw & SCAR_QW4_ROUTE_BANK_MASK;
    int clr   = ((raw & SCAR_QW4_ROUTE_CLEAR_BEFORE) != 0u) ? 1 : 0;
    int sup   = ((raw & SCAR_QW4_ROUTE_SUPERSEDE_BEFORE) != 0u) ? 1 : 0;
    if ((uint32_t)b >= num_banks || (clr && sup)) return -1;
    uint32_t pol = banks[b].policy_flags;
    if ((pol & SCAR_QW4_BANK_EPHEMERAL) != 0u) return -1;
    if (clr && (b == 0u || pol != 0u)) return -1;
    if (sup && ((pol & SCAR_QW4_BANK_SUPERSEDE) == 0u || tag == 0u)) return -1;
    if (tag != 0u && (pol & SCAR_QW4_BANK_SUPERSEDE) == 0u) return -1;
    return 0;
}

static inline int scar_qw4_validate_route_ids_ex(
    const uint8_t* route_ids_opt,
    const uint32_t* route_tags_opt,
    uint32_t n_tokens,
    uint32_t num_banks,
    const ScarQw4RingBankSpec* banks_opt
) {
    if (num_banks <= 1u) return (route_ids_opt == NULL && route_tags_opt == NULL) ? 0 : -1;
    if (num_banks > SCAR_QW4_MAX_RING_BANKS || banks_opt == NULL || route_ids_opt == NULL) return -1;
    int has_sup = scar_qw4_banks_have_flag(banks_opt, num_banks, SCAR_QW4_BANK_SUPERSEDE);
    if (has_sup && route_tags_opt == NULL) return -1;
    if (!has_sup && route_tags_opt != NULL) return -1;
    for (uint32_t i = 0u; i < n_tokens; ++i) {
        uint32_t tg = (route_tags_opt != NULL) ? route_tags_opt[i] : 0u;
        if (scar_qw4_validate_route_step(route_ids_opt[i], tg, num_banks, banks_opt) != 0) return -1;
    }
    return 0;
}

static inline void scar_qw4_ring_bank_roles(
    uint32_t num_banks,
    const ScarQw4RingBankSpec* banks,
    ScarQw4RingBankRoles* out_roles
) {
    if (out_roles == NULL) return;
    out_roles->ctx_bank      = 0u;
    out_roles->tool_bank     = SCAR_QW4_BANK_NONE;
    out_roles->diag_bank     = SCAR_QW4_BANK_NONE;
    out_roles->goal_bank     = SCAR_QW4_BANK_NONE;
    out_roles->think_bank    = SCAR_QW4_BANK_NONE;
    out_roles->has_supersede = 0u;
    out_roles->goal_cap      = 0u;
    if (banks == NULL || num_banks < 2u || num_banks > SCAR_QW4_MAX_RING_BANKS) return;
    /* Priority pass: match specialized policy flags first */
    for (uint32_t b = 1u; b < num_banks; ++b) {
        uint32_t pol = banks[b].policy_flags;
        if ((pol & SCAR_QW4_BANK_SUPERSEDE) != 0u) {
            if (out_roles->tool_bank == SCAR_QW4_BANK_NONE) {
                out_roles->tool_bank     = (uint8_t)b;
                out_roles->has_supersede = 1u;
            }
        } else if ((pol & SCAR_QW4_BANK_FREEZE_ONCE) != 0u) {
            if (out_roles->goal_bank == SCAR_QW4_BANK_NONE) {
                out_roles->goal_bank = (uint8_t)b;
                out_roles->goal_cap  = (uint16_t)banks[b].cap;
            }
        } else if ((pol & SCAR_QW4_BANK_EPHEMERAL) != 0u) {
            if (out_roles->think_bank == SCAR_QW4_BANK_NONE) out_roles->think_bank = (uint8_t)b;
        } else if (pol == 0u) {
            if (out_roles->diag_bank == SCAR_QW4_BANK_NONE) out_roles->diag_bank = (uint8_t)b;
        }
    }
    /* Fallback pass: generic persisted PROMOTE bank (agent K=3) -> tool_bank */
    if (out_roles->tool_bank == SCAR_QW4_BANK_NONE) {
        for (uint32_t b = 1u; b < num_banks; ++b) {
            uint32_t pol = banks[b].policy_flags;
            if ((pol & SCAR_QW4_BANK_PROMOTE) != 0u &&
                (pol & (SCAR_QW4_BANK_EPHEMERAL | SCAR_QW4_BANK_FREEZE_ONCE)) == 0u) {
                out_roles->tool_bank = (uint8_t)b;
                break;
            }
        }
    }
}

static inline const char* scar_qw4_ring_profile_name_from_banks(
    uint32_t num_banks,
    const ScarQw4RingBankSpec* banks
) {
    if (num_banks <= 1u || banks == NULL) return "single";
    const uint32_t p0 = banks[0].policy_flags & ~SCAR_QW4_BANK_ELASTIC;
    if (num_banks == 2u &&
        p0 == SCAR_QW4_BANK_PROMOTE &&
        (banks[1].policy_flags & ~SCAR_QW4_BANK_ELASTIC) == SCAR_QW4_BANK_EPHEMERAL) {
        return "think";
    }
    if (num_banks == 3u &&
        p0 == SCAR_QW4_BANK_PROMOTE &&
        banks[1].policy_flags == SCAR_QW4_BANK_PROMOTE &&
        (banks[2].policy_flags & ~SCAR_QW4_BANK_ELASTIC) == SCAR_QW4_BANK_EPHEMERAL) {
        return "agent";
    }
    if (num_banks == 5u &&
        p0 == SCAR_QW4_BANK_PROMOTE &&
        banks[1].policy_flags == (SCAR_QW4_BANK_PROMOTE | SCAR_QW4_BANK_SUPERSEDE) &&
        banks[2].policy_flags == 0u &&
        banks[3].policy_flags == SCAR_QW4_BANK_FREEZE_ONCE &&
        (banks[4].policy_flags & ~SCAR_QW4_BANK_ELASTIC) == SCAR_QW4_BANK_EPHEMERAL) {
        return "agent-pro";
    }
    return "custom";
}

/* Stage 2D-3 DRY: Deterministic exact suffix-cycle detector over recent_tokens[64] circular ring
 * (shared across C99 CPU, Apple Metal, NVIDIA CUDA & ScarQw4LiveThinkRouter).
 * Period p == 1 requires 3 identical consecutive tokens; p in [2..16] requires 2 consecutive repetitions.
 * Returns detected period p (0 if no cycle) and sets *out_next_tok_opt to the predicted repeating token. */
static inline uint32_t scar_qw4_detect_recent_cycle(
    const uint32_t* recent_ring,
    uint32_t recent_len,
    uint32_t recent_pos,
    uint32_t* out_next_tok_opt
) {
    if (out_next_tok_opt != NULL) *out_next_tok_opt = SCAR_QW4_VACUUM_TOKEN_SENTINEL;
    if (recent_ring == NULL || recent_len < 3u || recent_len > SCAR_QW4_RECENT_RING_CAP) return 0u;
    if (recent_pos >= SCAR_QW4_RECENT_RING_CAP) return 0u;
    {
        uint32_t t0 = recent_ring[scar_core_qw4_recent_chron_idx(recent_len, recent_pos, 0u)];
        uint32_t t1 = recent_ring[scar_core_qw4_recent_chron_idx(recent_len, recent_pos, 1u)];
        uint32_t t2 = recent_ring[scar_core_qw4_recent_chron_idx(recent_len, recent_pos, 2u)];
        if (t0 == t1 && t1 == t2) {
            if (out_next_tok_opt != NULL) *out_next_tok_opt = t0;
            return 1u;
        }
    }
    uint32_t max_p = recent_len >> 1;
    if (max_p > SCAR_QW4_REACTIVE_MAX_PERIOD) max_p = SCAR_QW4_REACTIVE_MAX_PERIOD;
    for (uint32_t p = 2u; p <= max_p; ++p) {
        int match = 1;
        for (uint32_t k = 0u; k < p; ++k) {
            uint32_t a = recent_ring[scar_core_qw4_recent_chron_idx(recent_len, recent_pos, k)];
            uint32_t b = recent_ring[scar_core_qw4_recent_chron_idx(recent_len, recent_pos, k + p)];
            if (a != b) { match = 0; break; }
        }
        if (match) {
            if (out_next_tok_opt != NULL) {
                *out_next_tok_opt = recent_ring[scar_core_qw4_recent_chron_idx(recent_len, recent_pos, p - 1u)];
            }
            return p;
        }
    }
    return 0u;
}

/* Wave 2L-2 DRY: High-confidence MDL suffix-loop detector dedicated to <think> brake (eliminates false mid-derivation
 * truncations on natural p=1 r=3 tokens like "...", "---" or p=2..16 r=2 pairs like "a, b, a, b", while catching real
 * stuck loops deterministically: p == 1 requires >= 8 consecutive repeats; p in [2..16] requires r >= 3 and r*p >= 24,
 * strictly bounded by r_need * p <= recent_len <= SCAR_QW4_RECENT_RING_CAP so zero OOB ring aliasing can occur). */
#define SCAR_QW4_THINK_MDL_P1_MIN_REPS 8u
#define SCAR_QW4_THINK_MDL_MIN_SPAN    24u
#define SCAR_QW4_THINK_MDL_MIN_REPS    3u

static inline uint32_t scar_qw4_detect_think_loop_mdl(
    const uint32_t* recent_ring,
    uint32_t recent_len,
    uint32_t recent_pos
) {
    if (recent_ring == NULL || recent_len < SCAR_QW4_THINK_MDL_P1_MIN_REPS ||
        recent_len > SCAR_QW4_RECENT_RING_CAP || recent_pos >= SCAR_QW4_RECENT_RING_CAP) {
        return 0u;
    }
    {
        uint32_t t0 = recent_ring[scar_core_qw4_recent_chron_idx(recent_len, recent_pos, 0u)];
        int all_eq = 1;
        for (uint32_t k = 1u; k < SCAR_QW4_THINK_MDL_P1_MIN_REPS; ++k) {
            if (recent_ring[scar_core_qw4_recent_chron_idx(recent_len, recent_pos, k)] != t0) {
                all_eq = 0;
                break;
            }
        }
        if (all_eq) return 1u;
    }
    if (recent_len < SCAR_QW4_THINK_MDL_MIN_SPAN) return 0u;
    uint32_t max_p = recent_len / SCAR_QW4_THINK_MDL_MIN_REPS;
    if (max_p > SCAR_QW4_REACTIVE_MAX_PERIOD) max_p = SCAR_QW4_REACTIVE_MAX_PERIOD;
    for (uint32_t p = 2u; p <= max_p; ++p) {
        uint32_t r_need = (SCAR_QW4_THINK_MDL_MIN_SPAN + p - 1u) / p;
        if (r_need < SCAR_QW4_THINK_MDL_MIN_REPS) r_need = SCAR_QW4_THINK_MDL_MIN_REPS;
        if (r_need * p > recent_len) continue;
        uint32_t cmp_len = (r_need - 1u) * p;
        int match = 1;
        for (uint32_t k = 0u; k < cmp_len; ++k) {
            uint32_t a = recent_ring[scar_core_qw4_recent_chron_idx(recent_len, recent_pos, k)];
            uint32_t b = recent_ring[scar_core_qw4_recent_chron_idx(recent_len, recent_pos, k + p)];
            if (a != b) { match = 0; break; }
        }
        if (match) return p;
    }
    return 0u;
}

/* Stage 2D-3 / Exp 5 DRY: Single-source monotonic Law-7 reactive cycle repulsion penalty
 * (0.0f when disabled or no active cycle; max(2*al, 0.35f) clamped to 8.0f; +Inf -> 8.0f). */
static inline float scar_qw4_reactive_pen_f32(int reactive_enabled, uint32_t cycle_period, float anti_loop_pen) {
    if (reactive_enabled == 0 || cycle_period == 0u) return 0.0f;
    float a = scar_sanitize_f32(anti_loop_pen);
    if (!(a > 0.0f)) return SCAR_QW4_REACTIVE_DEFAULT_PEN_F32;
    if (a >= 0.5f * SCAR_QW4_REACTIVE_MAX_PEN_F32) return SCAR_QW4_REACTIVE_MAX_PEN_F32;
    float scaled = a * 2.0f;
    return (scaled > SCAR_QW4_REACTIVE_DEFAULT_PEN_F32) ? scaled : SCAR_QW4_REACTIVE_DEFAULT_PEN_F32;
}

/* Single-source fail-closed ScarQw4EngineConfig validator (shared by C99, Apple Metal & NVIDIA CUDA). */
static inline int scar_qw4_validate_engine_config(
    const ScarQw4EngineConfig* cfg_opt,
    ScarQw4EngineConfig* out_cfg
) {
    if (out_cfg == NULL) return -1;
    if (cfg_opt != NULL) *out_cfg = *cfg_opt;
    else scar_qw4_default_engine_config(out_cfg);
    if (out_cfg->ring_len < SCAR_QW4_MIN_RING_LEN || out_cfg->ring_len > SCAR_QW4_MAX_RING_LEN) return -1;
    if (out_cfg->biorth_buckets == 0u) out_cfg->biorth_buckets = 1u;
    if (!scar_core_qw4_biorth_geom_valid(
            out_cfg->biorth_slots, out_cfg->biorth_buckets, SCAR_QW4_MAX_BIORTH_TOTAL_SLOTS)) {
        return -1;
    }
    if (out_cfg->sink_len > SCAR_QW4_MAX_SINK_LEN || out_cfg->sink_len > out_cfg->ring_len) return -1;
    if (!scar_isfinite_f32(out_cfg->sal_decay) ||
        out_cfg->sal_decay < SCAR_QW4_SAL_DECAY_MIN_F32 ||
        out_cfg->sal_decay > SCAR_QW4_SAL_DECAY_MAX_F32) return -1;
    out_cfg->sal_decay = scar_core_qw4_clamp_sal_decay_f32(out_cfg->sal_decay);
    if (!scar_isfinite_f32(out_cfg->surp_thresh) || out_cfg->surp_thresh < 0.0f || out_cfg->surp_thresh > 1.0f) return -1;
    if (scar_qw4_validate_readout_params(out_cfg->inv_temp, out_cfg->vacuum_kappa, out_cfg->anti_loop_pen) != 0) return -1;
    if (out_cfg->so2_phase_dim != 0u &&
        ((out_cfg->so2_phase_dim & (SCAR_PROPER_TIME_BLOCK_DIM - 1u)) != 0u ||
         out_cfg->so2_phase_dim > SCAR_QW4_MAX_HEAD_DIM)) {
        return -1;
    }
    if (!scar_isfinite_f32(out_cfg->so2_base_freq) ||
        out_cfg->so2_base_freq < 10.0f || out_cfg->so2_base_freq > 1.0e12f) {
        return -1;
    }
    if (!scar_isfinite_f32(out_cfg->scache_ring_beta) ||
        !(out_cfg->scache_ring_beta > 0.0f) || out_cfg->scache_ring_beta > SCAR_QW4_SCACHE_RING_BETA_MAX_F32) {
        return -1;
    }
    if (out_cfg->ring_fp16 != 0 && out_cfg->ring_fp16 != 1) return -1;
    if (out_cfg->ring_elastic != 0 && out_cfg->ring_elastic != 1) return -1;
    if (!scar_isfinite_f32(out_cfg->auto_cap_gain) ||
        out_cfg->auto_cap_gain < 0.0f || out_cfg->auto_cap_gain > SCAR_CAP_GAIN_MAX_F32) {
        return -1;
    }
    if (out_cfg->reactive_anti_loop != 0 && out_cfg->reactive_anti_loop != 1) return -1;
    if (out_cfg->hier_prune != 0) return -1;
    if (out_cfg->biorth_fp16 != 0 && out_cfg->biorth_fp16 != 1) return -1;
    if (out_cfg->moe_lru_budget_mb < SCAR_QW4_MOE_LRU_FORCE_OFF ||
        out_cfg->moe_lru_budget_mb > SCAR_QW4_MOE_LRU_MAX_BUDGET_MB) {
        return -1;
    }
    if (scar_core_v1_enabled() != scar_runtime_v1_enabled()) return -1;
    if (!scar_runtime_v1_enabled() && out_cfg->moe_lru_budget_mb > 0) return -1;
    /* Wave 2D-0/2D-3: Validate & canonicalize ScarRingBank partition (persisted banks strictly before ephemeral banks). */
    if (out_cfg->num_ring_banks == 0u) {
        memset(out_cfg->ring_banks, 0, sizeof(out_cfg->ring_banks));
        out_cfg->num_ring_banks              = 1u;
        out_cfg->ring_banks[0].offset        = 0u;
        out_cfg->ring_banks[0].cap           = out_cfg->ring_len;
        out_cfg->ring_banks[0].policy_flags  = SCAR_QW4_BANK_PROMOTE |
                                               (out_cfg->ring_elastic ? SCAR_QW4_BANK_ELASTIC : 0u);
        out_cfg->ring_banks[0].pad0          = 0u;
    } else {
        if (out_cfg->num_ring_banks > SCAR_QW4_MAX_RING_BANKS) return -1;
        if (scar_qw4_banks_have_flag(out_cfg->ring_banks, out_cfg->num_ring_banks, SCAR_QW4_BANK_ELASTIC) != 0) {
            out_cfg->ring_elastic = 1;
        } else if (out_cfg->ring_elastic != 0) {
            out_cfg->ring_banks[0].policy_flags |= SCAR_QW4_BANK_ELASTIC;
            for (uint32_t b = 1u; b < out_cfg->num_ring_banks; ++b) {
                if ((out_cfg->ring_banks[b].policy_flags & SCAR_QW4_BANK_EPHEMERAL) != 0u &&
                    out_cfg->ring_banks[b].cap >= SCAR_QW4_ELASTIC_MIN_CAP) {
                    out_cfg->ring_banks[b].policy_flags |= SCAR_QW4_BANK_ELASTIC;
                }
            }
        }
        for (uint32_t b = out_cfg->num_ring_banks; b < SCAR_QW4_MAX_RING_BANKS; ++b) {
            memset(&out_cfg->ring_banks[b], 0, sizeof(out_cfg->ring_banks[b]));
        }
    }
    if (scar_qw4_validate_ring_banks(out_cfg->ring_banks, out_cfg->num_ring_banks,
                                     out_cfg->ring_len, out_cfg->sink_len,
                                     SCAR_QW4_BANK_ACTIVE_MASK, NULL, NULL, NULL) != 0) {
        return -1;
    }
    return 0;
}

/* Single-source DeltaNet GQA head geometry solver (kd == vd, nv % nk == 0; supports Qwen4-35B nk=16, nv=32, kd=vd=128). */
static inline int scar_qw4_validate_deltanet_geom(
    uint32_t nv,
    uint32_t v_total,
    uint32_t qkv_total,
    uint32_t* out_nk,
    uint32_t* out_kd,
    uint32_t* out_vd
) {
    if (nv == 0u || v_total == 0u || (v_total % nv) != 0u ||
        qkv_total <= v_total || ((qkv_total - v_total) & 1u) != 0u) {
        return -1;
    }
    uint32_t vd = v_total / nv;
    uint32_t qk_tot = (qkv_total - v_total) >> 1;
    if (vd == 0u || vd > 256u || (qk_tot % vd) != 0u) return -1;
    uint32_t nk = qk_tot / vd;
    if (nk == 0u || nk > nv || (nv % nk) != 0u) return -1;
    if (out_nk != NULL) *out_nk = nk;
    if (out_kd != NULL) *out_kd = vd;
    if (out_vd != NULL) *out_vd = vd;
    return 0;
}

/* Single-source EOS-safe PLE padding token & circular history transition (matches Qwen4 _shift_right_ignore_eos). */
static inline uint32_t scar_qw4_ple_pad_token_id(int has_bpe, uint32_t eos_id, uint32_t vocab_size) {
    return (has_bpe && eos_id != SCAR_QW4_VACUUM_TOKEN_SENTINEL && eos_id < vocab_size) ? eos_id : 0u;
}

static inline void scar_qw4_ple_step_hist(
    const uint32_t cur_hist[3],
    uint32_t token_id,
    int has_bpe,
    uint32_t eos_id,
    uint32_t vocab_size,
    uint32_t out_step_hist[3],
    uint32_t out_commit_hist[3]
) {
    if (cur_hist == NULL || out_step_hist == NULL || out_commit_hist == NULL) return;
    /* Snapshot inputs first so in-place aliasing (cur_hist == out_step_hist / out_commit_hist) is safe. */
    uint32_t h0 = cur_hist[0];
    uint32_t h1 = cur_hist[1];
    out_step_hist[0] = token_id;
    out_step_hist[1] = h0;
    out_step_hist[2] = h1;
    int is_eos = (has_bpe && eos_id != SCAR_QW4_VACUUM_TOKEN_SENTINEL &&
                  eos_id < vocab_size && token_id == eos_id) ? 1 : 0;
    if (is_eos) {
        out_commit_hist[0] = eos_id;
        out_commit_hist[1] = eos_id;
        out_commit_hist[2] = eos_id;
    } else {
        out_commit_hist[0] = token_id;
        out_commit_hist[1] = h0;
        out_commit_hist[2] = h1;
    }
}

/* Single-source dilated causal conv1d circular buffer length (delegates to scar_core_ple_conv_ring_len). */
static inline uint32_t scar_qw4_ple_conv_ring_len(uint32_t conv_k, uint32_t dilation) {
    return scar_core_ple_conv_ring_len(conv_k, dilation);
}

/* Single-source QSA head_dim resolver for per-head [Q, gate] de-interleave (shared by C99 & Metal). */
static inline uint32_t scar_qw4_qsa_head_dim(uint32_t o_in, uint32_t q_norm_dim, uint32_t k_norm_dim) {
    if (q_norm_dim > 0u && (o_in % q_norm_dim) == 0u) return q_norm_dim;
    if (k_norm_dim > 0u && (o_in % k_norm_dim) == 0u) return k_norm_dim;
    return ((o_in % 64u) == 0u) ? 64u : o_in;
}

/* Single-source fail-closed validator for QSA -> Sovereign Native GQA SCache MH O(1) geometry.
 * Enforces exact head_dim / GQA divisibility, 1 <= head_dim <= 1024, sub_d <= 256 dividing head_dim,
 * q_out == o_in || q_out == 2*o_in, and o_in >= d_model (multiple of d_model) for .uscar v2 projection. */
static inline int scar_qw4_validate_qsa_gqa_geom(
    uint32_t d_model,
    uint32_t q_out,
    uint32_t k_out,
    uint32_t v_out,
    uint32_t o_in,
    uint32_t q_norm_dim,
    uint32_t k_norm_dim,
    uint32_t* out_has_gate,
    uint32_t* out_hd,
    uint32_t* out_n_q,
    uint32_t* out_n_kv,
    uint32_t* out_sub_d,
    uint32_t* out_h_kv_sub
) {
    if (d_model < 64u || (d_model & 63u) != 0u) return -1;
    if (o_in < d_model || (o_in % d_model) != 0u || o_in > 65536u) return -1;
    if (k_out == 0u || v_out != k_out || k_out > o_in || (o_in % k_out) != 0u) return -1;
    uint32_t has_gate = 0u;
    if (q_out == o_in) has_gate = 0u;
    else if (q_out == 2u * o_in) has_gate = 1u;
    else return -1;
    if (q_norm_dim > 0u && ((o_in % q_norm_dim) != 0u || (k_out % q_norm_dim) != 0u)) return -1;
    if (k_norm_dim > 0u && ((o_in % k_norm_dim) != 0u || (k_out % k_norm_dim) != 0u)) return -1;
    if (q_norm_dim > 0u && k_norm_dim > 0u && q_norm_dim != k_norm_dim) return -1;
    uint32_t hd = 0u;
    if (q_norm_dim > 0u || k_norm_dim > 0u) {
        hd = scar_qw4_qsa_head_dim(o_in, q_norm_dim, k_norm_dim);
    } else if ((o_in % 64u) == 0u && (k_out % 64u) == 0u) {
        hd = scar_qw4_qsa_head_dim(o_in, 0u, 0u);
    } else {
        uint32_t cap = (k_out < 64u) ? k_out : 64u;
        for (uint32_t cand = cap; cand >= 1u; --cand) {
            if ((o_in % cand) == 0u && (k_out % cand) == 0u) { hd = cand; break; }
        }
    }
    if (hd == 0u || hd > SCAR_QW4_MAX_HEAD_DIM || (o_in % hd) != 0u || (k_out % hd) != 0u) return -1;
    uint32_t n_q  = o_in / hd;
    uint32_t n_kv = k_out / hd;
    if (n_kv == 0u || n_q < n_kv || (n_q % n_kv) != 0u) return -1;
    uint32_t sub_d = 1u;
    uint32_t scap = (hd < SCAR_QW4_WFAST_MAX_SUB_D) ? hd : SCAR_QW4_WFAST_MAX_SUB_D;
    for (uint32_t s = scap; s >= 1u; --s) {
        if ((hd % s) == 0u) { sub_d = s; break; }
    }
    uint32_t h_kv_sub = k_out / sub_d;
    if (h_kv_sub == 0u) return -1;
    if (out_has_gate) *out_has_gate = has_gate;
    if (out_hd)       *out_hd       = hd;
    if (out_n_q)      *out_n_q      = n_q;
    if (out_n_kv)     *out_n_kv     = n_kv;
    if (out_sub_d)    *out_sub_d    = sub_d;
    if (out_h_kv_sub) *out_h_kv_sub = h_kv_sub;
    return 0;
}

/* Single-source O(1) SCARENG1 step decoder (shared by C99, Metal & CUDA).
 * Matches official Qwen4MoeTextNGramEmbedding: heads split across orders 2..ngram_size, head_seed = 0,
 * and delegates row decoding uniformly to scar_engram_reader_decode_row_o1_f32 (fail-closed on malformed cache state). */
static inline int scar_qw4_decode_engram_reader_step_f32(
    const ScarEngramReader* er,
    const uint32_t tok_hist[3],
    float* out_cat
) {
    if (er == NULL || tok_hist == NULL || out_cat == NULL) return -1;
    uint64_t rows[SCAR_ENGRAM_MAX_HEADS];
    if (scar_engram_resolve_step_rows_u64(&er->view, tok_hist, rows) != 0) return -1;
    const uint32_t nh = er->view.hdr.num_heads;
    const uint32_t rd = er->view.hdr.row_dim;
    for (uint32_t h = 0u; h < nh; ++h) {
        if (scar_engram_reader_decode_row_o1_f32(er, rows[h], out_cat + (size_t)h * (size_t)rd) != 0) {
            return -1;
        }
    }
    return 0;
}

/* Single-source fail-closed validator for root hyper_connection_mixer (FINAL_HC) vs final_norm.
 * Enforces all-or-nothing on {norm, down, up}, hc_count == 4u when FINAL_HC is present, exact
 * [4*D] / [r, 4*D] / [4*D, r] shapes, and requires at least one of final_norm or FINAL_HC. */
static inline int scar_qw4_validate_final_hc(
    uint32_t d_model,
    uint32_t hc_count,
    int has_final_norm,
    int has_hc_norm, uint32_t norm_rows, uint32_t norm_cols,
    int has_hc_down, uint32_t down_rows, uint32_t down_cols,
    int has_hc_up,   uint32_t up_rows,   uint32_t up_cols,
    int* out_has_final_hc,
    uint32_t* out_final_hc_lowrank
) {
    if (out_has_final_hc != NULL) *out_has_final_hc = 0;
    if (out_final_hc_lowrank != NULL) *out_final_hc_lowrank = 0u;
    int any = (has_hc_norm || has_hc_down || has_hc_up) ? 1 : 0;
    if (any) {
        if (!has_hc_norm || !has_hc_down || !has_hc_up) return -1;
        if (hc_count != 4u || d_model == 0u || d_model > (UINT32_MAX / 4u)) return -1;
        uint32_t h4 = 4u * d_model;
        if (norm_rows != h4 || norm_cols != 1u) return -1;
        if (down_rows == 0u || down_cols != h4) return -1;
        if (up_rows != h4 || up_cols != down_rows) return -1;
        if (out_has_final_hc != NULL) *out_has_final_hc = 1;
        if (out_final_hc_lowrank != NULL) *out_final_hc_lowrank = down_rows;
        return 0;
    }
    return has_final_norm ? 0 : -1;
}

/* ============================================================================
 * 1. Extended SC2DSCAR v2 Orthogonal-Adjoint Block-GEMV (C99 Reference)
 *    Computes out_y[rows] = W[rows, cols] @ in_x[cols] directly from a bound
 *    extended SC2DSCAR v2 blob (E8/E8-MS/D4/INT4-B64, FWHT_WIDE, COL_SPIKE,
 *    2-bit/INT4_SCAR, bilateral 2^E per-tile prescaling).
 * ============================================================================ */

int scar_qw4_cpu_block_gemv_f32(
    const ScarBlockViewV6* view,
    const float* in_x,
    float* out_y
);

/* ============================================================================
 * 2. C99 Sovereign Reference Engine (Opaque Handle, Strictly O(1) State)
 * ============================================================================ */

typedef struct ScarQw4CpuEngine ScarQw4CpuEngine;

int  scar_qw4_cpu_open(
    const char* qw4_path,
    const char* engram_path_opt,
    const char* bpe_path_opt,
    const char* uscar_path_opt,
    const ScarQw4EngineConfig* cfg_opt,
    ScarQw4CpuEngine** out_eng
);
void scar_qw4_cpu_close(ScarQw4CpuEngine* eng);
int  scar_qw4_cpu_reset_state(ScarQw4CpuEngine* eng);
/* Clears ONLY the O(1) recent-token repulsion ring (preserves SCache, DeltaNet, PLE, step_idx, state_bytes). */
int  scar_qw4_cpu_clear_recent_tokens(ScarQw4CpuEngine* eng);
/* Wave 2D-0: Clears selected ScarRingBank(s) by bitmask (bit b -> bank b) in O(1) without touching other banks/Biorth/W_fast/step_idx. */
int  scar_qw4_cpu_bank_clear_mask(ScarQw4CpuEngine* eng, uint32_t bank_mask);
/* Wave 2D-2: Sets per-bank write_tag for a SCAR_QW4_BANK_SUPERSEDE bank and optionally compacts away prior slots with tag. */
int  scar_qw4_cpu_bank_set_tag(ScarQw4CpuEngine* eng, uint32_t bank, uint32_t tag, int supersede_before);
int  scar_qw4_cpu_get_info(const ScarQw4CpuEngine* eng, ScarQw4ModelInfo* out_info);
uint64_t scar_qw4_cpu_state_bytes(const ScarQw4CpuEngine* eng);
const ScarBpeView* scar_qw4_cpu_get_bpe(const ScarQw4CpuEngine* eng);

/* Step execution flags for scar_qw4_{cpu,metal,cuda}_step_token_ex(). */
#define SCAR_QW4_STEP_SKIP_READOUT 0x0001u
#define SCAR_QW4_STEP_MUTE_USCAR   0x0002u
#define SCAR_QW4_STEP_ROUTE_SHIFT  8u
#define SCAR_QW4_STEP_ROUTE_MASK   0x0F00u
#define SCAR_QW4_STEP_KNOWN_MASK   (SCAR_QW4_STEP_SKIP_READOUT | SCAR_QW4_STEP_MUTE_USCAR | SCAR_QW4_STEP_ROUTE_MASK)

static inline uint32_t scar_qw4_step_flags_route_bank(uint32_t step_flags) {
    return (step_flags & SCAR_QW4_STEP_ROUTE_MASK) >> SCAR_QW4_STEP_ROUTE_SHIFT;
}

static inline uint32_t scar_qw4_step_flags_pack_route_bank(uint32_t bank) {
    return (bank << SCAR_QW4_STEP_ROUTE_SHIFT) & SCAR_QW4_STEP_ROUTE_MASK;
}

/* Single-source fail-closed validator for step_flags + write_bank < num_banks + out_logits_opt across C99, Metal & CUDA. */
static inline int scar_qw4_validate_step_flags_ex(uint32_t step_flags, uint32_t num_banks, const float* out_logits_opt) {
    uint32_t nb = (num_banks > 0u) ? num_banks : 1u;
    if ((step_flags & ~SCAR_QW4_STEP_KNOWN_MASK) != 0u) return -1;
    if ((step_flags & SCAR_QW4_STEP_SKIP_READOUT) != 0u && out_logits_opt != NULL) return -1;
    if (scar_qw4_step_flags_route_bank(step_flags) >= nb) return -1;
    return 0;
}

/* Single-source atomic fail-closed pre-validator for batched prefill_tokens across C99, Metal & CUDA.
 * Pre-scans ALL token_ids[0..count-1] < vocab_size BEFORE any recurrent state mutation! */
static inline int scar_qw4_validate_prefill_args_ex(
    const uint32_t* token_ids,
    uint32_t count,
    uint32_t vocab_size,
    uint32_t step_flags,
    uint32_t num_banks,
    const float* out_last_logits_opt
) {
    if (token_ids == NULL || count == 0u || vocab_size == 0u) return -1;
    if (scar_qw4_validate_step_flags_ex(step_flags, num_banks, out_last_logits_opt) != 0) return -1;
    for (uint32_t i = 0u; i < count; ++i) {
        if (token_ids[i] >= vocab_size) return -1;
    }
    return 0;
}

/* Wave 2J-3 DRY: Single-source fail-closed validator for speculative batch verification across C99, Metal & CUDA.
 * Explicitly rejects SCAR_QW4_STEP_SKIP_READOUT (speculative verification requires exact Tsallis-1.5 readout). */
static inline int scar_qw4_validate_spec_verify_args(
    const uint32_t* token_ids,
    uint32_t count,
    uint32_t vocab_size,
    uint32_t step_flags,
    uint32_t num_banks,
    const ScarQw4StepMetrics* out_metrics,
    const uint32_t* out_n_accepted
) {
    if (token_ids == NULL || out_metrics == NULL || out_n_accepted == NULL ||
        count == 0u || count > SCAR_QW4_SPEC_MAX_BATCH || vocab_size == 0u) {
        return -1;
    }
    if ((step_flags & SCAR_QW4_STEP_SKIP_READOUT) != 0u) return -1;
    if (scar_qw4_validate_step_flags_ex(step_flags, num_banks, NULL) != 0) return -1;
    for (uint32_t i = 0u; i < count; ++i) {
        if (token_ids[i] >= vocab_size) return -1;
    }
    return 0;
}

/* Wave 2J-3 DRY: Single-source sequential early-exit speculative verify helper shared by CPU, CUDA & Metal fallback.
 * Commits 1..count input tokens (always >= 1), stopping at the first mismatch or epistemic vacuum. */
typedef int (*ScarQw4StepTokenExFn)(
    void* ctx,
    uint32_t token_id,
    uint32_t step_flags,
    float* out_logits_opt,
    ScarQw4StepMetrics* out_metrics
);

int scar_qw4_spec_verify_seq_cb(
    void* ctx,
    ScarQw4StepTokenExFn step_fn,
    const uint32_t* token_ids,
    uint32_t count,
    uint32_t step_flags,
    ScarQw4StepMetrics* out_metrics,
    uint32_t* out_n_accepted
);

/* Single-source fail-closed validator for Online RRR uscar_remember_tokens across C99, Metal & CUDA. */
static inline int scar_qw4_validate_uscar_remember_args(
    uint64_t cartridge_hash,
    const uint32_t* token_ids,
    uint32_t count,
    uint32_t vocab_size,
    float ridge_lambda,
    float horizon_kappa
) {
    if (cartridge_hash == 0ULL || token_ids == NULL || count == 0u ||
        count > SCAR_QW4_USCAR_REMEMBER_MAX_TOKENS || vocab_size == 0u) {
        return -1;
    }
    if (!scar_isfinite_f32(ridge_lambda) || ridge_lambda < 0.0f ||
        !scar_isfinite_f32(horizon_kappa) || horizon_kappa < -1.0f || horizon_kappa >= 1.0f) {
        return -1;
    }
    for (uint32_t i = 0u; i < count; ++i) {
        if (token_ids[i] >= vocab_size) return -1;
    }
    return 0;
}

/* Executes 1 token step through all layers (DeltaNet + transplanted SCache MH O(1) + MoE + PLE)
 * and optional sovereign Tsallis-1.5 + Noble-8 QMC + epistemic vacuum readout.
 * Pass step_flags = SCAR_QW4_STEP_SKIP_READOUT on non-final prefill tokens to skip lm_head + sampler
 * while updating all O(1) recurrent state identically (requires out_logits_opt == NULL). */
int  scar_qw4_cpu_step_token_ex(
    ScarQw4CpuEngine* eng,
    uint32_t token_id,
    uint32_t step_flags,
    float* out_logits_opt,
    ScarQw4StepMetrics* out_metrics
);
int  scar_qw4_cpu_step_token(
    ScarQw4CpuEngine* eng,
    uint32_t token_id,
    float* out_logits_opt,
    ScarQw4StepMetrics* out_metrics
);
/* Batched prompt prefill (C99 exact sequential reference parity):
 * Processes token_ids[0..count-1] skipping readout on 0..count-2 and honoring step_flags on count-1. */
int  scar_qw4_cpu_prefill_tokens(
    ScarQw4CpuEngine* eng,
    const uint32_t* token_ids,
    uint32_t count,
    uint32_t step_flags,
    float* out_last_logits_opt,
    ScarQw4StepMetrics* out_last_metrics
);
/* Wave 2J-3: Speculative batch verification (C99 exact sequential early-exit reference; *out_n_accepted in [1..count]). */
int  scar_qw4_cpu_spec_verify_tokens(
    ScarQw4CpuEngine* eng,
    const uint32_t* token_ids,
    uint32_t count,
    uint32_t step_flags,
    ScarQw4StepMetrics* out_metrics,
    uint32_t* out_n_accepted
);
/* Wave 2J-4: Empirical MoE channel RMS [num_layers * d_model] & Tsallis-1.5 router mass [num_layers * num_experts]
 * collector (resets persistent recurrent state on entry & exit; delta_bytes == 0). */
int  scar_qw4_cpu_collect_calib_stats(
    ScarQw4CpuEngine* eng,
    const uint32_t* token_ids,
    uint32_t count,
    float* out_gu_col_rms,
    float* out_exp_mass
);

/* Wave D1: Single-source causal fact target synthesis (salience-weighted backward suffix-mean, zero Softmax/exp)
 * and exact GQA-adjoint KV-to-D lift shared by C99 and Apple Metal Online RRR minting. */
int scar_qw4_build_causal_fact_targets_f32(
    const float* q_obs,
    const float* y_obs,
    const float* innov_opt,
    uint32_t n_obs,
    uint32_t d_model,
    float gain,
    float* out_y_tgt
);
int scar_qw4_gqa_lift_kv_to_d_f32(
    const float* k_ev,
    const float* v_ev,
    uint32_t hkv,
    uint32_t n_kv,
    uint32_t n_q,
    uint32_t hd,
    uint32_t d_model,
    float gain,
    float* out_q_d,
    float* out_y_d
);
/* Wave D1 DRY: Single-source Biorth drain ring -> .uscar v2 Online RRR helper shared by CPU, Metal & CUDA.
 * Returns 1 if minted, 0 if below min_batch or benign skip (all slots zero/full store), -1 on error. */
int scar_qw4_drain_biorth_ring_to_uscar(
    ScarMmapView* uscar_mm,
    const float* drain_buf,
    const uint32_t* drain_meta,
    uint32_t n_kv,
    uint32_t n_q,
    uint32_t hd,
    uint32_t d_model,
    uint32_t min_batch,
    uint32_t* io_rr_idx,
    int* out_should_clear_ring,
    uint32_t* out_drained_opt,
    uint64_t* out_hash_opt
);

/* Direct GDPR 0x00 surgical wipe on attached .uscar v2 cartridge (< 1 ms) */
int  scar_qw4_cpu_gdpr_wipe_0x00(ScarQw4CpuEngine* eng, uint64_t cartridge_hash);
/* Wave D1: Online RRR fact minting (resets recurrent state on entry & exit; mutes .uscar during capture) */
int  scar_qw4_cpu_uscar_remember_tokens(
    ScarQw4CpuEngine* eng,
    uint64_t cartridge_hash,
    const uint32_t* token_ids,
    uint32_t count,
    uint16_t r_eff,
    float ridge_lambda,
    float horizon_kappa,
    uint32_t* out_n_obs_opt
);
/* Wave D1: Drain evicted anchor-layer BiorthogonalDualWheel entries into .uscar v2 via Online RRR.
 * Returns 1 if a cartridge was minted, 0 if below min_batch, -1 on error. */
int  scar_qw4_cpu_uscar_drain_biorth(
    ScarQw4CpuEngine* eng,
    uint32_t min_batch,
    uint32_t* out_drained_opt,
    uint64_t* out_hash_opt
);
int  scar_qw4_cpu_uscar_get_stats(const ScarQw4CpuEngine* eng, UScarStatsV2* out_stats);

/* Readout-only Tsallis-1.5 / vacuum / anti-loop parameter update (never alters baked SCache dynamics). */
int  scar_qw4_cpu_set_readout_params(
    ScarQw4CpuEngine* eng,
    float inv_temp,
    float vacuum_kappa,
    float anti_loop_pen
);

/* Strictly O(1) cross-backend binary state snapshot / restore (SCARQW4S v1, Law 1, transactional). */
uint64_t scar_qw4_cpu_state_geom_hash(const ScarQw4CpuEngine* eng);
uint64_t scar_qw4_cpu_uscar_fingerprint(const ScarQw4CpuEngine* eng);
size_t scar_qw4_cpu_state_snapshot_bytes(const ScarQw4CpuEngine* eng);
int    scar_qw4_cpu_save_state_mem(
    const ScarQw4CpuEngine* eng,
    uint8_t* dst,
    size_t dst_cap,
    size_t* out_written
);
int    scar_qw4_cpu_load_state_mem(
    ScarQw4CpuEngine* eng,
    const uint8_t* src,
    size_t src_len,
    int verify_crc
);
int    scar_qw4_cpu_save_state_file(const ScarQw4CpuEngine* eng, const char* path);
int    scar_qw4_cpu_load_state_file(ScarQw4CpuEngine* eng, const char* path, int verify_crc);

/* ============================================================================
 * 3. Apple Metal Engine (macOS Apple Silicon)
 *    - Full Zero-Copy Mode (default when effective wired bytes + reserve <=
 *      87.5% recommendedMaxWorkingSetSize, or --moe-lru-mb 0): 1 MTLCommandBuffer/tok,
 *      100% Zero-Sync bytesNoCopy for all GPU-attached weights (separate RAW_FP16
 *      embed_tokens streams via F_NOCACHE host pread with 0 B wired GPU RAM).
 *    - Budgeted MoE Expert LRU/S3-FIFO Mode (auto-enabled above 87.5% RWSS or via
 *      cfg.moe_lru_budget_mb / --moe-lru-mb / SCAR_METAL_MOE_LRU_BUDGET_MB):
 *      auto-sizes the GPU pool to 70% RWSS (F_NOCACHE direct I/O) or 55% RWSS
 *      (buffered) minus fixed GPU buffers & min(512 MiB, RWSS/16) headroom
 *      (capped at 4 x 2 GiB = 8 GiB), keeping dense + shared weights bytesNoCopy
 *      while routed Top-K MoE experts stream through a fixed 64B-aligned pool
 *      (zero per-token malloc, strictly O(1) SCache delta_bytes == 0).
 * ============================================================================ */

typedef struct ScarQw4MetalEngine ScarQw4MetalEngine;

typedef struct ScarQw4MetalLruStats {
    uint32_t enabled;         /* 1 if Budgeted MoE Expert LRU/S3-FIFO Mode is active, 0 if Full Zero-Copy */
    uint32_t pool_slots;      /* Uniform 64B-aligned routed (gate_up + down) expert slots */
    uint64_t wired_zc_bytes;  /* Total bytesNoCopy Metal window bytes currently wired */
    uint64_t file_bytes;      /* Total SCARQW41 file size in bytes */
    uint64_t pool_bytes;      /* Pre-allocated GPU multi-pool size in bytes (0 when Full ZC) */
    uint64_t slot_stride;     /* Uniform 64B-aligned bytes per routed expert slot */
    uint64_t cache_hits;      /* Routed Top-K expert cache hits */
    uint64_t cache_misses;    /* Routed Top-K expert cache misses (pread -> pool copies) */
    uint64_t cache_evictions; /* Occupied slots evicted to admit misses */
    uint32_t num_pools;       /* Number of GPU pool MTLBuffers allocated (0 in Full ZC, 1..4 in LRU) */
    uint32_t direct_io_active;/* 1 if dedicated F_NOCACHE moe_io_fd is active in LRU mode, 0 otherwise */
} ScarQw4MetalLruStats;

int  scar_qw4_metal_is_available(void);
int  scar_qw4_metal_block_gemv_f32(
    const ScarBlockViewV6* view,
    const float* in_x,
    float* out_y
);
int  scar_qw4_metal_open(
    const char* qw4_path,
    const char* engram_path_opt,
    const char* bpe_path_opt,
    const char* uscar_path_opt,
    const ScarQw4EngineConfig* cfg_opt,
    ScarQw4MetalEngine** out_eng
);
void scar_qw4_metal_close(ScarQw4MetalEngine* eng);
int  scar_qw4_metal_reset_state(ScarQw4MetalEngine* eng);
/* Clears ONLY the O(1) recent-token repulsion ring (preserves SCache, DeltaNet, PLE, step_idx, state_bytes). */
int  scar_qw4_metal_clear_recent_tokens(ScarQw4MetalEngine* eng);
int  scar_qw4_metal_bank_clear_mask(ScarQw4MetalEngine* eng, uint32_t bank_mask);
int  scar_qw4_metal_bank_set_tag(ScarQw4MetalEngine* eng, uint32_t bank, uint32_t tag, int supersede_before);
int  scar_qw4_metal_get_info(const ScarQw4MetalEngine* eng, ScarQw4ModelInfo* out_info);
uint64_t scar_qw4_metal_state_bytes(const ScarQw4MetalEngine* eng);
size_t   scar_qw4_metal_window_count(const ScarQw4MetalEngine* eng);
/* Returns 1 iff FULL-model Zero-Copy Mode is active (dense + all routed MoE slabs ZC; untied RAW_FP16 embed_tokens
 * still streams via 4 KiB/row F_NOCACHE pread when separate lm_head exists). Returns 0 in Budgeted MoE LRU Mode. */
int      scar_qw4_metal_is_zero_copy(const ScarQw4MetalEngine* eng);
int      scar_qw4_metal_get_lru_stats(const ScarQw4MetalEngine* eng, ScarQw4MetalLruStats* out_stats);
const ScarBpeView* scar_qw4_metal_get_bpe(const ScarQw4MetalEngine* eng);

int  scar_qw4_metal_step_token_ex(
    ScarQw4MetalEngine* eng,
    uint32_t token_id,
    uint32_t step_flags,
    float* out_logits_opt,
    ScarQw4StepMetrics* out_metrics
);
int  scar_qw4_metal_step_token(
    ScarQw4MetalEngine* eng,
    uint32_t token_id,
    float* out_logits_opt,
    ScarQw4StepMetrics* out_metrics
);
/* Batched prompt prefill on Apple Metal (chunks of B <= SCAR_QW4_PREFILL_MAX_BATCH = 128,
 * weight-reusing Block-GEMM + SRAM-resident DeltaNet + grouped MoE; strictly O(1) delta_bytes == 0). */
int  scar_qw4_metal_prefill_tokens(
    ScarQw4MetalEngine* eng,
    const uint32_t* token_ids,
    uint32_t count,
    uint32_t step_flags,
    float* out_last_logits_opt,
    ScarQw4StepMetrics* out_last_metrics
);
/* Wave 2J-3: Zero-SCache-Clone GPU-Shadow speculative batch verification (1 <= count <= SCAR_QW4_SPEC_MAX_BATCH).
 * Exact vs sequential when rval+count <= b_cap (up to SGM FP16 tolerance); matches Wave 2H-2 chunked SCache when evicting;
 * transparently falls back to sequential early-exit step_token_ex when ineligible (active uscar, small bank, sink-fill, OOM). */
int  scar_qw4_metal_spec_verify_tokens(
    ScarQw4MetalEngine* eng,
    const uint32_t* token_ids,
    uint32_t count,
    uint32_t step_flags,
    ScarQw4StepMetrics* out_metrics,
    uint32_t* out_n_accepted
);
int  scar_qw4_metal_collect_calib_stats(
    ScarQw4MetalEngine* eng,
    const uint32_t* token_ids,
    uint32_t count,
    float* out_gu_col_rms,
    float* out_exp_mass
);

int  scar_qw4_metal_gdpr_wipe_0x00(ScarQw4MetalEngine* eng, uint64_t cartridge_hash);
int  scar_qw4_metal_uscar_remember_tokens(
    ScarQw4MetalEngine* eng,
    uint64_t cartridge_hash,
    const uint32_t* token_ids,
    uint32_t count,
    uint16_t r_eff,
    float ridge_lambda,
    float horizon_kappa,
    uint32_t* out_n_obs_opt
);
int  scar_qw4_metal_uscar_drain_biorth(
    ScarQw4MetalEngine* eng,
    uint32_t min_batch,
    uint32_t* out_drained_opt,
    uint64_t* out_hash_opt
);
int  scar_qw4_metal_uscar_get_stats(const ScarQw4MetalEngine* eng, UScarStatsV2* out_stats);

/* Readout-only Tsallis-1.5 / vacuum / anti-loop parameter update (never alters baked SCache dynamics). */
int  scar_qw4_metal_set_readout_params(
    ScarQw4MetalEngine* eng,
    float inv_temp,
    float vacuum_kappa,
    float anti_loop_pen
);

/* Strictly O(1) cross-backend binary state snapshot / restore (SCARQW4S v1, Law 1, transactional). */
uint64_t scar_qw4_metal_state_geom_hash(const ScarQw4MetalEngine* eng);
uint64_t scar_qw4_metal_uscar_fingerprint(const ScarQw4MetalEngine* eng);
size_t scar_qw4_metal_state_snapshot_bytes(const ScarQw4MetalEngine* eng);
int    scar_qw4_metal_save_state_mem(
    const ScarQw4MetalEngine* eng,
    uint8_t* dst,
    size_t dst_cap,
    size_t* out_written
);
int    scar_qw4_metal_load_state_mem(
    ScarQw4MetalEngine* eng,
    const uint8_t* src,
    size_t src_len,
    int verify_crc
);
int    scar_qw4_metal_save_state_file(const ScarQw4MetalEngine* eng, const char* path);
int    scar_qw4_metal_load_state_file(ScarQw4MetalEngine* eng, const char* path, int verify_crc);

/* ============================================================================
 * 4. NVIDIA CUDA Engine (Linux/Colab 24–96 GB GPUs: sm_80 / sm_89 / sm_90 / sm_120)
 *    - Full HBM-Resident Mode (~19.65 GiB total for Qwen4-35B INT4 T2):
 *      Single contiguous cudaMalloc weight buffer, 1 non-blocking cudaStream_t,
 *      100% Zero-Sync hot paths, hardware-FP64 BiorthogonalDualWheel, CPU O(1) mmap
 *      SCARENG1 PLE, surgical <1 ms GDPR 0x00 VRAM mirror wipe, and bit-exact
 *      cross-backend SCARQW4S v1 state snapshots (CPU <-> Metal <-> CUDA).
 * ============================================================================ */

typedef struct ScarQw4CudaEngine ScarQw4CudaEngine;

typedef struct ScarQw4CudaStats {
    int      device_id;          /* Active CUDA device ordinal */
    int      cc_major;           /* Compute capability major (e.g., 8, 9, 12) */
    int      cc_minor;           /* Compute capability minor */
    uint32_t pad0;
    uint64_t file_bytes;         /* Total SCARQW41 file size uploaded to HBM */
    uint64_t vram_weights_bytes; /* Persistent GPU weight buffer bytes */
    uint64_t vram_state_bytes;   /* Persistent O(1) SCache/DeltaNet/PLE state bytes */
    uint64_t vram_free_bytes;    /* cudaMemGetInfo free bytes post-open */
    uint64_t vram_total_bytes;   /* cudaMemGetInfo total bytes */
} ScarQw4CudaStats;

int  scar_qw4_cuda_is_available(void);
int  scar_qw4_cuda_block_gemv_f32(
    const ScarBlockViewV6* view,
    const float* in_x,
    float* out_y
);
int  scar_qw4_cuda_open(
    const char* qw4_path,
    const char* engram_path_opt,
    const char* bpe_path_opt,
    const char* uscar_path_opt,
    const ScarQw4EngineConfig* cfg_opt,
    ScarQw4CudaEngine** out_eng
);
void scar_qw4_cuda_close(ScarQw4CudaEngine* eng);
int  scar_qw4_cuda_reset_state(ScarQw4CudaEngine* eng);
/* Clears ONLY the O(1) recent-token repulsion ring (preserves SCache, DeltaNet, PLE, step_idx, state_bytes). */
int  scar_qw4_cuda_clear_recent_tokens(ScarQw4CudaEngine* eng);
int  scar_qw4_cuda_bank_clear_mask(ScarQw4CudaEngine* eng, uint32_t bank_mask);
int  scar_qw4_cuda_bank_set_tag(ScarQw4CudaEngine* eng, uint32_t bank, uint32_t tag, int supersede_before);
int  scar_qw4_cuda_get_info(const ScarQw4CudaEngine* eng, ScarQw4ModelInfo* out_info);
uint64_t scar_qw4_cuda_state_bytes(const ScarQw4CudaEngine* eng);
int      scar_qw4_cuda_get_stats(const ScarQw4CudaEngine* eng, ScarQw4CudaStats* out_stats);
const ScarBpeView* scar_qw4_cuda_get_bpe(const ScarQw4CudaEngine* eng);

int  scar_qw4_cuda_step_token_ex(
    ScarQw4CudaEngine* eng,
    uint32_t token_id,
    uint32_t step_flags,
    float* out_logits_opt,
    ScarQw4StepMetrics* out_metrics
);
int  scar_qw4_cuda_step_token(
    ScarQw4CudaEngine* eng,
    uint32_t token_id,
    float* out_logits_opt,
    ScarQw4StepMetrics* out_metrics
);
int  scar_qw4_cuda_prefill_tokens(
    ScarQw4CudaEngine* eng,
    const uint32_t* token_ids,
    uint32_t count,
    uint32_t step_flags,
    float* out_last_logits_opt,
    ScarQw4StepMetrics* out_last_metrics
);
/* Wave 2J-3: Speculative batch verification (CUDA sequential early-exit parity wrapper; *out_n_accepted in [1..count]). */
int  scar_qw4_cuda_spec_verify_tokens(
    ScarQw4CudaEngine* eng,
    const uint32_t* token_ids,
    uint32_t count,
    uint32_t step_flags,
    ScarQw4StepMetrics* out_metrics,
    uint32_t* out_n_accepted
);

int  scar_qw4_cuda_gdpr_wipe_0x00(ScarQw4CudaEngine* eng, uint64_t cartridge_hash);
int  scar_qw4_cuda_uscar_remember_tokens(
    ScarQw4CudaEngine* eng,
    uint64_t cartridge_hash,
    const uint32_t* token_ids,
    uint32_t count,
    uint16_t r_eff,
    float ridge_lambda,
    float horizon_kappa,
    uint32_t* out_n_obs_opt
);
int  scar_qw4_cuda_uscar_drain_biorth(
    ScarQw4CudaEngine* eng,
    uint32_t min_batch,
    uint32_t* out_drained_opt,
    uint64_t* out_hash_opt
);
int  scar_qw4_cuda_uscar_get_stats(const ScarQw4CudaEngine* eng, UScarStatsV2* out_stats);

int  scar_qw4_cuda_set_readout_params(
    ScarQw4CudaEngine* eng,
    float inv_temp,
    float vacuum_kappa,
    float anti_loop_pen
);

uint64_t scar_qw4_cuda_state_geom_hash(const ScarQw4CudaEngine* eng);
uint64_t scar_qw4_cuda_uscar_fingerprint(const ScarQw4CudaEngine* eng);
size_t scar_qw4_cuda_state_snapshot_bytes(const ScarQw4CudaEngine* eng);
int    scar_qw4_cuda_save_state_mem(
    const ScarQw4CudaEngine* eng,
    uint8_t* dst,
    size_t dst_cap,
    size_t* out_written
);
int    scar_qw4_cuda_load_state_mem(
    ScarQw4CudaEngine* eng,
    const uint8_t* src,
    size_t src_len,
    int verify_crc
);
int    scar_qw4_cuda_save_state_file(const ScarQw4CudaEngine* eng, const char* path);
int    scar_qw4_cuda_load_state_file(ScarQw4CudaEngine* eng, const char* path, int verify_crc);

int    scar_qw4_cuda_collect_calib_stats(
    ScarQw4CudaEngine* eng,
    const uint32_t* token_ids,
    uint32_t count,
    float* out_gu_col_rms,
    float* out_exp_mass
);

#ifdef __cplusplus
}
#endif

#endif /* SCAR_QW4_ENGINE_H */
